#!/usr/bin/env python3
"""KVHawk v2.3.0 — Empirical 2D Map of Plato's Cave (Pure BF16 `E2B` & `E4B`).

Maps the empirical geometry of Plato's Cave across four orthogonal axes on `10`
held-out `src/kvhawk/*.py` tasks from `benchmarks/v228/eval_kvlight_strict.py`:

  1. Axis 1 — Consumer-Aggregated W_O^T W_O Singular Spectrum & Effective Rank:
     Exact eigenvalues of G_{l,g} = sum_{consumers} W_O^T W_O (d_v = 512),
     50/80/90/95/99% cumulative energy ranks, participation ratio, and
     condition number lambda_max / lambda_50%.
  2. Axis 2 — Key Angular Cave Radius (theta_max Sweep, V = V_native):
     Synthetic Haar-random SO(d_k) Pre-RoPE rotation angle theta in
     {0, 5, 10, 15, 20, 30, 45, 60, 90} deg, jointly and per global layer,
     measuring Code QA Strict EM, Full-Seq KL, Delta_PPL, and High-DeltaNLL
     Key Top-5 Rank Survival.
  3. Axis 3 — Value W_O-Subspace Cave Radius (K = K_native):
     Normalized noise radius sigma in {0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}
     relative to ||V_native|| injected strictly into Top-25% active W_O
     eigenvectors, Bottom-75% Cave nullspace, Bottom-50% deep Cave nullspace,
     and isotropic random noise (jointly + per layer), yielding the exact
     Anisotropy Ratio (sigma_nullspace_cliff / sigma_active_cliff).
  4. Axis 4 — Where `v2.2.9-trickshot` Sits on the Cave Map:
     Loads saved `v229_trickshot` checkpoints, computes per-layer coordinates
     (theta_eff(l), sigma_active(l), sigma_null(l)) and mounted metrics, and
     overlays them against the empirical EM >= 80% / KL <= 0.25 Cave boundary.

Usage:
  # Local CPU synthetic dry-run (0.00 CU):
  python3 benchmarks/v230/map_platos_cave.py --synthetic-dry-run

  # Live Colab L4 Pure BF16 mapping (~0.2-0.6 CU):
  python3 benchmarks/v230/map_platos_cave.py \
      --checkpoint-dir /content/v229_trickshot_ckpt \
      --output-json results/v230_platos_cave_map.json \
      --output-md results/V230_PLATOS_CAVE_MAP_REPORT.md
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from benchmarks.v228.eval_kvlight_strict import (
    build_unseen_repo_code_qa_tasks,
    check_normalized_em,
    check_strict_em,
)
from kvhawk.insoftmax_mmu import Gemma4KVSharingSpliceAdapter
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
)

THETAS_DEG: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0)
NOISE_SIGMAS: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
VALUE_SUBSPACES: tuple[str, ...] = (
    "top25_active",
    "bot75_nullspace",
    "bot50_deep_nullspace",
    "isotropic",
)
ENERGY_THRESHOLDS: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95, 0.99)
CAVE_EM_THRESHOLD: float = 0.80
CAVE_KL_THRESHOLD: float = 0.25
HIGH_DELTA_NLL_THRESHOLD: float = 1.5


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Task Selection & Geometry Helpers
# ---------------------------------------------------------------------------


def select_10_heldout_tasks(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Select the exact 10 held-out `src/kvhawk/*.py` tasks from `eval_kvlight_strict.py`."""
    tasks = build_unseen_repo_code_qa_tasks(repo_root=repo_root or _REPO_ROOT, max_tasks=10)
    if len(tasks) != 10:
        raise RuntimeError(f"Expected 10 held-out tasks, got {len(tasks)}")
    for t in tasks:
        if not str(t.get("file_id", "")).startswith("src/kvhawk/"):
            raise RuntimeError(f"Expected src/kvhawk/*.py task, got {t.get('file_id')!r}")
    return tasks


def _qa_prompt_text(task: dict[str, Any]) -> str:
    return (
        f"{task['query_text']}\n"
        "Reply with ONLY the exact class name or integer, with no backticks, quotes, or extra words."
    )


# ---------------------------------------------------------------------------
# 2. Axis 1 — Consumer-Aggregated W_O^T W_O Singular Spectrum & Rank
# ---------------------------------------------------------------------------


def compute_consumer_gram_and_spectrum(
    model: Any,
    target_layers: Sequence[int],
) -> dict[str, Any]:
    """Compute exact raw & trace-normalized consumer-aggregated W_O^T W_O Gram matrices
    plus full singular/eigen-spectrum statistics for every physical global layer & KV head.
    """
    import torch

    from scripts.measure_platos_cave import (
        _build_producer_to_consumers_map,
        _infer_head_geometry,
        _is_softmax_layer,
        _resolve_layers_and_config,
    )

    layers, tc = _resolve_layers_and_config(model)
    n_layers = len(layers)
    layer_types = getattr(tc, "layer_types", None) if tc is not None else None
    prod_to_consumers, first_shared = _build_producer_to_consumers_map(layers, tc)

    gram_bank_norm: dict[int, torch.Tensor] = {}
    evecs_bank: dict[int, torch.Tensor] = {}
    evals_bank: dict[int, torch.Tensor] = {}
    spectrum_by_layer: dict[str, Any] = {}
    consumer_counts: dict[int, int] = {}

    for raw_li in target_layers:
        li = int(raw_li)
        if li < 0 or li >= n_layers or li >= first_shared or li not in prod_to_consumers:
            continue
        prod_layer = layers[li]
        prod_ltype = getattr(prod_layer, "layer_type", None)
        if prod_ltype is None and layer_types is not None and li < len(layer_types):
            prod_ltype = layer_types[li]
        if not _is_softmax_layer(prod_layer, str(prod_ltype) if prod_ltype else None):
            continue

        consumers = [int(c) for c in prod_to_consumers[li]]
        consumer_counts[li] = len(consumers)

        gram_sum: torch.Tensor | None = None
        prod_n_kv: int | None = None
        prod_d_v: int | None = None

        for c_li in consumers:
            c_layer = layers[c_li]
            c_ltype = getattr(c_layer, "layer_type", None)
            if c_ltype is None and layer_types is not None and c_li < len(layer_types):
                c_ltype = layer_types[c_li]
            if not _is_softmax_layer(c_layer, str(c_ltype) if c_ltype else None):
                continue
            attn = c_layer.self_attn
            w_o_f = attn.o_proj.weight.detach().to(dtype=torch.float64, device="cpu")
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

        if gram_sum is None or prod_n_kv is None or prod_d_v is None:
            continue

        gram_sym_raw = 0.5 * (gram_sum + gram_sum.transpose(-1, -2))
        raw_trace = torch.einsum("gdd->g", gram_sym_raw).clamp(min=1e-12)
        gram_norm = (gram_sym_raw * (float(prod_d_v) / raw_trace[:, None, None])).float()

        evals_asc, evecs_asc = torch.linalg.eigh(gram_sym_raw)
        evals_asc = evals_asc.clamp(min=0.0)

        gram_bank_norm[li] = gram_norm.contiguous()
        evecs_bank[li] = evecs_asc.float().contiguous()
        evals_bank[li] = evals_asc.float().contiguous()

        head_stats: list[dict[str, Any]] = []
        for g in range(prod_n_kv):
            ev_desc = torch.flip(evals_asc[g], dims=[0])
            total_e = float(ev_desc.sum().clamp(min=1e-12).item())
            cum = torch.cumsum(ev_desc, dim=0) / total_e

            ranks: dict[str, int] = {}
            for thr in ENERGY_THRESHOLDS:
                idx_hits = torch.nonzero(cum >= thr, as_tuple=False)
                rank_val = int(idx_hits[0].item()) + 1 if idx_hits.numel() > 0 else prod_d_v
                ranks[f"rank_{int(round(thr * 100))}pct"] = rank_val

            sum_sq = float(ev_desc.pow(2).sum().clamp(min=1e-18).item())
            part_ratio = (total_e * total_e) / sum_sq

            lam_max = float(ev_desc[0].item())
            lam_min = float(ev_desc[-1].item())
            lam_median = float(torch.median(ev_desc).item())
            lam_at_r50 = float(ev_desc[max(0, ranks["rank_50pct"] - 1)].item())

            k_top25 = max(1, min(prod_d_v, int(round(0.25 * prod_d_v))))
            split_75 = prod_d_v - k_top25
            split_50 = prod_d_v // 2

            # Note: evals_asc is ascending: [0:split_50] = bot50, [0:split_75] = bot75, [split_75:] = top25
            ev_asc_g = evals_asc[g]
            e_top25 = float(ev_asc_g[split_75:].sum().item() / total_e)
            e_bot75 = float(ev_asc_g[:split_75].sum().item() / total_e)
            e_bot50 = float(ev_asc_g[:split_50].sum().item() / total_e)

            head_stats.append(
                {
                    "kv_head": g,
                    "d_v": prod_d_v,
                    "raw_trace": round(float(raw_trace[g].item()), 4),
                    "lambda_max": round(lam_max, 6),
                    "lambda_median_50pct": round(lam_median, 6),
                    "lambda_at_energy50_rank": round(lam_at_r50, 6),
                    "lambda_min": round(lam_min, 8),
                    "condition_max_over_median": round(lam_max / max(lam_median, 1e-12), 3),
                    "condition_max_over_e50": round(lam_max / max(lam_at_r50, 1e-12), 3),
                    "condition_max_over_min": round(lam_max / max(lam_min, 1e-12), 3),
                    "participation_ratio": round(part_ratio, 3),
                    "top25_energy_frac": round(e_top25, 4),
                    "bot75_energy_frac": round(e_bot75, 4),
                    "bot50_energy_frac": round(e_bot50, 4),
                    "top8_eigenvalues": [round(float(x), 4) for x in ev_desc[:8].tolist()],
                    "bottom8_eigenvalues": [round(float(x), 6) for x in ev_desc[-8:].tolist()],
                    **ranks,
                }
            )

        mean_stats: dict[str, Any] = {
            "layer_idx": li,
            "consumers": consumers,
            "consumer_count": len(consumers),
            "num_kv_heads": prod_n_kv,
            "d_v": prod_d_v,
            "heads": head_stats,
        }
        for key in (
            "rank_50pct",
            "rank_80pct",
            "rank_90pct",
            "rank_95pct",
            "rank_99pct",
            "participation_ratio",
            "condition_max_over_median",
            "condition_max_over_e50",
            "top25_energy_frac",
            "bot75_energy_frac",
            "bot50_energy_frac",
        ):
            mean_stats[f"mean_{key}"] = round(float(np.mean([h[key] for h in head_stats])), 3)
        spectrum_by_layer[str(li)] = mean_stats

    return {
        "gram_bank_norm": gram_bank_norm,
        "evecs_bank": evecs_bank,
        "evals_bank": evals_bank,
        "consumer_counts": consumer_counts,
        "spectrum_by_layer": spectrum_by_layer,
    }


# ---------------------------------------------------------------------------
# 3. Exact Random SO(d_k) Rotation & Subspace Noise Injectors
# ---------------------------------------------------------------------------


def make_haar_orthogonal_basis(n_kv: int, d_k: int, *, seed: int, device: Any) -> Any:
    """Sample deterministic Haar-random orthogonal matrices Q in O(d_k) of shape `(n_kv, d_k, d_k)`."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    qs = []
    for _ in range(n_kv):
        z = torch.randn((d_k, d_k), generator=gen, dtype=torch.float64)
        q, r = torch.linalg.qr(z)
        diag = torch.sign(torch.diag(r))
        diag[diag == 0] = 1.0
        q = q * diag[None, :]
        qs.append(q.float())
    return torch.stack(qs, dim=0).to(device=device)


def apply_so_dk_rotation(k_pre: Any, q_basis: Any, theta_deg: float) -> Any:
    """Apply exact random SO(d_k) rotation R(theta) = Q B(theta) Q^T of exact angle `theta_deg`.

    Every vector x satisfies ||x R^T||_2 == ||x||_2 and angle(x, x R^T) == theta_deg.
    """
    import torch

    if abs(float(theta_deg)) < 1e-12:
        return k_pre
    theta = math.radians(float(theta_deg))
    c = math.cos(theta)
    s = math.sin(theta)

    # Rotate in Q-basis: y = (k @ Q) B(theta)^T @ Q^T
    k_f = k_pre.float()
    q_f = q_basis.to(device=k_f.device, dtype=torch.float32)
    z = torch.einsum("shd,hdk->shk", k_f, q_f)
    z_even = z[..., 0::2]
    z_odd = z[..., 1::2]
    z_rot = torch.empty_like(z)
    z_rot[..., 0::2] = c * z_even - s * z_odd
    z_rot[..., 1::2] = s * z_even + c * z_odd
    return torch.einsum("shk,hdk->shd", z_rot, q_f)


def make_subspace_unit_noise(
    v_nat: Any,
    evecs: Any,
    subspace_name: str,
    *,
    seed: int,
) -> Any:
    """Generate unit-relative-norm noise (`||noise||_F / ||v_nat||_F == 1.0` per KV head)
    lying strictly within `subspace_name` in {top25_active, bot75_nullspace, bot50_deep_nullspace, isotropic}.
    """
    import torch

    if subspace_name not in VALUE_SUBSPACES:
        raise ValueError(f"Unknown subspace {subspace_name!r}")
    vn = v_nat.float()
    s_len, n_kv, d_v = vn.shape
    ev = evecs.float().to(device=vn.device)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z_raw = torch.randn((s_len, n_kv, d_v), generator=gen, dtype=torch.float32).to(device=vn.device)

    if subspace_name == "isotropic":
        noise = z_raw
    else:
        k_top25 = max(1, min(d_v, int(round(0.25 * d_v))))
        split_75 = d_v - k_top25
        split_50 = d_v // 2

        proj = torch.einsum("shd,hdj->shj", z_raw, ev)
        if subspace_name == "top25_active":
            proj[..., :split_75] = 0.0
        elif subspace_name == "bot75_nullspace":
            proj[..., split_75:] = 0.0
        elif subspace_name == "bot50_deep_nullspace":
            proj[..., split_50:] = 0.0
        noise = torch.einsum("shj,hdj->shd", proj, ev)

    # Exact per-KV-head Frobenius normalization relative to ||V_native||
    v_norm = vn.norm(dim=(0, 2), keepdim=True).clamp(min=1e-8)
    n_norm = noise.norm(dim=(0, 2), keepdim=True).clamp(min=1e-8)
    return noise * (v_norm / n_norm)


def decompose_v_error_sigma(
    v_hat: Any,
    v_nat: Any,
    evecs: Any,
) -> dict[str, float]:
    """Measure exact relative V error coordinates (sigma_active, sigma_null, sigma_deep_null, sigma_total)
    and active/nullspace energy fractions along W_O^T W_O eigenvectors.
    """
    import torch

    vh = v_hat.float()
    vn = v_nat.float()
    e = vh - vn
    d_v = int(e.shape[-1])
    ev = evecs.float().to(device=e.device)

    k_top25 = max(1, min(d_v, int(round(0.25 * d_v))))
    split_75 = d_v - k_top25
    split_50 = d_v // 2

    proj = torch.einsum("shd,hdj->shj", e, ev)
    e_sq = proj.pow(2)
    v_sq_sum = float(vn.pow(2).sum().clamp(min=1e-12).item())

    act_sq = float(e_sq[..., split_75:].sum().item())
    null_sq = float(e_sq[..., :split_75].sum().item())
    deep_null_sq = float(e_sq[..., :split_50].sum().item())
    tot_sq = float((act_sq + null_sq))

    return {
        "sigma_active": math.sqrt(act_sq / v_sq_sum),
        "sigma_null": math.sqrt(null_sq / v_sq_sum),
        "sigma_deep_null": math.sqrt(deep_null_sq / v_sq_sum),
        "sigma_total": math.sqrt(tot_sq / v_sq_sum),
        "active_err_frac": act_sq / max(tot_sq, 1e-12),
        "nullspace_err_frac": null_sq / max(tot_sq, 1e-12),
    }


def compute_k_angular_error_deg(k_hat: Any, k_nat: Any) -> dict[str, float]:
    """Measure effective Pre-RoPE K angular error theta_eff = arccos(cos_K) in degrees."""
    import torch
    import torch.nn.functional as F

    kh = k_hat.float()
    kn = k_nat.float()
    cos_tok = F.cosine_similarity(kh, kn, dim=-1).clamp(-1.0, 1.0)
    mean_cos = float(cos_tok.mean().item())
    theta_of_mean_cos = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
    mean_token_theta = float(torch.rad2deg(torch.arccos(cos_tok)).mean().item())
    norm_ratio = float((kh.norm(dim=-1).mean() / kn.norm(dim=-1).mean().clamp(min=1e-8)).item())
    return {
        "mean_cos_k": mean_cos,
        "theta_eff_arccos_mean_deg": theta_of_mean_cos,
        "theta_eff_token_mean_deg": mean_token_theta,
        "k_norm_ratio": norm_ratio,
    }


# ---------------------------------------------------------------------------
# 4. Cave Boundary & Anisotropy Cliff Calculators
# ---------------------------------------------------------------------------


def _interp_crossing(xs: Sequence[float], ys: Sequence[float], target: float, *, higher_is_pass: bool) -> float | None:
    """Linearly interpolate first threshold crossing along ordered `xs`."""
    for i in range(len(xs) - 1):
        y0, y1 = float(ys[i]), float(ys[i + 1])
        x0, x1 = float(xs[i]), float(xs[i + 1])
        pass0 = (y0 >= target) if higher_is_pass else (y0 <= target)
        pass1 = (y1 >= target) if higher_is_pass else (y1 <= target)
        if pass0 and not pass1:
            denom = y1 - y0
            if abs(denom) < 1e-12:
                return x0
            frac = max(0.0, min(1.0, (target - y0) / denom))
            return x0 + frac * (x1 - x0)
    return None


def summarize_theta_boundary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify exact theta_max where EM >= 80% and KL <= 0.25 (vs oracle and vs theta=0)."""
    ordered = sorted(rows, key=lambda r: float(r["theta_deg"]))
    thetas = [float(r["theta_deg"]) for r in ordered]
    ems = [float(r["code_qa_strict_em"]) for r in ordered]
    kls = [float(r["full_seq_kl_vs_oracle"]) for r in ordered]
    kls_t0 = [float(r.get("full_seq_kl_vs_theta0", r["full_seq_kl_vs_oracle"])) for r in ordered]

    theta_em80 = 0.0
    theta_kl025 = 0.0
    theta_both = 0.0
    for r in ordered:
        th = float(r["theta_deg"])
        em_ok = float(r["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD
        kl_ok = float(r["full_seq_kl_vs_oracle"]) <= CAVE_KL_THRESHOLD
        if em_ok:
            theta_em80 = th
        if kl_ok:
            theta_kl025 = th
        if em_ok and kl_ok:
            theta_both = th

    # Contiguous pass ceiling from theta=0
    contig_both = 0.0
    for r in ordered:
        if float(r["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD and float(r["full_seq_kl_vs_oracle"]) <= CAVE_KL_THRESHOLD:
            contig_both = float(r["theta_deg"])
        else:
            break

    contig_both_t0 = 0.0
    for r in ordered:
        kl_t0_val = float(r.get("full_seq_kl_vs_theta0", r["full_seq_kl_vs_oracle"]))
        if float(r["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD and kl_t0_val <= CAVE_KL_THRESHOLD:
            contig_both_t0 = float(r["theta_deg"])
        else:
            break

    interp_em80 = _interp_crossing(thetas, ems, CAVE_EM_THRESHOLD, higher_is_pass=True)
    interp_kl025 = _interp_crossing(thetas, kls, CAVE_KL_THRESHOLD, higher_is_pass=False)
    interp_kl025_t0 = _interp_crossing(thetas, kls_t0, CAVE_KL_THRESHOLD, higher_is_pass=False)
    interp_candidates = [x for x in (interp_em80, interp_kl025) if x is not None]
    interp_t0_candidates = [x for x in (interp_em80, interp_kl025_t0) if x is not None]

    return {
        "theta_max_grid_both_deg": contig_both,
        "theta_max_grid_both_vs_theta0_deg": contig_both_t0,
        "theta_max_grid_any_both_deg": theta_both,
        "theta_max_em80_deg": theta_em80,
        "theta_max_kl025_deg": theta_kl025,
        "theta_interp_em80_deg": round(interp_em80, 3) if interp_em80 is not None else None,
        "theta_interp_kl025_deg": round(interp_kl025, 3) if interp_kl025 is not None else None,
        "theta_interp_kl025_vs_theta0_deg": round(interp_kl025_t0, 3) if interp_kl025_t0 is not None else None,
        "theta_interp_both_deg": round(min(interp_candidates), 3) if interp_candidates else None,
        "theta_interp_both_vs_theta0_deg": round(min(interp_t0_candidates), 3) if interp_t0_candidates else None,
    }


def summarize_sigma_cliff(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify exact sigma cliff where EM >= 80% and KL <= 0.25 (vs oracle and vs sigma=0)."""
    ordered = sorted(rows, key=lambda r: float(r["sigma"]))
    sigmas = [float(r["sigma"]) for r in ordered]
    ems = [float(r["code_qa_strict_em"]) for r in ordered]
    kls = [float(r["full_seq_kl_vs_oracle"]) for r in ordered]
    kls_t0 = [float(r.get("full_seq_kl_vs_theta0", r["full_seq_kl_vs_oracle"])) for r in ordered]

    contig_em = 0.0
    for r in ordered:
        if float(r["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD:
            contig_em = float(r["sigma"])
        else:
            break

    contig_kl = 0.0
    for r in ordered:
        if float(r["full_seq_kl_vs_oracle"]) <= CAVE_KL_THRESHOLD:
            contig_kl = float(r["sigma"])
        else:
            break

    contig_both = 0.0
    for r in ordered:
        if float(r["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD and float(r["full_seq_kl_vs_oracle"]) <= CAVE_KL_THRESHOLD:
            contig_both = float(r["sigma"])
        else:
            break

    contig_both_t0 = 0.0
    for r in ordered:
        kl_t0_val = float(r.get("full_seq_kl_vs_theta0", r["full_seq_kl_vs_oracle"]))
        if float(r["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD and kl_t0_val <= CAVE_KL_THRESHOLD:
            contig_both_t0 = float(r["sigma"])
        else:
            break

    interp_em80 = _interp_crossing(sigmas, ems, CAVE_EM_THRESHOLD, higher_is_pass=True)
    interp_kl025 = _interp_crossing(sigmas, kls, CAVE_KL_THRESHOLD, higher_is_pass=False)
    interp_kl025_t0 = _interp_crossing(sigmas, kls_t0, CAVE_KL_THRESHOLD, higher_is_pass=False)
    interp_candidates = [x for x in (interp_em80, interp_kl025) if x is not None]
    interp_t0_candidates = [x for x in (interp_em80, interp_kl025_t0) if x is not None]

    max_sigma = sigmas[-1] if sigmas else 0.0
    censored_both = (
        len(ordered) > 0
        and float(ordered[-1]["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD
        and float(ordered[-1]["full_seq_kl_vs_oracle"]) <= CAVE_KL_THRESHOLD
    )
    censored_both_t0 = (
        len(ordered) > 0
        and float(ordered[-1]["code_qa_strict_em"]) >= CAVE_EM_THRESHOLD
        and float(kls_t0[-1]) <= CAVE_KL_THRESHOLD
    )
    return {
        "sigma_cliff_grid_both": contig_both,
        "sigma_cliff_grid_both_vs_theta0": contig_both_t0,
        "sigma_cliff_grid_em80": contig_em,
        "sigma_cliff_grid_kl025": contig_kl,
        "sigma_interp_em80": round(interp_em80, 4) if interp_em80 is not None else None,
        "sigma_interp_kl025": round(interp_kl025, 4) if interp_kl025 is not None else None,
        "sigma_interp_kl025_vs_theta0": round(interp_kl025_t0, 4) if interp_kl025_t0 is not None else None,
        "sigma_interp_both": round(min(interp_candidates), 4) if interp_candidates else None,
        "sigma_interp_both_vs_theta0": round(min(interp_t0_candidates), 4) if interp_t0_candidates else None,
        "censored_above_max_sigma": censored_both,
        "censored_above_max_sigma_vs_theta0": censored_both_t0,
        "max_tested_sigma": max_sigma,
    }


def compute_anisotropy_ratios(cliffs_by_subspace: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact Anisotropy Ratio (sigma_nullspace_cliff / sigma_active_cliff)."""
    act = cliffs_by_subspace["top25_active"]
    bot75 = cliffs_by_subspace["bot75_nullspace"]
    bot50 = cliffs_by_subspace["bot50_deep_nullspace"]

    def _ratio_entry(
        null_c: dict[str, Any],
        act_c: dict[str, Any],
        key: str,
        *,
        censored_key: str = "censored_above_max_sigma",
        fallback_grid_key: str = "sigma_cliff_grid_both",
    ) -> dict[str, Any]:
        nv = null_c.get(key)
        av = act_c.get(key)
        is_lower_bound = bool(null_c.get(censored_key, False))
        if nv is None:
            nv = float(null_c.get("max_tested_sigma", 2.0))
            is_lower_bound = True
        if av is None or float(av) <= 0.0:
            av_eff = max(float(act_c.get(fallback_grid_key, 0.0)), 1e-4)
        else:
            av_eff = float(av)
        return {
            "nullspace_cliff": round(float(nv), 4),
            "active_cliff": round(float(av_eff), 4),
            "ratio": round(float(nv) / max(av_eff, 1e-4), 3),
            "is_lower_bound": is_lower_bound,
        }

    return {
        "bot75_vs_top25_combined": _ratio_entry(bot75, act, "sigma_interp_both"),
        "bot75_vs_top25_combined_vs_theta0": _ratio_entry(
            bot75,
            act,
            "sigma_interp_both_vs_theta0",
            censored_key="censored_above_max_sigma_vs_theta0",
            fallback_grid_key="sigma_cliff_grid_both_vs_theta0",
        ),
        "bot75_vs_top25_grid": _ratio_entry(bot75, act, "sigma_cliff_grid_both"),
        "bot75_vs_top25_grid_vs_theta0": _ratio_entry(
            bot75,
            act,
            "sigma_cliff_grid_both_vs_theta0",
            censored_key="censored_above_max_sigma_vs_theta0",
            fallback_grid_key="sigma_cliff_grid_both_vs_theta0",
        ),
        "bot75_vs_top25_kl025": _ratio_entry(bot75, act, "sigma_interp_kl025"),
        "bot75_vs_top25_kl025_vs_theta0": _ratio_entry(
            bot75,
            act,
            "sigma_interp_kl025_vs_theta0",
            censored_key="censored_above_max_sigma_vs_theta0",
            fallback_grid_key="sigma_cliff_grid_both_vs_theta0",
        ),
        "bot75_vs_top25_em80": _ratio_entry(bot75, act, "sigma_interp_em80"),
        "bot50_vs_top25_combined": _ratio_entry(bot50, act, "sigma_interp_both"),
        "bot50_vs_top25_combined_vs_theta0": _ratio_entry(
            bot50,
            act,
            "sigma_interp_both_vs_theta0",
            censored_key="censored_above_max_sigma_vs_theta0",
            fallback_grid_key="sigma_cliff_grid_both_vs_theta0",
        ),
        "bot50_vs_top25_grid": _ratio_entry(bot50, act, "sigma_cliff_grid_both"),
    }


# ---------------------------------------------------------------------------
# 5. Live Pure-BF16 Model Harness (CPU-PLE, Single-Model-Resident)
# ---------------------------------------------------------------------------


def _move_module_except(mod: Any, target_device: Any, skip_mod: Any) -> None:
    """Move parameters/buffers to `target_device` while keeping `skip_mod` on CPU."""
    if mod is skip_mod:
        mod.to("cpu")
        return
    for _, p in list(mod._parameters.items()):
        if p is not None and p.device != target_device:
            p.data = p.data.to(device=target_device)
    for name, b in list(mod._buffers.items()):
        if b is not None and b.device != target_device:
            mod._buffers[name] = b.to(device=target_device)
    for child in mod.children():
        _move_module_except(child, target_device, skip_mod)


def _install_cpu_ple_offload(model: Any, device: Any) -> dict[str, Any]:
    """Keep `embed_tokens_per_layer` on CPU and move remaining weights to `device`."""
    import torch
    import torch.nn.functional as F

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    tm = _get_text_model(model)
    ple = getattr(tm, "embed_tokens_per_layer", None)
    if ple is None:
        model.to(device)
        return {"cpu_ple_active": False, "ple_saved_gib": 0.0}

    ple.to("cpu")
    _move_module_except(model, device, ple)
    ple_bytes = int(ple.weight.numel()) * int(ple.weight.element_size())

    def _cpu_ple_forward(input_ids: torch.Tensor) -> torch.Tensor:
        out_dev = input_ids.device
        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        gathered = F.embedding(ids_cpu, ple.weight, ple.padding_idx).to(
            device=out_dev, dtype=ple.weight.dtype
        )
        scale = ple.embed_scale.to(device=out_dev, dtype=ple.weight.dtype)
        return gathered * scale

    ple.forward = _cpu_ple_forward  # type: ignore[method-assign]
    return {"cpu_ple_active": True, "ple_saved_gib": round(ple_bytes / (1024.0 ** 3), 3)}


def _verify_cpu_ple_exact_parity(ple_mod: Any, target_device: Any) -> float:
    """Verify `max_diff == 0.0` between CPU-PLE forward and device-resident PLE."""
    import torch
    import torch.nn.functional as F

    n_emb = max(2, int(ple_mod.weight.shape[0]))
    sample_ids = torch.tensor(
        [[1 % n_emb, 42 % n_emb, 337 % n_emb, 8192 % n_emb, (n_emb - 1)]],
        dtype=torch.long,
    )
    with torch.no_grad():
        cpu_out = ple_mod(sample_ids.to(target_device)).cpu().float()
        flat_ids = sample_ids.reshape(-1)
        w_rows = ple_mod.weight[flat_ids].to(target_device)
        idx_rows = torch.arange(flat_ids.numel(), device=target_device, dtype=torch.long).reshape(sample_ids.shape)
        pad_idx = None
        if ple_mod.padding_idx is not None:
            matches = (flat_ids == ple_mod.padding_idx).nonzero(as_tuple=False)
            if matches.numel() > 0:
                pad_idx = int(matches[0].item())
        s_dev = ple_mod.embed_scale.to(device=target_device, dtype=ple_mod.weight.dtype)
        ref_out = (F.embedding(idx_rows, w_rows, pad_idx) * s_dev).cpu().float()
    max_diff = float((cpu_out - ref_out).abs().max().item())
    del w_rows, s_dev, ref_out
    if max_diff != 0.0:
        raise AssertionError(f"CPU-PLE parity failed: max_diff={max_diff} != 0.0")
    return max_diff


def load_gemma4_bf16_cpu_ple(
    model_id: str,
    device: Any,
) -> tuple[Any, Any, Gemma4KVSharingSpliceAdapter, dict[str, Any]]:
    """Load pure BF16 Gemma-4 onto `device` with bitwise-exact CPU-PLE offload (`max_diff == 0.0`)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    _log(f"Loading PURE BF16 (CPU-PLE) {model_id} onto {device}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    ple_info = _install_cpu_ple_offload(model, device)
    tm = _get_text_model(model)
    tc = tm.config
    ple_mod = getattr(tm, "embed_tokens_per_layer", None)
    max_diff = _verify_cpu_ple_exact_parity(ple_mod, device) if ple_mod is not None else 0.0

    adapter = Gemma4KVSharingSpliceAdapter.from_config(tc)
    global_phys = tuple(
        i for i in adapter.plan.physical_layer_indices if adapter.plan.layer_types[i] == "full_attention"
    )
    swa_phys = tuple(
        i for i in adapter.plan.physical_layer_indices if adapter.plan.layer_types[i] != "full_attention"
    )
    vram_gib = (
        round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)
        if torch.cuda.is_available() and str(device) != "cpu"
        else 0.0
    )
    meta = {
        "model_id": model_id,
        "dtype": str(next(tm.parameters()).dtype),
        "num_hidden_layers": adapter.plan.num_hidden_layers,
        "num_kv_shared_layers": adapter.plan.num_kv_shared_layers,
        "first_kv_shared_layer_idx": adapter.plan.first_kv_shared_layer_idx,
        "physical_global_layers": list(global_phys),
        "physical_swa_layers": list(swa_phys),
        "sliding_window": int(getattr(tc, "sliding_window", 512)),
        "cpu_ple": ple_info,
        "cpu_ple_max_diff": max_diff,
        "load_time_s": round(time.perf_counter() - t0, 2),
        "vram_allocated_gib": vram_gib,
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tokenizer, adapter, meta


def _apply_proportional_rope_torch_batched(k: Any, cos: Any, sin: Any, sign: float = 1.0) -> Any:
    """Apply proportional HF RoPE to `(B, S, H, D)` or `(S, H, D)` tensor with `(S, D)` cos/sin."""
    import torch

    half = k.shape[-1] // 2
    x1 = k[..., :half]
    x2 = k[..., half:]
    if k.ndim == 4:
        c = cos[None, :, None, :half].to(device=k.device, dtype=k.dtype)
        s = (sin[None, :, None, :half] * float(sign)).to(device=k.device, dtype=k.dtype)
    elif k.ndim == 3:
        c = cos[:, None, :half].to(device=k.device, dtype=k.dtype)
        s = (sin[:, None, :half] * float(sign)).to(device=k.device, dtype=k.dtype)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {tuple(k.shape)}")
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _decode_first_line_answer(tokenizer: Any, token_ids: Sequence[int]) -> str:
    text = tokenizer.decode(list(token_ids), skip_special_tokens=True).strip()
    if not text:
        return ""
    return text.splitlines()[0].strip()


def _prepare_model_task_cache(
    model: Any,
    tok: Any,
    adapter: Gemma4KVSharingSpliceAdapter,
    globals_tuple: tuple[int, ...],
    tasks: list[dict[str, Any]],
    device: Any,
    *,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
) -> list[dict[str, Any]]:
    """Extract per-task native Pre-RoPE KV, SWA 48-token seam cache, oracle logits,
    seam NLL, and High-DeltaNLL Post-RoPE Q tensors on `tasks`.
    """
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _extract_global_prerope_kv,
        _format_gemma4_prefix_and_query,
        _get_text_model,
        _make_hybrid_attention_mask,
    )

    tm = _get_text_model(model)
    tc = tm.config
    mdtype = next(tm.parameters()).dtype
    global_set = set(globals_tuple)

    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
        if isinstance(model.config.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in model.config.eos_token_id)
        else:
            eos_ids.add(int(model.config.eos_token_id))

    q_captured: dict[int, torch.Tensor] = {}
    q_hooks = []
    for li in globals_tuple:
        q_norm_mod = tm.layers[li].self_attn.q_norm

        def _make_q_hk(layer_i: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                q_captured[layer_i] = out.detach().float()

            return _hk

        q_hooks.append(q_norm_mod.register_forward_hook(_make_q_hk(li)))

    prepared: list[dict[str, Any]] = []
    try:
        for task in tasks:
            p_txt = task["prefix_text"]
            q_txt = task["query_text"]
            qa_txt = _qa_prompt_text(task)
            exp = task["expected_answer"]
            cont_txt = task["continuation_text"]

            tp_ids, tq_ids = _format_gemma4_prefix_and_query(tok, p_txt, q_txt)
            _, qa_tq_ids = _format_gemma4_prefix_and_query(tok, p_txt, qa_txt)
            cont_ids = tok.encode(cont_txt, add_special_tokens=False)[:32]
            eval_ids = tq_ids + cont_ids
            prefix_len = len(tp_ids)
            seam = min(int(seam_tokens), prefix_len)

            # 1. Native Pre-RoPE Global KV
            p_t = torch.tensor([tp_ids], dtype=torch.long, device=device)
            pre_np, rope_err = _extract_global_prerope_kv(model, adapter, globals_tuple, p_t)
            pre_kv_gpu = {
                li: (
                    torch.from_numpy(pre_np[li][0].astype(np.float32)).to(device),
                    torch.from_numpy(pre_np[li][1].astype(np.float32)).to(device),
                )
                for li in globals_tuple
            }

            # 2. Prefix + suffix RoPE cos/sin
            total_eval_len = prefix_len + len(eval_ids)
            with torch.inference_mode():
                dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=mdtype, device=device)
                pos_all = torch.arange(0, total_eval_len, dtype=torch.long, device=device).unsqueeze(0)
                cos_all, sin_all = tm.rotary_emb(dummy_h, pos_all, "full_attention")
                cos_pre = cos_all[0, :prefix_len].detach().float()
                sin_pre = sin_all[0, :prefix_len].detach().float()
                cos_suf = cos_all[0, prefix_len : total_eval_len - 1].detach().float()
                sin_suf = sin_all[0, prefix_len : total_eval_len - 1].detach().float()

            # 3. Oracle full forward on prefix + eval_ids
            q_captured.clear()
            full_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
            eval_targets = torch.tensor(eval_ids[1:], dtype=torch.long, device=device)
            with torch.inference_mode():
                out_ora = model(input_ids=full_t, use_cache=False)
                oracle_logits = out_ora.logits[0, prefix_len : total_eval_len - 1, :].detach().float()
                oracle_nll_tok = F.cross_entropy(oracle_logits, eval_targets, reduction="none")
                oracle_mean_nll = float(oracle_nll_tok.mean().item())
                oracle_ppl = math.exp(min(oracle_mean_nll, 20.0))

            q_suf_post: dict[int, torch.Tensor] = {}
            for li in globals_tuple:
                qt = q_captured[li][0]
                if qt.shape[0] != total_eval_len:
                    qt = qt.permute(1, 0, 2)
                qt_suf = qt[prefix_len : total_eval_len - 1]
                q_suf_post[li] = _apply_proportional_rope_torch_batched(qt_suf, cos_suf, sin_suf, sign=+1.0)
            q_captured.clear()

            # 4. Oracle QA greedy decode
            full_qa_t = torch.tensor([tp_ids + qa_tq_ids], dtype=torch.long, device=device)
            with torch.inference_mode():
                out_qa_ora = model(input_ids=full_qa_t, past_key_values=DynamicCache(config=tc), use_cache=True)
                nxt = int(torch.argmax(out_qa_ora.logits[0, -1, :]).item())
                gen = [nxt]
                cur_c = out_qa_ora.past_key_values
                cur_p = len(tp_ids) + len(qa_tq_ids)
                for _ in range(15):
                    if nxt in eos_ids:
                        break
                    step = model(
                        input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
                        position_ids=torch.tensor([[cur_p]], dtype=torch.long, device=device),
                        cache_position=torch.tensor([cur_p], dtype=torch.long, device=device),
                        past_key_values=cur_c,
                        use_cache=True,
                    )
                    nxt = int(torch.argmax(step.logits[0, -1, :]).item())
                    gen.append(nxt)
                    cur_c = step.past_key_values
                    cur_p += 1
                    decoded_so_far = tok.decode(gen, skip_special_tokens=True)
                    if "\n" in decoded_so_far:
                        break
            oracle_pred = _decode_first_line_answer(tok, gen)

            # 5. Seam-only forward on last `seam` prefix tokens + eval_ids (for High-DeltaNLL mask)
            seam_ids = tp_ids[prefix_len - seam :]
            seam_eval_t = torch.tensor([seam_ids + eval_ids], dtype=torch.long, device=device)
            seam_eval_pos = torch.arange(prefix_len - seam, total_eval_len, dtype=torch.long, device=device).unsqueeze(0)
            with torch.inference_mode():
                out_seam_eval = model(input_ids=seam_eval_t, position_ids=seam_eval_pos, use_cache=False)
                seam_logits = out_seam_eval.logits[0, seam : seam + len(eval_ids) - 1, :].detach().float()
                seam_nll_tok = F.cross_entropy(seam_logits, eval_targets, reduction="none")

            delta_nll = seam_nll_tok - oracle_nll_tok
            high_mask = delta_nll > HIGH_DELTA_NLL_THRESHOLD
            if int(high_mask.sum().item()) == 0:
                # Keep top-3 highest delta_nll tokens if none exceed 1.5 nats on this short eval slice
                top_idx = torch.topk(delta_nll, k=min(3, int(delta_nll.numel()))).indices
                high_mask = torch.zeros_like(delta_nll, dtype=torch.bool)
                high_mask[top_idx] = True

            # 6. Pre-compute ephemeral SWA 48-token seam KV cache (reused across all sweep configs!)
            seam_t = torch.tensor([seam_ids], dtype=torch.long, device=device)
            seam_pos = torch.arange(prefix_len - seam, prefix_len, dtype=torch.long, device=device).unsqueeze(0)
            with torch.inference_mode():
                seam_cache_out = model(
                    input_ids=seam_t,
                    position_ids=seam_pos,
                    past_key_values=DynamicCache(config=tc),
                    use_cache=True,
                )
            swa_seam_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for li in adapter.plan.physical_layer_indices:
                if li not in global_set:
                    sl = seam_cache_out.past_key_values.layers[li]
                    swa_seam_kv[li] = (sl.keys.detach().contiguous(), sl.values.detach().contiguous())

            # 7. Hybrid-native (theta=0, sigma=0) reference logits on eval_ids (separates SWA=48 seam from Global KV error)
            theta0_phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for li in adapter.plan.physical_layer_indices:
                if li in global_set:
                    k_post_0 = _apply_proportional_rope_torch_batched(pre_kv_gpu[li][0], cos_pre, sin_pre, sign=+1.0)
                    theta0_phys_kv[li] = (
                        k_post_0.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=mdtype).contiguous(),
                        pre_kv_gpu[li][1].permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=mdtype).contiguous(),
                    )
                else:
                    theta0_phys_kv[li] = swa_seam_kv[li]
            theta0_cache, _ = adapter.build_dynamic_cache(theta0_phys_kv, cache_cls=DynamicCache, config=tc)
            eval_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
            pos_ev = torch.arange(prefix_len, prefix_len + len(eval_ids), dtype=torch.long, device=device).unsqueeze(0)
            cpos_ev = torch.arange(prefix_len, prefix_len + len(eval_ids), dtype=torch.long, device=device)
            amask_ev = _make_hybrid_attention_mask(len(eval_ids), prefix_len, seam, device) if seam != prefix_len else None
            with torch.inference_mode():
                out_t0 = model(
                    input_ids=eval_t,
                    attention_mask=amask_ev,
                    position_ids=pos_ev,
                    cache_position=cpos_ev,
                    past_key_values=theta0_cache,
                    use_cache=False,
                )
                theta0_logits = out_t0.logits[0, :-1, :].detach().float()
                theta0_mean_nll = float(F.cross_entropy(theta0_logits, eval_targets, reduction="mean").item())
                theta0_ppl = math.exp(min(theta0_mean_nll, 20.0))

            del out_ora, out_qa_ora, out_seam_eval, seam_cache_out, out_t0, theta0_cache, theta0_phys_kv
            prepared.append(
                {
                    "task_id": task["task_id"],
                    "file_id": task["file_id"],
                    "expected_answer": exp,
                    "tp_ids": tp_ids,
                    "tq_ids": tq_ids,
                    "qa_tq_ids": qa_tq_ids,
                    "eval_ids": eval_ids,
                    "eval_targets": eval_targets,
                    "prefix_len": prefix_len,
                    "seam_len": seam,
                    "rope_parity_err": rope_err,
                    "pre_kv": pre_kv_gpu,
                    "cos_pre": cos_pre,
                    "sin_pre": sin_pre,
                    "swa_seam_kv": swa_seam_kv,
                    "oracle_logits": oracle_logits,
                    "oracle_ppl": oracle_ppl,
                    "theta0_logits": theta0_logits,
                    "theta0_ppl": theta0_ppl,
                    "oracle_pred": oracle_pred,
                    "oracle_strict_em": int(check_strict_em(oracle_pred, exp)),
                    "oracle_norm_em": int(check_normalized_em(oracle_pred, exp)),
                    "high_delta_count_gt15": int((delta_nll > HIGH_DELTA_NLL_THRESHOLD).sum().item()),
                    "q_suf_high_post": {li: q_suf_post[li][high_mask].detach() for li in globals_tuple},
                }
            )
    finally:
        for h in q_hooks:
            h.remove()

    return prepared


def _evaluate_perturbed_kv_configs_on_model(
    model: Any,
    tok: Any,
    adapter: Gemma4KVSharingSpliceAdapter,
    globals_tuple: tuple[int, ...],
    prepared_tasks: list[dict[str, Any]],
    config_specs: list[dict[str, Any]],
    device: Any,
    *,
    batch_size: int = 8,
    verify_batch_parity: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate a list of Global KV perturbation specs on `prepared_tasks` using batched inference.

    Each `config_spec` provides `build_kv(task_dict) -> dict[li, (k_pre, v_pre)]` where `k_pre, v_pre`
    have shape `(S_pre, n_kv, d)`.
    """
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _get_text_model,
        _make_hybrid_attention_mask,
    )
    from scripts.measure_platos_cave import key_topk_rank_survival

    tm = _get_text_model(model)
    tc = tm.config
    mdtype = next(tm.parameters()).dtype
    global_set = set(globals_tuple)

    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
        if isinstance(model.config.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in model.config.eos_token_id)
        else:
            eos_ids.add(int(model.config.eos_token_id))

    # Precompute native Post-RoPE keys per task for Top-5 rank survival
    nat_post_k_by_task: list[dict[int, torch.Tensor]] = []
    for tinfo in prepared_tasks:
        nat_post_k_by_task.append(
            {
                li: _apply_proportional_rope_torch_batched(
                    tinfo["pre_kv"][li][0], tinfo["cos_pre"], tinfo["sin_pre"], sign=+1.0
                )
                for li in globals_tuple
            }
        )

    # Accumulators per config index
    acc: list[dict[str, Any]] = [
        {
            "strict_hits": 0,
            "norm_hits": 0,
            "kls_oracle": [],
            "kls_theta0": [],
            "ppls": [],
            "delta_ppls": [],
            "delta_ppls_theta0": [],
            "top5_surv_by_layer": {li: [] for li in globals_tuple},
        }
        for _ in config_specs
    ]

    def _run_batch(t_idx: int, tinfo: dict[str, Any], sub_indices: list[int]) -> list[dict[str, Any]]:
        b_sz = len(sub_indices)
        prefix_len = tinfo["prefix_len"]
        seam_len = tinfo["seam_len"]
        eval_ids = tinfo["eval_ids"]
        qa_tq_ids = tinfo["qa_tq_ids"]
        cos_pre = tinfo["cos_pre"]
        sin_pre = tinfo["sin_pre"]

        # Build batched Hybrid DynamicCache
        phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        built_kvs = [config_specs[ci]["build_kv"](tinfo) for ci in sub_indices]

        for li in adapter.plan.physical_layer_indices:
            if li in global_set:
                k_pre_b = torch.stack([kv[li][0] for kv in built_kvs], dim=0)  # (B, S, n_kv, d)
                v_pre_b = torch.stack([kv[li][1] for kv in built_kvs], dim=0)
                k_post_b = _apply_proportional_rope_torch_batched(k_pre_b, cos_pre, sin_pre, sign=+1.0)
                phys_kv[li] = (
                    k_post_b.permute(0, 2, 1, 3).to(device=device, dtype=mdtype).contiguous(),
                    v_pre_b.permute(0, 2, 1, 3).to(device=device, dtype=mdtype).contiguous(),
                )
            else:
                sk, sv = tinfo["swa_seam_kv"][li]
                phys_kv[li] = (
                    sk.expand(b_sz, -1, -1, -1).contiguous(),
                    sv.expand(b_sz, -1, -1, -1).contiguous(),
                )

        # Pass 1: Full-Seq KL + Delta_PPL on `eval_ids`
        cache_eval, _ = adapter.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=tc)
        e_t = torch.tensor([eval_ids], dtype=torch.long, device=device).expand(b_sz, -1)
        pos_e = torch.arange(prefix_len, prefix_len + len(eval_ids), dtype=torch.long, device=device).unsqueeze(0).expand(b_sz, -1)
        cpos_e = torch.arange(prefix_len, prefix_len + len(eval_ids), dtype=torch.long, device=device)
        amask_e = _make_hybrid_attention_mask(len(eval_ids), prefix_len, seam_len, device) if seam_len != prefix_len else None

        with torch.inference_mode():
            out_e = model(
                input_ids=e_t,
                attention_mask=amask_e,
                position_ids=pos_e,
                cache_position=cpos_e,
                past_key_values=cache_eval,
                use_cache=False,
            )
            logits_e = out_e.logits[:, :-1, :].float()  # (B, T_e-1, V)
            ora_l = tinfo["oracle_logits"].unsqueeze(0).expand(b_sz, -1, -1)
            log_p_arm = F.log_softmax(logits_e, dim=-1)
            p_ora = F.softmax(ora_l, dim=-1)
            log_p_ora = F.log_softmax(ora_l, dim=-1)
            kl_b = (p_ora * (log_p_ora - log_p_arm)).sum(dim=-1).mean(dim=-1)  # (B,)

            t0_l = tinfo["theta0_logits"].unsqueeze(0).expand(b_sz, -1, -1)
            p_t0 = F.softmax(t0_l, dim=-1)
            log_p_t0 = F.log_softmax(t0_l, dim=-1)
            kl_t0_b = (p_t0 * (log_p_t0 - log_p_arm)).sum(dim=-1).mean(dim=-1)  # (B,)

            tgt_e = tinfo["eval_targets"].unsqueeze(0).expand(b_sz, -1)
            nll_b = F.cross_entropy(
                logits_e.reshape(-1, logits_e.shape[-1]),
                tgt_e.reshape(-1),
                reduction="none",
            ).reshape(b_sz, -1).mean(dim=-1)

        del cache_eval, out_e

        # Pass 2: Batched greedy decode on `qa_tq_ids` (Strict Code QA EM)
        # Clone phys_kv views for decode cache mutation
        phys_kv_qa = {li: (k.clone(), v.clone()) for li, (k, v) in phys_kv.items()}
        cache_qa, _ = adapter.build_dynamic_cache(phys_kv_qa, cache_cls=DynamicCache, config=tc)
        q_t = torch.tensor([qa_tq_ids], dtype=torch.long, device=device).expand(b_sz, -1)
        pos_q = torch.arange(prefix_len, prefix_len + len(qa_tq_ids), dtype=torch.long, device=device).unsqueeze(0).expand(b_sz, -1)
        cpos_q = torch.arange(prefix_len, prefix_len + len(qa_tq_ids), dtype=torch.long, device=device)
        amask_q = _make_hybrid_attention_mask(len(qa_tq_ids), prefix_len, seam_len, device) if seam_len != prefix_len else None

        gen_tokens: list[list[int]] = [[] for _ in range(b_sz)]
        finished = [False] * b_sz
        with torch.inference_mode():
            out_q = model(
                input_ids=q_t,
                attention_mask=amask_q,
                position_ids=pos_q,
                cache_position=cpos_q,
                past_key_values=cache_qa,
                use_cache=True,
            )
            nxt = torch.argmax(out_q.logits[:, -1, :], dim=-1)  # (B,)
            for bi in range(b_sz):
                tok_id = int(nxt[bi].item())
                gen_tokens[bi].append(tok_id)
                if tok_id in eos_ids:
                    finished[bi] = True

            cur_cache = out_q.past_key_values
            cur_pos = prefix_len + len(qa_tq_ids)
            cur_full_past = prefix_len + len(qa_tq_ids)
            cur_swa_past = seam_len + len(qa_tq_ids)

            for _ in range(15):
                if all(finished):
                    break
                step_mask = (
                    _make_hybrid_attention_mask(1, cur_full_past, cur_swa_past, device)
                    if seam_len != prefix_len
                    else None
                )
                step_out = model(
                    input_ids=nxt.unsqueeze(1),
                    attention_mask=step_mask,
                    position_ids=torch.full((b_sz, 1), cur_pos, dtype=torch.long, device=device),
                    cache_position=torch.tensor([cur_pos], dtype=torch.long, device=device),
                    past_key_values=cur_cache,
                    use_cache=True,
                )
                nxt = torch.argmax(step_out.logits[:, -1, :], dim=-1)
                for bi in range(b_sz):
                    if not finished[bi]:
                        tok_id = int(nxt[bi].item())
                        gen_tokens[bi].append(tok_id)
                        if tok_id in eos_ids or "\n" in tok.decode(gen_tokens[bi], skip_special_tokens=True):
                            finished[bi] = True
                cur_cache = step_out.past_key_values
                cur_pos += 1
                cur_full_past += 1
                cur_swa_past += 1

        del cache_qa, out_q, phys_kv, phys_kv_qa

        batch_rows: list[dict[str, Any]] = []
        for bi, ci in enumerate(sub_indices):
            pred = _decode_first_line_answer(tok, gen_tokens[bi])
            kl_val = float(kl_b[bi].item())
            nll_val = float(nll_b[bi].item())
            ppl_val = math.exp(min(nll_val, 20.0))

            surv_map: dict[int, float] = {}
            if config_specs[ci].get("measure_top5", False):
                for li in globals_tuple:
                    k_post_hat = _apply_proportional_rope_torch_batched(
                        built_kvs[bi][li][0], cos_pre, sin_pre, sign=+1.0
                    )
                    surv_map[li] = key_topk_rank_survival(
                        tinfo["q_suf_high_post"][li],
                        k_post_hat,
                        nat_post_k_by_task[t_idx][li],
                        k=5,
                    )

            batch_rows.append(
                {
                    "pred": pred,
                    "kl": kl_val,
                    "kl_theta0": float(kl_t0_b[bi].item()),
                    "ppl": ppl_val,
                    "delta_ppl": ppl_val - tinfo["oracle_ppl"],
                    "delta_ppl_theta0": ppl_val - tinfo["theta0_ppl"],
                    "surv_map": surv_map,
                }
            )
        return batch_rows

    # Verify B>1 vs B=1 exact parity on task 0 (checks both item 0 and item 1 in full batch)
    if verify_batch_parity and batch_size > 1 and len(config_specs) >= 2:
        r_s0 = _run_batch(0, prepared_tasks[0], [0])[0]
        r_s1 = _run_batch(0, prepared_tasks[0], [1])[0]
        test_sub = list(range(min(batch_size, len(config_specs))))
        r_bat = _run_batch(0, prepared_tasks[0], test_sub)
        kl_diff = max(abs(r_s0["kl"] - r_bat[0]["kl"]), abs(r_s1["kl"] - r_bat[1]["kl"]))
        if kl_diff > 5e-2 or r_s0["pred"] != r_bat[0]["pred"] or r_s1["pred"] != r_bat[1]["pred"]:
            _log(
                f"Batch parity warning (kl_diff={kl_diff:.4f}, pred0={r_s0['pred']!r} vs {r_bat[0]['pred']!r}, "
                f"pred1={r_s1['pred']!r} vs {r_bat[1]['pred']!r}); falling back to batch_size=1"
            )
            batch_size = 1
        else:
            _log(f"Batched B={len(test_sub)} parity verified on task 0 (max_kl_diff={kl_diff:.6f}, pred0={r_s0['pred']!r})")

    for t_idx, tinfo in enumerate(prepared_tasks):
        exp = tinfo["expected_answer"]
        for start in range(0, len(config_specs), batch_size):
            sub_idx = list(range(start, min(len(config_specs), start + batch_size)))
            rows = _run_batch(t_idx, tinfo, sub_idx)
            for ci, row in zip(sub_idx, rows):
                acc[ci]["strict_hits"] += int(check_strict_em(row["pred"], exp))
                acc[ci]["norm_hits"] += int(check_normalized_em(row["pred"], exp))
                acc[ci]["kls_oracle"].append(row["kl"])
                acc[ci]["kls_theta0"].append(row["kl_theta0"])
                acc[ci]["ppls"].append(row["ppl"])
                acc[ci]["delta_ppls"].append(row["delta_ppl"])
                acc[ci]["delta_ppls_theta0"].append(row["delta_ppl_theta0"])
                for li, sv in row["surv_map"].items():
                    acc[ci]["top5_surv_by_layer"][li].append(sv)

    n_tasks = max(1, len(prepared_tasks))
    summaries: list[dict[str, Any]] = []
    for ci, spec in enumerate(config_specs):
        rec = acc[ci]
        out: dict[str, Any] = {
            **spec.get("meta", {}),
            "n_tasks": n_tasks,
            "code_qa_strict_em": round(rec["strict_hits"] / n_tasks, 4),
            "code_qa_normalized_em": round(rec["norm_hits"] / n_tasks, 4),
            "full_seq_kl_vs_oracle": round(float(np.mean(rec["kls_oracle"])), 6),
            "full_seq_kl_vs_theta0": round(float(np.mean(rec["kls_theta0"])), 6),
            "mean_ppl": round(float(np.mean(rec["ppls"])), 4),
            "delta_ppl": round(float(np.mean(rec["delta_ppls"])), 4),
            "delta_ppl_vs_theta0": round(float(np.mean(rec["delta_ppls_theta0"])), 4),
        }
        if spec.get("measure_top5", False):
            per_l_surv = {
                str(li): round(float(np.mean(rec["top5_surv_by_layer"][li])), 4)
                for li in globals_tuple
                if rec["top5_surv_by_layer"][li]
            }
            perturbed_layers = spec.get("perturbed_layers", globals_tuple)
            pert_vals = [
                float(np.mean(rec["top5_surv_by_layer"][li]))
                for li in perturbed_layers
                if rec["top5_surv_by_layer"][li]
            ]
            out["high_delta_top5_survival_mean"] = round(float(np.mean(pert_vals)), 4) if pert_vals else None
            out["high_delta_top5_survival_per_layer"] = per_l_surv
        summaries.append(out)
    return summaries


def _run_axes_1_to_3_for_model(
    *,
    role_tag: str,
    model_id: str,
    tasks: list[dict[str, Any]],
    device: Any,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    batch_size: int = 8,
    seed: int = 2300,
) -> dict[str, Any]:
    """Load ONE Gemma-4 model (CPU-PLE Pure BF16), run Axes 1, 2, 3, extract Pre-RoPE KV
    on CPU for Axis 4, and unload cleanly before returning.
    """
    import torch

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    t0 = time.perf_counter()
    model, tok, adapter, meta = load_gemma4_bf16_cpu_ple(model_id, device)
    globals_tuple = tuple(int(x) for x in meta["physical_global_layers"])
    tm = _get_text_model(model)

    # Axis 1: Consumer-aggregated W_O^T W_O spectrum
    _log(f"[{role_tag}] Computing Axis 1 consumer-aggregated W_O^T W_O spectrum...")
    axis1 = compute_consumer_gram_and_spectrum(model, globals_tuple)
    _log(f"[{role_tag}] Consumer counts: {axis1['consumer_counts']}")

    # Prepare 10 tasks
    _log(f"[{role_tag}] Preparing {len(tasks)} held-out tasks (Pre-RoPE KV, SWA seam, oracle, high-dNLL Q)...")
    prepared = _prepare_model_task_cache(
        model, tok, adapter, globals_tuple, tasks, device, seam_tokens=seam_tokens
    )

    oracle_strict_em = round(sum(t["oracle_strict_em"] for t in prepared) / len(prepared), 4)
    oracle_norm_em = round(sum(t["oracle_norm_em"] for t in prepared) / len(prepared), 4)
    oracle_ppl = round(float(np.mean([t["oracle_ppl"] for t in prepared])), 4)
    high_dnll_counts = [t["high_delta_count_gt15"] for t in prepared]
    _log(
        f"[{role_tag}] Oracle baseline: StrictEM={oracle_strict_em:.2%} NormEM={oracle_norm_em:.2%} "
        f"PPL={oracle_ppl:.2f} | high-dNLL(>1.5) tokens={high_dnll_counts}"
    )

    # Prepare Haar SO(d_k) bases (Axis 2) & unit subspace noise (Axis 3)
    d_k = int(prepared[0]["pre_kv"][globals_tuple[0]][0].shape[-1])
    n_kv = int(prepared[0]["pre_kv"][globals_tuple[0]][0].shape[1])
    q_bases = {
        li: make_haar_orthogonal_basis(n_kv, d_k, seed=seed + idx * 31, device=device)
        for idx, li in enumerate(globals_tuple)
    }

    unit_noises_by_task: list[dict[str, dict[int, torch.Tensor]]] = []
    for t_idx, tinfo in enumerate(prepared):
        sub_map: dict[str, dict[int, torch.Tensor]] = {}
        for sub_idx, sub_name in enumerate(VALUE_SUBSPACES):
            sub_map[sub_name] = {
                li: make_subspace_unit_noise(
                    tinfo["pre_kv"][li][1],
                    axis1["evecs_bank"][li],
                    sub_name,
                    seed=seed + 10000 + t_idx * 100 + li * 7 + sub_idx,
                )
                for li in globals_tuple
            }
        unit_noises_by_task.append(sub_map)

    # Map task_id -> index for noise lookup
    task_id_to_idx = {t["task_id"]: i for i, t in enumerate(prepared)}

    # Build sweep configs: baseline (theta=0 / sigma=0), Axis 2 (joint + per-layer), Axis 3 (joint + per-layer)
    config_specs: list[dict[str, Any]] = []

    # Index 0: Native Hybrid Baseline (theta=0, sigma=0)
    config_specs.append(
        {
            "kind": "baseline",
            "measure_top5": True,
            "perturbed_layers": globals_tuple,
            "meta": {"kind": "baseline", "theta_deg": 0.0, "sigma": 0.0},
            "build_kv": lambda tinfo: {li: tinfo["pre_kv"][li] for li in globals_tuple},
        }
    )

    # Axis 2: Joint and per-layer non-zero angles
    for th in THETAS_DEG:
        if th == 0.0:
            continue
        config_specs.append(
            {
                "kind": "axis2_joint",
                "measure_top5": True,
                "perturbed_layers": globals_tuple,
                "meta": {"kind": "axis2_joint", "theta_deg": th},
                "build_kv": (
                    lambda tinfo, ang=th: {
                        li: (apply_so_dk_rotation(tinfo["pre_kv"][li][0], q_bases[li], ang), tinfo["pre_kv"][li][1])
                        for li in globals_tuple
                    }
                ),
            }
        )
        for target_li in globals_tuple:
            config_specs.append(
                {
                    "kind": "axis2_layer",
                    "measure_top5": True,
                    "perturbed_layers": (target_li,),
                    "meta": {"kind": "axis2_layer", "layer": target_li, "theta_deg": th},
                    "build_kv": (
                        lambda tinfo, ang=th, tli=target_li: {
                            li: (
                                apply_so_dk_rotation(tinfo["pre_kv"][li][0], q_bases[li], ang)
                                if li == tli
                                else tinfo["pre_kv"][li][0],
                                tinfo["pre_kv"][li][1],
                            )
                            for li in globals_tuple
                        }
                    ),
                }
            )

    # Axis 3: Joint and per-layer non-zero sigmas across all 4 subspaces
    for sub_name in VALUE_SUBSPACES:
        for sig in NOISE_SIGMAS:
            if sig == 0.0:
                continue
            config_specs.append(
                {
                    "kind": "axis3_joint",
                    "measure_top5": False,
                    "meta": {"kind": "axis3_joint", "subspace": sub_name, "sigma": sig},
                    "build_kv": (
                        lambda tinfo, sname=sub_name, s_val=sig: {
                            li: (
                                tinfo["pre_kv"][li][0],
                                tinfo["pre_kv"][li][1]
                                + float(s_val) * unit_noises_by_task[task_id_to_idx[tinfo["task_id"]]][sname][li],
                            )
                            for li in globals_tuple
                        }
                    ),
                }
            )
            for target_li in globals_tuple:
                config_specs.append(
                    {
                        "kind": "axis3_layer",
                        "measure_top5": False,
                        "meta": {"kind": "axis3_layer", "subspace": sub_name, "layer": target_li, "sigma": sig},
                        "build_kv": (
                            lambda tinfo, sname=sub_name, s_val=sig, tli=target_li: {
                                li: (
                                    tinfo["pre_kv"][li][0],
                                    (
                                        tinfo["pre_kv"][li][1]
                                        + float(s_val)
                                        * unit_noises_by_task[task_id_to_idx[tinfo["task_id"]]][sname][li]
                                    )
                                    if li == tli
                                    else tinfo["pre_kv"][li][1],
                                )
                                for li in globals_tuple
                            }
                        ),
                    }
                )

    _log(f"[{role_tag}] Running {len(config_specs)} sweep configs across {len(prepared)} tasks (batch_size={batch_size})...")
    sweep_res = _evaluate_perturbed_kv_configs_on_model(
        model,
        tok,
        adapter,
        globals_tuple,
        prepared,
        config_specs,
        device,
        batch_size=batch_size,
        verify_batch_parity=True,
    )

    baseline_row = sweep_res[0]
    _log(
        f"[{role_tag}] Hybrid Native (theta=0, sigma=0): StrictEM={baseline_row['code_qa_strict_em']:.2%} "
        f"KL={baseline_row['full_seq_kl_vs_oracle']:.4f} dPPL={baseline_row['delta_ppl']:+.2f}"
    )

    # Assemble Axis 2 results
    axis2_joint: list[dict[str, Any]] = [
        {
            "theta_deg": 0.0,
            "code_qa_strict_em": baseline_row["code_qa_strict_em"],
            "code_qa_normalized_em": baseline_row["code_qa_normalized_em"],
            "full_seq_kl_vs_oracle": baseline_row["full_seq_kl_vs_oracle"],
            "full_seq_kl_vs_theta0": 0.0,
            "mean_ppl": baseline_row["mean_ppl"],
            "delta_ppl": baseline_row["delta_ppl"],
            "delta_ppl_vs_theta0": 0.0,
            "high_delta_top5_survival_mean": baseline_row["high_delta_top5_survival_mean"],
            "high_delta_top5_survival_per_layer": baseline_row["high_delta_top5_survival_per_layer"],
        }
    ]
    axis2_per_layer: dict[str, list[dict[str, Any]]] = {
        str(li): [
            {
                "theta_deg": 0.0,
                "code_qa_strict_em": baseline_row["code_qa_strict_em"],
                "code_qa_normalized_em": baseline_row["code_qa_normalized_em"],
                "full_seq_kl_vs_oracle": baseline_row["full_seq_kl_vs_oracle"],
                "full_seq_kl_vs_theta0": 0.0,
                "mean_ppl": baseline_row["mean_ppl"],
                "delta_ppl": baseline_row["delta_ppl"],
                "delta_ppl_vs_theta0": 0.0,
                "high_delta_top5_survival_mean": baseline_row["high_delta_top5_survival_per_layer"].get(str(li)),
            }
        ]
        for li in globals_tuple
    }

    axis3_joint: dict[str, list[dict[str, Any]]] = {
        sub: [
            {
                "sigma": 0.0,
                "code_qa_strict_em": baseline_row["code_qa_strict_em"],
                "code_qa_normalized_em": baseline_row["code_qa_normalized_em"],
                "full_seq_kl_vs_oracle": baseline_row["full_seq_kl_vs_oracle"],
                "full_seq_kl_vs_theta0": 0.0,
                "mean_ppl": baseline_row["mean_ppl"],
                "delta_ppl": baseline_row["delta_ppl"],
                "delta_ppl_vs_theta0": 0.0,
            }
        ]
        for sub in VALUE_SUBSPACES
    }
    axis3_per_layer: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(li): {
            sub: [
                {
                    "sigma": 0.0,
                    "code_qa_strict_em": baseline_row["code_qa_strict_em"],
                    "code_qa_normalized_em": baseline_row["code_qa_normalized_em"],
                    "full_seq_kl_vs_oracle": baseline_row["full_seq_kl_vs_oracle"],
                    "full_seq_kl_vs_theta0": 0.0,
                    "mean_ppl": baseline_row["mean_ppl"],
                    "delta_ppl": baseline_row["delta_ppl"],
                    "delta_ppl_vs_theta0": 0.0,
                }
            ]
            for sub in VALUE_SUBSPACES
        }
        for li in globals_tuple
    }

    for row in sweep_res[1:]:
        kind = row["kind"]
        if kind == "axis2_joint":
            axis2_joint.append(row)
        elif kind == "axis2_layer":
            axis2_per_layer[str(row["layer"])].append(row)
        elif kind == "axis3_joint":
            axis3_joint[row["subspace"]].append(row)
        elif kind == "axis3_layer":
            axis3_per_layer[str(row["layer"])][row["subspace"]].append(row)

    axis2_joint_boundary = summarize_theta_boundary(axis2_joint)
    axis2_layer_boundaries = {
        str(li): summarize_theta_boundary(axis2_per_layer[str(li)]) for li in globals_tuple
    }

    axis3_joint_cliffs = {sub: summarize_sigma_cliff(axis3_joint[sub]) for sub in VALUE_SUBSPACES}
    axis3_joint_anisotropy = compute_anisotropy_ratios(axis3_joint_cliffs)

    axis3_layer_cliffs: dict[str, Any] = {}
    axis3_layer_anisotropy: dict[str, Any] = {}
    for li in globals_tuple:
        s_li = str(li)
        axis3_layer_cliffs[s_li] = {
            sub: summarize_sigma_cliff(axis3_per_layer[s_li][sub]) for sub in VALUE_SUBSPACES
        }
        axis3_layer_anisotropy[s_li] = compute_anisotropy_ratios(axis3_layer_cliffs[s_li])

    # Export CPU Pre-RoPE KV & evecs for Axis 4
    cpu_pre_kv_by_task = [
        {
            "task_id": t["task_id"],
            "pre_kv": {
                li: (t["pre_kv"][li][0].detach().cpu().half(), t["pre_kv"][li][1].detach().cpu().half())
                for li in globals_tuple
            },
        }
        for t in prepared
    ]

    del model, tm, prepared, unit_noises_by_task, q_bases
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "role": role_tag,
        "model_id": model_id,
        "meta": meta,
        "globals": list(globals_tuple),
        "oracle_baseline": {
            "code_qa_strict_em": oracle_strict_em,
            "code_qa_normalized_em": oracle_norm_em,
            "mean_ppl": oracle_ppl,
            "high_delta_nll_tokens_per_task": high_dnll_counts,
            "high_delta_nll_tokens_total": sum(high_dnll_counts),
        },
        "hybrid_native_baseline": baseline_row,
        "axis1_spectrum": {
            "consumer_counts": {str(k): v for k, v in axis1["consumer_counts"].items()},
            "layers": axis1["spectrum_by_layer"],
        },
        "axis2_key_angular_cave": {
            "joint_sweep": sorted(axis2_joint, key=lambda r: r["theta_deg"]),
            "joint_boundary": axis2_joint_boundary,
            "per_layer_sweeps": {
                k: sorted(v, key=lambda r: r["theta_deg"]) for k, v in axis2_per_layer.items()
            },
            "per_layer_boundaries": axis2_layer_boundaries,
        },
        "axis3_value_subspace_cave": {
            "joint_sweeps": {
                sub: sorted(axis3_joint[sub], key=lambda r: r["sigma"]) for sub in VALUE_SUBSPACES
            },
            "joint_cliffs": axis3_joint_cliffs,
            "joint_anisotropy": axis3_joint_anisotropy,
            "per_layer_sweeps": {
                lk: {sub: sorted(axis3_per_layer[lk][sub], key=lambda r: r["sigma"]) for sub in VALUE_SUBSPACES}
                for lk in axis3_per_layer
            },
            "per_layer_cliffs": axis3_layer_cliffs,
            "per_layer_anisotropy": axis3_layer_anisotropy,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
        # Transient CPU buffers consumed by Axis 4 (stripped before JSON serialization)
        "_cpu_pre_kv": cpu_pre_kv_by_task,
        "_evecs_bank": {li: axis1["evecs_bank"][li].cpu() for li in globals_tuple},
    }


# ---------------------------------------------------------------------------
# 6. Axis 4 — Overlay `v2.2.9-trickshot` Coordinates & Live Mounted Eval
# ---------------------------------------------------------------------------


def _load_trickshot_spoke(ckpt_path: Path, device: Any) -> Any:
    import torch

    from kvhawk.light.trickshot import TrickshotKVKeySpoke, TrickshotSpokeConfig

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    schema = sd.get("schema", "")
    if schema != "kvhawk.kvkey_trickshot/v1.0":
        raise ValueError(f"Expected kvhawk.kvkey_trickshot/v1.0 in {ckpt_path}, got {schema!r}")
    spoke = TrickshotKVKeySpoke(TrickshotSpokeConfig.from_dict(sd["config"]))
    spoke.load_fp16_state_dict(sd)
    spoke.to(device).eval()
    return spoke


def _run_axis4_trickshot_overlay(
    *,
    e2b_ckpt: Path,
    e4b_ckpt: Path,
    e2b_res: dict[str, Any],
    e4b_res: dict[str, Any],
    tasks: list[dict[str, Any]],
    device: Any,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Compute exact per-layer (theta_eff, sigma_active, sigma_null) coordinates for
    `v2.2.9-trickshot` checkpoints, evaluate live mounted EM / KL / Delta_PPL / Top-5
    survival on both E2B & E4B, and overlay against the empirical Cave boundary.
    """
    import torch

    from benchmarks.v221.train_eval_kvlight_mlp_spoke import _transfer_prerope_mlp_eval

    e2b_spoke = _load_trickshot_spoke(e2b_ckpt, device)
    e4b_spoke = _load_trickshot_spoke(e4b_ckpt, device)

    e2b_pre = e2b_res["_cpu_pre_kv"]
    e4b_pre = e4b_res["_cpu_pre_kv"]
    e2b_evecs = e2b_res["_evecs_bank"]
    e4b_evecs = e4b_res["_evecs_bank"]

    def _compute_transfer_and_coords(
        dir_name: str,
        donor_pre_list: list[dict[str, Any]],
        donor_spoke: Any,
        tgt_pre_list: list[dict[str, Any]],
        tgt_spoke: Any,
        tgt_globals: list[int],
        tgt_evecs: dict[int, Any],
        tgt_res: dict[str, Any],
        quant3: bool,
    ) -> tuple[list[dict[int, tuple[np.ndarray, np.ndarray]]], dict[str, Any]]:
        transferred_list: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
        payload_bytes_list: list[int] = []
        per_layer_acc: dict[int, list[dict[str, float]]] = {li: [] for li in tgt_globals}

        for idx in range(len(tasks)):
            d_np = {
                li: (
                    donor_pre_list[idx]["pre_kv"][li][0].numpy(),
                    donor_pre_list[idx]["pre_kv"][li][1].numpy(),
                )
                for li in donor_pre_list[idx]["pre_kv"]
            }
            hat_np, _, p_bytes = _transfer_prerope_mlp_eval(
                d_np, donor_spoke, tgt_spoke, quantize_3bit=quant3, device=device
            )
            transferred_list.append(hat_np)
            payload_bytes_list.append(p_bytes)

            for li in tgt_globals:
                k_hat = torch.from_numpy(hat_np[li][0].astype(np.float32))
                v_hat = torch.from_numpy(hat_np[li][1].astype(np.float32))
                k_nat = tgt_pre_list[idx]["pre_kv"][li][0].float()
                v_nat = tgt_pre_list[idx]["pre_kv"][li][1].float()
                k_err = compute_k_angular_error_deg(k_hat, k_nat)
                v_err = decompose_v_error_sigma(v_hat, v_nat, tgt_evecs[li])
                per_layer_acc[li].append({**k_err, **v_err})

        k_bounds_l = tgt_res["axis2_key_angular_cave"]["per_layer_boundaries"]
        k_bound_j = tgt_res["axis2_key_angular_cave"]["joint_boundary"]
        v_cliffs_l = tgt_res["axis3_value_subspace_cave"]["per_layer_cliffs"]
        v_cliffs_j = tgt_res["axis3_value_subspace_cave"]["joint_cliffs"]

        layer_summary: dict[str, Any] = {}
        for li in tgt_globals:
            s_li = str(li)
            rows = per_layer_acc[li]
            mean_rec = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

            th_eff = mean_rec["theta_eff_arccos_mean_deg"]
            sig_act = mean_rec["sigma_active"]
            sig_null = mean_rec["sigma_null"]

            k_max_l = (
                k_bounds_l[s_li].get("theta_max_grid_both_vs_theta0_deg")
                or k_bounds_l[s_li]["theta_max_grid_both_deg"]
            )
            k_max_j = (
                k_bound_j.get("theta_max_grid_both_vs_theta0_deg")
                or k_bound_j["theta_max_grid_both_deg"]
            )
            v_act_cliff_l = (
                v_cliffs_l[s_li]["top25_active"].get("sigma_interp_both_vs_theta0")
                or v_cliffs_l[s_li]["top25_active"]["sigma_interp_both"]
                or v_cliffs_l[s_li]["top25_active"].get("sigma_cliff_grid_both_vs_theta0")
                or v_cliffs_l[s_li]["top25_active"]["sigma_cliff_grid_both"]
                or 2.0
            )
            v_act_cliff_j = (
                v_cliffs_j["top25_active"].get("sigma_interp_both_vs_theta0")
                or v_cliffs_j["top25_active"]["sigma_interp_both"]
                or v_cliffs_j["top25_active"].get("sigma_cliff_grid_both_vs_theta0")
                or v_cliffs_j["top25_active"]["sigma_cliff_grid_both"]
            )

            layer_summary[s_li] = {
                "mean_cos_k": round(mean_rec["mean_cos_k"], 4),
                "theta_eff_deg": round(th_eff, 2),
                "theta_eff_token_mean_deg": round(mean_rec["theta_eff_token_mean_deg"], 2),
                "k_norm_ratio": round(mean_rec["k_norm_ratio"], 4),
                "sigma_active": round(sig_act, 4),
                "sigma_null": round(sig_null, 4),
                "sigma_deep_null": round(mean_rec["sigma_deep_null"], 4),
                "sigma_total": round(mean_rec["sigma_total"], 4),
                "active_err_frac": round(mean_rec["active_err_frac"], 4),
                "nullspace_err_frac": round(mean_rec["nullspace_err_frac"], 4),
                "cave_boundary_overlay": {
                    "layer_theta_max_deg": k_max_l,
                    "joint_theta_max_deg": k_max_j,
                    "theta_overshoot_vs_layer": round(th_eff / max(k_max_l, 1e-3), 2),
                    "theta_overshoot_vs_joint": round(th_eff / max(k_max_j, 1e-3), 2),
                    "inside_layer_k_cave": bool(th_eff <= k_max_l),
                    "inside_joint_k_cave": bool(th_eff <= k_max_j),
                    "layer_sigma_active_cliff": v_act_cliff_l,
                    "joint_sigma_active_cliff": v_act_cliff_j,
                    "sigma_active_overshoot_vs_layer": round(sig_act / max(float(v_act_cliff_l), 1e-4), 2),
                    "sigma_active_overshoot_vs_joint": round(sig_act / max(float(v_act_cliff_j), 1e-4), 2),
                    "inside_layer_v_active_cave": bool(sig_act <= float(v_act_cliff_l)),
                    "inside_joint_v_active_cave": bool(sig_act <= float(v_act_cliff_j)),
                    "inside_2d_cave": bool(th_eff <= k_max_j and sig_act <= float(v_act_cliff_j)),
                },
            }

        return transferred_list, {
            "direction": dir_name,
            "precision": "3bit" if quant3 else "bf16",
            "mean_wire_bytes": int(round(float(np.mean(payload_bytes_list)))),
            "per_layer_coordinates": layer_summary,
        }

    # Build transfers for all 4 direction x precision pairs
    transfers: dict[str, tuple[list[dict[int, tuple[np.ndarray, np.ndarray]]], dict[str, Any]]] = {}
    for dir_name, d_pre, d_sp, t_pre, t_sp, t_res, t_ev in (
        ("E4B->E2B", e4b_pre, e4b_spoke, e2b_pre, e2b_spoke, e2b_res, e2b_evecs),
        ("E2B->E4B", e2b_pre, e2b_spoke, e4b_pre, e4b_spoke, e4b_res, e4b_evecs),
    ):
        for prec, q3 in (("bf16", False), ("3bit", True)):
            key = f"{dir_name}_{prec}"
            transfers[key] = _compute_transfer_and_coords(
                dir_name, d_pre, d_sp, t_pre, t_sp, t_res["globals"], t_ev, t_res, q3
            )

    # Evaluate mounted transfers on live target models (single-model-resident)
    def _eval_mounted_on_target(model_id: str, tgt_globals: tuple[int, ...], keys: list[str]) -> None:
        model, tok, adapter, _ = load_gemma4_bf16_cpu_ple(model_id, device)
        prepared = _prepare_model_task_cache(
            model, tok, adapter, tgt_globals, tasks, device, seam_tokens=seam_tokens
        )
        tid_to_idx = {t["task_id"]: i for i, t in enumerate(prepared)}
        specs: list[dict[str, Any]] = []
        for k in keys:
            t_list, _ = transfers[k]
            specs.append(
                {
                    "kind": "trickshot_mounted",
                    "measure_top5": True,
                    "perturbed_layers": tgt_globals,
                    "meta": {"key": k},
                    "build_kv": (
                        lambda tinfo, tl=t_list: {
                            li: (
                                torch.from_numpy(tl[tid_to_idx[tinfo["task_id"]]][li][0].astype(np.float32)).to(device),
                                torch.from_numpy(tl[tid_to_idx[tinfo["task_id"]]][li][1].astype(np.float32)).to(device),
                            )
                            for li in tgt_globals
                        }
                    ),
                }
            )
        eval_rows = _evaluate_perturbed_kv_configs_on_model(
            model,
            tok,
            adapter,
            tgt_globals,
            prepared,
            specs,
            device,
            batch_size=min(batch_size, len(specs)),
            verify_batch_parity=False,
        )
        for k, r in zip(keys, eval_rows):
            transfers[k][1]["mounted_eval"] = {
                "code_qa_strict_em": r["code_qa_strict_em"],
                "code_qa_normalized_em": r["code_qa_normalized_em"],
                "full_seq_kl_vs_oracle": r["full_seq_kl_vs_oracle"],
                "mean_ppl": r["mean_ppl"],
                "delta_ppl": r["delta_ppl"],
                "high_delta_top5_survival_mean": r["high_delta_top5_survival_mean"],
                "high_delta_top5_survival_per_layer": r["high_delta_top5_survival_per_layer"],
            }
        del model, prepared
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _eval_mounted_on_target(e2b_res["model_id"], tuple(e2b_res["globals"]), ["E4B->E2B_bf16", "E4B->E2B_3bit"])
    _eval_mounted_on_target(e4b_res["model_id"], tuple(e4b_res["globals"]), ["E2B->E4B_bf16", "E2B->E4B_3bit"])

    return {k: v[1] for k, v in transfers.items()}


# ---------------------------------------------------------------------------
# 7. Synthetic CPU Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(
    *,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    """Verify Axes 1-4 geometry, SO(d_k) invariants, Cave cliffs, and reporting on CPU (`0.00 CU`)."""
    import torch

    from kvhawk.light.trickshot import TrickshotKVKeySpoke, TrickshotSpokeConfig
    from scripts.measure_platos_cave import _SyntheticDecoderLayer, _SyntheticTransformer

    t0 = time.perf_counter()
    _log("=== KVHawk v2.3.0 Plato's Cave 2D Map: SYNTHETIC CPU DRY-RUN ===")
    tasks = select_10_heldout_tasks()
    assert len(tasks) == 10

    # 1. Verify Axis 1 on synthetic E2B (3 global layers) & E4B (4 global layers) with consumer sharing
    e2b_layers = [
        _SyntheticDecoderLayer(is_deltanet=False, d_model=512, n_q=8, n_kv=1, d_v=512, active_rank=48)
        for _ in range(15)
    ] + [
        _SyntheticDecoderLayer(is_deltanet=False, d_model=512, n_q=8, n_kv=1, d_v=512, active_rank=48)
        for _ in range(20)
    ]
    e2b_lt = ["sliding_attention"] * 35
    for gl in (4, 9, 14, 19, 24, 29, 34):
        e2b_lt[gl] = "full_attention"
    e2b_synth = _SyntheticTransformer(e2b_layers, e2b_lt, num_kv_shared_layers=20)
    e2b_ax1 = compute_consumer_gram_and_spectrum(e2b_synth, (4, 9, 14))
    assert e2b_ax1["consumer_counts"] == {4: 1, 9: 1, 14: 5}

    e4b_layers = [
        _SyntheticDecoderLayer(is_deltanet=False, d_model=512, n_q=8, n_kv=2, d_v=512, active_rank=64)
        for _ in range(42)
    ]
    e4b_lt = ["sliding_attention"] * 42
    for gl in (5, 11, 17, 23, 29, 35, 41):
        e4b_lt[gl] = "full_attention"
    e4b_synth = _SyntheticTransformer(e4b_layers, e4b_lt, num_kv_shared_layers=18)
    e4b_ax1 = compute_consumer_gram_and_spectrum(e4b_synth, (5, 11, 17, 23))
    assert e4b_ax1["consumer_counts"] == {5: 1, 11: 1, 17: 1, 23: 4}

    # 2. Verify exact SO(d_k) rotation invariants across all THETAS_DEG
    torch.manual_seed(230)
    k_sample = torch.randn(32, 2, 512)
    q_basis = make_haar_orthogonal_basis(2, 512, seed=2300, device="cpu")
    for th in THETAS_DEG:
        k_rot = apply_so_dk_rotation(k_sample, q_basis, th)
        ang_err = compute_k_angular_error_deg(k_rot, k_sample)
        assert abs(ang_err["theta_eff_token_mean_deg"] - th) < 1e-2, f"Angle mismatch at {th}: {ang_err}"
        assert abs(ang_err["k_norm_ratio"] - 1.0) < 1e-4

    # 3. Verify exact subspace noise orthogonality & Frobenius scaling across all NOISE_SIGMAS
    v_sample = torch.randn(32, 2, 512)
    ev = e4b_ax1["evecs_bank"][23]
    for sub in VALUE_SUBSPACES:
        u_noise = make_subspace_unit_noise(v_sample, ev, sub, seed=99)
        for sig in NOISE_SIGMAS:
            v_p = v_sample + sig * u_noise
            dec = decompose_v_error_sigma(v_p, v_sample, ev)
            assert abs(dec["sigma_total"] - sig) < 1e-4
            if sub == "top25_active" and sig > 0:
                assert dec["active_err_frac"] > 0.9999
                assert abs(dec["sigma_active"] - sig) < 1e-4
            elif sub == "bot75_nullspace" and sig > 0:
                assert dec["nullspace_err_frac"] > 0.9999
                assert abs(dec["sigma_null"] - sig) < 1e-4
            elif sub == "bot50_deep_nullspace" and sig > 0:
                assert dec["nullspace_err_frac"] > 0.9999
                assert abs(dec["sigma_deep_null"] - sig) < 1e-4

    # 4. Synthetic Cave sweeps + Trickshot coordinate overlay
    def _synth_model_report(role: str, model_id: str, globals_list: list[int], ax1: dict[str, Any]) -> dict[str, Any]:
        ax2_joint = []
        for th in THETAS_DEG:
            em = max(0.0, round(1.0 - max(0.0, th - 15.0) / 35.0, 4))
            kl = round(0.002 * (th ** 1.45) / 10.0, 6)
            surv = max(0.05, round(1.0 - (th / 90.0) ** 1.2, 4))
            ax2_joint.append(
                {
                    "theta_deg": th,
                    "code_qa_strict_em": em,
                    "code_qa_normalized_em": em,
                    "full_seq_kl_vs_oracle": kl,
                    "mean_ppl": round(2.5 * math.exp(min(kl, 5.0)), 4),
                    "delta_ppl": round(2.5 * (math.exp(min(kl, 5.0)) - 1.0), 4),
                    "high_delta_top5_survival_mean": surv,
                }
            )
        ax2_layer_sweeps = {}
        ax2_layer_bounds = {}
        for li in globals_list:
            rows = []
            for th in THETAS_DEG:
                em = max(0.0, round(1.0 - max(0.0, th - 20.0) / 40.0, 4))
                kl = round(0.0012 * (th ** 1.4) / 10.0, 6)
                rows.append(
                    {
                        "theta_deg": th,
                        "code_qa_strict_em": em,
                        "code_qa_normalized_em": em,
                        "full_seq_kl_vs_oracle": kl,
                        "mean_ppl": round(2.5 * math.exp(min(kl, 5.0)), 4),
                        "delta_ppl": round(2.5 * (math.exp(min(kl, 5.0)) - 1.0), 4),
                        "high_delta_top5_survival_mean": max(0.05, round(1.0 - th / 100.0, 4)),
                    }
                )
            ax2_layer_sweeps[str(li)] = rows
            ax2_layer_bounds[str(li)] = summarize_theta_boundary(rows)

        def _synth_sig_rows(sub: str) -> list[dict[str, Any]]:
            scale = {"top25_active": 1.8, "isotropic": 0.9, "bot75_nullspace": 0.08, "bot50_deep_nullspace": 0.03}[sub]
            rows = []
            for sig in NOISE_SIGMAS:
                kl = round(scale * (sig ** 1.6), 6)
                em = max(0.0, min(1.0, round(1.0 - max(0.0, kl - 0.25) / 1.5, 4)))
                rows.append(
                    {
                        "sigma": sig,
                        "code_qa_strict_em": em,
                        "code_qa_normalized_em": em,
                        "full_seq_kl_vs_oracle": kl,
                        "mean_ppl": round(2.5 * math.exp(min(kl, 5.0)), 4),
                        "delta_ppl": round(2.5 * (math.exp(min(kl, 5.0)) - 1.0), 4),
                    }
                )
            return rows

        ax3_joint = {sub: _synth_sig_rows(sub) for sub in VALUE_SUBSPACES}
        ax3_cliffs = {sub: summarize_sigma_cliff(ax3_joint[sub]) for sub in VALUE_SUBSPACES}
        ax3_aniso = compute_anisotropy_ratios(ax3_cliffs)

        ax3_layer_sweeps = {str(li): {sub: _synth_sig_rows(sub) for sub in VALUE_SUBSPACES} for li in globals_list}
        ax3_layer_cliffs = {
            str(li): {sub: summarize_sigma_cliff(ax3_layer_sweeps[str(li)][sub]) for sub in VALUE_SUBSPACES}
            for li in globals_list
        }
        ax3_layer_aniso = {str(li): compute_anisotropy_ratios(ax3_layer_cliffs[str(li)]) for li in globals_list}

        return {
            "role": role,
            "model_id": model_id,
            "globals": globals_list,
            "oracle_baseline": {"code_qa_strict_em": 1.0, "code_qa_normalized_em": 1.0, "mean_ppl": 2.5},
            "hybrid_native_baseline": ax2_joint[0],
            "axis1_spectrum": {
                "consumer_counts": {str(k): v for k, v in ax1["consumer_counts"].items()},
                "layers": ax1["spectrum_by_layer"],
            },
            "axis2_key_angular_cave": {
                "joint_sweep": ax2_joint,
                "joint_boundary": summarize_theta_boundary(ax2_joint),
                "per_layer_sweeps": ax2_layer_sweeps,
                "per_layer_boundaries": ax2_layer_bounds,
            },
            "axis3_value_subspace_cave": {
                "joint_sweeps": ax3_joint,
                "joint_cliffs": ax3_cliffs,
                "joint_anisotropy": ax3_aniso,
                "per_layer_sweeps": ax3_layer_sweeps,
                "per_layer_cliffs": ax3_layer_cliffs,
                "per_layer_anisotropy": ax3_layer_aniso,
            },
        }

    e2b_rep = _synth_model_report("e2b", "google/gemma-4-E2B-it", [4, 9, 14], e2b_ax1)
    e4b_rep = _synth_model_report("e4b", "google/gemma-4-E4B-it", [5, 11, 17, 23], e4b_ax1)

    # Exercise Trickshot spoke roundtrip on synthetic tensors
    e2b_sp = TrickshotKVKeySpoke(TrickshotSpokeConfig.e2b_default())
    e4b_sp = TrickshotKVKeySpoke(TrickshotSpokeConfig.e4b_default())
    with torch.no_grad():
        can4 = e4b_sp.write_to_canonical({l: (torch.randn(16, 2, 512), torch.randn(16, 2, 512)) for l in (5, 11, 17, 23)})
        # Note TrickshotSpokeConfig.e4b_default has 4 bands while e2b has 3 bands; trim bands[:3] for smoke
        hat2 = e2b_sp.read_from_canonical({b: can4[b] for b in range(3)})
        assert set(hat2.keys()) == {4, 9, 14}

    axis4_synth: dict[str, Any] = {}
    for dkey, tgt_rep in (("E4B->E2B_bf16", e2b_rep), ("E2B->E4B_bf16", e4b_rep)):
        per_l = {}
        for li in tgt_rep["globals"]:
            s_li = str(li)
            th_eff = 48.0
            sig_act = 0.72
            sig_null = 0.95
            k_j = tgt_rep["axis2_key_angular_cave"]["joint_boundary"]["theta_max_grid_both_deg"]
            v_j = tgt_rep["axis3_value_subspace_cave"]["joint_cliffs"]["top25_active"]["sigma_interp_both"]
            per_l[s_li] = {
                "mean_cos_k": round(math.cos(math.radians(th_eff)), 4),
                "theta_eff_deg": th_eff,
                "theta_eff_token_mean_deg": th_eff,
                "k_norm_ratio": 0.92,
                "sigma_active": sig_act,
                "sigma_null": sig_null,
                "sigma_deep_null": 0.65,
                "sigma_total": round(math.hypot(sig_act, sig_null), 4),
                "active_err_frac": 0.36,
                "nullspace_err_frac": 0.64,
                "cave_boundary_overlay": {
                    "layer_theta_max_deg": tgt_rep["axis2_key_angular_cave"]["per_layer_boundaries"][s_li]["theta_max_grid_both_deg"],
                    "joint_theta_max_deg": k_j,
                    "theta_overshoot_vs_layer": round(th_eff / max(1.0, k_j), 2),
                    "theta_overshoot_vs_joint": round(th_eff / max(1.0, k_j), 2),
                    "inside_layer_k_cave": False,
                    "inside_joint_k_cave": False,
                    "layer_sigma_active_cliff": v_j,
                    "joint_sigma_active_cliff": v_j,
                    "sigma_active_overshoot_vs_layer": round(sig_act / max(float(v_j), 1e-4), 2),
                    "sigma_active_overshoot_vs_joint": round(sig_act / max(float(v_j), 1e-4), 2),
                    "inside_layer_v_active_cave": False,
                    "inside_joint_v_active_cave": False,
                    "inside_2d_cave": False,
                },
            }
        axis4_synth[dkey] = {
            "direction": dkey.split("_")[0],
            "precision": dkey.split("_")[1],
            "mean_wire_bytes": 12345,
            "per_layer_coordinates": per_l,
            "mounted_eval": {
                "code_qa_strict_em": 0.0,
                "code_qa_normalized_em": 0.0,
                "full_seq_kl_vs_oracle": 3.12,
                "mean_ppl": 250.0,
                "delta_ppl": 247.5,
                "high_delta_top5_survival_mean": 0.22,
            },
        }

    report = {
        "schema": "kvhawk.v230.platos_cave_map/v1.0",
        "mode": "synthetic_dry_run",
        "compute_units": 0.0,
        "tasks": [{"task_id": t["task_id"], "file_id": t["file_id"], "category": t["category"]} for t in tasks],
        "models": {"e2b": e2b_rep, "e4b": e4b_rep},
        "axis4_trickshot_overlay": axis4_synth,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "status": "SYNTHETIC_DRY_RUN_PASS",
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if output_md is not None:
        write_markdown_report(report, output_md)
    _log(f"Dry-run PASS in {report['elapsed_s']}s")
    return report


# ---------------------------------------------------------------------------
# 8. Live GPU Runner & Markdown Report Formatter
# ---------------------------------------------------------------------------


def run_live_cave_map(
    *,
    checkpoint_dir: Path,
    e2b_model_id: str = "google/gemma-4-E2B-it",
    e4b_model_id: str = "google/gemma-4-E4B-it",
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    batch_size: int = 8,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    """Run full empirical 2D Map of Plato's Cave on live pure-BF16 Gemma-4-E2B & E4B."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Live Cave mapping requires CUDA GPU; use --synthetic-dry-run on CPU.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    t0 = time.perf_counter()

    e2b_ckpt = checkpoint_dir / "v229_trickshot_e2b_kvkey_fp16.pt"
    e4b_ckpt = checkpoint_dir / "v229_trickshot_e4b_kvkey_fp16.pt"
    for p in (e2b_ckpt, e4b_ckpt):
        if not p.exists():
            raise FileNotFoundError(f"Missing v2.2.9 Trickshot checkpoint: {p}")

    tasks = select_10_heldout_tasks()
    _log(f"Starting v2.3.0 Plato's Cave 2D Map on {gpu_name} | tasks={len(tasks)} | batch_size={batch_size}")

    e2b_res = _run_axes_1_to_3_for_model(
        role_tag="e2b",
        model_id=e2b_model_id,
        tasks=tasks,
        device=device,
        seam_tokens=seam_tokens,
        batch_size=batch_size,
        seed=2301,
    )
    e4b_res = _run_axes_1_to_3_for_model(
        role_tag="e4b",
        model_id=e4b_model_id,
        tasks=tasks,
        device=device,
        seam_tokens=seam_tokens,
        batch_size=batch_size,
        seed=2302,
    )

    _log("Running Axis 4 — v2.2.9-trickshot coordinate & mounted overlay...")
    axis4 = _run_axis4_trickshot_overlay(
        e2b_ckpt=e2b_ckpt,
        e4b_ckpt=e4b_ckpt,
        e2b_res=e2b_res,
        e4b_res=e4b_res,
        tasks=tasks,
        device=device,
        seam_tokens=seam_tokens,
        batch_size=batch_size,
    )

    # Strip transient CPU tensor caches before serializing JSON
    for res in (e2b_res, e4b_res):
        res.pop("_cpu_pre_kv", None)
        res.pop("_evecs_bank", None)

    report = {
        "schema": "kvhawk.v230.platos_cave_map/v1.0",
        "mode": "live_gpu_pure_bf16",
        "gpu_name": gpu_name,
        "seam_tokens": seam_tokens,
        "cave_criteria": {
            "em_min": CAVE_EM_THRESHOLD,
            "kl_max": CAVE_KL_THRESHOLD,
        },
        "tasks": [
            {
                "task_id": t["task_id"],
                "file_id": t["file_id"],
                "category": t["category"],
                "expected_answer": t["expected_answer"],
            }
            for t in tasks
        ],
        "models": {"e2b": e2b_res, "e4b": e4b_res},
        "axis4_trickshot_overlay": axis4,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "status": "PASS",
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if output_md is not None:
        write_markdown_report(report, output_md)

    _log(f"v2.3.0 Plato's Cave 2D Map complete in {report['elapsed_s']}s")
    return report


def write_markdown_report(report: dict[str, Any], output_md: Path) -> None:
    """Render clean Markdown tables for Axes 1-4 + actionable Stage-0 & Trickshot tolerances."""
    lines: list[str] = [
        "# KVHawk v2.3.0 — Empirical 2D Map of Plato's Cave",
        "",
        f"- **Mode:** `{report.get('mode')}` | **GPU:** `{report.get('gpu_name', 'CPU')}` | **Elapsed:** `{report.get('elapsed_s')}s`",
        f"- **Eval Suite:** `{len(report.get('tasks', []))}` held-out `src/kvhawk/*.py` tasks from `benchmarks/v228/eval_kvlight_strict.py`",
        f"- **Cave Boundary Definition:** `Code QA Strict EM >= 80%` and `Full-Seq KL <= 0.25`",
        "",
    ]

    for role in ("e2b", "e4b"):
        m = report["models"][role]
        lines.append(f"## {m['model_id']} (`{role.upper()}`)")
        ora = m["oracle_baseline"]
        nat = m["hybrid_native_baseline"]
        lines.append(
            f"- **Oracle Baseline (Full Prefix):** Strict EM `{ora['code_qa_strict_em']:.2%}`, "
            f"Norm EM `{ora['code_qa_normalized_em']:.2%}`, PPL `{ora['mean_ppl']:.2f}`"
        )
        lines.append(
            f"- **Hybrid Native Baseline (`theta=0, sigma=0`, seam=48):** Strict EM `{nat['code_qa_strict_em']:.2%}`, "
            f"Full-Seq KL `{nat['full_seq_kl_vs_oracle']:.4f}`, Delta_PPL `{nat['delta_ppl']:+.2f}`"
        )
        lines.append("")

        # Axis 1
        lines.append("### Axis 1 — Consumer-Aggregated $W_O^\\top W_O$ Singular Spectrum (`d_v = 512`)")
        lines.append(
            "| Layer | Head | Consumers | 50% Rank | 80% Rank | 90% Rank | 95% Rank | 99% Rank | Part. Ratio | $\\lambda_{\\max}/\\lambda_{50\\%}$ | Top-25% Energy |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for li_str, linfo in sorted(m["axis1_spectrum"]["layers"].items(), key=lambda kv: int(kv[0])):
            for h in linfo["heads"]:
                lines.append(
                    f"| {li_str} | {h['kv_head']} | {linfo['consumer_count']} | "
                    f"{h['rank_50pct']} | {h['rank_80pct']} | {h['rank_90pct']} | {h['rank_95pct']} | {h['rank_99pct']} | "
                    f"{h['participation_ratio']:.1f} | {h['condition_max_over_median']:.1f} | {h['top25_energy_frac']:.1%} |"
                )
        lines.append("")

        # Axis 2 Joint
        ax2 = m["axis2_key_angular_cave"]
        jb = ax2["joint_boundary"]
        k_t0_grid = jb.get("theta_max_grid_both_vs_theta0_deg", jb["theta_max_grid_both_deg"])
        k_t0_interp = jb.get("theta_interp_both_vs_theta0_deg", jb["theta_interp_both_deg"])
        lines.append("### Axis 2 — Key Angular Cave Radius ($SO(d_k)$ Pre-RoPE Sweep, `V = V_native`)")
        lines.append(
            f"- **Joint $\\theta_{{\\max}}$ (`EM >= 80% & KL_vs_theta0 <= 0.25`):** `{k_t0_grid}°` "
            f"(interp `{k_t0_interp}°`; EM-80% grid `{jb['theta_max_em80_deg']}°` / interp `{jb['theta_interp_em80_deg']}°`; "
            f"KL_vs_theta0=0.25 interp `{jb.get('theta_interp_kl025_vs_theta0_deg')}°`; "
            f"note SWA-48 baseline KL vs full oracle = `{nat['full_seq_kl_vs_oracle']:.4f}`)"
        )
        lines.append("")
        lines.append("| Angle $\\theta$ | Strict EM | Norm EM | KL vs $\\theta=0$ | KL vs Oracle | Delta_PPL | High-$\\Delta$NLL Top-5 Surv |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in ax2["joint_sweep"]:
            surv = r.get("high_delta_top5_survival_mean")
            surv_s = f"{surv:.4f}" if surv is not None else "n/a"
            kl_t0 = r.get("full_seq_kl_vs_theta0", r["full_seq_kl_vs_oracle"])
            lines.append(
                f"| {r['theta_deg']:.0f}° | {r['code_qa_strict_em']:.2%} | {r['code_qa_normalized_em']:.2%} | "
                f"{kl_t0:.4f} | {r['full_seq_kl_vs_oracle']:.4f} | {r['delta_ppl']:+.2f} | {surv_s} |"
            )
        lines.append("")

        # Axis 2 Per-Layer Summary
        lines.append("#### Axis 2 Per-Layer Key $\\theta_{\\max}$")
        lines.append("| Global Layer | $\\theta_{\\max}$ Grid (EM>=80% & KL_t0<=0.25) | $\\theta_{\\max}$ (EM>=80%) | Interp KL_t0=0.25 | Interp Both (vs $\\theta=0$) |")
        lines.append("|---:|---:|---:|---:|---:|")
        for li_str, lb in sorted(ax2["per_layer_boundaries"].items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"| {li_str} | {lb.get('theta_max_grid_both_vs_theta0_deg', lb['theta_max_grid_both_deg'])}° | "
                f"{lb['theta_max_em80_deg']}° | {lb.get('theta_interp_kl025_vs_theta0_deg')}° | "
                f"{lb.get('theta_interp_both_vs_theta0_deg', lb['theta_interp_both_deg'])}° |"
            )
        lines.append("")

        # Axis 3 Joint
        ax3 = m["axis3_value_subspace_cave"]
        lines.append("### Axis 3 — Value $W_O$-Subspace Cave Radius (`K = K_native`)")
        lines.append("| Subspace | $\\sigma_{\\text{cliff}}$ Grid (EM>=80% & KL_t0<=0.25) | $\\sigma$ Interp EM=80% | $\\sigma$ Interp KL_t0=0.25 | $\\sigma$ Interp Both | Censored >= 2.0? |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for sub in VALUE_SUBSPACES:
            c = ax3["joint_cliffs"][sub]
            lines.append(
                f"| `{sub}` | {c.get('sigma_cliff_grid_both_vs_theta0', c['sigma_cliff_grid_both']):.2f} | "
                f"{c['sigma_interp_em80']} | {c.get('sigma_interp_kl025_vs_theta0', c['sigma_interp_kl025'])} | "
                f"{c.get('sigma_interp_both_vs_theta0', c['sigma_interp_both'])} | "
                f"`{c.get('censored_above_max_sigma_vs_theta0', c['censored_above_max_sigma'])}` |"
            )
        an = ax3["joint_anisotropy"]
        b75_t0 = an.get("bot75_vs_top25_combined_vs_theta0", an["bot75_vs_top25_combined"])
        b50_t0 = an.get("bot50_vs_top25_combined_vs_theta0", an["bot50_vs_top25_combined"])
        b75_em = an.get("bot75_vs_top25_em80", an["bot75_vs_top25_combined"])
        lines.append(
            f"- **Joint Anisotropy Ratio (`bot75 / top25`, KL_t0<=0.25 & EM>=80%):** "
            f"`{'>= ' if b75_t0['is_lower_bound'] else ''}{b75_t0['ratio']}x` "
            f"(`{b75_t0['nullspace_cliff']} / {b75_t0['active_cliff']}`) | "
            f"**EM-80% Ratio:** `{'>= ' if b75_em['is_lower_bound'] else ''}{b75_em['ratio']}x` "
            f"(`{b75_em['nullspace_cliff']} / {b75_em['active_cliff']}`) | "
            f"**Deep Null (`bot50 / top25`):** `{'>= ' if b50_t0['is_lower_bound'] else ''}{b50_t0['ratio']}x`"
        )
        lines.append("")

        lines.append("| $\\sigma$ | Top-25% EM / KL_t0 | Bot-75% Null EM / KL_t0 | Bot-50% Deep Null EM / KL_t0 | Isotropic EM / KL_t0 |")
        lines.append("|---:|---:|---:|---:|---:|")
        for idx_s, sig in enumerate(NOISE_SIGMAS):
            t25 = ax3["joint_sweeps"]["top25_active"][idx_s]
            b75_r = ax3["joint_sweeps"]["bot75_nullspace"][idx_s]
            b50_r = ax3["joint_sweeps"]["bot50_deep_nullspace"][idx_s]
            iso_r = ax3["joint_sweeps"]["isotropic"][idx_s]
            lines.append(
                f"| {sig:.2f} | {t25['code_qa_strict_em']:.0%} / {t25.get('full_seq_kl_vs_theta0', t25['full_seq_kl_vs_oracle']):.3f} | "
                f"{b75_r['code_qa_strict_em']:.0%} / {b75_r.get('full_seq_kl_vs_theta0', b75_r['full_seq_kl_vs_oracle']):.3f} | "
                f"{b50_r['code_qa_strict_em']:.0%} / {b50_r.get('full_seq_kl_vs_theta0', b50_r['full_seq_kl_vs_oracle']):.3f} | "
                f"{iso_r['code_qa_strict_em']:.0%} / {iso_r.get('full_seq_kl_vs_theta0', iso_r['full_seq_kl_vs_oracle']):.3f} |"
            )
        lines.append("")

        lines.append("#### Axis 3 Per-Layer Anisotropy Ratios (`bot75 / top25`)")
        lines.append("| Global Layer | Top-25% Cliff (KL_t0=0.25) | Bot-75% Null Cliff | Bot-50% Deep Cliff | Anisotropy Ratio (`bot75/top25`) |")
        lines.append("|---:|---:|---:|---:|---:|")
        for li_str in sorted(ax3["per_layer_cliffs"].keys(), key=int):
            lc = ax3["per_layer_cliffs"][li_str]
            la = ax3["per_layer_anisotropy"][li_str].get(
                "bot75_vs_top25_combined_vs_theta0",
                ax3["per_layer_anisotropy"][li_str]["bot75_vs_top25_combined"],
            )
            prefix = ">= " if la["is_lower_bound"] else ""
            top_c = lc["top25_active"].get("sigma_interp_both_vs_theta0") or lc["top25_active"]["sigma_interp_both"] or ">=2.0"
            b75_c = lc["bot75_nullspace"].get("sigma_interp_both_vs_theta0") or lc["bot75_nullspace"]["sigma_interp_both"] or ">=2.0"
            b50_c = lc["bot50_deep_nullspace"].get("sigma_interp_both_vs_theta0") or lc["bot50_deep_nullspace"]["sigma_interp_both"] or ">=2.0"
            lines.append(
                f"| {li_str} | {top_c} | {b75_c} | {b50_c} | {prefix}{la['ratio']}x |"
            )
        lines.append("")

    # Axis 4
    lines.append("## Axis 4 — Where `v2.2.9-trickshot` Sits on the Cave Map")
    for dkey in ("E4B->E2B_bf16", "E4B->E2B_3bit", "E2B->E4B_bf16", "E2B->E4B_3bit"):
        if dkey not in report.get("axis4_trickshot_overlay", {}):
            continue
        d = report["axis4_trickshot_overlay"][dkey]
        me = d.get("mounted_eval", {})
        lines.append(
            f"### `{dkey}` — Mounted Strict EM `{me.get('code_qa_strict_em', 0.0):.2%}` | "
            f"KL vs Oracle `{me.get('full_seq_kl_vs_oracle', 0.0):.4f}` | Delta_PPL `{me.get('delta_ppl', 0.0):+.2f}` | "
            f"Top-5 Surv `{me.get('high_delta_top5_survival_mean')}`"
        )
        lines.append(
            "| Target Layer | $\\theta_{\\text{eff}}$ | $\\theta_{\\max}$ (Joint) | K Overshoot | "
            "$\\sigma_{\\text{active}}$ | $\\sigma_{\\text{act,cliff}}$ (Joint) | V-Act Overshoot | "
            "$\\sigma_{\\text{null}}$ | Inside 2D Cave? |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for li_str, c in sorted(d["per_layer_coordinates"].items(), key=lambda kv: int(kv[0])):
            ov = c["cave_boundary_overlay"]
            lines.append(
                f"| {li_str} | {c['theta_eff_deg']:.1f}° | {ov['joint_theta_max_deg']}° | {ov['theta_overshoot_vs_joint']}x | "
                f"{c['sigma_active']:.3f} | {ov['joint_sigma_active_cliff']} | {ov['sigma_active_overshoot_vs_joint']}x | "
                f"{c['sigma_null']:.3f} | `{ov['inside_2d_cave']}` |"
            )
        lines.append("")

    # Actionable tolerances
    def _pick_k(model_d: dict[str, Any]) -> float:
        jb = model_d["axis2_key_angular_cave"]["joint_boundary"]
        return float(
            jb.get("theta_max_grid_both_vs_theta0_deg")
            or jb.get("theta_interp_both_vs_theta0_deg")
            or jb["theta_max_grid_both_deg"]
            or jb["theta_max_em80_deg"]
        )

    def _pick_va(model_d: dict[str, Any]) -> float:
        tc = model_d["axis3_value_subspace_cave"]["joint_cliffs"]["top25_active"]
        return float(
            tc.get("sigma_interp_both_vs_theta0")
            or tc["sigma_interp_both"]
            or tc.get("sigma_cliff_grid_both_vs_theta0")
            or tc["sigma_cliff_grid_both"]
        )

    k_target = min(_pick_k(report["models"]["e2b"]), _pick_k(report["models"]["e4b"]))
    va_target = min(_pick_va(report["models"]["e2b"]), _pick_va(report["models"]["e4b"]))

    lines.extend(
        [
            "## Actionable Target Tolerances for Stage-0 & Trickshot Training",
            f"- **Pre-RoPE Key Angular Error $\\theta_{{\\text{{eff}}}}(\\ell)$:** MUST sit strictly inside `<= {k_target:.1f}°` "
            f"(safety target `<= {0.75 * k_target:.1f}°`, i.e., `cos_K >= {math.cos(math.radians(0.75 * k_target)):.4f}`) at every global layer.",
            f"- **Active-$W_O$ Value Relative Error $\\sigma_{{\\text{{active}}}}(\\ell)$ (Top-25% $G_{{\\ell,g}}$):** MUST sit strictly inside `<= {va_target:.3f}` "
            f"(safety target `<= {0.75 * float(va_target):.3f}`).",
            "- **Cave Nullspace Error $\\sigma_{\\text{null}}(\\ell)$ (Bottom-75% $G_{\\ell,g}$):** Allocate ZERO spoke capacity or L2 penalty to nullspace eigenvectors until $\\theta_{\\text{eff}}$ and $\\sigma_{\\text{active}}$ are inside the 2D Cave boundary.",
            "",
        ]
    )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def recompute_summaries_from_json(json_path: Path, md_path: Path | None = None) -> dict[str, Any]:
    """Recompute Axes 2-4 boundary, cliff, anisotropy, and overlay summaries from an existing JSON map."""
    report = json.loads(json_path.read_text(encoding="utf-8"))
    for role in ("e2b", "e4b"):
        m = report["models"][role]
        ax2 = m["axis2_key_angular_cave"]
        for r in ax2["joint_sweep"]:
            if float(r["theta_deg"]) == 0.0:
                r.setdefault("full_seq_kl_vs_theta0", 0.0)
                r.setdefault("delta_ppl_vs_theta0", 0.0)
        for li_str, rows in ax2["per_layer_sweeps"].items():
            for r in rows:
                if float(r["theta_deg"]) == 0.0:
                    r["full_seq_kl_vs_theta0"] = 0.0
                    r["delta_ppl_vs_theta0"] = 0.0
            ax2["per_layer_boundaries"][li_str] = summarize_theta_boundary(rows)
        ax2["joint_boundary"] = summarize_theta_boundary(ax2["joint_sweep"])

        ax3 = m["axis3_value_subspace_cave"]
        for sub, rows in ax3["joint_sweeps"].items():
            for r in rows:
                if float(r["sigma"]) == 0.0:
                    r["full_seq_kl_vs_theta0"] = 0.0
                    r["delta_ppl_vs_theta0"] = 0.0
            ax3["joint_cliffs"][sub] = summarize_sigma_cliff(rows)
        ax3["joint_anisotropy"] = compute_anisotropy_ratios(ax3["joint_cliffs"])

        for li_str, smap in ax3["per_layer_sweeps"].items():
            for sub, rows in smap.items():
                for r in rows:
                    if float(r["sigma"]) == 0.0:
                        r["full_seq_kl_vs_theta0"] = 0.0
                        r["delta_ppl_vs_theta0"] = 0.0
                ax3["per_layer_cliffs"][li_str][sub] = summarize_sigma_cliff(rows)
            ax3["per_layer_anisotropy"][li_str] = compute_anisotropy_ratios(ax3["per_layer_cliffs"][li_str])

    # Recompute Axis 4 overlay coordinates against updated Cave boundaries
    for dkey, d in report.get("axis4_trickshot_overlay", {}).items():
        tgt_role = "e2b" if dkey.startswith("E4B->E2B") else "e4b"
        tgt_res = report["models"][tgt_role]
        k_bounds_l = tgt_res["axis2_key_angular_cave"]["per_layer_boundaries"]
        k_bound_j = tgt_res["axis2_key_angular_cave"]["joint_boundary"]
        v_cliffs_l = tgt_res["axis3_value_subspace_cave"]["per_layer_cliffs"]
        v_cliffs_j = tgt_res["axis3_value_subspace_cave"]["joint_cliffs"]
        k_max_j = float(
            k_bound_j.get("theta_max_grid_both_vs_theta0_deg")
            or k_bound_j["theta_max_grid_both_deg"]
        )
        v_act_j = float(
            v_cliffs_j["top25_active"].get("sigma_interp_both_vs_theta0")
            or v_cliffs_j["top25_active"]["sigma_interp_both"]
            or v_cliffs_j["top25_active"].get("sigma_cliff_grid_both_vs_theta0")
            or v_cliffs_j["top25_active"]["sigma_cliff_grid_both"]
        )
        for s_li, c in d["per_layer_coordinates"].items():
            th_eff = float(c["theta_eff_deg"])
            sig_act = float(c["sigma_active"])
            k_max_l = float(
                k_bounds_l[s_li].get("theta_max_grid_both_vs_theta0_deg")
                or k_bounds_l[s_li]["theta_max_grid_both_deg"]
            )
            v_act_l = float(
                v_cliffs_l[s_li]["top25_active"].get("sigma_interp_both_vs_theta0")
                or v_cliffs_l[s_li]["top25_active"]["sigma_interp_both"]
                or v_cliffs_l[s_li]["top25_active"].get("sigma_cliff_grid_both_vs_theta0")
                or v_cliffs_l[s_li]["top25_active"]["sigma_cliff_grid_both"]
                or 2.0
            )
            c["cave_boundary_overlay"] = {
                "layer_theta_max_deg": k_max_l,
                "joint_theta_max_deg": k_max_j,
                "theta_overshoot_vs_layer": round(th_eff / max(k_max_l, 1e-3), 2),
                "theta_overshoot_vs_joint": round(th_eff / max(k_max_j, 1e-3), 2),
                "inside_layer_k_cave": bool(th_eff <= k_max_l),
                "inside_joint_k_cave": bool(th_eff <= k_max_j),
                "layer_sigma_active_cliff": v_act_l,
                "joint_sigma_active_cliff": v_act_j,
                "sigma_active_overshoot_vs_layer": round(sig_act / max(v_act_l, 1e-4), 2),
                "sigma_active_overshoot_vs_joint": round(sig_act / max(v_act_j, 1e-4), 2),
                "inside_layer_v_active_cave": bool(sig_act <= v_act_l),
                "inside_joint_v_active_cave": bool(sig_act <= v_act_j),
                "inside_2d_cave": bool(th_eff <= k_max_j and sig_act <= v_act_j),
            }

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if md_path is not None:
        write_markdown_report(report, md_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVHawk v2.3.0 — Empirical 2D Map of Plato's Cave")
    parser.add_argument("--synthetic-dry-run", action="store_true", help="Run CPU dry-run (0.00 CU)")
    parser.add_argument("--recompute-from-json", type=Path, default=None, help="Recompute summaries from existing JSON")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path.home() / "kaggle-data" / "v229_trickshot_ckpt")
    parser.add_argument("--e2b-model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--e4b-model-id", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--seam-tokens", type=int, default=DEFAULT_LOCAL_SEAM_TOKENS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.recompute_from_json is not None:
        recompute_summaries_from_json(args.recompute_from_json, args.output_md)
        return 0

    if args.synthetic_dry_run:
        run_synthetic_dry_run(output_json=args.output_json, output_md=args.output_md)
        return 0

    run_live_cave_map(
        checkpoint_dir=args.checkpoint_dir,
        e2b_model_id=args.e2b_model_id,
        e4b_model_id=args.e4b_model_id,
        seam_tokens=args.seam_tokens,
        batch_size=args.batch_size,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
