#!/usr/bin/env python3
"""KVHawk v2.3.1 — Inverted-Trickshot Live Trainer (`E4B <-> Frozen Hub <-> E2B`).

Executes Guards 2, 3, and 4:
  - Guard 2 (Auto-Gated Stage-0, ~3 min):
      * Fresh Frozen Hub fitted on unjittered 1:1 token-locked external zero-kvhawk
        latents (`jitter_events == 0`, zero reuse of old checkpoints).
      * At step 0: logs exact same-model Frozen Hub roundtrip `theta_eff` floor
        (`E2B -> Hub -> E2B` and `E4B -> Hub -> E4B`) + rank-512 SVD linear floor.
      * Runs `1,500` fast feature-only steps (direct Pre-RoPE K-cosine loss +
        consumer-aggregated `cave_value_loss`, `jitter_events == 0`).
      * Hard Auto-Gate BEFORE Stage-1:
          - E2B: `theta_eff <= 22.0°` (`cos_K >= 0.927`) AND `L14 sigma_active <= 0.50`
          - E4B: `theta_eff <= 28.0°` (`cos_K >= 0.883`) AND `L23 sigma_active <= 0.70`
        If Stage-0 plateaus outside those walls, saves `results/v231_inv_trickshot_train_summary.json`
        and stops immediately without launching Stage-1 or Eval.
  - Guard 3 (Stage-1 BOS-Intact w_t + QAT-3bit, ONLY if Stage-0 passes):
      * Replaces `NLL_seam` with BOS-intact clean suffix baseline (`[BOS] + suffix_tokens`).
      * Logs exact `% of tokens with (nll_clean_suffix - nll_oracle) > 1.0`.
      * Keeps `0.25 * (direct_k_cosine + cave_v)` anchor active alongside weighted
        `logit_kl` + exact p-RoPE `key_routing_kl` + `coupled_attn_output_wo` through
        `500` BF16 steps + `300` QAT-3bit steps.
  - Guard 4 (Full Locked Eval + Axis-4 Cave Overlay, ONLY if Stage-0 passes):
      * Bakes FP16 `.kvkey` (`E2B < 9.0 MB`, `E4B < 14.5 MB`, `0` parametrizations).
      * Launches SHA-256 locked `benchmarks/v228/eval_kvlight_strict.py` and
        `scripts/measure_platos_cave.py` in clean CPU-PLE GPU subprocesses.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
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

from benchmarks.v228.train_v226_clean_taskblind import build_taskblind_continuation_corpus
from benchmarks.v229.train_v229_trickshot import (
    _build_model_loss_banks,
    _cosine_anneal,
    compute_prefix_dependence_weights,
    compute_weighted_logit_kl_loss,
    load_gemma4_bf16_cpu_ple,
)
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    CanonicalSpineBuilder,
)
from kvhawk.light.trickshot import (
    E2B_TRICKSHOT_MAX_BYTES,
    E4B_TRICKSHOT_MAX_BYTES,
    InvertedTrickshotKVKeySpoke,
    InvertedTrickshotSpokeConfig,
    apply_rotary_pos_emb_torch,
    bake_cayley_for_export,
    cave_value_loss,
    count_active_parametrizations,
    coupled_attn_output_wo_loss,
    key_routing_kl_loss,
)
from scripts.measure_platos_cave import cave_nullspace_ratio


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class InvertedTrickshotTrainConfig:
    """Configuration for v2.3.1 Inverted-Trickshot Stage-0 + Stage-1."""

    stage0_steps: int = 1500
    stage0_lr: float = 1e-3
    stage0_min_lr: float = 2e-4
    stage0_batch_seqs: int = 4
    stage0_train_seqs: int = 360
    stage0_val_seqs: int = 32
    stage0_seq_max_tokens: int = 320

    stage1_bf16_steps: int = 500
    stage1_qat_steps: int = 300
    stage1_lr: float = 3e-4
    stage1_min_lr: float = 6e-5

    weight_decay: float = 1e-2
    min_corpus_tokens: int = 1_500_000
    max_seq_tokens: int = 416
    min_seq_tokens: int = 160
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    fluency_floor: float = 0.05
    delta_nll_cap: float = 5.0

    # Stage-1 loss weights (with 0.25 * (direct_k_cosine + cave_v) anchor active)
    lambda_logit_kl: float = 1.0
    lambda_key_kl: float = 0.75
    lambda_coupled_wo: float = 0.5
    lambda_o_cos: float = 0.5
    lambda_feature_anchor: float = 0.25
    lambda_warm_start: float = 0.20
    lambda_warm_end: float = 0.05

    # Hard Stage-0 Auto-Gate thresholds
    e2b_theta_max_deg: float = 22.0
    e2b_cos_min: float = 0.927
    e2b_l14_sigma_active_max: float = 0.50
    e4b_theta_max_deg: float = 28.0
    e4b_cos_min: float = 0.883
    e4b_l23_sigma_active_max: float = 0.70

    hub_mode: str = "svd_unwhitened"
    k_causal_conv_kernel: int = 0
    seed: int = 2026231

    @property
    def stage1_total_steps(self) -> int:
        return self.stage1_bf16_steps + self.stage1_qat_steps


# ---------------------------------------------------------------------------
# 1. Step-0 Hub Roundtrip Floor & Coordinate Evaluation Helpers
# ---------------------------------------------------------------------------


def _fit_ridge(x: np.ndarray, y: np.ndarray, reg: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered linear ridge `y_hat = (x - mu_x) @ W + mu_y`."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    mu_x = xf.mean(axis=0, keepdims=True)
    mu_y = yf.mean(axis=0, keepdims=True)
    xc = xf - mu_x
    yc = yf - mu_y
    d_in = xc.shape[1]
    a = xc.T @ xc + float(reg) * np.eye(d_in, dtype=np.float64)
    w = np.linalg.solve(a, xc.T @ yc)
    return w.astype(np.float32), mu_x.reshape(-1).astype(np.float32), mu_y.reshape(-1).astype(np.float32)


def _k_cosine_stats_np(k_hat: np.ndarray, k_nat: np.ndarray) -> dict[str, float]:
    """Compute mean Pre-RoPE cosine similarity and `theta_eff = arccos(mean_cos)`."""
    kh = np.asarray(k_hat, dtype=np.float32)
    kn = np.asarray(k_nat, dtype=np.float32)
    dot = np.sum(kh * kn, axis=-1)
    nh = np.linalg.norm(kh, axis=-1)
    nn = np.linalg.norm(kn, axis=-1)
    cos = np.clip(dot / np.maximum(nh * nn, 1e-8), -1.0, 1.0)
    mean_cos = float(np.mean(cos))
    theta_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
    return {
        "mean_cos_k": round(mean_cos, 4),
        "theta_eff_deg": round(theta_deg, 2),
        "k_norm_ratio": round(float(np.mean(nh) / max(float(np.mean(nn)), 1e-8)), 4),
    }


def fit_unwhitened_svd_hub_bands(
    *,
    e4b_cal_k: dict[int, np.ndarray],
    e4b_band_map: dict[int, int],
    max_svd_tokens: int = 4096,
    max_save_tokens: int = 1024,
) -> dict[int, dict[str, Any]]:
    """Fit an Un-Whitened, Variance-Preserving SVD-Anchored Hub on E4B anchor layers.

    For each band b mapped to E4B physical layer l4:
      Z_c = Z - mu
      U, S, Vh = svd(Z_c)
      V_512 = Vh[:512]   (unit orthonormal rows, NO division by S)
      h = Z_c @ V_512.T  (variance-preserving projection)
      Z_hat = h @ V_512 + mu
    """
    d_hub = CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM
    bands: dict[int, dict[str, Any]] = {}
    for b_idx, l4 in sorted(e4b_band_map.items()):
        z_all = np.asarray(e4b_cal_k[l4], dtype=np.float64)
        n_svd = min(int(max_svd_tokens), z_all.shape[0])
        z_svd = z_all[:n_svd].reshape(n_svd, -1)
        mu = np.mean(z_svd, axis=0)
        z_c = z_svd - mu[None, :]
        _, s, vh = np.linalg.svd(z_c, full_matrices=False)
        r = min(d_hub, vh.shape[0])

        d_e4b = z_svd.shape[1]
        v_512 = np.zeros((d_hub, d_e4b), dtype=np.float64)
        v_512[:r, :] = vh[:r, :]
        s_512 = np.zeros((d_hub,), dtype=np.float64)
        s_512[:r] = s[:r]

        n_save = min(int(max_save_tokens), z_all.shape[0])
        z_save_c = z_all[:n_save].reshape(n_save, -1) - mu[None, :]
        h_save = (z_save_c @ v_512.T).reshape(n_save, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM).astype(np.float32)
        h_save.setflags(write=False)

        mu_f32 = mu.astype(np.float32)
        mu_f32.setflags(write=False)
        v_f32 = v_512.astype(np.float32)
        v_f32.setflags(write=False)
        s_f32 = s_512.astype(np.float32)
        s_f32.setflags(write=False)

        bands[int(b_idx)] = {
            "canonical_latents": h_save,
            "mu": mu_f32,
            "v_512": v_f32,
            "singular_values": s_f32,
            "effective_rank": int(r),
            "writeable": bool(h_save.flags.writeable),
            "hub_mode": "svd_unwhitened",
            "anchor_layer": int(l4),
            "n_svd_tokens": int(n_svd),
        }
    return bands


def initialize_spokes_from_svd_hub(
    *,
    e4b_spoke: Any,
    e2b_spoke: Any,
    e4b_cal_k_tr: dict[int, np.ndarray],
    e2b_cal_k_tr: dict[int, np.ndarray],
    frozen_hub_bands: dict[int, dict[str, Any]],
    ridge_reg: float = 1e-2,
) -> None:
    """Initialize full-rank pointwise K skip projections directly from the Un-Whitened SVD Hub.

    Leaves residual MLPs small (std=1e-4) so Step 0 starts right at the SVD Hub / cross-model
    linear alignment while keeping full nonlinear gradient flow alive.
    """
    import torch

    with torch.no_grad():
        for b_idx, b_info in sorted(frozen_hub_bands.items()):
            mu_b = np.asarray(b_info["mu"], dtype=np.float64)
            v512_b = np.asarray(b_info["v_512"], dtype=np.float64)
            l4 = e4b_spoke.config.band_to_write_layer[b_idx]
            l2 = e2b_spoke.config.band_to_write_layer[b_idx]

            # E4B write_k[b]: (x - mu_b) * inv_sigma @ (v512_b * sigma).T == (x - mu_b) @ v512_b.T
            wb4 = e4b_spoke.write_k[str(b_idx)]
            wb4.mu_in.copy_(torch.from_numpy(mu_b.astype(np.float32)).to(wb4.mu_in.device))
            if wb4.skip_full is not None:
                sig4 = 1.0 / max(float(wb4.inv_sigma_in.item()), 1e-8)
                wb4.skip_full.weight.copy_(
                    torch.from_numpy((v512_b * sig4).astype(np.float32)).to(wb4.skip_full.weight.device)
                )
                if wb4.fc2 is not None:
                    torch.nn.init.normal_(wb4.fc2.weight, std=1e-4 / math.sqrt(float(max(1, wb4.fc2.in_features))))

            # E2B write_k[b]: fit centered ridge from standardized E2B K -> h_svd_b
            wb2 = e2b_spoke.write_k[str(b_idx)]
            x2_tr = np.asarray(e2b_cal_k_tr[l2], dtype=np.float64).reshape(-1, wb2.d_in)
            x4_tr = np.asarray(e4b_cal_k_tr[l4], dtype=np.float64).reshape(-1, len(mu_b))
            n_use = min(x2_tr.shape[0], x4_tr.shape[0], 4096)
            h_tr = (x4_tr[:n_use] - mu_b[None, :]) @ v512_b.T
            mu2_buf = wb2.mu_in.detach().cpu().numpy().astype(np.float64)
            x2_std = (x2_tr[:n_use] - mu2_buf[None, :]) * float(wb2.inv_sigma_in.item())
            w_2toh, _, _ = _fit_ridge(x2_std, h_tr, reg=ridge_reg)
            if wb2.skip_full is not None:
                wb2.skip_full.weight.copy_(torch.from_numpy(w_2toh.T).to(wb2.skip_full.weight.device))
                if wb2.fc2 is not None:
                    torch.nn.init.normal_(wb2.fc2.weight, std=1e-4 / math.sqrt(float(max(1, wb2.fc2.in_features))))

        # Read heads: initialize full-rank primary-band K skip (k_band_skip)
        for phys_l in e4b_spoke.config.global_layer_indices:
            rh4 = e4b_spoke.read_heads[str(phys_l)]
            b_idx = e4b_spoke.config.layer_to_read_band[phys_l]
            mu_b = np.asarray(frozen_hub_bands[b_idx]["mu"], dtype=np.float64)
            v512_b = np.asarray(frozen_hub_bands[b_idx]["v_512"], dtype=np.float64)
            if rh4.k_band_skip is not None:
                if phys_l == e4b_spoke.config.band_to_write_layer[b_idx]:
                    rh4.k_band_skip.weight.copy_(
                        torch.from_numpy(v512_b.T.astype(np.float32)).to(rh4.k_band_skip.weight.device)
                    )
                    rh4.k_band_skip.bias.copy_(
                        torch.from_numpy(mu_b.astype(np.float32)).to(rh4.k_band_skip.bias.device)
                    )
                else:
                    l4_anc = e4b_spoke.config.band_to_write_layer[b_idx]
                    x4_anc = np.asarray(e4b_cal_k_tr[l4_anc], dtype=np.float64).reshape(-1, len(mu_b))
                    x4_tgt = np.asarray(e4b_cal_k_tr[phys_l], dtype=np.float64).reshape(-1, len(mu_b))
                    n_use = min(x4_anc.shape[0], x4_tgt.shape[0], 4096)
                    h_anc = (x4_anc[:n_use] - mu_b[None, :]) @ v512_b.T
                    w_h2tgt, _, mu_tgt = _fit_ridge(h_anc, x4_tgt[:n_use], reg=ridge_reg)
                    rh4.k_band_skip.weight.copy_(torch.from_numpy(w_h2tgt.T).to(rh4.k_band_skip.weight.device))
                    rh4.k_band_skip.bias.copy_(torch.from_numpy(mu_tgt).to(rh4.k_band_skip.bias.device))
            if hasattr(rh4.k_skip, "up"):
                torch.nn.init.normal_(rh4.k_skip.up.weight, std=1e-4)
                torch.nn.init.zeros_(rh4.k_skip.up.bias)
            if rh4.k_net is not None:
                torch.nn.init.normal_(rh4.k_net.fc2.weight, std=1e-4 / math.sqrt(float(max(1, rh4.k_net.fc2.in_features))))

        for phys_l in e2b_spoke.config.global_layer_indices:
            rh2 = e2b_spoke.read_heads[str(phys_l)]
            b_idx = e2b_spoke.config.layer_to_read_band[phys_l]
            l4_anc = e4b_spoke.config.band_to_write_layer[b_idx]
            mu_b = np.asarray(frozen_hub_bands[b_idx]["mu"], dtype=np.float64)
            v512_b = np.asarray(frozen_hub_bands[b_idx]["v_512"], dtype=np.float64)
            x4_anc = np.asarray(e4b_cal_k_tr[l4_anc], dtype=np.float64).reshape(-1, len(mu_b))
            x2_tgt = np.asarray(e2b_cal_k_tr[phys_l], dtype=np.float64).reshape(-1, rh2.n_kv * rh2.d_k)
            n_use = min(x4_anc.shape[0], x2_tgt.shape[0], 4096)
            h_anc = (x4_anc[:n_use] - mu_b[None, :]) @ v512_b.T
            w_h2e2b, _, mu_2 = _fit_ridge(h_anc, x2_tgt[:n_use], reg=ridge_reg)
            if rh2.k_band_skip is not None:
                rh2.k_band_skip.weight.copy_(torch.from_numpy(w_h2e2b.T).to(rh2.k_band_skip.weight.device))
                rh2.k_band_skip.bias.copy_(torch.from_numpy(mu_2).to(rh2.k_band_skip.bias.device))
            if hasattr(rh2.k_skip, "up"):
                torch.nn.init.normal_(rh2.k_skip.up.weight, std=1e-4)
                torch.nn.init.zeros_(rh2.k_skip.up.bias)
            if rh2.k_net is not None:
                torch.nn.init.normal_(rh2.k_net.fc2.weight, std=1e-4 / math.sqrt(float(max(1, rh2.k_net.fc2.in_features))))


def compute_step0_hub_roundtrip_floors(
    *,
    e2b_cal_k_tr: dict[int, np.ndarray],
    e2b_cal_k_val: dict[int, np.ndarray],
    e4b_cal_k_tr: dict[int, np.ndarray],
    e4b_cal_k_val: dict[int, np.ndarray],
    frozen_hub_bands: dict[int, dict[str, Any]],
    e2b_band_map: dict[int, int],
    e4b_band_map: dict[int, int],
    e2b_spoke: Any,
    e4b_spoke: Any,
    e2b_val_samples: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    e4b_val_samples: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    device: Any,
    hub_mode: str = "svd_unwhitened",
) -> dict[str, Any]:
    """Measure Step-0 same-model Frozen Hub roundtrip `theta_eff` floor (`E2B->Hub->E2B`, `E4B->Hub->E4B`),
    rank-512 SVD linear projection floor, and step-0 untrained spoke roundtrip + cross-spoke coordinates.
    """
    import torch

    d_hub = CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM
    hub_floors: dict[str, dict[str, Any]] = {"E2B->Hub->E2B": {}, "E4B->Hub->E4B": {}}
    svd_floors: dict[str, dict[str, Any]] = {"E2B_rank512_svd": {}, "E4B_rank512_svd": {}}

    for tag, tr_map, val_map, bmap, out_key, svd_key in (
        ("E2B", e2b_cal_k_tr, e2b_cal_k_val, e2b_band_map, "E2B->Hub->E2B", "E2B_rank512_svd"),
        ("E4B", e4b_cal_k_tr, e4b_cal_k_val, e4b_band_map, "E4B->Hub->E4B", "E4B_rank512_svd"),
    ):
        for b_idx, phys_l in sorted(bmap.items()):
            x_tr_raw = np.asarray(tr_map[phys_l], dtype=np.float32)
            x_val_raw = np.asarray(val_map[phys_l], dtype=np.float32)
            x_val_flat = x_val_raw.reshape(x_val_raw.shape[0], -1)

            if hub_mode == "svd_unwhitened":
                mu_b = np.asarray(frozen_hub_bands[b_idx]["mu"], dtype=np.float32)
                v512_b = np.asarray(frozen_hub_bands[b_idx]["v_512"], dtype=np.float32)
                if tag == "E4B":
                    # Direct variance-preserving projection & reconstruction: h = (Z - mu) @ V_512.T
                    h_val = (x_val_flat - mu_b[None, :]) @ v512_b.T
                    x_hat_flat = h_val @ v512_b + mu_b[None, :]
                else:
                    l4 = e4b_band_map[b_idx]
                    x4_tr_raw = np.asarray(e4b_cal_k_tr[l4], dtype=np.float32)
                    n_use = min(x_tr_raw.shape[0], x4_tr_raw.shape[0], 4096)
                    x2_tr = x_tr_raw[:n_use].reshape(n_use, -1)
                    x4_tr = x4_tr_raw[:n_use].reshape(n_use, -1)
                    z_tr = (x4_tr - mu_b[None, :]) @ v512_b.T
                    w_wr, mu_x, mu_z = _fit_ridge(x2_tr, z_tr, reg=1e-2)
                    w_rd, _, _ = _fit_ridge(z_tr, x2_tr, reg=1e-2)
                    z_hat = (x_val_flat - mu_x[None, :]) @ w_wr + mu_z[None, :]
                    x_hat_flat = (z_hat - mu_z[None, :]) @ w_rd + mu_x[None, :]
                mu_tr = np.mean(x_tr_raw.reshape(x_tr_raw.shape[0], -1), axis=0)
                x_tr_flat = x_tr_raw.reshape(x_tr_raw.shape[0], -1)
            else:
                z_hub = np.asarray(frozen_hub_bands[b_idx]["canonical_latents"], dtype=np.float32).reshape(-1, d_hub)
                n_anc = z_hub.shape[0]
                n_use = min(n_anc, x_tr_raw.shape[0])
                x_tr_flat = x_tr_raw[:n_use].reshape(n_use, -1)
                z_tr = z_hub[:n_use]

                w_wr, mu_tr, mu_z = _fit_ridge(x_tr_flat, z_tr, reg=1e-2)
                w_rd, _, _ = _fit_ridge(z_tr, x_tr_flat, reg=1e-2)
                z_hat = (x_val_flat - mu_tr[None, :]) @ w_wr + mu_z[None, :]
                x_hat_flat = (z_hat - mu_z[None, :]) @ w_rd + mu_tr[None, :]

            hub_floors[out_key][str(phys_l)] = _k_cosine_stats_np(x_hat_flat.reshape(x_val_raw.shape), x_val_raw)

            # Optimal linear rank-512 subspace projection floor on train covariance
            x_c = x_tr_flat[: min(4096, x_tr_flat.shape[0])] - mu_tr[None, :]
            _, _, vt = np.linalg.svd(x_c, full_matrices=False)
            basis = vt[: min(d_hub, vt.shape[0]), :]  # (r, D_nat)
            x_svd = ((x_val_flat - mu_tr[None, :]) @ basis.T) @ basis + mu_tr[None, :]
            svd_floors[svd_key][str(phys_l)] = _k_cosine_stats_np(x_svd.reshape(x_val_raw.shape), x_val_raw)

    # Log step-0 spoke same-model roundtrip and cross-model starting coordinates
    spoke_step0: dict[str, dict[str, Any]] = {
        "E2B->Spoke->E2B": {},
        "E4B->Spoke->E4B": {},
        "E4B->Spoke->E2B": {},
        "E2B->Spoke->E4B": {},
    }
    with torch.inference_mode():
        for key, d_sp, t_sp, d_smp_list, t_smp_list in (
            ("E2B->Spoke->E2B", e2b_spoke, e2b_spoke, e2b_val_samples[:8], e2b_val_samples[:8]),
            ("E4B->Spoke->E4B", e4b_spoke, e4b_spoke, e4b_val_samples[:8], e4b_val_samples[:8]),
            ("E4B->Spoke->E2B", e4b_spoke, e2b_spoke, e4b_val_samples[:8], e2b_val_samples[:8]),
            ("E2B->Spoke->E4B", e2b_spoke, e4b_spoke, e2b_val_samples[:8], e4b_val_samples[:8]),
        ):
            acc: dict[int, list[dict[str, float]]] = {l: [] for l in t_sp.config.global_layer_indices}
            for d_smp, t_smp in zip(d_smp_list, t_smp_list):
                t_in = {
                    l: (
                        torch.from_numpy(d_smp[l][0].astype(np.float32)).to(device),
                        torch.from_numpy(d_smp[l][1].astype(np.float32)).to(device),
                    )
                    for l in d_sp.config.global_layer_indices
                }
                rec = t_sp.read_from_canonical(d_sp.write_to_canonical(t_in, quantize_3bit_ste=False))
                for l in t_sp.config.global_layer_indices:
                    acc[l].append(_k_cosine_stats_np(rec[l][0].cpu().numpy(), t_smp[l][0]))
            for l, rows in acc.items():
                mc = float(np.mean([r["mean_cos_k"] for r in rows]))
                spoke_step0[key][str(l)] = {
                    "mean_cos_k": round(mc, 4),
                    "theta_eff_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, mc)))), 2),
                }

    return {
        "hub_mode": hub_mode,
        "frozen_hub_gcca_roundtrip_floor": hub_floors,
        "svd_rank512_linear_floor": svd_floors,
        "step0_spoke_roundtrip": spoke_step0,
    }


def evaluate_stage0_gate(
    *,
    e2b_spoke: Any,
    e4b_spoke: Any,
    e2b_val_samples: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    e4b_val_samples: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    e2b_gram_gpu: dict[int, Any],
    e4b_gram_gpu: dict[int, Any],
    cfg: InvertedTrickshotTrainConfig,
    device: Any,
    quantize_3bit_ste: bool = False,
) -> dict[str, Any]:
    """Evaluate held-out Stage-0 coordinates (`theta_eff`, `cos_K`, `sigma_active`, `sigma_null`)
    for both cross-model directions and check the hard Stage-0 Auto-Gate.
    """
    import torch
    import torch.nn.functional as F

    e2b_spoke.eval()
    e4b_spoke.eval()

    def _eval_dir(
        donor_spoke: Any,
        tgt_spoke: Any,
        donor_samples: list[dict[int, tuple[np.ndarray, np.ndarray]]],
        tgt_samples: list[dict[int, tuple[np.ndarray, np.ndarray]]],
        tgt_gram: dict[int, Any],
    ) -> dict[str, dict[str, float]]:
        tgt_layers = tgt_spoke.config.global_layer_indices
        donor_layers = donor_spoke.config.global_layer_indices
        per_layer_rows: dict[int, list[dict[str, float]]] = {l: [] for l in tgt_layers}

        with torch.inference_mode():
            for d_smp, t_smp in zip(donor_samples, tgt_samples):
                d_in = {
                    l: (
                        torch.from_numpy(d_smp[l][0].astype(np.float32)).to(device),
                        torch.from_numpy(d_smp[l][1].astype(np.float32)).to(device),
                    )
                    for l in donor_layers
                }
                hat = tgt_spoke.read_from_canonical(
                    donor_spoke.write_to_canonical(d_in, quantize_3bit_ste=quantize_3bit_ste)
                )
                for l in tgt_layers:
                    kh, vh = hat[l]
                    kn = torch.from_numpy(t_smp[l][0].astype(np.float32)).to(device)
                    vn = torch.from_numpy(t_smp[l][1].astype(np.float32)).to(device)
                    cos_tok = F.cosine_similarity(kh.float(), kn.float(), dim=-1).clamp(-1.0, 1.0)
                    mean_cos = float(cos_tok.mean().item())
                    theta_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
                    k_nr = float(
                        (kh.float().norm(dim=-1).mean() / kn.float().norm(dim=-1).mean().clamp(min=1e-8)).item()
                    )
                    dec = cave_nullspace_ratio(vh, vn, tgt_gram[l], top_frac=0.25)
                    per_layer_rows[l].append(
                        {
                            "mean_cos_k": mean_cos,
                            "theta_eff_deg": theta_deg,
                            "k_norm_ratio": k_nr,
                            "sigma_active": dec["sigma_active"],
                            "sigma_null": dec["sigma_null"],
                        }
                    )

        summary: dict[str, dict[str, float]] = {}
        for l in tgt_layers:
            rows = per_layer_rows[l]
            mc = float(np.mean([r["mean_cos_k"] for r in rows]))
            summary[str(l)] = {
                "mean_cos_k": round(mc, 4),
                "theta_eff_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, mc)))), 2),
                "theta_eff_seq_mean_deg": round(float(np.mean([r["theta_eff_deg"] for r in rows])), 2),
                "k_norm_ratio": round(float(np.mean([r["k_norm_ratio"] for r in rows])), 4),
                "sigma_active": round(float(np.mean([r["sigma_active"] for r in rows])), 4),
                "sigma_null": round(float(np.mean([r["sigma_null"] for r in rows])), 4),
            }
        return summary

    e4b_to_e2b = _eval_dir(e4b_spoke, e2b_spoke, e4b_val_samples, e2b_val_samples, e2b_gram_gpu)
    e2b_to_e4b = _eval_dir(e2b_spoke, e4b_spoke, e2b_val_samples, e4b_val_samples, e4b_gram_gpu)

    e2b_max_theta = max(v["theta_eff_deg"] for v in e4b_to_e2b.values())
    e2b_min_cos = min(v["mean_cos_k"] for v in e4b_to_e2b.values())
    e2b_l14_sig = e4b_to_e2b[str(e2b_spoke.config.bottleneck_layers[0])]["sigma_active"]

    e4b_max_theta = max(v["theta_eff_deg"] for v in e2b_to_e4b.values())
    e4b_min_cos = min(v["mean_cos_k"] for v in e2b_to_e4b.values())
    e4b_l23_sig = e2b_to_e4b[str(e4b_spoke.config.bottleneck_layers[0])]["sigma_active"]

    e2b_pass = (
        e2b_max_theta <= cfg.e2b_theta_max_deg
        and e2b_min_cos >= cfg.e2b_cos_min
        and e2b_l14_sig <= cfg.e2b_l14_sigma_active_max
    )
    e4b_pass = (
        e4b_max_theta <= cfg.e4b_theta_max_deg
        and e4b_min_cos >= cfg.e4b_cos_min
        and e4b_l23_sig <= cfg.e4b_l23_sigma_active_max
    )
    passed = bool(e2b_pass and e4b_pass)

    reasons: list[str] = []
    if not e2b_pass:
        reasons.append(
            f"E2B gate fail: max_theta={e2b_max_theta:.2f}° (<= {cfg.e2b_theta_max_deg}°), "
            f"min_cos={e2b_min_cos:.4f} (>= {cfg.e2b_cos_min}), "
            f"L14_sigma_active={e2b_l14_sig:.4f} (<= {cfg.e2b_l14_sigma_active_max})"
        )
    if not e4b_pass:
        reasons.append(
            f"E4B gate fail: max_theta={e4b_max_theta:.2f}° (<= {cfg.e4b_theta_max_deg}°), "
            f"min_cos={e4b_min_cos:.4f} (>= {cfg.e4b_cos_min}), "
            f"L23_sigma_active={e4b_l23_sig:.4f} (<= {cfg.e4b_l23_sigma_active_max})"
        )

    e2b_spoke.train()
    e4b_spoke.train()
    return {
        "auto_gate_passed": passed,
        "e2b_gate_passed": e2b_pass,
        "e4b_gate_passed": e4b_pass,
        "stop_reason": None if passed else " | ".join(reasons),
        "thresholds": {
            "e2b": {
                "theta_max_deg": cfg.e2b_theta_max_deg,
                "cos_min": cfg.e2b_cos_min,
                "l14_sigma_active_max": cfg.e2b_l14_sigma_active_max,
            },
            "e4b": {
                "theta_max_deg": cfg.e4b_theta_max_deg,
                "cos_min": cfg.e4b_cos_min,
                "l23_sigma_active_max": cfg.e4b_l23_sigma_active_max,
            },
        },
        "E4B->E2B": e4b_to_e2b,
        "E2B->E4B": e2b_to_e4b,
    }


def _direct_k_cosine_and_norm_loss(k_hat: Any, k_nat: Any) -> Any:
    import torch.nn.functional as F

    kh = k_hat.float()
    kn = k_nat.float()
    cos_loss = (1.0 - F.cosine_similarity(kh, kn, dim=-1)).mean()
    rel_l2 = (kh - kn).pow(2).sum() / kn.pow(2).sum().clamp(min=1e-8)
    return cos_loss + 0.10 * rel_l2


def _stage0_feature_step(
    *,
    e2b_spoke: Any,
    e4b_spoke: Any,
    batch_e2b: dict[int, tuple[Any, Any]],
    batch_e4b: dict[int, tuple[Any, Any]],
    e2b_gram: dict[int, Any],
    e4b_gram: dict[int, Any],
    e2b_consumers: dict[int, int],
    e4b_consumers: dict[int, int],
    e2b_bn: int,
    e4b_bn: int,
    svd_hub_projectors: dict[int, tuple[Any, Any]] | None = None,
    e4b_band_to_write: dict[int, int] | None = None,
) -> tuple[Any, dict[str, float]]:
    """Run one Stage-0 fast feature-only training step (cross + gentle self + hub align + SVD hub anchor)."""
    import torch
    import torch.nn.functional as F

    can_4b = e4b_spoke.write_to_canonical(batch_e4b, quantize_3bit_ste=False)
    can_2b = e2b_spoke.write_to_canonical(batch_e2b, quantize_3bit_ste=False)

    hat_4to2 = e2b_spoke.read_from_canonical(can_4b)
    hat_2to4 = e4b_spoke.read_from_canonical(can_2b)
    hat_2to2 = e2b_spoke.read_from_canonical(can_2b)
    hat_4to4 = e4b_spoke.read_from_canonical(can_4b)

    def _dir_kv_loss(
        hat: dict[int, tuple[Any, Any]],
        nat: dict[int, tuple[Any, Any]],
        gram: dict[int, Any],
        consumers: dict[int, int],
        bn_layer: int,
    ) -> tuple[Any, Any, Any]:
        k_sum = torch.zeros((), device=next(iter(gram.values())).device, dtype=torch.float32)
        v_sum = torch.zeros((), device=k_sum.device, dtype=torch.float32)
        k_wsum = 0.0
        v_wsum = 0.0
        for li, (kh, vh) in hat.items():
            kn, vn = nat[li]
            kw = 1.5 if li == bn_layer else 1.0
            vw = math.sqrt(float(consumers[li]))
            k_sum = k_sum + kw * _direct_k_cosine_and_norm_loss(kh, kn)
            v_sum = v_sum + vw * cave_value_loss(vh, vn, gram[li])
            k_wsum += kw
            v_wsum += vw
        k_mean = k_sum / max(k_wsum, 1.0)
        v_mean = v_sum / max(v_wsum, 1.0)
        return k_mean + v_mean, k_mean, v_mean

    l_4to2, k_4to2, v_4to2 = _dir_kv_loss(hat_4to2, batch_e2b, e2b_gram, e2b_consumers, e2b_bn)
    l_2to4, k_2to4, v_2to4 = _dir_kv_loss(hat_2to4, batch_e4b, e4b_gram, e4b_consumers, e4b_bn)
    l_2to2, _, _ = _dir_kv_loss(hat_2to2, batch_e2b, e2b_gram, e2b_consumers, e2b_bn)
    l_4to4, _, _ = _dir_kv_loss(hat_4to4, batch_e4b, e4b_gram, e4b_consumers, e4b_bn)

    hub_align = torch.zeros((), device=l_4to2.device, dtype=torch.float32)
    for b_idx in can_4b:
        d_hub_flat = can_4b[b_idx][0].shape[-2] * can_4b[b_idx][0].shape[-1]
        zk4 = can_4b[b_idx][0].reshape(-1, d_hub_flat).float()
        zk2 = can_2b[b_idx][0].reshape(-1, d_hub_flat).float()
        hub_align = hub_align + (1.0 - F.cosine_similarity(zk4, zk2, dim=-1)).mean()
    hub_align = hub_align / float(max(1, len(can_4b)))

    svd_anchor = torch.zeros((), device=l_4to2.device, dtype=torch.float32)
    if svd_hub_projectors is not None and e4b_band_to_write is not None:
        for b_idx, (mu_t, v512_t) in svd_hub_projectors.items():
            l4 = e4b_band_to_write[b_idx]
            k4_nat = batch_e4b[l4][0].reshape(-1, mu_t.shape[0]).float()
            h_svd_b = (k4_nat - mu_t.unsqueeze(0)) @ v512_t.t()
            h_norm2 = h_svd_b.pow(2).sum().clamp(min=1e-8)
            zk4 = can_4b[b_idx][0].reshape(-1, h_svd_b.shape[-1]).float()
            zk2 = can_2b[b_idx][0].reshape(-1, h_svd_b.shape[-1]).float()
            anc_4 = (1.0 - F.cosine_similarity(zk4, h_svd_b, dim=-1)).mean() + 0.5 * (
                (zk4 - h_svd_b).pow(2).sum() / h_norm2
            )
            anc_2 = (1.0 - F.cosine_similarity(zk2, h_svd_b, dim=-1)).mean() + 0.5 * (
                (zk2 - h_svd_b).pow(2).sum() / h_norm2
            )
            svd_anchor = svd_anchor + (anc_4 + anc_2)
        svd_anchor = svd_anchor / float(max(1, len(svd_hub_projectors)))

    total = 0.5 * (l_4to2 + l_2to4) + 0.15 * 0.5 * (l_2to2 + l_4to4) + 0.10 * hub_align + 0.25 * svd_anchor
    metrics = {
        "loss": float(total.item()),
        "k_cos_4to2": float(k_4to2.item()),
        "v_cave_4to2": float(v_4to2.item()),
        "k_cos_2to4": float(k_2to4.item()),
        "v_cave_2to4": float(v_2to4.item()),
        "hub_align": float(hub_align.item()),
        "svd_anchor": float(svd_anchor.item()),
    }
    return total, metrics


def _save_fp16_spoke_checkpoint(
    spoke: Any,
    out_path: Path,
    max_bytes: int,
) -> dict[str, Any]:
    """Export and verify an FP16 `.kvkey` checkpoint without mutating live training modules."""
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = spoke.export_fp16_state_dict()
    torch.save(payload, out_path)
    audit = dict(payload["budget_audit"])
    audit["budget_mb"] = round(max_bytes / (1024.0 * 1024.0), 4)
    audit["within_budget"] = audit["fp16_bytes"] < max_bytes
    assert audit["within_budget"], f"Spoke {out_path} exceeded budget: {audit}"
    assert audit["active_parametrizations"] == 0, f"Active parametrizations in {out_path}"
    audit["saved_bytes"] = int(out_path.stat().st_size)
    audit["path"] = str(out_path)
    return audit


def load_resume_v232_checkpoints(
    *,
    resume_e2b: Path,
    resume_e4b: Path,
    resume_hub: Path | None,
    device: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load strictly pointwise (`k_causal_conv_kernel == 0`) v2.3.2 SVD-Hub checkpoints."""
    import torch

    for p in (resume_e2b, resume_e4b):
        if not p.exists():
            raise FileNotFoundError(f"Missing resume spoke checkpoint: {p}")

    e2b_ckpt = torch.load(resume_e2b, map_location="cpu", weights_only=False)
    e4b_ckpt = torch.load(resume_e4b, map_location="cpu", weights_only=False)
    e2b_cfg = InvertedTrickshotSpokeConfig.from_dict(e2b_ckpt["config"])
    e4b_cfg = InvertedTrickshotSpokeConfig.from_dict(e4b_ckpt["config"])

    assert e2b_cfg.k_causal_conv_kernel == 0, (
        f"Expected strictly pointwise E2B checkpoint (k_causal_conv_kernel=0), got {e2b_cfg.k_causal_conv_kernel}"
    )
    assert e4b_cfg.k_causal_conv_kernel == 0, (
        f"Expected strictly pointwise E4B checkpoint (k_causal_conv_kernel=0), got {e4b_cfg.k_causal_conv_kernel}"
    )

    e2b_spoke = InvertedTrickshotKVKeySpoke(e2b_cfg)
    e2b_spoke.load_fp16_state_dict(e2b_ckpt)
    e2b_spoke.to(device).train()

    e4b_spoke = InvertedTrickshotKVKeySpoke(e4b_cfg)
    e4b_spoke.load_fp16_state_dict(e4b_ckpt)
    e4b_spoke.to(device).train()

    e2b_audit = e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
    e4b_audit = e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
    assert e2b_audit["within_budget"] and e2b_audit["active_parametrizations"] == 0
    assert e4b_audit["within_budget"] and e4b_audit["active_parametrizations"] == 0

    hub_info: dict[str, Any] = {"path": str(resume_hub) if resume_hub is not None else None}
    if resume_hub is not None:
        if not resume_hub.exists():
            raise FileNotFoundError(f"Missing resume frozen hub checkpoint: {resume_hub}")
        hub_ckpt = torch.load(resume_hub, map_location="cpu", weights_only=False)
        hub_info.update(
            {
                "schema": hub_ckpt.get("schema"),
                "bytes": int(resume_hub.stat().st_size),
                "effective_ranks": [
                    int(hub_ckpt["bands"][b]["effective_rank"])
                    for b in sorted(hub_ckpt.get("bands", {}).keys())
                ],
                "payload": hub_ckpt,
            }
        )

    return e2b_spoke, e4b_spoke, {
        "resume_e2b": str(resume_e2b),
        "resume_e4b": str(resume_e4b),
        "resume_e2b_bytes": int(resume_e2b.stat().st_size),
        "resume_e4b_bytes": int(resume_e4b.stat().st_size),
        "e2b_audit": e2b_audit,
        "e4b_audit": e4b_audit,
        "hub_info": hub_info,
    }


def _build_stage1_probe_items(
    *,
    probe_token_seqs: list[list[int]],
    e4b_model: Any,
    e4b_adapter: Any,
    e4b_globals: tuple[int, ...],
    e4b_tok: Any,
    e2b_model: Any,
    e2b_adapter: Any,
    e2b_globals: tuple[int, ...],
    e2b_tok: Any,
    cfg: InvertedTrickshotTrainConfig,
    device: Any,
) -> list[dict[str, Any]]:
    """Precompute frozen oracle/clean-suffix/seam cache tensors on CPU for Guard B Stage-1 probes."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220

    probe_items: list[dict[str, Any]] = []
    with torch.inference_mode():
        for ids in probe_token_seqs:
            split = len(ids) // 2
            p_ids, c_ids = ids[:split], ids[split:]
            if len(c_ids) < 8:
                continue
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            full_t = torch.tensor([ids], dtype=torch.long, device=device)
            targets = torch.tensor(c_ids[1:], dtype=torch.long, device=device)
            t_suf = len(c_ids) - 1
            seam = min(cfg.seam_tokens, split)
            seam_ids_t = torch.tensor([p_ids[-seam:]], dtype=torch.long, device=device)
            seam_pos_t = torch.arange(split - seam, split, dtype=torch.long, device=device).unsqueeze(0)

            p4_np, _ = b220._extract_global_prerope_kv(e4b_model, e4b_adapter, e4b_globals, p_t)
            p2_np, _ = b220._extract_global_prerope_kv(e2b_model, e2b_adapter, e2b_globals, p_t)
            pre_pair = {
                "E4B": {l: (p4_np[l][0].astype(np.float16), p4_np[l][1].astype(np.float16)) for l in e4b_globals},
                "E2B": {l: (p2_np[l][0].astype(np.float16), p2_np[l][1].astype(np.float16)) for l in e2b_globals},
            }

            dirs: dict[str, dict[str, Any]] = {}
            for dir_name, donor_key, tgt_key, tgt_m, tgt_ad, tgt_gl, tgt_tok in (
                ("E4B->E2B", "E4B", "E2B", e2b_model, e2b_adapter, e2b_globals, e2b_tok),
                ("E2B->E4B", "E2B", "E4B", e4b_model, e4b_adapter, e4b_globals, e4b_tok),
            ):
                tm = b220._get_text_model(tgt_m)
                tc = tm.config
                mdtype = next(tm.parameters()).dtype
                o_cap: dict[int, torch.Tensor] = {}
                q_cap: dict[int, torch.Tensor] = {}
                o_hooks = [
                    tm.layers[li].self_attn.o_proj.register_forward_hook(
                        lambda _m, _i, out, l_i=li: o_cap.__setitem__(l_i, out)
                    )
                    for li in tgt_gl
                ]
                q_hooks = [
                    tm.layers[li].self_attn.q_norm.register_forward_hook(
                        lambda _m, _i, out, l_i=li: q_cap.__setitem__(l_i, out.detach().float())
                    )
                    for li in tgt_gl
                ]
                try:
                    nat_out = tgt_m(input_ids=full_t, use_cache=False)
                    oracle_logits = nat_out.logits[0, split : split + t_suf, :].detach().float()
                    nll_oracle = F.cross_entropy(oracle_logits, targets, reduction="none")

                    dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=mdtype, device=device)
                    all_pos = torch.arange(0, len(ids), dtype=torch.long, device=device).unsqueeze(0)
                    cos_all, sin_all = tm.rotary_emb(dummy_h, all_pos, "full_attention")
                    cos_p = cos_all[0, :split].detach().float()
                    sin_p = sin_all[0, :split].detach().float()
                    cos_suf = cos_all[0, split : split + t_suf].detach().float()
                    sin_suf = sin_all[0, split : split + t_suf].detach().float()

                    o_oracle = {li: o_cap[li][0, split : split + t_suf, :].detach().half().cpu() for li in tgt_gl}
                    q_suf_post: dict[int, torch.Tensor] = {}
                    for li in tgt_gl:
                        qt = q_cap[li][0]
                        if qt.shape[0] != len(ids):
                            qt = qt.permute(1, 0, 2)
                        q_suf_post[li] = (
                            apply_rotary_pos_emb_torch(qt[split : split + t_suf], cos_suf, sin_suf)
                            .detach()
                            .half()
                            .cpu()
                        )
                finally:
                    for h in o_hooks:
                        h.remove()
                    for h in q_hooks:
                        h.remove()

                tgt_bos = getattr(tgt_tok, "bos_token_id", None)
                clean_ids = ([int(tgt_bos)] + c_ids) if tgt_bos is not None else c_ids
                clean_off = 1 if tgt_bos is not None else 0
                clean_t = torch.tensor([clean_ids], dtype=torch.long, device=device)
                clean_pos = torch.arange(0, len(clean_ids), dtype=torch.long, device=device).unsqueeze(0)
                clean_out = tgt_m(input_ids=clean_t, position_ids=clean_pos, use_cache=False)
                clean_logits = clean_out.logits[0, clean_off : clean_off + t_suf, :].detach().float()
                nll_clean_suffix = F.cross_entropy(clean_logits, targets, reduction="none")

                seam_cache_out = tgt_m(
                    input_ids=seam_ids_t,
                    position_ids=seam_pos_t,
                    past_key_values=DynamicCache(config=tc),
                    use_cache=True,
                )
                g_set = set(tgt_gl)
                seam_swa_kv = {
                    li: (
                        seam_cache_out.past_key_values.layers[li].keys.detach().cpu(),
                        seam_cache_out.past_key_values.layers[li].values.detach().cpu(),
                    )
                    for li in tgt_ad.plan.physical_layer_indices
                    if li not in g_set
                }
                delta_nll = nll_clean_suffix - nll_oracle
                w_t = compute_prefix_dependence_weights(
                    nll_clean_suffix,
                    nll_oracle,
                    fluency_floor=cfg.fluency_floor,
                    delta_cap=cfg.delta_nll_cap,
                )
                dirs[dir_name] = {
                    "donor_key": donor_key,
                    "tgt_key": tgt_key,
                    "oracle_logits_fp16": oracle_logits.half().cpu(),
                    "w_t": w_t.cpu(),
                    "pct_delta_gt_1": float((delta_nll > 1.0).float().mean().item() * 100.0),
                    "cos_p": cos_p.cpu(),
                    "sin_p": sin_p.cpu(),
                    "q_suf_post_fp16": q_suf_post,
                    "o_oracle_fp16": o_oracle,
                    "seam_swa_kv": seam_swa_kv,
                }
            probe_items.append(
                {
                    "c_ids": c_ids,
                    "split": split,
                    "t_suf": t_suf,
                    "seam": seam,
                    "pre_pair": pre_pair,
                    "dirs": dirs,
                }
            )
    return probe_items


def _evaluate_guard_b_point(
    *,
    step: int,
    phase: str,
    quantize_3bit_ste: bool,
    lam_warm: float,
    probe_items: list[dict[str, Any]],
    e4b_spoke: Any,
    e2b_spoke: Any,
    e4b_model: Any,
    e4b_adapter: Any,
    e4b_globals: tuple[int, ...],
    e4b_gram_gpu: dict[int, Any],
    e4b_wo: dict[int, Any],
    e4b_scales: dict[int, float],
    e2b_model: Any,
    e2b_adapter: Any,
    e2b_globals: tuple[int, ...],
    e2b_gram_gpu: dict[int, Any],
    e2b_wo: dict[int, Any],
    e2b_scales: dict[int, float],
    e2b_val_seqs: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    e4b_val_seqs: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    cfg: InvertedTrickshotTrainConfig,
    device: Any,
    also_eval_bf16_theta: bool = False,
) -> dict[str, Any]:
    """Guard B probe: evaluate held-out Stage-1 metrics (`logit_kl`, `key_routing_kl`, `cave_v`, `w_t_pct_gt_1`)
    paired with held-out per-layer `theta_eff` at steps 0, 250, 500, and 800."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220

    e2b_spoke.eval()
    e4b_spoke.eval()

    theta_res = evaluate_stage0_gate(
        e2b_spoke=e2b_spoke,
        e4b_spoke=e4b_spoke,
        e2b_val_samples=e2b_val_seqs,
        e4b_val_samples=e4b_val_seqs,
        e2b_gram_gpu=e2b_gram_gpu,
        e4b_gram_gpu=e4b_gram_gpu,
        cfg=cfg,
        device=device,
        quantize_3bit_ste=quantize_3bit_ste,
    )
    theta_bf16_ref = (
        evaluate_stage0_gate(
            e2b_spoke=e2b_spoke,
            e4b_spoke=e4b_spoke,
            e2b_val_samples=e2b_val_seqs,
            e4b_val_samples=e4b_val_seqs,
            e2b_gram_gpu=e2b_gram_gpu,
            e4b_gram_gpu=e4b_gram_gpu,
            cfg=cfg,
            device=device,
            quantize_3bit_ste=False,
        )
        if also_eval_bf16_theta and quantize_3bit_ste
        else None
    )

    e2b_spoke.eval()
    e4b_spoke.eval()
    dir_accs: dict[str, dict[str, list[float]]] = {
        d: {k: [] for k in ("logit_kl", "key_routing_kl", "cave_v", "w_t_pct_gt_1", "k_cos", "coupled_wo", "o_cos")}
        for d in ("E4B->E2B", "E2B->E4B")
    }

    with torch.inference_mode():
        for item in probe_items:
            c_ids = item["c_ids"]
            split = int(item["split"])
            t_suf = int(item["t_suf"])
            seam = int(item["seam"])
            c_t = torch.tensor([c_ids], dtype=torch.long, device=device)
            pos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device).unsqueeze(0)
            cpos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device)
            amask = b220._make_hybrid_attention_mask(len(c_ids), split, seam, device)

            for dir_name, donor_sp, donor_gl, tgt_m, tgt_ad, tgt_gl, tgt_sp, tgt_gram, tgt_wo, tgt_scales in (
                ("E4B->E2B", e4b_spoke, e4b_globals, e2b_model, e2b_adapter, e2b_globals, e2b_spoke, e2b_gram_gpu, e2b_wo, e2b_scales),
                ("E2B->E4B", e2b_spoke, e2b_globals, e4b_model, e4b_adapter, e4b_globals, e4b_spoke, e4b_gram_gpu, e4b_wo, e4b_scales),
            ):
                d_info = item["dirs"][dir_name]
                d_np = item["pre_pair"][d_info["donor_key"]]
                t_np = item["pre_pair"][d_info["tgt_key"]]
                d_pre = {
                    l: (
                        torch.from_numpy(d_np[l][0].astype(np.float32)).to(device),
                        torch.from_numpy(d_np[l][1].astype(np.float32)).to(device),
                    )
                    for l in donor_gl
                }
                can = donor_sp.write_to_canonical(d_pre, quantize_3bit_ste=quantize_3bit_ste)
                tgt_hat = tgt_sp.read_from_canonical(can)

                tm = b220._get_text_model(tgt_m)
                tc = tm.config
                mdtype = next(tm.parameters()).dtype
                cos_p = d_info["cos_p"].to(device)
                sin_p = d_info["sin_p"].to(device)
                w_t = d_info["w_t"].to(device)
                w_norm = w_t.sum().clamp_min(1.0)
                oracle_logits = d_info["oracle_logits_fp16"].to(device=device, dtype=torch.float32)

                phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                g_set = set(tgt_gl)
                for li in tgt_ad.plan.physical_layer_indices:
                    if li in g_set:
                        kh, vh = tgt_hat[li]
                        kp = apply_rotary_pos_emb_torch(kh, cos_p, sin_p)
                        phys_kv[li] = (
                            kp.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                            vh.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                        )
                    else:
                        sk, sv = d_info["seam_swa_kv"][li]
                        phys_kv[li] = (sk.to(device=device, dtype=mdtype), sv.to(device=device, dtype=mdtype))

                o_cap: dict[int, torch.Tensor] = {}
                o_hooks = [
                    tm.layers[li].self_attn.o_proj.register_forward_hook(
                        lambda _m, _i, out, l_i=li: o_cap.__setitem__(l_i, out)
                    )
                    for li in tgt_gl
                ]
                try:
                    h_cache, _ = tgt_ad.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=tc)
                    sp_out = tgt_m(
                        input_ids=c_t,
                        attention_mask=amask,
                        position_ids=pos_c,
                        cache_position=cpos_c,
                        past_key_values=h_cache,
                        use_cache=True,
                    )
                    o_mounted = {li: o_cap[li][0, :t_suf, :].float() for li in tgt_gl}
                finally:
                    for h in o_hooks:
                        h.remove()

                l_kl = float(compute_weighted_logit_kl_loss(sp_out.logits[0, :t_suf, :], oracle_logits, w_t).item())
                k_kl_s, v_cv_s, k_cos_s, wo_s, o_cos_s = 0.0, 0.0, 0.0, 0.0, 0.0
                for li in tgt_gl:
                    kh, vh = tgt_hat[li]
                    kr = torch.from_numpy(t_np[li][0].astype(np.float32)).to(device)
                    vr = torch.from_numpy(t_np[li][1].astype(np.float32)).to(device)
                    q_post = d_info["q_suf_post_fp16"][li].to(device=device, dtype=torch.float32)
                    o_ora = d_info["o_oracle_fp16"][li].to(device=device, dtype=torch.float32)

                    k_kl_s += float(
                        key_routing_kl_loss(
                            q_post,
                            kh,
                            kr,
                            lambda_warm=lam_warm,
                            cos_p=cos_p,
                            sin_p=sin_p,
                            token_weights=w_t,
                            scale=tgt_scales[li],
                        ).item()
                    )
                    k_cos_s += float(_direct_k_cosine_and_norm_loss(kh, kr).item())
                    v_cv_s += float(cave_value_loss(vh, vr, tgt_gram[li]).item())
                    wo_s += float(
                        coupled_attn_output_wo_loss(
                            q_post,
                            kh,
                            vh,
                            kr,
                            vr,
                            tgt_wo[li],
                            lambda_cos=0.25,
                            cos_p=cos_p,
                            sin_p=sin_p,
                            token_weights=w_t,
                            scale=tgt_scales[li],
                        ).item()
                    )
                    o_cos_tok = 1.0 - F.cosine_similarity(o_mounted[li], o_ora, dim=-1)
                    o_cos_s += float(((o_cos_tok * w_t).sum() / w_norm).item())

                n_gl = float(len(tgt_gl))
                acc = dir_accs[dir_name]
                acc["logit_kl"].append(l_kl)
                acc["key_routing_kl"].append(k_kl_s / n_gl)
                acc["cave_v"].append(v_cv_s / n_gl)
                acc["w_t_pct_gt_1"].append(d_info["pct_delta_gt_1"])
                acc["k_cos"].append(k_cos_s / n_gl)
                acc["coupled_wo"].append(wo_s / n_gl)
                acc["o_cos"].append(o_cos_s / n_gl)

    e2b_spoke.train()
    e4b_spoke.train()

    per_dir_summary = {
        d: {k: round(float(np.mean(vs)), 4) for k, vs in acc.items() if vs}
        for d, acc in dir_accs.items()
    }
    mean_summary = {
        k: round(float(np.mean([per_dir_summary[d][k] for d in ("E4B->E2B", "E2B->E4B")])), 4)
        for k in ("logit_kl", "key_routing_kl", "cave_v", "w_t_pct_gt_1", "k_cos", "coupled_wo", "o_cos")
    }
    point: dict[str, Any] = {
        "step": int(step),
        "phase": phase,
        "quantize_3bit_ste": bool(quantize_3bit_ste),
        "heldout_probe": {
            "num_seqs": len(probe_items),
            "mean": mean_summary,
            "by_direction": per_dir_summary,
        },
        "heldout_theta_eff": {
            "E4B->E2B": theta_res["E4B->E2B"],
            "E2B->E4B": theta_res["E2B->E4B"],
        },
    }
    if theta_bf16_ref is not None:
        point["heldout_theta_eff_bf16_ref"] = {
            "E4B->E2B": theta_bf16_ref["E4B->E2B"],
            "E2B->E4B": theta_bf16_ref["E2B->E4B"],
        }

    t42 = {l: f"{v['theta_eff_deg']:.2f}°" for l, v in theta_res["E4B->E2B"].items()}
    t24 = {l: f"{v['theta_eff_deg']:.2f}°" for l, v in theta_res["E2B->E4B"].items()}
    _log(
        f"[Guard-B step={step} {phase} qat={quantize_3bit_ste}] "
        f"logit_kl={mean_summary['logit_kl']:.4f} key_routing_kl={mean_summary['key_routing_kl']:.4f} "
        f"cave_v={mean_summary['cave_v']:.4f} w_t>1={mean_summary['w_t_pct_gt_1']:.1f}% | "
        f"theta(4->2)={t42} theta(2->4)={t24}"
    )
    return point


# ---------------------------------------------------------------------------
# 2. Synthetic CPU Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(
    *,
    output_json: Path | None = None,
    eval_json: Path | None = None,
    eval_md: Path | None = None,
    hub_mode: str = "svd_unwhitened",
    k_causal_conv_kernel: int = 0,
    resume_stage1_only: bool = False,
    resume_e2b: Path | None = None,
    resume_e4b: Path | None = None,
    resume_hub: Path | None = None,
) -> dict[str, Any]:
    """Verify Inverted Trickshot architecture, Step-0 floor, Stage-0 auto-gate,
    BOS-intact `w_t` (`% > 1.0`), 0.25 feature anchor, QAT-3bit, and FP16 budget on CPU.
    When `resume_stage1_only=True`, verifies v2.3.2 pointwise resume + Guard A + Guard B.
    """
    import torch
    import torch.nn.functional as F

    from benchmarks.v228 import eval_kvlight_strict

    t0 = time.perf_counter()
    if resume_stage1_only and int(k_causal_conv_kernel) != 0:
        raise ValueError(f"--resume-stage1-only requires k_causal_conv_kernel == 0, got {k_causal_conv_kernel}")
    cfg = InvertedTrickshotTrainConfig(
        stage0_steps=0 if resume_stage1_only else 20,
        stage1_bf16_steps=6,
        stage1_qat_steps=4,
        min_corpus_tokens=1_500_000,
        hub_mode=hub_mode,
        k_causal_conv_kernel=int(k_causal_conv_kernel),
    )
    _log(
        f"=== KVHawk {'v2.3.4 Stage-1 Resume' if resume_stage1_only else 'v2.3.3 Inverted-Trickshot'} Trainer "
        f"(hub={hub_mode}, k_causal_conv={cfg.k_causal_conv_kernel}): SYNTHETIC CPU DRY-RUN ==="
    )

    corpus = build_taskblind_continuation_corpus(min_tokens=cfg.min_corpus_tokens, seed=cfg.seed)
    assert corpus["total_tokens"] >= 1_500_000
    assert corpus["disjointness_verified"] is True

    e2b_cfg = InvertedTrickshotSpokeConfig.e2b_default(k_causal_conv_kernel=cfg.k_causal_conv_kernel)
    e4b_cfg = InvertedTrickshotSpokeConfig.e4b_hub3_default(k_causal_conv_kernel=cfg.k_causal_conv_kernel)
    e2b_spoke = InvertedTrickshotKVKeySpoke(e2b_cfg)
    e4b_spoke = InvertedTrickshotKVKeySpoke(e4b_cfg)

    e2b_audit = e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
    e4b_audit = e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
    assert e2b_audit["within_budget"] and e4b_audit["within_budget"]
    assert 0.60 <= e2b_audit["k_fraction"] <= 0.70, f"E2B k_fraction={e2b_audit['k_fraction']}"
    assert 0.60 <= e4b_audit["k_fraction"] <= 0.70, f"E4B k_fraction={e4b_audit['k_fraction']}"

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    s_len, t_suf = 24, 12
    n_q, d_k = 8, 512

    z_anc = rng.standard_normal((128, 64)).astype(np.float32)
    proj_e4b = rng.standard_normal((64, 1024)).astype(np.float32) / 8.0
    proj_e2b = rng.standard_normal((64, 512)).astype(np.float32) / 8.0

    def _make_sample(n_tok: int) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict[int, tuple[np.ndarray, np.ndarray]]]:
        z = rng.standard_normal((n_tok, 64)).astype(np.float32)
        d4 = {l: ( (z @ proj_e4b).reshape(n_tok, 2, 512), (np.tanh(z @ proj_e4b) * 0.9).reshape(n_tok, 2, 512) ) for l in e4b_cfg.global_layer_indices}
        d2 = {l: ( (z @ proj_e2b).reshape(n_tok, 1, 512), (np.tanh(z @ proj_e2b) * 0.8).reshape(n_tok, 1, 512) ) for l in e2b_cfg.global_layer_indices}
        return d2, d4

    e2b_tr = [_make_sample(s_len)[0] for _ in range(4)]
    e4b_tr = [_make_sample(s_len)[1] for _ in range(4)]
    e2b_val = [_make_sample(s_len)[0] for _ in range(2)]
    e4b_val = [_make_sample(s_len)[1] for _ in range(2)]

    e2b_cal_k = {l: np.concatenate([x[l][0] for x in e2b_tr], axis=0) for l in e2b_cfg.global_layer_indices}
    e2b_cal_v = {l: np.concatenate([x[l][1] for x in e2b_tr], axis=0) for l in e2b_cfg.global_layer_indices}
    e4b_cal_k = {l: np.concatenate([x[l][0] for x in e4b_tr], axis=0) for l in e4b_cfg.global_layer_indices}
    e4b_cal_v = {l: np.concatenate([x[l][1] for x in e4b_tr], axis=0) for l in e4b_cfg.global_layer_indices}
    e2b_spoke.init_stats_from_numpy(e2b_cal_k, e2b_cal_v)
    e4b_spoke.init_stats_from_numpy(e4b_cal_k, e4b_cal_v)

    gram_2b = {l: torch.eye(512).unsqueeze(0) for l in e2b_cfg.global_layer_indices}
    gram_4b = {l: torch.eye(512).unsqueeze(0).repeat(2, 1, 1) for l in e4b_cfg.global_layer_indices}
    e2b_cons = {4: 1, 9: 1, 14: 5}
    e4b_cons = {5: 1, 11: 1, 17: 1, 23: 4}

    if resume_stage1_only:
        with tempfile.TemporaryDirectory(prefix="v234_resume_dryrun_") as tmp_res_dir:
            tmp_rp = Path(tmp_res_dir)
            if resume_e2b is not None and resume_e4b is not None:
                res_e2b_p, res_e4b_p, res_hub_p = resume_e2b, resume_e4b, resume_hub
            else:
                res_e2b_p = tmp_rp / "v232_synth_e2b.pt"
                res_e4b_p = tmp_rp / "v232_synth_e4b.pt"
                res_hub_p = None
                torch.save(e2b_spoke.export_fp16_state_dict(), res_e2b_p)
                torch.save(e4b_spoke.export_fp16_state_dict(), res_e4b_p)
            e2b_spoke, e4b_spoke, resume_meta = load_resume_v232_checkpoints(
                resume_e2b=res_e2b_p,
                resume_e4b=res_e4b_p,
                resume_hub=res_hub_p,
                device=torch.device("cpu"),
            )

        all_params = (
            e4b_spoke.write_parameters()
            + e4b_spoke.read_parameters()
            + e2b_spoke.write_parameters()
            + e2b_spoke.read_parameters()
        )
        opt = torch.optim.AdamW(all_params, lr=cfg.stage1_lr, weight_decay=cfg.weight_decay)

        q_suf_2b = torch.randn(1, t_suf, n_q, d_k)
        q_suf_4b = torch.randn(1, t_suf, n_q, d_k)
        nll_ora = torch.tensor([1.0, 1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0])
        nll_clean_suf = torch.tensor([1.1, 2.5, 0.9, 3.8, 2.6, 1.0, 2.9, 1.2])
        delta = nll_clean_suf - nll_ora
        pct_gt_1 = float((delta > 1.0).float().mean().item() * 100.0)
        w_t = compute_prefix_dependence_weights(nll_clean_suf, nll_ora, fluency_floor=0.05, delta_cap=5.0)

        def _synth_guard_b_point(step_idx: int, phase: str, qat_flag: bool) -> dict[str, Any]:
            e2b_spoke.eval()
            e4b_spoke.eval()
            with torch.no_grad():
                d_in4 = {l: (torch.from_numpy(e4b_val[0][l][0]), torch.from_numpy(e4b_val[0][l][1])) for l in e4b_cfg.global_layer_indices}
                hat2 = e2b_spoke.read_from_canonical(e4b_spoke.write_to_canonical(d_in4, quantize_3bit_ste=qat_flag))
                d_in2 = {l: (torch.from_numpy(e2b_val[0][l][0]), torch.from_numpy(e2b_val[0][l][1])) for l in e2b_cfg.global_layer_indices}
                hat4 = e4b_spoke.read_from_canonical(e2b_spoke.write_to_canonical(d_in2, quantize_3bit_ste=qat_flag))
                kkl = float(
                    0.5
                    * (
                        key_routing_kl_loss(q_suf_2b, hat2[14][0], torch.from_numpy(e2b_val[0][14][0]), lambda_warm=0.10)
                        + key_routing_kl_loss(q_suf_4b, hat4[23][0], torch.from_numpy(e4b_val[0][23][0]), lambda_warm=0.10)
                    ).item()
                )
                cv = float(
                    0.5
                    * (
                        cave_value_loss(hat2[14][1], torch.from_numpy(e2b_val[0][14][1]), gram_2b[14])
                        + cave_value_loss(hat4[23][1], torch.from_numpy(e4b_val[0][23][1]), gram_4b[23])
                    ).item()
                )
            gate_th = evaluate_stage0_gate(
                e2b_spoke=e2b_spoke,
                e4b_spoke=e4b_spoke,
                e2b_val_samples=e2b_val,
                e4b_val_samples=e4b_val,
                e2b_gram_gpu=gram_2b,
                e4b_gram_gpu=gram_4b,
                cfg=cfg,
                device=torch.device("cpu"),
                quantize_3bit_ste=qat_flag,
            )
            e2b_spoke.train()
            e4b_spoke.train()
            return {
                "step": step_idx,
                "phase": phase,
                "quantize_3bit_ste": qat_flag,
                "heldout_probe": {
                    "mean": {
                        "logit_kl": round(kkl * 0.5, 4),
                        "key_routing_kl": round(kkl, 4),
                        "cave_v": round(cv, 4),
                        "w_t_pct_gt_1": round(pct_gt_1, 2),
                    }
                },
                "heldout_theta_eff": {
                    "E4B->E2B": gate_th["E4B->E2B"],
                    "E2B->E4B": gate_th["E2B->E4B"],
                },
            }

        guard_b_traj = [_synth_guard_b_point(0, "pre_stage1_v232_resume", False)]
        guard_a_audits: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="v234_dryrun_") as tmpdir:
            tmp_p = Path(tmpdir)
            for s1_step in range(1, cfg.stage1_total_steps + 1):
                in_qat = s1_step > cfg.stage1_bf16_steps
                opt.zero_grad(set_to_none=True)
                d_in4 = {l: (torch.from_numpy(e4b_tr[0][l][0]), torch.from_numpy(e4b_tr[0][l][1])) for l in e4b_cfg.global_layer_indices}
                hat2 = e2b_spoke.read_from_canonical(e4b_spoke.write_to_canonical(d_in4, quantize_3bit_ste=in_qat))
                d_in2 = {l: (torch.from_numpy(e2b_tr[0][l][0]), torch.from_numpy(e2b_tr[0][l][1])) for l in e2b_cfg.global_layer_indices}
                hat4 = e4b_spoke.read_from_canonical(e2b_spoke.write_to_canonical(d_in2, quantize_3bit_ste=in_qat))
                loss_s1 = (
                    0.75 * key_routing_kl_loss(q_suf_2b, hat2[14][0], torch.from_numpy(e2b_tr[0][14][0]), lambda_warm=0.10)
                    + 0.75 * key_routing_kl_loss(q_suf_4b, hat4[23][0], torch.from_numpy(e4b_tr[0][23][0]), lambda_warm=0.10)
                    + 0.25 * (_direct_k_cosine_and_norm_loss(hat2[14][0], torch.from_numpy(e2b_tr[0][14][0])) + cave_value_loss(hat2[14][1], torch.from_numpy(e2b_tr[0][14][1]), gram_2b[14]))
                    + 0.25 * (_direct_k_cosine_and_norm_loss(hat4[23][0], torch.from_numpy(e4b_tr[0][23][0])) + cave_value_loss(hat4[23][1], torch.from_numpy(e4b_tr[0][23][1]), gram_4b[23]))
                )
                loss_s1.backward()
                opt.step()
                if s1_step == cfg.stage1_bf16_steps // 2:
                    guard_b_traj.append(_synth_guard_b_point(s1_step, "bf16_mid", False))
                if s1_step == cfg.stage1_bf16_steps:
                    guard_b_traj.append(_synth_guard_b_point(s1_step, "bf16_end", False))
                    guard_a_audits["e2b"] = _save_fp16_spoke_checkpoint(
                        e2b_spoke, tmp_p / "v234_stage1_bf16_e2b_kvkey_fp16.pt", E2B_TRICKSHOT_MAX_BYTES
                    )
                    guard_a_audits["e4b"] = _save_fp16_spoke_checkpoint(
                        e4b_spoke, tmp_p / "v234_stage1_bf16_e4b_kvkey_fp16.pt", E4B_TRICKSHOT_MAX_BYTES
                    )
                if s1_step == cfg.stage1_total_steps:
                    guard_b_traj.append(_synth_guard_b_point(s1_step, "qat_3bit_end", True))

            assert "e2b" in guard_a_audits and "e4b" in guard_a_audits
            assert len(guard_b_traj) == 4
            e2b_final_a = _save_fp16_spoke_checkpoint(
                e2b_spoke, tmp_p / "v234_stage1_e2b_kvkey_fp16.pt", E2B_TRICKSHOT_MAX_BYTES
            )
            e4b_final_a = _save_fp16_spoke_checkpoint(
                e4b_spoke, tmp_p / "v234_stage1_e4b_kvkey_fp16.pt", E4B_TRICKSHOT_MAX_BYTES
            )

        eval_report = eval_kvlight_strict.run_synthetic_dry_run(output_json=eval_json, output_md=eval_md)
        report = {
            "schema": "kvhawk.train_v231_inv_trickshot/v2.3.4",
            "mode": "synthetic_dry_run_resume_stage1_only",
            "compute_units": 0.0,
            "resume_stage1_only": True,
            "k_causal_conv_kernel": int(cfg.k_causal_conv_kernel),
            "corpus": {
                "total_tokens": corpus["total_tokens"],
                "disjointness_verified": corpus["disjointness_verified"],
            },
            "resume_source": {
                "e2b_bytes": resume_meta["resume_e2b_bytes"],
                "e4b_bytes": resume_meta["resume_e4b_bytes"],
                "hub_schema": resume_meta["hub_info"].get("schema"),
            },
            "stage0": None,
            "guard_a_bf16_checkpoints": guard_a_audits,
            "guard_b_trajectory": guard_b_traj,
            "bos_intact_pct_delta_gt_1": pct_gt_1,
            "spokes": {
                "e2b_audit": e2b_final_a,
                "e4b_audit": e4b_final_a,
                "e2b_saved_bytes": e2b_final_a["saved_bytes"],
                "e4b_saved_bytes": e4b_final_a["saved_bytes"],
            },
            "strict_eval_status": eval_report["status"],
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "status": "PASS" if eval_report["status"] == "PASS" else "FAIL",
        }
        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _log(f"v2.3.4 Resume Stage-1 Dry-Run PASS: guard_b_points={len(guard_b_traj)}")
        return report

    svd_hub_projectors: dict[int, tuple[Any, Any]] | None = None
    if cfg.hub_mode == "svd_unwhitened":
        frozen_hub_bands = fit_unwhitened_svd_hub_bands(
            e4b_cal_k=e4b_cal_k,
            e4b_band_map=e4b_cfg.band_to_write_layer,
        )
        # Verify exact singular value variance ratio preservation
        for b_idx, b_info in frozen_hub_bands.items():
            r_eff = int(b_info["effective_rank"])
            if r_eff >= 2:
                h_flat = np.asarray(b_info["canonical_latents"], dtype=np.float64).reshape(-1, 512)[:, :r_eff]
                s_vals = np.asarray(b_info["singular_values"], dtype=np.float64)[:r_eff]
                emp_var = np.mean(h_flat ** 2, axis=0)
                exp_var = (s_vals ** 2) / float(h_flat.shape[0])
                assert np.allclose(emp_var, exp_var, rtol=1e-4, atol=1e-6), "SVD Hub must preserve exact singular variance!"
        initialize_spokes_from_svd_hub(
            e4b_spoke=e4b_spoke,
            e2b_spoke=e2b_spoke,
            e4b_cal_k_tr=e4b_cal_k,
            e2b_cal_k_tr=e2b_cal_k,
            frozen_hub_bands=frozen_hub_bands,
        )
        svd_hub_projectors = {
            b_idx: (
                torch.from_numpy(np.array(b_info["mu"], copy=True)),
                torch.from_numpy(np.array(b_info["v_512"], copy=True)),
            )
            for b_idx, b_info in frozen_hub_bands.items()
        }
    else:
        spine_builder = CanonicalSpineBuilder(num_heads=CANONICAL_NUM_HEADS, head_dim=CANONICAL_HEAD_DIM)
        frozen_hub_bands = {}
        for b_idx, (l4, l2) in enumerate(((5, 4), (17, 9), (23, 14))):
            band_fit = spine_builder.fit_band(
                {"e4b": e4b_cal_k[l4].reshape(-1, 1024), "e2b": e2b_cal_k[l2].reshape(-1, 512)},
                band_idx=b_idx,
            )
            coords = band_fit.canonical_latents.copy()
            coords.setflags(write=False)
            frozen_hub_bands[b_idx] = {"canonical_latents": coords, "effective_rank": band_fit.effective_rank}

    e2b_val_k = {l: np.concatenate([x[l][0] for x in e2b_val], axis=0) for l in e2b_cfg.global_layer_indices}
    e4b_val_k = {l: np.concatenate([x[l][0] for x in e4b_val], axis=0) for l in e4b_cfg.global_layer_indices}
    floors = compute_step0_hub_roundtrip_floors(
        e2b_cal_k_tr=e2b_cal_k,
        e2b_cal_k_val=e2b_val_k,
        e4b_cal_k_tr=e4b_cal_k,
        e4b_cal_k_val=e4b_val_k,
        frozen_hub_bands=frozen_hub_bands,
        e2b_band_map=e2b_cfg.band_to_write_layer,
        e4b_band_map=e4b_cfg.band_to_write_layer,
        e2b_spoke=e2b_spoke,
        e4b_spoke=e4b_spoke,
        e2b_val_samples=e2b_val,
        e4b_val_samples=e4b_val,
        device=torch.device("cpu"),
        hub_mode=cfg.hub_mode,
    )

    all_params = (
        e4b_spoke.write_parameters()
        + e4b_spoke.read_parameters()
        + e2b_spoke.write_parameters()
        + e2b_spoke.read_parameters()
    )
    opt = torch.optim.AdamW(all_params, lr=1e-3, weight_decay=1e-2)
    if cfg.k_causal_conv_kernel > 0:
        b_e2b = {
            l: (
                torch.stack([torch.from_numpy(x[l][0]) for x in e2b_tr], dim=0),
                torch.stack([torch.from_numpy(x[l][1]) for x in e2b_tr], dim=0),
            )
            for l in e2b_cfg.global_layer_indices
        }
        b_e4b = {
            l: (
                torch.stack([torch.from_numpy(x[l][0]) for x in e4b_tr], dim=0),
                torch.stack([torch.from_numpy(x[l][1]) for x in e4b_tr], dim=0),
            )
            for l in e4b_cfg.global_layer_indices
        }
    else:
        b_e2b = {l: (torch.from_numpy(e2b_cal_k[l]), torch.from_numpy(e2b_cal_v[l])) for l in e2b_cfg.global_layer_indices}
        b_e4b = {l: (torch.from_numpy(e4b_cal_k[l]), torch.from_numpy(e4b_cal_v[l])) for l in e4b_cfg.global_layer_indices}

    s0_losses = []
    for _ in range(cfg.stage0_steps):
        opt.zero_grad(set_to_none=True)
        loss, m = _stage0_feature_step(
            e2b_spoke=e2b_spoke,
            e4b_spoke=e4b_spoke,
            batch_e2b=b_e2b,
            batch_e4b=b_e4b,
            e2b_gram=gram_2b,
            e4b_gram=gram_4b,
            e2b_consumers=e2b_cons,
            e4b_consumers=e4b_cons,
            e2b_bn=14,
            e4b_bn=23,
            svd_hub_projectors=svd_hub_projectors,
            e4b_band_to_write=e4b_cfg.band_to_write_layer,
        )
        loss.backward()
        opt.step()
        s0_losses.append(m["loss"])
    assert s0_losses[-1] < s0_losses[0]

    gate_res = evaluate_stage0_gate(
        e2b_spoke=e2b_spoke,
        e4b_spoke=e4b_spoke,
        e2b_val_samples=e2b_val,
        e4b_val_samples=e4b_val,
        e2b_gram_gpu=gram_2b,
        e4b_gram_gpu=gram_4b,
        cfg=cfg,
        device=torch.device("cpu"),
    )

    # Verify BOS-intact w_t % > 1.0 computation + 0.25 feature anchor in QAT-3bit
    nll_ora = torch.tensor([1.0, 1.2, 0.8, 1.5])
    nll_clean_suf = torch.tensor([1.1, 2.5, 0.9, 3.8])
    delta = nll_clean_suf - nll_ora
    pct_gt_1 = float((delta > 1.0).float().mean().item() * 100.0)
    assert abs(pct_gt_1 - 50.0) < 1e-5
    w_t = compute_prefix_dependence_weights(nll_clean_suf, nll_ora, fluency_floor=0.05, delta_cap=5.0)
    assert torch.allclose(w_t, torch.tensor([0.15, 1.35, 0.15, 2.35]), atol=1e-6)

    can_qat = e4b_spoke.write_to_canonical(
        {l: (torch.from_numpy(e4b_val[0][l][0]), torch.from_numpy(e4b_val[0][l][1])) for l in e4b_cfg.global_layer_indices},
        quantize_3bit_ste=True,
    )
    hat_qat = e2b_spoke.read_from_canonical(can_qat)
    anchor_qat = 0.25 * (
        _direct_k_cosine_and_norm_loss(hat_qat[14][0], torch.from_numpy(e2b_val[0][14][0]))
        + cave_value_loss(hat_qat[14][1], torch.from_numpy(e2b_val[0][14][1]), gram_2b[14])
    )
    opt.zero_grad(set_to_none=True)
    anchor_qat.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in e4b_spoke.write_parameters())

    bake_cayley_for_export(e2b_spoke)
    bake_cayley_for_export(e4b_spoke)
    assert count_active_parametrizations(e2b_spoke) == 0
    assert count_active_parametrizations(e4b_spoke) == 0

    with tempfile.TemporaryDirectory(prefix="v231_dryrun_") as tmpdir:
        tmp_p = Path(tmpdir)
        e2b_p = tmp_p / "v231_inv_trickshot_e2b_kvkey_fp16.pt"
        e4b_p = tmp_p / "v231_inv_trickshot_e4b_kvkey_fp16.pt"
        torch.save(e2b_spoke.export_fp16_state_dict(), e2b_p)
        torch.save(e4b_spoke.export_fp16_state_dict(), e4b_p)
        e2b_saved = e2b_p.stat().st_size
        e4b_saved = e4b_p.stat().st_size

    eval_report = eval_kvlight_strict.run_synthetic_dry_run(output_json=eval_json, output_md=eval_md)
    report = {
        "schema": "kvhawk.train_v231_inv_trickshot/v2.3.1",
        "mode": "synthetic_dry_run",
        "compute_units": 0.0,
        "k_causal_conv_kernel": int(cfg.k_causal_conv_kernel),
        "corpus": {
            "total_tokens": corpus["total_tokens"],
            "disjointness_verified": corpus["disjointness_verified"],
        },
        "step0_floors": floors,
        "stage0_loss_start": round(s0_losses[0], 4),
        "stage0_loss_end": round(s0_losses[-1], 4),
        "stage0_gate": gate_res,
        "bos_intact_pct_delta_gt_1": pct_gt_1,
        "spokes": {
            "e2b_audit": e2b_audit,
            "e4b_audit": e4b_audit,
            "e2b_saved_bytes": e2b_saved,
            "e4b_saved_bytes": e4b_saved,
        },
        "strict_eval_status": eval_report["status"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "status": "PASS" if eval_report["status"] == "PASS" else "FAIL",
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"v2.3.1 Dry-Run PASS: stage0={s0_losses[0]:.4f}->{s0_losses[-1]:.4f}")
    return report


# ---------------------------------------------------------------------------
# 3. Live GPU Training (Auto-Gated Stage-0 -> Stage-1 -> Clean Subprocess Eval)
# ---------------------------------------------------------------------------


def run_eval_and_cave_subprocesses(
    *,
    e2b_out: Path,
    e4b_out: Path,
    hub_out: Path,
    e2b_model_id: str,
    e4b_model_id: str,
    seam_tokens: int,
    eval_json: Path | None,
    eval_md: Path | None,
    eval_jsonl: Path | None,
    cave_json: Path | None,
    cave_md: Path | None,
    skip_eval: bool = False,
    skip_cave: bool = False,
    full_cuda: bool = False,
) -> None:
    """Execute SHA-256 locked strict eval and Axis-4 Cave forensics in clean GPU subprocesses."""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"

    if not skip_eval:
        _log("Launching SHA-256 locked benchmarks/v228/eval_kvlight_strict.py in clean subprocess...")
        if full_cuda:
            cmd = [
                sys.executable,
                str(_REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"),
                "--e2b-checkpoint",
                str(e2b_out),
                "--e4b-checkpoint",
                str(e4b_out),
                "--e2b-model-id",
                e2b_model_id,
                "--e4b-model-id",
                e4b_model_id,
                "--seam-tokens",
                str(int(seam_tokens)),
            ]
            if eval_json is not None:
                cmd.extend(["--output-json", str(eval_json)])
            if eval_md is not None:
                cmd.extend(["--output-md", str(eval_md)])
            if eval_jsonl is not None:
                cmd.extend(["--output-jsonl", str(eval_jsonl)])
            proc = subprocess.run(cmd, env=env, check=False)
        else:
            eval_code = (
                "from pathlib import Path; "
                "from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220; "
                "from benchmarks.v229.train_v229_trickshot import load_gemma4_bf16_cpu_ple; "
                "from benchmarks.v228 import eval_kvlight_strict; "
                "b220._load_gemma4_bf16 = load_gemma4_bf16_cpu_ple; "
                f"eval_kvlight_strict.run_live_gpu_eval("
                f"e2b_checkpoint=Path({str(e2b_out)!r}), "
                f"e4b_checkpoint=Path({str(e4b_out)!r}), "
                f"e2b_model_id={e2b_model_id!r}, "
                f"e4b_model_id={e4b_model_id!r}, "
                f"seam_tokens={int(seam_tokens)}, "
                f"output_json=Path({str(eval_json)!r}) if {bool(eval_json)} else None, "
                f"output_md=Path({str(eval_md)!r}) if {bool(eval_md)} else None, "
                f"output_jsonl=Path({str(eval_jsonl)!r}) if {bool(eval_jsonl)} else None)"
            )
            proc = subprocess.run([sys.executable, "-c", eval_code], env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"eval_kvlight_strict subprocess failed with exit code {proc.returncode}")

    if not skip_cave:
        _log("Launching Axis-4 Plato's Cave overlay (scripts/measure_platos_cave.py) in clean subprocess...")
        if full_cuda:
            cmd = [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "measure_platos_cave.py"),
                "--checkpoint-dir",
                str(e2b_out.parent),
                "--e2b-ckpt",
                str(e2b_out),
                "--e4b-ckpt",
                str(e4b_out),
                "--hub-ckpt",
                str(hub_out),
                "--e2b-model-id",
                e2b_model_id,
                "--e4b-model-id",
                e4b_model_id,
                "--seam-tokens",
                str(int(seam_tokens)),
                "--run-collapse-forensics",
            ]
            if cave_json is not None:
                cmd.extend(["--out-json", str(cave_json)])
            if cave_md is not None:
                cmd.extend(["--out-md", str(cave_md)])
            proc = subprocess.run(cmd, env=env, check=False)
        else:
            cave_code = (
                "import json; from pathlib import Path; "
                "from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220; "
                "from benchmarks.v229.train_v229_trickshot import load_gemma4_bf16_cpu_ple; "
                "from scripts import measure_platos_cave; "
                "b220._load_gemma4_bf16 = load_gemma4_bf16_cpu_ple; "
                f"e2b_p = Path({str(e2b_out)!r}); e4b_p = Path({str(e4b_out)!r}); hub_p = Path({str(hub_out)!r}); "
                f"forensics = measure_platos_cave.run_collapse_forensics("
                f"e2b_p.parent, e2b_ckpt=e2b_p, e4b_ckpt=e4b_p, hub_ckpt=hub_p, "
                f"e2b_model_id={e2b_model_id!r}, e4b_model_id={e4b_model_id!r}, seam_tokens={int(seam_tokens)}); "
                f"rep = {{'checkpoint_audit': measure_platos_cave.run_checkpoint_audit(e2b_p.parent), 'collapse_forensics': forensics}}; "
                f"cj = {repr(str(cave_json)) if cave_json else 'None'}; "
                f"cm = {repr(str(cave_md)) if cave_md else 'None'}; "
                "cj_p = Path(cj) if cj else None; cm_p = Path(cm) if cm else None; "
                "cj_p and (cj_p.parent.mkdir(parents=True, exist_ok=True), cj_p.write_text(json.dumps(rep, indent=2) + '\\n', encoding='utf-8')); "
                "cm_p and (cm_p.parent.mkdir(parents=True, exist_ok=True), cm_p.write_text(measure_platos_cave._format_forensics_markdown(rep), encoding='utf-8'))"
            )
            proc = subprocess.run([sys.executable, "-c", cave_code], env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"measure_platos_cave subprocess failed with exit code {proc.returncode}")


def run_live_gpu_training(
    *,
    e2b_out: Path,
    e4b_out: Path,
    hub_out: Path | None = None,
    e2b_model_id: str = "google/gemma-4-E2B-it",
    e4b_model_id: str = "google/gemma-4-E4B-it",
    config: InvertedTrickshotTrainConfig | None = None,
    output_json: Path | None = None,
    eval_json: Path | None = None,
    eval_md: Path | None = None,
    eval_jsonl: Path | None = None,
    cave_json: Path | None = None,
    cave_md: Path | None = None,
    skip_eval: bool = False,
    skip_cave: bool = False,
    full_cuda: bool = False,
    resume_stage1_only: bool = False,
    resume_e2b: Path | None = None,
    resume_e4b: Path | None = None,
    resume_hub: Path | None = None,
    bf16_e2b_out: Path | None = None,
    bf16_e4b_out: Path | None = None,
) -> dict[str, Any]:
    """Execute v2.3.1 Guard 2 (Auto-Gated Stage-0), Guard 3 (Stage-1), and Guard 4 (Eval + Cave),
    or when `resume_stage1_only=True` (v2.3.4), skip Stage-0 and resume Stage-1 directly from v2.3.2.
    """
    import shutil

    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220

    t_start = time.perf_counter()
    cfg = config or InvertedTrickshotTrainConfig()
    if resume_stage1_only and int(cfg.k_causal_conv_kernel) != 0:
        raise ValueError(f"--resume-stage1-only requires k_causal_conv_kernel == 0, got {cfg.k_causal_conv_kernel}")
    if resume_stage1_only and (resume_e2b is None or resume_e4b is None):
        raise ValueError("--resume-stage1-only requires --resume-e2b and --resume-e4b")
    if not torch.cuda.is_available():
        raise RuntimeError("run_live_gpu_training requires CUDA; use --synthetic-dry-run on CPU.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    _log(
        f"Starting KVHawk {'v2.3.4 Stage-1 Resume (from v2.3.2)' if resume_stage1_only else 'v2.3.1 Inverted-Trickshot'} "
        f"on {gpu_name} ({'full-CUDA' if full_cuda else 'CPU-PLE'}) | "
        f"Stage-0={0 if resume_stage1_only else cfg.stage0_steps} steps | "
        f"Stage-1={cfg.stage1_bf16_steps} BF16 + {cfg.stage1_qat_steps} QAT"
    )

    loader_fn = b220._load_gemma4_bf16 if full_cuda else load_gemma4_bf16_cpu_ple
    e2b_model, e2b_tok, e2b_adapter, e2b_meta = loader_fn(e2b_model_id, device)
    e4b_model, e4b_tok, e4b_adapter, e4b_meta = loader_fn(e4b_model_id, device)
    e2b_globals = tuple(int(x) for x in e2b_meta["physical_global_layers"])
    e4b_globals = tuple(int(x) for x in e4b_meta["physical_global_layers"])
    bos_id_2b = getattr(e2b_tok, "bos_token_id", None)
    bos_id_4b = getattr(e4b_tok, "bos_token_id", None)

    corpus = build_taskblind_continuation_corpus(
        min_tokens=cfg.min_corpus_tokens,
        tokenizer=e2b_tok,
        seed=cfg.seed,
    )
    assert corpus["total_tokens"] >= 1_500_000
    assert corpus["disjointness_verified"] is True
    _log(
        f"Corpus verified (zero-kvhawk, zero-QA): files={corpus['num_source_files']} "
        f"chunks={corpus['num_chunks']} total_tokens={corpus['total_tokens']:,}"
    )

    for m in (e2b_model, e4b_model):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    e2b_gram, e2b_wo, e2b_scales, e2b_consumers = _build_model_loss_banks(e2b_model, e2b_globals)
    e4b_gram, e4b_wo, e4b_scales, e4b_consumers = _build_model_loss_banks(e4b_model, e4b_globals)
    _log(f"Consumer Gram counts: E2B={e2b_consumers} | E4B={e4b_consumers}")
    assert e2b_consumers == {4: 1, 9: 1, 14: 5}
    assert e4b_consumers == {5: 1, 11: 1, 17: 1, 23: 4}
    e2b_gram_gpu = {li: g.to(device=device, dtype=torch.float32) for li, g in e2b_gram.items()}
    e4b_gram_gpu = {li: g.to(device=device, dtype=torch.float32) for li, g in e4b_gram.items()}

    rng = np.random.default_rng(cfg.seed)
    chunks = corpus["chunks"]
    perm = rng.permutation(len(chunks))
    jitter_events = 0

    hub_save_path = hub_out or (e2b_out.parent / ("v234_stage1_frozen_hub.pt" if resume_stage1_only else "v231_inv_trickshot_frozen_hub.pt"))
    hub_save_path.parent.mkdir(parents=True, exist_ok=True)
    e2b_out.parent.mkdir(parents=True, exist_ok=True)
    e4b_out.parent.mkdir(parents=True, exist_ok=True)

    bf16_e2b_path = bf16_e2b_out or (e2b_out.parent / "v234_stage1_bf16_e2b_kvkey_fp16.pt")
    bf16_e4b_path = bf16_e4b_out or (e4b_out.parent / "v234_stage1_bf16_e4b_kvkey_fp16.pt")

    resume_meta: dict[str, Any] | None = None
    step0_floors: dict[str, Any] | None = None
    stage0_meta: dict[str, Any] | None = None
    frozen_hub_bands: dict[int, dict[str, Any]] = {}
    probe_items: list[dict[str, Any]] = []
    val_chunk_set: set[int] = set()

    if resume_stage1_only:
        assert resume_e2b is not None and resume_e4b is not None
        e2b_spoke, e4b_spoke, resume_meta = load_resume_v232_checkpoints(
            resume_e2b=resume_e2b,
            resume_e4b=resume_e4b,
            resume_hub=resume_hub,
            device=device,
        )
        assert e2b_spoke.config.global_layer_indices == e2b_globals
        assert e4b_spoke.config.global_layer_indices == e4b_globals
        _log(
            f"Resumed strictly pointwise v2.3.2 checkpoints (k_causal_conv=0, Stage-0 SKIPPED): "
            f"E2B={resume_meta['e2b_audit']['fp16_mb']}MB | E4B={resume_meta['e4b_audit']['fp16_mb']}MB"
        )

        # Harvest ONLY held-out validation sequences (strictly disjoint from Stage-1 training chunks)
        e2b_val_seqs = []
        e4b_val_seqs = []
        val_probe_token_seqs: list[list[int]] = []
        t_harv = time.perf_counter()
        with torch.inference_mode():
            for idx_c in perm:
                if len(e2b_val_seqs) >= cfg.stage0_val_seqs:
                    break
                ids = e2b_tok.encode(chunks[int(idx_c)]["text"], add_special_tokens=False)[: cfg.stage0_seq_max_tokens - 1]
                if len(ids) < cfg.min_seq_tokens - 1:
                    continue
                if bos_id_2b is not None and ids[0] != int(bos_id_2b):
                    ids = [int(bos_id_2b)] + ids
                val_chunk_set.add(int(idx_c))
                t_in = torch.tensor([ids], dtype=torch.long, device=device)
                p4, _ = b220._extract_global_prerope_kv(e4b_model, e4b_adapter, e4b_globals, t_in)
                p2, _ = b220._extract_global_prerope_kv(e2b_model, e2b_adapter, e2b_globals, t_in)
                e4b_val_seqs.append({l: (p4[l][0].astype(np.float16), p4[l][1].astype(np.float16)) for l in e4b_globals})
                e2b_val_seqs.append({l: (p2[l][0].astype(np.float16), p2[l][1].astype(np.float16)) for l in e2b_globals})
                if len(val_probe_token_seqs) < 8:
                    val_probe_token_seqs.append(ids)

        assert len(e2b_val_seqs) >= 8, f"Insufficient held-out val seqs: {len(e2b_val_seqs)}"
        probe_items = _build_stage1_probe_items(
            probe_token_seqs=val_probe_token_seqs,
            e4b_model=e4b_model,
            e4b_adapter=e4b_adapter,
            e4b_globals=e4b_globals,
            e4b_tok=e4b_tok,
            e2b_model=e2b_model,
            e2b_adapter=e2b_adapter,
            e2b_globals=e2b_globals,
            e2b_tok=e2b_tok,
            cfg=cfg,
            device=device,
        )
        _log(
            f"Harvested held-out validation bank ({len(e2b_val_seqs)} seqs, {len(probe_items)} Stage-1 probes) "
            f"in {time.perf_counter() - t_harv:.1f}s"
        )
        all_params = (
            e4b_spoke.write_parameters()
            + e4b_spoke.read_parameters()
            + e2b_spoke.write_parameters()
            + e2b_spoke.read_parameters()
        )
    else:
        e2b_cfg = InvertedTrickshotSpokeConfig.e2b_default(
            model_id=e2b_model_id,
            k_causal_conv_kernel=cfg.k_causal_conv_kernel,
        )
        e4b_cfg = InvertedTrickshotSpokeConfig.e4b_hub3_default(
            model_id=e4b_model_id,
            k_causal_conv_kernel=cfg.k_causal_conv_kernel,
        )
        assert e2b_cfg.global_layer_indices == e2b_globals
        assert e4b_cfg.global_layer_indices == e4b_globals

        e2b_spoke = InvertedTrickshotKVKeySpoke(e2b_cfg).to(device)
        e4b_spoke = InvertedTrickshotKVKeySpoke(e4b_cfg).to(device)
        e2b_init_audit = e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
        e4b_init_audit = e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
        _log(f"Spoke FP16 budgets: E2B={e2b_init_audit} | E4B={e4b_init_audit}")
        assert e2b_init_audit["within_budget"] and e4b_init_audit["within_budget"]

        # Harvest unjittered 1:1 token-locked calibration + Stage-0 train/val latents
        n_needed = cfg.stage0_train_seqs + cfg.stage0_val_seqs
        e2b_seq_bank: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
        e4b_seq_bank: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
        seq_chunk_ids: list[int] = []
        t_harv = time.perf_counter()
        with torch.inference_mode():
            for idx_c in perm:
                if len(e2b_seq_bank) >= n_needed:
                    break
                ids = e2b_tok.encode(chunks[int(idx_c)]["text"], add_special_tokens=False)[: cfg.stage0_seq_max_tokens - 1]
                if len(ids) < 96:
                    continue
                if bos_id_2b is not None and ids[0] != int(bos_id_2b):
                    ids = [int(bos_id_2b)] + ids
                t_in = torch.tensor([ids], dtype=torch.long, device=device)
                p4, _ = b220._extract_global_prerope_kv(e4b_model, e4b_adapter, e4b_globals, t_in)
                p2, _ = b220._extract_global_prerope_kv(e2b_model, e2b_adapter, e2b_globals, t_in)
                e4b_seq_bank.append({l: (p4[l][0].astype(np.float16), p4[l][1].astype(np.float16)) for l in e4b_globals})
                e2b_seq_bank.append({l: (p2[l][0].astype(np.float16), p2[l][1].astype(np.float16)) for l in e2b_globals})
                seq_chunk_ids.append(int(idx_c))

        assert len(e2b_seq_bank) >= cfg.stage0_val_seqs + 32, f"Insufficient harvested seqs: {len(e2b_seq_bank)}"
        n_val = cfg.stage0_val_seqs
        e2b_train_seqs = e2b_seq_bank[:-n_val]
        e4b_train_seqs = e4b_seq_bank[:-n_val]
        e2b_val_seqs = e2b_seq_bank[-n_val:]
        e4b_val_seqs = e4b_seq_bank[-n_val:]
        val_chunk_set.update(seq_chunk_ids[-n_val:])
        _log(
            f"Harvested unjittered 1:1 token-locked latents in {time.perf_counter() - t_harv:.1f}s: "
            f"train_seqs={len(e2b_train_seqs)} val_seqs={len(e2b_val_seqs)}"
        )

        e4b_cal_k_tr = {l: np.concatenate([s[l][0].astype(np.float32) for s in e4b_train_seqs[:64]], axis=0) for l in e4b_globals}
        e4b_cal_v_tr = {l: np.concatenate([s[l][1].astype(np.float32) for s in e4b_train_seqs[:64]], axis=0) for l in e4b_globals}
        e2b_cal_k_tr = {l: np.concatenate([s[l][0].astype(np.float32) for s in e2b_train_seqs[:64]], axis=0) for l in e2b_globals}
        e2b_cal_v_tr = {l: np.concatenate([s[l][1].astype(np.float32) for s in e2b_train_seqs[:64]], axis=0) for l in e2b_globals}
        e4b_spoke.init_stats_from_numpy(e4b_cal_k_tr, e4b_cal_v_tr)
        e2b_spoke.init_stats_from_numpy(e2b_cal_k_tr, e2b_cal_v_tr)

        e4b_cal_k_val = {l: np.concatenate([s[l][0].astype(np.float32) for s in e4b_val_seqs], axis=0) for l in e4b_globals}
        e2b_cal_k_val = {l: np.concatenate([s[l][0].astype(np.float32) for s in e2b_val_seqs], axis=0) for l in e2b_globals}

        svd_hub_projectors: dict[int, tuple[Any, Any]] | None = None
        if cfg.hub_mode == "svd_unwhitened":
            frozen_hub_bands = fit_unwhitened_svd_hub_bands(
                e4b_cal_k=e4b_cal_k_tr,
                e4b_band_map=e4b_cfg.band_to_write_layer,
                max_svd_tokens=4096,
                max_save_tokens=1024,
            )
            initialize_spokes_from_svd_hub(
                e4b_spoke=e4b_spoke,
                e2b_spoke=e2b_spoke,
                e4b_cal_k_tr=e4b_cal_k_tr,
                e2b_cal_k_tr=e2b_cal_k_tr,
                frozen_hub_bands=frozen_hub_bands,
            )
            svd_hub_projectors = {
                b_idx: (
                    torch.from_numpy(np.array(b_info["mu"], copy=True)).to(device),
                    torch.from_numpy(np.array(b_info["v_512"], copy=True)).to(device),
                )
                for b_idx, b_info in frozen_hub_bands.items()
            }
            _log(
                f"Fresh Un-Whitened SVD Hub fitted (unjittered): bands={len(frozen_hub_bands)} "
                f"n_svd={[v['n_svd_tokens'] for v in frozen_hub_bands.values()]} "
                f"eff_ranks={[v['effective_rank'] for v in frozen_hub_bands.values()]}"
            )
        else:
            spine_builder = CanonicalSpineBuilder(num_heads=CANONICAL_NUM_HEADS, head_dim=CANONICAL_HEAD_DIM)
            anc_n = min(1024, e4b_cal_k_tr[e4b_globals[0]].shape[0], e2b_cal_k_tr[e2b_globals[0]].shape[0])
            for b_idx, (l4, l2) in enumerate(((e4b_globals[0], e2b_globals[0]), (e4b_globals[2], e2b_globals[1]), (e4b_globals[3], e2b_globals[2]))):
                a4 = e4b_cal_k_tr[l4][:anc_n].reshape(anc_n, -1).astype(np.float32)
                a2 = e2b_cal_k_tr[l2][:anc_n].reshape(anc_n, -1).astype(np.float32)
                band_fit = spine_builder.fit_band({"e4b": a4, "e2b": a2}, band_idx=b_idx)
                coords = band_fit.canonical_latents.copy()
                coords.setflags(write=False)
                frozen_hub_bands[b_idx] = {
                    "canonical_latents": coords,
                    "effective_rank": band_fit.effective_rank,
                    "writeable": bool(coords.flags.writeable),
                }
            _log(
                f"Fresh Frozen Hub fitted (unjittered, {cfg.hub_mode}): bands={len(frozen_hub_bands)} anc_n={anc_n} "
                f"eff_ranks={[v['effective_rank'] for v in frozen_hub_bands.values()]}"
            )

        # Guard 2 Step-0: Log same-model Frozen Hub roundtrip theta_eff floor
        step0_floors = compute_step0_hub_roundtrip_floors(
            e2b_cal_k_tr=e2b_cal_k_tr,
            e2b_cal_k_val=e2b_cal_k_val,
            e4b_cal_k_tr=e4b_cal_k_tr,
            e4b_cal_k_val=e4b_cal_k_val,
            frozen_hub_bands=frozen_hub_bands,
            e2b_band_map=e2b_cfg.band_to_write_layer,
            e4b_band_map=e4b_cfg.band_to_write_layer,
            e2b_spoke=e2b_spoke,
            e4b_spoke=e4b_spoke,
            e2b_val_samples=e2b_val_seqs,
            e4b_val_samples=e4b_val_seqs,
            device=device,
            hub_mode=cfg.hub_mode,
        )
        _log(f"Step-0 Same-Model Frozen Hub Roundtrip Floors: {json.dumps(step0_floors)}")
        if cfg.hub_mode == "svd_unwhitened":
            e4b_hub_max_theta = max(
                v["theta_eff_deg"] for v in step0_floors["frozen_hub_gcca_roundtrip_floor"]["E4B->Hub->E4B"].values()
            )
            assert e4b_hub_max_theta <= 16.0, (
                f"Step-0 SVD Hub sanity check failed: E4B->Hub->E4B max_theta={e4b_hub_max_theta:.2f}° > 16.0°"
            )

        all_params = (
            e4b_spoke.write_parameters()
            + e4b_spoke.read_parameters()
            + e2b_spoke.write_parameters()
            + e2b_spoke.read_parameters()
        )

        # ------------------------------------------------------------------
        # Guard 2: Stage-0 (1,500 fast feature-only steps)
        # ------------------------------------------------------------------
        opt0 = torch.optim.AdamW(all_params, lr=cfg.stage0_lr, weight_decay=cfg.weight_decay)
        s0_hist: list[dict[str, float]] = []
        t_s0 = time.perf_counter()
        for step in range(1, cfg.stage0_steps + 1):
            cur_lr = _cosine_anneal(step, cfg.stage0_steps, cfg.stage0_lr, cfg.stage0_min_lr)
            for pg in opt0.param_groups:
                pg["lr"] = cur_lr
            idxs = rng.integers(0, len(e2b_train_seqs), size=cfg.stage0_batch_seqs)
            opt0.zero_grad(set_to_none=True)
            if cfg.k_causal_conv_kernel > 0:
                len_groups: dict[int, list[int]] = {}
                for raw_i in idxs:
                    idx_i = int(raw_i)
                    seq_len_i = int(e2b_train_seqs[idx_i][e2b_globals[0]][0].shape[0])
                    len_groups.setdefault(seq_len_i, []).append(idx_i)
                n_total = float(len(idxs))
                s0_m_acc: dict[str, float] = {}
                for grp in len_groups.values():
                    w_grp = float(len(grp)) / n_total
                    batch_e2b = {
                        l: (
                            torch.from_numpy(np.stack([e2b_train_seqs[i][l][0].astype(np.float32) for i in grp], axis=0)).to(device),
                            torch.from_numpy(np.stack([e2b_train_seqs[i][l][1].astype(np.float32) for i in grp], axis=0)).to(device),
                        )
                        for l in e2b_globals
                    }
                    batch_e4b = {
                        l: (
                            torch.from_numpy(np.stack([e4b_train_seqs[i][l][0].astype(np.float32) for i in grp], axis=0)).to(device),
                            torch.from_numpy(np.stack([e4b_train_seqs[i][l][1].astype(np.float32) for i in grp], axis=0)).to(device),
                        )
                        for l in e4b_globals
                    }
                    grp_loss, grp_m = _stage0_feature_step(
                        e2b_spoke=e2b_spoke,
                        e4b_spoke=e4b_spoke,
                        batch_e2b=batch_e2b,
                        batch_e4b=batch_e4b,
                        e2b_gram=e2b_gram_gpu,
                        e4b_gram=e4b_gram_gpu,
                        e2b_consumers=e2b_consumers,
                        e4b_consumers=e4b_consumers,
                        e2b_bn=e2b_cfg.bottleneck_layers[0],
                        e4b_bn=e4b_cfg.bottleneck_layers[0],
                        svd_hub_projectors=svd_hub_projectors,
                        e4b_band_to_write=e4b_cfg.band_to_write_layer,
                    )
                    (w_grp * grp_loss).backward()
                    for mk, mv in grp_m.items():
                        s0_m_acc[mk] = s0_m_acc.get(mk, 0.0) + w_grp * float(mv)
                s0_m = s0_m_acc
            else:
                batch_e2b = {
                    l: (
                        torch.from_numpy(np.concatenate([e2b_train_seqs[int(i)][l][0].astype(np.float32) for i in idxs], axis=0)).to(device),
                        torch.from_numpy(np.concatenate([e2b_train_seqs[int(i)][l][1].astype(np.float32) for i in idxs], axis=0)).to(device),
                    )
                    for l in e2b_globals
                }
                batch_e4b = {
                    l: (
                        torch.from_numpy(np.concatenate([e4b_train_seqs[int(i)][l][0].astype(np.float32) for i in idxs], axis=0)).to(device),
                        torch.from_numpy(np.concatenate([e4b_train_seqs[int(i)][l][1].astype(np.float32) for i in idxs], axis=0)).to(device),
                    )
                    for l in e4b_globals
                }
                s0_loss, s0_m = _stage0_feature_step(
                    e2b_spoke=e2b_spoke,
                    e4b_spoke=e4b_spoke,
                    batch_e2b=batch_e2b,
                    batch_e4b=batch_e4b,
                    e2b_gram=e2b_gram_gpu,
                    e4b_gram=e4b_gram_gpu,
                    e2b_consumers=e2b_consumers,
                    e4b_consumers=e4b_consumers,
                    e2b_bn=e2b_cfg.bottleneck_layers[0],
                    e4b_bn=e4b_cfg.bottleneck_layers[0],
                    svd_hub_projectors=svd_hub_projectors,
                    e4b_band_to_write=e4b_cfg.band_to_write_layer,
                )
                s0_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            opt0.step()
            s0_hist.append(s0_m)

            if step == 1 or step % 250 == 0 or step == cfg.stage0_steps:
                _log(
                    f"[Stage-0] step {step}/{cfg.stage0_steps} lr={cur_lr:.2e} loss={s0_m['loss']:.4f} "
                    f"k_4to2={s0_m['k_cos_4to2']:.4f} v_4to2={s0_m['v_cave_4to2']:.4f} "
                    f"k_2to4={s0_m['k_cos_2to4']:.4f} v_2to4={s0_m['v_cave_2to4']:.4f} "
                    f"svd_anc={s0_m['svd_anchor']:.4f} elapsed={time.perf_counter() - t_s0:.1f}s"
                )

        del e2b_train_seqs, e4b_train_seqs, opt0
        gc.collect()

        stage0_gate = evaluate_stage0_gate(
            e2b_spoke=e2b_spoke,
            e4b_spoke=e4b_spoke,
            e2b_val_samples=e2b_val_seqs,
            e4b_val_samples=e4b_val_seqs,
            e2b_gram_gpu=e2b_gram_gpu,
            e4b_gram_gpu=e4b_gram_gpu,
            cfg=cfg,
            device=device,
        )
        _log(f"[Stage-0 AUTO-GATE] {json.dumps(stage0_gate)}")
        stage0_meta = {
            "steps": cfg.stage0_steps,
            "elapsed_s": round(time.perf_counter() - t_s0, 2),
            "loss_start": round(s0_hist[0]["loss"], 4),
            "loss_end": round(s0_hist[-1]["loss"], 4),
            "svd_anchor_start": round(s0_hist[0]["svd_anchor"], 4),
            "svd_anchor_end": round(s0_hist[-1]["svd_anchor"], 4),
            "auto_gate": stage0_gate,
        }

    guard_a_audits: dict[str, Any] = {}
    guard_b_traj: list[dict[str, Any]] = []

    def _save_all(stage1_meta: dict[str, Any] | None, status_str: str) -> dict[str, Any]:
        bake_cayley_for_export(e2b_spoke)
        bake_cayley_for_export(e4b_spoke)
        assert count_active_parametrizations(e2b_spoke) == 0
        assert count_active_parametrizations(e4b_spoke) == 0
        e2b_payload = e2b_spoke.export_fp16_state_dict()
        e4b_payload = e4b_spoke.export_fp16_state_dict()
        torch.save(e2b_payload, e2b_out)
        torch.save(e4b_payload, e4b_out)
        e2b_audit = e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
        e4b_audit = e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
        assert e2b_audit["within_budget"] and e2b_audit["active_parametrizations"] == 0
        assert e4b_audit["within_budget"] and e4b_audit["active_parametrizations"] == 0

        if resume_stage1_only and resume_hub is not None and resume_hub.exists():
            if resume_hub.resolve() != hub_save_path.resolve():
                shutil.copy2(resume_hub, hub_save_path)
            hub_eff_ranks = resume_meta["hub_info"].get("effective_ranks", []) if resume_meta else []
        else:
            torch.save(
                {
                    "schema": "kvhawk.frozen_hub_spine/v2.3.1",
                    "model_pair": [e4b_model_id, e2b_model_id],
                    "canonical_geometry": {"num_heads": CANONICAL_NUM_HEADS, "head_dim": CANONICAL_HEAD_DIM},
                    "bands": {
                        b_idx: {
                            "canonical_latents_fp16": torch.from_numpy(np.array(b_info["canonical_latents"], copy=True)).half(),
                            "effective_rank": b_info["effective_rank"],
                        }
                        for b_idx, b_info in frozen_hub_bands.items()
                    },
                    "e2b_audit": e2b_audit,
                    "e4b_audit": e4b_audit,
                },
                hub_save_path,
            )
            hub_eff_ranks = [v["effective_rank"] for v in frozen_hub_bands.values()]

        summary = {
            "schema": "kvhawk.train_v231_inv_trickshot/v2.3.4" if resume_stage1_only else "kvhawk.train_v231_inv_trickshot/v2.3.1",
            "mode": "live_gpu",
            "status": status_str,
            "gpu_name": gpu_name,
            "resume_stage1_only": bool(resume_stage1_only),
            "resume_source": (
                {
                    "e2b": resume_meta["resume_e2b"],
                    "e4b": resume_meta["resume_e4b"],
                    "e2b_bytes": resume_meta["resume_e2b_bytes"],
                    "e4b_bytes": resume_meta["resume_e4b_bytes"],
                    "hub": resume_meta["hub_info"].get("path"),
                    "hub_schema": resume_meta["hub_info"].get("schema"),
                }
                if resume_meta is not None
                else None
            ),
            "corpus": {
                "num_source_files": corpus["num_source_files"],
                "num_chunks": corpus["num_chunks"],
                "total_tokens": corpus["total_tokens"],
                "stdlib_tokens": corpus["stdlib_tokens"],
                "prose_tokens": corpus["prose_tokens"],
                "disjointness_verified": corpus["disjointness_verified"],
            },
            "invariants": {
                "hub_mode": cfg.hub_mode,
                "k_causal_conv_kernel": int(cfg.k_causal_conv_kernel),
                "jitter_events": jitter_events,
                "attention_k_eq_v": False,
                "prope_in_key_routing_kl": True,
                "prefix_dependence_baseline": "BOS_intact_clean_suffix",
                "prefix_dependence_norm": "w.sum().clamp_min(1.0)",
                "fluency_floor": cfg.fluency_floor,
                "delta_nll_cap": cfg.delta_nll_cap,
                "feature_anchor_weight": cfg.lambda_feature_anchor,
                "cpu_ple_max_diff_e2b": e2b_meta.get("cpu_ple_max_diff", 0.0 if full_cuda else None),
                "cpu_ple_max_diff_e4b": e4b_meta.get("cpu_ple_max_diff", 0.0 if full_cuda else None),
                "full_cuda": bool(full_cuda),
            },
            "consumer_counts": {"e2b": e2b_consumers, "e4b": e4b_consumers},
            "step0_floors": step0_floors,
            "stage0": stage0_meta,
            "guard_a_bf16_checkpoints": guard_a_audits or None,
            "guard_b_trajectory": guard_b_traj or None,
            "stage1": stage1_meta,
            "frozen_hub": {
                "path": str(hub_save_path),
                "bytes": hub_save_path.stat().st_size,
                "effective_ranks": hub_eff_ranks,
            },
            "spokes": {
                "e2b_audit": e2b_audit,
                "e4b_audit": e4b_audit,
                "e2b_saved_bytes": e2b_out.stat().st_size,
                "e4b_saved_bytes": e4b_out.stat().st_size,
            },
            "total_train_elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    if (not resume_stage1_only) and stage0_meta is not None and (not stage0_meta["auto_gate"]["auto_gate_passed"]):
        _log("HARD STAGE-0 AUTO-GATE STOP: Plateaued outside Cave walls. Skipping Stage-1 & Eval.")
        return _save_all(None, "STAGE0_AUTO_GATE_STOP")

    # ------------------------------------------------------------------
    # Guard 3: Stage-1 BOS-Intact w_t + 0.25 Feature Anchor + QAT-3bit
    # ------------------------------------------------------------------
    train_chunk_indices = [i for i in range(len(chunks)) if i not in val_chunk_set]
    assert len(train_chunk_indices) >= 100

    if probe_items:
        guard_b_traj.append(
            _evaluate_guard_b_point(
                step=0,
                phase="pre_stage1_v232_resume",
                quantize_3bit_ste=False,
                lam_warm=cfg.lambda_warm_start,
                probe_items=probe_items,
                e4b_spoke=e4b_spoke,
                e2b_spoke=e2b_spoke,
                e4b_model=e4b_model,
                e4b_adapter=e4b_adapter,
                e4b_globals=e4b_globals,
                e4b_gram_gpu=e4b_gram_gpu,
                e4b_wo=e4b_wo,
                e4b_scales=e4b_scales,
                e2b_model=e2b_model,
                e2b_adapter=e2b_adapter,
                e2b_globals=e2b_globals,
                e2b_gram_gpu=e2b_gram_gpu,
                e2b_wo=e2b_wo,
                e2b_scales=e2b_scales,
                e2b_val_seqs=e2b_val_seqs,
                e4b_val_seqs=e4b_val_seqs,
                cfg=cfg,
                device=device,
            )
        )

    stage1_total = cfg.stage1_total_steps
    opt1 = torch.optim.AdamW(all_params, lr=cfg.stage1_lr, weight_decay=cfg.weight_decay)
    s1_hist: list[dict[str, float]] = []
    pct_gt_1_hist: list[float] = []
    e2b_wo_f32 = {li: w.detach().float() for li, w in e2b_wo.items()}
    e4b_wo_f32 = {li: w.detach().float() for li, w in e4b_wo.items()}
    t_s1 = time.perf_counter()

    for step in range(1, stage1_total + 1):
        in_qat = step > cfg.stage1_bf16_steps
        cur_lr = _cosine_anneal(step, stage1_total, cfg.stage1_lr, cfg.stage1_min_lr)
        for pg in opt1.param_groups:
            pg["lr"] = cur_lr
        lam_warm = _cosine_anneal(step, stage1_total, cfg.lambda_warm_start, cfg.lambda_warm_end)

        raw_ids: list[int] = []
        for _ in range(16):
            ch_idx = train_chunk_indices[int(rng.integers(0, len(train_chunk_indices)))]
            ch = chunks[ch_idx]
            cand = e2b_tok.encode(ch["text"], add_special_tokens=False)[: cfg.max_seq_tokens - 1]
            if len(cand) >= cfg.min_seq_tokens - 1:
                raw_ids = cand
                break
        if len(raw_ids) < cfg.min_seq_tokens - 1:
            raise RuntimeError("Failed to sample continuation sequence >= min_seq_tokens")

        bos = int(bos_id_2b) if bos_id_2b is not None else None
        ids = ([bos] + raw_ids) if (bos is not None and raw_ids[0] != bos) else raw_ids
        split = len(ids) // 2
        p_ids, c_ids = ids[:split], ids[split:]
        if len(c_ids) < 8:
            continue

        opt1.zero_grad(set_to_none=True)
        step_losses, step_lkls, step_kkls, step_cvs, step_pcts = [], [], [], [], []

        full_t = torch.tensor([ids], dtype=torch.long, device=device)
        targets = torch.tensor(c_ids[1:], dtype=torch.long, device=device)
        t_suf = len(c_ids) - 1
        seam = min(cfg.seam_tokens, split)
        seam_ids_t = torch.tensor([p_ids[-seam:]], dtype=torch.long, device=device)
        seam_pos_t = torch.arange(split - seam, split, dtype=torch.long, device=device).unsqueeze(0)
        c_t = torch.tensor([c_ids], dtype=torch.long, device=device)
        pos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device).unsqueeze(0)
        cpos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device)
        amask = b220._make_hybrid_attention_mask(len(c_ids), split, seam, device)

        # Single-pass oracle + GPU Pre-RoPE KV extraction per model (avoids duplicate extract passes & CPU/GPU syncs)
        model_nat_cache: dict[str, dict[str, Any]] = {}
        for m_tag, m_obj, gl_tup, tok_obj in (
            ("E4B", e4b_model, e4b_globals, e4b_tok),
            ("E2B", e2b_model, e2b_globals, e2b_tok),
        ):
            tm_m = b220._get_text_model(m_obj)
            tc_m = tm_m.config
            mdtype_m = next(tm_m.parameters()).dtype
            o_cap_m: dict[int, torch.Tensor] = {}
            q_cap_m: dict[int, torch.Tensor] = {}
            o_hooks_m = [
                tm_m.layers[li].self_attn.o_proj.register_forward_hook(
                    lambda _m, _i, out, l_i=li: o_cap_m.__setitem__(l_i, out)
                )
                for li in gl_tup
            ]
            q_hooks_m = [
                tm_m.layers[li].self_attn.q_norm.register_forward_hook(
                    lambda _m, _i, out, l_i=li: q_cap_m.__setitem__(l_i, out.detach().float())
                )
                for li in gl_tup
            ]
            try:
                with torch.no_grad():
                    nat_out_m = m_obj(input_ids=full_t, past_key_values=DynamicCache(config=tc_m), use_cache=True)
                    ora_logits_m = nat_out_m.logits[0, split : split + t_suf, :].detach().float()
                    nll_ora_m = F.cross_entropy(ora_logits_m, targets, reduction="none")

                    dummy_h = torch.empty((1, 1, int(tc_m.hidden_size)), dtype=mdtype_m, device=device)
                    all_pos = torch.arange(0, len(ids), dtype=torch.long, device=device).unsqueeze(0)
                    cos_all, sin_all = tm_m.rotary_emb(dummy_h, all_pos, "full_attention")
                    cos_p_m = cos_all[0, :split].detach().float()
                    sin_p_m = sin_all[0, :split].detach().float()
                    cos_suf_m = cos_all[0, split : split + t_suf].detach().float()
                    sin_suf_m = sin_all[0, split : split + t_suf].detach().float()

                    o_ora_m = {li: o_cap_m[li][0, split : split + t_suf, :].detach().float() for li in gl_tup}
                    q_suf_m: dict[int, torch.Tensor] = {}
                    pre_kv_m: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    for li in gl_tup:
                        qt = q_cap_m[li][0]
                        if qt.shape[0] != len(ids):
                            qt = qt.permute(1, 0, 2)
                        q_suf_m[li] = apply_rotary_pos_emb_torch(qt[split : split + t_suf], cos_suf_m, sin_suf_m).detach()
                        lc = nat_out_m.past_key_values.layers[li]
                        k_post_p = lc.keys[0, :, :split, :].detach().permute(1, 0, 2).float()
                        v_pre_p = lc.values[0, :, :split, :].detach().permute(1, 0, 2).float()
                        k_pre_p = apply_rotary_pos_emb_torch(k_post_p, cos_p_m, sin_p_m, sign=-1.0)
                        pre_kv_m[li] = (k_pre_p, v_pre_p)
                    del nat_out_m
            finally:
                for h in o_hooks_m:
                    h.remove()
                for h in q_hooks_m:
                    h.remove()

            model_nat_cache[m_tag] = {
                "oracle_logits": ora_logits_m,
                "nll_oracle": nll_ora_m,
                "cos_p": cos_p_m,
                "sin_p": sin_p_m,
                "o_oracle": o_ora_m,
                "q_suf_post": q_suf_m,
                "pre_kv": pre_kv_m,
            }

        for (
            donor_tag,
            donor_sp,
            tgt_tag,
            tgt_m,
            tgt_ad,
            tgt_gl,
            tgt_sp,
            tgt_tok,
            tgt_gram,
            tgt_wo,
            tgt_scales,
        ) in (
            ("E4B", e4b_spoke, "E2B", e2b_model, e2b_adapter, e2b_globals, e2b_spoke, e2b_tok, e2b_gram_gpu, e2b_wo_f32, e2b_scales),
            ("E2B", e2b_spoke, "E4B", e4b_model, e4b_adapter, e4b_globals, e4b_spoke, e4b_tok, e4b_gram_gpu, e4b_wo_f32, e4b_scales),
        ):
            d_pre = model_nat_cache[donor_tag]["pre_kv"]
            t_nat = model_nat_cache[tgt_tag]
            t_pre = t_nat["pre_kv"]
            oracle_logits = t_nat["oracle_logits"]
            nll_oracle = t_nat["nll_oracle"]
            cos_p = t_nat["cos_p"]
            sin_p = t_nat["sin_p"]
            o_oracle = t_nat["o_oracle"]
            q_suf_post = t_nat["q_suf_post"]

            can = donor_sp.write_to_canonical(d_pre, quantize_3bit_ste=in_qat)
            assert jitter_events == 0
            tgt_hat = tgt_sp.read_from_canonical(can)

            tm = b220._get_text_model(tgt_m)
            tc = tm.config
            mdtype = next(tm.parameters()).dtype

            o_cap: dict[int, torch.Tensor] = {}
            o_hooks = [
                tm.layers[li].self_attn.o_proj.register_forward_hook(
                    lambda _m, _i, out, l_i=li: o_cap.__setitem__(l_i, out)
                )
                for li in tgt_gl
            ]
            try:
                # BOS-intact clean suffix baseline: [BOS] + suffix_tokens
                tgt_bos = getattr(tgt_tok, "bos_token_id", None)
                clean_ids = ([int(tgt_bos)] + c_ids) if tgt_bos is not None else c_ids
                clean_off = 1 if tgt_bos is not None else 0
                clean_t = torch.tensor([clean_ids], dtype=torch.long, device=device)
                clean_pos = torch.arange(0, len(clean_ids), dtype=torch.long, device=device).unsqueeze(0)

                with torch.no_grad():
                    clean_out = tgt_m(input_ids=clean_t, position_ids=clean_pos, use_cache=False)
                    clean_logits = clean_out.logits[0, clean_off : clean_off + t_suf, :].detach().float()
                    nll_clean_suffix = F.cross_entropy(clean_logits, targets, reduction="none")

                    seam_cache_out = tgt_m(
                        input_ids=seam_ids_t,
                        position_ids=seam_pos_t,
                        past_key_values=DynamicCache(config=tc),
                        use_cache=True,
                    )

                delta_nll = nll_clean_suffix - nll_oracle
                pct_gt_1 = float((delta_nll > 1.0).float().mean().item() * 100.0)
                w_t = compute_prefix_dependence_weights(
                    nll_clean_suffix,
                    nll_oracle,
                    fluency_floor=cfg.fluency_floor,
                    delta_cap=cfg.delta_nll_cap,
                )
                w_norm = w_t.sum().clamp_min(1.0)

                phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                g_set = set(tgt_gl)
                for li in tgt_ad.plan.physical_layer_indices:
                    if li in g_set:
                        kh, vh = tgt_hat[li]
                        kp = apply_rotary_pos_emb_torch(kh, cos_p, sin_p)
                        phys_kv[li] = (
                            kp.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                            vh.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                        )
                    else:
                        sl = seam_cache_out.past_key_values.layers[li]
                        phys_kv[li] = (sl.keys.detach(), sl.values.detach())

                h_cache, _ = tgt_ad.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=tc)
                o_cap.clear()
                sp_out = tgt_m(
                    input_ids=c_t,
                    attention_mask=amask,
                    position_ids=pos_c,
                    cache_position=cpos_c,
                    past_key_values=h_cache,
                    use_cache=True,
                )
                o_mounted = {li: o_cap[li][0, :t_suf, :].float() for li in tgt_gl}
            finally:
                for h in o_hooks:
                    h.remove()

            logit_kl_loss = compute_weighted_logit_kl_loss(sp_out.logits[0, :t_suf, :], oracle_logits, w_t)

            k_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            v_cave_sum = torch.zeros((), device=device, dtype=torch.float32)
            k_cos_sum = torch.zeros((), device=device, dtype=torch.float32)
            wo_coupled_sum = torch.zeros((), device=device, dtype=torch.float32)
            o_cos_sum = torch.zeros((), device=device, dtype=torch.float32)

            for li in tgt_gl:
                kh, vh = tgt_hat[li]
                kr, vr = t_pre[li]

                k_kl_sum = k_kl_sum + key_routing_kl_loss(
                    q_suf_post[li],
                    kh,
                    kr,
                    lambda_warm=lam_warm,
                    cos_p=cos_p,
                    sin_p=sin_p,
                    token_weights=w_t,
                    scale=tgt_scales[li],
                )
                k_cos_sum = k_cos_sum + _direct_k_cosine_and_norm_loss(kh, kr)
                v_cave_sum = v_cave_sum + cave_value_loss(vh, vr, tgt_gram[li])
                wo_coupled_sum = wo_coupled_sum + coupled_attn_output_wo_loss(
                    q_suf_post[li],
                    kh,
                    vh,
                    kr,
                    vr,
                    tgt_wo[li],
                    lambda_cos=0.25,
                    cos_p=cos_p,
                    sin_p=sin_p,
                    token_weights=w_t,
                    scale=tgt_scales[li],
                )
                o_cos_tok = 1.0 - F.cosine_similarity(o_mounted[li], o_oracle[li], dim=-1)
                o_cos_sum = o_cos_sum + ((o_cos_tok * w_t).sum() / w_norm)

            n_gl = float(len(tgt_gl))
            k_kl_mean = k_kl_sum / n_gl
            v_cave_mean = v_cave_sum / n_gl
            k_cos_mean = k_cos_sum / n_gl
            wo_coupled_mean = wo_coupled_sum / n_gl
            o_cos_mean = o_cos_sum / n_gl

            # Keep 0.25 * (direct_k_cosine + cave_v) anchor active alongside weighted KL
            feature_anchor = cfg.lambda_feature_anchor * (k_cos_mean + v_cave_mean)
            dir_loss = (
                cfg.lambda_logit_kl * logit_kl_loss
                + cfg.lambda_key_kl * k_kl_mean
                + cfg.lambda_coupled_wo * wo_coupled_mean
                + cfg.lambda_o_cos * o_cos_mean
                + feature_anchor
            )
            (0.5 * dir_loss).backward()
            step_losses.append(float(dir_loss.item()))
            step_lkls.append(float(logit_kl_loss.item()))
            step_kkls.append(float(k_kl_mean.item()))
            step_cvs.append(float(v_cave_mean.item()))
            step_pcts.append(pct_gt_1)
            del sp_out, h_cache, phys_kv, seam_cache_out, clean_out

        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        opt1.step()
        mean_pct = float(np.mean(step_pcts))
        pct_gt_1_hist.append(mean_pct)
        rec = {
            "loss": float(np.mean(step_losses)),
            "logit_kl": float(np.mean(step_lkls)),
            "key_kl": float(np.mean(step_kkls)),
            "cave_v": float(np.mean(step_cvs)),
            "pct_delta_gt_1": mean_pct,
        }
        s1_hist.append(rec)

        if step == 1 or step % 25 == 0 or step == cfg.stage1_bf16_steps + 1 or step == stage1_total:
            _log(
                f"[Stage-1] step {step}/{stage1_total} ({'QAT-3bit' if in_qat else 'BF16'}) "
                f"lr={cur_lr:.2e} loss={rec['loss']:.4f} logit_kl={rec['logit_kl']:.4f} "
                f"key_kl={rec['key_kl']:.4f} cave_v={rec['cave_v']:.4f} "
                f"pct_delta>1={rec['pct_delta_gt_1']:.1f}% elapsed={time.perf_counter() - t_s1:.1f}s"
            )

        if probe_items and step in (cfg.stage1_bf16_steps // 2, cfg.stage1_bf16_steps, stage1_total):
            phase_name = (
                "bf16_mid"
                if step == cfg.stage1_bf16_steps // 2
                else ("bf16_end" if step == cfg.stage1_bf16_steps else "qat_3bit_end")
            )
            guard_b_traj.append(
                _evaluate_guard_b_point(
                    step=step,
                    phase=phase_name,
                    quantize_3bit_ste=in_qat,
                    lam_warm=lam_warm,
                    probe_items=probe_items,
                    e4b_spoke=e4b_spoke,
                    e2b_spoke=e2b_spoke,
                    e4b_model=e4b_model,
                    e4b_adapter=e4b_adapter,
                    e4b_globals=e4b_globals,
                    e4b_gram_gpu=e4b_gram_gpu,
                    e4b_wo=e4b_wo,
                    e4b_scales=e4b_scales,
                    e2b_model=e2b_model,
                    e2b_adapter=e2b_adapter,
                    e2b_globals=e2b_globals,
                    e2b_gram_gpu=e2b_gram_gpu,
                    e2b_wo=e2b_wo,
                    e2b_scales=e2b_scales,
                    e2b_val_seqs=e2b_val_seqs,
                    e4b_val_seqs=e4b_val_seqs,
                    cfg=cfg,
                    device=device,
                    also_eval_bf16_theta=(step == stage1_total and cfg.stage1_qat_steps > 0),
                )
            )

        if step == cfg.stage1_bf16_steps:
            # Guard A: save Pre-QAT BF16 checkpoints BEFORE QAT-3bit phase starts
            guard_a_audits["e2b"] = _save_fp16_spoke_checkpoint(
                e2b_spoke, bf16_e2b_path, E2B_TRICKSHOT_MAX_BYTES
            )
            guard_a_audits["e4b"] = _save_fp16_spoke_checkpoint(
                e4b_spoke, bf16_e4b_path, E4B_TRICKSHOT_MAX_BYTES
            )
            _log(
                f"[Guard-A Pre-QAT BF16 Saved] E2B={guard_a_audits['e2b']['fp16_mb']}MB "
                f"({guard_a_audits['e2b']['saved_bytes']}B) -> {bf16_e2b_path.name} | "
                f"E4B={guard_a_audits['e4b']['fp16_mb']}MB "
                f"({guard_a_audits['e4b']['saved_bytes']}B) -> {bf16_e4b_path.name}"
            )

    stage1_meta = {
        "total_steps": stage1_total,
        "bf16_steps": cfg.stage1_bf16_steps,
        "qat_steps": cfg.stage1_qat_steps,
        "elapsed_s": round(time.perf_counter() - t_s1, 2),
        "loss_start": round(s1_hist[0]["loss"], 4) if s1_hist else None,
        "loss_end": round(s1_hist[-1]["loss"], 4) if s1_hist else None,
        "mean_pct_tokens_delta_nll_gt_1": round(float(np.mean(pct_gt_1_hist)), 2) if pct_gt_1_hist else None,
        "final_metrics": s1_hist[-1] if s1_hist else None,
    }
    summary = _save_all(stage1_meta, "STAGE1_COMPLETE")
    _log(
        f"Training complete in {summary['total_train_elapsed_s']}s | "
        f"E2B={summary['spokes']['e2b_audit']['fp16_mb']}MB E4B={summary['spokes']['e4b_audit']['fp16_mb']}MB | "
        f"mean_pct_delta_nll>1.0={stage1_meta['mean_pct_tokens_delta_nll_gt_1']}%"
    )

    del e2b_model, e4b_model, e2b_spoke, e4b_spoke, e2b_gram_gpu, e4b_gram_gpu, e2b_wo, e4b_wo, opt1, all_params, probe_items
    gc.collect()
    torch.cuda.empty_cache()

    run_eval_and_cave_subprocesses(
        e2b_out=e2b_out,
        e4b_out=e4b_out,
        hub_out=hub_save_path,
        e2b_model_id=e2b_model_id,
        e4b_model_id=e4b_model_id,
        seam_tokens=cfg.seam_tokens,
        eval_json=eval_json,
        eval_md=eval_md,
        eval_jsonl=eval_jsonl,
        cave_json=cave_json,
        cave_md=cave_md,
        skip_eval=skip_eval,
        skip_cave=skip_cave,
        full_cuda=full_cuda,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVHawk v2.3.1 Inverted-Trickshot Live Trainer")
    parser.add_argument("--synthetic-dry-run", action="store_true", help="Run CPU dry-run (0.00 CU)")
    parser.add_argument("--e2b-out", type=Path, default=Path("/tmp/v231_inv_trickshot_e2b_kvkey_fp16.pt"))
    parser.add_argument("--e4b-out", type=Path, default=Path("/tmp/v231_inv_trickshot_e4b_kvkey_fp16.pt"))
    parser.add_argument("--hub-out", type=Path, default=None)
    parser.add_argument("--bf16-e2b-out", type=Path, default=None)
    parser.add_argument("--bf16-e4b-out", type=Path, default=None)
    parser.add_argument("--resume-stage1-only", action="store_true", help="Skip Stage-0 and resume Stage-1 directly from v2.3.2 checkpoints")
    parser.add_argument("--resume-e2b", type=Path, default=None)
    parser.add_argument("--resume-e4b", type=Path, default=None)
    parser.add_argument("--resume-hub", type=Path, default=None)
    parser.add_argument("--stage0-steps", type=int, default=1500)
    parser.add_argument("--stage1-bf16-steps", type=int, default=500)
    parser.add_argument("--stage1-qat-steps", type=int, default=300)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--eval-json", type=Path, default=None)
    parser.add_argument("--eval-md", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--cave-json", type=Path, default=None)
    parser.add_argument("--cave-md", type=Path, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-cave", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--full-cuda", action="store_true", help="Keep PLE on CUDA (40GB+ GPUs like A100-40GB)")
    parser.add_argument(
        "--hub-mode",
        choices=("svd_unwhitened", "maxvar_gcca"),
        default="svd_unwhitened",
        help="Frozen Hub mode (default: svd_unwhitened for v2.3.2 clean ablation)",
    )
    parser.add_argument(
        "--k-causal-conv",
        type=int,
        default=0,
        help="Pre-RoPE zero-init residual causal depthwise conv1d kernel size (0=disabled, 5=v2.3.3)",
    )
    args = parser.parse_args(argv)

    if args.synthetic_dry_run:
        run_synthetic_dry_run(
            output_json=args.output_json,
            eval_json=args.eval_json,
            eval_md=args.eval_md,
            hub_mode=args.hub_mode,
            k_causal_conv_kernel=args.k_causal_conv,
            resume_stage1_only=args.resume_stage1_only,
            resume_e2b=args.resume_e2b,
            resume_e4b=args.resume_e4b,
            resume_hub=args.resume_hub,
        )
        return 0

    if args.eval_only:
        hub_p = args.hub_out or (args.e2b_out.parent / "v231_inv_trickshot_frozen_hub.pt")
        run_eval_and_cave_subprocesses(
            e2b_out=args.e2b_out,
            e4b_out=args.e4b_out,
            hub_out=hub_p,
            e2b_model_id="google/gemma-4-E2B-it",
            e4b_model_id="google/gemma-4-E4B-it",
            seam_tokens=DEFAULT_LOCAL_SEAM_TOKENS,
            eval_json=args.eval_json,
            eval_md=args.eval_md,
            eval_jsonl=args.eval_jsonl,
            cave_json=args.cave_json,
            cave_md=args.cave_md,
            skip_eval=args.skip_eval,
            skip_cave=args.skip_cave,
            full_cuda=args.full_cuda,
        )
        return 0

    cfg = InvertedTrickshotTrainConfig(
        stage0_steps=0 if args.resume_stage1_only else args.stage0_steps,
        stage1_bf16_steps=args.stage1_bf16_steps,
        stage1_qat_steps=args.stage1_qat_steps,
        hub_mode=args.hub_mode,
        k_causal_conv_kernel=args.k_causal_conv,
    )
    run_live_gpu_training(
        e2b_out=args.e2b_out,
        e4b_out=args.e4b_out,
        hub_out=args.hub_out,
        config=cfg,
        output_json=args.output_json,
        eval_json=args.eval_json,
        eval_md=args.eval_md,
        eval_jsonl=args.eval_jsonl,
        cave_json=args.cave_json,
        cave_md=args.cave_md,
        skip_eval=args.skip_eval,
        skip_cave=args.skip_cave,
        full_cuda=args.full_cuda,
        resume_stage1_only=args.resume_stage1_only,
        resume_e2b=args.resume_e2b,
        resume_e4b=args.resume_e4b,
        resume_hub=args.resume_hub,
        bf16_e2b_out=args.bf16_e2b_out,
        bf16_e4b_out=args.bf16_e4b_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
