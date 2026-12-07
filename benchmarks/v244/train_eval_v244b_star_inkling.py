#!/usr/bin/env python3
"""KVHawk v2.4.4b — Scale-Normalized Star-Hub Inkling (`thinkingmachines/Inkling-2-Mini`
looped transformer) onto the FROZEN `6-band x 512d` `v2.4.3b` PLS Hub.

Star-Hub Zero-Shot Cross-Family Transfer:
  - Frozen Anchor Hub (`--anchor-dir`):
      * `v243b_e4b_{bf16,qat3bit}.pt`: `google/gemma-4-E4B-it` anchor spoke (`PLSResidualSpoke`,
        4 global p-RoPE layers `(5, 11, 17, 23)` <-> `6 bands x 512d = 3,072d` canonical hub).
      * `v243b_qwen3_{bf16,qat3bit}.pt`: `Qwen/Qwen3-8B` frozen spoke (`GroupedBandPLSResidualSpoke`,
        36 GQA RoPE layers `0..35` <-> `6 bands x 512d = 3,072d`).
  - New Star Spoke (`thinkingmachines/Inkling-2-Mini`, `Inkling2LoopForCausalLM`):
      * 24 physical layers (`0..23`), middle 12 layers (`6..17`) looped `num_passes=3` times ->
        48 virtual KV layers: 40 ephemeral SWA + short-conv layers (regenerated via 48-tok seam)
        + 8 global NoPE full-attention virtual layers `(5, 11, 17, 23, 29, 35, 41, 47)`
        (`num_kv_heads=8, head_dim=128`, `1,024d/layer`, `8,192d` total).
      * Partitioned in true forward execution-depth order (Preamble -> Pass 1 -> Pass 2 ->
        Pass 3 -> Epilogue) into `6` contiguous bands matching the frozen `v2.4.3b` hub:
        `((5,), (11,), (17, 29), (35, 41), (47,), (23,))`.

Pipeline:
  - Phase 0: Fit Inkling's `6` band ridge maps (`W_hub_to_Ink[b]` and `W_Ink_to_hub[b]`)
      directly against FROZEN `v243b_e4b_bf16` canonical hub coordinates `Z_anchor` on
      `N <= 24,000` span-aligned tokens (`E4B, Inkling`) in CUDA float32 (`< 3s/band`) with
      honest centered dynamic `R²` logging.
  - Phase 1: Freeze `e4b_spoke` (verify SHA-256 unchanged before & after; NEVER load Qwen3
      during training). Train ONLY `inkling_spoke` (`500` BF16 against frozen `e4b_bf16` +
      `300` 3-bit STE QAT against frozen `e4b_qat3bit`) with per-matrix RMS-scaled AdamW LR
      (`weight_decay = 0.0` on `pls_base`) and scale-normalized
      `out_scale = 2.0 * sigma_b / sqrt(g_dim)` on `read_mlp_*`.
      Save `v244b_inkling_star_{bf16,qat3bit}.pt`.
  - Phase 2 (Locked `v2.2.8-eval-rev5`, SHA `3d34f0e0...7e33`):
      1. Evaluate `E4B <-> Inkling` (`bf16` & `3bit`) while `E4B` is loaded.
      2. Unload `E4B`, load FROZEN `Qwen/Qwen3-8B` + `v243b_qwen3_{bf16,qat3bit}.pt`, and
         evaluate ZERO-SHOT `Qwen3-8B <-> Inkling` (`bf16` & `3bit`, 0 training steps!).
      3. Flush `v244b_star_inkling_strict_examples.jsonl` after every arm bucket and run
         `scripts/grade_v228_phase2.py`.

Strictly `ZERO_TORCH_OK` on module import.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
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
from benchmarks.v243.train_eval_v243_pls_e4b_inkling import (
    E4B_GLOBAL_LAYERS,
    E4B_MODEL_ID,
    EXPECTED_EVAL_REV5_SHA256,
    INKLING_CHAT_HEADER,
    INKLING_CHAT_QUERY_TRAILER,
    INKLING_CHAT_TURN2_PREFIX,
    INKLING_GLOBAL_VIRTUAL_LAYERS,
    INKLING_MODEL_ID,
    INKLING_PHYS_CALL_TO_VIRTUAL,
    INKLING_VIRTUAL_TO_PHYS,
    _assert_zero_deltanet_layers,
    _build_inkling_loss_banks,
    _build_inkling_turn2_ids,
    _capture_e4b_static_header_kv,
    _capture_inkling_static_header_kv,
    _cosine_anneal,
    _e4b_logits_from_hidden,
    _extract_body_byte_spans,
    _format_e4b_prefix_query,
    _format_inkling_prefix_query,
    _make_e4b_hybrid_mask_for_eval,
    _make_inkling_hybrid_masks,
    _mount_e4b_spliced_cache,
    _mount_inkling_spliced_cache,
    _move_cache_tensors,
    _pad_batch_right,
    _split_text_at_midpoint,
    cut_donor_prefix_at_seam_byte,
    flush_jsonl_bucket,
    load_inkling_bf16,
    unpooled_coupled_attn_output_wo_loss,
    verify_locked_strict_eval_sha,
)
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
    Utf8SpanLattice,
    attention_weighted_v_concentration_loss,
    evaluate_true_cross_family_angle,
    extract_hf_token_byte_spans,
    wrong_cartridge_contrastive_kl_margin_loss,
)
from kvhawk.light.trickshot import apply_rotary_pos_emb_torch

QWEN3_MODEL_ID = "Qwen/Qwen3-8B"
QWEN3_NUM_LAYERS = 36
QWEN3_LAYERS: tuple[int, ...] = tuple(range(QWEN3_NUM_LAYERS))
QWEN3_NUM_KV_HEADS = 8
QWEN3_NUM_Q_HEADS = 32
QWEN3_HEAD_DIM = 128

HUB_NUM_BANDS = 6
BAND_DIM = CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM  # 512
HUB_DIM = HUB_NUM_BANDS * BAND_DIM  # 3072

QWEN3_LAYERS_PER_BAND = QWEN3_NUM_LAYERS // HUB_NUM_BANDS  # 6
QWEN3_LAYER_GROUPS: tuple[tuple[int, ...], ...] = tuple(
    tuple(range(b * QWEN3_LAYERS_PER_BAND, (b + 1) * QWEN3_LAYERS_PER_BAND))
    for b in range(HUB_NUM_BANDS)
)

INKLING_NUM_KV_HEADS = 8
INKLING_NUM_Q_HEADS = 24
INKLING_HEAD_DIM = 128

# True execution-depth order in Inkling-2-Mini:
# Preamble (5) -> Loop Pass 1 (11, 17) -> Loop Pass 2 (29, 35) -> Loop Pass 3 (41, 47) -> Epilogue (23)
INKLING_GLOBAL_EXEC_ORDER: tuple[int, ...] = (5, 11, 17, 29, 35, 41, 47, 23)
INKLING_STAR_LAYER_GROUPS: tuple[tuple[int, ...], ...] = (
    (5,),       # Band 0: Preamble global NoPE layer (1,024d <-> 512d)
    (11,),      # Band 1: Loop Pass 1 early global (1,024d <-> 512d)
    (17, 29),   # Band 2: Loop Pass 1 late + Pass 2 early (2,048d <-> 512d)
    (35, 41),   # Band 3: Loop Pass 2 late + Pass 3 early (2,048d <-> 512d)
    (47,),      # Band 4: Loop Pass 3 late global (1,024d <-> 512d)
    (23,),      # Band 5: Epilogue final global layer (1,024d <-> 512d)
)


def _log(msg: str) -> None:
    print(f"[v244b-star-ink {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class V244bStarConfig:
    """Configuration for v2.4.4b Frozen 6-Band Star-Hub Inkling Training & Zero-Shot Eval."""

    num_bands: int = HUB_NUM_BANDS
    band_dim: int = BAND_DIM
    ridge_reg: float = 1e-2

    phase0_train_seqs: int = 240
    phase0_val_seqs: int = 32
    phase0_seq_max_tokens: int = 320
    phase0_max_rows: int = 24_000

    stage1_bank_size: int = 256
    stage1_bf16_steps: int = 500
    stage1_qat_steps: int = 300
    stage1_bf16_lr: float = 2e-4
    stage1_bf16_min_lr: float = 4e-5
    stage1_qat_lr: float = 4e-5
    stage1_qat_min_lr: float = 1e-5
    pls_base_rel_lr_bf16: float = 1.5e-3
    pls_base_rel_lr_qat: float = 4.0e-4
    weight_decay: float = 1e-2

    inkling_band_hidden_dim: int = 160
    fc2_clamp: float = 0.05
    residual_out_scale: float = 1.0

    min_corpus_tokens: int = 1_500_000
    max_seq_tokens: int = 384
    min_seq_tokens: int = 160
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    fluency_floor: float = 0.05
    delta_nll_cap: float = 5.0

    contrastive_margin: float = 0.5
    lambda_logit_kl: float = 1.0
    lambda_contrastive_margin: float = 1.0
    lambda_coupled_wo: float = 0.5
    lambda_v_conc: float = 1.0
    lambda_o_cos: float = 0.5

    seed: int = 2026244

    @property
    def hub_dim(self) -> int:
        return int(self.num_bands) * int(self.band_dim)

    @property
    def stage1_total_steps(self) -> int:
        return int(self.stage1_bf16_steps) + int(self.stage1_qat_steps)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy / CUDA-Accelerated Frozen-Hub 6-Band Ridge Fitter (ZERO_TORCH_OK)
# ---------------------------------------------------------------------------


@dataclass
class StarBandRidgeMap:
    """Per-band bidirectional ridge map between spoke band `b` and frozen hub band `b`."""

    band_idx: int
    layers: tuple[int, ...]
    g_dim: int
    band_dim: int
    n_samples: int
    mu_spoke: np.ndarray        # (g_dim,) float32
    sigma_spoke: float          # ||X_bc||_F / sqrt(N)
    W_spoke_to_hub: np.ndarray  # (g_dim, band_dim) float32
    W_hub_to_spoke: np.ndarray  # (band_dim, g_dim) float32
    fit_time_s: float = 0.0

    @property
    def read_mlp_out_scale(self) -> float:
        """Scale-normalized `2.0 * sigma_b / sqrt(g_dim)` floor-clamped at `1e-3`."""
        return float(2.0 * max(float(self.sigma_spoke) / math.sqrt(float(self.g_dim)), 1e-3))

    def project_spoke_to_hub(self, x_band: np.ndarray) -> np.ndarray:
        x = np.asarray(x_band, dtype=np.float64).reshape(-1, self.g_dim)
        xc = x - self.mu_spoke.astype(np.float64)[None, :]
        return (xc @ self.W_spoke_to_hub.astype(np.float64)).astype(np.float32)

    def reconstruct_hub_to_spoke(self, z_band: np.ndarray) -> np.ndarray:
        z = np.asarray(z_band, dtype=np.float64).reshape(-1, self.band_dim)
        return (z @ self.W_hub_to_spoke.astype(np.float64) + self.mu_spoke.astype(np.float64)[None, :]).astype(
            np.float32
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "band_idx": int(self.band_idx),
            "layers": list(self.layers),
            "g_dim": int(self.g_dim),
            "band_dim": int(self.band_dim),
            "n_samples": int(self.n_samples),
            "mu_spoke": self.mu_spoke,
            "sigma_spoke": float(self.sigma_spoke),
            "W_spoke_to_hub": self.W_spoke_to_hub,
            "W_hub_to_spoke": self.W_hub_to_spoke,
            "fit_time_s": float(self.fit_time_s),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StarBandRidgeMap":
        return cls(
            band_idx=int(d["band_idx"]),
            layers=tuple(int(x) for x in d["layers"]),
            g_dim=int(d["g_dim"]),
            band_dim=int(d["band_dim"]),
            n_samples=int(d["n_samples"]),
            mu_spoke=np.asarray(d["mu_spoke"], dtype=np.float32),
            sigma_spoke=float(d["sigma_spoke"]),
            W_spoke_to_hub=np.asarray(d["W_spoke_to_hub"], dtype=np.float32),
            W_hub_to_spoke=np.asarray(d["W_hub_to_spoke"], dtype=np.float32),
            fit_time_s=float(d.get("fit_time_s", 0.0)),
        )


@dataclass
class StarHubRidgeFitResult:
    """6-band ridge attachment of a new spoke directly onto a FROZEN anchor hub."""

    num_bands: int
    band_dim: int
    layer_groups: tuple[tuple[int, ...], ...]
    n_samples: int
    band_maps: tuple[StarBandRidgeMap, ...]

    @property
    def hub_dim(self) -> int:
        return int(self.num_bands) * int(self.band_dim)

    @property
    def total_spoke_dim(self) -> int:
        return sum(int(bm.g_dim) for bm in self.band_maps)

    def project_spoke_to_hub(self, X_spoke: np.ndarray) -> np.ndarray:
        """Map flattened `(N, sum(g_dim))` (ordered by `layer_groups`) -> `(N, num_bands, band_dim)`."""
        x = np.asarray(X_spoke, dtype=np.float64).reshape(-1, self.total_spoke_dim)
        parts: list[np.ndarray] = []
        off = 0
        for bm in self.band_maps:
            parts.append(bm.project_spoke_to_hub(x[:, off : off + bm.g_dim]))
            off += bm.g_dim
        return np.stack(parts, axis=1).astype(np.float32)

    def reconstruct_hub_to_spoke(self, Z_anchor: np.ndarray) -> np.ndarray:
        """Map `(N, num_bands, band_dim)` or `(N, num_bands * band_dim)` -> `(N, sum(g_dim))`."""
        z = np.asarray(Z_anchor, dtype=np.float64).reshape(-1, self.num_bands, self.band_dim)
        parts = [bm.reconstruct_hub_to_spoke(z[:, b, :]) for b, bm in enumerate(self.band_maps)]
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_bands": int(self.num_bands),
            "band_dim": int(self.band_dim),
            "layer_groups": [list(g) for g in self.layer_groups],
            "n_samples": int(self.n_samples),
            "band_maps": [bm.to_dict() for bm in self.band_maps],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StarHubRidgeFitResult":
        return cls(
            num_bands=int(d["num_bands"]),
            band_dim=int(d["band_dim"]),
            layer_groups=tuple(tuple(int(x) for x in g) for g in d["layer_groups"]),
            n_samples=int(d["n_samples"]),
            band_maps=tuple(StarBandRidgeMap.from_dict(x) for x in d["band_maps"]),
        )


def fit_star_spoke_to_frozen_hub(
    Z_anchor: np.ndarray,
    X_spoke: np.ndarray,
    *,
    layer_groups: Sequence[Sequence[int]],
    per_layer_dim: int,
    band_dim: int = BAND_DIM,
    ridge_reg: float = 1e-2,
    max_rows: int = 24_000,
    label: str = "kv",
    use_cuda: bool | None = None,
) -> StarHubRidgeFitResult:
    """Fit per-band `W_hub_to_spoke[b]` & `W_spoke_to_hub[b]` against FROZEN `Z_anchor`.

    Uses scale-invariant ridge `alpha = ridge_reg * mean(diag(cov))` so heterogeneous
    layer scales across looped passes never blow up or over-shrink.
    Runs in CUDA float32 (`< 3s/band`) when available and pure NumPy float64 on CPU
    (`ZERO_TORCH_OK` on module import).
    """
    groups = tuple(tuple(int(li) for li in g) for g in layer_groups)
    num_bands = len(groups)
    group_dims = tuple(len(g) * int(per_layer_dim) for g in groups)
    total_spoke_dim = sum(group_dims)

    z_arr = np.asarray(Z_anchor)
    x_arr = np.asarray(X_spoke)
    n_raw = int(z_arr.shape[0])
    if n_raw != int(x_arr.shape[0]):
        raise ValueError(f"Sample count mismatch: Z_anchor has N={n_raw}, X_spoke has N={x_arr.shape[0]}")
    if n_raw < 2:
        raise ValueError(f"Need at least 2 span-aligned samples, got N={n_raw}")

    if max_rows > 0 and n_raw > int(max_rows):
        idx_sub = np.linspace(0, n_raw - 1, int(max_rows), dtype=np.int64)
        z_in = z_arr[idx_sub]
        x_in = x_arr[idx_sub]
        _log(f"[Phase 0 Star-Ridge:{label}] Subsampled calibration rows {n_raw:,} -> {len(idx_sub):,} (strided)")
    else:
        z_in = z_arr
        x_in = x_arr

    n = int(z_in.shape[0])
    z_3d = z_in.reshape(n, num_bands, int(band_dim))
    x_2d = x_in.reshape(n, total_spoke_dim)

    if use_cuda is None:
        use_cuda = False
        try:
            import torch as _t_mod

            if _t_mod.cuda.is_available():
                major, _minor = _t_mod.cuda.get_device_capability(0)
                use_cuda = int(major) >= 7
        except Exception:
            use_cuda = False

    band_maps: list[StarBandRidgeMap] = []
    off = 0

    if use_cuda:
        import torch

        dev = torch.device("cuda")
        eye_z = torch.eye(int(band_dim), dtype=torch.float32, device=dev)
        with torch.no_grad():
            for b, (grp, g_dim) in enumerate(zip(groups, group_dims)):
                tb0 = time.perf_counter()
                xb = torch.from_numpy(np.ascontiguousarray(x_2d[:, off : off + g_dim])).to(
                    device=dev, dtype=torch.float32
                )
                zb = torch.from_numpy(np.ascontiguousarray(z_3d[:, b, :])).to(
                    device=dev, dtype=torch.float32
                )
                mu_b = xb.mean(dim=0)
                xbc = xb - mu_b.unsqueeze(0)
                sigma_b = max(float(torch.linalg.matrix_norm(xbc, ord="fro").item() / math.sqrt(float(n))), 1e-8)

                cov_x = (xbc.T @ xbc) / float(n)
                cov_x = 0.5 * (cov_x + cov_x.T)
                alpha_x = max(float(ridge_reg) * (sigma_b * sigma_b / float(g_dim)), 1e-8)
                eye_x = torch.eye(g_dim, dtype=torch.float32, device=dev)
                rhs_x2z = (xbc.T @ zb) / float(n)
                w_s2h = torch.linalg.solve(cov_x + alpha_x * eye_x, rhs_x2z)

                cov_z = (zb.T @ zb) / float(n)
                cov_z = 0.5 * (cov_z + cov_z.T)
                mean_diag_z = max(float(torch.diagonal(cov_z).mean().item()), 1e-8)
                alpha_z = max(float(ridge_reg) * mean_diag_z, 1e-8)
                rhs_z2x = (zb.T @ xbc) / float(n)
                w_h2s = torch.linalg.solve(cov_z + alpha_z * eye_z, rhs_z2x)

                torch.cuda.synchronize(dev)
                dt = time.perf_counter() - tb0
                bm = StarBandRidgeMap(
                    band_idx=b,
                    layers=grp,
                    g_dim=g_dim,
                    band_dim=int(band_dim),
                    n_samples=n,
                    mu_spoke=mu_b.cpu().numpy().astype(np.float32),
                    sigma_spoke=float(sigma_b),
                    W_spoke_to_hub=w_s2h.cpu().numpy().astype(np.float32),
                    W_hub_to_spoke=w_h2s.cpu().numpy().astype(np.float32),
                    fit_time_s=round(dt, 4),
                )
                band_maps.append(bm)
                _log(
                    f"[Phase 0 Star-Ridge:{label}] Band {b + 1}/{num_bands} layers={grp} ({g_dim}d<->{band_dim}d) "
                    f"CUDA fit={dt:.2f}s sigma={sigma_b:.3f} read_out_scale={bm.read_mlp_out_scale:.4f}"
                )
                del xb, zb, mu_b, xbc, cov_x, eye_x, rhs_x2z, w_s2h, cov_z, rhs_z2x, w_h2s
                off += g_dim
            del eye_z
        torch.cuda.empty_cache()
    else:
        eye_z_np = np.eye(int(band_dim), dtype=np.float64)
        eye_n_np = np.eye(n, dtype=np.float64)
        for b, (grp, g_dim) in enumerate(zip(groups, group_dims)):
            tb0 = time.perf_counter()
            xb_np = np.asarray(x_2d[:, off : off + g_dim], dtype=np.float64)
            zb_np = np.asarray(z_3d[:, b, :], dtype=np.float64)
            mu_b_np = np.mean(xb_np, axis=0)
            xbc_np = xb_np - mu_b_np[None, :]
            sigma_b = max(float(np.linalg.norm(xbc_np, ord="fro") / math.sqrt(float(n))), 1e-8)

            alpha_x = max(float(ridge_reg) * (sigma_b * sigma_b / float(g_dim)), 1e-8)
            if n < g_dim:
                # Exact Woodbury push-through identity: (X^T X/n + aI)^{-1} X^T Z/n = X^T (X X^T/n + aI)^{-1} Z/n
                gram_x = (xbc_np @ xbc_np.T) / float(n)
                gram_x = 0.5 * (gram_x + gram_x.T)
                w_s2h = xbc_np.T @ np.linalg.solve(gram_x + alpha_x * eye_n_np, zb_np / float(n))
            else:
                cov_x = (xbc_np.T @ xbc_np) / float(n)
                cov_x = 0.5 * (cov_x + cov_x.T)
                w_s2h = np.linalg.solve(cov_x + alpha_x * np.eye(g_dim, dtype=np.float64), (xbc_np.T @ zb_np) / float(n))

            mean_diag_z = max(float(np.sum(zb_np * zb_np) / float(n * int(band_dim))), 1e-8)
            alpha_z = max(float(ridge_reg) * mean_diag_z, 1e-8)
            if n < int(band_dim):
                gram_z = (zb_np @ zb_np.T) / float(n)
                gram_z = 0.5 * (gram_z + gram_z.T)
                w_h2s = zb_np.T @ np.linalg.solve(gram_z + alpha_z * eye_n_np, xbc_np / float(n))
            else:
                cov_z = (zb_np.T @ zb_np) / float(n)
                cov_z = 0.5 * (cov_z + cov_z.T)
                w_h2s = np.linalg.solve(cov_z + alpha_z * eye_z_np, (zb_np.T @ xbc_np) / float(n))

            dt = time.perf_counter() - tb0
            bm = StarBandRidgeMap(
                band_idx=b,
                layers=grp,
                g_dim=g_dim,
                band_dim=int(band_dim),
                n_samples=n,
                mu_spoke=mu_b_np.astype(np.float32),
                sigma_spoke=float(sigma_b),
                W_spoke_to_hub=w_s2h.astype(np.float32),
                W_hub_to_spoke=w_h2s.astype(np.float32),
                fit_time_s=round(dt, 4),
            )
            band_maps.append(bm)
            _log(
                f"[Phase 0 Star-Ridge:{label}] Band {b + 1}/{num_bands} layers={grp} ({g_dim}d<->{band_dim}d) "
                f"CPU fit={dt:.2f}s sigma={sigma_b:.3f} read_out_scale={bm.read_mlp_out_scale:.4f}"
            )
            off += g_dim

    return StarHubRidgeFitResult(
        num_bands=num_bands,
        band_dim=int(band_dim),
        layer_groups=groups,
        n_samples=n,
        band_maps=tuple(band_maps),
    )


# ---------------------------------------------------------------------------
# 2. Lazy-Torch Spoke Classes (100% Checkpoint-Compatible with v2.4.3b)
# ---------------------------------------------------------------------------


def compute_module_weights_sha256(module: Any) -> str:
    """Deterministic SHA-256 across all state_dict buffers & parameters (float32 normalized)."""
    h = hashlib.sha256()
    for k in sorted(module.state_dict().keys()):
        t = module.state_dict()[k].detach().cpu()
        arr = t.float().numpy() if t.is_floating_point() else t.numpy()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def build_scale_normalized_rms_adamw(
    spoke: Any,
    cfg: V244bStarConfig,
) -> tuple[Any, list[float]]:
    """Construct AdamW with per-matrix RMS-scaled LR (`weight_decay=0.0`) on `pls_base`."""
    import torch

    res_params = spoke.residual_parameters()
    base_params = spoke.pls_base_parameters()
    param_groups: list[dict[str, Any]] = [
        {
            "params": res_params,
            "lr": cfg.stage1_bf16_lr,
            "weight_decay": cfg.weight_decay,
            "group_kind": "residual",
        }
    ]
    w_rms_vals: list[float] = []
    for p in base_params:
        w_rms = max(float(p.detach().float().pow(2).mean().sqrt().item()), 1e-4)
        w_rms_vals.append(w_rms)
        param_groups.append(
            {
                "params": [p],
                "lr": cfg.pls_base_rel_lr_bf16 * w_rms,
                "weight_decay": 0.0,
                "group_kind": "pls_base",
                "w_rms": w_rms,
            }
        )
    opt = torch.optim.AdamW(param_groups)
    return opt, w_rms_vals


def _build_star_spoke_classes():
    """Construct `PLSResidualSpoke` (E4B anchor) & `GroupedBandPLSResidualSpoke` (Inkling/Qwen3)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from kvhawk.light.mlp_spoke import unit_sphere_3bit_ste

    class _RMSNormF32(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-12) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * rms) * self.weight

    class _ClampedZeroInitResidualMLP(nn.Module):
        """`RMSNorm -> fc1 -> SiLU -> clamped(fc2) * out_scale`, zero-init at step 0."""

        def __init__(
            self,
            d_in: int,
            d_out: int,
            hidden_dim: int = 384,
            fc2_clamp: float = 0.05,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.fc2_clamp = float(fc2_clamp)
            self.norm = _RMSNormF32(d_in, eps=1e-12)
            self.fc1 = nn.Linear(d_in, hidden_dim, bias=True, dtype=torch.float32)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(hidden_dim, d_out, bias=True, dtype=torch.float32)
            self.register_buffer("out_scale", torch.tensor(float(out_scale), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.fc1(self.norm(x.float())))
            w2 = self.fc2.weight.clamp(-self.fc2_clamp, self.fc2_clamp)
            b2 = self.fc2.bias.clamp(-self.fc2_clamp, self.fc2_clamp)
            return F.linear(h, w2, b2) * self.out_scale

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            self.fc2.weight.clamp_(-self.fc2_clamp, self.fc2_clamp)
            self.fc2.bias.clamp_(-self.fc2_clamp, self.fc2_clamp)

    class PLSResidualSpoke(nn.Module):
        """Full-hub Cross-Covariance PLS spoke (loads frozen `v243b_e4b_{bf16,qat3bit}.pt`)."""

        def __init__(
            self,
            *,
            family: str,
            model_id: str,
            layers: Sequence[int],
            n_kv: int,
            d_head: int,
            num_bands: int = HUB_NUM_BANDS,
            c_heads: int = CANONICAL_NUM_HEADS,
            c_dim: int = CANONICAL_HEAD_DIM,
            hidden_dim: int = 384,
            fc2_clamp: float = 0.05,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.family = str(family)
            self.model_id = str(model_id)
            self.layers = tuple(int(x) for x in layers)
            self.n_kv = int(n_kv)
            self.d_head = int(d_head)
            self.flat_dim = len(self.layers) * self.n_kv * self.d_head
            self.num_bands = int(num_bands)
            self.c_heads = int(c_heads)
            self.c_dim = int(c_dim)
            self.hub_dim = self.num_bands * self.c_heads * self.c_dim
            self.hidden_dim = int(hidden_dim)
            self.fc2_clamp = float(fc2_clamp)
            self.out_scale = float(out_scale)

            for kv in ("k", "v"):
                self.register_buffer(f"mu_{kv}", torch.zeros(self.flat_dim, dtype=torch.float32))
                wr = nn.Linear(self.flat_dim, self.hub_dim, bias=False, dtype=torch.float32)
                rd = nn.Linear(self.hub_dim, self.flat_dim, bias=False, dtype=torch.float32)
                nn.init.zeros_(wr.weight)
                nn.init.zeros_(rd.weight)
                setattr(self, f"pls_write_{kv}", wr)
                setattr(self, f"pls_read_{kv}", rd)
                setattr(
                    self,
                    f"write_mlp_{kv}",
                    _ClampedZeroInitResidualMLP(
                        self.flat_dim,
                        self.hub_dim,
                        hidden_dim=self.hidden_dim,
                        fc2_clamp=self.fc2_clamp,
                        out_scale=self.out_scale,
                    ),
                )
                setattr(
                    self,
                    f"read_mlp_{kv}",
                    _ClampedZeroInitResidualMLP(
                        self.hub_dim,
                        self.flat_dim,
                        hidden_dim=self.hidden_dim,
                        fc2_clamp=self.fc2_clamp,
                        out_scale=self.out_scale,
                    ),
                )

        def config_dict(self) -> dict[str, Any]:
            return {
                "schema": "kvhawk.v243b_pls_spoke/v1",
                "spoke_kind": "full_pls_residual",
                "family": self.family,
                "model_id": self.model_id,
                "layers": list(self.layers),
                "n_kv": self.n_kv,
                "d_head": self.d_head,
                "num_bands": self.num_bands,
                "c_heads": self.c_heads,
                "c_dim": self.c_dim,
                "hidden_dim": self.hidden_dim,
                "fc2_clamp": self.fc2_clamp,
                "out_scale": self.out_scale,
            }

        def export_checkpoint(self, *, step: int, precision: str) -> dict[str, Any]:
            for kv in ("k", "v"):
                getattr(self, f"write_mlp_{kv}").clamp_fc2_()
                getattr(self, f"read_mlp_{kv}").clamp_fc2_()
            n_params = sum(int(p.numel()) for p in self.parameters())
            sd = {
                k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.state_dict().items()
            }
            return {
                "schema": "kvhawk.v243b_pls_spoke_ckpt/v1",
                "step": int(step),
                "precision": str(precision),
                "config": self.config_dict(),
                "param_counts": {
                    "total_params": n_params,
                    "total_fp16_mb": round(n_params * 2 / (1024.0 ** 2), 3),
                },
                "state_dict": sd,
            }

        @classmethod
        def from_checkpoint(cls, ckpt: dict[str, Any]) -> "PLSResidualSpoke":
            cfg = ckpt["config"]
            sp = cls(
                family=cfg["family"],
                model_id=cfg["model_id"],
                layers=cfg["layers"],
                n_kv=cfg["n_kv"],
                d_head=cfg["d_head"],
                num_bands=cfg["num_bands"],
                c_heads=cfg["c_heads"],
                c_dim=cfg["c_dim"],
                hidden_dim=cfg["hidden_dim"],
                fc2_clamp=cfg["fc2_clamp"],
                out_scale=cfg["out_scale"],
            )
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
            sp.load_state_dict(sd, strict=True)
            return sp

        def write_to_canonical(
            self,
            kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
            *,
            quantize_3bit_ste: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            xk = torch.cat(
                [kv_by_layer[li][0].float().reshape(kv_by_layer[li][0].shape[0], -1) for li in self.layers],
                dim=-1,
            )
            xv = torch.cat(
                [kv_by_layer[li][1].float().reshape(kv_by_layer[li][1].shape[0], -1) for li in self.layers],
                dim=-1,
            )
            s_len = int(xk.shape[0])
            xc_k = xk - self.mu_k[None, :]
            xc_v = xv - self.mu_v[None, :]
            zk_flat = self.pls_write_k(xc_k) + self.write_mlp_k(xc_k)
            zv_flat = self.pls_write_v(xc_v) + self.write_mlp_v(xc_v)
            zk = zk_flat.reshape(s_len, self.num_bands, self.c_heads, self.c_dim).permute(1, 0, 2, 3).contiguous()
            zv = zv_flat.reshape(s_len, self.num_bands, self.c_heads, self.c_dim).permute(1, 0, 2, 3).contiguous()
            if quantize_3bit_ste:
                zk = unit_sphere_3bit_ste(zk)
                zv = unit_sphere_3bit_ste(zv)
            return zk, zv

        def read_from_canonical(
            self,
            canonical_kv: tuple[torch.Tensor, torch.Tensor] | dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            if isinstance(canonical_kv, dict):
                zk = torch.stack([canonical_kv[b][0].float() for b in range(self.num_bands)], dim=0)
                zv = torch.stack([canonical_kv[b][1].float() for b in range(self.num_bands)], dim=0)
            else:
                zk, zv = canonical_kv
                zk, zv = zk.float(), zv.float()

            s_len = int(zk.shape[1])
            zk_flat = zk.permute(1, 0, 2, 3).reshape(s_len, self.hub_dim)
            zv_flat = zv.permute(1, 0, 2, 3).reshape(s_len, self.hub_dim)

            xk_rec = (self.pls_read_k(zk_flat) + self.read_mlp_k(zk_flat) + self.mu_k[None, :]).reshape(
                s_len, len(self.layers), self.n_kv, self.d_head
            )
            xv_rec = (self.pls_read_v(zv_flat) + self.read_mlp_v(zv_flat) + self.mu_v[None, :]).reshape(
                s_len, len(self.layers), self.n_kv, self.d_head
            )
            return {li: (xk_rec[:, i], xv_rec[:, i]) for i, li in enumerate(self.layers)}

    class GroupedBandPLSResidualSpoke(nn.Module):
        """6-band grouped spoke compatible with both Inkling Star (`6 bands`) & frozen `v243b_qwen3`."""

        def __init__(
            self,
            *,
            family: str,
            model_id: str,
            layer_groups: Sequence[Sequence[int]],
            n_kv: int,
            d_head: int,
            c_heads: int = CANONICAL_NUM_HEADS,
            c_dim: int = CANONICAL_HEAD_DIM,
            hidden_dim: int = 160,
            fc2_clamp: float = 0.05,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.family = str(family)
            self.model_id = str(model_id)
            self.layer_groups = tuple(tuple(int(x) for x in g) for g in layer_groups)
            self.layers = tuple(li for g in self.layer_groups for li in g)
            self.n_kv = int(n_kv)
            self.d_head = int(d_head)
            self.num_bands = len(self.layer_groups)
            self.c_heads = int(c_heads)
            self.c_dim = int(c_dim)
            self.band_dim = self.c_heads * self.c_dim
            self.hub_dim = self.num_bands * self.band_dim
            self.hidden_dim = int(hidden_dim)
            self.fc2_clamp = float(fc2_clamp)
            self.out_scale = float(out_scale)
            self.group_dims = tuple(len(g) * self.n_kv * self.d_head for g in self.layer_groups)

            for kv in ("k", "v"):
                wr_list = nn.ModuleList()
                rd_list = nn.ModuleList()
                wmlp_list = nn.ModuleList()
                rmlp_list = nn.ModuleList()
                for b, g_dim in enumerate(self.group_dims):
                    self.register_buffer(f"mu_{kv}_{b}", torch.zeros(g_dim, dtype=torch.float32))
                    wr = nn.Linear(g_dim, self.band_dim, bias=False, dtype=torch.float32)
                    rd = nn.Linear(self.band_dim, g_dim, bias=False, dtype=torch.float32)
                    nn.init.zeros_(wr.weight)
                    nn.init.zeros_(rd.weight)
                    wr_list.append(wr)
                    rd_list.append(rd)
                    wmlp_list.append(
                        _ClampedZeroInitResidualMLP(
                            g_dim,
                            self.band_dim,
                            hidden_dim=self.hidden_dim,
                            fc2_clamp=self.fc2_clamp,
                            out_scale=self.out_scale,
                        )
                    )
                    rmlp_list.append(
                        _ClampedZeroInitResidualMLP(
                            self.band_dim,
                            g_dim,
                            hidden_dim=self.hidden_dim,
                            fc2_clamp=self.fc2_clamp,
                            out_scale=self.out_scale,
                        )
                    )
                setattr(self, f"pls_write_{kv}", wr_list)
                setattr(self, f"pls_read_{kv}", rd_list)
                setattr(self, f"write_mlp_{kv}", wmlp_list)
                setattr(self, f"read_mlp_{kv}", rmlp_list)

        @torch.no_grad()
        def init_from_star_ridge_fit(
            self,
            *,
            ridge_k: StarHubRidgeFitResult,
            ridge_v: StarHubRidgeFitResult,
        ) -> None:
            """Initialize per-band linear maps & scale-normalized `out_scale` from Phase 0 ridge fit."""
            for kv, fit in (("k", ridge_k), ("v", ridge_v)):
                assert len(fit.band_maps) == self.num_bands
                wr_list = getattr(self, f"pls_write_{kv}")
                rd_list = getattr(self, f"pls_read_{kv}")
                wmlp_list = getattr(self, f"write_mlp_{kv}")
                rmlp_list = getattr(self, f"read_mlp_{kv}")
                for b, bm in enumerate(fit.band_maps):
                    g_dim = self.group_dims[b]
                    assert bm.W_spoke_to_hub.shape == (g_dim, self.band_dim)
                    assert bm.W_hub_to_spoke.shape == (self.band_dim, g_dim)
                    getattr(self, f"mu_{kv}_{b}").copy_(torch.from_numpy(bm.mu_spoke.astype(np.float32)))
                    wr_list[b].weight.copy_(torch.from_numpy(bm.W_spoke_to_hub.T.astype(np.float32)))
                    rd_list[b].weight.copy_(torch.from_numpy(bm.W_hub_to_spoke.T.astype(np.float32)))
                    # Scale read_mlp output to 2.0 * (sigma_b / sqrt(g_dim)); write_mlp stays at 1.0x hub scale.
                    coord_rms_b = max(float(bm.sigma_spoke) / math.sqrt(float(g_dim)), 1e-3)
                    rmlp_list[b].out_scale.fill_(2.0 * coord_rms_b * self.out_scale)
                    wmlp_list[b].out_scale.fill_(self.out_scale)
                    nn.init.zeros_(wmlp_list[b].fc2.weight)
                    nn.init.zeros_(wmlp_list[b].fc2.bias)
                    nn.init.zeros_(rmlp_list[b].fc2.weight)
                    nn.init.zeros_(rmlp_list[b].fc2.bias)

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            for kv in ("k", "v"):
                for m in getattr(self, f"write_mlp_{kv}"):
                    m.clamp_fc2_()
                for m in getattr(self, f"read_mlp_{kv}"):
                    m.clamp_fc2_()

        def pls_base_parameters(self) -> list[nn.Parameter]:
            params: list[nn.Parameter] = []
            for kv in ("k", "v"):
                params.extend(getattr(self, f"pls_write_{kv}").parameters())
                params.extend(getattr(self, f"pls_read_{kv}").parameters())
            return params

        def residual_parameters(self) -> list[nn.Parameter]:
            params: list[nn.Parameter] = []
            for kv in ("k", "v"):
                params.extend(getattr(self, f"write_mlp_{kv}").parameters())
                params.extend(getattr(self, f"read_mlp_{kv}").parameters())
            return params

        def config_dict(self) -> dict[str, Any]:
            return {
                "schema": "kvhawk.v244b_star_spoke/v1",
                "spoke_kind": "grouped_band_pls_residual",
                "family": self.family,
                "model_id": self.model_id,
                "layer_groups": [list(g) for g in self.layer_groups],
                "n_kv": self.n_kv,
                "d_head": self.d_head,
                "c_heads": self.c_heads,
                "c_dim": self.c_dim,
                "hidden_dim": self.hidden_dim,
                "fc2_clamp": self.fc2_clamp,
                "out_scale": self.out_scale,
            }

        def export_checkpoint(self, *, step: int, precision: str) -> dict[str, Any]:
            self.clamp_fc2_()
            n_params = sum(int(p.numel()) for p in self.parameters())
            sd = {
                k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.state_dict().items()
            }
            return {
                "schema": "kvhawk.v244b_star_spoke_ckpt/v1",
                "step": int(step),
                "precision": str(precision),
                "config": self.config_dict(),
                "param_counts": {
                    "total_params": n_params,
                    "total_fp16_mb": round(n_params * 2 / (1024.0 ** 2), 3),
                },
                "state_dict": sd,
            }

        @classmethod
        def from_checkpoint(cls, ckpt: dict[str, Any]) -> "GroupedBandPLSResidualSpoke":
            cfg = ckpt["config"]
            sp = cls(
                family=cfg["family"],
                model_id=cfg["model_id"],
                layer_groups=cfg["layer_groups"],
                n_kv=cfg["n_kv"],
                d_head=cfg["d_head"],
                c_heads=cfg["c_heads"],
                c_dim=cfg["c_dim"],
                hidden_dim=cfg["hidden_dim"],
                fc2_clamp=cfg["fc2_clamp"],
                out_scale=cfg["out_scale"],
            )
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
            sp.load_state_dict(sd, strict=True)
            return sp

        def write_to_canonical(
            self,
            kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
            *,
            quantize_3bit_ste: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            zk_bands: list[torch.Tensor] = []
            zv_bands: list[torch.Tensor] = []
            for b, grp in enumerate(self.layer_groups):
                s_len = int(kv_by_layer[grp[0]][0].shape[0])
                xk_b = torch.cat([kv_by_layer[li][0].float().reshape(s_len, -1) for li in grp], dim=-1)
                xv_b = torch.cat([kv_by_layer[li][1].float().reshape(s_len, -1) for li in grp], dim=-1)
                xck = xk_b - getattr(self, f"mu_k_{b}")[None, :]
                xcv = xv_b - getattr(self, f"mu_v_{b}")[None, :]
                zk_b = self.pls_write_k[b](xck) + self.write_mlp_k[b](xck)
                zv_b = self.pls_write_v[b](xcv) + self.write_mlp_v[b](xcv)
                zk_bands.append(zk_b.reshape(s_len, self.c_heads, self.c_dim))
                zv_bands.append(zv_b.reshape(s_len, self.c_heads, self.c_dim))
            zk = torch.stack(zk_bands, dim=0).contiguous()
            zv = torch.stack(zv_bands, dim=0).contiguous()
            if quantize_3bit_ste:
                zk = unit_sphere_3bit_ste(zk)
                zv = unit_sphere_3bit_ste(zv)
            return zk, zv

        def read_from_canonical(
            self,
            canonical_kv: tuple[torch.Tensor, torch.Tensor] | dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            if isinstance(canonical_kv, dict):
                zk = torch.stack([canonical_kv[b][0].float() for b in range(self.num_bands)], dim=0)
                zv = torch.stack([canonical_kv[b][1].float() for b in range(self.num_bands)], dim=0)
            else:
                zk, zv = canonical_kv
                zk, zv = zk.float(), zv.float()

            s_len = int(zk.shape[1])
            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for b, grp in enumerate(self.layer_groups):
                zk_b = zk[b].reshape(s_len, self.band_dim)
                zv_b = zv[b].reshape(s_len, self.band_dim)
                xk_rec = (
                    self.pls_read_k[b](zk_b) + self.read_mlp_k[b](zk_b) + getattr(self, f"mu_k_{b}")[None, :]
                ).reshape(s_len, len(grp), self.n_kv, self.d_head)
                xv_rec = (
                    self.pls_read_v[b](zv_b) + self.read_mlp_v[b](zv_b) + getattr(self, f"mu_v_{b}")[None, :]
                ).reshape(s_len, len(grp), self.n_kv, self.d_head)
                for idx_in_g, li in enumerate(grp):
                    out[li] = (xk_rec[:, idx_in_g], xv_rec[:, idx_in_g])
            return out

    return PLSResidualSpoke, GroupedBandPLSResidualSpoke


# ---------------------------------------------------------------------------
# 3. E4B Memory Helpers & Qwen3-8B Zero-Shot Eval Loaders / Mounters
# ---------------------------------------------------------------------------


def _offload_e4b_multimodal_to_cpu(e4b_model: Any) -> float:
    """Move unused E4B vision/audio towers to CPU (~0.89 GiB VRAM saved)."""
    import torch

    freed_bytes = 0
    root_m = getattr(e4b_model, "model", e4b_model)
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        sub = getattr(root_m, attr, None)
        if sub is not None:
            freed_bytes += sum(p.numel() * p.element_size() for p in sub.parameters())
            sub.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return round(freed_bytes / (1024.0 ** 3), 3)


def _chunked_lm_head_weighted_kl(
    hidden_states: Any,
    lm_head: Any,
    oracle_logits: Any,
    token_weights: Any,
    *,
    softcap: float | None = None,
    chunk_size: int = 32,
) -> Any:
    """Compute exact weighted KL via 32-tok checkpointed `lm_head` to cap 262K-vocab VRAM."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    t_len = int(hidden_states.shape[0])
    w = token_weights.detach().float().to(device=hidden_states.device)
    w_denom = w.sum().clamp_min(1.0)

    def _chunk_kl(h_c: torch.Tensor, ora_c: torch.Tensor, w_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        if softcap is not None:
            logits_c = torch.tanh(logits_c / float(softcap)) * float(softcap)
        log_p_s = F.log_softmax(logits_c, dim=-1)
        log_p_o = F.log_softmax(ora_c.detach().float(), dim=-1)
        kl_tok = (log_p_o.exp() * (log_p_o - log_p_s)).sum(dim=-1)
        return (kl_tok * w_c).sum()

    acc = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
    for s0 in range(0, t_len, chunk_size):
        s1 = min(t_len, s0 + chunk_size)
        if hidden_states.requires_grad:
            acc = acc + checkpoint(
                _chunk_kl,
                hidden_states[s0:s1],
                oracle_logits[s0:s1],
                w[s0:s1],
                use_reentrant=False,
            )
        else:
            acc = acc + _chunk_kl(hidden_states[s0:s1], oracle_logits[s0:s1], w[s0:s1])
    return acc / w_denom


def _extract_e4b_prerope_kv_no_logits(
    e4b_model: Any,
    global_layers: tuple[int, ...],
    input_ids: Any,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float]:
    """Memory-lean Pre-RoPE E4B Global KV extraction bypassing full-sequence `lm_head` logits."""
    import torch
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _apply_proportional_rope_np,
        _get_text_model,
    )

    e4b_base = getattr(e4b_model, "model", e4b_model)
    tm = _get_text_model(e4b_model)
    tc = tm.config
    dev = input_ids.device
    s_len = int(input_ids.shape[1])

    cache = DynamicCache(config=tc)
    with torch.inference_mode():
        out = e4b_base(input_ids=input_ids, past_key_values=cache, use_cache=True)
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=next(tm.parameters()).dtype, device=dev)
        pos_ids = torch.arange(0, s_len, dtype=torch.long, device=dev).unsqueeze(0)
        cos, sin = tm.rotary_emb(dummy_h, pos_ids, "full_attention")
        cos_np = cos[0].detach().float().cpu().numpy()
        sin_np = sin[0].detach().float().cpu().numpy()

    rot_mask = np.abs(sin_np[min(1, s_len - 1), : cos_np.shape[-1] // 2]) > 1e-7
    rotary_pairs = int(np.sum(rot_mask))
    rope_parity_err = 0.0

    prerope: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for li in global_layers:
        layer_cache = out.past_key_values.layers[li]
        k_post = layer_cache.keys[0].detach().float().permute(1, 0, 2).cpu().numpy()
        v_val = layer_cache.values[0].detach().float().permute(1, 0, 2).cpu().numpy()
        k_pre = _apply_proportional_rope_np(k_post, cos_np, sin_np, sign=-1.0)
        if li == global_layers[0] and rotary_pairs > 0:
            k_re = _apply_proportional_rope_np(k_pre, cos_np, sin_np, sign=+1.0)
            rope_parity_err = float(np.max(np.abs(k_re - k_post)))
        prerope[li] = (k_pre.astype(np.float16), v_val.astype(np.float16))

    del out, cache
    return prerope, rope_parity_err


def _format_qwen3_prefix_query(
    q3_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    sentinel = "__KVHAWK_V244B_QWEN3_SPLIT__"
    full_str = q3_tok.apply_chat_template(
        [{"role": "user", "content": prefix_text + sentinel + query_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    sp = full_str.index(sentinel)
    prefix_str = full_str[:sp]
    query_str = full_str[sp + len(sentinel) :]
    assert prefix_str.endswith(prefix_text), "Qwen3 template must end with prefix_text"
    hdr_str = prefix_str[: len(prefix_str) - len(prefix_text)]
    p_ids, hdr_len, body_bspans = _extract_body_byte_spans(q3_tok, hdr_str, prefix_text)
    q_ids = q3_tok.encode(query_str, add_special_tokens=False)
    return p_ids, hdr_len, body_bspans, q_ids


def _build_qwen3_turn2_ids(q3_tok: Any, turn2_query: str) -> list[int]:
    sentinel = "__KVHAWK_V244B_T2_A1__"
    rendered = q3_tok.apply_chat_template(
        [
            {"role": "user", "content": "__T1__"},
            {"role": "assistant", "content": sentinel},
            {"role": "user", "content": turn2_query},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    idx = rendered.index(sentinel)
    t2_str = rendered[idx + len(sentinel) :]
    return q3_tok.encode(t2_str, add_special_tokens=False)


def load_qwen3_bf16(model_id: str, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _log(f"Loading PURE BF16 {model_id} onto {device} (Phase 2b Zero-Shot Eval ONLY)...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_zero_deltanet_layers(model, model_id)
    tc = getattr(model, "model", model).config
    assert int(tc.num_hidden_layers) == QWEN3_NUM_LAYERS
    assert int(tc.num_key_value_heads) == QWEN3_NUM_KV_HEADS
    assert int(tc.head_dim) == QWEN3_HEAD_DIM
    vram_gib = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3) if torch.cuda.is_available() else 0.0
    meta = {
        "model_id": model_id,
        "num_hidden_layers": int(tc.num_hidden_layers),
        "num_attention_heads": int(tc.num_attention_heads),
        "num_key_value_heads": int(tc.num_key_value_heads),
        "head_dim": int(tc.head_dim),
        "deltanet_layers": 0,
        "load_time_s": round(time.perf_counter() - t0, 2),
        "vram_allocated_gib": vram_gib,
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tok, meta


def _capture_qwen3_static_header_kv(
    q3_model: Any,
    q3_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    import torch
    from transformers.cache_utils import DynamicCache

    sentinel = "__KVHAWK_Q3_HDR__"
    s = q3_tok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    hdr_str = s[: s.index(sentinel)]
    hdr_ids = q3_tok.encode(hdr_str, add_special_tokens=False)
    tc = getattr(q3_model, "model", q3_model).config
    with torch.no_grad():
        inp = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        out = q3_model.model(input_ids=inp, past_key_values=DynamicCache(config=tc), use_cache=True)
        c_out = out.past_key_values
        hdr_kv = {
            li: (c_out.layers[li].keys.detach().clone(), c_out.layers[li].values.detach().clone())
            for li in QWEN3_LAYERS
        }
    return hdr_ids, hdr_kv


def _extract_qwen3_prerope_kv_single(
    q3_model: Any,
    input_ids: Any,
) -> tuple[dict[int, tuple[Any, Any]], float]:
    """Extract exact Pre-RoPE K `(S, 8, 128)` & V `(S, 8, 128)` across all 36 Qwen3 layers."""
    import torch
    from transformers.cache_utils import DynamicCache

    tm = getattr(q3_model, "model", q3_model)
    tc = tm.config
    dev = input_ids.device
    s_len = int(input_ids.shape[1])

    with torch.no_grad():
        out = tm(input_ids=input_ids, past_key_values=DynamicCache(config=tc), use_cache=True)
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=torch.float32, device=dev)
        pos_ids = torch.arange(0, s_len, dtype=torch.long, device=dev).unsqueeze(0)
        cos, sin = tm.rotary_emb(dummy_h, pos_ids)
        cos_f, sin_f = cos[0].float(), sin[0].float()

        prerope: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        max_inv_err = 0.0
        for li in QWEN3_LAYERS:
            ly = out.past_key_values.layers[li]
            k_post = ly.keys[0].detach().permute(1, 0, 2).float()
            v_val = ly.values[0].detach().permute(1, 0, 2).float()
            k_pre = apply_rotary_pos_emb_torch(k_post, cos_f, sin_f, sign=-1.0)
            if li in (0, QWEN3_NUM_LAYERS - 1):
                k_re = apply_rotary_pos_emb_torch(k_pre, cos_f, sin_f, sign=+1.0)
                max_inv_err = max(max_inv_err, float((k_re - k_post).abs().max().item()))
            prerope[li] = (k_pre.cpu(), v_val.cpu())
        del out
    return prerope, max_inv_err


def _mount_qwen3_spliced_cache(
    *,
    q3_tc: Any,
    seam_cache: Any,
    transferred_kv: dict[int, tuple[Any, Any]] | None,
    hdr_kv: dict[int, tuple[Any, Any]] | None,
    cos_body: Any | None,
    sin_body: Any | None,
    model_dtype: Any,
    device: Any,
) -> Any:
    """Build exact `DynamicCache` `[hdr | TargetRoPE(transferred_body) | seam]` across all 36 Qwen3 layers."""
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=q3_tc)
    for li in QWEN3_LAYERS:
        sl = seam_cache.layers[li]
        sk = sl.keys.detach().to(device=device, dtype=model_dtype)
        sv = sl.values.detach().to(device=device, dtype=model_dtype)
        if transferred_kv is not None:
            assert cos_body is not None and sin_body is not None
            kh, vh = transferred_kv[li]
            if not isinstance(kh, torch.Tensor):
                kh = torch.from_numpy(np.asarray(kh, dtype=np.float32)).to(device=device)
                vh = torch.from_numpy(np.asarray(vh, dtype=np.float32)).to(device=device)
            kp = apply_rotary_pos_emb_torch(kh, cos_body, sin_body, sign=+1.0)
            kb_4d = kp.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
            vb_4d = vh.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
            if hdr_kv is not None and li in hdr_kv:
                k_h, v_h = hdr_kv[li]
                k_cat = torch.cat([k_h.detach().to(device=device, dtype=model_dtype), kb_4d, sk], dim=2)
                v_cat = torch.cat([v_h.detach().to(device=device, dtype=model_dtype), vb_4d, sv], dim=2)
            else:
                k_cat = torch.cat([kb_4d, sk], dim=2)
                v_cat = torch.cat([vb_4d, sv], dim=2)
        else:
            k_cat, v_cat = sk, sv
        cache.update(k_cat.contiguous(), v_cat.contiguous(), li)
    return cache


def _project_e4b_flat_to_frozen_anchor_hub(
    e4b_spoke: Any,
    x_e4b_k: np.ndarray,
    x_e4b_v: np.ndarray,
    device: Any,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Run FROZEN `e4b_spoke.write_to_canonical` in chunks -> `(N, 6, 512)` anchor coordinates."""
    import torch

    e4b_spoke.eval()
    n = int(x_e4b_k.shape[0])
    num_bands = int(e4b_spoke.num_bands)
    band_dim = int(e4b_spoke.c_heads * e4b_spoke.c_dim)
    zk_out = np.empty((n, num_bands, band_dim), dtype=np.float32)
    zv_out = np.empty((n, num_bands, band_dim), dtype=np.float32)

    with torch.no_grad():
        for s0 in range(0, n, chunk_size):
            s1 = min(n, s0 + chunk_size)
            xk_c = torch.from_numpy(np.ascontiguousarray(x_e4b_k[s0:s1], dtype=np.float32)).to(device)
            xv_c = torch.from_numpy(np.ascontiguousarray(x_e4b_v[s0:s1], dtype=np.float32)).to(device)
            kv_dict = {}
            off = 0
            ldim = int(e4b_spoke.n_kv * e4b_spoke.d_head)
            for li in e4b_spoke.layers:
                kv_dict[li] = (
                    xk_c[:, off : off + ldim].reshape(s1 - s0, e4b_spoke.n_kv, e4b_spoke.d_head),
                    xv_c[:, off : off + ldim].reshape(s1 - s0, e4b_spoke.n_kv, e4b_spoke.d_head),
                )
                off += ldim
            zk, zv = e4b_spoke.write_to_canonical(kv_dict, quantize_3bit_ste=False)
            zk_out[s0:s1] = zk.permute(1, 0, 2, 3).reshape(s1 - s0, num_bands, band_dim).cpu().numpy()
            zv_out[s0:s1] = zv.permute(1, 0, 2, 3).reshape(s1 - s0, num_bands, band_dim).cpu().numpy()
    return zk_out, zv_out


def _reconstruct_e4b_flat_from_frozen_anchor_hub(
    e4b_spoke: Any,
    z_k: np.ndarray,
    z_v: np.ndarray,
    device: Any,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Run FROZEN `e4b_spoke.read_from_canonical` in chunks -> `(N, 4096)` E4B KV."""
    import torch

    e4b_spoke.eval()
    n = int(z_k.shape[0])
    num_bands = int(e4b_spoke.num_bands)
    c_h, c_d = int(e4b_spoke.c_heads), int(e4b_spoke.c_dim)
    flat_dim = int(e4b_spoke.flat_dim)
    xk_out = np.empty((n, flat_dim), dtype=np.float32)
    xv_out = np.empty((n, flat_dim), dtype=np.float32)

    with torch.no_grad():
        for s0 in range(0, n, chunk_size):
            s1 = min(n, s0 + chunk_size)
            zk_t = (
                torch.from_numpy(np.ascontiguousarray(z_k[s0:s1], dtype=np.float32))
                .reshape(s1 - s0, num_bands, c_h, c_d)
                .permute(1, 0, 2, 3)
                .to(device)
            )
            zv_t = (
                torch.from_numpy(np.ascontiguousarray(z_v[s0:s1], dtype=np.float32))
                .reshape(s1 - s0, num_bands, c_h, c_d)
                .permute(1, 0, 2, 3)
                .to(device)
            )
            rec = e4b_spoke.read_from_canonical((zk_t, zv_t))
            xk_out[s0:s1] = (
                torch.cat([rec[li][0].reshape(s1 - s0, -1) for li in e4b_spoke.layers], dim=-1).cpu().numpy()
            )
            xv_out[s0:s1] = (
                torch.cat([rec[li][1].reshape(s1 - s0, -1) for li in e4b_spoke.layers], dim=-1).cpu().numpy()
            )
    return xk_out, xv_out


# ---------------------------------------------------------------------------
# 4. Unified Locked `v2.2.8-eval-rev5` Evaluator (`E4B<->Ink` + Zero-Shot `Q3<->Ink`)
# ---------------------------------------------------------------------------


def _greedy_decode_family(
    *,
    model: Any,
    tokenizer: Any,
    family: str,
    prompt_ids: list[int],
    past_key_values: Any | None,
    position_offset: int,
    swa_past_len: int | None,
    max_new_tokens: int,
    device: Any,
    model_dtype: Any,
    return_state: bool = False,
    return_gen_ids: bool = False,
) -> Any:
    """KV-cached multi-token greedy decoder across `inkling`, `e4b`, and `qwen3`."""
    import torch

    is_inkling = family == "inkling"
    is_e4b = family == "e4b"
    q_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    q_len = len(prompt_ids)
    full_past = int(position_offset)
    swa_past = full_past if swa_past_len is None else int(swa_past_len)
    need_e4b_mask = bool(is_e4b and swa_past != full_past)

    base_mod = getattr(model, "model", model)
    has_lm_head = (not is_inkling) and hasattr(model, "lm_head") and base_mod is not model

    def _build_mask(ql: int, fp: int, sp: int) -> Any:
        if is_inkling:
            return _make_inkling_hybrid_masks(ql, fp, sp, device, model_dtype)
        if need_e4b_mask:
            return _make_e4b_hybrid_mask_for_eval(ql, fp, sp, device)
        return None

    def _call_last_logits(
        inp: Any,
        *,
        mask: Any = None,
        pos: Any = None,
        cpos: Any = None,
        cache_obj: Any = None,
    ) -> tuple[Any, Any]:
        if is_inkling:
            kw: dict[str, Any] = {"input_ids": inp, "use_cache": True, "logits_to_keep": 1}
            if mask is not None:
                kw["attention_mask"] = mask
            if pos is not None:
                kw["position_ids"] = pos
            if cache_obj is not None:
                kw["cache"] = cache_obj
            out = model(**kw)
            c_ret = getattr(out, "cache", None)
            if c_ret is None:
                c_ret = getattr(out, "past_key_values", cache_obj)
            return out.logits[:, -1:, :].float(), c_ret

        if has_lm_head:
            kw = {"input_ids": inp, "use_cache": True}
            if mask is not None:
                kw["attention_mask"] = mask
            if pos is not None:
                kw["position_ids"] = pos
            if cpos is not None:
                kw["cache_position"] = cpos
            if cache_obj is not None:
                kw["past_key_values"] = cache_obj
            b_out = base_mod(**kw)
            last_h = b_out.last_hidden_state[:, -1:, :]
            lgt = _e4b_logits_from_hidden(model, last_h) if is_e4b else model.lm_head(last_h).float()
            return lgt, getattr(b_out, "past_key_values", None)

        kw = {"input_ids": inp, "use_cache": True}
        if mask is not None:
            kw["attention_mask"] = mask
        if pos is not None:
            kw["position_ids"] = pos
        if cpos is not None:
            kw["cache_position"] = cpos
        if cache_obj is not None:
            kw["past_key_values"] = cache_obj
        m_out = model(**kw)
        return m_out.logits[:, -1:, :].float(), getattr(m_out, "past_key_values", None)

    with torch.inference_mode():
        if past_key_values is not None:
            pos_ids = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device).unsqueeze(0)
            c_pos = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device)
            attn_mask = _build_mask(q_len, full_past, swa_past)
            last_logits, cur_cache = _call_last_logits(
                q_t, mask=attn_mask, pos=pos_ids, cpos=c_pos, cache_obj=past_key_values
            )
        else:
            last_logits, cur_cache = _call_last_logits(q_t)

        eos_ids: set[int] = set()
        for src_obj in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(getattr(model, "config", None), "eos_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        ):
            if src_obj is None:
                continue
            if isinstance(src_obj, (list, tuple, set)):
                eos_ids.update(int(x) for x in src_obj)
            else:
                eos_ids.add(int(src_obj))
        conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        specials = getattr(tokenizer, "all_special_tokens", None)
        if callable(conv_fn):
            for eot_tok in (
                "<end_of_turn>",
                "<turn|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<|content_model_end_sampling|>",
                "<|end_message|>",
            ):
                if specials is not None and eot_tok not in specials:
                    continue
                try:
                    tid = conv_fn(eot_tok)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eos_ids.add(int(tid))

        cur_pos = full_past + q_len
        cur_full_past = full_past + q_len
        cur_swa_past = swa_past + q_len
        gen_ids: list[int] = []
        next_tok = int(torch.argmax(last_logits[0, -1, :]).item())
        first_greedy_tok = next_tok
        budget = max(1, int(max_new_tokens))

        for step_idx in range(budget):
            if next_tok in eos_ids:
                break
            gen_ids.append(next_tok)
            cur_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n" in cur_text and cur_text.strip():
                break
            if step_idx + 1 >= budget:
                break
            nxt_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            p_id = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            c_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            step_mask = _build_mask(1, cur_full_past, cur_swa_past) if cur_cache is not None else None
            step_logits, cur_cache = _call_last_logits(
                nxt_in, mask=step_mask, pos=p_id, cpos=c_pos, cache_obj=cur_cache
            )
            next_tok = int(torch.argmax(step_logits[0, -1, :]).item())
            cur_pos += 1
            cur_full_past += 1
            cur_swa_past += 1

    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if "\n" in pred_text:
        pred_text = pred_text.split("\n", 1)[0].strip()
    cont_gen_ids = list(gen_ids) if gen_ids else [first_greedy_tok]
    if return_state and return_gen_ids:
        return pred_text, cont_gen_ids, cur_cache, cur_pos, cur_full_past, cur_swa_past
    if return_state:
        return pred_text, cur_cache, cur_pos, cur_full_past, cur_swa_past
    if return_gen_ids:
        return pred_text, cont_gen_ids
    return pred_text


def _collect_unique_eval_donor_texts(all_tasks: Sequence[tuple[str, dict[str, Any]]]) -> list[tuple[str, str]]:
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for idx, (fam, task) in enumerate(all_tasks):
        p_raw = task["prefix_text"]
        q_raw = task["turns"][0]["query_text"] if fam == "multiturn" else task["query_text"]
        if p_raw not in seen:
            seen.add(p_raw)
            out.append((p_raw, q_raw))
        if fam == "code_qa":
            p_cf, q_cf, _, _ = strict_eval.apply_counterfactual_nonce_swap(
                p_raw, q_raw, task["expected_answer"], seed=228 + idx
            )
        elif fam == "semantic_cf":
            p_cf, q_cf, _, _, _ = strict_eval.apply_semantic_counterfactual_swap(task, seed=228 + idx)
        else:
            p_cf, cf_t, _, _, _ = strict_eval.apply_multiturn_counterfactual_swap(task, seed=228 + idx)
            q_cf = cf_t[0]["query_text"]
        if p_cf not in seen:
            seen.add(p_cf)
            out.append((p_cf, q_cf))
    return out


def _precompute_donor_canonical_wire_cache(
    *,
    donor_family: str,
    donor_model: Any,
    donor_tok: Any,
    donor_spokes: dict[str, Any],
    unique_texts: Sequence[tuple[str, str]],
    device: Any,
) -> dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]]:
    """Pre-project unique eval donor prefixes into `6 x 512d` canonical hub tensors on CPU."""
    import torch
    from transformers.cache_utils import DynamicCache

    cache_out: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}
    sp_bf16 = donor_spokes["bf16"].to(device).eval()
    sp_3bit = donor_spokes["3bit"].to(device).eval()
    ink_tc = getattr(donor_model, "model", donor_model).config if donor_family == "inkling" else None

    _log(f"[Eval Wire Cache] Pre-projecting {len(unique_texts)} unique {donor_family} donor prefixes...")
    t0 = time.perf_counter()
    with torch.inference_mode():
        for p_u, q_u in unique_texts:
            if donor_family == "e4b":
                sp_ids, s_hdr, s_bsp, _ = _format_e4b_prefix_query(donor_tok, p_u, q_u)
                d_in = torch.tensor([sp_ids], dtype=torch.long, device=device)
                d_pre, _ = _extract_e4b_prerope_kv_no_logits(donor_model, E4B_GLOBAL_LAYERS, d_in)
                d_body = {
                    li: (
                        torch.from_numpy(d_pre[li][0][s_hdr:].astype(np.float32)).to(device),
                        torch.from_numpy(d_pre[li][1][s_hdr:].astype(np.float32)).to(device),
                    )
                    for li in E4B_GLOBAL_LAYERS
                }
            elif donor_family == "inkling":
                sp_ids, s_hdr, s_bsp, _ = _format_inkling_prefix_query(donor_tok, p_u, q_u)
                d_in = torch.tensor([sp_ids], dtype=torch.long, device=device)
                d_out = donor_model.model(input_ids=d_in, cache=DynamicCache(config=ink_tc), use_cache=True)
                d_c = d_out.cache
                d_body = {
                    vi: (
                        d_c.layers[vi].keys[0, :, s_hdr:, :].float().permute(1, 0, 2).to(device),
                        d_c.layers[vi].values[0, :, s_hdr:, :].float().permute(1, 0, 2).to(device),
                    )
                    for vi in INKLING_GLOBAL_VIRTUAL_LAYERS
                }
                del d_out, d_c
            elif donor_family == "qwen3":
                sp_ids, s_hdr, s_bsp, _ = _format_qwen3_prefix_query(donor_tok, p_u, q_u)
                d_in = torch.tensor([sp_ids], dtype=torch.long, device=device)
                d_pre, _ = _extract_qwen3_prerope_kv_single(donor_model, d_in)
                d_body = {
                    li: (d_pre[li][0][s_hdr:].to(device), d_pre[li][1][s_hdr:].to(device))
                    for li in QWEN3_LAYERS
                }
                del d_pre
            else:
                raise ValueError(f"Unsupported donor_family={donor_family!r}")

            bsp_norm = [(int(bs), int(be)) for bs, be in s_bsp]
            for prec, sp_mod in (("bf16", sp_bf16), ("3bit", sp_3bit)):
                ck, cv = sp_mod.write_to_canonical(d_body, quantize_3bit_ste=False)
                cache_out[(f"{donor_family}:{prec}", p_u)] = (
                    bsp_norm,
                    ck.float().cpu().numpy(),
                    cv.float().cpu().numpy(),
                )
            del d_body
    sp_bf16.cpu()
    sp_3bit.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _log(f"[Eval Wire Cache] Cached {donor_family} canonical wires ({len(cache_out)} entries) in {time.perf_counter() - t0:.1f}s")
    return cache_out


def _eval_single_direction_rev5(
    *,
    dir_name: str,
    precision_mode: str,
    donor_family: str,
    target_family: str,
    donor_model: Any | None,
    donor_tok: Any,
    donor_spokes: dict[str, Any],
    target_model: Any,
    target_tok: Any,
    target_spokes: dict[str, Any],
    target_hdr_kv: dict[int, tuple[Any, Any]],
    e4b_adapter: Any | None,
    all_tasks: Sequence[tuple[str, dict[str, Any]]],
    n_sem: int,
    n_code: int,
    n_mt: int,
    seam_tokens: int,
    output_jsonl: Path,
    device: Any,
    gpu_sku: str,
    oracle_ref: dict[int, tuple[Any, Any, list[int]]],
    static_arm_cache: dict[tuple[str, int], dict[str, Any]],
    donor_wire_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Run one `(direction, precision)` slice of locked `v2.2.8-eval-rev5` & flush every arm bucket."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    quant3 = precision_mode == "3bit"
    donor_sp = donor_spokes[precision_mode].to(device).eval()
    target_sp = target_spokes[precision_mode].to(device).eval()

    donor_cache_tag = f"{donor_family}:{precision_mode}"
    donor_id_map = {"e4b": E4B_MODEL_ID, "inkling": INKLING_MODEL_ID, "qwen3": QWEN3_MODEL_ID}
    donor_tok_map = {"e4b": "gemma4", "inkling": "inkling2", "qwen3": "qwen3"}
    donor_id = donor_id_map[donor_family]
    donor_tok_family = donor_tok_map[donor_family]

    if target_family == "e4b":
        target_tm = _get_text_model(target_model)
        target_globals = E4B_GLOBAL_LAYERS
    elif target_family == "inkling":
        target_tm = getattr(target_model, "model", target_model)
        target_globals = INKLING_GLOBAL_VIRTUAL_LAYERS
    elif target_family == "qwen3":
        target_tm = getattr(target_model, "model", target_model)
        target_globals = QWEN3_LAYERS
    else:
        raise ValueError(f"Unsupported target_family={target_family!r}")

    target_tc = target_tm.config
    target_dtype = next(target_tm.parameters()).dtype
    target_base = getattr(target_model, "model", target_model)
    has_tgt_lm_head = (target_family != "inkling") and hasattr(target_model, "lm_head") and target_base is not target_model

    attn_captured: dict[int, torch.Tensor] = {}
    call_counts: dict[int, int] = {}
    capture_active = [False]
    hooks = []

    if target_family == "inkling":
        for phys_l in (5, 11, 17, 23):
            o_mod = target_tm.layers[phys_l].self_attn.o_proj

            def _make_ink_hook(pl: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    if not capture_active[0]:
                        return
                    cidx = call_counts.get(pl, 0)
                    call_counts[pl] = cidx + 1
                    v_list = INKLING_PHYS_CALL_TO_VIRTUAL[pl]
                    if cidx < len(v_list):
                        attn_captured[v_list[cidx]] = out.detach().float().to(device)

                return _hk

            hooks.append(o_mod.register_forward_hook(_make_ink_hook(phys_l)))
    else:
        for li in target_globals:
            o_mod = target_tm.layers[li].self_attn.o_proj

            def _make_o_hook(layer_i: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    if capture_active[0]:
                        attn_captured[layer_i] = out.detach()

                return _hk

            hooks.append(o_mod.register_forward_hook(_make_o_hook(li)))

    def _fmt_prefix_query(fam_name: str, tok: Any, pt: str, qt: str):
        if fam_name == "e4b":
            return _format_e4b_prefix_query(tok, pt, qt)
        if fam_name == "inkling":
            return _format_inkling_prefix_query(tok, pt, qt)
        if fam_name == "qwen3":
            return _format_qwen3_prefix_query(tok, pt, qt)
        raise ValueError(fam_name)

    def _forward_slice_logits_and_attn(
        *,
        inp: Any,
        slice_start: int,
        slice_end: int,
        attention_mask: Any = None,
        position_ids: Any = None,
        cache_position: Any = None,
        past_key_values: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_captured.clear()
        call_counts.clear()
        capture_active[0] = True
        with torch.inference_mode():
            if target_family == "inkling":
                kw: dict[str, Any] = {"input_ids": inp, "use_cache": False}
                if attention_mask is not None:
                    kw["attention_mask"] = attention_mask
                if position_ids is not None:
                    kw["position_ids"] = position_ids
                if past_key_values is not None:
                    kw["cache"] = past_key_values
                out_m = target_model(**kw)
                capture_active[0] = False
                lgt_sl = out_m.logits[0, slice_start:slice_end, :].detach().float().to(device)
                del out_m
            elif has_tgt_lm_head:
                kw = {"input_ids": inp, "use_cache": False}
                if attention_mask is not None:
                    kw["attention_mask"] = attention_mask
                if position_ids is not None:
                    kw["position_ids"] = position_ids
                if cache_position is not None:
                    kw["cache_position"] = cache_position
                if past_key_values is not None:
                    kw["past_key_values"] = past_key_values
                b_out = target_base(**kw)
                capture_active[0] = False
                h_sl = b_out.last_hidden_state[0, slice_start:slice_end, :]
                lgt_sl = (
                    _e4b_logits_from_hidden(target_model, h_sl).detach().float()
                    if target_family == "e4b"
                    else target_model.lm_head(h_sl).detach().float()
                )
                del b_out
            else:
                kw = {"input_ids": inp, "use_cache": False}
                if attention_mask is not None:
                    kw["attention_mask"] = attention_mask
                if position_ids is not None:
                    kw["position_ids"] = position_ids
                if cache_position is not None:
                    kw["cache_position"] = cache_position
                if past_key_values is not None:
                    kw["past_key_values"] = past_key_values
                m_out = target_model(**kw)
                capture_active[0] = False
                lgt_sl = m_out.logits[0, slice_start:slice_end, :].detach().float()
                del m_out
            o_st = torch.stack(
                [attn_captured[li][0, slice_start:slice_end, :].float().to(device) for li in target_globals],
                dim=0,
            )
            attn_captured.clear()
        return lgt_sl, o_st

    def _get_full_donor_canonical(
        sp_tok_ids: list[int],
        s_h_len: int,
        src_bspans: list[tuple[int, int]],
        w_txt: str,
    ) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
        ck = (donor_cache_tag, w_txt)
        if ck in donor_wire_cache:
            return donor_wire_cache[ck]
        if donor_model is None:
            raise RuntimeError(f"Missing precomputed wire cache for {ck} with unloaded donor_model")
        d_in = torch.tensor([sp_tok_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            if donor_family == "e4b":
                d_pre_full, _ = _extract_e4b_prerope_kv_no_logits(donor_model, E4B_GLOBAL_LAYERS, d_in)
                d_pre_body = {
                    li: (
                        torch.from_numpy(d_pre_full[li][0][s_h_len:].astype(np.float32)).to(device),
                        torch.from_numpy(d_pre_full[li][1][s_h_len:].astype(np.float32)).to(device),
                    )
                    for li in E4B_GLOBAL_LAYERS
                }
            elif donor_family == "inkling":
                d_tc = getattr(donor_model, "model", donor_model).config
                d_out = donor_model.model(input_ids=d_in, cache=DynamicCache(config=d_tc), use_cache=True)
                d_c = d_out.cache
                d_pre_body = {
                    v_idx: (
                        d_c.layers[v_idx].keys[0, :, s_h_len:, :].float().permute(1, 0, 2).to(device),
                        d_c.layers[v_idx].values[0, :, s_h_len:, :].float().permute(1, 0, 2).to(device),
                    )
                    for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                }
                del d_out, d_c
            elif donor_family == "qwen3":
                d_pre_full, _ = _extract_qwen3_prerope_kv_single(donor_model, d_in)
                d_pre_body = {
                    li: (d_pre_full[li][0][s_h_len:].to(device), d_pre_full[li][1][s_h_len:].to(device))
                    for li in QWEN3_LAYERS
                }
            else:
                raise ValueError(donor_family)
            can_k, can_v = donor_sp.write_to_canonical(d_pre_body, quantize_3bit_ste=False)
        bsp_norm = [(int(bs), int(be)) for bs, be in src_bspans]
        donor_wire_cache[ck] = (bsp_norm, can_k.float().cpu().numpy(), can_v.float().cpu().numpy())
        return donor_wire_cache[ck]

    arms_summary: dict[str, Any] = {}
    try:
        for arm_name in strict_eval.EVAL_ARMS:
            bucket_rows: list[dict[str, Any]] = []
            s_strict, s_norm = 0, 0
            c_strict, c_norm = 0, 0
            m_strict, m_norm = 0, 0
            kls, ppls, nlls, acos = [], [], [], []

            for idx, (fam, task) in enumerate(all_tasks):
                cache_key: tuple[Any, ...] = (arm_name, idx) if arm_name in ("native_oracle", "no_context", "seam_only") else ()
                if cache_key and cache_key in static_arm_cache:
                    cached = static_arm_cache[cache_key]
                    ppls.append(cached["ppl"])
                    kls.append(cached["kl"])
                    nlls.append(cached["nll"])
                    acos.append(cached["acos"])
                    if fam == "semantic_cf":
                        s_strict += cached["s_hit"]
                        s_norm += cached["n_hit"]
                    elif fam == "code_qa":
                        c_strict += cached["s_hit"]
                        c_norm += cached["n_hit"]
                    else:
                        m_strict += cached["s_hit"]
                        m_norm += cached["n_hit"]
                    row_copy = dict(cached["row"])
                    row_copy["arm"] = arm_name
                    row_copy["direction"] = f"{dir_name}:{precision_mode}"
                    bucket_rows.append(row_copy)
                    continue

                t_ex0 = time.perf_counter()
                p_txt = task["prefix_text"]
                is_mt = fam == "multiturn" and len(task.get("turns", ())) >= 2
                q_txt = task["turns"][0]["query_text"] if is_mt else task["query_text"]
                t2_txt = task["turns"][1]["query_text"] if is_mt else ""
                t1_exp = task["turns"][0]["expected_answer"] if is_mt else ""
                exp = task["turns"][-1]["expected_answer"] if is_mt else task["expected_answer"]

                is_cf = arm_name == "counterfactual_nonce_swap"
                if is_cf:
                    if fam == "code_qa":
                        p_txt, q_txt, exp, _ = strict_eval.apply_counterfactual_nonce_swap(
                            p_txt, q_txt, exp, seed=228 + idx
                        )
                    elif fam == "semantic_cf":
                        p_txt, q_txt, exp, _, _ = strict_eval.apply_semantic_counterfactual_swap(task, seed=228 + idx)
                    elif is_mt:
                        p_txt, cf_turns, exp, _, _ = strict_eval.apply_multiturn_counterfactual_swap(
                            task, seed=228 + idx
                        )
                        q_txt = cf_turns[0]["query_text"]
                        t2_txt = cf_turns[1]["query_text"]
                        t1_exp = cf_turns[0]["expected_answer"]

                dp_ids, d_hdr_len, d_bspans, _ = _fmt_prefix_query(donor_family, donor_tok, p_txt, q_txt)
                tp_ids, t_hdr_len, t_bspans, tq_ids = _fmt_prefix_query(target_family, target_tok, p_txt, q_txt)

                n_q = len(tq_ids)
                exp_ids = target_tok.encode(exp, add_special_tokens=False)
                decode_budget = max(48, len(exp_ids) + 4)
                if is_mt:
                    if target_family == "inkling":
                        t2_ids = _build_inkling_turn2_ids(target_tok, t2_txt)
                    elif target_family == "qwen3":
                        t2_ids = _build_qwen3_turn2_ids(target_tok, t2_txt)
                    else:
                        t2_ids = strict_eval._build_multiturn_turn2_ids(target_tok, t2_txt)
                    t1_budget = max(48, len(target_tok.encode(t1_exp, add_special_tokens=False)) + 4)
                else:
                    t2_ids = []
                    t1_budget = decode_budget
                eval_q_txt = t2_txt if is_mt else q_txt

                if arm_name == "native_oracle":
                    if is_mt:
                        _, ora_gen_ids, cur_c, cur_pos, _, cur_swa = _greedy_decode_family(
                            model=target_model,
                            tokenizer=target_tok,
                            family=target_family,
                            prompt_ids=tp_ids + tq_ids,
                            past_key_values=None,
                            position_offset=0,
                            swa_past_len=None,
                            max_new_tokens=t1_budget,
                            device=device,
                            model_dtype=target_dtype,
                            return_state=True,
                            return_gen_ids=True,
                        )
                        pred = _greedy_decode_family(
                            model=target_model,
                            tokenizer=target_tok,
                            family=target_family,
                            prompt_ids=t2_ids,
                            past_key_values=cur_c,
                            position_offset=cur_pos,
                            swa_past_len=None if target_family == "qwen3" else cur_swa,
                            max_new_tokens=decode_budget,
                            device=device,
                            model_dtype=target_dtype,
                        )
                        del cur_c
                    else:
                        pred, ora_gen_ids = _greedy_decode_family(
                            model=target_model,
                            tokenizer=target_tok,
                            family=target_family,
                            prompt_ids=tp_ids + tq_ids,
                            past_key_values=None,
                            position_offset=0,
                            swa_past_len=None,
                            max_new_tokens=decode_budget,
                            device=device,
                            model_dtype=target_dtype,
                            return_gen_ids=True,
                        )

                    oracle_cont_ids = list(ora_gen_ids[:48])
                    eval_ids = tq_ids + oracle_cont_ids
                    n_c = len(oracle_cont_ids)
                    full_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                    o_start = len(tp_ids) + n_q - 1
                    o_end = o_start + n_c
                    logits_c, o_stack = _forward_slice_logits_and_attn(
                        inp=full_t, slice_start=o_start, slice_end=o_end
                    )
                    oracle_ref[idx] = (logits_c.cpu(), o_stack.cpu(), oracle_cont_ids)
                    arm_logits, arm_o = logits_c, o_stack
                    o_l, o_attn_ref = logits_c, o_stack
                    del full_t
                else:
                    if is_cf:
                        _, cf_gen_ids = _greedy_decode_family(
                            model=target_model,
                            tokenizer=target_tok,
                            family=target_family,
                            prompt_ids=tp_ids + tq_ids,
                            past_key_values=None,
                            position_offset=0,
                            swa_past_len=None,
                            max_new_tokens=t1_budget if is_mt else decode_budget,
                            device=device,
                            model_dtype=target_dtype,
                            return_gen_ids=True,
                        )
                        oracle_cont_ids = list(cf_gen_ids[:48])
                        eval_ids = tq_ids + oracle_cont_ids
                        n_c = len(oracle_cont_ids)
                        full_cf_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                        o_start = len(tp_ids) + n_q - 1
                        o_end = o_start + n_c
                        o_l, o_attn_ref = _forward_slice_logits_and_attn(
                            inp=full_cf_t, slice_start=o_start, slice_end=o_end
                        )
                        del full_cf_t
                    else:
                        o_logits_cpu, o_attn_cpu, oracle_cont_ids = oracle_ref[idx]
                        o_l = o_logits_cpu.to(device)
                        o_attn_ref = o_attn_cpu.to(device)
                        eval_ids = tq_ids + oracle_cont_ids
                        n_c = len(oracle_cont_ids)

                    c_start = n_q - 1
                    c_end = c_start + n_c
                    with ExitStack() as guard_stack:
                        guard_stack.enter_context(
                            strict_eval.ZeroPrefixLeakageGuard(
                                target_model,
                                seam_tokens=seam_tokens,
                                query_tokens=max(len(eval_ids), len(t2_ids)),
                                arm_name=arm_name,
                            )
                        )
                        if target_base is not target_model:
                            guard_stack.enter_context(
                                strict_eval.ZeroPrefixLeakageGuard(
                                    target_base,
                                    seam_tokens=seam_tokens,
                                    query_tokens=max(len(eval_ids), len(t2_ids)),
                                    arm_name=arm_name,
                                )
                            )

                        if arm_name == "no_context":
                            c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                            arm_logits, arm_o = _forward_slice_logits_and_attn(
                                inp=c_t, slice_start=c_start, slice_end=c_end
                            )
                            gen_cache = None
                            pos_off = 0
                            swa_len: int | None = None
                            del c_t
                        else:
                            seam = min(seam_tokens, len(tp_ids) - t_hdr_len)
                            seam_start_byte = int(t_bspans[-seam][0])
                            matched_keep = cut_donor_prefix_at_seam_byte(d_bspans, seam_start_byte)
                            n_donor_prefix = len(matched_keep)

                            if arm_name == "seam_only":
                                transferred = None
                            else:
                                if arm_name == "wrong_cartridge":
                                    src_idx = (idx + 1) % len(all_tasks)
                                    src_txt = all_tasks[src_idx][1]["prefix_text"]
                                    sp_ids, s_hdr_len, s_bspans, _ = _fmt_prefix_query(
                                        donor_family, donor_tok, src_txt, q_txt
                                    )
                                    wire_txt = src_txt
                                else:
                                    sp_ids, s_hdr_len, s_bspans = dp_ids, d_hdr_len, d_bspans
                                    wire_txt = p_txt

                                full_bspans, can_k_full, can_v_full = _get_full_donor_canonical(
                                    sp_ids, s_hdr_len, s_bspans, wire_txt
                                )
                                if arm_name == "wrong_cartridge":
                                    n_src = len(full_bspans)
                                    src_bytes = max(1, int(full_bspans[-1][1])) if full_bspans else 1
                                    idx_map = np.arange(n_donor_prefix) % max(1, n_src)
                                    can_k_np = can_k_full[:, idx_map].copy()
                                    can_v_np = can_v_full[:, idx_map].copy()
                                    wire_spans_cut = [
                                        (
                                            int(full_bspans[int(j)][0]) + (k // max(1, n_src)) * src_bytes,
                                            int(full_bspans[int(j)][1]) + (k // max(1, n_src)) * src_bytes,
                                        )
                                        for k, j in enumerate(idx_map)
                                    ]
                                else:
                                    can_k_np = can_k_full[:, matched_keep].copy()
                                    can_v_np = can_v_full[:, matched_keep].copy()
                                    wire_spans_cut = [full_bspans[i] for i in matched_keep]

                                with torch.inference_mode():
                                    if quant3:
                                        hdr = KVLightHeader(
                                            global_band_indices=tuple(range(can_k_np.shape[0])),
                                            num_slots=int(can_k_np.shape[1]),
                                            local_seam_tokens=seam_tokens,
                                            pooling_mode="last_subword",
                                            donor_model_id=donor_id,
                                            donor_tokenizer_id=donor_tok_family,
                                        )
                                        raw_bytes = KVLightPayload.pack_from_float(can_k_np, can_v_np, hdr).to_bytes()
                                        can_k_np, can_v_np = KVLightPayload.from_bytes(raw_bytes).unpack_to_float()

                                    pkt = strict_eval.build_strict_wire_packet(wire_spans_cut, can_k_np, can_v_np)
                                    strict_eval.validate_wire_packet(pkt)

                                    can_t = (
                                        torch.from_numpy(pkt["hub_K"]).float().to(device),
                                        torch.from_numpy(pkt["hub_V"]).float().to(device),
                                    )
                                    sp_use = (
                                        strict_eval.build_random_or_shuffled_spoke(target_sp, seed=228 + idx)
                                        if arm_name == "random_or_shuffled_spoke"
                                        else target_sp
                                    )
                                    transferred = sp_use.read_from_canonical(can_t)

                            first_g = target_globals[0]
                            hdr_len_actual = int(target_hdr_kv[first_g][0].shape[2])
                            total_mount_len = (hdr_len_actual + n_donor_prefix + seam) if transferred is not None else seam
                            seam_ids_t = torch.tensor([tp_ids[-seam:]], dtype=torch.long, device=device)
                            seam_pos_start = (
                                (hdr_len_actual + n_donor_prefix) if transferred is not None else (len(tp_ids) - seam)
                            )
                            seam_pos_t = torch.arange(
                                seam_pos_start, seam_pos_start + seam, dtype=torch.long, device=device
                            ).unsqueeze(0)

                            if target_family == "inkling":
                                with torch.inference_mode():
                                    seam_out = target_model(
                                        input_ids=seam_ids_t,
                                        position_ids=seam_pos_t,
                                        cache=DynamicCache(config=target_tc),
                                        use_cache=True,
                                        logits_to_keep=1,
                                    )
                                gen_cache, pos_off, swa_len = _mount_inkling_spliced_cache(
                                    seam_cache=seam_out.cache,
                                    transferred_global_kv=transferred,
                                    hdr_global_kv=target_hdr_kv if transferred is not None else None,
                                    total_len=total_mount_len,
                                    model_dtype=target_dtype,
                                    device=device,
                                    clone_cache=False,
                                    splice_seam=True,
                                )
                                swa_layers = {
                                    vi: (gen_cache.layers[vi].keys, gen_cache.layers[vi].values)
                                    for vi in range(len(gen_cache.layers))
                                    if vi not in set(INKLING_GLOBAL_VIRTUAL_LAYERS)
                                }
                                strict_eval.assert_ephemeral_local_states_clean(
                                    seam_tokens=seam_tokens,
                                    swa_layer_states=swa_layers,
                                    require_zero_initial=False,
                                )
                                del seam_out
                            elif target_family == "e4b":
                                assert e4b_adapter is not None
                                with torch.inference_mode():
                                    seam_out = target_base(
                                        input_ids=seam_ids_t,
                                        position_ids=seam_pos_t,
                                        past_key_values=DynamicCache(config=target_tc),
                                        use_cache=True,
                                    )
                                    cos_b = sin_b = None
                                    if transferred is not None:
                                        dummy_h = torch.empty((1, 1, int(target_tc.hidden_size)), dtype=target_dtype, device=device)
                                        body_pos = torch.arange(
                                            hdr_len_actual, hdr_len_actual + n_donor_prefix, dtype=torch.long, device=device
                                        ).unsqueeze(0)
                                        cos_b, sin_b = target_tm.rotary_emb(dummy_h, body_pos, "full_attention")
                                        cos_b, sin_b = cos_b[0].float(), sin_b[0].float()
                                    gen_cache = _mount_e4b_spliced_cache(
                                        e4b_adapter=e4b_adapter,
                                        e4b_tc=target_tc,
                                        seam_cache=seam_out.past_key_values,
                                        transferred_kv=transferred,
                                        hdr_kv=target_hdr_kv if transferred is not None else None,
                                        cos_body=cos_b,
                                        sin_body=sin_b,
                                        model_dtype=target_dtype,
                                        device=device,
                                    )
                                pos_off = total_mount_len
                                swa_len = seam
                                gset_e4b = set(E4B_GLOBAL_LAYERS)
                                swa_layers = {
                                    li: (gen_cache.layers[li].keys, gen_cache.layers[li].values)
                                    for li in e4b_adapter.plan.physical_layer_indices
                                    if li not in gset_e4b
                                }
                                strict_eval.assert_ephemeral_local_states_clean(
                                    seam_tokens=seam_tokens,
                                    swa_layer_states=swa_layers,
                                    require_zero_initial=False,
                                )
                                del seam_out
                            else:  # qwen3
                                with torch.inference_mode():
                                    seam_out = target_tm(
                                        input_ids=seam_ids_t,
                                        position_ids=seam_pos_t,
                                        past_key_values=DynamicCache(config=target_tc),
                                        use_cache=True,
                                    )
                                    cos_b = sin_b = None
                                    if transferred is not None:
                                        dummy_h = torch.empty((1, 1, int(target_tc.hidden_size)), dtype=torch.float32, device=device)
                                        body_pos = torch.arange(
                                            hdr_len_actual, hdr_len_actual + n_donor_prefix, dtype=torch.long, device=device
                                        ).unsqueeze(0)
                                        cos_b, sin_b = target_tm.rotary_emb(dummy_h, body_pos)
                                        cos_b, sin_b = cos_b[0].float(), sin_b[0].float()
                                    gen_cache = _mount_qwen3_spliced_cache(
                                        q3_tc=target_tc,
                                        seam_cache=seam_out.past_key_values,
                                        transferred_kv=transferred,
                                        hdr_kv=target_hdr_kv if transferred is not None else None,
                                        cos_body=cos_b,
                                        sin_body=sin_b,
                                        model_dtype=target_dtype,
                                        device=device,
                                    )
                                pos_off = total_mount_len
                                swa_len = None
                                del seam_out

                            eval_cache = copy.deepcopy(gen_cache)
                            c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                            pos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device).unsqueeze(0)
                            cpos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device)
                            if target_family == "inkling":
                                assert swa_len is not None
                                amask = _make_inkling_hybrid_masks(len(eval_ids), pos_off, swa_len, device, target_dtype)
                            elif target_family == "e4b" and swa_len is not None and swa_len != pos_off:
                                amask = _make_e4b_hybrid_mask_for_eval(len(eval_ids), pos_off, swa_len, device)
                            else:
                                amask = None

                            arm_logits, arm_o = _forward_slice_logits_and_attn(
                                inp=c_t,
                                slice_start=c_start,
                                slice_end=c_end,
                                attention_mask=amask,
                                position_ids=pos,
                                cache_position=cpos,
                                past_key_values=eval_cache,
                            )
                            del eval_cache, c_t

                        if is_mt:
                            _, cur_c, cur_pos, _, cur_swa = _greedy_decode_family(
                                model=target_model,
                                tokenizer=target_tok,
                                family=target_family,
                                prompt_ids=tq_ids,
                                past_key_values=gen_cache,
                                position_offset=pos_off,
                                swa_past_len=swa_len,
                                max_new_tokens=t1_budget,
                                device=device,
                                model_dtype=target_dtype,
                                return_state=True,
                            )
                            pred = _greedy_decode_family(
                                model=target_model,
                                tokenizer=target_tok,
                                family=target_family,
                                prompt_ids=t2_ids,
                                past_key_values=cur_c,
                                position_offset=cur_pos,
                                swa_past_len=None if target_family == "qwen3" else cur_swa,
                                max_new_tokens=decode_budget,
                                device=device,
                                model_dtype=target_dtype,
                            )
                            del cur_c
                        else:
                            pred = _greedy_decode_family(
                                model=target_model,
                                tokenizer=target_tok,
                                family=target_family,
                                prompt_ids=tq_ids,
                                past_key_values=gen_cache,
                                position_offset=pos_off,
                                swa_past_len=swa_len,
                                max_new_tokens=decode_budget,
                                device=device,
                                model_dtype=target_dtype,
                            )
                        if gen_cache is not None:
                            del gen_cache

                if arm_name == "native_oracle":
                    kl = 0.0
                else:
                    kl = float(
                        F.kl_div(F.log_softmax(arm_logits, dim=-1), F.softmax(o_l, dim=-1), reduction="batchmean").item()
                    )
                tgt_ids_t = torch.tensor(oracle_cont_ids, dtype=torch.long, device=device)
                nll = float(F.cross_entropy(arm_logits, tgt_ids_t).item())
                acos_val = float(
                    F.cosine_similarity(
                        arm_o.reshape(-1, arm_o.shape[-1]),
                        o_attn_ref.reshape(-1, o_attn_ref.shape[-1]),
                        dim=-1,
                    )
                    .mean()
                    .item()
                )
                ppls.append(math.exp(min(nll, 20.0)))
                kls.append(kl)
                nlls.append(nll)
                acos.append(acos_val)
                s_hit = int(strict_eval.check_strict_em(pred, exp))
                n_hit = int(strict_eval.check_normalized_em(pred, exp, query_text=eval_q_txt))
                if fam == "semantic_cf":
                    s_strict += s_hit
                    s_norm += n_hit
                elif fam == "code_qa":
                    c_strict += s_hit
                    c_norm += n_hit
                else:
                    m_strict += s_hit
                    m_norm += n_hit

                row_obj = {
                    "example_id": f"{fam}:{task['task_id']}",
                    "track": task.get("track", fam),
                    "arm": arm_name,
                    "direction": f"{dir_name}:{precision_mode}",
                    "ctx_len": len(tp_ids),
                    "gpu_sku": gpu_sku,
                    "latency_ms": round((time.perf_counter() - t_ex0) * 1000.0, 3),
                    "query_text": eval_q_txt,
                    "expected_answer": exp,
                    "pred_text": pred,
                    "oracle_cont_len": len(oracle_cont_ids),
                    "metrics": {
                        "strict_em": float(s_hit),
                        "normalized_em": float(n_hit),
                        "attn_out_cos": acos_val,
                        "oracle_cont_kl": kl,
                        "oracle_cont_nll": nll,
                        "neg_full_seq_kl": -kl,
                        "neg_nll": -nll,
                    },
                }
                bucket_rows.append(row_obj)
                if arm_name in ("native_oracle", "no_context", "seam_only"):
                    static_arm_cache[(arm_name, idx)] = {
                        "ppl": ppls[-1],
                        "kl": kl,
                        "nll": nll,
                        "acos": acos_val,
                        "s_hit": s_hit,
                        "n_hit": n_hit,
                        "row": row_obj,
                    }

            # Flush & fsync JSONL after EVERY arm bucket
            flush_jsonl_bucket(output_jsonl, bucket_rows)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            mean_kl = float(np.mean(kls)) if kls else 0.0
            mean_nll = float(np.mean(nlls)) if nlls else 0.0
            mean_ppl = float(np.mean(ppls)) if ppls else 1.0
            arms_summary[arm_name] = {
                "arm": arm_name,
                "semantic_cf_strict_em": round(s_strict / max(1, n_sem), 4),
                "semantic_cf_normalized_em": round(s_norm / max(1, n_sem), 4),
                "code_qa_strict_em": round(c_strict / max(1, n_code), 4),
                "code_qa_normalized_em": round(c_norm / max(1, n_code), 4),
                "multiturn_strict_em": round(m_strict / max(1, n_mt), 4),
                "multiturn_normalized_em": round(m_norm / max(1, n_mt), 4),
                "oracle_cont_kl": round(mean_kl, 6),
                "oracle_cont_nll": round(mean_nll, 4),
                "mean_ppl": round(mean_ppl, 4),
                "full_seq_kl_vs_oracle": round(mean_kl, 6),
                "attn_out_cos": round(float(np.mean(acos)) if acos else 0.0, 6),
                "mean_answer_nll": round(mean_nll, 4),
            }
            _log(
                f"[{dir_name}:{precision_mode}] {arm_name:24s} | SemCF={arms_summary[arm_name]['semantic_cf_normalized_em']:.3f} "
                f"Code={arms_summary[arm_name]['code_qa_normalized_em']:.3f} MT={arms_summary[arm_name]['multiturn_normalized_em']:.3f} "
                f"OracleKL={arms_summary[arm_name]['oracle_cont_kl']:.4f} AttnCos={arms_summary[arm_name]['attn_out_cos']:.4f}"
            )
    finally:
        for h in hooks:
            h.remove()
        attn_captured.clear()
        donor_sp.cpu()
        target_sp.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ora_ppl = arms_summary["native_oracle"]["mean_ppl"]
    ora_nll = arms_summary["native_oracle"]["oracle_cont_nll"]
    seam_kl = arms_summary["seam_only"]["oracle_cont_kl"]
    for rec in arms_summary.values():
        rec["delta_oracle_cont_nll"] = round(rec["oracle_cont_nll"] - ora_nll, 4)
        rec["delta_ppl"] = round(rec["mean_ppl"] - ora_ppl, 4)
        for prefix_k, metric_k in (
            ("semantic_cf_floor_norm_ret_strict", "semantic_cf_strict_em"),
            ("semantic_cf_floor_norm_ret_normalized", "semantic_cf_normalized_em"),
            ("code_qa_floor_norm_ret_strict", "code_qa_strict_em"),
            ("code_qa_floor_norm_ret_normalized", "code_qa_normalized_em"),
            ("multiturn_floor_norm_ret_strict", "multiturn_strict_em"),
            ("multiturn_floor_norm_ret_normalized", "multiturn_normalized_em"),
        ):
            rec[prefix_k] = round(
                strict_eval.compute_floor_normalized_retention(
                    rec[metric_k],
                    arms_summary["seam_only"][metric_k],
                    arms_summary["native_oracle"][metric_k],
                ),
                4,
            )
        rec["soft_prompt_overfit_check"] = strict_eval.check_soft_prompt_overfit(
            mean_answer_nll=rec["oracle_cont_nll"],
            native_oracle_nll=ora_nll,
            full_seq_kl_vs_oracle=rec["oracle_cont_kl"],
            baseline_full_seq_kl=seam_kl,
        )
    return {"direction": dir_name, "precision": precision_mode, "arms": arms_summary}


# ---------------------------------------------------------------------------
# 5. Deterministic 0.00 CU CPU Dry-Run (`--dry-run-cpu`)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(
    output_json: Path | None = None,
    output_dir: Path | None = None,
    anchor_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministic 0.00 CU CPU dry-run covering frozen E4B hub, Inkling 6-band Phase 0 ridge,
    2 BF16 + 2 3-bit QAT steps (proving frozen E4B SHA unchanged), zero-shot Qwen3 <-> Inkling
    3-bit `.kvlight` wire roundtrip, and `grade_v228_phase2.py`.
    """
    import tempfile
    import torch
    from benchmarks.v228 import eval_kvlight_strict as strict_eval
    from benchmarks.v229.train_v229_trickshot import compute_prefix_dependence_weights, compute_weighted_logit_kl_loss

    t0 = time.perf_counter()
    _log("=== KVHawk v2.4.4b Star-Hub Inkling (Frozen 6-Band v2.4.3b Hub): CPU DRY-RUN (0.00 CU) ===")
    eval_sha = verify_locked_strict_eval_sha()

    # Validate exact 6-band Inkling execution-depth partition
    assert len(INKLING_STAR_LAYER_GROUPS) == HUB_NUM_BANDS == 6
    flat_ink_layers = [li for grp in INKLING_STAR_LAYER_GROUPS for li in grp]
    assert len(flat_ink_layers) == len(INKLING_GLOBAL_VIRTUAL_LAYERS) == 8
    assert sorted(flat_ink_layers) == sorted(INKLING_GLOBAL_VIRTUAL_LAYERS)
    assert tuple(flat_ink_layers) == INKLING_GLOBAL_EXEC_ORDER

    cfg = V244bStarConfig(
        inkling_band_hidden_dim=32,
        stage1_bf16_steps=2,
        stage1_qat_steps=2,
        ridge_reg=1e-3,
    )
    corpus = build_taskblind_continuation_corpus(min_tokens=1_500_000, seed=cfg.seed)
    assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_star_spoke_classes()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    # 1. Load real frozen v2.4.3b anchor checkpoints if --anchor-dir provided, else synthesize exact-schema ones
    if anchor_dir is not None and (anchor_dir / "v243b_e4b_bf16.pt").exists():
        e4b_anchor_bf16 = PLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / "v243b_e4b_bf16.pt", map_location="cpu", weights_only=False)
        )
        e4b_anchor_qat = PLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / "v243b_e4b_qat3bit.pt", map_location="cpu", weights_only=False)
        )
        q3_frozen_bf16 = GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / "v243b_qwen3_bf16.pt", map_location="cpu", weights_only=False)
        )
        q3_frozen_qat = GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / "v243b_qwen3_qat3bit.pt", map_location="cpu", weights_only=False)
        )
        anchor_source = str(anchor_dir)
    else:
        def _make_synth_e4b() -> Any:
            sp = PLSResidualSpoke(
                family="E4B",
                model_id=E4B_MODEL_ID,
                layers=E4B_GLOBAL_LAYERS,
                n_kv=2,
                d_head=512,
                num_bands=HUB_NUM_BANDS,
                hidden_dim=64,
                fc2_clamp=cfg.fc2_clamp,
            )
            with torch.no_grad():
                for kv in ("k", "v"):
                    w = torch.randn(HUB_DIM, 4096) / math.sqrt(4096.0)
                    getattr(sp, f"pls_write_{kv}").weight.copy_(w)
                    getattr(sp, f"pls_read_{kv}").weight.copy_(w.t() * 0.1)
            return sp

        def _make_synth_q3() -> Any:
            sp = GroupedBandPLSResidualSpoke(
                family="Qwen3",
                model_id=QWEN3_MODEL_ID,
                layer_groups=QWEN3_LAYER_GROUPS,
                n_kv=QWEN3_NUM_KV_HEADS,
                d_head=QWEN3_HEAD_DIM,
                hidden_dim=32,
                fc2_clamp=cfg.fc2_clamp,
            )
            with torch.no_grad():
                for kv in ("k", "v"):
                    for b, g_dim in enumerate(sp.group_dims):
                        w = torch.randn(BAND_DIM, g_dim) / math.sqrt(float(g_dim))
                        getattr(sp, f"pls_write_{kv}")[b].weight.copy_(w)
                        getattr(sp, f"pls_read_{kv}")[b].weight.copy_(w.t())
            return sp

        e4b_anchor_bf16 = _make_synth_e4b()
        e4b_anchor_qat = copy.deepcopy(e4b_anchor_bf16)
        q3_frozen_bf16 = _make_synth_q3()
        q3_frozen_qat = copy.deepcopy(q3_frozen_bf16)
        anchor_source = "synthetic_exact_v243b_schema"

    for mod in (e4b_anchor_bf16, e4b_anchor_qat, q3_frozen_bf16, q3_frozen_qat):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

    e4b_bf16_sha_before = compute_module_weights_sha256(e4b_anchor_bf16)
    e4b_qat_sha_before = compute_module_weights_sha256(e4b_anchor_qat)
    q3_qat_sha_before = compute_module_weights_sha256(q3_frozen_qat)

    # 2. Phase 0: Synthetic 6-band ridge fit against FROZEN Z_anchor (fast scaled-down + full-dim init check)
    # 2a. Exact math check on scaled-down 6-band problem where N > g_dim (proves centered R^2 > 0.95 & < 5 deg)
    n_tr_s, n_val_s = 320, 96
    bdim_s = 16
    per_l_s = 24
    z_lat_tr = rng.standard_normal((n_tr_s, HUB_NUM_BANDS, bdim_s)).astype(np.float32)
    z_lat_val = rng.standard_normal((n_val_s, HUB_NUM_BANDS, bdim_s)).astype(np.float32)
    x_ink_tr_parts, x_ink_val_parts = [], []
    for b, grp in enumerate(INKLING_STAR_LAYER_GROUPS):
        gd_s = len(grp) * per_l_s
        # Heterogeneous scale per band (1x .. 12x) + non-zero DC mean + private orthogonal noise
        scale_b = float(1.0 + 2.0 * b)
        dc_b = rng.standard_normal((1, gd_s)).astype(np.float32) * (3.0 * scale_b)
        m_b = (rng.standard_normal((bdim_s, gd_s)) / math.sqrt(float(bdim_s))).astype(np.float32) * scale_b
        x_ink_tr_parts.append(z_lat_tr[:, b, :] @ m_b + dc_b + rng.standard_normal((n_tr_s, gd_s)).astype(np.float32) * (0.02 * scale_b))
        x_ink_val_parts.append(z_lat_val[:, b, :] @ m_b + dc_b + rng.standard_normal((n_val_s, gd_s)).astype(np.float32) * (0.02 * scale_b))
    x_ink_tr_s = np.concatenate(x_ink_tr_parts, axis=-1)
    x_ink_val_s = np.concatenate(x_ink_val_parts, axis=-1)

    ridge_s = fit_star_spoke_to_frozen_hub(
        z_lat_tr,
        x_ink_tr_s,
        layer_groups=INKLING_STAR_LAYER_GROUPS,
        per_layer_dim=per_l_s,
        band_dim=bdim_s,
        ridge_reg=cfg.ridge_reg,
        label="K_dry_exact",
        use_cuda=False,
    )
    x_hat_val_s = ridge_s.reconstruct_hub_to_spoke(z_lat_val)
    z_hat_val_s = ridge_s.project_spoke_to_hub(x_ink_val_s)
    p0_h2i = evaluate_true_cross_family_angle(x_ink_val_s, x_hat_val_s)
    p0_i2h = evaluate_true_cross_family_angle(z_lat_val.reshape(n_val_s, -1), z_hat_val_s.reshape(n_val_s, -1))
    assert p0_h2i["centered_r2_k"] > 0.95 and p0_h2i["centered_angle_deg"] < 10.0, p0_h2i
    assert p0_i2h["centered_r2_k"] > 0.95 and p0_i2h["centered_angle_deg"] < 10.0, p0_i2h
    assert StarHubRidgeFitResult.from_dict(ridge_s.to_dict()).hub_dim == HUB_NUM_BANDS * bdim_s
    _log(
        f"[Phase 0 Dry-Run] Hub->Ink centered={p0_h2i['centered_angle_deg']:.2f}deg R2={p0_h2i['centered_r2_k']:.4f} | "
        f"Ink->Hub centered={p0_i2h['centered_angle_deg']:.2f}deg R2={p0_i2h['centered_r2_k']:.4f}"
    )

    # 2b. Full-dimension (4096 E4B -> 6x512 Frozen Hub <-> 8x1024 Inkling) ridge fit on CPU
    n_full_dry = 64
    x_e4b_k_dry = rng.standard_normal((n_full_dry, 4096)).astype(np.float32) * 0.08
    x_e4b_v_dry = rng.standard_normal((n_full_dry, 4096)).astype(np.float32) * 0.4
    z_anc_k, z_anc_v = _project_e4b_flat_to_frozen_anchor_hub(
        e4b_anchor_bf16, x_e4b_k_dry, x_e4b_v_dry, torch.device("cpu")
    )
    assert z_anc_k.shape == (n_full_dry, HUB_NUM_BANDS, BAND_DIM)
    # Build full-dim Inkling arrays with distinct band scales (0.5x..6.0x) to verify scale-normalized out_scale
    ink_k_full_parts, ink_v_full_parts = [], []
    for b, grp in enumerate(INKLING_STAR_LAYER_GROUPS):
        gd = len(grp) * INKLING_NUM_KV_HEADS * INKLING_HEAD_DIM
        sc = 0.5 + 1.0 * b
        ink_k_full_parts.append(rng.standard_normal((n_full_dry, gd)).astype(np.float32) * sc)
        ink_v_full_parts.append(rng.standard_normal((n_full_dry, gd)).astype(np.float32) * (sc * 0.7))
    x_ink_k_full = np.concatenate(ink_k_full_parts, axis=-1)
    x_ink_v_full = np.concatenate(ink_v_full_parts, axis=-1)

    ridge_k_full = fit_star_spoke_to_frozen_hub(
        z_anc_k,
        x_ink_k_full,
        layer_groups=INKLING_STAR_LAYER_GROUPS,
        per_layer_dim=INKLING_NUM_KV_HEADS * INKLING_HEAD_DIM,
        band_dim=BAND_DIM,
        ridge_reg=cfg.ridge_reg,
        label="K_full_dry",
        use_cuda=False,
    )
    ridge_v_full = fit_star_spoke_to_frozen_hub(
        z_anc_v,
        x_ink_v_full,
        layer_groups=INKLING_STAR_LAYER_GROUPS,
        per_layer_dim=INKLING_NUM_KV_HEADS * INKLING_HEAD_DIM,
        band_dim=BAND_DIM,
        ridge_reg=cfg.ridge_reg,
        label="V_full_dry",
        use_cuda=False,
    )

    ink_spoke = GroupedBandPLSResidualSpoke(
        family="Inkling",
        model_id=INKLING_MODEL_ID,
        layer_groups=INKLING_STAR_LAYER_GROUPS,
        n_kv=INKLING_NUM_KV_HEADS,
        d_head=INKLING_HEAD_DIM,
        hidden_dim=cfg.inkling_band_hidden_dim,
        fc2_clamp=cfg.fc2_clamp,
        out_scale=cfg.residual_out_scale,
    )
    ink_spoke.init_from_star_ridge_fit(ridge_k=ridge_k_full, ridge_v=ridge_v_full)

    # Verify exact scale-normalized out_scale = 2.0 * (sigma_b / sqrt(g_dim)) on read_mlp_* and 1.0 on write_mlp_*
    for b, bm_k in enumerate(ridge_k_full.band_maps):
        expected_s = 2.0 * max(bm_k.sigma_spoke / math.sqrt(float(bm_k.g_dim)), 1e-3)
        actual_s = float(ink_spoke.read_mlp_k[b].out_scale.item())
        assert math.isclose(actual_s, expected_s, rel_tol=1e-5), (b, actual_s, expected_s)
        assert math.isclose(float(ink_spoke.write_mlp_k[b].out_scale.item()), 1.0, rel_tol=1e-6)

    ink_sha_init = compute_module_weights_sha256(ink_spoke)

    # 3. Phase 1 Dry-Run: 2 BF16 steps (vs frozen e4b_bf16) + 2 3-bit QAT steps (vs frozen e4b_qat3bit)
    opt1, w_rms_vals = build_scale_normalized_rms_adamw(ink_spoke, cfg)
    assert len(w_rms_vals) == len(ink_spoke.pls_base_parameters()) == HUB_NUM_BANDS * 4
    for pg in opt1.param_groups:
        if pg["group_kind"] == "pls_base":
            assert pg["weight_decay"] == 0.0
            assert math.isclose(pg["lr"], cfg.pls_base_rel_lr_bf16 * pg["w_rms"], rel_tol=1e-6)

    l_a, l_b, seam_len, t_suf = 10, 12, 4, 6
    e_pre_cut = {li: (torch.randn(l_a, 2, 512), torch.randn(l_a, 2, 512)) for li in E4B_GLOBAL_LAYERS}
    i_pre_ns = {vi: (torch.randn(l_b, 8, 128), torch.randn(l_b, 8, 128)) for vi in INKLING_GLOBAL_VIRTUAL_LAYERS}
    e_nat_full = {li: (torch.randn(l_b + seam_len, 2, 512), torch.randn(l_b + seam_len, 2, 512)) for li in E4B_GLOBAL_LAYERS}
    q_ink = torch.randn(t_suf, 24, 128)
    sink_ink = torch.randn(t_suf, 24)
    k_seam_i = torch.randn(seam_len, 8, 128)
    v_seam_i = torch.randn(seam_len, 8, 128)
    w_o_ink = torch.randn(64, 24 * 128) / math.sqrt(24 * 128)
    q_e4b = torch.randn(t_suf, 8, 512)
    k_seam_e = torch.randn(seam_len, 2, 512)
    v_seam_e = torch.randn(seam_len, 2, 512)
    w_o_e4b = torch.randn(64, 8 * 512) / math.sqrt(8 * 512)
    w_t = compute_prefix_dependence_weights(torch.rand(t_suf) * 2.0 + 1.0, torch.rand(t_suf) * 0.5)

    step_losses: list[float] = []
    bf16_ckpt = None
    for step in range(1, cfg.stage1_total_steps + 1):
        in_qat = step > cfg.stage1_bf16_steps
        active_e4b = e4b_anchor_qat if in_qat else e4b_anchor_bf16
        if not in_qat:
            cur_lr = _cosine_anneal(step, cfg.stage1_bf16_steps, cfg.stage1_bf16_lr, cfg.stage1_bf16_min_lr)
            cur_pls_rel = _cosine_anneal(
                step, cfg.stage1_bf16_steps, cfg.pls_base_rel_lr_bf16, cfg.pls_base_rel_lr_bf16 * 0.2
            )
        else:
            cur_lr = _cosine_anneal(
                step - cfg.stage1_bf16_steps, cfg.stage1_qat_steps, cfg.stage1_qat_lr, cfg.stage1_qat_min_lr
            )
            cur_pls_rel = _cosine_anneal(
                step - cfg.stage1_bf16_steps, cfg.stage1_qat_steps, cfg.pls_base_rel_lr_qat, cfg.pls_base_rel_lr_qat * 0.25
            )
        for pg in opt1.param_groups:
            pg["lr"] = cur_lr if pg["group_kind"] == "residual" else (cur_pls_rel * pg["w_rms"])

        ink_spoke.train()
        opt1.zero_grad(set_to_none=True)

        # Direction 1: Frozen E4B -> Hub -> Inkling (trains Inkling read + self v_conc)
        with torch.no_grad():
            can_e2i = active_e4b.write_to_canonical(e_pre_cut, quantize_3bit_ste=in_qat)
        ink_hat = ink_spoke.read_from_canonical(can_e2i)
        l_wo_e2i, p_nat_i = unpooled_coupled_attn_output_wo_loss(
            q_ink,
            torch.cat([ink_hat[23][0], k_seam_i], dim=0),
            torch.cat([ink_hat[23][1], v_seam_i], dim=0),
            q_ink,
            torch.cat([i_pre_ns[23][0], k_seam_i], dim=0),
            torch.cat([i_pre_ns[23][1], v_seam_i], dim=0),
            w_o_ink,
            sink_logits=sink_ink,
            token_weights=w_t,
        )
        ink_self = ink_spoke.read_from_canonical(ink_spoke.write_to_canonical(i_pre_ns, quantize_3bit_ste=in_qat))
        l_vconc_i, _ = attention_weighted_v_concentration_loss(
            p_nat_i[:, :, :, :l_b], ink_self[23][1], i_pre_ns[23][1], w_o_ink
        )
        # Direction 2: Inkling -> Hub -> Frozen E4B (backprops through frozen E4B read into Inkling write!)
        can_i2e = ink_spoke.write_to_canonical(i_pre_ns, quantize_3bit_ste=in_qat)
        e4b_hat = active_e4b.read_from_canonical(can_i2e)
        l_wo_i2e, _ = unpooled_coupled_attn_output_wo_loss(
            q_e4b,
            torch.cat([e4b_hat[23][0], k_seam_e], dim=0),
            torch.cat([e4b_hat[23][1], v_seam_e], dim=0),
            q_e4b,
            e_nat_full[23][0],
            e_nat_full[23][1],
            w_o_e4b,
            token_weights=w_t,
        )
        # Synthetic contrastive logit KL margin check
        kl_m = compute_weighted_logit_kl_loss(torch.randn(t_suf, 32) + l_wo_e2i * 0.01, torch.randn(t_suf, 32), w_t)
        l_contrast = wrong_cartridge_contrastive_kl_margin_loss(kl_m, torch.tensor(3.0), margin=cfg.contrastive_margin)

        loss_step = 0.5 * (l_wo_e2i + l_vconc_i + l_wo_i2e) + l_contrast
        loss_step.backward()
        torch.nn.utils.clip_grad_norm_(ink_spoke.parameters(), max_norm=1.0)
        opt1.step()
        ink_spoke.clamp_fc2_()
        step_losses.append(round(float(loss_step.item()), 5))

        if step == cfg.stage1_bf16_steps:
            bf16_ckpt = ink_spoke.export_checkpoint(step=step, precision="bf16")

    qat_ckpt = ink_spoke.export_checkpoint(step=cfg.stage1_total_steps, precision="3bit")
    assert bf16_ckpt is not None

    # Assert FROZEN E4B anchor weights are BIT-FOR-BIT UNCHANGED and Inkling weights DID update!
    e4b_bf16_sha_after = compute_module_weights_sha256(e4b_anchor_bf16)
    e4b_qat_sha_after = compute_module_weights_sha256(e4b_anchor_qat)
    assert e4b_bf16_sha_before == e4b_bf16_sha_after, "FROZEN E4B BF16 anchor mutated!"
    assert e4b_qat_sha_before == e4b_qat_sha_after, "FROZEN E4B QAT3bit anchor mutated!"
    for mod in (e4b_anchor_bf16, e4b_anchor_qat):
        assert all(p.grad is None for p in mod.parameters()), "Frozen E4B accumulated non-None grad!"
    ink_sha_after = compute_module_weights_sha256(ink_spoke)
    assert ink_sha_after != ink_sha_init, "Inkling spoke weights did not update during Stage-1!"

    # Reload checkpoint roundtrip check
    ink_bf16_reloaded = GroupedBandPLSResidualSpoke.from_checkpoint(bf16_ckpt).eval()
    ink_qat_reloaded = GroupedBandPLSResidualSpoke.from_checkpoint(qat_ckpt).eval()
    assert ink_bf16_reloaded.config_dict() == ink_spoke.config_dict()
    assert ink_qat_reloaded.config_dict() == ink_spoke.config_dict()

    # 4. ZERO-SHOT Cross-Family Wire Roundtrip: Qwen3-8B <-> 3-bit .kvlight <-> Inkling (0 steps between them!)
    s_q3, s_ink = 13, 11
    q3_kv_in = {li: (torch.randn(s_q3, 8, 128), torch.randn(s_q3, 8, 128)) for li in QWEN3_LAYERS}
    ink_kv_in = {vi: (torch.randn(s_ink, 8, 128), torch.randn(s_ink, 8, 128)) for vi in INKLING_GLOBAL_VIRTUAL_LAYERS}

    with torch.no_grad():
        # Qwen3-8B -> 3-bit .kvlight -> Inkling
        zk_q, zv_q = q3_frozen_qat.write_to_canonical(q3_kv_in, quantize_3bit_ste=False)
        assert tuple(zk_q.shape) == (HUB_NUM_BANDS, s_q3, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)
        hdr_q2i = KVLightHeader(
            global_band_indices=tuple(range(HUB_NUM_BANDS)),
            num_slots=s_q3,
            local_seam_tokens=cfg.seam_tokens,
            pooling_mode="last_subword",
            donor_model_id=QWEN3_MODEL_ID,
            donor_tokenizer_id="qwen3",
        )
        wire_q2i = KVLightPayload.pack_from_float(zk_q.numpy(), zv_q.numpy(), hdr_q2i).to_bytes()
        uk_q2i, uv_q2i = KVLightPayload.from_bytes(wire_q2i).unpack_to_float()
        pkt_q2i = strict_eval.build_strict_wire_packet([(i * 4, (i + 1) * 4) for i in range(s_q3)], uk_q2i, uv_q2i)
        strict_eval.validate_wire_packet(pkt_q2i)
        ink_from_q3 = ink_qat_reloaded.read_from_canonical(
            (torch.from_numpy(pkt_q2i["hub_K"]).float(), torch.from_numpy(pkt_q2i["hub_V"]).float())
        )
        assert set(ink_from_q3.keys()) == set(INKLING_GLOBAL_VIRTUAL_LAYERS)
        for vi in INKLING_GLOBAL_VIRTUAL_LAYERS:
            assert tuple(ink_from_q3[vi][0].shape) == (s_q3, 8, 128)
            assert tuple(ink_from_q3[vi][1].shape) == (s_q3, 8, 128)

        # Inkling -> 3-bit .kvlight -> Qwen3-8B
        zk_i, zv_i = ink_qat_reloaded.write_to_canonical(ink_kv_in, quantize_3bit_ste=False)
        assert tuple(zk_i.shape) == (HUB_NUM_BANDS, s_ink, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)
        hdr_i2q = KVLightHeader(
            global_band_indices=tuple(range(HUB_NUM_BANDS)),
            num_slots=s_ink,
            local_seam_tokens=cfg.seam_tokens,
            pooling_mode="last_subword",
            donor_model_id=INKLING_MODEL_ID,
            donor_tokenizer_id="inkling2",
        )
        wire_i2q = KVLightPayload.pack_from_float(zk_i.numpy(), zv_i.numpy(), hdr_i2q).to_bytes()
        uk_i2q, uv_i2q = KVLightPayload.from_bytes(wire_i2q).unpack_to_float()
        pkt_i2q = strict_eval.build_strict_wire_packet([(i * 4, (i + 1) * 4) for i in range(s_ink)], uk_i2q, uv_i2q)
        strict_eval.validate_wire_packet(pkt_i2q)
        q3_from_ink = q3_frozen_qat.read_from_canonical(
            (torch.from_numpy(pkt_i2q["hub_K"]).float(), torch.from_numpy(pkt_i2q["hub_V"]).float())
        )
        assert set(q3_from_ink.keys()) == set(QWEN3_LAYERS)
        for li in QWEN3_LAYERS:
            assert tuple(q3_from_ink[li][0].shape) == (s_ink, 8, 128)

    assert compute_module_weights_sha256(q3_frozen_qat) == q3_qat_sha_before

    lat_tbl = strict_eval.benchmark_context_scaling_latency(
        lengths=(512,),
        num_global_bands=HUB_NUM_BANDS,
        target_layers=len(INKLING_GLOBAL_VIRTUAL_LAYERS),
        spoke=ink_qat_reloaded,
        device=torch.device("cpu"),
    )
    assert len(lat_tbl["rows"]) == 1

    sem_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    assert len(sem_tasks) == 25 and len(mt_tasks) == 20 and len(code_tasks) >= 10

    # 5. Verify incremental JSONL flush + `grade_v228_phase2.py` across all 4 star directions
    with tempfile.TemporaryDirectory() as tmpd:
        jsonl_p = Path(tmpd) / "v244b_dry_flush.jsonl"
        jsonl_p.write_text("", encoding="utf-8")
        for dir_lbl in (
            "E4B->Inkling:3bit",
            "Inkling->E4B:3bit",
            "Qwen3-8B->Inkling:3bit",
            "Inkling->Qwen3-8B:3bit",
        ):
            for arm, m_kl, m_em in (("mounted", 0.35, 1.0), ("wrong_cartridge", 2.2, 0.0), ("seam_only", 1.9, 0.0)):
                rows = [
                    {
                        "example_id": f"semantic_cf:t{i}",
                        "track": "track_a_semantic_cf",
                        "arm": arm,
                        "direction": dir_lbl,
                        "ctx_len": 512,
                        "gpu_sku": "CPU-DRYRUN",
                        "latency_ms": 1.0,
                        "query_text": "q",
                        "expected_answer": "a",
                        "pred_text": "a" if m_em > 0.5 else "b",
                        "metrics": {
                            "strict_em": m_em,
                            "normalized_em": m_em,
                            "attn_out_cos": 0.92 if arm == "mounted" else 0.40,
                            "oracle_cont_kl": m_kl,
                            "oracle_cont_nll": m_kl + 0.4,
                            "neg_full_seq_kl": -m_kl,
                            "neg_nll": -(m_kl + 0.4),
                        },
                    }
                    for i in range(6)
                ]
                flush_jsonl_bucket(jsonl_p, rows)

        grade_script = _REPO_ROOT / "scripts" / "grade_v228_phase2.py"
        assert grade_script.exists()
        for base_arm in ("wrong_cartridge", "seam_only"):
            g_proc = subprocess.run(
                [
                    sys.executable,
                    str(grade_script),
                    "--jsonl",
                    str(jsonl_p),
                    "--eval-script",
                    str(_REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"),
                    "--baseline-arm",
                    base_arm,
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            assert g_proc.returncode == 0, f"grade_v228_phase2 ({base_arm}) failed:\n{g_proc.stdout}\n{g_proc.stderr}"

    report = {
        "schema": "kvhawk.v244b_star_inkling/dry_run",
        "status": "PASS",
        "compute_units": 0.0,
        "eval_rev5_sha256": eval_sha,
        "anchor_source": anchor_source,
        "inkling_model_id": INKLING_MODEL_ID,
        "inkling_star_layer_groups": [list(g) for g in INKLING_STAR_LAYER_GROUPS],
        "hub_num_bands": HUB_NUM_BANDS,
        "hub_dim": HUB_DIM,
        "corpus_tokens": corpus["total_tokens"],
        "e4b_bf16_sha_unchanged": e4b_bf16_sha_before == e4b_bf16_sha_after,
        "e4b_qat_sha_unchanged": e4b_qat_sha_before == e4b_qat_sha_after,
        "e4b_bf16_sha256": e4b_bf16_sha_before,
        "e4b_qat_sha256": e4b_qat_sha_before,
        "inkling_spoke_fp16_mb": qat_ckpt["param_counts"]["total_fp16_mb"],
        "phase0_dry_hub_to_ink": p0_h2i,
        "phase0_dry_ink_to_hub": p0_i2h,
        "stage1_dry_losses": step_losses,
        "zero_shot_q2i_wire_bytes": len(wire_q2i),
        "zero_shot_i2q_wire_bytes": len(wire_i2q),
        "task_counts": {"semantic_cf": len(sem_tasks), "code_qa": len(code_tasks), "multiturn": len(mt_tasks)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "v244b_star_dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(
        f"v2.4.4b Star-Hub Inkling CPU Dry-Run PASS in {report['elapsed_s']}s | "
        f"InklingSpoke={report['inkling_spoke_fp16_mb']}MB | E4B_FROZEN_SHA_OK=True"
    )
    return report


# ---------------------------------------------------------------------------
# 6. Live GPU Star-Hub Training (Phase 0 + Phase 1) & Zero-Shot Eval (Phase 2)
# ---------------------------------------------------------------------------


def run_live_v244b(
    *,
    anchor_dir: Path,
    output_dir: Path,
    cfg: V244bStarConfig,
    resume_from_step500: bool = False,
    eval_only: bool = False,
    resume_dir: Path | None = None,
    on_commit: Any | None = None,
) -> dict[str, Any]:
    """Attach Inkling-2-Mini to FROZEN 6-band `v2.4.3b` hub & run E4B + Zero-Shot Qwen3 rev5 eval."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v228 import eval_kvlight_strict as strict_eval
    from benchmarks.v229.train_v229_trickshot import (
        _build_model_loss_banks,
        _move_module_except,
        compute_prefix_dependence_weights,
        compute_weighted_logit_kl_loss,
        load_gemma4_bf16_cpu_ple,
    )

    t_start = time.perf_counter()
    verify_locked_strict_eval_sha()
    if not torch.cuda.is_available():
        raise RuntimeError("Live v2.4.4b run requires CUDA; use --dry-run-cpu on CPU.")

    required_anchors = (
        "v243b_e4b_bf16.pt",
        "v243b_e4b_qat3bit.pt",
        "v243b_qwen3_bf16.pt",
        "v243b_qwen3_qat3bit.pt",
    )
    for fn in required_anchors:
        if not (anchor_dir / fn).exists():
            raise FileNotFoundError(f"Missing required frozen anchor checkpoint: {anchor_dir / fn}")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_gib = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
    low_vram_mode = total_vram_gib < 75.0
    _log(
        f"Starting KVHawk v2.4.4b Frozen-Hub Star Inkling on {gpu_name} "
        f"(VRAM={total_vram_gib:.2f} GiB, low_vram_offload={low_vram_mode}) | anchor_dir={anchor_dir}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_star_spoke_classes()

    # Load FROZEN E4B anchor spokes (NEVER load Qwen3 model during Phase 0 or Phase 1!)
    e4b_anchor_bf16 = PLSResidualSpoke.from_checkpoint(
        torch.load(anchor_dir / "v243b_e4b_bf16.pt", map_location="cpu", weights_only=False)
    ).to(device).eval()
    e4b_anchor_qat = PLSResidualSpoke.from_checkpoint(
        torch.load(anchor_dir / "v243b_e4b_qat3bit.pt", map_location="cpu", weights_only=False)
    ).to(device).eval()
    for sp in (e4b_anchor_bf16, e4b_anchor_qat):
        assert int(sp.num_bands) == HUB_NUM_BANDS and int(sp.hub_dim) == HUB_DIM
        for p in sp.parameters():
            p.requires_grad_(False)
    e4b_bf16_sha_before = compute_module_weights_sha256(e4b_anchor_bf16)
    e4b_qat_sha_before = compute_module_weights_sha256(e4b_anchor_qat)
    _log(
        f"[Frozen Anchor Verified] E4B bf16 SHA={e4b_bf16_sha_before[:16]}... | "
        f"E4B qat3bit SHA={e4b_qat_sha_before[:16]}..."
    )

    e4b_model, e4b_tok, e4b_adapter, e4b_meta = load_gemma4_bf16_cpu_ple(E4B_MODEL_ID, device)
    _assert_zero_deltanet_layers(e4b_model, E4B_MODEL_ID)
    freed_mm_gib = _offload_e4b_multimodal_to_cpu(e4b_model)
    _log(f"Offloaded unused E4B vision/audio towers to CPU: freed {freed_mm_gib:.3f} GiB VRAM")
    e4b_tm = b220._get_text_model(e4b_model)
    e4b_ple = getattr(e4b_tm, "embed_tokens_per_layer", None)
    e4b_on_gpu = True

    def _ensure_e4b_resident(want_on_gpu: bool) -> None:
        nonlocal e4b_on_gpu
        if not low_vram_mode or want_on_gpu == e4b_on_gpu:
            return
        if want_on_gpu:
            _move_module_except(e4b_model, device, e4b_ple)
        else:
            _move_module_except(e4b_model, torch.device("cpu"), e4b_ple)
            gc.collect()
            torch.cuda.empty_cache()
        e4b_on_gpu = want_on_gpu

    def _load_inkling_resident() -> tuple[Any, Any, Any, dict[str, Any]]:
        if not low_vram_mode:
            return load_inkling_bf16(INKLING_MODEL_ID, device)
        ink_max_gib = max(18, int(total_vram_gib * 0.48))
        return load_inkling_bf16(
            INKLING_MODEL_ID,
            device,
            max_memory={0: f"{ink_max_gib}GiB", "cpu": "120GiB"},
        )

    ink_bf16_path = output_dir / "v244b_inkling_star_bf16.pt"
    ink_qat_path = output_dir / "v244b_inkling_star_qat3bit.pt"
    train_summary: dict[str, Any]

    if eval_only:
        src_dir = resume_dir or output_dir
        for src_p, dst_p in (
            (src_dir / "v244b_inkling_star_bf16.pt", ink_bf16_path),
            (src_dir / "v244b_inkling_star_qat3bit.pt", ink_qat_path),
        ):
            if not src_p.exists():
                raise FileNotFoundError(f"--eval-only requires checkpoint {src_p}")
            if src_p.resolve() != dst_p.resolve():
                shutil.copy2(src_p, dst_p)
        if not low_vram_mode:
            ink_model, ink_tok, ink_geo, ink_meta = _load_inkling_resident()
        else:
            from transformers import AutoTokenizer

            ink_tok = AutoTokenizer.from_pretrained(INKLING_MODEL_ID, trust_remote_code=True)
            if ink_tok.pad_token_id is None:
                ink_tok.pad_token_id = ink_tok.eos_token_id or 0
            ink_model = None
        src_sum = src_dir / "v244b_star_inkling_train_summary.json"
        train_summary = (
            json.loads(src_sum.read_text(encoding="utf-8"))
            if src_sum.exists()
            else {"schema": "kvhawk.v244b_star_inkling/train_v1", "eval_only": True, "gpu_name": gpu_name}
        )
    else:
        e4b_gram, e4b_wo, e4b_scales, _ = _build_model_loss_banks(e4b_model, E4B_GLOBAL_LAYERS)
        e4b_wo_f32 = {li: w.detach().float().to(device) for li, w in e4b_wo.items()}

        if not low_vram_mode:
            ink_model, ink_tok, ink_geo, ink_meta = _load_inkling_resident()
        else:
            from transformers import AutoTokenizer

            ink_tok = AutoTokenizer.from_pretrained(INKLING_MODEL_ID, trust_remote_code=True)
            if ink_tok.pad_token_id is None:
                ink_tok.pad_token_id = ink_tok.eos_token_id or 0
            ink_model = None
            ink_geo = None
            ink_meta = {}

        corpus = build_taskblind_continuation_corpus(
            min_tokens=cfg.min_corpus_tokens,
            tokenizer=e4b_tok,
            seed=cfg.seed,
        )
        assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

        e4b_tc = e4b_tm.config
        e4b_dtype = next(e4b_tm.parameters()).dtype
        bos_id_4b = getattr(e4b_tok, "bos_token_id", None)
        ink_pad_id = int(getattr(ink_tok, "pad_token_id", None) or getattr(ink_tok, "eos_token_id", None) or 0)

        rng = np.random.default_rng(cfg.seed)
        chunks = corpus["chunks"]
        perm = rng.permutation(len(chunks))
        val_chunk_set: set[int] = set()

        # ------------------------------------------------------------------
        # Phase 0: 6-Band Ridge Fit directly onto FROZEN `v243b_e4b_bf16` Hub
        # ------------------------------------------------------------------
        if resume_from_step500:
            src_dir = resume_dir or output_dir
            src_ink = src_dir / "v244b_inkling_star_bf16.pt"
            if not src_ink.exists():
                raise FileNotFoundError(f"--resume-from-step500 requires {src_ink}")
            _log(f"[Resume Step 500] Loading {src_ink} (skipping Phase 0 & BF16 steps)...")
            ink_spoke = GroupedBandPLSResidualSpoke.from_checkpoint(
                torch.load(src_ink, map_location="cpu", weights_only=False)
            ).to(device)
            if src_ink.resolve() != ink_bf16_path.resolve():
                shutil.copy2(src_ink, ink_bf16_path)
            if ink_model is None:
                _ensure_e4b_resident(False)
                ink_model, ink_tok, ink_geo, ink_meta = _load_inkling_resident()
            ink_gram, ink_wo, ink_scales = _build_inkling_loss_banks(ink_model, INKLING_GLOBAL_VIRTUAL_LAYERS)
            ink_wo_f32 = {vi: w.detach().float().to(device) for vi, w in ink_wo.items()}
            ink_tm = getattr(ink_model, "model", ink_model)
            ink_tc = ink_tm.config
            ink_dtype = next(ink_tm.parameters()).dtype
            phase0_e2i: dict[str, Any] = {"resumed_from_step500": True}
            phase0_i2e: dict[str, Any] = {"resumed_from_step500": True}
            phase0_hub_align: dict[str, Any] = {"resumed_from_step500": True}
            val_chunk_set.update(int(x) for x in perm[: cfg.phase0_val_seqs])
            start_step = cfg.stage1_bf16_steps + 1
        else:
            lattice = Utf8SpanLattice(max_chunk_bytes=6)
            n_p0 = cfg.phase0_train_seqs + cfg.phase0_val_seqs
            p0_pending: list[dict[str, Any]] = []
            t_p0 = time.perf_counter()

            for idx_c in perm:
                if len(p0_pending) >= n_p0:
                    break
                raw_txt = chunks[int(idx_c)]["text"]
                e_ids_raw, e_bspans = extract_hf_token_byte_spans(e4b_tok, raw_txt, add_special_tokens=False)
                i_ids_raw, i_bspans = extract_hf_token_byte_spans(ink_tok, raw_txt, add_special_tokens=False)
                if len(e_ids_raw) > cfg.phase0_seq_max_tokens - 1 or len(i_ids_raw) > cfg.phase0_seq_max_tokens:
                    frac = min(
                        (cfg.phase0_seq_max_tokens - 2) / max(1, len(e_ids_raw)),
                        (cfg.phase0_seq_max_tokens - 1) / max(1, len(i_ids_raw)),
                    )
                    raw_txt = raw_txt[: max(128, int(len(raw_txt) * frac))]
                    e_ids_raw, e_bspans = extract_hf_token_byte_spans(e4b_tok, raw_txt, add_special_tokens=False)
                    i_ids_raw, i_bspans = extract_hf_token_byte_spans(ink_tok, raw_txt, add_special_tokens=False)
                if len(e_ids_raw) < 64 or len(i_ids_raw) < 64:
                    continue

                e_in_ids = ([int(bos_id_4b)] + e_ids_raw) if bos_id_4b is not None else e_ids_raw
                e_off = 1 if bos_id_4b is not None else 0
                mapping = lattice.align_byte_spans(raw_txt, e_bspans, i_bspans)
                if mapping.num_spans < 32:
                    continue

                with torch.no_grad():
                    e_t = torch.tensor([e_in_ids], dtype=torch.long, device=device)
                    p4, _ = _extract_e4b_prerope_kv_no_logits(e4b_model, E4B_GLOBAL_LAYERS, e_t)
                    e_k_sp = np.concatenate(
                        [
                            Utf8SpanLattice.pool_torch(
                                torch.from_numpy(p4[li][0][e_off:].astype(np.float32)),
                                mapping.donor_span_to_tokens,
                                pooling="last_subword",
                            )
                            .reshape(mapping.num_spans, -1)
                            .cpu()
                            .numpy()
                            for li in E4B_GLOBAL_LAYERS
                        ],
                        axis=-1,
                    ).astype(np.float16)
                    e_v_sp = np.concatenate(
                        [
                            Utf8SpanLattice.pool_torch(
                                torch.from_numpy(p4[li][1][e_off:].astype(np.float32)),
                                mapping.donor_span_to_tokens,
                                pooling="last_subword",
                            )
                            .reshape(mapping.num_spans, -1)
                            .cpu()
                            .numpy()
                            for li in E4B_GLOBAL_LAYERS
                        ],
                        axis=-1,
                    ).astype(np.float16)

                p0_pending.append(
                    {
                        "chunk_idx": int(idx_c),
                        "i_ids_raw": i_ids_raw,
                        "target_span_to_tokens": mapping.target_span_to_tokens,
                        "e4b_k": e_k_sp,
                        "e4b_v": e_v_sp,
                    }
                )

            if ink_model is None:
                _ensure_e4b_resident(False)
                ink_model, ink_tok, ink_geo, ink_meta = _load_inkling_resident()
            ink_gram, ink_wo, ink_scales = _build_inkling_loss_banks(ink_model, INKLING_GLOBAL_VIRTUAL_LAYERS)
            ink_wo_f32 = {vi: w.detach().float().to(device) for vi, w in ink_wo.items()}
            ink_tm = getattr(ink_model, "model", ink_model)
            ink_tc = ink_tm.config
            ink_dtype = next(ink_tm.parameters()).dtype

            p0_pairs: list[dict[str, Any]] = []
            harv_bsz = 8
            for b_start in range(0, len(p0_pending), harv_bsz):
                batch_items = p0_pending[b_start : b_start + harv_bsz]
                i_inp_b, i_mask_b, i_pos_b = _pad_batch_right([it["i_ids_raw"] for it in batch_items], ink_pad_id, device)
                with torch.no_grad():
                    i_out = ink_model.model(
                        input_ids=i_inp_b,
                        attention_mask=i_mask_b,
                        position_ids=i_pos_b,
                        cache=DynamicCache(config=ink_tc),
                        use_cache=True,
                    )
                    i_c = i_out.cache
                    for bi, it in enumerate(batch_items):
                        i_len = len(it["i_ids_raw"])
                        s2t = it["target_span_to_tokens"]
                        n_sp = it["e4b_k"].shape[0]
                        # Concatenate strictly in INKLING_GLOBAL_EXEC_ORDER (matches INKLING_STAR_LAYER_GROUPS!)
                        ink_k_sp = np.concatenate(
                            [
                                Utf8SpanLattice.pool_torch(
                                    i_c.layers[v_idx].keys[bi, :, :i_len, :].float().permute(1, 0, 2),
                                    s2t,
                                    pooling="last_subword",
                                )
                                .reshape(n_sp, -1)
                                .cpu()
                                .numpy()
                                for v_idx in INKLING_GLOBAL_EXEC_ORDER
                            ],
                            axis=-1,
                        ).astype(np.float16)
                        ink_v_sp = np.concatenate(
                            [
                                Utf8SpanLattice.pool_torch(
                                    i_c.layers[v_idx].values[bi, :, :i_len, :].float().permute(1, 0, 2),
                                    s2t,
                                    pooling="last_subword",
                                )
                                .reshape(n_sp, -1)
                                .cpu()
                                .numpy()
                                for v_idx in INKLING_GLOBAL_EXEC_ORDER
                            ],
                            axis=-1,
                        ).astype(np.float16)
                        p0_pairs.append(
                            {
                                "chunk_idx": it["chunk_idx"],
                                "e4b_k": it["e4b_k"],
                                "e4b_v": it["e4b_v"],
                                "ink_k": ink_k_sp,
                                "ink_v": ink_v_sp,
                            }
                        )
                    del i_out, i_c
            del p0_pending

            assert len(p0_pairs) >= cfg.phase0_val_seqs + 32
            tr_p0 = p0_pairs[: -cfg.phase0_val_seqs]
            val_p0 = p0_pairs[-cfg.phase0_val_seqs :]
            for p_it in val_p0:
                val_chunk_set.add(p_it["chunk_idx"])

            x_e4b_k_tr = np.concatenate([p["e4b_k"] for p in tr_p0], axis=0)
            x_e4b_v_tr = np.concatenate([p["e4b_v"] for p in tr_p0], axis=0)
            x_ink_k_tr = np.concatenate([p["ink_k"] for p in tr_p0], axis=0)
            x_ink_v_tr = np.concatenate([p["ink_v"] for p in tr_p0], axis=0)

            x_e4b_k_val = np.concatenate([p["e4b_k"] for p in val_p0], axis=0).astype(np.float32)
            x_e4b_v_val = np.concatenate([p["e4b_v"] for p in val_p0], axis=0).astype(np.float32)
            x_ink_k_val = np.concatenate([p["ink_k"] for p in val_p0], axis=0).astype(np.float32)
            x_ink_v_val = np.concatenate([p["ink_v"] for p in val_p0], axis=0).astype(np.float32)
            if x_e4b_k_val.shape[0] > 4096:
                idx_v = np.linspace(0, x_e4b_k_val.shape[0] - 1, 4096, dtype=np.int64)
                x_e4b_k_val = x_e4b_k_val[idx_v]
                x_e4b_v_val = x_e4b_v_val[idx_v]
                x_ink_k_val = x_ink_k_val[idx_v]
                x_ink_v_val = x_ink_v_val[idx_v]
            del p0_pairs, tr_p0, val_p0

            # Project span-aligned E4B tokens into FROZEN v2.4.3b canonical hub coordinates Z_anchor
            _log(f"[Phase 0] Projecting N={x_e4b_k_tr.shape[0]:,} train + {x_e4b_k_val.shape[0]:,} val E4B tokens into FROZEN v243b_e4b_bf16 hub...")
            z_anc_k_tr, z_anc_v_tr = _project_e4b_flat_to_frozen_anchor_hub(
                e4b_anchor_bf16, x_e4b_k_tr, x_e4b_v_tr, device
            )
            z_anc_k_val, z_anc_v_val = _project_e4b_flat_to_frozen_anchor_hub(
                e4b_anchor_bf16, x_e4b_k_val, x_e4b_v_val, device
            )
            del x_e4b_k_tr, x_e4b_v_tr

            ridge_k = fit_star_spoke_to_frozen_hub(
                z_anc_k_tr,
                x_ink_k_tr,
                layer_groups=INKLING_STAR_LAYER_GROUPS,
                per_layer_dim=INKLING_NUM_KV_HEADS * INKLING_HEAD_DIM,
                band_dim=BAND_DIM,
                ridge_reg=cfg.ridge_reg,
                max_rows=cfg.phase0_max_rows,
                label="K",
                use_cuda=True,
            )
            del z_anc_k_tr, x_ink_k_tr
            ridge_v = fit_star_spoke_to_frozen_hub(
                z_anc_v_tr,
                x_ink_v_tr,
                layer_groups=INKLING_STAR_LAYER_GROUPS,
                per_layer_dim=INKLING_NUM_KV_HEADS * INKLING_HEAD_DIM,
                band_dim=BAND_DIM,
                ridge_reg=cfg.ridge_reg,
                max_rows=cfg.phase0_max_rows,
                label="V",
                use_cuda=True,
            )
            del z_anc_v_tr, x_ink_v_tr

            # Held-out true cross-family validation through FROZEN hub
            k_hat_e2i = ridge_k.reconstruct_hub_to_spoke(z_anc_k_val)
            v_hat_e2i = ridge_v.reconstruct_hub_to_spoke(z_anc_v_val)
            z_ink_k_val = ridge_k.project_spoke_to_hub(x_ink_k_val)
            z_ink_v_val = ridge_v.project_spoke_to_hub(x_ink_v_val)
            k_hat_i2e, v_hat_i2e = _reconstruct_e4b_flat_from_frozen_anchor_hub(
                e4b_anchor_bf16, z_ink_k_val, z_ink_v_val, device
            )

            e4b_gram_cat = np.concatenate([e4b_gram[li].cpu().numpy() for li in E4B_GLOBAL_LAYERS], axis=0)
            ink_gram_cat = np.concatenate([ink_gram[vi].cpu().numpy() for vi in INKLING_GLOBAL_EXEC_ORDER], axis=0)

            phase0_e2i = evaluate_true_cross_family_angle(
                x_ink_k_val.reshape(-1, 64, 128),
                k_hat_e2i.reshape(-1, 64, 128),
                V_B_val=x_ink_v_val.reshape(-1, 64, 128),
                V_hat_A_to_B_val=v_hat_e2i.reshape(-1, 64, 128),
                gram_B=ink_gram_cat,
            )
            phase0_i2e = evaluate_true_cross_family_angle(
                x_e4b_k_val.reshape(-1, 8, 512),
                k_hat_i2e.reshape(-1, 8, 512),
                V_B_val=x_e4b_v_val.reshape(-1, 8, 512),
                V_hat_A_to_B_val=v_hat_i2e.reshape(-1, 8, 512),
                gram_B=e4b_gram_cat,
            )
            phase0_hub_align = evaluate_true_cross_family_angle(
                z_anc_k_val.reshape(-1, HUB_DIM),
                z_ink_k_val.reshape(-1, HUB_DIM),
                V_B_val=z_anc_v_val.reshape(-1, HUB_DIM),
                V_hat_A_to_B_val=z_ink_v_val.reshape(-1, HUB_DIM),
            )
            _log(
                f"[Phase 0 Val Frozen-Hub Cross-Family] "
                f"E4B->Ink uncentered={phase0_e2i['angle_deg']:.2f}deg (DC_only={phase0_e2i['dc_only_angle_deg']:.2f}deg) "
                f"centered={phase0_e2i['centered_angle_deg']:.2f}deg R2={phase0_e2i['centered_r2_k']:.3f} sig_act={phase0_e2i['sigma_active_cross']:.4f} | "
                f"Ink->E4B uncentered={phase0_i2e['angle_deg']:.2f}deg (DC_only={phase0_i2e['dc_only_angle_deg']:.2f}deg) "
                f"centered={phase0_i2e['centered_angle_deg']:.2f}deg R2={phase0_i2e['centered_r2_k']:.3f} sig_act={phase0_i2e['sigma_active_cross']:.4f} | "
                f"HubZ R2={phase0_hub_align['centered_r2_k']:.3f} ({time.perf_counter() - t_p0:.1f}s)"
            )
            del x_e4b_k_val, x_e4b_v_val, x_ink_k_val, x_ink_v_val, z_anc_k_val, z_anc_v_val, z_ink_k_val, z_ink_v_val

            ridge_ckpt_path = output_dir / "v244b_inkling_star_ridge.pt"
            torch.save(
                {
                    "schema": "kvhawk.v244b_star_ridge/v1",
                    "hub_dim": HUB_DIM,
                    "num_bands": HUB_NUM_BANDS,
                    "layer_groups": [list(g) for g in INKLING_STAR_LAYER_GROUPS],
                    "ridge_k": ridge_k.to_dict(),
                    "ridge_v": ridge_v.to_dict(),
                    "phase0_e2i": phase0_e2i,
                    "phase0_i2e": phase0_i2e,
                    "phase0_hub_align": phase0_hub_align,
                },
                ridge_ckpt_path,
            )
            if on_commit is not None:
                on_commit()

            ink_spoke = GroupedBandPLSResidualSpoke(
                family="Inkling",
                model_id=INKLING_MODEL_ID,
                layer_groups=INKLING_STAR_LAYER_GROUPS,
                n_kv=INKLING_NUM_KV_HEADS,
                d_head=INKLING_HEAD_DIM,
                hidden_dim=cfg.inkling_band_hidden_dim,
                fc2_clamp=cfg.fc2_clamp,
                out_scale=cfg.residual_out_scale,
            ).to(device)
            ink_spoke.init_from_star_ridge_fit(ridge_k=ridge_k, ridge_v=ridge_v)
            _log(
                f"[Scale-Normalized Inkling out_scale] "
                f"read_k={[round(float(m.out_scale.item()), 4) for m in ink_spoke.read_mlp_k]} | "
                f"read_v={[round(float(m.out_scale.item()), 4) for m in ink_spoke.read_mlp_v]}"
            )
            del ridge_k, ridge_v
            start_step = 1
            gc.collect()

        # ------------------------------------------------------------------
        # Phase 1: Train ONLY `ink_spoke` against FROZEN `e4b_anchor`
        # (500 BF16 vs frozen e4b_bf16 + 300 3-bit QAT vs frozen e4b_qat3bit)
        # ------------------------------------------------------------------
        train_chunk_indices = [i for i in range(len(chunks)) if i not in val_chunk_set]
        rng.shuffle(train_chunk_indices)
        t_bank = time.perf_counter()
        bank_specs: list[dict[str, Any]] = []
        for ch_idx in train_chunk_indices:
            if len(bank_specs) >= cfg.stage1_bank_size:
                break
            raw_txt = chunks[ch_idx]["text"]
            e_all = e4b_tok.encode(raw_txt, add_special_tokens=False)
            if len(e_all) > cfg.max_seq_tokens:
                raw_txt = raw_txt[: int(len(raw_txt) * (cfg.max_seq_tokens / max(1, len(e_all))))]
            pt, ct = _split_text_at_midpoint(raw_txt)
            ep_raw, e_bs = extract_hf_token_byte_spans(e4b_tok, pt, add_special_tokens=False)
            ec_raw = e4b_tok.encode(ct, add_special_tokens=False)
            ip_raw, i_bs = extract_hf_token_byte_spans(ink_tok, pt, add_special_tokens=False)
            ic_raw = ink_tok.encode(ct, add_special_tokens=False)
            if not (
                len(ep_raw) >= 64
                and len(ip_raw) >= 64
                and len(ec_raw) >= 32
                and len(ic_raw) >= 32
                and (len(ep_raw) + len(ec_raw)) <= cfg.max_seq_tokens
                and (len(ip_raw) + len(ic_raw)) <= cfg.max_seq_tokens
            ):
                continue
            i_seam = min(cfg.seam_tokens, len(ip_raw))
            e_seam = min(cfg.seam_tokens, len(ep_raw))
            e2i_keep = cut_donor_prefix_at_seam_byte(e_bs, int(i_bs[-i_seam][0]))
            i2e_keep = cut_donor_prefix_at_seam_byte(i_bs, int(e_bs[-e_seam][0]))
            e_p_ids = ([int(bos_id_4b)] + ep_raw) if bos_id_4b is not None else ep_raw
            bank_specs.append(
                {
                    "e_p_ids": e_p_ids,
                    "e_c_ids": ec_raw,
                    "i_p_ids": ip_raw,
                    "i_c_ids": ic_raw,
                    "e_seam": e_seam,
                    "i_seam": i_seam,
                    "e2i_keep": e2i_keep,
                    "i2e_keep": i2e_keep,
                }
            )
        assert len(bank_specs) >= 32, f"Insufficient Stage-1 bank specs: {len(bank_specs)}"
        _log(f"[Stage-1 Bank] Sampled {len(bank_specs)} unaligned sequences (0% Utf8SpanLattice)...")

        # Pre-harvest E4B
        e_hdr_len = 1 if bos_id_4b is not None else 0
        _ensure_e4b_resident(True)
        e_o_cap: dict[int, torch.Tensor] = {}
        e_q_cap: dict[int, torch.Tensor] = {}
        e_oh_h = [
            e4b_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: e_o_cap.__setitem__(l_i, o))
            for li in E4B_GLOBAL_LAYERS
        ]
        e_qh_h = [
            e4b_tm.layers[li].self_attn.q_norm.register_forward_hook(
                lambda _m, _i, o, l_i=li: e_q_cap.__setitem__(l_i, o.detach().float())
            )
            for li in E4B_GLOBAL_LAYERS
        ]
        try:
            with torch.no_grad():
                for spec in bank_specs:
                    e_p_ids = spec["e_p_ids"]
                    e_c_ids = spec["e_c_ids"]
                    e_split = len(e_p_ids)
                    e_t_suf = len(e_c_ids) - 1
                    e_seam = spec["e_seam"]
                    e_mount_len = e_hdr_len + len(spec["i2e_keep"]) + e_seam
                    e_full_t = torch.tensor([e_p_ids + e_c_ids], dtype=torch.long, device=device)
                    e_targets = torch.tensor(e_c_ids[1:], dtype=torch.long, device=device)

                    e_nat_out = e4b_model.model(
                        input_ids=e_full_t,
                        past_key_values=DynamicCache(config=e4b_tc),
                        use_cache=True,
                        return_dict=True,
                    )
                    e_last_h = e_nat_out.last_hidden_state[0, e_split : e_split + e_t_suf, :].detach()
                    e_ora_logits = _e4b_logits_from_hidden(e4b_model, e_last_h)
                    e_nll_ora = F.cross_entropy(e_ora_logits, e_targets, reduction="none")

                    dummy_h = torch.empty((1, 1, int(e4b_tc.hidden_size)), dtype=e4b_dtype, device=device)
                    max_pos = max(e_split + len(e_c_ids), e_mount_len + len(e_c_ids))
                    e_all_pos = torch.arange(0, max_pos, dtype=torch.long, device=device).unsqueeze(0)
                    cos_all, sin_all = e4b_tm.rotary_emb(dummy_h, e_all_pos, "full_attention")
                    e_cos_p = cos_all[0, e_hdr_len:e_split].detach().float()
                    e_sin_p = sin_all[0, e_hdr_len:e_split].detach().float()
                    e_cos_body = cos_all[0, e_hdr_len : e_hdr_len + len(spec["i2e_keep"])].detach().float()
                    e_sin_body = sin_all[0, e_hdr_len : e_hdr_len + len(spec["i2e_keep"])].detach().float()
                    e_cos_suf_nat = cos_all[0, e_split : e_split + e_t_suf].detach().float()
                    e_sin_suf_nat = sin_all[0, e_split : e_split + e_t_suf].detach().float()
                    e_cos_suf_hat = cos_all[0, e_mount_len : e_mount_len + e_t_suf].detach().float()
                    e_sin_suf_hat = sin_all[0, e_mount_len : e_mount_len + e_t_suf].detach().float()

                    e_o_ora = {
                        li: e_o_cap[li][0, e_split : e_split + e_t_suf, :].detach().to(torch.float16).cpu()
                        for li in E4B_GLOBAL_LAYERS
                    }
                    e_q_suf_nat: dict[int, torch.Tensor] = {}
                    e_q_suf_hat: dict[int, torch.Tensor] = {}
                    e_pre_hdr: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    e_pre_body: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    e_nat_post: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

                    for li in E4B_GLOBAL_LAYERS:
                        qt = e_q_cap[li][0]
                        if qt.shape[0] != len(e_p_ids) + len(e_c_ids):
                            qt = qt.permute(1, 0, 2)
                        q_pre_suf = qt[e_split : e_split + e_t_suf]
                        e_q_suf_nat[li] = apply_rotary_pos_emb_torch(q_pre_suf, e_cos_suf_nat, e_sin_suf_nat).to(torch.float16).cpu()
                        e_q_suf_hat[li] = apply_rotary_pos_emb_torch(q_pre_suf, e_cos_suf_hat, e_sin_suf_hat).to(torch.float16).cpu()
                        lc = e_nat_out.past_key_values.layers[li]
                        e_pre_hdr[li] = (lc.keys[:, :, :e_hdr_len, :].detach().cpu(), lc.values[:, :, :e_hdr_len, :].detach().cpu())
                        k_post_b = lc.keys[0, :, e_hdr_len:e_split, :].detach().permute(1, 0, 2).float()
                        v_pre_b = lc.values[0, :, e_hdr_len:e_split, :].detach().permute(1, 0, 2).float()
                        k_pre_b = apply_rotary_pos_emb_torch(k_post_b, e_cos_p, e_sin_p, sign=-1.0)
                        e_pre_body[li] = (k_pre_b.to(torch.float16).cpu(), v_pre_b.to(torch.float16).cpu())
                        e_nat_post[li] = (
                            lc.keys[0, :, :e_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                            lc.values[0, :, :e_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                        )
                    del e_nat_out, e_ora_logits

                    e_clean_ids = ([int(bos_id_4b)] + e_c_ids) if bos_id_4b is not None else e_c_ids
                    e_clean_off = 1 if bos_id_4b is not None else 0
                    e_clean_out = e4b_model(input_ids=torch.tensor([e_clean_ids], dtype=torch.long, device=device), use_cache=False)
                    e_nll_clean = F.cross_entropy(
                        e_clean_out.logits[0, e_clean_off : e_clean_off + e_t_suf, :].detach().float(),
                        e_targets,
                        reduction="none",
                    )
                    e_w_t = compute_prefix_dependence_weights(
                        e_nll_clean, e_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                    ).cpu()
                    e_pct_gt1 = float(((e_nll_clean - e_nll_ora) > 1.0).float().mean().item() * 100.0)
                    e_seam_pos_start = e_hdr_len + len(spec["i2e_keep"])
                    e_seam_out = e4b_model(
                        input_ids=torch.tensor([e_p_ids[-e_seam:]], dtype=torch.long, device=device),
                        position_ids=torch.arange(e_seam_pos_start, e_seam_pos_start + e_seam, dtype=torch.long, device=device).unsqueeze(0),
                        past_key_values=DynamicCache(config=e4b_tc),
                        use_cache=True,
                    )
                    e_seam_cpu = _move_cache_tensors(e_seam_out.past_key_values, torch.device("cpu"), clone=False)
                    del e_clean_out, e_seam_out

                    spec.update(
                        {
                            "e_split": e_split,
                            "e_t_suf": e_t_suf,
                            "e_mount_len": e_mount_len,
                            "e_last_hidden": e_last_h.to(e4b_dtype).cpu(),
                            "e_cos_body": e_cos_body.to(torch.float16).cpu(),
                            "e_sin_body": e_sin_body.to(torch.float16).cpu(),
                            "e_o_ora": e_o_ora,
                            "e_q_suf_nat": e_q_suf_nat,
                            "e_q_suf_hat": e_q_suf_hat,
                            "e_pre_hdr": e_pre_hdr,
                            "e_pre_body": e_pre_body,
                            "e_nat_post": e_nat_post,
                            "e_w_t": e_w_t,
                            "e_pct_gt1": e_pct_gt1,
                            "e_seam_cache": e_seam_cpu,
                        }
                    )
        finally:
            for h in e_oh_h + e_qh_h:
                h.remove()

        if low_vram_mode:
            _ensure_e4b_resident(False)

        # Pre-harvest Inkling (B=8 batched)
        i_o_cap: dict[int, torch.Tensor] = {}
        i_q_cap: dict[int, torch.Tensor] = {}
        i_sink_cap: dict[int, torch.Tensor] = {}
        i_o_cnt: dict[int, int] = {}
        i_q_cnt: dict[int, int] = {}
        i_sink_cnt: dict[int, int] = {}
        i_oh_pre, i_qh_pre, i_sh_pre = [], [], []
        for pl in (5, 11, 17, 23):
            def _mk_op(p_l: int):
                def _hk(_m: Any, _i: Any, out: Any) -> None:
                    c = i_o_cnt.get(p_l, 0)
                    i_o_cnt[p_l] = c + 1
                    vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                    if c < len(vs):
                        i_o_cap[vs[c]] = out
                return _hk

            def _mk_qp(p_l: int):
                def _hk(_m: Any, _i: Any, out: Any) -> None:
                    c = i_q_cnt.get(p_l, 0)
                    i_q_cnt[p_l] = c + 1
                    vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                    if c < len(vs):
                        i_q_cap[vs[c]] = out.detach()
                return _hk

            def _mk_sp(p_l: int):
                def _hk(_m: Any, _i: Any, out: Any) -> None:
                    c = i_sink_cnt.get(p_l, 0)
                    i_sink_cnt[p_l] = c + 1
                    vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                    if c < len(vs):
                        i_sink_cap[vs[c]] = out.detach()
                return _hk

            i_oh_pre.append(ink_tm.layers[pl].self_attn.o_proj.register_forward_hook(_mk_op(pl)))
            i_qh_pre.append(ink_tm.layers[pl].self_attn.q_proj.register_forward_hook(_mk_qp(pl)))
            i_sh_pre.append(ink_tm.layers[pl].self_attn.sink_proj.register_forward_hook(_mk_sp(pl)))

        bank_bsz = 8
        try:
            with torch.no_grad():
                for b_start in range(0, len(bank_specs), bank_bsz):
                    batch_specs = bank_specs[b_start : b_start + bank_bsz]
                    i_o_cap.clear()
                    i_q_cap.clear()
                    i_sink_cap.clear()
                    i_o_cnt.clear()
                    i_q_cnt.clear()
                    i_sink_cnt.clear()
                    inp_b, mask_b, pos_b = _pad_batch_right([s["i_p_ids"] + s["i_c_ids"] for s in batch_specs], ink_pad_id, device)
                    i_nat_b = ink_model.model(
                        input_ids=inp_b,
                        attention_mask=mask_b,
                        position_ids=pos_b,
                        cache=DynamicCache(config=ink_tc),
                        use_cache=True,
                    )
                    i_nll_ora_list = []
                    for bi, spec in enumerate(batch_specs):
                        i_split = len(spec["i_p_ids"])
                        i_t_suf = len(spec["i_c_ids"]) - 1
                        i_last_h = i_nat_b.last_hidden_state[bi, i_split : i_split + i_t_suf, :].detach()
                        i_ora_logits = ink_model.logit_softcap(
                            ink_model.lm_head(i_last_h.to(ink_model.lm_head.weight.device)).float()
                        ).to(device)
                        i_targets = torch.tensor(spec["i_c_ids"][1:], dtype=torch.long, device=device)
                        i_nll_ora_list.append(F.cross_entropy(i_ora_logits, i_targets, reduction="none"))

                        i_seam_pos_start = len(spec["e2i_keep"])
                        spec["i_split"] = i_split
                        spec["i_t_suf"] = i_t_suf
                        spec["i_seam_pos_start"] = i_seam_pos_start
                        spec["i_mount_len"] = i_seam_pos_start + int(spec["i_seam"])
                        spec["i_last_hidden"] = i_last_h.to(ink_dtype).cpu()
                        spec["i_o_ora"] = {
                            v: i_o_cap[v][bi, i_split : i_split + i_t_suf, :].detach().to(torch.float16).cpu()
                            for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                        }
                        spec["i_q_suf"] = {
                            v: i_q_cap[v][bi, :, i_split : i_split + i_t_suf, :].permute(1, 0, 2).detach().to(torch.float16).cpu()
                            for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                        }
                        spec["i_sink_suf"] = {
                            v: i_sink_cap[v][bi, i_split : i_split + i_t_suf, :].detach().to(torch.float16).cpu()
                            for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                        }
                        spec["i_pre_body"] = {
                            v: (
                                i_nat_b.cache.layers[v].keys[bi, :, :i_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                                i_nat_b.cache.layers[v].values[bi, :, :i_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                            )
                            for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                        }
                        del i_ora_logits, i_targets
                    del i_nat_b

                    c_inp_b, c_mask_b, c_pos_b = _pad_batch_right([s["i_c_ids"] for s in batch_specs], ink_pad_id, device)
                    i_clean_b = ink_model.model(
                        input_ids=c_inp_b,
                        attention_mask=c_mask_b,
                        position_ids=c_pos_b,
                        use_cache=False,
                    )
                    for bi, spec in enumerate(batch_specs):
                        i_t_suf = spec["i_t_suf"]
                        c_h = i_clean_b.last_hidden_state[bi, :i_t_suf, :].detach()
                        i_clean_logits = ink_model.logit_softcap(
                            ink_model.lm_head(c_h.to(ink_model.lm_head.weight.device)).float()
                        ).to(device)
                        i_targets = torch.tensor(spec["i_c_ids"][1:], dtype=torch.long, device=device)
                        i_nll_clean = F.cross_entropy(i_clean_logits, i_targets, reduction="none")
                        i_nll_ora = i_nll_ora_list[bi]
                        spec["i_w_t"] = compute_prefix_dependence_weights(
                            i_nll_clean, i_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                        ).cpu()
                        spec["i_pct_gt1"] = float(((i_nll_clean - i_nll_ora) > 1.0).float().mean().item() * 100.0)
                        del i_clean_logits, i_targets
                    del i_clean_b, i_nll_ora_list

                    for spec in batch_specs:
                        s_len = spec["i_seam"]
                        s_start = spec["i_seam_pos_start"]
                        s_out = ink_model.model(
                            input_ids=torch.tensor([spec["i_p_ids"][-s_len:]], dtype=torch.long, device=device),
                            position_ids=torch.arange(s_start, s_start + s_len, dtype=torch.long, device=device).unsqueeze(0),
                            cache=DynamicCache(config=ink_tc),
                            use_cache=True,
                        )
                        spec["i_seam_cache"] = _move_cache_tensors(s_out.cache, torch.device("cpu"), clone=False)
                        del s_out
        finally:
            for h in i_oh_pre + i_qh_pre + i_sh_pre:
                h.remove()
        gc.collect()
        torch.cuda.empty_cache()
        _log(f"[Stage-1 Bank Ready] {len(bank_specs)} unaligned teacher items in {time.perf_counter() - t_bank:.1f}s")

        # Optimizer strictly on `ink_spoke` ONLY (per-matrix RMS-scaled AdamW, weight_decay=0.0 on pls_base)
        opt1, base_w_rms_vals = build_scale_normalized_rms_adamw(ink_spoke, cfg)
        all_trainable = list(ink_spoke.parameters())
        _log(
            f"[Scale-Normalized Inkling-Only PLS AdamW] {len(base_w_rms_vals)} PLS matrices | "
            f"w_rms min={min(base_w_rms_vals):.5f} max={max(base_w_rms_vals):.5f} | "
            f"rel_lr_bf16={cfg.pls_base_rel_lr_bf16:.2e} rel_lr_qat={cfg.pls_base_rel_lr_qat:.2e}"
        )

        stage1_total = cfg.stage1_total_steps
        s1_hist: list[dict[str, float]] = []
        pct_gt_1_hist: list[float] = []
        bank_perm = rng.permutation(len(bank_specs))
        bank_cursor = 0
        t_s1 = time.perf_counter()

        def _tile_slice_kv(
            kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
            layers: tuple[int, ...],
            target_len: int,
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            out_m: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for li in layers:
                k_src, v_src = kv_map[li]
                n_src = int(k_src.shape[0])
                idx_t = torch.arange(target_len, dtype=torch.long) % max(1, n_src)
                out_m[li] = (k_src[idx_t].float().to(device), v_src[idx_t].float().to(device))
            return out_m

        e_softcap = e4b_model.config.get_text_config().final_logit_softcapping

        for step in range(start_step, stage1_total + 1):
            in_qat = step > cfg.stage1_bf16_steps
            active_e4b_spoke = e4b_anchor_qat if in_qat else e4b_anchor_bf16
            if not in_qat:
                cur_lr = _cosine_anneal(step, cfg.stage1_bf16_steps, cfg.stage1_bf16_lr, cfg.stage1_bf16_min_lr)
                cur_pls_rel = _cosine_anneal(
                    step, cfg.stage1_bf16_steps, cfg.pls_base_rel_lr_bf16, cfg.pls_base_rel_lr_bf16 * 0.2
                )
            else:
                cur_lr = _cosine_anneal(
                    step - cfg.stage1_bf16_steps, cfg.stage1_qat_steps, cfg.stage1_qat_lr, cfg.stage1_qat_min_lr
                )
                cur_pls_rel = _cosine_anneal(
                    step - cfg.stage1_bf16_steps,
                    cfg.stage1_qat_steps,
                    cfg.pls_base_rel_lr_qat,
                    cfg.pls_base_rel_lr_qat * 0.25,
                )
            for pg in opt1.param_groups:
                pg["lr"] = cur_lr if pg["group_kind"] == "residual" else (cur_pls_rel * pg["w_rms"])

            if bank_cursor >= len(bank_perm):
                bank_perm = rng.permutation(len(bank_specs))
                bank_cursor = 0
            item_idx = int(bank_perm[bank_cursor])
            wrong_idx = (item_idx + 1) % len(bank_specs)
            bank_cursor += 1
            item = bank_specs[item_idx]
            wrong_item = bank_specs[wrong_idx]

            ink_spoke.train()
            opt1.zero_grad(set_to_none=True)

            block_is_e2i = (((step - 1) // 25) % 2) == 0
            run_e2i = (not low_vram_mode) or block_is_e2i
            run_i2e = (not low_vram_mode) or (not block_is_e2i)
            dir_weight = 0.5 if (run_e2i and run_i2e) else 1.0

            loss_parts: list[float] = []
            kl_m_parts: list[float] = []
            kl_w_parts: list[float] = []
            vratio_parts: list[float] = []
            e2i_kl_m_val: float | None = None
            e2i_kl_w_val: float | None = None
            i2e_kl_m_val: float | None = None
            i2e_kl_w_val: float | None = None

            if run_e2i:
                _ensure_e4b_resident(False)
                # --- Direction 1: Frozen E4B -> Hub -> Inkling ---
                e2i_keep = item["e2i_keep"]
                l_a = len(e2i_keep)
                i_c_ids = item["i_c_ids"]
                i_t_suf = item["i_t_suf"]
                i_split = item["i_split"]
                i_seam = item["i_seam"]
                i_ns_len = max(1, i_split - i_seam)
                i_mount_len = item["i_mount_len"]
                i_w_t = item["i_w_t"].to(device)

                e_pre_cut = {
                    li: (
                        item["e_pre_body"][li][0][e2i_keep].float().to(device),
                        item["e_pre_body"][li][1][e2i_keep].float().to(device),
                    )
                    for li in E4B_GLOBAL_LAYERS
                }
                i_pre_full = {
                    v: (item["i_pre_body"][v][0].float().to(device), item["i_pre_body"][v][1].float().to(device))
                    for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                }
                i_pre_ns = {v: (i_pre_full[v][0][:i_ns_len], i_pre_full[v][1][:i_ns_len]) for v in INKLING_GLOBAL_VIRTUAL_LAYERS}
                i_q_suf = {v: q.float().to(device) for v, q in item["i_q_suf"].items()}
                i_sink_suf = {v: sk.float().to(device) for v, sk in item["i_sink_suf"].items()}
                i_o_ora = {v: o.float().to(device) for v, o in item["i_o_ora"].items()}

                with torch.no_grad():
                    i_ora_logits = ink_model.logit_softcap(
                        ink_model.lm_head(item["i_last_hidden"].to(ink_model.lm_head.weight.device)).float()
                    ).to(device)
                    can_e2i = active_e4b_spoke.write_to_canonical(e_pre_cut, quantize_3bit_ste=in_qat)

                ink_hat = ink_spoke.read_from_canonical(can_e2i)
                i_mount_cache, i_full_past, i_swa_past = _mount_inkling_spliced_cache(
                    seam_cache=item["i_seam_cache"],
                    transferred_global_kv=ink_hat,
                    hdr_global_kv=None,
                    total_len=i_mount_len,
                    model_dtype=ink_dtype,
                    device=device,
                    clone_cache=True,
                    splice_seam=True,
                )
                i_seam_k_det = {
                    v: i_mount_cache.layers[v].keys[0, :, l_a:, :].detach().permute(1, 0, 2).float()
                    for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                }
                i_seam_v_det = {
                    v: i_mount_cache.layers[v].values[0, :, l_a:, :].detach().permute(1, 0, 2).float()
                    for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                }

                i_o_cap.clear()
                i_o_cnt.clear()
                i_oh_m = []
                for pl in (5, 11, 17, 23):
                    def _mk_om(p_l: int):
                        def _hk(_m: Any, _i: Any, out: Any) -> None:
                            c = i_o_cnt.get(p_l, 0)
                            i_o_cnt[p_l] = c + 1
                            vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                            if c < len(vs):
                                i_o_cap[vs[c]] = out.to(device)
                        return _hk
                    i_oh_m.append(ink_tm.layers[pl].self_attn.o_proj.register_forward_hook(_mk_om(pl)))
                try:
                    i_c_t = torch.tensor([i_c_ids], dtype=torch.long, device=device)
                    i_pos = torch.arange(i_full_past, i_full_past + len(i_c_ids), dtype=torch.long, device=device).unsqueeze(0)
                    i_masks = _make_inkling_hybrid_masks(len(i_c_ids), i_full_past, i_swa_past, device, ink_dtype)
                    i_sp_out = ink_model(
                        input_ids=i_c_t,
                        attention_mask=i_masks,
                        position_ids=i_pos,
                        cache=i_mount_cache,
                        use_cache=True,
                    )
                    i_o_mounted = {v: i_o_cap[v][0, :i_t_suf, :].float() for v in INKLING_GLOBAL_VIRTUAL_LAYERS}
                finally:
                    for h in i_oh_m:
                        h.remove()

                i_kl_mounted = compute_weighted_logit_kl_loss(i_sp_out.logits[0, :i_t_suf, :].to(device), i_ora_logits, i_w_t)
                with torch.no_grad():
                    e_wrong_cut = _tile_slice_kv(wrong_item["e_pre_body"], E4B_GLOBAL_LAYERS, l_a)
                    ink_hat_wrong = ink_spoke.read_from_canonical(
                        active_e4b_spoke.write_to_canonical(e_wrong_cut, quantize_3bit_ste=in_qat)
                    )
                    i_wrong_cache, _, _ = _mount_inkling_spliced_cache(
                        seam_cache=item["i_seam_cache"],
                        transferred_global_kv=ink_hat_wrong,
                        hdr_global_kv=None,
                        total_len=i_mount_len,
                        model_dtype=ink_dtype,
                        device=device,
                        clone_cache=True,
                        splice_seam=True,
                    )
                    i_wrong_out = ink_model(
                        input_ids=i_c_t,
                        attention_mask=i_masks,
                        position_ids=i_pos,
                        cache=i_wrong_cache,
                        use_cache=False,
                    )
                    i_kl_wrong = compute_weighted_logit_kl_loss(
                        i_wrong_out.logits[0, :i_t_suf, :].to(device), i_ora_logits, i_w_t
                    )
                    del i_wrong_out, i_wrong_cache, ink_hat_wrong, e_wrong_cut

                i_lkl_contrast = wrong_cartridge_contrastive_kl_margin_loss(
                    i_kl_mounted,
                    i_kl_wrong.detach(),
                    margin=cfg.contrastive_margin,
                    lambda_margin=cfg.lambda_contrastive_margin,
                )

                ink_self_hat = ink_spoke.read_from_canonical(
                    ink_spoke.write_to_canonical(i_pre_ns, quantize_3bit_ste=in_qat)
                )
                i_w_norm = i_w_t.sum().clamp_min(1.0)
                i_wo = torch.zeros((), device=device)
                i_ocos = torch.zeros((), device=device)
                i_vconc = torch.zeros((), device=device)
                i_vratio_acc = 0.0
                for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS:
                    kh_p, vh_p = ink_hat[v_idx]
                    kn_full, vn_full = i_pre_full[v_idx]
                    wo_l, p_nat_i = unpooled_coupled_attn_output_wo_loss(
                        i_q_suf[v_idx],
                        torch.cat([kh_p, i_seam_k_det[v_idx]], dim=0),
                        torch.cat([vh_p, i_seam_v_det[v_idx]], dim=0),
                        i_q_suf[v_idx],
                        kn_full,
                        vn_full,
                        ink_wo_f32[v_idx],
                        lambda_cos=0.25,
                        sink_logits=i_sink_suf[v_idx],
                        token_weights=i_w_t,
                        scale=ink_scales[v_idx],
                    )
                    i_wo = i_wo + wo_l
                    vc_l, vc_d = attention_weighted_v_concentration_loss(
                        p_nat_i[:, :, :, :i_ns_len],
                        ink_self_hat[v_idx][1],
                        i_pre_ns[v_idx][1],
                        ink_wo_f32[v_idx],
                    )
                    i_vconc = i_vconc + vc_l
                    i_vratio_acc += vc_d["v_err_concentration_ratio"]
                    i_ocos = i_ocos + (((1.0 - F.cosine_similarity(i_o_mounted[v_idx], i_o_ora[v_idx], dim=-1)) * i_w_t).sum() / i_w_norm)

                n_iv = float(len(INKLING_GLOBAL_VIRTUAL_LAYERS))
                loss_e2i = (
                    cfg.lambda_logit_kl * i_lkl_contrast
                    + cfg.lambda_coupled_wo * (i_wo / n_iv)
                    + cfg.lambda_v_conc * (i_vconc / n_iv)
                    + cfg.lambda_o_cos * (i_ocos / n_iv)
                )
                (dir_weight * loss_e2i).backward()
                e2i_kl_m_val = float(i_kl_mounted.item())
                e2i_kl_w_val = float(i_kl_wrong.item())
                loss_parts.append(float(loss_e2i.item()))
                kl_m_parts.append(e2i_kl_m_val)
                kl_w_parts.append(e2i_kl_w_val)
                vratio_parts.append(i_vratio_acc / n_iv)
                del i_sp_out, i_mount_cache, i_o_mounted, i_ora_logits, ink_hat, ink_self_hat

            if run_i2e:
                _ensure_e4b_resident(True)
                # --- Direction 2: Inkling -> Hub -> Frozen E4B ---
                # Backprops through FROZEN active_e4b_spoke.read_from_canonical into ink_spoke.write!
                i2e_keep = item["i2e_keep"]
                l_b = len(i2e_keep)
                e_c_ids = item["e_c_ids"]
                e_t_suf = item["e_t_suf"]
                e_seam = item["e_seam"]
                e_mount_len = item["e_mount_len"]
                e_w_t = item["e_w_t"].to(device)

                i_pre_cut = {
                    v: (
                        item["i_pre_body"][v][0][i2e_keep].float().to(device),
                        item["i_pre_body"][v][1][i2e_keep].float().to(device),
                    )
                    for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                }
                e_pre_hdr = {
                    li: (k.to(device=device, dtype=e4b_dtype), v.to(device=device, dtype=e4b_dtype))
                    for li, (k, v) in item["e_pre_hdr"].items()
                }
                e_cos_b = item["e_cos_body"].float().to(device)
                e_sin_b = item["e_sin_body"].float().to(device)
                e_q_nat = {li: q.float().to(device) for li, q in item["e_q_suf_nat"].items()}
                e_q_hat = {li: q.float().to(device) for li, q in item["e_q_suf_hat"].items()}
                e_nat_post = {li: (k.float().to(device), v.float().to(device)) for li, (k, v) in item["e_nat_post"].items()}
                e_o_ora = {li: o.float().to(device) for li, o in item["e_o_ora"].items()}

                with torch.no_grad():
                    e_ora_logits = _e4b_logits_from_hidden(e4b_model, item["e_last_hidden"].to(device))

                can_i2e = ink_spoke.write_to_canonical(i_pre_cut, quantize_3bit_ste=in_qat)
                e4b_hat = active_e4b_spoke.read_from_canonical(can_i2e)
                e_seam_gpu = _move_cache_tensors(item["e_seam_cache"], device, clone=True)
                e_mount_cache = _mount_e4b_spliced_cache(
                    e4b_adapter=e4b_adapter,
                    e4b_tc=e4b_tc,
                    seam_cache=e_seam_gpu,
                    transferred_kv=e4b_hat,
                    hdr_kv=e_pre_hdr,
                    cos_body=e_cos_b,
                    sin_body=e_sin_b,
                    model_dtype=e4b_dtype,
                    device=device,
                )
                e_hat_spliced_3d = {}
                for li in E4B_GLOBAL_LAYERS:
                    kh, vh = e4b_hat[li]
                    kp = apply_rotary_pos_emb_torch(kh, e_cos_b, e_sin_b, sign=+1.0)
                    kh_h, vh_h = e_pre_hdr[li]
                    sk = e_seam_gpu.layers[li].keys.detach()[0].permute(1, 0, 2).float()
                    sv = e_seam_gpu.layers[li].values.detach()[0].permute(1, 0, 2).float()
                    e_hat_spliced_3d[li] = (
                        torch.cat([kh_h[0].permute(1, 0, 2).float(), kp.float(), sk], dim=0),
                        torch.cat([vh_h[0].permute(1, 0, 2).float(), vh.float(), sv], dim=0),
                    )

                e_o_cap.clear()
                e_oh_m = [
                    e4b_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: e_o_cap.__setitem__(l_i, o))
                    for li in E4B_GLOBAL_LAYERS
                ]
                try:
                    e_c_t = torch.tensor([e_c_ids], dtype=torch.long, device=device)
                    e_pos = torch.arange(e_mount_len, e_mount_len + len(e_c_ids), dtype=torch.long, device=device).unsqueeze(0)
                    e_cpos = torch.arange(e_mount_len, e_mount_len + len(e_c_ids), dtype=torch.long, device=device)
                    e_amask = _make_e4b_hybrid_mask_for_eval(len(e_c_ids), e_mount_len, e_seam, device)
                    e_sp_out = e4b_model.model(
                        input_ids=e_c_t,
                        attention_mask=e_amask,
                        position_ids=e_pos,
                        cache_position=e_cpos,
                        past_key_values=e_mount_cache,
                        use_cache=False,
                    )
                    e_o_mounted = {li: e_o_cap[li][0, :e_t_suf, :].float() for li in E4B_GLOBAL_LAYERS}
                finally:
                    for h in e_oh_m:
                        h.remove()
                del e_mount_cache

                e_kl_mounted = _chunked_lm_head_weighted_kl(
                    e_sp_out.last_hidden_state[0, :e_t_suf, :],
                    e4b_model.lm_head,
                    e_ora_logits,
                    e_w_t,
                    softcap=e_softcap,
                )
                del e_sp_out
                with torch.no_grad():
                    i_wrong_cut = _tile_slice_kv(wrong_item["i_pre_body"], INKLING_GLOBAL_VIRTUAL_LAYERS, l_b)
                    e4b_hat_wrong = active_e4b_spoke.read_from_canonical(
                        ink_spoke.write_to_canonical(i_wrong_cut, quantize_3bit_ste=in_qat)
                    )
                    e_wrong_cache = _mount_e4b_spliced_cache(
                        e4b_adapter=e4b_adapter,
                        e4b_tc=e4b_tc,
                        seam_cache=e_seam_gpu,
                        transferred_kv=e4b_hat_wrong,
                        hdr_kv=e_pre_hdr,
                        cos_body=e_cos_b,
                        sin_body=e_sin_b,
                        model_dtype=e4b_dtype,
                        device=device,
                    )
                    e_wrong_out = e4b_model.model(
                        input_ids=e_c_t,
                        attention_mask=e_amask,
                        position_ids=e_pos,
                        cache_position=e_cpos,
                        past_key_values=e_wrong_cache,
                        use_cache=False,
                    )
                    e_kl_wrong = _chunked_lm_head_weighted_kl(
                        e_wrong_out.last_hidden_state[0, :e_t_suf, :],
                        e4b_model.lm_head,
                        e_ora_logits,
                        e_w_t,
                        softcap=e_softcap,
                    )
                    del e_wrong_out, e_wrong_cache, e4b_hat_wrong, i_wrong_cut, e_ora_logits

                e_lkl_contrast = wrong_cartridge_contrastive_kl_margin_loss(
                    e_kl_mounted,
                    e_kl_wrong.detach(),
                    margin=cfg.contrastive_margin,
                    lambda_margin=cfg.lambda_contrastive_margin,
                )

                e_w_norm = e_w_t.sum().clamp_min(1.0)
                e_wo = torch.zeros((), device=device)
                e_ocos = torch.zeros((), device=device)
                for li in E4B_GLOBAL_LAYERS:
                    kh_sp, vh_sp = e_hat_spliced_3d[li]
                    kn_full, vn_full = e_nat_post[li]
                    wo_l, _ = unpooled_coupled_attn_output_wo_loss(
                        e_q_hat[li],
                        kh_sp,
                        vh_sp,
                        e_q_nat[li],
                        kn_full,
                        vn_full,
                        e4b_wo_f32[li],
                        lambda_cos=0.25,
                        sink_logits=None,
                        token_weights=e_w_t,
                        scale=e4b_scales[li],
                    )
                    e_wo = e_wo + wo_l
                    e_ocos = e_ocos + (((1.0 - F.cosine_similarity(e_o_mounted[li], e_o_ora[li], dim=-1)) * e_w_t).sum() / e_w_norm)

                n_ev = float(len(E4B_GLOBAL_LAYERS))
                loss_i2e = (
                    cfg.lambda_logit_kl * e_lkl_contrast
                    + cfg.lambda_coupled_wo * (e_wo / n_ev)
                    + cfg.lambda_o_cos * (e_ocos / n_ev)
                )
                (dir_weight * loss_i2e).backward()
                i2e_kl_m_val = float(e_kl_mounted.item())
                i2e_kl_w_val = float(e_kl_wrong.item())
                loss_parts.append(float(loss_i2e.item()))
                kl_m_parts.append(i2e_kl_m_val)
                kl_w_parts.append(i2e_kl_w_val)
                del e_seam_gpu, e_o_mounted, e_hat_spliced_3d, e4b_hat

            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            opt1.step()
            ink_spoke.clamp_fc2_()

            step_l = float(np.mean(loss_parts))
            step_kl_m = float(np.mean(kl_m_parts))
            step_kl_w = float(np.mean(kl_w_parts))
            step_vratio = float(np.mean(vratio_parts)) if vratio_parts else float("nan")
            pct_gt_1_hist.append(0.5 * (item["i_pct_gt1"] + item["e_pct_gt1"]))
            s1_hist.append(
                {
                    "loss": step_l,
                    "kl_mounted": step_kl_m,
                    "kl_wrong": step_kl_w,
                    "e2i_kl_mounted": e2i_kl_m_val if e2i_kl_m_val is not None else float("nan"),
                    "e2i_kl_wrong": e2i_kl_w_val if e2i_kl_w_val is not None else float("nan"),
                    "i2e_kl_mounted": i2e_kl_m_val if i2e_kl_m_val is not None else float("nan"),
                    "i2e_kl_wrong": i2e_kl_w_val if i2e_kl_w_val is not None else float("nan"),
                    "v_err_concentration_ratio": step_vratio,
                }
            )

            if step == start_step or step % 25 == 0 or step == cfg.stage1_bf16_steps or step == stage1_total:
                tag = "3bit-QAT" if in_qat else "BF16"
                e2i_str = f"{e2i_kl_m_val:.3f}/{e2i_kl_w_val:.3f}" if e2i_kl_m_val is not None else "skip"
                i2e_str = f"{i2e_kl_m_val:.3f}/{i2e_kl_w_val:.3f}" if i2e_kl_m_val is not None else "skip"
                vc_str = f"{step_vratio:.4f}" if not math.isnan(step_vratio) else "skip"
                _log(
                    f"[Stage-1] step {step:3d}/{stage1_total} ({tag}) lr={cur_lr:.2e} loss={step_l:.4f} "
                    f"| E2I kl={e2i_str} | I2E kl={i2e_str} "
                    f"| v_conc={vc_str} ({time.perf_counter() - t_s1:.1f}s)"
                )

            if step == cfg.stage1_bf16_steps:
                torch.save(ink_spoke.export_checkpoint(step=step, precision="bf16"), ink_bf16_path)
                if on_commit is not None:
                    on_commit()
                _log(f"[Pre-QAT Checkpoint Saved] {ink_bf16_path.name}")

        torch.save(ink_spoke.export_checkpoint(step=stage1_total, precision="3bit"), ink_qat_path)
        if on_commit is not None:
            on_commit()
        _log(f"[Final 3-bit QAT Checkpoint Saved] {ink_qat_path.name}")

        # Verify FROZEN E4B anchor SHA-256 is 100% UNCHANGED after training!
        e4b_bf16_sha_after = compute_module_weights_sha256(e4b_anchor_bf16)
        e4b_qat_sha_after = compute_module_weights_sha256(e4b_anchor_qat)
        assert e4b_bf16_sha_before == e4b_bf16_sha_after, "CRITICAL: Frozen E4B BF16 anchor mutated!"
        assert e4b_qat_sha_before == e4b_qat_sha_after, "CRITICAL: Frozen E4B QAT3bit anchor mutated!"
        _log("[Frozen Anchor Verified] Post-training E4B bf16 & qat3bit SHA-256 IDENTICAL (0 bits mutated).")

        train_summary = {
            "schema": "kvhawk.v244b_star_inkling/train_v1",
            "gpu_name": gpu_name,
            "anchor_dir": str(anchor_dir),
            "inkling_model_id": INKLING_MODEL_ID,
            "inkling_star_layer_groups": [list(g) for g in INKLING_STAR_LAYER_GROUPS],
            "hub_num_bands": HUB_NUM_BANDS,
            "hub_dim": HUB_DIM,
            "e4b_bf16_sha256": e4b_bf16_sha_after,
            "e4b_qat_sha256": e4b_qat_sha_after,
            "e4b_frozen_verified": True,
            "qwen3_loaded_during_training": False,
            "phase0_e2i": phase0_e2i,
            "phase0_i2e": phase0_i2e,
            "phase0_hub_align": phase0_hub_align,
            "stage1_loss_start": round(s1_hist[0]["loss"], 4),
            "stage1_loss_end": round(s1_hist[-1]["loss"], 4),
            "stage1_mean_wt_pct_gt_1": round(float(np.mean(pct_gt_1_hist)), 2),
            "train_elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        (output_dir / "v244b_star_inkling_train_summary.json").write_text(
            json.dumps(train_summary, indent=2), encoding="utf-8"
        )
        if on_commit is not None:
            on_commit()

        del bank_specs, opt1, ink_spoke, e4b_wo_f32, ink_wo_f32, e4b_gram, ink_gram, corpus
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Phase 2: Locked `v2.2.8-eval-rev5`
    #   Part A: `E4B <-> Inkling` (bf16 & 3bit) while E4B is loaded
    #   Part B: Unload E4B -> load FROZEN `Qwen/Qwen3-8B` + `v243b_qwen3` ->
    #           ZERO-SHOT `Qwen3-8B <-> Inkling` (bf16 & 3bit, 0 steps!)
    # ------------------------------------------------------------------
    e4b_anchor_bf16.cpu()
    e4b_anchor_qat.cpu()
    e4b_spokes = {"bf16": e4b_anchor_bf16, "3bit": e4b_anchor_qat}
    ink_spokes = {
        "bf16": GroupedBandPLSResidualSpoke.from_checkpoint(torch.load(ink_bf16_path, map_location="cpu", weights_only=False)),
        "3bit": GroupedBandPLSResidualSpoke.from_checkpoint(torch.load(ink_qat_path, map_location="cpu", weights_only=False)),
    }
    q3_spokes = {
        "bf16": GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / "v243b_qwen3_bf16.pt", map_location="cpu", weights_only=False)
        ),
        "3bit": GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / "v243b_qwen3_qat3bit.pt", map_location="cpu", weights_only=False)
        ),
    }

    semantic_cf_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    all_tasks = (
        [("semantic_cf", t) for t in semantic_cf_tasks]
        + [("code_qa", t) for t in code_tasks]
        + [("multiturn", t) for t in mt_tasks]
    )
    unique_eval_texts = _collect_unique_eval_donor_texts(all_tasks)

    output_jsonl = output_dir / "v244b_star_inkling_strict_examples.jsonl"
    output_json = output_dir / "v244b_star_inkling_strict_report.json"
    output_md = output_dir / "V244B_STAR_INKLING_STRICT_REPORT.md"
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("", encoding="utf-8")

    directions: dict[str, Any] = {}
    any_disq = False
    shared_wire_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}

    def _run_pair_direction(
        dir_name: str,
        donor_family: str,
        target_family: str,
        donor_model: Any | None,
        donor_tok: Any,
        donor_spokes_d: dict[str, Any],
        target_model: Any,
        target_tok: Any,
        target_spokes_d: dict[str, Any],
        target_hdr_kv: dict[int, tuple[Any, Any]],
        e4b_adp: Any | None,
    ) -> None:
        nonlocal any_disq
        ora_ref: dict[int, tuple[Any, Any, list[int]]] = {}
        stat_cache: dict[tuple[str, int], dict[str, Any]] = {}
        bf16_res = _eval_single_direction_rev5(
            dir_name=dir_name,
            precision_mode="bf16",
            donor_family=donor_family,
            target_family=target_family,
            donor_model=donor_model,
            donor_tok=donor_tok,
            donor_spokes=donor_spokes_d,
            target_model=target_model,
            target_tok=target_tok,
            target_spokes=target_spokes_d,
            target_hdr_kv=target_hdr_kv,
            e4b_adapter=e4b_adp,
            all_tasks=all_tasks,
            n_sem=len(semantic_cf_tasks),
            n_code=len(code_tasks),
            n_mt=len(mt_tasks),
            seam_tokens=cfg.seam_tokens,
            output_jsonl=output_jsonl,
            device=device,
            gpu_sku=gpu_name,
            oracle_ref=ora_ref,
            static_arm_cache=stat_cache,
            donor_wire_cache=shared_wire_cache,
        )
        if on_commit is not None:
            on_commit()
        bit3_res = _eval_single_direction_rev5(
            dir_name=dir_name,
            precision_mode="3bit",
            donor_family=donor_family,
            target_family=target_family,
            donor_model=donor_model,
            donor_tok=donor_tok,
            donor_spokes=donor_spokes_d,
            target_model=target_model,
            target_tok=target_tok,
            target_spokes=target_spokes_d,
            target_hdr_kv=target_hdr_kv,
            e4b_adapter=e4b_adp,
            all_tasks=all_tasks,
            n_sem=len(semantic_cf_tasks),
            n_code=len(code_tasks),
            n_mt=len(mt_tasks),
            seam_tokens=cfg.seam_tokens,
            output_jsonl=output_jsonl,
            device=device,
            gpu_sku=gpu_name,
            oracle_ref=ora_ref,
            static_arm_cache=stat_cache,
            donor_wire_cache=shared_wire_cache,
        )
        if on_commit is not None:
            on_commit()
        for r in (bf16_res, bit3_res):
            for rec in r["arms"].values():
                if rec["soft_prompt_overfit_check"]["disqualified"]:
                    any_disq = True
        directions[dir_name] = {
            "bf16": bf16_res,
            "3bit": bit3_res,
            "bf16_vs_3bit_delta": strict_eval.compute_bf16_vs_3bit_delta(bf16_res, bit3_res),
        }

    # --- Phase 2A: E4B <-> Inkling ---
    _ensure_e4b_resident(True)
    _, e4b_hdr_kv = _capture_e4b_static_header_kv(e4b_model, e4b_tok, device)
    e4b_hdr_kv_cpu = {li: (k.cpu(), v.cpu()) for li, (k, v) in e4b_hdr_kv.items()}
    if low_vram_mode:
        shared_wire_cache.update(
            _precompute_donor_canonical_wire_cache(
                donor_family="e4b",
                donor_model=e4b_model,
                donor_tok=e4b_tok,
                donor_spokes=e4b_spokes,
                unique_texts=unique_eval_texts,
                device=device,
            )
        )
        _ensure_e4b_resident(False)

    if ink_model is None:
        ink_model, ink_tok, ink_geo, ink_meta = _load_inkling_resident()
    _, ink_hdr_kv = _capture_inkling_static_header_kv(ink_model, ink_tok, device)
    if low_vram_mode:
        shared_wire_cache.update(
            _precompute_donor_canonical_wire_cache(
                donor_family="inkling",
                donor_model=ink_model,
                donor_tok=ink_tok,
                donor_spokes=ink_spokes,
                unique_texts=unique_eval_texts,
                device=device,
            )
        )

    _run_pair_direction(
        "E4B->Inkling",
        "e4b",
        "inkling",
        None if low_vram_mode else e4b_model,
        e4b_tok,
        e4b_spokes,
        ink_model,
        ink_tok,
        ink_spokes,
        ink_hdr_kv,
        e4b_adapter,
    )

    if low_vram_mode:
        del ink_model, ink_hdr_kv
        gc.collect()
        torch.cuda.empty_cache()
        _ensure_e4b_resident(True)
        e4b_hdr_kv = {li: (k.to(device), v.to(device)) for li, (k, v) in e4b_hdr_kv_cpu.items()}

    _run_pair_direction(
        "Inkling->E4B",
        "inkling",
        "e4b",
        None if low_vram_mode else ink_model,
        ink_tok,
        ink_spokes,
        e4b_model,
        e4b_tok,
        e4b_spokes,
        e4b_hdr_kv,
        e4b_adapter,
    )

    # --- Unload E4B permanently, load FROZEN Qwen/Qwen3-8B for ZERO-SHOT Qwen3 <-> Inkling ---
    _log("[Phase 2B] Unloading E4B permanently and loading FROZEN Qwen/Qwen3-8B for ZERO-SHOT eval...")
    del e4b_model, e4b_tm, e4b_adapter, e4b_hdr_kv, e4b_hdr_kv_cpu
    gc.collect()
    torch.cuda.empty_cache()

    q3_model, q3_tok, q3_meta = load_qwen3_bf16(QWEN3_MODEL_ID, device)
    _, q3_hdr_kv = _capture_qwen3_static_header_kv(q3_model, q3_tok, device)

    if low_vram_mode:
        shared_wire_cache.update(
            _precompute_donor_canonical_wire_cache(
                donor_family="qwen3",
                donor_model=q3_model,
                donor_tok=q3_tok,
                donor_spokes=q3_spokes,
                unique_texts=unique_eval_texts,
                device=device,
            )
        )

    _run_pair_direction(
        "Inkling->Qwen3-8B",
        "inkling",
        "qwen3",
        None if low_vram_mode else ink_model,
        ink_tok,
        ink_spokes,
        q3_model,
        q3_tok,
        q3_spokes,
        q3_hdr_kv,
        None,
    )

    if low_vram_mode:
        del q3_model, q3_hdr_kv
        gc.collect()
        torch.cuda.empty_cache()
        ink_model, ink_tok, _, _ = _load_inkling_resident()
        _, ink_hdr_kv = _capture_inkling_static_header_kv(ink_model, ink_tok, device)

    _run_pair_direction(
        "Qwen3-8B->Inkling",
        "qwen3",
        "inkling",
        None if low_vram_mode else q3_model,
        q3_tok,
        q3_spokes,
        ink_model,
        ink_tok,
        ink_spokes,
        ink_hdr_kv,
        None,
    )

    latency_table = strict_eval.benchmark_context_scaling_latency(
        num_global_bands=HUB_NUM_BANDS,
        target_layers=len(INKLING_GLOBAL_VIRTUAL_LAYERS),
        spoke=ink_spokes["3bit"].to(device),
        device=device,
        seam_tokens=cfg.seam_tokens,
    )
    report = {
        "schema": strict_eval.EVAL_SCHEMA_VERSION,
        "experiment": "v2.4.4b-star-inkling-frozen-v243b-hub",
        "mode": "live_gpu_zero_shot_star_topology",
        "gpu_sku": gpu_name,
        "status": "FAIL" if any_disq else "PASS",
        "disqualification_reason": "Soft-Prompt Overfit" if any_disq else None,
        "zero_shot_cross_family_pairs": ["Qwen3-8B->Inkling", "Inkling->Qwen3-8B"],
        "qwen3_meta": q3_meta,
        "task_families": {
            "track_a_semantic_cf_count": len(semantic_cf_tasks),
            "track_b_code_qa_count": len(code_tasks),
            "semantic_cf_count": len(semantic_cf_tasks),
            "unseen_repo_code_qa_count": len(code_tasks),
            "multiturn_carryover_count": len(mt_tasks),
        },
        "track_separation": strict_eval._build_track_separation_summary(directions),
        "directions": directions,
        "context_scaling_latency": latency_table,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    strict_eval.write_markdown_report(report, output_md)
    if on_commit is not None:
        on_commit()

    grade_script = _REPO_ROOT / "scripts" / "grade_v228_phase2.py"
    if grade_script.exists():
        for base_arm in ("wrong_cartridge", "seam_only"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(grade_script),
                    "--jsonl",
                    str(output_jsonl),
                    "--eval-script",
                    str(_REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"),
                    "--baseline-arm",
                    base_arm,
                ],
                cwd=str(_REPO_ROOT),
                check=False,
            )
            _log(f"[grade_v228_phase2 baseline={base_arm}] exit={proc.returncode}")

    _log(f"Finished v2.4.4b Star-Hub Inkling in {time.perf_counter() - t_start:.1f}s | eval_status={report['status']}")
    return {"train": train_summary, "eval": report}


def main() -> None:
    p = argparse.ArgumentParser(
        description="KVHawk v2.4.4b Scale-Normalized Star-Hub Inkling onto FROZEN 6-band v2.4.3b PLS Hub"
    )
    p.add_argument("--dry-run-cpu", "--synthetic-dry-run", dest="dry_run_cpu", action="store_true")
    p.add_argument("--anchor-dir", type=Path, default=None, help="Directory containing frozen v243b_{e4b,qwen3}_{bf16,qat3bit}.pt")
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/v244b_star_inkling_run"))
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--ridge-reg", type=float, default=1e-2)
    p.add_argument("--stage1-bank-size", type=int, default=256)
    p.add_argument("--stage1-bf16-steps", type=int, default=500)
    p.add_argument("--stage1-qat-steps", type=int, default=300)
    p.add_argument("--resume-from-step500", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume-dir", type=Path, default=None)
    args = p.parse_args()

    if args.dry_run_cpu:
        run_synthetic_dry_run(output_json=args.output_json, output_dir=args.output_dir, anchor_dir=args.anchor_dir)
        return

    if args.anchor_dir is None:
        p.error("--anchor-dir is required for live GPU mode (must contain frozen v243b_{e4b,qwen3}_{bf16,qat3bit}.pt)")

    cfg = V244bStarConfig(
        ridge_reg=float(args.ridge_reg),
        stage1_bank_size=int(args.stage1_bank_size),
        stage1_bf16_steps=int(args.stage1_bf16_steps),
        stage1_qat_steps=int(args.stage1_qat_steps),
    )
    run_live_v244b(
        anchor_dir=args.anchor_dir,
        output_dir=args.output_dir,
        cfg=cfg,
        resume_from_step500=bool(args.resume_from_step500),
        eval_only=bool(args.eval_only),
        resume_dir=args.resume_dir,
    )


if __name__ == "__main__":
    main()
