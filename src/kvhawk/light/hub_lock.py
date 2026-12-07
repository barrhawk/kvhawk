"""KVHawk v2.4.5 — Hub-Locked Star-Topology Primitives (`hub_lock.py`).

Fixes the two exact bottlenecks diagnosed from Qualia Blackwell Runs 2 & 3:
  1. `Q3.read` `out_scale` blowup (`v2.4.3b-fix` set `Q3 read_v[5]=8.23` and
     `Q3 read_k[0]=3.07`, causing an 8.2x effective LR overshoot on Qwen3 while
     `E4B read_k=0.1068` rescued Q3->E4B from 0%->60%). `safe_residual_out_scale()`
     caps `out_scale <= 1.0`, preserving `E4B=0.1068` AND restoring `Q3=1.0`.
  2. Two-hop zero-shot gauge drift in `v2.4.4` (`+0.87/+1.18 nats` zero-shot KL
     between Qwen3 and Llama-3.1, but 0-4% top-1 EM) via the 3-part Hub-Lock recipe:
       (A) Anchored + directional hub gauge-lock (`MSE + cosine` on canonical hub K/V).
       (B) Attention-weighted error budgeting (`E4B` per-token attention mass weighting
           + receiver `attn_out_cos` boost) so 3-bit noise shifts onto filler tokens.
       (C) Noisy-hub read hardening (calibrated relative Gaussian + structured
           low-rank jitter injected before `spoke.read` during training).

Strictly `ZERO_TORCH_OK` at module import time: `torch` is imported lazily inside
tensor-operating functions only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HubLockConfig:
    """Hyperparameters for v2.4.5 3-part Hub-Locked Star-Topology training."""

    max_residual_out_scale: float = 1.0
    lambda_gauge_mse: float = 0.50
    lambda_gauge_cos: float = 0.50
    lambda_moment_tether: float = 0.15
    lambda_o_cos_boost: float = 1.50
    attn_weight_uniform_mix: float = 0.35
    attn_weight_temperature: float = 1.0
    attn_weight_max_clip: float = 6.0
    read_noise_warmup_steps: int = 100
    read_noise_rel_std_bf16: float = 0.08
    read_noise_rel_std_qat: float = 0.12
    read_noise_rank_mix: float = 0.35
    gauge_batch_size: int = 256


def safe_residual_out_scale(
    sigma_target: float,
    flat_dim: int,
    *,
    base_out_scale: float = 1.0,
    max_out_scale: float = 1.0,
    min_coord_rms: float = 1e-3,
) -> float:
    """Compute bounded residual MLP output scale.

    For small-sigma targets (`E4B` K: `sigma=3.42, flat_dim=4096` -> `2*coord_rms=0.1068`),
    shrinks `out_scale` so the zero-init MLP cannot swamp low-norm keys.
    For high-sigma targets (`Qwen3` band-5 V: `2*coord_rms=8.23`), caps at `max_out_scale`
    (`1.0`) so `read_mlp` never suffers an 8x effective LR blowup.
    """
    coord_rms = max(float(sigma_target) / math.sqrt(max(1.0, float(flat_dim))), float(min_coord_rms))
    raw_scale = 2.0 * coord_rms * float(base_out_scale)
    return float(min(float(max_out_scale), raw_scale))


def hub_read_noise_schedule(
    step: int,
    bf16_steps: int,
    qat_steps: int,
    cfg: HubLockConfig | None = None,
) -> float:
    """Smooth relative perturbation std schedule for Noisy-Hub Read Hardening."""
    c = cfg or HubLockConfig()
    if step <= 0:
        return 0.0
    if step <= bf16_steps:
        warm = max(1, int(c.read_noise_warmup_steps))
        frac = min(1.0, float(step) / float(warm))
        return float(c.read_noise_rel_std_bf16) * frac
    qat_step = max(0, step - bf16_steps)
    qat_frac = min(1.0, float(qat_step) / max(1.0, float(qat_steps) * 0.5))
    return float(c.read_noise_rel_std_bf16 + (c.read_noise_rel_std_qat - c.read_noise_rel_std_bf16) * qat_frac)


def compute_token_attention_weights(
    attn_mass: Any,
    *,
    uniform_mix: float = 0.35,
    temperature: float = 1.0,
    max_clip: float = 6.0,
    eps: float = 1e-8,
) -> Any:
    """Convert raw per-token receiver attention mass `(L,)` into mean-1.0 budget weights.

    Pushes residual quantization & projection error onto low-attention filler tokens
    while tightening gauge-lock on high-attention counterfactual needle tokens.
    """
    import torch

    mass = attn_mass.float().clamp(min=0.0)
    if mass.numel() == 0:
        return mass
    mean_m = mass.mean().clamp(min=eps)
    norm_m = mass / mean_m
    if temperature != 1.0 and temperature > 0.0:
        norm_m = norm_m.clamp(min=eps).pow(1.0 / float(temperature))
        norm_m = norm_m / norm_m.mean().clamp(min=eps)
    mix = max(0.0, min(1.0, float(uniform_mix)))
    w = mix + (1.0 - mix) * norm_m
    if max_clip > 1.0:
        w = w.clamp(max=float(max_clip))
    w = w / w.mean().clamp(min=eps)
    return w


def compute_hub_gauge_lock_loss(
    can_spoke: tuple[Any, Any],
    can_anchor: tuple[Any, Any],
    *,
    token_weights: Any | None = None,
    cfg: HubLockConfig | None = None,
    eps: float = 1e-6,
) -> tuple[Any, dict[str, float]]:
    """Compute attention-weighted Anchored + Directional Hub Gauge-Lock loss.

    Args:
        can_spoke: `(zk_s, zv_s)` each shaped `(num_bands, L, c_heads, c_dim)`.
        can_anchor: `(zk_a, zv_a)` canonical hub target (detached inside).
        token_weights: Optional `(L,)` mean-1.0 attention importance weights.
        cfg: `HubLockConfig`.

    Returns:
        `(total_loss, diagnostics_dict)` with normalized MSE + cosine misalignment.
    """
    import torch
    import torch.nn.functional as F

    c = cfg or HubLockConfig()
    zk_s, zv_s = can_spoke
    zk_a, zv_a = can_anchor[0].detach().float(), can_anchor[1].detach().float()
    zk_s, zv_s = zk_s.float(), zv_s.float()

    assert zk_s.shape == zk_a.shape and zv_s.shape == zv_a.shape, (
        f"Gauge-lock shape mismatch: spoke=({zk_s.shape}, {zv_s.shape}) vs anchor=({zk_a.shape}, {zv_a.shape})"
    )
    num_bands, s_len = int(zk_s.shape[0]), int(zk_s.shape[1])

    if token_weights is None:
        w = torch.ones((s_len,), dtype=torch.float32, device=zk_s.device)
    else:
        w = token_weights.detach().float().to(zk_s.device).reshape(s_len)
        w = w / w.mean().clamp(min=eps)
    w_band = w.view(1, s_len)  # (1, L)

    def _pair_terms(zs: Any, za: Any) -> tuple[Any, Any, float, float]:
        # Flatten (c_heads, c_dim) -> d_band per (band, token)
        zs_f = zs.reshape(num_bands, s_len, -1)
        za_f = za.reshape(num_bands, s_len, -1)
        # Per-band RMS^2 scale so K and V and all 6 bands share dimensionless O(1) units
        band_rms2 = za_f.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=eps)  # (B, 1, 1)
        per_tok_mse = (zs_f - za_f).pow(2).mean(dim=-1) / band_rms2.squeeze(-1)  # (B, L)
        w_mse = (per_tok_mse * w_band).mean()

        cos_sim = F.cosine_similarity(zs_f, za_f, dim=-1, eps=eps)  # (B, L)
        w_cos_loss = ((1.0 - cos_sim) * w_band).mean()

        mean_cos = float(cos_sim.detach().mean().item())
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
        return w_mse, w_cos_loss, mean_cos, angle_deg

    mse_k, cos_loss_k, mean_cos_k, ang_k = _pair_terms(zk_s, zk_a)
    mse_v, cos_loss_v, mean_cos_v, ang_v = _pair_terms(zv_s, zv_a)

    mse_term = 0.5 * (mse_k + mse_v)
    cos_term = 0.5 * (cos_loss_k + cos_loss_v)
    total = float(c.lambda_gauge_mse) * mse_term + float(c.lambda_gauge_cos) * cos_term

    diag = {
        "gauge_loss": float(total.detach().item()),
        "gauge_mse_k": float(mse_k.detach().item()),
        "gauge_mse_v": float(mse_v.detach().item()),
        "gauge_cos_k": round(mean_cos_k, 4),
        "gauge_cos_v": round(mean_cos_v, 4),
        "gauge_angle_deg_k": round(ang_k, 2),
        "gauge_angle_deg_v": round(ang_v, 2),
    }
    return total, diag


def compute_unaligned_moment_tether(
    can_spoke: tuple[Any, Any],
    can_anchor: tuple[Any, Any],
    *,
    eps: float = 1e-6,
) -> Any:
    """Distribution-level per-band mean & std gauge tether for unaligned sequences (`L_s != L_a`)."""
    import torch

    def _moment_loss(zs: Any, za: Any) -> Any:
        zs_f = zs.float().reshape(zs.shape[0], zs.shape[1], -1)
        za_f = za.detach().float().reshape(za.shape[0], za.shape[1], -1)
        rms2 = za_f.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=eps)
        mu_s, mu_a = zs_f.mean(dim=1, keepdim=True), za_f.mean(dim=1, keepdim=True)
        sd_s = zs_f.var(dim=1, unbiased=False, keepdim=True).add(eps).sqrt()
        sd_a = za_f.var(dim=1, unbiased=False, keepdim=True).add(eps).sqrt()
        return ((mu_s - mu_a).pow(2) / rms2).mean() + ((sd_s - sd_a).pow(2) / rms2).mean()

    return 0.5 * (_moment_loss(can_spoke[0], can_anchor[0]) + _moment_loss(can_spoke[1], can_anchor[1]))


def inject_hub_read_noise(
    can_kv: tuple[Any, Any],
    *,
    rel_std: float,
    rank_mix: float = 0.35,
    training: bool = True,
    generator: Any | None = None,
    eps: float = 1e-6,
) -> tuple[Any, Any]:
    """Noisy-Hub Read Hardening: inject calibrated residual perturbation before `spoke.read`.

    Combines isotropic per-coordinate Gaussian noise (`1 - rank_mix`) with low-rank
    coherent token-direction drift (`rank_mix`) so `spoke.read` widens its basin of
    attraction to absorb another spoke's imperfect 3-bit write.
    """
    if (not training) or rel_std <= 0.0:
        return can_kv

    import torch

    rm = max(0.0, min(1.0, float(rank_mix)))
    iso_w = math.sqrt(max(0.0, 1.0 - rm))
    low_w = math.sqrt(rm)

    def _perturb(z: Any) -> Any:
        zf = z.float()
        # Band-wise RMS across (L, H_c, D_c)
        rms = zf.detach().pow(2).mean(dim=(1, 2, 3), keepdim=True).add(eps).sqrt()
        if generator is not None:
            n_iso = torch.randn(zf.shape, dtype=zf.dtype, device=zf.device, generator=generator)
        else:
            n_iso = torch.randn_like(zf)

        if low_w > 0.0:
            # Coherent rank-4 structured perturbation along channel directions (mimics linear spoke drift)
            b_sz, s_len, h_c, d_c = zf.shape
            r = min(4, d_c)
            if generator is not None:
                u = torch.randn((b_sz, s_len, h_c, r), dtype=zf.dtype, device=zf.device, generator=generator)
                v = torch.randn((b_sz, 1, h_c, r, d_c), dtype=zf.dtype, device=zf.device, generator=generator)
            else:
                u = torch.randn((b_sz, s_len, h_c, r), dtype=zf.dtype, device=zf.device)
                v = torch.randn((b_sz, 1, h_c, r, d_c), dtype=zf.dtype, device=zf.device)
            n_low = torch.einsum("bshr,bshrd->bshd", u, v) / math.sqrt(float(r))
            noise = iso_w * n_iso + low_w * n_low
        else:
            noise = n_iso

        return (zf + float(rel_std) * rms * noise).to(z.dtype)

    return _perturb(can_kv[0]), _perturb(can_kv[1])
