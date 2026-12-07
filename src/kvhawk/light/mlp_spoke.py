"""KVHawk v2.2.1 "Plato's Light" — Nonlinear Residual MLP `.kvkey` Spoke (`ResidualMLPKVKeySpoke`).

Lazy-Torch module (NOT eagerly imported by `kvhawk.light.__init__` so `import kvhawk.light`
remains strictly `ZERO_TORCH_OK`).

Architecture:
  - Per-band Write MLP ($E_m$): donor Pre-RoPE K/V `(S, H_m, D_m)` -> canonical `.kvlight` `(S, 4, 128)`.
  - Per-layer Read MLP ($D_m$): canonical `.kvlight` `(S, 4, 128)` -> receiver Pre-RoPE K/V `(S, H_m, D_m)`.
  - Each block combines a low-rank linear skip (`B(A(x))`, plus identity skip when `d_in == d_out`)
    with a 2-layer nonlinear Residual MLP (`RMSNorm -> Linear -> SiLU -> Linear`) and a learnable
    target-mean bias (`mu_tgt`), initialized from empirical calibration statistics.
  - Strict FP16 `.kvkey` size budget: `< 15.0 MB` per model (`MAX_KVKEY_BYTES = 15 * 1024 * 1024`).
  - Supports both BF16 `.kvlight` and bit-exact 3-bit unit-sphere + FP16 log-gain STE `.kvlight`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fit_spoke import MAX_KVKEY_BYTES
from .spec import (
    CANONICAL_HEAD_DIM,
    CANONICAL_LATENT_DIM,
    CANONICAL_NUM_HEADS,
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
)


@dataclass(frozen=True)
class ResidualMLPSpokeConfig:
    """Configuration for a per-model `< 15 MB` FP16 nonlinear Residual MLP `.kvkey` spoke."""

    model_id: str
    global_layer_indices: tuple[int, ...]
    band_to_write_layer: dict[int, int]
    layer_to_read_band: dict[int, int]
    num_kv_heads: int
    head_dim: int
    hidden_dim: int = 256
    skip_rank: int = 64
    canonical_num_heads: int = CANONICAL_NUM_HEADS
    canonical_head_dim: int = CANONICAL_HEAD_DIM

    @property
    def native_flat_dim(self) -> int:
        return int(self.num_kv_heads) * int(self.head_dim)

    @property
    def canonical_flat_dim(self) -> int:
        return int(self.canonical_num_heads) * int(self.canonical_head_dim)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "global_layer_indices": list(self.global_layer_indices),
            "band_to_write_layer": {str(k): int(v) for k, v in self.band_to_write_layer.items()},
            "layer_to_read_band": {str(k): int(v) for k, v in self.layer_to_read_band.items()},
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim": int(self.head_dim),
            "hidden_dim": int(self.hidden_dim),
            "skip_rank": int(self.skip_rank),
            "canonical_num_heads": int(self.canonical_num_heads),
            "canonical_head_dim": int(self.canonical_head_dim),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ResidualMLPSpokeConfig:
        return cls(
            model_id=str(d["model_id"]),
            global_layer_indices=tuple(int(x) for x in d["global_layer_indices"]),
            band_to_write_layer={int(k): int(v) for k, v in d["band_to_write_layer"].items()},
            layer_to_read_band={int(k): int(v) for k, v in d["layer_to_read_band"].items()},
            num_kv_heads=int(d["num_kv_heads"]),
            head_dim=int(d["head_dim"]),
            hidden_dim=int(d.get("hidden_dim", 256)),
            skip_rank=int(d.get("skip_rank", 64)),
            canonical_num_heads=int(d.get("canonical_num_heads", CANONICAL_NUM_HEADS)),
            canonical_head_dim=int(d.get("canonical_head_dim", CANONICAL_HEAD_DIM)),
        )


@dataclass(frozen=True)
class CrossBandMLPSpokeConfig(ResidualMLPSpokeConfig):
    """Configuration for `CrossBandResidualMLPSpoke` with cross-band residual mixing (`< 15 MB` FP16)."""

    hidden_dim: int = 224
    skip_rank: int = 48
    mix_rank: int = 40
    cross_kv_mix_rank: int = 16
    k_causal_conv_kernel: int = 0

    def to_dict(self) -> dict[str, Any]:
        base = super().to_dict()
        base["mix_rank"] = int(self.mix_rank)
        base["cross_kv_mix_rank"] = int(self.cross_kv_mix_rank)
        base["k_causal_conv_kernel"] = int(self.k_causal_conv_kernel)
        return base

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Any:
        if d.get("spoke_kind") == "inverted_trickshot_v231" or "read_k_hidden_bottleneck" in d:
            from .trickshot import InvertedTrickshotSpokeConfig

            return InvertedTrickshotSpokeConfig.from_dict(d)
        if "read_k_rank" in d or "head_dim_k" in d:
            from .trickshot import TrickshotSpokeConfig

            return TrickshotSpokeConfig.from_dict(d)
        return cls(
            model_id=str(d["model_id"]),
            global_layer_indices=tuple(int(x) for x in d["global_layer_indices"]),
            band_to_write_layer={int(k): int(v) for k, v in d["band_to_write_layer"].items()},
            layer_to_read_band={int(k): int(v) for k, v in d["layer_to_read_band"].items()},
            num_kv_heads=int(d["num_kv_heads"]),
            head_dim=int(d["head_dim"]),
            hidden_dim=int(d.get("hidden_dim", 224)),
            skip_rank=int(d.get("skip_rank", 48)),
            canonical_num_heads=int(d.get("canonical_num_heads", CANONICAL_NUM_HEADS)),
            canonical_head_dim=int(d.get("canonical_head_dim", CANONICAL_HEAD_DIM)),
            mix_rank=int(d.get("mix_rank", 40)),
            cross_kv_mix_rank=int(d.get("cross_kv_mix_rank", 16)),
            k_causal_conv_kernel=int(d.get("k_causal_conv_kernel", 0)),
        )


def unit_sphere_3bit_ste(x: Any, eps: float = 1e-8) -> Any:
    """Straight-through 3-bit unit-sphere + FP16 log-gain + FP16 mean quantizer (torch).

    Matches `kvhawk.light.spec.pack_unit_sphere_3bit` / `unpack_unit_sphere_3bit` in the forward
    pass while propagating smooth gradients through the unit vector, log-gain, and mean offset.

    Accepts `x` of shape `(S, H_c, D_c)` or `(B, S, H_c, D_c)`.
    """
    import torch

    orig_dtype = x.dtype
    x_f = x.float()
    if x_f.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (S, H_c, D_c) or 4D (B, S, H_c, D_c) tensor, got {tuple(x_f.shape)}")
    d_c = int(x_f.shape[-1])
    seq_dim = -3

    mean = x_f.mean(dim=seq_dim, keepdim=True)
    mean_q = mean.half().float()
    mean_ste = mean + (mean_q - mean).detach()

    centered = x_f - mean_ste
    norms = torch.linalg.norm(centered, dim=-1, keepdim=True).clamp(min=eps)
    log_gain = torch.log(norms)
    log_gain_q = log_gain.half().float()
    gain_ste = torch.exp(log_gain + (log_gain_q - log_gain).detach())

    unit = centered / norms
    scaled = unit * math.sqrt(float(d_c))

    thresholds = torch.as_tensor(LLOYD_MAX_3BIT_THRESHOLDS, device=x_f.device, dtype=torch.float32)
    centroids = torch.as_tensor(LLOYD_MAX_3BIT_CENTROIDS, device=x_f.device, dtype=torch.float32)
    idx = torch.bucketize(scaled, thresholds)
    q_scaled = centroids[idx]
    q_norm = torch.linalg.norm(q_scaled, dim=-1, keepdim=True).clamp(min=eps)
    unit_hat = q_scaled / q_norm
    unit_ste = unit + (unit_hat - unit).detach()

    out = unit_ste * gain_ste + mean_ste
    return out.to(dtype=orig_dtype)


def _build_torch_classes() -> tuple[type, type, type]:
    """Lazily construct `nn.Module` subclasses so importing this module stays light."""
    import torch
    import torch.nn as nn

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms).to(x.dtype) * self.weight

    class ResidualMLPBlock(nn.Module):
        """2-layer nonlinear Residual MLP with low-rank linear skip and `mu_tgt` bias."""

        def __init__(
            self,
            d_in: int,
            d_out: int,
            hidden_dim: int = 256,
            skip_rank: int = 64,
            use_mu_out: bool = True,
        ) -> None:
            super().__init__()
            self.d_in = int(d_in)
            self.d_out = int(d_out)
            self.hidden_dim = int(hidden_dim)
            self.skip_rank = int(skip_rank)
            self.use_mu_out = bool(use_mu_out)

            # Empirical input standardization buffers (persisted in FP16 .kvkey budget)
            self.register_buffer("mu_in", torch.zeros(self.d_in, dtype=torch.float32))
            self.register_buffer("inv_sigma_in", torch.ones(1, dtype=torch.float32))

            self.norm = _RMSNorm(self.d_in)
            self.fc1 = nn.Linear(self.d_in, self.hidden_dim, bias=True)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(self.hidden_dim, self.d_out, bias=True)

            # Low-rank linear residual pathway for instant gradient flow at step 0
            self.skip_down = nn.Linear(self.d_in, self.skip_rank, bias=False)
            self.skip_up = nn.Linear(self.skip_rank, self.d_out, bias=False)

            if self.d_in == self.d_out:
                self.id_gate = nn.Parameter(torch.full((self.d_out,), 0.1))
            else:
                self.id_gate = None

            if self.use_mu_out:
                self.mu_out = nn.Parameter(torch.zeros(self.d_out, dtype=torch.float32))
            else:
                self.mu_out = None

            self._init_weights()

        def _init_weights(self) -> None:
            nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
            nn.init.zeros_(self.fc1.bias)
            # Zero-init fc2 so step 0 starts cleanly near mu_out + small linear skip
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
            nn.init.normal_(self.skip_down.weight, std=1.0 / math.sqrt(self.d_in))
            nn.init.normal_(self.skip_up.weight, std=0.05 / math.sqrt(self.skip_rank))

        def set_input_stats(self, mu: np.ndarray | torch.Tensor, sigma: float) -> None:
            t_mu = torch.as_tensor(mu, dtype=torch.float32).reshape(self.d_in)
            self.mu_in.copy_(t_mu.to(self.mu_in.device))
            self.inv_sigma_in.fill_(1.0 / max(float(sigma), 1e-6))

        def set_output_mean(self, mu: np.ndarray | torch.Tensor) -> None:
            if self.mu_out is not None:
                t_mu = torch.as_tensor(mu, dtype=torch.float32).reshape(self.d_out)
                with torch.no_grad():
                    self.mu_out.copy_(t_mu.to(self.mu_out.device))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (..., d_in)
            x_std = (x.float() - self.mu_in) * self.inv_sigma_in
            h = self.fc2(self.act(self.fc1(self.norm(x_std))))
            skip = self.skip_up(self.skip_down(x_std))
            y = h + skip
            if self.id_gate is not None:
                y = y + self.id_gate * x_std
            if self.mu_out is not None:
                y = y + self.mu_out
            return y

    class _ResidualMLPKVKeySpokeModule(nn.Module):
        """Per-model `.kvkey` nonlinear Residual MLP spoke (Write $E_m$ + Read $D_m$)."""

        def __init__(self, config: ResidualMLPSpokeConfig) -> None:
            super().__init__()
            self.config = config
            d_nat = config.native_flat_dim
            d_can = config.canonical_flat_dim

            self.write_k = nn.ModuleDict()
            self.write_v = nn.ModuleDict()
            for b_idx in sorted(config.band_to_write_layer.keys()):
                key = str(b_idx)
                self.write_k[key] = ResidualMLPBlock(
                    d_nat, d_can, hidden_dim=config.hidden_dim, skip_rank=config.skip_rank, use_mu_out=False
                )
                self.write_v[key] = ResidualMLPBlock(
                    d_nat, d_can, hidden_dim=config.hidden_dim, skip_rank=config.skip_rank, use_mu_out=False
                )

            self.read_k = nn.ModuleDict()
            self.read_v = nn.ModuleDict()
            for phys_l in config.global_layer_indices:
                key = str(phys_l)
                self.read_k[key] = ResidualMLPBlock(
                    d_can, d_nat, hidden_dim=config.hidden_dim, skip_rank=config.skip_rank, use_mu_out=True
                )
                self.read_v[key] = ResidualMLPBlock(
                    d_can, d_nat, hidden_dim=config.hidden_dim, skip_rank=config.skip_rank, use_mu_out=True
                )

        def init_stats_from_numpy(
            self,
            cal_k: dict[int, np.ndarray],
            cal_v: dict[int, np.ndarray],
        ) -> None:
            """Initialize empirical `mu_in`, `sigma_in`, and `mu_tgt` bias from calibration Pre-RoPE KV."""
            for b_idx, phys_l in self.config.band_to_write_layer.items():
                k_arr = np.asarray(cal_k[phys_l], dtype=np.float32).reshape(-1, self.config.native_flat_dim)
                v_arr = np.asarray(cal_v[phys_l], dtype=np.float32).reshape(-1, self.config.native_flat_dim)
                k_mu = k_arr.mean(axis=0)
                v_mu = v_arr.mean(axis=0)
                k_sig = float(np.sqrt(np.mean((k_arr - k_mu) ** 2))) + 1e-6
                v_sig = float(np.sqrt(np.mean((v_arr - v_mu) ** 2))) + 1e-6
                self.write_k[str(b_idx)].set_input_stats(k_mu, k_sig)
                self.write_v[str(b_idx)].set_input_stats(v_mu, v_sig)

            for phys_l in self.config.global_layer_indices:
                k_arr = np.asarray(cal_k[phys_l], dtype=np.float32).reshape(-1, self.config.native_flat_dim)
                v_arr = np.asarray(cal_v[phys_l], dtype=np.float32).reshape(-1, self.config.native_flat_dim)
                self.read_k[str(phys_l)].set_output_mean(k_arr.mean(axis=0))
                self.read_v[str(phys_l)].set_output_mean(v_arr.mean(axis=0))

        def write_to_canonical(
            self,
            native_prerope: dict[int, tuple[torch.Tensor, torch.Tensor]],
            *,
            quantize_3bit_ste: bool = False,
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            """Map donor Pre-RoPE `(S, H_m, D_m)` -> canonical `.kvlight` `(S, H_c=4, D_c=128)`."""
            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            hc = self.config.canonical_num_heads
            dc = self.config.canonical_head_dim
            for b_idx, phys_l in self.config.band_to_write_layer.items():
                k_nat, v_nat = native_prerope[phys_l]
                s_len = k_nat.shape[0]
                zk = self.write_k[str(b_idx)](k_nat.reshape(s_len, -1)).reshape(s_len, hc, dc)
                zv = self.write_v[str(b_idx)](v_nat.reshape(s_len, -1)).reshape(s_len, hc, dc)
                if quantize_3bit_ste:
                    zk = unit_sphere_3bit_ste(zk)
                    zv = unit_sphere_3bit_ste(zv)
                out[b_idx] = (zk, zv)
            return out

        def read_from_canonical(
            self,
            canonical_bands: dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            """Map canonical `.kvlight` `(S, H_c=4, D_c=128)` -> receiver Pre-RoPE `(S, H_m, D_m)`."""
            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            hm = self.config.num_kv_heads
            dm = self.config.head_dim
            for phys_l in self.config.global_layer_indices:
                b_idx = self.config.layer_to_read_band[phys_l]
                zk, zv = canonical_bands[b_idx]
                s_len = zk.shape[0]
                k_hat = self.read_k[str(phys_l)](zk.reshape(s_len, -1)).reshape(s_len, hm, dm)
                v_hat = self.read_v[str(phys_l)](zv.reshape(s_len, -1)).reshape(s_len, hm, dm)
                out[phys_l] = (k_hat, v_hat)
            return out

        def write_parameters(self) -> list[nn.Parameter]:
            return list(self.write_k.parameters()) + list(self.write_v.parameters())

        def read_parameters(self) -> list[nn.Parameter]:
            return list(self.read_k.parameters()) + list(self.read_v.parameters())

        def fp16_num_elements(self) -> int:
            n_params = sum(p.numel() for p in self.parameters())
            n_bufs = sum(b.numel() for b in self.buffers())
            return int(n_params + n_bufs)

        def fp16_bytes(self) -> int:
            return self.fp16_num_elements() * 2

        def fp16_mb(self) -> float:
            return self.fp16_bytes() / (1024.0 * 1024.0)

        def audit_budget(self, max_bytes: int = MAX_KVKEY_BYTES) -> dict[str, Any]:
            n_bytes = self.fp16_bytes()
            mb = n_bytes / (1024.0 * 1024.0)
            ok = n_bytes < max_bytes
            return {
                "model_id": self.config.model_id,
                "fp16_elements": self.fp16_num_elements(),
                "fp16_bytes": n_bytes,
                "fp16_mb": round(mb, 3),
                "budget_mb": round(max_bytes / (1024.0 * 1024.0), 3),
                "within_budget": ok,
            }

        def export_fp16_state_dict(self) -> dict[str, Any]:
            return {
                "schema": "kvhawk.kvkey_mlp/v1.0",
                "config": self.config.to_dict(),
                "state_dict": {k: v.detach().cpu().half() for k, v in self.state_dict().items()},
                "budget_audit": self.audit_budget(),
            }

        def load_fp16_state_dict(self, payload: dict[str, Any]) -> None:
            sd = {k: v.float() for k, v in payload["state_dict"].items()}
            self.load_state_dict(sd, strict=True)

    class _CrossBandResidualMLPSpokeModule(_ResidualMLPKVKeySpokeModule):
        """Per-model `.kvkey` Cross-Band Residual MLP spoke (`< 15 MB` FP16).

        Extends `ResidualMLPKVKeySpoke` with bidirectional cross-band residual mixing:
          - Write side: mixes across ALL physical donor global layers (e.g. utilizing E4B's L11)
            when constructing each canonical `.kvlight` band.
          - Read side: per-head cross-band linear gating + low-rank nonlinear cross-band MLP
            across all canonical bands (and K->V cross-modal mixing for deep value composition).
        """

        def __init__(self, config: CrossBandMLPSpokeConfig) -> None:
            super().__init__(config)
            self.cb_config = config
            d_nat = config.native_flat_dim
            d_can = config.canonical_flat_dim
            mix_r = int(config.mix_rank)
            kv_r = int(config.cross_kv_mix_rank)
            n_layers = len(config.global_layer_indices)
            bands_sorted = sorted(config.band_to_write_layer.keys())
            n_bands = len(bands_sorted)

            # Standardized input buffers for ALL donor global layers (not just anchor layers)
            self.write_mix_norm_k = nn.ModuleDict()
            self.write_mix_norm_v = nn.ModuleDict()
            self.write_mix_down_k = nn.ModuleDict()
            self.write_mix_down_v = nn.ModuleDict()
            for phys_l in config.global_layer_indices:
                key = str(phys_l)
                self.register_buffer(f"w_mu_k_{key}", torch.zeros(d_nat, dtype=torch.float32))
                self.register_buffer(f"w_inv_k_{key}", torch.ones(1, dtype=torch.float32))
                self.register_buffer(f"w_mu_v_{key}", torch.zeros(d_nat, dtype=torch.float32))
                self.register_buffer(f"w_inv_v_{key}", torch.ones(1, dtype=torch.float32))
                self.write_mix_norm_k[key] = _RMSNorm(d_nat)
                self.write_mix_norm_v[key] = _RMSNorm(d_nat)
                self.write_mix_down_k[key] = nn.Linear(d_nat, mix_r, bias=False)
                self.write_mix_down_v[key] = nn.Linear(d_nat, mix_r, bias=False)
                nn.init.normal_(self.write_mix_down_k[key].weight, std=1.0 / math.sqrt(d_nat))
                nn.init.normal_(self.write_mix_down_v[key].weight, std=1.0 / math.sqrt(d_nat))

            self.write_mix_up_k = nn.ModuleDict()
            self.write_mix_up_v = nn.ModuleDict()
            self.write_mix_act = nn.SiLU()
            w_in = n_layers * mix_r
            for b_idx in bands_sorted:
                bk = str(b_idx)
                up_k = nn.Linear(w_in, d_can, bias=True)
                up_v = nn.Linear(w_in, d_can, bias=True)
                nn.init.zeros_(up_k.weight)
                nn.init.zeros_(up_k.bias)
                nn.init.zeros_(up_v.weight)
                nn.init.zeros_(up_v.bias)
                self.write_mix_up_k[bk] = up_k
                self.write_mix_up_v[bk] = up_v

            # Read cross-band mixers (canonical bands -> per-layer mixed canonical query)
            self.read_mix_norm_k = nn.ModuleDict()
            self.read_mix_norm_v = nn.ModuleDict()
            self.read_mix_down_k = nn.ModuleDict()
            self.read_mix_down_v = nn.ModuleDict()
            self.read_mix_down_vk = nn.ModuleDict() if kv_r > 0 else None
            for b_idx in bands_sorted:
                bk = str(b_idx)
                self.read_mix_norm_k[bk] = _RMSNorm(d_can)
                self.read_mix_norm_v[bk] = _RMSNorm(d_can)
                dk = nn.Linear(d_can, mix_r, bias=False)
                dv = nn.Linear(d_can, mix_r, bias=False)
                nn.init.normal_(dk.weight, std=1.0 / math.sqrt(d_can))
                nn.init.normal_(dv.weight, std=1.0 / math.sqrt(d_can))
                self.read_mix_down_k[bk] = dk
                self.read_mix_down_v[bk] = dv
                if self.read_mix_down_vk is not None:
                    dvk = nn.Linear(d_can, kv_r, bias=False)
                    nn.init.normal_(dvk.weight, std=1.0 / math.sqrt(d_can))
                    self.read_mix_down_vk[bk] = dvk

            self.read_gate_k = nn.ParameterDict()
            self.read_gate_v = nn.ParameterDict()
            self.read_mix_up_k = nn.ModuleDict()
            self.read_mix_up_v = nn.ModuleDict()
            self.read_mix_act = nn.SiLU()
            r_in_k = n_bands * mix_r
            r_in_v = n_bands * (mix_r + kv_r)
            for phys_l in config.global_layer_indices:
                lk = str(phys_l)
                primary_b = config.layer_to_read_band[phys_l]
                gk = torch.zeros(n_bands, config.canonical_num_heads, 1, dtype=torch.float32)
                gv = torch.zeros(n_bands, config.canonical_num_heads, 1, dtype=torch.float32)
                gk[primary_b].fill_(1.0)
                gv[primary_b].fill_(1.0)
                self.read_gate_k[lk] = nn.Parameter(gk)
                self.read_gate_v[lk] = nn.Parameter(gv)

                up_rk = nn.Linear(r_in_k, d_can, bias=True)
                up_rv = nn.Linear(r_in_v, d_can, bias=True)
                nn.init.zeros_(up_rk.weight)
                nn.init.zeros_(up_rk.bias)
                nn.init.zeros_(up_rv.weight)
                nn.init.zeros_(up_rv.bias)
                self.read_mix_up_k[lk] = up_rk
                self.read_mix_up_v[lk] = up_rv

            k_conv_k = int(config.k_causal_conv_kernel)
            if k_conv_k < 0:
                raise ValueError(f"k_causal_conv_kernel must be >= 0, got {k_conv_k}")
            self.k_causal_conv_kernel = k_conv_k
            if k_conv_k > 0:
                self.dw_conv: nn.ModuleDict | None = nn.ModuleDict()
                for phys_l in config.global_layer_indices:
                    conv = nn.Conv1d(d_nat, d_nat, kernel_size=k_conv_k, groups=d_nat, bias=False)
                    nn.init.zeros_(conv.weight)
                    self.dw_conv[str(phys_l)] = conv
            else:
                self.dw_conv = None

        def init_stats_from_numpy(
            self,
            cal_k: dict[int, np.ndarray],
            cal_v: dict[int, np.ndarray],
        ) -> None:
            super().init_stats_from_numpy(cal_k, cal_v)
            for phys_l in self.config.global_layer_indices:
                key = str(phys_l)
                k_arr = np.asarray(cal_k[phys_l], dtype=np.float32).reshape(-1, self.config.native_flat_dim)
                v_arr = np.asarray(cal_v[phys_l], dtype=np.float32).reshape(-1, self.config.native_flat_dim)
                k_mu = k_arr.mean(axis=0)
                v_mu = v_arr.mean(axis=0)
                k_sig = float(np.sqrt(np.mean((k_arr - k_mu) ** 2))) + 1e-6
                v_sig = float(np.sqrt(np.mean((v_arr - v_mu) ** 2))) + 1e-6
                getattr(self, f"w_mu_k_{key}").copy_(torch.as_tensor(k_mu, dtype=torch.float32))
                getattr(self, f"w_inv_k_{key}").fill_(1.0 / max(k_sig, 1e-6))
                getattr(self, f"w_mu_v_{key}").copy_(torch.as_tensor(v_mu, dtype=torch.float32))
                getattr(self, f"w_inv_v_{key}").fill_(1.0 / max(v_sig, 1e-6))

        def write_to_canonical(
            self,
            native_prerope: dict[int, tuple[torch.Tensor, torch.Tensor]],
            *,
            quantize_3bit_ste: bool = False,
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            hc = self.config.canonical_num_heads
            dc = self.config.canonical_head_dim
            first_t = next(iter(native_prerope.values()))[0]
            s_len = first_t.shape[0]
            device = first_t.device

            k_feats: list[torch.Tensor] = []
            v_feats: list[torch.Tensor] = []
            for phys_l in self.config.global_layer_indices:
                lk = str(phys_l)
                if phys_l in native_prerope:
                    kl, vl = native_prerope[phys_l]
                    kl_f = kl.reshape(s_len, -1).float()
                    vl_f = vl.reshape(s_len, -1).float()
                    kl_std = (kl_f - getattr(self, f"w_mu_k_{lk}")) * getattr(self, f"w_inv_k_{lk}")
                    vl_std = (vl_f - getattr(self, f"w_mu_v_{lk}")) * getattr(self, f"w_inv_v_{lk}")
                    k_feats.append(self.write_mix_down_k[lk](self.write_mix_norm_k[lk](kl_std)))
                    v_feats.append(self.write_mix_down_v[lk](self.write_mix_norm_v[lk](vl_std)))
                else:
                    k_feats.append(torch.zeros((s_len, self.cb_config.mix_rank), device=device, dtype=torch.float32))
                    v_feats.append(torch.zeros((s_len, self.cb_config.mix_rank), device=device, dtype=torch.float32))

            k_ctx = self.write_mix_act(torch.cat(k_feats, dim=-1))
            v_ctx = self.write_mix_act(torch.cat(v_feats, dim=-1))

            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for b_idx, phys_l in self.config.band_to_write_layer.items():
                bk = str(b_idx)
                k_nat, v_nat = native_prerope[phys_l]
                zk = self.write_k[bk](k_nat.reshape(s_len, -1)) + self.write_mix_up_k[bk](k_ctx)
                zv = self.write_v[bk](v_nat.reshape(s_len, -1)) + self.write_mix_up_v[bk](v_ctx)
                zk = zk.reshape(s_len, hc, dc)
                zv = zv.reshape(s_len, hc, dc)
                if quantize_3bit_ste:
                    zk = unit_sphere_3bit_ste(zk)
                    zv = unit_sphere_3bit_ste(zv)
                out[b_idx] = (zk, zv)
            return out

        def read_from_canonical(
            self,
            canonical_bands: dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            hm = self.config.num_kv_heads
            dm = self.config.head_dim
            bands_sorted = sorted(self.config.band_to_write_layer.keys())

            zk_stack = torch.stack([canonical_bands[b][0].float() for b in bands_sorted], dim=0)  # (B, S, H_c, D_c)
            zv_stack = torch.stack([canonical_bands[b][1].float() for b in bands_sorted], dim=0)
            s_len = zk_stack.shape[1]

            k_feats: list[torch.Tensor] = []
            v_feats: list[torch.Tensor] = []
            for idx, b_idx in enumerate(bands_sorted):
                bk = str(b_idx)
                zk_flat = zk_stack[idx].reshape(s_len, -1)
                zv_flat = zv_stack[idx].reshape(s_len, -1)
                zk_normed = self.read_mix_norm_k[bk](zk_flat)
                zv_normed = self.read_mix_norm_v[bk](zv_flat)
                k_feats.append(self.read_mix_down_k[bk](zk_normed))
                v_feats.append(self.read_mix_down_v[bk](zv_normed))
                if self.read_mix_down_vk is not None:
                    v_feats.append(self.read_mix_down_vk[bk](zk_normed))

            k_ctx = self.read_mix_act(torch.cat(k_feats, dim=-1))
            v_ctx = self.read_mix_act(torch.cat(v_feats, dim=-1))

            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for phys_l in self.config.global_layer_indices:
                lk = str(phys_l)
                gk = self.read_gate_k[lk][:, None, :, :]  # (B, 1, H_c, 1)
                gv = self.read_gate_v[lk][:, None, :, :]
                zk_gated = (zk_stack * gk).sum(dim=0).reshape(s_len, -1)
                zv_gated = (zv_stack * gv).sum(dim=0).reshape(s_len, -1)
                zk_mixed = zk_gated + self.read_mix_up_k[lk](k_ctx)
                zv_mixed = zv_gated + self.read_mix_up_v[lk](v_ctx)
                k_pw_flat = self.read_k[lk](zk_mixed)
                if self.dw_conv is not None:
                    import torch.nn.functional as F

                    k_pw_c = k_pw_flat.unsqueeze(0).transpose(1, 2)
                    k_conv_c = self.dw_conv[lk](F.pad(k_pw_c, (self.k_causal_conv_kernel - 1, 0)))
                    k_pw_flat = k_pw_flat + k_conv_c.squeeze(0).transpose(0, 1)
                k_hat = k_pw_flat.reshape(s_len, hm, dm)
                v_hat = self.read_v[lk](zv_mixed).reshape(s_len, hm, dm)
                out[phys_l] = (k_hat, v_hat)
            return out

        def write_parameters(self) -> list[nn.Parameter]:
            return (
                super().write_parameters()
                + list(self.write_mix_norm_k.parameters())
                + list(self.write_mix_norm_v.parameters())
                + list(self.write_mix_down_k.parameters())
                + list(self.write_mix_down_v.parameters())
                + list(self.write_mix_up_k.parameters())
                + list(self.write_mix_up_v.parameters())
            )

        def read_parameters(self) -> list[nn.Parameter]:
            extra_vk = list(self.read_mix_down_vk.parameters()) if self.read_mix_down_vk is not None else []
            extra_conv = list(self.dw_conv.parameters()) if self.dw_conv is not None else []
            return (
                super().read_parameters()
                + list(self.read_mix_norm_k.parameters())
                + list(self.read_mix_norm_v.parameters())
                + list(self.read_mix_down_k.parameters())
                + list(self.read_mix_down_v.parameters())
                + extra_vk
                + list(self.read_gate_k.parameters())
                + list(self.read_gate_v.parameters())
                + list(self.read_mix_up_k.parameters())
                + list(self.read_mix_up_v.parameters())
                + extra_conv
            )

        def export_fp16_state_dict(self) -> dict[str, Any]:
            payload = super().export_fp16_state_dict()
            payload["schema"] = "kvhawk.kvkey_crossband_mlp/v1.0"
            return payload

    return ResidualMLPBlock, _ResidualMLPKVKeySpokeModule, _CrossBandResidualMLPSpokeModule


def ResidualMLPKVKeySpoke(config: ResidualMLPSpokeConfig) -> Any:
    """Factory creating a `ResidualMLPKVKeySpoke` PyTorch `nn.Module` (lazy-torch)."""
    _, spoke_cls, _ = _build_torch_classes()
    spoke = spoke_cls(config)
    audit = spoke.audit_budget()
    if not audit["within_budget"]:
        raise ValueError(
            f".kvkey MLP spoke for {config.model_id} exceeds 15.0 MB FP16 budget: "
            f"{audit['fp16_mb']:.3f} MB ({audit['fp16_bytes']} bytes)"
        )
    return spoke


def CrossBandResidualMLPSpoke(config: Any) -> Any:
    """Factory creating a `CrossBandResidualMLPSpoke` PyTorch `nn.Module` (lazy-torch, `< 15 MB` FP16)."""
    from .trickshot import (
        InvertedTrickshotKVKeySpoke,
        InvertedTrickshotSpokeConfig,
        TrickshotKVKeySpoke,
        TrickshotSpokeConfig,
    )

    if isinstance(config, InvertedTrickshotSpokeConfig):
        spoke = InvertedTrickshotKVKeySpoke(config)
    elif isinstance(config, TrickshotSpokeConfig):
        spoke = TrickshotKVKeySpoke(config)
    else:
        _, _, cb_cls = _build_torch_classes()
        spoke = cb_cls(config)
    audit = spoke.audit_budget()
    if not audit["within_budget"]:
        raise ValueError(
            f".kvkey Cross-Band MLP spoke for {config.model_id} exceeds 15.0 MB FP16 budget: "
            f"{audit['fp16_mb']:.3f} MB ({audit['fp16_bytes']} bytes)"
        )
    return spoke


__all__ = [
    "CrossBandMLPSpokeConfig",
    "CrossBandResidualMLPSpoke",
    "ResidualMLPSpokeConfig",
    "ResidualMLPKVKeySpoke",
    "unit_sphere_3bit_ste",
]
