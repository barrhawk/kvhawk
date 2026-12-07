"""KVHawk v2.2.9 "Plato's Cave & Plato's Trickshot" — Asymmetric Cave-Aware `.kvkey` Spoke.

Feature-flagged / off by default; strictly lazy-Torch (NOT eagerly imported by
`kvhawk.light.__init__`, preserving `ZERO_TORCH_OK` on `import kvhawk.light`).

Core geometry & losses:
  - `cave_value_loss(v_hat, v_nat, gram)`: trace-normalized W_O-projected
    quadratic loss paying zero penalty for error in ker(W_O).
  - `key_routing_kl_loss(q_suf, k_hat, k_nat, lambda_warm=0.25)`: softmax
    attention-margin KL + annealed cosine warmup term.
  - `coupled_attn_output_wo_loss(q_suf, k_hat, v_hat, k_nat, v_nat, w_o)`:
    first-order post-projection attention-output residual-write MSE + cosine term.
  - `TrickshotKVReadHead`: asymmetric K/V capacity — lean cross-band linear `k_proj`
    + Cayley-orthogonal per-head rotation `k_rot` + `k_scale`, paired with a
    higher-capacity cross-band depth-delta `[h_0..h_{B-1}, h_1-h_0..h_{B-1}-h_{B-2}]`
    SiLU residual MLP (`v_net` + `v_skip`) for V.
  - `bake_cayley_for_export(module)`: removes PyTorch parametrizations into plain
    Linear weights prior to FP16 `.kvkey` serialization.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fit_spoke import MAX_KVKEY_BYTES
from .mlp_spoke import unit_sphere_3bit_ste
from .spec import CANONICAL_HEAD_DIM, CANONICAL_NUM_HEADS

# Strict v2.2.9 baked FP16 `.kvkey` byte budgets
E4B_TRICKSHOT_MAX_BYTES = int(14.5 * 1024 * 1024)
E2B_TRICKSHOT_MAX_BYTES = int(9.0 * 1024 * 1024)


@dataclass(frozen=True)
class TrickshotSpokeConfig:
    """Configuration for an asymmetric Cave-aware `TrickshotKVKeySpoke`."""

    model_id: str
    global_layer_indices: tuple[int, ...]
    band_to_write_layer: dict[int, int]
    layer_to_read_band: dict[int, int]
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    canonical_num_heads: int = CANONICAL_NUM_HEADS
    canonical_head_dim: int = CANONICAL_HEAD_DIM
    write_k_hidden: int = 32
    write_k_skip_rank: int = 24
    write_v_hidden: int = 112
    write_v_skip_rank: int = 48
    read_k_rank: int = 16
    read_v_hidden: int = 144
    read_v_skip_rank: int = 48

    @property
    def n_bands(self) -> int:
        return len(self.band_to_write_layer)

    @property
    def canonical_flat_dim(self) -> int:
        return int(self.canonical_num_heads) * int(self.canonical_head_dim)

    @property
    def native_k_flat_dim(self) -> int:
        return int(self.num_kv_heads) * int(self.head_dim_k)

    @property
    def native_v_flat_dim(self) -> int:
        return int(self.num_kv_heads) * int(self.head_dim_v)

    @classmethod
    def e2b_default(cls, model_id: str = "google/gemma-4-E2B-it") -> "TrickshotSpokeConfig":
        """Default Gemma-4-E2B config (`3` global bands, `n_kv=1, d_k=512, d_v=512`, `< 9.0 MB` FP16)."""
        return cls(
            model_id=model_id,
            global_layer_indices=(4, 9, 14),
            band_to_write_layer={0: 4, 1: 9, 2: 14},
            layer_to_read_band={4: 0, 9: 1, 14: 2},
            num_kv_heads=1,
            head_dim_k=512,
            head_dim_v=512,
            write_k_hidden=64,
            write_k_skip_rank=32,
            write_v_hidden=128,
            write_v_skip_rank=48,
            read_k_rank=64,
            read_v_hidden=192,
            read_v_skip_rank=48,
        )

    @classmethod
    def e4b_default(cls, model_id: str = "google/gemma-4-E4B-it") -> "TrickshotSpokeConfig":
        """Default Gemma-4-E4B config (`4` global bands, `n_kv=2, d_k=512, d_v=512`, `< 14.5 MB` FP16)."""
        return cls(
            model_id=model_id,
            global_layer_indices=(5, 11, 17, 23),
            band_to_write_layer={0: 5, 1: 11, 2: 17, 3: 23},
            layer_to_read_band={5: 0, 11: 1, 17: 2, 23: 3},
            num_kv_heads=2,
            head_dim_k=512,
            head_dim_v=512,
            write_k_hidden=32,
            write_k_skip_rank=24,
            write_v_hidden=112,
            write_v_skip_rank=48,
            read_k_rank=16,
            read_v_hidden=144,
            read_v_skip_rank=48,
        )

    @classmethod
    def e4b_hub3_default(cls, model_id: str = "google/gemma-4-E4B-it") -> "TrickshotSpokeConfig":
        """3-band Hub Gemma-4-E4B config (`{0:5, 1:17, 2:23}`, `n_kv=2, d_k=512, d_v=512`, `< 14.5 MB` FP16)."""
        return cls(
            model_id=model_id,
            global_layer_indices=(5, 11, 17, 23),
            band_to_write_layer={0: 5, 1: 17, 2: 23},
            layer_to_read_band={5: 0, 11: 1, 17: 1, 23: 2},
            num_kv_heads=2,
            head_dim_k=512,
            head_dim_v=512,
            write_k_hidden=32,
            write_k_skip_rank=24,
            write_v_hidden=128,
            write_v_skip_rank=48,
            read_k_rank=16,
            read_v_hidden=192,
            read_v_skip_rank=48,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "global_layer_indices": list(self.global_layer_indices),
            "band_to_write_layer": {str(k): int(v) for k, v in self.band_to_write_layer.items()},
            "layer_to_read_band": {str(k): int(v) for k, v in self.layer_to_read_band.items()},
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim_k": int(self.head_dim_k),
            "head_dim_v": int(self.head_dim_v),
            "canonical_num_heads": int(self.canonical_num_heads),
            "canonical_head_dim": int(self.canonical_head_dim),
            "write_k_hidden": int(self.write_k_hidden),
            "write_k_skip_rank": int(self.write_k_skip_rank),
            "write_v_hidden": int(self.write_v_hidden),
            "write_v_skip_rank": int(self.write_v_skip_rank),
            "read_k_rank": int(self.read_k_rank),
            "read_v_hidden": int(self.read_v_hidden),
            "read_v_skip_rank": int(self.read_v_skip_rank),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrickshotSpokeConfig":
        return cls(
            model_id=str(d["model_id"]),
            global_layer_indices=tuple(int(x) for x in d["global_layer_indices"]),
            band_to_write_layer={int(k): int(v) for k, v in d["band_to_write_layer"].items()},
            layer_to_read_band={int(k): int(v) for k, v in d["layer_to_read_band"].items()},
            num_kv_heads=int(d["num_kv_heads"]),
            head_dim_k=int(d["head_dim_k"]),
            head_dim_v=int(d["head_dim_v"]),
            canonical_num_heads=int(d.get("canonical_num_heads", CANONICAL_NUM_HEADS)),
            canonical_head_dim=int(d.get("canonical_head_dim", CANONICAL_HEAD_DIM)),
            write_k_hidden=int(d.get("write_k_hidden", 32)),
            write_k_skip_rank=int(d.get("write_k_skip_rank", 24)),
            write_v_hidden=int(d.get("write_v_hidden", 112)),
            write_v_skip_rank=int(d.get("write_v_skip_rank", 48)),
            read_k_rank=int(d.get("read_k_rank", 16)),
            read_v_hidden=int(d.get("read_v_hidden", 144)),
            read_v_skip_rank=int(d.get("read_v_skip_rank", 48)),
        )


@dataclass(frozen=True)
class InvertedTrickshotSpokeConfig:
    """v2.3.1 Inverted Trickshot spoke config (`attention_k_eq_v=False`):
    ~65% FP16 budget to nonlinear cross-band depth-delta K MLP, ~35% to V,
    concentrated on shared consumer bottlenecks (`E2B L14`, `E4B L23`), with
    lean skip projections on early single-consumer layers (`L4/L9`, `L5/L11/L17`).
    """

    model_id: str
    global_layer_indices: tuple[int, ...]
    bottleneck_layers: tuple[int, ...]
    band_to_write_layer: dict[int, int]
    layer_to_read_band: dict[int, int]
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    canonical_num_heads: int = CANONICAL_NUM_HEADS
    canonical_head_dim: int = CANONICAL_HEAD_DIM
    write_k_hidden: int = 192
    write_k_skip_rank: int = 48
    write_v_hidden: int = 96
    write_v_skip_rank: int = 32
    read_k_hidden_bottleneck: int = 384
    read_k_skip_rank_bottleneck: int = 64
    read_k_hidden_early: int = 96
    read_k_skip_rank_early: int = 48
    read_v_hidden_bottleneck: int = 192
    read_v_skip_rank_bottleneck: int = 48
    read_v_hidden_early: int = 0
    read_v_skip_rank_early: int = 64
    read_k_full_band_skip: bool = False
    k_causal_conv_kernel: int = 0

    @property
    def n_bands(self) -> int:
        return len(self.band_to_write_layer)

    @property
    def canonical_flat_dim(self) -> int:
        return int(self.canonical_num_heads) * int(self.canonical_head_dim)

    @property
    def native_k_flat_dim(self) -> int:
        return int(self.num_kv_heads) * int(self.head_dim_k)

    @property
    def native_v_flat_dim(self) -> int:
        return int(self.num_kv_heads) * int(self.head_dim_v)

    @classmethod
    def e2b_default(
        cls,
        model_id: str = "google/gemma-4-E2B-it",
        *,
        k_causal_conv_kernel: int = 0,
    ) -> "InvertedTrickshotSpokeConfig":
        """E2B Inverted Trickshot (`< 9.0 MB` FP16, ~66% K / ~34% V, L14 bottleneck, full-rank K skip)."""
        return cls(
            model_id=model_id,
            global_layer_indices=(4, 9, 14),
            bottleneck_layers=(14,),
            band_to_write_layer={0: 4, 1: 9, 2: 14},
            layer_to_read_band={4: 0, 9: 1, 14: 2},
            num_kv_heads=1,
            head_dim_k=512,
            head_dim_v=512,
            write_k_hidden=96,
            write_k_skip_rank=0,
            write_v_hidden=96,
            write_v_skip_rank=32,
            read_k_hidden_bottleneck=256,
            read_k_skip_rank_bottleneck=32,
            read_k_hidden_early=32,
            read_k_skip_rank_early=16,
            read_v_hidden_bottleneck=192,
            read_v_skip_rank_bottleneck=48,
            read_v_hidden_early=0,
            read_v_skip_rank_early=64,
            read_k_full_band_skip=True,
            k_causal_conv_kernel=int(k_causal_conv_kernel),
        )

    @classmethod
    def e4b_hub3_default(
        cls,
        model_id: str = "google/gemma-4-E4B-it",
        *,
        k_causal_conv_kernel: int = 0,
    ) -> "InvertedTrickshotSpokeConfig":
        """E4B Inverted Trickshot (`< 14.5 MB` FP16, ~66% K / ~34% V, L23 bottleneck, full-rank K skip)."""
        return cls(
            model_id=model_id,
            global_layer_indices=(5, 11, 17, 23),
            bottleneck_layers=(23,),
            band_to_write_layer={0: 5, 1: 17, 2: 23},
            layer_to_read_band={5: 0, 11: 1, 17: 1, 23: 2},
            num_kv_heads=2,
            head_dim_k=512,
            head_dim_v=512,
            write_k_hidden=64,
            write_k_skip_rank=0,
            write_v_hidden=128,
            write_v_skip_rank=48,
            read_k_hidden_bottleneck=208,
            read_k_skip_rank_bottleneck=32,
            read_k_hidden_early=0,
            read_k_skip_rank_early=16,
            read_v_hidden_bottleneck=224,
            read_v_skip_rank_bottleneck=48,
            read_v_hidden_early=0,
            read_v_skip_rank_early=64,
            read_k_full_band_skip=True,
            k_causal_conv_kernel=int(k_causal_conv_kernel),
        )

    @classmethod
    def inkling2_mini_default(
        cls,
        model_id: str = "thinkingmachines/Inkling-2-Mini",
        *,
        k_causal_conv_kernel: int = 0,
    ) -> "InvertedTrickshotSpokeConfig":
        """Inkling-2-Mini Inverted Trickshot (`< 15.0 MB` FP16, ~65% K / ~35% V, 8 global NoPE virtual layers)."""
        return cls(
            model_id=model_id,
            global_layer_indices=(5, 11, 17, 23, 29, 35, 41, 47),
            bottleneck_layers=(23, 47),
            band_to_write_layer={0: 11, 1: 29, 2: 23},
            layer_to_read_band={5: 0, 11: 0, 17: 1, 29: 1, 35: 1, 41: 2, 47: 2, 23: 2},
            num_kv_heads=8,
            head_dim_k=128,
            head_dim_v=128,
            write_k_hidden=64,
            write_k_skip_rank=0,
            write_v_hidden=72,
            write_v_skip_rank=36,
            read_k_hidden_bottleneck=128,
            read_k_skip_rank_bottleneck=80,
            read_k_hidden_early=24,
            read_k_skip_rank_early=40,
            read_v_hidden_bottleneck=144,
            read_v_skip_rank_bottleneck=48,
            read_v_hidden_early=0,
            read_v_skip_rank_early=32,
            read_k_full_band_skip=False,
            k_causal_conv_kernel=int(k_causal_conv_kernel),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "spoke_kind": "inverted_trickshot_v231",
            "model_id": self.model_id,
            "global_layer_indices": list(self.global_layer_indices),
            "bottleneck_layers": list(self.bottleneck_layers),
            "band_to_write_layer": {str(k): int(v) for k, v in self.band_to_write_layer.items()},
            "layer_to_read_band": {str(k): int(v) for k, v in self.layer_to_read_band.items()},
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim_k": int(self.head_dim_k),
            "head_dim_v": int(self.head_dim_v),
            "canonical_num_heads": int(self.canonical_num_heads),
            "canonical_head_dim": int(self.canonical_head_dim),
            "write_k_hidden": int(self.write_k_hidden),
            "write_k_skip_rank": int(self.write_k_skip_rank),
            "write_v_hidden": int(self.write_v_hidden),
            "write_v_skip_rank": int(self.write_v_skip_rank),
            "read_k_hidden_bottleneck": int(self.read_k_hidden_bottleneck),
            "read_k_skip_rank_bottleneck": int(self.read_k_skip_rank_bottleneck),
            "read_k_hidden_early": int(self.read_k_hidden_early),
            "read_k_skip_rank_early": int(self.read_k_skip_rank_early),
            "read_v_hidden_bottleneck": int(self.read_v_hidden_bottleneck),
            "read_v_skip_rank_bottleneck": int(self.read_v_skip_rank_bottleneck),
            "read_v_hidden_early": int(self.read_v_hidden_early),
            "read_v_skip_rank_early": int(self.read_v_skip_rank_early),
            "read_k_full_band_skip": bool(self.read_k_full_band_skip),
            "k_causal_conv_kernel": int(self.k_causal_conv_kernel),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InvertedTrickshotSpokeConfig":
        return cls(
            model_id=str(d["model_id"]),
            global_layer_indices=tuple(int(x) for x in d["global_layer_indices"]),
            bottleneck_layers=tuple(int(x) for x in d["bottleneck_layers"]),
            band_to_write_layer={int(k): int(v) for k, v in d["band_to_write_layer"].items()},
            layer_to_read_band={int(k): int(v) for k, v in d["layer_to_read_band"].items()},
            num_kv_heads=int(d["num_kv_heads"]),
            head_dim_k=int(d["head_dim_k"]),
            head_dim_v=int(d["head_dim_v"]),
            canonical_num_heads=int(d.get("canonical_num_heads", CANONICAL_NUM_HEADS)),
            canonical_head_dim=int(d.get("canonical_head_dim", CANONICAL_HEAD_DIM)),
            write_k_hidden=int(d["write_k_hidden"]),
            write_k_skip_rank=int(d["write_k_skip_rank"]),
            write_v_hidden=int(d["write_v_hidden"]),
            write_v_skip_rank=int(d["write_v_skip_rank"]),
            read_k_hidden_bottleneck=int(d["read_k_hidden_bottleneck"]),
            read_k_skip_rank_bottleneck=int(d["read_k_skip_rank_bottleneck"]),
            read_k_hidden_early=int(d["read_k_hidden_early"]),
            read_k_skip_rank_early=int(d["read_k_skip_rank_early"]),
            read_v_hidden_bottleneck=int(d["read_v_hidden_bottleneck"]),
            read_v_skip_rank_bottleneck=int(d["read_v_skip_rank_bottleneck"]),
            read_v_hidden_early=int(d["read_v_hidden_early"]),
            read_v_skip_rank_early=int(d["read_v_skip_rank_early"]),
            read_k_full_band_skip=bool(d.get("read_k_full_band_skip", False)),
            k_causal_conv_kernel=int(d.get("k_causal_conv_kernel", 0)),
        )


# ---------------------------------------------------------------------------
# Cave-Aware & Trickshot Training Losses (Lazy-Torch)
# ---------------------------------------------------------------------------


def _ensure_4d_kv(t: Any) -> Any:
    if t.ndim == 3:
        return t.unsqueeze(0)
    if t.ndim == 4:
        return t
    raise ValueError(f"Expected 3D (T, H, D) or 4D (B, T, H, D) tensor, got {tuple(t.shape)}")


def _expand_gqa_kv(t: Any, n_q: int) -> Any:
    n_kv = int(t.shape[2])
    if n_q == n_kv:
        return t
    if n_q % n_kv != 0:
        raise ValueError(f"n_q={n_q} must be divisible by n_kv={n_kv}")
    return t.repeat_interleave(n_q // n_kv, dim=2)


def cave_value_loss(v_hat: Any, v_nat: Any, gram: Any) -> Any:
    """Exact trace-normalized W_O-projected quadratic loss.

    Computes `einsum("btnh,nhk,btnk->btn", e, gram, e).mean() / d_v` where
    `e = v_hat - v_nat`. Pays zero penalty for error lying strictly in ker(W_O).
    """
    import torch

    vh = _ensure_4d_kv(v_hat).float()
    vn = _ensure_4d_kv(v_nat).float()
    if vh.shape != vn.shape:
        raise ValueError(f"v_hat shape {tuple(vh.shape)} != v_nat shape {tuple(vn.shape)}")
    e = vh - vn
    d_v = int(e.shape[-1])
    gram_f = gram.float().to(device=e.device)
    if gram_f.shape != (e.shape[2], d_v, d_v):
        raise ValueError(
            f"gram shape {tuple(gram_f.shape)} does not match (n_kv={e.shape[2]}, d_v={d_v}, d_v={d_v})"
        )
    return torch.einsum("btnh,nhk,btnk->btn", e, gram_f, e).mean() / float(d_v)


def apply_rotary_pos_emb_torch(
    x: Any,
    cos: Any,
    sin: Any,
    sign: float = 1.0,
) -> Any:
    """Apply HF `rotate_half` proportional RoPE `(cos, sin)` to `(S, H, D)` or `(B, S, H, D)`."""
    import torch

    xf = x.float()
    half = int(xf.shape[-1]) // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    c = cos.float().to(device=xf.device)
    s = (sin.float() * float(sign)).to(device=xf.device)

    if xf.ndim == 3:  # (S, H, D)
        c_b = c[:, None, :half] if c.ndim == 2 else c[0, :, None, :half]
        s_b = s[:, None, :half] if s.ndim == 2 else s[0, :, None, :half]
    elif xf.ndim == 4:  # (B, S, H, D)
        c_b = c[None, :, None, :half] if c.ndim == 2 else c[:, :, None, :half]
        s_b = s[None, :, None, :half] if s.ndim == 2 else s[:, :, None, :half]
    else:
        raise ValueError(f"Expected 3D (S, H, D) or 4D (B, S, H, D) tensor, got {tuple(xf.shape)}")

    return torch.cat([x1 * c_b - x2 * s_b, x1 * s_b + x2 * c_b], dim=-1).to(dtype=x.dtype)


def _weighted_token_mean(per_tok: Any, token_weights: Any | None) -> Any:
    if token_weights is None:
        return per_tok.mean()
    w = token_weights.detach().float().to(device=per_tok.device)
    if w.ndim == 1:
        w = w.unsqueeze(0)
    return (per_tok * w).sum() / w.sum().clamp_min(1.0)


def key_routing_kl_loss(
    q_suf: Any,
    k_hat: Any,
    k_nat: Any,
    lambda_warm: float = 0.25,
    *,
    cos_p: Any | None = None,
    sin_p: Any | None = None,
    token_weights: Any | None = None,
    scale: float | None = None,
) -> Any:
    """Attention-margin KL `KL(softmax(Q K_nat^T * scale) || softmax(Q K_hat^T * scale))`
    plus an annealed cosine warmup term `lambda_warm * mean(1 - cos(k_hat, k_nat))`.
    """
    import torch
    import torch.nn.functional as F

    q = _ensure_4d_kv(q_suf).float()
    kh_pre = _ensure_4d_kv(k_hat).float()
    kn_pre = _ensure_4d_kv(k_nat).float()
    if kh_pre.shape != kn_pre.shape:
        raise ValueError(f"k_hat shape {tuple(kh_pre.shape)} != k_nat shape {tuple(kn_pre.shape)}")

    if (cos_p is None) != (sin_p is None):
        raise ValueError("cos_p and sin_p must both be provided or both be None")
    if cos_p is not None and sin_p is not None:
        kh = apply_rotary_pos_emb_torch(kh_pre, cos_p, sin_p)
        kn = apply_rotary_pos_emb_torch(kn_pre, cos_p, sin_p)
    else:
        kh = kh_pre
        kn = kn_pre

    n_q = int(q.shape[2])
    d_k = int(q.shape[-1])
    kh_q = _expand_gqa_kv(kh, n_q)
    kn_q = _expand_gqa_kv(kn, n_q)

    eff_scale = (1.0 / math.sqrt(float(d_k))) if scale is None else float(scale)
    logits_nat = torch.einsum("btqd,bsqd->bqts", q, kn_q) * eff_scale
    logits_hat = torch.einsum("btqd,bsqd->bqts", q, kh_q) * eff_scale

    p_nat = F.softmax(logits_nat, dim=-1)
    log_p_nat = F.log_softmax(logits_nat, dim=-1)
    log_p_hat = F.log_softmax(logits_hat, dim=-1)
    kl_tok = (p_nat * (log_p_nat - log_p_hat)).sum(dim=-1).mean(dim=1)  # (B, T_suf)
    kl = _weighted_token_mean(kl_tok, token_weights)

    if float(lambda_warm) > 0.0:
        cos_loss = (1.0 - F.cosine_similarity(kh_pre, kn_pre, dim=-1)).mean()
        return kl + float(lambda_warm) * cos_loss
    return kl


def coupled_attn_output_wo_loss(
    q_suf: Any,
    k_hat: Any,
    v_hat: Any,
    k_nat: Any,
    v_nat: Any,
    w_o: Any,
    lambda_cos: float = 0.25,
    *,
    cos_p: Any | None = None,
    sin_p: Any | None = None,
    token_weights: Any | None = None,
    scale: float | None = None,
) -> Any:
    """First-order post-projection attention-output residual-write MSE + cosine term.

    Computes `||(Attn(Q, K_hat, V_hat) - Attn(Q, K_nat, V_nat)) W_O^T||_2^2` (mean
    over batch, query tokens, and model hidden dim) plus `lambda_cos * (1 - cos)`.
    """
    import torch
    import torch.nn.functional as F

    q = _ensure_4d_kv(q_suf).float()
    kh_pre = _ensure_4d_kv(k_hat).float()
    vh = _ensure_4d_kv(v_hat).float()
    kn_pre = _ensure_4d_kv(k_nat).float()
    vn = _ensure_4d_kv(v_nat).float()

    if (cos_p is None) != (sin_p is None):
        raise ValueError("cos_p and sin_p must both be provided or both be None")
    if cos_p is not None and sin_p is not None:
        kh = apply_rotary_pos_emb_torch(kh_pre, cos_p, sin_p)
        kn = apply_rotary_pos_emb_torch(kn_pre, cos_p, sin_p)
    else:
        kh = kh_pre
        kn = kn_pre

    b_sz, t_suf, n_q, d_k = q.shape
    d_v = int(vn.shape[-1])
    kh_q = _expand_gqa_kv(kh, n_q)
    kn_q = _expand_gqa_kv(kn, n_q)
    vh_q = _expand_gqa_kv(vh, n_q)
    vn_q = _expand_gqa_kv(vn, n_q)

    eff_scale = (1.0 / math.sqrt(float(d_k))) if scale is None else float(scale)
    p_nat = F.softmax(torch.einsum("btqd,bsqd->bqts", q, kn_q) * eff_scale, dim=-1)
    p_hat = F.softmax(torch.einsum("btqd,bsqd->bqts", q, kh_q) * eff_scale, dim=-1)

    attn_nat = torch.einsum("bqts,bsqd->btqd", p_nat, vn_q).reshape(b_sz, t_suf, n_q * d_v)
    attn_hat = torch.einsum("bqts,bsqd->btqd", p_hat, vh_q).reshape(b_sz, t_suf, n_q * d_v)

    w_o_f = w_o.float().to(device=q.device)
    if w_o_f.ndim != 2:
        raise ValueError(f"Expected 2D w_o tensor, got {tuple(w_o_f.shape)}")
    in_dim = n_q * d_v
    if w_o_f.shape[1] == in_dim:
        out_nat = attn_nat @ w_o_f.t()
        out_hat = attn_hat @ w_o_f.t()
    elif w_o_f.shape[0] == in_dim:
        out_nat = attn_nat @ w_o_f
        out_hat = attn_hat @ w_o_f
    else:
        raise ValueError(
            f"w_o shape {tuple(w_o_f.shape)} incompatible with n_q * d_v = {in_dim}"
        )

    mse_tok = (out_hat - out_nat).pow(2).mean(dim=-1)  # (B, T_suf)
    mse = _weighted_token_mean(mse_tok, token_weights)
    if float(lambda_cos) > 0.0:
        cos_tok = 1.0 - F.cosine_similarity(out_hat, out_nat, dim=-1)
        cos_loss = _weighted_token_mean(cos_tok, token_weights)
        return mse + float(lambda_cos) * cos_loss
    return mse


# ---------------------------------------------------------------------------
# Cayley Baking & Asymmetric Read/Write Modules (Lazy-Torch)
# ---------------------------------------------------------------------------


def bake_cayley_for_export(module: Any) -> Any:
    """Remove PyTorch parametrizations (`leave_parametrized=True`) into plain Linear weights."""
    from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

    for submod in module.modules():
        if is_parametrized(submod):
            for attr_name in list(submod.parametrizations.keys()):
                remove_parametrizations(submod, attr_name, leave_parametrized=True)
    return module


def count_active_parametrizations(module: Any) -> int:
    """Return total number of active parametrized attributes across `module`."""
    from torch.nn.utils.parametrize import is_parametrized

    total = 0
    for submod in module.modules():
        if is_parametrized(submod):
            total += len(submod.parametrizations)
    return total


def _build_torch_classes() -> tuple[type, type]:
    import torch
    import torch.nn as nn
    from torch.nn.utils.parametrizations import orthogonal

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms).to(x.dtype) * self.weight

    class _LowRankLinear(nn.Module):
        """Factorized linear map `up(down(x))` with bias on `up`."""

        def __init__(self, in_features: int, out_features: int, rank: int, init_std_scale: float = 0.05) -> None:
            super().__init__()
            self.down = nn.Linear(in_features, rank, bias=False)
            self.up = nn.Linear(rank, out_features, bias=True)
            nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(float(in_features)))
            nn.init.normal_(self.up.weight, std=init_std_scale / math.sqrt(float(rank)))
            nn.init.zeros_(self.up.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.up(self.down(x))

    def _make_lean_linear(in_features: int, out_features: int, rank: int, init_std_scale: float = 0.05) -> nn.Module:
        if rank > 0 and rank * (in_features + out_features) < in_features * out_features:
            return _LowRankLinear(in_features, out_features, rank, init_std_scale=init_std_scale)
        lin = nn.Linear(in_features, out_features, bias=True)
        nn.init.normal_(lin.weight, std=init_std_scale / math.sqrt(float(in_features)))
        nn.init.zeros_(lin.bias)
        return lin

    class _TrickshotWriteBlock(nn.Module):
        """Standardized residual MLP + full-rank or low-rank skip mapping native KV -> canonical `.kvlight`."""

        def __init__(self, d_in: int, d_out: int, hidden_dim: int, skip_rank: int) -> None:
            super().__init__()
            self.d_in = int(d_in)
            self.d_out = int(d_out)
            self.register_buffer("mu_in", torch.zeros(self.d_in, dtype=torch.float32))
            self.register_buffer("inv_sigma_in", torch.ones(1, dtype=torch.float32))

            if int(hidden_dim) > 0:
                self.norm: nn.Module | None = _RMSNorm(self.d_in)
                self.fc1: nn.Module | None = nn.Linear(self.d_in, int(hidden_dim), bias=True)
                self.act: nn.Module | None = nn.SiLU()
                self.fc2: nn.Module | None = nn.Linear(int(hidden_dim), self.d_out, bias=True)
                nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
                nn.init.zeros_(self.fc1.bias)
                nn.init.normal_(self.fc2.weight, std=1e-2 / math.sqrt(float(max(1, int(hidden_dim)))))
                nn.init.zeros_(self.fc2.bias)
            else:
                self.norm = None
                self.fc1 = None
                self.act = None
                self.fc2 = None

            if int(skip_rank) <= 0:
                self.skip_full: nn.Module | None = nn.Linear(self.d_in, self.d_out, bias=False)
                self.skip_down: nn.Module | None = None
                self.skip_up: nn.Module | None = None
                nn.init.normal_(self.skip_full.weight, std=0.05 / math.sqrt(float(self.d_in)))
            else:
                self.skip_full = None
                self.skip_down = nn.Linear(self.d_in, int(skip_rank), bias=False)
                self.skip_up = nn.Linear(int(skip_rank), self.d_out, bias=False)
                nn.init.normal_(self.skip_down.weight, std=1.0 / math.sqrt(float(self.d_in)))
                nn.init.normal_(self.skip_up.weight, std=0.05 / math.sqrt(float(max(1, int(skip_rank)))))

        def set_input_stats(self, mu: np.ndarray | torch.Tensor, sigma: float) -> None:
            t_mu = torch.as_tensor(mu, dtype=torch.float32).reshape(self.d_in)
            self.mu_in.copy_(t_mu.to(self.mu_in.device))
            self.inv_sigma_in.fill_(1.0 / max(float(sigma), 1e-6))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_std = (x.float() - self.mu_in) * self.inv_sigma_in
            skip_out = (
                self.skip_full(x_std)
                if self.skip_full is not None
                else self.skip_up(self.skip_down(x_std))
            )
            if self.fc1 is not None and self.fc2 is not None and self.norm is not None and self.act is not None:
                return self.fc2(self.act(self.fc1(self.norm(x_std)))) + skip_out
            return skip_out

    class _ValueDepthDeltaMLP(nn.Module):
        """2-layer SiLU MLP on depth-delta canonical features `[h_0..h_{B-1}, h_1-h_0..]`."""

        def __init__(self, d_in: int, d_out: int, hidden_dim: int) -> None:
            super().__init__()
            self.norm = _RMSNorm(d_in)
            self.fc1 = nn.Linear(d_in, hidden_dim, bias=True)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(hidden_dim, d_out, bias=True)
            nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
            nn.init.zeros_(self.fc1.bias)
            # Small non-zero init ensures non-zero gradient flow through fc1/norm at step 0
            nn.init.normal_(self.fc2.weight, std=1e-2 / math.sqrt(float(max(1, hidden_dim))))
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.act(self.fc1(self.norm(x))))

    class _TrickshotKVReadHeadModule(nn.Module):
        """Asymmetric K/V Read Head:
        - K: lean cross-band linear `k_proj` + per-head Cayley-orthogonal `k_rot` + `k_scale`.
        - V: cross-band depth-delta `[h_0..h_{B-1}, h_1-h_0..h_{B-1}-h_{B-2}]` SiLU residual
             MLP `v_net` + linear `v_skip`.
        """

        def __init__(
            self,
            d_hub: int,
            n_bands: int,
            n_kv: int,
            d_k: int,
            d_v: int,
            v_hidden: int = 160,
            *,
            k_rank: int = 32,
            v_skip_rank: int = 48,
        ) -> None:
            super().__init__()
            if n_bands < 1:
                raise ValueError(f"n_bands must be >= 1, got {n_bands}")
            self.d_hub = int(d_hub)
            self.n_bands = int(n_bands)
            self.n_kv = int(n_kv)
            self.d_k = int(d_k)
            self.d_v = int(d_v)
            self.v_hidden = int(v_hidden)

            k_in = self.n_bands * self.d_hub
            k_out = self.n_kv * self.d_k
            self.k_proj = _make_lean_linear(k_in, k_out, rank=int(k_rank), init_std_scale=0.5)
            self.k_rot = nn.ModuleList(
                [
                    orthogonal(nn.Linear(self.d_k, self.d_k, bias=False), orthogonal_map="cayley")
                    for _ in range(self.n_kv)
                ]
            )
            self.k_scale = nn.Parameter(torch.ones(self.n_kv, self.d_k, dtype=torch.float32))

            v_in = (2 * self.n_bands - 1) * self.d_hub
            v_out = self.n_kv * self.d_v
            self.v_net = _ValueDepthDeltaMLP(v_in, v_out, hidden_dim=self.v_hidden)
            self.v_skip = _make_lean_linear(v_in, v_out, rank=int(v_skip_rank), init_std_scale=0.1)

        def _normalize_bands(self, x: Any) -> tuple[torch.Tensor, bool]:
            if isinstance(x, (list, tuple)):
                items = [t.float() for t in x]
                if len(items) != self.n_bands:
                    raise ValueError(f"Expected {self.n_bands} bands, got {len(items)}")
                sample = items[0]
                if sample.ndim == 2:  # (S, d_hub)
                    stacked = torch.stack(items, dim=1).unsqueeze(0)
                    return stacked, True
                if sample.ndim == 3:
                    if sample.shape[-1] == self.d_hub:  # (B, S, d_hub)
                        return torch.stack(items, dim=2), False
                    # (S, H_c, D_c)
                    flat = [t.reshape(t.shape[0], self.d_hub) for t in items]
                    return torch.stack(flat, dim=1).unsqueeze(0), True
                if sample.ndim == 4:  # (B, S, H_c, D_c)
                    flat = [t.reshape(t.shape[0], t.shape[1], self.d_hub) for t in items]
                    return torch.stack(flat, dim=2), False
                raise ValueError(f"Unsupported per-band tensor shape {tuple(sample.shape)}")

            t = x.float()
            if t.ndim == 3:  # (S, n_bands, d_hub)
                if t.shape[1] != self.n_bands or t.shape[2] != self.d_hub:
                    raise ValueError(
                        f"Expected shape (S, {self.n_bands}, {self.d_hub}), got {tuple(t.shape)}"
                    )
                return t.unsqueeze(0), True
            if t.ndim == 4:
                if t.shape[2] == self.n_bands and t.shape[3] == self.d_hub:
                    return t, False  # (B, S, n_bands, d_hub)
                if t.shape[1] == self.n_bands and t.shape[2] * t.shape[3] == self.d_hub:
                    return t.reshape(1, t.shape[0], self.n_bands, self.d_hub), True  # (S, n_bands, H_c, D_c)
                if t.shape[0] == self.n_bands and t.shape[2] * t.shape[3] == self.d_hub:
                    return t.permute(1, 0, 2, 3).reshape(1, t.shape[1], self.n_bands, self.d_hub), True
            if t.ndim == 5 and t.shape[2] == self.n_bands and t.shape[3] * t.shape[4] == self.d_hub:
                return t.reshape(t.shape[0], t.shape[1], self.n_bands, self.d_hub), False
            raise ValueError(f"Unsupported bands tensor shape {tuple(t.shape)}")

        def forward(
            self,
            zk_bands: Any,
            zv_bands: Any | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if zv_bands is None:
                zv_bands = zk_bands
            zk, unbatched_k = self._normalize_bands(zk_bands)
            zv, _ = self._normalize_bands(zv_bands)
            b_sz, s_len, _, _ = zk.shape

            # K path: lean cross-band projection + Cayley-orthogonal per-head rotation + scale
            zk_flat = zk.reshape(b_sz, s_len, self.n_bands * self.d_hub)
            k_lin = self.k_proj(zk_flat).reshape(b_sz, s_len, self.n_kv, self.d_k)
            k_heads = [self.k_rot[h](k_lin[:, :, h, :]) for h in range(self.n_kv)]
            k_rot_out = torch.stack(k_heads, dim=2)
            k_hat = k_rot_out * self.k_scale.view(1, 1, self.n_kv, self.d_k)

            # V path: cross-band depth-delta [h_0..h_{B-1}, h_1-h_0..h_{B-1}-h_{B-2}]
            parts = [zv[:, :, b, :] for b in range(self.n_bands)]
            if self.n_bands > 1:
                deltas = [zv[:, :, b, :] - zv[:, :, b - 1, :] for b in range(1, self.n_bands)]
                parts.extend(deltas)
            v_feat = torch.cat(parts, dim=-1)
            v_hat = (self.v_net(v_feat) + self.v_skip(v_feat)).reshape(b_sz, s_len, self.n_kv, self.d_v)

            if unbatched_k:
                return k_hat.squeeze(0), v_hat.squeeze(0)
            return k_hat, v_hat

    class _TrickshotKVKeySpokeModule(nn.Module):
        """Full Write + Asymmetric Read `.kvkey` spoke for Plato's Cave & Trickshot."""

        def __init__(self, config: TrickshotSpokeConfig) -> None:
            super().__init__()
            self.config = config
            d_hub = config.canonical_flat_dim
            d_nat_k = config.native_k_flat_dim
            d_nat_v = config.native_v_flat_dim

            self.write_k = nn.ModuleDict()
            self.write_v = nn.ModuleDict()
            for b_idx in sorted(config.band_to_write_layer.keys()):
                bk = str(b_idx)
                self.write_k[bk] = _TrickshotWriteBlock(
                    d_nat_k, d_hub, hidden_dim=config.write_k_hidden, skip_rank=config.write_k_skip_rank
                )
                self.write_v[bk] = _TrickshotWriteBlock(
                    d_nat_v, d_hub, hidden_dim=config.write_v_hidden, skip_rank=config.write_v_skip_rank
                )

            self.read_heads = nn.ModuleDict()
            for phys_l in config.global_layer_indices:
                lk = str(phys_l)
                self.read_heads[lk] = _TrickshotKVReadHeadModule(
                    d_hub=d_hub,
                    n_bands=config.n_bands,
                    n_kv=config.num_kv_heads,
                    d_k=config.head_dim_k,
                    d_v=config.head_dim_v,
                    v_hidden=config.read_v_hidden,
                    k_rank=config.read_k_rank,
                    v_skip_rank=config.read_v_skip_rank,
                )

        def init_stats_from_numpy(
            self,
            cal_k: dict[int, np.ndarray],
            cal_v: dict[int, np.ndarray],
        ) -> None:
            for b_idx, phys_l in self.config.band_to_write_layer.items():
                k_arr = np.asarray(cal_k[phys_l], dtype=np.float32).reshape(-1, self.config.native_k_flat_dim)
                v_arr = np.asarray(cal_v[phys_l], dtype=np.float32).reshape(-1, self.config.native_v_flat_dim)
                k_mu = k_arr.mean(axis=0)
                v_mu = v_arr.mean(axis=0)
                k_sig = float(np.sqrt(np.mean((k_arr - k_mu) ** 2))) + 1e-6
                v_sig = float(np.sqrt(np.mean((v_arr - v_mu) ** 2))) + 1e-6
                self.write_k[str(b_idx)].set_input_stats(k_mu, k_sig)
                self.write_v[str(b_idx)].set_input_stats(v_mu, v_sig)

        def write_to_canonical(
            self,
            native_prerope: dict[int, tuple[torch.Tensor, torch.Tensor]],
            *,
            quantize_3bit_ste: bool = False,
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            hc = self.config.canonical_num_heads
            dc = self.config.canonical_head_dim
            for b_idx, phys_l in self.config.band_to_write_layer.items():
                k_nat, v_nat = native_prerope[phys_l]
                lead = k_nat.shape[:-2]
                zk = self.write_k[str(b_idx)](k_nat.reshape(*lead, -1)).reshape(*lead, hc, dc)
                zv = self.write_v[str(b_idx)](v_nat.reshape(*lead, -1)).reshape(*lead, hc, dc)
                if quantize_3bit_ste:
                    zk = unit_sphere_3bit_ste(zk)
                    zv = unit_sphere_3bit_ste(zv)
                out[b_idx] = (zk, zv)
            return out

        def read_from_canonical(
            self,
            canonical_bands: dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            bands_sorted = sorted(self.config.band_to_write_layer.keys())
            zk_list = [canonical_bands[b][0] for b in bands_sorted]
            zv_list = [canonical_bands[b][1] for b in bands_sorted]
            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for phys_l in self.config.global_layer_indices:
                k_hat, v_hat = self.read_heads[str(phys_l)](zk_list, zv_list)
                out[phys_l] = (k_hat, v_hat)
            return out

        def write_parameters(self) -> list[nn.Parameter]:
            return list(self.write_k.parameters()) + list(self.write_v.parameters())

        def read_parameters(self) -> list[nn.Parameter]:
            return list(self.read_heads.parameters())

        def _baked_state_tensors(self) -> dict[str, torch.Tensor]:
            # Ignore transient Cayley `.base` buffers so budget matches baked `.kvkey` export
            return {
                k: v
                for k, v in self.state_dict().items()
                if not k.endswith(".base")
            }

        def kv_split_elements(self) -> tuple[int, int]:
            k_elems = 0
            v_elems = 0
            for name, tensor in self._baked_state_tensors().items():
                n = int(tensor.numel())
                if (
                    name.startswith("write_k.")
                    or ".k_proj." in name
                    or ".k_rot." in name
                    or ".k_net." in name
                    or ".k_skip." in name
                    or ".k_band_skip." in name
                    or ".dw_conv." in name
                    or name.endswith(".k_scale")
                ):
                    k_elems += n
                elif name.startswith("write_v.") or ".v_net." in name or ".v_skip." in name:
                    v_elems += n
            return k_elems, v_elems

        def fp16_num_elements(self) -> int:
            return sum(int(t.numel()) for t in self._baked_state_tensors().values())

        def fp16_bytes(self) -> int:
            return self.fp16_num_elements() * 2

        def fp16_mb(self) -> float:
            return self.fp16_bytes() / (1024.0 * 1024.0)

        def audit_budget(self, max_bytes: int = MAX_KVKEY_BYTES) -> dict[str, Any]:
            n_bytes = self.fp16_bytes()
            k_elems, v_elems = self.kv_split_elements()
            k_bytes = k_elems * 2
            v_bytes = v_elems * 2
            denom = max(1, k_bytes + v_bytes)
            mb = n_bytes / (1024.0 * 1024.0)
            return {
                "model_id": self.config.model_id,
                "fp16_elements": self.fp16_num_elements(),
                "fp16_bytes": n_bytes,
                "fp16_mb": round(mb, 4),
                "budget_mb": round(max_bytes / (1024.0 * 1024.0), 4),
                "within_budget": n_bytes < max_bytes,
                "k_fp16_bytes": k_bytes,
                "v_fp16_bytes": v_bytes,
                "k_fp16_mb": round(k_bytes / (1024.0 * 1024.0), 4),
                "v_fp16_mb": round(v_bytes / (1024.0 * 1024.0), 4),
                "k_fraction": round(k_bytes / denom, 4),
                "v_fraction": round(v_bytes / denom, 4),
                "active_parametrizations": count_active_parametrizations(self),
            }

        def export_fp16_state_dict(self) -> dict[str, Any]:
            if count_active_parametrizations(self) > 0:
                export_mod = copy.deepcopy(self)
                bake_cayley_for_export(export_mod)
            else:
                export_mod = self
            return {
                "schema": "kvhawk.kvkey_trickshot/v1.0",
                "config": self.config.to_dict(),
                "state_dict": {k: v.detach().cpu().half() for k, v in export_mod.state_dict().items()},
                "budget_audit": export_mod.audit_budget(),
            }

        def load_fp16_state_dict(self, payload: dict[str, Any]) -> None:
            sd = {k: v.float() for k, v in payload["state_dict"].items()}
            has_param_keys = any("parametrizations." in k for k in sd)
            if not has_param_keys and count_active_parametrizations(self) > 0:
                bake_cayley_for_export(self)
            self.load_state_dict(sd, strict=True)

    def _build_depth_delta_features(z: torch.Tensor, n_bands: int) -> torch.Tensor:
        parts = [z[:, :, b, :] for b in range(n_bands)]
        if n_bands > 1:
            parts.extend(z[:, :, b, :] - z[:, :, b - 1, :] for b in range(1, n_bands))
        return torch.cat(parts, dim=-1)

    class _InvertedTrickshotKVReadHeadModule(nn.Module):
        """v2.3.1 Inverted Trickshot Read Head (`attention_k_eq_v=False`):
        - K: high-capacity nonlinear cross-band depth-delta SiLU MLP `k_net` + `k_skip` + `k_scale`.
        - V: cross-band depth-delta SiLU MLP `v_net` (bottleneck layers) + lean skip `v_skip`.
        """

        def __init__(
            self,
            d_hub: int,
            n_bands: int,
            n_kv: int,
            d_k: int,
            d_v: int,
            *,
            k_hidden: int = 384,
            k_skip_rank: int = 64,
            v_hidden: int = 192,
            v_skip_rank: int = 48,
            primary_band_idx: int | None = None,
            full_band_k_skip: bool = False,
            k_causal_conv_kernel: int = 0,
        ) -> None:
            super().__init__()
            if n_bands < 1:
                raise ValueError(f"n_bands must be >= 1, got {n_bands}")
            if int(k_causal_conv_kernel) < 0:
                raise ValueError(f"k_causal_conv_kernel must be >= 0, got {k_causal_conv_kernel}")
            self.d_hub = int(d_hub)
            self.n_bands = int(n_bands)
            self.n_kv = int(n_kv)
            self.d_k = int(d_k)
            self.d_v = int(d_v)
            self.k_hidden = int(k_hidden)
            self.v_hidden = int(v_hidden)
            self.primary_band_idx = int(primary_band_idx) if primary_band_idx is not None else 0
            self.k_causal_conv_kernel = int(k_causal_conv_kernel)

            feat_in = (2 * self.n_bands - 1) * self.d_hub
            k_out = self.n_kv * self.d_k
            v_out = self.n_kv * self.d_v

            self.k_net: nn.Module | None = (
                _ValueDepthDeltaMLP(feat_in, k_out, hidden_dim=self.k_hidden) if self.k_hidden > 0 else None
            )
            self.k_skip = _make_lean_linear(feat_in, k_out, rank=int(k_skip_rank), init_std_scale=0.15)
            if full_band_k_skip and primary_band_idx is not None:
                self.k_band_skip: nn.Module | None = nn.Linear(self.d_hub, k_out, bias=True)
                nn.init.normal_(self.k_band_skip.weight, std=0.05 / math.sqrt(float(self.d_hub)))
                nn.init.zeros_(self.k_band_skip.bias)
            else:
                self.k_band_skip = None
            self.k_scale = nn.Parameter(torch.ones(self.n_kv, self.d_k, dtype=torch.float32))
            if self.k_causal_conv_kernel > 0:
                # Strictly causal left-padded zero-init residual depthwise conv1d in Pre-RoPE K space
                self.dw_conv: nn.Module | None = nn.Conv1d(
                    k_out,
                    k_out,
                    kernel_size=self.k_causal_conv_kernel,
                    groups=k_out,
                    bias=False,
                )
                nn.init.zeros_(self.dw_conv.weight)
            else:
                self.dw_conv = None

            self.v_net: nn.Module | None = (
                _ValueDepthDeltaMLP(feat_in, v_out, hidden_dim=self.v_hidden) if self.v_hidden > 0 else None
            )
            self.v_skip = _make_lean_linear(feat_in, v_out, rank=int(v_skip_rank), init_std_scale=0.1)

        def forward(
            self,
            zk_bands: Any,
            zv_bands: Any | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            import torch.nn.functional as F

            if zv_bands is None:
                zv_bands = zk_bands
            zk, unbatched_k = _TrickshotKVReadHeadModule._normalize_bands(self, zk_bands)
            zv, _ = _TrickshotKVReadHeadModule._normalize_bands(self, zv_bands)
            b_sz, s_len, _, _ = zk.shape

            k_feat = _build_depth_delta_features(zk, self.n_bands)
            k_raw = self.k_skip(k_feat)
            if self.k_band_skip is not None:
                k_raw = k_raw + self.k_band_skip(zk[:, :, self.primary_band_idx, :])
            if self.k_net is not None:
                k_raw = k_raw + self.k_net(k_feat)
            k_pw = k_raw.reshape(b_sz, s_len, self.n_kv, self.d_k) * self.k_scale.view(1, 1, self.n_kv, self.d_k)
            if self.dw_conv is not None:
                k_pw_c = k_pw.reshape(b_sz, s_len, self.n_kv * self.d_k).transpose(1, 2)
                k_conv_c = self.dw_conv(F.pad(k_pw_c, (self.k_causal_conv_kernel - 1, 0)))
                k_hat = k_pw + k_conv_c.transpose(1, 2).reshape(b_sz, s_len, self.n_kv, self.d_k)
            else:
                k_hat = k_pw

            v_feat = _build_depth_delta_features(zv, self.n_bands)
            v_raw = self.v_skip(v_feat)
            if self.v_net is not None:
                v_raw = v_raw + self.v_net(v_feat)
            v_hat = v_raw.reshape(b_sz, s_len, self.n_kv, self.d_v)

            if unbatched_k:
                return k_hat.squeeze(0), v_hat.squeeze(0)
            return k_hat, v_hat

    class _InvertedTrickshotKVKeySpokeModule(_TrickshotKVKeySpokeModule):
        """Full Write + Inverted Asymmetric Read `.kvkey` spoke (`attention_k_eq_v=False`)."""

        def __init__(self, config: InvertedTrickshotSpokeConfig) -> None:
            nn.Module.__init__(self)
            self.config = config
            d_hub = config.canonical_flat_dim
            d_nat_k = config.native_k_flat_dim
            d_nat_v = config.native_v_flat_dim

            self.write_k = nn.ModuleDict()
            self.write_v = nn.ModuleDict()
            for b_idx in sorted(config.band_to_write_layer.keys()):
                bk = str(b_idx)
                self.write_k[bk] = _TrickshotWriteBlock(
                    d_nat_k, d_hub, hidden_dim=config.write_k_hidden, skip_rank=config.write_k_skip_rank
                )
                self.write_v[bk] = _TrickshotWriteBlock(
                    d_nat_v, d_hub, hidden_dim=config.write_v_hidden, skip_rank=config.write_v_skip_rank
                )

            bottleneck_set = set(int(x) for x in config.bottleneck_layers)
            self.read_heads = nn.ModuleDict()
            for phys_l in config.global_layer_indices:
                is_bn = int(phys_l) in bottleneck_set
                self.read_heads[str(phys_l)] = _InvertedTrickshotKVReadHeadModule(
                    d_hub=d_hub,
                    n_bands=config.n_bands,
                    n_kv=config.num_kv_heads,
                    d_k=config.head_dim_k,
                    d_v=config.head_dim_v,
                    k_hidden=config.read_k_hidden_bottleneck if is_bn else config.read_k_hidden_early,
                    k_skip_rank=config.read_k_skip_rank_bottleneck if is_bn else config.read_k_skip_rank_early,
                    v_hidden=config.read_v_hidden_bottleneck if is_bn else config.read_v_hidden_early,
                    v_skip_rank=config.read_v_skip_rank_bottleneck if is_bn else config.read_v_skip_rank_early,
                    primary_band_idx=int(config.layer_to_read_band[int(phys_l)]),
                    full_band_k_skip=bool(config.read_k_full_band_skip),
                    k_causal_conv_kernel=int(config.k_causal_conv_kernel),
                )

        def export_fp16_state_dict(self) -> dict[str, Any]:
            payload = super().export_fp16_state_dict()
            payload["schema"] = "kvhawk.kvkey_inverted_trickshot/v1.0"
            return payload

    return (
        _TrickshotKVReadHeadModule,
        _TrickshotKVKeySpokeModule,
        _InvertedTrickshotKVReadHeadModule,
        _InvertedTrickshotKVKeySpokeModule,
    )


def TrickshotKVReadHead(
    d_hub: int,
    n_bands: int,
    n_kv: int,
    d_k: int,
    d_v: int,
    v_hidden: int = 160,
    *,
    k_rank: int = 32,
    v_skip_rank: int = 48,
) -> Any:
    """Factory creating a `TrickshotKVReadHead` PyTorch `nn.Module` (lazy-torch)."""
    read_cls, _, _, _ = _build_torch_classes()
    return read_cls(
        d_hub=d_hub,
        n_bands=n_bands,
        n_kv=n_kv,
        d_k=d_k,
        d_v=d_v,
        v_hidden=v_hidden,
        k_rank=k_rank,
        v_skip_rank=v_skip_rank,
    )


def TrickshotKVKeySpoke(config: TrickshotSpokeConfig) -> Any:
    """Factory creating a `TrickshotKVKeySpoke` PyTorch `nn.Module` (lazy-torch)."""
    _, spoke_cls, _, _ = _build_torch_classes()
    return spoke_cls(config)


def InvertedTrickshotKVReadHead(
    d_hub: int,
    n_bands: int,
    n_kv: int,
    d_k: int,
    d_v: int,
    *,
    k_hidden: int = 384,
    k_skip_rank: int = 64,
    v_hidden: int = 192,
    v_skip_rank: int = 48,
    k_causal_conv_kernel: int = 0,
) -> Any:
    """Factory creating an `InvertedTrickshotKVReadHead` PyTorch `nn.Module` (lazy-torch)."""
    _, _, inv_read_cls, _ = _build_torch_classes()
    return inv_read_cls(
        d_hub=d_hub,
        n_bands=n_bands,
        n_kv=n_kv,
        d_k=d_k,
        d_v=d_v,
        k_hidden=k_hidden,
        k_skip_rank=k_skip_rank,
        v_hidden=v_hidden,
        v_skip_rank=v_skip_rank,
        k_causal_conv_kernel=k_causal_conv_kernel,
    )


def InvertedTrickshotKVKeySpoke(config: InvertedTrickshotSpokeConfig) -> Any:
    """Factory creating an `InvertedTrickshotKVKeySpoke` PyTorch `nn.Module` (lazy-torch)."""
    _, _, _, inv_spoke_cls = _build_torch_classes()
    return inv_spoke_cls(config)


__all__ = [
    "E2B_TRICKSHOT_MAX_BYTES",
    "E4B_TRICKSHOT_MAX_BYTES",
    "InvertedTrickshotKVKeySpoke",
    "InvertedTrickshotKVReadHead",
    "InvertedTrickshotSpokeConfig",
    "TrickshotKVKeySpoke",
    "TrickshotKVReadHead",
    "TrickshotSpokeConfig",
    "apply_rotary_pos_emb_torch",
    "bake_cayley_for_export",
    "cave_value_loss",
    "count_active_parametrizations",
    "coupled_attn_output_wo_loss",
    "key_routing_kl_loss",
]
