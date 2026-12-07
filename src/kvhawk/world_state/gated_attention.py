"""KVHawk v2.0 Phase 0 Gated Attention, Cartridge Hop-2 Adapter, and L-8 Interrupt Probe.

PyTorch module (lazily exposed by kvhawk.world_state.__init__ to preserve ZERO_TORCH_OK).
Uses PyTorch native SDPA (safe on Blackwell sm_120 and TPU v6e-1).
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

E2B_GLOBAL_KV_LAYERS: tuple[int, ...] = (4, 9, 14)
E2B_NUM_KV_SHARED_LAYERS: int = 20
GEMMA26B_GLOBAL_KV_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29)


class ExecMode(IntEnum):
    """Execution mode for KVHawkGatedAttention."""

    REFLEX = 0
    CARTRIDGE = 1
    PROCEDURAL = 2


class RMSNorm(nn.Module):
    """RMSNorm supporting trainable (q_norm), frozen (k_norm), and unscaled (v_norm) modes."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        elementwise_affine: bool = True,
        frozen: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim), requires_grad=not frozen)
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * inv_rms
        if self.weight is not None:
            out = out * self.weight.float()
        return out.to(orig_dtype)


class LoRALinear(nn.Module):
    """Linear projection with optional low-rank LoRA and strict frozen-base support.

    When allow_lora=False (used for W_K and W_V), base weights are strictly frozen
    and no LoRA parameters exist, guaranteeing grad is None and KV-cache invariance.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        bias: bool = False,
        allow_lora: bool = True,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.allow_lora = allow_lora
        self.rank = rank if allow_lora else 0
        self.alpha = alpha
        self.scaling = (alpha / rank) if (allow_lora and rank > 0) else 0.0

        self.base = nn.Linear(in_features, out_features, bias=bias)
        if freeze_base:
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

        if allow_lora and rank > 0:
            self.lora_A = nn.Parameter(torch.empty(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_A is not None and self.lora_B is not None:
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            out = out + lora_out
        return out


class CartridgeHop2Adapter(nn.Module):
    """(T_K, T_V) Pre-RoPE runtime adapter applied once on Hop-2 page-in.

    Targets Global KV-owning layers:
      - Gemma-4 E2B: [4, 9, 14] (separate T_K, T_V adapters)
      - Gemma-4 26B-A4B: [5, 11, 17, 23, 29] (unified K == V, so T_V shares T_K)

    Initialized as an exact identity residual (x + B(A(x)), B=0) so Pre-RoPE
    cartridges start lossless at step 0. Tracks applied_page_ids to enforce
    strict apply-once semantics on Hop-2 page-in.
    """

    def __init__(
        self,
        head_dim: int = 512,
        *,
        rank: int = 16,
        global_kv_layers: tuple[int, ...] = E2B_GLOBAL_KV_LAYERS,
        unified_k_eq_v: bool = False,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rank = rank
        self.global_kv_layers = tuple(global_kv_layers)
        self.unified_k_eq_v = unified_k_eq_v
        self._applied_pages: set[tuple[int, int]] = set()

        self.t_k_down = nn.ModuleDict()
        self.t_k_up = nn.ModuleDict()
        self.t_v_down = nn.ModuleDict()
        self.t_v_up = nn.ModuleDict()

        for layer_idx in self.global_kv_layers:
            key = str(layer_idx)
            k_down = nn.Linear(head_dim, rank, bias=False)
            k_up = nn.Linear(rank, head_dim, bias=False)
            nn.init.zeros_(k_up.weight)
            self.t_k_down[key] = k_down
            self.t_k_up[key] = k_up

            if not unified_k_eq_v:
                v_down = nn.Linear(head_dim, rank, bias=False)
                v_up = nn.Linear(rank, head_dim, bias=False)
                nn.init.zeros_(v_up.weight)
                self.t_v_down[key] = v_down
                self.t_v_up[key] = v_up

    def reset_page_tracking(self) -> None:
        self._applied_pages.clear()

    def is_global_kv_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.global_kv_layers

    def forward(
        self,
        layer_idx: int,
        k_pre_rope: torch.Tensor,
        v_pre_rope: torch.Tensor,
        *,
        page_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply (T_K, T_V) once on Hop-2 page-in for Global KV-owning layers."""
        if not self.is_global_kv_layer(layer_idx):
            return k_pre_rope, v_pre_rope

        if page_id is not None:
            token = (layer_idx, page_id)
            if token in self._applied_pages:
                return k_pre_rope, v_pre_rope
            self._applied_pages.add(token)

        key = str(layer_idx)
        k_out = k_pre_rope + self.t_k_up[key](self.t_k_down[key](k_pre_rope))
        if self.unified_k_eq_v:
            # Gemma-4 26B-A4B unified K == V invariant
            return k_out, k_out
        v_out = v_pre_rope + self.t_v_up[key](self.t_v_down[key](v_pre_rope))
        return k_out, v_out


def apply_partial_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    rope_fraction: float = 0.25,
    theta: float = 1_000_000.0,
) -> torch.Tensor:
    """Apply p-RoPE (default 0.25 rotary fraction, 0.75 NoPE) to (B, H, T, D)."""
    d = x.shape[-1]
    rot_dim = int(d * rope_fraction)
    rot_dim = rot_dim - (rot_dim % 2)
    if rot_dim <= 0:
        return x

    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]

    half = rot_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    # positions: (T,) or (B, T)
    if positions.dim() == 1:
        freqs = torch.outer(positions.float(), inv_freq)  # (T, half)
        cos = freqs.cos()[None, None, :, :].to(x.dtype)
        sin = freqs.sin()[None, None, :, :].to(x.dtype)
    else:
        freqs = positions.float().unsqueeze(-1) * inv_freq[None, None, :]  # (B, T, half)
        cos = freqs.cos().unsqueeze(1).to(x.dtype)
        sin = freqs.sin().unsqueeze(1).to(x.dtype)

    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    out_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


@dataclass
class AttentionKVCache:
    """Dual-bank KV cache separating trunk KV from Procedural LoopCache KV."""

    trunk_kv: dict[int, tuple[torch.Tensor, torch.Tensor]]
    loop_kv: dict[int, tuple[torch.Tensor, torch.Tensor]]

    @classmethod
    def empty(cls) -> "AttentionKVCache":
        return cls(trunk_kv={}, loop_kv={})


class KVHawkGatedAttention(nn.Module):
    """KVHawk v2.0 Gated Attention for Gemma-4 E2B and 26B-A4B.

    Architectural invariants:
      - Dual head_dim: 256 (sliding window) / 512 (global).
      - Unfrozen q_norm, frozen k_norm, unscaled parameter-free v_norm.
      - Strictly frozen W_K / W_V (NO LoRA, grad is None); LoRA on W_Q / W_O.
      - Unified K == V option for Gemma-4 26B-A4B global layers.
      - Cross-layer KV sharing (e.g. num_kv_shared_layers=20 on E2B).
      - p-RoPE 0.25 + Cartridge-Mode NoPE bypass (ExecMode.CARTRIDGE).
      - Post-SDPA G1 multiplicative sigmoid Head-Router gate.
      - LoopCache KV isolation on {0, 1, first_global_layer} in ExecMode.PROCEDURAL.
      - PyTorch native SDPA (safe on Blackwell sm_120).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        *,
        layer_idx: int = 0,
        is_global: bool = False,
        sliding_head_dim: int = 256,
        global_head_dim: int = 512,
        first_global_layer: int = 4,
        kv_sharing_source_layer: int | None = None,
        unified_k_eq_v: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        rope_fraction: float = 0.25,
        rope_theta: float = 1_000_000.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.layer_idx = layer_idx
        self.is_global = is_global
        self.head_dim = global_head_dim if is_global else sliding_head_dim
        self.first_global_layer = first_global_layer
        self.loop_isolated_layers: frozenset[int] = frozenset({0, 1, first_global_layer})
        self.kv_sharing_source_layer = kv_sharing_source_layer
        self.unified_k_eq_v = unified_k_eq_v and is_global
        self.rope_fraction = rope_fraction
        self.rope_theta = rope_theta

        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.num_kv_groups = num_heads // num_kv_heads

        # Q and O have LoRA adapters; W_K and W_V are strictly frozen with NO LoRA
        self.q_proj = LoRALinear(
            hidden_size,
            num_heads * self.head_dim,
            rank=lora_rank,
            alpha=lora_alpha,
            allow_lora=True,
            freeze_base=True,
        )
        self.k_proj = LoRALinear(
            hidden_size,
            num_kv_heads * self.head_dim,
            allow_lora=False,
            freeze_base=True,
        )
        if self.unified_k_eq_v:
            # Share W_V directly with W_K so K == V on 26B-A4B global layers
            self.v_proj = self.k_proj
        else:
            self.v_proj = LoRALinear(
                hidden_size,
                num_kv_heads * self.head_dim,
                allow_lora=False,
                freeze_base=True,
            )

        self.o_proj = LoRALinear(
            num_heads * self.head_dim,
            hidden_size,
            rank=lora_rank,
            alpha=lora_alpha,
            allow_lora=True,
            freeze_base=True,
        )

        # Unfrozen q_norm, frozen k_norm, unscaled parameter-free v_norm
        self.q_norm = RMSNorm(self.head_dim, elementwise_affine=True, frozen=False)
        self.k_norm = RMSNorm(self.head_dim, elementwise_affine=True, frozen=True)
        self.v_norm = RMSNorm(self.head_dim, elementwise_affine=False, frozen=True)

        # Post-SDPA G1 multiplicative sigmoid Head-Router gate (trainable)
        self.g1_gate = nn.Linear(hidden_size, num_heads, bias=True)
        nn.init.zeros_(self.g1_gate.weight)
        nn.init.zeros_(self.g1_gate.bias)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_kv_groups == 1:
            return x
        b, kv_h, t, d = x.shape
        return (
            x.unsqueeze(2)
            .expand(b, kv_h, self.num_kv_groups, t, d)
            .reshape(b, self.num_heads, t, d)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        exec_mode: ExecMode = ExecMode.REFLEX,
        kv_cache: AttentionKVCache | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        cartridge_adapter: CartridgeHop2Adapter | None = None,
        cartridge_page_id: int | None = None,
        positions: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run KVHawkGatedAttention forward pass via PyTorch SDPA."""
        b, t, _ = hidden_states.shape
        device = hidden_states.device

        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)

        # Cross-layer KV sharing (e.g. 20 shared layers on E2B)
        kv_is_shared = False
        if self.kv_sharing_source_layer is not None and shared_kv is not None:
            k, v = shared_kv
            kv_is_shared = True
        elif (
            self.kv_sharing_source_layer is not None
            and kv_cache is not None
            and self.kv_sharing_source_layer in kv_cache.trunk_kv
        ):
            k, v = kv_cache.trunk_kv[self.kv_sharing_source_layer]
            kv_is_shared = True
        else:
            k_raw = self.k_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.unified_k_eq_v:
                v_raw = k_raw
            else:
                v_raw = self.v_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

            # Optional Pre-RoPE CartridgeHop2Adapter on Global KV-owning layers
            if cartridge_adapter is not None and self.is_global:
                k_raw, v_raw = cartridge_adapter(
                    self.layer_idx, k_raw, v_raw, page_id=cartridge_page_id
                )

            k = self.k_norm(k_raw)
            v = self.v_norm(v_raw)

        # p-RoPE 0.25 with Cartridge-Mode NoPE bypass (never double-rotate shared KV!)
        if positions is None:
            positions = torch.arange(t, device=device)

        if exec_mode != ExecMode.CARTRIDGE:
            q = apply_partial_rope(
                q, positions, rope_fraction=self.rope_fraction, theta=self.rope_theta
            )
            if not kv_is_shared and k.shape[2] == positions.shape[-1]:
                k = apply_partial_rope(
                    k, positions, rope_fraction=self.rope_fraction, theta=self.rope_theta
                )
        # In ExecMode.CARTRIDGE: NoPE bypass — neither Q nor cartridge K receives RoPE rotation.

        # LoopCache KV isolation on {0, 1, first_global_layer} during PROCEDURAL mode
        if kv_cache is not None:
            use_loop_cache = (
                exec_mode == ExecMode.PROCEDURAL
                and self.layer_idx in self.loop_isolated_layers
            )
            bank = kv_cache.loop_kv if use_loop_cache else kv_cache.trunk_kv
            if self.layer_idx in bank:
                prev_k, prev_v = bank[self.layer_idx]
                k_full = torch.cat([prev_k, k], dim=2)
                v_full = torch.cat([prev_v, v], dim=2)
            else:
                k_full, v_full = k, v
            bank[self.layer_idx] = (k_full, v_full)
        else:
            k_full, v_full = k, v

        k_exp = self._expand_kv(k_full)
        v_exp = self._expand_kv(v_full)

        # Native PyTorch SDPA (sm_120 & TPU v6e-1 safe)
        use_causal = is_causal and (q.shape[2] == k_exp.shape[2])
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=use_causal)

        # Post-SDPA G1 multiplicative sigmoid Head-Router gate
        # g1: (B, T, H) -> (B, H, T, 1)
        g1 = torch.sigmoid(self.g1_gate(hidden_states)).transpose(1, 2).unsqueeze(-1)
        gated_out = attn_out * g1

        merged = gated_out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        out = self.o_proj(merged)
        return out, (k_full, v_full)


class LMinus8DualInterruptProbe(nn.Module):
    """FP16 sidecar probe at layer L-8 with calibrated Dual Gate and LoopGuard K=3 debounce.

    Calibrated Dual Gate:
      raw_trigger = ((max_dir_cos > 0.60) & (uncert > 0.42)) | (uncert > 0.80)

    LoopGuard:
      Debounced K=3 2-of-3 stagnation vote with cooldown counter so transient
      single-step spikes never trigger chatter-loops.
    """

    def __init__(
        self,
        hidden_size: int,
        centroid_dim: int = 128,
        *,
        cos_threshold: float = 0.60,
        uncert_low: float = 0.42,
        uncert_high: float = 0.80,
        loop_guard_window: int = 3,
        loop_guard_min_votes: int = 2,
        cooldown_steps: int = 4,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.centroid_dim = centroid_dim
        self.cos_threshold = cos_threshold
        self.uncert_low = uncert_low
        self.uncert_high = uncert_high
        self.loop_guard_window = loop_guard_window
        self.loop_guard_min_votes = loop_guard_min_votes
        self.cooldown_steps = cooldown_steps

        self.centroid_proj = nn.Linear(hidden_size, centroid_dim, bias=False, dtype=dtype)
        self.uncertainty_head = nn.Linear(hidden_size, 1, bias=True, dtype=dtype)

        self._vote_window: collections.deque[bool] = collections.deque(maxlen=loop_guard_window)
        self.cooldown_remaining: int = 0

    def reset_loop_guard(self) -> None:
        self._vote_window.clear()
        self.cooldown_remaining = 0

    def evaluate_dual_gate(
        self,
        max_dir_cos: torch.Tensor,
        uncert: torch.Tensor,
    ) -> torch.Tensor:
        """Calibrated Dual Gate: ((max_dir_cos > 0.60) & (uncert > 0.42)) | (uncert > 0.80)."""
        return ((max_dir_cos > self.cos_threshold) & (uncert > self.uncert_low)) | (
            uncert > self.uncert_high
        )

    def step_loop_guard(self, raw_trigger: bool) -> dict[str, Any]:
        """Advance K=3 2-of-3 debounced stagnation vote with cooldown counter."""
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            self._vote_window.append(False)
            return {
                "fire_interrupt": False,
                "votes": sum(self._vote_window),
                "cooldown_remaining": self.cooldown_remaining,
                "suppressed_by_cooldown": True,
            }

        self._vote_window.append(bool(raw_trigger))
        votes = sum(self._vote_window)
        fire = votes >= self.loop_guard_min_votes
        if fire:
            self.cooldown_remaining = self.cooldown_steps
            self._vote_window.clear()
        return {
            "fire_interrupt": fire,
            "votes": votes,
            "cooldown_remaining": self.cooldown_remaining,
            "suppressed_by_cooldown": False,
        }

    def forward(
        self,
        hidden_l_minus_8: torch.Tensor,
        dir_centroids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute FP16 centroid cosine similarity, uncertainty, and Dual Gate trigger.

        Args:
            hidden_l_minus_8: (B, D) or (B, T, D) hidden states from layer L-8.
            dir_centroids: (M, centroid_dim) directory cartridge centroids.
        """
        probe_dtype = self.centroid_proj.weight.dtype
        h = hidden_l_minus_8.to(probe_dtype)
        proj = self.centroid_proj(h)  # (..., C)
        uncert = torch.sigmoid(self.uncertainty_head(h).float()).squeeze(-1)

        proj_norm = F.normalize(proj.float(), p=2, dim=-1)
        cent_norm = F.normalize(dir_centroids.float(), p=2, dim=-1)
        cos_sim = torch.matmul(proj_norm, cent_norm.transpose(-1, -2))  # (..., M)
        max_dir_cos, best_dir_idx = cos_sim.max(dim=-1)
        raw_trigger = self.evaluate_dual_gate(max_dir_cos, uncert)

        return {
            "proj": proj,
            "max_dir_cos": max_dir_cos,
            "best_dir_idx": best_dir_idx,
            "uncertainty": uncert,
            "raw_trigger": raw_trigger,
        }
