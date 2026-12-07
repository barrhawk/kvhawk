"""KVHawk v2.0 Phase 0 PhysCost-Context Dr.GRPO & Chunked 262K Softcapped Log-Prob Kernel.

PyTorch module (lazily exposed by kvhawk.world_state.__init__ to preserve ZERO_TORCH_OK).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class PhysCostRewardConfig:
    """Counterfactual Oracle physical-cost reward parameters."""

    # <noop>
    noop_clean_reward: float = 0.25
    noop_missed_drift_penalty: float = -0.65  # Counterfactual Oracle Missed-Drift SLA Penalty

    # <ground>
    ground_info_gain_scale: float = 0.85
    ground_phys_cost: float = 0.10
    ground_unnecessary_penalty: float = -0.20

    # <spawn>
    spawn_verified_reward: float = 1.00
    spawn_cow_phys_cost: float = 0.28  # Net +0.72 when prereq_verified=True
    spawn_blind_fork_bomb_penalty: float = -0.63  # Blind fork-bomb penalty

    # <compact>
    compact_base_reward: float = 0.75
    compact_cot_eviction_scale: float = 0.25
    compact_phys_cost: float = 0.08
    compact_premature_penalty: float = -0.35

    # <act:...> reflex action
    reflex_valid_reward: float = 1.00
    reflex_spurious_penalty: float = -0.30

    # WhiskerPool speculative pre-loading (Hit * Latency_Saved - C_whisker, hard K <= 4)
    whisker_phys_cost: float = 0.08
    whisker_latency_saved_scale: float = 1.0
    whisker_max_active: int = 4
    whisker_spam_penalty: float = -0.85

    # Dr.GRPO optimization
    winsor_clip: float = 1.5
    clip_eps: float = 0.20
    kl_beta: float = 0.01
    vocab_chunk_size: int = 256
    logit_softcap: float = 30.0


def _chunk_lse_and_target(
    hidden_flat: torch.Tensor,
    w_chunk: torch.Tensor,
    target_flat: torch.Tensor,
    v_start: int,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (chunk_logsumexp, chunk_target_logit) for a vocab slice without full logits."""
    logits = F.linear(hidden_flat, w_chunk).float()  # (N, chunk_v)
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    chunk_lse = torch.logsumexp(logits, dim=-1)  # (N,)

    v_end = v_start + w_chunk.shape[0]
    in_chunk = (target_flat >= v_start) & (target_flat < v_end)
    local_idx = (target_flat - v_start).clamp(0, w_chunk.shape[0] - 1)
    gathered = logits.gather(dim=-1, index=local_idx.unsqueeze(-1)).squeeze(-1)
    target_contrib = torch.where(in_chunk, gathered, torch.zeros_like(gathered))
    return chunk_lse, target_contrib


def chunked_softcapped_log_probs(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    vocab_chunk_size: int = 256,
    logit_softcap: float = 30.0,
    ignore_index: int = -100,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """Chunked 262,144-vocab softcapped log-probability kernel.

    Never materializes the full (B, T, V) logit tensor, eliminating 16 GB OOMs
    on Gemma-4's 262,144-token vocabulary while matching exact fp32
    log_softmax(softcap * tanh(H @ W^T / softcap)) to < 1e-5.

    Args:
        hidden_states: (..., D) final hidden representations.
        lm_head_weight: (V, D) language-model head weight matrix.
        target_ids: (...) integer target token IDs (ignore_index masked to 0.0).
        vocab_chunk_size: Vocab rows processed per chunk (default 256).
        logit_softcap: Gemma-4 logit softcapping value (default 30.0).
        ignore_index: Padding label ID to mask out (default -100).
        use_checkpoint: Enable gradient checkpointing per vocab chunk for peak-VRAM savings.

    Returns:
        Tensor of shape (...) with exact log P(target_id | hidden_state) in fp32.
    """
    orig_shape = target_ids.shape
    d_model = hidden_states.shape[-1]
    hidden_flat = hidden_states.reshape(-1, d_model)
    target_flat = target_ids.reshape(-1)
    valid_mask = target_flat != ignore_index
    safe_targets = torch.where(valid_mask, target_flat, torch.zeros_like(target_flat))

    vocab_size = lm_head_weight.shape[0]
    n_tokens = hidden_flat.shape[0]
    device = hidden_flat.device

    running_lse: torch.Tensor | None = None
    target_logits = torch.zeros(n_tokens, device=device, dtype=torch.float32)

    for v_start in range(0, vocab_size, vocab_chunk_size):
        v_end = min(v_start + vocab_chunk_size, vocab_size)
        w_chunk = lm_head_weight[v_start:v_end]

        if use_checkpoint and torch.is_grad_enabled() and (
            hidden_flat.requires_grad or w_chunk.requires_grad
        ):
            chunk_lse, target_contrib = checkpoint(
                _chunk_lse_and_target,
                hidden_flat,
                w_chunk,
                safe_targets,
                v_start,
                logit_softcap,
                use_reentrant=False,
            )
        else:
            chunk_lse, target_contrib = _chunk_lse_and_target(
                hidden_flat, w_chunk, safe_targets, v_start, logit_softcap
            )

        if running_lse is None:
            running_lse = chunk_lse
        else:
            running_lse = torch.logaddexp(running_lse, chunk_lse)
        target_logits = target_logits + target_contrib

    assert running_lse is not None
    log_probs = target_logits - running_lse
    log_probs = torch.where(valid_mask, log_probs, torch.zeros_like(log_probs))
    return log_probs.view(orig_shape)


class PhysCostContextDrGRPO(nn.Module):
    """PhysCost-Context Dr.GRPO trainer module for Reactive World-State control.

    Implements:
      - Counterfactual Oracle Missed-Drift SLA Penalty (-0.65 on <noop> under drift)
      - Epistemic Info-Gain reward on <ground>
      - Prereq-gated <spawn> (+1.00 - 0.28 = +0.72 vs -0.63 blind fork-bomb)
      - <compact> CoT-eviction reward
      - Winsorized Dr.GRPO group advantages (strictly NO std division)
      - Chunked 262,144-vocab softcapped log-prob kernel (vocab_chunk_size=256, softcap=30.0)
    """

    def __init__(self, config: PhysCostRewardConfig | None = None) -> None:
        super().__init__()
        self.config = config or PhysCostRewardConfig()

    def compute_counterfactual_reward(
        self,
        action: str,
        *,
        world_drifted: bool = False,
        prereq_verified: bool = False,
        compact_ready: bool = False,
        info_gain: float = 0.0,
        cot_eviction_ratio: float = 0.0,
        reflex_required: bool = False,
    ) -> float:
        """Compute exact scalar physical-cost reward for a single rollout step."""
        cfg = self.config
        act = action.strip()

        if act == "<noop>":
            return cfg.noop_missed_drift_penalty if world_drifted else cfg.noop_clean_reward

        if act == "<ground>":
            if world_drifted:
                ig = max(0.0, min(1.0, float(info_gain)))
                return cfg.ground_info_gain_scale * ig - cfg.ground_phys_cost
            return cfg.ground_unnecessary_penalty

        if act == "<spawn>":
            if prereq_verified:
                return cfg.spawn_verified_reward - cfg.spawn_cow_phys_cost
            return cfg.spawn_blind_fork_bomb_penalty

        if act == "<compact>":
            if compact_ready:
                ratio = max(0.0, min(1.0, float(cot_eviction_ratio)))
                return (
                    cfg.compact_base_reward
                    + cfg.compact_cot_eviction_scale * ratio
                    - cfg.compact_phys_cost
                )
            return cfg.compact_premature_penalty

        if act.startswith("<act:") and act.endswith(">"):
            return (
                cfg.reflex_valid_reward
                if (world_drifted or reflex_required)
                else cfg.reflex_spurious_penalty
            )

        raise ValueError(f"Unsupported world-state control action: {action!r}")

    def compute_batch_rewards(
        self,
        records: Sequence[dict[str, Any]],
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Compute reward vector for a batch of rollout records."""
        rewards = [
            self.compute_counterfactual_reward(
                r["action"],
                world_drifted=bool(r.get("world_drifted", False)),
                prereq_verified=bool(r.get("prereq_verified", False)),
                compact_ready=bool(r.get("compact_ready", False)),
                info_gain=float(r.get("info_gain", 0.0)),
                cot_eviction_ratio=float(r.get("cot_eviction_ratio", 0.0)),
                reflex_required=bool(r.get("reflex_required", False)),
            )
            for r in records
        ]
        return torch.tensor(rewards, dtype=torch.float32, device=device)

    def compute_winsorized_dr_grpo_advantages(
        self,
        group_rewards: torch.Tensor,
        *,
        winsor_clip: float | None = None,
    ) -> torch.Tensor:
        """Compute Winsorized Dr.GRPO advantages WITHOUT std division.

        Args:
            group_rewards: Tensor of shape (B, G) where G is group rollout size.
            winsor_clip: Symmetric clamp bound (defaults to config.winsor_clip).

        Returns:
            Tensor of shape (B, G): clamp(R - mean(R, dim=-1), -clip, +clip).
        """
        clip = self.config.winsor_clip if winsor_clip is None else float(winsor_clip)
        if group_rewards.dim() == 1:
            centered = group_rewards - group_rewards.mean()
        else:
            centered = group_rewards - group_rewards.mean(dim=-1, keepdim=True)
        return torch.clamp(centered, min=-clip, max=clip)

    def compute_dr_grpo_loss(
        self,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        target_ids: torch.Tensor,
        advantages: torch.Tensor,
        *,
        old_log_probs: torch.Tensor | None = None,
        ref_log_probs: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        vocab_chunk_size: int | None = None,
        logit_softcap: float | None = None,
        use_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute clipped Dr.GRPO surrogate loss using the chunked 262K log-prob kernel."""
        cfg = self.config
        v_chunk = cfg.vocab_chunk_size if vocab_chunk_size is None else vocab_chunk_size
        softcap = cfg.logit_softcap if logit_softcap is None else logit_softcap

        log_probs = chunked_softcapped_log_probs(
            hidden_states,
            lm_head_weight,
            target_ids,
            vocab_chunk_size=v_chunk,
            logit_softcap=softcap,
            use_checkpoint=use_checkpoint,
        )

        if action_mask is None:
            mask = (target_ids != -100).float()
        else:
            mask = action_mask.float()

        denom = mask.sum().clamp_min(1.0)
        old_lp = log_probs.detach() if old_log_probs is None else old_log_probs.detach()

        # Broadcast sequence-level advantages (B,) -> (B, T) if needed
        adv = advantages.float()
        while adv.dim() < log_probs.dim():
            adv = adv.unsqueeze(-1)
        adv = adv.expand_as(log_probs)

        log_ratio = (log_probs - old_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
        pg_loss = -(torch.minimum(unclipped, clipped) * mask).sum() / denom

        kl_loss = torch.zeros((), device=log_probs.device, dtype=torch.float32)
        if ref_log_probs is not None and cfg.kl_beta > 0.0:
            # Non-negative Schulman KL estimator: exp(ref - pi) - (ref - pi) - 1
            diff = (ref_log_probs.detach() - log_probs).clamp(-20.0, 20.0)
            kl_per_tok = torch.exp(diff) - diff - 1.0
            kl_loss = (kl_per_tok * mask).sum() / denom

        total_loss = pg_loss + cfg.kl_beta * kl_loss
        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "pg_loss": float(pg_loss.detach().item()),
            "kl_loss": float(kl_loss.detach().item()),
            "mean_log_prob": float(((log_probs * mask).sum() / denom).detach().item()),
            "mean_advantage": float(((adv * mask).sum() / denom).detach().item()),
        }
        return total_loss, metrics

    def score_whisker_rollouts(
        self,
        rollouts: Sequence[dict[str, Any]],
        *,
        c_whisker: float | None = None,
        latency_saved_scale: float | None = None,
        max_active_whiskers: int | None = None,
        spam_penalty: float | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Score WhiskerPool speculative pre-loading rollouts via Hit * Latency_Saved - C_whisker."""
        cfg = self.config
        return score_whisker_rollouts(
            rollouts,
            c_whisker=cfg.whisker_phys_cost if c_whisker is None else c_whisker,
            latency_saved_scale=(
                cfg.whisker_latency_saved_scale
                if latency_saved_scale is None
                else latency_saved_scale
            ),
            max_active_whiskers=(
                cfg.whisker_max_active if max_active_whiskers is None else max_active_whiskers
            ),
            spam_penalty=cfg.whisker_spam_penalty if spam_penalty is None else spam_penalty,
            device=device,
        )


def score_whisker_rollouts(
    rollouts: Sequence[dict[str, Any]],
    *,
    c_whisker: float = 0.08,
    latency_saved_scale: float = 1.0,
    max_active_whiskers: int = 4,
    spam_penalty: float = -0.85,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Score WhiskerPool speculative rollouts: `Hit * Latency_Saved - C_whisker` with hard `K <= 4` cap.

    Each rollout dict may specify:
      - `hit` (bool): whether an armed whisker trigger fired and committed.
      - `latency_saved` (float): non-negative latency saved vs cold prefill+decode (e.g. normalized [0, 1] or ms-scaled).
      - `active_whiskers` (int): number of simultaneously armed whiskers `K` (default 1).
      - `c_whisker` (float, optional): per-whisker physical KV + pre-load cost override.

    Anti-spam dominance invariant:
      - Any rollout violating the hard cap `active_whiskers > max_active_whiskers` (default 4)
        receives `spam_penalty - per_whisker_cost * active_whiskers` (strictly negative and
        strictly dominated by any valid `K <= 4` policy, even if `hit=True`).
      - For `0 <= active_whiskers <= max_active_whiskers`:
        reward = `hit * latency_saved_scale * max(0.0, latency_saved) - per_whisker_cost * active_whiskers`.
    """
    hard_cap = min(int(max_active_whiskers), 4)
    scores: list[float] = []
    for r in rollouts:
        k = int(r.get("active_whiskers", 1))
        if k < 0:
            raise ValueError(f"active_whiskers must be non-negative, got {k}")
        cost_unit = float(r.get("c_whisker", c_whisker))
        if k > hard_cap:
            scores.append(float(spam_penalty) - cost_unit * float(k))
            continue
        if k == 0:
            scores.append(0.0)
            continue
        hit = 1.0 if bool(r.get("hit", False)) else 0.0
        lat_saved = max(0.0, float(r.get("latency_saved", 0.0)))
        reward = hit * float(latency_saved_scale) * lat_saved - cost_unit * float(k)
        scores.append(reward)
    return torch.tensor(scores, dtype=torch.float32, device=device)
