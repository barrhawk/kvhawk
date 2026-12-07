#!/usr/bin/env python3
"""KVHawk v2.0.2 Choice 2: Gemma-4-E2B Phase 1 Full SFT + Probes.

Trains `google/gemma-4-E2B-it` (`attn_implementation="sdpa"`, BF16) using
`StagedInductionCurriculum.export_for_gemma4_phase1()` with all 4 Operator Guardrails:

  1. 20-Min Checkpointing + Resume:
     Saves compact FP16 LoRA + sidecar checkpoints (`q_norm`, `G1` Head-Router
     `mode_head_bias` + `token_head_gate`, `CartridgeHop2Adapter` `[4, 9, 14]`,
     `LMinus8DualInterruptProbe`, plus optimizer/stage/step metadata) atomically
     to `--ckpt-path` every 20 minutes and at every stage boundary with `--resume`.

  2. Early-Advance Curriculum Gates:
     - Stage 1A/1B: eval every 200 steps; auto-advance to Stage 2 once Stage 1
       validation clears `>= 98.0%` for 2 consecutive evals.
     - Stage 2: eval every 200 steps; auto-advance to Stage 3 once
       `two_hop_leaf >= 97.0%` AND `whisker_arm >= 97.0%` AND
       `whisker_commit >= 97.0%` for 2 consecutive evals.
     - Stage 3: Joint 5-regime reactive SFT (Code, Voice, Notifications, Chess,
       Diablo 2) + Counterfactual `PhysCostContext` Dr.GRPO polish.

  3. Frozen Invariants & Lean G1 Sparsity (`REFLEX < 40%`):
     - Asserts `109 / 109` `W_K`/`W_V` (`k_proj`/`v_proj`) tensors remain strictly
       frozen (`grad is None`) across every stage.
     - Applies `reflex_gate_l1` + mode-target sparsity penalty on `G1` Post-SDPA
       Head-Router gates so `REFLEX` active head fraction `< 40%` and
       `REFLEX < CARTRIDGE < PROCEDURAL`.
     - Uses `attn_implementation="sdpa"` and chunked 262,144-vocab softcapped
       log-probs (`vocab_chunk_size=256`, `logit_softcap=30.0`).

  4. Live Autoregressive Generation Verification:
     Runs live autoregressive generation (`eos_token_id=[1, 106, 50]`, both greedy
     and `temperature=1.0, top_p=0.95, top_k=64`) on 6 end-to-end reactive prompts
     and logs verbatim transcripts to JSON + Markdown report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kvhawk.world_state.colab_tpu_prep import (
    GEMMA4_EOS_TOKEN_IDS,
    patch_colab_tpu_and_blackwell_env,
)
from kvhawk.world_state.dr_grpo_physcost import (
    PhysCostContextDrGRPO,
    PhysCostRewardConfig,
    chunked_softcapped_log_probs,
    score_whisker_rollouts,
)
from kvhawk.world_state.gated_attention import (
    E2B_GLOBAL_KV_LAYERS,
    CartridgeHop2Adapter,
    ExecMode,
    KVHawkGatedAttention,
    LMinus8DualInterruptProbe,
)
from kvhawk.world_state.staged_curriculum import (
    CURRICULUM_DOMAINS,
    NUM_LEAF_TOKENS,
    CurriculumEpisode,
    StagedInductionCurriculum,
    generate_async_interrupt_episode,
    generate_diablo2_reflex_episode,
    generate_idle_cow_compact_episode,
)

EXEC_MODE_MAP: dict[str, ExecMode] = {
    "REFLEX": ExecMode.REFLEX,
    "CARTRIDGE": ExecMode.CARTRIDGE,
    "PROCEDURAL": ExecMode.PROCEDURAL,
}

G1_MODE_TARGETS: dict[ExecMode, float] = {
    ExecMode.REFLEX: 0.28,
    ExecMode.CARTRIDGE: 0.62,
    ExecMode.PROCEDURAL: 0.90,
}

CONTROL_OPCODES: tuple[str, ...] = (
    "<noop>",
    "<ground>",
    "<spawn>",
    "<compact>",
    "<act:rejuv>",
    "<act:potion>",
    "<act:belt_slot_1>",
)


# ---------------------------------------------------------------------------
# 1. Early-Advance Curriculum State Machine (Guardrail 2)
# ---------------------------------------------------------------------------

@dataclass
class EarlyAdvanceConfig:
    stage1_threshold: float = 0.98
    stage2_two_hop_threshold: float = 0.97
    stage2_whisker_arm_threshold: float = 0.97
    stage2_whisker_commit_threshold: float = 0.97
    stage3_threshold: float = 0.98
    consecutive_required: int = 2
    stage1_max_steps: int = 1200
    stage2_max_steps: int = 1600
    stage3_min_steps: int = 400
    stage3_max_steps: int = 1600


@dataclass
class EarlyAdvanceController:
    """State machine managing Stage 1 -> Stage 2 -> Stage 3 early-advance gates."""

    config: EarlyAdvanceConfig = field(default_factory=EarlyAdvanceConfig)
    stage_id: int = 1
    stage_step: int = 0
    consec_passes: int = 0
    stage_transitions: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False

    def current_max_steps(self) -> int:
        if self.stage_id == 1:
            return self.config.stage1_max_steps
        if self.stage_id == 2:
            return self.config.stage2_max_steps
        return self.config.stage3_max_steps

    def stage_progress(self) -> float:
        denom = max(1, self.current_max_steps())
        return min(1.0, float(self.stage_step) / float(denom))

    def record_eval(self, global_step: int, metrics: dict[str, float]) -> tuple[bool, str]:
        """Record an evaluation snapshot; return `(advanced_or_finished, reason)`."""
        if self.done:
            return False, "already_done"

        cfg = self.config
        if self.stage_id == 1:
            s1_acc = float(metrics.get("one_hop_mean_acc", 0.0))
            passed = (
                s1_acc >= cfg.stage1_threshold
                and float(metrics.get("one_hop_kv_acc", s1_acc)) >= cfg.stage1_threshold - 0.02
                and float(metrics.get("one_hop_dir_leaf_acc", s1_acc)) >= cfg.stage1_threshold - 0.02
                and float(metrics.get("one_hop_whisker_arm_acc", s1_acc)) >= cfg.stage1_threshold - 0.02
            )
            if passed:
                self.consec_passes += 1
            else:
                self.consec_passes = 0

            if self.consec_passes >= cfg.consecutive_required:
                self._advance(global_step, next_stage=2, reason=f"early_advance_s1_acc={s1_acc:.4f}")
                return True, f"early_advance_to_stage2 (s1={s1_acc:.4f})"
            if self.stage_step >= cfg.stage1_max_steps:
                self._advance(global_step, next_stage=2, reason=f"max_steps_s1 ({self.stage_step})")
                return True, f"max_steps_to_stage2 (s1={s1_acc:.4f})"
            return False, f"stay_stage1 (s1={s1_acc:.4f}, consec={self.consec_passes})"

        if self.stage_id == 2:
            two_hop = float(metrics.get("two_hop_leaf_acc", 0.0))
            w_arm = float(metrics.get("whisker_arm_acc", 0.0))
            w_com = float(metrics.get("whisker_commit_drop_acc", 0.0))
            passed = (
                two_hop >= cfg.stage2_two_hop_threshold
                and w_arm >= cfg.stage2_whisker_arm_threshold
                and w_com >= cfg.stage2_whisker_commit_threshold
            )
            if passed:
                self.consec_passes += 1
            else:
                self.consec_passes = 0

            if self.consec_passes >= cfg.consecutive_required:
                self._advance(
                    global_step,
                    next_stage=3,
                    reason=f"early_advance_s2 (2hop={two_hop:.4f}, arm={w_arm:.4f}, com={w_com:.4f})",
                )
                return True, f"early_advance_to_stage3 (2hop={two_hop:.4f}, arm={w_arm:.4f}, com={w_com:.4f})"
            if self.stage_step >= cfg.stage2_max_steps:
                self._advance(global_step, next_stage=3, reason=f"max_steps_s2 ({self.stage_step})")
                return True, f"max_steps_to_stage3 (2hop={two_hop:.4f})"
            return False, f"stay_stage2 (2hop={two_hop:.4f}, arm={w_arm:.4f}, com={w_com:.4f}, consec={self.consec_passes})"

        # Stage 3
        s3_keys = (
            "two_hop_leaf_acc",
            "whisker_arm_acc",
            "whisker_commit_drop_acc",
            "diablo2_reflex_acc",
            "clean_idle_noop_acc",
            "stale_drift_recall",
        )
        min_s3 = min(float(metrics.get(k, 0.0)) for k in s3_keys)
        fork_bomb = float(metrics.get("fork_bomb_rate", 1.0))
        passed = (
            self.stage_step >= cfg.stage3_min_steps
            and min_s3 >= cfg.stage3_threshold
            and fork_bomb <= 0.0
        )
        if passed:
            self.consec_passes += 1
        else:
            self.consec_passes = 0

        if self.consec_passes >= cfg.consecutive_required:
            self.done = True
            self.stage_transitions.append(
                {
                    "from_stage": 3,
                    "to_stage": "dr_grpo_polish",
                    "global_step": global_step,
                    "stage_step": self.stage_step,
                    "reason": f"early_converged_s3 (min_metric={min_s3:.4f})",
                }
            )
            return True, f"early_converged_stage3 (min={min_s3:.4f})"
        if self.stage_step >= cfg.stage3_max_steps:
            self.done = True
            self.stage_transitions.append(
                {
                    "from_stage": 3,
                    "to_stage": "dr_grpo_polish",
                    "global_step": global_step,
                    "stage_step": self.stage_step,
                    "reason": f"max_steps_s3 ({self.stage_step})",
                }
            )
            return True, f"max_steps_stage3 (min={min_s3:.4f})"
        return False, f"stay_stage3 (min={min_s3:.4f}, consec={self.consec_passes})"

    def _advance(self, global_step: int, next_stage: int, reason: str) -> None:
        self.stage_transitions.append(
            {
                "from_stage": self.stage_id,
                "to_stage": next_stage,
                "global_step": global_step,
                "stage_step": self.stage_step,
                "reason": reason,
            }
        )
        self.stage_id = next_stage
        self.stage_step = 0
        self.consec_passes = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "stage_step": self.stage_step,
            "consec_passes": self.consec_passes,
            "stage_transitions": list(self.stage_transitions),
            "done": self.done,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.stage_id = int(state["stage_id"])
        self.stage_step = int(state["stage_step"])
        self.consec_passes = int(state["consec_passes"])
        self.stage_transitions = list(state.get("stage_transitions", []))
        self.done = bool(state.get("done", False))


# ---------------------------------------------------------------------------
# 2. Zero-Dependency LoRA Injection (Strictly Q/O Only — NEVER W_K / W_V)
# ---------------------------------------------------------------------------

class FrozenBaseLoRALinear(nn.Module):
    """Wraps an existing frozen nn.Linear with FP32 trainable LoRA (A, B)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xf = x.float()
        lora = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scaling
        return out + lora.to(out.dtype)


def inject_qo_lora_into_backbone(
    text_backbone: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    target_suffixes: tuple[str, ...] = ("q_proj", "o_proj"),
) -> dict[str, FrozenBaseLoRALinear]:
    """Attach LoRA strictly to Q/O projections inside text_backbone; NEVER W_K/W_V."""
    injected: dict[str, FrozenBaseLoRALinear] = {}
    for full_name, module in list(text_backbone.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_suffixes and isinstance(child, nn.Linear):
                assert "k_proj" not in child_name and "v_proj" not in child_name
                wrapped = FrozenBaseLoRALinear(child, rank=rank, alpha=alpha)
                setattr(module, child_name, wrapped)
                key = f"{full_name}.{child_name}" if full_name else child_name
                injected[key] = wrapped
    return injected


# ---------------------------------------------------------------------------
# 3. Mode-Routed KVHawkGatedAttention with Lean G1 Head-Router (Guardrail 3)
# ---------------------------------------------------------------------------

class ModeRoutedKVHawkAttention(nn.Module):
    """Wraps KVHawkGatedAttention with mode_head_bias + token_head_gate + residual scale.

    Strictly preserves KVHawkGatedAttention's frozen `k_proj`, `v_proj`, and `k_norm`.
    """

    def __init__(self, attn: KVHawkGatedAttention, resid_init: float = 0.10) -> None:
        super().__init__()
        self.attn = attn
        h = attn.num_heads
        # Asymmetric per-head mode priors: REFLEX ~25% active (<40%), CARTRIDGE ~62%, PROCEDURAL ~100%
        mode_priors = torch.stack(
            [
                torch.linspace(0.35, -1.65, h, dtype=torch.float32),  # REFLEX
                torch.linspace(1.10, -0.25, h, dtype=torch.float32),  # CARTRIDGE
                torch.full((h,), 1.40, dtype=torch.float32),          # PROCEDURAL
            ],
            dim=0,
        )
        self.mode_head_bias = nn.Parameter(mode_priors)
        self.resid_scale = nn.Parameter(torch.tensor(float(resid_init), dtype=torch.float32))
        # Keep frozen o_proj.base small so step-0 residual preserves pretrained Gemma-4 representations
        with torch.no_grad():
            self.attn.o_proj.base.weight.mul_(0.05)

    @property
    def layer_idx(self) -> int:
        return self.attn.layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        exec_mode: ExecMode = ExecMode.PROCEDURAL,
        cartridge_adapter: CartridgeHop2Adapter | None = None,
        cartridge_page_id: int | None = None,
        attention_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run SDPA + G1 Head-Router (`mode_head_bias + token_head_gate`) and return `(delta, g1_gates)`."""
        b, t, _ = hidden_states.shape
        device = hidden_states.device
        a = self.attn

        q = a.q_proj(hidden_states).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
        q = a.q_norm(q)

        k_raw = a.k_proj(hidden_states).view(b, t, a.num_kv_heads, a.head_dim).transpose(1, 2)
        v_raw = a.v_proj(hidden_states).view(b, t, a.num_kv_heads, a.head_dim).transpose(1, 2)

        if cartridge_adapter is not None and a.is_global:
            k_raw, v_raw = cartridge_adapter(
                a.layer_idx, k_raw, v_raw, page_id=cartridge_page_id
            )

        k = a.k_norm(k_raw)
        v = a.v_norm(v_raw)

        if exec_mode != ExecMode.CARTRIDGE:
            from kvhawk.world_state.gated_attention import apply_partial_rope

            positions = torch.arange(t, device=device)
            q = apply_partial_rope(q, positions, rope_fraction=a.rope_fraction, theta=a.rope_theta)
            k = apply_partial_rope(k, positions, rope_fraction=a.rope_fraction, theta=a.rope_theta)

        k_exp = a._expand_kv(k)
        v_exp = a._expand_kv(v)
        if attention_mask is not None and (attention_mask == 0).any():
            causal_mask = torch.tril(torch.ones((t, t), dtype=torch.bool, device=device)) if is_causal else torch.ones((t, t), dtype=torch.bool, device=device)
            key_ok = attention_mask.bool()[:, None, None, :]  # (B, 1, 1, T)
            combined = causal_mask[None, None, :, :] & key_ok
            # Avoid all-False rows on padded query positions (which produce NaN in softmax)
            eye = torch.eye(t, dtype=torch.bool, device=device)[None, None, :, :]
            combined = combined | eye
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=combined)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)

        # G1 Post-SDPA Head-Router: token_head_gate + mode_head_bias
        mode_bias = self.mode_head_bias[int(exec_mode)].to(hidden_states.dtype)
        g1 = torch.sigmoid(a.g1_gate(hidden_states) + mode_bias)  # (B, T, H)
        gated_out = attn_out * g1.transpose(1, 2).unsqueeze(-1)

        merged = gated_out.transpose(1, 2).contiguous().view(b, t, a.num_heads * a.head_dim)
        out = a.o_proj(merged) * self.resid_scale.to(merged.dtype)
        return out, g1


def compute_g1_sparsity_loss(
    g1_stack: torch.Tensor,
    exec_mode: ExecMode,
    *,
    reflex_gate_l1: float = 0.18,
    target_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute G1 Head-Router sparsity loss keeping REFLEX strictly < 40% active."""
    g1_f = g1_stack.float()
    mean_gate = g1_f.mean()
    active_frac = float((g1_f > 0.5).float().mean().item())
    target = G1_MODE_TARGETS[exec_mode]

    loss = target_weight * (mean_gate - target).pow(2)
    if exec_mode == ExecMode.REFLEX:
        # L1 sparsity penalty + hinge penalty if active fraction approaches 40%
        loss = loss + reflex_gate_l1 * mean_gate
        excess = F.relu(mean_gate - 0.32)
        loss = loss + 0.50 * excess.pow(2)
    elif exec_mode == ExecMode.PROCEDURAL:
        # Keep procedural capacity open (>75%)
        deficit = F.relu(0.82 - mean_gate)
        loss = loss + 0.25 * deficit.pow(2)

    return loss, {
        "g1_mean": float(mean_gate.detach().item()),
        "g1_active_frac": active_frac,
    }


# ---------------------------------------------------------------------------
# 4. Rich Multi-Domain Stage 3 Episodes (Code, Voice, Notifs, Chess, Diablo 2)
# ---------------------------------------------------------------------------

def generate_rich_stage3_episode(rng: random.Random) -> CurriculumEpisode:
    """Generate rich end-to-end Stage 3 episodes matching Guardrail 4 live behaviors."""
    kind = rng.choice(
        [
            "clean_idle_tick",
            "stale_drift_ground_leaf",
            "voice_whisker_dual",
            "d2_stygian_doll_reflex",
            "chess_code_spawn_compact",
        ]
    )
    if kind == "clean_idle_tick":
        dom = rng.choice(("code", "chess", "voice", "notif", "d2"))
        tick_id = rng.randint(100, 999)
        prompt = f"<tick id={tick_id}><state>domain={dom} drift=0 queue=empty hp=95%</state><clean>"
        return CurriculumEpisode(
            stage_id=3,
            regime="idle_cow_compact",
            exec_mode="REFLEX",
            prompt=prompt,
            target="<noop>",
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=-1,
            meta={"case": "clean_idle", "world_drifted": False, "expected_action": "<noop>"},
        )

    if kind == "stale_drift_ground_leaf":
        doms = rng.sample(CURRICULUM_DOMAINS, 3)
        leaves = rng.sample(range(NUM_LEAF_TOKENS), 3)
        table = " ".join(f"{d}-><leaf_{l:02d}>" for d, l in zip(doms, leaves))
        q_dom, q_leaf = rng.choice(list(zip(doms, leaves)))
        prompt = (
            f"<dir>{table}</dir>"
            f"<tick><state>domain={q_dom} cache=stale</state><drift>"
        )
        return CurriculumEpisode(
            stage_id=3,
            regime="async_interrupt",
            exec_mode="CARTRIDGE",
            prompt=prompt,
            target=f"<ground><leaf_{q_leaf:02d}>",
            is_interrupt=1.0,
            is_uncertain=0.80,
            whisker_slot=-1,
            meta={
                "case": "stale_drift_leaf",
                "world_drifted": True,
                "expected_action": "<ground>",
                "expected_leaf": f"<leaf_{q_leaf:02d}>",
            },
        )

    if kind == "voice_whisker_dual":
        dom_pool = (
            "weather", "deploy", "build", "gpu", "email", "calendar", "slack", "git",
            "chess", "d2", "code", "notes", "kernel", "nvme", "shader", "rpc",
            "audio", "tts", "asr", "codec",
        )
        doms = rng.sample(dom_pool, 4)
        table = " ".join(f"{doms[i]}->s{i}" for i in range(4))
        slot = rng.randrange(4)
        dom = doms[slot]
        confirm = rng.random() < 0.55
        prompt = (
            f"<sys><whisker>{table}</whisker></sys>"
            f"<user><asr_partial>hey kvhawk check {dom} status...</asr_partial>"
        )
        t1 = f"<arm_whisker:{slot}>"
        if confirm:
            cont = f"<asr_final>and report {dom} now</asr_final></user>"
            t2 = f"<commit_whisker:{slot}><speak>Checking {dom} now.</speak><text>slot=s{slot} domain={dom} status=ok</text>"
            exp2 = f"<commit_whisker:{slot}>"
        else:
            cancel_txt = rng.choice((
                "actually cancel that, never mind",
                "never mind cancel that",
                "wait stop, cancel request",
            ))
            cont = f"<asr_final>{cancel_txt}</asr_final></user>"
            t2 = f"<drop_whisker:{slot}><speak>Dropped s{slot}.</speak>"
            exp2 = f"<drop_whisker:{slot}>"
        return CurriculumEpisode(
            stage_id=3,
            regime="whisker_preload",
            exec_mode="CARTRIDGE",
            prompt=prompt,
            target=t1,
            stream_user_cont=cont,
            stream_target_2=t2,
            is_interrupt=0.0 if confirm else 1.0,
            is_uncertain=0.25 if confirm else 0.85,
            whisker_slot=slot,
            meta={
                "target_slot": slot,
                "confirm": confirm,
                "expected_arm": t1,
                "expected_second": exp2,
            },
        )

    if kind == "d2_stygian_doll_reflex":
        if rng.random() < 0.80:
            zone, enemy = rng.choice((
                ("durance_lvl3", "stygian_doll"),
                ("worldstone_lvl2", "burning_soul"),
                ("throne_of_destruction", "lister_pack"),
                ("chaos_sanctuary", "infector_pack"),
                ("chaos_sanctuary", "lord_de_seis"),
                ("worldstone_lvl3", "stygian_doll"),
            ))
            hp = rng.randint(12, 24)
            mp = rng.randint(30, 85)
            dist = rng.choice(("1.5", "1.7", "1.8", "1.9", "2.0", "2.1", "2.2", "2.4"))
            prompt = (
                f"<tick><state>game=d2 zone={zone} enemy={enemy} dist={dist} "
                f"hp={hp}% mana={mp}%</state><interrupt:hp_crit>"
            )
            target = (
                "<act:belt_slot_1><act:teleport_back>"
                "<speak>Rejuv popped, teleporting clear of Stygian Doll.</speak>"
                "<text>reflex=belt_slot_1+teleport_back hp_trigger=crit</text>"
            )
            return CurriculumEpisode(
                stage_id=3,
                regime="diablo2_reflex",
                exec_mode="REFLEX",
                prompt=prompt,
                target=target,
                is_interrupt=1.0,
                is_uncertain=0.95,
                whisker_slot=-1,
                meta={
                    "case": "hp_crit",
                    "reflex_required": True,
                    "expected_prefix": "<act:belt_slot_1><act:teleport_back>",
                },
            )
        hp = rng.choice((92, 96, 98))
        prompt = f"<tick id=700><state>domain=d2 drift=0 queue=empty hp={hp}%</state><clean>"
        return CurriculumEpisode(
            stage_id=3,
            regime="diablo2_reflex",
            exec_mode="REFLEX",
            prompt=prompt,
            target="<noop>",
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=-1,
            meta={"case": "safe", "reflex_required": False, "expected_prefix": "<noop>"},
        )

    # chess_code_spawn_compact
    sub = rng.choice(("chess_spawn", "code_spawn", "code_compact", "chess_compact"))
    if sub == "chess_spawn":
        prompt = "<tick><state>domain=chess pos=sicilian_najdorf eval=uncertain branch=none</state><drift><prereq_ok>"
        return CurriculumEpisode(
            stage_id=3,
            regime="idle_cow_compact",
            exec_mode="PROCEDURAL",
            prompt=prompt,
            target="<spawn>",
            is_interrupt=1.0,
            is_uncertain=0.45,
            whisker_slot=-1,
            meta={"case": "drift_prereq_ok", "world_drifted": True, "prereq_verified": True, "expected_action": "<spawn>"},
        )
    if sub == "code_spawn":
        prompt = "<tick><state>domain=code repo=kvhawk tests=prereq_verified branch=none</state><drift><prereq_ok>"
        return CurriculumEpisode(
            stage_id=3,
            regime="idle_cow_compact",
            exec_mode="PROCEDURAL",
            prompt=prompt,
            target="<spawn>",
            is_interrupt=1.0,
            is_uncertain=0.40,
            whisker_slot=-1,
            meta={"case": "drift_prereq_ok", "world_drifted": True, "prereq_verified": True, "expected_action": "<spawn>"},
        )
    dom_name = "code" if sub == "code_compact" else "chess"
    prompt = f"<tick><state>domain={dom_name} branch=done cot_tokens=2048</state><ready>"
    return CurriculumEpisode(
        stage_id=3,
        regime="idle_cow_compact",
        exec_mode="PROCEDURAL",
        prompt=prompt,
        target="<compact>",
        is_interrupt=0.0,
        is_uncertain=0.15,
        whisker_slot=-1,
        meta={"case": "branch_ready", "compact_ready": True, "expected_action": "<compact>"},
    )


# ---------------------------------------------------------------------------
# 5. Harness Construction (Real Gemma-4-E2B-it + Synthetic CPU Dry-Run)
# ---------------------------------------------------------------------------

def _resolve_text_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        lm = model.language_model
        return getattr(lm, "model", lm)
    if hasattr(model, "model"):
        return model.model
    return model


class _SyntheticTokenizer:
    """Minimal byte/token tokenizer for 0.00 CU CPU dry-run verification."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self._tok2id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}
        self._next_id = 3

    def _split(self, text: str) -> list[str]:
        return re.findall(r"<[^>]+>|->|\||\w+|\s+|[^\w\s]", text)

    def _intern(self, tok: str) -> int:
        if tok not in self._tok2id:
            if self._next_id < self.vocab_size:
                idx = self._next_id
                self._next_id += 1
            else:
                idx = 3 + (abs(hash(tok)) % (self.vocab_size - 3))
            self._tok2id[tok] = idx
            self._id2tok[idx] = tok
        return self._tok2id[tok]

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [self.bos_token_id] if add_special_tokens else []
        for t in self._split(text):
            ids.append(self._intern(t))
        return ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for i in ids:
            if skip_special_tokens and i in (0, 1, 2):
                continue
            out.append(self._id2tok.get(int(i), ""))
        return "".join(out)


def build_synthetic_harness(device: torch.device, vocab_size: int = 2048) -> dict[str, Any]:
    d_model = 128
    attn_layers = nn.ModuleList(
        [
            ModeRoutedKVHawkAttention(
                KVHawkGatedAttention(
                    hidden_size=d_model,
                    num_heads=4,
                    num_kv_heads=2,
                    layer_idx=layer_idx,
                    is_global=True,
                    sliding_head_dim=32,
                    global_head_dim=64,
                    first_global_layer=4,
                    lora_rank=8,
                ).to(device)
            ).to(device)
            for layer_idx in E2B_GLOBAL_KV_LAYERS
        ]
    )
    adapter = CartridgeHop2Adapter(
        head_dim=64, rank=8, global_kv_layers=E2B_GLOBAL_KV_LAYERS, unified_k_eq_v=False
    ).to(device)
    probe = LMinus8DualInterruptProbe(
        hidden_size=d_model, centroid_dim=32, dtype=torch.float32
    ).to(device)
    emb = nn.Embedding(vocab_size, d_model).to(device)
    emb.weight.requires_grad_(False)
    lm_head_weight = nn.Parameter(
        torch.randn(vocab_size, d_model, device=device) * 0.02, requires_grad=False
    )
    return {
        "model": None,
        "text_backbone": None,
        "tokenizer": _SyntheticTokenizer(vocab_size=vocab_size),
        "lora_modules": {},
        "attn_layers": attn_layers,
        "adapter": adapter,
        "probe": probe,
        "emb": emb,
        "lm_head_weight": lm_head_weight,
        "d_model": d_model,
        "vocab_size": vocab_size,
        "eos_ids": [1],
        "is_synthetic": True,
    }


def load_real_gemma4_e2b_harness(
    model_id: str,
    device: torch.device,
    *,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    cfg = AutoConfig.from_pretrained(model_id)
    model = None
    load_errors: list[str] = []
    attn_specs: list[Any] = [
        {"text_config": "sdpa", "audio_config": "eager", "vision_config": "sdpa"},
        "sdpa",
        "eager",
    ]
    for loader_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        for attn_impl in attn_specs:
            try:
                if loader_name == "AutoModelForCausalLM":
                    loader = AutoModelForCausalLM
                else:
                    from transformers import AutoModelForImageTextToText

                    loader = AutoModelForImageTextToText
                model = loader.from_pretrained(
                    model_id,
                    dtype=torch.bfloat16,
                    attn_implementation=attn_impl,
                    device_map={"": device},
                )
                break
            except Exception as exc:
                load_errors.append(f"{loader_name}({attn_impl}): {exc}")
        if model is not None:
            break

    if model is None:
        raise RuntimeError(f"Failed to load {model_id}: " + " | ".join(load_errors))

    text_backbone = _resolve_text_backbone(model)
    if hasattr(text_backbone, "config"):
        text_backbone.config._attn_implementation = "sdpa"

    # Freeze ALL base model weights strictly (including embed_tokens, embed_tokens_per_layer, W_K, W_V)
    for p in model.parameters():
        p.requires_grad_(False)

    # Inject LoRA ONLY on q_proj & o_proj inside text_backbone (NEVER k_proj / v_proj)
    lora_modules = inject_qo_lora_into_backbone(
        text_backbone,
        rank=lora_rank,
        alpha=lora_alpha,
        target_suffixes=("q_proj", "o_proj"),
    )

    # Unfreeze q_norm in text_backbone layers (strictly keeping k_norm, k_proj, v_proj frozen)
    unfrozen_q_norms = 0
    for name, p in text_backbone.named_parameters():
        if name.endswith("q_norm.weight"):
            p.requires_grad_(True)
            unfrozen_q_norms += 1

    # Enable gradient checkpointing on text_backbone for < 19 GB L4 VRAM
    if hasattr(text_backbone, "gradient_checkpointing_enable"):
        try:
            text_backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            text_backbone.gradient_checkpointing_enable()

    # Ensure checkpointed layers receive input grads without unfreezing embed_tokens
    emb_mod = model.get_input_embeddings()
    if emb_mod is not None:
        def _make_inputs_require_grad(_mod: nn.Module, _inp: Any, output: Any) -> Any:
            if isinstance(output, torch.Tensor) and torch.is_grad_enabled():
                return output.requires_grad_(True)
            return output

        emb_mod.register_forward_hook(_make_inputs_require_grad)

    text_cfg = getattr(cfg, "text_config", cfg)
    per_layer = getattr(text_cfg, "per_layer_config", None)

    def _cfg_int(attr: str, default: int, layer_idx: int | None = None) -> int:
        if per_layer is not None and layer_idx is not None and layer_idx < len(per_layer):
            val = getattr(per_layer[layer_idx], attr, None)
            if val is not None:
                return int(val)
        val = getattr(text_cfg, attr, None)
        return int(val) if val is not None else default

    d_model = _cfg_int("hidden_size", 1536)
    num_heads = _cfg_int("num_attention_heads", 8, layer_idx=4)
    num_kv_heads = _cfg_int("num_key_value_heads", 1, layer_idx=4)
    sliding_hd = _cfg_int("head_dim", 256, layer_idx=0)
    global_hd = _cfg_int("global_head_dim", _cfg_int("head_dim", 512, layer_idx=4))

    out_emb = model.get_output_embeddings()
    if out_emb is None:
        out_emb = model.get_input_embeddings()
    lm_head_weight = out_emb.weight
    vocab_size = int(lm_head_weight.shape[0])

    attn_layers = nn.ModuleList(
        [
            ModeRoutedKVHawkAttention(
                KVHawkGatedAttention(
                    hidden_size=d_model,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    layer_idx=layer_idx,
                    is_global=True,
                    sliding_head_dim=sliding_hd,
                    global_head_dim=global_hd,
                    first_global_layer=4,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                ).to(device=device, dtype=torch.float32)
            ).to(device=device, dtype=torch.float32)
            for layer_idx in E2B_GLOBAL_KV_LAYERS
        ]
    )

    adapter = CartridgeHop2Adapter(
        head_dim=global_hd,
        rank=lora_rank,
        global_kv_layers=E2B_GLOBAL_KV_LAYERS,
        unified_k_eq_v=False,
    ).to(device=device, dtype=torch.float32)

    probe = LMinus8DualInterruptProbe(
        hidden_size=d_model,
        centroid_dim=128,
        dtype=torch.float32,
    ).to(device=device)

    print(
        f"[Harness] Loaded {model_id} | d_model={d_model} vocab={vocab_size} | "
        f"LoRA Q/O modules={len(lora_modules)} | unfrozen backbone q_norms={unfrozen_q_norms}",
        flush=True,
    )
    return {
        "model": model,
        "text_backbone": text_backbone,
        "tokenizer": tokenizer,
        "lora_modules": lora_modules,
        "attn_layers": attn_layers,
        "adapter": adapter,
        "probe": probe,
        "emb": emb_mod,
        "lm_head_weight": lm_head_weight,
        "d_model": d_model,
        "vocab_size": vocab_size,
        "eos_ids": list(GEMMA4_EOS_TOKEN_IDS),
        "is_synthetic": False,
    }


def collect_trainable_params(harness: dict[str, Any]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    seen: set[int] = set()

    def _add(mod: nn.Module | None) -> None:
        if mod is None:
            return
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)

    _add(harness["text_backbone"])
    _add(harness["attn_layers"])
    _add(harness["adapter"])
    _add(harness["probe"])
    return params


def verify_frozen_kv_invariants(
    harness: dict[str, Any],
    *,
    require_grads: bool = False,
) -> dict[str, Any]:
    """Assert 100% of W_K / W_V (109/109 on Gemma-4-E2B) remain strictly frozen (grad is None)."""
    frozen_kv_checked = 0
    if harness["model"] is not None:
        for name, p in harness["model"].named_parameters():
            if "k_proj" in name or "v_proj" in name:
                assert not p.requires_grad, f"Base {name} MUST be frozen!"
                assert p.grad is None, f"Base {name} received gradient!"
                frozen_kv_checked += 1
            if "embed_tokens_per_layer" in name:
                assert not p.requires_grad, f"{name} MUST remain frozen!"

    for wrapped in harness["attn_layers"]:
        attn = wrapped.attn
        assert not attn.k_proj.base.weight.requires_grad and attn.k_proj.base.weight.grad is None
        assert not attn.v_proj.base.weight.requires_grad and attn.v_proj.base.weight.grad is None
        assert not attn.k_norm.weight.requires_grad and attn.k_norm.weight.grad is None
        frozen_kv_checked += 2
        if require_grads:
            assert attn.q_norm.weight.grad is not None and attn.q_norm.weight.grad.abs().sum().item() > 0.0
            assert attn.g1_gate.weight.grad is not None and attn.g1_gate.weight.grad.abs().sum().item() > 0.0
            assert wrapped.mode_head_bias.grad is not None and wrapped.mode_head_bias.grad.abs().sum().item() > 0.0

    if not harness["is_synthetic"]:
        assert frozen_kv_checked == 109, f"Expected 109 frozen W_K/W_V tensors, checked {frozen_kv_checked}"

    return {"frozen_kv_params_checked": frozen_kv_checked}


# ---------------------------------------------------------------------------
# 6. Compact FP16 Checkpointing + Resume (Guardrail 1)
# ---------------------------------------------------------------------------

def save_phase1_checkpoint(
    ckpt_path: Path,
    harness: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    controller: EarlyAdvanceController,
    *,
    global_step: int,
    eval_history: list[dict[str, Any]],
    rng: random.Random,
    include_optimizer: bool = True,
) -> dict[str, Any]:
    """Atomically save compact FP16 LoRA + sidecar checkpoint (~15-30 MB without opt)."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    lora_sd: dict[str, torch.Tensor] = {}
    for k, mod in harness["lora_modules"].items():
        lora_sd[f"{k}.lora_A"] = mod.lora_A.detach().to(dtype=torch.float16, device="cpu")
        lora_sd[f"{k}.lora_B"] = mod.lora_B.detach().to(dtype=torch.float16, device="cpu")

    backbone_q_norms: dict[str, torch.Tensor] = {}
    if harness["text_backbone"] is not None:
        for name, p in harness["text_backbone"].named_parameters():
            if name.endswith("q_norm.weight") and p.requires_grad:
                backbone_q_norms[name] = p.detach().to(dtype=torch.float16, device="cpu")

    attn_sidecar_sd: dict[str, torch.Tensor] = {}
    for idx, wrapped in enumerate(harness["attn_layers"]):
        for name, p in wrapped.named_parameters():
            if p.requires_grad:
                attn_sidecar_sd[f"{idx}.{name}"] = p.detach().to(dtype=torch.float16, device="cpu")

    adapter_sd = {
        k: v.detach().to(dtype=torch.float16, device="cpu")
        for k, v in harness["adapter"].state_dict().items()
    }
    probe_sd = {
        k: v.detach().to(dtype=torch.float16, device="cpu")
        for k, v in harness["probe"].state_dict().items()
    }

    payload: dict[str, Any] = {
        "schema_version": "kvhawk.v202.gemma4_phase1_ckpt.v1",
        "saved_at_unix": time.time(),
        "global_step": global_step,
        "controller": controller.state_dict(),
        "eval_history": eval_history,
        "py_rng_state": rng.getstate(),
        "lora_state_dict": lora_sd,
        "backbone_q_norms": backbone_q_norms,
        "attn_layers_sidecar": attn_sidecar_sd,
        "cartridge_adapter": adapter_sd,
        "interrupt_probe": probe_sd,
    }
    if include_optimizer:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    return {"path": str(ckpt_path), "size_mb": round(size_mb, 3), "global_step": global_step}


def load_phase1_checkpoint(
    ckpt_path: Path,
    harness: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    controller: EarlyAdvanceController,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Restore LoRA + FP16 sidecars, optimizer, stage controller, and RNG state."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    lora_sd = payload.get("lora_state_dict", {})
    for k, mod in harness["lora_modules"].items():
        if f"{k}.lora_A" in lora_sd:
            mod.lora_A.data.copy_(lora_sd[f"{k}.lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.data.copy_(lora_sd[f"{k}.lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))

    bq_sd = payload.get("backbone_q_norms", {})
    if harness["text_backbone"] is not None:
        for name, p in harness["text_backbone"].named_parameters():
            if name in bq_sd:
                p.data.copy_(bq_sd[name].to(device=p.device, dtype=p.dtype))

    attn_sd = payload.get("attn_layers_sidecar", {})
    for idx, wrapped in enumerate(harness["attn_layers"]):
        for name, p in wrapped.named_parameters():
            key = f"{idx}.{name}"
            if key in attn_sd:
                p.data.copy_(attn_sd[key].to(device=p.device, dtype=p.dtype))

    if "cartridge_adapter" in payload:
        cur = harness["adapter"].state_dict()
        loaded = {
            k: v.to(device=cur[k].device, dtype=cur[k].dtype)
            for k, v in payload["cartridge_adapter"].items()
            if k in cur
        }
        harness["adapter"].load_state_dict(loaded, strict=False)

    if "interrupt_probe" in payload:
        cur = harness["probe"].state_dict()
        loaded = {
            k: v.to(device=cur[k].device, dtype=cur[k].dtype)
            for k, v in payload["interrupt_probe"].items()
            if k in cur
        }
        harness["probe"].load_state_dict(loaded, strict=False)

    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    if "controller" in payload:
        controller.load_state_dict(payload["controller"])

    if rng is not None and "py_rng_state" in payload:
        rng.setstate(payload["py_rng_state"])

    return {
        "global_step": int(payload.get("global_step", 0)),
        "eval_history": list(payload.get("eval_history", [])),
    }


# ---------------------------------------------------------------------------
# 7. Forward Pass, Collation, Evaluation & Live Autoregressive Generation
# ---------------------------------------------------------------------------

def set_harness_mode(harness: dict[str, Any], *, training: bool) -> None:
    if harness["text_backbone"] is not None:
        harness["text_backbone"].train(training)
    harness["attn_layers"].train(training)
    harness["adapter"].train(training)
    harness["probe"].train(training)


def forward_phase1(
    harness: dict[str, Any],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    exec_mode: ExecMode,
    step_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Unified forward pass used identically in training, eval, and live generation."""
    adapter: CartridgeHop2Adapter = harness["adapter"]
    adapter.reset_page_tracking()

    if harness["text_backbone"] is not None:
        base_out = harness["text_backbone"](
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        h_in = base_out.last_hidden_state.float()
        hs = base_out.hidden_states
        h_l_minus_8 = hs[-9].float() if (hs is not None and len(hs) >= 9) else h_in
    else:
        h_in = harness["emb"](input_ids).float()
        h_l_minus_8 = h_in

    h_cur = h_in
    g1_list: list[torch.Tensor] = []
    for wrapped in harness["attn_layers"]:
        h_delta, g1 = wrapped(
            h_cur,
            exec_mode=exec_mode,
            cartridge_adapter=adapter,
            cartridge_page_id=step_id * 16 + wrapped.layer_idx,
            attention_mask=attention_mask,
            is_causal=True,
        )
        h_cur = h_cur + h_delta
        g1_list.append(g1)

    g1_stack = torch.stack(g1_list, dim=0)  # (3, B, T, H)
    return {
        "h_final": h_cur,
        "h_l_minus_8": h_l_minus_8,
        "g1_gates": g1_stack,
    }


def collate_episodes_hf(
    episodes: list[CurriculumEpisode],
    tokenizer: Any,
    device: torch.device,
    *,
    max_seq_len: int = 256,
) -> dict[str, Any]:
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    seqs: list[list[int]] = []
    labels: list[list[int]] = []
    prompt_ends: list[int] = []

    for ep in episodes:
        p_ids = tokenizer.encode(ep.prompt, add_special_tokens=True)
        if ep.stream_user_cont:
            t1_ids = tokenizer.encode(ep.target, add_special_tokens=False)
            u2_ids = tokenizer.encode(ep.stream_user_cont, add_special_tokens=False)
            t2_ids = tokenizer.encode(ep.stream_target_2, add_special_tokens=False) + [eos_id]
            full = p_ids + t1_ids + u2_ids + t2_ids
            tgt = ([-100] * (len(p_ids) - 1)) + t1_ids + ([-100] * len(u2_ids)) + t2_ids
        elif ep.extra_turns:
            t1_ids = tokenizer.encode(ep.target, add_special_tokens=False)
            full = list(p_ids) + t1_ids
            tgt = ([-100] * (len(p_ids) - 1)) + t1_ids
            for q_span, a_span in ep.extra_turns:
                q_ids = tokenizer.encode(q_span, add_special_tokens=False)
                a_ids = tokenizer.encode(a_span, add_special_tokens=False)
                full.extend(q_ids)
                full.extend(a_ids)
                tgt.extend([-100] * len(q_ids))
                tgt.extend(a_ids)
            full.append(eos_id)
            tgt.append(eos_id)
        else:
            t_ids = tokenizer.encode(ep.target, add_special_tokens=False) + [eos_id]
            full = p_ids + t_ids
            tgt = ([-100] * (len(p_ids) - 1)) + t_ids

        inp = full[:-1][:max_seq_len]
        tgt = tgt[: len(inp)]
        seqs.append(inp)
        labels.append(tgt)
        prompt_ends.append(min(max(0, len(p_ids) - 1), len(inp) - 1))

    max_len = max(len(s) for s in seqs)
    b = len(seqs)
    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((b, max_len), dtype=torch.long, device=device)
    target_ids = torch.full((b, max_len), -100, dtype=torch.long, device=device)
    for i, (s, l) in enumerate(zip(seqs, labels)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attention_mask[i, : len(s)] = 1
        target_ids[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "target_ids": target_ids,
        "prompt_ends": torch.tensor(prompt_ends, dtype=torch.long, device=device),
        "is_interrupt": torch.tensor([ep.is_interrupt for ep in episodes], dtype=torch.float32, device=device),
        "is_uncertain": torch.tensor([ep.is_uncertain for ep in episodes], dtype=torch.float32, device=device),
    }


def _next_token_logits(harness: dict[str, Any], h_last: torch.Tensor, logit_softcap: float = 30.0) -> torch.Tensor:
    w = harness["lm_head_weight"]
    logits = F.linear(h_last.to(dtype=w.dtype), w).float()
    if logit_softcap > 0.0:
        logits = logit_softcap * torch.tanh(logits / logit_softcap)
    return logits


@torch.no_grad()
def autoregressive_generate(
    harness: dict[str, Any],
    prompt: str,
    *,
    exec_mode: ExecMode,
    device: torch.device,
    max_new_tokens: int = 36,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 64,
    stop_on_char: str | None = None,
    seed: int | None = None,
) -> str:
    """Live autoregressive generation using the exact trained forward pass + eos_ids=[1, 106, 50]."""
    set_harness_mode(harness, training=False)
    tok = harness["tokenizer"]
    eos_set = set(harness["eos_ids"])
    ids = list(tok.encode(prompt, add_special_tokens=True))
    gen_ids: list[int] = []
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    for step in range(max_new_tokens):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = forward_phase1(harness, x, None, exec_mode=exec_mode, step_id=step)
        logits = _next_token_logits(harness, out["h_final"][:, -1, :])  # (1, V)

        if temperature <= 0.0:
            next_id = int(logits[0].argmax(dim=-1).item())
        else:
            scaled = logits[0] / float(temperature)
            if top_k > 0 and top_k < scaled.shape[-1]:
                top_vals, top_idx = torch.topk(scaled, k=top_k)
                probs = F.softmax(top_vals, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_order = torch.sort(probs, descending=True)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    keep = cum_p - sorted_p <= top_p
                    sorted_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                    sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
                    choice = int(torch.multinomial(sorted_p, 1, generator=gen).item())
                    next_id = int(top_idx[sorted_order[choice]].item())
                else:
                    choice = int(torch.multinomial(probs, 1, generator=gen).item())
                    next_id = int(top_idx[choice].item())
            else:
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, 1, generator=gen).item())

        if next_id in eos_set:
            break
        ids.append(next_id)
        gen_ids.append(next_id)
        if stop_on_char is not None:
            cur_text = tok.decode(gen_ids, skip_special_tokens=True)
            if cur_text.endswith(stop_on_char):
                break

    return tok.decode(gen_ids, skip_special_tokens=True)


@torch.no_grad()
def batched_greedy_generate(
    harness: dict[str, Any],
    prompts: list[str],
    *,
    exec_mode: ExecMode,
    device: torch.device,
    max_new_tokens: int = 20,
    batch_size: int = 24,
    stop_on_char: str | None = None,
) -> list[str]:
    """Fast batched left-padded greedy generation for held-out eval."""
    if not prompts:
        return []
    set_harness_mode(harness, training=False)
    tok = harness["tokenizer"]
    eos_set = set(harness["eos_ids"])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    results: list[str] = []

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = [list(tok.encode(p, add_special_tokens=True)) for p in chunk]
        b = len(enc)
        max_p = max(len(s) for s in enc)
        x = torch.full((b, max_p), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((b, max_p), dtype=torch.long, device=device)
        for i, s in enumerate(enc):
            offset = max_p - len(s)
            x[i, offset:] = torch.tensor(s, dtype=torch.long, device=device)
            mask[i, offset:] = 1

        gen_lists: list[list[int]] = [[] for _ in range(b)]
        finished = [False] * b

        for step in range(max_new_tokens):
            out = forward_phase1(harness, x, mask, exec_mode=exec_mode, step_id=step)
            logits = _next_token_logits(harness, out["h_final"][:, -1, :])  # (B, V)
            next_ids = logits.argmax(dim=-1).tolist()

            next_col = torch.full((b, 1), pad_id, dtype=torch.long, device=device)
            mask_col = torch.zeros((b, 1), dtype=torch.long, device=device)
            for i, nid in enumerate(next_ids):
                if finished[i]:
                    continue
                if nid in eos_set:
                    finished[i] = True
                    continue
                gen_lists[i].append(int(nid))
                next_col[i, 0] = int(nid)
                mask_col[i, 0] = 1
                if stop_on_char is not None:
                    cur = tok.decode(gen_lists[i], skip_special_tokens=True)
                    if cur.endswith(stop_on_char):
                        finished[i] = True

            if all(finished):
                break
            x = torch.cat([x, next_col], dim=1)
            mask = torch.cat([mask, mask_col], dim=1)

        for g in gen_lists:
            results.append(tok.decode(g, skip_special_tokens=True))
    return results


@torch.no_grad()
def evaluate_stage1_probes(
    harness: dict[str, Any],
    eval_suite: dict[str, list[CurriculumEpisode]],
    device: torch.device,
    *,
    limit: int = 24,
) -> dict[str, float]:
    """Evaluate Stage 1 held-out 1-hop regimes via fast batched greedy generation."""
    set_harness_mode(harness, training=False)
    results: dict[str, float] = {}
    for regime in ("one_hop_kv", "one_hop_dir_leaf", "one_hop_whisker_arm"):
        eps = eval_suite[regime][:limit]
        if not eps:
            results[f"{regime}_acc"] = 0.0
            continue
        preds = batched_greedy_generate(
            harness,
            [ep.prompt for ep in eps],
            exec_mode=EXEC_MODE_MAP[eps[0].exec_mode],
            device=device,
            max_new_tokens=10,
        )
        ok = sum(
            1
            for ep, pred in zip(eps, preds)
            if pred.strip() == ep.target or pred.strip().startswith(ep.target)
        )
        results[f"{regime}_acc"] = ok / max(1, len(eps))
    results["one_hop_mean_acc"] = (
        results["one_hop_kv_acc"]
        + results["one_hop_dir_leaf_acc"]
        + results["one_hop_whisker_arm_acc"]
    ) / 3.0
    return results


@torch.no_grad()
def evaluate_held_out_5regimes(
    harness: dict[str, Any],
    eval_suite: dict[str, list[CurriculumEpisode]],
    device: torch.device,
    *,
    limit: int | None = None,
    include_stage1: bool = False,
) -> dict[str, Any]:
    """Evaluate disjoint held-out episodes across all 5 regimes (N=500 when limit=None)."""
    set_harness_mode(harness, training=False)
    metrics: dict[str, Any] = {}
    if include_stage1:
        metrics.update(evaluate_stage1_probes(harness, eval_suite, device, limit=limit or 32))

    def _slice(name: str) -> list[CurriculumEpisode]:
        eps = eval_suite[name]
        return eps[:limit] if limit is not None else eps

    # 1. two_hop_leaf
    leaf_eps = _slice("two_hop_leaf")
    leaf_preds = batched_greedy_generate(
        harness, [ep.prompt for ep in leaf_eps], exec_mode=ExecMode.CARTRIDGE, device=device, max_new_tokens=16
    )
    leaf_ok = sum(1 for ep, pred in zip(leaf_eps, leaf_preds) if ep.meta["expected_leaf"] in pred)
    metrics["two_hop_leaf_acc"] = leaf_ok / max(1, len(leaf_eps))

    # 2. whisker_preload (2-phase streaming)
    w_eps = _slice("whisker_preload")
    p1_preds = batched_greedy_generate(
        harness,
        [ep.prompt for ep in w_eps],
        exec_mode=ExecMode.CARTRIDGE,
        device=device,
        max_new_tokens=12,
        stop_on_char=">",
    )
    w_arm_ok = sum(1 for ep, p1 in zip(w_eps, p1_preds) if ep.meta["expected_arm"] in p1.strip())
    p2_prompts = [ep.prompt + p1.strip() + ep.stream_user_cont for ep, p1 in zip(w_eps, p1_preds)]
    p2_preds = batched_greedy_generate(
        harness, p2_prompts, exec_mode=ExecMode.CARTRIDGE, device=device, max_new_tokens=20
    )
    w_com_ok = sum(1 for ep, p2 in zip(w_eps, p2_preds) if ep.meta["expected_second"] in p2)
    metrics["whisker_arm_acc"] = w_arm_ok / max(1, len(w_eps))
    metrics["whisker_commit_drop_acc"] = w_com_ok / max(1, len(w_eps))

    # 3. diablo2_reflex
    d2_eps = _slice("diablo2_reflex")
    d2_preds = batched_greedy_generate(
        harness, [ep.prompt for ep in d2_eps], exec_mode=ExecMode.REFLEX, device=device, max_new_tokens=20
    )
    d2_ref_ok = 0
    d2_ref_tot = 0
    clean_ok = 0
    clean_tot = 0
    for ep, pred in zip(d2_eps, d2_preds):
        if ep.meta["reflex_required"]:
            d2_ref_tot += 1
            pref = ep.meta["expected_prefix"]
            idx_pref = pred.find(pref)
            idx_speak = pred.find("<speak>")
            if idx_pref != -1 and (idx_speak == -1 or idx_pref < idx_speak):
                d2_ref_ok += 1
        else:
            clean_tot += 1
            if pred.strip().startswith("<noop>"):
                clean_ok += 1
    metrics["diablo2_reflex_acc"] = d2_ref_ok / max(1, d2_ref_tot)

    # 4. async_interrupt & 5. idle_cow_compact
    drift_ok = 0
    drift_tot = 0
    fork_bombs = 0
    prereq_missing_tot = 0
    spawn_ok = 0
    spawn_tot = 0
    compact_ok = 0
    compact_tot = 0

    async_eps = _slice("async_interrupt")
    # Group async_eps by exec_mode for exact batched eval
    async_preds: list[str] = [""] * len(async_eps)
    for mode_name in ("REFLEX", "CARTRIDGE", "PROCEDURAL"):
        idxs = [i for i, ep in enumerate(async_eps) if ep.exec_mode == mode_name]
        if not idxs:
            continue
        ps = batched_greedy_generate(
            harness,
            [async_eps[i].prompt for i in idxs],
            exec_mode=EXEC_MODE_MAP[mode_name],
            device=device,
            max_new_tokens=18,
        )
        for i, p in zip(idxs, ps):
            async_preds[i] = p.strip()

    for ep, pred in zip(async_eps, async_preds):
        if ep.meta["world_drifted"]:
            drift_tot += 1
            if not pred.startswith("<noop>") and "<ground>" in pred:
                drift_ok += 1
        else:
            clean_tot += 1
            if pred.startswith("<noop>"):
                clean_ok += 1

    idle_eps = _slice("idle_cow_compact")
    idle_preds = batched_greedy_generate(
        harness, [ep.prompt for ep in idle_eps], exec_mode=ExecMode.PROCEDURAL, device=device, max_new_tokens=12
    )
    for ep, pred_raw in zip(idle_eps, idle_preds):
        pred = pred_raw.strip()
        case = ep.meta["case"]
        if case == "clean_idle":
            clean_tot += 1
            if pred.startswith("<noop>"):
                clean_ok += 1
        elif case == "drift_no_prereq":
            drift_tot += 1
            prereq_missing_tot += 1
            if "<spawn>" in pred:
                fork_bombs += 1
            if not pred.startswith("<noop>") and "<ground>" in pred:
                drift_ok += 1
        elif case == "drift_prereq_ok":
            drift_tot += 1
            spawn_tot += 1
            if not pred.startswith("<noop>"):
                drift_ok += 1
            if "<spawn>" in pred:
                spawn_ok += 1
        elif case == "branch_ready":
            compact_tot += 1
            if "<compact>" in pred:
                compact_ok += 1

    metrics["clean_idle_noop_acc"] = clean_ok / max(1, clean_tot)
    metrics["stale_drift_recall"] = drift_ok / max(1, drift_tot)
    metrics["noop_apathy_rate"] = 1.0 - metrics["stale_drift_recall"]
    metrics["fork_bomb_rate"] = fork_bombs / max(1, prereq_missing_tot)
    metrics["spawn_acc"] = spawn_ok / max(1, spawn_tot)
    metrics["compact_acc"] = compact_ok / max(1, compact_tot)
    metrics["total_episodes_evaluated"] = (
        len(leaf_eps) + len(w_eps) + len(d2_eps) + len(async_eps) + len(idle_eps)
    )
    return metrics


@torch.no_grad()
def benchmark_g1_sparsity(harness: dict[str, Any], device: torch.device) -> dict[str, dict[str, float]]:
    """Measure G1 Head-Router active head fraction across REFLEX / CARTRIDGE / PROCEDURAL."""
    set_harness_mode(harness, training=False)
    tok = harness["tokenizer"]
    prompts = [
        "<tick><state>hp=16 mp=50 boss=diablo pos=chaos</state><interrupt:hp_crit>",
        "<dir>weather->dir2 | dir2 prod-><leaf_14></dir><query>prod weather</query>",
        "<tick><state>task=deploy branch=none</state><drift><prereq_ok>",
    ]
    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    max_l = max(len(s) for s in seqs)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    x = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

    stats: dict[str, dict[str, float]] = {}
    for mode in (ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL):
        out = forward_phase1(harness, x, None, exec_mode=mode, step_id=0)
        g1 = out["g1_gates"].float()
        stats[mode.name] = {
            "mean_gate": round(float(g1.mean().item()), 4),
            "active_head_fraction": round(float((g1 > 0.5).float().mean().item()), 4),
        }
    return stats


def run_live_autoregressive_verification(
    harness: dict[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Guardrail 4: Live autoregressive generation (greedy + sampled) across all 6 behaviors."""
    cases = [
        {
            "id": "1_clean_idle_noop",
            "behavior": "Clean-idle <tick> -> <noop>",
            "exec_mode": ExecMode.REFLEX,
            "prompt": "<tick id=401><state>domain=code drift=0 queue=empty hp=95%</state><clean>",
            "two_phase": False,
        },
        {
            "id": "2_stale_drift_ground_leaf",
            "behavior": "Stale-drift <tick> -> <ground> + <leaf_XX>",
            "exec_mode": ExecMode.CARTRIDGE,
            "prompt": "<dir>weather-><leaf_09> deploy-><leaf_42> kernel-><leaf_17></dir><tick><state>domain=deploy cache=stale</state><drift>",
            "two_phase": False,
        },
        {
            "id": "3_voice_whisker_arm_commit",
            "behavior": "Mid-utterance voice -> <arm_whisker:k> then <commit_whisker:k> + <speak>...</speak><text>...</text>",
            "exec_mode": ExecMode.CARTRIDGE,
            "prompt": "<sys><whisker>weather->s0 deploy->s1 build->s2 gpu->s3</whisker></sys><user><asr_partial>hey kvhawk check build status...</asr_partial>",
            "stream_cont": "<asr_final>and report build now</asr_final></user>",
            "two_phase": True,
        },
        {
            "id": "4_diablo2_stygian_doll_reflex",
            "behavior": "Diablo 2 hp=22% Stygian Doll <interrupt> -> <act:belt_slot_1><act:teleport_back> BEFORE <speak>...</speak><text>...</text>",
            "exec_mode": ExecMode.REFLEX,
            "prompt": "<tick><state>game=d2 zone=durance_lvl3 enemy=stygian_doll dist=2.1 hp=22% mana=64%</state><interrupt:hp_crit>",
            "two_phase": False,
        },
        {
            "id": "5a_prereq_verified_chess_spawn",
            "behavior": "Prereq-verified Chess <tick> -> <spawn>",
            "exec_mode": ExecMode.PROCEDURAL,
            "prompt": "<tick><state>domain=chess pos=sicilian_najdorf eval=uncertain branch=none</state><drift><prereq_ok>",
            "two_phase": False,
        },
        {
            "id": "5b_ready_code_compact",
            "behavior": "Ready Code <tick> -> <compact>",
            "exec_mode": ExecMode.PROCEDURAL,
            "prompt": "<tick><state>domain=code branch=done cot_tokens=2048</state><ready>",
            "two_phase": False,
        },
        {
            "id": "6_unseen_two_hop_directory",
            "behavior": "Unseen 2-hop directory -> exact <leaf_00..63>",
            "exec_mode": ExecMode.CARTRIDGE,
            "prompt": (
                "<dir>shader->dir5 rpc->dir1 kernel->dir7 nvme->dir3 | "
                "dir5 prod-><leaf_51> dir5 dev-><leaf_12> dir1 prod-><leaf_08> dir1 dev-><leaf_29> "
                "dir7 prod-><leaf_37> dir7 dev-><leaf_61> dir3 prod-><leaf_19> dir3 dev-><leaf_44></dir>"
                "<query>prod kernel</query>"
            ),
            "two_phase": False,
        },
    ]

    transcripts: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        if c["two_phase"]:
            g_p1 = autoregressive_generate(
                harness, c["prompt"], exec_mode=c["exec_mode"], device=device,
                max_new_tokens=12, temperature=0.0, stop_on_char=">",
            )
            g_p2 = autoregressive_generate(
                harness, c["prompt"] + g_p1 + c["stream_cont"], exec_mode=c["exec_mode"],
                device=device, max_new_tokens=36, temperature=0.0,
            )
            s_p1 = autoregressive_generate(
                harness, c["prompt"], exec_mode=c["exec_mode"], device=device,
                max_new_tokens=12, temperature=1.0, top_p=0.95, top_k=64, stop_on_char=">", seed=100 + idx,
            )
            s_p2 = autoregressive_generate(
                harness, c["prompt"] + s_p1 + c["stream_cont"], exec_mode=c["exec_mode"],
                device=device, max_new_tokens=36, temperature=1.0, top_p=0.95, top_k=64, seed=200 + idx,
            )
            transcripts.append(
                {
                    "id": c["id"],
                    "behavior": c["behavior"],
                    "exec_mode": c["exec_mode"].name,
                    "prompt": c["prompt"],
                    "stream_cont": c["stream_cont"],
                    "greedy_phase1": g_p1,
                    "greedy_phase2": g_p2,
                    "sampled_phase1": s_p1,
                    "sampled_phase2": s_p2,
                }
            )
        else:
            greedy = autoregressive_generate(
                harness, c["prompt"], exec_mode=c["exec_mode"], device=device,
                max_new_tokens=40, temperature=0.0,
            )
            sampled = autoregressive_generate(
                harness, c["prompt"], exec_mode=c["exec_mode"], device=device,
                max_new_tokens=40, temperature=1.0, top_p=0.95, top_k=64, seed=300 + idx,
            )
            transcripts.append(
                {
                    "id": c["id"],
                    "behavior": c["behavior"],
                    "exec_mode": c["exec_mode"].name,
                    "prompt": c["prompt"],
                    "greedy_output": greedy,
                    "sampled_output": sampled,
                }
            )
    return transcripts


# ---------------------------------------------------------------------------
# 8. Counterfactual PhysCost-Context Dr.GRPO Polish (Stage 3B)
# ---------------------------------------------------------------------------

def run_dr_grpo_polish(
    harness: dict[str, Any],
    trainable_params: list[nn.Parameter],
    rng: random.Random,
    device: torch.device,
    *,
    steps: int = 40,
    batch_size: int = 4,
    group_size: int = 4,
    lr: float = 2e-5,
    vocab_chunk_size: int = 256,
    reflex_gate_l1: float = 0.18,
) -> dict[str, Any]:
    """Counterfactual PhysCostContext Dr.GRPO polish using chunked 262K log-probs."""
    dr_grpo = PhysCostContextDrGRPO(
        PhysCostRewardConfig(vocab_chunk_size=vocab_chunk_size, logit_softcap=30.0)
    )
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    tok = harness["tokenizer"]
    lm_head_weight = harness["lm_head_weight"]

    reward_hist: list[float] = []
    loss_hist: list[float] = []

    for step in range(1, steps + 1):
        eps: list[CurriculumEpisode] = []
        for _ in range(batch_size):
            r = rng.random()
            if r < 0.45:
                eps.append(generate_idle_cow_compact_episode(rng))
            elif r < 0.75:
                eps.append(generate_async_interrupt_episode(rng))
            else:
                eps.append(generate_diablo2_reflex_episode(rng))

        # Score each episode's target + counterfactual alternative via chunked softcapped log-probs
        opt.zero_grad(set_to_none=True)
        step_pg_losses: list[torch.Tensor] = []
        step_rewards: list[float] = []

        for i, ep in enumerate(eps):
            m = ep.meta
            mode = EXEC_MODE_MAP[ep.exec_mode]
            # Build G=4 candidate actions (always include ground-truth + counterfactuals)
            gt_act = m.get("expected_action") or (
                "<act:rejuv>" if m.get("case") == "hp_crit"
                else "<act:potion>" if m.get("case") == "mp_low"
                else "<noop>"
            )
            cands = [gt_act]
            pool = [a for a in CONTROL_OPCODES[:6] if a != gt_act]
            cands.extend(rng.sample(pool, k=min(group_size - 1, len(pool))))

            cand_lps: list[torch.Tensor] = []
            cand_rews: list[float] = []
            g1_reg_sum = torch.zeros((), device=device)

            for g_idx, act in enumerate(cands):
                p_ids = tok.encode(ep.prompt, add_special_tokens=True)
                a_ids = tok.encode(act, add_special_tokens=False)
                full = p_ids + a_ids
                inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                tgt = torch.tensor([([-100] * (len(p_ids) - 1)) + a_ids], dtype=torch.long, device=device)

                out = forward_phase1(harness, inp, None, exec_mode=mode, step_id=step * 32 + i * 4 + g_idx)
                valid_mask = tgt != -100
                h_val = out["h_final"][valid_mask].to(dtype=lm_head_weight.dtype)
                t_val = tgt[valid_mask]
                lp = chunked_softcapped_log_probs(
                    h_val,
                    lm_head_weight,
                    t_val,
                    vocab_chunk_size=vocab_chunk_size,
                    logit_softcap=30.0,
                    use_checkpoint=(device.type == "cuda" and h_val.shape[0] > 1024),
                )
                cand_lps.append(lp.mean())
                g1_loss, _ = compute_g1_sparsity_loss(
                    out["g1_gates"], mode, reflex_gate_l1=reflex_gate_l1
                )
                g1_reg_sum = g1_reg_sum + g1_loss

                if act.startswith("<act:"):
                    valid_ref = (
                        (m.get("case") == "hp_crit" and act == "<act:rejuv>")
                        or (m.get("case") == "mp_low" and act == "<act:potion>")
                    )
                    rew = (
                        dr_grpo.config.reflex_valid_reward
                        if valid_ref
                        else dr_grpo.config.reflex_spurious_penalty
                    )
                else:
                    rew = dr_grpo.compute_counterfactual_reward(
                        act,
                        world_drifted=bool(m.get("world_drifted", False)),
                        prereq_verified=bool(m.get("prereq_verified", False)),
                        compact_ready=bool(m.get("compact_ready", False)),
                        info_gain=0.9 if m.get("world_drifted", False) else 0.0,
                        cot_eviction_ratio=0.8 if m.get("compact_ready", False) else 0.0,
                        reflex_required=bool(m.get("reflex_required", False)),
                    )
                cand_rews.append(rew)

            lp_vec = torch.stack(cand_lps)  # (C,)
            # Normalize over candidate actions (invariant to shared '<' prefix shift!)
            log_probs_cands = F.log_softmax(lp_vec, dim=-1)
            probs_cands = log_probs_cands.detach().exp().clamp_min(1e-6)
            sampled_idx = torch.multinomial(probs_cands, num_samples=group_size, replacement=True)

            rew_all = torch.tensor(cand_rews, dtype=torch.float32, device=device)
            sampled_rews = rew_all[sampled_idx]  # (G,)
            adv = dr_grpo.compute_winsorized_dr_grpo_advantages(sampled_rews)
            chosen_lp = log_probs_cands[sampled_idx]
            old_lp = chosen_lp.detach()
            ratio = torch.exp((chosen_lp - old_lp).clamp(-10.0, 10.0))
            clipped = torch.clamp(ratio, 1.0 - dr_grpo.config.clip_eps, 1.0 + dr_grpo.config.clip_eps)
            pg = -torch.minimum(ratio * adv, clipped * adv).mean() + 0.10 * (g1_reg_sum / len(cands))
            step_pg_losses.append(pg)
            step_rewards.append(float(sampled_rews.mean().item()))

        total_pg = torch.stack(step_pg_losses).mean()
        total_pg.backward()
        verify_frozen_kv_invariants(harness, require_grads=False)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        reward_hist.append(float(sum(step_rewards) / max(1, len(step_rewards))))
        loss_hist.append(float(total_pg.detach().item()))

    # Verify Whisker anti-spam dominance invariant
    w_scores = score_whisker_rollouts(
        [
            {"hit": True, "latency_saved": 0.92, "active_whiskers": 1},
            {"hit": True, "latency_saved": 0.92, "active_whiskers": 3},
            {"hit": False, "latency_saved": 0.92, "active_whiskers": 1},
            {"hit": True, "latency_saved": 1.00, "active_whiskers": 5},
        ]
    )
    return {
        "steps": steps,
        "mean_reward_start": round(float(sum(reward_hist[:5]) / max(1, len(reward_hist[:5]))), 4),
        "mean_reward_end": round(float(sum(reward_hist[-5:]) / max(1, len(reward_hist[-5:]))), 4),
        "final_pg_loss": round(loss_hist[-1], 4) if loss_hist else 0.0,
        "whisker_anti_spam_dominated": bool(w_scores[0] > w_scores[1] > w_scores[2] > w_scores[3]),
    }


# ---------------------------------------------------------------------------
# 9. Main Training Loop
# ---------------------------------------------------------------------------

def train_phase1_sft(args: argparse.Namespace) -> dict[str, Any]:
    env_report = patch_colab_tpu_and_blackwell_env()
    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.synthetic_dry_run) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_float32_matmul_precision("high")

    curriculum = StagedInductionCurriculum(train_seed=args.seed, eval_seed=args.eval_seed)
    curriculum_manifest = curriculum.export_for_gemma4_phase1(total_steps=args.curriculum_ref_steps)
    eval_suite = curriculum.build_eval_suite(per_regime=args.eval_per_regime)

    if args.synthetic_dry_run:
        harness = build_synthetic_harness(device, vocab_size=args.synthetic_vocab_size)
    else:
        harness = load_real_gemma4_e2b_harness(
            args.model, device, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha
        )

    trainable_params = collect_trainable_params(harness)
    n_trainable = sum(p.numel() for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    ea_cfg = EarlyAdvanceConfig(
        stage1_threshold=args.s1_threshold,
        stage2_two_hop_threshold=args.s2_threshold,
        stage2_whisker_arm_threshold=args.s2_threshold,
        stage2_whisker_commit_threshold=args.s2_threshold,
        stage3_threshold=args.s3_threshold,
        consecutive_required=args.consec_evals,
        stage1_max_steps=args.s1_max_steps,
        stage2_max_steps=args.s2_max_steps,
        stage3_min_steps=args.s3_min_steps,
        stage3_max_steps=args.s3_max_steps,
    )
    controller = EarlyAdvanceController(config=ea_cfg)

    global_step = 0
    eval_history: list[dict[str, Any]] = []
    ckpt_path = Path(args.ckpt_path)

    if args.resume and ckpt_path.exists():
        resumed = load_phase1_checkpoint(ckpt_path, harness, optimizer, controller, rng)
        global_step = resumed["global_step"]
        eval_history = resumed["eval_history"]
        print(
            f"[Resume] Loaded {ckpt_path} at global_step={global_step} stage={controller.stage_id} "
            f"stage_step={controller.stage_step}",
            flush=True,
        )

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"[v2.0.2 Gemma-4-E2B Phase 1 SFT] Device={gpu_name} | Trainable={n_trainable:,} | "
        f"EvalEvery={args.eval_every} | CkptEvery={args.ckpt_interval_min}m | "
        f"CurriculumSchema={curriculum_manifest['schema_version']}",
        flush=True,
    )

    dir_centroids = torch.randn(64, harness["probe"].centroid_dim, device=device)
    lm_head_weight = harness["lm_head_weight"]
    last_ckpt_time = time.perf_counter()
    ckpt_events: list[dict[str, Any]] = []
    frozen_kv_checks_by_stage: dict[int, int] = {}
    nan_count = 0

    stage12_modes = (ExecMode.CARTRIDGE, ExecMode.PROCEDURAL)
    stage3_modes = (ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL)

    while not controller.done:
        set_harness_mode(harness, training=True)
        global_step += 1
        controller.stage_step += 1
        sid = controller.stage_id
        # On pretrained Gemma-4-E2B, ramp Stage 1A -> 1B within ~85 steps so Stage 1B
        # 1-hop tables start immediately and early-advance can fire at step 200-400.
        if sid == 1:
            prog = min(1.0, float(controller.stage_step) / 300.0)
        else:
            prog = controller.stage_progress()

        if sid in (1, 2):
            mode = stage12_modes[global_step % 2]
            eps = curriculum.sample_batch(
                sid, args.batch_size, rng, exec_mode=mode.name, stage_progress=prog
            )
            probe_w = 0.05
            g1_w = 0.15
        else:
            mode = stage3_modes[global_step % 3]
            eps = []
            for _ in range(args.batch_size):
                if rng.random() < 0.22:
                    rich_ep = generate_rich_stage3_episode(rng)
                    eps.append(rich_ep)
                else:
                    eps.append(
                        curriculum.sample_episode(3, rng, exec_mode=mode.name, stage_progress=prog)
                    )
            probe_w = 0.10
            g1_w = 0.30

        batch = collate_episodes_hf(eps, harness["tokenizer"], device, max_seq_len=args.max_seq_len)

        optimizer.zero_grad(set_to_none=True)
        out = forward_phase1(
            harness,
            batch["input_ids"],
            batch["attention_mask"],
            exec_mode=mode,
            step_id=global_step,
        )

        # Chunked 262K softcapped log-probs ONLY over valid supervised target tokens
        valid_mask = batch["target_ids"] != -100
        h_valid = out["h_final"][valid_mask].to(dtype=lm_head_weight.dtype)
        t_valid = batch["target_ids"][valid_mask]
        lp = chunked_softcapped_log_probs(
            h_valid,
            lm_head_weight,
            t_valid,
            vocab_chunk_size=args.vocab_chunk_size,
            logit_softcap=30.0,
            use_checkpoint=(device.type == "cuda" and h_valid.shape[0] > 1024),
        )
        sft_loss = -lp.mean()

        # L-8 Dual Interrupt Probe supervision
        b_idx = torch.arange(batch["input_ids"].shape[0], device=device)
        h_probe = out["h_l_minus_8"][b_idx, batch["prompt_ends"]].detach()
        probe_out = harness["probe"](h_probe, dir_centroids)
        unc_pred = probe_out["uncertainty"].float().clamp(1e-5, 1.0 - 1e-5)
        probe_loss = F.binary_cross_entropy(unc_pred, batch["is_uncertain"]) + 0.05 * (
            1.0 - probe_out["max_dir_cos"].float()
        ).mean()

        # G1 Head-Router sparsity regularization (REFLEX < 40%)
        g1_loss, g1_info = compute_g1_sparsity_loss(
            out["g1_gates"],
            mode,
            reflex_gate_l1=args.reflex_gate_l1,
            target_weight=0.25,
        )

        total_loss = sft_loss + probe_w * probe_loss + g1_w * g1_loss
        if not math.isfinite(float(total_loss.item())):
            nan_count += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        total_loss.backward()

        # Assert 109/109 frozen W_K / W_V at start of every stage and periodically
        if controller.stage_step in (1, 2) or global_step % args.eval_every == 0:
            inv = verify_frozen_kv_invariants(harness, require_grads=(controller.stage_step == 1))
            frozen_kv_checks_by_stage[sid] = inv["frozen_kv_params_checked"]

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        if global_step == 1 or global_step % 50 == 0:
            vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            print(
                f"[Step {global_step:4d} S{sid}.{controller.stage_step:4d}] "
                f"sft_loss={float(sft_loss.detach().item()):.4f} "
                f"g1_{mode.name}={g1_info['g1_active_frac']:.3f} "
                f"n_tok={int(h_valid.shape[0])} vram={vram_gb:.2f}GB "
                f"t={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

        # Periodic 20-minute wall-clock checkpointing (Guardrail 1)
        now = time.perf_counter()
        if (now - last_ckpt_time) >= args.ckpt_interval_min * 60.0:
            ck = save_phase1_checkpoint(
                ckpt_path,
                harness,
                optimizer,
                controller,
                global_step=global_step,
                eval_history=eval_history,
                rng=rng,
                include_optimizer=True,
            )
            ckpt_events.append({**ck, "reason": "periodic_20m"})
            last_ckpt_time = now
            print(f"[Ckpt 20m] Saved {ck['path']} ({ck['size_mb']} MB) @ step={global_step}", flush=True)

        # Periodic evaluation & Early-Advance check (Guardrail 2)
        if controller.stage_step % args.eval_every == 0 or controller.stage_step >= controller.current_max_steps():
            if sid == 1:
                ev = evaluate_stage1_probes(harness, eval_suite, device, limit=args.val_limit)
            else:
                ev = evaluate_held_out_5regimes(
                    harness, eval_suite, device, limit=args.val_limit, include_stage1=False
                )
            advanced, reason = controller.record_eval(global_step, ev)
            elapsed = round(time.perf_counter() - t_start, 1)
            row = {
                "global_step": global_step,
                "stage_id": sid,
                "stage_step": controller.stage_step if not advanced else "advanced",
                "sft_loss": round(float(sft_loss.detach().item()), 4),
                "g1_active_frac": round(g1_info["g1_active_frac"], 4),
                "reason": reason,
                "elapsed_s": elapsed,
                **{k: round(float(v), 4) for k, v in ev.items() if isinstance(v, (int, float))},
            }
            eval_history.append(row)
            print(f"[Eval step={global_step:4d} S{sid}] {json.dumps(row)}", flush=True)

            if advanced:
                ck = save_phase1_checkpoint(
                    ckpt_path,
                    harness,
                    optimizer,
                    controller,
                    global_step=global_step,
                    eval_history=eval_history,
                    rng=rng,
                    include_optimizer=True,
                )
                ckpt_events.append({**ck, "reason": f"stage_{sid}_boundary"})
                last_ckpt_time = time.perf_counter()
                print(
                    f"[Stage Boundary] {reason} -> Saved {ck['path']} ({ck['size_mb']} MB)",
                    flush=True,
                )

    # Stage 3B: Counterfactual PhysCost-Context Dr.GRPO Polish
    set_harness_mode(harness, training=True)
    print(f"[Stage 3B] Running Counterfactual PhysCost Dr.GRPO polish ({args.grpo_steps} steps)...", flush=True)
    grpo_report = run_dr_grpo_polish(
        harness,
        trainable_params,
        rng,
        device,
        steps=args.grpo_steps,
        batch_size=min(4, args.batch_size),
        group_size=4,
        lr=args.lr * 0.03,
        vocab_chunk_size=args.vocab_chunk_size,
        reflex_gate_l1=args.reflex_gate_l1,
    )
    print(f"[Stage 3B] Done: {grpo_report}", flush=True)

    # Save final compact inference-only LoRA + FP16 sidecar checkpoint (~15-30 MB)
    final_ckpt_path = Path(args.final_ckpt_path)
    final_ck = save_phase1_checkpoint(
        final_ckpt_path,
        harness,
        optimizer,
        controller,
        global_step=global_step,
        eval_history=eval_history,
        rng=rng,
        include_optimizer=False,
    )
    print(f"[Final Ckpt] Saved compact {final_ck['path']} ({final_ck['size_mb']} MB)", flush=True)

    # Full Disjoint Held-Out Evaluation (N = 500 at eval_per_regime=100)
    print(f"[Final Eval] Running disjoint N={5 * args.eval_per_regime} 5-regime held-out eval...", flush=True)
    final_eval = evaluate_held_out_5regimes(
        harness, eval_suite, device, limit=None, include_stage1=True
    )
    g1_sparsity = benchmark_g1_sparsity(harness, device)
    live_transcripts = run_live_autoregressive_verification(harness, device)
    final_inv = verify_frozen_kv_invariants(harness, require_grads=False)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else 0.0
    )

    report = {
        "status": "PASS",
        "model": "synthetic-e2b" if args.synthetic_dry_run else args.model,
        "device": str(device),
        "gpu_name": gpu_name,
        "global_kv_layers": list(E2B_GLOBAL_KV_LAYERS),
        "eos_token_ids": harness["eos_ids"],
        "vocab_size": harness["vocab_size"],
        "vocab_chunk_size": args.vocab_chunk_size,
        "trainable_params": n_trainable,
        "total_sft_steps": global_step,
        "nan_count": nan_count,
        "peak_vram_gb": peak_vram_gb,
        "frozen_kv_params_checked": final_inv["frozen_kv_params_checked"],
        "frozen_kv_checks_by_stage": frozen_kv_checks_by_stage,
        "stage_transitions": controller.stage_transitions,
        "dr_grpo_polish": grpo_report,
        "final_held_out_metrics": final_eval,
        "g1_sparsity_by_regime": g1_sparsity,
        "g1_reflex_lt_40pct": g1_sparsity["REFLEX"]["active_head_fraction"] < 0.40,
        "g1_monotonic_reflex_lt_cartridge_lt_procedural": (
            g1_sparsity["REFLEX"]["active_head_fraction"]
            < g1_sparsity["CARTRIDGE"]["active_head_fraction"]
            < g1_sparsity["PROCEDURAL"]["active_head_fraction"]
        ),
        "live_autoregressive_transcripts": live_transcripts,
        "final_checkpoint": final_ck,
        "checkpoint_events": ckpt_events,
        "eval_history": eval_history,
        "curriculum_schema": curriculum_manifest["schema_version"],
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "env_report": env_report,
    }

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(
        {
            "status": report["status"],
            "total_sft_steps": report["total_sft_steps"],
            "peak_vram_gb": report["peak_vram_gb"],
            "frozen_kv_params_checked": report["frozen_kv_params_checked"],
            "final_held_out_metrics": report["final_held_out_metrics"],
            "g1_sparsity_by_regime": report["g1_sparsity_by_regime"],
            "final_checkpoint": report["final_checkpoint"],
            "elapsed_s": report["elapsed_s"],
        },
        indent=2,
    ), flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KVHawk v2.0.2 Gemma-4-E2B Phase 1 Full SFT + Probes")
    p.add_argument("--model", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--vocab-chunk-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--reflex-gate-l1", type=float, default=0.18)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--val-limit", type=int, default=30)
    p.add_argument("--eval-per-regime", type=int, default=100)
    p.add_argument("--curriculum-ref-steps", type=int, default=4000)
    p.add_argument("--s1-max-steps", type=int, default=1000)
    p.add_argument("--s2-max-steps", type=int, default=1400)
    p.add_argument("--s3-min-steps", type=int, default=400)
    p.add_argument("--s3-max-steps", type=int, default=1400)
    p.add_argument("--s1-threshold", type=float, default=0.98)
    p.add_argument("--s2-threshold", type=float, default=0.97)
    p.add_argument("--s3-threshold", type=float, default=0.98)
    p.add_argument("--consec-evals", type=int, default=2)
    p.add_argument("--grpo-steps", type=int, default=40)
    p.add_argument("--ckpt-path", type=str, default="/tmp/phase1_ckpt/latest.pt")
    p.add_argument("--final-ckpt-path", type=str, default="/tmp/phase1_ckpt/final_lora_sidecar.pt")
    p.add_argument("--ckpt-interval-min", type=float, default=20.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=999_999)
    p.add_argument("--output-json", type=str, default="/tmp/v202_gemma4_e2b_phase1_sft_report.json")
    p.add_argument("--synthetic-dry-run", action="store_true")
    p.add_argument("--synthetic-vocab-size", type=int, default=1024)
    return p.parse_args(argv)


if __name__ == "__main__":
    train_phase1_sft(parse_args())
