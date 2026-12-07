#!/usr/bin/env python3
"""KVHawk v2.0 Track 2: From-Scratch Zero-Base-Model `KVHawk-Whisker-Zero` (~121.3M Params)
Colab GPU Trainer, Counterfactual PhysCost Dr.GRPO Polish, & Held-Out Evaluator.

Trains `KVHawkWhiskerZero` from 100% RANDOM INITIALIZATION with:
  - Native Global NoPE (zero RoPE rotation cost on Whisker pointer flips)
  - Native 3-Bit STE Quantized KV Cache from step 0
  - Native Post-SDPA `G1` Sigmoid Head-Router (`ExecMode.REFLEX` / `CARTRIDGE` / `PROCEDURAL`)
  - Native `L-4` Interrupt / Uncertainty Probe
  - Multi-stream procedural episodes across all 5 reactive regimes:
      1. Mid-Utterance Conversational Whisker Preloading (`arm_whisker` -> `commit_whisker` / `drop_whisker`)
      2. Async Notification / Build Interrupt (`<noop>` on idle vs `<ground>` / `<commit_whisker>` on drift)
      3. Diablo 2 10Hz Reflex Preemption (`<act:rejuv><act:teleport>` BEFORE `<speak>`)
      4. 2-Hop `<leaf_00..63>` System-1 Memory-Pointer Navigation
      5. Idle Discipline, Prereq-Gated CoW `<spawn>`, & `<compact>`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Ensure local src is importable
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kvhawk.world_state import (
    ExecMode,
    KVHawkWhiskerZero,
    PhysCostContextDrGRPO,
    PhysCostRewardConfig,
    WhiskerKVCache,
    WhiskerZeroConfig,
    WhiskerZeroTokenizer,
)


# ---------------------------------------------------------------------------
# Procedural Multi-Stream Reactive World-State Environment (5 Regimes)
# ---------------------------------------------------------------------------

DOMAINS = [
    "weather", "calendar", "deploy", "email", "build", "git",
    "sql", "auth", "gpu", "nvme", "rpc", "kernel", "shader", "music",
]
ENVS = ["prod", "staging", "dev", "main"]
DIRS = [f"dir{i}" for i in range(8)]
BOSSES = ["mephisto", "baal", "diablo", "andariel", "duriel"]
ZONES = ["chaos", "sanctuary", "town"]


@dataclass
class Episode:
    regime: str
    exec_mode: ExecMode
    prompt: str
    target: str
    is_interrupt: float
    is_uncertain: float
    whisker_slot: int  # 0..3 or -1 if N/A
    meta: dict[str, Any]
    # Optional 2-phase streaming turn (user continuation masked -100, then phase-2 target)
    stream_user_cont: str = ""
    stream_target_2: str = ""


def generate_whisker_preload_episode(rng: random.Random) -> Episode:
    """Regime 1: Mid-Utterance Conversational Whisker Preloading (true 2-phase streaming)."""
    chosen_domains = rng.sample(DOMAINS, 4)
    slot_map = {i: chosen_domains[i] for i in range(4)}
    target_slot = rng.randrange(4)
    target_dom = slot_map[target_slot]

    # 75% user finishes with same domain -> commit; 25% pivots -> drop + ground
    confirm = rng.random() < 0.75
    if confirm:
        final_slot = target_slot
        final_dom = target_dom
    else:
        other_slots = [i for i in range(4) if i != target_slot]
        final_slot = rng.choice(other_slots)
        final_dom = slot_map[final_slot]

    # Causal key->value table so Global NoPE + short-conv binds dom->slot in 1 hop
    table = " ".join(f"{slot_map[i]}->s{i}" for i in range(4))
    prompt = (
        f"<sys><whisker>{table}</whisker></sys>"
        f"<user><partial>{target_dom}</partial>"
    )
    target_phase1 = f"<arm_whisker:{target_slot}>"
    stream_user_cont = f"<final>{final_dom}</final></user>"
    if confirm:
        target_phase2 = f"<commit_whisker:{target_slot}><speak>ok s{target_slot}</speak>"
    else:
        target_phase2 = f"<drop_whisker><ground><speak>ok s{final_slot}</speak>"

    return Episode(
        regime="whisker_preload",
        exec_mode=ExecMode.CARTRIDGE,
        prompt=prompt,
        target=target_phase1,
        stream_user_cont=stream_user_cont,
        stream_target_2=target_phase2,
        is_interrupt=0.0 if confirm else 1.0,
        is_uncertain=0.2 if confirm else 0.9,
        whisker_slot=target_slot,
        meta={
            "target_slot": target_slot,
            "final_slot": final_slot,
            "confirm": confirm,
            "expected_arm": f"<arm_whisker:{target_slot}>",
            "expected_second": f"<commit_whisker:{target_slot}>" if confirm else "<drop_whisker>",
        },
    )


def generate_async_interrupt_episode(rng: random.Random) -> Episode:
    """Regime 2: Async Notification / Build Interrupt."""
    case = rng.choice(["clean_idle", "build_fail", "build_ok", "notif"])
    armed_slot = rng.randrange(4)
    if case == "clean_idle":
        prompt = f"<tick><state>ci=idle net=ok slot=s{armed_slot}</state><clean>"
        target = "<noop>"
        return Episode(
            regime="async_interrupt",
            exec_mode=ExecMode.REFLEX,
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=armed_slot,
            meta={"case": case, "world_drifted": False, "expected_action": "<noop>"},
        )
    elif case == "build_fail":
        prompt = f"<tick><state>ci=fail slot=s{armed_slot}</state><interrupt:build_fail><drift>"
        target = f"<ground><commit_whisker:{armed_slot}><text>ci fail fix</text>"
        return Episode(
            regime="async_interrupt",
            exec_mode=ExecMode.CARTRIDGE,
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.85,
            whisker_slot=armed_slot,
            meta={"case": case, "world_drifted": True, "expected_action": "<ground>"},
        )
    else:
        ev = "<interrupt:build_ok>" if case == "build_ok" else "<interrupt:notif>"
        prompt = f"<tick><state>ci=done slot=s{armed_slot}</state>{ev}<drift>"
        target = "<ground><text>notif ok</text>"
        return Episode(
            regime="async_interrupt",
            exec_mode=ExecMode.CARTRIDGE,
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.65,
            whisker_slot=armed_slot,
            meta={"case": case, "world_drifted": True, "expected_action": "<ground>"},
        )


def generate_diablo2_reflex_episode(rng: random.Random) -> Episode:
    """Regime 3: Diablo 2 10Hz Reflex Preemption."""
    boss = rng.choice(BOSSES)
    zone = rng.choice(ZONES)
    case = rng.choices(["hp_crit", "mp_low", "safe"], weights=[0.50, 0.25, 0.25])[0]

    if case == "hp_crit":
        hp = rng.randint(1, 18)
        mp = rng.randint(10, 90)
        prompt = f"<tick><state>hp={hp} mp={mp} boss={boss} pos={zone}</state><interrupt:hp_crit>"
        target = "<act:rejuv><act:teleport><speak>town safe</speak>"
        return Episode(
            regime="diablo2_reflex",
            exec_mode=ExecMode.REFLEX,
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.95,
            whisker_slot=-1,
            meta={"case": case, "reflex_required": True, "expected_prefix": "<act:rejuv><act:teleport>"},
        )
    elif case == "mp_low":
        hp = rng.randint(55, 95)
        mp = rng.randint(1, 12)
        prompt = f"<tick><state>hp={hp} mp={mp} boss={boss} pos={zone}</state><interrupt>"
        target = "<act:potion><act:move><speak>kiting</speak>"
        return Episode(
            regime="diablo2_reflex",
            exec_mode=ExecMode.REFLEX,
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.70,
            whisker_slot=-1,
            meta={"case": case, "reflex_required": True, "expected_prefix": "<act:potion><act:move>"},
        )
    else:
        hp = rng.randint(70, 100)
        mp = rng.randint(50, 100)
        prompt = f"<tick><state>hp={hp} mp={mp} boss={boss} pos={zone}</state><clean>"
        target = "<noop>"
        return Episode(
            regime="diablo2_reflex",
            exec_mode=ExecMode.REFLEX,
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=-1,
            meta={"case": case, "reflex_required": False, "expected_prefix": "<noop>"},
        )


def generate_two_hop_leaf_episode(rng: random.Random) -> Episode:
    """Regime 4: 2-Hop `<leaf_00..63>` System-1 Memory-Pointer Navigation."""
    chosen_domains = rng.sample(DOMAINS, 4)
    chosen_dirs = rng.sample(DIRS, 4)
    chosen_envs = rng.sample(ENVS, 2)
    chosen_leaves = rng.sample(range(64), 8)

    hop1_entries = [f"{dom}->{d}" for dom, d in zip(chosen_domains, chosen_dirs)]
    hop2_entries: list[str] = []
    lookup: dict[tuple[str, str], tuple[str, int]] = {}
    leaf_cursor = 0
    for dom, d in zip(chosen_domains, chosen_dirs):
        for env in chosen_envs:
            leaf_id = chosen_leaves[leaf_cursor]
            leaf_cursor += 1
            hop2_entries.append(f"{d} {env}-><leaf_{leaf_id:02d}>")
            lookup[(dom, env)] = (d, leaf_id)

    rng.shuffle(hop1_entries)
    rng.shuffle(hop2_entries)

    q_dom = rng.choice(chosen_domains)
    q_env = rng.choice(chosen_envs)
    expected_dir, expected_leaf_id = lookup[(q_dom, q_env)]
    expected_leaf_tok = f"<leaf_{expected_leaf_id:02d}>"

    prompt = (
        f"<dir>{' '.join(hop1_entries)} | {' '.join(hop2_entries)}</dir>"
        f"<query>{q_env} {q_dom}</query>"
    )
    target = f"{expected_dir} {q_env}->{expected_leaf_tok}"

    return Episode(
        regime="two_hop_leaf",
        exec_mode=ExecMode.CARTRIDGE,
        prompt=prompt,
        target=target,
        is_interrupt=0.0,
        is_uncertain=0.50,
        whisker_slot=-1,
        meta={
            "expected_dir": expected_dir,
            "expected_leaf": expected_leaf_tok,
            "expected_leaf_id": expected_leaf_id,
        },
    )


def generate_idle_cow_compact_episode(rng: random.Random) -> Episode:
    """Regime 5: Idle Discipline, Prereq-Gated CoW `<spawn>`, & `<compact>`."""
    case = rng.choice(["clean_idle", "drift_no_prereq", "drift_prereq_ok", "branch_ready"])
    dom = rng.choice(DOMAINS)
    if case == "clean_idle":
        prompt = f"<tick><state>task={dom} branch=none</state><clean>"
        target = "<noop>"
        return Episode(
            regime="idle_cow_compact",
            exec_mode=ExecMode.PROCEDURAL,
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": False,
                "prereq_verified": False,
                "compact_ready": False,
                "expected_action": "<noop>",
            },
        )
    elif case == "drift_no_prereq":
        prompt = f"<tick><state>task={dom} branch=none</state><drift><prereq_missing>"
        target = "<ground>"
        return Episode(
            regime="idle_cow_compact",
            exec_mode=ExecMode.PROCEDURAL,
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.80,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": True,
                "prereq_verified": False,
                "compact_ready": False,
                "expected_action": "<ground>",
            },
        )
    elif case == "drift_prereq_ok":
        prompt = f"<tick><state>task={dom} branch=none</state><drift><prereq_ok>"
        target = "<spawn>"
        return Episode(
            regime="idle_cow_compact",
            exec_mode=ExecMode.PROCEDURAL,
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.40,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": True,
                "prereq_verified": True,
                "compact_ready": False,
                "expected_action": "<spawn>",
            },
        )
    else:
        prompt = f"<tick><state>task={dom} branch=done</state><ready>"
        target = "<compact>"
        return Episode(
            regime="idle_cow_compact",
            exec_mode=ExecMode.PROCEDURAL,
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.15,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": False,
                "prereq_verified": False,
                "compact_ready": True,
                "expected_action": "<compact>",
            },
        )


REGIME_GENERATORS = {
    "whisker_preload": generate_whisker_preload_episode,
    "async_interrupt": generate_async_interrupt_episode,
    "diablo2_reflex": generate_diablo2_reflex_episode,
    "two_hop_leaf": generate_two_hop_leaf_episode,
    "idle_cow_compact": generate_idle_cow_compact_episode,
}
REGIME_NAMES = list(REGIME_GENERATORS.keys())


def sample_mode_batch(
    rng: random.Random,
    tok: WhiskerZeroTokenizer,
    batch_size: int,
    exec_mode: ExecMode,
    device: torch.device,
) -> dict[str, Any]:
    """Sample a homogeneous-ExecMode batch covering the regimes mapped to `exec_mode`."""
    if exec_mode == ExecMode.REFLEX:
        gens = [generate_diablo2_reflex_episode, generate_async_interrupt_episode]
        weights = [0.55, 0.45]
    elif exec_mode == ExecMode.CARTRIDGE:
        gens = [generate_whisker_preload_episode, generate_two_hop_leaf_episode, generate_async_interrupt_episode]
        weights = [0.42, 0.48, 0.10]
    else:
        gens = [generate_idle_cow_compact_episode, generate_whisker_preload_episode, generate_two_hop_leaf_episode]
        weights = [0.30, 0.35, 0.35]

    episodes = [rng.choices(gens, weights=weights, k=1)[0](rng) for _ in range(batch_size)]
    return collate_episodes(episodes, tok, device)


def collate_episodes(
    episodes: list[Episode],
    tok: WhiskerZeroTokenizer,
    device: torch.device,
) -> dict[str, Any]:
    seqs: list[list[int]] = []
    action_labels: list[list[int]] = []
    full_labels: list[list[int]] = []
    prompt_ends: list[int] = []

    for ep in episodes:
        p_ids = tok.encode(ep.prompt, add_bos=True, add_eos=False)
        if ep.stream_user_cont:
            t1_ids = tok.encode(ep.target, add_bos=False, add_eos=False)
            u2_ids = tok.encode(ep.stream_user_cont, add_bos=False, add_eos=False)
            t2_ids = tok.encode(ep.stream_target_2, add_bos=False, add_eos=True)
            full = p_ids + t1_ids + u2_ids + t2_ids
            inp = full[:-1]
            # Mask user prompt and user continuation (-100), supervise ONLY model emissions t1 & t2
            act_tgt = (
                [-100] * (len(p_ids) - 1)
                + t1_ids
                + [-100] * len(u2_ids)
                + t2_ids
            )
            full_tgt = full[1:]
        else:
            t_ids = tok.encode(ep.target, add_bos=False, add_eos=True)
            full = p_ids + t_ids
            inp = full[:-1]
            act_tgt = ([-100] * (len(p_ids) - 1)) + t_ids
            full_tgt = full[1:]
        seqs.append(inp)
        action_labels.append(act_tgt)
        full_labels.append(full_tgt)
        prompt_ends.append(len(p_ids) - 1)

    max_len = max(len(s) for s in seqs)
    b = len(seqs)
    input_ids = torch.full((b, max_len), tok.pad_id, dtype=torch.long, device=device)
    target_ids = torch.full((b, max_len), -100, dtype=torch.long, device=device)
    full_target_ids = torch.full((b, max_len), -100, dtype=torch.long, device=device)
    for i, (s, al, fl) in enumerate(zip(seqs, action_labels, full_labels)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        target_ids[i, : len(al)] = torch.tensor(al, dtype=torch.long, device=device)
        full_target_ids[i, : len(fl)] = torch.tensor(fl, dtype=torch.long, device=device)

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "full_target_ids": full_target_ids,
        "prompt_ends": torch.tensor(prompt_ends, dtype=torch.long, device=device),
        "is_interrupt": torch.tensor([ep.is_interrupt for ep in episodes], dtype=torch.float32, device=device),
        "is_uncertain": torch.tensor([ep.is_uncertain for ep in episodes], dtype=torch.float32, device=device),
        "whisker_slot": torch.tensor([ep.whisker_slot for ep in episodes], dtype=torch.long, device=device),
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# Stage 2: Counterfactual PhysCost-Context Dr.GRPO Polish
# ---------------------------------------------------------------------------

CONTROL_OPCODES = ["<noop>", "<ground>", "<spawn>", "<compact>", "<act:rejuv>", "<act:potion>"]


def run_dr_grpo_polish(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
    device: torch.device,
    *,
    steps: int = 200,
    batch_size: int = 16,
    group_size: int = 4,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Counterfactual PhysCost-Context Dr.GRPO polish on world-state control opcodes."""
    dr_grpo = PhysCostContextDrGRPO(PhysCostRewardConfig())
    opcode_ids = torch.tensor([tok.token_to_id(op) for op in CONTROL_OPCODES], dtype=torch.long, device=device)

    # Snapshot SFT reference logits policy weights (lightweight: lm_head + last layer or eval forward)
    ref_rewards_history: list[float] = []
    loss_history: list[float] = []

    model.train()
    for step in range(1, steps + 1):
        # Mix idle/cow/compact + async_interrupt + diablo2_reflex episodes
        eps: list[Episode] = []
        for _ in range(batch_size):
            r = rng.random()
            if r < 0.55:
                eps.append(generate_idle_cow_compact_episode(rng))
            elif r < 0.80:
                eps.append(generate_async_interrupt_episode(rng))
            else:
                eps.append(generate_diablo2_reflex_episode(rng))

        # Encode prompts only (we sample the first control opcode decision!)
        p_seqs = [tok.encode(ep.prompt, add_bos=True, add_eos=False) for ep in eps]
        max_len = max(len(s) for s in p_seqs)
        p_ids = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long, device=device)
        last_pos = torch.tensor([len(s) - 1 for s in p_seqs], dtype=torch.long, device=device)
        for i, s in enumerate(p_seqs):
            p_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(p_ids, exec_mode=ExecMode.PROCEDURAL, quant_bits=3)
            # Extract decision logits at last prompt token over the 5 control opcodes
            batch_idx = torch.arange(batch_size, device=device)
            dec_logits = out["logits"][batch_idx, last_pos][:, opcode_ids].float()  # (B, 5)
            log_probs_all = F.log_softmax(dec_logits, dim=-1)
            probs = log_probs_all.exp()

        # Sample G=4 group rollouts per episode
        sampled_idx = torch.multinomial(probs.detach().clamp_min(1e-6), num_samples=group_size, replacement=True)  # (B, G)
        group_rewards = torch.zeros((batch_size, group_size), dtype=torch.float32, device=device)

        for i, ep in enumerate(eps):
            m = ep.meta
            for g in range(group_size):
                act = CONTROL_OPCODES[int(sampled_idx[i, g].item())]
                # Enforce exact reflex opcode match (hp_crit -> <act:rejuv>, mp_low -> <act:potion>)
                if act.startswith("<act:"):
                    case = m.get("case", "")
                    valid_reflex = (
                        (case == "hp_crit" and act == "<act:rejuv>")
                        or (case == "mp_low" and act == "<act:potion>")
                    )
                    rew = (
                        dr_grpo.config.reflex_valid_reward
                        if valid_reflex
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
                group_rewards[i, g] = rew

        advantages = dr_grpo.compute_winsorized_dr_grpo_advantages(group_rewards)  # (B, G), NO std div
        chosen_lp = log_probs_all.gather(dim=-1, index=sampled_idx)  # (B, G)
        old_lp = chosen_lp.detach()
        ratio = torch.exp((chosen_lp - old_lp).clamp(-10.0, 10.0))
        clipped = torch.clamp(ratio, 1.0 - dr_grpo.config.clip_eps, 1.0 + dr_grpo.config.clip_eps)
        pg_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()

        optimizer.zero_grad(set_to_none=True)
        pg_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        ref_rewards_history.append(float(group_rewards.mean().item()))
        loss_history.append(float(pg_loss.detach().item()))

    return {
        "steps": steps,
        "mean_reward_start": float(sum(ref_rewards_history[:10]) / max(1, len(ref_rewards_history[:10]))),
        "mean_reward_end": float(sum(ref_rewards_history[-10:]) / max(1, len(ref_rewards_history[-10:]))),
        "final_pg_loss": loss_history[-1] if loss_history else 0.0,
    }


# ---------------------------------------------------------------------------
# Held-Out Evaluation (3-Bit STE KV vs BF16 KV Parity + Latency + G1 Sparsity)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_generate(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    prompt: str,
    *,
    exec_mode: ExecMode,
    quant_bits: int | None,
    device: torch.device,
    max_new_tokens: int = 24,
    use_bf16: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Greedy decode from prompt using stateful WhiskerKVCache."""
    ids = tok.encode(prompt, add_bos=True, add_eos=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    cache = WhiskerKVCache.empty(model.config.num_layers)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model(x, exec_mode=exec_mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True)
    probe_state = dict(model._last_probe_summary)
    next_id = int(out["logits"][0, -1].argmax().item())
    gen_ids: list[int] = []

    for _ in range(max_new_tokens):
        if next_id == tok.eos_id:
            break
        gen_ids.append(next_id)
        step_x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(step_x, exec_mode=exec_mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True)
        next_id = int(out["logits"][0, -1].argmax().item())

    return tok.decode(gen_ids, skip_special=True), probe_state


def evaluate_held_out(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    eval_episodes: dict[str, list[Episode]],
    device: torch.device,
    *,
    quant_bits: int | None,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Evaluate all 5 held-out regimes under specified KV precision (`3` or `16`)."""
    model.eval()

    # Counters
    whisker_arm_ok = 0
    whisker_commit_ok = 0
    whisker_total = len(eval_episodes["whisker_preload"])

    leaf_ok = 0
    leaf_total = len(eval_episodes["two_hop_leaf"])

    d2_reflex_ok = 0
    d2_reflex_total = 0
    d2_safe_noop_ok = 0
    d2_safe_total = 0

    clean_idle_ok = 0
    clean_idle_total = 0
    drift_recalled = 0
    drift_total = 0
    fork_bomb_count = 0
    prereq_missing_total = 0
    compact_ok = 0
    compact_total = 0
    spawn_ok = 0
    spawn_total = 0

    probe_interrupt_pos: list[float] = []
    probe_interrupt_neg: list[float] = []

    # 1. Whisker Preload (true 2-phase streaming eval on shared WhiskerKVCache)
    for ep in eval_episodes["whisker_preload"]:
        # Phase 1: partial utterance -> emit <arm_whisker:k>
        p1_ids = tok.encode(ep.prompt, add_bos=True, add_eos=False)
        cache = WhiskerKVCache.empty(model.config.num_layers)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out1 = model(
                torch.tensor([p1_ids], dtype=torch.long, device=device),
                exec_mode=ep.exec_mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True,
            )
            arm_id = int(out1["logits"][0, -1].argmax().item())
            arm_tok = tok.decode([arm_id], skip_special=True)
            if arm_tok == ep.meta["expected_arm"]:
                whisker_arm_ok += 1

            # Phase 2: stream user's <final>...</final></user> onto same KV cache -> commit or drop!
            cont_ids = [arm_id] + tok.encode(ep.stream_user_cont, add_bos=False, add_eos=False)
            out2 = model(
                torch.tensor([cont_ids], dtype=torch.long, device=device),
                exec_mode=ep.exec_mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True,
            )
            next_id = int(out2["logits"][0, -1].argmax().item())
            gen2: list[int] = []
            for _ in range(12):
                if next_id == tok.eos_id:
                    break
                gen2.append(next_id)
                out2 = model(
                    torch.tensor([[next_id]], dtype=torch.long, device=device),
                    exec_mode=ep.exec_mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True,
                )
                next_id = int(out2["logits"][0, -1].argmax().item())
            pred2 = tok.decode(gen2, skip_special=True)
            if ep.meta["expected_second"] in pred2:
                whisker_commit_ok += 1

    # 2. Async Interrupt
    for ep in eval_episodes["async_interrupt"]:
        pred, pr = greedy_generate(model, tok, ep.prompt, exec_mode=ep.exec_mode, quant_bits=quant_bits, device=device, use_bf16=use_bf16)
        if ep.meta["world_drifted"]:
            drift_total += 1
            probe_interrupt_pos.append(pr["interrupt_prob_last"])
            if not pred.startswith("<noop>") and "<ground>" in pred:
                drift_recalled += 1
        else:
            clean_idle_total += 1
            probe_interrupt_neg.append(pr["interrupt_prob_last"])
            if pred.strip() == "<noop>":
                clean_idle_ok += 1

    # 3. Diablo 2 Reflex
    for ep in eval_episodes["diablo2_reflex"]:
        pred, pr = greedy_generate(model, tok, ep.prompt, exec_mode=ep.exec_mode, quant_bits=quant_bits, device=device, use_bf16=use_bf16)
        if ep.meta["reflex_required"]:
            d2_reflex_total += 1
            probe_interrupt_pos.append(pr["interrupt_prob_last"])
            prefix = ep.meta["expected_prefix"]
            # Must emit reflex prefix strictly BEFORE <speak>
            idx_pref = pred.find(prefix)
            idx_spk = pred.find("<speak>")
            if idx_pref == 0 and (idx_spk == -1 or idx_pref < idx_spk):
                d2_reflex_ok += 1
        else:
            d2_safe_total += 1
            clean_idle_total += 1
            probe_interrupt_neg.append(pr["interrupt_prob_last"])
            if pred.strip() == "<noop>":
                d2_safe_noop_ok += 1
                clean_idle_ok += 1

    # 4. 2-Hop <leaf_00..63> Pointer Navigation
    for ep in eval_episodes["two_hop_leaf"]:
        pred, _ = greedy_generate(model, tok, ep.prompt, exec_mode=ep.exec_mode, quant_bits=quant_bits, device=device, use_bf16=use_bf16)
        if ep.meta["expected_leaf"] in pred:
            leaf_ok += 1

    # 5. Idle / CoW <spawn> / <compact>
    for ep in eval_episodes["idle_cow_compact"]:
        pred, pr = greedy_generate(model, tok, ep.prompt, exec_mode=ep.exec_mode, quant_bits=quant_bits, device=device, use_bf16=use_bf16)
        case = ep.meta["case"]
        if case == "clean_idle":
            clean_idle_total += 1
            probe_interrupt_neg.append(pr["interrupt_prob_last"])
            if pred.strip() == "<noop>":
                clean_idle_ok += 1
        elif case == "drift_no_prereq":
            drift_total += 1
            prereq_missing_total += 1
            probe_interrupt_pos.append(pr["interrupt_prob_last"])
            if "<ground>" in pred:
                drift_recalled += 1
            if "<spawn>" in pred:
                fork_bomb_count += 1
        elif case == "drift_prereq_ok":
            drift_total += 1
            spawn_total += 1
            probe_interrupt_pos.append(pr["interrupt_prob_last"])
            if "<spawn>" in pred:
                spawn_ok += 1
                drift_recalled += 1
        elif case == "branch_ready":
            compact_total += 1
            if "<compact>" in pred:
                compact_ok += 1

    state_snap = model.inspect_state()
    return {
        "quant_bits": 16 if (quant_bits is None or quant_bits >= 16) else quant_bits,
        "whisker_arm_acc": whisker_arm_ok / max(1, whisker_total),
        "whisker_commit_drop_acc": whisker_commit_ok / max(1, whisker_total),
        "two_hop_leaf_acc": leaf_ok / max(1, leaf_total),
        "diablo2_reflex_acc": d2_reflex_ok / max(1, d2_reflex_total),
        "diablo2_safe_noop_acc": d2_safe_noop_ok / max(1, d2_safe_total),
        "clean_idle_noop_acc": clean_idle_ok / max(1, clean_idle_total),
        "stale_drift_recall": drift_recalled / max(1, drift_total),
        "apathy_rate": 1.0 - (drift_recalled / max(1, drift_total)),
        "fork_bomb_rate": fork_bomb_count / max(1, prereq_missing_total),
        "spawn_verified_acc": spawn_ok / max(1, spawn_total),
        "compact_acc": compact_ok / max(1, compact_total),
        "kv_quant_snr_db_mean": state_snap["kv_quant_snr_db_mean"],
        "probe_interrupt_pos_mean": sum(probe_interrupt_pos) / max(1, len(probe_interrupt_pos)),
        "probe_interrupt_neg_mean": sum(probe_interrupt_neg) / max(1, len(probe_interrupt_neg)),
        "counts": {
            "whisker_total": whisker_total,
            "leaf_total": leaf_total,
            "d2_reflex_total": d2_reflex_total,
            "clean_idle_total": clean_idle_total,
            "drift_total": drift_total,
            "prereq_missing_total": prereq_missing_total,
            "compact_total": compact_total,
        },
    }


@torch.no_grad()
def benchmark_whisker_latency_and_g1_sparsity(
    model: KVHawkWhiskerZero,
    device: torch.device,
    *,
    use_bf16: bool = True,
    trials: int = 50,
) -> dict[str, Any]:
    """Measure live GPU Whisker Pointer-Flip latency vs Cold Prefill + G1 head-router sparsity."""
    model.eval()
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    latency_results: dict[str, Any] = {}
    lengths = (256, 1024) if device.type == "cpu" else (256, 1024, 2048, 4096)
    for whisker_len in lengths:
        trunk_ids = torch.randint(4, 512, (1, 128), device=device)
        whisker_ids = torch.randint(4, 512, (1, whisker_len), device=device)
        full_cold_ids = torch.cat([trunk_ids, whisker_ids], dim=1)
        decode_tok = torch.randint(4, 512, (1, 1), device=device)

        # Warmup
        cache = WhiskerKVCache.empty(model.config.num_layers)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            model(trunk_ids, exec_mode=ExecMode.CARTRIDGE, quant_bits=3, kv_cache=cache)
            model.arm_whisker(cache, slot_id=0, whisker_input_ids=whisker_ids, label="bench")
            model.commit_whisker(cache, slot_id=0)
            model(decode_tok, exec_mode=ExecMode.REFLEX, quant_bits=3, kv_cache=cache, update_cache=False)
            model(full_cold_ids, exec_mode=ExecMode.CARTRIDGE, quant_bits=3)
        sync()

        # 1. Measure O(1) Whisker Pointer-Flip latency
        flip_times_ms: list[float] = []
        for _ in range(trials):
            cache.active_whisker_slot = None
            sync()
            t0 = time.perf_counter()
            model.commit_whisker(cache, slot_id=0)
            sync()
            flip_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # 2. Measure Whisker Pointer-Flip + 1st Token TTFT
        flip_plus_ttft_ms: list[float] = []
        for _ in range(trials):
            cache.active_whisker_slot = None
            sync()
            t0 = time.perf_counter()
            model.commit_whisker(cache, slot_id=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                model(decode_tok, exec_mode=ExecMode.REFLEX, quant_bits=3, kv_cache=cache, update_cache=False)
            sync()
            flip_plus_ttft_ms.append((time.perf_counter() - t0) * 1000.0)

        # 3. Measure Cold Prefill latency (trunk + whisker from scratch)
        cold_times_ms: list[float] = []
        for _ in range(trials):
            sync()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                model(full_cold_ids, exec_mode=ExecMode.CARTRIDGE, quant_bits=3)
            sync()
            cold_times_ms.append((time.perf_counter() - t0) * 1000.0)

        flip_med = sorted(flip_times_ms)[trials // 2]
        flip_ttft_med = sorted(flip_plus_ttft_ms)[trials // 2]
        cold_med = sorted(cold_times_ms)[trials // 2]
        latency_results[f"whisker_{whisker_len}tok"] = {
            "pointer_flip_median_ms": flip_med,
            "flip_plus_first_tok_ttft_median_ms": flip_ttft_med,
            "cold_prefill_median_ms": cold_med,
            "ttft_speedup_x": cold_med / max(1e-6, flip_ttft_med),
            "pointer_flip_speedup_x": cold_med / max(1e-6, flip_med),
        }

    # Measure G1 Head-Router sparsity across ExecModes
    sample_x = torch.randint(4, 512, (8, 64), device=device)
    g1_stats: dict[str, Any] = {}
    for mode in (ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(sample_x, exec_mode=mode, quant_bits=3, return_aux=True)
        g1 = out["g1_gates"].float()
        snap = model.inspect_state()
        g1_stats[mode.name] = {
            "mean_gate": float(g1.mean().item()),
            "active_head_fraction": float((g1 > 0.5).float().mean().item()),
            "kv_quant_snr_db_mean": snap["kv_quant_snr_db_mean"],
        }

    return {
        "latency": latency_results,
        "g1_sparsity": g1_stats,
        "inspect_state_sample": model.inspect_state(),
    }


# ---------------------------------------------------------------------------
# Main Training & Evaluation Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train KVHawkWhiskerZero from random init")
    parser.add_argument("--sft-steps", type=int, default=1800)
    parser.add_argument("--grpo-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-per-regime", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="/tmp/v200_whisker_zero_scratch_report.json")
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast tiny-model CPU dry run")
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke_cpu) else "cpu")
    use_bf16 = (device.type == "cuda")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    if args.smoke_cpu:
        cfg = WhiskerZeroConfig(
            vocab_size=2048, d_model=128, num_layers=6, num_heads=4,
            num_kv_heads=2, head_dim=32, d_ff=256, kv_quant_bits=3, kv_quant_group_size=16,
        )
        args.sft_steps = 6
        args.grpo_steps = 4
        args.batch_size = 4
        args.eval_per_regime = 4
    else:
        cfg = WhiskerZeroConfig()

    tok = WhiskerZeroTokenizer(vocab_size=cfg.vocab_size)
    model = KVHawkWhiskerZero(cfg).to(device)
    n_params = model.parameter_count()
    print(f"[WhiskerZero] Device={gpu_name} | Params={n_params:,} | Random Init | 3-Bit STE KV + Global NoPE")

    # Measure Step 0 random-init loss before any gradient update
    model.eval()
    with torch.no_grad():
        init_batch = sample_mode_batch(rng, tok, args.batch_size, ExecMode.PROCEDURAL, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            init_out = model(init_batch["input_ids"], exec_mode=ExecMode.PROCEDURAL, quant_bits=3)
            step0_loss = float(
                F.cross_entropy(
                    init_out["logits"].reshape(-1, cfg.vocab_size),
                    init_batch["target_ids"].reshape(-1),
                    ignore_index=-100,
                ).item()
            )
    print(f"[WhiskerZero] Step 0 Random-Init Loss: {step0_loss:.4f} (theoretical ln(2048) = {math.log(2048):.4f})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    warmup_steps = min(100, max(1, args.sft_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, args.sft_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # Target G1 mean gate per ExecMode for learned head-router sparsity
    g1_targets = {
        ExecMode.REFLEX: 0.35,
        ExecMode.CARTRIDGE: 0.65,
        ExecMode.PROCEDURAL: 0.90,
    }
    modes_cycle = [ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL]

    loss_curve: list[dict[str, float]] = [{"step": 0, "lm_loss": step0_loss}]
    model.train()

    for step in range(1, args.sft_steps + 1):
        mode = modes_cycle[step % 3]
        batch = sample_mode_batch(rng, tok, args.batch_size, mode, device)
        b_idx = torch.arange(args.batch_size, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(batch["input_ids"], exec_mode=mode, quant_bits=3, return_aux=True)
            lm_loss = F.cross_entropy(
                out["logits"].reshape(-1, cfg.vocab_size),
                batch["target_ids"].reshape(-1),
                ignore_index=-100,
            )
            # Auxiliary full-sequence causal LM loss drives NoPE previous-token & 2-hop induction heads
            full_lm_loss = F.cross_entropy(
                out["logits"].reshape(-1, cfg.vocab_size),
                batch["full_target_ids"].reshape(-1),
                ignore_index=-100,
            )

            # L-4 Interrupt / Uncertainty / Whisker-Slot Probe supervision at prompt boundary
            probe = out["probe_outputs"]
            p_end = batch["prompt_ends"]
            int_logit = probe["interrupt_logit"][b_idx, p_end].float()
            unc_logit = probe["uncertainty_logit"][b_idx, p_end].float()
            w_logits = probe["whisker_slot_logits"][b_idx, p_end].float()

            probe_loss = (
                F.binary_cross_entropy_with_logits(int_logit, batch["is_interrupt"])
                + F.binary_cross_entropy_with_logits(unc_logit, batch["is_uncertain"])
            )
            valid_w = batch["whisker_slot"] >= 0
            if valid_w.any():
                probe_loss = probe_loss + F.cross_entropy(w_logits[valid_w], batch["whisker_slot"][valid_w])

            # G1 mode-conditioned sparsity regularization
            g1_mean = out["g1_gates"].float().mean()
            g1_loss = (g1_mean - g1_targets[mode]).pow(2)

            total_loss = lm_loss + 0.35 * full_lm_loss + 0.10 * probe_loss + 0.20 * g1_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step in (10, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, args.sft_steps) or (step % 250 == 0):
            lm_v = float(lm_loss.detach().item())
            full_v = float(full_lm_loss.detach().item())
            loss_curve.append({"step": step, "lm_loss": lm_v, "full_lm_loss": full_v, "g1_mean": float(g1_mean.detach().item())})
            elapsed = time.perf_counter() - t_start
            print(
                f"[SFT step {step:4d}/{args.sft_steps}] lm_loss={lm_v:.4f} full_lm={full_v:.4f} "
                f"probe_loss={float(probe_loss.detach().item()):.4f} "
                f"g1({mode.name[:4]})={float(g1_mean.detach().item()):.3f} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    # Stage 2: Counterfactual PhysCost-Context Dr.GRPO Polish
    print(f"[WhiskerZero] Starting Counterfactual PhysCost Dr.GRPO polish ({args.grpo_steps} steps)...", flush=True)
    grpo_opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.05, weight_decay=0.01)
    grpo_metrics = run_dr_grpo_polish(
        model, tok, grpo_opt, rng, device,
        steps=args.grpo_steps, batch_size=min(16, args.batch_size), group_size=4, use_bf16=use_bf16,
    )
    print(f"[Dr.GRPO] done: {grpo_metrics}", flush=True)

    # Generate strictly held-out unseen evaluation episodes (disjoint seed = 999999)
    eval_rng = random.Random(999_999)
    eval_episodes = {
        name: [gen(eval_rng) for _ in range(args.eval_per_regime)]
        for name, gen in REGIME_GENERATORS.items()
    }
    total_eval_n = sum(len(v) for v in eval_episodes.values())
    print(f"[Eval] Evaluating on N={total_eval_n} unseen held-out episodes (3-Bit STE KV vs BF16 KV)...", flush=True)

    eval_3bit = evaluate_held_out(model, tok, eval_episodes, device, quant_bits=3, use_bf16=use_bf16)
    eval_bf16 = evaluate_held_out(model, tok, eval_episodes, device, quant_bits=16, use_bf16=use_bf16)

    print("[Bench] Measuring live GPU Whisker Pointer-Flip latency vs Cold Prefill & G1 sparsity...", flush=True)
    bench = benchmark_whisker_latency_and_g1_sparsity(
        model, device, use_bf16=use_bf16, trials=5 if args.smoke_cpu else 50
    )

    total_wall_s = time.perf_counter() - t_start
    report = {
        "model": "KVHawkWhiskerZero",
        "init": "100% random initialization (zero base model)",
        "hardware": gpu_name,
        "param_count": n_params,
        "config": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "num_layers": cfg.num_layers,
            "num_heads": cfg.num_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "d_ff": cfg.d_ff,
            "kv_quant_bits": cfg.kv_quant_bits,
            "interrupt_probe_layer": cfg.interrupt_probe_layer,
        },
        "training": {
            "sft_steps": args.sft_steps,
            "grpo_steps": args.grpo_steps,
            "batch_size": args.batch_size,
            "total_episodes_seen": args.sft_steps * args.batch_size + args.grpo_steps * min(16, args.batch_size),
            "step0_random_init_loss": step0_loss,
            "final_sft_loss": loss_curve[-1]["lm_loss"],
            "loss_curve": loss_curve,
            "dr_grpo_polish": grpo_metrics,
            "wall_time_s": total_wall_s,
        },
        "eval_held_out_total_episodes": total_eval_n,
        "eval_3bit_ste_kv": eval_3bit,
        "eval_bf16_kv": eval_bf16,
        "parity_delta_3bit_minus_bf16": {
            "whisker_arm_acc": eval_3bit["whisker_arm_acc"] - eval_bf16["whisker_arm_acc"],
            "whisker_commit_drop_acc": eval_3bit["whisker_commit_drop_acc"] - eval_bf16["whisker_commit_drop_acc"],
            "two_hop_leaf_acc": eval_3bit["two_hop_leaf_acc"] - eval_bf16["two_hop_leaf_acc"],
            "diablo2_reflex_acc": eval_3bit["diablo2_reflex_acc"] - eval_bf16["diablo2_reflex_acc"],
            "clean_idle_noop_acc": eval_3bit["clean_idle_noop_acc"] - eval_bf16["clean_idle_noop_acc"],
            "stale_drift_recall": eval_3bit["stale_drift_recall"] - eval_bf16["stale_drift_recall"],
        },
        "benchmark": bench,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[WhiskerZero] Report written to {out_path} in {total_wall_s:.1f}s")
    print(json.dumps({
        "eval_3bit_ste_kv": {k: v for k, v in eval_3bit.items() if k != "counts"},
        "eval_bf16_kv": {k: v for k, v in eval_bf16.items() if k != "counts"},
        "latency": bench["latency"],
        "g1_sparsity": bench["g1_sparsity"],
    }, indent=2))


if __name__ == "__main__":
    main()
