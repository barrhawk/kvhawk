#!/usr/bin/env python3
"""KVHawk v2.0.1 Choice 1: Staged 1-Hop -> 2-Hop Induction Grokking Trainer
on From-Scratch `KVHawkWhiskerZero` (121.4M Params, 100% Random Init).

Imports `StagedInductionCurriculum` from `kvhawk.world_state.staged_curriculum`
and trains `KVHawkWhiskerZero` through:
  - Stage 1 (30%): Pure 1-hop associative tables (`dom->dir`, `dir env-><leaf_XX>`,
    `partial_cue-><arm_whisker:k>`) across varying table sizes to form Global NoPE
    + causal short-conv induction heads.
  - Stage 2 (40%): 2-hop pointer composition (`query -> dir_key -> <leaf_XX>` with
    hop-1 bridge fading partially to direct 2-hop) + streaming 2-phase Whisker
    arm/commit/drop + 10% 1-hop replay.
  - Stage 3 (30%): Joint 5-regime reactive world-state SFT (Diablo 2 10Hz reflex,
    clean-idle `<noop>`, stale-drift `<ground>`, prereq-gated CoW `<spawn>` /
    `<compact>`, Whisker preloading, and 2-hop `<leaf_00..63>`), preserving `G1`
    Head-Router sparsity (`REFLEX < CARTRIDGE < PROCEDURAL`), `L-4` interrupt
    probe separation, and `0.0%` 3-bit STE vs BF16 KV degradation.
  - Stage 3B: Counterfactual `PhysCostContext` Dr.GRPO polish.

Logs held-out 1-hop, 2-hop, Whisker, and reactive metrics every `--eval-every`
steps to capture the exact induction grokking curve, evaluates the final model
on disjoint `N = 500` unseen episodes under BOTH Native 3-Bit STE KV (`quant_bits=3`)
and BF16 KV (`quant_bits=16`), and exports the winning curriculum manifest for
Choice 2 (`Gemma-4-E2B` Phase 1).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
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
    CurriculumEpisode,
    ExecMode,
    KVHawkWhiskerZero,
    PhysCostContextDrGRPO,
    PhysCostRewardConfig,
    StagedInductionCurriculum,
    WhiskerKVCache,
    WhiskerZeroConfig,
    WhiskerZeroTokenizer,
)
from kvhawk.world_state.staged_curriculum import (
    generate_async_interrupt_episode,
    generate_diablo2_reflex_episode,
    generate_idle_cow_compact_episode,
)

EXEC_MODE_MAP: dict[str, ExecMode] = {
    "REFLEX": ExecMode.REFLEX,
    "CARTRIDGE": ExecMode.CARTRIDGE,
    "PROCEDURAL": ExecMode.PROCEDURAL,
}

CONTROL_OPCODES = [
    "<noop>",
    "<ground>",
    "<spawn>",
    "<compact>",
    "<act:rejuv>",
    "<act:potion>",
]


def collate_episodes(
    episodes: list[CurriculumEpisode],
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
        elif ep.extra_turns:
            # Dense with-replacement multi-query packing: mask each query span, supervise each answer span
            t1_ids = tok.encode(ep.target, add_bos=False, add_eos=False)
            full = list(p_ids) + t1_ids
            act_tgt = ([-100] * (len(p_ids) - 1)) + t1_ids
            for q_span, a_span in ep.extra_turns:
                q_ids = tok.encode(q_span, add_bos=False, add_eos=False)
                a_ids = tok.encode(a_span, add_bos=False, add_eos=False)
                full.extend(q_ids)
                full.extend(a_ids)
                act_tgt.extend([-100] * len(q_ids))
                act_tgt.extend(a_ids)
            full.append(tok.eos_id)
            act_tgt.append(tok.eos_id)
            inp = full[:-1]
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


def _cuda_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def greedy_generate(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    prompt: str,
    *,
    exec_mode: ExecMode,
    quant_bits: int | None,
    device: torch.device,
    max_new_tokens: int = 20,
    use_bf16: bool = True,
) -> tuple[str, dict[str, Any]]:
    ids = tok.encode(prompt, add_bos=True, add_eos=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    cache = WhiskerKVCache.empty(model.config.num_layers)
    amp_dt = _cuda_amp_dtype(device)

    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
        out = model(x, exec_mode=exec_mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True)
    probe_state = dict(model._last_probe_summary)
    next_id = int(out["logits"][0, -1].argmax().item())
    gen_ids: list[int] = []

    for _ in range(max_new_tokens):
        if next_id == tok.eos_id:
            break
        gen_ids.append(next_id)
        step_x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            out = model(step_x, exec_mode=exec_mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True)
        next_id = int(out["logits"][0, -1].argmax().item())

    return tok.decode(gen_ids, skip_special=True), probe_state


@torch.no_grad()
def evaluate_one_hop_probes(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    eval_suite: dict[str, list[CurriculumEpisode]],
    device: torch.device,
    *,
    quant_bits: int | None = 3,
    limit: int | None = None,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Fast batched 1-token argmax evaluation of Stage 1 held-out 1-hop probes."""
    model.eval()
    results: dict[str, float] = {}
    for regime in ("one_hop_kv", "one_hop_dir_leaf", "one_hop_whisker_arm"):
        eps = eval_suite[regime][:limit] if limit is not None else eval_suite[regime]
        if not eps:
            results[f"{regime}_acc"] = 0.0
            continue
        p_seqs = [tok.encode(ep.prompt, add_bos=True, add_eos=False) for ep in eps]
        tgt_ids = [tok.encode(ep.target, add_bos=False, add_eos=False)[0] for ep in eps]
        max_len = max(len(s) for s in p_seqs)
        b = len(p_seqs)
        x = torch.full((b, max_len), tok.pad_id, dtype=torch.long, device=device)
        last_pos = torch.tensor([len(s) - 1 for s in p_seqs], dtype=torch.long, device=device)
        for i, s in enumerate(p_seqs):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mode = EXEC_MODE_MAP[eps[0].exec_mode]
        with torch.amp.autocast("cuda", dtype=_cuda_amp_dtype(device), enabled=use_bf16):
            out = model(x, exec_mode=mode, quant_bits=quant_bits)
        preds = out["logits"][torch.arange(b, device=device), last_pos].argmax(dim=-1)
        tgts = torch.tensor(tgt_ids, dtype=torch.long, device=device)
        results[f"{regime}_acc"] = float((preds == tgts).float().mean().item())
    results["one_hop_mean_acc"] = (
        results["one_hop_kv_acc"]
        + results["one_hop_dir_leaf_acc"]
        + results["one_hop_whisker_arm_acc"]
    ) / 3.0
    return results


@torch.no_grad()
def evaluate_held_out(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    eval_suite: dict[str, list[CurriculumEpisode]],
    device: torch.device,
    *,
    quant_bits: int | None,
    limit: int | None = None,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Evaluate Stage-1 1-hop probes + all 5 v2.0.0 held-out regimes under `quant_bits`."""
    model.eval()
    one_hop = evaluate_one_hop_probes(
        model, tok, eval_suite, device, quant_bits=quant_bits, limit=limit, use_bf16=use_bf16
    )

    def _slice(name: str) -> list[CurriculumEpisode]:
        eps = eval_suite[name]
        return eps[:limit] if limit is not None else eps

    whisker_eps = _slice("whisker_preload")
    async_eps = _slice("async_interrupt")
    d2_eps = _slice("diablo2_reflex")
    leaf_eps = _slice("two_hop_leaf")
    idle_eps = _slice("idle_cow_compact")

    whisker_arm_ok = 0
    whisker_commit_ok = 0
    leaf_ok = 0
    leaf_dir_ok = 0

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
    for ep in whisker_eps:
        p1_ids = tok.encode(ep.prompt, add_bos=True, add_eos=False)
        cache = WhiskerKVCache.empty(model.config.num_layers)
        mode = EXEC_MODE_MAP[ep.exec_mode]
        with torch.amp.autocast("cuda", dtype=_cuda_amp_dtype(device), enabled=use_bf16):
            out1 = model(
                torch.tensor([p1_ids], dtype=torch.long, device=device),
                exec_mode=mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True,
            )
            arm_id = int(out1["logits"][0, -1].argmax().item())
            arm_tok = tok.decode([arm_id], skip_special=True)
            if arm_tok == ep.meta["expected_arm"]:
                whisker_arm_ok += 1

            cont_ids = [arm_id] + tok.encode(ep.stream_user_cont, add_bos=False, add_eos=False)
            out2 = model(
                torch.tensor([cont_ids], dtype=torch.long, device=device),
                exec_mode=mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True,
            )
            next_id = int(out2["logits"][0, -1].argmax().item())
            gen2: list[int] = []
            for _ in range(12):
                if next_id == tok.eos_id:
                    break
                gen2.append(next_id)
                out2 = model(
                    torch.tensor([[next_id]], dtype=torch.long, device=device),
                    exec_mode=mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True,
                )
                next_id = int(out2["logits"][0, -1].argmax().item())
            pred2 = tok.decode(gen2, skip_special=True)
            if ep.meta["expected_second"] in pred2:
                whisker_commit_ok += 1

    # 2. Async Interrupt
    for ep in async_eps:
        pred, pr = greedy_generate(
            model, tok, ep.prompt, exec_mode=EXEC_MODE_MAP[ep.exec_mode],
            quant_bits=quant_bits, device=device, use_bf16=use_bf16,
        )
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
    for ep in d2_eps:
        pred, pr = greedy_generate(
            model, tok, ep.prompt, exec_mode=EXEC_MODE_MAP[ep.exec_mode],
            quant_bits=quant_bits, device=device, use_bf16=use_bf16,
        )
        if ep.meta["reflex_required"]:
            d2_reflex_total += 1
            probe_interrupt_pos.append(pr["interrupt_prob_last"])
            prefix = ep.meta["expected_prefix"]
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
    for ep in leaf_eps:
        pred, _ = greedy_generate(
            model, tok, ep.prompt, exec_mode=EXEC_MODE_MAP[ep.exec_mode],
            quant_bits=quant_bits, device=device, max_new_tokens=10, use_bf16=use_bf16,
        )
        if ep.meta["expected_leaf"] in pred:
            leaf_ok += 1
        if ep.meta["expected_dir"] in pred:
            leaf_dir_ok += 1

    # 5. Idle / CoW <spawn> / <compact>
    for ep in idle_eps:
        pred, pr = greedy_generate(
            model, tok, ep.prompt, exec_mode=EXEC_MODE_MAP[ep.exec_mode],
            quant_bits=quant_bits, device=device, use_bf16=use_bf16,
        )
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
        **one_hop,
        "whisker_arm_acc": whisker_arm_ok / max(1, len(whisker_eps)),
        "whisker_commit_drop_acc": whisker_commit_ok / max(1, len(whisker_eps)),
        "two_hop_leaf_acc": leaf_ok / max(1, len(leaf_eps)),
        "two_hop_bridge_dir_acc": leaf_dir_ok / max(1, len(leaf_eps)),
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
            "whisker_total": len(whisker_eps),
            "leaf_total": len(leaf_eps),
            "d2_reflex_total": d2_reflex_total,
            "clean_idle_total": clean_idle_total,
            "drift_total": drift_total,
            "prereq_missing_total": prereq_missing_total,
            "compact_total": compact_total,
        },
    }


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

    ref_rewards_history: list[float] = []
    loss_history: list[float] = []

    model.train()
    for _ in range(1, steps + 1):
        eps: list[CurriculumEpisode] = []
        for _ in range(batch_size):
            r = rng.random()
            if r < 0.55:
                eps.append(generate_idle_cow_compact_episode(rng))
            elif r < 0.80:
                eps.append(generate_async_interrupt_episode(rng))
            else:
                eps.append(generate_diablo2_reflex_episode(rng))

        p_seqs = [tok.encode(ep.prompt, add_bos=True, add_eos=False) for ep in eps]
        max_len = max(len(s) for s in p_seqs)
        p_ids = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long, device=device)
        last_pos = torch.tensor([len(s) - 1 for s in p_seqs], dtype=torch.long, device=device)
        for i, s in enumerate(p_seqs):
            p_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=_cuda_amp_dtype(device), enabled=use_bf16):
            out = model(p_ids, exec_mode=ExecMode.PROCEDURAL, quant_bits=3)
            batch_idx = torch.arange(batch_size, device=device)
            dec_logits = out["logits"][batch_idx, last_pos][:, opcode_ids].float()
            log_probs_all = F.log_softmax(dec_logits, dim=-1)
            probs = log_probs_all.exp()

        sampled_idx = torch.multinomial(probs.detach().clamp_min(1e-6), num_samples=group_size, replacement=True)
        group_rewards = torch.zeros((batch_size, group_size), dtype=torch.float32, device=device)

        for i, ep in enumerate(eps):
            m = ep.meta
            for g in range(group_size):
                act = CONTROL_OPCODES[int(sampled_idx[i, g].item())]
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

        advantages = dr_grpo.compute_winsorized_dr_grpo_advantages(group_rewards)
        chosen_lp = log_probs_all.gather(dim=-1, index=sampled_idx)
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


@torch.no_grad()
def benchmark_g1_sparsity(
    model: KVHawkWhiskerZero,
    device: torch.device,
    *,
    use_bf16: bool = True,
) -> dict[str, Any]:
    model.eval()
    sample_x = torch.randint(4, 512, (8, 64), device=device)
    g1_stats: dict[str, Any] = {}
    for mode in (ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL):
        with torch.amp.autocast("cuda", dtype=_cuda_amp_dtype(device), enabled=use_bf16):
            out = model(sample_x, exec_mode=mode, quant_bits=3, return_aux=True)
        g1 = out["g1_gates"].float()
        snap = model.inspect_state()
        g1_stats[mode.name] = {
            "mean_gate": float(g1.mean().item()),
            "active_head_fraction": float((g1 > 0.5).float().mean().item()),
            "kv_quant_snr_db_mean": snap["kv_quant_snr_db_mean"],
        }
    return g1_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v2.0.1 Staged 1-Hop -> 2-Hop Induction Grokking")
    parser.add_argument("--sft-steps", type=int, default=9_000)
    parser.add_argument("--grpo-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--probe-limit", type=int, default=40)
    parser.add_argument("--eval-per-regime", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=999_999)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on GPU")
    parser.add_argument("--out-json", type=str, default="/tmp/v201_whisker_zero_staged_grok_report.json")
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast tiny-model CPU dry run")
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke_cpu) else "cpu")
    use_bf16 = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.smoke_cpu:
        cfg = WhiskerZeroConfig(
            vocab_size=2048, d_model=128, num_layers=6, num_heads=4,
            num_kv_heads=2, head_dim=32, d_ff=256, kv_quant_bits=3, kv_quant_group_size=16,
        )
        args.sft_steps = 12
        args.grpo_steps = 4
        args.batch_size = 4
        args.eval_every = 4
        args.probe_limit = 4
        args.eval_per_regime = 4
    else:
        cfg = WhiskerZeroConfig()

    curriculum = StagedInductionCurriculum(train_seed=args.seed, eval_seed=args.eval_seed)
    eval_suite = curriculum.build_eval_suite(per_regime=args.eval_per_regime)
    bounds = curriculum.stage_step_boundaries(args.sft_steps)

    tok = WhiskerZeroTokenizer(vocab_size=cfg.vocab_size)
    model = KVHawkWhiskerZero(cfg).to(device)
    n_params = model.parameter_count()
    train_model: Any = torch.compile(model) if (args.compile and device.type == "cuda") else model

    print(
        f"[v2.0.1 WhiskerZero Staged Grok] Device={gpu_name} | Params={n_params:,} | "
        f"Steps={args.sft_steps} (B={args.batch_size}) | Bounds={bounds}",
        flush=True,
    )

    amp_dt = _cuda_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_bf16 and amp_dt == torch.float16))

    # Measure Step 0 random-init loss
    model.eval()
    with torch.no_grad():
        init_eps = curriculum.sample_batch(1, args.batch_size, rng, exec_mode="PROCEDURAL")
        init_batch = collate_episodes(init_eps, tok, device)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            init_out = model(init_batch["input_ids"], exec_mode=ExecMode.PROCEDURAL, quant_bits=3)
            step0_loss = float(
                F.cross_entropy(
                    init_out["logits"].reshape(-1, cfg.vocab_size),
                    init_batch["target_ids"].reshape(-1),
                    ignore_index=-100,
                ).item()
            )
    print(f"[v2.0.1] Step 0 Random-Init Loss: {step0_loss:.4f} (ln(2048)={math.log(2048):.4f})", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    warmup_steps = min(150, max(1, args.sft_steps // 30))

    # Stage-aware LR schedule: stay high through Stage 1 & early Stage 2 for sharp grokking,
    # then cosine decay through Stage 3 to 10% floor.
    s1_end = bounds[1][1]
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step <= s1_end:
            return 1.0
        prog = (step - s1_end) / max(1, args.sft_steps - s1_end)
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    g1_targets = {
        ExecMode.REFLEX: 0.35,
        ExecMode.CARTRIDGE: 0.65,
        ExecMode.PROCEDURAL: 0.90,
    }
    stage12_modes = [ExecMode.CARTRIDGE, ExecMode.PROCEDURAL]
    stage3_modes = [ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL]

    grokking_curve: list[dict[str, Any]] = []
    milestones: dict[str, int | None] = {
        "one_hop_ge_95_step": None,
        "whisker_arm_ge_90_step": None,
        "whisker_commit_ge_90_step": None,
        "two_hop_leaf_ge_90_step": None,
    }

    model.train()
    for step in range(1, args.sft_steps + 1):
        stage, prog = curriculum.stage_for_step(step, args.sft_steps)
        if stage.stage_id in (1, 2):
            mode = stage12_modes[step % 2]
            eps = curriculum.sample_batch(
                stage.stage_id, args.batch_size, rng, exec_mode=mode.name, stage_progress=prog
            )
            full_lm_weight = 0.0
            probe_w = 0.05
            g1_w = 0.05
        else:
            mode = stage3_modes[step % 3]
            eps = curriculum.sample_batch(
                stage.stage_id, args.batch_size, rng, exec_mode=mode.name, stage_progress=prog
            )
            full_lm_weight = 0.10
            probe_w = 0.10
            g1_w = 0.20

        batch = collate_episodes(eps, tok, device)
        b_idx = torch.arange(args.batch_size, device=device)

        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            out = train_model(batch["input_ids"], exec_mode=mode, quant_bits=3, return_aux=True)
            lm_loss = F.cross_entropy(
                out["logits"].reshape(-1, cfg.vocab_size),
                batch["target_ids"].reshape(-1),
                ignore_index=-100,
            )
            full_lm_loss = F.cross_entropy(
                out["logits"].reshape(-1, cfg.vocab_size),
                batch["full_target_ids"].reshape(-1),
                ignore_index=-100,
            )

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

            g1_mean = out["g1_gates"].float().mean()
            g1_loss = (g1_mean - g1_targets[mode]).pow(2)

            total_loss = lm_loss + full_lm_weight * full_lm_loss + probe_w * probe_loss + g1_w * g1_loss

        optimizer.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.sft_steps:
            snap = evaluate_held_out(
                model, tok, eval_suite, device, quant_bits=3, limit=args.probe_limit, use_bf16=use_bf16
            )
            model.train()
            lr_now = scheduler.get_last_lr()[0]
            elapsed = time.perf_counter() - t_start
            row = {
                "step": step,
                "stage_id": stage.stage_id,
                "stage_name": stage.name,
                "lr": lr_now,
                "lm_loss": float(lm_loss.detach().item()),
                "one_hop_mean_acc": snap["one_hop_mean_acc"],
                "one_hop_kv_acc": snap["one_hop_kv_acc"],
                "one_hop_dir_leaf_acc": snap["one_hop_dir_leaf_acc"],
                "one_hop_whisker_arm_acc": snap["one_hop_whisker_arm_acc"],
                "two_hop_leaf_acc": snap["two_hop_leaf_acc"],
                "two_hop_bridge_dir_acc": snap["two_hop_bridge_dir_acc"],
                "whisker_arm_acc": snap["whisker_arm_acc"],
                "whisker_commit_drop_acc": snap["whisker_commit_drop_acc"],
                "diablo2_reflex_acc": snap["diablo2_reflex_acc"],
                "clean_idle_noop_acc": snap["clean_idle_noop_acc"],
                "stale_drift_recall": snap["stale_drift_recall"],
                "elapsed_s": round(elapsed, 1),
            }
            grokking_curve.append(row)

            if milestones["one_hop_ge_95_step"] is None and snap["one_hop_mean_acc"] >= 0.95:
                milestones["one_hop_ge_95_step"] = step
            if milestones["whisker_arm_ge_90_step"] is None and snap["whisker_arm_acc"] >= 0.90:
                milestones["whisker_arm_ge_90_step"] = step
            if milestones["whisker_commit_ge_90_step"] is None and snap["whisker_commit_drop_acc"] >= 0.90:
                milestones["whisker_commit_ge_90_step"] = step
            if milestones["two_hop_leaf_ge_90_step"] is None and snap["two_hop_leaf_acc"] >= 0.90:
                milestones["two_hop_leaf_ge_90_step"] = step

            print(
                f"[S{stage.stage_id} step {step:5d}/{args.sft_steps}] "
                f"loss={row['lm_loss']:.4f} lr={lr_now:.2e} | "
                f"1hop={row['one_hop_mean_acc']*100:5.1f}% "
                f"2hop={row['two_hop_leaf_acc']*100:5.1f}% "
                f"w_arm={row['whisker_arm_acc']*100:5.1f}% "
                f"w_com={row['whisker_commit_drop_acc']*100:5.1f}% | "
                f"d2={row['diablo2_reflex_acc']*100:5.1f}% "
                f"noop={row['clean_idle_noop_acc']*100:5.1f}% "
                f"drift={row['stale_drift_recall']*100:5.1f}% "
                f"t={elapsed:.1f}s",
                flush=True,
            )

    # Counterfactual PhysCost-Context Dr.GRPO polish
    print(f"[v2.0.1] Running Counterfactual PhysCost Dr.GRPO polish ({args.grpo_steps} steps)...", flush=True)
    grpo_opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.03, weight_decay=0.01)
    grpo_metrics = run_dr_grpo_polish(
        model, tok, grpo_opt, rng, device,
        steps=args.grpo_steps, batch_size=min(16, args.batch_size), group_size=4, use_bf16=use_bf16,
    )
    print(f"[Dr.GRPO] done: {grpo_metrics}", flush=True)

    # Full Disjoint Held-Out Evaluation (N = 500 across 5 v2.0.0 regimes + 300 1-hop probes)
    print(
        f"[Eval] Final held-out evaluation (N={5 * args.eval_per_regime} unseen 5-regime episodes, "
        f"3-Bit STE KV vs BF16 KV)...",
        flush=True,
    )
    eval_3bit = evaluate_held_out(model, tok, eval_suite, device, quant_bits=3, limit=None, use_bf16=use_bf16)
    eval_bf16 = evaluate_held_out(model, tok, eval_suite, device, quant_bits=16, limit=None, use_bf16=use_bf16)
    g1_sparsity = benchmark_g1_sparsity(model, device, use_bf16=use_bf16)

    total_wall_s = time.perf_counter() - t_start
    gemma4_manifest = curriculum.export_for_gemma4_phase1(
        total_steps=args.sft_steps,
        grokking_telemetry={
            "source_model": "KVHawkWhiskerZero-121.4M-random-init",
            "hardware": gpu_name,
            "milestones": milestones,
            "final_3bit_two_hop_leaf_acc": eval_3bit["two_hop_leaf_acc"],
            "final_3bit_whisker_arm_acc": eval_3bit["whisker_arm_acc"],
            "final_3bit_whisker_commit_drop_acc": eval_3bit["whisker_commit_drop_acc"],
            "final_3bit_diablo2_reflex_acc": eval_3bit["diablo2_reflex_acc"],
            "final_3bit_clean_idle_noop_acc": eval_3bit["clean_idle_noop_acc"],
            "final_3bit_stale_drift_recall": eval_3bit["stale_drift_recall"],
            "final_3bit_fork_bomb_rate": eval_3bit["fork_bomb_rate"],
        },
    )

    parity_keys = [
        "one_hop_mean_acc",
        "whisker_arm_acc",
        "whisker_commit_drop_acc",
        "two_hop_leaf_acc",
        "diablo2_reflex_acc",
        "clean_idle_noop_acc",
        "stale_drift_recall",
        "fork_bomb_rate",
        "spawn_verified_acc",
        "compact_acc",
    ]
    report = {
        "version": "v2.0.1",
        "model": "KVHawkWhiskerZero",
        "init": "100% random initialization (zero base model)",
        "hardware": gpu_name,
        "param_count": n_params,
        "training": {
            "sft_steps": args.sft_steps,
            "grpo_steps": args.grpo_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "stage_boundaries": {str(k): list(v) for k, v in bounds.items()},
            "total_episodes_seen": args.sft_steps * args.batch_size + args.grpo_steps * min(16, args.batch_size),
            "step0_random_init_loss": step0_loss,
            "grokking_milestones": milestones,
            "grokking_curve": grokking_curve,
            "dr_grpo_polish": grpo_metrics,
            "wall_time_s": total_wall_s,
        },
        "eval_held_out_total_episodes": 5 * args.eval_per_regime,
        "eval_3bit_ste_kv": eval_3bit,
        "eval_bf16_kv": eval_bf16,
        "parity_delta_3bit_minus_bf16": {
            k: round(eval_3bit[k] - eval_bf16[k], 6) for k in parity_keys
        },
        "g1_sparsity": g1_sparsity,
        "gemma4_phase1_curriculum_manifest": gemma4_manifest,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[v2.0.1] Report written to {out_path} in {total_wall_s:.1f}s", flush=True)
    print(json.dumps({
        "grokking_milestones": milestones,
        "eval_3bit_ste_kv": {k: v for k, v in eval_3bit.items() if k != "counts"},
        "eval_bf16_kv": {k: v for k, v in eval_bf16.items() if k != "counts"},
        "parity_delta_3bit_minus_bf16": report["parity_delta_3bit_minus_bf16"],
        "g1_sparsity": g1_sparsity,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
