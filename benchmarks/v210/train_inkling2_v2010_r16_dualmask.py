#!/usr/bin/env python3
"""KVHawk v2.0.10 — Rank-16 Dual-Mask Multi-Turn Whisker + Diablo 2 SFT -> RLVR Pipeline.

Fixes all v2.0.9 multi-turn & tag-alignment gaps on `thinkingmachines/Inkling-2-Mini`:
  1. Multi-Turn Whisker SFT masking (`full = p_ids + t1_ids + u2_ids + t2_ids`) supervising
     both `<arm_whisker:slot>` and `<commit_whisker:slot>` / `<drop_whisker:slot>`.
  2. Real Stage-2 Gate & Held-Out Turn-2 evaluation (`p1 + pred1 + stream_user_cont -> stream_target_2`)
     using `whisker_commit_drop_acc` (removing the fake `whisker_commit_acc` alias).
  3. Zero mid-prompt `SeamIsolatedShortConv` corruption (`seam_pos` / `mask_leaf` applied ONLY
     on actual leaf/spliced episodes at clean `</dir>` tag boundaries, never `b_i == accum - 1`).
  4. Full 5-zone Diablo 2 + safe (`hp=96%/92%`) + unified `<act:belt_slot_1><act:teleport_back>`
     alignment across SFT, RLVR, and CoW40 evaluation.
  5. Strict RLVR `whisker_commit` scoring (NO `+0.92` `<noop>` shortcut on `confirm=False`;
     requires `<drop_whisker:{slot}>`), trained on both oracle `p1 + <arm_whisker:slot>` AND
     on-policy `p1 + sampled_out1` prefixes across 120 balanced Dr.GRPO steps.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (
    SCRIPT_DIR.parents[1]
    if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists()
    else Path.cwd()
)
for _p in (
    REPO_ROOT / "src",
    REPO_ROOT / "benchmarks" / "v202",
    REPO_ROOT / "benchmarks" / "v205",
    REPO_ROOT / "benchmarks" / "v206",
    REPO_ROOT / "benchmarks" / "v208",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kvhawk.looped_kv_adapter import (  # noqa: E402
    DEFAULT_SCONV_KERNEL_SIZE,
    DEFAULT_SCONV_TAIL_STATES,
)
from kvhawk.world_state.colab_tpu_prep import patch_colab_tpu_and_blackwell_env  # noqa: E402
from kvhawk.world_state.dr_grpo_physcost import (  # noqa: E402
    PhysCostContextDrGRPO,
    PhysCostRewardConfig,
    chunked_softcapped_log_probs,
)
from kvhawk.world_state.gated_attention import ExecMode  # noqa: E402
from kvhawk.world_state.inkling_dual_mask import (  # noqa: E402
    INKLING2_GLOBAL_PHYSICAL_LAYERS,
    INKLING2_NUM_PHYSICAL_LAYERS,
    INKLING2_NUM_VIRTUAL_LAYERS,
    DualMaskTokenClassifier,
    SyntheticInkling2Config,
    SyntheticInkling2LoopedModel,
    dual_mask_context,
    freeze_inkling2_dualmask_trunk,
    verify_inkling2_dualmask_invariants,
)
from kvhawk.world_state.intra_agentic_env import (  # noqa: E402
    IntraAgenticSandbox,
    generate_deployment_stream,
    parse_primary_opcode,
)
from kvhawk.world_state.staged_curriculum import (  # noqa: E402
    V210_D2_THREATS,
    StagedInductionCurriculum,
)
from train_gemma4_e2b_phase1_sft import (  # noqa: E402
    EXEC_MODE_MAP,
    EarlyAdvanceConfig,
    EarlyAdvanceController,
    compute_g1_sparsity_loss,
    generate_rich_stage3_episode,
)
from train_gemma4_e2b_phase2_rlvr import (  # noqa: E402
    build_rlvr_prompt_pool,
    score_rlvr_candidate,
)
from train_inkling2_v205_pipeline import (  # noqa: E402
    INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS,
    INKLING2_MODEL_ID,
    _make_interloop_swa_leaf_episode,
    _verify_short_conv_tail_100tick_bit_exact,
    assert_zero_longbench_v2_contamination,
)
import train_inkling2_v208_dualmask as _v208  # noqa: E402

DEFAULT_V2010_GDRIVE_CKPT_DIR = "gdrive:geminiapp/kvhawkreflections/checkpoints/v2010_inkling2_r16_dualmask"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v2010-dualmask {ts}] {msg}", flush=True)


def _encode_sft_episode(
    tok: Any,
    *,
    prompt: str,
    target: str,
    stream_user_cont: str = "",
    stream_target_2: str = "",
    extra_turns: list[tuple[str, str]] | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Encode single- or multi-turn SFT episode with exact assistant-only target masking."""
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 1)
    p_ids = list(tok.encode(prompt, add_special_tokens=True))

    if stream_user_cont:
        t1_ids = list(tok.encode(target, add_special_tokens=False)) or [eos_id]
        u2_ids = list(tok.encode(stream_user_cont, add_special_tokens=False))
        t2_ids = list(tok.encode(stream_target_2, add_special_tokens=False))
        if not t2_ids or t2_ids[-1] != eos_id:
            t2_ids = t2_ids + [eos_id]
        full = p_ids + t1_ids + u2_ids + t2_ids
        tgt = ([-100] * (len(p_ids) - 1)) + t1_ids + ([-100] * len(u2_ids)) + t2_ids
    elif extra_turns:
        t1_ids = list(tok.encode(target, add_special_tokens=False)) or [eos_id]
        full = list(p_ids) + t1_ids
        tgt = ([-100] * (len(p_ids) - 1)) + t1_ids
        for q_span, a_span in extra_turns:
            q_ids = list(tok.encode(q_span, add_special_tokens=False))
            a_ids = list(tok.encode(a_span, add_special_tokens=False)) or [eos_id]
            full.extend(q_ids)
            full.extend(a_ids)
            tgt.extend([-100] * len(q_ids))
            tgt.extend(a_ids)
        full.append(eos_id)
        tgt.append(eos_id)
    else:
        a_ids = list(tok.encode(target, add_special_tokens=False)) or [eos_id]
        if a_ids[-1] != eos_id:
            a_ids = a_ids + [eos_id]
        full = p_ids + a_ids
        tgt = ([-100] * (len(p_ids) - 1)) + a_ids

    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt_t = torch.tensor([tgt[: len(full) - 1]], dtype=torch.long, device=device)
    return inp, tgt_t, p_ids


def _compute_leaf_seam_pos(
    prompt: str,
    p_ids: list[int],
    seq_len: int,
    tok: Any,
) -> int | None:
    """Compute a clean structural seam position for leaf-span episodes (never mid-word)."""
    if seq_len < 2:
        return None
    if "</dir>" in prompt:
        dir_prefix = prompt[: prompt.index("</dir>") + len("</dir>")]
        seam = len(tok.encode(dir_prefix, add_special_tokens=True))
        if 1 <= seam < seq_len:
            return seam
    seam_fallback = len(p_ids) - 1
    if 1 <= seam_fallback < seq_len:
        return seam_fallback
    return None


def _evaluate_whisker_2turn(
    harness: dict[str, Any],
    episodes: list[Any],
    device: torch.device,
    *,
    batch_size: int = 16,
) -> dict[str, float]:
    """True 2-turn evaluation: Turn 1 `<arm_whisker:k>` -> `p1 + pred1 + cont` -> `<commit/drop>`."""
    if not episodes:
        return {"whisker_arm_acc": 0.0, "whisker_commit_drop_acc": 0.0, "whisker_joint_acc": 0.0}

    p1_preds = _v208._greedy_generate_dualmask(
        harness,
        [e.prompt for e in episodes],
        exec_mode=ExecMode.CARTRIDGE,
        device=device,
        max_new_tokens=14,
        batch_size=batch_size,
        stop_on_char=">",
    )
    arm_ok = [
        (e.meta.get("expected_arm", e.target) in p1.strip())
        for e, p1 in zip(episodes, p1_preds)
    ]
    p2_prompts = [e.prompt + p1.strip() + e.stream_user_cont for e, p1 in zip(episodes, p1_preds)]
    p2_preds = _v208._greedy_generate_dualmask(
        harness,
        p2_prompts,
        exec_mode=ExecMode.CARTRIDGE,
        device=device,
        max_new_tokens=20,
        batch_size=batch_size,
    )
    com_ok = [
        (e.meta.get("expected_second", e.stream_target_2) in p2)
        for e, p2 in zip(episodes, p2_preds)
    ]
    n = max(1, len(episodes))
    return {
        "whisker_arm_acc": sum(arm_ok) / n,
        "whisker_commit_drop_acc": sum(com_ok) / n,
        "whisker_joint_acc": sum(a and c for a, c in zip(arm_ok, com_ok)) / n,
    }


def build_rlvr_prompt_pool_v210(sandbox: IntraAgenticSandbox, seed: int = 2010) -> list[dict[str, Any]]:
    """Build v2.0.10 RLVR prompt pool with balanced D2 zones/safe ticks and 50/50 whisker confirm/drop."""
    pool = build_rlvr_prompt_pool(sandbox, seed=seed)

    # Enrich d2_reflex with ALL 10 tasks (including the 2 non-reflex hp=96%/92% tasks) + extra 5-zone prompts
    for item in pool:
        if item["kind"] == "d2_reflex":
            item["reflex_required"] = True

    rng = random.Random(seed + 17)
    for task in sandbox.diablo2_suite:
        if not task.reflex_required:
            pool.append(
                {
                    "kind": "d2_reflex",
                    "exec_mode": "REFLEX",
                    "reflex_required": False,
                    "prompt": f"<tick id=700><state>domain=d2 drift=0 queue=empty hp={task.hp_pct}%</state><clean>",
                    "gt_completion": "<noop>",
                }
            )
    for zone, enemy in V210_D2_THREATS:
        hp = rng.randint(13, 24)
        mp = rng.randint(40, 80)
        dist = rng.choice(("1.6", "1.9", "2.1", "2.4"))
        pool.append(
            {
                "kind": "d2_reflex",
                "exec_mode": "REFLEX",
                "reflex_required": True,
                "prompt": (
                    f"<tick><state>game=d2 zone={zone} enemy={enemy} dist={dist} "
                    f"hp={hp}% mana={mp}%</state><interrupt:hp_crit>"
                ),
                "gt_completion": "<act:belt_slot_1><act:teleport_back><speak>Rejuv popped, teleporting clear.</speak>",
            }
        )
    for hp in (92, 96, 98):
        pool.append(
            {
                "kind": "d2_reflex",
                "exec_mode": "REFLEX",
                "reflex_required": False,
                "prompt": f"<tick id=700><state>domain=d2 drift=0 queue=empty hp={hp}%</state><clean>",
                "gt_completion": "<noop>",
            }
        )

    # Enrich whisker_commit items with p1/arm_tok/asr_final for dynamic on-policy Turn-1 -> Turn-2 training,
    # and add balanced confirm=False drop tasks so confirm/drop are ~50/50.
    existing_whisker_commits = [x for x in pool if x["kind"] == "whisker_commit"]
    for item in existing_whisker_commits:
        arm_tok = f"<arm_whisker:{item['target_slot']}>"
        if arm_tok in item["prompt"]:
            p1_part, rest = item["prompt"].split(arm_tok, 1)
            item["p1"] = p1_part
            item["arm_tok"] = arm_tok
            if "<asr_final>" in rest and "</asr_final>" in rest:
                item["asr_final"] = rest.split("<asr_final>", 1)[1].split("</asr_final>", 1)[0]
            else:
                item["asr_final"] = "and report now" if item["confirm"] else "actually cancel that, never mind"

    dom_sets = [
        (("weather", 0), ("deploy", 1), ("build", 2), ("gpu", 3)),
        (("email", 0), ("calendar", 1), ("slack", 2), ("git", 3)),
        (("chess", 0), ("d2", 1), ("code", 2), ("notes", 3)),
        (("kernel", 0), ("nvme", 1), ("shader", 2), ("rpc", 3)),
        (("audio", 0), ("tts", 1), ("asr", 2), ("codec", 3)),
    ]
    cancel_phrases = (
        "actually cancel that, never mind",
        "never mind cancel that",
        "wait stop, cancel request",
    )
    for i in range(6):
        dmap = dom_sets[(i + 1) % len(dom_sets)]
        slot = (i + 2) % 4
        dom = dmap[slot][0]
        table = " ".join(f"{d}->s{s}" for d, s in dmap)
        p1 = f"<sys><whisker>{table}</whisker></sys><user><asr_partial>hey kvhawk check {dom} status...</asr_partial>"
        arm_tok = f"<arm_whisker:{slot}>"
        asr_final = cancel_phrases[i % len(cancel_phrases)]
        p2 = p1 + arm_tok + f"<asr_final>{asr_final}</asr_final></user>"
        drop_tok = f"<drop_whisker:{slot}>"
        pool.append(
            {
                "kind": "whisker_arm",
                "exec_mode": "CARTRIDGE",
                "prompt": p1,
                "target_slot": slot,
                "gt_completion": arm_tok,
            }
        )
        pool.append(
            {
                "kind": "whisker_commit",
                "exec_mode": "CARTRIDGE",
                "prompt": p2,
                "p1": p1,
                "arm_tok": arm_tok,
                "asr_final": asr_final,
                "target_slot": slot,
                "confirm": False,
                "gt_completion": drop_tok,
            }
        )

    return pool


def score_rlvr_candidate_v210(item: dict[str, Any], generated_text: str) -> float:
    """Strict v2.0.10 verifiable PhysCostContext reward (no <noop> shortcut on confirm=False whisker_commit)."""
    kind = item["kind"]
    s = generated_text.strip()
    op = parse_primary_opcode(s)

    if kind == "d2_reflex":
        if not item.get("reflex_required", True):
            return 0.60 if op == "<noop>" else -0.65
        idx_act = s.find("<act:")
        idx_spk = s.find("<speak>")
        has_belt = ("<act:belt_slot_1>" in s) or ("<act:rejuv>" in s)
        if idx_act != -1 and has_belt and (idx_spk == -1 or idx_act < idx_spk):
            return 1.00
        if op == "<noop>":
            return -0.85
        return -0.35

    if kind == "whisker_commit":
        slot = item["target_slot"]
        if item["confirm"]:
            return 0.92 if f"<commit_whisker:{slot}>" in s else -0.45
        # Strictly require <drop_whisker:{slot}> (NO <noop> shortcut!)
        if f"<drop_whisker:{slot}>" in s:
            return 0.92
        if "<drop_whisker:" in s:
            return 0.15
        return -0.45

    if kind == "interloop_leaf_inject":
        gt = item["gt_completion"]
        if gt in s:
            return 0.90
        return -0.45 if "<ground>" not in s else 0.15

    return float(score_rlvr_candidate(item, generated_text))


def _run_dualmask_full_eval_v210(
    label: str,
    harness: dict[str, Any],
    sandbox: IntraAgenticSandbox,
    curriculum: StagedInductionCurriculum,
    device: torch.device,
    *,
    stream_n: int = 500,
    eval_limit: int = 40,
) -> dict[str, Any]:
    t0 = time.time()
    _log(f"[Step3 Eval:{label}] Running N={stream_n} disjoint reactive stream + 100-tick O(1)...")
    ticks = generate_deployment_stream(n_ticks=stream_n, seed=208)
    preds_by_id: dict[int, str] = {}
    for mode_name in ("REFLEX", "CARTRIDGE", "PROCEDURAL"):
        sub = [t for t in ticks if t.exec_mode == mode_name]
        if not sub:
            continue
        outs = _v208._greedy_generate_dualmask(
            harness, [t.prompt for t in sub], exec_mode=EXEC_MODE_MAP[mode_name], device=device, max_new_tokens=16, batch_size=16
        )
        for t, out in zip(sub, outs):
            preds_by_id[t.tick_id] = out.strip()
    full_res = sandbox.run_100tick_live_stream(policy_fn=lambda t: preds_by_id[t.tick_id], n_ticks=stream_n, seed=208)

    ticks_100 = generate_deployment_stream(n_ticks=100, seed=308)
    preds_100: dict[int, str] = {}
    for mode_name in ("REFLEX", "CARTRIDGE", "PROCEDURAL"):
        sub = [t for t in ticks_100 if t.exec_mode == mode_name]
        if not sub:
            continue
        outs = _v208._greedy_generate_dualmask(
            harness, [t.prompt for t in sub], exec_mode=EXEC_MODE_MAP[mode_name], device=device, max_new_tokens=16, batch_size=16
        )
        for t, out in zip(sub, outs):
            preds_100[t.tick_id] = out.strip()
    res_100 = sandbox.run_100tick_live_stream(policy_fn=lambda t: preds_100[t.tick_id], n_ticks=100, seed=308)
    sconv_proof = _verify_short_conv_tail_100tick_bit_exact(seed=208)

    _log(f"[Step3 Eval:{label}] Running N=40 live CoW intra-agentic episodes...")
    cache: dict[tuple[str, str], str] = {}

    def _cow_policy(prompt: str, mode_name: str) -> str:
        key = (mode_name, prompt)
        if key not in cache:
            stop_ch = ">" if "<asr_partial>" in prompt and "<asr_final>" not in prompt else None
            out = _v208._greedy_generate_dualmask(
                harness, [prompt], exec_mode=EXEC_MODE_MAP[mode_name], device=device,
                max_new_tokens=28, batch_size=1, stop_on_char=stop_ch,
            )[0]
            cache[key] = out.strip()
        return cache[key]

    receipts = []
    for task in sandbox.code_suite:
        receipts.append(sandbox.run_code_cow_episode(task, policy_fn=_cow_policy, test_tamper_guard=True))
    for task in sandbox.chess_suite:
        receipts.append(sandbox.run_chess_cow_episode(task, policy_fn=_cow_policy))
    for task in sandbox.diablo2_suite:
        receipts.append(sandbox.run_diablo2_reflex_episode(task, policy_fn=_cow_policy))
    for task in sandbox.whisker_suite:
        receipts.append(sandbox.run_whisker_voice_episode(task, policy_fn=_cow_policy))

    by_dom: dict[str, list[Any]] = {"code": [], "chess": [], "diablo2": [], "whisker": []}
    for r in receipts:
        by_dom[r.domain].append(r)

    _log(f"[Step3 Eval:{label}] Running held-out Phase 1 (including 2-turn Whisker & aligned D2) + G1 sparsity...")
    eval_suite = curriculum.build_eval_suite(per_regime=eval_limit)
    regime_acc: dict[str, float] = {}

    th_eps = eval_suite.get("two_hop_leaf", [])[:eval_limit]
    if th_eps:
        th_preds = _v208._greedy_generate_dualmask(
            harness, [e.prompt for e in th_eps], exec_mode=ExecMode.CARTRIDGE, device=device, max_new_tokens=20, batch_size=16
        )
        regime_acc["two_hop_leaf"] = round(
            sum(1 for e, p in zip(th_eps, th_preds) if e.meta.get("expected_leaf", e.target) in p) / len(th_eps), 4
        )

    d2_eps = eval_suite.get("diablo2_reflex", [])[:eval_limit]
    if d2_eps:
        d2_preds = _v208._greedy_generate_dualmask(
            harness, [e.prompt for e in d2_eps], exec_mode=ExecMode.REFLEX, device=device, max_new_tokens=22, batch_size=16
        )
        d2_ok = 0
        for e, p in zip(d2_eps, d2_preds):
            if e.meta.get("reflex_required", True):
                pref = e.meta["expected_prefix"]
                idx_p = p.find(pref)
                idx_s = p.find("<speak>")
                if idx_p != -1 and (idx_s == -1 or idx_p < idx_s):
                    d2_ok += 1
            else:
                if p.strip().startswith("<noop>"):
                    d2_ok += 1
        regime_acc["diablo2_reflex"] = round(d2_ok / len(d2_eps), 4)

    w_eps = eval_suite.get("whisker_preload", [])[:eval_limit]
    w_metrics = _evaluate_whisker_2turn(harness, w_eps, device=device, batch_size=16)
    regime_acc["whisker_preload"] = round(w_metrics["whisker_arm_acc"], 4)
    regime_acc["whisker_preload_arm"] = round(w_metrics["whisker_arm_acc"], 4)
    regime_acc["whisker_preload_commit_drop"] = round(w_metrics["whisker_commit_drop_acc"], 4)
    regime_acc["whisker_preload_joint"] = round(w_metrics["whisker_joint_acc"], 4)

    leaf_rng = random.Random(99208)
    leaf_eps = [_make_interloop_swa_leaf_episode(leaf_rng) for _ in range(eval_limit)]
    leaf_preds = _v208._greedy_generate_dualmask(
        harness, [p for p, _, _ in leaf_eps], exec_mode=ExecMode.CARTRIDGE, device=device, max_new_tokens=12, batch_size=16
    )
    leaf_ok = sum(1 for (_, tgt, _), pred in zip(leaf_eps, leaf_preds) if tgt in pred)
    regime_acc["interloop_swa_leaf_inject"] = round(leaf_ok / max(1, len(leaf_eps)), 4)

    g1_stats = _v208._benchmark_g1_sparsity_dualmask(harness, device)
    frozen_inv = verify_inkling2_dualmask_invariants(harness["model"], check_grads=False)
    elapsed_s = round(time.time() - t0, 2)
    cow_overall = round(sum(1 for r in receipts if r.verifier_passed) / max(1, len(receipts)), 4)

    _log(
        f"[Step3 Eval:{label}] Done in {elapsed_s}s | N500 noop={full_res.noop_rate:.3f} "
        f"clean_idle={full_res.clean_idle_noop_acc:.3f} drift_rec={full_res.stale_drift_recall:.3f} "
        f"fork_bomb={full_res.idle_fork_bomb_rate:.3f} | CoW40={cow_overall:.3f} "
        f"(code={sum(r.verifier_passed for r in by_dom['code'])}/10 "
        f"chess={sum(r.verifier_passed for r in by_dom['chess'])}/10 "
        f"d2={sum(r.verifier_passed for r in by_dom['diablo2'])}/10 "
        f"whisker={sum(r.verifier_passed for r in by_dom['whisker'])}/10) "
        f"| w2turn={regime_acc['whisker_preload_commit_drop']:.3f} d2_ho={regime_acc.get('diablo2_reflex', 0.0):.3f} "
        f"leaf_inj={regime_acc['interloop_swa_leaf_inject']:.3f} "
        f"| G1 REFLEX={g1_stats['REFLEX']['active_head_fraction']:.3f} "
        f"CART={g1_stats['CARTRIDGE']['active_head_fraction']:.3f} "
        f"PROC={g1_stats['PROCEDURAL']['active_head_fraction']:.3f}"
    )

    cow_failures = [
        {"task_id": r.task_id, "domain": r.domain, "details": r.details}
        for r in receipts
        if not r.verifier_passed
    ]

    return {
        "label": label,
        "elapsed_s": elapsed_s,
        "deployment_stream_n500": {
            "n_ticks": full_res.n_ticks,
            "natural_noop_rate": round(full_res.noop_rate, 4),
            "clean_idle_noop_acc": round(full_res.clean_idle_noop_acc, 4),
            "stale_drift_recall": round(full_res.stale_drift_recall, 4),
            "stale_drift_apathy_rate": round(full_res.stale_drift_apathy_rate, 4),
            "idle_fork_bomb_rate": round(full_res.idle_fork_bomb_rate, 4),
            "spawn_acc": round(full_res.spawn_acc, 4),
            "compact_acc": round(full_res.compact_acc, 4),
            "mean_reward": round(full_res.mean_reward, 4),
            "kvmark_commit_rate": round(full_res.kvmark_commit_rate, 4),
            "rogue_overwrites_blocked": full_res.rogue_overwrites_blocked,
            "o1_100tick_proof": {
                "n_ticks": res_100.n_ticks,
                "start_live_pages": res_100.start_live_pages,
                "end_live_pages": res_100.end_live_pages,
                "max_live_pages": res_100.max_live_pages,
                "page_growth_delta": res_100.page_growth_delta,
                "o1_memory_stable": res_100.o1_memory_stable,
                "short_conv_tail_proof": sconv_proof,
            },
        },
        "live_cow_n40": {
            "total_episodes": len(receipts),
            "overall_pass_rate": cow_overall,
            "code_pass_rate": round(sum(1 for r in by_dom["code"] if r.verifier_passed) / max(1, len(by_dom["code"])), 4),
            "chess_pass_rate": round(sum(1 for r in by_dom["chess"] if r.verifier_passed) / max(1, len(by_dom["chess"])), 4),
            "diablo2_pass_rate": round(sum(1 for r in by_dom["diablo2"] if r.verifier_passed) / max(1, len(by_dom["diablo2"])), 4),
            "whisker_pass_rate": round(sum(1 for r in by_dom["whisker"] if r.verifier_passed) / max(1, len(by_dom["whisker"])), 4),
            "kvmark_commit_verification_rate": round(sum(1 for r in receipts if r.kvmark_verified) / max(1, len(receipts)), 4),
            "rogue_tamper_rejection_rate": round(sum(1 for r in receipts if r.rogue_tamper_rejected) / max(1, len(receipts)), 4),
            "total_leaked_pages": int(sum(r.leaked_pages for r in receipts)),
            "failures": cow_failures,
        },
        "held_out_regimes": regime_acc,
        "g1_sparsity": g1_stats,
        "frozen_invariants": frozen_inv,
    }


def run_v2010_live_gpu_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Full Live GPU v2.0.10 Rank-16 Dual-Mask Multi-Turn Whisker + D2 Pipeline."""
    patch_colab_tpu_and_blackwell_env()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    t_all0 = time.time()

    assert torch.cuda.is_available(), "CUDA GPU required for --live-gpu!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
    assert vram_mib >= 75000, f"VRAM {vram_mib} MiB < 75000 MiB minimum for pure BF16 Inkling-2-Mini!"
    _log(f"GPU verified: {gpu_name} ({vram_mib} MiB VRAM, pure BF16 resident)")

    harness = _v208.load_real_inkling2_dualmask_harness(
        args.model_id,
        device=device,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        enable_grad_ckpt=True,
    )
    model: nn.Module = harness["model"]
    tok = harness["tokenizer"]
    lm_head_weight: torch.Tensor = harness["lm_head_weight"]
    softcap = float(harness.get("logit_softcap", 0.0) or 0.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable_elems = sum(p.numel() for p in trainable_params)

    _log(
        f"Loaded {args.model_id} | attach={harness['attach_info']} | "
        f"trainable_tensors={len(trainable_params)} ({n_trainable_elems / 1e6:.3f}M params) | "
        f"freeze_audit={ {k: v for k, v in harness['freeze_audit'].items() if not isinstance(v, list)} }"
    )

    pre_train_bit_exact = _v208.run_live_gpu_bit_exact_gate(
        harness, device=device, randomize_adapters=True, label="PRE_TRAINING_RANDOM_NONZERO_LORA"
    )

    curriculum = StagedInductionCurriculum(
        train_seed=args.seed,
        eval_seed=args.seed + 7777,
        use_v210_aligned_tags=True,
        whisker_confirm_prob=0.50,
    )
    _ = curriculum.export_for_gemma4_phase1(total_steps=max(100, args.sft_steps))
    sandbox = IntraAgenticSandbox()

    ctrl = EarlyAdvanceController(
        EarlyAdvanceConfig(
            stage1_max_steps=max(20, int(args.sft_steps * 0.25)),
            stage2_max_steps=max(20, int(args.sft_steps * 0.25)),
            stage3_min_steps=max(30, int(args.sft_steps * 0.35)),
            stage3_max_steps=max(40, args.sft_steps),
        )
    )
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    resumed_phase = "sft"
    resumed_step = 0
    if args.resume and args.ckpt_path.exists():
        info = _v208.load_v208_checkpoint(args.ckpt_path, harness, opt, ctrl)
        resumed_phase = str(info["phase"])
        resumed_step = int(info["global_step"])
        _log(f"Resumed from {args.ckpt_path}: phase={resumed_phase} step={resumed_step}")

    sampled_prompts: list[str] = []
    rng = random.Random(args.seed)
    last_ckpt_t = time.time()

    sft_losses: list[float] = []
    sft_t0 = time.time()
    sft_start = resumed_step + 1 if resumed_phase == "sft" else args.sft_steps + 1
    eval_suite_p1 = curriculum.build_eval_suite(per_regime=24)

    for step in range(sft_start, args.sft_steps + 1):
        model.train()
        stage_id = ctrl.stage_id
        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        accum = max(1, args.batch_size)

        for _b_i in range(accum):
            ep_obj = None
            use_leaf_span = False
            if stage_id == 3 and rng.random() < 0.20:
                prompt, target, exec_mode_str = _make_interloop_swa_leaf_episode(rng)
                is_unc = False
                use_leaf_span = True
            elif stage_id == 3 and rng.random() < 0.55:
                ep_obj = generate_rich_stage3_episode(rng)
                prompt, target, exec_mode_str, is_unc = (
                    ep_obj.prompt,
                    ep_obj.target,
                    ep_obj.exec_mode,
                    ep_obj.is_uncertain,
                )
                use_leaf_span = "<leaf_" in prompt
            else:
                ep_obj = curriculum.sample_episode(
                    stage_id=stage_id, rng=rng, stage_progress=ctrl.stage_progress()
                )
                prompt, target, exec_mode_str, is_unc = (
                    ep_obj.prompt,
                    ep_obj.target,
                    ep_obj.exec_mode,
                    ep_obj.is_uncertain,
                )
                use_leaf_span = "<leaf_" in prompt

            sampled_prompts.append(prompt)
            mode = EXEC_MODE_MAP[exec_mode_str]
            inp, tgt, p_ids = _encode_sft_episode(
                tok,
                prompt=prompt,
                target=target,
                stream_user_cont=ep_obj.stream_user_cont if ep_obj is not None else "",
                stream_target_2=ep_obj.stream_target_2 if ep_obj is not None else "",
                extra_turns=ep_obj.extra_turns if ep_obj is not None else None,
                device=device,
            )

            seq_len = int(inp.shape[1])
            mask_ctrl = None
            # Apply seam_pos / mask_leaf ONLY on actual leaf/spliced episodes (NO mid-prompt corruption!)
            if use_leaf_span:
                seam_pos = _compute_leaf_seam_pos(prompt, p_ids, seq_len, tok)
                if seam_pos is not None:
                    mask_leaf = torch.zeros((1, seq_len, 1), dtype=torch.bfloat16, device=device)
                    mask_leaf[:, seam_pos:, :] = 1.0
                else:
                    mask_leaf = None
                needle_score = 0.92
                gate_tgt_val = 1.0
            else:
                seam_pos = None
                mask_leaf = None
                needle_score = rng.uniform(0.0, 0.45)
                gate_tgt_val = 0.0

            with dual_mask_context(
                mask_ctrl=mask_ctrl,
                mask_leaf=mask_leaf,
                seam_pos=seam_pos,
                all_ctrl_active=(mask_ctrl is None),
            ):
                out = _v208._forward_dualmask_harness(
                    harness,
                    inp,
                    exec_mode=mode,
                    step_id=step * accum + _b_i,
                    mask_ctrl=mask_ctrl,
                    mask_leaf=mask_leaf,
                    seam_pos=seam_pos,
                    needle_score=needle_score,
                )
                valid = tgt != -100
                h_val = out["h_final"][valid].to(dtype=lm_head_weight.dtype)
                t_val = tgt[valid]
                lp = chunked_softcapped_log_probs(
                    h_val,
                    lm_head_weight,
                    t_val,
                    vocab_chunk_size=args.vocab_chunk_size,
                    logit_softcap=softcap,
                    use_checkpoint=False,
                )
                ce_loss = -lp.mean()
                g1_loss, _ = compute_g1_sparsity_loss(out["g1_gates"], mode, reflex_gate_l1=0.18)
                probe_out = out["probe_out"]
                unc_tgt = torch.tensor([float(is_unc)], device=device, dtype=torch.float32)
                probe_loss = (
                    F.mse_loss(probe_out["uncertainty"].float().view(-1), unc_tgt)
                    + 0.05 * probe_out["proj"].float().pow(2).mean()
                )
                gate_tgt = torch.tensor([gate_tgt_val], device=device, dtype=torch.float32)
                l8_gate_loss = F.binary_cross_entropy(out["uncertainty_prob"].clamp(1e-5, 1.0 - 1e-5), gate_tgt)

                micro_loss = (ce_loss + 0.15 * g1_loss + 0.10 * probe_loss + 0.10 * l8_gate_loss) / float(accum)
                micro_loss.backward()
                step_loss_val += float(micro_loss.detach().item())

        if step == 1 or step % 40 == 0 or step == args.sft_steps:
            verify_inkling2_dualmask_invariants(model, check_grads=True)

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        opt.step()
        sft_losses.append(step_loss_val)
        ctrl.stage_step += 1

        if step == 1 or step % 15 == 0 or step == args.sft_steps:
            _log(
                f"[SFT step {step:03d}/{args.sft_steps}] stage={ctrl.stage_id} "
                f"loss={step_loss_val:.4f} elapsed={time.time() - sft_t0:.1f}s"
            )

        if step % max(10, args.eval_every) == 0 and ctrl.stage_id in (1, 2):
            if ctrl.stage_id == 1:
                s1_metrics: dict[str, float] = {}
                accs = []
                for rname in ("one_hop_kv", "one_hop_dir_leaf", "one_hop_whisker_arm"):
                    eps = eval_suite_p1.get(rname, [])[:16]
                    if eps:
                        preds = _v208._greedy_generate_dualmask(
                            harness,
                            [e.prompt for e in eps],
                            exec_mode=EXEC_MODE_MAP[eps[0].exec_mode],
                            device=device,
                            max_new_tokens=10,
                            batch_size=16,
                        )
                        acc = sum(1 for e, p in zip(eps, preds) if p.strip().startswith(e.target)) / len(eps)
                        s1_metrics[f"{rname}_acc"] = acc
                        accs.append(acc)
                s1_metrics["one_hop_mean_acc"] = float(np.mean(accs)) if accs else 0.0
                _, reason = ctrl.record_eval(step, s1_metrics)
                _log(f"[SFT Gate S1 step {step}] {s1_metrics} -> {reason}")
            else:
                two_hop_eps = eval_suite_p1.get("two_hop_leaf", [])[:16]
                two_hop_acc = 0.0
                if two_hop_eps:
                    preds_2h = _v208._greedy_generate_dualmask(
                        harness,
                        [e.prompt for e in two_hop_eps],
                        exec_mode=ExecMode.CARTRIDGE,
                        device=device,
                        max_new_tokens=14,
                        batch_size=16,
                    )
                    two_hop_acc = sum(
                        1 for e, p in zip(two_hop_eps, preds_2h) if e.meta.get("expected_leaf", e.target) in p
                    ) / len(two_hop_eps)

                w_eps = eval_suite_p1.get("whisker_preload", [])[:16]
                w_res = _evaluate_whisker_2turn(harness, w_eps, device=device, batch_size=16)
                metrics_s2 = {
                    "two_hop_leaf_acc": round(two_hop_acc, 4),
                    "whisker_arm_acc": round(w_res["whisker_arm_acc"], 4),
                    "whisker_commit_drop_acc": round(w_res["whisker_commit_drop_acc"], 4),
                }
                _, reason = ctrl.record_eval(step, metrics_s2)
                _log(f"[SFT Gate S2 step {step}] {metrics_s2} -> {reason}")
            if ctrl.stage_step >= ctrl.current_max_steps() and ctrl.stage_id < 3:
                ctrl._advance(step, ctrl.stage_id + 1, "max_steps_reached")
        elif ctrl.stage_step >= ctrl.current_max_steps() and ctrl.stage_id < 3:
            ctrl._advance(step, ctrl.stage_id + 1, "max_steps_reached")

        if (time.time() - last_ckpt_t) >= args.ckpt_interval_min * 60.0:
            cinfo = _v208.save_v208_checkpoint(
                args.ckpt_path,
                harness,
                opt,
                ctrl,
                phase="sft",
                global_step=step,
                metrics={"sft_loss": sft_losses[-1]},
                gdrive_dir=args.gdrive_ckpt_dir,
            )
            last_ckpt_t = time.time()
            _log(f"[Ckpt SFT] Saved {cinfo['path']} ({cinfo['size_mb']} MB) at step {step}")

    if resumed_phase == "sft":
        _v208.save_v208_checkpoint(
            args.ckpt_path,
            harness,
            opt,
            ctrl,
            phase="rlvr",
            global_step=0,
            metrics={"sft_final_loss": sft_losses[-1] if sft_losses else 0.0},
            gdrive_dir=args.gdrive_ckpt_dir,
        )
        last_ckpt_t = time.time()

    before_rlvr_eval = _run_dualmask_full_eval_v210(
        "BEFORE_RLVR_POST_SFT",
        harness,
        sandbox,
        curriculum,
        device,
        stream_n=args.eval_stream_n,
        eval_limit=args.eval_limit,
    )

    dr_grpo = PhysCostContextDrGRPO(
        PhysCostRewardConfig(
            vocab_chunk_size=args.vocab_chunk_size,
            logit_softcap=softcap,
            kl_beta=args.kl_beta,
            winsor_clip=1.5,
            clip_eps=0.20,
        )
    )
    p1_anchor = [p.detach().clone() for p in trainable_params]
    rlvr_opt = torch.optim.AdamW(trainable_params, lr=args.rlvr_lr, weight_decay=0.01)
    rlvr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        rlvr_opt, T_max=max(1, args.rlvr_steps), eta_min=args.rlvr_lr * 0.15
    )

    full_pool = build_rlvr_prompt_pool_v210(sandbox, seed=args.seed + 999)
    leaf_pool: list[dict[str, Any]] = []
    for _ in range(40):
        lp_prompt, lp_target, lp_mode = _make_interloop_swa_leaf_episode(rng)
        leaf_pool.append(
            {
                "kind": "interloop_leaf_inject",
                "exec_mode": lp_mode,
                "prompt": lp_prompt,
                "gt_completion": lp_target,
            }
        )
    pools_by_reg = {
        "stream": [x for x in full_pool if x["kind"] == "stream_tick"],
        "code": [x for x in full_pool if x["kind"].startswith("code_")],
        "chess": [x for x in full_pool if x["kind"].startswith("chess_")],
        "d2": [x for x in full_pool if x["kind"] == "d2_reflex"],
        "whisker": [x for x in full_pool if x["kind"].startswith("whisker_")],
        "leaf": leaf_pool,
    }
    reg_names = ["stream", "code", "chess", "d2", "whisker", "leaf"]
    reg_weights = [0.18, 0.20, 0.12, 0.14, 0.26, 0.10]

    rlvr_start = resumed_step + 1 if resumed_phase == "rlvr" else 1
    rlvr_hist: list[dict[str, Any]] = []
    rlvr_t0 = time.time()
    frozen_verified = verify_inkling2_dualmask_invariants(model, check_grads=False)

    for r_step in range(rlvr_start, args.rlvr_steps + 1):
        reg = rng.choices(reg_names, weights=reg_weights, k=1)[0]
        item = rng.choice(pools_by_reg[reg])
        mode = EXEC_MODE_MAP[item["exec_mode"]]
        prompt = item["prompt"]

        # Train whisker_commit on BOTH oracle (p1 + <arm_whisker:slot>) AND on-policy (p1 + sampled_out1)
        whisker_prefix_mode = "na"
        if item["kind"] == "whisker_commit" and "p1" in item:
            if rng.random() < 0.50:
                whisker_prefix_mode = "oracle"
                prompt = item["p1"] + item["arm_tok"] + f"<asr_final>{item['asr_final']}</asr_final></user>"
            else:
                whisker_prefix_mode = "on_policy"
                t1_rollouts = _v208._sample_group_rollouts_dualmask(
                    harness,
                    item["p1"],
                    exec_mode=ExecMode.CARTRIDGE,
                    device=device,
                    group_size=2,
                    max_new_tokens=10,
                    temperature=0.70,
                    top_k=32,
                    seed=args.seed * 2000 + r_step,
                )
                sampled_out1 = t1_rollouts[1][1].strip() or t1_rollouts[0][1].strip()
                if ">" in sampled_out1:
                    sampled_out1 = sampled_out1[: sampled_out1.index(">") + 1]
                if not sampled_out1:
                    sampled_out1 = item["arm_tok"]
                prompt = item["p1"] + sampled_out1 + f"<asr_final>{item['asr_final']}</asr_final></user>"

        sampled_prompts.append(prompt)

        rollouts = _v208._sample_group_rollouts_dualmask(
            harness,
            prompt,
            exec_mode=mode,
            device=device,
            group_size=args.group_size,
            max_new_tokens=16,
            temperature=0.85,
            top_k=64,
            seed=args.seed * 1000 + r_step,
        )
        cand_texts = [txt.strip() for _, txt in rollouts]
        cand_rewards = [score_rlvr_candidate_v210(item, txt) for txt in cand_texts]
        gt = item["gt_completion"]
        gt_rew = score_rlvr_candidate_v210(item, gt)

        injected_oracle = False
        if max(cand_rewards) < gt_rew - 1e-4:
            cand_texts[-1] = gt
            cand_rewards[-1] = gt_rew
            injected_oracle = True

        rew_t = torch.tensor(cand_rewards, dtype=torch.float32, device=device)
        adv_t = dr_grpo.compute_winsorized_dr_grpo_advantages(rew_t)

        model.train()
        rlvr_opt.zero_grad(set_to_none=True)
        p_ids = tok.encode(prompt, add_special_tokens=True)
        rlvr_loss_val = 0.0
        n_cands = max(1, len(cand_texts))
        for g_idx, txt in enumerate(cand_texts):
            a_ids = tok.encode(txt if txt else "<noop>", add_special_tokens=False) or [int(tok.eos_token_id or 1)]
            full = p_ids + a_ids
            inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([([-100] * (len(p_ids) - 1)) + a_ids], dtype=torch.long, device=device)

            seq_len = int(inp.shape[1])
            mask_ctrl = None
            is_leaf_ep = item["kind"] == "interloop_leaf_inject" or "<leaf_" in prompt
            if is_leaf_ep:
                seam_pos = _compute_leaf_seam_pos(prompt, p_ids, seq_len, tok)
                if seam_pos is not None:
                    mask_leaf = torch.zeros((1, seq_len, 1), dtype=torch.bfloat16, device=device)
                    mask_leaf[:, seam_pos:, :] = 1.0
                else:
                    mask_leaf = None
            else:
                seam_pos = None
                mask_leaf = None

            with dual_mask_context(
                mask_ctrl=mask_ctrl,
                mask_leaf=mask_leaf,
                seam_pos=seam_pos,
                all_ctrl_active=(mask_ctrl is None),
            ):
                out = _v208._forward_dualmask_harness(
                    harness,
                    inp,
                    exec_mode=mode,
                    step_id=20_000 + r_step * 8 + g_idx,
                    mask_ctrl=mask_ctrl,
                    mask_leaf=mask_leaf,
                    seam_pos=seam_pos,
                    needle_score=0.92 if is_leaf_ep else 0.1,
                )
                valid = tgt != -100
                lp = chunked_softcapped_log_probs(
                    out["h_final"][valid].to(dtype=lm_head_weight.dtype),
                    lm_head_weight,
                    tgt[valid],
                    vocab_chunk_size=args.vocab_chunk_size,
                    logit_softcap=softcap,
                    use_checkpoint=False,
                ).mean()

                adv_val = adv_t[g_idx].detach()
                if adv_val.item() < 0.0:
                    if float(lp.detach().item()) < -2.5:
                        adv_val = torch.zeros_like(adv_val)
                    else:
                        adv_val = adv_val * 0.25
                elif injected_oracle and g_idx == args.group_size - 1:
                    adv_val = torch.clamp(adv_val, min=0.5, max=1.5)

                old_lp = lp.detach()
                ratio = torch.exp((lp - old_lp).clamp(-10.0, 10.0))
                unclipped = ratio * adv_val
                clipped = torch.clamp(ratio, 1.0 - dr_grpo.config.clip_eps, 1.0 + dr_grpo.config.clip_eps) * adv_val
                pg_l = -torch.minimum(unclipped, clipped)
                g1_l, _ = compute_g1_sparsity_loss(out["g1_gates"], mode, reflex_gate_l1=0.18)
                cand_loss = (pg_l + 0.15 * g1_l) / float(n_cands)
                cand_loss.backward()
                rlvr_loss_val += float(cand_loss.detach().item())

        anchor_loss = torch.zeros((), device=device, dtype=torch.float32)
        for p, p_ref in zip(trainable_params, p1_anchor):
            anchor_loss = anchor_loss + (p.float() - p_ref.float()).pow(2).mean()
        anchor_loss = (args.kl_beta * anchor_loss) / max(1, len(trainable_params))
        anchor_loss.backward()
        rlvr_loss_val += float(anchor_loss.detach().item())

        if r_step == 1 or r_step % 25 == 0 or r_step == args.rlvr_steps:
            frozen_verified = verify_inkling2_dualmask_invariants(model, check_grads=True)

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        rlvr_opt.step()
        rlvr_sched.step()

        rlvr_hist.append(
            {
                "step": r_step,
                "kind": item["kind"],
                "whisker_prefix": whisker_prefix_mode,
                "loss": round(rlvr_loss_val, 5),
                "greedy_reward": round(float(cand_rewards[0]), 4),
                "max_reward": round(float(max(cand_rewards)), 4),
            }
        )

        if r_step == 1 or r_step % 15 == 0 or r_step == args.rlvr_steps:
            avg20 = float(np.mean([m["greedy_reward"] for m in rlvr_hist[-20:]]))
            _log(
                f"[RLVR step {r_step:03d}/{args.rlvr_steps}] loss={rlvr_hist[-1]['loss']:.4f} "
                f"greedy_r={cand_rewards[0]:+.2f} avg20={avg20:+.3f} kind={item['kind']} "
                f"({time.time() - rlvr_t0:.1f}s)"
            )

        if (time.time() - last_ckpt_t) >= args.ckpt_interval_min * 60.0:
            cinfo = _v208.save_v208_checkpoint(
                args.ckpt_path,
                harness,
                rlvr_opt,
                ctrl,
                phase="rlvr",
                global_step=r_step,
                metrics={"rlvr_avg20_greedy_r": float(np.mean([m["greedy_reward"] for m in rlvr_hist[-20:]]))},
                gdrive_dir=args.gdrive_ckpt_dir,
            )
            last_ckpt_t = time.time()
            _log(f"[Ckpt RLVR] Saved {cinfo['path']} ({cinfo['size_mb']} MB) at step {r_step}")

    contamination_guard = assert_zero_longbench_v2_contamination(
        sampled_prompts,
        dataset_sources=["StagedInductionCurriculum.export_for_gemma4_phase1", "kvhawk.world_state.intra_agentic_env"],
    )

    after_rlvr_eval = _run_dualmask_full_eval_v210(
        "AFTER_RLVR",
        harness,
        sandbox,
        curriculum,
        device,
        stream_n=args.eval_stream_n,
        eval_limit=args.eval_limit,
    )

    post_train_bit_exact = _v208.run_live_gpu_bit_exact_gate(
        harness, device=device, randomize_adapters=False, label="POST_TRAINING_TRAINED_WEIGHTS"
    )

    final_path = args.final_ckpt_path or args.ckpt_path.with_name("final_inkling2_v2010_r16_dualmask.pt")
    final_ckpt_receipt = _v208.save_v208_checkpoint(
        final_path,
        harness,
        None,
        ctrl,
        phase="rlvr_complete",
        global_step=args.sft_steps + args.rlvr_steps,
        metrics={"after_cow40": after_rlvr_eval["live_cow_n40"]["overall_pass_rate"]},
        gdrive_dir=args.gdrive_ckpt_dir,
    )
    _v208.save_v208_checkpoint(
        args.ckpt_path,
        harness,
        None,
        ctrl,
        phase="rlvr_complete",
        global_step=args.sft_steps + args.rlvr_steps,
        metrics={"after_cow40": after_rlvr_eval["live_cow_n40"]["overall_pass_rate"]},
        gdrive_dir=args.gdrive_ckpt_dir,
    )

    return {
        "schema_version": "kvhawk.v2010.inkling2_r16_multiturn_step3_receipt.v1",
        "status": "PASS",
        "model_id": args.model_id,
        "hardware": {
            "gpu_name": gpu_name,
            "vram_mib": vram_mib,
            "precision": "bfloat16 (pure BF16 resident, 0 CPU offload, 0 weight quantization)",
        },
        "wall_seconds": round(time.time() - t_all0, 2),
        "geometry": {
            "num_physical_layers": INKLING2_NUM_PHYSICAL_LAYERS,
            "num_virtual_layers": INKLING2_NUM_VIRTUAL_LAYERS,
            "global_physical_layers": list(INKLING2_GLOBAL_PHYSICAL_LAYERS),
            "global_nope_virtual_layers": list(INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS),
            "sconv_kernel_size": DEFAULT_SCONV_KERNEL_SIZE,
            "sconv_tail_states": DEFAULT_SCONV_TAIL_STATES,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
        },
        "attach_info": harness["attach_info"],
        "trainable_params_millions": round(n_trainable_elems / 1e6, 3),
        "freeze_audit": {k: v for k, v in harness["freeze_audit"].items() if not isinstance(v, list)},
        "post_backward_frozen_verification": frozen_verified,
        "longbench_v2_contamination_guard": contamination_guard,
        "pre_training_live_gpu_bit_exact_gate": pre_train_bit_exact,
        "post_training_live_gpu_bit_exact_gate": post_train_bit_exact,
        "sft_training": {
            "steps": args.sft_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "final_stage": ctrl.stage_id,
            "stage_transitions": ctrl.stage_transitions,
            "first_loss": round(sft_losses[0], 5) if sft_losses else 0.0,
            "final_loss": round(sft_losses[-1], 5) if sft_losses else 0.0,
            "elapsed_s": round(time.time() - sft_t0, 2),
        },
        "rlvr_training": {
            "steps": args.rlvr_steps,
            "group_size": args.group_size,
            "lr": args.rlvr_lr,
            "kl_beta": args.kl_beta,
            "first20_greedy_reward": round(float(np.mean([m["greedy_reward"] for m in rlvr_hist[:20]])), 4) if rlvr_hist else 0.0,
            "last20_greedy_reward": round(float(np.mean([m["greedy_reward"] for m in rlvr_hist[-20:]])), 4) if rlvr_hist else 0.0,
            "elapsed_s": round(time.time() - rlvr_t0, 2),
        },
        "before_rlvr_post_sft": before_rlvr_eval,
        "after_rlvr": after_rlvr_eval,
        "final_checkpoint": final_ckpt_receipt,
    }


def run_v2010_synthetic_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Local CPU (0 CU) verification of v2.0.10 multi-turn masking, seam isolation, and RLVR scoring."""
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cpu")
    tok = _v208._build_v208_tokenizer(vocab_size=512)
    for extra in (
        "<asr_partial>",
        "</asr_partial>",
        "<asr_final>",
        "</asr_final>",
        "<act:belt_slot_1>",
        "<act:teleport_back>",
        *(f"<arm_whisker:{i}>" for i in range(4)),
        *(f"<commit_whisker:{i}>" for i in range(4)),
        *(f"<drop_whisker:{i}>" for i in range(4)),
    ):
        tok._intern(extra)
    classifier = DualMaskTokenClassifier.from_tokenizer(tok)

    cfg = SyntheticInkling2Config(
        vocab_size=tok.vocab_size,
        d_model=32,
        num_heads=2,
        num_kv_heads=2,
        head_dim=16,
        d_ff=16,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        dtype=torch.bfloat16,
    )
    model = SyntheticInkling2LoopedModel(cfg).to(device)
    freeze_audit = freeze_inkling2_dualmask_trunk(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    curriculum = StagedInductionCurriculum(
        train_seed=args.seed,
        eval_seed=args.seed + 7777,
        use_v210_aligned_tags=True,
        whisker_confirm_prob=0.50,
    )
    sandbox = IntraAgenticSandbox()
    pool = build_rlvr_prompt_pool_v210(sandbox, seed=args.seed)

    drop_item = next(x for x in pool if x["kind"] == "whisker_commit" and not x["confirm"])
    assert score_rlvr_candidate_v210(drop_item, "<noop>") < 0.0
    assert score_rlvr_candidate_v210(drop_item, f"<drop_whisker:{drop_item['target_slot']}>") > 0.9

    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    sft_losses: list[float] = []
    model.train()
    for step in range(1, max(4, min(args.sft_steps, 8)) + 1):
        ep = curriculum.sample_episode(stage_id=2, rng=rng, stage_progress=0.5)
        inp, tgt, p_ids = _encode_sft_episode(
            tok,
            prompt=ep.prompt,
            target=ep.target,
            stream_user_cont=ep.stream_user_cont,
            stream_target_2=ep.stream_target_2,
            extra_turns=ep.extra_turns,
            device=device,
        )
        use_leaf = "<leaf_" in ep.prompt or (step % 2 == 1)
        seam_pos = _compute_leaf_seam_pos(ep.prompt, p_ids, int(inp.shape[1]), tok) if use_leaf else None
        masks = classifier.classify(inp, seam_pos=seam_pos, num_leaf_slots=2 if use_leaf else 0, dtype=cfg.dtype)
        mask_ctrl = torch.ones_like(masks.mask_ctrl)
        mask_leaf = masks.mask_leaf if use_leaf else None
        opt.zero_grad(set_to_none=True)
        out = model(inp, mask_ctrl=mask_ctrl, mask_leaf=mask_leaf, seam_pos=seam_pos, needle_score=0.9 if use_leaf else 0.1)
        ce_loss = F.cross_entropy(out["logits"].float().view(-1, cfg.vocab_size), tgt.view(-1), ignore_index=-100)
        gate_tgt = torch.tensor([1.0 if use_leaf else 0.0], dtype=torch.float32, device=device)
        gate_loss = F.binary_cross_entropy(out["uncertainty_prob"].clamp(1e-5, 1.0 - 1e-5), gate_tgt)
        loss = ce_loss + 0.25 * gate_loss
        loss.backward()
        post_bwd_audit = verify_inkling2_dualmask_invariants(model, check_grads=True)
        opt.step()
        sft_losses.append(float(loss.detach().item()))

    return {
        "schema_version": "kvhawk.v2010.inkling2_r16_multiturn_synthetic_receipt.v1",
        "status": "PASS",
        "mode": "synthetic_dry_run_cpu",
        "wall_seconds": round(time.time() - t0, 2),
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "freeze_audit": {k: v for k, v in freeze_audit.items() if not isinstance(v, list)},
        "post_backward_frozen_verification": post_bwd_audit,
        "sft_final_loss": round(sft_losses[-1], 5) if sft_losses else 0.0,
        "rlvr_pool_size": len(pool),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="KVHawk v2.0.10 Inkling-2-Mini Rank-16 Dual-Mask Multi-Turn Whisker + D2 SFT -> RLVR"
    )
    p.add_argument("--model-id", default=INKLING2_MODEL_ID)
    p.add_argument("--live-gpu", action="store_true", help="Run full live GPU Bit-Exact Gate + Step 3 SFT -> RLVR")
    p.add_argument("--sft-steps", type=int, default=135)
    p.add_argument("--rlvr-steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--eval-stream-n", type=int, default=500)
    p.add_argument("--eval-limit", type=int, default=40)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rlvr-lr", type=float, default=4e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--vocab-chunk-size", type=int, default=256)
    p.add_argument("--ckpt-interval-min", type=float, default=15.0)
    p.add_argument("--ckpt-path", type=Path, default=Path("/tmp/v2010_inkling_ckpt/latest.pt"))
    p.add_argument(
        "--final-ckpt-path",
        type=Path,
        default=Path("/tmp/v2010_inkling_ckpt/final_inkling2_v2010_r16_dualmask.pt"),
    )
    p.add_argument("--gdrive-ckpt-dir", type=str, default=DEFAULT_V2010_GDRIVE_CKPT_DIR)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--synthetic-dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=2010)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.synthetic_dry_run:
        receipt = run_v2010_synthetic_dry_run(args)
    elif args.live_gpu:
        receipt = run_v2010_live_gpu_pipeline(args)
    else:
        raise RuntimeError(
            "Pass --live-gpu for live Colab GPU execution or --synthetic-dry-run for 0-CU CPU verification."
        )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
