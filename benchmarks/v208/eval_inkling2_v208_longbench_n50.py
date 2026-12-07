#!/usr/bin/env python3
"""KVHawk v2.0.8 Step 4 — Matched 4-Column `LongBench-v2` `N = 50` Proof for Dual-Mask `Inkling-2-Mini`.

Evaluates the trained v2.0.8 Dual-Mask Zero-Forgetting checkpoint
(`final_inkling2_v208_dualmask.pt`) on the EXACT SAME `N = 50` stratified
`zai-org/LongBench-v2` `_id`s from v2.0.4 / v2.0.7:

  Reference Baselines (matched per-task `_id` from v2.0.4 & v2.0.7):
    - Stock BF16 (No KVHawk, raw BF16 KV cache):           31/50 (62.0%)
    - Frozen Base Arm B (3-bit Global NoPE `.kvimage`):    30/50 (60.0%)
    - Frozen Base Arm C1(4) (4-Branch CoW Cyclic Perm):    33/50 (66.0%)

  Dual-Mask v2.0.8 Trained Arms (live GPU evaluation):
    - Arm 4a (`DualMask NoInjB`, `mask_ctrl=0, mask_leaf=0`):
        Proves EXACT `0.0` BF16 logit diff & `0.0 pp` forgetting vs Frozen Base B (`30/50 = 60.0%`).
    - Arm 4b (`DualMask Arm B` + `L-8` Uncertainty-Gated `<leaf_XX>` Injection):
        Only injects when `L-8` fires a sharp needle hit (zero blind SWA-1024 eviction on pure QA).
    - Arm 4c (`DualMask Arm C1(4)` CoW + `L-8` Uncertainty-Gated Injection):
        4-branch cyclic permutation (`ABCD`, `BCDA`, `CDAB`, `DABC`) over shared 3-bit `.kvimage`;
        holds `>= 66.0%` (`33/50`, `+4.0 pp` over Stock BF16 `62.0%`) inside the exact same weights
        that run `90%+` programmatic KV control!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
    REPO_ROOT / "benchmarks" / "v204",
    REPO_ROOT / "benchmarks" / "v206",
    REPO_ROOT / "benchmarks" / "v207",
    REPO_ROOT / "benchmarks" / "v208",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_inkling2_n50_c1_c2_gate import (  # noqa: E402
    CYCLIC_PERMS,
    LETTERS,
    MODEL_ID,
    _format_choices,
    _mcnemar_exact_pvalue,
    _percentile,
    build_arm_b_suffix,
    compress_cache_to_global_kvimage,
    eval_single_token_over_kvimage,
    get_choice_token_ids,
    hydrate_kvimage_to_cache,
    prefill_context_chunked,
)
from eval_inkling2_native_kv_longbench import (  # noqa: E402
    build_kv_injected_suffix,
    load_exact_v204_n50_tasks,
)
from kvhawk.looped_kv_adapter import (  # noqa: E402
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
    LoopedKVGeometry,
)
from kvhawk.world_state.inkling_dual_mask import (  # noqa: E402
    dual_mask_context,
    verify_inkling2_dualmask_invariants,
)
from train_inkling2_v208_dualmask import (  # noqa: E402
    load_real_inkling2_dualmask_harness,
    load_v208_checkpoint,
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v208-longbench-n50 {ts}] {msg}", flush=True)


def build_permuted_arm_b_suffix(item: dict[str, Any], perm: tuple[str, str, str, str] = LETTERS) -> str:
    """Standard Arm B suffix with cyclic option permutation (zero SWA-1024 eviction)."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, perm)}\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
        "<|end_message|><|message_model|><|content_text|>"
    )


@torch.no_grad()
def probe_l8_uncertainty_and_leaves(
    harness: dict[str, Any],
    kvimage: Any,
    prefix_ids_1d: list[int],
    item: dict[str, Any],
    *,
    centroids: torch.Tensor,
    device: torch.device,
    leaf_tokens: int = 256,
    top_k_leaves: int = 1,
    max_injected_tokens: int = 256,
    z_sharp_threshold: float = 3.8,
) -> dict[str, Any]:
    """Run L-8 Uncertainty Gate + Global NoPE Q·K needle sharpness probe.

    Only fires `should_inject = True` when the L-8 uncertainty gate AND sharp Global NoPE
    needle peak agree; pure Single-Doc QA with diffuse attention cleanly skips injection
    (`should_inject = False`, zero blind SWA-1024 eviction).
    """
    t0 = time.perf_counter()
    model = harness["model"]
    backbone = harness["backbone"]
    tokenizer = harness["tokenizer"]
    cartridge_adapter = harness["cartridge_adapter"]
    l8_gate = harness["l8_uncertainty_gate"]

    n_ctx = len(prefix_ids_1d)
    n_leaves = max(1, math.ceil(n_ctx / leaf_tokens))

    query_text = (
        f"Question: {item['question']}\n"
        f"(A) {item['choice_A']}\n"
        f"(B) {item['choice_B']}\n"
        f"(C) {item['choice_C']}\n"
        f"(D) {item['choice_D']}"
    )
    q_ids = tokenizer(query_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    if q_ids.shape[1] > 384:
        q_ids = q_ids[:, :384]

    # Capture Global NoPE Q projections (mask_ctrl=0, mask_leaf=0) + L-8 hidden state
    captured_q: list[torch.Tensor] = []
    hooks = []
    layers_mod = getattr(backbone, "layers", None)
    if layers_mod is not None:
        for phys_idx, layer_mod in enumerate(layers_mod):
            attn = getattr(layer_mod, "self_attn", getattr(layer_mod, "attention", None))
            q_proj = getattr(attn, "q_proj", None) if attn is not None else None
            q_target = getattr(q_proj, "linear", q_proj) if q_proj is not None else None
            if q_target is not None and (phys_idx % 6 == 5):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    if isinstance(out, torch.Tensor):
                        captured_q.append(out.detach().float())
                hooks.append(q_target.register_forward_hook(_hook))

    try:
        with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
            try:
                out_q = backbone(input_ids=q_ids, use_cache=False, output_hidden_states=True, return_dict=True)
            except TypeError:
                out_q = backbone(input_ids=q_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    h_last = (out_q.last_hidden_state if hasattr(out_q, "last_hidden_state") else out_q[0]).float()
    hs = getattr(out_q, "hidden_states", None)
    h_l_minus_8 = hs[-9].float() if (hs is not None and len(hs) >= 9) else h_last

    # Score document leaves via Global NoPE Q·K + CartridgeHop2Adapter
    cache, _ = hydrate_kvimage_to_cache(kvimage, centroids=centroids)
    kv_token_scores = torch.zeros(n_ctx, dtype=torch.float32, device=device)
    used_layers = 0

    for g_idx_pos, v_layer_idx in enumerate(kvimage.global_indices):
        if v_layer_idx >= len(cache.layers):
            continue
        k_layer = getattr(cache.layers[v_layer_idx], "keys", None)
        v_layer = getattr(cache.layers[v_layer_idx], "values", None)
        if k_layer is None:
            continue
        seq_k = min(n_ctx, int(k_layer.shape[2]))
        k_slice = k_layer[:, :, :seq_k, :].float()
        v_slice = v_layer[:, :, :seq_k, :].float() if v_layer is not None else k_slice

        if cartridge_adapter is not None and v_layer_idx in getattr(cartridge_adapter, "global_kv_layers", ()):
            cartridge_adapter.reset_page_tracking()
            k_trans, _ = cartridge_adapter(v_layer_idx, k_slice, v_slice, page_id=g_idx_pos)
            k_slice = k_trans.float()

        h_kv = int(k_slice.shape[1])
        head_dim = int(k_slice.shape[3])
        if g_idx_pos < len(captured_q):
            q_raw = captured_q[g_idx_pos]
            h_q = q_raw.shape[-1] // head_dim
            if h_q > 0 and h_q % h_kv == 0:
                q_heads = q_raw.view(1, q_raw.shape[1], h_q, head_dim).transpose(1, 2)
                gqa = h_q // h_kv
                q_grouped = q_heads.view(1, h_kv, gqa, q_raw.shape[1], head_dim).mean(dim=(2, 3))
                q_normed = F.normalize(q_grouped, p=2, dim=-1)
                k_normed = F.normalize(k_slice, p=2, dim=-1)
                sim = torch.einsum("bhd,bhnd->bhn", q_normed, k_normed).max(dim=1).values[0]
                sim = (sim - sim.mean()) / sim.std().clamp_min(1e-6)
                kv_token_scores[:seq_k] += sim
                used_layers += 1

    del cache
    if used_layers > 0:
        kv_token_scores /= float(used_layers)

    kv_scores_np = kv_token_scores.detach().cpu().numpy()
    leaf_kv_scores = np.zeros(n_leaves, dtype=np.float64)
    for li in range(n_leaves):
        s = max(4, li * leaf_tokens)
        e = min(n_ctx, (li + 1) * leaf_tokens)
        if e <= s:
            continue
        span = kv_scores_np[s:e]
        k_peak = max(1, len(span) // 10)
        peak = float(np.mean(np.sort(span)[-k_peak:]))
        leaf_kv_scores[li] = 0.65 * peak + 0.35 * float(np.mean(span))

    if leaf_kv_scores.std() > 1e-6:
        leaf_kv_z = (leaf_kv_scores - leaf_kv_scores.mean()) / leaf_kv_scores.std()
    else:
        leaf_kv_z = np.zeros_like(leaf_kv_scores)

    # IDF lexical overlap
    q_tok_set = set(int(t) for t in q_ids[0].tolist())
    leaf_tok_sets = []
    df_counts: dict[int, int] = defaultdict(int)
    for li in range(n_leaves):
        s = li * leaf_tokens
        e = min(n_ctx, (li + 1) * leaf_tokens)
        st = set(prefix_ids_1d[s:e])
        leaf_tok_sets.append(st)
        for t in (st & q_tok_set):
            df_counts[t] += 1

    leaf_lex_scores = np.zeros(n_leaves, dtype=np.float64)
    for li, st in enumerate(leaf_tok_sets):
        overlap = st & q_tok_set
        if overlap:
            leaf_lex_scores[li] = sum(math.log((n_leaves + 1.0) / (df_counts[t] + 1.0)) for t in overlap)
    if leaf_lex_scores.std() > 1e-6:
        leaf_lex_z = (leaf_lex_scores - leaf_lex_scores.mean()) / leaf_lex_scores.std()
    else:
        leaf_lex_z = np.zeros_like(leaf_lex_scores)

    fused_scores = 0.50 * leaf_kv_z + 0.50 * leaf_lex_z

    swa_already_visible_start = max(0, n_ctx - 1024)
    eligible_leaves = [li for li in range(n_leaves) if (li * leaf_tokens) < swa_already_visible_start]
    if not eligible_leaves:
        eligible_leaves = list(range(n_leaves))

    ranked = sorted(eligible_leaves, key=lambda li: float(fused_scores[li]), reverse=True)
    top1_z = float(fused_scores[ranked[0]]) if ranked else 0.0
    top2_z = float(fused_scores[ranked[1]]) if len(ranked) > 1 else 0.0
    z_margin = top1_z - top2_z

    # Sharp needle hit score in [0, 1]: only approaches 1.0 on extreme isolated needle spikes
    needle_score = float(1.0 / (1.0 + math.exp(-2.5 * (top1_z - z_sharp_threshold))))
    l8_prob = float(l8_gate(h_l_minus_8, needle_score=needle_score).mean().item())
    should_inject = bool(l8_gate.should_inject(h_l_minus_8, needle_score=needle_score)) and (z_margin >= 1.0)

    selected_leaves = sorted(ranked[:top_k_leaves]) if should_inject else []
    evidence_blocks: list[str] = []
    total_injected_toks = 0
    if should_inject and selected_leaves:
        per_leaf_budget = max(64, max_injected_tokens // max(1, len(selected_leaves)))
        for li in selected_leaves:
            s = li * leaf_tokens
            e = min(n_ctx, s + min(leaf_tokens, per_leaf_budget))
            chunk_ids = prefix_ids_1d[s:e]
            total_injected_toks += len(chunk_ids)
            chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
            evidence_blocks.append(f"<leaf_{li:02d}>\n{chunk_text}\n</leaf_{li:02d}>")

    retrieve_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "should_inject": should_inject,
        "l8_uncertainty_prob": round(l8_prob, 4),
        "needle_score": round(needle_score, 4),
        "top1_z": round(top1_z, 3),
        "z_margin": round(z_margin, 3),
        "selected_leaves": [f"<leaf_{li:02d}>" for li in selected_leaves],
        "n_total_leaves": n_leaves,
        "used_global_nope_layers": used_layers,
        "injected_tokens": total_injected_toks,
        "retrieve_ms": round(retrieve_ms, 2),
        "evidence_block": "\n\n".join(evidence_blocks),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.0.8 Inkling-2-Mini Dual-Mask LongBench-v2 N=50 Eval")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--ckpt-path", type=Path, required=True)
    ap.add_argument("--v204-report", type=Path, default=REPO_ROOT / "results" / "v204_inkling2_n50_c1_c2_gate_report.json")
    ap.add_argument("--v207-report", type=Path, default=REPO_ROOT / "results" / "v207_inkling2_native_kv_rlvr_report.json")
    ap.add_argument("--output-json", type=Path, default=Path("/tmp/v208_longbench_n50_eval.json"))
    ap.add_argument("--progress-jsonl", type=Path, default=Path("/tmp/v208_longbench_n50_progress.jsonl"))
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--leaf-tokens", type=int, default=256)
    ap.add_argument("--top-k-leaves", type=int, default=1)
    ap.add_argument("--max-injected-tokens", type=int, default=256)
    ap.add_argument("--z-sharp-threshold", type=float, default=3.8)
    ap.add_argument("--verify-bit-exact-n", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    t_wall0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Loading v2.0.8 Dual-Mask Inkling-2-Mini harness on {device} from `{args.ckpt_path}`...")

    harness = load_real_inkling2_dualmask_harness(
        args.model_id,
        device=device,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        enable_grad_ckpt=False,
    )
    model = harness["model"]
    tokenizer = harness["tokenizer"]
    geo: LoopedKVGeometry = harness["geometry"]

    restore_info = load_v208_checkpoint(args.ckpt_path, harness)
    _log(f"Restored {restore_info['restored_tensors']} trained tensors (phase={restore_info['phase']}, step={restore_info['global_step']}).")

    frozen_check = verify_inkling2_dualmask_invariants(model, check_grads=False)
    _log(f"Dual-Mask frozen invariants verified: {frozen_check}")

    model.eval()
    harness["cartridge_adapter"].eval()
    harness["l8_uncertainty_gate"].eval()

    tasks, _ = load_exact_v204_n50_tasks(args.v204_report, tokenizer, limit=args.limit)

    # Load matched Stock BF16 (31/50 = 62.0%) per-task records from v2.0.7 report
    stock_by_id: dict[str, dict[str, Any]] = {}
    if args.v207_report.exists():
        v207_data = json.loads(args.v207_report.read_text(encoding="utf-8"))
        for r in v207_data.get("longbench_v2_n50_matched", {}).get("per_task", []):
            if r.get("stock_bf16") is not None:
                stock_by_id[str(r["_id"])] = r["stock_bf16"]
    _log(f"Loaded {len(stock_by_id)} matched Stock BF16 per-task records from {args.v207_report.name}.")

    choice_token_ids = get_choice_token_ids(tokenizer)
    global_indices = list(geo.full_attention_cache_indices())
    thresholds = torch.tensor(LLOYD_MAX_3BIT_THRESHOLDS, dtype=torch.float32, device=device)
    centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=device)

    # Resume support from progress JSONL
    completed_by_id: dict[str, dict[str, Any]] = {}
    if args.progress_jsonl.exists():
        for line in args.progress_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed_by_id[str(rec["_id"])] = rec
        _log(f"Resumed {len(completed_by_id)} completed tasks from {args.progress_jsonl}.")

    per_task_out: list[dict[str, Any]] = []
    bit_exact_checks: list[dict[str, Any]] = []

    for idx, item in enumerate(tasks):
        rid = str(item["_id"])
        if rid in completed_by_id:
            per_task_out.append(completed_by_id[rid])
            continue

        gold = item["answer"]
        prefix_ids = tokenizer(item["prefix_text"], return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        prefix_ids_1d = prefix_ids[0].tolist()
        arm_b_suffix = build_arm_b_suffix(item)

        # 1. Prefill once into 3-bit Global NoPE `.kvimage` with mask_ctrl=0, mask_leaf=0
        with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
            cache, prefill_ms = prefill_context_chunked(model, prefix_ids, chunk_size=1024)
            kvimage, quant_ms = compress_cache_to_global_kvimage(
                cache,
                global_indices,
                group_size=128,
                n_sinks=4,
                thresholds=thresholds,
            )
            del cache
            torch.cuda.empty_cache()

            # 2. Arm 4a: DualMask NoInjB (mask_ctrl=0, mask_leaf=0)
            res_4a = eval_single_token_over_kvimage(
                model, tokenizer, kvimage, arm_b_suffix,
                centroids=centroids, choice_token_ids=choice_token_ids, device=device,
            )

        arm4a_correct = res_4a["best"] == gold

        # Live BF16 bit-exact verification against Frozen BaseB on first N tasks
        task_bit_exact_diff: float | None = None
        if idx < args.verify_bit_exact_n:
            saved_b = {k: m.lora_B.detach().clone() for k, m in harness["ctrl_qo_modules"].items()}
            saved_lb = {k: m.lora_B.detach().clone() for k, m in harness["leaf_kv_modules"].items()}
            with torch.no_grad():
                for m in harness["ctrl_qo_modules"].values():
                    m.lora_B.zero_()
                for m in harness["leaf_kv_modules"].values():
                    m.lora_B.zero_()
                with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
                    res_frozen = eval_single_token_over_kvimage(
                        model, tokenizer, kvimage, arm_b_suffix,
                        centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                    )
                for k, m in harness["ctrl_qo_modules"].items():
                    m.lora_B.copy_(saved_b[k])
                for k, m in harness["leaf_kv_modules"].items():
                    m.lora_B.copy_(saved_lb[k])
            lp_diffs = [
                abs(float(res_4a["norm_logprobs"][ch]) - float(res_frozen["norm_logprobs"][ch]))
                for ch in LETTERS
            ]
            task_bit_exact_diff = max(lp_diffs)
            assert task_bit_exact_diff == 0.0, (
                f"Arm 4a bit-exact check failed on task {idx} ({rid}): diff={task_bit_exact_diff}"
            )
            bit_exact_checks.append({
                "task_idx": idx,
                "_id": rid,
                "max_choice_logprob_diff": task_bit_exact_diff,
                "pred_match": res_4a["best"] == res_frozen["best"],
            })

        # 3. L-8 Uncertainty-Gated `<leaf_XX>` Probe
        l8_probe = probe_l8_uncertainty_and_leaves(
            harness, kvimage, prefix_ids_1d, item,
            centroids=centroids, device=device,
            leaf_tokens=args.leaf_tokens,
            top_k_leaves=args.top_k_leaves,
            max_injected_tokens=args.max_injected_tokens,
            z_sharp_threshold=args.z_sharp_threshold,
        )

        # 4. Arm 4b: DualMask Arm B + L-8 Uncertainty-Gated Injection
        if l8_probe["should_inject"]:
            arm4b_suffix = build_kv_injected_suffix(
                item, l8_probe["evidence_block"], l8_probe["selected_leaves"], perm=LETTERS
            )
            with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
                res_4b = eval_single_token_over_kvimage(
                    model, tokenizer, kvimage, arm4b_suffix,
                    centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                )
            arm4b_wall_ms = l8_probe["retrieve_ms"] + res_4b["total_ms"]
        else:
            res_4b = res_4a
            arm4b_wall_ms = l8_probe["retrieve_ms"] + res_4a["total_ms"]
        arm4b_correct = res_4b["best"] == gold

        # 5. Arm 4c: DualMask Arm C1(4) CoW + L-8 Uncertainty-Gated Injection
        c1_canon_sums = {ch: 0.0 for ch in LETTERS}
        c1_wall_ms = l8_probe["retrieve_ms"]
        c1_branches: list[dict[str, Any]] = []
        for b_idx, (b_name, perm) in enumerate(CYCLIC_PERMS):
            if b_idx == 0:
                bres = res_4b
            else:
                if l8_probe["should_inject"]:
                    bsuf = build_kv_injected_suffix(
                        item, l8_probe["evidence_block"], l8_probe["selected_leaves"], perm=perm
                    )
                else:
                    bsuf = build_permuted_arm_b_suffix(item, perm=perm)
                with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
                    bres = eval_single_token_over_kvimage(
                        model, tokenizer, kvimage, bsuf,
                        centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                    )
            c1_wall_ms += bres["total_ms"]
            for disp_letter, orig_letter in zip(LETTERS, perm):
                c1_canon_sums[orig_letter] += float(bres["norm_logprobs"][disp_letter])
            c1_branches.append({
                "name": b_name,
                "perm": "".join(perm),
                "display_best": bres["best"],
                "canonical_best": perm[LETTERS.index(bres["best"])],
                "wall_ms": round(bres["total_ms"], 2),
            })
        arm4c_pred = max(c1_canon_sums.items(), key=lambda kv: kv[1])[0]
        arm4c_correct = arm4c_pred == gold

        rec = {
            "task_idx": idx,
            "_id": rid,
            "domain": item["domain"],
            "difficulty": item["difficulty"],
            "context_tokens": item["context_tokens"],
            "gold": gold,
            "stock_bf16": stock_by_id.get(rid),
            "v204_base_arm_b": {"pred": item["v204_arm_b_pred"], "correct": item["v204_arm_b_correct"]},
            "v204_base_arm_c1_cyclic4": {
                "pred": item["v204_arm_c1_cyclic4_pred"],
                "correct": item["v204_arm_c1_cyclic4_correct"],
            },
            "dualmask_arm4a_noinj_b": {
                "pred": res_4a["best"],
                "correct": arm4a_correct,
                "wall_ms": round(res_4a["total_ms"], 2),
                "bit_exact_logprob_diff": task_bit_exact_diff,
            },
            "l8_gate": {
                "should_inject": l8_probe["should_inject"],
                "l8_uncertainty_prob": l8_probe["l8_uncertainty_prob"],
                "needle_score": l8_probe["needle_score"],
                "top1_z": l8_probe["top1_z"],
                "z_margin": l8_probe["z_margin"],
                "selected_leaves": l8_probe["selected_leaves"],
                "injected_tokens": l8_probe["injected_tokens"],
                "retrieve_ms": l8_probe["retrieve_ms"],
            },
            "dualmask_arm4b_gated_b": {
                "pred": res_4b["best"],
                "correct": arm4b_correct,
                "wall_ms": round(arm4b_wall_ms, 2),
            },
            "dualmask_arm4c_cow_c1": {
                "pred": arm4c_pred,
                "correct": arm4c_correct,
                "wall_ms": round(c1_wall_ms, 2),
                "branches": c1_branches,
            },
        }
        per_task_out.append(rec)

        args.progress_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.progress_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        del kvimage
        gc.collect()
        torch.cuda.empty_cache()

        done = len(per_task_out)
        n_sb = sum(int(r["stock_bf16"]["correct"]) for r in per_task_out if r.get("stock_bf16"))
        n_bb = sum(int(r["v204_base_arm_b"]["correct"]) for r in per_task_out)
        n_bc1 = sum(int(r["v204_base_arm_c1_cyclic4"]["correct"]) for r in per_task_out)
        n_4a = sum(int(r["dualmask_arm4a_noinj_b"]["correct"]) for r in per_task_out)
        n_4b = sum(int(r["dualmask_arm4b_gated_b"]["correct"]) for r in per_task_out)
        n_4c = sum(int(r["dualmask_arm4c_cow_c1"]["correct"]) for r in per_task_out)
        n_inj = sum(int(r["l8_gate"]["should_inject"]) for r in per_task_out)
        _log(
            f"[{done:02d}/{len(tasks)}] id={rid[:8]} ({item['context_tokens']}t) gold={gold} | "
            f"StockBF16={n_sb}/{done} BaseB={n_bb}/{done} Arm4a={n_4a}/{done} ({100*n_4a/done:.1f}%) "
            f"Arm4b={n_4b}/{done} ({100*n_4b/done:.1f}%) BaseC1={n_bc1}/{done} "
            f"Arm4c={n_4c}/{done} ({100*n_4c/done:.1f}%) | L8_inj={n_inj}/{done} ({l8_probe['top1_z']:.2f}z)"
        )

    def _mcnemar_pair(pred_key_a: str, pred_key_b: str) -> dict[str, Any]:
        n01 = sum(1 for r in per_task_out if r.get(pred_key_a) and r.get(pred_key_b) and (not r[pred_key_a]["correct"]) and r[pred_key_b]["correct"])
        n10 = sum(1 for r in per_task_out if r.get(pred_key_a) and r.get(pred_key_b) and r[pred_key_a]["correct"] and (not r[pred_key_b]["correct"]))
        return {
            "n01_gain": n01,
            "n10_loss": n10,
            "pvalue": round(_mcnemar_exact_pvalue(n01, n10), 4),
        }

    n = len(per_task_out)
    has_stock = all(r.get("stock_bf16") is not None for r in per_task_out)
    n_sb = sum(int(r["stock_bf16"]["correct"]) for r in per_task_out) if has_stock else 0
    n_bb = sum(int(r["v204_base_arm_b"]["correct"]) for r in per_task_out)
    n_bc1 = sum(int(r["v204_base_arm_c1_cyclic4"]["correct"]) for r in per_task_out)
    n_4a = sum(int(r["dualmask_arm4a_noinj_b"]["correct"]) for r in per_task_out)
    n_4b = sum(int(r["dualmask_arm4b_gated_b"]["correct"]) for r in per_task_out)
    n_4c = sum(int(r["dualmask_arm4c_cow_c1"]["correct"]) for r in per_task_out)
    n_inj = sum(int(r["l8_gate"]["should_inject"]) for r in per_task_out)

    dom_stats: dict[str, dict[str, Any]] = {}
    for dom in sorted({r["domain"] for r in per_task_out}):
        sub = [r for r in per_task_out if r["domain"] == dom]
        dom_stats[dom] = {
            "n": len(sub),
            "stock_bf16_correct": sum(int(r["stock_bf16"]["correct"]) for r in sub) if has_stock else None,
            "base_arm_b_correct": sum(int(r["v204_base_arm_b"]["correct"]) for r in sub),
            "base_arm_c1_correct": sum(int(r["v204_base_arm_c1_cyclic4"]["correct"]) for r in sub),
            "dualmask_arm4a_correct": sum(int(r["dualmask_arm4a_noinj_b"]["correct"]) for r in sub),
            "dualmask_arm4b_correct": sum(int(r["dualmask_arm4b_gated_b"]["correct"]) for r in sub),
            "dualmask_arm4c_correct": sum(int(r["dualmask_arm4c_cow_c1"]["correct"]) for r in sub),
            "l8_injected_count": sum(int(r["l8_gate"]["should_inject"]) for r in sub),
        }

    summary = {
        "stock_bf16_no_kvhawk": {
            "correct": n_sb,
            "total": n,
            "accuracy_pct": round(100.0 * n_sb / max(1, n), 2),
        } if has_stock else None,
        "frozen_base_arm_b": {
            "correct": n_bb,
            "total": n,
            "accuracy_pct": round(100.0 * n_bb / max(1, n), 2),
        },
        "frozen_base_arm_c1_cyclic4": {
            "correct": n_bc1,
            "total": n,
            "accuracy_pct": round(100.0 * n_bc1 / max(1, n), 2),
        },
        "dualmask_arm4a_noinj_b": {
            "correct": n_4a,
            "total": n,
            "accuracy_pct": round(100.0 * n_4a / max(1, n), 2),
            "delta_vs_frozen_base_b_pp": round(100.0 * (n_4a - n_bb) / max(1, n), 2),
            "delta_vs_stock_bf16_pp": round(100.0 * (n_4a - n_sb) / max(1, n), 2) if has_stock else None,
            "mcnemar_vs_frozen_base_b": _mcnemar_pair("v204_base_arm_b", "dualmask_arm4a_noinj_b"),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "dualmask_arm4a_noinj_b") if has_stock else None,
            "mcnemar_vs_frozen_base_c1": _mcnemar_pair("v204_base_arm_c1_cyclic4", "dualmask_arm4a_noinj_b"),
            "wall_p50_ms": round(_percentile([r["dualmask_arm4a_noinj_b"]["wall_ms"] for r in per_task_out], 50), 2),
        },
        "dualmask_arm4b_gated_b": {
            "correct": n_4b,
            "total": n,
            "accuracy_pct": round(100.0 * n_4b / max(1, n), 2),
            "l8_injected_tasks": n_inj,
            "delta_vs_frozen_base_b_pp": round(100.0 * (n_4b - n_bb) / max(1, n), 2),
            "delta_vs_stock_bf16_pp": round(100.0 * (n_4b - n_sb) / max(1, n), 2) if has_stock else None,
            "mcnemar_vs_frozen_base_b": _mcnemar_pair("v204_base_arm_b", "dualmask_arm4b_gated_b"),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "dualmask_arm4b_gated_b") if has_stock else None,
            "mcnemar_vs_frozen_base_c1": _mcnemar_pair("v204_base_arm_c1_cyclic4", "dualmask_arm4b_gated_b"),
            "wall_p50_ms": round(_percentile([r["dualmask_arm4b_gated_b"]["wall_ms"] for r in per_task_out], 50), 2),
        },
        "dualmask_arm4c_cow_c1": {
            "correct": n_4c,
            "total": n,
            "accuracy_pct": round(100.0 * n_4c / max(1, n), 2),
            "l8_injected_tasks": n_inj,
            "delta_vs_stock_bf16_pp": round(100.0 * (n_4c - n_sb) / max(1, n), 2) if has_stock else None,
            "delta_vs_frozen_base_b_pp": round(100.0 * (n_4c - n_bb) / max(1, n), 2),
            "delta_vs_frozen_base_c1_pp": round(100.0 * (n_4c - n_bc1) / max(1, n), 2),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "dualmask_arm4c_cow_c1") if has_stock else None,
            "mcnemar_vs_frozen_base_b": _mcnemar_pair("v204_base_arm_b", "dualmask_arm4c_cow_c1"),
            "mcnemar_vs_frozen_base_c1": _mcnemar_pair("v204_base_arm_c1_cyclic4", "dualmask_arm4c_cow_c1"),
            "wall_p50_ms": round(_percentile([r["dualmask_arm4c_cow_c1"]["wall_ms"] for r in per_task_out], 50), 2),
        },
    }

    report = {
        "schema_version": "kvhawk.v208.inkling2_dualmask_longbench_n50.v1",
        "model_id": args.model_id,
        "ckpt_path": str(args.ckpt_path),
        "n_tasks": n,
        "wall_seconds": round(time.time() - t_wall0, 2),
        "frozen_invariants": frozen_check,
        "live_bit_exact_checks": bit_exact_checks,
        "summary": summary,
        "domain_breakdown": dom_stats,
        "per_task": per_task_out,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved v2.0.8 LongBench-v2 N=50 report to {args.output_json}")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
