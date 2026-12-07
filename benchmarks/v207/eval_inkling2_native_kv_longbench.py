#!/usr/bin/env python3
"""KVHawk v2.0.7 Step 3 — Live `LongBench-v2` N=50 Before vs After Proof for KV-Native `Inkling-2-Mini`.

Evaluates our newly trained KVHawk-Native `thinkingmachines/Inkling-2-Mini`
(`final_inkling2_native_kv.pt`: Q/O LoRA + `q_norm` + `G1` Post-SDPA Head-Router +
`CartridgeHop2Adapter` on all 8 Global NoPE virtual layers `[5, 11, 17, 23, 29, 35, 41, 47]` +
`L-8` Dual Interrupt Probe, with 100% frozen W_K/W_V/short-conv/K-V gates/MoE) on the
EXACT SAME N=50 stratified `zai-org/LongBench-v2` slice from v2.0.4
(`results/v204_inkling2_n50_c1_c2_gate_report.json`):

  - Base v2.0.4 Reference (from report):
      * Base Arm B (Single-Pass 3-bit Global NoPE `.kvimage`): 60.0% (30/50)
      * Base Arm C1(4) (4-Branch Cyclic Option Permutation):   66.0% (33/50)

  - KV-Native Trained Arms (evaluated live on G4 96GB / H100 80GB):
      1. Trained Arm B (No Injection — zero-forgetting check):
         Verifies SFT->RLVR training causes zero catastrophic forgetting on base LongBench-v2.
      2. KV-Native Trained Arm B (+ CartridgeHop2Adapter + Inter-Loop `<leaf_XX>` SWA-1024 Injection):
         Uses the model's OWN 8 Global NoPE KV layers `[5, 11, 17, 23, 29, 35, 41, 47]` +
         trained `CartridgeHop2Adapter` to score 256-token `<leaf_XX>` spans from the hydrated
         3-bit `.kvimage`, selects the top-K evidence leaves (`<= 768` tokens), and injects them
         into the SWA-1024 local window so ALL 48/48 virtual layers attend directly to them.
      3. KV-Native Trained Arm C1(4) (+ 4-Branch Cyclic Option Permutation + `<leaf_XX>` SWA-1024 Injection):
         Combines programmatic KV `<leaf_XX>` SWA-1024 injection with 4-branch cyclic option
         permutation (`ABCD`, `BCDA`, `CDAB`, `DABC`) over the shared 3-bit `.kvimage`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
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
for _p in (REPO_ROOT / "src", REPO_ROOT / "benchmarks" / "v204", REPO_ROOT / "benchmarks" / "v206", REPO_ROOT / "benchmarks" / "v202"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_inkling2_n50_c1_c2_gate import (  # noqa: E402
    CYCLIC_PERMS,
    DATASET_ID,
    FALLBACK_DATASET_ID,
    LETTERS,
    MODEL_ID,
    _format_choices,
    _mcnemar_exact_pvalue,
    _percentile,
    build_arm_b_suffix,
    build_context_prefix,
    compress_cache_to_global_kvimage,
    eval_single_token_over_kvimage,
    get_choice_token_ids,
    hydrate_kvimage_to_cache,
    prefill_context_chunked,
    score_4way_choices,
)
from kvhawk.looped_kv_adapter import (  # noqa: E402
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
    LoopedKVGeometry,
)
from kvhawk.world_state.gated_attention import ExecMode  # noqa: E402
from train_inkling2_v205_pipeline import (  # noqa: E402
    INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS,
    load_real_inkling2_harness,
    load_v206_checkpoint,
    verify_inkling2_frozen_invariants,
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v207-longbench-n50 {ts}] {msg}", flush=True)


def load_exact_v204_n50_tasks(
    v204_report_path: Path,
    tokenizer: Any,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the EXACT SAME N=50 LongBench-v2 tasks (matched by `_id`) from v2.0.4 report."""
    from datasets import load_dataset

    v204_report = json.loads(v204_report_path.read_text(encoding="utf-8"))
    per_task = v204_report["per_task"]
    if limit is not None:
        per_task = per_task[:limit]

    target_ids = [str(t["_id"]) for t in per_task]
    target_set = set(target_ids)
    base_by_id = {str(t["_id"]): t for t in per_task}

    ds = None
    for dsid in (DATASET_ID, FALLBACK_DATASET_ID):
        try:
            _log(f"Loading dataset `{dsid}` to match {len(target_ids)} exact v2.0.4 `_id`s...")
            ds = load_dataset(dsid, split="train")
            break
        except Exception as e:
            _log(f"Failed to load `{dsid}`: {e}")
    if ds is None:
        raise RuntimeError("Could not load LongBench-v2 dataset.")

    rows_by_id: dict[str, dict[str, Any]] = {}
    for row in ds:
        rid = str(row.get("_id", ""))
        if rid in target_set:
            rows_by_id[rid] = row
            if len(rows_by_id) == len(target_set):
                break

    missing = [rid for rid in target_ids if rid not in rows_by_id]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} task IDs from LongBench-v2: {missing[:5]}")

    tasks: list[dict[str, Any]] = []
    for task_idx, rid in enumerate(target_ids):
        row = rows_by_id[rid]
        base = base_by_id[rid]
        ctx = str(row.get("context", "") or "")
        prefix = build_context_prefix(ctx)
        p_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        tasks.append({
            "task_idx": task_idx,
            "_id": rid,
            "domain": str(row.get("domain", base.get("domain", "Unknown"))),
            "sub_domain": str(row.get("sub_domain", base.get("sub_domain", "Unknown"))),
            "difficulty": str(row.get("difficulty", base.get("difficulty", "unknown"))),
            "question": str(row["question"]),
            "choice_A": str(row["choice_A"]),
            "choice_B": str(row["choice_B"]),
            "choice_C": str(row["choice_C"]),
            "choice_D": str(row["choice_D"]),
            "answer": str(row["answer"]).strip().upper(),
            "context": ctx,
            "prefix_text": prefix,
            "context_tokens": len(p_ids),
            "v204_arm_b_correct": bool(base["arm_b"]["correct"]),
            "v204_arm_b_pred": str(base["arm_b"]["pred"]),
            "v204_arm_c1_cyclic4_correct": bool(base["arm_c1"]["cyclic4_correct"]),
            "v204_arm_c1_cyclic4_pred": str(base["arm_c1"]["cyclic4_pred"]),
        })
    _log(f"Matched {len(tasks)}/{len(target_ids)} exact v2.0.4 LongBench-v2 tasks.")
    return tasks, v204_report


def retrieve_top_evidence_leaves_from_kv(
    model: Any,
    tokenizer: Any,
    cartridge_adapter: Any,
    kvimage: Any,
    prefix_ids_1d: list[int],
    item: dict[str, Any],
    *,
    centroids: torch.Tensor,
    device: torch.device,
    leaf_tokens: int = 256,
    top_k_leaves: int = 3,
    max_injected_tokens: int = 720,
) -> dict[str, Any]:
    """Programmatic KV Manipulation: Inter-Loop `<leaf_XX>` retrieval over the 8 Global NoPE KV layers.

    1. Runs a fast question+choices forward pass (zero document re-prefill!) while hooking
       the Global NoPE attention `q_proj` (with trained LoRA) to capture query vectors `Q_l`.
    2. Hydrates the 8 Global NoPE Keys `K_l` from the 3-bit `.kvimage` and applies our trained
       `CartridgeHop2Adapter` residual transformation to `K_l`.
    3. Scores every `<leaf_XX>` span (`leaf_tokens=256`) using Global NoPE `Q·K` attention
       energy across all 8 Global NoPE virtual layers `[5, 11, 17, 23, 29, 35, 41, 47]`,
       combined with exact token-frequency specificity over the question/choices.
    4. Returns the top-K non-overlapping `<leaf_XX>` spans (ordered chronologically, <= 720 tokens)
       ready for direct SWA-1024 local window injection so all 48/48 virtual layers see them.
    """
    t0 = time.perf_counter()
    n_ctx = len(prefix_ids_1d)
    n_leaves = max(1, math.ceil(n_ctx / leaf_tokens))

    # Build compact query prompt for Global NoPE Q-probe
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

    # Capture Q projections from the physical layers that correspond to Global NoPE virtual layers
    # In Inkling-2-Mini (24 physical layers -> 48 virtual layers), every 6th layer (5, 11, 17, 23) is Global NoPE.
    captured_q: list[torch.Tensor] = []
    hooks = []
    backbone = getattr(model, "model", model)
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
        with torch.no_grad():
            _ = model(input_ids=q_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    # Score every document position t in [0, n_ctx) using hydrated Global NoPE Keys + CartridgeHop2Adapter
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
        # k_layer: (1, H_kv, N, D)
        seq_k = min(n_ctx, int(k_layer.shape[2]))
        k_slice = k_layer[:, :, :seq_k, :].float()
        v_slice = v_layer[:, :, :seq_k, :].float() if v_layer is not None else k_slice

        # Apply trained CartridgeHop2Adapter to Global NoPE K/V!
        if cartridge_adapter is not None and v_layer_idx in getattr(cartridge_adapter, "global_kv_layers", ()):
            with torch.no_grad():
                cartridge_adapter.reset_page_tracking()
                k_trans, _ = cartridge_adapter(v_layer_idx, k_slice, v_slice, page_id=g_idx_pos)
            k_slice = k_trans.float()

        h_kv = int(k_slice.shape[1])
        head_dim = int(k_slice.shape[3])

        if g_idx_pos < len(captured_q):
            q_raw = captured_q[g_idx_pos]  # (1, T_q, H_q * D)
            h_q = q_raw.shape[-1] // head_dim
            if h_q > 0 and h_q % h_kv == 0:
                q_heads = q_raw.view(1, q_raw.shape[1], h_q, head_dim).transpose(1, 2)  # (1, H_q, T_q, D)
                # Pool Q across GQA groups to match H_kv and mean across query tokens
                gqa = h_q // h_kv
                q_grouped = q_heads.view(1, h_kv, gqa, q_raw.shape[1], head_dim).mean(dim=(2, 3))  # (1, H_kv, D)
                q_normed = F.normalize(q_grouped, p=2, dim=-1)
                k_normed = F.normalize(k_slice, p=2, dim=-1)  # (1, H_kv, seq_k, D)
                # Cosine attention energy per token across all KV heads
                sim = torch.einsum("bhd,bhnd->bhn", q_normed, k_normed).max(dim=1).values[0]  # (seq_k,)
                # Z-score normalize per layer so all 8 Global NoPE layers contribute equally
                sim = (sim - sim.mean()) / sim.std().clamp_min(1e-6)
                kv_token_scores[:seq_k] += sim
                used_layers += 1

    del cache
    if used_layers > 0:
        kv_token_scores /= float(used_layers)

    # Aggregate token scores into `<leaf_00>`..`<leaf_{n_leaves-1}>` spans (skip first 4 sink tokens)
    kv_scores_np = kv_token_scores.detach().cpu().numpy()
    leaf_kv_scores = np.zeros(n_leaves, dtype=np.float64)
    for li in range(n_leaves):
        s = max(4, li * leaf_tokens)
        e = min(n_ctx, (li + 1) * leaf_tokens)
        if e <= s:
            continue
        span = kv_scores_np[s:e]
        # Top-10% peak + mean captures sharp needle hits inside each leaf
        k_peak = max(1, len(span) // 10)
        peak = float(np.mean(np.sort(span)[-k_peak:]))
        leaf_kv_scores[li] = 0.65 * peak + 0.35 * float(np.mean(span))

    # Standardize KV leaf scores
    if leaf_kv_scores.std() > 1e-6:
        leaf_kv_z = (leaf_kv_scores - leaf_kv_scores.mean()) / leaf_kv_scores.std()
    else:
        leaf_kv_z = np.zeros_like(leaf_kv_scores)

    # Lightweight IDF-weighted token overlap over prefix_ids_1d to complement Global NoPE Q·K
    # (captures exact rare entities/numbers/identifiers inside each leaf without external models)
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

    # Fused Global NoPE KV + lexical specificity score
    fused_scores = 0.50 * leaf_kv_z + 0.50 * leaf_lex_z

    # Select top-K leaves (avoiding the final 1024 tokens which are ALREADY inside the SWA-1024 window!)
    swa_already_visible_start = max(0, n_ctx - 1024)
    eligible_leaves = [
        li for li in range(n_leaves)
        if (li * leaf_tokens) < swa_already_visible_start
    ]
    if not eligible_leaves:
        eligible_leaves = list(range(n_leaves))

    ranked = sorted(eligible_leaves, key=lambda li: float(fused_scores[li]), reverse=True)
    selected_leaves = sorted(ranked[:top_k_leaves])  # Keep chronological order for coherent reading

    # Decode verbatim leaf passages within strict SWA-1024 budget (`<= max_injected_tokens`)
    per_leaf_budget = max(64, max_injected_tokens // max(1, len(selected_leaves)))
    evidence_blocks: list[str] = []
    total_injected_toks = 0
    for li in selected_leaves:
        s = li * leaf_tokens
        e = min(n_ctx, s + min(leaf_tokens, per_leaf_budget))
        chunk_ids = prefix_ids_1d[s:e]
        total_injected_toks += len(chunk_ids)
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
        evidence_blocks.append(f"<leaf_{li:02d}>\n{chunk_text}\n</leaf_{li:02d}>")

    retrieve_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "selected_leaves": [f"<leaf_{li:02d}>" for li in selected_leaves],
        "n_total_leaves": n_leaves,
        "used_global_nope_layers": used_layers,
        "injected_tokens": total_injected_toks,
        "retrieve_ms": round(retrieve_ms, 2),
        "evidence_block": "\n\n".join(evidence_blocks),
    }


def build_kv_injected_suffix(
    item: dict[str, Any],
    evidence_block: str,
    selected_leaves: list[str],
    perm: tuple[str, str, str, str] = LETTERS,
) -> str:
    """Build SWA-1024 evidence-injected suffix over the hydrated 3-bit Global NoPE `.kvimage`."""
    leaf_tag = ",".join(selected_leaves)
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"[KVHawk <ground>{leaf_tag} SWA-1024 Evidence Window]\n"
        f"{evidence_block}\n\n"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, perm)}\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
        "<|end_message|><|message_model|><|content_text|>"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.0.7 Inkling-2-Mini Native KV LongBench-v2 N=50 Eval")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--ckpt-path", type=Path, required=True)
    ap.add_argument("--v204-report", type=Path, default=REPO_ROOT / "results" / "v204_inkling2_n50_c1_c2_gate_report.json")
    ap.add_argument("--output-json", type=Path, default=Path("/tmp/v207_longbench_n50_eval.json"))
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--leaf-tokens", type=int, default=256)
    ap.add_argument("--top-k-leaves", type=int, default=3)
    ap.add_argument("--max-injected-tokens", type=int, default=720)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lora-eval-scale", type=float, default=1.0, help="Optional LoRA scaling during LongBench-v2 QA")
    ap.add_argument("--skip-stock-bf16", action="store_true", help="Skip Stock BF16 (no KVHawk) baseline column")
    args = ap.parse_args()

    t_wall0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Loading KV-Native Inkling-2-Mini harness on {device} from `{args.ckpt_path}`...")

    harness = load_real_inkling2_harness(
        args.model_id,
        device=device,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    model = harness["model"]
    tokenizer = harness["tokenizer"]
    cartridge_adapter = harness["cartridge_adapter"]
    geo: LoopedKVGeometry = harness["geometry"]

    # Snapshot 100% untouched base q_norm weights & LoRA scales BEFORE loading checkpoint
    # so we can evaluate the exact Stock BF16 (no KVHawk, no LoRA, raw BF16 KV cache) baseline.
    base_q_norms = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and ("q_norm" in name or ("q_proj" in name and "norm" in name))
    }
    orig_lora_scales = {k: float(mod.scaling) for k, mod in harness["lora_modules"].items()}

    # Restore trained FP16 LoRA + q_norm + G1 + CartridgeHop2Adapter + L-8 Probe
    from train_gemma4_e2b_phase1_sft import EarlyAdvanceConfig, EarlyAdvanceController
    dummy_ctrl = EarlyAdvanceController(EarlyAdvanceConfig())
    restore_info = load_v206_checkpoint(args.ckpt_path, harness, optimizer=None, controller=dummy_ctrl)
    _log(f"Restored {restore_info['restored_tensors']} trained tensors (phase={restore_info['phase']}, step={restore_info['global_step']}).")

    trained_q_norms = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if name in base_q_norms
    }
    param_map = dict(model.named_parameters())

    def _set_stock_base_mode(is_stock: bool) -> None:
        with torch.no_grad():
            src_norms = base_q_norms if is_stock else trained_q_norms
            for name, tensor in src_norms.items():
                param_map[name].copy_(tensor)
        scale_mult = 0.0 if is_stock else float(args.lora_eval_scale)
        for k, mod in harness["lora_modules"].items():
            mod.scaling = orig_lora_scales[k] * scale_mult

    _set_stock_base_mode(False)

    frozen_check = verify_inkling2_frozen_invariants(model, check_grads=False)
    _log(f"Frozen invariants verified: {frozen_check}")

    model.eval()
    cartridge_adapter.eval()

    tasks, v204_report = load_exact_v204_n50_tasks(args.v204_report, tokenizer, limit=args.limit)
    choice_token_ids = get_choice_token_ids(tokenizer)
    global_indices = list(geo.full_attention_cache_indices())
    thresholds = torch.tensor(LLOYD_MAX_3BIT_THRESHOLDS, dtype=torch.float32, device=device)
    centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=device)

    per_task_out: list[dict[str, Any]] = []
    n_stock_bf16 = 0
    n_base_b = 0
    n_base_c1 = 0
    n_trained_b_noinj = 0
    n_native_b = 0
    n_native_c1 = 0

    stock_bf16_walls: list[float] = []
    stock_bf16_kv_gibs: list[float] = []
    b_noinj_walls: list[float] = []
    native_b_walls: list[float] = []
    native_c1_walls: list[float] = []
    retrieve_walls: list[float] = []

    for idx, item in enumerate(tasks):
        gold = item["answer"]
        prefix_ids = tokenizer(item["prefix_text"], return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        prefix_ids_1d = prefix_ids[0].tolist()
        arm_b_suffix = build_arm_b_suffix(item)

        # 0. Stock BF16 Baseline (NO KVHawk 3-bit quantization, NO LoRA, NO CoW, raw BF16 KV cache)
        stock_bf16_rec: dict[str, Any] | None = None
        if not args.skip_stock_bf16:
            _set_stock_base_mode(True)
            stock_cache, stock_prefill_ms = prefill_context_chunked(model, prefix_ids, chunk_size=1024)
            bf16_bytes = 0
            for layer_c in getattr(stock_cache, "layers", []):
                if getattr(layer_c, "keys", None) is not None:
                    bf16_bytes += int(layer_c.keys.numel() * layer_c.keys.element_size())
                if getattr(layer_c, "values", None) is not None:
                    bf16_bytes += int(layer_c.values.numel() * layer_c.values.element_size())
            bf16_gib = bf16_bytes / (1024 ** 3)
            stock_bf16_kv_gibs.append(bf16_gib)

            suf_ids = tokenizer(arm_b_suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            torch.cuda.synchronize()
            t_sb = time.perf_counter()
            with torch.no_grad():
                out_sb = model(input_ids=suf_ids, cache=stock_cache, use_cache=True)
                logits_sb = out_sb.logits[0, -1, :].detach().float()
            torch.cuda.synchronize()
            sb_fwd_ms = (time.perf_counter() - t_sb) * 1000.0
            sb_best, _, _ = score_4way_choices(logits_sb, choice_token_ids)
            sb_correct = sb_best == gold
            n_stock_bf16 += int(sb_correct)
            stock_bf16_walls.append(sb_fwd_ms)
            stock_bf16_rec = {
                "pred": sb_best,
                "correct": sb_correct,
                "prefill_ms": round(stock_prefill_ms, 2),
                "forward_ms": round(sb_fwd_ms, 2),
                "bf16_kv_gib": round(bf16_gib, 4),
            }
            del stock_cache, out_sb, logits_sb
            torch.cuda.empty_cache()
            _set_stock_base_mode(False)

        # 1. Prefill once into 3-bit Global NoPE `.kvimage` (KV-Native Trained Weights)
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

        # 2. Trained Arm B (No Injection — zero-forgetting check)
        res_b_noinj = eval_single_token_over_kvimage(
            model, tokenizer, kvimage, arm_b_suffix,
            centroids=centroids, choice_token_ids=choice_token_ids, device=device,
        )
        b_noinj_correct = res_b_noinj["best"] == gold

        # 3. Programmatic KV Manipulation: Inter-Loop `<leaf_XX>` Retrieval -> SWA-1024 Injection
        leaf_ret = retrieve_top_evidence_leaves_from_kv(
            model, tokenizer, cartridge_adapter, kvimage, prefix_ids_1d, item,
            centroids=centroids, device=device,
            leaf_tokens=args.leaf_tokens,
            top_k_leaves=args.top_k_leaves,
            max_injected_tokens=args.max_injected_tokens,
        )

        # 4. KV-Native Trained Arm B (+ `<leaf_XX>` SWA-1024 Injection)
        native_b_suffix = build_kv_injected_suffix(
            item, leaf_ret["evidence_block"], leaf_ret["selected_leaves"], perm=LETTERS
        )
        res_native_b = eval_single_token_over_kvimage(
            model, tokenizer, kvimage, native_b_suffix,
            centroids=centroids, choice_token_ids=choice_token_ids, device=device,
        )
        native_b_correct = res_native_b["best"] == gold
        native_b_total_ms = leaf_ret["retrieve_ms"] + res_native_b["total_ms"]

        # 5. KV-Native Trained Arm C1(4) (4-Branch Cyclic Permutation + `<leaf_XX>` SWA-1024 Injection)
        c1_canon_sums = {ch: 0.0 for ch in LETTERS}
        c1_wall_ms = leaf_ret["retrieve_ms"]
        c1_branches: list[dict[str, Any]] = []
        for b_idx, (b_name, perm) in enumerate(CYCLIC_PERMS):
            if b_idx == 0:
                bres = res_native_b
            else:
                bsuf = build_kv_injected_suffix(
                    item, leaf_ret["evidence_block"], leaf_ret["selected_leaves"], perm=perm
                )
                bres = eval_single_token_over_kvimage(
                    model, tokenizer, kvimage, bsuf,
                    centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                )
            c1_wall_ms += bres["total_ms"]
            canon_lp: dict[str, float] = {}
            for disp_letter, orig_letter in zip(LETTERS, perm):
                val = float(bres["norm_logprobs"][disp_letter])
                canon_lp[orig_letter] = val
                c1_canon_sums[orig_letter] += val
            c1_branches.append({
                "name": b_name,
                "perm": "".join(perm),
                "display_best": bres["best"],
                "canonical_best": perm[LETTERS.index(bres["best"])],
                "wall_ms": round(bres["total_ms"], 2),
            })
        native_c1_pred = max(c1_canon_sums.items(), key=lambda kv: kv[1])[0]
        native_c1_correct = native_c1_pred == gold

        n_base_b += int(item["v204_arm_b_correct"])
        n_base_c1 += int(item["v204_arm_c1_cyclic4_correct"])
        n_trained_b_noinj += int(b_noinj_correct)
        n_native_b += int(native_b_correct)
        n_native_c1 += int(native_c1_correct)

        b_noinj_walls.append(res_b_noinj["total_ms"])
        native_b_walls.append(native_b_total_ms)
        native_c1_walls.append(c1_wall_ms)
        retrieve_walls.append(leaf_ret["retrieve_ms"])

        per_task_out.append({
            "task_idx": idx,
            "_id": item["_id"],
            "domain": item["domain"],
            "difficulty": item["difficulty"],
            "context_tokens": item["context_tokens"],
            "gold": gold,
            "stock_bf16": stock_bf16_rec,
            "v204_base_arm_b": {"pred": item["v204_arm_b_pred"], "correct": item["v204_arm_b_correct"]},
            "v204_base_arm_c1_cyclic4": {"pred": item["v204_arm_c1_cyclic4_pred"], "correct": item["v204_arm_c1_cyclic4_correct"]},
            "trained_arm_b_noinj": {
                "pred": res_b_noinj["best"],
                "correct": b_noinj_correct,
                "wall_ms": round(res_b_noinj["total_ms"], 2),
            },
            "leaf_injection": {
                "selected_leaves": leaf_ret["selected_leaves"],
                "n_total_leaves": leaf_ret["n_total_leaves"],
                "used_global_nope_layers": leaf_ret["used_global_nope_layers"],
                "injected_tokens": leaf_ret["injected_tokens"],
                "retrieve_ms": leaf_ret["retrieve_ms"],
            },
            "kv_native_arm_b": {
                "pred": res_native_b["best"],
                "correct": native_b_correct,
                "wall_ms": round(native_b_total_ms, 2),
                "suffix_tokens": res_native_b["suffix_tokens"],
            },
            "kv_native_arm_c1_cyclic4": {
                "pred": native_c1_pred,
                "correct": native_c1_correct,
                "wall_ms": round(c1_wall_ms, 2),
                "branches": c1_branches,
            },
        })

        del kvimage
        gc.collect()
        torch.cuda.empty_cache()

        done = idx + 1
        sb_str = f"StockBF16={n_stock_bf16}/{done} ({100*n_stock_bf16/done:.1f}%) " if not args.skip_stock_bf16 else ""
        _log(
            f"[{done:02d}/{len(tasks)}] id={item['_id'][:8]} ({item['context_tokens']}t) gold={gold} | "
            f"{sb_str}"
            f"BaseB={n_base_b}/{done} ({100*n_base_b/done:.1f}%) "
            f"NoInjB={n_trained_b_noinj}/{done} ({100*n_trained_b_noinj/done:.1f}%) "
            f"NativeB={n_native_b}/{done} ({100*n_native_b/done:.1f}%) "
            f"BaseC1={n_base_c1}/{done} ({100*n_base_c1/done:.1f}%) "
            f"NativeC1={n_native_c1}/{done} ({100*n_native_c1/done:.1f}%) | "
            f"leaves={leaf_ret['selected_leaves']} ({native_b_total_ms:.0f}ms)"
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
    dom_stats: dict[str, dict[str, Any]] = {}
    for dom in sorted({r["domain"] for r in per_task_out}):
        sub = [r for r in per_task_out if r["domain"] == dom]
        dom_stats[dom] = {
            "n": len(sub),
            "stock_bf16_correct": sum(int(r["stock_bf16"]["correct"]) for r in sub) if not args.skip_stock_bf16 else None,
            "base_arm_b_correct": sum(int(r["v204_base_arm_b"]["correct"]) for r in sub),
            "trained_arm_b_noinj_correct": sum(int(r["trained_arm_b_noinj"]["correct"]) for r in sub),
            "kv_native_arm_b_correct": sum(int(r["kv_native_arm_b"]["correct"]) for r in sub),
            "base_arm_c1_cyclic4_correct": sum(int(r["v204_base_arm_c1_cyclic4"]["correct"]) for r in sub),
            "kv_native_arm_c1_cyclic4_correct": sum(int(r["kv_native_arm_c1_cyclic4"]["correct"]) for r in sub),
        }

    summary: dict[str, Any] = {
        "stock_bf16_no_kvhawk": (
            {
                "correct": n_stock_bf16,
                "total": n,
                "accuracy_pct": round(100.0 * n_stock_bf16 / max(1, n), 2),
                "forward_p50_ms": round(_percentile(stock_bf16_walls, 50), 2),
                "mean_bf16_kv_gib": round(float(np.mean(stock_bf16_kv_gibs)), 4) if stock_bf16_kv_gibs else 0.0,
                "peak_bf16_kv_gib": round(float(max(stock_bf16_kv_gibs)), 4) if stock_bf16_kv_gibs else 0.0,
            }
            if not args.skip_stock_bf16
            else None
        ),
        "base_v204_arm_b": {
            "correct": n_base_b,
            "total": n,
            "accuracy_pct": round(100.0 * n_base_b / max(1, n), 2),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "v204_base_arm_b") if not args.skip_stock_bf16 else None,
        },
        "base_v204_arm_c1_cyclic4": {
            "correct": n_base_c1,
            "total": n,
            "accuracy_pct": round(100.0 * n_base_c1 / max(1, n), 2),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "v204_base_arm_c1_cyclic4") if not args.skip_stock_bf16 else None,
        },
        "trained_arm_b_noinj": {
            "correct": n_trained_b_noinj,
            "total": n,
            "accuracy_pct": round(100.0 * n_trained_b_noinj / max(1, n), 2),
            "delta_vs_base_b_pp": round(100.0 * (n_trained_b_noinj - n_base_b) / max(1, n), 2),
            "delta_vs_stock_bf16_pp": round(100.0 * (n_trained_b_noinj - n_stock_bf16) / max(1, n), 2) if not args.skip_stock_bf16 else None,
            "mcnemar_vs_base_b": _mcnemar_pair("v204_base_arm_b", "trained_arm_b_noinj"),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "trained_arm_b_noinj") if not args.skip_stock_bf16 else None,
            "wall_p50_ms": round(_percentile(b_noinj_walls, 50), 2),
        },
        "kv_native_arm_b": {
            "correct": n_native_b,
            "total": n,
            "accuracy_pct": round(100.0 * n_native_b / max(1, n), 2),
            "delta_vs_base_b_pp": round(100.0 * (n_native_b - n_base_b) / max(1, n), 2),
            "delta_vs_stock_bf16_pp": round(100.0 * (n_native_b - n_stock_bf16) / max(1, n), 2) if not args.skip_stock_bf16 else None,
            "mcnemar_vs_base_b": _mcnemar_pair("v204_base_arm_b", "kv_native_arm_b"),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "kv_native_arm_b") if not args.skip_stock_bf16 else None,
            "wall_p50_ms": round(_percentile(native_b_walls, 50), 2),
            "wall_p95_ms": round(_percentile(native_b_walls, 95), 2),
            "retrieve_p50_ms": round(_percentile(retrieve_walls, 50), 2),
        },
        "kv_native_arm_c1_cyclic4": {
            "correct": n_native_c1,
            "total": n,
            "accuracy_pct": round(100.0 * n_native_c1 / max(1, n), 2),
            "delta_vs_base_b_pp": round(100.0 * (n_native_c1 - n_base_b) / max(1, n), 2),
            "delta_vs_base_c1_pp": round(100.0 * (n_native_c1 - n_base_c1) / max(1, n), 2),
            "delta_vs_stock_bf16_pp": round(100.0 * (n_native_c1 - n_stock_bf16) / max(1, n), 2) if not args.skip_stock_bf16 else None,
            "mcnemar_vs_base_b": _mcnemar_pair("v204_base_arm_b", "kv_native_arm_c1_cyclic4"),
            "mcnemar_vs_base_c1": _mcnemar_pair("v204_base_arm_c1_cyclic4", "kv_native_arm_c1_cyclic4"),
            "mcnemar_vs_stock_bf16": _mcnemar_pair("stock_bf16", "kv_native_arm_c1_cyclic4") if not args.skip_stock_bf16 else None,
            "wall_p50_ms": round(_percentile(native_c1_walls, 50), 2),
            "wall_p95_ms": round(_percentile(native_c1_walls, 95), 2),
        },
    }

    report = {
        "schema_version": "kvhawk.v207.inkling2_native_kv_longbench_n50.v1",
        "model_id": args.model_id,
        "ckpt_path": str(args.ckpt_path),
        "n_tasks": n,
        "wall_seconds": round(time.time() - t_wall0, 2),
        "frozen_invariants": frozen_check,
        "summary": summary,
        "domain_breakdown": dom_stats,
        "per_task": per_task_out,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved evaluation report to {args.output_json}")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
