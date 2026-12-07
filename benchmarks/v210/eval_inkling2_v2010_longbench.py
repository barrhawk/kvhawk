#!/usr/bin/env python3
"""KVHawk v2.0.10 Dual-Mask LongBench-v2 Evaluator (Split-Flash + Grouped-MM + Sharding).

Upgrades v2.0.8/v2.0.9 LongBench-v2 evaluation with:
  1. Exact Split-FlashAttention-2 + Near-RelBias-Sink (`install_exact_split_flash_full_attention`),
     `experts_implementation="grouped_mm"`, and `logits_to_keep=1` + `use_base_model` prefill
     ported from `benchmarks/v207/eval_inkling2_longbench_full503.py` (0 OOM retries, ~4.3x faster).
  2. Real Dual-Mask `(mask_ctrl, mask_leaf, seam_pos)` construction for injected leaf spans
     when `l8_probe["should_inject"]` is `True`, while keeping `(None, None, None)` for
     non-injected tasks (`0.0` bit-exact `Arm 4a`).
  3. `--start-idx` / `--end-idx` sharding and `--resume` support for `N=50` and full `503/503`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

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

from eval_inkling2_longbench_full503 import (  # noqa: E402
    install_exact_split_flash_full_attention,
    prefill_context_chunked,
    score_4way_choices,
)
from eval_inkling2_n50_c1_c2_gate import (  # noqa: E402
    CYCLIC_PERMS,
    LETTERS,
    MODEL_ID,
    _format_choices,
    _mcnemar_exact_pvalue,
    _percentile,
    build_arm_b_suffix,
    compress_cache_to_global_kvimage,
    get_choice_token_ids,
    hydrate_kvimage_to_cache,
)
from eval_inkling2_native_kv_longbench import (  # noqa: E402
    load_exact_v204_n50_tasks,
)
from eval_inkling2_v208_longbench_n50 import (  # noqa: E402
    build_permuted_arm_b_suffix,
    probe_l8_uncertainty_and_leaves,
)
from kvhawk.looped_kv_adapter import (  # noqa: E402
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
    LoopedKVGeometry,
)
from kvhawk.world_state.gated_attention import (  # noqa: E402
    CartridgeHop2Adapter,
    KVHawkGatedAttention,
    LMinus8DualInterruptProbe,
)
from kvhawk.world_state.inkling_dual_mask import (  # noqa: E402
    LMinus8UncertaintyGate,
    dual_mask_context,
    freeze_inkling2_dualmask_trunk,
    verify_inkling2_dualmask_invariants,
)
from train_gemma4_e2b_phase1_sft import ModeRoutedKVHawkAttention  # noqa: E402
from train_inkling2_v205_pipeline import INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS  # noqa: E402
from train_inkling2_v208_dualmask import (  # noqa: E402
    _attach_dualmask_to_hf_inkling2,
    load_v208_checkpoint,
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v2010-longbench {ts}] {msg}", flush=True)


def load_real_inkling2_dualmask_eval_harness(
    model_id: str,
    *,
    device: torch.device,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    """Load Inkling-2-Mini BF16 with grouped_mm MoE + Split-FlashAttention-2 + Dual-Mask adapters."""
    from transformers import AutoConfig, AutoTokenizer
    try:
        from transformers import Inkling2LoopForCausalLM
    except ImportError:
        Inkling2LoopForCausalLM = None

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    experts_impl = "eager"
    if Inkling2LoopForCausalLM is not None:
        try:
            model = Inkling2LoopForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map={"": device},
                experts_implementation="grouped_mm",
            )
            experts_impl = "grouped_mm"
        except Exception as exc:
            _log(f"grouped_mm experts_implementation fallback to eager: {exc}")
            model = Inkling2LoopForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map={"": device},
            )
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
            device_map={"": device},
        )

    model.eval()
    backbone = getattr(model, "model", model)
    attach_info = _attach_dualmask_to_hf_inkling2(model, lora_rank=lora_rank, lora_alpha=lora_alpha)
    n_split_flash = install_exact_split_flash_full_attention(model)
    _log(f"Loaded {model_id} | experts={experts_impl} | split_flash_layers={n_split_flash}")

    geo = LoopedKVGeometry.from_hf_config(cfg.to_dict() if hasattr(cfg, "to_dict") else {}, model_id=model_id)
    d_model = int(geo.hidden_size)
    head_dim = int(geo.head_dim)
    num_heads = int(geo.num_attention_heads)
    num_kv_heads = int(geo.num_key_value_heads)

    attn_layers = torch.nn.ModuleList(
        [
            ModeRoutedKVHawkAttention(
                KVHawkGatedAttention(
                    hidden_size=d_model,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    layer_idx=v_idx,
                    is_global=True,
                    sliding_head_dim=head_dim,
                    global_head_dim=head_dim,
                    first_global_layer=5,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                ).to(device=device, dtype=torch.float32)
            ).to(device=device, dtype=torch.float32)
            for v_idx in INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS
        ]
    )
    cartridge_adapter = CartridgeHop2Adapter(
        head_dim=head_dim,
        rank=lora_rank,
        global_kv_layers=INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS,
        unified_k_eq_v=False,
    ).to(device=device, dtype=torch.float32)
    interrupt_probe = LMinus8DualInterruptProbe(
        hidden_size=d_model,
        centroid_dim=128,
        dtype=torch.float32,
    ).to(device=device)
    l8_uncertainty_gate = LMinus8UncertaintyGate(
        d_model=d_model,
        threshold=0.5,
    ).to(device=device, dtype=torch.float32)

    model.kvhawk_attn_layers = attn_layers
    model.cartridge_adapter = cartridge_adapter
    model.interrupt_probe = interrupt_probe
    model.l8_uncertainty_gate = l8_uncertainty_gate

    freeze_audit = freeze_inkling2_dualmask_trunk(model)

    return {
        "model": model,
        "backbone": backbone,
        "tokenizer": tokenizer,
        "geometry": geo,
        "experts_impl": experts_impl,
        "split_flash_layers": n_split_flash,
        "attach_info": attach_info,
        "ctrl_qo_modules": attach_info["ctrl_qo_modules"],
        "leaf_kv_modules": attach_info["leaf_kv_modules"],
        "attn_layers": attn_layers,
        "cartridge_adapter": cartridge_adapter,
        "interrupt_probe": interrupt_probe,
        "l8_uncertainty_gate": l8_uncertainty_gate,
        "freeze_audit": freeze_audit,
    }


def build_injected_suffix_and_masks(
    tokenizer: Any,
    item: dict[str, Any],
    evidence_block: str,
    selected_leaves: list[str],
    *,
    perm: tuple[str, str, str, str] = LETTERS,
    device: torch.device,
) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build injected suffix text AND exact `(mask_ctrl, mask_leaf, seam_pos)` over the injected leaf span."""
    prefix_hdr = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
    )
    leaf_tag = ",".join(selected_leaves)
    inj_span = (
        f"[KVHawk <ground>{leaf_tag} SWA-1024 Evidence Window]\n"
        f"{evidence_block}\n\n"
    )
    qa_tail = (
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, perm)}\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
        "<|end_message|><|message_model|><|content_text|>"
    )
    full_suffix = prefix_hdr + inj_span + qa_tail
    suffix_ids = tokenizer(full_suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    hdr_len = len(tokenizer(prefix_hdr, add_special_tokens=False).input_ids)
    pre_qa_len = len(tokenizer(prefix_hdr + inj_span, add_special_tokens=False).input_ids)
    s_len = int(suffix_ids.shape[1])

    seam_pos = min(max(0, hdr_len), s_len)
    inj_end = min(max(seam_pos, pre_qa_len), s_len)

    mask_ctrl = torch.zeros((1, s_len, 1), dtype=torch.bfloat16, device=device)
    mask_leaf = torch.zeros((1, s_len, 1), dtype=torch.bfloat16, device=device)
    if inj_end > seam_pos:
        mask_ctrl[:, seam_pos:inj_end, :] = 1.0
        mask_leaf[:, seam_pos:inj_end, :] = 1.0

    return full_suffix, suffix_ids, mask_ctrl, mask_leaf, seam_pos


@torch.no_grad()
def eval_single_token_over_kvimage_dualmask(
    model: Any,
    tokenizer: Any,
    kvimage: Any,
    suffix_text: str,
    *,
    centroids: torch.Tensor,
    choice_token_ids: dict[str, list[int]],
    device: torch.device,
    suffix_ids: torch.Tensor | None = None,
    mask_ctrl: torch.Tensor | None = None,
    mask_leaf: torch.Tensor | None = None,
    seam_pos: int | None = None,
    supports_logits_to_keep: bool = True,
    use_base_model: bool = True,
) -> dict[str, Any]:
    """Hydrate 3-bit `.kvimage` and run single-token suffix evaluation with Split-Flash + Dual-Mask."""
    if suffix_ids is None:
        suffix_ids = tokenizer(suffix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    cache, hydrate_ms = hydrate_kvimage_to_cache(kvimage, centroids=centroids)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    s_len = int(suffix_ids.shape[1])
    base = getattr(model, "model", None) if use_base_model else None

    if s_len > 256:
        pos = 0
        while pos < s_len - 1:
            nxt = min(s_len - 1, pos + 256)
            ch = suffix_ids[:, pos:nxt]
            mc = mask_ctrl[:, pos:nxt, :] if mask_ctrl is not None else None
            ml = mask_leaf[:, pos:nxt, :] if mask_leaf is not None else None
            c_seam = (seam_pos - pos) if (seam_pos is not None and pos <= seam_pos < nxt) else None
            with dual_mask_context(mask_ctrl=mc, mask_leaf=ml, seam_pos=c_seam):
                if base is not None:
                    o = base(input_ids=ch, cache=cache, use_cache=True)
                    cache = o.cache
                else:
                    o = model(input_ids=ch, cache=cache, use_cache=True, logits_to_keep=1)
                    cache = o.cache
            del o
            pos = nxt
        tail = suffix_ids[:, -1:]
        mc_tail = mask_ctrl[:, -1:, :] if mask_ctrl is not None else None
        ml_tail = mask_leaf[:, -1:, :] if mask_leaf is not None else None
        tail_seam = None
    else:
        tail = suffix_ids
        mc_tail = mask_ctrl
        ml_tail = mask_leaf
        tail_seam = seam_pos

    with dual_mask_context(mask_ctrl=mc_tail, mask_leaf=ml_tail, seam_pos=tail_seam):
        if supports_logits_to_keep:
            out = model(input_ids=tail, cache=cache, use_cache=True, logits_to_keep=1)
        else:
            out = model(input_ids=tail, cache=cache, use_cache=True)

    logits = out.logits[0, -1, :].detach().float()
    top1_id = int(logits.argmax().item())
    top1_str = tokenizer.decode([top1_id], skip_special_tokens=False)
    torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - t0) * 1000.0

    best, norm_lp, raw_lp = score_4way_choices(logits, choice_token_ids)
    del cache, out
    return {
        "best": best,
        "norm_logprobs": norm_lp,
        "raw_logprobs": raw_lp,
        "top1_token_id": top1_id,
        "top1_token_str": top1_str,
        "hydrate_ms": hydrate_ms,
        "forward_ms": forward_ms,
        "total_ms": hydrate_ms + forward_ms,
        "suffix_tokens": s_len,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.0.10 Inkling-2-Mini Dual-Mask LongBench-v2 Eval")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--ckpt-path", type=Path, required=True)
    ap.add_argument("--v204-report", type=Path, default=REPO_ROOT / "results" / "v204_inkling2_n50_c1_c2_gate_report.json")
    ap.add_argument("--v207-report", type=Path, default=REPO_ROOT / "results" / "v207_inkling2_native_kv_rlvr_report.json")
    ap.add_argument("--output-json", type=Path, default=Path("/tmp/v2010_longbench_n50_eval.json"))
    ap.add_argument("--progress-jsonl", type=Path, default=Path("/tmp/v2010_longbench_n50_progress.jsonl"))
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--chunk-size", type=int, default=4096)
    ap.add_argument("--leaf-tokens", type=int, default=256)
    ap.add_argument("--top-k-leaves", type=int, default=1)
    ap.add_argument("--max-injected-tokens", type=int, default=256)
    ap.add_argument("--z-sharp-threshold", type=float, default=3.8)
    ap.add_argument("--verify-bit-exact-n", type=int, default=3)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    t_wall0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Loading Dual-Mask Inkling-2-Mini eval harness on {device} from `{args.ckpt_path}`...")

    harness = load_real_inkling2_dualmask_eval_harness(
        args.model_id,
        device=device,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    info = load_v208_checkpoint(args.ckpt_path, harness)
    model = harness["model"]
    tokenizer = harness["tokenizer"]
    geo = harness["geometry"]
    frozen_check = verify_inkling2_dualmask_invariants(model, check_grads=False)
    _log(f"Restored {info['restored_tensors']} trainable tensors | frozen_check={frozen_check}")

    use_base_model = False
    supports_logits_to_keep = False
    with torch.no_grad():
        probe_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
            try:
                b_out = model.model(input_ids=probe_ids, cache=None, use_cache=True)
                if getattr(b_out, "cache", None) is not None:
                    use_base_model = True
                del b_out
            except Exception as exc:
                _log(f"Base model prefill probe fell back to full model: {exc}")
            try:
                f_out = model(input_ids=probe_ids, cache=None, use_cache=True, logits_to_keep=1)
                if f_out.logits.shape[1] == 1:
                    supports_logits_to_keep = True
                del f_out
            except Exception as exc:
                _log(f"logits_to_keep=1 probe fell back to full logits: {exc}")
    torch.cuda.empty_cache()
    _log(f"Runtime fast-paths: use_base_model={use_base_model} | logits_to_keep={supports_logits_to_keep} | chunk_size={args.chunk_size}")

    tasks, _ = load_exact_v204_n50_tasks(args.v204_report, tokenizer)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if args.start_idx or args.end_idx is not None:
        tasks = tasks[args.start_idx : args.end_idx]
    _log(f"Loaded {len(tasks)} LongBench-v2 tasks (slice [{args.start_idx}:{args.end_idx}]).")

    stock_by_id: dict[str, dict[str, Any]] = {}
    if args.v207_report.exists():
        v207_data = json.loads(args.v207_report.read_text(encoding="utf-8"))
        for r in v207_data.get("longbench_v2_n50_matched", {}).get("per_task", []):
            if r.get("stock_bf16") is not None:
                stock_by_id[str(r["_id"])] = r["stock_bf16"]

    choice_token_ids = get_choice_token_ids(tokenizer)
    global_indices = list(geo.full_attention_cache_indices())
    thresholds = torch.tensor(LLOYD_MAX_3BIT_THRESHOLDS, dtype=torch.float32, device=device)
    centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=device)

    completed_by_id: dict[str, dict[str, Any]] = {}
    if (args.resume or args.progress_jsonl.exists()) and args.progress_jsonl.exists():
        for line in args.progress_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed_by_id[str(rec["_id"])] = rec
        _log(f"Resumed {len(completed_by_id)} completed tasks from {args.progress_jsonl}.")

    per_task_out: list[dict[str, Any]] = []
    bit_exact_checks: list[dict[str, Any]] = []

    for local_idx, item in enumerate(tasks):
        idx = args.start_idx + local_idx
        rid = str(item["_id"])
        if rid in completed_by_id:
            per_task_out.append(completed_by_id[rid])
            continue

        gold = item["answer"]
        prefix_ids = tokenizer(item["prefix_text"], return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        prefix_ids_1d = prefix_ids[0].tolist()
        arm_b_suffix = build_arm_b_suffix(item)

        with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
            cache, _prefill_ms = prefill_context_chunked(
                model, prefix_ids, chunk_size=args.chunk_size, use_base_model=use_base_model
            )
            kvimage, _quant_ms = compress_cache_to_global_kvimage(
                cache,
                global_indices,
                group_size=128,
                n_sinks=4,
                thresholds=thresholds,
            )
            del cache
            torch.cuda.empty_cache()

            res_4a = eval_single_token_over_kvimage_dualmask(
                model, tokenizer, kvimage, arm_b_suffix,
                centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                supports_logits_to_keep=supports_logits_to_keep, use_base_model=use_base_model,
            )

        arm4a_correct = res_4a["best"] == gold

        task_bit_exact_diff: float | None = None
        if local_idx < args.verify_bit_exact_n:
            saved_b = {k: m.lora_B.detach().clone() for k, m in harness["ctrl_qo_modules"].items()}
            saved_lb = {k: m.lora_B.detach().clone() for k, m in harness["leaf_kv_modules"].items()}
            with torch.no_grad():
                for m in harness["ctrl_qo_modules"].values():
                    m.lora_B.zero_()
                for m in harness["leaf_kv_modules"].values():
                    m.lora_B.zero_()
                with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
                    res_frozen = eval_single_token_over_kvimage_dualmask(
                        model, tokenizer, kvimage, arm_b_suffix,
                        centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                        supports_logits_to_keep=supports_logits_to_keep, use_base_model=use_base_model,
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
            bit_exact_checks.append(
                {
                    "task_idx": idx,
                    "_id": rid,
                    "max_choice_logprob_diff": task_bit_exact_diff,
                    "pred_match": res_4a["best"] == res_frozen["best"],
                }
            )

        l8_probe = probe_l8_uncertainty_and_leaves(
            harness, kvimage, prefix_ids_1d, item,
            centroids=centroids, device=device,
            leaf_tokens=args.leaf_tokens,
            top_k_leaves=args.top_k_leaves,
            max_injected_tokens=args.max_injected_tokens,
            z_sharp_threshold=args.z_sharp_threshold,
        )

        if l8_probe["should_inject"]:
            arm4b_suffix, suf_ids_4b, mc_4b, ml_4b, seam_4b = build_injected_suffix_and_masks(
                tokenizer, item, l8_probe["evidence_block"], l8_probe["selected_leaves"],
                perm=LETTERS, device=device,
            )
            res_4b = eval_single_token_over_kvimage_dualmask(
                model, tokenizer, kvimage, arm4b_suffix,
                centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                suffix_ids=suf_ids_4b, mask_ctrl=mc_4b, mask_leaf=ml_4b, seam_pos=seam_4b,
                supports_logits_to_keep=supports_logits_to_keep, use_base_model=use_base_model,
            )
            arm4b_wall_ms = l8_probe["retrieve_ms"] + res_4b["total_ms"]
        else:
            res_4b = res_4a
            arm4b_wall_ms = l8_probe["retrieve_ms"] + res_4a["total_ms"]
        arm4b_correct = res_4b["best"] == gold

        c1_canon_sums = {ch: 0.0 for ch in LETTERS}
        c1_wall_ms = l8_probe["retrieve_ms"]
        c1_branches: list[dict[str, Any]] = []
        for b_idx, (b_name, perm) in enumerate(CYCLIC_PERMS):
            if b_idx == 0:
                bres = res_4b
            else:
                if l8_probe["should_inject"]:
                    bsuf, bsuf_ids, bmc, bml, bseam = build_injected_suffix_and_masks(
                        tokenizer, item, l8_probe["evidence_block"], l8_probe["selected_leaves"],
                        perm=perm, device=device,
                    )
                    bres = eval_single_token_over_kvimage_dualmask(
                        model, tokenizer, kvimage, bsuf,
                        centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                        suffix_ids=bsuf_ids, mask_ctrl=bmc, mask_leaf=bml, seam_pos=bseam,
                        supports_logits_to_keep=supports_logits_to_keep, use_base_model=use_base_model,
                    )
                else:
                    bsuf = build_permuted_arm_b_suffix(item, perm=perm)
                    with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
                        bres = eval_single_token_over_kvimage_dualmask(
                            model, tokenizer, kvimage, bsuf,
                            centroids=centroids, choice_token_ids=choice_token_ids, device=device,
                            supports_logits_to_keep=supports_logits_to_keep, use_base_model=use_base_model,
                        )
            c1_wall_ms += bres["total_ms"]
            for disp_letter, orig_letter in zip(LETTERS, perm):
                c1_canon_sums[orig_letter] += float(bres["norm_logprobs"][disp_letter])
            c1_branches.append(
                {
                    "name": b_name,
                    "perm": "".join(perm),
                    "display_best": bres["best"],
                    "canonical_best": perm[LETTERS.index(bres["best"])],
                    "wall_ms": round(bres["total_ms"], 2),
                }
            )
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
            f"Arm4c={n_4c}/{done} ({100*n_4c/done:.1f}%) L8_inj={n_inj}/{done}"
        )

    n = len(per_task_out)
    has_stock = all(r.get("stock_bf16") is not None for r in per_task_out)

    def _mcnemar_pair(col_a: str, col_b: str) -> dict[str, Any]:
        n01 = sum(int((not r[col_a]["correct"]) and r[col_b]["correct"]) for r in per_task_out)
        n10 = sum(int(r[col_a]["correct"] and (not r[col_b]["correct"])) for r in per_task_out)
        return {"n01_gain": n01, "n10_loss": n10, "pvalue": round(_mcnemar_exact_pvalue(n01, n10), 4)}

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
        "schema_version": "kvhawk.v2010.inkling2_dualmask_longbench.v1",
        "model_id": args.model_id,
        "ckpt_path": str(args.ckpt_path),
        "n_tasks": n,
        "slice": {"start_idx": args.start_idx, "end_idx": args.end_idx},
        "runtime_fast_paths": {
            "experts_impl": harness["experts_impl"],
            "split_flash_layers": harness["split_flash_layers"],
            "use_base_model": use_base_model,
            "logits_to_keep": supports_logits_to_keep,
            "chunk_size": args.chunk_size,
        },
        "wall_seconds": round(time.time() - t_wall0, 2),
        "frozen_invariants": frozen_check,
        "live_bit_exact_checks": bit_exact_checks,
        "summary": summary,
        "domain_breakdown": dom_stats,
        "per_task": per_task_out,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved v2.0.10 LongBench-v2 report to {args.output_json}")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
