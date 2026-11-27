#!/usr/bin/env python3
"""Phase C (Hard-Gated): Plug-In MoE Context Expert (`E_129`) Ablation on `google/gemma-4-26B-A4B-it`.

ONLY invoked if:
  1. Remaining Colab CU inside the 55 CU cap is `>= 8.0 CU`, AND
  2. Phase B's deterministic failure taxonomy shows Arm-2 failures are dominated by
     `rust_borrow_idiom_errors` rather than `c_context_semantic_errors`.

Trains ONLY `PluginContextExpertE129` (`alpha(x_e) * E_129(x_e)` parallel hook with step-0 `alpha=0.5`
and zero-init `down_proj`, keeping ALL 128 base `Gemma4TextExperts` + `Gemma4TextRouter` 100% frozen)
on the pre-verified 126-pair disjoint `e129_disjoint_corpus.json`, then verifies:
  (1) `Pass@1` / `Pass@3` lift on Track B2, AND
  (2) Exact `O(1)` unlearning (`max_abs_diff == 0.0` when `E_129` detached).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "kvhawk"), str(REPO_ROOT / "benchmarks" / "rusthawk")):
    if p not in sys.path:
        sys.path.insert(0, p)

import gemma4_1m_yarn_delta_pt as YD
import triton_turboquant_attn as TTQ
from kvhawk import fused_rope_paging as FRP
from kvhawk.gemma4_26b_engine import (
    attach_plugin_experts_e129,
    detach_plugin_experts_e129,
    load_gemma4_26b_text_only,
)
from run_c_to_rust_eval import (
    build_arm_workspace_copy,
    ensure_ref_bins_runnable,
    load_all_module_specs,
    run_arm2_kvhawk,
    summarize_arm,
)
from run_phase_a_26b import C_POST, C_PRE, Gemma4_26B_KVHawkEngine

T0 = time.time()


def _install_plugin_forward_hooks(model: nn.Module, plugins: dict[int, nn.Module]) -> list[Any]:
    """Patch `Gemma4TextDecoderLayer.forward` cleanly to add `alpha(x_e) * E_129(x_e)` during training."""
    tm = YD.get_text_model(model)
    handles: list[Any] = []
    # For PyTorch forward(), hook post_feedforward_layernorm_2 output using captured x_e from pre_feedforward_layernorm_2
    x_e_buf: dict[int, torch.Tensor] = {}

    for li, pe in plugins.items():
        layer = tm.layers[li]

        def _make_pre_hook(idx: int):
            def _hook(_mod, _inp, out):
                x_e_buf[idx] = out
            return _hook

        def _make_post_hook(idx: int, plugin_mod: nn.Module):
            def _hook(_mod, _inp, out):
                xe = x_e_buf.pop(idx)
                return out + plugin_mod(xe).reshape(out.shape)
            return _hook

        handles.append(layer.pre_feedforward_layernorm_2.register_forward_hook(_make_pre_hook(li)))
        handles.append(layer.post_feedforward_layernorm_2.register_forward_hook(_make_post_hook(li, pe)))
    return handles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--prestage-dir", type=Path, required=True)
    ap.add_argument("--kvimages-dir", type=Path, required=True)
    ap.add_argument("--phase-a-json", type=Path, default=None)
    ap.add_argument("--phase-b-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--remaining-cu", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pb = json.loads(args.phase_b_json.read_text(encoding="utf-8"))
    gate = pb.get("phase_c_gate", {})
    if not gate.get("trigger_phase_c", False) or args.remaining_cu < 8.0:
        skip_rep = {
            "phase": "C",
            "executed": False,
            "gate": gate,
            "remaining_cu": args.remaining_cu,
            "reason": gate.get("reason", "gate_not_triggered"),
        }
        (args.out_dir / "phase_c_results.json").write_text(json.dumps(skip_rep, indent=2), encoding="utf-8")
        print(f"PHASE C SKIPPED CLEANLY: {skip_rep['reason']}", flush=True)
        return

    from transformers import AutoTokenizer

    k_eq_v_mode = bool(pb.get("k_eq_v_mode", True))
    ensure_ref_bins_runnable(args.prestage_dir)
    tk = AutoTokenizer.from_pretrained(args.model_id)
    model, _geom = load_gemma4_26b_text_only(args.model_id, dtype=torch.bfloat16)
    if args.adapter_dir is not None and (args.adapter_dir / "adapter_config.json").is_file():
        import peft.import_utils as _peft_iu
        import peft.tuners.lora.torchao as _peft_tao
        _peft_iu.is_torchao_available = lambda: False
        _peft_tao.is_torchao_available = lambda: False
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter_dir)).merge_and_unload()
        model.eval()

    device = next(model.parameters()).device
    # Capture base logits BEFORE attaching E_129 for O(1) exact unlearning proof!
    probe_ids = torch.tensor([[2, 100, 250, 400, 888, 1234]], dtype=torch.long, device=device)
    with torch.no_grad():
        base_logits = model(input_ids=probe_ids, use_cache=False).logits.detach().clone()

    # Attach E_129 ONLY on the 5 global layers + top 5 sliding layers (10 layers = tiny VRAM & fast!)
    e129_layers = [5, 11, 17, 23, 24, 25, 26, 27, 28, 29]
    plugins = attach_plugin_experts_e129(model, layer_indices=e129_layers, intermediate_size=704)
    hooks = _install_plugin_forward_hooks(model, plugins)

    # Assert step-0 zero perturbation & 100% frozen base router/experts
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert "router" not in n and "experts" not in n, f"Base router/expert unfrozen: {n}"
    with torch.no_grad():
        init_logits = model(input_ids=probe_ids, use_cache=False).logits
        step0_diff = float((init_logits - base_logits).abs().max().item())
    assert step0_diff == 0.0, f"Step-0 E_129 perturbation nonzero: {step0_diff}"

    # Train ONLY on the pre-verified 126-pair disjoint corpus
    corpus = json.loads((args.prestage_dir / "e129_disjoint_corpus.json").read_text(encoding="utf-8"))
    pairs = corpus.get("pairs", corpus if isinstance(corpus, list) else [])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW([p for pe in plugins.values() for p in pe.parameters()], lr=args.lr, weight_decay=0.01)

    losses: list[float] = []
    t_tr0 = time.perf_counter()
    for ep in range(args.epochs):
        for idx, pair in enumerate(pairs):
            c_src = str(pair.get("c_code", pair.get("c_source", "")))
            r_src = str(pair.get("rust_code", pair.get("rust_source", "")))
            prompt = f"{C_PRE}Translate to `#![forbid(unsafe_code)]` Safe Rust:\n```c\n{c_src}\n```{C_POST}"
            target = f"```rust\n{r_src}\n```<turn|>"
            p_ids = [int(tk.bos_token_id or 2)] + tk.encode(prompt, add_special_tokens=False)
            t_ids = tk.encode(target, add_special_tokens=False)
            full = (p_ids + t_ids)[:3072]
            ans_s = min(len(full), len(p_ids))
            if ans_s >= len(full):
                continue
            inp_t = torch.tensor([full], dtype=torch.long, device=device)
            lbl_t = torch.full_like(inp_t, -100)
            lbl_t[0, ans_s:] = inp_t[0, ans_s:]

            out = model(input_ids=inp_t, labels=lbl_t, use_cache=False)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for pe in plugins.values() for p in pe.parameters()], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(out.loss.item()))

    train_s = round(time.perf_counter() - t_tr0, 2)
    for h in hooks:
        h.remove()
    model.gradient_checkpointing_disable()
    model.eval()

    # Save E_129 checkpoint
    e129_ckpt = args.out_dir / "e129_plugin_experts.pt"
    torch.save({li: pe.state_dict() for li, pe in plugins.items()}, e129_ckpt)

    # Re-evaluate Track B2 with E_129 active via KVHawk Triton engine!
    engine = Gemma4_26B_KVHawkEngine(
        model, tk, Path("/tmp/kvhawk_e129_nvme"), k_eq_v_mode=k_eq_v_mode, max_cache_tokens=16384
    )
    FRP.warmup_fixed_bucket_triton_kernels(
        model, engine.hdr_kv, engine.global_lis, engine.codecs, engine.persistent_cache,
        buckets=(4096, 8192), use_bf16_dot=False, k_eq_v_mode=k_eq_v_mode,
    )
    b2_specs = [s for s in load_all_module_specs(args.prestage_dir) if s["track"] == "track_b2_modules"]
    arm_e129_root = build_arm_workspace_copy(args.prestage_dir, Path("/tmp/rusthawk_e129_ws"))
    e129_rows, e129_meta = run_arm2_kvhawk(
        engine, b2_specs, args.prestage_dir, args.kvimages_dir, arm_e129_root,
        Path("/tmp/rusthawk_shared_target"), args.out_dir / "kvlayers_e129",
    )
    e129_sum = summarize_arm(e129_rows)

    # Verify O(1) exact unlearning (`max_abs_diff == 0.0` when E_129 detached!)
    n_detached = detach_plugin_experts_e129(model)
    with torch.no_grad():
        unlearned_logits = model(input_ids=probe_ids, use_cache=False).logits
        unlearn_max_diff = float((unlearned_logits - base_logits).abs().max().item())
    assert unlearn_max_diff == 0.0, f"O(1) unlearning failed: max_abs_diff={unlearn_max_diff}"

    rep = {
        "phase": "C",
        "executed": True,
        "gate": gate,
        "e129_layers": e129_layers,
        "corpus_pairs": len(pairs),
        "epochs": args.epochs,
        "loss_start": round(losses[0], 4) if losses else None,
        "loss_end": round(losses[-1], 4) if losses else None,
        "train_s": train_s,
        "step0_max_abs_diff": step0_diff,
        "unlearn_detached_layers": n_detached,
        "unlearn_max_abs_diff": unlearn_max_diff,
        "e129_checkpoint": str(e129_ckpt),
        "track_b2_e129_summary": e129_sum,
        "track_b2_e129_modules": e129_rows,
        "elapsed_s": round(time.time() - T0, 2),
    }
    (args.out_dir / "phase_c_results.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"PHASE C COMPLETE! unlearn_max_abs_diff={unlearn_max_diff}", flush=True)


if __name__ == "__main__":
    main()
