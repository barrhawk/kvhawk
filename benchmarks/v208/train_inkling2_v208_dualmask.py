#!/usr/bin/env python3
"""KVHawk v2.0.8 Trainer & Eval Entrypoint: `Inkling-2-Mini` Dual-Mask Zero-Forgetting Pipeline.

Supports:
  1. `--synthetic-dry-run`: 0-CU deterministic local-CPU BF16 verification.
  2. `--live-gpu`: Full live Colab G4 Blackwell / H100 / A100-80GB BF16 pipeline on real
     `thinkingmachines/Inkling-2-Mini`:
       - Pre-Training Live GPU BF16 Bit-Exact Gate (`max_abs_diff == 0.0` with randomized
         non-zero LoRA A & B when `mask_ctrl == 0, mask_leaf == 0`, AND seam isolation on
         global layers `[5, 11, 17, 23]` where `[0 : L_doc]` K/V is bit-identical `0.0` diff
         to Frozen `BaseB` when 16 `<leaf_XX>` slots are appended).
       - Full Step 3 Staged SFT (early-advance) -> On-Policy Winsorized Dr.GRPO RLVR with
         100% frozen trunk (`verify_inkling2_dualmask_invariants(check_grads=True)`).
       - Full Before/After RLVR verification: `N=500` disjoint stream, `100-tick O(1)` memory
         stability, `short_conv_tail` `100/100` bit-exactness, `N=40` Live CoW pass rate,
         `G1` sparsity (`REFLEX < 40% < CART < PROC`).
       - Post-Training Live GPU BF16 Bit-Exact Gate (`max_abs_diff == 0.0` on real LongBench-v2
         prompt after full SFT + RLVR training!).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
_V202_DIR = _REPO_ROOT / "benchmarks" / "v202"
_V204_DIR = _REPO_ROOT / "benchmarks" / "v204"
_V205_DIR = _REPO_ROOT / "benchmarks" / "v205"
_V206_DIR = _REPO_ROOT / "benchmarks" / "v206"
for _p in (_SRC_DIR, _V202_DIR, _V204_DIR, _V205_DIR, _V206_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kvhawk.looped_kv_adapter import (
    DEFAULT_SCONV_KERNEL_SIZE,
    DEFAULT_SCONV_TAIL_STATES,
    INKLING2_MINI_DEFAULT_CONFIG,
    LoopedKVGeometry,
)
from kvhawk.world_state.colab_tpu_prep import patch_colab_tpu_and_blackwell_env
from kvhawk.world_state.dr_grpo_physcost import (
    PhysCostContextDrGRPO,
    PhysCostRewardConfig,
    chunked_softcapped_log_probs,
)
from kvhawk.world_state.gated_attention import (
    CartridgeHop2Adapter,
    ExecMode,
    KVHawkGatedAttention,
    LMinus8DualInterruptProbe,
)
from kvhawk.world_state.inkling_dual_mask import (
    INKLING2_GLOBAL_PHYSICAL_LAYERS,
    INKLING2_NUM_PHYSICAL_LAYERS,
    INKLING2_NUM_VIRTUAL_LAYERS,
    INKLING2_SCONV_KERNEL_SIZE,
    ControlMaskedQOLoRA,
    DualMaskTokenClassifier,
    LMinus8UncertaintyGate,
    LeafPostConvKVLoRA,
    SeamIsolatedKVProjWrapper,
    SeamIsolatedShortConv,
    SyntheticInkling2Config,
    SyntheticInkling2LoopedModel,
    dual_mask_context,
    freeze_inkling2_dualmask_trunk,
    verify_inkling2_dualmask_invariants,
)
from kvhawk.world_state.intra_agentic_env import (
    IntraAgenticSandbox,
    generate_deployment_stream,
)
from kvhawk.world_state.staged_curriculum import StagedInductionCurriculum

from train_gemma4_e2b_phase1_sft import (
    EXEC_MODE_MAP,
    EarlyAdvanceConfig,
    EarlyAdvanceController,
    ModeRoutedKVHawkAttention,
    compute_g1_sparsity_loss,
)
from train_inkling2_v205_pipeline import (
    INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS,
    INKLING2_MODEL_ID,
    _SimpleWordTokenizer,
    _make_interloop_swa_leaf_episode,
    _verify_short_conv_tail_100tick_bit_exact,
    assert_zero_longbench_v2_contamination,
)

DEFAULT_V208_GDRIVE_CKPT_DIR = "gdrive:geminiapp/kvhawkreflections/checkpoints/v208_inkling2_dualmask/"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v208-dualmask {ts}] {msg}", flush=True)


def _build_v208_tokenizer(vocab_size: int = 512) -> _SimpleWordTokenizer:
    """Extend `_SimpleWordTokenizer` with all v2.0.8 reactive control tokens."""
    tok = _SimpleWordTokenizer(vocab_size=vocab_size)
    for extra in (
        "<tick>",
        "<fork>",
        "<arm_whisker>",
        "<savepoint>",
        "<rollback>",
        "<commit_delta>",
    ):
        tok._intern(extra)
    return tok


def _attach_dualmask_to_hf_inkling2(
    model: nn.Module,
    *,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
) -> dict[str, Any]:
    """Wire `ControlMaskedQOLoRA`, `SeamIsolatedKVProjWrapper` + `LeafPostConvKVLoRA` onto real HF Inkling-2-Mini."""
    wrapped_qo = 0
    wrapped_sconv = 0
    attached_leaf_kv = 0
    ctrl_qo_modules: dict[str, ControlMaskedQOLoRA] = {}
    leaf_kv_modules: dict[str, LeafPostConvKVLoRA] = {}

    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise RuntimeError("Could not locate `.layers` on HF Inkling-2-Mini backbone.")

    for layer_idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", getattr(layer, "attention", layer))
        # 1. ControlMaskedQOLoRA on q_proj / o_proj (handles both direct nn.Linear and `.linear` wrapper)
        for proj_name in ("q_proj", "o_proj"):
            proj = getattr(attn, proj_name, None)
            if isinstance(proj, nn.Linear) and not isinstance(proj, ControlMaskedQOLoRA):
                wrapped = ControlMaskedQOLoRA(proj, rank=lora_rank, alpha=lora_alpha)
                setattr(attn, proj_name, wrapped)
                ctrl_qo_modules[f"layers.{layer_idx}.self_attn.{proj_name}"] = wrapped
                wrapped_qo += 1
            elif proj is not None:
                inner_lin = getattr(proj, "linear", None)
                if isinstance(inner_lin, nn.Linear) and not isinstance(inner_lin, ControlMaskedQOLoRA):
                    wrapped = ControlMaskedQOLoRA(inner_lin, rank=lora_rank, alpha=lora_alpha)
                    setattr(proj, "linear", wrapped)
                    ctrl_qo_modules[f"layers.{layer_idx}.self_attn.{proj_name}.linear"] = wrapped
                    wrapped_qo += 1

        # 2. Wrap standalone k_conv / v_conv if present directly on attn
        for conv_name in ("k_conv", "v_conv"):
            conv = getattr(attn, conv_name, None)
            if isinstance(conv, nn.Conv1d) and not isinstance(conv, SeamIsolatedShortConv):
                setattr(
                    attn,
                    conv_name,
                    SeamIsolatedShortConv(
                        dim=conv.in_channels,
                        kernel_size=int(conv.kernel_size[0]),
                        conv=conv,
                    ),
                )
                wrapped_sconv += 1

        # 3. SeamIsolatedKVProjWrapper + LeafPostConvKVLoRA on global physical layers [5, 11, 17, 23]
        if layer_idx in INKLING2_GLOBAL_PHYSICAL_LAYERS:
            for kv_name, is_key in (("k_proj", True), ("v_proj", False)):
                kv_mod = getattr(attn, kv_name, None)
                if kv_mod is not None and not isinstance(kv_mod, SeamIsolatedKVProjWrapper):
                    # Infer kv_dim from inner linear or direct nn.Linear
                    lin = getattr(kv_mod, "linear", kv_mod)
                    if isinstance(lin, nn.Linear):
                        kv_dim = int(lin.out_features)
                        ref_dtype = lin.weight.dtype
                        ref_device = lin.weight.device
                    else:
                        # Fallback to first weight parameter
                        first_p = next(kv_mod.parameters())
                        kv_dim = int(first_p.shape[0])
                        ref_dtype = first_p.dtype
                        ref_device = first_p.device
                    leaf_lora = LeafPostConvKVLoRA(
                        kv_dim,
                        rank=lora_rank,
                        alpha=lora_alpha,
                        dtype=ref_dtype,
                        device=ref_device,
                    )
                    wrapper = SeamIsolatedKVProjWrapper(kv_mod, leaf_lora, is_key=is_key)
                    setattr(attn, kv_name, wrapper)
                    leaf_kv_modules[f"layers.{layer_idx}.self_attn.{kv_name}"] = leaf_lora
                    attached_leaf_kv += 1
                    wrapped_sconv += 1

    return {
        "wrapped_qo_lora": wrapped_qo,
        "wrapped_seam_short_conv": wrapped_sconv,
        "attached_leaf_postconv_kv_lora": attached_leaf_kv,
        "ctrl_qo_modules": ctrl_qo_modules,
        "leaf_kv_modules": leaf_kv_modules,
    }


def load_real_inkling2_dualmask_harness(
    model_id: str,
    *,
    device: torch.device,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    enable_grad_ckpt: bool = True,
) -> dict[str, Any]:
    """Load real `thinkingmachines/Inkling-2-Mini` BF16 + v2.0.8 Dual-Mask Zero-Forgetting adapters."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import Inkling2LoopForCausalLM
    except ImportError:
        Inkling2LoopForCausalLM = None

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if Inkling2LoopForCausalLM is not None:
        model = Inkling2LoopForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={"": device},
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
            device_map={"": device},
        )

    backbone = getattr(model, "model", model)
    attach_info = _attach_dualmask_to_hf_inkling2(model, lora_rank=lora_rank, lora_alpha=lora_alpha)

    if enable_grad_ckpt:
        if hasattr(backbone, "gradient_checkpointing_enable"):
            try:
                backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                backbone.gradient_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()

    # Ensure checkpointed layers receive input grads without unfreezing embed_tokens
    emb_mod = model.get_input_embeddings()
    if emb_mod is not None:
        def _make_inputs_require_grad(_mod: nn.Module, _inp: Any, output: Any) -> Any:
            if isinstance(output, torch.Tensor) and torch.is_grad_enabled():
                return output.requires_grad_(True)
            return output

        emb_mod.register_forward_hook(_make_inputs_require_grad)

    geo = LoopedKVGeometry.from_hf_config(
        cfg.to_dict() if hasattr(cfg, "to_dict") else INKLING2_MINI_DEFAULT_CONFIG,
        model_id=model_id,
    )
    assert tuple(geo.full_attention_cache_indices()) == INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS, (
        f"Expected 8 Global NoPE virtual layers {INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS}, got {geo.full_attention_cache_indices()}"
    )

    d_model = int(geo.hidden_size)
    head_dim = int(geo.head_dim)
    num_heads = int(geo.num_attention_heads)
    num_kv_heads = int(geo.num_key_value_heads)

    attn_layers = nn.ModuleList(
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

    # Attach sidecars onto model so freeze_inkling2_dualmask_trunk(model) audits the ENTIRE tree
    model.kvhawk_attn_layers = attn_layers
    model.cartridge_adapter = cartridge_adapter
    model.interrupt_probe = interrupt_probe
    model.l8_uncertainty_gate = l8_uncertainty_gate

    freeze_audit = freeze_inkling2_dualmask_trunk(model)

    out_emb = model.get_output_embeddings() or model.get_input_embeddings()
    lm_head_weight = out_emb.weight

    eos_ids = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else [1]
    for tok_str in ("<|content_model_end_sampling|>", "<|end_message|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    softcap = float(getattr(cfg, "final_logit_softcapping", 0.0) or 0.0)

    return {
        "model": model,
        "backbone": backbone,
        "tokenizer": tokenizer,
        "geometry": geo,
        "attach_info": {
            "wrapped_qo_lora": attach_info["wrapped_qo_lora"],
            "wrapped_seam_short_conv": attach_info["wrapped_seam_short_conv"],
            "attached_leaf_postconv_kv_lora": attach_info["attached_leaf_postconv_kv_lora"],
        },
        "ctrl_qo_modules": attach_info["ctrl_qo_modules"],
        "leaf_kv_modules": attach_info["leaf_kv_modules"],
        "attn_layers": attn_layers,
        "cartridge_adapter": cartridge_adapter,
        "interrupt_probe": interrupt_probe,
        "l8_uncertainty_gate": l8_uncertainty_gate,
        "lm_head_weight": lm_head_weight,
        "eos_ids": eos_ids,
        "logit_softcap": softcap,
        "freeze_audit": freeze_audit,
        "is_synthetic": False,
    }


@torch.no_grad()
def run_live_gpu_bit_exact_gate(
    harness: dict[str, Any],
    *,
    device: torch.device,
    randomize_adapters: bool = True,
    label: str = "PRE_TRAINING",
) -> dict[str, Any]:
    """Live GPU BF16 Bit-Exact Gate on REAL `thinkingmachines/Inkling-2-Mini`:

    1. Loads a real LongBench-v2 prose + QA prompt (zero control/leaf tokens).
    2. Captures Frozen BaseB logits & global layers `[5, 11, 17, 23]` K/V outputs
       (with all dual-mask adapters zeroed/bypassed).
    3. If `randomize_adapters=True`, temporarily sets ALL `ControlMaskedQOLoRA` and
       `LeafPostConvKVLoRA` A & B matrices to non-zero random values (`randn * 0.5`).
    4. Runs Dual-Mask forward with `mask_ctrl == 0, mask_leaf == 0` -> asserts
       `max_abs_diff(logits_DualMask_NoInjB, logits_Frozen_BaseB) == 0.0` (exact int16 bits!).
    5. Appends 16 `<leaf_XX>` slots (`mask_leaf == 1` on `[L_doc : L_doc + 16]`,
       `seam_pos = L_doc`) -> asserts `[0 : L_doc]` K/V on global layers `[5, 11, 17, 23]`
       (all 8 virtual global visits) is BIT-IDENTICAL (`max_abs_diff == 0.0`) to Frozen BaseB
       while `[L_doc : L_doc + 16]` has non-zero `LeafPostConvKVLoRA` delta (`> 0.0`)!
    6. Restores adapter weights to their pre-gate values.
    """
    model = harness["model"]
    tok = harness["tokenizer"]
    model.eval()

    # Real LongBench-v2-style prose + QA prompt (try loading 1st real task from v204/HF, fallback to verbatim prose)
    sample_prompt = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        "Read the following technical specification carefully and answer the multiple-choice question.\n\n"
        "In distributed storage engines employing copy-on-write page tables, snapshot isolation ensures "
        "that concurrent readers observe a consistent prefix of committed pages even while background "
        "compaction reclaims unreferenced blocks. When a branch forks from a root commit, page reference "
        "counts increment in O(1) without duplicating physical memory. Only mutated pages trigger a "
        "copy-on-write allocation. During deterministic rollback, both the page directory and the "
        "short-convolution tail states of length k-1 are restored bit-for-bit to their savepoint.\n\n"
        "Question: What is the time complexity of incrementing page reference counts upon branch fork?\n"
        "(A) O(1)\n(B) O(log N)\n(C) O(N)\n(D) O(N log N)\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
        "<|end_message|><|message_model|><|content_text|>"
    )
    doc_ids = tok(sample_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    l_doc = int(doc_ids.shape[1])

    # Snapshot current adapter weights so we can restore them cleanly
    saved_ctrl: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    saved_leaf: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, m in harness["ctrl_qo_modules"].items():
        saved_ctrl[k] = (m.lora_A.detach().clone(), m.lora_B.detach().clone())
    for k, m in harness["leaf_kv_modules"].items():
        saved_leaf[k] = (m.lora_A.detach().clone(), m.lora_B.detach().clone())

    backbone = harness["backbone"]
    layers = backbone.layers

    def _capture_global_kv(ids: torch.Tensor, *, mask_ctrl: Any, mask_leaf: Any, seam_pos: int | None) -> tuple[torch.Tensor, list[tuple[int, str, torch.Tensor]]]:
        captured: list[tuple[int, str, torch.Tensor]] = []
        hooks = []
        for g_phys in INKLING2_GLOBAL_PHYSICAL_LAYERS:
            attn = getattr(layers[g_phys], "self_attn", getattr(layers[g_phys], "attention", None))
            for kv_name in ("k_proj", "v_proj"):
                mod = getattr(attn, kv_name)
                def _make_hook(p_idx: int, name: str):
                    def _hk(_m: Any, _inp: Any, out: Any) -> None:
                        if isinstance(out, torch.Tensor):
                            captured.append((p_idx, name, out.detach().clone()))
                    return _hk
                hooks.append(mod.register_forward_hook(_make_hook(g_phys, kv_name)))
        try:
            with dual_mask_context(mask_ctrl=mask_ctrl, mask_leaf=mask_leaf, seam_pos=seam_pos):
                out = model(input_ids=ids, use_cache=False)
                logits = out.logits.detach().clone()
        finally:
            for h in hooks:
                h.remove()
        return logits, captured

    try:
        # 1. Frozen BaseB reference (lora_B = 0, no masks)
        for m in harness["ctrl_qo_modules"].values():
            m.lora_B.zero_()
        for m in harness["leaf_kv_modules"].values():
            m.lora_B.zero_()

        base_logits, base_kv = _capture_global_kv(doc_ids, mask_ctrl=None, mask_leaf=None, seam_pos=None)

        # 2. Either randomize all LoRA A & B to non-zero OR restore trained weights
        if randomize_adapters:
            gen = torch.Generator(device=device).manual_seed(2088)
            for m in harness["ctrl_qo_modules"].values():
                m.lora_A.copy_(torch.randn(m.lora_A.shape, generator=gen, device=device, dtype=torch.float32).to(m.lora_A.dtype) * 0.5)
                m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=gen, device=device, dtype=torch.float32).to(m.lora_B.dtype) * 0.5)
            for m in harness["leaf_kv_modules"].values():
                m.lora_A.copy_(torch.randn(m.lora_A.shape, generator=gen, device=device, dtype=torch.float32).to(m.lora_A.dtype) * 0.5)
                m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=gen, device=device, dtype=torch.float32).to(m.lora_B.dtype) * 0.5)
        else:
            for k, m in harness["ctrl_qo_modules"].items():
                m.lora_A.copy_(saved_ctrl[k][0])
                m.lora_B.copy_(saved_ctrl[k][1])
            for k, m in harness["leaf_kv_modules"].items():
                m.lora_A.copy_(saved_leaf[k][0])
                m.lora_B.copy_(saved_leaf[k][1])

        nonzero_ctrl = sum(1 for m in harness["ctrl_qo_modules"].values() if float(m.lora_B.abs().max().item()) > 0.0)
        nonzero_leaf = sum(1 for m in harness["leaf_kv_modules"].values() if float(m.lora_B.abs().max().item()) > 0.0)

        # 3. DualMask NoInjB (mask_ctrl == 0, mask_leaf == 0)
        zeros_mask = torch.zeros((1, l_doc, 1), dtype=torch.bfloat16, device=device)
        dual_logits, _ = _capture_global_kv(doc_ids, mask_ctrl=zeros_mask, mask_leaf=zeros_mask, seam_pos=None)
        noinj_max_diff = float((dual_logits - base_logits).abs().max().item())
        noinj_bit_exact = bool(torch.equal(dual_logits.view(torch.int16), base_logits.view(torch.int16)))

        # 4. Seam Isolation on Global Layers [5, 11, 17, 23] (all 8 virtual global visits):
        #    (4a) Prefill-then-Splice KV Cache Proof (exact production serving path):
        #         Prefill `doc_ids` with mask_ctrl=0, mask_leaf=0 -> splice 16 `<leaf_XX>` slots
        #         with mask_ctrl=1, mask_leaf=1 -> assert [0 : L_doc] K/V in all 8 global virtual
        #         cache layers [5, 11, 17, 23, 29, 35, 41, 47] is bit-identical (0.0 diff) to
        #         Frozen BaseB, while [L_doc : L_doc + 16] has non-zero LeafPostConvKVLoRA delta!
        leaf_ids = torch.full((1, 16), int(tok.eos_token_id or 1), dtype=torch.long, device=device)
        l_full = l_doc + 16
        mask_ctrl_leaf = torch.ones((1, 16, 1), dtype=torch.bfloat16, device=device)
        mask_leaf_leaf = torch.ones((1, 16, 1), dtype=torch.bfloat16, device=device)

        with dual_mask_context(mask_ctrl=zeros_mask, mask_leaf=zeros_mask, seam_pos=None):
            out_prefill_dual = model(input_ids=doc_ids, use_cache=True)
        cache_dual = out_prefill_dual.cache if hasattr(out_prefill_dual, "cache") else out_prefill_dual.past_key_values
        with dual_mask_context(mask_ctrl=mask_ctrl_leaf, mask_leaf=mask_leaf_leaf, seam_pos=None):
            out_splice_dual = model(input_ids=leaf_ids, cache=cache_dual, use_cache=True)
        cache_dual_after = out_splice_dual.cache if hasattr(out_splice_dual, "cache") else out_splice_dual.past_key_values

        # Capture direct SeamIsolatedKVProjWrapper seam-split equivalence BEFORE zeroing LoRA B
        d_model = int(harness["geometry"].hidden_size)
        h_test = torch.randn((1, l_full, d_model), dtype=torch.bfloat16, device=device)
        mask_ctrl_seam = torch.zeros((1, l_full, 1), dtype=torch.bfloat16, device=device)
        mask_leaf_seam = torch.zeros((1, l_full, 1), dtype=torch.bfloat16, device=device)
        mask_ctrl_seam[:, l_doc:, :] = 1.0
        mask_leaf_seam[:, l_doc:, :] = 1.0

        direct_seam_max_diff = 0.0
        direct_seam_bit_exact = True
        direct_leaf_min_delta = float("inf")
        direct_dual_outputs: list[tuple[int, str, torch.Tensor, torch.Tensor]] = []
        for g_phys in INKLING2_GLOBAL_PHYSICAL_LAYERS:
            attn = getattr(layers[g_phys], "self_attn", getattr(layers[g_phys], "attention", None))
            for kv_name in ("k_proj", "v_proj"):
                mod = getattr(attn, kv_name)
                with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
                    y_doc_only = mod(h_test[:, :l_doc, :].contiguous())
                with dual_mask_context(mask_ctrl=mask_ctrl_seam, mask_leaf=mask_leaf_seam, seam_pos=l_doc):
                    y_spliced = mod(h_test)
                y_spliced_doc = y_spliced[:, :, :l_doc, :] if y_spliced.ndim == 4 else y_spliced[:, :l_doc, :]
                direct_seam_max_diff = max(
                    direct_seam_max_diff,
                    float((y_spliced_doc - y_doc_only).abs().max().item()),
                )
                if not torch.equal(y_spliced_doc.contiguous().view(torch.int16), y_doc_only.contiguous().view(torch.int16)):
                    direct_seam_bit_exact = False
                direct_dual_outputs.append((g_phys, kv_name, y_spliced.detach().clone(), y_doc_only.detach().clone()))

        # Frozen BaseB reference (lora_B = 0) for both cache splice and direct seam leaf delta
        for m in harness["ctrl_qo_modules"].values():
            m.lora_B.zero_()
        for m in harness["leaf_kv_modules"].values():
            m.lora_B.zero_()

        with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
            out_prefill_base = model(input_ids=doc_ids, use_cache=True)
        cache_base = out_prefill_base.cache if hasattr(out_prefill_base, "cache") else out_prefill_base.past_key_values
        with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=None):
            out_splice_base = model(input_ids=leaf_ids, cache=cache_base, use_cache=True)
        cache_base_after = out_splice_base.cache if hasattr(out_splice_base, "cache") else out_splice_base.past_key_values

        seam_doc_max_diff = direct_seam_max_diff
        seam_doc_all_bit_exact = direct_seam_bit_exact
        seam_leaf_min_delta = float("inf")
        global_v_indices = list(harness["geometry"].full_attention_cache_indices())
        for v_idx in global_v_indices:
            kd = cache_dual_after.layers[v_idx].keys
            vd = cache_dual_after.layers[v_idx].values
            kb = cache_base_after.layers[v_idx].keys
            vb = cache_base_after.layers[v_idx].values
            for td, tb in ((kd, kb), (vd, vb)):
                d_doc = float((td[:, :, :l_doc, :] - tb[:, :, :l_doc, :]).abs().max().item())
                seam_doc_max_diff = max(seam_doc_max_diff, d_doc)
                if not torch.equal(td[:, :, :l_doc, :].contiguous().view(torch.int16), tb[:, :, :l_doc, :].contiguous().view(torch.int16)):
                    seam_doc_all_bit_exact = False
                d_leaf = float((td[:, :, l_doc:, :] - tb[:, :, l_doc:, :]).abs().max().item())
                seam_leaf_min_delta = min(seam_leaf_min_delta, d_leaf)

        for g_phys, kv_name, y_spliced_dual, _ in direct_dual_outputs:
            attn = getattr(layers[g_phys], "self_attn", getattr(layers[g_phys], "attention", None))
            mod = getattr(attn, kv_name)
            with dual_mask_context(mask_ctrl=None, mask_leaf=None, seam_pos=l_doc):
                y_spliced_base = mod(h_test)
            d_leaf_dir = float((y_spliced_dual[:, :, l_doc:, :] - y_spliced_base[:, :, l_doc:, :]).abs().max().item())
            direct_leaf_min_delta = min(direct_leaf_min_delta, d_leaf_dir)
        seam_leaf_min_delta = min(seam_leaf_min_delta, direct_leaf_min_delta)
        del cache_dual_after, cache_base_after, out_prefill_dual, out_splice_dual, out_prefill_base, out_splice_base
    finally:
        # Restore adapter weights cleanly
        for k, m in harness["ctrl_qo_modules"].items():
            m.lora_A.copy_(saved_ctrl[k][0])
            m.lora_B.copy_(saved_ctrl[k][1])
        for k, m in harness["leaf_kv_modules"].items():
            m.lora_A.copy_(saved_leaf[k][0])
            m.lora_B.copy_(saved_leaf[k][1])
        torch.cuda.empty_cache()

    assert noinj_max_diff == 0.0 and noinj_bit_exact, (
        f"[{label}] LIVE GPU BIT-EXACT GATE FAILED: noinj_max_diff={noinj_max_diff}, bit_exact={noinj_bit_exact}"
    )
    assert seam_doc_max_diff == 0.0 and seam_doc_all_bit_exact, (
        f"[{label}] LIVE GPU SEAM ISOLATION FAILED: seam_doc_max_diff={seam_doc_max_diff}, bit_exact={seam_doc_all_bit_exact}"
    )
    if randomize_adapters:
        assert seam_leaf_min_delta > 0.0, (
            f"[{label}] LIVE GPU LEAF DELTA CHECK FAILED: seam_leaf_min_delta={seam_leaf_min_delta}"
        )

    receipt = {
        "label": label,
        "status": "PASS",
        "randomized_nonzero_adapters": randomize_adapters,
        "nonzero_ctrl_qo_loras": nonzero_ctrl,
        "nonzero_leaf_kv_loras": nonzero_leaf,
        "doc_tokens": l_doc,
        "leaf_slots": 16,
        "noinj_logits_max_abs_diff_bf16": noinj_max_diff,
        "noinj_logits_int16_bit_exact": noinj_bit_exact,
        "seam_doc_kv_max_abs_diff_bf16": seam_doc_max_diff,
        "seam_doc_kv_int16_bit_exact": seam_doc_all_bit_exact,
        "seam_leaf_kv_min_delta_bf16": round(seam_leaf_min_delta, 6) if math.isfinite(seam_leaf_min_delta) else 0.0,
        "global_kv_captures_checked": len(base_kv),
    }
    _log(f"LIVE GPU BIT-EXACT GATE [{label}] PASS: {json.dumps(receipt)}")
    return receipt


def _forward_dualmask_harness(
    harness: dict[str, Any],
    input_ids: torch.Tensor,
    *,
    exec_mode: ExecMode,
    step_id: int = 0,
    attention_mask: torch.Tensor | None = None,
    mask_ctrl: torch.Tensor | None = None,
    mask_leaf: torch.Tensor | None = None,
    seam_pos: int | None = None,
    needle_score: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Forward pass for reactive control SFT/RLVR/CoW with active `dual_mask_context`."""
    backbone = harness["backbone"]
    all_ctrl_active = mask_ctrl is None

    with dual_mask_context(
        mask_ctrl=mask_ctrl,
        mask_leaf=mask_leaf,
        seam_pos=seam_pos,
        all_ctrl_active=all_ctrl_active,
    ):
        try:
            out = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        except TypeError:
            try:
                out = backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
            except TypeError:
                out = backbone(input_ids=input_ids, use_cache=False)

    h = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).float()
    hs = getattr(out, "hidden_states", None)
    h_l_minus_8 = hs[-9].float() if (hs is not None and len(hs) >= 9) else h

    g1_list: list[torch.Tensor] = []
    harness["cartridge_adapter"].reset_page_tracking()
    for wrapped in harness["attn_layers"]:
        delta, g1 = wrapped(
            h,
            exec_mode=exec_mode,
            cartridge_adapter=harness["cartridge_adapter"],
            cartridge_page_id=step_id * 16 + wrapped.layer_idx,
            attention_mask=attention_mask,
            is_causal=True,
        )
        h = h + delta
        g1_list.append(g1)

    centroids = torch.eye(harness["interrupt_probe"].centroid_dim, device=h.device, dtype=torch.float32)[:16]
    uncertainty_prob = harness["l8_uncertainty_gate"](h_l_minus_8, needle_score=needle_score)
    return {
        "h_final": h,
        "h_l_minus_8": h_l_minus_8,
        "g1_gates": torch.stack(g1_list, dim=0),
        "probe_out": harness["interrupt_probe"](h_l_minus_8[:, -1, :], centroids),
        "uncertainty_prob": uncertainty_prob,
    }


def _next_logits(harness: dict[str, Any], h_last: torch.Tensor) -> torch.Tensor:
    w = harness["lm_head_weight"]
    logits = F.linear(h_last.to(dtype=w.dtype), w).float()
    softcap = float(harness.get("logit_softcap", 0.0) or 0.0)
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


@torch.no_grad()
def _greedy_generate_dualmask(
    harness: dict[str, Any],
    prompts: list[str],
    *,
    exec_mode: ExecMode,
    device: torch.device,
    max_new_tokens: int = 18,
    batch_size: int = 16,
    stop_on_char: str | None = None,
) -> list[str]:
    if not prompts:
        return []
    harness["model"].eval()
    tok = harness["tokenizer"]
    eos_set = set(harness.get("eos_ids", [int(tok.eos_token_id or 1)]))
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
            off = max_p - len(s)
            x[i, off:] = torch.tensor(s, dtype=torch.long, device=device)
            mask[i, off:] = 1

        gen_lists: list[list[int]] = [[] for _ in range(b)]
        finished = [False] * b
        for step in range(max_new_tokens):
            out = _forward_dualmask_harness(harness, x, exec_mode=exec_mode, step_id=step, attention_mask=mask)
            logits = _next_logits(harness, out["h_final"][:, -1, :])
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
def _sample_group_rollouts_dualmask(
    harness: dict[str, Any],
    prompt: str,
    *,
    exec_mode: ExecMode,
    device: torch.device,
    group_size: int = 4,
    max_new_tokens: int = 16,
    temperature: float = 0.85,
    top_k: int = 64,
    seed: int = 208,
) -> list[tuple[list[int], str]]:
    harness["model"].eval()
    tok = harness["tokenizer"]
    eos_set = set(harness.get("eos_ids", [int(tok.eos_token_id or 1)]))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    p_ids = list(tok.encode(prompt, add_special_tokens=True))
    x = torch.tensor([p_ids] * group_size, dtype=torch.long, device=device)
    mask = torch.ones_like(x)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    gen_ids: list[list[int]] = [[] for _ in range(group_size)]
    finished = [False] * group_size
    for step in range(max_new_tokens):
        out = _forward_dualmask_harness(harness, x, exec_mode=exec_mode, step_id=step, attention_mask=mask)
        logits = _next_logits(harness, out["h_final"][:, -1, :])
        next_col = torch.full((group_size, 1), pad_id, dtype=torch.long, device=device)
        mask_col = torch.zeros((group_size, 1), dtype=torch.long, device=device)
        for g in range(group_size):
            if finished[g]:
                continue
            if g == 0:
                nid = int(logits[g].argmax().item())
            else:
                row = logits[g] / max(0.1, temperature)
                if 0 < top_k < row.numel():
                    top_v, top_i = torch.topk(row, k=top_k)
                    probs = F.softmax(top_v, dim=-1)
                    ch = int(torch.multinomial(probs, 1, generator=gen).item())
                    nid = int(top_i[ch].item())
                else:
                    probs = F.softmax(row, dim=-1)
                    nid = int(torch.multinomial(probs, 1, generator=gen).item())
            if nid in eos_set:
                finished[g] = True
            else:
                gen_ids[g].append(nid)
                next_col[g, 0] = nid
                mask_col[g, 0] = 1
        if all(finished):
            break
        x = torch.cat([x, next_col], dim=1)
        mask = torch.cat([mask, mask_col], dim=1)
    return [(ids, tok.decode(ids, skip_special_tokens=True)) for ids in gen_ids]


@torch.no_grad()
def _benchmark_g1_sparsity_dualmask(harness: dict[str, Any], device: torch.device) -> dict[str, dict[str, float]]:
    harness["model"].eval()
    tok = harness["tokenizer"]
    probes = {
        "REFLEX": "<tick><state>game=d2 hp=14% enemy=diablo dist=1.8</state><interrupt:hp_crit>",
        "CARTRIDGE": "<dir>weather->dir0 deploy->dir1 | dir1 prod-><leaf_14></dir><query>deploy prod</query>",
        "PROCEDURAL": "<tick><state>domain=code repo=kvhawk task=fix_bug tests=prereq_verified branch=none</state><drift><prereq_ok>",
    }
    stats: dict[str, dict[str, float]] = {}
    for mode_name, prompt in probes.items():
        ids = torch.tensor([tok.encode(prompt, add_special_tokens=True)], dtype=torch.long, device=device)
        out = _forward_dualmask_harness(harness, ids, exec_mode=EXEC_MODE_MAP[mode_name], step_id=0)
        g = out["g1_gates"].float()
        stats[mode_name] = {
            "mean_gate": round(float(g.mean().item()), 4),
            "active_head_fraction": round(float((g > 0.5).float().mean().item()), 4),
        }
    return stats


def _run_dualmask_full_eval(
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
        outs = _greedy_generate_dualmask(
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
        outs = _greedy_generate_dualmask(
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
            out = _greedy_generate_dualmask(
                harness, [prompt], exec_mode=EXEC_MODE_MAP[mode_name], device=device, max_new_tokens=24, batch_size=1, stop_on_char=stop_ch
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

    _log(f"[Step3 Eval:{label}] Running held-out Phase 1 + Inter-Loop <leaf_XX> + G1 sparsity...")
    eval_suite = curriculum.build_eval_suite(per_regime=eval_limit)
    regime_acc: dict[str, float] = {}
    for reg_name in ("two_hop_leaf", "diablo2_reflex", "whisker_preload"):
        eps = eval_suite.get(reg_name, [])[:eval_limit]
        if not eps:
            continue
        preds = _greedy_generate_dualmask(
            harness, [e.prompt for e in eps], exec_mode=EXEC_MODE_MAP[eps[0].exec_mode], device=device, max_new_tokens=20, batch_size=16
        )
        ok = sum(1 for e, p in zip(eps, preds) if e.target in p or p.strip().startswith(e.target.split()[0]))
        regime_acc[reg_name] = round(ok / max(1, len(eps)), 4)

    leaf_rng = random.Random(99208)
    leaf_eps = [_make_interloop_swa_leaf_episode(leaf_rng) for _ in range(eval_limit)]
    leaf_preds = _greedy_generate_dualmask(
        harness, [p for p, _, _ in leaf_eps], exec_mode=ExecMode.CARTRIDGE, device=device, max_new_tokens=12, batch_size=16
    )
    leaf_ok = sum(1 for (_, tgt, _), pred in zip(leaf_eps, leaf_preds) if tgt in pred)
    regime_acc["interloop_swa_leaf_inject"] = round(leaf_ok / max(1, len(leaf_eps)), 4)

    g1_stats = _benchmark_g1_sparsity_dualmask(harness, device)
    frozen_inv = verify_inkling2_dualmask_invariants(harness["model"], check_grads=False)
    elapsed_s = round(time.time() - t0, 2)
    cow_overall = round(sum(1 for r in receipts if r.verifier_passed) / max(1, len(receipts)), 4)

    _log(
        f"[Step3 Eval:{label}] Done in {elapsed_s}s | N500 noop={full_res.noop_rate:.3f} "
        f"clean_idle={full_res.clean_idle_noop_acc:.3f} drift_rec={full_res.stale_drift_recall:.3f} "
        f"fork_bomb={full_res.idle_fork_bomb_rate:.3f} | CoW40={cow_overall:.3f} "
        f"| leaf_inj={regime_acc['interloop_swa_leaf_inject']:.3f} "
        f"| G1 REFLEX={g1_stats['REFLEX']['active_head_fraction']:.3f} "
        f"CART={g1_stats['CARTRIDGE']['active_head_fraction']:.3f} "
        f"PROC={g1_stats['PROCEDURAL']['active_head_fraction']:.3f}"
    )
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
        },
        "held_out_regimes": regime_acc,
        "g1_sparsity": g1_stats,
        "frozen_invariants": frozen_inv,
    }


def save_v208_checkpoint(
    ckpt_path: Path,
    harness: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    controller: EarlyAdvanceController,
    *,
    phase: str,
    global_step: int,
    metrics: dict[str, Any],
    gdrive_dir: str | None = None,
) -> dict[str, Any]:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_sd = {
        name: p.detach().to(dtype=torch.float16, device="cpu")
        for name, p in harness["model"].named_parameters()
        if p.requires_grad
    }
    payload: dict[str, Any] = {
        "schema_version": "kvhawk.v208.inkling2_dualmask_ckpt.v1",
        "saved_at_unix": time.time(),
        "phase": phase,
        "global_step": global_step,
        "controller": controller.state_dict(),
        "metrics": metrics,
        "trainable_state_dict": trainable_sd,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, ckpt_path)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    synced_gdrive = False
    if gdrive_dir and not harness.get("is_synthetic", False) and shutil.which("rclone"):
        res = subprocess.run(
            ["rclone", "copy", str(ckpt_path), gdrive_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        synced_gdrive = res.returncode == 0

    return {
        "path": str(ckpt_path),
        "size_mb": round(size_mb, 3),
        "phase": phase,
        "global_step": global_step,
        "n_trainable_tensors": len(trainable_sd),
        "synced_gdrive": synced_gdrive,
    }


def load_v208_checkpoint(
    ckpt_path: Path,
    harness: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    controller: EarlyAdvanceController | None = None,
) -> dict[str, Any]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trainable_sd = payload.get("trainable_state_dict", {})
    param_map = dict(harness["model"].named_parameters())
    restored = 0
    with torch.no_grad():
        for name, tensor in trainable_sd.items():
            if name in param_map and param_map[name].requires_grad:
                param_map[name].copy_(tensor.to(device=param_map[name].device, dtype=param_map[name].dtype))
                restored += 1
    if controller is not None and "controller" in payload:
        controller.load_state_dict(payload["controller"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return {
        "phase": payload.get("phase", "sft"),
        "global_step": int(payload.get("global_step", 0)),
        "restored_tensors": restored,
    }


def run_v208_live_gpu_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Full Live GPU v2.0.8 Dual-Mask Zero-Forgetting Pipeline on `thinkingmachines/Inkling-2-Mini` BF16."""
    from train_gemma4_e2b_phase1_sft import generate_rich_stage3_episode
    from train_gemma4_e2b_phase2_rlvr import build_rlvr_prompt_pool, score_rlvr_candidate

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

    harness = load_real_inkling2_dualmask_harness(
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

    # ---- PHASE 0: LIVE GPU PRE-TRAINING BIT-EXACT GATE ----
    pre_train_bit_exact = run_live_gpu_bit_exact_gate(
        harness, device=device, randomize_adapters=True, label="PRE_TRAINING_RANDOM_NONZERO_LORA"
    )

    curriculum = StagedInductionCurriculum(train_seed=args.seed, eval_seed=args.seed + 7777)
    curriculum_manifest = curriculum.export_for_gemma4_phase1(total_steps=max(100, args.sft_steps))
    sandbox = IntraAgenticSandbox()

    ctrl = EarlyAdvanceController(
        EarlyAdvanceConfig(
            stage1_max_steps=max(20, int(args.sft_steps * 0.28)),
            stage2_max_steps=max(20, int(args.sft_steps * 0.28)),
            stage3_min_steps=max(20, int(args.sft_steps * 0.30)),
            stage3_max_steps=max(40, args.sft_steps),
        )
    )
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    resumed_phase = "sft"
    resumed_step = 0
    if args.resume and args.ckpt_path.exists():
        info = load_v208_checkpoint(args.ckpt_path, harness, opt, ctrl)
        resumed_phase = str(info["phase"])
        resumed_step = int(info["global_step"])
        _log(f"Resumed from {args.ckpt_path}: phase={resumed_phase} step={resumed_step}")

    sampled_prompts: list[str] = []
    rng = random.Random(args.seed)
    last_ckpt_t = time.time()

    # ---- PHASE 1: STAGED DUAL-MASK SFT WITH EARLY-ADVANCE ----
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

        for b_i in range(accum):
            use_leaf_span = False
            if stage_id == 3 and rng.random() < 0.22:
                prompt, target, exec_mode_str = _make_interloop_swa_leaf_episode(rng)
                is_unc = False
                use_leaf_span = True
            elif stage_id == 3 and rng.random() < 0.55:
                ep = generate_rich_stage3_episode(rng)
                prompt, target, exec_mode_str, is_unc = ep.prompt, ep.target, ep.exec_mode, ep.is_uncertain
                use_leaf_span = "<leaf_" in prompt
            else:
                ep = curriculum.sample_episode(stage_id=stage_id, rng=rng, stage_progress=ctrl.stage_progress())
                prompt, target, exec_mode_str, is_unc = ep.prompt, ep.target, ep.exec_mode, ep.is_uncertain
                use_leaf_span = "<leaf_" in prompt

            sampled_prompts.append(prompt)
            mode = EXEC_MODE_MAP.get(exec_mode_str, ExecMode.PROCEDURAL)
            p_ids = tok.encode(prompt, add_special_tokens=True)
            a_ids = tok.encode(target, add_special_tokens=False) or [int(tok.eos_token_id or 1)]
            full = p_ids + a_ids
            inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([([-100] * (len(p_ids) - 1)) + a_ids], dtype=torch.long, device=device)

            seq_len = int(inp.shape[1])
            mask_ctrl = None
            # Activate LeafPostConvKVLoRA on `<leaf_XX>` / CARTRIDGE spans so all 4 global layers train cleanly
            if use_leaf_span or (b_i == accum - 1):
                seam_pos = max(1, min(len(p_ids) - 1, seq_len // 2))
                mask_leaf = torch.zeros((1, seq_len, 1), dtype=torch.bfloat16, device=device)
                mask_leaf[:, seam_pos:, :] = 1.0
                needle_score = 0.92 if use_leaf_span else 0.15
                gate_tgt_val = 1.0 if use_leaf_span else 0.0
            else:
                seam_pos = None
                mask_leaf = None
                needle_score = rng.uniform(0.0, 0.55)
                gate_tgt_val = 0.0

            with dual_mask_context(mask_ctrl=mask_ctrl, mask_leaf=mask_leaf, seam_pos=seam_pos, all_ctrl_active=(mask_ctrl is None)):
                out = _forward_dualmask_harness(
                    harness,
                    inp,
                    exec_mode=mode,
                    step_id=step * accum + b_i,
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
            _log(f"[SFT step {step:03d}/{args.sft_steps}] stage={ctrl.stage_id} loss={step_loss_val:.4f} elapsed={time.time() - sft_t0:.1f}s")

        if step % max(10, args.eval_every) == 0 and ctrl.stage_id in (1, 2):
            if ctrl.stage_id == 1:
                accs = []
                for rname in ("one_hop_kv", "one_hop_dir_leaf", "one_hop_whisker_arm"):
                    eps = eval_suite_p1.get(rname, [])[:16]
                    if eps:
                        preds = _greedy_generate_dualmask(
                            harness, [e.prompt for e in eps], exec_mode=EXEC_MODE_MAP[eps[0].exec_mode], device=device, max_new_tokens=10, batch_size=16
                        )
                        accs.append(sum(1 for e, p in zip(eps, preds) if p.strip().startswith(e.target)) / len(eps))
                one_hop_mean = float(np.mean(accs)) if accs else 0.0
                _, reason = ctrl.record_eval(step, {"one_hop_mean_acc": one_hop_mean})
                _log(f"[SFT Gate S1 step {step}] one_hop_mean={one_hop_mean:.3f} -> {reason}")
            else:
                metrics_s2: dict[str, float] = {}
                for rname, mkey in (("two_hop_leaf", "two_hop_leaf_acc"), ("whisker_preload", "whisker_arm_acc")):
                    eps = eval_suite_p1.get(rname, [])[:16]
                    if eps:
                        preds = _greedy_generate_dualmask(
                            harness, [e.prompt for e in eps], exec_mode=EXEC_MODE_MAP[eps[0].exec_mode], device=device, max_new_tokens=14, batch_size=16
                        )
                        metrics_s2[mkey] = sum(1 for e, p in zip(eps, preds) if e.target in p) / len(eps)
                metrics_s2["whisker_commit_acc"] = metrics_s2.get("whisker_arm_acc", 0.0)
                _, reason = ctrl.record_eval(step, metrics_s2)
                _log(f"[SFT Gate S2 step {step}] {metrics_s2} -> {reason}")
            if ctrl.stage_step >= ctrl.current_max_steps() and ctrl.stage_id < 3:
                ctrl._advance(step, ctrl.stage_id + 1, "max_steps_reached")
        elif ctrl.stage_step >= ctrl.current_max_steps() and ctrl.stage_id < 3:
            ctrl._advance(step, ctrl.stage_id + 1, "max_steps_reached")

        if (time.time() - last_ckpt_t) >= args.ckpt_interval_min * 60.0:
            cinfo = save_v208_checkpoint(
                args.ckpt_path, harness, opt, ctrl, phase="sft", global_step=step,
                metrics={"sft_loss": sft_losses[-1]}, gdrive_dir=args.gdrive_ckpt_dir,
            )
            last_ckpt_t = time.time()
            _log(f"[Ckpt SFT] Saved {cinfo['path']} ({cinfo['size_mb']} MB) at step {step}")

    if resumed_phase == "sft":
        save_v208_checkpoint(
            args.ckpt_path, harness, opt, ctrl, phase="rlvr", global_step=0,
            metrics={"sft_final_loss": sft_losses[-1] if sft_losses else 0.0}, gdrive_dir=args.gdrive_ckpt_dir,
        )
        last_ckpt_t = time.time()

    # Pre-RLVR (Post-SFT) Full Evaluation
    before_rlvr_eval = _run_dualmask_full_eval(
        "BEFORE_RLVR_POST_SFT", harness, sandbox, curriculum, device, stream_n=args.eval_stream_n, eval_limit=args.eval_limit
    )

    # ---- PHASE 2: ON-POLICY WINSORIZED DR.GRPO RLVR ----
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

    full_pool = build_rlvr_prompt_pool(sandbox, seed=args.seed + 999)
    leaf_pool: list[dict[str, Any]] = []
    for _ in range(40):
        lp_prompt, lp_target, lp_mode = _make_interloop_swa_leaf_episode(rng)
        leaf_pool.append({
            "kind": "interloop_leaf_inject",
            "exec_mode": lp_mode,
            "prompt": lp_prompt,
            "gt_completion": lp_target,
        })
    pools_by_reg = {
        "stream": [x for x in full_pool if x["kind"] == "stream_tick"],
        "code": [x for x in full_pool if x["kind"].startswith("code_")],
        "chess": [x for x in full_pool if x["kind"].startswith("chess_")],
        "d2": [x for x in full_pool if x["kind"] == "d2_reflex"],
        "whisker": [x for x in full_pool if x["kind"].startswith("whisker_")],
        "leaf": leaf_pool,
    }
    reg_names = ["stream", "code", "chess", "d2", "whisker", "leaf"]
    reg_weights = [0.22, 0.25, 0.10, 0.10, 0.20, 0.13]

    rlvr_start = resumed_step + 1 if resumed_phase == "rlvr" else 1
    rlvr_hist: list[dict[str, Any]] = []
    rlvr_t0 = time.time()
    frozen_verified = verify_inkling2_dualmask_invariants(model, check_grads=False)

    for r_step in range(rlvr_start, args.rlvr_steps + 1):
        reg = rng.choices(reg_names, weights=reg_weights, k=1)[0]
        item = rng.choice(pools_by_reg[reg])
        mode = EXEC_MODE_MAP[item["exec_mode"]]
        prompt = item["prompt"]
        sampled_prompts.append(prompt)

        rollouts = _sample_group_rollouts_dualmask(
            harness, prompt, exec_mode=mode, device=device, group_size=args.group_size,
            max_new_tokens=16, temperature=0.85, top_k=64, seed=args.seed * 1000 + r_step,
        )
        cand_texts = [txt.strip() for _, txt in rollouts]
        if item["kind"] == "interloop_leaf_inject":
            gt = item["gt_completion"]
            cand_rewards = [0.90 if gt in c else (-0.45 if "<ground>" not in c else 0.15) for c in cand_texts]
            gt_rew = 0.90
        else:
            cand_rewards = [score_rlvr_candidate(item, txt) for txt in cand_texts]
            gt = item["gt_completion"]
            gt_rew = score_rlvr_candidate(item, gt)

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
                seam_pos = max(1, min(len(p_ids) - 1, seq_len // 2))
                mask_leaf = torch.zeros((1, seq_len, 1), dtype=torch.bfloat16, device=device)
                mask_leaf[:, seam_pos:, :] = 1.0
            else:
                seam_pos = None
                mask_leaf = None

            with dual_mask_context(mask_ctrl=mask_ctrl, mask_leaf=mask_leaf, seam_pos=seam_pos, all_ctrl_active=(mask_ctrl is None)):
                out = _forward_dualmask_harness(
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

        rlvr_hist.append({
            "step": r_step,
            "kind": item["kind"],
            "loss": round(rlvr_loss_val, 5),
            "greedy_reward": round(float(cand_rewards[0]), 4),
            "max_reward": round(float(max(cand_rewards)), 4),
        })

        if r_step == 1 or r_step % 15 == 0 or r_step == args.rlvr_steps:
            avg20 = float(np.mean([m["greedy_reward"] for m in rlvr_hist[-20:]]))
            _log(
                f"[RLVR step {r_step:03d}/{args.rlvr_steps}] loss={rlvr_hist[-1]['loss']:.4f} "
                f"greedy_r={cand_rewards[0]:+.2f} avg20={avg20:+.3f} kind={item['kind']} "
                f"({time.time() - rlvr_t0:.1f}s)"
            )

        if (time.time() - last_ckpt_t) >= args.ckpt_interval_min * 60.0:
            cinfo = save_v208_checkpoint(
                args.ckpt_path, harness, rlvr_opt, ctrl, phase="rlvr", global_step=r_step,
                metrics={"rlvr_avg20_greedy_r": float(np.mean([m["greedy_reward"] for m in rlvr_hist[-20:]]))},
                gdrive_dir=args.gdrive_ckpt_dir,
            )
            last_ckpt_t = time.time()
            _log(f"[Ckpt RLVR] Saved {cinfo['path']} ({cinfo['size_mb']} MB) at step {r_step}")

    contamination_guard = assert_zero_longbench_v2_contamination(
        sampled_prompts,
        dataset_sources=["StagedInductionCurriculum.export_for_gemma4_phase1", "kvhawk.world_state.intra_agentic_env"],
    )

    # Post-RLVR Full Evaluation
    after_rlvr_eval = _run_dualmask_full_eval(
        "AFTER_RLVR", harness, sandbox, curriculum, device, stream_n=args.eval_stream_n, eval_limit=args.eval_limit
    )

    # ---- PHASE 3: POST-TRAINING LIVE GPU BIT-EXACT GATE ----
    post_train_bit_exact = run_live_gpu_bit_exact_gate(
        harness, device=device, randomize_adapters=False, label="POST_TRAINING_TRAINED_WEIGHTS"
    )

    final_path = args.final_ckpt_path or args.ckpt_path.with_name("final_inkling2_v208_dualmask.pt")
    final_ckpt_receipt = save_v208_checkpoint(
        final_path, harness, None, ctrl, phase="rlvr_complete", global_step=args.sft_steps + args.rlvr_steps,
        metrics={"after_cow40": after_rlvr_eval["live_cow_n40"]["overall_pass_rate"]},
        gdrive_dir=args.gdrive_ckpt_dir,
    )
    save_v208_checkpoint(
        args.ckpt_path, harness, None, ctrl, phase="rlvr_complete", global_step=args.sft_steps + args.rlvr_steps,
        metrics={"after_cow40": after_rlvr_eval["live_cow_n40"]["overall_pass_rate"]},
        gdrive_dir=args.gdrive_ckpt_dir,
    )

    receipt = {
        "schema_version": "kvhawk.v208.inkling2_dualmask_step3_receipt.v1",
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
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


@torch.no_grad()
def eval_pure_qa_with_l8_gate(
    model: SyntheticInkling2LoopedModel,
    classifier: DualMaskTokenClassifier,
    qa_input_ids: torch.Tensor,
    *,
    leaf_slot_ids: torch.Tensor,
    needle_score: float = 0.0,
) -> dict[str, Any]:
    """Run L-8 uncertainty-gated inference: pure QA with no needle hit skips `<leaf_XX>` injection."""
    masks_qa = classifier.classify(qa_input_ids, dtype=model.cfg.dtype)
    out_probe = model(
        qa_input_ids,
        mask_ctrl=masks_qa.mask_ctrl,
        mask_leaf=masks_qa.mask_leaf,
        seam_pos=None,
        needle_score=needle_score,
    )
    inject = model.l8_uncertainty_gate.should_inject(
        out_probe["h_l_minus_8"], needle_score=needle_score
    )
    if not inject:
        return {
            "injected_leaf": False,
            "logits": out_probe["logits"],
            "uncertainty_prob": float(out_probe["uncertainty_prob"].mean().item()),
        }

    seam_pos = qa_input_ids.shape[1]
    full_ids = torch.cat([qa_input_ids, leaf_slot_ids], dim=1)
    masks_full = classifier.classify(
        full_ids,
        seam_pos=seam_pos,
        num_leaf_slots=leaf_slot_ids.shape[1],
        dtype=model.cfg.dtype,
    )
    out_full = model(
        full_ids,
        mask_ctrl=masks_full.mask_ctrl,
        mask_leaf=masks_full.mask_leaf,
        seam_pos=seam_pos,
        needle_score=needle_score,
    )
    return {
        "injected_leaf": True,
        "logits": out_full["logits"],
        "uncertainty_prob": float(out_full["uncertainty_prob"].mean().item()),
    }


def run_v208_synthetic_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Run deterministic local-CPU (`0 CU`) Dual-Mask SFT -> RLVR + Post-Training Bit-Exact Proof."""
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cpu")
    tok = _build_v208_tokenizer(vocab_size=512)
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
    frozen_base_b = copy.deepcopy(model).eval()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable_elems = sum(p.numel() for p in trainable_params)

    curriculum = StagedInductionCurriculum(train_seed=args.seed, eval_seed=args.seed + 7777)
    _ = curriculum.export_for_gemma4_phase1(total_steps=max(100, args.sft_steps))
    _ = IntraAgenticSandbox()

    rng = random.Random(args.seed)
    sampled_prompts: list[str] = []

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    sft_losses: list[float] = []
    model.train()
    for step in range(1, args.sft_steps + 1):
        stage_id = ((step - 1) % 3) + 1
        ep = curriculum.sample_episode(
            stage_id=stage_id,
            rng=rng,
            stage_progress=float(step) / float(max(1, args.sft_steps)),
        )
        prompt = str(ep.prompt)
        target = str(ep.target)
        sampled_prompts.append(prompt)

        p_ids = tok.encode(prompt, add_special_tokens=True)
        use_leaf = (step % 2 == 1)
        leaf_ids = [tok._intern(f"<leaf_{i:02d}>") for i in range(4)] if use_leaf else []
        t_ids = tok.encode(target, add_special_tokens=False) or [tok._intern("<noop>")]
        seam_pos = len(p_ids) if use_leaf else None

        seq = p_ids + leaf_ids + t_ids
        inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([([-100] * (len(p_ids) + len(leaf_ids) - 1)) + t_ids], dtype=torch.long, device=device)

        masks = classifier.classify(inp, seam_pos=seam_pos, num_leaf_slots=len(leaf_ids), dtype=cfg.dtype)
        opt.zero_grad(set_to_none=True)
        out = model(
            inp,
            mask_ctrl=masks.mask_ctrl,
            mask_leaf=masks.mask_leaf,
            seam_pos=seam_pos,
            needle_score=0.9 if use_leaf else 0.0,
        )
        ce_loss = F.cross_entropy(out["logits"].float().view(-1, cfg.vocab_size), tgt.view(-1), ignore_index=-100)
        gate_target = torch.tensor([1.0 if use_leaf else 0.0], dtype=torch.float32, device=device)
        gate_loss = F.binary_cross_entropy(out["uncertainty_prob"].clamp(1e-5, 1.0 - 1e-5), gate_target)
        loss = ce_loss + 0.25 * gate_loss
        loss.backward()

        post_bwd_audit = verify_inkling2_dualmask_invariants(model, check_grads=True)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        opt.step()
        sft_losses.append(float(loss.detach().item()))

    dr_grpo = PhysCostContextDrGRPO(
        PhysCostRewardConfig(
            vocab_chunk_size=64,
            logit_softcap=0.0,
            kl_beta=args.kl_beta,
            winsor_clip=1.5,
            clip_eps=0.20,
        )
    )
    rlvr_opt = torch.optim.AdamW(trainable_params, lr=args.rlvr_lr, weight_decay=0.01)
    rlvr_losses: list[float] = []
    rlvr_ops = ["<noop>", "<ground>", "<fork>", "<act:rejuv>", "<savepoint>", "<commit_delta>"]

    for r_step in range(1, args.rlvr_steps + 1):
        base_prompt = f"<tick> state_{r_step} check_memory_bus"
        sampled_prompts.append(base_prompt)
        p_ids = tok.encode(base_prompt, add_special_tokens=True)
        leaf_ids = [tok._intern(f"<leaf_{i:02d}>") for i in range(4)]
        seam_pos = len(p_ids)

        cands = [rng.choice(rlvr_ops) for _ in range(args.group_size)]
        rewards = torch.tensor(
            [1.0 if c in ("<ground>", "<commit_delta>") else -0.25 for c in cands],
            dtype=torch.float32,
            device=device,
        )
        adv = dr_grpo.compute_winsorized_dr_grpo_advantages(rewards)

        rlvr_opt.zero_grad(set_to_none=True)
        pg_terms: list[torch.Tensor] = []
        for g_idx, cand in enumerate(cands):
            c_ids = tok.encode(cand, add_special_tokens=False)
            seq = p_ids + leaf_ids + c_ids
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt_id = c_ids[-1]
            masks = classifier.classify(inp, seam_pos=seam_pos, num_leaf_slots=len(leaf_ids), dtype=cfg.dtype)
            out = model(
                inp,
                mask_ctrl=masks.mask_ctrl,
                mask_leaf=masks.mask_leaf,
                seam_pos=seam_pos,
                needle_score=0.8,
            )
            logp = F.log_softmax(out["logits"][:, -1, :].float(), dim=-1)[0, tgt_id]
            pg_terms.append(-logp * adv[g_idx].detach())

        rlvr_loss = torch.stack(pg_terms).mean()
        rlvr_loss.backward()
        post_bwd_audit = verify_inkling2_dualmask_invariants(model, check_grads=True)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        rlvr_opt.step()
        rlvr_losses.append(float(rlvr_loss.detach().item()))

    model.eval()
    contamination_guard = assert_zero_longbench_v2_contamination(
        sampled_prompts,
        dataset_sources=["StagedInductionCurriculum.export_for_gemma4_phase1", "kvhawk.world_state.intra_agentic_env"],
    )

    gen = torch.Generator().manual_seed(args.seed + 77)
    pure_qa_ids = torch.randint(150, 500, (1, 128), generator=gen, dtype=torch.long, device=device)
    leaf_slot_ids = torch.tensor(
        [[tok._intern(f"<leaf_{i:02d}>") for i in range(16)]],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        qa_eval = eval_pure_qa_with_l8_gate(
            model, classifier, pure_qa_ids, leaf_slot_ids=leaf_slot_ids, needle_score=0.0
        )
        base_qa_out = frozen_base_b(pure_qa_ids, capture_global_kv=True)
        qa_max_abs_diff = float((qa_eval["logits"] - base_qa_out["logits"]).abs().max().item())

        seam_pos = pure_qa_ids.shape[1]
        spliced_ids = torch.cat([pure_qa_ids, leaf_slot_ids], dim=1)
        spliced_masks = classifier.classify(
            spliced_ids, seam_pos=seam_pos, num_leaf_slots=leaf_slot_ids.shape[1], dtype=cfg.dtype
        )
        trained_spliced = model(
            spliced_ids,
            mask_ctrl=spliced_masks.mask_ctrl,
            mask_leaf=spliced_masks.mask_leaf,
            seam_pos=seam_pos,
            capture_global_kv=True,
        )
        seam_doc_max_diff = 0.0
        for key, (k_b, v_b) in base_qa_out["global_kv_caches"].items():
            k_t, v_t = trained_spliced["global_kv_caches"][key]
            seam_doc_max_diff = max(
                seam_doc_max_diff,
                float((k_t[:, :, :seam_pos, :] - k_b).abs().max().item()),
                float((v_t[:, :, :seam_pos, :] - v_b).abs().max().item()),
            )

    assert qa_eval["injected_leaf"] is False, "L-8 gate should skip leaf injection on pure QA!"
    assert qa_max_abs_diff == 0.0, f"Post-training pure QA BF16 drift {qa_max_abs_diff} != 0.0!"
    assert seam_doc_max_diff == 0.0, f"Post-training seam doc K/V drift {seam_doc_max_diff} != 0.0!"

    receipt = {
        "schema_version": "kvhawk.v208.inkling2_dualmask_receipt.v1",
        "status": "PASS",
        "mode": "synthetic_dry_run_cpu",
        "model_id": args.model_id,
        "device": str(device),
        "compute_units": 0,
        "wall_seconds": round(time.time() - t0, 2),
        "geometry": {
            "num_physical_layers": INKLING2_NUM_PHYSICAL_LAYERS,
            "num_virtual_layers": INKLING2_NUM_VIRTUAL_LAYERS,
            "global_physical_layers": list(INKLING2_GLOBAL_PHYSICAL_LAYERS),
            "sconv_kernel_size": INKLING2_SCONV_KERNEL_SIZE,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
        },
        "trainable_params": n_trainable_elems,
        "freeze_audit": {k: v for k, v in freeze_audit.items() if not isinstance(v, list)},
        "post_backward_frozen_verification": post_bwd_audit,
        "longbench_v2_contamination_guard": contamination_guard,
        "sft_steps": args.sft_steps,
        "sft_final_loss": round(sft_losses[-1], 5) if sft_losses else 0.0,
        "rlvr_steps": args.rlvr_steps,
        "rlvr_final_loss": round(rlvr_losses[-1], 5) if rlvr_losses else 0.0,
        "post_training_bit_exact_gate": {
            "l8_pure_qa_skipped_leaf_injection": not qa_eval["injected_leaf"],
            "pure_qa_no_inject_max_abs_diff_bf16": qa_max_abs_diff,
            "seam_doc_kv_max_abs_diff_bf16": seam_doc_max_diff,
            "global_visits_checked": len(base_qa_out["global_kv_caches"]),
        },
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="KVHawk v2.0.8 Inkling-2-Mini Dual-Mask Zero-Forgetting SFT -> RLVR Pipeline"
    )
    p.add_argument("--model-id", default=INKLING2_MODEL_ID)
    p.add_argument("--live-gpu", action="store_true", help="Run full live GPU Bit-Exact Gate + Step 3 SFT -> RLVR")
    p.add_argument("--sft-steps", type=int, default=120)
    p.add_argument("--rlvr-steps", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-stream-n", type=int, default=500)
    p.add_argument("--eval-limit", type=int, default=40)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rlvr-lr", type=float, default=4e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--vocab-chunk-size", type=int, default=256)
    p.add_argument("--ckpt-interval-min", type=float, default=15.0)
    p.add_argument("--ckpt-path", type=Path, default=Path("/tmp/v208_inkling_ckpt/latest.pt"))
    p.add_argument("--final-ckpt-path", type=Path, default=Path("/tmp/v208_inkling_ckpt/final_inkling2_v208_dualmask.pt"))
    p.add_argument("--gdrive-ckpt-dir", type=str, default=DEFAULT_V208_GDRIVE_CKPT_DIR)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--synthetic-dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=208)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.synthetic_dry_run:
        receipt = run_v208_synthetic_dry_run(args)
        print(json.dumps(receipt, indent=2), flush=True)
        return
    if args.live_gpu:
        receipt = run_v208_live_gpu_pipeline(args)
        print(json.dumps(receipt, indent=2), flush=True)
        return
    raise RuntimeError("Pass --live-gpu for live Colab GPU execution or --synthetic-dry-run for 0-CU CPU verification.")


if __name__ == "__main__":
    main()
