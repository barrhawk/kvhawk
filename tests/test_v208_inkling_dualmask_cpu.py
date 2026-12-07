"""KVHawk v2.0.8 Pre-GPU Bit-Exact Invariant Gate (`0 CU` Local CPU BF16 Proof).

Validates the `Inkling-2-Mini` Dual-Mask Zero-Forgetting Architecture:
  - Unit Test 1: Zero-Forgetting Proof (4,096-token Prose + QA in BF16 across
    all 24 physical layers / 48 virtual passes with randomized non-zero LoRA A & B).
    Asserts `max_abs_diff(logits_DualMask_NoInjB, logits_Frozen_BaseB) == 0.0`.
  - Unit Test 2: Seam Isolation Proof (Global Layers 5, 11, 17, 23 across all
    8 virtual global visits/tok). Appends 16 `<leaf_XX>` slots at `seam_pos = L_doc`
    with randomized non-zero `LeafPostConvKVLoRA` A & B. Asserts document K/V
    caches on `[0 : L_doc]` are bit-identical (`max_abs_diff == 0.0`) to Frozen
    `BaseB`, while `[L_doc : L_doc + 16]` has non-zero LoRA delta (`> 0`).
  - Unit Test 3: Mixed-Mask Selective Activation & Gradient Isolation. Runs a
    mixed prompt (document tokens + reactive control tokens + leaf slots) and
    asserts non-zero gradients in `ControlMaskedQOLoRA` & `LeafPostConvKVLoRA`
    while 100% of frozen trunk params have `grad is None`.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from kvhawk.world_state.inkling_dual_mask import (
    INKLING2_GLOBAL_PHYSICAL_LAYERS,
    INKLING2_NUM_PHYSICAL_LAYERS,
    INKLING2_NUM_VIRTUAL_LAYERS,
    ControlMaskedQOLoRA,
    DualMaskTokenClassifier,
    LeafPostConvKVLoRA,
    SeamIsolatedShortConv,
    SyntheticInkling2Config,
    SyntheticInkling2LoopedModel,
    freeze_inkling2_dualmask_trunk,
    verify_inkling2_dualmask_invariants,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _randomize_all_adapters_nonzero(model: SyntheticInkling2LoopedModel, *, seed: int = 208, scale: float = 0.5) -> None:
    """Randomize ALL trainable LoRA A & B, G1 gate, and CartridgeHop2Adapter weights to non-zero values."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, (ControlMaskedQOLoRA, LeafPostConvKVLoRA)):
                mod.lora_A.copy_(
                    torch.randn(mod.lora_A.shape, generator=gen, dtype=torch.float32).to(mod.lora_A.dtype) * scale
                )
                mod.lora_B.copy_(
                    torch.randn(mod.lora_B.shape, generator=gen, dtype=torch.float32).to(mod.lora_B.dtype) * scale
                )
        for layer in model.layers:
            layer.g1_gate.weight.copy_(
                torch.randn(layer.g1_gate.weight.shape, generator=gen, dtype=torch.float32).to(
                    layer.g1_gate.weight.dtype
                )
                * scale
            )
            layer.g1_gate.bias.copy_(
                torch.randn(layer.g1_gate.bias.shape, generator=gen, dtype=torch.float32).to(
                    layer.g1_gate.bias.dtype
                )
                * scale
            )
            if layer.cartridge_adapter is not None:
                for p in layer.cartridge_adapter.parameters():
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * scale)


def _zero_all_adapters(model: SyntheticInkling2LoopedModel) -> None:
    """Zero LoRA B / G1 / CartridgeHop2Adapter up-projections to represent Frozen BaseB."""
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, (ControlMaskedQOLoRA, LeafPostConvKVLoRA)):
                mod.lora_B.zero_()
        for layer in model.layers:
            layer.g1_gate.weight.zero_()
            layer.g1_gate.bias.zero_()
            if layer.cartridge_adapter is not None:
                for mod in layer.cartridge_adapter.t_k_up.values():
                    mod.weight.zero_()
                for mod in layer.cartridge_adapter.t_v_up.values():
                    mod.weight.zero_()


def _build_demo_vocab() -> dict[str, int]:
    vocab: dict[str, int] = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        # Reactive control tokens
        "<tick>": 10,
        "<noop>": 11,
        "<fork>": 12,
        "<ground>": 13,
        "<arm_whisker>": 14,
        "<act:rejuv>": 15,
        "<savepoint>": 16,
        "<rollback>": 17,
        "<commit_delta>": 18,
    }
    # 16 leaf slots: IDs 32..47
    for i in range(16):
        vocab[f"<leaf_{i:02d}>"] = 32 + i
    # Standard prose/QA tokens: IDs 100..499
    for i in range(400):
        vocab[f"word_{i}"] = 100 + i
    return vocab


class _MockTokenizer:
    def __init__(self) -> None:
        self._vocab = _build_demo_vocab()

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


def test_unit1_zero_forgetting_4k_prose_qa_bf16_bit_exact() -> None:
    """Unit Test 1: 4,096-token Prose + QA in BF16 across 24 physical / 48 virtual passes.

    With randomized non-zero LoRA A & B (`randn * 0.5`) and `mask_ctrl == 0`,
    `mask_leaf == 0`, Dual-Mask logits MUST be bit-identical (`max_abs_diff == 0.0`)
    to Frozen `BaseB`.
    """
    torch.manual_seed(2081)
    cfg = SyntheticInkling2Config(dtype=torch.bfloat16)
    base_model = SyntheticInkling2LoopedModel(cfg).eval()
    freeze_inkling2_dualmask_trunk(base_model)
    _zero_all_adapters(base_model)

    dualmask_model = copy.deepcopy(base_model).eval()
    _randomize_all_adapters_nonzero(dualmask_model, seed=2081, scale=0.5)

    # Confirm LoRA weights really are non-zero before the forward check
    non_zero_loras = sum(
        1
        for m in dualmask_model.modules()
        if isinstance(m, (ControlMaskedQOLoRA, LeafPostConvKVLoRA)) and float(m.lora_B.abs().max().item()) > 0.1
    )
    # 24 physical layers * 2 (q_proj, o_proj) + 4 global layers * 2 (leaf_k, leaf_v) = 56
    assert non_zero_loras == INKLING2_NUM_PHYSICAL_LAYERS * 2 + len(INKLING2_GLOBAL_PHYSICAL_LAYERS) * 2

    # 4,096-token pure prose + QA prompt (token IDs strictly in 100..499 -> zero ctrl, zero leaf)
    tok = _MockTokenizer()
    classifier = DualMaskTokenClassifier.from_tokenizer(tok)
    gen = torch.Generator().manual_seed(4096)
    input_ids = torch.randint(100, 500, (1, 4096), generator=gen, dtype=torch.long)

    masks = classifier.classify(input_ids, dtype=torch.bfloat16)
    assert not masks.has_ctrl
    assert not masks.has_leaf
    assert masks.seam_pos is None

    with torch.no_grad():
        out_base = base_model(input_ids, mask_ctrl=None, mask_leaf=None, seam_pos=None)
        out_dual = dualmask_model(
            input_ids,
            mask_ctrl=masks.mask_ctrl,
            mask_leaf=masks.mask_leaf,
            seam_pos=masks.seam_pos,
        )

    assert out_dual["virtual_layers_executed"] == INKLING2_NUM_VIRTUAL_LAYERS == 48
    logits_base = out_base["logits"]
    logits_dual = out_dual["logits"]
    assert logits_base.dtype == torch.bfloat16
    assert logits_dual.dtype == torch.bfloat16
    assert logits_base.shape == (1, 4096, cfg.vocab_size)

    max_abs_diff = float((logits_dual - logits_base).abs().max().item())
    assert max_abs_diff == 0.0, f"BF16 Zero-Forgetting VIOLATION: max_abs_diff={max_abs_diff}"
    # Bit-pattern equality check in int16 representation
    assert torch.equal(logits_dual.view(torch.int16), logits_base.view(torch.int16))


def test_unit2_seam_isolation_global_layers_bf16_bit_exact() -> None:
    """Unit Test 2: Seam Isolation Proof on Global Layers [5, 11, 17, 23] across ALL loop passes.

    Appends 16 `<leaf_XX>` slots with `mask_leaf == 1` at `seam_pos = L_doc` and
    randomized non-zero `LeafPostConvKVLoRA` A & B matrices:
      1. Document K/V caches at `[0 : L_doc]` remain bit-identical (`max_abs_diff == 0.0`)
         to Frozen `BaseB` on all 8 virtual global visits (`(5,0), (11,0..2), (17,0..2), (23,0)`).
      2. Leaf positions `[L_doc : L_doc + 16]` show non-zero LoRA delta (`max_abs_diff > 0`).
      3. Direct forward-seam check: mutating doc tail `[L_doc - 3 : L_doc]` produces
         `max_abs_diff == 0.0` on leaf `SeamIsolatedShortConv` outputs `[L_doc : L_doc + 16]`.
    """
    torch.manual_seed(2082)
    cfg = SyntheticInkling2Config(dtype=torch.bfloat16)
    base_model = SyntheticInkling2LoopedModel(cfg).eval()
    freeze_inkling2_dualmask_trunk(base_model)
    _zero_all_adapters(base_model)

    dualmask_model = copy.deepcopy(base_model).eval()
    _randomize_all_adapters_nonzero(dualmask_model, seed=2082, scale=0.5)

    l_doc = 128
    l_leaf = 16
    gen = torch.Generator().manual_seed(2082)
    doc_ids = torch.randint(100, 500, (1, l_doc), generator=gen, dtype=torch.long)
    leaf_ids = torch.arange(32, 32 + l_leaf, dtype=torch.long).unsqueeze(0)  # <leaf_00>..<leaf_15>
    full_ids = torch.cat([doc_ids, leaf_ids], dim=1)

    classifier = DualMaskTokenClassifier.from_tokenizer(_MockTokenizer())
    masks = classifier.classify(full_ids, seam_pos=l_doc, num_leaf_slots=l_leaf, dtype=torch.bfloat16)
    assert masks.seam_pos == l_doc
    assert int((masks.mask_leaf[:, :l_doc] > 0).sum().item()) == 0
    assert int((masks.mask_leaf[:, l_doc:] > 0).sum().item()) == l_leaf

    with torch.no_grad():
        out_base_doc = base_model(doc_ids, capture_global_kv=True)
        out_base_full = base_model(full_ids, seam_pos=l_doc, capture_global_kv=True)
        out_dual_full = dualmask_model(
            full_ids,
            mask_ctrl=masks.mask_ctrl,
            mask_leaf=masks.mask_leaf,
            seam_pos=l_doc,
            capture_global_kv=True,
        )

    expected_global_visits = {
        (5, 0),
        (11, 0),
        (11, 1),
        (11, 2),
        (17, 0),
        (17, 1),
        (17, 2),
        (23, 0),
    }
    assert set(out_dual_full["global_kv_caches"].keys()) == expected_global_visits
    assert set(out_base_doc["global_kv_caches"].keys()) == expected_global_visits

    for key in sorted(expected_global_visits):
        k_base_doc, v_base_doc = out_base_doc["global_kv_caches"][key]
        k_base_full, v_base_full = out_base_full["global_kv_caches"][key]
        k_dual_full, v_dual_full = out_dual_full["global_kv_caches"][key]

        # 1. Document span [0 : L_doc] MUST be bit-identical (max_abs_diff == 0.0) to Frozen BaseB!
        k_doc_diff = float((k_dual_full[:, :, :l_doc, :] - k_base_doc).abs().max().item())
        v_doc_diff = float((v_dual_full[:, :, :l_doc, :] - v_base_doc).abs().max().item())
        assert k_doc_diff == 0.0, f"Global visit {key}: doc K drift {k_doc_diff} != 0.0"
        assert v_doc_diff == 0.0, f"Global visit {key}: doc V drift {v_doc_diff} != 0.0"
        assert torch.equal(k_dual_full[:, :, :l_doc, :].view(torch.int16), k_base_doc.view(torch.int16))
        assert torch.equal(v_dual_full[:, :, :l_doc, :].view(torch.int16), v_base_doc.view(torch.int16))

        # 2. Leaf span [L_doc : L_doc + 16] MUST show non-zero LoRA delta (> 0)!
        k_leaf_diff = float((k_dual_full[:, :, l_doc:, :] - k_base_full[:, :, l_doc:, :]).abs().max().item())
        v_leaf_diff = float((v_dual_full[:, :, l_doc:, :] - v_base_full[:, :, l_doc:, :]).abs().max().item())
        assert k_leaf_diff > 0.0, f"Global visit {key}: leaf K delta should be > 0, got {k_leaf_diff}"
        assert v_leaf_diff > 0.0, f"Global visit {key}: leaf V delta should be > 0, got {v_leaf_diff}"

    # 3. Direct forward-bleed isolation proof on SeamIsolatedShortConv (k=4)
    sconv = SeamIsolatedShortConv(dim=32, kernel_size=4).to(dtype=torch.bfloat16)
    x_a = torch.randn(1, l_doc + l_leaf, 32, dtype=torch.bfloat16)
    x_b = x_a.clone()
    # Perturb the 3 document tail states immediately before seam_pos
    x_b[:, l_doc - 3 : l_doc, :] += 5.0
    with torch.no_grad():
        y_a = sconv(x_a, seam_pos=l_doc)
        y_b = sconv(x_b, seam_pos=l_doc)
    assert float((y_a[:, l_doc:, :] - y_b[:, l_doc:, :]).abs().max().item()) == 0.0


def test_unit3_mixed_mask_selective_activation_and_gradient_isolation() -> None:
    """Unit Test 3: Mixed-Mask Selective Activation & Gradient Isolation.

    Runs a mixed prompt containing document tokens (`mask_ctrl=0`), reactive
    control tokens (`mask_ctrl=1`), and leaf slots (`mask_leaf=1`):
      - Non-zero gradients flow into `ControlMaskedQOLoRA` (all 24 layers) and
        `LeafPostConvKVLoRA` (global layers 5, 11, 17, 23).
      - 100% of frozen base params (all 128 MoE experts, cross-pass rank-64
        message gates, learned sinks, rel-pos biases, short-convs, base
        W_Q/W_K/W_V/W_O, embeddings, norms) have `grad is None`.
      - `verify_inkling2_dualmask_invariants(model, check_grads=True)` PASSES.
    """
    torch.manual_seed(2083)
    cfg = SyntheticInkling2Config(dtype=torch.float32)  # FP32 for crisp gradient assertions on CPU
    model = SyntheticInkling2LoopedModel(cfg).train()
    freeze_report = freeze_inkling2_dualmask_trunk(model)
    _randomize_all_adapters_nonzero(model, seed=2083, scale=0.2)

    # Confirm all frozen categories were detected and frozen
    assert freeze_report["frozen_moe"] == INKLING2_NUM_PHYSICAL_LAYERS * 3  # router + w1 + w2
    assert freeze_report["frozen_cross_pass_gates"] == 12 * 2  # core layers 6..17 down + up
    assert freeze_report["frozen_sinks"] == INKLING2_NUM_PHYSICAL_LAYERS * 2
    assert freeze_report["frozen_rel_pos_bias"] == INKLING2_NUM_PHYSICAL_LAYERS
    assert freeze_report["frozen_short_convs"] == INKLING2_NUM_PHYSICAL_LAYERS * 2
    assert freeze_report["trainable_ctrl_qo_lora"] == INKLING2_NUM_PHYSICAL_LAYERS * 4  # q/o * A/B
    assert freeze_report["trainable_leaf_kv_lora"] == len(INKLING2_GLOBAL_PHYSICAL_LAYERS) * 4  # k/v * A/B

    # Mixed prompt: 24 doc tokens + 9 reactive control tokens + 4 leaf slots
    doc_part = list(range(100, 124))
    ctrl_part = [10, 11, 12, 13, 14, 15, 16, 17, 18]  # <tick>..<commit_delta>
    leaf_part = [32, 33, 34, 35]  # <leaf_00>..<leaf_03>
    seam_pos = len(doc_part) + len(ctrl_part)
    input_ids = torch.tensor([doc_part + ctrl_part + leaf_part], dtype=torch.long)

    classifier = DualMaskTokenClassifier.from_tokenizer(_MockTokenizer())
    masks = classifier.classify(input_ids, seam_pos=seam_pos, num_leaf_slots=len(leaf_part), dtype=torch.float32)
    assert int((masks.mask_ctrl > 0).sum().item()) == len(ctrl_part) + len(leaf_part)
    assert int((masks.mask_leaf > 0).sum().item()) == len(leaf_part)

    model.zero_grad(set_to_none=True)
    out = model(
        input_ids,
        mask_ctrl=masks.mask_ctrl,
        mask_leaf=masks.mask_leaf,
        seam_pos=seam_pos,
        needle_score=0.85,
    )
    # Loss covers both logits and the L-8 uncertainty gate so all 5 trainable groups receive grads
    loss = out["logits"].pow(2).mean() + (out["uncertainty_prob"] - 1.0).pow(2).mean()
    loss.backward()

    # Strict gradient isolation verification across 100% of frozen params
    grad_report = verify_inkling2_dualmask_invariants(model, check_grads=True)
    assert grad_report["frozen_total"] == freeze_report["total_frozen"]

    # Verify non-zero gradients in ControlMaskedQOLoRA (all 24 physical layers)
    ctrl_lora_with_grad = 0
    leaf_lora_with_grad = 0
    for layer in model.layers:
        for proj in (layer.q_proj, layer.o_proj):
            assert proj.lora_A.grad is not None and float(proj.lora_A.grad.abs().sum().item()) > 0.0
            assert proj.lora_B.grad is not None and float(proj.lora_B.grad.abs().sum().item()) > 0.0
            ctrl_lora_with_grad += 2
        if layer.is_global:
            assert layer.leaf_k_lora is not None and layer.leaf_v_lora is not None
            for lmod in (layer.leaf_k_lora, layer.leaf_v_lora):
                assert lmod.lora_A.grad is not None and float(lmod.lora_A.grad.abs().sum().item()) > 0.0
                assert lmod.lora_B.grad is not None and float(lmod.lora_B.grad.abs().sum().item()) > 0.0
                leaf_lora_with_grad += 2

    assert ctrl_lora_with_grad == INKLING2_NUM_PHYSICAL_LAYERS * 4
    assert leaf_lora_with_grad == len(INKLING2_GLOBAL_PHYSICAL_LAYERS) * 4
    assert model.l8_uncertainty_gate.l8_proj.weight.grad is not None
    assert float(model.l8_uncertainty_gate.l8_proj.weight.grad.abs().sum().item()) > 0.0


def test_l8_uncertainty_gate_skips_pure_qa_and_zero_torch_ok() -> None:
    """Verify L-8 uncertainty gate skips pure QA by default AND `world_state` remains `ZERO_TORCH_OK`."""
    torch.manual_seed(2084)
    cfg = SyntheticInkling2Config(dtype=torch.bfloat16)
    model = SyntheticInkling2LoopedModel(cfg).eval()
    h = torch.randn(1, 16, cfg.d_model, dtype=torch.bfloat16)
    # Default initialized gate is conservative -> pure QA with needle_score=0.0 skips leaf injection
    assert model.l8_uncertainty_gate.should_inject(h, needle_score=0.0) is False

    # Verify importing `kvhawk.world_state` does NOT import `torch`
    code = (
        "import sys; import kvhawk.world_state; "
        "assert 'torch' not in sys.modules, 'world_state eagerly imported torch!'; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "OPENBLAS_NUM_THREADS": "1"},
    )
    assert "ZERO_TORCH_OK" in proc.stdout
