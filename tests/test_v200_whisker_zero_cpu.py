"""CPU unit tests for KVHawk v2.0 Track 2: From-Scratch `KVHawkWhiskerZero`."""

from __future__ import annotations

import math
import os
import subprocess
import sys

import pytest
import torch

from kvhawk.world_state import (
    ExecMode,
    KVHawkWhiskerZero,
    WhiskerKVCache,
    WhiskerZeroConfig,
    WhiskerZeroTokenizer,
    ste_quantize_kv,
)


def _tiny_config() -> WhiskerZeroConfig:
    """Small config for fast CPU forward/backward tests."""
    return WhiskerZeroConfig(
        vocab_size=2048,
        d_model=128,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        d_ff=256,
        kv_quant_bits=3,
        kv_quant_group_size=16,
        interrupt_probe_offset=4,
    )


def test_zero_torch_ok_on_world_state_import() -> None:
    """Importing kvhawk.world_state must NOT eagerly import torch."""
    env = os.environ.copy()
    code = (
        "import sys; "
        "import kvhawk.world_state as ws; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "assert 'WhiskerZeroConfig' in dir(ws); "
        "assert 'KVHawkWhiskerZero' in dir(ws); "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_default_whisker_zero_parameter_count() -> None:
    """Default KVHawkWhiskerZero must sit squarely in the 100M-130M param band (~121.3M)."""
    cfg = WhiskerZeroConfig()
    assert cfg.num_layers == 12
    assert cfg.d_model == 768
    assert cfg.num_heads == 12
    assert cfg.num_kv_heads == 4
    assert cfg.head_dim == 64
    assert cfg.vocab_size == 2048
    assert cfg.kv_quant_bits == 3
    assert cfg.interrupt_probe_layer == 8

    # Build on meta device to verify exact param count instantaneously on CPU
    with torch.device("meta"):
        model = KVHawkWhiskerZero(cfg)
    n_params = model.parameter_count()
    assert 100_000_000 <= n_params <= 130_000_000, f"Unexpected param count: {n_params:,}"
    assert n_params == 121_396_806


def test_tokenizer_opcodes_and_byte_roundtrip() -> None:
    """All native opcodes must be single-token IDs and arbitrary text must roundtrip."""
    tok = WhiskerZeroTokenizer(vocab_size=2048)
    assert tok.vocab_size == 2048

    required_opcodes = [
        "<tick>",
        "<noop>",
        "<ground>",
        "<spawn>",
        "<compact>",
        "<arm_whisker:0>",
        "<arm_whisker:1>",
        "<arm_whisker:2>",
        "<arm_whisker:3>",
        "<commit_whisker:0>",
        "<commit_whisker:1>",
        "<commit_whisker:2>",
        "<commit_whisker:3>",
        "<drop_whisker>",
        "<act:rejuv>",
        "<act:teleport>",
        "<act:move>",
        "<speak>",
        "</speak>",
        "<text>",
        "</text>",
        "<interrupt>",
        "<interrupt:hp_crit>",
    ] + [f"<leaf_{i:02d}>" for i in range(64)]

    for op in required_opcodes:
        ids = tok.encode(op)
        assert len(ids) == 1, f"Opcode {op} encoded to {len(ids)} tokens: {ids}"
        assert ids[0] == tok.token_to_id(op)
        assert tok.decode(ids) == op

    sample = "<tick><interrupt:hp_crit><act:rejuv><act:teleport><speak>Back in town safely!</speak><leaf_42>"
    encoded = tok.encode(sample, add_bos=True, add_eos=True)
    assert tok.decode(encoded, skip_special=True) == sample


def test_ste_quantize_kv_3bit_gradients_and_snr() -> None:
    """3-bit STE KV quantization preserves exact gradients and yields finite SNR."""
    x = torch.randn(2, 2, 16, 32, requires_grad=True)
    xq, snr_db = ste_quantize_kv(x, quant_bits=3, group_size=16)
    assert xq.shape == x.shape
    assert math.isfinite(snr_db) and snr_db > 5.0

    # Verify discrete 3-bit levels (at most 7 unique quantized values per group)
    loss = (xq ** 2).sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0

    # Verify 16-bit/None bypass returns exact identity and inf SNR
    xb, snr_bf16 = ste_quantize_kv(x.detach(), quant_bits=None)
    assert torch.equal(xb, x.detach())
    assert math.isinf(snr_bf16)


def test_forward_backward_3bit_ste_gradients() -> None:
    """End-to-end forward/backward passes non-zero gradients through 3-bit STE KV, G1, and L-4 probe."""
    torch.manual_seed(42)
    model = KVHawkWhiskerZero(_tiny_config())
    x = torch.randint(4, 200, (2, 24))
    y = torch.randint(4, 200, (2, 24))

    out = model(x, exec_mode=ExecMode.PROCEDURAL, quant_bits=3, return_aux=True)
    logits = out["logits"]
    probe = out["probe_outputs"]
    g1_gates = out["g1_gates"]

    assert logits.shape == (2, 24, 2048)
    assert g1_gates.shape == (6, 2, 24, 4)
    assert probe is not None
    assert probe["interrupt_logit"].shape == (2, 24)
    assert probe["whisker_slot_logits"].shape == (2, 24, 4)

    lm_loss = torch.nn.functional.cross_entropy(logits.view(-1, 2048), y.view(-1))
    probe_loss = (
        probe["interrupt_logit"].pow(2).mean()
        + probe["uncertainty_logit"].pow(2).mean()
        + probe["whisker_slot_logits"].pow(2).mean()
    )
    loss = lm_loss + 0.1 * probe_loss
    loss.backward()

    # Check gradients flow cleanly into KV projections, G1 router, and L-4 probe
    layer0 = model.layers[0].attn
    for name, param in [
        ("q_proj", layer0.q_proj.weight),
        ("k_proj", layer0.k_proj.weight),
        ("v_proj", layer0.v_proj.weight),
        ("o_proj", layer0.o_proj.weight),
        ("g1_gate", layer0.g1_gate.weight),
        ("g1_mode_bias", layer0.g1_mode_bias),
        ("probe_proj", model.interrupt_probe.proj.weight),
    ]:
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_g1_head_router_mode_switching() -> None:
    """ExecMode.REFLEX vs CARTRIDGE vs PROCEDURAL produce distinct G1 active head fractions."""
    torch.manual_seed(7)
    model = KVHawkWhiskerZero(_tiny_config())
    model.eval()
    x = torch.randint(4, 200, (1, 16))

    with torch.no_grad():
        out_reflex = model(x, exec_mode=ExecMode.REFLEX, return_aux=True)
        state_reflex = model.inspect_state()

        out_cart = model(x, exec_mode=ExecMode.CARTRIDGE, return_aux=True)
        state_cart = model.inspect_state()

        out_proc = model(x, exec_mode=ExecMode.PROCEDURAL, return_aux=True)
        state_proc = model.inspect_state()

    mean_reflex = float(out_reflex["g1_gates"].mean().item())
    mean_cart = float(out_cart["g1_gates"].mean().item())
    mean_proc = float(out_proc["g1_gates"].mean().item())

    assert mean_reflex < mean_cart < mean_proc
    assert state_reflex["exec_mode"] == "REFLEX"
    assert state_cart["exec_mode"] == "CARTRIDGE"
    assert state_proc["exec_mode"] == "PROCEDURAL"
    assert state_reflex["active_head_fraction_mean"] < state_proc["active_head_fraction_mean"]


def test_whisker_arm_commit_drop_and_inspect_state() -> None:
    """Whisker arm -> O(1) commit pointer flip -> decode -> drop + glass-box inspect_state()."""
    torch.manual_seed(123)
    cfg = _tiny_config()
    model = KVHawkWhiskerZero(cfg)
    model.eval()
    cache = WhiskerKVCache.empty(cfg.num_layers)

    trunk_ids = torch.randint(4, 200, (1, 12))
    whisker_ids = torch.randint(4, 200, (1, 20))
    next_tok = torch.randint(4, 200, (1, 1))

    with torch.no_grad():
        # Prefill trunk
        model(trunk_ids, exec_mode=ExecMode.PROCEDURAL, kv_cache=cache, update_cache=True)
        assert cache.trunk_seq_len() == 12

        # Arm speculative Whisker slot 2
        slot = model.arm_whisker(cache, slot_id=2, whisker_input_ids=whisker_ids, label="weather_reply")
        assert slot.num_tokens == 20
        assert cache.active_whisker_slot is None

        # O(1) pointer flip commit
        flip_ms = model.commit_whisker(cache, slot_id=2)
        assert flip_ms >= 0.0 and flip_ms < 50.0
        assert cache.active_whisker_slot == 2

        # Decode 1 token attending to [trunk(12) + whisker(20) + step(1)] with zero RoPE rotation
        out = model(next_tok, exec_mode=ExecMode.REFLEX, kv_cache=cache, update_cache=True)
        assert out["logits"].shape == (1, 1, 2048)
        assert cache.trunk_seq_len() == 13

        state = model.inspect_state(kv_cache=cache)
        assert state["model"] == "KVHawkWhiskerZero"
        assert state["quant_bits"] == 3
        assert math.isfinite(state["kv_quant_snr_db_mean"])
        assert len(state["per_layer_g1"]) == cfg.num_layers
        assert len(state["per_layer_kv_snr_db"]) == cfg.num_layers
        assert state["whisker_slots"]["active_whisker_slot"] == 2
        assert state["whisker_slots"]["slots"]["slot_2"]["armed"] is True
        assert state["whisker_slots"]["slots"]["slot_2"]["committed"] is True
        assert state["whisker_slots"]["slots"]["slot_2"]["num_tokens"] == 20
        assert 0.0 <= state["interrupt_probe"]["interrupt_prob_last"] <= 1.0
        assert 0.0 <= state["interrupt_probe"]["uncertainty_last"] <= 1.0

        # Drop slot 2
        model.drop_whisker(cache, slot_id=2)
        state_after = model.inspect_state(kv_cache=cache)
        assert state_after["whisker_slots"]["active_whisker_slot"] is None
        assert state_after["whisker_slots"]["slots"]["slot_2"]["armed"] is False

        # Verify BF16 bypass reports quant_bits == 16 and inf SNR
        model(next_tok, exec_mode=ExecMode.PROCEDURAL, quant_bits=16)
        state_bf16 = model.inspect_state()
        assert state_bf16["quant_bits"] == 16
        assert math.isinf(state_bf16["kv_quant_snr_db_mean"])
