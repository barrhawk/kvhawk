"""CPU unit tests for KVHawk v1.2.1: KVH-301 (CarrierKV) + KVH-303 (BlackwellDeterministicGate).

Verifies:
  1. STRICT ZERO_TORCH_OK at module import (`assert "torch" not in sys.modules`).
  2. Exact forward/inverse RoPE identity (`< 1e-5`) for `half_split` and `interleaved`.
  3. Exact O(1) carrier logit regeneration (`< 1e-5` vs explicit `q . RoPE(c_h, i)`)
     including GQA (`H_q > H_kv`) and both RoPE layouts.
  4. Exact 2-bit and 3-bit `uint32` bit-packing roundtrip.
  5. SQNR gain of `+3..+12 dB` on carrier-dominated Pre-RoPE keys (3-bit and 2-bit)
     over naive Hadamard without carrier subtraction, plus exact agreement between
     `attention_logits()` (O(1) regen) and materialized `decode_full_post_rope()`.
  6. `BlackwellDeterministicGate` canonical batch planning, env patch, and SHA-256
     greedy-verdict + byte-identical logit verification (pass on invariant runs,
     fail with exact flip/diff metrics when dynamic-batch noise perturbs logits).
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from kvhawk.carrier_kv_and_det import (
    BlackwellDetConfig,
    BlackwellDeterministicGate,
    CarrierKVCodec,
    CarrierKVConfig,
    apply_rope,
    build_prompt_record,
    compute_rope_cos_sin,
    compute_sqnr_db,
    pack_codes_uint32,
    regenerate_carrier_logits,
    unpack_codes_uint32,
)


def test_zero_torch_ok_on_import() -> None:
    """Module import must NEVER pull in torch, triton, or transformers."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert "transformers" not in sys.modules


@pytest.mark.parametrize("layout", ["half_split", "interleaved"])
def test_rope_forward_inverse_exact(layout: str) -> None:
    rng = np.random.default_rng(7)
    h_kv, seq_len, d = 4, 64, 128
    k_pre = rng.standard_normal((h_kv, seq_len, d)).astype(np.float32)
    pos = np.arange(seq_len, dtype=np.int64)
    cos, sin = compute_rope_cos_sin(pos, d, rope_theta=1_000_000.0)

    k_post = apply_rope(k_pre, cos, sin, layout=layout, inverse=False)
    k_rec = apply_rope(k_post, cos, sin, layout=layout, inverse=True)
    max_err = float(np.max(np.abs(k_pre - k_rec)))
    assert max_err < 1e-5, f"Inverse RoPE error {max_err} >= 1e-5"


@pytest.mark.parametrize("layout", ["half_split", "interleaved"])
@pytest.mark.parametrize("h_q,h_kv", [(8, 8), (32, 8)])
def test_o1_carrier_logit_regeneration_exact(layout: str, h_q: int, h_kv: int) -> None:
    """O(1) frequency-pair carrier logit regen must match explicit q . RoPE(c_h, i) to < 1e-5."""
    rng = np.random.default_rng(42)
    seq_len, d = 128, 128
    q_steps = 4
    q = rng.standard_normal((q_steps, h_q, d)).astype(np.float32)
    carrier = rng.standard_normal((h_kv, d)).astype(np.float32) * 3.0
    pos = np.arange(seq_len, dtype=np.int64)
    cos, sin = compute_rope_cos_sin(pos, d, rope_theta=1_000_000.0)
    scale = 1.0 / math.sqrt(float(d))

    # O(1) per-head regeneration
    fast_logits = regenerate_carrier_logits(q, carrier, cos, sin, layout=layout, scale=scale)

    # Explicit reference: materialize RoPE(c_h, i) for every token i
    c_broad = np.broadcast_to(carrier[:, None, :], (h_kv, seq_len, d))
    c_post = apply_rope(c_broad, cos, sin, layout=layout, inverse=False)
    if h_q != h_kv:
        c_post = np.repeat(c_post, h_q // h_kv, axis=0)
    ref_logits = np.einsum("qhd,hld->qhl", q, c_post) * scale

    max_err = float(np.max(np.abs(fast_logits - ref_logits)))
    assert fast_logits.shape == (q_steps, h_q, seq_len)
    assert max_err < 1e-5, f"O(1) carrier logit regen max_err={max_err:.3e} >= 1e-5"


@pytest.mark.parametrize("bits", [2, 3])
def test_uint32_pack_unpack_roundtrip(bits: int) -> None:
    rng = np.random.default_rng(123 + bits)
    codes = rng.integers(0, 1 << bits, size=(4, 32, 128), dtype=np.uint8)
    packed = pack_codes_uint32(codes, bits=bits)
    unpacked = unpack_codes_uint32(packed, dim=128, bits=bits)
    assert packed.dtype == np.uint32
    assert np.array_equal(codes, unpacked)


@pytest.mark.parametrize("bits", [3, 2])
def test_carrier_kv_sqnr_gain_and_logit_consistency(bits: int) -> None:
    """On carrier-dominated Pre-RoPE keys, CarrierKV must beat naive Hadamard by >= +3 dB SQNR."""
    rng = np.random.default_rng(999 + bits)
    h_kv, h_q, seq_len, d = 8, 32, 256, 128

    # Synthetic bias-free Pre-RoPE keys with strong per-head carrier (~75% energy, realistic Qwen3/Llama-3)
    true_carrier = rng.standard_normal((h_kv, d)).astype(np.float32) * 2.2
    residual = rng.standard_normal((h_kv, seq_len, d)).astype(np.float32) * 1.0
    k_pre = true_carrier[:, None, :] + residual

    pos = np.arange(seq_len, dtype=np.int64)
    cos, sin = compute_rope_cos_sin(pos, d, rope_theta=1_000_000.0)
    k_post = apply_rope(k_pre, cos, sin, layout="half_split", inverse=False)

    codec = CarrierKVCodec(CarrierKVConfig(head_dim=d, bits=bits, rope_layout="half_split"))
    payload = codec.encode_pre_rope(k_pre, cos, sin)
    k_carrier_rec = codec.decode_full_post_rope(payload, cos, sin)
    k_naive_rec = codec.naive_hadamard_roundtrip(k_post)

    sqnr_carrier = compute_sqnr_db(k_post, k_carrier_rec)
    sqnr_naive = compute_sqnr_db(k_post, k_naive_rec)
    gain_db = sqnr_carrier - sqnr_naive
    assert gain_db >= 3.0, (
        f"Expected >= +3.0 dB SQNR gain at {bits}-bit, got {gain_db:.2f} dB "
        f"(carrier={sqnr_carrier:.2f} dB, naive={sqnr_naive:.2f} dB)"
    )

    # Also verify encode_post_rope recovers the same carrier & SQNR
    payload_from_post = codec.encode_post_rope(k_post, cos, sin)
    assert float(np.max(np.abs(payload.carrier - payload_from_post.carrier))) < 1e-4

    # Verify attention_logits (O(1) regen) matches explicit q . decode_full_post_rope to < 1e-5
    q = rng.standard_normal((h_q, d)).astype(np.float32)
    scale = 1.0 / math.sqrt(float(d))
    logits_o1 = codec.attention_logits(q, payload, cos, sin, scale=scale)
    k_full_exp = np.repeat(k_carrier_rec, h_q // h_kv, axis=0)
    logits_explicit = np.einsum("hd,hld->hl", q, k_full_exp) * scale
    max_logit_err = float(np.max(np.abs(logits_o1 - logits_explicit)))
    assert max_logit_err < 1e-5, f"attention_logits O(1) mismatch: {max_logit_err:.3e}"

    # Verify amortized carrier overhead is tiny (< 10 B/tok at L=256)
    assert payload.carrier_amortized_bytes_per_token() < 10.0


def test_blackwell_deterministic_gate_pass_and_fail() -> None:
    """Verify env patch, canonical batch planning, and SHA-256 invariance auditing."""
    gate = BlackwellDeterministicGate(BlackwellDetConfig(fixed_batch_size=1, seed=42))
    env = gate.build_env_patch()
    assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"

    # Canonical batch planning is order-invariant
    items_a = [(f"p{i:02d}", f"prompt_{i}") for i in range(8)]
    items_b = list(reversed(items_a))
    assert gate.plan_invariant_batches(items_a) == gate.plan_invariant_batches(items_b)

    # Build 4 identical runs (different batch_size / order labels, shuffled record order)
    rng = np.random.default_rng(2026)
    base_logits = [rng.standard_normal((16,)).astype(np.float32) for _ in range(16)]
    base_tokens = [[int(np.argmax(lg))] for lg in base_logits]

    invariant_runs = []
    for run_idx, (bs, order_id) in enumerate([(1, 0), (2, 1), (4, 2), (8, 0)]):
        perm = rng.permutation(16)
        recs = [
            build_prompt_record(f"p{i:02d}", base_tokens[i], base_logits[i])
            for i in perm
        ]
        invariant_runs.append((f"det_B{bs}_O{order_id}", bs, order_id, recs))

    report_pass = gate.verify_runs(invariant_runs, mode="blackwell_det_gate")
    assert report_pass.gate_passed is True
    assert report_pass.overall_greedy_verdict_flip_rate == 0.0
    assert report_pass.overall_byte_identical_logit_rate == 1.0
    assert report_pass.worst_max_abs_logit_diff == 0.0

    # Now inject realistic Blackwell dynamic-batching logit perturbation & 2 near-tie flips
    noisy_runs = [invariant_runs[0]]
    noisy_recs = []
    for i in range(16):
        lg = base_logits[i].copy()
        if i in (0, 1):
            # Flip argmax
            top = int(np.argmax(lg))
            other = (top + 1) % lg.shape[0]
            lg[other] = lg[top] + 0.05
            toks = [other]
        else:
            lg = lg + np.float32(1e-3)
            toks = base_tokens[i]
        noisy_recs.append(build_prompt_record(f"p{i:02d}", toks, lg))
    noisy_runs.append(("unprotected_B8_O1", 8, 1, noisy_recs))

    report_fail = gate.verify_runs(noisy_runs, mode="unprotected_dynamic")
    assert report_fail.gate_passed is False
    assert report_fail.overall_greedy_verdict_flip_rate == pytest.approx(2.0 / 16.0)
    assert report_fail.overall_byte_identical_logit_rate == 0.0
    assert report_fail.worst_max_abs_logit_diff > 0.0
    d_out = report_fail.to_dict()
    assert d_out["gate_passed"] is False
    assert len(d_out["runs"]) == 1
