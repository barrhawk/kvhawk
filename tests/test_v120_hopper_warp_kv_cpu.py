"""CPU unit tests for KVHawk v1.2.0 `Hopper-4bit-KV` (KVH-027):
  - STRICT `ZERO_TORCH_OK` at module import (`torch` and `triton` never imported)
  - Bit-exact round-trip for 4-bit contiguous nibble & 3-bit pure-uint32 `4x24` packers
  - Quantization SNR checks and exact algebraic verification of Zero-Point-Factored attention
  - `RooflineAudit` & `recommend_tile_schedule` across A100, H100, RTX PRO 6000 Blackwell, L4
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest


def test_strict_zero_torch_ok_import():
    """Module MUST import cleanly with ZERO torch or triton in sys.modules."""
    import kvhawk.triton_hopper_warp_kv as mod

    assert "torch" not in sys.modules, "ZERO_TORCH_OK violated: torch was imported!"
    assert "triton" not in sys.modules, "ZERO_TORCH_OK violated: triton was imported!"
    assert mod.HOPPER_WARP_KV_SCHEMA.startswith("kvhawk.")


def test_pack_unpack_4bit_nibbles_bit_exact():
    """4-bit nibble pack/unpack must be 100% bit-exact across D in {64, 128, 256, 512}."""
    from kvhawk.triton_hopper_warp_kv import (
        kv_bytes_per_token,
        pack_4bit_nibbles_np,
        unpack_4bit_nibbles_np,
    )

    rng = np.random.default_rng(2026)
    for d in (64, 128, 256, 512):
        codes = rng.integers(0, 16, size=(2, 4, 33, d), dtype=np.uint8)
        packed = pack_4bit_nibbles_np(codes)
        assert packed.dtype == np.uint8
        assert packed.shape == (2, 4, 33, d // 2)
        recovered = unpack_4bit_nibbles_np(packed)
        assert recovered.dtype == np.uint8
        np.testing.assert_array_equal(recovered, codes)

        b4 = kv_bytes_per_token(d, num_kv_heads=8, bits=4)
        b16 = kv_bytes_per_token(d, num_kv_heads=8, bits=16)
        assert b16 / b4 > 3.7, f"Expected >3.7x compression for 4-bit D={d}, got {b16 / b4:.2f}x"


def test_pack_unpack_3bit_4x24_bit_exact():
    """3-bit pure-uint32 `4x24` pack/unpack must be 100% bit-exact across D in {64, 128, 256, 512}."""
    from kvhawk.triton_hopper_warp_kv import (
        kv_bytes_per_token,
        pack_3bit_4x24_np,
        unpack_3bit_4x24_np,
    )

    rng = np.random.default_rng(777)
    for d in (64, 128, 256, 512):
        codes = rng.integers(0, 8, size=(2, 4, 29, d), dtype=np.uint8)
        packed = pack_3bit_4x24_np(codes)
        assert packed.dtype == np.int32
        assert packed.shape == (2, 4, 29, 3, d // 32)
        recovered = unpack_3bit_4x24_np(packed)
        assert recovered.dtype == np.uint8
        np.testing.assert_array_equal(recovered, codes)

        b3 = kv_bytes_per_token(d, num_kv_heads=8, bits=3)
        b16 = kv_bytes_per_token(d, num_kv_heads=8, bits=16)
        assert b16 / b3 > 4.9, f"Expected >4.9x compression for 3-bit D={d}, got {b16 / b3:.2f}x"


def test_quantize_dequantize_snr_and_zp_factored_attention_exactness():
    """Verify quantization SNR and exact algebraic equivalence of ZP-factored QK^T and PV."""
    from kvhawk.triton_hopper_warp_kv import (
        ZP_3BIT,
        ZP_4BIT,
        dequantize_3bit_affine_np,
        dequantize_4bit_affine_np,
        quantize_3bit_affine_np,
        quantize_4bit_affine_np,
        unpack_3bit_4x24_np,
        unpack_4bit_nibbles_np,
    )

    rng = np.random.default_rng(99)
    b, h_kv, n_rep, s, d = 1, 2, 4, 128, 128
    q = rng.standard_normal((b, h_kv, n_rep, d)).astype(np.float32)
    k = rng.standard_normal((b, h_kv, s, d)).astype(np.float32)
    v = rng.standard_normal((b, h_kv, s, d)).astype(np.float32)
    inv_sqrt_d = 1.0 / math.sqrt(d)

    for bits, q_fn, dq_fn, u_fn, zp, min_snr in [
        (4, quantize_4bit_affine_np, dequantize_4bit_affine_np, unpack_4bit_nibbles_np, ZP_4BIT, 18.0),
        (3, quantize_3bit_affine_np, dequantize_3bit_affine_np, unpack_3bit_4x24_np, ZP_3BIT, 13.5),
    ]:
        kp, ks = q_fn(k)
        vp, vs = q_fn(v)
        k_dq = dq_fn(kp, ks)
        v_dq = dq_fn(vp, vs)

        snr_k = 10.0 * math.log10(float(np.sum(k * k) / np.sum((k - k_dq) ** 2)))
        assert snr_k > min_snr, f"{bits}-bit K SNR {snr_k:.2f} dB < {min_snr} dB"

        # Reference attention over dequantized K, V
        scores_ref = np.einsum("bhgd,bhsd->bhgs", q, k_dq) * inv_sqrt_d
        scores_ref -= np.max(scores_ref, axis=-1, keepdims=True)
        probs_ref = np.exp(scores_ref)
        probs_ref /= np.sum(probs_ref, axis=-1, keepdims=True)
        out_ref = np.einsum("bhgs,bhsd->bhgd", probs_ref, v_dq)

        # Zero-point-factored attention (exact kernel formulation)
        k_codes = u_fn(kp).astype(np.float32)
        v_codes = u_fn(vp).astype(np.float32)
        q_sum_zp = np.sum(q, axis=-1, keepdims=True) * zp
        dot_raw = np.einsum("bhgd,bhsd->bhgs", q, k_codes)
        scores_zpf = (dot_raw - q_sum_zp) * (ks.astype(np.float32)[:, :, None, :] * inv_sqrt_d)
        scores_zpf -= np.max(scores_zpf, axis=-1, keepdims=True)
        probs_zpf = np.exp(scores_zpf)
        probs_zpf /= np.sum(probs_zpf, axis=-1, keepdims=True)
        p_v = probs_zpf * vs.astype(np.float32)[:, :, None, :]
        zp_v_scalar = zp * np.sum(p_v, axis=-1, keepdims=True)
        out_zpf = np.einsum("bhgs,bhsd->bhgd", p_v, v_codes) - zp_v_scalar

        np.testing.assert_allclose(out_zpf, out_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("gpu_key", ["A100", "H100", "RTX_PRO_6000_BLACKWELL", "L4"])
def test_roofline_audit_and_tile_schedule(gpu_key: str):
    """RooflineAudit must show KVH-027 4-bit below H100's issue budget and faster than 762f799."""
    from kvhawk.triton_hopper_warp_kv import analyze_roofline, resolve_gpu_profile

    prof = resolve_gpu_profile(gpu_key)
    a_lut = analyze_roofline(prof, "legacy_lut_3bit", batch_size=1, seq_len=65536, head_dim=128)
    a_u64 = analyze_roofline(prof, "nope_3bit_lo48_u64", batch_size=1, seq_len=65536, head_dim=128)
    a_3b = analyze_roofline(prof, "kvh027_3bit_u32_zpf", batch_size=1, seq_len=65536, head_dim=128)
    a_4b = analyze_roofline(prof, "kvh027_4bit_u8_zpf", batch_size=1, seq_len=65536, head_dim=128)

    assert a_4b.total_inst_per_byte < a_3b.total_inst_per_byte < a_u64.total_inst_per_byte < a_lut.total_inst_per_byte
    assert a_4b.predicted_effective_bw_gbs >= a_u64.predicted_effective_bw_gbs
    assert a_3b.predicted_effective_bw_gbs >= a_u64.predicted_effective_bw_gbs

    if gpu_key == "H100":
        assert a_4b.alu_bottlenecked is False, "KVH-027 4-bit must be below H100's ~7.2 inst/byte budget"
        assert a_u64.alu_bottlenecked is True, "762f799 lo48/u64 must be ALU-bottlenecked on H100"
        assert a_4b.recommended_schedule.use_tma is True
        assert a_4b.recommended_schedule.warp_specialize is True
    elif gpu_key == "A100":
        assert a_4b.recommended_schedule.use_tma is False
        assert a_4b.recommended_schedule.warp_specialize is False

    # JSON-serializable audit dictionary
    d = a_4b.to_dict()
    assert d["gpu_name"] == prof.name
    assert d["recommended_schedule"]["block_h"] == 16
