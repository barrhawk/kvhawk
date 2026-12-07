"""CPU unit tests for KVHawk v1.2.0 Play 4: TRQ-2Bit + GaugeRoPE + Kronecker k_pe.

Enforces:
- ZERO_TORCH_OK (`"torch" not in sys.modules` and `"triton" not in sys.modules`)
- Exact uint32 bit-pack/unpack round-trip (16 x 2-bit values per uint32)
- Exact Givens rotation tree orthogonality & invertibility
- Measurable SNR and cosine similarity gain of TRQ-2Bit over naive 2-bit on outlier-heavy KV
- GaugeRoPE SO(2) commutativity with RoPE & inner-product invariance
- Kronecker-separable k_pe reconstruction & MLA byte-budget accounting vs 324 B/L/tok baseline
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import kvhawk.sub3bit_trq as sub3bit_trq
from kvhawk.sub3bit_trq import (
    MLA_3B_FP16KPE_BASELINE_BYTES_PER_LAYER,
    GaugeRoPEProjector,
    TRQ2BitQuantizer,
    pack_2bit_uint32,
    quantization_metrics,
    unpack_2bit_uint32,
)


def test_zero_torch_ok() -> None:
    """Module import must never load torch or triton."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert hasattr(sub3bit_trq, "TRQ2BitQuantizer")
    assert hasattr(sub3bit_trq, "GaugeRoPEProjector")


@pytest.mark.parametrize("shape", [(16,), (7, 64), (4, 32, 128), (2, 4, 16, 512)])
def test_pack_unpack_2bit_uint32_exact_roundtrip(shape: tuple[int, ...]) -> None:
    """Bit-packing 16 2-bit codes per uint32 must round-trip bit-for-bit."""
    rng = np.random.default_rng(1234)
    codes = rng.integers(0, 4, size=shape, dtype=np.uint8)
    packed = pack_2bit_uint32(codes)
    assert packed.dtype == np.uint32
    assert packed.shape == (*shape[:-1], shape[-1] // 16)
    unpacked = unpack_2bit_uint32(packed, dim=shape[-1])
    assert unpacked.dtype == np.uint8
    assert unpacked.shape == shape
    np.testing.assert_array_equal(unpacked, codes)


def test_pack_2bit_validation() -> None:
    with pytest.raises(ValueError, match="multiple of 16"):
        pack_2bit_uint32(np.zeros((4, 12), dtype=np.uint8))
    with pytest.raises(ValueError, match="range \\[0, 3\\]"):
        pack_2bit_uint32(np.array([0, 1, 2, 4] * 4, dtype=np.uint8))


def test_givens_tree_exact_orthogonality() -> None:
    """Forward + inverse Givens rotation tree must be orthogonal to float32 precision."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((256, 128)).astype(np.float32)
    # Inject strong channel outliers
    x[:, 0] *= 15.0
    x[:, 17] *= 12.0
    x[:, 63] *= 9.0

    y, angles = TRQ2BitQuantizer._fit_and_apply_givens_tree(x)
    assert angles.shape == (7, 64)
    assert int(angles.min()) >= 0 and int(angles.max()) <= 3

    # Energy preservation: ||y||_2 == ||x||_2 per vector
    np.testing.assert_allclose(
        np.sum(y * y, axis=-1),
        np.sum(x * x, axis=-1),
        rtol=1e-4,
        atol=1e-4,
    )

    # Exact inverse
    x_rec = TRQ2BitQuantizer._apply_givens_tree_inverse(y, angles)
    np.testing.assert_allclose(x_rec, x, rtol=1e-4, atol=1e-4)

    # Forward helper matches fit-and-apply
    y2 = TRQ2BitQuantizer._apply_givens_tree_forward(x, angles)
    np.testing.assert_allclose(y2, y, rtol=1e-5, atol=1e-5)


def test_trq2bit_beats_naive_2bit_on_outlier_kv() -> None:
    """TRQ-2Bit (mean-centered + Givens tree) must substantially beat naive 2-bit on outlier KV."""
    rng = np.random.default_rng(2026)
    n_tok, dim = 512, 128
    # Synthetic transformer K-like tensor: per-channel DC bias + heavy channel outliers
    x = rng.standard_normal((n_tok, dim)).astype(np.float32)
    dc_bias = rng.standard_normal((1, dim)).astype(np.float32) * 2.5
    x = x + dc_bias
    outlier_ch = [0, 1, 7, 15, 32, 64, 95, 127]
    for ch in outlier_ch:
        x[:, ch] *= 8.0

    naive_q = TRQ2BitQuantizer(group_size=128, quant_mode="lloyd_max", center_mean=False, use_trq=False)
    trq_q = TRQ2BitQuantizer(group_size=128, quant_mode="lloyd_max", center_mean=True, use_trq=True)

    p_naive = naive_q.quantize(x)
    p_trq = trq_q.quantize(x)

    x_naive = naive_q.dequantize(p_naive)
    x_trq = trq_q.dequantize(p_trq)

    m_naive = quantization_metrics(x, x_naive)
    m_trq = quantization_metrics(x, x_trq)

    # TRQ-2Bit should deliver a massive SNR (> +4 dB) and cosine gain over naive 2-bit
    assert m_trq["snr_db"] > m_naive["snr_db"] + 4.0, f"TRQ={m_trq} vs naive={m_naive}"
    assert m_trq["mean_cosine"] > m_naive["mean_cosine"] + 0.03, f"TRQ={m_trq} vs naive={m_naive}"
    assert p_trq.payload_bytes_per_vector() == 34.0  # 32B packed 2-bit + 2B FP16 scale


def test_trq2bit_asymmetric_mode() -> None:
    """Asymmetric 2-bit mode round-trips cleanly with exact 36 B/vec accounting (D=128)."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((128, 128)).astype(np.float32) + 1.5
    q = TRQ2BitQuantizer(group_size=128, quant_mode="asymmetric", center_mean=True, use_trq=True)
    payload = q.quantize(x)
    assert payload.zeros_f16 is not None
    assert payload.payload_bytes_per_vector() == 36.0  # 32B codes + 2B scale + 2B zero
    x_hat = q.dequantize(payload)
    m = quantization_metrics(x, x_hat)
    assert m["mean_cosine"] > 0.90


@pytest.mark.parametrize("layout", ["half", "interleaved"])
def test_gaugerope_commutativity_and_invariance(layout: str) -> None:
    """GaugeRoPE SO(2) rotation must commute with RoPE and preserve dot products exactly."""
    rng = np.random.default_rng(99)
    n_tok, dim = 256, 128
    q = rng.standard_normal((n_tok, dim)).astype(np.float32)
    k = rng.standard_normal((n_tok, dim)).astype(np.float32)
    # Create anisotropic frequency-pair energy (simulating low-frequency RoPE clustering)
    if layout == "half":
        k[:, :16] *= 6.0
    else:
        k[:, 0:32:2] *= 6.0

    proj = GaugeRoPEProjector(rope_layout=layout)  # type: ignore[arg-type]
    phi = proj.fit_gauge_angles(k)
    assert phi.shape == (dim // 2,)

    k_g = proj.apply_gauge(k, phi, inverse=False)
    q_g = proj.apply_gauge(q, phi, inverse=False)

    # Exact inverse round-trip
    k_back = proj.apply_gauge(k_g, phi, inverse=True)
    np.testing.assert_allclose(k_back, k, rtol=1e-5, atol=1e-5)

    # Attention dot-product invariance: <R(-phi) q, R(-phi) k> == <q, k>
    dot_orig = np.sum(q * k, axis=-1)
    dot_gauge = np.sum(q_g * k_g, axis=-1)
    np.testing.assert_allclose(dot_gauge, dot_orig, rtol=1e-4, atol=1e-4)

    # Commutativity with arbitrary RoPE angle theta_i
    theta = rng.uniform(-math.pi, math.pi, size=(dim // 2,)).astype(np.float32)
    lhs = proj.apply_gauge(proj.apply_gauge(k, theta, inverse=False), phi, inverse=False)
    rhs = proj.apply_gauge(proj.apply_gauge(k, phi, inverse=False), theta, inverse=False)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-5, atol=1e-5)

    # Pair variance equalization: after gauge rotation to pi/4, Var(a) == Var(b) per pair
    a_g, b_g = proj._split_pairs(k_g)
    var_a = np.mean(a_g * a_g, axis=0)
    var_b = np.mean(b_g * b_g, axis=0)
    np.testing.assert_allclose(var_a, var_b, rtol=1e-3, atol=1e-3)


def test_kronecker_k_pe_compression_and_mla_budget() -> None:
    """Kronecker k_pe recovers rank-1 outer products accurately and cuts MLA wire bytes > 2x."""
    rng = np.random.default_rng(314)
    # Exact rank-1 Kronecker k_pe: (64 tokens, 64 dims = 8 x 8)
    u = rng.standard_normal((64, 8)).astype(np.float32)
    v = rng.standard_normal((64, 8)).astype(np.float32)
    k_pe = (u[:, :, None] * v[:, None, :]).reshape(64, 64)

    proj = GaugeRoPEProjector(rope_layout="interleaved")
    p_fp16 = proj.compress_k_pe_kronecker(k_pe, p=8, q=8, rank=1, factor_bits=16)
    rec_fp16 = proj.decompress_k_pe_kronecker(p_fp16)
    m_fp16 = quantization_metrics(k_pe, rec_fp16)
    assert m_fp16["mean_cosine"] > 0.9999
    assert p_fp16.bytes_per_token() == 34  # vs 128 B FP16 k_pe

    p_int8 = proj.compress_k_pe_kronecker(k_pe, p=8, q=8, rank=1, factor_bits=8)
    rec_int8 = proj.decompress_k_pe_kronecker(p_int8)
    m_int8 = quantization_metrics(k_pe, rec_int8)
    assert m_int8["mean_cosine"] > 0.998
    assert p_int8.bytes_per_token() == 22  # vs 128 B FP16 k_pe

    # Exact MLA budget estimator vs 324 B/L/tok baseline
    est_trq = GaugeRoPEProjector.estimate_mla_compression(
        kv_lora_rank=512, qk_rope_head_dim=64, k_pe_mode="trq2bit", group_size=128
    )
    assert est_trq.baseline_bytes_per_layer_tok == MLA_3B_FP16KPE_BASELINE_BYTES_PER_LAYER
    assert est_trq.baseline_k_pe_bytes == 128
    assert est_trq.trq2_k_pe_bytes == 18
    assert est_trq.trq2_aligned_bytes_per_layer_tok == 156  # 136 B c_KV (128+8) + 18 B k_pe = 154 -> 156 aligned
    assert est_trq.reduction_vs_3bit_mla > 2.0
    assert est_trq.k_pe_tax_reduction > 7.0

    est_kron = GaugeRoPEProjector.estimate_mla_compression(
        kv_lora_rank=512, qk_rope_head_dim=64, k_pe_mode="kronecker_r1_int8", group_size=128
    )
    assert est_kron.trq2_k_pe_bytes == 22
    assert est_kron.trq2_aligned_bytes_per_layer_tok == 160
    assert est_kron.reduction_vs_3bit_mla > 2.0
