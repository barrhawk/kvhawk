"""CPU unit tests for KVHawk v1.2.0:
  - `kvhawk.vfold_wush_offline` (STRICT ZERO_TORCH_OK)
  - `kvhawk.triton_nope_3bit_flashdecode` (ZERO_TORCH_OK on import + bit-exact 3-bit pack/unpack)
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest


def test_strict_zero_torch_ok_imports():
    """Both modules MUST import cleanly with ZERO torch/triton/transformers loaded."""
    import kvhawk.triton_nope_3bit_flashdecode as nope_mod
    import kvhawk.vfold_wush_offline as vw_mod

    assert "torch" not in sys.modules, "ZERO_TORCH_OK violated: torch was imported!"
    assert "triton" not in sys.modules, "ZERO_TORCH_OK violated: triton was imported!"
    assert nope_mod.NOPE_3BIT_SCHEMA.startswith("kvhawk.")
    assert vw_mod.VFOLD_WUSH_SCHEMA.startswith("kvhawk.")


def test_pack_unpack_3bit_bitplanes_bit_exact():
    """3-bit bit-plane pack/unpack must be 100% bit-exact across D in {64, 128, 256, 512}."""
    from kvhawk.triton_nope_3bit_flashdecode import (
        kv_bytes_per_token,
        pack_3bit_bitplanes_np,
        unpack_3bit_bitplanes_np,
    )

    rng = np.random.default_rng(42)
    for d in (64, 128, 256, 512):
        codes = rng.integers(0, 8, size=(2, 4, 37, d), dtype=np.uint8)
        planes = pack_3bit_bitplanes_np(codes)
        assert planes.dtype == np.int32
        assert planes.shape == (2, 4, 3, d // 32, 37)
        recovered = unpack_3bit_bitplanes_np(planes)
        assert recovered.dtype == np.uint8
        assert recovered.shape == codes.shape
        np.testing.assert_array_equal(recovered, codes)

        b3 = kv_bytes_per_token(d, num_kv_heads=8, bits=3)
        b16 = kv_bytes_per_token(d, num_kv_heads=8, bits=16)
        assert b16 / b3 > 4.9, f"Expected >4.9x compression for D={d}, got {b16 / b3:.2f}x"


def test_cubic_lloyd_max_matches_exact_snr():
    """Register odd-cubic Lloyd-Max polynomial must stay within 0.05 dB of exact 8-point Lloyd-Max."""
    from kvhawk.triton_nope_3bit_flashdecode import (
        LLOYD_MAX_3BIT_CENTROIDS,
        dequantize_3bit_cubic_np,
        quantize_3bit_cubic_np,
    )
    from kvhawk.vfold_wush_offline import cosine_and_snr_db

    rng = np.random.default_rng(123)
    x = rng.standard_normal((1, 4, 256, 128)).astype(np.float32)

    planes, scales = quantize_3bit_cubic_np(x)
    x_cubic = dequantize_3bit_cubic_np(planes, scales)
    cos_cubic, snr_cubic = cosine_and_snr_db(x, x_cubic)

    # Exact 8-point Lloyd-Max reference
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-12)
    thresh_exact = 0.5 * (LLOYD_MAX_3BIT_CENTROIDS[:-1] + LLOYD_MAX_3BIT_CENTROIDS[1:])
    idx_exact = np.digitize(x / rms, thresh_exact)
    x_exact = LLOYD_MAX_3BIT_CENTROIDS[idx_exact] * rms
    cos_exact, snr_exact = cosine_and_snr_db(x, x_exact)

    assert cos_cubic > 0.982
    assert abs(snr_exact - snr_cubic) < 0.05, f"Cubic SNR {snr_cubic:.3f} dB diverged from exact {snr_exact:.3f} dB"


def _apply_rope_np(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Standard half-split RoPE on `[S, H, D]`."""
    s, _, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) * 2.0 / d))
    angles = positions[:, None].astype(np.float64) * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


@pytest.mark.parametrize("rope_mode", ["nope", "rope"])
@pytest.mark.parametrize("layout", ["out_in", "in_out"])
def test_wush_kv_offline_folding_exact_mathematical_equivalence(rope_mode: str, layout: str):
    """WUSH-KV offline folding into (W_Q, W_K, W_V, W_O) must preserve QK^T and (A@V)@W_O exactly."""
    from kvhawk.vfold_wush_offline import WUSHKVConditioner

    rng = np.random.default_rng(7)
    d_model = 128
    h_q = 8
    h_kv = 2
    d = 32
    n_rep = h_q // h_kv
    seq = 48

    x = rng.standard_normal((seq, d_model)).astype(np.float32)

    # Create weights with deliberate heavy outlier channels in K and V
    if layout == "out_in":
        w_q = rng.standard_normal((h_q * d, d_model)).astype(np.float32) * 0.1
        w_k = rng.standard_normal((h_kv * d, d_model)).astype(np.float32) * 0.1
        w_v = rng.standard_normal((h_kv * d, d_model)).astype(np.float32) * 0.1
        w_o = rng.standard_normal((d_model, h_q * d)).astype(np.float32) * 0.1
        # Inject 25x outlier channels into K and V
        w_k[0, :] *= 25.0
        w_k[d + 5, :] *= 20.0
        w_v[3, :] *= 22.0
    else:
        w_q = rng.standard_normal((d_model, h_q * d)).astype(np.float32) * 0.1
        w_k = rng.standard_normal((d_model, h_kv * d)).astype(np.float32) * 0.1
        w_v = rng.standard_normal((d_model, h_kv * d)).astype(np.float32) * 0.1
        w_o = rng.standard_normal((h_q * d, d_model)).astype(np.float32) * 0.1
        w_k[:, 0] *= 25.0
        w_k[:, d + 5] *= 20.0
        w_v[:, 3] *= 22.0

    b_q = rng.standard_normal((h_q * d,)).astype(np.float32) * 0.05
    b_k = rng.standard_normal((h_kv * d,)).astype(np.float32) * 0.05
    b_v = rng.standard_normal((h_kv * d,)).astype(np.float32) * 0.05

    def _proj(inp, w, b):
        return (inp @ w.T + b) if layout == "out_in" else (inp @ w + b)

    q_raw = _proj(x, w_q, b_q).reshape(seq, h_q, d)
    k_raw = _proj(x, w_k, b_k).reshape(seq, h_kv, d)
    v_raw = _proj(x, w_v, b_v).reshape(seq, h_kv, d)

    cond = WUSHKVConditioner(alpha=0.5, use_hadamard=True)
    fit = cond.fit_layer(q_raw, k_raw, v_raw, rope_mode=rope_mode)
    assert fit.runtime_alu_ops == 0
    assert fit.k_outlier_ratio_after < fit.k_outlier_ratio_before
    assert fit.v_outlier_ratio_after < fit.v_outlier_ratio_before

    folded = cond.fold_weights(w_q, w_k, w_v, w_o, fit, b_q=b_q, b_k=b_k, b_v=b_v, layout=layout)

    q_fld = _proj(x, folded["w_q"], folded["b_q"]).reshape(seq, h_q, d)
    k_fld = _proj(x, folded["w_k"], folded["b_k"]).reshape(seq, h_kv, d)
    v_fld = _proj(x, folded["w_v"], folded["b_v"]).reshape(seq, h_kv, d)

    if rope_mode == "rope":
        pos = np.arange(seq)
        q_raw_eff = _apply_rope_np(q_raw, pos)
        k_raw_eff = _apply_rope_np(k_raw, pos)
        q_fld_eff = _apply_rope_np(q_fld, pos)
        k_fld_eff = _apply_rope_np(k_fld, pos)
    else:
        q_raw_eff, k_raw_eff = q_raw, k_raw
        q_fld_eff, k_fld_eff = q_fld, k_fld

    # Verify exact Q K^T equivalence for every GQA head
    for qh in range(h_q):
        kh = qh // n_rep
        logits_raw = q_raw_eff[:, qh, :] @ k_raw_eff[:, kh, :].T
        logits_fld = q_fld_eff[:, qh, :] @ k_fld_eff[:, kh, :].T
        np.testing.assert_allclose(logits_fld, logits_raw, rtol=1e-4, atol=1e-4)

    # Verify exact (A @ V) @ W_O equivalence
    attn_w = rng.uniform(0.0, 1.0, size=(h_q, seq, seq)).astype(np.float32)
    attn_w /= attn_w.sum(axis=-1, keepdims=True)

    ctx_raw = np.zeros((seq, h_q, d), dtype=np.float32)
    ctx_fld = np.zeros((seq, h_q, d), dtype=np.float32)
    for qh in range(h_q):
        kh = qh // n_rep
        ctx_raw[:, qh, :] = attn_w[qh] @ v_raw[:, kh, :]
        ctx_fld[:, qh, :] = attn_w[qh] @ v_fld[:, kh, :]

    out_raw = (ctx_raw.reshape(seq, -1) @ w_o.T) if layout == "out_in" else (ctx_raw.reshape(seq, -1) @ w_o)
    out_fld = (ctx_fld.reshape(seq, -1) @ folded["w_o"].T) if layout == "out_in" else (ctx_fld.reshape(seq, -1) @ folded["w_o"])
    np.testing.assert_allclose(out_fld, out_raw, rtol=1e-4, atol=1e-4)


def test_wush_kv_improves_3bit_quantization_snr_on_outliers():
    """WUSH-KV offline conditioning must significantly improve 3-bit SNR when outlier channels exist."""
    from kvhawk.triton_nope_3bit_flashdecode import dequantize_3bit_cubic_np, quantize_3bit_cubic_np
    from kvhawk.vfold_wush_offline import WUSHKVConditioner, cosine_and_snr_db

    rng = np.random.default_rng(99)
    seq, h_q, h_kv, d = 128, 8, 2, 64
    q = rng.standard_normal((seq, h_q, d)).astype(np.float32)
    k = rng.standard_normal((seq, h_kv, d)).astype(np.float32)
    v = rng.standard_normal((seq, h_kv, d)).astype(np.float32)
    # Inject realistic 15x transformer outlier channels
    k[:, :, 0] *= 15.0
    k[:, :, 17] *= 12.0
    v[:, :, 3] *= 14.0

    # Baseline 3-bit without WUSH
    kp0, ks0 = quantize_3bit_cubic_np(k.transpose(1, 0, 2)[None])
    k_dq0 = dequantize_3bit_cubic_np(kp0, ks0)[0].transpose(1, 0, 2)
    _, snr_k_before = cosine_and_snr_db(k, k_dq0)

    # With WUSH-KV offline NoPE conditioning
    cond = WUSHKVConditioner(alpha=0.5, use_hadamard=True)
    fit = cond.fit_layer(q, k, v, rope_mode="nope")
    k_tilde = np.einsum("nhd,hde->nhe", k, fit.k_transform)
    kp1, ks1 = quantize_3bit_cubic_np(k_tilde.transpose(1, 0, 2)[None])
    k_tilde_dq = dequantize_3bit_cubic_np(kp1, ks1)[0].transpose(1, 0, 2)
    # Invert T_K to compare in original space (or compare QK^T logits directly)
    k_dq1 = np.einsum("nhd,hde->nhe", k_tilde_dq, fit.q_transform.transpose(0, 2, 1))
    _, snr_k_after = cosine_and_snr_db(k, k_dq1)

    assert snr_k_after > snr_k_before + 3.0, f"Expected >+3 dB K-SNR gain, got {snr_k_before:.2f} -> {snr_k_after:.2f} dB"


@pytest.mark.parametrize("w_o_layout", ["out_in", "in_out"])
def test_vfold_cca_offline_wo_folding_exact_equivalence(w_o_layout: str):
    """VFold CCA transport folded into W_O must exactly match `(A @ (V_a @ M)) @ W_O`."""
    from kvhawk.vfold_wush_offline import (
        VFoldCompressor,
        WUSHKVConditioner,
        compose_vfold_and_wush_wo,
    )

    rng = np.random.default_rng(2026)
    seq, h_q, h_kv, d, d_model = 128, 8, 2, 32, 96
    n_rep = h_q // h_kv

    v_anchor = rng.standard_normal((seq, h_kv, d)).astype(np.float32)
    # Construct correlated target-layer values V_t = V_a @ R_true + small noise
    true_m = rng.standard_normal((h_kv, d, d)).astype(np.float32) / math.sqrt(d)
    v_target = np.einsum("nhd,hde->nhe", v_anchor, true_m) + 0.05 * rng.standard_normal((seq, h_kv, d)).astype(np.float32)

    vf = VFoldCompressor(ridge=1e-4)
    fit = vf.fit_pair(v_anchor, v_target, anchor_layer=4, target_layer=5)
    assert fit.runtime_alu_ops == 0
    assert fit.recon_cosine > 0.99
    assert fit.v_cache_reduction_ratio == 0.5

    w_o = (
        rng.standard_normal((d_model, h_q * d)).astype(np.float32) * 0.1
        if w_o_layout == "out_in"
        else rng.standard_normal((h_q * d, d_model)).astype(np.float32) * 0.1
    )
    w_o_folded = vf.fold_into_wo(w_o, fit.maps, num_q_heads=h_q, w_o_layout=w_o_layout)

    # Check exact equivalence: (A @ (V_a @ M)) @ W_O == (A @ V_a) @ W_O_folded
    attn = rng.uniform(0.0, 1.0, size=(h_q, seq, seq)).astype(np.float32)
    attn /= attn.sum(axis=-1, keepdims=True)
    v_recon = np.einsum("nhd,hde->nhe", v_anchor, fit.maps)

    ctx_explicit = np.zeros((seq, h_q, d), dtype=np.float32)
    ctx_shared = np.zeros((seq, h_q, d), dtype=np.float32)
    for qh in range(h_q):
        kh = qh // n_rep
        ctx_explicit[:, qh, :] = attn[qh] @ v_recon[:, kh, :]
        ctx_shared[:, qh, :] = attn[qh] @ v_anchor[:, kh, :]

    if w_o_layout == "out_in":
        out_explicit = ctx_explicit.reshape(seq, -1) @ w_o.T
        out_folded = ctx_shared.reshape(seq, -1) @ w_o_folded.T
    else:
        out_explicit = ctx_explicit.reshape(seq, -1) @ w_o
        out_folded = ctx_shared.reshape(seq, -1) @ w_o_folded

    np.testing.assert_allclose(out_folded, out_explicit, rtol=1e-4, atol=1e-4)

    # Also verify composed VFold + WUSH-KV offline folding into W_O
    q_dummy = rng.standard_normal((seq, h_q, d)).astype(np.float32)
    k_dummy = rng.standard_normal((seq, h_kv, d)).astype(np.float32)
    wush_fit = WUSHKVConditioner(alpha=0.5, use_hadamard=True).fit_layer(q_dummy, k_dummy, v_anchor, rope_mode="nope")
    v_anchor_wush = np.einsum("nhd,hde->nhe", v_anchor, wush_fit.v_transform)
    w_o_composed = compose_vfold_and_wush_wo(w_o, fit.maps, wush_fit, w_o_layout=w_o_layout)

    ctx_wush = np.zeros((seq, h_q, d), dtype=np.float32)
    for qh in range(h_q):
        kh = qh // n_rep
        ctx_wush[:, qh, :] = attn[qh] @ v_anchor_wush[:, kh, :]
    out_composed = (
        ctx_wush.reshape(seq, -1) @ w_o_composed.T
        if w_o_layout == "out_in"
        else ctx_wush.reshape(seq, -1) @ w_o_composed
    )
    np.testing.assert_allclose(out_composed, out_explicit, rtol=1e-4, atol=1e-4)
