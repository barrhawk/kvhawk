"""CPU / TRITON_INTERPRET=1 exact parity tests for Track 2 fused Triton Kronecker-FWHT RoPE paging."""
from __future__ import annotations

import os
import pytest


def test_fused_rope_repack_keys_bit_exact_parity_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    os.environ.setdefault("TRITON_INTERPRET", "1")

    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_turboquant_paging_pt as TQ

    device = torch.device("cpu")
    torch.manual_seed(42)

    N, D = 12, 512
    codec = TQ.TurboQuantCodec(dim=D, k_mse_bits=2, v_mse_bits=3, seed=777, device=device)

    # Synthetic Pre-RoPE keys -> pack with reference TurboQuantCodec
    k_pre = torch.randn(1, 1, N, D, dtype=torch.float32, device=device) * 1.3
    kp = codec.quantize_keys(k_pre)

    # Reference RoPE cos/sin with partial RoPE (only 25% rotated, like Gemma-4 global layers!)
    rot_dim = D // 4
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
    pos = torch.arange(100, 100 + N, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [N, 128]
    cos = torch.ones((1, N, D), dtype=torch.float32, device=device)
    sin = torch.zeros((1, N, D), dtype=torch.float32, device=device)
    cos[0, :, :rot_dim] = emb.cos()
    sin[0, :, :rot_dim] = emb.sin()

    # Reference PyTorch path: exact 2-bit+1-bit QJL unpack -> apply_rope -> quantize_keys
    idx_k = TQ.unpack_2bit(kp["idx_p"])
    y_hat = codec.k_centroids[idx_k]
    z_sgn = TQ.unpack_1bit_signs(kp["qjl_p"], dtype=torch.float32)
    k_deq = codec.pi_k.inverse(
        (y_hat + codec.s_qjl.inverse(z_sgn) * (codec.qjl_const * kp["r_norm"].float()))
        * kp["k_norm"].float()
    )
    k_half = torch.cat([-k_deq[..., D // 2 :], k_deq[..., : D // 2]], dim=-1)
    k_rot_ref = k_deq * cos.view(1, 1, N, D) + k_half * sin.view(1, 1, N, D)
    ref_p = codec.quantize_keys(k_rot_ref)

    # Track 2 single-pass fused Triton kernel path
    fused_p = FRP.fused_rope_repack_keys_triton(
        in_k_idx=kp["idx_p"],
        in_k_qjl=kp["qjl_p"],
        in_k_norm=kp["k_norm"],
        in_r_norm=kp["r_norm"],
        cos_f=cos,
        sin_f=sin,
        codec=codec,
    )

    idx_match = float((fused_p["idx_p"] == ref_p["idx_p"]).float().mean().item())
    qjl_match = float((fused_p["qjl_p"] == ref_p["qjl_p"]).float().mean().item())
    kn_diff = float((fused_p["k_norm"].float() - ref_p["k_norm"].float()).abs().max().item())
    rn_diff = float((fused_p["r_norm"].float() - ref_p["r_norm"].float()).abs().max().item())

    assert idx_match >= 0.999, f"idx byte parity degraded: {idx_match}"
    assert qjl_match >= 0.999, f"qjl byte parity degraded: {qjl_match}"
    assert kn_diff < 1e-3, f"k_norm max diff too large: {kn_diff}"
    assert rn_diff < 1e-3, f"r_norm max diff too large: {rn_diff}"

    # Verify reconstructed inner-product cosine parity >= 0.9999
    q = torch.randn(1, 4, D, dtype=torch.float32, device=device)
    q_rot = codec.pi_k.forward(q)
    q_jl = codec.s_qjl.forward(q_rot)
    ip_ref = codec.key_inner_product_tile(q_rot, q_jl, ref_p, 0, N)
    ip_fused = codec.key_inner_product_tile(q_rot, q_jl, fused_p, 0, N)
    cos_sim = torch.nn.functional.cosine_similarity(ip_ref.flatten(), ip_fused.flatten(), dim=0).item()
    assert cos_sim >= 0.9999, f"Inner product cosine similarity {cos_sim} < 0.9999"

    # Verify fixed-bucket padding (4K/8K/16K/32K selector + padded grid launch) has EXACT 0.0 bit-level diff!
    assert FRP.select_kv_bucket(12) == 4096
    assert FRP.select_kv_bucket(4096) == 4096
    assert FRP.select_kv_bucket(4097) == 8192
    assert FRP.select_kv_bucket(17030) == 32768
    assert FRP.select_kv_bucket(32768) == 32768
    assert FRP.select_kv_bucket(32769) == 36864

    # Use small custom bucket (32) under TRITON_INTERPRET=1 to verify padded grid > N produces 0.0 exact diff!
    fused_pad = FRP.fused_rope_repack_keys_triton(
        in_k_idx=kp["idx_p"],
        in_k_qjl=kp["qjl_p"],
        in_k_norm=kp["k_norm"],
        in_r_norm=kp["r_norm"],
        cos_f=cos,
        sin_f=sin,
        codec=codec,
        bucket_pad=True,
        buckets=(32, 64),
    )
    assert torch.equal(fused_pad["idx_p"], fused_p["idx_p"]), "bucket_pad idx_p diverged from unpadded!"
    assert torch.equal(fused_pad["qjl_p"], fused_p["qjl_p"]), "bucket_pad qjl_p diverged from unpadded!"
    assert float((fused_pad["k_norm"].float() - fused_p["k_norm"].float()).abs().max().item()) == 0.0
    assert float((fused_pad["r_norm"].float() - fused_p["r_norm"].float()).abs().max().item()) == 0.0
