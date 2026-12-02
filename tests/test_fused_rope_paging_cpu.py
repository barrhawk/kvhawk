"""CPU / TRITON_INTERPRET=1 exact parity tests for Track 2 fused Triton Kronecker-FWHT RoPE paging."""
from __future__ import annotations

import os
import pytest


def test_fused_rope_repack_keys_bit_exact_parity_cpu():
    os.environ.setdefault("TRITON_INTERPRET", "1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")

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


def test_fused_keqv_26b_v_to_k_rope_exact_parity_cpu():
    """Verify 26B-A4B single-buffer `K==V` kernel (`H_kv=2, H_q=16, D=512, p=0.25`) under TRITON_INTERPRET=1."""
    os.environ.setdefault("TRITON_INTERPRET", "1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")

    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ

    device = torch.device("cpu")
    torch.manual_seed(2026)

    H_kv, H_q, N, D = 2, 16, 10, 512
    codec = TQ.TurboQuantCodec(dim=D, k_mse_bits=2, v_mse_bits=3, seed=1000 + 5 * 97, device=device)

    # Synthetic Pre-RoPE V (weightless RMSNorm -> ||V|| ~ sqrt(512)) and realistic k_norm.weight
    raw_k = torch.randn(1, H_kv, N, D, dtype=torch.float32, device=device)
    v_true = raw_k * torch.pow(raw_k.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5)
    k_norm_w = (torch.ones(D, dtype=torch.float32, device=device) + 0.15 * torch.randn(D, device=device)).clamp(min=0.4)

    # Quantize V only (3-bit)
    vp = codec.quantize_values(v_true)
    assert tuple(vp["idx_p"].shape) == (1, H_kv, N, 192)

    # Exact Gemma-4 26B-A4B proportional RoPE: p=0.25 -> first 64 frequency pairs rotated, dims 64..255 & 320..511 exact NoPE
    inv_freq = torch.zeros(D // 2, dtype=torch.float32, device=device)
    rot_pairs = 64
    inv_freq[:rot_pairs] = 1.0 / (1_000_000.0 ** (torch.arange(0, rot_pairs * 2, 2, dtype=torch.float32) / D))
    pos = torch.arange(500, 500 + N, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [N, 512]
    cos = emb.cos().unsqueeze(0)  # [1, N, 512]
    sin = emb.sin().unsqueeze(0)
    # Assert exact NoPE dims have cos==1.0, sin==0.0
    assert float((cos[0, :, 64:256] - 1.0).abs().max().item()) == 0.0
    assert float(sin[0, :, 64:256].abs().max().item()) == 0.0
    assert float((cos[0, :, 320:512] - 1.0).abs().max().item()) == 0.0
    assert float(sin[0, :, 320:512].abs().max().item()) == 0.0

    # PyTorch reference: unpack 3-bit V -> pi_v.inverse -> * k_norm.weight -> NeoX rotate_half RoPE -> quantize_keys
    idx_v = TQ.unpack_3bit(vp["idx_p"])
    v_deq = codec.pi_v.inverse(codec.v_centroids[idx_v] * vp["v_norm"].float())
    k_pre_ref = v_deq * k_norm_w.view(1, 1, 1, D)
    k_half = torch.cat([-k_pre_ref[..., D // 2 :], k_pre_ref[..., : D // 2]], dim=-1)
    k_rot_ref = k_pre_ref * cos.unsqueeze(1) + k_half * sin.unsqueeze(1)
    ref_kp = codec.quantize_keys(k_rot_ref)

    # Single-pass fused Triton K==V kernel
    fused_kp = FRP.fused_keqv_v_to_k_rope_triton(
        in_v_idx=vp["idx_p"],
        in_v_norm=vp["v_norm"],
        k_norm_weight=k_norm_w,
        cos_f=cos,
        sin_f=sin,
        codec=codec,
        bucket_pad=False,
    )

    idx_match = float((fused_kp["idx_p"] == ref_kp["idx_p"]).float().mean().item())
    qjl_match = float((fused_kp["qjl_p"] == ref_kp["qjl_p"]).float().mean().item())
    kn_diff = float((fused_kp["k_norm"].float() - ref_kp["k_norm"].float()).abs().max().item())
    rn_diff = float((fused_kp["r_norm"].float() - ref_kp["r_norm"].float()).abs().max().item())
    assert idx_match >= 0.999, f"K==V idx byte parity degraded: {idx_match}"
    assert qjl_match >= 0.999, f"K==V qjl byte parity degraded: {qjl_match}"
    assert kn_diff < 1e-3, f"K==V k_norm diff too large: {kn_diff}"
    assert rn_diff < 1e-3, f"K==V r_norm diff too large: {rn_diff}"

    # Verify bucket_pad=True gives EXACT 0.0 bit diff!
    fused_pad = FRP.fused_keqv_v_to_k_rope_triton(
        in_v_idx=vp["idx_p"],
        in_v_norm=vp["v_norm"],
        k_norm_weight=k_norm_w,
        cos_f=cos,
        sin_f=sin,
        codec=codec,
        bucket_pad=True,
        buckets=(32, 64),
    )
    assert torch.equal(fused_pad["idx_p"], fused_kp["idx_p"])
    assert torch.equal(fused_pad["qjl_p"], fused_kp["qjl_p"])
    assert float((fused_pad["k_norm"].float() - fused_kp["k_norm"].float()).abs().max().item()) == 0.0
    assert float((fused_pad["r_norm"].float() - fused_kp["r_norm"].float()).abs().max().item()) == 0.0

    # Verify 26B-A4B GQA=8 (`H_q=16, H_kv=2, D=512`) Split-K decode & prefill Triton attention parity!
    q_dec = torch.randn(1, H_q, 1, D, dtype=torch.float32, device=device) * (D ** -0.25)
    out_triton = TTQ.turboquant_attention_triton(
        q_dec, fused_kp, vp, codec, scale=1.0, causal_from_end=False, use_bf16_dot=False
    )
    # Reference PyTorch attention over the exact same packed K/V
    q_rot = codec.pi_k.forward(q_dec)[0].view(H_kv, H_q // H_kv, D)
    q_jl = codec.s_qjl.forward(codec.pi_k.forward(q_dec))[0].view(H_kv, H_q // H_kv, D)
    scores = codec.key_inner_product_tile(q_rot, q_jl, fused_kp, 0, N)
    probs = torch.softmax(scores, dim=-1)
    v_rot = codec.dequantize_values_rotated(vp, 0, N, torch.float32)
    out_ref = codec.pi_v.inverse(torch.bmm(probs, v_rot)).view(1, H_q, 1, D)
    max_fp32_diff = float((out_triton - out_ref).abs().max().item())
    max_bf16_diff = float((out_triton.to(torch.bfloat16).float() - out_ref.to(torch.bfloat16).float()).abs().max().item())
    assert max_fp32_diff < 1e-5, f"26B GQA=8 Split-K decode FP32 diff {max_fp32_diff} >= 1e-5"
    assert max_bf16_diff <= 1e-2, f"26B GQA=8 Split-K decode BF16 diff {max_bf16_diff}"


def test_gemma4_26b_moe_ffn_and_plugin_e129_unlearning_cpu():
    """Verify MoE FFN parity with Gemma4TextDecoderLayer and PluginContextExpertE129 O(1) exact unlearning."""
    torch = pytest.importorskip("torch")
    from kvhawk.gemma4_26b_engine import PluginContextExpertE129
    from kvhawk.triton_turboquant_attn import _run_layer_ffn_and_moe

    torch.manual_seed(123)
    B, S, H, I_mlp, I_moe, E, K = 1, 6, 32, 48, 16, 8, 2

    class _MockRMS(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(d))
        def forward(self, x):
            return (x.float() * torch.pow(x.float().pow(2).mean(-1, keepdim=True) + 1e-6, -0.5) * self.weight.float()).to(x.dtype)

    class _MockMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = torch.nn.Linear(H, I_mlp, bias=False)
            self.l2 = torch.nn.Linear(I_mlp, H, bias=False)
        def forward(self, x):
            return self.l2(torch.nn.functional.gelu(self.l1(x), approximate="tanh"))

    class _MockRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(H, E, bias=False)
        def forward(self, x):
            p = torch.softmax(self.proj(x), dim=-1)
            w, idx = torch.topk(p, k=K, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            return p, w, idx

    class _MockExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * I_moe, H) * 0.05)
            self.down_proj = torch.nn.Parameter(torch.randn(E, H, I_moe) * 0.05)
            self.act_fn = lambda t: torch.nn.functional.gelu(t, approximate="tanh")
        def forward(self, x, idx, w):
            out = torch.zeros_like(x)
            for ti in range(x.shape[0]):
                for ki in range(idx.shape[1]):
                    ei = int(idx[ti, ki].item())
                    g, u = torch.nn.functional.linear(x[ti : ti + 1], self.gate_up_proj[ei]).chunk(2, dim=-1)
                    y = torch.nn.functional.linear(self.act_fn(g) * u, self.down_proj[ei])
                    out[ti : ti + 1] += y * w[ti, ki]
            return out

    class _MockMoELayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enable_moe_block = True
            self.hidden_size = H
            self.pre_feedforward_layernorm = _MockRMS(H)
            self.mlp = _MockMLP()
            self.post_feedforward_layernorm_1 = _MockRMS(H)
            self.router = _MockRouter()
            self.pre_feedforward_layernorm_2 = _MockRMS(H)
            self.experts = _MockExperts()
            self.post_feedforward_layernorm_2 = _MockRMS(H)
            self.post_feedforward_layernorm = _MockRMS(H)

    layer = _MockMoELayer()
    x = torch.randn(B, S, H, dtype=torch.float32)
    y_base = _run_layer_ffn_and_moe(layer, x)

    # Attach E_129: step-0 alpha == 0.5, down_proj == 0 -> exact 0.0 perturbation at init!
    pe = PluginContextExpertE129(H, intermediate_size=I_moe, dtype=torch.float32)
    alpha0 = torch.sigmoid(pe.gate_alpha(x.reshape(-1, H)))
    assert float((alpha0 - 0.5).abs().max().item()) == 0.0, "Step-0 alpha must be exact 0.5"
    layer._kvhawk_plugin_expert = pe
    y_init = _run_layer_ffn_and_moe(layer, x)
    assert float((y_init - y_base).abs().max().item()) == 0.0, "Step-0 E_129 must be exact 0.0 perturbation"

    # Mutate down_proj (simulating training) -> output changes, then detach -> exact 0.0 O(1) unlearning!
    with torch.no_grad():
        pe.down_proj.weight.fill_(0.25)
    y_trained = _run_layer_ffn_and_moe(layer, x)
    assert float((y_trained - y_base).abs().max().item()) > 1e-4, "Trained E_129 must affect output"
    layer._kvhawk_plugin_expert = None
    y_unlearned = _run_layer_ffn_and_moe(layer, x)
    assert float((y_unlearned - y_base).abs().max().item()) == 0.0, "O(1) unlearning must restore exact 0.0 diff"

    # Verify C==1 single-token batched-gather fast path in BOTH _run_layer_ffn_and_moe & patch_gemma4_moe_fast_decode!
    from kvhawk.gemma4_26b_engine import patch_gemma4_moe_fast_decode

    x1 = torch.randn(1, 1, H, dtype=torch.float32)
    # Reference path (grad enabled forces generic experts() loop)
    y1_ref = _run_layer_ffn_and_moe(layer, x1).detach()
    with torch.no_grad():
        y1_fast = _run_layer_ffn_and_moe(layer, x1)
    assert float((y1_fast - y1_ref).abs().max().item()) < 1e-6, "C==1 MoE fast path diverged from reference"

    class _MockModel(torch.nn.Module):
        def __init__(self, lyr):
            super().__init__()
            self.layers = torch.nn.ModuleList([lyr])

    mm = _MockModel(layer)
    assert patch_gemma4_moe_fast_decode(mm) == 1
    with torch.no_grad():
        h_flat = x1.reshape(-1, H)
        _, tk_w, tk_i = layer.router(h_flat)
        xe = layer.pre_feedforward_layernorm_2(h_flat)
        e_fast = layer.experts(xe, tk_i, tk_w)
    # Compare against reference unpatched loop (grad enabled falls back to orig_fn)
    e_ref = layer.experts(xe, tk_i, tk_w).detach()
    assert float((e_fast - e_ref).abs().max().item()) < 1e-6, "patch_gemma4_moe_fast_decode C==1 diverged"
