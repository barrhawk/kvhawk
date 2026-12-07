"""KVHawk v2.2.9 — CPU-only Unit Tests for Plato's Cave & Plato's Trickshot."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.nn.utils.parametrize import is_parametrized

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kvhawk.light.trickshot import (
    E2B_TRICKSHOT_MAX_BYTES,
    E4B_TRICKSHOT_MAX_BYTES,
    TrickshotKVKeySpoke,
    TrickshotKVReadHead,
    TrickshotSpokeConfig,
    bake_cayley_for_export,
    cave_value_loss,
    count_active_parametrizations,
    coupled_attn_output_wo_loss,
    key_routing_kl_loss,
)
from scripts.measure_platos_cave import (
    build_wo_gram_bank,
    cave_nullspace_ratio,
    empirical_cave_radius,
    key_topk_rank_survival,
)


def _make_rank_deficient_softmax_model(
    *,
    n_layers: int = 2,
    d_model: int = 16,
    n_q: int = 4,
    n_kv: int = 2,
    d_v: int = 64,
    active_rank: int = 16,
) -> nn.Module:
    """Build a minimal softmax transformer whose W_O has exact rank `active_rank` < `d_v`."""

    class _Attn(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            self.num_heads = n_q
            self.num_key_value_heads = n_kv
            self.head_dim = d_v
            self.o_proj = nn.Linear(n_q * d_v, d_model, bias=False)
            gqa = n_q // n_kv
            gen = torch.Generator(device="cpu").manual_seed(seed)
            w = torch.zeros(d_model, n_q * d_v, dtype=torch.float32)
            for g in range(n_kv):
                # Construct rank-`active_rank` block shared within GQA group so ker(W_O)
                # has dimension >= (d_v - active_rank) for each KV head.
                u_q, _ = torch.linalg.qr(torch.randn(d_model, active_rank, generator=gen))
                v_q, _ = torch.linalg.qr(torch.randn(d_v, active_rank, generator=gen))
                s_vals = torch.linspace(3.0, 1.5, active_rank)
                blk_kv = (u_q * s_vals[None, :]) @ v_q.t()  # (d_model, d_v)
                for q_i in range(gqa):
                    col0 = (g * gqa + q_i) * d_v
                    w[:, col0 : col0 + d_v] = blk_kv
            with torch.no_grad():
                self.o_proj.weight.copy_(w)

    class _Layer(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            self.layer_type = "full_attention"
            self.self_attn = _Attn(seed)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Layer(100 + i) for i in range(n_layers)])

    return _Model()


# ---------------------------------------------------------------------------
# Test 1: ker(W_O) Zero-Penalty Proof & Subspace Decomposition
# ---------------------------------------------------------------------------


def test_cave_ker_wo_zero_penalty_and_subspace_split() -> None:
    d_v = 64
    n_kv = 2
    active_rank = 16  # exactly 25% of d_v -> bottom 75% is exact ker(W_O)
    model = _make_rank_deficient_softmax_model(
        n_layers=1, d_model=16, n_q=4, n_kv=n_kv, d_v=d_v, active_rank=active_rank
    )
    gram_bank = build_wo_gram_bank(model, target_layers=[0])
    assert 0 in gram_bank
    gram = gram_bank[0]
    assert gram.shape == (n_kv, d_v, d_v)

    # Trace normalization check: tr(G_{l,g}) == d_v per KV head
    traces = torch.einsum("gdd->g", gram)
    assert torch.allclose(traces, torch.full((n_kv,), float(d_v)), atol=1e-4)

    evals, evecs = torch.linalg.eigh(gram)
    # Bottom 75% eigenvalues are zero (exact ker(W_O))
    assert float(evals[:, : d_v - active_rank].abs().max().item()) < 1e-5
    assert float(evals[:, d_v - active_rank :].min().item()) > 0.5

    torch.manual_seed(11)
    b_sz, t_len = 2, 12
    v_nat = torch.randn(b_sz, t_len, n_kv, d_v)

    # Error strictly inside ker(W_O)
    c_null = torch.randn(b_sz, t_len, n_kv, d_v - active_rank)
    e_null = torch.einsum("btgr,gdr->btgd", c_null, evecs[:, :, : d_v - active_rank])
    loss_null = cave_value_loss(v_nat + e_null, v_nat, gram)
    ratio_null = cave_nullspace_ratio(v_nat + e_null, v_nat, gram, top_frac=0.25)

    assert abs(float(loss_null.item())) < 1e-7
    assert ratio_null["nullspace_cave_frac"] > 0.9999
    assert ratio_null["active_err_frac"] < 1e-4

    # Error strictly inside active W_O subspace
    c_act = torch.randn(b_sz, t_len, n_kv, active_rank) * 1.5
    e_act = torch.einsum("btgr,gdr->btgd", c_act, evecs[:, :, d_v - active_rank :])
    loss_act = cave_value_loss(v_nat + e_act, v_nat, gram)
    ratio_act = cave_nullspace_ratio(v_nat + e_act, v_nat, gram, top_frac=0.25)

    assert float(loss_act.item()) > 0.1
    assert ratio_act["active_err_frac"] > 0.9999
    assert ratio_act["nullspace_cave_frac"] < 1e-4


# ---------------------------------------------------------------------------
# Test 2: TrickshotKVReadHead & Spoke Shapes + Full Gradient Flow
# ---------------------------------------------------------------------------


def test_trickshot_shapes_and_gradient_flow() -> None:
    torch.manual_seed(29)
    d_hub = 64
    n_bands = 3
    n_kv = 2
    n_q = 4
    d_k = 32
    d_v = 32
    d_model = 48
    v_hidden = 48
    b_sz, s_pre, t_suf = 2, 10, 5

    head = TrickshotKVReadHead(
        d_hub=d_hub,
        n_bands=n_bands,
        n_kv=n_kv,
        d_k=d_k,
        d_v=d_v,
        v_hidden=v_hidden,
        k_rank=16,
        v_skip_rank=16,
    )

    zk_bands = torch.randn(b_sz, s_pre, n_bands, d_hub)
    zv_bands = torch.randn(b_sz, s_pre, n_bands, d_hub)
    k_hat, v_hat = head(zk_bands, zv_bands)
    assert k_hat.shape == (b_sz, s_pre, n_kv, d_k)
    assert v_hat.shape == (b_sz, s_pre, n_kv, d_v)

    q_suf = torch.randn(b_sz, t_suf, n_q, d_k)
    k_nat = torch.randn(b_sz, s_pre, n_kv, d_k)
    v_nat = torch.randn(b_sz, s_pre, n_kv, d_v)
    w_o = torch.randn(d_model, n_q * d_v) / math.sqrt(float(n_q * d_v))
    w_blk = w_o.reshape(d_model, n_kv, n_q // n_kv, d_v)
    gram = torch.einsum("mgqd,mgqk->gdk", w_blk, w_blk)
    gram = gram * (float(d_v) / torch.einsum("gdd->g", gram).clamp(min=1e-12)[:, None, None])

    loss = (
        cave_value_loss(v_hat, v_nat, gram)
        + key_routing_kl_loss(q_suf, k_hat, k_nat, lambda_warm=0.25)
        + coupled_attn_output_wo_loss(q_suf, k_hat, v_hat, k_nat, v_nat, w_o)
    )
    loss.backward()

    for subname, submod in [
        ("k_rot", head.k_rot),
        ("k_proj", head.k_proj),
        ("v_net", head.v_net),
        ("v_skip", head.v_skip),
    ]:
        params = list(submod.parameters())
        assert params, f"{subname} has no parameters"
        for pname, p in submod.named_parameters():
            assert p.grad is not None, f"Missing grad on {subname}.{pname}"
            assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {subname}.{pname}"
    assert head.k_scale.grad is not None and float(head.k_scale.grad.abs().sum().item()) > 0.0

    # Also verify full Write + Read TrickshotKVKeySpoke shapes
    cfg = TrickshotSpokeConfig(
        model_id="synthetic-test",
        global_layer_indices=(0, 1, 2),
        band_to_write_layer={0: 0, 1: 1, 2: 2},
        layer_to_read_band={0: 0, 1: 1, 2: 2},
        num_kv_heads=n_kv,
        head_dim_k=d_k,
        head_dim_v=d_v,
        canonical_num_heads=4,
        canonical_head_dim=16,
        write_k_hidden=16,
        write_k_skip_rank=8,
        write_v_hidden=32,
        write_v_skip_rank=16,
        read_k_rank=16,
        read_v_hidden=48,
        read_v_skip_rank=16,
    )
    spoke = TrickshotKVKeySpoke(cfg)
    native = {
        l: (torch.randn(s_pre, n_kv, d_k), torch.randn(s_pre, n_kv, d_v))
        for l in cfg.global_layer_indices
    }
    can = spoke.write_to_canonical(native, quantize_3bit_ste=True)
    assert all(zk.shape == (s_pre, 4, 16) and zv.shape == (s_pre, 4, 16) for zk, zv in can.values())
    rec = spoke.read_from_canonical(can)
    assert all(kh.shape == (s_pre, n_kv, d_k) and vh.shape == (s_pre, n_kv, d_v) for kh, vh in rec.values())


# ---------------------------------------------------------------------------
# Test 3: bake_cayley_for_export Bitwise Equivalence & Zero Parametrizations
# ---------------------------------------------------------------------------


def test_bake_cayley_for_export_equivalence() -> None:
    torch.manual_seed(37)
    head = TrickshotKVReadHead(
        d_hub=64,
        n_bands=3,
        n_kv=2,
        d_k=32,
        d_v=32,
        v_hidden=48,
        k_rank=16,
        v_skip_rank=16,
    )
    # Step optimizer once so Cayley skew matrix is non-trivial (non-identity rotation)
    zk = torch.randn(2, 8, 3, 64)
    zv = torch.randn(2, 8, 3, 64)
    kh, vh = head(zk, zv)
    (kh.pow(2).mean() + vh.pow(2).mean()).backward()
    with torch.no_grad():
        for p in head.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.1)

    assert count_active_parametrizations(head) == 2
    head.eval()
    with torch.no_grad():
        k_before, v_before = head(zk, zv)

    baked = bake_cayley_for_export(head)
    assert count_active_parametrizations(baked) == 0
    assert not any(is_parametrized(m) for m in baked.modules())
    for rot_lin in baked.k_rot:
        assert isinstance(rot_lin, nn.Linear)
        eye = torch.eye(32)
        assert float((rot_lin.weight @ rot_lin.weight.t() - eye).abs().max().item()) < 1e-5

    with torch.no_grad():
        k_after, v_after = baked(zk, zv)

    assert float((k_before - k_after).abs().max().item()) < 1e-6
    assert float((v_before - v_after).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# Test 4: Exact .kvkey FP16 Byte Budgets (E4B < 14.5 MB, E2B < 9.0 MB, ~35/65 Split)
# ---------------------------------------------------------------------------


def test_exact_kvkey_fp16_byte_budgets_e2b_and_e4b() -> None:
    e2b_cfg = TrickshotSpokeConfig.e2b_default()
    e4b_cfg = TrickshotSpokeConfig.e4b_default()

    assert len(e2b_cfg.band_to_write_layer) == 3
    assert e2b_cfg.num_kv_heads == 1 and e2b_cfg.head_dim_k == 512 and e2b_cfg.head_dim_v == 512

    assert len(e4b_cfg.band_to_write_layer) == 4
    assert e4b_cfg.num_kv_heads == 2 and e4b_cfg.head_dim_k == 512 and e4b_cfg.head_dim_v == 512

    e2b_spoke = TrickshotKVKeySpoke(e2b_cfg)
    e4b_spoke = TrickshotKVKeySpoke(e4b_cfg)

    bake_cayley_for_export(e2b_spoke)
    bake_cayley_for_export(e4b_spoke)
    assert count_active_parametrizations(e2b_spoke) == 0
    assert count_active_parametrizations(e4b_spoke) == 0

    e2b_audit = e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
    e4b_audit = e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)

    # Verify serialized FP16 state_dict bytes match audit exactly
    e2b_export = e2b_spoke.export_fp16_state_dict()
    e4b_export = e4b_spoke.export_fp16_state_dict()
    e2b_serialized_bytes = sum(t.numel() * 2 for t in e2b_export["state_dict"].values())
    e4b_serialized_bytes = sum(t.numel() * 2 for t in e4b_export["state_dict"].values())

    assert e2b_serialized_bytes == e2b_audit["fp16_bytes"]
    assert e4b_serialized_bytes == e4b_audit["fp16_bytes"]

    assert e2b_serialized_bytes < E2B_TRICKSHOT_MAX_BYTES, f"E2B exceeded 9.0 MB: {e2b_audit}"
    assert e4b_serialized_bytes < E4B_TRICKSHOT_MAX_BYTES, f"E4B exceeded 14.5 MB: {e4b_audit}"

    # Verify asymmetric K (~35%) / V (~65%) capacity split
    for tag, audit in [("E2B", e2b_audit), ("E4B", e4b_audit)]:
        assert 0.28 <= audit["k_fraction"] <= 0.42, f"{tag} K fraction out of range: {audit}"
        assert 0.58 <= audit["v_fraction"] <= 0.72, f"{tag} V fraction out of range: {audit}"
        assert audit["v_fp16_bytes"] > audit["k_fp16_bytes"]

    # Round-trip reload verification
    reloaded = TrickshotKVKeySpoke(e2b_cfg)
    reloaded.load_fp16_state_dict(e2b_export)
    assert count_active_parametrizations(reloaded) == 0


# ---------------------------------------------------------------------------
# Test 5: measure_platos_cave.py --synthetic-dry-run + DeltaNet Skip + ZERO_TORCH_OK
# ---------------------------------------------------------------------------


def test_measure_platos_cave_dry_run_and_deltanet_skip() -> None:
    # 1. Explicit DeltaNet layer skip unit check
    class _SoftmaxAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 4
            self.num_key_value_heads = 2
            self.head_dim = 16
            self.o_proj = nn.Linear(64, 32, bias=False)

    class _DeltaNetBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(32, 64, bias=False)
            self.out_proj = nn.Linear(32, 32, bias=False)

    class _HybridLayer(nn.Module):
        def __init__(self, kind: str) -> None:
            super().__init__()
            self.layer_type = kind
            if kind == "full_attention":
                self.self_attn = _SoftmaxAttn()
            else:
                self.linear_attn = _DeltaNetBlock()

    class _HybridModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            types = ["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"]
            self.layers = nn.ModuleList([_HybridLayer(t) for t in types])
            self.config = type("Cfg", (), {"layer_types": types, "num_kv_shared_layers": 0})()

    hybrid = _HybridModel()
    bank = build_wo_gram_bank(hybrid, target_layers=[0, 1, 2, 3, 4])
    assert sorted(bank.keys()) == [2, 4]
    assert bank[2].shape == (2, 16, 16)
    assert bank[4].shape == (2, 16, 16)

    # 2. Subprocess CLI dry-run verification
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(_SRC_DIR)
    proc = subprocess.run(
        [sys.executable, str(_SCRIPTS_DIR / "measure_platos_cave.py"), "--synthetic-dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    data = json.loads(proc.stdout)
    dry = data["synthetic_dry_run"]
    assert dry["deltanet_skip_verified"] is True
    assert dry["extracted_gram_layers"] == [1, 3]
    assert dry["cave_error_decomposition"]["nullspace_cave_frac"] > 0.99
    assert dry["active_error_decomposition"]["active_err_frac"] > 0.99
    assert dry["key_top5_survival_small_noise"] > 0.7
    assert dry["empirical_cave_radius"]["cave_to_top_ratio"] > 1.5

    # 3. Verify strict ZERO_TORCH_OK on `import kvhawk.light` in fresh interpreter
    zt_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, kvhawk.light; "
                "assert 'torch' not in sys.modules; "
                "assert 'kvhawk.light.trickshot' not in sys.modules"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert zt_proc.returncode == 0, f"ZERO_TORCH_OK failed: {zt_proc.stderr}"


def test_gemma4_consumer_layer_gram_aggregation() -> None:
    """Verify `[GEMMA4-CONSUMER-GRAM]` sums W_O^T W_O across all KV-shared consumer layers."""
    d_model, n_q, n_kv, d_v = 16, 2, 1, 32

    class _ConsumerAttn(nn.Module):
        def __init__(self, active_slice: slice) -> None:
            super().__init__()
            self.num_heads = n_q
            self.num_key_value_heads = n_kv
            self.head_dim = d_v
            self.o_proj = nn.Linear(n_q * d_v, d_model, bias=False)
            with torch.no_grad():
                w = torch.zeros(d_model, n_q * d_v, dtype=torch.float32)
                for q_i in range(n_q):
                    col0 = q_i * d_v
                    # Orthonormal columns strictly inside `active_slice`
                    span = active_slice.stop - active_slice.start
                    w[:span, col0 + active_slice.start : col0 + active_slice.stop] = torch.eye(span)
                self.o_proj.weight.copy_(w)

    class _Layer(nn.Module):
        def __init__(self, ltype: str, active_slice: slice) -> None:
            super().__init__()
            self.layer_type = ltype
            self.self_attn = _ConsumerAttn(active_slice)

    class _Gemma4LikeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
            self.layers = nn.ModuleList(
                [
                    _Layer("sliding_attention", slice(0, 8)),
                    _Layer("full_attention", slice(0, 8)),   # producer 1 reads [0:8]
                    _Layer("sliding_attention", slice(8, 16)),
                    _Layer("full_attention", slice(8, 16)),  # shared consumer 3 reads [8:16]
                ]
            )
            self.config = type(
                "Cfg",
                (),
                {"layer_types": types, "num_kv_shared_layers": 2},
            )()

    model = _Gemma4LikeModel()
    bank = build_wo_gram_bank(model, target_layers=[0, 1, 2, 3])
    # Shared layers 2 & 3 are consumers, not separate producers
    assert sorted(bank.keys()) == [0, 1]
    gram_1 = bank[1]
    assert gram_1.shape == (1, d_v, d_v)

    evals, _ = torch.linalg.eigh(gram_1)
    # 16 active eigenvalues ([0:8] from producer + [8:16] from consumer), 16 exact null eigenvalues ([16:32])
    assert int((evals[0] > 0.5).sum().item()) == 16
    assert float(evals[0, :16].abs().max().item()) < 1e-5

    v_nat = torch.zeros(1, 4, 1, d_v)
    # Error in [8:16] is invisible to producer 1 alone, but caught by consumer 3!
    e_consumer = torch.zeros_like(v_nat)
    e_consumer[..., 8:16] = 1.0
    assert float(cave_value_loss(v_nat + e_consumer, v_nat, gram_1).item()) > 0.1

    # Error in [16:32] is invisible to BOTH producer 1 and consumer 3 -> zero loss!
    e_joint_null = torch.zeros_like(v_nat)
    e_joint_null[..., 16:32] = 1.0
    assert abs(float(cave_value_loss(v_nat + e_joint_null, v_nat, gram_1).item())) < 1e-7


# ---------------------------------------------------------------------------
# Test 7: Invariant 2 — Exact Global p-RoPE (p=0.25, theta=1M) in key_routing_kl_loss
# ---------------------------------------------------------------------------


def test_key_routing_kl_loss_exact_prope_zero_on_native() -> None:
    """Passing native K_pre_rope through key_routing_kl_loss with p=0.25, theta=1M RoPE gives KL == 0.0."""
    from kvhawk.light.trickshot import apply_rotary_pos_emb_torch

    torch.manual_seed(2292)
    b_sz, s_pre, t_suf, n_q, n_kv, d_k = 1, 24, 10, 8, 2, 512
    rotary_dim = int(0.25 * d_k)  # 128
    theta = 1_000_000.0
    inv_freq_rot = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(d_k)))
    inv_freq = torch.cat([inv_freq_rot, torch.zeros((d_k - rotary_dim) // 2, dtype=torch.float32)])
    pos = torch.arange(s_pre, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    emb = torch.cat([angles, angles], dim=-1)
    cos_p, sin_p = emb.cos(), emb.sin()

    q_suf = torch.randn(b_sz, t_suf, n_q, d_k)
    k_pre_nat = torch.randn(b_sz, s_pre, n_kv, d_k)

    # Native K_pre_rope passed as k_hat with exact global p-RoPE gives KL == 0.0 (< 1e-6)
    kl_self = key_routing_kl_loss(
        q_suf, k_pre_nat.clone(), k_pre_nat, lambda_warm=0.0, cos_p=cos_p, sin_p=sin_p, scale=1.0
    )
    assert float(kl_self.item()) < 1e-6

    # Compare against explicitly pre-rotated Q_suf * K_nat_post^T
    k_post_ref = apply_rotary_pos_emb_torch(k_pre_nat, cos_p, sin_p)
    kl_no_rope_vs_post = key_routing_kl_loss(q_suf, k_post_ref, k_post_ref, lambda_warm=0.0, scale=1.0)
    assert float(kl_no_rope_vs_post.item()) < 1e-6

    # Verify non-zero KL when K is shifted or missing RoPE
    k_shifted = torch.roll(k_pre_nat, shifts=1, dims=1)
    kl_shifted = key_routing_kl_loss(
        q_suf, k_shifted, k_pre_nat, lambda_warm=0.0, cos_p=cos_p, sin_p=sin_p, scale=1.0
    )
    assert float(kl_shifted.item()) > 0.05


# ---------------------------------------------------------------------------
# Test 8: Invariant 3 — Prefix-Dependence Weighted KL Norm + Active QAT Losses
# ---------------------------------------------------------------------------


def test_prefix_dependence_weighted_kl_normalization_and_qat_losses() -> None:
    from benchmarks.v229.train_v229_trickshot import (
        compute_prefix_dependence_weights,
        compute_weighted_logit_kl_loss,
    )

    nll_oracle = torch.tensor([1.0, 1.0, 1.0, 1.0])
    nll_seam = torch.tensor([1.0, 1.0, 1.0, 6.0])  # only last token is prefix-dependent
    w_t = compute_prefix_dependence_weights(nll_seam, nll_oracle, fluency_floor=0.05, delta_cap=5.0)
    expected_w = torch.tensor([0.05, 0.05, 0.05, 5.05])
    assert torch.allclose(w_t, expected_w, atol=1e-6)

    # Verify normalization is strictly w.sum().clamp_min(1.0), NOT raw sequence length T=4
    oracle_logits = torch.tensor(
        [
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ]
    )
    mounted_logits = torch.tensor(
        [
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],  # large error strictly on the prefix-dependent token
        ]
    )
    loss_weighted = compute_weighted_logit_kl_loss(mounted_logits, oracle_logits, w_t)
    # Manual check: (w_t * kl_t).sum() / w_t.sum()
    p_o = torch.softmax(oracle_logits, dim=-1)
    kl_tok = (p_o * (torch.log_softmax(oracle_logits, dim=-1) - torch.log_softmax(mounted_logits, dim=-1))).sum(dim=-1)
    expected_val = (kl_tok * expected_w).sum() / expected_w.sum().clamp_min(1.0)
    assert torch.allclose(loss_weighted, expected_val, atol=1e-6)
    # Distinct from dividing by raw T=4
    assert abs(float(loss_weighted.item()) - float((kl_tok * expected_w).sum().item() / 4.0)) > 0.1

    # Verify cave_value_loss and key_routing_kl_loss carry gradients through 3-bit STE QAT
    cfg = TrickshotSpokeConfig(
        model_id="synthetic-qat",
        global_layer_indices=(0, 1),
        band_to_write_layer={0: 0, 1: 1},
        layer_to_read_band={0: 0, 1: 1},
        num_kv_heads=1,
        head_dim_k=32,
        head_dim_v=32,
        canonical_num_heads=4,
        canonical_head_dim=8,
        write_k_hidden=16,
        write_k_skip_rank=8,
        write_v_hidden=24,
        write_v_skip_rank=8,
        read_k_rank=8,
        read_v_hidden=24,
        read_v_skip_rank=8,
    )
    spoke = TrickshotKVKeySpoke(cfg)
    native = {l: (torch.randn(8, 1, 32), torch.randn(8, 1, 32)) for l in (0, 1)}
    can_qat = spoke.write_to_canonical(native, quantize_3bit_ste=True)
    rec = spoke.read_from_canonical(can_qat)
    gram = torch.eye(32).unsqueeze(0)
    q_suf = torch.randn(4, 2, 32)
    w_suf = torch.tensor([0.05, 1.5, 0.05, 3.0])
    loss_qat = cave_value_loss(rec[1][1], native[1][1], gram) + key_routing_kl_loss(
        q_suf, rec[1][0], native[1][0], lambda_warm=0.05, token_weights=w_suf
    )
    loss_qat.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in spoke.write_parameters())


# ---------------------------------------------------------------------------
# Test 9: Invariant 1 + E4B Hub3 Budget + CrossBand Dispatch + CPU-PLE Parity
# ---------------------------------------------------------------------------


def test_v229_e4b_hub3_budget_dispatch_and_cpu_ple_parity() -> None:
    from benchmarks.v229.train_v229_trickshot import install_cpu_ple_offload, verify_cpu_ple_exact_parity
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    cfg4 = TrickshotSpokeConfig.e4b_hub3_default()
    spoke4 = TrickshotKVKeySpoke(cfg4)
    bake_cayley_for_export(spoke4)
    audit4 = spoke4.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
    assert audit4["within_budget"] and audit4["active_parametrizations"] == 0
    assert 0.28 <= audit4["k_fraction"] <= 0.42

    # Immutable eval_kvlight_strict compatibility: CrossBandMLPSpokeConfig.from_dict -> TrickshotKVKeySpoke
    payload = spoke4.export_fp16_state_dict()
    dispatched_cfg = CrossBandMLPSpokeConfig.from_dict(payload["config"])
    assert isinstance(dispatched_cfg, TrickshotSpokeConfig)
    dispatched_spoke = CrossBandResidualMLPSpoke(dispatched_cfg)
    dispatched_spoke.load_fp16_state_dict(payload)
    assert count_active_parametrizations(dispatched_spoke) == 0

    # CPU-PLE exact parity (max_diff == 0.0)
    class _MockPLE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(1024, 32, dtype=torch.bfloat16))
            self.padding_idx = 0
            self.register_buffer("embed_scale", torch.tensor(4.0), persistent=False)

    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens_per_layer = _MockPLE()
            self.proj = nn.Linear(8, 8)

    m = _MockModel()
    info = install_cpu_ple_offload(m, torch.device("cpu"))
    assert info["cpu_ple_active"] is True
    assert verify_cpu_ple_exact_parity(m.embed_tokens_per_layer, torch.device("cpu")) == 0.0


# ---------------------------------------------------------------------------
# Test 10: train_v229_trickshot.py --synthetic-dry-run (0.00 CU)
# ---------------------------------------------------------------------------


def test_train_v229_trickshot_synthetic_dry_run(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{_SRC_DIR}:{_REPO_ROOT}"
    out_json = tmp_path / "v229_train_dryrun.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "v229" / "train_v229_trickshot.py"),
            "--synthetic-dry-run",
            "--output-json",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["invariants"]["jitter_events"] == 0
    assert rep["invariants"]["fresh_frozen_hub_writeable"] is False
    assert rep["invariants"]["native_k_prerope_prope_kl"] < 1e-6
    assert rep["invariants"]["qat_cave_loss_active"] is True
    assert rep["invariants"]["qat_key_routing_kl_active"] is True
    assert rep["invariants"]["baked_parametrizations"] == 0
    assert rep["corpus"]["total_tokens"] >= 1_500_000
    assert rep["corpus"]["disjointness_verified"] is True
