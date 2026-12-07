"""CPU unit tests for KVHawk v1.2.0 Play 3: CacheReforge (KVH-261) + StaticNPU-TreeKV (KVH-256)."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import kvhawk
from kvhawk import (
    CACHE_REFORGE_SCHEMA,
    STATIC_NPU_TREE_KV_SCHEMA,
    AffineReforgeOperator,
    CacheReforgeEngine,
    LayerLoRADeltaSpec,
    LoRAModuleDelta,
    ReforgeAction,
    ReforgeConfig,
    StaticNPUConfig,
    StaticNPUTreeKVBuffer,
    ThreeBitKVLayerSlab,
    compute_fcd_and_rel_l2,
    dequantize_3bit_groupwise,
    low_rank_frobenius_norm,
    low_rank_spectral_norm,
    quantize_3bit_groupwise,
)


def test_zero_torch_import_purity() -> None:
    """STRICT ZERO_TORCH_OK: importing kvhawk & cache_reforge must never load torch or triton."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert hasattr(kvhawk, "CacheReforgeEngine")
    assert hasattr(kvhawk, "StaticNPUTreeKVBuffer")

    # Also verify in a fresh isolated Python subprocess
    code = (
        "import sys; import kvhawk; import kvhawk.cache_reforge; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'triton' not in sys.modules, 'triton leaked!'; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_TORCH_OK" in proc.stdout


def test_low_rank_norms_exact_parity() -> None:
    rng = np.random.default_rng(42)
    d_in, d_out, r = 128, 64, 8
    a = rng.standard_normal((r, d_in)).astype(np.float32) * 0.05
    b = rng.standard_normal((d_out, r)).astype(np.float32) * 0.05
    scaling = 2.0
    dense = scaling * (b.astype(np.float64) @ a.astype(np.float64))

    fro_lr = low_rank_frobenius_norm(a, b, scaling=scaling)
    fro_dense = float(np.linalg.norm(dense, ord="fro"))
    assert np.isclose(fro_lr, fro_dense, rtol=1e-6, atol=1e-8)

    spec_lr = low_rank_spectral_norm(a, b, scaling=scaling)
    spec_dense = float(np.linalg.norm(dense, ord=2))
    assert np.isclose(spec_lr, spec_dense, rtol=1e-6, atol=1e-8)

    mod = LoRAModuleDelta.from_low_rank(a, b, scaling=scaling, base_weight_norm=10.0)
    assert np.isclose(mod.relative_frobenius, fro_dense / 10.0, rtol=1e-6)


def test_three_bit_slab_roundtrip_and_compression() -> None:
    rng = np.random.default_rng(7)
    h_kv, n, d = 4, 256, 128
    k = rng.standard_normal((h_kv, n, d)).astype(np.float32)
    v = rng.standard_normal((h_kv, n, d)).astype(np.float32)

    slab = ThreeBitKVLayerSlab.from_fp32(0, k, v, group_size=64, adapter_epoch=1)
    assert slab.shape == (h_kv, n, d)
    assert slab.k_q.dtype == np.uint8
    assert int(slab.k_q.max()) <= 7
    assert int(slab.v_q.max()) <= 7

    fp16_bytes = 2 * h_kv * n * d * 2
    ratio = fp16_bytes / slab.packed_3bit_nbytes
    assert ratio > 4.2, f"Expected >4.2x 3-bit compression vs FP16, got {ratio:.2f}x"

    k_dq, v_dq = slab.dequantize()
    fcd_k, _ = compute_fcd_and_rel_l2(k, k_dq)
    fcd_v, _ = compute_fcd_and_rel_l2(v, v_dq)
    assert fcd_k < 0.02
    assert fcd_v < 0.02
    assert len(slab.sha256_digest()) == 64


def test_probe_index_selection_deterministic() -> None:
    engine = CacheReforgeEngine(ReforgeConfig(sink_tokens=16, tail_tokens=64, probe_stride_tokens=48))
    idx = engine.select_probe_indices(4096)
    assert idx.dtype == np.int32
    assert idx[0] == 0
    assert idx[-1] == 4095
    assert np.all(np.diff(idx) > 0)
    assert len(idx) == 16 + 64 + 48

    # Short sequence returns all tokens
    idx_short = engine.select_probe_indices(40)
    assert np.array_equal(idx_short, np.arange(40, dtype=np.int32))


def test_drift_bounds_qomlp_compounding_and_fallback_guard() -> None:
    engine = CacheReforgeEngine(
        ReforgeConfig(
            keep_fcd_threshold=0.002,
            affine_fcd_threshold=0.08,
            fallback_remint_fcd_threshold=0.25,
            fallback_remint_layer_frac=0.50,
        )
    )

    # Case 1: Cotigo Q/O/MLP-only LoRA (K/V deltas == 0, moderate Q/O/MLP)
    specs_qomlp = [
        LayerLoRADeltaSpec(
            layer_idx=i,
            q=LoRAModuleDelta(0.02, 0.01, base_weight_norm=1.0),
            o=LoRAModuleDelta(0.02, 0.01, base_weight_norm=1.0),
            mlp=LoRAModuleDelta(0.03, 0.015, base_weight_norm=1.0),
        )
        for i in range(8)
    ]
    bounds_qomlp = engine.compute_weight_drift_bounds(specs_qomlp)
    # Layer 0 has 0 upstream drift and 0 K/V drift -> KEEP!
    assert bounds_qomlp[0].upstream_compounded_bound == 0.0
    assert bounds_qomlp[0].recommended_action == ReforgeAction.KEEP
    # Deeper layers accumulate strictly increasing upstream bound
    assert bounds_qomlp[7].upstream_compounded_bound > bounds_qomlp[1].upstream_compounded_bound
    plan_qomlp = engine.plan_reforge(bounds_qomlp)
    assert plan_qomlp.schema == CACHE_REFORGE_SCHEMA
    assert not plan_qomlp.should_fallback_remint

    # Case 2: Extreme drift -> triggers bounded FALLBACK_REMINT
    specs_extreme = [
        LayerLoRADeltaSpec(
            layer_idx=i,
            k=LoRAModuleDelta(0.9, 0.6, base_weight_norm=1.0),
            v=LoRAModuleDelta(0.9, 0.6, base_weight_norm=1.0),
            mlp=LoRAModuleDelta(0.8, 0.5, base_weight_norm=1.0),
        )
        for i in range(8)
    ]
    bounds_extreme = engine.compute_weight_drift_bounds(specs_extreme)
    plan_extreme = engine.plan_reforge(bounds_extreme)
    assert plan_extreme.should_fallback_remint is True
    assert plan_extreme.estimated_recompute_fraction == 1.0


def test_affine_reforge_recovers_low_rank_kv_drift_on_3bit_slab() -> None:
    rng = np.random.default_rng(123)
    h_kv, n, d = 2, 1024, 64
    k_old = rng.standard_normal((h_kv, n, d)).astype(np.float32)
    v_old = rng.standard_normal((h_kv, n, d)).astype(np.float32)

    # True low-rank LoRA-induced affine drift in Pre-RoPE K/V space
    u_k = rng.standard_normal((h_kv, d, 8)).astype(np.float32) * 0.12
    w_k = rng.standard_normal((h_kv, 8, d)).astype(np.float32) * 0.12
    true_dm_k = np.einsum("hdr,hrj->hdj", u_k, w_k)
    true_b_k = rng.standard_normal((h_kv, d)).astype(np.float32) * 0.15

    u_v = rng.standard_normal((h_kv, d, 8)).astype(np.float32) * 0.12
    w_v = rng.standard_normal((h_kv, 8, d)).astype(np.float32) * 0.12
    true_dm_v = np.einsum("hdr,hrj->hdj", u_v, w_v)
    true_b_v = rng.standard_normal((h_kv, d)).astype(np.float32) * 0.15

    k_new = k_old + np.einsum("hnd,hdj->hnj", k_old, true_dm_k) + true_b_k[:, None, :]
    v_new = v_old + np.einsum("hnd,hdj->hnj", v_old, true_dm_v) + true_b_v[:, None, :]

    # Quantize old cache to 3-bit .kvimage slab
    slab_old = ThreeBitKVLayerSlab.from_fp32(0, k_old, v_old, group_size=64, adapter_epoch=0)
    k_stale, v_stale = slab_old.dequantize()
    fcd_stale_k, l2_stale_k = compute_fcd_and_rel_l2(k_stale, k_new)
    fcd_stale_v, l2_stale_v = compute_fcd_and_rel_l2(v_stale, v_new)

    # Fit operator using only 128 probe tokens (~12.5% of 1024)
    engine = CacheReforgeEngine(ReforgeConfig(sink_tokens=16, tail_tokens=64, probe_stride_tokens=48, low_rank_cap=16))
    probe_idx = engine.select_probe_indices(n)
    op = engine.fit_layer_operator(
        0,
        k_stale[:, probe_idx, :],
        v_stale[:, probe_idx, :],
        k_new[:, probe_idx, :],
        v_new[:, probe_idx, :],
    )
    assert op.probe_mse_after_k < op.probe_mse_before_k * 0.25
    assert op.probe_mse_after_v < op.probe_mse_before_v * 0.25

    slab_reforged = engine.reforge_3bit_layer(
        slab_old,
        op,
        target_adapter_epoch=1,
        probe_indices=probe_idx,
        k_new_probe=k_new[:, probe_idx, :],
        v_new_probe=v_new[:, probe_idx, :],
    )
    assert slab_reforged.adapter_epoch == 1
    k_ref, v_ref = slab_reforged.dequantize()
    fcd_ref_k, l2_ref_k = compute_fcd_and_rel_l2(k_ref, k_new)
    fcd_ref_v, l2_ref_v = compute_fcd_and_rel_l2(v_ref, v_new)

    # Significant FCD and L2 reduction across the FULL 1024-token sequence (including 896 unseen tokens!)
    # Note: 3-bit two-pass quantization has an irreducible ~0.025-0.030 FCD floor on i.i.d. Gaussian vectors.
    assert fcd_ref_k < fcd_stale_k * 0.60
    assert fcd_ref_v < fcd_stale_v * 0.60
    assert l2_ref_k < l2_stale_k * 0.80
    assert l2_ref_v < l2_stale_v * 0.80


def test_affine_reforge_safety_clamp_on_pure_noise() -> None:
    """When drift is pure uncorrelated noise, holdout CV must clamp operator to identity."""
    rng = np.random.default_rng(314)
    h_kv, s, d = 2, 128, 64
    k_old = rng.standard_normal((h_kv, s, d)).astype(np.float32)
    v_old = rng.standard_normal((h_kv, s, d)).astype(np.float32)
    k_new = k_old + rng.standard_normal((h_kv, s, d)).astype(np.float32) * 0.05
    v_new = v_old + rng.standard_normal((h_kv, s, d)).astype(np.float32) * 0.05

    engine = CacheReforgeEngine(ReforgeConfig(enable_safety_clamp=True))
    op = engine.fit_layer_operator(0, k_old, v_old, k_new, v_new)
    assert op.clamped_k is True
    assert op.clamped_v is True
    assert float(np.max(np.abs(op.delta_m_k))) == 0.0


def test_direct_low_rank_delta_projection_exact() -> None:
    rng = np.random.default_rng(99)
    h_kv, n, d, d_model, r = 2, 128, 64, 128, 8
    h_states = rng.standard_normal((n, d_model)).astype(np.float32)
    wk_base = rng.standard_normal((h_kv * d, d_model)).astype(np.float32) * 0.1
    wv_base = rng.standard_normal((h_kv * d, d_model)).astype(np.float32) * 0.1
    a_k = rng.standard_normal((r, d_model)).astype(np.float32) * 0.1
    b_k = rng.standard_normal((h_kv * d, r)).astype(np.float32) * 0.1
    a_v = rng.standard_normal((r, d_model)).astype(np.float32) * 0.1
    b_v = rng.standard_normal((h_kv * d, r)).astype(np.float32) * 0.1

    k_old = (h_states @ wk_base.T).reshape(n, h_kv, d).transpose(1, 0, 2)
    v_old = (h_states @ wv_base.T).reshape(n, h_kv, d).transpose(1, 0, 2)
    k_true = (h_states @ (wk_base + 2.0 * (b_k @ a_k)).T).reshape(n, h_kv, d).transpose(1, 0, 2)
    v_true = (h_states @ (wv_base + 2.0 * (b_v @ a_v)).T).reshape(n, h_kv, d).transpose(1, 0, 2)

    slab = ThreeBitKVLayerSlab.from_fp32(0, k_old, v_old, group_size=64, adapter_epoch=0)
    k_stale, v_stale = slab.dequantize()
    fcd_stale_k, _ = compute_fcd_and_rel_l2(k_stale, k_true)
    fcd_stale_v, _ = compute_fcd_and_rel_l2(v_stale, v_true)

    engine = CacheReforgeEngine()
    slab_new = engine.reforge_3bit_layer_direct_delta(
        slab, h_states, a_k, b_k, a_v, b_v, scaling_k=2.0, scaling_v=2.0, target_adapter_epoch=2
    )
    k_dq, v_dq = slab_new.dequantize()
    fcd_k, _ = compute_fcd_and_rel_l2(k_dq, k_true)
    fcd_v, _ = compute_fcd_and_rel_l2(v_dq, v_true)
    assert fcd_k < fcd_stale_k * 0.25
    assert fcd_v < fcd_stale_v * 0.25
    assert fcd_k < 0.04
    assert fcd_v < 0.04


def test_static_npu_tree_kv_zero_dynamic_allocations_and_parity() -> None:
    rng = np.random.default_rng(2026)
    cfg = StaticNPUConfig(
        num_layers=4,
        max_pages=8,
        page_size=32,
        num_kv_heads=2,
        head_dim=64,
        group_size=64,
        max_repair_pages=8,
    )
    buf = StaticNPUTreeKVBuffer(cfg)
    ptrs_init = buf.buffer_data_pointers()

    # Build a small 2-branch prefix tree (root -> p1 -> p2, plus fork at p1)
    p0 = buf.allocate_page(parent_page=-1, adapter_epoch=0)
    p1 = buf.allocate_page(parent_page=p0, adapter_epoch=0)
    p2 = buf.allocate_page(parent_page=p1, adapter_epoch=0)
    buf.fork_branch(p1)
    assert int(buf.ref_count[p0]) == 2
    assert int(buf.ref_count[p1]) == 2
    assert int(buf.ref_count[p2]) == 1

    # Populate pages with random K/V and prepare an operator for layers 1 & 2
    k_init = rng.standard_normal((cfg.num_kv_heads, cfg.page_size, cfg.head_dim)).astype(np.float32)
    v_init = rng.standard_normal((cfg.num_kv_heads, cfg.page_size, cfg.head_dim)).astype(np.float32)
    for pid in (p0, p1, p2):
        for li in range(cfg.num_layers):
            buf.write_page_from_fp32(pid, li, k_init, v_init, adapter_epoch=0)

    dm = rng.standard_normal((cfg.num_kv_heads, cfg.head_dim, cfg.head_dim)).astype(np.float32) * 0.03
    bias = rng.standard_normal((cfg.num_kv_heads, cfg.head_dim)).astype(np.float32) * 0.05
    op1 = AffineReforgeOperator(1, dm, bias, dm, bias, 1.0, 0.2, 1.0, 0.2)
    op2 = AffineReforgeOperator(2, dm, bias, dm, bias, 1.0, 0.2, 1.0, 0.2)

    engine = CacheReforgeEngine()
    specs = [
        LayerLoRADeltaSpec(layer_idx=0),
        LayerLoRADeltaSpec(layer_idx=1, k=LoRAModuleDelta(0.15, 0.10, 1.0)),
        LayerLoRADeltaSpec(layer_idx=2, v=LoRAModuleDelta(0.15, 0.10, 1.0)),
        LayerLoRADeltaSpec(layer_idx=3),
    ]
    # Explicitly force layers 1 & 2 to AFFINE_REFORGE via empirical probes
    bounds = engine.compute_weight_drift_bounds(
        specs,
        empirical_probes={
            0: (k_init, v_init, k_init, v_init),
            1: (k_init, v_init, k_init + 0.15, v_init + 0.15),
            2: (k_init, v_init, k_init + 0.15, v_init + 0.15),
            3: (k_init, v_init, k_init, v_init),
        },
    )
    plan = engine.plan_reforge(bounds)
    assert plan.affine_reforge_layers == (1, 2)

    desc = buf.populate_repair_descriptor(plan, {1: op1, 2: op2}, target_adapter_epoch=1)
    stats = buf.apply_static_repair_inplace(desc)

    assert stats.schema == STATIC_NPU_TREE_KV_SCHEMA
    assert stats.pointer_invariance_ok is True
    assert stats.dynamic_tensor_reallocations == 0
    assert stats.pages_repaired == 3
    assert stats.layers_repaired == 2
    assert stats.tokens_repaired == 3 * cfg.page_size
    assert buf.buffer_data_pointers() == ptrs_init
    assert all(int(buf.adapter_epoch[pid]) == 1 for pid in (p0, p1, p2))

    # Exact parity against ThreeBitKVLayerSlab + CacheReforgeEngine.reforge_3bit_layer
    slab_ref = ThreeBitKVLayerSlab.from_fp32(1, k_init, v_init, group_size=64, adapter_epoch=0)
    slab_expected = engine.reforge_3bit_layer(slab_ref, op1, target_adapter_epoch=1)
    k_exp, v_exp = slab_expected.dequantize()
    k_got, v_got = buf.read_page_to_fp32(p0, 1)
    assert np.allclose(k_got, k_exp, atol=1e-4)
    assert np.allclose(v_got, v_exp, atol=1e-4)

    # Exhausting pool raises MemoryError cleanly
    for _ in range(cfg.max_pages - 3):
        buf.allocate_page()
    with pytest.raises(MemoryError):
        buf.allocate_page()
