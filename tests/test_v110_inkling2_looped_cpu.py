"""CPU unit tests for KVHawk v1.1.0 Architecture #5 — Native Looped Transformer KV Adapter (`ZERO_TORCH_OK`)."""
from __future__ import annotations

import sys
import numpy as np
import pytest

from kvhawk.looped_kv_adapter import (
    INKLING2_MINI_DEFAULT_CONFIG,
    InterLoopPageInPlanner,
    LoopedKVGeometry,
    compute_cross_loop_drift_np,
    compute_tensor_outlier_metrics_np,
    dequantize_kv_3bit_meancentered_np,
    pack_3bit_indices_np,
    quantize_kv_3bit_meancentered_np,
    unpack_3bit_indices_np,
)


def test_zero_torch_import_purity() -> None:
    """Importing kvhawk.looped_kv_adapter must NEVER pull in torch or transformers."""
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules


def test_inkling2_mini_geometry_virtual_layers() -> None:
    geo = LoopedKVGeometry.from_hf_config(INKLING2_MINI_DEFAULT_CONFIG)
    assert geo.num_physical_layers == 24
    assert geo.core_start == 6
    assert geo.core_end == 18
    assert geo.num_core_layers == 12
    assert geo.num_passes == 3
    assert geo.num_virtual_layers == 48
    assert geo.is_nope is True

    vlayers = geo.virtual_layers()
    assert len(vlayers) == 48

    full_idx = geo.full_attention_cache_indices()
    sliding_idx = geo.sliding_attention_cache_indices()
    # Physical full layers: 5 (preamble), 11 & 17 (core x3 passes -> 11,17, 29,35, 41,47), 23 (epilogue)
    assert full_idx == [5, 11, 17, 23, 29, 35, 41, 47]
    assert len(full_idx) == 8
    assert len(sliding_idx) == 40

    assert geo.pass_cache_indices(1) == list(range(6, 18))
    assert geo.pass_cache_indices(2) == list(range(24, 36))
    assert geo.pass_cache_indices(3) == list(range(36, 48))

    post_p1 = geo.post_pass1_cache_indices()
    # Epilogue (18..23) + Pass 2 (24..35) + Pass 3 (36..47) = 30 virtual layers
    assert len(post_p1) == 30
    assert set(post_p1) == set(range(18, 48))


def test_bf16_vs_kvhawk_3bit_and_cow_b16_byte_accounting() -> None:
    geo = LoopedKVGeometry.from_hf_config(INKLING2_MINI_DEFAULT_CONFIG)
    # Single stream at 8K context
    bf16_b1 = geo.bf16_kv_bytes(seq_len=8192, batch_size=1)
    q3_b1 = geo.kvhawk_3bit_kv_bytes(seq_len=8192, group_size=128, n_sinks=4, batch_size=1)
    ratio_b1 = bf16_b1 / q3_b1
    # 16 bits -> ~3.125 bits (3 bits + 16/128 scale) => ~5.0x compression
    assert 4.8 <= ratio_b1 <= 5.2

    # B=16 CoW shared 16K base + 256-token private suffixes
    naive_b16 = geo.bf16_kv_bytes(seq_len=16384 + 256, batch_size=16)
    cow_b16 = geo.kvhawk_3bit_kv_bytes(
        seq_len=16384,
        group_size=128,
        n_sinks=4,
        batch_size=16,
        cow_shared_base=True,
        private_suffix_len=256,
    )
    ratio_b16 = naive_b16 / cow_b16
    assert ratio_b16 > 5.5


def test_3bit_pack_unpack_roundtrip() -> None:
    rng = np.random.default_rng(42)
    for count in (1, 7, 8, 9, 128, 1025):
        idx = rng.integers(0, 8, size=count, dtype=np.uint8)
        packed = pack_3bit_indices_np(idx)
        unpacked = unpack_3bit_indices_np(packed, count)
        assert np.array_equal(idx, unpacked)


def test_quantize_dequantize_meancentered_3bit_accuracy() -> None:
    rng = np.random.default_rng(7)
    H, N, D = 8, 256, 128
    # Simulate channel-biased KV tensor with hot sinks
    ch_bias = rng.normal(0.0, 2.5, size=(H, 1, D)).astype(np.float32)
    x = rng.normal(0.0, 0.7, size=(H, N, D)).astype(np.float32) + ch_bias
    x[:, :4, :] *= 5.0  # hot sinks

    q = quantize_kv_3bit_meancentered_np(x, group_size=128, n_sinks=4)
    x_hat = dequantize_kv_3bit_meancentered_np(q)

    # Sinks are preserved at FP16 accuracy
    sink_err = float(np.max(np.abs(x[:, :4, :] - x_hat[:, :4, :])))
    assert sink_err < 0.05

    # Body cosine similarity > 0.985 even with strong channel bias
    a = x[:, 4:, :].reshape(-1, D)
    b = x_hat[:, 4:, :].reshape(-1, D)
    cos = float(np.mean(np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)))
    assert cos > 0.985

    # Compression vs BF16
    bf16_bytes = H * N * D * 2
    assert bf16_bytes / q.total_bytes > 4.5


def test_outlier_and_cross_loop_drift_metrics() -> None:
    rng = np.random.default_rng(123)
    x1 = rng.normal(0.0, 1.0, size=(8, 64, 128)).astype(np.float32)
    x1[:, :4, :] *= 4.0
    m = compute_tensor_outlier_metrics_np(x1, n_sinks=4)
    assert m["sink_body_l2_ratio"] > 3.0
    assert m["max_abs"] > 4.0

    x2 = x1 + rng.normal(0.0, 0.25, size=x1.shape).astype(np.float32)
    drift = compute_cross_loop_drift_np(x1, x2)
    assert 0.90 < drift["mean_cosine"] < 0.99
    assert 0.15 < drift["rel_l2_drift"] < 0.35


def test_inter_loop_page_in_planner_locks_svd() -> None:
    geo = LoopedKVGeometry.from_hf_config(INKLING2_MINI_DEFAULT_CONFIG)
    planner = InterLoopPageInPlanner(geo, rank=4, entropy_threshold_nats=0.5)

    rng = np.random.default_rng(99)
    D = 128
    # Create 5 orthogonal-ish pages
    bases = [rng.normal(0.0, 1.0, size=(4, D)).astype(np.float32) for _ in range(5)]
    for i, b in enumerate(bases):
        vecs = rng.normal(0.0, 1.0, size=(32, 4)).astype(np.float32) @ b + rng.normal(0.0, 0.05, size=(32, D)).astype(np.float32)
        planner.register_page(f"page_{i}.py", vecs, metadata={"file": f"mod_{i}.py"})

    # Query aligned with page_3
    q_vecs = rng.normal(0.0, 1.0, size=(8, 4)).astype(np.float32) @ bases[3]
    plan = planner.plan_inter_loop_mount(q_vecs, top_k=1, entropy_nats=1.2)
    assert plan.page_in_triggered is True
    assert len(plan.selected_pages) == 1
    assert plan.selected_pages[0].page_id == "page_3.py"
    assert len(plan.target_cache_indices) == 30
    assert plan.skipped_prefix_virtual_layers == 18
    assert plan.prefill_layer_compute_saved_pct == 37.5

    # Below entropy threshold -> no page-in triggered
    plan_skip = planner.plan_inter_loop_mount(q_vecs, top_k=1, entropy_nats=0.1)
    assert plan_skip.page_in_triggered is False
    assert plan_skip.target_cache_indices == []
