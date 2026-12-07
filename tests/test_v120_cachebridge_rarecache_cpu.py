"""Zero-PyTorch CPU unit tests for KVHawk v1.2.0 CacheBridge (KVH-292) + RaReCache (KVH-291)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kvhawk.cachebridge_rarecache import (
    CACHEBRIDGE_RARECACHE_SCHEMA,
    CBR1_HEADER_SIZE,
    CacheBridgeSpec,
    DenseRidgeBaselineMapper,
    HeadLocalFusedFitMapper,
    RaReCacheConfig,
    RaReCacheSelector,
    apply_rope_numpy,
    calibrate_attn_repair_scales_numpy,
    compute_spearman_rho_numpy,
    compute_topk_jaccard_numpy,
    compute_topk_kendall_disagreement_numpy,
    match_source_to_target_heads_numpy,
    parse_cbr1_tlv,
    proportional_layer_map,
    serialize_cbr1_tlv,
    unrotate_rope_numpy,
)


def test_zero_torch_import_purity() -> None:
    """Importing kvhawk.cachebridge_rarecache MUST NOT import torch or triton."""
    code = (
        "import sys; import kvhawk; import kvhawk.cachebridge_rarecache as cb; "
        "assert 'torch' not in sys.modules, 'torch was imported!'; "
        "assert 'triton' not in sys.modules, 'triton was imported!'; "
        "assert cb.CACHEBRIDGE_RARECACHE_SCHEMA == 'kvhawk.cachebridge_rarecache/v1'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(SRC_DIR), "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ZERO_TORCH_OK failed: {proc.stderr}"


def test_pre_rope_unrotation_exact_inverse() -> None:
    rng = np.random.default_rng(42)
    t_len, n_heads, head_dim = 64, 8, 128
    pos = np.arange(t_len, dtype=np.int64)
    k_pre = rng.normal(size=(t_len, n_heads, head_dim)).astype(np.float32)

    k_rot = apply_rope_numpy(k_pre, pos, rope_theta=1_000_000.0)
    # Non-zero positions must actually change under RoPE
    assert float(np.max(np.abs(k_rot[1:] - k_pre[1:]))) > 0.1
    k_rec = unrotate_rope_numpy(k_rot, pos, rope_theta=1_000_000.0)
    assert np.allclose(k_rec, k_pre, atol=1e-5, rtol=1e-5)

    # 4D [B, H, T, D] shape invariance
    k4 = rng.normal(size=(2, n_heads, t_len, head_dim)).astype(np.float32)
    k4_rec = unrotate_rope_numpy(apply_rope_numpy(k4, pos), pos)
    assert np.allclose(k4_rec, k4, atol=1e-5, rtol=1e-5)


def test_head_local_vram_and_param_reduction_vs_dense() -> None:
    # Qwen3-0.6B -> Qwen3-8B (13.65x parameter gap, H_kv=8, d_h=128)
    spec = CacheBridgeSpec(
        src_model_id="Qwen/Qwen3-0.6B",
        dst_model_id="Qwen/Qwen3-8B",
        src_num_layers=28,
        dst_num_layers=36,
        src_num_kv_heads=8,
        dst_num_kv_heads=8,
        src_head_dim=128,
        dst_head_dim=128,
        k_src_layers=1,
        param_gap_ratio=13.65,
    )
    ratio_1to1 = spec.vram_reduction_ratio(dense_k_src_layers=1)
    # 8 heads -> ~8x reduction (slightly below 8.0 due to bias + attn_repair scalars)
    assert 7.90 <= ratio_1to1 <= 8.01, f"Unexpected 1-to-1 VRAM cut: {ratio_1to1}"

    # vs Play 2 multi-layer dense (k_src=6): > 47x VRAM cut
    ratio_play2 = spec.vram_reduction_ratio(dense_k_src_layers=6)
    assert ratio_play2 > 47.0

    # Verify byte footprint math
    assert spec.head_local_vram_bytes(dtype_bytes=2) < 20_000_000  # ~19.0 MB BF16 for 36 layers
    assert spec.dense_baseline_vram_bytes(dtype_bytes=2, dense_k_src_layers=1) > 150_000_000  # ~151 MB


def test_head_alignment_fused_fit_and_attn_repair() -> None:
    rng = np.random.default_rng(7)
    t_len, n_heads, d_h = 320, 8, 32
    spec = CacheBridgeSpec(
        src_num_layers=4,
        dst_num_layers=4,
        src_num_kv_heads=n_heads,
        dst_num_kv_heads=n_heads,
        src_head_dim=d_h,
        dst_head_dim=d_h,
        k_src_layers=1,
    )
    src_k = [rng.normal(size=(t_len, n_heads, d_h)).astype(np.float32) for _ in range(4)]
    src_v = [rng.normal(size=(t_len, n_heads, d_h)).astype(np.float32) for _ in range(4)]

    # Plant a non-trivial head permutation + head-local linear map + noise (to trigger ridge shrinkage)
    perm = np.array([5, 2, 7, 0, 4, 1, 6, 3], dtype=np.int64)
    w_true_k = rng.normal(scale=0.25, size=(n_heads, d_h, d_h)).astype(np.float32)
    w_true_v = rng.normal(scale=0.25, size=(n_heads, d_h, d_h)).astype(np.float32)
    b_true_k = rng.normal(scale=0.1, size=(n_heads, d_h)).astype(np.float32)

    dst_k = np.einsum("thi,hio->tho", src_k[2][:, perm, :], w_true_k) + b_true_k[None, :, :]
    dst_k = (dst_k + 0.15 * rng.normal(size=dst_k.shape)).astype(np.float32)
    dst_v = np.einsum("thi,hio->tho", src_v[2][:, perm, :], w_true_v)
    dst_v = (dst_v + 0.15 * rng.normal(size=dst_v.shape)).astype(np.float32)

    aligned, cka_mat = match_source_to_target_heads_numpy(src_k[2], dst_k)
    assert cka_mat.shape == (n_heads, n_heads)
    assert np.array_equal(aligned, perm), f"Expected perm {perm}, got {aligned}"

    mapper = HeadLocalFusedFitMapper(spec)
    block = mapper.fit_layer_numpy(
        2, src_k, src_v, dst_k, dst_v, src_layer_indices=np.array([2], dtype=np.int64)
    )
    assert block.val_cos_k > 0.95
    assert block.val_cos_v > 0.95
    assert np.all(block.alpha_k >= 1.0)
    assert np.all(block.alpha_k <= spec.attn_repair_max_scale)

    # Attn-Repair should restore RMS closer to ground truth than unrepaired ridge
    k_raw, _ = mapper.project_layer_numpy(2, src_k, src_v, apply_attn_repair=False)
    k_rep, _ = mapper.project_layer_numpy(2, src_k, src_v, apply_attn_repair=True)
    rms_true = float(np.sqrt(np.mean(dst_k ** 2)))
    rms_raw = float(np.sqrt(np.mean(k_raw ** 2)))
    rms_rep = float(np.sqrt(np.mean(k_rep ** 2)))
    assert abs(rms_rep - rms_true) <= abs(rms_raw - rms_true) + 1e-4

    # 3-bit .kvimage roundtrip stays finite and high-cosine
    k_3b, v_3b = mapper.project_layer_numpy(2, src_k, src_v, apply_attn_repair=True, quantize_3bit=True)
    assert k_3b.shape == dst_k.shape
    assert v_3b.shape == dst_v.shape
    assert np.isfinite(k_3b).all() and np.isfinite(v_3b).all()

    # Exact fitted VRAM cut vs DenseRidgeBaselineMapper on the same layer
    dense = DenseRidgeBaselineMapper(spec)
    dense.fit_layer_numpy(2, src_k, src_v, dst_k, dst_v, src_layer_indices=np.array([2], dtype=np.int64))
    assert mapper.memory_footprint_bytes() * 7.5 < dense.memory_footprint_bytes()


def test_cbr1_tlv_roundtrip_and_crc_rejection() -> None:
    spec = CacheBridgeSpec(src_num_layers=28, dst_num_layers=36, src_num_kv_heads=8, dst_num_kv_heads=8)
    lmap = proportional_layer_map(spec.src_num_layers, spec.dst_num_layers, spec.k_src_layers)
    hmap = np.tile(np.arange(spec.dst_num_kv_heads, dtype=np.uint16), (spec.dst_num_layers, 1))
    recomp = np.array([0, 1, 2, 3, 128, 129, 130, 511], dtype=np.uint32)

    blob = serialize_cbr1_tlv(spec, lmap, hmap, seq_len=512, recompute_indices=recomp)
    assert len(blob) > CBR1_HEADER_SIZE
    hdr = parse_cbr1_tlv(blob)
    assert hdr.src_layers == 28
    assert hdr.dst_layers == 36
    assert hdr.seq_len == 512
    assert hdr.n_recompute == len(recomp)
    assert np.array_equal(hdr.src_layer_map, lmap.astype(np.uint16))
    assert np.array_equal(hdr.head_alignment, hmap)
    assert hdr.recompute_indices is not None
    assert np.array_equal(hdr.recompute_indices, recomp)

    # Flip one payload byte -> CRC must reject
    corrupted = bytearray(blob)
    corrupted[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        parse_cbr1_tlv(bytes(corrupted))


def test_rarecache_selector_invariants_and_blindspot_capture() -> None:
    rng = np.random.default_rng(99)
    seq_len = 512
    draft = rng.uniform(0.01, 0.05, size=(seq_len,)).astype(np.float32)
    target = draft.copy()

    # Plant two critical "blind-spot" needle positions where target strongly attends but 0.6B draft misses
    needle_a, needle_b = 140, 320
    target[needle_a] = 5.0
    target[needle_b] = 4.5
    draft[needle_a] = 0.001
    draft[needle_b] = 0.001

    cfg = RaReCacheConfig(
        recompute_ratio=0.20,
        sink_tokens=8,
        local_tail_tokens=32,
        span_dilation_radius=6,
    )
    selector = RaReCacheSelector(cfg)
    sel = selector.select(draft, target)

    # Strict budget & monotonicity invariants
    assert sel.selected_indices.size <= sel.budget_tokens
    assert sel.budget_tokens == int(np.ceil(0.20 * seq_len))
    assert np.all(np.diff(sel.selected_indices) > 0)
    assert 0.0 < sel.recompute_fraction <= 0.21

    # Sinks and local tail must be protected
    sel_set = set(sel.selected_indices.tolist())
    for i in range(8):
        assert i in sel_set
    for i in range(seq_len - 32, seq_len):
        assert i in sel_set

    # Both blind-spot needles AND their immediate syntactic neighborhood must be captured
    assert needle_a in sel_set
    assert needle_b in sel_set
    assert (needle_a - 1) in sel_set and (needle_a + 1) in sel_set
    assert (needle_b - 1) in sel_set and (needle_b + 1) in sel_set

    # Diagnostics sanity: identical scores => Spearman=1.0, Jaccard=1.0, Kendall disagreement=0.0
    assert compute_spearman_rho_numpy(target, target) == pytest.approx(1.0, abs=1e-6)
    assert compute_topk_jaccard_numpy(target, target, top_k=32) == pytest.approx(1.0, abs=1e-6)
    assert compute_topk_kendall_disagreement_numpy(target, target, top_k=32) == pytest.approx(0.0, abs=1e-6)

    # Reversed scores => Spearman=-1.0, Kendall disagreement=1.0
    rev = -target
    assert compute_spearman_rho_numpy(target, rev) == pytest.approx(-1.0, abs=1e-6)
    assert compute_topk_kendall_disagreement_numpy(target, rev, top_k=32) == pytest.approx(1.0, abs=1e-6)
