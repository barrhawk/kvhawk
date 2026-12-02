"""Zero-PyTorch CPU unit tests for KVHawk v1.1.0 Play 3 — Multimodal `.kvimage` Cartridges."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from kvhawk.multimodal_kvimage import (
    KVMM_MAGIC,
    KVMM_PREFIX_SIZE,
    KVMM_VERSION,
    QWEN25_VL_7B_HEAD_DIM,
    QWEN25_VL_7B_KV_HEADS,
    QWEN25_VL_7B_LAYERS,
    MultimodalBlockJackError,
    MultimodalBlockJackGuard,
    MultimodalKVImageStore,
    apply_mrope_np,
    build_visual_mrope_deltas,
    compute_kv_byte_accounting,
    compute_mrope_cos_sin_np,
    dequantize_3bit_kv_np,
    mint_multimodal_cartridge,
    pack_3bit_indices,
    page_in_multimodal_cartridge,
    parse_kvmm_header,
    quantize_3bit_kv_np,
    relocate_mrope_positions,
    sha256_bytes,
    unpack_3bit_indices,
    unpack_multimodal_cartridge,
    verify_spatial_grid_invariance,
)


def test_zero_torch_import_purity() -> None:
    """`kvhawk.multimodal_kvimage` must NEVER import torch/triton/transformers."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert "transformers" not in sys.modules


def test_3bit_packing_roundtrip_and_byte_accounting() -> None:
    rng = np.random.default_rng(42)
    idx = rng.integers(0, 8, size=(2, 4, 17, 128), dtype=np.uint8)
    packed = pack_3bit_indices(idx)
    assert packed.shape == (2, 4, 17, 48)
    unpacked = unpack_3bit_indices(packed, 128)
    np.testing.assert_array_equal(unpacked, idx)

    acct = compute_kv_byte_accounting(
        n_layers=QWEN25_VL_7B_LAYERS,
        n_kv_heads=QWEN25_VL_7B_KV_HEADS,
        head_dim=QWEN25_VL_7B_HEAD_DIM,
        n_tokens=256,
    )
    assert acct["bf16_bytes_per_token"] == 57_344
    assert acct["packed_bytes_per_token"] == 11_200
    assert abs(acct["compression_ratio"] - 5.12) < 1e-6


def test_k_bias_centering_reduces_3bit_quantization_error() -> None:
    """Simulates Qwen2.5-VL `k_proj.bias` outlier channels: centering cuts MSE by >20x."""
    rng = np.random.default_rng(7)
    k_centered = rng.standard_normal((2, 4, 64, 128)).astype(np.float32)
    k_bias = np.zeros((2, 4, 1, 128), dtype=np.float32)
    # Inject Qwen2.5-style large DC bias in outlier channels
    k_bias[..., :8] = 35.0
    k_bias[..., 8:16] = -28.0
    k_pre = k_centered + k_bias

    # Uncentered 3-bit quantization
    p_un, s_un = quantize_3bit_kv_np(k_pre, bias=None)
    hat_un = dequantize_3bit_kv_np(p_un, s_un, 128, bias=None)
    mse_un = float(np.mean((k_pre - hat_un) ** 2))

    # Centered 3-bit quantization (KVHawk Arm C)
    p_c, s_c = quantize_3bit_kv_np(k_pre, bias=k_bias)
    hat_c = dequantize_3bit_kv_np(p_c, s_c, 128, bias=k_bias)
    mse_c = float(np.mean((k_pre - hat_c) ** 2))

    assert mse_c < mse_un / 20.0, f"Expected >20x MSE win from bias centering: {mse_c:.5f} vs {mse_un:.5f}"


def test_decoupled_3d_mrope_geometry_and_shift_equivariance() -> None:
    delta, span = build_visual_mrope_deltas(1, 14, 14, include_vision_delimiters=True)
    assert delta.shape == (3, 198)  # 1 start + 196 patches + 1 end
    assert span == 16
    assert tuple(delta[:, 0]) == (0, 0, 0)
    assert tuple(delta[:, 1]) == (1, 1, 1)
    assert tuple(delta[:, 196]) == (1, 14, 14)
    assert tuple(delta[:, 197]) == (15, 15, 15)

    t_offset = 1024
    relocated = relocate_mrope_positions(delta, t_offset)
    assert verify_spatial_grid_invariance(delta, relocated) is True
    assert tuple(relocated[:, 0]) == (1024, 1024, 1024)
    assert tuple(relocated[:, 196]) == (1025, 1038, 1038)
    assert tuple(relocated[:, 197]) == (1039, 1039, 1039)

    # Verify M-RoPE group composition: M_RoPE(M_RoPE(k, delta), t_offset) == M_RoPE(k, delta + t_offset)
    rng = np.random.default_rng(123)
    k_pre = rng.standard_normal((1, 4, 198, 128)).astype(np.float32)

    cos_0, sin_0 = compute_mrope_cos_sin_np(delta)
    k_at_0 = apply_mrope_np(k_pre, cos_0[None, None], sin_0[None, None])

    shift_pos = np.full((3, 198), t_offset, dtype=np.int64)
    cos_shift, sin_shift = compute_mrope_cos_sin_np(shift_pos)
    k_shifted = apply_mrope_np(k_at_0, cos_shift[None, None], sin_shift[None, None])

    cos_direct, sin_direct = compute_mrope_cos_sin_np(relocated)
    k_direct = apply_mrope_np(k_pre, cos_direct[None, None], sin_direct[None, None])

    max_err = float(np.max(np.abs(k_shifted - k_direct)))
    assert max_err < 1e-4, f"M-RoPE composition drift too large: {max_err}"


def test_kvmm_binary_roundtrip_and_blockjack_100pct_tamper_catch(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_layers, n_kv_heads, head_dim = 4, 4, 128
    t_grid, h_grid, w_grid = 1, 6, 8
    delta, span = build_visual_mrope_deltas(t_grid, h_grid, w_grid, include_vision_delimiters=True)
    n_vis = delta.shape[1]  # 50

    k_bias = rng.standard_normal((n_layers, n_kv_heads, 1, head_dim)).astype(np.float32) * 15.0
    v_bias = rng.standard_normal((n_layers, n_kv_heads, 1, head_dim)).astype(np.float32) * 0.5
    k_pre = rng.standard_normal((n_layers, n_kv_heads, n_vis, head_dim)).astype(np.float32) + k_bias
    v_raw = rng.standard_normal((n_layers, n_kv_heads, n_vis, head_dim)).astype(np.float32) + v_bias

    img_bytes = b"PNG_FAKE_SCREENSHOT_0xCAFEBABE"
    model_sha = sha256_bytes(b"Qwen/Qwen2.5-VL-7B-Instruct:v1")
    guard = MultimodalBlockJackGuard("tenant-alpha", tenant_key=b"K" * 32)

    cart = mint_multimodal_cartridge(
        cartridge_id="screen_00",
        image_bytes=img_bytes,
        model_weight_sha=model_sha,
        k_pre=k_pre,
        v_raw=v_raw,
        t_grid=t_grid,
        h_grid=h_grid,
        w_grid=w_grid,
        guard=guard,
        k_biases=k_bias,
        v_biases=v_bias,
    )
    assert cart.header.magic == KVMM_MAGIC
    assert cart.header.version == KVMM_VERSION
    assert cart.header.mrope_span == span
    assert cart.header.compression_ratio > 5.0

    # Save & reload from disk
    out_file = cart.save(tmp_path / "screen_00.kvimage")
    raw_blob = out_file.read_bytes()
    assert raw_blob[:4] == b"KVMM"
    hdr, payload_off, payload_len = parse_kvmm_header(raw_blob)
    assert hdr.cartridge_id == "screen_00"
    assert hdr.t_grid == 1 and hdr.h_grid == 6 and hdr.w_grid == 8
    assert payload_off > KVMM_PREFIX_SIZE and payload_len == cart.header.payload_bytes

    restored = unpack_multimodal_cartridge(raw_blob, guard=guard, expected_model_weight_sha=model_sha)
    assert restored.header.blockjack_mac == cart.header.blockjack_mac

    # Page in at t_offset = 512 and verify cosine similarity vs exact BF16 M-RoPE
    paged = page_in_multimodal_cartridge(
        restored,
        t_offset=512,
        guard=guard,
        expected_model_weight_sha=model_sha,
        k_biases=k_bias,
        v_biases=v_bias,
    )
    assert paged.vision_encode_ms == 0.0
    assert paged.spatial_invariance_ok is True
    assert paged.next_text_pos == 512 + span

    cos_ref, sin_ref = compute_mrope_cos_sin_np(relocate_mrope_positions(delta, 512))
    k_ref = apply_mrope_np(k_pre, cos_ref[None, None], sin_ref[None, None])
    cos_sim = float(
        np.sum(paged.k_roped * k_ref)
        / (np.linalg.norm(paged.k_roped) * np.linalg.norm(k_ref) + 1e-12)
    )
    assert cos_sim > 0.99, f"Expected high cosine similarity with bias-centered 3-bit Pre-M-RoPE, got {cos_sim:.4f}"

    # --- 100% BlockJack BLAKE2b-256 Tamper Matrix ---
    # 1. Single-bit flip in 3-bit KV payload
    tampered_payload = bytearray(raw_blob)
    tampered_payload[-17] ^= 0x01
    with pytest.raises(MultimodalBlockJackError):
        unpack_multimodal_cartridge(bytes(tampered_payload), guard=guard, expected_model_weight_sha=model_sha)

    # 2. Single-bit flip in delta_pos_3d coordinates
    tampered_coords = bytearray(raw_blob)
    tampered_coords[payload_off + 2] ^= 0x04
    with pytest.raises(MultimodalBlockJackError):
        unpack_multimodal_cartridge(bytes(tampered_coords), guard=guard, expected_model_weight_sha=model_sha)

    # 3. Header grid tamper (change h_grid from 6 -> 7 in prefix)
    tampered_hdr = bytearray(raw_blob)
    # h_grid is at byte offset: 4 + 2*6 + 4 + 2 = 22
    struct.pack_into("<H", tampered_hdr, 22, 7)
    with pytest.raises(MultimodalBlockJackError):
        unpack_multimodal_cartridge(bytes(tampered_hdr), guard=guard, expected_model_weight_sha=model_sha)

    # 4. Wrong model_weight_sha
    with pytest.raises(MultimodalBlockJackError):
        unpack_multimodal_cartridge(raw_blob, guard=guard, expected_model_weight_sha="0" * 64)

    # 5. Cross-tenant key mismatch
    other_guard = MultimodalBlockJackGuard("tenant-beta", tenant_key=b"Z" * 32)
    with pytest.raises(MultimodalBlockJackError):
        unpack_multimodal_cartridge(raw_blob, guard=other_guard, expected_model_weight_sha=model_sha)


def test_store_content_addressed_reload_and_zero_code_kv_invalidation() -> None:
    rng = np.random.default_rng(11)
    model_sha = sha256_bytes(b"Qwen2.5-VL-7B-Instruct")
    guard = MultimodalBlockJackGuard("tenant-prod", tenant_key=b"S" * 32)
    store = MultimodalKVImageStore(model_weight_sha=model_sha, guard=guard)

    # Mount 3 repo code blocks
    store.mount_code_block("cow_fork_kv.py", "COW_MAGIC = 0x1111", n_tokens=320)
    store.mount_code_block("multimodal_kvimage.py", "KVMM_MAGIC = b'KVMM'", n_tokens=480)
    store.mount_code_block("kv_block_guard.py", "BLOCKJACK = True", n_tokens=200)
    assert store.total_code_tokens() == 1000

    # Mint & store 2 visual cartridges
    imgs = [b"SCREENSHOT_DASHBOARD_A", b"SCREENSHOT_TERMINAL_B"]
    for i, img in enumerate(imgs):
        delta, _ = build_visual_mrope_deltas(1, 4, 4, include_vision_delimiters=True)
        n_vis = delta.shape[1]
        cart = mint_multimodal_cartridge(
            cartridge_id=f"img_{i}",
            image_bytes=img,
            model_weight_sha=model_sha,
            k_pre=rng.standard_normal((2, 4, n_vis, 128)).astype(np.float32),
            v_raw=rng.standard_normal((2, 4, n_vis, 128)).astype(np.float32),
            t_grid=1,
            h_grid=4,
            w_grid=4,
            guard=guard,
        )
        store.put_visual_cartridge(cart)

    # Swap screenshots back and forth -> 0.00 ms ViT encode & 0 code-KV invalidation!
    r0 = store.swap_and_page_in_visual(imgs[0])
    assert r0.vision_encode_ms == 0.0
    assert r0.t_offset == 1000
    r1 = store.swap_and_page_in_visual(imgs[1])
    assert r1.vision_encode_ms == 0.0
    assert r1.t_offset == 1000
    assert store.code_kv_invalidations_on_visual_swap == 0

    # Mutate a code block (grows by +150 tokens) -> reload screenshot at new t_offset=1150 with 0 ViT re-encode!
    store.mount_code_block("cow_fork_kv.py", "COW_MAGIC = 0x2222 # edited", n_tokens=470)
    assert store.total_code_tokens() == 1150
    r0_after_edit = store.swap_and_page_in_visual(imgs[0])
    assert r0_after_edit.vision_encode_ms == 0.0
    assert r0_after_edit.t_offset == 1150
    assert r0_after_edit.spatial_invariance_ok is True
    assert store.visual_cache_hits == 3
    assert store.vision_encoder_skips == 3
    assert store.code_kv_invalidations_on_visual_swap == 0
    assert store.visual_reencodes_on_code_edit == 0
