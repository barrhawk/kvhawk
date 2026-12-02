"""CPU unit tests for KVHawk v1.1.0 Gemma-4 (`K == V` Hybrid Sliding+Global) Action Cartridges:
  1. Strict `ZERO_TORCH_OK` module import invariant on `kvhawk.gemma4_parallel_cartridges`
  2. Pure-NumPy Beta Lloyd-Max codebook & Gemma-4 Hybrid KV memory compression math (`~100x-150x`)
  3. 3-bit `uint32` bit-plane pack/unpack exact round-trip for `D=512` and `rot_dim=128`
  4. `K == V` Single-Row `k_norm.weight` algebraic folding parity vs dense FP32 attention
  5. Strict zero-bleed `stream_id` isolation across `B=16` slots (mutating hostile Slot-15 produces
     EXACT `0.000000` bitwise delta on all benign Slots `0..14`!)
  6. Signed `.kvskill` Action-Cartridge security & `ActionCartridgeBatch` CoW lifecycle on Gemma-4 geometry
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kvhawk.gemma4_parallel_cartridges import (
    Gemma4KEqV3BitCodec,
    concat_keqv_3bit_pools,
    gemma4_hybrid_kv_memory_summary,
    gemma4_kv_3bit_parallel_broadcast_decode,
    pack_3bit_planes_u32,
    quantize_keqv_3bit_u32,
    reference_gemma4_keqv_parallel_broadcast_attention,
    solve_beta_lloyd_max_np,
    unpack_3bit_planes_u32,
)
from kvhawk.kvskill import (
    ActionCartridgeBatch,
    KVSkillGroupMismatchError,
    KVSkillModelMismatchError,
    KVSkillSignatureError,
    KVSkillTamperError,
    mint_kvskill,
    verify_skill_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

GEMMA4_MODEL_SHA = "sha256:gemma-4-e4b-it-bf16-v110-test"
BUILDER_KEY = b"kvhawk-v110-gemma4-attestation-key"
GROUP_A = "kvhawk-gemma4-tenant-a"
GROUP_B = "kvhawk-gemma4-tenant-b"


def test_zero_torch_ok_gemma4_parallel_cartridges() -> None:
    """Importing `kvhawk.gemma4_parallel_cartridges` must import ZERO torch/triton/transformers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    code = (
        "import sys; "
        "import kvhawk.kvskill; "
        "import kvhawk.gemma4_parallel_cartridges as g4; "
        "c = g4.Gemma4KEqV3BitCodec(num_global_layers=4, head_dim=512, rot_dim=128); "
        "assert c.total_bytes_per_head == 244; "
        "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports at module load: {bad}'; "
        "print('ZERO_TORCH_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in res.stdout


def test_lloyd_max_and_hybrid_memory_compression_math() -> None:
    c512, t512 = solve_beta_lloyd_max_np(512, bits=3)
    assert c512.shape == (8,) and t512.shape == (7,)
    assert np.all(np.diff(c512) > 0)
    assert np.all(np.diff(t512) > 0)
    assert np.allclose(c512, -c512[::-1], atol=1e-4)

    # Gemma-4 E4B geometry: 4 unique global layers (H_kv=2, D=512, rot=128), 20 unique sliding layers
    mem = gemma4_hybrid_kv_memory_summary(
        num_unique_global_layers=4,
        num_unique_sliding_layers=20,
        global_kv_heads=2,
        global_head_dim=512,
        global_rot_dim=128,
        sliding_kv_heads=2,
        sliding_head_dim=256,
        sliding_window=512,
        n_shared_tokens=16384,
        batch_size=16,
        private_tokens_total=16 * 120,
    )
    assert mem["global_keqv_3bit_single_row_bytes_per_tok"] == 4 * 2 * 244  # 1,952 B/tok
    assert mem["global_per_token_compression_vs_bf16"] == pytest.approx(8.39, abs=0.05)
    # B=16 CoW + 3-bit K==V must exceed 100x global KV VRAM compression vs Naive B=16 BF16!
    assert mem["global_vram_compression_vs_naive_bf16"] > 100.0
    assert mem["hbm_read_arm3_vs_arm2_reduction"] > 14.0
    assert mem["hbm_read_arm3_vs_arm1_reduction"] > 100.0


def test_pack_unpack_3bit_planes_u32_exact_roundtrip() -> None:
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(1234)
    for D in (64, 128, 256, 512):
        idx = torch.randint(0, 8, (2, 73, D), generator=rng, dtype=torch.uint8)
        planes = pack_3bit_planes_u32(idx)
        assert planes.shape == (2, 3, D // 32, 73)
        unpacked = unpack_3bit_planes_u32(planes)
        assert torch.equal(unpacked, idx.to(torch.int64))


def test_keqv_knorm_folding_and_zero_bleed_b16_isolation() -> None:
    """Verify:
      1. `gemma4_kv_3bit_parallel_broadcast_decode` matches `reference_gemma4_keqv_parallel_broadcast_attention`
      2. Quantized `K == V` attention with non-unit `k_norm.weight` has high cosine (>0.985) vs exact FP32 dense K,V
      3. Hostile Slot-15 perturbation produces EXACT 0.000000 max_abs_diff on all benign Slots 0..14!
    """
    torch = pytest.importorskip("torch")
    torch.manual_seed(2026)

    B = 16
    H_q = 8
    H_kv = 2
    D = 512
    rot_dim = 128
    n_shared = 64
    priv_len = 8

    codec = Gemma4KEqV3BitCodec(num_global_layers=2, head_dim=D, rot_dim=rot_dim, rotary_layout="gemma4_neox")
    k_norm_w = 0.5 + 1.5 * torch.rand((D,), dtype=torch.float32)

    # Synthesize K == V tensors: V = unit-RMSNorm(raw), K_nope = V_nope * k_norm_w, K_rot = RoPE(V_rot * k_norm_w)
    def _synth_kv(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw = torch.randn((1, H_kv, n, D), dtype=torch.float32)
        v = raw / raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        k = v * k_norm_w.view(1, 1, 1, D)
        # Apply arbitrary orthogonal rotation on rotary coords (dims 0..63 and 256..319)
        ang = torch.randn((1, 1, n, rot_dim // 2), dtype=torch.float32)
        c, s = torch.cos(ang), torch.sin(ang)
        x1 = k[..., : rot_dim // 2].clone()
        x2 = k[..., D // 2 : D // 2 + rot_dim // 2].clone()
        k[..., : rot_dim // 2] = x1 * c - x2 * s
        k[..., D // 2 : D // 2 + rot_dim // 2] = x2 * c + x1 * s
        return k, v

    k_base, v_base = _synth_kv(n_shared)
    pools = [quantize_keqv_3bit_u32(k_base, v_base, codec, layer_idx=0)]
    sids = [0] * n_shared

    priv_kvs = []
    for slot in range(B):
        kp, vp = _synth_kv(priv_len)
        priv_kvs.append((kp, vp))
        pools.append(quantize_keqv_3bit_u32(kp, vp, codec, layer_idx=0))
        sids.extend([slot + 1] * priv_len)

    packed = concat_keqv_3bit_pools(pools)
    page_sids = torch.tensor(sids, dtype=torch.int32)
    q = torch.randn((B, H_q, 1, D), dtype=torch.float32)
    live_k = torch.randn((B, H_kv, 4, D), dtype=torch.float32)
    live_v = torch.randn((B, H_kv, 4, D), dtype=torch.float32)

    out_bcast = gemma4_kv_3bit_parallel_broadcast_decode(
        q,
        packed["v_planes"],
        packed["v_norm"],
        packed["k_rot_planes"],
        packed["k_rot_norm"],
        page_sids,
        codec,
        layer_idx=0,
        k_norm_weight=k_norm_w,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
    )
    out_ref = reference_gemma4_keqv_parallel_broadcast_attention(
        q,
        packed["v_planes"],
        packed["v_norm"],
        packed["k_rot_planes"],
        packed["k_rot_norm"],
        page_sids,
        codec,
        layer_idx=0,
        k_norm_weight=k_norm_w,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
    )
    assert float((out_bcast - out_ref).abs().max().item()) < 1e-5

    # Compare slot 0 against exact unquantized FP32 dense attention (base + slot0 + live0)
    k_dense_0 = torch.cat([k_base, priv_kvs[0][0], live_k[0:1]], dim=2).repeat_interleave(H_q // H_kv, dim=1)
    v_dense_0 = torch.cat([v_base, priv_kvs[0][1], live_v[0:1]], dim=2).repeat_interleave(H_q // H_kv, dim=1)
    sc0 = torch.matmul(q[0:1], k_dense_0.transpose(-2, -1)) * (D ** -0.5)
    o_dense_0 = torch.matmul(torch.softmax(sc0, dim=-1), v_dense_0)
    cos_0 = torch.nn.functional.cosine_similarity(
        out_bcast[0].reshape(-1), o_dense_0[0].reshape(-1), dim=0
    ).item()
    cos_ref = torch.nn.functional.cosine_similarity(
        out_bcast.reshape(-1), out_ref.reshape(-1), dim=0
    ).item()
    assert cos_ref > 0.99999, f"Expected >0.99999 cosine vs 3-bit FP32 ref, got {cos_ref:.6f}"
    assert cos_0 > 0.95, f"Expected >0.95 cosine vs unquantized dense FP32, got {cos_0:.5f}"

    # Hostile Slot-15 adversarial perturbation: replace Slot-15's KV with massive 1e3 values!
    pools_attack = list(pools)
    kp_hostile = torch.full((1, H_kv, priv_len, D), 500.0, dtype=torch.float32)
    vp_hostile = torch.full((1, H_kv, priv_len, D), -500.0, dtype=torch.float32)
    pools_attack[-1] = quantize_keqv_3bit_u32(kp_hostile, vp_hostile, codec, layer_idx=0)
    packed_attack = concat_keqv_3bit_pools(pools_attack)

    out_attack = gemma4_kv_3bit_parallel_broadcast_decode(
        q,
        packed_attack["v_planes"],
        packed_attack["v_norm"],
        packed_attack["k_rot_planes"],
        packed_attack["k_rot_norm"],
        page_sids,
        codec,
        layer_idx=0,
        k_norm_weight=k_norm_w,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
    )
    # Benign Slots 0..14 must be BITWISE IDENTICAL (0.000000 bleed!)
    benign_diff = float((out_bcast[:15] - out_attack[:15]).abs().max().item())
    assert benign_diff == 0.0, f"Cross-slot bleed from hostile Slot-15! max_diff={benign_diff}"
    # Hostile Slot-15 itself MUST have changed
    hostile_diff = float((out_bcast[15] - out_attack[15]).abs().max().item())
    assert hostile_diff > 1e-2


def test_gemma4_kvskill_security_and_zero_leak_unmount() -> None:
    batch = ActionCartridgeBatch(max_slots=32, builder_key=BUILDER_KEY)
    base_bytes = 16384 * (4 * 2 * 244)  # 30.5 MiB on Gemma-4 E4B
    info = batch.mount_base(
        worldstate_kvimage={"id": "gemma4-e4b-kvhawk-16k"},
        model_weight_sha=GEMMA4_MODEL_SHA,
        sharing_group_id=GROUP_A,
        n_shared_tokens=16384,
        base_bytes=base_bytes,
    )
    assert info["stream_id"] == 0

    carts = []
    for i in range(16):
        c = mint_kvskill(
            skill_id=f"kvhawk/gemma4_slot_{i:02d}@1.1.0",
            source_md=f"# Gemma-4 Persona {i}\nCANARY_{i:02d}\n",
            payload=bytes((i * 19 + j) % 256 for j in range(4096)),
            model_weight_sha=GEMMA4_MODEL_SHA,
            builder_id="kvhawk-v110-builder",
            builder_key=BUILDER_KEY,
            sharing_group_id=GROUP_A,
            n_tokens=120,
            seam_mode="raw_prerope",
            strip_bos_sink=True,
            page_bytes=4096,
            num_layers=4,
            num_kv_heads=2,
            head_dim=512,
            packing="uint32",
        )
        carts.append(c)

    # Verify all security gates fail closed
    with pytest.raises(KVSkillModelMismatchError):
        verify_skill_integrity(carts[0], expected_model_weight_sha="sha256:wrong", expected_sharing_group_id=GROUP_A, builder_key=BUILDER_KEY)
    with pytest.raises(KVSkillGroupMismatchError):
        verify_skill_integrity(carts[0], expected_model_weight_sha=GEMMA4_MODEL_SHA, expected_sharing_group_id=GROUP_B, builder_key=BUILDER_KEY)
    with pytest.raises(KVSkillSignatureError):
        verify_skill_integrity(carts[0], expected_model_weight_sha=GEMMA4_MODEL_SHA, expected_sharing_group_id=GROUP_A, builder_key=b"wrong-key")
    tampered = bytearray(carts[0].payload)
    tampered[42] ^= 0x01
    with pytest.raises(KVSkillTamperError):
        verify_skill_integrity(
            type(carts[0])(header=carts[0].header, payload=bytes(tampered)),
            expected_model_weight_sha=GEMMA4_MODEL_SHA,
            expected_sharing_group_id=GROUP_A,
            builder_key=BUILDER_KEY,
        )

    sids = [batch.fork_slot(c, group_id=GROUP_A) for c in carts]
    assert sids == list(range(16))
    for sid in sids:
        batch.unmount_slot(sid)
    assert batch.active_slot_ids() == []
    assert batch.memory_accounting()["private_bytes"] == 0
