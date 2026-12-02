"""CPU tests for KVHawk v1.0.0 Sprint 1:
  - Signed `.kvskill` Action-Cartridge format & supply-chain/BlockJack verification
  - `ActionCartridgeBatch` CoW lifecycle (`< 50 us` fork, `0.0 MiB` unmount rollback)
  - `ParallelPrompting` (`KVH-204`) single-read `stream_id` broadcast attention parity & zero-bleed
  - Strict `ZERO_TORCH_OK` module import invariant
"""
from __future__ import annotations

import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kvhawk.kvskill import (
    KVSKILL_FORMAT_VERSION,
    KVSKILL_MAGIC,
    ActionCartridgeBatch,
    KVSkillCartridge,
    KVSkillGroupMismatchError,
    KVSkillIntegrityError,
    KVSkillModelMismatchError,
    KVSkillSignatureError,
    KVSkillSlotError,
    KVSkillTamperError,
    compute_source_text_sha256,
    mint_kvskill,
    verify_skill_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

MODEL_SHA = "sha256:qwen25-coder-7b-instruct-bf16-deadbeef"
BUILDER_KEY = b"kvhawk-ci-attestation-key-v1"
GROUP_A = "tenant-alpha-eng"
GROUP_B = "tenant-beta-sec"


def _make_cartridge(
    skill_id: str = "kvhawk/security-auditor@1.0.0",
    source_md: str = "# Security Auditor\nCheck auth boundaries and injection sinks.\n",
    payload: bytes | None = None,
    model_weight_sha: str = MODEL_SHA,
    sharing_group_id: str = GROUP_A,
    seam_mode: str = "raw_prerope",
    n_tokens: int = 256,
    page_bytes: int = 4096,
) -> KVSkillCartridge:
    raw = payload if payload is not None else (os.urandom(8192))
    return mint_kvskill(
        skill_id=skill_id,
        source_md=source_md,
        payload=raw,
        model_weight_sha=model_weight_sha,
        builder_id="kvhawk-builder-01",
        builder_key=BUILDER_KEY,
        sharing_group_id=sharing_group_id,
        n_tokens=n_tokens,
        seam_mode=seam_mode,  # type: ignore[arg-type]
        strip_bos_sink=True,
        page_bytes=page_bytes,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        packing="uint32",
    )


def test_zero_torch_ok_module_imports() -> None:
    """Importing `kvhawk.kvskill` and `kvhawk.triton_dual_kv_attn` must import ZERO torch/triton/transformers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    code = (
        "import sys; "
        "import kvhawk.kvskill; "
        "import kvhawk.triton_dual_kv_attn; "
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


def test_kvskill_wire_roundtrip_and_deterministic_source_hash(tmp_path: Path) -> None:
    src_lf = "# Bug Hunter\nInspect lock ordering.\n"
    src_crlf = "# Bug Hunter\r\nInspect lock ordering.\r\n"
    assert compute_source_text_sha256(src_lf) == compute_source_text_sha256(src_crlf)

    cart = _make_cartridge(
        skill_id="kvhawk/bug-hunter@1.0.0",
        source_md=src_lf,
        payload=bytes(range(256)) * 40,
        seam_mode="sempic_distilled",
    )
    raw = cart.to_bytes()
    assert raw[:4] == KVSKILL_MAGIC
    assert cart.header.format_version == KVSKILL_FORMAT_VERSION
    assert cart.header.strip_bos_sink is True
    assert len(cart.header.block_macs) == 3  # 10240 bytes / 4096 = 3 pages

    loaded_mem = KVSkillCartridge.from_bytes(raw)
    assert loaded_mem.header == cart.header
    assert loaded_mem.payload == cart.payload

    out_file = cart.save(tmp_path / "bug_hunter.kvskill")
    loaded_disk = KVSkillCartridge.load(
        out_file,
        expected_model_weight_sha=MODEL_SHA,
        expected_sharing_group_id=GROUP_A,
        builder_key=BUILDER_KEY,
    )
    assert loaded_disk.header.skill_id == "kvhawk/bug-hunter@1.0.0"
    assert loaded_disk.header.seam_mode == "sempic_distilled"


def test_kvskill_security_rejects_all_tamper_and_mismatch_vectors() -> None:
    payload = bytes((i * 37 + (i >> 8)) % 256 for i in range(12288))  # 3 distinct 4 KiB pages
    cart = _make_cartridge(payload=payload)

    # 1. Clean verify passes
    res = verify_skill_integrity(
        cart,
        expected_model_weight_sha=MODEL_SHA,
        expected_sharing_group_id=GROUP_A,
        builder_key=BUILDER_KEY,
    )
    assert res["ok"] is True
    assert res["pages_checked"] == 3

    # 2. Bad magic rejected
    bad_magic = b"NOPE" + cart.to_bytes()[4:]
    with pytest.raises(KVSkillIntegrityError, match="Bad .kvskill magic"):
        KVSkillCartridge.from_bytes(bad_magic)

    # 3. Cross-model weight SHA rejected
    with pytest.raises(KVSkillModelMismatchError):
        verify_skill_integrity(
            cart,
            expected_model_weight_sha="sha256:llama3-8b-different-model",
            expected_sharing_group_id=GROUP_A,
            builder_key=BUILDER_KEY,
        )

    # 4. Isonomy (KVH-239) sharing_group_id mismatch rejected
    with pytest.raises(KVSkillGroupMismatchError):
        verify_skill_integrity(
            cart,
            expected_model_weight_sha=MODEL_SHA,
            expected_sharing_group_id=GROUP_B,
            builder_key=BUILDER_KEY,
        )

    # 5. Bad HMAC-SHA256 builder attestation rejected
    with pytest.raises(KVSkillSignatureError):
        verify_skill_integrity(
            cart,
            expected_model_weight_sha=MODEL_SHA,
            expected_sharing_group_id=GROUP_A,
            builder_key=b"wrong-builder-key",
        )

    # 6. Single-bit flip in EVERY page caught by BLAKE2b-256 BlockJack MACs
    for page_idx in range(3):
        tampered = bytearray(cart.payload)
        tampered[page_idx * 4096 + 17] ^= 0x01
        bad_cart = KVSkillCartridge(header=cart.header, payload=bytes(tampered))
        with pytest.raises(KVSkillTamperError, match=f"page {page_idx}"):
            verify_skill_integrity(
                bad_cart,
                expected_model_weight_sha=MODEL_SHA,
                expected_sharing_group_id=GROUP_A,
                builder_key=BUILDER_KEY,
            )

    # 7. Page swap attack caught by page-index domain separation
    swapped = cart.payload[4096:8192] + cart.payload[0:4096] + cart.payload[8192:]
    swapped_cart = KVSkillCartridge(header=cart.header, payload=swapped)
    with pytest.raises(KVSkillTamperError):
        verify_skill_integrity(
            swapped_cart,
            expected_model_weight_sha=MODEL_SHA,
            expected_sharing_group_id=GROUP_A,
            builder_key=BUILDER_KEY,
        )


def test_action_cartridge_batch_lifecycle_latency_and_zero_leak() -> None:
    batch = ActionCartridgeBatch(max_slots=32, builder_key=BUILDER_KEY)
    base_bytes_16k = 16384 * 11200  # 175.0 MiB 3-bit on Qwen2.5-Coder-7B
    mount_info = batch.mount_base(
        worldstate_kvimage={"id": "kvhawk-repo-16k"},
        model_weight_sha=MODEL_SHA,
        sharing_group_id=GROUP_A,
        n_shared_tokens=16384,
        base_bytes=base_bytes_16k,
    )
    assert mount_info["stream_id"] == 0
    assert mount_info["base_mib"] == pytest.approx(175.0, rel=1e-4)

    # Pre-mint 16 distinct Action Cartridges (small payload for sub-50 us fork test)
    skills = [
        _make_cartridge(
            skill_id=f"kvhawk/persona-{i:02d}@1.0.0",
            source_md=f"# Persona {i}\nCanary: CANARY-{i:02d}\n",
            payload=bytes([(i + j) % 256 for j in range(4096)]),
            n_tokens=256,
        )
        for i in range(16)
    ]

    # Cross-group and cross-model mounts are rejected before allocating any slot
    wrong_group_skill = _make_cartridge(sharing_group_id=GROUP_B)
    with pytest.raises(KVSkillGroupMismatchError):
        batch.fork_slot(wrong_group_skill, group_id=GROUP_A)
    assert batch.active_slot_ids() == []

    wrong_model_skill = _make_cartridge(model_weight_sha="sha256:other-model")
    with pytest.raises(KVSkillModelMismatchError):
        batch.fork_slot(wrong_model_skill, group_id=GROUP_A)
    assert batch.active_slot_ids() == []

    # Fork B=16 slots and verify latency & stream_id mapping
    slot_ids: list[int] = []
    latencies_us: list[float] = []
    for sk in skills:
        t0 = time.perf_counter_ns()
        sid = batch.fork_slot(sk, group_id=GROUP_A)
        latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
        slot_ids.append(sid)

    assert slot_ids == list(range(16))
    # Median fork latency with full HMAC + BLAKE2b verify must be well under 500 us (typically ~20-60 us)
    # and without re-hashing (pre-verified) < 50 us
    assert statistics.median(latencies_us) < 500.0

    # Verify fast unverified CoW fork path is strictly < 50 us
    fast_lats: list[float] = []
    extra_slots: list[int] = []
    for i in range(16):
        t0 = time.perf_counter_ns()
        sid = batch.fork_slot(skills[i], group_id=GROUP_A, verify=False)
        fast_lats.append((time.perf_counter_ns() - t0) / 1000.0)
        extra_slots.append(sid)
    assert statistics.median(fast_lats) < 50.0
    for sid in extra_slots:
        batch.unmount_slot(sid)

    # Check stream_id & token_pos_id vectors
    p_sids = batch.build_page_stream_ids()
    assert len(p_sids) == 16384 + 16 * 256
    assert p_sids[:16384] == [0] * 16384
    for b in range(16):
        start = 16384 + b * 256
        assert p_sids[start : start + 256] == [b + 1] * 256

    pos_ids = batch.build_token_pos_ids(pos_offset=0)
    assert pos_ids[:16384] == list(range(16384))
    for b in range(16):
        start = 16384 + b * 256
        assert pos_ids[start : start + 256] == list(range(16384, 16384 + 256))

    # Check memory & HBM read accounting
    acct = batch.memory_accounting()
    assert acct["active_slots"] == 16
    assert acct["base_mib"] == pytest.approx(175.0, rel=1e-4)
    assert acct["hbm_read_reduction_ratio"] > 15.0

    # Unmount all slots -> exact 0.0 MiB private memory leak, base untouched
    for sid in slot_ids:
        res = batch.unmount_slot(sid)
        assert res["freed_bytes"] == 4096
    assert batch.active_slot_ids() == []
    acct_after = batch.memory_accounting()
    assert acct_after["private_bytes"] == 0
    assert acct_after["private_mib"] == 0.0
    assert acct_after["base_bytes"] == base_bytes_16k

    with pytest.raises(KVSkillSlotError):
        batch.unmount_slot(0)


def test_parallel_broadcast_reference_zero_bleed_and_isolated_parity() -> None:
    """Verify `reference_parallel_broadcast_attention` matches isolated per-slot B=1 decode
    and exhibits EXACT 0.0 cross-slot bleed when any slot's private KV is perturbed by +1000.
    """
    torch = pytest.importorskip("torch")
    from kvhawk.dual_kv_paging import DualKV3BitCodec
    from kvhawk.triton_dual_kv_attn import (
        _apply_rope_neox,
        compute_rope_cos_sin_from_inv_freq,
        encode_dual_kv_u32_planes_torch,
        reference_parallel_broadcast_attention,
    )

    torch.manual_seed(42)
    B = 16
    H_kv = 4
    n_rep = 7
    H_q = H_kv * n_rep  # 28 (Qwen2.5-Coder-7B geometry!)
    D = 128
    N_shared = 64
    L_priv = 12
    L_tail = 8
    N_total = N_shared + B * L_priv

    codec = DualKV3BitCodec(D, num_layers=2)
    k_bias = torch.randn(H_kv, D) * 0.25
    v_bias = torch.randn(H_kv, D) * 0.25
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, D // 2, dtype=torch.float32) * 2.0 / D))

    # Build shared base + 16 private cartridge KV vectors (bias-subtracted post-RoPE)
    k_all = torch.randn(1, H_kv, N_total, D) * 0.5
    v_all = torch.randn(1, H_kv, N_total, D) * 0.5
    kp, kn = encode_dual_kv_u32_planes_torch(k_all, codec, layer_idx=0, kind="k")
    vp, vn = encode_dual_kv_u32_planes_torch(v_all, codec, layer_idx=0, kind="v")

    page_sids = torch.zeros(N_total, dtype=torch.int16)
    pos_ids = torch.zeros(N_total, dtype=torch.int32)
    pos_ids[:N_shared] = torch.arange(N_shared, dtype=torch.int32)
    for b in range(B):
        s = N_shared + b * L_priv
        page_sids[s : s + L_priv] = b + 1
        pos_ids[s : s + L_priv] = torch.arange(N_shared, N_shared + L_priv, dtype=torch.int32)

    q = torch.randn(B, H_q, 1, D)
    live_k = torch.randn(B, H_kv, L_tail, D) * 0.5
    live_v = torch.randn(B, H_kv, L_tail, D) * 0.5

    out_ref = reference_parallel_broadcast_attention(
        q,
        kp,
        kn,
        vp,
        vn,
        page_sids,
        codec,
        layer_idx=0,
        token_pos_ids=pos_ids,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
        k_bias=k_bias,
        v_bias=v_bias,
        inv_freq=inv_freq,
    )
    assert out_ref.shape == (B, H_q, 1, D)
    assert torch.isfinite(out_ref).all()

    # Exact parity vs isolated B=1 decode for each slot b
    for b in (0, 5, 11, 15):
        s = N_shared + b * L_priv
        idx_sel = torch.cat([torch.arange(N_shared), torch.arange(s, s + L_priv)])
        kp_b = kp[:, :, :, :, idx_sel]
        kn_b = kn[:, :, idx_sel]
        vp_b = vp[:, :, :, :, idx_sel]
        vn_b = vn[:, :, idx_sel]
        ps_b = torch.zeros(N_shared + L_priv, dtype=torch.int16)
        pos_b = torch.arange(N_shared + L_priv, dtype=torch.int32)
        out_iso = reference_parallel_broadcast_attention(
            q[b : b + 1],
            kp_b,
            kn_b,
            vp_b,
            vn_b,
            ps_b,
            codec,
            layer_idx=0,
            token_pos_ids=pos_b,
            bf16_live_k=live_k[b : b + 1],
            bf16_live_v=live_v[b : b + 1],
            k_bias=k_bias,
            v_bias=v_bias,
            inv_freq=inv_freq,
        )
        max_diff = (out_ref[b : b + 1] - out_iso).abs().max().item()
        assert max_diff < 1e-5, f"Slot {b} isolated parity diff {max_diff}"

    # Zero-bleed test: massively perturb slot 7's private KV -> slots != 7 must have EXACT 0.0 delta!
    v_perturbed = v_all.clone()
    s7 = N_shared + 7 * L_priv
    v_perturbed[:, :, s7 : s7 + L_priv, :] += 1000.0
    vp_p, vn_p = encode_dual_kv_u32_planes_torch(v_perturbed, codec, layer_idx=0, kind="v")

    out_pert = reference_parallel_broadcast_attention(
        q,
        kp,
        kn,
        vp_p,
        vn_p,
        page_sids,
        codec,
        layer_idx=0,
        token_pos_ids=pos_ids,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
        k_bias=k_bias,
        v_bias=v_bias,
        inv_freq=inv_freq,
    )
    # Slot 7 MUST change significantly
    assert (out_pert[7] - out_ref[7]).abs().max().item() > 1.0
    # Every other slot b != 7 MUST have EXACT 0.0 change (ZERO bleed!)
    for b in range(B):
        if b == 7:
            continue
        bleed = (out_pert[b] - out_ref[b]).abs().max().item()
        assert bleed == 0.0, f"Cross-slot bleed detected into slot {b}: {bleed}"


def test_parallel_broadcast_triton_interpreter_parity() -> None:
    """Run the actual Triton `_dual_kv_u32_parallel_broadcast_kernel` via `TRITON_INTERPRET=1`
    on CPU and assert exact numerical parity (`< 1e-4` FP32) and `0.0` cross-slot bleed!
    """
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")

    from kvhawk.dual_kv_paging import DualKV3BitCodec
    from kvhawk.triton_dual_kv_attn import (
        dual_kv_3bit_parallel_broadcast_decode,
        encode_dual_kv_u32_planes_torch,
        reference_parallel_broadcast_attention,
    )

    torch.manual_seed(123)
    B = 4
    H_kv = 2
    n_rep = 4
    H_q = H_kv * n_rep
    D = 128
    N_shared = 32
    L_priv = 8
    L_tail = 4
    N_total = N_shared + B * L_priv

    codec = DualKV3BitCodec(D, num_layers=1)
    k_bias = torch.randn(H_kv, D) * 0.2
    v_bias = torch.randn(H_kv, D) * 0.2
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, D // 2, dtype=torch.float32) * 2.0 / D))

    k_all = torch.randn(1, H_kv, N_total, D) * 0.5
    v_all = torch.randn(1, H_kv, N_total, D) * 0.5
    kp, kn = encode_dual_kv_u32_planes_torch(k_all, codec, layer_idx=0, kind="k")
    vp, vn = encode_dual_kv_u32_planes_torch(v_all, codec, layer_idx=0, kind="v")

    page_sids = torch.zeros(N_total, dtype=torch.int16)
    pos_ids = torch.zeros(N_total, dtype=torch.int32)
    pos_ids[:N_shared] = torch.arange(N_shared, dtype=torch.int32)
    for b in range(B):
        s = N_shared + b * L_priv
        page_sids[s : s + L_priv] = b + 1
        pos_ids[s : s + L_priv] = torch.arange(N_shared, N_shared + L_priv, dtype=torch.int32)

    q = torch.randn(B, H_q, 1, D)
    live_k = torch.randn(B, H_kv, L_tail, D) * 0.5
    live_v = torch.randn(B, H_kv, L_tail, D) * 0.5

    out_triton = dual_kv_3bit_parallel_broadcast_decode(
        q,
        kp,
        kn,
        vp,
        vn,
        page_sids,
        codec,
        layer_idx=0,
        token_pos_ids=pos_ids,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
        k_bias=k_bias,
        v_bias=v_bias,
        inv_freq=inv_freq,
        num_splits=2,
        block_n=16,
        use_bf16_dot=False,
    )
    out_ref = reference_parallel_broadcast_attention(
        q,
        kp,
        kn,
        vp,
        vn,
        page_sids,
        codec,
        layer_idx=0,
        token_pos_ids=pos_ids,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
        k_bias=k_bias,
        v_bias=v_bias,
        inv_freq=inv_freq,
    )
    max_diff = (out_triton - out_ref).abs().max().item()
    assert max_diff < 1e-4, f"Triton broadcast kernel parity diff {max_diff} >= 1e-4"

    # Zero-bleed check through the actual Triton kernel
    v_pert = v_all.clone()
    s2 = N_shared + 2 * L_priv
    v_pert[:, :, s2 : s2 + L_priv, :] += 500.0
    vp_p, vn_p = encode_dual_kv_u32_planes_torch(v_pert, codec, layer_idx=0, kind="v")

    out_triton_p = dual_kv_3bit_parallel_broadcast_decode(
        q,
        kp,
        kn,
        vp_p,
        vn_p,
        page_sids,
        codec,
        layer_idx=0,
        token_pos_ids=pos_ids,
        bf16_live_k=live_k,
        bf16_live_v=live_v,
        k_bias=k_bias,
        v_bias=v_bias,
        inv_freq=inv_freq,
        num_splits=2,
        block_n=16,
        use_bf16_dot=False,
    )
    assert (out_triton_p[2] - out_triton[2]).abs().max().item() > 1.0
    for b in range(B):
        if b == 2:
            continue
        bleed = (out_triton_p[b] - out_triton[b]).abs().max().item()
        assert bleed == 0.0, f"Triton kernel cross-slot bleed into slot {b}: {bleed}"
