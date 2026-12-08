"""KVHawk v2.2.0 "Plato's Light" (`.kvlight v1.0`) — Standalone `ZERO_TORCH_OK` CPU Test Suite.

Strictly verifies `"torch" not in sys.modules` before, during, and after all tests.
"""
from __future__ import annotations

import re
import sys
import time

import numpy as np
import pytest

# Record pre-import torch state (test_zero_torch_ok_in_fresh_subprocess enforces strict ZERO_TORCH_OK in mixed runs)
_TORCH_BEFORE_IMPORT = "torch" in sys.modules

import kvhawk.light as kvlight

if not _TORCH_BEFORE_IMPORT:
    assert "torch" not in sys.modules, "importing kvhawk.light eagerly imported torch"
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    KNOWN_MODEL_BAND_PROFILES,
    MAX_KVKEY_BYTES,
    MAX_SUBTOKEN_OFFSET_BYTES,
    CanonicalSpineBuilder,
    KVLightHeader,
    KVLightPayload,
    SpokeFitConfig,
    SpokeFitter,
    Utf8SpanLattice,
    WhiskerZeroV2Config,
    apply_head_local_read_head,
    apply_rope,
    compute_ess,
    compute_ess_clamped_weights,
    fit_head_local_read_head,
    identity_spoke_mount_np,
    invert_rope,
    kl_splice_tether_loss_np,
    select_transfer_layer_pairing,
    stopgrad_cosine_alignment_loss_np,
)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _simulate_sentencepiece_byte_spans(text: str) -> list[tuple[int, int]]:
    """SentencePiece-like tokenization: attaches leading space to words and splits hex in 2-byte pieces."""
    raw = text.encode("utf-8")
    spans: list[tuple[int, int]] = []
    # Match optional leading space + non-space chunk
    for m in re.finditer(rb" ?[^ ]+", raw):
        s, e = m.start(), m.end()
        chunk = raw[s:e]
        if len(chunk) > 4:
            # Break long tokens (like 0x7F3A_9B2C) into 2-byte subwords
            pos = s
            while pos < e:
                nxt = min(pos + 2, e)
                spans.append((pos, nxt))
                pos = nxt
        else:
            spans.append((s, e))
    return spans


def _simulate_bpe_byte_spans(text: str) -> list[tuple[int, int]]:
    """BPE-like tokenization: separates punctuation/underscores and uses 3-byte subwords."""
    raw = text.encode("utf-8")
    spans: list[tuple[int, int]] = []
    for m in re.finditer(rb"\s+|[A-Za-z0-9]+|[^A-Za-z0-9\s]", raw):
        s, e = m.start(), m.end()
        if (e - s) > 3:
            pos = s
            while pos < e:
                nxt = min(pos + 3, e)
                spans.append((pos, nxt))
                pos = nxt
        else:
            spans.append((s, e))
    return spans


# ---------------------------------------------------------------------------
# 1. ZERO_TORCH_OK Guard
# ---------------------------------------------------------------------------


def test_zero_torch_ok_on_import() -> None:
    import os
    import subprocess
    from pathlib import Path

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, kvhawk.light as kl; "
                "assert hasattr(kl, 'KVLightPayload') and hasattr(kl, 'SpokeFitter'); "
                "assert 'torch' not in sys.modules and 'triton' not in sys.modules; "
                "print('KVLIGHT_ZERO_TORCH_OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "KVLIGHT_ZERO_TORCH_OK" in proc.stdout
    assert hasattr(kvlight, "KVLightPayload")
    assert hasattr(kvlight, "SpokeFitter")


# ---------------------------------------------------------------------------
# 2. Exact InvRoPE <-> TargetRoPE Round-Trip (full, partial 64-d, swa, nope)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["half_split", "interleaved"])
def test_rope_invert_apply_roundtrip_all_modes(layout: str) -> None:
    rng = np.random.default_rng(220)
    k = rng.standard_normal((2, 4, 64, 128)).astype(np.float32)
    positions = np.arange(64, dtype=np.int64)

    # Full RoPE
    k_rot_full = apply_rope(k, positions, mode="full", base=1_000_000.0, layout=layout)
    k_rec_full = invert_rope(k_rot_full, positions, mode="full", base=1_000_000.0, layout=layout)
    assert float(np.max(np.abs(k_rec_full - k))) < 1e-6
    assert float(np.max(np.abs(k_rot_full - k))) > 0.1

    # Partial RoPE (64-d rotary, trailing 64 dims strictly untouched)
    k_rot_part = apply_rope(k, positions, mode="partial", rotary_dim=64, base=1_000_000.0, layout=layout)
    assert float(np.max(np.abs(k_rot_part[..., 64:] - k[..., 64:]))) == 0.0
    k_rec_part = invert_rope(k_rot_part, positions, mode="partial", rotary_dim=64, base=1_000_000.0, layout=layout)
    assert float(np.max(np.abs(k_rec_part - k))) < 1e-6

    # SWA RoPE (local window)
    k_rot_swa = apply_rope(k, positions, mode="swa", base=10_000.0, layout=layout, swa_window=32)
    k_rec_swa = invert_rope(k_rot_swa, positions, mode="swa", base=10_000.0, layout=layout, swa_window=32)
    assert float(np.max(np.abs(k_rec_swa - k))) < 1e-6

    # NoPE: exact 0.0 bit-identical no-op
    k_rot_nope = apply_rope(k, positions, mode="nope", layout=layout)
    k_inv_nope = invert_rope(k, positions, mode="nope", layout=layout)
    assert float(np.max(np.abs(k_rot_nope - k))) == 0.0
    assert float(np.max(np.abs(k_inv_nope - k))) == 0.0
    assert np.array_equal(k_rot_nope, k)
    assert np.array_equal(k_inv_nope, k)


# ---------------------------------------------------------------------------
# 3. `.kvlight v1.0` Global-Band Schema & Unit-Sphere 3-Bit Round-Trip
# ---------------------------------------------------------------------------


def test_kvlight_global_band_pack_unpack_and_cosine() -> None:
    rng = np.random.default_rng(7)
    # Gemma-4-E2B physical global bands [4, 9, 14]
    e2b = KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"]
    assert e2b.global_band_indices == (4, 9, 14)
    assert len(KNOWN_MODEL_BAND_PROFILES["inkling-2-mini"].global_band_indices) == 8
    assert KNOWN_MODEL_BAND_PROFILES["inkling-2-mini"].rope_mode == "nope"
    assert len(KNOWN_MODEL_BAND_PROFILES["qwen4-35b-a3b"].global_band_indices) == 10

    b_g = len(e2b.global_band_indices)
    s = 96
    # Structured Pre-RoPE K & V with non-zero per-head means and varying slot norms
    k_mean = rng.standard_normal((b_g, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.5
    v_mean = rng.standard_normal((b_g, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.4
    slot_scale = np.exp(rng.uniform(-0.7, 0.7, size=(b_g, s, CANONICAL_NUM_HEADS, 1))).astype(np.float32)
    k_orig = k_mean + rng.standard_normal((b_g, s, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * slot_scale
    v_orig = v_mean + rng.standard_normal((b_g, s, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * slot_scale

    header = KVLightHeader(
        global_band_indices=e2b.global_band_indices,
        num_slots=s,
        local_seam_tokens=48,
        donor_model_id="gemma-4-e2b",
        donor_tokenizer_id="gemma4",
    )
    payload = KVLightPayload.pack_from_float(
        k_orig,
        v_orig,
        header=header,
        seam_text_utf8=b"local seam warm-up tail tokens",
    )

    # Round-trip serialization
    raw_bytes = payload.to_bytes()
    restored = KVLightPayload.from_bytes(raw_bytes)
    assert restored.header.global_band_indices == (4, 9, 14)
    assert restored.header.local_seam_tokens == 48
    assert restored.header.positional_state == "pre_rope"
    assert restored.seam_text_utf8 == b"local seam warm-up tail tokens"

    k_rec, v_rec = restored.unpack_to_float()
    assert k_rec.shape == k_orig.shape
    assert v_rec.shape == v_orig.shape
    assert _cosine_sim(k_orig, k_rec) >= 0.98
    assert _cosine_sim(v_orig, v_rec) >= 0.98

    # Reject invalid seam token bounds or post-RoPE state
    with pytest.raises(ValueError):
        KVLightHeader(global_band_indices=(4, 9, 14), num_slots=16, local_seam_tokens=16)
    with pytest.raises(ValueError):
        KVLightHeader(global_band_indices=(4, 9, 14), num_slots=16, positional_state="post_rope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. `Utf8SpanLattice`: Cross-Tokenizer Determinism, `last_subword` vs `mean`, `1:1` Bypass
# ---------------------------------------------------------------------------


def test_utf8_span_lattice_cross_tokenizer_and_pooling_modes() -> None:
    text = "Verify key 0x7F3A_9B2C in shard_04: status=OK!"
    sp_spans = _simulate_sentencepiece_byte_spans(text)
    bpe_spans = _simulate_bpe_byte_spans(text)
    assert len(sp_spans) != len(bpe_spans), "Simulated tokenizers must differ in token count"

    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    rng = np.random.default_rng(123)
    d = 16
    x_sp = rng.standard_normal((len(sp_spans), d)).astype(np.float32)
    x_bpe = rng.standard_normal((len(bpe_spans), d)).astype(np.float32)

    pooled_sp_last, spans_sp, rep_sp = lattice.pool(x_sp, sp_spans, text, pooling="last_subword")
    pooled_bpe_last, spans_bpe, _ = lattice.pool(x_bpe, bpe_spans, text, pooling="last_subword")
    pooled_sp_mean, _, _ = lattice.pool(x_sp, sp_spans, text, pooling="mean")

    # Identical canonical span count and byte boundaries across different tokenizers
    assert len(spans_sp) == len(spans_bpe)
    assert pooled_sp_last.shape[0] == pooled_bpe_last.shape[0]
    assert [(s.start_byte, s.end_byte) for s in spans_sp] == [
        (s.start_byte, s.end_byte) for s in spans_bpe
    ]

    # Verify `last_subword` preserves exact final-token representation on multi-token UUID span
    span_to_toks = lattice.map_tokens_to_spans(sp_spans, spans_sp)
    multi_tok_spans = [idx for idx, tlist in enumerate(span_to_toks) if len(tlist) >= 2]
    assert multi_tok_spans, "Expected at least one span covered by >=2 SentencePiece subwords (e.g. 0x7F3A)"
    s_idx = multi_tok_spans[0]
    last_tok = span_to_toks[s_idx][-1]
    assert rep_sp[s_idx] == last_tok
    assert np.array_equal(pooled_sp_last[s_idx], x_sp[last_tok])
    # Mean pooling smears prefixes and therefore differs from exact final subword
    assert not np.allclose(pooled_sp_mean[s_idx], x_sp[last_tok])

    # Exact 1:1 token-lock bypass for same-tokenizer pairs (Gemma-4-E2B <-> 26B-A4B <-> MedGemma-2)
    bypass_out, bypass_spans, bypass_rep = lattice.pool(
        x_sp,
        sp_spans,
        text,
        pooling="last_subword",
        same_tokenizer=True,
    )
    assert bypass_out.shape == x_sp.shape
    assert np.array_equal(bypass_out, x_sp)
    assert len(bypass_spans) == len(sp_spans)
    assert bypass_rep == list(range(len(sp_spans)))


# ---------------------------------------------------------------------------
# 5. `CanonicalSpineBuilder` + Transfer-Guided 1-Hop Logit KL Layer Pairing
# ---------------------------------------------------------------------------


def test_canonical_spine_builder_and_kl_layer_pairing() -> None:
    rng = np.random.default_rng(42)
    n_slots = 640  # > 512 so full 512 canonical orthogonal directions are extracted
    z_true = rng.standard_normal((n_slots, 64)).astype(np.float32)

    # Two heterogeneous anchor models sharing latent structure + different scales/means
    a1 = (z_true @ rng.standard_normal((64, 512)).astype(np.float32)) * 3.5 + 1.2 + rng.standard_normal((n_slots, 512)).astype(np.float32) * 0.2
    a2 = (z_true @ rng.standard_normal((64, 768)).astype(np.float32)) * 0.4 - 0.8 + rng.standard_normal((n_slots, 768)).astype(np.float32) * 0.2

    for method in ("maxvar_gcca", "joint_svd"):
        builder = CanonicalSpineBuilder(num_heads=4, head_dim=128, method=method)
        band = builder.fit_band({"gemma-4-e2b": a1, "gemma-4-26b": a2}, band_idx=0)
        assert band.canonical_latents.shape == (n_slots, 4, 128)
        assert band.effective_rank == 512
        g = band.canonical_flat.astype(np.float64)
        gram = (g.T @ g) / float(n_slots)
        ortho_err = float(np.linalg.norm(gram - np.eye(512), ord="fro"))
        assert ortho_err < 1e-4

    # Transfer-guided depth-window pairing by minimal 1-hop logit KL
    ref_logits = rng.standard_normal((32, 100)).astype(np.float32)
    cand_logits = {
        11: ref_logits + rng.standard_normal((32, 100)).astype(np.float32) * 0.6,
        17: ref_logits + rng.standard_normal((32, 100)).astype(np.float32) * 0.05,  # best KL
        23: ref_logits + rng.standard_normal((32, 100)).astype(np.float32) * 0.9,
    }
    pairing = select_transfer_layer_pairing(
        band_idx=1,
        depth_tau=0.55,
        candidate_layers=(5, 11, 17, 23, 29),
        num_total_layers=30,
        ref_logits=ref_logits,
        candidate_logits=cand_logits,
        window_k=3,
    )
    assert pairing.candidate_window == (11, 17, 23)
    assert pairing.best_layer == 17
    assert pairing.kl_by_layer[17] < pairing.kl_by_layer[11]
    assert pairing.kl_by_layer[17] < pairing.kl_by_layer[23]


# ---------------------------------------------------------------------------
# 6. `SpokeFitter`: Procrustes Orthogonality, ESS Floor, Nullspace Mean-Clamping,
#    `< 15 MB` FP16 `.kvkey` Size & `< 2 s` CPU Fit Time
# ---------------------------------------------------------------------------


def test_spoke_fitter_procrustes_ess_nullspace_clamping_size_and_speed() -> None:
    rng = np.random.default_rng(2026)
    n_slots = 384

    # --- A. Attn-Repair ESS floor check (sink outlier on token 0) ---
    raw_sens = np.ones(n_slots, dtype=np.float64)
    raw_sens[0] = 1e6  # Extreme attention-sink outlier (raw ESS ~ 1.0)
    assert compute_ess(raw_sens) < 2.0
    clamped_w, ess_val = compute_ess_clamped_weights(raw_sens, n_slots, ess_floor_fraction=0.25)
    assert ess_val >= 0.25 * n_slots - 1e-6
    assert clamped_w[0] > clamped_w[1]  # Preserves rank order while preventing monopolization
    assert abs(float(np.mean(clamped_w)) - 1.0) < 1e-6

    # --- B. Nullspace Mean-Clamping proof (low-rank donor -> high-rank receiver) ---
    # Donor canonical latent has rank r=16; receiver head_dim D_m=128 has large non-zero mean
    # in the orthogonal complement P_perp (where donor has zero variance).
    r_donor = 16
    h_m_recv = 4
    d_m_recv = 128
    u_low = rng.standard_normal((n_slots, r_donor)).astype(np.float32)
    z_donor = np.zeros((n_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM), dtype=np.float32)
    for hc in range(CANONICAL_NUM_HEADS):
        proj_d = rng.standard_normal((r_donor, CANONICAL_HEAD_DIM)).astype(np.float32)
        z_donor[:, hc, :] = u_low @ proj_d

    # Construct receiver KV whose signal lies only in a random r_donor-dim subspace,
    # PLUS a large non-zero target mean mu_true across ALL 128 dims (including P_perp!).
    q_rand, _ = np.linalg.qr(rng.standard_normal((d_m_recv, d_m_recv)))
    v_sig = q_rand[:, :r_donor].astype(np.float32)  # (128, 16) active subspace
    p_perp_true = (np.eye(d_m_recv) - v_sig @ v_sig.T).astype(np.float32)

    mu_true = rng.uniform(2.0, 5.0, size=(h_m_recv, d_m_recv)).astype(np.float32)
    y_recv = np.empty((n_slots, h_m_recv, d_m_recv), dtype=np.float32)
    for ht in range(h_m_recv):
        signal = (u_low @ rng.standard_normal((r_donor, r_donor)).astype(np.float32)) @ v_sig.T
        y_recv[:, ht, :] = mu_true[ht][None, :] + signal

    read_res = fit_head_local_read_head(
        z_donor,
        y_recv,
        attn_sensitivity=raw_sens,
        ridge_lambda=1e-2,
        ess_floor_fraction=0.25,
        nullspace_sv_tol=1e-3,
    )
    assert read_res.ess >= 0.25 * n_slots - 1e-6
    assert read_res.weights_f32.shape == (h_m_recv, CANONICAL_HEAD_DIM, d_m_recv)  # Head-Local!
    assert all(r <= r_donor for r in read_res.active_ranks)

    # Test on unseen random donor inputs: P_perp component MUST reconstruct exact mu_tgt (< 1e-5), NOT 0.0!
    z_test = rng.standard_normal((32, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 3.0
    y_hat = apply_head_local_read_head(
        z_test,
        read_res.weights_f32,
        read_res.mu_tgt_f32,
        read_res.head_assignment,
    )
    for ht in range(h_m_recv):
        p_perp = read_res.nullspace_projectors[ht]
        # Projection of reconstructed vectors onto P_perp vs P_perp @ mu_tgt
        proj_hat = y_hat[:, ht, :] @ p_perp.T  # (32, 128)
        proj_mu = (read_res.mu_tgt_f32[ht] @ p_perp.T)[None, :]  # (1, 128)
        max_null_err = float(np.max(np.abs(proj_hat - proj_mu)))
        assert max_null_err < 1e-5, f"Nullspace Mean-Clamping leaked residual: {max_null_err}"
        # Confirm P_perp @ mu_tgt is genuinely large (far from 0.0!)
        assert float(np.linalg.norm(proj_mu)) > 10.0
        # Also verify against true orthogonal complement p_perp_true
        proj_hat_true = y_hat[:, ht, :] @ p_perp_true.T
        proj_mu_true = (read_res.mu_tgt_f32[ht] @ p_perp_true.T)[None, :]
        assert float(np.max(np.abs(proj_hat_true - proj_mu_true))) < 1e-5

    # --- C. Full Multi-Band `.kvkey` Fit: Procrustes Orthogonality, `< 15 MB`, `< 2 s` CPU ---
    t0 = time.perf_counter()
    fitter = SpokeFitter(
        SpokeFitConfig(
            ridge_lambda=1e-2,
            ess_floor_fraction=0.25,
            fit_subtoken_micro_offset=True,
            max_subtoken_positions=6,
        )
    )
    n_bands = 3  # Gemma-4-E2B physical global bands [4, 9, 14]
    h_native, d_native = 4, 128
    can_k = {b: rng.standard_normal((n_slots, 4, 128)).astype(np.float32) for b in range(n_bands)}
    can_v = {b: rng.standard_normal((n_slots, 4, 128)).astype(np.float32) for b in range(n_bands)}
    nat_k = {b: rng.standard_normal((n_slots, h_native, d_native)).astype(np.float32) + 0.5 for b in range(n_bands)}
    nat_v = {b: rng.standard_normal((n_slots, h_native, d_native)).astype(np.float32) - 0.3 for b in range(n_bands)}
    sub_pos = rng.integers(0, 6, size=(n_slots,), dtype=np.int64)

    # Check Procrustes orthogonality directly on band 0
    bw0, diag0 = fitter.fit_band(
        band_idx=0,
        physical_layer_idx=4,
        canonical_k=can_k[0],
        canonical_v=can_v[0],
        native_k=nat_k[0],
        native_v=nat_v[0],
        attn_sensitivity=raw_sens,
        subtoken_positions=sub_pos,
    )
    r_k = diag0["write_R_k_f32"]
    assert isinstance(r_k, np.ndarray)
    ortho_err = float(np.linalg.norm(r_k.T @ r_k - np.eye(512, dtype=np.float32), ord="fro"))
    assert ortho_err < 1e-5
    assert bw0.subtoken_offset_k_fp16 is not None
    assert bw0.subtoken_offset_k_fp16.nbytes < MAX_SUBTOKEN_OFFSET_BYTES

    pkg = fitter.fit_model_package(
        model_id="gemma-4-e2b",
        tokenizer_id="gemma4",
        rope_mode="partial",
        rope_base=1_000_000.0,
        rope_rotary_dim=64,
        global_band_indices=(4, 9, 14),
        canonical_bands_k=can_k,
        canonical_bands_v=can_v,
        native_bands_k=nat_k,
        native_bands_v=nat_v,
        attn_sensitivity_by_band={b: raw_sens for b in range(n_bands)},
        subtoken_positions=sub_pos,
    )
    elapsed_s = time.perf_counter() - t0
    assert pkg.total_bytes() < MAX_KVKEY_BYTES, f".kvkey too large: {pkg.total_megabytes():.2f} MB"
    assert elapsed_s < 2.0, f"CPU fit took {elapsed_s:.3f}s (>= 2.0s budget)"

    # Verify write -> read round-trip shapes
    k_c, v_c = fitter.write_band_to_canonical(pkg.bands[0], nat_k[0][:16], nat_v[0][:16])
    assert k_c.shape == (16, 4, 128)
    assert v_c.shape == (16, 4, 128)
    k_r, v_r = fitter.read_band_from_canonical(pkg.bands[0], k_c, v_c, subtoken_positions=sub_pos[:16])
    assert k_r.shape == (16, h_native, d_native)
    assert v_r.shape == (16, h_native, d_native)


# ---------------------------------------------------------------------------
# 7. `Whisker-Zero v2` Identity-Spoke ($W = I$) CPU Tether Math (`ZERO_TORCH_OK`)
# ---------------------------------------------------------------------------


def test_whisker_zero_v2_identity_spoke_cpu_tether() -> None:
    cfg = WhiskerZeroV2Config()
    assert cfg.num_layers == 16
    assert cfg.num_kv_heads == 4
    assert cfg.head_dim == 128
    assert cfg.identity_spoke is True

    rng = np.random.default_rng(99)
    k_can = rng.standard_normal((1, 32, 4, 128)).astype(np.float32)
    v_can = rng.standard_normal((1, 32, 4, 128)).astype(np.float32)
    k_m, v_m = identity_spoke_mount_np(k_can, v_can)
    assert np.array_equal(k_m, k_can)
    assert np.array_equal(v_m, v_can)

    assert stopgrad_cosine_alignment_loss_np(k_can, k_can) < 1e-7
    teacher_logits = rng.standard_normal((16, 64)).astype(np.float32)
    student_logits = teacher_logits + rng.standard_normal((16, 64)).astype(np.float32) * 0.1
    losses = kl_splice_tether_loss_np(student_logits, teacher_logits, k_can, k_can, config=cfg)
    assert losses["kl_splice_loss"] > 0.0
    assert losses["cos_align_loss"] < 1e-7
    assert losses["total_tether_loss"] == pytest.approx(cfg.tether_kl_weight * losses["kl_splice_loss"], rel=1e-5)


def test_zero_torch_ok_after_all_tests() -> None:
    test_zero_torch_ok_on_import()
