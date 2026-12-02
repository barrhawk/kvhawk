#!/usr/bin/env python3
"""Comprehensive CPU verification tests (0.00 CU, Zero-PyTorch default) for `kvhawk.cartridge_sidecar`.

Covers:
  1. Subprocess Zero-PyTorch/Triton/Transformers/Modal/Colab import isolation.
  2. Parallel query fan-out (N=4 cartridges): zero adapter summing, hard cos(q_c, q_0) >= 0.94
     even under extreme adversarial weights/OOD vectors, pure-NumPy InfoNCE Recall@5 lift +
     build-time OOD calibration gate rejection/identity fallback, z-score scale-dominance
     prevention, and embedder mismatch graceful fallback to q_0.
  3. Exhaustive L-8 multi-cartridge arbitration matrix:
       - Unanimous escalate vs single-cartridge rescue (`linux-core` abstains + `redis` rescues).
       - Global early stop vs specialist `max_c(p_hop_c)` veto.
       - Deterministic 5-level tie-break ordering + `top_m` dispatch cap (`m=2` out of `N=8`).
       - Live `.kvlayer` tombstone precedence (`0%` stale reads) + `.kvlayer` exact symbol-hit rescue.
       - Mismatched LLM `hidden_size` (`1536` vs `2816`), `model_id`, `layer_offset`, and missing probe
         graceful fallback to `P_global`.
       - Hop-budget (`H_max = 3`) & `delta_blocks == 0` monotonic termination.
       - Read-only `0.0` mutation of caller `h_l8` and `q_0`.
  4. Sidecar bundle integrity: `< 1.0 MiB` hard cap & zero orphan cleanup on oversized failure,
     per-file SHA-256 tamper detection, strict `tenant_salt` isolation (`TenantIsolationError`),
     lossless round-trip save/load, and `AliasGraph` compression/expansion/filtering.
  5. `--dry-run-cpu --strict` CLI smoke test of `benchmarks/v042/eval_cartridge_sidecar_l4.py`.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kvhawk.bandit_router import KVLayerBanditRouter
from kvhawk.cartridge_sidecar import (
    MAX_SIDECAR_BYTES,
    SIDECAR_DIRNAME,
    AliasGraph,
    ArbitrationConfig,
    CandidateBlock,
    CartridgeQueryAdapter,
    CartridgeSidecarBundle,
    KVLayerSignals,
    MountedCartridge,
    MultiCartridgeArbiter,
    TenantIsolationError,
    calibrate_probe_temperatures,
    compute_sidecar_tenant_tag,
    predict_probe_proba_calibrated,
)
from kvhawk.hop_probe import ReadOnlyHopProbe

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "v042" / "eval_cartridge_sidecar_l4.py"


def _make_constant_probe(
    probs: tuple[float, float, float],
    *,
    hidden_size: int = 64,
    layer_offset: int = -8,
    model_id: str = "gemma-4-26b-a4b",
) -> ReadOnlyHopProbe:
    """Create a deterministic ReadOnlyHopProbe outputting exact `(p_suff, p_hop, p_esc)` for any input."""
    probe = ReadOnlyHopProbe(
        hidden_size=hidden_size,
        bottleneck=0,
        arch="linear",
        standardize=False,
        layer_offset=layer_offset,
        model_id=model_id,
    )
    probe.w1.fill(0.0)
    logits = []
    for p in probs:
        pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
        logits.append(math.log(pc / (1.0 - pc)))
    probe.b1 = np.array(logits, dtype=np.float32)
    return probe


def _make_bundle_with_probe(
    cid: str,
    probs: tuple[float, float, float] | None,
    *,
    hidden_size: int = 64,
    embed_dim: int = 32,
    layer_offset: int = -8,
    model_id: str = "gemma-4-26b-a4b",
) -> CartridgeSidecarBundle:
    adapter = CartridgeQueryAdapter(dim=embed_dim, rank=8, alpha=0.0, seed=1)
    probe = (
        _make_constant_probe(probs, hidden_size=hidden_size, layer_offset=layer_offset, model_id=model_id)
        if probs is not None
        else None
    )
    return CartridgeSidecarBundle(cartridge_id=cid, query_adapter=adapter, l8_hop_probe=probe)


def test_zero_pytorch_import_hygiene():
    """Fresh subprocess verifying `kvhawk`, `cartridge_sidecar`, and `hop_probe` load ZERO GPU/ML stacks."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import sys; "
        "import kvhawk; "
        "import kvhawk.cartridge_sidecar; "
        "import kvhawk.hop_probe; "
        "forbidden = ('torch', 'triton', 'transformers', 'sklearn', 'modal', 'colab'); "
        "leaked = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not leaked, f'Forbidden imports leaked: {leaked}'; "
        "print('SIDECAR_IMPORT_HYGIENE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "SIDECAR_IMPORT_HYGIENE_OK" in proc.stdout


def test_parallel_fanout_n4_zero_summing_and_readonly():
    """N=4 mounted cartridges execute 4 independent micro-projections — NEVER summing adapters."""
    rng = np.random.default_rng(101)
    dim = 128
    embedder_id = "BAAI/bge-small-en-v1.5"
    embedder_sha = "abcdef0123456789fedcba9876543210"

    adapters: dict[str, CartridgeQueryAdapter] = {}
    mounted: list[MountedCartridge] = []
    for idx, cid in enumerate(("redis", "linux-core", "kubernetes", "postgres")):
        ad = CartridgeQueryAdapter(
            dim=dim,
            rank=32,
            alpha=0.25,
            embedder_id=embedder_id,
            embedder_weight_sha256=embedder_sha,
            seed=10 + idx,
        )
        ad.B = (rng.standard_normal((dim, 32)) * 0.25).astype(np.float32)
        adapters[cid] = ad
        mounted.append(
            MountedCartridge(
                cartridge_id=cid,
                mount_order=idx,
                sidecar=CartridgeSidecarBundle(cartridge_id=cid, query_adapter=ad),
            )
        )

    q0 = rng.standard_normal(dim).astype(np.float64) * 3.7  # non-unit float64 input!
    q0_snap = q0.copy()
    q0.setflags(write=False)

    arbiter = MultiCartridgeArbiter()
    res = arbiter.fan_out_queries(q0, mounted, embedder_id=embedder_id, embedder_weight_sha256=embedder_sha)

    assert np.array_equal(q0, q0_snap), "fan_out_queries mutated caller q0!"
    assert set(res.per_cartridge.keys()) == {"redis", "linux-core", "kubernetes", "postgres"}

    # Verify each cartridge matches its own isolated projection and NOT a summed adapter
    q0_norm = res.q0_norm
    summed_res = sum(ad.alpha * (ad.B @ (ad.A @ q0_norm)) for ad in adapters.values())
    q_summed = (q0_norm + summed_res) / np.linalg.norm(q0_norm + summed_res)

    vectors = []
    for cid, ad in adapters.items():
        proj = res.per_cartridge[cid]
        expected = ad.project(q0, embedder_id=embedder_id, embedder_weight_sha256=embedder_sha)
        assert proj.adapter_applied is True
        assert proj.embedder_mismatch_bypassed is False
        assert np.allclose(proj.query_vector, expected, atol=1e-6)
        assert not np.allclose(proj.query_vector, q_summed, atol=1e-3), f"{cid} unexpectedly matches summed adapter!"
        assert proj.cos_to_q0 >= 0.94
        assert abs(float(np.linalg.norm(proj.query_vector)) - 1.0) < 1e-5
        vectors.append(proj.query_vector)

    # All 4 projections must be pairwise distinct
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.allclose(vectors[i], vectors[j], atol=1e-3)

    # Zero-vector q0 must not produce NaN or Inf
    zero_res = arbiter.fan_out_queries(np.zeros(dim, dtype=np.float32), mounted)
    for proj in zero_res.per_cartridge.values():
        assert np.all(np.isfinite(proj.query_vector))
        assert float(np.linalg.norm(proj.query_vector)) == 0.0


def test_hard_cosine_floor_0_94_under_adversarial_ood_vectors():
    """Hard residual cap + spherical-cap cosine floor guarantees cos(q_c, q_0) >= 0.94 for EVERY input."""
    rng = np.random.default_rng(2026)
    dim = 64
    rank = 32

    # Adversarial adapter #1: huge random weights (1000x scale)
    ad_huge = CartridgeQueryAdapter(dim=dim, rank=rank, alpha=0.35, max_residual_ratio=0.35, seed=1)
    ad_huge.A = (rng.standard_normal((rank, dim)) * 1000.0).astype(np.float32)
    ad_huge.B = (rng.standard_normal((dim, rank)) * 1000.0).astype(np.float32)

    # Adversarial adapter #2: explicitly anti-aligned residual pointing slightly backward (-q_0 + orthogonal)
    # This is the exact worst-case geometry where pure norm-clamp 0.35 would dip to sqrt(1 - 0.35^2) = 0.93675 < 0.94!
    ad_anti = CartridgeQueryAdapter(dim=dim, rank=rank, alpha=0.35, max_residual_ratio=0.35, seed=2)
    ad_anti.A = np.zeros((rank, dim), dtype=np.float32)
    ad_anti.B = np.zeros((dim, rank), dtype=np.float32)
    ad_anti.A[0, 0] = 1.0
    ad_anti.B[0, 0] = -0.35  # anti-aligned component along e_0
    ad_anti.B[1, 0] = 0.93675  # orthogonal component -> tangent worst case!
    ad_anti.B *= 10.0

    # Test worst-case e_0 directly on both 1D and 2D paths
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    q_1d = ad_anti.project(e0)
    q_2d = ad_anti.project(e0[None, :])[0]
    assert float(np.dot(q_1d, e0)) >= 0.94, f"1D adversarial worst-case dipped below 0.94: {float(np.dot(q_1d, e0))}"
    assert float(np.dot(q_2d, e0)) >= 0.94, f"2D adversarial worst-case dipped below 0.94: {float(np.dot(q_2d, e0))}"
    assert np.allclose(q_1d, q_2d, atol=1e-6)

    # Test 400 arbitrary random OOD vectors across scales and dtypes
    ood = rng.standard_normal((400, dim)).astype(np.float32) * rng.uniform(0.01, 100.0, size=(400, 1)).astype(np.float32)
    ood_hat = ood / np.linalg.norm(ood, axis=-1, keepdims=True)
    for ad in (ad_huge, ad_anti):
        proj_2d = ad.project(ood)
        cos_2d = np.sum(proj_2d * ood_hat, axis=-1)
        assert float(np.min(cos_2d)) >= 0.94 - 1e-6
        assert np.allclose(np.linalg.norm(proj_2d, axis=-1), 1.0, atol=1e-5)

        for i in range(40):
            q_i = ad.project(ood[i])
            c_i = float(np.dot(q_i, ood_hat[i]))
            assert c_i >= 0.94 - 1e-6
            assert np.allclose(q_i, proj_2d[i], atol=1e-5)


def test_infonce_training_lifts_recall_and_enforces_ood_gate():
    """Pure-NumPy InfoNCE trainer lifts domain Recall@5, passes OOD gate, and falls back to identity if OOD violated."""
    rng = np.random.default_rng(7)
    dim = 128
    sub_dim = 12
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, sub_dim * 2)))
    sub_in = q_orth[:, :sub_dim].astype(np.float32)
    sub_ood = q_orth[:, sub_dim : 2 * sub_dim].astype(np.float32)

    # Build rotation in domain subspace
    rot = np.eye(sub_dim, dtype=np.float32)
    c, s = math.cos(0.95), math.sin(0.95)
    for i in range(0, sub_dim - 1, 2):
        rot[i, i], rot[i, i + 1], rot[i + 1, i], rot[i + 1, i + 1] = c, -s, s, c

    n_keys = 160
    z_k = rng.standard_normal((n_keys, sub_dim)).astype(np.float32)
    bg_k = rng.standard_normal((n_keys, dim)).astype(np.float32) * 0.04
    keys = z_k @ sub_in.T + bg_k
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)

    def _sample(n: int):
        tgt = rng.integers(0, n_keys, size=n)
        q = (z_k[tgt] @ rot.T) @ sub_in.T + rng.standard_normal((n, dim)).astype(np.float32) * 0.05
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        return q, tgt

    q_tr, tgt_tr = _sample(220)
    q_ev, tgt_ev = _sample(120)
    hard_negs = rng.standard_normal((32, dim)).astype(np.float32)
    hard_negs /= np.linalg.norm(hard_negs, axis=-1, keepdims=True)

    ood_q = rng.standard_normal((64, sub_dim)).astype(np.float32) @ sub_ood.T + rng.standard_normal((64, dim)).astype(np.float32) * 0.15
    ood_q /= np.linalg.norm(ood_q, axis=-1, keepdims=True)

    def _r5(qs: np.ndarray) -> float:
        sims = qs @ keys.T
        top5 = np.argpartition(-sims, kth=5, axis=1)[:, :5]
        return float(np.mean(np.any(top5 == tgt_ev[:, None], axis=1)))

    raw_r5 = _r5(q_ev)
    ad = CartridgeQueryAdapter(dim=dim, rank=32, seed=42)
    assert ad.is_identity is True
    assert np.allclose(ad.project(q_ev), q_ev, atol=1e-6)

    stats = ad.fit_infonce(
        q_tr,
        keys[tgt_tr],
        neg_keys=hard_negs,
        ood_queries=ood_q,
        ood_keys=keys[:48],
        lambda_res=0.25,
        lambda_orth=0.02,
        max_ood_delta_mu=0.02,
        epochs=60,
        lr=1.5e-2,
        batch_size=64,
        seed=42,
    )
    adapted_r5 = _r5(ad.project(q_ev))
    assert stats["ood_gate_passed"] is True
    assert stats["fell_back_to_identity"] is False
    assert stats["ood_delta_mu"] <= 0.02
    assert stats["min_cos_to_q0"] >= 0.94
    assert adapted_r5 > raw_r5 + 0.05, f"Expected meaningful Recall@5 lift: raw={raw_r5:.4f} -> adapted={adapted_r5:.4f}"

    # Part B: Build-time OOD calibration gate rejection -> MUST fall back cleanly to exact identity!
    # Feed a coherent positive-attractor pair as OOD calibration so delta_mu_ood clearly exceeds limit
    ad_reject = CartridgeQueryAdapter(dim=dim, rank=32, seed=42)
    stats_rej = ad_reject.fit_infonce(
        q_tr,
        keys[tgt_tr],
        ood_queries=q_ev[:1],
        ood_keys=keys[tgt_ev[:1]],
        lambda_res=0.25,
        lambda_orth=0.02,
        max_ood_delta_mu=0.02,
        epochs=40,
        lr=1.5e-2,
        batch_size=64,
        seed=42,
    )
    assert stats_rej["ood_delta_mu"] > 0.02
    assert stats_rej["ood_gate_passed"] is False
    assert stats_rej["fell_back_to_identity"] is True
    assert ad_reject.alpha == 0.0
    assert ad_reject.is_identity is True
    assert np.allclose(ad_reject.project(q_ev), q_ev, atol=1e-6)


def test_zscore_normalization_prevents_scale_dominance_and_filters_stale_tombstones():
    """Z-score normalization prevents high-mean cartridge dominance; live .kvlayer tombstones give 0% stale reads."""
    ad_a = CartridgeQueryAdapter(dim=16, rank=4, score_mean=0.75, score_std=0.05)
    ad_b = CartridgeQueryAdapter(dim=16, rank=4, score_mean=0.20, score_std=0.05)
    mounted = [
        MountedCartridge(
            cartridge_id="cart_a",
            mount_order=0,
            sidecar=CartridgeSidecarBundle(cartridge_id="cart_a", query_adapter=ad_a),
            kvlayer_signals=KVLayerSignals(
                has_active_patches=True,
                tombstoned_block_ids=frozenset({"a_stale_1"}),
            ),
        ),
        MountedCartridge(
            cartridge_id="cart_b",
            mount_order=1,
            sidecar=CartridgeSidecarBundle(cartridge_id="cart_b", query_adapter=ad_b),
        ),
    ]
    cands = [
        # Stale base block with massive raw score -> MUST be filtered out!
        CandidateBlock("a_stale_1", "cart_a", raw_score=0.99, is_kvlayer=False),
        # Implicitly tombstoned base block replaced by a_patch_2 -> MUST be filtered out!
        CandidateBlock("a_stale_2", "cart_a", raw_score=0.98, is_kvlayer=False),
        # Live base block in A: raw=0.77 -> z = (0.77 - 0.75) / 0.05 = +0.40
        CandidateBlock("a_live_base", "cart_a", raw_score=0.77, is_kvlayer=False),
        # Live .kvlayer patch in A with SAME z=+0.40 as a_live_base -> must beat base via freshness tie-break!
        CandidateBlock("a_patch_2", "cart_a", raw_score=0.77, is_kvlayer=True, replaces_block_id="a_stale_2", freshness_rank=5),
        # Live base block in B: raw=0.50 -> z = (0.50 - 0.20) / 0.05 = +6.00 (MUST rank #1 despite lower raw score!)
        CandidateBlock("b_best", "cart_b", raw_score=0.50, is_kvlayer=False),
    ]

    arbiter = MultiCartridgeArbiter()
    merged = arbiter.merge_ranked_candidates(cands, mounted, top_k=10)

    assert merged.filtered_stale_count == 2
    ids = [m.block_id for m in merged.candidates]
    assert "a_stale_1" not in ids and "a_stale_2" not in ids
    assert ids == ["b_best", "a_patch_2", "a_live_base"]
    assert merged.candidates[0].z_score == pytest.approx(6.0, abs=1e-5)
    assert merged.candidates[1].is_kvlayer is True


def test_embedder_mismatch_gracefully_falls_back_to_q0():
    """Mismatched embedder_id, weight SHA prefix, or dim bypasses adapter without crashing."""
    rng = np.random.default_rng(5)
    ad = CartridgeQueryAdapter(
        dim=32,
        rank=8,
        alpha=0.30,
        embedder_id="BAAI/bge-small-en-v1.5",
        embedder_weight_sha256="1122334455667788aabbccddeeff0011",
        score_mean=0.42,
        score_std=0.11,
        seed=5,
    )
    ad.B = (rng.standard_normal((32, 8)) * 0.4).astype(np.float32)

    q0 = rng.standard_normal(32).astype(np.float32)
    q0_hat = q0 / np.linalg.norm(q0)
    mounted = [MountedCartridge("redis", 0, CartridgeSidecarBundle("redis", ad))]
    arbiter = MultiCartridgeArbiter()

    # Exact embedder_id + matching 16-char SHA prefix (even with different trailing chars) -> applied
    ok = arbiter.fan_out_queries(
        q0,
        mounted,
        embedder_id="BAAI/bge-small-en-v1.5",
        embedder_weight_sha256="11223344556677889999999999999999",
    )
    assert ok.per_cartridge["redis"].adapter_applied is True
    assert ok.per_cartridge["redis"].embedder_mismatch_bypassed is False
    assert not np.allclose(ok.get_query("redis"), q0_hat, atol=1e-3)

    # Mismatched embedder_id -> bypass & return q0_hat
    bad_id = arbiter.fan_out_queries(
        q0,
        mounted,
        embedder_id="BAAI/bge-m3",
        embedder_weight_sha256="1122334455667788aabbccddeeff0011",
    )
    assert bad_id.per_cartridge["redis"].adapter_applied is False
    assert bad_id.per_cartridge["redis"].embedder_mismatch_bypassed is True
    assert np.allclose(bad_id.get_query("redis"), q0_hat, atol=1e-6)

    # Mismatched SHA prefix -> bypass & return q0_hat
    bad_sha = arbiter.fan_out_queries(
        q0,
        mounted,
        embedder_id="BAAI/bge-small-en-v1.5",
        embedder_weight_sha256="deadbeef00000000aabbccddeeff0011",
    )
    assert bad_sha.per_cartridge["redis"].adapter_applied is False
    assert bad_sha.per_cartridge["redis"].embedder_mismatch_bypassed is True
    assert np.allclose(bad_sha.get_query("redis"), q0_hat, atol=1e-6)

    # Mismatched query dim (e.g., 64 vs 32) -> bypass & return normalized 64-d q0 without crashing
    q_big = rng.standard_normal(64).astype(np.float32)
    q_big_hat = q_big / np.linalg.norm(q_big)
    bad_dim = arbiter.fan_out_queries(q_big, mounted)
    assert bad_dim.per_cartridge["redis"].embedder_mismatch_bypassed is True
    assert np.allclose(bad_dim.get_query("redis"), q_big_hat, atol=1e-6)


def test_l8_arbitration_unanimous_escalate_vs_single_cartridge_rescue_and_kvlayer():
    """Rule 1: Unanimous abstain escalates; single-cartridge rescue or live .kvlayer symbol hit MUST HOP."""
    d = 64
    h = np.ones(d, dtype=np.float32)
    h.setflags(write=False)
    arbiter = MultiCartridgeArbiter(ArbitrationConfig())
    p_global = _make_constant_probe((0.05, 0.15, 0.85), hidden_size=d)

    # Case 1: Unanimous abstain -> ESCALATE
    m_unanimous = [
        MountedCartridge("linux-core", 0, _make_bundle_with_probe("linux-core", (0.02, 0.03, 0.97), hidden_size=d)),
        MountedCartridge("redis", 1, _make_bundle_with_probe("redis", (0.04, 0.08, 0.80), hidden_size=d)),
    ]
    d_esc = arbiter.arbitrate(h, m_unanimous, p_global)
    assert d_esc.action == "escalate"
    assert d_esc.rule_triggered == "rule1_joint_escalate"
    assert d_esc.dispatched_cartridges == []

    # Case 2: Single-cartridge rescue (`linux-core` p_esc=0.97 + `redis` p_esc=0.04, p_hop=0.91) -> HOP redis FIRST!
    m_rescue = [
        MountedCartridge("linux-core", 0, _make_bundle_with_probe("linux-core", (0.01, 0.02, 0.97), hidden_size=d)),
        MountedCartridge("redis", 1, _make_bundle_with_probe("redis", (0.05, 0.91, 0.04), hidden_size=d)),
    ]
    d_res = arbiter.arbitrate(h, m_rescue, p_global)
    assert d_res.action == "hop", "Single matching cartridge MUST rescue from false abstention!"
    assert d_res.rule_triggered == "rule3_targeted_hop"
    assert d_res.dispatched_cartridges[0] == "redis"

    # Case 3: Live `.kvlayer` exact_symbol_hit rescues unanimous abstain -> HOP redis FIRST!
    d_kv = arbiter.arbitrate(
        h,
        m_unanimous,
        p_global,
        kvlayer_signals={"redis": KVLayerSignals(has_active_patches=True, exact_symbol_hit=True)},
    )
    assert d_kv.action == "hop"
    assert d_kv.dispatched_cartridges[0] == "redis"


def test_l8_arbitration_early_stop_vs_specialist_hop_veto():
    """Rule 2: Global early stop answers unless any mounted specialist has p_hop_c >= tau_hop_veto (0.78)."""
    d = 64
    h = np.ones(d, dtype=np.float32)
    arbiter = MultiCartridgeArbiter(ArbitrationConfig())
    p_global = _make_constant_probe((0.88, 0.10, 0.04), hidden_size=d)

    # No specialist veto -> ANSWER NOW
    m_stop = [
        MountedCartridge("linux-core", 0, _make_bundle_with_probe("linux-core", (0.85, 0.25, 0.05), hidden_size=d)),
        MountedCartridge("redis", 1, _make_bundle_with_probe("redis", (0.70, 0.77, 0.08), hidden_size=d)),
    ]
    d_ans = arbiter.arbitrate(h, m_stop, p_global)
    assert d_ans.action == "answer"
    assert d_ans.rule_triggered == "rule2_early_stop"
    assert d_ans.dispatched_cartridges == []

    # Specialist `redis` has p_hop = 0.84 >= 0.78 -> VETOES premature stop and HOPS to redis!
    m_veto = [
        MountedCartridge("linux-core", 0, _make_bundle_with_probe("linux-core", (0.85, 0.20, 0.05), hidden_size=d)),
        MountedCartridge("redis", 1, _make_bundle_with_probe("redis", (0.12, 0.84, 0.04), hidden_size=d)),
    ]
    d_veto = arbiter.arbitrate(h, m_veto, p_global)
    assert d_veto.action == "hop"
    assert d_veto.rule_triggered == "rule3_targeted_hop"
    assert d_veto.dispatched_cartridges[0] == "redis"


def test_l8_arbitration_deterministic_tiebreak_and_top_m_cap_n8():
    """Rule 3: Exact 5-level deterministic tie-break ordering and top-m=2 dispatch cap across N=8 cartridges."""
    d = 64
    h = np.ones(d, dtype=np.float64)  # float64 read-only test too!
    h_snap = h.copy()
    h.setflags(write=False)

    p_global = _make_constant_probe((0.15, 0.70, 0.10), hidden_size=d)
    # Construct 8 cartridges testing every single tie-break criterion:
    # priority = p_hop * (1 - p_esc) + (0.15 if has_live_kvlayer_hit else 0.0)
    # c_top: priority = 0.80 * 0.90 = 0.720000
    # c_kv_tie: p_hop=0.45, p_esc=0.0, kv_hit=True -> priority = 0.45 + 0.15 = 0.600000 (beats non-kv 0.60 via tie-break #2!)
    # c_phop_hi: p_hop=0.75, p_esc=0.20 -> priority = 0.600000 (beats p_hop=0.60 via tie-break #3!)
    # c_l0_hi: p_hop=0.60, p_esc=0.0, l0=9 -> priority = 0.600000 (beats l0=3 via tie-break #4!)
    # c_order_2: p_hop=0.60, p_esc=0.0, l0=3, mount_order=2 (beats mount_order=5 via tie-break #5!)
    # c_order_5: p_hop=0.60, p_esc=0.0, l0=3, mount_order=5
    # c_low_1: priority = 0.20
    # c_low_2: priority = 0.10
    mounted = [
        MountedCartridge("c_low_2", 7, _make_bundle_with_probe("c_low_2", (0.1, 0.10, 0.0), hidden_size=d)),
        MountedCartridge("c_order_5", 5, _make_bundle_with_probe("c_order_5", (0.1, 0.60, 0.0), hidden_size=d)),
        MountedCartridge("c_order_2", 2, _make_bundle_with_probe("c_order_2", (0.1, 0.60, 0.0), hidden_size=d)),
        MountedCartridge("c_l0_hi", 6, _make_bundle_with_probe("c_l0_hi", (0.1, 0.60, 0.0), hidden_size=d)),
        MountedCartridge("c_phop_hi", 4, _make_bundle_with_probe("c_phop_hi", (0.1, 0.75, 0.20), hidden_size=d)),
        MountedCartridge(
            "c_kv_tie",
            3,
            _make_bundle_with_probe("c_kv_tie", (0.1, 0.45, 0.0), hidden_size=d),
            kvlayer_signals=KVLayerSignals(has_active_patches=True, patch_hit=True),
        ),
        MountedCartridge("c_top", 1, _make_bundle_with_probe("c_top", (0.1, 0.80, 0.10), hidden_size=d)),
        MountedCartridge("c_low_1", 0, _make_bundle_with_probe("c_low_1", (0.1, 0.20, 0.0), hidden_size=d)),
    ]
    l0_map = {"c_l0_hi": 9, "c_order_2": 3, "c_order_5": 3}

    arbiter = MultiCartridgeArbiter(ArbitrationConfig(top_m=2))
    dec = arbiter.arbitrate(h, mounted, p_global, lexical_l0_hits=l0_map)

    assert np.array_equal(h, h_snap), "arbitrate mutated caller h_l8!"
    assert dec.action == "hop"
    expected_full_order = [
        "c_top",
        "c_kv_tie",
        "c_phop_hi",
        "c_l0_hi",
        "c_order_2",
        "c_order_5",
        "c_low_1",
        "c_low_2",
    ]
    assert [s.cartridge_id for s in dec.ranked_cartridges] == expected_full_order
    assert dec.dispatched_cartridges == ["c_top", "c_kv_tie"]

    # Configurable top_m override
    dec3 = arbiter.arbitrate(h, mounted, p_global, lexical_l0_hits=l0_map, top_m=3)
    assert dec3.dispatched_cartridges == ["c_top", "c_kv_tie", "c_phop_hi"]


def test_l8_arbitration_mismatched_llm_dim_model_layer_graceful_fallback():
    """Mounting E2B (d=1536) or mismatched model/layer probes on 26B (d=2816) cleanly falls back to P_global."""
    d_26b = 2816
    h = np.random.default_rng(9).standard_normal(d_26b).astype(np.float32)
    p_global = _make_constant_probe((0.10, 0.82, 0.08), hidden_size=d_26b, layer_offset=-8, model_id="gemma-4-26b-a4b")

    mounted = [
        MountedCartridge(
            "e2b_1536",
            0,
            _make_bundle_with_probe("e2b_1536", (0.01, 0.01, 0.99), hidden_size=1536, layer_offset=-8, model_id="gemma-4-e2b"),
        ),
        MountedCartridge(
            "wrong_model",
            1,
            _make_bundle_with_probe("wrong_model", (0.01, 0.01, 0.99), hidden_size=d_26b, layer_offset=-8, model_id="llama-3-8b"),
        ),
        MountedCartridge(
            "wrong_layer",
            2,
            _make_bundle_with_probe("wrong_layer", (0.01, 0.01, 0.99), hidden_size=d_26b, layer_offset=-1, model_id="gemma-4-26b-a4b"),
        ),
        MountedCartridge("no_probe", 3, _make_bundle_with_probe("no_probe", None, hidden_size=d_26b)),
    ]

    arbiter = MultiCartridgeArbiter()
    dec = arbiter.arbitrate(
        h,
        mounted,
        p_global,
        runtime_model_id="gemma-4-26b-a4b",
        runtime_layer_offset=-8,
    )
    assert dec.action == "hop"
    by_id = {s.cartridge_id: s for s in dec.ranked_cartridges}
    for cid, expected_prefix in (
        ("e2b_1536", "hidden_size_mismatch"),
        ("wrong_model", "model_id_mismatch"),
        ("wrong_layer", "layer_offset_mismatch"),
        ("no_probe", "no_local_probe"),
    ):
        s = by_id[cid]
        assert s.used_fallback is True
        assert s.fallback_reason is not None and s.fallback_reason.startswith(expected_prefix)
        assert s.p_hop_flips == pytest.approx(0.82, abs=1e-4)
        assert s.p_escalate == pytest.approx(0.08, abs=1e-4)


def test_l8_arbitration_hop_budget_and_zero_delta_blocks_termination():
    """Rule 4: Hop budget (H_max=3) and delta_blocks==0 on hop_index>0 enforce monotonic termination."""
    d = 64
    h = np.ones(d, dtype=np.float32)
    arbiter = MultiCartridgeArbiter(ArbitrationConfig(max_hops=3, termination_suff_threshold=0.45))
    mounted = [MountedCartridge("redis", 0, _make_bundle_with_probe("redis", (0.10, 0.92, 0.03), hidden_size=d))]

    p_global_suff = _make_constant_probe((0.50, 0.80, 0.10), hidden_size=d)
    p_global_low = _make_constant_probe((0.30, 0.80, 0.10), hidden_size=d)

    # hop_index == 3 -> ANSWER if p_suff_g >= 0.45 else ESCALATE
    d_max_ans = arbiter.arbitrate(h, mounted, p_global_suff, hop_index=3, delta_blocks=5)
    assert d_max_ans.action == "answer" and d_max_ans.rule_triggered == "rule4_hop_budget_exhausted"
    assert d_max_ans.dispatched_cartridges == []

    d_max_esc = arbiter.arbitrate(h, mounted, p_global_low, hop_index=3, delta_blocks=5)
    assert d_max_esc.action == "escalate" and d_max_esc.rule_triggered == "rule4_hop_budget_exhausted"

    # hop_index == 1 with delta_blocks == 0 -> immediate monotonic termination
    d_zero_ans = arbiter.arbitrate(h, mounted, p_global_suff, hop_index=1, delta_blocks=0)
    assert d_zero_ans.action == "answer" and d_zero_ans.rule_triggered == "rule4_zero_delta_blocks"

    d_zero_esc = arbiter.arbitrate(h, mounted, p_global_low, hop_index=1, delta_blocks=0)
    assert d_zero_esc.action == "escalate" and d_zero_esc.rule_triggered == "rule4_zero_delta_blocks"

    # hop_index == 0 with delta_blocks == 0 -> does NOT prematurely terminate (first hop hasn't run yet!)
    d_hop0 = arbiter.arbitrate(h, mounted, p_global_low, hop_index=0, delta_blocks=0)
    assert d_hop0.action == "hop" and d_hop0.dispatched_cartridges == ["redis"]


@pytest.mark.parametrize("alias_comp", ["zstd", "zlib", "none"])
def test_sidecar_bundle_roundtrip_size_cap_tamper_and_tenant_isolation(tmp_path: Path, alias_comp: str):
    """Verify <1.0 MiB enforcement, orphan cleanup, SHA-256 tamper checks, tenant_salt isolation, and lossless round-trip."""
    rng = np.random.default_rng(33)
    adapter = CartridgeQueryAdapter(
        dim=384,
        rank=64,
        alpha=0.22,
        embedder_id="BAAI/bge-small-en-v1.5",
        embedder_weight_sha256="0123456789abcdef9999888877776666",
        score_mean=0.31,
        score_std=0.14,
        seed=33,
    )
    adapter.B = (rng.standard_normal((384, 64)) * 0.05).astype(np.float32)

    probe = ReadOnlyHopProbe(
        hidden_size=2816,
        bottleneck=32,
        arch="mlp",
        layer_offset=-8,
        model_id="google/gemma-4-26b-a4b-it",
        seed=33,
    )
    X_cal = rng.standard_normal((40, 2816)).astype(np.float32)
    Y_cal = rng.integers(0, 2, size=(40, 3)).astype(np.float32)
    temps = calibrate_probe_temperatures(probe, X_cal, Y_cal)

    alias = AliasGraph(
        expansions={"raxNode": ["rax.h", "raxInsert"], "sds": ["sds.h", "sdshdr8"]},
        negative_filters=["deps/", "Makefile"],
    )
    assert alias.expand_terms(["raxNode"]) == ["raxNode", "rax.h", "raxInsert"]
    assert alias.is_filtered("deps/hiredis/sds.c") is True
    assert alias.is_filtered("src/rax.c") is False

    bandit = KVLayerBanditRouter(policy="discounted_thompson", seed=7)
    bandit.update("redis:page_1", 0.95, context_bucket="rax")
    bandit.update("redis:page_2", 0.20, context_bucket="rax")

    bundle = CartridgeSidecarBundle(
        cartridge_id="redis",
        query_adapter=adapter,
        l8_hop_probe=probe,
        probe_temperatures=temps,
        alias_graph=alias,
        bandit_prior=bandit,
        metadata={"version": "v0.4.2"},
    )

    s_dir = tmp_path / f"redis_{alias_comp}.kvimage" / SIDECAR_DIRNAME
    save_info = bundle.save(s_dir, tenant_salt="acme-secret-salt", alias_compression=alias_comp, fp16_probe=True)
    assert save_info["total_bytes"] <= MAX_SIDECAR_BYTES, f"Exceeded 1 MiB: {save_info['total_bytes']:,} B"
    assert save_info["tenant_tag"] == compute_sidecar_tenant_tag("acme-secret-salt")

    # 1. Strict tenant isolation checks
    with pytest.raises(TenantIsolationError):
        CartridgeSidecarBundle.load(s_dir, tenant_salt="wrong-tenant")
    with pytest.raises(TenantIsolationError):
        CartridgeSidecarBundle.load(s_dir, tenant_salt=None)

    # Matching tenant loads cleanly & reproduces predictions accurately (FP16 round-trip tolerance)
    loaded = CartridgeSidecarBundle.load(s_dir, tenant_salt="acme-secret-salt")
    assert loaded.cartridge_id == "redis"
    assert loaded.tenant_tag == save_info["tenant_tag"]
    assert loaded.alias_graph.expansions == alias.expansions
    assert loaded.alias_graph.negative_filters == alias.negative_filters
    assert isinstance(loaded.bandit_prior, KVLayerBanditRouter)
    assert loaded.bandit_prior.to_dict()["total_updates"] == 2
    assert loaded.probe_temperatures == pytest.approx(temps, abs=1e-6)

    q = rng.standard_normal(384).astype(np.float32)
    assert np.allclose(bundle.query_adapter.project(q), loaded.query_adapter.project(q), atol=2e-3)
    h = rng.standard_normal(2816).astype(np.float32)
    assert loaded.l8_hop_probe is not None
    p0 = predict_probe_proba_calibrated(probe, h, temperatures=temps)
    p1 = predict_probe_proba_calibrated(loaded.l8_hop_probe, h, temperatures=loaded.probe_temperatures)
    assert np.allclose(p0, p1, atol=5e-3)

    # 2. Unscoped (tenant_salt=None) sidecar MUST reject non-None tenant_salt on load
    s_open = tmp_path / f"open_{alias_comp}.kvimage" / SIDECAR_DIRNAME
    bundle.save(s_open, tenant_salt=None, alias_compression=alias_comp)
    with pytest.raises(TenantIsolationError):
        CartridgeSidecarBundle.load(s_open, tenant_salt="acme-secret-salt")
    assert CartridgeSidecarBundle.load(s_open, tenant_salt=None).tenant_tag is None

    # 3. SHA-256 tamper detection (flip 1 byte in query_adapter.npz -> ValueError)
    qa_path = s_dir / "query_adapter.npz"
    raw = bytearray(qa_path.read_bytes())
    raw[-1] ^= 0xFF
    qa_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        CartridgeSidecarBundle.load(s_dir, tenant_salt="acme-secret-salt")

    # 4. Hard 1.0 MiB size cap rejection + ZERO orphan files/staging dirs left behind!
    oversized_parent = tmp_path / f"oversized_{alias_comp}"
    oversized_parent.mkdir(parents=True, exist_ok=True)
    oversized_target = oversized_parent / SIDECAR_DIRNAME
    # Force an incompressible > 1 MiB alias graph (or exceed strict max_bytes)
    huge_alias = AliasGraph(
        expansions={f"sym_{i}": [rng.bytes(128).hex()] for i in range(6000)},
        negative_filters=[],
    )
    big_bundle = CartridgeSidecarBundle(
        cartridge_id="too_big",
        query_adapter=adapter,
        l8_hop_probe=probe,
        alias_graph=huge_alias,
    )
    with pytest.raises(ValueError, match="exceeds"):
        big_bundle.save(oversized_target, alias_compression=alias_comp)
    assert not oversized_target.exists(), "Oversized save left orphan sidecar directory behind!"
    assert list(oversized_parent.iterdir()) == [], f"Oversized save left staging orphans: {list(oversized_parent.iterdir())}"


def test_eval_cartridge_sidecar_l4_dry_run_cpu_cli_smoke(tmp_path: Path):
    """Run `benchmarks/v042/eval_cartridge_sidecar_l4.py --dry-run-cpu --strict` in a fresh Zero-PyTorch subprocess."""
    out_dir = tmp_path / "v042_sidecar_eval"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""

    wrapper = (
        "import runpy, sys\n"
        f"sys.argv = [{str(EVAL_SCRIPT)!r}, '--dry-run-cpu', '--strict', "
        f"'--output-dir', {str(out_dir)!r}, '--n-l8-train', '600', '--probe-epochs', '35', '--bench-iters', '300', '--max-sidecar-ms', '5.0']\n"
        "try:\n"
        f"    runpy.run_path({str(EVAL_SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    if exc.code not in (0, None):\n"
        "        raise\n"
        "forbidden = ('torch', 'triton', 'transformers', 'modal', 'colab')\n"
        "leaked = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]\n"
        "assert not leaked, f'Forbidden imports leaked in --dry-run-cpu: {leaked}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", wrapper], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"CLI dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DONE |" in proc.stdout

    report = json.loads((out_dir / "eval_cartridge_sidecar_report.json").read_text(encoding="utf-8"))
    assert report["all_gates_pass"] is True
    assert report["readonly_drift_check"]["max_abs_logit_diff"] == 0.0
    assert report["readonly_drift_check"]["weights_unchanged"] is True
    assert report["kvlayer_freshness"]["stale_reads"] == 0
    assert report["ood_summary"]["min_cos_to_q0"] >= 0.94
    assert report["ood_summary"]["max_ood_delta_mu"] <= 0.02
    assert report["latency_ms"]["total_sidecar_ms"] < 5.0
    assert report["mean_recall_at_5_lift"] > 0.0
    assert report["arbitration_metrics"]["multi_cartridge_full_routing_accuracy"] > report["arbitration_metrics"]["single_global_probe_accuracy"]
    for cid in ("redis", "linux-core"):
        assert report["sidecar_artifacts"][cid]["total_bytes"] <= MAX_SIDECAR_BYTES


def test_probe_cache_soundness_inplace_mutations_and_readonly_fast_path():
    """Verify ZERO stale-cache reads under in-place mutations and exact parity on frozen read-only fast path."""
    rng = np.random.default_rng(77)
    d = 64
    h = rng.standard_normal(d).astype(np.float32)
    arb = MultiCartridgeArbiter()

    # 1. Linear probe: in-place mutation of b1[1] (interior element) & w1[5, 1] MUST take effect immediately
    pg = _make_constant_probe((0.05, 0.10, 0.90), hidden_size=d)
    pc_lin = _make_constant_probe((0.05, 0.05, 0.05), hidden_size=d)
    mc_lin = [MountedCartridge("redis", 0, CartridgeSidecarBundle("redis", CartridgeQueryAdapter(16, rank=4), l8_hop_probe=pc_lin))]

    d_before = arb.arbitrate(h, mc_lin, pg)
    assert d_before.ranked_cartridges[0].p_hop_flips == pytest.approx(0.05, abs=1e-4)

    pc_lin.b1[1] = 5.0  # interior bias head #2 (was invisible to corner-only signature!)
    d_after_b1 = arb.arbitrate(h, mc_lin, pg)
    assert d_after_b1.ranked_cartridges[0].p_hop_flips > 0.99

    pc_lin.b1[1] = 0.0
    pc_lin.w1[5, 1] = 10.0 / (h[5] if abs(h[5]) > 1e-3 else 1.0)
    d_after_w1 = arb.arbitrate(h, mc_lin, pg)
    expected_p = float(predict_probe_proba_calibrated(pc_lin, h)[1])
    assert d_after_w1.ranked_cartridges[0].p_hop_flips == pytest.approx(expected_p, abs=1e-5)

    # 2. MLP probe: in-place mutation of b2, w2, feat_mean, feat_inv_std MUST take effect immediately
    pm = ReadOnlyHopProbe(hidden_size=d, bottleneck=16, arch="mlp", standardize=True, layer_offset=-8, seed=11)
    mc_mlp = [MountedCartridge("mlp_c", 0, CartridgeSidecarBundle("mlp_c", CartridgeQueryAdapter(16, rank=4), l8_hop_probe=pm))]
    _ = arb.arbitrate(h, mc_mlp, pg)

    pm.b2[:] = np.array([8.0, -8.0, 0.0], dtype=np.float32)
    pm.feat_mean[:] = 2.5
    pm.feat_inv_std[:] = 0.5
    d_mlp_mut = arb.arbitrate(h, mc_mlp, pg)
    ref_mlp = predict_probe_proba_calibrated(pm, h)
    s_mlp = d_mlp_mut.ranked_cartridges[0]
    assert np.allclose([s_mlp.p_sufficient, s_mlp.p_hop_flips, s_mlp.p_escalate], ref_mlp, atol=1e-5)

    # 3. Frozen read-only probes engage stacked BLAS cache with exact numerical parity & clean replacement invalidation
    for p in (pg, pm):
        p.w1.setflags(write=False)
        p.b1.setflags(write=False)
        p.feat_mean.setflags(write=False)
        p.feat_inv_std.setflags(write=False)
        if p.w2 is not None and p.b2 is not None:
            p.w2.setflags(write=False)
            p.b2.setflags(write=False)

    d_frozen_1 = arb.arbitrate(h, mc_mlp, pg)
    assert len(arb._stacked_probe_cache) >= 1
    d_frozen_2 = arb.arbitrate(h, mc_mlp, pg)
    assert d_frozen_1.ranked_cartridges[0].p_sufficient == pytest.approx(d_frozen_2.ranked_cartridges[0].p_sufficient, abs=1e-6)
    assert np.allclose(
        [d_frozen_2.ranked_cartridges[0].p_sufficient, d_frozen_2.ranked_cartridges[0].p_hop_flips, d_frozen_2.ranked_cartridges[0].p_escalate],
        ref_mlp,
        atol=1e-5,
    )

    # Replacing pm.b2 with a new frozen array MUST invalidate cache cleanly
    new_b2 = np.array([-9.0, 9.0, 0.0], dtype=np.float32)
    new_b2.setflags(write=False)
    pm.b2 = new_b2
    d_replaced = arb.arbitrate(h, mc_mlp, pg)
    assert d_replaced.ranked_cartridges[0].p_hop_flips > 0.99


def test_sidecar_bundle_security_hardening_traversal_symlinks_untracked_temps_and_zipbomb(tmp_path: Path):
    """Verify bundle load() blocks confused-deputy path traversal, symlinks, untracked files, invalid temps, and zip bombs."""
    import hashlib
    import zlib

    d = 32
    ad = CartridgeQueryAdapter(dim=16, rank=4, seed=3)
    probe = _make_constant_probe((0.1, 0.8, 0.1), hidden_size=d, layer_offset=-8)

    # 1. Confused-deputy path traversal via l8_hop_probe.json `weights_file` escaping sidecar_v1/
    victim_dir = tmp_path / "victim_tenant"
    victim_probe = _make_constant_probe((0.99, 0.99, 0.99), hidden_size=d, layer_offset=-8)
    victim_probe.save(victim_dir / "l8_hop_probe.npz", json_path=victim_dir / "l8_hop_probe.json")

    atk_dir = tmp_path / "attacker" / SIDECAR_DIRNAME
    CartridgeSidecarBundle("attacker", ad, l8_hop_probe=probe).save(atk_dir)
    pj = atk_dir / "l8_hop_probe.json"
    pmeta = json.loads(pj.read_text(encoding="utf-8"))
    pmeta["weights_file"] = "../../victim_tenant/l8_hop_probe.npz"
    pj.write_text(json.dumps(pmeta), encoding="utf-8")
    mp = atk_dir / "sidecar_manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    raw_pj = pj.read_bytes()
    m["files"]["l8_hop_probe.json"] = {"sha256": hashlib.sha256(raw_pj).hexdigest(), "bytes": len(raw_pj)}
    mp.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe l8_hop_probe weights_file"):
        CartridgeSidecarBundle.load(atk_dir)

    # 2. Untracked smuggled file inflating directory size past 1.0 MiB MUST be rejected
    smug_dir = tmp_path / "smuggled" / SIDECAR_DIRNAME
    CartridgeSidecarBundle("redis", ad).save(smug_dir)
    (smug_dir / "evil_2mib.bin").write_bytes(b"X" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="untracked file"):
        CartridgeSidecarBundle.load(smug_dir)

    # 3. Symlink inside sidecar_v1/ MUST be rejected
    sym_dir = tmp_path / "symlinked" / SIDECAR_DIRNAME
    CartridgeSidecarBundle("redis", ad).save(sym_dir)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (sym_dir / "link.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        CartridgeSidecarBundle.load(sym_dir)

    # 4. Invalid probe_temperatures (0.0 / negative / NaN) rejected on load() AND inside arbitrate()
    temp_dir = tmp_path / "bad_temps" / SIDECAR_DIRNAME
    CartridgeSidecarBundle("redis", ad, l8_hop_probe=probe).save(temp_dir)
    mp_t = temp_dir / "sidecar_manifest.json"
    mt = json.loads(mp_t.read_text(encoding="utf-8"))
    mt["probe_meta"]["temperatures"] = [0.0, -1.0, 1.0]
    mp_t.write_text(json.dumps(mt), encoding="utf-8")
    with pytest.raises(ValueError, match="positive finite"):
        CartridgeSidecarBundle.load(temp_dir)

    bad_in_mem = CartridgeSidecarBundle("redis", ad, l8_hop_probe=probe, probe_temperatures=(0.0, 1.0, 1.0))
    arb = MultiCartridgeArbiter()
    with pytest.raises(ValueError, match="positive finite"):
        arb.arbitrate(np.ones(d, dtype=np.float32), [MountedCartridge("redis", 0, bad_in_mem)], probe)

    # 5. Decompression bomb in alias_graph.json.zlib (small compressed file expanding > 16 MiB) MUST be rejected
    bomb_dir = tmp_path / "zipbomb" / SIDECAR_DIRNAME
    CartridgeSidecarBundle("redis", ad).save(bomb_dir, alias_compression="zlib")
    bomb_raw = zlib.compress(b'{"expansions":{"a":["' + (b"x" * (18 * 1024 * 1024)) + b'"]},"negative_filters":[]}', level=9)
    assert len(bomb_raw) < 100_000  # tiny on disk, > 16 MiB decompressed!
    ag_path = bomb_dir / "alias_graph.json.zlib"
    ag_path.write_bytes(bomb_raw)
    mp_b = bomb_dir / "sidecar_manifest.json"
    mb = json.loads(mp_b.read_text(encoding="utf-8"))
    mb["files"]["alias_graph.json.zlib"] = {"sha256": hashlib.sha256(bomb_raw).hexdigest(), "bytes": len(bomb_raw)}
    mp_b.write_text(json.dumps(mb), encoding="utf-8")
    with pytest.raises(ValueError, match="safety cap"):
        CartridgeSidecarBundle.load(bomb_dir)

    # 6. Overwriting an existing valid sidecar with an oversized save preserves the existing bundle intact
    keep_dir = tmp_path / "atomic_keep" / SIDECAR_DIRNAME
    CartridgeSidecarBundle("keep_me", ad).save(keep_dir)
    rng = np.random.default_rng(1)
    huge_alias = AliasGraph(expansions={f"k{i}": [rng.bytes(128).hex()] for i in range(12000)})
    with pytest.raises(ValueError, match="exceeds"):
        CartridgeSidecarBundle("too_big", ad, alias_graph=huge_alias).save(keep_dir)
    assert CartridgeSidecarBundle.load(keep_dir).cartridge_id == "keep_me"


def test_adapter_and_arbiter_edge_cases_nan_epochs0_3d_negs_empty_and_duplicates():
    """Cover fit_infonce edge cases (epochs=0, 1D ood, ood_keys=None, 3D negs, N=1, rank=1/dim) and arbiter guards."""
    rng = np.random.default_rng(123)
    dim = 16
    q = rng.standard_normal((8, dim)).astype(np.float32)
    k = rng.standard_normal((8, dim)).astype(np.float32)
    arb = MultiCartridgeArbiter()

    # 1. epochs=0 preserves exact alpha=0.0 identity & B==0 reports adapter_applied=False
    ad0 = CartridgeQueryAdapter(dim=dim, rank=4, seed=1)
    st0 = ad0.fit_infonce(q, k, epochs=0)
    assert ad0.alpha == 0.0 and ad0.is_identity is True and st0["steps"] == 0
    ad_zero_b = CartridgeQueryAdapter(dim=dim, rank=4, alpha=0.25, seed=1)  # B is zeros
    fan0 = arb.fan_out_queries(q[0], [MountedCartridge("c0", 0, CartridgeSidecarBundle("c0", ad_zero_b))])
    assert fan0.per_cartridge["c0"].adapter_applied is False

    # 2. 1D ood_queries & ood_keys=None (defaults to pos_keys, actually running OOD gate!)
    ad1 = CartridgeQueryAdapter(dim=dim, rank=4, seed=2)
    st1 = ad1.fit_infonce(q, k, ood_queries=q[0], ood_keys=None, epochs=4, batch_size=4)
    assert st1["ood_delta_mu"] is not None

    # 3. 3D neg_keys (N, K, d), N=1 with explicit neg_keys, rank=1, rank=dim, and empty neg_keys rejection
    neg3 = rng.standard_normal((8, 4, dim)).astype(np.float32)
    for r in (1, dim):
        adr = CartridgeQueryAdapter(dim=dim, rank=r, seed=3)
        str_res = adr.fit_infonce(q, k, neg_keys=neg3, epochs=4, batch_size=4)
        assert str_res["steps"] > 0 and str_res["min_cos_to_q0"] >= 0.94

    ad_n1 = CartridgeQueryAdapter(dim=dim, rank=2, seed=4)
    st_n1 = ad_n1.fit_infonce(q[:1], k[:1], neg_keys=rng.standard_normal((3, dim)).astype(np.float32), epochs=3)
    assert st_n1["steps"] == 3

    with pytest.raises(ValueError, match="non-empty"):
        ad_n1.fit_infonce(q[:1], k[:1], neg_keys=np.zeros((0, dim), dtype=np.float32), epochs=2)

    # 4. Non-finite NaN/Inf inputs rejected cleanly in project, fan_out_queries, and arbitrate
    q_nan = q[0].copy()
    q_nan[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        ad1.project(q_nan)
    with pytest.raises(ValueError, match="non-finite"):
        arb.fan_out_queries(q_nan, [MountedCartridge("c", 0, CartridgeSidecarBundle("c", ad1))])

    pg = _make_constant_probe((0.15, 0.75, 0.10), hidden_size=32, model_id="gemma-4-26b-a4b")
    h_inf = np.ones(32, dtype=np.float32)
    h_inf[3] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        arb.arbitrate(h_inf, [], pg)

    # 5. Empty mounted_cartridges & top_m=0 terminate cleanly (never action="hop" with dispatched=[])
    h_ok = np.ones(32, dtype=np.float32)
    d_empty = arb.arbitrate(h_ok, [], pg)
    assert d_empty.action == "escalate" and d_empty.rule_triggered == "rule3_no_cartridges_to_dispatch"
    assert d_empty.dispatched_cartridges == []

    pg_mid = _make_constant_probe((0.50, 0.70, 0.10), hidden_size=32)
    d_empty_ans = arb.arbitrate(h_ok, [], pg_mid)
    assert d_empty_ans.action == "answer" and d_empty_ans.rule_triggered == "rule3_no_cartridges_to_dispatch"

    # 6. Duplicate cartridge_id & negative hop_index rejected
    mc_dup = [
        MountedCartridge("dup", 0, CartridgeSidecarBundle("dup", ad1, l8_hop_probe=pg)),
        MountedCartridge("dup", 1, CartridgeSidecarBundle("dup", ad1, l8_hop_probe=pg)),
    ]
    with pytest.raises(ValueError, match="Duplicate cartridge_id"):
        arb.fan_out_queries(q[0], mc_dup)
    with pytest.raises(ValueError, match="Duplicate cartridge_id"):
        arb.merge_ranked_candidates([], mc_dup)
    with pytest.raises(ValueError, match="Duplicate cartridge_id"):
        arb.arbitrate(h_ok, mc_dup, pg)
    with pytest.raises(ValueError, match="hop_index"):
        arb.arbitrate(h_ok, [], pg, hop_index=-1)

    # 7. runtime_model_id=None inherits global_probe.model_id for mismatch fallback
    wrong_m = _make_bundle_with_probe("other", (0.01, 0.01, 0.99), hidden_size=32, model_id="llama-3-8b")
    d_inh = arb.arbitrate(h_ok, [MountedCartridge("other", 0, wrong_m)], pg)
    assert d_inh.ranked_cartridges[0].used_fallback is True
    assert d_inh.ranked_cartridges[0].fallback_reason.startswith("model_id_mismatch")

    # 8. merge_ranked_candidates(..., fan_out=...) propagates embedder-mismatch (0.0, 1.0) z-score fallback
    ad_bound = CartridgeQueryAdapter(
        dim=dim, rank=4, alpha=0.2, embedder_id="embedder-v1", score_mean=0.80, score_std=0.02
    )
    ad_bound.B = rng.standard_normal((dim, 4)).astype(np.float32) * 0.2
    mc_b = [MountedCartridge("bound", 0, CartridgeSidecarBundle("bound", ad_bound))]
    fan_mis = arb.fan_out_queries(q[0], mc_b, embedder_id="different-embedder")
    m_res = arb.merge_ranked_candidates(
        [CandidateBlock("b1", "bound", raw_score=0.50)],
        mc_b,
        fan_out=fan_mis,
    )
    assert m_res.candidates[0].z_score == pytest.approx(0.50, abs=1e-5)

