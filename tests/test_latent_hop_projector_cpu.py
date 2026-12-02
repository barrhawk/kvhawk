#!/usr/bin/env python3
"""CPU verification tests (0.00 CU, Zero-PyTorch default) for `kvhawk.latent_hop_projector` and L4 eval harness.

Covers:
  1. Zero-PyTorch import purity (`import kvhawk`, `import kvhawk.latent_hop_projector`, and
     importing `benchmarks/v070/eval_latent_l8_hop_l4.py` NEVER load torch/triton/transformers/sklearn/modal/colab).
  2. Exact numerical gradient check of pure-NumPy InfoNCE + CosFace margin + cosine alignment gradients
     (`max_rel_err < 1e-4` across all parameters `w1, b1, w2, b2`, in-batch + 2D & 3D hard negatives, silu & gelu).
  3. Serialized `< 1 MiB` (`< 1,048,576` B) & `<= 768 KiB` target footprint for `hidden_dim=2816, embed_dim=384`
     (`bottleneck_dim=64` & `96`) and `hidden_dim=1536, embed_dim=384`, plus budget enforcement and zero orphan files.
  4. SHA-256 tamper detection, path-traversal rejection (`..`, absolute, subdirs, self-ref), and symlink rejection on `load()`.
  5. Single-sample CPU inference latency (`p50 < 0.2 ms` at `hidden_dim=2816, embed_dim=384`), `0.0` input mutation
     (including read-only arrays), unit-norm output, and finite zero-vector handling.
  6. Verified held-out `Recall@5` & `MRR` lift after pure-NumPy fitting (`fit_latent_hop_projector`), determinism.
  7. `SubconsciousHopController`:
       - `p_hop_flips < hop_threshold`: `action="answer"`, `0` decode tokens, `0` extra blocks fetched.
       - `p_hop_flips >= hop_threshold`: `action="latent_hop"`, `0` decode tokens, `0` stale/excluded block leaks
         (strictly excludes `hop1_bids` and tombstoned `.kvlayer` blocks even with cosine similarity `1.0`).
       - Optional symbol-graph 1-hop expansion (plain dict & real `SymbolGraphIndex`) with strict exclusion safety.
       - `LatentHopPlan.execute_pool0_swap(...)` integration with O(1) `swap_pool0_slab(...)` handles.
  8. Exact `compute_recall_at_k`, `compute_hit_at_k`, `compute_mrr` edge cases.
  9. Path hygiene (`0` hardcoded `/home/` paths) & end-to-end `eval_latent_l8_hop_l4.py --dry-run-cpu` CLI test.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kvhawk.hop_probe import ReadOnlyHopProbe
from kvhawk.latent_hop_projector import (
    LATENT_HOP_PROJECTOR_SCHEMA,
    MAX_PROJECTOR_SERIALIZED_BYTES,
    RECOMMENDED_FP16_BUDGET_BYTES,
    LatentHopPlan,
    LatentHopProjector,
    LatentHopProjectorConfig,
    SubconsciousHopController,
    WSMHopProbe,
    compute_hit_at_k,
    compute_mrr,
    compute_recall_at_k,
    fit_latent_hop_projector,
)
from kvhawk.symbol_graph import SymbolGraphIndex

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "v070" / "eval_latent_l8_hop_l4.py"


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Import Purity
# ---------------------------------------------------------------------------
def test_zero_pytorch_import_purity():
    """Fresh subprocess verifying Zero-PyTorch import hygiene across module, package, and eval script."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import importlib.util, sys; "
        "import kvhawk; "
        "import kvhawk.latent_hop_projector; "
        f"spec = importlib.util.spec_from_file_location('eval_l8_mod', {str(EVAL_SCRIPT)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "forbidden = ('torch', 'triton', 'transformers', 'sklearn', 'modal', 'colab'); "
        "leaked = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not leaked, f'Forbidden imports leaked: {leaked}'; "
        "print('ZERO_PYTORCH_PURITY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_PYTORCH_PURITY_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Exact Numerical Gradient Check (Pure-NumPy InfoNCE + Margin + Alignment)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "activation,hard_neg_mode,cosine_margin,align_weight",
    [
        ("silu", "none", 0.0, 0.0),
        ("silu", "2d", 0.08, 0.15),
        ("silu", "3d", 0.05, 0.10),
        ("gelu", "3d", 0.05, 0.05),
        ("relu", "2d", 0.04, 0.10),
    ],
)
def test_infonce_analytical_gradients_match_finite_differences(
    activation: str,
    hard_neg_mode: str,
    cosine_margin: float,
    align_weight: float,
):
    """Exact central finite-difference verification (`max_rel_err < 1e-4`) for all projector weights."""
    rng = np.random.default_rng(12345)
    d_in, r, d_out, bsz = 12, 6, 10, 5
    cfg = LatentHopProjectorConfig(
        hidden_dim=d_in,
        embed_dim=d_out,
        bottleneck_dim=r,
        activation=activation,
        standardize=True,
        temperature=0.12,
        cosine_margin=cosine_margin,
        align_weight=align_weight,
        seed=7,
    )
    proj = LatentHopProjector(cfg)
    proj.feat_mean = rng.normal(0.0, 0.3, size=(d_in,)).astype(np.float32)
    proj.feat_inv_std = rng.uniform(0.5, 1.5, size=(d_in,)).astype(np.float32)

    h_batch = rng.normal(0.0, 1.0, size=(bsz, d_in)).astype(np.float64)
    t_batch = rng.normal(0.0, 1.0, size=(bsz, d_out)).astype(np.float64)
    if hard_neg_mode == "none":
        hn = None
    elif hard_neg_mode == "2d":
        hn = rng.normal(0.0, 1.0, size=(4, d_out)).astype(np.float64)
    else:
        hn = rng.normal(0.0, 1.0, size=(bsz, 3, d_out)).astype(np.float64)

    params = {
        "w1": proj.w1.astype(np.float64).copy(),
        "b1": proj.b1.astype(np.float64).copy(),
        "w2": proj.w2.astype(np.float64).copy(),
        "b2": proj.b2.astype(np.float64).copy(),
    }

    base_loss, ana_grads = proj.infonce_loss_and_grads(
        h_batch,
        t_batch,
        hard_neg_emb=hn,
        params_override=params,
    )
    assert math.isfinite(base_loss)

    eps = 1e-6
    max_rel_err = 0.0
    for pname, arr in params.items():
        g_ana = ana_grads[pname]
        assert g_ana.shape == arr.shape
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])

            arr[idx] = orig + eps
            loss_p, _ = proj.infonce_loss_and_grads(h_batch, t_batch, hard_neg_emb=hn, params_override=params)

            arr[idx] = orig - eps
            loss_m, _ = proj.infonce_loss_and_grads(h_batch, t_batch, hard_neg_emb=hn, params_override=params)

            arr[idx] = orig
            g_num = (loss_p - loss_m) / (2.0 * eps)
            g_a = float(g_ana[idx])
            denom = max(1e-8, abs(g_num) + abs(g_a))
            rel_err = abs(g_num - g_a) / denom
            if rel_err > max_rel_err:
                max_rel_err = rel_err
            it.iternext()

    assert max_rel_err < 1e-4, f"max_rel_err={max_rel_err:.3e} >= 1e-4 for ({activation}, {hard_neg_mode})"


# ---------------------------------------------------------------------------
# 3. `< 1 MiB` Serialized Footprint, Round-Trip Parity & Budget Guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "hidden_dim,bottleneck_dim,embed_dim",
    [
        (2816, 64, 384),  # Gemma 4 26B-A4B compact r=64
        (2816, 96, 384),  # Gemma 4 26B-A4B r=96 (still <= 768 KiB!)
        (1536, 64, 384),  # Gemma 4 E2B r=64
    ],
)
def test_serialized_size_under_1mib_and_roundtrip(
    tmp_path: Path,
    hidden_dim: int,
    bottleneck_dim: int,
    embed_dim: int,
):
    cfg = LatentHopProjectorConfig(
        hidden_dim=hidden_dim,
        embed_dim=embed_dim,
        bottleneck_dim=bottleneck_dim,
        model_id="google/gemma-4-26B-A4B-it" if hidden_dim == 2816 else "google/gemma-4-E2B-it",
        seed=42,
    )
    proj = LatentHopProjector(cfg)
    npz_path = tmp_path / f"proj_{hidden_dim}_{bottleneck_dim}.npz"
    info = proj.save(npz_path, compress=True, fp16_weights=True)

    assert info["total_bytes"] < MAX_PROJECTOR_SERIALIZED_BYTES
    assert info["total_bytes"] <= RECOMMENDED_FP16_BUDGET_BYTES
    assert info["within_1mib_ceiling"] is True
    assert info["within_768kib_target"] is True

    reloaded_npz = LatentHopProjector.load(npz_path, verify_sha256=True)
    reloaded_json = LatentHopProjector.load(npz_path.with_suffix(".json"), verify_sha256=True)

    rng = np.random.default_rng(99)
    h_test = rng.standard_normal((8, hidden_dim)).astype(np.float32)
    q0 = proj.project(h_test)
    q1 = reloaded_npz.project(h_test)
    q2 = reloaded_json.project(h_test)
    # FP16 weight quantization preserves high cosine similarity (> 0.999)
    assert float(np.min(np.sum(q0 * q1, axis=1))) > 0.999
    assert np.allclose(q1, q2, atol=1e-7)


def test_oversized_config_and_save_budget_rejected_cleanly(tmp_path: Path):
    # Config exceeding 1 MiB FP16 estimate raises at init
    with pytest.raises(ValueError, match="1 MiB ceiling"):
        LatentHopProjectorConfig(hidden_dim=2816, embed_dim=384, bottleneck_dim=256)

    # Strict custom max_bytes on save leaves ZERO orphan files on failure
    proj = LatentHopProjector(LatentHopProjectorConfig(hidden_dim=256, embed_dim=64, bottleneck_dim=32))
    out_npz = tmp_path / "tight_budget.npz"
    with pytest.raises(ValueError, match="ceiling"):
        proj.save(out_npz, max_bytes=256)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# 4. SHA-256 Tamper Detection & Path-Traversal / Symlink Rejection
# ---------------------------------------------------------------------------
def test_load_rejects_tampering_path_traversal_and_symlinks(tmp_path: Path):
    proj = LatentHopProjector(LatentHopProjectorConfig(hidden_dim=64, embed_dim=32, bottleneck_dim=16))
    art_dir = tmp_path / "art"
    art_dir.mkdir()
    npz_path = art_dir / "head.npz"
    proj.save(npz_path, compress=True, fp16_weights=True)
    json_path = npz_path.with_suffix(".json")
    orig_json_text = json_path.read_text(encoding="utf-8")

    # 1. Path traversal attempts in manifest `weights_file`
    for bad_ref in ("../escape.npz", "/etc/passwd", "sub/head.npz", "..\\escape.npz", "head.json", ""):
        meta = json.loads(orig_json_text)
        meta["weights_file"] = bad_ref
        json_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError):
            LatentHopProjector.load(json_path)

    # Restore valid manifest
    json_path.write_text(orig_json_text, encoding="utf-8")

    # 2. Symlink rejection on both `.json` and `.npz`
    sym_json = art_dir / "link.json"
    sym_json.symlink_to(json_path)
    with pytest.raises(ValueError, match="symlink"):
        LatentHopProjector.load(sym_json)
    sym_json.unlink()

    outside_npz = tmp_path / "outside.npz"
    outside_npz.write_bytes(npz_path.read_bytes())
    npz_bytes_backup = npz_path.read_bytes()
    npz_path.unlink()
    npz_path.symlink_to(outside_npz)
    with pytest.raises(ValueError, match="symlink"):
        LatentHopProjector.load(json_path)
    npz_path.unlink()
    npz_path.write_bytes(npz_bytes_backup)

    # 3. 1-byte tamper in `.npz` triggers SHA-256 mismatch
    tampered = bytearray(npz_bytes_backup)
    tampered[-1] ^= 0xFF
    npz_path.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        LatentHopProjector.load(json_path, verify_sha256=True)

    # Restore valid npz for archive hardening checks
    npz_path.write_bytes(npz_bytes_backup)

    # 4. Non-UTF-8 manifest raises clean ValueError (not UnicodeDecodeError)
    bad_utf8 = art_dir / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match="Corrupted"):
        LatentHopProjector.load(bad_utf8)

    # 5. Truncated .npz raises clean ValueError (not zipfile.BadZipFile)
    trunc_npz = art_dir / "trunc.npz"
    trunc_npz.write_bytes(npz_bytes_backup[:32])
    trunc_meta = json.loads(orig_json_text)
    trunc_meta["weights_file"] = "trunc.npz"
    trunc_meta["weights_bytes"] = trunc_npz.stat().st_size
    trunc_json = art_dir / "trunc.json"
    trunc_json.write_text(json.dumps(trunc_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        LatentHopProjector.load(trunc_json, verify_sha256=False)

    # 6. Zip-bomb .npz & smuggled extra zip entries are strictly rejected
    import zipfile

    zb_npz = art_dir / "zb.npz"
    with zipfile.ZipFile(zb_npz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ("w1.npy", "b1.npy", "w2.npy", "b2.npy", "feat_mean.npy", "feat_inv_std.npy"):
            zf.writestr(name, b"\x00" * (2 * 1024 * 1024))  # 12 MiB total uncompressed > 8 MiB cap
    zb_meta = json.loads(orig_json_text)
    zb_meta["weights_file"] = "zb.npz"
    zb_meta["weights_bytes"] = zb_npz.stat().st_size
    zb_json = art_dir / "zb.json"
    zb_json.write_text(json.dumps(zb_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="safety cap"):
        LatentHopProjector.load(zb_json, verify_sha256=False)

    smug_npz = art_dir / "smug.npz"
    with zipfile.ZipFile(npz_path, "r") as zin, zipfile.ZipFile(smug_npz, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("evil_extra.bin", b"smuggled")
    smug_meta = json.loads(orig_json_text)
    smug_meta["weights_file"] = "smug.npz"
    smug_meta["weights_bytes"] = smug_npz.stat().st_size
    smug_json = art_dir / "smug.json"
    smug_json.write_text(json.dumps(smug_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected .npz archive entries"):
        LatentHopProjector.load(smug_json, verify_sha256=False)

    # 7. FP16 overflow on save is rejected upfront (no corrupt artifact written)
    ov_proj = LatentHopProjector(LatentHopProjectorConfig(hidden_dim=16, embed_dim=8, bottleneck_dim=4))
    ov_proj.w1[0, 0] = 1e5
    ov_path = art_dir / "overflow.npz"
    with pytest.raises(ValueError, match="non-finite"):
        ov_proj.save(ov_path, fp16_weights=True)
    assert not ov_path.exists()
    assert not ov_path.with_suffix(".json").exists()


# ---------------------------------------------------------------------------
# 5. CPU Inference Latency (< 0.2 ms p50), Zero Mutation & Edge Inputs
# ---------------------------------------------------------------------------
def test_cpu_latency_and_zero_mutation():
    cfg = LatentHopProjectorConfig(hidden_dim=2816, embed_dim=384, bottleneck_dim=64, seed=11)
    proj = LatentHopProjector(cfg).freeze()

    rng = np.random.default_rng(11)
    h_rw = rng.standard_normal((2816,)).astype(np.float32)
    h_snap = h_rw.copy()
    q1 = proj.project(h_rw)
    assert np.array_equal(h_rw, h_snap), "Input hidden vector h_l8 was mutated!"
    assert q1.shape == (384,)
    assert q1.dtype == np.float32
    assert float(np.linalg.norm(q1)) == pytest.approx(1.0, abs=1e-5)

    # Read-only input array must work cleanly
    h_ro = h_rw.copy()
    h_ro.setflags(write=False)
    q_ro = proj.project(h_ro)
    assert np.allclose(q1, q_ro, atol=1e-7)

    # Zero-vector input produces finite output without NaN/Inf
    q_zero = proj.project(np.zeros((2816,), dtype=np.float32))
    assert np.all(np.isfinite(q_zero))

    # Non-finite 2D rows (Inf / NaN) must produce finite zeros, never NaN leakage
    h_bad = np.vstack([h_rw, np.full((2816,), np.inf, dtype=np.float32), np.full((2816,), np.nan, dtype=np.float32)])
    q_bad = proj.project(h_bad)
    assert q_bad.shape == (3, 384)
    assert np.all(np.isfinite(q_bad))
    assert np.allclose(q_bad[0], q1, atol=1e-6)
    assert np.all(q_bad[1] == 0.0) and np.all(q_bad[2] == 0.0)

    # Empty batch returns (0, embed_dim)
    q_empty = proj.project(np.zeros((0, 2816), dtype=np.float32))
    assert q_empty.shape == (0, 384)

    # Measure single-sample CPU latency p50 (< 0.2 ms strict requirement)
    for _ in range(30):
        _ = proj.project(h_ro)
    lat_ms = []
    for _ in range(300):
        t0 = time.perf_counter()
        _ = proj.project(h_ro)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.percentile(lat_ms, 50))
    assert p50_ms < 0.2, f"Single-sample CPU p50 latency {p50_ms:.4f} ms >= 0.2 ms"


# ---------------------------------------------------------------------------
# 6. Verified Held-Out Recall@5 Lift & Determinism
# ---------------------------------------------------------------------------
def test_fit_lifts_heldout_recall_at_5_and_is_deterministic():
    rng = np.random.default_rng(2026)
    hidden_dim, embed_dim, n_blocks = 256, 64, 80
    block_emb = rng.standard_normal((n_blocks, embed_dim)).astype(np.float32)
    block_emb /= np.linalg.norm(block_emb, axis=1, keepdims=True)
    block_ids = tuple(f"b{i}" for i in range(n_blocks))

    # Latent encoder mapping target embedding -> nonlinear L-8 hidden state
    u_enc = rng.standard_normal((embed_dim, 32)).astype(np.float32) / math.sqrt(embed_dim)
    v_enc = rng.standard_normal((32, hidden_dim)).astype(np.float32) / math.sqrt(32)

    def _make_split(n: int, shift_std: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[tuple[str, ...]]]:
        shift = rng.normal(0.0, shift_std, size=(hidden_dim,)).astype(np.float32)
        h_arr = np.empty((n, hidden_dim), dtype=np.float32)
        t_arr = np.empty((n, embed_dim), dtype=np.float32)
        hn_arr = np.empty((n, 2, embed_dim), dtype=np.float32)
        oracles: list[str] = []
        hop1s: list[tuple[str, ...]] = []
        for i in range(n):
            orc = int(rng.integers(0, n_blocks))
            d1 = (orc + 1) % n_blocks
            d2 = (orc + 2) % n_blocks
            h_arr[i] = (
                2.5 * (np.tanh(block_emb[orc] @ u_enc * 2.0) @ v_enc)
                + shift
                + rng.normal(0.0, 0.08, size=(hidden_dim,)).astype(np.float32)
            )
            t_arr[i] = block_emb[orc]
            hn_arr[i, 0] = block_emb[d1]
            hn_arr[i, 1] = block_emb[d2]
            oracles.append(block_ids[orc])
            hop1s.append((block_ids[d1], block_ids[d2]))
        return h_arr, t_arr, hn_arr, oracles, hop1s

    h_tr, t_tr, hn_tr, _, _ = _make_split(240, shift_std=0.04)
    h_val, t_val, _, _, _ = _make_split(60, shift_std=0.05)
    h_ho, _, _, orc_ho, h1_ho = _make_split(100, shift_std=0.08)

    # Baseline: untrained projector
    untrained = LatentHopProjector(LatentHopProjectorConfig(hidden_dim=hidden_dim, embed_dim=embed_dim, bottleneck_dim=32, seed=42))
    ctrl_untrained = SubconsciousHopController(untrained, hop_probe=None, top_k=5)
    res_before = ctrl_untrained.evaluate_retrieval(
        h_ho, block_emb, orc_ho, block_ids=block_ids, hop1_bids_list=h1_ho, ks=(1, 5), force_hop=True
    )

    # Fit twice with same seed to verify exact determinism
    proj_a, met_a = fit_latent_hop_projector(
        h_tr, t_tr, hard_neg_emb=hn_tr, h_l8_val=h_val, target_emb_val=t_val,
        bottleneck_dim=32, epochs=40, lr=5e-3, batch_size=32, seed=42,
    )
    proj_b, met_b = fit_latent_hop_projector(
        h_tr, t_tr, hard_neg_emb=hn_tr, h_l8_val=h_val, target_emb_val=t_val,
        bottleneck_dim=32, epochs=40, lr=5e-3, batch_size=32, seed=42,
    )
    assert np.array_equal(proj_a.w1, proj_b.w1)
    assert np.array_equal(proj_a.w2, proj_b.w2)
    assert met_a["final_train_loss"] < met_a["initial_train_loss"]

    ctrl_trained = SubconsciousHopController(proj_a, hop_probe=None, top_k=5)
    res_after = ctrl_trained.evaluate_retrieval(
        h_ho, block_emb, orc_ho, block_ids=block_ids, hop1_bids_list=h1_ho, ks=(1, 5), force_hop=True
    )

    assert res_after["decode_tokens_spent"] == 0
    assert res_after["excluded_block_leaks"] == 0
    assert res_after["recall_at_5"] > res_before["recall_at_5"] + 0.50
    assert res_after["recall_at_5"] >= 0.75
    assert res_after["mrr"] >= 0.55


# ---------------------------------------------------------------------------
# 7. SubconsciousHopController Gating, Exclusion Safety, Graph Expansion & Pool-0 Swap
# ---------------------------------------------------------------------------
def test_subconscious_hop_controller_gating_exclusion_and_swap():
    rng = np.random.default_rng(77)
    hidden_dim, embed_dim = 64, 32
    proj = LatentHopProjector(LatentHopProjectorConfig(hidden_dim=hidden_dim, embed_dim=embed_dim, bottleneck_dim=16, seed=3))

    # Build a deterministic WSMHopProbe whose p_hop_flips responds directly to h[0]
    probe = WSMHopProbe(hidden_size=hidden_dim, arch="linear", standardize=False)
    probe.w1 = np.zeros((hidden_dim, 3), dtype=np.float32)
    probe.b1 = np.zeros((3,), dtype=np.float32)
    probe.w1[0, 1] = 10.0  # head 1 = p_hop_flips
    probe.w1[0, 0] = -10.0  # head 0 = p_sufficient

    # Candidate embeddings: place EXACT copies of q_hat into a hop1 block AND a tombstoned block!
    h_hop = rng.standard_normal((hidden_dim,)).astype(np.float32)
    h_hop[0] = 2.0  # p_hop_flips ~= sigmoid(20) ~= 1.0
    q_expected = proj.project(h_hop)

    n_blocks = 20
    embs = rng.standard_normal((n_blocks, embed_dim)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    # Blocks 0 and 1 have cosine == 1.0 with q_expected, but block 0 is already mounted (hop1) and block 1 is tombstoned!
    embs[0] = q_expected
    embs[1] = q_expected
    # Block 7 is a valid missing target with high cosine
    embs[7] = q_expected * 0.95 + embs[7] * 0.05
    embs[7] /= np.linalg.norm(embs[7])

    block_ids = tuple(range(n_blocks))

    # 1. Below hop_threshold -> action="answer", 0 decode tokens, 0 blocks fetched
    h_nohop = h_hop.copy()
    h_nohop[0] = -2.0  # p_hop_flips ~= sigmoid(-20) ~= 0.0
    ctrl = SubconsciousHopController(proj, probe, hop_threshold=0.45, top_k=5)
    plan_ans = ctrl.plan_hop(h_nohop, embs, block_ids=block_ids, hop1_bids=(0, 2), tombstoned_bids=(1,))
    assert plan_ans.action == "answer"
    assert plan_ans.should_hop is False
    assert plan_ans.decode_tokens_spent == 0
    assert plan_ans.selected_block_ids == ()
    assert plan_ans.query_vector is None
    assert plan_ans.projection_ms == 0.0
    assert plan_ans.retrieval_ms == 0.0
    assert plan_ans.mounted_pool0_block_ids == (0, 2)

    # 2. Above hop_threshold -> action="latent_hop", 0 decode tokens, 0 leaks of hop1 or tombstoned blocks!
    plan_hop = ctrl.plan_hop(h_hop, embs, block_ids=block_ids, hop1_bids=(0, 2), tombstoned_bids=(1, 2))
    assert plan_hop.action == "latent_hop"
    assert plan_hop.should_hop is True
    assert plan_hop.decode_tokens_spent == 0
    assert len(plan_hop.selected_block_ids) == 5
    assert plan_hop.selected_block_ids[0] == 7
    # Strict exclusion: neither hop1 (0, 2) nor tombstoned (1, 2) may appear in selected_block_ids!
    assert set(plan_hop.selected_block_ids).isdisjoint({0, 1, 2})
    # Tombstoned block 2 is ALSO removed from mounted_pool0_block_ids!
    assert 1 not in plan_hop.mounted_pool0_block_ids
    assert 2 not in plan_hop.mounted_pool0_block_ids
    assert plan_hop.mounted_pool0_block_ids[0] == 0

    # 3. Symbol-graph 1-hop expansion (dict + real SymbolGraphIndex) lifts neighbor WITHOUT leaking excluded blocks
    # Pick block 15 (low cosine), link it from mounted hop1 block 0, AND link tombstoned block 1 from 0
    embs[15] = q_expected * 0.75 + embs[15] * 0.25
    embs[15] /= np.linalg.norm(embs[15])
    adj = {0: [1, 15]}  # 1 is tombstoned (must be blocked!), 15 is valid neighbor (must be boosted!)
    ctrl_graph = SubconsciousHopController(proj, probe, hop_threshold=0.45, top_k=5, symbol_graph=adj, graph_expansion_weight=0.50)
    plan_g = ctrl_graph.plan_hop(h_hop, embs, block_ids=block_ids, hop1_bids=(0,), tombstoned_bids=(1,))
    assert 1 not in plan_g.selected_block_ids
    assert 0 not in plan_g.selected_block_ids
    assert 15 in plan_g.selected_block_ids
    assert 15 in plan_g.expanded_block_ids

    # Also test real SymbolGraphIndex duck-type compatibility
    sg = SymbolGraphIndex()
    sg._set_out_edges(0, (1, 15))
    ctrl_sg = SubconsciousHopController(proj, probe, hop_threshold=0.45, top_k=5, symbol_graph=sg, graph_expansion_weight=0.50)
    plan_sg = ctrl_sg.plan_hop(h_hop, embs, block_ids=block_ids, hop1_bids=(0,), tombstoned_bids=(1,))
    assert 1 not in plan_sg.selected_block_ids
    assert 15 in plan_sg.selected_block_ids
    assert 15 in plan_sg.expanded_block_ids

    # 4. Pool-0 O(1) swap execution against mock TwoPointerModelKVCache
    class _MockHandle:
        def __init__(self, slab: Any):
            self.pool0 = slab
            self.total_len = len(slab)

        def swap_pool0_slab(self, new_slab: Any) -> Any:
            old = self.pool0
            self.pool0 = new_slab
            self.total_len = len(new_slab)
            return old

    class _MockTwoPointerModelKVCache:
        def __init__(self):
            self.handles = {0: _MockHandle((0,)), 4: _MockHandle((0,))}
            self.layer_len = {0: 1, 4: 1}
            self.seq_len = 1

    mock_cache = _MockTwoPointerModelKVCache()
    swap_res = plan_hop.execute_pool0_swap(mock_cache, lambda bids: tuple(bids))
    assert swap_res["swapped"] is True
    assert swap_res["decode_tokens_spent"] == 0
    assert mock_cache.handles[0].pool0 == plan_hop.mounted_pool0_block_ids
    assert mock_cache.seq_len == len(plan_hop.mounted_pool0_block_ids)

    # No-op swap when plan_ans.should_hop is False
    noop_res = plan_ans.execute_pool0_swap(mock_cache, lambda bids: tuple(bids))
    assert noop_res["swapped"] is False
    assert noop_res["decode_tokens_spent"] == 0


def test_controller_and_metric_edge_cases():
    proj = LatentHopProjector(LatentHopProjectorConfig(hidden_dim=16, embed_dim=8, bottleneck_dim=8))
    ctrl = SubconsciousHopController(proj, hop_probe=None, top_k=5)
    h = np.ones((16,), dtype=np.float32)

    # Empty block pool -> graceful empty selection
    plan_empty = ctrl.plan_hop(h, np.zeros((0, 8), dtype=np.float32), block_ids=(), p_hop_flips_override=0.9)
    assert plan_empty.should_hop is True
    assert plan_empty.selected_block_ids == ()
    assert plan_empty.decode_tokens_spent == 0

    # All blocks tombstoned -> 0 leaks, empty selection
    embs = np.eye(3, 8, dtype=np.float32)
    plan_all_tomb = ctrl.plan_hop(h, embs, block_ids=("a", "b", "c"), tombstoned_bids=("a", "b", "c"), p_hop_flips_override=0.9)
    assert plan_all_tomb.selected_block_ids == ()

    # Metrics exactness & edge cases
    assert compute_recall_at_k([["a", "b", "c"], ["x", "y"]], [["b", "c"], ["z"]], k=2) == pytest.approx(0.25)
    assert compute_hit_at_k([["a", "b", "c"], ["x", "y"]], [["b", "c"], ["z"]], k=2) == pytest.approx(0.5)
    assert compute_mrr([["a", "b", "c"], ["x", "z"]], [["b"], ["z"]]) == pytest.approx(0.5)
    assert math.isnan(compute_recall_at_k([], [], k=5))
    assert math.isnan(compute_mrr([], []))
    with pytest.raises(ValueError):
        compute_recall_at_k([["a"]], [["a"]], k=0)


# ---------------------------------------------------------------------------
# 8. Path Hygiene & Turnkey Colab L4 Script `--dry-run-cpu` End-to-End Test
# ---------------------------------------------------------------------------
def test_eval_script_path_hygiene_and_dry_run_cpu(tmp_path: Path):
    # Static path hygiene: ZERO hardcoded `/home/` paths!
    script_text = EVAL_SCRIPT.read_text(encoding="utf-8")
    assert "/home/" not in script_text, "eval_latent_l8_hop_l4.py contains hardcoded /home/ path!"

    out_json = tmp_path / "dry_run_report.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_SCRIPT),
            "--dry-run-cpu",
            "--hidden-dim",
            "2816",
            "--embed-dim",
            "384",
            "--bottleneck-dim",
            "64",
            "--epochs",
            "30",
            "--n-train",
            "320",
            "--n-val",
            "80",
            "--n-heldout",
            "120",
            "--n-blocks",
            "128",
            "--output",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["cu_spent"] == 0.0
    assert report["artifact"]["total_bytes"] < MAX_PROJECTOR_SERIALIZED_BYTES
    assert report["invariants"]["decode_tokens_spent"] == 0
    assert report["invariants"]["excluded_block_leaks"] == 0
    assert report["invariants"]["max_input_mutation"] == 0.0
    assert report["gains"]["recall_at_5_lift_vs_random"] >= 0.30
    assert report["gains"]["decode_tokens_saved_per_hop"] == 32
    assert report["heldout_latent_dense"]["projection_ms_p50"] < 0.2
    assert "Wrote eval report" in proc.stdout


# ---------------------------------------------------------------------------
# 9. Regression Tests: Config Honoring, 1D/2D Parity, Atomic Swap Rollback, NaN Safety, Live L4 Wiring
# ---------------------------------------------------------------------------
def test_fit_honors_config_hyperparams_and_validates_inputs():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 32)).astype(np.float32)
    y = rng.standard_normal((16, 16)).astype(np.float32)

    cfg_a = LatentHopProjectorConfig(
        hidden_dim=32, embed_dim=16, bottleneck_dim=8,
        temperature=0.5, cosine_margin=0.25, align_weight=2.0, seed=1,
    )
    cfg_b = LatentHopProjectorConfig(
        hidden_dim=32, embed_dim=16, bottleneck_dim=8,
        temperature=0.05, cosine_margin=0.0, align_weight=0.0, seed=1,
    )
    pa, ma = fit_latent_hop_projector(x, y, config=cfg_a, epochs=5, seed=1)
    pb, mb = fit_latent_hop_projector(x, y, config=cfg_b, epochs=5, seed=1)
    assert not np.array_equal(pa.w1, pb.w1), "fit_latent_hop_projector clobbered config hyperparameters!"
    assert ma["final_train_loss"] != mb["final_train_loss"]

    # epochs=0 returns JSON-valid None for best_selection_score (never -inf)
    _, m0 = fit_latent_hop_projector(x, y, config=cfg_a, epochs=0)
    assert m0["best_selection_score"] is None
    json.dumps(m0, allow_nan=False)

    # Invalid hyperparameters raise cleanly
    with pytest.raises(ValueError, match="epochs"):
        fit_latent_hop_projector(x, y, config=cfg_a, epochs=-1)
    with pytest.raises(ValueError, match="lr"):
        fit_latent_hop_projector(x, y, config=cfg_a, lr=0.0)
    with pytest.raises(ValueError, match="batch_size"):
        fit_latent_hop_projector(x, y, config=cfg_a, batch_size=0)


def test_project_1d_2d_parity_and_activation_stability():
    from kvhawk.latent_hop_projector import _activation_f32

    # Extreme negative SiLU must saturate cleanly to 0.0 (never large negative overshoot)
    assert float(_activation_f32(np.array([-1e30], dtype=np.float32), "silu")[0]) == 0.0

    # Large finite vector: 1D and 2D both produce matching unit vectors (no float32 dot overflow)
    proj_silu = LatentHopProjector(
        LatentHopProjectorConfig(hidden_dim=32, embed_dim=16, bottleneck_dim=8, activation="silu", standardize=False)
    )
    h_big = np.ones((32,), dtype=np.float32) * 1e20
    q1 = proj_silu.project(h_big)
    q2 = proj_silu.project(h_big[None, :])[0]
    assert float(np.linalg.norm(q1)) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(q1, q2, atol=1e-6)

    # ReLU with -inf input: 1D and 2D both return exact zeros (no b2 bias leakage in 1D)
    proj_relu = LatentHopProjector(
        LatentHopProjectorConfig(hidden_dim=4, embed_dim=4, bottleneck_dim=4, activation="relu", standardize=False)
    )
    proj_relu.w1[:] = 1.0
    proj_relu.b2[:] = 1.0
    h_ninf = np.array([-np.inf, 0.0, 0.0, 0.0], dtype=np.float32)
    assert np.all(proj_relu.project(h_ninf) == 0.0)
    assert np.all(proj_relu.project(h_ninf[None, :])[0] == 0.0)


def test_controller_nan_gate_safety_bidirectional_graph_and_atomic_swap_rollback():
    proj = LatentHopProjector(LatentHopProjectorConfig(hidden_dim=16, embed_dim=8, bottleneck_dim=8, seed=5))
    probe = WSMHopProbe(hidden_size=16, arch="linear", standardize=False)
    ctrl = SubconsciousHopController(proj, probe, hop_threshold=0.45, top_k=3)
    embs = np.eye(6, 8, dtype=np.float32)

    # 1. NaN hidden state MUST NOT bypass hop_threshold into a bogus latent_hop
    h_nan = np.full((16,), np.nan, dtype=np.float32)
    plan_nan = ctrl.plan_hop(h_nan, embs)
    assert plan_nan.action == "answer"
    assert plan_nan.should_hop is False
    assert plan_nan.p_hop_flips == 0.0
    assert plan_nan.selected_block_ids == ()
    assert plan_nan.metadata["reason"] == "non_finite_probe_state"

    # 2. Wrong-shape h_l8 rejected even when below hop_threshold
    with pytest.raises(ValueError, match="expects 1D h_l8"):
        ctrl.plan_hop(np.zeros((2, 16), dtype=np.float32), embs, p_hop_flips_override=0.0)

    # 3. Bidirectional SymbolGraphIndex traversal lifts incoming callers (not just outgoing edges)
    h_ok = np.ones((16,), dtype=np.float32)
    sg = SymbolGraphIndex()
    sg._set_out_edges(4, (0,))  # incoming edge 4 -> 0 (block 4 calls mounted hop1 block 0)
    ctrl_bi = SubconsciousHopController(proj, probe, hop_threshold=0.45, top_k=2, symbol_graph=sg, graph_expansion_weight=2.0)
    plan_bi = ctrl_bi.plan_hop(h_ok, embs, block_ids=(0, 1, 2, 3, 4, 5), hop1_bids=(0,), p_hop_flips_override=0.9)
    assert 4 in plan_bi.selected_block_ids
    assert 4 in plan_bi.expanded_block_ids

    # Zero graph_expansion_weight must NOT tag expanded_block_ids
    ctrl_w0 = SubconsciousHopController(proj, probe, hop_threshold=0.45, top_k=2, symbol_graph=sg, graph_expansion_weight=0.0)
    plan_w0 = ctrl_w0.plan_hop(h_ok, embs, block_ids=(0, 1, 2, 3, 4, 5), hop1_bids=(0,), p_hop_flips_override=0.9)
    assert plan_w0.expanded_block_ids == ()

    # 4. evaluate_retrieval returns JSON-valid None for MRR when all oracle sets are empty
    ev_empty_orc = ctrl.evaluate_retrieval(
        np.ones((2, 16), dtype=np.float32), embs, oracle_block_ids=[[], []], force_hop=True
    )
    assert ev_empty_orc["mrr"] is None
    json.dumps(ev_empty_orc, allow_nan=False)

    # 5. Atomic multi-layer swap rollback on partial failure & mismatched layer lengths
    class _H:
        def __init__(self, v: tuple[Any, ...], fail: bool = False):
            self.pool0 = v
            self.total_len = len(v)
            self.fail = fail

        def swap_pool0_slab(self, s: tuple[Any, ...]) -> tuple[Any, ...]:
            if self.fail:
                raise ValueError("injected layer swap failure")
            old = self.pool0
            self.pool0 = s
            self.total_len = len(s)
            return old

    class _Cache:
        def __init__(self, fail_layer4: bool = False):
            self.handles = {0: _H((0,)), 4: _H((0,), fail=fail_layer4)}
            self.layer_len = {0: 1, 4: 1}
            self.seq_len = 1

    cache_fail = _Cache(fail_layer4=True)
    with pytest.raises(ValueError, match="injected layer swap failure"):
        plan_bi.execute_pool0_swap(cache_fail, lambda bids: tuple(bids))
    # Layer 0 MUST be rolled back cleanly to (0,)
    assert cache_fail.handles[0].pool0 == (0,)
    assert cache_fail.handles[4].pool0 == (0,)
    assert cache_fail.layer_len == {0: 1, 4: 1}
    assert cache_fail.seq_len == 1

    # Mismatched total_len across layers also triggers atomic rollback
    cache_mismatch = _Cache(fail_layer4=False)
    with pytest.raises(ValueError, match="mismatched total_len"):
        plan_bi.execute_pool0_swap(cache_mismatch, lambda bids: {0: tuple(bids), 4: tuple(bids)[:1]})
    assert cache_mismatch.handles[0].pool0 == (0,)
    assert cache_mismatch.handles[4].pool0 == (0,)
    assert cache_mismatch.seq_len == 1


def test_live_l4_eval_wiring_with_real_onnx_hash_embedder_zero_cu(tmp_path: Path):
    """Exercise `run_live_l4_eval` end-to-end in a fresh subprocess with stub torch/transformers + real OnnxInt8Embedder."""
    train_jsonl = tmp_path / "train.jsonl"
    heldout_jsonl = tmp_path / "heldout.jsonl"

    rows_train = [
        {
            "prompt": f"Inspect subsystem alpha_{i} and resolve missing helper.",
            "candidate_blocks": [
                {"block_id": "h1_0", "text": f"def hop1_ctx_{i}(): return {i}"},
                {"block_id": "orc_0", "text": f"def oracle_target_{i}(): return 'ANS_{i}'"},
                {"block_id": "dist_0", "text": f"def unrelated_noise_{i}(): pass"},
            ],
            "oracle_missing_block_ids": ["orc_0"],
            "hop1_block_ids": ["h1_0"],
            "tombstoned_block_ids": [],
        }
        for i in range(4)
    ]
    rows_ho = [
        {
            "prompt": f"Heldout query beta_{i} missing target.",
            "candidate_blocks": [
                {"block_id": "h1_0", "text": f"def hop1_ctx_{i}(): return {i}"},
                {"block_id": "tomb_0", "text": f"def stale_tomb_{i}(): pass"},
                {"block_id": "orc_0", "text": f"def oracle_target_{i}(): return 'EXPECTED_{i}'"},
                {"block_id": "dist_0", "text": f"def distractor_{i}(): return 0"},
            ],
            "oracle_missing_block_ids": ["orc_0"],
            "hop1_block_ids": ["h1_0"],
            "tombstoned_block_ids": ["tomb_0"],
            "expected_answer": f"expected_{i}",
        }
        for i in range(2)
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows_train) + "\n", encoding="utf-8")
    heldout_jsonl.write_text("\n".join(json.dumps(r) for r in rows_ho) + "\n", encoding="utf-8")

    # Isolated subprocess with lightweight stub torch/transformers + real OnnxInt8Embedder(model_id="hash_int8_test")
    stub_code = f"""
import importlib.util, json, sys, types
import numpy as np

# Minimal pure-NumPy stub for torch & transformers to verify run_live_l4_eval wiring at 0.00 CU
torch_mod = types.ModuleType("torch")
class _Tensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)
        self.shape = self._arr.shape
    def numel(self): return int(self._arr.size)
    @property
    def ndim(self): return int(self._arr.ndim)
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def to(self, *a, **kw): return self
    def numpy(self): return self._arr
    def abs(self): return _Tensor(np.abs(self._arr))
    def max(self): return _Tensor(np.array([float(np.max(self._arr))], dtype=np.float32))
    def item(self): return float(self._arr.reshape(-1)[0])
    def __sub__(self, other): return _Tensor(self._arr - other._arr)
    def __getitem__(self, idx): return _Tensor(self._arr[idx])
    def requires_grad_(self, flag): return self

class _NoGrad:
    def __enter__(self): return self
    def __exit__(self, *a): return False

class _Device:
    def __init__(self, t): self.type = t

torch_mod.Tensor = _Tensor
torch_mod.float32 = np.float32
torch_mod.bfloat16 = np.float32
torch_mod.device = _Device
torch_mod.no_grad = _NoGrad
torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
sys.modules["torch"] = torch_mod

class _Handle:
    def __init__(self, hooks, fn): self._hooks = hooks; self._fn = fn
    def remove(self):
        if self._fn in self._hooks: self._hooks.remove(self._fn)

class _Layer:
    def __init__(self): self._hooks = []
    def register_forward_hook(self, fn):
        self._hooks.append(fn)
        return _Handle(self._hooks, fn)
    def fire(self, h):
        for fn in list(self._hooks):
            fn(self, None, (h,))

class _Enc(dict):
    def to(self, dev): return self

class _Tok:
    @classmethod
    def from_pretrained(cls, mid): return cls()
    def __call__(self, text, **kw):
        ids = np.array([[ord(c) % 64 for c in text[:32]] or [1]], dtype=np.int64)
        return _Enc(input_ids=_Tensor(ids), _raw_text=text)
    def decode(self, ids, skip_special_tokens=True):
        arr = ids.numpy().reshape(-1).astype(np.int64)
        return "".join(chr(int(c)) for c in arr if 32 <= int(c) < 127)

class _Model:
    def __init__(self):
        self.config = types.SimpleNamespace(model_type="dummy", hidden_size=32)
        self.model = types.SimpleNamespace(layers=[_Layer() for _ in range(10)])
        self._p = [_Tensor(np.zeros((2,), dtype=np.float32))]
    @classmethod
    def from_pretrained(cls, mid, **kw): return cls()
    def to(self, dev): return self
    def eval(self): return self
    def parameters(self): return self._p
    def __call__(self, input_ids=None, _raw_text="", use_cache=False):
        seed = sum(ord(c) for c in _raw_text) % 1000
        rng = np.random.default_rng(seed)
        h = _Tensor(rng.standard_normal((1, 4, 32)).astype(np.float32))
        self.model.layers[2].fire(h)
        logits = _Tensor(np.zeros((1, 4, 16), dtype=np.float32))
        return types.SimpleNamespace(logits=logits)
    def generate(self, input_ids=None, _raw_text="", max_new_tokens=32, do_sample=False):
        ans = "EXPECTED_0 EXPECTED_1" if "oracle_target_" in _raw_text else "wrong_answer"
        pref = input_ids.numpy().astype(np.int64)
        suf = np.array([[ord(c) for c in ans]], dtype=np.int64)
        return _Tensor(np.concatenate([pref, suf], axis=1))

tf_mod = types.ModuleType("transformers")
tf_mod.AutoTokenizer = _Tok
tf_mod.AutoConfig = types.SimpleNamespace(from_pretrained=lambda mid: types.SimpleNamespace(model_type="dummy"))
tf_mod.AutoModelForCausalLM = _Model
sys.modules["transformers"] = tf_mod

spec = importlib.util.spec_from_file_location("eval_l8_live_test", {str(EVAL_SCRIPT)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

assert mod._resolve_onnx_embedder_id("BAAI/bge-small-en-v1.5") == "Xenova/bge-small-en-v1.5"
args = mod.parse_args([
    "--model-id", "dummy/tiny",
    "--embedder-id", "hash_int8_test",
    "--bottleneck-dim", "16",
    "--epochs", "8",
    "--batch-size", "4",
    "--train-jsonl", {str(train_jsonl)!r},
    "--heldout-jsonl", {str(heldout_jsonl)!r},
])
rep = mod.run_live_l4_eval(args)
assert rep["passed"] is True
assert rep["mode"] == "live_l4"
assert rep["invariants"]["max_logit_drift"] == 0.0
assert rep["invariants"]["excluded_block_leaks"] == 0
assert rep["invariants"]["decode_tokens_spent"] == 0
assert rep["end_to_end_routing"]["hop1_only_accuracy"] == 0.0
assert rep["end_to_end_routing"]["latent_hop_accuracy"] == 1.0
assert rep["end_to_end_routing"]["flips_wrong_to_right"] == 2
assert "random" in rep["baselines"] and "recall_at_5_lift_vs_random" in rep["gains"]
print("LIVE_L4_WIRING_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", stub_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LIVE_L4_WIRING_OK" in proc.stdout
