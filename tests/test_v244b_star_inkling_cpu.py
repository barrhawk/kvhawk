"""CPU Verification Gates for KVHawk v2.4.4b — Scale-Normalized Star-Hub Inkling
onto the FROZEN 6-band x 512d `v2.4.3b` PLS Hub + Zero-Shot `Qwen3-8B <-> Inkling`.

Strictly 0.00 CU (`ZERO_TORCH_OK`, Woodbury exactness, scale-normalized `out_scale`,
per-matrix RMS-scaled AdamW LR, frozen E4B SHA-256 invariance, real 3-bit `.kvlight`
zero-shot `Qwen3 <-> Inkling` wire roundtrip, and `--dry-run-cpu`).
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Strict ZERO_TORCH_OK Subprocess Gate (kvhawk.light + v244b module)
# ---------------------------------------------------------------------------


def test_v244b_and_kvhawk_light_zero_torch_ok_subprocess() -> None:
    """Verify `kvhawk.light` AND `train_eval_v244b_star_inkling` import & run Phase 0 math with 0 torch."""
    code = r"""
import sys

class _BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in ("torch", "triton", "transformers"):
            raise ImportError(f"ZERO_TORCH_OK violation: blocked import of {fullname}")
        return None

sys.meta_path.insert(0, _BlockTorch())
import numpy as np
import kvhawk.light as kl
from kvhawk.light.pls_hub import evaluate_true_cross_family_angle
from benchmarks.v244.train_eval_v244b_star_inkling import (
    HUB_NUM_BANDS,
    INKLING_STAR_LAYER_GROUPS,
    fit_star_spoke_to_frozen_hub,
)

rng = np.random.default_rng(244)
n = 96
bdim = 8
per_l = 12
z = rng.standard_normal((n, HUB_NUM_BANDS, bdim)).astype(np.float32)
parts = []
for b, grp in enumerate(INKLING_STAR_LAYER_GROUPS):
    gd = len(grp) * per_l
    m = rng.standard_normal((bdim, gd)).astype(np.float32) * (1.0 + b)
    parts.append(z[:, b, :] @ m + 2.0)
x = np.concatenate(parts, axis=-1)

fit = fit_star_spoke_to_frozen_hub(
    z, x, layer_groups=INKLING_STAR_LAYER_GROUPS, per_layer_dim=per_l, band_dim=bdim, ridge_reg=1e-3, use_cuda=False
)
rec = fit.reconstruct_hub_to_spoke(z)
rep = evaluate_true_cross_family_angle(x, rec)
assert rep["centered_r2_k"] > 0.99, rep
assert rep["centered_angle_deg"] < 2.0, rep
assert "dc_only_angle_deg" in rep
assert "torch" not in sys.modules
print("ZERO_TORCH_V244B_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ZERO_TORCH_OK failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_TORCH_V244B_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. 6-Band Partition Geometry, Woodbury Exactness & Honest Centered Metrics
# ---------------------------------------------------------------------------


def test_v244b_inkling_6band_partition_and_woodbury_exactness() -> None:
    """Verify exact 6-band Inkling execution-depth partition, Woodbury == direct solve, and DC metric honesty."""
    from benchmarks.v244.train_eval_v244b_star_inkling import (
        HUB_NUM_BANDS,
        INKLING_GLOBAL_EXEC_ORDER,
        INKLING_GLOBAL_VIRTUAL_LAYERS,
        INKLING_HEAD_DIM,
        INKLING_NUM_KV_HEADS,
        INKLING_STAR_LAYER_GROUPS,
        fit_star_spoke_to_frozen_hub,
    )
    from kvhawk.light.pls_hub import evaluate_true_cross_family_angle

    assert len(INKLING_STAR_LAYER_GROUPS) == HUB_NUM_BANDS == 6
    flat = tuple(li for grp in INKLING_STAR_LAYER_GROUPS for li in grp)
    assert flat == INKLING_GLOBAL_EXEC_ORDER
    assert len(flat) == len(set(flat)) == 8
    assert sorted(flat) == sorted(INKLING_GLOBAL_VIRTUAL_LAYERS)
    total_dim = sum(len(g) * INKLING_NUM_KV_HEADS * INKLING_HEAD_DIM for g in INKLING_STAR_LAYER_GROUPS)
    assert total_dim == 8192

    # Verify Woodbury push-through solve (n < g_dim) equals direct (X^T X/n + aI)^{-1} (X^T Z/n)
    rng = np.random.default_rng(77)
    n, g_dim, bdim = 32, 96, 48
    z = rng.standard_normal((n, 1, bdim)).astype(np.float64)
    x = rng.standard_normal((n, g_dim)).astype(np.float64) * 3.5 + 7.0
    ridge_reg = 1e-2

    fit = fit_star_spoke_to_frozen_hub(
        z, x, layer_groups=((5,),), per_layer_dim=g_dim, band_dim=bdim, ridge_reg=ridge_reg, use_cuda=False
    )
    bm = fit.band_maps[0]

    # Direct reference
    mu = x.mean(axis=0)
    xc = x - mu[None, :]
    sig = float(np.linalg.norm(xc, ord="fro") / math.sqrt(float(n)))
    ax = ridge_reg * (sig * sig / float(g_dim))
    w_s2h_ref = np.linalg.solve((xc.T @ xc) / float(n) + ax * np.eye(g_dim), (xc.T @ z[:, 0, :]) / float(n))
    az = ridge_reg * float(np.sum(z[:, 0, :] ** 2) / float(n * bdim))
    w_h2s_ref = np.linalg.solve((z[:, 0, :].T @ z[:, 0, :]) / float(n) + az * np.eye(bdim), (z[:, 0, :].T @ xc) / float(n))

    assert np.allclose(bm.W_spoke_to_hub, w_s2h_ref.astype(np.float32), atol=1e-5, rtol=1e-4)
    assert np.allclose(bm.W_hub_to_spoke, w_h2s_ref.astype(np.float32), atol=1e-5, rtol=1e-4)

    # Verify honest centered metrics expose a DC-only prediction on a large-mean tensor
    dc = np.ones((1, 64), dtype=np.float64) * 10.0
    dyn = rng.standard_normal((128, 64)) * 1.0
    kb = dc + dyn
    khat_dc_only = np.broadcast_to(dc, kb.shape).copy() + rng.standard_normal((128, 64)) * 1e-4
    rep = evaluate_true_cross_family_angle(kb, khat_dc_only)
    assert rep["angle_deg"] < 10.0  # Uncentered looks deceptively small due to 10x DC
    assert rep["dc_only_angle_deg"] < 10.0
    assert rep["centered_r2_k"] < 0.05  # Honest centered R^2 catches zero dynamic skill
    assert rep["centered_angle_deg"] > 80.0


# ---------------------------------------------------------------------------
# 3. Scale-Normalized `out_scale` & Per-Matrix RMS-Scaled AdamW LR Verification
# ---------------------------------------------------------------------------


def test_v244b_scale_normalized_out_scale_and_rms_adamw_lr() -> None:
    """Verify exact `out_scale = 2.0 * sigma_b / sqrt(g_dim)` & per-matrix RMS AdamW LR (wd=0.0)."""
    import torch
    from benchmarks.v244.train_eval_v244b_star_inkling import (
        BAND_DIM,
        HUB_NUM_BANDS,
        INKLING_HEAD_DIM,
        INKLING_MODEL_ID,
        INKLING_NUM_KV_HEADS,
        INKLING_STAR_LAYER_GROUPS,
        V244bStarConfig,
        _build_star_spoke_classes,
        build_scale_normalized_rms_adamw,
        fit_star_spoke_to_frozen_hub,
    )

    _, GroupedBandPLSResidualSpoke = _build_star_spoke_classes()
    rng = np.random.default_rng(2026)
    n = 48
    z_k = rng.standard_normal((n, HUB_NUM_BANDS, BAND_DIM)).astype(np.float32)
    z_v = rng.standard_normal((n, HUB_NUM_BANDS, BAND_DIM)).astype(np.float32)

    # Create 100x scale variation across bands (0.05 -> 5.0)
    band_scales = (0.05, 0.2, 0.8, 1.6, 3.0, 5.0)
    xk_parts, xv_parts = [], []
    for b, grp in enumerate(INKLING_STAR_LAYER_GROUPS):
        gd = len(grp) * INKLING_NUM_KV_HEADS * INKLING_HEAD_DIM
        xk_parts.append(rng.standard_normal((n, gd)).astype(np.float32) * band_scales[b])
        xv_parts.append(rng.standard_normal((n, gd)).astype(np.float32) * (band_scales[b] * 0.5))
    xk = np.concatenate(xk_parts, axis=-1)
    xv = np.concatenate(xv_parts, axis=-1)

    ridge_k = fit_star_spoke_to_frozen_hub(
        z_k, xk, layer_groups=INKLING_STAR_LAYER_GROUPS, per_layer_dim=1024, band_dim=BAND_DIM, ridge_reg=1e-2, use_cuda=False
    )
    ridge_v = fit_star_spoke_to_frozen_hub(
        z_v, xv, layer_groups=INKLING_STAR_LAYER_GROUPS, per_layer_dim=1024, band_dim=BAND_DIM, ridge_reg=1e-2, use_cuda=False
    )

    spoke = GroupedBandPLSResidualSpoke(
        family="Inkling",
        model_id=INKLING_MODEL_ID,
        layer_groups=INKLING_STAR_LAYER_GROUPS,
        n_kv=INKLING_NUM_KV_HEADS,
        d_head=INKLING_HEAD_DIM,
        hidden_dim=32,
        fc2_clamp=0.05,
        out_scale=1.0,
    )
    spoke.init_from_star_ridge_fit(ridge_k=ridge_k, ridge_v=ridge_v)

    for b, (bm_k, bm_v) in enumerate(zip(ridge_k.band_maps, ridge_v.band_maps)):
        exp_k = 2.0 * max(bm_k.sigma_spoke / math.sqrt(float(bm_k.g_dim)), 1e-3)
        exp_v = 2.0 * max(bm_v.sigma_spoke / math.sqrt(float(bm_v.g_dim)), 1e-3)
        assert math.isclose(float(spoke.read_mlp_k[b].out_scale.item()), exp_k, rel_tol=1e-5)
        assert math.isclose(float(spoke.read_mlp_v[b].out_scale.item()), exp_v, rel_tol=1e-5)
        assert math.isclose(float(spoke.write_mlp_k[b].out_scale.item()), 1.0, rel_tol=1e-6)
        assert math.isclose(float(spoke.write_mlp_v[b].out_scale.item()), 1.0, rel_tol=1e-6)

    # Band 5 read_mlp_k out_scale should be ~100x larger than Band 0
    ratio = float(spoke.read_mlp_k[5].out_scale.item()) / float(spoke.read_mlp_k[0].out_scale.item())
    assert 70.0 < ratio < 130.0, f"Expected ~100x out_scale ratio across bands, got {ratio:.2f}"

    cfg = V244bStarConfig()
    opt, w_rms_vals = build_scale_normalized_rms_adamw(spoke, cfg)
    assert len(w_rms_vals) == 24  # 6 bands x (pls_write_k, pls_read_k, pls_write_v, pls_read_v)
    assert opt.param_groups[0]["group_kind"] == "residual"
    assert opt.param_groups[0]["weight_decay"] == cfg.weight_decay
    assert opt.param_groups[0]["lr"] == cfg.stage1_bf16_lr

    pls_groups = [pg for pg in opt.param_groups if pg["group_kind"] == "pls_base"]
    assert len(pls_groups) == 24
    for pg in pls_groups:
        assert pg["weight_decay"] == 0.0
        assert math.isclose(pg["lr"], cfg.pls_base_rel_lr_bf16 * pg["w_rms"], rel_tol=1e-6)
        assert len(pg["params"]) == 1
        assert isinstance(pg["params"][0], torch.nn.Parameter)


# ---------------------------------------------------------------------------
# 4. Standalone v2.4.3 E4B <-> Inkling Scale-Norm & RMS-LR Patch Check
# ---------------------------------------------------------------------------


def test_v243_standalone_inkling_scale_norm_and_rms_lr_fixes() -> None:
    """Verify patched `train_eval_v243_pls_e4b_inkling.py` applies scale-norm out_scale & rel_lr defaults."""
    from benchmarks.v243.train_eval_v243_pls_e4b_inkling import (
        E4B_GLOBAL_LAYERS,
        E4B_MODEL_ID,
        PLSHubTrainConfig,
        _build_pls_spoke_class,
    )
    from kvhawk.light.pls_hub import PLSHubResult

    cfg = PLSHubTrainConfig()
    assert math.isclose(cfg.pls_base_rel_lr_bf16, 1.5e-3, rel_tol=1e-9)
    assert math.isclose(cfg.pls_base_rel_lr_qat, 4.0e-4, rel_tol=1e-9)

    PLSResidualSpoke = _build_pls_spoke_class()
    sp = PLSResidualSpoke(
        family="E4B",
        model_id=E4B_MODEL_ID,
        layers=E4B_GLOBAL_LAYERS,
        n_kv=2,
        d_head=512,
        num_bands=2,
        hidden_dim=32,
    )
    dummy_pls = PLSHubResult(
        rank=1024,
        effective_rank=1024,
        d_a=4096,
        d_b=8192,
        n_samples=64,
        mu_A=np.zeros(4096, dtype=np.float32),
        mu_B=np.zeros(8192, dtype=np.float32),
        sigma_A=3.42,  # realistic E4B k_norm sigma_A
        sigma_B=48.0,
        singular_values=np.ones(1024, dtype=np.float32),
        U_A=np.zeros((4096, 0), dtype=np.float32),
        V_B=np.zeros((8192, 0), dtype=np.float32),
        W_A_to_hub=np.zeros((4096, 1024), dtype=np.float32),
        W_hub_to_B=np.zeros((1024, 8192), dtype=np.float32),
        W_B_to_hub=np.zeros((8192, 1024), dtype=np.float32),
        W_hub_to_A=np.zeros((1024, 4096), dtype=np.float32),
    )
    sp.init_from_pls_hub(pls_k=dummy_pls, pls_v=dummy_pls, side="A")
    expected_read_scale = 2.0 * (3.42 / math.sqrt(4096.0))
    assert math.isclose(float(sp.read_mlp_k.out_scale.item()), expected_read_scale, rel_tol=1e-5)
    assert math.isclose(float(sp.write_mlp_k.out_scale.item()), 1.0, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 5. Real Frozen v2.4.3b Checkpoint Compatibility Gate (if present on disk)
# ---------------------------------------------------------------------------


def test_v244b_real_v243b_checkpoint_loader_compatibility() -> None:
    """Load real saved `v243b_{e4b,qwen3}_{bf16,qat3bit}.pt` with `strict=True` when present."""
    ckpt_env = os.environ.get("KVHAWK_V243B_CKPT_DIR", "")
    ckpt_dir = Path(ckpt_env) if ckpt_env else Path.home() / ".kvhawk" / "checkpoints" / "v243b_pls_e4b_qwen3"
    if not (ckpt_dir / "v243b_e4b_bf16.pt").exists():
        pytest.skip("Local v243b anchor checkpoints not present in this environment")

    import torch
    from benchmarks.v244.train_eval_v244b_star_inkling import (
        E4B_GLOBAL_LAYERS,
        HUB_NUM_BANDS,
        QWEN3_LAYERS,
        _build_star_spoke_classes,
    )

    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_star_spoke_classes()
    e4b_bf16 = PLSResidualSpoke.from_checkpoint(
        torch.load(ckpt_dir / "v243b_e4b_bf16.pt", map_location="cpu", weights_only=False)
    ).eval()
    e4b_qat = PLSResidualSpoke.from_checkpoint(
        torch.load(ckpt_dir / "v243b_e4b_qat3bit.pt", map_location="cpu", weights_only=False)
    ).eval()
    q3_bf16 = GroupedBandPLSResidualSpoke.from_checkpoint(
        torch.load(ckpt_dir / "v243b_qwen3_bf16.pt", map_location="cpu", weights_only=False)
    ).eval()
    q3_qat = GroupedBandPLSResidualSpoke.from_checkpoint(
        torch.load(ckpt_dir / "v243b_qwen3_qat3bit.pt", map_location="cpu", weights_only=False)
    ).eval()

    assert e4b_bf16.num_bands == e4b_qat.num_bands == q3_bf16.num_bands == q3_qat.num_bands == HUB_NUM_BANDS
    with torch.no_grad():
        e_in = {li: (torch.randn(5, 2, 512), torch.randn(5, 2, 512)) for li in E4B_GLOBAL_LAYERS}
        can_e = e4b_qat.write_to_canonical(e_in, quantize_3bit_ste=False)
        assert tuple(can_e[0].shape) == (6, 5, 4, 128)
        q_out = q3_qat.read_from_canonical(can_e)
        assert set(q_out.keys()) == set(QWEN3_LAYERS)
        assert tuple(q_out[0][0].shape) == (5, 8, 128)


# ---------------------------------------------------------------------------
# 6. End-to-End CLI `--dry-run-cpu` Gate (Frozen SHA + Zero-Shot + Grader)
# ---------------------------------------------------------------------------


def test_v244b_cli_dry_run_cpu_end_to_end(tmp_path: Path) -> None:
    """Run `benchmarks/v244/train_eval_v244b_star_inkling.py --dry-run-cpu` and assert PASS."""
    out_json = tmp_path / "v244b_dry_run.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "v244" / "train_eval_v244b_star_inkling.py"),
            "--dry-run-cpu",
            "--output-json",
            str(out_json),
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"v244b dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["compute_units"] == 0.0
    assert rep["eval_rev5_sha256"] == "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"
    assert rep["hub_num_bands"] == 6
    assert rep["hub_dim"] == 3072
    assert rep["e4b_bf16_sha_unchanged"] is True
    assert rep["e4b_qat_sha_unchanged"] is True
    assert rep["phase0_dry_hub_to_ink"]["centered_r2_k"] > 0.95
    assert rep["phase0_dry_ink_to_hub"]["centered_r2_k"] > 0.95
    assert len(rep["stage1_dry_losses"]) == 4
    assert rep["zero_shot_q2i_wire_bytes"] > 0
    assert rep["zero_shot_i2q_wire_bytes"] > 0
    assert rep["task_counts"]["semantic_cf"] == 25
    assert rep["task_counts"]["multiturn"] == 20
