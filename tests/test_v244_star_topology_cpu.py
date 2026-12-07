"""CPU Verification Gates for KVHawk v2.4.4 — True O(N) Star-Topology Zero-Shot Cross-Lab Teleport
(`Alibaba Qwen3-8B <-> 3-bit .kvlight <-> Meta Llama-3.1-8B` via FROZEN v2.4.3b E4B Hub).

Strictly 0.00 CU (`ZERO_TORCH_OK` verified in fresh subprocess first).
"""
from __future__ import annotations

import json
import math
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
# 1. Strict ZERO_TORCH_OK Subprocess Gate
# ---------------------------------------------------------------------------


def test_v244_zero_torch_ok_subprocess() -> None:
    """Verify `kvhawk.light` & `benchmarks.v244.train_eval_v244_star_topology` import and fit ridge with 0 torch."""
    code = r"""
import sys

class _BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in ("torch", "triton", "transformers"):
            raise ImportError(f"ZERO_TORCH_OK violation: blocked import of {fullname}")
        return None

sys.path.insert(0, "src")
sys.path.insert(0, ".")
sys.meta_path.insert(0, _BlockTorch())
import numpy as np
import kvhawk.light as kl
from benchmarks.v244.train_eval_v244_star_topology import (
    LLAMA3_STAR_GROUP_DIMS,
    LLAMA3_STAR_LAYER_GROUPS,
    fit_star_spoke_to_frozen_hub,
)

rng = np.random.default_rng(244)
z = rng.standard_normal((6, 64, 8)).astype(np.float32)
x = np.concatenate([z[b] @ rng.standard_normal((8, w)) for b, w in enumerate((10, 10, 10, 10, 12, 12))], axis=1).astype(np.float32)
res = fit_star_spoke_to_frozen_hub(z, x, group_dims=(10, 10, 10, 10, 12, 12), use_cuda=False)
x_hat = res.reconstruct_hub_to_L(z)
rep = kl.evaluate_true_cross_family_angle(x, x_hat)
assert rep["angle_deg"] < 1.0, rep
assert rep["centered_r2_k"] > 0.99, rep
assert len(LLAMA3_STAR_LAYER_GROUPS) == 6
assert LLAMA3_STAR_GROUP_DIMS == (5120, 5120, 5120, 5120, 6144, 6144)
assert "torch" not in sys.modules
print("ZERO_TORCH_V244_STAR_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ZERO_TORCH_OK failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_TORCH_V244_STAR_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Locked v2.2.8-eval-rev5 SHA-256 & 6-Band [5,5,5,5,6,6] Geometry Gates
# ---------------------------------------------------------------------------


def test_locked_eval_rev5_sha256_unmodified() -> None:
    from benchmarks.v244.train_eval_v244_star_topology import (
        EXPECTED_EVAL_REV5_SHA256,
        verify_locked_strict_eval_sha,
    )

    actual = verify_locked_strict_eval_sha()
    assert actual == EXPECTED_EVAL_REV5_SHA256 == "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"


def test_llama3_star_6band_partition_geometry() -> None:
    from benchmarks.v244.train_eval_v244_star_topology import (
        BAND_DIM,
        HUB_DIM,
        HUB_NUM_BANDS,
        LLAMA3_NUM_LAYERS,
        LLAMA3_STAR_GROUP_DIMS,
        LLAMA3_STAR_LAYER_GROUPS,
    )

    assert HUB_NUM_BANDS == 6
    assert BAND_DIM == 512
    assert HUB_DIM == 3072
    assert len(LLAMA3_STAR_LAYER_GROUPS) == 6
    assert tuple(len(g) for g in LLAMA3_STAR_LAYER_GROUPS) == (5, 5, 5, 5, 6, 6)
    flat_layers = [li for g in LLAMA3_STAR_LAYER_GROUPS for li in g]
    assert flat_layers == list(range(LLAMA3_NUM_LAYERS))
    assert LLAMA3_STAR_GROUP_DIMS == (5120, 5120, 5120, 5120, 6144, 6144)
    assert sum(LLAMA3_STAR_GROUP_DIMS) == 32_768


# ---------------------------------------------------------------------------
# 3. Primal == Woodbury Dual Ridge Identity & Scale Invariance
# ---------------------------------------------------------------------------


def test_star_ridge_primal_equals_woodbury_dual_and_scale_invariance() -> None:
    from benchmarks.v244.train_eval_v244_star_topology import (
        StarSpokeRidgeResult,
        fit_star_spoke_to_frozen_hub,
    )

    rng = np.random.default_rng(2026244)
    # Test N < g_dim (triggers Woodbury dual) vs direct primal formula
    n, g_dim, b_dim = 24, 64, 8
    z = rng.standard_normal((1, n, b_dim)).astype(np.float64)
    x = rng.standard_normal((n, g_dim)).astype(np.float64) * 3.7 + 1.5

    res_dual = fit_star_spoke_to_frozen_hub(
        z, x, group_dims=(g_dim,), ridge_reg_z=1e-4, ridge_reg_x=1e-3, use_cuda=False
    )
    xc = x - x.mean(axis=0, keepdims=True)
    zc = z[0] - z[0].mean(axis=0, keepdims=True)
    sigma_l = float(np.linalg.norm(xc, ord="fro") / math.sqrt(float(n)))
    reg_n_x = float(n) * 1e-3 * (sigma_l ** 2 / float(g_dim))
    w_primal = np.linalg.solve(xc.T @ xc + reg_n_x * np.eye(g_dim), xc.T @ zc)
    assert np.allclose(res_dual.bands[0].W_L_to_hub, w_primal.astype(np.float32), atol=1e-5, rtol=1e-4)

    # Test scale invariance of ridge regularization across arbitrary rescalings of X and Z
    alpha_x, alpha_z = 7.5, 0.2
    res_scaled = fit_star_spoke_to_frozen_hub(
        z * alpha_z, x * alpha_x, group_dims=(g_dim,), ridge_reg_z=1e-4, ridge_reg_x=1e-3, use_cuda=False
    )
    x_hat_1 = res_dual.reconstruct_hub_to_L(z)
    x_hat_2 = res_scaled.reconstruct_hub_to_L(z * alpha_z) / alpha_x
    assert np.allclose(x_hat_1, x_hat_2, atol=1e-4, rtol=1e-4)

    z_hat_1 = res_dual.project_L_to_hub(x)
    z_hat_2 = res_scaled.project_L_to_hub(x * alpha_x) / alpha_z
    assert np.allclose(z_hat_1, z_hat_2, atol=1e-4, rtol=1e-4)

    # Serialization roundtrip
    reloaded = StarSpokeRidgeResult.from_dict(res_dual.to_dict())
    assert np.allclose(reloaded.reconstruct_hub_to_L(z), x_hat_1, atol=1e-6)
    assert np.allclose(reloaded.project_L_to_hub(x), z_hat_1, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Frozen Anchor Gradient Flow, Bit-Exact Invariance & Zero-Shot Transitivity
# ---------------------------------------------------------------------------


def test_frozen_anchor_grad_flow_and_bit_exact_invariance() -> None:
    """Verify gradients flow through FROZEN E4B into `l3_spoke.write`, `frozen_e4b` stays
    100% bit-exact unchanged across BF16 + 3-bit QAT steps, and zero-shot `Qwen3 <-> Llama3`
    achieves `< 5 deg` angle with zero pairwise training.
    """
    import torch
    from kvhawk.light import evaluate_true_cross_family_angle, fit_cross_covariance_pls_hub
    from benchmarks.v244.train_eval_v244_star_topology import (
        _build_pls_spoke_classes,
        _encode_flat_kv_to_hub_batched,
        compute_spoke_state_sha256,
        fit_star_spoke_to_frozen_hub,
        freeze_spoke,
    )

    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_pls_spoke_classes()
    rng = np.random.default_rng(24401)
    torch.manual_seed(24401)

    # Compact 3-model synthetic setup with exact [5,5,5,5,6,6]-proportional non-uniform bands
    num_bands = 6
    c_heads, c_dim = 2, 4  # band_dim = 8
    band_dim = c_heads * c_dim
    n_tr, n_val = 192, 96
    d_s = band_dim

    # Shared signal S + orthogonal private modes per split (train & val independently orthogonal)
    def _make_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw = rng.standard_normal((n, d_s + 8 + 6 * 4 + 32))
        raw -= raw.mean(axis=0, keepdims=True)
        q_m, _ = np.linalg.qr(raw)
        return (
            q_m[:, :d_s] * math.sqrt(float(n)),
            q_m[:, d_s : d_s + 8] * (2.5 * math.sqrt(float(n))),
            q_m[:, d_s + 8 : d_s + 32] * (2.5 * math.sqrt(float(n))),
            q_m[:, d_s + 32 :] * (2.5 * math.sqrt(float(n))),
        )

    s_tr, pe_tr, pq_tr, pl_tr = _make_split(n_tr)
    s_val, pe_val, pq_val, pl_val = _make_split(n_val)
    s_all = np.concatenate([s_tr, s_val], axis=0)
    p_e = np.concatenate([pe_tr, pe_val], axis=0)
    p_q = np.concatenate([pq_tr, pq_val], axis=0)
    p_l = np.concatenate([pl_tr, pl_val], axis=0)

    # E4B: 2 layers x 2 heads x 4 dim = 16d
    x_e4b = np.concatenate([s_all, p_e], axis=1).astype(np.float32)

    # Qwen3: 6 bands x (2 layers x 2 heads x 3 dim = 12d per band) -> 72d
    q_layer_groups = tuple(tuple(range(b * 2, (b + 1) * 2)) for b in range(num_bands))
    x_q3 = np.concatenate(
        [np.concatenate([s_all * (1.0 + 0.05 * b), p_q[:, b * 4 : (b + 1) * 4]], axis=1) for b in range(num_bands)],
        axis=1,
    ).astype(np.float32)

    # Llama3: non-uniform 6 bands of (5,5,5,5,6,6) layers, 1 head x 2 dim = 2d/layer -> (10,10,10,10,12,12) dims!
    l_layer_groups = (
        (0, 1, 2, 3, 4),
        (5, 6, 7, 8, 9),
        (10, 11, 12, 13, 14),
        (15, 16, 17, 18, 19),
        (20, 21, 22, 23, 24, 25),
        (26, 27, 28, 29, 30, 31),
    )
    l_group_dims = tuple(len(g) * 2 for g in l_layer_groups)  # (10, 10, 10, 10, 12, 12)
    l_parts = []
    p_off = 0
    for b, g_dim in enumerate(l_group_dims):
        pw = g_dim - d_s
        l_parts.append(np.concatenate([s_all * (1.1 - 0.04 * b), p_l[:, p_off : p_off + pw]], axis=1))
        p_off += pw
    x_l3 = np.concatenate(l_parts, axis=1).astype(np.float32)

    # Step 1: Fit frozen E4B <-> Qwen3 PLS Hub (Llama3 NEVER seen!)
    band_hubs = [
        fit_cross_covariance_pls_hub(x_e4b[:n_tr], x_q3[:n_tr, b * 12 : (b + 1) * 12], rank=band_dim, ridge_reg=1e-5)
        for b in range(num_bands)
    ]
    e4b_spoke = PLSResidualSpoke(
        family="E4B",
        model_id="synth-e4b",
        layers=(0, 1),
        n_kv=2,
        d_head=4,
        num_bands=num_bands,
        c_heads=c_heads,
        c_dim=c_dim,
        hidden_dim=16,
    )
    q3_spoke = GroupedBandPLSResidualSpoke(
        family="Qwen3",
        model_id="synth-q3",
        layer_groups=q_layer_groups,
        n_kv=2,
        d_head=3,
        c_heads=c_heads,
        c_dim=c_dim,
        hidden_dim=16,
    )
    with torch.no_grad():
        w_e2h = np.concatenate([bh.W_A_to_hub for bh in band_hubs], axis=1)
        z_q_tr = np.concatenate([bh.project_B_to_hub(x_q3[:n_tr, b * 12 : (b + 1) * 12]) for b, bh in enumerate(band_hubs)], axis=1)
        xc_e = x_e4b[:n_tr] - band_hubs[0].mu_A[None, :]
        w_h2e = np.linalg.solve(z_q_tr.T @ z_q_tr + n_tr * 1e-5 * np.eye(num_bands * band_dim), z_q_tr.T @ xc_e)
        for kv in ("k", "v"):
            getattr(e4b_spoke, f"mu_{kv}").copy_(torch.from_numpy(band_hubs[0].mu_A.astype(np.float32)))
            getattr(e4b_spoke, f"pls_write_{kv}").weight.copy_(torch.from_numpy(w_e2h.T.astype(np.float32)))
            getattr(e4b_spoke, f"pls_read_{kv}").weight.copy_(torch.from_numpy(w_h2e.T.astype(np.float32)))
            for b, bh in enumerate(band_hubs):
                getattr(q3_spoke, f"mu_{kv}_{b}").copy_(torch.from_numpy(bh.mu_B.astype(np.float32)))
                getattr(q3_spoke, f"pls_write_{kv}")[b].weight.copy_(torch.from_numpy(bh.W_B_to_hub.T.astype(np.float32)))
                getattr(q3_spoke, f"pls_read_{kv}")[b].weight.copy_(torch.from_numpy(bh.W_hub_to_B.T.astype(np.float32)))

    e4b_sha_before = freeze_spoke(e4b_spoke)
    q3_sha_before = freeze_spoke(q3_spoke)

    # Step 2: Fit Llama3 spoke onto FROZEN E4B hub coordinates (Qwen3 NEVER used!)
    z_anc_k, z_anc_v = _encode_flat_kv_to_hub_batched(e4b_spoke, x_e4b[:n_tr], x_e4b[:n_tr], device=torch.device("cpu"))
    ridge_l3 = fit_star_spoke_to_frozen_hub(
        z_anc_k,
        x_l3[:n_tr],
        group_dims=l_group_dims,
        layer_groups=l_layer_groups,
        ridge_reg_z=1e-5,
        ridge_reg_x=1e-5,
        use_cuda=False,
    )
    l3_spoke = GroupedBandPLSResidualSpoke(
        family="Llama3",
        model_id="synth-l3",
        layer_groups=l_layer_groups,
        n_kv=1,
        d_head=2,
        c_heads=c_heads,
        c_dim=c_dim,
        hidden_dim=16,
    )
    l3_spoke.init_from_star_ridge_fit(ridge_k=ridge_l3, ridge_v=ridge_l3)

    # Verify ZERO-SHOT transitive Qwen3 <-> Llama3 directly through the PyTorch spokes!
    with torch.no_grad():
        q3_val_map = {
            li: (
                torch.from_numpy(x_q3[n_tr:, li * 6 : (li + 1) * 6]).reshape(n_val, 2, 3),
                torch.from_numpy(x_q3[n_tr:, li * 6 : (li + 1) * 6]).reshape(n_val, 2, 3),
            )
            for li in range(12)
        }
        l3_val_map = {
            li: (
                torch.from_numpy(x_l3[n_tr:, li * 2 : (li + 1) * 2]).reshape(n_val, 1, 2),
                torch.from_numpy(x_l3[n_tr:, li * 2 : (li + 1) * 2]).reshape(n_val, 1, 2),
            )
            for li in range(32)
        }
        l3_from_q3 = l3_spoke.read_from_canonical(q3_spoke.write_to_canonical(q3_val_map, quantize_3bit_ste=False))
        q3_from_l3 = q3_spoke.read_from_canonical(l3_spoke.write_to_canonical(l3_val_map, quantize_3bit_ste=False))

    l3_rec_flat = np.concatenate([l3_from_q3[li][0].reshape(n_val, -1).numpy() for li in range(32)], axis=1)
    q3_rec_flat = np.concatenate([q3_from_l3[li][0].reshape(n_val, -1).numpy() for li in range(12)], axis=1)

    def _shared_only(mat: np.ndarray, widths: tuple[int, ...]) -> np.ndarray:
        out = []
        o = 0
        for w in widths:
            out.append(mat[:, o : o + d_s])
            o += w
        return np.concatenate(out, axis=1)

    rep_q2l = evaluate_true_cross_family_angle(_shared_only(x_l3[n_tr:], l_group_dims), _shared_only(l3_rec_flat, l_group_dims))
    rep_l2q = evaluate_true_cross_family_angle(_shared_only(x_q3[n_tr:], (12,) * 6), _shared_only(q3_rec_flat, (12,) * 6))
    assert rep_q2l["angle_deg"] < 5.0 and rep_q2l["centered_r2_k"] > 0.95, rep_q2l
    assert rep_l2q["angle_deg"] < 5.0 and rep_l2q["centered_r2_k"] > 0.95, rep_l2q

    # Step 3: Verify gradient flow through FROZEN E4B into `l3_spoke.write` while E4B stays bit-exact frozen!
    opt = torch.optim.AdamW(l3_spoke.parameters(), lr=1e-3)
    l3_sha_before = compute_spoke_state_sha256(l3_spoke)
    for in_qat in (False, True):
        opt.zero_grad(set_to_none=True)
        can_l2e = l3_spoke.write_to_canonical(l3_val_map, quantize_3bit_ste=in_qat)
        e_rec = e4b_spoke.read_from_canonical(can_l2e)
        loss = (e_rec[0][0].pow(2).mean() + e_rec[0][1].pow(2).mean())
        loss.backward()
        write_grad_norm = sum(float(p.grad.norm().item()) for p in l3_spoke.pls_write_k.parameters() if p.grad is not None)
        assert write_grad_norm > 0.0, "Gradients failed to propagate through frozen E4B into l3_spoke.pls_write_k!"
        assert all(p.grad is None for p in e4b_spoke.parameters()), "Frozen E4B received non-None grad!"
        opt.step()

    assert compute_spoke_state_sha256(e4b_spoke) == e4b_sha_before
    assert compute_spoke_state_sha256(q3_spoke) == q3_sha_before
    assert compute_spoke_state_sha256(l3_spoke) != l3_sha_before


def test_v243b_legacy_checkpoint_compat_and_nonzero_mu_z_exactness() -> None:
    """Verify legacy `v2.4.3b` checkpoints (without `mu_zk_*`/`mu_zv_*`) load cleanly and
    nonzero frozen-hub DC offsets `mu_Z` produce zero uncentered bias error in `v2.4.4`.
    """
    import torch
    from kvhawk.light import evaluate_true_cross_family_angle
    from benchmarks.v244.train_eval_v244_star_topology import (
        _build_pls_spoke_classes,
        fit_star_spoke_to_frozen_hub,
    )

    _, GroupedBandPLSResidualSpoke = _build_pls_spoke_classes()
    torch.manual_seed(24402)
    rng = np.random.default_rng(24402)

    # 1. Legacy v243b checkpoint compatibility (strip `mu_zk_*` / `mu_zv_*` from exported state_dict)
    sp = GroupedBandPLSResidualSpoke(
        family="Qwen3",
        model_id="Qwen/Qwen3-8B",
        layer_groups=((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)),
        n_kv=2,
        d_head=4,
        c_heads=2,
        c_dim=4,
        hidden_dim=16,
    )
    ckpt = sp.export_checkpoint(step=500, precision="bf16")
    ckpt["state_dict"] = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith(("mu_zk_", "mu_zv_"))}
    reloaded = GroupedBandPLSResidualSpoke.from_checkpoint(ckpt)
    for b in range(6):
        assert float(getattr(reloaded, f"mu_zk_{b}").abs().max().item()) == 0.0
        assert float(getattr(reloaded, f"mu_zv_{b}").abs().max().item()) == 0.0

    # 2. Nonzero frozen-hub DC offset `mu_Z = +3.5` exactness (zero bias double-counting)
    n = 128
    z_shifted = rng.standard_normal((6, n, 8)).astype(np.float32) + 3.5
    widths = (10, 10, 10, 10, 12, 12)
    l_groups = (
        (0, 1, 2, 3, 4),
        (5, 6, 7, 8, 9),
        (10, 11, 12, 13, 14),
        (15, 16, 17, 18, 19),
        (20, 21, 22, 23, 24, 25),
        (26, 27, 28, 29, 30, 31),
    )
    x_l = np.concatenate(
        [z_shifted[b] @ rng.standard_normal((8, w)) + 2.0 for b, w in enumerate(widths)], axis=1
    ).astype(np.float32)
    ridge = fit_star_spoke_to_frozen_hub(
        z_shifted, x_l, group_dims=widths, layer_groups=l_groups, ridge_reg_z=1e-6, ridge_reg_x=1e-6, use_cuda=False
    )
    l3_sp = GroupedBandPLSResidualSpoke(
        family="Llama3",
        model_id="synth-l3",
        layer_groups=l_groups,
        n_kv=1,
        d_head=2,
        c_heads=2,
        c_dim=4,
        hidden_dim=16,
    )
    l3_sp.init_from_star_ridge_fit(ridge_k=ridge, ridge_v=ridge)
    with torch.no_grad():
        z_t = torch.from_numpy(z_shifted).reshape(6, n, 2, 4)
        rec = l3_sp.read_from_canonical((z_t, z_t))
        x_hat = np.concatenate([rec[li][0].reshape(n, -1).numpy() for li in range(32)], axis=1)
        kv_in = {
            li: (
                torch.from_numpy(x_l[:, li * 2 : (li + 1) * 2]).reshape(n, 1, 2),
                torch.from_numpy(x_l[:, li * 2 : (li + 1) * 2]).reshape(n, 1, 2),
            )
            for li in range(32)
        }
        zk_hat, _ = l3_sp.write_to_canonical(kv_in, quantize_3bit_ste=False)
        z_hat = zk_hat.reshape(6, n, 8).numpy()

    rep_read = evaluate_true_cross_family_angle(x_l, x_hat)
    rep_write = evaluate_true_cross_family_angle(z_shifted.reshape(-1, 8), z_hat.reshape(-1, 8))
    assert rep_read["angle_deg"] < 0.5 and rep_read["centered_r2_k"] > 0.999, rep_read
    assert rep_write["angle_deg"] < 0.5 and rep_write["centered_r2_k"] > 0.999, rep_write


# ---------------------------------------------------------------------------
# 5. End-to-End CPU Dry-Run CLI Gate (`--dry-run-cpu`)
# ---------------------------------------------------------------------------


def test_v244_star_topology_dry_run_cpu_cli(tmp_path: Path) -> None:
    """Run `benchmarks/v244/train_eval_v244_star_topology.py --dry-run-cpu` and assert full PASS."""
    out_json = tmp_path / "v244_star_dry_run.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "v244" / "train_eval_v244_star_topology.py"),
            "--dry-run-cpu",
            "--output-json",
            str(out_json),
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"v2.4.4 dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["compute_units"] == 0.0
    assert rep["eval_rev5_sha256"] == "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"
    assert rep["hub_num_bands"] == 6
    assert rep["hub_dim"] == 3072
    assert rep["llama3_star_group_dims"] == [5120, 5120, 5120, 5120, 6144, 6144]
    assert rep["frozen_hub_bit_exact_verified"] is True
    assert rep["frozen_e4b_bf16_sha256_before"] == rep["frozen_e4b_bf16_sha256_after"]
    assert rep["frozen_e4b_qat3bit_sha256_before"] == rep["frozen_e4b_qat3bit_sha256_after"]
    assert rep["zero_shot_star_math_proof"]["zero_shot_qwen3_to_llama3"]["angle_deg"] < 5.0
    assert rep["zero_shot_star_math_proof"]["zero_shot_llama3_to_qwen3"]["angle_deg"] < 5.0
    assert rep["zero_shot_star_math_proof"]["zero_shot_qwen3_to_llama3"]["centered_r2_k"] > 0.95
    assert rep["zero_shot_star_math_proof"]["zero_shot_llama3_to_qwen3"]["centered_r2_k"] > 0.95
    assert len(rep["stage1_dry_losses_2bf16_2qat"]) == 4
    assert rep["task_counts"] == {"semantic_cf": 25, "code_qa": 20, "multiturn": 20, "total": 65}
    assert rep["grade_v228_phase2_exits"] == {"wrong_cartridge": 0, "seam_only": 0}
