"""CPU Verification Gates for KVHawk v2.4.3 — Cross-Covariance PLS Hub,
Squared-Attention-Weighted V Concentration, and Wrong-Cartridge Contrastive KL Margin.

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


def test_pls_hub_zero_torch_ok_subprocess() -> None:
    """Verify `kvhawk.light.pls_hub` & `kvhawk.light` import and run hub math with zero torch."""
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
from kvhawk.light.pls_hub import (
    PLSHubResult,
    evaluate_true_cross_family_angle,
    fit_cross_covariance_pls_hub,
)

rng = np.random.default_rng(7)
s = rng.standard_normal((128, 16))
hub = fit_cross_covariance_pls_hub(s @ np.eye(16, 24), s @ np.eye(16, 32), rank=16)
assert isinstance(hub, PLSHubResult)
rep = evaluate_true_cross_family_angle(s @ np.eye(16, 32), hub.reconstruct_A_to_B(s @ np.eye(16, 24)))
assert rep["angle_deg"] < 1.0, rep
assert "torch" not in sys.modules
print("ZERO_TORCH_PLS_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ZERO_TORCH_OK failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_TORCH_PLS_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Mathematical Proof Test: Complete Deletion of 5x Private Subspaces
# ---------------------------------------------------------------------------


def test_pls_hub_deletes_5x_private_orthogonal_subspaces() -> None:
    """Prove `fit_cross_covariance_pls_hub` deletes private subspaces P_A, P_B (5x larger than S)
    and achieves < 5 deg cross-family angle with < 1e-4 private energy in hub.
    """
    from kvhawk.light.pls_hub import evaluate_true_cross_family_angle, fit_cross_covariance_pls_hub

    rng = np.random.default_rng(2026243)
    n_tr, n_val = 512, 128
    n_tot = n_tr + n_val
    d_s, d_pa, d_pb = 12, 24, 32

    def _make_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = rng.standard_normal((n, d_s + d_pa + d_pb))
        raw -= raw.mean(axis=0, keepdims=True)
        q_all, _ = np.linalg.qr(raw)
        s_m = q_all[:, :d_s] * math.sqrt(float(n))
        pa_m = q_all[:, d_s : d_s + d_pa] * (5.0 * math.sqrt(float(n)))
        pb_m = q_all[:, d_s + d_pa :] * (5.0 * math.sqrt(float(n)))
        return s_m, pa_m, pb_m

    s_tr, pa_tr, pb_tr = _make_split(n_tr)
    s_val, pa_val, pb_val = _make_split(n_val)
    s_mat = np.concatenate([s_tr, s_val], axis=0)
    pa_mat = np.concatenate([pa_tr, pa_val], axis=0)
    pb_mat = np.concatenate([pb_tr, pb_val], axis=0)

    # Verify private subspaces genuinely have 5x larger RMS norm than shared S
    assert np.linalg.norm(pa_mat) / np.linalg.norm(s_mat) > 4.5
    assert np.linalg.norm(pb_mat) / np.linalg.norm(s_mat) > 4.5

    # Case 1: Axis-aligned X_A = [S, P_A], X_B = [S, P_B], requesting rank > d_s to test null-mode gating
    x_a = np.concatenate([s_mat, pa_mat], axis=1)
    x_b = np.concatenate([s_mat, pb_mat], axis=1)
    hub = fit_cross_covariance_pls_hub(x_a[:n_tr], x_b[:n_tr], rank=d_s + 8, ridge_reg=1e-6)
    assert hub.effective_rank == d_s

    # Measure private energy in hub weights: ||W_to_hub[private_slice]||_F^2 / ||W_to_hub||_F^2
    priv_energy_a = float(np.sum(hub.W_A_to_hub[d_s:, :] ** 2) / max(float(np.sum(hub.W_A_to_hub ** 2)), 1e-12))
    priv_energy_b = float(np.sum(hub.W_B_to_hub[d_s:, :] ** 2) / max(float(np.sum(hub.W_B_to_hub ** 2)), 1e-12))
    assert priv_energy_a < 1e-4, f"Private A energy leaked into hub: {priv_energy_a}"
    assert priv_energy_b < 1e-4, f"Private B energy leaked into hub: {priv_energy_b}"

    # Pure private probe vectors must map to ~0 in hub
    z_pure_pa = hub.project_A_to_hub(np.concatenate([np.zeros_like(s_mat[n_tr:]), pa_mat[n_tr:]], axis=1))
    z_shared_a = hub.project_A_to_hub(np.concatenate([s_mat[n_tr:], np.zeros_like(pa_mat[n_tr:])], axis=1))
    ratio_probe_a = float(np.sum(z_pure_pa ** 2) / max(float(np.sum(z_shared_a ** 2)), 1e-12))
    assert ratio_probe_a < 1e-4, f"Private A probe norm ratio in hub too high: {ratio_probe_a}"

    # Held-out cross-family reconstruction angle on shared signal S must be < 5 deg
    x_b_hat = hub.reconstruct_A_to_B(x_a[n_tr:])
    x_a_hat = hub.reconstruct_B_to_A(x_b[n_tr:])
    ang_a2b = evaluate_true_cross_family_angle(s_mat[n_tr:], x_b_hat[:, :d_s])
    ang_b2a = evaluate_true_cross_family_angle(s_mat[n_tr:], x_a_hat[:, :d_s])
    assert ang_a2b["angle_deg"] < 5.0, ang_a2b
    assert ang_b2a["angle_deg"] < 5.0, ang_b2a

    # Case 2: Rotated orthogonal bases X_A @ Q_A, X_B @ Q_B and clean target X_B = S @ M_B
    q_rot_a, _ = np.linalg.qr(rng.standard_normal((d_s + d_pa, d_s + d_pa)))
    m_b = rng.standard_normal((d_s, 20))
    x_a_rot = x_a @ q_rot_a
    x_b_clean = s_mat @ m_b
    hub_rot = fit_cross_covariance_pls_hub(x_a_rot[:n_tr], x_b_clean[:n_tr], rank=d_s, ridge_reg=1e-6)
    x_b_rot_hat = hub_rot.reconstruct_A_to_B(x_a_rot[n_tr:])
    ang_rot = evaluate_true_cross_family_angle(x_b_clean[n_tr:], x_b_rot_hat)
    assert ang_rot["angle_deg"] < 5.0, ang_rot

    # Verify serialization roundtrip
    hub_reloaded = type(hub_rot).from_dict(hub_rot.to_dict())
    assert np.allclose(hub_reloaded.reconstruct_A_to_B(x_a_rot[n_tr:]), x_b_rot_hat, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Squared-Attention-Weighted V Concentration Loss Unit Tests
# ---------------------------------------------------------------------------


def test_attention_weighted_v_concentration_loss_gradients_and_nullspace() -> None:
    """Verify high-attention token gets >10x gradient magnitude over low-attention filler,
    ker(W_O) error gets ~0 penalty, and `v_err_concentration_ratio` tracks concentration.
    """
    import torch
    from kvhawk.light.pls_hub import attention_weighted_v_concentration_loss

    torch.manual_seed(243)
    s_k, n_kv, d_v = 8, 2, 16
    n_q, t_q, d_model = 4, 3, 24

    # High-attention buried fact at k=2 (alpha=0.85), low-attention filler at k=5 (alpha=0.02)
    alpha = torch.full((1, n_q, t_q, s_k), 0.02, dtype=torch.float32)
    alpha[:, :, :, 2] = 0.85
    alpha = alpha / alpha.sum(dim=-1, keepdim=True)

    w_o = torch.randn(d_model, n_q * d_v) / math.sqrt(float(n_q * d_v))
    v_nat = torch.randn(1, s_k, n_kv, d_v)

    # Equal error perturbation at k=2 (fact) and k=5 (filler)
    v_hat = v_nat.detach().clone()
    v_hat[:, 2, :, :] += 0.5
    v_hat[:, 5, :, :] += 0.5
    v_hat.requires_grad_(True)

    loss, diag = attention_weighted_v_concentration_loss(alpha, v_hat, v_nat, w_o)
    loss.backward()
    assert v_hat.grad is not None
    grad_fact = float(v_hat.grad[:, 2].norm().item())
    grad_filler = float(v_hat.grad[:, 5].norm().item())
    assert grad_fact > 10.0 * grad_filler, f"Expected >10x gradient on buried fact: {grad_fact} vs {grad_filler}"

    # Verify v_err_concentration_ratio < 1.0 when error is pushed strictly onto filler tokens
    v_filler_only = v_nat.detach().clone()
    v_filler_only[:, 5, :, :] += 1.0
    _, diag_filler = attention_weighted_v_concentration_loss(alpha, v_filler_only, v_nat, w_o)
    assert diag_filler["v_err_concentration_ratio"] < 0.25, diag_filler

    # Verify v_err_concentration_ratio > 1.0 when error hits the high-attention fact token
    v_fact_only = v_nat.detach().clone()
    v_fact_only[:, 2, :, :] += 1.0
    _, diag_fact = attention_weighted_v_concentration_loss(alpha, v_fact_only, v_nat, w_o)
    assert diag_fact["v_err_concentration_ratio"] > 2.0, diag_fact

    # Verify error strictly in ker(W_O) pays zero loss
    w_o_rank_def = torch.zeros(d_model, n_q * d_v)
    w_o_rank_def[:, : (n_q * d_v // 2)] = 1.0  # second half of each head is in ker(W_O)
    # Build per-head null vector (zero in first half of D_v)
    w_o_head_null = torch.zeros(d_model, n_q, d_v)
    w_o_head_null[:, :, : d_v // 2] = torch.randn(d_model, n_q, d_v // 2)
    w_o_flat_null = w_o_head_null.reshape(d_model, n_q * d_v)
    v_null_err = v_nat.detach().clone()
    v_null_err[:, :, :, d_v // 2 :] += 3.0
    loss_null, _ = attention_weighted_v_concentration_loss(alpha, v_null_err, v_nat, w_o_flat_null)
    assert float(loss_null.item()) < 1e-10


# ---------------------------------------------------------------------------
# 4. Wrong-Cartridge Contrastive KL Margin Loss Unit Test
# ---------------------------------------------------------------------------


def test_wrong_cartridge_contrastive_kl_margin_loss() -> None:
    """Verify hinge contrastive margin triggers when gap < margin and vanishes when gap >= margin."""
    import torch
    from kvhawk.light.pls_hub import wrong_cartridge_contrastive_kl_margin_loss

    # Violated margin: kl_mounted=1.0, kl_wrong=1.2 (gap=0.2 < margin=0.5) -> hinge=0.3
    kl_m = torch.tensor(1.0, requires_grad=True)
    kl_w = torch.tensor(1.2)
    loss_violated = wrong_cartridge_contrastive_kl_margin_loss(kl_m, kl_w, margin=0.5)
    assert math.isclose(float(loss_violated.item()), 1.3, rel_tol=1e-5)
    loss_violated.backward()
    assert math.isclose(float(kl_m.grad.item()), 2.0, rel_tol=1e-5)

    # Satisfied margin: kl_mounted=0.4, kl_wrong=1.5 (gap=1.1 >= margin=0.5) -> hinge=0.0
    kl_m2 = torch.tensor(0.4, requires_grad=True)
    kl_w2 = torch.tensor(1.5)
    loss_ok = wrong_cartridge_contrastive_kl_margin_loss(kl_m2, kl_w2, margin=0.5)
    assert math.isclose(float(loss_ok.item()), 0.4, rel_tol=1e-5)
    loss_ok.backward()
    assert math.isclose(float(kl_m2.grad.item()), 1.0, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# 5. End-to-End CPU Dry-Run & Modal Runner Import Gate
# ---------------------------------------------------------------------------


def test_v243_train_eval_dry_run_cpu(tmp_path: Path) -> None:
    """Run `benchmarks/v243/train_eval_v243_pls_e4b_inkling.py --dry-run-cpu` and assert PASS."""
    out_json = tmp_path / "v243_dry_run.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "v243" / "train_eval_v243_pls_e4b_inkling.py"),
            "--dry-run-cpu",
            "--output-json",
            str(out_json),
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["compute_units"] == 0.0
    assert rep["phase0_cross_a2b"]["angle_deg"] < 5.0
    assert rep["phase0_cross_b2a"]["angle_deg"] < 5.0
    assert rep["task_counts"]["semantic_cf"] == 25
    assert rep["task_counts"]["multiturn"] == 20
