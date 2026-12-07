#!/usr/bin/env python3
"""Unit + synthetic star-topology tests for KVHawk v2.4.5 Hub-Lock primitives."""
from __future__ import annotations

import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_zero_torch_invariant() -> None:
    import os
    import subprocess

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, kvhawk.light as l, kvhawk.light.hub_lock as hl; "
            "assert 'torch' not in sys.modules, 'Importing kvhawk.light.hub_lock eagerly imported torch!'; "
            "assert hasattr(l, 'compute_hub_gauge_lock_loss'); print('ZERO_TORCH_OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "ZERO_TORCH_OK" in proc.stdout, (
        f"ZERO_TORCH_OK failed:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    )


def test_safe_residual_out_scale_fixes_q3_blowup_and_preserves_e4b() -> None:
    from kvhawk.light.hub_lock import safe_residual_out_scale

    # Exact Qualia v243b-fix numbers:
    # E4B K: sigma_A=3.42, flat_dim=4096 -> 2 * 3.42 / 64 = 0.106875 (PRESERVED!)
    e4b_k = safe_residual_out_scale(3.42, 4096)
    assert abs(e4b_k - 0.106875) < 1e-4, f"Expected ~0.1069, got {e4b_k}"

    # Qwen3 band-0 K: sigma_B=120.32, g_dim=6144 -> raw 3.0702 -> CAPPED AT 1.0!
    q3_k0 = safe_residual_out_scale(120.32, 6144)
    assert q3_k0 == 1.0, f"Expected cap 1.0 on Q3 K0, got {q3_k0}"

    # Qwen3 band-5 V: sigma_B=322.57, g_dim=6144 -> raw 8.2306 -> CAPPED AT 1.0!
    q3_v5 = safe_residual_out_scale(322.57, 6144)
    assert q3_v5 == 1.0, f"Expected cap 1.0 on Q3 V5, got {q3_v5}"

    # Llama-3.1 band-5 K: sigma_L=86.035, g_dim=6144 -> raw 2.195 -> CAPPED AT 1.0!
    l3_k5 = safe_residual_out_scale(86.035, 6144)
    assert l3_k5 == 1.0, f"Expected cap 1.0 on Llama3 K5, got {l3_k5}"

    # Small Llama-3.1 band-0 V: sigma_L=10.079, g_dim=5120 -> raw 0.2817 (PRESERVED!)
    l3_v0 = safe_residual_out_scale(10.079, 5120)
    assert 0.27 < l3_v0 < 0.29, f"Expected ~0.2817 on Llama3 V0, got {l3_v0}"


def test_attention_weighted_gauge_lock_prioritizes_needle() -> None:
    import torch
    from kvhawk.light.hub_lock import (
        HubLockConfig,
        compute_hub_gauge_lock_loss,
        compute_token_attention_weights,
        compute_unaligned_moment_tether,
    )

    torch.manual_seed(42)
    za_k = torch.randn(6, 32, 4, 128)
    za_v = torch.randn(6, 32, 4, 128)

    # 1. Exact identity gives exact zero loss
    loss0, diag0 = compute_hub_gauge_lock_loss((za_k.clone(), za_v.clone()), (za_k, za_v))
    assert float(loss0.item()) < 1e-5, f"Identity gauge loss too large: {loss0.item()}"
    assert diag0["gauge_cos_k"] > 0.9999 and diag0["gauge_angle_deg_k"] < 0.5

    # 2. Peaked attention on needle token idx=7 vs filler idx=20
    attn_mass = torch.full((32,), 0.01)
    attn_mass[7] = 0.69  # needle absorbs 69% of receiver attention
    w = compute_token_attention_weights(attn_mass, uniform_mix=0.35, max_clip=6.0)
    assert abs(float(w.mean().item()) - 1.0) < 1e-4
    assert float(w[7].item()) > 4.0 * float(w[20].item()), f"Needle weight not prioritized: {w[7]} vs {w[20]}"

    # Equal error on needle vs filler -> strictly higher loss & gradient on needle!
    zs_k = (za_k + 0.1 * torch.randn_like(za_k)).detach().requires_grad_(True)
    zs_v = (za_v + 0.1 * torch.randn_like(za_v)).detach().requires_grad_(True)
    loss_w, diag_w = compute_hub_gauge_lock_loss((zs_k, zs_v), (za_k, za_v), token_weights=w)
    loss_w.backward()
    grad_needle = float(zs_k.grad[:, 7].norm().item())
    grad_filler = float(zs_k.grad[:, 20].norm().item())
    assert grad_needle > 3.0 * grad_filler, f"Expected needle grad >> filler grad: {grad_needle} vs {grad_filler}"

    # 3. Unaligned moment tether works when L_spoke != L_anchor
    zs_unaligned = (torch.randn(6, 45, 4, 128), torch.randn(6, 45, 4, 128))
    m_loss = compute_unaligned_moment_tether(zs_unaligned, (za_k, za_v))
    assert float(m_loss.item()) >= 0.0 and math.isfinite(float(m_loss.item()))


def test_noisy_hub_read_hardening_calibration_and_eval_noop() -> None:
    import torch
    from kvhawk.light.hub_lock import HubLockConfig, hub_read_noise_schedule, inject_hub_read_noise

    cfg = HubLockConfig()
    assert hub_read_noise_schedule(0, 500, 300, cfg) == 0.0
    assert abs(hub_read_noise_schedule(50, 500, 300, cfg) - 0.04) < 1e-6
    assert abs(hub_read_noise_schedule(200, 500, 300, cfg) - 0.08) < 1e-6
    assert abs(hub_read_noise_schedule(800, 500, 300, cfg) - 0.12) < 1e-6

    gen = torch.Generator().manual_seed(7)
    zk = torch.randn(6, 64, 4, 128, generator=gen) * 3.5
    zv = torch.randn(6, 64, 4, 128, generator=gen) * 0.8

    # Eval mode must be exact identity
    ek, ev = inject_hub_read_noise((zk, zv), rel_std=0.12, training=False)
    assert torch.equal(ek, zk) and torch.equal(ev, zv)

    # Train mode matches calibrated relative RMS within +/-15%
    nk, nv = inject_hub_read_noise((zk, zv), rel_std=0.10, rank_mix=0.35, training=True, generator=gen)
    rel_k = float((nk - zk).pow(2).mean().sqrt().item() / zk.pow(2).mean().sqrt().item())
    rel_v = float((nv - zv).pow(2).mean().sqrt().item() / zv.pow(2).mean().sqrt().item())
    assert 0.085 <= rel_k <= 0.115, f"Unexpected rel_k noise: {rel_k}"
    assert 0.085 <= rel_v <= 0.115, f"Unexpected rel_v noise: {rel_v}"


def test_synthetic_3way_zero_shot_gauge_lock_beats_unlocked() -> None:
    """Mini synthetic 3-spoke proof: Spoke A (anchor), Spoke Q (Qwen), Spoke L (Llama).

    Both Q and L train ONLY against A (never seeing each other). With gauge-lock + noisy-hub
    read hardening, zero-shot Q -> L reconstruction error drops dramatically vs unlocked!
    """
    import torch
    import torch.nn as nn
    from kvhawk.light.hub_lock import (
        HubLockConfig,
        compute_hub_gauge_lock_loss,
        inject_hub_read_noise,
    )

    torch.manual_seed(2026)
    d = 32
    n_tok = 96
    # Shared ground-truth semantic latents U; each lab sees a different orthogonal projection
    U = torch.randn(n_tok, d)
    Q_orth = torch.linalg.qr(torch.randn(d, d)).Q
    L_orth = torch.linalg.qr(torch.randn(d, d)).Q
    X_A = U
    X_Q = U @ Q_orth
    X_L = U @ L_orth

    def _run(use_hub_lock: bool) -> float:
        torch.manual_seed(123)
        # Anchor hub A is identity; Q and L have write/read linear maps
        # Intentionally give Q->A an arbitrary invertible gauge freedom if unlocked!
        W_Q = nn.Linear(d, d, bias=False)
        R_A_for_Q = nn.Linear(d, d, bias=False)
        R_L = nn.Linear(d, d, bias=False)

        # Stage 1: train Q.write + A.read jointly (Q -> A)
        opt_q = torch.optim.Adam(list(W_Q.parameters()) + list(R_A_for_Q.parameters()), lr=2e-2)
        for _ in range(180):
            opt_q.zero_grad()
            z_q = W_Q(X_Q)
            loss = (R_A_for_Q(z_q) - X_A).pow(2).mean()
            if use_hub_lock:
                # Anchor Q.write onto canonical Z_A = X_A!
                gl, _ = compute_hub_gauge_lock_loss(
                    (z_q.view(1, n_tok, 1, d), z_q.view(1, n_tok, 1, d)),
                    (X_A.view(1, n_tok, 1, d), X_A.view(1, n_tok, 1, d)),
                    cfg=HubLockConfig(lambda_gauge_mse=0.5, lambda_gauge_cos=0.5),
                )
                loss = loss + gl
            loss.backward()
            opt_q.step()

        # Stage 2: freeze A, train L.read ONLY against Z_A = X_A (never sees Q!)
        opt_l = torch.optim.Adam(R_L.parameters(), lr=2e-2)
        for _ in range(180):
            opt_l.zero_grad()
            z_in = X_A
            if use_hub_lock:
                z_in, _ = inject_hub_read_noise(
                    (X_A.view(1, n_tok, 1, d), X_A.view(1, n_tok, 1, d)),
                    rel_std=0.08,
                    rank_mix=0.35,
                    training=True,
                )
                z_in = z_in.view(n_tok, d)
            loss = (R_L(z_in) - X_L).pow(2).mean()
            loss.backward()
            opt_l.step()

        # Zero-shot Q -> L evaluation on unseen test latents!
        U_test = torch.randn(64, d)
        with torch.no_grad():
            pred_L = R_L(W_Q(U_test @ Q_orth))
            true_L = U_test @ L_orth
            return float((pred_L - true_L).pow(2).mean().item())

    err_unlocked = _run(use_hub_lock=False)
    err_locked = _run(use_hub_lock=True)
    assert err_locked < 0.15 * err_unlocked, (
        f"Expected hub-locked zero-shot 3-way MSE << unlocked: locked={err_locked:.4f} vs unlocked={err_unlocked:.4f}"
    )
    print(
        f"SYNTHETIC_3WAY_PROOF_OK | zero-shot Q->L MSE: unlocked={err_unlocked:.4f} -> hub_locked={err_locked:.4f} "
        f"({err_unlocked / max(1e-6, err_locked):.1f}x error reduction!)"
    )


if __name__ == "__main__":
    test_zero_torch_invariant()
    test_safe_residual_out_scale_fixes_q3_blowup_and_preserves_e4b()
    test_attention_weighted_gauge_lock_prioritizes_needle()
    test_noisy_hub_read_hardening_calibration_and_eval_noop()
    test_synthetic_3way_zero_shot_gauge_lock_beats_unlocked()
    print("ALL_V245_HUB_LOCK_TESTS_PASSED")
