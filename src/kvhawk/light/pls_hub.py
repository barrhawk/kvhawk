"""KVHawk v2.4.3 — Span-Aligned Cross-Covariance PLS Hub (`SVD(X_A^T X_B)`),
Attention-Weighted V Concentration Loss, and Wrong-Cartridge Contrastive KL Margin.

Strictly `ZERO_TORCH_OK` on import:
  - Hub fitting (`fit_cross_covariance_pls_hub`) and cross-family geometric evaluation
    (`evaluate_true_cross_family_angle`) use pure NumPy.
  - Training loss helpers (`attention_weighted_v_concentration_loss`,
    `wrong_cartridge_contrastive_kl_margin_loss`) lazy-import `torch` ONLY when called.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PLSHubResult:
    """Fitted cross-covariance PLS hub between model families A and B."""

    rank: int
    effective_rank: int
    d_a: int
    d_b: int
    n_samples: int
    mu_A: np.ndarray  # (D_A,) float32
    mu_B: np.ndarray  # (D_B,) float32
    sigma_A: float
    sigma_B: float
    singular_values: np.ndarray  # (effective_rank,) float32
    U_A: np.ndarray  # (D_A, effective_rank) float32
    V_B: np.ndarray  # (D_B, effective_rank) float32
    W_A_to_hub: np.ndarray  # (D_A, rank) float32
    W_hub_to_B: np.ndarray  # (rank, D_B) float32
    W_B_to_hub: np.ndarray  # (D_B, rank) float32
    W_hub_to_A: np.ndarray  # (rank, D_A) float32

    @property
    def b_A_to_hub(self) -> np.ndarray:
        return (-self.mu_A.astype(np.float64) @ self.W_A_to_hub.astype(np.float64)).astype(np.float32)

    @property
    def b_hub_to_B(self) -> np.ndarray:
        return self.mu_B.astype(np.float32)

    @property
    def b_B_to_hub(self) -> np.ndarray:
        return (-self.mu_B.astype(np.float64) @ self.W_B_to_hub.astype(np.float64)).astype(np.float32)

    @property
    def b_hub_to_A(self) -> np.ndarray:
        return self.mu_A.astype(np.float32)

    def project_A_to_hub(self, X_A: np.ndarray) -> np.ndarray:
        x = np.asarray(X_A, dtype=np.float64).reshape(-1, self.d_a)
        z = (x - self.mu_A.astype(np.float64)[None, :]) @ self.W_A_to_hub.astype(np.float64)
        return z.astype(np.float32)

    def project_B_to_hub(self, X_B: np.ndarray) -> np.ndarray:
        x = np.asarray(X_B, dtype=np.float64).reshape(-1, self.d_b)
        z = (x - self.mu_B.astype(np.float64)[None, :]) @ self.W_B_to_hub.astype(np.float64)
        return z.astype(np.float32)

    def reconstruct_A_to_B(self, X_A: np.ndarray) -> np.ndarray:
        z_a = self.project_A_to_hub(X_A).astype(np.float64)
        out = z_a @ self.W_hub_to_B.astype(np.float64) + self.mu_B.astype(np.float64)[None, :]
        return out.astype(np.float32)

    def reconstruct_B_to_A(self, X_B: np.ndarray) -> np.ndarray:
        z_b = self.project_B_to_hub(X_B).astype(np.float64)
        out = z_b @ self.W_hub_to_A.astype(np.float64) + self.mu_A.astype(np.float64)[None, :]
        return out.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "effective_rank": int(self.effective_rank),
            "d_a": int(self.d_a),
            "d_b": int(self.d_b),
            "n_samples": int(self.n_samples),
            "mu_A": self.mu_A,
            "mu_B": self.mu_B,
            "sigma_A": float(self.sigma_A),
            "sigma_B": float(self.sigma_B),
            "singular_values": self.singular_values,
            "U_A": self.U_A,
            "V_B": self.V_B,
            "W_A_to_hub": self.W_A_to_hub,
            "W_hub_to_B": self.W_hub_to_B,
            "W_B_to_hub": self.W_B_to_hub,
            "W_hub_to_A": self.W_hub_to_A,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PLSHubResult":
        return cls(
            rank=int(d["rank"]),
            effective_rank=int(d["effective_rank"]),
            d_a=int(d["d_a"]),
            d_b=int(d["d_b"]),
            n_samples=int(d["n_samples"]),
            mu_A=np.asarray(d["mu_A"], dtype=np.float32),
            mu_B=np.asarray(d["mu_B"], dtype=np.float32),
            sigma_A=float(d["sigma_A"]),
            sigma_B=float(d["sigma_B"]),
            singular_values=np.asarray(d["singular_values"], dtype=np.float32),
            U_A=np.asarray(d["U_A"], dtype=np.float32),
            V_B=np.asarray(d["V_B"], dtype=np.float32),
            W_A_to_hub=np.asarray(d["W_A_to_hub"], dtype=np.float32),
            W_hub_to_B=np.asarray(d["W_hub_to_B"], dtype=np.float32),
            W_B_to_hub=np.asarray(d["W_B_to_hub"], dtype=np.float32),
            W_hub_to_A=np.asarray(d["W_hub_to_A"], dtype=np.float32),
        )


def _inv_sqrt_spd(mat: np.ndarray, reg: float) -> np.ndarray:
    """Symmetric regularized inverse square root `(M + reg * I)^{-1/2}`."""
    sym = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(sym)
    evals_reg = np.maximum(evals, 0.0) + float(reg)
    inv_sqrt = 1.0 / np.sqrt(evals_reg)
    return (evecs * inv_sqrt[None, :]) @ evecs.T


def fit_cross_covariance_pls_hub(
    X_A: np.ndarray,
    X_B: np.ndarray,
    rank: int,
    ridge_reg: float = 1e-4,
    *,
    sv_rel_tol: float = 1e-4,
    eps: float = 1e-8,
) -> PLSHubResult:
    """Fit a Span-Aligned Cross-Covariance PLS Hub via `SVD(X_A_norm^T X_B_norm / N)`.

    Directions present only in Model A (`P_A`) or only in Model B (`P_B`) have zero
    cross-covariance in `C_AB = (X_A_norm^T X_B_norm) / N` and are mathematically deleted
    from the hub basis and transfer projections.
    """
    arr_a = np.asarray(X_A, dtype=np.float64)
    arr_b = np.asarray(X_B, dtype=np.float64)
    if arr_a.ndim < 2 or arr_b.ndim < 2:
        raise ValueError(f"Expected 2D+ arrays (N, ...), got {arr_a.shape} and {arr_b.shape}")
    if arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError(f"Sample count mismatch: X_A has N={arr_a.shape[0]}, X_B has N={arr_b.shape[0]}")
    n = int(arr_a.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 span-aligned samples, got N={n}")

    xa = arr_a.reshape(n, -1)
    xb = arr_b.reshape(n, -1)
    d_a = int(xa.shape[1])
    d_b = int(xb.shape[1])
    req_rank = int(rank)
    if req_rank < 1:
        raise ValueError(f"rank must be >= 1, got {req_rank}")

    # 1. Center and Frobenius-normalize each family independently
    mu_a = np.mean(xa, axis=0)
    mu_b = np.mean(xb, axis=0)
    xa_c = xa - mu_a[None, :]
    xb_c = xb - mu_b[None, :]

    sigma_a = max(float(np.linalg.norm(xa_c, ord="fro") / math.sqrt(float(n))), eps)
    sigma_b = max(float(np.linalg.norm(xb_c, ord="fro") / math.sqrt(float(n))), eps)
    xa_norm = xa_c / sigma_a
    xb_norm = xb_c / sigma_b

    # 2. Exact cross-covariance C_AB = (X_A_norm^T @ X_B_norm) / N and top-rank SVD
    c_ab = (xa_norm.T @ xb_norm) / float(n)
    u_all, s_all, vt_all = np.linalg.svd(c_ab, full_matrices=False)

    k_max = min(req_rank, int(s_all.shape[0]))
    s_top = s_all[:k_max]
    if s_top.size > 0 and s_top[0] > 1e-10:
        sv_thresh = max(1e-8, float(sv_rel_tol) * float(s_top[0]))
        eff_rank = int(np.sum(s_top > sv_thresh))
    else:
        eff_rank = 0

    w_a_to_hub = np.zeros((d_a, req_rank), dtype=np.float64)
    w_hub_to_b = np.zeros((req_rank, d_b), dtype=np.float64)
    w_b_to_hub = np.zeros((d_b, req_rank), dtype=np.float64)
    w_hub_to_a = np.zeros((req_rank, d_a), dtype=np.float64)

    if eff_rank > 0:
        u_act = u_all[:, :eff_rank]  # (D_A, r_act)
        v_act = vt_all[:eff_rank, :].T  # (D_B, r_act)
        s_act = s_top[:eff_rank]

        # Scores lie strictly in span(U_act) / span(V_act) -> zero private modes by construction
        t_a = xa_norm @ u_act  # (N, r_act)
        t_b = xb_norm @ v_act  # (N, r_act)

        # Canonical alignment inside the active r_act-dimensional shared subspace so
        # Z_A and Z_B share matched coordinate scaling while preserving zero private support.
        cov_ta = (t_a.T @ t_a) / float(n)
        cov_tb = (t_b.T @ t_b) / float(n)
        inv_sqrt_a = _inv_sqrt_spd(cov_ta, float(ridge_reg))
        inv_sqrt_b = _inv_sqrt_spd(cov_tb, float(ridge_reg))

        t_a_w = t_a @ inv_sqrt_a
        t_b_w = t_b @ inv_sqrt_b
        p_cca, _, qt_cca = np.linalg.svd((t_a_w.T @ t_b_w) / float(n), full_matrices=False)

        r_a = inv_sqrt_a @ p_cca  # (r_act, r_act)
        r_b = inv_sqrt_b @ qt_cca.T  # (r_act, r_act)

        w_a_act = (u_act / sigma_a) @ r_a  # (D_A, r_act)
        w_b_act = (v_act / sigma_b) @ r_b  # (D_B, r_act)

        z_a = xa_c @ w_a_act  # (N, r_act)
        z_b = xb_c @ w_b_act  # (N, r_act)

        eye_r = np.eye(eff_rank, dtype=np.float64)
        reg_n = float(n) * float(ridge_reg)
        w_h2b_act = np.linalg.solve(z_a.T @ z_a + reg_n * eye_r, z_a.T @ xb_c)  # (r_act, D_B)
        w_h2a_act = np.linalg.solve(z_b.T @ z_b + reg_n * eye_r, z_b.T @ xa_c)  # (r_act, D_A)

        w_a_to_hub[:, :eff_rank] = w_a_act
        w_b_to_hub[:, :eff_rank] = w_b_act
        w_hub_to_b[:eff_rank, :] = w_h2b_act
        w_hub_to_a[:eff_rank, :] = w_h2a_act
    else:
        u_act = np.zeros((d_a, 0), dtype=np.float64)
        v_act = np.zeros((d_b, 0), dtype=np.float64)
        s_act = np.zeros((0,), dtype=np.float64)

    return PLSHubResult(
        rank=req_rank,
        effective_rank=eff_rank,
        d_a=d_a,
        d_b=d_b,
        n_samples=n,
        mu_A=mu_a.astype(np.float32),
        mu_B=mu_b.astype(np.float32),
        sigma_A=float(sigma_a),
        sigma_B=float(sigma_b),
        singular_values=s_act.astype(np.float32),
        U_A=u_act.astype(np.float32),
        V_B=v_act.astype(np.float32),
        W_A_to_hub=w_a_to_hub.astype(np.float32),
        W_hub_to_B=w_hub_to_b.astype(np.float32),
        W_B_to_hub=w_b_to_hub.astype(np.float32),
        W_hub_to_A=w_hub_to_a.astype(np.float32),
    )


def evaluate_true_cross_family_angle(
    K_B_val: np.ndarray,
    K_hat_A_to_B_val: np.ndarray,
    *,
    V_B_val: np.ndarray | None = None,
    V_hat_A_to_B_val: np.ndarray | None = None,
    gram_B: np.ndarray | None = None,
    top_frac: float = 0.25,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Evaluate ONLY valid geometric gate: true cross-family transfer `angle(K_B, K_hat_{A->B})`
    and `sigma_active_cross` on held-out span-aligned validation data (NEVER self-roundtrip).
    """
    kb = np.asarray(K_B_val, dtype=np.float64)
    khat = np.asarray(K_hat_A_to_B_val, dtype=np.float64)
    if kb.shape != khat.shape:
        raise ValueError(f"K_B_val shape {kb.shape} != K_hat_A_to_B_val shape {khat.shape}")
    if kb.ndim < 2:
        raise ValueError(f"Expected at least 2D tensors (N, ...), got {kb.shape}")

    dot = np.sum(kb * khat, axis=-1)
    nb = np.linalg.norm(kb, axis=-1)
    nh = np.linalg.norm(khat, axis=-1)
    cos_vals = np.clip(dot / np.maximum(nb * nh, eps), -1.0, 1.0)
    mean_cos = float(np.mean(cos_vals))
    angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, mean_cos)))))

    k_err = khat - kb
    rel_l2_k = float(np.linalg.norm(k_err) / max(float(np.linalg.norm(kb)), eps))

    # Centered (zero-mean) dynamic alignment + constant-DC-only baseline so large
    # per-channel DC means (e.g. Qwen3-8B Keys ||mu||/sigma > 2) never inflate angles.
    mu_b = np.mean(kb, axis=0, keepdims=True)
    mu_h = np.mean(khat, axis=0, keepdims=True)
    kb_c = kb - mu_b
    kh_c = khat - mu_h
    dot_c = np.sum(kb_c * kh_c, axis=-1)
    nb_c = np.linalg.norm(kb_c, axis=-1)
    nh_c = np.linalg.norm(kh_c, axis=-1)
    cos_c_vals = np.clip(dot_c / np.maximum(nb_c * nh_c, eps), -1.0, 1.0)
    centered_mean_cos = float(np.mean(cos_c_vals))
    centered_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, centered_mean_cos)))))
    centered_rel_l2_k = float(np.linalg.norm(k_err) / max(float(np.linalg.norm(kb_c)), eps))
    centered_r2_k = float(1.0 - (float(np.sum(k_err * k_err)) / max(float(np.sum(kb_c * kb_c)), eps)))

    mu_b_norm = np.linalg.norm(mu_b, axis=-1)
    dc_dot = np.sum(kb * mu_b, axis=-1)
    dc_cos_vals = np.clip(dc_dot / np.maximum(nb * mu_b_norm, eps), -1.0, 1.0)
    dc_only_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.mean(dc_cos_vals)))))))

    sigma_active_cross = rel_l2_k
    sigma_null_cross = 0.0

    if V_B_val is not None and V_hat_A_to_B_val is not None:
        vb = np.asarray(V_B_val, dtype=np.float64)
        vh = np.asarray(V_hat_A_to_B_val, dtype=np.float64)
        if vb.shape != vh.shape:
            raise ValueError(f"V_B_val shape {vb.shape} != V_hat_A_to_B_val shape {vh.shape}")
        verr = vh - vb
        v_sq_sum = max(float(np.sum(vb * vb)), 1e-12)
        if gram_B is not None:
            g = np.asarray(gram_B, dtype=np.float64)
            if verr.ndim == 2:
                # Flatten (N, D_v) with (D_v, D_v) gram
                verr_3d = verr[:, None, :]
                g_3d = g[None, :, :] if g.ndim == 2 else g
            elif verr.ndim == 3:
                verr_3d = verr
                g_3d = g[None, :, :] if g.ndim == 2 else g
            else:
                raise ValueError(f"Unsupported V_B_val ndim={verr.ndim}")
            d_v = int(verr_3d.shape[-1])
            g_sym = 0.5 * (g_3d + np.swapaxes(g_3d, -1, -2))
            _, evecs = np.linalg.eigh(g_sym)  # (G, d_v, d_v), ascending
            k_top = max(1, min(d_v, int(round(float(top_frac) * d_v))))
            split = d_v - k_top
            proj = np.einsum("tgd,gdj->tgj", verr_3d, evecs)
            energy = proj * proj
            cave_e = float(np.sum(energy[..., :split]))
            active_e = float(np.sum(energy[..., split:]))
            sigma_active_cross = float(math.sqrt(active_e / v_sq_sum))
            sigma_null_cross = float(math.sqrt(cave_e / v_sq_sum))
        else:
            sigma_active_cross = float(math.sqrt(float(np.sum(verr * verr)) / v_sq_sum))

    return {
        "angle_deg": round(angle_deg, 4),
        "theta_eff_deg": round(angle_deg, 4),
        "mean_cos_k": round(mean_cos, 6),
        "rel_l2_k": round(rel_l2_k, 6),
        "centered_angle_deg": round(centered_angle_deg, 4),
        "centered_mean_cos_k": round(centered_mean_cos, 6),
        "centered_rel_l2_k": round(centered_rel_l2_k, 6),
        "centered_r2_k": round(centered_r2_k, 6),
        "dc_only_angle_deg": round(dc_only_angle_deg, 4),
        "sigma_active_cross": round(sigma_active_cross, 6),
        "sigma_null_cross": round(sigma_null_cross, 6),
    }


# ---------------------------------------------------------------------------
# Lazy-Torch Training Losses (import torch ONLY inside functions)
# ---------------------------------------------------------------------------


def attention_weighted_v_concentration_loss(
    attn_weights_target: Any,
    V_hat: Any,
    V_native: Any,
    W_O: Any,
    *,
    eps: float = 1e-12,
) -> tuple[Any, dict[str, float]]:
    """Squared-attention-weighted `W_O`-projected Value concentration loss.

    Weights position-wise `W_O`-projected V error `|| (V_hat[k,h] - V_native[k,h]) W_{O,h}^T ||^2 / D_model`
    by squared ground-truth target attention weights `alpha_h(q, k)^2`, protecting high-attention
    buried facts & nonces instead of wasting capacity on uniform filler tokens.

    Returns `(loss, diagnostics)` where `diagnostics["v_err_concentration_ratio"]` is
    `weighted_v_err / uniform_v_err` (< 1.0 when residual error is pushed out of attended subspaces).
    """
    import torch

    vh = V_hat.float()
    vn = V_native.float()
    if vh.ndim == 3:
        vh = vh.unsqueeze(0)
    if vn.ndim == 3:
        vn = vn.unsqueeze(0)
    if vh.shape != vn.shape:
        raise ValueError(f"V_hat shape {tuple(vh.shape)} != V_native shape {tuple(vn.shape)}")

    aw = attn_weights_target.detach().float().to(device=vh.device)
    if aw.ndim == 3:
        aw = aw.unsqueeze(0)
    if aw.ndim != 4:
        raise ValueError(f"Expected 3D (H_q, T_q, S_k) or 4D (B, H_q, T_q, S_k) attn_weights, got {tuple(aw.shape)}")

    b_sz, s_k, n_kv, d_v = vh.shape
    b_aw, n_q, t_q, s_aw = aw.shape
    if b_aw != b_sz or s_aw != s_k:
        raise ValueError(
            f"attn_weights shape {tuple(aw.shape)} incompatible with V shape {tuple(vh.shape)}"
        )
    if n_q % n_kv != 0:
        raise ValueError(f"n_q={n_q} must be divisible by n_kv={n_kv}")
    g_rep = n_q // n_kv

    e_v = vh - vn  # (B, S_k, H_kv, D_v)
    e_v_q = e_v.repeat_interleave(g_rep, dim=2) if g_rep > 1 else e_v  # (B, S_k, H_q, D_v)

    w_o_f = W_O.float().to(device=vh.device)
    if w_o_f.ndim != 2:
        raise ValueError(f"Expected 2D W_O tensor, got {tuple(w_o_f.shape)}")
    in_dim = n_q * d_v
    if w_o_f.shape[1] == in_dim:
        d_model = int(w_o_f.shape[0])
        w_o_4d = w_o_f.reshape(d_model, n_q, d_v)
    elif w_o_f.shape[0] == in_dim:
        d_model = int(w_o_f.shape[1])
        w_o_4d = w_o_f.t().reshape(d_model, n_q, d_v)
    else:
        raise ValueError(f"W_O shape {tuple(w_o_f.shape)} incompatible with n_q * d_v = {in_dim}")

    # Position-wise W_O-projected error per (B, S_k, H_q): zero penalty inside ker(W_{O,h})
    proj_err = torch.einsum("bkhd,mhd->bkhm", e_v_q, w_o_4d)
    pos_head_err = proj_err.pow(2).mean(dim=-1).permute(0, 2, 1)  # (B, H_q, S_k)

    # Squared ground-truth attention weights alpha_h(q, k)^2 summed over queries -> (B, H_q, S_k)
    alpha_sq = aw.pow(2).sum(dim=2)
    denom = alpha_sq.sum().clamp_min(float(eps))
    weighted_loss = (alpha_sq * pos_head_err).sum() / denom

    uniform_err = pos_head_err.mean()
    ratio = float((weighted_loss.detach() / uniform_err.detach().clamp_min(float(eps))).item())
    return weighted_loss, {
        "v_err_concentration_ratio": ratio,
        "weighted_v_err": float(weighted_loss.detach().item()),
        "uniform_v_err": float(uniform_err.detach().item()),
    }


def wrong_cartridge_contrastive_kl_margin_loss(
    kl_mounted: Any,
    kl_wrong: Any,
    margin: float = 0.5,
    *,
    lambda_margin: float = 1.0,
) -> Any:
    """Unaligned suffix continuation KL plus hinge contrastive margin vs `wrong_cartridge`.

    Computes `kl_mounted + lambda_margin * F.relu(margin - (kl_wrong - kl_mounted))`,
    forcing `mounted` to beat `wrong_cartridge` by at least `margin` nats on suffix continuation.
    """
    import torch
    import torch.nn.functional as F

    kl_m = kl_mounted.float() if isinstance(kl_mounted, torch.Tensor) else torch.tensor(float(kl_mounted), dtype=torch.float32)
    kl_w = (
        kl_wrong.float().to(device=kl_m.device)
        if isinstance(kl_wrong, torch.Tensor)
        else torch.tensor(float(kl_wrong), dtype=torch.float32, device=kl_m.device)
    )
    hinge = F.relu(float(margin) - (kl_w - kl_m))
    return kl_m + float(lambda_margin) * hinge


__all__ = [
    "PLSHubResult",
    "attention_weighted_v_concentration_loss",
    "evaluate_true_cross_family_angle",
    "fit_cross_covariance_pls_hub",
    "wrong_cartridge_contrastive_kl_margin_loss",
]
