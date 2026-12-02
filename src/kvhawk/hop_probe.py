"""Read-Only Working-Set Memory (WSM) 3-Head Hop/Miss Probe (Zero-PyTorch CPU Default).

Pure Python stdlib + NumPy implementation (ZERO `torch`, `triton`, or `transformers`
imports at module load time; optional PyTorch helpers are lazily imported ONLY if called).

Architecture & guarantees:
  - 100% Read-Only: inspects frozen final/penultimate hidden states without mutating any
    hidden tensor, model weight, or output logit (`0.0` logit drift, `0.0` weight drift).
  - Compact `< 2 MiB` serialized footprint (`< 2,097,152` bytes for `.npz` + `.json`
    even at `hidden_size = 2816` Gemma-4 26B-A4B or `hidden_size = 1536` Gemma-4 E2B).
  - 3 calibrated binary heads:
      1. `p_sufficient`: Is current `4K` active context sufficient to answer correctly?
      2. `p_hop_flips`:  Will an extra `.kvimage` hop flip wrong -> right?
      3. `p_escalate`:   Should the controller escalate/abort (low confidence / missing evidence)?
  - Deterministic pure-NumPy `compute_auroc` (exact mid-rank Mann-Whitney U / trapezoidal ROC
    with tie handling; zero `sklearn` dependency) and `evaluate_hop_probe` returning per-head
    AUROC, ECE, and routing policy decisions (`"answer"`, `"hop"`, `"escalate"`).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

HOP_PROBE_SCHEMA: str = "kvhawk.hop_probe/v1"
HEAD_NAMES: tuple[str, str, str] = ("p_sufficient", "p_hop_flips", "p_escalate")
MAX_PROBE_SERIALIZED_BYTES: int = 2 * 1024 * 1024  # 2,097,152 bytes (2 MiB strict ceiling)


# ---------------------------------------------------------------------------
# 1. Exact Pure-NumPy Metrics (AUROC with Tie Handling + Calibration ECE)
# ---------------------------------------------------------------------------
def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z64, dtype=np.float64)
    pos = z64 >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z64[pos]))
    ez = np.exp(z64[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def compute_auroc(
    y_true: Iterable[int | float] | np.ndarray,
    y_score: Iterable[float] | np.ndarray,
) -> float:
    """Deterministic exact AUROC via mid-rank Mann-Whitney U (exact trapezoidal ROC with ties).

    Zero `sklearn` dependency. Handles arbitrary tied scores via exact average mid-ranks.
    Returns `float("nan")` if `y_true` is empty or contains only a single class.
    """
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if yt.shape[0] != ys.shape[0]:
        raise ValueError(f"Length mismatch: y_true={yt.shape[0]} vs y_score={ys.shape[0]}")
    n = int(yt.shape[0])
    if n == 0:
        return float("nan")
    if not np.all(np.isfinite(ys)):
        raise ValueError("y_score contains non-finite values (NaN or Inf)")
    if not np.all((yt == 0.0) | (yt == 1.0)):
        raise ValueError("y_true must contain binary labels in {0, 1}")

    pos_mask = yt == 1.0
    n_pos = int(np.sum(pos_mask))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Sort scores ascending and assign exact 1-based average mid-ranks to tied groups
    order = np.argsort(ys, kind="mergesort")
    ys_sorted = ys[order]
    pos_sorted = pos_mask[order]

    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        v = ys_sorted[i]
        while j < n and ys_sorted[j] == v:
            j += 1
        # 1-based positions are (i+1)..j -> average rank = 0.5 * ((i + 1) + j)
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[i:j] = avg_rank
        i = j

    rank_sum_pos = float(np.sum(ranks[pos_sorted]))
    u_stat = rank_sum_pos - 0.5 * float(n_pos) * float(n_pos + 1)
    return float(u_stat / (float(n_pos) * float(n_neg)))


def compute_ece(
    y_true: Iterable[int | float] | np.ndarray,
    y_prob: Iterable[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) over `n_bins` uniform-width bins in `[0, 1]`."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"Length mismatch: y_true={yt.shape[0]} vs y_prob={yp.shape[0]}")
    n = int(yt.shape[0])
    if n == 0:
        return float("nan")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    if not np.all(np.isfinite(yp)):
        raise ValueError("y_prob contains non-finite values (NaN or Inf)")
    if not np.all((yt == 0.0) | (yt == 1.0)):
        raise ValueError("y_true must contain binary labels in {0, 1}")

    yp_c = np.clip(yp, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (yp_c >= lo) & (yp_c <= hi)
        else:
            mask = (yp_c >= lo) & (yp_c < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(yt[mask]))
            conf = float(np.mean(yp_c[mask]))
            ece += (cnt / float(n)) * abs(acc - conf)
    return float(ece)


# ---------------------------------------------------------------------------
# 2. Deterministic Routing Policy (`"answer"`, `"hop"`, `"escalate"`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RoutingPolicy:
    """Deterministic decision thresholds mapping `(p_sufficient, p_hop_flips, p_escalate)` to action."""

    sufficient_threshold: float = 0.60
    hop_threshold: float = 0.45
    hop_override_threshold: float = 0.72
    escalate_threshold: float = 0.60
    hard_escalate_threshold: float = 0.85

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def route_decision(
    p_sufficient: float,
    p_hop_flips: float,
    p_escalate: float,
    *,
    policy: RoutingPolicy | None = None,
) -> str:
    """Map 3-head probabilities to one of `{"answer", "hop", "escalate"}`."""
    pol = policy if policy is not None else RoutingPolicy()
    ps = float(p_sufficient)
    ph = float(p_hop_flips)
    pe = float(p_escalate)

    if pe >= pol.hard_escalate_threshold:
        return "escalate"
    if ps >= pol.sufficient_threshold and ph < pol.hop_override_threshold and pe < pol.escalate_threshold:
        return "answer"
    if ph >= pol.hop_threshold and ph >= pe:
        return "hop"
    if pe >= pol.escalate_threshold:
        return "escalate"
    if ps >= ph and ps >= pe:
        return "answer"
    if ph >= pe:
        return "hop"
    return "escalate"


def ground_truth_action(y_sufficient: int | float, y_hop_flips: int | float, y_escalate: int | float) -> str:
    """Canonical optimal action for a labeled trajectory row `(y_sufficient, y_hop_flips, y_escalate)`."""
    if float(y_sufficient) >= 0.5:
        return "answer"
    if float(y_hop_flips) >= 0.5:
        return "hop"
    if float(y_escalate) >= 0.5:
        return "escalate"
    return "escalate"


# ---------------------------------------------------------------------------
# 3. Read-Only 3-Head Hop/Miss Probe (Linear or Compact Bottleneck MLP)
# ---------------------------------------------------------------------------
class ReadOnlyHopProbe:
    """Read-only 3-head probe over frozen LLM hidden states (`< 2 MiB` serialized footprint).

    Supports:
      - `arch="mlp"` (default, `bottleneck=64`): `d_in -> bottleneck (ReLU) -> 3`
      - `arch="linear"` (`bottleneck=0`): direct linear `d_in -> 3`
    Never mutates input hidden states (`0.0` drift guaranteed).
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        bottleneck: int = 64,
        arch: str = "mlp",
        standardize: bool = True,
        seed: int = 42,
        layer_offset: int = -1,
        model_id: str = "",
        policy: RoutingPolicy | None = None,
    ) -> None:
        d_in = int(hidden_size)
        if d_in <= 0:
            raise ValueError(f"hidden_size must be > 0, got {d_in}")
        arch_l = str(arch).lower()
        if arch_l not in ("linear", "mlp"):
            raise ValueError(f"Unsupported arch={arch!r}; expected 'linear' or 'mlp'")
        bn = 0 if arch_l == "linear" else int(bottleneck)
        if arch_l == "mlp" and bn <= 0:
            raise ValueError(f"arch='mlp' requires bottleneck > 0, got {bn}")

        self.hidden_size = d_in
        self.bottleneck = bn
        self.arch = arch_l
        self.standardize = bool(standardize)
        self.layer_offset = int(layer_offset)
        self.model_id = str(model_id)
        self.policy = policy if policy is not None else RoutingPolicy()

        rng = np.random.default_rng(int(seed))
        self.feat_mean = np.zeros((d_in,), dtype=np.float32)
        self.feat_inv_std = np.ones((d_in,), dtype=np.float32)

        if self.arch == "linear":
            scale = math.sqrt(1.0 / d_in)
            self.w1 = (rng.standard_normal((d_in, 3)) * scale).astype(np.float32)
            self.b1 = np.zeros((3,), dtype=np.float32)
            self.w2: np.ndarray | None = None
            self.b2: np.ndarray | None = None
        else:
            s1 = math.sqrt(2.0 / d_in)
            s2 = math.sqrt(1.0 / bn)
            self.w1 = (rng.standard_normal((d_in, bn)) * s1).astype(np.float32)
            self.b1 = np.zeros((bn,), dtype=np.float32)
            self.w2 = (rng.standard_normal((bn, 3)) * s2).astype(np.float32)
            self.b2 = np.zeros((3,), dtype=np.float32)

        self._check_budget_estimate()

    @property
    def num_parameters(self) -> int:
        tot = int(self.w1.size + self.b1.size)
        if self.w2 is not None and self.b2 is not None:
            tot += int(self.w2.size + self.b2.size)
        if self.standardize:
            tot += int(self.feat_mean.size + self.feat_inv_std.size)
        return tot

    def estimated_fp32_bytes(self) -> int:
        return self.num_parameters * 4

    def _check_budget_estimate(self) -> None:
        est = self.estimated_fp32_bytes()
        if est >= MAX_PROBE_SERIALIZED_BYTES:
            raise ValueError(
                f"Probe parameter footprint ({est:,} bytes) exceeds 2 MiB ceiling "
                f"({MAX_PROBE_SERIALIZED_BYTES:,} bytes). Reduce bottleneck={self.bottleneck}."
            )

    def _prepare_input(self, hidden_states: np.ndarray) -> tuple[np.ndarray, bool]:
        """Read-only view/copy conversion to 2D float32 without EVER mutating `hidden_states`."""
        arr = np.asarray(hidden_states)
        if arr.ndim == 1:
            is_1d = True
            if arr.shape[0] != self.hidden_size:
                raise ValueError(f"Expected hidden_size={self.hidden_size}, got {arr.shape[0]}")
            x = np.asarray(arr, dtype=np.float32)[None, :]
        elif arr.ndim == 2:
            is_1d = False
            if arr.shape[1] != self.hidden_size:
                raise ValueError(f"Expected hidden_size={self.hidden_size}, got {arr.shape[1]}")
            x = np.asarray(arr, dtype=np.float32)
        else:
            raise ValueError(f"hidden_states must be 1D or 2D, got shape {arr.shape}")

        if self.standardize:
            # Creates a fresh array; NEVER writes into `hidden_states`
            x_norm = (x - self.feat_mean) * self.feat_inv_std
        else:
            x_norm = x
        return x_norm, is_1d

    def predict_logits(self, hidden_states: np.ndarray) -> np.ndarray:
        """Compute raw 3-head logits without mutating `hidden_states`."""
        x, is_1d = self._prepare_input(hidden_states)
        if self.arch == "linear":
            logits = x @ self.w1 + self.b1
        else:
            assert self.w2 is not None and self.b2 is not None
            h = np.maximum(0.0, x @ self.w1 + self.b1)
            logits = h @ self.w2 + self.b2
        out = logits.astype(np.float32, copy=False)
        return out[0] if is_1d else out

    def predict_proba(self, hidden_states: np.ndarray) -> np.ndarray:
        """Compute calibrated 3-head probabilities `(..., 3)` without mutating `hidden_states`."""
        logits = self.predict_logits(hidden_states)
        return _stable_sigmoid(logits).astype(np.float32)

    def predict_dict(self, hidden_state: np.ndarray, *, policy: RoutingPolicy | None = None) -> dict[str, Any]:
        """Single-sample read-only inference returning named probabilities + routing decision."""
        probs = self.predict_proba(hidden_state)
        if probs.ndim != 1 or probs.shape[0] != 3:
            raise ValueError(f"predict_dict expects a single 1D hidden state, got output shape {probs.shape}")
        p_suff, p_hop, p_esc = float(probs[0]), float(probs[1]), float(probs[2])
        action = route_decision(p_suff, p_hop, p_esc, policy=policy or self.policy)
        return {
            "p_sufficient": p_suff,
            "p_hop_flips": p_hop,
            "p_escalate": p_esc,
            "action": action,
        }

    def route_batch(self, hidden_states: np.ndarray, *, policy: RoutingPolicy | None = None) -> list[str]:
        probs = self.predict_proba(hidden_states)
        if probs.ndim == 1:
            probs = probs[None, :]
        pol = policy or self.policy
        return [route_decision(float(r[0]), float(r[1]), float(r[2]), policy=pol) for r in probs]

    def _snapshot_weights(self) -> dict[str, np.ndarray]:
        snap: dict[str, np.ndarray] = {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "feat_mean": self.feat_mean.copy(),
            "feat_inv_std": self.feat_inv_std.copy(),
        }
        if self.w2 is not None and self.b2 is not None:
            snap["w2"] = self.w2.copy()
            snap["b2"] = self.b2.copy()
        return snap

    def _restore_weights(self, snap: dict[str, np.ndarray]) -> None:
        self.w1 = snap["w1"].copy()
        self.b1 = snap["b1"].copy()
        self.feat_mean = snap["feat_mean"].copy()
        self.feat_inv_std = snap["feat_inv_std"].copy()
        if self.arch == "mlp":
            self.w2 = snap["w2"].copy()
            self.b2 = snap["b2"].copy()

    def fit_numpy(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        Y_val: np.ndarray | None = None,
        epochs: int = 120,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 128,
        pos_weight: Iterable[float] | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Pure-NumPy AdamW trainer with cosine decay & validation AUROC checkpointing."""
        X = np.asarray(X_train, dtype=np.float32)
        Y = np.asarray(Y_train, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.hidden_size:
            raise ValueError(f"X_train must have shape (N, {self.hidden_size}), got {X.shape}")
        if Y.ndim != 2 or Y.shape != (X.shape[0], 3):
            raise ValueError(f"Y_train must have shape ({X.shape[0]}, 3), got {Y.shape}")
        n = int(X.shape[0])
        if n == 0:
            raise ValueError("Cannot train on empty dataset")

        if self.standardize:
            mean = np.mean(X, axis=0, dtype=np.float64).astype(np.float32)
            std = np.std(X, axis=0, dtype=np.float64).astype(np.float32)
            self.feat_mean = mean
            self.feat_inv_std = (1.0 / np.maximum(std, 1e-5)).astype(np.float32)
            Xn = (X - self.feat_mean) * self.feat_inv_std
        else:
            self.feat_mean = np.zeros((self.hidden_size,), dtype=np.float32)
            self.feat_inv_std = np.ones((self.hidden_size,), dtype=np.float32)
            Xn = X

        if pos_weight is not None:
            pw = np.asarray(list(pos_weight), dtype=np.float32).reshape(1, 3)
        else:
            pos_cnt = np.maximum(np.sum(Y, axis=0), 1.0)
            neg_cnt = np.maximum(float(n) - pos_cnt, 1.0)
            pw = np.clip(neg_cnt / pos_cnt, 0.25, 4.0).astype(np.float32).reshape(1, 3)

        params: list[tuple[str, np.ndarray]] = [("w1", self.w1), ("b1", self.b1)]
        if self.arch == "mlp":
            assert self.w2 is not None and self.b2 is not None
            params.extend([("w2", self.w2), ("b2", self.b2)])

        m_state = {k: np.zeros_like(v) for k, v in params}
        v_state = {k: np.zeros_like(v) for k, v in params}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        rng = np.random.default_rng(int(seed))
        bs = max(1, min(int(batch_size), n))

        best_score = -float("inf")
        best_snap = self._snapshot_weights()
        last_loss = 0.0

        for ep in range(int(epochs)):
            # Cosine LR schedule
            lr_t = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, int(epochs)))))
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0

            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                xb = Xn[idx]
                yb = Y[idx]
                b_n = float(xb.shape[0])

                if self.arch == "linear":
                    logits = xb @ self.w1 + self.b1
                    probs = _stable_sigmoid(logits).astype(np.float32)
                    # Weighted BCE loss & gradient
                    w_sample = yb * pw + (1.0 - yb)
                    # Stable BCE: max(z, 0) - z*y + log(1 + exp(-|z|))
                    bce = np.maximum(logits, 0.0) - logits * yb + np.log1p(np.exp(-np.abs(logits)))
                    loss = float(np.mean(bce * w_sample))
                    dlogits = ((probs - yb) * w_sample) / (b_n * 3.0)
                    grads = {
                        "w1": xb.T @ dlogits,
                        "b1": np.sum(dlogits, axis=0),
                    }
                else:
                    assert self.w2 is not None and self.b2 is not None
                    pre_h = xb @ self.w1 + self.b1
                    h = np.maximum(0.0, pre_h)
                    logits = h @ self.w2 + self.b2
                    probs = _stable_sigmoid(logits).astype(np.float32)
                    w_sample = yb * pw + (1.0 - yb)
                    bce = np.maximum(logits, 0.0) - logits * yb + np.log1p(np.exp(-np.abs(logits)))
                    loss = float(np.mean(bce * w_sample))
                    dlogits = ((probs - yb) * w_sample) / (b_n * 3.0)
                    dh = dlogits @ self.w2.T
                    dpre_h = dh * (pre_h > 0.0).astype(np.float32)
                    grads = {
                        "w2": h.T @ dlogits,
                        "b2": np.sum(dlogits, axis=0),
                        "w1": xb.T @ dpre_h,
                        "b1": np.sum(dpre_h, axis=0),
                    }

                ep_loss += loss
                n_batches += 1
                step += 1
                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)

                for name, p_arr in params:
                    g = grads[name]
                    if name.startswith("w") and weight_decay > 0.0:
                        p_arr *= (1.0 - lr_t * float(weight_decay))
                    m_state[name] = beta1 * m_state[name] + (1.0 - beta1) * g
                    v_state[name] = beta2 * v_state[name] + (1.0 - beta2) * (g * g)
                    m_hat = m_state[name] / bc1
                    v_hat = v_state[name] / bc2
                    p_arr -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

            last_loss = ep_loss / max(1, n_batches)

            if X_val is not None and Y_val is not None:
                pv = self.predict_proba(X_val)
                yv = np.asarray(Y_val, dtype=np.float64)
                aucs = [compute_auroc(yv[:, j], pv[:, j]) for j in range(3)]
                finite_aucs = [a for a in aucs if math.isfinite(a)]
                score = float(np.mean(finite_aucs)) if finite_aucs else -last_loss
            else:
                score = -last_loss

            if score > best_score:
                best_score = score
                best_snap = self._snapshot_weights()

        self._restore_weights(best_snap)
        return {
            "epochs": int(epochs),
            "steps": step,
            "final_train_loss": round(float(last_loss), 6),
            "best_selection_score": round(float(best_score), 6),
            "num_parameters": self.num_parameters,
        }

    def fit_torch(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        Y_val: np.ndarray | None = None,
        epochs: int = 120,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 128,
        pos_weight: Iterable[float] | None = None,
        device: str = "cpu",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Optional lazily-imported PyTorch trainer (NEVER imports `torch` unless called)."""
        import torch
        import torch.nn as nn

        X = np.asarray(X_train, dtype=np.float32)
        Y = np.asarray(Y_train, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.hidden_size:
            raise ValueError(f"X_train must have shape (N, {self.hidden_size}), got {X.shape}")
        if Y.ndim != 2 or Y.shape != (X.shape[0], 3):
            raise ValueError(f"Y_train must have shape ({X.shape[0]}, 3), got {Y.shape}")
        n = int(X.shape[0])
        if n == 0:
            raise ValueError("Cannot train on empty dataset")

        torch.manual_seed(int(seed))
        if self.standardize:
            self.feat_mean = np.mean(X, axis=0, dtype=np.float64).astype(np.float32)
            std = np.std(X, axis=0, dtype=np.float64).astype(np.float32)
            self.feat_inv_std = (1.0 / np.maximum(std, 1e-5)).astype(np.float32)
            Xn = (X - self.feat_mean) * self.feat_inv_std
        else:
            self.feat_mean = np.zeros((self.hidden_size,), dtype=np.float32)
            self.feat_inv_std = np.ones((self.hidden_size,), dtype=np.float32)
            Xn = X

        if pos_weight is not None:
            pw_np = np.asarray(list(pos_weight), dtype=np.float32).reshape(3)
        else:
            pos_cnt = np.maximum(np.sum(Y, axis=0), 1.0)
            neg_cnt = np.maximum(float(n) - pos_cnt, 1.0)
            pw_np = np.clip(neg_cnt / pos_cnt, 0.25, 4.0).astype(np.float32).reshape(3)

        dev = torch.device(device)
        if self.arch == "linear":
            net: nn.Module = nn.Linear(self.hidden_size, 3).to(dev)
            with torch.no_grad():
                net.weight.copy_(torch.from_numpy(self.w1.T).to(dev))
                net.bias.copy_(torch.from_numpy(self.b1).to(dev))
        else:
            assert self.w2 is not None and self.b2 is not None
            net = nn.Sequential(
                nn.Linear(self.hidden_size, self.bottleneck),
                nn.ReLU(),
                nn.Linear(self.bottleneck, 3),
            ).to(dev)
            with torch.no_grad():
                l0, l2 = net[0], net[2]
                assert isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)
                l0.weight.copy_(torch.from_numpy(self.w1.T).to(dev))
                l0.bias.copy_(torch.from_numpy(self.b1).to(dev))
                l2.weight.copy_(torch.from_numpy(self.w2.T).to(dev))
                l2.bias.copy_(torch.from_numpy(self.b2).to(dev))

        def _sync_from_net() -> None:
            with torch.no_grad():
                if self.arch == "linear":
                    assert isinstance(net, nn.Linear)
                    self.w1 = net.weight.detach().cpu().numpy().T.astype(np.float32).copy()
                    self.b1 = net.bias.detach().cpu().numpy().astype(np.float32).copy()
                else:
                    assert isinstance(net, nn.Sequential)
                    l0_s, l2_s = net[0], net[2]
                    assert isinstance(l0_s, nn.Linear) and isinstance(l2_s, nn.Linear)
                    self.w1 = l0_s.weight.detach().cpu().numpy().T.astype(np.float32).copy()
                    self.b1 = l0_s.bias.detach().cpu().numpy().astype(np.float32).copy()
                    self.w2 = l2_s.weight.detach().cpu().numpy().T.astype(np.float32).copy()
                    self.b2 = l2_s.bias.detach().cpu().numpy().astype(np.float32).copy()

        opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pw_np).to(dev))
        xt = torch.from_numpy(Xn).to(dev)
        yt = torch.from_numpy(Y).to(dev)
        bs = max(1, min(int(batch_size), n))
        best_score = -float("inf")
        best_snap = self._snapshot_weights()
        last_loss = 0.0
        n_epochs = max(0, int(epochs))

        for ep in range(n_epochs):
            lr_t = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, n_epochs))))
            for pg in opt.param_groups:
                pg["lr"] = lr_t
            perm = torch.randperm(n, device=dev)
            ep_loss = 0.0
            n_batches = 0
            for s in range(0, n, bs):
                idx = perm[s : s + bs]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                n_batches += 1
            last_loss = ep_loss / max(1, n_batches)

            _sync_from_net()
            if X_val is not None and Y_val is not None:
                pv = self.predict_proba(X_val)
                yv = np.asarray(Y_val, dtype=np.float64)
                aucs = [compute_auroc(yv[:, j], pv[:, j]) for j in range(3)]
                finite_aucs = [a for a in aucs if math.isfinite(a)]
                score = float(np.mean(finite_aucs)) if finite_aucs else -last_loss
            else:
                score = -last_loss
            if score > best_score:
                best_score = score
                best_snap = self._snapshot_weights()

        self._restore_weights(best_snap)
        val_auroc = float("nan")
        if X_val is not None and Y_val is not None:
            pv = self.predict_proba(X_val)
            yv = np.asarray(Y_val, dtype=np.float64)
            aucs = [compute_auroc(yv[:, j], pv[:, j]) for j in range(3)]
            finite = [a for a in aucs if math.isfinite(a)]
            val_auroc = float(np.mean(finite)) if finite else float("nan")
        return {
            "epochs": n_epochs,
            "final_train_loss": round(last_loss, 6),
            "val_mean_auroc": round(val_auroc, 6) if math.isfinite(val_auroc) else None,
            "num_parameters": self.num_parameters,
        }

    def save(
        self,
        npz_path: str | Path,
        *,
        json_path: str | Path | None = None,
        compress: bool = True,
        fp16_weights: bool = False,
    ) -> dict[str, Any]:
        """Serialize probe weights (`.npz`) + metadata (`.json`), enforcing `< 2 MiB` total size."""
        p_npz = Path(npz_path)
        if p_npz.suffix != ".npz":
            p_npz = p_npz.with_suffix(".npz")
        p_json = Path(json_path) if json_path is not None else p_npz.with_suffix(".json")
        p_npz.parent.mkdir(parents=True, exist_ok=True)
        p_json.parent.mkdir(parents=True, exist_ok=True)

        w_dtype = np.float16 if fp16_weights else np.float32
        arrays: dict[str, np.ndarray] = {
            "w1": self.w1.astype(w_dtype),
            "b1": self.b1.astype(np.float32),
            "feat_mean": self.feat_mean.astype(np.float32),
            "feat_inv_std": self.feat_inv_std.astype(np.float32),
        }
        if self.arch == "mlp":
            assert self.w2 is not None and self.b2 is not None
            arrays["w2"] = self.w2.astype(w_dtype)
            arrays["b2"] = self.b2.astype(np.float32)

        if compress:
            np.savez_compressed(p_npz, **arrays)
        else:
            np.savez(p_npz, **arrays)

        weights_rel = os.path.relpath(p_npz.resolve(), p_json.resolve().parent)
        meta = {
            "schema": HOP_PROBE_SCHEMA,
            "arch": self.arch,
            "hidden_size": self.hidden_size,
            "bottleneck": self.bottleneck,
            "standardize": self.standardize,
            "layer_offset": self.layer_offset,
            "model_id": self.model_id,
            "head_names": list(HEAD_NAMES),
            "weight_dtype": "float16" if fp16_weights else "float32",
            "num_parameters": self.num_parameters,
            "policy": self.policy.to_dict(),
            "weights_file": weights_rel,
        }
        p_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        npz_bytes = int(p_npz.stat().st_size)
        json_bytes = int(p_json.stat().st_size)
        total_bytes = npz_bytes + json_bytes
        if total_bytes >= MAX_PROBE_SERIALIZED_BYTES:
            p_npz.unlink(missing_ok=True)
            p_json.unlink(missing_ok=True)
            raise ValueError(
                f"Serialized probe exceeds 2 MiB ceiling: {total_bytes:,} bytes >= "
                f"{MAX_PROBE_SERIALIZED_BYTES:,} bytes ({p_npz})"
            )
        return {
            "npz_path": str(p_npz),
            "json_path": str(p_json),
            "npz_bytes": npz_bytes,
            "json_bytes": json_bytes,
            "total_bytes": total_bytes,
            "total_mib": round(total_bytes / (1024.0 * 1024.0), 4),
        }

    @classmethod
    def load(cls, npz_or_json_path: str | Path) -> "ReadOnlyHopProbe":
        """Load a serialized probe from `.npz` or `.json` path."""
        p = Path(npz_or_json_path)
        if p.suffix == ".json":
            p_json = p
            meta = json.loads(p_json.read_text(encoding="utf-8"))
            p_npz = (p_json.parent / str(meta.get("weights_file", p_json.with_suffix(".npz").name))).resolve()
        else:
            p_npz = p if p.suffix == ".npz" else p.with_suffix(".npz")
            p_json = p_npz.with_suffix(".json")
            meta = json.loads(p_json.read_text(encoding="utf-8"))

        if meta.get("schema") != HOP_PROBE_SCHEMA:
            raise ValueError(f"Unexpected probe schema: {meta.get('schema')!r}")

        pol_d = meta.get("policy") or {}
        policy = RoutingPolicy(**{k: float(v) for k, v in pol_d.items()})
        probe = cls(
            hidden_size=int(meta["hidden_size"]),
            bottleneck=int(meta.get("bottleneck", 0)),
            arch=str(meta["arch"]),
            standardize=bool(meta.get("standardize", True)),
            layer_offset=int(meta.get("layer_offset", -1)),
            model_id=str(meta.get("model_id", "")),
            policy=policy,
        )
        with np.load(p_npz) as data:
            w1 = np.asarray(data["w1"], dtype=np.float32).copy()
            b1 = np.asarray(data["b1"], dtype=np.float32).copy()
            feat_mean = np.asarray(data["feat_mean"], dtype=np.float32).copy()
            feat_inv_std = np.asarray(data["feat_inv_std"], dtype=np.float32).copy()
            if w1.shape != probe.w1.shape or b1.shape != probe.b1.shape:
                raise ValueError(
                    f"Loaded w1/b1 shape mismatch: got {w1.shape}/{b1.shape}, "
                    f"expected {probe.w1.shape}/{probe.b1.shape}"
                )
            if feat_mean.shape != probe.feat_mean.shape or feat_inv_std.shape != probe.feat_inv_std.shape:
                raise ValueError(
                    f"Loaded standardization shape mismatch: got {feat_mean.shape}/{feat_inv_std.shape}, "
                    f"expected {probe.feat_mean.shape}/{probe.feat_inv_std.shape}"
                )
            probe.w1 = w1
            probe.b1 = b1
            probe.feat_mean = feat_mean
            probe.feat_inv_std = feat_inv_std
            if probe.arch == "mlp":
                assert probe.w2 is not None and probe.b2 is not None
                w2 = np.asarray(data["w2"], dtype=np.float32).copy()
                b2 = np.asarray(data["b2"], dtype=np.float32).copy()
                if w2.shape != probe.w2.shape or b2.shape != probe.b2.shape:
                    raise ValueError(
                        f"Loaded w2/b2 shape mismatch: got {w2.shape}/{b2.shape}, "
                        f"expected {probe.w2.shape}/{probe.b2.shape}"
                    )
                probe.w2 = w2
                probe.b2 = b2
        return probe


# ---------------------------------------------------------------------------
# 4. Evaluation Harness & Read-Only PyTorch Forward Hook Helper (Lazy Torch)
# ---------------------------------------------------------------------------
def evaluate_hop_probe(
    probe: ReadOnlyHopProbe,
    X: np.ndarray,
    Y: np.ndarray,
    *,
    policy: RoutingPolicy | None = None,
    n_bins: int = 10,
    target_auroc: float = 0.82,
    bench_latency_iters: int = 200,
) -> dict[str, Any]:
    """Evaluate 3-head probe returning per-head AUROC, ECE, routing decisions, and CPU latency."""
    X_arr = np.asarray(X, dtype=np.float32)
    Y_arr = np.asarray(Y, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != probe.hidden_size:
        raise ValueError(f"X must have shape (N, {probe.hidden_size}), got {X_arr.shape}")
    if Y_arr.ndim != 2 or Y_arr.shape != (X_arr.shape[0], 3):
        raise ValueError(f"Y must have shape ({X_arr.shape[0]}, 3), got {Y_arr.shape}")

    pol = policy or probe.policy
    probs = probe.predict_proba(X_arr)

    per_head: dict[str, dict[str, float | None]] = {}
    aucs: list[float] = []
    for j, name in enumerate(HEAD_NAMES):
        yj = Y_arr[:, j]
        pj = probs[:, j].astype(np.float64)
        auc = compute_auroc(yj, pj)
        ece = compute_ece(yj, pj, n_bins=n_bins)
        brier = float(np.mean((pj - yj) ** 2)) if len(yj) > 0 else float("nan")
        if math.isfinite(auc):
            aucs.append(auc)
        per_head[name] = {
            "auroc": round(auc, 6) if math.isfinite(auc) else None,
            "ece": round(ece, 6) if math.isfinite(ece) else None,
            "brier": round(brier, 6) if math.isfinite(brier) else None,
            "pos_rate": round(float(np.mean(yj)), 6) if len(yj) > 0 else None,
            "mean_pred": round(float(np.mean(pj)), 6) if len(pj) > 0 else None,
        }

    decisions = [route_decision(float(r[0]), float(r[1]), float(r[2]), policy=pol) for r in probs]
    counts = {"answer": 0, "hop": 0, "escalate": 0}
    correct_route = 0
    for dec, y_row in zip(decisions, Y_arr):
        counts[dec] += 1
        if dec == ground_truth_action(y_row[0], y_row[1], y_row[2]):
            correct_route += 1

    # Measure single-sample CPU inference latency (guaranteed read-only)
    sample = np.array(X_arr[0], dtype=np.float32, copy=True) if X_arr.shape[0] > 0 else np.zeros((probe.hidden_size,), dtype=np.float32)
    sample.setflags(write=False)
    # Warmup
    for _ in range(10):
        _ = probe.predict_dict(sample, policy=pol)
    iters = max(10, int(bench_latency_iters))
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = probe.predict_dict(sample, policy=pol)
    mean_latency_ms = ((time.perf_counter() - t0) * 1000.0) / float(iters)

    mean_auroc = float(np.mean(aucs)) if aucs else float("nan")
    min_auroc = float(np.min(aucs)) if aucs else float("nan")
    return {
        "n_samples": int(X_arr.shape[0]),
        "per_head": per_head,
        "mean_auroc": round(mean_auroc, 6) if math.isfinite(mean_auroc) else None,
        "min_auroc": round(min_auroc, 6) if math.isfinite(min_auroc) else None,
        "target_auroc": float(target_auroc),
        "meets_target_auroc": bool(math.isfinite(min_auroc) and min_auroc >= float(target_auroc)),
        "routing_policy": pol.to_dict(),
        "routing_counts": counts,
        "routing_accuracy": round(correct_route / max(1, len(decisions)), 6),
        "routing_decisions": decisions,
        "cpu_latency_ms": round(mean_latency_ms, 5),
    }


def resolve_probe_hook_module(model: Any, *, layer_offset: int = -1) -> Any:
    """Resolve the target text-model norm or decoder layer module for read-only probing.

    Handles Gemma-4 multimodal (`model.model.language_model`), causal LM (`model.model`),
    and plain backbone wrappers without importing `torch`.
    """
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        tm = model.model.language_model
    elif hasattr(model, "language_model"):
        tm = model.language_model
    elif hasattr(model, "model") and (hasattr(model.model, "layers") or hasattr(model.model, "norm")):
        tm = model.model
    else:
        tm = model

    off = int(layer_offset)
    layers = getattr(tm, "layers", None)
    if off == -1:
        if hasattr(tm, "norm") and getattr(tm, "norm") is not None:
            return tm.norm
        if layers is not None and len(layers) > 0:
            return layers[-1]
        return tm

    if layers is not None and len(layers) > 0:
        # In HF `hidden_states`, index -1 is final post-norm, -2 is penultimate decoder layer output
        # (which is `layers[-2]` when `norm` follows `layers[-1]`, or `layers[off]` if indexing layers directly).
        idx = off if off >= 0 else max(0, len(layers) + off)
        idx = min(idx, len(layers) - 1)
        return layers[idx]
    return getattr(tm, "norm", tm)


def attach_readonly_torch_hook(
    module: Any,
    probe: ReadOnlyHopProbe,
    sink: list[dict[str, Any]],
    *,
    policy: RoutingPolicy | None = None,
) -> Any:
    """Attach a strictly read-only forward hook to a PyTorch module (lazily imports `torch`).

    Supports raw `torch.Tensor`, `(tensor, ...)` layer tuples, and HF `ModelOutput` objects
    exposing `.last_hidden_state`. Clones & detaches the last-token hidden vector to CPU
    NumPy, evaluates `probe`, appends the prediction dict to `sink`, and returns `None` so
    the module's output tensor is NEVER modified (`0.0` logit/weight drift).
    """
    import torch

    def _hook(_mod: Any, _inp: Any, output: Any) -> None:
        tensor: Any = None
        if isinstance(output, torch.Tensor):
            tensor = output
        elif hasattr(output, "last_hidden_state") and isinstance(output.last_hidden_state, torch.Tensor):
            tensor = output.last_hidden_state
        elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
            tensor = output[0]

        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            vec = tensor.detach()
            if vec.ndim == 3:
                vec = vec[0, -1, :]
            elif vec.ndim == 2:
                vec = vec[-1, :]
            h_np = vec.to(device="cpu", dtype=torch.float32).numpy().copy()
            h_np.setflags(write=False)
            sink.append(probe.predict_dict(h_np, policy=policy))
        return None

    return module.register_forward_hook(_hook)


# v0.6.0 System-1 canonical alias for the read-only L-8 WSM 3-head hop probe
WSMHopProbe = ReadOnlyHopProbe

__all__ = [
    "HEAD_NAMES",
    "HOP_PROBE_SCHEMA",
    "MAX_PROBE_SERIALIZED_BYTES",
    "ReadOnlyHopProbe",
    "RoutingPolicy",
    "WSMHopProbe",
    "attach_readonly_torch_hook",
    "compute_auroc",
    "compute_ece",
    "evaluate_hop_probe",
    "ground_truth_action",
    "resolve_probe_hook_module",
    "route_decision",
]
