"""KVH-039 Closed-Form Pre-RoPE Ridge-KV Bridge & KVH-045 Functional Cache Divergence Gate.

Zero-PyTorch CPU default:
    Top-level imports use Python standard library + NumPy ONLY. All `torch` / `transformers`
    helpers are lazily imported strictly inside GPU/PyTorch helper methods so `import kvhawk`
    and `import kvhawk.ridge_kv_bridge` remain 100% Zero-PyTorch pure.

Core components:
1. `RidgeKVBridge` (`KVH-039`):
   - Closed-form gradient-free per-layer, per-KV-head linear ridge projection with bias
     mapping Pre-RoPE `(K_src, V_src)` from Checkpoint A to `(K_dst, V_dst)` of Checkpoint B:
         W_h = (X_c^T X_c + lambda * I)^{-1} X_c^T Y_c,   b_h = y_mean - x_mean @ W_h
   - Cross-validates `lambda in {1e-3, 1e-2, 1e-1, 1.0, 10.0}` on a held-out validation slice.
   - Supports both pure-NumPy FP64 solve and lazy PyTorch CUDA FP64/FP32 solve, as well as
     both same-dim (`D_src == D_dst`, e.g. Gemma-4-E2B PT <-> IT) and cross-dim / cross-head
     (`D_src != D_dst`, e.g. `D=256 -> D=512`, or `H_kv_src != H_kv_dst`) mappings.
   - Compact `.npz` + `.json` serialization with exact byte-size accounting and SHA-256 verification.

2. `evaluate_functional_cache_divergence` (`KVH-045`):
   - Exposes the Functional Cache Divergence (FCD) trap where naive cross-checkpoint KV reuse
     maintains plausible general continuation agreement while silently rotting exact needle recall.
   - Evaluates BOTH first-token continuation agreement/KL AND held-out multi-needle exact
     retrieval accuracy + needle-token logit KL across varied depths (`>= 16` probes recommended).
   - Emits an explicit deployment gate verdict: `"SAFE_TRANSFER"` or `"BLOCKED_FCD_ROT"`.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

RIDGE_KV_BRIDGE_SCHEMA = "kvhawk.ridge_kv_bridge/v1"
FCD_GATE_SCHEMA = "kvhawk.fcd_gate/v1"
DEFAULT_LAMBDA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
GATE_SAFE_TRANSFER = "SAFE_TRANSFER"
GATE_BLOCKED_FCD_ROT = "BLOCKED_FCD_ROT"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_lambda_grid(lambda_grid: Sequence[float]) -> tuple[float, ...]:
    vals = tuple(float(lam) for lam in lambda_grid)
    if not vals:
        raise ValueError("lambda_grid must be non-empty.")
    for lam in vals:
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError(f"All ridge lambdas must be finite positive floats, got {lam!r}")
    return vals


def compute_mean_cosine_numpy(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    """Compute mean row-wise cosine similarity between `(N, D)` arrays in FP64."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred={p.shape} vs target={t.shape}")
    if p.size == 0:
        return 0.0
    p2 = p.reshape(-1, p.shape[-1])
    t2 = t.reshape(-1, t.shape[-1])
    p_norm = np.linalg.norm(p2, axis=-1)
    t_norm = np.linalg.norm(t2, axis=-1)
    denom = np.maximum(p_norm * t_norm, eps)
    dots = np.sum(p2 * t2, axis=-1)
    return float(np.mean(dots / denom))


def compute_r2_numpy(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    """Compute multivariate coefficient of determination R^2 in FP64."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1, pred.shape[-1])
    t = np.asarray(target, dtype=np.float64).reshape(-1, target.shape[-1])
    if p.size == 0:
        return 0.0
    ss_res = float(np.sum((t - p) ** 2))
    t_mean = np.mean(t, axis=0, keepdims=True)
    ss_tot = float(np.sum((t - t_mean) ** 2))
    if ss_tot <= eps:
        return 1.0 if ss_res <= eps else 0.0
    return float(1.0 - ss_res / ss_tot)


@dataclass
class RidgeSolveResult:
    """Output of a single `(layer, stream, head)` closed-form ridge CV solve."""

    weight: np.ndarray  # (D_src, D_dst)
    bias: np.ndarray  # (D_dst,)
    best_lambda: float
    val_mse: float
    val_cosine: float
    val_r2: float
    n_train_tokens: int
    n_val_tokens: int
    lambda_cv_table: dict[str, dict[str, float]] = field(default_factory=dict)


def solve_ridge_from_gram_numpy(
    gram_xx: np.ndarray,
    cross_xy: np.ndarray,
    x_mean: np.ndarray,
    y_mean: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_train_tokens: int,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    fit_intercept: bool = True,
    anchor_to_identity: bool = False,
) -> RidgeSolveResult:
    """Closed-form FP64 ridge solve from centered Gram `(Xc^T Xc, Xc^T Yc)` with CV over `lambda_grid`.

    When `anchor_to_identity=True` and `d_src == d_dst`, `cross_xy` and `y_mean` correspond to the
    residual target `Y - X`, while `y_val` is the FULL target `Y`; `W = I + ΔW` is formed in FP64
    prior to validation evaluation so `val_mse`, `val_cosine`, `val_r2`, and `lambda_cv_table`
    match `solve_ridge_with_cv_torch` identically.
    """
    lambdas = _validate_lambda_grid(lambda_grid)
    g = np.asarray(gram_xx, dtype=np.float64)
    c = np.asarray(cross_xy, dtype=np.float64)
    xm = np.asarray(x_mean, dtype=np.float64).reshape(-1)
    ym = np.asarray(y_mean, dtype=np.float64).reshape(-1)
    xv = np.asarray(x_val, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64)

    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"gram_xx must be square 2D, got {g.shape}")
    d_src = g.shape[0]
    if c.ndim != 2 or c.shape[0] != d_src:
        raise ValueError(f"cross_xy shape {c.shape} incompatible with d_src={d_src}")
    d_dst = c.shape[1]
    if xv.ndim != 2 or xv.shape[1] != d_src:
        raise ValueError(f"x_val must have shape (N_val, {d_src}), got {xv.shape}")
    if yv.ndim != 2 or yv.shape[1] != d_dst or yv.shape[0] != xv.shape[0]:
        raise ValueError(f"y_val must have shape ({xv.shape[0]}, {d_dst}), got {yv.shape}")
    if xv.shape[0] == 0:
        raise ValueError("Validation slice must contain at least 1 token.")
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(c)) and np.all(np.isfinite(xv)) and np.all(np.isfinite(yv))):
        raise ValueError("Non-finite values detected in ridge calibration tensors.")

    use_id = bool(anchor_to_identity and d_src == d_dst)
    eye = np.eye(d_src, dtype=np.float64)
    best_w: np.ndarray | None = None
    best_b: np.ndarray | None = None
    best_lam = lambdas[0]
    best_mse = float("inf")
    best_cos = -float("inf")
    best_r2 = -float("inf")
    cv_table: dict[str, dict[str, float]] = {}

    for lam in lambdas:
        a = g + lam * eye
        try:
            w_delta = np.linalg.solve(a, c)
        except np.linalg.LinAlgError:
            w_delta = np.linalg.lstsq(a, c, rcond=None)[0]
        b = (ym - xm @ w_delta) if fit_intercept else np.zeros((d_dst,), dtype=np.float64)
        w = (w_delta + eye) if use_id else w_delta
        pred = xv @ w + b[None, :]
        mse = float(np.mean((pred - yv) ** 2))
        cos = compute_mean_cosine_numpy(pred, yv)
        r2 = compute_r2_numpy(pred, yv)
        cv_table[f"{lam:g}"] = {"val_mse": mse, "val_cosine": cos, "val_r2": r2}
        if mse < best_mse - 1e-15 or (abs(mse - best_mse) <= 1e-15 and cos > best_cos):
            best_mse = mse
            best_cos = cos
            best_r2 = r2
            best_lam = lam
            best_w = w
            best_b = b

    assert best_w is not None and best_b is not None
    return RidgeSolveResult(
        weight=best_w.astype(np.float32),
        bias=best_b.astype(np.float32),
        best_lambda=float(best_lam),
        val_mse=float(best_mse),
        val_cosine=float(best_cos),
        val_r2=float(best_r2),
        n_train_tokens=int(n_train_tokens),
        n_val_tokens=int(xv.shape[0]),
        lambda_cv_table=cv_table,
    )


def solve_ridge_with_cv_numpy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    fit_intercept: bool = True,
    anchor_to_identity: bool = False,
    normalize_by_n: bool = False,
) -> RidgeSolveResult:
    """Closed-form pure-NumPy FP64 ridge regression with unpenalized bias and CV over `lambda_grid`.

    When `anchor_to_identity=True` and `D_src == D_dst`, regularizes `||W - I||_F^2` instead of
    `||W||_F^2` by solving the exact residual ridge problem on `Y_res = Y - X` and returning
    `W = I + ΔW`. When `normalize_by_n=True`, solves `((1/N) Xc^T Xc + λ I) W = (1/N) Xc^T Yc`
    so `λ in {1e-3..10.0}` is invariant to calibration token count `N`.
    """
    xt = np.asarray(x_train, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64)
    xv = np.asarray(x_val, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64)
    if xt.ndim != 2 or yt.ndim != 2 or xt.shape[0] != yt.shape[0]:
        raise ValueError(f"Expected 2D aligned arrays, got x_train={xt.shape}, y_train={yt.shape}")
    if xt.shape[0] == 0:
        raise ValueError("x_train must contain at least 1 token.")
    if not (np.all(np.isfinite(xt)) and np.all(np.isfinite(yt))):
        raise ValueError("Non-finite values in x_train or y_train.")

    use_id = bool(anchor_to_identity and xt.shape[1] == yt.shape[1])
    yt_eff = (yt - xt) if use_id else yt

    if fit_intercept:
        xm = np.mean(xt, axis=0)
        ym = np.mean(yt_eff, axis=0)
        xc = xt - xm[None, :]
        yc = yt_eff - ym[None, :]
    else:
        xm = np.zeros((xt.shape[1],), dtype=np.float64)
        ym = np.zeros((yt_eff.shape[1],), dtype=np.float64)
        xc = xt
        yc = yt_eff

    inv_n = (1.0 / float(xt.shape[0])) if normalize_by_n else 1.0
    gram = (xc.T @ xc) * inv_n
    cross = (xc.T @ yc) * inv_n
    return solve_ridge_from_gram_numpy(
        gram,
        cross,
        xm,
        ym,
        xv,
        yv,
        n_train_tokens=xt.shape[0],
        lambda_grid=lambda_grid,
        fit_intercept=fit_intercept,
        anchor_to_identity=use_id,
    )


def solve_ridge_with_cv_torch(
    x_train: Any,
    y_train: Any,
    x_val: Any,
    y_val: Any,
    *,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    fit_intercept: bool = True,
    anchor_to_identity: bool = False,
    normalize_by_n: bool = False,
    use_fp64: bool = True,
    device: Any | None = None,
) -> RidgeSolveResult:
    """Closed-form PyTorch (CUDA or CPU) FP64/FP32 ridge solve with CV over `lambda_grid`."""
    import torch

    lambdas = _validate_lambda_grid(lambda_grid)
    solve_dtype = torch.float64 if use_fp64 else torch.float32
    dev = (
        torch.device(device)
        if device is not None
        else (x_train.device if isinstance(x_train, torch.Tensor) else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    )

    xt = torch.as_tensor(x_train, dtype=solve_dtype, device=dev)
    yt = torch.as_tensor(y_train, dtype=solve_dtype, device=dev)
    xv = torch.as_tensor(x_val, dtype=solve_dtype, device=dev)
    yv = torch.as_tensor(y_val, dtype=solve_dtype, device=dev)

    if xt.ndim != 2 or yt.ndim != 2 or xt.shape[0] != yt.shape[0]:
        raise ValueError(f"Expected aligned 2D tensors, got xt={tuple(xt.shape)}, yt={tuple(yt.shape)}")
    if xt.shape[0] == 0 or xv.shape[0] == 0:
        raise ValueError("Both train and val slices must be non-empty.")
    if not (torch.isfinite(xt).all() and torch.isfinite(yt).all() and torch.isfinite(xv).all() and torch.isfinite(yv).all()):
        raise ValueError("Non-finite values detected in ridge calibration tensors.")

    d_src = int(xt.shape[1])
    d_dst = int(yt.shape[1])
    use_id = bool(anchor_to_identity and d_src == d_dst)
    yt_eff = (yt - xt) if use_id else yt

    if fit_intercept:
        xm = xt.mean(dim=0)
        ym = yt_eff.mean(dim=0)
        xc = xt - xm.unsqueeze(0)
        yc = yt_eff - ym.unsqueeze(0)
    else:
        xm = torch.zeros((d_src,), dtype=solve_dtype, device=dev)
        ym = torch.zeros((d_dst,), dtype=solve_dtype, device=dev)
        xc = xt
        yc = yt_eff

    inv_n = (1.0 / float(xt.shape[0])) if normalize_by_n else 1.0
    gram = (xc.T @ xc) * inv_n
    cross = (xc.T @ yc) * inv_n
    eye = torch.eye(d_src, dtype=solve_dtype, device=dev)

    yv_mean = yv.mean(dim=0, keepdim=True)
    ss_tot = float(((yv - yv_mean) ** 2).sum().item())

    best_w = None
    best_b = None
    best_lam = lambdas[0]
    best_mse = float("inf")
    best_cos = -float("inf")
    best_r2 = -float("inf")
    cv_table: dict[str, dict[str, float]] = {}

    for lam in lambdas:
        a = gram + float(lam) * eye
        w_delta = torch.linalg.solve(a, cross)
        b = (ym - xm @ w_delta) if fit_intercept else torch.zeros((d_dst,), dtype=solve_dtype, device=dev)
        w = (w_delta + eye) if use_id else w_delta
        pred = xv @ w + b.unsqueeze(0)
        diff = pred - yv
        mse = float((diff * diff).mean().item())
        p_norm = torch.linalg.norm(pred, dim=-1)
        t_norm = torch.linalg.norm(yv, dim=-1)
        cos = float(((pred * yv).sum(dim=-1) / (p_norm * t_norm).clamp(min=1e-12)).mean().item())
        ss_res = float((diff * diff).sum().item())
        r2 = (1.0 if ss_res <= 1e-12 else 0.0) if ss_tot <= 1e-12 else float(1.0 - ss_res / ss_tot)
        cv_table[f"{lam:g}"] = {"val_mse": mse, "val_cosine": cos, "val_r2": r2}
        if mse < best_mse - 1e-15 or (abs(mse - best_mse) <= 1e-15 and cos > best_cos):
            best_mse = mse
            best_cos = cos
            best_r2 = r2
            best_lam = lam
            best_w = w
            best_b = b

    assert best_w is not None and best_b is not None
    return RidgeSolveResult(
        weight=best_w.detach().cpu().numpy().astype(np.float32),
        bias=best_b.detach().cpu().numpy().astype(np.float32),
        best_lambda=float(best_lam),
        val_mse=float(best_mse),
        val_cosine=float(best_cos),
        val_r2=float(best_r2),
        n_train_tokens=int(xt.shape[0]),
        n_val_tokens=int(xv.shape[0]),
        lambda_cv_table=cv_table,
    )


class RidgeNormalEquationAccumulator:
    """Streaming FP64 sufficient-statistics accumulator `(X^T X, X^T Y, sum X, sum Y, N)`."""

    def __init__(self, d_src: int, d_dst: int) -> None:
        if d_src <= 0 or d_dst <= 0:
            raise ValueError(f"Dimensions must be positive, got d_src={d_src}, d_dst={d_dst}")
        self.d_src = int(d_src)
        self.d_dst = int(d_dst)
        self.n_tokens: int = 0
        self.sum_x = np.zeros((self.d_src,), dtype=np.float64)
        self.sum_y = np.zeros((self.d_dst,), dtype=np.float64)
        self.xx = np.zeros((self.d_src, self.d_src), dtype=np.float64)
        self.xy = np.zeros((self.d_src, self.d_dst), dtype=np.float64)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        if xa.ndim != 2 or ya.ndim != 2 or xa.shape[0] != ya.shape[0]:
            raise ValueError(f"Expected aligned 2D chunks, got x={xa.shape}, y={ya.shape}")
        if xa.shape[1] != self.d_src or ya.shape[1] != self.d_dst:
            raise ValueError(
                f"Dimension mismatch: expected ({self.d_src}, {self.d_dst}), got ({xa.shape[1]}, {ya.shape[1]})"
            )
        if xa.shape[0] == 0:
            return
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
            raise ValueError("Non-finite values passed to RidgeNormalEquationAccumulator.update.")
        self.n_tokens += int(xa.shape[0])
        self.sum_x += np.sum(xa, axis=0)
        self.sum_y += np.sum(ya, axis=0)
        self.xx += xa.T @ xa
        self.xy += xa.T @ ya

    def finalize_centered(
        self,
        *,
        fit_intercept: bool = True,
        normalize_by_n: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.n_tokens == 0:
            raise ValueError("Cannot finalize empty RidgeNormalEquationAccumulator.")
        n = float(self.n_tokens)
        inv_n = (1.0 / n) if normalize_by_n else 1.0
        if not fit_intercept:
            return (
                self.xx.copy() * inv_n,
                self.xy.copy() * inv_n,
                np.zeros((self.d_src,), dtype=np.float64),
                np.zeros((self.d_dst,), dtype=np.float64),
            )
        xm = self.sum_x / n
        ym = self.sum_y / n
        gram = self.xx - n * np.outer(xm, xm)
        # Symmetrize numerical rounding drift
        gram = 0.5 * (gram + gram.T)
        cross = self.xy - n * np.outer(xm, ym)
        return gram * inv_n, cross * inv_n, xm, ym


@dataclass
class LayerHeadRidgeMap:
    """Single fitted `(layer_idx, stream, dst_head_idx)` affine Pre-RoPE map."""

    layer_idx: int
    stream: str  # "k" or "v"
    head_idx: int
    src_head_idx: int
    weight: np.ndarray  # (D_src, D_dst)
    bias: np.ndarray  # (D_dst,)
    best_lambda: float
    val_mse: float
    val_cosine: float
    val_r2: float
    n_train_tokens: int
    n_val_tokens: int

    def __post_init__(self) -> None:
        if self.stream not in ("k", "v"):
            raise ValueError(f"stream must be 'k' or 'v', got {self.stream!r}")
        self.weight = np.asarray(self.weight)
        self.bias = np.asarray(self.bias)
        if self.weight.ndim != 2:
            raise ValueError(f"weight must be 2D, got {self.weight.shape}")
        if self.bias.ndim != 1 or self.bias.shape[0] != self.weight.shape[1]:
            raise ValueError(f"bias shape {self.bias.shape} incompatible with weight {self.weight.shape}")

    @property
    def d_src(self) -> int:
        return int(self.weight.shape[0])

    @property
    def d_dst(self) -> int:
        return int(self.weight.shape[1])

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "stream": str(self.stream),
            "head_idx": int(self.head_idx),
            "src_head_idx": int(self.src_head_idx),
            "d_src": self.d_src,
            "d_dst": self.d_dst,
            "best_lambda": float(self.best_lambda),
            "val_mse": float(self.val_mse),
            "val_cosine": float(self.val_cosine),
            "val_r2": float(self.val_r2),
            "n_train_tokens": int(self.n_train_tokens),
            "n_val_tokens": int(self.n_val_tokens),
        }


@dataclass
class RidgeBridgeConfig:
    """Configuration for `RidgeKVBridge` calibration and serialization."""

    src_model_id: str = "checkpoint_a"
    dst_model_id: str = "checkpoint_b"
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    val_fraction: float = 0.20
    fit_intercept: bool = True
    anchor_to_identity: bool = True  # For D_src==D_dst: shrinks unseen subspaces toward I instead of 0
    normalize_by_n: bool = True  # Sample-covariance ridge ((1/N) X^T X + λ I) so λ is N-invariant
    storage_dtype: str = "float16"  # "float16" or "float32"
    solve_backend: str = "numpy_fp64"  # "numpy_fp64", "torch_fp64", "torch_fp32"

    def __post_init__(self) -> None:
        self.lambda_grid = _validate_lambda_grid(self.lambda_grid)
        if not (0.0 < float(self.val_fraction) < 0.9):
            raise ValueError(f"val_fraction must be in (0, 0.9), got {self.val_fraction}")
        if self.storage_dtype not in ("float16", "float32"):
            raise ValueError(f"storage_dtype must be 'float16' or 'float32', got {self.storage_dtype!r}")
        if self.solve_backend not in ("numpy_fp64", "torch_fp64", "torch_fp32"):
            raise ValueError(f"Unsupported solve_backend: {self.solve_backend!r}")


def _normalize_kv_to_n_h_d(arr: np.ndarray, name: str) -> np.ndarray:
    """Normalize `(N, H, D)`, `(B, H, T, D)`, or `(N, D)` KV array to `(N, H, D)`."""
    a = np.asarray(arr)
    if a.ndim == 2:
        return a[:, None, :]
    if a.ndim == 3:
        return a
    if a.ndim == 4:
        # (B, H, T, D) -> (B*T, H, D)
        b, h, t, d = a.shape
        return np.transpose(a, (0, 2, 1, 3)).reshape(b * t, h, d)
    raise ValueError(f"{name} must be 2D, 3D (N, H, D), or 4D (B, H, T, D), got shape {a.shape}")


class RidgeKVBridge:
    """Closed-form gradient-free Pre-RoPE Ridge-KV checkpoint portability bridge (`KVH-039`)."""

    def __init__(
        self,
        config: RidgeBridgeConfig | None = None,
        maps: Mapping[tuple[int, str, int], LayerHeadRidgeMap] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = config or RidgeBridgeConfig()
        self.maps: dict[tuple[int, str, int], LayerHeadRidgeMap] = dict(maps or {})
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._torch_cache: dict[tuple[int, str, int, str, str], tuple[Any, Any]] = {}

    @property
    def layer_indices(self) -> list[int]:
        return sorted({li for (li, _, _) in self.maps.keys()})

    def dst_heads_for(self, layer_idx: int, stream: str) -> list[int]:
        return sorted(h for (li, st, h) in self.maps.keys() if li == int(layer_idx) and st == stream)

    def total_parameters(self) -> int:
        return sum(int(m.weight.size + m.bias.size) for m in self.maps.values())

    @classmethod
    def fit(
        cls,
        src_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
        dst_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
        *,
        config: RidgeBridgeConfig | None = None,
        layer_mapping: Mapping[int, int] | None = None,
        device: Any | None = None,
    ) -> RidgeKVBridge:
        """Fit closed-form per-layer, per-KV-head Pre-RoPE ridge maps from paired calibration caches.

        Parameters
        ----------
        src_kv:
            Mapping `src_layer_idx -> (K_pre_src, V_src)` where each array is `(N, H_src, D_src)` or `(B, H_src, T, D_src)`.
        dst_kv:
            Mapping `dst_layer_idx -> (K_pre_dst, V_dst)` with the same token count `N`.
        layer_mapping:
            Optional mapping `dst_layer_idx -> src_layer_idx` for cross-depth architectures.
            Defaults to identity `dst_layer_idx -> dst_layer_idx`.
        """
        cfg = config or RidgeBridgeConfig()
        t0 = time.perf_counter()
        maps: dict[tuple[int, str, int], LayerHeadRidgeMap] = {}
        dst_layers = sorted(dst_kv.keys())
        if not dst_layers:
            raise ValueError("dst_kv must contain at least one layer.")

        for dst_li in dst_layers:
            src_li = int(layer_mapping[dst_li]) if layer_mapping is not None else int(dst_li)
            if src_li not in src_kv:
                raise KeyError(f"Source layer {src_li} (mapped to dst layer {dst_li}) missing from src_kv.")
            k_src_raw, v_src_raw = src_kv[src_li]
            k_dst_raw, v_dst_raw = dst_kv[dst_li]

            for stream, s_raw, d_raw in (("k", k_src_raw, k_dst_raw), ("v", v_src_raw, v_dst_raw)):
                s_nhd = _normalize_kv_to_n_h_d(s_raw, f"src_L{src_li}_{stream}")
                d_nhd = _normalize_kv_to_n_h_d(d_raw, f"dst_L{dst_li}_{stream}")
                if s_nhd.shape[0] != d_nhd.shape[0]:
                    raise ValueError(
                        f"Token count mismatch at dst L{dst_li} ({stream}): src={s_nhd.shape[0]} vs dst={d_nhd.shape[0]}"
                    )
                n_tok = int(s_nhd.shape[0])
                if n_tok < 2:
                    raise ValueError(f"Need at least 2 calibration tokens for train/val split, got {n_tok}")

                n_val = max(1, int(round(n_tok * cfg.val_fraction)))
                n_tr = n_tok - n_val
                if n_tr < 1:
                    n_tr = n_tok - 1
                    n_val = 1

                h_src = int(s_nhd.shape[1])
                h_dst = int(d_nhd.shape[1])

                for h_d in range(h_dst):
                    h_s = h_d % h_src
                    x_tr = s_nhd[:n_tr, h_s, :]
                    y_tr = d_nhd[:n_tr, h_d, :]
                    x_va = s_nhd[n_tr:, h_s, :]
                    y_va = d_nhd[n_tr:, h_d, :]

                    if cfg.solve_backend == "numpy_fp64":
                        res = solve_ridge_with_cv_numpy(
                            x_tr,
                            y_tr,
                            x_va,
                            y_va,
                            lambda_grid=cfg.lambda_grid,
                            fit_intercept=cfg.fit_intercept,
                            anchor_to_identity=cfg.anchor_to_identity,
                            normalize_by_n=cfg.normalize_by_n,
                        )
                    else:
                        res = solve_ridge_with_cv_torch(
                            x_tr,
                            y_tr,
                            x_va,
                            y_va,
                            lambda_grid=cfg.lambda_grid,
                            fit_intercept=cfg.fit_intercept,
                            anchor_to_identity=cfg.anchor_to_identity,
                            normalize_by_n=cfg.normalize_by_n,
                            use_fp64=(cfg.solve_backend == "torch_fp64"),
                            device=device,
                        )

                    store_dt = np.float16 if cfg.storage_dtype == "float16" else np.float32
                    maps[(int(dst_li), stream, int(h_d))] = LayerHeadRidgeMap(
                        layer_idx=int(dst_li),
                        stream=stream,
                        head_idx=int(h_d),
                        src_head_idx=int(h_s),
                        weight=res.weight.astype(store_dt),
                        bias=res.bias.astype(np.float32),
                        best_lambda=res.best_lambda,
                        val_mse=res.val_mse,
                        val_cosine=res.val_cosine,
                        val_r2=res.val_r2,
                        n_train_tokens=res.n_train_tokens,
                        n_val_tokens=res.n_val_tokens,
                    )

        elapsed_s = time.perf_counter() - t0
        meta = {
            "schema": RIDGE_KV_BRIDGE_SCHEMA,
            "calibration_seconds": round(elapsed_s, 4),
            "layer_mapping": {str(k): int(v) for k, v in (layer_mapping or {li: li for li in dst_layers}).items()},
        }
        return cls(config=cfg, maps=maps, metadata=meta)

    def transform_stream_numpy(self, layer_idx: int, stream: str, x: np.ndarray) -> np.ndarray:
        """Apply fitted Ridge-KV projection to a Pre-RoPE K or V NumPy array.

        Accepts `(B, H_src, T, D_src)` or `(H_src, T, D_src)` or `(T, D_src)` and returns
        the matching rank with `(H_dst, D_dst)`.
        """
        heads = self.dst_heads_for(layer_idx, stream)
        if not heads:
            raise KeyError(f"No RidgeKVBridge map for layer={layer_idx}, stream={stream!r}")

        arr = np.asarray(x, dtype=np.float32)
        orig_ndim = arr.ndim
        if orig_ndim == 2:
            # (T, D_src) -> (1, 1, T, D_src)
            arr4 = arr[None, None, :, :]
        elif orig_ndim == 3:
            # (H_src, T, D_src) -> (1, H_src, T, D_src)
            arr4 = arr[None, :, :, :]
        elif orig_ndim == 4:
            arr4 = arr
        else:
            raise ValueError(f"Expected 2D, 3D, or 4D array, got shape {arr.shape}")

        b, h_src, t, d_in = arr4.shape
        if h_src <= 0:
            raise ValueError(f"Expected positive head count H_src, got shape {arr.shape}")
        if orig_ndim == 2 and len(heads) > 1:
            raise ValueError(
                f"2D input (T, D_src) is ambiguous for L{layer_idx} {stream} with H_dst={len(heads)} > 1; "
                "pass 3D (H_src, T, D_src) or 4D (B, H_src, T, D_src)."
            )
        d_dst = self.maps[(int(layer_idx), stream, heads[0])].d_dst
        out = np.empty((b, len(heads), t, d_dst), dtype=np.float32)
        for out_i, h_d in enumerate(heads):
            m = self.maps[(int(layer_idx), stream, h_d)]
            if d_in != m.d_src:
                raise ValueError(f"L{layer_idx} {stream} H{h_d}: expected d_src={m.d_src}, got {d_in}")
            h_s = m.src_head_idx % h_src
            w = m.weight.astype(np.float32, copy=False)
            bias = m.bias.astype(np.float32, copy=False)
            out[:, out_i, :, :] = np.matmul(arr4[:, h_s, :, :], w) + bias[None, None, :]

        if orig_ndim == 2:
            return out[0, 0]
        if orig_ndim == 3:
            return out[0]
        return out

    def transform_layer_numpy(
        self, layer_idx: int, k_pre: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.transform_stream_numpy(layer_idx, "k", k_pre),
            self.transform_stream_numpy(layer_idx, "v", v),
        )

    def transform_stream_torch(self, layer_idx: int, stream: str, x: Any) -> Any:
        """Apply fitted Ridge-KV projection to a PyTorch `(B, H_src, T, D_src)` tensor on its device."""
        import torch

        heads = self.dst_heads_for(layer_idx, stream)
        if not heads:
            raise KeyError(f"No RidgeKVBridge map for layer={layer_idx}, stream={stream!r}")
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, H_src, T, D_src), got shape {tuple(x.shape)}")

        b, h_src, t, d_in = x.shape
        if h_src <= 0:
            raise ValueError(f"Expected positive head count H_src, got shape {tuple(x.shape)}")
        dev = x.device
        out_dtype = x.dtype
        # Compute matmul in FP32 for numerical fidelity, cast back to target dtype (e.g., BF16)
        x_f = x.float()
        d_dst = self.maps[(int(layer_idx), stream, heads[0])].d_dst
        out = torch.empty((b, len(heads), t, d_dst), dtype=torch.float32, device=dev)

        for out_i, h_d in enumerate(heads):
            m = self.maps[(int(layer_idx), stream, h_d)]
            if d_in != m.d_src:
                raise ValueError(f"L{layer_idx} {stream} H{h_d}: expected d_src={m.d_src}, got {d_in}")
            cache_key = (int(layer_idx), stream, int(h_d), str(dev), "float32")
            cached = self._torch_cache.get(cache_key)
            if cached is None:
                w_t = torch.from_numpy(m.weight.astype(np.float32)).to(device=dev, dtype=torch.float32)
                b_t = torch.from_numpy(m.bias.astype(np.float32)).to(device=dev, dtype=torch.float32)
                self._torch_cache[cache_key] = (w_t, b_t)
            else:
                w_t, b_t = cached
            h_s = m.src_head_idx % h_src
            out[:, out_i, :, :] = torch.matmul(x_f[:, h_s, :, :], w_t) + b_t.view(1, 1, -1)

        return out.to(dtype=out_dtype)

    def transform_layer_torch(self, layer_idx: int, k_pre: Any, v: Any) -> tuple[Any, Any]:
        return (
            self.transform_stream_torch(layer_idx, "k", k_pre),
            self.transform_stream_torch(layer_idx, "v", v),
        )

    def summary(self) -> dict[str, Any]:
        k_maps = [m for m in self.maps.values() if m.stream == "k"]
        v_maps = [m for m in self.maps.values() if m.stream == "v"]
        k_cos = [m.val_cosine for m in k_maps]
        v_cos = [m.val_cosine for m in v_maps]
        k_r2 = [m.val_r2 for m in k_maps]
        v_r2 = [m.val_r2 for m in v_maps]
        return {
            "schema": RIDGE_KV_BRIDGE_SCHEMA,
            "src_model_id": self.config.src_model_id,
            "dst_model_id": self.config.dst_model_id,
            "num_layers": len(self.layer_indices),
            "num_maps": len(self.maps),
            "total_parameters": self.total_parameters(),
            "storage_dtype": self.config.storage_dtype,
            "solve_backend": self.config.solve_backend,
            "calibration_seconds": self.metadata.get("calibration_seconds"),
            "k_val_cosine_mean": round(float(np.mean(k_cos)), 6) if k_cos else 0.0,
            "k_val_cosine_min": round(float(np.min(k_cos)), 6) if k_cos else 0.0,
            "v_val_cosine_mean": round(float(np.mean(v_cos)), 6) if v_cos else 0.0,
            "v_val_cosine_min": round(float(np.min(v_cos)), 6) if v_cos else 0.0,
            "k_val_r2_mean": round(float(np.mean(k_r2)), 6) if k_r2 else 0.0,
            "v_val_r2_mean": round(float(np.mean(v_r2)), 6) if v_r2 else 0.0,
        }

    def save(self, base_path: str | Path, *, compressed: bool = True) -> dict[str, Any]:
        """Serialize bridge to `<base_path>.npz` + `<base_path>.json` with SHA-256 integrity."""
        base = Path(base_path)
        if base.suffix in (".npz", ".json"):
            base = base.with_suffix("")
        base.parent.mkdir(parents=True, exist_ok=True)
        npz_path = base.with_suffix(".npz")
        json_path = base.with_suffix(".json")

        arrays: dict[str, np.ndarray] = {}
        map_entries: list[dict[str, Any]] = []
        store_dt = np.float16 if self.config.storage_dtype == "float16" else np.float32

        for key in sorted(self.maps.keys()):
            m = self.maps[key]
            w_key = f"L{m.layer_idx}_{m.stream}_H{m.head_idx}_W"
            b_key = f"L{m.layer_idx}_{m.stream}_H{m.head_idx}_b"
            arrays[w_key] = np.ascontiguousarray(m.weight.astype(store_dt))
            arrays[b_key] = np.ascontiguousarray(m.bias.astype(np.float32))
            entry = m.to_meta_dict()
            entry["w_key"] = w_key
            entry["b_key"] = b_key
            map_entries.append(entry)

        if compressed:
            np.savez_compressed(npz_path, **arrays)
        else:
            np.savez(npz_path, **arrays)

        npz_sha256 = _sha256_file(npz_path)
        npz_bytes = int(npz_path.stat().st_size)
        manifest = {
            "schema": RIDGE_KV_BRIDGE_SCHEMA,
            "config": {
                "src_model_id": self.config.src_model_id,
                "dst_model_id": self.config.dst_model_id,
                "lambda_grid": list(self.config.lambda_grid),
                "val_fraction": float(self.config.val_fraction),
                "fit_intercept": bool(self.config.fit_intercept),
                "anchor_to_identity": bool(self.config.anchor_to_identity),
                "normalize_by_n": bool(self.config.normalize_by_n),
                "storage_dtype": self.config.storage_dtype,
                "solve_backend": self.config.solve_backend,
            },
            "summary": self.summary(),
            "metadata": dict(self.metadata),
            "artifact": {
                "npz_filename": npz_path.name,
                "npz_bytes": npz_bytes,
                "npz_sha256": npz_sha256,
                "compressed": bool(compressed),
            },
            "maps": map_entries,
        }
        json_bytes_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        json_path.write_text(json_bytes_text, encoding="utf-8")
        json_bytes = int(json_path.stat().st_size)
        return {
            "npz_path": str(npz_path),
            "json_path": str(json_path),
            "npz_bytes": npz_bytes,
            "json_bytes": json_bytes,
            "total_bytes": npz_bytes + json_bytes,
            "npz_sha256": npz_sha256,
        }

    @classmethod
    def load(cls, base_path: str | Path, *, verify_sha256: bool = True) -> RidgeKVBridge:
        """Load bridge from `<base_path>.npz` + `<base_path>.json`, verifying SHA-256."""
        base = Path(base_path)
        if base.suffix in (".npz", ".json"):
            base = base.with_suffix("")
        npz_path = base.with_suffix(".npz")
        json_path = base.with_suffix(".json")
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing bridge manifest: {json_path}")
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing bridge weights archive: {npz_path}")

        manifest = json.loads(json_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != RIDGE_KV_BRIDGE_SCHEMA:
            raise ValueError(f"Unexpected RidgeKVBridge schema: {manifest.get('schema')!r}")

        if verify_sha256:
            expected_sha = str(manifest["artifact"]["npz_sha256"])
            actual_sha = _sha256_file(npz_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"RidgeKVBridge SHA-256 mismatch for {npz_path.name}: expected {expected_sha}, got {actual_sha}"
                )

        cdict = manifest["config"]
        cfg = RidgeBridgeConfig(
            src_model_id=str(cdict["src_model_id"]),
            dst_model_id=str(cdict["dst_model_id"]),
            lambda_grid=tuple(float(v) for v in cdict["lambda_grid"]),
            val_fraction=float(cdict["val_fraction"]),
            fit_intercept=bool(cdict["fit_intercept"]),
            anchor_to_identity=bool(cdict.get("anchor_to_identity", False)),
            normalize_by_n=bool(cdict.get("normalize_by_n", False)),
            storage_dtype=str(cdict["storage_dtype"]),
            solve_backend=str(cdict["solve_backend"]),
        )
        maps: dict[tuple[int, str, int], LayerHeadRidgeMap] = {}
        with np.load(npz_path) as data:
            for entry in manifest["maps"]:
                w = np.asarray(data[entry["w_key"]])
                b = np.asarray(data[entry["b_key"]])
                m = LayerHeadRidgeMap(
                    layer_idx=int(entry["layer_idx"]),
                    stream=str(entry["stream"]),
                    head_idx=int(entry["head_idx"]),
                    src_head_idx=int(entry["src_head_idx"]),
                    weight=w,
                    bias=b,
                    best_lambda=float(entry["best_lambda"]),
                    val_mse=float(entry["val_mse"]),
                    val_cosine=float(entry["val_cosine"]),
                    val_r2=float(entry["val_r2"]),
                    n_train_tokens=int(entry["n_train_tokens"]),
                    n_val_tokens=int(entry["n_val_tokens"]),
                )
                maps[(m.layer_idx, m.stream, m.head_idx)] = m

        return cls(config=cfg, maps=maps, metadata=manifest.get("metadata", {}))


# ---------------------------------------------------------------------------
# Pre-RoPE / Post-RoPE Exact Invertible Helpers (Lazy PyTorch)
# ---------------------------------------------------------------------------
def _rotate_half_torch(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_torch(x: Any, cos: Any, sin: Any, *, unsqueeze_dim: int = 1) -> Any:
    """Apply Gemma-4 NeoX RoPE `(x * cos) + (rotate_half(x) * sin)` in FP32 and restore dtype."""
    c = cos.unsqueeze(unsqueeze_dim).float()
    s = sin.unsqueeze(unsqueeze_dim).float()
    xf = x.float()
    return ((xf * c) + (_rotate_half_torch(xf) * s)).to(dtype=x.dtype)


def unapply_rope_torch(k_post: Any, cos: Any, sin: Any, *, unsqueeze_dim: int = 1) -> Any:
    """Exact algebraic inverse of Gemma-4 RoPE (handles proportional-RoPE NoPE dims and YaRN mscale)."""
    c = cos.unsqueeze(unsqueeze_dim).float()
    s = sin.unsqueeze(unsqueeze_dim).float()
    kf = k_post.float()
    norm_sq = (c * c + s * s).clamp(min=1e-12)
    k_pre = ((kf * c) + (_rotate_half_torch(kf) * (-s))) / norm_sq
    return k_pre.to(dtype=k_post.dtype)


# ---------------------------------------------------------------------------
# KVH-045 Functional Cache Divergence (FCD) Regression Gate
# ---------------------------------------------------------------------------
def compute_logit_kl_numpy(native_logits: np.ndarray, candidate_logits: np.ndarray) -> float:
    """Compute exact `KL(P_native || P_candidate)` in nats using FP64 log-sum-exp stability.

    Returns `+inf` if either logit vector contains NaN or Inf so corrupt caches are always rejected.
    """
    p_l = np.asarray(native_logits, dtype=np.float64)
    q_l = np.asarray(candidate_logits, dtype=np.float64)
    if p_l.shape != q_l.shape:
        raise ValueError(f"Logit shape mismatch: native={p_l.shape} vs candidate={q_l.shape}")
    if p_l.size == 0:
        raise ValueError("Logit arrays must be non-empty.")
    if not (np.all(np.isfinite(p_l)) and np.all(np.isfinite(q_l))):
        return float("inf")

    p2 = p_l.reshape(-1, p_l.shape[-1])
    q2 = q_l.reshape(-1, q_l.shape[-1])

    p_max = np.max(p2, axis=-1, keepdims=True)
    q_max = np.max(q2, axis=-1, keepdims=True)
    p_lse = p_max + np.log(np.sum(np.exp(p2 - p_max), axis=-1, keepdims=True))
    q_lse = q_max + np.log(np.sum(np.exp(q2 - q_max), axis=-1, keepdims=True))

    log_p = p2 - p_lse
    log_q = q2 - q_lse
    p_prob = np.exp(log_p)
    kl_rows = np.sum(p_prob * (log_p - log_q), axis=-1)
    kl_rows = np.maximum(kl_rows, 0.0)
    return float(np.mean(kl_rows))


@dataclass(frozen=True)
class FCDThresholds:
    """Acceptance thresholds for the KVH-045 Functional Cache Divergence deployment gate."""

    min_probes: int = 16
    min_needle_exact_acc: float = 0.75
    min_needle_acc_retention: float = 0.80
    max_needle_logit_kl_mean: float = 1.50
    min_continuation_top1_agreement: float = 0.50
    max_continuation_kl_mean: float = 2.00


@dataclass(frozen=True)
class FCDProbeSample:
    """Single held-out probe evaluating BOTH continuation agreement and exact needle retrieval."""

    probe_id: str
    depth_fraction: float
    expected_needle: str
    native_predicted: str
    candidate_predicted: str
    native_exact_match: bool
    candidate_exact_match: bool
    needle_logit_kl: float
    continuation_top1_agree: bool
    continuation_logit_kl: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "depth_fraction": round(float(self.depth_fraction), 4),
            "expected_needle": self.expected_needle,
            "native_predicted": self.native_predicted,
            "candidate_predicted": self.candidate_predicted,
            "native_exact_match": bool(self.native_exact_match),
            "candidate_exact_match": bool(self.candidate_exact_match),
            "needle_logit_kl": (round(float(self.needle_logit_kl), 6) if math.isfinite(self.needle_logit_kl) else None),
            "continuation_top1_agree": bool(self.continuation_top1_agree),
            "continuation_logit_kl": (
                round(float(self.continuation_logit_kl), 6) if math.isfinite(self.continuation_logit_kl) else None
            ),
        }


@dataclass(frozen=True)
class FCDGateReport:
    """Full KVH-045 Functional Cache Divergence verdict and telemetry."""

    gate_verdict: str  # "SAFE_TRANSFER" | "BLOCKED_FCD_ROT"
    n_probes: int
    sufficient_probe_count: bool
    continuation_top1_agreement: float
    continuation_kl_mean: float
    continuation_kl_p95: float
    native_needle_exact_acc: float
    candidate_needle_exact_acc: float
    needle_acc_retention: float
    needle_acc_drop: float
    needle_logit_kl_mean: float
    needle_logit_kl_p95: float
    needle_logit_kl_max: float
    fcd_trap_detected: bool
    per_depth_buckets: dict[str, dict[str, Any]]
    blocking_reasons: tuple[str, ...]
    thresholds: FCDThresholds

    def to_dict(self) -> dict[str, Any]:
        def _clean(val: float) -> float | None:
            return round(float(val), 6) if math.isfinite(val) else None

        return {
            "schema": FCD_GATE_SCHEMA,
            "gate_verdict": self.gate_verdict,
            "n_probes": int(self.n_probes),
            "sufficient_probe_count": bool(self.sufficient_probe_count),
            "continuation_top1_agreement": round(float(self.continuation_top1_agreement), 6),
            "continuation_kl_mean": _clean(self.continuation_kl_mean),
            "continuation_kl_p95": _clean(self.continuation_kl_p95),
            "native_needle_exact_acc": round(float(self.native_needle_exact_acc), 6),
            "candidate_needle_exact_acc": round(float(self.candidate_needle_exact_acc), 6),
            "needle_acc_retention": round(float(self.needle_acc_retention), 6),
            "needle_acc_drop": round(float(self.needle_acc_drop), 6),
            "needle_logit_kl_mean": _clean(self.needle_logit_kl_mean),
            "needle_logit_kl_p95": _clean(self.needle_logit_kl_p95),
            "needle_logit_kl_max": _clean(self.needle_logit_kl_max),
            "fcd_trap_detected": bool(self.fcd_trap_detected),
            "per_depth_buckets": self.per_depth_buckets,
            "blocking_reasons": list(self.blocking_reasons),
            "thresholds": {
                "min_probes": self.thresholds.min_probes,
                "min_needle_exact_acc": self.thresholds.min_needle_exact_acc,
                "min_needle_acc_retention": self.thresholds.min_needle_acc_retention,
                "max_needle_logit_kl_mean": self.thresholds.max_needle_logit_kl_mean,
                "min_continuation_top1_agreement": self.thresholds.min_continuation_top1_agreement,
                "max_continuation_kl_mean": self.thresholds.max_continuation_kl_mean,
            },
        }


def evaluate_functional_cache_divergence(
    samples: Sequence[FCDProbeSample],
    *,
    thresholds: FCDThresholds | None = None,
    enforce_min_probes: bool = True,
) -> FCDGateReport:
    """Evaluate KVH-045 Functional Cache Divergence across held-out continuation + needle probes.

    Explicitly separates general first-token continuation agreement from exact multi-needle
    retrieval accuracy and needle-token logit KL, rejecting transfers that suffer silent
    needle recall rot with `gate_verdict="BLOCKED_FCD_ROT"`.
    """
    th = thresholds or FCDThresholds()
    if not samples:
        return FCDGateReport(
            gate_verdict=GATE_BLOCKED_FCD_ROT,
            n_probes=0,
            sufficient_probe_count=False,
            continuation_top1_agreement=0.0,
            continuation_kl_mean=float("inf"),
            continuation_kl_p95=float("inf"),
            native_needle_exact_acc=0.0,
            candidate_needle_exact_acc=0.0,
            needle_acc_retention=0.0,
            needle_acc_drop=0.0,
            needle_logit_kl_mean=float("inf"),
            needle_logit_kl_p95=float("inf"),
            needle_logit_kl_max=float("inf"),
            fcd_trap_detected=False,
            per_depth_buckets={},
            blocking_reasons=("no_probes_provided",),
            thresholds=th,
        )

    n = len(samples)
    suff = n >= int(th.min_probes)

    cont_agree = float(np.mean([1.0 if s.continuation_top1_agree else 0.0 for s in samples]))
    cont_kls = np.asarray([float(s.continuation_logit_kl) for s in samples], dtype=np.float64)
    cont_kl_valid = bool(np.all(np.isfinite(cont_kls)) and np.all(cont_kls >= 0.0))
    cont_kl_mean = float(np.mean(cont_kls)) if cont_kl_valid else float("inf")
    cont_kl_p95 = float(np.percentile(cont_kls, 95)) if cont_kl_valid else float("inf")

    nat_acc = float(np.mean([1.0 if s.native_exact_match else 0.0 for s in samples]))
    cand_acc = float(np.mean([1.0 if s.candidate_exact_match else 0.0 for s in samples]))
    retention = (cand_acc / nat_acc) if nat_acc > 1e-12 else (1.0 if cand_acc >= 0.0 else 0.0)
    acc_drop = nat_acc - cand_acc

    needle_kls = np.asarray([float(s.needle_logit_kl) for s in samples], dtype=np.float64)
    needle_kl_valid = bool(np.all(np.isfinite(needle_kls)) and np.all(needle_kls >= 0.0))
    if needle_kl_valid:
        nkl_mean = float(np.mean(needle_kls))
        nkl_p95 = float(np.percentile(needle_kls, 95))
        nkl_max = float(np.max(needle_kls))
    else:
        nkl_mean = float("inf")
        nkl_p95 = float("inf")
        nkl_max = float("inf")

    # Depth buckets: early [0, 0.33), middle [0.33, 0.67), late [0.67, 1.0]
    buckets: dict[str, list[FCDProbeSample]] = {"early_0_33": [], "mid_33_67": [], "late_67_100": []}
    invalid_depth_count = 0
    for s in samples:
        d = float(s.depth_fraction)
        if not math.isfinite(d) or d < 0.0 or d > 1.0:
            invalid_depth_count += 1
            continue
        if d < 1.0 / 3.0:
            buckets["early_0_33"].append(s)
        elif d < 2.0 / 3.0:
            buckets["mid_33_67"].append(s)
        else:
            buckets["late_67_100"].append(s)

    per_depth: dict[str, dict[str, Any]] = {}
    for bname, blist in buckets.items():
        if not blist:
            per_depth[bname] = {"count": 0, "native_acc": None, "candidate_acc": None, "needle_kl_mean": None}
        else:
            bkls = np.asarray([float(s.needle_logit_kl) for s in blist], dtype=np.float64)
            bkls_ok = bool(np.all(np.isfinite(bkls)) and np.all(bkls >= 0.0))
            per_depth[bname] = {
                "count": len(blist),
                "native_acc": round(float(np.mean([1.0 if s.native_exact_match else 0.0 for s in blist])), 6),
                "candidate_acc": round(float(np.mean([1.0 if s.candidate_exact_match else 0.0 for s in blist])), 6),
                "needle_kl_mean": round(float(np.mean(bkls)), 6) if bkls_ok else None,
            }

    reasons: list[str] = []
    if invalid_depth_count > 0:
        reasons.append(f"invalid_depth_fraction_count:{invalid_depth_count}")
    if enforce_min_probes and not suff:
        reasons.append(f"insufficient_probes:{n}<{th.min_probes}")
    if not math.isfinite(nkl_mean) or nkl_mean > th.max_needle_logit_kl_mean:
        reasons.append(f"needle_logit_kl_exceeded:{nkl_mean:.4f}>{th.max_needle_logit_kl_mean:.4f}")
    if cand_acc < th.min_needle_exact_acc:
        reasons.append(f"needle_exact_acc_below_min:{cand_acc:.4f}<{th.min_needle_exact_acc:.4f}")
    if nat_acc > 1e-12 and retention < th.min_needle_acc_retention:
        reasons.append(f"needle_acc_retention_below_min:{retention:.4f}<{th.min_needle_acc_retention:.4f}")
    if not math.isfinite(cont_kl_mean) or cont_kl_mean > th.max_continuation_kl_mean:
        reasons.append(f"continuation_kl_exceeded:{cont_kl_mean:.4f}>{th.max_continuation_kl_mean:.4f}")
    if cont_agree < th.min_continuation_top1_agreement:
        reasons.append(f"continuation_agreement_below_min:{cont_agree:.4f}<{th.min_continuation_top1_agreement:.4f}")

    # KVH-045 trap: general continuation looks healthy, yet needle recall silently rotted!
    continuation_looks_ok = (cont_agree >= th.min_continuation_top1_agreement) and (
        math.isfinite(cont_kl_mean) and cont_kl_mean <= th.max_continuation_kl_mean
    )
    needle_rotted = (
        cand_acc < th.min_needle_exact_acc
        or (nat_acc > 1e-12 and retention < th.min_needle_acc_retention)
        or (not math.isfinite(nkl_mean) or nkl_mean > th.max_needle_logit_kl_mean)
    )
    fcd_trap = bool(continuation_looks_ok and needle_rotted)

    verdict = GATE_SAFE_TRANSFER if not reasons else GATE_BLOCKED_FCD_ROT
    return FCDGateReport(
        gate_verdict=verdict,
        n_probes=n,
        sufficient_probe_count=suff,
        continuation_top1_agreement=cont_agree,
        continuation_kl_mean=cont_kl_mean,
        continuation_kl_p95=cont_kl_p95,
        native_needle_exact_acc=nat_acc,
        candidate_needle_exact_acc=cand_acc,
        needle_acc_retention=retention,
        needle_acc_drop=acc_drop,
        needle_logit_kl_mean=nkl_mean,
        needle_logit_kl_p95=nkl_p95,
        needle_logit_kl_max=nkl_max,
        fcd_trap_detected=fcd_trap,
        per_depth_buckets=per_depth,
        blocking_reasons=tuple(reasons),
        thresholds=th,
    )


def evaluate_fcd_from_logits(
    *,
    probe_ids: Sequence[str],
    depths: Sequence[float],
    expected_needles: Sequence[str],
    native_predictions: Sequence[str],
    candidate_predictions: Sequence[str],
    native_needle_logits: Sequence[np.ndarray],
    candidate_needle_logits: Sequence[np.ndarray],
    native_continuation_logits: Sequence[np.ndarray],
    candidate_continuation_logits: Sequence[np.ndarray],
    thresholds: FCDThresholds | None = None,
    enforce_min_probes: bool = True,
) -> tuple[FCDGateReport, list[FCDProbeSample]]:
    """Convenience helper building `FCDProbeSample`s from raw NumPy logit arrays and running the FCD gate."""
    n = len(probe_ids)
    for name, seq in (
        ("depths", depths),
        ("expected_needles", expected_needles),
        ("native_predictions", native_predictions),
        ("candidate_predictions", candidate_predictions),
        ("native_needle_logits", native_needle_logits),
        ("candidate_needle_logits", candidate_needle_logits),
        ("native_continuation_logits", native_continuation_logits),
        ("candidate_continuation_logits", candidate_continuation_logits),
    ):
        if len(seq) != n:
            raise ValueError(f"Length mismatch for {name}: expected {n}, got {len(seq)}")

    samples: list[FCDProbeSample] = []
    for i in range(n):
        exp = str(expected_needles[i]).strip()
        nat_p = str(native_predictions[i]).strip()
        cand_p = str(candidate_predictions[i]).strip()
        nat_cl = np.asarray(native_continuation_logits[i], dtype=np.float64)
        cand_cl = np.asarray(candidate_continuation_logits[i], dtype=np.float64)
        cont_agree = bool(
            np.all(np.isfinite(nat_cl))
            and np.all(np.isfinite(cand_cl))
            and int(np.argmax(nat_cl)) == int(np.argmax(cand_cl))
        )
        samples.append(
            FCDProbeSample(
                probe_id=str(probe_ids[i]),
                depth_fraction=float(depths[i]),
                expected_needle=exp,
                native_predicted=nat_p,
                candidate_predicted=cand_p,
                native_exact_match=(nat_p == exp),
                candidate_exact_match=(cand_p == exp),
                needle_logit_kl=compute_logit_kl_numpy(native_needle_logits[i], candidate_needle_logits[i]),
                continuation_top1_agree=cont_agree,
                continuation_logit_kl=compute_logit_kl_numpy(nat_cl, cand_cl),
            )
        )
    report = evaluate_functional_cache_divergence(
        samples,
        thresholds=thresholds,
        enforce_min_probes=enforce_min_probes,
    )
    return report, samples


__all__ = [
    "RIDGE_KV_BRIDGE_SCHEMA",
    "FCD_GATE_SCHEMA",
    "DEFAULT_LAMBDA_GRID",
    "GATE_SAFE_TRANSFER",
    "GATE_BLOCKED_FCD_ROT",
    "RidgeSolveResult",
    "RidgeNormalEquationAccumulator",
    "LayerHeadRidgeMap",
    "RidgeBridgeConfig",
    "RidgeKVBridge",
    "FCDThresholds",
    "FCDProbeSample",
    "FCDGateReport",
    "compute_mean_cosine_numpy",
    "compute_r2_numpy",
    "compute_logit_kl_numpy",
    "solve_ridge_from_gram_numpy",
    "solve_ridge_with_cv_numpy",
    "solve_ridge_with_cv_torch",
    "apply_rope_torch",
    "unapply_rope_torch",
    "evaluate_functional_cache_divergence",
    "evaluate_fcd_from_logits",
]
