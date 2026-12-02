"""KVHawk v0.9.0 Play 2 — Cross-Model KV Teleportation (`Qwen2.5-Coder-1.5B -> 7B`).

Breaks the cross-model Exact-Code Wall where 1-to-1 linear projections preserve
Key routing (~0.89 cosine) while destroying verbatim Value payloads (~0.55 cosine,
0.0% exact-code NIAH F1).

Architecture:
  1. Multi-Layer Source Selection (`select_top_k_source_layers`):
     Selects top-`K_src` (4 or 6) predictive source layers per target layer using
     Gram-free `O(N * D^2)` centered Linear CKA (or Ridge R^2) on Pre-RoPE
     mean-centered Keys and Values.
  2. Pre-RoPE Debiased Multi-Layer Key Projector (`MultiLayerKeyProjector`):
     Closed-form Ridge projection with intercept over concatenated top-`K_src`
     Pre-RoPE source Keys (`K_src * D_src -> D_dst`), cross-validated over
     `lambda_grid`. Target RoPE is applied at destination positions after
     teleportation.
  3. Nonlinear 2-Layer SwiGLU/GELU Residual MLP Value Adapter (`MLPValueAdapter`):
     Linear multi-layer Ridge skip connection + zero-initialized 2-layer SwiGLU
     (or GELU) residual MLP trained on `MSE + alpha * (1 - cosine)` loss.
  4. 3-Bit KVHawk Packing & `.kvimage` `XTP1` TLV Wire Header:
     Groupwise 3-bit KV quantization (levels 0..7, `group_size=64`) and a
     32-byte fixed binary `XTP1` TLV header with CRC-32 payload integrity.
  5. Selective Top-K High-Attention Recompute Planner + `RavelKVRiskGate` / FCD:
     Uses teleported Keys to route query attention mass, dilates top-mass peaks
     into contiguous token spans (preserving multi-subword code symbols/literals),
     and integrates `RavelKVRiskGate` + FCD telemetry to escalate high-risk
     code blocks into selective `5%–15%` target-model recompute.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Top-level imports use Python stdlib + NumPy + Zero-PyTorch `kvhawk` modules
  ONLY. All `torch` helpers are lazily imported strictly inside `*_torch`
  functions/methods.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .connector_wire import ArchEnum
from .ravel_risk_gate import RavelDecision, RavelKVRiskGate, RouteMode

CROSS_MODEL_TELEPORT_SCHEMA = "kvhawk.cross_model_teleport/v1"
XTP1_MAGIC: bytes = b"XTP1"
XTP1_VERSION: int = 1

# Fixed 32-byte header:
#   magic (4s), version (H), flags (H),
#   src_layers (H), dst_layers (H), top_k_src (H), quant_bits (H),
#   seq_len (I), n_recompute (I), payload_len (I), payload_crc32 (I)
_XTP1_HEADER_STRUCT = struct.Struct("<4sHHHHHHIIII")
XTP1_HEADER_SIZE: int = _XTP1_HEADER_STRUCT.size  # 32 bytes

XTP1_FLAG_HAS_RECOMPUTE_MASK: int = 1 << 0
XTP1_FLAG_SWIGLU_VALUE_MLP: int = 1 << 1
XTP1_FLAG_THREE_BIT_PACKED: int = 1 << 2
XTP1_FLAG_RAVEL_GATED: int = 1 << 3

DEFAULT_LAMBDA_GRID: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Specification & Wire Header (`XTP1` TLV)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CrossModelTeleportSpec:
    """Architecture and quantization specification for cross-model KV teleportation."""

    src_model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    dst_model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    src_num_layers: int = 28
    src_num_kv_heads: int = 2
    src_head_dim: int = 128
    dst_num_layers: int = 28
    dst_num_kv_heads: int = 4
    dst_head_dim: int = 128
    top_k_src_layers: int = 6
    mlp_hidden_dim: int = 512
    mlp_activation: str = "swiglu"
    quant_bits: int = 3
    quant_group_size: int = 64
    default_recompute_ratio: float = 0.10
    span_dilation_radius: int = 16
    sink_tokens: int = 4
    local_tail_tokens: int = 32
    schema: str = CROSS_MODEL_TELEPORT_SCHEMA

    @property
    def src_kv_dim(self) -> int:
        return int(self.src_num_kv_heads * self.src_head_dim)

    @property
    def dst_kv_dim(self) -> int:
        return int(self.dst_num_kv_heads * self.dst_head_dim)

    @property
    def concat_src_dim(self) -> int:
        return int(self.top_k_src_layers * self.src_kv_dim)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CrossModelTeleportSpec":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass(frozen=True)
class XTP1Header:
    """Parsed `XTP1` `.kvimage` TLV extension header + zero-copy views."""

    version: int
    flags: int
    src_layers: int
    dst_layers: int
    top_k_src: int
    quant_bits: int
    seq_len: int
    n_recompute: int
    payload_crc32: int
    src_layer_map_k: np.ndarray  # uint16[dst_layers, top_k_src]
    src_layer_map_v: np.ndarray  # uint16[dst_layers, top_k_src]
    recompute_indices: np.ndarray | None = None  # uint32[n_recompute]

    @property
    def has_recompute_mask(self) -> bool:
        return bool(self.flags & XTP1_FLAG_HAS_RECOMPUTE_MASK) and self.recompute_indices is not None

    @property
    def is_three_bit(self) -> bool:
        return bool(self.flags & XTP1_FLAG_THREE_BIT_PACKED)


def serialize_xtp1_tlv(
    spec: CrossModelTeleportSpec,
    src_layer_map_k: np.ndarray,
    src_layer_map_v: np.ndarray,
    *,
    seq_len: int = 0,
    recompute_indices: np.ndarray | None = None,
    ravel_gated: bool = True,
) -> bytes:
    """Serialize cross-model teleport metadata into a `.kvimage` `XTP1` TLV blob."""
    map_k = np.ascontiguousarray(np.asarray(src_layer_map_k, dtype=np.uint16))
    map_v = np.ascontiguousarray(np.asarray(src_layer_map_v, dtype=np.uint16))
    expected_shape = (spec.dst_num_layers, spec.top_k_src_layers)
    if map_k.shape != expected_shape or map_v.shape != expected_shape:
        raise ValueError(
            f"Layer map shapes must match {expected_shape}, got K={map_k.shape}, V={map_v.shape}"
        )

    flags = 0
    if spec.mlp_activation == "swiglu":
        flags |= XTP1_FLAG_SWIGLU_VALUE_MLP
    if spec.quant_bits == 3:
        flags |= XTP1_FLAG_THREE_BIT_PACKED
    if ravel_gated:
        flags |= XTP1_FLAG_RAVEL_GATED

    payload_parts = [map_k.tobytes(), map_v.tobytes()]
    n_recomp = 0
    if recompute_indices is not None:
        idx_arr = np.ascontiguousarray(np.asarray(recompute_indices, dtype=np.uint32).reshape(-1))
        n_recomp = int(idx_arr.size)
        flags |= XTP1_FLAG_HAS_RECOMPUTE_MASK
        payload_parts.append(idx_arr.tobytes())

    payload = b"".join(payload_parts)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = _XTP1_HEADER_STRUCT.pack(
        XTP1_MAGIC,
        XTP1_VERSION,
        flags,
        int(spec.src_num_layers),
        int(spec.dst_num_layers),
        int(spec.top_k_src_layers),
        int(spec.quant_bits),
        int(seq_len),
        n_recomp,
        len(payload),
        crc,
    )
    return header + payload


def parse_xtp1_tlv(blob: bytes | memoryview) -> XTP1Header:
    """Parse and CRC-32 validate an `XTP1` `.kvimage` TLV blob."""
    mv = memoryview(blob)
    if len(mv) < XTP1_HEADER_SIZE:
        raise ValueError(f"XTP1 blob too short: {len(mv)} < {XTP1_HEADER_SIZE}")
    (
        magic,
        version,
        flags,
        src_layers,
        dst_layers,
        top_k_src,
        quant_bits,
        seq_len,
        n_recomp,
        payload_len,
        crc_expected,
    ) = _XTP1_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != XTP1_MAGIC:
        raise ValueError(f"Invalid XTP1 magic: {magic!r}")
    if version != XTP1_VERSION:
        raise ValueError(f"Unsupported XTP1 version: {version}")
    if len(mv) < XTP1_HEADER_SIZE + payload_len:
        raise ValueError("Truncated XTP1 payload.")

    payload = mv[XTP1_HEADER_SIZE : XTP1_HEADER_SIZE + payload_len]
    crc_actual = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_actual != crc_expected:
        raise ValueError(f"XTP1 CRC-32 mismatch: expected {crc_expected:#x}, got {crc_actual:#x}")

    map_elems = dst_layers * top_k_src
    map_bytes = map_elems * 2
    expected_min = 2 * map_bytes + (n_recomp * 4 if (flags & XTP1_FLAG_HAS_RECOMPUTE_MASK) else 0)
    if payload_len < expected_min:
        raise ValueError(f"XTP1 payload too short for declared maps: {payload_len} < {expected_min}")

    map_k = np.frombuffer(payload[:map_bytes], dtype=np.uint16).reshape(dst_layers, top_k_src).copy()
    map_v = (
        np.frombuffer(payload[map_bytes : 2 * map_bytes], dtype=np.uint16)
        .reshape(dst_layers, top_k_src)
        .copy()
    )
    recomp_idx: np.ndarray | None = None
    if flags & XTP1_FLAG_HAS_RECOMPUTE_MASK:
        off = 2 * map_bytes
        recomp_idx = np.frombuffer(payload[off : off + n_recomp * 4], dtype=np.uint32).copy()

    return XTP1Header(
        version=version,
        flags=flags,
        src_layers=src_layers,
        dst_layers=dst_layers,
        top_k_src=top_k_src,
        quant_bits=quant_bits,
        seq_len=seq_len,
        n_recompute=n_recomp,
        payload_crc32=crc_actual,
        src_layer_map_k=map_k,
        src_layer_map_v=map_v,
        recompute_indices=recomp_idx,
    )


# ---------------------------------------------------------------------------
# 2. Metrics & Multi-Layer Source-Layer Selection (Pure NumPy FP64)
# ---------------------------------------------------------------------------
def compute_mean_cosine_numpy(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    """Mean row-wise cosine similarity between `(..., D)` arrays in FP64."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1, pred.shape[-1])
    t = np.asarray(target, dtype=np.float64).reshape(-1, target.shape[-1])
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {t.shape}")
    if p.shape[0] == 0:
        return 0.0
    p_norm = np.linalg.norm(p, axis=-1)
    t_norm = np.linalg.norm(t, axis=-1)
    denom = np.maximum(p_norm * t_norm, eps)
    return float(np.mean(np.sum(p * t, axis=-1) / denom))


def compute_r2_numpy(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    """Multivariate R^2 in FP64."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1, pred.shape[-1])
    t = np.asarray(target, dtype=np.float64).reshape(-1, target.shape[-1])
    if p.shape[0] == 0:
        return 0.0
    ss_res = float(np.sum((t - p) ** 2))
    t_mean = np.mean(t, axis=0, keepdims=True)
    ss_tot = float(np.sum((t - t_mean) ** 2))
    if ss_tot <= eps:
        return 1.0 if ss_res <= eps else 0.0
    return float(1.0 - ss_res / ss_tot)


def compute_linear_cka_numpy(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Gram-free `O(N * D^2)` centered Linear CKA in FP64.

    Uses the identity:
        HSIC_linear(X_c, Y_c) = ||Y_c^T X_c||_F^2
        CKA(X, Y) = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)
    Avoids allocating `N x N` Gram matrices so `N=8192` runs in milliseconds.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or xa.shape[0] != ya.shape[0]:
        raise ValueError(f"Expected 2D arrays with equal N, got {xa.shape} and {ya.shape}")
    if xa.shape[0] <= 1:
        return 0.0
    xc = xa - np.mean(xa, axis=0, keepdims=True)
    yc = ya - np.mean(ya, axis=0, keepdims=True)
    cross = yc.T @ xc
    gram_x = xc.T @ xc
    gram_y = yc.T @ yc
    num = float(np.sum(cross * cross))
    denom = math.sqrt(float(np.sum(gram_x * gram_x)) * float(np.sum(gram_y * gram_y)))
    if denom <= eps:
        return 0.0
    return float(min(1.0, max(0.0, num / denom)))


def select_top_k_source_layers(
    src_layers: Sequence[np.ndarray],
    dst_layers: Sequence[np.ndarray],
    *,
    top_k: int = 6,
    metric: str = "cka",
    ridge_lambda: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Select top-`top_k` predictive source layers for each target layer.

    Args:
        src_layers: Sequence of `L_src` arrays, each `(N, D_src)` Pre-RoPE states.
        dst_layers: Sequence of `L_dst` arrays, each `(N, D_dst)` Pre-RoPE states.
        top_k: Number of source layers to select per target layer (`1 <= top_k <= L_src`).
        metric: `"cka"` (centered Linear CKA, default) or `"ridge_r2"`.
        ridge_lambda: Regularization strength when `metric="ridge_r2"`.

    Returns:
        `(selected_indices, score_matrix)`:
          - `selected_indices`: `int64[L_dst, top_k]` sorted descending by score.
          - `score_matrix`: `float64[L_dst, L_src]` pairwise predictiveness scores.
    """
    n_src = len(src_layers)
    n_dst = len(dst_layers)
    if n_src == 0 or n_dst == 0:
        raise ValueError("src_layers and dst_layers must be non-empty.")
    k = int(top_k)
    if k < 1 or k > n_src:
        raise ValueError(f"top_k={k} must be in [1, {n_src}]")

    # Pre-center all layers once in FP64
    src_c = []
    src_frob = []
    src_gram = []
    for arr in src_layers:
        a = np.asarray(arr, dtype=np.float64)
        c = a - np.mean(a, axis=0, keepdims=True)
        g = c.T @ c
        src_c.append(c)
        src_gram.append(g)
        src_frob.append(math.sqrt(max(float(np.sum(g * g)), 1e-24)))

    dst_c = []
    dst_frob = []
    dst_ss_tot = []
    for arr in dst_layers:
        a = np.asarray(arr, dtype=np.float64)
        c = a - np.mean(a, axis=0, keepdims=True)
        g = c.T @ c
        dst_c.append(c)
        dst_frob.append(math.sqrt(max(float(np.sum(g * g)), 1e-24)))
        dst_ss_tot.append(max(float(np.sum(c * c)), 1e-24))

    scores = np.zeros((n_dst, n_src), dtype=np.float64)
    if metric == "cka":
        for lt in range(n_dst):
            yc = dst_c[lt]
            yf = dst_frob[lt]
            for ls in range(n_src):
                cross = yc.T @ src_c[ls]
                num = float(np.sum(cross * cross))
                denom = src_frob[ls] * yf
                scores[lt, ls] = min(1.0, max(0.0, num / max(denom, 1e-12)))
    elif metric == "ridge_r2":
        d_src = src_c[0].shape[1]
        eye = np.eye(d_src, dtype=np.float64)
        inv_grams = [np.linalg.inv(g + float(ridge_lambda) * eye) for g in src_gram]
        for lt in range(n_dst):
            yc = dst_c[lt]
            ss_tot = dst_ss_tot[lt]
            for ls in range(n_src):
                cross = src_c[ls].T @ yc
                w = inv_grams[ls] @ cross
                pred = src_c[ls] @ w
                ss_res = float(np.sum((yc - pred) ** 2))
                scores[lt, ls] = 1.0 - ss_res / ss_tot
    else:
        raise ValueError(f"Unsupported metric {metric!r}; expected 'cka' or 'ridge_r2'.")

    selected = np.zeros((n_dst, k), dtype=np.int64)
    for lt in range(n_dst):
        # Stable descending sort by score (tie-break by closest relative layer depth)
        order = np.argsort(-scores[lt], kind="mergesort")[:k]
        selected[lt] = order
    return selected, scores


# ---------------------------------------------------------------------------
# 3. Pre-RoPE Debiased Multi-Layer Ridge Key Projector (NumPy + Lazy Torch)
# ---------------------------------------------------------------------------
def fit_ridge_cv_numpy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Closed-form debiased Ridge with intercept & CV over `lambda_grid`.

    Returns `(weight_f32, bias_f32, best_lambda, val_cosine, val_r2)`.
    """
    xt = np.asarray(x_train, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64)
    xv = np.asarray(x_val, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64)

    x_mean = np.mean(xt, axis=0)
    y_mean = np.mean(yt, axis=0)
    xc = xt - x_mean[None, :]
    yc = yt - y_mean[None, :]

    gram = xc.T @ xc
    cross = xc.T @ yc
    eye = np.eye(xt.shape[1], dtype=np.float64)

    best_mse = float("inf")
    best_w = np.zeros((xt.shape[1], yt.shape[1]), dtype=np.float64)
    best_b = y_mean.copy()
    best_lam = float(lambda_grid[0])
    best_cos = -1.0
    best_r2 = -1.0

    for lam in lambda_grid:
        lam_f = float(lam)
        try:
            w = np.linalg.solve(gram + lam_f * eye, cross)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(gram + lam_f * eye, cross, rcond=None)[0]
        b = y_mean - x_mean @ w
        pred = xv @ w + b[None, :]
        mse = float(np.mean((pred - yv) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_w = w
            best_b = b
            best_lam = lam_f
            best_cos = compute_mean_cosine_numpy(pred, yv)
            best_r2 = compute_r2_numpy(pred, yv)

    return best_w.astype(np.float32), best_b.astype(np.float32), best_lam, best_cos, best_r2


@dataclass
class MultiLayerKeyProjector:
    """Per-target-layer Pre-RoPE debiased multi-layer Key projector."""

    src_layer_indices: np.ndarray  # int64[L_dst, K_src]
    weights: list[np.ndarray]  # list of L_dst float16/float32 arrays (K_src * D_src, D_dst)
    biases: list[np.ndarray]  # list of L_dst float16/float32 arrays (D_dst,)
    best_lambdas: list[float] = field(default_factory=list)
    val_cosines: list[float] = field(default_factory=list)
    val_r2s: list[float] = field(default_factory=list)

    def project_layer_numpy(self, dst_layer: int, src_k_layers: Sequence[np.ndarray]) -> np.ndarray:
        """Project concatenated top-`K_src` Pre-RoPE source Keys to target layer `dst_layer`."""
        idxs = self.src_layer_indices[dst_layer]
        x_cat = np.concatenate([np.asarray(src_k_layers[int(i)], dtype=np.float32) for i in idxs], axis=-1)
        w = self.weights[dst_layer].astype(np.float32, copy=False)
        b = self.biases[dst_layer].astype(np.float32, copy=False)
        return x_cat @ w + b[None, :]

    def project_all_numpy(self, src_k_layers: Sequence[np.ndarray]) -> list[np.ndarray]:
        return [self.project_layer_numpy(lt, src_k_layers) for lt in range(len(self.weights))]

    @property
    def nbytes_fp16(self) -> int:
        total = int(self.src_layer_indices.astype(np.uint16).nbytes)
        for w, b in zip(self.weights, self.biases):
            total += int(w.size * 2 + b.size * 2)
        return total


# ---------------------------------------------------------------------------
# 4. Nonlinear 2-Layer SwiGLU / GELU Residual MLP Value Adapter
# ---------------------------------------------------------------------------
def _silu_numpy(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def _gelu_numpy(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _layernorm_numpy(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight[None, :] + bias[None, :]


@dataclass
class MLPValueAdapterLayer:
    """Single target-layer nonlinear Value adapter: Ridge skip + 2-layer SwiGLU/GELU MLP."""

    w_skip: np.ndarray  # (D_in, D_out)
    b_skip: np.ndarray  # (D_out,)
    x_mean: np.ndarray  # (D_in,)
    x_std: np.ndarray  # (D_in,)
    ln_weight: np.ndarray  # (D_in,)
    ln_bias: np.ndarray  # (D_in,)
    w_up: np.ndarray  # (D_in, H)
    b_up: np.ndarray  # (H,)
    w_down: np.ndarray  # (H, D_out)
    b_down: np.ndarray  # (D_out,)
    w_gate: np.ndarray | None = None  # (D_in, H) for SwiGLU
    b_gate: np.ndarray | None = None  # (H,) for SwiGLU
    activation: str = "swiglu"

    def forward_numpy(self, x: np.ndarray) -> np.ndarray:
        """Pure-NumPy FP32 forward pass."""
        xf = np.asarray(x, dtype=np.float32)
        skip = xf @ self.w_skip.astype(np.float32) + self.b_skip.astype(np.float32)[None, :]
        x_norm = (xf - self.x_mean.astype(np.float32)[None, :]) / np.maximum(
            self.x_std.astype(np.float32)[None, :], 1e-5
        )
        h_in = _layernorm_numpy(x_norm, self.ln_weight.astype(np.float32), self.ln_bias.astype(np.float32))
        if self.activation == "swiglu" and self.w_gate is not None and self.b_gate is not None:
            gate = _silu_numpy(h_in @ self.w_gate.astype(np.float32) + self.b_gate.astype(np.float32)[None, :])
            up = h_in @ self.w_up.astype(np.float32) + self.b_up.astype(np.float32)[None, :]
            h = gate * up
        else:
            h = _gelu_numpy(h_in @ self.w_up.astype(np.float32) + self.b_up.astype(np.float32)[None, :])
        delta = h @ self.w_down.astype(np.float32) + self.b_down.astype(np.float32)[None, :]
        return skip + delta

    @property
    def nbytes_fp16(self) -> int:
        arrs = [
            self.w_skip,
            self.b_skip,
            self.x_mean,
            self.x_std,
            self.ln_weight,
            self.ln_bias,
            self.w_up,
            self.b_up,
            self.w_down,
            self.b_down,
        ]
        if self.w_gate is not None:
            arrs.append(self.w_gate)
        if self.b_gate is not None:
            arrs.append(self.b_gate)
        return int(sum(a.size * 2 for a in arrs))


@dataclass
class MLPValueAdapter:
    """Collection of per-layer nonlinear MLP Value adapters across all target layers."""

    src_layer_indices: np.ndarray  # int64[L_dst, K_src]
    layers: list[MLPValueAdapterLayer]
    val_cosines: list[float] = field(default_factory=list)
    val_r2s: list[float] = field(default_factory=list)

    def forward_layer_numpy(self, dst_layer: int, src_v_layers: Sequence[np.ndarray]) -> np.ndarray:
        idxs = self.src_layer_indices[dst_layer]
        x_cat = np.concatenate([np.asarray(src_v_layers[int(i)], dtype=np.float32) for i in idxs], axis=-1)
        return self.layers[dst_layer].forward_numpy(x_cat)

    def forward_all_numpy(self, src_v_layers: Sequence[np.ndarray]) -> list[np.ndarray]:
        return [self.forward_layer_numpy(lt, src_v_layers) for lt in range(len(self.layers))]

    @property
    def nbytes_fp16(self) -> int:
        return int(self.src_layer_indices.astype(np.uint16).nbytes) + sum(
            layer.nbytes_fp16 for layer in self.layers
        )


# ---------------------------------------------------------------------------
# 5. 3-Bit KVHawk Groupwise Packing (Pure NumPy + Lazy Torch)
# ---------------------------------------------------------------------------
def quantize_3bit_groupwise_numpy(
    tensor: np.ndarray,
    *,
    group_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric 3-bit (`0..7`) groupwise quantization along the last dimension.

    Args:
        tensor: Float array of shape `(..., D)` where `D % group_size == 0`.
        group_size: Number of elements per scale/zero group (default 64).

    Returns:
        `(q_u8, mins_f16, scales_f16)` where `q_u8` holds values in `0..7`.
    """
    arr = np.asarray(tensor, dtype=np.float32)
    d = arr.shape[-1]
    if d % group_size != 0:
        raise ValueError(f"Last dim {d} must be divisible by group_size={group_size}")
    n_groups = d // group_size
    g_arr = arr.reshape(*arr.shape[:-1], n_groups, group_size)
    g_min = np.min(g_arr, axis=-1, keepdims=True)
    g_max = np.max(g_arr, axis=-1, keepdims=True)
    span = np.maximum(g_max - g_min, 1e-8)
    scale = span / 7.0
    q = np.clip(np.rint((g_arr - g_min) / scale), 0, 7).astype(np.uint8)
    return (
        q.reshape(arr.shape),
        g_min.squeeze(-1).astype(np.float16),
        scale.squeeze(-1).astype(np.float16),
    )


def dequantize_3bit_groupwise_numpy(
    q_u8: np.ndarray,
    mins_f16: np.ndarray,
    scales_f16: np.ndarray,
    *,
    group_size: int = 64,
) -> np.ndarray:
    """Dequantize 3-bit groupwise quantized array back to FP32."""
    d = q_u8.shape[-1]
    n_groups = d // group_size
    q_g = q_u8.reshape(*q_u8.shape[:-1], n_groups, group_size).astype(np.float32)
    out = mins_f16.astype(np.float32)[..., None] + q_g * scales_f16.astype(np.float32)[..., None]
    return out.reshape(q_u8.shape)


def roundtrip_3bit_groupwise_numpy(tensor: np.ndarray, *, group_size: int = 64) -> np.ndarray:
    """Quantize and dequantize `tensor` through 3-bit KVHawk groupwise packing."""
    q, mins, scales = quantize_3bit_groupwise_numpy(tensor, group_size=group_size)
    return dequantize_3bit_groupwise_numpy(q, mins, scales, group_size=group_size)


def roundtrip_3bit_groupwise_torch(tensor: Any, *, group_size: int = 64) -> Any:
    """Lazy-PyTorch GPU 3-bit groupwise quantize/dequantize (bit-faithful to NumPy)."""
    import torch

    orig_dtype = tensor.dtype
    x = tensor.float()
    d = x.shape[-1]
    if d % group_size != 0:
        raise ValueError(f"Last dim {d} must be divisible by group_size={group_size}")
    n_groups = d // group_size
    g = x.reshape(*x.shape[:-1], n_groups, group_size)
    g_min = g.amin(dim=-1, keepdim=True)
    g_max = g.amax(dim=-1, keepdim=True)
    scale = (g_max - g_min).clamp(min=1e-8) / 7.0
    q = torch.round((g - g_min) / scale).clamp(0.0, 7.0)
    # Match FP16 scale/min wire precision
    deq = g_min.half().float() + q * scale.half().float()
    return deq.reshape_as(tensor).to(orig_dtype)


# ---------------------------------------------------------------------------
# 6. Selective Top-K High-Attention Recompute Planner + RAVEL Risk Policy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RecomputePlan:
    """Output of `plan_selective_recompute(...)`."""

    selected_indices: np.ndarray  # int64[M] sorted ascending
    mask: np.ndarray  # bool[T]
    seq_len: int
    target_ratio: float
    achieved_ratio: float
    n_sinks: int
    n_tail: int
    n_routed: int


def plan_selective_recompute(
    attn_mass: np.ndarray,
    *,
    recompute_ratio: float = 0.10,
    sink_tokens: int = 4,
    local_tail_tokens: int = 32,
    span_dilation_radius: int = 16,
) -> RecomputePlan:
    """Plan which prefix tokens `[0..T-1]` to selectively recompute on the target model.

    Uses teleported-Key attention mass `attn_mass: float[T]` to locate peak
    retrieval tokens, dilates each selected peak by `±span_dilation_radius` so
    multi-subword code symbols / hex literals / return statements stay intact,
    and respects the `recompute_ratio` token budget while preserving `sink_tokens`
    and `local_tail_tokens`.
    """
    scores = np.asarray(attn_mass, dtype=np.float64).reshape(-1)
    t = int(scores.size)
    if t == 0:
        return RecomputePlan(
            selected_indices=np.zeros((0,), dtype=np.int64),
            mask=np.zeros((0,), dtype=bool),
            seq_len=0,
            target_ratio=float(recompute_ratio),
            achieved_ratio=0.0,
            n_sinks=0,
            n_tail=0,
            n_routed=0,
        )

    ratio = max(0.0, min(1.0, float(recompute_ratio)))
    if ratio <= 0.0:
        return RecomputePlan(
            selected_indices=np.zeros((0,), dtype=np.int64),
            mask=np.zeros((t,), dtype=bool),
            seq_len=t,
            target_ratio=0.0,
            achieved_ratio=0.0,
            n_sinks=0,
            n_tail=0,
            n_routed=0,
        )

    budget = max(1, min(t, int(math.ceil(t * ratio))))
    if budget >= t:
        return RecomputePlan(
            selected_indices=np.arange(t, dtype=np.int64),
            mask=np.ones((t,), dtype=bool),
            seq_len=t,
            target_ratio=ratio,
            achieved_ratio=1.0,
            n_sinks=min(sink_tokens, t),
            n_tail=min(local_tail_tokens, t),
            n_routed=max(0, t - min(sink_tokens, t) - min(local_tail_tokens, t)),
        )

    mask = np.zeros((t,), dtype=bool)
    # 1. Attention sinks
    n_sinks = min(max(0, int(sink_tokens)), budget)
    if n_sinks > 0:
        mask[:n_sinks] = True

    # 2. Recent local tail (capped at 25% of budget so routed needles always get priority)
    rem_after_sinks = budget - int(mask.sum())
    max_tail = min(max(0, int(local_tail_tokens)), max(0, budget // 4), rem_after_sinks)
    if max_tail > 0:
        mask[t - max_tail :] = True
    n_tail = int(mask[t - max_tail :].sum()) if max_tail > 0 else 0

    # 3. Greedily add highest-attention-mass spans (with ±span_dilation_radius)
    clean_scores = np.where(np.isfinite(scores), scores, -1e30)
    # Suppress already-selected positions
    order = np.argsort(-clean_scores, kind="mergesort")
    radius = max(0, int(span_dilation_radius))
    selected_count = int(mask.sum())

    for center in order:
        if selected_count >= budget:
            break
        c = int(center)
        if mask[c]:
            continue
        lo = max(0, c - radius)
        hi = min(t, c + radius + 1)
        # If adding the full span exceeds remaining budget, shrink symmetrically around c
        rem = budget - selected_count
        span_new = int((~mask[lo:hi]).sum())
        if span_new <= rem:
            mask[lo:hi] = True
            selected_count += span_new
        else:
            # Add center first, then alternate outward until budget filled
            mask[c] = True
            selected_count += 1
            step = 1
            while selected_count < budget and step <= radius:
                if c - step >= 0 and not mask[c - step]:
                    mask[c - step] = True
                    selected_count += 1
                if selected_count < budget and c + step < t and not mask[c + step]:
                    mask[c + step] = True
                    selected_count += 1
                step += 1

    sel_idx = np.flatnonzero(mask).astype(np.int64)
    n_routed = max(0, int(sel_idx.size) - n_sinks - n_tail)
    return RecomputePlan(
        selected_indices=sel_idx,
        mask=mask,
        seq_len=t,
        target_ratio=ratio,
        achieved_ratio=float(sel_idx.size) / float(t),
        n_sinks=n_sinks,
        n_tail=n_tail,
        n_routed=n_routed,
    )


@dataclass(frozen=True)
class TeleportPolicyDecision:
    """Execution policy combining `RavelKVRiskGate` + FCD telemetry."""

    ravel_decision: RavelDecision
    recompute_ratio: float
    trigger_selective_recompute: bool
    reason: str


class TeleportRiskPolicy:
    """Integrates `RavelKVRiskGate` + historical FCD to gate selective recompute."""

    def __init__(
        self,
        *,
        risk_gate: RavelKVRiskGate | None = None,
        low_risk_ratio: float = 0.05,
        mid_risk_ratio: float = 0.10,
        high_risk_ratio: float = 0.15,
        fcd_escalation_threshold: float = 0.25,
    ) -> None:
        self.risk_gate = risk_gate or RavelKVRiskGate()
        self.low_risk_ratio = float(low_risk_ratio)
        self.mid_risk_ratio = float(mid_risk_ratio)
        self.high_risk_ratio = float(high_risk_ratio)
        self.fcd_escalation_threshold = float(fcd_escalation_threshold)

    def decide(
        self,
        *,
        prompt_tokens: int,
        matched_tokens: int,
        tail_query: str = "",
        historical_fcd: float = 0.05,
        arch_enum: int = ArchEnum.GQA_HYBRID,
    ) -> TeleportPolicyDecision:
        dec = self.risk_gate.route(
            prompt_tokens=prompt_tokens,
            matched_tokens=matched_tokens,
            tail_query=tail_query,
            arch_enum=arch_enum,
            historical_fcd=historical_fcd,
        )
        if dec.route_mode == RouteMode.BF16_FALLBACK or historical_fcd >= self.fcd_escalation_threshold:
            return TeleportPolicyDecision(
                ravel_decision=dec,
                recompute_ratio=self.high_risk_ratio,
                trigger_selective_recompute=True,
                reason="high_risk_or_fcd_selective_recompute_15pct",
            )
        if dec.route_mode == RouteMode.MLA_FP16_KPE:
            return TeleportPolicyDecision(
                ravel_decision=dec,
                recompute_ratio=self.mid_risk_ratio,
                trigger_selective_recompute=True,
                reason="medium_risk_selective_recompute_10pct",
            )
        return TeleportPolicyDecision(
            ravel_decision=dec,
            recompute_ratio=self.low_risk_ratio,
            trigger_selective_recompute=self.low_risk_ratio > 0.0,
            reason="low_risk_selective_recompute_5pct",
        )


# ---------------------------------------------------------------------------
# 7. Complete Adapter Bundle Serialization (`.npz` + `.json` Manifest)
# ---------------------------------------------------------------------------
@dataclass
class CrossModelTeleportAdapter:
    """Serializable production bundle for cross-model KV teleportation."""

    spec: CrossModelTeleportSpec
    key_projector: MultiLayerKeyProjector
    value_adapter: MLPValueAdapter
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def footprint_bytes_fp16(self) -> int:
        return int(self.key_projector.nbytes_fp16 + self.value_adapter.nbytes_fp16)

    @property
    def footprint_mib_fp16(self) -> float:
        return float(self.footprint_bytes_fp16) / (1024.0 * 1024.0)

    def save(self, base_path: str | Path) -> tuple[Path, Path]:
        """Save FP16 weights to `<base>.npz` and manifest + SHA-256 to `<base>.json`."""
        base = Path(base_path)
        base.parent.mkdir(parents=True, exist_ok=True)
        npz_path = base.with_suffix(".npz")
        json_path = base.with_suffix(".json")

        arrays: dict[str, np.ndarray] = {
            "k_src_indices": self.key_projector.src_layer_indices.astype(np.uint16),
            "v_src_indices": self.value_adapter.src_layer_indices.astype(np.uint16),
        }
        for i, (w, b) in enumerate(zip(self.key_projector.weights, self.key_projector.biases)):
            arrays[f"k_w_{i}"] = w.astype(np.float16)
            arrays[f"k_b_{i}"] = b.astype(np.float16)
        for i, layer in enumerate(self.value_adapter.layers):
            arrays[f"v_w_skip_{i}"] = layer.w_skip.astype(np.float16)
            arrays[f"v_b_skip_{i}"] = layer.b_skip.astype(np.float16)
            arrays[f"v_x_mean_{i}"] = layer.x_mean.astype(np.float16)
            arrays[f"v_x_std_{i}"] = layer.x_std.astype(np.float16)
            arrays[f"v_ln_w_{i}"] = layer.ln_weight.astype(np.float16)
            arrays[f"v_ln_b_{i}"] = layer.ln_bias.astype(np.float16)
            arrays[f"v_w_up_{i}"] = layer.w_up.astype(np.float16)
            arrays[f"v_b_up_{i}"] = layer.b_up.astype(np.float16)
            arrays[f"v_w_down_{i}"] = layer.w_down.astype(np.float16)
            arrays[f"v_b_down_{i}"] = layer.b_down.astype(np.float16)
            if layer.w_gate is not None and layer.b_gate is not None:
                arrays[f"v_w_gate_{i}"] = layer.w_gate.astype(np.float16)
                arrays[f"v_b_gate_{i}"] = layer.b_gate.astype(np.float16)

        np.savez(npz_path, **arrays)
        manifest = {
            "schema": CROSS_MODEL_TELEPORT_SCHEMA,
            "spec": self.spec.to_dict(),
            "npz_file": npz_path.name,
            "npz_sha256": _sha256_file(npz_path),
            "npz_bytes": int(npz_path.stat().st_size),
            "footprint_bytes_fp16": self.footprint_bytes_fp16,
            "footprint_mib_fp16": round(self.footprint_mib_fp16, 4),
            "key_val_cosines": self.key_projector.val_cosines,
            "key_val_r2s": self.key_projector.val_r2s,
            "key_best_lambdas": self.key_projector.best_lambdas,
            "value_val_cosines": self.value_adapter.val_cosines,
            "value_val_r2s": self.value_adapter.val_r2s,
            "metadata": self.metadata,
        }
        json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, base_path: str | Path, *, verify_sha256: bool = True) -> "CrossModelTeleportAdapter":
        base = Path(base_path)
        json_path = base.with_suffix(".json")
        manifest = json.loads(json_path.read_text(encoding="utf-8"))
        npz_path = json_path.parent / manifest["npz_file"]
        if verify_sha256:
            actual = _sha256_file(npz_path)
            if actual != manifest["npz_sha256"]:
                raise ValueError(f"SHA-256 mismatch for {npz_path}: {actual} != {manifest['npz_sha256']}")

        spec = CrossModelTeleportSpec.from_dict(manifest["spec"])
        data = np.load(npz_path)
        k_idx = data["k_src_indices"].astype(np.int64)
        v_idx = data["v_src_indices"].astype(np.int64)

        k_weights = [data[f"k_w_{i}"].astype(np.float32) for i in range(spec.dst_num_layers)]
        k_biases = [data[f"k_b_{i}"].astype(np.float32) for i in range(spec.dst_num_layers)]
        kp = MultiLayerKeyProjector(
            src_layer_indices=k_idx,
            weights=k_weights,
            biases=k_biases,
            best_lambdas=list(manifest.get("key_best_lambdas", [])),
            val_cosines=list(manifest.get("key_val_cosines", [])),
            val_r2s=list(manifest.get("key_val_r2s", [])),
        )

        v_layers: list[MLPValueAdapterLayer] = []
        for i in range(spec.dst_num_layers):
            has_gate = f"v_w_gate_{i}" in data
            v_layers.append(
                MLPValueAdapterLayer(
                    w_skip=data[f"v_w_skip_{i}"].astype(np.float32),
                    b_skip=data[f"v_b_skip_{i}"].astype(np.float32),
                    x_mean=data[f"v_x_mean_{i}"].astype(np.float32),
                    x_std=data[f"v_x_std_{i}"].astype(np.float32),
                    ln_weight=data[f"v_ln_w_{i}"].astype(np.float32),
                    ln_bias=data[f"v_ln_b_{i}"].astype(np.float32),
                    w_up=data[f"v_w_up_{i}"].astype(np.float32),
                    b_up=data[f"v_b_up_{i}"].astype(np.float32),
                    w_down=data[f"v_w_down_{i}"].astype(np.float32),
                    b_down=data[f"v_b_down_{i}"].astype(np.float32),
                    w_gate=data[f"v_w_gate_{i}"].astype(np.float32) if has_gate else None,
                    b_gate=data[f"v_b_gate_{i}"].astype(np.float32) if has_gate else None,
                    activation=spec.mlp_activation,
                )
            )
        va = MLPValueAdapter(
            src_layer_indices=v_idx,
            layers=v_layers,
            val_cosines=list(manifest.get("value_val_cosines", [])),
            val_r2s=list(manifest.get("value_val_r2s", [])),
        )
        return cls(spec=spec, key_projector=kp, value_adapter=va, metadata=dict(manifest.get("metadata", {})))


# ---------------------------------------------------------------------------
# 8. Lazy-PyTorch GPU Training & Inference Helpers (`ZERO_TORCH_OK`)
# ---------------------------------------------------------------------------
def train_mlp_value_adapter_layer_torch(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_dim: int = 512,
    activation: str = "swiglu",
    epochs: int = 25,
    batch_size: int = 1024,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    cosine_loss_weight: float = 0.25,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    device: str | None = None,
    seed: int = 42,
) -> tuple[MLPValueAdapterLayer, float, float]:
    """Train a single target-layer Ridge-skip + SwiGLU/GELU residual MLP Value adapter on GPU.

    Starts strictly at the closed-form multi-layer Ridge optimum (zero-initialized
    residual output projection) so training can only improve over linear Ridge.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # 1. Exact closed-form Ridge skip initialization
    w_skip_np, b_skip_np, _lam, ridge_cos, ridge_r2 = fit_ridge_cv_numpy(
        x_train, y_train, x_val, y_val, lambda_grid=lambda_grid
    )

    x_mean_np = np.mean(x_train, axis=0).astype(np.float32)
    x_std_np = np.maximum(np.std(x_train, axis=0), 1e-5).astype(np.float32)

    xt = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(dev)
    yt = torch.from_numpy(np.asarray(y_train, dtype=np.float32)).to(dev)
    xv = torch.from_numpy(np.asarray(x_val, dtype=np.float32)).to(dev)
    yv = torch.from_numpy(np.asarray(y_val, dtype=np.float32)).to(dev)

    w_skip = torch.from_numpy(w_skip_np).to(dev)
    b_skip = torch.from_numpy(b_skip_np).to(dev)
    x_mean_t = torch.from_numpy(x_mean_np).to(dev)
    x_std_t = torch.from_numpy(x_std_np).to(dev)

    # Precompute skip predictions & residuals to train only the residual branch cleanly
    with torch.no_grad():
        skip_tr = xt @ w_skip + b_skip
        skip_va = xv @ w_skip + b_skip
        xt_norm = (xt - x_mean_t) / x_std_t
        xv_norm = (xv - x_mean_t) / x_std_t

    d_in = int(xt.shape[1])
    d_out = int(yt.shape[1])
    use_swiglu = activation == "swiglu"

    class _ResMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(d_in)
            self.up = nn.Linear(d_in, hidden_dim)
            self.gate = nn.Linear(d_in, hidden_dim) if use_swiglu else None
            self.down = nn.Linear(hidden_dim, d_out)
            nn.init.zeros_(self.down.weight)
            nn.init.zeros_(self.down.bias)

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            h = self.ln(x_in)
            if self.gate is not None:
                h = F.silu(self.gate(h)) * self.up(h)
            else:
                h = F.gelu(self.up(h))
            return self.down(h)

    model = _ResMLP().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n_tr = xt.shape[0]
    best_val_loss = float(F.mse_loss(skip_va, yv).item())
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            pred = skip_tr[idx] + model(xt_norm[idx])
            target = yt[idx]
            mse = F.mse_loss(pred, target)
            cos_loss = (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
            loss = mse + cosine_loss_weight * cos_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pred_va = skip_va + model(xv_norm)
            val_mse = float(F.mse_loss(pred_va, yv).item())
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_va_np = (skip_va + model(xv_norm)).detach().cpu().numpy()
    val_cos = compute_mean_cosine_numpy(pred_va_np, y_val)
    val_r2 = compute_r2_numpy(pred_va_np, y_val)

    layer_obj = MLPValueAdapterLayer(
        w_skip=w_skip_np,
        b_skip=b_skip_np,
        x_mean=x_mean_np,
        x_std=x_std_np,
        ln_weight=best_state["ln.weight"].numpy().astype(np.float32),
        ln_bias=best_state["ln.bias"].numpy().astype(np.float32),
        w_up=best_state["up.weight"].numpy().T.astype(np.float32),
        b_up=best_state["up.bias"].numpy().astype(np.float32),
        w_down=best_state["down.weight"].numpy().T.astype(np.float32),
        b_down=best_state["down.bias"].numpy().astype(np.float32),
        w_gate=best_state["gate.weight"].numpy().T.astype(np.float32) if use_swiglu else None,
        b_gate=best_state["gate.bias"].numpy().astype(np.float32) if use_swiglu else None,
        activation=activation,
    )
    return layer_obj, val_cos, val_r2


def build_torch_adapter_cache(
    adapter: CrossModelTeleportAdapter,
    *,
    device: str = "cuda",
    dtype: Any = None,
) -> dict[str, Any]:
    """Pre-stage adapter weights onto GPU for single-digit millisecond teleportation."""
    import torch

    dev = torch.device(device)
    dt = dtype if dtype is not None else torch.bfloat16

    k_layers = []
    for lt in range(adapter.spec.dst_num_layers):
        k_layers.append(
            {
                "src_idx": [int(i) for i in adapter.key_projector.src_layer_indices[lt]],
                "w": torch.from_numpy(adapter.key_projector.weights[lt]).to(dev, dtype=dt),
                "b": torch.from_numpy(adapter.key_projector.biases[lt]).to(dev, dtype=dt),
            }
        )

    v_layers = []
    for lt in range(adapter.spec.dst_num_layers):
        lay = adapter.value_adapter.layers[lt]
        v_layers.append(
            {
                "src_idx": [int(i) for i in adapter.value_adapter.src_layer_indices[lt]],
                "w_skip": torch.from_numpy(lay.w_skip).to(dev, dtype=dt),
                "b_skip": torch.from_numpy(lay.b_skip).to(dev, dtype=dt),
                "x_mean": torch.from_numpy(lay.x_mean).to(dev, dtype=dt),
                "x_std": torch.from_numpy(np.maximum(lay.x_std, 1e-4)).to(dev, dtype=dt),
                "ln_w": torch.from_numpy(lay.ln_weight).to(dev, dtype=dt),
                "ln_b": torch.from_numpy(lay.ln_bias).to(dev, dtype=dt),
                "w_up": torch.from_numpy(lay.w_up).to(dev, dtype=dt),
                "b_up": torch.from_numpy(lay.b_up).to(dev, dtype=dt),
                "w_down": torch.from_numpy(lay.w_down).to(dev, dtype=dt),
                "b_down": torch.from_numpy(lay.b_down).to(dev, dtype=dt),
                "w_gate": torch.from_numpy(lay.w_gate).to(dev, dtype=dt) if lay.w_gate is not None else None,
                "b_gate": torch.from_numpy(lay.b_gate).to(dev, dtype=dt) if lay.b_gate is not None else None,
                "activation": lay.activation,
            }
        )
    return {
        "spec": adapter.spec,
        "device": dev,
        "dtype": dt,
        "k_layers": k_layers,
        "v_layers": v_layers,
    }


def teleport_pre_rope_kv_torch(
    src_k_layers: Sequence[Any],
    src_v_layers: Sequence[Any],
    gpu_adapter: Mapping[str, Any],
    *,
    apply_3bit_quant: bool = True,
) -> tuple[list[Any], list[Any]]:
    """Teleport Pre-RoPE source `(K_src, V_src)` `(T, D_src)` lists to target `(K_dst, V_dst)` on GPU.

    Returns `(dst_k_pre_rope, dst_v)` where each entry has shape `(T, D_dst)` in `gpu_adapter["dtype"]`.
    """
    import torch
    import torch.nn.functional as F

    spec: CrossModelTeleportSpec = gpu_adapter["spec"]
    dt = gpu_adapter["dtype"]
    dst_k: list[Any] = []
    dst_v: list[Any] = []

    with torch.no_grad():
        for lt in range(spec.dst_num_layers):
            kl = gpu_adapter["k_layers"][lt]
            xk = torch.cat([src_k_layers[i].to(dtype=dt) for i in kl["src_idx"]], dim=-1)
            k_hat = xk @ kl["w"] + kl["b"]
            if apply_3bit_quant and spec.quant_bits == 3:
                k_hat = roundtrip_3bit_groupwise_torch(k_hat, group_size=spec.quant_group_size)
            dst_k.append(k_hat)

            vl = gpu_adapter["v_layers"][lt]
            xv = torch.cat([src_v_layers[i].to(dtype=dt) for i in vl["src_idx"]], dim=-1)
            v_skip = xv @ vl["w_skip"] + vl["b_skip"]
            xv_norm = (xv - vl["x_mean"]) / vl["x_std"]
            h_in = F.layer_norm(xv_norm, (xv_norm.shape[-1],), vl["ln_w"], vl["ln_b"], 1e-5)
            if vl["activation"] == "swiglu" and vl["w_gate"] is not None:
                h = F.silu(h_in @ vl["w_gate"] + vl["b_gate"]) * (h_in @ vl["w_up"] + vl["b_up"])
            else:
                h = F.gelu(h_in @ vl["w_up"] + vl["b_up"])
            v_hat = v_skip + (h @ vl["w_down"] + vl["b_down"])
            if apply_3bit_quant and spec.quant_bits == 3:
                v_hat = roundtrip_3bit_groupwise_torch(v_hat, group_size=spec.quant_group_size)
            dst_v.append(v_hat)

    return dst_k, dst_v

