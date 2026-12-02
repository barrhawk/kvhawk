"""KVHawk v0.8.3 — FAS-KV `O(d)` Pre-RoPE Scorer & `FAS1` `.kvimage` TLV Header (`KVH-132`).

Implements Module B (arXiv:2611.40486v1, "A Shared Future-Attention Direction in Key Space
for KV Cache Compression"):
  1. Backward-compatible `.kvimage` TLV extension (`b"FAS1"`):
     Stores `w_fas_can: float16[n_layers, n_kv_heads, head_dim]` (~120 KiB for Gemma-4 26B-A4B)
     and optional `token_fas_q8: uint8[n_chunks, chunk_len]` (1 B/tok), readable via zero-copy
     `np.memmap` with CRC-32 payload integrity verification.
  2. `O(d)` Boundary RoPE Transport & `O(T d)` Token Scoring:
     Transport `w_FAS[l,h](T) = R(T) * w_FAS_can[l,h]` once at boundary `T` (rotating only the
     proportional RoPE dims `[0:rope_dim]` on Gemma-4 and leaving NoPE dims `[rope_dim:d]`
     untouched), then score every token via:
       `s[l,h,i] = gamma * dot(k_post[l,h,i], w_FAS[l,h](T)) + log(||v[l,h,i]||_2 + eps)`
     On Gemma-4 `K == V` global layers (`k_eq_v=True`), `||v||_2` is constant after RMSNorm,
     so the `log(||v||_2 + eps)` term cancels in Top-K ranking -> single FP16 dot product.
  3. Selective Span Propagation (SSP, §4.4):
     Propagates token scores across contiguous subwords belonging to the same lexical word or
     AST identifier so 50–70% eviction never fragments multi-subword symbols.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Pure Python stdlib + NumPy ONLY. NEVER imports `torch`, `triton`, or `transformers`.
"""
from __future__ import annotations

import os
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

FAS1_MAGIC: bytes = b"FAS1"
FAS1_VERSION: int = 1
FAS1_SCHEMA: str = "kvhawk.fas_kv_header/v1"

# Header bit flags
FAS1_FLAG_HAS_TOKEN_Q8: int = 1 << 0
FAS1_FLAG_K_EQ_V_FAST_PATH: int = 1 << 1
FAS1_FLAG_SSP_APPLIED: int = 1 << 2

# Header struct: <4sHHHHHHHHII I  -> 4 + 16 + 12 = 32 bytes fixed header (8-byte aligned!)
_FAS1_HEADER_STRUCT = struct.Struct("<4sHHHHHHHHIII")
FAS1_HEADER_SIZE: int = _FAS1_HEADER_STRUCT.size  # 32 bytes

DEFAULT_FAS_GAMMA: float = 0.1
DEFAULT_FAS_EPS: float = 1e-6
DEFAULT_FAS_K_SINK: int = 4

_IDENT_CONT_RE = re.compile(r"^[A-Za-z0-9_]+$")


@dataclass(frozen=True)
class FAS1Header:
    """Parsed `FAS1` TLV header & array views (zero-copy when backed by `np.memmap`)."""

    version: int
    flags: int
    n_layers: int
    n_kv_heads: int
    head_dim: int
    rope_dim: int
    gamma: float
    k_sink: int
    n_chunks: int
    chunk_len: int
    payload_crc32: int
    w_fas_can: np.ndarray  # float16[n_layers, n_kv_heads, head_dim]
    token_fas_q8: np.ndarray | None = None  # uint8[n_chunks, chunk_len]
    q8_min: np.ndarray | None = None  # float32[n_chunks]
    q8_scale: np.ndarray | None = None  # float32[n_chunks]

    @property
    def has_token_q8(self) -> bool:
        return bool(self.flags & FAS1_FLAG_HAS_TOKEN_Q8) and self.token_fas_q8 is not None

    @property
    def k_eq_v_fast_path(self) -> bool:
        return bool(self.flags & FAS1_FLAG_K_EQ_V_FAST_PATH)

    @property
    def ssp_applied(self) -> bool:
        return bool(self.flags & FAS1_FLAG_SSP_APPLIED)

    @property
    def w_fas_bytes(self) -> int:
        return int(self.w_fas_can.nbytes)

    def dequantize_token_scores(self) -> np.ndarray | None:
        """Dequantize `uint8[n_chunks, chunk_len]` back to FP32 scores."""
        if self.token_fas_q8 is None or self.q8_min is None or self.q8_scale is None:
            return None
        return (
            self.q8_min[:, None].astype(np.float32)
            + self.token_fas_q8.astype(np.float32) * self.q8_scale[:, None].astype(np.float32)
        )


def quantize_token_scores_q8(
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize FP32 per-chunk token scores `[n_chunks, chunk_len]` to 1 B/tok uint8."""
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"scores must be 1D or 2D, got shape {arr.shape}")
    finite = np.where(np.isfinite(arr), arr, np.nan)
    s_min = np.nanmin(finite, axis=-1)
    s_max = np.nanmax(finite, axis=-1)
    s_min = np.where(np.isfinite(s_min), s_min, 0.0).astype(np.float32)
    s_max = np.where(np.isfinite(s_max), s_max, 1.0).astype(np.float32)
    span = np.maximum(s_max - s_min, 1e-8).astype(np.float32)
    scale = (span / 255.0).astype(np.float32)
    clipped = np.where(np.isfinite(arr), arr, s_max[:, None])
    q8 = np.clip(np.rint((clipped - s_min[:, None]) / scale[:, None]), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(q8), np.ascontiguousarray(s_min), np.ascontiguousarray(scale)


def serialize_fas1_tlv(
    w_fas_can: np.ndarray,
    *,
    rope_dim: int | None = None,
    gamma: float = DEFAULT_FAS_GAMMA,
    k_sink: int = DEFAULT_FAS_K_SINK,
    k_eq_v_fast_path: bool = False,
    ssp_applied: bool = False,
    token_scores_f32: np.ndarray | None = None,
    token_fas_q8: np.ndarray | None = None,
    q8_min: np.ndarray | None = None,
    q8_scale: np.ndarray | None = None,
) -> bytes:
    """Serialize `w_fas_can` (and optional 1 B/tok `token_fas_q8`) into a `FAS1` TLV blob."""
    w16 = np.ascontiguousarray(np.asarray(w_fas_can, dtype=np.float16))
    if w16.ndim != 3:
        raise ValueError(f"w_fas_can must have shape (n_layers, n_kv_heads, head_dim), got {w16.shape}")
    n_layers, n_kv_heads, head_dim = (int(w16.shape[0]), int(w16.shape[1]), int(w16.shape[2]))
    r_dim = head_dim if rope_dim is None else int(rope_dim)
    if not (0 <= r_dim <= head_dim) or (r_dim % 2 != 0):
        raise ValueError(f"rope_dim={r_dim} must be even and in [0, {head_dim}]")

    flags = 0
    if k_eq_v_fast_path:
        flags |= FAS1_FLAG_K_EQ_V_FAST_PATH
    if ssp_applied:
        flags |= FAS1_FLAG_SSP_APPLIED

    n_chunks = 0
    chunk_len = 0
    payload_parts: list[bytes] = [w16.tobytes()]

    if token_scores_f32 is not None and token_fas_q8 is None:
        token_fas_q8, q8_min, q8_scale = quantize_token_scores_q8(token_scores_f32)

    if token_fas_q8 is not None:
        q8_arr = np.ascontiguousarray(np.asarray(token_fas_q8, dtype=np.uint8))
        if q8_arr.ndim != 2:
            raise ValueError(f"token_fas_q8 must be 2D (n_chunks, chunk_len), got {q8_arr.shape}")
        n_chunks, chunk_len = int(q8_arr.shape[0]), int(q8_arr.shape[1])
        mn = (
            np.zeros((n_chunks,), dtype=np.float32)
            if q8_min is None
            else np.ascontiguousarray(np.asarray(q8_min, dtype=np.float32))
        )
        sc = (
            np.ones((n_chunks,), dtype=np.float32)
            if q8_scale is None
            else np.ascontiguousarray(np.asarray(q8_scale, dtype=np.float32))
        )
        if mn.shape != (n_chunks,) or sc.shape != (n_chunks,):
            raise ValueError(f"q8_min/q8_scale must have shape ({n_chunks},), got {mn.shape}, {sc.shape}")
        flags |= FAS1_FLAG_HAS_TOKEN_Q8
        payload_parts.extend([q8_arr.tobytes(), mn.tobytes(), sc.tobytes()])

    payload = b"".join(payload_parts)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    gamma_u16 = int(np.array([gamma], dtype=np.float16).view(np.uint16)[0])
    hdr = _FAS1_HEADER_STRUCT.pack(
        FAS1_MAGIC,
        FAS1_VERSION,
        flags,
        n_layers,
        n_kv_heads,
        head_dim,
        r_dim,
        gamma_u16,
        int(k_sink),
        n_chunks,
        chunk_len,
        crc,
    )
    return hdr + payload


def parse_fas1_tlv(
    buf: bytes | bytearray | memoryview | np.ndarray,
    *,
    verify_crc: bool = True,
) -> FAS1Header:
    """Parse a `FAS1` TLV buffer (supports zero-copy `np.memmap` / `memoryview`)."""
    mv = memoryview(buf).cast("B")
    if len(mv) < FAS1_HEADER_SIZE:
        raise ValueError(f"FAS1 buffer too small: {len(mv)} < {FAS1_HEADER_SIZE}")
    (
        magic,
        version,
        flags,
        n_layers,
        n_kv_heads,
        head_dim,
        rope_dim,
        gamma_u16,
        k_sink,
        n_chunks,
        chunk_len,
        expected_crc,
    ) = _FAS1_HEADER_STRUCT.unpack_from(mv, 0)

    if magic != FAS1_MAGIC:
        raise ValueError(f"Invalid FAS1 magic: {magic!r} != {FAS1_MAGIC!r}")
    if version != FAS1_VERSION:
        raise ValueError(f"Unsupported FAS1 version: {version} != {FAS1_VERSION}")

    w_count = int(n_layers) * int(n_kv_heads) * int(head_dim)
    w_bytes = w_count * 2  # float16
    has_q8 = bool(flags & FAS1_FLAG_HAS_TOKEN_Q8)
    q8_bytes = int(n_chunks) * int(chunk_len) if has_q8 else 0
    stats_bytes = int(n_chunks) * 4 * 2 if has_q8 else 0  # min + scale fp32
    expected_total = FAS1_HEADER_SIZE + w_bytes + q8_bytes + stats_bytes
    if len(mv) < expected_total:
        raise ValueError(f"Truncated FAS1 payload: {len(mv)} < {expected_total}")

    payload_view = mv[FAS1_HEADER_SIZE:expected_total]
    if verify_crc:
        actual_crc = zlib.crc32(payload_view) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"FAS1 CRC32 mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}")

    off = FAS1_HEADER_SIZE
    w_arr = np.frombuffer(mv, dtype=np.float16, count=w_count, offset=off).reshape(
        (int(n_layers), int(n_kv_heads), int(head_dim))
    )
    off += w_bytes

    token_q8: np.ndarray | None = None
    q8_min: np.ndarray | None = None
    q8_scale: np.ndarray | None = None
    if has_q8:
        token_q8 = np.frombuffer(mv, dtype=np.uint8, count=q8_bytes, offset=off).reshape(
            (int(n_chunks), int(chunk_len))
        )
        off += q8_bytes
        q8_min = np.frombuffer(mv, dtype=np.float32, count=int(n_chunks), offset=off)
        off += int(n_chunks) * 4
        q8_scale = np.frombuffer(mv, dtype=np.float32, count=int(n_chunks), offset=off)

    gamma = float(np.array([gamma_u16], dtype=np.uint16).view(np.float16)[0])
    return FAS1Header(
        version=int(version),
        flags=int(flags),
        n_layers=int(n_layers),
        n_kv_heads=int(n_kv_heads),
        head_dim=int(head_dim),
        rope_dim=int(rope_dim),
        gamma=gamma,
        k_sink=int(k_sink),
        n_chunks=int(n_chunks),
        chunk_len=int(chunk_len),
        payload_crc32=int(expected_crc),
        w_fas_can=w_arr,
        token_fas_q8=token_q8,
        q8_min=q8_min,
        q8_scale=q8_scale,
    )


def write_fas1_file(path: str | Path, blob: bytes) -> Path:
    """Atomically write a `FAS1` TLV blob to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, p)
    return p


def mmap_fas1_file(path: str | Path, *, verify_crc: bool = True) -> tuple[FAS1Header, np.memmap]:
    """Open a `FAS1` TLV file via read-only `np.memmap` with zero-copy array views."""
    mm = np.memmap(str(path), dtype=np.uint8, mode="r")
    hdr = parse_fas1_tlv(mm, verify_crc=verify_crc)
    return hdr, mm


# ---------------------------------------------------------------------------
# O(d) Boundary RoPE Transport & O(T d) Token Scoring (Pure NumPy)
# ---------------------------------------------------------------------------
def _rope_cos_sin(pos: float, rope_dim: int, theta: float = 1_000_000.0) -> tuple[np.ndarray, np.ndarray]:
    half = rope_dim // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim)))
    angles = float(pos) * inv_freq
    return np.cos(angles), np.sin(angles)


def apply_partial_rope_vectors(
    x: np.ndarray,
    pos: float,
    *,
    rope_dim: int | None = None,
    theta: float = 1_000_000.0,
    inverse: bool = False,
) -> np.ndarray:
    """Apply `R(pos)` (or `R(pos)^-1` when `inverse=True`) along the last dim of `x`.

    Supports partial/proportional RoPE (e.g. Gemma-4 `rope_dim=128` of `head_dim=512`,
    leaving trailing NoPE dims `[128:512]` exact identity). Uses NeoX half-split convention
    `(x1, x2) -> (x1*cos - x2*sin, x1*sin + x2*cos)`.
    """
    arr = np.asarray(x, dtype=np.float64)
    d = int(arr.shape[-1])
    r_dim = d if rope_dim is None else int(rope_dim)
    if r_dim == 0:
        return arr.astype(x.dtype, copy=True)
    if r_dim < 0 or r_dim > d or (r_dim % 2 != 0):
        raise ValueError(f"rope_dim={r_dim} must be even and in [0, {d}]")

    half = r_dim // 2
    cos_a, sin_a = _rope_cos_sin(-float(pos) if inverse else float(pos), r_dim, theta=theta)
    out = arr.copy()
    x1 = arr[..., :half]
    x2 = arr[..., half:r_dim]
    out[..., :half] = x1 * cos_a - x2 * sin_a
    out[..., half:r_dim] = x1 * sin_a + x2 * cos_a
    return out.astype(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float32, copy=False)


def transport_w_fas_to_boundary(
    w_fas_can: np.ndarray,
    boundary_pos: int | float,
    *,
    rope_dim: int | None = None,
    theta: float = 1_000_000.0,
) -> np.ndarray:
    """O(d) boundary transport: `w_FAS[l,h](T) = R(T) * w_FAS_can[l,h]`."""
    w32 = np.asarray(w_fas_can, dtype=np.float32)
    return apply_partial_rope_vectors(w32, float(boundary_pos), rope_dim=rope_dim, theta=theta, inverse=False)


def score_tokens_fas_kv(
    k_post: np.ndarray,
    w_fas_boundary: np.ndarray,
    *,
    v: np.ndarray | None = None,
    gamma: float = DEFAULT_FAS_GAMMA,
    eps: float = DEFAULT_FAS_EPS,
    k_sink: int = DEFAULT_FAS_K_SINK,
    k_eq_v: bool = False,
) -> np.ndarray:
    """Compute FAS-KV token importance scores in `O(T d)` (arXiv:2611.40486v1 §4.2).

    Args:
        k_post: Post-RoPE keys of shape `(L, H_kv, T, D)` or `(H_kv, T, D)` or `(T, D)`.
        w_fas_boundary: Boundary-transported direction matching leading dims of `k_post`
            (e.g. `(L, H_kv, D)` or `(H_kv, D)` or `(D,)`).
        v: Optional value tensor of same shape as `k_post`. Ignored when `k_eq_v=True`.
        gamma: Direction weight (default `0.1`).
        eps: Numerical stabilizer inside `log(||v||_2 + eps)`.
        k_sink: Number of leading sink tokens permanently pinned (`+inf`).
        k_eq_v: Gemma-4 `K == V` fast path (omits constant `log(||v||_2 + eps)`).

    Returns:
        FP32 score array of shape `k_post.shape[:-1]` (e.g. `(L, H_kv, T)`).
    """
    k32 = np.asarray(k_post, dtype=np.float32)
    w32 = np.asarray(w_fas_boundary, dtype=np.float32)
    dots = np.einsum("...td,...d->...t", k32, w32, optimize=True).astype(np.float32)
    scores = float(gamma) * dots

    if not k_eq_v and v is not None:
        v32 = np.asarray(v, dtype=np.float32)
        v_norm = np.linalg.norm(v32, axis=-1)
        scores = scores + np.log(v_norm + float(eps)).astype(np.float32)

    t_len = int(scores.shape[-1])
    pin = min(max(0, int(k_sink)), t_len)
    if pin > 0:
        scores = scores.copy()
        scores[..., :pin] = np.float32(np.inf)
    return scores


def calibrate_w_fas_can(
    k_post_samples: Sequence[np.ndarray],
    future_attn_samples: Sequence[np.ndarray],
    boundary_positions: Sequence[int | float],
    *,
    rope_dim: int | None = None,
    theta: float = 1_000_000.0,
    ridge_lambda: float = 1e-2,
    delta: float = 1e-6,
) -> np.ndarray:
    """Offline calibration of `w_FAS_can` in boundary-canonicalized key space (arXiv:2611.40486v1 §3.2–4.1).

    For each sample `s` with post-RoPE keys `k_post_samples[s]` of shape `(L, H_kv, T_s, D)`,
    cumulative future attention `future_attn_samples[s]` of shape `(L, H_kv, T_s)`, and
    boundary position `T_s = boundary_positions[s]`:
      1. Canonicalize keys: `k_can = R(T_s)^-1 * k_post`.
      2. Target: centered log cumulative attention `y = log(alpha + delta) - mean(log(alpha + delta))`.
      3. Solve ridge regression `(K_can^T K_can + lambda I) w_s = K_can^T y` per `(l, h)`.
      4. Average unit-normalized per-sample directions and re-normalize to unit length -> `w_FAS_can`.
    """
    n_samples = len(k_post_samples)
    if n_samples == 0 or len(future_attn_samples) != n_samples or len(boundary_positions) != n_samples:
        raise ValueError("k_post_samples, future_attn_samples, and boundary_positions must be non-empty and equal length")

    k0 = np.asarray(k_post_samples[0], dtype=np.float32)
    if k0.ndim != 4:
        raise ValueError(f"Each k_post sample must have shape (L, H_kv, T, D), got {k0.shape}")
    n_layers, n_kv_heads, _, d = k0.shape
    w_sum = np.zeros((n_layers, n_kv_heads, d), dtype=np.float64)
    eye_d = float(ridge_lambda) * np.eye(d, dtype=np.float64)

    for s in range(n_samples):
        ks = np.asarray(k_post_samples[s], dtype=np.float64)
        al = np.asarray(future_attn_samples[s], dtype=np.float64)
        t_pos = float(boundary_positions[s])
        k_can = apply_partial_rope_vectors(ks, t_pos, rope_dim=rope_dim, theta=theta, inverse=True).astype(np.float64)
        y = np.log(np.maximum(al, 0.0) + float(delta))
        y = y - np.mean(y, axis=-1, keepdims=True)
        for li in range(n_layers):
            for hi in range(n_kv_heads):
                X = k_can[li, hi]  # (T, D)
                yi = y[li, hi]  # (T,)
                gram = X.T @ X + eye_d
                rhs = X.T @ yi
                w_s = np.linalg.solve(gram, rhs)
                nrm = float(np.linalg.norm(w_s))
                if nrm > 1e-12:
                    w_sum[li, hi] += w_s / nrm

    w_mean = w_sum / float(n_samples)
    norms = np.linalg.norm(w_mean, axis=-1, keepdims=True)
    w_can = np.where(norms > 1e-12, w_mean / np.maximum(norms, 1e-12), 0.0)
    return w_can.astype(np.float16)


# ---------------------------------------------------------------------------
# Selective Span Propagation (SSP, arXiv:2611.40486v1 §4.4)
# ---------------------------------------------------------------------------
def build_lexical_spans(tokens: Sequence[str]) -> list[tuple[int, int]]:
    """Group contiguous subword tokens belonging to the same lexical word or AST identifier.

    Handles SentencePiece (`▁`), GPT-2/BPE (`Ġ`), WordPiece (`##`), and raw identifier runs
    so multi-subword identifiers (e.g. `['calculate', '_kv', '_bias']` or `['▁compute', 'Hash']`)
    form single unbroken `[start, end)` spans.
    """
    n = len(tokens)
    if n == 0:
        return []
    spans: list[tuple[int, int]] = []
    cur_start = 0

    def _is_continuation(prev_tok: str, tok: str) -> bool:
        if not tok:
            return False
        if tok.startswith("##"):
            return True
        if tok[0] in (" ", "\t", "\n", "\r", "\u2581", "\u0120"):
            return False
        prev_clean = prev_tok.lstrip(" \t\n\r\u2581\u0120#")
        tok_clean = tok.lstrip("#")
        if prev_clean and tok_clean and _IDENT_CONT_RE.match(prev_clean) and _IDENT_CONT_RE.match(tok_clean):
            return True
        return False

    for i in range(1, n):
        if not _is_continuation(str(tokens[i - 1]), str(tokens[i])):
            spans.append((cur_start, i))
            cur_start = i
    spans.append((cur_start, n))
    return spans


def apply_selective_span_propagation(
    scores: np.ndarray,
    spans: Sequence[tuple[int, int]],
    *,
    mode: str = "max",
) -> np.ndarray:
    """Propagate token scores across each `[start, end)` lexical/AST span (SSP).

    Prevents partial-word or partial-identifier fragmentation under 50–70% eviction.
    Supports 1D `(T,)` or N-D `(..., T)` score arrays.
    """
    if mode not in ("max", "mean"):
        raise ValueError(f"Unsupported SSP mode={mode!r}; expected 'max' or 'mean'")
    out = np.array(scores, dtype=np.float32, copy=True)
    t_len = int(out.shape[-1])
    for start, end in spans:
        s = max(0, int(start))
        e = min(t_len, int(end))
        if e - s <= 1:
            continue
        seg = out[..., s:e]
        if mode == "max":
            val = np.max(seg, axis=-1, keepdims=True)
        else:
            val = np.mean(seg, axis=-1, keepdims=True)
        out[..., s:e] = val
    return out


def select_fas_kv_keep_indices(
    scores: np.ndarray,
    *,
    evict_ratio: float,
    k_sink: int = DEFAULT_FAS_K_SINK,
    spans: Sequence[tuple[int, int]] | None = None,
    ssp_mode: str = "max",
) -> np.ndarray:
    """Select sorted surviving token indices after FAS-KV (+ optional SSP) eviction.

    Args:
        scores: 1D `(T,)` or multi-layer/head `(..., T)` score array (averaged over leading
            axes if >1D after finite clipping).
        evict_ratio: Fraction of tokens to evict in `[0.0, 0.95]` (e.g. `0.50` or `0.70`).
        k_sink: Number of leading sink tokens permanently kept.
        spans: Optional lexical/AST spans for Selective Span Propagation.
        ssp_mode: `"max"` (default) or `"mean"`.

    Returns:
        Sorted 1D `int64` array of surviving token indices in `[0, T)`.
    """
    if not (0.0 <= float(evict_ratio) < 1.0):
        raise ValueError(f"evict_ratio must be in [0.0, 1.0), got {evict_ratio}")
    arr = np.asarray(scores, dtype=np.float32)
    t_len = int(arr.shape[-1])
    if t_len == 0:
        return np.empty((0,), dtype=np.int64)

    if arr.ndim > 1:
        # Preserve +inf sink pins while averaging finite scores across layers/heads
        any_inf = np.any(np.isposinf(arr), axis=tuple(range(arr.ndim - 1)))
        finite_vals = np.where(np.isfinite(arr), arr, 0.0)
        finite_cnt = np.maximum(np.sum(np.isfinite(arr), axis=tuple(range(arr.ndim - 1))), 1)
        agg = (np.sum(finite_vals, axis=tuple(range(arr.ndim - 1))) / finite_cnt).astype(np.float32)
        agg = np.where(any_inf, np.float32(np.inf), agg)
    else:
        agg = arr.copy()

    if spans is not None:
        agg = apply_selective_span_propagation(agg, spans, mode=ssp_mode)

    pin = min(max(0, int(k_sink)), t_len)
    if pin > 0:
        agg[:pin] = np.float32(np.inf)

    n_keep = max(pin, int(round(t_len * (1.0 - float(evict_ratio)))))
    n_keep = min(t_len, max(1, n_keep))
    # Stable top-k via descending argsort
    order = np.argsort(-agg, kind="mergesort")
    kept = np.sort(order[:n_keep]).astype(np.int64)
    return kept


__all__ = [
    "DEFAULT_FAS_EPS",
    "DEFAULT_FAS_GAMMA",
    "DEFAULT_FAS_K_SINK",
    "FAS1_FLAG_HAS_TOKEN_Q8",
    "FAS1_FLAG_K_EQ_V_FAST_PATH",
    "FAS1_FLAG_SSP_APPLIED",
    "FAS1_HEADER_SIZE",
    "FAS1_MAGIC",
    "FAS1_SCHEMA",
    "FAS1_VERSION",
    "FAS1Header",
    "apply_partial_rope_vectors",
    "apply_selective_span_propagation",
    "build_lexical_spans",
    "calibrate_w_fas_can",
    "mmap_fas1_file",
    "parse_fas1_tlv",
    "quantize_token_scores_q8",
    "score_tokens_fas_kv",
    "select_fas_kv_keep_indices",
    "serialize_fas1_tlv",
    "transport_w_fas_to_boundary",
    "write_fas1_file",
]
