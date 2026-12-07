"""KVHawk v2.2.0 "Plato's Light" — Exact InvRoPE (R_{-theta}) & TargetRoPE (R_{+theta}).

Strictly `ZERO_TORCH_OK` (pure NumPy).
Supports `"full"`, `"partial"` (64-d / proportional RoPE), `"swa"`, and `"nope"` (exact 0.0 no-op).
"""
from __future__ import annotations

from typing import Literal

import numpy as np

RopeMode = Literal["full", "partial", "swa", "nope"]
RopeLayout = Literal["half_split", "interleaved"]


def _resolve_rotary_dim(head_dim: int, mode: RopeMode, rotary_dim: int | None) -> int:
    if mode == "nope":
        return 0
    if mode == "full":
        rdim = head_dim if rotary_dim is None else int(rotary_dim)
    elif mode == "partial":
        rdim = 64 if rotary_dim is None else int(rotary_dim)
    elif mode == "swa":
        rdim = head_dim if rotary_dim is None else int(rotary_dim)
    else:
        raise ValueError(f"Unsupported RoPE mode: {mode!r}")

    if rdim < 0 or rdim > head_dim or (rdim % 2) != 0:
        raise ValueError(
            f"rotary_dim must be an even integer in [0, {head_dim}], got {rdim} (mode={mode!r})"
        )
    return rdim


def _build_cos_sin(
    positions: np.ndarray,
    rotary_dim: int,
    base: float,
    sign: float,
    swa_window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 1:
        raise ValueError(f"positions must be 1D (S,), got shape {pos.shape}")
    if swa_window is not None:
        if swa_window <= 0:
            raise ValueError(f"swa_window must be positive, got {swa_window}")
        pos = np.mod(pos, float(swa_window))

    half = rotary_dim // 2
    exponent = np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim)
    inv_freq = 1.0 / (float(base) ** exponent)  # (half,)
    angles = np.outer(pos, inv_freq) * float(sign)  # (S, half)
    return np.cos(angles), np.sin(angles)


def _rotate_rope(
    k: np.ndarray,
    positions: np.ndarray,
    *,
    sign: float,
    mode: RopeMode = "full",
    rotary_dim: int | None = None,
    base: float = 10_000.0,
    layout: RopeLayout = "half_split",
    swa_window: int | None = None,
) -> np.ndarray:
    arr = np.asarray(k)
    if arr.ndim < 2:
        raise ValueError(f"Expected k with ndim >= 2 (..., S, D), got shape {arr.shape}")

    # Exact bit-identical 0.0 no-op for NoPE layers (e.g. Inkling-2-Mini global layers)
    if mode == "nope":
        return np.array(arr, copy=True)

    seq_len = arr.shape[-2]
    head_dim = arr.shape[-1]
    if len(positions) != seq_len:
        raise ValueError(f"positions length ({len(positions)}) != k.shape[-2] ({seq_len})")

    rdim = _resolve_rotary_dim(head_dim, mode, rotary_dim)
    if rdim == 0:
        return np.array(arr, copy=True)

    cos, sin = _build_cos_sin(
        positions=positions,
        rotary_dim=rdim,
        base=base,
        sign=sign,
        swa_window=swa_window if mode == "swa" else None,
    )
    # Broadcast cos/sin from (S, half) to (1, ..., 1, S, half)
    lead_ones = (1,) * (arr.ndim - 2)
    cos_b = cos.reshape(*lead_ones, seq_len, rdim // 2)
    sin_b = sin.reshape(*lead_ones, seq_len, rdim // 2)

    out = np.array(arr, copy=True)
    rot_slice = arr[..., :rdim].astype(np.float64, copy=False)

    if layout == "half_split":
        half = rdim // 2
        x1 = rot_slice[..., :half]
        x2 = rot_slice[..., half:]
        y1 = x1 * cos_b - x2 * sin_b
        y2 = x1 * sin_b + x2 * cos_b
        rotated = np.concatenate([y1, y2], axis=-1)
    elif layout == "interleaved":
        x1 = rot_slice[..., 0::2]
        x2 = rot_slice[..., 1::2]
        y1 = x1 * cos_b - x2 * sin_b
        y2 = x1 * sin_b + x2 * cos_b
        rotated = np.empty_like(rot_slice)
        rotated[..., 0::2] = y1
        rotated[..., 1::2] = y2
    else:
        raise ValueError(f"Unsupported RoPE layout: {layout!r}")

    out[..., :rdim] = rotated.astype(arr.dtype, copy=False)
    return out


def apply_rope(
    k: np.ndarray,
    positions: np.ndarray,
    mode: RopeMode = "full",
    rotary_dim: int | None = None,
    base: float = 10_000.0,
    layout: RopeLayout = "half_split",
    swa_window: int | None = None,
) -> np.ndarray:
    """Apply forward TargetRoPE $R_{+\\theta}$ to Pre-RoPE keys `k` of shape `(..., S, D)`."""
    return _rotate_rope(
        k,
        positions,
        sign=+1.0,
        mode=mode,
        rotary_dim=rotary_dim,
        base=base,
        layout=layout,
        swa_window=swa_window,
    )


def invert_rope(
    k: np.ndarray,
    positions: np.ndarray,
    mode: RopeMode = "full",
    rotary_dim: int | None = None,
    base: float = 10_000.0,
    layout: RopeLayout = "half_split",
    swa_window: int | None = None,
) -> np.ndarray:
    """Invert donor RoPE $R_{-\\theta}$ to recover strictly Pre-RoPE keys of shape `(..., S, D)`."""
    return _rotate_rope(
        k,
        positions,
        sign=-1.0,
        mode=mode,
        rotary_dim=rotary_dim,
        base=base,
        layout=layout,
        swa_window=swa_window,
    )
