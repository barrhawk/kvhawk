"""KVHawk v1.2.1: KVH-301 (CarrierKV) + KVH-303 (BlackwellDeterministicGate).

Components:
1. ``CarrierKVCodec`` (KVH-301):
   - Estimates the single per-head Pre-RoPE positional carrier vector ``c_h``
     (shape ``[H_kv, D]``) across calibration/prefill keys. Works on bias-free
     RoPE models (e.g. Qwen3-4B, Qwen3-8B, Llama-3) where RMSNorm/QK-Norm and
     residual-stream DC offsets still induce a dominant per-head positional
     carrier before RoPE.
   - Subtracts ``c_h`` **before RoPE** (``K_res = K_pre - c_h``), applies RoPE
     to the residual (or recovers ``K_pre`` via exact inverse RoPE when given
     post-RoPE keys), and quantizes ``K_res`` at 3-bit or 2-bit with a
     randomized Walsh-Hadamard transform (FWHT) and Gaussian Lloyd-Max
     codebook with exact ``uint32`` bit-packing.
   - Regenerates the exact carrier attention logit contribution
     ``q_t . RoPE(c_h, i)`` in **O(1) per head** via frequency-pair dot
     products:
         ``q_t . RoPE(c_h, i) = sum_p [ a_{h,p}(q_t) cos(i * w_p) + b_{h,p}(q_t) sin(i * w_p) ]``
     without storing ``c_h`` per token or inflating quantization scales.

2. ``BlackwellDeterministicGate`` (KVH-303):
   - Encapsulates batch-invariant deterministic evaluation configuration
     (``CUBLAS_WORKSPACE_CONFIG=:4096:8``, ``torch.use_deterministic_algorithms(True)``,
     TF32 disablement, fixed-shape batch-size invariance, and canonical request
     ordering) plus a SHA-256 greedy-verdict and logit byte-identity verifier
     so Arm A vs Arm B gates on Blackwell (RTX PRO 6000 / G4), A100, and L4
     achieve ``0.0%`` greedy verdict flip across batch-size and order sweeps.

STRICT ZERO_TORCH_OK:
    Importing ``kvhawk.carrier_kv_and_det`` imports ZERO ``torch``, ``triton``,
    or ``transformers``. All core algorithms use pure NumPy + Python stdlib.
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Schema & Lloyd-Max Codebooks
# ---------------------------------------------------------------------------

CARRIER_KV_SCHEMA = "kvhawk.carrier_kv/v1"
BLACKWELL_DET_SCHEMA = "kvhawk.blackwell_det_gate/v1"

# Optimal 2-bit (4-level) Lloyd-Max centroids for N(0, 1)
LLOYD_MAX_2BIT_CENTROIDS: np.ndarray = np.array(
    [-1.5104176, -0.4527800, 0.4527800, 1.5104176],
    dtype=np.float32,
)
LLOYD_MAX_2BIT_THRESHOLDS: np.ndarray = 0.5 * (
    LLOYD_MAX_2BIT_CENTROIDS[:-1] + LLOYD_MAX_2BIT_CENTROIDS[1:]
)

# Optimal 3-bit (8-level) Lloyd-Max centroids for N(0, 1)
LLOYD_MAX_3BIT_CENTROIDS: np.ndarray = np.array(
    [-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457],
    dtype=np.float32,
)
LLOYD_MAX_3BIT_THRESHOLDS: np.ndarray = 0.5 * (
    LLOYD_MAX_3BIT_CENTROIDS[:-1] + LLOYD_MAX_3BIT_CENTROIDS[1:]
)

RopeLayout = Literal["half_split", "interleaved"]
QuantBits = Literal[2, 3]


# ---------------------------------------------------------------------------
# RoPE Primitives (Exact Forward, Inverse, and O(1) Carrier Logit Regen)
# ---------------------------------------------------------------------------


def compute_rope_inv_freq(head_dim: int, rope_theta: float = 1_000_000.0) -> np.ndarray:
    """Compute standard RoPE inverse frequencies ``theta_p = base^(-2p/D)``."""
    if head_dim <= 0 or (head_dim % 2) != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    idx = np.arange(0, head_dim, 2, dtype=np.float64)
    inv_freq = 1.0 / (float(rope_theta) ** (idx / float(head_dim)))
    return inv_freq.astype(np.float32)


def compute_rope_cos_sin(
    positions: np.ndarray,
    head_dim: int,
    rope_theta: float = 1_000_000.0,
    inv_freq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(cos, sin)`` tables of shape ``(len(positions), head_dim // 2)``."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    freqs = (
        compute_rope_inv_freq(head_dim, rope_theta).astype(np.float64)
        if inv_freq is None
        else np.asarray(inv_freq, dtype=np.float64).reshape(-1)
    )
    if freqs.shape[0] != head_dim // 2:
        raise ValueError(f"Expected {head_dim // 2} frequencies, got {freqs.shape[0]}")
    angles = np.outer(pos, freqs)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    layout: RopeLayout = "half_split",
    inverse: bool = False,
) -> np.ndarray:
    """Apply forward or inverse RoPE to ``x`` of shape ``(..., L, D)``.

    Args:
        x: Input array of shape ``(..., L, D)`` with even ``D``.
        cos: Cosine table of shape ``(L, D // 2)`` (broadcastable to ``(..., L, D // 2)``).
        sin: Sine table of shape ``(L, D // 2)``.
        layout: ``"half_split"`` (Qwen/Llama/Gemma ``rotate_half``) or ``"interleaved"``.
        inverse: If ``True``, applies ``RoPE(-i)`` (exact orthogonal inverse).

    Returns:
        Rotated float32 array of the same shape as ``x``.
    """
    arr = np.asarray(x, dtype=np.float32)
    d = arr.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"Last dimension must be even for RoPE, got {d}")
    half = d // 2
    c = np.asarray(cos, dtype=np.float32)
    s = np.asarray(sin, dtype=np.float32)
    if inverse:
        s = -s

    # Broadcast (L, D//2) -> (..., L, D//2)
    while c.ndim < arr.ndim:
        c = np.expand_dims(c, axis=0)
        s = np.expand_dims(s, axis=0)

    if layout == "half_split":
        x1 = arr[..., :half]
        x2 = arr[..., half:]
        y1 = x1 * c - x2 * s
        y2 = x2 * c + x1 * s
        return np.concatenate([y1, y2], axis=-1).astype(np.float32, copy=False)
    if layout == "interleaved":
        x1 = arr[..., 0::2]
        x2 = arr[..., 1::2]
        y1 = x1 * c - x2 * s
        y2 = x2 * c + x1 * s
        out = np.empty_like(arr, dtype=np.float32)
        out[..., 0::2] = y1
        out[..., 1::2] = y2
        return out
    raise ValueError(f"Unsupported RoPE layout: {layout!r}")


def carrier_query_pair_coeffs(
    q: np.ndarray,
    carrier: np.ndarray,
    layout: RopeLayout = "half_split",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute O(1)-per-key-position frequency-pair coefficients ``(a, b)``.

    For a query ``q`` of shape ``(..., H_q, D)`` and per-head Pre-RoPE carrier
    ``carrier`` of shape ``(H_kv, D)`` (with GQA repeat ``H_q % H_kv == 0``),
    returns ``(a, b)`` each of shape ``(..., H_q, D // 2)`` such that for ANY
    key position ``i``:

        ``q . RoPE(c_h, i) == sum_p ( a_p * cos(i * w_p) + b_p * sin(i * w_p) )``
    """
    q_arr = np.asarray(q, dtype=np.float32)
    c_arr = np.asarray(carrier, dtype=np.float32)
    if q_arr.ndim < 2:
        raise ValueError(f"Expected q with shape (..., H_q, D), got {q_arr.shape}")
    if c_arr.ndim != 2:
        raise ValueError(f"Expected carrier with shape (H_kv, D), got {c_arr.shape}")
    h_q, d = q_arr.shape[-2], q_arr.shape[-1]
    h_kv, d_c = c_arr.shape
    if d != d_c or d % 2 != 0:
        raise ValueError(f"Dimension mismatch or odd head_dim: q={q_arr.shape}, carrier={c_arr.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")

    if h_q != h_kv:
        c_exp = np.repeat(c_arr, h_q // h_kv, axis=0)
    else:
        c_exp = c_arr

    while c_exp.ndim < q_arr.ndim:
        c_exp = np.expand_dims(c_exp, axis=0)

    half = d // 2
    if layout == "half_split":
        q1, q2 = q_arr[..., :half], q_arr[..., half:]
        c1, c2 = c_exp[..., :half], c_exp[..., half:]
    elif layout == "interleaved":
        q1, q2 = q_arr[..., 0::2], q_arr[..., 1::2]
        c1, c2 = c_exp[..., 0::2], c_exp[..., 1::2]
    else:
        raise ValueError(f"Unsupported RoPE layout: {layout!r}")

    a = q1 * c1 + q2 * c2
    b = q2 * c1 - q1 * c2
    return a.astype(np.float32, copy=False), b.astype(np.float32, copy=False)


def regenerate_carrier_logits(
    q: np.ndarray,
    carrier: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    layout: RopeLayout = "half_split",
    scale: float | None = None,
) -> np.ndarray:
    """Regenerate exact carrier attention logits ``q . RoPE(c_h, i)`` without storing ``c_h`` per token.

    Args:
        q: Query vectors of shape ``(H_q, D)`` or ``(Q, H_q, D)`` or ``(B, Q, H_q, D)``.
        carrier: Per-head Pre-RoPE carrier of shape ``(H_kv, D)``.
        cos: Cosine table of shape ``(L, D // 2)`` for key positions ``0..L-1``.
        sin: Sine table of shape ``(L, D // 2)`` for key positions ``0..L-1``.
        layout: ``"half_split"`` or ``"interleaved"``.
        scale: Optional attention scale (e.g. ``1 / sqrt(D)``).

    Returns:
        Carrier logit array of shape ``(..., H_q, L)``.
    """
    a, b = carrier_query_pair_coeffs(q, carrier, layout=layout)
    c = np.asarray(cos, dtype=np.float32)  # (L, D//2)
    s = np.asarray(sin, dtype=np.float32)  # (L, D//2)
    logits = np.einsum("...p,lp->...l", a, c) + np.einsum("...p,lp->...l", b, s)
    if scale is not None:
        logits = logits * float(scale)
    return logits.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform + Exact uint32 Bit-Packing (2-bit & 3-bit)
# ---------------------------------------------------------------------------


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def make_rademacher_signs(dim: int, seed: int = 1337) -> np.ndarray:
    """Deterministic +/-1 Rademacher sign vector of shape ``(dim,)``."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim).astype(np.float32)


def fwht_normalized(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power-of-two ``D``).

    Self-inverse orthogonal transform: ``fwht_normalized(fwht_normalized(x)) == x``.
    """
    arr = np.asarray(x, dtype=np.float32)
    d = arr.shape[-1]
    if not _is_power_of_two(d):
        raise ValueError(f"FWHT requires power-of-two last dimension, got {d}")
    lead = arr.shape[:-1]
    y = arr.reshape(-1, d).copy()
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, d)
        h *= 2
    y *= 1.0 / math.sqrt(float(d))
    return y.reshape(*lead, d)


def apply_randomized_hadamard(x: np.ndarray, signs: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Apply ``H * diag(signs)`` (forward) or ``diag(signs) * H`` (inverse)."""
    arr = np.asarray(x, dtype=np.float32)
    sgn = np.asarray(signs, dtype=np.float32)
    if not inverse:
        return fwht_normalized(arr * sgn)
    return fwht_normalized(arr) * sgn


_SHIFT_2BIT = np.arange(16, dtype=np.uint32) * np.uint32(2)
_SHIFT_3BIT = np.arange(10, dtype=np.uint32) * np.uint32(3)


def pack_codes_uint32(codes: np.ndarray, bits: QuantBits) -> np.ndarray:
    """Pack 2-bit (16/word) or 3-bit (10/word, padded) unsigned codes into ``uint32``."""
    arr = np.asarray(codes)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D codes array, got {arr.shape}")
    d = arr.shape[-1]
    max_val = (1 << bits) - 1
    if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > max_val):
        raise ValueError(f"{bits}-bit codes must be in [0, {max_val}]")
    lead = arr.shape[:-1]

    if bits == 2:
        if d % 16 != 0:
            raise ValueError(f"2-bit packing requires D % 16 == 0, got {d}")
        grouped = arr.astype(np.uint32, copy=False).reshape(*lead, d // 16, 16)
        packed = np.bitwise_or.reduce(grouped << _SHIFT_2BIT, axis=-1, dtype=np.uint32)
        return np.ascontiguousarray(packed, dtype=np.uint32)

    if bits == 3:
        n_words = (d + 9) // 10
        pad = n_words * 10 - d
        u = arr.astype(np.uint32, copy=False)
        if pad > 0:
            pad_width = [(0, 0)] * (u.ndim - 1) + [(0, pad)]
            u = np.pad(u, pad_width, mode="constant", constant_values=0)
        grouped = u.reshape(*lead, n_words, 10)
        packed = np.bitwise_or.reduce(grouped << _SHIFT_3BIT, axis=-1, dtype=np.uint32)
        return np.ascontiguousarray(packed, dtype=np.uint32)

    raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")


def unpack_codes_uint32(packed: np.ndarray, dim: int, bits: QuantBits) -> np.ndarray:
    """Unpack ``uint32`` words back into ``uint8`` codes of shape ``(..., dim)``."""
    arr = np.asarray(packed, dtype=np.uint32)
    lead = arr.shape[:-1]
    if bits == 2:
        unpacked = ((arr[..., None] >> _SHIFT_2BIT) & np.uint32(0x3)).astype(np.uint8)
        return np.ascontiguousarray(unpacked.reshape(*lead, arr.shape[-1] * 16)[..., :dim])
    if bits == 3:
        unpacked = ((arr[..., None] >> _SHIFT_3BIT) & np.uint32(0x7)).astype(np.uint8)
        return np.ascontiguousarray(unpacked.reshape(*lead, arr.shape[-1] * 10)[..., :dim])
    raise ValueError(f"Unsupported bits={bits}; expected 2 or 3")


# ---------------------------------------------------------------------------
# CarrierKVCodec (KVH-301)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CarrierKVConfig:
    """Configuration for KVH-301 ``CarrierKVCodec``."""

    head_dim: int = 128
    bits: QuantBits = 3
    rope_theta: float = 1_000_000.0
    rope_layout: RopeLayout = "half_split"
    hadamard_seed: int = 1337
    skip_sink_tokens: int = 0
    carrier_estimator: Literal["mean", "trimmed_mean"] = "mean"
    trim_fraction: float = 0.05
    eps: float = 1e-8


@dataclass
class CarrierKVPayload:
    """Compressed residual key payload plus single per-head Pre-RoPE carrier."""

    schema: str
    bits: QuantBits
    head_dim: int
    num_kv_heads: int
    seq_len: int
    rope_layout: RopeLayout
    carrier: np.ndarray         # (H_kv, D) float32 (stored once per layer, NOT per token)
    packed_codes: np.ndarray    # (H_kv, L, words) uint32
    scales: np.ndarray          # (H_kv, L) float16 (per-token residual RMS scale)

    def bytes_per_token(self) -> float:
        """Amortized storage in bytes/token across all KV heads (excluding 1-time carrier amortized over L)."""
        code_bytes = float(self.packed_codes.nbytes)
        scale_bytes = float(self.scales.nbytes)
        carrier_bytes = float(self.carrier.astype(np.float16).nbytes)
        return (code_bytes + scale_bytes + carrier_bytes) / max(1, self.seq_len)

    def carrier_amortized_bytes_per_token(self) -> float:
        return float(self.carrier.astype(np.float16).nbytes) / max(1, self.seq_len)


def compute_sqnr_db(reference: np.ndarray, reconstructed: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Signal-to-Quantization-Noise Ratio in dB: ``10 * log10(||x||^2 / ||x - x_hat||^2)``."""
    ref = np.asarray(reference, dtype=np.float64)
    rec = np.asarray(reconstructed, dtype=np.float64)
    sig_power = float(np.sum(ref * ref))
    err_power = float(np.sum((ref - rec) ** 2))
    if err_power <= eps:
        return 120.0
    return 10.0 * math.log10(max(sig_power, eps) / err_power)


class CarrierKVCodec:
    """KVH-301 Pre-RoPE Per-Head Positional Carrier Subtraction + O(1) Logit Regen Codec.

    Workflow:
      1. ``estimate_carrier(k_pre)`` estimates ``c_h`` of shape ``(H_kv, D)`` from
         Pre-RoPE keys of shape ``(H_kv, L, D)``.
      2. ``encode_pre_rope(k_pre, cos, sin, carrier=...)`` subtracts ``c_h`` before
         RoPE, rotates the residual with RoPE + randomized FWHT, and quantizes
         at 3-bit or 2-bit Lloyd-Max with ``uint32`` bit-packing.
      3. ``attention_logits(q, payload, cos, sin, scale=...)`` computes:
             ``q . K_res_hat(i) + regenerate_carrier_logits(q, c_h, cos, sin)``
         regenerating the exact carrier logit contribution in O(1) per head.
    """

    def __init__(self, config: CarrierKVConfig | None = None) -> None:
        self.config = config or CarrierKVConfig()
        if not _is_power_of_two(self.config.head_dim):
            raise ValueError(f"head_dim must be a power of 2, got {self.config.head_dim}")
        if self.config.bits not in (2, 3):
            raise ValueError(f"bits must be 2 or 3, got {self.config.bits}")
        self._signs = make_rademacher_signs(self.config.head_dim, seed=self.config.hadamard_seed)
        if self.config.bits == 2:
            self._centroids = LLOYD_MAX_2BIT_CENTROIDS
            self._thresholds = LLOYD_MAX_2BIT_THRESHOLDS
        else:
            self._centroids = LLOYD_MAX_3BIT_CENTROIDS
            self._thresholds = LLOYD_MAX_3BIT_THRESHOLDS

    def estimate_carrier(self, k_pre: np.ndarray) -> np.ndarray:
        """Estimate per-head Pre-RoPE carrier ``c_h`` of shape ``(H_kv, D)`` from ``(H_kv, L, D)``."""
        arr = np.asarray(k_pre, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected k_pre shape (H_kv, L, D), got {arr.shape}")
        _, seq_len, d = arr.shape
        if d != self.config.head_dim:
            raise ValueError(f"Expected head_dim={self.config.head_dim}, got {d}")
        start = min(self.config.skip_sink_tokens, max(0, seq_len - 1))
        window = arr[:, start:, :]
        if self.config.carrier_estimator == "mean" or window.shape[1] < 8:
            return np.mean(window, axis=1).astype(np.float32)
        if self.config.carrier_estimator == "trimmed_mean":
            k_trim = int(window.shape[1] * self.config.trim_fraction)
            if k_trim <= 0 or 2 * k_trim >= window.shape[1]:
                return np.mean(window, axis=1).astype(np.float32)
            sorted_w = np.sort(window, axis=1)
            return np.mean(sorted_w[:, k_trim:-k_trim, :], axis=1).astype(np.float32)
        raise ValueError(f"Unknown carrier_estimator: {self.config.carrier_estimator!r}")

    def estimate_carrier_from_post_rope(
        self,
        k_post: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
    ) -> np.ndarray:
        """Recover exact Pre-RoPE keys via inverse RoPE and estimate ``c_h``."""
        k_pre = apply_rope(k_post, cos, sin, layout=self.config.rope_layout, inverse=True)
        return self.estimate_carrier(k_pre)

    def _quantize_hadamard(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply randomized FWHT + per-token RMS scaling + Lloyd-Max quantization."""
        rot = apply_randomized_hadamard(x, self._signs, inverse=False)
        rms = np.sqrt(np.mean(rot * rot, axis=-1, keepdims=True) + self.config.eps)
        normed = rot / rms
        codes = np.digitize(normed, self._thresholds).astype(np.uint8)
        packed = pack_codes_uint32(codes, bits=self.config.bits)
        scales = rms.squeeze(-1).astype(np.float16)
        return packed, scales

    def _dequantize_hadamard(self, packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
        """Unpack ``uint32`` codes, reconstruct via Lloyd-Max centroids, and inverse FWHT."""
        codes = unpack_codes_uint32(packed, dim=self.config.head_dim, bits=self.config.bits)
        deq_rot = self._centroids[codes] * scales.astype(np.float32)[..., None]
        return apply_randomized_hadamard(deq_rot, self._signs, inverse=True)

    def encode_pre_rope(
        self,
        k_pre: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        carrier: np.ndarray | None = None,
    ) -> CarrierKVPayload:
        """Subtract ``c_h`` pre-RoPE, apply RoPE to residual, and quantize with Hadamard + Lloyd-Max."""
        arr = np.asarray(k_pre, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected k_pre shape (H_kv, L, D), got {arr.shape}")
        h_kv, seq_len, d = arr.shape
        if d != self.config.head_dim:
            raise ValueError(f"Expected head_dim={self.config.head_dim}, got {d}")
        c_h = self.estimate_carrier(arr) if carrier is None else np.asarray(carrier, dtype=np.float32)
        k_res_pre = arr - c_h[:, None, :]
        k_res_post = apply_rope(k_res_pre, cos, sin, layout=self.config.rope_layout, inverse=False)
        packed, scales = self._quantize_hadamard(k_res_post)
        return CarrierKVPayload(
            schema=CARRIER_KV_SCHEMA,
            bits=self.config.bits,
            head_dim=d,
            num_kv_heads=h_kv,
            seq_len=seq_len,
            rope_layout=self.config.rope_layout,
            carrier=c_h.astype(np.float32, copy=True),
            packed_codes=packed,
            scales=scales,
        )

    def encode_post_rope(
        self,
        k_post: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        carrier: np.ndarray | None = None,
    ) -> CarrierKVPayload:
        """Encode post-RoPE keys by exact inverse RoPE -> Pre-RoPE carrier subtraction -> encode."""
        k_pre = apply_rope(k_post, cos, sin, layout=self.config.rope_layout, inverse=True)
        return self.encode_pre_rope(k_pre, cos, sin, carrier=carrier)

    def decode_residual_post_rope(self, payload: CarrierKVPayload) -> np.ndarray:
        """Dequantize ONLY the residual post-RoPE keys ``K_res_hat`` of shape ``(H_kv, L, D)``."""
        return self._dequantize_hadamard(payload.packed_codes, payload.scales)

    def decode_full_post_rope(
        self,
        payload: CarrierKVPayload,
        cos: np.ndarray,
        sin: np.ndarray,
    ) -> np.ndarray:
        """Reconstruct full post-RoPE keys ``RoPE(c_h, i) + K_res_hat(i)`` (for SQNR/diagnostics)."""
        k_res_hat = self.decode_residual_post_rope(payload)
        c_broadcast = np.broadcast_to(
            payload.carrier[:, None, :],
            (payload.num_kv_heads, payload.seq_len, payload.head_dim),
        )
        c_post = apply_rope(c_broadcast, cos, sin, layout=payload.rope_layout, inverse=False)
        return (k_res_hat + c_post).astype(np.float32, copy=False)

    def attention_logits(
        self,
        q: np.ndarray,
        payload: CarrierKVPayload,
        cos: np.ndarray,
        sin: np.ndarray,
        scale: float | None = None,
    ) -> np.ndarray:
        """Compute full attention logits using quantized residual + O(1) carrier logit regeneration.

        Args:
            q: Post-RoPE query vectors of shape ``(H_q, D)`` or ``(Q, H_q, D)``.
            payload: Encoded ``CarrierKVPayload``.
            cos: Cosine table of shape ``(L, D // 2)``.
            sin: Sine table of shape ``(L, D // 2)``.
            scale: Optional attention scaling factor (defaults to ``1 / sqrt(D)``).

        Returns:
            Attention logits of shape ``(H_q, L)`` or ``(Q, H_q, L)``.
        """
        q_arr = np.asarray(q, dtype=np.float32)
        s = (1.0 / math.sqrt(float(payload.head_dim))) if scale is None else float(scale)
        k_res_hat = self.decode_residual_post_rope(payload)  # (H_kv, L, D)

        h_q = q_arr.shape[-2]
        h_kv = payload.num_kv_heads
        if h_q % h_kv != 0:
            raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
        if h_q != h_kv:
            k_res_exp = np.repeat(k_res_hat, h_q // h_kv, axis=0)
        else:
            k_res_exp = k_res_hat

        if q_arr.ndim == 2:
            res_logits = np.einsum("hd,hld->hl", q_arr, k_res_exp) * s
        elif q_arr.ndim == 3:
            res_logits = np.einsum("qhd,hld->qhl", q_arr, k_res_exp) * s
        else:
            raise ValueError(f"Expected q shape (H_q, D) or (Q, H_q, D), got {q_arr.shape}")

        carrier_logits = regenerate_carrier_logits(
            q_arr,
            payload.carrier,
            cos,
            sin,
            layout=payload.rope_layout,
            scale=s,
        )
        return (res_logits + carrier_logits).astype(np.float32, copy=False)

    def naive_hadamard_roundtrip(self, k_post: np.ndarray) -> np.ndarray:
        """Baseline: naive Hadamard + Lloyd-Max quantization WITHOUT carrier subtraction."""
        packed, scales = self._quantize_hadamard(np.asarray(k_post, dtype=np.float32))
        return self._dequantize_hadamard(packed, scales)


# ---------------------------------------------------------------------------
# BlackwellDeterministicGate (KVH-303)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlackwellDetConfig:
    """Configuration for KVH-303 ``BlackwellDeterministicGate``."""

    cublas_workspace_config: str = ":4096:8"
    use_deterministic_algorithms: bool = True
    deterministic_warn_only: bool = False
    cudnn_deterministic: bool = True
    cudnn_benchmark: bool = False
    allow_tf32: bool = False
    fixed_batch_size: int = 1
    pad_to_multiple: int = 16
    canonical_order_by_id: bool = True
    seed: int = 42
    require_byte_identical_logits: bool = True


@dataclass(frozen=True)
class PromptEvalRecord:
    """Single prompt's greedy verdict and logits fingerprint."""

    prompt_id: str
    greedy_token_ids: tuple[int, ...]
    verdict_sha256: str
    logit_sha256: str
    logit_shape: tuple[int, ...]
    logit_dtype: str
    # Optional raw float32 logits for exact max-abs-diff auditing
    logits_f32: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class RunComparisonMetrics:
    """Comparison of one evaluation run against the reference run."""

    run_label: str
    batch_size: int
    order_id: int
    num_prompts: int
    greedy_verdict_flips: int
    greedy_verdict_flip_rate: float
    byte_identical_logits: int
    byte_identical_logit_rate: float
    max_abs_logit_diff: float
    mean_abs_logit_diff: float


@dataclass(frozen=True)
class DeterminismAuditReport:
    """Full audit report across batch-size and request-order sweeps."""

    schema: str
    mode: str
    reference_run: str
    total_runs: int
    num_prompts: int
    overall_greedy_verdict_flip_rate: float
    overall_byte_identical_logit_rate: float
    worst_max_abs_logit_diff: float
    gate_passed: bool
    runs: tuple[RunComparisonMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mode": self.mode,
            "reference_run": self.reference_run,
            "total_runs": self.total_runs,
            "num_prompts": self.num_prompts,
            "overall_greedy_verdict_flip_rate": self.overall_greedy_verdict_flip_rate,
            "overall_byte_identical_logit_rate": self.overall_byte_identical_logit_rate,
            "worst_max_abs_logit_diff": self.worst_max_abs_logit_diff,
            "gate_passed": self.gate_passed,
            "runs": [asdict(r) for r in self.runs],
        }


def sha256_token_ids(token_ids: Sequence[int]) -> str:
    """Canonical little-endian int64 SHA-256 hash of a greedy token-ID sequence."""
    arr = np.asarray(list(token_ids), dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sha256_logits(logits: np.ndarray) -> str:
    """Canonical little-endian float32 SHA-256 hash of a logit tensor (shape-tagged)."""
    arr = np.ascontiguousarray(np.asarray(logits, dtype="<f4"))
    h = hashlib.sha256()
    h.update(f"shape={arr.shape};dtype=<f4;".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def build_prompt_record(
    prompt_id: str,
    greedy_token_ids: Sequence[int],
    logits: np.ndarray,
    keep_logits: bool = True,
) -> PromptEvalRecord:
    """Construct a ``PromptEvalRecord`` with SHA-256 hashes for verdict and logits."""
    toks = tuple(int(t) for t in greedy_token_ids)
    arr = np.ascontiguousarray(np.asarray(logits, dtype=np.float32))
    return PromptEvalRecord(
        prompt_id=str(prompt_id),
        greedy_token_ids=toks,
        verdict_sha256=sha256_token_ids(toks),
        logit_sha256=sha256_logits(arr),
        logit_shape=tuple(int(x) for x in arr.shape),
        logit_dtype="float32",
        logits_f32=arr if keep_logits else None,
    )


class BlackwellDeterministicGate:
    """KVH-303 Batch-Invariant Determinism Gate for Blackwell / Hopper / Ampere / Ada evals."""

    def __init__(self, config: BlackwellDetConfig | None = None) -> None:
        self.config = config or BlackwellDetConfig()

    def build_env_patch(self) -> dict[str, str]:
        """Return deterministic environment variables required before CUDA context init."""
        return {
            "CUBLAS_WORKSPACE_CONFIG": self.config.cublas_workspace_config,
            "PYTHONHASHSEED": str(self.config.seed),
            "CUDA_LAUNCH_BLOCKING": "0",
        }

    def apply_env(self) -> dict[str, str]:
        """Apply deterministic environment variables to ``os.environ`` and return the patch."""
        patch = self.build_env_patch()
        for k, v in patch.items():
            os.environ[k] = v
        return patch

    def apply_torch_determinism(self, torch_mod: Any | None = None) -> dict[str, Any]:
        """Configure PyTorch for deterministic, batch-invariant CUDA reductions.

        NOTE: Imports ``torch`` lazily ONLY when called, preserving ``ZERO_TORCH_OK``
        at module import time.
        """
        self.apply_env()
        if torch_mod is None:
            import torch as torch_mod  # type: ignore[no-redef]

        torch_mod.manual_seed(self.config.seed)
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(self.config.seed)
        torch_mod.use_deterministic_algorithms(
            self.config.use_deterministic_algorithms,
            warn_only=self.config.deterministic_warn_only,
        )
        if hasattr(torch_mod.backends, "cudnn"):
            torch_mod.backends.cudnn.deterministic = self.config.cudnn_deterministic
            torch_mod.backends.cudnn.benchmark = self.config.cudnn_benchmark
            if hasattr(torch_mod.backends.cudnn, "allow_tf32"):
                torch_mod.backends.cudnn.allow_tf32 = self.config.allow_tf32
        if hasattr(torch_mod.backends, "cuda") and hasattr(torch_mod.backends.cuda, "matmul"):
            torch_mod.backends.cuda.matmul.allow_tf32 = self.config.allow_tf32
        if hasattr(torch_mod, "set_float32_matmul_precision"):
            torch_mod.set_float32_matmul_precision("highest")

        return {
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "use_deterministic_algorithms": self.config.use_deterministic_algorithms,
            "allow_tf32": self.config.allow_tf32,
            "fixed_batch_size": self.config.fixed_batch_size,
            "seed": self.config.seed,
        }

    def plan_invariant_batches(
        self,
        items: Sequence[tuple[str, Any]],
    ) -> list[list[tuple[str, Any]]]:
        """Convert arbitrarily ordered ``(prompt_id, payload)`` items into batch-invariant micro-batches.

        When ``fixed_batch_size == 1``, every item executes with identical GEMM
        tile geometry regardless of caller batch size or request permutation.
        When ``canonical_order_by_id`` is enabled, items are sorted by ``prompt_id``
        so even stateful caches or multi-item fixed batches are order-invariant.
        """
        ordered = list(items)
        if self.config.canonical_order_by_id:
            ordered.sort(key=lambda pair: pair[0])
        bs = max(1, int(self.config.fixed_batch_size))
        return [ordered[i : i + bs] for i in range(0, len(ordered), bs)]

    def verify_runs(
        self,
        runs: Sequence[tuple[str, int, int, Sequence[PromptEvalRecord]]],
        mode: str = "blackwell_det_gate",
    ) -> DeterminismAuditReport:
        """Audit a suite of ``(run_label, batch_size, order_id, records)`` runs against run 0.

        Args:
            runs: Sequence of runs. Each run provides a label, batch size, order ID,
                and sequence of ``PromptEvalRecord`` objects (in any order; matched by
                ``prompt_id``).
            mode: Label for this audit mode (e.g. ``"unprotected_dynamic"`` vs
                ``"blackwell_det_gate"``).

        Returns:
            ``DeterminismAuditReport`` with exact flip rates, byte-identity rates,
            and ``gate_passed`` boolean.
        """
        if len(runs) < 2:
            raise ValueError(f"Need at least 2 runs to verify invariance, got {len(runs)}")

        ref_label, _, _, ref_records = runs[0]
        ref_map: dict[str, PromptEvalRecord] = {r.prompt_id: r for r in ref_records}
        if not ref_map:
            raise ValueError("Reference run contains zero prompt records")

        comparisons: list[RunComparisonMetrics] = []
        total_pairs = 0
        total_flips = 0
        total_byte_identical = 0
        worst_max_diff = 0.0

        for run_label, batch_size, order_id, recs in runs[1:]:
            rec_map = {r.prompt_id: r for r in recs}
            if set(rec_map.keys()) != set(ref_map.keys()):
                raise ValueError(
                    f"Prompt ID mismatch between reference {ref_label!r} and {run_label!r}"
                )
            flips = 0
            byte_ident = 0
            run_max_diff = 0.0
            diff_sum = 0.0
            diff_count = 0

            for pid, ref_r in ref_map.items():
                cur_r = rec_map[pid]
                if cur_r.verdict_sha256 != ref_r.verdict_sha256:
                    flips += 1
                if cur_r.logit_sha256 == ref_r.logit_sha256:
                    byte_ident += 1
                if ref_r.logits_f32 is not None and cur_r.logits_f32 is not None:
                    diff = np.abs(ref_r.logits_f32 - cur_r.logits_f32)
                    cur_max = float(np.max(diff)) if diff.size > 0 else 0.0
                    run_max_diff = max(run_max_diff, cur_max)
                    diff_sum += float(np.mean(diff)) if diff.size > 0 else 0.0
                    diff_count += 1

            n = len(ref_map)
            total_pairs += n
            total_flips += flips
            total_byte_identical += byte_ident
            worst_max_diff = max(worst_max_diff, run_max_diff)

            comparisons.append(
                RunComparisonMetrics(
                    run_label=run_label,
                    batch_size=int(batch_size),
                    order_id=int(order_id),
                    num_prompts=n,
                    greedy_verdict_flips=flips,
                    greedy_verdict_flip_rate=flips / float(n),
                    byte_identical_logits=byte_ident,
                    byte_identical_logit_rate=byte_ident / float(n),
                    max_abs_logit_diff=run_max_diff,
                    mean_abs_logit_diff=(diff_sum / float(diff_count)) if diff_count > 0 else 0.0,
                )
            )

        overall_flip_rate = total_flips / float(max(1, total_pairs))
        overall_byte_rate = total_byte_identical / float(max(1, total_pairs))
        gate_passed = overall_flip_rate == 0.0 and (
            (not self.config.require_byte_identical_logits) or (overall_byte_rate == 1.0)
        )

        return DeterminismAuditReport(
            schema=BLACKWELL_DET_SCHEMA,
            mode=mode,
            reference_run=ref_label,
            total_runs=len(runs),
            num_prompts=len(ref_map),
            overall_greedy_verdict_flip_rate=overall_flip_rate,
            overall_byte_identical_logit_rate=overall_byte_rate,
            worst_max_abs_logit_diff=worst_max_diff,
            gate_passed=gate_passed,
            runs=tuple(comparisons),
        )


__all__ = [
    "BLACKWELL_DET_SCHEMA",
    "BlackwellDetConfig",
    "BlackwellDeterministicGate",
    "CARRIER_KV_SCHEMA",
    "CarrierKVCodec",
    "CarrierKVConfig",
    "CarrierKVPayload",
    "DeterminismAuditReport",
    "LLOYD_MAX_2BIT_CENTROIDS",
    "LLOYD_MAX_3BIT_CENTROIDS",
    "PromptEvalRecord",
    "RunComparisonMetrics",
    "apply_randomized_hadamard",
    "apply_rope",
    "build_prompt_record",
    "carrier_query_pair_coeffs",
    "compute_rope_cos_sin",
    "compute_rope_inv_freq",
    "compute_sqnr_db",
    "fwht_normalized",
    "make_rademacher_signs",
    "pack_codes_uint32",
    "regenerate_carrier_logits",
    "sha256_logits",
    "sha256_token_ids",
    "unpack_codes_uint32",
]
