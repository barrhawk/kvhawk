"""KVHawk v1.2.0 Play 4: TRQ-2Bit (KVH-236) + GaugeRoPE (KVH-266) + KroneckerAttn (KVH-265).

Pushing `.kvimage` past the 3-bit floor to 2-bit and eliminating the MLA `k_pe` tax.

Components:
1. `TRQ2BitQuantizer` (KVH-236):
   - Per-channel mean centering to eliminate DC channel bias.
   - Online butterfly tree of 2x2 planar Givens rotations (`log2(D)` stages, `D/2` pairs/stage)
     whose angles are quantized to 2-bit codes (`{-pi/8, 0, +pi/8, +pi/4}`) chosen online to
     minimize fourth-moment energy imbalance `E[a'^4 + b'^4]` (variance equalization + outlier
     spreading).
   - 2-bit Gaussian Lloyd-Max (`[-1.5104176, -0.4527800, +0.4527800, +1.5104176]`) or asymmetric
     min/max quantization with exact `uint32` bit-packing (16 2-bit values per `uint32` word).
2. `GaugeRoPEProjector` (KVH-266 & KVH-265):
   - SO(2) frequency-pair gauge alignment for RoPE keys (`K` paired dimensions, supporting both
     half-split Qwen/Llama layout and interleaved DeepSeek layout). Because 2D rotations commute,
     per-pair gauge rotation `R(-phi_i)` commutes with RoPE `R(m * omega_i)` and equalizes pair
     coordinate variance before sub-3-bit quantization.
   - Kronecker-separable `k_pe` compressor (`d_rope = p * q`, e.g., `64 = 8 x 8`) + exact MLA
     byte-budget estimator (`bytes/L/tok` vs `324 B/L/tok` `MLA_3B_FP16KPE` baseline).

STRICT ZERO_TORCH_OK:
    Importing `kvhawk.sub3bit_trq` imports ZERO `torch`, `triton`, or `transformers`.
    All implementations are pure NumPy + Python stdlib.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Optimal 2-Bit / 3-Bit Lloyd-Max Codebooks
# ---------------------------------------------------------------------------

SUB3BIT_SCHEMA = "kvhawk.trq2bit_gaugerope/v1"

# Optimal 2-bit (4-level) Lloyd-Max centroids for N(0, 1)
LLOYD_MAX_2BIT_CENTROIDS: np.ndarray = np.array(
    [-1.5104176, -0.4527800, 0.4527800, 1.5104176],
    dtype=np.float32,
)
LLOYD_MAX_2BIT_THRESHOLDS: np.ndarray = 0.5 * (
    LLOYD_MAX_2BIT_CENTROIDS[:-1] + LLOYD_MAX_2BIT_CENTROIDS[1:]
)

# Optimal 3-bit (8-level) Lloyd-Max centroids for N(0, 1) (reference / hybrid K arm)
LLOYD_MAX_3BIT_CENTROIDS: np.ndarray = np.array(
    [-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457],
    dtype=np.float32,
)
LLOYD_MAX_3BIT_THRESHOLDS: np.ndarray = 0.5 * (
    LLOYD_MAX_3BIT_CENTROIDS[:-1] + LLOYD_MAX_3BIT_CENTROIDS[1:]
)

# 2-bit-encoded planar Givens rotation angles: {-pi/8, 0, +pi/8, +pi/4}
# Span 2*theta in {-pi/4, 0, +pi/4, +pi/2} for variance/energy equalization.
TRQ_GIVENS_ANGLES: np.ndarray = np.array(
    [-math.pi / 8.0, 0.0, math.pi / 8.0, math.pi / 4.0],
    dtype=np.float32,
)
TRQ_GIVENS_COS: np.ndarray = np.cos(TRQ_GIVENS_ANGLES).astype(np.float32)
TRQ_GIVENS_SIN: np.ndarray = np.sin(TRQ_GIVENS_ANGLES).astype(np.float32)

# Reference MLA 3-bit + FP16 k_pe wire baseline (from mla_kv_paging.py)
MLA_3B_FP16KPE_BASELINE_BYTES_PER_LAYER = 324  # 194 B 3-bit c_KV + 128 B FP16 k_pe + 2 B align
MLA_FP16_KPE_TAX_BYTES_PER_LAYER = 128         # 64 dims * 2 bytes FP16


# ---------------------------------------------------------------------------
# Bit-Packing Primitives (Exact uint32: 16 x 2-bit values per uint32)
# ---------------------------------------------------------------------------

_SHIFT_2BIT = np.arange(16, dtype=np.uint32) * np.uint32(2)


def pack_2bit_uint32(codes: np.ndarray) -> np.ndarray:
    """Pack 2-bit unsigned codes `{0, 1, 2, 3}` into `uint32` words (16 values per `uint32`).

    Args:
        codes: Array of shape `(..., D)` with values in `[0, 3]` and `D % 16 == 0`.

    Returns:
        `np.ndarray` of dtype `np.uint32` and shape `(..., D // 16)`.
    """
    arr = np.asarray(codes)
    if arr.ndim < 1:
        raise ValueError(f"Expected at least 1D codes array, got shape {arr.shape}")
    d = arr.shape[-1]
    if d == 0 or (d % 16) != 0:
        raise ValueError(f"Last dimension must be a positive multiple of 16, got {d}")
    if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > 3):
        raise ValueError("2-bit codes must be in range [0, 3]")

    lead = arr.shape[:-1]
    grouped = arr.astype(np.uint32, copy=False).reshape(*lead, d // 16, 16)
    shifted = grouped << _SHIFT_2BIT
    # Bitwise OR across the 16 packed 2-bit lanes
    packed = np.bitwise_or.reduce(shifted, axis=-1, dtype=np.uint32)
    return np.ascontiguousarray(packed, dtype=np.uint32)


def unpack_2bit_uint32(packed: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Unpack `uint32` words (16 x 2-bit values per word) back into `uint8` codes in `{0..3}`.

    Args:
        packed: `uint32` array of shape `(..., D // 16)`.
        dim: Optional expected output last dimension `D` for validation.

    Returns:
        `np.ndarray` of dtype `np.uint8` and shape `(..., D)`.
    """
    arr = np.asarray(packed, dtype=np.uint32)
    if arr.ndim < 1:
        raise ValueError(f"Expected at least 1D packed array, got shape {arr.shape}")
    n_words = arr.shape[-1]
    out_dim = n_words * 16
    if dim is not None and dim != out_dim:
        raise ValueError(f"Expected dim={dim}, but packed words unpack to {out_dim}")
    lead = arr.shape[:-1]
    unpacked = ((arr[..., None] >> _SHIFT_2BIT) & np.uint32(3)).astype(np.uint8)
    return np.ascontiguousarray(unpacked.reshape(*lead, out_dim))


# ---------------------------------------------------------------------------
# 1. TRQ2BitQuantizer (KVH-236)
# ---------------------------------------------------------------------------

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@dataclass
class TRQ2BitPayload:
    """Serialized payload produced by `TRQ2BitQuantizer.quantize`."""

    packed_codes: np.ndarray          # uint32, shape (..., D // 16)
    scales_f16: np.ndarray            # float16, shape (..., n_groups)
    zeros_f16: np.ndarray | None      # float16, shape (..., n_groups) if asymmetric else None
    channel_mean_f16: np.ndarray      # float16, shape (D,) or (..., D) without seq axis
    angle_codes_packed: np.ndarray    # uint32 packed 2-bit Givens angle codes, shape (stages, pairs // 16) or uint8
    angle_codes_raw_shape: tuple[int, int]  # (n_stages, n_pairs)
    orig_shape: tuple[int, ...]
    dim: int
    group_size: int
    quant_mode: Literal["lloyd_max", "asymmetric"]
    center_mean: bool
    use_trq: bool

    def payload_bytes_per_vector(self) -> float:
        """Exact quantized payload bytes per D-dim vector (codes + per-group scales/zeros)."""
        n_groups = self.dim // self.group_size
        code_bytes = (self.dim // 16) * 4  # 2 bits/dim = D / 4 bytes
        scale_bytes = n_groups * (4 if self.quant_mode == "asymmetric" else 2)
        return float(code_bytes + scale_bytes)

    def metadata_bytes(self) -> int:
        """One-time sequence/head metadata bytes (channel mean + 2-bit Givens angle tree)."""
        mean_bytes = int(self.channel_mean_f16.nbytes) if self.center_mean else 0
        angle_bytes = int(self.angle_codes_packed.nbytes) if self.use_trq else 0
        return mean_bytes + angle_bytes


class TRQ2BitQuantizer:
    """Tree-Structured Rotational 2-Bit Quantizer (TRQ-2Bit, KVH-236).

    Pipeline:
      1. Per-channel mean centering across the token axis.
      2. Online butterfly tree of `log2(D)` stages of 2x2 planar Givens rotations, where each
         pair's rotation angle is encoded in 2 bits (`{-pi/8, 0, +pi/8, +pi/4}`) and selected
         online to minimize fourth-moment energy imbalance `E[a'^4 + b'^4]`.
      3. 2-bit Gaussian Lloyd-Max (default) or asymmetric min-max quantization per group.
      4. Exact `uint32` bit-packing (16 x 2-bit codes per `uint32` word).
    """

    def __init__(
        self,
        group_size: int = 128,
        quant_mode: Literal["lloyd_max", "asymmetric"] = "lloyd_max",
        center_mean: bool = True,
        use_trq: bool = True,
        max_stages: int | None = None,
    ) -> None:
        if group_size < 16 or (group_size % 16) != 0:
            raise ValueError(f"group_size must be a multiple of 16 >= 16, got {group_size}")
        if quant_mode not in ("lloyd_max", "asymmetric"):
            raise ValueError(f"quant_mode must be 'lloyd_max' or 'asymmetric', got {quant_mode!r}")
        self.group_size = int(group_size)
        self.quant_mode: Literal["lloyd_max", "asymmetric"] = quant_mode
        self.center_mean = bool(center_mean)
        self.use_trq = bool(use_trq)
        self.max_stages = max_stages

    @staticmethod
    def _fit_and_apply_givens_tree(
        x: np.ndarray,
        max_stages: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit 2-bit planar Givens angles online and apply the forward butterfly tree.

        Args:
            x: Float32 array of shape `(N, D)` where `D` is a power of 2 >= 16.
            max_stages: Optional cap on butterfly stages (defaults to `log2(D)`).

        Returns:
            `(y, angle_codes)` where `y` has shape `(N, D)` and `angle_codes` has shape
            `(n_stages, D // 2)` with dtype `uint8` in `{0, 1, 2, 3}`.
        """
        n, d = x.shape
        if not _is_power_of_two(d) or d < 16:
            raise ValueError(f"TRQ Givens tree requires power-of-2 dim >= 16, got {d}")
        total_stages = int(round(math.log2(d)))
        n_stages = total_stages if max_stages is None else min(total_stages, int(max_stages))

        y = np.array(x, dtype=np.float32, copy=True)
        angle_codes = np.zeros((n_stages, d // 2), dtype=np.uint8)

        # Subsample for angle fitting if N is huge (exact enough, O(1) wall time)
        fit_stride = max(1, n // 2048)

        for s in range(n_stages):
            stride = 1 << s
            block = stride * 2
            n_blocks = d // block

            # View as (N, n_blocks, 2, stride) -> pairs (a, b) of shape (N, D // 2)
            v = y.reshape(n, n_blocks, 2, stride)
            a = v[:, :, 0, :].reshape(n, d // 2)
            b = v[:, :, 1, :].reshape(n, d // 2)

            a_sub = a[::fit_stride]
            b_sub = b[::fit_stride]

            # Evaluate fourth-moment objective E[a'^4 + b'^4] for all 4 candidate angles.
            # Minimizing E[a'^4 + b'^4] maximizes E[a'^2 * b'^2], balancing both per-channel
            # variance and per-token outlier spikes across the pair.
            best_score = np.full(d // 2, np.inf, dtype=np.float64)
            best_code = np.full(d // 2, 3, dtype=np.uint8)  # default +pi/4 on ties

            # Tiny tie-break preference toward +pi/4 (code 3) for maximal Hadamard mixing
            tie_eps = (3e-7, 4e-7, 2e-7, 0.0)
            for code in range(4):
                c = TRQ_GIVENS_COS[code]
                sn = TRQ_GIVENS_SIN[code]
                ap = c * a_sub + sn * b_sub
                bp = -sn * a_sub + c * b_sub
                # Mean fourth power per pair
                ap2 = ap * ap
                bp2 = bp * bp
                score = np.mean(ap2 * ap2 + bp2 * bp2, axis=0, dtype=np.float64)
                score = score * (1.0 + tie_eps[code])
                better = score < best_score
                best_score = np.where(better, score, best_score)
                best_code = np.where(better, np.uint8(code), best_code)

            angle_codes[s] = best_code

            # Apply selected 2x2 Givens rotation to full batch
            c_sel = TRQ_GIVENS_COS[best_code][None, :]
            s_sel = TRQ_GIVENS_SIN[best_code][None, :]
            a_new = c_sel * a + s_sel * b
            b_new = -s_sel * a + c_sel * b

            v[:, :, 0, :] = a_new.reshape(n, n_blocks, stride)
            v[:, :, 1, :] = b_new.reshape(n, n_blocks, stride)

        return y, angle_codes

    @staticmethod
    def _apply_givens_tree_forward(x: np.ndarray, angle_codes: np.ndarray) -> np.ndarray:
        """Apply pre-fitted 2-bit Givens rotation tree forward."""
        n, d = x.shape
        n_stages = angle_codes.shape[0]
        y = np.array(x, dtype=np.float32, copy=True)
        for s in range(n_stages):
            stride = 1 << s
            block = stride * 2
            n_blocks = d // block
            v = y.reshape(n, n_blocks, 2, stride)
            a = v[:, :, 0, :].reshape(n, d // 2)
            b = v[:, :, 1, :].reshape(n, d // 2)
            c_sel = TRQ_GIVENS_COS[angle_codes[s]][None, :]
            s_sel = TRQ_GIVENS_SIN[angle_codes[s]][None, :]
            a_new = c_sel * a + s_sel * b
            b_new = -s_sel * a + c_sel * b
            v[:, :, 0, :] = a_new.reshape(n, n_blocks, stride)
            v[:, :, 1, :] = b_new.reshape(n, n_blocks, stride)
        return y

    @staticmethod
    def _apply_givens_tree_inverse(y: np.ndarray, angle_codes: np.ndarray) -> np.ndarray:
        """Apply exact inverse (transpose) of the 2-bit Givens rotation tree."""
        n, d = y.shape
        n_stages = angle_codes.shape[0]
        x = np.array(y, dtype=np.float32, copy=True)
        for s in range(n_stages - 1, -1, -1):
            stride = 1 << s
            block = stride * 2
            n_blocks = d // block
            v = x.reshape(n, n_blocks, 2, stride)
            ap = v[:, :, 0, :].reshape(n, d // 2)
            bp = v[:, :, 1, :].reshape(n, d // 2)
            c_sel = TRQ_GIVENS_COS[angle_codes[s]][None, :]
            s_sel = TRQ_GIVENS_SIN[angle_codes[s]][None, :]
            # Inverse of [[c, s], [-s, c]] is [[c, -s], [s, c]]
            a_rec = c_sel * ap - s_sel * bp
            b_rec = s_sel * ap + c_sel * bp
            v[:, :, 0, :] = a_rec.reshape(n, n_blocks, stride)
            v[:, :, 1, :] = b_rec.reshape(n, n_blocks, stride)
        return x

    def quantize(self, x: np.ndarray) -> TRQ2BitPayload:
        """Quantize tensor `x` of shape `(..., D)` into a packed `TRQ2BitPayload`."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim < 2:
            raise ValueError(f"Expected at least 2D input (..., T, D), got shape {arr.shape}")
        orig_shape = tuple(arr.shape)
        d = orig_shape[-1]
        if d % self.group_size != 0:
            raise ValueError(f"dim={d} must be divisible by group_size={self.group_size}")
        if d % 16 != 0:
            raise ValueError(f"dim={d} must be divisible by 16 for uint32 2-bit packing")

        flat = arr.reshape(-1, d)

        # 1. Per-channel mean centering
        if self.center_mean:
            mean = np.mean(flat, axis=0, dtype=np.float32)
            mean_f16 = mean.astype(np.float16)
            work = flat - mean_f16.astype(np.float32)[None, :]
        else:
            mean_f16 = np.zeros(d, dtype=np.float16)
            work = flat

        # 2. Online 2x2 planar Givens rotation tree
        if self.use_trq:
            work, angle_codes = self._fit_and_apply_givens_tree(work, max_stages=self.max_stages)
            n_stages, n_pairs = angle_codes.shape
            if n_pairs % 16 == 0:
                angle_packed = pack_2bit_uint32(angle_codes)
            else:
                # Pad to multiple of 16 for uniform uint32 packing
                pad = (16 - (n_pairs % 16)) % 16
                padded = np.pad(angle_codes, ((0, 0), (0, pad)), mode="constant", constant_values=0)
                angle_packed = pack_2bit_uint32(padded)
            angle_raw_shape = (n_stages, n_pairs)
        else:
            angle_packed = np.zeros((0, 0), dtype=np.uint32)
            angle_raw_shape = (0, 0)

        # 3. Group-wise 2-bit quantization
        n_vec = work.shape[0]
        n_groups = d // self.group_size
        grouped = work.reshape(n_vec, n_groups, self.group_size)

        if self.quant_mode == "lloyd_max":
            rms = np.sqrt(np.mean(grouped * grouped, axis=-1, dtype=np.float32) + 1e-12)
            scales_f16 = np.maximum(rms, 1e-6).astype(np.float16)
            scales_f32 = scales_f16.astype(np.float32)[..., None]
            normed = grouped / scales_f32
            codes = np.digitize(normed, LLOYD_MAX_2BIT_THRESHOLDS).astype(np.uint8)
            zeros_f16 = None
        else:
            # Asymmetric min-max 2-bit (4 uniform levels: 0, 1, 2, 3)
            g_min = np.min(grouped, axis=-1)
            g_max = np.max(grouped, axis=-1)
            span = np.maximum(g_max - g_min, 1e-6)
            scales_f16 = (span / 3.0).astype(np.float16)
            zeros_f16 = g_min.astype(np.float16)
            scales_f32 = np.maximum(scales_f16.astype(np.float32), 1e-6)[..., None]
            zeros_f32 = zeros_f16.astype(np.float32)[..., None]
            codes = np.clip(np.rint((grouped - zeros_f32) / scales_f32), 0, 3).astype(np.uint8)

        codes_flat = codes.reshape(*orig_shape)
        packed = pack_2bit_uint32(codes_flat)

        lead = orig_shape[:-1]
        return TRQ2BitPayload(
            packed_codes=packed,
            scales_f16=scales_f16.reshape(*lead, n_groups),
            zeros_f16=None if zeros_f16 is None else zeros_f16.reshape(*lead, n_groups),
            channel_mean_f16=mean_f16,
            angle_codes_packed=angle_packed,
            angle_codes_raw_shape=angle_raw_shape,
            orig_shape=orig_shape,
            dim=d,
            group_size=self.group_size,
            quant_mode=self.quant_mode,
            center_mean=self.center_mean,
            use_trq=self.use_trq,
        )

    def dequantize(self, payload: TRQ2BitPayload) -> np.ndarray:
        """Reconstruct float32 tensor from a `TRQ2BitPayload`."""
        codes = unpack_2bit_uint32(payload.packed_codes, dim=payload.dim)
        d = payload.dim
        n_groups = d // payload.group_size
        n_vec = codes.size // d

        codes_g = codes.reshape(n_vec, n_groups, payload.group_size)
        scales_f32 = payload.scales_f16.reshape(n_vec, n_groups, 1).astype(np.float32)

        if payload.quant_mode == "lloyd_max":
            rec_g = LLOYD_MAX_2BIT_CENTROIDS[codes_g] * scales_f32
        else:
            assert payload.zeros_f16 is not None
            zeros_f32 = payload.zeros_f16.reshape(n_vec, n_groups, 1).astype(np.float32)
            rec_g = codes_g.astype(np.float32) * scales_f32 + zeros_f32

        work = rec_g.reshape(n_vec, d)

        if payload.use_trq and payload.angle_codes_raw_shape[0] > 0:
            n_stages, n_pairs = payload.angle_codes_raw_shape
            unpacked_angles = unpack_2bit_uint32(payload.angle_codes_packed)
            angle_codes = unpacked_angles[:n_stages, :n_pairs]
            work = self._apply_givens_tree_inverse(work, angle_codes)

        if payload.center_mean:
            work = work + payload.channel_mean_f16.astype(np.float32)[None, :]

        return work.reshape(*payload.orig_shape).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 2. GaugeRoPEProjector (KVH-266) + Kronecker-Separable k_pe (KVH-265)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MLACompressionEstimate:
    """Exact MLA per-layer per-token byte breakdown comparing 3-bit FP16-k_pe vs TRQ-2Bit."""

    kv_lora_rank: int
    qk_rope_head_dim: int
    baseline_bytes_per_layer_tok: int
    baseline_k_pe_bytes: int
    trq2_c_kv_bytes: int
    trq2_k_pe_bytes: int
    trq2_total_bytes_per_layer_tok: int
    trq2_aligned_bytes_per_layer_tok: int
    k_pe_mode: str
    reduction_vs_3bit_mla: float
    k_pe_tax_reduction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KroneckerKPePayload:
    """Kronecker-separable compressed `k_pe` representation (`M ≈ sum_k sigma_k (u_k ⊗ v_k)`)."""

    u_factors: np.ndarray        # float16 or int8, shape (..., rank, p)
    v_factors: np.ndarray        # float16 or int8, shape (..., rank, q)
    u_scales_f16: np.ndarray | None
    v_scales_f16: np.ndarray | None
    singular_f16: np.ndarray     # float16, shape (..., rank)
    orig_shape: tuple[int, ...]
    p: int
    q: int
    rank: int
    factor_bits: int             # 16 (fp16) or 8 (int8)

    def bytes_per_token(self) -> int:
        if self.factor_bits == 16:
            return self.rank * (self.p + self.q) * 2 + self.rank * 2
        # int8 factors + 2B scale for u + 2B scale for v + 2B singular value per rank
        return self.rank * (self.p + self.q) + self.rank * 6


class GaugeRoPEProjector:
    """SO(2) Frequency-Pair Gauge Alignment for RoPE Keys (KVH-266) & Kronecker `k_pe` (KVH-265).

    For RoPE keys, each 2D frequency pair `(k_a, k_b)` has an exact SO(2) gauge symmetry:
    applying `R(-phi_i)` to key pair `i` and `R(+phi_i)` at dequantization (or into `Q`)
    commutes with RoPE `R(m * omega_i)` and preserves attention inner products identically.

    Choosing `phi_i` to align each pair's principal eigenvector to `pi/4` equalizes the
    variance of the two coordinates in every frequency pair before sub-3-bit quantization.
    """

    def __init__(
        self,
        rope_layout: Literal["half", "interleaved"] = "half",
        target_angle: float = math.pi / 4.0,
    ) -> None:
        if rope_layout not in ("half", "interleaved"):
            raise ValueError(f"rope_layout must be 'half' or 'interleaved', got {rope_layout!r}")
        self.rope_layout: Literal["half", "interleaved"] = rope_layout
        self.target_angle = float(target_angle)

    def _split_pairs(self, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = k.shape[-1]
        if d % 2 != 0:
            raise ValueError(f"RoPE key dim must be even, got {d}")
        if self.rope_layout == "half":
            half = d // 2
            return k[..., :half], k[..., half:]
        return k[..., 0::2], k[..., 1::2]

    def _merge_pairs(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.rope_layout == "half":
            return np.concatenate([a, b], axis=-1)
        out = np.empty((*a.shape[:-1], a.shape[-1] * 2), dtype=a.dtype)
        out[..., 0::2] = a
        out[..., 1::2] = b
        return out

    def fit_gauge_angles(self, k: np.ndarray) -> np.ndarray:
        """Fit per-frequency-pair SO(2) gauge angles `phi` of shape `(D // 2,)` (float32).

        For each 2D frequency pair `i`, computes the principal-axis angle `alpha_i` from the
        2x2 second-moment matrix over all tokens, and sets `phi_i = alpha_i - target_angle`
        so that rotating by `-phi_i` aligns the principal axis to `target_angle` (`pi/4` by
        default, equalizing variance between the pair's two coordinates).
        """
        arr = np.asarray(k, dtype=np.float32)
        d = arr.shape[-1]
        flat = arr.reshape(-1, d)
        a, b = self._split_pairs(flat)

        # 2x2 second-moment entries per frequency pair
        cxx = np.mean(a * a, axis=0, dtype=np.float64)
        cyy = np.mean(b * b, axis=0, dtype=np.float64)
        cxy = np.mean(a * b, axis=0, dtype=np.float64)

        # Principal eigenvector angle of symmetric 2x2 matrix [[cxx, cxy], [cxy, cyy]]
        alpha = 0.5 * np.arctan2(2.0 * cxy, cxx - cyy)
        phi = alpha - self.target_angle
        return phi.astype(np.float32)

    def apply_gauge(self, k: np.ndarray, phi: np.ndarray, inverse: bool = False) -> np.ndarray:
        """Apply SO(2) gauge rotation `R(-phi)` (forward) or `R(+phi)` (inverse) to RoPE keys."""
        arr = np.asarray(k, dtype=np.float32)
        a, b = self._split_pairs(arr)
        angle = phi if inverse else -phi
        cos_a = np.cos(angle).astype(np.float32)
        sin_a = np.sin(angle).astype(np.float32)
        # Broadcast across leading dims
        a_rot = cos_a * a - sin_a * b
        b_rot = sin_a * a + cos_a * b
        return self._merge_pairs(a_rot, b_rot)

    def compress_k_pe_kronecker(
        self,
        k_pe: np.ndarray,
        p: int = 8,
        q: int = 8,
        rank: int = 1,
        factor_bits: Literal[8, 16] = 8,
    ) -> KroneckerKPePayload:
        """Compress `k_pe` vectors of dim `p * q` via rank-`r` Kronecker/SVD factorization."""
        arr = np.asarray(k_pe, dtype=np.float32)
        orig_shape = tuple(arr.shape)
        d = orig_shape[-1]
        if p * q != d:
            raise ValueError(f"p*q ({p}*{q}={p*q}) must equal k_pe dim ({d})")
        if rank < 1 or rank > min(p, q):
            raise ValueError(f"rank must be in [1, {min(p, q)}], got {rank}")

        flat = arr.reshape(-1, p, q)
        u_full, s_full, vt_full = np.linalg.svd(flat, full_matrices=False)
        # Keep top-`rank` components: shapes (N, rank, p), (N, rank), (N, rank, q)
        u_r = np.transpose(u_full[:, :, :rank], (0, 2, 1)).astype(np.float32)
        s_r = s_full[:, :rank].astype(np.float16)
        v_r = vt_full[:, :rank, :].astype(np.float32)

        lead = orig_shape[:-1]
        if factor_bits == 16:
            return KroneckerKPePayload(
                u_factors=u_r.astype(np.float16).reshape(*lead, rank, p),
                v_factors=v_r.astype(np.float16).reshape(*lead, rank, q),
                u_scales_f16=None,
                v_scales_f16=None,
                singular_f16=s_r.reshape(*lead, rank),
                orig_shape=orig_shape,
                p=p,
                q=q,
                rank=rank,
                factor_bits=16,
            )

        # Symmetric INT8 quantization of unit-norm singular vectors u_r and v_r
        u_max = np.maximum(np.max(np.abs(u_r), axis=-1, keepdims=True), 1e-6)
        v_max = np.maximum(np.max(np.abs(v_r), axis=-1, keepdims=True), 1e-6)
        u_scale = (u_max / 127.0).astype(np.float16)
        v_scale = (v_max / 127.0).astype(np.float16)
        u_q = np.clip(np.rint(u_r / u_scale.astype(np.float32)), -127, 127).astype(np.int8)
        v_q = np.clip(np.rint(v_r / v_scale.astype(np.float32)), -127, 127).astype(np.int8)

        return KroneckerKPePayload(
            u_factors=u_q.reshape(*lead, rank, p),
            v_factors=v_q.reshape(*lead, rank, q),
            u_scales_f16=u_scale.squeeze(-1).reshape(*lead, rank),
            v_scales_f16=v_scale.squeeze(-1).reshape(*lead, rank),
            singular_f16=s_r.reshape(*lead, rank),
            orig_shape=orig_shape,
            p=p,
            q=q,
            rank=rank,
            factor_bits=8,
        )

    @staticmethod
    def decompress_k_pe_kronecker(payload: KroneckerKPePayload) -> np.ndarray:
        """Reconstruct `k_pe` from a `KroneckerKPePayload`."""
        n = int(math.prod(payload.orig_shape[:-1]))
        r, p, q = payload.rank, payload.p, payload.q
        s_f32 = payload.singular_f16.reshape(n, r).astype(np.float32)

        if payload.factor_bits == 16:
            u_f32 = payload.u_factors.reshape(n, r, p).astype(np.float32)
            v_f32 = payload.v_factors.reshape(n, r, q).astype(np.float32)
        else:
            assert payload.u_scales_f16 is not None and payload.v_scales_f16 is not None
            u_s = payload.u_scales_f16.reshape(n, r, 1).astype(np.float32)
            v_s = payload.v_scales_f16.reshape(n, r, 1).astype(np.float32)
            u_f32 = payload.u_factors.reshape(n, r, p).astype(np.float32) * u_s
            v_f32 = payload.v_factors.reshape(n, r, q).astype(np.float32) * v_s

        # Outer product sum: (n, r, p, 1) * (n, r, 1, q) * (n, r, 1, 1) -> sum over r
        rec = np.einsum("nr,nrp,nrq->npq", s_f32, u_f32, v_f32)
        return rec.reshape(*payload.orig_shape).astype(np.float32, copy=False)

    @staticmethod
    def estimate_mla_compression(
        *,
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 64,
        k_pe_mode: Literal["trq2bit", "kronecker_r1_int8", "kronecker_r2_int8", "kronecker_r1_fp16"] = "trq2bit",
        group_size: int = 128,
    ) -> MLACompressionEstimate:
        """Compute exact MLA `bytes/L/tok` vs the `324 B/L/tok` (`MLA_3B_FP16KPE`) baseline."""
        if kv_lora_rank % group_size != 0 or kv_lora_rank % 16 != 0:
            raise ValueError(f"kv_lora_rank={kv_lora_rank} must be divisible by group_size={group_size} and 16")
        # Baseline MLA 3-bit c_KV + FP16 k_pe
        base_c_kv = (kv_lora_rank // 8) * 3 + 2
        base_k_pe = qk_rope_head_dim * 2
        base_raw = base_c_kv + base_k_pe
        base_aligned = ((base_raw + 3) // 4) * 4

        # TRQ-2Bit c_KV: 2 bits/dim + 2B FP16 scale per group
        n_groups_c = kv_lora_rank // group_size
        trq2_c_kv = (kv_lora_rank // 4) + (n_groups_c * 2)

        if k_pe_mode == "trq2bit":
            trq2_k_pe = (qk_rope_head_dim // 4) + 2  # 16 + 2 = 18 B for d_rope=64
        elif k_pe_mode == "kronecker_r1_int8":
            p = int(round(math.sqrt(qk_rope_head_dim)))
            q = qk_rope_head_dim // p
            trq2_k_pe = (p + q) + 6  # 16 + 6 = 22 B for 8x8 rank-1 int8
        elif k_pe_mode == "kronecker_r2_int8":
            p = int(round(math.sqrt(qk_rope_head_dim)))
            q = qk_rope_head_dim // p
            trq2_k_pe = 2 * ((p + q) + 6)  # 44 B for 8x8 rank-2 int8
        elif k_pe_mode == "kronecker_r1_fp16":
            p = int(round(math.sqrt(qk_rope_head_dim)))
            q = qk_rope_head_dim // p
            trq2_k_pe = (p + q) * 2 + 2  # 34 B for 8x8 rank-1 fp16
        else:
            raise ValueError(f"Unknown k_pe_mode: {k_pe_mode!r}")

        trq2_total = trq2_c_kv + trq2_k_pe
        trq2_aligned = ((trq2_total + 3) // 4) * 4

        return MLACompressionEstimate(
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            baseline_bytes_per_layer_tok=base_aligned,
            baseline_k_pe_bytes=base_k_pe,
            trq2_c_kv_bytes=trq2_c_kv,
            trq2_k_pe_bytes=trq2_k_pe,
            trq2_total_bytes_per_layer_tok=trq2_total,
            trq2_aligned_bytes_per_layer_tok=trq2_aligned,
            k_pe_mode=k_pe_mode,
            reduction_vs_3bit_mla=round(base_aligned / trq2_aligned, 4),
            k_pe_tax_reduction=round(base_k_pe / trq2_k_pe, 4),
        )


# ---------------------------------------------------------------------------
# Convenience Metrics (SNR & Cosine Similarity)
# ---------------------------------------------------------------------------

def quantization_metrics(ref: np.ndarray, hat: np.ndarray) -> dict[str, float]:
    """Compute SNR (dB), mean cosine similarity, and relative L2 error."""
    r = np.asarray(ref, dtype=np.float64)
    h = np.asarray(hat, dtype=np.float64)
    diff = r - h
    sig_pow = float(np.mean(r * r))
    err_pow = float(np.mean(diff * diff))
    snr_db = 10.0 * math.log10((sig_pow + 1e-12) / (err_pow + 1e-12))

    r_flat = r.reshape(-1, r.shape[-1])
    h_flat = h.reshape(-1, h.shape[-1])
    dots = np.sum(r_flat * h_flat, axis=-1)
    norms = np.linalg.norm(r_flat, axis=-1) * np.linalg.norm(h_flat, axis=-1) + 1e-12
    mean_cos = float(np.mean(dots / norms))
    rel_l2 = math.sqrt((err_pow + 1e-12) / (sig_pow + 1e-12))
    return {
        "snr_db": snr_db,
        "mean_cosine": mean_cos,
        "rel_l2": rel_l2,
    }
