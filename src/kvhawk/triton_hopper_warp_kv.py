"""KVHawk v1.2.0: `Hopper-4bit-KV` (KVH-027) — Warp-Specialized Producer/Consumer Pipelining
& Register-Fed Tensor-Core 3-Bit / 4-Bit Decode Kernel.

Solves why naive quantized KV kernels stall at 10%–19% of peak HBM bandwidth (e.g. our
`762f799` `lo48/hi48` kernel saturating at ~295 GB/s on A100's 1,555 GB/s HBM):
  1. **Below the ~7 thread-inst/byte issue budget (Zero-Point-Factored Affine Unpack)**:
     - **4-Bit Contiguous Nibble (`uint8`, `D//2` bytes/token)**:
       Packs 2x 4-bit codes per byte (`lo = b & 15`, `hi = b >> 4`) in contiguous
       `[B, H_kv, S, D // 2]` HBM layout (16B-aligned for TMA / `LDG.128` / `cp.async`).
       Factors the symmetric zero-point `7.5` OUT of the inner loop:
         `q · ((code - 7.5) * k_sc) = k_sc * (q · code) - 7.5 * k_sc * sum(q)`
         `sum_j p_j * ((code_j - 7.5) * v_sc_j) = sum_j (p_j * v_sc_j) * code_j - 7.5 * sum_j (p_j * v_sc_j)`
       Result: **4 thread-instructions/byte (2 inst/elem)** — well below Hopper's ~7.2 inst/byte
       issue ceiling so ALU never bottlenecks HBM!
     - **3-Bit Pure-`uint32` `4x24` Contiguous Format (`3.000 bits/coord`, ZERO `uint64`)**:
       Eliminates `762f799`'s emulated `uint64` shifts AND its 24-stream strided TLB layout.
       Packs each 32-dim block into 4x 24-bit groups across 3 contiguous `uint32` words in
       `[B, H_kv, S, 3, D // 32]` layout. Reconstructs 4 native `uint32` words with 5 ops/32 elems,
       unpacks with native 32-bit `SHR.U32 + AND 7`, and factors `zp = 3.5` out of the loop!
  2. **Warp-Specialized Producer/Consumer Pipelining & Register-Fed `tl.dot` Tensor-Core MMA**:
     - Tiles the entire GQA query group `Q [BLOCK_H, D_TILE]` against register-unpacked
       `K^T [D_TILE, BLOCK_N]` and `P_v [BLOCK_H, BLOCK_N]` against `V [BLOCK_N, D_TILE]`
       directly on Tensor Cores (`tl.dot`), with software-pipelined async load stages
       (`num_stages=3..4`, `num_warps=4..8`) and optional Hopper/Blackwell TMA
       (`tl.make_tensor_descriptor`) + `warp_specialize=True` scheduling with clean Ampere/Ada fallback.
  3. **Zero-Overhead Single-Pass (`num_splits == 1`) & Adaptive Split-K**:
     - Avoids over-splitting at short `S` or large `B`; when `num_splits == 1`, writes
       directly to `out` with zero reduction kernel launch.

STRICT ZERO_TORCH_OK ON IMPORT:
    `torch` and `triton` are lazily imported inside GPU functions only. Pure-NumPy
    pack/unpack/quantize/dequantize and `RooflineAudit` run on CPU with zero `torch`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

HOPPER_WARP_KV_SCHEMA = "kvhawk.triton_hopper_warp_kv/v1"

# Symmetric uniform quantization zero-points and Gaussian-optimal steps
ZP_4BIT: float = 7.5
ZP_3BIT: float = 3.5
# Optimal uniform 3-bit step for N(0, 1) (Lloyd-Max uniform quantizer: 14.27 dB SNR)
UNIFORM_3BIT_GAUSSIAN_STEP: float = 0.5860


# ---------------------------------------------------------------------------
# CPU-Side Instruction-Budget & Roofline Analyzer (STRICT ZERO_TORCH_OK)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUProfile:
    """Hardware roofline parameters for NVIDIA datacenter/workstation GPUs."""

    name: str
    sm_arch: int
    num_sms: int
    peak_hbm_gbs: float
    boost_clock_ghz: float
    fp16_tc_tflops: float
    supports_tma: bool
    supports_warp_spec: bool
    schedulers_per_sm: int = 4
    threads_per_warp: int = 32

    @property
    def issue_budget_inst_per_byte(self) -> float:
        """Theoretical warp-scheduler thread-instructions issued per byte of peak HBM."""
        # Each scheduler issues up to 1 warp instruction (32 thread-insts) per cycle.
        # Peak thread-instructions/sec = num_sms * schedulers_per_sm * 32 * clock_GHz * 1e9
        # Divided by peak_hbm_gbs * 1e9 bytes/sec:
        return (
            float(self.num_sms)
            * float(self.schedulers_per_sm)
            * float(self.threads_per_warp)
            * float(self.boost_clock_ghz)
            / float(self.peak_hbm_gbs)
        )


GPU_PROFILES: dict[str, GPUProfile] = {
    "A100": GPUProfile(
        name="NVIDIA A100-SXM4-40GB",
        sm_arch=80,
        num_sms=108,
        peak_hbm_gbs=1555.0,
        boost_clock_ghz=1.41,
        fp16_tc_tflops=312.0,
        supports_tma=False,
        supports_warp_spec=False,
    ),
    "A100_80GB": GPUProfile(
        name="NVIDIA A100-SXM4-80GB",
        sm_arch=80,
        num_sms=108,
        peak_hbm_gbs=2039.0,
        boost_clock_ghz=1.41,
        fp16_tc_tflops=312.0,
        supports_tma=False,
        supports_warp_spec=False,
    ),
    "H100": GPUProfile(
        name="NVIDIA H100-SXM5-80GB",
        sm_arch=90,
        num_sms=132,
        peak_hbm_gbs=3350.0,
        boost_clock_ghz=1.83,
        fp16_tc_tflops=989.0,
        supports_tma=True,
        supports_warp_spec=True,
    ),
    "H100_PCIE": GPUProfile(
        name="NVIDIA H100-PCIe-80GB",
        sm_arch=90,
        num_sms=114,
        peak_hbm_gbs=2000.0,
        boost_clock_ghz=1.62,
        fp16_tc_tflops=756.0,
        supports_tma=True,
        supports_warp_spec=True,
    ),
    "RTX_PRO_6000_BLACKWELL": GPUProfile(
        name="NVIDIA RTX PRO 6000 Blackwell",
        sm_arch=120,
        num_sms=188,
        peak_hbm_gbs=1792.0,
        boost_clock_ghz=2.61,
        fp16_tc_tflops=500.0,
        supports_tma=True,
        supports_warp_spec=True,
    ),
    "L4": GPUProfile(
        name="NVIDIA L4",
        sm_arch=89,
        num_sms=58,
        peak_hbm_gbs=300.0,
        boost_clock_ghz=2.04,
        fp16_tc_tflops=121.0,
        supports_tma=False,
        supports_warp_spec=False,
    ),
}


def resolve_gpu_profile(gpu_name: str) -> GPUProfile:
    """Match a CUDA device name string or shorthand key to a `GPUProfile`."""
    upper = gpu_name.upper()
    if upper in GPU_PROFILES:
        return GPU_PROFILES[upper]
    if "H100" in upper:
        return GPU_PROFILES["H100_PCIE"] if "PCIE" in upper else GPU_PROFILES["H100"]
    if "BLACKWELL" in upper or "RTX PRO 6000" in upper or "B200" in upper or "G4" in upper:
        return GPU_PROFILES["RTX_PRO_6000_BLACKWELL"]
    if "A100" in upper:
        return GPU_PROFILES["A100_80GB"] if "80GB" in upper else GPU_PROFILES["A100"]
    if "L4" in upper:
        return GPU_PROFILES["L4"]
    return GPU_PROFILES["A100"]


# Empirical instruction-per-element unpack costs (thread-instructions/elem in PTX/SASS):
_KERNEL_UNPACK_INST_PER_ELEM: dict[str, tuple[int, float, float]] = {
    # variant: (bits, unpack_inst_per_elem, overhead_inst_per_byte)
    "legacy_lut_3bit": (3, 18.0, 2.0),         # 3-plane gather + 7-way tl.where LUT
    "nope_3bit_lo48_u64": (3, 11.5, 1.5),      # emulated uint64 SHR + FP16 cubic poly
    "kvh027_3bit_u32_zpf": (3, 3.2, 0.8),      # pure uint32 4x24 + ZP-factored linear
    "kvh027_4bit_u8_zpf": (4, 2.0, 0.5),       # uint8 nibble (&15, >>4) + ZP-factored linear
}


def kv_bytes_per_token(head_dim: int, num_kv_heads: int, bits: int = 4) -> int:
    """Exact HBM bytes per token (K + V) for BF16, 4-bit nibble, or 3-bit `4x24` cache."""
    if bits == 16:
        return 2 * num_kv_heads * head_dim * 2
    if bits == 4:
        if head_dim % 2 != 0:
            raise ValueError(f"4-bit requires even head_dim, got {head_dim}")
        # D//2 bytes packed nibbles + 2 bytes fp16 scale
        bytes_per_vec = (head_dim // 2) + 2
        return 2 * num_kv_heads * bytes_per_vec
    if bits == 3:
        if head_dim % 32 != 0:
            raise ValueError(f"3-bit requires head_dim % 32 == 0, got {head_dim}")
        # 3 uint32 words per 32 dims (3.000 bits/coord) + 2 bytes fp16 scale
        bytes_per_vec = 3 * (head_dim // 32) * 4 + 2
        return 2 * num_kv_heads * bytes_per_vec
    raise ValueError(f"Unsupported bits={bits}")


@dataclass(frozen=True)
class TileSchedule:
    """Recommended kernel launch & tiling schedule for a given GPU and attention shape."""

    block_h: int
    block_n: int
    num_warps: int
    num_stages: int
    num_splits: int
    use_tma: bool
    warp_specialize: bool


@dataclass(frozen=True)
class RooflineAudit:
    """Instruction-budget & HBM roofline audit for a quantized KV decode kernel."""

    gpu_name: str
    variant: str
    bits: int
    head_dim: int
    num_kv_heads: int
    bytes_per_token_kv: int
    compression_vs_bf16: float
    unpack_inst_per_elem: float
    total_inst_per_byte: float
    issue_budget_inst_per_byte: float
    alu_bottlenecked: bool
    predicted_hbm_util_pct: float
    predicted_effective_bw_gbs: float
    predicted_bf16_equiv_bw_gbs: float
    recommended_schedule: TileSchedule

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommend_tile_schedule(
    gpu: str | GPUProfile,
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    bits: int = 4,
) -> TileSchedule:
    """Compute optimal `(block_h, block_n, num_warps, num_stages, num_splits, use_tma, warp_spec)`."""
    prof = resolve_gpu_profile(gpu) if isinstance(gpu, str) else gpu
    n_rep = max(1, num_q_heads // num_kv_heads)
    block_h = 16
    num_hg = (n_rep + block_h - 1) // block_h

    # Tile size & pipelining depth: keep register footprint <= 32 regs/thread (zero spill)
    if head_dim == 128:
        block_n = 128 if (bits == 4 and prof.sm_arch >= 90) else 64
        num_warps = 4 if block_n == 64 else 8
        num_stages = 4 if prof.sm_arch >= 90 else 3
    elif head_dim == 256:
        block_n = 64
        num_warps = 4
        num_stages = 3
    else:  # D=512
        block_n = 64
        num_warps = 4
        num_stages = 2

    # Adaptive Split-K: target ~2-3 waves of CTAs, but keep >= 512 tokens/split to avoid
    # launch/reduction overhead dominating short sequences.
    base_ctas = max(1, batch_size * num_kv_heads * num_hg)
    min_tokens_per_split = max(block_n * 4, 256)
    max_useful_splits = max(1, seq_len // min_tokens_per_split)
    target_ctas = prof.num_sms * 2
    if base_ctas >= prof.num_sms:
        num_splits = 1
    else:
        desired = max(1, (target_ctas + base_ctas - 1) // base_ctas)
        desired = min(desired, max_useful_splits, 64)
        p = 1
        while (p << 1) <= desired:
            p <<= 1
        num_splits = p

    use_tma = bool(prof.supports_tma and bits == 4 and head_dim == 128)
    warp_spec = bool(prof.supports_warp_spec and num_warps >= 4 and num_stages >= 3)
    return TileSchedule(
        block_h=block_h,
        block_n=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
        num_splits=num_splits,
        use_tma=use_tma,
        warp_specialize=warp_spec,
    )


def analyze_roofline(
    gpu: str | GPUProfile,
    variant: str,
    *,
    batch_size: int = 1,
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
    seq_len: int = 65536,
    head_dim: int = 128,
) -> RooflineAudit:
    """Audit instruction budget vs HBM roofline for a given GPU and KV kernel variant."""
    if variant not in _KERNEL_UNPACK_INST_PER_ELEM:
        raise ValueError(
            f"Unknown variant={variant!r}; expected one of {sorted(_KERNEL_UNPACK_INST_PER_ELEM)}"
        )
    prof = resolve_gpu_profile(gpu) if isinstance(gpu, str) else gpu
    bits, unpack_inst_elem, overhead_inst_byte = _KERNEL_UNPACK_INST_PER_ELEM[variant]

    b_kv = kv_bytes_per_token(head_dim, num_kv_heads, bits=bits)
    b_bf16 = kv_bytes_per_token(head_dim, num_kv_heads, bits=16)
    comp = float(b_bf16) / float(b_kv)

    # Elements per byte of packed payload (2.0 for 4-bit, 2.667 for 3-bit)
    elems_per_byte = 8.0 / float(bits)
    total_inst_byte = unpack_inst_elem * elems_per_byte + overhead_inst_byte
    budget = prof.issue_budget_inst_per_byte
    alu_bottlenecked = total_inst_byte > budget

    # Sustainable HBM utilization cap ~82% (addressing, refresh, softmax, split-K)
    raw_util = min(0.82, 0.82 * (budget / max(total_inst_byte, 1e-6)))
    eff_bw = prof.peak_hbm_gbs * raw_util
    bf16_equiv = eff_bw * comp

    sched = recommend_tile_schedule(
        prof, batch_size, num_q_heads, num_kv_heads, seq_len, head_dim, bits=bits
    )
    return RooflineAudit(
        gpu_name=prof.name,
        variant=variant,
        bits=bits,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        bytes_per_token_kv=b_kv,
        compression_vs_bf16=round(comp, 3),
        unpack_inst_per_elem=unpack_inst_elem,
        total_inst_per_byte=round(total_inst_byte, 2),
        issue_budget_inst_per_byte=round(budget, 2),
        alu_bottlenecked=alu_bottlenecked,
        predicted_hbm_util_pct=round(raw_util * 100.0, 2),
        predicted_effective_bw_gbs=round(eff_bw, 1),
        predicted_bf16_equiv_bw_gbs=round(bf16_equiv, 1),
        recommended_schedule=sched,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy 4-Bit Nibble & 3-Bit `4x24` Pack / Unpack (STRICT ZERO_TORCH_OK)
# ---------------------------------------------------------------------------


def pack_4bit_nibbles_np(codes: np.ndarray) -> np.ndarray:
    """Pack 4-bit unsigned codes `[B, H_kv, S, D]` -> `[B, H_kv, S, D // 2]` uint8.

    Even dims `2i` in low nibble `[0:4]`, odd dims `2i+1` in high nibble `[4:8]`.
    100% contiguous along `D // 2` (64B/128B/256B per token, TMA 16B-aligned).
    """
    arr = np.asarray(codes, dtype=np.uint8)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D codes [B, H_kv, S, D], got {arr.shape}")
    b, h_kv, s, d = arr.shape
    if d % 2 != 0:
        raise ValueError(f"Head dim D must be even for 4-bit packing, got {d}")
    pairs = (arr & np.uint8(0x0F)).reshape(b, h_kv, s, d // 2, 2)
    return (pairs[..., 0] | (pairs[..., 1] << np.uint8(4))).astype(np.uint8)


def unpack_4bit_nibbles_np(packed: np.ndarray) -> np.ndarray:
    """Unpack `[B, H_kv, S, D // 2]` uint8 -> `[B, H_kv, S, D]` uint8 codes in `0..15`."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D packed [B, H_kv, S, D//2], got {arr.shape}")
    b, h_kv, s, half_d = arr.shape
    lo = arr & np.uint8(0x0F)
    hi = arr >> np.uint8(4)
    return np.stack([lo, hi], axis=-1).reshape(b, h_kv, s, half_d * 2)


def quantize_4bit_affine_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[B, H_kv, S, D]` float -> `(packed [B, H_kv, S, D//2] uint8, scale [B, H_kv, S] fp16)`.

    Symmetric zero-point `7.5`: `x_hat = (code - 7.5) * scale`.
    """
    xf = np.asarray(x, dtype=np.float32)
    if xf.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B, H_kv, S, D], got {xf.shape}")
    max_abs = np.max(np.abs(xf), axis=-1, keepdims=True)
    scale = np.maximum(max_abs / ZP_4BIT, 1e-6).astype(np.float32)
    codes = np.clip(np.rint(xf / scale + ZP_4BIT), 0, 15).astype(np.uint8)
    packed = pack_4bit_nibbles_np(codes)
    return packed, scale[..., 0].astype(np.float16)


def dequantize_4bit_affine_np(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize 4-bit nibble cache back to `[B, H_kv, S, D]` float32."""
    codes = unpack_4bit_nibbles_np(packed).astype(np.float32)
    return (codes - ZP_4BIT) * np.asarray(scales, dtype=np.float32)[..., None]


def pack_3bit_4x24_np(codes: np.ndarray) -> np.ndarray:
    """Pack 3-bit unsigned codes `[B, H_kv, S, D]` -> `[B, H_kv, S, 3, D // 32]` int32 (`uint32` view).

    Pure-32-bit `4x24` layout (ZERO `uint64` shifts needed on GPU!):
    Each 32-dim chunk splits into 4 groups of 8x 3-bit codes (`g0, g1, g2, g3`, 24 bits each)
    packed tightly into 3 contiguous `uint32` words (`96 bits = 3.000 bits/coord`):
      - `w0 = g0 | ((g1 & 0xFF) << 24)`
      - `w1 = (g1 >> 8) | ((g2 & 0xFFFF) << 16)`
      - `w2 = (g2 >> 16) | (g3 << 8)`
    """
    arr = np.asarray(codes, dtype=np.uint32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D codes [B, H_kv, S, D], got {arr.shape}")
    b, h_kv, s, d = arr.shape
    if d % 32 != 0:
        raise ValueError(f"Head dim D must be a multiple of 32, got {d}")
    w_words = d // 32
    # [B, H_kv, S, W_WORDS, 4, 8]
    c = (arr & np.uint32(7)).reshape(b, h_kv, s, w_words, 4, 8)
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(3)
    g = np.bitwise_or.reduce(c << shifts, axis=-1)  # [B, H_kv, S, W_WORDS, 4]
    g0, g1, g2, g3 = g[..., 0], g[..., 1], g[..., 2], g[..., 3]

    w0 = g0 | ((g1 & np.uint32(0xFF)) << np.uint32(24))
    w1 = (g1 >> np.uint32(8)) | ((g2 & np.uint32(0xFFFF)) << np.uint32(16))
    w2 = (g2 >> np.uint32(16)) | (g3 << np.uint32(8))

    out = np.stack([w0, w1, w2], axis=3).astype(np.uint32)  # [B, H_kv, S, 3, W_WORDS]
    return np.ascontiguousarray(out).view(np.int32)


def unpack_3bit_4x24_np(packed: np.ndarray) -> np.ndarray:
    """Unpack `[B, H_kv, S, 3, W_WORDS]` int32 -> `[B, H_kv, S, W_WORDS * 32]` uint8 (`0..7`)."""
    arr = np.asarray(packed).view(np.uint32)
    if arr.ndim != 5 or arr.shape[3] != 3:
        raise ValueError(f"Expected 5D packed [B, H_kv, S, 3, W_WORDS], got {arr.shape}")
    b, h_kv, s, _, w_words = arr.shape
    w0 = arr[:, :, :, 0, :]
    w1 = arr[:, :, :, 1, :]
    w2 = arr[:, :, :, 2, :]

    g0 = w0 & np.uint32(0xFFFFFF)
    g1 = ((w0 >> np.uint32(24)) | (w1 << np.uint32(8))) & np.uint32(0xFFFFFF)
    g2 = ((w1 >> np.uint32(16)) | (w2 << np.uint32(16))) & np.uint32(0xFFFFFF)
    g3 = (w2 >> np.uint32(8)) & np.uint32(0xFFFFFF)

    g = np.stack([g0, g1, g2, g3], axis=-1)  # [B, H_kv, S, W_WORDS, 4]
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(3)
    codes = ((g[..., None] >> shifts) & np.uint32(7)).astype(np.uint8)
    return codes.reshape(b, h_kv, s, w_words * 32)


def quantize_3bit_affine_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[B, H_kv, S, D]` float -> `(packed [B, H_kv, S, 3, D//32] int32, scale [B, H_kv, S] fp16)`.

    Gaussian-optimal symmetric uniform 3-bit (`zp = 3.5`, `step = rms * 0.586`):
      `x_hat = (code - 3.5) * scale`
    """
    xf = np.asarray(x, dtype=np.float32)
    if xf.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B, H_kv, S, D], got {xf.shape}")
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-12)
    scale = np.maximum(rms * UNIFORM_3BIT_GAUSSIAN_STEP, 1e-6).astype(np.float32)
    codes = np.clip(np.rint(xf / scale + ZP_3BIT), 0, 7).astype(np.uint8)
    packed = pack_3bit_4x24_np(codes)
    return packed, scale[..., 0].astype(np.float16)


def dequantize_3bit_affine_np(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize 3-bit `4x24` cache back to `[B, H_kv, S, D]` float32."""
    codes = unpack_3bit_4x24_np(packed).astype(np.float32)
    return (codes - ZP_3BIT) * np.asarray(scales, dtype=np.float32)[..., None]


# ---------------------------------------------------------------------------
# Lazy-Loaded GPU PyTorch + Triton Implementation (`KVH-027`)
# ---------------------------------------------------------------------------

_HOPPER_TRITON_CACHE: dict[str, Any] | None = None


def pack_4bit_nibbles_torch(codes: Any) -> Any:
    """Vectorized GPU pack `[B, H_kv, S, D]` -> `[B, H_kv, S, D // 2]` uint8."""
    import torch

    b, h_kv, s, d = codes.shape
    c = (codes.to(torch.uint8) & 0x0F).reshape(b, h_kv, s, d // 2, 2)
    return (c[..., 0] | (c[..., 1] << 4)).contiguous()


def quantize_4bit_affine_torch(x: Any) -> tuple[Any, Any]:
    """GPU quantize `[B, H_kv, S, D]` -> `(packed [B, H_kv, S, D//2] uint8, scale [B, H_kv, S] fp16)`."""
    import torch

    xf = x.float()
    max_abs = xf.abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / ZP_4BIT).clamp(min=1e-6)
    codes = torch.round(xf / scale + ZP_4BIT).clamp(0, 15).to(torch.uint8)
    return pack_4bit_nibbles_torch(codes), scale.squeeze(-1).to(torch.float16).contiguous()


def dequantize_4bit_affine_torch(packed: Any, scales: Any, out_dtype: Any = None) -> Any:
    """GPU reference dequantization of 4-bit nibble cache -> `[B, H_kv, S, D]`."""
    import torch

    b, h_kv, s, half_d = packed.shape
    lo = (packed & 0x0F).float()
    hi = (packed >> 4).float()
    codes = torch.stack([lo, hi], dim=-1).reshape(b, h_kv, s, half_d * 2)
    out = (codes - ZP_4BIT) * scales.float().unsqueeze(-1)
    return out.to(out_dtype) if out_dtype is not None else out


def pack_3bit_4x24_torch(codes: Any) -> Any:
    """Vectorized GPU pack `[B, H_kv, S, D]` -> `[B, H_kv, S, 3, D // 32]` int32 (`4x24`)."""
    import torch

    b, h_kv, s, d = codes.shape
    w_words = d // 32
    c = (codes.to(torch.int64) & 7).reshape(b, h_kv, s, w_words, 4, 8)
    shifts = torch.arange(8, device=codes.device, dtype=torch.int64) * 3
    g = (c << shifts).sum(dim=-1)  # [B, H_kv, S, W_WORDS, 4]
    g0, g1, g2, g3 = g[..., 0], g[..., 1], g[..., 2], g[..., 3]

    w0 = (g0 | ((g1 & 0xFF) << 24)).to(torch.int32)
    w1 = ((g1 >> 8) | ((g2 & 0xFFFF) << 16)).to(torch.int32)
    w2 = ((g2 >> 16) | (g3 << 8)).to(torch.int32)
    return torch.stack([w0, w1, w2], dim=3).contiguous()


def quantize_3bit_affine_torch(x: Any) -> tuple[Any, Any]:
    """GPU quantize `[B, H_kv, S, D]` -> `(packed [B, H_kv, S, 3, D//32] int32, scale [B, H_kv, S] fp16)`."""
    import torch

    xf = x.float()
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True).clamp(min=1e-12))
    scale = (rms * UNIFORM_3BIT_GAUSSIAN_STEP).clamp(min=1e-6)
    codes = torch.round(xf / scale + ZP_3BIT).clamp(0, 7).to(torch.int32)
    return pack_3bit_4x24_torch(codes), scale.squeeze(-1).to(torch.float16).contiguous()


def dequantize_3bit_affine_torch(packed: Any, scales: Any, out_dtype: Any = None) -> Any:
    """GPU reference dequantization of 3-bit `4x24` cache -> `[B, H_kv, S, D]`."""
    import torch

    b, h_kv, s, _, w_words = packed.shape
    w0 = packed[:, :, :, 0, :].to(torch.int64) & 0xFFFFFFFF
    w1 = packed[:, :, :, 1, :].to(torch.int64) & 0xFFFFFFFF
    w2 = packed[:, :, :, 2, :].to(torch.int64) & 0xFFFFFFFF

    g0 = w0 & 0xFFFFFF
    g1 = ((w0 >> 24) | (w1 << 8)) & 0xFFFFFF
    g2 = ((w1 >> 16) | (w2 << 16)) & 0xFFFFFF
    g3 = (w2 >> 8) & 0xFFFFFF

    g = torch.stack([g0, g1, g2, g3], dim=-1)
    shifts = torch.arange(8, device=packed.device, dtype=torch.int64) * 3
    codes = ((g.unsqueeze(-1) >> shifts) & 7).float().reshape(b, h_kv, s, w_words * 32)
    out = (codes - ZP_3BIT) * scales.float().unsqueeze(-1)
    return out.to(out_dtype) if out_dtype is not None else out


def _probe_hopper_features() -> dict[str, bool]:
    """Detect whether the active CUDA device + Triton build support TMA & warp_specialize."""
    import torch
    import triton.language as tl

    cc_major, _ = torch.cuda.get_device_capability()
    has_tma_api = hasattr(tl, "make_tensor_descriptor")
    return {
        "cc_major": cc_major,
        "supports_tma": bool(cc_major >= 9 and has_tma_api),
        "supports_warp_spec": bool(cc_major >= 9),
    }


def _get_hopper_triton_kernels() -> dict[str, Any]:
    """Compile and cache KVH-027 4-bit and 3-bit Register-Fed Tensor-Core Triton kernels."""
    global _HOPPER_TRITON_CACHE
    if _HOPPER_TRITON_CACHE is not None:
        return _HOPPER_TRITON_CACHE

    import triton
    import triton.language as tl

    @triton.jit
    def _unpack_4bit_nibble_tile(packed_u8, BLOCK_N: tl.constexpr, D_TILE: tl.constexpr):
        """4-inst/byte (2 inst/elem) branchless 4-bit nibble unpack -> `[BLOCK_N, D_TILE]` fp16."""
        lo = (packed_u8 & 0x0F).to(tl.float16)
        hi = (packed_u8 >> 4).to(tl.float16)
        return tl.reshape(tl.join(lo, hi), (BLOCK_N, D_TILE))

    @triton.jit
    def _unpack_3bit_4x24_tile(
        w0,
        w1,
        w2,
        shift_8,
        BLOCK_N: tl.constexpr,
        W_TILE: tl.constexpr,
        D_TILE: tl.constexpr,
    ):
        """Pure-uint32 (ZERO uint64) 4x24 3-bit unpack -> `[BLOCK_N, D_TILE]` fp16."""
        g0 = w0
        g1 = (w0 >> 24) | (w1 << 8)
        g2 = (w1 >> 16) | (w2 << 16)
        g3 = w2 >> 8
        # Exact [g0, g1, g2, g3] sequential order via nested 2x2 join:
        g02 = tl.join(g0, g2)
        g13 = tl.join(g1, g3)
        g_all = tl.reshape(tl.join(g02, g13), (BLOCK_N, W_TILE * 4))
        codes = ((g_all[:, :, None] >> shift_8[None, None, :]) & 7).to(tl.float16)
        return tl.reshape(codes, (BLOCK_N, D_TILE))

    @triton.jit
    def _hopper_4bit_d128_kernel(
        q_ptr,
        k_pack_ptr,
        k_scale_ptr,
        v_pack_ptr,
        v_scale_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        out_ptr,
        S_len,
        split_size,
        H_kv,
        n_rep,
        num_hg,
        scale,
        stride_q_b,
        stride_q_hkv,
        stride_q_rep,
        stride_kp_b,
        stride_kp_h,
        stride_kp_s,
        stride_ks_b,
        stride_ks_h,
        stride_vp_b,
        stride_vp_h,
        stride_vp_s,
        stride_vs_b,
        stride_vs_h,
        stride_pm_b,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_b,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_o_b,
        stride_o_hkv,
        stride_o_rep,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        USE_TMA: tl.constexpr,
        WARP_SPEC: tl.constexpr,
    ):
        """KVH-027 D=128 4-Bit ZP-Factored Register-Fed Tensor-Core Decode Kernel."""
        pid0 = tl.program_id(0)
        split_id = tl.program_id(1)

        b_stride = H_kv * num_hg
        b_idx = pid0 // b_stride
        rem = pid0 % b_stride
        h_kv = rem // num_hg
        hg = rem % num_hg

        h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < n_rep
        d_offs = tl.arange(0, 128)
        hd_offs = tl.arange(0, 64)

        split_start = split_id * split_size
        split_end = tl.minimum(S_len, split_start + split_size)

        q_base = (
            b_idx.to(tl.int64) * stride_q_b
            + h_kv.to(tl.int64) * stride_q_hkv
            + h_offs[:, None].to(tl.int64) * stride_q_rep
        )
        # Load entire Q [BLOCK_H, 128] once into registers (4 KB)
        q_mat = tl.load(q_ptr + q_base + d_offs[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
        # Precompute scalar sum(Q) per head ONCE outside loop -> eliminates `- 7.5` from inner loop!
        q_sum_zp = tl.sum(q_mat.to(tl.float32), axis=1) * 7.5

        kp_base = b_idx.to(tl.int64) * stride_kp_b + h_kv.to(tl.int64) * stride_kp_h
        ks_base = b_idx.to(tl.int64) * stride_ks_b + h_kv.to(tl.int64) * stride_ks_h
        vp_base = b_idx.to(tl.int64) * stride_vp_b + h_kv.to(tl.int64) * stride_vp_h
        vs_base = b_idx.to(tl.int64) * stride_vs_b + h_kv.to(tl.int64) * stride_vs_h

        if USE_TMA:
            k_desc = tl.make_tensor_descriptor(
                k_pack_ptr + kp_base,
                shape=[S_len, 64],
                strides=[stride_kp_s, 1],
                block_shape=[BLOCK_N, 64],
            )
            v_desc = tl.make_tensor_descriptor(
                v_pack_ptr + vp_base,
                shape=[S_len, 64],
                strides=[stride_vp_s, 1],
                block_shape=[BLOCK_N, 64],
            )

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        zp_v_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for ks in tl.range(split_start, split_end, BLOCK_N, num_stages=NUM_STAGES, warp_specialize=WARP_SPEC):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end

            # 1. Async pipelined contiguous load of packed 4-bit K [BLOCK_N, 64] uint8
            if USE_TMA:
                k_u8 = k_desc.load([ks, 0])
            else:
                k_u8 = tl.load(
                    k_pack_ptr + kp_base + k_offs[:, None] * stride_kp_s + hd_offs[None, :].to(tl.int64),
                    mask=k_mask[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
            k_sc = tl.load(k_scale_ptr + ks_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)

            # 2. 4-inst/byte nibble unpack + single full-D Tensor Core QK^T MMA
            k_mat = _unpack_4bit_nibble_tile(k_u8, BLOCK_N, 128)
            dot = tl.dot(q_mat, tl.trans(k_mat), out_dtype=tl.float32)
            scores = (dot - q_sum_zp[:, None]) * (k_sc[None, :] * scale)
            valid = h_mask[:, None] & k_mask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            # 3. Online softmax + scalar V zero-point tracking
            v_sc = tl.load(v_scale_ptr + vs_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * v_sc[None, :]
            zp_v_acc = zp_v_acc * alpha + 7.5 * tl.sum(p_v, axis=1)
            p_v_h = p_v.to(tl.float16)

            # 4. Async pipelined contiguous load of packed 4-bit V [BLOCK_N, 64] uint8 + Tensor Core PV
            if USE_TMA:
                v_u8 = v_desc.load([ks, 0])
            else:
                v_u8 = tl.load(
                    v_pack_ptr + vp_base + k_offs[:, None] * stride_vp_s + hd_offs[None, :].to(tl.int64),
                    mask=k_mask[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
            v_mat = _unpack_4bit_nibble_tile(v_u8, BLOCK_N, 128)
            acc = tl.dot(p_v_h, v_mat, acc=acc * alpha[:, None], out_dtype=tl.float32)
            m_i = m_new

        # Apply exact algebraic V zero-point correction ONCE after the entire loop!
        acc = acc - zp_v_acc[:, None]

        if SINGLE_PASS:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out_mat = (acc * inv_l[:, None]).to(out_ptr.dtype.element_ty)
            o_base = (
                b_idx.to(tl.int64) * stride_o_b
                + h_kv.to(tl.int64) * stride_o_hkv
                + h_offs[:, None].to(tl.int64) * stride_o_rep
            )
            tl.store(out_ptr + o_base + d_offs[None, :].to(tl.int64), out_mat, mask=h_mask[:, None])
        else:
            pm_base = (
                b_idx.to(tl.int64) * stride_pm_b
                + h_kv.to(tl.int64) * stride_pm_hkv
                + h_offs.to(tl.int64) * stride_pm_rep
                + split_id
            )
            tl.store(part_m_ptr + pm_base, m_i, mask=h_mask)
            tl.store(part_l_ptr + pm_base, l_i, mask=h_mask)
            pa_base = (
                part_acc_ptr
                + b_idx.to(tl.int64) * stride_pa_b
                + h_kv.to(tl.int64) * stride_pa_hkv
                + h_offs[:, None].to(tl.int64) * stride_pa_rep
                + split_id.to(tl.int64) * stride_pa_sp
            )
            tl.store(pa_base + d_offs[None, :].to(tl.int64), acc, mask=h_mask[:, None])

    @triton.jit
    def _hopper_4bit_wide_kernel(
        q_ptr,
        k_pack_ptr,
        k_scale_ptr,
        v_pack_ptr,
        v_scale_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        out_ptr,
        S_len,
        split_size,
        H_kv,
        n_rep,
        num_hg,
        scale,
        stride_q_b,
        stride_q_hkv,
        stride_q_rep,
        stride_kp_b,
        stride_kp_h,
        stride_kp_s,
        stride_ks_b,
        stride_ks_h,
        stride_vp_b,
        stride_vp_h,
        stride_vp_s,
        stride_vs_b,
        stride_vs_h,
        stride_pm_b,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_b,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_o_b,
        stride_o_hkv,
        stride_o_rep,
        N_TILES: tl.constexpr,  # 2 for D=256, 4 for D=512 (128-dim tiles)
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        """KVH-027 Gemma-4 Wide-Head (D=256 / D=512) 4-Bit ZP-Factored Tensor-Core Decode."""
        pid0 = tl.program_id(0)
        split_id = tl.program_id(1)

        b_stride = H_kv * num_hg
        b_idx = pid0 // b_stride
        rem = pid0 % b_stride
        h_kv = rem // num_hg
        hg = rem % num_hg

        h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < n_rep
        d128_offs = tl.arange(0, 128)
        hd64_offs = tl.arange(0, 64)

        split_start = split_id * split_size
        split_end = tl.minimum(S_len, split_start + split_size)

        q_base = (
            b_idx.to(tl.int64) * stride_q_b
            + h_kv.to(tl.int64) * stride_q_hkv
            + h_offs[:, None].to(tl.int64) * stride_q_rep
        )
        kp_base = b_idx.to(tl.int64) * stride_kp_b + h_kv.to(tl.int64) * stride_kp_h
        ks_base = b_idx.to(tl.int64) * stride_ks_b + h_kv.to(tl.int64) * stride_ks_h
        vp_base = b_idx.to(tl.int64) * stride_vp_b + h_kv.to(tl.int64) * stride_vp_h
        vs_base = b_idx.to(tl.int64) * stride_vs_b + h_kv.to(tl.int64) * stride_vs_h

        q0 = tl.load(q_ptr + q_base + (0 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_ptr + q_base + (1 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
        q_sum = tl.sum(q0.to(tl.float32), axis=1) + tl.sum(q1.to(tl.float32), axis=1)
        if N_TILES >= 4:
            q2 = tl.load(q_ptr + q_base + (2 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
            q3 = tl.load(q_ptr + q_base + (3 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
            q_sum = q_sum + tl.sum(q2.to(tl.float32), axis=1) + tl.sum(q3.to(tl.float32), axis=1)
        q_sum_zp = q_sum * 7.5

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        zp_v_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        if N_TILES >= 4:
            acc2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

        for ks in tl.range(split_start, split_end, BLOCK_N, num_stages=NUM_STAGES):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end

            k0_u8 = tl.load(k_pack_ptr + kp_base + k_offs[:, None] * stride_kp_s + (0 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
            dot = tl.dot(q0, tl.trans(_unpack_4bit_nibble_tile(k0_u8, BLOCK_N, 128)), out_dtype=tl.float32)
            k1_u8 = tl.load(k_pack_ptr + kp_base + k_offs[:, None] * stride_kp_s + (1 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
            dot = tl.dot(q1, tl.trans(_unpack_4bit_nibble_tile(k1_u8, BLOCK_N, 128)), acc=dot, out_dtype=tl.float32)
            if N_TILES >= 4:
                k2_u8 = tl.load(k_pack_ptr + kp_base + k_offs[:, None] * stride_kp_s + (2 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
                dot = tl.dot(q2, tl.trans(_unpack_4bit_nibble_tile(k2_u8, BLOCK_N, 128)), acc=dot, out_dtype=tl.float32)
                k3_u8 = tl.load(k_pack_ptr + kp_base + k_offs[:, None] * stride_kp_s + (3 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
                dot = tl.dot(q3, tl.trans(_unpack_4bit_nibble_tile(k3_u8, BLOCK_N, 128)), acc=dot, out_dtype=tl.float32)

            k_sc = tl.load(k_scale_ptr + ks_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            v_sc = tl.load(v_scale_ptr + vs_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            scores = (dot - q_sum_zp[:, None]) * (k_sc[None, :] * scale)
            valid = h_mask[:, None] & k_mask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * v_sc[None, :]
            zp_v_acc = zp_v_acc * alpha + 7.5 * tl.sum(p_v, axis=1)
            p_v_h = p_v.to(tl.float16)

            a_col = alpha[:, None]
            v0_u8 = tl.load(v_pack_ptr + vp_base + k_offs[:, None] * stride_vp_s + (0 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
            acc0 = tl.dot(p_v_h, _unpack_4bit_nibble_tile(v0_u8, BLOCK_N, 128), acc=acc0 * a_col, out_dtype=tl.float32)
            v1_u8 = tl.load(v_pack_ptr + vp_base + k_offs[:, None] * stride_vp_s + (1 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
            acc1 = tl.dot(p_v_h, _unpack_4bit_nibble_tile(v1_u8, BLOCK_N, 128), acc=acc1 * a_col, out_dtype=tl.float32)
            if N_TILES >= 4:
                v2_u8 = tl.load(v_pack_ptr + vp_base + k_offs[:, None] * stride_vp_s + (2 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
                acc2 = tl.dot(p_v_h, _unpack_4bit_nibble_tile(v2_u8, BLOCK_N, 128), acc=acc2 * a_col, out_dtype=tl.float32)
                v3_u8 = tl.load(v_pack_ptr + vp_base + k_offs[:, None] * stride_vp_s + (3 * 64 + hd64_offs)[None, :].to(tl.int64), mask=k_mask[:, None], other=0, eviction_policy="evict_first")
                acc3 = tl.dot(p_v_h, _unpack_4bit_nibble_tile(v3_u8, BLOCK_N, 128), acc=acc3 * a_col, out_dtype=tl.float32)
            m_i = m_new

        acc0 = acc0 - zp_v_acc[:, None]
        acc1 = acc1 - zp_v_acc[:, None]
        if N_TILES >= 4:
            acc2 = acc2 - zp_v_acc[:, None]
            acc3 = acc3 - zp_v_acc[:, None]

        if SINGLE_PASS:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
            o_base = b_idx.to(tl.int64) * stride_o_b + h_kv.to(tl.int64) * stride_o_hkv + h_offs[:, None].to(tl.int64) * stride_o_rep
            tl.store(out_ptr + o_base + (0 * 128 + d128_offs)[None, :].to(tl.int64), (acc0 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
            tl.store(out_ptr + o_base + (1 * 128 + d128_offs)[None, :].to(tl.int64), (acc1 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
            if N_TILES >= 4:
                tl.store(out_ptr + o_base + (2 * 128 + d128_offs)[None, :].to(tl.int64), (acc2 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
                tl.store(out_ptr + o_base + (3 * 128 + d128_offs)[None, :].to(tl.int64), (acc3 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
        else:
            pm_base = b_idx.to(tl.int64) * stride_pm_b + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
            tl.store(part_m_ptr + pm_base, m_i, mask=h_mask)
            tl.store(part_l_ptr + pm_base, l_i, mask=h_mask)
            pa_base = part_acc_ptr + b_idx.to(tl.int64) * stride_pa_b + h_kv.to(tl.int64) * stride_pa_hkv + h_offs[:, None].to(tl.int64) * stride_pa_rep + split_id.to(tl.int64) * stride_pa_sp
            tl.store(pa_base + (0 * 128 + d128_offs)[None, :].to(tl.int64), acc0, mask=h_mask[:, None])
            tl.store(pa_base + (1 * 128 + d128_offs)[None, :].to(tl.int64), acc1, mask=h_mask[:, None])
            if N_TILES >= 4:
                tl.store(pa_base + (2 * 128 + d128_offs)[None, :].to(tl.int64), acc2, mask=h_mask[:, None])
                tl.store(pa_base + (3 * 128 + d128_offs)[None, :].to(tl.int64), acc3, mask=h_mask[:, None])

    @triton.jit
    def _hopper_3bit_d128_kernel(
        q_ptr,
        k_pack_ptr,
        k_scale_ptr,
        v_pack_ptr,
        v_scale_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        out_ptr,
        S_len,
        split_size,
        H_kv,
        n_rep,
        num_hg,
        scale,
        stride_q_b,
        stride_q_hkv,
        stride_q_rep,
        stride_kp_b,
        stride_kp_h,
        stride_kp_s,
        stride_kp_p,
        stride_ks_b,
        stride_ks_h,
        stride_vp_b,
        stride_vp_h,
        stride_vp_s,
        stride_vp_p,
        stride_vs_b,
        stride_vs_h,
        stride_pm_b,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_b,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_o_b,
        stride_o_hkv,
        stride_o_rep,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        WARP_SPEC: tl.constexpr,
    ):
        """KVH-027 D=128 Pure-uint32 4x24 3-Bit ZP-Factored Register-Fed Tensor-Core Decode."""
        pid0 = tl.program_id(0)
        split_id = tl.program_id(1)

        b_stride = H_kv * num_hg
        b_idx = pid0 // b_stride
        rem = pid0 % b_stride
        h_kv = rem // num_hg
        hg = rem % num_hg

        h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < n_rep
        d_offs = tl.arange(0, 128)
        w4_offs = tl.arange(0, 4)
        shift_8 = (tl.arange(0, 8) * 3).to(tl.uint32)

        split_start = split_id * split_size
        split_end = tl.minimum(S_len, split_start + split_size)

        q_base = b_idx.to(tl.int64) * stride_q_b + h_kv.to(tl.int64) * stride_q_hkv + h_offs[:, None].to(tl.int64) * stride_q_rep
        q_mat = tl.load(q_ptr + q_base + d_offs[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
        q_sum_zp = tl.sum(q_mat.to(tl.float32), axis=1) * 3.5

        kp_base = b_idx.to(tl.int64) * stride_kp_b + h_kv.to(tl.int64) * stride_kp_h
        ks_base = b_idx.to(tl.int64) * stride_ks_b + h_kv.to(tl.int64) * stride_ks_h
        vp_base = b_idx.to(tl.int64) * stride_vp_b + h_kv.to(tl.int64) * stride_vp_h
        vs_base = b_idx.to(tl.int64) * stride_vs_b + h_kv.to(tl.int64) * stride_vs_h

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        zp_v_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for ks in tl.range(split_start, split_end, BLOCK_N, num_stages=NUM_STAGES, warp_specialize=WARP_SPEC):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end
            k_row = kp_base + k_offs[:, None] * stride_kp_s + w4_offs[None, :].to(tl.int64)

            kw0 = tl.load(k_pack_ptr + k_row + 0 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            kw1 = tl.load(k_pack_ptr + k_row + 1 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            kw2 = tl.load(k_pack_ptr + k_row + 2 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            k_sc = tl.load(k_scale_ptr + ks_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)

            k_mat = _unpack_3bit_4x24_tile(kw0, kw1, kw2, shift_8, BLOCK_N, 4, 128)
            dot = tl.dot(q_mat, tl.trans(k_mat), out_dtype=tl.float32)
            scores = (dot - q_sum_zp[:, None]) * (k_sc[None, :] * scale)
            valid = h_mask[:, None] & k_mask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            v_sc = tl.load(v_scale_ptr + vs_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * v_sc[None, :]
            zp_v_acc = zp_v_acc * alpha + 3.5 * tl.sum(p_v, axis=1)
            p_v_h = p_v.to(tl.float16)

            v_row = vp_base + k_offs[:, None] * stride_vp_s + w4_offs[None, :].to(tl.int64)
            vw0 = tl.load(v_pack_ptr + v_row + 0 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            vw1 = tl.load(v_pack_ptr + v_row + 1 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            vw2 = tl.load(v_pack_ptr + v_row + 2 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
            v_mat = _unpack_3bit_4x24_tile(vw0, vw1, vw2, shift_8, BLOCK_N, 4, 128)
            acc = tl.dot(p_v_h, v_mat, acc=acc * alpha[:, None], out_dtype=tl.float32)
            m_i = m_new

        acc = acc - zp_v_acc[:, None]

        if SINGLE_PASS:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out_mat = (acc * inv_l[:, None]).to(out_ptr.dtype.element_ty)
            o_base = b_idx.to(tl.int64) * stride_o_b + h_kv.to(tl.int64) * stride_o_hkv + h_offs[:, None].to(tl.int64) * stride_o_rep
            tl.store(out_ptr + o_base + d_offs[None, :].to(tl.int64), out_mat, mask=h_mask[:, None])
        else:
            pm_base = b_idx.to(tl.int64) * stride_pm_b + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
            tl.store(part_m_ptr + pm_base, m_i, mask=h_mask)
            tl.store(part_l_ptr + pm_base, l_i, mask=h_mask)
            pa_base = part_acc_ptr + b_idx.to(tl.int64) * stride_pa_b + h_kv.to(tl.int64) * stride_pa_hkv + h_offs[:, None].to(tl.int64) * stride_pa_rep + split_id.to(tl.int64) * stride_pa_sp
            tl.store(pa_base + d_offs[None, :].to(tl.int64), acc, mask=h_mask[:, None])

    @triton.jit
    def _hopper_3bit_wide_kernel(
        q_ptr,
        k_pack_ptr,
        k_scale_ptr,
        v_pack_ptr,
        v_scale_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        out_ptr,
        S_len,
        split_size,
        H_kv,
        n_rep,
        num_hg,
        scale,
        stride_q_b,
        stride_q_hkv,
        stride_q_rep,
        stride_kp_b,
        stride_kp_h,
        stride_kp_s,
        stride_kp_p,
        stride_ks_b,
        stride_ks_h,
        stride_vp_b,
        stride_vp_h,
        stride_vp_s,
        stride_vp_p,
        stride_vs_b,
        stride_vs_h,
        stride_pm_b,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_b,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_o_b,
        stride_o_hkv,
        stride_o_rep,
        N_TILES: tl.constexpr,  # 2 for D=256, 4 for D=512
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        """KVH-027 Gemma-4 Wide-Head (D=256 / D=512) Pure-uint32 4x24 3-Bit Decode."""
        pid0 = tl.program_id(0)
        split_id = tl.program_id(1)

        b_stride = H_kv * num_hg
        b_idx = pid0 // b_stride
        rem = pid0 % b_stride
        h_kv = rem // num_hg
        hg = rem % num_hg

        h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < n_rep
        d128_offs = tl.arange(0, 128)
        w4_offs = tl.arange(0, 4)
        shift_8 = (tl.arange(0, 8) * 3).to(tl.uint32)

        split_start = split_id * split_size
        split_end = tl.minimum(S_len, split_start + split_size)

        q_base = b_idx.to(tl.int64) * stride_q_b + h_kv.to(tl.int64) * stride_q_hkv + h_offs[:, None].to(tl.int64) * stride_q_rep
        kp_base = b_idx.to(tl.int64) * stride_kp_b + h_kv.to(tl.int64) * stride_kp_h
        ks_base = b_idx.to(tl.int64) * stride_ks_b + h_kv.to(tl.int64) * stride_ks_h
        vp_base = b_idx.to(tl.int64) * stride_vp_b + h_kv.to(tl.int64) * stride_vp_h
        vs_base = b_idx.to(tl.int64) * stride_vs_b + h_kv.to(tl.int64) * stride_vs_h

        q0 = tl.load(q_ptr + q_base + (0 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_ptr + q_base + (1 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
        q_sum = tl.sum(q0.to(tl.float32), axis=1) + tl.sum(q1.to(tl.float32), axis=1)
        if N_TILES >= 4:
            q2 = tl.load(q_ptr + q_base + (2 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
            q3 = tl.load(q_ptr + q_base + (3 * 128 + d128_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0).to(tl.float16)
            q_sum = q_sum + tl.sum(q2.to(tl.float32), axis=1) + tl.sum(q3.to(tl.float32), axis=1)
        q_sum_zp = q_sum * 3.5

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        zp_v_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
        if N_TILES >= 4:
            acc2 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_H, 128), dtype=tl.float32)

        for ks in tl.range(split_start, split_end, BLOCK_N, num_stages=NUM_STAGES):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end

            # Tile 0
            kr0 = kp_base + k_offs[:, None] * stride_kp_s + (0 * 4 + w4_offs)[None, :].to(tl.int64)
            k0 = _unpack_3bit_4x24_tile(
                tl.load(k_pack_ptr + kr0 + 0 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(k_pack_ptr + kr0 + 1 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(k_pack_ptr + kr0 + 2 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                shift_8, BLOCK_N, 4, 128,
            )
            dot = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            # Tile 1
            kr1 = kp_base + k_offs[:, None] * stride_kp_s + (1 * 4 + w4_offs)[None, :].to(tl.int64)
            k1 = _unpack_3bit_4x24_tile(
                tl.load(k_pack_ptr + kr1 + 0 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(k_pack_ptr + kr1 + 1 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(k_pack_ptr + kr1 + 2 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                shift_8, BLOCK_N, 4, 128,
            )
            dot = tl.dot(q1, tl.trans(k1), acc=dot, out_dtype=tl.float32)
            if N_TILES >= 4:
                kr2 = kp_base + k_offs[:, None] * stride_kp_s + (2 * 4 + w4_offs)[None, :].to(tl.int64)
                k2 = _unpack_3bit_4x24_tile(
                    tl.load(k_pack_ptr + kr2 + 0 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(k_pack_ptr + kr2 + 1 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(k_pack_ptr + kr2 + 2 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    shift_8, BLOCK_N, 4, 128,
                )
                dot = tl.dot(q2, tl.trans(k2), acc=dot, out_dtype=tl.float32)
                kr3 = kp_base + k_offs[:, None] * stride_kp_s + (3 * 4 + w4_offs)[None, :].to(tl.int64)
                k3 = _unpack_3bit_4x24_tile(
                    tl.load(k_pack_ptr + kr3 + 0 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(k_pack_ptr + kr3 + 1 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(k_pack_ptr + kr3 + 2 * stride_kp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    shift_8, BLOCK_N, 4, 128,
                )
                dot = tl.dot(q3, tl.trans(k3), acc=dot, out_dtype=tl.float32)

            k_sc = tl.load(k_scale_ptr + ks_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            v_sc = tl.load(v_scale_ptr + vs_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            scores = (dot - q_sum_zp[:, None]) * (k_sc[None, :] * scale)
            valid = h_mask[:, None] & k_mask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * v_sc[None, :]
            zp_v_acc = zp_v_acc * alpha + 3.5 * tl.sum(p_v, axis=1)
            p_v_h = p_v.to(tl.float16)

            a_col = alpha[:, None]
            vr0 = vp_base + k_offs[:, None] * stride_vp_s + (0 * 4 + w4_offs)[None, :].to(tl.int64)
            v0 = _unpack_3bit_4x24_tile(
                tl.load(v_pack_ptr + vr0 + 0 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(v_pack_ptr + vr0 + 1 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(v_pack_ptr + vr0 + 2 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                shift_8, BLOCK_N, 4, 128,
            )
            acc0 = tl.dot(p_v_h, v0, acc=acc0 * a_col, out_dtype=tl.float32)
            vr1 = vp_base + k_offs[:, None] * stride_vp_s + (1 * 4 + w4_offs)[None, :].to(tl.int64)
            v1 = _unpack_3bit_4x24_tile(
                tl.load(v_pack_ptr + vr1 + 0 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(v_pack_ptr + vr1 + 1 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                tl.load(v_pack_ptr + vr1 + 2 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                shift_8, BLOCK_N, 4, 128,
            )
            acc1 = tl.dot(p_v_h, v1, acc=acc1 * a_col, out_dtype=tl.float32)
            if N_TILES >= 4:
                vr2 = vp_base + k_offs[:, None] * stride_vp_s + (2 * 4 + w4_offs)[None, :].to(tl.int64)
                v2 = _unpack_3bit_4x24_tile(
                    tl.load(v_pack_ptr + vr2 + 0 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(v_pack_ptr + vr2 + 1 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(v_pack_ptr + vr2 + 2 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    shift_8, BLOCK_N, 4, 128,
                )
                acc2 = tl.dot(p_v_h, v2, acc=acc2 * a_col, out_dtype=tl.float32)
                vr3 = vp_base + k_offs[:, None] * stride_vp_s + (3 * 4 + w4_offs)[None, :].to(tl.int64)
                v3 = _unpack_3bit_4x24_tile(
                    tl.load(v_pack_ptr + vr3 + 0 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(v_pack_ptr + vr3 + 1 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    tl.load(v_pack_ptr + vr3 + 2 * stride_vp_p, mask=k_mask[:, None], other=0, eviction_policy="evict_first").to(tl.uint32),
                    shift_8, BLOCK_N, 4, 128,
                )
                acc3 = tl.dot(p_v_h, v3, acc=acc3 * a_col, out_dtype=tl.float32)
            m_i = m_new

        acc0 = acc0 - zp_v_acc[:, None]
        acc1 = acc1 - zp_v_acc[:, None]
        if N_TILES >= 4:
            acc2 = acc2 - zp_v_acc[:, None]
            acc3 = acc3 - zp_v_acc[:, None]

        if SINGLE_PASS:
            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
            o_base = b_idx.to(tl.int64) * stride_o_b + h_kv.to(tl.int64) * stride_o_hkv + h_offs[:, None].to(tl.int64) * stride_o_rep
            tl.store(out_ptr + o_base + (0 * 128 + d128_offs)[None, :].to(tl.int64), (acc0 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
            tl.store(out_ptr + o_base + (1 * 128 + d128_offs)[None, :].to(tl.int64), (acc1 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
            if N_TILES >= 4:
                tl.store(out_ptr + o_base + (2 * 128 + d128_offs)[None, :].to(tl.int64), (acc2 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
                tl.store(out_ptr + o_base + (3 * 128 + d128_offs)[None, :].to(tl.int64), (acc3 * inv_l).to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
        else:
            pm_base = b_idx.to(tl.int64) * stride_pm_b + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
            tl.store(part_m_ptr + pm_base, m_i, mask=h_mask)
            tl.store(part_l_ptr + pm_base, l_i, mask=h_mask)
            pa_base = part_acc_ptr + b_idx.to(tl.int64) * stride_pa_b + h_kv.to(tl.int64) * stride_pa_hkv + h_offs[:, None].to(tl.int64) * stride_pa_rep + split_id.to(tl.int64) * stride_pa_sp
            tl.store(pa_base + (0 * 128 + d128_offs)[None, :].to(tl.int64), acc0, mask=h_mask[:, None])
            tl.store(pa_base + (1 * 128 + d128_offs)[None, :].to(tl.int64), acc1, mask=h_mask[:, None])
            if N_TILES >= 4:
                tl.store(pa_base + (2 * 128 + d128_offs)[None, :].to(tl.int64), acc2, mask=h_mask[:, None])
                tl.store(pa_base + (3 * 128 + d128_offs)[None, :].to(tl.int64), acc3, mask=h_mask[:, None])

    @triton.jit
    def _hopper_reduce_splitk_kernel(
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        out_ptr,
        H_q,
        n_rep,
        num_splits,
        stride_pm_b,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_b,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_o_b,
        stride_o_hq,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS_PAD: tl.constexpr,
    ):
        """Fused log-sum-exp Split-K reduction -> stores directly to `out_ptr`."""
        pid = tl.program_id(0)
        b_idx = pid // H_q
        hq = pid % H_q
        h_kv = hq // n_rep
        rep = hq % n_rep

        sp_offs = tl.arange(0, NUM_SPLITS_PAD)
        sp_mask = sp_offs < num_splits
        d_offs = tl.arange(0, HEAD_DIM)

        pm_base = b_idx.to(tl.int64) * stride_pm_b + h_kv.to(tl.int64) * stride_pm_hkv + rep.to(tl.int64) * stride_pm_rep
        m_vals = tl.load(part_m_ptr + pm_base + sp_offs, mask=sp_mask, other=-float("inf"))
        l_vals = tl.load(part_l_ptr + pm_base + sp_offs, mask=sp_mask, other=0.0)

        m_global = tl.max(m_vals, axis=0)
        m_safe = tl.where(m_global > -1e30, m_global, 0.0)
        w = tl.where(sp_mask & (m_vals > -1e30), tl.exp(m_vals - m_safe), 0.0)
        l_global = tl.sum(l_vals * w, axis=0)
        inv_l = tl.where(l_global > 0.0, 1.0 / l_global, 0.0)

        pa_base = part_acc_ptr + b_idx.to(tl.int64) * stride_pa_b + h_kv.to(tl.int64) * stride_pa_hkv + rep.to(tl.int64) * stride_pa_rep
        acc = tl.load(
            pa_base + sp_offs[:, None].to(tl.int64) * stride_pa_sp + d_offs[None, :].to(tl.int64),
            mask=sp_mask[:, None],
            other=0.0,
        )
        out_vec = tl.sum(acc * w[:, None], axis=0) * inv_l
        o_base = b_idx.to(tl.int64) * stride_o_b + hq.to(tl.int64) * stride_o_hq
        tl.store(out_ptr + o_base + d_offs.to(tl.int64), out_vec.to(out_ptr.dtype.element_ty))

    _HOPPER_TRITON_CACHE = {
        "4bit_d128": _hopper_4bit_d128_kernel,
        "4bit_wide": _hopper_4bit_wide_kernel,
        "3bit_d128": _hopper_3bit_d128_kernel,
        "3bit_wide": _hopper_3bit_wide_kernel,
        "reduce": _hopper_reduce_splitk_kernel,
    }
    return _HOPPER_TRITON_CACHE


def _prepare_scratch(
    scratch: dict[str, Any] | None,
    key: tuple[Any, ...],
    b: int,
    h_kv: int,
    n_rep: int,
    num_splits: int,
    d: int,
    h_q: int,
    orig_dtype: Any,
    dev: Any,
) -> tuple[Any, Any, Any, Any]:
    import torch

    if scratch is not None and scratch.get("key") == key:
        return scratch["part_m"], scratch["part_l"], scratch["part_acc"], scratch["out_buf"]

    sp_alloc = max(1, num_splits)
    part_m = torch.empty((b, h_kv, n_rep, sp_alloc), device=dev, dtype=torch.float32)
    part_l = torch.empty((b, h_kv, n_rep, sp_alloc), device=dev, dtype=torch.float32)
    part_acc = torch.empty((b, h_kv, n_rep, sp_alloc, d), device=dev, dtype=torch.float32)
    out_buf = torch.empty((b, h_q, d), device=dev, dtype=orig_dtype)
    if scratch is not None:
        scratch.clear()
        scratch.update(
            {"key": key, "part_m": part_m, "part_l": part_l, "part_acc": part_acc, "out_buf": out_buf}
        )
    return part_m, part_l, part_acc, out_buf


def hopper_warp_4bit_decode(
    q: Any,
    k_packed: Any,
    k_scale: Any,
    v_packed: Any,
    v_scale: Any,
    *,
    scale: float | None = None,
    num_splits: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    use_tma: bool | None = None,
    warp_specialize: bool | None = None,
    scratch: dict[str, Any] | None = None,
) -> Any:
    """Launch KVH-027 Warp-Pipelined Register-Fed Tensor-Core 4-Bit Decode."""
    import torch

    orig_ndim = q.ndim
    orig_dtype = q.dtype
    q3 = q.squeeze(2) if orig_ndim == 4 else q
    b, h_q, d = q3.shape
    _, h_kv, s_len, half_d = k_packed.shape
    if half_d * 2 != d or d not in (128, 256, 512):
        raise ValueError(f"Unsupported D={d} or k_packed={tuple(k_packed.shape)}")

    gpu_name = torch.cuda.get_device_name(q.device)
    feats = _probe_hopper_features()
    sched = recommend_tile_schedule(gpu_name, b, h_q, h_kv, s_len, d, bits=4)

    bn = sched.block_n if block_n is None else int(block_n)
    nw = sched.num_warps if num_warps is None else int(num_warps)
    ns = sched.num_stages if num_stages is None else int(num_stages)
    nsp = sched.num_splits if num_splits is None else max(1, min(int(num_splits), 128))
    tma_flag = (sched.use_tma if use_tma is None else bool(use_tma)) and feats["supports_tma"] and d == 128
    ws_flag = (sched.warp_specialize if warp_specialize is None else bool(warp_specialize)) and feats["supports_warp_spec"]

    n_rep = h_q // h_kv
    block_h = 16
    num_hg = (n_rep + block_h - 1) // block_h
    num_splits_pad = 1
    while num_splits_pad < nsp:
        num_splits_pad <<= 1

    split_size = ((s_len + nsp - 1) // nsp + bn - 1) // bn * bn
    q_view = q3.contiguous().view(b, h_kv, n_rep, d)
    eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)

    buf_key = ("h4", b, h_kv, n_rep, nsp, d, orig_dtype, str(q.device))
    part_m, part_l, part_acc, out_buf = _prepare_scratch(
        scratch, buf_key, b, h_kv, n_rep, nsp, d, h_q, orig_dtype, q.device
    )
    out_view = out_buf.view(b, h_kv, n_rep, d)
    single_pass = nsp == 1

    kernels = _get_hopper_triton_kernels()
    grid1 = (b * h_kv * num_hg, nsp)

    def _launch_d128(tma_en: bool, ws_en: bool) -> None:
        kernels["4bit_d128"][grid1](
            q_view,
            k_packed,
            k_scale,
            v_packed,
            v_scale,
            part_m,
            part_l,
            part_acc,
            out_view,
            s_len,
            split_size,
            h_kv,
            n_rep,
            num_hg,
            eff_scale,
            q_view.stride(0),
            q_view.stride(1),
            q_view.stride(2),
            k_packed.stride(0),
            k_packed.stride(1),
            k_packed.stride(2),
            k_scale.stride(0),
            k_scale.stride(1),
            v_packed.stride(0),
            v_packed.stride(1),
            v_packed.stride(2),
            v_scale.stride(0),
            v_scale.stride(1),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            out_view.stride(0),
            out_view.stride(1),
            out_view.stride(2),
            BLOCK_H=block_h,
            BLOCK_N=bn,
            NUM_STAGES=ns,
            SINGLE_PASS=single_pass,
            USE_TMA=tma_en,
            WARP_SPEC=ws_en,
            num_warps=nw,
            num_stages=ns,
        )

    if d == 128:
        try:
            _launch_d128(tma_flag, ws_flag)
        except Exception:
            # Clean fallback if TMA or warp_specialize is rejected by the Triton/PTX backend
            _launch_d128(False, False)
    else:
        kernels["4bit_wide"][grid1](
            q_view,
            k_packed,
            k_scale,
            v_packed,
            v_scale,
            part_m,
            part_l,
            part_acc,
            out_view,
            s_len,
            split_size,
            h_kv,
            n_rep,
            num_hg,
            eff_scale,
            q_view.stride(0),
            q_view.stride(1),
            q_view.stride(2),
            k_packed.stride(0),
            k_packed.stride(1),
            k_packed.stride(2),
            k_scale.stride(0),
            k_scale.stride(1),
            v_packed.stride(0),
            v_packed.stride(1),
            v_packed.stride(2),
            v_scale.stride(0),
            v_scale.stride(1),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            out_view.stride(0),
            out_view.stride(1),
            out_view.stride(2),
            N_TILES=d // 128,
            BLOCK_H=block_h,
            BLOCK_N=bn,
            NUM_STAGES=ns,
            SINGLE_PASS=single_pass,
            num_warps=nw,
            num_stages=ns,
        )

    if not single_pass:
        kernels["reduce"][(b * h_q,)](
            part_m,
            part_l,
            part_acc,
            out_buf,
            h_q,
            n_rep,
            nsp,
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            out_buf.stride(0),
            out_buf.stride(1),
            HEAD_DIM=d,
            NUM_SPLITS_PAD=num_splits_pad,
            num_warps=4,
        )

    return out_buf.unsqueeze(2) if orig_ndim == 4 else out_buf


def hopper_warp_3bit_decode(
    q: Any,
    k_packed: Any,
    k_scale: Any,
    v_packed: Any,
    v_scale: Any,
    *,
    scale: float | None = None,
    num_splits: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    warp_specialize: bool | None = None,
    scratch: dict[str, Any] | None = None,
) -> Any:
    """Launch KVH-027 Pure-uint32 4x24 Warp-Pipelined Register-Fed Tensor-Core 3-Bit Decode."""
    import torch

    orig_ndim = q.ndim
    orig_dtype = q.dtype
    q3 = q.squeeze(2) if orig_ndim == 4 else q
    b, h_q, d = q3.shape
    _, h_kv, s_len, planes_dim, w_words = k_packed.shape
    if planes_dim != 3 or w_words * 32 != d or d not in (128, 256, 512):
        raise ValueError(f"Unsupported D={d} or k_packed={tuple(k_packed.shape)}")

    gpu_name = torch.cuda.get_device_name(q.device)
    feats = _probe_hopper_features()
    sched = recommend_tile_schedule(gpu_name, b, h_q, h_kv, s_len, d, bits=3)

    bn = sched.block_n if block_n is None else int(block_n)
    nw = sched.num_warps if num_warps is None else int(num_warps)
    ns = sched.num_stages if num_stages is None else int(num_stages)
    nsp = sched.num_splits if num_splits is None else max(1, min(int(num_splits), 128))
    ws_flag = (sched.warp_specialize if warp_specialize is None else bool(warp_specialize)) and feats["supports_warp_spec"]

    n_rep = h_q // h_kv
    block_h = 16
    num_hg = (n_rep + block_h - 1) // block_h
    num_splits_pad = 1
    while num_splits_pad < nsp:
        num_splits_pad <<= 1

    split_size = ((s_len + nsp - 1) // nsp + bn - 1) // bn * bn
    q_view = q3.contiguous().view(b, h_kv, n_rep, d)
    eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)

    buf_key = ("h3", b, h_kv, n_rep, nsp, d, orig_dtype, str(q.device))
    part_m, part_l, part_acc, out_buf = _prepare_scratch(
        scratch, buf_key, b, h_kv, n_rep, nsp, d, h_q, orig_dtype, q.device
    )
    out_view = out_buf.view(b, h_kv, n_rep, d)
    single_pass = nsp == 1

    kernels = _get_hopper_triton_kernels()
    grid1 = (b * h_kv * num_hg, nsp)

    def _launch_d128(ws_en: bool) -> None:
        kernels["3bit_d128"][grid1](
            q_view,
            k_packed,
            k_scale,
            v_packed,
            v_scale,
            part_m,
            part_l,
            part_acc,
            out_view,
            s_len,
            split_size,
            h_kv,
            n_rep,
            num_hg,
            eff_scale,
            q_view.stride(0),
            q_view.stride(1),
            q_view.stride(2),
            k_packed.stride(0),
            k_packed.stride(1),
            k_packed.stride(2),
            k_packed.stride(3),
            k_scale.stride(0),
            k_scale.stride(1),
            v_packed.stride(0),
            v_packed.stride(1),
            v_packed.stride(2),
            v_packed.stride(3),
            v_scale.stride(0),
            v_scale.stride(1),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            out_view.stride(0),
            out_view.stride(1),
            out_view.stride(2),
            BLOCK_H=block_h,
            BLOCK_N=bn,
            NUM_STAGES=ns,
            SINGLE_PASS=single_pass,
            WARP_SPEC=ws_en,
            num_warps=nw,
            num_stages=ns,
        )

    if d == 128:
        try:
            _launch_d128(ws_flag)
        except Exception:
            _launch_d128(False)
    else:
        kernels["3bit_wide"][grid1](
            q_view,
            k_packed,
            k_scale,
            v_packed,
            v_scale,
            part_m,
            part_l,
            part_acc,
            out_view,
            s_len,
            split_size,
            h_kv,
            n_rep,
            num_hg,
            eff_scale,
            q_view.stride(0),
            q_view.stride(1),
            q_view.stride(2),
            k_packed.stride(0),
            k_packed.stride(1),
            k_packed.stride(2),
            k_packed.stride(3),
            k_scale.stride(0),
            k_scale.stride(1),
            v_packed.stride(0),
            v_packed.stride(1),
            v_packed.stride(2),
            v_packed.stride(3),
            v_scale.stride(0),
            v_scale.stride(1),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            out_view.stride(0),
            out_view.stride(1),
            out_view.stride(2),
            N_TILES=d // 128,
            BLOCK_H=block_h,
            BLOCK_N=bn,
            NUM_STAGES=ns,
            SINGLE_PASS=single_pass,
            num_warps=nw,
            num_stages=ns,
        )

    if not single_pass:
        kernels["reduce"][(b * h_q,)](
            part_m,
            part_l,
            part_acc,
            out_buf,
            h_q,
            n_rep,
            nsp,
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            out_buf.stride(0),
            out_buf.stride(1),
            HEAD_DIM=d,
            NUM_SPLITS_PAD=num_splits_pad,
            num_warps=4,
        )

    return out_buf.unsqueeze(2) if orig_ndim == 4 else out_buf


__all__ = [
    "GPUProfile",
    "GPU_PROFILES",
    "HOPPER_WARP_KV_SCHEMA",
    "RooflineAudit",
    "TileSchedule",
    "UNIFORM_3BIT_GAUSSIAN_STEP",
    "ZP_3BIT",
    "ZP_4BIT",
    "analyze_roofline",
    "dequantize_3bit_affine_np",
    "dequantize_3bit_affine_torch",
    "dequantize_4bit_affine_np",
    "dequantize_4bit_affine_torch",
    "hopper_warp_3bit_decode",
    "hopper_warp_4bit_decode",
    "kv_bytes_per_token",
    "pack_3bit_4x24_np",
    "pack_3bit_4x24_torch",
    "pack_4bit_nibbles_np",
    "pack_4bit_nibbles_torch",
    "quantize_3bit_affine_np",
    "quantize_3bit_affine_torch",
    "quantize_4bit_affine_np",
    "quantize_4bit_affine_torch",
    "recommend_tile_schedule",
    "resolve_gpu_profile",
    "unpack_3bit_4x24_np",
    "unpack_4bit_nibbles_np",
]
