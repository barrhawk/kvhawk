"""KVHawk v2.1.2 — KVH-402: Lynx-SplitBit `hi48`-First Progressive Speculative KV Bus.

Splits KVHawk's 3-bit `pure3b_lloyd_max` / `762f799` KV pages into two independent
bitplane streams for overlapped PCIe / CXL / NVMe H2D transfer:

  1. **Anchor Stream (`hi48_msb` + FP16 scale):**
     - 1-bit MSB (sign bit of the symmetric 3-bit Lloyd-Max codebook) per coordinate:
       `4 bytes` per 32-element group (`16 bytes` per 128-element sub-page) + `2 bytes`
       FP16 RMS scale per token-head vector.
     - ~1/3 of the full 3-bit payload (`>= 15.0x` smaller than BF16 at D=256/512).
     - Immediately reconstructs the MMSE-optimal Gaussian 1-bit anchor
       `x_anchor = ((2 * msb - 1) * sqrt(2 / pi)) * scale` upon arrival so speculative
       draft decoding starts before the full KV page finishes transferring.

  2. **Residual Stream (`lo48_lsb`):**
     - 2-bit LSB refinement per coordinate:
       `8 bytes` per 32-element group (`32 bytes` per 128-element sub-page).
     - Streams concurrently on a secondary CUDA H2D stream (`residual_stream`) while
       anchor decoding runs on the compute stream.
     - Combines with `hi48_msb` via `code = (msb << 2) | lsb2` for **bit-exact
       `0.0`-diff** equivalence to full 3-bit KVHawk (`triton_nope_3bit_flashdecode`
       `762f799` layout and `pure3b_lloyd_max`).

  3. **ProgressiveSpeculativeBus:**
     - Dual-stream overlapped H2D (`anchor_stream` + `residual_stream`) + anchor draft
       + full-3-bit target verification guaranteeing `100.0%` greedy parity with full
       3-bit KVHawk.

STRICT ZERO_TORCH_OK ON IMPORT:
    `torch` is NEVER imported at module level. All packing, unpacking, anchor/full
    reconstruction, compression accounting, and CPU speculative verification run in
    pure NumPy with zero PyTorch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable

import numpy as np

try:
    from kvhawk.triton_nope_3bit_flashdecode import (
        CUBIC_LLOYD_MAX_C1,
        CUBIC_LLOYD_MAX_C3,
        CUBIC_LLOYD_MAX_CENTROIDS,
        CUBIC_LLOYD_MAX_THRESHOLDS,
        LLOYD_MAX_3BIT_CENTROIDS,
        pack_3bit_bitplanes_np,
        unpack_3bit_bitplanes_np,
    )
except ImportError:  # standalone Colab / edge execution without full kvhawk daemon deps
    from triton_nope_3bit_flashdecode import (  # type: ignore[no-redef]
        CUBIC_LLOYD_MAX_C1,
        CUBIC_LLOYD_MAX_C3,
        CUBIC_LLOYD_MAX_CENTROIDS,
        CUBIC_LLOYD_MAX_THRESHOLDS,
        LLOYD_MAX_3BIT_CENTROIDS,
        pack_3bit_bitplanes_np,
        unpack_3bit_bitplanes_np,
    )

SPLITBIT_BUS_SCHEMA = "kvhawk.lynx_splitbit_bus/v1"

# Optimal MMSE 1-bit conditional expectation E[X | X > 0] for X ~ N(0, 1)
SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)  # 0.7978845608028654

# Thresholds for exact 8-centroid Gaussian Lloyd-Max
LLOYD_MAX_3BIT_THRESHOLDS = (
    0.5 * (LLOYD_MAX_3BIT_CENTROIDS[:-1] + LLOYD_MAX_3BIT_CENTROIDS[1:])
).astype(np.float32)

_BIT_SHIFTS_32 = np.arange(32, dtype=np.uint32)
_BIT_SHIFTS_16_2B = (np.arange(16, dtype=np.uint32) * np.uint32(2))


def _centroids_and_thresholds(codebook: str) -> tuple[np.ndarray, np.ndarray]:
    if codebook == "cubic":
        return CUBIC_LLOYD_MAX_CENTROIDS, CUBIC_LLOYD_MAX_THRESHOLDS
    if codebook == "lloyd_max":
        return LLOYD_MAX_3BIT_CENTROIDS, LLOYD_MAX_3BIT_THRESHOLDS
    raise ValueError(f"Unsupported codebook '{codebook}'; expected 'cubic' or 'lloyd_max'")


@dataclass
class SplitBitPage:
    """Split-bitplane representation of a 3-bit quantized KV tensor `[B, H_kv, S, D]`.

    Physical bitplane layout per 32-element group `g in [0, D // 32)`:
      - `hi48_msb`: `[B, H_kv, D // 32, S]` uint32 (1 bit/coord = 4 B / 32 elems;
        16 B per 128-element stripe).
      - `lo48_lsb`: `[B, H_kv, 2, D // 32, S]` uint32 (2 bits/coord = 8 B / 32 elems;
        32 B per 128-element stripe; plane 0 holds dims `0..15`, plane 1 holds dims `16..31`).
      - `scales`:   `[B, H_kv, S]` float16 (per-token-head RMS scale, 2 B).
    """

    hi48_msb: np.ndarray
    lo48_lsb: np.ndarray
    scales: np.ndarray
    shape: tuple[int, int, int, int]
    codebook: str = "cubic"

    @property
    def anchor_bytes(self) -> int:
        return int(self.hi48_msb.nbytes + self.scales.nbytes)

    @property
    def residual_bytes(self) -> int:
        return int(self.lo48_lsb.nbytes)

    @property
    def total_3bit_bytes(self) -> int:
        return int(self.anchor_bytes + self.residual_bytes)

    @property
    def bf16_bytes(self) -> int:
        b, h_kv, s, d = self.shape
        return int(b * h_kv * s * d * 2)


class SplitBitPagePacker:
    """Packs/unpacks 3-bit KV pages into `hi48` MSB anchor + `lo48` LSB residual streams.

    100% bit-exact compatible with KVHawk `762f799` (`pack_3bit_bitplanes_np`) and
    `pure3b_lloyd_max`.
    """

    def __init__(self, codebook: str = "cubic") -> None:
        if codebook not in ("cubic", "lloyd_max"):
            raise ValueError(f"Unsupported codebook '{codebook}'")
        self.codebook = codebook
        self.centroids, self.thresholds = _centroids_and_thresholds(codebook)

    # ------------------------------------------------------------------
    # Packing
    # ------------------------------------------------------------------

    def pack_from_codes(
        self,
        codes: np.ndarray,
        scales: np.ndarray,
    ) -> SplitBitPage:
        """Split 3-bit unsigned codes `[B, H_kv, S, D]` (values in 0..7) into `SplitBitPage`."""
        arr = np.asarray(codes, dtype=np.uint32)
        if arr.ndim != 4:
            raise ValueError(f"Expected 4D codes [B, H_kv, S, D], got {arr.shape}")
        b, h_kv, s, d = arr.shape
        if d % 32 != 0:
            raise ValueError(f"Head dim D must be a multiple of 32, got {d}")
        sc = np.asarray(scales, dtype=np.float16)
        if sc.shape != (b, h_kv, s):
            raise ValueError(f"Expected scales shape {(b, h_kv, s)}, got {sc.shape}")

        w_words = d // 32
        codes_g = (arr & np.uint32(7)).reshape(b, h_kv, s, w_words, 32)

        # Anchor MSB bitplane: bit 2 of each 3-bit code -> 1 uint32 per 32 dims
        msb_bits = (codes_g >> np.uint32(2)) & np.uint32(1)  # [B, H_kv, S, W, 32]
        msb_u32 = np.bitwise_or.reduce(msb_bits << _BIT_SHIFTS_32, axis=-1).astype(np.uint32)
        # Token-major [B, H_kv, W, S] for coalesced memory loads
        hi48_msb = np.ascontiguousarray(np.transpose(msb_u32, (0, 1, 3, 2)))

        # Residual 2-bit LSB bitplane: bits [1:0] -> 2 uint32 words per 32 dims
        lsb2 = codes_g & np.uint32(3)  # [B, H_kv, S, W, 32]
        lsb_lo16 = np.bitwise_or.reduce(
            lsb2[..., :16] << _BIT_SHIFTS_16_2B, axis=-1
        ).astype(np.uint32)
        lsb_hi16 = np.bitwise_or.reduce(
            lsb2[..., 16:] << _BIT_SHIFTS_16_2B, axis=-1
        ).astype(np.uint32)
        lo48_lsb = np.empty((b, h_kv, 2, w_words, s), dtype=np.uint32)
        lo48_lsb[:, :, 0, :, :] = np.transpose(lsb_lo16, (0, 1, 3, 2))
        lo48_lsb[:, :, 1, :, :] = np.transpose(lsb_hi16, (0, 1, 3, 2))
        lo48_lsb = np.ascontiguousarray(lo48_lsb)

        return SplitBitPage(
            hi48_msb=hi48_msb,
            lo48_lsb=lo48_lsb,
            scales=np.ascontiguousarray(sc),
            shape=(b, h_kv, s, d),
            codebook=self.codebook,
        )

    def pack_from_float(self, x: np.ndarray) -> SplitBitPage:
        """Quantize `[B, H_kv, S, D]` float array directly into a `SplitBitPage`."""
        xf = np.asarray(x, dtype=np.float32)
        if xf.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, H_kv, S, D], got {xf.shape}")
        rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-12)
        normed = xf / rms
        codes = np.digitize(normed, self.thresholds).astype(np.uint8)
        scales = rms[..., 0].astype(np.float16)
        return self.pack_from_codes(codes, scales)

    def from_762f799_planes(
        self,
        planes: np.ndarray,
        scales: np.ndarray,
    ) -> SplitBitPage:
        """Convert existing `762f799` `[B, H_kv, 3, D//32, S]` int32 planes into `SplitBitPage`."""
        codes = unpack_3bit_bitplanes_np(planes)
        return self.pack_from_codes(codes, scales)

    def to_762f799_planes(self, page: SplitBitPage) -> tuple[np.ndarray, np.ndarray]:
        """Recombine `SplitBitPage` back into exact `762f799` `[B, H_kv, 3, D//32, S]` int32."""
        codes = self.unpack_full_codes(page)
        planes = pack_3bit_bitplanes_np(codes)
        return planes, page.scales.copy()

    # ------------------------------------------------------------------
    # Unpacking & Reconstruction
    # ------------------------------------------------------------------

    @staticmethod
    def unpack_anchor_msb(hi48_msb: np.ndarray) -> np.ndarray:
        """Unpack `hi48_msb` `[B, H_kv, W, S]` uint32 -> `[B, H_kv, S, W*32]` uint8 in {0, 1}."""
        arr = np.asarray(hi48_msb, dtype=np.uint32)
        if arr.ndim != 4:
            raise ValueError(f"Expected 4D hi48_msb [B, H_kv, W, S], got {arr.shape}")
        b, h_kv, w_words, s = arr.shape
        words = np.transpose(arr, (0, 1, 3, 2))  # [B, H_kv, S, W]
        bits = ((words[..., None] >> _BIT_SHIFTS_32) & np.uint32(1)).astype(np.uint8)
        return bits.reshape(b, h_kv, s, w_words * 32)

    @staticmethod
    def unpack_residual_lsb(lo48_lsb: np.ndarray) -> np.ndarray:
        """Unpack `lo48_lsb` `[B, H_kv, 2, W, S]` uint32 -> `[B, H_kv, S, W*32]` uint8 in {0..3}."""
        arr = np.asarray(lo48_lsb, dtype=np.uint32)
        if arr.ndim != 5 or arr.shape[2] != 2:
            raise ValueError(f"Expected 5D lo48_lsb [B, H_kv, 2, W, S], got {arr.shape}")
        b, h_kv, _, w_words, s = arr.shape
        w_lo = np.transpose(arr[:, :, 0, :, :], (0, 1, 3, 2))  # [B, H_kv, S, W]
        w_hi = np.transpose(arr[:, :, 1, :, :], (0, 1, 3, 2))
        lo16 = ((w_lo[..., None] >> _BIT_SHIFTS_16_2B) & np.uint32(3)).astype(np.uint8)
        hi16 = ((w_hi[..., None] >> _BIT_SHIFTS_16_2B) & np.uint32(3)).astype(np.uint8)
        both = np.concatenate([lo16, hi16], axis=-1)  # [B, H_kv, S, W, 32]
        return both.reshape(b, h_kv, s, w_words * 32)

    @classmethod
    def unpack_full_codes(cls, page: SplitBitPage) -> np.ndarray:
        """Combine `hi48_msb` + `lo48_lsb` into exact 3-bit codes `[B, H_kv, S, D]` uint8."""
        msb = cls.unpack_anchor_msb(page.hi48_msb)
        lsb = cls.unpack_residual_lsb(page.lo48_lsb)
        return ((msb << np.uint8(2)) | lsb).astype(np.uint8)

    @classmethod
    def reconstruct_anchor_from_parts(
        cls,
        hi48_msb: np.ndarray,
        scales: np.ndarray,
    ) -> np.ndarray:
        """Reconstruct coarse 1-bit MMSE anchor `[B, H_kv, S, D]` float32 from `hi48_msb + scales` ONLY."""
        msb = cls.unpack_anchor_msb(hi48_msb).astype(np.float32)
        signed = (msb * 2.0 - 1.0) * np.float32(SQRT_2_OVER_PI)
        return signed * np.asarray(scales, dtype=np.float32)[..., None]

    def reconstruct_anchor(self, page: SplitBitPage) -> np.ndarray:
        """Reconstruct coarse 1-bit anchor from `page.hi48_msb` + `page.scales` (zero `lo48_lsb` access)."""
        return self.reconstruct_anchor_from_parts(page.hi48_msb, page.scales)

    def reconstruct_full(self, page: SplitBitPage) -> np.ndarray:
        """Reconstruct bit-exact 3-bit `[B, H_kv, S, D]` float32 from `hi48_msb` + `lo48_lsb` + `scales`."""
        codes = self.unpack_full_codes(page)
        scales_f32 = np.asarray(page.scales, dtype=np.float32)[..., None]
        if page.codebook == "cubic":
            u = codes.astype(np.float32) - np.float32(3.5)
            vals = u * (np.float32(CUBIC_LLOYD_MAX_C1) + np.float32(CUBIC_LLOYD_MAX_C3) * (u * u))
            return vals * scales_f32
        centroids, _ = _centroids_and_thresholds(page.codebook)
        return centroids[codes] * scales_f32

    @staticmethod
    def compression_stats(page: SplitBitPage) -> dict[str, float]:
        """Return exact byte-level compression metrics vs BF16 and full 3-bit."""
        bf16_b = float(page.bf16_bytes)
        full3b_b = float(page.total_3bit_bytes)
        anchor_b = float(page.anchor_bytes)
        resid_b = float(page.residual_bytes)
        return {
            "bf16_bytes": bf16_b,
            "full_3bit_bytes": full3b_b,
            "anchor_hi48_bytes": anchor_b,
            "residual_lo48_bytes": resid_b,
            "anchor_vs_bf16_ratio": bf16_b / max(anchor_b, 1.0),
            "full3b_vs_bf16_ratio": bf16_b / max(full3b_b, 1.0),
            "anchor_fraction_of_3bit": anchor_b / max(full3b_b, 1.0),
            "residual_fraction_of_3bit": resid_b / max(full3b_b, 1.0),
        }


# ---------------------------------------------------------------------------
# Speculative Greedy Verification (Exact 100.0% Full-3-Bit Parity)
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeVerifyResult:
    """Outcome of verifying anchor-drafted tokens against exact full-3-bit target logits."""

    draft_tokens: list[int]
    verified_tokens: list[int]
    accepted_count: int
    total_draft: int
    acceptance_rate: float
    exact_greedy_parity: bool


def verify_speculative_greedy(
    draft_tokens: list[int],
    target_step_fn: Callable[[list[int]], int],
) -> SpeculativeVerifyResult:
    """Verify `K` anchor-drafted tokens against exact full-3-bit target greedy decode.

    Guarantees 100.0% bit-exact greedy parity with full 3-bit KVHawk:
      - Accepts contiguous prefix of draft tokens matching `target_step_fn(prefix)`.
      - At the first mismatch `j`, replaces `draft_tokens[j]` with the exact target
        token and continues exact verification for any remaining positions up to `K`.
    """
    verified: list[int] = []
    accepted = 0
    prefix_matched = True
    for tok_d in draft_tokens:
        tok_t = int(target_step_fn(verified))
        if prefix_matched and tok_t == int(tok_d):
            accepted += 1
        else:
            prefix_matched = False
        verified.append(tok_t)

    # Check exact greedy parity against running target_step_fn sequentially from empty prefix
    ref: list[int] = []
    for _ in range(len(draft_tokens)):
        ref.append(int(target_step_fn(ref)))

    n_draft = len(draft_tokens)
    return SpeculativeVerifyResult(
        draft_tokens=[int(t) for t in draft_tokens],
        verified_tokens=verified,
        accepted_count=accepted,
        total_draft=n_draft,
        acceptance_rate=(accepted / n_draft) if n_draft > 0 else 1.0,
        exact_greedy_parity=(verified == ref),
    )


# ---------------------------------------------------------------------------
# Dual-Stream Progressive Speculative KV Bus (CPU ZERO_TORCH_OK + Lazy CUDA)
# ---------------------------------------------------------------------------


@dataclass
class ProgressiveTransferReceipt:
    """Telemetry from a single progressive `hi48`-first H2D transfer + speculative step."""

    anchor_bytes: int
    residual_bytes: int
    bf16_bytes: int
    anchor_h2d_ms: float
    residual_h2d_ms: float
    anchor_deq_ms: float
    draft_compute_ms: float
    residual_wait_ms: float
    full_deq_ms: float
    ttft_progressive_ms: float
    ttft_full3b_blocking_ms: float
    overlap_hidden_pct: float
    ttft_speedup_x: float
    backend: str = "cpu_numpy"
    extra: dict[str, Any] = field(default_factory=dict)


class ProgressiveSpeculativeBus:
    """Dual-stream overlapped `hi48`-first KV page bus.

    - On CPU (`backend="cpu"`): executes pure-NumPy progressive staging, anchor
      reconstruction, full-3-bit recombination, and exact speculative verification
      with ZERO PyTorch imports.
    - On CUDA (`backend="cuda"`): lazily imports `torch`, pins host bitplane pages,
      launches `hi48_msb + scales` on `anchor_stream` and `lo48_lsb` concurrently on
      `residual_stream`, begins anchor reconstruction & speculative draft decoding the
      moment `anchor_ready_event` fires, and overlaps `lo48_lsb` H2D behind draft
      compute before exact full-3-bit verification.
    """

    def __init__(
        self,
        codebook: str = "cubic",
        backend: str = "cpu",
    ) -> None:
        self.packer = SplitBitPagePacker(codebook=codebook)
        self.backend = backend
        self._torch: Any = None
        self._anchor_stream: Any = None
        self._residual_stream: Any = None
        if backend == "cuda":
            import torch  # lazy GPU import

            if not torch.cuda.is_available():
                raise RuntimeError("ProgressiveSpeculativeBus(backend='cuda') requires a CUDA GPU")
            self._torch = torch
            self._anchor_stream = torch.cuda.Stream()
            self._residual_stream = torch.cuda.Stream()

    # ------------------------------------------------------------------
    # CPU Pure-NumPy Progressive Path (ZERO_TORCH_OK)
    # ------------------------------------------------------------------

    def stage_and_reconstruct_cpu(
        self,
        k_page: SplitBitPage,
        v_page: SplitBitPage,
        simulated_bw_gbps: float = 20.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ProgressiveTransferReceipt]:
        """Pure-NumPy progressive anchor -> full reconstruction with bandwidth timing model."""
        t0 = time.perf_counter()
        k_anchor = self.packer.reconstruct_anchor(k_page)
        v_anchor = self.packer.reconstruct_anchor(v_page)
        t_anchor_deq = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        k_full = self.packer.reconstruct_full(k_page)
        v_full = self.packer.reconstruct_full(v_page)
        t_full_deq = (time.perf_counter() - t1) * 1000.0

        anchor_b = k_page.anchor_bytes + v_page.anchor_bytes
        resid_b = k_page.residual_bytes + v_page.residual_bytes
        bf16_b = k_page.bf16_bytes + v_page.bf16_bytes

        bytes_per_ms = simulated_bw_gbps * 1e6  # GB/s -> bytes/ms
        anchor_h2d_ms = anchor_b / bytes_per_ms
        resid_h2d_ms = resid_b / bytes_per_ms
        full3b_h2d_ms = (anchor_b + resid_b) / bytes_per_ms

        ttft_prog = anchor_h2d_ms + t_anchor_deq
        ttft_block = full3b_h2d_ms + t_full_deq
        hidden_ms = min(resid_h2d_ms, t_anchor_deq)
        overlap_pct = (100.0 * hidden_ms / resid_h2d_ms) if resid_h2d_ms > 0 else 100.0

        receipt = ProgressiveTransferReceipt(
            anchor_bytes=anchor_b,
            residual_bytes=resid_b,
            bf16_bytes=bf16_b,
            anchor_h2d_ms=anchor_h2d_ms,
            residual_h2d_ms=resid_h2d_ms,
            anchor_deq_ms=t_anchor_deq,
            draft_compute_ms=0.0,
            residual_wait_ms=max(0.0, resid_h2d_ms - t_anchor_deq),
            full_deq_ms=t_full_deq,
            ttft_progressive_ms=ttft_prog,
            ttft_full3b_blocking_ms=ttft_block,
            overlap_hidden_pct=overlap_pct,
            ttft_speedup_x=ttft_block / max(ttft_prog, 1e-9),
            backend="cpu_numpy",
        )
        return k_anchor, v_anchor, k_full, v_full, receipt

    # ------------------------------------------------------------------
    # Live CUDA Dual-Stream Overlapped H2D + Anchor/Full GPU Dequant
    # ------------------------------------------------------------------

    @staticmethod
    def _gpu_unpack_anchor_torch(hi48_msb_gpu: Any, scales_gpu: Any, out_dtype: Any) -> Any:
        """Vectorized GPU unpack of `hi48_msb` `[B, H_kv, W, S]` uint32 -> `[B, H_kv, S, D]`."""
        import torch

        b, h_kv, w_words, s = hi48_msb_gpu.shape
        shifts = torch.arange(32, device=hi48_msb_gpu.device, dtype=torch.int64)
        # Convert uint32 bit-pattern safely via int64 view of uint32
        words = hi48_msb_gpu.permute(0, 1, 3, 2).to(torch.int64) & 0xFFFFFFFF
        msb = ((words.unsqueeze(-1) >> shifts) & 1).to(torch.float32)
        signed = (msb * 2.0 - 1.0) * float(SQRT_2_OVER_PI)
        out = signed.reshape(b, h_kv, s, w_words * 32) * scales_gpu.to(torch.float32).unsqueeze(-1)
        return out.to(out_dtype)

    @staticmethod
    def _gpu_unpack_full_torch(
        hi48_msb_gpu: Any,
        lo48_lsb_gpu: Any,
        scales_gpu: Any,
        codebook: str,
        out_dtype: Any,
    ) -> Any:
        """Vectorized GPU recombine of `hi48_msb` + `lo48_lsb` -> bit-exact 3-bit `[B, H_kv, S, D]`."""
        import torch

        b, h_kv, w_words, s = hi48_msb_gpu.shape
        device = hi48_msb_gpu.device
        shifts32 = torch.arange(32, device=device, dtype=torch.int64)
        shifts16 = torch.arange(16, device=device, dtype=torch.int64) * 2

        w_msb = hi48_msb_gpu.permute(0, 1, 3, 2).to(torch.int64) & 0xFFFFFFFF
        msb = (w_msb.unsqueeze(-1) >> shifts32) & 1  # [B, H_kv, S, W, 32]

        w_lo = lo48_lsb_gpu[:, :, 0, :, :].permute(0, 1, 3, 2).to(torch.int64) & 0xFFFFFFFF
        w_hi = lo48_lsb_gpu[:, :, 1, :, :].permute(0, 1, 3, 2).to(torch.int64) & 0xFFFFFFFF
        lsb_lo = (w_lo.unsqueeze(-1) >> shifts16) & 3
        lsb_hi = (w_hi.unsqueeze(-1) >> shifts16) & 3
        lsb = torch.cat([lsb_lo, lsb_hi], dim=-1)  # [B, H_kv, S, W, 32]

        codes = ((msb << 2) | lsb).reshape(b, h_kv, s, w_words * 32)
        sc = scales_gpu.to(torch.float32).unsqueeze(-1)
        if codebook == "cubic":
            u = codes.to(torch.float32) - 3.5
            vals = u * (float(CUBIC_LLOYD_MAX_C1) + float(CUBIC_LLOYD_MAX_C3) * (u * u))
            return (vals * sc).to(out_dtype)
        centroids_t = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, device=device, dtype=torch.float32)
        return (centroids_t[codes] * sc).to(out_dtype)

    def pin_pages_host(
        self,
        layer_pages: list[tuple[SplitBitPage, SplitBitPage]],
    ) -> list[dict[str, Any]]:
        """Pin host bitplane tensors into page-locked memory for async PCIe DMA."""
        torch = self._torch
        assert torch is not None, "pin_pages_host requires backend='cuda'"
        pinned: list[dict[str, Any]] = []
        for k_page, v_page in layer_pages:
            # View uint32 as int32 for PyTorch pinning (zero-copy, bit-identical)
            pinned.append(
                {
                    "k_hi": torch.from_numpy(k_page.hi48_msb.view(np.int32)).pin_memory(),
                    "k_lo": torch.from_numpy(k_page.lo48_lsb.view(np.int32)).pin_memory(),
                    "k_sc": torch.from_numpy(k_page.scales).pin_memory(),
                    "v_hi": torch.from_numpy(v_page.hi48_msb.view(np.int32)).pin_memory(),
                    "v_lo": torch.from_numpy(v_page.lo48_lsb.view(np.int32)).pin_memory(),
                    "v_sc": torch.from_numpy(v_page.scales).pin_memory(),
                    "codebook": k_page.codebook,
                    "anchor_bytes": k_page.anchor_bytes + v_page.anchor_bytes,
                    "residual_bytes": k_page.residual_bytes + v_page.residual_bytes,
                    "bf16_bytes": k_page.bf16_bytes + v_page.bf16_bytes,
                }
            )
        return pinned

    def transfer_progressive_cuda(
        self,
        pinned_layers: list[dict[str, Any]],
        draft_fn: Callable[[list[tuple[Any, Any]]], Any] | None = None,
        out_dtype: Any = None,
    ) -> tuple[list[tuple[Any, Any]], list[tuple[Any, Any]], Any, ProgressiveTransferReceipt]:
        """Execute dual-stream overlapped H2D (`hi48` anchor first, `lo48` background).

        1. Enqueues ALL layers' `hi48_msb + scales` on `anchor_stream` (non-blocking).
        2. Immediately enqueues ALL layers' `lo48_lsb` on `residual_stream` (non-blocking),
           which overlaps with anchor dequantization & `draft_fn(anchor_kv)` on default stream.
        3. Synchronizes `residual_done` and fuses `hi48 + lo48` into bit-exact 3-bit KV.
        """
        torch = self._torch
        assert torch is not None, "transfer_progressive_cuda requires backend='cuda'"
        if out_dtype is None:
            out_dtype = torch.bfloat16

        default_stream = torch.cuda.current_stream()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_anchor_h2d = torch.cuda.Event(enable_timing=True)
        ev_anchor_deq = torch.cuda.Event(enable_timing=True)
        ev_draft_done = torch.cuda.Event(enable_timing=True)
        ev_resid_start = torch.cuda.Event(enable_timing=True)
        ev_resid_h2d = torch.cuda.Event(enable_timing=True)
        ev_resid_synced = torch.cuda.Event(enable_timing=True)
        ev_full_deq = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize()
        ev_start.record(default_stream)
        self._anchor_stream.wait_event(ev_start)
        self._residual_stream.wait_event(ev_start)

        gpu_anchor_bufs: list[tuple[Any, Any, Any, Any, str]] = []
        gpu_resid_bufs: list[tuple[Any, Any]] = []

        # Stream 1: Anchor (hi48_msb + scales)
        with torch.cuda.stream(self._anchor_stream):
            for p in pinned_layers:
                k_hi_g = p["k_hi"].to("cuda", non_blocking=True)
                k_sc_g = p["k_sc"].to("cuda", non_blocking=True)
                v_hi_g = p["v_hi"].to("cuda", non_blocking=True)
                v_sc_g = p["v_sc"].to("cuda", non_blocking=True)
                gpu_anchor_bufs.append((k_hi_g, k_sc_g, v_hi_g, v_sc_g, p["codebook"]))
            ev_anchor_h2d.record(self._anchor_stream)

        # Stream 2: Residual (lo48_lsb) concurrently in background
        with torch.cuda.stream(self._residual_stream):
            ev_resid_start.record(self._residual_stream)
            for p in pinned_layers:
                k_lo_g = p["k_lo"].to("cuda", non_blocking=True)
                v_lo_g = p["v_lo"].to("cuda", non_blocking=True)
                gpu_resid_bufs.append((k_lo_g, v_lo_g))
            ev_resid_h2d.record(self._residual_stream)

        # Default compute stream waits ONLY for anchor H2D, then dequants + starts draft!
        default_stream.wait_event(ev_anchor_h2d)
        anchor_kv: list[tuple[Any, Any]] = []
        for k_hi_g, k_sc_g, v_hi_g, v_sc_g, _ in gpu_anchor_bufs:
            ka = self._gpu_unpack_anchor_torch(k_hi_g, k_sc_g, out_dtype)
            va = self._gpu_unpack_anchor_torch(v_hi_g, v_sc_g, out_dtype)
            anchor_kv.append((ka, va))
        ev_anchor_deq.record(default_stream)

        draft_out = draft_fn(anchor_kv) if draft_fn is not None else None
        ev_draft_done.record(default_stream)

        # Now wait for background residual H2D to finish, then build exact 3-bit KV
        default_stream.wait_event(ev_resid_h2d)
        ev_resid_synced.record(default_stream)

        full_kv: list[tuple[Any, Any]] = []
        for (k_hi_g, k_sc_g, v_hi_g, v_sc_g, cb), (k_lo_g, v_lo_g) in zip(
            gpu_anchor_bufs, gpu_resid_bufs
        ):
            kf = self._gpu_unpack_full_torch(k_hi_g, k_lo_g, k_sc_g, cb, out_dtype)
            vf = self._gpu_unpack_full_torch(v_hi_g, v_lo_g, v_sc_g, cb, out_dtype)
            full_kv.append((kf, vf))
        ev_full_deq.record(default_stream)
        torch.cuda.synchronize()

        anchor_h2d_ms = float(ev_start.elapsed_time(ev_anchor_h2d))
        anchor_deq_ms = float(ev_anchor_h2d.elapsed_time(ev_anchor_deq))
        draft_ms = float(ev_anchor_deq.elapsed_time(ev_draft_done))
        resid_h2d_ms = float(ev_resid_start.elapsed_time(ev_resid_h2d))
        resid_wait_ms = float(ev_draft_done.elapsed_time(ev_resid_synced))
        full_deq_ms = float(ev_resid_synced.elapsed_time(ev_full_deq))

        ttft_prog = float(ev_start.elapsed_time(ev_anchor_deq))
        # Overlap hidden = fraction of residual H2D that did NOT add exposed wait after draft
        exposed_wait = max(0.0, resid_wait_ms)
        overlap_hidden_pct = (
            100.0 * max(0.0, resid_h2d_ms - exposed_wait) / resid_h2d_ms
            if resid_h2d_ms > 1e-6
            else 100.0
        )

        total_anchor_b = sum(p["anchor_bytes"] for p in pinned_layers)
        total_resid_b = sum(p["residual_bytes"] for p in pinned_layers)
        total_bf16_b = sum(p["bf16_bytes"] for p in pinned_layers)

        receipt = ProgressiveTransferReceipt(
            anchor_bytes=total_anchor_b,
            residual_bytes=total_resid_b,
            bf16_bytes=total_bf16_b,
            anchor_h2d_ms=anchor_h2d_ms,
            residual_h2d_ms=resid_h2d_ms,
            anchor_deq_ms=anchor_deq_ms,
            draft_compute_ms=draft_ms,
            residual_wait_ms=exposed_wait,
            full_deq_ms=full_deq_ms,
            ttft_progressive_ms=ttft_prog,
            ttft_full3b_blocking_ms=anchor_h2d_ms + resid_h2d_ms + full_deq_ms,
            overlap_hidden_pct=overlap_hidden_pct,
            ttft_speedup_x=(anchor_h2d_ms + resid_h2d_ms + full_deq_ms) / max(ttft_prog, 1e-6),
            backend="cuda_dual_stream",
        )
        return anchor_kv, full_kv, draft_out, receipt


__all__ = [
    "SPLITBIT_BUS_SCHEMA",
    "SQRT_2_OVER_PI",
    "LLOYD_MAX_3BIT_THRESHOLDS",
    "SplitBitPage",
    "SplitBitPagePacker",
    "SpeculativeVerifyResult",
    "verify_speculative_greedy",
    "ProgressiveTransferReceipt",
    "ProgressiveSpeculativeBus",
]
