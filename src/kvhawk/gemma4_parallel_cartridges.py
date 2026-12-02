#!/usr/bin/env python3
"""KVHawk v1.1.0: Gemma-4 (`K == V` Hybrid Sliding + Global) Single-Read `stream_id` Broadcast
Action-Cartridge Continuous Batching (`ParallelPrompting`, `KVH-204`).

Exploits Gemma-4's native `K == V` + `partial_rotary_factor=0.25` global attention geometry
(`head_dim=512`, `rot_dim=128`, `nope_dim=384`, `attention_k_eq_v=True`, `v_norm` weightless):
  1. Single-Row 3-Bit `uint32` Bit-Plane Storage (`244 B/head/tok` vs `2,048 B/head/tok` BF16 = `8.39x`):
     - `v_planes`: `[H_kv, 3, D // 32, N_total]` uint32 + `v_norm`: `[H_kv, N_total]` fp16 (`194 B/head/tok`)
       serves BOTH `V` (all 512 dims) AND `K_nope` (384 NoPE dims = 75% of `K`, with `k_norm.weight`
       algebraically folded into `Q_nope` in `Pi_V`-rotated space!).
     - `k_rot_planes`: `[H_kv, 3, rot_dim // 32, N_total]` uint32 + `k_rot_norm`: `[H_kv, N_total]` fp16
       (`50 B/head/tok`) stores ONLY the 128 post-RoPE rotary dims of `K`.
     - Across `B=16` concurrent signed `.kvskill` Action Cartridges sharing a single `8K-16K` `.kvimage`
       worldstate, global KV HBM shrinks by **`~100x-135x`** vs Naive `B=16` BF16!
  2. Fused Triton Single-Read `stream_id` Broadcast Kernel (`gemma4_kv_3bit_parallel_broadcast_decode`):
     - Grid = `(H_kv * num_m_blocks, num_splits)` (for Gemma-4 E4B `B=16, G_q=4 -> M_total=64 <= BLOCK_M=64`,
       so `num_m_blocks == 1` — ZERO multiplication by `B`!).
     - Reads the shared 3-bit `K == V` `.kvimage` from HBM into SRAM EXACTLY ONCE per decode step across
       all `B` concurrent Action Cartridges, enforcing strict zero-bleed isolation via:
         `visible = (page_stream_ids == 0) | (page_stream_ids == slot_id + 1)`.
     - Optionally merges each slot's private BF16 live decode tail via exact FP32 online-softmax LSE merge.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Importing `kvhawk.gemma4_parallel_cartridges` NEVER imports `torch`, `triton`, or `transformers`.
  All GPU/PyTorch/Triton imports are strictly lazy inside call sites.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Beta Lloyd-Max Codebook & Byte Accounting (ZERO_TORCH_OK)
# ---------------------------------------------------------------------------
def solve_beta_lloyd_max_np(dim: int, bits: int = 3, n_iters: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact optimal Lloyd-Max centroids & midpoints for `f(x) ~ (1 - x^2)^((dim-3)/2)`."""
    n_levels = 1 << int(bits)
    bound = min(0.9999, 5.5 / math.sqrt(float(dim)))
    grid = np.linspace(-bound, bound, 16001, dtype=np.float64)
    log_pdf = 0.5 * (float(dim) - 3.0) * np.log1p(-(grid ** 2))
    log_pdf -= log_pdf.max()
    pdf = np.exp(log_pdf)
    pdf /= pdf.sum()
    cdf = np.cumsum(pdf)

    qs = (np.arange(n_levels) + 0.5) / float(n_levels)
    centroids = np.interp(qs, cdf, grid)
    for _ in range(n_iters):
        bounds = 0.5 * (centroids[:-1] + centroids[1:])
        edges = np.concatenate(([-bound - 1e-6], bounds, [bound + 1e-6]))
        new_c = centroids.copy()
        for k in range(n_levels):
            m = (grid >= edges[k]) & (grid < edges[k + 1])
            w = pdf[m].sum()
            if w > 1e-15:
                new_c[k] = (grid[m] * pdf[m]).sum() / w
        if np.max(np.abs(new_c - centroids)) < 1e-10:
            centroids = new_c
            break
        centroids = new_c
    thresholds = 0.5 * (centroids[:-1] + centroids[1:])
    return centroids.astype(np.float32), thresholds.astype(np.float32)


def _fwht_matrix_np(dim: int) -> np.ndarray:
    """Normalized Walsh-Hadamard matrix `H` (`H^T H = I`) of power-of-2 size `dim`."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 dim, got {dim}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(dim ** -0.5)


def _make_rht_matrix_np(dim: int, seed: int) -> np.ndarray:
    """Two-stage Randomized Hadamard orthogonal matrix `Pi = H D2 H D1` (column-right multiply: `x @ Pi^T`)."""
    rng = np.random.default_rng(int(seed))
    d1 = (rng.integers(0, 2, size=(dim,), dtype=np.int8) * 2 - 1).astype(np.float32)
    d2 = (rng.integers(0, 2, size=(dim,), dtype=np.int8) * 2 - 1).astype(np.float32)
    h = _fwht_matrix_np(dim)
    # Forward: y = H @ diag(d2) @ H @ diag(d1) @ x -> for row vectors x: y = x @ (Pi^T)
    pi = (h * d2[None, :]) @ (h * d1[None, :])
    return pi.astype(np.float32)


@dataclass
class Gemma4KEqV3BitCodec:
    """Pure-Python/NumPy codec metadata for Gemma-4 `K == V` 3-bit Single-Row caches (`ZERO_TORCH_OK`)."""

    num_global_layers: int
    head_dim: int = 512
    rot_dim: int = 128
    rotary_layout: str = "gemma4_neox"
    seed: int = 42069
    k_eq_v: bool = True
    v_centroids: np.ndarray = field(init=False)
    v_thresholds: np.ndarray = field(init=False)
    rot_centroids: np.ndarray = field(init=False)
    rot_thresholds: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.head_dim not in (64, 128, 256, 512):
            raise ValueError(f"Unsupported head_dim={self.head_dim}; expected one of (64, 128, 256, 512)")
        if self.rot_dim not in (32, 64, 128, 256) or self.rot_dim > self.head_dim:
            raise ValueError(f"Unsupported rot_dim={self.rot_dim} for head_dim={self.head_dim}")
        if self.rotary_layout not in ("gemma4_neox", "prefix"):
            raise ValueError(f"Unsupported rotary_layout={self.rotary_layout!r}")
        self.v_centroids, self.v_thresholds = solve_beta_lloyd_max_np(self.head_dim, bits=3)
        self.rot_centroids, self.rot_thresholds = solve_beta_lloyd_max_np(self.rot_dim, bits=3)

    @property
    def v_bytes_per_head(self) -> int:
        return (self.head_dim // 8) * 3 + 2  # 194 B for D=512

    @property
    def k_rot_bytes_per_head(self) -> int:
        return (self.rot_dim // 8) * 3 + 2  # 50 B for rot_dim=128

    @property
    def total_bytes_per_head(self) -> int:
        if self.k_eq_v:
            return self.v_bytes_per_head + self.k_rot_bytes_per_head  # 244 B for D=512, rot_dim=128
        return 2 * self.v_bytes_per_head  # 388 B for D=512 Dual-KV (E4B/E2B)


def gemma4_hybrid_kv_memory_summary(
    *,
    num_unique_global_layers: int,
    num_unique_sliding_layers: int,
    global_kv_heads: int,
    global_head_dim: int,
    global_rot_dim: int,
    sliding_kv_heads: int,
    sliding_head_dim: int,
    sliding_window: int,
    n_shared_tokens: int,
    batch_size: int,
    private_tokens_total: int,
    k_eq_v: bool = True,
) -> dict[str, Any]:
    """Exact byte & MiB accounting for Gemma-4 Hybrid Sliding+Global `B`-slot Action-Cartridge serving.

    Reports BOTH:
      - Global-layer KV HBM (`K == V` 3-bit single-row OR Dual-KV 3-bit CoW vs Naive `B` BF16 `K+V`)
      - Full Hybrid KV HBM (Global + O(1) Sliding Window ring buffers)
      - Per-step HBM read bandwidth: Arm 1 (Naive BF16) vs Arm 2 (CoW no-broadcast) vs Arm 3 (Single-Read broadcast)
    """
    mib = float(2**20)
    b = int(batch_size)
    n_sh = int(n_shared_tokens)
    n_priv_tot = int(private_tokens_total)
    n_total_packed = n_sh + n_priv_tot
    avg_priv = float(n_priv_tot) / float(max(1, b))

    # Global layers per-token bytes
    bf16_global_bpt = int(num_unique_global_layers) * int(global_kv_heads) * 2 * int(global_head_dim) * 2
    keqv_v_only_bpt = int(num_unique_global_layers) * int(global_kv_heads) * ((int(global_head_dim) // 8) * 3 + 2)
    keqv_krot_bpt = int(num_unique_global_layers) * int(global_kv_heads) * ((int(global_rot_dim) // 8) * 3 + 2)
    active_3bit_bpt = (keqv_v_only_bpt + keqv_krot_bpt) if k_eq_v else (2 * keqv_v_only_bpt)

    # Naive B-slot BF16 global KV (each slot has n_shared + avg_priv tokens)
    naive_bf16_global_bytes = int(round((b * n_sh + n_priv_tot) * bf16_global_bpt))
    # CoW 3-bit global KV (1 shared base + B private cartridges)
    cow_3bit_global_base_bytes = n_sh * active_3bit_bpt
    cow_3bit_global_total_bytes = n_total_packed * active_3bit_bpt

    # Sliding layers (fixed O(1) window in BF16 per slot)
    bf16_slide_bpt = int(num_unique_sliding_layers) * int(sliding_kv_heads) * 2 * int(sliding_head_dim) * 2
    sliding_ring_b_slots_bytes = b * min(n_sh, int(sliding_window)) * bf16_slide_bpt
    naive_bf16_total_ring_bytes = naive_bf16_global_bytes + sliding_ring_b_slots_bytes
    cow_3bit_total_ring_bytes = cow_3bit_global_total_bytes + sliding_ring_b_slots_bytes

    # Global-layer HBM reads per decode step
    arm1_global_read_bytes = naive_bf16_global_bytes
    arm2_global_read_bytes = (b * n_sh + n_priv_tot) * active_3bit_bpt
    arm3_global_read_bytes = n_total_packed * active_3bit_bpt

    return {
        "k_eq_v_mode": bool(k_eq_v),
        "global_bf16_bytes_per_tok": bf16_global_bpt,
        "global_keqv_v_only_bytes_per_tok": keqv_v_only_bpt,
        "global_keqv_3bit_single_row_bytes_per_tok": keqv_v_only_bpt + keqv_krot_bpt,
        "global_active_3bit_bytes_per_tok": active_3bit_bpt,
        "global_per_token_compression_vs_bf16": round(bf16_global_bpt / max(1, active_3bit_bpt), 2),
        "naive_bf16_b_global_kv_mib": round(naive_bf16_global_bytes / mib, 2),
        "cow_3bit_global_base_mib": round(cow_3bit_global_base_bytes / mib, 2),
        "cow_3bit_global_base_plus_skills_mib": round(cow_3bit_global_total_bytes / mib, 2),
        "global_vram_compression_vs_naive_bf16": round(
            naive_bf16_global_bytes / max(1, cow_3bit_global_total_bytes), 2
        ),
        "sliding_ring_b_slots_mib": round(sliding_ring_b_slots_bytes / mib, 2),
        "naive_bf16_hybrid_total_mib": round(naive_bf16_total_ring_bytes / mib, 2),
        "cow_3bit_hybrid_total_mib": round(cow_3bit_total_ring_bytes / mib, 2),
        "hybrid_vram_compression_vs_naive_bf16": round(
            naive_bf16_total_ring_bytes / max(1, cow_3bit_total_ring_bytes), 2
        ),
        "hbm_read_arm1_bf16_global_mib_per_step": round(arm1_global_read_bytes / mib, 2),
        "hbm_read_arm2_no_broadcast_global_mib_per_step": round(arm2_global_read_bytes / mib, 2),
        "hbm_read_arm3_broadcast_global_mib_per_step": round(arm3_global_read_bytes / mib, 2),
        "hbm_read_arm3_vs_arm2_reduction": round(arm2_global_read_bytes / max(1, arm3_global_read_bytes), 2),
        "hbm_read_arm3_vs_arm1_reduction": round(arm1_global_read_bytes / max(1, arm3_global_read_bytes), 2),
        "avg_private_tokens_per_slot": round(avg_priv, 2),
    }


# ---------------------------------------------------------------------------
# 2. Lazy PyTorch / Triton Helpers & RHT Cache
# ---------------------------------------------------------------------------
_RHT_CACHE: dict[tuple[int, int, int, int, str], dict[str, Any]] = {}
_TRITON_KERNELS: dict[str, Any] = {}
_SPLITK_SCRATCH: dict[tuple[Any, ...], tuple[Any, ...]] = {}


def _get_rht_tensors(codec: Gemma4KEqV3BitCodec, device: Any) -> dict[str, Any]:
    import torch

    key = (codec.num_global_layers, codec.head_dim, codec.rot_dim, codec.seed, str(device))
    cached = _RHT_CACHE.get(key)
    if cached is not None:
        return cached

    v_fwd: list[Any] = []
    v_inv: list[Any] = []
    rot_fwd: list[Any] = []
    for li in range(codec.num_global_layers):
        pi_v = _make_rht_matrix_np(codec.head_dim, codec.seed + li * 131 + 7)
        pi_r = _make_rht_matrix_np(codec.rot_dim, codec.seed + li * 131 + 53)
        # Row-vector forward: x @ pi^T ; inverse: y @ pi
        v_fwd.append(torch.from_numpy(pi_v.T.copy()).to(device=device, dtype=torch.float32))
        v_inv.append(torch.from_numpy(pi_v.copy()).to(device=device, dtype=torch.float32))
        rot_fwd.append(torch.from_numpy(pi_r.T.copy()).to(device=device, dtype=torch.float32))

    out = {
        "v_fwd": v_fwd,
        "v_inv": v_inv,
        "rot_fwd": rot_fwd,
        "v_centroids": torch.from_numpy(codec.v_centroids.copy()).to(device=device, dtype=torch.float32),
        "v_thresholds": torch.from_numpy(codec.v_thresholds.copy()).to(device=device, dtype=torch.float32),
        "rot_centroids": torch.from_numpy(codec.rot_centroids.copy()).to(device=device, dtype=torch.float32),
        "rot_thresholds": torch.from_numpy(codec.rot_thresholds.copy()).to(device=device, dtype=torch.float32),
        "vc_tuple": tuple(float(x) for x in codec.v_centroids.tolist()),
        "rc_tuple": tuple(float(x) for x in codec.rot_centroids.tolist()),
    }
    _RHT_CACHE[key] = out
    return out


def _extract_rot_slice_torch(x: Any, rot_dim: int, rotary_layout: str) -> Any:
    import torch

    if rotary_layout == "prefix":
        return x[..., :rot_dim]
    half_d = x.shape[-1] // 2
    rot_pairs = rot_dim // 2
    return torch.cat((x[..., :rot_pairs], x[..., half_d : half_d + rot_pairs]), dim=-1)


def _extract_nope_mask_torch(head_dim: int, rot_dim: int, rotary_layout: str, device: Any) -> Any:
    import torch

    mask = torch.ones(head_dim, dtype=torch.bool, device=device)
    if rotary_layout == "prefix":
        mask[:rot_dim] = False
    else:
        half_d = head_dim // 2
        rot_pairs = rot_dim // 2
        mask[:rot_pairs] = False
        mask[half_d : half_d + rot_pairs] = False
    return mask


def pack_3bit_planes_u32(idx: Any) -> Any:
    """Pack 3-bit indices `idx` of shape `(H_kv, N, D)` (uint8 in 0..7) into `(H_kv, 3, D // 32, N)` int32/uint32."""
    import torch

    H_kv, N, D = idx.shape
    if D % 32 != 0:
        raise ValueError(f"pack_3bit_planes_u32 requires D % 32 == 0, got D={D}")
    W = D // 32
    idx_u = idx.to(torch.int64).view(H_kv, N, W, 32)
    shifts = torch.arange(32, device=idx.device, dtype=torch.int64).view(1, 1, 1, 32)
    b0 = (((idx_u & 1) << shifts).sum(dim=-1)).to(torch.int32)
    b1 = ((((idx_u >> 1) & 1) << shifts).sum(dim=-1)).to(torch.int32)
    b2 = ((((idx_u >> 2) & 1) << shifts).sum(dim=-1)).to(torch.int32)
    # Stack -> (H_kv, 3, N, W) -> permute to (H_kv, 3, W, N) for coalesced N loads!
    planes = torch.stack((b0, b1, b2), dim=1).permute(0, 1, 3, 2).contiguous()
    return planes


def unpack_3bit_planes_u32(planes: Any) -> Any:
    """Unpack `(H_kv, 3, W, N)` int32 bit-planes back to `(H_kv, N, W * 32)` int64 indices in 0..7."""
    import torch

    H_kv, P, W, N = planes.shape
    assert P == 3
    p = planes.permute(0, 3, 2, 1).to(torch.int64)  # (H_kv, N, W, 3)
    # Mask to 32-bit unsigned before shifting
    p = p & 0xFFFFFFFF
    shifts = torch.arange(32, device=planes.device, dtype=torch.int64).view(1, 1, 1, 32)
    b0 = (p[..., 0:1] >> shifts) & 1
    b1 = (p[..., 1:2] >> shifts) & 1
    b2 = (p[..., 2:3] >> shifts) & 1
    idx = (b0 | (b1 << 1) | (b2 << 2)).reshape(H_kv, N, W * 32)
    return idx


def quantize_keqv_3bit_u32(
    k_post_rope: Any,
    v_normed: Any,
    codec: Gemma4KEqV3BitCodec,
    *,
    layer_idx: int,
) -> dict[str, Any]:
    """Quantize Gemma-4 global-layer `(k_post_rope, v_normed)` into Single-Row 3-bit `uint32` bit-planes.

    Args:
      k_post_rope: `(1, H_kv, N, D)` or `(H_kv, N, D)` post-RoPE keys (only its `rot_dim` rotary dims are quantized!)
      v_normed: `(1, H_kv, N, D)` or `(H_kv, N, D)` weightless-normed values (all `D` dims quantized; serves V & K_nope!)
    Returns:
      dict with `v_planes` `(H_kv, 3, D//32, N)` int32, `v_norm` `(H_kv, N)` fp16,
      `k_rot_planes` `(H_kv, 3, rot_dim//32, N)` int32, `k_rot_norm` `(H_kv, N)` fp16.
    """
    import torch

    if k_post_rope.ndim == 4:
        assert int(k_post_rope.shape[0]) == 1
        k_3d = k_post_rope[0]
    else:
        k_3d = k_post_rope
    if v_normed.ndim == 4:
        assert int(v_normed.shape[0]) == 1
        v_3d = v_normed[0]
    else:
        v_3d = v_normed

    device = v_3d.device
    rht = _get_rht_tensors(codec, device)

    # 1. Quantize V (all D dims) in Pi_V space
    vf = v_3d.float()
    v_norm = vf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    v_unit = vf / v_norm
    v_rot = torch.matmul(v_unit, rht["v_fwd"][layer_idx])
    v_idx = torch.bucketize(v_rot, rht["v_thresholds"])
    v_planes = pack_3bit_planes_u32(v_idx)

    # 2. Quantize K_rot (128 dims when k_eq_v=True) OR full post-RoPE K (512 dims when k_eq_v=False)
    if codec.k_eq_v:
        k_rot_raw = _extract_rot_slice_torch(k_3d.float(), codec.rot_dim, codec.rotary_layout)
        kr_norm = k_rot_raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        kr_unit = k_rot_raw / kr_norm
        kr_rot = torch.matmul(kr_unit, rht["rot_fwd"][layer_idx])
        kr_idx = torch.bucketize(kr_rot, rht["rot_thresholds"])
        k_rot_planes = pack_3bit_planes_u32(kr_idx)
    else:
        kf = k_3d.float()
        kr_norm = kf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        kr_unit = kf / kr_norm
        kr_rot = torch.matmul(kr_unit, rht["v_fwd"][layer_idx])
        kr_idx = torch.bucketize(kr_rot, rht["v_thresholds"])
        k_rot_planes = pack_3bit_planes_u32(kr_idx)

    return {
        "v_planes": v_planes,
        "v_norm": v_norm.squeeze(-1).to(torch.float16).contiguous(),
        "k_rot_planes": k_rot_planes,
        "k_rot_norm": kr_norm.squeeze(-1).to(torch.float16).contiguous(),
    }


def concat_keqv_3bit_pools(pools: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate `[shared_base, cartridge_1, ..., cartridge_B]` along the token axis (`dim=-1`)."""
    import torch

    return {
        "v_planes": torch.cat([p["v_planes"] for p in pools], dim=-1).contiguous(),
        "v_norm": torch.cat([p["v_norm"] for p in pools], dim=-1).contiguous(),
        "k_rot_planes": torch.cat([p["k_rot_planes"] for p in pools], dim=-1).contiguous(),
        "k_rot_norm": torch.cat([p["k_rot_norm"] for p in pools], dim=-1).contiguous(),
    }


# ---------------------------------------------------------------------------
# 3. Fused Triton Single-Read `stream_id` Broadcast Kernel for Gemma-4 `K == V`
# ---------------------------------------------------------------------------
def _get_triton_kernels() -> dict[str, Any]:
    if _TRITON_KERNELS:
        return _TRITON_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _lut3(idx, c0, c1, c2, c3, c4, c5, c6, c7):
        v = tl.where(idx == 0, c0, c1)
        v = tl.where(idx == 2, c2, v)
        v = tl.where(idx == 3, c3, v)
        v = tl.where(idx == 4, c4, v)
        v = tl.where(idx == 5, c5, v)
        v = tl.where(idx == 6, c6, v)
        v = tl.where(idx == 7, c7, v)
        return v

    @triton.jit
    def _dot_acc(a, b, acc, USE_BF16_DOT: tl.constexpr):
        if USE_BF16_DOT:
            return tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        return tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)

    @triton.jit
    def _gemma4_keqv_u32_broadcast_d512_kernel(
        q_nope_pi_ptr,
        q_rot_pi_ptr,
        slot_ids_ptr,
        v_planes_ptr,
        v_norm_ptr,
        kr_planes_ptr,
        kr_norm_ptr,
        page_stream_ids_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        N_total,
        split_size,
        M_total,
        num_m_blocks,
        num_splits,
        scale,
        stride_qn_hkv,
        stride_qn_m,
        stride_qr_hkv,
        stride_qr_m,
        stride_vp_h,
        stride_vp_p,
        stride_vp_w,
        stride_vn_h,
        stride_vn_t,
        stride_kp_h,
        stride_kp_p,
        stride_kp_w,
        stride_kn_h,
        stride_kn_t,
        stride_pm_hkv,
        stride_pm_m,
        stride_pa_hkv,
        stride_pa_m,
        stride_pa_sp,
        vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
        rc0, rc1, rc2, rc3, rc4, rc5, rc6, rc7,
        W_V: tl.constexpr,
        W_ROT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        IS_KEQV: tl.constexpr,
    ):
        """Production Gemma-4 `K == V` Single-Read `stream_id` Broadcast 3-Bit Kernel (`D` in `{64,128,256,512}`).

        Cleanly handles up to 16 32-dim register accumulators (`acc0..acc15`) with ZERO register-slice
        assignment hacks and L1-resident `v_planes` reuse between NoPE score and V accumulation!
        """
        pid0 = tl.program_id(0)
        split_id = tl.program_id(1)
        h_kv = pid0 // num_m_blocks
        mg = pid0 % num_m_blocks

        m_offs = mg * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < M_total
        bit_offs = tl.arange(0, 32).to(tl.uint32)
        d32_offs = tl.arange(0, 32)

        q_slot = tl.load(slot_ids_ptr + m_offs.to(tl.int64), mask=m_mask, other=-1).to(tl.int32)

        split_start = split_id * split_size
        split_end = tl.minimum(N_total, split_start + split_size)

        qn_base = h_kv.to(tl.int64) * stride_qn_hkv + m_offs[:, None].to(tl.int64) * stride_qn_m
        qr_base = h_kv.to(tl.int64) * stride_qr_hkv + m_offs[:, None].to(tl.int64) * stride_qr_m

        vp_base = h_kv.to(tl.int64) * stride_vp_h
        vn_base = h_kv.to(tl.int64) * stride_vn_h
        kp_base = h_kv.to(tl.int64) * stride_kp_h
        kn_base = h_kv.to(tl.int64) * stride_kn_h

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        # Register accumulators: 2 for D=64, 4 for D=128, 8 for D=256, 16 for D=512
        acc0 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        if W_V >= 4:
            acc2 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        if W_V >= 8:
            acc4 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc5 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc6 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc7 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        if W_V >= 16:
            acc8 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc9 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc10 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc11 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc12 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc13 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc14 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc15 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)

        for ks in range(split_start, split_end, BLOCK_N):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end

            # 1. Rotary score over W_ROT words (4 words = 128 dims on Gemma-4)
            dot_rot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for w in tl.static_range(0, W_ROT):
                qr_w = tl.load(
                    q_rot_pi_ptr + qr_base + (w * 32 + d32_offs)[None, :].to(tl.int64),
                    mask=m_mask[:, None],
                    other=0.0,
                )
                kp0 = tl.load(kr_planes_ptr + kp_base + 0 * stride_kp_p + w * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp1 = tl.load(kr_planes_ptr + kp_base + 1 * stride_kp_p + w * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp2 = tl.load(kr_planes_ptr + kp_base + 2 * stride_kp_p + w * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                ki = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                kd = _lut3(ki, rc0, rc1, rc2, rc3, rc4, rc5, rc6, rc7)
                dot_rot = _dot_acc(qr_w, tl.trans(kd.to(tl.bfloat16) if USE_BF16_DOT else kd), dot_rot, USE_BF16_DOT)

            # 2. NoPE score over W_V words (ONLY when IS_KEQV=True; when IS_KEQV=False, dot_rot already computed full 512-dim <Q, K>!)
            kn = tl.load(kr_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
            vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)
            if IS_KEQV:
                dot_nope = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for w in tl.static_range(0, W_V):
                    qn_w = tl.load(
                        q_nope_pi_ptr + qn_base + (w * 32 + d32_offs)[None, :].to(tl.int64),
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + w * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                    vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + w * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                    vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + w * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                    vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                    vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                    dot_nope = _dot_acc(qn_w, tl.trans(vd.to(tl.bfloat16) if USE_BF16_DOT else vd), dot_nope, USE_BF16_DOT)
                raw_dot = dot_rot * kn[None, :] + dot_nope * vn[None, :]
            else:
                raw_dot = dot_rot * kn[None, :]

            # 3. Strict zero-bleed `stream_id` visibility predicate
            p_sid = tl.load(page_stream_ids_ptr + k_offs, mask=k_mask, other=-1).to(tl.int32)
            visible = (p_sid[None, :] == 0) | (p_sid[None, :] == (q_slot[:, None] + 1))
            valid = m_mask[:, None] & k_mask[None, :] & visible
            scores = tl.where(valid, raw_dot * scale, -float("inf"))

            # 4. Online softmax update (zero NaN on all-masked tiles)
            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * vn[None, :]
            p_v_mm = p_v.to(tl.bfloat16) if USE_BF16_DOT else p_v

            # 5. Value accumulation reusing L1-resident `v_planes`
            vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
            acc0 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc0 * alpha[:, None], USE_BF16_DOT)

            vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
            acc1 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc1 * alpha[:, None], USE_BF16_DOT)

            if W_V >= 4:
                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc2 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc2 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc3 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc3 * alpha[:, None], USE_BF16_DOT)

            if W_V >= 8:
                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 4 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 4 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 4 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc4 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc4 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 5 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 5 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 5 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc5 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc5 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 6 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 6 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 6 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc6 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc6 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 7 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 7 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 7 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc7 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc7 * alpha[:, None], USE_BF16_DOT)

            if W_V >= 16:
                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 8 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 8 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 8 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc8 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc8 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 9 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 9 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 9 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc9 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc9 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 10 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 10 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 10 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc10 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc10 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 11 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 11 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 11 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc11 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc11 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 12 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 12 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 12 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc12 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc12 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 13 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 13 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 13 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc13 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc13 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 14 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 14 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 14 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc14 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc14 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 15 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 15 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 15 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd = _lut3(vi, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc15 = _dot_acc(p_v_mm, vd.to(tl.bfloat16) if USE_BF16_DOT else vd, acc15 * alpha[:, None], USE_BF16_DOT)

            m_i = m_new

        pm_base = h_kv.to(tl.int64) * stride_pm_hkv + m_offs.to(tl.int64) * stride_pm_m + split_id
        tl.store(part_m_ptr + pm_base, m_i, mask=m_mask)
        tl.store(part_l_ptr + pm_base, l_i, mask=m_mask)

        pa_base = (
            part_acc_ptr
            + h_kv.to(tl.int64) * stride_pa_hkv
            + m_offs[:, None].to(tl.int64) * stride_pa_m
            + split_id.to(tl.int64) * stride_pa_sp
        )
        tl.store(pa_base + (0 * 32 + d32_offs)[None, :].to(tl.int64), acc0, mask=m_mask[:, None])
        tl.store(pa_base + (1 * 32 + d32_offs)[None, :].to(tl.int64), acc1, mask=m_mask[:, None])
        if W_V >= 4:
            tl.store(pa_base + (2 * 32 + d32_offs)[None, :].to(tl.int64), acc2, mask=m_mask[:, None])
            tl.store(pa_base + (3 * 32 + d32_offs)[None, :].to(tl.int64), acc3, mask=m_mask[:, None])
        if W_V >= 8:
            tl.store(pa_base + (4 * 32 + d32_offs)[None, :].to(tl.int64), acc4, mask=m_mask[:, None])
            tl.store(pa_base + (5 * 32 + d32_offs)[None, :].to(tl.int64), acc5, mask=m_mask[:, None])
            tl.store(pa_base + (6 * 32 + d32_offs)[None, :].to(tl.int64), acc6, mask=m_mask[:, None])
            tl.store(pa_base + (7 * 32 + d32_offs)[None, :].to(tl.int64), acc7, mask=m_mask[:, None])
        if W_V >= 16:
            tl.store(pa_base + (8 * 32 + d32_offs)[None, :].to(tl.int64), acc8, mask=m_mask[:, None])
            tl.store(pa_base + (9 * 32 + d32_offs)[None, :].to(tl.int64), acc9, mask=m_mask[:, None])
            tl.store(pa_base + (10 * 32 + d32_offs)[None, :].to(tl.int64), acc10, mask=m_mask[:, None])
            tl.store(pa_base + (11 * 32 + d32_offs)[None, :].to(tl.int64), acc11, mask=m_mask[:, None])
            tl.store(pa_base + (12 * 32 + d32_offs)[None, :].to(tl.int64), acc12, mask=m_mask[:, None])
            tl.store(pa_base + (13 * 32 + d32_offs)[None, :].to(tl.int64), acc13, mask=m_mask[:, None])
            tl.store(pa_base + (14 * 32 + d32_offs)[None, :].to(tl.int64), acc14, mask=m_mask[:, None])
            tl.store(pa_base + (15 * 32 + d32_offs)[None, :].to(tl.int64), acc15, mask=m_mask[:, None])

    @triton.jit
    def _gemma4_keqv_reduce_splitk_kernel(
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        out_rot_ptr,
        lse_ptr,
        B_sz,
        H_kv,
        n_rep,
        num_splits,
        stride_pm_hkv,
        stride_pm_m,
        stride_pa_hkv,
        stride_pa_m,
        stride_pa_sp,
        stride_or_b,
        stride_or_h,
        stride_lse_b,
        HEAD_DIM: tl.constexpr,
        MAX_SPLITS: tl.constexpr,
    ):
        """Reduce Split-K partial `(m, l, acc)` into `[B, H_q, D]` rotated output + `[B, H_q]` LSE."""
        pid = tl.program_id(0)
        b_idx = pid // (H_kv * n_rep)
        rem = pid % (H_kv * n_rep)
        h_kv = rem // n_rep
        g_idx = rem % n_rep
        h_q = h_kv * n_rep + g_idx
        m_idx = b_idx * n_rep + g_idx

        sp_offs = tl.arange(0, MAX_SPLITS)
        sp_mask = sp_offs < num_splits
        pm_base = h_kv.to(tl.int64) * stride_pm_hkv + m_idx.to(tl.int64) * stride_pm_m
        ms = tl.load(part_m_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=-float("inf"))
        ls = tl.load(part_l_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=0.0)

        m_max = tl.max(ms, axis=0)
        valid_any = m_max > -1e30
        m_safe = tl.where(valid_any, m_max, 0.0)
        w = tl.where(sp_mask & (ms > -1e30), tl.exp(ms - m_safe), 0.0)
        l_tot = tl.sum(ls * w, axis=0)
        lse = tl.where(valid_any & (l_tot > 0.0), m_safe + tl.log(tl.maximum(l_tot, 1e-30)), -float("inf"))
        tl.store(lse_ptr + b_idx.to(tl.int64) * stride_lse_b + h_q.to(tl.int64), lse)

        d_offs = tl.arange(0, HEAD_DIM)
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        pa_base = h_kv.to(tl.int64) * stride_pa_hkv + m_idx.to(tl.int64) * stride_pa_m
        for sp in range(0, num_splits):
            ms_i = tl.load(part_m_ptr + pm_base + sp)
            w_i = tl.where(ms_i > -1e30, tl.exp(ms_i - m_safe), 0.0)
            a_i = tl.load(part_acc_ptr + pa_base + sp.to(tl.int64) * stride_pa_sp + d_offs.to(tl.int64))
            acc += a_i * w_i

        inv_l = tl.where(valid_any & (l_tot > 0.0), 1.0 / tl.maximum(l_tot, 1e-30), 0.0)
        out_v = acc * inv_l
        or_base = b_idx.to(tl.int64) * stride_or_b + h_q.to(tl.int64) * stride_or_h
        tl.store(out_rot_ptr + or_base + d_offs.to(tl.int64), out_v)

    _TRITON_KERNELS["broadcast_d512"] = _gemma4_keqv_u32_broadcast_d512_kernel
    _TRITON_KERNELS["reduce_splitk"] = _gemma4_keqv_reduce_splitk_kernel
    return _TRITON_KERNELS


# ---------------------------------------------------------------------------
# 4. Exact Online-Softmax Two-Pool LSE Merge & BF16 Live Tail Attention
# ---------------------------------------------------------------------------
def _batched_bf16_live_attention_lse(
    q: Any,
    live_k: Any,
    live_v: Any,
    *,
    scale: float,
    live_mask: Any = None,
) -> tuple[Any, Any]:
    """Exact FP32 attention over per-slot BF16 live decode tails `[B, H_kv, L_live, D]`."""
    import torch

    B, H_q, C, D = q.shape
    H_kv = int(live_k.shape[1])
    n_rep = H_q // H_kv
    k_rep = live_k.float().repeat_interleave(n_rep, dim=1)
    v_rep = live_v.float().repeat_interleave(n_rep, dim=1)
    scores = torch.matmul(q.float(), k_rep.transpose(-2, -1)) * float(scale)
    if live_mask is not None:
        scores = scores.masked_fill(~live_mask.view(B, 1, 1, -1), -float("inf"))
    m = scores.max(dim=-1, keepdim=True).values
    valid_any = m > -1e30
    m_safe = torch.where(valid_any, m, torch.zeros_like(m))
    p = torch.where(scores > -1e30, torch.exp(scores - m_safe), torch.zeros_like(scores))
    l = p.sum(dim=-1, keepdim=True)
    out = torch.matmul(p, v_rep) / l.clamp(min=1e-30)
    out = torch.where(valid_any, out, torch.zeros_like(out))
    lse = torch.where(valid_any.squeeze(-1), m_safe.squeeze(-1) + torch.log(l.squeeze(-1).clamp(min=1e-30)), torch.full((B, H_q, C), -float("inf"), device=q.device))
    return out, lse


def merge_two_pool_lse(o1: Any, lse1: Any, o2: Any, lse2: Any, out_dtype: Any) -> Any:
    """Exact FP32 online-softmax merge of Pool 0 (3-bit) and Pool 1 (BF16 live tail)."""
    import torch

    m = torch.maximum(lse1, lse2)
    valid = m > -1e30
    m_safe = torch.where(valid, m, torch.zeros_like(m))
    w1 = torch.where(lse1 > -1e30, torch.exp(lse1 - m_safe), torch.zeros_like(lse1))
    w2 = torch.where(lse2 > -1e30, torch.exp(lse2 - m_safe), torch.zeros_like(lse2))
    denom = (w1 + w2).clamp(min=1e-30)
    out = (o1.float() * w1.unsqueeze(-1) + o2.float() * w2.unsqueeze(-1)) / denom.unsqueeze(-1)
    out = torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))
    return out.to(out_dtype)


def _choose_num_splits(n_total: int, num_splits: int | None) -> int:
    if num_splits is not None:
        return max(1, int(num_splits))
    if n_total <= 512:
        return 4
    if n_total <= 2048:
        return 8
    if n_total <= 8192:
        return 16
    return 32


# ---------------------------------------------------------------------------
# 5. Public Broadcast & Reference Entrypoints
# ---------------------------------------------------------------------------
def gemma4_kv_3bit_parallel_broadcast_decode(
    q: Any,
    v_planes: Any,
    v_norm: Any,
    k_rot_planes: Any,
    k_rot_norm: Any,
    page_stream_ids: Any,
    codec: Gemma4KEqV3BitCodec,
    *,
    layer_idx: int,
    k_norm_weight: Any = None,
    slot_ids: Any = None,
    bf16_live_k: Any = None,
    bf16_live_v: Any = None,
    bf16_live_mask: Any = None,
    scale: float | None = None,
    num_splits: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    use_bf16_dot: bool | None = None,
    num_warps: int | None = None,
    num_stages: int = 1,
    return_lse: bool = False,
) -> Any:
    """KVHawk v1.1.0 Gemma-4 `K == V` Single-Read `stream_id` Broadcast 3-Bit Decode.

    Args:
      q: `(B, H_q, 1, D)` post-RoPE query tensor (`C == 1`).
      v_planes: `(H_kv, 3, D // 32, N_total)` int32 3-bit bit-planes for `V` (serves BOTH `V` & `K_nope`).
      v_norm: `(H_kv, N_total)` fp16 norms for `V`.
      k_rot_planes: `(H_kv, 3, rot_dim // 32, N_total)` int32 3-bit bit-planes for `K_rot`.
      k_rot_norm: `(H_kv, N_total)` fp16 norms for `K_rot`.
      page_stream_ids: `(N_total,)` int32 (`0` = shared base `.kvimage`, `slot + 1` = private `.kvskill`).
      codec: `Gemma4KEqV3BitCodec`.
      layer_idx: Index into global layers (`0 .. codec.num_global_layers - 1`).
      k_norm_weight: Optional `(D,)` `attn.k_norm.weight` folded algebraically into `Q_nope`.
    """
    import torch

    B_sz, H_q, C, D = q.shape
    if C != 1:
        raise ValueError(f"gemma4_kv_3bit_parallel_broadcast_decode requires C == 1, got C={C}")
    if D != codec.head_dim:
        raise ValueError(f"q head_dim={D} != codec.head_dim={codec.head_dim}")

    H_kv = int(v_planes.shape[0])
    N_total = int(v_planes.shape[3])
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    n_rep = H_q // H_kv
    M_total = B_sz * n_rep
    device = q.device
    attn_scale = float(scale) if scale is not None else (D ** -0.5)

    if N_total == 0:
        out_zero = torch.zeros((B_sz, H_q, 1, D), dtype=torch.float32, device=device)
        lse_inf = torch.full((B_sz, H_q, 1), -float("inf"), dtype=torch.float32, device=device)
        if bf16_live_k is not None and bf16_live_v is not None and int(bf16_live_k.shape[2]) > 0:
            o_live, lse_live = _batched_bf16_live_attention_lse(
                q, bf16_live_k, bf16_live_v, scale=attn_scale, live_mask=bf16_live_mask
            )
            return (o_live, lse_live) if return_lse else o_live.to(q.dtype)
        return (out_zero, lse_inf) if return_lse else out_zero.to(q.dtype)

    if not q.is_cuda:
        # Clean CPU fallback using exact FP32 reference so CPU tests work without CUDA!
        o_ref, lse_ref = reference_gemma4_keqv_parallel_broadcast_attention(
            q,
            v_planes,
            v_norm,
            k_rot_planes,
            k_rot_norm,
            page_stream_ids,
            codec,
            layer_idx=layer_idx,
            k_norm_weight=k_norm_weight,
            slot_ids=slot_ids,
            bf16_live_k=bf16_live_k,
            bf16_live_v=bf16_live_v,
            bf16_live_mask=bf16_live_mask,
            scale=attn_scale,
            return_lse=True,
        )
        return (o_ref, lse_ref) if return_lse else o_ref.to(q.dtype)

    import triton

    use_bf16 = bool(q.dtype == torch.bfloat16) if use_bf16_dot is None else bool(use_bf16_dot)
    mm_dtype = torch.bfloat16 if use_bf16 else torch.float32

    rht = _get_rht_tensors(codec, device)
    qf = q[:, :, 0, :].float()  # (B, H_q, D)

    if codec.k_eq_v:
        # 1. Extract Q_rot (128 dims) and rotate into Pi_rot space -> [H_kv, M_total, rot_dim]
        q_rot_raw = _extract_rot_slice_torch(qf, codec.rot_dim, codec.rotary_layout)
        q_rot_pi = (
            torch.matmul(q_rot_raw, rht["rot_fwd"][layer_idx])
            .view(B_sz, H_kv, n_rep, codec.rot_dim)
            .transpose(0, 1)
            .reshape(H_kv, M_total, codec.rot_dim)
            .to(mm_dtype)
            .contiguous()
        )
        # 2. Build Q_nope_padded (zero on rotary dims, fold k_norm.weight on NoPE dims!) -> rotate into Pi_V space
        nope_mask = _extract_nope_mask_torch(D, codec.rot_dim, codec.rotary_layout, device)
        q_nope_pad = torch.where(nope_mask.view(1, 1, D), qf, torch.zeros_like(qf))
        if k_norm_weight is not None:
            kn_w = k_norm_weight.detach().to(device=device, dtype=torch.float32).reshape(1, 1, D)
            q_nope_pad = q_nope_pad * kn_w
        q_nope_pi = (
            torch.matmul(q_nope_pad, rht["v_fwd"][layer_idx])
            .view(B_sz, H_kv, n_rep, D)
            .transpose(0, 1)
            .reshape(H_kv, M_total, D)
            .to(mm_dtype)
            .contiguous()
        )
    else:
        # Dual-KV mode (e.g. Gemma-4 E4B/E2B where attention_k_eq_v=False): full D-dim Q in Pi_V space!
        q_rot_pi = (
            torch.matmul(qf, rht["v_fwd"][layer_idx])
            .view(B_sz, H_kv, n_rep, D)
            .transpose(0, 1)
            .reshape(H_kv, M_total, D)
            .to(mm_dtype)
            .contiguous()
        )
        q_nope_pi = q_rot_pi

    n_splits = _choose_num_splits(N_total, num_splits)
    dec_block_n = max(16, int(block_n) if block_n is not None else 32)
    split_size = triton.cdiv(N_total, n_splits)
    if split_size > dec_block_n:
        split_size = triton.cdiv(split_size, dec_block_n) * dec_block_n
        n_splits = triton.cdiv(N_total, split_size)

    if block_m is None:
        m_pow2 = 1 << (max(16, M_total) - 1).bit_length()
        dec_block_m = min(64, m_pow2)
    else:
        dec_block_m = max(16, int(block_m))
    num_m_blocks = triton.cdiv(M_total, dec_block_m)

    skey = (B_sz, H_kv, n_rep, int(n_splits), D, str(device))
    scratch = _SPLITK_SCRATCH.get(skey)
    if scratch is None:
        part_m = torch.empty((H_kv, M_total, int(n_splits)), dtype=torch.float32, device=device)
        part_l = torch.empty((H_kv, M_total, int(n_splits)), dtype=torch.float32, device=device)
        part_acc = torch.empty((H_kv, M_total, int(n_splits), D), dtype=torch.float32, device=device)
        o_rot_buf = torch.empty((B_sz, H_q, D), dtype=torch.float32, device=device)
        lse_buf = torch.empty((B_sz, H_q), dtype=torch.float32, device=device)
        default_slot_ids = (
            torch.arange(B_sz, dtype=torch.int32, device=device)
            .repeat_interleave(n_rep)
            .contiguous()
        )
        _SPLITK_SCRATCH[skey] = (part_m, part_l, part_acc, o_rot_buf, lse_buf, default_slot_ids)
    else:
        part_m, part_l, part_acc, o_rot_buf, lse_buf, default_slot_ids = scratch

    if slot_ids is None:
        slot_ids_t = default_slot_ids
    else:
        sid_in = slot_ids.to(device=device, dtype=torch.int32).reshape(-1)
        if int(sid_in.numel()) == B_sz:
            slot_ids_t = sid_in.repeat_interleave(n_rep).contiguous()
        elif int(sid_in.numel()) == M_total:
            slot_ids_t = sid_in.contiguous()
        else:
            raise ValueError(f"slot_ids length {int(sid_in.numel())} != B={B_sz} or M={M_total}")

    p_sid_t = page_stream_ids.to(device=device, dtype=torch.int32).reshape(-1).contiguous()

    kernels = _get_triton_kernels()
    bcast_kernel = kernels["broadcast_d512"]
    reduce_kernel = kernels["reduce_splitk"]

    warps = int(num_warps) if num_warps is not None else (8 if dec_block_m >= 64 else 4)
    grid = (H_kv * num_m_blocks, int(n_splits))

    vc = rht["vc_tuple"]
    rc = rht["rc_tuple"] if codec.k_eq_v else rht["vc_tuple"]
    w_rot = (codec.rot_dim // 32) if codec.k_eq_v else (D // 32)

    bcast_kernel[grid](
        q_nope_pi,
        q_rot_pi,
        slot_ids_t,
        v_planes,
        v_norm,
        k_rot_planes,
        k_rot_norm,
        p_sid_t,
        part_m,
        part_l,
        part_acc,
        N_total,
        split_size,
        M_total,
        num_m_blocks,
        int(n_splits),
        attn_scale,
        q_nope_pi.stride(0),
        q_nope_pi.stride(1),
        q_rot_pi.stride(0),
        q_rot_pi.stride(1),
        v_planes.stride(0),
        v_planes.stride(1),
        v_planes.stride(2),
        v_norm.stride(0),
        v_norm.stride(1),
        k_rot_planes.stride(0),
        k_rot_planes.stride(1),
        k_rot_planes.stride(2),
        k_rot_norm.stride(0),
        k_rot_norm.stride(1),
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        vc[0], vc[1], vc[2], vc[3], vc[4], vc[5], vc[6], vc[7],
        rc[0], rc[1], rc[2], rc[3], rc[4], rc[5], rc[6], rc[7],
        W_V=D // 32,
        W_ROT=w_rot,
        BLOCK_M=dec_block_m,
        BLOCK_N=dec_block_n,
        USE_BF16_DOT=use_bf16,
        IS_KEQV=codec.k_eq_v,
        num_warps=warps,
        num_stages=int(num_stages),
    )

    max_splits_pow2 = 1 << (max(1, int(n_splits)) - 1).bit_length()
    reduce_kernel[(B_sz * H_q,)](
        part_m,
        part_l,
        part_acc,
        o_rot_buf,
        lse_buf,
        B_sz,
        H_kv,
        n_rep,
        int(n_splits),
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        o_rot_buf.stride(0),
        o_rot_buf.stride(1),
        lse_buf.stride(0),
        HEAD_DIM=D,
        MAX_SPLITS=max(16, max_splits_pow2),
        num_warps=4,
    )

    # Inverse RHT ONCE on the reduced output: (B, H_q, D) -> (B, H_q, 1, D)
    o_pool0 = torch.matmul(o_rot_buf, rht["v_inv"][layer_idx]).unsqueeze(2)
    lse_pool0 = lse_buf.unsqueeze(2)

    if bf16_live_k is not None and bf16_live_v is not None and int(bf16_live_k.shape[2]) > 0:
        o_live, lse_live = _batched_bf16_live_attention_lse(
            q, bf16_live_k, bf16_live_v, scale=attn_scale, live_mask=bf16_live_mask
        )
        merged = merge_two_pool_lse(o_pool0, lse_pool0, o_live, lse_live, torch.float32)
        if return_lse:
            lse_tot = torch.logaddexp(lse_pool0, lse_live)
            return merged, lse_tot
        return merged.to(q.dtype)

    return (o_pool0, lse_pool0) if return_lse else o_pool0.to(q.dtype)


def reference_gemma4_keqv_parallel_broadcast_attention(
    q: Any,
    v_planes: Any,
    v_norm: Any,
    k_rot_planes: Any,
    k_rot_norm: Any,
    page_stream_ids: Any,
    codec: Gemma4KEqV3BitCodec,
    *,
    layer_idx: int,
    k_norm_weight: Any = None,
    slot_ids: Any = None,
    bf16_live_k: Any = None,
    bf16_live_v: Any = None,
    bf16_live_mask: Any = None,
    scale: float | None = None,
    return_lse: bool = False,
) -> Any:
    """Exact IEEE FP32 PyTorch reference verifier for `gemma4_kv_3bit_parallel_broadcast_decode`."""
    import torch

    B_sz, H_q, C, D = q.shape
    if C != 1:
        raise ValueError(f"reference_gemma4_keqv_parallel_broadcast_attention requires C == 1, got C={C}")
    H_kv = int(v_planes.shape[0])
    N_total = int(v_planes.shape[3])
    n_rep = H_q // H_kv
    device = q.device
    attn_scale = float(scale) if scale is not None else (D ** -0.5)

    rht = _get_rht_tensors(codec, device)
    qf = q.float()  # (B, H_q, 1, D)

    # Unpack V and K_rot (or full K when k_eq_v=False) in rotated space
    v_idx = unpack_3bit_planes_u32(v_planes)  # (H_kv, N, D)
    v_y = rht["v_centroids"][v_idx] * v_norm.float().unsqueeze(-1)  # (H_kv, N, D)
    kr_idx = unpack_3bit_planes_u32(k_rot_planes)
    v_rep = v_y.repeat_interleave(n_rep, dim=0).unsqueeze(0)  # (1, H_q, N, D)

    if codec.k_eq_v:
        kr_y = rht["rot_centroids"][kr_idx] * k_rot_norm.float().unsqueeze(-1)  # (H_kv, N, rot_dim)
        q_rot_raw = _extract_rot_slice_torch(qf, codec.rot_dim, codec.rotary_layout)
        q_rot_pi = torch.matmul(q_rot_raw, rht["rot_fwd"][layer_idx])
        nope_mask = _extract_nope_mask_torch(D, codec.rot_dim, codec.rotary_layout, device)
        q_nope_pad = torch.where(nope_mask.view(1, 1, 1, D), qf, torch.zeros_like(qf))
        if k_norm_weight is not None:
            kn_w = k_norm_weight.detach().to(device=device, dtype=torch.float32).reshape(1, 1, 1, D)
            q_nope_pad = q_nope_pad * kn_w
        q_nope_pi = torch.matmul(q_nope_pad, rht["v_fwd"][layer_idx])
        kr_rep = kr_y.repeat_interleave(n_rep, dim=0).unsqueeze(0)
        scores_rot = torch.matmul(q_rot_pi, kr_rep.transpose(-2, -1))
        scores_nope = torch.matmul(q_nope_pi, v_rep.transpose(-2, -1))
        scores = (scores_rot + scores_nope) * attn_scale
    else:
        kr_y = rht["v_centroids"][kr_idx] * k_rot_norm.float().unsqueeze(-1)  # (H_kv, N, D)
        q_pi = torch.matmul(qf, rht["v_fwd"][layer_idx])
        kr_rep = kr_y.repeat_interleave(n_rep, dim=0).unsqueeze(0)
        scores = torch.matmul(q_pi, kr_rep.transpose(-2, -1)) * attn_scale

    # Strict zero-bleed stream_id mask
    p_sid = page_stream_ids.to(device=device, dtype=torch.int64).reshape(1, 1, 1, N_total)
    if slot_ids is None:
        q_slots = torch.arange(B_sz, device=device, dtype=torch.int64).view(B_sz, 1, 1, 1)
    else:
        q_slots = slot_ids.to(device=device, dtype=torch.int64).reshape(B_sz, 1, 1, 1)
    visible = (p_sid == 0) | (p_sid == (q_slots + 1))
    scores = scores.masked_fill(~visible, -float("inf"))

    m = scores.max(dim=-1, keepdim=True).values
    valid_any = m > -1e30
    m_safe = torch.where(valid_any, m, torch.zeros_like(m))
    p = torch.where(visible, torch.exp(scores - m_safe), torch.zeros_like(scores))
    l = p.sum(dim=-1, keepdim=True)
    o_rot = torch.matmul(p, v_rep) / l.clamp(min=1e-30)
    o_rot = torch.where(valid_any, o_rot, torch.zeros_like(o_rot))
    o_pool0 = torch.matmul(o_rot, rht["v_inv"][layer_idx])
    lse_pool0 = torch.where(
        valid_any.squeeze(-1),
        m_safe.squeeze(-1) + torch.log(l.squeeze(-1).clamp(min=1e-30)),
        torch.full((B_sz, H_q, 1), -float("inf"), device=device),
    )

    if bf16_live_k is not None and bf16_live_v is not None and int(bf16_live_k.shape[2]) > 0:
        o_live, lse_live = _batched_bf16_live_attention_lse(
            q, bf16_live_k, bf16_live_v, scale=attn_scale, live_mask=bf16_live_mask
        )
        merged = merge_two_pool_lse(o_pool0, lse_pool0, o_live, lse_live, torch.float32)
        if return_lse:
            return merged, torch.logaddexp(lse_pool0, lse_live)
        return merged.to(q.dtype)

    return (o_pool0, lse_pool0) if return_lse else o_pool0.to(q.dtype)


__all__ = [
    "Gemma4KEqV3BitCodec",
    "concat_keqv_3bit_pools",
    "gemma4_hybrid_kv_memory_summary",
    "gemma4_kv_3bit_parallel_broadcast_decode",
    "merge_two_pool_lse",
    "pack_3bit_planes_u32",
    "quantize_keqv_3bit_u32",
    "reference_gemma4_keqv_parallel_broadcast_attention",
    "solve_beta_lloyd_max_np",
    "unpack_3bit_planes_u32",
]
