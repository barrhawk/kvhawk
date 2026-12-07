"""KVHawk v2.2.8+ Fused Triton 3-Bit `.kvlight v1.0` Unpack & Fast GPU Mount.

Eliminates the eager Python/NumPy 3-bit unpack bottleneck (`1,316.7 ms` at 32K)
by keeping `.kvlight` payloads bit-packed across Host-to-Device (H2D) DMA and
dequantizing `k_packed_3bit` + `v_packed_3bit` directly on GPU into contiguous
`bf16` / `fp16` / `fp32` canonical tensors in a single fused Triton kernel launch.

Strictly `ZERO_TORCH_OK` on import:
  - Never imports `torch` or `triton` at module top level.
  - Lazy-imports `torch` and `triton` only inside GPU / Triton functions.
  - Provides a pure-NumPy CPU fallback matching `KVLightPayload.unpack_to_float()`
    bit-exactly (`max_abs_diff == 0.0` in `fp32`).
"""
from __future__ import annotations

import io
import json
import os
import struct
import time
import zipfile
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib import format as _npy_format

from .spec import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    KVKeyAdapterPackage,
    KVLightHeader,
    KVLightPayload,
    unpack_unit_sphere_3bit,
)

# Lazily populated Triton module globals (kept None until GPU/TRITON_INTERPRET path)
triton: Any = None
tl: Any = None
libdevice: Any = None
_unpack_kvlight_side: Any = None
_kvlight_unpack_3bit_kernel: Any = None
_TRITON_CACHE: dict[str, Any] | None = None


@dataclass
class KVLightMountResult:
    """Result of `mount_kvlight_bytes_fast` including reconstructed KV and stage timings."""

    header: KVLightHeader
    seam_text_utf8: bytes
    canonical_bands: dict[int, tuple[Any, Any]]
    mounted_kv: dict[int, tuple[Any, Any]]
    timings_ms: dict[str, float]
    wire_bytes: int
    backend: str


_KVLIGHT_REQUIRED_NPZ_MEMBERS: tuple[str, ...] = (
    "header_json.npy",
    "seam_text_utf8.npy",
    "k_packed_3bit.npy",
    "v_packed_3bit.npy",
    "k_log_gain_fp16.npy",
    "v_log_gain_fp16.npy",
    "k_mean_offset_fp16.npy",
    "v_mean_offset_fp16.npy",
)


class _MemoryViewReader:
    """Zero-copy seekable read-only stream over a `memoryview` (avoids `io.BytesIO` full copy)."""

    __slots__ = ("_mv", "_pos", "_len")

    def __init__(self, mv: memoryview) -> None:
        self._mv = mv
        self._pos = 0
        self._len = len(mv)

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._len + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self._pos = new_pos
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            out = self._mv[self._pos :].tobytes()
            self._pos = self._len
            return out
        end = min(self._len, self._pos + size)
        out = self._mv[self._pos : end].tobytes()
        self._pos = end
        return out


def _read_npy_view_from_stored_zip_member(
    mv: memoryview,
    info: zipfile.ZipInfo,
) -> np.ndarray | None:
    """Return a zero-copy NumPy view into an uncompressed (`ZIP_STORED`) `.npy` member."""
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    lh_off = int(info.header_offset)
    if lh_off + 30 > len(mv):
        return None
    sig, _, _, _, _, _, _, _, _, fname_len, extra_len = struct.unpack_from("<4sHHHHHIIIHH", mv, lh_off)
    if sig != b"PK\x03\x04":
        return None
    npy_start = lh_off + 30 + int(fname_len) + int(extra_len)
    npy_end = npy_start + int(info.file_size)
    if npy_end > len(mv):
        return None

    # Parse only the small `.npy` header without touching the bulk array payload
    hdr_probe_end = min(npy_end, npy_start + 4096)
    bio = _MemoryViewReader(mv[npy_start:hdr_probe_end])
    version = _npy_format.read_magic(bio)
    if version == (1, 0):
        shape, fortran_order, dtype = _npy_format.read_array_header_1_0(bio)
    elif version == (2, 0):
        shape, fortran_order, dtype = _npy_format.read_array_header_2_0(bio)
    else:
        return None
    if fortran_order or dtype.hasobject or not dtype.isnative:
        return None
    data_start = npy_start + bio.tell()
    count = 1
    for dim in shape:
        count *= int(dim)
    expected_nbytes = count * int(dtype.itemsize)
    if data_start + expected_nbytes > npy_end:
        return None
    return np.frombuffer(mv, dtype=dtype, count=count, offset=data_start).reshape(shape)


def parse_kvlight_packed_buffers(
    raw_bytes: bytes | bytearray | memoryview | KVLightPayload,
) -> KVLightPayload:
    """Parse `.kvlight v1.0` packed wire bytes into a `KVLightPayload` without unpacking 3-bit codes.

    Strictly `ZERO_TORCH_OK`. Uses a zero-copy `memoryview` slice directly into uncompressed
    (`ZIP_STORED`) `np.savez` containers to avoid copying tens of megabytes on CPU before
    PCIe H2D transfer, with automatic fallback to `KVLightPayload.from_bytes()` for compressed
    or non-standard archives.
    """
    if isinstance(raw_bytes, KVLightPayload):
        return raw_bytes
    mv = memoryview(raw_bytes)
    try:
        with zipfile.ZipFile(_MemoryViewReader(mv), mode="r") as zf:
            infos = {name: zf.getinfo(name) for name in _KVLIGHT_REQUIRED_NPZ_MEMBERS}
        views: dict[str, np.ndarray] = {}
        for name, info in infos.items():
            arr = _read_npy_view_from_stored_zip_member(mv, info)
            if arr is None:
                return KVLightPayload.from_bytes(bytes(mv))
            views[name[:-4]] = arr
        header_dict = json.loads(views["header_json"].tobytes().decode("utf-8"))
        header = KVLightHeader.from_dict(header_dict)
        seam = views["seam_text_utf8"].tobytes()
        return KVLightPayload(
            header=header,
            k_packed_3bit=views["k_packed_3bit"],
            v_packed_3bit=views["v_packed_3bit"],
            k_log_gain_fp16=views["k_log_gain_fp16"],
            v_log_gain_fp16=views["v_log_gain_fp16"],
            k_mean_offset_fp16=views["k_mean_offset_fp16"],
            v_mean_offset_fp16=views["v_mean_offset_fp16"],
            seam_text_utf8=seam,
        )
    except Exception:
        return KVLightPayload.from_bytes(bytes(mv))


def _validate_packed_shapes(
    k_packed_shape: tuple[int, ...],
    k_lg_shape: tuple[int, ...],
    k_mu_shape: tuple[int, ...],
    v_packed_shape: tuple[int, ...],
    v_lg_shape: tuple[int, ...],
    v_mu_shape: tuple[int, ...],
    head_dim: int,
) -> tuple[int, int, int, int]:
    """Validate K/V packed `.kvlight` tensor shapes and return `(B_g, S, H_c, P)`."""
    if head_dim <= 0 or head_dim % 8 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 8, got {head_dim}")
    packed_bytes = (head_dim // 8) * 3
    if len(k_packed_shape) != 4:
        raise ValueError(f"k_packed_3bit must be 4D (B_g, S, H_c, {packed_bytes}), got {k_packed_shape}")
    b_g, s_len, h_c, p_bytes = (int(x) for x in k_packed_shape)
    if p_bytes != packed_bytes:
        raise ValueError(f"Expected packed byte dim {packed_bytes} for head_dim={head_dim}, got {p_bytes}")
    exp_packed = (b_g, s_len, h_c, packed_bytes)
    exp_lg = (b_g, s_len, h_c)
    exp_mu = (b_g, h_c, head_dim)
    for name, got, exp in (
        ("v_packed_3bit", tuple(int(x) for x in v_packed_shape), exp_packed),
        ("k_log_gain_fp16", tuple(int(x) for x in k_lg_shape), exp_lg),
        ("v_log_gain_fp16", tuple(int(x) for x in v_lg_shape), exp_lg),
        ("k_mean_offset_fp16", tuple(int(x) for x in k_mu_shape), exp_mu),
        ("v_mean_offset_fp16", tuple(int(x) for x in v_mu_shape), exp_mu),
    ):
        if got != exp:
            raise ValueError(f"{name} shape mismatch: expected {exp}, got {got}")
    return b_g, s_len, h_c, packed_bytes


def unpack_kvlight_3bit_cpu(
    k_packed_3bit: np.ndarray,
    k_log_gain_fp16: np.ndarray,
    k_mean_offset_fp16: np.ndarray,
    v_packed_3bit: np.ndarray,
    v_log_gain_fp16: np.ndarray,
    v_mean_offset_fp16: np.ndarray,
    *,
    head_dim: int = CANONICAL_HEAD_DIM,
    out_dtype: Any = np.float32,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy (`ZERO_TORCH_OK`) `.kvlight` 3-bit unit-sphere unpack reference."""
    _validate_packed_shapes(
        np.asarray(k_packed_3bit).shape,
        np.asarray(k_log_gain_fp16).shape,
        np.asarray(k_mean_offset_fp16).shape,
        np.asarray(v_packed_3bit).shape,
        np.asarray(v_log_gain_fp16).shape,
        np.asarray(v_mean_offset_fp16).shape,
        head_dim,
    )
    k = unpack_unit_sphere_3bit(
        k_packed_3bit,
        k_log_gain_fp16,
        k_mean_offset_fp16,
        head_dim=head_dim,
        eps=eps,
    )
    v = unpack_unit_sphere_3bit(
        v_packed_3bit,
        v_log_gain_fp16,
        v_mean_offset_fp16,
        head_dim=head_dim,
        eps=eps,
    )
    if out_dtype is not None and np.dtype(out_dtype) != np.float32:
        dt = np.dtype(out_dtype)
        k = k.astype(dt)
        v = v.astype(dt)
    return np.ascontiguousarray(k), np.ascontiguousarray(v)


def unpack_kvlight_payload_cpu(
    payload: KVLightPayload,
    *,
    out_dtype: Any = np.float32,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy (`ZERO_TORCH_OK`) unpack of a `KVLightPayload`."""
    return unpack_kvlight_3bit_cpu(
        payload.k_packed_3bit,
        payload.k_log_gain_fp16,
        payload.k_mean_offset_fp16,
        payload.v_packed_3bit,
        payload.v_log_gain_fp16,
        payload.v_mean_offset_fp16,
        head_dim=payload.header.head_dim,
        out_dtype=out_dtype,
        eps=eps,
    )


def _get_triton_kernels() -> dict[str, Any]:
    """Lazily import `triton` and compile/cache `_kvlight_unpack_3bit_kernel`."""
    global _TRITON_CACHE, triton, tl, libdevice, _unpack_kvlight_side, _kvlight_unpack_3bit_kernel
    if _TRITON_CACHE is not None:
        return _TRITON_CACHE

    import triton as _triton
    import triton.language as _tl

    triton = _triton
    tl = _tl
    try:
        from triton.language.extra.cuda import libdevice as _ld
    except ImportError:
        _ld = None
    libdevice = _ld

    @triton.jit
    def _unpack_kvlight_side(
        packed_ptr,
        log_gain_ptr,
        mean_ptr,
        out_ptr,
        b,
        h,
        s_offs,
        s_mask,
        stride_p_b,
        stride_p_s,
        stride_p_h,
        stride_p_p,
        stride_lg_b,
        stride_lg_s,
        stride_lg_h,
        stride_mu_b,
        stride_mu_h,
        stride_mu_d,
        stride_o_b,
        stride_o_s,
        stride_o_h,
        stride_o_d,
        D_C: tl.constexpr,
        G_GROUPS: tl.constexpr,
        G_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_S: tl.constexpr,
        EPS: tl.constexpr,
        USE_LIBDEVICE: tl.constexpr,
    ):
        """Register-resident 3-bit `.kvlight` unit-sphere dequantization for one side (K or V)."""
        g_offs = tl.arange(0, G_PAD)
        g_mask = g_offs < G_GROUPS
        load_mask = s_mask[:, None] & g_mask[None, :]

        p_base = (
            b.to(tl.int64) * stride_p_b
            + s_offs[:, None].to(tl.int64) * stride_p_s
            + h.to(tl.int64) * stride_p_h
            + (g_offs[None, :] * 3).to(tl.int64) * stride_p_p
        )
        b0 = tl.load(packed_ptr + p_base + 0 * stride_p_p, mask=load_mask, other=0).to(tl.uint32)
        b1 = tl.load(packed_ptr + p_base + 1 * stride_p_p, mask=load_mask, other=0).to(tl.uint32)
        b2 = tl.load(packed_ptr + p_base + 2 * stride_p_p, mask=load_mask, other=0).to(tl.uint32)

        packed24 = b0 | (b1 << 8) | (b2 << 16)
        k_shifts = tl.arange(0, 8) * 3
        idx = (packed24[:, :, None] >> k_shifts[None, None, :]) & 0x7
        idx = tl.reshape(idx, (BLOCK_S, D_PAD))

        # Exact 8-centroid N(0, 1) Lloyd-Max codebook in registers (zero global LUT gathers)
        c4 = tl.full((), 0.2450942, tl.float32)
        c5 = tl.full((), 0.7560052, tl.float32)
        c6 = tl.full((), 1.3439093, tl.float32)
        c7 = tl.full((), 2.1519457, tl.float32)
        m = tl.where(idx < 4, 3 - idx, idx - 4)
        mag01 = tl.where(m == 0, c4, c5)
        mag23 = tl.where(m == 2, c6, c7)
        mag = tl.where(m < 2, mag01, mag23)
        q_scaled = tl.where(idx < 4, -mag, mag)

        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D_C
        q_scaled = tl.where(d_mask[None, :], q_scaled, 0.0)

        sq_sum = tl.sum(q_scaled * q_scaled, axis=1)
        q_norm = tl.maximum(tl.sqrt_rn(sq_sum), EPS)
        unit_hat = tl.div_rn(q_scaled, q_norm[:, None])

        lg_off = (
            b.to(tl.int64) * stride_lg_b
            + s_offs.to(tl.int64) * stride_lg_s
            + h.to(tl.int64) * stride_lg_h
        )
        lg = tl.load(log_gain_ptr + lg_off, mask=s_mask, other=0.0).to(tl.float32)
        if USE_LIBDEVICE:
            gain = libdevice.exp(lg)
        else:
            gain = tl.exp(lg)

        mu_off = (
            b.to(tl.int64) * stride_mu_b
            + h.to(tl.int64) * stride_mu_h
            + d_offs.to(tl.int64) * stride_mu_d
        )
        mu = tl.load(mean_ptr + mu_off, mask=d_mask, other=0.0).to(tl.float32)

        out = unit_hat * gain[:, None] + mu[None, :]
        out_cast = out.to(out_ptr.dtype.element_ty)

        o_base = (
            b.to(tl.int64) * stride_o_b
            + s_offs[:, None].to(tl.int64) * stride_o_s
            + h.to(tl.int64) * stride_o_h
            + d_offs[None, :].to(tl.int64) * stride_o_d
        )
        store_mask = s_mask[:, None] & d_mask[None, :]
        tl.store(out_ptr + o_base, out_cast, mask=store_mask)

    @triton.jit
    def _kvlight_unpack_3bit_kernel(
        k_packed_ptr,
        k_log_gain_ptr,
        k_mean_ptr,
        k_out_ptr,
        v_packed_ptr,
        v_log_gain_ptr,
        v_mean_ptr,
        v_out_ptr,
        S,
        H_c,
        stride_kp_b,
        stride_kp_s,
        stride_kp_h,
        stride_kp_p,
        stride_klg_b,
        stride_klg_s,
        stride_klg_h,
        stride_kmu_b,
        stride_kmu_h,
        stride_kmu_d,
        stride_ko_b,
        stride_ko_s,
        stride_ko_h,
        stride_ko_d,
        stride_vp_b,
        stride_vp_s,
        stride_vp_h,
        stride_vp_p,
        stride_vlg_b,
        stride_vlg_s,
        stride_vlg_h,
        stride_vmu_b,
        stride_vmu_h,
        stride_vmu_d,
        stride_vo_b,
        stride_vo_s,
        stride_vo_h,
        stride_vo_d,
        D_C: tl.constexpr,
        G_GROUPS: tl.constexpr,
        G_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_S: tl.constexpr,
        EPS: tl.constexpr,
        USE_LIBDEVICE: tl.constexpr,
    ):
        """Fused single-launch kernel unpacking both K and V `.kvlight` 3-bit payloads."""
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_kv = tl.program_id(2)

        b = pid_bh // H_c
        h = pid_bh % H_c
        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        s_mask = s_offs < S

        if pid_kv == 0:
            _unpack_kvlight_side(
                k_packed_ptr,
                k_log_gain_ptr,
                k_mean_ptr,
                k_out_ptr,
                b,
                h,
                s_offs,
                s_mask,
                stride_kp_b,
                stride_kp_s,
                stride_kp_h,
                stride_kp_p,
                stride_klg_b,
                stride_klg_s,
                stride_klg_h,
                stride_kmu_b,
                stride_kmu_h,
                stride_kmu_d,
                stride_ko_b,
                stride_ko_s,
                stride_ko_h,
                stride_ko_d,
                D_C,
                G_GROUPS,
                G_PAD,
                D_PAD,
                BLOCK_S,
                EPS,
                USE_LIBDEVICE,
            )
        else:
            _unpack_kvlight_side(
                v_packed_ptr,
                v_log_gain_ptr,
                v_mean_ptr,
                v_out_ptr,
                b,
                h,
                s_offs,
                s_mask,
                stride_vp_b,
                stride_vp_s,
                stride_vp_h,
                stride_vp_p,
                stride_vlg_b,
                stride_vlg_s,
                stride_vlg_h,
                stride_vmu_b,
                stride_vmu_h,
                stride_vmu_d,
                stride_vo_b,
                stride_vo_s,
                stride_vo_h,
                stride_vo_d,
                D_C,
                G_GROUPS,
                G_PAD,
                D_PAD,
                BLOCK_S,
                EPS,
                USE_LIBDEVICE,
            )

    _TRITON_CACHE = {
        "unpack_side": _unpack_kvlight_side,
        "kvlight_unpack_3bit": _kvlight_unpack_3bit_kernel,
        "has_libdevice": _ld is not None,
    }
    return _TRITON_CACHE


def _resolve_torch_dtype(torch_mod: Any, out_dtype: Any) -> Any:
    if out_dtype is None:
        return torch_mod.float32
    if isinstance(out_dtype, torch_mod.dtype):
        return out_dtype
    if out_dtype is np.float32 or str(out_dtype) in ("float32", "fp32"):
        return torch_mod.float32
    if out_dtype is np.float16 or str(out_dtype) in ("float16", "fp16", "half"):
        return torch_mod.float16
    if str(out_dtype) in ("bfloat16", "bf16"):
        return torch_mod.bfloat16
    raise ValueError(f"Unsupported out_dtype: {out_dtype!r}")


def _is_cuda_device_arg(device: Any) -> bool:
    if device is None:
        return False
    return str(device).startswith("cuda")


def _all_numpy(*items: Any) -> bool:
    return all(isinstance(x, np.ndarray) for x in items)


def unpack_kvlight_3bit_triton(
    k_packed_3bit: Any,
    k_log_gain_fp16: Any,
    k_mean_offset_fp16: Any,
    v_packed_3bit: Any,
    v_log_gain_fp16: Any,
    v_mean_offset_fp16: Any,
    *,
    head_dim: int = CANONICAL_HEAD_DIM,
    out_dtype: Any = None,
    device: Any = None,
    eps: float = 1e-8,
    block_s: int = 16,
    num_warps: int = 4,
    use_triton: bool = True,
) -> tuple[Any, Any]:
    """Unpack `.kvlight` 3-bit K & V payloads into contiguous `(B_g, S, H_c, D_c)` tensors.

    Runs the single-launch fused Triton kernel (`_kvlight_unpack_3bit_kernel`) when
    running on CUDA or with `TRITON_INTERPRET=1`. Falls back to pure-NumPy
    `unpack_kvlight_3bit_cpu` (preserving `ZERO_TORCH_OK` when inputs are NumPy arrays
    and no GPU/Triton execution is requested).
    """
    is_interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    all_np = _all_numpy(
        k_packed_3bit,
        k_log_gain_fp16,
        k_mean_offset_fp16,
        v_packed_3bit,
        v_log_gain_fp16,
        v_mean_offset_fp16,
    )

    # Strict ZERO_TORCH_OK CPU fast-path: never touch torch/triton when NumPy on CPU
    if all_np and not _is_cuda_device_arg(device) and not (use_triton and is_interpret):
        np_dt = np.float32 if out_dtype is None else out_dtype
        return unpack_kvlight_3bit_cpu(
            k_packed_3bit,
            k_log_gain_fp16,
            k_mean_offset_fp16,
            v_packed_3bit,
            v_log_gain_fp16,
            v_mean_offset_fp16,
            head_dim=head_dim,
            out_dtype=np_dt,
            eps=eps,
        )

    import torch

    b_g, s_len, h_c, _ = _validate_packed_shapes(
        tuple(k_packed_3bit.shape),
        tuple(k_log_gain_fp16.shape),
        tuple(k_mean_offset_fp16.shape),
        tuple(v_packed_3bit.shape),
        tuple(v_log_gain_fp16.shape),
        tuple(v_mean_offset_fp16.shape),
        head_dim,
    )

    if device is not None:
        target_dev = torch.device(device)
    elif isinstance(k_packed_3bit, torch.Tensor):
        target_dev = k_packed_3bit.device
    else:
        target_dev = torch.device("cpu")

    torch_dt = _resolve_torch_dtype(torch, out_dtype)

    if s_len == 0:
        return (
            torch.empty((b_g, 0, h_c, head_dim), dtype=torch_dt, device=target_dev),
            torch.empty((b_g, 0, h_c, head_dim), dtype=torch_dt, device=target_dev),
        )

    should_run_triton = bool(use_triton and (target_dev.type == "cuda" or is_interpret))
    if should_run_triton:
        try:
            kernels = _get_triton_kernels()
        except Exception:
            should_run_triton = False

    if not should_run_triton:
        def _to_np(x: Any) -> np.ndarray:
            return x if isinstance(x, np.ndarray) else x.detach().cpu().numpy()

        k_np, v_np = unpack_kvlight_3bit_cpu(
            _to_np(k_packed_3bit),
            _to_np(k_log_gain_fp16),
            _to_np(k_mean_offset_fp16),
            _to_np(v_packed_3bit),
            _to_np(v_log_gain_fp16),
            _to_np(v_mean_offset_fp16),
            head_dim=head_dim,
            out_dtype=np.float32,
            eps=eps,
        )
        return (
            torch.from_numpy(k_np).to(device=target_dev, dtype=torch_dt).contiguous(),
            torch.from_numpy(v_np).to(device=target_dev, dtype=torch_dt).contiguous(),
        )

    def _to_dev_tensor(x: Any, expected_dtype: Any) -> Any:
        if isinstance(x, np.ndarray):
            arr_c = np.ascontiguousarray(x)
            if not arr_c.flags.writeable:
                arr_c = np.array(arr_c, copy=True, order="C")
            t = torch.from_numpy(arr_c)
        else:
            t = x
        if t.dtype != expected_dtype:
            t = t.to(dtype=expected_dtype)
        if t.device != target_dev:
            t = t.to(device=target_dev)
        return t

    kp_t = _to_dev_tensor(k_packed_3bit, torch.uint8)
    klg_t = _to_dev_tensor(k_log_gain_fp16, torch.float16)
    kmu_t = _to_dev_tensor(k_mean_offset_fp16, torch.float16)
    vp_t = _to_dev_tensor(v_packed_3bit, torch.uint8)
    vlg_t = _to_dev_tensor(v_log_gain_fp16, torch.float16)
    vmu_t = _to_dev_tensor(v_mean_offset_fp16, torch.float16)

    k_out = torch.empty((b_g, s_len, h_c, head_dim), dtype=torch_dt, device=target_dev)
    v_out = torch.empty((b_g, s_len, h_c, head_dim), dtype=torch_dt, device=target_dev)

    g_groups = head_dim // 8
    g_pad = int(triton.next_power_of_2(g_groups))
    d_pad = g_pad * 8
    use_libdevice = bool(target_dev.type == "cuda" and not is_interpret and kernels["has_libdevice"])

    grid = (triton.cdiv(s_len, block_s), b_g * h_c, 2)
    kernels["kvlight_unpack_3bit"][grid](
        kp_t,
        klg_t,
        kmu_t,
        k_out,
        vp_t,
        vlg_t,
        vmu_t,
        v_out,
        s_len,
        h_c,
        kp_t.stride(0),
        kp_t.stride(1),
        kp_t.stride(2),
        kp_t.stride(3),
        klg_t.stride(0),
        klg_t.stride(1),
        klg_t.stride(2),
        kmu_t.stride(0),
        kmu_t.stride(1),
        kmu_t.stride(2),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        k_out.stride(3),
        vp_t.stride(0),
        vp_t.stride(1),
        vp_t.stride(2),
        vp_t.stride(3),
        vlg_t.stride(0),
        vlg_t.stride(1),
        vlg_t.stride(2),
        vmu_t.stride(0),
        vmu_t.stride(1),
        vmu_t.stride(2),
        v_out.stride(0),
        v_out.stride(1),
        v_out.stride(2),
        v_out.stride(3),
        D_C=head_dim,
        G_GROUPS=g_groups,
        G_PAD=g_pad,
        D_PAD=d_pad,
        BLOCK_S=block_s,
        EPS=eps,
        USE_LIBDEVICE=use_libdevice,
        num_warps=num_warps,
    )
    return k_out, v_out


def unpack_kvlight_payload_triton(
    payload: KVLightPayload,
    *,
    out_dtype: Any = None,
    device: Any = None,
    eps: float = 1e-8,
    block_s: int = 16,
    num_warps: int = 4,
    use_triton: bool = True,
) -> tuple[Any, Any]:
    """Unpack a `KVLightPayload` via `unpack_kvlight_3bit_triton`."""
    return unpack_kvlight_3bit_triton(
        payload.k_packed_3bit,
        payload.k_log_gain_fp16,
        payload.k_mean_offset_fp16,
        payload.v_packed_3bit,
        payload.v_log_gain_fp16,
        payload.v_mean_offset_fp16,
        head_dim=payload.header.head_dim,
        out_dtype=out_dtype,
        device=device,
        eps=eps,
        block_s=block_s,
        num_warps=num_warps,
        use_triton=use_triton,
    )


def _resolve_band_keys(payload: KVLightPayload, spoke: Any | None) -> list[int]:
    n_bands = payload.header.num_global_bands
    if spoke is not None and hasattr(spoke, "config") and hasattr(spoke.config, "band_to_write_layer"):
        keys = sorted(int(b) for b in spoke.config.band_to_write_layer.keys())
        if len(keys) == n_bands:
            return keys
    return list(range(n_bands))


def mount_kvlight_bytes_fast(
    raw_bytes: bytes | bytearray | memoryview | KVLightPayload,
    spoke: Any | None = None,
    *,
    device: Any = None,
    out_dtype: Any = None,
    non_blocking: bool = True,
    pin_memory: bool = False,
    block_s: int = 16,
    num_warps: int = 4,
    use_triton: bool = True,
) -> KVLightMountResult:
    """Parse `.kvlight` bytes, H2D-transfer compact 3-bit payload, fuse-unpack on GPU, and project spoke.

    Keeps `.kvlight` bit-packed across PCIe H2D (`~5.3x` less DMA than FP16, `~10.6x` less
    than FP32), runs `_kvlight_unpack_3bit_kernel` in a single fused launch, and invokes
    `spoke.read_from_canonical(canonical_bands)` (or `SpokeFitter.read_band_from_canonical`
    for pure-NumPy `KVKeyAdapterPackage` spokes).
    """
    t_total0 = time.perf_counter()

    t_parse0 = time.perf_counter()
    if isinstance(raw_bytes, KVLightPayload):
        payload = raw_bytes
        wire_bytes = payload.nbytes()
    else:
        wire_bytes = len(raw_bytes)
        payload = parse_kvlight_packed_buffers(raw_bytes)
    parse_ms = (time.perf_counter() - t_parse0) * 1000.0

    is_interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    is_cuda = _is_cuda_device_arg(device)
    needs_torch = (
        is_cuda
        or (bool(use_triton) and is_interpret)
        or (spoke is not None and hasattr(spoke, "read_from_canonical"))
    )

    band_keys = _resolve_band_keys(payload, spoke)

    if not needs_torch:
        t_h2d0 = time.perf_counter()
        h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

        t_unp0 = time.perf_counter()
        np_dt = np.float32 if out_dtype is None else out_dtype
        k_can, v_can = unpack_kvlight_3bit_cpu(
            payload.k_packed_3bit,
            payload.k_log_gain_fp16,
            payload.k_mean_offset_fp16,
            payload.v_packed_3bit,
            payload.v_log_gain_fp16,
            payload.v_mean_offset_fp16,
            head_dim=payload.header.head_dim,
            out_dtype=np_dt,
        )
        unpack_ms = (time.perf_counter() - t_unp0) * 1000.0

        canonical_bands = {b_idx: (k_can[i], v_can[i]) for i, b_idx in enumerate(band_keys)}

        t_spk0 = time.perf_counter()
        if isinstance(spoke, KVKeyAdapterPackage):
            from .fit_spoke import SpokeFitter

            mounted_kv: dict[int, tuple[Any, Any]] = {}
            for band in spoke.bands:
                kb, vb = canonical_bands[int(band.band_idx)]
                mounted_kv[int(band.physical_layer_idx)] = SpokeFitter.read_band_from_canonical(band, kb, vb)
        else:
            mounted_kv = canonical_bands
        spoke_ms = (time.perf_counter() - t_spk0) * 1000.0

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return KVLightMountResult(
            header=payload.header,
            seam_text_utf8=payload.seam_text_utf8,
            canonical_bands=canonical_bands,
            mounted_kv=mounted_kv,
            timings_ms={
                "parse_ms": parse_ms,
                "h2d_ms": h2d_ms,
                "unpack_ms": unpack_ms,
                "spoke_ms": spoke_ms,
                "total_ms": total_ms,
            },
            wire_bytes=wire_bytes,
            backend="numpy_fallback",
        )

    import torch

    target_dev = torch.device(device) if device is not None else torch.device("cpu")
    if out_dtype is None:
        torch_dt = torch.bfloat16 if target_dev.type == "cuda" else torch.float32
    else:
        torch_dt = _resolve_torch_dtype(torch, out_dtype)

    def _h2d(arr: np.ndarray, dtype: Any) -> Any:
        arr_c = np.ascontiguousarray(arr)
        if pin_memory and target_dev.type == "cuda":
            host = torch.empty(arr_c.shape, dtype=dtype, pin_memory=True)
            np.copyto(host.numpy(), arr_c)
            return host.to(device=target_dev, non_blocking=non_blocking)
        if not arr_c.flags.writeable:
            arr_c = np.array(arr_c, copy=True, order="C")
        t = torch.from_numpy(arr_c)
        if t.dtype != dtype:
            t = t.to(dtype=dtype)
        if target_dev.type != "cpu":
            t = t.to(device=target_dev, non_blocking=non_blocking)
        return t

    if target_dev.type == "cuda":
        torch.cuda.synchronize(target_dev)
    t_h2d0 = time.perf_counter()
    kp_dev = _h2d(payload.k_packed_3bit, torch.uint8)
    klg_dev = _h2d(payload.k_log_gain_fp16, torch.float16)
    kmu_dev = _h2d(payload.k_mean_offset_fp16, torch.float16)
    vp_dev = _h2d(payload.v_packed_3bit, torch.uint8)
    vlg_dev = _h2d(payload.v_log_gain_fp16, torch.float16)
    vmu_dev = _h2d(payload.v_mean_offset_fp16, torch.float16)
    if target_dev.type == "cuda":
        torch.cuda.synchronize(target_dev)
    h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

    if target_dev.type == "cuda":
        torch.cuda.synchronize(target_dev)
    t_unp0 = time.perf_counter()
    k_can, v_can = unpack_kvlight_3bit_triton(
        kp_dev,
        klg_dev,
        kmu_dev,
        vp_dev,
        vlg_dev,
        vmu_dev,
        head_dim=payload.header.head_dim,
        out_dtype=torch_dt,
        device=target_dev,
        block_s=block_s,
        num_warps=num_warps,
        use_triton=use_triton,
    )
    if target_dev.type == "cuda":
        torch.cuda.synchronize(target_dev)
    unpack_ms = (time.perf_counter() - t_unp0) * 1000.0

    canonical_bands = {b_idx: (k_can[i], v_can[i]) for i, b_idx in enumerate(band_keys)}

    t_spk0 = time.perf_counter()
    if spoke is not None and hasattr(spoke, "read_from_canonical"):
        with torch.inference_mode():
            mounted_kv = spoke.read_from_canonical(canonical_bands)
    elif isinstance(spoke, KVKeyAdapterPackage):
        from .fit_spoke import SpokeFitter

        k_cpu = k_can.detach().float().cpu().numpy()
        v_cpu = v_can.detach().float().cpu().numpy()
        mounted_kv = {}
        for band in spoke.bands:
            idx = band_keys.index(int(band.band_idx))
            k_hat, v_hat = SpokeFitter.read_band_from_canonical(band, k_cpu[idx], v_cpu[idx])
            mounted_kv[int(band.physical_layer_idx)] = (
                torch.from_numpy(k_hat).to(device=target_dev, dtype=torch_dt),
                torch.from_numpy(v_hat).to(device=target_dev, dtype=torch_dt),
            )
    else:
        mounted_kv = canonical_bands
    if target_dev.type == "cuda":
        torch.cuda.synchronize(target_dev)
    spoke_ms = (time.perf_counter() - t_spk0) * 1000.0

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    if use_triton and target_dev.type == "cuda":
        backend = "triton_cuda"
    elif use_triton and is_interpret:
        backend = "triton_interpret"
    else:
        backend = "numpy_fallback"

    return KVLightMountResult(
        header=payload.header,
        seam_text_utf8=payload.seam_text_utf8,
        canonical_bands=canonical_bands,
        mounted_kv=mounted_kv,
        timings_ms={
            "parse_ms": parse_ms,
            "h2d_ms": h2d_ms,
            "unpack_ms": unpack_ms,
            "spoke_ms": spoke_ms,
            "total_ms": total_ms,
        },
        wire_bytes=wire_bytes,
        backend=backend,
    )


__all__ = [
    "CANONICAL_HEAD_DIM",
    "CANONICAL_NUM_HEADS",
    "KVLightMountResult",
    "mount_kvlight_bytes_fast",
    "parse_kvlight_packed_buffers",
    "unpack_kvlight_3bit_cpu",
    "unpack_kvlight_3bit_triton",
    "unpack_kvlight_payload_cpu",
    "unpack_kvlight_payload_triton",
]
