#!/usr/bin/env python3
"""Two-Pointer Zero-Copy `.kvlayer` Swap Split-K Decode Attention (MoDA clean extraction).

Implements a single unified online-softmax `(m_i, l_i, acc)` Triton Split-K decode path
across TWO disjoint KV memory pools with ZERO `torch.cat` and ZERO copying between pools:

  - **Pool 0 (read-only pre-repacked paged slab):**
      `.kvimage` + `.kvlayer` packed 3-bit TurboQuant KV buffers (`idx_p`, `qjl_p`, `k_norm`,
      `r_norm`, and optional `v_idx`, `v_norm`). Supports BOTH:
        * standard `K != V` (`D=256, G=4` like Gemma 4 E2B; or `D=64/128/512`)
        * single-buffer `K == V` (`D=512, G=8` like Gemma 4 26B-A4B — zero duplicate V buffer,
          reuses unpacked K register tile & `k_norm` with zero extra HBM V loads).
  - **Pool 1 (mutable active causal tail):**
      Either a mutable packed 3-bit TurboQuant slab (`PackedKVSlab`) OR a mutable dense
      BF16/FP32 causal tail (`DenseKVTail`) of length `T_active`.
  - **O(1) Zero-Copy Swap API (`TwoPointerKVCacheHandle.swap_pool0_slab`):**
      Swaps Pool 0 slab pointers in `< 0.1 ms` host time while leaving Pool 1 tensors
      completely untouched (`data_ptr()` unchanged, zero invalidation, instant O(1) rollback).

Architectural invariant:
  Kronecker-FWHT and Fused-RoPE stay strictly at one-shot page-in (`fused_rope_paging.py`).
  They are NEVER executed inside the decode softmax loop.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from . import gemma4_turboquant_paging_pt as TQ
except ImportError:
    import gemma4_turboquant_paging_pt as TQ


# ---------------------------------------------------------------------------
# 1. Packed / Dense Pool Descriptors & O(1) Swap Handle
# ---------------------------------------------------------------------------
def _packed_cols(dim: int, bits: int) -> int:
    if bits == 2:
        return dim // 4
    if bits == 3:
        return (dim // 8) * 3
    raise ValueError(f"Unsupported TurboQuant bit width: {bits} (expected 2 or 3)")


class PackedKVSlab:
    """Contiguous packed 3-bit TurboQuant KV slab (read-only `.kvlayer` Pool 0 or mutable Pool 1).

    Supports both `K != V` (`v_idx`/`v_norm` present) and single-buffer `K == V` (`v_idx=None`,
    `v_norm=None`, zero V buffer allocation).
    """

    def __init__(
        self,
        k_idx: torch.Tensor,
        k_qjl: torch.Tensor,
        k_norm: torch.Tensor,
        r_norm: torch.Tensor,
        *,
        v_idx: torch.Tensor | None = None,
        v_norm: torch.Tensor | None = None,
        seq_len: int | None = None,
        k_mse_bits: int = 2,
        v_mse_bits: int | None = None,
        head_dim: int | None = None,
        k_eq_v: bool = False,
        slab_id: str = "",
        read_only: bool = True,
    ) -> None:
        if k_idx.ndim != 4 or k_idx.shape[0] != 1:
            raise ValueError(f"k_idx must have shape (1, H_kv, cap, cols), got {tuple(k_idx.shape)}")
        if k_idx.dtype != torch.uint8:
            raise ValueError(f"k_idx must have dtype uint8, got {k_idx.dtype}")
        if k_qjl.ndim != 4 or k_qjl.shape[0] != 1:
            raise ValueError(f"k_qjl must have shape (1, H_kv, cap, q_cols), got {tuple(k_qjl.shape)}")
        if k_qjl.dtype != torch.uint8:
            raise ValueError(f"k_qjl must have dtype uint8, got {k_qjl.dtype}")
        if k_idx.stride(-1) != 1 or k_qjl.stride(-1) != 1:
            raise ValueError("Packed slabs require stride(-1) == 1 along last dim")
        if k_qjl.device != k_idx.device or k_norm.device != k_idx.device or r_norm.device != k_idx.device:
            raise ValueError("All PackedKVSlab key tensors must reside on the same device")

        self.k_idx = k_idx
        self.k_qjl = k_qjl
        self.k_norm = k_norm
        self.r_norm = r_norm
        self.k_eq_v = bool(k_eq_v)
        self.k_mse_bits = int(k_mse_bits)
        self.v_mse_bits = int(k_mse_bits if self.k_eq_v else (v_mse_bits if v_mse_bits is not None else 3))

        inferred_d = int(k_qjl.shape[-1]) * 8
        self.head_dim = int(head_dim) if head_dim is not None else inferred_d
        if self.head_dim != inferred_d:
            raise ValueError(f"head_dim={self.head_dim} mismatches k_qjl cols*8={inferred_d}")
        if self.head_dim not in (64, 128, 256, 512):
            raise ValueError(f"Unsupported head_dim={self.head_dim}")

        expected_k_cols = _packed_cols(self.head_dim, self.k_mse_bits)
        if int(k_idx.shape[-1]) != expected_k_cols:
            raise ValueError(f"k_idx last dim {k_idx.shape[-1]} != expected {expected_k_cols}")

        self.h_kv = int(k_idx.shape[1])
        self.capacity = int(k_idx.shape[2])
        self.seq_len = self.capacity if seq_len is None else int(seq_len)
        if not (0 <= self.seq_len <= self.capacity):
            raise ValueError(f"seq_len={self.seq_len} out of bounds for capacity={self.capacity}")

        if int(k_qjl.shape[1]) != self.h_kv or int(k_qjl.shape[2]) < self.seq_len:
            raise ValueError(f"k_qjl shape {tuple(k_qjl.shape)} incompatible with k_idx {tuple(k_idx.shape)}")
        for nm_name, nm_t in (("k_norm", k_norm), ("r_norm", r_norm)):
            if nm_t.ndim != 4 or nm_t.shape[0] != 1 or int(nm_t.shape[1]) != self.h_kv or int(nm_t.shape[2]) < self.seq_len or int(nm_t.shape[3]) != 1:
                raise ValueError(
                    f"{nm_name} must have shape (1, {self.h_kv}, >={self.seq_len}, 1), got {tuple(nm_t.shape)}"
                )
            if nm_t.stride(-1) != 1:
                raise ValueError(f"{nm_name} must have stride(-1) == 1")

        if self.k_eq_v:
            if v_idx is not None or v_norm is not None:
                raise ValueError("Single-buffer k_eq_v=True slab must have v_idx=None and v_norm=None")
            self.v_idx = None
            self.v_norm = None
        else:
            if v_idx is None or v_norm is None:
                raise ValueError("k_eq_v=False slab requires v_idx and v_norm")
            if v_idx.ndim != 4 or v_idx.shape[0] != 1 or v_idx.dtype != torch.uint8:
                raise ValueError(f"v_idx must be 4D uint8 (1, H_kv, cap, cols), got {tuple(v_idx.shape)} {v_idx.dtype}")
            if v_idx.device != k_idx.device or v_norm.device != k_idx.device:
                raise ValueError("v_idx and v_norm must reside on the same device as k_idx")
            if v_idx.stride(-1) != 1:
                raise ValueError("v_idx must have stride(-1) == 1")
            expected_v_cols = _packed_cols(self.head_dim, self.v_mse_bits)
            if int(v_idx.shape[-1]) != expected_v_cols:
                raise ValueError(f"v_idx last dim {v_idx.shape[-1]} != expected {expected_v_cols}")
            if int(v_idx.shape[1]) != self.h_kv or int(v_idx.shape[2]) < self.seq_len:
                raise ValueError("v_idx shape incompatible with k_idx")
            if (
                v_norm.ndim != 4
                or v_norm.shape[0] != 1
                or int(v_norm.shape[1]) != self.h_kv
                or int(v_norm.shape[2]) < self.seq_len
                or int(v_norm.shape[3]) != 1
            ):
                raise ValueError(
                    f"v_norm must have shape (1, {self.h_kv}, >={self.seq_len}, 1), got {tuple(v_norm.shape)}"
                )
            if v_norm.stride(-1) != 1:
                raise ValueError("v_norm must have stride(-1) == 1")
            self.v_idx = v_idx
            self.v_norm = v_norm

        self.slab_id = str(slab_id)
        self.read_only = bool(read_only)

    @property
    def device(self) -> torch.device:
        return self.k_idx.device

    @classmethod
    def from_packed_dicts(
        cls,
        k_pkg: dict[str, torch.Tensor],
        v_pkg: dict[str, torch.Tensor] | None,
        codec: TQ.TurboQuantCodec,
        *,
        k_eq_v: bool = False,
        seq_len: int | None = None,
        slab_id: str = "",
        read_only: bool = True,
    ) -> "PackedKVSlab":
        return cls(
            k_idx=k_pkg["idx_p"],
            k_qjl=k_pkg["qjl_p"],
            k_norm=k_pkg["k_norm"],
            r_norm=k_pkg["r_norm"],
            v_idx=None if k_eq_v else (v_pkg["idx_p"] if v_pkg is not None else None),
            v_norm=None if k_eq_v else (v_pkg["v_norm"] if v_pkg is not None else None),
            seq_len=seq_len,
            k_mse_bits=int(codec.k_mse_bits),
            v_mse_bits=int(codec.k_mse_bits if k_eq_v else codec.v_mse_bits),
            head_dim=int(codec.dim),
            k_eq_v=k_eq_v,
            slab_id=slab_id,
            read_only=read_only,
        )

    @classmethod
    def from_layer_dict(
        cls,
        layer_tensors: dict[str, torch.Tensor],
        codec: TQ.TurboQuantCodec,
        *,
        k_eq_v: bool = False,
        seq_len: int | None = None,
        slab_id: str = "",
        read_only: bool = True,
    ) -> "PackedKVSlab":
        """Zero-copy wrap a flat `.kvlayer` / `fused_rope_paging.py` tensor dict (`k_idx`, `k_qjl`, ...)."""
        return cls(
            k_idx=layer_tensors["k_idx"],
            k_qjl=layer_tensors["k_qjl"],
            k_norm=layer_tensors["k_norm"],
            r_norm=layer_tensors["r_norm"],
            v_idx=None if k_eq_v else layer_tensors.get("v_idx"),
            v_norm=None if k_eq_v else layer_tensors.get("v_norm"),
            seq_len=seq_len,
            k_mse_bits=int(codec.k_mse_bits),
            v_mse_bits=int(codec.k_mse_bits if k_eq_v else codec.v_mse_bits),
            head_dim=int(codec.dim),
            k_eq_v=k_eq_v,
            slab_id=slab_id,
            read_only=read_only,
        )

    @classmethod
    def from_dense(
        cls,
        k: torch.Tensor,
        v: torch.Tensor | None,
        codec: TQ.TurboQuantCodec,
        *,
        k_eq_v: bool = False,
        capacity: int | None = None,
        slab_id: str = "",
        read_only: bool = True,
    ) -> "PackedKVSlab":
        """One-shot quantize dense `(1, H_kv, N, D)` KV tensors at page-in (never inside decode loop)."""
        n = int(k.shape[2])
        h_kv = int(k.shape[1])
        cap = max(n, int(capacity) if capacity is not None else n)
        if n == 0:
            return cls.allocate(
                h_kv=h_kv,
                codec=codec,
                capacity=cap,
                k_eq_v=k_eq_v,
                device=k.device,
                slab_id=slab_id,
                read_only=read_only,
            )

        kp = codec.quantize_keys(k)
        vp = None if k_eq_v else codec.quantize_values(v if v is not None else k)
        if cap == n:
            return cls.from_packed_dicts(
                kp, vp, codec, k_eq_v=k_eq_v, seq_len=n, slab_id=slab_id, read_only=read_only
            )

        slab = cls.allocate(
            h_kv=h_kv,
            codec=codec,
            capacity=cap,
            k_eq_v=k_eq_v,
            device=k.device,
            slab_id=slab_id,
            read_only=False,
        )
        slab.append_packed(kp, vp)
        slab.read_only = bool(read_only)
        return slab

    @classmethod
    def allocate(
        cls,
        h_kv: int,
        codec: TQ.TurboQuantCodec,
        capacity: int,
        *,
        k_eq_v: bool = False,
        device: torch.device | None = None,
        slab_id: str = "",
        read_only: bool = False,
    ) -> "PackedKVSlab":
        dev = device if device is not None else codec.device
        hd = int(codec.dim)
        cap = max(0, int(capacity))
        k_cols = _packed_cols(hd, int(codec.k_mse_bits))
        q_cols = hd // 8
        k_idx = torch.empty((1, h_kv, cap, k_cols), dtype=torch.uint8, device=dev)
        k_qjl = torch.empty((1, h_kv, cap, q_cols), dtype=torch.uint8, device=dev)
        k_norm = torch.empty((1, h_kv, cap, 1), dtype=torch.float16, device=dev)
        r_norm = torch.empty((1, h_kv, cap, 1), dtype=torch.float16, device=dev)
        if k_eq_v:
            v_idx = None
            v_norm = None
        else:
            v_cols = _packed_cols(hd, int(codec.v_mse_bits))
            v_idx = torch.empty((1, h_kv, cap, v_cols), dtype=torch.uint8, device=dev)
            v_norm = torch.empty((1, h_kv, cap, 1), dtype=torch.float16, device=dev)
        return cls(
            k_idx=k_idx,
            k_qjl=k_qjl,
            k_norm=k_norm,
            r_norm=r_norm,
            v_idx=v_idx,
            v_norm=v_norm,
            seq_len=0,
            k_mse_bits=int(codec.k_mse_bits),
            v_mse_bits=int(codec.k_mse_bits if k_eq_v else codec.v_mse_bits),
            head_dim=hd,
            k_eq_v=k_eq_v,
            slab_id=slab_id,
            read_only=read_only,
        )

    def append_packed(
        self,
        k_pkg: dict[str, torch.Tensor],
        v_pkg: dict[str, torch.Tensor] | None = None,
    ) -> None:
        if self.read_only:
            raise RuntimeError("Cannot mutate a read-only PackedKVSlab")
        c = int(k_pkg["idx_p"].shape[2])
        if c == 0:
            return
        end = self.seq_len + c
        if end > self.capacity:
            raise ValueError(f"PackedKVSlab capacity exceeded: need {end}, capacity {self.capacity}")
        pos = self.seq_len
        self.k_idx[:, :, pos:end, :].copy_(k_pkg["idx_p"])
        self.k_qjl[:, :, pos:end, :].copy_(k_pkg["qjl_p"])
        self.k_norm[:, :, pos:end, :].copy_(k_pkg["k_norm"])
        self.r_norm[:, :, pos:end, :].copy_(k_pkg["r_norm"])
        if not self.k_eq_v:
            if v_pkg is None or self.v_idx is None or self.v_norm is None:
                raise ValueError("v_pkg required when k_eq_v=False")
            self.v_idx[:, :, pos:end, :].copy_(v_pkg["idx_p"])
            self.v_norm[:, :, pos:end, :].copy_(v_pkg["v_norm"])
        self.seq_len = end

    def append_dense(
        self,
        k: torch.Tensor,
        v: torch.Tensor | None,
        codec: TQ.TurboQuantCodec,
    ) -> None:
        if self.read_only:
            raise RuntimeError("Cannot mutate a read-only PackedKVSlab")
        if int(k.shape[2]) == 0:
            return
        kp = codec.quantize_keys(k)
        vp = None if self.k_eq_v else codec.quantize_values(v if v is not None else k)
        self.append_packed(kp, vp)

    def truncate(self, new_seq_len: int) -> int:
        """O(1) cursor truncation of a mutable PackedKVSlab (`data_ptr()` unchanged, zero FLOPs)."""
        if self.read_only:
            raise RuntimeError("Cannot truncate a read-only PackedKVSlab")
        n = int(new_seq_len)
        if not (0 <= n <= self.seq_len):
            raise ValueError(f"Cannot truncate PackedKVSlab from {self.seq_len} to {n}")
        self.seq_len = n
        return self.seq_len

    def k_pkg_view(self) -> dict[str, torch.Tensor]:
        n = self.seq_len
        return {
            "idx_p": self.k_idx[:, :, :n, :],
            "qjl_p": self.k_qjl[:, :, :n, :],
            "k_norm": self.k_norm[:, :, :n, :],
            "r_norm": self.r_norm[:, :, :n, :],
        }

    def v_pkg_view(self) -> dict[str, torch.Tensor] | None:
        if self.k_eq_v or self.v_idx is None or self.v_norm is None:
            return None
        n = self.seq_len
        return {
            "idx_p": self.v_idx[:, :, :n, :],
            "v_norm": self.v_norm[:, :, :n, :],
        }

    def data_ptrs(self) -> dict[str, int]:
        ptrs = {
            "k_idx": int(self.k_idx.data_ptr()),
            "k_qjl": int(self.k_qjl.data_ptr()),
            "k_norm": int(self.k_norm.data_ptr()),
            "r_norm": int(self.r_norm.data_ptr()),
        }
        if not self.k_eq_v and self.v_idx is not None and self.v_norm is not None:
            ptrs["v_idx"] = int(self.v_idx.data_ptr())
            ptrs["v_norm"] = int(self.v_norm.data_ptr())
        return ptrs


class DenseKVTail:
    """Mutable BF16/FP32 active causal tail for Pool 1 (zero quantization needed on active tail)."""

    def __init__(
        self,
        k: torch.Tensor,
        v: torch.Tensor | None = None,
        *,
        seq_len: int | None = None,
        k_eq_v: bool = False,
    ) -> None:
        if k.ndim != 4 or k.shape[0] != 1:
            raise ValueError(f"DenseKVTail k must have shape (1, H_kv, cap, D), got {tuple(k.shape)}")
        if k.stride(-1) != 1:
            raise ValueError("DenseKVTail requires stride(-1) == 1")
        if k.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"Unsupported DenseKVTail dtype: {k.dtype}")

        self.k = k
        self.k_eq_v = bool(k_eq_v)
        self.h_kv = int(k.shape[1])
        self.capacity = int(k.shape[2])
        self.head_dim = int(k.shape[3])
        self.seq_len = self.capacity if seq_len is None else int(seq_len)
        if not (0 <= self.seq_len <= self.capacity):
            raise ValueError(f"seq_len={self.seq_len} out of bounds for capacity={self.capacity}")

        if self.k_eq_v:
            if v is not None:
                raise ValueError("Single-buffer k_eq_v=True DenseKVTail must have v=None")
            self.v = None
        else:
            if v is None:
                raise ValueError("k_eq_v=False DenseKVTail requires v tensor")
            if v.shape != k.shape or v.dtype != k.dtype or v.device != k.device:
                raise ValueError("DenseKVTail v must match k shape, dtype, and device")
            if v.stride(-1) != 1:
                raise ValueError("DenseKVTail v requires stride(-1) == 1")
            self.v = v

    @property
    def device(self) -> torch.device:
        return self.k.device

    @property
    def dtype(self) -> torch.dtype:
        return self.k.dtype

    @classmethod
    def allocate(
        cls,
        h_kv: int,
        head_dim: int,
        capacity: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        k_eq_v: bool = False,
    ) -> "DenseKVTail":
        dev = device if device is not None else torch.device("cpu")
        cap = max(0, int(capacity))
        k = torch.empty((1, h_kv, cap, head_dim), dtype=dtype, device=dev)
        v = None if k_eq_v else torch.empty((1, h_kv, cap, head_dim), dtype=dtype, device=dev)
        return cls(k=k, v=v, seq_len=0, k_eq_v=k_eq_v)

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor | None = None) -> None:
        c = int(k_new.shape[2])
        if c == 0:
            return
        end = self.seq_len + c
        if end > self.capacity:
            raise ValueError(f"DenseKVTail capacity exceeded: need {end}, capacity {self.capacity}")
        pos = self.seq_len
        self.k[:, :, pos:end, :].copy_(k_new.to(dtype=self.k.dtype))
        if not self.k_eq_v:
            if v_new is None or self.v is None:
                raise ValueError("v_new required when k_eq_v=False")
            self.v[:, :, pos:end, :].copy_(v_new.to(dtype=self.v.dtype))
        self.seq_len = end

    def truncate(self, new_seq_len: int) -> int:
        """O(1) cursor truncation of DenseKVTail (`data_ptr()` unchanged, zero FLOPs)."""
        n = int(new_seq_len)
        if not (0 <= n <= self.seq_len):
            raise ValueError(f"Cannot truncate DenseKVTail from {self.seq_len} to {n}")
        self.seq_len = n
        return self.seq_len

    def k_view(self) -> torch.Tensor:
        return self.k[:, :, : self.seq_len, :]

    def v_view(self) -> torch.Tensor | None:
        if self.k_eq_v or self.v is None:
            return None
        return self.v[:, :, : self.seq_len, :]

    def data_ptrs(self) -> dict[str, int]:
        ptrs = {"k": int(self.k.data_ptr())}
        if not self.k_eq_v and self.v is not None:
            ptrs["v"] = int(self.v.data_ptr())
        return ptrs


@dataclass
class TwoPointerKVCacheHandle:
    """Two-pointer KV cache handle pairing a swappable Pool 0 `.kvlayer` slab with a persistent Pool 1 tail."""

    pool0: PackedKVSlab
    pool1: PackedKVSlab | DenseKVTail
    codec: TQ.TurboQuantCodec
    swap_count: int = 0

    def __post_init__(self) -> None:
        self._validate_pair(self.pool0, self.pool1)

    @property
    def k_eq_v(self) -> bool:
        return bool(self.pool0.k_eq_v)

    @property
    def head_dim(self) -> int:
        return int(self.pool0.head_dim)

    @property
    def h_kv(self) -> int:
        return int(self.pool0.h_kv)

    @property
    def total_len(self) -> int:
        return int(self.pool0.seq_len) + int(self.pool1.seq_len)

    def _validate_pair(self, p0: PackedKVSlab, p1: PackedKVSlab | DenseKVTail) -> None:
        if not isinstance(p0, PackedKVSlab):
            raise TypeError(f"Pool 0 must be PackedKVSlab, got {type(p0).__name__}")
        if not isinstance(p1, (PackedKVSlab, DenseKVTail)):
            raise TypeError(f"Pool 1 must be PackedKVSlab or DenseKVTail, got {type(p1).__name__}")
        if p0.head_dim != int(self.codec.dim) or p1.head_dim != int(self.codec.dim):
            raise ValueError(
                f"head_dim mismatch: pool0={p0.head_dim}, pool1={p1.head_dim}, codec={self.codec.dim}"
            )
        if p0.h_kv != p1.h_kv:
            raise ValueError(f"h_kv mismatch: pool0={p0.h_kv}, pool1={p1.h_kv}")
        if p0.k_eq_v != p1.k_eq_v:
            raise ValueError(f"k_eq_v mismatch: pool0={p0.k_eq_v}, pool1={p1.k_eq_v}")
        if p0.device != p1.device:
            raise ValueError(f"device mismatch: pool0={p0.device}, pool1={p1.device}")
        if p0.k_mse_bits != int(self.codec.k_mse_bits):
            raise ValueError(
                f"k_mse_bits mismatch: pool0={p0.k_mse_bits}, codec={self.codec.k_mse_bits}"
            )
        if not p0.k_eq_v and p0.v_mse_bits != int(self.codec.v_mse_bits):
            raise ValueError(
                f"v_mse_bits mismatch: pool0={p0.v_mse_bits}, codec={self.codec.v_mse_bits}"
            )
        if isinstance(p1, PackedKVSlab):
            if p0.k_mse_bits != p1.k_mse_bits or p0.v_mse_bits != p1.v_mse_bits:
                raise ValueError(
                    f"Packed bit-width mismatch: pool0=({p0.k_mse_bits},{p0.v_mse_bits}), "
                    f"pool1=({p1.k_mse_bits},{p1.v_mse_bits})"
                )

    def swap_pool0_slab(self, new_pool0: PackedKVSlab) -> PackedKVSlab:
        """O(1) zero-copy pointer swap of Pool 0 read-only `.kvlayer` slab.

        Leaves `self.pool1` completely untouched (`data_ptr()` unchanged, zero invalidation).
        Returns the previous Pool 0 slab for O(1) rollback.
        """
        self._validate_pair(new_pool0, self.pool1)
        old_pool0 = self.pool0
        self.pool0 = new_pool0
        self.swap_count += 1
        return old_pool0

    def pool0_data_ptrs(self) -> dict[str, int]:
        return self.pool0.data_ptrs()

    def pool1_data_ptrs(self) -> dict[str, int]:
        return self.pool1.data_ptrs()

    def append_pool1_dense(self, k_new: torch.Tensor, v_new: torch.Tensor | None = None) -> None:
        """Append dense `(1, H_kv, C, D)` KV tokens to mutable Pool 1 (Pool 0 stays 100% untouched)."""
        if isinstance(self.pool1, PackedKVSlab):
            self.pool1.append_dense(k_new, None if self.k_eq_v else v_new, self.codec)
        else:
            self.pool1.append(k_new, None if self.k_eq_v else v_new)

    def truncate_pool1(self, new_pool1_seq_len: int) -> int:
        """O(1) zero-FLOP Pool 1 cursor truncation leaving Pool 0 `data_ptr()` 100% untouched."""
        return self.pool1.truncate(int(new_pool1_seq_len))

    def truncate_total(self, new_total_len: int) -> int:
        """O(1) zero-FLOP truncation to `new_total_len` (`>= pool0.seq_len`) by slicing Pool 1 only."""
        new_p1 = int(new_total_len) - int(self.pool0.seq_len)
        if new_p1 < 0:
            raise ValueError(
                f"Cannot truncate total_len={new_total_len} below read-only pool0.seq_len={self.pool0.seq_len}"
            )
        return self.truncate_pool1(new_p1)

    def decode_attention(
        self,
        q: torch.Tensor,
        scale: float,
        *,
        use_bf16_dot: bool | None = None,
        num_splits_override: int | None = None,
        block_n: int = 64,
        chunk_k_bias: torch.Tensor | None = None,
        chunk_v_bias: torch.Tensor | None = None,
        token_chunk_ids: torch.Tensor | None = None,
        untouched_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run unified two-pointer Split-K decode attention across `(pool0, pool1)`.

        Optionally applies zero-copy ReasoningPIC per-chunk mean-shift biases
        (`chunk_k_bias = 0.5 * delta_K_mean`, `chunk_v_bias = 1.0 * delta_V_mean`)
        to untouched Pool 0 tokens without mutating 3-bit pages in HBM.
        """
        return twoptr_decode_attention_triton(
            q=q,
            pool0=self.pool0,
            pool1=self.pool1,
            codec=self.codec,
            scale=scale,
            use_bf16_dot=use_bf16_dot,
            num_splits_override=num_splits_override,
            block_n=block_n,
            chunk_k_bias=chunk_k_bias,
            chunk_v_bias=chunk_v_bias,
            token_chunk_ids=token_chunk_ids,
            untouched_mask=untouched_mask,
        )

    def verify_attention(
        self,
        q: torch.Tensor,
        scale: float,
        *,
        causal_from_end: bool = True,
        use_bf16_dot: bool | None = None,
        kv_block: int = 1024,
        q_block: int = 64,
        num_splits_override: int | None = None,
        block_n: int = 64,
    ) -> torch.Tensor:
        """Run causal batched verify (`C = 1..K+1`) attention across `(pool0, pool1)` with zero Pool 0 copy."""
        return twoptr_causal_attention_triton(
            q=q,
            pool0=self.pool0,
            pool1=self.pool1,
            codec=self.codec,
            scale=scale,
            causal_from_end=causal_from_end,
            use_bf16_dot=use_bf16_dot,
            kv_block=kv_block,
            q_block=q_block,
            num_splits_override=num_splits_override,
            block_n=block_n,
        )


# ---------------------------------------------------------------------------
# 2. Branchless Register Centroid & MMA Helpers (Triton 3.x)
# ---------------------------------------------------------------------------
@triton.jit
def _lut2(idx, c0, c1, c2, c3):
    v01 = tl.where(idx == 0, c0, c1)
    v23 = tl.where(idx == 2, c2, c3)
    return tl.where(idx < 2, v01, v23)


@triton.jit
def _lut3(idx, c0, c1, c2, c3, c4, c5, c6, c7):
    v01 = tl.where(idx == 0, c0, c1)
    v23 = tl.where(idx == 2, c2, c3)
    v45 = tl.where(idx == 4, c4, c5)
    v67 = tl.where(idx == 6, c6, c7)
    v03 = tl.where(idx < 2, v01, v23)
    v47 = tl.where(idx < 6, v45, v67)
    return tl.where(idx < 4, v03, v47)


@triton.jit
def _dot_acc(a, b, acc, USE_BF16_DOT: tl.constexpr):
    if USE_BF16_DOT:
        return tl.dot(a, b, acc=acc, out_dtype=tl.float32)
    return tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)


@triton.jit
def _v_lane_accum(
    p_v_mm,
    acc,
    alpha,
    packed_v,
    lane_idx: tl.constexpr,
    vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
    V_BITS: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    if V_BITS == 2:
        vals = _lut2((packed_v >> (lane_idx * 2)) & 3, vc0, vc1, vc2, vc3)
    else:
        vals = _lut3((packed_v >> (lane_idx * 3)) & 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
    if USE_BF16_DOT:
        v_mm = vals.to(tl.bfloat16)
    else:
        v_mm = vals
    return _dot_acc(p_v_mm, v_mm, acc * alpha[:, None], USE_BF16_DOT)


@triton.jit
def _tq_packed_tile_step(
    qr_planes_ptr,
    qj_planes_ptr,
    qr_base,
    qj_base,
    qjs,
    k_idx_ptr,
    k_qjl_ptr,
    k_norm_ptr,
    r_norm_ptr,
    v_idx_ptr,
    v_norm_ptr,
    ki_base,
    kq_base,
    kn_base,
    rn_base,
    vi_base,
    vn_base,
    k_offs,
    k_mask,
    h_mask,
    gk_offs,
    gk_mask,
    gq_offs,
    gq_mask,
    gv_offs,
    gv_mask,
    stride_qr_lane,
    stride_qj_lane,
    stride_ki_t,
    stride_kq_t,
    stride_kn_t,
    stride_rn_t,
    stride_vi_t,
    stride_vn_t,
    scale,
    qjl_const,
    kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
    vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
    m_i,
    l_i,
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_BITS: tl.constexpr,
    V_BITS: tl.constexpr,
    K_EQ_V: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Process one packed TurboQuant KV tile `[ks : ks + BLOCK_N)` updating `(m_i, l_i, acc0..acc7)`."""
    dot_mse = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
    if K_BITS == 2:
        kp = tl.load(
            k_idx_ptr + ki_base + k_offs[:, None] * stride_ki_t + gk_offs[None, :].to(tl.int64),
            mask=k_mask[:, None] & gk_mask[None, :],
            other=0,
        ).to(tl.int32)
        for s in tl.static_range(4):
            qr_s = tl.load(
                qr_planes_ptr + qr_base + s * stride_qr_lane + gk_offs[None, :].to(tl.int64),
                mask=h_mask[:, None] & gk_mask[None, :],
                other=0.0,
            )
            ys = _lut2((kp >> (2 * s)) & 3, kc0, kc1, kc2, kc3)
            ys_mm = ys.to(tl.bfloat16) if USE_BF16_DOT else ys
            dot_mse = _dot_acc(qr_s, tl.trans(ys_mm), dot_mse, USE_BF16_DOT)
    else:
        base3k = gk_offs.to(tl.int64) * 3
        k_row = k_idx_ptr + ki_base + k_offs[:, None] * stride_ki_t
        kb0 = tl.load(k_row + base3k[None, :], mask=k_mask[:, None] & gk_mask[None, :], other=0).to(tl.int32)
        kb1 = tl.load(k_row + (base3k + 1)[None, :], mask=k_mask[:, None] & gk_mask[None, :], other=0).to(tl.int32)
        kb2 = tl.load(k_row + (base3k + 2)[None, :], mask=k_mask[:, None] & gk_mask[None, :], other=0).to(tl.int32)
        kp = kb0 | (kb1 << 8) | (kb2 << 16)
        for s in tl.static_range(8):
            qr_s = tl.load(
                qr_planes_ptr + qr_base + s * stride_qr_lane + gk_offs[None, :].to(tl.int64),
                mask=h_mask[:, None] & gk_mask[None, :],
                other=0.0,
            )
            ys = _lut3((kp >> (3 * s)) & 7, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
            ys_mm = ys.to(tl.bfloat16) if USE_BF16_DOT else ys
            dot_mse = _dot_acc(qr_s, tl.trans(ys_mm), dot_mse, USE_BF16_DOT)

    bq = tl.load(
        k_qjl_ptr + kq_base + k_offs[:, None] * stride_kq_t + gq_offs[None, :].to(tl.int64),
        mask=k_mask[:, None] & gq_mask[None, :],
        other=0,
    ).to(tl.int32)
    dot_bits = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(8):
        qj_s = tl.load(
            qj_planes_ptr + qj_base + s * stride_qj_lane + gq_offs[None, :].to(tl.int64),
            mask=h_mask[:, None] & gq_mask[None, :],
            other=0.0,
        )
        bs = (bq >> s) & 1
        bs_mm = bs.to(tl.bfloat16) if USE_BF16_DOT else bs.to(tl.float32)
        dot_bits = _dot_acc(qj_s, tl.trans(bs_mm), dot_bits, USE_BF16_DOT)
    dot_qjl = 2.0 * dot_bits - qjs[:, None]

    kn = tl.load(k_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
    rn = tl.load(r_norm_ptr + rn_base + k_offs * stride_rn_t, mask=k_mask, other=0.0).to(tl.float32)
    if K_EQ_V:
        vn = kn
    else:
        vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)

    scores = (dot_mse + dot_qjl * (qjl_const * rn[None, :])) * kn[None, :] * scale
    valid = h_mask[:, None] & k_mask[None, :]
    scores = tl.where(valid, scores, -float("inf"))

    blk_max = tl.max(scores, axis=1)
    m_new = tl.maximum(m_i, blk_max)
    m_safe = tl.where(m_new > -1e30, m_new, 0.0)
    alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
    p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
    l_new = l_i * alpha + tl.sum(p, axis=1)

    p_v = p * vn[None, :]
    p_v_mm = p_v.to(tl.bfloat16) if USE_BF16_DOT else p_v

    if K_EQ_V:
        # Single-buffer K == V: ZERO extra HBM V loads — reuse `kp` directly in registers!
        vp = kp
    elif V_BITS == 2:
        vp = tl.load(
            v_idx_ptr + vi_base + k_offs[:, None] * stride_vi_t + gv_offs[None, :].to(tl.int64),
            mask=k_mask[:, None] & gv_mask[None, :],
            other=0,
        ).to(tl.int32)
    else:
        base3v = gv_offs.to(tl.int64) * 3
        v_row = v_idx_ptr + vi_base + k_offs[:, None] * stride_vi_t
        vb0 = tl.load(v_row + base3v[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
        vb1 = tl.load(v_row + (base3v + 1)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
        vb2 = tl.load(v_row + (base3v + 2)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
        vp = vb0 | (vb1 << 8) | (vb2 << 16)

    acc0 = _v_lane_accum(p_v_mm, acc0, alpha, vp, 0, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
    acc1 = _v_lane_accum(p_v_mm, acc1, alpha, vp, 1, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
    acc2 = _v_lane_accum(p_v_mm, acc2, alpha, vp, 2, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
    acc3 = _v_lane_accum(p_v_mm, acc3, alpha, vp, 3, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
    if V_BITS == 3:
        acc4 = _v_lane_accum(p_v_mm, acc4, alpha, vp, 4, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        acc5 = _v_lane_accum(p_v_mm, acc5, alpha, vp, 5, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        acc6 = _v_lane_accum(p_v_mm, acc6, alpha, vp, 6, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        acc7 = _v_lane_accum(p_v_mm, acc7, alpha, vp, 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)

    return m_new, l_new, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


# ---------------------------------------------------------------------------
# 3. Kernel A: Two-Pointer Packed Pool 0 + Packed Pool 1 Split-K Decode
# ---------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=(
        "N_paged",
        "N_active",
        "split_size",
        "num_splits",
        "p0_stride_ki_h", "p0_stride_kq_h", "p0_stride_kn_h", "p0_stride_rn_h", "p0_stride_vi_h", "p0_stride_vn_h",
        "p1_stride_ki_h", "p1_stride_kq_h", "p1_stride_kn_h", "p1_stride_rn_h", "p1_stride_vi_h", "p1_stride_vn_h",
        "stride_pm_hkv", "stride_pm_rep",
        "stride_pa_hkv", "stride_pa_rep",
    )
)
def _twoptr_tq_decode_splitk_kernel(
    qr_planes_ptr,
    qj_planes_ptr,
    qj_sum_ptr,
    # Pool 0 (read-only paged slab)
    p0_k_idx_ptr, p0_k_qjl_ptr, p0_k_norm_ptr, p0_r_norm_ptr, p0_v_idx_ptr, p0_v_norm_ptr,
    # Pool 1 (mutable active tail, packed 3-bit)
    p1_k_idx_ptr, p1_k_qjl_ptr, p1_k_norm_ptr, p1_r_norm_ptr, p1_v_idx_ptr, p1_v_norm_ptr,
    # Split-K partial outputs
    part_m_ptr, part_l_ptr, part_acc_ptr,
    N_paged, N_active, split_size, n_rep, num_hg, num_splits,
    scale, qjl_const,
    stride_qr_hkv, stride_qr_rep, stride_qr_lane,
    stride_qj_hkv, stride_qj_rep, stride_qj_lane,
    stride_qs_hkv, stride_qs_rep,
    p0_stride_ki_h, p0_stride_ki_t,
    p0_stride_kq_h, p0_stride_kq_t,
    p0_stride_kn_h, p0_stride_kn_t,
    p0_stride_rn_h, p0_stride_rn_t,
    p0_stride_vi_h, p0_stride_vi_t,
    p0_stride_vn_h, p0_stride_vn_t,
    p1_stride_ki_h, p1_stride_ki_t,
    p1_stride_kq_h, p1_stride_kq_t,
    p1_stride_kn_h, p1_stride_kn_t,
    p1_stride_rn_h, p1_stride_rn_t,
    p1_stride_vi_h, p1_stride_vi_t,
    p1_stride_vn_h, p1_stride_vn_t,
    stride_pm_hkv, stride_pm_rep,
    stride_pa_hkv, stride_pa_rep, stride_pa_sp, stride_pa_lane,
    kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
    vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_BITS: tl.constexpr,
    V_BITS: tl.constexpr,
    K_EQ_V: tl.constexpr,
    G_K: tl.constexpr,
    G_K_PAD: tl.constexpr,
    G_Q: tl.constexpr,
    G_Q_PAD: tl.constexpr,
    G_V: tl.constexpr,
    G_V_PAD: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    pid_hg = tl.program_id(0)
    split_id = tl.program_id(1)
    h_kv = pid_hg // num_hg
    hg = pid_hg % num_hg

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < n_rep

    n_total = N_paged + N_active
    split_start = split_id * split_size
    split_end = tl.minimum(n_total, split_start + split_size)

    qr_base = h_kv.to(tl.int64) * stride_qr_hkv + h_offs[:, None].to(tl.int64) * stride_qr_rep
    qj_base = h_kv.to(tl.int64) * stride_qj_hkv + h_offs[:, None].to(tl.int64) * stride_qj_rep
    qjs = tl.load(
        qj_sum_ptr + h_kv.to(tl.int64) * stride_qs_hkv + h_offs.to(tl.int64) * stride_qs_rep,
        mask=h_mask,
        other=0.0,
    ).to(tl.float32)

    gk_offs = tl.arange(0, G_K_PAD)
    gk_mask = gk_offs < G_K
    gq_offs = tl.arange(0, G_Q_PAD)
    gq_mask = gq_offs < G_Q
    gv_offs = tl.arange(0, G_V_PAD)
    gv_mask = gv_offs < G_V

    # Single unified online-softmax state carried seamlessly across Pool 0 -> Pool 1
    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0
    acc5 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0
    acc6 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0
    acc7 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0

    # --- Sub-loop 0: Pool 0 (pre-repacked read-only paged slab) ---
    p0_start = split_start
    p0_end = tl.minimum(split_end, N_paged)
    if p0_start < p0_end:
        p0_ki_base = h_kv.to(tl.int64) * p0_stride_ki_h
        p0_kq_base = h_kv.to(tl.int64) * p0_stride_kq_h
        p0_kn_base = h_kv.to(tl.int64) * p0_stride_kn_h
        p0_rn_base = h_kv.to(tl.int64) * p0_stride_rn_h
        p0_vi_base = h_kv.to(tl.int64) * p0_stride_vi_h
        p0_vn_base = h_kv.to(tl.int64) * p0_stride_vn_h
        for ks in range(p0_start, p0_end, BLOCK_N):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < p0_end
            m_i, l_i, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _tq_packed_tile_step(
                qr_planes_ptr, qj_planes_ptr, qr_base, qj_base, qjs,
                p0_k_idx_ptr, p0_k_qjl_ptr, p0_k_norm_ptr, p0_r_norm_ptr, p0_v_idx_ptr, p0_v_norm_ptr,
                p0_ki_base, p0_kq_base, p0_kn_base, p0_rn_base, p0_vi_base, p0_vn_base,
                k_offs, k_mask, h_mask,
                gk_offs, gk_mask, gq_offs, gq_mask, gv_offs, gv_mask,
                stride_qr_lane, stride_qj_lane,
                p0_stride_ki_t, p0_stride_kq_t, p0_stride_kn_t, p0_stride_rn_t, p0_stride_vi_t, p0_stride_vn_t,
                scale, qjl_const,
                kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
                vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
                m_i, l_i, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N,
                K_BITS=K_BITS, V_BITS=V_BITS, K_EQ_V=K_EQ_V, USE_BF16_DOT=USE_BF16_DOT,
            )

    # --- Sub-loop 1: Pool 1 (mutable active causal tail, packed) ---
    p1_start = tl.maximum(split_start, N_paged) - N_paged
    p1_end = tl.maximum(split_end, N_paged) - N_paged
    if p1_start < p1_end:
        p1_ki_base = h_kv.to(tl.int64) * p1_stride_ki_h
        p1_kq_base = h_kv.to(tl.int64) * p1_stride_kq_h
        p1_kn_base = h_kv.to(tl.int64) * p1_stride_kn_h
        p1_rn_base = h_kv.to(tl.int64) * p1_stride_rn_h
        p1_vi_base = h_kv.to(tl.int64) * p1_stride_vi_h
        p1_vn_base = h_kv.to(tl.int64) * p1_stride_vn_h
        for ks in range(p1_start, p1_end, BLOCK_N):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < p1_end
            m_i, l_i, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _tq_packed_tile_step(
                qr_planes_ptr, qj_planes_ptr, qr_base, qj_base, qjs,
                p1_k_idx_ptr, p1_k_qjl_ptr, p1_k_norm_ptr, p1_r_norm_ptr, p1_v_idx_ptr, p1_v_norm_ptr,
                p1_ki_base, p1_kq_base, p1_kn_base, p1_rn_base, p1_vi_base, p1_vn_base,
                k_offs, k_mask, h_mask,
                gk_offs, gk_mask, gq_offs, gq_mask, gv_offs, gv_mask,
                stride_qr_lane, stride_qj_lane,
                p1_stride_ki_t, p1_stride_kq_t, p1_stride_kn_t, p1_stride_rn_t, p1_stride_vi_t, p1_stride_vn_t,
                scale, qjl_const,
                kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
                vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
                m_i, l_i, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N,
                K_BITS=K_BITS, V_BITS=V_BITS, K_EQ_V=K_EQ_V, USE_BF16_DOT=USE_BF16_DOT,
            )

    pm_ptrs = part_m_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
    pl_ptrs = part_l_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
    tl.store(pm_ptrs, m_i, mask=h_mask)
    tl.store(pl_ptrs, l_i, mask=h_mask)

    pa_base = (
        h_kv.to(tl.int64) * stride_pa_hkv
        + h_offs[:, None].to(tl.int64) * stride_pa_rep
        + split_id.to(tl.int64) * stride_pa_sp
    )
    pa_cols = gv_offs[None, :].to(tl.int64)
    pa_mask = h_mask[:, None] & gv_mask[None, :]
    tl.store(part_acc_ptr + pa_base + 0 * stride_pa_lane + pa_cols, acc0, mask=pa_mask)
    tl.store(part_acc_ptr + pa_base + 1 * stride_pa_lane + pa_cols, acc1, mask=pa_mask)
    tl.store(part_acc_ptr + pa_base + 2 * stride_pa_lane + pa_cols, acc2, mask=pa_mask)
    tl.store(part_acc_ptr + pa_base + 3 * stride_pa_lane + pa_cols, acc3, mask=pa_mask)
    if V_BITS == 3:
        tl.store(part_acc_ptr + pa_base + 4 * stride_pa_lane + pa_cols, acc4, mask=pa_mask)
        tl.store(part_acc_ptr + pa_base + 5 * stride_pa_lane + pa_cols, acc5, mask=pa_mask)
        tl.store(part_acc_ptr + pa_base + 6 * stride_pa_lane + pa_cols, acc6, mask=pa_mask)
        tl.store(part_acc_ptr + pa_base + 7 * stride_pa_lane + pa_cols, acc7, mask=pa_mask)


# ---------------------------------------------------------------------------
# 4. Kernel B: Two-Pointer Packed Pool 0 + Dense BF16/FP32 Pool 1 Split-K Decode
# ---------------------------------------------------------------------------
@triton.jit
def _dense_v_block_accum(
    p_mm,
    acc,
    alpha,
    v_ptr,
    v_base,
    k_offs,
    k_mask,
    stride_v_t,
    d_offs,
    USE_BF16_DOT: tl.constexpr,
):
    v_tile = tl.load(
        v_ptr + v_base + k_offs[:, None] * stride_v_t + d_offs[None, :].to(tl.int64),
        mask=k_mask[:, None],
        other=0.0,
    )
    if USE_BF16_DOT:
        v_mm = v_tile.to(tl.bfloat16)
    else:
        v_mm = v_tile.to(tl.float32)
    return _dot_acc(p_mm, v_mm, acc * alpha[:, None], USE_BF16_DOT)


@triton.jit(
    do_not_specialize=(
        "N_active",
        "split_size_p1",
        "split_offset",
        "p1_stride_k_h", "p1_stride_v_h",
        "stride_pm_hkv", "stride_pm_rep",
        "stride_pad_hkv", "stride_pad_rep",
    )
)
def _twoptr_dense_decode_splitk_kernel(
    q_raw_ptr,
    # Pool 1 (dense BF16/FP32 causal tail)
    p1_k_ptr, p1_v_ptr,
    # Unified Split-K partial outputs: writes into [split_offset .. split_offset + num_splits_p1)
    part_m_ptr, part_l_ptr, part_acc_dense_ptr,
    N_active, split_size_p1, split_offset,
    n_rep, num_hg,
    scale,
    stride_qraw_hkv, stride_qraw_rep,
    p1_stride_k_h, p1_stride_k_t,
    p1_stride_v_h, p1_stride_v_t,
    stride_pm_hkv, stride_pm_rep,
    stride_pad_hkv, stride_pad_rep, stride_pad_sp,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_D_BLOCKS: tl.constexpr,
    K_EQ_V: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Split-K decode kernel for dense BF16/FP32 Pool 1 tail, tiled along HEAD_DIM in BLOCK_D chunks.

    Writes `(part_m, part_l)` directly at `split_offset + p1_sp` into the shared Split-K reduction
    buffers used by `_twoptr_hybrid_splitk_merge_kernel` (zero `torch.cat`, zero FWHT in decode loop).
    """
    pid_hg = tl.program_id(0)
    p1_sp = tl.program_id(1)
    h_kv = pid_hg // num_hg
    hg = pid_hg % num_hg

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < n_rep

    p1_start = p1_sp * split_size_p1
    p1_end = tl.minimum(N_active, p1_start + split_size_p1)

    d_blk_offs = tl.arange(0, BLOCK_D)
    q_raw_base = h_kv.to(tl.int64) * stride_qraw_hkv + h_offs[:, None].to(tl.int64) * stride_qraw_rep

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_d0 = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
    acc_d1 = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32) if NUM_D_BLOCKS >= 2 else 0
    acc_d2 = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32) if NUM_D_BLOCKS >= 4 else 0
    acc_d3 = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32) if NUM_D_BLOCKS >= 4 else 0

    if p1_start < p1_end:
        p1_k_base = h_kv.to(tl.int64) * p1_stride_k_h
        p1_v_base = h_kv.to(tl.int64) * p1_stride_v_h
        for ks in range(p1_start, p1_end, BLOCK_N):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < p1_end

            scores = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
            for db in tl.static_range(NUM_D_BLOCKS):
                d_cur = db * BLOCK_D + d_blk_offs
                q_sl = tl.load(
                    q_raw_ptr + q_raw_base + d_cur[None, :].to(tl.int64),
                    mask=h_mask[:, None],
                    other=0.0,
                )
                k_sl = tl.load(
                    p1_k_ptr + p1_k_base + k_offs[:, None] * p1_stride_k_t + d_cur[None, :].to(tl.int64),
                    mask=k_mask[:, None],
                    other=0.0,
                )
                if USE_BF16_DOT:
                    q_mm = q_sl.to(tl.bfloat16)
                    k_mm = k_sl.to(tl.bfloat16)
                else:
                    q_mm = q_sl.to(tl.float32)
                    k_mm = k_sl.to(tl.float32)
                scores = _dot_acc(q_mm, tl.trans(k_mm), scores, USE_BF16_DOT)

            scores = scores * scale
            valid = h_mask[:, None] & k_mask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if USE_BF16_DOT:
                p_mm = p.to(tl.bfloat16)
            else:
                p_mm = p

            # Note: when K_EQ_V=True, host aliases p1_v_ptr=pool1.k (zero duplicate V buffer in HBM).
            # Loading via p1_v_ptr avoids extending live ranges of all NUM_D_BLOCKS K tiles across
            # softmax, cutting SM89 shared memory at D=512 from 90-100 KiB down to <=35 KiB!
            acc_d0 = _dense_v_block_accum(
                p_mm, acc_d0, alpha, p1_v_ptr, p1_v_base, k_offs, k_mask, p1_stride_v_t,
                0 * BLOCK_D + d_blk_offs, USE_BF16_DOT,
            )
            if NUM_D_BLOCKS >= 2:
                acc_d1 = _dense_v_block_accum(
                    p_mm, acc_d1, alpha, p1_v_ptr, p1_v_base, k_offs, k_mask, p1_stride_v_t,
                    1 * BLOCK_D + d_blk_offs, USE_BF16_DOT,
                )
            if NUM_D_BLOCKS >= 4:
                acc_d2 = _dense_v_block_accum(
                    p_mm, acc_d2, alpha, p1_v_ptr, p1_v_base, k_offs, k_mask, p1_stride_v_t,
                    2 * BLOCK_D + d_blk_offs, USE_BF16_DOT,
                )
                acc_d3 = _dense_v_block_accum(
                    p_mm, acc_d3, alpha, p1_v_ptr, p1_v_base, k_offs, k_mask, p1_stride_v_t,
                    3 * BLOCK_D + d_blk_offs, USE_BF16_DOT,
                )
            m_i = m_new

    sp_global = split_offset + p1_sp
    pm_ptrs = part_m_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + sp_global
    pl_ptrs = part_l_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + sp_global
    tl.store(pm_ptrs, m_i, mask=h_mask)
    tl.store(pl_ptrs, l_i, mask=h_mask)

    pad_base = (
        h_kv.to(tl.int64) * stride_pad_hkv
        + h_offs[:, None].to(tl.int64) * stride_pad_rep
        + p1_sp.to(tl.int64) * stride_pad_sp
    )
    tl.store(part_acc_dense_ptr + pad_base + (0 * BLOCK_D + d_blk_offs)[None, :].to(tl.int64), acc_d0, mask=h_mask[:, None])
    if NUM_D_BLOCKS >= 2:
        tl.store(part_acc_dense_ptr + pad_base + (1 * BLOCK_D + d_blk_offs)[None, :].to(tl.int64), acc_d1, mask=h_mask[:, None])
    if NUM_D_BLOCKS >= 4:
        tl.store(part_acc_dense_ptr + pad_base + (2 * BLOCK_D + d_blk_offs)[None, :].to(tl.int64), acc_d2, mask=h_mask[:, None])
        tl.store(part_acc_dense_ptr + pad_base + (3 * BLOCK_D + d_blk_offs)[None, :].to(tl.int64), acc_d3, mask=h_mask[:, None])


# ---------------------------------------------------------------------------
# 5. Triton Split-K Merge Kernels (Packed-Only & Hybrid Packed+Dense)
# ---------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=(
        "num_splits",
        "stride_pm_hkv", "stride_pm_rep",
        "stride_pa_hkv", "stride_pa_rep", "stride_pa_sp",
        "stride_o_hkv", "stride_o_rep",
    )
)
def _twoptr_splitk_merge_kernel(
    part_m_ptr,      # (H_kv, n_rep, num_splits)
    part_l_ptr,      # (H_kv, n_rep, num_splits)
    part_acc_ptr,    # (H_kv, n_rep, num_splits, D) contiguous along last dim
    out_ptr,         # (H_kv, n_rep, D)
    n_rep,
    num_splits,
    stride_pm_hkv, stride_pm_rep,
    stride_pa_hkv, stride_pa_rep, stride_pa_sp,
    stride_o_hkv, stride_o_rep,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    h_kv = pid // n_rep
    rep = pid % n_rep

    pm_base = h_kv.to(tl.int64) * stride_pm_hkv + rep.to(tl.int64) * stride_pm_rep
    pa_base = h_kv.to(tl.int64) * stride_pa_hkv + rep.to(tl.int64) * stride_pa_rep
    o_base = h_kv.to(tl.int64) * stride_o_hkv + rep.to(tl.int64) * stride_o_rep

    m_max = -1e38
    for s0 in range(0, num_splits, BLOCK_S):
        s_offs = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_offs < num_splits
        pm = tl.load(part_m_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=-1e38).to(tl.float32)
        pl = tl.load(part_l_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=0.0).to(tl.float32)
        valid = s_mask & (pl > 0.0)
        m_max = tl.maximum(m_max, tl.max(tl.where(valid, pm, -1e38), axis=0))

    m_safe = tl.where(m_max > -1e30, m_max, 0.0)

    l_tot = 0.0
    for s0 in range(0, num_splits, BLOCK_S):
        s_offs = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_offs < num_splits
        pm = tl.load(part_m_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=-1e38).to(tl.float32)
        pl = tl.load(part_l_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=0.0).to(tl.float32)
        valid = s_mask & (pl > 0.0)
        w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
        l_tot += tl.sum(pl * w, axis=0)

    l_denom = tl.maximum(l_tot, 1e-12)

    for d0 in range(0, HEAD_DIM, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for s0 in range(0, num_splits, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            s_mask = s_offs < num_splits
            pm = tl.load(part_m_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=-1e38).to(tl.float32)
            pl = tl.load(part_l_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=0.0).to(tl.float32)
            valid = s_mask & (pl > 0.0)
            w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
            pa = tl.load(
                part_acc_ptr + pa_base + s_offs[:, None].to(tl.int64) * stride_pa_sp + d_offs[None, :].to(tl.int64),
                mask=s_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(pa * w[:, None], axis=0)
        tl.store(out_ptr + o_base + d_offs.to(tl.int64), acc / l_denom, mask=d_mask)


@triton.jit(
    do_not_specialize=(
        "num_splits_p0",
        "num_splits_p1",
        "stride_pm_hkv", "stride_pm_rep",
        "stride_par_hkv", "stride_par_rep", "stride_par_sp",
        "stride_pad_hkv", "stride_pad_rep", "stride_pad_sp",
        "stride_or_hkv", "stride_or_rep",
        "stride_od_hkv", "stride_od_rep",
    )
)
def _twoptr_hybrid_splitk_merge_kernel(
    part_m_ptr,          # (H_kv, n_rep, total_splits)
    part_l_ptr,          # (H_kv, n_rep, total_splits)
    part_acc_rot_ptr,    # (H_kv, n_rep, max(1, num_splits_p0), D)
    part_acc_dense_ptr,  # (H_kv, n_rep, max(1, num_splits_p1), D)
    out_rot_ptr,         # (H_kv, n_rep, D)
    out_dense_ptr,       # (H_kv, n_rep, D)
    n_rep,
    num_splits_p0,
    num_splits_p1,
    stride_pm_hkv, stride_pm_rep,
    stride_par_hkv, stride_par_rep, stride_par_sp,
    stride_pad_hkv, stride_pad_rep, stride_pad_sp,
    stride_or_hkv, stride_or_rep,
    stride_od_hkv, stride_od_rep,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    h_kv = pid // n_rep
    rep = pid % n_rep
    total_splits = num_splits_p0 + num_splits_p1

    pm_base = h_kv.to(tl.int64) * stride_pm_hkv + rep.to(tl.int64) * stride_pm_rep
    par_base = h_kv.to(tl.int64) * stride_par_hkv + rep.to(tl.int64) * stride_par_rep
    pad_base = h_kv.to(tl.int64) * stride_pad_hkv + rep.to(tl.int64) * stride_pad_rep
    or_base = h_kv.to(tl.int64) * stride_or_hkv + rep.to(tl.int64) * stride_or_rep
    od_base = h_kv.to(tl.int64) * stride_od_hkv + rep.to(tl.int64) * stride_od_rep

    # Pass 1: single unified global max across BOTH Pool 0 and Pool 1 splits
    m_max = -1e38
    for s0 in range(0, total_splits, BLOCK_S):
        s_offs = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_offs < total_splits
        pm = tl.load(part_m_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=-1e38).to(tl.float32)
        pl = tl.load(part_l_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=0.0).to(tl.float32)
        valid = s_mask & (pl > 0.0)
        m_max = tl.maximum(m_max, tl.max(tl.where(valid, pm, -1e38), axis=0))

    m_safe = tl.where(m_max > -1e30, m_max, 0.0)

    # Pass 2: single unified global softmax normalizer across BOTH pools
    l_tot = 0.0
    for s0 in range(0, total_splits, BLOCK_S):
        s_offs = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_offs < total_splits
        pm = tl.load(part_m_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=-1e38).to(tl.float32)
        pl = tl.load(part_l_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=0.0).to(tl.float32)
        valid = s_mask & (pl > 0.0)
        w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
        l_tot += tl.sum(pl * w, axis=0)

    l_denom = tl.maximum(l_tot, 1e-12)

    # Pass 3: reduce Pool 0 (rotated) and Pool 1 (dense) under the exact same denominator `l_denom`
    for d0 in range(0, HEAD_DIM, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM

        acc_r = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if num_splits_p0 > 0:
            for s0 in range(0, num_splits_p0, BLOCK_S):
                s_offs = s0 + tl.arange(0, BLOCK_S)
                s_mask = s_offs < num_splits_p0
                pm = tl.load(part_m_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=-1e38).to(tl.float32)
                pl = tl.load(part_l_ptr + pm_base + s_offs.to(tl.int64), mask=s_mask, other=0.0).to(tl.float32)
                valid = s_mask & (pl > 0.0)
                w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
                pa = tl.load(
                    part_acc_rot_ptr + par_base + s_offs[:, None].to(tl.int64) * stride_par_sp + d_offs[None, :].to(tl.int64),
                    mask=s_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_r += tl.sum(pa * w[:, None], axis=0)
        tl.store(out_rot_ptr + or_base + d_offs.to(tl.int64), acc_r / l_denom, mask=d_mask)

        acc_d = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if num_splits_p1 > 0:
            for s0 in range(0, num_splits_p1, BLOCK_S):
                s1_offs = s0 + tl.arange(0, BLOCK_S)
                s1_mask = s1_offs < num_splits_p1
                sg_offs = num_splits_p0 + s1_offs
                pm = tl.load(part_m_ptr + pm_base + sg_offs.to(tl.int64), mask=s1_mask, other=-1e38).to(tl.float32)
                pl = tl.load(part_l_ptr + pm_base + sg_offs.to(tl.int64), mask=s1_mask, other=0.0).to(tl.float32)
                valid = s1_mask & (pl > 0.0)
                w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
                pa = tl.load(
                    part_acc_dense_ptr + pad_base + s1_offs[:, None].to(tl.int64) * stride_pad_sp + d_offs[None, :].to(tl.int64),
                    mask=s1_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_d += tl.sum(pa * w[:, None], axis=0)
        tl.store(out_dense_ptr + od_base + d_offs.to(tl.int64), acc_d / l_denom, mask=d_mask)


# ---------------------------------------------------------------------------
# 6. Host Dispatcher (`twoptr_decode_attention_triton`) & Exact Reference
# ---------------------------------------------------------------------------
def _centroid_tuple8(t: torch.Tensor) -> tuple[float, ...]:
    vals = [float(x) for x in t.detach().cpu().tolist()]
    while len(vals) < 8:
        vals.append(0.0)
    return tuple(vals[:8])


def _resolve_use_bf16_dot(q: torch.Tensor, use_bf16_dot: bool | None) -> bool:
    if use_bf16_dot is not None:
        return bool(use_bf16_dot)
    if os.environ.get("TRITON_INTERPRET", "0") == "1" or not q.is_cuda:
        return False
    return q.dtype in (torch.bfloat16, torch.float16)


def _auto_num_splits(n_tokens: int) -> int:
    if n_tokens <= 0:
        return 0
    if n_tokens <= 1024:
        return max(1, triton.cdiv(n_tokens, 256))
    return min(256, max(1, triton.cdiv(n_tokens, 512)))


@torch.no_grad()
def twoptr_decode_attention_triton(
    q: torch.Tensor,                      # (1, H_q, 1, D)
    pool0: PackedKVSlab,
    pool1: PackedKVSlab | DenseKVTail,
    codec: TQ.TurboQuantCodec,
    scale: float,
    *,
    use_bf16_dot: bool | None = None,
    num_splits_override: int | None = None,
    block_n: int = 64,
    chunk_k_bias: torch.Tensor | None = None,
    chunk_v_bias: torch.Tensor | None = None,
    token_chunk_ids: torch.Tensor | None = None,
    untouched_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused two-pointer Split-K decode attention across Pool 0 (`.kvlayer`) + Pool 1 (active tail).

    Zero `torch.cat`, zero copies between pools, and zero FWHT/RoPE inside the decode softmax loop.
    Supports both `K != V` and single-buffer `K == V`, and both packed or dense BF16/FP32 Pool 1.
    When `chunk_k_bias` and `chunk_v_bias` are supplied (ReasoningPIC `KVH-116` Step 3), exploits
    attention linearity to add scalar per-chunk logit offsets `dot(q, chunk_k_bias[m]) * scale`
    and epilogue untouched softmax mass `m_mass[m] * chunk_v_bias[m]` with ZERO HBM page writes.
    """
    if chunk_k_bias is not None or chunk_v_bias is not None:
        return twoptr_decode_attention_with_chunk_bias(
            q=q,
            pool0=pool0,
            pool1=pool1,
            codec=codec,
            scale=scale,
            chunk_k_bias=chunk_k_bias,
            chunk_v_bias=chunk_v_bias,
            token_chunk_ids=token_chunk_ids,
            untouched_mask=untouched_mask,
            use_bf16_dot=use_bf16_dot,
        )
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[2] != 1:
        raise ValueError(f"Expected decode query q of shape (1, H_q, 1, D), got {tuple(q.shape)}")
    try:
        from .triton_turboquant_attn import _tq_unpack_kv_tile_kernel
    except ImportError:
        from triton_turboquant_attn import _tq_unpack_kv_tile_kernel
    _, H_q, _, D = q.shape
    if D not in (64, 128, 256, 512):
        raise ValueError(f"Unsupported HEAD_DIM={D}")
    if pool0.head_dim != D or pool1.head_dim != D or int(codec.dim) != D:
        raise ValueError("HEAD_DIM mismatch across q, pool0, pool1, and codec")
    if pool0.h_kv != pool1.h_kv:
        raise ValueError(f"H_kv mismatch: pool0={pool0.h_kv}, pool1={pool1.h_kv}")
    if pool0.k_eq_v != pool1.k_eq_v:
        raise ValueError(f"k_eq_v mismatch: pool0={pool0.k_eq_v}, pool1={pool1.k_eq_v}")
    if q.device != pool0.device or pool0.device != pool1.device:
        raise ValueError(f"device mismatch: q={q.device}, pool0={pool0.device}, pool1={pool1.device}")
    if pool0.k_mse_bits != int(codec.k_mse_bits):
        raise ValueError(f"k_mse_bits mismatch: pool0={pool0.k_mse_bits}, codec={codec.k_mse_bits}")
    if not pool0.k_eq_v and pool0.v_mse_bits != int(codec.v_mse_bits):
        raise ValueError(f"v_mse_bits mismatch: pool0={pool0.v_mse_bits}, codec={codec.v_mse_bits}")
    if isinstance(pool1, PackedKVSlab):
        if pool0.k_mse_bits != pool1.k_mse_bits or pool0.v_mse_bits != pool1.v_mse_bits:
            raise ValueError(
                f"Packed bit-width mismatch: pool0=({pool0.k_mse_bits},{pool0.v_mse_bits}), "
                f"pool1=({pool1.k_mse_bits},{pool1.v_mse_bits})"
            )

    H_kv = pool0.h_kv
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    n_rep = H_q // H_kv
    device = q.device
    orig_dtype = q.dtype

    n_paged = int(pool0.seq_len)
    n_active = int(pool1.seq_len)
    n_total = n_paged + n_active
    if n_total == 0:
        return torch.zeros_like(q)

    k_eq_v = bool(pool0.k_eq_v)
    use_bf16 = _resolve_use_bf16_dot(q, use_bf16_dot)
    mm_dtype = torch.bfloat16 if use_bf16 else torch.float32

    k_bits = int(pool0.k_mse_bits)
    v_bits = int(k_bits if k_eq_v else pool0.v_mse_bits)
    k_lanes = 4 if k_bits == 2 else 8
    v_lanes = 4 if v_bits == 2 else 8
    g_k = D // k_lanes
    g_q = D // 8
    g_v = D // v_lanes
    g_k_pad = max(16, g_k)
    g_q_pad = max(16, g_q)
    g_v_pad = max(16, g_v)

    kc = _centroid_tuple8(codec.k_centroids)
    vc = kc if k_eq_v else _centroid_tuple8(codec.v_centroids)
    qjl_const = float(codec.qjl_const)
    pi_out = codec.pi_k if k_eq_v else codec.pi_v

    # Rotate Q ONCE outside the decode softmax loop (only if Pool 0 or packed Pool 1 will be read)
    need_packed_q = (n_paged > 0) or isinstance(pool1, PackedKVSlab)
    if need_packed_q:
        q_rot = codec.pi_k.forward(q)       # (1, H_q, 1, D) fp32
        q_jl = codec.s_qjl.forward(q_rot)   # (1, H_q, 1, D) fp32
        qr_dec = q_rot[0, :, 0, :].view(H_kv, n_rep, D)
        qj_dec = q_jl[0, :, 0, :].view(H_kv, n_rep, D)
        qj_sum = qj_dec.sum(dim=-1).contiguous()

        qr_planes = qr_dec.view(H_kv, n_rep, g_k, k_lanes).transpose(-1, -2).to(mm_dtype).contiguous()
        if g_k_pad > g_k:
            qr_planes = F.pad(qr_planes, (0, g_k_pad - g_k)).contiguous()
        qj_planes = qj_dec.view(H_kv, n_rep, g_q, 8).transpose(-1, -2).to(mm_dtype).contiguous()
        if g_q_pad > g_q:
            qj_planes = F.pad(qj_planes, (0, g_q_pad - g_q)).contiguous()
    else:
        qr_planes = torch.empty((1,), dtype=mm_dtype, device=device)
        qj_planes = torch.empty((1,), dtype=mm_dtype, device=device)
        qj_sum = torch.empty((1,), dtype=torch.float32, device=device)

    block_h = 16
    num_hg = triton.cdiv(n_rep, block_h)
    dec_block_n = min(32, max(16, int(block_n))) if (not use_bf16 and D >= 256) else max(16, int(block_n))
    dec_stages = 1 if (not use_bf16 and D >= 256) else 2

    # --- Path 1: Packed Pool 0 + Packed Pool 1 (single unified CTA loop + Triton merge) ---
    if isinstance(pool1, PackedKVSlab):
        if num_splits_override is not None:
            num_splits = max(1, int(num_splits_override))
        else:
            num_splits = _auto_num_splits(n_total)
        split_size = triton.cdiv(n_total, num_splits)

        part_m = torch.empty((H_kv, n_rep, num_splits), dtype=torch.float32, device=device)
        part_l = torch.empty((H_kv, n_rep, num_splits), dtype=torch.float32, device=device)
        part_acc = torch.empty((H_kv, n_rep, num_splits, v_lanes, g_v), dtype=torch.float32, device=device)

        p0_vi = pool0.k_idx if k_eq_v else pool0.v_idx
        p0_vn = pool0.k_norm if k_eq_v else pool0.v_norm
        p1_vi = pool1.k_idx if k_eq_v else pool1.v_idx
        p1_vn = pool1.k_norm if k_eq_v else pool1.v_norm
        assert p0_vi is not None and p0_vn is not None and p1_vi is not None and p1_vn is not None

        _twoptr_tq_decode_splitk_kernel[(H_kv * num_hg, num_splits)](
            qr_planes, qj_planes, qj_sum,
            pool0.k_idx, pool0.k_qjl, pool0.k_norm, pool0.r_norm, p0_vi, p0_vn,
            pool1.k_idx, pool1.k_qjl, pool1.k_norm, pool1.r_norm, p1_vi, p1_vn,
            part_m, part_l, part_acc,
            n_paged, n_active, split_size, n_rep, num_hg, num_splits,
            float(scale), qjl_const,
            qr_planes.stride(0), qr_planes.stride(1), qr_planes.stride(2),
            qj_planes.stride(0), qj_planes.stride(1), qj_planes.stride(2),
            qj_sum.stride(0), qj_sum.stride(1),
            pool0.k_idx.stride(1), pool0.k_idx.stride(2),
            pool0.k_qjl.stride(1), pool0.k_qjl.stride(2),
            pool0.k_norm.stride(1), pool0.k_norm.stride(2),
            pool0.r_norm.stride(1), pool0.r_norm.stride(2),
            p0_vi.stride(1), p0_vi.stride(2),
            p0_vn.stride(1), p0_vn.stride(2),
            pool1.k_idx.stride(1), pool1.k_idx.stride(2),
            pool1.k_qjl.stride(1), pool1.k_qjl.stride(2),
            pool1.k_norm.stride(1), pool1.k_norm.stride(2),
            pool1.r_norm.stride(1), pool1.r_norm.stride(2),
            p1_vi.stride(1), p1_vi.stride(2),
            p1_vn.stride(1), p1_vn.stride(2),
            part_m.stride(0), part_m.stride(1),
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
            *kc, *vc,
            HEAD_DIM=D, BLOCK_H=block_h, BLOCK_N=dec_block_n,
            K_BITS=k_bits, V_BITS=v_bits, K_EQ_V=k_eq_v,
            G_K=g_k, G_K_PAD=g_k_pad,
            G_Q=g_q, G_Q_PAD=g_q_pad,
            G_V=g_v, G_V_PAD=g_v_pad,
            USE_BF16_DOT=use_bf16,
            num_warps=4, num_stages=dec_stages,
        )

        # Triton Split-K merge kernel over flattened `(v_lanes, g_v) == D`
        part_acc_flat = part_acc.view(H_kv, n_rep, num_splits, D)
        out_planes = torch.empty((H_kv, n_rep, D), dtype=torch.float32, device=device)
        block_s = 16 if num_splits <= 16 else 32
        _twoptr_splitk_merge_kernel[(H_kv * n_rep,)](
            part_m, part_l, part_acc_flat, out_planes,
            n_rep, num_splits,
            part_m.stride(0), part_m.stride(1),
            part_acc_flat.stride(0), part_acc_flat.stride(1), part_acc_flat.stride(2),
            out_planes.stride(0), out_planes.stride(1),
            HEAD_DIM=D, BLOCK_S=block_s, BLOCK_D=min(128, D),
            num_warps=4,
        )
        o_rot = out_planes.view(H_kv, n_rep, v_lanes, g_v).transpose(-1, -2).reshape(H_q, D)
        return pi_out.inverse(o_rot).to(orig_dtype).view(1, H_q, 1, D)

    # --- Path 2: Packed Pool 0 + Dense BF16/FP32 Pool 1 (hybrid Split-K + unified Triton merge) ---
    if num_splits_override is not None:
        sp_req = max(1, int(num_splits_override))
        if n_paged > 0 and n_active > 0:
            num_splits_p0 = max(1, (sp_req * n_paged + n_total - 1) // n_total)
            num_splits_p1 = max(1, sp_req - num_splits_p0) if sp_req > 1 else 1
        elif n_paged > 0:
            num_splits_p0, num_splits_p1 = sp_req, 0
        else:
            num_splits_p0, num_splits_p1 = 0, sp_req
    else:
        num_splits_p0 = _auto_num_splits(n_paged)
        num_splits_p1 = _auto_num_splits(n_active)

    total_splits = num_splits_p0 + num_splits_p1
    split_size_p0 = triton.cdiv(n_paged, num_splits_p0) if num_splits_p0 > 0 else 1
    split_size_p1 = triton.cdiv(n_active, num_splits_p1) if num_splits_p1 > 0 else 1

    q_raw = q[0, :, 0, :].view(H_kv, n_rep, D).to(mm_dtype).contiguous()
    part_m = torch.empty((H_kv, n_rep, total_splits), dtype=torch.float32, device=device)
    part_l = torch.empty((H_kv, n_rep, total_splits), dtype=torch.float32, device=device)
    part_acc_rot = torch.empty((H_kv, n_rep, max(1, num_splits_p0), v_lanes, g_v), dtype=torch.float32, device=device)
    part_acc_dense = torch.empty((H_kv, n_rep, max(1, num_splits_p1), D), dtype=torch.float32, device=device)

    p0_vi = pool0.k_idx if k_eq_v else pool0.v_idx
    p0_vn = pool0.k_norm if k_eq_v else pool0.v_norm
    p1_v = pool1.k if k_eq_v else pool1.v
    assert p0_vi is not None and p0_vn is not None and p1_v is not None

    block_d = min(128, D)
    num_d_blocks = D // block_d

    if num_splits_p0 > 0:
        _twoptr_tq_decode_splitk_kernel[(H_kv * num_hg, num_splits_p0)](
            qr_planes, qj_planes, qj_sum,
            pool0.k_idx, pool0.k_qjl, pool0.k_norm, pool0.r_norm, p0_vi, p0_vn,
            pool0.k_idx, pool0.k_qjl, pool0.k_norm, pool0.r_norm, p0_vi, p0_vn,
            part_m, part_l, part_acc_rot,
            n_paged, 0, split_size_p0, n_rep, num_hg, num_splits_p0,
            float(scale), qjl_const,
            qr_planes.stride(0), qr_planes.stride(1), qr_planes.stride(2),
            qj_planes.stride(0), qj_planes.stride(1), qj_planes.stride(2),
            qj_sum.stride(0), qj_sum.stride(1),
            pool0.k_idx.stride(1), pool0.k_idx.stride(2),
            pool0.k_qjl.stride(1), pool0.k_qjl.stride(2),
            pool0.k_norm.stride(1), pool0.k_norm.stride(2),
            pool0.r_norm.stride(1), pool0.r_norm.stride(2),
            p0_vi.stride(1), p0_vi.stride(2),
            p0_vn.stride(1), p0_vn.stride(2),
            pool0.k_idx.stride(1), pool0.k_idx.stride(2),
            pool0.k_qjl.stride(1), pool0.k_qjl.stride(2),
            pool0.k_norm.stride(1), pool0.k_norm.stride(2),
            pool0.r_norm.stride(1), pool0.r_norm.stride(2),
            p0_vi.stride(1), p0_vi.stride(2),
            p0_vn.stride(1), p0_vn.stride(2),
            part_m.stride(0), part_m.stride(1),
            part_acc_rot.stride(0), part_acc_rot.stride(1), part_acc_rot.stride(2), part_acc_rot.stride(3),
            *kc, *vc,
            HEAD_DIM=D, BLOCK_H=block_h, BLOCK_N=dec_block_n,
            K_BITS=k_bits, V_BITS=v_bits, K_EQ_V=k_eq_v,
            G_K=g_k, G_K_PAD=g_k_pad,
            G_Q=g_q, G_Q_PAD=g_q_pad,
            G_V=g_v, G_V_PAD=g_v_pad,
            USE_BF16_DOT=use_bf16,
            num_warps=4, num_stages=dec_stages,
        )

    if num_splits_p1 > 0:
        _twoptr_dense_decode_splitk_kernel[(H_kv * num_hg, num_splits_p1)](
            q_raw,
            pool1.k, p1_v,
            part_m, part_l, part_acc_dense,
            n_active, split_size_p1, num_splits_p0,
            n_rep, num_hg,
            float(scale),
            q_raw.stride(0), q_raw.stride(1),
            pool1.k.stride(1), pool1.k.stride(2),
            p1_v.stride(1), p1_v.stride(2),
            part_m.stride(0), part_m.stride(1),
            part_acc_dense.stride(0), part_acc_dense.stride(1), part_acc_dense.stride(2),
            HEAD_DIM=D, BLOCK_H=block_h, BLOCK_N=dec_block_n,
            BLOCK_D=block_d, NUM_D_BLOCKS=num_d_blocks,
            K_EQ_V=k_eq_v,
            USE_BF16_DOT=use_bf16,
            num_warps=4, num_stages=dec_stages,
        )

    part_acc_rot_flat = part_acc_rot.view(H_kv, n_rep, max(1, num_splits_p0), D)
    out_rot_planes = torch.empty((H_kv, n_rep, D), dtype=torch.float32, device=device)
    out_dense = torch.empty((H_kv, n_rep, D), dtype=torch.float32, device=device)
    block_s = 16 if total_splits <= 16 else 32
    _twoptr_hybrid_splitk_merge_kernel[(H_kv * n_rep,)](
        part_m, part_l, part_acc_rot_flat, part_acc_dense,
        out_rot_planes, out_dense,
        n_rep, num_splits_p0, num_splits_p1,
        part_m.stride(0), part_m.stride(1),
        part_acc_rot_flat.stride(0), part_acc_rot_flat.stride(1), part_acc_rot_flat.stride(2),
        part_acc_dense.stride(0), part_acc_dense.stride(1), part_acc_dense.stride(2),
        out_rot_planes.stride(0), out_rot_planes.stride(1),
        out_dense.stride(0), out_dense.stride(1),
        HEAD_DIM=D, BLOCK_S=block_s, BLOCK_D=min(128, D),
        num_warps=4,
    )

    out_dense_flat = out_dense.reshape(H_q, D)
    if num_splits_p0 > 0:
        o_rot = out_rot_planes.view(H_kv, n_rep, v_lanes, g_v).transpose(-1, -2).reshape(H_q, D)
        out = pi_out.inverse(o_rot) + out_dense_flat
    else:
        out = out_dense_flat
    return out.to(orig_dtype).view(1, H_q, 1, D)


@torch.no_grad()
def twoptr_causal_attention_triton(
    q: torch.Tensor,
    pool0: PackedKVSlab,
    pool1: PackedKVSlab | DenseKVTail,
    codec: TQ.TurboQuantCodec,
    scale: float,
    *,
    causal_from_end: bool = True,
    use_bf16_dot: bool | None = None,
    kv_block: int = 1024,
    q_block: int = 64,
    num_splits_override: int | None = None,
    block_n: int = 64,
) -> torch.Tensor:
    """Two-pointer batched causal verify (`C = 1..K+1`) attention across `(pool0, pool1)` with ZERO Pool 0 copy.

    - For `C == 1`: dispatches directly to `twoptr_decode_attention_triton` (Split-K fast path).
    - For `C > 1`: reads Pool 0 ONCE across all `C` queries (amortizing HBM bandwidth by `C`x) and
      merges causal Pool 1 (`PackedKVSlab` or `DenseKVTail`) via exact FP32 online softmax, supporting
      both `K != V` (`E2B`) and single-buffer `K == V` (`26B-A4B`).
    """
    assert q.ndim == 4 and q.shape[0] == 1, f"Expected q shape (1, H_q, C, D), got {tuple(q.shape)}"
    C = int(q.shape[2])
    if C == 1:
        return twoptr_decode_attention_triton(
            q=q,
            pool0=pool0,
            pool1=pool1,
            codec=codec,
            scale=scale,
            use_bf16_dot=use_bf16_dot,
            num_splits_override=num_splits_override,
            block_n=block_n,
        )

    _, H_q, _, D = q.shape
    H_kv = pool0.h_kv
    assert H_q % H_kv == 0, f"H_q={H_q} not divisible by H_kv={H_kv}"
    assert D == pool0.head_dim == pool1.head_dim == int(codec.dim)
    assert pool0.k_eq_v == pool1.k_eq_v
    n_rep = H_q // H_kv
    n_paged = int(pool0.seq_len)
    n_active = int(pool1.seq_len)
    n_total = n_paged + n_active
    if n_total == 0:
        return torch.zeros_like(q)

    # Lazy import avoids circular import with triton_turboquant_attn re-exports
    try:
        from kvhawk.triton_turboquant_attn import (
            _tq_online_softmax_inplace_kernel,
            _tq_unpack_kv_tile_kernel,
        )
    except ImportError:
        from triton_turboquant_attn import (
            _tq_online_softmax_inplace_kernel,
            _tq_unpack_kv_tile_kernel,
        )

    device = q.device
    orig_dtype = q.dtype
    use_bf16 = _resolve_use_bf16_dot(q, use_bf16_dot)
    mm_dtype = torch.bfloat16 if use_bf16 else torch.float32
    k_eq_v = bool(pool0.k_eq_v)
    k_bits = int(pool0.k_mse_bits)
    v_bits = int(pool0.v_mse_bits)
    kc = _centroid_tuple8(codec.k_centroids)
    vc = kc if k_eq_v else _centroid_tuple8(codec.v_centroids)
    pi_out = codec.pi_k if k_eq_v else codec.pi_v
    qjl_const = float(codec.qjl_const)

    m_buf = torch.full((H_kv, C, n_rep), -float("inf"), dtype=torch.float32, device=device)
    l_buf = torch.zeros((H_kv, C, n_rep), dtype=torch.float32, device=device)
    acc_rot = torch.zeros((H_kv, C, n_rep, D), dtype=torch.float32, device=device)

    need_packed_q = (n_paged > 0) or isinstance(pool1, PackedKVSlab)
    q_cat = None
    if need_packed_q:
        q_rot = codec.pi_k.forward(q)       # (1, H_q, C, D) fp32
        q_jl = codec.s_qjl.forward(q_rot)   # (1, H_q, C, D) fp32
        qr_c = q_rot[0].view(H_kv, n_rep, C, D).transpose(1, 2)
        qj_c = q_jl[0].view(H_kv, n_rep, C, D).transpose(1, 2)
        q_cat = torch.cat([qr_c, qj_c], dim=-1).to(mm_dtype).contiguous()

    def _accumulate_packed_slab(slab: PackedKVSlab, global_offset: int, is_first_pool: bool) -> None:
        assert q_cat is not None
        slab_len = int(slab.seq_len)
        if slab_len <= 0:
            return
        kv_blk = min(int(kv_block), slab_len)
        q_blk = min(int(q_block), C)
        max_m_sub = q_blk * n_rep

        k_cat_buf = torch.empty((H_kv, kv_blk, 2 * D), dtype=mm_dtype, device=device)
        v_buf = torch.empty((H_kv, kv_blk, D), dtype=mm_dtype, device=device)
        scores_buf = torch.empty((H_kv * max_m_sub * kv_blk,), dtype=mm_dtype, device=device)
        pv_buf = torch.empty((H_kv * max_m_sub * D,), dtype=mm_dtype, device=device)
        alpha_buf = torch.empty((H_kv * max_m_sub,), dtype=torch.float32, device=device)
        km_view = k_cat_buf[:, :, :D]
        kq_view = k_cat_buf[:, :, D:]
        g4 = D // 4
        g8 = D // 8
        smax_bn = 1024

        vi = slab.k_idx if k_eq_v else slab.v_idx
        vn = slab.k_norm if k_eq_v else slab.v_norm
        assert vi is not None and vn is not None

        for ks in range(0, slab_len, kv_blk):
            ke = min(slab_len, ks + kv_blk)
            kb = ke - ks
            ks_g = global_offset + ks
            ke_g = global_offset + ke
            if causal_from_end and ks_g > (n_total - 1):
                break

            unpack_grid = (H_kv, triton.cdiv(kb, 32))
            _tq_unpack_kv_tile_kernel[unpack_grid](
                slab.k_idx, slab.k_qjl, slab.k_norm, slab.r_norm, vi, vn,
                km_view, kq_view, v_buf,
                ks, kb, float(scale), qjl_const,
                slab.k_idx.stride(1), slab.k_idx.stride(2),
                slab.k_qjl.stride(1), slab.k_qjl.stride(2),
                slab.k_norm.stride(1), slab.k_norm.stride(2),
                slab.r_norm.stride(1), slab.r_norm.stride(2),
                vi.stride(1), vi.stride(2),
                vn.stride(1), vn.stride(2),
                km_view.stride(0), km_view.stride(1),
                kq_view.stride(0), kq_view.stride(1),
                v_buf.stride(0), v_buf.stride(1),
                *kc, *vc,
                HEAD_DIM=D, BLOCK_T=32,
                K_BITS=k_bits, V_BITS=v_bits,
                G4=g4, G8=g8, USE_BF16=use_bf16,
                num_warps=4, num_stages=2,
            )

            k_cat_t = k_cat_buf[:, :kb, :].transpose(1, 2)
            v_tile = v_buf[:, :kb, :]
            is_first_tile = bool(is_first_pool and ks == 0)
            is_causal_tile = bool(causal_from_end and (ke_g > (n_total - C)))

            for qs in range(0, C, q_blk):
                qe = min(C, qs + q_blk)
                qb = qe - qs
                if causal_from_end and ks_g > (n_total - C) + qe - 1:
                    continue

                m_sub = qb * n_rep
                q_sub = q_cat[:, qs:qe, :, :].view(H_kv, m_sub, 2 * D)
                scores_sub = scores_buf[: H_kv * m_sub * kb].view(H_kv, m_sub, kb)
                torch.bmm(q_sub, k_cat_t, out=scores_sub)

                m_sub_v = m_buf[:, qs:qe, :].view(H_kv, m_sub)
                l_sub_v = l_buf[:, qs:qe, :].view(H_kv, m_sub)
                alpha_sub = alpha_buf[: H_kv * m_sub].view(H_kv, m_sub)

                _tq_online_softmax_inplace_kernel[(H_kv * m_sub,)](
                    scores_sub,
                    m_sub_v,
                    l_sub_v,
                    alpha_sub,
                    m_sub,
                    kb,
                    n_total,
                    C,
                    ks_g,
                    qs,
                    n_rep,
                    scores_sub.stride(0),
                    scores_sub.stride(1),
                    m_sub_v.stride(0),
                    alpha_sub.stride(0),
                    IS_FIRST_TILE=is_first_tile,
                    IS_CAUSAL_TILE=is_causal_tile,
                    USE_BF16=use_bf16,
                    BLOCK_N=smax_bn,
                    num_warps=4,
                )

                pv_sub = pv_buf[: H_kv * m_sub * D].view(H_kv, m_sub, D)
                torch.bmm(scores_sub, v_tile, out=pv_sub)

                acc_sub = acc_rot[:, qs:qe, :, :].view(H_kv, m_sub, D)
                if is_first_tile:
                    acc_sub.copy_(pv_sub)
                else:
                    acc_sub.mul_(alpha_sub.unsqueeze(-1)).add_(pv_sub)

    if n_paged > 0:
        _accumulate_packed_slab(pool0, global_offset=0, is_first_pool=True)

    if isinstance(pool1, PackedKVSlab):
        if n_active > 0:
            _accumulate_packed_slab(pool1, global_offset=n_paged, is_first_pool=(n_paged == 0))
        o_rot = (acc_rot / l_buf.clamp(min=1e-12).unsqueeze(-1)).transpose(1, 2).reshape(H_q * C, D)
        return pi_out.inverse(o_rot).to(orig_dtype).view(1, H_q, C, D)

    # Hybrid: Packed Pool 0 + Dense BF16/FP32 Pool 1
    if n_active == 0:
        o_rot = (acc_rot / l_buf.clamp(min=1e-12).unsqueeze(-1)).transpose(1, 2).reshape(H_q * C, D)
        return pi_out.inverse(o_rot).to(orig_dtype).view(1, H_q, C, D)

    q_d = q[0].view(H_kv, n_rep, C, D).transpose(1, 2).reshape(H_kv, C * n_rep, D).to(torch.float32)
    k1 = pool1.k_view()[0].to(torch.float32)
    v1_view = pool1.k_view() if k_eq_v else pool1.v_view()
    assert v1_view is not None
    v1 = v1_view[0].to(torch.float32)

    scores1 = (torch.bmm(q_d, k1.transpose(1, 2)) * float(scale)).view(H_kv, C, n_rep, n_active)
    if causal_from_end:
        q_pos_g = (n_total - C) + torch.arange(C, device=device)[:, None]
        k_pos_g = n_paged + torch.arange(n_active, device=device)[None, :]
        valid1 = (k_pos_g <= q_pos_g)[None, :, None, :]
        scores1 = torch.where(valid1, scores1, torch.full_like(scores1, -float("inf")))

    m1 = scores1.max(dim=-1).values
    m_new = torch.maximum(m_buf, m1)
    m_safe = torch.where(m_new > -1e30, m_new, torch.zeros_like(m_new))
    w0 = torch.where(m_buf > -1e30, torch.exp(m_buf - m_safe), torch.zeros_like(m_buf))
    p1 = torch.where(scores1 > -1e30, torch.exp(scores1 - m_safe.unsqueeze(-1)), torch.zeros_like(scores1))
    l_new = l_buf * w0 + p1.sum(dim=-1)
    inv_l = 1.0 / l_new.clamp(min=1e-12)

    pv1 = torch.bmm(p1.reshape(H_kv, C * n_rep, n_active), v1).view(H_kv, C, n_rep, D)
    out_dense = (pv1 * inv_l.unsqueeze(-1)).transpose(1, 2).reshape(H_q * C, D)
    if n_paged > 0:
        o_rot = (acc_rot * (w0 * inv_l).unsqueeze(-1)).transpose(1, 2).reshape(H_q * C, D)
        out = pi_out.inverse(o_rot) + out_dense
    else:
        out = out_dense
    return out.to(orig_dtype).view(1, H_q, C, D)


def _fwht_normalized_fp64(x: torch.Tensor) -> torch.Tensor:
    d = int(x.shape[-1])
    orig_shape = x.shape
    h = x.to(torch.float64).reshape(-1, d)
    step = 1
    while step < d:
        h = h.view(-1, d // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        step *= 2
    return (h * (float(d) ** -0.5)).reshape(orig_shape)


def _orth_inverse_fp64(orth: Any, y: torch.Tensor) -> torch.Tensor:
    x = _fwht_normalized_fp64(y) * orth.d2.to(device=y.device, dtype=torch.float64)
    return _fwht_normalized_fp64(x) * orth.d1.to(device=y.device, dtype=torch.float64)


@torch.no_grad()
def dense_fp32_reference_attention(
    q: torch.Tensor,
    pool0: PackedKVSlab,
    pool1: PackedKVSlab | DenseKVTail,
    codec: TQ.TurboQuantCodec,
    scale: float,
) -> torch.Tensor:
    """Exact dense ground-truth attention over dequantized `(pool0, pool1)` (FP64 internal precision)."""
    _, H_q, _, D = q.shape
    H_kv = pool0.h_kv
    n_rep = H_q // H_kv
    if pool0.seq_len + pool1.seq_len == 0:
        return torch.zeros_like(q)

    def _dequant_packed_kv(slab: PackedKVSlab) -> tuple[torch.Tensor, torch.Tensor]:
        n = slab.seq_len
        if n == 0:
            z = torch.empty((H_kv, 0, D), dtype=torch.float64, device=q.device)
            return z, z
        kp = slab.k_pkg_view()
        k_idx = TQ.unpack_2bit(kp["idx_p"][0]) if slab.k_mse_bits == 2 else TQ.unpack_3bit(kp["idx_p"][0])
        y_hat = codec.k_centroids[k_idx].to(torch.float64)
        z_sgn = TQ.unpack_1bit_signs(kp["qjl_p"][0], dtype=torch.float64)
        kn = kp["k_norm"][0].to(torch.float64)
        rn = kp["r_norm"][0].to(torch.float64)
        y_qjl = _orth_inverse_fp64(codec.s_qjl, z_sgn)
        k_rot = (y_hat + y_qjl * (float(codec.qjl_const) * rn)) * kn
        k_deq = _orth_inverse_fp64(codec.pi_k, k_rot)

        if slab.k_eq_v:
            v_deq = _orth_inverse_fp64(codec.pi_k, y_hat * kn)
        else:
            vp = slab.v_pkg_view()
            assert vp is not None
            v_idx = TQ.unpack_2bit(vp["idx_p"][0]) if slab.v_mse_bits == 2 else TQ.unpack_3bit(vp["idx_p"][0])
            vn = vp["v_norm"][0].to(torch.float64)
            v_deq = _orth_inverse_fp64(codec.pi_v, codec.v_centroids[v_idx].to(torch.float64) * vn)
        return k_deq, v_deq

    k0, v0 = _dequant_packed_kv(pool0)
    if isinstance(pool1, PackedKVSlab):
        k1, v1 = _dequant_packed_kv(pool1)
    else:
        k1 = pool1.k_view()[0].to(torch.float64)
        v1 = k1 if pool1.k_eq_v else pool1.v_view()[0].to(torch.float64)  # type: ignore[index]

    k_all = torch.cat([k0, k1], dim=1)  # (H_kv, N_total, D)
    v_all = torch.cat([v0, v1], dim=1)
    qf = q[0, :, 0, :].to(torch.float64).view(H_kv, n_rep, D)
    scores = torch.bmm(qf, k_all.transpose(1, 2)) * float(scale)  # (H_kv, n_rep, N_total)
    probs = torch.softmax(scores, dim=-1)
    out = torch.bmm(probs, v_all)  # (H_kv, n_rep, D)
    return out.to(q.dtype).view(1, H_q, 1, D)


@torch.no_grad()
def twoptr_decode_attention_with_chunk_bias(
    q: torch.Tensor,                      # (1, H_q, 1, D)
    pool0: PackedKVSlab,
    pool1: PackedKVSlab | DenseKVTail,
    codec: TQ.TurboQuantCodec,
    scale: float,
    *,
    chunk_k_bias: torch.Tensor | None = None,   # (M, H_kv, D) = 0.5 * delta_K_mean
    chunk_v_bias: torch.Tensor | None = None,   # (M, H_kv, D) = 1.0 * delta_V_mean
    token_chunk_ids: torch.Tensor | None = None,  # int32/int64[N_paged]
    untouched_mask: torch.Tensor | None = None,   # bool[N_paged]
    use_bf16_dot: bool | None = None,
    kv_block: int = 1024,
) -> torch.Tensor:
    """Zero-copy ReasoningPIC (`KVH-116` Step 3) decode attention across `(pool0, pool1)`.

    Exploits attention linearity so 3-bit Pool 0 pages are NEVER mutated in HBM and
    `0.5x ΔK` vs `1.0x ΔV` decouple cleanly even on Gemma-4 single-buffer `K == V` layers:
      1. Precompute one scalar logit offset per `(query_head, chunk)`:
         `delta_l[h_kv, rep, m] = dot(q[h_kv, rep], chunk_k_bias[m, h_kv]) * scale`.
      2. Stream Pool 0 tiles via `_tq_unpack_kv_tile_kernel` (zero HBM writes), add
         `delta_l` to untouched logits in chunk `m`, update online-softmax `(m_i, l_i, acc_rot)`
         and per-chunk untouched softmax mass `chunk_mass[h_kv, rep, m]`.
      3. Merge Pool 1 under the exact same denominator `l_tot`, invert `pi_out`, and add
         `sum_m (chunk_mass[m] / l_tot) * chunk_v_bias[m]` once at epilogue writeback.
    """
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[2] != 1:
        raise ValueError(f"Expected decode query q of shape (1, H_q, 1, D), got {tuple(q.shape)}")
    try:
        from .triton_turboquant_attn import _tq_unpack_kv_tile_kernel
    except ImportError:
        from triton_turboquant_attn import _tq_unpack_kv_tile_kernel
    _, H_q, _, D = q.shape
    H_kv = pool0.h_kv
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    n_rep = H_q // H_kv
    device = q.device
    orig_dtype = q.dtype
    n_paged = int(pool0.seq_len)
    n_active = int(pool1.seq_len)
    if n_paged + n_active == 0:
        return torch.zeros_like(q)

    k_eq_v = bool(pool0.k_eq_v)
    k_bits = int(pool0.k_mse_bits)
    v_bits = int(pool0.v_mse_bits)
    pi_out = codec.pi_k if k_eq_v else codec.pi_v

    # Prepare bias tensors on device
    m_chunks = 0
    kb_f32: torch.Tensor | None = None
    vb_f32: torch.Tensor | None = None
    if chunk_k_bias is not None:
        kb_f32 = chunk_k_bias.to(device=device, dtype=torch.float32)
        m_chunks = int(kb_f32.shape[0])
    if chunk_v_bias is not None:
        vb_f32 = chunk_v_bias.to(device=device, dtype=torch.float32)
        m_chunks = max(m_chunks, int(vb_f32.shape[0]))

    if m_chunks > 0 and n_paged > 0:
        if token_chunk_ids is None:
            cids = torch.zeros((n_paged,), dtype=torch.long, device=device)
        else:
            cids = token_chunk_ids[:n_paged].to(device=device, dtype=torch.long)
        if untouched_mask is None:
            umask = torch.ones((n_paged,), dtype=torch.bool, device=device)
        else:
            umask = untouched_mask[:n_paged].to(device=device, dtype=torch.bool)
        valid_bias_tok = umask & (cids >= 0) & (cids < m_chunks)
    else:
        cids = torch.empty((0,), dtype=torch.long, device=device)
        valid_bias_tok = torch.empty((0,), dtype=torch.bool, device=device)

    # Precompute scalar logit offset delta_l: (H_kv, n_rep, M)
    qf = q[0, :, 0, :].to(torch.float32).view(H_kv, n_rep, D)
    if kb_f32 is not None and m_chunks > 0:
        # kb_f32: (M, H_kv, D) -> transpose to (H_kv, D, M)
        delta_l = torch.bmm(qf, kb_f32.permute(1, 2, 0)) * float(scale)  # (H_kv, n_rep, M)
    else:
        delta_l = None

    # Precompute rotated query for packed TurboQuant dot product
    q_flat = q[0, :, 0, :].to(torch.float32)  # (H_q, D)
    q_rot = codec.pi_k.forward(q_flat).view(H_kv, n_rep, D)
    q_qjl = codec.s_qjl.forward(q_rot.reshape(H_q, D)).view(H_kv, n_rep, D)
    q_cat = torch.cat([q_rot, q_qjl], dim=-1).to(torch.float32)  # (H_kv, n_rep, 2*D)

    m_buf = torch.full((H_kv, n_rep), -float("inf"), dtype=torch.float32, device=device)
    l_buf = torch.zeros((H_kv, n_rep), dtype=torch.float32, device=device)
    acc_rot = torch.zeros((H_kv, n_rep, D), dtype=torch.float32, device=device)
    chunk_mass = (
        torch.zeros((H_kv, n_rep, m_chunks), dtype=torch.float32, device=device)
        if m_chunks > 0
        else None
    )

    kc = _centroid_tuple8(codec.k_centroids)
    vc = kc if k_eq_v else _centroid_tuple8(codec.v_centroids)
    qjl_const = float(codec.qjl_const)

    def _stream_packed_slab(slab: PackedKVSlab, apply_bias: bool) -> None:
        nonlocal m_buf, l_buf, acc_rot, chunk_mass
        slab_len = int(slab.seq_len)
        if slab_len <= 0:
            return
        kv_blk = min(int(kv_block), slab_len)
        k_cat_buf = torch.empty((H_kv, kv_blk, 2 * D), dtype=torch.float32, device=device)
        v_buf = torch.empty((H_kv, kv_blk, D), dtype=torch.float32, device=device)
        km_view = k_cat_buf[:, :, :D]
        kq_view = k_cat_buf[:, :, D:]
        g4 = D // 4
        g8 = D // 8
        vi = slab.k_idx if k_eq_v else slab.v_idx
        vn = slab.k_norm if k_eq_v else slab.v_norm
        assert vi is not None and vn is not None

        for ks in range(0, slab_len, kv_blk):
            ke = min(slab_len, ks + kv_blk)
            kb = ke - ks
            unpack_grid = (H_kv, triton.cdiv(kb, 32))
            _tq_unpack_kv_tile_kernel[unpack_grid](
                slab.k_idx, slab.k_qjl, slab.k_norm, slab.r_norm, vi, vn,
                km_view, kq_view, v_buf,
                ks, kb, float(scale), qjl_const,
                slab.k_idx.stride(1), slab.k_idx.stride(2),
                slab.k_qjl.stride(1), slab.k_qjl.stride(2),
                slab.k_norm.stride(1), slab.k_norm.stride(2),
                slab.r_norm.stride(1), slab.r_norm.stride(2),
                vi.stride(1), vi.stride(2),
                vn.stride(1), vn.stride(2),
                km_view.stride(0), km_view.stride(1),
                kq_view.stride(0), kq_view.stride(1),
                v_buf.stride(0), v_buf.stride(1),
                *kc, *vc,
                HEAD_DIM=D, BLOCK_T=32,
                K_BITS=k_bits, V_BITS=v_bits,
                G4=g4, G8=g8, USE_BF16=False,
                num_warps=4, num_stages=2,
            )
            scores = torch.bmm(q_cat, k_cat_buf[:, :kb, :].transpose(1, 2))  # (H_kv, n_rep, kb)
            if apply_bias and delta_l is not None and m_chunks > 0:
                tile_valid = valid_bias_tok[ks:ke]
                if bool(tile_valid.any()):
                    tile_cids = torch.where(tile_valid, cids[ks:ke], torch.zeros_like(cids[ks:ke]))
                    gathered = delta_l[:, :, tile_cids]  # (H_kv, n_rep, kb)
                    scores = scores + torch.where(tile_valid[None, None, :], gathered, torch.zeros_like(gathered))

            tile_m = scores.max(dim=-1).values
            m_new = torch.maximum(m_buf, tile_m)
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.where(torch.isfinite(m_buf), torch.exp(m_buf - m_safe), torch.zeros_like(m_buf))
            p_tile = torch.exp(scores - m_safe.unsqueeze(-1))

            l_buf = l_buf * alpha + p_tile.sum(dim=-1)
            acc_rot = acc_rot * alpha.unsqueeze(-1) + torch.bmm(p_tile, v_buf[:, :kb, :])
            if chunk_mass is not None:
                chunk_mass = chunk_mass * alpha.unsqueeze(-1)
                if apply_bias and m_chunks > 0:
                    tile_valid = valid_bias_tok[ks:ke]
                    if bool(tile_valid.any()):
                        tile_cids = cids[ks:ke]
                        for m_idx in range(m_chunks):
                            cmask = tile_valid & (tile_cids == m_idx)
                            if bool(cmask.any()):
                                chunk_mass[:, :, m_idx] += p_tile[:, :, cmask].sum(dim=-1)
            m_buf = m_new

    if n_paged > 0:
        _stream_packed_slab(pool0, apply_bias=True)

    out_dense: torch.Tensor | None = None
    if isinstance(pool1, PackedKVSlab):
        if n_active > 0:
            _stream_packed_slab(pool1, apply_bias=False)
    else:
        if n_active > 0:
            k1 = pool1.k_view()[0].to(torch.float32)  # (H_kv, n_active, D)
            v1_v = pool1.k_view() if k_eq_v else pool1.v_view()
            assert v1_v is not None
            v1 = v1_v[0].to(torch.float32)
            scores1 = torch.bmm(qf, k1.transpose(1, 2)) * float(scale)  # (H_kv, n_rep, n_active)
            m1 = scores1.max(dim=-1).values
            m_new = torch.maximum(m_buf, m1)
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.where(torch.isfinite(m_buf), torch.exp(m_buf - m_safe), torch.zeros_like(m_buf))
            p1 = torch.exp(scores1 - m_safe.unsqueeze(-1))
            l_buf = l_buf * alpha + p1.sum(dim=-1)
            acc_rot = acc_rot * alpha.unsqueeze(-1)
            if chunk_mass is not None:
                chunk_mass = chunk_mass * alpha.unsqueeze(-1)
            out_dense = torch.bmm(p1, v1)  # (H_kv, n_rep, D) unnormalized by l_buf
            m_buf = m_new

    inv_l = 1.0 / l_buf.clamp(min=1e-12)
    o_rot = (acc_rot * inv_l.unsqueeze(-1)).reshape(H_q, D)
    out = pi_out.inverse(o_rot).view(H_kv, n_rep, D)
    if out_dense is not None:
        out = out + out_dense * inv_l.unsqueeze(-1)
    if vb_f32 is not None and chunk_mass is not None and m_chunks > 0:
        # Normalized per-chunk untouched softmax mass: (H_kv, n_rep, M) @ (H_kv, M, D) -> (H_kv, n_rep, D)
        norm_mass = chunk_mass * inv_l.unsqueeze(-1)
        out = out + torch.bmm(norm_mass, vb_f32.permute(1, 0, 2))
    return out.reshape(1, H_q, 1, D).to(orig_dtype)


@torch.no_grad()
def dense_fp32_reference_attention_with_chunk_bias(
    q: torch.Tensor,
    pool0: PackedKVSlab,
    pool1: PackedKVSlab | DenseKVTail,
    codec: TQ.TurboQuantCodec,
    scale: float,
    *,
    chunk_k_bias: torch.Tensor | None = None,
    chunk_v_bias: torch.Tensor | None = None,
    token_chunk_ids: torch.Tensor | None = None,
    untouched_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Explicit FP64 ground-truth reference materializing shifted `k_hat` and `v_hat` on Pool 0."""
    _, H_q, _, D = q.shape
    H_kv = pool0.h_kv
    n_rep = H_q // H_kv
    if pool0.seq_len + pool1.seq_len == 0:
        return torch.zeros_like(q)

    def _dequant_packed_kv(slab: PackedKVSlab) -> tuple[torch.Tensor, torch.Tensor]:
        n = slab.seq_len
        if n == 0:
            z = torch.empty((H_kv, 0, D), dtype=torch.float64, device=q.device)
            return z, z
        kp = slab.k_pkg_view()
        k_idx = TQ.unpack_2bit(kp["idx_p"][0]) if slab.k_mse_bits == 2 else TQ.unpack_3bit(kp["idx_p"][0])
        y_hat = codec.k_centroids[k_idx].to(torch.float64)
        z_sgn = TQ.unpack_1bit_signs(kp["qjl_p"][0], dtype=torch.float64)
        kn = kp["k_norm"][0].to(torch.float64)
        rn = kp["r_norm"][0].to(torch.float64)
        y_qjl = _orth_inverse_fp64(codec.s_qjl, z_sgn)
        k_rot = (y_hat + y_qjl * (float(codec.qjl_const) * rn)) * kn
        k_deq = _orth_inverse_fp64(codec.pi_k, k_rot)
        if slab.k_eq_v:
            v_deq = _orth_inverse_fp64(codec.pi_k, y_hat * kn)
        else:
            vp = slab.v_pkg_view()
            assert vp is not None
            v_idx = TQ.unpack_2bit(vp["idx_p"][0]) if slab.v_mse_bits == 2 else TQ.unpack_3bit(vp["idx_p"][0])
            vn = vp["v_norm"][0].to(torch.float64)
            v_deq = _orth_inverse_fp64(codec.pi_v, codec.v_centroids[v_idx].to(torch.float64) * vn)
        return k_deq, v_deq

    k0, v0 = _dequant_packed_kv(pool0)
    n_paged = int(pool0.seq_len)
    if n_paged > 0 and (chunk_k_bias is not None or chunk_v_bias is not None):
        m_chunks = int(chunk_k_bias.shape[0]) if chunk_k_bias is not None else int(chunk_v_bias.shape[0])  # type: ignore[union-attr]
        cids = (
            torch.zeros((n_paged,), dtype=torch.long, device=q.device)
            if token_chunk_ids is None
            else token_chunk_ids[:n_paged].to(device=q.device, dtype=torch.long)
        )
        umask = (
            torch.ones((n_paged,), dtype=torch.bool, device=q.device)
            if untouched_mask is None
            else untouched_mask[:n_paged].to(device=q.device, dtype=torch.bool)
        )
        for m_idx in range(m_chunks):
            cols = umask & (cids == m_idx)
            if bool(cols.any()):
                if chunk_k_bias is not None:
                    k0[:, cols, :] = k0[:, cols, :] + chunk_k_bias[m_idx].to(device=q.device, dtype=torch.float64)[:, None, :]
                if chunk_v_bias is not None:
                    v0[:, cols, :] = v0[:, cols, :] + chunk_v_bias[m_idx].to(device=q.device, dtype=torch.float64)[:, None, :]

    if isinstance(pool1, PackedKVSlab):
        k1, v1 = _dequant_packed_kv(pool1)
    else:
        k1 = pool1.k_view()[0].to(torch.float64)
        v1 = k1 if pool1.k_eq_v else pool1.v_view()[0].to(torch.float64)  # type: ignore[index]

    k_all = torch.cat([k0, k1], dim=1)
    v_all = torch.cat([v0, v1], dim=1)
    qf = q[0, :, 0, :].to(torch.float64).view(H_kv, n_rep, D)
    scores = torch.bmm(qf, k_all.transpose(1, 2)) * float(scale)
    probs = torch.softmax(scores, dim=-1)
    out = torch.bmm(probs, v_all)
    return out.to(q.dtype).view(1, H_q, 1, D)


__all__ = [
    "DenseKVTail",
    "PackedKVSlab",
    "TwoPointerKVCacheHandle",
    "dense_fp32_reference_attention",
    "dense_fp32_reference_attention_with_chunk_bias",
    "twoptr_causal_attention_triton",
    "twoptr_decode_attention_triton",
    "twoptr_decode_attention_with_chunk_bias",
]
