"""KVHawk v1.2.0 Range Physical-Stripe Transfer Banks (`KVH-296`) & RequestOrderPIC (`KVH-297`).

Strict Zero-PyTorch Control Plane:
  Importing this module imports ZERO `torch`, `triton`, `transformers`, `vllm`, or `sglang`.
  CUDA pinned-memory and stream/event operations are imported lazily only when a CUDA
  device is explicitly requested at runtime.

Components:
  1. `PhysicalStripeStore` (`KVH-296` / Range):
     Decouples arbitrary counts of logical `.kvlayer` blocks (192 -> 6,144+ objects, 32x surge)
     from fixed-size contiguous physical byte stripes (4–16 MiB extent slabs) with O(1)
     amortized extent-coalesced read/write scheduling.
  2. `CompletionOwnedTransferBank` (`KVH-296` / Range):
     Pre-allocated pinned host + GPU transfer bank where each bank slot owns its CUDA
     event / completion lifecycle (zero per-object `cudaMalloc`, zero per-object host-page
     pinning, zero modulo-rotation race conditions).
  3. `ContiguousSpanRepairPlanner` (`KVH-297` / RequestOrderPIC):
     Converts scattered token-level top-k repair indices into canonical, contiguous,
     block/file-aligned `.kvlayer` overlay spans over a strictly immutable `.kvimage` base.
  4. `RequestOrderInvarianceAudit` (`KVH-297` / RequestOrderPIC):
     Evaluates multi-agent query permutations over the same mounted repo and computes exact
     cross-request-order answer drift % (`0.0%` target for immutable `.kvimage` + contiguous
     `.kvlayer` overlay vs scattered in-place token patching).
"""
from __future__ import annotations

import hashlib
import os
import random
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

RANGE_STRIPE_SCHEMA = "kvhawk.range_stripe_orderpic/v120"
DEFAULT_STRIPE_BYTES = 8 * 1024 * 1024  # 8 MiB contiguous physical stripe slab
MIN_STRIPE_BYTES = 4 * 1024 * 1024  # 4 MiB lower bound for production stripes
MAX_STRIPE_BYTES = 16 * 1024 * 1024  # 16 MiB upper bound for production stripes
DEFAULT_BANK_SLOTS = 4
DEFAULT_LOGICAL_BLOCK_TOKENS = 256


# ===========================================================================
# KVH-296 (Range): Physical-Stripe Store + O(1) Extent Coalescing
# ===========================================================================
@dataclass(frozen=True)
class LogicalBlockExtent:
    """Physical location of one logical `.kvlayer` block inside a fixed byte stripe."""

    logical_id: int
    stripe_id: int
    offset_in_stripe: int
    byte_len: int
    physical_offset: int
    layer_id: int = 0
    token_start: int = 0
    token_end: int = DEFAULT_LOGICAL_BLOCK_TOKENS
    crc32: int = 0


@dataclass(frozen=True)
class CoalescedBlockSlice:
    """Slice of a coalesced physical extent corresponding to one logical block."""

    logical_id: int
    rel_offset: int
    byte_len: int
    layer_id: int
    expected_crc32: int


@dataclass(frozen=True)
class PhysicalExtentOp:
    """Single coalesced physical read/write transaction spanning 1..K logical blocks."""

    stripe_id: int
    file_offset: int
    byte_len: int
    slices: tuple[CoalescedBlockSlice, ...]

    @property
    def num_logical_blocks(self) -> int:
        return len(self.slices)


@dataclass(frozen=True)
class CoalescedTransferReceipt:
    """Telemetry receipt for a coalesced stripe restore or persist batch."""

    logical_block_count: int
    physical_op_count: int
    coalescing_ratio: float
    bytes_transferred: int
    io_ms: float
    dma_ms: float
    total_ms: float
    achieved_gbps: float
    bank_allocations: int
    bank_slot_reuses: int


class PhysicalStripeStore:
    """Maps arbitrary logical `.kvlayer` block IDs onto fixed-size contiguous physical byte stripes.

    Instead of 1 file/object per logical block (which explodes syscall, metadata, and DMA
    launch overhead under a 32x object surge from 192 -> 6,144+ blocks), blocks are packed
    sequentially into fixed `4–16 MiB` physical stripe slabs inside a single flat backing
    file (or in-memory byte slab). Co-striped or adjacent logical blocks are coalesced in
    O(1) amortized time per block into single `os.pread` + pinned-DMA extent transactions.
    """

    def __init__(
        self,
        backing_path: str | Path | None = None,
        *,
        stripe_bytes: int = DEFAULT_STRIPE_BYTES,
        in_memory: bool = False,
        verify_crc: bool = False,
    ) -> None:
        if stripe_bytes <= 0:
            raise ValueError(f"stripe_bytes must be positive, got {stripe_bytes}")
        self.stripe_bytes = int(stripe_bytes)
        self.in_memory = bool(in_memory)
        self.verify_crc = bool(verify_crc)

        self._owns_temp_file = False
        if self.in_memory:
            self.backing_path: Path | None = None
            self._fd: int | None = None
            self._mem_buf = bytearray()
        else:
            if backing_path is None:
                tmp = tempfile.NamedTemporaryFile(prefix="kvhawk_range_", suffix=".kvstripe", delete=False)
                tmp.close()
                self.backing_path = Path(tmp.name)
                self._owns_temp_file = True
            else:
                self.backing_path = Path(backing_path)
                self.backing_path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(
                str(self.backing_path),
                os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0),
                0o644,
            )
            self._mem_buf = bytearray()

        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._cursor_stripe: int = 0
        self._cursor_offset_in_stripe: int = 0
        self._extents: dict[int, LogicalBlockExtent] = {}
        self._stripe_blocks: dict[int, list[int]] = {}
        self._total_logical_bytes: int = 0

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                finally:
                    self._fd = None
            if self._owns_temp_file and self.backing_path is not None:
                try:
                    self.backing_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def __enter__(self) -> PhysicalStripeStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def num_blocks(self) -> int:
        return len(self._extents)

    @property
    def num_stripes(self) -> int:
        if not self._extents:
            return 0
        return self._cursor_stripe + (1 if self._cursor_offset_in_stripe > 0 else 0)

    @property
    def total_logical_bytes(self) -> int:
        return self._total_logical_bytes

    def get_extent(self, logical_id: int) -> LogicalBlockExtent | None:
        return self._extents.get(int(logical_id))

    def _alloc_extent_locked(self, byte_len: int) -> tuple[int, int, int]:
        """Allocate contiguous `(stripe_id, offset_in_stripe, physical_offset)` for `byte_len`."""
        if byte_len > self.stripe_bytes:
            raise ValueError(
                f"Logical block byte_len={byte_len} exceeds stripe_bytes={self.stripe_bytes}"
            )
        if self._cursor_offset_in_stripe + byte_len > self.stripe_bytes:
            self._cursor_stripe += 1
            self._cursor_offset_in_stripe = 0
        stripe_id = self._cursor_stripe
        off_in_stripe = self._cursor_offset_in_stripe
        phys_off = stripe_id * self.stripe_bytes + off_in_stripe
        self._cursor_offset_in_stripe += byte_len
        return stripe_id, off_in_stripe, phys_off

    def put_block(
        self,
        logical_id: int,
        payload: bytes | bytearray | memoryview | np.ndarray,
        *,
        layer_id: int = 0,
        token_start: int = 0,
        token_end: int = DEFAULT_LOGICAL_BLOCK_TOKENS,
    ) -> LogicalBlockExtent:
        """Write a single logical `.kvlayer` block into the current physical stripe."""
        mv = memoryview(payload).cast("B")
        nbytes = len(mv)
        crc = zlib.crc32(mv) & 0xFFFFFFFF if self.verify_crc else 0
        with self._lock:
            stripe_id, off_in_stripe, phys_off = self._alloc_extent_locked(nbytes)
            if self.in_memory:
                end_off = phys_off + nbytes
                if end_off > len(self._mem_buf):
                    self._mem_buf.extend(b"\x00" * (end_off - len(self._mem_buf)))
                self._mem_buf[phys_off:end_off] = mv
            else:
                assert self._fd is not None
                self._pwrite_locked(mv, phys_off)
            ext = LogicalBlockExtent(
                logical_id=int(logical_id),
                stripe_id=stripe_id,
                offset_in_stripe=off_in_stripe,
                byte_len=nbytes,
                physical_offset=phys_off,
                layer_id=int(layer_id),
                token_start=int(token_start),
                token_end=int(token_end),
                crc32=crc,
            )
            self._extents[int(logical_id)] = ext
            self._stripe_blocks.setdefault(stripe_id, []).append(int(logical_id))
            self._total_logical_bytes += nbytes
            return ext

    def put_blocks_coalesced(
        self,
        blocks: Sequence[tuple[int, bytes | bytearray | memoryview | np.ndarray]],
        *,
        layer_id: int = 0,
        tokens_per_block: int = DEFAULT_LOGICAL_BLOCK_TOKENS,
    ) -> list[PhysicalExtentOp]:
        """Pack and persist a batch of logical blocks via coalesced stripe `os.pwrite` ops.

        Instead of issuing `len(blocks)` separate syscalls, packs all blocks destined for
        each physical stripe into a single contiguous buffer and issues ONE `os.pwrite`
        per touched physical stripe.
        """
        if not blocks:
            return []
        with self._lock:
            stripe_staging: dict[int, tuple[int, bytearray, list[CoalescedBlockSlice]]] = {}
            for idx, (lid_raw, payload) in enumerate(blocks):
                lid = int(lid_raw)
                mv = memoryview(payload).cast("B")
                nbytes = len(mv)
                crc = zlib.crc32(mv) & 0xFFFFFFFF if self.verify_crc else 0
                stripe_id, off_in_stripe, phys_off = self._alloc_extent_locked(nbytes)
                ext = LogicalBlockExtent(
                    logical_id=lid,
                    stripe_id=stripe_id,
                    offset_in_stripe=off_in_stripe,
                    byte_len=nbytes,
                    physical_offset=phys_off,
                    layer_id=int(layer_id),
                    token_start=idx * tokens_per_block,
                    token_end=(idx + 1) * tokens_per_block,
                    crc32=crc,
                )
                self._extents[lid] = ext
                self._stripe_blocks.setdefault(stripe_id, []).append(lid)
                self._total_logical_bytes += nbytes

                if stripe_id not in stripe_staging:
                    stripe_staging[stripe_id] = (phys_off, bytearray(), [])
                base_off, buf, slices = stripe_staging[stripe_id]
                rel_off = phys_off - base_off
                if rel_off > len(buf):
                    buf.extend(b"\x00" * (rel_off - len(buf)))
                buf.extend(mv)
                slices.append(
                    CoalescedBlockSlice(
                        logical_id=lid,
                        rel_offset=rel_off,
                        byte_len=nbytes,
                        layer_id=int(layer_id),
                        expected_crc32=crc,
                    )
                )

            ops: list[PhysicalExtentOp] = []
            for stripe_id in sorted(stripe_staging.keys()):
                base_off, buf, slices = stripe_staging[stripe_id]
                if self.in_memory:
                    end_off = base_off + len(buf)
                    if end_off > len(self._mem_buf):
                        self._mem_buf.extend(b"\x00" * (end_off - len(self._mem_buf)))
                    self._mem_buf[base_off:end_off] = buf
                else:
                    assert self._fd is not None
                    self._pwrite_locked(buf, base_off)
                ops.append(
                    PhysicalExtentOp(
                        stripe_id=stripe_id,
                        file_offset=base_off,
                        byte_len=len(buf),
                        slices=tuple(slices),
                    )
                )
            return ops

    def plan_coalesced_reads(
        self,
        logical_ids: Sequence[int],
        *,
        max_gap_bytes: int = 64 * 1024,
        coalesce_full_stripe: bool = True,
    ) -> list[PhysicalExtentOp]:
        """Coalesce an arbitrary list of logical block IDs into minimal physical stripe reads.

        Uses O(1) amortized stripe-bucket grouping: all requested logical blocks living in
        the same physical stripe (or separated by `<= max_gap_bytes`) are merged into a
        single contiguous `PhysicalExtentOp` bounded by `self.stripe_bytes`.
        """
        if not logical_ids:
            return []

        buckets: dict[int, list[LogicalBlockExtent]] = {}
        for lid in logical_ids:
            ext = self._extents.get(int(lid))
            if ext is None:
                raise KeyError(f"Logical block ID {lid} not found in PhysicalStripeStore")
            buckets.setdefault(ext.stripe_id, []).append(ext)

        ops: list[PhysicalExtentOp] = []
        for stripe_id in sorted(buckets.keys()):
            exts = buckets[stripe_id]
            if len(exts) > 1:
                exts.sort(key=lambda e: e.offset_in_stripe)

            if coalesce_full_stripe:
                base_off = exts[0].physical_offset
                end_off = max(e.physical_offset + e.byte_len for e in exts)
                slices = tuple(
                    CoalescedBlockSlice(
                        logical_id=e.logical_id,
                        rel_offset=e.physical_offset - base_off,
                        byte_len=e.byte_len,
                        layer_id=e.layer_id,
                        expected_crc32=e.crc32,
                    )
                    for e in exts
                )
                ops.append(
                    PhysicalExtentOp(
                        stripe_id=stripe_id,
                        file_offset=base_off,
                        byte_len=end_off - base_off,
                        slices=slices,
                    )
                )
            else:
                cur_base = exts[0].physical_offset
                cur_end = cur_base + exts[0].byte_len
                cur_group: list[LogicalBlockExtent] = [exts[0]]
                for e in exts[1:]:
                    if e.physical_offset - cur_end <= max_gap_bytes:
                        cur_end = max(cur_end, e.physical_offset + e.byte_len)
                        cur_group.append(e)
                    else:
                        ops.append(
                            PhysicalExtentOp(
                                stripe_id=stripe_id,
                                file_offset=cur_base,
                                byte_len=cur_end - cur_base,
                                slices=tuple(
                                    CoalescedBlockSlice(
                                        logical_id=g.logical_id,
                                        rel_offset=g.physical_offset - cur_base,
                                        byte_len=g.byte_len,
                                        layer_id=g.layer_id,
                                        expected_crc32=g.crc32,
                                    )
                                    for g in cur_group
                                ),
                            )
                        )
                        cur_base = e.physical_offset
                        cur_end = cur_base + e.byte_len
                        cur_group = [e]
                ops.append(
                    PhysicalExtentOp(
                        stripe_id=stripe_id,
                        file_offset=cur_base,
                        byte_len=cur_end - cur_base,
                        slices=tuple(
                            CoalescedBlockSlice(
                                logical_id=g.logical_id,
                                rel_offset=g.physical_offset - cur_base,
                                byte_len=g.byte_len,
                                layer_id=g.layer_id,
                                expected_crc32=g.crc32,
                            )
                            for g in cur_group
                        ),
                    )
                )
        return ops

    def _pwrite_locked(self, data: bytes | bytearray | memoryview, offset: int) -> int:
        assert self._fd is not None
        if hasattr(os, "pwrite"):
            return os.pwrite(self._fd, data, offset)
        with self._io_lock:
            os.lseek(self._fd, offset, os.SEEK_SET)
            mv = memoryview(data).cast("B")
            total = 0
            while total < len(mv):
                w = os.write(self._fd, mv[total:])
                if w <= 0:
                    break
                total += w
            return total

    def _pread_safe(self, size: int, offset: int) -> bytes:
        assert self._fd is not None
        if hasattr(os, "pread"):
            return os.pread(self._fd, size, offset)
        with self._io_lock:
            os.lseek(self._fd, offset, os.SEEK_SET)
            chunks: list[bytes] = []
            rem = int(size)
            while rem > 0:
                chunk = os.read(self._fd, rem)
                if not chunk:
                    break
                chunks.append(chunk)
                rem -= len(chunk)
            return b"".join(chunks)

    def read_extent_bytes(self, op: PhysicalExtentOp) -> bytes:
        """Read a single coalesced `PhysicalExtentOp` from disk (`os.pread`) or memory."""
        if self.in_memory:
            return bytes(self._mem_buf[op.file_offset : op.file_offset + op.byte_len])
        assert self._fd is not None
        return self._pread_safe(op.byte_len, op.file_offset)

    def read_extent_into_buffer(self, op: PhysicalExtentOp, dst_buf: bytearray | memoryview | np.ndarray) -> int:
        """Read a coalesced `PhysicalExtentOp` directly into a pre-allocated host buffer (zero-copy `os.preadv`)."""
        n_req = op.byte_len
        if self.in_memory:
            mv = memoryview(self._mem_buf)[op.file_offset : op.file_offset + n_req]
            if isinstance(dst_buf, np.ndarray):
                dst_buf[:n_req] = np.frombuffer(mv, dtype=np.uint8)
            else:
                dst_buf[:n_req] = mv
            return n_req
        assert self._fd is not None
        if hasattr(os, "preadv"):
            target_mv = memoryview(dst_buf).cast("B")[:n_req]
            total = 0
            while total < n_req:
                r = os.preadv(self._fd, [target_mv[total:]], op.file_offset + total)
                if r <= 0:
                    break
                total += r
            return total
        raw = self._pread_safe(n_req, op.file_offset)
        n = len(raw)
        if isinstance(dst_buf, np.ndarray):
            dst_buf[:n] = np.frombuffer(raw, dtype=np.uint8)
        else:
            dst_buf[:n] = raw
        return n

    def restore_blocks_via_bank(
        self,
        logical_ids: Sequence[int],
        transfer_bank: CompletionOwnedTransferBank,
        *,
        dst_device_buf: Any = None,
        sync_at_end: bool = True,
    ) -> CoalescedTransferReceipt:
        """Execute extent-coalesced zero-copy `os.preadv` -> completion-owned pinned host -> GPU DMA restore."""
        t_start = time.perf_counter()
        ops = self.plan_coalesced_reads(logical_ids)
        io_sec = 0.0
        dma_sec = 0.0
        total_bytes = 0
        dst_cursor = 0

        for op in ops:
            slot = transfer_bank.acquire_slot(owner_tag=f"stripe_{op.stripe_id}")
            t_io0 = time.perf_counter()
            if slot._host_np_view is not None:
                n = self.read_extent_into_buffer(op, slot._host_np_view)
                slot.valid_bytes = n
            else:
                raw = self.read_extent_bytes(op)
                n = slot.copy_from_host_bytes(raw)
            io_sec += time.perf_counter() - t_io0

            t_dma0 = time.perf_counter()
            transfer_bank.submit_h2d(
                slot,
                nbytes=n,
                dst_device_tensor=dst_device_buf,
                dst_offset=dst_cursor,
            )
            dma_sec += time.perf_counter() - t_dma0
            dst_cursor += n
            total_bytes += n
            # Slot remains IN_FLIGHT_H2D until its owned event completes or it is recycled

        if sync_at_end:
            t_sync0 = time.perf_counter()
            transfer_bank.synchronize_all()
            dma_sec += time.perf_counter() - t_sync0

        total_sec = max(time.perf_counter() - t_start, 1e-9)
        phys_ops = max(1, len(ops))
        return CoalescedTransferReceipt(
            logical_block_count=len(logical_ids),
            physical_op_count=len(ops),
            coalescing_ratio=len(logical_ids) / float(phys_ops),
            bytes_transferred=total_bytes,
            io_ms=io_sec * 1000.0,
            dma_ms=dma_sec * 1000.0,
            total_ms=total_sec * 1000.0,
            achieved_gbps=(total_bytes / 1e9) / total_sec,
            bank_allocations=transfer_bank.stats["allocations_total"],
            bank_slot_reuses=transfer_bank.stats["slot_reuses"],
        )


# ===========================================================================
# KVH-296 (Range): Completion-Owned GPU Transfer Bank
# ===========================================================================
class SlotState(str, Enum):
    FREE = "free"
    HOST_FILLING = "host_filling"
    IN_FLIGHT_H2D = "in_flight_h2d"
    IN_FLIGHT_D2H = "in_flight_d2h"
    COMPLETED = "completed"


@dataclass
class TransferBankSlot:
    """Single pre-allocated pinned-host + GPU staging slot that owns its completion event."""

    slot_id: int
    slot_bytes: int
    host_buf: Any
    device_buf: Any
    event: Any
    use_cuda: bool
    state: SlotState = SlotState.FREE
    owner_tag: str | None = None
    valid_bytes: int = 0
    generation: int = 0
    _host_np_view: np.ndarray | None = field(default=None, repr=False)

    def copy_from_host_bytes(self, data: bytes | bytearray | memoryview | np.ndarray) -> int:
        """Copy raw bytes into this slot's pre-allocated pinned host buffer (zero new pinning)."""
        if isinstance(data, np.ndarray):
            src_u8 = np.ascontiguousarray(data.view(np.uint8).ravel())
            n = int(src_u8.size)
        else:
            src_u8 = np.frombuffer(data, dtype=np.uint8)
            n = int(src_u8.size)
        if n > self.slot_bytes:
            raise ValueError(f"Payload {n} B exceeds transfer bank slot capacity {self.slot_bytes} B")
        if self._host_np_view is not None:
            self._host_np_view[:n] = src_u8
        else:
            self.host_buf[:n] = src_u8
        self.valid_bytes = n
        return n


class CompletionOwnedTransferBank:
    """Pre-allocated pinned-host + GPU transfer bank with completion-owned slot lifecycle.

    Guarantees:
      - Zero per-object `cudaMalloc` or `cudaHostAlloc` after initialization (`allocations_total == num_slots`).
      - Each slot owns its CUDA Event (or CPU completion flag), preventing the modulo-rotation
        overwrite race when `num_stripes > num_slots`.
      - Strict `ZERO_TORCH_OK` on CPU; lazy `import torch` only when `use_cuda=True`.
    """

    def __init__(
        self,
        *,
        num_slots: int = DEFAULT_BANK_SLOTS,
        slot_bytes: int = DEFAULT_STRIPE_BYTES,
        device: Any = None,
        use_cuda: bool = False,
    ) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        if slot_bytes <= 0:
            raise ValueError(f"slot_bytes must be positive, got {slot_bytes}")

        self.num_slots = int(num_slots)
        self.slot_bytes = int(slot_bytes)
        self.use_cuda = bool(use_cuda)
        self.device = device
        self._dma_stream: Any = None
        self._next_idx: int = 0
        self._slots: list[TransferBankSlot] = []
        self._stats: dict[str, int] = {
            "allocations_total": 0,
            "h2d_submissions": 0,
            "d2h_submissions": 0,
            "bytes_h2d": 0,
            "bytes_d2h": 0,
            "slot_reuses": 0,
            "event_waits": 0,
            "completions": 0,
        }

        if self.use_cuda:
            import torch

            dev = torch.device("cuda") if device is None else torch.device(device)
            self.device = dev
            self._dma_stream = torch.cuda.Stream(device=dev)
            for i in range(self.num_slots):
                h_buf = torch.empty(self.slot_bytes, dtype=torch.uint8, pin_memory=True)
                d_buf = torch.empty(self.slot_bytes, dtype=torch.uint8, device=dev)
                ev = torch.cuda.Event()
                self._slots.append(
                    TransferBankSlot(
                        slot_id=i,
                        slot_bytes=self.slot_bytes,
                        host_buf=h_buf,
                        device_buf=d_buf,
                        event=ev,
                        use_cuda=True,
                        _host_np_view=h_buf.numpy(),
                    )
                )
                self._stats["allocations_total"] += 1
        else:
            for i in range(self.num_slots):
                h_buf = np.empty(self.slot_bytes, dtype=np.uint8)
                d_buf = np.empty(self.slot_bytes, dtype=np.uint8)
                ev = threading.Event()
                ev.set()
                self._slots.append(
                    TransferBankSlot(
                        slot_id=i,
                        slot_bytes=self.slot_bytes,
                        host_buf=h_buf,
                        device_buf=d_buf,
                        event=ev,
                        use_cuda=False,
                        _host_np_view=h_buf,
                    )
                )
                self._stats["allocations_total"] += 1

    @property
    def total_pinned_host_bytes(self) -> int:
        return self.num_slots * self.slot_bytes

    @property
    def total_device_vram_bytes(self) -> int:
        return self.num_slots * self.slot_bytes

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    @property
    def slots(self) -> tuple[TransferBankSlot, ...]:
        return tuple(self._slots)

    def acquire_slot(self, owner_tag: str | None = None) -> TransferBankSlot:
        """Acquire the next bank slot, waiting on its owned completion event if still in-flight."""
        slot = self._slots[self._next_idx]
        self._next_idx = (self._next_idx + 1) % self.num_slots

        if slot.state in (SlotState.IN_FLIGHT_H2D, SlotState.IN_FLIGHT_D2H):
            self._wait_slot_host(slot)
            slot.state = SlotState.COMPLETED
            self._stats["completions"] += 1

        if slot.generation > 0:
            self._stats["slot_reuses"] += 1
        slot.generation += 1
        slot.owner_tag = owner_tag
        slot.valid_bytes = 0
        slot.state = SlotState.HOST_FILLING
        return slot

    def _wait_slot_host(self, slot: TransferBankSlot) -> None:
        self._stats["event_waits"] += 1
        if slot.use_cuda:
            slot.event.synchronize()
        else:
            slot.event.wait()

    def submit_h2d(
        self,
        slot: TransferBankSlot,
        *,
        nbytes: int | None = None,
        dst_device_tensor: Any = None,
        dst_offset: int = 0,
    ) -> TransferBankSlot:
        """Launch async pinned-host -> GPU DMA for `slot` and record its owned completion event."""
        n = slot.valid_bytes if nbytes is None else int(nbytes)
        if n < 0 or n > slot.slot_bytes:
            raise ValueError(f"Invalid H2D nbytes={n} for slot_bytes={slot.slot_bytes}")

        if slot.use_cuda:
            import torch

            with torch.cuda.stream(self._dma_stream):
                if dst_device_tensor is not None:
                    dst_device_tensor[dst_offset : dst_offset + n].copy_(
                        slot.host_buf[:n], non_blocking=True
                    )
                else:
                    slot.device_buf[:n].copy_(slot.host_buf[:n], non_blocking=True)
                slot.event.record(self._dma_stream)
        else:
            slot.event.clear()
            if dst_device_tensor is not None:
                dst_device_tensor[dst_offset : dst_offset + n] = slot.host_buf[:n]
            else:
                slot.device_buf[:n] = slot.host_buf[:n]
            slot.event.set()

        slot.valid_bytes = n
        slot.state = SlotState.IN_FLIGHT_H2D
        self._stats["h2d_submissions"] += 1
        self._stats["bytes_h2d"] += n
        return slot

    def submit_d2h(
        self,
        slot: TransferBankSlot,
        src_device_tensor: Any,
        *,
        nbytes: int,
        src_offset: int = 0,
    ) -> TransferBankSlot:
        """Launch async GPU -> pinned-host DMA for `slot` and record its owned completion event."""
        n = int(nbytes)
        if n < 0 or n > slot.slot_bytes:
            raise ValueError(f"Invalid D2H nbytes={n} for slot_bytes={slot.slot_bytes}")

        if slot.use_cuda:
            import torch

            with torch.cuda.stream(self._dma_stream):
                slot.host_buf[:n].copy_(
                    src_device_tensor[src_offset : src_offset + n], non_blocking=True
                )
                slot.event.record(self._dma_stream)
        else:
            slot.event.clear()
            slot.host_buf[:n] = src_device_tensor[src_offset : src_offset + n]
            slot.event.set()

        slot.valid_bytes = n
        slot.state = SlotState.IN_FLIGHT_D2H
        self._stats["d2h_submissions"] += 1
        self._stats["bytes_d2h"] += n
        return slot

    def wait_slot_on_stream(self, slot: TransferBankSlot, compute_stream: Any = None) -> None:
        """Make `compute_stream` wait on `slot`'s owned CUDA event without stalling host CPU."""
        if slot.use_cuda:
            import torch

            stream = torch.cuda.current_stream(self.device) if compute_stream is None else compute_stream
            stream.wait_event(slot.event)
        else:
            slot.event.wait()

    def release_slot(self, slot: TransferBankSlot) -> None:
        """Wait for `slot`'s owned completion event (if in-flight) and transition to FREE."""
        if slot.state in (SlotState.IN_FLIGHT_H2D, SlotState.IN_FLIGHT_D2H):
            self._wait_slot_host(slot)
            self._stats["completions"] += 1
        slot.state = SlotState.FREE
        slot.owner_tag = None

    def synchronize_all(self) -> None:
        """Wait for all in-flight slots to complete and mark them FREE."""
        for slot in self._slots:
            if slot.state in (SlotState.IN_FLIGHT_H2D, SlotState.IN_FLIGHT_D2H):
                self._wait_slot_host(slot)
                self._stats["completions"] += 1
                slot.state = SlotState.FREE


# ===========================================================================
# KVH-297 (RequestOrderPIC): Contiguous-Span Overlay Repair + Order Audit
# ===========================================================================
@dataclass(frozen=True)
class FileBoundary:
    """Token interval `[start_tok, end_tok)` belonging to a single mounted repo file."""

    file_id: str
    start_tok: int
    end_tok: int


@dataclass(frozen=True)
class ContiguousRepairSpan:
    """Canonical contiguous, block/file-aligned `.kvlayer` overlay span over immutable `.kvimage`."""

    start_tok: int
    end_tok: int
    block_start: int
    block_end: int
    file_ids: tuple[str, ...] = ()
    is_overlay: bool = True

    @property
    def num_tokens(self) -> int:
        return self.end_tok - self.start_tok

    @property
    def num_blocks(self) -> int:
        return self.block_end - self.block_start


@dataclass(frozen=True)
class ContiguousRepairPlan:
    """Immutable, order-invariant `.kvlayer` repair plan over a read-only `.kvimage` base."""

    base_kvimage_digest: str
    total_tokens: int
    block_size: int
    input_scattered_count: int
    spans: tuple[ContiguousRepairSpan, ...]
    plan_digest: str

    @property
    def total_repaired_tokens(self) -> int:
        return sum(s.num_tokens for s in self.spans)

    @property
    def num_spans(self) -> int:
        return len(self.spans)


class ContiguousSpanRepairPlanner:
    """Converts scattered token-level top-k repair indices into canonical contiguous `.kvlayer` spans.

    Prevents the cross-request-order answer drift observed with scattered in-place token
    patching by enforcing two invariants:
      1. The base `.kvimage` is strictly immutable (never mutated across requests).
      2. Scattered repair indices are canonicalized into sorted, disjoint, block-aligned
         (and optionally file-aligned) contiguous `.kvlayer` overlay spans, so the repaired
         KV state is a pure function of `(base_kvimage, target_span_set)` — 100% invariant
         to request arrival order.
    """

    def __init__(
        self,
        *,
        total_tokens: int,
        block_size: int = DEFAULT_LOGICAL_BLOCK_TOKENS,
        base_kvimage_digest: str = "",
        file_boundaries: Sequence[FileBoundary] = (),
        align_to_file_boundaries: bool = False,
        coalesce_gap_blocks: int = 0,
    ) -> None:
        if total_tokens <= 0:
            raise ValueError(f"total_tokens must be positive, got {total_tokens}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.total_tokens = int(total_tokens)
        self.block_size = int(block_size)
        self.base_kvimage_digest = str(base_kvimage_digest or "sha256:immutable-base")
        self.file_boundaries = tuple(sorted(file_boundaries, key=lambda f: (f.start_tok, f.end_tok)))
        self.align_to_file_boundaries = bool(align_to_file_boundaries)
        self.coalesce_gap_blocks = max(0, int(coalesce_gap_blocks))

    def plan(self, scattered_token_indices: Sequence[int]) -> ContiguousRepairPlan:
        """Convert arbitrary/unordered scattered token indices into a canonical contiguous plan."""
        valid = sorted({int(t) for t in scattered_token_indices if 0 <= int(t) < self.total_tokens})
        if not valid:
            digest = self._compute_plan_digest(())
            return ContiguousRepairPlan(
                base_kvimage_digest=self.base_kvimage_digest,
                total_tokens=self.total_tokens,
                block_size=self.block_size,
                input_scattered_count=len(scattered_token_indices),
                spans=(),
                plan_digest=digest,
            )

        # Map each dirty token to a block interval [b0, b1) (or enclosing file interval)
        raw_intervals: list[tuple[int, int]] = []
        for tok in valid:
            blk = tok // self.block_size
            s_tok = blk * self.block_size
            e_tok = min(self.total_tokens, (blk + 1) * self.block_size)
            if self.align_to_file_boundaries and self.file_boundaries:
                for fb in self.file_boundaries:
                    if fb.start_tok <= tok < fb.end_tok:
                        s_tok = min(s_tok, (fb.start_tok // self.block_size) * self.block_size)
                        e_tok = min(
                            self.total_tokens,
                            max(
                                e_tok,
                                ((fb.end_tok + self.block_size - 1) // self.block_size) * self.block_size,
                            ),
                        )
                        break
            raw_intervals.append((s_tok, e_tok))

        # Sort and coalesce overlapping / adjacent / within-gap spans
        raw_intervals.sort()
        max_gap_toks = self.coalesce_gap_blocks * self.block_size
        merged: list[list[int]] = [[raw_intervals[0][0], raw_intervals[0][1]]]
        for s_tok, e_tok in raw_intervals[1:]:
            if s_tok <= merged[-1][1] + max_gap_toks:
                merged[-1][1] = max(merged[-1][1], e_tok)
            else:
                merged.append([s_tok, e_tok])

        spans: list[ContiguousRepairSpan] = []
        for s_tok, e_tok in merged:
            touched_files = tuple(
                fb.file_id
                for fb in self.file_boundaries
                if fb.start_tok < e_tok and fb.end_tok > s_tok
            )
            spans.append(
                ContiguousRepairSpan(
                    start_tok=s_tok,
                    end_tok=e_tok,
                    block_start=s_tok // self.block_size,
                    block_end=(e_tok + self.block_size - 1) // self.block_size,
                    file_ids=touched_files,
                    is_overlay=True,
                )
            )

        spans_tuple = tuple(spans)
        return ContiguousRepairPlan(
            base_kvimage_digest=self.base_kvimage_digest,
            total_tokens=self.total_tokens,
            block_size=self.block_size,
            input_scattered_count=len(scattered_token_indices),
            spans=spans_tuple,
            plan_digest=self._compute_plan_digest(spans_tuple),
        )

    def _compute_plan_digest(self, spans: tuple[ContiguousRepairSpan, ...]) -> str:
        h = hashlib.sha256()
        h.update(self.base_kvimage_digest.encode("utf-8"))
        for sp in spans:
            h.update(f"|{sp.start_tok}:{sp.end_tok}:{sp.block_start}:{sp.block_end}".encode("utf-8"))
        return h.hexdigest()[:32]

    @staticmethod
    def apply_overlay_np(
        immutable_base_kv: np.ndarray,
        plan: ContiguousRepairPlan,
        recomputed_kv_fn: Callable[[int, int], np.ndarray],
    ) -> np.ndarray:
        """Apply contiguous `.kvlayer` overlay spans without ever mutating `immutable_base_kv`.

        Returns a fresh overlay-composed view/copy where `immutable_base_kv` remains bit-exact.
        """
        out = np.array(immutable_base_kv, copy=True)
        for sp in plan.spans:
            patch = recomputed_kv_fn(sp.start_tok, sp.end_tok)
            out[sp.start_tok : sp.end_tok] = patch
        return out


@dataclass(frozen=True)
class OrderInvarianceReport:
    """Result of evaluating multi-agent queries across `num_permutations` request orders."""

    arm_name: str
    num_queries: int
    num_permutations: int
    total_evals: int
    drifted_queries: int
    order_drift_pct: float
    per_permutation_accuracy: tuple[float, ...]
    mean_accuracy: float
    min_accuracy: float
    max_accuracy: float
    base_kvimage_mutated: bool
    drifted_query_ids: tuple[str, ...] = ()


class RequestOrderInvarianceAudit:
    """Shuffles multi-agent query permutations over the same mounted repo and measures drift %."""

    def __init__(self, *, seed: int = 20261203) -> None:
        self.seed = int(seed)

    def generate_permutations(
        self,
        query_ids: Sequence[str],
        num_permutations: int = 4,
    ) -> list[list[str]]:
        """Generate `num_permutations` distinct deterministic request-order permutations."""
        base = list(query_ids)
        if len(base) <= 1 or num_permutations <= 1:
            return [base]

        perms: list[list[str]] = [list(base)]
        if num_permutations >= 2:
            rev = list(reversed(base))
            if rev not in perms:
                perms.append(rev)

        rng = random.Random(self.seed)
        attempts = 0
        while len(perms) < num_permutations and attempts < 64:
            cand = list(base)
            rng.shuffle(cand)
            if cand not in perms:
                perms.append(cand)
            attempts += 1
        return perms

    def run_audit(
        self,
        *,
        arm_name: str,
        queries: Sequence[Mapping[str, Any]],
        eval_permutation_fn: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, tuple[str, bool]]],
        num_permutations: int = 4,
        base_digest_fn: Callable[[], str] | None = None,
    ) -> OrderInvarianceReport:
        """Run `eval_permutation_fn` across `num_permutations` request orders and score drift %.

        `eval_permutation_fn(ordered_queries)` must return `{query_id: (normalized_answer, is_correct)}`.
        """
        q_by_id = {str(q["id"]): q for q in queries}
        q_ids = [str(q["id"]) for q in queries]
        perms = self.generate_permutations(q_ids, num_permutations=num_permutations)

        digest_before = base_digest_fn() if base_digest_fn is not None else None
        answers_by_qid: dict[str, list[str]] = {qid: [] for qid in q_ids}
        perm_accs: list[float] = []

        for perm in perms:
            ordered = [q_by_id[qid] for qid in perm]
            res = eval_permutation_fn(ordered)
            correct_cnt = 0
            for qid in q_ids:
                ans, ok = res[qid]
                answers_by_qid[qid].append(str(ans).strip())
                if ok:
                    correct_cnt += 1
            perm_accs.append(correct_cnt / max(1, len(q_ids)))

        digest_after = base_digest_fn() if base_digest_fn is not None else None
        mutated = bool(digest_before is not None and digest_after != digest_before)

        drifted_ids = tuple(
            qid for qid in q_ids if len(set(answers_by_qid[qid])) > 1
        )
        drift_pct = 100.0 * len(drifted_ids) / max(1, len(q_ids))
        mean_acc = sum(perm_accs) / max(1, len(perm_accs))

        return OrderInvarianceReport(
            arm_name=arm_name,
            num_queries=len(q_ids),
            num_permutations=len(perms),
            total_evals=len(q_ids) * len(perms),
            drifted_queries=len(drifted_ids),
            order_drift_pct=round(drift_pct, 4),
            per_permutation_accuracy=tuple(round(a, 4) for a in perm_accs),
            mean_accuracy=round(mean_acc, 4),
            min_accuracy=round(min(perm_accs), 4) if perm_accs else 0.0,
            max_accuracy=round(max(perm_accs), 4) if perm_accs else 0.0,
            base_kvimage_mutated=mutated,
            drifted_query_ids=drifted_ids,
        )
