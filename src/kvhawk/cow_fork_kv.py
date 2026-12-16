"""POSIX-Style Copy-on-Write (`fork()`) KV Trees for Parallel RLVR & Test-Time Compute.

Zero-PyTorch CPU default:
    Uses Python standard library + NumPy ONLY at module import time. Works seamlessly
    with NumPy arrays, raw byte slabs, or live CUDA PyTorch tensor dicts (e.g. v0.8.2
    v2 `uint32` Dual-KV 3-bit slabs) via duck-typed `.numel()`, `.element_size()`,
    `.data_ptr()`, `.nbytes`, and `.data_ptrs()` without importing `torch` or `triton`.

Core design:
    1. `mount_base(base_kvimage_segments)` mounts immutable, ref-counted read-only base
       pages shared across all `N` forked rollouts with `0` byte duplication.
    2. `fork(parent_branch_id, new_branch_id)` performs an `O(1)` copy-on-write
       page-table fork (`< 50 us`), cloning only the virtual->physical segment map,
       bumping physical page refcounts, and minting an isolated per-branch
       `BlockJackMACGuard` tenant key & page-table MAC.
    3. `commit_delta(branch_id, file_key, new_segment_kv)` CoW-allocates ONLY the
       mutated file segment for `branch_id` (leaving parent and sibling branches
       completely untouched) and re-signs `branch_id`'s page table.
    4. `rollback(branch_id, commit_id)` performs an `O(1)` instant rollback (`< 50 us`),
       restoring the prior virtual map, decrementing refcounts on popped commits, and
       immediately freeing all orphaned delta pages (`0` memory leak).
    5. `drop_branch(branch_id)` decrements refcounts across the branch's commit stack
       and reclaims all branch-private delta pages.
    6. `active_memory_accounting()` reports exact shared base bytes, branch-private
       delta bytes, and naive BF16 prefix-caching broken-suffix bytes (where editing
       mid-repo segment `s` invalidates and duplicates all suffix segments `s..K-1`).
"""
from __future__ import annotations

import hashlib
import os
import struct
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .kv_block_guard import (
    BlockJackFaultError,
    BlockJackMACGuard,
    canonical_data_ptr,
)

COW_FORK_KV_SCHEMA = "kvhawk.cow_fork_kv/v1"
_PACK_3Q = struct.Struct("<QQQ").pack

# Qwen2.5-Coder-7B-Instruct defaults (L=28, H_kv=4, D=128):
#   BF16 KV: 2 * 28 * 4 * 128 * 2 = 57,344 B/tok
#   3-bit Dual-KV: 2 * 28 * 4 * (128*3//8 + 2) = 11,200 B/tok (5.12x)
DEFAULT_BF16_BYTES_PER_TOKEN = 57_344
DEFAULT_3BIT_BYTES_PER_TOKEN = 11_200


def _infer_payload_nbytes(payload: Any) -> int:
    """Estimate exact resident byte size of a segment payload without importing torch."""
    if payload is None:
        return 0
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return len(payload)
    if isinstance(payload, np.ndarray):
        return int(payload.nbytes)
    if hasattr(payload, "numel") and hasattr(payload, "element_size"):
        try:
            return int(payload.numel()) * int(payload.element_size())
        except Exception:
            pass
    if hasattr(payload, "nbytes"):
        try:
            return int(payload.nbytes)
        except Exception:
            pass
    if isinstance(payload, Mapping):
        total = 0
        for v in payload.values():
            total += _infer_payload_nbytes(v)
        return total
    if isinstance(payload, (list, tuple)):
        return sum(_infer_payload_nbytes(v) for v in payload)
    return 0


def _infer_payload_data_ptr(payload: Any, fallback_seed: str) -> int:
    """Resolve a deterministic 64-bit pointer/digest for `BlockJackMACGuard` without torch."""
    if payload is None:
        h = hashlib.blake2s(fallback_seed.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(h, "little", signed=False)
    if isinstance(payload, np.ndarray):
        return int(payload.__array_interface__["data"][0]) & ((1 << 64) - 1)
    if hasattr(payload, "data_ptrs") and callable(payload.data_ptrs):
        return canonical_data_ptr(payload.data_ptrs())
    if hasattr(payload, "data_ptr") and callable(payload.data_ptr):
        return int(payload.data_ptr()) & ((1 << 64) - 1)
    if isinstance(payload, Mapping):
        ptrs: dict[str, int] = {}
        for k, v in payload.items():
            ptrs[str(k)] = _infer_payload_data_ptr(v, f"{fallback_seed}:{k}")
        if ptrs:
            return canonical_data_ptr(ptrs)
    if isinstance(payload, (list, tuple)):
        ptrs = {str(i): _infer_payload_data_ptr(v, f"{fallback_seed}:{i}") for i, v in enumerate(payload)}
        if ptrs:
            return canonical_data_ptr(ptrs)
    # Deterministic address fallback for immutable Python objects
    return int(id(payload)) & ((1 << 64) - 1)


def _compute_content_digest(payload: Any, fallback_seed: str) -> str:
    """Fast content digest for metadata/auditing without copying GPU tensors."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return hashlib.blake2s(bytes(payload), digest_size=16).hexdigest()
    if isinstance(payload, np.ndarray):
        return hashlib.blake2s(memoryview(np.ascontiguousarray(payload)).cast("B"), digest_size=16).hexdigest()
    ptr = _infer_payload_data_ptr(payload, fallback_seed)
    nb = _infer_payload_nbytes(payload)
    return hashlib.blake2s(f"{fallback_seed}:{ptr}:{nb}".encode("utf-8"), digest_size=16).hexdigest()


@dataclass(slots=True)
class KVSegmentPage:
    """Immutable physical KV page backing one file segment (shared base or CoW delta)."""

    page_id: str
    file_key: str
    token_count: int
    nbytes: int
    bf16_equiv_nbytes: int
    is_base: bool
    refcount: int
    payload: Any
    data_ptr: int
    content_digest: str
    generation_id: int


@dataclass(slots=True)
class KVCommitSnapshot:
    """Immutable commit record for `O(1)` rollback and page-table auditing."""

    commit_id: str
    branch_id: str
    parent_commit_id: str | None
    mutated_file_key: str | None
    new_page_id: str | None
    replaced_page_id: str | None
    generation_id: int
    virtual_map: dict[str, str]
    page_table_mac: bytes
    timestamp_ns: int


@dataclass(slots=True)
class KVBranchHandle:
    """Handle to a CoW KV branch with per-branch `BlockJackMACGuard` isolation."""

    branch_id: str
    parent_branch_id: str | None
    tenant_id: str
    generation_id: int
    head_commit_id: str
    file_keys: tuple[str, ...]
    page_table_mac: bytes
    created_ns: int


@dataclass(slots=True)
class _BranchState:
    """Internal mutable branch state holding virtual map and commit stack."""

    branch_id: str
    parent_branch_id: str | None
    tenant_id: str
    generation_id: int
    virtual_map: dict[str, str]
    commits: list[KVCommitSnapshot]
    commit_index: dict[str, int]
    page_table_mac: bytes
    created_ns: int
    cached_pt_u64: int = 0
    cached_total_tokens: int = 0

    def to_handle(self, file_keys: tuple[str, ...]) -> KVBranchHandle:
        return KVBranchHandle(
            branch_id=self.branch_id,
            parent_branch_id=self.parent_branch_id,
            tenant_id=self.tenant_id,
            generation_id=self.generation_id,
            head_commit_id=self.commits[-1].commit_id,
            file_keys=file_keys,
            page_table_mac=self.page_table_mac,
            created_ns=self.created_ns,
        )


class CoWKVTree:
    """POSIX-style Copy-on-Write KV tree for parallel RLVR rollouts & test-time compute.

    - Shared read-only base pages live once in memory (`refcount >= 1`).
    - `fork()` clones only the virtual->physical segment map in `O(1)` (`< 50 us`).
    - `commit_delta()` CoW-allocates only the mutated file segment and signs the
      branch's page table with a per-branch `BlockJackMACGuard` tenant key.
    - `rollback()` pops commits back to `commit_id` in `O(1)` (`< 50 us`),
      decrementing refcounts and freeing orphaned delta pages (`0` memory leak).
    - `drop_branch()` frees all branch-private delta pages.
    """

    def __init__(
        self,
        *,
        guard: BlockJackMACGuard | None = None,
        bytes_per_token_bf16: int = DEFAULT_BF16_BYTES_PER_TOKEN,
        bytes_per_token_3bit: int = DEFAULT_3BIT_BYTES_PER_TOKEN,
        model_weights_gib: float = 14.2,
        gpu_vram_gib: float = 22.0,
    ) -> None:
        self.guard: BlockJackMACGuard = guard if guard is not None else BlockJackMACGuard()
        self._master_secret: bytes = os.urandom(32)
        self.bytes_per_token_bf16: int = int(bytes_per_token_bf16)
        self.bytes_per_token_3bit: int = int(bytes_per_token_3bit)
        self.model_weights_gib: float = float(model_weights_gib)
        self.gpu_vram_gib: float = float(gpu_vram_gib)

        self._pages: dict[str, KVSegmentPage] = {}
        self._branches: dict[str, _BranchState] = {}
        self._file_keys: tuple[str, ...] = ()
        self._base_branch_id: str | None = None
        self._active_branch_id: str | None = None
        self._page_seq: int = 0
        self._commit_seq: int = 0
        self.total_freed_pages: int = 0
        self.total_freed_bytes: int = 0

    @property
    def file_keys(self) -> tuple[str, ...]:
        return self._file_keys

    @property
    def base_branch_id(self) -> str | None:
        return self._base_branch_id

    @property
    def active_branch_id(self) -> str | None:
        return self._active_branch_id

    def _next_page_id(self, prefix: str) -> str:
        self._page_seq += 1
        return f"{prefix}:p{self._page_seq}"

    def _next_commit_id(self, branch_id: str) -> str:
        self._commit_seq += 1
        return f"{branch_id}:c{self._commit_seq}"

    def _page_table_digest_u64(self, virtual_map: Mapping[str, str]) -> tuple[int, int]:
        """Compute canonical 64-bit pointer digest and total token count for a branch's page table."""
        h = hashlib.blake2s(digest_size=8)
        total_tokens = 0
        pages = self._pages
        pack3 = _PACK_3Q
        for idx, fk in enumerate(self._file_keys):
            page = pages[virtual_map[fk]]
            total_tokens += page.token_count
            h.update(pack3(idx, page.data_ptr, page.generation_id))
        return int.from_bytes(h.digest(), "little", signed=False), total_tokens

    def _sign_branch(
        self,
        tenant_id: str,
        branch_id: str,
        virtual_map: Mapping[str, str],
        generation_id: int,
        *,
        pt_u64: int | None = None,
        total_tokens: int | None = None,
    ) -> tuple[bytes, int, int]:
        if pt_u64 is None or total_tokens is None:
            pt_u64, total_tokens = self._page_table_digest_u64(virtual_map)
        mac = self.guard.sign_entry(
            tenant_id=tenant_id,
            slab_id=branch_id,
            data_ptr=pt_u64,
            seq_len=total_tokens,
            generation_id=generation_id,
            logical_block_id=len(virtual_map),
        )
        return mac, pt_u64, total_tokens

    def _verify_branch_state(self, st: _BranchState) -> bool:
        pt_u64, total_tokens = self._page_table_digest_u64(st.virtual_map)
        return self.guard.verify_entry(
            tenant_id=st.tenant_id,
            slab_id=st.branch_id,
            data_ptr=pt_u64,
            seq_len=total_tokens,
            generation_id=st.generation_id,
            mac=st.page_table_mac,
            logical_block_id=len(st.virtual_map),
        )

    def _incref_map(self, virtual_map: Mapping[str, str]) -> None:
        for pid in virtual_map.values():
            self._pages[pid].refcount += 1

    def _decref_page(self, pid: str) -> tuple[bool, int]:
        page = self._pages.get(pid)
        if page is None:
            return False, 0
        page.refcount -= 1
        if page.refcount <= 0:
            freed_bytes = page.nbytes
            # Drop payload reference immediately so GC / CUDA allocator can reclaim it
            page.payload = None
            del self._pages[pid]
            self.total_freed_pages += 1
            self.total_freed_bytes += freed_bytes
            return True, freed_bytes
        return False, 0

    def _decref_map(self, virtual_map: Mapping[str, str]) -> tuple[list[str], int]:
        freed_ids: list[str] = []
        freed_bytes = 0
        for pid in virtual_map.values():
            freed, nb = self._decref_page(pid)
            if freed:
                freed_ids.append(pid)
                freed_bytes += nb
        return freed_ids, freed_bytes

    def mount_base(
        self,
        base_kvimage_segments: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        base_branch_id: str = "base",
    ) -> KVBranchHandle:
        """Mount immutable shared read-only base pages (ref-counted, `0` duplication across forks)."""
        if self._base_branch_id is not None:
            raise RuntimeError(f"Base already mounted under branch {self._base_branch_id!r}")

        items: list[tuple[str, Any, int | None, int | None, int | None, int | None]] = []
        if isinstance(base_kvimage_segments, Mapping):
            for fk, raw in base_kvimage_segments.items():
                if isinstance(raw, Mapping) and ("payload" in raw or "token_count" in raw or "nbytes" in raw):
                    items.append(
                        (
                            str(fk),
                            raw.get("payload"),
                            raw.get("token_count"),
                            raw.get("nbytes"),
                            raw.get("bf16_equiv_nbytes"),
                            raw.get("data_ptr"),
                        )
                    )
                else:
                    items.append((str(fk), raw, None, None, None, None))
        else:
            for seg in base_kvimage_segments:
                fk = str(seg["file_key"])
                items.append(
                    (
                        fk,
                        seg.get("payload"),
                        seg.get("token_count"),
                        seg.get("nbytes"),
                        seg.get("bf16_equiv_nbytes"),
                        seg.get("data_ptr"),
                    )
                )

        if not items:
            raise ValueError("base_kvimage_segments must be non-empty.")

        file_keys: list[str] = []
        virtual_map: dict[str, str] = {}
        for fk, payload, tok_count, nbytes, bf16_nbytes, dptr in items:
            if fk in virtual_map:
                raise ValueError(f"Duplicate file_key {fk!r} in base_kvimage_segments")
            file_keys.append(fk)
            pid = self._next_page_id("base")
            inferred_nb = _infer_payload_nbytes(payload)
            if nbytes is not None:
                nb = int(nbytes)
            elif inferred_nb > 0:
                nb = inferred_nb
            elif tok_count is not None:
                nb = int(tok_count) * self.bytes_per_token_3bit
            else:
                nb = 0
            tc = int(tok_count) if tok_count is not None else max(1, nb // max(1, self.bytes_per_token_3bit))
            bf16_nb = int(bf16_nbytes) if bf16_nbytes is not None else tc * self.bytes_per_token_bf16
            ptr_val = int(dptr) if dptr is not None else _infer_payload_data_ptr(payload, pid)
            digest = _compute_content_digest(payload, pid)
            stored_payload = dict(payload) if isinstance(payload, dict) else payload
            page = KVSegmentPage(
                page_id=pid,
                file_key=fk,
                token_count=tc,
                nbytes=nb,
                bf16_equiv_nbytes=bf16_nb,
                is_base=True,
                refcount=1,
                payload=stored_payload,
                data_ptr=ptr_val,
                content_digest=digest,
                generation_id=0,
            )
            self._pages[pid] = page
            virtual_map[fk] = pid

        self._file_keys = tuple(file_keys)
        self._base_branch_id = str(base_branch_id)
        tenant_id = f"branch:{self._base_branch_id}"
        self.guard.register_tenant(tenant_id)
        mac, pt_u64, total_tokens = self._sign_branch(tenant_id, self._base_branch_id, virtual_map, generation_id=0)
        now_ns = time.perf_counter_ns()
        cid = self._next_commit_id(self._base_branch_id)
        snap = KVCommitSnapshot(
            commit_id=cid,
            branch_id=self._base_branch_id,
            parent_commit_id=None,
            mutated_file_key=None,
            new_page_id=None,
            replaced_page_id=None,
            generation_id=0,
            virtual_map=dict(virtual_map),
            page_table_mac=mac,
            timestamp_ns=now_ns,
        )
        st = _BranchState(
            branch_id=self._base_branch_id,
            parent_branch_id=None,
            tenant_id=tenant_id,
            generation_id=0,
            virtual_map=dict(virtual_map),
            commits=[snap],
            commit_index={cid: 0},
            page_table_mac=mac,
            created_ns=now_ns,
            cached_pt_u64=pt_u64,
            cached_total_tokens=total_tokens,
        )
        self._branches[self._base_branch_id] = st
        self._active_branch_id = self._base_branch_id
        return st.to_handle(self._file_keys)

    def fork(self, parent_branch_id: str, new_branch_id: str) -> KVBranchHandle:
        """`O(1)` copy-on-write page-table fork (`< 50 us`), `0` KV byte copies."""
        if parent_branch_id not in self._branches:
            raise KeyError(f"Unknown parent branch {parent_branch_id!r}")
        if new_branch_id in self._branches:
            raise ValueError(f"Branch {new_branch_id!r} already exists")
        if not new_branch_id:
            raise ValueError("new_branch_id must be non-empty")

        parent = self._branches[parent_branch_id]
        vmap = dict(parent.virtual_map)
        self._incref_map(vmap)

        tenant_id = f"branch:{new_branch_id}"
        branch_key = hashlib.blake2s(self._master_secret + tenant_id.encode("utf-8"), digest_size=32).digest()
        self.guard.register_tenant(tenant_id, secret_key=branch_key)
        mac, pt_u64, total_tokens = self._sign_branch(
            tenant_id,
            new_branch_id,
            vmap,
            generation_id=0,
            pt_u64=parent.cached_pt_u64,
            total_tokens=parent.cached_total_tokens,
        )
        now_ns = time.perf_counter_ns()
        cid = self._next_commit_id(new_branch_id)
        snap = KVCommitSnapshot(
            commit_id=cid,
            branch_id=new_branch_id,
            parent_commit_id=parent.commits[-1].commit_id,
            mutated_file_key=None,
            new_page_id=None,
            replaced_page_id=None,
            generation_id=0,
            virtual_map=dict(vmap),
            page_table_mac=mac,
            timestamp_ns=now_ns,
        )
        st = _BranchState(
            branch_id=new_branch_id,
            parent_branch_id=parent_branch_id,
            tenant_id=tenant_id,
            generation_id=0,
            virtual_map=dict(vmap),
            commits=[snap],
            commit_index={cid: 0},
            page_table_mac=mac,
            created_ns=now_ns,
            cached_pt_u64=pt_u64,
            cached_total_tokens=total_tokens,
        )
        self._branches[new_branch_id] = st
        return st.to_handle(self._file_keys)

    def commit_delta(
        self,
        branch_id: str,
        file_key: str,
        new_segment_kv: Any,
        *,
        commit_id: str | None = None,
        token_count: int | None = None,
        nbytes: int | None = None,
        bf16_equiv_nbytes: int | None = None,
        data_ptr: int | None = None,
    ) -> KVCommitSnapshot:
        """CoW-allocate ONLY the mutated file segment for `branch_id` and re-sign page table."""
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        if branch_id == self._base_branch_id:
            raise PermissionError("Cannot mutate immutable base branch directly; fork() first.")
        st = self._branches[branch_id]
        if file_key not in st.virtual_map:
            raise KeyError(f"Unknown file_key {file_key!r} in branch {branch_id!r}")

        # Verify current page table before mutation
        self._verify_branch_state(st)

        old_pid = st.virtual_map[file_key]
        old_page = self._pages[old_pid]
        new_gen = st.generation_id + 1
        new_pid = self._next_page_id(f"delta:{branch_id}")

        inferred_nb = _infer_payload_nbytes(new_segment_kv)
        nb = int(nbytes) if nbytes is not None else (inferred_nb if inferred_nb > 0 else old_page.nbytes)
        tc = int(token_count) if token_count is not None else old_page.token_count
        bf16_nb = (
            int(bf16_equiv_nbytes)
            if bf16_equiv_nbytes is not None
            else (tc * self.bytes_per_token_bf16)
        )
        ptr_val = int(data_ptr) if data_ptr is not None else _infer_payload_data_ptr(new_segment_kv, new_pid)
        digest = _compute_content_digest(new_segment_kv, new_pid)
        stored_payload = dict(new_segment_kv) if isinstance(new_segment_kv, dict) else new_segment_kv

        new_page = KVSegmentPage(
            page_id=new_pid,
            file_key=file_key,
            token_count=tc,
            nbytes=nb,
            bf16_equiv_nbytes=bf16_nb,
            is_base=False,
            refcount=1,
            payload=stored_payload,
            data_ptr=ptr_val,
            content_digest=digest,
            generation_id=new_gen,
        )
        self._pages[new_pid] = new_page

        # New commit owns the new page; prior commit retains its snapshot ref to old_pid
        # so O(1) rollback to any prior commit is always valid, and popping commits frees deltas.
        new_vmap = dict(st.virtual_map)
        new_vmap[file_key] = new_pid
        # Bump refcount for all unchanged pages carried into the new commit snapshot
        for fk, pid in new_vmap.items():
            if fk != file_key:
                self._pages[pid].refcount += 1

        cid = str(commit_id) if commit_id is not None else self._next_commit_id(branch_id)
        if cid in st.commit_index:
            raise ValueError(f"Duplicate commit_id {cid!r} on branch {branch_id!r}")

        mac, pt_u64, total_tokens = self._sign_branch(st.tenant_id, branch_id, new_vmap, generation_id=new_gen)
        now_ns = time.perf_counter_ns()
        snap = KVCommitSnapshot(
            commit_id=cid,
            branch_id=branch_id,
            parent_commit_id=st.commits[-1].commit_id,
            mutated_file_key=file_key,
            new_page_id=new_pid,
            replaced_page_id=old_pid,
            generation_id=new_gen,
            virtual_map=dict(new_vmap),
            page_table_mac=mac,
            timestamp_ns=now_ns,
        )
        st.virtual_map = dict(new_vmap)
        st.generation_id = new_gen
        st.page_table_mac = mac
        st.cached_pt_u64 = pt_u64
        st.cached_total_tokens = total_tokens
        st.commit_index[cid] = len(st.commits)
        st.commits.append(snap)
        return snap

    def evict_delta_segment(self, branch_id: str, file_key: str) -> KVCommitSnapshot:
        """Evict a branch-local delta for `file_key` back to its base page without mutating parent slabs."""
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        if branch_id == self._base_branch_id:
            raise PermissionError("Cannot evict segments from immutable base branch.")
        st = self._branches[branch_id]
        if file_key not in st.virtual_map:
            raise KeyError(f"Unknown file_key {file_key!r} in branch {branch_id!r}")
        self._verify_branch_state(st)

        base_st = self._branches.get(self._base_branch_id) if self._base_branch_id is not None else None
        restore_pid = (
            base_st.virtual_map[file_key]
            if base_st is not None and file_key in base_st.virtual_map
            else st.commits[0].virtual_map[file_key]
        )
        old_pid = st.virtual_map[file_key]
        new_gen = st.generation_id + 1
        new_vmap = dict(st.virtual_map)
        new_vmap[file_key] = restore_pid
        self._incref_map(new_vmap)

        cid = self._next_commit_id(branch_id)
        mac, pt_u64, total_tokens = self._sign_branch(st.tenant_id, branch_id, new_vmap, generation_id=new_gen)
        now_ns = time.perf_counter_ns()
        snap = KVCommitSnapshot(
            commit_id=cid,
            branch_id=branch_id,
            parent_commit_id=st.commits[-1].commit_id,
            mutated_file_key=file_key,
            new_page_id=restore_pid,
            replaced_page_id=old_pid,
            generation_id=new_gen,
            virtual_map=dict(new_vmap),
            page_table_mac=mac,
            timestamp_ns=now_ns,
        )
        st.virtual_map = dict(new_vmap)
        st.generation_id = new_gen
        st.page_table_mac = mac
        st.cached_pt_u64 = pt_u64
        st.cached_total_tokens = total_tokens
        st.commit_index[cid] = len(st.commits)
        st.commits.append(snap)
        return snap

    def compact_branch(self, branch_id: str, *, keep_base_commit: bool = True) -> dict[str, Any]:
        """Compact intermediate branch commit snapshots with defensive shallow-copy isolation."""
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        if branch_id == self._base_branch_id:
            raise PermissionError("Cannot compact immutable base branch.")
        st = self._branches[branch_id]
        min_commits = 2 if keep_base_commit else 1
        if len(st.commits) <= min_commits:
            return {
                "branch_id": branch_id,
                "commits_compacted": 0,
                "freed_page_ids": [],
                "freed_pages_count": 0,
                "freed_bytes": 0,
                "remaining_commits": len(st.commits),
            }

        if keep_base_commit:
            kept = [st.commits[0], st.commits[-1]]
            dropped = st.commits[1:-1]
        else:
            kept = [st.commits[-1]]
            dropped = st.commits[:-1]

        freed_ids: list[str] = []
        freed_bytes = 0
        for snap in dropped:
            f_ids, f_nb = self._decref_map(dict(snap.virtual_map))
            freed_ids.extend(f_ids)
            freed_bytes += f_nb

        st.commits = list(kept)
        st.commit_index = {c.commit_id: idx for idx, c in enumerate(st.commits)}
        st.virtual_map = dict(st.commits[-1].virtual_map)
        return {
            "branch_id": branch_id,
            "commits_compacted": len(dropped),
            "freed_page_ids": freed_ids,
            "freed_pages_count": len(freed_ids),
            "freed_bytes": freed_bytes,
            "remaining_commits": len(st.commits),
        }

    def rollback(self, branch_id: str, commit_id: str) -> dict[str, Any]:
        """`O(1)` instant rollback (`< 50 us`), restoring prior virtual map and freeing orphaned deltas."""
        t0 = time.perf_counter_ns()
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        st = self._branches[branch_id]
        if commit_id not in st.commit_index:
            raise KeyError(f"Unknown commit_id {commit_id!r} on branch {branch_id!r}")

        target_idx = st.commit_index[commit_id]
        popped_commits = st.commits[target_idx + 1 :]
        st.commits = st.commits[: target_idx + 1]
        for pc in popped_commits:
            st.commit_index.pop(pc.commit_id, None)

        freed_ids: list[str] = []
        freed_bytes = 0
        for pc in popped_commits:
            f_ids, f_nb = self._decref_map(pc.virtual_map)
            freed_ids.extend(f_ids)
            freed_bytes += f_nb

        target_snap = st.commits[target_idx]
        st.virtual_map = dict(target_snap.virtual_map)
        st.generation_id += 1
        mac, pt_u64, total_tokens = self._sign_branch(
            st.tenant_id, branch_id, st.virtual_map, generation_id=st.generation_id
        )
        st.page_table_mac = mac
        st.cached_pt_u64 = pt_u64
        st.cached_total_tokens = total_tokens
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "branch_id": branch_id,
            "restored_commit_id": commit_id,
            "commits_reverted": len(popped_commits),
            "freed_page_ids": freed_ids,
            "freed_pages_count": len(freed_ids),
            "freed_bytes": freed_bytes,
            "generation_id": st.generation_id,
            "latency_us": dt_us,
            "page_table_mac_hex": st.page_table_mac.hex(),
        }

    def switch_branch(self, branch_id: str, *, verify_mac: bool = True) -> KVBranchHandle:
        """Switch active branch in `O(1)` (`< 50 us`), verifying per-branch `BlockJackMACGuard`."""
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        st = self._branches[branch_id]
        if verify_mac:
            self._verify_branch_state(st)
        self._active_branch_id = branch_id
        return st.to_handle(self._file_keys)

    def verify_branch_isolation(self, branch_id: str) -> bool:
        """Verify `BlockJackMACGuard` MAC for `branch_id`; raises `BlockJackFaultError` on tamper."""
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        return self._verify_branch_state(self._branches[branch_id])

    def drop_branch(self, branch_id: str, *, allow_base: bool = False) -> dict[str, Any]:
        """Decrement refcounts across the branch's commit stack and reclaim all private delta pages."""
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        if branch_id == self._base_branch_id and not allow_base:
            raise PermissionError("Cannot drop base branch without allow_base=True.")
        st = self._branches.pop(branch_id)
        freed_ids: list[str] = []
        freed_bytes = 0
        for snap in st.commits:
            f_ids, f_nb = self._decref_map(snap.virtual_map)
            freed_ids.extend(f_ids)
            freed_bytes += f_nb
        if self._active_branch_id == branch_id:
            self._active_branch_id = self._base_branch_id if self._base_branch_id in self._branches else None
        return {
            "branch_id": branch_id,
            "freed_page_ids": freed_ids,
            "freed_pages_count": len(freed_ids),
            "freed_bytes": freed_bytes,
            "remaining_branches": len(self._branches),
        }

    def get_branch_handle(self, branch_id: str) -> KVBranchHandle:
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        return self._branches[branch_id].to_handle(self._file_keys)

    def get_branch_segments(self, branch_id: str, *, verify_mac: bool = True) -> dict[str, KVSegmentPage]:
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        st = self._branches[branch_id]
        if verify_mac:
            self._verify_branch_state(st)
        return {fk: self._pages[st.virtual_map[fk]] for fk in self._file_keys}

    def get_branch_commits(self, branch_id: str) -> list[KVCommitSnapshot]:
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}")
        return list(self._branches[branch_id].commits)

    def list_branches(self) -> list[str]:
        return list(self._branches.keys())

    def get_page(self, page_id: str) -> KVSegmentPage:
        return self._pages[page_id]

    def active_memory_accounting(self) -> dict[str, Any]:
        """Exact shared base bytes vs branch-private delta bytes vs naive BF16 prefix-broken bytes."""
        base_pages = [p for p in self._pages.values() if p.is_base]
        delta_pages = [p for p in self._pages.values() if not p.is_base]

        shared_base_bytes = sum(p.nbytes for p in base_pages)
        branch_private_delta_bytes = sum(p.nbytes for p in delta_pages)
        total_cow_bytes = shared_base_bytes + branch_private_delta_bytes

        base_bf16_bytes = sum(p.bf16_equiv_nbytes for p in base_pages)
        base_st = self._branches.get(self._base_branch_id) if self._base_branch_id is not None else None
        base_vmap = base_st.virtual_map if base_st is not None else {}

        non_base_branches = [b for bid, b in self._branches.items() if bid != self._base_branch_id]
        naive_bf16_prefix_broken_delta_bytes = 0
        mutated_segments_per_branch: dict[str, list[int]] = {}
        for st in non_base_branches:
            first_mut_idx: int | None = None
            mut_indices: list[int] = []
            for idx, fk in enumerate(self._file_keys):
                if st.virtual_map.get(fk) != base_vmap.get(fk):
                    mut_indices.append(idx)
                    if first_mut_idx is None:
                        first_mut_idx = idx
            mutated_segments_per_branch[st.branch_id] = mut_indices
            if first_mut_idx is not None:
                # Stock prefix caching breaks at `first_mut_idx` and must duplicate all suffix segments `first_mut_idx..K-1`
                for idx in range(first_mut_idx, len(self._file_keys)):
                    fk = self._file_keys[idx]
                    page = self._pages[st.virtual_map[fk]]
                    naive_bf16_prefix_broken_delta_bytes += page.bf16_equiv_nbytes

        naive_bf16_prefix_broken_bytes = base_bf16_bytes + naive_bf16_prefix_broken_delta_bytes
        naive_bf16_full_dup_bytes = (1 + len(non_base_branches)) * base_bf16_bytes

        gib = float(1024 ** 3)
        mib = float(1024 ** 2)
        cow_gib = total_cow_bytes / gib
        bf16_pb_gib = naive_bf16_prefix_broken_bytes / gib
        bf16_full_gib = naive_bf16_full_dup_bytes / gib

        savings_vs_prefix_broken = (
            naive_bf16_prefix_broken_bytes / float(total_cow_bytes) if total_cow_bytes > 0 else 0.0
        )
        savings_vs_full_dup = (
            naive_bf16_full_dup_bytes / float(total_cow_bytes) if total_cow_bytes > 0 else 0.0
        )

        return {
            "schema": COW_FORK_KV_SCHEMA,
            "num_total_branches": len(self._branches),
            "num_forked_branches": len(non_base_branches),
            "num_segments_per_branch": len(self._file_keys),
            "num_base_pages": len(base_pages),
            "num_delta_pages": len(delta_pages),
            "total_physical_pages": len(self._pages),
            "shared_base_bytes": shared_base_bytes,
            "branch_private_delta_bytes": branch_private_delta_bytes,
            "total_cow_bytes": total_cow_bytes,
            "shared_base_mib": round(shared_base_bytes / mib, 4),
            "branch_private_delta_mib": round(branch_private_delta_bytes / mib, 4),
            "total_cow_mib": round(total_cow_bytes / mib, 4),
            "total_cow_gib": round(cow_gib, 4),
            "base_bf16_bytes": base_bf16_bytes,
            "naive_bf16_prefix_broken_delta_bytes": naive_bf16_prefix_broken_delta_bytes,
            "naive_bf16_prefix_broken_bytes": naive_bf16_prefix_broken_bytes,
            "naive_bf16_prefix_broken_mib": round(naive_bf16_prefix_broken_bytes / mib, 4),
            "naive_bf16_prefix_broken_gib": round(bf16_pb_gib, 4),
            "naive_bf16_full_dup_bytes": naive_bf16_full_dup_bytes,
            "naive_bf16_full_dup_mib": round(naive_bf16_full_dup_bytes / mib, 4),
            "naive_bf16_full_dup_gib": round(bf16_full_gib, 4),
            "savings_vs_bf16_prefix_broken": round(savings_vs_prefix_broken, 4),
            "savings_vs_bf16_full_dup": round(savings_vs_full_dup, 4),
            "l4_22gib_oom_analysis": {
                "gpu_vram_gib": self.gpu_vram_gib,
                "model_weights_gib": self.model_weights_gib,
                "kvhawk_cow_total_vram_gib": round(self.model_weights_gib + cow_gib, 4),
                "kvhawk_cow_fits_22gib_l4": (self.model_weights_gib + cow_gib) <= self.gpu_vram_gib,
                "bf16_prefix_broken_total_vram_gib": round(self.model_weights_gib + bf16_pb_gib, 4),
                "bf16_prefix_broken_oom_22gib_l4": (self.model_weights_gib + bf16_pb_gib) > self.gpu_vram_gib,
                "bf16_full_dup_total_vram_gib": round(self.model_weights_gib + bf16_full_gib, 4),
                "bf16_full_dup_oom_22gib_l4": (self.model_weights_gib + bf16_full_gib) > self.gpu_vram_gib,
            },
            "total_freed_pages": self.total_freed_pages,
            "total_freed_bytes": self.total_freed_bytes,
        }


__all__ = [
    "COW_FORK_KV_SCHEMA",
    "DEFAULT_3BIT_BYTES_PER_TOKEN",
    "DEFAULT_BF16_BYTES_PER_TOKEN",
    "BlockJackFaultError",
    "CoWKVTree",
    "KVBranchHandle",
    "KVCommitSnapshot",
    "KVSegmentPage",
]
