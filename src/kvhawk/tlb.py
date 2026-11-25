"""Pure-NumPy zero-PyTorch sparse BM25/IDF Token TLB with zero-copy mmap persistence."""
from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np


class NumpyTokenTLB:
    """Zero-PyTorch inverted rare-token posting index over 262K vocab token IDs."""

    def __init__(
        self,
        all_toks_u32: np.ndarray | None = None,
        vocab_size: int = 262144,
        top_rare_per_block: int = 64,
    ):
        self.vocab_size = int(vocab_size)
        self.top_k = int(top_rare_per_block)
        self.n_blocks = 0
        self.block_size = 0
        self.idf = np.zeros((self.vocab_size,), dtype=np.float32)
        self.offsets = np.zeros((self.vocab_size + 1,), dtype=np.int64)
        self.postings = np.zeros((0,), dtype=np.int32)
        self.total_postings = 0
        self.build_s = 0.0
        self.index_mib = 0.0
        self._mmaps: list[np.memmap] = []

        if all_toks_u32 is not None:
            self._build(all_toks_u32)

    def _build(self, all_toks_u32: np.ndarray):
        t0 = time.perf_counter()
        self.n_blocks, self.block_size = all_toks_u32.shape
        if self.n_blocks > 0:
            self.vocab_size = int(max(self.vocab_size, int(all_toks_u32.max()) + 1))

        df = np.zeros(self.vocab_size, dtype=np.int32)
        uniq_per_blk: list[np.ndarray] = []
        for b in range(self.n_blocks):
            u = np.unique(all_toks_u32[b])
            df[u] += 1
            uniq_per_blk.append(u)

        self.idf = np.log((self.n_blocks - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        max_df = max(4, int(0.25 * self.n_blocks))
        tok_lists: list[list[int]] = [[] for _ in range(self.vocab_size)]
        total_postings = 0

        for b, u in enumerate(uniq_per_blk):
            valid = u[df[u] <= max_df]
            if valid.size == 0:
                continue
            if valid.size > self.top_k:
                part = np.argpartition(-self.idf[valid], self.top_k)[: self.top_k]
                valid = valid[part]
            for tid in valid.tolist():
                tok_lists[tid].append(b)
            total_postings += int(valid.size)

        self.offsets = np.zeros(self.vocab_size + 1, dtype=np.int64)
        self.postings = np.empty(total_postings, dtype=np.int32)
        cur = 0
        for tid in range(self.vocab_size):
            lst = tok_lists[tid]
            n = len(lst)
            self.offsets[tid] = cur
            if n:
                self.postings[cur : cur + n] = lst
                cur += n
        self.offsets[self.vocab_size] = cur
        self.total_postings = total_postings
        self.build_s = round(time.perf_counter() - t0, 3)
        self.index_mib = round((self.postings.nbytes + self.idf.nbytes) / (1024.0 * 1024.0), 2)

    def save_mmap(self, cache_dir: Path):
        """Write contiguous float32/int64/int32 binary arrays suitable for zero-copy mmap."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(self.idf, dtype=np.float32).tofile(cache_dir / "tlb_idf.bin")
        np.ascontiguousarray(self.offsets, dtype=np.int64).tofile(cache_dir / "tlb_offsets.bin")
        np.ascontiguousarray(self.postings, dtype=np.int32).tofile(cache_dir / "tlb_postings.bin")

    @classmethod
    def load_mmap(
        cls,
        cache_dir: Path,
        n_blocks: int,
        block_size: int,
        vocab_size: int,
        top_rare_per_block: int = 64,
    ) -> "NumpyTokenTLB":
        """Open persisted TLB arrays read-only via zero-copy np.memmap in sub-millisecond time."""
        obj = cls(all_toks_u32=None, vocab_size=vocab_size, top_rare_per_block=top_rare_per_block)
        obj.n_blocks = int(n_blocks)
        obj.block_size = int(block_size)

        idf_p = cache_dir / "tlb_idf.bin"
        off_p = cache_dir / "tlb_offsets.bin"
        post_p = cache_dir / "tlb_postings.bin"
        if not idf_p.is_file() or not off_p.is_file() or not post_p.is_file():
            raise FileNotFoundError(f"Missing TLB mmap files in {cache_dir}")

        idf_mm = np.memmap(idf_p, dtype=np.float32, mode="r", shape=(obj.vocab_size,))
        off_mm = np.memmap(off_p, dtype=np.int64, mode="r", shape=(obj.vocab_size + 1,))
        obj._mmaps = [idf_mm, off_mm]
        obj.idf = idf_mm
        obj.offsets = off_mm

        post_bytes = post_p.stat().st_size
        n_post = post_bytes // 4
        if n_post > 0:
            post_mm = np.memmap(post_p, dtype=np.int32, mode="r", shape=(n_post,))
            obj._mmaps.append(post_mm)
            obj.postings = post_mm
        else:
            obj.postings = np.zeros((0,), dtype=np.int32)
        obj.total_postings = int(n_post)
        obj.index_mib = round((post_bytes + idf_p.stat().st_size) / (1024.0 * 1024.0), 2)
        return obj

    def score_query_ids(self, q_ids: list[int]) -> tuple[np.ndarray, float]:
        """Score all N blocks using BM25/IDF rare-token inverted lists."""
        t0 = time.perf_counter()
        scores = np.zeros(self.n_blocks, dtype=np.float32)
        for tid in set(int(x) for x in q_ids):
            if 0 <= tid < self.vocab_size:
                s = int(self.offsets[tid])
                e = int(self.offsets[tid + 1])
                if e > s:
                    scores[self.postings[s:e]] += self.idf[tid]
        return scores, (time.perf_counter() - t0) * 1000.0

    def score_query_bids(
        self,
        query_toks: Iterable[int],
        bid_offset: int = 0,
        tombstones: set[int] | None = None,
        allowed_bids: set[int] | None = None,
        top_k: int = 32,
    ) -> list[tuple[int, float]]:
        """Score blocks and return sorted `[(global_bid, score), ...]` honoring offset, tombstones, and allowlist."""
        k = int(top_k)
        if self.n_blocks <= 0 or k <= 0:
            return []
        if allowed_bids is not None and len(allowed_bids) == 0:
            return []

        off = int(bid_offset)
        end_off = off + self.n_blocks
        local_allow_arr: np.ndarray | None = None
        if allowed_bids is not None:
            local_list = [b - off for b in allowed_bids if off <= b < end_off]
            if not local_list:
                return []
            if len(local_list) < self.n_blocks:
                local_allow_arr = np.asarray(local_list, dtype=np.int64)

        scores = np.zeros(self.n_blocks, dtype=np.float32)
        for tid in {int(x) for x in query_toks}:
            if 0 <= tid < self.vocab_size:
                s = int(self.offsets[tid])
                e = int(self.offsets[tid + 1])
                if e > s:
                    scores[self.postings[s:e]] += self.idf[tid]

        if local_allow_arr is not None:
            sub_sc = scores[local_allow_arr]
            nz = local_allow_arr[sub_sc > 0.0]
        else:
            nz = np.flatnonzero(scores > 0.0)
        if nz.size == 0:
            return []

        if tombstones:
            local_tomb = [b - off for b in tombstones if off <= b < end_off]
            if local_tomb:
                scores[np.asarray(local_tomb, dtype=np.int64)] = 0.0
                nz = nz[scores[nz] > 0.0]
                if nz.size == 0:
                    return []

        if nz.size > k:
            part = np.argpartition(-scores[nz], k - 1)[:k]
            nz = nz[part]
        hits = [(int(b) + off, float(scores[b])) for b in nz.tolist()]
        hits.sort(key=lambda x: (-x[1], x[0]))
        return hits[:k]

    def close(self):
        """Release any open memmap file descriptors cleanly."""
        for mm in self._mmaps:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        self._mmaps.clear()
        self.idf = np.zeros((0,), dtype=np.float32)
        self.offsets = np.zeros((1,), dtype=np.int64)
        self.postings = np.zeros((0,), dtype=np.int32)


class MultiMmapTLB:
    """Routes sparse BM25/IDF queries across multiple mounted zero-copy `NumpyTokenTLB` snapshots."""

    def __init__(self):
        self._mounts: dict[str, tuple[NumpyTokenTLB, int, str]] = {}

    def __len__(self) -> int:
        return len(self._mounts)

    def mount_names(self) -> list[str]:
        return list(self._mounts.keys())

    def attach(
        self,
        mount_name: str,
        tlb: NumpyTokenTLB,
        bid_offset: int,
        namespace: str = "default",
    ) -> None:
        """Attach a `NumpyTokenTLB` mount at `bid_offset` under `namespace`."""
        name = str(mount_name)
        prev = self._mounts.get(name)
        if prev is not None and prev[0] is not tlb:
            prev[0].close()
        self._mounts[name] = (tlb, int(bid_offset), str(namespace or "default"))

    def detach(self, mount_name: str) -> bool:
        """Detach and close the named TLB mount."""
        item = self._mounts.pop(str(mount_name), None)
        if item is None:
            return False
        tlb, _off, _ns = item
        tlb.close()
        return True

    def score(
        self,
        query_toks: Iterable[int],
        tombstones: set[int] | None = None,
        allowed_bids: set[int] | None = None,
        namespaces: Iterable[str] | None = None,
        namespace: str | None = None,
        top_k: int = 32,
    ) -> list[tuple[int, float]]:
        """Score across active mounted TLBs and merge top-k `(global_bid, score)` pairs."""
        k = int(top_k)
        if k <= 0 or not self._mounts:
            return []
        if allowed_bids is not None and len(allowed_bids) == 0:
            return []

        ns_filter: set[str] | None = None
        if namespaces is not None:
            ns_filter = {str(x) for x in namespaces}
        if namespace is not None:
            ns_one = {str(namespace)}
            ns_filter = ns_one if ns_filter is None else (ns_filter & ns_one)
        if ns_filter is not None and len(ns_filter) == 0:
            return []

        tok_list = list(query_toks)
        merged: list[tuple[int, float]] = []
        for tlb, bid_offset, ns in self._mounts.values():
            if ns_filter is not None and ns not in ns_filter:
                continue
            merged.extend(
                tlb.score_query_bids(
                    tok_list,
                    bid_offset=bid_offset,
                    tombstones=tombstones,
                    allowed_bids=allowed_bids,
                    top_k=k,
                )
            )
        merged.sort(key=lambda x: (-x[1], x[0]))
        return merged[:k]

    def close(self) -> None:
        """Close all mounted `NumpyTokenTLB` instances and clear mounts."""
        for tlb, _off, _ns in list(self._mounts.values()):
            tlb.close()
        self._mounts.clear()
