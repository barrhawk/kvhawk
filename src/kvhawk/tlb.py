"""Pure-NumPy zero-PyTorch sparse BM25/IDF Token TLB with zero-copy mmap, uint32 local postings, and int64 composite shard addressing."""
from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

# Composite int64 block ID encoding: (shard_id: uint16..uint31) << 32 | (local_bid: uint32)
# Supports up to 4.29B blocks per shard and >100T tokens across 65,535+ shards with zero int32 overflow.
# When shard_id == 0, encode_composite_bid(0, local_bid) == local_bid (100% backward compatible).
SHARD_LOCAL_BITS = 32
SHARD_LOCAL_MASK = (1 << SHARD_LOCAL_BITS) - 1


def encode_composite_bid(shard_id: int, local_bid: int) -> int:
    """Encode `(shard_id, local_bid: uint32)` into a positive `int64` composite block ID."""
    sid = int(shard_id)
    lbid = int(local_bid)
    if sid < 0 or sid >= (1 << 31):
        raise ValueError(f"shard_id out of range [0, 2^31): {sid}")
    if lbid < 0 or lbid > SHARD_LOCAL_MASK:
        raise ValueError(f"local_bid out of uint32 range [0, 2^32): {lbid}")
    return (sid << SHARD_LOCAL_BITS) | lbid


def decode_composite_bid(composite_bid: int) -> tuple[int, int]:
    """Decode an `int64` composite block ID into `(shard_id, local_bid)`."""
    cb = int(composite_bid)
    if cb < 0:
        raise ValueError(f"Negative composite_bid unsupported: {cb}")
    return (cb >> SHARD_LOCAL_BITS), (cb & SHARD_LOCAL_MASK)


class NumpyTokenTLB:
    """Zero-PyTorch inverted rare-token posting index over 262K vocab token IDs (uint32 shard-local postings)."""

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
        self.postings = np.zeros((0,), dtype=np.uint32)
        self.total_postings = 0
        self.build_s = 0.0
        self.index_mib = 0.0
        self._mmaps: list[np.memmap] = []

        if all_toks_u32 is not None:
            self._build(all_toks_u32)

    def _build(self, all_toks_u32: np.ndarray):
        t0 = time.perf_counter()
        arr = np.asarray(all_toks_u32, dtype=np.uint32)
        self.n_blocks, self.block_size = arr.shape
        if self.n_blocks > 0 and self.block_size > 0:
            self.vocab_size = int(max(self.vocab_size, int(arr.max()) + 1))

        self.offsets = np.zeros(self.vocab_size + 1, dtype=np.int64)
        if self.n_blocks == 0 or self.block_size == 0:
            self.idf = np.zeros(self.vocab_size, dtype=np.float32)
            self.postings = np.zeros(0, dtype=np.uint32)
            self.total_postings = 0
            self.build_s = round(time.perf_counter() - t0, 3)
            self.index_mib = round((self.postings.nbytes + self.idf.nbytes) / (1024.0 * 1024.0), 2)
            return

        # Sort tokens per block in C-speed NumPy to extract unique tokens per row.
        sorted_toks = np.sort(arr, axis=1)
        uniq_mask = np.empty(sorted_toks.shape, dtype=bool)
        uniq_mask[:, 0] = True
        if self.block_size > 1:
            uniq_mask[:, 1:] = sorted_toks[:, 1:] != sorted_toks[:, :-1]

        uniq_toks = sorted_toks[uniq_mask]
        df = np.bincount(uniq_toks, minlength=self.vocab_size).astype(np.uint32)

        df_f = df.astype(np.float64)
        self.idf = np.log((self.n_blocks - df_f + 0.5) / (df_f + 0.5) + 1.0).astype(np.float32)
        max_df = max(4, int(0.25 * self.n_blocks))

        if self.top_k <= 0:
            self.postings = np.zeros(0, dtype=np.uint32)
            self.total_postings = 0
            self.build_s = round(time.perf_counter() - t0, 3)
            self.index_mib = round((self.postings.nbytes + self.idf.nbytes) / (1024.0 * 1024.0), 2)
            return

        # Filter by max_df in 1D over unique tokens only (avoids 2D lookups on padding/duplicates).
        valid_1d = df[uniq_toks] <= max_df
        row_uniq_cnt = uniq_mask.sum(axis=1)
        u_blk = np.repeat(np.arange(self.n_blocks, dtype=np.uint32), row_uniq_cnt)
        v_blk = u_blk[valid_1d]
        v_tok = uniq_toks[valid_1d]

        if v_blk.size == 0:
            self.postings = np.zeros(0, dtype=np.uint32)
            self.total_postings = 0
            self.build_s = round(time.perf_counter() - t0, 3)
            self.index_mib = round((self.postings.nbytes + self.idf.nbytes) / (1024.0 * 1024.0), 2)
            return

        if self.block_size > self.top_k:
            row_valid_cnt = np.bincount(v_blk, minlength=self.n_blocks)
            need_trim = row_valid_cnt > self.top_k
            if bool(need_trim.any()):
                mask_t = need_trim[v_blk]
                k_blk_ok = v_blk[~mask_t]
                k_tok_ok = v_tok[~mask_t]
                t_blk = v_blk[mask_t]
                t_tok = v_tok[mask_t]
                t_df = df[t_tok]

                tok_bits = max(1, (self.vocab_size - 1).bit_length())
                df_bits = max(1, int(max_df).bit_length())
                blk_bits = max(1, (self.n_blocks - 1).bit_length())
                if blk_bits + df_bits + tok_bits <= 64:
                    shift_df = tok_bits
                    shift_blk = tok_bits + df_bits
                    tok_mask = (1 << tok_bits) - 1
                    packed = (
                        (t_blk.astype(np.uint64) << shift_blk)
                        | (t_df.astype(np.uint64) << shift_df)
                        | t_tok.astype(np.uint64)
                    )
                    packed.sort()
                    s_blk = packed >> shift_blk
                    is_start = np.empty(s_blk.size, dtype=bool)
                    is_start[0] = True
                    if s_blk.size > 1:
                        is_start[1:] = s_blk[1:] != s_blk[:-1]
                    start_idx = np.flatnonzero(is_start)
                    blk_cnt = np.diff(np.append(start_idx, s_blk.size))
                    rank = np.arange(s_blk.size, dtype=np.int64) - np.repeat(start_idx, blk_cnt)
                    kept = packed[rank < self.top_k]
                    trim_blk = (kept >> shift_blk).astype(np.uint32)
                    trim_tok = (kept & tok_mask).astype(np.uint32)
                else:
                    order = np.lexsort((t_tok, t_df, t_blk))
                    t_blk = t_blk[order]
                    t_tok = t_tok[order]
                    is_start = np.empty(t_blk.size, dtype=bool)
                    is_start[0] = True
                    if t_blk.size > 1:
                        is_start[1:] = t_blk[1:] != t_blk[:-1]
                    start_idx = np.flatnonzero(is_start)
                    blk_cnt = np.diff(np.append(start_idx, t_blk.size))
                    rank = np.arange(t_blk.size, dtype=np.int64) - np.repeat(start_idx, blk_cnt)
                    keep = rank < self.top_k
                    trim_blk = t_blk[keep]
                    trim_tok = t_tok[keep]

                v_blk = np.concatenate((k_blk_ok, trim_blk))
                v_tok = np.concatenate((k_tok_ok, trim_tok))

        # Build CSR inverted index; stable argsort preserves ascending block_id within each token.
        post_order = np.argsort(v_tok, kind="stable")
        sorted_post_toks = v_tok[post_order]
        self.postings = v_blk[post_order]
        tok_counts = np.bincount(sorted_post_toks, minlength=self.vocab_size)
        np.cumsum(tok_counts, out=self.offsets[1:])
        self.total_postings = int(self.postings.size)
        self.build_s = round(time.perf_counter() - t0, 3)
        self.index_mib = round((self.postings.nbytes + self.idf.nbytes) / (1024.0 * 1024.0), 2)

    def save_mmap(self, cache_dir: Path):
        """Write contiguous float32/int64/uint32 binary arrays suitable for zero-copy mmap."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(self.idf, dtype=np.float32).tofile(cache_dir / "tlb_idf.bin")
        np.ascontiguousarray(self.offsets, dtype=np.int64).tofile(cache_dir / "tlb_offsets.bin")
        np.ascontiguousarray(self.postings, dtype=np.uint32).tofile(cache_dir / "tlb_postings.bin")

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
            # uint32 is 100% bit-compatible with legacy int32 postings for all local_bid < 2^31
            # and doubles per-shard addressing headroom to 4.29B blocks with zero extra bytes.
            post_mm = np.memmap(post_p, dtype=np.uint32, mode="r", shape=(n_post,))
            obj._mmaps.append(post_mm)
            obj.postings = post_mm
        else:
            obj.postings = np.zeros((0,), dtype=np.uint32)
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
        shard_id: int | None = None,
    ) -> list[tuple[int, float]]:
        """Score blocks and return sorted `[(global_bid, score), ...]` honoring offset/composite shard_id, tombstones, and allowlist."""
        k = int(top_k)
        if self.n_blocks <= 0 or k <= 0:
            return []
        if allowed_bids is not None and len(allowed_bids) == 0:
            return []

        use_composite = shard_id is not None
        sid = int(shard_id) if use_composite else 0
        off = int(bid_offset)
        end_off = off + self.n_blocks

        local_allow_arr: np.ndarray | None = None
        if allowed_bids is not None:
            if use_composite:
                local_list = []
                for b in allowed_bids:
                    b_sid, b_loc = decode_composite_bid(b)
                    if b_sid == sid and 0 <= b_loc < self.n_blocks:
                        local_list.append(b_loc)
            else:
                local_list = [b - off for b in allowed_bids if off <= b < end_off]
            if not local_list:
                return []
            if len(local_list) < self.n_blocks:
                local_allow_arr = np.asarray(local_list, dtype=np.int64)

        slices: list[tuple[int, int, float]] = []
        tot_p = 0
        for tid in {int(x) for x in query_toks}:
            if 0 <= tid < self.vocab_size:
                s = int(self.offsets[tid])
                e = int(self.offsets[tid + 1])
                if e > s:
                    slices.append((s, e, float(self.idf[tid])))
                    tot_p += (e - s)
        if not slices:
            return []

        # Sparse fast path for exact-symbol / selective queries (avoids allocating + scanning O(N_blocks) dense buffer!)
        if tot_p <= 4096 and self.n_blocks > 8192:
            allow_set: set[int] | None = set(local_allow_arr.tolist()) if local_allow_arr is not None else None
            tomb_local: set[int] = set()
            if tombstones:
                if use_composite:
                    for b in tombstones:
                        b_sid, b_loc = decode_composite_bid(b)
                        if b_sid == sid and 0 <= b_loc < self.n_blocks:
                            tomb_local.add(b_loc)
                else:
                    for b in tombstones:
                        if off <= b < end_off:
                            tomb_local.add(b - off)
            acc: dict[int, float] = {}
            for s, e, w in slices:
                for lb in self.postings[s:e].tolist():
                    if tomb_local and lb in tomb_local:
                        continue
                    if allow_set is not None and lb not in allow_set:
                        continue
                    acc[lb] = acc.get(lb, 0.0) + w
            if not acc:
                return []
            if use_composite:
                hits = [(encode_composite_bid(sid, int(lb)), float(sc)) for lb, sc in acc.items() if sc > 0.0]
            else:
                hits = [(int(lb) + off, float(sc)) for lb, sc in acc.items() if sc > 0.0]
            hits.sort(key=lambda x: (-x[1], x[0]))
            return hits[:k]

        scores = np.zeros(self.n_blocks, dtype=np.float32)
        for s, e, w in slices:
            scores[self.postings[s:e]] += w

        if local_allow_arr is not None:
            sub_sc = scores[local_allow_arr]
            nz = local_allow_arr[sub_sc > 0.0]
        else:
            nz = np.flatnonzero(scores > 0.0)
        if nz.size == 0:
            return []

        if tombstones:
            if use_composite:
                local_tomb = []
                for b in tombstones:
                    b_sid, b_loc = decode_composite_bid(b)
                    if b_sid == sid and 0 <= b_loc < self.n_blocks:
                        local_tomb.append(b_loc)
            else:
                local_tomb = [b - off for b in tombstones if off <= b < end_off]
            if local_tomb:
                scores[np.asarray(local_tomb, dtype=np.int64)] = 0.0
                nz = nz[scores[nz] > 0.0]
                if nz.size == 0:
                    return []

        if nz.size > k:
            part = np.argpartition(-scores[nz], k - 1)[:k]
            nz = nz[part]
        if use_composite:
            hits = [(encode_composite_bid(sid, int(b)), float(scores[b])) for b in nz.tolist()]
        else:
            hits = [(int(b) + off, float(scores[b])) for b in nz.tolist()]
        hits.sort(key=lambda x: (-x[1], x[0]))
        return hits[:k]

    def extract_l0_tokbits(
        self,
        n_buckets: int = 262144,
        max_rare_df: int | None = None,
        max_fill_ratio: float = 0.25,
    ) -> np.ndarray:
        """Build a 32 KB per-shard rare-token bitset from this TLB's posting offsets."""
        from .ann_index import build_l0_tokbits_from_tlb

        return build_l0_tokbits_from_tlb(
            self.offsets,
            self.n_blocks,
            n_buckets=n_buckets,
            max_rare_df=max_rare_df,
            max_fill_ratio=max_fill_ratio,
        )

    def close(self):
        """Release any open memmap file descriptors cleanly."""
        self.idf = np.zeros((0,), dtype=np.float32)
        self.offsets = np.zeros((1,), dtype=np.int64)
        self.postings = np.zeros((0,), dtype=np.uint32)
        for mm in self._mmaps:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        self._mmaps.clear()


class MultiMmapTLB:
    """Routes sparse BM25/IDF queries across multiple mounted zero-copy `NumpyTokenTLB` snapshots with LRU shard reopening."""

    def __init__(self):
        self._mounts: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._mounts)

    def mount_names(self) -> list[str]:
        return list(self._mounts.keys())

    def attach(
        self,
        mount_name: str,
        tlb: NumpyTokenTLB | None,
        bid_offset: int,
        namespace: str = "default",
        *,
        namespaces: Iterable[str] | None = None,
        shard_id: int | None = None,
        cache_dir: Path | None = None,
        n_blocks: int | None = None,
        block_size: int = 511,
        vocab_size: int = 262144,
        top_rare_per_block: int = 64,
    ) -> None:
        """Attach a `NumpyTokenTLB` mount at `bid_offset` (or composite `shard_id`) under `namespace`."""
        name = str(mount_name)
        prev = self._mounts.get(name)
        if prev is not None and prev.get("tlb") is not None and prev.get("tlb") is not tlb:
            prev["tlb"].close()
        nb = int(n_blocks) if n_blocks is not None else (int(tlb.n_blocks) if tlb is not None else 0)
        bs = int(tlb.block_size) if (tlb is not None and tlb.block_size > 0) else int(block_size)
        vs = int(tlb.vocab_size) if (tlb is not None and tlb.vocab_size > 0) else int(vocab_size)
        tk = int(tlb.top_k) if tlb is not None else int(top_rare_per_block)
        ns_str = str(namespace or "default")
        ns_set = {str(x) for x in namespaces if str(x)} if namespaces is not None else {ns_str}
        if ns_str:
            ns_set.add(ns_str)
        self._mounts[name] = {
            "tlb": tlb,
            "bid_offset": int(bid_offset),
            "namespace": ns_str,
            "namespaces": ns_set,
            "shard_id": int(shard_id) if shard_id is not None else None,
            "cache_dir": Path(cache_dir) if cache_dir is not None else None,
            "n_blocks": nb,
            "block_size": bs,
            "vocab_size": vs,
            "top_rare_per_block": tk,
        }

    def close_shard_mmap(self, mount_name: str) -> bool:
        """Close open TLB memmaps for `mount_name` while retaining metadata for lazy LRU re-opening."""
        entry = self._mounts.get(str(mount_name))
        if entry is None:
            return False
        tlb = entry.get("tlb")
        if tlb is not None and entry.get("cache_dir") is not None:
            tlb.close()
            entry["tlb"] = None
            return True
        return False

    def ensure_shard_open(self, mount_name: str) -> NumpyTokenTLB | None:
        """Ensure the named TLB shard is mmap-open, re-opening lazily from `cache_dir` if evicted."""
        entry = self._mounts.get(str(mount_name))
        if entry is None:
            return None
        tlb = entry.get("tlb")
        if tlb is not None:
            return tlb
        cdir = entry.get("cache_dir")
        if cdir is None or not (cdir / "tlb_idf.bin").is_file():
            return None
        tlb = NumpyTokenTLB.load_mmap(
            cdir,
            n_blocks=int(entry["n_blocks"]),
            block_size=int(entry["block_size"]),
            vocab_size=int(entry["vocab_size"]),
            top_rare_per_block=int(entry["top_rare_per_block"]),
        )
        entry["tlb"] = tlb
        return tlb

    def open_shard_count(self) -> int:
        return sum(1 for e in self._mounts.values() if e.get("tlb") is not None)

    def detach(self, mount_name: str) -> bool:
        """Detach and close the named TLB mount."""
        item = self._mounts.pop(str(mount_name), None)
        if item is None:
            return False
        tlb = item.get("tlb")
        if tlb is not None:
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
        mount_names: set[str] | None = None,
        on_shard_access: Any = None,
    ) -> list[tuple[int, float]]:
        """Score across active (or Level-0 routed `mount_names`) TLBs and merge top-k `(global_bid, score)` pairs."""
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
        for m_name, entry in self._mounts.items():
            if mount_names is not None and m_name not in mount_names:
                continue
            if ns_filter is not None and not (entry.get("namespaces", {entry["namespace"]}) & ns_filter):
                continue
            if on_shard_access is not None:
                on_shard_access(m_name)
            tlb = self.ensure_shard_open(m_name)
            if tlb is None:
                continue
            merged.extend(
                tlb.score_query_bids(
                    tok_list,
                    bid_offset=int(entry["bid_offset"]),
                    tombstones=tombstones,
                    allowed_bids=allowed_bids,
                    top_k=k,
                    shard_id=entry.get("shard_id"),
                )
            )
        merged.sort(key=lambda x: (-x[1], x[0]))
        return merged[:k]

    def close(self) -> None:
        """Close all mounted `NumpyTokenTLB` instances and clear mounts."""
        for entry in list(self._mounts.values()):
            tlb = entry.get("tlb")
            if tlb is not None:
                tlb.close()
        self._mounts.clear()
