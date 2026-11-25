"""Pure-NumPy zero-PyTorch INT8 vector index with deterministic k-means++ IVF routing & mmap persistence."""
from __future__ import annotations

import math
import os
import shutil
import struct
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .mmap_store import safe_replace

IVF_BINARY_MAGIC = b"KVHKIVF1"
IVF_FORMAT_VERSION = 1

# 64-byte header at offset 0 of ann_centroids.bin:
# magic(8), version(u32), dim(u32), n_total(u64), nlist(u32), ivf_threshold(u32), nprobe(u32), flags(u32), reserved(24)
_IVF_HEADER_STRUCT = struct.Struct("<8sIIQIIII24s")
assert _IVF_HEADER_STRUCT.size == 64

_FLAG_USE_IVF = 1


class _ClassOrInstanceMethod:
    """Descriptor allowing `load_mmap` to work as both `IvfInt8Index.load_mmap(d)` and `idx.load_mmap(d)`."""

    def __init__(self, func):
        self._func = func

    def __get__(self, instance: Any, owner: type[Any]):
        if instance is None:
            return lambda cache_dir: self._func(owner, None, cache_dir)
        return lambda cache_dir: self._func(owner, instance, cache_dir)


class IvfInt8Index:
    """INT8 cosine ANN index: exact scan when `N < ivf_threshold`, deterministic k-means++ IVF when `N >= ivf_threshold`."""

    def __init__(
        self,
        dim: int,
        ivf_threshold: int = 4096,
        nprobe: int = 8,
        nlist: int | None = None,
        seed: int = 42,
        max_iters: int = 12,
    ):
        self.dim = int(dim)
        if self.dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.ivf_threshold = max(1, int(ivf_threshold))
        self.nprobe = max(1, int(nprobe))
        self._nlist_override = int(nlist) if nlist is not None else None
        self.seed = int(seed)
        self.max_iters = max(1, int(max_iters))

        self._use_ivf = False
        self._n_base = 0
        self.nlist = 0

        # Base storage (in-memory ndarray or read-only np.memmap)
        self.centroids = np.zeros((0, self.dim), dtype=np.float32)
        self.offsets = np.zeros((1,), dtype=np.int64)
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc = np.zeros((0,), dtype=np.float16)

        # Tombstones for removed base bids + mutable overlay for incremental adds
        self._deleted_bids: set[int] = set()
        self._base_bid_set: set[int] | None = None
        self._ov_bids: list[int] = []
        self._ov_bid_to_row: dict[int, int] = {}
        self._ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self._ov_sc = np.zeros((0,), dtype=np.float16)

        self._mmaps: list[np.memmap] = []

    def close(self) -> None:
        """Release any open memmap descriptors cleanly."""
        for mm in self._mmaps:
            m_obj = getattr(mm, "_mmap", None)
            if m_obj is not None:
                try:
                    m_obj.close()
                except Exception:
                    pass
        self._mmaps.clear()
        self._use_ivf = False
        self._n_base = 0
        self.nlist = 0
        self.centroids = np.zeros((0, self.dim), dtype=np.float32)
        self.offsets = np.zeros((1,), dtype=np.int64)
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc = np.zeros((0,), dtype=np.float16)
        self._deleted_bids.clear()
        self._base_bid_set = None
        self._ov_bids.clear()
        self._ov_bid_to_row.clear()
        self._ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self._ov_sc = np.zeros((0,), dtype=np.float16)

    def _ensure_base_bid_set(self) -> set[int]:
        if self._base_bid_set is None:
            self._base_bid_set = {int(b) for b in self.base_bids.tolist()} if self._n_base > 0 else set()
        return self._base_bid_set

    def __len__(self) -> int:
        base_active = self._n_base - len(self._deleted_bids)
        return max(0, base_active) + len(self._ov_bids)

    def _validate_inputs(
        self,
        vecs_i8: np.ndarray,
        scales_f16: np.ndarray,
        bids: Iterable[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v = np.asarray(vecs_i8, dtype=np.int8)
        s = np.asarray(scales_f16, dtype=np.float16).reshape(-1)
        b = np.asarray(list(bids) if not isinstance(bids, np.ndarray) else bids, dtype=np.int64).reshape(-1)
        if v.ndim != 2 or v.shape[1] != self.dim:
            raise ValueError(f"Expected vecs_i8 shape (N, {self.dim}), got {v.shape}")
        if s.shape[0] != v.shape[0] or b.shape[0] != v.shape[0]:
            raise ValueError(
                f"Mismatched lengths: vecs={v.shape[0]}, scales={s.shape[0]}, bids={b.shape[0]}"
            )
        return np.ascontiguousarray(v), np.ascontiguousarray(s), np.ascontiguousarray(b)

    @staticmethod
    def _dequant_normalize(vecs_i8: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
        n, d = vecs_i8.shape
        if n == 0:
            return np.zeros((0, d), dtype=np.float32)
        out = np.empty((n, d), dtype=np.float32)
        chunk = 8192
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            blk = vecs_i8[s0:e0].astype(np.float32) * scales_f16[s0:e0].astype(np.float32)[:, None]
            norms = np.linalg.norm(blk, axis=1, keepdims=True)
            np.divide(blk, np.maximum(norms, 1e-12), out=blk)
            zero_mask = (norms[:, 0] <= 1e-12)
            if np.any(zero_mask):
                blk[zero_mask] = 0.0
            out[s0:e0] = blk
        return out

    def _train_kmeans_pp(self, vecs_norm: np.ndarray, total_n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = int(vecs_norm.shape[0])
        eff_n = int(total_n) if total_n is not None else n
        if self._nlist_override is not None:
            k = min(max(1, self._nlist_override), n)
        else:
            k = min(1024, max(16, int(round(math.sqrt(eff_n)))), n)

        rng = np.random.default_rng(self.seed)
        chosen: list[int] = [int(rng.integers(0, n))]
        chosen_set: set[int] = {chosen[0]}
        d2 = np.full(n, np.inf, dtype=np.float64)

        for _ in range(1, k):
            c_vec = vecs_norm[chosen[-1]]
            sim = vecs_norm @ c_vec
            dist = np.maximum(0.0, 2.0 - 2.0 * sim.astype(np.float64))
            np.minimum(d2, dist, out=d2)
            total = float(d2.sum())
            if total > 1e-12:
                probs = d2 / total
                nxt = int(rng.choice(n, p=probs))
                if nxt in chosen_set:
                    # Break ties cleanly if zero-distance duplicates occur
                    avail = np.flatnonzero(d2 > 0.0)
                    if avail.size > 0:
                        nxt = int(avail[int(rng.integers(0, avail.size))])
                    else:
                        for cand_i in range(n):
                            if cand_i not in chosen_set:
                                nxt = cand_i
                                break
            else:
                nxt = 0
                for cand_i in range(n):
                    if cand_i not in chosen_set:
                        nxt = cand_i
                        break
            chosen.append(nxt)
            chosen_set.add(nxt)

        centroids = vecs_norm[chosen].astype(np.float32, copy=True)
        assign = np.empty(n, dtype=np.int32)
        chunk = 8192

        for _it in range(self.max_iters):
            c_t = centroids.T
            changed = False
            for s0 in range(0, n, chunk):
                e0 = min(n, s0 + chunk)
                new_a = np.argmax(vecs_norm[s0:e0] @ c_t, axis=1).astype(np.int32)
                if _it > 0 and not changed and not np.array_equal(assign[s0:e0], new_a):
                    changed = True
                assign[s0:e0] = new_a

            new_c = np.zeros_like(centroids)
            np.add.at(new_c, assign, vecs_norm)
            norms = np.linalg.norm(new_c, axis=1, keepdims=True)
            nonempty = norms[:, 0] > 1e-12
            if np.any(nonempty):
                new_c[nonempty] /= norms[nonempty]
            if not np.all(nonempty):
                empty_ids = np.flatnonzero(~nonempty)
                for eid in empty_ids.tolist():
                    new_c[eid] = centroids[eid]
            centroids = new_c
            if _it > 0 and not changed:
                break

        # Final assignment consistent with converged centroids
        c_t = centroids.T
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            assign[s0:e0] = np.argmax(vecs_norm[s0:e0] @ c_t, axis=1).astype(np.int32)
        return centroids, assign

    def _assign_chunks(self, vecs_i8: np.ndarray, scales_f16: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Assign all N quantized vectors to centroids in bounded-RAM 8192-row chunks."""
        n = int(vecs_i8.shape[0])
        assign = np.empty(n, dtype=np.int32)
        c_t = np.ascontiguousarray(centroids.T, dtype=np.float32)
        chunk = 8192
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            blk = self._dequant_normalize(vecs_i8[s0:e0], scales_f16[s0:e0])
            assign[s0:e0] = np.argmax(blk @ c_t, axis=1).astype(np.int32)
        return assign

    def build(
        self,
        vecs_i8: np.ndarray,
        scales_f16: np.ndarray,
        bids: Iterable[int] | np.ndarray,
    ) -> None:
        """Build exact or k-means++ IVF INT8 index from quantized vectors and block IDs."""
        v, s, b = self._validate_inputs(vecs_i8, scales_f16, bids)
        self.close()

        n = int(v.shape[0])
        if n == 0:
            return

        # Deduplicate bids keeping last occurrence if caller supplied duplicates
        if len(set(b.tolist())) < n:
            seen: dict[int, int] = {}
            for idx, bid in enumerate(b.tolist()):
                seen[int(bid)] = idx
            keep = sorted(seen.values())
            v = np.ascontiguousarray(v[keep])
            s = np.ascontiguousarray(s[keep])
            b = np.ascontiguousarray(b[keep])
            n = int(v.shape[0])

        self._n_base = n
        self._base_bid_set = None  # Lazily populated only if remove_bids() is called (saves ~40MB at 500k)

        if n < self.ivf_threshold:
            self._use_ivf = False
            self.nlist = 0
            self.centroids = np.zeros((0, self.dim), dtype=np.float32)
            self.offsets = np.array([0, n], dtype=np.int64)
            self.base_i8 = v
            self.base_sc = s
            self.base_bids = b
            return

        max_train = 65536
        if n > max_train:
            rng = np.random.default_rng(self.seed)
            sample_idx = np.sort(rng.choice(n, size=max_train, replace=False))
            vecs_norm = self._dequant_normalize(v[sample_idx], s[sample_idx])
            centroids, _ = self._train_kmeans_pp(vecs_norm, total_n=n)
            assign = self._assign_chunks(v, s, centroids)
        else:
            vecs_norm = self._dequant_normalize(v, s)
            centroids, assign = self._train_kmeans_pp(vecs_norm, total_n=n)
        k = int(centroids.shape[0])
        order = np.argsort(assign, kind="stable")

        self._use_ivf = True
        self.nlist = k
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        counts = np.bincount(assign, minlength=k)
        offsets = np.zeros(k + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        self.offsets = offsets
        self.base_i8 = np.ascontiguousarray(v[order], dtype=np.int8)
        self.base_sc = np.ascontiguousarray(s[order], dtype=np.float16)
        self.base_bids = np.ascontiguousarray(b[order], dtype=np.int64)

    def remove_bids(self, bids: Iterable[int]) -> int:
        """Remove block IDs from the index (tombstones base rows, compacts overlay)."""
        drop = {int(b) for b in bids}
        if not drop:
            return 0
        removed = 0

        ov_drop = {b for b in drop if b in self._ov_bid_to_row}
        if ov_drop:
            removed += len(ov_drop)
            keep_rows = [i for i, b in enumerate(self._ov_bids) if b not in ov_drop]
            self._ov_bids = [self._ov_bids[i] for i in keep_rows]
            self._ov_bid_to_row = {b: idx for idx, b in enumerate(self._ov_bids)}
            if keep_rows:
                self._ov_i8 = np.ascontiguousarray(self._ov_i8[keep_rows], dtype=np.int8)
                self._ov_sc = np.ascontiguousarray(self._ov_sc[keep_rows], dtype=np.float16)
            else:
                self._ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
                self._ov_sc = np.zeros((0,), dtype=np.float16)

        if self._n_base > 0:
            bset = self._ensure_base_bid_set()
            for b in drop:
                if b in bset and b not in self._deleted_bids:
                    self._deleted_bids.add(b)
                    removed += 1
        return removed

    def _materialize_active(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        parts_i8: list[np.ndarray] = []
        parts_sc: list[np.ndarray] = []
        parts_b: list[np.ndarray] = []

        if self._n_base > 0:
            if not self._deleted_bids:
                parts_i8.append(np.asarray(self.base_i8, dtype=np.int8))
                parts_sc.append(np.asarray(self.base_sc, dtype=np.float16))
                parts_b.append(np.asarray(self.base_bids, dtype=np.int64))
            else:
                mask = np.array([int(b) not in self._deleted_bids for b in self.base_bids.tolist()], dtype=bool)
                if np.any(mask):
                    parts_i8.append(np.asarray(self.base_i8[mask], dtype=np.int8))
                    parts_sc.append(np.asarray(self.base_sc[mask], dtype=np.float16))
                    parts_b.append(np.asarray(self.base_bids[mask], dtype=np.int64))

        if self._ov_bids:
            parts_i8.append(self._ov_i8)
            parts_sc.append(self._ov_sc)
            parts_b.append(np.asarray(self._ov_bids, dtype=np.int64))

        if not parts_i8:
            return (
                np.zeros((0, self.dim), dtype=np.int8),
                np.zeros((0,), dtype=np.float16),
                np.zeros((0,), dtype=np.int64),
            )
        if len(parts_i8) == 1:
            return parts_i8[0], parts_sc[0], parts_b[0]
        return (
            np.concatenate(parts_i8, axis=0),
            np.concatenate(parts_sc, axis=0),
            np.concatenate(parts_b, axis=0),
        )

    def add(
        self,
        vecs_i8: np.ndarray,
        scales_f16: np.ndarray,
        bids: Iterable[int] | np.ndarray,
    ) -> None:
        """Incrementally add or update INT8 vectors; promotes exact index to IVF when crossing `ivf_threshold`."""
        v, s, b = self._validate_inputs(vecs_i8, scales_f16, bids)
        m = int(v.shape[0])
        if m == 0:
            return

        if self._n_base == 0 and not self._ov_bids and m >= self.ivf_threshold:
            self.build(v, s, b)
            return

        self.remove_bids(b.tolist())

        # Deduplicate within incoming batch keeping last
        if len(set(b.tolist())) < m:
            seen: dict[int, int] = {}
            for idx, bid in enumerate(b.tolist()):
                seen[int(bid)] = idx
            keep = sorted(seen.values())
            v = np.ascontiguousarray(v[keep])
            s = np.ascontiguousarray(s[keep])
            b = np.ascontiguousarray(b[keep])

        start_idx = len(self._ov_bids)
        for off, bid in enumerate(b.tolist()):
            ib = int(bid)
            self._ov_bid_to_row[ib] = start_idx + off
            self._ov_bids.append(ib)

        if self._ov_i8.shape[0] == 0:
            self._ov_i8 = v
            self._ov_sc = s
        else:
            self._ov_i8 = np.concatenate([self._ov_i8, v], axis=0)
            self._ov_sc = np.concatenate([self._ov_sc, s], axis=0)

        if not self._use_ivf and len(self) >= self.ivf_threshold:
            all_i8, all_sc, all_b = self._materialize_active()
            self.build(all_i8, all_sc, all_b)

    def _score_slice_arrays(
        self,
        q: np.ndarray,
        i8_mat: np.ndarray,
        sc_arr: np.ndarray,
        bids_arr: np.ndarray,
        tomb: set[int] | None,
        allowed_bids: set[int] | None,
        sims_parts: list[np.ndarray],
        bids_parts: list[np.ndarray],
    ) -> int:
        n = int(i8_mat.shape[0])
        if n == 0:
            return 0
        del_b = self._deleted_bids
        if not del_b and not tomb and allowed_bids is None:
            sims = (i8_mat.astype(np.float32) @ q) * sc_arr.astype(np.float32)
            sims_parts.append(sims)
            bids_parts.append(bids_arr)
            return n
        # Pre-scoring candidate masking: filter row indices BEFORE int8->fp32 dequant + dot product!
        b_list = bids_arr.tolist()
        keep_idx: list[int] = []
        for i, ib in enumerate(b_list):
            if del_b and ib in del_b:
                continue
            if tomb and ib in tomb:
                continue
            if allowed_bids is not None and ib not in allowed_bids:
                continue
            keep_idx.append(i)
        if not keep_idx:
            return 0
        idx_arr = np.asarray(keep_idx, dtype=np.int64)
        sims = (i8_mat[idx_arr].astype(np.float32) @ q) * sc_arr[idx_arr].astype(np.float32)
        sims_parts.append(sims)
        bids_parts.append(bids_arr[idx_arr])
        return len(keep_idx)

    def search(
        self,
        query_f32: np.ndarray,
        top_k: int = 32,
        tombstones: set[int] | None = None,
        allowed_bids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return top-k `(bid, cosine_score)` pairs using exact scan (`N < ivf_threshold`) or IVF probing."""
        k = int(top_k)
        if k <= 0 or len(self) == 0:
            return []
        if allowed_bids is not None and len(allowed_bids) == 0:
            return []

        q = np.asarray(query_f32, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"Expected query_f32 dim {self.dim}, got {q.shape[0]}")
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return []
        q = q / q_norm

        sims_parts: list[np.ndarray] = []
        bids_parts: list[np.ndarray] = []

        if self._n_base > 0:
            if self._use_ivf and self.nlist > 0:
                if allowed_bids is not None and len(allowed_bids) <= 4096:
                    # Selective pre-scoring mask: score ONLY the allowed rows directly (zero IVF cluster starvation!)
                    allow_arr = np.fromiter(allowed_bids, dtype=np.int64, count=len(allowed_bids))
                    hit_rows = np.flatnonzero(np.isin(self.base_bids, allow_arr))
                    if hit_rows.size > 0:
                        self._score_slice_arrays(
                            q,
                            self.base_i8[hit_rows],
                            self.base_sc[hit_rows],
                            self.base_bids[hit_rows],
                            tombstones,
                            None,
                            sims_parts,
                            bids_parts,
                        )
                elif allowed_bids is not None:
                    # Broad filter: probe centroids in score order and expand past nprobe until >= k allowed hits found
                    c_scores = self.centroids @ q
                    ordered_cids = np.argsort(-c_scores)
                    kp = min(self.nprobe, self.nlist)
                    found_n = 0
                    for idx_c, cid in enumerate(ordered_cids.tolist()):
                        if idx_c >= kp and found_n >= k:
                            break
                        s = int(self.offsets[cid])
                        e = int(self.offsets[cid + 1])
                        if e > s:
                            found_n += self._score_slice_arrays(
                                q,
                                self.base_i8[s:e],
                                self.base_sc[s:e],
                                self.base_bids[s:e],
                                tombstones,
                                allowed_bids,
                                sims_parts,
                                bids_parts,
                            )
                else:
                    c_scores = self.centroids @ q
                    eff_nprobe = max(self.nprobe, min(20, max(14, self.nlist // 15))) if self.nlist >= 64 else self.nprobe
                    kp = min(eff_nprobe, self.nlist)
                    if kp < self.nlist:
                        probe_cids = np.argpartition(-c_scores, kp - 1)[:kp]
                    else:
                        probe_cids = np.arange(self.nlist, dtype=np.int32)
                    for cid in probe_cids.tolist():
                        s = int(self.offsets[cid])
                        e = int(self.offsets[cid + 1])
                        if e > s:
                            self._score_slice_arrays(
                                q,
                                self.base_i8[s:e],
                                self.base_sc[s:e],
                                self.base_bids[s:e],
                                tombstones,
                                None,
                                sims_parts,
                                bids_parts,
                            )
            else:
                chunk = 4096
                for s0 in range(0, self._n_base, chunk):
                    e0 = min(self._n_base, s0 + chunk)
                    self._score_slice_arrays(
                        q,
                        self.base_i8[s0:e0],
                        self.base_sc[s0:e0],
                        self.base_bids[s0:e0],
                        tombstones,
                        allowed_bids,
                        sims_parts,
                        bids_parts,
                    )

        if self._ov_bids:
            ov_sims = (self._ov_i8.astype(np.float32) @ q) * self._ov_sc.astype(np.float32)
            ov_bids_arr = np.asarray(self._ov_bids, dtype=np.int64)
            if not tombstones and allowed_bids is None:
                sims_parts.append(ov_sims)
                bids_parts.append(ov_bids_arr)
            else:
                keep_ov = [
                    i
                    for i, bid in enumerate(self._ov_bids)
                    if (tombstones is None or bid not in tombstones)
                    and (allowed_bids is None or bid in allowed_bids)
                ]
                if keep_ov:
                    idx_ov = np.asarray(keep_ov, dtype=np.int64)
                    sims_parts.append(ov_sims[idx_ov])
                    bids_parts.append(ov_bids_arr[idx_ov])

        if not sims_parts:
            return []
        all_sims = sims_parts[0] if len(sims_parts) == 1 else np.concatenate(sims_parts)
        all_bids = bids_parts[0] if len(bids_parts) == 1 else np.concatenate(bids_parts)
        total = int(all_sims.size)
        if total == 0:
            return []
        if total > k:
            # Take slightly extra if ties could exist, then exact deterministic sort on (-score, bid)
            k_sel = min(total, k + 8)
            top_idx = np.argpartition(-all_sims, k_sel - 1)[:k_sel]
            cands = [(int(all_bids[i]), float(all_sims[i])) for i in top_idx.tolist()]
        else:
            cands = [(int(b), float(s)) for b, s in zip(all_bids.tolist(), all_sims.tolist())]
        cands.sort(key=lambda x: (-x[1], x[0]))
        return cands[:k]

    def save_mmap(self, cache_dir: str | Path) -> Path:
        """Atomically persist `KVHKIVF1` binary header + centroids/offsets/ids/vectors/scales to `cache_dir`."""
        target = Path(cache_dir)
        target.mkdir(parents=True, exist_ok=True)

        # Compact pending deletions or overlays before persisting
        if self._deleted_bids or self._ov_bids:
            all_i8, all_sc, all_b = self._materialize_active()
            self.build(all_i8, all_sc, all_b)

        stage = target / f".ivf_stage_{os.getpid()}_{time.time_ns()}"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        try:
            flags = _FLAG_USE_IVF if self._use_ivf else 0
            hdr = _IVF_HEADER_STRUCT.pack(
                IVF_BINARY_MAGIC,
                IVF_FORMAT_VERSION,
                int(self.dim),
                int(self._n_base),
                int(self.nlist),
                int(self.ivf_threshold),
                int(self.nprobe),
                flags,
                b"\x00" * 24,
            )
            with (stage / "ann_centroids.bin").open("wb") as fh:
                fh.write(hdr)
                if self.nlist > 0 and self.centroids.size > 0:
                    fh.write(np.ascontiguousarray(self.centroids, dtype=np.float32).tobytes())

            offs = self.offsets if self.offsets.size else np.array([0], dtype=np.int64)
            np.ascontiguousarray(offs, dtype=np.int64).tofile(stage / "ann_offsets.bin")
            np.ascontiguousarray(self.base_bids, dtype=np.int64).tofile(stage / "ann_ids.bin")
            np.ascontiguousarray(self.base_i8, dtype=np.int8).tofile(stage / "ann_vecs.bin")
            np.ascontiguousarray(self.base_sc, dtype=np.float16).tofile(stage / "ann_scales.bin")

            for fp in stage.iterdir():
                safe_replace(fp, target / fp.name)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return target

    @classmethod
    def _load_mmap_impl(cls, instance: "IvfInt8Index | None", cache_dir: str | Path) -> "IvfInt8Index":
        cdir = Path(cache_dir)
        cent_p = cdir / "ann_centroids.bin"
        off_p = cdir / "ann_offsets.bin"
        ids_p = cdir / "ann_ids.bin"
        vecs_p = cdir / "ann_vecs.bin"
        sc_p = cdir / "ann_scales.bin"
        for req in (cent_p, off_p, ids_p, vecs_p, sc_p):
            if not req.is_file():
                raise FileNotFoundError(f"Missing IVF mmap artifact {req}")

        with cent_p.open("rb") as fh:
            hdr = fh.read(_IVF_HEADER_STRUCT.size)
        if len(hdr) != _IVF_HEADER_STRUCT.size:
            raise ValueError(f"Truncated IVF header in {cent_p}")
        magic, ver, dim, n_total, nlist, ivf_thr, nprobe, flags, _res = _IVF_HEADER_STRUCT.unpack(hdr)
        if magic != IVF_BINARY_MAGIC or ver != IVF_FORMAT_VERSION:
            raise ValueError(f"Invalid IVF header magic={magic!r} version={ver}")

        if instance is None:
            obj = cls(dim=int(dim), ivf_threshold=int(ivf_thr), nprobe=int(nprobe))
        else:
            instance.close()
            instance.dim = int(dim)
            instance.ivf_threshold = max(1, int(ivf_thr))
            instance.nprobe = max(1, int(nprobe))
            obj = instance

        obj._n_base = int(n_total)
        obj.nlist = int(nlist)
        obj._use_ivf = bool(flags & _FLAG_USE_IVF) and obj.nlist > 0

        if obj.nlist > 0:
            cent_mm = np.memmap(
                cent_p,
                dtype=np.float32,
                mode="r",
                offset=_IVF_HEADER_STRUCT.size,
                shape=(obj.nlist, obj.dim),
            )
            obj._mmaps.append(cent_mm)
            obj.centroids = cent_mm
        else:
            obj.centroids = np.zeros((0, obj.dim), dtype=np.float32)

        off_len = obj.nlist + 1 if obj.nlist > 0 else (2 if obj._n_base > 0 else 1)
        off_bytes = off_p.stat().st_size
        if off_bytes >= off_len * 8 and off_bytes > 0:
            off_mm = np.memmap(off_p, dtype=np.int64, mode="r", shape=(off_bytes // 8,))
            obj._mmaps.append(off_mm)
            obj.offsets = off_mm
        else:
            obj.offsets = np.array([0], dtype=np.int64)

        if obj._n_base > 0:
            ids_mm = np.memmap(ids_p, dtype=np.int64, mode="r", shape=(obj._n_base,))
            vecs_mm = np.memmap(vecs_p, dtype=np.int8, mode="r", shape=(obj._n_base, obj.dim))
            sc_mm = np.memmap(sc_p, dtype=np.float16, mode="r", shape=(obj._n_base,))
            obj._mmaps.extend([ids_mm, vecs_mm, sc_mm])
            obj.base_bids = ids_mm
            obj.base_i8 = vecs_mm
            obj.base_sc = sc_mm
        else:
            obj.base_bids = np.zeros((0,), dtype=np.int64)
            obj.base_i8 = np.zeros((0, obj.dim), dtype=np.int8)
            obj.base_sc = np.zeros((0,), dtype=np.float16)

        return obj

    load_mmap = _ClassOrInstanceMethod(_load_mmap_impl.__func__)  # type: ignore[assignment]
