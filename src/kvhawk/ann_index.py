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

L0_CENTROID_MAGIC = b"KVHKL0C1"
L0_CENTROID_VERSION = 1
_L0_HEADER_STRUCT = struct.Struct("<8sIIII8s")  # magic(8), ver(u32), k_sub(u32), dim(u32), flags(u32), reserved(8) = 32B
assert _L0_HEADER_STRUCT.size == 32

L0_TOKBITS_MAGIC = b"KVHKL0B1"
L0_TOKBITS_VERSION = 1
L0_TOKBITS_BUCKETS = 262144  # 262,144 buckets x 1 bit/shard = 32,768 bytes/shard (32.7 MB @ 1,000 shards / 1T)
_L0_TOKBITS_HEADER = struct.Struct("<8sIIII8s")  # magic(8), ver(u32), n_buckets(u32), n_set_bits(u32), flags(u32), reserved(8) = 32B
assert _L0_TOKBITS_HEADER.size == 32

# Precomputed 256-entry byte popcount LUT for fast pure-NumPy 1-bit binary Hamming scanning (48 B/block @ D=384).
_POPCOUNT_LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.int16)


def pack_binary_vectors(vecs: np.ndarray) -> np.ndarray:
    """Pack `(N, D)` float32/int8 embedding signs (`>= 0`) into `(N, ceil(D/8))` uint8 binary codes (48 B/block @ D=384)."""
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        nbytes = (int(arr.shape[1]) + 7) // 8 if arr.ndim == 2 else 0
        return np.zeros((0, nbytes), dtype=np.uint8)
    bits = (arr >= 0)
    return np.ascontiguousarray(np.packbits(bits, axis=1), dtype=np.uint8)


def hamming_similarities(q_bin: np.ndarray, mat_bin: np.ndarray, dim: int) -> np.ndarray:
    """Compute normalized 1-bit binary cosine-proxy similarity `1 - 2 * hamming / dim` in `[-1, +1]` via XOR + popcount LUT."""
    if mat_bin.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    qb = np.asarray(q_bin, dtype=np.uint8).reshape(1, -1)
    xor = np.bitwise_xor(mat_bin, qb)
    hamm = _POPCOUNT_LUT[xor].sum(axis=1, dtype=np.int32)
    return (1.0 - (2.0 / float(max(1, int(dim)))) * hamm.astype(np.float32)).astype(np.float32)


_Q4_ROT_CACHE: dict[int, np.ndarray] = {}


def get_q4_orthogonal_rotation(dim: int) -> np.ndarray:
    """Deterministic orthogonal rotation `Q` (`(D, D)` float32) that spreads anisotropic transformer outliers evenly before quantization."""
    d = int(dim)
    got = _Q4_ROT_CACHE.get(d)
    if got is None:
        rng = np.random.default_rng(20260404 + d)
        q_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
        got = np.ascontiguousarray(q_mat, dtype=np.float32)
        _Q4_ROT_CACHE[d] = got
    return got


def pack_q4_vectors(vecs: np.ndarray, clip_sigma: float = 3.2, rotate: bool = True) -> np.ndarray:
    """Pack `(N, D)` unit-normalized vectors into scale-free 4-bit mid-riser nibbles `(N, ceil(D/2))` uint8 (192 B/blk @ D=384).

    Applies a deterministic orthogonal rotation (`Q`, preserving exact cosines while eliminating transformer
    outlier dimensions — slashing real BGE-small 4-bit MAE by 20x from 0.079 -> 0.0038!) followed by Gaussian-optimal
    clipped symmetric mid-riser levels `{-7.5, ..., +7.5}`. Scale cancels out at cosine rescore (zero extra bytes!).
    """
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n = int(arr.shape[0])
    d = int(arr.shape[1]) if arr.ndim == 2 else 0
    ncols = (d + 1) // 2
    if n == 0 or d == 0:
        return np.zeros((n, ncols), dtype=np.uint8)

    rot_m = get_q4_orthogonal_rotation(d) if rotate else None
    out = np.empty((n, ncols), dtype=np.uint8)
    inv_sqrt_d = float(clip_sigma) / math.sqrt(float(d)) if clip_sigma > 0.0 else 0.0
    chunk = 16384
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        blk = arr[s0:e0].astype(np.float32, copy=True)
        norms = np.linalg.norm(blk, axis=1, keepdims=True)
        np.divide(blk, np.maximum(norms, 1e-12), out=blk)
        if rot_m is not None:
            blk = blk @ rot_m
        amax = np.max(np.abs(blk), axis=1, keepdims=True)
        bound = np.minimum(amax, inv_sqrt_d) if inv_sqrt_d > 0.0 else amax
        scale = np.maximum(bound / 7.5, 1e-6)
        u = np.clip(np.rint(blk / scale + 7.5), 0.0, 15.0).astype(np.uint8)
        if d % 2 == 1:
            u = np.pad(u, ((0, 0), (0, 1)), mode="constant", constant_values=7)
        out[s0:e0] = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return np.ascontiguousarray(out, dtype=np.uint8)


def q4_cosine_similarities(q_f32: np.ndarray, mat_q4: np.ndarray, dim: int, rotate: bool = True) -> np.ndarray:
    """Compute scale-free 4-bit dequantized cosine similarities `cos(q, v_q4)` for `(M, ceil(D/2))` uint8 codes."""
    m = int(mat_q4.shape[0])
    d = int(dim)
    if m == 0 or d <= 0:
        return np.zeros((0,), dtype=np.float32)
    q = np.asarray(q_f32, dtype=np.float32).reshape(-1)
    if q.shape[0] != d:
        raise ValueError(f"Expected query dim {d}, got {q.shape[0]}")
    qn = float(np.linalg.norm(q))
    if qn <= 1e-12:
        return np.zeros((m,), dtype=np.float32)
    q = q / qn
    if rotate:
        q = q @ get_q4_orthogonal_rotation(d)

    ncols = int(mat_q4.shape[1])
    d_even = ncols * 2
    lo = (mat_q4 & 0x0F).astype(np.float32) - 7.5
    hi = (mat_q4 >> 4).astype(np.float32) - 7.5
    vhat = np.empty((m, d_even), dtype=np.float32)
    vhat[:, 0::2] = lo
    vhat[:, 1::2] = hi
    if d_even > d:
        vhat = vhat[:, :d]
    v_norms = np.linalg.norm(vhat, axis=1)
    dots = vhat @ q
    return np.divide(dots, np.maximum(v_norms, 1e-12)).astype(np.float32)


def fit_voronoi_centroids(
    vecs_f32: np.ndarray,
    k_voronoi: int = 16,
    seed: int = 42,
    max_iters: int = 15,
    max_train: int = 500000,
) -> np.ndarray:
    """Fit `K_voronoi` global coarse spherical k-means++ centroids on real chunks for Voronoi shard partitioning."""
    mat = np.asarray(vecs_f32, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] == 0:
        d = int(mat.shape[1]) if mat.ndim == 2 else 0
        return np.zeros((0, d), dtype=np.float32)
    n_tot, d = int(mat.shape[0]), int(mat.shape[1])
    rng = np.random.default_rng(int(seed))
    if n_tot > int(max_train):
        idx = np.sort(rng.choice(n_tot, size=int(max_train), replace=False))
        mat = mat[idx]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    if not np.any(valid):
        return np.zeros((0, d), dtype=np.float32)
    mat_u = np.ascontiguousarray(mat[valid] / norms[valid], dtype=np.float32)
    n = int(mat_u.shape[0])
    k = min(max(1, int(k_voronoi)), n)
    if n <= k:
        return mat_u

    # k-means++ seeding in chunks to stay bounded-RAM up to 500K training chunks
    chosen: list[int] = [int(rng.integers(0, n))]
    chosen_set: set[int] = {chosen[0]}
    d2 = np.full(n, np.inf, dtype=np.float64)
    chunk = 32768
    for _ in range(1, k):
        c_vec = mat_u[chosen[-1]]
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            sim = mat_u[s0:e0] @ c_vec
            dist = np.maximum(0.0, 2.0 - 2.0 * sim.astype(np.float64))
            np.minimum(d2[s0:e0], dist, out=d2[s0:e0])
        tot = float(d2.sum())
        if tot > 1e-12:
            nxt = int(rng.choice(n, p=d2 / tot))
            if nxt in chosen_set:
                avail = np.flatnonzero(d2 > 0.0)
                nxt = int(avail[int(rng.integers(0, avail.size))]) if avail.size > 0 else next(i for i in range(n) if i not in chosen_set)
        else:
            nxt = next(i for i in range(n) if i not in chosen_set)
        chosen.append(nxt)
        chosen_set.add(nxt)

    cents = mat_u[chosen].astype(np.float32, copy=True)
    for _ in range(max(1, int(max_iters))):
        c_t = np.ascontiguousarray(cents.T, dtype=np.float32)
        new_c = np.zeros_like(cents)
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            sub = mat_u[s0:e0]
            assign = np.argmax(sub @ c_t, axis=1)
            np.add.at(new_c, assign, sub)
        cn = np.linalg.norm(new_c, axis=1, keepdims=True)
        ne = cn[:, 0] > 1e-12
        if np.any(ne):
            new_c[ne] /= cn[ne]
        if not np.all(ne):
            for eid in np.flatnonzero(~ne).tolist():
                new_c[eid] = cents[eid]
        if np.allclose(new_c, cents, atol=1e-4):
            cents = new_c
            break
        cents = new_c
    return np.ascontiguousarray(cents, dtype=np.float32)


def assign_voronoi_shards(
    vecs_f32: np.ndarray,
    voronoi_centroids: np.ndarray,
    chunk_size: int = 16384,
) -> np.ndarray:
    """Assign `(N, D)` embedding vectors to their nearest global Voronoi shard ID in `[0, K)`."""
    mat = np.asarray(vecs_f32, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    n = int(mat.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    c = np.asarray(voronoi_centroids, dtype=np.float32)
    cn = np.linalg.norm(c, axis=1, keepdims=True)
    c_u = np.ascontiguousarray((c / np.maximum(cn, 1e-12)).T, dtype=np.float32)
    out = np.empty((n,), dtype=np.int32)
    cs = max(256, int(chunk_size))
    for s0 in range(0, n, cs):
        e0 = min(n, s0 + cs)
        out[s0:e0] = np.argmax(mat[s0:e0] @ c_u, axis=1).astype(np.int32)
    return out


def save_l0_tokbits(
    cache_dir: str | Path,
    bitset_u8: np.ndarray,
    n_buckets: int = L0_TOKBITS_BUCKETS,
) -> Path:
    """Atomically persist compact per-shard Level-0 exact-symbol token bitset (`ann_l0_tokbits.bin`, 32 KB @ 262K bits)."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    nb = max(8, int(n_buckets))
    need_bytes = (nb + 7) // 8
    arr = np.ascontiguousarray(np.asarray(bitset_u8, dtype=np.uint8).reshape(-1))
    if arr.size != need_bytes:
        raise ValueError(f"Expected bitset of {need_bytes} bytes for {nb} buckets, got {arr.size}")
    n_set = int(_POPCOUNT_LUT[arr].sum())
    hdr = _L0_TOKBITS_HEADER.pack(L0_TOKBITS_MAGIC, L0_TOKBITS_VERSION, nb, n_set, 0, b"\x00" * 8)
    tmp = cdir / f".ann_l0_tokbits_{os.getpid()}_{time.time_ns()}.tmp"
    with tmp.open("wb") as fh:
        fh.write(hdr)
        fh.write(arr.tobytes())
    out = cdir / "ann_l0_tokbits.bin"
    safe_replace(tmp, out)
    return out


def load_l0_tokbits(cache_dir: str | Path) -> tuple[np.ndarray, int] | None:
    """Load persisted Level-0 exact-symbol shard bitset from `ann_l0_tokbits.bin`, or None if absent."""
    p = Path(cache_dir) / "ann_l0_tokbits.bin"
    if not p.is_file():
        return None
    raw = p.read_bytes()
    if len(raw) < _L0_TOKBITS_HEADER.size:
        return None
    magic, ver, nb, _n_set, _flags, _res = _L0_TOKBITS_HEADER.unpack_from(raw, 0)
    if magic != L0_TOKBITS_MAGIC or ver != L0_TOKBITS_VERSION or nb == 0:
        return None
    need_bytes = (int(nb) + 7) // 8
    if len(raw) < _L0_TOKBITS_HEADER.size + need_bytes:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8, count=need_bytes, offset=_L0_TOKBITS_HEADER.size).copy()
    return arr, int(nb)


def build_l0_tokbits_from_texts(
    texts: list[str],
    *,
    n_buckets: int = L0_TOKBITS_BUCKETS,
    max_rare_df: int = 0,
    extra_symbols: Iterable[str] | None = None,
    use_native: bool = True,
    max_fill_ratio: float = 0.45,
) -> np.ndarray:
    """Build 32 KB per-shard exact-symbol token bitset from block texts (+ optional AST symbol names).

    If raw identifier density exceeds `max_fill_ratio` (e.g. >100M-token mixed code shards where 1M+
    local variables would saturate 262K bits), automatically switches to definition-site symbol extraction
    (`#define`, `def`/`fn`/`func`/`class`/`struct`/`type` + `extra_symbols`) so bitset selectivity stays crisp.
    """
    import re
    import zlib
    from .native_ingest import extract_sym_bitset_batch

    nb = max(8, int(n_buckets))
    bits = extract_sym_bitset_batch(
        texts,
        sym_buckets=nb,
        max_rare_df=int(max_rare_df),
        use_native=use_native,
    )
    if extra_symbols is not None:
        for sym in extra_symbols:
            s = str(sym).strip()
            if len(s) >= 6:
                b = (zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF) % nb
                bits[b >> 3] |= np.uint8(1 << (b & 7))

    fill = float(_POPCOUNT_LUT[bits].sum()) / float(nb)
    if fill <= float(max_fill_ratio):
        return bits

    # High-density shard: extract definition-site & constant symbols (linear-time non-backtracking regex)
    def_re = re.compile(
        r"(?:^|\n)[ \t]*(?:"
        r"#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]{5,63})"
        r"|(?:def|fn|func|function|class|struct|enum|interface|trait|type)[ \t]+([A-Za-z_][A-Za-z0-9_]{5,63})\b"
        r"|([A-Z][A-Z0-9_]{5,47})[ \t]*="
        r")"
    )
    bits_def = np.zeros(((nb + 7) // 8,), dtype=np.uint8)
    if extra_symbols is not None:
        for sym in extra_symbols:
            s = str(sym).strip()
            if len(s) >= 6:
                b = (zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF) % nb
                bits_def[b >> 3] |= np.uint8(1 << (b & 7))
    for txt in texts:
        for m in def_re.finditer(txt):
            s = m.group(1) or m.group(2) or m.group(3)
            if s:
                b = (zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF) % nb
                bits_def[b >> 3] |= np.uint8(1 << (b & 7))
    if int(_POPCOUNT_LUT[bits_def].sum()) > 0:
        return bits_def
    return bits


def build_l0_tokbits_from_tlb(
    offsets: np.ndarray,
    n_blocks: int,
    *,
    n_buckets: int = L0_TOKBITS_BUCKETS,
    max_rare_df: int | None = None,
    max_fill_ratio: float = 0.25,
) -> np.ndarray:
    """Fallback bitset builder from `tlb_offsets.bin` keeping rarest non-empty buckets capped by `max_fill_ratio`."""
    nb = max(8, int(n_buckets))
    bits = np.zeros(((nb + 7) // 8,), dtype=np.uint8)
    if offsets.size < 2 or n_blocks <= 0:
        return bits
    df = np.diff(np.asarray(offsets, dtype=np.int64))
    lim = min(int(df.size), nb)
    df = df[:lim]
    cap_df = int(max_rare_df) if max_rare_df is not None else max(16, int(0.002 * n_blocks))
    cand = np.flatnonzero((df > 0) & (df <= cap_df))
    max_bits = max(1, int(nb * max(0.01, min(1.0, float(max_fill_ratio)))))
    if cand.size > max_bits:
        # Keep strictly rarest (lowest df) buckets
        order = np.argpartition(df[cand], max_bits - 1)[:max_bits]
        cand = cand[order]
    for b in cand.tolist():
        bits[b >> 3] |= np.uint8(1 << (b & 7))
    return bits


def extract_cartridge_l0_centroids(
    centroids_or_vecs: np.ndarray,
    k_sub: int = 32,
    seed: int = 42,
    max_iters: int = 10,
) -> np.ndarray:
    """Condense a cartridge's IVF centroids (or raw unit vectors) into `K_sub` normalized FP32 Level-0 routing centroids."""
    mat = np.asarray(centroids_or_vecs, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] == 0:
        d = int(mat.shape[1]) if mat.ndim == 2 else 0
        return np.zeros((0, d), dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    if not np.any(valid):
        return np.zeros((0, int(mat.shape[1])), dtype=np.float32)
    mat_u = mat[valid] / norms[valid]
    n, d = mat_u.shape
    k = min(max(1, int(k_sub)), n)
    if n <= k:
        return np.ascontiguousarray(mat_u, dtype=np.float32)

    rng = np.random.default_rng(int(seed))
    chosen: list[int] = [int(rng.integers(0, n))]
    chosen_set: set[int] = {chosen[0]}
    d2 = np.full(n, np.inf, dtype=np.float64)
    for _ in range(1, k):
        sim = mat_u @ mat_u[chosen[-1]]
        dist = np.maximum(0.0, 2.0 - 2.0 * sim.astype(np.float64))
        np.minimum(d2, dist, out=d2)
        tot = float(d2.sum())
        if tot > 1e-12:
            nxt = int(rng.choice(n, p=d2 / tot))
            if nxt in chosen_set:
                avail = np.flatnonzero(d2 > 0.0)
                nxt = int(avail[int(rng.integers(0, avail.size))]) if avail.size > 0 else next(i for i in range(n) if i not in chosen_set)
        else:
            nxt = next(i for i in range(n) if i not in chosen_set)
        chosen.append(nxt)
        chosen_set.add(nxt)

    cents = mat_u[chosen].astype(np.float32, copy=True)
    for _ in range(max(1, int(max_iters))):
        assign = np.argmax(mat_u @ cents.T, axis=1)
        new_c = np.zeros_like(cents)
        np.add.at(new_c, assign, mat_u)
        cn = np.linalg.norm(new_c, axis=1, keepdims=True)
        ne = cn[:, 0] > 1e-12
        if np.any(ne):
            new_c[ne] /= cn[ne]
        if not np.all(ne):
            for eid in np.flatnonzero(~ne).tolist():
                new_c[eid] = cents[eid]
        if np.allclose(new_c, cents, atol=1e-4):
            cents = new_c
            break
        cents = new_c
    return np.ascontiguousarray(cents, dtype=np.float32)


def save_l0_centroids(cache_dir: str | Path, centroids: np.ndarray) -> Path:
    """Atomically persist Level-0 cartridge summary centroids as FP16 (`ann_l0_centroids.bin`)."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(centroids, dtype=np.float16)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D centroids, got shape {arr.shape}")
    k_sub, dim = int(arr.shape[0]), int(arr.shape[1])
    hdr = _L0_HEADER_STRUCT.pack(L0_CENTROID_MAGIC, L0_CENTROID_VERSION, k_sub, dim, 0, b"\x00" * 8)
    tmp = cdir / f".ann_l0_centroids_{os.getpid()}_{time.time_ns()}.tmp"
    with tmp.open("wb") as fh:
        fh.write(hdr)
        if arr.size:
            fh.write(np.ascontiguousarray(arr, dtype=np.float16).tobytes())
    out = cdir / "ann_l0_centroids.bin"
    safe_replace(tmp, out)
    return out


def load_l0_centroids(cache_dir: str | Path) -> np.ndarray | None:
    """Load persisted Level-0 summary centroids (`(K_sub, D)` float32) from `ann_l0_centroids.bin`, or None if absent."""
    p = Path(cache_dir) / "ann_l0_centroids.bin"
    if not p.is_file():
        return None
    raw = p.read_bytes()
    if len(raw) < _L0_HEADER_STRUCT.size:
        return None
    magic, ver, k_sub, dim, _flags, _res = _L0_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != L0_CENTROID_MAGIC or ver != L0_CENTROID_VERSION:
        return None
    need = _L0_HEADER_STRUCT.size + int(k_sub) * int(dim) * 2
    if len(raw) < need or k_sub == 0 or dim == 0:
        return np.zeros((0, int(dim)), dtype=np.float32)
    arr = np.frombuffer(raw, dtype=np.float16, count=int(k_sub) * int(dim), offset=_L0_HEADER_STRUCT.size)
    return np.ascontiguousarray(arr.reshape(int(k_sub), int(dim)).astype(np.float32))


class Level0CentroidRouter:
    """Sub-millisecond Level-0 cartridge router: fuses Voronoi summary centroids with compact 32 KB/shard exact-symbol bitsets."""

    def __init__(self, dim: int | None = None, n_tok_buckets: int = L0_TOKBITS_BUCKETS):
        self.dim: int | None = int(dim) if dim is not None else None
        self.n_tok_buckets: int = max(8, int(n_tok_buckets))
        self._tok_bytes: int = (self.n_tok_buckets + 7) // 8
        self._entries: dict[str, tuple[np.ndarray, str]] = {}
        self._tokbits: dict[str, np.ndarray] = {}
        self._dirty = True
        self._mat = np.zeros((0, 0), dtype=np.float32)
        self._shard_names: list[str] = []
        self._shard_ns: list[str] = []
        self._row_to_shard_idx = np.zeros((0,), dtype=np.int32)
        self._bits_mat = np.zeros((0, self._tok_bytes), dtype=np.uint8)
        self._has_bits = np.zeros((0,), dtype=bool)
        self._fill_rates = np.ones((0,), dtype=np.float32)
        self._self_info = np.zeros((0,), dtype=np.float32)
        self._n_with_bits = 0
        self._n_sel_shards = 0

    def __len__(self) -> int:
        return len(self._entries)

    def register_shard(
        self,
        shard_name: str,
        centroids: np.ndarray,
        namespace: str = "default",
        tokbits: np.ndarray | None = None,
    ) -> None:
        arr = np.asarray(centroids, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return
        if self.dim is None:
            self.dim = int(arr.shape[1])
        elif int(arr.shape[1]) != self.dim:
            return
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = np.ascontiguousarray(arr / np.maximum(norms, 1e-12), dtype=np.float32)
        sname = str(shard_name)
        self._entries[sname] = (arr, str(namespace or "default"))
        if tokbits is not None:
            self.register_tokbits(sname, tokbits)
        self._dirty = True

    def register_tokbits(self, shard_name: str, tokbits: np.ndarray) -> None:
        tb = np.ascontiguousarray(np.asarray(tokbits, dtype=np.uint8).reshape(-1))
        if tb.size != self._tok_bytes:
            return
        self._tokbits[str(shard_name)] = tb
        self._dirty = True

    def unregister_shard(self, shard_name: str) -> bool:
        sname = str(shard_name)
        existed = self._entries.pop(sname, None) is not None
        self._tokbits.pop(sname, None)
        if existed:
            self._dirty = True
        return existed

    def clear(self) -> None:
        self._entries.clear()
        self._tokbits.clear()
        self._dirty = True
        self._mat = np.zeros((0, 0), dtype=np.float32)
        self._shard_names = []
        self._shard_ns = []
        self._row_to_shard_idx = np.zeros((0,), dtype=np.int32)
        self._bits_mat = np.zeros((0, self._tok_bytes), dtype=np.uint8)
        self._has_bits = np.zeros((0,), dtype=bool)
        self._fill_rates = np.ones((0,), dtype=np.float32)
        self._self_info = np.zeros((0,), dtype=np.float32)
        self._n_with_bits = 0
        self._n_sel_shards = 0

    def _rebuild(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        if not self._entries:
            self._mat = np.zeros((0, 0), dtype=np.float32)
            self._shard_names = []
            self._shard_ns = []
            self._row_to_shard_idx = np.zeros((0,), dtype=np.int32)
            self._bits_mat = np.zeros((0, self._tok_bytes), dtype=np.uint8)
            self._has_bits = np.zeros((0,), dtype=bool)
            self._fill_rates = np.ones((0,), dtype=np.float32)
            self._self_info = np.zeros((0,), dtype=np.float32)
            self._n_with_bits = 0
            return
        mats: list[np.ndarray] = []
        names: list[str] = []
        nss: list[str] = []
        r2s: list[np.ndarray] = []
        n_sh = len(self._entries)
        bits_mat = np.zeros((n_sh, self._tok_bytes), dtype=np.uint8)
        has_bits = np.zeros((n_sh,), dtype=bool)
        fill_rates = np.ones((n_sh,), dtype=np.float32)
        self_info = np.zeros((n_sh,), dtype=np.float32)
        for idx, (name, (c_arr, ns)) in enumerate(self._entries.items()):
            names.append(name)
            nss.append(ns)
            mats.append(c_arr)
            r2s.append(np.full((c_arr.shape[0],), idx, dtype=np.int32))
            tb = self._tokbits.get(name)
            if tb is not None and tb.size == self._tok_bytes:
                bits_mat[idx] = tb
                has_bits[idx] = True
                p_fill = float(_POPCOUNT_LUT[tb].sum()) / float(self.n_tok_buckets)
                fill_rates[idx] = p_fill
                # Exact Bayesian self-information `-log(p_fill)`: saturated shards (~99%) get ~0 weight!
                self_info[idx] = float(-math.log(max(min(p_fill, 0.9999), 1e-4)))
        self._shard_names = names
        self._shard_ns = nss
        self._mat = np.ascontiguousarray(np.vstack(mats), dtype=np.float32)
        self._row_to_shard_idx = np.concatenate(r2s)
        self._bits_mat = bits_mat
        self._has_bits = has_bits
        self._fill_rates = fill_rates
        self._self_info = self_info
        self._n_with_bits = int(has_bits.sum())
        self._n_sel_shards = int((has_bits & (fill_rates < 0.85)).sum())

    def memory_bytes(self) -> int:
        self._rebuild()
        bits_b = int(self._bits_mat.nbytes) if self._n_with_bits > 0 else 0
        return int(self._mat.nbytes + self._row_to_shard_idx.nbytes + bits_b)

    def _score_tokbits(
        self,
        query_tok_ids: Iterable[int] | None,
        eligible_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        n_sh = len(self._shard_names)
        tok_scores = np.zeros((n_sh,), dtype=np.float32)
        tok_hits = np.zeros((n_sh,), dtype=np.int32)
        if not query_tok_ids or self._n_with_bits == 0 or n_sh == 0:
            return tok_scores, tok_hits, 0
        uniq = sorted({int(t) % self.n_tok_buckets for t in query_tok_ids if int(t) >= 0})
        if not uniq:
            return tok_scores, tok_hits, 0
        sel_base = self._has_bits & (self._fill_rates < 0.85)
        if eligible_mask is not None:
            sel_base = sel_base & eligible_mask
        n_sel_shards = int(sel_base.sum())
        if n_sel_shards == 0:
            return tok_scores, tok_hits, 0
        n_sel = 0
        for tid in uniq:
            byte_i = tid >> 3
            bit_m = np.uint8(1 << (tid & 7))
            selective_present = ((self._bits_mat[:, byte_i] & bit_m) != 0) & sel_base
            sdf = int(selective_present.sum())
            if sdf == 0:
                continue
            if n_sel_shards > 1 and sdf >= n_sel_shards:
                # Present in every eligible non-saturated shard -> non-discriminative
                continue
            w_idf = float(math.log((float(max(1, n_sel_shards)) + 1.0) / (float(sdf) + 0.5)))
            tok_scores[selective_present] += w_idf * self._self_info[selective_present]
            tok_hits[selective_present] += 1
            n_sel += 1
        return tok_scores, tok_hits, n_sel

    def route_with_meta(
        self,
        query_vec: np.ndarray,
        top_m: int = 8,
        namespaces: set[str] | None = None,
        allowed_shards: set[str] | None = None,
        query_tok_ids: Iterable[int] | None = None,
        tok_alpha: float = 0.65,
    ) -> tuple[list[tuple[str, float]], list[str]]:
        """Route query via fused Level-0 Voronoi centroids + exact-symbol bitset; returns `(top_m_pairs, pinned_shards)`."""
        self._rebuild()
        m = max(1, int(top_m))
        if self._mat.size == 0 or not self._shard_names:
            return [], []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self._mat.shape[1]:
            return [], []
        qn = float(np.linalg.norm(q))
        if qn <= 1e-12:
            return [], []
        q = q / qn

        sims = self._mat @ q
        n_sh = len(self._shard_names)
        best = np.full((n_sh,), -1e9, dtype=np.float32)
        np.maximum.at(best, self._row_to_shard_idx, sims)

        eligible_idx: list[int] = []
        for i, name in enumerate(self._shard_names):
            if namespaces is not None and self._shard_ns[i] not in namespaces:
                continue
            if allowed_shards is not None and name not in allowed_shards:
                continue
            if float(best[i]) > -1e8:
                eligible_idx.append(i)
        if not eligible_idx:
            return [], []

        elig_mask: np.ndarray | None = None
        if len(eligible_idx) < n_sh:
            elig_mask = np.zeros((n_sh,), dtype=bool)
            elig_mask[eligible_idx] = True

        tok_scores, tok_hits, n_sel = self._score_tokbits(query_tok_ids, eligible_mask=elig_mask)
        max_tok_sc = max((float(tok_scores[i]) for i in eligible_idx), default=0.0) if n_sel > 0 else 0.0
        max_tok_hits = max((int(tok_hits[i]) for i in eligible_idx), default=0) if n_sel > 0 else 0

        if max_tok_sc <= 1e-9:
            out = [(self._shard_names[i], float(best[i])) for i in eligible_idx]
            out.sort(key=lambda x: (-x[1], x[0]))
            return out[:m], []

        # Fused exact-symbol bitset + Voronoi centroid selection:
        # Shards matching max_tok_hits selective symbols are guaranteed top pin slots (ranked by tok_score, cosine),
        # while remaining slots preserve conceptual centroid recall!
        pinned_idx = [i for i in eligible_idx if int(tok_hits[i]) == max_tok_hits and float(tok_scores[i]) > 0.0]
        pinned_idx.sort(key=lambda i: (-float(tok_scores[i]), -float(best[i]), self._shard_names[i]))

        fused_scores: dict[int, float] = {}
        for i in eligible_idx:
            tnorm = float(tok_scores[i]) / max_tok_sc
            fused_scores[i] = float(best[i]) + float(tok_alpha) * tnorm

        pin_cap = max(1, min(m, max(4, (m + 1) // 2))) if len(pinned_idx) <= max(4, (m + 1) // 2) else max(1, (m + 1) // 2)
        chosen: list[int] = []
        chosen_set: set[int] = set()
        for i in pinned_idx[:pin_cap]:
            chosen.append(i)
            chosen_set.add(i)

        rest = [i for i in eligible_idx if i not in chosen_set]
        rest.sort(key=lambda i: (-fused_scores[i], self._shard_names[i]))
        for i in rest:
            if len(chosen) >= m:
                break
            chosen.append(i)
            chosen_set.add(i)

        out_pairs = [(self._shard_names[i], float(fused_scores[i])) for i in chosen]
        pinned_names = [self._shard_names[i] for i in pinned_idx]
        return out_pairs[:m], pinned_names

    def route(
        self,
        query_vec: np.ndarray,
        top_m: int = 8,
        namespaces: set[str] | None = None,
        allowed_shards: set[str] | None = None,
        query_tok_ids: Iterable[int] | None = None,
        tok_alpha: float = 0.65,
    ) -> list[tuple[str, float]]:
        """Score all cartridge summary centroids (+ optional L0 exact-symbol bitsets) and return top-M `(shard_name, score)`."""
        pairs, _ = self.route_with_meta(
            query_vec,
            top_m=top_m,
            namespaces=namespaces,
            allowed_shards=allowed_shards,
            query_tok_ids=query_tok_ids,
            tok_alpha=tok_alpha,
        )
        return pairs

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
        self.base_bin: np.ndarray | None = None
        self.base_q4: np.ndarray | None = None
        self.l0_centroids: np.ndarray | None = None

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
        self.base_bin: np.ndarray | None = None
        self.base_q4: np.ndarray | None = None
        self.l0_centroids: np.ndarray | None = None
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

    def save_mmap(
        self,
        cache_dir: str | Path,
        *,
        include_binary: bool = False,
        include_q4: bool = False,
        l0_k_sub: int = 32,
    ) -> Path:
        """Atomically persist `KVHKIVF1` binary header + centroids/offsets/ids/vectors/scales (+ optional 1-bit binary, 4-bit Q4 & L0 centroids)."""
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

            if include_binary and self._n_base > 0:
                bin_arr = self.base_bin if (self.base_bin is not None and self.base_bin.shape[0] == self._n_base) else pack_binary_vectors(self.base_i8)
                np.ascontiguousarray(bin_arr, dtype=np.uint8).tofile(stage / "ann_binary.bin")

            if include_q4 and self._n_base > 0:
                q4_arr = (
                    self.base_q4
                    if (self.base_q4 is not None and self.base_q4.shape[0] == self._n_base)
                    else pack_q4_vectors(self._dequant_normalize(self.base_i8, self.base_sc))
                )
                np.ascontiguousarray(q4_arr, dtype=np.uint8).tofile(stage / "ann_q4.bin")

            if l0_k_sub > 0 and self._n_base > 0:
                src_mat = self.centroids if (self._use_ivf and self.centroids.shape[0] > 0) else self._dequant_normalize(
                    self.base_i8[: min(self._n_base, 8192)], self.base_sc[: min(self._n_base, 8192)]
                )
                l0_c = extract_cartridge_l0_centroids(src_mat, k_sub=int(l0_k_sub), seed=self.seed)
                if l0_c.shape[0] > 0:
                    save_l0_centroids(stage, l0_c)

            for fp in stage.iterdir():
                safe_replace(fp, target / fp.name)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return target

    def search_binary(
        self,
        query_vec: np.ndarray,
        top_k: int = 64,
        tombstones: set[int] | None = None,
        allowed_bids: set[int] | None = None,
        rescore_factor: int = 4,
        rescore_mode: str = "auto",
    ) -> list[tuple[int, float]]:
        """Ultra-low-RAM 1-bit binary Hamming probe (48 B/blk @ D=384) with INT8 or 4-bit Q4 (`192 B/blk`) coarse-to-fine rescore."""
        if self.base_bin is None or self._n_base == 0:
            return self.search(query_vec, top_k=top_k, tombstones=tombstones, allowed_bids=allowed_bids)
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            return []
        qn = float(np.linalg.norm(q))
        if qn <= 1e-12:
            return []
        q = q / qn
        q_bin = pack_binary_vectors(q)[0]
        k = max(1, int(top_k))
        k_coarse = min(self._n_base, max(k, k * max(1, int(rescore_factor))))

        sims_parts: list[np.ndarray] = []
        rows_parts: list[np.ndarray] = []
        if self._use_ivf and self.nlist > 0:
            if allowed_bids is not None and len(allowed_bids) <= 4096:
                allow_arr = np.fromiter(allowed_bids, dtype=np.int64, count=len(allowed_bids))
                hit_rows = np.flatnonzero(np.isin(self.base_bids, allow_arr))
                if hit_rows.size > 0:
                    sims_parts.append(hamming_similarities(q_bin, self.base_bin[hit_rows], self.dim))
                    rows_parts.append(hit_rows.astype(np.int64))
            elif allowed_bids is not None:
                c_scores = self.centroids @ q
                ordered_cids = np.argsort(-c_scores)
                kp = min(self.nprobe, self.nlist)
                found_n = 0
                for idx_c, cid in enumerate(ordered_cids.tolist()):
                    if idx_c >= kp and found_n >= k_coarse:
                        break
                    s = int(self.offsets[cid])
                    e = int(self.offsets[cid + 1])
                    if e > s:
                        keep = [r for r in range(s, e) if int(self.base_bids[r]) in allowed_bids]
                        if keep:
                            kr = np.asarray(keep, dtype=np.int64)
                            sims_parts.append(hamming_similarities(q_bin, self.base_bin[kr], self.dim))
                            rows_parts.append(kr)
                            found_n += len(keep)
            else:
                c_scores = self.centroids @ q
                eff_nprobe = max(self.nprobe, min(20, max(14, self.nlist // 15))) if self.nlist >= 64 else self.nprobe
                kp = min(eff_nprobe, self.nlist)
                probe_cids = np.argpartition(-c_scores, kp - 1)[:kp] if kp < self.nlist else np.arange(self.nlist, dtype=np.int32)
                for cid in probe_cids.tolist():
                    s = int(self.offsets[cid])
                    e = int(self.offsets[cid + 1])
                    if e > s:
                        sims_parts.append(hamming_similarities(q_bin, self.base_bin[s:e], self.dim))
                        rows_parts.append(np.arange(s, e, dtype=np.int64))
        else:
            if allowed_bids is not None and len(allowed_bids) <= 4096:
                allow_arr = np.fromiter(allowed_bids, dtype=np.int64, count=len(allowed_bids))
                hit_rows = np.flatnonzero(np.isin(self.base_bids, allow_arr))
                if hit_rows.size > 0:
                    sims_parts.append(hamming_similarities(q_bin, self.base_bin[hit_rows], self.dim))
                    rows_parts.append(hit_rows.astype(np.int64))
            else:
                for s0 in range(0, self._n_base, 16384):
                    e0 = min(self._n_base, s0 + 16384)
                    sims_parts.append(hamming_similarities(q_bin, self.base_bin[s0:e0], self.dim))
                    rows_parts.append(np.arange(s0, e0, dtype=np.int64))

        out: list[tuple[int, float]] = []
        if sims_parts:
            all_h = sims_parts[0] if len(sims_parts) == 1 else np.concatenate(sims_parts)
            all_r = rows_parts[0] if len(rows_parts) == 1 else np.concatenate(rows_parts)
            tot = int(all_h.size)
            if tot > k_coarse:
                top_i = np.argpartition(-all_h, k_coarse - 1)[:k_coarse]
                cand_rows = all_r[top_i]
                cand_h = all_h[top_i]
            else:
                cand_rows = all_r
                cand_h = all_h

            # Coarse-to-fine rescore: prefer Q4 if explicitly requested or when INT8 absent, INT8 in auto mode if available
            has_i8 = self.base_i8 is not None and self.base_i8.shape[0] == self._n_base
            has_q4 = self.base_q4 is not None and self.base_q4.shape[0] == self._n_base
            mode = str(rescore_mode or "auto").lower()
            if mode == "q4" and has_q4:
                final_scores = q4_cosine_similarities(q, self.base_q4[cand_rows], self.dim)
            elif mode == "none":
                final_scores = cand_h
            elif has_i8 and mode in ("auto", "int8"):
                sub_i8 = self.base_i8[cand_rows].astype(np.float32)
                sub_sc = self.base_sc[cand_rows].astype(np.float32)
                final_scores = (sub_i8 @ q) * sub_sc
            elif has_q4:
                final_scores = q4_cosine_similarities(q, self.base_q4[cand_rows], self.dim)
            else:
                final_scores = cand_h

            cand_bids = self.base_bids[cand_rows]
            for b_raw, sc_raw in zip(cand_bids.tolist(), final_scores.tolist()):
                bi = int(b_raw)
                if bi in self._deleted_bids:
                    continue
                if tombstones and bi in tombstones:
                    continue
                if allowed_bids is not None and bi not in allowed_bids:
                    continue
                out.append((bi, float(sc_raw)))

        if self._ov_bids:
            ov_sims = (self._ov_i8.astype(np.float32) @ q) * self._ov_sc.astype(np.float32)
            for bi, sc_raw in zip(self._ov_bids, ov_sims.tolist()):
                if tombstones and bi in tombstones:
                    continue
                if allowed_bids is not None and bi not in allowed_bids:
                    continue
                out.append((int(bi), float(sc_raw)))

        if not out:
            return []
        out.sort(key=lambda x: (-x[1], x[0]))
        return out[:k]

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
            bin_p = cdir / "ann_binary.bin"
            bin_cols = (obj.dim + 7) // 8
            if bin_p.is_file() and bin_p.stat().st_size == obj._n_base * bin_cols:
                bin_mm = np.memmap(bin_p, dtype=np.uint8, mode="r", shape=(obj._n_base, bin_cols))
                obj._mmaps.append(bin_mm)
                obj.base_bin = bin_mm
            else:
                obj.base_bin = None
            q4_p = cdir / "ann_q4.bin"
            q4_cols = (obj.dim + 1) // 2
            if q4_p.is_file() and q4_p.stat().st_size == obj._n_base * q4_cols:
                q4_mm = np.memmap(q4_p, dtype=np.uint8, mode="r", shape=(obj._n_base, q4_cols))
                obj._mmaps.append(q4_mm)
                obj.base_q4 = q4_mm
            else:
                obj.base_q4 = None
        else:
            obj.base_bids = np.zeros((0,), dtype=np.int64)
            obj.base_i8 = np.zeros((0, obj.dim), dtype=np.int8)
            obj.base_sc = np.zeros((0,), dtype=np.float16)
            obj.base_bin = None
            obj.base_q4 = None

        obj.l0_centroids = load_l0_centroids(cdir)
        return obj

    load_mmap = _ClassOrInstanceMethod(_load_mmap_impl.__func__)  # type: ignore[assignment]
