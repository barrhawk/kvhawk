"""Zero-dependency C++17 fast ingest engine (ctypes wrapper with seamless pure-Python fallback).

Compiles `native_ingest.cpp` on first use via `g++ -O3 -march=native -shared -fPIC -pthread -std=c++17`
into a content-hashed cache under `~/.cache/kvhawk/`, keeping `kvhawk` 100% Zero-PyTorch and portable across
Linux, macOS, and Windows (falls back cleanly to bit-exact pure-Python/NumPy when no C++17 compiler is present).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

_TOK_RE = re.compile(r"0x[0-9a-fA-F]+|[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]", re.ASCII)
_CAMEL_TRANS_RE = re.compile(r"[a-z][A-Z]")
_HEX_SYM_RE = re.compile(r"^0x[0-9a-fA-F]{4,}$")
_IDENT_SYM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_LAST_COMPILE_ERROR: str | None = None


def is_exact_symbol_token(tok: str) -> bool:
    """Selective exact-symbol predicate (matches C++17 `is_exact_symbol_token` bit-for-bit)."""
    if len(tok) < 6:
        return False
    if tok.startswith("0x"):
        return bool(_HEX_SYM_RE.match(tok))
    if not _IDENT_SYM_RE.match(tok):
        return False
    if "_" in tok or _CAMEL_TRANS_RE.search(tok) or any(ch.isdigit() for ch in tok):
        return True
    if tok.isupper():
        return True
    return False


def extract_exact_symbol_hash_ids(text: str, n_buckets: int = 262144, fallback_long_ident: bool = False) -> list[int]:
    """Extract deterministic CRC32 bucket IDs for selective exact symbols in `text` (matches C++17 engine)."""
    nb = max(1, int(n_buckets))
    seen: set[int] = set()
    out: list[int] = []
    long_fallbacks: list[int] = []
    for m in _TOK_RE.finditer(text):
        tok = m.group(0)
        if is_exact_symbol_token(tok):
            b = (zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF) % nb
            if b not in seen:
                seen.add(b)
                out.append(int(b))
        elif fallback_long_ident and len(tok) >= 8 and _IDENT_SYM_RE.match(tok):
            b = (zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF) % nb
            long_fallbacks.append(int(b))
    if not out and fallback_long_ident and long_fallbacks:
        return sorted(set(long_fallbacks))
    return out


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.kvhawk_crc32.argtypes = [c_u8_p, ctypes.c_size_t]
    lib.kvhawk_crc32.restype = ctypes.c_uint32

    lib.kvhawk_hash64.argtypes = [c_u8_p, ctypes.c_size_t]
    lib.kvhawk_hash64.restype = ctypes.c_uint64

    lib.kvhawk_tokenize_batch.argtypes = [
        c_u8_p, c_u64_p, c_u32_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        c_u32_p, c_u32_p, c_u64_p,
        c_u8_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.kvhawk_tokenize_batch.restype = None

    lib.kvhawk_extract_sym_bitset_batch.argtypes = [
        c_u8_p, c_u64_p, c_u32_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        c_u8_p, ctypes.c_uint32,
    ]
    lib.kvhawk_extract_sym_bitset_batch.restype = None

    lib.kvhawk_pack_tlb_postings.argtypes = [
        c_u32_p, c_u64_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        c_f32_p, c_i64_p, c_u32_p, ctypes.c_uint32,
    ]
    lib.kvhawk_pack_tlb_postings.restype = ctypes.c_uint64
    return lib


def load_native_ingest_lib(force_rebuild: bool = False) -> ctypes.CDLL | None:
    """Compile (if needed) and load `libkvhawk_native_ingest.so`, or return None to use pure-Python fallback."""
    global _LAST_COMPILE_ERROR
    if os.environ.get("KVHAWK_DISABLE_NATIVE_INGEST", "0") == "1":
        return None

    cpp_path = Path(__file__).resolve().with_name("native_ingest.cpp")
    if not cpp_path.is_file():
        return None

    src_bytes = cpp_path.read_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
    arch = f"{platform.system().lower()}_{platform.machine().lower()}"
    cache_key = f"{arch}_{src_hash}"
    if not force_rebuild and cache_key in _LIB_CACHE:
        return _LIB_CACHE[cache_key]

    ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    try:
        cache_root = Path(os.environ.get("KVHAWK_CACHE_DIR") or (Path.home() / ".cache" / "kvhawk"))
        cache_root.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError):
        cache_root = Path(tempfile.gettempdir()) / "kvhawk_native_cache"
        cache_root.mkdir(parents=True, exist_ok=True)

    so_path = cache_root / f"libkvhawk_native_ingest_{cache_key}{ext}"
    if force_rebuild or not so_path.is_file():
        cxx = os.environ.get("KVHAWK_CXX") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            _LAST_COMPILE_ERROR = "No C++17 compiler (g++/clang++) found"
            _LIB_CACHE[cache_key] = None
            return None

        tmp_so = cache_root / f".tmp_native_{os.getpid()}_{src_hash}{ext}"
        cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_path), "-o", str(tmp_so)]
        if platform.machine().lower() in ("x86_64", "amd64", "aarch64", "arm64") and platform.system() == "Linux":
            cmd.insert(2, "-march=native")
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if res.returncode != 0:
                # Retry once without -march=native for heterogeneous / virtualized CPUs
                cmd_safe = [c for c in cmd if c != "-march=native"]
                res = subprocess.run(cmd_safe, capture_output=True, text=True, timeout=60, check=False)
            if res.returncode != 0:
                _LAST_COMPILE_ERROR = (res.stderr or res.stdout or f"exit={res.returncode}")[:400]
                tmp_so.unlink(missing_ok=True)
                _LIB_CACHE[cache_key] = None
                return None
            os.replace(tmp_so, so_path)
        except Exception as exc:
            _LAST_COMPILE_ERROR = repr(exc)
            tmp_so.unlink(missing_ok=True)
            _LIB_CACHE[cache_key] = None
            return None

    try:
        lib = _configure_lib(ctypes.CDLL(str(so_path)))
        _LIB_CACHE[cache_key] = lib
        _LAST_COMPILE_ERROR = None
        return lib
    except Exception as exc:
        _LAST_COMPILE_ERROR = repr(exc)
        _LIB_CACHE[cache_key] = None
        return None


def native_backend_info() -> dict[str, Any]:
    lib = load_native_ingest_lib()
    return {
        "native_cpp17_active": lib is not None,
        "last_compile_error": _LAST_COMPILE_ERROR,
    }


_MASK64 = 0xFFFFFFFFFFFFFFFF
_WY_S0 = 0xA0761D6478BD642F
_WY_S1 = 0xE7037ED1A0B428DB
_WY_S2 = 0x8EBC6AF09C88C6E3
_WY_S3 = 0x589965CC75374CC3


def _wymix64(a: int, b: int) -> int:
    r = (a & _MASK64) * (b & _MASK64)
    return (r & _MASK64) ^ ((r >> 64) & _MASK64)


def _wyhash64_bytes(raw: bytes) -> int:
    """Pure-Python bit-exact mirror of C++17 `hash64_bytes()` (WyHash64)."""
    n = len(raw)
    seed = _WY_S0 ^ _wymix64(_WY_S1, n)
    a = 0
    b = 0
    if n <= 16:
        if n >= 4:
            off = (n >> 3) << 2
            a = (int.from_bytes(raw[0:4], "little") << 32) | int.from_bytes(raw[off : off + 4], "little")
            b = (int.from_bytes(raw[n - 4 : n], "little") << 32) | int.from_bytes(raw[n - 4 - off : n - off], "little")
        elif n > 0:
            a = (raw[0] << 16) | (raw[n >> 1] << 8) | raw[n - 1]
    else:
        pos = 0
        rem = n
        if rem > 48:
            see1 = seed
            see2 = seed
            while rem > 48:
                seed = _wymix64(int.from_bytes(raw[pos : pos + 8], "little") ^ _WY_S1, int.from_bytes(raw[pos + 8 : pos + 16], "little") ^ seed)
                see1 = _wymix64(int.from_bytes(raw[pos + 16 : pos + 24], "little") ^ _WY_S2, int.from_bytes(raw[pos + 24 : pos + 32], "little") ^ see1)
                see2 = _wymix64(int.from_bytes(raw[pos + 32 : pos + 40], "little") ^ _WY_S3, int.from_bytes(raw[pos + 40 : pos + 48], "little") ^ see2)
                pos += 48
                rem -= 48
            seed ^= see1 ^ see2
        while rem > 16:
            seed = _wymix64(int.from_bytes(raw[pos : pos + 8], "little") ^ _WY_S1, int.from_bytes(raw[pos + 8 : pos + 16], "little") ^ seed)
            pos += 16
            rem -= 16
        a = int.from_bytes(raw[pos + rem - 16 : pos + rem - 8], "little")
        b = int.from_bytes(raw[pos + rem - 8 : pos + rem], "little")
    return _wymix64(_WY_S1 ^ n, _wymix64(a ^ _WY_S1, b ^ seed))


def _pack_texts_flat(texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(texts)
    encoded = [t.encode("utf-8", errors="ignore") for t in texts]
    lens = np.fromiter((len(b) for b in encoded), dtype=np.uint32, count=n)
    offs = np.zeros((n,), dtype=np.uint64)
    if n > 1:
        np.cumsum(lens[:-1].astype(np.uint64), out=offs[1:])
    joined = b"".join(encoded)
    flat = np.frombuffer(joined, dtype=np.uint8)
    return flat, offs, lens


def fast_tokenize_and_hash_batch(
    texts: list[str],
    *,
    vocab_size: int = 262144,
    max_tokens: int = 511,
    sym_buckets: int = 262144,
    build_sym_bitset: bool = False,
    num_threads: int = 0,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Tokenize & 64-bit hash a batch of UTF-8 chunks using C++17 multi-threaded engine (with pure-Python fallback).

    Returns `(tok_mat[N, max_tokens] uint32, tok_lens[N] uint32, hashes[N] uint64, sym_bitset_or_None[ceil(B/8)] uint8)`.
    """
    n = len(texts)
    mt = max(1, int(max_tokens))
    vs = max(1, int(vocab_size))
    sb = max(1, int(sym_buckets))
    bs_bytes = (sb + 7) // 8
    if n == 0:
        return (
            np.zeros((0, mt), dtype=np.uint32),
            np.zeros((0,), dtype=np.uint32),
            np.zeros((0,), dtype=np.uint64),
            np.zeros((bs_bytes,), dtype=np.uint8) if build_sym_bitset else None,
        )

    lib = load_native_ingest_lib() if use_native else None
    if lib is not None:
        flat, offs, lens = _pack_texts_flat(texts)
        out_toks = np.empty((n, mt), dtype=np.uint32)
        out_lens = np.empty((n,), dtype=np.uint32)
        out_hashes = np.empty((n,), dtype=np.uint64)
        out_bits = np.zeros((bs_bytes,), dtype=np.uint8) if build_sym_bitset else None

        flat_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if flat.size else ctypes.POINTER(ctypes.c_uint8)()
        bits_ptr = out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if out_bits is not None else ctypes.POINTER(ctypes.c_uint8)()
        lib.kvhawk_tokenize_batch(
            flat_ptr,
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint32(n),
            ctypes.c_uint32(vs),
            ctypes.c_uint32(mt),
            out_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_hashes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            bits_ptr,
            ctypes.c_uint32(sb),
            ctypes.c_uint32(max(0, int(num_threads))),
        )
        return out_toks, out_lens, out_hashes, out_bits

    # Pure-Python bit-exact fallback
    out_toks = np.zeros((n, mt), dtype=np.uint32)
    out_lens = np.zeros((n,), dtype=np.uint32)
    out_hashes = np.zeros((n,), dtype=np.uint64)
    out_bits = np.zeros((bs_bytes,), dtype=np.uint8) if build_sym_bitset else None
    for i, txt in enumerate(texts):
        raw = txt.encode("utf-8", errors="ignore")
        out_hashes[i] = _wyhash64_bytes(raw)
        cnt = 0
        for m in _TOK_RE.finditer(txt):
            if cnt >= mt:
                break
            tok = m.group(0)
            h = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
            out_toks[i, cnt] = h % vs
            cnt += 1
            if out_bits is not None and is_exact_symbol_token(tok):
                b = h % sb
                out_bits[b >> 3] |= np.uint8(1 << (b & 7))
        out_lens[i] = cnt
    return out_toks, out_lens, out_hashes, out_bits


def extract_sym_bitset_batch(
    texts: list[str],
    *,
    sym_buckets: int = 262144,
    max_rare_df: int = 0,
    num_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray:
    """Build a compact 1-bit/bucket exact-symbol shard bitset (`32 KB` @ 262,144 buckets) with optional DF cap."""
    sb = max(1, int(sym_buckets))
    bs_bytes = (sb + 7) // 8
    out_bits = np.zeros((bs_bytes,), dtype=np.uint8)
    n = len(texts)
    if n == 0:
        return out_bits

    lib = load_native_ingest_lib() if use_native else None
    if lib is not None:
        flat, offs, lens = _pack_texts_flat(texts)
        flat_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if flat.size else ctypes.POINTER(ctypes.c_uint8)()
        lib.kvhawk_extract_sym_bitset_batch(
            flat_ptr,
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint32(n),
            ctypes.c_uint32(sb),
            ctypes.c_uint32(max(0, int(max_rare_df))),
            out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint32(max(0, int(num_threads))),
        )
        return out_bits

    df = np.zeros((sb,), dtype=np.uint32)
    for txt in texts:
        for b in extract_exact_symbol_hash_ids(txt, n_buckets=sb):
            df[b] += 1
    mask = (df > 0) & ((df <= max_rare_df) if max_rare_df > 0 else True)
    set_ids = np.flatnonzero(mask)
    for b in set_ids.tolist():
        out_bits[b >> 3] |= np.uint8(1 << (b & 7))
    return out_bits


def fast_pack_tlb_postings(
    tok_lists: list[np.ndarray],
    *,
    vocab_size: int = 262144,
    top_k: int = 48,
    max_df_ratio: float = 0.20,
    num_threads: int = 0,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(idf[V] float32, offsets[V+1] int64, postings[P] uint32)` using C++17 parallel packer (or NumPy fallback)."""
    vs = max(1, int(vocab_size))
    tk = max(1, int(top_k))
    n_blocks = len(tok_lists)
    if n_blocks == 0:
        return (
            np.zeros((vs,), dtype=np.float32),
            np.zeros((vs + 1,), dtype=np.int64),
            np.zeros((0,), dtype=np.uint32),
        )

    lib = load_native_ingest_lib() if use_native else None
    if lib is not None:
        lens = np.fromiter((int(a.size) for a in tok_lists), dtype=np.uint64, count=n_blocks)
        block_offs = np.zeros((n_blocks + 1,), dtype=np.uint64)
        np.cumsum(lens, out=block_offs[1:])
        tot_in = int(block_offs[-1])
        flat_toks = np.empty((tot_in,), dtype=np.uint32)
        cur = 0
        for a in tok_lists:
            ln = int(a.size)
            if ln:
                flat_toks[cur : cur + ln] = np.asarray(a, dtype=np.uint32).reshape(-1)
                cur += ln

        out_idf = np.empty((vs,), dtype=np.float32)
        out_offsets = np.empty((vs + 1,), dtype=np.int64)
        cap = int(n_blocks) * int(tk)
        out_postings = np.empty((cap,), dtype=np.uint32)
        ft_ptr = flat_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if tot_in else ctypes.POINTER(ctypes.c_uint32)()
        tot_p = int(
            lib.kvhawk_pack_tlb_postings(
                ft_ptr,
                block_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_uint32(n_blocks),
                ctypes.c_uint32(vs),
                ctypes.c_uint32(tk),
                ctypes.c_float(float(max_df_ratio)),
                out_idf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_postings.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.c_uint32(max(0, int(num_threads))),
            )
        )
        return out_idf, out_offsets, np.ascontiguousarray(out_postings[:tot_p], dtype=np.uint32)

    # Pure-NumPy fallback
    df = np.zeros(vs, dtype=np.uint32)
    uniq_l: list[np.ndarray] = []
    for arr in tok_lists:
        u = np.unique(np.asarray(arr, dtype=np.uint32))
        if u.size:
            u = u[u < vs]
            df[u] += 1
        uniq_l.append(u)
    df_f = df.astype(np.float64)
    idf = np.log((n_blocks - df_f + 0.5) / (df_f + 0.5) + 1.0).astype(np.float32)
    max_df = max(4, int(max_df_ratio * n_blocks))

    t_parts, b_parts = [], []
    counts = np.zeros(vs, dtype=np.int64)
    for b, u in enumerate(uniq_l):
        if u.size == 0:
            continue
        valid = u[df[u] <= max_df]
        if valid.size == 0:
            continue
        if valid.size > tk:
            # Match C++17 deterministic tie-breaking: descending IDF, ascending token ID
            valid = valid[np.lexsort((valid, -idf[valid]))[:tk]]
        counts[valid] += 1
        t_parts.append(valid.astype(np.uint32))
        b_parts.append(np.full((valid.size,), b, dtype=np.uint32))

    offsets = np.zeros(vs + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    tot = int(offsets[-1])
    if tot > 0:
        all_t = np.concatenate(t_parts)
        all_b = np.concatenate(b_parts)
        order = np.argsort(all_t, kind="mergesort")
        postings = np.ascontiguousarray(all_b[order], dtype=np.uint32)
    else:
        postings = np.zeros((0,), dtype=np.uint32)
    return idf, offsets, postings
