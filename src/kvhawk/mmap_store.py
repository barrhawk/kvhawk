"""Versioned AST-ready `.kvhawk/` binary mmap store and content-addressed `file_sha256` blob cache."""
from __future__ import annotations

import copy
import dataclasses
import errno
import hashlib
import json
import mmap
import os
import shutil
import struct
import time
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

if os.name == "nt":
    import ctypes
    import msvcrt  # type: ignore[import-not-found]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", ctypes.c_uint32),
            ("OffsetHigh", ctypes.c_uint32),
            ("hEvent", ctypes.c_void_p),
        ]

    _LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
    _LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
    _LOCK_OFFSET = 1 << 30

    _kernel32.LockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_OVERLAPPED),
    ]
    _kernel32.LockFileEx.restype = ctypes.c_int
    _kernel32.UnlockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_OVERLAPPED),
    ]
    _kernel32.UnlockFileEx.restype = ctypes.c_int

    def _nt_lock_fd(fd: int, exclusive: bool) -> None:
        handle = msvcrt.get_osfhandle(fd)
        ov = _OVERLAPPED()
        ov.Offset = _LOCK_OFFSET
        flags = _LOCKFILE_FAIL_IMMEDIATELY | (_LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0)
        ok = _kernel32.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(ov))
        if not ok:
            err = ctypes.get_last_error()
            if err in (33, 5, 167):
                raise OSError(errno.EAGAIN, f"Win32 lock busy (err={err})")
            raise ctypes.WinError(err)

    def _nt_unlock_fd(fd: int) -> None:
        handle = msvcrt.get_osfhandle(fd)
        ov = _OVERLAPPED()
        ov.Offset = _LOCK_OFFSET
        _kernel32.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(ov))
else:
    import fcntl

MMAP_CACHE_SCHEMA = "kvhawk.mmap_cache/v1"
MMAP_FORMAT_VERSION = 1
MMAP_BINARY_MAGIC = b"KVHKMM01"
BLOB_MAGIC = b"KVHKBLB1"

# 64-byte aligned binary header: magic(8), version(u32), rec_size(u32), n_records(u64),
# vector_dim(u32), block_size(u32), flags(u32), reserved(28)
_HEADER_STRUCT = struct.Struct("<8sIIQIII28s")

# 144-byte aligned chunk record with reserved AST + symbol graph + namespace fields
_CHUNK_DTYPE = np.dtype(
    [
        ("block_id", "<i8"),
        ("line_start", "<u4"),
        ("line_end", "<u4"),
        ("flags", "<u4"),
        ("dense_row", "<i4"),
        ("rel_path_off", "<u8"),
        ("rel_path_len", "<u4"),
        ("text_off", "<u8"),
        ("text_len", "<u4"),
        ("source_off", "<u8"),
        ("source_len", "<u4"),
        ("namespace_off", "<u8"),
        ("namespace_len", "<u4"),
        ("file_sha_off", "<u8"),
        ("file_sha_len", "<u4"),
        ("tok_off", "<u8"),
        ("tok_len", "<u4"),
        ("symbol_name_off", "<u8"),
        ("symbol_name_len", "<u4"),
        ("enclosing_scope_off", "<u8"),
        ("enclosing_scope_len", "<u4"),
        ("ast_kind_off", "<u8"),
        ("ast_kind_len", "<u4"),
        ("edge_off", "<u8"),
        ("edge_len", "<u4"),
    ],
    align=False,
)
assert _HEADER_STRUCT.size == 64
assert _CHUNK_DTYPE.itemsize == 144


def sha256_bytes(data: bytes, tenant_salt: str | None = None) -> str:
    """Compute SHA-256 hex digest of `data`, optionally scoped by `tenant_salt` (`SHA256(tenant_salt || data)`).

    Tenant-scoped hashing defends against cross-tenant prefix/block deduplication side-channels
    (HijackKV, arXiv:2607.19957) while preserving bit-exact single-tenant behavior when `tenant_salt is None`.
    """
    if tenant_salt is None:
        return hashlib.sha256(data).hexdigest()
    h = hashlib.sha256()
    h.update(tenant_salt.encode("utf-8"))
    h.update(data)
    return h.hexdigest()


def safe_replace(src: str | Path, dst: str | Path) -> Path:
    """Atomically replace `dst` with `src`, falling back cleanly across filesystems."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src_p, dst_p)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        stage = dst_p.with_name(f".{dst_p.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            shutil.copy2(src_p, stage)
            os.replace(stage, dst_p)
            src_p.unlink(missing_ok=True)
        except Exception:
            stage.unlink(missing_ok=True)
            raise
    return dst_p


class CacheFileLock:
    """Cross-process advisory file lock for `.kvhawk/` cache directories (`fcntl.flock` / `msvcrt.locking`)."""

    def __init__(self, cache_dir: str | Path, exclusive: bool = True, timeout_s: float = 10.0):
        self.cache_dir = Path(cache_dir)
        self.lock_path = self.cache_dir / ".kvhawk.lock"
        self.exclusive = bool(exclusive)
        self.timeout_s = float(timeout_s)
        self._fd: int | None = None

    def acquire(self) -> "CacheFileLock":
        if self._fd is not None:
            return self
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + max(0.0, self.timeout_s)
        acquired = False
        try:
            while True:
                try:
                    if os.name == "nt":
                        _nt_lock_fd(fd, self.exclusive)
                    else:
                        mode = fcntl.LOCK_EX if self.exclusive else fcntl.LOCK_SH
                        fcntl.flock(fd, mode | fcntl.LOCK_NB)
                    acquired = True
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out after {self.timeout_s:.2f}s waiting for cache lock: {self.lock_path}"
                        ) from exc
                    time.sleep(0.01)

            if self.exclusive:
                meta = json.dumps(
                    {
                        "pid": os.getpid(),
                        "exclusive": True,
                        "acquired_at": round(time.time(), 6),
                    },
                    separators=(",", ":"),
                ).encode("utf-8") + b"\n"
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, meta)
            self._fd = fd
            return self
        except Exception:
            if acquired:
                try:
                    if os.name == "nt":
                        _nt_unlock_fd(fd)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            if os.name == "nt":
                _nt_unlock_fd(fd)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "CacheFileLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class ContentBlobCache:
    """Content-addressed disk cache keyed strictly by `file_sha256` for O(1) cross-branch reuse."""

    def __init__(self, blobs_dir: str | Path):
        self.root = Path(blobs_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, file_sha256: str) -> Path:
        return self.root / file_sha256[:2] / f"{file_sha256}.kvb"

    def get(
        self,
        file_sha256: str,
        model_id: str,
        vector_dim: int,
        quant_dtype: str,
        max_tokens: int,
        chunker_version: str = "line_v1",
    ) -> dict[str, Any] | None:
        if not file_sha256:
            return None
        bp = self._blob_path(file_sha256)
        if not bp.is_file():
            return None
        try:
            raw = bp.read_bytes()
            if len(raw) < 12 or raw[:8] != BLOB_MAGIC:
                return None
            hdr_len = struct.unpack_from("<I", raw, 8)[0]
            pos = 12 + hdr_len
            if pos > len(raw):
                return None
            meta = json.loads(raw[12:pos].decode("utf-8"))
            if (
                meta.get("model_id") != model_id
                or int(meta.get("vector_dim", -1)) != int(vector_dim)
                or meta.get("quant_dtype") != quant_dtype
                or int(meta.get("max_tokens", -1)) != int(max_tokens)
                or meta.get("chunker_version", "line_v1") != chunker_version
            ):
                return None
            n_chunks = len(meta.get("chunks", []))
            i8_bytes = n_chunks * int(vector_dim)
            sc_bytes = n_chunks * 2
            if pos + i8_bytes + sc_bytes > len(raw):
                return None
            dense_i8 = np.frombuffer(raw, dtype=np.int8, count=i8_bytes, offset=pos).reshape(n_chunks, int(vector_dim)).copy()
            dense_sc = np.frombuffer(raw, dtype=np.float16, count=n_chunks, offset=pos + i8_bytes).copy()
            return {"chunks": meta["chunks"], "dense_i8": dense_i8, "dense_sc": dense_sc}
        except Exception:
            return None

    def put(
        self,
        file_sha256: str,
        model_id: str,
        vector_dim: int,
        quant_dtype: str,
        max_tokens: int,
        chunks_meta: list[dict[str, Any]],
        dense_i8: np.ndarray,
        dense_sc: np.ndarray,
        chunker_version: str = "line_v1",
    ):
        if not file_sha256:
            return
        bp = self._blob_path(file_sha256)
        bp.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_id": model_id,
            "vector_dim": int(vector_dim),
            "quant_dtype": quant_dtype,
            "max_tokens": int(max_tokens),
            "chunker_version": str(chunker_version),
            "chunks": chunks_meta,
        }
        hdr_raw = json.dumps(meta, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        i8_raw = np.ascontiguousarray(dense_i8, dtype=np.int8).tobytes()
        sc_raw = np.ascontiguousarray(dense_sc, dtype=np.float16).tobytes()
        payload = BLOB_MAGIC + struct.pack("<I", len(hdr_raw)) + hdr_raw + i8_raw + sc_raw
        tmp = bp.with_name(f".{bp.name}.{os.getpid()}.tmp")
        tmp.write_bytes(payload)
        safe_replace(tmp, bp)


def validate_manifest(
    cache_dir: Path,
    expected_mode: str,
    expected_model_id: str,
    expected_vector_dim: int,
    expected_quant_dtype: str,
    expected_max_tokens: int,
    expected_chunker_version: str | None = None,
) -> dict[str, Any] | None:
    """Validate `.kvhawk/` cache manifest and binary header compatibility."""
    man_p = cache_dir / "cache_manifest.json"
    rec_p = cache_dir / "chunk_records.bin"
    if not man_p.is_file() or not rec_p.is_file():
        return None
    try:
        man = json.loads(man_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        man.get("schema") != MMAP_CACHE_SCHEMA
        or int(man.get("format_version", -1)) != MMAP_FORMAT_VERSION
        or man.get("binary_magic") != MMAP_BINARY_MAGIC.decode("ascii")
        or man.get("mode") != expected_mode
    ):
        return None
    if expected_chunker_version is not None and man.get("chunker_version", "line_v1") != expected_chunker_version:
        return None
    if expected_mode == "hybrid_cpu":
        if (
            man.get("model_id") != expected_model_id
            or int(man.get("vector_dim", -1)) != int(expected_vector_dim)
            or man.get("quant_dtype") != expected_quant_dtype
            or int(man.get("max_tokens", -1)) != int(expected_max_tokens)
        ):
            return None
    try:
        with rec_p.open("rb") as fh:
            hdr = fh.read(_HEADER_STRUCT.size)
        if len(hdr) != _HEADER_STRUCT.size:
            return None
        magic, ver, rec_sz, n_rec, v_dim, blk_sz, _flags, _res = _HEADER_STRUCT.unpack(hdr)
        if magic != MMAP_BINARY_MAGIC or ver != MMAP_FORMAT_VERSION or rec_sz != _CHUNK_DTYPE.itemsize:
            return None
        if int(n_rec) != int(man.get("n_records", -1)):
            return None
        if rec_p.stat().st_size != _HEADER_STRUCT.size + int(n_rec) * _CHUNK_DTYPE.itemsize:
            return None
        if expected_mode == "hybrid_cpu" and int(v_dim) != int(expected_vector_dim):
            return None
        man["_block_size"] = int(blk_sz)
    except OSError:
        return None
    return man


def save_mmap_snapshot(
    cache_dir: Path,
    blocks: list[Any],
    dense_i8: np.ndarray | None,
    dense_sc: np.ndarray | None,
    tlb: Any,
    file_stats: dict[str, dict[str, Any]],
    manifest_meta: dict[str, Any],
):
    """Atomically write versioned binary AST-ready chunk tables, dense INT8 matrices, and TLB."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stage = cache_dir / f".stage_{os.getpid()}_{time.time_ns()}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    try:
        n_rec = len(blocks)
        recs = np.zeros((n_rec,), dtype=_CHUNK_DTYPE)
        str_parts = bytearray()
        tok_parts: list[np.ndarray] = []
        edge_parts: list[np.ndarray] = []
        tok_cursor = 0
        edge_cursor = 0

        def _intern_bytes(b: bytes) -> tuple[int, int]:
            if not b:
                return 0, 0
            off = len(str_parts)
            str_parts.extend(b)
            return off, len(b)

        for idx, bm in enumerate(blocks):
            recs[idx]["block_id"] = int(bm.block_id)
            recs[idx]["line_start"] = int(bm.line_start)
            recs[idx]["line_end"] = int(bm.line_end)
            recs[idx]["flags"] = int(getattr(bm, "flags", 0))
            recs[idx]["dense_row"] = idx if dense_i8 is not None else -1

            rp_o, rp_l = _intern_bytes(bm.rel_path.encode("utf-8"))
            tx_o, tx_l = _intern_bytes(bm.text.encode("utf-8"))
            sr_o, sr_l = _intern_bytes(bm.source.encode("utf-8"))
            ns_o, ns_l = _intern_bytes(getattr(bm, "namespace", "default").encode("utf-8"))
            sh_o, sh_l = _intern_bytes(getattr(bm, "file_sha256", "").encode("ascii"))
            sy_o, sy_l = _intern_bytes(getattr(bm, "symbol_name", "").encode("utf-8"))
            sc_o, sc_l = _intern_bytes(getattr(bm, "enclosing_scope", "").encode("utf-8"))
            ak_o, ak_l = _intern_bytes(getattr(bm, "ast_kind", "").encode("utf-8"))

            recs[idx]["rel_path_off"], recs[idx]["rel_path_len"] = rp_o, rp_l
            recs[idx]["text_off"], recs[idx]["text_len"] = tx_o, tx_l
            recs[idx]["source_off"], recs[idx]["source_len"] = sr_o, sr_l
            recs[idx]["namespace_off"], recs[idx]["namespace_len"] = ns_o, ns_l
            recs[idx]["file_sha_off"], recs[idx]["file_sha_len"] = sh_o, sh_l
            recs[idx]["symbol_name_off"], recs[idx]["symbol_name_len"] = sy_o, sy_l
            recs[idx]["enclosing_scope_off"], recs[idx]["enclosing_scope_len"] = sc_o, sc_l
            recs[idx]["ast_kind_off"], recs[idx]["ast_kind_len"] = ak_o, ak_l

            t_arr = np.asarray(bm.token_ids, dtype=np.uint32)
            recs[idx]["tok_off"] = tok_cursor
            recs[idx]["tok_len"] = int(t_arr.size)
            if t_arr.size:
                tok_parts.append(t_arr)
                tok_cursor += int(t_arr.size)

            edges = tuple(int(e) for e in getattr(bm, "edge_ids", ()) or ())
            recs[idx]["edge_off"] = edge_cursor
            recs[idx]["edge_len"] = len(edges)
            if edges:
                e_arr = np.asarray(edges, dtype=np.int64)
                edge_parts.append(e_arr)
                edge_cursor += int(e_arr.size)

        v_dim = int(manifest_meta.get("vector_dim", 0))
        blk_sz = int(manifest_meta.get("block_size", 511))
        hdr = _HEADER_STRUCT.pack(
            MMAP_BINARY_MAGIC,
            MMAP_FORMAT_VERSION,
            _CHUNK_DTYPE.itemsize,
            n_rec,
            v_dim,
            blk_sz,
            0,
            b"\x00" * 28,
        )
        with (stage / "chunk_records.bin").open("wb") as fh:
            fh.write(hdr)
            fh.write(recs.tobytes())

        (stage / "string_pool.bin").write_bytes(bytes(str_parts))
        (np.concatenate(tok_parts) if tok_parts else np.zeros((0,), dtype=np.uint32)).tofile(stage / "token_ids.bin")
        (np.concatenate(edge_parts) if edge_parts else np.zeros((0,), dtype=np.int64)).tofile(stage / "edge_ids.bin")

        if dense_i8 is not None and dense_sc is not None:
            np.ascontiguousarray(dense_i8, dtype=np.int8).tofile(stage / "dense_i8.bin")
            np.ascontiguousarray(dense_sc, dtype=np.float16).tofile(stage / "dense_sc.bin")

        tlb.save_mmap(stage)
        (stage / "file_stats.json").write_text(json.dumps(file_stats, separators=(",", ":")), encoding="utf-8")

        man_full = {
            **manifest_meta,
            "schema": MMAP_CACHE_SCHEMA,
            "format_version": MMAP_FORMAT_VERSION,
            "binary_magic": MMAP_BINARY_MAGIC.decode("ascii"),
            "chunk_record_bytes": _CHUNK_DTYPE.itemsize,
            "n_records": n_rec,
            "vocab_size": int(tlb.vocab_size),
            "top_rare_per_block": int(tlb.top_k),
        }
        (stage / "cache_manifest.json").write_text(json.dumps(man_full, indent=2), encoding="utf-8")

        # Promote files atomically into cache_dir
        for fp in stage.iterdir():
            safe_replace(fp, cache_dir / fp.name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _mmap_readonly_bytes(path: Path) -> tuple[Any, mmap.mmap | None, bytes]:
    sz = path.stat().st_size
    if sz == 0:
        return None, None, b""
    fh = path.open("rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    return fh, mm, mm


class MmapSnapshot:
    """Zero-copy read-only mmap view over persisted base chunks, dense vectors, and file stats."""

    def __init__(self, cache_dir: Path, manifest: dict[str, Any], block_cls_factory: Callable[..., Any]):
        self.cache_dir = Path(cache_dir)
        self.manifest = manifest
        self._block_cls = block_cls_factory
        self.n_records = int(manifest["n_records"])
        self._fhs: list[Any] = []
        self._mms: list[mmap.mmap] = []
        self._np_mmaps: list[np.memmap] = []
        self._hydrated: dict[int, Any] = {}

        rec_p = self.cache_dir / "chunk_records.bin"
        fh_r, mm_r, buf_r = _mmap_readonly_bytes(rec_p)
        if fh_r:
            self._fhs.append(fh_r)
        if mm_r is not None:
            self._mms.append(mm_r)
        if self.n_records > 0 and mm_r is not None:
            self.records = np.frombuffer(buf_r, dtype=_CHUNK_DTYPE, count=self.n_records, offset=_HEADER_STRUCT.size)
        else:
            self.records = np.zeros((0,), dtype=_CHUNK_DTYPE)

        fh_s, mm_s, buf_s = _mmap_readonly_bytes(self.cache_dir / "string_pool.bin")
        if fh_s:
            self._fhs.append(fh_s)
        if mm_s is not None:
            self._mms.append(mm_s)
        self._str_pool = buf_s

        tok_p = self.cache_dir / "token_ids.bin"
        n_toks = tok_p.stat().st_size // 4 if tok_p.is_file() else 0
        if n_toks > 0:
            self.toks = np.memmap(tok_p, dtype=np.uint32, mode="r", shape=(n_toks,))
            self._np_mmaps.append(self.toks)
        else:
            self.toks = np.zeros((0,), dtype=np.uint32)

        edge_p = self.cache_dir / "edge_ids.bin"
        n_edges = edge_p.stat().st_size // 8 if edge_p.is_file() else 0
        if n_edges > 0:
            self.edges = np.memmap(edge_p, dtype=np.int64, mode="r", shape=(n_edges,))
            self._np_mmaps.append(self.edges)
        else:
            self.edges = np.zeros((0,), dtype=np.int64)

        self.base_bids = np.asarray(self.records["block_id"], dtype=np.int64) if self.n_records > 0 else np.zeros((0,), dtype=np.int64)
        self.dense_i8: np.ndarray | None = None
        self.dense_sc: np.ndarray | None = None
        v_dim = int(manifest.get("vector_dim", 0))
        di8_p = self.cache_dir / "dense_i8.bin"
        dsc_p = self.cache_dir / "dense_sc.bin"
        if self.n_records > 0 and v_dim > 0 and di8_p.is_file() and dsc_p.is_file():
            self.dense_i8 = np.memmap(di8_p, dtype=np.int8, mode="r", shape=(self.n_records, v_dim))
            self.dense_sc = np.memmap(dsc_p, dtype=np.float16, mode="r", shape=(self.n_records,))
            self._np_mmaps.extend([self.dense_i8, self.dense_sc])

        fs_p = self.cache_dir / "file_stats.json"
        self.file_stats: dict[str, dict[str, Any]] = json.loads(fs_p.read_text(encoding="utf-8")) if fs_p.is_file() else {}

    def _str_slice(self, off: int, length: int, ascii_only: bool = False) -> str:
        if length <= 0:
            return ""
        raw = bytes(self._str_pool[int(off) : int(off) + int(length)])
        return raw.decode("ascii" if ascii_only else "utf-8", errors="replace")

    def get_edge_ids(self, bid: int) -> tuple[int, ...]:
        if bid < 0 or bid >= self.n_records:
            return ()
        r = self.records[bid]
        e_o, e_l = int(r["edge_off"]), int(r["edge_len"])
        return tuple(int(x) for x in self.edges[e_o : e_o + e_l].tolist()) if e_l > 0 else ()

    def get_block_meta_tuple(self, bid: int) -> tuple[str, str, str, str, str] | None:
        if bid < 0 or bid >= self.n_records:
            return None
        r = self.records[bid]
        return (
            self._str_slice(r["rel_path_off"], r["rel_path_len"]),
            self._str_slice(r["namespace_off"], r["namespace_len"]) or "default",
            self._str_slice(r["symbol_name_off"], r["symbol_name_len"]),
            self._str_slice(r["enclosing_scope_off"], r["enclosing_scope_len"]),
            self._str_slice(r["ast_kind_off"], r["ast_kind_len"]),
        )

    def get_line_start(self, bid: int) -> int | None:
        if bid < 0 or bid >= self.n_records:
            return None
        return int(self.records[bid]["line_start"])

    def iter_base_edges(self) -> list[tuple[int, tuple[int, ...]]]:
        out: list[tuple[int, tuple[int, ...]]] = []
        if self.n_records <= 0 or self.edges.size == 0:
            return out
        e_lens = self.records["edge_len"]
        nz_idxs = np.flatnonzero(e_lens > 0)
        for bi in nz_idxs.tolist():
            r = self.records[bi]
            e_o, e_l = int(r["edge_off"]), int(r["edge_len"])
            out.append((int(r["block_id"]), tuple(int(x) for x in self.edges[e_o : e_o + e_l].tolist())))
        return out

    def get_block(self, bid: int) -> Any:
        hit = self._hydrated.get(bid)
        if hit is not None:
            return hit
        if bid < 0 or bid >= self.n_records:
            raise KeyError(bid)
        r = self.records[bid]
        t_o, t_l = int(r["tok_off"]), int(r["tok_len"])
        t_ids = self.toks[t_o : t_o + t_l].tolist() if t_l > 0 else []
        e_o, e_l = int(r["edge_off"]), int(r["edge_len"])
        e_ids = tuple(int(x) for x in self.edges[e_o : e_o + e_l].tolist()) if e_l > 0 else ()
        bm = self._block_cls(
            block_id=int(r["block_id"]),
            rel_path=self._str_slice(r["rel_path_off"], r["rel_path_len"]),
            line_start=int(r["line_start"]),
            line_end=int(r["line_end"]),
            text=self._str_slice(r["text_off"], r["text_len"]),
            token_ids=t_ids,
            tok_set=set(),
            source=self._str_slice(r["source_off"], r["source_len"]),
            namespace=self._str_slice(r["namespace_off"], r["namespace_len"]) or "default",
            file_sha256=self._str_slice(r["file_sha_off"], r["file_sha_len"], ascii_only=True),
            symbol_name=self._str_slice(r["symbol_name_off"], r["symbol_name_len"]),
            enclosing_scope=self._str_slice(r["enclosing_scope_off"], r["enclosing_scope_len"]),
            ast_kind=self._str_slice(r["ast_kind_off"], r["ast_kind_len"]),
            edge_ids=e_ids,
        )
        if len(self._hydrated) >= 256:
            self._hydrated.pop(next(iter(self._hydrated)))
        self._hydrated[bid] = bm
        return bm

    def close(self):
        self._hydrated.clear()
        self.records = np.zeros((0,), dtype=_CHUNK_DTYPE)
        self._str_pool = b""
        self.toks = np.zeros((0,), dtype=np.uint32)
        self.edges = np.zeros((0,), dtype=np.int64)
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.dense_i8 = None
        self.dense_sc = None
        for mm in self._np_mmaps:
            m_obj = getattr(mm, "_mmap", None)
            if m_obj is not None:
                try:
                    m_obj.close()
                except Exception:
                    pass
        self._np_mmaps.clear()
        for mm in self._mms:
            try:
                mm.close()
            except Exception:
                pass
        self._mms.clear()
        for fh in self._fhs:
            try:
                fh.close()
            except Exception:
                pass
        self._fhs.clear()


def open_mmap_snapshot(
    cache_dir: str | Path,
    manifest: dict[str, Any],
    block_cls_factory: Callable[..., Any],
) -> MmapSnapshot:
    """Open a read-only zero-copy MmapSnapshot from a validated cache directory."""
    return MmapSnapshot(Path(cache_dir), manifest, block_cls_factory)


@dataclass
class _MountEntry:
    mount_name: str
    snap: MmapSnapshot | None
    start_bid: int
    end_bid: int
    namespace: str
    source: str
    cache_dir: Path | None = None
    manifest: dict[str, Any] | None = None
    block_cls_factory: Callable[..., Any] | None = None
    on_open: Callable[[str], None] | None = None
    deleted: set[int] = field(default_factory=set)
    hydrated: dict[int, Any] = field(default_factory=dict)

    def ensure_open(self) -> MmapSnapshot:
        if self.snap is not None:
            return self.snap
        if self.cache_dir is None or self.manifest is None or self.block_cls_factory is None:
            raise RuntimeError(f"Cannot reopen closed mount {self.mount_name!r}: missing cache_dir/manifest.")
        self.snap = MmapSnapshot(self.cache_dir, self.manifest, self.block_cls_factory)
        if self.on_open is not None:
            self.on_open(self.mount_name)
        return self.snap

    def close_mmap_only(self) -> bool:
        if self.snap is None or self.cache_dir is None:
            return False
        self.hydrated.clear()
        self.snap.close()
        self.snap = None
        return True


class LazyBlockRegistry(MutableMapping):
    """Unified mapping merging zero-copy mmap base/mount blocks with mutable overlay/layer/patch blocks."""

    def __init__(self):
        self._mmap: MmapSnapshot | None = None
        self._base_deleted: set[int] = set()
        self._mounts: dict[str, _MountEntry] = {}
        self._overlay: dict[int, Any] = {}

    def attach_mmap(self, snap: MmapSnapshot | None):
        if self._mmap is not None:
            self._mmap.close()
        self._mmap = snap
        self._base_deleted.clear()

    def attach_mount_mmap(
        self,
        mount_name: str,
        snap: MmapSnapshot,
        start_bid: int,
        namespace: str = "default",
        source: str = "mount",
        on_open: Callable[[str], None] | None = None,
    ) -> tuple[int, int]:
        """Attach a read-only mounted MmapSnapshot over `[start_bid, end_bid_exclusive)` with zero hydration."""
        name = str(mount_name)
        start = int(start_bid)
        end = start + int(snap.n_records)
        if name in self._mounts:
            self.detach_mount_mmap(name)
        if end > start:
            if self._mmap is not None and max(start, 0) < min(end, self._mmap.n_records):
                raise ValueError(
                    f"Mount {name!r} range [{start}, {end}) overlaps base mmap range [0, {self._mmap.n_records})."
                )
            for other_name, other in self._mounts.items():
                if other.end_bid > other.start_bid and max(start, other.start_bid) < min(end, other.end_bid):
                    raise ValueError(
                        f"Mount {name!r} range [{start}, {end}) overlaps mount {other_name!r} "
                        f"[{other.start_bid}, {other.end_bid})."
                    )
        self._mounts[name] = _MountEntry(
            mount_name=name,
            snap=snap,
            start_bid=start,
            end_bid=end,
            namespace="default" if namespace is None else str(namespace),
            source=str(source or "mount"),
            cache_dir=getattr(snap, "cache_dir", None),
            manifest=getattr(snap, "manifest", None),
            block_cls_factory=getattr(snap, "_block_cls", None),
            on_open=on_open,
        )
        return (start, end)

    def close_mount_mmap(self, mount_name: str) -> bool:
        """Close a mounted snapshot's OS mmaps cleanly while retaining metadata for lazy LRU re-opening."""
        entry = self._mounts.get(str(mount_name))
        if entry is None:
            return False
        return entry.close_mmap_only()

    def ensure_mount_open(self, mount_name: str) -> MmapSnapshot | None:
        entry = self._mounts.get(str(mount_name))
        if entry is None:
            return None
        return entry.ensure_open()

    def open_mount_count(self) -> int:
        return sum(1 for e in self._mounts.values() if e.snap is not None)

    def detach_mount_mmap(self, mount_name: str) -> tuple[int, int] | None:
        """Close a mounted MmapSnapshot cleanly and clear its block ID range."""
        entry = self._mounts.pop(str(mount_name), None)
        if entry is None:
            return None
        rng = (entry.start_bid, entry.end_bid)
        entry.hydrated.clear()
        entry.deleted.clear()
        if entry.snap is not None:
            entry.snap.close()
        return rng

    def get_mount_range(self, mount_name: str) -> tuple[int, int] | None:
        entry = self._mounts.get(str(mount_name))
        if entry is None:
            return None
        return (entry.start_bid, entry.end_bid)

    def clear(self):
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        for entry in list(self._mounts.values()):
            entry.hydrated.clear()
            entry.deleted.clear()
            if entry.snap is not None:
                entry.snap.close()
        self._mounts.clear()
        self._base_deleted.clear()
        self._overlay.clear()

    def _is_base_bid(self, bid: int) -> bool:
        return self._mmap is not None and 0 <= bid < self._mmap.n_records and bid not in self._base_deleted

    def _find_mount_for_bid(self, bid: int) -> _MountEntry | None:
        for entry in self._mounts.values():
            if entry.start_bid <= bid < entry.end_bid and bid not in entry.deleted:
                return entry
        return None

    def _is_mounted_bid(self, bid: int) -> bool:
        return self._find_mount_for_bid(bid) is not None

    def get_line_start(self, bid: int) -> int | None:
        """O(1) line_start lookup across overlay, base mmap, and mounted snapshots without text hydration."""
        ib = int(bid)
        ov = self._overlay.get(ib)
        if ov is not None:
            return int(ov.line_start)
        if self._is_base_bid(ib) and self._mmap is not None:
            return self._mmap.get_line_start(ib)
        entry = self._find_mount_for_bid(ib)
        if entry is not None:
            return entry.ensure_open().get_line_start(ib - entry.start_bid)
        return None

    @staticmethod
    def _remap_mount_block(entry: _MountEntry, key: int, orig: Any) -> Any:
        remapped_edges = tuple(int(e) + entry.start_bid for e in (getattr(orig, "edge_ids", ()) or ()))
        remapped_ns = entry.namespace if entry.namespace else getattr(orig, "namespace", "default")
        remapped_src = entry.source if entry.source else getattr(orig, "source", "base")
        if dataclasses.is_dataclass(orig):
            return dataclasses.replace(
                orig,
                block_id=int(key),
                namespace=remapped_ns,
                source=remapped_src,
                edge_ids=remapped_edges,
            )
        bm = copy.copy(orig)
        bm.block_id = int(key)
        bm.namespace = remapped_ns
        bm.source = remapped_src
        bm.edge_ids = remapped_edges
        return bm

    def __getitem__(self, bid: int) -> Any:
        key = int(bid)
        if key in self._overlay:
            return self._overlay[key]
        if self._is_base_bid(key):
            assert self._mmap is not None
            return self._mmap.get_block(key)
        entry = self._find_mount_for_bid(key)
        if entry is not None:
            hit = entry.hydrated.get(key)
            if hit is not None:
                return hit
            local_bid = key - entry.start_bid
            orig = entry.ensure_open().get_block(local_bid)
            bm = self._remap_mount_block(entry, key, orig)
            if len(entry.hydrated) >= 256:
                entry.hydrated.pop(next(iter(entry.hydrated)))
            entry.hydrated[key] = bm
            return bm
        raise KeyError(bid)

    def __setitem__(self, bid: int, value: Any):
        key = int(bid)
        self._overlay[key] = value
        self._base_deleted.discard(key)
        for entry in self._mounts.values():
            if entry.start_bid <= key < entry.end_bid:
                entry.deleted.discard(key)
                entry.hydrated.pop(key, None)

    def __delitem__(self, bid: int):
        key = int(bid)
        existed = key in self._overlay
        self._overlay.pop(key, None)
        if self._is_base_bid(key):
            self._base_deleted.add(key)
            existed = True
        entry = self._find_mount_for_bid(key)
        if entry is not None:
            entry.deleted.add(key)
            entry.hydrated.pop(key, None)
            existed = True
        if not existed:
            raise KeyError(bid)

    def __contains__(self, bid: object) -> bool:
        if isinstance(bid, bool) or not isinstance(bid, (int, np.integer)):
            return False
        key = int(bid)
        return (key in self._overlay) or self._is_base_bid(key) or self._is_mounted_bid(key)

    def __len__(self) -> int:
        base_n = 0 if self._mmap is None else (self._mmap.n_records - len(self._base_deleted))
        mount_n = sum((e.end_bid - e.start_bid) - len(e.deleted) for e in self._mounts.values())
        extra_n = sum(1 for k in self._overlay if not self._is_base_bid(k) and not self._is_mounted_bid(k))
        return base_n + mount_n + extra_n

    def __iter__(self):
        if self._mmap is not None:
            for i in range(self._mmap.n_records):
                if i not in self._base_deleted and i not in self._overlay:
                    yield i
        for entry in self._mounts.values():
            for i in range(entry.start_bid, entry.end_bid):
                if i not in entry.deleted and i not in self._overlay:
                    yield i
        for k in self._overlay:
            yield k
