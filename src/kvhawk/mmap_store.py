"""Versioned AST-ready `.kvhawk/` binary mmap store and content-addressed `file_sha256` blob cache."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import shutil
import struct
import time
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any, Callable

import numpy as np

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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
        os.replace(tmp, bp)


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
            os.replace(fp, cache_dir / fp.name)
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
            tok_set=set(t_ids),
            source=self._str_slice(r["source_off"], r["source_len"]),
            namespace=self._str_slice(r["namespace_off"], r["namespace_len"]) or "default",
            file_sha256=self._str_slice(r["file_sha_off"], r["file_sha_len"], ascii_only=True),
            symbol_name=self._str_slice(r["symbol_name_off"], r["symbol_name_len"]),
            enclosing_scope=self._str_slice(r["enclosing_scope_off"], r["enclosing_scope_len"]),
            ast_kind=self._str_slice(r["ast_kind_off"], r["ast_kind_len"]),
            edge_ids=e_ids,
        )
        self._hydrated[bid] = bm
        return bm

    def close(self):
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
        self._hydrated.clear()


def open_mmap_snapshot(
    cache_dir: str | Path,
    manifest: dict[str, Any],
    block_cls_factory: Callable[..., Any],
) -> MmapSnapshot:
    """Open a read-only zero-copy MmapSnapshot from a validated cache directory."""
    return MmapSnapshot(Path(cache_dir), manifest, block_cls_factory)


class LazyBlockRegistry(MutableMapping):
    """Unified mapping merging zero-copy mmap base blocks with mutable overlay/layer/patch blocks."""

    def __init__(self):
        self._mmap: MmapSnapshot | None = None
        self._base_deleted: set[int] = set()
        self._overlay: dict[int, Any] = {}

    def attach_mmap(self, snap: MmapSnapshot | None):
        if self._mmap is not None:
            self._mmap.close()
        self._mmap = snap
        self._base_deleted.clear()

    def clear(self):
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        self._base_deleted.clear()
        self._overlay.clear()

    def _is_base_bid(self, bid: int) -> bool:
        return self._mmap is not None and 0 <= bid < self._mmap.n_records and bid not in self._base_deleted

    def __getitem__(self, bid: int) -> Any:
        key = int(bid)
        if key in self._overlay:
            return self._overlay[key]
        if self._is_base_bid(key):
            assert self._mmap is not None
            return self._mmap.get_block(key)
        raise KeyError(bid)

    def __setitem__(self, bid: int, value: Any):
        key = int(bid)
        self._overlay[key] = value
        self._base_deleted.discard(key)

    def __delitem__(self, bid: int):
        key = int(bid)
        existed = key in self._overlay
        self._overlay.pop(key, None)
        if self._is_base_bid(key):
            self._base_deleted.add(key)
            existed = True
        if not existed:
            raise KeyError(bid)

    def __contains__(self, bid: object) -> bool:
        if not isinstance(bid, int):
            return False
        return (bid in self._overlay) or self._is_base_bid(bid)

    def __len__(self) -> int:
        base_n = 0 if self._mmap is None else (self._mmap.n_records - len(self._base_deleted))
        extra_n = sum(1 for k in self._overlay if not self._is_base_bid(k))
        return base_n + extra_n

    def __iter__(self):
        if self._mmap is not None:
            for i in range(self._mmap.n_records):
                if i not in self._base_deleted and i not in self._overlay:
                    yield i
        for k in self._overlay:
            yield k
