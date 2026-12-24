"""Incremental, namespace-scoped, tombstone-aware AST symbol & dependency graph."""
from __future__ import annotations

import ast
import json
import os
import posixpath
import re
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .mmap_store import safe_replace

SG_BINARY_MAGIC = b"KVHKSG01"
SG_FORMAT_VERSION = 1
_SG_FLAG_HAS_EDGE_TYPES = 1

EDGE_CALLS = 1
EDGE_IMPORTS = 2
EDGE_INHERITS = 3
EDGE_TESTS = 4

EDGE_TYPE_TO_NAME: dict[int, str] = {
    EDGE_CALLS: "calls",
    EDGE_IMPORTS: "imports",
    EDGE_INHERITS: "inherits",
    EDGE_TESTS: "tests",
}

_TEST_PATH_TOKENS = ("/tests/", "/test/", "/__tests__/", "/spec/", "/specs/")


def _is_test_block(rel_path: str, symbol_name: str = "") -> bool:
    p = "/" + str(rel_path or "").replace("\\", "/").lstrip("./").lower()
    base = p.rsplit("/", 1)[-1]
    if any(tok in p for tok in _TEST_PATH_TOKENS):
        return True
    if base.startswith("test_") or base.endswith(("_test.py", "_test.go", "_test.rs", "_test.c", "_test.cc", "_test.cpp")):
        return True
    if ".test." in base or ".spec." in base:
        return True
    sym = str(symbol_name or "")
    if sym.startswith(("test_", "Test")):
        return True
    return False


# 100-byte header:
# magic(8), version(u32), flags(u32), n_edges(u64),
# n_strings(u32), str_bytes_len(u64),
# n_out_nodes(u32), total_out_edges(u64),
# n_sym_entries(u32), total_sym_bids(u64),
# n_ns_files(u32), total_nf_bids(u64),
# n_file_imps(u32), total_fi_imps(u64),
# n_meta(u32), n_ref_nodes(u32), total_refs(u64)
_SG_HEADER_STRUCT = struct.Struct("<8sIIQIQIQIQIQIQIIQ")
assert _SG_HEADER_STRUCT.size == 100


class _CompactGraphShard:
    """Compact CSR + NumPy read-only graph shard for mounted `.kvimage` cartridges (10x lower RAM than Python dicts)."""

    __slots__ = (
        "mount_name",
        "bid_offset",
        "namespace",
        "n_edges",
        "strs",
        "out_nodes",
        "out_offs",
        "out_edges",
        "out_types",
        "in_nodes",
        "in_offs",
        "in_edges",
        "in_types",
        "_in_built",
        "meta_bids",
        "meta_rel_sids",
        "meta_ns_sids",
        "meta_sym_sids",
        "meta_scope_sids",
        "meta_kind_sids",
        "sym_bids_flat",
        "sym_map",
        "sym_lower_to_keys",
        "nf_bids_flat",
        "nf_map",
        "fi_imp_sids",
        "fi_map",
        "suffix_to_rels",
        "_suffixes_built",
        "_min_bid",
        "_max_bid",
        "_mm",
        "_bin_path",
    )

    def __init__(self, mount_name: str, bin_path: Path, bid_offset: int, override_namespace: str | None):
        fsize = bin_path.stat().st_size
        if fsize < _SG_HEADER_STRUCT.size:
            raise ValueError(f"Truncated symbol_graph binary header in {bin_path}")
        mm = np.memmap(bin_path, dtype=np.uint8, mode="r", shape=(fsize,))
        try:
            (
                magic,
                ver,
                flags,
                n_edges_hdr,
                n_strings,
                str_bytes_len,
                n_out_nodes,
                total_out_edges,
                n_sym_entries,
                total_sym_bids,
                n_ns_files,
                total_nf_bids,
                n_file_imps,
                total_fi_imps,
                n_meta,
                n_ref_nodes,
                total_refs,
            ) = _SG_HEADER_STRUCT.unpack_from(mm, 0)
            if magic != SG_BINARY_MAGIC or ver != SG_FORMAT_VERSION:
                raise ValueError(f"Invalid symbol_graph binary magic={magic!r} version={ver}")

            pos = _SG_HEADER_STRUCT.size

            def _take_view(dtype: Any, count: int) -> np.ndarray:
                nonlocal pos
                dt = np.dtype(dtype)
                nbytes = int(count) * dt.itemsize
                if pos + nbytes > fsize:
                    raise ValueError(f"Truncated symbol_graph binary payload in {bin_path}")
                if count == 0:
                    return np.zeros((0,), dtype=dt)
                arr = np.ndarray(shape=(int(count),), dtype=dt, buffer=mm, offset=pos)
                arr.setflags(write=False)
                pos += nbytes
                return arr

            str_offs = _take_view("<u8", n_strings + 1)
            if pos + str_bytes_len > fsize:
                raise ValueError(f"Truncated string pool in {bin_path}")
            str_pool_bytes = bytes(mm[pos : pos + str_bytes_len])
            pos += str_bytes_len
            strs = [
                str_pool_bytes[int(s) : int(e)].decode("utf-8")
                for s, e in zip(str_offs[:-1].tolist(), str_offs[1:].tolist())
            ]

            out_nodes = _take_view("<i8", n_out_nodes)
            out_offs = _take_view("<i8", n_out_nodes + 1)
            out_edges = _take_view("<i8", total_out_edges)

            sym_sids = _take_view("<u4", n_sym_entries)
            sym_offs = _take_view("<u8", n_sym_entries + 1)
            sym_bids_flat = _take_view("<i8", total_sym_bids)

            nf_ns_sids = _take_view("<u4", n_ns_files)
            nf_rel_sids = _take_view("<u4", n_ns_files)
            nf_offs = _take_view("<u8", n_ns_files + 1)
            nf_bids_flat = _take_view("<i8", total_nf_bids)

            fi_ns_sids = _take_view("<u4", n_file_imps)
            fi_rel_sids = _take_view("<u4", n_file_imps)
            fi_offs = _take_view("<u8", n_file_imps + 1)
            fi_imp_sids = _take_view("<u4", total_fi_imps)

            meta_bids = _take_view("<i8", n_meta)
            meta_rel_sids = _take_view("<u4", n_meta)
            meta_ns_sids = _take_view("<u4", n_meta)
            meta_sym_sids = _take_view("<u4", n_meta)
            meta_scope_sids = _take_view("<u4", n_meta)
            meta_kind_sids = _take_view("<u4", n_meta)

            # Skip ref_bids/ref_offs/ref_sids without allocating Python tuples (read-only mounted shard!)
            pos += int(n_ref_nodes) * 8 + int(n_ref_nodes + 1) * 8 + int(total_refs) * 4
            if pos > fsize:
                raise ValueError(f"Truncated symbol_graph refs section in {bin_path}")

            if (flags & _SG_FLAG_HAS_EDGE_TYPES) and pos + int(total_out_edges) <= fsize:
                out_types = _take_view(np.uint8, int(total_out_edges))
            else:
                out_types = np.full((int(total_out_edges),), EDGE_CALLS, dtype=np.uint8)
        except Exception:
            m_obj = getattr(mm, "_mmap", None)
            if m_obj is not None:
                try:
                    m_obj.close()
                except Exception:
                    pass
            raise

        # Keep ALL mmap-backed bid arrays strictly in shard-local coordinates (ZERO heap copy / ZERO mutation!)
        off = int(bid_offset)
        self._mm = mm
        self._bin_path = Path(bin_path)
        self.mount_name = mount_name
        self.bid_offset = off
        self.namespace = str(override_namespace) if override_namespace else ""
        self.n_edges = int(max(n_edges_hdr, total_out_edges))
        self.strs = strs

        self.out_nodes = out_nodes
        self.out_offs = out_offs
        self.out_edges = out_edges
        self.out_types = out_types
        self.in_nodes = np.zeros((0,), dtype=np.int64)
        self.in_offs = np.zeros((1,), dtype=np.int64)
        self.in_edges = np.zeros((0,), dtype=np.int64)
        self.in_types = np.zeros((0,), dtype=np.uint8)
        self._in_built = False

        self.meta_bids = meta_bids
        self.meta_rel_sids = meta_rel_sids
        self.meta_ns_sids = meta_ns_sids
        self.meta_sym_sids = meta_sym_sids
        self.meta_scope_sids = meta_scope_sids
        self.meta_kind_sids = meta_kind_sids

        self.sym_bids_flat = sym_bids_flat
        self.sym_map: dict[str, tuple[int, int]] = {}
        self.sym_lower_to_keys: dict[str, list[str]] = {}
        for sid, s0, e0 in zip(sym_sids.tolist(), sym_offs[:-1].tolist(), sym_offs[1:].tolist()):
            if e0 <= s0:
                continue
            sym = strs[sid]
            if not sym:
                continue
            self.sym_map[sym] = (int(s0), int(e0))
            self.sym_lower_to_keys.setdefault(sym.lower(), []).append(sym)

        self.nf_bids_flat = nf_bids_flat
        self.nf_map: dict[tuple[str, str], tuple[int, int]] = {}
        for ns_id, rel_id, s0, e0 in zip(
            nf_ns_sids.tolist(), nf_rel_sids.tolist(), nf_offs[:-1].tolist(), nf_offs[1:].tolist()
        ):
            if e0 <= s0:
                continue
            ns = self.namespace if self.namespace else (strs[ns_id] or "default")
            self.nf_map[(ns, strs[rel_id])] = (int(s0), int(e0))

        self.fi_imp_sids = fi_imp_sids
        self.fi_map: dict[tuple[str, str], tuple[int, int]] = {}
        for ns_id, rel_id, s0, e0 in zip(
            fi_ns_sids.tolist(), fi_rel_sids.tolist(), fi_offs[:-1].tolist(), fi_offs[1:].tolist()
        ):
            if e0 <= s0:
                continue
            ns = self.namespace if self.namespace else (strs[ns_id] or "default")
            self.fi_map[(ns, strs[rel_id])] = (int(s0), int(e0))

        self.suffix_to_rels: dict[tuple[str, str], list[str]] = {}
        self._suffixes_built = False

        lo = (int(meta_bids[0]) + off) if meta_bids.size else off
        hi = (int(meta_bids[-1]) + off) if meta_bids.size else off - 1
        if out_nodes.size:
            lo = min(lo, int(out_nodes[0]) + off)
            hi = max(hi, int(out_nodes[-1]) + off)
        self._min_bid = lo
        self._max_bid = hi

    def close(self) -> None:
        """Close underlying read-only np.memmap file descriptor cleanly."""
        mm = getattr(self, "_mm", None)
        if mm is not None:
            m_obj = getattr(mm, "_mmap", None)
            if m_obj is not None:
                try:
                    m_obj.close()
                except Exception:
                    pass
            self._mm = None
        empty_i8 = np.zeros((0,), dtype=np.int64)
        empty_u4 = np.zeros((0,), dtype=np.uint32)
        self.out_nodes = empty_i8
        self.out_offs = np.zeros((1,), dtype=np.int64)
        self.out_edges = empty_i8
        self.out_types = np.zeros((0,), dtype=np.uint8)
        self.in_nodes = empty_i8
        self.in_offs = np.zeros((1,), dtype=np.int64)
        self.in_edges = empty_i8
        self.in_types = np.zeros((0,), dtype=np.uint8)
        self.meta_bids = empty_i8
        self.meta_rel_sids = empty_u4
        self.meta_ns_sids = empty_u4
        self.meta_sym_sids = empty_u4
        self.meta_scope_sids = empty_u4
        self.meta_kind_sids = empty_u4
        self.sym_bids_flat = empty_i8
        self.nf_bids_flat = empty_i8
        self.fi_imp_sids = empty_u4

    def contains_bid_range(self, bid: int) -> bool:
        return self._min_bid <= bid <= self._max_bid

    def ensure_in_edges(self) -> None:
        if self._in_built:
            return
        self._in_built = True
        total = int(self.out_edges.size)
        if total == 0 or self.out_nodes.size == 0:
            return
        counts = np.diff(self.out_offs)
        src_rep = np.repeat(self.out_nodes, counts)
        order = np.argsort(self.out_edges, kind="mergesort")
        dst_sorted = self.out_edges[order]
        src_sorted = src_rep[order]
        typ_sorted = self.out_types[order]
        uniq_dst, first_idx = np.unique(dst_sorted, return_index=True)
        in_offs = np.empty((uniq_dst.size + 1,), dtype=np.int64)
        in_offs[:-1] = first_idx
        in_offs[-1] = total
        self.in_nodes = uniq_dst
        self.in_offs = in_offs
        self.in_edges = np.ascontiguousarray(src_sorted, dtype=np.int64)
        self.in_types = np.ascontiguousarray(typ_sorted, dtype=np.uint8)

    def get_bid_meta(self, bid: int) -> tuple[str, str, str, str, str] | None:
        if not self.meta_bids.size or bid < self._min_bid or bid > self._max_bid:
            return None
        lbid = bid - self.bid_offset
        idx = int(np.searchsorted(self.meta_bids, lbid))
        if idx < self.meta_bids.size and int(self.meta_bids[idx]) == lbid:
            ns = self.namespace if self.namespace else (self.strs[int(self.meta_ns_sids[idx])] or "default")
            return (
                self.strs[int(self.meta_rel_sids[idx])],
                ns,
                self.strs[int(self.meta_sym_sids[idx])],
                self.strs[int(self.meta_scope_sids[idx])],
                self.strs[int(self.meta_kind_sids[idx])],
            )
        return None

    def get_out_edges(self, bid: int) -> tuple[int, ...]:
        if not self.out_nodes.size or bid < self._min_bid or bid > self._max_bid:
            return ()
        off = self.bid_offset
        lbid = bid - off
        idx = int(np.searchsorted(self.out_nodes, lbid))
        if idx < self.out_nodes.size and int(self.out_nodes[idx]) == lbid:
            s0 = int(self.out_offs[idx])
            e0 = int(self.out_offs[idx + 1])
            return tuple(int(x) + off for x in self.out_edges[s0:e0].tolist())
        return ()

    def get_out_edges_with_types(self, bid: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if not self.out_nodes.size or bid < self._min_bid or bid > self._max_bid:
            return (), ()
        off = self.bid_offset
        lbid = bid - off
        idx = int(np.searchsorted(self.out_nodes, lbid))
        if idx < self.out_nodes.size and int(self.out_nodes[idx]) == lbid:
            s0 = int(self.out_offs[idx])
            e0 = int(self.out_offs[idx + 1])
            return (
                tuple(int(x) + off for x in self.out_edges[s0:e0].tolist()),
                tuple(int(x) for x in self.out_types[s0:e0].tolist()),
            )
        return (), ()

    def get_out_edge_type(self, u: int, v: int) -> int | None:
        if not self.out_nodes.size or u < self._min_bid or u > self._max_bid:
            return None
        off = self.bid_offset
        lu = u - off
        lv = v - off
        idx = int(np.searchsorted(self.out_nodes, lu))
        if idx < self.out_nodes.size and int(self.out_nodes[idx]) == lu:
            s0 = int(self.out_offs[idx])
            e0 = int(self.out_offs[idx + 1])
            seg = self.out_edges[s0:e0]
            matches = np.flatnonzero(seg == lv)
            if matches.size:
                return int(self.out_types[s0 + int(matches[0])])
        return None

    def get_in_edges(self, bid: int) -> tuple[int, ...]:
        self.ensure_in_edges()
        if not self.in_nodes.size:
            return ()
        off = self.bid_offset
        lbid = bid - off
        idx = int(np.searchsorted(self.in_nodes, lbid))
        if idx < self.in_nodes.size and int(self.in_nodes[idx]) == lbid:
            s0 = int(self.in_offs[idx])
            e0 = int(self.in_offs[idx + 1])
            return tuple(int(x) + off for x in self.in_edges[s0:e0].tolist())
        return ()

    def get_file_imports(self, ns: str, rel: str) -> tuple[str, ...]:
        span = self.fi_map.get((ns, rel))
        if span is None:
            return ()
        s0, e0 = span
        return tuple(self.strs[int(i)] for i in self.fi_imp_sids[s0:e0].tolist())

    def get_file_bids(self, ns: str, rel: str) -> list[int]:
        span = self.nf_map.get((ns, rel))
        if span is None:
            return []
        off = self.bid_offset
        return [int(b) + off for b in self.nf_bids_flat[span[0] : span[1]].tolist()]

    def filter_bids(
        self,
        *,
        namespaces: set[str] | None = None,
        path_predicate: Any = None,
        ast_kinds: set[str] | None = None,
        exclude_tests: bool = False,
        tombstones: set[int] | None = None,
    ) -> set[int]:
        """Vectorized pre-scoring bid filter over CSR string pools + meta arrays (zero Python per-block globbing)."""
        if namespaces is not None and self.namespace and self.namespace not in namespaces:
            return set()
        n_m = int(self.meta_bids.size)
        if n_m == 0:
            return set()
        mask = np.ones((n_m,), dtype=bool)
        if namespaces is not None and not self.namespace:
            ok_ns_sids = np.fromiter(
                (sid for sid, s in enumerate(self.strs) if (s or "default") in namespaces),
                dtype=np.uint32,
            )
            if ok_ns_sids.size == 0:
                return set()
            mask &= np.isin(self.meta_ns_sids, ok_ns_sids)
        if path_predicate is not None or exclude_tests:
            uniq_rel_sids = np.unique(self.meta_rel_sids[mask]) if np.any(mask) else np.zeros((0,), dtype=np.uint32)
            if uniq_rel_sids.size == 0:
                return set()
            ok_rel_sids: list[int] = []
            for sid in uniq_rel_sids.tolist():
                rp = self.strs[sid]
                if path_predicate is not None and not path_predicate(rp):
                    continue
                if exclude_tests and _is_test_block(rp, ""):
                    continue
                ok_rel_sids.append(sid)
            if not ok_rel_sids:
                return set()
            mask &= np.isin(self.meta_rel_sids, np.asarray(ok_rel_sids, dtype=np.uint32))
        if ast_kinds is not None and np.any(mask):
            ok_kind_sids = np.fromiter(
                (sid for sid, s in enumerate(self.strs) if s.lower() in ast_kinds),
                dtype=np.uint32,
            )
            if ok_kind_sids.size == 0:
                return set()
            mask &= np.isin(self.meta_kind_sids, ok_kind_sids)
        if exclude_tests and np.any(mask):
            uniq_sym_sids = np.unique(self.meta_sym_sids[mask])
            bad_sym_sids = [
                sid for sid in uniq_sym_sids.tolist()
                if self.strs[sid].startswith(("test_", "Test"))
            ]
            if bad_sym_sids:
                mask &= ~np.isin(self.meta_sym_sids, np.asarray(bad_sym_sids, dtype=np.uint32))
        matched = self.meta_bids[mask]
        if matched.size == 0:
            return set()
        off = self.bid_offset
        out = {int(b) + off for b in matched.tolist()}
        if tombstones:
            out.difference_update(tombstones)
        return out

    def ensure_suffix_index(self) -> None:
        if self._suffixes_built:
            return
        self._suffixes_built = True
        for ns, rel in self.nf_map.keys():
            for suf in _path_suffixes(rel):
                lst = self.suffix_to_rels.setdefault((ns, suf), [])
                if rel not in lst:
                    lst.append(rel)

_EXT_SUFFIX_CANDIDATES: tuple[str, ...] = (
    "",
    ".h",
    ".hpp",
    ".hh",
    ".c",
    ".cpp",
    ".cc",
    ".py",
    ".pyi",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".rs",
    ".go",
    ".java",
    ".lean",
    ".md",
    ".mdx",
    ".markdown",
    "/__init__.py",
    "/index.ts",
    "/index.tsx",
    "/index.js",
    "/mod.rs",
)


def _path_suffixes(rel_posix: str, max_parts: int = 4) -> list[str]:
    norm = str(rel_posix).strip().replace("\\", "/").lstrip("./")
    if not norm:
        return []
    parts = [p for p in norm.split("/") if p]
    out: list[str] = []
    limit = min(len(parts), max_parts)
    for k in range(1, limit + 1):
        suf = "/".join(parts[-k:])
        out.append(suf)
        low = suf.lower()
        if low != suf:
            out.append(low)
    # Also register stem without extension for Rust/Python/TS module imports
    stem, dot, ext = norm.rpartition(".")
    if dot and stem:
        sparts = [p for p in stem.split("/") if p]
        for k in range(1, min(len(sparts), max_parts) + 1):
            ss = "/".join(sparts[-k:])
            if ss not in out:
                out.append(ss)
    # Go imports reference package directories (e.g. "myapp/pkg/store" -> "pkg/store/db.go")
    if ext.lower() == "go" and len(parts) >= 2:
        dir_parts = parts[:-1]
        for k in range(1, min(len(dir_parts), max_parts) + 1):
            ds = "/".join(dir_parts[-k:])
            if ds and ds not in out:
                out.append(ds)
    return out


class SymbolGraphIndex:
    """Maps symbols, #includes/imports, and call/type edges cleanly across mmap base and live overlays."""

    _NON_CODE_AST_KINDS = frozenset({
        "gap_block",
        "trailing_block",
        "markdown_section",
        "comment",
        "future_import_statement",
        "import_statement",
        "import_from_statement",
        "preproc_include",
        "import_declaration",
        "use_declaration",
    })
    _STD_REPO_TOP_DIRS = frozenset({
        "src", "lib", "pkg", "cmd", "internal", "include", "inc", "app", "core",
        "tests", "test", "spec", "specs", "benchmarks", "bench", "examples",
        "example", "docs", "doc", "scripts", "tools", "bin", "config", "configs",
        "python", "cpp", "rust", "go", "js", "ts",
    })
    _EXT_LANG_FAMILY: dict[str, str] = {
        ".py": "py", ".pyi": "py",
        ".c": "c_cpp", ".h": "c_cpp", ".cc": "c_cpp", ".cpp": "c_cpp", ".cxx": "c_cpp",
        ".hpp": "c_cpp", ".hh": "c_cpp", ".hxx": "c_cpp", ".cu": "c_cpp", ".cuh": "c_cpp",
        ".js": "js_ts", ".jsx": "js_ts", ".mjs": "js_ts", ".cjs": "js_ts", ".ts": "js_ts", ".tsx": "js_ts",
        ".rs": "rust",
        ".go": "go",
        ".java": "java",
        ".lean": "lean",
    }

    def __init__(self):
        self._snap: Any = None
        self._lazy_json_path: Path | None = None
        self._lazy_bin_path: Path | None = None
        self._lazy_n_symbols = 0
        self._suffixes_built = False
        self.symbol_to_bids: dict[str, set[int]] = {}
        self.symbol_lower_to_keys: dict[str, set[str]] = {}
        self.bid_to_meta: dict[int, tuple[str, str, str, str, str]] = {}
        self.bid_to_symbols: dict[int, tuple[str, ...]] = {}
        self.bid_to_refs: dict[int, tuple[str, ...]] = {}
        self.bid_to_inherits: dict[int, tuple[str, ...]] = {}
        self.file_imports: dict[tuple[str, str], tuple[str, ...]] = {}
        self.ns_file_to_bids: dict[tuple[str, str], list[int]] = {}
        self.ns_suffix_to_rels: dict[tuple[str, str], list[str]] = {}
        self.out_edges: dict[int, tuple[int, ...]] = {}
        self.out_edge_types: dict[int, tuple[int, ...]] = {}
        self.in_edges: dict[int, set[int]] = {}
        self._in_edges_hydrated_from_snap = False
        self.n_edges = 0
        self._load_lock = threading.RLock()
        self._mounted_graphs: dict[str, dict[str, Any]] = {}
        self._csr_shards: dict[str, _CompactGraphShard] = {}
        self._pending_mounts: dict[str, tuple[Path, int, str, int, int]] = {}

    def clear(self):
        self._snap = None
        self._lazy_json_path = None
        self._lazy_bin_path = None
        self._lazy_n_symbols = 0
        self._suffixes_built = False
        self.symbol_to_bids.clear()
        self.symbol_lower_to_keys.clear()
        self.bid_to_meta.clear()
        self.bid_to_symbols.clear()
        self.bid_to_refs.clear()
        self.bid_to_inherits.clear()
        self.file_imports.clear()
        self.ns_file_to_bids.clear()
        self.ns_suffix_to_rels.clear()
        self.out_edges.clear()
        self.out_edge_types.clear()
        self.in_edges.clear()
        self._in_edges_hydrated_from_snap = False
        self.n_edges = 0
        self._mounted_graphs.clear()
        self._csr_shards.clear()
        self._pending_mounts.clear()

    @property
    def symbol_count(self) -> int:
        base_n = (
            int(self._lazy_n_symbols)
            if ((self._lazy_bin_path is not None or self._lazy_json_path is not None) and not self.symbol_to_bids)
            else len(self.symbol_to_bids)
        )
        shard_n = sum(len(sh.sym_map) for sh in self._csr_shards.values())
        pend_n = sum(int(v[3]) for v in self._pending_mounts.values()) if self._pending_mounts else 0
        return base_n + shard_n + pend_n

    def _ensure_suffix_index(self):
        if self._suffixes_built:
            return
        self._suffixes_built = True
        for ns, rel_path in list(self.ns_file_to_bids.keys()):
            self._register_file_suffixes(ns, rel_path)

    def _register_symbol(self, sym: str, bid: int):
        clean = sym.strip()
        if not clean:
            return
        self.symbol_to_bids.setdefault(clean, set()).add(bid)
        self.symbol_lower_to_keys.setdefault(clean.lower(), set()).add(clean)

    def _register_file_suffixes(self, ns: str, rel_path: str):
        for suf in _path_suffixes(rel_path):
            lst = self.ns_suffix_to_rels.setdefault((ns, suf), [])
            if rel_path not in lst:
                lst.append(rel_path)

    def _unregister_bid(self, bid: int):
        meta = self.bid_to_meta.pop(bid, None)
        syms = self.bid_to_symbols.pop(bid, ())
        for sym in syms:
            bset = self.symbol_to_bids.get(sym)
            if bset is not None:
                bset.discard(bid)
                if not bset:
                    self.symbol_to_bids.pop(sym, None)
                    lset = self.symbol_lower_to_keys.get(sym.lower())
                    if lset is not None:
                        lset.discard(sym)
                        if not lset:
                            self.symbol_lower_to_keys.pop(sym.lower(), None)
        self.bid_to_refs.pop(bid, None)
        self.bid_to_inherits.pop(bid, None)
        old_out = self.out_edges.pop(bid, None)
        self.out_edge_types.pop(bid, None)
        if old_out is not None:
            for dst in old_out:
                rev = self.in_edges.get(dst)
                if rev is not None:
                    rev.discard(bid)
            self.n_edges = max(0, self.n_edges - len(old_out))
        self.in_edges.pop(bid, None)
        if meta is not None:
            rel_path, ns, *_ = meta
            key = (ns, rel_path)
            lst = self.ns_file_to_bids.get(key)
            if lst is not None:
                rem = [b for b in lst if b != bid]
                if rem:
                    self.ns_file_to_bids[key] = rem
                else:
                    self.ns_file_to_bids.pop(key, None)

    def _resolve_import_targets(self, ns: str, src_rel: str, imps: tuple[str, ...]) -> list[str]:
        if not imps:
            return []
        self._ensure_suffix_index()
        src_dir = posixpath.dirname(src_rel)
        src_top = self._top_dir(src_rel)
        src_is_nested_subproj = bool(src_top and src_top.lower() not in self._STD_REPO_TOP_DIRS and src_rel.count("/") >= 2)
        src_ext = posixpath.splitext(src_rel)[1].lower()
        src_lang = self._EXT_LANG_FAMILY.get(src_ext)
        resolved: list[str] = []
        seen: set[str] = set()

        def _is_valid_import_target(hit_rel: str) -> bool:
            if hit_rel == src_rel or hit_rel in seen:
                return False
            if src_lang is not None:
                hit_lang = self._EXT_LANG_FAMILY.get(posixpath.splitext(hit_rel)[1].lower())
                if hit_lang is not None and hit_lang != src_lang:
                    return False
            if src_is_nested_subproj:
                hit_top = self._top_dir(hit_rel)
                if hit_top and hit_top != src_top and hit_top.lower() not in self._STD_REPO_TOP_DIRS:
                    return False
            return True

        def _try_cand(cand: str):
            norm = posixpath.normpath(cand.replace("\\", "/")).lstrip("/")
            if norm.startswith("../"):
                return
            for suf_ext in _EXT_SUFFIX_CANDIDATES:
                probe = f"{norm}{suf_ext}"
                if (ns, probe) in self.ns_file_to_bids and _is_valid_import_target(probe):
                    seen.add(probe)
                    resolved.append(probe)
                    return
                for hit_rel in self.ns_suffix_to_rels.get((ns, probe), ()):
                    if _is_valid_import_target(hit_rel):
                        seen.add(hit_rel)
                        resolved.append(hit_rel)
                low = probe.lower()
                if low != probe:
                    for hit_rel in self.ns_suffix_to_rels.get((ns, low), ()):
                        if _is_valid_import_target(hit_rel):
                            seen.add(hit_rel)
                            resolved.append(hit_rel)

        for imp in imps:
            c = imp.strip()
            if not c:
                continue
            if c.startswith(".") and src_dir:
                joined = posixpath.join(src_dir, c)
                _try_cand(joined)
                if src_lang == "js_ts" and joined.lower().endswith((".js", ".mjs", ".cjs")):
                    _try_cand(joined.rsplit(".", 1)[0])
            _try_cand(c)
            if src_lang == "js_ts" and c.lower().endswith((".js", ".mjs", ".cjs")):
                _try_cand(c.rsplit(".", 1)[0])
            if src_lang == "go" and "/" in c:
                gparts = [p for p in c.split("/") if p]
                for k in range(1, min(len(gparts), 4)):
                    _try_cand("/".join(gparts[-k:]))
            if "." in c and "/" not in c:
                _try_cand(c.replace(".", "/"))
        return resolved

    @staticmethod
    def _top_dir(rel_path: str) -> str:
        p = str(rel_path or "").replace("\\", "/").lstrip("./")
        return p.split("/", 1)[0] if "/" in p else ""

    def _is_named_code_block(self, bid: int) -> bool:
        m = self.get_bid_meta(bid)
        if m is None:
            return False
        return bool(m[2]) and m[2] != "annotations" and m[4] not in self._NON_CODE_AST_KINDS

    def _is_cross_subproject_bleed(
        self,
        u_meta: tuple[str, str, str, str, str],
        v_meta: tuple[str, str, str, str, str],
        u_imp_set: set[str] | None = None,
        v_imp_set: set[str] | None = None,
    ) -> bool:
        """Detect un-imported edges bridging distinct nested subproject trees in umbrella namespaces."""
        u_rel, u_ns = u_meta[0], u_meta[1]
        v_rel, v_ns = v_meta[0], v_meta[1]
        u_top = self._top_dir(u_rel)
        v_top = self._top_dir(v_rel)
        if not u_top or not v_top or u_top == v_top:
            return False
        if u_top.lower() in self._STD_REPO_TOP_DIRS or v_top.lower() in self._STD_REPO_TOP_DIRS:
            return False
        if u_rel.count("/") < 2 and v_rel.count("/") < 2:
            return False
        imp_u = (
            u_imp_set
            if u_imp_set is not None
            else set(self._resolve_import_targets(u_ns, u_rel, self.file_imports.get((u_ns, u_rel), ())))
        )
        if v_rel in imp_u:
            return False
        imp_v = (
            v_imp_set
            if v_imp_set is not None
            else set(self._resolve_import_targets(v_ns, v_rel, self.file_imports.get((v_ns, v_rel), ())))
        )
        if u_rel in imp_v:
            return False
        return True

    def _compute_edges_for_bid(
        self,
        bid: int,
        rel_path: str,
        ns: str,
        tombstones: set[int],
        max_edges: int = 16,
        imp_cache: dict[tuple[str, str], list[str]] | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        refs = self.bid_to_refs.get(bid, ())
        inherits = self.bid_to_inherits.get(bid, ())
        imps = self.file_imports.get((ns, rel_path), ())
        if imp_cache is not None:
            ck = (ns, rel_path)
            imp_files = imp_cache.get(ck)
            if imp_files is None:
                imp_files = self._resolve_import_targets(ns, rel_path, imps)
                imp_cache[ck] = imp_files
        else:
            imp_files = self._resolve_import_targets(ns, rel_path, imps)
        imp_file_set = set(imp_files)
        src_top = self._top_dir(rel_path)
        src_meta = self.get_bid_meta(bid) or (rel_path, ns, "", "", "")
        src_is_test = _is_test_block(rel_path, src_meta[2])

        targets: list[int] = []
        edge_types: list[int] = []
        seen: set[int] = {bid}

        def _add_target(dst: int, etype: int, allow_same_file: bool = False):
            if dst in seen or dst in tombstones:
                return
            dmeta = self.get_bid_meta(dst)
            if dmeta is None or dmeta[1] != ns:
                return
            if not allow_same_file and dmeta[0] == rel_path:
                return
            seen.add(dst)
            targets.append(dst)
            edge_types.append(int(etype))

        def _lookup_cands(sym_ref: str) -> set[int] | None:
            cands = self.symbol_to_bids.get(sym_ref)
            if not cands and "::" in sym_ref:
                for part in sym_ref.split("::"):
                    cands = self.symbol_to_bids.get(part)
                    if cands:
                        break
            return cands

        # Priority 0: Explicit inheritance / trait implementation edges (`inherits`)
        for base_sym in inherits:
            if len(targets) >= max_edges:
                break
            cands = _lookup_cands(base_sym)
            if not cands:
                continue
            ns_active: list[int] = []
            for d in cands:
                if d == bid or d in tombstones:
                    continue
                dm = self.get_bid_meta(d)
                if dm is not None and dm[1] == ns:
                    ns_active.append(d)
            if not ns_active:
                continue
            same_or_imp = [
                d for d in ns_active
                if (self.get_bid_meta(d) or ("",))[0] == rel_path
                or (self.get_bid_meta(d) or ("",))[0] in imp_file_set
            ]
            chosen = sorted(same_or_imp)[:2] if same_or_imp else (sorted(ns_active)[:2] if len(ns_active) <= 3 else [])
            for d in chosen:
                _add_target(d, EDGE_INHERITS, allow_same_file=True)
                if len(targets) >= max_edges:
                    break

        # Priority 1: symbols defined in explicitly imported/included files or same-file definitions
        # Priority 2: unique / low-ambiguity symbols defined anywhere in same namespace (same-subtree first)
        call_etype = EDGE_TESTS if src_is_test else EDGE_CALLS
        same_file_hits: list[int] = []
        low_priority_hits: list[int] = []
        for ref in refs:
            if len(targets) >= max_edges:
                break
            cands = _lookup_cands(ref)
            if not cands:
                continue
            ns_active = []
            sf_cands = []
            for d in cands:
                if d == bid or d in tombstones:
                    continue
                dm = self.get_bid_meta(d)
                if dm is None or dm[1] != ns:
                    continue
                if dm[0] == rel_path:
                    sf_cands.append(d)
                else:
                    ns_active.append(d)
            if sf_cands and len(sf_cands) <= 2:
                same_file_hits.extend(sorted(sf_cands)[:2])
            if not ns_active:
                continue
            imp_hits = [d for d in ns_active if (self.get_bid_meta(d) or ("",))[0] in imp_file_set]
            if imp_hits:
                for d in sorted(imp_hits)[:2]:
                    _add_target(d, call_etype, allow_same_file=False)
                    if len(targets) >= max_edges:
                        break
            else:
                same_top = [
                    d for d in ns_active if src_top and self._top_dir((self.get_bid_meta(d) or ("",))[0]) == src_top
                ]
                if same_top:
                    if len(same_top) <= 4:
                        low_priority_hits.extend(sorted(same_top)[:2])
                elif len(ns_active) <= 2:
                    for d in sorted(ns_active)[:2]:
                        d_meta = self.get_bid_meta(d)
                        if d_meta is not None and self._is_cross_subproject_bleed(src_meta, d_meta, u_imp_set=imp_file_set):
                            continue
                        low_priority_hits.append(d)

        # Add same-file helper/exception definition edges cleanly (e.g. handler -> helper/exception in same file)
        for d in same_file_hits:
            if len(targets) >= max_edges:
                break
            _add_target(d, call_etype, allow_same_file=True)

        for d in low_priority_hits:
            if len(targets) >= max_edges:
                break
            _add_target(d, call_etype, allow_same_file=False)

        # Priority 3: connect #include / import on the file entry block only (avoids fan-out from every method)
        if len(targets) < max_edges and imp_files:
            file_bids = self.ns_file_to_bids.get((ns, rel_path), ())
            is_entry_block = (not file_bids) or (file_bids[0] == bid)
            if is_entry_block:
                for target_rel in imp_files:
                    if len(targets) >= max_edges:
                        break
                    tbids = [b for b in self.ns_file_to_bids.get((ns, target_rel), ()) if b not in tombstones]
                    if tbids:
                        best_t = next((b for b in tbids if self._is_named_code_block(b)), tbids[0])
                        _add_target(best_t, EDGE_IMPORTS, allow_same_file=False)

        return tuple(targets[:max_edges]), tuple(edge_types[:max_edges])

    def _set_out_edges(self, bid: int, edges: tuple[int, ...], edge_types: tuple[int, ...] | None = None):
        old = self.out_edges.get(bid, ())
        if old:
            for d in old:
                rev = self.in_edges.get(d)
                if rev is not None:
                    rev.discard(bid)
            self.n_edges = max(0, self.n_edges - len(old))
        self.out_edges[bid] = edges
        if edge_types is not None and len(edge_types) == len(edges):
            self.out_edge_types[bid] = tuple(int(t) for t in edge_types)
        else:
            self.out_edge_types[bid] = (EDGE_CALLS,) * len(edges)
        for d in edges:
            self.in_edges.setdefault(d, set()).add(bid)
        self.n_edges += len(edges)

    def _ingest_metadata(self, blocks: list[Any], extra_meta: dict[int, tuple[Any, ...]]):
        for bm in blocks:
            bid = int(bm.block_id)
            rel_path = str(bm.rel_path)
            ns = str(getattr(bm, "namespace", "default") or "default")
            sym = str(getattr(bm, "symbol_name", "") or "")
            scope = str(getattr(bm, "enclosing_scope", "") or "")
            kind = str(getattr(bm, "ast_kind", "") or "")
            self.bid_to_meta[bid] = (rel_path, ns, sym, scope, kind)

            lst = self.ns_file_to_bids.setdefault((ns, rel_path), [])
            if bid not in lst:
                lst.append(bid)
            self._register_file_suffixes(ns, rel_path)

            raw_em = extra_meta.get(bid)
            if raw_em is None:
                def_syms, imps, refs, inherits = ((sym,) if sym else ()), (), (), ()
            elif len(raw_em) >= 4:
                def_syms, imps, refs, inherits = raw_em[0], raw_em[1], raw_em[2], raw_em[3]
            else:
                def_syms, imps, refs = raw_em[0], raw_em[1], raw_em[2]
                inherits = ()
            norm_syms = tuple(dict.fromkeys(s for s in ((sym,) + tuple(def_syms)) if s))
            if norm_syms:
                self.bid_to_symbols[bid] = norm_syms
                for s in norm_syms:
                    self._register_symbol(s, bid)
            if imps and (ns, rel_path) not in self.file_imports:
                self.file_imports[(ns, rel_path)] = tuple(imps)
            elif imps:
                existing = self.file_imports[(ns, rel_path)]
                if existing != tuple(imps):
                    merged = tuple(dict.fromkeys((*existing, *imps)))
                    self.file_imports[(ns, rel_path)] = merged
            if refs:
                self.bid_to_refs[bid] = tuple(refs)
            if inherits:
                self.bid_to_inherits[bid] = tuple(inherits)

    def build_base(
        self,
        blocks: list[Any],
        extra_meta: dict[int, tuple[Any, ...]],
    ):
        self.clear()
        self._suffixes_built = True
        if not blocks:
            return
        self._ingest_metadata(blocks, extra_meta)
        empty_tomb: set[int] = set()
        imp_cache: dict[tuple[str, str], list[str]] = {}
        for bm in blocks:
            bid = int(bm.block_id)
            edges, etypes = self._compute_edges_for_bid(
                bid, bm.rel_path, getattr(bm, "namespace", "default"), empty_tomb, imp_cache=imp_cache,
            )
            if edges:
                bm.edge_ids = edges
                self._set_out_edges(bid, edges, etypes)
            else:
                bm.edge_ids = ()
                self.out_edges[bid] = ()
                self.out_edge_types[bid] = ()

    def add_blocks(
        self,
        blocks: list[Any],
        extra_meta: dict[int, tuple[Any, ...]],
        tombstones: set[int],
    ):
        if not blocks:
            return
        self._ensure_loaded()
        self._ensure_suffix_index()
        self._ingest_metadata(blocks, extra_meta)
        new_syms: set[str] = set()
        for bm in blocks:
            bid = int(bm.block_id)
            edges, etypes = self._compute_edges_for_bid(bid, bm.rel_path, getattr(bm, "namespace", "default"), tombstones)
            bm.edge_ids = edges
            self._set_out_edges(bid, edges, etypes)
            for s in self.bid_to_symbols.get(bid, ()):
                new_syms.add(s)

        # Incrementally attach inbound edges from existing active blocks referencing newly added symbols
        if new_syms:
            new_ns_by_sym: dict[str, list[int]] = {}
            for bm in blocks:
                bid = int(bm.block_id)
                for s in self.bid_to_symbols.get(bid, ()):
                    new_ns_by_sym.setdefault(s, []).append(bid)
            new_set = {int(bm.block_id) for bm in blocks}
            for u_bid, refs in list(self.bid_to_refs.items()):
                if u_bid in new_set or u_bid in tombstones or not refs:
                    continue
                if not any(r in new_syms for r in refs):
                    continue
                u_meta = self.get_bid_meta(u_bid)
                if u_meta is None:
                    continue
                u_rel, u_ns = u_meta[0], u_meta[1]
                cur = list(self.get_out_edges(u_bid))
                cur_t = list(self.out_edge_types.get(u_bid, (EDGE_CALLS,) * len(cur)))
                if len(cur_t) < len(cur):
                    cur_t.extend([EDGE_CALLS] * (len(cur) - len(cur_t)))
                u_is_test = _is_test_block(u_rel, u_meta[2])
                u_inh = set(self.bid_to_inherits.get(u_bid, ()))
                changed = False
                for r in refs:
                    for dst in new_ns_by_sym.get(r, ()):
                        dm = self.get_bid_meta(dst)
                        if dm is not None and dm[1] == u_ns and dst != u_bid and dst not in cur and len(cur) < 16:
                            cur.append(dst)
                            et = EDGE_INHERITS if r in u_inh else (EDGE_TESTS if u_is_test else EDGE_CALLS)
                            cur_t.append(et)
                            changed = True
                if changed:
                    self._set_out_edges(u_bid, tuple(cur), tuple(cur_t))

    def remove_bids(self, bids: Iterable[int]):
        self._ensure_loaded()
        for b in bids:
            self._unregister_bid(int(b))

    def get_bid_meta(self, bid: int) -> tuple[str, str, str, str, str] | None:
        m = self.bid_to_meta.get(bid)
        if m is not None:
            return m
        if self._snap is not None and 0 <= bid < self._snap.n_records:
            return self._snap.get_block_meta_tuple(bid)
        for sh in self._csr_shards.values():
            if sh.contains_bid_range(bid):
                m = sh.get_bid_meta(bid)
                if m is not None:
                    return m
        if self._pending_mounts:
            self._ensure_loaded()
            m = self.bid_to_meta.get(bid)
            if m is not None:
                return m
            for sh in self._csr_shards.values():
                if sh.contains_bid_range(bid):
                    m = sh.get_bid_meta(bid)
                    if m is not None:
                        return m
        return None

    def get_out_edges(self, bid: int) -> tuple[int, ...]:
        if bid in self.out_edges:
            return self.out_edges[bid]
        if self._snap is not None and 0 <= bid < self._snap.n_records:
            return self._snap.get_edge_ids(bid)
        for sh in self._csr_shards.values():
            if sh.contains_bid_range(bid):
                out = sh.get_out_edges(bid)
                if out:
                    return out
        if self._pending_mounts:
            self._ensure_loaded()
            if bid in self.out_edges:
                return self.out_edges[bid]
            for sh in self._csr_shards.values():
                if sh.contains_bid_range(bid):
                    out = sh.get_out_edges(bid)
                    if out:
                        return out
        return ()

    def get_out_edges_with_types(self, bid: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Single-lookup `(out_edges, out_edge_type_codes)` across overlay, snap, and CSR shards."""
        if bid in self.out_edges:
            edges = self.out_edges[bid]
            etypes = self.out_edge_types.get(bid)
            if etypes is None or len(etypes) != len(edges):
                etypes = (EDGE_CALLS,) * len(edges)
            return edges, etypes
        if self._snap is not None and 0 <= bid < self._snap.n_records:
            edges = self._snap.get_edge_ids(bid)
            return edges, (EDGE_CALLS,) * len(edges)
        for sh in self._csr_shards.values():
            if sh.contains_bid_range(bid):
                edges, etypes = sh.get_out_edges_with_types(bid)
                if edges:
                    return edges, etypes
        return (), ()

    def get_edge_type(self, u: int, v: int) -> str:
        """Return typed edge label (`calls`, `imports`, `inherits`, `tests`) for directed edge u -> v."""
        if u in self.out_edges:
            edges = self.out_edges[u]
            etypes = self.out_edge_types.get(u)
            if etypes is not None and len(etypes) == len(edges):
                for dst, et in zip(edges, etypes):
                    if dst == v:
                        return EDGE_TYPE_TO_NAME.get(int(et), "calls")
        for sh in self._csr_shards.values():
            if sh.contains_bid_range(u):
                et_code = sh.get_out_edge_type(u, v)
                if et_code is not None:
                    return EDGE_TYPE_TO_NAME.get(et_code, "calls")
        mu = self.get_bid_meta(u)
        if mu is not None and _is_test_block(mu[0], mu[2]):
            return "tests"
        return "calls"

    def mounted_file_paths(self) -> set[str]:
        """Return every relative path known to compact mounted `.kvimage` CSR graph shards."""
        self._ensure_loaded()
        out: set[str] = set()
        for sh in self._csr_shards.values():
            for _ns_k, rel_k in sh.nf_map.keys():
                out.add(rel_k)
        return out

    def get_file_bids(self, rel_path: str, namespaces: set[str] | None = None) -> list[int]:
        """Return all block IDs for `rel_path` across both base/overlay and compact mounted CSR shards."""
        self._ensure_loaded()
        out: list[int] = []
        seen: set[int] = set()
        if namespaces is not None:
            for ns_i in namespaces:
                for b in self.ns_file_to_bids.get((ns_i, rel_path), ()):
                    if b not in seen:
                        seen.add(b)
                        out.append(b)
                for sh in self._csr_shards.values():
                    for b in sh.get_file_bids(ns_i, rel_path):
                        if b not in seen:
                            seen.add(b)
                            out.append(b)
        else:
            for (_ns_k, rel_k), blist in self.ns_file_to_bids.items():
                if rel_k == rel_path:
                    for b in blist:
                        if b not in seen:
                            seen.add(b)
                            out.append(b)
            for sh in self._csr_shards.values():
                if sh.namespace:
                    for b in sh.get_file_bids(sh.namespace, rel_path):
                        if b not in seen:
                            seen.add(b)
                            out.append(b)
                else:
                    for (_ns_k, rel_k), (s0, e0) in sh.nf_map.items():
                        if rel_k == rel_path:
                            sh_off = sh.bid_offset
                            for b in sh.nf_bids_flat[s0:e0].tolist():
                                ib = int(b) + sh_off
                                if ib not in seen:
                                    seen.add(ib)
                                    out.append(ib)
        return out

    def get_exact_symbol_bids(self, sym: str) -> set[int]:
        """Return exact-match block IDs for `sym` across base/overlay and compact mounted CSR shards."""
        self._ensure_loaded()
        out: set[int] = set(self.symbol_to_bids.get(sym, ()))
        for sh in self._csr_shards.values():
            span = sh.sym_map.get(sym)
            if span is not None:
                sh_off = sh.bid_offset
                out.update(int(b) + sh_off for b in sh.sym_bids_flat[span[0] : span[1]].tolist())
        return out

    def _get_in_edges_for_bid(self, bid: int) -> list[int]:
        out: list[int] = []
        base_in = self.in_edges.get(bid)
        if base_in:
            out.extend(base_in)
        for sh in self._csr_shards.values():
            if sh.contains_bid_range(bid):
                sh_in = sh.get_in_edges(bid)
                if sh_in:
                    out.extend(sh_in)
        return out

    def _ensure_in_edges(self):
        with self._load_lock:
            if not self._in_edges_hydrated_from_snap and self._snap is not None:
                for src, dsts in self._snap.iter_base_edges():
                    for d in dsts:
                        self.in_edges.setdefault(d, set()).add(src)
                self._in_edges_hydrated_from_snap = True
            for sh in self._csr_shards.values():
                sh.ensure_in_edges()

    @staticmethod
    def _resolve_bin_path(path: str | Path) -> Path:
        p = Path(path)
        if p.is_dir() or (not p.suffix and p.name != "symbol_graph.bin"):
            return p / "symbol_graph.bin"
        return p

    def save_binary(self, path: str | Path) -> Path:
        """Persist symbol graph to binary CSR format (`KVHKSG01`) with UTF-8 string pool (zero JSON)."""
        self._ensure_loaded()
        target = self._resolve_bin_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        str_to_id: dict[str, int] = {"": 0}
        str_chunks: list[bytes] = [b""]
        str_offs: list[int] = [0, 0]
        str_cursor = 0

        def _intern(val: str) -> int:
            nonlocal str_cursor
            s = str(val)
            hit = str_to_id.get(s)
            if hit is not None:
                return hit
            raw = s.encode("utf-8")
            idx = len(str_to_id)
            str_to_id[s] = idx
            str_chunks.append(raw)
            str_cursor += len(raw)
            str_offs.append(str_cursor)
            return idx

        # Merge any base snap edges not overridden in self.out_edges
        out_map: dict[int, tuple[int, ...]] = dict(self.out_edges)
        if self._snap is not None:
            for src, dsts in self._snap.iter_base_edges():
                if src not in out_map and dsts:
                    out_map[src] = dsts

        out_nodes = sorted(out_map.keys())
        out_offs: list[int] = [0]
        out_edges_flat: list[int] = []
        out_types_flat: list[int] = []
        for u in out_nodes:
            dsts = out_map[u]
            etypes = self.out_edge_types.get(u)
            if etypes is None or len(etypes) != len(dsts):
                etypes = (EDGE_CALLS,) * len(dsts)
            out_edges_flat.extend(int(d) for d in dsts)
            out_types_flat.extend(int(t) for t in etypes)
            out_offs.append(len(out_edges_flat))

        sym_items = [(sym, sorted(bids)) for sym, bids in self.symbol_to_bids.items() if bids]
        sym_items.sort(key=lambda kv: kv[0])
        sym_sids: list[int] = []
        sym_offs: list[int] = [0]
        sym_bids_flat: list[int] = []
        for sym, blist in sym_items:
            sym_sids.append(_intern(sym))
            sym_bids_flat.extend(int(b) for b in blist)
            sym_offs.append(len(sym_bids_flat))

        nf_items = sorted(self.ns_file_to_bids.items(), key=lambda kv: kv[0])
        nf_ns_sids: list[int] = []
        nf_rel_sids: list[int] = []
        nf_offs: list[int] = [0]
        nf_bids_flat: list[int] = []
        for (ns, rel), blist in nf_items:
            if not blist:
                continue
            nf_ns_sids.append(_intern(ns))
            nf_rel_sids.append(_intern(rel))
            nf_bids_flat.extend(int(b) for b in blist)
            nf_offs.append(len(nf_bids_flat))

        fi_items = sorted(((k, v) for k, v in self.file_imports.items() if v), key=lambda kv: kv[0])
        fi_ns_sids: list[int] = []
        fi_rel_sids: list[int] = []
        fi_offs: list[int] = [0]
        fi_imp_sids: list[int] = []
        for (ns, rel), imps in fi_items:
            fi_ns_sids.append(_intern(ns))
            fi_rel_sids.append(_intern(rel))
            fi_imp_sids.extend(_intern(imp) for imp in imps)
            fi_offs.append(len(fi_imp_sids))

        meta_items = sorted(self.bid_to_meta.items(), key=lambda kv: kv[0])
        meta_bids: list[int] = []
        meta_rel_sids: list[int] = []
        meta_ns_sids: list[int] = []
        meta_sym_sids: list[int] = []
        meta_scope_sids: list[int] = []
        meta_kind_sids: list[int] = []
        for bid, (rel, ns, sym, scope, kind) in meta_items:
            meta_bids.append(int(bid))
            meta_rel_sids.append(_intern(rel))
            meta_ns_sids.append(_intern(ns))
            meta_sym_sids.append(_intern(sym))
            meta_scope_sids.append(_intern(scope))
            meta_kind_sids.append(_intern(kind))

        ref_items = sorted(((b, r) for b, r in self.bid_to_refs.items() if r), key=lambda kv: kv[0])
        ref_bids: list[int] = []
        ref_offs: list[int] = [0]
        ref_sids: list[int] = []
        for bid, refs in ref_items:
            ref_bids.append(int(bid))
            ref_sids.extend(_intern(r) for r in refs)
            ref_offs.append(len(ref_sids))

        str_pool_bytes = b"".join(str_chunks)
        hdr = _SG_HEADER_STRUCT.pack(
            SG_BINARY_MAGIC,
            SG_FORMAT_VERSION,
            _SG_FLAG_HAS_EDGE_TYPES,
            int(max(self.n_edges, len(out_edges_flat))),
            len(str_to_id),
            len(str_pool_bytes),
            len(out_nodes),
            len(out_edges_flat),
            len(sym_sids),
            len(sym_bids_flat),
            len(nf_ns_sids),
            len(nf_bids_flat),
            len(fi_ns_sids),
            len(fi_imp_sids),
            len(meta_bids),
            len(ref_bids),
            len(ref_sids),
        )

        tmp = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            with tmp.open("wb") as fh:
                fh.write(hdr)
                fh.write(np.asarray(str_offs, dtype="<u8").tobytes())
                if str_pool_bytes:
                    fh.write(str_pool_bytes)

                fh.write(np.asarray(out_nodes, dtype="<i8").tobytes())
                fh.write(np.asarray(out_offs, dtype="<i8").tobytes())
                fh.write(np.asarray(out_edges_flat, dtype="<i8").tobytes())

                fh.write(np.asarray(sym_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(sym_offs, dtype="<u8").tobytes())
                fh.write(np.asarray(sym_bids_flat, dtype="<i8").tobytes())

                fh.write(np.asarray(nf_ns_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(nf_rel_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(nf_offs, dtype="<u8").tobytes())
                fh.write(np.asarray(nf_bids_flat, dtype="<i8").tobytes())

                fh.write(np.asarray(fi_ns_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(fi_rel_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(fi_offs, dtype="<u8").tobytes())
                fh.write(np.asarray(fi_imp_sids, dtype="<u4").tobytes())

                fh.write(np.asarray(meta_bids, dtype="<i8").tobytes())
                fh.write(np.asarray(meta_rel_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(meta_ns_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(meta_sym_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(meta_scope_sids, dtype="<u4").tobytes())
                fh.write(np.asarray(meta_kind_sids, dtype="<u4").tobytes())

                fh.write(np.asarray(ref_bids, dtype="<i8").tobytes())
                fh.write(np.asarray(ref_offs, dtype="<u8").tobytes())
                fh.write(np.asarray(ref_sids, dtype="<u4").tobytes())
                if out_types_flat:
                    fh.write(np.asarray(out_types_flat, dtype=np.uint8).tobytes())
            safe_replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return target

    def _read_binary_into(
        self,
        bin_path: Path,
        clear_first: bool = True,
        bid_offset: int = 0,
        override_namespace: str | None = None,
        mount_tracker: dict[str, Any] | None = None,
    ) -> bool:
        if not bin_path.is_file():
            return False
        raw = bin_path.read_bytes()
        if len(raw) < _SG_HEADER_STRUCT.size:
            raise ValueError(f"Truncated symbol_graph binary header in {bin_path}")
        (
            magic,
            ver,
            _flags,
            n_edges_hdr,
            n_strings,
            str_bytes_len,
            n_out_nodes,
            total_out_edges,
            n_sym_entries,
            total_sym_bids,
            n_ns_files,
            total_nf_bids,
            n_file_imps,
            total_fi_imps,
            n_meta,
            n_ref_nodes,
            total_refs,
        ) = _SG_HEADER_STRUCT.unpack_from(raw, 0)
        if magic != SG_BINARY_MAGIC or ver != SG_FORMAT_VERSION:
            raise ValueError(f"Invalid symbol_graph binary magic={magic!r} version={ver}")

        mv = memoryview(raw)
        pos = _SG_HEADER_STRUCT.size

        def _take_arr(dtype: Any, count: int) -> np.ndarray:
            nonlocal pos
            item_sz = np.dtype(dtype).itemsize
            nbytes = int(count) * item_sz
            if pos + nbytes > len(raw):
                raise ValueError(f"Truncated symbol_graph binary payload in {bin_path}")
            arr = np.frombuffer(mv, dtype=dtype, count=int(count), offset=pos)
            pos += nbytes
            return arr

        str_offs = _take_arr("<u8", n_strings + 1)
        if pos + str_bytes_len > len(raw):
            raise ValueError(f"Truncated string pool in {bin_path}")
        str_pool_bytes = raw[pos : pos + str_bytes_len]
        pos += str_bytes_len
        strs = [
            str_pool_bytes[int(s) : int(e)].decode("utf-8")
            for s, e in zip(str_offs[:-1].tolist(), str_offs[1:].tolist())
        ]

        out_nodes = _take_arr("<i8", n_out_nodes)
        out_offs = _take_arr("<i8", n_out_nodes + 1)
        out_edges_flat = _take_arr("<i8", total_out_edges)

        sym_sids = _take_arr("<u4", n_sym_entries)
        sym_offs = _take_arr("<u8", n_sym_entries + 1)
        sym_bids_flat = _take_arr("<i8", total_sym_bids)

        nf_ns_sids = _take_arr("<u4", n_ns_files)
        nf_rel_sids = _take_arr("<u4", n_ns_files)
        nf_offs = _take_arr("<u8", n_ns_files + 1)
        nf_bids_flat = _take_arr("<i8", total_nf_bids)

        fi_ns_sids = _take_arr("<u4", n_file_imps)
        fi_rel_sids = _take_arr("<u4", n_file_imps)
        fi_offs = _take_arr("<u8", n_file_imps + 1)
        fi_imp_sids = _take_arr("<u4", total_fi_imps)

        meta_bids = _take_arr("<i8", n_meta)
        meta_rel_sids = _take_arr("<u4", n_meta)
        meta_ns_sids = _take_arr("<u4", n_meta)
        meta_sym_sids = _take_arr("<u4", n_meta)
        meta_scope_sids = _take_arr("<u4", n_meta)
        meta_kind_sids = _take_arr("<u4", n_meta)

        ref_bids = _take_arr("<i8", n_ref_nodes)
        ref_offs = _take_arr("<u8", n_ref_nodes + 1)
        ref_sids = _take_arr("<u4", total_refs)

        if (_flags & _SG_FLAG_HAS_EDGE_TYPES) and pos + int(total_out_edges) <= len(raw):
            out_types_flat = _take_arr(np.uint8, total_out_edges)
        else:
            out_types_flat = None

        if clear_first:
            self.clear()

        off = int(bid_offset)
        ns_ov = str(override_namespace) if override_namespace else None

        # 1) Symbol tables
        sym_bids_list = sym_bids_flat.tolist()
        for sid, s0, e0 in zip(sym_sids.tolist(), sym_offs[:-1].tolist(), sym_offs[1:].tolist()):
            sym = strs[sid]
            if not sym:
                continue
            remapped = [int(b) + off for b in sym_bids_list[int(s0) : int(e0)]]
            if not remapped:
                continue
            self.symbol_to_bids.setdefault(sym, set()).update(remapped)
            self.symbol_lower_to_keys.setdefault(sym.lower(), set()).add(sym)
            for b in remapped:
                prev = self.bid_to_symbols.get(b)
                if prev is None:
                    self.bid_to_symbols[b] = (sym,)
                elif sym not in prev:
                    self.bid_to_symbols[b] = (*prev, sym)
                if mount_tracker is not None:
                    mount_tracker["bids"].add(b)

        # 2) ns_file_to_bids
        nf_bids_list = nf_bids_flat.tolist()
        for ns_id, rel_id, s0, e0 in zip(
            nf_ns_sids.tolist(), nf_rel_sids.tolist(), nf_offs[:-1].tolist(), nf_offs[1:].tolist()
        ):
            ns = ns_ov if ns_ov is not None else (strs[ns_id] or "default")
            rel = strs[rel_id]
            remapped = [int(b) + off for b in nf_bids_list[int(s0) : int(e0)]]
            if not remapped:
                continue
            key = (ns, rel)
            cur = self.ns_file_to_bids.get(key)
            if cur is None:
                self.ns_file_to_bids[key] = remapped
            else:
                cur_set = set(cur)
                cur.extend(b for b in remapped if b not in cur_set)
            if mount_tracker is not None:
                mount_tracker["ns_file_keys"].add(key)
                mount_tracker["bids"].update(remapped)

        # 3) file_imports
        fi_imp_list = fi_imp_sids.tolist()
        for ns_id, rel_id, s0, e0 in zip(
            fi_ns_sids.tolist(), fi_rel_sids.tolist(), fi_offs[:-1].tolist(), fi_offs[1:].tolist()
        ):
            ns = ns_ov if ns_ov is not None else (strs[ns_id] or "default")
            rel = strs[rel_id]
            imps = tuple(strs[idx] for idx in fi_imp_list[int(s0) : int(e0)])
            if not imps:
                continue
            key = (ns, rel)
            prev_imps = self.file_imports.get(key)
            self.file_imports[key] = imps if prev_imps is None else tuple(dict.fromkeys((*prev_imps, *imps)))
            if mount_tracker is not None:
                mount_tracker["file_imp_keys"].add(key)

        # 4) bid_meta table
        for b_raw, r_id, n_id, sy_id, sc_id, k_id in zip(
            meta_bids.tolist(),
            meta_rel_sids.tolist(),
            meta_ns_sids.tolist(),
            meta_sym_sids.tolist(),
            meta_scope_sids.tolist(),
            meta_kind_sids.tolist(),
        ):
            b = int(b_raw) + off
            ns = ns_ov if ns_ov is not None else (strs[n_id] or "default")
            self.bid_to_meta[b] = (strs[r_id], ns, strs[sy_id], strs[sc_id], strs[k_id])
            if mount_tracker is not None:
                mount_tracker["bids"].add(b)

        # 5) bid_to_refs
        ref_sid_list = ref_sids.tolist()
        for b_raw, s0, e0 in zip(ref_bids.tolist(), ref_offs[:-1].tolist(), ref_offs[1:].tolist()):
            b = int(b_raw) + off
            refs = tuple(strs[idx] for idx in ref_sid_list[int(s0) : int(e0)])
            if refs:
                self.bid_to_refs[b] = refs
                if mount_tracker is not None:
                    mount_tracker["bids"].add(b)

        # 6) CSR out_edges & in_edges
        oe_list = out_edges_flat.tolist()
        ot_list = out_types_flat.tolist() if out_types_flat is not None else None
        for u_raw, s0, e0 in zip(out_nodes.tolist(), out_offs[:-1].tolist(), out_offs[1:].tolist()):
            u = int(u_raw) + off
            dsts = tuple(int(d) + off for d in oe_list[int(s0) : int(e0)])
            etypes = tuple(int(t) for t in ot_list[int(s0) : int(e0)]) if ot_list is not None else None
            self._set_out_edges(u, dsts, etypes)
            if mount_tracker is not None:
                mount_tracker["bids"].add(u)

        if clear_first or mount_tracker is None:
            self.n_edges = int(max(self.n_edges, n_edges_hdr))
        if n_out_nodes > 0 or n_edges_hdr == 0:
            self._in_edges_hydrated_from_snap = True
        self._suffixes_built = False
        return True

    def load_binary(self, path: str | Path) -> bool:
        """Load symbol graph from binary CSR format (`KVHKSG01`) with zero `json.loads()`."""
        target = self._resolve_bin_path(path)
        return self._read_binary_into(target, clear_first=True)

    def _read_json_into(
        self,
        json_path: Path,
        bid_offset: int = 0,
        override_namespace: str | None = None,
        mount_tracker: dict[str, Any] | None = None,
    ) -> bool:
        if not json_path.is_file():
            return False
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        off = int(bid_offset)
        ns_ov = str(override_namespace) if override_namespace else None

        bid_first_sym: dict[int, str] = {}
        for sym, bids in raw.get("symbol_to_bids", {}).items():
            remapped = {int(b) + off for b in bids}
            if not remapped:
                continue
            self.symbol_to_bids.setdefault(sym, set()).update(remapped)
            self.symbol_lower_to_keys.setdefault(sym.lower(), set()).add(sym)
            for b in remapped:
                bid_first_sym.setdefault(b, sym)
                prev = self.bid_to_symbols.get(b)
                if prev is None:
                    self.bid_to_symbols[b] = (sym,)
                elif sym not in prev:
                    self.bid_to_symbols[b] = (*prev, sym)
                if mount_tracker is not None:
                    mount_tracker["bids"].add(b)

        for ns_orig, fdict in raw.get("ns_file_to_bids", {}).items():
            ns = ns_ov if ns_ov is not None else (str(ns_orig) or "default")
            for rel, bids in fdict.items():
                remapped = [int(b) + off for b in bids]
                if not remapped:
                    continue
                key = (ns, rel)
                cur = self.ns_file_to_bids.get(key)
                if cur is None:
                    self.ns_file_to_bids[key] = remapped
                else:
                    cur_set = set(cur)
                    cur.extend(b for b in remapped if b not in cur_set)
                for b in remapped:
                    if b not in self.bid_to_meta:
                        self.bid_to_meta[b] = (rel, ns, bid_first_sym.get(b, ""), "", "")
                if mount_tracker is not None:
                    mount_tracker["ns_file_keys"].add(key)
                    mount_tracker["bids"].update(remapped)

        for ns_orig, fdict in raw.get("file_imports", {}).items():
            ns = ns_ov if ns_ov is not None else (str(ns_orig) or "default")
            for rel, imps in fdict.items():
                tup = tuple(imps)
                if not tup:
                    continue
                key = (ns, rel)
                prev_imps = self.file_imports.get(key)
                self.file_imports[key] = tup if prev_imps is None else tuple(dict.fromkeys((*prev_imps, *tup)))
                if mount_tracker is not None:
                    mount_tracker["file_imp_keys"].add(key)

        if mount_tracker is None:
            self.n_edges = int(raw.get("n_edges", self.n_edges))
        self._suffixes_built = False
        return True

    def save(self, cache_dir: str | Path) -> Path:
        """Persist symbol graph preferring binary CSR `symbol_graph.bin`."""
        return self.save_binary(Path(cache_dir) / "symbol_graph.bin")

    def load(self, cache_dir: str | Path) -> bool:
        """Load symbol graph preferring `symbol_graph.bin` with `symbol_graph.json` fallback."""
        cdir = Path(cache_dir)
        bin_p = cdir / "symbol_graph.bin"
        if bin_p.is_file():
            return self.load_binary(bin_p)
        json_p = cdir / "symbol_graph.json"
        if json_p.is_file():
            self.clear()
            return self._read_json_into(json_p)
        return False

    def attach_mounted_graph(
        self,
        mount_name: str,
        img_dir: str | Path,
        bid_offset: int,
        namespace: str = "default",
        lazy: bool = True,
        n_symbols: int = 0,
        n_edges: int = 0,
    ) -> bool:
        """Attach a mounted image's `symbol_graph.bin` (or `.json` fallback) with `bid_offset` remapping."""
        with self._load_lock:
            name = str(mount_name)
            if name in self._mounted_graphs or name in self._pending_mounts:
                self.detach_mounted_graph(name)

            mdir = Path(img_dir)
            bin_p = mdir / "symbol_graph.bin"
            json_p = mdir / "symbol_graph.json"
            if not bin_p.is_file() and not json_p.is_file():
                return False

            ns = "" if namespace == "" else str(namespace or "default")
            if lazy:
                self._pending_mounts[name] = (
                    mdir,
                    int(bid_offset),
                    ns,
                    int(n_symbols),
                    int(n_edges),
                )
                self.n_edges += int(n_edges)
                return True

            self._ensure_loaded()
            if bin_p.is_file():
                shard = _CompactGraphShard(name, bin_p, bid_offset=int(bid_offset), override_namespace=ns)
                self._csr_shards[name] = shard
                self._mounted_graphs[name] = {
                    "compact_shard": True,
                    "bid_offset": int(bid_offset),
                    "namespace": ns,
                    "n_edges": shard.n_edges,
                }
                self.n_edges += int(shard.n_edges)
                return True
            tracker: dict[str, Any] = {
                "bids": set(),
                "ns_file_keys": set(),
                "file_imp_keys": set(),
                "bid_offset": int(bid_offset),
                "namespace": ns,
            }
            ok = self._read_json_into(
                json_p,
                bid_offset=int(bid_offset),
                override_namespace=ns,
                mount_tracker=tracker,
            )
            if ok:
                self._mounted_graphs[name] = tracker
            return ok

    def detach_mounted_graph(self, mount_name: str) -> bool:
        """Remove all symbol/file/edge entries belonging to a mounted image graph cleanly."""
        with self._load_lock:
            name = str(mount_name)
            pend = self._pending_mounts.pop(name, None)
            if pend is not None:
                self.n_edges = max(0, self.n_edges - int(pend[4]))
                return True
            shard = self._csr_shards.pop(name, None)
            tracker = self._mounted_graphs.pop(name, None)
            if shard is not None:
                self.n_edges = max(0, self.n_edges - int(shard.n_edges))
                shard.close()
                return True
            if tracker is None:
                return False
            self._ensure_loaded()
            bids: set[int] = tracker["bids"]
            for bid in bids:
                self._unregister_bid(bid)
            for key in tracker["ns_file_keys"]:
                lst = self.ns_file_to_bids.get(key)
                if lst is not None:
                    rem = [b for b in lst if b not in bids]
                    if rem:
                        self.ns_file_to_bids[key] = rem
                    else:
                        self.ns_file_to_bids.pop(key, None)
            for key in tracker["file_imp_keys"]:
                if key not in self.ns_file_to_bids:
                    self.file_imports.pop(key, None)
            self.ns_suffix_to_rels.clear()
            self._suffixes_built = False
            return True

    def evict_mounted_graph_mmap(self, mount_name: str) -> bool:
        """Close an open mounted `_CompactGraphShard` mmap and return it to `_pending_mounts` for lazy LRU re-opening."""
        with self._load_lock:
            name = str(mount_name)
            shard = self._csr_shards.pop(name, None)
            if shard is None:
                return False
            self._mounted_graphs.pop(name, None)
            mdir = shard._bin_path.parent
            off = int(shard.bid_offset)
            ns = shard.namespace or "default"
            n_sym = len(shard.sym_map)
            n_edg = int(shard.n_edges)
            shard.close()
            self._pending_mounts[name] = (mdir, off, ns, n_sym, n_edg)
            return True

    def save_json(self, cache_dir: Path):
        self._ensure_loaded()
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        sym_map = {k: sorted(v) for k, v in self.symbol_to_bids.items() if v}
        ns_files: dict[str, dict[str, list[int]]] = {}
        for (ns, rel), bids in self.ns_file_to_bids.items():
            ns_files.setdefault(ns, {})[rel] = [int(b) for b in bids]
        f_imps: dict[str, dict[str, list[str]]] = {}
        for (ns, rel), imps in self.file_imports.items():
            if imps:
                f_imps.setdefault(ns, {})[rel] = list(imps)
        payload = {
            "symbol_to_bids": sym_map,
            "ns_file_to_bids": ns_files,
            "file_imports": f_imps,
            "n_edges": int(self.n_edges),
        }
        tmp = cache_dir / f".symbol_graph_{os.getpid()}.json"
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        safe_replace(tmp, cache_dir / "symbol_graph.json")

    def load_mmap(self, cache_dir: Path, snap: Any, n_symbols: int = 0, n_edges: int = 0) -> bool:
        """Bind read-only MmapSnapshot & defer symbol_graph.bin / .json hydration until first query/mutation."""
        cdir = Path(cache_dir)
        bin_p = cdir / "symbol_graph.bin"
        json_p = cdir / "symbol_graph.json"
        self.clear()
        self._snap = snap
        self._lazy_n_symbols = int(n_symbols)
        self.n_edges = int(n_edges)
        if bin_p.is_file():
            self._lazy_bin_path = bin_p
            return True
        if json_p.is_file():
            self._lazy_json_path = json_p
            return True
        return False

    def _ensure_loaded(self, mount_names: set[str] | None = None):
        with self._load_lock:
            bp = self._lazy_bin_path
            if bp is not None:
                self._lazy_bin_path = None
                if bp.is_file():
                    try:
                        self._read_binary_into(bp, clear_first=False)
                    except Exception:
                        pass
            else:
                p = self._lazy_json_path
                if p is not None:
                    self._lazy_json_path = None
                    if p.is_file():
                        try:
                            self._read_json_into(p)
                        except Exception:
                            pass

            if self._pending_mounts:
                if mount_names is None:
                    pending = list(self._pending_mounts.items())
                    self._pending_mounts.clear()
                else:
                    pending = [
                        (m_name, self._pending_mounts.pop(m_name))
                        for m_name in list(self._pending_mounts.keys())
                        if m_name in mount_names
                    ]
                for m_name, (mdir, bid_off, ns, _est_syms, est_edges) in pending:
                    self.n_edges = max(0, self.n_edges - int(est_edges))
                    bin_p = mdir / "symbol_graph.bin"
                    json_p = mdir / "symbol_graph.json"
                    try:
                        if bin_p.is_file():
                            shard = _CompactGraphShard(m_name, bin_p, bid_offset=int(bid_off), override_namespace=ns)
                            self._csr_shards[m_name] = shard
                            self._mounted_graphs[m_name] = {
                                "compact_shard": True,
                                "bid_offset": int(bid_off),
                                "namespace": ns,
                                "n_edges": shard.n_edges,
                            }
                            self.n_edges += int(shard.n_edges)
                            continue
                    except Exception:
                        pass
                    tracker: dict[str, Any] = {
                        "bids": set(),
                        "ns_file_keys": set(),
                        "file_imp_keys": set(),
                        "bid_offset": int(bid_off),
                        "namespace": ns,
                    }
                    ok = False
                    try:
                        if json_p.is_file():
                            ok = self._read_json_into(
                                json_p,
                                bid_offset=int(bid_off),
                                override_namespace=ns,
                                mount_tracker=tracker,
                            )
                    except Exception:
                        ok = False
                    if ok:
                        self._mounted_graphs[m_name] = tracker

    def _get_file_imports(self, ns: str, rel: str) -> tuple[str, ...]:
        imps = self.file_imports.get((ns, rel))
        if imps:
            return imps
        for sh in self._csr_shards.values():
            if not sh.namespace or sh.namespace == ns:
                sh_imps = sh.get_file_imports(ns, rel)
                if sh_imps:
                    return sh_imps
        return ()

    def _resolve_import_targets_any(self, ns: str, src_rel: str, imps: tuple[str, ...]) -> list[str]:
        if not imps:
            return []
        res = self._resolve_import_targets(ns, src_rel, imps)
        if res or not self._csr_shards:
            return res
        # Check compact shards for matching namespace
        src_dir = posixpath.dirname(src_rel)
        src_top = self._top_dir(src_rel)
        src_is_nested_subproj = bool(src_top and src_top.lower() not in self._STD_REPO_TOP_DIRS and src_rel.count("/") >= 2)
        src_ext = posixpath.splitext(src_rel)[1].lower()
        src_lang = self._EXT_LANG_FAMILY.get(src_ext)
        resolved: list[str] = []
        seen: set[str] = set()
        for sh in self._csr_shards.values():
            if sh.namespace and sh.namespace != ns:
                continue
            sh.ensure_suffix_index()

            def _valid(hit_rel: str) -> bool:
                if hit_rel == src_rel or hit_rel in seen:
                    return False
                if src_lang is not None:
                    hit_lang = self._EXT_LANG_FAMILY.get(posixpath.splitext(hit_rel)[1].lower())
                    if hit_lang is not None and hit_lang != src_lang:
                        return False
                if src_is_nested_subproj:
                    hit_top = self._top_dir(hit_rel)
                    if hit_top and hit_top != src_top and hit_top.lower() not in self._STD_REPO_TOP_DIRS:
                        return False
                return True

            def _probe(cand: str):
                norm = posixpath.normpath(cand.replace("\\", "/")).lstrip("/")
                if norm.startswith("../"):
                    return
                for suf_ext in _EXT_SUFFIX_CANDIDATES:
                    probe = f"{norm}{suf_ext}"
                    if (ns, probe) in sh.nf_map and _valid(probe):
                        seen.add(probe)
                        resolved.append(probe)
                        return
                    for hit_rel in sh.suffix_to_rels.get((ns, probe), ()):
                        if _valid(hit_rel):
                            seen.add(hit_rel)
                            resolved.append(hit_rel)
                    low = probe.lower()
                    if low != probe:
                        for hit_rel in sh.suffix_to_rels.get((ns, low), ()):
                            if _valid(hit_rel):
                                seen.add(hit_rel)
                                resolved.append(hit_rel)

            for imp in imps:
                c = imp.strip()
                if not c:
                    continue
                if c.startswith(".") and src_dir:
                    joined = posixpath.join(src_dir, c)
                    _probe(joined)
                    if src_lang == "js_ts" and joined.lower().endswith((".js", ".mjs", ".cjs")):
                        _probe(joined.rsplit(".", 1)[0])
                _probe(c)
                if src_lang == "js_ts" and c.lower().endswith((".js", ".mjs", ".cjs")):
                    _probe(c.rsplit(".", 1)[0])
                if src_lang == "go" and "/" in c:
                    gparts = [p for p in c.split("/") if p]
                    for k in range(1, min(len(gparts), 4)):
                        _probe("/".join(gparts[-k:]))
                if "." in c and "/" not in c:
                    _probe(c.replace(".", "/"))
        return resolved

    def find_symbol(
        self,
        query: str,
        tombstones: set[int],
        allowed_bids: set[int] | None = None,
        top_k: int = 16,
        namespaces: set[str] | None = None,
        line_start_fn: Any = None,
        mount_names: set[str] | None = None,
    ) -> list[tuple[int, float, str]]:
        """Find block IDs defining exact or matching symbols for query tokens.

        Breaks same-file/same-symbol ties strictly toward the earliest definition-header
        block (`min line_start`, then `min bid`) so split continuation chunks never
        hijack exact-symbol lookup or `kvhawk_read` verbatim signature coverage.
        """
        self._ensure_loaded(mount_names=mount_names)
        q = str(query).strip()
        if not q or (not self.symbol_to_bids and not self._csr_shards):
            return []
        # (weight, is_header_decl, line_start, bid, sym)
        candidates: list[tuple[float, int, int, int, str]] = []
        seen_bids: set[int] = set()
        active_shards = [
            sh for m_name, sh in self._csr_shards.items()
            if (mount_names is None or m_name in mount_names)
            and (namespaces is None or not sh.namespace or sh.namespace in namespaces)
        ]
        is_single_sym = (" " not in q and "\t" not in q and "\n" not in q and len(q) <= 80)

        def _line_start_of(bid: int) -> int:
            if line_start_fn is not None:
                ls = line_start_fn(bid)
                if ls is not None:
                    return int(ls)
            if self._snap is not None and 0 <= bid < self._snap.n_records:
                ls = self._snap.get_line_start(bid)
                if ls is not None:
                    return int(ls)
            return int(bid)

        def _is_header_forward_decl(rel_p: str, kind_v: str) -> int:
            if not rel_p:
                return 0
            low_p = rel_p.lower()
            is_hdr = low_p.endswith((".h", ".hpp", ".hh", ".hxx", ".pyi"))
            if is_hdr and kind_v in ("declaration", "preproc_declaration", "function_declarator", ""):
                return 1
            return 0

        def _score_key(sym: str, weight: float):
            raw_hits: list[int] = []
            for bid in self.symbol_to_bids.get(sym, ()):
                if bid in seen_bids or bid in tombstones:
                    continue
                if allowed_bids is not None and bid not in allowed_bids:
                    continue
                raw_hits.append(int(bid))
            for sh in active_shards:
                span = sh.sym_map.get(sym)
                if span is None:
                    continue
                sh_off = sh.bid_offset
                for b_raw in sh.sym_bids_flat[span[0] : span[1]].tolist():
                    bid = int(b_raw) + sh_off
                    if bid in seen_bids or bid in tombstones:
                        continue
                    if allowed_bids is not None and bid not in allowed_bids:
                        continue
                    raw_hits.append(bid)
            if not raw_hits:
                return

            # Group matches by (namespace, rel_path) so split continuation chunks of the same
            # function/class in the same file never tie with the earliest definition-header block.
            by_file: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
            for bid in raw_hits:
                if bid in seen_bids:
                    continue
                seen_bids.add(bid)
                meta = self.get_bid_meta(bid)
                rel_p = meta[0] if meta is not None else ""
                ns_p = meta[1] if meta is not None else ""
                kind_v = meta[4] if meta is not None else ""
                ls_v = _line_start_of(bid)
                hdr_flag = _is_header_forward_decl(rel_p, kind_v)
                by_file.setdefault((ns_p, rel_p), []).append((ls_v, bid, hdr_flag))

            for (_ns_k, _rel_k), group in by_file.items():
                group.sort(key=lambda x: (x[0], x[1]))
                for g_idx, (ls_v, bid, hdr_flag) in enumerate(group):
                    if g_idx == 0 or weight < 8.0:
                        eff_w = weight
                    else:
                        # Demote same-file continuation chunks strictly below strong_sym threshold (8.5)
                        eff_w = min(weight - 3.5, 6.0)
                    candidates.append((eff_w, hdr_flag, ls_v, bid, sym))

        def _lower_keys(low_q: str) -> list[str]:
            out_k: list[str] = list(self.symbol_lower_to_keys.get(low_q, ()))
            for sh in active_shards:
                ks = sh.sym_lower_to_keys.get(low_q)
                if ks:
                    out_k.extend(ks)
            return out_k

        # 1) Exact match
        _score_key(q, 10.0)
        # 2) Case-insensitive exact match
        for exact_k in _lower_keys(q.lower()):
            if exact_k != q:
                _score_key(exact_k, 8.5)
        # 2.5) Container enclosing_scope fallback (only for single-identifier queries, never NL sentences!)
        if is_single_sym and not any(sc >= 8.0 for sc, _, _, _, _ in candidates) and len(q) >= 3:
            ql = q.lower()
            scope_best: dict[tuple[str, str], tuple[float, int, int, int, str]] = {}
            for bid_m, (rel_m, ns_m, sym_m, sc_m, _kd_m) in self.bid_to_meta.items():
                if not sc_m or bid_m in seen_bids or bid_m in tombstones:
                    continue
                if allowed_bids is not None and bid_m not in allowed_bids:
                    continue
                sc_low = sc_m.lower()
                if sc_m == q or sc_m.endswith(f"::{q}"):
                    w = 8.0
                elif sc_low == ql or sc_low.endswith(f"::{ql}"):
                    w = 7.5
                else:
                    continue
                is_init = 0 if sym_m == "__init__" else 1
                ls_m = _line_start_of(bid_m)
                cand_tup = (w, is_init, ls_m, bid_m, sc_m)
                k_file = (ns_m, rel_m)
                prev = scope_best.get(k_file)
                if prev is None or (-cand_tup[0], cand_tup[1], cand_tup[2], cand_tup[3]) < (-prev[0], prev[1], prev[2], prev[3]):
                    scope_best[k_file] = cand_tup
            for sh in active_shards:
                # Fast string-pool filter before scanning meta_scope_sids!
                match_sids: dict[int, float] = {}
                for sid, s_val in enumerate(sh.strs):
                    if not s_val:
                        continue
                    s_low = s_val.lower()
                    if s_val == q or s_val.endswith(f"::{q}"):
                        match_sids[sid] = 8.0
                    elif s_low == ql or s_low.endswith(f"::{ql}"):
                        match_sids[sid] = 7.5
                if match_sids and sh.meta_scope_sids.size:
                    sid_arr = np.fromiter(match_sids.keys(), dtype=np.uint32)
                    hit_idxs = np.flatnonzero(np.isin(sh.meta_scope_sids, sid_arr))
                    sh_off = sh.bid_offset
                    for idx_i in hit_idxs.tolist():
                        bid_m = int(sh.meta_bids[idx_i]) + sh_off
                        if bid_m in seen_bids or bid_m in tombstones:
                            continue
                        if allowed_bids is not None and bid_m not in allowed_bids:
                            continue
                        sc_sid = int(sh.meta_scope_sids[idx_i])
                        w = match_sids[sc_sid]
                        sc_m = sh.strs[sc_sid]
                        rel_m = sh.strs[int(sh.meta_rel_sids[idx_i])]
                        ns_m = sh.namespace if sh.namespace else (sh.strs[int(sh.meta_ns_sids[idx_i])] or "default")
                        sym_m = sh.strs[int(sh.meta_sym_sids[idx_i])]
                        is_init = 0 if sym_m == "__init__" else 1
                        ls_m = _line_start_of(bid_m)
                        cand_tup = (w, is_init, ls_m, bid_m, sc_m)
                        k_file = (ns_m, rel_m)
                        prev = scope_best.get(k_file)
                        if prev is None or (-cand_tup[0], cand_tup[1], cand_tup[2], cand_tup[3]) < (-prev[0], prev[1], prev[2], prev[3]):
                            scope_best[k_file] = cand_tup
            for w, _is_init, ls_m, bid_m, sc_m in scope_best.values():
                if bid_m not in seen_bids:
                    seen_bids.add(bid_m)
                    candidates.append((w, 0, ls_m, bid_m, sc_m))
        # 3) Qualified/identifier tokens inside natural-language query or scope::sym
        parts = [p for p in q.replace("::", " ").replace(".", " ").split() if len(p) >= 3]
        for tok_s in parts:
            clean = tok_s.strip("()[]{}.,:;\"'`")
            _score_key(clean, 7.0)
            for k in _lower_keys(clean.lower()):
                _score_key(k, 6.0)
        # 4) Substring prefix/contains match if still short (single-identifier queries only — avoids O(N_syms) scan on NL!)
        if is_single_sym and len(candidates) < top_k and len(q) >= 3:
            ql = q.lower()
            for sym_low, keys in self.symbol_lower_to_keys.items():
                if sym_low.startswith(ql) or (len(ql) >= 4 and ql in sym_low):
                    w = 4.5 if sym_low.startswith(ql) else 3.0
                    for k in keys:
                        _score_key(k, w)
            for sh in active_shards:
                for sym_low, keys in sh.sym_lower_to_keys.items():
                    if sym_low.startswith(ql) or (len(ql) >= 4 and ql in sym_low):
                        w = 4.5 if sym_low.startswith(ql) else 3.0
                        for k in keys:
                            _score_key(k, w)

        candidates.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
        return [(bid, sc, sym) for sc, _hdr, _ls, bid, sym in candidates[: max(1, int(top_k))]]

    def neighbors(
        self,
        seed_bids: Iterable[int],
        tombstones: set[int],
        allowed_bids: set[int] | None = None,
        direction: str = "both",
        depth: int = 1,
        max_nodes: int = 24,
        mount_names: set[str] | None = None,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Traverse directed symbol/import graph up to depth hops respecting tombstones & namespaces."""
        self._ensure_loaded(mount_names=mount_names)
        dir_norm = (direction or "both").lower()
        if dir_norm not in ("out", "in", "both"):
            raise ValueError(f"Unsupported direction={direction!r}; expected out, in, or both.")
        if dir_norm in ("in", "both"):
            self._ensure_in_edges()

        max_d = max(1, min(3, int(depth)))
        max_n = max(1, int(max_nodes))
        seeds = [int(b) for b in seed_bids if int(b) not in tombstones and (allowed_bids is None or int(b) in allowed_bids)]
        if not seeds:
            return [], []

        visited: set[int] = set(seeds)
        frontier: list[int] = list(seeds)
        discovered: list[int] = []
        traversed_edges: list[tuple[int, int]] = []
        edge_seen: set[tuple[int, int]] = set()

        imp_cache: dict[tuple[str, str], set[str]] = {}

        def _cached_imps(ns_k: str, rel_k: str) -> set[str]:
            ck = (ns_k, rel_k)
            got = imp_cache.get(ck)
            if got is None:
                got = set(self._resolve_import_targets_any(ns_k, rel_k, self._get_file_imports(ns_k, rel_k)))
                imp_cache[ck] = got
            return got

        for _hop in range(max_d):
            next_frontier: list[int] = []
            # Two-pass priority per hop: semantic edges (calls/inherits/tests) across all frontier nodes
            # before file-level imports edges so multi-seed impact analysis is never starved by imports.
            for pass_idx in (0, 1):
                if len(discovered) >= max_n:
                    break
                for u in frontier:
                    if len(discovered) >= max_n:
                        break
                    u_meta = self.get_bid_meta(u)
                    u_top = self._top_dir(u_meta[0]) if u_meta is not None else ""
                    check_bleed = bool(u_meta is not None and u_top and u_top.lower() not in self._STD_REPO_TOP_DIRS)
                    u_imp_set = _cached_imps(u_meta[1], u_meta[0]) if check_bleed and u_meta is not None else None

                    def _allow_neighbor(v: int) -> bool:
                        if v in tombstones or (allowed_bids is not None and v not in allowed_bids):
                            return False
                        if check_bleed and u_meta is not None:
                            vm = self.get_bid_meta(v)
                            if vm is not None:
                                v_top = self._top_dir(vm[0])
                                if v_top and v_top != u_top and v_top.lower() not in self._STD_REPO_TOP_DIRS:
                                    if u_meta[0].count("/") >= 2 or vm[0].count("/") >= 2:
                                        v_imp_set = _cached_imps(vm[1], vm[0])
                                        if self._is_cross_subproject_bleed(u_meta, vm, u_imp_set=u_imp_set, v_imp_set=v_imp_set):
                                            return False
                        return True

                    def _edge_is_semantic(src_b: int, dst_b: int) -> bool:
                        return self.get_edge_type(src_b, dst_b) != "imports"

                    def _nbr_rank(v: int) -> tuple[int, int, int]:
                        vm = self.get_bid_meta(v)
                        same_t = 0 if (u_top and vm is not None and self._top_dir(vm[0]) == u_top) else 1
                        named_b = 0 if self._is_named_code_block(v) else 1
                        return (same_t, named_b, v)

                    want_sem = (pass_idx == 0)
                    if dir_norm in ("out", "both"):
                        out_cands = [
                            v for v in self.get_out_edges(u)
                            if _allow_neighbor(v) and (_edge_is_semantic(u, v) == want_sem)
                        ]
                        out_cands.sort(key=_nbr_rank)
                        for v in out_cands:
                            if (u, v) not in edge_seen:
                                edge_seen.add((u, v))
                                traversed_edges.append((u, v))
                            if v not in visited:
                                visited.add(v)
                                discovered.append(v)
                                next_frontier.append(v)
                                if len(discovered) >= max_n:
                                    break
                    if dir_norm in ("in", "both") and len(discovered) < max_n:
                        in_cands = [
                            v for v in self._get_in_edges_for_bid(u)
                            if _allow_neighbor(v) and (_edge_is_semantic(v, u) == want_sem)
                        ]
                        in_cands.sort(key=_nbr_rank)
                        for v in in_cands:
                            if (v, u) not in edge_seen:
                                edge_seen.add((v, u))
                                traversed_edges.append((v, u))
                            if v not in visited:
                                visited.add(v)
                                discovered.append(v)
                                next_frontier.append(v)
                                if len(discovered) >= max_n:
                                    break
            frontier = next_frontier
            if not frontier or len(discovered) >= max_n:
                break

        return discovered[:max_n], traversed_edges

    def expand_bids(
        self,
        seed_bids: Iterable[int],
        tombstones: set[int],
        allowed_bids: set[int] | None = None,
        depth: int = 1,
        max_extra: int = 8,
    ) -> tuple[list[int], list[str]]:
        """Expand top search hits along 1-hop dependencies and format file->file pointers."""
        seeds = [int(b) for b in seed_bids]
        disc, edges = self.neighbors(
            seeds,
            tombstones=tombstones,
            allowed_bids=allowed_bids,
            direction="both",
            depth=depth,
            max_nodes=max_extra,
        )
        pointers: list[str] = []
        seen_p: set[str] = set()
        for u, v in edges:
            mu = self.get_bid_meta(u)
            mv = self.get_bid_meta(v)
            if mu is None or mv is None or mu[0] == mv[0]:
                continue
            ptr = f"{mu[0]} -> {mv[0]}"
            if ptr not in seen_p:
                seen_p.add(ptr)
                pointers.append(ptr)
        return disc, pointers

    def _resolve_continuation_to_def(self, bid: int, tombstones: set[int]) -> int | None:
        """Resolve a split AST continuation block back to its defining named code block."""
        if bid in tombstones:
            return None
        if self._is_named_code_block(bid):
            return bid
        m = self.get_bid_meta(bid)
        if m is None:
            return None
        rel_path, ns, sym_name, scope_name, kind_v = m
        if sym_name or not rel_path or not scope_name or kind_v in self._NON_CODE_AST_KINDS:
            return None
        leaf = scope_name.rsplit("::", 1)[-1]
        file_bids = self.get_file_bids(rel_path, namespaces={ns} if ns else None)
        leaf_hit: int | None = None
        for cb in file_bids:
            if cb in tombstones:
                continue
            cm = self.get_bid_meta(cb)
            if cm is None or not cm[2] or cm[2] == "annotations" or cm[4] in self._NON_CODE_AST_KINDS:
                continue
            qual = f"{cm[3]}::{cm[2]}" if cm[3] else cm[2]
            if qual == scope_name:
                return cb
            if cm[2] == leaf and leaf_hit is None:
                leaf_hit = cb
        return leaf_hit

    def _expand_seed_bids_with_siblings(
        self,
        seeds: list[int],
        tombstones: set[int],
        allowed_bids: set[int] | None,
    ) -> tuple[list[int], set[tuple[str, str]], set[tuple[str, str]]]:
        """Expand seed blocks to sibling chunks of the same split symbol/scope."""
        expanded: list[int] = []
        seen_exp: set[int] = set()
        seed_files: set[tuple[str, str]] = set()
        seed_sym_keys: set[tuple[str, str]] = set()

        def _add_exp(b: int) -> None:
            if b in seen_exp or b in tombstones or (allowed_bids is not None and b not in allowed_bids):
                return
            seen_exp.add(b)
            expanded.append(b)
            bm = self.get_bid_meta(b)
            if bm is not None and bm[0] and bm[2]:
                seed_sym_keys.add((bm[0], bm[2]))

        for sb in seeds:
            _add_exp(sb)
            sm = self.get_bid_meta(sb)
            if sm is None or not sm[0]:
                continue
            u_rel, u_ns, u_sym, u_scope, _u_kind = sm
            seed_files.add((u_ns, u_rel))
            target_q = f"{u_scope}::{u_sym}" if (u_scope and u_sym) else (u_sym or u_scope)
            if not target_q:
                continue
            target_leaf = target_q.rsplit("::", 1)[-1]
            for fb in self.get_file_bids(u_rel, namespaces={u_ns} if u_ns else None):
                if fb in seen_exp or fb in tombstones or (allowed_bids is not None and fb not in allowed_bids):
                    continue
                fm = self.get_bid_meta(fb)
                if fm is None:
                    continue
                f_sym, f_scope = fm[2], fm[3]
                f_qual = f"{f_scope}::{f_sym}" if (f_scope and f_sym) else f_sym
                if (
                    (u_sym and f_sym == u_sym and f_scope == u_scope)
                    or f_scope == target_q
                    or f_scope.startswith(target_q + "::")
                    or (not u_sym and (f_qual == target_q or f_sym == target_leaf))
                ):
                    _add_exp(fb)
        return expanded, seed_files, seed_sym_keys

    def pack_1hop_stubs(
        self,
        seed_bids: Iterable[int],
        tombstones: set[int],
        *,
        allowed_bids: set[int] | None = None,
        blocks: Any = None,
        max_stubs: int = 8,
        mount_names: set[str] | None = None,
        cochange_graph: Any = None,
        max_cochange_stubs: int = 3,
    ) -> list[dict[str, Any]]:
        """Return compact zero-body signature stubs for 1-hop imported types, callees, callers, and co-changed files."""
        self._ensure_loaded(mount_names=mount_names)
        self._ensure_in_edges()

        seeds = [
            int(b)
            for b in seed_bids
            if int(b) not in tombstones and (allowed_bids is None or int(b) in allowed_bids)
        ]
        if not seeds:
            return []

        expanded_seeds, seed_files, seed_sym_keys = self._expand_seed_bids_with_siblings(
            seeds, tombstones, allowed_bids
        )
        cap = max(1, int(max_stubs))
        # Candidate tuples: (priority_bucket, bid, relation)
        # priority_bucket: 0=callee/inherits semantic, 1=caller semantic, 2=imports
        cands: list[tuple[int, int, str]] = []
        seen_bids: set[int] = set(expanded_seeds)

        def _collect_from_sources(src_bids: list[int]) -> None:
            for u in src_bids:
                for v in self.get_out_edges(u):
                    if v in tombstones or (allowed_bids is not None and v not in allowed_bids):
                        continue
                    v_res = self._resolve_continuation_to_def(v, tombstones)
                    if v_res is None or v_res in seen_bids:
                        continue
                    if allowed_bids is not None and v_res not in allowed_bids:
                        continue
                    vm = self.get_bid_meta(v_res)
                    if vm is None or (vm[0], vm[2]) in seed_sym_keys:
                        continue
                    etype = self.get_edge_type(u, v)
                    if etype == "inherits":
                        rel = "inherits"
                        prio = 0
                    elif etype == "imports":
                        rel = "import"
                        prio = 2
                    else:
                        rel = "callee"
                        prio = 0
                    seen_bids.add(v_res)
                    cands.append((prio, v_res, rel))

                for v in self._get_in_edges_for_bid(u):
                    if v in tombstones or (allowed_bids is not None and v not in allowed_bids):
                        continue
                    v_res = self._resolve_continuation_to_def(v, tombstones)
                    if v_res is None or v_res in seen_bids:
                        continue
                    if allowed_bids is not None and v_res not in allowed_bids:
                        continue
                    vm = self.get_bid_meta(v_res)
                    if vm is None or (vm[0], vm[2]) in seed_sym_keys:
                        continue
                    etype = self.get_edge_type(v, u)
                    if etype == "imports":
                        continue
                    rel = "caller"
                    prio = 1
                    seen_bids.add(v_res)
                    cands.append((prio, v_res, rel))

        _collect_from_sources(expanded_seeds)

        # Also include file-level 1-hop `import` edges from entry blocks of seed files (lowest priority bucket=2)
        if seed_files and len(cands) < cap:
            entry_bids: list[int] = []
            for ns_i, rel_i in sorted(seed_files):
                fbids = self.get_file_bids(rel_i, namespaces={ns_i} if ns_i else None)
                if fbids and fbids[0] not in seen_bids and fbids[0] not in tombstones and (
                    allowed_bids is None or fbids[0] in allowed_bids
                ):
                    entry_bids.append(fbids[0])
            if entry_bids:
                for u in entry_bids:
                    for v in self.get_out_edges(u):
                        if v in tombstones or (allowed_bids is not None and v not in allowed_bids):
                            continue
                        if self.get_edge_type(u, v) != "imports":
                            continue
                        v_res = self._resolve_continuation_to_def(v, tombstones)
                        if v_res is None or v_res in seen_bids:
                            continue
                        if allowed_bids is not None and v_res not in allowed_bids:
                            continue
                        vm = self.get_bid_meta(v_res)
                        if vm is None or (vm[0], vm[2]) in seed_sym_keys:
                            continue
                        seen_bids.add(v_res)
                        cands.append((2, v_res, "import"))

        # Fallback: if hit blocks were gap/header blocks with zero direct edges,
        # gather 1-hop stubs from named code symbols in the same seed files.
        if not cands and seed_files:
            file_fallback_seeds: list[int] = []
            for ns_i, rel_i in sorted(seed_files):
                for fb in self.get_file_bids(rel_i, namespaces={ns_i} if ns_i else None):
                    if fb not in seen_bids and fb not in tombstones and (allowed_bids is None or fb in allowed_bids):
                        if self._is_named_code_block(fb):
                            file_fallback_seeds.append(fb)
                            if len(file_fallback_seeds) >= 16:
                                break
                if len(file_fallback_seeds) >= 16:
                    break
            if file_fallback_seeds:
                seen_bids.update(file_fallback_seeds)
                _collect_from_sources(file_fallback_seeds)

        cands.sort(key=lambda item: (item[0], item[1]))

        # Collect Stratum git co-change companion files that share NO direct AST edge with seeds
        seed_namespaces: set[str] = {ns_i for ns_i, _rel in seed_files if ns_i}
        cochange_cands: list[tuple[str, str, int, float]] = []
        if cochange_graph is not None and seed_files and int(max_cochange_stubs) > 0:
            ast_linked_files: set[tuple[str, str]] = {(ns_i, rel_i) for ns_i, rel_i in seed_files if rel_i}
            for _p, nb, _rel in cands:
                m_nb = self.get_bid_meta(nb)
                if m_nb and m_nb[0]:
                    ast_linked_files.add((m_nb[1], m_nb[0]))
            best_co: dict[tuple[str, str], tuple[int, float]] = {}
            for ns_i, rel_i in sorted(seed_files):
                if not rel_i:
                    continue
                for n_item in cochange_graph.neighbors(rel_i, top_k=max(1, int(max_cochange_stubs))):
                    nb_rel = str(getattr(n_item, "rel_path", "") or "")
                    if not nb_rel or (ns_i, nb_rel) in ast_linked_files:
                        continue
                    co_key = (ns_i, nb_rel)
                    c_cnt = int(getattr(n_item, "cochange_count", 0) or 0)
                    c_sc = float(getattr(n_item, "score", 0.0) or 0.0)
                    prev = best_co.get(co_key)
                    if prev is None or (c_cnt, c_sc) > prev:
                        best_co[co_key] = (c_cnt, c_sc)
            cochange_cands = sorted(
                ((ns_k, rp, cnt, sc) for (ns_k, rp), (cnt, sc) in best_co.items()),
                key=lambda item: (-item[2], -item[3], item[0], item[1]),
            )[: max(1, int(max_cochange_stubs))]

        reserved_co = min(len(cochange_cands), max(1, cap // 3)) if (cochange_cands and cap >= 3) else 0
        ast_cap = max(1, cap - reserved_co) if cands else 0

        stubs: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        for _prio, nb, rel in cands:
            if len(stubs) >= ast_cap:
                break
            meta = self.get_bid_meta(nb)
            if meta is None:
                continue
            rel_path, ns_v, sym_name, scope_name, kind_v = meta
            if not rel_path or kind_v in self._NON_CODE_AST_KINDS:
                continue
            dedup_k = (ns_v, rel_path, sym_name or str(nb))
            if dedup_k in seen_keys:
                continue

            raw_text = ""
            start_line = 1
            end_line = 1
            if blocks is not None and nb in blocks:
                bm = blocks[nb]
                raw_text = str(getattr(bm, "text", "") or "")
                start_line = int(getattr(bm, "line_start", 1) or 1)
                end_line = int(getattr(bm, "line_end", start_line) or start_line)
            sig = extract_signature_stub(
                raw_text,
                symbol_name=sym_name,
                ast_kind=kind_v,
                rel_path=rel_path,
            )
            if not sig and sym_name:
                sig = f"{kind_v or 'symbol'} {sym_name}".strip()
            if not sig:
                continue
            seen_keys.add(dedup_k)
            stub_entry: dict[str, Any] = {
                "rel_path": rel_path,
                "location": f"{rel_path}:{start_line}",
                "symbol": sym_name,
                "kind": kind_v or "symbol",
                "relation": rel,
                "line_start": start_line,
                "line_end": end_line,
                "signature": sig,
            }
            if scope_name:
                stub_entry["enclosing_scope"] = scope_name
            stubs.append(stub_entry)

        # Attach co-change companion stubs alongside AST stubs (never duplicating AST-linked files)
        if cochange_cands and len(stubs) < cap:
            for co_ns, nb_rel, cc_count, cc_score in cochange_cands:
                if len(stubs) >= cap:
                    break
                co_namespaces = {co_ns} if co_ns else (seed_namespaces if seed_namespaces else None)
                fbids = [
                    fb
                    for fb in self.get_file_bids(nb_rel, namespaces=co_namespaces)
                    if fb not in tombstones and (allowed_bids is None or fb in allowed_bids)
                ]
                if not fbids:
                    continue
                chosen_bid: int | None = None
                for fb in fbids:
                    fm = self.get_bid_meta(fb)
                    if fm is not None and self._is_named_code_block(fb) and fm[4] not in self._NON_CODE_AST_KINDS:
                        chosen_bid = fb
                        break
                if chosen_bid is None:
                    chosen_bid = fbids[0]
                meta = self.get_bid_meta(chosen_bid)
                if meta is None:
                    continue
                rel_path, ns_v, sym_name, scope_name, kind_v = meta
                raw_text = ""
                start_line = 1
                end_line = 1
                if blocks is not None and chosen_bid in blocks:
                    bm = blocks[chosen_bid]
                    raw_text = str(getattr(bm, "text", "") or "")
                    start_line = int(getattr(bm, "line_start", 1) or 1)
                    end_line = int(getattr(bm, "line_end", start_line) or start_line)
                sig = extract_signature_stub(
                    raw_text,
                    symbol_name=sym_name,
                    ast_kind=kind_v,
                    rel_path=rel_path,
                )
                if not sig and sym_name:
                    sig = f"{kind_v or 'symbol'} {sym_name}".strip()
                if not sig and raw_text:
                    for raw_ln in raw_text.splitlines():
                        clean_ln = raw_ln.strip()
                        if clean_ln and not clean_ln.startswith("/* === FILE:"):
                            sig = clean_ln[:120]
                            break
                if not sig:
                    sig = rel_path
                eff_sym = sym_name or Path(rel_path).name
                dedup_k = (ns_v, rel_path, eff_sym)
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)
                stub_entry = {
                    "rel_path": rel_path,
                    "location": f"{rel_path}:{start_line}",
                    "symbol": eff_sym,
                    "kind": kind_v or "file",
                    "relation": "co_change",
                    "line_start": start_line,
                    "line_end": end_line,
                    "signature": sig,
                    "co_change_count": cc_count,
                    "co_change_score": cc_score,
                }
                if scope_name:
                    stub_entry["enclosing_scope"] = scope_name
                stubs.append(stub_entry)
        return stubs


# ---------------------------------------------------------------------------
# Compact Zero-Body Signature Extraction & Standalone 1-Hop Symbol Graph
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SymbolDef:
    """Indexed symbol definition with line span and zero-body signature."""

    name: str
    kind: str
    path: str
    start_line: int
    end_line: int
    signature: str
    scope: str = ""


_DEF_HEADER_RE = re.compile(
    r"^\s*(?:async\s+def|def|class|export\s+|pub(?:\([^)]*\))?\s+|fn\s+|func\s+|function\s+|struct\s+|enum\s+|trait\s+|interface\s+|type\s+|impl\s+|template\s*<)"
)


def extract_signature_stub(
    text: str,
    *,
    symbol_name: str = "",
    ast_kind: str = "",
    rel_path: str = "",
    include_docstring: bool = False,
) -> str:
    """Extract a compact zero-body signature stub from a code block or symbol text."""
    raw = str(text or "")
    if raw.startswith("/* === FILE:"):
        nl = raw.find("\n")
        raw = raw[nl + 1 :] if nl >= 0 else ""
    lines = raw.splitlines()
    # Skip leading breadcrumb comment lines (`// [AST: ...]` or `# [AST: ...]`)
    idx = 0
    while idx < len(lines):
        st = lines[idx].strip()
        if not st or st.startswith(("// [AST:", "# [AST:", "-- [AST:")):
            idx += 1
            continue
        break
    if idx >= len(lines):
        return f"{ast_kind or 'symbol'} {symbol_name}".strip() if symbol_name else ""

    # Advance past decorators / attributes to find the signature start
    sig_start = idx
    while sig_start < len(lines) and lines[sig_start].lstrip().startswith(("@", "#[")):
        sig_start += 1
    if sig_start >= len(lines):
        sig_start = idx

    # Include at most 2 decorators right above the header
    dec_start = max(idx, sig_start - 2)
    collected: list[str] = [lines[j].rstrip() for j in range(dec_start, sig_start) if lines[j].strip()]

    is_lean = rel_path.lower().endswith(".lean")
    is_py = (not is_lean) and (
        rel_path.lower().endswith((".py", ".pyi"))
        or lines[sig_start].lstrip().startswith(("def ", "async def ", "class "))
    )
    sig_lines: list[str] = []
    if is_lean:
        paren_depth = 0
        for j in range(sig_start, min(len(lines), sig_start + 8)):
            ln = lines[j].rstrip()
            sig_lines.append(ln)
            code_part = ln.split("--", 1)[0]
            for ch in code_part:
                if ch in "([{":
                    paren_depth += 1
                elif ch in ")]}":
                    paren_depth = max(0, paren_depth - 1)
            if paren_depth == 0 and (":=" in code_part or re.search(r"\bwhere\b", code_part)):
                break
    elif is_py:
        paren_depth = 0
        for j in range(sig_start, min(len(lines), sig_start + 8)):
            ln = lines[j].rstrip()
            sig_lines.append(ln)
            for ch in ln:
                if ch in "([{":
                    paren_depth += 1
                elif ch in ")]}":
                    paren_depth = max(0, paren_depth - 1)
            stripped_code = ln.split("#", 1)[0].rstrip()
            if paren_depth == 0 and stripped_code.endswith(":"):
                break
        if include_docstring and (sig_start + len(sig_lines)) < len(lines):
            nxt = lines[sig_start + len(sig_lines)].strip()
            if nxt.startswith(('"""', "'''")):
                sig_lines.append("    " + nxt[:120])
    else:
        for j in range(sig_start, min(len(lines), sig_start + 6)):
            ln = lines[j].rstrip()
            if "{" in ln:
                head = ln.split("{", 1)[0].rstrip()
                if head:
                    sig_lines.append(head + " { ... }")
                else:
                    sig_lines.append("{ ... }")
                break
            sig_lines.append(ln)
            if ln.rstrip().endswith(";"):
                break

    if not sig_lines:
        first = lines[idx].strip()
        return first[:160]
    out = "\n".join([*collected, *sig_lines]).strip()
    if len(out) > 280:
        out = out[:277].rstrip() + "..."
    return out


def extract_file_symbol_defs(rel_path: str, source: str) -> dict[str, Any]:
    """Fast zero-torch 1-hop symbol/import/call extractor using tree-sitter (when available), Python ast, or regex."""
    norm_path = str(rel_path or "").replace("\\", "/")
    lines = source.splitlines()
    symbols: list[SymbolDef] = []
    imports: list[str] = []
    calls: list[str] = []
    inherits: list[str] = []

    from .ast_chunker import (
        HAS_TREE_SITTER,
        _CONTAINER_TYPES,
        _DECL_TYPES,
        _SINGLE_WRAPPERS,
        _TRANSPARENT_WRAPPERS,
        _extract_file_imports,
        _extract_inherits_for_span,
        _extract_references_for_span,
        _extract_symbol_and_kind,
        _get_parser,
        _regex_extract_imports,
        _regex_extract_inherits,
        _regex_extract_refs,
        detect_language,
    )

    lang = detect_language(norm_path)
    if lang == "lean":
        from .lean_parser import extract_lean_references, parse_lean_source

        parsed_lean = parse_lean_source(source)
        def_names: set[str] = set()
        inh_seen: set[str] = set()
        for d in parsed_lean.decls:
            def_names.add(d.name)
            seg = "\n".join(lines[max(0, d.start_line - 1) : min(len(lines), d.end_line)])
            symbols.append(
                SymbolDef(
                    name=d.name,
                    kind=d.kind,
                    path=norm_path,
                    start_line=d.start_line,
                    end_line=d.end_line,
                    signature=extract_signature_stub(seg, symbol_name=d.name, ast_kind=d.kind, rel_path=norm_path),
                    scope=d.scope,
                )
            )
            for b in d.inherits:
                if b not in inh_seen:
                    inh_seen.add(b)
                    inherits.append(b)
        calls = list(extract_lean_references(source, def_names))
        return {
            "path": norm_path,
            "symbols": symbols,
            "imports": list(parsed_lean.imports),
            "calls": calls,
            "inherits": inherits,
        }

    if lang == "python":
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        if tree is not None:
            def_names: set[str] = set()
            seen_imps: set[str] = set()
            seen_calls: set[str] = set()
            seen_inh: set[str] = set()

            def _py_sig(start_l: int, end_l: int) -> str:
                seg = "\n".join(lines[max(0, start_l - 1) : min(len(lines), end_l)])
                return extract_signature_stub(seg, rel_path=norm_path)

            def _visit_py(node: ast.AST, scope: str = "") -> None:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name and alias.name not in seen_imps:
                            seen_imps.add(alias.name)
                            imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    mod = ("." * node.level) + (node.module or "")
                    if mod and mod not in seen_imps:
                        seen_imps.add(mod)
                        imports.append(mod)
                    for alias in node.names:
                        if alias.name and alias.name != "*" and alias.name not in seen_imps:
                            seen_imps.add(alias.name)
                            imports.append(alias.name)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    decs = getattr(node, "decorator_list", None) or []
                    sl = min([int(node.lineno)] + [int(d.lineno) for d in decs if hasattr(d, "lineno")])
                    el = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
                    kind = "class" if isinstance(node, ast.ClassDef) else ("method" if scope else "function")
                    def_names.add(node.name)
                    symbols.append(
                        SymbolDef(
                            name=node.name,
                            kind=kind,
                            path=norm_path,
                            start_line=sl,
                            end_line=el,
                            signature=_py_sig(sl, el),
                            scope=scope,
                        )
                    )
                    if isinstance(node, ast.ClassDef):
                        for b in node.bases:
                            if isinstance(b, ast.Name) and b.id not in seen_inh:
                                seen_inh.add(b.id)
                                inherits.append(b.id)
                            elif isinstance(b, ast.Attribute) and b.attr not in seen_inh:
                                seen_inh.add(b.attr)
                                inherits.append(b.attr)
                        nxt = f"{scope}::{node.name}" if scope else node.name
                        for ch in node.body:
                            _visit_py(ch, nxt)
                        return
                elif isinstance(node, ast.Call):
                    fn = node.func
                    cname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if cname and cname not in seen_calls:
                        seen_calls.add(cname)
                        calls.append(cname)
                for ch in ast.iter_child_nodes(node):
                    _visit_py(ch, scope)

            _visit_py(tree, "")
            calls = [c for c in calls if c not in def_names]
            return {
                "path": norm_path,
                "symbols": symbols,
                "imports": imports,
                "calls": calls,
                "inherits": inherits,
            }

    if lang and HAS_TREE_SITTER:
        parser = _get_parser(lang)
        if parser is not None:
            raw_bytes = source.encode("utf-8", errors="replace")
            try:
                ts_tree = parser.parse(raw_bytes)
                root = ts_tree.root_node
                imports = list(_extract_file_imports(raw_bytes, root))
                defined_syms: set[str] = set()

                def _walk_ts(node: Any, scope: str = "") -> None:
                    nt = node.type
                    if nt in _TRANSPARENT_WRAPPERS:
                        for ch in node.children:
                            _walk_ts(ch, scope)
                        return
                    actual = node
                    if nt in _SINGLE_WRAPPERS:
                        for ch in node.children:
                            if ch.type not in ("decorator", "comment", "@", "export", "default"):
                                actual = ch
                                break
                    at = actual.type
                    if at in _CONTAINER_TYPES or at in _DECL_TYPES:
                        sname, skind = _extract_symbol_and_kind(raw_bytes, actual)
                        if sname:
                            sl = max(1, int(node.start_point[0]) + 1)
                            el = min(len(lines), int(node.end_point[0]) + 1)
                            defined_syms.add(sname)
                            seg = "\n".join(lines[sl - 1 : el])
                            symbols.append(
                                SymbolDef(
                                    name=sname,
                                    kind=skind or at,
                                    path=norm_path,
                                    start_line=sl,
                                    end_line=el,
                                    signature=extract_signature_stub(seg, symbol_name=sname, ast_kind=skind, rel_path=norm_path),
                                    scope=scope,
                                )
                            )
                            if at in _CONTAINER_TYPES:
                                nxt = f"{scope}::{sname}" if scope else sname
                                for ch in actual.children:
                                    _walk_ts(ch, nxt)
                            return
                    for ch in node.children:
                        _walk_ts(ch, scope)

                _walk_ts(root, "")
                calls = list(_extract_references_for_span(raw_bytes, root, 0, len(raw_bytes), defined_syms))
                inherits = list(_extract_inherits_for_span(raw_bytes, root, 0, len(raw_bytes), defined_syms))
                return {
                    "path": norm_path,
                    "symbols": symbols,
                    "imports": imports,
                    "calls": calls,
                    "inherits": inherits,
                }
            except Exception:
                pass

    # Regex fallback for other languages / when tree-sitter is unavailable
    from .ast_skeleton import parse_skeleton_symbols

    sk_syms = parse_skeleton_symbols(norm_path, source)
    defined_syms = {s.name for s in sk_syms}
    for s in sk_syms:
        seg = "\n".join(lines[max(0, s.start_line - 1) : min(len(lines), s.end_line)])
        symbols.append(
            SymbolDef(
                name=s.name,
                kind=s.kind,
                path=norm_path,
                start_line=s.start_line,
                end_line=s.end_line,
                signature=extract_signature_stub(seg, symbol_name=s.name, ast_kind=s.kind, rel_path=norm_path),
                scope=s.scope,
            )
        )
    eff_lang = lang or "python"
    imports = list(_regex_extract_imports(source, eff_lang))
    calls = list(_regex_extract_refs(source, defined_syms))
    inherits = list(_regex_extract_inherits(source, eff_lang, defined_syms))
    return {
        "path": norm_path,
        "symbols": symbols,
        "imports": imports,
        "calls": calls,
        "inherits": inherits,
    }


class LightweightSymbolGraph:
    """Standalone fast zero-torch 1-hop symbol/import/call graph over `{rel_path: source}`."""

    def __init__(self, files: dict[str, str] | None = None) -> None:
        self.file_symbols: dict[str, list[SymbolDef]] = {}
        self.symbol_to_defs: dict[str, list[SymbolDef]] = {}
        self.file_imports: dict[str, list[str]] = {}
        self.file_calls: dict[str, list[str]] = {}
        self.file_inherits: dict[str, list[str]] = {}
        self.outgoing: dict[str, set[str]] = {}
        self.incoming: dict[str, set[str]] = {}
        if files:
            self.index_files(files)

    def index_files(self, files: dict[str, str]) -> None:
        self.file_symbols.clear()
        self.symbol_to_defs.clear()
        self.file_imports.clear()
        self.file_calls.clear()
        self.file_inherits.clear()
        self.outgoing.clear()
        self.incoming.clear()

        for rp, src in files.items():
            norm = str(rp).replace("\\", "/").lstrip("./")
            info = extract_file_symbol_defs(norm, src)
            syms: list[SymbolDef] = info["symbols"]
            self.file_symbols[norm] = syms
            self.file_imports[norm] = list(info["imports"])
            self.file_calls[norm] = list(info["calls"])
            self.file_inherits[norm] = list(info["inherits"])
            for sd in syms:
                self.symbol_to_defs.setdefault(sd.name, []).append(sd)

        # Build file-level 1-hop outgoing/incoming edges via symbol definitions & imports
        known_files = set(self.file_symbols.keys())
        stem_to_files: dict[str, list[str]] = {}
        for fp in known_files:
            stem = posixpath.splitext(posixpath.basename(fp))[0]
            stem_to_files.setdefault(stem, []).append(fp)

        for fp in known_files:
            outs = self.outgoing.setdefault(fp, set())
            for ref in self.file_calls.get(fp, []) + self.file_inherits.get(fp, []):
                for sd in self.symbol_to_defs.get(ref, ()):
                    if sd.path != fp:
                        outs.add(sd.path)
                        self.incoming.setdefault(sd.path, set()).add(fp)
            for imp in self.file_imports.get(fp, []):
                imp_clean = imp.lstrip(".").replace(".", "/")
                imp_base = imp_clean.rsplit("/", 1)[-1]
                suffix_hits = [
                    cand
                    for cand in known_files
                    if cand != fp
                    and (
                        posixpath.splitext(cand)[0] == imp_clean
                        or posixpath.splitext(cand)[0].endswith("/" + imp_clean)
                    )
                ]
                cands = suffix_hits if suffix_hits else list(stem_to_files.get(imp_base, ()))
                for cand in cands:
                    if cand != fp:
                        outs.add(cand)
                        self.incoming.setdefault(cand, set()).add(fp)

    def get_1hop_stubs(self, rel_path: str, *, max_stubs: int = 8) -> list[dict[str, Any]]:
        """Return compact zero-body signature stubs for imported types, callees, and top callers of `rel_path`."""
        norm = str(rel_path).replace("\\", "/").lstrip("./")
        stubs: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        cap = max(1, int(max_stubs))

        def _add_def(sd: SymbolDef, relation: str) -> None:
            if len(stubs) >= cap or sd.path == norm:
                return
            k = (sd.path, sd.name)
            if k in seen:
                return
            seen.add(k)
            stubs.append({
                "rel_path": sd.path,
                "location": f"{sd.path}:{sd.start_line}",
                "symbol": sd.name,
                "kind": sd.kind,
                "relation": relation,
                "line_start": sd.start_line,
                "line_end": sd.end_line,
                "signature": sd.signature,
            })

        for base in self.file_inherits.get(norm, []):
            for sd in self.symbol_to_defs.get(base, ()):
                _add_def(sd, "inherits")
        for callee in self.file_calls.get(norm, []):
            for sd in self.symbol_to_defs.get(callee, ()):
                _add_def(sd, "callee")
        for out_fp in sorted(self.outgoing.get(norm, ())):
            for sd in self.file_symbols.get(out_fp, ())[:2]:
                _add_def(sd, "import")
        for caller_fp in sorted(self.incoming.get(norm, ())):
            for sd in self.file_symbols.get(caller_fp, ())[:2]:
                _add_def(sd, "caller")
        return stubs[:cap]
