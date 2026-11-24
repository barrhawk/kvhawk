"""Incremental, namespace-scoped, tombstone-aware AST symbol & dependency graph."""
from __future__ import annotations

import json
import os
import posixpath
import struct
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .mmap_store import safe_replace

SG_BINARY_MAGIC = b"KVHKSG01"
SG_FORMAT_VERSION = 1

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
    stem, dot, _ = norm.rpartition(".")
    if dot and stem:
        sparts = [p for p in stem.split("/") if p]
        for k in range(1, min(len(sparts), max_parts) + 1):
            ss = "/".join(sparts[-k:])
            if ss not in out:
                out.append(ss)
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
        self.file_imports: dict[tuple[str, str], tuple[str, ...]] = {}
        self.ns_file_to_bids: dict[tuple[str, str], list[int]] = {}
        self.ns_suffix_to_rels: dict[tuple[str, str], list[str]] = {}
        self.out_edges: dict[int, tuple[int, ...]] = {}
        self.in_edges: dict[int, set[int]] = {}
        self._in_edges_hydrated_from_snap = False
        self.n_edges = 0
        self._load_lock = threading.RLock()
        self._mounted_graphs: dict[str, dict[str, Any]] = {}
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
        self.file_imports.clear()
        self.ns_file_to_bids.clear()
        self.ns_suffix_to_rels.clear()
        self.out_edges.clear()
        self.in_edges.clear()
        self._in_edges_hydrated_from_snap = False
        self.n_edges = 0
        self._mounted_graphs.clear()
        self._pending_mounts.clear()

    @property
    def symbol_count(self) -> int:
        base_n = (
            int(self._lazy_n_symbols)
            if ((self._lazy_bin_path is not None or self._lazy_json_path is not None) and not self.symbol_to_bids)
            else len(self.symbol_to_bids)
        )
        if self._pending_mounts:
            return base_n + sum(int(v[3]) for v in self._pending_mounts.values())
        return base_n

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
        old_out = self.out_edges.pop(bid, None)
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
                _try_cand(posixpath.join(src_dir, c))
            _try_cand(c)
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
    ) -> tuple[int, ...]:
        refs = self.bid_to_refs.get(bid, ())
        imps = self.file_imports.get((ns, rel_path), ())
        imp_files = self._resolve_import_targets(ns, rel_path, imps)
        imp_file_set = set(imp_files)
        src_top = self._top_dir(rel_path)
        src_meta = self.get_bid_meta(bid) or (rel_path, ns, "", "", "")

        targets: list[int] = []
        seen: set[int] = {bid}

        def _add_target(dst: int):
            if dst in seen or dst in tombstones:
                return
            dmeta = self.get_bid_meta(dst)
            if dmeta is None or dmeta[1] != ns or dmeta[0] == rel_path:
                return
            seen.add(dst)
            targets.append(dst)

        # Priority 1: symbols defined in explicitly imported/included files within same namespace
        # Priority 2: unique / low-ambiguity symbols defined anywhere in same namespace (same-subtree first)
        low_priority_hits: list[int] = []
        for ref in refs:
            if len(targets) >= max_edges:
                break
            cands = self.symbol_to_bids.get(ref)
            if not cands:
                # Fallback for Rust/C++ module->symbol suffix (e.g., Socket::new -> new / Socket)
                if "::" in ref:
                    for part in ref.split("::"):
                        cands = self.symbol_to_bids.get(part)
                        if cands:
                            break
                if not cands:
                    continue
            ns_active: list[int] = []
            for d in cands:
                if d == bid or d in tombstones:
                    continue
                dm = self.get_bid_meta(d)
                if dm is not None and dm[1] == ns and dm[0] != rel_path:
                    ns_active.append(d)
            if not ns_active:
                continue
            imp_hits = [d for d in ns_active if (self.get_bid_meta(d) or ("",))[0] in imp_file_set]
            if imp_hits:
                for d in sorted(imp_hits)[:2]:
                    _add_target(d)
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

        for d in low_priority_hits:
            if len(targets) >= max_edges:
                break
            _add_target(d)

        # Priority 3: connect #include / import file entry blocks so file-level dependency traversal works cleanly
        if len(targets) < max_edges and imp_files:
            file_bids = self.ns_file_to_bids.get((ns, rel_path), ())
            is_entry_block = (not file_bids) or (file_bids[0] == bid) or bool(imp_files and not targets)
            if is_entry_block or len(targets) < 4:
                for target_rel in imp_files:
                    if len(targets) >= max_edges:
                        break
                    tbids = [b for b in self.ns_file_to_bids.get((ns, target_rel), ()) if b not in tombstones]
                    if tbids:
                        best_t = next((b for b in tbids if self._is_named_code_block(b)), tbids[0])
                        _add_target(best_t)

        return tuple(targets[:max_edges])

    def _set_out_edges(self, bid: int, edges: tuple[int, ...]):
        old = self.out_edges.get(bid, ())
        if old:
            for d in old:
                rev = self.in_edges.get(d)
                if rev is not None:
                    rev.discard(bid)
            self.n_edges = max(0, self.n_edges - len(old))
        self.out_edges[bid] = edges
        for d in edges:
            self.in_edges.setdefault(d, set()).add(bid)
        self.n_edges += len(edges)

    def _ingest_metadata(self, blocks: list[Any], extra_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]]):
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

            def_syms, imps, refs = extra_meta.get(bid, ((sym,) if sym else (), (), ()))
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

    def build_base(
        self,
        blocks: list[Any],
        extra_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    ):
        self.clear()
        self._suffixes_built = True
        if not blocks:
            return
        self._ingest_metadata(blocks, extra_meta)
        empty_tomb: set[int] = set()
        for bm in blocks:
            bid = int(bm.block_id)
            edges = self._compute_edges_for_bid(bid, bm.rel_path, getattr(bm, "namespace", "default"), empty_tomb)
            if edges:
                bm.edge_ids = edges
                self._set_out_edges(bid, edges)
            else:
                bm.edge_ids = ()
                self.out_edges[bid] = ()

    def add_blocks(
        self,
        blocks: list[Any],
        extra_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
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
            edges = self._compute_edges_for_bid(bid, bm.rel_path, getattr(bm, "namespace", "default"), tombstones)
            bm.edge_ids = edges
            self._set_out_edges(bid, edges)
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
                changed = False
                for r in refs:
                    for dst in new_ns_by_sym.get(r, ()):
                        dm = self.get_bid_meta(dst)
                        if dm is not None and dm[1] == u_ns and dm[0] != u_rel and dst not in cur and len(cur) < 16:
                            cur.append(dst)
                            changed = True
                if changed:
                    self._set_out_edges(u_bid, tuple(cur))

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
        if self._pending_mounts:
            self._ensure_loaded()
            m = self.bid_to_meta.get(bid)
            if m is not None:
                return m
        return None

    def get_out_edges(self, bid: int) -> tuple[int, ...]:
        if bid in self.out_edges:
            return self.out_edges[bid]
        if self._snap is not None and 0 <= bid < self._snap.n_records:
            return self._snap.get_edge_ids(bid)
        if self._pending_mounts:
            self._ensure_loaded()
            if bid in self.out_edges:
                return self.out_edges[bid]
        return ()

    def _ensure_in_edges(self):
        with self._load_lock:
            if self._in_edges_hydrated_from_snap or self._snap is None:
                return
            for src, dsts in self._snap.iter_base_edges():
                for d in dsts:
                    self.in_edges.setdefault(d, set()).add(src)
            self._in_edges_hydrated_from_snap = True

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
        for u in out_nodes:
            dsts = out_map[u]
            out_edges_flat.extend(int(d) for d in dsts)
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
            0,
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
        for u_raw, s0, e0 in zip(out_nodes.tolist(), out_offs[:-1].tolist(), out_offs[1:].tolist()):
            u = int(u_raw) + off
            dsts = tuple(int(d) + off for d in oe_list[int(s0) : int(e0)])
            self._set_out_edges(u, dsts)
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

            ns = str(namespace or "default")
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
            tracker: dict[str, Any] = {
                "bids": set(),
                "ns_file_keys": set(),
                "file_imp_keys": set(),
                "bid_offset": int(bid_offset),
                "namespace": ns,
            }
            if bin_p.is_file():
                ok = self._read_binary_into(
                    bin_p,
                    clear_first=False,
                    bid_offset=int(bid_offset),
                    override_namespace=ns,
                    mount_tracker=tracker,
                )
            else:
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
            tracker = self._mounted_graphs.pop(name, None)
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

    def _ensure_loaded(self):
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
                pending = list(self._pending_mounts.items())
                self._pending_mounts.clear()
                for m_name, (mdir, bid_off, ns, _est_syms, est_edges) in pending:
                    self.n_edges = max(0, self.n_edges - int(est_edges))
                    bin_p = mdir / "symbol_graph.bin"
                    json_p = mdir / "symbol_graph.json"
                    tracker: dict[str, Any] = {
                        "bids": set(),
                        "ns_file_keys": set(),
                        "file_imp_keys": set(),
                        "bid_offset": int(bid_off),
                        "namespace": ns,
                    }
                    ok = False
                    try:
                        if bin_p.is_file():
                            ok = self._read_binary_into(
                                bin_p,
                                clear_first=False,
                                bid_offset=int(bid_off),
                                override_namespace=ns,
                                mount_tracker=tracker,
                            )
                        elif json_p.is_file():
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

    def find_symbol(
        self,
        query: str,
        tombstones: set[int],
        allowed_bids: set[int] | None = None,
        top_k: int = 16,
    ) -> list[tuple[int, float, str]]:
        """Find block IDs defining exact or matching symbols for query tokens."""
        self._ensure_loaded()
        q = str(query).strip()
        if not q or not self.symbol_to_bids:
            return []
        candidates: list[tuple[float, int, str]] = []
        seen_bids: set[int] = set()

        def _score_key(sym: str, weight: float):
            for bid in self.symbol_to_bids.get(sym, ()):
                if bid in seen_bids or bid in tombstones:
                    continue
                if allowed_bids is not None and bid not in allowed_bids:
                    continue
                seen_bids.add(bid)
                candidates.append((weight, bid, sym))

        # 1) Exact match
        if q in self.symbol_to_bids:
            _score_key(q, 10.0)
        # 2) Case-insensitive exact match
        for exact_k in self.symbol_lower_to_keys.get(q.lower(), ()):
            if exact_k != q:
                _score_key(exact_k, 8.5)
        # 2.5) Container enclosing_scope fallback (e.g. classes/structs indexed on older snapshots without header symbol)
        if not any(sc >= 8.0 for sc, _, _ in candidates) and len(q) >= 3:
            ql = q.lower()
            scope_best: dict[tuple[str, str], tuple[float, int, int, str]] = {}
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
                cand_tup = (w, is_init, bid_m, sc_m)
                k_file = (ns_m, rel_m)
                prev = scope_best.get(k_file)
                if prev is None or (-cand_tup[0], cand_tup[1], cand_tup[2]) < (-prev[0], prev[1], prev[2]):
                    scope_best[k_file] = cand_tup
            for w, _is_init, bid_m, sc_m in scope_best.values():
                if bid_m not in seen_bids:
                    seen_bids.add(bid_m)
                    candidates.append((w, bid_m, sc_m))
        # 3) Qualified/identifier tokens inside natural-language query or scope::sym
        parts = [p for p in q.replace("::", " ").replace(".", " ").split() if len(p) >= 3]
        for tok_s in parts:
            clean = tok_s.strip("()[]{}.,:;\"'`")
            if clean in self.symbol_to_bids:
                _score_key(clean, 7.0)
            for k in self.symbol_lower_to_keys.get(clean.lower(), ()):
                _score_key(k, 6.0)
        # 4) Substring prefix/contains match if still short
        if len(candidates) < top_k and len(q) >= 3:
            ql = q.lower()
            for sym_low, keys in self.symbol_lower_to_keys.items():
                if sym_low.startswith(ql) or (len(ql) >= 4 and ql in sym_low):
                    w = 4.5 if sym_low.startswith(ql) else 3.0
                    for k in keys:
                        _score_key(k, w)

        candidates.sort(key=lambda x: (-x[0], x[1]))
        return [(bid, sc, sym) for sc, bid, sym in candidates[: max(1, int(top_k))]]

    def neighbors(
        self,
        seed_bids: Iterable[int],
        tombstones: set[int],
        allowed_bids: set[int] | None = None,
        direction: str = "both",
        depth: int = 1,
        max_nodes: int = 24,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Traverse directed symbol/import graph up to depth hops respecting tombstones & namespaces."""
        self._ensure_loaded()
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
                got = set(self._resolve_import_targets(ns_k, rel_k, self.file_imports.get(ck, ())))
                imp_cache[ck] = got
            return got

        for _hop in range(max_d):
            next_frontier: list[int] = []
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

                def _nbr_rank(v: int) -> tuple[int, int, int]:
                    vm = self.get_bid_meta(v)
                    same_t = 0 if (u_top and vm is not None and self._top_dir(vm[0]) == u_top) else 1
                    named_b = 0 if self._is_named_code_block(v) else 1
                    return (same_t, named_b, v)

                if dir_norm in ("out", "both"):
                    out_cands = [v for v in self.get_out_edges(u) if _allow_neighbor(v)]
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
                    in_cands = [v for v in self.in_edges.get(u, ()) if _allow_neighbor(v)]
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
