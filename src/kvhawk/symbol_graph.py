"""Incremental, namespace-scoped, tombstone-aware AST symbol & dependency graph."""
from __future__ import annotations

import json
import os
import posixpath
from pathlib import Path
from typing import Any, Iterable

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

    def __init__(self):
        self._snap: Any = None
        self._lazy_json_path: Path | None = None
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

    def clear(self):
        self._snap = None
        self._lazy_json_path = None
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

    @property
    def symbol_count(self) -> int:
        if self._lazy_json_path is not None and not self.symbol_to_bids:
            return int(self._lazy_n_symbols)
        return len(self.symbol_to_bids)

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
        resolved: list[str] = []
        seen: set[str] = set()

        def _try_cand(cand: str):
            norm = posixpath.normpath(cand.replace("\\", "/")).lstrip("/")
            if norm.startswith("../"):
                return
            for suf_ext in _EXT_SUFFIX_CANDIDATES:
                probe = f"{norm}{suf_ext}"
                if (ns, probe) in self.ns_file_to_bids and probe != src_rel and probe not in seen:
                    seen.add(probe)
                    resolved.append(probe)
                    return
                for hit_rel in self.ns_suffix_to_rels.get((ns, probe), ()):
                    if hit_rel != src_rel and hit_rel not in seen:
                        seen.add(hit_rel)
                        resolved.append(hit_rel)
                low = probe.lower()
                if low != probe:
                    for hit_rel in self.ns_suffix_to_rels.get((ns, low), ()):
                        if hit_rel != src_rel and hit_rel not in seen:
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
        # Priority 2: unique / low-ambiguity symbols defined anywhere in same namespace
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
            elif len(ns_active) <= 4:
                low_priority_hits.extend(sorted(ns_active)[:2])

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
                        _add_target(tbids[0])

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
        return None

    def get_out_edges(self, bid: int) -> tuple[int, ...]:
        if bid in self.out_edges:
            return self.out_edges[bid]
        if self._snap is not None and 0 <= bid < self._snap.n_records:
            return self._snap.get_edge_ids(bid)
        return ()

    def _ensure_in_edges(self):
        if self._in_edges_hydrated_from_snap or self._snap is None:
            return
        for src, dsts in self._snap.iter_base_edges():
            for d in dsts:
                self.in_edges.setdefault(d, set()).add(src)
        self._in_edges_hydrated_from_snap = True

    def save_json(self, cache_dir: Path):
        self._ensure_loaded()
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
        os.replace(tmp, cache_dir / "symbol_graph.json")

    def load_mmap(self, cache_dir: Path, snap: Any, n_symbols: int = 0, n_edges: int = 0) -> bool:
        """Bind read-only MmapSnapshot & defer symbol_graph.json hydration until first query/mutation."""
        p = Path(cache_dir) / "symbol_graph.json"
        self.clear()
        self._snap = snap
        self._lazy_n_symbols = int(n_symbols)
        self.n_edges = int(n_edges)
        if not p.is_file():
            return False
        self._lazy_json_path = p
        return True

    def _ensure_loaded(self):
        p = self._lazy_json_path
        if p is None:
            return
        self._lazy_json_path = None
        if not p.is_file():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return
        for sym, bids in raw.get("symbol_to_bids", {}).items():
            bset = {int(b) for b in bids}
            if bset:
                self.symbol_to_bids[sym] = bset
                self.symbol_lower_to_keys.setdefault(sym.lower(), set()).add(sym)
                for b in bset:
                    prev = self.bid_to_symbols.get(b)
                    self.bid_to_symbols[b] = (sym,) if prev is None else (*prev, sym)
        for ns, fdict in raw.get("ns_file_to_bids", {}).items():
            for rel, bids in fdict.items():
                self.ns_file_to_bids[(ns, rel)] = [int(b) for b in bids]
        for ns, fdict in raw.get("file_imports", {}).items():
            for rel, imps in fdict.items():
                self.file_imports[(ns, rel)] = tuple(imps)
        self.n_edges = int(raw.get("n_edges", self.n_edges))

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

        for _hop in range(max_d):
            next_frontier: list[int] = []
            for u in frontier:
                if len(discovered) >= max_n:
                    break
                if dir_norm in ("out", "both"):
                    for v in self.get_out_edges(u):
                        if v in tombstones or (allowed_bids is not None and v not in allowed_bids):
                            continue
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
                    for v in sorted(self.in_edges.get(u, ())):
                        if v in tombstones or (allowed_bids is not None and v not in allowed_bids):
                            continue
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
