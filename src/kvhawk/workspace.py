"""KVHawk System-1 Workspace Controller (Zero-PyTorch ONNX/mmap CPU + 3-Bit KV Triton GPU)."""
from __future__ import annotations

import fnmatch
import importlib.util
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .ann_index import IvfInt8Index
from .ast_chunker import HAS_TREE_SITTER, AstChunk, chunk_file_ast, format_chunk_header
from .firewall import IgnoreFirewall, InlineSecretScanner
from .git_layers import GitLayerManager, git_diff_since, git_head_sha, git_worktree_status, is_git_repo
from .images import KVImageStore
from .json_grammar import JsonSelectorGrammar
from .layers import KVLAYER_SCHEMA, LayerRecord, compute_layer_digest, layer_base_bid
from .mmap_store import (
    CacheFileLock,
    ContentBlobCache,
    LazyBlockRegistry,
    MmapSnapshot,
    open_mmap_snapshot,
    save_mmap_snapshot,
    sha256_bytes,
    validate_manifest,
)
from .onnx_embedder import (
    DEFAULT_ONNX_MODEL,
    ONNX_MODEL_PRESETS,
    QUANT_DTYPE_INT8,
    OnnxCrossEncoderReranker,
    OnnxInt8Embedder,
    resolve_onnx_model_spec,
    resolve_reranker_model_spec,
)
from .symbol_graph import SymbolGraphIndex, _is_test_block
from .tlb import MultiMmapTLB, NumpyTokenTLB
from .watcher import WorkspaceWatcher

BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".pdf", ".bin", ".o", ".a", ".so",
    ".xz", ".gz", ".bz2", ".zip", ".ttf", ".woff", ".woff2", ".pyc", ".bmp", ".ppm",
    ".pbm", ".pgm", ".webp", ".tiff", ".tif", ".exe", ".dll", ".dylib", ".tar",
    ".pt", ".pth", ".safetensors", ".npy", ".npz", ".gguf", ".onnx", ".sqlite", ".db",
    ".kvb",
}

SKIP_DIRS = {
    ".git", ".kvhawk", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    "node_modules", ".venv", "venv", "dist", "build", ".egg-info",
}

_TOKEN_RE = re.compile(r"0x[0-9a-fA-F]+|[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]")

_NL_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "i", "in", "into", "is", "it", "its", "of", "on",
    "or", "our", "should", "that", "the", "their", "them", "there", "these", "they",
    "this", "to", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your",
})
_DOC_QUERY_TERMS = frozenset({
    "readme", "doc", "docs", "documentation", "changelog", "install", "license",
    "guide", "tutorial", "markdown", "results", "benchmark", "json",
})
_DOC_OR_DATA_EXTS = (".md", ".rst", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".log")
_CODE_IDENT_RE = re.compile(
    r"(?:_|::|->|\(\)|^0x[0-9a-fA-F]+$|[a-z][A-Z]|[A-Z]{2,}[a-z]|"
    r"[a-zA-Z0-9]+\.(?:py|c|h|cc|cpp|hpp|rs|go|ts|tsx|js|jsx|java|sh|yaml|yml|json|toml)$)"
)


def _classify_search_query(
    query: str,
    sym_raw: list[tuple[int, float, str]],
) -> tuple[bool, bool, str, list[tuple[int, float]]]:
    """Separate conceptual NL questions from identifier/symbol queries without hurting exact code lookup."""
    raw_words = re.findall(r"[A-Za-z0-9_.:/-]+", query)
    content_words = [w for w in raw_words if w.lower() not in _NL_STOPWORDS and len(w) >= 2]
    wants_docs = any(w.lower() in _DOC_QUERY_TERMS for w in content_words)
    has_code_ident = any(_CODE_IDENT_RE.search(w) for w in content_words)
    strong_syms = [
        (bid, sc)
        for bid, sc, sym in sym_raw
        if sc >= 8.0 or (sc >= 6.0 and (len(content_words) <= 3 or bool(_CODE_IDENT_RE.search(sym))))
    ]
    is_nl = (not strong_syms) and (not has_code_ident) and len(content_words) >= 4
    lex_query = " ".join(content_words) if (is_nl and content_words) else query
    return is_nl, wants_docs, lex_query, strong_syms


class _RegexVocabTokenizer:
    """Fast dependency-free deterministic code tokenizer mapped into Gemma-4's 262K vocab space."""

    bos_token_id = 1
    pad_token_id = 0
    eos_token_id = 2
    vocab_size = 262144

    @staticmethod
    def encode_with_pieces(text: str) -> list[int]:
        ids: list[int] = []
        for m in _TOKEN_RE.finditer(text):
            tok_s = m.group(0)
            ids.append((zlib.crc32(tok_s.encode("utf-8")) % 262130) + 10)
            if "_" in tok_s:
                for sub in tok_s.split("_"):
                    if len(sub) >= 2:
                        ids.append((zlib.crc32(sub.lower().encode("utf-8")) % 262130) + 10)
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.encode_with_pieces(text)


def _has_supported_cuda() -> bool:
    # Fast-path guard keeps CPU-only hosts from ever importing torch in auto mode.
    if not (os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/nvidia0")):
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability(0)
        return (major, minor) >= (7, 5)
    except Exception:
        return False


def _iter_repo_stats(
    root: Path,
    firewall: IgnoreFirewall | None = None,
    max_file_bytes: int = 2 * 1024 * 1024,
) -> tuple[dict[str, tuple[str | Path, int, int]], int]:
    """Fast stat-only scandir repo walk honoring ignore rules and hard secret filename blocks."""
    out: dict[str, tuple[str | Path, int, int]] = {}
    blocked_secret_files = 0
    if root.is_file():
        rel = root.name
        if firewall is not None:
            skip, reason = firewall.should_skip(rel, is_dir=False)
            if skip:
                return out, (1 if reason == "secret_filename" else 0)
        st = root.stat()
        out[rel] = (root, int(st.st_size), int(st.st_mtime_ns))
        return out, 0

    fw_block_secrets = bool(firewall and firewall.block_secrets)
    is_secret_base = None
    if fw_block_secrets:
        from .firewall import is_secret_basename as _is_sec_base
        is_secret_base = _is_sec_base

    root_rules = firewall.rules_for_dir("") if firewall is not None else []
    stack: list[tuple[str, str, list[Any]]] = [(str(root), "", root_rules)]
    while stack:
        cur_p, rel_dir, parent_rules = stack.pop()
        try:
            with os.scandir(cur_p) as it:
                entries = list(it)
        except OSError:
            continue

        if firewall is not None:
            if rel_dir and any(e.name in (".gitignore", ".kvhawkignore") for e in entries):
                dir_rules = firewall.rules_for_dir(rel_dir)
            else:
                dir_rules = parent_rules
        else:
            dir_rules = []

        prefix = f"{rel_dir}/" if rel_dir else ""
        has_rules = bool(dir_rules)

        for ent in entries:
            name = ent.name
            if ent.is_symlink():
                continue
            if ent.is_dir(follow_symlinks=False):
                if name in SKIP_DIRS or name.endswith(".egg-info"):
                    continue
                rel_d = f"{prefix}{name}"
                if has_rules and firewall.is_ignored_with_rules(rel_d, dir_rules, is_dir=True):
                    continue
                stack.append((ent.path, rel_d, dir_rules))
                continue

            if not ent.is_file(follow_symlinks=False):
                continue
            dot = name.rfind(".")
            if dot > 0 and name[dot:].lower() in BINARY_EXTS:
                continue
            if fw_block_secrets and is_secret_base is not None and is_secret_base(name):
                blocked_secret_files += 1
                continue
            rel = f"{prefix}{name}"
            if firewall is not None and (
                name in SKIP_DIRS
                or name.endswith(".egg-info")
                or (has_rules and firewall.is_ignored_with_rules(rel, dir_rules, is_dir=False))
            ):
                continue
            try:
                st = ent.stat(follow_symlinks=False)
            except OSError:
                continue
            sz = int(st.st_size)
            if sz <= 0 or sz > max_file_bytes:
                continue
            out[rel] = (ent.path, sz, int(st.st_mtime_ns))

    return out, blocked_secret_files


def _iter_repo_files(
    root: Path,
    max_file_bytes: int = 2 * 1024 * 1024,
    firewall: IgnoreFirewall | None = None,
) -> list[tuple[Path, str]]:
    fw = firewall if firewall is not None else IgnoreFirewall(root if root.is_dir() else root.parent, block_secrets=True)
    stats_map, _ = _iter_repo_stats(root, firewall=fw, max_file_bytes=max_file_bytes)
    out: list[tuple[Path, str]] = []
    for rel in sorted(stats_map.keys()):
        p, _, _ = stats_map[rel]
        try:
            with open(p, "rb") as fh:
                head = fh.read(4096)
        except OSError:
            continue
        if b"\x00" in head:
            continue
        out.append((Path(p), rel))
    return out


def _sanitize_rel_path(rel_path: str) -> str:
    raw = str(rel_path).replace("\\", "/").strip()
    if not raw or raw.startswith("/"):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    parts = [p for p in raw.split("/") if p and p != "."]
    if not parts or ":" in parts[0] or any(p == ".." for p in parts):
        raise ValueError(f"Unsafe path traversal: {rel_path!r}")
    return "/".join(parts)


def collect_text_files(
    root: str | Path,
    max_files: int = 3000,
    max_total_bytes: int = 32 * 1024 * 1024,
    secret_firewall: bool = True,
    secret_policy: str = "block",
) -> dict[str, str]:
    """Collect normalized relative-path UTF-8 text files under `root` within firewall and size bounds."""
    root_p = Path(root).resolve()
    if not root_p.exists():
        raise FileNotFoundError(f"Directory not found: {root_p}")
    fw = IgnoreFirewall(root_p if root_p.is_dir() else root_p.parent, block_secrets=secret_firewall)
    scanner = InlineSecretScanner() if secret_firewall else None
    out: dict[str, str] = {}
    total_b = 0
    for fp, rel in _iter_repo_files(root_p, firewall=fw):
        if len(out) >= max_files:
            break
        try:
            txt = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if scanner is not None:
            ok, txt, _ = scanner.scan_chunk(txt, policy=secret_policy)
            if not ok:
                continue
        b_len = len(txt.encode("utf-8", errors="replace"))
        if out and total_b + b_len > max_total_bytes:
            break
        out[rel] = txt
        total_b += b_len
    return out


def _materialize_inline_files(dest_dir: Path, files: dict[str, str]) -> Path:
    shutil.rmtree(dest_dir, ignore_errors=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_raw, content in files.items():
        rel = _sanitize_rel_path(rel_raw)
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(str(content), encoding="utf-8")
    return dest_dir


@dataclass
class BlockMeta:
    block_id: int
    rel_path: str
    line_start: int
    line_end: int
    text: str
    token_ids: list[int]
    tok_set: set[int]
    source: str = "base"
    namespace: str = "default"
    file_sha256: str = ""
    symbol_name: str = ""
    enclosing_scope: str = ""
    ast_kind: str = ""
    edge_ids: tuple[int, ...] = ()
    flags: int = 0


def _chunk_file_lines_with_bodies(
    rel_path: str,
    content: str,
    tok,
    block_size: int,
) -> list[tuple[int, int, str, str, list[int]]]:
    lines = content.splitlines(keepends=True)
    if not lines:
        return []
    blocks: list[tuple[int, int, str, str, list[int]]] = []
    cur_lines: list[str] = []
    cur_toks: list[int] = []
    start_ln = 1

    def _emit(l_start: int, l_end: int, raw_lines: list[str], body_t: list[int]):
        raw_txt = "".join(raw_lines)
        hdr = f"/* === FILE: {rel_path}:{l_start}-{l_end} === */\n"
        hdr_t = tok.encode(hdr, add_special_tokens=False)[: max(4, block_size // 4)]
        pay_cap = max(8, block_size - len(hdr_t))
        seq = (hdr_t + body_t[:pay_cap])[:block_size]
        blocks.append((l_start, l_end, f"{hdr}{raw_txt}", raw_txt, seq))

    cur_ln = 1
    for ln in lines:
        lt = tok.encode(ln, add_special_tokens=False)
        if not lt:
            lt = tok.encode(ln.strip() or " ", add_special_tokens=False)
        if len(lt) > block_size - 8:
            if cur_lines:
                _emit(start_ln, cur_ln - 1, cur_lines, cur_toks)
                cur_lines = []
                cur_toks = []
            step = max(8, block_size - 16)
            for s0 in range(0, len(lt), step):
                sub_t = lt[s0 : s0 + step]
                _emit(cur_ln, cur_ln, [ln[:4000]], sub_t)
            start_ln = cur_ln + 1
            cur_ln += 1
            continue

        if cur_lines and (len(cur_toks) + len(lt) > (block_size - max(8, block_size // 5))):
            _emit(start_ln, cur_ln - 1, cur_lines, cur_toks)
            cur_lines = [ln]
            cur_toks = list(lt)
            start_ln = cur_ln
        else:
            cur_lines.append(ln)
            cur_toks.extend(lt)
        cur_ln += 1

    if cur_lines:
        _emit(start_ln, cur_ln - 1, cur_lines, cur_toks)
    return blocks


def _chunk_file_lines(
    rel_path: str,
    content: str,
    tok,
    block_size: int,
) -> list[tuple[int, int, str, list[int]]]:
    return [(ls, le, btxt, toks) for ls, le, btxt, _, toks in _chunk_file_lines_with_bodies(rel_path, content, tok, block_size)]


_TEST_QUERY_TERMS = frozenset({
    "test", "tests", "pytest", "unittest", "spec", "specs", "fixture", "fixtures",
    "assert", "mock", "regression", "conftest",
})

_AST_KIND_ALIASES: dict[str, frozenset[str]] = {
    "function": frozenset({
        "function_definition", "function_declaration", "method_definition",
        "method_declaration", "function_item", "function_signature_item",
        "preproc_function_def",
    }),
    "method": frozenset({"method_definition", "method_declaration", "function_definition", "function_item"}),
    "class": frozenset({
        "class_definition", "class_declaration", "class_specifier", "interface_declaration",
    }),
    "struct": frozenset({"struct_specifier", "struct_item", "struct_type", "type_definition", "type_declaration"}),
    "type": frozenset({
        "type_definition", "type_declaration", "type_alias_declaration", "enum_specifier", "enum_item",
        "struct_specifier", "struct_item", "interface_declaration", "trait_item",
    }),
    "macro": frozenset({"preproc_def", "preproc_function_def", "macro_definition"}),
    "markdown": frozenset({"markdown_section"}),
}


def _query_asks_for_tests(query: str) -> bool:
    words = re.findall(r"[A-Za-z0-9_]+", query.lower())
    return any(w in _TEST_QUERY_TERMS or w.startswith("test_") for w in words)


def _match_glob_pattern(rel_path: str, pattern: str) -> bool:
    norm = str(rel_path or "").replace("\\", "/").lstrip("./")
    pat = str(pattern or "").replace("\\", "/").strip()
    if not pat:
        return True
    if fnmatch.fnmatch(norm, pat):
        return True
    if "/**/" in pat and fnmatch.fnmatch(norm, pat.replace("/**/", "/")):
        return True
    if pat.startswith("**/") and fnmatch.fnmatch(norm, pat[3:]):
        return True
    if "/" not in pat and fnmatch.fnmatch(norm.rsplit("/", 1)[-1], pat):
        return True
    return False


def _normalize_ast_kind_filter(ast_kind: str | list[str] | tuple[str, ...] | None) -> set[str] | None:
    if ast_kind is None:
        return None
    items = [ast_kind] if isinstance(ast_kind, str) else list(ast_kind)
    allowed: set[str] = set()
    for it in items:
        s = str(it or "").strip().lower()
        if not s:
            continue
        if s in _AST_KIND_ALIASES:
            allowed.update(_AST_KIND_ALIASES[s])
        allowed.add(s)
    return allowed if allowed else None


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


def _truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    matches = list(_TOKEN_RE.finditer(text))
    if len(matches) <= max_tokens:
        return text
    cut_pos = matches[max_tokens - 1].end()
    return text[:cut_pos].rstrip()


def _format_context_packet(
    query: str,
    hits: list[dict],
    brief_text: str | None = None,
    max_tokens: int | None = None,
) -> str:
    budget = int(max_tokens) if (max_tokens is not None and int(max_tokens) > 0) else None
    header = f"<kvhawk_context query={query!r} n_hits={len(hits)}>"
    footer = "</kvhawk_context>"
    parts = [header]
    used = _approx_token_count(header) + _approx_token_count(footer)
    if brief_text:
        synth = f"<system1_synthesis>\n{brief_text.strip()}\n</system1_synthesis>"
        if budget is None or used + _approx_token_count(synth) <= budget:
            parts.append(synth)
            used += _approx_token_count(synth)
    included = 0
    for h in hits:
        open_tag = (
            f"<span rank={h['rank']} block_id={h['block_id']} file={h['rel_path']!r} "
            f"lines='{h['line_start']}-{h['line_end']}' namespace={h.get('namespace', 'default')!r} score={h['score']}>"
        )
        close_tag = "</span>"
        body = h.get("text", "").rstrip()
        full_span = f"{open_tag}\n{body}\n{close_tag}"
        span_toks = _approx_token_count(full_span)
        if budget is not None and used + span_toks > budget:
            overhead = _approx_token_count(open_tag) + _approx_token_count(close_tag) + 2
            rem = budget - used - overhead
            if rem >= 16:
                clipped = _truncate_text_to_tokens(body, rem)
                if clipped:
                    parts.append(f"{open_tag}\n{clipped}\n{close_tag}")
                    used += _approx_token_count(parts[-1])
                    included += 1
            break
        parts.append(full_span)
        used += span_toks
        included += 1
    if budget is not None and included != len(hits):
        parts[0] = f"<kvhawk_context query={query!r} n_hits={included} truncated_from={len(hits)} max_tokens={budget}>"
    parts.append(footer)
    return "\n".join(parts)


def _format_selector_packet(
    query: str,
    hits: list[dict],
    candidate_pool: int,
    deps: list[str] | None = None,
    max_tokens: int | None = None,
) -> str:
    """Format JSON-selected verbatim spans with sanitized dependency pointers and zero System-1 prose."""
    budget = int(max_tokens) if (max_tokens is not None and int(max_tokens) > 0) else None
    header = f"<kvhawk_selected_context query={query!r} candidate_pool={candidate_pool} n_selected={len(hits)}>"
    footer = "</kvhawk_selected_context>"
    parts = [header]
    used = _approx_token_count(header) + _approx_token_count(footer)
    if deps:
        dep_block = "\n".join(["<dependency_pointers>", *deps, "</dependency_pointers>"])
        if budget is None or used + _approx_token_count(dep_block) <= budget:
            parts.append(dep_block)
            used += _approx_token_count(dep_block)
    included = 0
    for h in hits:
        open_tag = (
            f"<span rank={h['rank']} block_id={h['block_id']} file={h['rel_path']!r} "
            f"lines='{h['line_start']}-{h['line_end']}' namespace={h.get('namespace', 'default')!r} score={h['score']}>"
        )
        close_tag = "</span>"
        body = h.get("text", "").rstrip()
        full_span = f"{open_tag}\n{body}\n{close_tag}"
        span_toks = _approx_token_count(full_span)
        if budget is not None and used + span_toks > budget:
            overhead = _approx_token_count(open_tag) + _approx_token_count(close_tag) + 2
            rem = budget - used - overhead
            if rem >= 16:
                clipped = _truncate_text_to_tokens(body, rem)
                if clipped:
                    parts.append(f"{open_tag}\n{clipped}\n{close_tag}")
                    used += _approx_token_count(parts[-1])
                    included += 1
            break
        parts.append(full_span)
        used += span_toks
        included += 1
    if budget is not None and included != len(hits):
        parts[0] = (
            f"<kvhawk_selected_context query={query!r} candidate_pool={candidate_pool} "
            f"n_selected={included} truncated_from={len(hits)} max_tokens={budget}>"
        )
    parts.append(footer)
    return "\n".join(parts)


class _RWLockGuard:
    """Reusable context manager bound to a `_ReentrantRWLock` in either read or write mode."""

    def __init__(self, rw: "_ReentrantRWLock", write: bool):
        self._rw = rw
        self._write = write

    def __enter__(self) -> "_RWLockGuard":
        if self._write:
            self._rw.acquire_write()
        else:
            self._rw.acquire_read()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._write:
            self._rw.release_write()
        else:
            self._rw.release_read()


class _ReentrantRWLock:
    """Reentrant Readers/Writer lock supporting concurrent readers, exclusive writers,
    same-thread reader->reader / writer->writer nesting, writer->reader downgrade, and
    fail-safe reader->writer upgrade without deadlocks."""

    def __init__(self):
        self._cond = threading.Condition(threading.Lock())
        self._readers: dict[int, int] = {}
        self._writer_tid: int | None = None
        self._writer_depth: int = 0
        self._waiting_writers: int = 0
        self._upgraded_reads: int = 0

    def rlock(self) -> _RWLockGuard:
        return _RWLockGuard(self, write=False)

    def wlock(self) -> _RWLockGuard:
        return _RWLockGuard(self, write=True)

    def acquire_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid or self._readers.get(tid, 0) > 0:
                self._readers[tid] = self._readers.get(tid, 0) + 1
                return
            while self._writer_tid is not None or self._waiting_writers > 0:
                self._cond.wait()
            self._readers[tid] = 1

    def release_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            cnt = self._readers.get(tid, 0)
            if cnt <= 0:
                raise RuntimeError("release_read called without holding read lock")
            if cnt == 1:
                del self._readers[tid]
                if not self._readers:
                    self._cond.notify_all()
            else:
                self._readers[tid] = cnt - 1

    def acquire_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._writer_depth += 1
                return
            saved_reads = self._readers.pop(tid, 0)
            if saved_reads > 0 and not self._readers:
                self._cond.notify_all()
            self._waiting_writers += 1
            acquired = False
            try:
                while self._writer_tid is not None or bool(self._readers):
                    self._cond.wait()
                self._writer_tid = tid
                self._writer_depth = 1
                self._upgraded_reads = saved_reads
                acquired = True
            finally:
                self._waiting_writers -= 1
                if not acquired:
                    if saved_reads > 0:
                        self._readers[tid] = self._readers.get(tid, 0) + saved_reads
                    self._cond.notify_all()

    def release_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid != tid or self._writer_depth <= 0:
                raise RuntimeError("release_write called without holding write lock")
            self._writer_depth -= 1
            if self._writer_depth == 0:
                if self._upgraded_reads > 0:
                    self._readers[tid] = self._readers.get(tid, 0) + self._upgraded_reads
                    self._upgraded_reads = 0
                self._writer_tid = None
                self._cond.notify_all()


_ANN_FILES: tuple[str, ...] = (
    "ann_centroids.bin",
    "ann_offsets.bin",
    "ann_ids.bin",
    "ann_vecs.bin",
    "ann_scales.bin",
)


class _CpuDenseIndex:
    """Zero-PyTorch INT8 dense index backed by `IvfInt8Index` + zero-copy mounted mmap views."""

    def __init__(self, embedder: OnnxInt8Embedder, default_namespace: str = "default"):
        self.embedder = embedder
        self.dim = int(embedder.vector_dim)
        self.default_namespace = str(default_namespace or "default")
        self._ivf_namespaces: set[str] = {self.default_namespace}
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8: np.ndarray = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc: np.ndarray = np.zeros((0,), dtype=np.float16)
        self._ivf = IvfInt8Index(dim=self.dim)
        self._mounts: dict[str, dict[str, Any]] = {}
        self._mount_embedders: dict[tuple[str, int], OnnxInt8Embedder] = {}

    def clear(self) -> None:
        self._ivf.close()
        for entry in list(self._mounts.values()):
            ann = entry.get("ann")
            if ann is not None:
                ann.close()
        self._mounts.clear()
        self._ivf_namespaces = {self.default_namespace}
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc = np.zeros((0,), dtype=np.float16)

    def close(self) -> None:
        self.clear()

    def attach_mmap(
        self,
        base_bids: np.ndarray,
        base_i8: np.ndarray,
        base_sc: np.ndarray,
        cache_dir: Path | None = None,
    ) -> None:
        self.base_bids = base_bids
        self.base_i8 = base_i8
        self.base_sc = base_sc
        if base_i8.ndim == 2 and base_i8.shape[1] != self.dim:
            self.dim = int(base_i8.shape[1])
            self.embedder.vector_dim = self.dim
        self._ivf.close()
        if cache_dir is not None and all((cache_dir / fn).is_file() for fn in _ANN_FILES):
            try:
                loaded = IvfInt8Index.load_mmap(cache_dir)
                if loaded.dim == self.dim and loaded._n_base == int(len(base_bids)):
                    self._ivf = loaded
                    return
                loaded.close()
            except Exception:
                pass
        self._ivf = IvfInt8Index(dim=self.dim)
        if len(base_bids) > 0:
            self._ivf.build(base_i8, base_sc, base_bids)

    def save_mmap(self, cache_dir: Path) -> None:
        if self._ivf._use_ivf and (len(self._ivf) > 0 or len(self.base_bids) > 0):
            self._ivf.save_mmap(cache_dir)
        else:
            for ann_fn in _ANN_FILES:
                (cache_dir / ann_fn).unlink(missing_ok=True)

    def attach_mount(
        self,
        mount_name: str,
        dense_i8: np.ndarray,
        dense_sc: np.ndarray,
        start_bid: int,
        namespace: str = "default",
        img_dir: Path | None = None,
        model_id: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        name = str(mount_name)
        self.detach_mount(name)
        n_rows = int(dense_i8.shape[0])
        m_dim = int(dense_i8.shape[1]) if dense_i8.ndim == 2 else self.dim
        ann: IvfInt8Index | None = None
        if img_dir is not None and n_rows > 0 and all((img_dir / fn).is_file() for fn in _ANN_FILES):
            try:
                cand = IvfInt8Index.load_mmap(img_dir)
                if cand.dim == m_dim and cand._n_base == n_rows:
                    ann = cand
                else:
                    cand.close()
            except Exception:
                ann = None
        if ann is None and n_rows >= 4096:
            # Never fall back to O(N) linear scan on large mounted cartridges missing ann_*.bin
            ann = IvfInt8Index(dim=m_dim)
            ann.build(dense_i8, dense_sc, np.arange(n_rows, dtype=np.int64))
        m_model = str(model_id or self.embedder.model_id)
        m_max_t = int(max_tokens) if max_tokens is not None else int(self.embedder.max_tokens)
        self._mounts[name] = {
            "start_bid": int(start_bid),
            "end_bid": int(start_bid) + n_rows,
            "namespace": str(namespace or "default"),
            "i8": dense_i8,
            "sc": dense_sc,
            "dim": m_dim,
            "model_id": m_model,
            "max_tokens": m_max_t,
            "ann": ann,
        }

    def _get_embedder_for_spec(self, model_id: str, max_tokens: int) -> OnnxInt8Embedder:
        if model_id == self.embedder.model_id and int(max_tokens) == int(self.embedder.max_tokens):
            return self.embedder
        key = (model_id, int(max_tokens))
        emb = self._mount_embedders.get(key)
        if emb is None:
            emb = OnnxInt8Embedder(
                model_id=model_id,
                max_tokens=int(max_tokens),
                use_coreml=self.embedder.use_coreml,
                accelerator=self.embedder.accelerator,
                openvino_device=self.embedder.openvino_device,
            )
            self._mount_embedders[key] = emb
        return emb

    def detach_mount(self, mount_name: str) -> bool:
        entry = self._mounts.pop(str(mount_name), None)
        if entry is None:
            return False
        ann = entry.get("ann")
        if ann is not None:
            ann.close()
        return True

    def remove_bids(self, bids: Iterable[int]) -> int:
        return self._ivf.remove_bids(bids)

    def add_vectors(
        self,
        bids: list[int],
        i8: np.ndarray,
        sc: np.ndarray,
        is_base: bool = False,
        namespace: str | None = None,
    ) -> None:
        if not bids:
            return
        self._ivf_namespaces.add(str(namespace or self.default_namespace))
        v = np.asarray(i8, dtype=np.int8)
        s = np.asarray(sc, dtype=np.float16).reshape(-1)
        if v.ndim == 2 and v.shape[1] != self.dim:
            self.dim = int(v.shape[1])
            self.embedder.vector_dim = self.dim
            self._ivf.close()
            self._ivf = IvfInt8Index(dim=self.dim)
        if is_base and len(self.base_bids) == 0:
            self.base_bids = np.asarray(bids, dtype=np.int64)
            self.base_i8 = np.ascontiguousarray(v, dtype=np.int8)
            self.base_sc = np.ascontiguousarray(s, dtype=np.float16)
            self._ivf.build(self.base_i8, self.base_sc, self.base_bids)
            return
        self._ivf.add(v, s, bids)

    def add_texts(
        self,
        bids: list[int],
        texts: list[str],
        is_base: bool = False,
        namespace: str | None = None,
    ) -> None:
        if not bids:
            return
        i8, sc = self.embedder.encode_int8(texts, is_query=False)
        self.add_vectors(bids, i8, sc, is_base=is_base, namespace=namespace)

    def score(
        self,
        query: str,
        tombstones: set[int],
        top_k: int = 64,
        allowed_bids: set[int] | None = None,
        namespaces: set[str] | None = None,
    ) -> list[tuple[float, int]]:
        if len(self._ivf) == 0 and not self._mounts:
            return []
        if allowed_bids is not None and len(allowed_bids) == 0:
            return []
        k = max(1, int(top_k))
        qv_cache: dict[tuple[str, int], np.ndarray] = {}

        def _query_vec_for(model_id: str, max_tok: int) -> np.ndarray:
            key = (model_id, int(max_tok))
            got = qv_cache.get(key)
            if got is None:
                emb = self._get_embedder_for_spec(model_id, int(max_tok))
                got = emb.encode_texts([query], is_query=True)[0]
                qv_cache[key] = got
            return got

        candidates: list[tuple[float, int]] = []

        if len(self._ivf) > 0 and (namespaces is None or bool(self._ivf_namespaces & namespaces)):
            qv_base = _query_vec_for(self.embedder.model_id, self.embedder.max_tokens)
            for bid, sc in self._ivf.search(qv_base, top_k=k, tombstones=tombstones, allowed_bids=allowed_bids):
                candidates.append((float(sc), int(bid)))

        if self._mounts:
            for m in self._mounts.values():
                if namespaces is not None and m["namespace"] not in namespaces:
                    continue
                start_b = int(m["start_bid"])
                end_b = int(m["end_bid"])
                n_m = end_b - start_b
                if n_m <= 0:
                    continue
                local_tomb = {b - start_b for b in tombstones if start_b <= b < end_b} if tombstones else None
                if allowed_bids is not None and namespaces is None:
                    local_allowed = {b - start_b for b in allowed_bids if start_b <= b < end_b}
                    if not local_allowed:
                        continue
                    if len(local_allowed) == n_m:
                        local_allowed = None
                else:
                    # When `namespaces` matched `m["namespace"]`, all mount bids are already authorized in O(1).
                    local_allowed = None

                m_model = str(m.get("model_id", self.embedder.model_id))
                m_max_t = int(m.get("max_tokens", self.embedder.max_tokens))
                q = np.asarray(_query_vec_for(m_model, m_max_t), dtype=np.float32).reshape(-1)
                if q.shape[0] != int(m.get("dim", self.dim)):
                    continue
                q_norm = float(np.linalg.norm(q))
                qn = (q / q_norm) if q_norm > 1e-12 else None

                ann = m.get("ann")
                if ann is not None:
                    for lb, sc in ann.search(
                        q,
                        top_k=k,
                        tombstones=local_tomb or None,
                        allowed_bids=local_allowed,
                    ):
                        candidates.append((float(sc), start_b + int(lb)))
                elif qn is not None:
                    i8_mat = m["i8"]
                    sc_arr = m["sc"]
                    sims = np.empty((n_m,), dtype=np.float32)
                    for s0 in range(0, n_m, 4096):
                        e0 = min(n_m, s0 + 4096)
                        sims[s0:e0] = (i8_mat[s0:e0].astype(np.float32) @ qn) * sc_arr[s0:e0].astype(np.float32)
                    if local_tomb:
                        for lb in local_tomb:
                            sims[lb] = -1e9
                    if local_allowed is not None:
                        mask = np.zeros((n_m,), dtype=bool)
                        for lb in local_allowed:
                            mask[lb] = True
                        sims[~mask] = -1e9
                    km = min(k, n_m)
                    idx = np.argpartition(sims, -km)[-km:]
                    for li in idx.tolist():
                        if sims[li] > -1e8:
                            candidates.append((float(sims[li]), start_b + int(li)))

        candidates.sort(key=lambda x: (-x[0], x[1]))
        return candidates[:k]


class KVHawkWorkspace:
    """Thread-safe System-1 workspace: Zero-PyTorch ONNX/mmap/Git CPU engine + 3-bit KV Triton GPU mode."""

    def __init__(
        self,
        repo_path: str | Path | None = None,
        mode: str = "auto",
        model_dir: str | Path | None = None,
        router_ckpt: str | Path | None = None,
        shard_dir: str | Path | None = None,
        max_blocks: int = 50000,
        dense_model: str | None = None,
        persist: bool = False,
        cache_dir: str | Path | None = None,
        watch: bool = False,
        debounce_ms: int = 75,
        git_layers: bool = False,
        secret_firewall: bool = True,
        secret_policy: str = "block",
        dense_max_tokens: int | None = None,
        compact_tombstone_ratio: float = 0.25,
        compact_diff_ratio: float = 0.25,
        compact_min_delta_files: int = 32,
        namespace: str = "default",
        ast_chunking: bool = True,
        use_coreml: bool = False,
        accelerator: str | None = None,
        openvino_device: str | None = None,
        reranker: str | bool | None = None,
        reranker_top_n: int = 24,
        reranker_max_tokens: int | None = None,
        selector_adapter: str | Path | None = None,
    ):
        self._rwlock = _ReentrantRWLock()
        self._rlock = self._rwlock.rlock()
        self._wlock = self._rwlock.wlock()
        self._lock = self._wlock
        self._sym_init_lock = threading.Lock()
        req_mode = (mode or "auto").lower()
        if req_mode == "auto":
            if model_dir is not None and _has_supported_cuda():
                self.mode = "gpu"
            elif (
                importlib.util.find_spec("onnxruntime") is not None
                and importlib.util.find_spec("tokenizers") is not None
            ):
                self.mode = "hybrid_cpu"
            else:
                self.mode = "lexical"
        elif req_mode in ("lexical", "hybrid_cpu", "gpu", "mock_triton"):
            self.mode = req_mode
        else:
            raise ValueError(f"Unsupported mode={mode!r}; expected auto, lexical, hybrid_cpu, gpu, or mock_triton.")

        self.model_dir = str(model_dir) if model_dir else None
        self.router_ckpt = str(router_ckpt) if router_ckpt else None
        self.selector_adapter = str(selector_adapter) if selector_adapter else None
        self._explicit_dense_model = dense_model is not None
        self._explicit_dense_max_tokens = dense_max_tokens is not None
        raw_dense = dense_model or (DEFAULT_ONNX_MODEL if self.mode == "hybrid_cpu" else None)
        if raw_dense:
            resolved_dense, resolved_max_tok = resolve_onnx_model_spec(raw_dense, dense_max_tokens)
            self.dense_model: str | None = resolved_dense
            self.dense_max_tokens = max(16, int(resolved_max_tok))
        else:
            self.dense_model = None
            self.dense_max_tokens = max(16, int(dense_max_tokens)) if dense_max_tokens is not None else 512
        self.use_coreml = bool(use_coreml)
        self.accelerator = accelerator
        self.openvino_device = openvino_device
        self.max_blocks = max(1, int(max_blocks))
        self._owns_shard_dir = shard_dir is None
        self._shard_root = Path(shard_dir) if shard_dir else Path(tempfile.mkdtemp(prefix="kvhawk_ws_"))
        self._temp_dirs: list[Path] = []

        self.persist_enabled = bool(persist or cache_dir is not None)
        self._explicit_cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None
        self._persist_dir: Path | None = self._explicit_cache_dir
        self.watch_enabled = bool(watch)
        self.debounce_ms = int(debounce_ms)
        self.git_layers_enabled = bool(git_layers)
        self.secret_firewall_enabled = bool(secret_firewall)
        if secret_policy not in ("block", "redact"):
            raise ValueError(f"Unsupported secret_policy={secret_policy!r}; expected 'block' or 'redact'.")
        self.secret_policy = str(secret_policy)
        self.default_namespace = str(namespace or "default")
        self.ast_chunking = bool(ast_chunking and HAS_TREE_SITTER)

        self.repo_path: Path | None = None
        self.device_str = "cpu"
        self.tok = _RegexVocabTokenizer()
        self.block_size = 511

        self.blocks = LazyBlockRegistry()
        self.file_to_bids: dict[str, list[int]] = {}
        self.tombstones: set[int] = set()
        self.n_base_blocks = 0
        self.next_bid = 0
        self._base_files_count = 0
        self.ast_parsed_files = 0
        self._sym_graph = SymbolGraphIndex()
        self._last_graph_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}

        # Namespace isolation + secret firewall + mmap telemetry
        self._ns_to_bids: dict[str, set[int]] = {}
        self._firewall: IgnoreFirewall | None = None
        self._secret_scanner = InlineSecretScanner() if self.secret_firewall_enabled else None
        self.secrets_blocked_files = 0
        self.secrets_blocked_chunks = 0
        self.loaded_from_mmap = False
        self.cold_reload_ms = 0.0
        self.reencoded_files = 0
        self.reused_blob_files = 0

        # Blob cache (keyed strictly by file_sha256)
        self._blob_cache: ContentBlobCache | None = ContentBlobCache(
            (self._persist_dir / "blobs") if self._persist_dir else (self._shard_root / "blobs")
        )
        self._file_stats: dict[str, dict[str, Any]] = {}

        # Git .kvlayer + watcher managers
        self._git_mgr = GitLayerManager(
            compact_tombstone_ratio=compact_tombstone_ratio,
            compact_diff_ratio=compact_diff_ratio,
            compact_min_delta_files=compact_min_delta_files,
        )
        self._watcher: WorkspaceWatcher | None = None

        # Zero-PyTorch CPU Lexical + ONNX INT8 hybrid structures
        self._lex_tlb: NumpyTokenTLB | None = None
        self._mount_tlbs = MultiMmapTLB()
        self._lex_overlay: dict[int, BlockMeta] = {}
        self._lex_mounts: dict[str, list[int]] = {}
        self._image_mounts: dict[str, tuple[int, int, str]] = {}
        self._mount_namespaces: dict[str, str] = {}
        self._layer_stack: list[LayerRecord] = []
        self._max_idf_fallback = 12.0

        self._embedder: OnnxInt8Embedder | None = (
            OnnxInt8Embedder(
                model_id=self.dense_model,
                max_tokens=self.dense_max_tokens,
                use_coreml=self.use_coreml,
                accelerator=self.accelerator,
                openvino_device=self.openvino_device,
            )
            if self.mode == "hybrid_cpu"
            else None
        )
        self._cpu_dense: _CpuDenseIndex | None = (
            _CpuDenseIndex(self._embedder, default_namespace=self.default_namespace) if self._embedder is not None else None
        )
        self._reranker_top_n = max(4, int(reranker_top_n))
        rr_spec = resolve_reranker_model_spec(reranker, reranker_max_tokens)
        if rr_spec is not None and (
            self._embedder is None
            or (not self._embedder.is_hash_test)
            or rr_spec[0] == "hash_reranker_test"
        ):
            self._reranker: OnnxCrossEncoderReranker | None = OnnxCrossEncoderReranker(
                model_id=rr_spec[0],
                max_tokens=rr_spec[1],
            )
        else:
            self._reranker = None

        # GPU / mock_triton mode runtime handles (lazy-loaded only when needed)
        self._rt_loaded = False
        self._model = None
        self._selector_adapter_loaded = False
        self._selector_vocab_index = None
        self._bos_id = 1
        self._eos_ids: set[int] = {1}
        self._nope_mask = None
        self._router = None
        self._rot_emb = None
        self._store = None
        self._cache = None
        self._overlay = None
        self._hdr_ids: list[int] = [1]
        self._c_post = "\n"

        if repo_path is not None:
            self.index_repo(repo_path, max_blocks=max_blocks)

    def _ensure_kv_runtime(self):
        if self._rt_loaded:
            return
        import torch
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig

        import gemma4_turboquant_paging_pt as TQ
        import hawk1b_engine as H1B
        import stage2_nope_kv_router as S2
        import triton_turboquant_attn as TTQ

        if self.mode == "mock_triton":
            self.device_str = "cpu"
            rng_state = torch.random.get_rng_state()
            torch.manual_seed(0)
            try:
                cfg = Gemma4TextConfig(
                    vocab_size=256,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=10,
                    num_kv_shared_layers=5,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_global_key_value_heads=1,
                    head_dim=32,
                    global_head_dim=64,
                    hidden_size_per_layer_input=32,
                    sliding_window=64,
                    max_position_embeddings=1024,
                    layer_types=["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"],
                    attention_k_eq_v=True,
                )
                self._model = Gemma4ForCausalLM(cfg).eval()
                self._nope_mask = H1B.get_global_nope_mask(self._model)
                self._router = S2.NativeL14MultiVectorRouter(
                    hidden_dim=128, nope_dim=int(self._nope_mask.sum().item()),
                    mlp_dim=64, pool_dim=32, embed_dim=16, n_doc_slots=4, n_query_slots=2,
                ).eval()
            finally:
                torch.random.set_rng_state(rng_state)

            class _ByteTok:
                bos_token_id = 1
                pad_token_id = 0
                vocab_size = 256

                def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                    return [min(255, b + 16) for b in text.encode("utf-8", errors="replace")]

                def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                    bs = bytearray(max(0, min(255, int(t) - 16)) for t in ids if int(t) >= 16)
                    return bs.decode("utf-8", errors="replace")

            self.tok = _ByteTok()
            self._bos_id = 1
            self._eos_ids = {1}
            self.block_size = 48
            self._rot_emb = TQ.FastRandomOrthogonal(self._router.embed_dim, seed=2026, device=torch.device("cpu"))
            self._cache = TTQ.PreallocTurboQuantKVCache(self._model, k_mse_bits=2, v_mse_bits=3, max_seq_len=512)
            self._cache.max_seq_len = 512
        else:
            dev = torch.device("cuda:0" if _has_supported_cuda() else "cpu")
            self.device_str = str(dev)
            if self.model_dir:
                os.environ["E2B_MODEL_DIR"] = self.model_dir
            import worker_stage2_nope_router as W

            self._model, self.tok, self._bos_id, self._eos_ids, self._nope_mask = W.load_frozen_e2b(dev)
            self.block_size = 511
            ckpt_p = Path(self.router_ckpt) if self.router_ckpt else (
                Path(__file__).resolve().parents[2] / "checkpoints" / "stage2_v4_code_router_e2b.pt"
            )
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            rcfg = ckpt["config"]
            self._router = S2.NativeL14MultiVectorRouter(
                hidden_dim=int(rcfg["hidden_dim"]),
                nope_dim=int(rcfg["nope_dim"]),
                mlp_dim=int(rcfg.get("mlp_dim", 512)),
                pool_dim=int(rcfg["pool_dim"]),
                embed_dim=int(rcfg["embed_dim"]),
                n_doc_slots=int(rcfg["n_doc_slots"]),
                n_query_slots=int(rcfg["n_query_slots"]),
            ).to(dev).eval()
            self._router.load_state_dict(ckpt["state_dict_fp32"], strict=True)
            self._rot_emb = TQ.FastRandomOrthogonal(self._router.embed_dim, seed=2026, device=dev)
            self._cache = TTQ.PreallocTurboQuantKVCache(self._model, k_mse_bits=2, v_mse_bits=3, max_seq_len=36864)
            self._cache.max_seq_len = 36864

        if self.selector_adapter:
            TTQ.load_and_merge_l15_34_selector_adapter(self._model, self.selector_adapter)
            self._selector_adapter_loaded = True
        from .selector_grammar_spec import VocabPrefixIndex

        self._selector_vocab_index = VocabPrefixIndex.from_tokenizer(self.tok)
        self._rt_loaded = True

    @property
    def _is_cpu_mode(self) -> bool:
        return self.mode in ("lexical", "hybrid_cpu")

    def _dense_header_spec(self) -> tuple[str, int, str, int]:
        if self._embedder is None:
            return ("lexical", 0, "none", 0)
        return (
            self._embedder.model_id,
            int(self._embedder.vector_dim),
            self._embedder.quant_dtype,
            int(self._embedder.max_tokens),
        )

    def _chunker_version(self) -> str:
        return "ast_v1" if self.ast_chunking else "line_v1"

    def _has_layer(self, name: str) -> bool:
        return any(layer.name == name for layer in self._layer_stack)

    def _git_layer_bundle_dir(self, base_sha: str, target_sha: str) -> Path | None:
        base_root = self._persist_dir or self._shard_root
        return base_root / "git_layers" / f"{base_sha[:12]}__{target_sha[:12]}.kvlayer"

    def _n_base_files_count(self) -> int:
        return max(self._base_files_count, 1)

    def _add_ns_bids(self, namespace: str, bids: Iterable[int]):
        s = self._ns_to_bids.setdefault(str(namespace), set())
        s.update(int(b) for b in bids)

    def _remove_ns_bids(self, bids: Iterable[int]):
        drop = {int(b) for b in bids}
        if not drop:
            return
        empty_ns: list[str] = []
        for ns, s in self._ns_to_bids.items():
            s.difference_update(drop)
            if not s and ns != self.default_namespace:
                empty_ns.append(ns)
        for ns in empty_ns:
            self._ns_to_bids.pop(ns, None)

    def _allowed_bids_for_namespaces(self, namespace: str | None, namespaces: list[str] | None) -> tuple[set[str] | None, set[int] | None]:
        req_ns: set[str] | None = None
        if namespaces is not None:
            req_ns = {str(n).strip() for n in namespaces if str(n).strip()}
        elif namespace is not None:
            req_ns = {str(namespace).strip()}
        if req_ns is None:
            return None, None
        allowed: set[int] = set()
        for ns in req_ns:
            allowed.update(self._ns_to_bids.get(ns, ()))
        return req_ns, allowed

    def _reset_store(self, stop_watcher_flag: bool = True):
        if stop_watcher_flag and self._watcher is not None:
            self._watcher.stop()
            self._watcher = None
        if self._store is not None:
            self._store.close()
            self._store = None
        if self._lex_tlb is not None:
            self._lex_tlb.close()
            self._lex_tlb = None
        self._mount_tlbs.close()
        self.blocks.clear()
        if self._shard_root.exists():
            shutil.rmtree(self._shard_root, ignore_errors=True)
        self._shard_root.mkdir(parents=True, exist_ok=True)
        for td in self._temp_dirs:
            shutil.rmtree(td, ignore_errors=True)
        self._temp_dirs.clear()
        self.file_to_bids.clear()
        self.tombstones.clear()
        self._lex_overlay.clear()
        self._lex_mounts.clear()
        self._image_mounts.clear()
        self._mount_namespaces.clear()
        self._ns_to_bids.clear()
        self._layer_stack.clear()
        self._file_stats.clear()
        self._sym_graph.clear()
        self._last_graph_meta.clear()
        if self._cpu_dense is not None:
            self._cpu_dense.clear()
        self._overlay = None
        self.n_base_blocks = 0
        self.next_bid = 0
        self._base_files_count = 0
        self.secrets_blocked_files = 0
        self.secrets_blocked_chunks = 0
        self.ast_parsed_files = 0
        self.loaded_from_mmap = False
        self.cold_reload_ms = 0.0
        self.reencoded_files = 0
        self.reused_blob_files = 0

    def warmup(self) -> dict:
        with self._wlock:
            if not self._is_cpu_mode:
                self._ensure_kv_runtime()
            elif self._embedder is not None:
                self._embedder.ensure_loaded()
                if not self._embedder.is_hash_test:
                    self._embedder.encode_texts(["kvhawk warmup"], is_query=True)
                if self._cpu_dense is not None:
                    seen_specs = {(self._embedder.model_id, int(self._embedder.max_tokens))}
                    for m in self._cpu_dense._mounts.values():
                        sp = (str(m.get("model_id", "")), int(m.get("max_tokens", 128)))
                        if sp[0] and sp not in seen_specs:
                            seen_specs.add(sp)
                            me = self._cpu_dense._get_embedder_for_spec(sp[0], sp[1])
                            me.ensure_loaded()
                            if not me.is_hash_test:
                                me.encode_texts(["kvhawk warmup"], is_query=True)
            if self._reranker is not None and self._reranker.is_available:
                self._reranker.ensure_loaded()
            self._ensure_sym_graph_ready(need_in_edges=True)
            self._sym_graph._ensure_suffix_index()
            return self.stats()

    def _scan_and_prepare_file(
        self,
        rel_path: str,
        raw_bytes: bytes,
        full_rel: str,
    ) -> tuple[str, list[dict[str, Any]], np.ndarray | None, np.ndarray | None, bool, bool]:
        """Prepare AST-chunked/sanitized spans + optional cached INT8 vectors via file_sha256 ContentBlobCache."""
        file_sha = sha256_bytes(raw_bytes)
        model_id, v_dim, q_dtype, max_tok = self._dense_header_spec()
        chunker_ver = self._chunker_version()

        if self._blob_cache is not None:
            cached = self._blob_cache.get(
                file_sha, model_id, v_dim, q_dtype, max_tok, chunker_version=chunker_ver,
            )
            if cached is not None:
                chunks = []
                any_ast = False
                for ch in cached["chunks"]:
                    sym = str(ch.get("symbol_name", ""))
                    scope = str(ch.get("enclosing_scope", ""))
                    kind = str(ch.get("ast_kind", ""))
                    if kind or ch.get("imports"):
                        any_ast = True
                    hdr = format_chunk_header(
                        full_rel, int(ch["line_start"]), int(ch["line_end"]),
                        symbol_name=sym, enclosing_scope=scope, ast_kind=kind,
                    )
                    btxt = hdr + ch["text_body"]
                    toks = list(ch["token_ids"]) if full_rel == rel_path else self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                    chunks.append({**ch, "text": btxt, "token_ids": toks})
                if any_ast:
                    self.ast_parsed_files += 1
                return file_sha, chunks, cached["dense_i8"], cached["dense_sc"], True, True

        txt = raw_bytes.decode("utf-8", errors="replace")
        if self.ast_chunking:
            ast_chunks, used_ast = chunk_file_ast(
                full_rel, txt, self.tok, self.block_size, fallback_line_chunker=_chunk_file_lines_with_bodies,
            )
            if used_ast:
                self.ast_parsed_files += 1
        else:
            raw_fb = _chunk_file_lines_with_bodies(full_rel, txt, self.tok, self.block_size)
            ast_chunks = [AstChunk(ls, le, btxt, body_txt, btoks) for ls, le, btxt, body_txt, btoks in raw_fb]

        kept_chunks: list[dict[str, Any]] = []
        saw_secret = False
        for ac in ast_chunks:
            btxt = ac.text
            body_txt = ac.text_body
            btoks = ac.token_ids
            if self._secret_scanner is not None:
                ok, clean_txt, kinds = self._secret_scanner.scan_chunk(btxt, policy=self.secret_policy)
                if kinds:
                    saw_secret = True
                    self.secrets_blocked_chunks += 1
                if not ok:
                    continue
                if kinds and self.secret_policy == "redact":
                    btxt = clean_txt
                    _, body_clean, _ = self._secret_scanner.scan_chunk(body_txt, policy="redact")
                    body_txt = body_clean
                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
            kept_chunks.append({
                "line_start": int(ac.line_start),
                "line_end": int(ac.line_end),
                "text": btxt,
                "text_body": body_txt,
                "token_ids": list(btoks),
                "symbol_name": ac.symbol_name,
                "enclosing_scope": ac.enclosing_scope,
                "ast_kind": ac.ast_kind,
                "defined_symbols": list(ac.defined_symbols),
                "imports": list(ac.imports),
                "references": list(ac.references),
                "inherits": list(getattr(ac, "inherits", ())),
                "edge_ids": [],
            })
        return file_sha, kept_chunks, None, None, False, (not saw_secret)

    def _encode_and_ingest_cpu(
        self,
        file_entries: list[tuple[str, str, bytes, dict[str, Any] | None]],
        start_bid: int,
        source_tag: str,
        namespace: str,
        max_blocks: int | None = None,
        stream_flush_chunks: int = 2048,
    ) -> tuple[list[BlockMeta], list[np.ndarray], list[np.ndarray], dict[str, dict[str, Any]], int, int]:
        """Process files with ContentBlobCache lookup + bounded-memory streaming ONNX INT8 encode."""
        blocks_out: list[BlockMeta] = []
        dense_batches_i8: list[tuple[int, np.ndarray]] = []
        dense_batches_sc: list[tuple[int, np.ndarray]] = []
        file_stats: dict[str, dict[str, Any]] = {}

        miss_records: list[tuple[str, str, list[dict[str, Any]], bool, int]] = []
        miss_texts: list[str] = []
        graph_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
        reused_blobs = 0
        encoded_files = 0
        cur_bid = int(start_bid)
        model_id, v_dim, q_dtype, max_tok = self._dense_header_spec()
        chunker_ver = self._chunker_version()

        def _flush_misses() -> None:
            nonlocal model_id, v_dim, q_dtype, max_tok
            if self._embedder is None or not miss_texts:
                miss_records.clear()
                miss_texts.clear()
                return
            all_i8, all_sc = self._embedder.encode_int8(miss_texts, is_query=False)
            model_id, v_dim, q_dtype, max_tok = self._dense_header_spec()
            cursor = 0
            for f_sha, _f_rel, f_chunks, f_cacheable, s_off in miss_records:
                n_c = len(f_chunks)
                sub_i8 = all_i8[cursor : cursor + n_c]
                sub_sc = all_sc[cursor : cursor + n_c]
                cursor += n_c
                dense_batches_i8.append((s_off, sub_i8))
                dense_batches_sc.append((s_off, sub_sc))
                if self._blob_cache is not None and f_cacheable:
                    blob_chunks = [{k: v for k, v in ch.items() if k != "text"} for ch in f_chunks]
                    self._blob_cache.put(
                        f_sha, model_id, v_dim, q_dtype, max_tok, blob_chunks, sub_i8, sub_sc,
                        chunker_version=chunker_ver,
                    )
            miss_records.clear()
            miss_texts.clear()

        for entry_i in range(len(file_entries)):
            if max_blocks is not None and len(blocks_out) >= max_blocks:
                break
            rel_path, full_rel, raw_bytes, st_meta = file_entries[entry_i]
            # Release raw file bytes immediately so large repo scans never retain two full repo copies in RAM.
            file_entries[entry_i] = None  # type: ignore[call-overload]
            file_sha, chunks, c_i8, c_sc, hit, cacheable = self._scan_and_prepare_file(rel_path, raw_bytes, full_rel)
            del raw_bytes
            if not chunks:
                continue
            if max_blocks is not None and len(blocks_out) + len(chunks) > max_blocks:
                rem = max_blocks - len(blocks_out)
                if rem <= 0:
                    break
                chunks = chunks[:rem]
                if hit and c_i8 is not None and c_sc is not None:
                    c_i8 = c_i8[:rem]
                    c_sc = c_sc[:rem]
                cacheable = False  # Don't cache truncated partial file in blob cache

            bids_for_file: list[int] = []
            start_off = len(blocks_out)
            for idx, ch in enumerate(chunks):
                bid = cur_bid
                cur_bid += 1
                btoks = list(ch["token_ids"])
                bm = BlockMeta(
                    block_id=bid,
                    rel_path=full_rel,
                    line_start=int(ch["line_start"]),
                    line_end=int(ch["line_end"]),
                    text=ch["text"],
                    token_ids=btoks,
                    tok_set=set() if source_tag == "base" else set(btoks),
                    source=source_tag,
                    namespace=namespace,
                    file_sha256=file_sha,
                    symbol_name=str(ch.get("symbol_name", "")),
                    enclosing_scope=str(ch.get("enclosing_scope", "")),
                    ast_kind=str(ch.get("ast_kind", "")),
                    edge_ids=tuple(int(e) for e in ch.get("edge_ids", [])),
                )
                blocks_out.append(bm)
                bids_for_file.append(bid)
                graph_meta[bid] = (
                    tuple(str(s) for s in ch.get("defined_symbols", ())),
                    tuple(str(s) for s in ch.get("imports", ())),
                    tuple(str(s) for s in ch.get("references", ())),
                    tuple(str(s) for s in ch.get("inherits", ())),
                )

            if self._cpu_dense is not None:
                if hit and c_i8 is not None and c_sc is not None:
                    dense_batches_i8.append((start_off, c_i8))
                    dense_batches_sc.append((start_off, c_sc))
                    reused_blobs += 1
                else:
                    miss_records.append((file_sha, full_rel, chunks, cacheable, start_off))
                    miss_texts.extend(ch["text"] for ch in chunks)
                    encoded_files += 1
                    if len(miss_texts) >= stream_flush_chunks:
                        _flush_misses()
            elif self._blob_cache is not None and not hit and cacheable:
                zero_i8 = np.zeros((len(chunks), 0), dtype=np.int8)
                zero_sc = np.zeros((len(chunks),), dtype=np.float16)
                blob_chunks = [
                    {k: v for k, v in ch.items() if k != "text"}
                    for ch in chunks
                ]
                self._blob_cache.put(
                    file_sha, model_id, v_dim, q_dtype, max_tok, blob_chunks, zero_i8, zero_sc,
                    chunker_version=chunker_ver,
                )

            if st_meta is not None:
                file_stats[full_rel] = {
                    **st_meta,
                    "sha256": file_sha,
                    "bids": bids_for_file,
                    "namespace": namespace,
                }

        _flush_misses()

        i8_ordered: list[np.ndarray] = []
        sc_ordered: list[np.ndarray] = []
        if self._cpu_dense is not None and blocks_out:
            _, v_dim_now, _, _ = self._dense_header_spec()
            full_i8 = np.empty((len(blocks_out), v_dim_now), dtype=np.int8)
            full_sc = np.empty((len(blocks_out),), dtype=np.float16)
            for off, arr in dense_batches_i8:
                full_i8[off : off + arr.shape[0]] = arr
            for off, arr in dense_batches_sc:
                full_sc[off : off + arr.shape[0]] = arr
            i8_ordered.append(full_i8)
            sc_ordered.append(full_sc)

        self._last_graph_meta = graph_meta
        return blocks_out, i8_ordered, sc_ordered, file_stats, reused_blobs, encoded_files

    def save_mmap_cache(self, cache_dir: str | Path | None = None, base_commit_sha: str | None = None) -> Path:
        """Persist current base blocks + dense INT8 + IVF ANN + TLB + binary AST/graph schema to atomic binary mmap."""
        with self._wlock:
            target = Path(cache_dir).resolve() if cache_dir is not None else self._persist_dir
            if target is None:
                raise RuntimeError("No persist cache_dir configured.")
            self._persist_dir = target
            if self._lex_tlb is None:
                raise RuntimeError("No TLB index built to persist.")

            base_blocks = [self.blocks[i] for i in range(self.n_base_blocks) if i in self.blocks]
            dense_i8 = None
            dense_sc = None
            if self._cpu_dense is not None and len(self._cpu_dense.base_bids) == len(base_blocks):
                dense_i8 = np.asarray(self._cpu_dense.base_i8, dtype=np.int8)
                dense_sc = np.asarray(self._cpu_dense.base_sc, dtype=np.float16)

            model_id, v_dim, q_dtype, max_tok = self._dense_header_spec()
            man_meta = {
                "repo_path": str(self.repo_path) if self.repo_path else None,
                "mode": self.mode,
                "model_id": model_id,
                "vector_dim": int(v_dim),
                "quant_dtype": q_dtype,
                "max_tokens": int(max_tok),
                "chunker_version": self._chunker_version(),
                "ast_parsed_files": int(self.ast_parsed_files),
                "n_symbols": int(self._sym_graph.symbol_count),
                "n_graph_edges": int(self._sym_graph.n_edges),
                "block_size": int(self.block_size),
                "base_commit_sha": base_commit_sha if base_commit_sha is not None else self._git_mgr.base_commit_sha,
                "namespace": self.default_namespace,
            }
            with CacheFileLock(target, exclusive=True):
                save_mmap_snapshot(target, base_blocks, dense_i8, dense_sc, self._lex_tlb, self._file_stats, man_meta)
                self._sym_graph.save(target)
                if self._cpu_dense is not None:
                    self._cpu_dense.save_mmap(target)
                else:
                    for ann_fn in _ANN_FILES:
                        (target / ann_fn).unlink(missing_ok=True)
            return target

    def index_files(self, files: dict[str, str], repo_label: str = "<remote>", max_blocks: int = 50000) -> dict:
        if not isinstance(files, dict):
            raise ValueError("index_files requires a mapping of relative paths to text content.")
        stage_dir = Path(tempfile.mkdtemp(prefix="kvhawk_remote_repo_"))
        try:
            _materialize_inline_files(stage_dir, files)
            with self._wlock:
                st = self.index_repo(stage_dir, max_blocks=max_blocks)
                self._temp_dirs.append(stage_dir)
                st["repo_label"] = str(repo_label)
                return st
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    def _try_reload_mmap(self, root: Path, persist_dir: Path) -> bool:
        t0 = time.perf_counter()
        # Backward-compatible auto-detection: if caller did not explicitly pin --dense-model / --dense-max-tokens
        # and an existing valid cache_manifest.json uses a different ONNX model (e.g. legacy 128-tok MiniLM),
        # adopt the manifest's model_id/max_tokens so zero-copy reload works without forcing a full rebuild.
        if (
            self.mode == "hybrid_cpu"
            and self._embedder is not None
            and not self._explicit_dense_model
            and not self._explicit_dense_max_tokens
        ):
            man_p = persist_dir / "cache_manifest.json"
            if man_p.is_file():
                try:
                    raw_man = json.loads(man_p.read_text(encoding="utf-8"))
                    m_mid = raw_man.get("model_id")
                    m_max = raw_man.get("max_tokens")
                    m_mode = raw_man.get("mode")
                    if (
                        m_mode == "hybrid_cpu"
                        and isinstance(m_mid, str)
                        and m_mid
                        and isinstance(m_max, int)
                        and m_max > 0
                        and (m_mid != self.dense_model or int(m_max) != int(self.dense_max_tokens))
                    ):
                        self.dense_model = m_mid
                        self.dense_max_tokens = int(m_max)
                        self._embedder = OnnxInt8Embedder(
                            model_id=self.dense_model,
                            max_tokens=self.dense_max_tokens,
                            use_coreml=self.use_coreml,
                            accelerator=self.accelerator,
                            openvino_device=self.openvino_device,
                        )
                        self._cpu_dense = _CpuDenseIndex(self._embedder, default_namespace=self.default_namespace)
                except Exception:
                    pass
        model_id, v_dim, q_dtype, max_tok = self._dense_header_spec()
        with CacheFileLock(persist_dir, exclusive=False):
            man = validate_manifest(
                persist_dir,
                expected_mode=self.mode,
                expected_model_id=model_id,
                expected_vector_dim=v_dim,
                expected_quant_dtype=q_dtype,
                expected_max_tokens=max_tok,
                expected_chunker_version=self._chunker_version(),
            )
            if man is None:
                return False

            try:
                snap = open_mmap_snapshot(persist_dir, man, BlockMeta)
                tlb = NumpyTokenTLB.load_mmap(
                    persist_dir,
                    n_blocks=snap.n_records,
                    block_size=int(man.get("_block_size", self.block_size)),
                    vocab_size=int(man.get("vocab_size", 262144)),
                    top_rare_per_block=int(man.get("top_rare_per_block", 64)),
                )
            except Exception:
                return False

            self.blocks.attach_mmap(snap)
            self._lex_tlb = tlb
            self._max_idf_fallback = float(max(8.0, math.log((max(1, snap.n_records) + 0.5) / 1.5 + 1.0)))
            self.n_base_blocks = snap.n_records
            self.next_bid = snap.n_records
            self._file_stats = dict(snap.file_stats)
            self._base_files_count = len(self._file_stats)
            self.ast_parsed_files = int(man.get("ast_parsed_files", 0))

            ns_set = self._ns_to_bids.setdefault(self.default_namespace, set())
            for rel, fmeta in self._file_stats.items():
                bids = [int(b) for b in fmeta.get("bids", ())]
                if bids:
                    self.file_to_bids[rel] = bids
                    ns_set.update(bids)
            if not self._file_stats and snap.n_records > 0:
                for bid in range(snap.n_records):
                    bm = snap.get_block(bid)
                    self.file_to_bids.setdefault(bm.rel_path, []).append(bid)
                    self._add_ns_bids(bm.namespace, (bid,))

            if self._cpu_dense is not None and snap.dense_i8 is not None and snap.dense_sc is not None:
                self._cpu_dense.attach_mmap(snap.base_bids, snap.dense_i8, snap.dense_sc, cache_dir=persist_dir)
            self._sym_graph.load_mmap(
                persist_dir,
                snap,
                n_symbols=int(man.get("n_symbols", 0)),
                n_edges=int(man.get("n_graph_edges", 0)),
            )

        base_sha = man.get("base_commit_sha")
        if self.git_layers_enabled and is_git_repo(root) and base_sha:
            self._git_mgr.reset(base_sha=str(base_sha))

        # Reconcile dirty/deleted/added worktree files at O(stat) cost (zero re-encode on clean files)
        self._firewall = IgnoreFirewall(root if root.is_dir() else root.parent, block_secrets=self.secret_firewall_enabled)
        cur_stats, blocked_fn = _iter_repo_stats(root, firewall=self._firewall)
        self.secrets_blocked_files = blocked_fn

        if not (self.git_layers_enabled and is_git_repo(root) and base_sha and base_sha != git_head_sha(root)):
            deleted_rels = [r for r in list(self._file_stats.keys()) if r not in cur_stats]
            dirty_rels = [
                r for r, (_p, sz, mns) in cur_stats.items()
                if r not in self._file_stats
                or int(self._file_stats[r].get("size", -1)) != sz
                or int(self._file_stats[r].get("mtime_ns", -1)) != mns
            ]
            for drel in deleted_rels:
                old_bids = [b for b in self.file_to_bids.get(drel, []) if b not in self.tombstones]
                self._tombstone_bids(old_bids)
                if self._cpu_dense is not None and old_bids:
                    self._cpu_dense.remove_bids(old_bids)
                if old_bids:
                    self._sym_graph.remove_bids(old_bids)
                self.file_to_bids.pop(drel, None)
                self._file_stats.pop(drel, None)
            for mrel in dirty_rels:
                self.patch_file(mrel)

        self.loaded_from_mmap = True
        self.cold_reload_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return True

    def index_repo(self, repo_path: str | Path, max_blocks: int = 50000, *, _keep_watcher: bool = False) -> dict:
        with self._wlock:
            t0 = time.perf_counter()
            root = Path(repo_path).resolve()
            if not root.exists():
                raise FileNotFoundError(f"Repository path not found: {root}")
            keep_existing_watcher = bool(
                _keep_watcher
                and self._watcher is not None
                and self._watcher.active
                and self.repo_path is not None
                and self.repo_path == root
            )
            self._reset_store(stop_watcher_flag=not keep_existing_watcher)
            self.repo_path = root

            if self.persist_enabled:
                self._persist_dir = self._explicit_cache_dir or (root / ".kvhawk")
                self._persist_dir.mkdir(parents=True, exist_ok=True)
                self._blob_cache = ContentBlobCache(self._persist_dir / "blobs")
            else:
                self._persist_dir = None
                self._blob_cache = ContentBlobCache(self._shard_root / "blobs")

            self._firewall = IgnoreFirewall(root if root.is_dir() else root.parent, block_secrets=self.secret_firewall_enabled)

            if self.mode in ("gpu", "mock_triton"):
                self._ensure_kv_runtime()

            reloaded = False
            if self._is_cpu_mode and self.persist_enabled and self._persist_dir is not None:
                reloaded = self._try_reload_mmap(root, self._persist_dir)

            if not reloaded:
                if self._is_cpu_mode:
                    stats_map, blocked_fn = _iter_repo_stats(root, firewall=self._firewall)
                    self.secrets_blocked_files = blocked_fn
                    entries: list[tuple[str, str, bytes, dict[str, Any] | None]] = []
                    est_blocks = 0
                    for rel in sorted(stats_map.keys()):
                        fp, sz, mns = stats_map[rel]
                        try:
                            with open(fp, "rb") as fh:
                                raw_b = fh.read()
                        except OSError:
                            continue
                        if b"\x00" in raw_b[:4096]:
                            continue
                        entries.append((rel, rel, raw_b, {"size": sz, "mtime_ns": mns}))
                        est_blocks += 1
                        if len(entries) >= max_blocks:
                            break

                    raw_blocks, i8_list, sc_list, fstats, reused_b, enc_f = self._encode_and_ingest_cpu(
                        entries,
                        start_bid=0,
                        source_tag="base",
                        namespace=self.default_namespace,
                        max_blocks=max_blocks,
                    )
                    if len(raw_blocks) > max_blocks:
                        raw_blocks = raw_blocks[:max_blocks]
                        if i8_list:
                            i8_list = [i8_list[0][:max_blocks]]
                            sc_list = [sc_list[0][:max_blocks]]

                    for bm in raw_blocks:
                        self.blocks[bm.block_id] = bm
                        self.file_to_bids.setdefault(bm.rel_path, []).append(bm.block_id)
                        self._add_ns_bids(bm.namespace, (bm.block_id,))

                    self.n_base_blocks = len(raw_blocks)
                    self.next_bid = self.n_base_blocks
                    self._base_files_count = len(fstats)
                    self._file_stats = fstats
                    self.reused_blob_files = reused_b
                    self.reencoded_files = enc_f

                    n_rows = max(1, self.n_base_blocks)
                    arr = np.zeros((n_rows, self.block_size), dtype=np.uint32)
                    for i, bm in enumerate(raw_blocks):
                        t_slice = bm.token_ids[: self.block_size]
                        if t_slice:
                            arr[i, : len(t_slice)] = np.asarray(t_slice, dtype=np.uint32)
                    self._lex_tlb = NumpyTokenTLB(arr, vocab_size=262144, top_rare_per_block=64)
                    self._max_idf_fallback = float(max(8.0, math.log((n_rows + 0.5) / 1.5 + 1.0)))

                    if self._cpu_dense is not None and i8_list:
                        self._cpu_dense.add_vectors(
                            [bm.block_id for bm in raw_blocks],
                            i8_list[0],
                            sc_list[0],
                            is_base=True,
                        )

                    self._sym_graph.build_base(raw_blocks, self._last_graph_meta)
                    base_sha = git_head_sha(root) if (self.git_layers_enabled and is_git_repo(root)) else None
                    self._git_mgr.reset(base_sha=base_sha)
                    if self.persist_enabled and self._persist_dir is not None:
                        self.save_mmap_cache(self._persist_dir, base_commit_sha=base_sha)
                else:
                    raw_blocks_gpu: list[BlockMeta] = []
                    gpu_graph_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
                    for fp, rel in _iter_repo_files(root, firewall=self._firewall):
                        try:
                            raw_b = fp.read_bytes()
                        except OSError:
                            continue
                        file_sha = sha256_bytes(raw_b)
                        txt = raw_b.decode("utf-8", errors="replace")
                        if self.ast_chunking:
                            ac_list, used_ast = chunk_file_ast(
                                rel, txt, self.tok, self.block_size, fallback_line_chunker=_chunk_file_lines_with_bodies,
                            )
                            if used_ast:
                                self.ast_parsed_files += 1
                        else:
                            ac_list = [
                                AstChunk(ls, le, btxt, bbody, btoks)
                                for ls, le, btxt, bbody, btoks in _chunk_file_lines_with_bodies(rel, txt, self.tok, self.block_size)
                            ]
                        for ac in ac_list:
                            btxt = ac.text
                            btoks = ac.token_ids
                            if self._secret_scanner is not None:
                                ok, btxt, kinds = self._secret_scanner.scan_chunk(btxt, policy=self.secret_policy)
                                if kinds:
                                    self.secrets_blocked_chunks += 1
                                if not ok:
                                    continue
                                if kinds and self.secret_policy == "redact":
                                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                            bid = len(raw_blocks_gpu)
                            bm = BlockMeta(
                                block_id=bid, rel_path=rel, line_start=ac.line_start, line_end=ac.line_end,
                                text=btxt, token_ids=btoks, tok_set=set(btoks),
                                source="base", namespace=self.default_namespace, file_sha256=file_sha,
                                symbol_name=ac.symbol_name, enclosing_scope=ac.enclosing_scope, ast_kind=ac.ast_kind,
                            )
                            raw_blocks_gpu.append(bm)
                            gpu_graph_meta[bid] = (ac.defined_symbols, ac.imports, ac.references)
                            self.blocks[bid] = bm
                            self.file_to_bids.setdefault(rel, []).append(bid)
                            self._add_ns_bids(self.default_namespace, (bid,))
                            if len(raw_blocks_gpu) >= max_blocks:
                                break
                        if len(raw_blocks_gpu) >= max_blocks:
                            break
                    self._sym_graph.build_base(raw_blocks_gpu, gpu_graph_meta)
                    self.n_base_blocks = len(raw_blocks_gpu)
                    self.next_bid = self.n_base_blocks
                    self._base_files_count = len(self.file_to_bids)
                    self._build_kv_index(raw_blocks_gpu)

            if self.git_layers_enabled and is_git_repo(root):
                self._git_mgr.sync_git_state(self, allow_background_compact=False)

            if self.watch_enabled and root.is_dir():
                self.start_watcher()

            el_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            st = self.stats()
            st["index_ms"] = el_ms
            return st

    def _build_kv_index(self, raw_blocks: list[BlockMeta]):
        import torch

        import hawk1b_engine as H1B
        import stage2_nope_kv_router as S2
        import stage25_flat_nvme_kv as S25

        dev = torch.device(self.device_str)
        model = self._model
        assert model is not None and self._cache is not None and self._router is not None

        self._store = S25.FlatNVMeKVShardStore(self._shard_root, self._cache.codecs, k_archive_bits=3)

        hdr_body = "Answer concisely using the code archive below.\n--- ARCHIVE ---\n"
        if hasattr(self.tok, "apply_chat_template"):
            try:
                close_txt = self.tok.apply_chat_template(
                    [{"role": "user", "content": "Q_HERE"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                close_txt = self.tok.apply_chat_template(
                    [{"role": "user", "content": "Q_HERE"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            c_pre, self._c_post = close_txt.split("Q_HERE", 1)
            hdr_txt = f"{c_pre}{hdr_body}"
        else:
            hdr_txt = hdr_body
            self._c_post = "\nAnswer:\n"
        hdr_ids = self.tok.encode(hdr_txt, add_special_tokens=False)[: max(4, self.block_size - 4)]
        if not hdr_ids or hdr_ids[0] != self._bos_id:
            hdr_ids = [self._bos_id] + hdr_ids
        self._hdr_ids = hdr_ids
        h_tens = torch.tensor([hdr_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            hf = S2.extract_batched_l14_features(model, h_tens, torch.ones_like(h_tens), self._nope_mask, return_kv=True)
        self._store.archive_single(-1, hf["kv_global_pre"], row_idx=0, valid_len=len(hdr_ids), start_idx=0)

        N = len(raw_blocks)
        pad_id = int(getattr(self.tok, "pad_token_id", 0) or 0)
        bs = 16 if dev.type == "cuda" else 8
        d_vecs_list: list[torch.Tensor] = []
        tok_arr = np.zeros((max(1, N), self.block_size), dtype=np.uint32)

        with torch.no_grad():
            for s0 in range(0, N, bs):
                e0 = min(N, s0 + bs)
                chunk = raw_blocks[s0:e0]
                seqs = [[self._bos_id] + bm.token_ids[: self.block_size] for bm in chunk]
                lens = [len(sq) for sq in seqs]
                s_max = max(lens)
                b_ids = torch.full((len(chunk), s_max), pad_id, dtype=torch.long, device=dev)
                b_mask = torch.zeros((len(chunk), s_max), dtype=torch.long, device=dev)
                for r_i, (bm, sq, lx) in enumerate(zip(chunk, seqs, lens)):
                    b_ids[r_i, :lx] = torch.tensor(sq, dtype=torch.long, device=dev)
                    b_mask[r_i, :lx] = 1
                    tok_arr[bm.block_id, : len(bm.token_ids[: self.block_size])] = np.asarray(
                        bm.token_ids[: self.block_size], dtype=np.uint32
                    )
                feats = S2.extract_batched_l14_features(model, b_ids, b_mask, self._nope_mask, return_kv=True)
                dv = self._router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
                d_vecs_list.append(dv)
                self._store.archive_batch(
                    [bm.block_id for bm in chunk], feats["kv_global_pre"], lens,
                    start_indices=[1 if l > 1 else 0 for l in lens],
                )

        if d_vecs_list:
            d_vecs = torch.cat(d_vecs_list, dim=0)
        else:
            d_vecs = torch.zeros((1, self._router.n_doc_slots, self._router.embed_dim), device=dev)
        d_u8 = S2.quantize_router_1bit(d_vecs, self._rot_emb)
        d_i8, d_sc = S2.quantize_router_int8(d_vecs)
        d_means = self._rot_emb.forward(d_vecs).mean(dim=1).to(torch.float16)
        if N > 32768:
            n_lists = min(64, max(1, N // 4))
            ivf = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(d_u8, d_means, n_lists=n_lists, n_iters=4, sample_n=N)
            n_probe = min(16, n_lists)
        else:
            ivf = None
            n_probe = 1
        tlb = H1B.NativeGemmaTokenTLB(tok_arr, vocab_size=int(getattr(self.tok, "vocab_size", 262144)), top_rare_per_block=64)
        cascade = S25.TwoStageCascadeRouter(d_u8, d_i8, d_sc, self._rot_emb, bm25_tlb=tlb, ivf_index=ivf, n_probe=n_probe)
        self._overlay = S25.DynamicKVRepoOverlay(cascade, self._store, next_block_id=max(N, 1))
        if N == 0:
            self._overlay.tombstone([0])

    def _ensure_sym_graph_ready(self, need_in_edges: bool = False) -> None:
        if (
            self._sym_graph._lazy_bin_path is not None
            or self._sym_graph._lazy_json_path is not None
            or bool(self._sym_graph._pending_mounts)
            or (
                need_in_edges
                and not self._sym_graph._in_edges_hydrated_from_snap
                and self._sym_graph._snap is not None
            )
        ):
            with self._sym_init_lock:
                self._sym_graph._ensure_loaded()
                if need_in_edges:
                    self._sym_graph._ensure_in_edges()

    def _get_bid_meta(self, bid: int) -> tuple[str, str, str, str, str] | None:
        meta = self._sym_graph.get_bid_meta(bid)
        if meta is not None:
            return meta
        entry = self.blocks._find_mount_for_bid(int(bid))
        if entry is not None:
            raw = entry.snap.get_block_meta_tuple(int(bid) - entry.start_bid)
            if raw is not None:
                return (raw[0], entry.namespace or raw[1], raw[2], raw[3], raw[4])
        return None

    def _hit_dict(self, rank: int, bid: int, score: float) -> dict:
        bm = self.blocks[int(bid)]
        edges = list(bm.edge_ids) if bm.edge_ids else list(self._sym_graph.get_out_edges(int(bid)))
        return {
            "rank": rank,
            "block_id": int(bid),
            "rel_path": bm.rel_path,
            "line_start": bm.line_start,
            "line_end": bm.line_end,
            "score": round(float(score), 4),
            "source": bm.source,
            "namespace": bm.namespace,
            "symbol_name": bm.symbol_name,
            "enclosing_scope": bm.enclosing_scope,
            "ast_kind": bm.ast_kind,
            "edge_ids": edges,
            "text": bm.text,
        }

    def _merge_graph_expansion(
        self,
        seed_scored: list[tuple[float, int]],
        tk: int,
        allowed_bids: set[int] | None,
        expand_graph: bool,
        *,
        score_map: dict[int, float] | None = None,
        is_nl_query: bool = False,
    ) -> tuple[list[tuple[float, int]], list[str]]:
        if not expand_graph or not seed_scored:
            return seed_scored[:tk], []
        self._ensure_sym_graph_ready(need_in_edges=True)
        doc_exts = (".md", ".rst", ".txt")
        skip_graph_kinds = self._sym_graph._NON_CODE_AST_KINDS

        def _is_eligible_code_bid(bid: int, *, require_meta: bool = False) -> bool:
            meta = self._get_bid_meta(bid)
            if meta is None:
                return not require_meta
            rel_l = str(meta[0]).lower()
            if rel_l.endswith(doc_exts) or meta[4] in skip_graph_kinds or meta[2] == "annotations":
                return False
            if require_meta and is_nl_query and meta[4] == "assignment":
                return False
            return True

        raw_seeds = [bid for _, bid in seed_scored[: max(1, min(4, tk))]]
        seed_bids = [bid for bid in raw_seeds if _is_eligible_code_bid(bid, require_meta=False)]
        if not seed_bids:
            return seed_scored[:tk], []
        reserve_extra = max(1, min(len(seed_bids) * 2, max(1, tk // 3)))
        raw_disc_bids, dep_ptrs = self._sym_graph.expand_bids(
            seed_bids,
            tombstones=self.tombstones,
            allowed_bids=allowed_bids,
            depth=1,
            max_extra=max(reserve_extra * 3, 6),
        )
        disc_candidates = [nb for nb in raw_disc_bids if _is_eligible_code_bid(nb, require_meta=True)]
        if is_nl_query and score_map is not None:
            disc_candidates.sort(
                key=lambda nb: (1 if score_map.get(nb, 0.0) > 0.0 else 0, score_map.get(nb, 0.0)),
                reverse=True,
            )
        disc_bids = disc_candidates[:reserve_extra]
        if not disc_bids:
            return seed_scored[:tk], dep_ptrs
        base_keep = max(1, tk - min(len(disc_bids), reserve_extra))
        out = list(seed_scored[:base_keep])
        seen = {bid for _, bid in out}
        min_sc = out[-1][0] if out else 0.0
        step = max(1e-4, abs(min_sc) * 0.05) if min_sc > 0 else 0.01
        for i, nb in enumerate(disc_bids):
            if nb in seen or nb in self.tombstones or nb not in self.blocks:
                continue
            seen.add(nb)
            out.append((max(0.0, min_sc - step * (i + 1)), nb))
            if len(out) >= tk:
                break
        if len(out) < tk:
            for sc, bid in seed_scored[base_keep:]:
                if bid not in seen:
                    seen.add(bid)
                    out.append((sc, bid))
                    if len(out) >= tk:
                        break
        return out[:tk], dep_ptrs

    def _bid_passes_query_filters(
        self,
        bid: int,
        path_glob: str | None,
        exclude_glob: str | None,
        include_tests: bool | None,
        ast_kinds: set[str] | None,
    ) -> bool:
        if path_glob is None and exclude_glob is None and include_tests is not False and ast_kinds is None:
            return True
        meta = self._get_bid_meta(bid)
        if meta is not None:
            rel_p, _ns, sym_n, _sc, kind_v = meta
        elif bid in self.blocks:
            bm = self.blocks[bid]
            rel_p, sym_n, kind_v = bm.rel_path, bm.symbol_name, bm.ast_kind
        else:
            return False
        if path_glob is not None and not _match_glob_pattern(rel_p, path_glob):
            return False
        if exclude_glob is not None and _match_glob_pattern(rel_p, exclude_glob):
            return False
        if include_tests is False and _is_test_block(rel_p, sym_n):
            return False
        if ast_kinds is not None and (kind_v or "").lower() not in ast_kinds:
            return False
        return True

    def _rerank_stage2_cpu(
        self,
        query: str,
        scored_bids: list[tuple[float, int]],
        is_nl: bool,
        strong_sym_bids: set[int],
        demote_tests: bool,
        wants_docs: bool,
    ) -> tuple[list[tuple[float, int]], float, bool]:
        if self._reranker is None or not self._reranker.is_available or len(scored_bids) <= 1:
            return scored_bids, 0.0, False
        top_n = min(len(scored_bids), self._reranker_top_n)
        head = scored_bids[:top_n]
        tail = scored_bids[top_n:]
        passages: list[str] = []
        for _sc, bid in head:
            if bid in self.blocks:
                bm = self.blocks[bid]
                hdr = f"{bm.rel_path} {bm.symbol_name} {bm.ast_kind}\n"
                passages.append(hdr + bm.text[:900])
            else:
                passages.append("")
        tr0 = time.perf_counter()
        ce_raw = self._reranker.score_pairs(query, passages, batch_size=top_n)
        rr_ms = round((time.perf_counter() - tr0) * 1000.0, 3)
        if ce_raw is None or len(ce_raw) != len(head):
            return scored_bids, rr_ms, False
        ce_probs = 1.0 / (1.0 + np.exp(-np.clip(ce_raw.astype(np.float64), -12.0, 12.0)))
        s_vals = [float(sc) for sc, _ in head]
        s_hi = max(s_vals) if s_vals else 1.0
        s_lo = min(s_vals) if s_vals else 0.0
        s_span = max(1e-6, s_hi - s_lo)
        w_ce = 0.65 if is_nl else 0.35
        w_a = 1.0 - w_ce
        blended: list[tuple[float, int]] = []
        for idx, (sc_a, bid) in enumerate(head):
            norm_a = (float(sc_a) - s_lo) / s_span if s_span > 1e-6 else 1.0
            prob_ce = float(ce_probs[idx])
            val = w_a * norm_a + w_ce * prob_ce
            if bid in strong_sym_bids:
                val += 0.25
            meta = self._get_bid_meta(bid)
            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
            sym_n = meta[2] if meta is not None else ""
            if demote_tests and rel_p and _is_test_block(rel_p, sym_n):
                val *= 0.72
            if is_nl and not wants_docs and rel_p and rel_p.lower().endswith(_DOC_OR_DATA_EXTS):
                val *= 0.80
            blended.append((val, bid))
        blended.sort(key=lambda x: (-x[0], x[1]))
        # Keep tail ranked strictly below reranked head
        min_head = blended[-1][0] if blended else 0.0
        tail_scaled = [(min_head - 1e-4 - i * 1e-6, bid) for i, (_sc, bid) in enumerate(tail)]
        return blended + tail_scaled, rr_ms, True

    def locate(
        self,
        query: str,
        top_k: int = 8,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = False,
        path_glob: str | None = None,
        exclude_glob: str | None = None,
        include_tests: bool | None = None,
        ast_kind: str | list[str] | None = None,
        rerank: bool | None = None,
    ) -> dict:
        with self._rlock:
            t_req0 = time.perf_counter()
            if len(self.blocks) == 0:
                return {
                    "query": query,
                    "mode": self.mode,
                    "search_ms": 0.0,
                    "rerank_ms": 0.0,
                    "reranked": False,
                    "server_total_ms": 0.0,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "hits": [],
                    "graph_dependencies": [],
                    "tombstoned_skipped": len(self.tombstones),
                }

            tk = max(1, int(top_k))
            ast_kinds = _normalize_ast_kind_filter(ast_kind)
            has_filters = (
                path_glob is not None
                or exclude_glob is not None
                or include_tests is False
                or ast_kinds is not None
            )
            demote_tests = (include_tests is None) and (not _query_asks_for_tests(query))
            req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
            self._ensure_sym_graph_ready(need_in_edges=expand_graph)
            sym_raw = self._sym_graph.find_symbol(
                query,
                self.tombstones,
                allowed_bids=allowed_bids,
                top_k=min(16 if has_filters else 8, max(8, tk * 2)),
                namespaces=req_ns,
            )
            if has_filters and sym_raw:
                sym_raw = [
                    (b, sc, sy) for b, sc, sy in sym_raw
                    if self._bid_passes_query_filters(b, path_glob, exclude_glob, include_tests, ast_kinds)
                ]
            is_nl, wants_docs, lex_query, sym_matches = _classify_search_query(query, sym_raw)
            strong_sym_bids = {b for b, w in sym_matches if w >= 8.5}

            if self._is_cpu_mode:
                t0 = time.perf_counter()
                q_ids = self.tok.encode(lex_query, add_special_tokens=False)
                q_set = set(int(x) for x in q_ids)
                candidates: list[tuple[float, int]] = []
                allow_default_base = (req_ns is None) or (self.default_namespace in req_ns)
                pool_mult = 24 if has_filters else 8
                stage_pool = max(128 if has_filters else 64, tk * pool_mult)

                if self._lex_tlb is not None and self.n_base_blocks > 0 and allow_default_base:
                    scores, _ = self._lex_tlb.score_query_ids(q_ids)
                    for tb in self.tombstones:
                        if 0 <= tb < self.n_base_blocks:
                            scores[tb] = -1e9
                    if allowed_bids is not None:
                        base_mask = np.zeros((self.n_base_blocks,), dtype=bool)
                        for ab in allowed_bids:
                            if 0 <= ab < self.n_base_blocks:
                                base_mask[ab] = True
                        scores[~base_mask] = -1e9
                    pool_k = min(stage_pool if (self.mode == "hybrid_cpu" or has_filters or demote_tests) else tk, self.n_base_blocks)
                    idx_b = np.argpartition(scores, -pool_k)[-pool_k:]
                    for bi in idx_b:
                        if scores[bi] > -1e8:
                            candidates.append((float(scores[bi]), int(bi)))

                if len(self._mount_tlbs) > 0:
                    mount_pool_k = stage_pool if (self.mode == "hybrid_cpu" or has_filters or demote_tests) else tk
                    for m_bid, m_sc in self._mount_tlbs.score(
                        q_ids,
                        tombstones=self.tombstones,
                        allowed_bids=(None if req_ns is not None else allowed_bids),
                        namespaces=req_ns,
                        top_k=mount_pool_k,
                    ):
                        candidates.append((float(m_sc), int(m_bid)))

                if self._lex_overlay:
                    q_idfs = []
                    for tid in q_set:
                        if (
                            self._lex_tlb is not None
                            and 0 <= tid < self._lex_tlb.vocab_size
                            and self._lex_tlb.offsets[tid + 1] > self._lex_tlb.offsets[tid]
                        ):
                            q_idfs.append((tid, float(self._lex_tlb.idf[tid])))
                        else:
                            q_idfs.append((tid, self._max_idf_fallback))
                    for bid, bm in self._lex_overlay.items():
                        if bid in self.tombstones:
                            continue
                        if req_ns is not None and bm.namespace not in req_ns:
                            continue
                        sc = sum(idf_v for tid, idf_v in q_idfs if tid in bm.tok_set)
                        candidates.append((float(sc), int(bid)))

                candidates.sort(key=lambda x: x[0], reverse=True)
                use_neural_nl = False
                score_map_for_exp: dict[int, float] | None = None
                if self.mode == "hybrid_cpu" and self._cpu_dense is not None:
                    pool_n = stage_pool
                    lex_pos = [(sc, bid) for sc, bid in candidates if sc > 0.0][:pool_n]
                    dense_ranked = self._cpu_dense.score(
                        query, self.tombstones, top_k=pool_n, allowed_bids=allowed_bids, namespaces=req_ns,
                    )
                    rrf_scores: dict[int, float] = {}
                    use_neural_nl = bool(
                        is_nl
                        and (self._embedder is not None)
                        and (not getattr(self._embedder, "is_hash_test", False))
                    )
                    if use_neural_nl:
                        w_lex, w_den, k_rrf = 0.45, 1.35, 15.0
                        d_top = max(float(dense_ranked[0][0]), 1e-4) if dense_ranked else 1.0
                        d_floor = float(dense_ranked[-1][0]) if dense_ranked else 0.0
                        d_span = max(0.05, d_top - d_floor)
                        for r_i, (_, bid) in enumerate(lex_pos):
                            rrf_scores[bid] = rrf_scores.get(bid, 0.0) + w_lex / (k_rrf + float(r_i))
                        for r_i, (d_sc, bid) in enumerate(dense_ranked):
                            norm_d = max(0.0, (float(d_sc) - d_floor) / d_span)
                            rrf_scores[bid] = rrf_scores.get(bid, 0.0) + w_den / (k_rrf + float(r_i)) + 0.035 * norm_d
                        if not wants_docs:
                            for bid in list(rrf_scores.keys()):
                                meta = self._get_bid_meta(bid)
                                rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                                if rel_p and rel_p.lower().endswith(_DOC_OR_DATA_EXTS):
                                    rrf_scores[bid] *= 0.80
                    else:
                        top_lex = lex_pos[0][0] if lex_pos else 0.0
                        w_lex = 1.0 if top_lex >= 8.0 else 0.35
                        for r_i, (_, bid) in enumerate(lex_pos):
                            rrf_scores[bid] = rrf_scores.get(bid, 0.0) + w_lex / (60.0 + float(r_i))
                        for r_i, (d_sc, bid) in enumerate(dense_ranked):
                            rrf_scores[bid] = rrf_scores.get(bid, 0.0) + 1.0 / (60.0 + float(r_i)) + 1e-5 * float(d_sc)
                        for bid, sym_w in sym_matches:
                            rrf_scores[bid] = rrf_scores.get(bid, 0.0) + (0.025 if sym_w >= 8.5 else 0.015)
                    if demote_tests:
                        for bid in list(rrf_scores.keys()):
                            meta = self._get_bid_meta(bid)
                            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                            sym_n = meta[2] if meta is not None else ""
                            if rel_p and _is_test_block(rel_p, sym_n):
                                rrf_scores[bid] *= 0.72
                    fused = sorted(
                        ((sc, bid) for bid, sc in rrf_scores.items() if bid not in self.tombstones),
                        reverse=True,
                    )
                    top_seeds = fused
                    score_map_for_exp = rrf_scores
                else:
                    top_seeds = candidates
                    if sym_matches:
                        cand_map = {bid: sc for sc, bid in candidates}
                        for bid, sym_w in sym_matches:
                            cand_map[bid] = max(cand_map.get(bid, 0.0), float(sym_w) * 1.5)
                        top_seeds = sorted(((sc, bid) for bid, sc in cand_map.items()), reverse=True)
                    if demote_tests:
                        demoted: list[tuple[float, int]] = []
                        for sc, bid in top_seeds:
                            meta = self._get_bid_meta(bid)
                            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                            sym_n = meta[2] if meta is not None else ""
                            if rel_p and _is_test_block(rel_p, sym_n):
                                sc *= 0.72
                            demoted.append((sc, bid))
                        demoted.sort(key=lambda x: x[0], reverse=True)
                        top_seeds = demoted

                if has_filters:
                    top_seeds = [
                        (sc, bid) for sc, bid in top_seeds
                        if self._bid_passes_query_filters(bid, path_glob, exclude_glob, include_tests, ast_kinds)
                    ]

                rerank_ms = 0.0
                did_rerank = False
                skip_exact_fastpath = (
                    rerank is None
                    and not is_nl
                    and bool(strong_sym_bids)
                    and not getattr(self._reranker, "is_hash_test", False)
                )
                if rerank is not False and not skip_exact_fastpath and self._reranker is not None and self._reranker.is_available and top_seeds:
                    top_seeds, rerank_ms, did_rerank = self._rerank_stage2_cpu(
                        query,
                        top_seeds,
                        is_nl=is_nl,
                        strong_sym_bids=strong_sym_bids,
                        demote_tests=demote_tests,
                        wants_docs=wants_docs,
                    )
                    if did_rerank:
                        score_map_for_exp = {bid: sc for sc, bid in top_seeds}

                eff_allowed = allowed_bids
                if has_filters:
                    # Keep graph expansion strictly respecting query filters too
                    top, dep_ptrs = self._merge_graph_expansion(
                        top_seeds, tk * 2, eff_allowed, expand_graph,
                        score_map=score_map_for_exp, is_nl_query=use_neural_nl,
                    )
                    top = [
                        (sc, bid) for sc, bid in top
                        if self._bid_passes_query_filters(bid, path_glob, exclude_glob, include_tests, ast_kinds)
                    ][:tk]
                else:
                    top, dep_ptrs = self._merge_graph_expansion(
                        top_seeds, tk, eff_allowed, expand_graph,
                        score_map=score_map_for_exp, is_nl_query=use_neural_nl,
                    )
                search_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                hits = [self._hit_dict(i + 1, bid, sc) for i, (sc, bid) in enumerate(top)]
                srv_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                return {
                    "query": query,
                    "mode": self.mode,
                    "search_ms": search_ms,
                    "rerank_ms": rerank_ms,
                    "reranked": did_rerank,
                    "server_total_ms": srv_ms,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "tombstoned_skipped": len(self.tombstones),
                    "graph_dependencies": dep_ptrs,
                    "hits": hits,
                }

            import torch
            import stage2_nope_kv_router as S2

            assert self._overlay is not None
            dev = torch.device(self.device_str)
            q_toks = self.tok.encode(query, add_special_tokens=False)[:63]
            q_ids = torch.tensor([[self._bos_id] + q_toks], dtype=torch.long, device=dev)
            with torch.no_grad():
                qf = S2.extract_batched_l14_features(self._model, q_ids, torch.ones_like(q_ids), self._nope_mask, return_kv=False)
                qv = self._router.encode_query(qf["h_mid"], qf["k_nope"], qf["valid_mask"])[0]
            fetch_k = tk if (allowed_bids is None and not has_filters) else max(64, tk * 8)
            bids, st = self._overlay.search(qv, q_tok_ids=q_toks, k_coarse=max(512, fetch_k * 16), top_k=fetch_k, use_rrf=True)
            valid_bids = [
                b for b in bids
                if b in self.blocks
                and b not in self.tombstones
                and (allowed_bids is None or b in allowed_bids)
                and (not has_filters or self._bid_passes_query_filters(b, path_glob, exclude_glob, include_tests, ast_kinds))
            ]
            if sym_matches:
                boosted = [b for b, sw in sym_matches if sw >= 8.5 and b in self.blocks]
                for b in boosted:
                    if b in valid_bids:
                        valid_bids.remove(b)
                valid_bids = boosted + valid_bids
            seed_scored = [(1.0 / (1.0 + i), bid) for i, bid in enumerate(valid_bids)]
            top_gpu, dep_ptrs = self._merge_graph_expansion(seed_scored, tk, allowed_bids, expand_graph)
            hits = [self._hit_dict(i + 1, bid, sc) for i, (sc, bid) in enumerate(top_gpu)]
            return {
                "query": query,
                "mode": self.mode,
                "search_ms": st["total_ms"],
                "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                "gpu_ttft_ms": 0.0,
                "gpu_decode_ms": 0.0,
                "tombstoned_skipped": len(self.tombstones),
                "graph_dependencies": dep_ptrs,
                "hits": hits,
            }

    def brief(
        self,
        query: str,
        page_blocks: int = 8,
        max_new_tokens: int = 128,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = False,
    ) -> dict:
        lock_cm = self._rlock if self._is_cpu_mode else self._wlock
        with lock_cm:
            t_req0 = time.perf_counter()
            loc = self.locate(
                query, top_k=page_blocks, namespace=namespace, namespaces=namespaces, expand_graph=expand_graph,
            )
            hits = loc["hits"]
            if self._is_cpu_mode or not hits:
                pkt = _format_context_packet(query, hits)
                return {
                    "query": query,
                    "mode": self.mode,
                    "synthesis_mode": "verbatim_extract_cpu",
                    "search_ms": loc["search_ms"],
                    "disk_read_ms": 0.0,
                    "page_in_ms": 0.0,
                    "gen_ms": 0.0,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                    "paged_tokens": sum(len(self.blocks[h["block_id"]].token_ids) for h in hits),
                    "brief": "",
                    "hits": hits,
                    "context_packet": pkt,
                }

            import torch
            import triton_turboquant_attn as TTQ

            assert self._store is not None and self._cache is not None
            dev = torch.device(self.device_str)
            hit_bids = [int(h["block_id"]) for h in hits]
            p_info = self._store.page_in_blocks_to_triton_cache(self._model, [-1] + hit_bids, self._cache)
            q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {query}\nConcise grounded answer:{self._c_post}"
            q_toks = self.tok.encode(q_suf, add_special_tokens=False)
            max_pos = int(getattr(self._model.config.get_text_config(), "max_position_embeddings", 32768))
            avail = max(8, max_pos - int(self._cache.seq_len) - int(max_new_tokens) - 4)
            q_suf_ids = torch.tensor([q_toks[:avail]], dtype=torch.long, device=dev)

            tg0 = time.perf_counter()
            res = TTQ.generate_from_cache_triton(
                self._model, self._cache, q_suf_ids,
                max_new_tokens=max(1, int(max_new_tokens)),
                eos_ids=self._eos_ids,
                chunk_size=512,
                use_bf16_dot=(dev.type == "cuda"),
            )
            gen_ms = round((time.perf_counter() - tg0) * 1000.0, 2)
            disk_read_ms = round(float(p_info["disk_read_ms"]), 3)
            page_in_ms = round(float(p_info["page_in_ms"]), 2)
            q_pref_ms = float(res.get("query_prefill_s", 0.0)) * 1000.0
            first_upper_ms = float(res.get("first_tok_upper_ms", 0.0))
            gpu_ttft_ms = round(float(loc["search_ms"]) + disk_read_ms + page_in_ms + q_pref_ms + first_upper_ms, 2)
            gpu_decode_ms = round(float(res.get("decode_s", 0.0)) * 1000.0, 2)
            brief_txt = self.tok.decode(res["generated_ids"], skip_special_tokens=True).strip()
            pkt = _format_context_packet(query, hits, brief_text=brief_txt)
            return {
                "query": query,
                "mode": self.mode,
                "synthesis_mode": "3bit_pre_rope_triton_kv",
                "search_ms": loc["search_ms"],
                "disk_read_ms": disk_read_ms,
                "page_in_ms": page_in_ms,
                "gen_ms": gen_ms,
                "gpu_ttft_ms": gpu_ttft_ms,
                "gpu_decode_ms": gpu_decode_ms,
                "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                "paged_tokens": int(p_info["paged_tokens"]),
                "brief": brief_txt,
                "hits": hits,
                "context_packet": pkt,
            }

    def select_blocks(
        self,
        query: str,
        candidate_blocks: int = 48,
        max_selected: int = 6,
        max_new_tokens: int = 48,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = True,
        path_glob: str | None = None,
        exclude_glob: str | None = None,
        include_tests: bool | None = None,
        ast_kind: str | list[str] | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """Page candidate windows into 3-bit Pre-RoPE KV memory and run JSON index tournament -> verbatim spans."""
        lock_cm = self._rlock if self._is_cpu_mode else self._wlock
        with lock_cm:
            t_req0 = time.perf_counter()
            cap_tok = 96 if self._selector_adapter_loaded else 48
            max_tok = max(1, min(cap_tok, int(max_new_tokens)))
            max_sel = max(1, int(max_selected))
            cand_k = max(max_sel, int(candidate_blocks))
            loc = self.locate(
                query,
                top_k=cand_k,
                namespace=namespace,
                namespaces=namespaces,
                expand_graph=expand_graph,
                path_glob=path_glob,
                exclude_glob=exclude_glob,
                include_tests=include_tests,
                ast_kind=ast_kind,
            )
            cand_all = loc["hits"]

            if self._is_cpu_mode or not cand_all:
                sel_hits = [
                    self._hit_dict(i + 1, int(h["block_id"]), float(h["score"]))
                    for i, h in enumerate(cand_all[:max_sel])
                ]
                _, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
                if expand_graph and sel_hits:
                    _, graph_deps = self._sym_graph.expand_bids(
                        [int(h["block_id"]) for h in sel_hits],
                        tombstones=self.tombstones,
                        allowed_bids=allowed_bids,
                        depth=1,
                        max_extra=4,
                    )
                    deps_list = graph_deps[:4]
                else:
                    deps_list = []
                pkt = _format_selector_packet(query, sel_hits, len(cand_all), deps=deps_list, max_tokens=max_tokens)
                return {
                    "query": query,
                    "mode": self.mode,
                    "synthesis_mode": "verbatim_select_cpu",
                    "max_new_tokens": max_tok,
                    "candidate_blocks": len(cand_all),
                    "selected_blocks": len(sel_hits),
                    "selector_parsed_bids": [],
                    "dependencies": deps_list,
                    "search_ms": loc["search_ms"],
                    "disk_read_ms": 0.0,
                    "page_in_ms": 0.0,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                    "paged_tokens": sum(len(self.blocks[int(h["block_id"])].token_ids) for h in sel_hits),
                    "hits": sel_hits,
                    "context_packet": pkt,
                }

            import torch
            import triton_turboquant_attn as TTQ
            from .selector_grammar_spec import SelectorJSONGrammar, VocabPrefixIndex

            assert self._store is not None and self._cache is not None
            dev = torch.device(self.device_str)
            if self._selector_vocab_index is None:
                self._selector_vocab_index = VocabPrefixIndex.from_tokenizer(self.tok)
            vidx = self._selector_vocab_index
            cap_vals = list(getattr(self._cache, "cap", {}).values())
            cache_cap = int(min(cap_vals)) if cap_vals else int(getattr(self._cache, "max_seq_len", 512))
            max_pos = int(getattr(self._model.config.get_text_config(), "max_position_embeddings", cache_cap))
            seq_budget = min(cache_cap, max_pos)

            cand_hits = list(cand_all[:cand_k])
            cand_bids = [int(h["block_id"]) for h in cand_hits]
            cand_bid_set = set(cand_bids)
            cand_rel_paths = {h["rel_path"] for h in cand_hits}
            valid_dep_names = cand_rel_paths | {Path(rp).name for rp in cand_rel_paths}

            win_max_blocks = 24 if self._selector_adapter_loaded else 12
            windows: list[list[dict]] = []
            cur_w: list[dict] = []
            cur_tok = len(self._hdr_ids)
            for h in cand_hits:
                blen = len(self.blocks[int(h["block_id"])].token_ids)
                est_tail = (len(cur_w) + 1) * 14 + 180
                if cur_w and (len(cur_w) >= win_max_blocks or cur_tok + blen + est_tail > seq_budget - 16):
                    windows.append(cur_w)
                    cur_w = []
                    cur_tok = len(self._hdr_ids)
                cur_w.append(h)
                cur_tok += blen
            if cur_w:
                windows.append(cur_w)

            rem_tok = max_tok
            total_disk_read_ms = 0.0
            total_page_in_ms = 0.0
            total_q_pref_ms = 0.0
            total_first_upper_ms = 0.0
            total_decode_ms = 0.0
            total_paged_tokens = 0
            total_spec_passes = 0
            total_spec_accepted = 0
            total_spec_drafted = 0
            parsed_bids: list[int] = []
            raw_deps: list[Any] = []

            for wi, win_hits in enumerate(windows):
                if rem_tok <= 0:
                    break
                left_after = len(windows) - 1 - wi
                win_cap = max(1, min(rem_tok, max_tok if len(windows) == 1 else max(16, rem_tok - left_after * 3)))
                win_bids = [int(h["block_id"]) for h in win_hits]
                win_paths = [str(h["rel_path"]) for h in win_hits]
                use_local_idx = (self.mode == "mock_triton")
                p_info = self._store.page_in_blocks_to_triton_cache(self._model, [-1] + win_bids, self._cache)

                if use_local_idx:
                    cmap = "\n".join(f"{i}:{h['rel_path']}" for i, h in enumerate(win_hits))
                    gram_bids: list[int] = list(range(len(win_hits)))
                else:
                    cmap = "\n".join(f"{int(h['block_id'])}:{h['rel_path']}" for h in win_hits)
                    gram_bids = win_bids
                win_limit = max_sel if len(windows) == 1 else (min(max_sel, 3) if wi == 0 else min(max_sel, 2))
                sel_suf = (
                    f"\n--- END ARCHIVE ---\n"
                    f"Candidate block map (block_id:path):\n{cmap}\n\n"
                    f"Task: {query}\n"
                    f"Select up to {win_limit} relevant block_ids from the map above and optional short file->file dependency pointers.\n"
                    f"Reply ONLY with valid JSON: {{\"bids\":[...],\"deps\":[\"a->b\"]}}{self._c_post}"
                    f"{{\"bids\":["
                )
                q_toks = self.tok.encode(sel_suf, add_special_tokens=False)
                avail = max(8, seq_budget - int(self._cache.seq_len) - win_cap - 4)
                prompt_tail = q_toks[-avail:]

                grammar = SelectorJSONGrammar(
                    vocab_index=vidx,
                    cand_bids=gram_bids,
                    cand_paths=win_paths,
                    max_selected=win_limit,
                    max_deps=6,
                    allow_empty_bids=use_local_idx,
                )
                res = TTQ.triton_speculative_grammar_decode(
                    self._model,
                    self._cache,
                    prompt_tail,
                    grammar=grammar,
                    max_new_tokens=win_cap,
                    max_draft_k=8,
                    chunk_size=512,
                    use_bf16_dot=False,
                )
                rem_tok -= len(res["generated_ids"])
                total_disk_read_ms += float(p_info["disk_read_ms"])
                total_page_in_ms += float(p_info["page_in_ms"])
                total_q_pref_ms += float(res.get("query_prefill_s", 0.0)) * 1000.0
                total_first_upper_ms += float(res.get("first_tok_upper_ms", 0.0))
                total_decode_ms += float(res.get("decode_s", 0.0)) * 1000.0
                total_paged_tokens += int(p_info["paged_tokens"])
                total_spec_passes += int(res.get("forward_passes", 0))
                total_spec_accepted += int(res.get("accepted_draft_tokens", 0))
                total_spec_drafted += int(res.get("drafted_tokens", 0))

                raw_gen = res.get("text") or self.tok.decode(res["generated_ids"], skip_special_tokens=True)
                raw_json = '{"bids":[' + raw_gen
                win_sel_bids: list[int] = []
                try:
                    obj, _ = json.JSONDecoder().raw_decode(raw_json)
                    if isinstance(obj, dict):
                        for x in obj.get("bids", []):
                            if isinstance(x, int):
                                mapped = win_bids[x] if (use_local_idx and 0 <= x < len(win_bids)) else x
                                if mapped in cand_bid_set and mapped not in win_sel_bids:
                                    win_sel_bids.append(int(mapped))
                        if isinstance(obj.get("deps"), list):
                            raw_deps.extend(obj.get("deps", []))
                except json.JSONDecodeError:
                    bid_region = raw_json.split('"deps"')[0].split("}")[0]
                    for m_str in re.findall(r"\d+", bid_region):
                        val = int(m_str)
                        mapped = win_bids[val] if (use_local_idx and 0 <= val < len(win_bids)) else val
                        if mapped in cand_bid_set and mapped not in win_sel_bids:
                            win_sel_bids.append(mapped)

                for bid in win_sel_bids[:win_limit]:
                    if bid not in parsed_bids:
                        parsed_bids.append(bid)

            selector_parsed = list(parsed_bids[:max_sel])
            selected_bids = list(selector_parsed)
            if self.mode == "mock_triton" and not self._selector_adapter_loaded and cand_bids:
                # Untrained random-weight mock_triton exercises the full Triton + grammar pipeline
                # above (`selector_parsed_bids`), while keeping Stage-A's ranked hits for deterministic smoke tests.
                selected_bids = cand_bids[: min(max_sel, len(cand_bids))]
            if not selected_bids:
                selected_bids = cand_bids[: min(max_sel, len(cand_bids))]

            clean_deps: list[str] = []
            for d_item in raw_deps[:4]:
                if not isinstance(d_item, str) or "->" not in d_item or len(d_item) > 128:
                    continue
                if "0x" in d_item.lower():
                    continue
                lhs, rhs = (part.strip() for part in d_item.split("->", 1))
                if lhs in valid_dep_names and rhs in valid_dep_names and lhs != rhs:
                    ptr = f"{lhs} -> {rhs}"
                    if ptr not in clean_deps:
                        clean_deps.append(ptr)
            if expand_graph and selected_bids:
                _, ast_deps = self._sym_graph.expand_bids(
                    selected_bids,
                    tombstones=self.tombstones,
                    allowed_bids=set(cand_bids),
                    depth=1,
                    max_extra=4,
                )
                for ptr in ast_deps:
                    if ptr not in clean_deps and len(clean_deps) < 6:
                        clean_deps.append(ptr)

            score_by_bid = {int(h["block_id"]): float(h["score"]) for h in cand_hits}
            sel_hits = [
                self._hit_dict(i + 1, bid, score_by_bid.get(bid, 1.0 / (1.0 + i)))
                for i, bid in enumerate(selected_bids)
            ]
            pkt = _format_selector_packet(query, sel_hits, len(cand_hits), deps=clean_deps, max_tokens=max_tokens)

            disk_read_ms = round(total_disk_read_ms, 3)
            page_in_ms = round(total_page_in_ms, 2)
            gpu_ttft_ms = round(float(loc["search_ms"]) + total_disk_read_ms + total_page_in_ms + total_q_pref_ms + total_first_upper_ms, 2)
            gpu_decode_ms = round(total_decode_ms, 2)

            return {
                "query": query,
                "mode": self.mode,
                "synthesis_mode": "3bit_kv_selector",
                "max_new_tokens": max_tok,
                "candidate_blocks": len(cand_hits),
                "selected_blocks": len(sel_hits),
                "selector_parsed_bids": selector_parsed,
                "dependencies": clean_deps,
                "search_ms": loc["search_ms"],
                "disk_read_ms": disk_read_ms,
                "page_in_ms": page_in_ms,
                "gpu_ttft_ms": gpu_ttft_ms,
                "gpu_decode_ms": gpu_decode_ms,
                "spec_forward_passes": total_spec_passes,
                "spec_accepted_draft_tokens": total_spec_accepted,
                "spec_drafted_tokens": total_spec_drafted,
                "selector_adapter_loaded": bool(self._selector_adapter_loaded),
                "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                "paged_tokens": int(total_paged_tokens),
                "hits": sel_hits,
                "context_packet": pkt,
            }

    def find_symbol(
        self,
        name: str,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        top_k: int = 16,
    ) -> dict:
        """Exact/prefix symbol lookup backed by AST SymbolGraphIndex (zero PyTorch)."""
        with self._rlock:
            t0 = time.perf_counter()
            req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
            self._ensure_sym_graph_ready(need_in_edges=False)
            matches = self._sym_graph.find_symbol(
                name, tombstones=self.tombstones, allowed_bids=allowed_bids, top_k=top_k, namespaces=req_ns,
            )
            hits = [self._hit_dict(i + 1, bid, sc) for i, (bid, sc, _sym) in enumerate(matches) if bid in self.blocks]
            return {
                "query": name,
                "mode": self.mode,
                "search_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "n_matches": len(hits),
                "hits": hits,
            }

    def _hit_dict_slim(self, rank: int, bid: int, score: float) -> dict:
        d = self._hit_dict(rank, bid, score)
        d.pop("text", None)
        d.pop("edge_ids", None)
        d.pop("source", None)
        for k in ("enclosing_scope", "ast_kind", "symbol_name"):
            if not d.get(k):
                d.pop(k, None)
        return d

    def graph_neighbors(
        self,
        block_id: int | None = None,
        symbol: str | None = None,
        rel_path: str | None = None,
        direction: str = "both",
        depth: int = 1,
        max_nodes: int = 24,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        include_text: bool = False,
    ) -> dict:
        """Traverse callers/callees and #include/import/inherits/tests edges cleanly within requested namespaces."""
        with self._rlock:
            t0 = time.perf_counter()
            req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
            self._ensure_sym_graph_ready(need_in_edges=(direction or "both").lower() in ("in", "both"))
            seeds: list[int] = []
            if block_id is not None:
                bid_i = int(block_id)
                if bid_i not in self.tombstones and (allowed_bids is None or bid_i in allowed_bids):
                    seeds.append(bid_i)
            if symbol:
                for bid_i, _sc, _sym in self._sym_graph.find_symbol(
                    symbol, tombstones=self.tombstones, allowed_bids=allowed_bids, top_k=8, namespaces=req_ns,
                ):
                    if bid_i not in seeds:
                        seeds.append(bid_i)
            if rel_path:
                norm_rel = _sanitize_rel_path(rel_path)
                for b_i in self.file_to_bids.get(norm_rel, []):
                    if b_i not in self.tombstones and (allowed_bids is None or b_i in allowed_bids) and b_i not in seeds:
                        seeds.append(b_i)
                if not seeds:
                    for b_i in self._sym_graph.get_file_bids(norm_rel, namespaces=req_ns):
                        if b_i not in self.tombstones and (allowed_bids is None or b_i in allowed_bids) and b_i not in seeds:
                            seeds.append(b_i)

            disc_bids, raw_edges = self._sym_graph.neighbors(
                seeds,
                tombstones=self.tombstones,
                allowed_bids=allowed_bids,
                direction=direction,
                depth=depth,
                max_nodes=max_nodes,
            )
            fmt = self._hit_dict if include_text else self._hit_dict_slim
            seed_hits = [fmt(i + 1, b, 10.0) for i, b in enumerate(seeds) if b in self.blocks]
            neighbor_hits = [
                fmt(i + 1, b, 1.0 / (1.0 + i)) for i, b in enumerate(disc_bids) if b in self.blocks
            ]
            edges_out = []
            edge_cap = min(16, max(12, int(max_nodes))) if not include_text else len(raw_edges)
            for u, v in raw_edges[:edge_cap]:
                mu = self._get_bid_meta(u)
                mv = self._get_bid_meta(v)
                edges_out.append({
                    "from_bid": int(u),
                    "to_bid": int(v),
                    "type": self._sym_graph.get_edge_type(int(u), int(v)),
                    "from_file": mu[0] if mu else "",
                    "from_symbol": mu[2] if mu else "",
                    "to_file": mv[0] if mv else "",
                    "to_symbol": mv[2] if mv else "",
                })
            return {
                "direction": (direction or "both").lower(),
                "depth": max(1, min(3, int(depth))),
                "include_text": bool(include_text),
                "search_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "seeds": seed_hits,
                "neighbors": neighbor_hits,
                "edges": edges_out,
            }

    def read_file_span(
        self,
        rel_path: str,
        line_start: int = 1,
        line_end: int | None = None,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        max_lines: int = 400,
    ) -> dict:
        """Read verbatim line spans directly out of mmap / `.kvimage` / `.kvlayer` blocks (zero local checkout needed)."""
        with self._rlock:
            t0 = time.perf_counter()
            norm_rel = _sanitize_rel_path(rel_path)
            if not norm_rel:
                raise ValueError("rel_path must be a non-empty relative path.")
            req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
            self._ensure_sym_graph_ready(need_in_edges=False)

            cand_bids: list[int] = []
            seen_b: set[int] = set()
            for b in self.file_to_bids.get(norm_rel, ()):
                if b not in seen_b and b not in self.tombstones and (allowed_bids is None or b in allowed_bids):
                    seen_b.add(b)
                    cand_bids.append(b)
            for b in self._sym_graph.get_file_bids(norm_rel, namespaces=req_ns):
                if b not in seen_b and b not in self.tombstones and (allowed_bids is None or b in allowed_bids):
                    seen_b.add(b)
                    cand_bids.append(b)
            if not cand_bids:
                # Fallback to mounted snapshot file_stats when a cartridge has no symbol_graph entry for non-code files
                for m_name, entry in self.blocks._mounts.items():
                    if req_ns is not None and entry.namespace not in req_ns:
                        continue
                    fmeta = entry.snap.file_stats.get(norm_rel)
                    if fmeta and fmeta.get("bids"):
                        for lb in fmeta["bids"]:
                            gb = entry.start_bid + int(lb)
                            if gb not in seen_b and gb not in self.tombstones and (allowed_bids is None or gb in allowed_bids):
                                seen_b.add(gb)
                                cand_bids.append(gb)
            if not cand_bids:
                raise FileNotFoundError(f"File {norm_rel!r} not found in active KVHawk workspace/cartridges.")

            blocks = [self.blocks[b] for b in cand_bids if b in self.blocks]
            if not blocks:
                raise FileNotFoundError(f"File {norm_rel!r} has no readable blocks.")

            # Prevent cross-namespace frankenstein line-merging when caller omits namespace and multiple cartridges share rel_path.
            matched_namespaces = sorted({str(bm.namespace or self.default_namespace) for bm in blocks})
            if len(matched_namespaces) > 1:
                if self.default_namespace in matched_namespaces:
                    chosen_ns = self.default_namespace
                else:
                    chosen_ns = str(blocks[0].namespace or matched_namespaces[0])
                blocks = [bm for bm in blocks if str(bm.namespace or self.default_namespace) == chosen_ns]
            else:
                chosen_ns = matched_namespaces[0]

            # Order ascending by block_id so newer / higher-layer blocks always win on overlapping line spans.
            blocks.sort(key=lambda bm: int(bm.block_id))
            resolved_ns = chosen_ns

            line_map: dict[int, str] = {}
            max_indexed_line = 0
            for bm in blocks:
                raw = bm.text
                if raw.startswith("/* === FILE:"):
                    nl = raw.find("\n")
                    raw = raw[nl + 1 :] if nl >= 0 else ""
                body_lines = raw.splitlines(keepends=True)
                ls_b = max(1, int(bm.line_start))
                for off_i, ln_str in enumerate(body_lines):
                    lno = ls_b + off_i
                    line_map[lno] = ln_str
                    if lno > max_indexed_line:
                        max_indexed_line = lno
                if int(bm.line_end) > max_indexed_line:
                    max_indexed_line = int(bm.line_end)

            req_start = max(1, int(line_start))
            cap_lines = max(1, min(1000, int(max_lines)))
            if line_end is None:
                req_end = min(max_indexed_line, req_start + min(cap_lines, 120) - 1) if max_indexed_line >= req_start else req_start
            else:
                req_end = max(req_start, int(line_end))
                if (req_end - req_start + 1) > cap_lines:
                    req_end = req_start + cap_lines - 1
            if max_indexed_line > 0:
                req_end = min(req_end, max_indexed_line)

            out_lines: list[str] = []
            blocks_read: list[int] = []
            for bm in sorted(blocks, key=lambda b_m: (int(b_m.line_start), int(b_m.block_id))):
                if int(bm.line_end) >= req_start and int(bm.line_start) <= req_end:
                    blocks_read.append(int(bm.block_id))
            for lno in range(req_start, req_end + 1):
                if lno in line_map:
                    out_lines.append(line_map[lno])
            # Guarantee chunk boundaries lacking a trailing newline never glue adjacent lines together
            if len(out_lines) > 1:
                for i in range(len(out_lines) - 1):
                    if not out_lines[i].endswith(("\n", "\r")):
                        out_lines[i] = out_lines[i] + "\n"

            res_out = {
                "rel_path": norm_rel,
                "namespace": resolved_ns,
                "line_start": req_start,
                "line_end": req_end,
                "total_indexed_lines": max_indexed_line,
                "n_lines": len(out_lines),
                "blocks_read": blocks_read,
                "text": "".join(out_lines),
                "read_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
            if len(matched_namespaces) > 1:
                res_out["matching_namespaces"] = matched_namespaces
            return res_out

    def search(
        self,
        query: str,
        top_k: int = 8,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = True,
        strategy: str = "auto",
        path_glob: str | None = None,
        exclude_glob: str | None = None,
        include_tests: bool | None = None,
        ast_kind: str | list[str] | None = None,
        max_tokens: int | None = None,
        rerank: bool | None = None,
    ) -> dict:
        """Unified agent retrieval endpoint: lexical/ONNX+reranker+graph on CPU or 3-bit KV selector on GPU."""
        strat = (strategy or "auto").lower()
        lock_cm = self._rlock if (self._is_cpu_mode and strat not in ("select", "brief")) or self._is_cpu_mode else self._wlock
        with lock_cm:
            if strat == "select" or (strat == "auto" and not self._is_cpu_mode):
                return self.select_blocks(
                    query,
                    candidate_blocks=max(24, int(top_k) * 5),
                    max_selected=int(top_k),
                    namespace=namespace,
                    namespaces=namespaces,
                    expand_graph=expand_graph,
                    path_glob=path_glob,
                    exclude_glob=exclude_glob,
                    include_tests=include_tests,
                    ast_kind=ast_kind,
                    max_tokens=max_tokens,
                )
            if strat == "brief":
                res_b = self.brief(
                    query,
                    page_blocks=int(top_k),
                    namespace=namespace,
                    namespaces=namespaces,
                    expand_graph=expand_graph,
                )
                if max_tokens is not None:
                    res_b["context_packet"] = _format_context_packet(
                        query, res_b["hits"], brief_text=res_b.get("brief") or None, max_tokens=max_tokens,
                    )
                return res_b
            loc = self.locate(
                query,
                top_k=int(top_k),
                namespace=namespace,
                namespaces=namespaces,
                expand_graph=expand_graph,
                path_glob=path_glob,
                exclude_glob=exclude_glob,
                include_tests=include_tests,
                ast_kind=ast_kind,
                rerank=rerank,
            )
            loc["context_packet"] = _format_context_packet(query, loc["hits"], max_tokens=max_tokens)
            return loc

    def impact_analysis(
        self,
        base_ref: str | None = None,
        changed_files: list[str] | None = None,
        depth: int = 2,
        max_nodes: int = 32,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        include_text: bool = False,
    ) -> dict:
        """Compute transitive callers/importers and affected test targets for modified files."""
        with self._rlock:
            t0 = time.perf_counter()
            req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
            target_files: list[str] = []
            if changed_files:
                target_files = [_sanitize_rel_path(f) for f in changed_files if str(f).strip()]
            elif self.repo_path is not None and is_git_repo(self.repo_path):
                if base_ref:
                    head_sha = git_head_sha(self.repo_path) or "HEAD"
                    c_paths, d_paths = git_diff_since(self.repo_path, str(base_ref), head_sha)
                    target_files = sorted(set(c_paths) | set(d_paths))
                else:
                    w_chg, w_del = git_worktree_status(self.repo_path)
                    target_files = sorted(set(w_chg) | set(w_del))

            self._ensure_sym_graph_ready(need_in_edges=True)
            seed_bids: list[int] = []
            changed_symbols: list[str] = []
            for rel in target_files:
                cand_bids = list(self.file_to_bids.get(rel, ()))
                if not cand_bids:
                    cand_bids.extend(self._sym_graph.get_file_bids(rel, namespaces=req_ns))
                for b in cand_bids:
                    if b in self.tombstones or (allowed_bids is not None and b not in allowed_bids):
                        continue
                    if b not in seed_bids:
                        seed_bids.append(b)
                    meta = self._get_bid_meta(b)
                    sym_name = meta[2] if meta is not None else ""
                    if sym_name and sym_name not in changed_symbols:
                        changed_symbols.append(sym_name)

            disc_bids, raw_edges = self._sym_graph.neighbors(
                seed_bids,
                tombstones=self.tombstones,
                allowed_bids=allowed_bids,
                direction="in",
                depth=depth,
                max_nodes=max_nodes,
            )
            fmt = self._hit_dict if include_text else self._hit_dict_slim
            impacted_hits = [fmt(i + 1, b, 1.0 / (1.0 + i)) for i, b in enumerate(disc_bids) if b in self.blocks]
            impacted_files = sorted({h["rel_path"] for h in impacted_hits})
            suggested_tests = [
                f for f in sorted(set(impacted_files) | set(target_files))
                if "/tests/" in f or f.startswith("tests/") or Path(f).name.startswith("test_") or "_test." in Path(f).name
            ]
            edges_out = []
            for u, v in raw_edges:
                mu = self._get_bid_meta(u)
                mv = self._get_bid_meta(v)
                edges_out.append({
                    "caller_file": mu[0] if mu else "",
                    "caller_symbol": mu[2] if mu else "",
                    "callee_file": mv[0] if mv else "",
                    "callee_symbol": mv[2] if mv else "",
                    "type": self._sym_graph.get_edge_type(int(u), int(v)),
                })
            return {
                "changed_files": target_files,
                "changed_symbols": changed_symbols,
                "impacted_files": impacted_files,
                "suggested_tests": suggested_tests,
                "impacted_blocks": impacted_hits,
                "edges": edges_out,
                "include_text": bool(include_text),
                "analysis_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def verify_citations(
        self,
        symbols: list[str] | None = None,
        files: list[str] | None = None,
        spans: list[dict[str, Any]] | None = None,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
    ) -> dict:
        """Deterministic MMU check verifying cited symbols, files, and snippets against live untombstoned state."""
        with self._rlock:
            t0 = time.perf_counter()
            req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
            self._ensure_sym_graph_ready(need_in_edges=False)

            sym_report: dict[str, dict[str, Any]] = {}
            all_ok = True
            for sym in symbols or ():
                s = str(sym).strip()
                if not s:
                    continue
                all_bids = self._sym_graph.get_exact_symbol_bids(s)
                active = [
                    b for b in sorted(all_bids)
                    if b not in self.tombstones and (allowed_bids is None or b in allowed_bids)
                ]
                stale = [
                    b for b in sorted(all_bids)
                    if b in self.tombstones and (allowed_bids is None or b in allowed_bids)
                ]
                if active:
                    bm = self.blocks[active[0]]
                    sym_report[s] = {"status": "verified", "rel_path": bm.rel_path, "line_start": bm.line_start}
                elif stale:
                    all_ok = False
                    sym_report[s] = {"status": "stale_tombstoned"}
                else:
                    all_ok = False
                    sym_report[s] = {"status": "hallucinated"}

            file_report: dict[str, dict[str, Any]] = {}
            for raw_f in files or ():
                rel = _sanitize_rel_path(str(raw_f))
                cand_bids = list(self.file_to_bids.get(rel, ()))
                if not cand_bids:
                    cand_bids.extend(self._sym_graph.get_file_bids(rel, namespaces=req_ns))
                active_f = [
                    b for b in cand_bids if b not in self.tombstones and (allowed_bids is None or b in allowed_bids)
                ]
                if active_f:
                    file_report[rel] = {"status": "verified", "active_blocks": len(active_f)}
                elif cand_bids:
                    all_ok = False
                    file_report[rel] = {"status": "stale_tombstoned"}
                else:
                    all_ok = False
                    file_report[rel] = {"status": "missing"}

            span_report: list[dict[str, Any]] = []
            for sp in spans or ():
                rel = _sanitize_rel_path(str(sp.get("rel_path", "")))
                snip = str(sp.get("snippet", ""))
                active_f = [
                    b for b in self.file_to_bids.get(rel, ())
                    if b not in self.tombstones and (allowed_bids is None or b in allowed_bids)
                ]
                if not active_f:
                    active_f.extend(
                        b for b in self._sym_graph.get_file_bids(rel, namespaces=req_ns)
                        if b not in self.tombstones and (allowed_bids is None or b in allowed_bids)
                    )
                matched = False
                for b in active_f:
                    if not snip or snip in self.blocks[b].text:
                        matched = True
                        break
                if not matched:
                    all_ok = False
                span_report.append({"rel_path": rel, "status": "verified" if matched else "mismatch"})

            return {
                "all_verified": all_ok,
                "symbols": sym_report,
                "files": file_report,
                "spans": span_report,
                "verify_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def _tombstone_bids(self, bids: list[int]) -> float:
        t0 = time.perf_counter()
        clean = [int(b) for b in bids]
        for ob in clean:
            self.tombstones.add(ob)
        if self._overlay is not None and clean:
            return self._overlay.tombstone(clean)
        return round((time.perf_counter() - t0) * 1000.0, 4)

    def _untombstone_bids(self, bids: list[int]) -> float:
        t0 = time.perf_counter()
        clean = [int(b) for b in bids]
        for ob in clean:
            self.tombstones.discard(ob)
        if self._overlay is not None and clean:
            return self._overlay.untombstone(clean)
        return round((time.perf_counter() - t0) * 1000.0, 4)

    def _encode_kv_chunks(self, tok_lists: list[list[int]]):
        import torch
        import torch.nn.functional as F
        import stage2_nope_kv_router as S2

        dev = torch.device(self.device_str)
        pad_id = int(getattr(self.tok, "pad_token_id", 0) or 0)
        bs = 16 if dev.type == "cuda" else 8
        seqs = [[self._bos_id] + list(tl[: self.block_size]) for tl in tok_lists]
        lens = [len(sq) for sq in seqs]
        start_indices = [1 if lx > 1 else 0 for lx in lens]
        global_s_max = max(lens)

        d_vecs_list: list[torch.Tensor] = []
        kv_batches: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        te0 = time.perf_counter()
        with torch.no_grad():
            for s0 in range(0, len(seqs), bs):
                e0 = min(len(seqs), s0 + bs)
                b_seqs = seqs[s0:e0]
                b_lens = lens[s0:e0]
                s_max = max(b_lens)
                b_ids = torch.full((len(b_seqs), s_max), pad_id, dtype=torch.long, device=dev)
                b_mask = torch.zeros((len(b_seqs), s_max), dtype=torch.long, device=dev)
                for ri, (sq, lx) in enumerate(zip(b_seqs, b_lens)):
                    b_ids[ri, :lx] = torch.tensor(sq, dtype=torch.long, device=dev)
                    b_mask[ri, :lx] = 1
                fv = S2.extract_batched_l14_features(self._model, b_ids, b_mask, self._nope_mask, return_kv=True)
                dv = self._router.encode_doc(fv["h_mid"], fv["k_nope"], fv["valid_mask"])
                d_vecs_list.append(dv)
                for li, (kt, vt) in fv["kv_global_pre"].items():
                    pad_s = global_s_max - int(kt.shape[2])
                    if pad_s > 0:
                        kt = F.pad(kt, (0, 0, 0, pad_s))
                        vt = F.pad(vt, (0, 0, 0, pad_s))
                    kv_batches.setdefault(li, []).append((kt, vt))
        encode_ms = round((time.perf_counter() - te0) * 1000.0, 2)
        d_vecs = torch.cat(d_vecs_list, dim=0)
        kv_global_pre = {
            li: (
                torch.cat([p[0] for p in pairs], dim=0),
                torch.cat([p[1] for p in pairs], dim=0),
            )
            for li, pairs in kv_batches.items()
        }
        return kv_global_pre, d_vecs, lens, start_indices, encode_ms

    def patch_content(self, rel_path: str, content: str | None) -> dict:
        with self._wlock:
            if self.repo_path is None:
                raise RuntimeError("No repository indexed; call index_repo() first.")
            rel = _sanitize_rel_path(rel_path)
            target = self.repo_path / rel
            if content is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(content), encoding="utf-8")
            return self.patch_file(rel)

    def patch_file(self, path: str | Path) -> dict:
        with self._wlock:
            if self.repo_path is None:
                raise RuntimeError("No repository indexed; call index_repo() first.")
            t0 = time.perf_counter()
            p = Path(path)
            if not p.is_absolute():
                p = self.repo_path / p
            p = p.resolve()
            try:
                rel = p.relative_to(self.repo_path).as_posix()
            except ValueError:
                rel = p.name

            fw = self._firewall or IgnoreFirewall(self.repo_path, block_secrets=self.secret_firewall_enabled)
            skip, reason = fw.should_skip(rel, is_dir=False)
            old_bids = [b for b in self.file_to_bids.get(rel, []) if b not in self.tombstones]

            if skip:
                if reason == "secret_filename":
                    self.secrets_blocked_files += 1
                tomb_ms = self._tombstone_bids(old_bids)
                if self._cpu_dense is not None and old_bids:
                    self._cpu_dense.remove_bids(old_bids)
                self._file_stats.pop(rel, None)
                return {
                    "rel_path": rel,
                    "tombstoned_bids": old_bids,
                    "new_bids": [],
                    "tombstone_ms": tomb_ms,
                    "encode_ms": 0.0,
                    "append_ms": 0.0,
                    "skipped_reason": reason,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            tomb_ms = self._tombstone_bids(old_bids)
            if self._cpu_dense is not None and old_bids:
                self._cpu_dense.remove_bids(old_bids)

            new_bids: list[int] = []
            encode_ms = 0.0
            append_ms = 0.0
            if p.exists() and p.is_file() and p.suffix.lower() not in BINARY_EXTS:
                raw_b = p.read_bytes()
                if b"\x00" not in raw_b[:4096]:
                    st = p.stat()
                    st_meta = {"size": int(st.st_size), "mtime_ns": int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))}
                    if self._is_cpu_mode:
                        te0 = time.perf_counter()
                        bms, i8_list, sc_list, fstats, reused_b, enc_f = self._encode_and_ingest_cpu(
                            [(rel, rel, raw_b, st_meta)],
                            start_bid=self.next_bid,
                            source_tag=f"patch:{rel}",
                            namespace=self.default_namespace,
                        )
                        encode_ms = round((time.perf_counter() - te0) * 1000.0, 3)
                        self.reused_blob_files += reused_b
                        self.reencoded_files += enc_f
                        ta0 = time.perf_counter()
                        for bm in bms:
                            self.blocks[bm.block_id] = bm
                            self._lex_overlay[bm.block_id] = bm
                            new_bids.append(bm.block_id)
                        if new_bids:
                            self.next_bid = max(self.next_bid, max(new_bids) + 1)
                            self._add_ns_bids(self.default_namespace, new_bids)
                        if self._cpu_dense is not None and i8_list and new_bids:
                            self._cpu_dense.add_vectors(new_bids, i8_list[0], sc_list[0], is_base=False)
                        if bms:
                            self._sym_graph.add_blocks(bms, self._last_graph_meta, self.tombstones)
                        if rel in fstats:
                            self._file_stats[rel] = fstats[rel]
                        else:
                            self._file_stats.pop(rel, None)
                        append_ms = round((time.perf_counter() - ta0) * 1000.0, 3)
                    else:
                        txt = raw_b.decode("utf-8", errors="replace")
                        if self.ast_chunking:
                            ac_list, used_ast = chunk_file_ast(
                                rel, txt, self.tok, self.block_size, fallback_line_chunker=_chunk_file_lines_with_bodies,
                            )
                            if used_ast:
                                self.ast_parsed_files += 1
                        else:
                            ac_list = [
                                AstChunk(ls, le, btxt, bbody, btoks)
                                for ls, le, btxt, bbody, btoks in _chunk_file_lines_with_bodies(rel, txt, self.tok, self.block_size)
                            ]
                        kept_chunks: list[AstChunk] = []
                        for ac in ac_list:
                            btxt = ac.text
                            btoks = ac.token_ids
                            if self._secret_scanner is not None:
                                ok, btxt, kinds = self._secret_scanner.scan_chunk(btxt, policy=self.secret_policy)
                                if kinds:
                                    self.secrets_blocked_chunks += 1
                                if not ok:
                                    continue
                                if kinds and self.secret_policy == "redact":
                                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                            kept_chunks.append(AstChunk(
                                line_start=ac.line_start, line_end=ac.line_end, text=btxt, text_body=ac.text_body,
                                token_ids=btoks, symbol_name=ac.symbol_name, enclosing_scope=ac.enclosing_scope,
                                ast_kind=ac.ast_kind, defined_symbols=ac.defined_symbols,
                                imports=ac.imports, references=ac.references,
                            ))
                        if kept_chunks:
                            assert self._overlay is not None
                            tok_slices = [ac.token_ids[: self.block_size] for ac in kept_chunks]
                            kv_global_pre, d_vecs, lens, start_indices, encode_ms = self._encode_kv_chunks(tok_slices)
                            new_bids, append_ms = self._overlay.append_blocks(
                                f"patch:{rel}", kv_global_pre, d_vecs, lens, tok_slices,
                                start_indices=start_indices,
                            )
                            self.next_bid = self._overlay.next_bid
                            fsha = sha256_bytes(raw_b)
                            gpu_patch_bms: list[BlockMeta] = []
                            gpu_patch_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
                            for bid, ac in zip(new_bids, kept_chunks):
                                bm = BlockMeta(
                                    block_id=bid, rel_path=rel, line_start=ac.line_start, line_end=ac.line_end,
                                    text=ac.text, token_ids=ac.token_ids, tok_set=set(ac.token_ids),
                                    source=f"patch:{rel}", namespace=self.default_namespace, file_sha256=fsha,
                                    symbol_name=ac.symbol_name, enclosing_scope=ac.enclosing_scope, ast_kind=ac.ast_kind,
                                )
                                self.blocks[bid] = bm
                                gpu_patch_bms.append(bm)
                                gpu_patch_meta[bid] = (ac.defined_symbols, ac.imports, ac.references)
                            self._add_ns_bids(self.default_namespace, new_bids)
                            self._sym_graph.add_blocks(gpu_patch_bms, gpu_patch_meta, self.tombstones)

            self.file_to_bids[rel] = list(new_bids)
            return {
                "rel_path": rel,
                "tombstoned_bids": old_bids,
                "new_bids": new_bids,
                "tombstone_ms": tomb_ms,
                "encode_ms": encode_ms,
                "append_ms": append_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def mount_repo(self, name: str, path: str | Path, namespace: str | None = None) -> dict:
        """Mount a secondary repository or directory into an isolated namespace."""
        return self.mount_cartridge(name, path, namespace=namespace or name)

    def unmount_repo(self, name: str) -> dict:
        return self.unmount_cartridge(name)

    def list_namespaces(self) -> list[str]:
        with self._rlock:
            return sorted(ns for ns, bids in self._ns_to_bids.items() if bids)

    def mount_image(
        self,
        name: str,
        image_path_or_ref: str | Path,
        namespace: str | None = None,
        verify: bool = True,
        store_dir: str | Path | None = None,
        require_signature: bool = False,
        key_path: str | Path | None = None,
    ) -> dict:
        """Mount a pre-compiled portable `.kvimage` snapshot zero-copy/zero-reencode under an isolated namespace."""
        with self._wlock:
            t0 = time.perf_counter()
            store = KVImageStore(store_dir)
            if verify:
                img_man = store.verify_image(
                    image_path_or_ref,
                    key_path=key_path,
                    require_signature=require_signature,
                )
            else:
                img_man = store.inspect_image(image_path_or_ref)
            img_dir = Path(img_man["image_dir"])
            ns = str(namespace or name)

            if (
                name in self._image_mounts
                or name in self._lex_mounts
                or (self._overlay is not None and name in self._overlay.cartridges)
            ):
                self.unmount_cartridge(name)

            cache_man = json.loads((img_dir / "cache_manifest.json").read_text(encoding="utf-8"))
            snap = open_mmap_snapshot(img_dir, cache_man, BlockMeta)
            attached_blocks = False
            attached_tlb = False
            attached_dense = False
            attached_graph = False
            try:
                start_bid = max(self.next_bid, 1 if len(self.blocks) > 0 else 0)
                start_b, end_b = self.blocks.attach_mount_mmap(
                    name,
                    snap,
                    start_bid,
                    namespace=ns,
                    source=f"kvimage:{img_man.get('ref', name)}",
                )
                attached_blocks = True
                n_mounted = end_b - start_b

                if (img_dir / "tlb_idf.bin").is_file():
                    tlb = NumpyTokenTLB.load_mmap(
                        img_dir,
                        n_blocks=snap.n_records,
                        block_size=int(cache_man.get("_block_size", cache_man.get("block_size", self.block_size))),
                        vocab_size=int(cache_man.get("vocab_size", 262144)),
                        top_rare_per_block=int(cache_man.get("top_rare_per_block", 64)),
                    )
                    self._mount_tlbs.attach(name, tlb, bid_offset=start_b, namespace=ns)
                    attached_tlb = True

                if self._cpu_dense is not None and n_mounted > 0:
                    model_id, v_dim, q_dtype, max_tok = self._dense_header_spec()
                    m_model_id = str(cache_man.get("model_id") or model_id)
                    m_max_tok = int(cache_man.get("max_tokens") or max_tok)
                    m_dim = int(cache_man.get("vector_dim") or v_dim)
                    if (
                        snap.dense_i8 is not None
                        and snap.dense_sc is not None
                        and snap.dense_i8.shape == (n_mounted, m_dim)
                        and cache_man.get("quant_dtype") == q_dtype
                    ):
                        self._cpu_dense.attach_mount(
                            name,
                            snap.dense_i8,
                            snap.dense_sc,
                            start_bid=start_b,
                            namespace=ns,
                            img_dir=img_dir,
                            model_id=m_model_id,
                            max_tokens=m_max_tok,
                        )
                        attached_dense = True

                with self._sym_init_lock:
                    attached_graph = self._sym_graph.attach_mounted_graph(
                        name,
                        img_dir,
                        bid_offset=start_b,
                        namespace=ns,
                        n_symbols=int(img_man.get("n_symbols", 0)),
                        n_edges=int(img_man.get("n_graph_edges", 0)),
                    )

                if n_mounted > 0:
                    self.next_bid = max(self.next_bid, end_b)
                    self._add_ns_bids(ns, range(start_b, end_b))

                self._image_mounts[name] = (start_b, end_b, ns)
                self._mount_namespaces[name] = ns
                return {
                    "name": name,
                    "ref": img_man.get("ref", str(image_path_or_ref)),
                    "namespace": ns,
                    "mounted_blocks": n_mounted,
                    "block_range": [start_b, end_b],
                    "verified": bool(verify),
                    "signature_verified": bool(img_man.get("signature_verified", False)),
                    "reencoded_files": 0,
                    "content_sha256": img_man.get("content_sha256", ""),
                    "mount_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            except Exception:
                if attached_graph:
                    self._sym_graph.detach_mounted_graph(name)
                if attached_dense and self._cpu_dense is not None:
                    self._cpu_dense.detach_mount(name)
                if attached_tlb:
                    self._mount_tlbs.detach(name)
                if attached_blocks:
                    self.blocks.detach_mount_mmap(name)
                else:
                    snap.close()
                raise

    def mount_cartridge(self, name: str, path: str | Path, namespace: str | None = None) -> dict:
        with self._wlock:
            t0 = time.perf_counter()
            cpath = Path(path).resolve()
            if not cpath.exists():
                raise FileNotFoundError(f"Cartridge or directory not found: {cpath}")
            ns = str(namespace or name)
            if self._is_cpu_mode and (cpath / "image_manifest.json").is_file():
                return self.mount_image(name, cpath, namespace=ns, verify=True)
            if not self._is_cpu_mode and (cpath / "cartridge_meta.json").exists():
                assert self._overlay is not None
                bids, m_ms = self._overlay.mount_cartridge(name, cpath)
                self.next_bid = self._overlay.next_bid
                texts_p = cpath / "block_texts.json"
                texts_map = {} if not texts_p.exists() else json.loads(texts_p.read_text())
                cart = self._overlay.cartridges[name]
                for bid, tl in zip(bids, cart["tok_lists"]):
                    tstr = texts_map.get(str(bid), f"[cartridge:{name} block={bid}]")
                    self.blocks[bid] = BlockMeta(
                        block_id=bid, rel_path=f"{name}#{bid}", line_start=1, line_end=1,
                        text=tstr, token_ids=tl, tok_set=set(tl),
                        source=f"cartridge:{name}", namespace=ns,
                    )
                self._add_ns_bids(ns, bids)
                self._mount_namespaces[name] = ns
                return {"name": name, "namespace": ns, "mounted_blocks": len(bids), "block_ids": bids, "mount_ms": m_ms}

            if name in self._image_mounts or name in self._lex_mounts:
                self.unmount_cartridge(name)

            fw = IgnoreFirewall(cpath if cpath.is_dir() else cpath.parent, block_secrets=self.secret_firewall_enabled)
            files_list = _iter_repo_files(cpath, firewall=fw)
            entries: list[tuple[str, str, bytes, dict[str, Any] | None]] = []
            for fp, rel in files_list:
                try:
                    raw_b = fp.read_bytes()
                except OSError:
                    continue
                entries.append((rel, f"{name}/{rel}", raw_b, None))

            mounted_bms, i8_list, sc_list, _, reused_b, enc_f = self._encode_and_ingest_cpu(
                entries,
                start_bid=self.next_bid,
                source_tag=f"cartridge:{name}",
                namespace=ns,
            )
            self.reused_blob_files += reused_b
            self.reencoded_files += enc_f
            bids: list[int] = []
            for bm in mounted_bms:
                self.blocks[bm.block_id] = bm
                self._lex_overlay[bm.block_id] = bm
                bids.append(bm.block_id)
            if bids:
                self.next_bid = max(self.next_bid, max(bids) + 1)
                self._add_ns_bids(ns, bids)
            if self._cpu_dense is not None and i8_list and bids:
                self._cpu_dense.add_vectors(bids, i8_list[0], sc_list[0], is_base=False, namespace=ns)
            if mounted_bms:
                self._sym_graph.add_blocks(mounted_bms, self._last_graph_meta, self.tombstones)
            self._lex_mounts[name] = bids
            self._mount_namespaces[name] = ns
            return {
                "name": name,
                "namespace": ns,
                "mounted_blocks": len(bids),
                "block_ids": bids,
                "mount_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def unmount_cartridge(self, name: str) -> dict:
        with self._wlock:
            self._mount_namespaces.pop(name, None)
            if name in self._image_mounts:
                t0 = time.perf_counter()
                start_b, end_b, _ns = self._image_mounts.pop(name)
                if self._cpu_dense is not None:
                    self._cpu_dense.detach_mount(name)
                self._mount_tlbs.detach(name)
                self.blocks.detach_mount_mmap(name)
                self._sym_graph.detach_mounted_graph(name)
                rng_bids = range(start_b, end_b)
                for b in rng_bids:
                    self._lex_overlay.pop(b, None)
                    self.tombstones.discard(b)
                self._remove_ns_bids(rng_bids)
                return {
                    "name": name,
                    "unmounted_blocks": end_b - start_b,
                    "unmount_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            if not self._is_cpu_mode and self._overlay is not None and name in self._overlay.cartridges:
                bids_rem = list(self._overlay.cartridges[name]["bids"])
                n_rem, u_ms = self._overlay.unmount_cartridge(name)
                for b in bids_rem:
                    self.blocks.pop(b, None)
                    self.tombstones.discard(b)
                self._remove_ns_bids(bids_rem)
                return {"name": name, "unmounted_blocks": n_rem, "unmount_ms": u_ms}
            t0 = time.perf_counter()
            bids = self._lex_mounts.pop(name, [])
            if self._cpu_dense is not None and bids:
                self._cpu_dense.remove_bids(bids)
            for b in bids:
                self._lex_overlay.pop(b, None)
                self.blocks.pop(b, None)
                self.tombstones.discard(b)
            self._remove_ns_bids(bids)
            if bids:
                self._sym_graph.remove_bids(bids)
            return {"name": name, "unmounted_blocks": len(bids), "unmount_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def _allocate_layer_base_bid(self, name: str) -> int:
        used = {layer.base_bid for layer in self._layer_stack}
        used.update((int(b) // 100_000_000) * 100_000_000 for b in self.blocks if int(b) >= 100_000_000)
        return layer_base_bid(name, used)

    def _find_active_bids_for_paths(self, rel_paths: list[str]) -> list[int]:
        targets = [str(p).strip().strip("/").replace("\\", "/") for p in rel_paths if str(p).strip()]
        if not targets:
            return []
        exact = set(targets)
        prefixes = tuple(f"{t}/" for t in targets)
        out: list[int] = []
        # Fast O(paths) lookup via file_to_bids before scanning overlay/prefix paths
        matched_paths = [
            rp for rp in self.file_to_bids
            if rp in exact or rp.startswith(prefixes)
        ]
        seen: set[int] = set()
        for rp in matched_paths:
            for bid in self.file_to_bids.get(rp, ()):
                if bid not in self.tombstones and bid not in seen:
                    seen.add(bid)
                    out.append(bid)
        for bid, bm in self._lex_overlay.items():
            if bid not in self.tombstones and bid not in seen and (bm.rel_path in exact or bm.rel_path.startswith(prefixes)):
                seen.add(bid)
                out.append(bid)
        out.sort()
        return out

    def _register_layer_file_bids(self, rel_to_bids: dict[str, list[int]]):
        for rel, bids in rel_to_bids.items():
            lst = self.file_to_bids.setdefault(rel, [])
            lst.extend(bids)

    def list_layers(self) -> list[dict]:
        with self._rlock:
            return [rec.to_dict() for rec in self._layer_stack]

    def _commit_paths_layer(
        self,
        name: str,
        rel_paths: list[str],
        whiteout_paths: list[str],
        layer_dir: str | Path | None = None,
    ) -> dict | None:
        """Commit a `.kvlayer` delta directly from repo relative paths using ContentBlobCache."""
        if self.repo_path is None:
            return None
        fw = self._firewall or IgnoreFirewall(self.repo_path, block_secrets=self.secret_firewall_enabled)
        entries: list[tuple[str, str, bytes, dict[str, Any] | None]] = []
        norm_whiteouts = list(whiteout_paths)
        for raw_rel in rel_paths:
            rel = _sanitize_rel_path(raw_rel)
            fp = self.repo_path / rel
            if not fp.is_file() or fp.is_symlink() or fp.suffix.lower() in BINARY_EXTS:
                continue
            skip, reason = fw.should_skip(rel, is_dir=False)
            if skip:
                if reason == "secret_filename":
                    self.secrets_blocked_files += 1
                continue
            try:
                raw_b = fp.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw_b[:4096]:
                continue
            entries.append((rel, rel, raw_b, None))

        if not entries and not norm_whiteouts:
            return None

        base_bid = self._allocate_layer_base_bid(name)
        cart_key = f"layer:{name}"
        layer_bms, i8_list, sc_list, _, reused_b, enc_f = self._encode_and_ingest_cpu(
            entries,
            start_bid=base_bid,
            source_tag=cart_key,
            namespace=self.default_namespace,
        )
        self.reused_blob_files += reused_b
        self.reencoded_files += enc_f
        if not layer_bms and not norm_whiteouts:
            return None

        added_files = sorted({bm.rel_path for bm in layer_bms})
        shadow_targets = sorted(set(added_files) | {str(w).strip().strip("/") for w in norm_whiteouts if str(w).strip()})
        shadowed_bids = self._find_active_bids_for_paths(shadow_targets)
        parent_name = self._layer_stack[-1].name if self._layer_stack else None

        dest_dir = Path(layer_dir).resolve() if layer_dir is not None else (self._shard_root / "layers" / name)
        shutil.rmtree(dest_dir, ignore_errors=True)
        dest_dir.mkdir(parents=True, exist_ok=True)

        added_bids: list[int] = []
        block_metas: list[dict] = []
        rel_to_bids: dict[str, list[int]] = {}
        for bm in layer_bms:
            self.blocks[bm.block_id] = bm
            self._lex_overlay[bm.block_id] = bm
            added_bids.append(bm.block_id)
            rel_to_bids.setdefault(bm.rel_path, []).append(bm.block_id)
            raw_gm = self._last_graph_meta.get(bm.block_id, ((), (), (), ()))
            dsyms, imps, refs = raw_gm[0], raw_gm[1], raw_gm[2]
            inhs = raw_gm[3] if len(raw_gm) >= 4 else ()
            block_metas.append({
                "block_id": int(bm.block_id),
                "rel_path": bm.rel_path,
                "line_start": bm.line_start,
                "line_end": bm.line_end,
                "text": bm.text,
                "file_sha256": bm.file_sha256,
                "namespace": bm.namespace,
                "symbol_name": bm.symbol_name,
                "enclosing_scope": bm.enclosing_scope,
                "ast_kind": bm.ast_kind,
                "defined_symbols": list(dsyms),
                "imports": list(imps),
                "references": list(refs),
                "inherits": list(inhs),
            })

        if added_bids:
            self._lex_mounts[cart_key] = list(added_bids)
            self._add_ns_bids(self.default_namespace, added_bids)
        if self._cpu_dense is not None and i8_list and added_bids:
            self._cpu_dense.add_vectors(added_bids, i8_list[0], sc_list[0], is_base=False)
            np.save(dest_dir / "dense_i8.npy", i8_list[0])
            np.save(dest_dir / "dense_sc.npy", sc_list[0])

        self._register_layer_file_bids(rel_to_bids)
        self._tombstone_bids(shadowed_bids)
        if layer_bms:
            self._sym_graph.add_blocks(layer_bms, self._last_graph_meta, self.tombstones)
            for bm, mdict in zip(layer_bms, block_metas):
                mdict["edge_ids"] = list(bm.edge_ids)

        layer_mode = self.mode if layer_bms else "whiteout"
        manifest_core = {
            "schema": KVLAYER_SCHEMA,
            "name": name,
            "parent": parent_name,
            "mode": layer_mode,
            "base_bid": int(base_bid),
            "added_bids": [int(b) for b in added_bids],
            "added_files": added_files,
            "whiteout_paths": sorted(norm_whiteouts),
            "block_metas": block_metas,
        }
        digest = compute_layer_digest(manifest_core, dest_dir)
        (dest_dir / "layer_manifest.json").write_text(
            json.dumps({**manifest_core, "content_sha256": digest}, indent=2),
            encoding="utf-8",
        )
        rec = LayerRecord(
            name=name,
            parent=parent_name,
            mode=layer_mode,
            base_bid=int(base_bid),
            added_bids=added_bids,
            added_files=added_files,
            shadowed_bids=shadowed_bids,
            whiteout_paths=sorted(norm_whiteouts),
            layer_dir=str(dest_dir),
            content_sha256=digest,
        )
        self._layer_stack.append(rec)
        out = rec.to_dict()
        out["reused_blobs"] = reused_b
        out["encoded_files"] = enc_f
        return out

    def commit_layer(
        self,
        name: str,
        source_dir: str | Path | None = None,
        whiteout_paths: list[str] | None = None,
        layer_dir: str | Path | None = None,
        max_blocks: int = 20000,
        files: dict[str, str] | None = None,
    ) -> dict:
        """Build, mount, and optionally persist a stacked delta `.kvlayer` with file overrides and whiteouts."""
        if files is not None and source_dir is not None:
            raise ValueError("Pass either source_dir or files, not both.")
        tmp_stage: Path | None = None
        if files is not None:
            if not isinstance(files, dict):
                raise ValueError("files must be a mapping of relative paths to UTF-8 text.")
            tmp_stage = Path(tempfile.mkdtemp(prefix="kvhawk_layer_src_"))
            _materialize_inline_files(tmp_stage, files)
            source_dir = tmp_stage
        try:
            return self._commit_layer_impl(
                name=name,
                source_dir=source_dir,
                whiteout_paths=whiteout_paths,
                layer_dir=layer_dir,
                max_blocks=max_blocks,
            )
        finally:
            if tmp_stage is not None:
                shutil.rmtree(tmp_stage, ignore_errors=True)

    def _commit_layer_impl(
        self,
        name: str,
        source_dir: str | Path | None = None,
        whiteout_paths: list[str] | None = None,
        layer_dir: str | Path | None = None,
        max_blocks: int = 20000,
    ) -> dict:
        with self._wlock:
            t0 = time.perf_counter()
            clean_name = str(name).strip()
            if not clean_name or "/" in clean_name or "\\" in clean_name or ".." in clean_name:
                raise ValueError(f"Invalid layer name: {name!r}")
            if any(layer.name == clean_name for layer in self._layer_stack):
                raise ValueError(f"Layer {clean_name!r} is already mounted.")

            norm_whiteouts = sorted({
                str(p).strip().strip("/").replace("\\", "/")
                for p in (whiteout_paths or [])
                if str(p).strip()
            })

            src_root: Path | None = None
            if source_dir is not None:
                src_root = Path(source_dir).resolve()
                if not src_root.exists() or not src_root.is_dir():
                    raise FileNotFoundError(f"Layer source directory not found: {src_root}")
            if src_root is None and not norm_whiteouts:
                raise ValueError("commit_layer requires source_dir and/or whiteout_paths.")

            fw = IgnoreFirewall(src_root, block_secrets=self.secret_firewall_enabled) if src_root is not None else None
            cpu_entries: list[tuple[str, str, bytes, dict[str, Any] | None]] = []
            raw_chunks_gpu: list[tuple[str, int, int, str, list[int], str]] = []

            if src_root is not None:
                for fp, rel in _iter_repo_files(src_root, firewall=fw):
                    try:
                        raw_b = fp.read_bytes()
                    except OSError:
                        continue
                    if self._is_cpu_mode:
                        cpu_entries.append((rel, rel, raw_b, None))
                        if len(cpu_entries) >= max_blocks:
                            break
                    else:
                        fsha = sha256_bytes(raw_b)
                        txt = raw_b.decode("utf-8", errors="replace")
                        for ls, le, btxt, btoks in _chunk_file_lines(rel, txt, self.tok, self.block_size):
                            if self._secret_scanner is not None:
                                ok, btxt, kinds = self._secret_scanner.scan_chunk(btxt, policy=self.secret_policy)
                                if kinds:
                                    self.secrets_blocked_chunks += 1
                                if not ok:
                                    continue
                                if kinds and self.secret_policy == "redact":
                                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                            raw_chunks_gpu.append((rel, ls, le, btxt, btoks, fsha))
                            if len(raw_chunks_gpu) >= max_blocks:
                                break
                        if len(raw_chunks_gpu) >= max_blocks:
                            break

            parent_name = self._layer_stack[-1].name if self._layer_stack else None
            base_bid = self._allocate_layer_base_bid(clean_name)
            dest_dir = Path(layer_dir).resolve() if layer_dir is not None else (self._shard_root / "layers" / clean_name)
            shutil.rmtree(dest_dir, ignore_errors=True)
            dest_dir.mkdir(parents=True, exist_ok=True)

            added_bids: list[int] = []
            block_metas: list[dict] = []
            rel_to_bids: dict[str, list[int]] = {}
            encode_ms = 0.0
            added_files: list[str] = []
            layer_bms: list[BlockMeta] = []

            if not self._is_cpu_mode:
                added_files = sorted({ch[0] for ch in raw_chunks_gpu})
                shadow_targets = sorted(set(added_files) | set(norm_whiteouts))
                shadowed_bids = self._find_active_bids_for_paths(shadow_targets)
                if raw_chunks_gpu:
                    import stage25_flat_nvme_kv as S25

                    if self._overlay is None or self._cache is None:
                        raise RuntimeError("No base workspace indexed; call index_repo() first.")
                    tok_slices = [ch[4][: self.block_size] for ch in raw_chunks_gpu]
                    kv_global_pre, d_vecs, valid_lens, start_indices, encode_ms = self._encode_kv_chunks(tok_slices)
                    added_bids = S25.DynamicKVRepoOverlay.save_standalone_cartridge(
                        dest_dir,
                        self._cache.codecs,
                        kv_global_pre,
                        d_vecs,
                        valid_lens,
                        tok_slices,
                        base_bid=base_bid,
                        start_indices=start_indices,
                    )
                    texts_map = {str(bid): ch[3] for bid, ch in zip(added_bids, raw_chunks_gpu)}
                    (dest_dir / "block_texts.json").write_text(json.dumps(texts_map), encoding="utf-8")

                    cart_key = f"layer:{clean_name}"
                    mounted_bids, _ = self._overlay.mount_cartridge(cart_key, dest_dir)
                    if list(mounted_bids) != list(added_bids):
                        raise RuntimeError(f"Mounted layer block IDs mismatch for {clean_name!r}.")
                    self.next_bid = self._overlay.next_bid
                    for bid, (rel, ls, le, btxt, btoks, fsha) in zip(added_bids, raw_chunks_gpu):
                        bm = BlockMeta(
                            block_id=int(bid), rel_path=rel, line_start=ls, line_end=le,
                            text=btxt, token_ids=btoks, tok_set=set(btoks),
                            source=cart_key, namespace=self.default_namespace, file_sha256=fsha,
                        )
                        self.blocks[int(bid)] = bm
                        rel_to_bids.setdefault(rel, []).append(int(bid))
                        block_metas.append({"block_id": int(bid), "rel_path": rel, "line_start": ls, "line_end": le, "text": btxt})
                    self._add_ns_bids(self.default_namespace, added_bids)
                    layer_mode = "3bit_kv"
                else:
                    layer_mode = "whiteout"
            else:
                cart_key = f"layer:{clean_name}"
                te0 = time.perf_counter()
                layer_bms, i8_list, sc_list, _, reused_b, enc_f = self._encode_and_ingest_cpu(
                    cpu_entries,
                    start_bid=base_bid,
                    source_tag=cart_key,
                    namespace=self.default_namespace,
                )
                encode_ms = round((time.perf_counter() - te0) * 1000.0, 2)
                self.reused_blob_files += reused_b
                self.reencoded_files += enc_f
                if len(layer_bms) > max_blocks:
                    layer_bms = layer_bms[:max_blocks]
                    if i8_list:
                        i8_list = [i8_list[0][:max_blocks]]
                        sc_list = [sc_list[0][:max_blocks]]

                added_files = sorted({bm.rel_path for bm in layer_bms})
                shadow_targets = sorted(set(added_files) | set(norm_whiteouts))
                shadowed_bids = self._find_active_bids_for_paths(shadow_targets)

                for bm in layer_bms:
                    self.blocks[bm.block_id] = bm
                    self._lex_overlay[bm.block_id] = bm
                    added_bids.append(bm.block_id)
                    rel_to_bids.setdefault(bm.rel_path, []).append(bm.block_id)
                    raw_gm = self._last_graph_meta.get(bm.block_id, ((), (), (), ()))
                    dsyms, imps, refs = raw_gm[0], raw_gm[1], raw_gm[2]
                    inhs = raw_gm[3] if len(raw_gm) >= 4 else ()
                    block_metas.append({
                        "block_id": bm.block_id,
                        "rel_path": bm.rel_path,
                        "line_start": bm.line_start,
                        "line_end": bm.line_end,
                        "text": bm.text,
                        "file_sha256": bm.file_sha256,
                        "namespace": bm.namespace,
                        "symbol_name": bm.symbol_name,
                        "enclosing_scope": bm.enclosing_scope,
                        "ast_kind": bm.ast_kind,
                        "defined_symbols": list(dsyms),
                        "imports": list(imps),
                        "references": list(refs),
                        "inherits": list(inhs),
                    })
                if self._cpu_dense is not None and i8_list and added_bids:
                    self._cpu_dense.add_vectors(added_bids, i8_list[0], sc_list[0], is_base=False)
                    np.save(dest_dir / "dense_i8.npy", i8_list[0])
                    np.save(dest_dir / "dense_sc.npy", sc_list[0])
                if added_bids:
                    self._lex_mounts[cart_key] = list(added_bids)
                    self._add_ns_bids(self.default_namespace, added_bids)
                layer_mode = (self.mode if layer_bms else "whiteout")

            self._register_layer_file_bids(rel_to_bids)
            tomb_ms = self._tombstone_bids(shadowed_bids)
            if self._is_cpu_mode and layer_bms:
                self._sym_graph.add_blocks(layer_bms, self._last_graph_meta, self.tombstones)
                for bm, mdict in zip(layer_bms, block_metas):
                    mdict["edge_ids"] = list(bm.edge_ids)

            manifest_core = {
                "schema": KVLAYER_SCHEMA,
                "name": clean_name,
                "parent": parent_name,
                "mode": layer_mode,
                "base_bid": int(base_bid),
                "added_bids": [int(b) for b in added_bids],
                "added_files": added_files,
                "whiteout_paths": norm_whiteouts,
                "block_metas": block_metas,
            }
            digest = compute_layer_digest(manifest_core, dest_dir)
            manifest_full = {**manifest_core, "content_sha256": digest}
            (dest_dir / "layer_manifest.json").write_text(json.dumps(manifest_full, indent=2), encoding="utf-8")

            rec = LayerRecord(
                name=clean_name,
                parent=parent_name,
                mode=layer_mode,
                base_bid=int(base_bid),
                added_bids=added_bids,
                added_files=added_files,
                shadowed_bids=shadowed_bids,
                whiteout_paths=norm_whiteouts,
                layer_dir=str(dest_dir),
                content_sha256=digest,
            )
            self._layer_stack.append(rec)
            out = rec.to_dict()
            out["encode_ms"] = encode_ms
            out["tombstone_ms"] = tomb_ms
            out["commit_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return out

    def load_layer(self, layer_dir: str | Path, verify: bool = True) -> dict:
        """Verify and stack a saved `.kvlayer` bundle onto this workspace without re-encoding."""
        with self._wlock:
            t0 = time.perf_counter()
            lpath = Path(layer_dir).resolve()
            manifest_p = lpath / "layer_manifest.json"
            if not manifest_p.is_file():
                raise FileNotFoundError(f"Missing layer_manifest.json in {lpath}")

            raw = json.loads(manifest_p.read_text(encoding="utf-8"))
            if raw.get("schema") != KVLAYER_SCHEMA:
                raise ValueError(f"Unsupported .kvlayer schema {raw.get('schema')!r}; expected {KVLAYER_SCHEMA!r}.")

            expected_sha = str(raw.get("content_sha256", ""))
            manifest_core = {k: v for k, v in raw.items() if k != "content_sha256"}
            actual_sha = compute_layer_digest(manifest_core, lpath)
            if verify and (not expected_sha or actual_sha != expected_sha):
                raise ValueError(f"Layer checksum mismatch for {lpath}: expected {expected_sha}, got {actual_sha}")

            clean_name = str(raw["name"]).strip()
            if not clean_name or "/" in clean_name or "\\" in clean_name or ".." in clean_name:
                raise ValueError(f"Invalid layer name in manifest: {raw.get('name')!r}")
            if any(layer.name == clean_name for layer in self._layer_stack):
                raise ValueError(f"Layer {clean_name!r} is already mounted.")

            block_metas = list(raw.get("block_metas", []))
            added_files = sorted({str(p) for p in raw.get("added_files", [])})
            norm_whiteouts = sorted({
                str(p).strip().strip("/").replace("\\", "/")
                for p in raw.get("whiteout_paths", [])
                if str(p).strip()
            })
            manifest_bids = [int(b) for b in raw.get("added_bids", [])]
            if any(b in self.blocks for b in manifest_bids):
                raise ValueError(f"Block ID collision while loading layer {clean_name!r}.")

            shadow_targets = sorted(set(added_files) | set(norm_whiteouts))
            shadowed_bids = self._find_active_bids_for_paths(shadow_targets)
            parent_name = self._layer_stack[-1].name if self._layer_stack else raw.get("parent")
            cart_key = f"layer:{clean_name}"
            rel_to_bids: dict[str, list[int]] = {}
            added_bids: list[int] = []
            loaded_bms: list[BlockMeta] = []

            if not self._is_cpu_mode and block_metas:
                if not (lpath / "cartridge_meta.json").exists():
                    raise ValueError(
                        f"Cannot load lexical-only layer {clean_name!r} with blocks into {self.mode} workspace; "
                        "missing 3-bit KV shards (cartridge_meta.json)."
                    )
                if self._overlay is None:
                    raise RuntimeError("No base workspace indexed; call index_repo() first.")
                meta_by_bid = {int(m["block_id"]): m for m in block_metas}
                mounted_bids, _ = self._overlay.mount_cartridge(cart_key, lpath)
                self.next_bid = self._overlay.next_bid
                cart = self._overlay.cartridges[cart_key]
                for bid, tl in zip(mounted_bids, cart["tok_lists"]):
                    meta = meta_by_bid.get(int(bid), {})
                    rel = str(meta.get("rel_path", f"{clean_name}#{bid}"))
                    ls = int(meta.get("line_start", 1))
                    le = int(meta.get("line_end", 1))
                    btxt = str(meta.get("text", f"[{cart_key} block={bid}]"))
                    self.blocks[int(bid)] = BlockMeta(
                        block_id=int(bid), rel_path=rel, line_start=ls, line_end=le,
                        text=btxt, token_ids=tl, tok_set=set(tl),
                        source=cart_key, namespace=str(meta.get("namespace", self.default_namespace)),
                    )
                    rel_to_bids.setdefault(rel, []).append(int(bid))
                    added_bids.append(int(bid))
                self._add_ns_bids(self.default_namespace, added_bids)
                active_mode = "3bit_kv"
            else:
                loaded_bms: list[BlockMeta] = []
                loaded_graph_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
                for meta in block_metas:
                    bid = int(meta["block_id"])
                    rel = str(meta["rel_path"])
                    ls = int(meta.get("line_start", 1))
                    le = int(meta.get("line_end", 1))
                    btxt = str(meta.get("text", ""))
                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                    bm = BlockMeta(
                        block_id=bid, rel_path=rel, line_start=ls, line_end=le,
                        text=btxt, token_ids=btoks, tok_set=set(btoks),
                        source=cart_key,
                        namespace=str(meta.get("namespace", self.default_namespace)),
                        file_sha256=str(meta.get("file_sha256", "")),
                        symbol_name=str(meta.get("symbol_name", "")),
                        enclosing_scope=str(meta.get("enclosing_scope", "")),
                        ast_kind=str(meta.get("ast_kind", "")),
                    )
                    self.blocks[bid] = bm
                    self._lex_overlay[bid] = bm
                    loaded_bms.append(bm)
                    loaded_graph_meta[bid] = (
                        tuple(str(s) for s in meta.get("defined_symbols", ())),
                        tuple(str(s) for s in meta.get("imports", ())),
                        tuple(str(s) for s in meta.get("references", ())),
                    )
                    rel_to_bids.setdefault(rel, []).append(bid)
                    added_bids.append(bid)

                if self._cpu_dense is not None and loaded_bms:
                    di8_p = lpath / "dense_i8.npy"
                    dsc_p = lpath / "dense_sc.npy"
                    if di8_p.is_file() and dsc_p.is_file():
                        d_i8 = np.load(di8_p)
                        d_sc = np.load(dsc_p)
                        if d_i8.shape[0] == len(loaded_bms) and d_i8.shape[1] == self._cpu_dense.dim:
                            self._cpu_dense.add_vectors(added_bids, d_i8, d_sc, is_base=False)
                        else:
                            self._cpu_dense.add_texts(added_bids, [bm.text for bm in loaded_bms], is_base=False)
                    else:
                        self._cpu_dense.add_texts(added_bids, [bm.text for bm in loaded_bms], is_base=False)
                if added_bids:
                    self._lex_mounts[cart_key] = list(added_bids)
                    self._add_ns_bids(self.default_namespace, added_bids)
                active_mode = raw.get("mode", self.mode if added_bids else "whiteout")

            self._register_layer_file_bids(rel_to_bids)
            tomb_ms = self._tombstone_bids(shadowed_bids)
            if self._is_cpu_mode and loaded_bms:
                self._sym_graph.add_blocks(loaded_bms, loaded_graph_meta, self.tombstones)

            rec = LayerRecord(
                name=clean_name,
                parent=parent_name,
                mode=str(active_mode),
                base_bid=int(raw.get("base_bid", added_bids[0] if added_bids else 0)),
                added_bids=added_bids,
                added_files=added_files,
                shadowed_bids=shadowed_bids,
                whiteout_paths=norm_whiteouts,
                layer_dir=str(lpath),
                content_sha256=actual_sha,
            )
            self._layer_stack.append(rec)
            out = rec.to_dict()
            out["verified"] = bool(verify)
            out["tombstone_ms"] = tomb_ms
            out["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return out

    def pop_layer(self, name: str | None = None) -> dict:
        """Rollback the top overlay layer (LIFO), unmounting its blocks and restoring shadowed paths."""
        with self._wlock:
            t0 = time.perf_counter()
            if not self._layer_stack:
                raise RuntimeError("Layer stack is empty; nothing to pop.")
            top = self._layer_stack[-1]
            if name is not None and str(name).strip() != top.name:
                raise ValueError(f"LIFO rollback required: requested {name!r}, top layer is {top.name!r}.")

            rec = self._layer_stack.pop()
            cart_key = f"layer:{rec.name}"
            if not self._is_cpu_mode and self._overlay is not None and cart_key in self._overlay.cartridges:
                self._overlay.unmount_cartridge(cart_key)
            self._lex_mounts.pop(cart_key, None)

            added_set = {int(b) for b in rec.added_bids}
            if self._cpu_dense is not None and added_set:
                self._cpu_dense.remove_bids(list(added_set))
            for bid in added_set:
                self._lex_overlay.pop(bid, None)
                self.blocks.pop(bid, None)
                self.tombstones.discard(bid)
            self._remove_ns_bids(added_set)
            if added_set:
                self._sym_graph.remove_bids(added_set)
            for rel in rec.added_files:
                rem = [b for b in self.file_to_bids.get(rel, []) if b not in added_set]
                if rem:
                    self.file_to_bids[rel] = rem
                else:
                    self.file_to_bids.pop(rel, None)

            untomb_ms = self._untombstone_bids(rec.shadowed_bids)
            return {
                "popped_layer": rec.name,
                "unmounted_blocks": len(rec.added_bids),
                "restored_blocks": len(rec.shadowed_bids),
                "untombstone_ms": untomb_ms,
                "remaining_layers": [layer.name for layer in self._layer_stack],
                "pop_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def sync_git_state(self, allow_background_compact: bool = True) -> dict:
        """Synchronize commit-SHA pinned base/branch `.kvlayer` stack to current git HEAD."""
        return self._git_mgr.sync_git_state(self, allow_background_compact=allow_background_compact)

    def compact_base(self) -> dict:
        """Flatten active layers + tombstone deletions into a fresh mmap base pinned at current HEAD SHA."""
        with self._wlock:
            if self.repo_path is None or not self._is_cpu_mode:
                return {"compacted": False}
            t0 = time.perf_counter()
            root = self.repo_path
            preserved_mounts = [
                (m_name, self._mount_namespaces.get(m_name, m_name))
                for m_name in sorted(self._lex_mounts.keys())
                if not m_name.startswith("layer:")
            ]
            # Wait: collect mount source paths? Currently mounts come from mount_repo paths if recorded; preserve blobs cleanly
            if self._persist_dir is not None:
                man_p = self._persist_dir / "cache_manifest.json"
                if man_p.is_file():
                    man_p.unlink()
            cur_sha = git_head_sha(root) if (self.git_layers_enabled and is_git_repo(root)) else None
            was_watch = self._watcher is not None and self._watcher.active
            if cur_sha is not None:
                self._git_mgr.reset(base_sha=cur_sha)
            self.index_repo(root, _keep_watcher=was_watch)
            if cur_sha is not None:
                self._git_mgr.reset(base_sha=cur_sha)
            self._git_mgr.compaction_count += 1
            if was_watch and (self._watcher is None or not self._watcher.active):
                self.start_watcher()
            return {
                "compacted": True,
                "base_commit_sha": cur_sha,
                "compaction_count": self._git_mgr.compaction_count,
                "n_blocks": len(self.blocks),
                "tombstoned_blocks": len(self.tombstones),
                "compact_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def start_watcher(self):
        with self._wlock:
            if self.repo_path is None or not self.repo_path.is_dir():
                return
            if self._watcher is None:
                self._watcher = WorkspaceWatcher(self, self.repo_path, debounce_ms=self.debounce_ms)
            self._watcher.start()

    def stop_watcher(self):
        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None

    def stats(self) -> dict:
        with self._rlock:
            carts = sorted(
                set(self._lex_mounts.keys())
                | set(self._image_mounts.keys())
                | (set(self._overlay.cartridges.keys()) if self._overlay else set())
            )
            n_total = len(self.blocks)
            n_tomb_active = sum(1 for tb in self.tombstones if tb in self.blocks)
            return {
                "mode": self.mode,
                "device": self.device_str,
                "repo_path": str(self.repo_path) if self.repo_path else None,
                "n_files": len([f for f, bs in self.file_to_bids.items() if any(b not in self.tombstones for b in bs)]),
                "n_blocks": n_total,
                "active_blocks": max(0, n_total - n_tomb_active),
                "tombstoned_blocks": len(self.tombstones),
                "mounted_cartridges": carts,
                "namespaces": self.list_namespaces(),
                "layers": self.list_layers(),
                "dense_model": self.dense_model,
                "dense_max_tokens": int(self.dense_max_tokens),
                "dense_backend": ("onnx_int8" if (self._embedder and not self._embedder.is_hash_test) else (self.dense_model or "none")),
                "reranker_model": self._reranker.model_id if (self._reranker is not None and self._reranker.is_available) else None,
                "reranker_active": bool(self._reranker is not None and self._reranker.is_available),
                "selector_adapter": self.selector_adapter,
                "selector_adapter_loaded": bool(self._selector_adapter_loaded),
                "persist_dir": str(self._persist_dir) if self._persist_dir else None,
                "loaded_from_mmap": self.loaded_from_mmap,
                "cold_reload_ms": self.cold_reload_ms,
                "reencoded_files": self.reencoded_files,
                "reused_blob_files": self.reused_blob_files,
                "base_commit_sha": self._git_mgr.base_commit_sha,
                "git_head_sha": self._git_mgr.active_branch_sha,
                "git_swaps": self._git_mgr.swap_count,
                "git_compactions": self._git_mgr.compaction_count,
                "secrets_blocked_files": self.secrets_blocked_files,
                "secrets_blocked_chunks": self.secrets_blocked_chunks,
                "ast_chunking": self.ast_chunking,
                "ast_parsed_files": self.ast_parsed_files,
                "n_symbols": self._sym_graph.symbol_count,
                "n_graph_edges": self._sym_graph.n_edges,
                "watcher_active": bool(self._watcher and self._watcher.active),
                "watcher_stats": self._watcher.stats() if self._watcher is not None else None,
                "store_stats": self._store.stats() if self._store is not None else None,
            }

    def close(self):
        self.stop_watcher()
        with self._wlock:
            if self._store is not None:
                self._store.close()
                self._store = None
            if self._lex_tlb is not None:
                self._lex_tlb.close()
                self._lex_tlb = None
            self._mount_tlbs.close()
            if self._cpu_dense is not None:
                self._cpu_dense.clear()
            self._sym_graph.clear()
            self.blocks.clear()
            self._lex_overlay.clear()
            self._lex_mounts.clear()
            self._image_mounts.clear()
            self._mount_namespaces.clear()
            self._ns_to_bids.clear()
            for td in self._temp_dirs:
                shutil.rmtree(td, ignore_errors=True)
            self._temp_dirs.clear()
            if self._owns_shard_dir:
                shutil.rmtree(self._shard_root, ignore_errors=True)
