"""KVHawk System-1 Workspace Controller (Zero-PyTorch ONNX/mmap CPU + 3-Bit KV Triton GPU)."""
from __future__ import annotations

import fnmatch
import importlib.util
import json
import math
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .ann_index import (
    IvfInt8Index,
    Level0CentroidRouter,
    build_l0_tokbits_from_texts,
    extract_cartridge_l0_centroids,
    load_l0_centroids,
    load_l0_tokbits,
    save_l0_tokbits,
)
from .native_ingest import extract_exact_symbol_hash_ids
from .ast_chunker import (
    HAS_TREE_SITTER,
    AstChunk,
    chunk_file_ast,
    format_ast_breadcrumb,
    format_chunk_header,
    prepend_ast_breadcrumb,
)
from .ast_skeleton import estimate_tokens, pack_spans_skeleton
from .retrieval_rrf import (
    classify_retrieval_domain,
    parse_query_fastpath_signals,
    route_retrieval_experts,
    rrf_fuse_ranked_lists,
)
from .session_delta import SessionDeltaCursor, load_miss_calibrated_weights
from .scopes import load_repo_scopes, path_matches_scopes
from .firewall import (
    DEFAULT_MAX_DATA_BLOB_BYTES,
    IgnoreFirewall,
    InlineSecretScanner,
    is_oversized_data_blob,
)
from .git_layers import (
    GitLayerManager,
    _resolve_git_dirs_pure,
    git_diff_since,
    git_head_sha,
    git_worktree_status,
    is_git_repo,
    read_git_head_sha_pure,
)
from .images import KVImageStore
from .json_grammar import JsonSelectorGrammar
from .kv_context_api import (
    TombstoneErratumEntry,
    build_kvlayer_erratum,
    extract_replacement_summary,
)
from .layers import KVLAYER_SCHEMA, LayerRecord, compute_layer_digest, layer_base_bid
from .system1_contracts import DEFAULT_MAX_ERRATUM_TOKENS, ErratumMode, ErratumPayload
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
    has_local_onnx_model,
    resolve_onnx_model_spec,
    resolve_reranker_model_spec,
)
from .colbert_reranker import (
    DEFAULT_CACHE_FILENAME,
    ColBertCodeReranker,
    default_colbert_cache_path,
)
from .lean_colbert_reranker import (
    DEFAULT_LEAN_CACHE_FILENAME,
    DEFAULT_LEAN_FP16_CACHE_FILENAME,
    ColBertLeanReranker,
    default_lean_colbert_cache_path,
)
from .onnx_reranker import (
    ONNX_RERANKER_PRESETS,
    OnnxCrossEncoderReranker as Step1OnnxReranker,
    _PRESET_ALIASES,
    blend_rerank_scores,
    create_onnx_reranker,
    env_reranker_spec,
    format_rerank_candidate,
    is_colbert_reranker_spec,
    is_lean_colbert_reranker_spec,
    is_reranker_available,
    reranker_model_label,
    resolve_onnx_reranker_spec,
    score_reranker_pairs,
)
from .symbol_graph import SymbolGraphIndex, _is_test_block
from .tlb import MultiMmapTLB, NumpyTokenTLB, decode_composite_bid, encode_composite_bid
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
_DOC_OR_DATA_EXTS = (
    ".md", ".mdx", ".markdown", ".rst", ".txt", ".json", ".jsonl",
    ".csv", ".tsv", ".log", ".adoc", ".org", ".tex", ".man",
)
_DOC_OR_TUTORIAL_DIRS = frozenset({
    "documentation", "docs", "doc", "tutorials", "tutorial",
    "examples", "example", "abi", "man", "pydoc_data", "samples", "sample",
})
_DOC_OR_BUILD_BASENAMES = frozenset({
    "readme", "changes", "changelog", "license", "licence", "copying", "notice",
    "authors", "maintainers", "credits", "news", "todo", "history", "contributing",
    "code_of_conduct", "security", "makefile", "gnumakefile", "kbuild", "kconfig",
    "cmakelists.txt", "doxyfile",
})
_DOC_OR_BUILD_PREFIXES = (
    "readme.", "readme-", "readme_", "changes.", "changelog.", "license.", "licence.", "copying.", "makefile.",
)
_HEADER_ONLY_EXTS = (".h", ".hpp", ".hh", ".hxx", ".pyi")
_IMPL_CODE_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu", ".py", ".go", ".rs", ".ts", ".tsx", ".js", ".jsx", ".java", ".lean")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")
_CAMEL_TRANS_RE = re.compile(r"[a-z][A-Z]|[A-Z]{2,}[a-z]")
_CODE_IDENT_RE = re.compile(
    r"(?:_|::|->|\(\)|^0x[0-9a-fA-F]+$|[a-z][A-Z]|[A-Z]{2,}[a-z]|"
    r"[a-zA-Z0-9]+\.(?:py|c|h|cc|cpp|hpp|rs|go|ts|tsx|js|jsx|java|sh|yaml|yml|json|toml)$)"
)
_GENERIC_PATH_WORDS = frozenset({
    "file", "files", "code", "data", "state", "type", "types", "using", "used",
    "before", "after", "across", "single", "between", "within", "during", "system",
    "layer", "engine", "runtime", "server", "client", "library", "standard", "target",
    "model", "models", "object", "objects", "value", "values", "method", "function",
    "class", "struct", "process", "handle", "manage", "apply", "append", "determine",
    "enforce", "capture", "reduce", "create", "creating", "modify", "modifying",
    "finish", "active", "pending", "remaining", "desired", "candidate", "new",
})


def _is_doc_or_tutorial_path(rel_path: str) -> bool:
    """Classify documentation, README, ABI specs, tutorials, examples, and build-meta paths."""
    p = str(rel_path or "").replace("\\", "/").lstrip("./").strip()
    if not p:
        return False
    low = p.lower()
    if low.endswith(_DOC_OR_DATA_EXTS):
        return True
    parts = [seg for seg in low.split("/") if seg]
    if not parts:
        return False
    base = parts[-1]
    if base in _DOC_OR_BUILD_BASENAMES or base.startswith(_DOC_OR_BUILD_PREFIXES):
        return True
    for seg in parts[:-1]:
        if seg in _DOC_OR_TUTORIAL_DIRS:
            return True
    return False


def _split_identifier_pieces(text: str) -> list[str]:
    """Split a path or identifier into lowercase sub-words across `/`, `_`, `-`, `.`, and CamelCase."""
    out: list[str] = []
    for chunk in re.findall(r"[A-Za-z0-9]+", str(text or "")):
        if _CAMEL_TRANS_RE.search(chunk):
            for sub in _CAMEL_SPLIT_RE.findall(chunk):
                if len(sub) >= 2:
                    out.append(sub.lower())
        elif len(chunk) >= 2:
            out.append(chunk.lower())
    return out


def _extract_query_initialisms(query_words: list[str]) -> list[str]:
    """Extract contiguous 3- and 4-word initialisms from NL query words (e.g. 'access control lists' -> 'acl')."""
    words = [w.lower() for w in query_words if w and w[0].isalpha()]
    if len(words) < 3:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for span in (3, 4):
        for i in range(0, len(words) - span + 1):
            acr = "".join(words[j][0] for j in range(i, i + span))
            if acr not in _NL_STOPWORDS and acr not in _GENERIC_PATH_WORDS and acr not in seen:
                seen.add(acr)
                out.append(acr)
    return out


def _code_path_symbol_overlap(query_words: list[str], rel_path: str, sym_name: str = "", scope_name: str = "") -> float:
    """Compute zero-latency lexical/stem/initialism overlap between NL query terms and code path/symbol sub-tokens."""
    if not query_words or not rel_path:
        return 0.0
    q_terms = [w.lower() for w in query_words if len(w) >= 3 and w.lower() not in _GENERIC_PATH_WORDS]
    if not q_terms:
        return 0.0
    p_pieces = set(_split_identifier_pieces(rel_path))
    s_pieces = set(_split_identifier_pieces(sym_name)) | set(_split_identifier_pieces(scope_name))
    all_pieces = p_pieces | s_pieces
    if not all_pieces:
        return 0.0
    hits = 0.0
    for qw in q_terms:
        if qw in all_pieces:
            hits += 1.0 if qw in p_pieces else 0.75
            continue
        q_stem = qw[:5] if len(qw) >= 6 else (qw[:4] if len(qw) >= 5 else qw)
        if len(q_stem) >= 4:
            matched = False
            for piece in all_pieces:
                if len(piece) >= 3 and (piece.startswith(q_stem) or qw.startswith(piece) and len(piece) >= 4):
                    hits += 0.7 if piece in p_pieces else 0.55
                    matched = True
                    break
            if matched:
                continue
    # Match contiguous 3/4-word initialisms (e.g. 'access control lists' -> 'acl', 'write ahead log' -> 'wal')
    for acr in _extract_query_initialisms(query_words):
        if acr in p_pieces:
            hits += 1.15
        elif acr in s_pieces:
            hits += 0.80
    return min(1.0, hits / max(2.5, min(6.0, float(len(q_terms)))))


def _expand_nl_stems(words: list[str]) -> list[str]:
    """Expand English inflected NL query terms to base morphological roots for exact-token TLB matching."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(w: str):
        wl = w.lower()
        if len(wl) >= 3 and wl not in _NL_STOPWORDS and wl not in seen:
            seen.add(wl)
            out.append(wl)

    for raw in words:
        w = raw.lower()
        _add(w)
        if len(w) <= 4:
            continue
        if w.endswith("ies") and len(w) > 5:
            _add(w[:-3] + "y")
        elif w.endswith("ches") or w.endswith("shes") or w.endswith("xes"):
            _add(w[:-2])
        elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
            _add(w[:-1])
        if w.endswith("ation") and len(w) > 7:
            _add(w[:-5])
            _add(w[:-5] + "e")
        elif w.endswith("tion") and len(w) > 6:
            _add(w[:-4])
            _add(w[:-3])
        elif w.endswith("ing") and len(w) > 6:
            stem = w[:-3]
            _add(stem)
            _add(stem + "e")
            if len(stem) >= 4 and stem[-1] == stem[-2]:
                _add(stem[:-1])
        elif w.endswith("ed") and len(w) > 5:
            stem = w[:-2]
            _add(stem)
            _add(stem + "e")
            if len(stem) >= 4 and stem[-1] == stem[-2]:
                _add(stem[:-1])
        elif w.endswith("al") and len(w) > 6:
            _add(w[:-2])
        elif w.endswith("ers") and len(w) > 6:
            _add(w[:-3])
            _add(w[:-2])
        for pfx in ("sub", "multi", "micro", "macro", "auto", "inter", "intra"):
            if w.startswith(pfx) and len(w) - len(pfx) >= 4:
                tail = w[len(pfx) :]
                _add(tail)
                if tail.endswith("s") and len(tail) >= 4:
                    _add(tail[:-1])
                elif tail.endswith("ing") and len(tail) > 6:
                    _add(tail[:-3])
                    _add(tail[:-3] + "e")
    return out


def _code_body_coverage(query_words: list[str], rel_path: str, sym_name: str, body_text: str) -> float:
    """Compute fast distinct query-term stem coverage across split CamelCase/snake_case code body tokens."""
    if not query_words or not body_text:
        return 0.0
    q_terms = [w.lower() for w in query_words if len(w) >= 3 and w.lower() not in _GENERIC_PATH_WORDS]
    if not q_terms:
        return 0.0
    raw = body_text
    if raw.startswith("/* === FILE:"):
        nl = raw.find("\n")
        raw = raw[nl + 1 :] if nl >= 0 else raw
    pieces = set(_split_identifier_pieces(f"{rel_path} {sym_name} {raw[:1800]}"))
    if not pieces:
        return 0.0
    matched_w = 0.0
    for qw in q_terms:
        if qw in pieces:
            matched_w += 1.0
            continue
        q_stem = qw[:5] if len(qw) >= 6 else (qw[:4] if len(qw) >= 5 else qw)
        if len(q_stem) >= 4:
            for pc in pieces:
                if len(pc) >= 4 and (pc.startswith(q_stem) or (len(qw) >= 5 and qw.startswith(pc))):
                    matched_w += 0.75
                    break
    return min(1.0, matched_w / max(3.0, float(len(q_terms))))


_EXACT_ANCHOR_CAPS_RE = re.compile(r"\b[A-Z][A-Z0-9_]{5,}\b")
_EXACT_ANCHOR_SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){2,}\b")

_C_CPP_SOURCE_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".hxx")
_C_CPP_IMPL_EXTS = (".c", ".cc", ".cpp", ".cxx")
_C_INCLUDE_LINE_RE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)', re.M)
_KERNEL_INCLUDE_PREFIXES = ("linux/", "drm/", "uapi/", "acpi/", "asm/", "scsi/", "net/", "sound/", "video/")
_C_BOILERPLATE_HEADERS = frozenset({
    "types.h", "kernel.h", "errno.h", "stddef.h", "stdint.h", "stdlib.h",
    "stdio.h", "string.h", "module.h", "init.h", "slab.h", "compiler.h",
    "bug.h", "export.h", "printk.h", "bitops.h", "atomic.h", "spinlock.h",
    "mutex.h", "rcupdate.h", "err.h", "list.h",
})


def _compact_one_line_snippet(text: str, symbol_name: str = "", max_chars: int = 140) -> str:
    """Return a crisp single-line code signature/preview capped to `max_chars`."""
    raw = str(text or "")
    if not raw:
        return ""
    lines = raw.splitlines()
    if lines and lines[0].lstrip().startswith("/* === FILE:"):
        lines = lines[1:]
    sym = str(symbol_name or "").strip()
    chosen = ""
    first_nonempty = ""
    first_code = ""
    for ln in lines:
        s = " ".join(ln.split())
        if not s:
            continue
        if not first_nonempty:
            first_nonempty = s
        is_comment_or_inc = (
            s.startswith(("/*", "*/", "*", "//", "#include", "#pragma"))
            or (s.startswith("#") and not s.startswith("#define"))
        )
        if not is_comment_or_inc:
            if not first_code:
                first_code = s
            if sym and sym in s:
                chosen = s
                break
    if not chosen:
        chosen = first_code or first_nonempty
    if not chosen:
        return ""
    cap = max(16, int(max_chars))
    if len(chosen) > cap:
        chosen = chosen[: cap - 3].rstrip() + "..."
    return chosen


def _extract_exact_code_anchors(query: str) -> list[str]:
    """Extract rare exact-code anchors (`ALL_CAPS_MACRO` with `_` or `multi_underscore_ident`)."""
    q = str(query or "")
    anchors: list[str] = []
    seen: set[str] = set()
    for m in _EXACT_ANCHOR_CAPS_RE.finditer(q):
        tok = m.group(0)
        if "_" in tok and tok not in seen:
            seen.add(tok)
            anchors.append(tok)
    for m in _EXACT_ANCHOR_SNAKE_RE.finditer(q):
        tok = m.group(0)
        if tok not in seen:
            seen.add(tok)
            anchors.append(tok)
    return anchors


def _parse_c_include_directives(header_text: str) -> list[tuple[str, str]]:
    """Extract ordered `(kind, include_path)` directives from C/C++ source header text."""
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _C_INCLUDE_LINE_RE.finditer(header_text):
        q_inc = m.group(1)
        a_inc = m.group(2)
        if q_inc:
            key = ("local", q_inc.strip())
        elif a_inc:
            key = ("system", a_inc.strip())
        else:
            continue
        if key[1] and key not in seen:
            seen.add(key)
            out.append(key)
    return out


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
    _piece_cache: dict[str, tuple[int, ...]] = {}

    @classmethod
    def encode_with_pieces(cls, text: str) -> list[int]:
        ids: list[int] = []
        cache = cls._piece_cache
        for tok_s in _TOKEN_RE.findall(text):
            cached = cache.get(tok_s)
            if cached is not None:
                ids.extend(cached)
                continue
            pieces_out: list[int] = [(zlib.crc32(tok_s.encode("utf-8")) % 262130) + 10]
            has_under = "_" in tok_s
            has_camel = bool(_CAMEL_TRANS_RE.search(tok_s))
            if has_under or has_camel:
                tok_low = tok_s.lower()
                emitted: set[str] = {tok_s}
                parts = tok_s.split("_") if has_under else [tok_s]
                for part in parts:
                    if not part:
                        continue
                    is_camel_part = bool(_CAMEL_TRANS_RE.search(part))
                    sub_list = _CAMEL_SPLIT_RE.findall(part) if is_camel_part else [part]
                    for sub in sub_list:
                        sl = sub.lower()
                        min_len = 3 if (is_camel_part and not has_under) else 2
                        if len(sl) >= min_len and sl != tok_low and sl not in emitted:
                            if is_camel_part and not has_under and sl in _NL_STOPWORDS:
                                continue
                            emitted.add(sl)
                            pieces_out.append((zlib.crc32(sl.encode("utf-8")) % 262130) + 10)
            tup = tuple(pieces_out)
            if len(cache) >= 65536:
                cache.clear()
            cache[tok_s] = tup
            ids.extend(tup)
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
    max_data_blob_bytes: int | None = None,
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
            blob_cap = (
                int(max_data_blob_bytes)
                if max_data_blob_bytes is not None
                else (
                    firewall.max_data_blob_bytes
                    if firewall is not None and firewall.skip_generated
                    else (DEFAULT_MAX_DATA_BLOB_BYTES if firewall is None else 0)
                )
            )
            if blob_cap > 0 and is_oversized_data_blob(name, sz, max_bytes=blob_cap):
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
        dst.write_bytes(str(content).encode("utf-8"))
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
    related_headers: list[dict[str, Any]] | None = None,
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
    if related_headers:
        hdr_paths = [str(rh.get("rel_path", "")).strip() for rh in related_headers if rh.get("rel_path")]
        if hdr_paths:
            rh_line = f"<related_headers>{', '.join(hdr_paths)}</related_headers>"
            if budget is None or used + _approx_token_count(rh_line) <= budget:
                parts.append(rh_line)
                used += _approx_token_count(rh_line)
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
        self._l0_router = Level0CentroidRouter(dim=self.dim)
        self._mount_embedders: dict[tuple[str, int], OnnxInt8Embedder] = {}

    def clear(self) -> None:
        self._ivf.close()
        for entry in list(self._mounts.values()):
            ann = entry.get("ann")
            if ann is not None:
                ann.close()
        self._mounts.clear()
        self._l0_router.clear()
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
        namespaces: Iterable[str] | None = None,
        img_dir: Path | None = None,
        model_id: str | None = None,
        max_tokens: int | None = None,
        shard_id: int | None = None,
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
        ns_str = str(namespace or "default")
        ns_set = {str(x) for x in namespaces if str(x)} if namespaces is not None else {ns_str}
        if ns_str:
            ns_set.add(ns_str)

        # Register lightweight Level-0 routing centroids (K_sub <= 32, <48 KB/cartridge!) + optional 32 KB token bitset
        l0_c: np.ndarray | None = None
        l0_tb: np.ndarray | None = None
        if img_dir is not None:
            l0_c = load_l0_centroids(img_dir)
            tb_loaded = load_l0_tokbits(img_dir)
            if tb_loaded is not None:
                l0_tb = tb_loaded[0]
        if l0_c is None and ann is not None and ann.centroids.shape[0] > 0:
            l0_c = extract_cartridge_l0_centroids(ann.centroids, k_sub=32, seed=42)
        elif l0_c is None and n_rows > 0:
            sample_n = min(n_rows, 2048)
            samp = IvfInt8Index._dequant_normalize(dense_i8[:sample_n], dense_sc[:sample_n])
            l0_c = extract_cartridge_l0_centroids(samp, k_sub=min(16, sample_n), seed=42)
        if l0_c is not None and l0_c.shape[0] > 0:
            self._l0_router.register_shard(name, l0_c, namespace=ns_str, tokbits=l0_tb)

        self._mounts[name] = {
            "start_bid": int(start_bid),
            "end_bid": int(start_bid) + n_rows,
            "n_rows": n_rows,
            "namespace": ns_str,
            "namespaces": ns_set,
            "shard_id": int(shard_id) if shard_id is not None else None,
            "img_dir": Path(img_dir) if img_dir is not None else None,
            "i8": dense_i8,
            "sc": dense_sc,
            "dim": m_dim,
            "model_id": m_model,
            "max_tokens": m_max_t,
            "ann": ann,
        }

    def close_mount_mmap(self, mount_name: str) -> bool:
        """Close open dense/IVF mmaps for `mount_name` while keeping its tiny Level-0 centroids resident."""
        entry = self._mounts.get(str(mount_name))
        if entry is None or entry.get("img_dir") is None:
            return False
        closed = False
        ann = entry.get("ann")
        if ann is not None:
            ann.close()
            entry["ann"] = None
            closed = True
        if entry.get("i8") is not None:
            entry["i8"] = None
            entry["sc"] = None
            closed = True
        return closed

    def ensure_mount_open(self, mount_name: str) -> dict[str, Any] | None:
        entry = self._mounts.get(str(mount_name))
        if entry is None:
            return None
        if entry.get("ann") is not None or entry.get("i8") is not None:
            return entry
        img_dir = entry.get("img_dir")
        n_rows = int(entry.get("n_rows", 0))
        m_dim = int(entry.get("dim", self.dim))
        if img_dir is not None and n_rows > 0:
            if all((img_dir / fn).is_file() for fn in _ANN_FILES):
                try:
                    cand = IvfInt8Index.load_mmap(img_dir)
                    if cand.dim == m_dim and cand._n_base == n_rows:
                        entry["ann"] = cand
                        return entry
                    cand.close()
                except Exception:
                    pass
            di8_p = img_dir / "dense_i8.bin"
            dsc_p = img_dir / "dense_sc.bin"
            if di8_p.is_file() and dsc_p.is_file():
                entry["i8"] = np.memmap(di8_p, dtype=np.int8, mode="r", shape=(n_rows, m_dim))
                entry["sc"] = np.memmap(dsc_p, dtype=np.float16, mode="r", shape=(n_rows,))
        return entry

    def route_shards_with_meta(
        self,
        query: str,
        top_m: int = 8,
        namespaces: set[str] | None = None,
        *,
        query_vec: np.ndarray | None = None,
        query_tok_ids: Iterable[int] | None = None,
    ) -> tuple[list[tuple[str, float]], list[str], np.ndarray | None]:
        """Route `query` to top-M cartridges using fused Level-0 centroids + exact-symbol bitset (<0.2 ms)."""
        if len(self._l0_router) == 0:
            return [], [], query_vec
        if query_vec is None:
            q = np.asarray(self.embedder.encode_texts([query], is_query=True)[0], dtype=np.float32).reshape(-1)
        else:
            q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        q_tids = query_tok_ids
        if q_tids is None:
            q_tids = extract_exact_symbol_hash_ids(
                query,
                n_buckets=self._l0_router.n_tok_buckets,
                fallback_long_ident=False,
            )
        pairs, pinned = self._l0_router.route_with_meta(
            q,
            top_m=top_m,
            namespaces=namespaces,
            query_tok_ids=q_tids,
        )
        return pairs, pinned, q

    def route_shards(
        self,
        query: str,
        top_m: int = 8,
        namespaces: set[str] | None = None,
        *,
        query_vec: np.ndarray | None = None,
        query_tok_ids: Iterable[int] | None = None,
    ) -> list[tuple[str, float]]:
        """Route `query` to top-M mounted cartridges using fused Level-0 centroids + exact-symbol bitset (<0.2 ms)."""
        pairs, _pinned, _q = self.route_shards_with_meta(
            query,
            top_m=top_m,
            namespaces=namespaces,
            query_vec=query_vec,
            query_tok_ids=query_tok_ids,
        )
        return pairs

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
        self._l0_router.unregister_shard(str(mount_name))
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
        strict_allowed: bool = False,
        mount_names: set[str] | None = None,
        on_shard_access: Any = None,
        use_binary: bool = False,
        query_vec: np.ndarray | None = None,
    ) -> list[tuple[float, int]]:
        if len(self._ivf) == 0 and not self._mounts:
            return []
        if allowed_bids is not None and len(allowed_bids) == 0:
            return []
        k = max(1, int(top_k))
        qv_cache: dict[tuple[str, int], np.ndarray] = {}
        if query_vec is not None:
            qv_cache[(self.embedder.model_id, int(self.embedder.max_tokens))] = np.asarray(
                query_vec, dtype=np.float32
            ).reshape(-1)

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
            for m_name, m in self._mounts.items():
                if mount_names is not None and m_name not in mount_names:
                    continue
                if namespaces is not None and not (m.get("namespaces", {m["namespace"]}) & namespaces):
                    continue
                start_b = int(m["start_bid"])
                end_b = int(m["end_bid"])
                n_m = end_b - start_b
                if n_m <= 0:
                    continue
                if on_shard_access is not None:
                    on_shard_access(m_name)
                m_open = self.ensure_mount_open(m_name)
                if m_open is None:
                    continue
                sid = m_open.get("shard_id")
                if sid is not None:
                    local_tomb = {
                        decode_composite_bid(b)[1]
                        for b in tombstones
                        if decode_composite_bid(b)[0] == int(sid)
                    } if tombstones else None
                else:
                    local_tomb = {b - start_b for b in tombstones if start_b <= b < end_b} if tombstones else None
                is_multi_ns = len(m.get("namespaces", ())) > 1
                if allowed_bids is not None and (namespaces is None or strict_allowed or is_multi_ns):
                    if sid is not None:
                        local_allowed = {
                            decode_composite_bid(b)[1]
                            for b in allowed_bids
                            if decode_composite_bid(b)[0] == int(sid)
                        }
                    else:
                        local_allowed = {b - start_b for b in allowed_bids if start_b <= b < end_b}
                    if not local_allowed:
                        continue
                    if len(local_allowed) == n_m:
                        local_allowed = None
                else:
                    local_allowed = None

                m_model = str(m_open.get("model_id", self.embedder.model_id))
                m_max_t = int(m_open.get("max_tokens", self.embedder.max_tokens))
                q = np.asarray(_query_vec_for(m_model, m_max_t), dtype=np.float32).reshape(-1)
                if q.shape[0] != int(m_open.get("dim", self.dim)):
                    continue
                q_norm = float(np.linalg.norm(q))
                qn = (q / q_norm) if q_norm > 1e-12 else None

                ann = m_open.get("ann")
                if ann is not None:
                    search_fn = ann.search_binary if (use_binary and ann.base_bin is not None) else ann.search
                    for lb, sc in search_fn(
                        q,
                        top_k=k,
                        tombstones=local_tomb or None,
                        allowed_bids=local_allowed,
                    ):
                        gbid = encode_composite_bid(int(sid), int(lb)) if sid is not None else (start_b + int(lb))
                        candidates.append((float(sc), gbid))
                elif qn is not None and m_open.get("i8") is not None and m_open.get("sc") is not None:
                    i8_mat = m_open["i8"]
                    sc_arr = m_open["sc"]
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
                            gbid = encode_composite_bid(int(sid), int(li)) if sid is not None else (start_b + int(li))
                            candidates.append((float(sims[li]), gbid))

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
        dense_dim: int | None = None,
        compact_tombstone_ratio: float = 0.25,
        compact_diff_ratio: float = 0.25,
        compact_min_delta_files: int = 32,
        namespace: str = "default",
        ast_chunking: bool = True,
        ast_breadcrumbs: bool = True,
        use_coreml: bool = False,
        accelerator: str | None = None,
        openvino_device: str | None = None,
        reranker: Any = None,
        reranker_top_n: int = 24,
        reranker_max_tokens: int | None = None,
        selector_adapter: str | Path | None = None,
        max_open_shards: int | None = None,
        level0_top_m: int | None = None,
        level0_shard_threshold: int = 8,
    ):
        self._rwlock = _ReentrantRWLock()
        self._rlock = self._rwlock.rlock()
        self._wlock = self._rwlock.wlock()
        self._lock = self._wlock
        self._sym_init_lock = threading.Lock()
        req_mode = (mode or "auto").lower()
        self._requested_mode = req_mode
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
        env_dense = os.environ.get("KVHAWK_DENSE_MODEL", "").strip() or None
        eff_dense = dense_model if dense_model is not None else env_dense
        self._explicit_dense_model = eff_dense is not None
        self._explicit_dense_max_tokens = dense_max_tokens is not None
        raw_dense_dim = dense_dim
        if raw_dense_dim is None:
            env_ddim = os.environ.get("KVHAWK_DENSE_DIM", "").strip()
            if env_ddim:
                raw_dense_dim = int(env_ddim)
        self.dense_dim: int | None = int(raw_dense_dim) if raw_dense_dim is not None else None
        raw_dense = eff_dense or (DEFAULT_ONNX_MODEL if self.mode == "hybrid_cpu" else None)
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
        self.ast_chunking = bool(ast_chunking)
        _env_bc = os.environ.get("KVHAWK_AST_BREADCRUMBS", "").strip().lower()
        self.ast_breadcrumbs = bool(ast_breadcrumbs) and (_env_bc not in ("0", "false", "no", "off"))

        self.repo_path: Path | None = None
        self.device_str = "cpu"
        self.tok = _RegexVocabTokenizer()
        self.block_size = 511

        self.blocks = LazyBlockRegistry()
        self.file_to_bids: dict[str, list[int]] = {}
        self.tombstones: set[int] = set()
        self._erratum_records: dict[int, TombstoneErratumEntry] = {}
        self._erratum_seq: int = 0
        self.n_base_blocks = 0
        self.next_bid = 0
        self._base_files_count = 0
        self.ast_parsed_files = 0
        self._sym_graph = SymbolGraphIndex()
        self._last_graph_meta: dict[int, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}

        # Namespace isolation + secret firewall + mmap telemetry
        self._ns_to_bids: dict[str, set[int]] = {}
        self.pinned_scopes: list[str] = load_repo_scopes(self.repo_path) if self.repo_path is not None else []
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
        self._mount_namespace_sets: dict[str, set[str]] = {}
        self._multi_ns_mounts: set[str] = set()
        self._mount_sidecars: dict[str, Any] = {}
        self._open_shard_lru: OrderedDict[str, None] = OrderedDict()
        self._max_open_shards = max(
            1,
            int(max_open_shards if max_open_shards is not None else os.environ.get("KVHAWK_MAX_OPEN_SHARDS", "64")),
        )
        self._level0_top_m: int | None = int(level0_top_m) if level0_top_m is not None else None
        self._level0_shard_threshold = max(1, int(level0_shard_threshold))
        self._layer_stack: list[LayerRecord] = []
        self._max_idf_fallback = 12.0
        self._session_delta = SessionDeltaCursor()
        self._git_recency_cache: tuple[float, dict[str, float]] | None = None
        self._git_recency_lock = threading.Lock()
        self._cochange_graph: Any = None
        self._cochange_lock = threading.Lock()
        self._c_include_cache: dict[str, list[tuple[str, str]]] = {}

        self._embedder: OnnxInt8Embedder | None = (
            OnnxInt8Embedder(
                model_id=self.dense_model,
                max_tokens=self.dense_max_tokens,
                use_coreml=self.use_coreml,
                accelerator=self.accelerator,
                openvino_device=self.openvino_device,
                dim=self.dense_dim,
            )
            if self.mode == "hybrid_cpu"
            else None
        )
        self._cpu_dense: _CpuDenseIndex | None = (
            _CpuDenseIndex(self._embedder, default_namespace=self.default_namespace) if self._embedder is not None else None
        )
        if req_mode == "auto" and self.mode == "hybrid_cpu" and self._embedder is not None and not self._embedder.is_hash_test:
            if not has_local_onnx_model(self.dense_model):
                auto_timeout = float(os.environ.get("KVHAWK_AUTO_ONNX_TIMEOUT_S", "4.0"))
                if not self._embedder.try_ensure_loaded(timeout_s=auto_timeout):
                    self.mode = "lexical"
                    self.dense_model = None
                    self._embedder = None
                    self._cpu_dense = None
        self._reranker_top_n = max(4, int(reranker_top_n))
        self._reranker_cache: dict[tuple[str, int | None], Any] = {}
        self._reranker_cache_lock = threading.Lock()
        self._reranker_uses_ws_cache: bool = True
        if reranker is None:
            reranker = env_reranker_spec()
        if reranker is not None and not isinstance(reranker, (str, bool, Path)) and is_reranker_available(reranker):
            self._reranker: Any = reranker
            if isinstance(self._reranker, (ColBertLeanReranker, ColBertCodeReranker)):
                if self._reranker.cache_path is not None:
                    self._reranker_uses_ws_cache = False
                elif self.persist_enabled and self._persist_dir is not None:
                    self._reranker.rebind_cache(self._colbert_cache_path_for_reranker(self._reranker))
        else:
            raw_rr_str = str(reranker).strip() if isinstance(reranker, (str, Path)) else ""
            raw_rr_low = raw_rr_str.lower()
            is_step1_reranker = bool(
                isinstance(reranker, Path)
                or is_lean_colbert_reranker_spec(reranker)
                or is_colbert_reranker_spec(reranker)
                or (
                    isinstance(reranker, str)
                    and (
                        raw_rr_low in ONNX_RERANKER_PRESETS
                        or raw_rr_low in _PRESET_ALIASES
                        or raw_rr_low.endswith(".onnx")
                        or (raw_rr_str and Path(raw_rr_str).expanduser().is_file())
                    )
                )
            )
            if is_step1_reranker:
                self._reranker = self._get_or_create_step1_reranker(
                    raw_rr_str,
                    max_tokens=reranker_max_tokens,
                )
            else:
                rr_spec = resolve_reranker_model_spec(reranker, reranker_max_tokens)
                explicit_reranker = isinstance(reranker, str) and reranker.strip().lower() not in (
                    "",
                    "auto",
                    "default",
                    "true",
                    "1",
                )
                if rr_spec is not None and (
                    self._embedder is None
                    or (not self._embedder.is_hash_test)
                    or explicit_reranker
                    or rr_spec[0] in ("hash_reranker_test", "bge_m3_hash_test")
                ):
                    self._reranker = OnnxCrossEncoderReranker(
                        model_id=rr_spec[0],
                        max_tokens=rr_spec[1],
                    )
                else:
                    self._reranker = None

        # GPU / mock_triton mode runtime handles (lazy-loaded only when needed)
        self._rt_loaded = False
        self._model = None
        self._selector_adapter_loaded = False
        self._selector_prompt_format = "legacy_bids_v1"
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
            m_info = TTQ.load_and_merge_l15_34_selector_adapter(self._model, self.selector_adapter)
            self._selector_adapter_loaded = True
            self._selector_prompt_format = str(
                (m_info.get("config") or {}).get("kvhawk_prompt_format", "legacy_bids_v1")
            )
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
        self._c_include_cache.clear()
        self.tombstones.clear()
        self._erratum_records.clear()
        self._lex_overlay.clear()
        self._lex_mounts.clear()
        self._image_mounts.clear()
        self._mount_namespaces.clear()
        self._mount_namespace_sets.clear()
        self._multi_ns_mounts.clear()
        self._mount_sidecars.clear()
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
            if is_reranker_available(self._reranker) and hasattr(self._reranker, "ensure_loaded"):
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
            sym_name = ac.symbol_name
            enc_scope = ac.enclosing_scope
            def_syms = list(ac.defined_symbols)
            imps = list(ac.imports)
            refs = list(ac.references)
            inhs = list(getattr(ac, "inherits", ()))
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
                    if sym_name:
                        _, sym_name, _ = self._secret_scanner.scan_chunk(sym_name, policy="redact")
                    if enc_scope:
                        _, enc_scope, _ = self._secret_scanner.scan_chunk(enc_scope, policy="redact")
                    def_syms = [s for s in def_syms if not self._secret_scanner.scan_chunk(s, policy="redact")[2]]
                    imps = [s for s in imps if not self._secret_scanner.scan_chunk(s, policy="redact")[2]]
                    refs = [s for s in refs if not self._secret_scanner.scan_chunk(s, policy="redact")[2]]
                    inhs = [s for s in inhs if not self._secret_scanner.scan_chunk(s, policy="redact")[2]]
            kept_chunks.append({
                "line_start": int(ac.line_start),
                "line_end": int(ac.line_end),
                "text": btxt,
                "text_body": body_txt,
                "token_ids": list(btoks),
                "symbol_name": sym_name,
                "enclosing_scope": enc_scope,
                "ast_kind": ac.ast_kind,
                "defined_symbols": def_syms,
                "imports": imps,
                "references": refs,
                "inherits": inhs,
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
                    if self.ast_breadcrumbs:
                        miss_texts.extend(
                            prepend_ast_breadcrumb(
                                ch["text"],
                                file_path=full_rel,
                                symbol_name=str(ch.get("symbol_name", "")),
                                parent_class=str(ch.get("enclosing_scope", "")),
                                calls=ch.get("references") or (),
                                enabled=True,
                            )
                            for ch in chunks
                        )
                    else:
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
                if base_blocks:
                    tb = build_l0_tokbits_from_texts(
                        [b.text for b in base_blocks],
                        max_rare_df=max(64, int(0.002 * len(base_blocks))),
                        extra_symbols=self._sym_graph.symbol_to_bids.keys(),
                    )
                    save_l0_tokbits(target, tb)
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
                            dim=self.dense_dim,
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
                if old_bids:
                    self._record_tombstone_erratum(old_bids, default_summary="REMOVED", layer_name=f"reload_delete:{drel}")
                if self._cpu_dense is not None and old_bids:
                    self._cpu_dense.remove_bids(old_bids)
                if old_bids:
                    self._sym_graph.remove_bids(old_bids)
                self.file_to_bids.pop(drel, None)
                self._c_include_cache.pop(drel, None)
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
            self._warm_git_recency_map()
            with self._cochange_lock:
                self._cochange_graph = None

            if self.persist_enabled:
                self._persist_dir = self._explicit_cache_dir or (root / ".kvhawk")
                self._persist_dir.mkdir(parents=True, exist_ok=True)
                self._blob_cache = ContentBlobCache(self._persist_dir / "blobs")
            else:
                self._persist_dir = None
                self._blob_cache = ContentBlobCache(self._shard_root / "blobs")
            self._rebind_workspace_reranker_caches()

            self._firewall = IgnoreFirewall(root if root.is_dir() else root.parent, block_secrets=self.secret_firewall_enabled)

            if self.mode in ("gpu", "mock_triton"):
                self._ensure_kv_runtime()

            reloaded = False
            if self._is_cpu_mode and self.persist_enabled and self._persist_dir is not None:
                reloaded = self._try_reload_mmap(root, self._persist_dir)

            if not reloaded:
                if self._is_cpu_mode:
                    if (
                        self._requested_mode == "auto"
                        and self.mode == "hybrid_cpu"
                        and self._embedder is not None
                        and not self._embedder.is_hash_test
                    ):
                        auto_timeout = float(os.environ.get("KVHAWK_AUTO_ONNX_TIMEOUT_S", "4.0"))
                        if not self._embedder.try_ensure_loaded(timeout_s=auto_timeout):
                            self.mode = "lexical"
                            self.dense_model = None
                            self._embedder = None
                            self._cpu_dense = None
                    stats_map, blocked_fn = _iter_repo_stats(root, firewall=self._firewall)
                    self.secrets_blocked_files = blocked_fn
                    entries: list[tuple[str, str, bytes, dict[str, Any] | None]] = []
                    est_blocks = 0
                    ordered_rels = (
                        sorted(
                            stats_map.keys(),
                            key=lambda r: (0 if path_matches_scopes(r, self.pinned_scopes) else 1, r),
                        )
                        if self.pinned_scopes
                        else sorted(stats_map.keys())
                    )
                    for rel in ordered_rels:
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
                            sym_name = ac.symbol_name
                            enc_scope = ac.enclosing_scope
                            def_syms = ac.defined_symbols
                            imps = ac.imports
                            refs = ac.references
                            if self._secret_scanner is not None:
                                ok, btxt, kinds = self._secret_scanner.scan_chunk(btxt, policy=self.secret_policy)
                                if kinds:
                                    self.secrets_blocked_chunks += 1
                                if not ok:
                                    continue
                                if kinds and self.secret_policy == "redact":
                                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                                    if sym_name:
                                        _, sym_name, _ = self._secret_scanner.scan_chunk(sym_name, policy="redact")
                                    if enc_scope:
                                        _, enc_scope, _ = self._secret_scanner.scan_chunk(enc_scope, policy="redact")
                                    def_syms = tuple(s for s in def_syms if not self._secret_scanner.scan_chunk(s, policy="redact")[2])
                                    imps = tuple(s for s in imps if not self._secret_scanner.scan_chunk(s, policy="redact")[2])
                                    refs = tuple(s for s in refs if not self._secret_scanner.scan_chunk(s, policy="redact")[2])
                            bid = len(raw_blocks_gpu)
                            bm = BlockMeta(
                                block_id=bid, rel_path=rel, line_start=ac.line_start, line_end=ac.line_end,
                                text=btxt, token_ids=btoks, tok_set=set(btoks),
                                source="base", namespace=self.default_namespace, file_sha256=file_sha,
                                symbol_name=sym_name, enclosing_scope=enc_scope, ast_kind=ac.ast_kind,
                            )
                            raw_blocks_gpu.append(bm)
                            gpu_graph_meta[bid] = (def_syms, imps, refs)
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

    def _ensure_sym_graph_ready(
        self,
        need_in_edges: bool = False,
        mount_names: set[str] | None = None,
    ) -> None:
        has_pending = (
            any(m in self._sym_graph._pending_mounts for m in mount_names)
            if mount_names is not None
            else bool(self._sym_graph._pending_mounts)
        )
        if (
            self._sym_graph._lazy_bin_path is not None
            or self._sym_graph._lazy_json_path is not None
            or has_pending
            or (
                need_in_edges
                and not self._sym_graph._in_edges_hydrated_from_snap
                and self._sym_graph._snap is not None
            )
        ):
            with self._sym_init_lock:
                self._sym_graph._ensure_loaded(mount_names=mount_names)
                if need_in_edges:
                    self._sym_graph._ensure_in_edges()

    def _get_bid_meta(self, bid: int) -> tuple[str, str, str, str, str] | None:
        meta = self._sym_graph.get_bid_meta(bid)
        if meta is not None:
            return meta
        entry = self.blocks._find_mount_for_bid(int(bid))
        if entry is not None:
            snap = entry.ensure_open()
            raw = snap.get_block_meta_tuple(int(bid) - entry.start_bid) if snap is not None else None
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
        mount_names: set[str] | None = None,
    ) -> tuple[list[tuple[float, int]], list[str]]:
        if not expand_graph or not seed_scored:
            return seed_scored[:tk], []
        self._ensure_sym_graph_ready(need_in_edges=True, mount_names=mount_names)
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
        if is_nl_query:
            # Never evict diverse top-5 NL hits or inject same-file duplicates into top-5
            base_keep = min(tk, max(5, tk - min(len(disc_bids), reserve_extra)))
        else:
            base_keep = max(1, tk - min(len(disc_bids), reserve_extra))
        out = list(seed_scored[:base_keep])
        seen = {bid for _, bid in out}
        seen_nl_files: set[str] = set()
        if is_nl_query:
            for _, ob in out[:5]:
                om = self._get_bid_meta(ob)
                if om is not None and om[0]:
                    seen_nl_files.add(str(om[0]))
        min_sc = out[-1][0] if out else 0.0
        step = max(1e-4, abs(min_sc) * 0.05) if min_sc > 0 else 0.01
        for i, nb in enumerate(disc_bids):
            if len(out) >= tk:
                break
            if nb in seen or nb in self.tombstones or nb not in self.blocks:
                continue
            if is_nl_query and len(out) < 5:
                nm = self._get_bid_meta(nb)
                if nm is not None and nm[0] and str(nm[0]) in seen_nl_files:
                    continue
                if nm is not None and nm[0]:
                    seen_nl_files.add(str(nm[0]))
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

    def _get_c_file_includes(self, src_rel: str) -> list[tuple[str, str]]:
        """Read and cache `#include` directives from top of a C/C++ file (<0.1ms)."""
        cached = self._c_include_cache.get(src_rel)
        if cached is not None:
            return cached
        hdr_text = ""
        if self.repo_path is not None:
            target = self.repo_path / src_rel
            try:
                if target.is_file():
                    with open(target, "rb") as fh:
                        hdr_text = fh.read(16384).decode("utf-8", errors="replace")
            except OSError:
                hdr_text = ""
        if not hdr_text:
            parts: list[str] = []
            for bid in self.file_to_bids.get(src_rel, ())[:2]:
                if bid in self.blocks:
                    parts.append(self.blocks[bid].text)
            hdr_text = "\n".join(parts)
        parsed = _parse_c_include_directives(hdr_text) if "#include" in hdr_text or "#" in hdr_text else []
        if len(self._c_include_cache) >= 4096:
            self._c_include_cache.clear()
        self._c_include_cache[src_rel] = parsed
        return parsed

    def _resolve_c_include_path(
        self,
        src_rel: str,
        inc_kind: str,
        inc_raw: str,
        *,
        namespaces: set[str] | None = None,
        allowed_bids: set[int] | None = None,
    ) -> str | None:
        """Resolve a single C/C++ `#include` directive to an existing repo-relative header path."""
        inc_clean = inc_raw.replace("\\", "/").strip().lstrip("/")
        if not inc_clean:
            return None
        src_dir = posixpath.dirname(src_rel)
        raw_cands: list[str] = []
        if inc_kind == "local":
            if src_dir:
                raw_cands.append(posixpath.join(src_dir, inc_clean))
            raw_cands.append(inc_clean)
            raw_cands.append(posixpath.join("include", inc_clean))
            if src_dir:
                raw_cands.append(posixpath.join(src_dir, "..", "include", inc_clean))
        else:
            raw_cands.append(posixpath.join("include", inc_clean))
            raw_cands.append(inc_clean)
            if src_dir:
                raw_cands.append(posixpath.join(src_dir, inc_clean))

        seen_cand: set[str] = set()
        allow_fs_probe = (
            self.repo_path is not None
            and (namespaces is None or self.default_namespace in namespaces)
        )
        for raw_c in raw_cands:
            norm = posixpath.normpath(raw_c).lstrip("./")
            if not norm or norm == src_rel or norm.startswith(("../", "/")) or ".." in norm.split("/"):
                continue
            if norm in seen_cand:
                continue
            seen_cand.add(norm)
            fbids = self.file_to_bids.get(norm)
            if fbids:
                if allowed_bids is None or any(b in allowed_bids for b in fbids):
                    return norm
            if self._sym_graph.get_file_bids(norm, namespaces=namespaces):
                return norm
            if allow_fs_probe and self.repo_path is not None:
                try:
                    if (self.repo_path / norm).is_file():
                        return norm
                except OSError:
                    pass
        return None

    def _discover_c_related_headers(
        self,
        hits: Sequence[dict[str, Any]],
        *,
        query: str = "",
        max_headers: int = 5,
        namespaces: set[str] | None = None,
        allowed_bids: set[int] | None = None,
    ) -> list[dict[str, str]]:
        """Surface relevance-ranked 1-hop `#include` header hints for top C/C++ hits without full-file dumps."""
        cap = max(1, int(max_headers))
        src_files: list[tuple[int, str]] = []
        seen_src: set[str] = set()
        hit_dirs: set[str] = set()
        for idx, h in enumerate(hits):
            rp = str(h.get("rel_path") or "").replace("\\", "/").lstrip("./")
            if not rp:
                continue
            hdir = posixpath.dirname(rp).lower()
            if hdir:
                hit_dirs.add(hdir)
            if rp not in seen_src and rp.lower().endswith(_C_CPP_SOURCE_EXTS):
                seen_src.add(rp)
                src_files.append((idx, rp))

        if not src_files:
            return []

        # Prioritize .c/.cpp implementation hits over header hits when scanning includes
        src_files.sort(key=lambda item: (0 if item[1].lower().endswith(_C_CPP_IMPL_EXTS) else 1, item[0]))
        src_files = src_files[:8]

        # Tokenize query (lowercased alphanumeric + underscore splits, ignoring stopwords and < 3 chars)
        q_tokens: list[str] = []
        seen_qt: set[str] = set()
        for raw_tok in re.findall(r"[a-z0-9]+", str(query or "").lower()):
            if len(raw_tok) < 3 or raw_tok in _NL_STOPWORDS or raw_tok in ("include", "header", "headers"):
                continue
            if raw_tok not in seen_qt:
                seen_qt.add(raw_tok)
                q_tokens.append(raw_tok)

        best_by_hdr: dict[str, tuple[float, int, dict[str, str]]] = {}
        app_order = 0
        for _hit_rank, src_rel in src_files:
            directives = self._get_c_file_includes(src_rel)
            if not directives:
                continue
            for inc_kind, inc_raw in directives:
                hdr_rel = self._resolve_c_include_path(
                    src_rel,
                    inc_kind,
                    inc_raw,
                    namespaces=namespaces,
                    allowed_bids=allowed_bids,
                )
                if not hdr_rel:
                    continue
                hdr_low = hdr_rel.lower()
                hdr_base = posixpath.basename(hdr_low)
                hdr_stem = posixpath.splitext(hdr_base)[0]
                hdr_dir = posixpath.dirname(hdr_low)
                stem_parts = set(re.findall(r"[a-z0-9]+", hdr_stem))
                generic_dirs = {"include", "src", "uapi"}
                if hdr_dir.startswith("include/"):
                    generic_dirs.add("linux")
                dir_parts = {
                    p for p in re.findall(r"[a-z0-9]+", hdr_dir)
                    if p not in generic_dirs
                }
                if hdr_dir:
                    for seg in hdr_dir.split("/"):
                        if seg and seg not in generic_dirs:
                            dir_parts.add(seg)

                score = 0.0
                if q_tokens:
                    for qt in q_tokens:
                        if (
                            qt == hdr_stem
                            or qt in stem_parts
                            or qt in dir_parts
                            or (
                                len(qt) >= 4
                                and (hdr_stem.startswith(qt) or any(sp.startswith(qt) for sp in stem_parts))
                            )
                        ):
                            score += 5.0
                if inc_kind == "local" or (hdr_dir and hdr_dir in hit_dirs):
                    score += 3.0
                if hdr_base in _C_BOILERPLATE_HEADERS:
                    score -= 4.0

                label_kind = "local" if inc_kind == "local" else "kernel"
                entry = {
                    "rel_path": hdr_rel,
                    "from_file": src_rel,
                    "include": inc_raw,
                    "kind": label_kind,
                }
                prev = best_by_hdr.get(hdr_rel)
                if prev is None or score > prev[0]:
                    best_by_hdr[hdr_rel] = (score, prev[1] if prev is not None else app_order, entry)
                app_order += 1

        ranked_cands = sorted(best_by_hdr.values(), key=lambda item: (-item[0], item[1]))
        return [item[2] for item in ranked_cands[:cap]]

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

    def _build_filtered_allowed_bids(
        self,
        req_ns: set[str] | None,
        allowed_bids: set[int] | None,
        path_glob: str | None,
        exclude_glob: str | None,
        include_tests: bool | None,
        ast_kinds: set[str] | None,
    ) -> set[int]:
        """Compute exact pre-scoring candidate mask for `path_glob`/`exclude_glob`/`ast_kind`/`include_tests=False`.

        Uses vectorized CSR string-pool filtering on mounted `_CompactGraphShard`s so filtered
        searches never starve on a capped post-hoc Stage-A pool.
        """
        self._ensure_sym_graph_ready(need_in_edges=False)
        excl_tests = (include_tests is False)

        def _path_ok(rp: str) -> bool:
            if path_glob is not None and not _match_glob_pattern(rp, path_glob):
                return False
            if exclude_glob is not None and _match_glob_pattern(rp, exclude_glob):
                return False
            return True

        out: set[int] = set()
        covered_ranges: list[tuple[int, int]] = []

        # 1) Mounted compact graph shards (vectorized across 400K+ blocks in a few ms)
        for m_name, sh in self._sym_graph._csr_shards.items():
            if req_ns is not None and sh.namespace and sh.namespace not in req_ns:
                continue
            out.update(
                sh.filter_bids(
                    namespaces=req_ns,
                    path_predicate=_path_ok if (path_glob is not None or exclude_glob is not None) else None,
                    ast_kinds=ast_kinds,
                    exclude_tests=excl_tests,
                    tombstones=self.tombstones,
                )
            )
            rng = self.blocks.get_mount_range(m_name)
            if rng is not None:
                covered_ranges.append(rng)

        # 2) Mounted snapshots lacking a CSR shard (e.g. non-code/plain mounts)
        for m_name, entry in self.blocks._mounts.items():
            if req_ns is not None and entry.namespace not in req_ns:
                continue
            if m_name in self._sym_graph._csr_shards:
                # Non-AST files in a shard mount (e.g. .md/.txt) might not appear in meta_bids if ast_kinds is None
                if ast_kinds is None:
                    snap = entry.ensure_open()
                    if snap is not None:
                        for rel_p, fmeta in snap.file_stats.items():
                            if not _path_ok(rel_p):
                                continue
                            if excl_tests and _is_test_block(rel_p, ""):
                                continue
                            for lb in fmeta.get("bids", ()):
                                gb = entry.start_bid + int(lb)
                                if gb not in self.tombstones and gb not in out:
                                    out.add(gb)
                continue
            snap = entry.ensure_open()
            if snap is None:
                continue
            for rel_p, fmeta in snap.file_stats.items():
                if not _path_ok(rel_p):
                    continue
                if excl_tests and _is_test_block(rel_p, ""):
                    continue
                for lb in fmeta.get("bids", ()):
                    gb = entry.start_bid + int(lb)
                    if gb in self.tombstones:
                        continue
                    if ast_kinds is not None:
                        meta = self._get_bid_meta(gb)
                        kv = (meta[4] if meta is not None else "").lower()
                        if kv not in ast_kinds:
                            continue
                    out.add(gb)

        # 3) Base + overlay files (`file_to_bids` + `_lex_overlay`)
        for rel_p, blist in self.file_to_bids.items():
            if not _path_ok(rel_p):
                continue
            if excl_tests and _is_test_block(rel_p, ""):
                continue
            for b in blist:
                if b in self.tombstones:
                    continue
                if allowed_bids is not None and b not in allowed_bids:
                    continue
                if self._bid_passes_query_filters(b, None, None, include_tests, ast_kinds):
                    out.add(b)

        for b, bm in self._lex_overlay.items():
            if b in self.tombstones or b in out:
                continue
            if req_ns is not None and bm.namespace not in req_ns:
                continue
            if not _path_ok(bm.rel_path):
                continue
            if excl_tests and _is_test_block(bm.rel_path, bm.symbol_name):
                continue
            if ast_kinds is not None and (bm.ast_kind or "").lower() not in ast_kinds:
                continue
            out.add(b)

        if allowed_bids is not None:
            out.intersection_update(allowed_bids)
        return out

    def _apply_subgraph_coherence_boost(
        self,
        scored_bids: list[tuple[float, int]],
        *,
        is_nl: bool,
        wants_docs: bool,
        pool_k: int = 64,
        meta_cache: dict[int, tuple[str, str, str, str, str] | None] | None = None,
    ) -> list[tuple[float, int]]:
        """Boost Stage-A top-K candidates connected by 1-hop graph edges (`calls`/`imports`/`inherits`)
        and subsystem closure before cross-encoder reranking."""
        if len(scored_bids) <= 2:
            return scored_bids
        head = scored_bids[:pool_k]
        tail = scored_bids[pool_k:]
        pool_scores = {bid: float(sc) for sc, bid in head}
        top_sc = max(pool_scores.values()) if pool_scores else 1.0
        if top_sc <= 1e-12:
            return scored_bids

        mcache = meta_cache if meta_cache is not None else {}
        is_doc_cache: dict[int, bool] = {}
        dir_files: dict[tuple[str, str], set[str]] = {}
        for idx_i, (_sc, bid) in enumerate(head):
            m = mcache.get(bid)
            if m is None and bid not in mcache:
                m = self._get_bid_meta(bid)
                mcache[bid] = m
            rel_p = m[0] if m is not None else ""
            doc_f = bool(is_nl and not wants_docs and rel_p and _is_doc_or_tutorial_path(rel_p))
            is_doc_cache[bid] = doc_f
            if idx_i < 24 and m is not None and rel_p and not doc_f:
                d_path = rel_p.rsplit("/", 1)[0] if "/" in rel_p else ""
                if d_path:
                    dir_files.setdefault((m[1], d_path), set()).add(rel_p)

        coherence: dict[int, float] = {}
        std_dirs = self._sym_graph._STD_REPO_TOP_DIRS
        for bid in pool_scores:
            if is_doc_cache.get(bid, False):
                continue
            mu = mcache.get(bid)
            u_rel = mu[0] if mu is not None else ""
            u_top = u_rel.split("/", 1)[0] if "/" in u_rel else ""
            u_sub_isolated = bool(u_top and u_top.lower() not in std_dirs and u_rel.count("/") >= 2)
            out_edges, out_types = self._sym_graph.get_out_edges_with_types(bid)
            if not out_edges:
                continue
            u_norm = max(0.0, pool_scores[bid] / top_sc)
            for nb, et_code in zip(out_edges, out_types):
                if nb == bid or nb not in pool_scores or is_doc_cache.get(nb, False):
                    continue
                mv = mcache.get(nb)
                v_rel = mv[0] if mv is not None else ""
                if u_sub_isolated and v_rel:
                    v_top = v_rel.split("/", 1)[0] if "/" in v_rel else ""
                    if v_top and v_top != u_top and v_top.lower() not in std_dirs:
                        continue
                # EDGE_CALLS=1, EDGE_IMPORTS=2, EDGE_INHERITS=3, EDGE_TESTS=4
                et_w = 1.0 if et_code in (1, 3) else (0.55 if et_code == 2 else 0.20)
                cross_file_w = 1.25 if (u_rel and v_rel and u_rel != v_rel) else 0.45
                v_norm = max(0.0, pool_scores[nb] / top_sc)
                coherence[bid] = coherence.get(bid, 0.0) + et_w * cross_file_w * v_norm
                coherence[nb] = coherence.get(nb, 0.0) + et_w * cross_file_w * u_norm

        boosted_head: list[tuple[float, int]] = []
        for sc, bid in head:
            if is_doc_cache.get(bid, False):
                boosted_head.append((sc, bid))
                continue
            coh = coherence.get(bid, 0.0)
            m = mcache.get(bid)
            dir_bonus = 0.0
            if m is not None and m[0] and "/" in m[0]:
                d_path = m[0].rsplit("/", 1)[0]
                n_sib_files = len(dir_files.get((m[1], d_path), ()))
                if n_sib_files >= 2:
                    dir_bonus = min(0.08, 0.03 * (n_sib_files - 1))
            mult = 1.0 + min(0.26, 0.08 * coh + dir_bonus)
            boosted_head.append((sc * mult, bid))

        boosted_head.sort(key=lambda x: (-x[0], x[1]))
        if not tail:
            return boosted_head
        min_head = boosted_head[-1][0]
        tail_adj = [(min(sc, min_head - 1e-5 - i * 1e-7), bid) for i, (sc, bid) in enumerate(tail)]
        return boosted_head + tail_adj

    def _apply_per_file_diversity_cap(
        self,
        scored_bids: list[tuple[float, int]],
        *,
        is_nl: bool,
        meta_cache: dict[int, tuple[str, str, str, str, str] | None] | None = None,
    ) -> list[tuple[float, int]]:
        """Enforce MMR-style per-file diversity cap so one file can never monopolize top-3 / top-5.

        For NL queries: max 1 chunk per `rel_path` in top-3, max 2 chunks per `rel_path` in top-5.
        Deferred duplicates are appended in score order immediately after the diverse prefix
        (and backfilled cleanly if fewer distinct files exist in the candidate pool).
        """
        if not is_nl or len(scored_bids) <= 2:
            return scored_bids
        mcache = meta_cache if meta_cache is not None else {}
        selected: list[tuple[float, int]] = []
        deferred: list[tuple[float, int]] = []
        file_counts: dict[str, int] = {}

        for sc, bid in scored_bids:
            slot = len(selected)
            if slot >= 5:
                deferred.append((sc, bid))
                continue
            meta = mcache.get(bid)
            if meta is None and bid not in mcache:
                meta = self._get_bid_meta(bid)
                mcache[bid] = meta
            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
            cap = 1 if slot < 3 else 2
            cur_c = file_counts.get(rel_p, 0) if rel_p else 0
            if rel_p and cur_c >= cap:
                deferred.append((sc, bid))
            else:
                selected.append((sc, bid))
                if rel_p:
                    file_counts[rel_p] = cur_c + 1

        # Backfill up to 5 from deferred if fewer distinct files existed, keeping top-3 diverse first
        if len(selected) < 5 and deferred:
            rem_deferred: list[tuple[float, int]] = []
            for sc, bid in deferred:
                if len(selected) < 5:
                    selected.append((sc, bid))
                else:
                    rem_deferred.append((sc, bid))
            deferred = rem_deferred

        return selected + deferred

    def _rerank_stage2_cpu(
        self,
        query: str,
        scored_bids: list[tuple[float, int]],
        is_nl: bool,
        strong_sym_bids: set[int],
        demote_tests: bool,
        wants_docs: bool,
        query_words: list[str] | None = None,
        meta_cache: dict[int, tuple[str, str, str, str, str] | None] | None = None,
    ) -> tuple[list[tuple[float, int]], float, bool]:
        if self._reranker is None or not self._reranker.is_available or len(scored_bids) <= 1:
            return scored_bids, 0.0, False
        mcache = meta_cache if meta_cache is not None else {}
        is_strong_rr = bool(getattr(self._reranker, "is_strong_code_reranker", False))
        eff_top_n = (min(self._reranker_top_n, 24) if is_strong_rr else min(self._reranker_top_n, 5)) if is_nl else self._reranker_top_n
        top_n = min(len(scored_bids), eff_top_n)
        # Pre-rerank diversity on NL queries: cap any single file to 1 slot entering the small reranker window
        # so one verbose file (e.g. mq-deadline.c / freepage.c) cannot waste two slots and starve distinct files.
        if is_nl and len(scored_bids) > top_n:
            head: list[tuple[float, int]] = []
            tail_overflow: list[tuple[float, int]] = []
            pre_counts: dict[str, int] = {}
            for item in scored_bids:
                sc_i, bid_i = item
                if len(head) >= top_n:
                    tail_overflow.append(item)
                    continue
                m_i = mcache.get(bid_i)
                if m_i is None and bid_i not in mcache:
                    m_i = self._get_bid_meta(bid_i)
                    mcache[bid_i] = m_i
                rp_i = m_i[0] if m_i is not None else ""
                if rp_i and pre_counts.get(rp_i, 0) >= 1:
                    tail_overflow.append(item)
                else:
                    head.append(item)
                    if rp_i:
                        pre_counts[rp_i] = pre_counts.get(rp_i, 0) + 1
            if len(head) < top_n and tail_overflow:
                need = top_n - len(head)
                head.extend(tail_overflow[:need])
                tail = tail_overflow[need:]
            else:
                tail = tail_overflow
        else:
            head = scored_bids[:top_n]
            tail = scored_bids[top_n:]

        q_words = query_words if query_words is not None else [
            w for w in re.findall(r"[A-Za-z0-9_]+", query) if w.lower() not in _NL_STOPWORDS and len(w) >= 2
        ]
        passages: list[str] = []
        head_meta: list[tuple[str, str, str, float]] = []
        for _sc, bid in head:
            if bid in self.blocks:
                bm = self.blocks[bid]
                rel_p, sym_n, scope_n = bm.rel_path, bm.symbol_name, bm.enclosing_scope
                raw_txt = bm.text
                if raw_txt.startswith("/* === FILE:"):
                    nl = raw_txt.find("\n")
                    raw_txt = raw_txt[nl + 1 :] if nl >= 0 else raw_txt
                body_cov = _code_body_coverage(q_words, rel_p, sym_n, raw_txt) if is_nl else 0.0
                head_meta.append((rel_p, sym_n, scope_n, body_cov))
                if self.ast_breadcrumbs:
                    bc = format_ast_breadcrumb(rel_p, sym_n, scope_n)
                    if is_strong_rr:
                        prefix = bc or f"[FILE: {rel_p}]"
                        passages.append(f"{prefix}\n{raw_txt[:1400]}")
                    else:
                        clean_hdr = bc or " ".join(_split_identifier_pieces(f"{rel_p} {sym_n}"))
                        passages.append(f"{clean_hdr}\n{raw_txt[:360]}")
                elif is_strong_rr:
                    passages.append(f"[FILE: {rel_p}]\n{raw_txt[:1400]}")
                else:
                    clean_hdr = " ".join(_split_identifier_pieces(f"{rel_p} {sym_n}"))
                    passages.append(f"{clean_hdr}\n{raw_txt[:360]}")
            else:
                head_meta.append(("", "", "", 0.0))
                passages.append("")
        tr0 = time.perf_counter()
        ce_raw = self._reranker.score_pairs(query, passages, batch_size=len(head))
        rr_ms = round((time.perf_counter() - tr0) * 1000.0, 3)
        if ce_raw is None or len(ce_raw) != len(head):
            return scored_bids, rr_ms, False
        ce_probs = 1.0 / (1.0 + np.exp(-np.clip(ce_raw.astype(np.float64), -12.0, 12.0)))
        s_vals = [float(sc) for sc, _ in head]
        s_hi = max(s_vals) if s_vals else 1.0
        s_lo = min(s_vals) if s_vals else 0.0
        s_span = max(1e-6, s_hi - s_lo)
        # Strong 0.6B code-capable cross-encoders (e.g. bge-reranker-v2-m3: 87.8% unseen64 F1, 100% zero_stem/kvlayer)
        # carry primary ranking authority; legacy tiny MiniLM stays conservative (w_ce=0.05) to preserve CPU parity.
        if is_strong_rr:
            w_ce = 0.65
            w_cov = 0.15 if is_nl else 0.0
            w_a = 1.0 - w_ce - w_cov
        else:
            w_ce = 0.05 if is_nl else 0.35
            w_cov = 0.30 if is_nl else 0.0
            w_a = 1.0 - w_ce - w_cov
        blended: list[tuple[float, int]] = []
        for idx, (sc_a, bid) in enumerate(head):
            if is_nl and s_hi > 1e-6:
                norm_a = max(0.0, float(sc_a) / s_hi)
            else:
                norm_a = (float(sc_a) - s_lo) / s_span if s_span > 1e-6 else 1.0
            prob_ce = float(ce_probs[idx])
            rel_p, sym_n, scope_n, body_cov = head_meta[idx]
            is_doc = bool(rel_p and _is_doc_or_tutorial_path(rel_p))
            val = w_a * norm_a + w_ce * prob_ce + (w_cov * body_cov if not is_doc else 0.0)
            if is_nl and not is_doc:
                val += 0.30 * _code_path_symbol_overlap(q_words, rel_p, sym_n, scope_n)
                if rel_p.lower().endswith(_HEADER_ONLY_EXTS):
                    val *= 0.82
            if bid in strong_sym_bids:
                val += 0.30
            if demote_tests and rel_p and _is_test_block(rel_p, sym_n):
                val *= 0.72
            if is_nl and not wants_docs and is_doc:
                val *= 0.12
            blended.append((val, bid))
        blended.sort(key=lambda x: (-x[0], x[1]))
        # Keep tail ranked strictly below reranked head
        min_head = blended[-1][0] if blended else 0.0
        tail_scaled = [(min_head - 1e-4 - i * 1e-6, bid) for i, (_sc, bid) in enumerate(tail)]
        return blended + tail_scaled, rr_ms, True

    def _colbert_cache_base_dir(self) -> Path | None:
        if not self.persist_enabled:
            return None
        if self._persist_dir is not None:
            return self._persist_dir
        if self.repo_path is not None:
            return self.repo_path / ".kvhawk"
        return None

    def _colbert_cache_path_for_reranker(self, rr: Any) -> Path | None:
        base_dir = self._colbert_cache_base_dir()
        if base_dir is None:
            return None
        if isinstance(rr, ColBertLeanReranker):
            q = str(getattr(rr, "quant", "sq8") or "sq8").strip().lower()
            fname = DEFAULT_LEAN_CACHE_FILENAME if q == "sq8" else DEFAULT_LEAN_FP16_CACHE_FILENAME
            return base_dir / fname
        if isinstance(rr, ColBertCodeReranker):
            d = int(getattr(rr, "dim", 128) or 128)
            fname = DEFAULT_CACHE_FILENAME if d == 128 else f"colbert_code_v4_d{d}_cache.npz"
            return base_dir / fname
        return None

    def _rebind_workspace_reranker_caches(self) -> None:
        if self._reranker_uses_ws_cache and isinstance(
            self._reranker, (ColBertLeanReranker, ColBertCodeReranker)
        ):
            self._reranker.rebind_cache(self._colbert_cache_path_for_reranker(self._reranker))
        with self._reranker_cache_lock:
            for rr in self._reranker_cache.values():
                if isinstance(rr, (ColBertLeanReranker, ColBertCodeReranker)):
                    rr.rebind_cache(self._colbert_cache_path_for_reranker(rr))

    def _get_or_create_step1_reranker(
        self,
        spec: str | Path,
        max_tokens: int | None = None,
    ) -> Any:
        """Return a cached ONNX reranker (`ColBertLeanReranker`, `ColBertCodeReranker`, or `Step1OnnxReranker`)."""
        norm_spec = str(spec).strip()
        resolved = resolve_onnx_reranker_spec(norm_spec, max_tokens=max_tokens)
        cache_key: tuple[str, int | None] = resolved if resolved is not None else (norm_spec, max_tokens)
        with self._reranker_cache_lock:
            cached = self._reranker_cache.get(cache_key)
            if cached is None:
                colbert_cache: Path | None = None
                is_lean_cb = is_lean_colbert_reranker_spec(norm_spec)
                is_code_cb = is_colbert_reranker_spec(norm_spec)
                if (is_lean_cb or is_code_cb) and self.persist_enabled:
                    base_dir = self._colbert_cache_base_dir()
                    if base_dir is not None:
                        colbert_cache = base_dir / (
                            DEFAULT_LEAN_CACHE_FILENAME if is_lean_cb else DEFAULT_CACHE_FILENAME
                        )
                cached = create_onnx_reranker(
                    norm_spec,
                    max_tokens=max_tokens,
                    cache_path=colbert_cache,
                )
                self._reranker_cache[cache_key] = cached
            return cached

    def _rerank_step1_candidates(
        self,
        query: str,
        scored_bids: list[tuple[float, int]],
        active_rr: Any,
        *,
        top_k: int = 16,
        alpha: float = 0.75,
    ) -> tuple[list[tuple[float, int]], float, bool, str, dict[int, dict[str, Any]]]:
        """Run zero-torch reranking over top-K candidates (ColBERT-Lite 4-view or cross-encoder)."""
        if not scored_bids or active_rr is None or not is_reranker_available(active_rr):
            return scored_bids, 0.0, False, "unavailable", {}
        k = max(1, min(len(scored_bids), int(top_k)))
        head = scored_bids[:k]
        tail = scored_bids[k:]
        head_cands: list[dict[str, Any]] = []
        for sc_i, bid in head:
            if bid in self.blocks:
                bm = self.blocks[bid]
                cand = {
                    "block_id": int(bid),
                    "rel_path": bm.rel_path,
                    "symbol_name": bm.symbol_name,
                    "enclosing_scope": bm.enclosing_scope,
                    "ast_kind": bm.ast_kind,
                    "text": bm.text,
                    "score": float(sc_i),
                }
            else:
                cand = {
                    "block_id": int(bid),
                    "rel_path": "",
                    "symbol_name": "",
                    "enclosing_scope": "",
                    "ast_kind": "",
                    "text": "",
                    "score": float(sc_i),
                }
            head_cands.append(cand)

        if (
            isinstance(active_rr, (ColBertCodeReranker, ColBertLeanReranker))
            or getattr(active_rr, "kind", None) in ("colbert_4view", "colbert_lean_tok")
        ):
            tr0 = time.perf_counter()
            blended_head = active_rr.rerank(query, head_cands, top_k=len(head_cands))
            rr_ms = round((time.perf_counter() - tr0) * 1000.0, 3)
            if getattr(active_rr, "last_status", "") != "applied" or len(blended_head) != len(head_cands):
                return scored_bids, rr_ms, False, "unavailable", {}
            reranked_head = [(float(c["score"]), int(c["block_id"])) for c in blended_head]
            min_head = reranked_head[-1][0] if reranked_head else 0.0
            tail_scaled = [(min_head - 1e-4 - i * 1e-6, bid) for i, (_sc, bid) in enumerate(tail)]
            meta_by_bid = {
                int(c["block_id"]): {
                    "stage1_score": c["stage1_score"],
                    "colbert_maxsim": c.get("colbert_maxsim"),
                    "rerank_logit": c["rerank_logit"],
                    "rerank_score": c["rerank_score"],
                    "fusion_mode": c.get("fusion_mode"),
                }
                for c in blended_head
            }
            return reranked_head + tail_scaled, rr_ms, True, "applied", meta_by_bid

        passages = [format_rerank_candidate(cand, max_chars=960) for cand in head_cands]
        tr0 = time.perf_counter()
        logits = score_reranker_pairs(active_rr, query, passages)
        rr_ms = round((time.perf_counter() - tr0) * 1000.0, 3)
        if logits is None or len(logits) != len(head_cands):
            return scored_bids, rr_ms, False, "unavailable", {}

        blended_head = blend_rerank_scores(head_cands, logits, alpha=alpha)
        reranked_head = [(float(c["score"]), int(c["block_id"])) for c in blended_head]
        min_head = reranked_head[-1][0] if reranked_head else 0.0
        tail_scaled = [(min_head - 1e-4 - i * 1e-6, bid) for i, (_sc, bid) in enumerate(tail)]
        meta_by_bid = {
            int(c["block_id"]): {
                "stage1_score": c["stage1_score"],
                "rerank_logit": c["rerank_logit"],
                "rerank_score": c["rerank_score"],
            }
            for c in blended_head
        }
        return reranked_head + tail_scaled, rr_ms, True, "applied", meta_by_bid

    def _expand_query_with_sidecars(
        self,
        query: str,
        req_ns: set[str] | None,
        routed_mounts: set[str] | None,
        *,
        max_extra: int = 8,
    ) -> tuple[str, list[str]]:
        """Expand query terms via attached `< 1 MiB` `sidecar_v1` AliasGraphs (zero-PyTorch)."""
        if not self._mount_sidecars:
            return query, []
        raw_tokens = re.findall(r"[A-Za-z0-9_.:/#-]+", query)
        if not raw_tokens:
            return query, []
        existing_lower = {t.lower() for t in raw_tokens}
        extra: list[str] = []
        extra_seen: set[str] = set()
        max_per_token = max(2, min(4, max_extra))
        for m_name, sc in self._mount_sidecars.items():
            if routed_mounts is not None and m_name not in routed_mounts:
                continue
            if req_ns is not None:
                m_ns_set = self._mount_namespace_sets.get(m_name)
                if m_ns_set is None:
                    m_ns = self._mount_namespaces.get(m_name)
                    m_ns_set = {m_ns} if m_ns else set()
                if m_ns_set and not (m_ns_set & req_ns):
                    continue
            ag = getattr(sc, "alias_graph", None)
            exp_map = getattr(ag, "expansions", None)
            if not exp_map:
                continue
            lower_idx = getattr(sc, "_alias_lower_idx", None)
            if lower_idx is None:
                lower_idx = {str(k).lower(): list(v) for k, v in exp_map.items()}
                setattr(sc, "_alias_lower_idx", lower_idx)
            for tok in raw_tokens:
                cand_list = exp_map.get(tok) or lower_idx.get(tok.lower())
                if not cand_list:
                    continue
                added_for_tok = 0
                for target in cand_list:
                    t_str = str(target).strip()
                    t_low = t_str.lower()
                    if not t_str or t_low in existing_lower or t_low in extra_seen:
                        continue
                    extra_seen.add(t_low)
                    extra.append(t_str)
                    added_for_tok += 1
                    if len(extra) >= max_extra:
                        return f"{query} {' '.join(extra)}", extra
                    if added_for_tok >= max_per_token:
                        break
        if not extra:
            return query, []
        return f"{query} {' '.join(extra)}", extra

    def _warm_git_recency_map(self) -> dict[str, float]:
        """Populate cached Git-diff recency prior (`git status --porcelain` + last 5 commits) at index time."""
        now = time.monotonic()
        if self.repo_path is None or _resolve_git_dirs_pure(self.repo_path) is None:
            with self._git_recency_lock:
                self._git_recency_cache = (now, {})
            return {}

        recency: dict[str, float] = {}
        try:
            st = subprocess.run(
                ["git", "-C", str(self.repo_path), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=0.6,
                check=False,
            )
            if st.returncode == 0 and st.stdout:
                for raw_line in st.stdout.splitlines():
                    if len(raw_line) < 4:
                        continue
                    rel = raw_line[3:].strip()
                    if " -> " in rel:
                        rel = rel.split(" -> ", 1)[1].strip()
                    rel = rel.strip('"').replace("\\", "/").lstrip("./")
                    if rel:
                        recency[rel] = max(recency.get(rel, 1.0), 1.15)
        except Exception:
            pass

        try:
            lg = subprocess.run(
                ["git", "-C", str(self.repo_path), "log", "-n", "5", "--name-only", "--pretty=format:__KVH_COMMIT__"],
                capture_output=True,
                text=True,
                timeout=0.6,
                check=False,
            )
            if lg.returncode == 0 and lg.stdout:
                commit_idx = -1
                decay = (1.10, 1.08, 1.06, 1.05, 1.04)
                for raw_line in lg.stdout.splitlines():
                    s = raw_line.strip()
                    if not s:
                        continue
                    if s == "__KVH_COMMIT__":
                        commit_idx += 1
                        continue
                    if 0 <= commit_idx < len(decay):
                        rel = s.replace("\\", "/").lstrip("./")
                        if rel:
                            recency[rel] = max(recency.get(rel, 1.0), decay[commit_idx])
        except Exception:
            pass

        with self._git_recency_lock:
            self._git_recency_cache = (now, recency)
        return recency

    def _get_git_recency_map(self, ttl_s: float = 30.0) -> dict[str, float]:
        """Return cached Git-diff recency prior with zero subprocess spawns during locate/search."""
        if self.repo_path is None:
            return {}
        if _resolve_git_dirs_pure(self.repo_path) is None:
            return {}
        with self._git_recency_lock:
            if self._git_recency_cache is not None:
                _ts, cached_map = self._git_recency_cache
                return cached_map
        return {}

    def _lane1_exact_fastpath(
        self,
        query: str,
        fastpath: dict[str, Any],
        req_ns: set[str] | None,
        allowed_bids: set[int] | None,
        routed_mounts: set[str] | None,
        *,
        has_filters: bool = False,
        path_glob: str | None = None,
        exclude_glob: str | None = None,
        include_tests: bool | None = None,
        ast_kinds: set[str] | None = None,
    ) -> tuple[list[tuple[float, int]], set[int]]:
        """Lane-1 (<2ms) exact symbol / stacktrace `file:line` / error-code lookup."""
        stack_bids: set[int] = set()
        scored: dict[int, float] = {}

        def _passes(b: int) -> bool:
            if b in self.tombstones or b not in self.blocks:
                return False
            if allowed_bids is not None and b not in allowed_bids:
                return False
            if has_filters and not self._bid_passes_query_filters(b, path_glob, exclude_glob, include_tests, ast_kinds):
                return False
            return True

        # 1. Stacktrace `file.py:line` resolution
        for ref in fastpath.get("stacktrace_refs") or ():
            p_hint = str(ref.get("path") or "").replace("\\", "/").lstrip("./")
            lno = int(ref.get("line") or 1)
            if not p_hint:
                continue
            matched_bids: list[int] = []
            for b in self.file_to_bids.get(p_hint, ()):
                if _passes(b):
                    matched_bids.append(b)
            if not matched_bids:
                for b in self._sym_graph.get_file_bids(p_hint, namespaces=req_ns):
                    if _passes(b):
                        matched_bids.append(b)
            if not matched_bids:
                # Suffix fallback (e.g. `foo.py` matching `src/pkg/foo.py`)
                sfx = "/" + p_hint
                for rel_k, b_list in self.file_to_bids.items():
                    if rel_k == p_hint or rel_k.endswith(sfx):
                        for b in b_list:
                            if _passes(b):
                                matched_bids.append(b)
            for b in matched_bids:
                bm = self.blocks[b]
                ls = int(getattr(bm, "line_start", 1) or 1)
                le = int(getattr(bm, "line_end", ls) or ls)
                if ls <= lno <= le:
                    sc = 25.0
                else:
                    dist = min(abs(lno - ls), abs(lno - le))
                    sc = max(12.0, 22.0 - 0.05 * dist)
                if sc > scored.get(b, 0.0):
                    scored[b] = sc
                stack_bids.add(b)

        # 2. Exact identifiers via symbol graph (when multi-token query contains CamelCase/snake_case symbols)
        for ident in (fastpath.get("exact_identifiers") or ())[:4]:
            if ident.strip() == query.strip():
                continue
            for b, sc_s, _sy in self._sym_graph.find_symbol(
                ident,
                self.tombstones,
                allowed_bids=allowed_bids,
                top_k=4,
                namespaces=req_ns,
                line_start_fn=self.blocks.get_line_start,
                mount_names=routed_mounts,
            ):
                if _passes(b) and sc_s >= 7.0:
                    scored[b] = max(scored.get(b, 0.0), float(sc_s))

        ranked = sorted(((sc, b) for b, sc in scored.items()), key=lambda x: (-x[0], x[1]))
        return ranked, stack_bids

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
        include_graph_stubs: bool = False,
        git_recency_boost: bool = True,
        reranker: Any = None,
        rerank_top_k: int = 16,
        rerank_alpha: float = 0.75,
        skip_rerank_on_exact_hit: bool = True,
        compact: bool = False,
    ) -> dict:
        with self._rlock:
            t_req0 = time.perf_counter()
            if len(self.blocks) == 0:
                empty_loc = {
                    "query": query,
                    "mode": self.mode,
                    "search_ms": 0.0,
                    "rerank_ms": 0.0,
                    "reranker_ms": 0.0,
                    "reranked": False,
                    "reranker_applied": False,
                    "reranker_model": None,
                    "reranker_status": "disabled",
                    "reranker_skipped": None,
                    "server_total_ms": 0.0,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "hits": [],
                    "graph_dependencies": [],
                    "tombstoned_skipped": len(self.tombstones),
                }
                if include_graph_stubs:
                    empty_loc["graph_stubs"] = []
                return empty_loc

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

            # Run Level-0 fused routing (Voronoi centroids + 32 KB exact-symbol bitsets) FIRST so
            # cold LRU-evicted shards (`symbol_graph.bin`, `tlb_*`, `ann_*`) are NEVER thrashed!
            routed_mounts: set[str] | None = None
            l0_pinned_mounts: list[str] = []
            q_vec_once: np.ndarray | None = None
            if (
                self._is_cpu_mode
                and self._cpu_dense is not None
                and len(self._image_mounts) > 0
                and (
                    self._level0_top_m is not None
                    or len(self._image_mounts) > self._level0_shard_threshold
                )
                and len(self._cpu_dense._l0_router) > 0
            ):
                eff_m = int(self._level0_top_m) if self._level0_top_m is not None else min(16, max(4, self._level0_shard_threshold))
                q_sym_ids = extract_exact_symbol_hash_ids(
                    query,
                    n_buckets=self._cpu_dense._l0_router.n_tok_buckets,
                    fallback_long_ident=False,
                )
                l0_hits, l0_pinned_mounts, q_vec_once = self._cpu_dense.route_shards_with_meta(
                    query,
                    top_m=eff_m,
                    namespaces=req_ns,
                    query_tok_ids=q_sym_ids,
                )
                if l0_hits:
                    routed_mounts = {s for s, _ in l0_hits}

            self._ensure_sym_graph_ready(need_in_edges=(expand_graph or include_graph_stubs), mount_names=routed_mounts)

            # Pre-scoring candidate masking when filters are active so TLB & IVF ANN never starve on top-128!
            eff_allowed = allowed_bids
            if has_filters:
                eff_allowed = self._build_filtered_allowed_bids(
                    req_ns, allowed_bids, path_glob, exclude_glob, include_tests, ast_kinds,
                )

            sym_raw = self._sym_graph.find_symbol(
                query,
                self.tombstones,
                allowed_bids=eff_allowed,
                top_k=min(16 if has_filters else 8, max(8, tk * 2)),
                namespaces=req_ns,
                line_start_fn=self.blocks.get_line_start,
                mount_names=routed_mounts,
            )
            if has_filters and sym_raw:
                sym_raw = [
                    (b, sc, sy) for b, sc, sy in sym_raw
                    if self._bid_passes_query_filters(b, path_glob, exclude_glob, include_tests, ast_kinds)
                ]
            is_nl, wants_docs, lex_query, sym_matches = _classify_search_query(query, sym_raw)
            strong_sym_bids = {b for b, w in sym_matches if w >= 8.5}

            # Always preserve the full L0 top-M shard set (avoid dropping centroid-routed shards when
            # secondary path/filename tokens collide in a bitset); add any strong AST symbol owner shards.
            if routed_mounts is not None and strong_sym_bids:
                for b_s in strong_sym_bids:
                    ent = self.blocks._find_mount_for_bid(int(b_s))
                    if ent is not None:
                        routed_mounts.add(ent.mount_name)
            nl_query_words = [
                w for w in re.findall(r"[A-Za-z0-9_]+", query) if w.lower() not in _NL_STOPWORDS and len(w) >= 2
            ] if is_nl else []

            if self._is_cpu_mode:
                t0 = time.perf_counter()
                has_lean_corpus = any(rp.lower().endswith(".lean") for rp in self.file_to_bids)
                moe_route = route_retrieval_experts(
                    query,
                    has_dense=bool(self.mode == "hybrid_cpu" and self._cpu_dense is not None),
                    has_ast=bool(self.ast_breadcrumbs),
                    dense_domain=getattr(self._embedder, "domain", None),
                    wants_docs=wants_docs,
                    has_lean_corpus=has_lean_corpus,
                )
                is_lean_tactic = bool(moe_route.get("is_lean4_tactic_state"))
                fastpath_sig = moe_route.get("fastpath_signals") or parse_query_fastpath_signals(query)
                run_lane1_fastpath = bool(
                    fastpath_sig.get("has_exact_signal")
                    and (
                        not is_lean_tactic
                        or fastpath_sig.get("stacktrace_refs")
                        or fastpath_sig.get("error_codes")
                    )
                )
                lane1_ranked, lane1_stack_bids = (
                    self._lane1_exact_fastpath(
                        query,
                        fastpath_sig,
                        req_ns,
                        eff_allowed,
                        routed_mounts,
                        has_filters=has_filters,
                        path_glob=path_glob,
                        exclude_glob=exclude_glob,
                        include_tests=include_tests,
                        ast_kinds=ast_kinds,
                    )
                    if run_lane1_fastpath
                    else ([], set())
                )
                eff_query, sidecar_expansions = self._expand_query_with_sidecars(query, req_ns, routed_mounts)
                if moe_route["domain"] == "lean4":
                    eff_lex_query = query
                else:
                    eff_lex_query = " ".join(_expand_nl_stems(nl_query_words)) if (is_nl and nl_query_words) else lex_query
                if sidecar_expansions:
                    eff_lex_query = f"{eff_lex_query} {' '.join(sidecar_expansions)}"
                q_ids = self.tok.encode(eff_lex_query, add_special_tokens=False)
                q_set = set(int(x) for x in q_ids)
                candidates: list[tuple[float, int]] = []
                allow_default_base = (req_ns is None) or (self.default_namespace in req_ns)
                stage_pool = max(
                    128 if (is_nl or has_filters or moe_route["domain"] == "lean4") else 64,
                    tk * 10 if moe_route["domain"] == "lean4" else tk * 8,
                )
                meta_cache: dict[int, tuple[str, str, str, str, str] | None] = {}

                def _cached_meta(bid_q: int) -> tuple[str, str, str, str, str] | None:
                    m_q = meta_cache.get(bid_q)
                    if m_q is None and bid_q not in meta_cache:
                        m_q = self._get_bid_meta(bid_q)
                        meta_cache[bid_q] = m_q
                    return m_q

                if self._lex_tlb is not None and self.n_base_blocks > 0 and allow_default_base:
                    pool_k = min(stage_pool if (self.mode == "hybrid_cpu" or has_filters or demote_tests or is_nl) else tk, self.n_base_blocks)
                    for bi, b_sc in self._lex_tlb.score_query_bids(
                        q_ids,
                        bid_offset=0,
                        tombstones=self.tombstones,
                        allowed_bids=eff_allowed,
                        top_k=pool_k,
                    ):
                        candidates.append((float(b_sc), int(bi)))

                if len(self._mount_tlbs) > 0:
                    mount_pool_k = stage_pool if (self.mode == "hybrid_cpu" or has_filters or demote_tests or is_nl) else tk
                    tlb_allowed = eff_allowed if (has_filters or req_ns is None or bool(self._multi_ns_mounts)) else None
                    # For single exact identifier queries, probe the unsplit exact token ID first so
                    # cross-shard IDF inflation on split sub-pieces (e.g. `cuda`, `cc`) never drowns exact hits!
                    q_strip_tlb = query.strip()
                    tlb_hits: list[tuple[int, float]] = []
                    if not is_nl and not sidecar_expansions and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{5,63}", q_strip_tlb):
                        exact_tid = (zlib.crc32(q_strip_tlb.encode("utf-8")) % 262130) + 10
                        tlb_hits = self._mount_tlbs.score(
                            [exact_tid],
                            tombstones=self.tombstones,
                            allowed_bids=tlb_allowed,
                            namespaces=req_ns,
                            top_k=mount_pool_k,
                            mount_names=routed_mounts,
                            on_shard_access=self._touch_mounted_shard,
                        )
                    if not tlb_hits:
                        tlb_hits = self._mount_tlbs.score(
                            q_ids,
                            tombstones=self.tombstones,
                            allowed_bids=tlb_allowed,
                            namespaces=req_ns,
                            top_k=mount_pool_k,
                            mount_names=routed_mounts,
                            on_shard_access=self._touch_mounted_shard,
                        )
                    for m_bid, m_sc in tlb_hits:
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
                        if eff_allowed is not None and bid not in eff_allowed:
                            continue
                        sc = sum(idf_v for tid, idf_v in q_idfs if tid in bm.tok_set)
                        candidates.append((float(sc), int(bid)))

                candidates.sort(key=lambda x: x[0], reverse=True)
                use_neural_nl = False
                score_map_for_exp: dict[int, float] | None = None
                if self.mode == "hybrid_cpu" and self._cpu_dense is not None:
                    pool_n = stage_pool
                    lex_pos = [(sc, bid) for sc, bid in candidates if sc > 0.0][:pool_n]
                    skip_dense_exact_ident = (
                        not is_nl
                        and not has_filters
                        and not is_lean_tactic
                        and not getattr(self._embedder, "is_hash_test", False)
                        and (
                            bool(strong_sym_bids)
                            or (
                                len(re.findall(r"[A-Za-z0-9_.:/-]+", query)) <= 2
                                and bool(_CODE_IDENT_RE.search(query))
                                and bool(lex_pos)
                                and lex_pos[0][0] >= 8.0
                            )
                        )
                    )
                    dense_ranked = (
                        []
                        if skip_dense_exact_ident
                        else self._cpu_dense.score(
                            eff_query,
                            self.tombstones,
                            top_k=pool_n,
                            allowed_bids=eff_allowed,
                            namespaces=req_ns,
                            strict_allowed=has_filters,
                            mount_names=routed_mounts,
                            on_shard_access=self._touch_mounted_shard,
                            query_vec=None if sidecar_expansions else q_vec_once,
                        )
                    )
                    rrf_scores: dict[int, float] = {}
                    use_neural_nl = bool(
                        is_nl
                        and moe_route["domain"] != "lean4"
                        and (self._embedder is not None)
                        and (not getattr(self._embedder, "is_hash_test", False))
                    )
                    if use_neural_nl:
                        w_lex = float(moe_route["weights"]["lexical"])
                        w_den = float(moe_route["weights"]["dense"])
                        k_rrf = 15.0
                        d_top = max(float(dense_ranked[0][0]), 1e-4) if dense_ranked else 1.0
                        d_floor = float(dense_ranked[-1][0]) if dense_ranked else 0.0
                        d_span = max(0.05, d_top - d_floor)
                        for r_i, (_, bid) in enumerate(lex_pos):
                            rrf_scores[bid] = rrf_scores.get(bid, 0.0) + w_lex / (k_rrf + float(r_i))
                        for r_i, (d_sc, bid) in enumerate(dense_ranked):
                            norm_d = max(0.0, (float(d_sc) - d_floor) / d_span)
                            rrf_scores[bid] = rrf_scores.get(bid, 0.0) + w_den / (k_rrf + float(r_i)) + 0.035 * norm_d
                        for bid in list(rrf_scores.keys()):
                            meta = _cached_meta(bid)
                            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                            sym_n = meta[2] if meta is not None else ""
                            scope_n = meta[3] if meta is not None else ""
                            dom_b = classify_retrieval_domain(rel_path=rel_p, ast_symbol=sym_n) if rel_p else "code"
                            is_doc = bool((rel_p and _is_doc_or_tutorial_path(rel_p)) or dom_b == "docs")
                            if is_doc and moe_route["domain"] != "docs":
                                rrf_scores[bid] *= 0.14
                            elif is_doc and moe_route["domain"] == "docs":
                                rrf_scores[bid] *= float(moe_route["domain_multipliers"]["docs"])
                            elif not is_doc and rel_p:
                                ov = _code_path_symbol_overlap(nl_query_words, rel_p, sym_n, scope_n)
                                if ov > 0.0:
                                    rrf_scores[bid] += 0.045 * ov
                                if rel_p.lower().endswith(_HEADER_ONLY_EXTS):
                                    rrf_scores[bid] *= 0.82
                    else:
                        is_hash_emb = bool(getattr(self._embedder, "is_hash_test", False))
                        top_lex = lex_pos[0][0] if lex_pos else 0.0
                        if moe_route["domain"] == "lean4" and not is_hash_emb:
                            w_lex = float(moe_route["weights"]["lexical"])
                            w_den = float(moe_route["weights"]["dense"])
                            rrf_k = float(moe_route.get("rrf_k", 10.0))
                        elif is_hash_emb:
                            w_lex = 1.6 if top_lex >= 8.0 else 1.25
                            w_den = 0.55
                            rrf_k = 60.0
                        else:
                            w_lex = 1.0 if top_lex >= 8.0 else 0.35
                            w_den = 1.0
                            rrf_k = 60.0

                        def _chunk_domain(bid_c: int) -> str:
                            m_c = _cached_meta(bid_c)
                            rp_c = m_c[0] if m_c is not None else (self.blocks[bid_c].rel_path if bid_c in self.blocks else "")
                            sn_c = m_c[2] if m_c is not None else ""
                            return classify_retrieval_domain(rel_path=rp_c, ast_symbol=sn_c)

                        eff_dom_mult = (
                            None
                            if (is_hash_emb and wants_docs is None)
                            else moe_route["domain_multipliers"]
                        )
                        for sc_f, bid in rrf_fuse_ranked_lists(
                            {"lex": lex_pos, "dense": dense_ranked},
                            weights={"lex": w_lex, "dense": w_den},
                            k=rrf_k,
                            domain_by_id=_chunk_domain if eff_dom_mult else None,
                            domain_multipliers=eff_dom_mult,
                        ):
                            rrf_scores[bid] = sc_f
                        for d_sc, bid in dense_ranked:
                            if bid in rrf_scores:
                                rrf_scores[bid] += 1e-5 * float(d_sc)
                        # Equal exact-symbol definition boost across files so Stage-A dense/BM25 picks
                        # the canonical implementation file, while demoting header prototypes vs .c/.py defs
                        # and keeping same-file split continuations strictly below definition headers.
                        if not is_lean_tactic:
                            has_impl_exact = False
                            for bid, sym_w in sym_matches:
                                if sym_w >= 8.5:
                                    m_s = _cached_meta(bid)
                                    rp_s = m_s[0].lower() if m_s is not None else ""
                                    if rp_s.endswith(_IMPL_CODE_EXTS):
                                        has_impl_exact = True
                                        break
                            for bid, sym_w in sym_matches:
                                if sym_w >= 8.5:
                                    m_s = _cached_meta(bid)
                                    rp_s = m_s[0].lower() if m_s is not None else ""
                                    kd_s = m_s[4] if m_s is not None else ""
                                    if has_impl_exact and rp_s.endswith(_HEADER_ONLY_EXTS) and kd_s in ("declaration", "preproc_declaration", "function_declarator", ""):
                                        # Header forward prototype stays below concrete .c/.cpp/.py implementation definition
                                        rrf_scores[bid] = rrf_scores.get(bid, 0.0) + 0.014
                                    else:
                                        impl_bonus = 0.004 if (has_impl_exact and rp_s.endswith(_IMPL_CODE_EXTS)) else 0.0
                                        rrf_scores[bid] = rrf_scores.get(bid, 0.0) + 0.038 + impl_bonus
                                else:
                                    rrf_scores[bid] = rrf_scores.get(bid, 0.0) + 0.005
                        # For literal identifier / macro queries not in AST symbol_graph (e.g. C #define constants),
                        # rank concrete definition sites (`#define SYM`, `SYM =`) strictly above usages/sub-piece hits!
                        q_strip = query.strip()
                        if not strong_sym_bids and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{5,63}", q_strip):
                            def_pat = re.compile(
                                rf"(?:^|\n)[ \t]*(?:#[ \t]*define[ \t]+{re.escape(q_strip)}\b|{re.escape(q_strip)}[ \t]*=)"
                            )
                            top_lex_bids = [b_i for _, b_i in lex_pos[: min(512, len(lex_pos))]]
                            for b_i in top_lex_bids:
                                if b_i in self.tombstones:
                                    continue
                                txt_b = self.blocks[b_i].text if b_i in self.blocks else ""
                                if q_strip in txt_b:
                                    rrf_scores[b_i] = rrf_scores.get(b_i, 0.0) + (
                                        0.085 if def_pat.search(txt_b) else 0.015
                                    )
                    if demote_tests:
                        for bid in list(rrf_scores.keys()):
                            meta = _cached_meta(bid)
                            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                            sym_n = meta[2] if meta is not None else ""
                            if rel_p and _is_test_block(rel_p, sym_n):
                                rrf_scores[bid] *= 0.72
                    fused = sorted(
                        ((sc, bid) for bid, sc in rrf_scores.items() if bid not in self.tombstones),
                        key=lambda x: (-x[0], x[1]),
                    )
                    # 1-hop Subgraph Coherence boost over Stage-A top-64 BEFORE Stage-2 reranking
                    if not strong_sym_bids and not is_lean_tactic:
                        fused = self._apply_subgraph_coherence_boost(
                            fused, is_nl=is_nl, wants_docs=wants_docs, pool_k=64, meta_cache=meta_cache,
                        )
                    # Fast code-aware body stem coverage pre-pass over top-24 DIVERSE Stage-A NL candidates
                    # (max 2 chunks per rel_path so a single verbose file cannot crowd out true implementations).
                    if use_neural_nl and len(fused) > 2:
                        div_head: list[tuple[float, int]] = []
                        div_tail: list[tuple[float, int]] = []
                        div_counts: dict[str, int] = {}
                        for sc_p, bid_p in fused:
                            if len(div_head) >= 24:
                                div_tail.append((sc_p, bid_p))
                                continue
                            m_p = _cached_meta(bid_p)
                            rp_p = m_p[0] if m_p is not None else ""
                            if rp_p and div_counts.get(rp_p, 0) >= 2:
                                div_tail.append((sc_p, bid_p))
                            else:
                                div_head.append((sc_p, bid_p))
                                if rp_p:
                                    div_counts[rp_p] = div_counts.get(rp_p, 0) + 1
                        s_hi_d = max((float(sc_p) for sc_p, _ in div_head), default=1.0)
                        s_hi_d = max(s_hi_d, 1e-6)
                        pre_rescored: list[tuple[float, int]] = []
                        for sc_p, bid_p in div_head:
                            norm_a = max(0.0, float(sc_p) / s_hi_d)
                            m_p = _cached_meta(bid_p)
                            rp_p = m_p[0] if m_p is not None else ""
                            sn_p = m_p[2] if m_p is not None else ""
                            scn_p = m_p[3] if m_p is not None else ""
                            is_doc_p = bool(rp_p and _is_doc_or_tutorial_path(rp_p))
                            val_p = 0.60 * norm_a
                            if rp_p and not is_doc_p and bid_p in self.blocks:
                                bcov = _code_body_coverage(nl_query_words, rp_p, sn_p, self.blocks[bid_p].text)
                                pov = _code_path_symbol_overlap(nl_query_words, rp_p, sn_p, scn_p)
                                val_p += 0.40 * bcov + 0.32 * pov
                                if rp_p.lower().endswith(_HEADER_ONLY_EXTS):
                                    val_p *= 0.78
                            if demote_tests and rp_p and _is_test_block(rp_p, sn_p):
                                val_p *= 0.72
                            if is_doc_p and not wants_docs:
                                val_p *= 0.12
                            pre_rescored.append((val_p, bid_p))
                        pre_rescored.sort(key=lambda x: (-x[0], x[1]))
                        if div_tail:
                            min_ph = pre_rescored[-1][0]
                            div_tail = [(min(sc_t, min_ph - 1e-5 - i * 1e-7), b_t) for i, (sc_t, b_t) in enumerate(div_tail)]
                        fused = pre_rescored + div_tail
                    top_seeds = fused
                    score_map_for_exp = {bid: sc for sc, bid in fused}
                else:
                    top_seeds = candidates
                    if sym_matches:
                        cand_map = {bid: sc for sc, bid in candidates}
                        top_cand_sc = max(cand_map.values(), default=0.0)
                        for sym_rank, (bid, sym_w) in enumerate(sym_matches):
                            if sym_w >= 8.5:
                                # Guarantee exact definition-header block outranks continuation chunks in lexical mode
                                floor_sc = max(float(sym_w) * 2.0, top_cand_sc + 5.0 - sym_rank * 0.25)
                                cand_map[bid] = max(cand_map.get(bid, 0.0), floor_sc)
                            else:
                                cand_map[bid] = max(cand_map.get(bid, 0.0), float(sym_w) * 1.1)
                        top_seeds = sorted(((sc, bid) for bid, sc in cand_map.items()), key=lambda x: (-x[0], x[1]))
                    if demote_tests:
                        demoted: list[tuple[float, int]] = []
                        for sc, bid in top_seeds:
                            meta = _cached_meta(bid)
                            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                            sym_n = meta[2] if meta is not None else ""
                            if rel_p and _is_test_block(rel_p, sym_n):
                                sc *= 0.72
                            demoted.append((sc, bid))
                        demoted.sort(key=lambda x: (-x[0], x[1]))
                        top_seeds = demoted
                    if top_seeds:
                        dom_mult = moe_route["domain_multipliers"]
                        ast_boost = float(moe_route["ast_boost"])
                        routed_seeds: list[tuple[float, int]] = []
                        for sc, bid in top_seeds:
                            meta = _cached_meta(bid)
                            rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                            sym_n = meta[2] if meta is not None else ""
                            dom_b = classify_retrieval_domain(rel_path=rel_p, ast_symbol=sym_n) if rel_p else "code"
                            adj = sc * float(dom_mult.get(dom_b, 1.0))
                            if moe_route["domain"] in ("code", "lean4") and ast_boost > 0.0 and sym_n and dom_b == "code":
                                adj += 0.25 * ast_boost
                            routed_seeds.append((adj, bid))
                        routed_seeds.sort(key=lambda x: (-x[0], x[1]))
                        top_seeds = routed_seeds

                if self.pinned_scopes and top_seeds:
                    scoped_seeds: list[tuple[float, int]] = []
                    for sc, bid in top_seeds:
                        meta = _cached_meta(bid)
                        rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                        if rel_p and path_matches_scopes(rel_p, self.pinned_scopes):
                            sc *= 1.35
                        scoped_seeds.append((sc, bid))
                    scoped_seeds.sort(key=lambda x: (-x[0], x[1]))
                    top_seeds = scoped_seeds
                    if score_map_for_exp is not None:
                        score_map_for_exp = {bid: sc for sc, bid in top_seeds}

                # Lane-1 stacktrace `file:line` + error-code exact fusion
                if lane1_ranked:
                    seed_map = {bid: sc for sc, bid in top_seeds}
                    top_cur = max(seed_map.values(), default=1.0)
                    for r_idx, (l1_sc, l1_bid) in enumerate(lane1_ranked):
                        if l1_bid in lane1_stack_bids:
                            seed_map[l1_bid] = max(seed_map.get(l1_bid, 0.0), top_cur + 10.0 + l1_sc - r_idx * 0.1)
                        elif not strong_sym_bids and l1_sc >= 8.5 and not is_lean_tactic:
                            seed_map[l1_bid] = max(seed_map.get(l1_bid, 0.0), top_cur * 0.95 + 0.04 - r_idx * 0.002)
                    top_seeds = sorted(((sc, bid) for bid, sc in seed_map.items()), key=lambda x: (-x[0], x[1]))
                    if score_map_for_exp is not None:
                        score_map_for_exp = {bid: sc for sc, bid in top_seeds}

                err_codes = fastpath_sig.get("error_codes") or ()
                if err_codes and top_seeds:
                    err_boosted: list[tuple[float, int]] = []
                    for sc, bid in top_seeds:
                        txt_b = self.blocks[bid].text if bid in self.blocks else ""
                        if txt_b and any(ec in txt_b for ec in err_codes):
                            sc *= 1.35
                        err_boosted.append((sc, bid))
                    err_boosted.sort(key=lambda x: (-x[0], x[1]))
                    top_seeds = err_boosted
                    if score_map_for_exp is not None:
                        score_map_for_exp = {bid: sc for sc, bid in top_seeds}

                # Git-diff recency prior + local miss-log calibration (no-op when outside git / no misses)
                recency_map = self._get_git_recency_map() if git_recency_boost else {}
                miss_calib = load_miss_calibrated_weights(self.repo_path) if self.repo_path is not None else {}
                has_miss_calib = bool(miss_calib.get("total_misses", 0))
                if (recency_map or has_miss_calib) and top_seeds:
                    p_boosts = miss_calib.get("path_boosts", {}) if has_miss_calib else {}
                    d_boosts = miss_calib.get("dir_boosts", {}) if has_miss_calib else {}
                    e_boosts = miss_calib.get("ext_boosts", {}) if has_miss_calib else {}
                    boosted_seeds: list[tuple[float, int]] = []
                    for sc, bid in top_seeds:
                        meta = _cached_meta(bid)
                        rel_p = meta[0] if meta is not None else (self.blocks[bid].rel_path if bid in self.blocks else "")
                        if rel_p:
                            norm_r = rel_p.replace("\\", "/").lstrip("./")
                            if norm_r in recency_map and bid not in lane1_stack_bids:
                                sc *= recency_map[norm_r]
                            if has_miss_calib:
                                if norm_r in p_boosts:
                                    sc *= p_boosts[norm_r]
                                par_d = norm_r.rsplit("/", 1)[0] if "/" in norm_r else ""
                                if par_d and par_d in d_boosts:
                                    sc *= d_boosts[par_d]
                                ext_r = Path(norm_r).suffix.lower()
                                if ext_r and ext_r in e_boosts:
                                    sc *= e_boosts[ext_r]
                        boosted_seeds.append((sc, bid))
                    boosted_seeds.sort(key=lambda x: (-x[0], x[1]))
                    top_seeds = boosted_seeds
                    if score_map_for_exp is not None:
                        score_map_for_exp = {bid: sc for sc, bid in top_seeds}

                if has_filters:
                    top_seeds = [
                        (sc, bid) for sc, bid in top_seeds
                        if self._bid_passes_query_filters(bid, path_glob, exclude_glob, include_tests, ast_kinds)
                    ]

                rerank_ms = 0.0
                did_rerank = False
                reranker_status = "disabled"
                reranker_skipped: str | None = None
                rerank_meta_by_bid: dict[int, dict[str, Any]] = {}

                active_rr: Any = None
                if rerank is False:
                    active_rr = None
                elif reranker is not None:
                    if reranker is False or (
                        isinstance(reranker, str)
                        and reranker.strip().lower() in ("off", "none", "false", "0", "disabled")
                    ):
                        active_rr = None
                    elif isinstance(reranker, (str, Path)):
                        active_rr = self._get_or_create_step1_reranker(reranker)
                    else:
                        active_rr = reranker
                elif self._reranker is not None:
                    active_rr = self._reranker
                else:
                    env_rr = env_reranker_spec()
                    if env_rr:
                        active_rr = self._get_or_create_step1_reranker(env_rr)

                reranker_model_name = reranker_model_label(active_rr) if active_rr is not None else None

                # Rule 1 (Fast-path bypass): if lane1_exact returned an unambiguous exact file:line
                # stacktrace or exact symbol definition hit at rank 1, skip cross-encoder completely.
                rank1_bid = top_seeds[0][1] if top_seeds else -1
                unambiguous_stack = bool(
                    top_seeds
                    and rank1_bid in lane1_stack_bids
                    and (
                        len(lane1_stack_bids) == 1
                        or (len(lane1_ranked) >= 2 and lane1_ranked[0][0] > lane1_ranked[1][0])
                    )
                )
                unambiguous_sym = bool(
                    top_seeds
                    and not is_nl
                    and rank1_bid in strong_sym_bids
                    and (
                        len(strong_sym_bids) == 1
                        or (len(sym_matches) >= 2 and sym_matches[0][1] > sym_matches[1][1])
                    )
                )
                unambiguous_l1_ident = bool(
                    top_seeds
                    and not is_nl
                    and lane1_ranked
                    and rank1_bid == lane1_ranked[0][1]
                    and lane1_ranked[0][0] >= 8.5
                    and (len(lane1_ranked) == 1 or lane1_ranked[0][0] > lane1_ranked[1][0])
                )
                legacy_short_ident_skip = bool(
                    rerank is None
                    and reranker is None
                    and not is_nl
                    and (
                        bool(strong_sym_bids)
                        or bool(lane1_stack_bids)
                        or (len(re.findall(r"[A-Za-z0-9_.:/-]+", query)) <= 2 and bool(_CODE_IDENT_RE.search(query)))
                    )
                )
                is_hash_rr = bool(getattr(active_rr, "is_hash_test", False))
                is_colbert_rr = bool(
                    active_rr is not None
                    and (
                        isinstance(active_rr, (ColBertCodeReranker, ColBertLeanReranker))
                        or getattr(active_rr, "kind", None) in ("colbert_4view", "colbert_lean_tok")
                    )
                )
                exact_anchors = (
                    _extract_exact_code_anchors(query)
                    if (is_colbert_rr and not is_hash_rr and not is_lean_tactic and rerank is not True)
                    else []
                )
                exact_anchor_fastpath = False
                if exact_anchors and skip_rerank_on_exact_hit and top_seeds:
                    top3_texts = [
                        self.blocks[bid].text
                        for _, bid in top_seeds[:3]
                        if bid in self.blocks and self.blocks[bid].text
                    ]
                    if top3_texts and all(any(anc in txt for txt in top3_texts) for anc in exact_anchors):
                        k_rr = max(1, min(len(top_seeds), int(rerank_top_k)))
                        head_cands = [
                            {
                                "block_id": int(bid),
                                "rel_path": self.blocks[bid].rel_path if bid in self.blocks else "",
                                "symbol_name": self.blocks[bid].symbol_name if bid in self.blocks else "",
                                "enclosing_scope": self.blocks[bid].enclosing_scope if bid in self.blocks else "",
                                "ast_kind": self.blocks[bid].ast_kind if bid in self.blocks else "",
                                "text": self.blocks[bid].text if bid in self.blocks else "",
                                "score": float(sc_i),
                            }
                            for sc_i, bid in top_seeds[:k_rr]
                        ]
                        is_cold_rr = not getattr(active_rr, "is_loaded", True)
                        uncached_fn = getattr(active_rr, "count_uncached_candidates", None)
                        n_misses = int(uncached_fn(head_cands)) if callable(uncached_fn) else (1 if is_cold_rr else 0)
                        if is_cold_rr or n_misses > 0:
                            exact_anchor_fastpath = True

                skip_exact_fastpath = bool(
                    active_rr is not None
                    and not is_hash_rr
                    and not is_lean_tactic
                    and rerank is not True
                    and (
                        (skip_rerank_on_exact_hit and (unambiguous_stack or unambiguous_sym or unambiguous_l1_ident))
                        or legacy_short_ident_skip
                    )
                )

                if active_rr is not None and not is_reranker_available(active_rr):
                    reranker_status = "unavailable"
                elif unambiguous_stack and skip_exact_fastpath:
                    reranker_status = "skipped"
                    reranker_skipped = "lane1_exact"
                elif exact_anchor_fastpath:
                    reranker_status = "exact_anchor_fastpath"
                    reranker_skipped = "exact_anchor"
                elif skip_exact_fastpath and not (exact_anchors and is_colbert_rr):
                    reranker_status = "skipped"
                    reranker_skipped = "lane1_exact"
                elif active_rr is not None and is_reranker_available(active_rr) and top_seeds:
                    if isinstance(active_rr, OnnxCrossEncoderReranker) and active_rr is self._reranker:
                        top_seeds, rerank_ms, did_rerank = self._rerank_stage2_cpu(
                            query,
                            top_seeds,
                            is_nl=is_nl,
                            strong_sym_bids=strong_sym_bids,
                            demote_tests=demote_tests,
                            wants_docs=wants_docs,
                            query_words=nl_query_words,
                            meta_cache=meta_cache,
                        )
                        reranker_status = "applied" if did_rerank else "unavailable"
                    else:
                        top_seeds, rerank_ms, did_rerank, reranker_status, rerank_meta_by_bid = (
                            self._rerank_step1_candidates(
                                query,
                                top_seeds,
                                active_rr,
                                top_k=rerank_top_k,
                                alpha=rerank_alpha,
                            )
                        )
                    if did_rerank:
                        score_map_for_exp = {bid: sc for sc, bid in top_seeds}

                # Post-rerank per-file diversity cap (max 1 per rel_path in top-3, max 2 in top-5 for NL queries)
                if is_nl and self.mode == "hybrid_cpu":
                    top_seeds = self._apply_per_file_diversity_cap(top_seeds, is_nl=True, meta_cache=meta_cache)

                if has_filters:
                    # Keep graph expansion strictly respecting query filters too
                    top, dep_ptrs = self._merge_graph_expansion(
                        top_seeds, tk * 2, eff_allowed, expand_graph,
                        score_map=score_map_for_exp, is_nl_query=use_neural_nl,
                        mount_names=routed_mounts,
                    )
                    top = [
                        (sc, bid) for sc, bid in top
                        if self._bid_passes_query_filters(bid, path_glob, exclude_glob, include_tests, ast_kinds)
                    ]
                    if is_nl and self.mode == "hybrid_cpu":
                        top = self._apply_per_file_diversity_cap(top, is_nl=True, meta_cache=meta_cache)
                    top = top[:tk]
                else:
                    top, dep_ptrs = self._merge_graph_expansion(
                        top_seeds, tk, eff_allowed, expand_graph,
                        score_map=score_map_for_exp, is_nl_query=use_neural_nl,
                        mount_names=routed_mounts,
                    )
                    if is_nl and self.mode == "hybrid_cpu":
                        top = self._apply_per_file_diversity_cap(top, is_nl=True, meta_cache=meta_cache)[:tk]
                search_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                hits = [self._hit_dict(i + 1, bid, sc) for i, (sc, bid) in enumerate(top)]
                if rerank_meta_by_bid:
                    for h in hits:
                        rm = rerank_meta_by_bid.get(int(h["block_id"]))
                        if rm is not None:
                            h.update(rm)
                related_headers: list[dict[str, str]] = []
                if expand_graph and hits:
                    related_headers = self._discover_c_related_headers(
                        hits,
                        query=query,
                        max_headers=5,
                        namespaces=req_ns,
                        allowed_bids=allowed_bids,
                    )
                    if related_headers:
                        seen_dep_ptrs = set(dep_ptrs)
                        for rh in related_headers:
                            ptr = f"{rh['from_file']} -> {rh['rel_path']}"
                            if ptr not in seen_dep_ptrs:
                                seen_dep_ptrs.add(ptr)
                                dep_ptrs.append(ptr)
                graph_stubs: list[dict[str, Any]] = []
                if include_graph_stubs and top:
                    graph_stubs = self._sym_graph.pack_1hop_stubs(
                        [bid for _, bid in top[:4]],
                        self.tombstones,
                        allowed_bids=eff_allowed,
                        blocks=self.blocks,
                        max_stubs=8,
                        mount_names=routed_mounts,
                        cochange_graph=self._get_cochange_graph(),
                    )
                srv_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                if compact:
                    compact_hits = [
                        {
                            "rel_path": h["rel_path"],
                            "line_start": h["line_start"],
                            "line_end": h["line_end"],
                            "score": round(float(h.get("score", 0.0)), 3),
                            "symbol_name": h.get("symbol_name", ""),
                            "text": _compact_one_line_snippet(
                                h.get("text", ""),
                                symbol_name=str(h.get("symbol_name") or ""),
                                max_chars=56,
                            ),
                        }
                        for h in hits
                    ]
                    out_loc = {
                        "query": query,
                        "compact": True,
                        "search_ms": round(search_ms, 2),
                        "reranker_status": reranker_status,
                        "hits": compact_hits,
                    }
                    if did_rerank:
                        out_loc["reranker_applied"] = True
                        out_loc["reranker_ms"] = round(rerank_ms, 2)
                    if reranker_skipped is not None:
                        out_loc["reranker_skipped"] = reranker_skipped
                    if include_graph_stubs:
                        out_loc["graph_stubs"] = graph_stubs
                    if expand_graph:
                        out_loc["related_headers"] = related_headers
                    return out_loc
                out_loc = {
                    "query": query,
                    "mode": self.mode,
                    "search_ms": search_ms,
                    "rerank_ms": rerank_ms,
                    "reranker_ms": rerank_ms,
                    "reranked": did_rerank,
                    "reranker_applied": did_rerank,
                    "reranker_model": reranker_model_name,
                    "reranker_status": reranker_status,
                    "reranker_skipped": reranker_skipped,
                    "sidecar_expanded": bool(sidecar_expansions),
                    "sidecar_expansions": sidecar_expansions,
                    "server_total_ms": srv_ms,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "tombstoned_skipped": len(self.tombstones),
                    "retrieval_route": {
                        "domain": moe_route["domain"],
                        "primary_lane": moe_route.get("primary_lane", "lane2_code"),
                        "lanes": moe_route.get("lanes", {}),
                        "exact_lane_active": bool(moe_route.get("exact_lane_active", False)),
                        "dense_expert": moe_route["dense_expert"],
                        "fallback_mode": moe_route["fallback_mode"],
                        "git_recency_active": bool(recency_map),
                    },
                    "graph_dependencies": dep_ptrs,
                    "hits": hits,
                }
                if include_graph_stubs:
                    out_loc["graph_stubs"] = graph_stubs
                if expand_graph:
                    out_loc["related_headers"] = related_headers
                return out_loc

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
        selector_backend: str = "auto",
        tau_abst: float | None = None,
        tau_sel: float | None = None,
    ) -> dict:
        """Select optimal code blocks via Tier-1.5 cross-encoder+graph (`bge-reranker-v2-m3`) or Tier-2 3-bit KV."""
        backend_req = str(selector_backend or "auto").strip().lower()
        use_tier15_reranker = (
            is_reranker_available(self._reranker)
            and (
                backend_req == "reranker"
                or (backend_req == "auto" and bool(getattr(self._reranker, "is_strong_code_reranker", False)))
            )
        )
        lock_cm = self._rlock if (self._is_cpu_mode or use_tier15_reranker) else self._wlock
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
                rerank=(False if use_tier15_reranker else None),
            )
            cand_all = loc["hits"]

            # Tier-1.5 Graph-Augmented Cross-Encoder Selection (Hunt 4 winner: 87.8% F1, 75ms, 0 B/tok KV disk!)
            if use_tier15_reranker and cand_all:
                assert self._reranker is not None
                pool = list(cand_all[: min(cand_k, max(24, self._reranker_top_n))])
                passages = []
                for h in pool:
                    bid_i = int(h["block_id"])
                    raw_t = self.blocks[bid_i].text if bid_i in self.blocks else ""
                    if raw_t.startswith("/* === FILE:"):
                        nl = raw_t.find("\n")
                        raw_t = raw_t[nl + 1 :] if nl >= 0 else raw_t
                    passages.append(f"[FILE: {h['rel_path']}]\n{raw_t[:1400]}")
                tr0 = time.perf_counter()
                ce_raw = self._reranker.score_pairs(query, passages, batch_size=min(24, len(passages)))
                rr_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
                if ce_raw is not None and len(ce_raw) == len(pool):
                    ce_probs = 1.0 / (1.0 + np.exp(-np.clip(ce_raw.astype(np.float64), -12.0, 12.0)))
                    max_prob = float(np.max(ce_probs)) if ce_probs.size else 0.0
                    abstained = bool(tau_abst is not None and max_prob < float(tau_abst))
                    order = sorted(range(len(pool)), key=lambda i: (-float(ce_probs[i]), i))
                    if abstained:
                        chosen_idxs: list[int] = []
                    elif tau_sel is not None:
                        chosen_idxs = [i for i in order if float(ce_probs[i]) >= float(tau_sel)][:max_sel]
                        if not chosen_idxs:
                            chosen_idxs = order[:1]
                    else:
                        chosen_idxs = order[:max_sel]

                    sel_bids = [int(pool[i]["block_id"]) for i in chosen_idxs]
                    score_by_bid = {int(pool[i]["block_id"]): float(ce_probs[i]) for i in range(len(pool))}
                    _, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
                    deps_list: list[str] = []
                    if expand_graph and sel_bids:
                        self._ensure_sym_graph_ready(need_in_edges=False)
                        extra_bids, graph_deps = self._sym_graph.expand_bids(
                            sel_bids,
                            tombstones=self.tombstones,
                            allowed_bids=allowed_bids,
                            depth=1,
                            max_extra=max(2, min(4, max_sel)),
                        )
                        # Append 1-hop graph neighbors when slots remain under max_sel (closes multi-hop gap!)
                        if len(sel_bids) < max_sel and extra_bids:
                            sel_set = set(sel_bids)
                            for eb in extra_bids:
                                if eb not in sel_set and len(sel_bids) < max_sel:
                                    sel_bids.append(int(eb))
                                    sel_set.add(int(eb))
                                    score_by_bid.setdefault(int(eb), max(0.01, max_prob * 0.5))
                        # Also synthesize deterministic AST file->file edges among all selected blocks!
                        seen_deps: set[str] = set()
                        deps_list = []
                        sel_set_final = set(sel_bids)
                        for u in sel_bids:
                            mu = self._get_bid_meta(u)
                            if mu is None:
                                continue
                            out_nbs, _ = self._sym_graph.get_out_edges_with_types(u)
                            for v in out_nbs:
                                if v == u or v not in sel_set_final:
                                    continue
                                mv = self._get_bid_meta(v)
                                if mv is None or mv[0] == mu[0]:
                                    continue
                                ptr = f"{mu[0]} -> {mv[0]}"
                                if ptr not in seen_deps:
                                    seen_deps.add(ptr)
                                    deps_list.append(ptr)
                        for gd in graph_deps:
                            if gd not in seen_deps:
                                seen_deps.add(gd)
                                deps_list.append(gd)
                        deps_list = deps_list[: max(4, max_sel)]

                    sel_hits = [
                        self._hit_dict(i + 1, bid, score_by_bid.get(bid, 0.0))
                        for i, bid in enumerate(sel_bids)
                    ]
                    pkt = _format_selector_packet(query, sel_hits, len(cand_all), deps=deps_list, max_tokens=max_tokens)
                    return {
                        "query": query,
                        "mode": self.mode,
                        "synthesis_mode": "verbatim_select_tier15_reranker_graph",
                        "reranker_model": self._reranker.model_id,
                        "reranker_variant": self._reranker.onnx_variant,
                        "reranker_max_prob": round(max_prob, 4),
                        "abstained": abstained,
                        "max_new_tokens": 0,
                        "candidate_blocks": len(cand_all),
                        "selected_blocks": len(sel_hits),
                        "selector_parsed_bids": sel_bids,
                        "dependencies": deps_list,
                        "search_ms": loc["search_ms"],
                        "rerank_ms": rr_ms,
                        "disk_read_ms": 0.0,
                        "page_in_ms": 0.0,
                        "gpu_ttft_ms": 0.0,
                        "gpu_decode_ms": 0.0,
                        "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                        "paged_tokens": sum(len(self.blocks[int(h["block_id"])].token_ids) for h in sel_hits if int(h["block_id"]) in self.blocks),
                        "hits": sel_hits,
                        "context_packet": pkt,
                    }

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
            hit_by_bid = {int(h["block_id"]): h for h in cand_hits}
            cand_rel_paths = {h["rel_path"] for h in cand_hits}
            valid_dep_names = cand_rel_paths | {Path(rp).name for rp in cand_rel_paths}

            # Detect strong exact-symbol anchors so Tier-2 never drops a rank-#1 exact AST needle!
            req_ns_s, allowed_bids_s = self._allowed_bids_for_namespaces(namespace, namespaces)
            self._ensure_sym_graph_ready(need_in_edges=False)
            sym_raw_s = self._sym_graph.find_symbol(
                query,
                self.tombstones,
                allowed_bids=allowed_bids_s,
                top_k=min(8, max(4, max_sel)),
                namespaces=req_ns_s,
                line_start_fn=self.blocks.get_line_start,
            )
            is_nl_s, _wants_docs_s, _lex_q_s, sym_matches_s = _classify_search_query(query, sym_raw_s)
            strong_sym_bids_s = {b for b, w in sym_matches_s if w >= 8.5}
            anchor_bids = (
                [b for b in cand_bids if b in strong_sym_bids_s][: min(2, max_sel)]
                if (not is_nl_s and strong_sym_bids_s)
                else []
            )

            win_max_blocks = 24
            max_r1_windows = 2 if (self.mode == "mock_triton" and max_tok <= 8) else 4

            def _pack_windows(hits_seq: list[dict]) -> list[list[dict]]:
                ws_out: list[list[dict]] = []
                cur_w: list[dict] = []
                cur_tok = len(self._hdr_ids)
                for h_i in hits_seq:
                    blen = len(self.blocks[int(h_i["block_id"])].token_ids)
                    est_tail = (len(cur_w) + 1) * 14 + 180
                    if cur_w and (len(cur_w) >= win_max_blocks or cur_tok + blen + est_tail > seq_budget - 16):
                        ws_out.append(cur_w)
                        if len(ws_out) >= max_r1_windows:
                            cur_w = []
                            break
                        cur_w = []
                        cur_tok = len(self._hdr_ids)
                    cur_w.append(h_i)
                    cur_tok += blen
                if cur_w and len(ws_out) < max_r1_windows:
                    ws_out.append(cur_w)
                return ws_out

            windows = _pack_windows(cand_hits)

            total_disk_read_ms = 0.0
            total_page_in_ms = 0.0
            total_q_pref_ms = 0.0
            total_first_upper_ms = 0.0
            total_decode_ms = 0.0
            total_paged_tokens = 0
            total_spec_passes = 0
            total_spec_accepted = 0
            total_spec_drafted = 0
            raw_deps: list[Any] = []
            use_files_v2 = (self._selector_prompt_format == "task_first_files_slot_v2")
            use_lines_slot_v3 = (self._selector_prompt_format == "map_first_lines_slot_v3")
            use_local_idx = (self.mode == "mock_triton") or use_files_v2 or use_lines_slot_v3

            def _run_selector_window(
                win_hits: list[dict],
                win_limit: int,
                win_tok_cap: int,
                allow_abstain: bool = True,
            ) -> tuple[list[int], bool, bool]:
                """Page one <=24-block window into 3-bit KV and run budget-closed grammar-constrained decode.

                Returns `(selected_bids, valid_json_ok, abstained)`.
                """
                nonlocal total_disk_read_ms, total_page_in_ms, total_q_pref_ms
                nonlocal total_first_upper_ms, total_decode_ms, total_paged_tokens
                nonlocal total_spec_passes, total_spec_accepted, total_spec_drafted

                win_bids = [int(h["block_id"]) for h in win_hits]
                win_paths = [str(h["rel_path"]) for h in win_hits]
                p_info = self._store.page_in_blocks_to_triton_cache(self._model, [-1] + win_bids, self._cache)

                if use_lines_slot_v3:
                    cmap = "\n".join(
                        f"{h['rel_path']}:{int(h.get('line_start', 1))}-{int(h.get('line_end', 1))} => {i}"
                        for i, h in enumerate(win_hits)
                    )
                    gram_bids: list[int] = list(range(len(win_hits)))
                    abstain_hint = (
                        ' If NO block in the map answers the task, reply {"bids":[],"deps":[]}.'
                        if allow_abstain
                        else ""
                    )
                    sel_suf = (
                        f"\n--- END ARCHIVE ---\n"
                        f"Candidate block map (path:lines => slot):\n{cmap}\n\n"
                        f"Task: {query}\n"
                        f"Select up to {win_limit} relevant slot IDs from the map above and optional short file->file dependency pointers.{abstain_hint}\n"
                        f"Reply ONLY with valid JSON: {{\"bids\":[...],\"deps\":[\"a->b\"]}}{self._c_post}"
                        f"{{\"bids\":["
                    )
                    json_prefix = '{"bids":['
                elif use_files_v2:
                    cmap = "\n".join(
                        f"{h['rel_path']}:{int(h.get('line_start', 1))}-{int(h.get('line_end', 1))} => {i}"
                        for i, h in enumerate(win_hits)
                    )
                    gram_bids: list[int] = list(range(len(win_hits)))
                    abstain_hint = (
                        ' If NO block in the map answers the task, reply {"files":[],"bids":[],"deps":[]}.'
                        if allow_abstain
                        else ""
                    )
                    sel_suf = (
                        f"\n--- END ARCHIVE ---\n"
                        f"Task: {query}\n"
                        f"Candidate block map (path:lines => slot):\n{cmap}\n\n"
                        f"First list up to {win_limit} relevant file paths, then their slot IDs from the map above and optional short file->file dependency pointers.{abstain_hint}\n"
                        f"Reply ONLY with valid JSON: {{\"files\":[...],\"bids\":[...],\"deps\":[\"a->b\"]}}{self._c_post}"
                        f"{{\"files\":["
                    )
                    json_prefix = '{"files":['
                else:
                    if use_local_idx:
                        cmap = "\n".join(f"{i}:{h['rel_path']}" for i, h in enumerate(win_hits))
                        gram_bids = list(range(len(win_hits)))
                    else:
                        cmap = "\n".join(f"{int(h['block_id'])}:{h['rel_path']}" for h in win_hits)
                        gram_bids = win_bids
                    abstain_hint = (
                        ' If NO block in the map answers the task, reply {"bids":[],"deps":[]}.'
                        if allow_abstain
                        else ""
                    )
                    sel_suf = (
                        f"\n--- END ARCHIVE ---\n"
                        f"Candidate block map (block_id:path):\n{cmap}\n\n"
                        f"Task: {query}\n"
                        f"Select up to {win_limit} relevant block_ids from the map above and optional short file->file dependency pointers.{abstain_hint}\n"
                        f"Reply ONLY with valid JSON: {{\"bids\":[...],\"deps\":[\"a->b\"]}}{self._c_post}"
                        f"{{\"bids\":["
                    )
                    json_prefix = '{"bids":['
                q_toks = self.tok.encode(sel_suf, add_special_tokens=False)
                avail = max(8, seq_budget - int(self._cache.seq_len) - win_tok_cap - 4)
                prompt_tail = q_toks[-avail:]

                grammar = SelectorJSONGrammar(
                    vocab_index=vidx,
                    cand_bids=gram_bids,
                    cand_paths=win_paths,
                    max_selected=win_limit,
                    max_deps=6,
                    allow_empty_bids=bool(allow_abstain or use_local_idx),
                    emit_files_first=use_files_v2,
                )
                res = TTQ.triton_speculative_grammar_decode(
                    self._model,
                    self._cache,
                    prompt_tail,
                    grammar=grammar,
                    max_new_tokens=win_tok_cap,
                    max_draft_k=8,
                    chunk_size=512,
                    use_bf16_dot=False,
                )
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
                raw_json = json_prefix + raw_gen
                win_sel_bids: list[int] = []
                valid_ok = False
                try:
                    obj, _ = json.JSONDecoder().raw_decode(raw_json)
                    if isinstance(obj, dict) and isinstance(obj.get("bids"), list):
                        valid_ok = True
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
                abstained = bool(valid_ok and len(win_sel_bids) == 0)
                return win_sel_bids[:win_limit], valid_ok, abstained

            parsed_bids: list[int] = []
            tournament_rounds = 1
            all_abstained = True
            any_valid_json = False

            if len(windows) == 1:
                # Single-window direct selection (with explicit abstention support)
                w_sel, w_ok, w_abs = _run_selector_window(
                    windows[0], win_limit=max_sel, win_tok_cap=max_tok, allow_abstain=True,
                )
                any_valid_json = w_ok
                all_abstained = w_abs
                parsed_bids = list(w_sel)
            else:
                # 2-Round Hierarchical KV Tournament:
                # Round 1: Evaluate each <=24-block window independently (with abstention on distractor windows)
                r1_per_win = max(2, min(max_sel, max(3, win_max_blocks // max(1, len(windows)))))
                r1_cap = min(max_tok, 48 if not self._selector_adapter_loaded else max_tok)
                r1_survivors: list[int] = []
                windows_with_hits = 0
                for win_hits in windows:
                    w_sel, w_ok, w_abs = _run_selector_window(
                        win_hits, win_limit=r1_per_win, win_tok_cap=r1_cap, allow_abstain=True,
                    )
                    any_valid_json = any_valid_json or w_ok
                    if not w_abs:
                        all_abstained = False
                    if w_sel:
                        windows_with_hits += 1
                        for bid in w_sel:
                            if bid not in r1_survivors:
                                r1_survivors.append(bid)

                # Ensure exact-symbol anchors always advance to the Finals pool
                for ab in anchor_bids:
                    if ab not in r1_survivors:
                        r1_survivors.insert(0, ab)

                # Round 2 (Finals Head-to-Head): pit survivors from all Round-1 windows in one <=24-block cache
                finals_bids = r1_survivors[:win_max_blocks]
                if len(finals_bids) >= 2 and (windows_with_hits >= 2 or len(finals_bids) > max_sel):
                    tournament_rounds = 2
                    finals_hits = [hit_by_bid[b] for b in finals_bids if b in hit_by_bid]
                    raw_deps.clear()
                    f_sel, f_ok, f_abs = _run_selector_window(
                        finals_hits, win_limit=max_sel, win_tok_cap=max_tok, allow_abstain=True,
                    )
                    any_valid_json = any_valid_json or f_ok
                    all_abstained = f_abs and not anchor_bids
                    parsed_bids = list(f_sel)
                else:
                    parsed_bids = list(finals_bids[:max_sel])

            selector_parsed = list(parsed_bids[:max_sel])
            selected_bids: list[int] = []
            # Exact-symbol fast-path preservation: never let Tier-2 drop rank-#1 exact AST anchors
            for ab in anchor_bids:
                if ab not in selected_bids:
                    selected_bids.append(ab)
            for bid in selector_parsed:
                if bid not in selected_bids and len(selected_bids) < max_sel:
                    selected_bids.append(bid)

            abstained_final = bool(any_valid_json and all_abstained and len(selected_bids) == 0)
            if self.mode == "mock_triton" and not self._selector_adapter_loaded and cand_bids:
                # Untrained random-weight mock_triton exercises the full Triton + grammar pipeline
                # above (`selector_parsed_bids`), while keeping Stage-A's ranked hits for deterministic smoke tests.
                selected_bids = cand_bids[: min(max_sel, len(cand_bids))]
                abstained_final = False
            elif not selected_bids and not (self._selector_adapter_loaded and abstained_final):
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
                "exact_anchor_bids": anchor_bids,
                "tournament_rounds": tournament_rounds,
                "abstained": abstained_final,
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
                name,
                tombstones=self.tombstones,
                allowed_bids=allowed_bids,
                top_k=top_k,
                namespaces=req_ns,
                line_start_fn=self.blocks.get_line_start,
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
                    symbol,
                    tombstones=self.tombstones,
                    allowed_bids=allowed_bids,
                    top_k=8,
                    namespaces=req_ns,
                    line_start_fn=self.blocks.get_line_start,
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

    def current_git_head_sha(self) -> str | None:
        """Return active git HEAD SHA using cached pure-Python `.git` reads (zero subprocess spawns)."""
        if self._git_mgr.active_branch_sha:
            return str(self._git_mgr.active_branch_sha)
        if self._git_mgr.base_commit_sha:
            return str(self._git_mgr.base_commit_sha)
        if self.repo_path is not None:
            sha = read_git_head_sha_pure(self.repo_path)
            if sha:
                return sha
        for meta in self._image_mounts.values():
            if isinstance(meta, dict):
                c_sha = meta.get("commit_sha")
                if isinstance(c_sha, str) and c_sha and c_sha != "unknown":
                    return c_sha
        return None

    def _collect_indexed_file_lines(
        self,
        norm_rel: str,
        *,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
    ) -> tuple[str, list[BlockMeta], dict[int, str], int, list[str]]:
        """Reconstruct 1-based indexed lines for `norm_rel` from active workspace/cartridge blocks."""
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
            for _m_name, entry in self.blocks._mounts.items():
                if req_ns is not None and entry.namespace not in req_ns:
                    continue
                snap = entry.ensure_open()
                fmeta = snap.file_stats.get(norm_rel) if snap is not None else None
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

        matched_namespaces = sorted({str(bm.namespace or self.default_namespace) for bm in blocks})
        if len(matched_namespaces) > 1:
            if self.default_namespace in matched_namespaces:
                chosen_ns = self.default_namespace
            else:
                chosen_ns = str(blocks[0].namespace or matched_namespaces[0])
            blocks = [bm for bm in blocks if str(bm.namespace or self.default_namespace) == chosen_ns]
        else:
            chosen_ns = matched_namespaces[0]

        blocks.sort(key=lambda bm: int(bm.block_id))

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

        return chosen_ns, blocks, line_map, max_indexed_line, matched_namespaces

    def _resolve_symbol_to_span(
        self,
        symbol_query: str,
        *,
        rel_path: str | None = None,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
    ) -> tuple[str, int, int, str, str]:
        """Resolve `ClassName.method` / `func` to `(rel_path, line_start, line_end, qual_name, kind)`."""
        from .symbol_edit import _qual_name, _resolve_target_symbol
        from .symbol_graph import extract_file_symbol_defs

        sym_q = str(symbol_query or "").strip()
        if not sym_q:
            raise ValueError("Symbol name must be non-empty.")

        def _check_file(rp: str) -> tuple[str, int, int, str, str] | None:
            _ns, _blocks, line_map, max_line, _mns = self._collect_indexed_file_lines(
                rp, namespace=namespace, namespaces=namespaces
            )
            full_src = "".join(line_map.get(i, "\n") for i in range(1, max_line + 1))
            info = extract_file_symbol_defs(rp, full_src)
            syms = list(info.get("symbols") or [])
            sd, err_code, cands = _resolve_target_symbol(syms, sym_q)
            if sd is not None:
                return rp, int(sd.start_line), int(sd.end_line), _qual_name(sd), str(sd.kind or "symbol")
            if rel_path is not None:
                raise ValueError(
                    f"Symbol {sym_q!r} not found in {rp!r}: {err_code} (candidates: {cands[:12]})"
                )
            return None

        if rel_path is not None and str(rel_path).strip():
            norm_rel = _sanitize_rel_path(str(rel_path))
            hit = _check_file(norm_rel)
            assert hit is not None
            return hit

        self._ensure_sym_graph_ready(need_in_edges=False)
        req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
        q_norm = sym_q.replace("::", ".")
        scope_part, _, leaf = q_norm.rpartition(".")

        cand_bids: list[int] = []
        seen_b: set[int] = set()

        def _push_bid(b: int) -> None:
            bi = int(b)
            if bi in seen_b or bi in self.tombstones or (allowed_bids is not None and bi not in allowed_bids):
                return
            seen_b.add(bi)
            cand_bids.append(bi)

        for key in (sym_q, q_norm.replace(".", "::"), leaf, scope_part):
            if key:
                for b in sorted(self._sym_graph.get_exact_symbol_bids(key)):
                    _push_bid(b)
        for b, _sc, _sy in self._sym_graph.find_symbol(
            sym_q,
            self.tombstones,
            allowed_bids=allowed_bids,
            top_k=24,
            namespaces=req_ns,
            line_start_fn=self.blocks.get_line_start,
        ):
            _push_bid(b)

        # Rank candidate files: exact scope match first, then remaining candidate hits.
        exact_scope_rels: list[str] = []
        other_rels: list[str] = []
        seen_rels: set[str] = set()
        for b in cand_bids:
            meta = self._get_bid_meta(b)
            if meta is None or not meta[0]:
                continue
            rp = meta[0]
            if rp in seen_rels:
                continue
            seen_rels.add(rp)
            b_scope = str(meta[3] or "").replace("::", ".")
            if scope_part and (b_scope == scope_part or b_scope.endswith("." + scope_part)):
                exact_scope_rels.append(rp)
            else:
                other_rels.append(rp)

        for rp in (exact_scope_rels + other_rels)[:24]:
            try:
                hit = _check_file(rp)
            except FileNotFoundError:
                continue
            if hit is not None:
                return hit

        raise ValueError(f"Symbol {sym_q!r} not found in active KVHawk workspace.")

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
            resolved_ns, blocks, line_map, max_indexed_line, matched_namespaces = self._collect_indexed_file_lines(
                norm_rel, namespace=namespace, namespaces=namespaces
            )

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
                "git_head_sha": self.current_git_head_sha(),
            }
            if len(matched_namespaces) > 1:
                res_out["matching_namespaces"] = matched_namespaces
            return res_out

    def read_many(
        self,
        spans: list[dict[str, Any]] | None = None,
        *,
        symbol: str | None = None,
        symbols: list[str] | None = None,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        detail: str = "full",
        max_tokens: int | None = None,
        include_graph_stubs: bool = False,
        session_id: str | None = None,
        force_full: bool = False,
        max_spans: int = 20,
        scrub_secrets: bool | None = None,
        line_numbers: bool | None = None,
    ) -> dict[str, Any]:
        """Batch-read spans or named symbols with optional 3-tier AST skeletonization, 1-hop graph stubs, secret scrubbing, and session delta dedup."""
        work_input: list[dict[str, Any]] = list(spans) if isinstance(spans, list) else []
        if symbol is not None and str(symbol).strip():
            sym_str = str(symbol).strip()
            if (
                len(work_input) == 1
                and isinstance(work_input[0], dict)
                and not work_input[0].get("symbol")
                and work_input[0].get("line_start") is None
                and work_input[0].get("line_end") is None
            ):
                work_input[0] = {**work_input[0], "symbol": sym_str}
            else:
                work_input.append({"symbol": sym_str})
        if symbols is not None:
            for sym_i in symbols:
                if str(sym_i or "").strip():
                    work_input.append({"symbol": str(sym_i).strip()})

        if not work_input:
            raise ValueError("read_many requires a non-empty 'spans', 'symbol', or 'symbols' argument.")
        from .secret_scrubber import scrub_secrets as _scrub_text, scrub_secrets_enabled

        do_scrub = scrub_secrets_enabled(scrub_secrets)
        secrets_redacted_total = 0
        with self._rlock:
            cap = max(1, int(max_spans))
            truncated = len(work_input) > cap
            work_spans = work_input[:cap]
            raw_results: list[dict[str, Any]] = []
            seed_bids: list[int] = []
            seen_seed: set[int] = set()
            for idx, item in enumerate(work_spans):
                if not isinstance(item, dict):
                    raise ValueError(f"read_many spans[{idx}] must be an object.")
                raw_rp = str(item.get("rel_path") or "").strip()
                raw_sym = str(item.get("symbol") or "").strip()
                if not raw_rp and not raw_sym:
                    raise ValueError(f"read_many spans[{idx}] must include 'rel_path' or 'symbol'.")
                ns = item["namespace"] if item.get("namespace") is not None else namespace
                nss = item["namespaces"] if item.get("namespaces") is not None else namespaces

                resolved_sym_label: str | None = None
                resolved_sym_kind: str | None = None
                if raw_sym and item.get("line_start") is None and item.get("line_end") is None:
                    res_rp, ls, le, resolved_sym_label, resolved_sym_kind = self._resolve_symbol_to_span(
                        raw_sym,
                        rel_path=raw_rp or None,
                        namespace=ns,
                        namespaces=nss,
                    )
                    sp_res = self.read_file_span(
                        res_rp,
                        line_start=ls,
                        line_end=le,
                        namespace=ns,
                        namespaces=nss,
                        max_lines=max(400, le - ls + 1),
                    )
                else:
                    ls = int(item["line_start"]) if item.get("line_start") is not None else 1
                    le = int(item["line_end"]) if item.get("line_end") is not None else None
                    sp_res = self.read_file_span(
                        raw_rp,
                        line_start=ls,
                        line_end=le,
                        namespace=ns,
                        namespaces=nss,
                    )
                if do_scrub and isinstance(sp_res.get("text"), str):
                    cleaned_txt, findings = _scrub_text(sp_res["text"], enabled=True)
                    if findings:
                        sp_res = dict(sp_res)
                        sp_res["text"] = cleaned_txt
                        secrets_redacted_total += len(findings)
                if resolved_sym_label is not None:
                    sp_res["symbol"] = resolved_sym_label
                    sp_res["symbol_kind"] = resolved_sym_kind
                if item.get("match_lines") is not None:
                    sp_res["match_lines"] = item["match_lines"]
                if item.get("match_symbols") is not None:
                    sp_res["match_symbols"] = item["match_symbols"]
                elif resolved_sym_label is not None:
                    sp_res["match_symbols"] = [resolved_sym_label, resolved_sym_label.rsplit(".", 1)[-1]]
                raw_results.append(sp_res)
                for b in sp_res.get("blocks_read") or ():
                    bi = int(b)
                    if bi not in seen_seed:
                        seen_seed.add(bi)
                        seed_bids.append(bi)

            raw_tokens_total = sum(estimate_tokens(str(s.get("text") or "")) for s in raw_results)

            eff_detail = (detail or "full").lower().strip()
            if eff_detail != "full" or max_tokens is not None or line_numbers is True:
                sk_packed = pack_spans_skeleton(
                    raw_results,
                    detail=eff_detail,
                    max_tokens=max_tokens,
                    line_numbers=line_numbers,
                )
                packed_spans = sk_packed["spans"]
            else:
                packed_spans = raw_results

            sid = str(session_id).strip() if session_id is not None and str(session_id).strip() else None
            if sid:
                # Preserve pre-skeleton raw token counts before session delta runs
                for sp_i, raw_sp in zip(packed_spans, raw_results):
                    sp_i["tokens_raw"] = estimate_tokens(str(raw_sp.get("text") or ""))
                final_spans, delta_meta = self._session_delta.apply(sid, packed_spans, force_full=bool(force_full))
                tokens_packed = int(delta_meta["tokens_packed"])
            else:
                final_spans = packed_spans
                for sp_i, raw_sp in zip(final_spans, raw_results):
                    r_t = estimate_tokens(str(raw_sp.get("text") or ""))
                    p_t = estimate_tokens(str(sp_i.get("text") or ""))
                    sp_i.setdefault("tokens_raw", r_t)
                    sp_i.setdefault("tokens_packed", p_t)
                    sp_i.setdefault("tokens_saved", max(0, r_t - p_t))
                tokens_packed = sum(int(sp.get("tokens_packed") or 0) for sp in final_spans)
                delta_meta = {}

            for sp in final_spans:
                sp.pop("match_lines", None)
                sp.pop("match_symbols", None)

            tokens_saved = max(0, raw_tokens_total - tokens_packed)
            first_sha = next(
                (s.get("git_head_sha") for s in final_spans if isinstance(s, dict) and s.get("git_head_sha")),
                None,
            )
            out_many: dict[str, Any] = {
                "spans": final_spans,
                "n_spans": len(final_spans),
                "git_head_sha": first_sha,
                "detail": eff_detail,
                "tokens_raw": raw_tokens_total,
                "tokens_packed": tokens_packed,
                "tokens_saved": tokens_saved,
                "secrets_redacted": secrets_redacted_total,
            }
            if sid:
                out_many["session_id"] = sid
                out_many["session_turn"] = delta_meta.get("turn", 1)
                out_many["unchanged_count"] = delta_meta.get("unchanged_count", 0)
                out_many["diff_count"] = delta_meta.get("diff_count", 0)
            if include_graph_stubs:
                self._ensure_sym_graph_ready(need_in_edges=True)
                req_ns, allowed_bids = self._allowed_bids_for_namespaces(namespace, namespaces)
                if not seed_bids:
                    for raw_sp in raw_results:
                        rp_fb = str(raw_sp.get("rel_path") or "").strip()
                        if rp_fb:
                            for fb_b in self._sym_graph.get_file_bids(rp_fb, namespaces=req_ns):
                                if fb_b not in seen_seed and fb_b not in self.tombstones and (
                                    allowed_bids is None or fb_b in allowed_bids
                                ):
                                    seen_seed.add(fb_b)
                                    seed_bids.append(fb_b)
                out_many["graph_stubs"] = (
                    self._sym_graph.pack_1hop_stubs(
                        seed_bids,
                        self.tombstones,
                        allowed_bids=allowed_bids,
                        blocks=self.blocks,
                        max_stubs=8,
                        cochange_graph=self._get_cochange_graph(),
                    )
                    if seed_bids
                    else []
                )
            if truncated:
                out_many["truncated"] = True
                out_many["requested_spans"] = len(work_input)
                out_many["max_spans"] = cap
            return out_many

    def estimate_file_baseline_tokens(
        self,
        rel_path: str,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
    ) -> int:
        """Estimate whole-file token count across live disk repos, `.kvlayer` overlays, and diskless `.kvimage` mounts."""
        with self._rlock:
            norm_rel = _sanitize_rel_path(rel_path)
            if not norm_rel:
                return 0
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
            for b, bm_ov in self._lex_overlay.items():
                if (
                    bm_ov.rel_path == norm_rel
                    and b not in seen_b
                    and b not in self.tombstones
                    and (allowed_bids is None or b in allowed_bids)
                ):
                    seen_b.add(b)
                    cand_bids.append(b)
            if not cand_bids:
                for _m_name, entry in self.blocks._mounts.items():
                    if req_ns is not None and entry.namespace not in req_ns:
                        continue
                    snap = entry.ensure_open()
                    fmeta = snap.file_stats.get(norm_rel) if snap is not None else None
                    if fmeta and fmeta.get("bids"):
                        for lb in fmeta["bids"]:
                            gb = entry.start_bid + int(lb)
                            if gb not in seen_b and gb not in self.tombstones and (allowed_bids is None or gb in allowed_bids):
                                seen_b.add(gb)
                                cand_bids.append(gb)

            blocks = [self.blocks[b] for b in cand_bids if b in self.blocks]
            resolved_ns = self.default_namespace
            if blocks:
                matched_namespaces = sorted({str(bm.namespace or self.default_namespace) for bm in blocks})
                if len(matched_namespaces) > 1:
                    if namespace and str(namespace) in matched_namespaces:
                        chosen_ns = str(namespace)
                    elif self.default_namespace in matched_namespaces:
                        chosen_ns = self.default_namespace
                    else:
                        chosen_ns = str(blocks[0].namespace or matched_namespaces[0])
                    blocks = [bm for bm in blocks if str(bm.namespace or self.default_namespace) == chosen_ns]
                else:
                    chosen_ns = matched_namespaces[0]
                resolved_ns = chosen_ns
                blocks.sort(key=lambda bm: int(bm.block_id))

            block_bytes = 0
            if blocks:
                line_map: dict[int, str] = {}
                for bm in blocks:
                    raw = bm.text
                    if raw.startswith("/* === FILE:"):
                        nl = raw.find("\n")
                        raw = raw[nl + 1 :] if nl >= 0 else ""
                    body_lines = raw.splitlines(keepends=True)
                    ls_b = max(1, int(bm.line_start))
                    for off_i, ln_str in enumerate(body_lines):
                        line_map[ls_b + off_i] = ln_str
                if line_map:
                    ordered = [line_map[k] for k in sorted(line_map)]
                    if len(ordered) > 1:
                        for idx_l in range(len(ordered) - 1):
                            if not ordered[idx_l].endswith(("\n", "\r")):
                                ordered[idx_l] = ordered[idx_l] + "\n"
                    block_bytes = len("".join(ordered).encode("utf-8"))

            has_overlay = (
                resolved_ns != self.default_namespace
                or any(str(getattr(bm, "source", "base")) != "base" for bm in blocks)
                or any(norm_rel in getattr(rec, "files", ()) for rec in self._layer_stack)
            )
            if not has_overlay and self.repo_path is not None:
                try:
                    root_p = Path(self.repo_path).resolve()
                    fp = (root_p / norm_rel).resolve()
                    fp.relative_to(root_p)
                    if fp.is_file():
                        disk_bytes = fp.stat().st_size
                        return (max(disk_bytes, block_bytes) + 3) // 4
                except (OSError, ValueError):
                    pass

            return (block_bytes + 3) // 4 if block_bytes > 0 else 0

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
        reranker: Any = None,
        include_text: bool = True,
        compact: bool = False,
    ) -> dict:
        """Unified agent retrieval endpoint: lexical/ONNX+reranker+graph on CPU or 3-bit KV selector on GPU."""
        want_text = (not bool(compact)) and bool(include_text)
        strat = (strategy or "auto").lower()
        lock_cm = self._rlock if (self._is_cpu_mode and strat not in ("select", "brief")) or self._is_cpu_mode else self._wlock
        with lock_cm:
            head_sha = self.current_git_head_sha()
            if strat == "select" or (strat == "auto" and not self._is_cpu_mode):
                res_s = self.select_blocks(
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
                if not want_text:
                    res_s.pop("context_packet", None)
                res_s["git_head_sha"] = head_sha
                return res_s
            if strat == "brief":
                res_b = self.brief(
                    query,
                    page_blocks=int(top_k),
                    namespace=namespace,
                    namespaces=namespaces,
                    expand_graph=expand_graph,
                )
                if not want_text:
                    res_b.pop("context_packet", None)
                elif max_tokens is not None:
                    res_b["context_packet"] = _format_context_packet(
                        query, res_b["hits"], brief_text=res_b.get("brief") or None, max_tokens=max_tokens,
                    )
                res_b["git_head_sha"] = head_sha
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
                reranker=reranker,
                compact=bool(compact),
            )
            if want_text:
                loc["context_packet"] = _format_context_packet(
                    query,
                    loc["hits"],
                    max_tokens=max_tokens,
                    related_headers=loc.get("related_headers"),
                )
            loc["git_head_sha"] = head_sha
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
            self._erratum_records.pop(ob, None)
        if self._overlay is not None and clean:
            return self._overlay.untombstone(clean)
        return round((time.perf_counter() - t0) * 1000.0, 4)

    def _summarize_new_bids_by_rel(self, bids: Iterable[int]) -> dict[str, str]:
        summaries: dict[str, str] = {}
        for bid in bids:
            bm = self.blocks.get(int(bid))
            if bm is None or bm.rel_path in summaries:
                continue
            summaries[bm.rel_path] = extract_replacement_summary(bm.text, rel_path=bm.rel_path)
        return summaries

    def _record_tombstone_erratum(
        self,
        shadowed_bids: Iterable[int],
        *,
        rel_to_summary: dict[str, str] | None = None,
        default_summary: str = "REMOVED",
        layer_name: str = "",
    ) -> None:
        summary_map = rel_to_summary or {}
        for raw_bid in shadowed_bids:
            bid = int(raw_bid)
            bm = self.blocks.get(bid)
            rel = bm.rel_path if bm is not None else ""
            val = summary_map.get(rel)
            if not val:
                val = f"{default_summary} ({rel})" if (rel and default_summary == "REMOVED") else default_summary
            self._erratum_seq += 1
            self._erratum_records[bid] = TombstoneErratumEntry(
                block_id=bid,
                replacement_value=str(val),
                commit_seq=self._erratum_seq,
                layer_id=str(layer_name),
                rel_path=rel,
            )

    def build_active_erratum(
        self,
        mode: ErratumMode = "salient",
        max_tokens: int = DEFAULT_MAX_ERRATUM_TOKENS,
        tokenizer: Any = None,
    ) -> ErratumPayload:
        """Build the bounded `<= 32`-token `.kvlayer` erratum tail for live tombstones (`arXiv:2606.17107`)."""
        with self._rlock:
            if not self.tombstones:
                return build_kvlayer_erratum((), mode=mode, max_tokens=max_tokens, tokenizer=tokenizer)

            entries: list[TombstoneErratumEntry] = []
            live_summary_cache: dict[str, str | None] = {}
            for bid in sorted(self.tombstones):
                rec = self._erratum_records.get(bid)
                bm = self.blocks.get(bid)
                rel = (rec.rel_path if rec is not None and rec.rel_path else (bm.rel_path if bm is not None else ""))

                if rel:
                    if rel not in live_summary_cache:
                        live_rep_bids = [b for b in self.file_to_bids.get(rel, []) if b not in self.tombstones]
                        live_val: str | None = None
                        if live_rep_bids:
                            live_bm = self.blocks.get(live_rep_bids[-1])
                            if live_bm is not None:
                                live_val = extract_replacement_summary(live_bm.text, rel_path=rel)
                        live_summary_cache[rel] = live_val
                    live_val = live_summary_cache[rel]
                    if live_val is not None:
                        rep_val = live_val
                    elif rec is not None and rec.replacement_value.startswith("SKIPPED ("):
                        rep_val = rec.replacement_value
                    else:
                        rep_val = f"REMOVED ({rel})"
                else:
                    rep_val = rec.replacement_value if rec is not None else "REMOVED"

                entries.append(
                    TombstoneErratumEntry(
                        block_id=int(bid),
                        replacement_value=rep_val,
                        commit_seq=rec.commit_seq if rec is not None else 0,
                        layer_id=rec.layer_id if rec is not None else "",
                        rel_path=rel,
                    )
                )
            return build_kvlayer_erratum(entries, mode=mode, max_tokens=max_tokens, tokenizer=tokenizer)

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
                if old_bids:
                    self._record_tombstone_erratum(old_bids, default_summary=f"SKIPPED ({reason})", layer_name=f"patch:{rel}")
                if self._cpu_dense is not None and old_bids:
                    self._cpu_dense.remove_bids(old_bids)
                self._c_include_cache.pop(rel, None)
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
            self._c_include_cache.pop(rel, None)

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
                            sym_name = ac.symbol_name
                            enc_scope = ac.enclosing_scope
                            def_syms = ac.defined_symbols
                            imps = ac.imports
                            refs = ac.references
                            body_txt = ac.text_body
                            if self._secret_scanner is not None:
                                ok, btxt, kinds = self._secret_scanner.scan_chunk(btxt, policy=self.secret_policy)
                                if kinds:
                                    self.secrets_blocked_chunks += 1
                                if not ok:
                                    continue
                                if kinds and self.secret_policy == "redact":
                                    _, body_txt, _ = self._secret_scanner.scan_chunk(body_txt, policy="redact")
                                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                                    if sym_name:
                                        _, sym_name, _ = self._secret_scanner.scan_chunk(sym_name, policy="redact")
                                    if enc_scope:
                                        _, enc_scope, _ = self._secret_scanner.scan_chunk(enc_scope, policy="redact")
                                    def_syms = tuple(s for s in def_syms if not self._secret_scanner.scan_chunk(s, policy="redact")[2])
                                    imps = tuple(s for s in imps if not self._secret_scanner.scan_chunk(s, policy="redact")[2])
                                    refs = tuple(s for s in refs if not self._secret_scanner.scan_chunk(s, policy="redact")[2])
                            kept_chunks.append(AstChunk(
                                line_start=ac.line_start, line_end=ac.line_end, text=btxt, text_body=body_txt,
                                token_ids=btoks, symbol_name=sym_name, enclosing_scope=enc_scope,
                                ast_kind=ac.ast_kind, defined_symbols=def_syms,
                                imports=imps, references=refs,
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
            if old_bids:
                self._record_tombstone_erratum(
                    old_bids,
                    rel_to_summary=self._summarize_new_bids_by_rel(new_bids),
                    default_summary="REMOVED",
                    layer_name=f"patch:{rel}",
                )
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

    def _touch_mounted_shard(self, mount_name: str) -> None:
        """Mark `mount_name` as most-recently-used and close cold shard mmaps if open count > `max_open_shards`."""
        name = str(mount_name)
        if name not in self._image_mounts:
            return
        if name in self._open_shard_lru:
            self._open_shard_lru.move_to_end(name)
        else:
            self._open_shard_lru[name] = None
        while len(self._open_shard_lru) > self._max_open_shards:
            cold_name, _ = self._open_shard_lru.popitem(last=False)
            if cold_name == name:
                self._open_shard_lru[cold_name] = None
                break
            self.blocks.close_mount_mmap(cold_name)
            self._mount_tlbs.close_shard_mmap(cold_name)
            if self._cpu_dense is not None:
                self._cpu_dense.close_mount_mmap(cold_name)
            self._sym_graph.evict_mounted_graph_mmap(cold_name)

    def mount_image(
        self,
        name: str,
        image_path_or_ref: str | Path,
        namespace: str | None = None,
        verify: bool = True,
        store_dir: str | Path | None = None,
        require_signature: bool = False,
        key_path: str | Path | None = None,
        preserve_namespaces: bool | None = None,
        load_sidecar: bool = True,
        tenant_salt: str | None = None,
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

            # Verify and load `< 1 MiB` `sidecar_v1/` BEFORE mutating workspace mounts so
            # HijackKV `TenantIsolationError` or tamper checks abort atomically.
            sidecar_bundle: Any = None
            sidecar_dir = img_dir / "sidecar_v1"
            if load_sidecar and (sidecar_dir / "sidecar_manifest.json").is_file():
                from .cartridge_sidecar import CartridgeSidecarBundle

                sidecar_bundle = CartridgeSidecarBundle.load(sidecar_dir, tenant_salt=tenant_salt)

            if (
                name in self._image_mounts
                or name in self._lex_mounts
                or (self._overlay is not None and name in self._overlay.cartridges)
            ):
                self.unmount_cartridge(name)

            cache_man = json.loads((img_dir / "cache_manifest.json").read_text(encoding="utf-8"))
            manifest_ns_list = [str(x) for x in (cache_man.get("namespaces") or []) if str(x)]
            preserve_ns = (
                bool(preserve_namespaces)
                if preserve_namespaces is not None
                else (len(set(manifest_ns_list)) > 1)
            )
            block_ns = "" if preserve_ns else ns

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
                    namespace=block_ns,
                    source=f"kvimage:{img_man.get('ref', name)}",
                    on_open=self._touch_mounted_shard,
                )
                attached_blocks = True
                n_mounted = end_b - start_b

                per_ns_bids: dict[str, list[int]] = {}
                if preserve_ns and n_mounted > 0:
                    seen_local: set[int] = set()
                    for _rel, fmeta in snap.file_stats.items():
                        if not isinstance(fmeta, dict):
                            continue
                        f_ns = str(fmeta.get("namespace") or ns)
                        for local_b in fmeta.get("bids") or ():
                            lb = int(local_b)
                            if 0 <= lb < n_mounted:
                                seen_local.add(lb)
                                per_ns_bids.setdefault(f_ns, []).append(start_b + lb)
                    if len(seen_local) < n_mounted:
                        for lb in range(n_mounted):
                            if lb in seen_local:
                                continue
                            raw_meta = snap.get_block_meta_tuple(lb)
                            b_ns = (raw_meta[1] if raw_meta is not None and raw_meta[1] else ns)
                            per_ns_bids.setdefault(b_ns, []).append(start_b + lb)
                all_mount_ns: set[str] = {ns} | set(per_ns_bids.keys())

                if (img_dir / "tlb_idf.bin").is_file():
                    tlb = NumpyTokenTLB.load_mmap(
                        img_dir,
                        n_blocks=snap.n_records,
                        block_size=int(cache_man.get("_block_size", cache_man.get("block_size", self.block_size))),
                        vocab_size=int(cache_man.get("vocab_size", 262144)),
                        top_rare_per_block=int(cache_man.get("top_rare_per_block", 64)),
                    )
                    self._mount_tlbs.attach(
                        name,
                        tlb,
                        bid_offset=start_b,
                        namespace=ns,
                        namespaces=all_mount_ns,
                        cache_dir=img_dir,
                        n_blocks=snap.n_records,
                        block_size=int(cache_man.get("_block_size", cache_man.get("block_size", self.block_size))),
                        vocab_size=int(cache_man.get("vocab_size", 262144)),
                        top_rare_per_block=int(cache_man.get("top_rare_per_block", 64)),
                    )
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
                            namespaces=all_mount_ns,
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
                        namespace=block_ns,
                        n_symbols=int(img_man.get("n_symbols", 0)),
                        n_edges=int(img_man.get("n_graph_edges", 0)),
                    )

                if n_mounted > 0:
                    self.next_bid = max(self.next_bid, end_b)
                    self._add_ns_bids(ns, range(start_b, end_b))
                    for b_ns, b_list in per_ns_bids.items():
                        self._add_ns_bids(b_ns, b_list)

                self._image_mounts[name] = (start_b, end_b, ns)
                self._mount_namespaces[name] = ns
                self._mount_namespace_sets[name] = all_mount_ns
                if preserve_ns and len(all_mount_ns) > 1:
                    self._multi_ns_mounts.add(name)
                if sidecar_bundle is not None:
                    self._mount_sidecars[name] = sidecar_bundle
                self._touch_mounted_shard(name)
                return {
                    "name": name,
                    "ref": img_man.get("ref", str(image_path_or_ref)),
                    "namespace": ns,
                    "namespaces": sorted(all_mount_ns),
                    "preserve_namespaces": preserve_ns,
                    "mounted_blocks": n_mounted,
                    "block_range": [start_b, end_b],
                    "verified": bool(verify),
                    "signature_verified": bool(img_man.get("signature_verified", False)),
                    "sidecar_loaded": sidecar_bundle is not None,
                    "sidecar_cartridge_id": sidecar_bundle.cartridge_id if sidecar_bundle is not None else None,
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
            self._mount_namespace_sets.pop(name, None)
            self._multi_ns_mounts.discard(name)
            self._mount_sidecars.pop(name, None)
            self._open_shard_lru.pop(name, None)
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
                    self._erratum_records.pop(b, None)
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
                    self._erratum_records.pop(b, None)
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
                self._erratum_records.pop(b, None)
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
        # Mounted `.kvimage` blocks live in mmap shards, not `file_to_bids`; shadow them too so a
        # `.kvlayer` errata over a mounted image tombstones the stale base blocks (zero stale leaks).
        if self._image_mounts:
            mount_ranges = [(s, e) for (s, e, _ns) in self._image_mounts.values()]
            m_paths = self._sym_graph.mounted_file_paths()
            for rp in m_paths:
                if rp not in exact and not rp.startswith(prefixes):
                    continue
                for bid in self._sym_graph.get_file_bids(rp):
                    b = int(bid)
                    if b in seen or b in self.tombstones:
                        continue
                    if any(s <= b < e for s, e in mount_ranges):
                        seen.add(b)
                        out.append(b)
        out.sort()
        return out

    def _register_layer_file_bids(self, rel_to_bids: dict[str, list[int]]):
        for rel, bids in rel_to_bids.items():
            lst = self.file_to_bids.setdefault(rel, [])
            lst.extend(bids)

    def list_layers(self, *, verbose: bool = True) -> list[dict]:
        with self._rlock:
            if verbose:
                return [rec.to_dict() for rec in self._layer_stack]
            return [rec.to_compact_dict() for rec in self._layer_stack]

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
        if shadowed_bids:
            self._record_tombstone_erratum(
                shadowed_bids,
                rel_to_summary=self._summarize_new_bids_by_rel(added_bids),
                default_summary="REMOVED",
                layer_name=name,
            )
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
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir: Path | None = None
            if self._is_cpu_mode:
                stage_dir = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.stage_", dir=str(dest_dir.parent)))
                write_dir = stage_dir
            else:
                shutil.rmtree(dest_dir, ignore_errors=True)
                dest_dir.mkdir(parents=True, exist_ok=True)
                write_dir = dest_dir

            try:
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
                            write_dir,
                            self._cache.codecs,
                            kv_global_pre,
                            d_vecs,
                            valid_lens,
                            tok_slices,
                            base_bid=base_bid,
                            start_indices=start_indices,
                        )
                        texts_map = {str(bid): ch[3] for bid, ch in zip(added_bids, raw_chunks_gpu)}
                        (write_dir / "block_texts.json").write_text(json.dumps(texts_map), encoding="utf-8")

                        cart_key = f"layer:{clean_name}"
                        mounted_bids, _ = self._overlay.mount_cartridge(cart_key, write_dir)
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
                        np.save(write_dir / "dense_i8.npy", i8_list[0])
                        np.save(write_dir / "dense_sc.npy", sc_list[0])
                    if added_bids:
                        self._lex_mounts[cart_key] = list(added_bids)
                        self._add_ns_bids(self.default_namespace, added_bids)
                    layer_mode = (self.mode if layer_bms else "whiteout")

                self._register_layer_file_bids(rel_to_bids)
                tomb_ms = self._tombstone_bids(shadowed_bids)
                if shadowed_bids:
                    self._record_tombstone_erratum(
                        shadowed_bids,
                        rel_to_summary=self._summarize_new_bids_by_rel(added_bids),
                        default_summary="REMOVED",
                        layer_name=clean_name,
                    )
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
                digest = compute_layer_digest(manifest_core, write_dir)
                manifest_full = {**manifest_core, "content_sha256": digest}
                from .images import _atomic_write_bytes, atomic_commit_dir

                manifest_bytes = json.dumps(manifest_full, indent=2).encode("utf-8")
                if stage_dir is not None:
                    (stage_dir / "layer_manifest.json").write_bytes(manifest_bytes)
                    atomic_commit_dir(stage_dir, dest_dir)
                    stage_dir = None
                else:
                    _atomic_write_bytes(dest_dir / "layer_manifest.json", manifest_bytes)
            except Exception:
                if stage_dir is not None:
                    shutil.rmtree(stage_dir, ignore_errors=True)
                raise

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
            if shadowed_bids:
                self._record_tombstone_erratum(
                    shadowed_bids,
                    rel_to_summary=self._summarize_new_bids_by_rel(added_bids),
                    default_summary="REMOVED",
                    layer_name=clean_name,
                )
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
                self._erratum_records.pop(bid, None)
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

    def _get_cochange_graph(self) -> Any:
        if self.repo_path is None:
            return None
        from .cochange_graph import GitCoChangeGraph

        with self._cochange_lock:
            if self._cochange_graph is None or self._cochange_graph.is_expired():
                self._cochange_graph = GitCoChangeGraph.from_repo(self.repo_path)
            return self._cochange_graph

    def stats(self, *, verbose: bool = False) -> dict:
        with self._rlock:
            carts = sorted(
                set(self._lex_mounts.keys())
                | set(self._image_mounts.keys())
                | (set(self._overlay.cartridges.keys()) if self._overlay else set())
            )
            n_total = len(self.blocks)
            n_tomb_active = sum(1 for tb in self.tombstones if tb in self.blocks)
            co_graph = self._get_cochange_graph()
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
                "layers": self.list_layers(verbose=verbose),
                "dense_model": self.dense_model,
                "dense_max_tokens": int(self.dense_max_tokens),
                "dense_dim": int(self._embedder.vector_dim) if self._embedder is not None else 0,
                "dense_backend": ("onnx_int8" if (self._embedder and not self._embedder.is_hash_test) else (self.dense_model or "none")),
                "reranker_model": reranker_model_label(self._reranker) if is_reranker_available(self._reranker) else None,
                "reranker_active": is_reranker_available(self._reranker),
                "reranker_loaded": (
                    bool(getattr(self._reranker, "is_loaded", getattr(self._reranker, "_sess", None) is not None))
                    if self._reranker is not None
                    else False
                ),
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
                "co_change_edges": int(co_graph.n_edges) if co_graph is not None else 0,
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
