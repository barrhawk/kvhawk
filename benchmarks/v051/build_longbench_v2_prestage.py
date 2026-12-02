#!/usr/bin/env python3
"""Zero-CU (CPU-Only) Pre-Staging Pipeline for Official THUDM/LongBench-v2 4-Arm Shootout.

Produces under `$KVHAWK_LONGBENCH_DIR/`:
  1. `longbench_v2_100_manifest.json` + `.sha256`
     - Split A (`code_repo`, 50/50): ALL 50 `Code Repository Understanding` items (0% subsampling).
     - Split B (`multi_doc_qa`, 50/125): Deterministic stratified sample matching exact
       `(length, difficulty)` proportions via Hamilton largest-remainder apportionment,
       ordered strictly by `SHA256(f"seed42:{_id}")` ascending (zero peeking at Q/context/A).
  2. `arm2_rag_contexts.jsonl`
     - Strong Flat RAG baseline (`8,192` Gemma-4 token budget, 512-token fixed windows,
       hybrid BM25 + `Xenova/bge-small-en-v1.5` ONNX INT8 dense cosine RRF, sorted by `c_idx`,
       formatted verbatim per upstream `pred.py:84-86`).
  3. `arm3_hop1_contexts.jsonl` + `arm3_kvstores/<ctx_hash>.kvstore.json.gz`
     - KVHawk AST/Symbol Graph (Code Repo via real `kvhawk.ast_chunker.chunk_file_ast` +
       `kvhawk.symbol_graph.SymbolGraphIndex`) and Structure-Aware Section + Entity Graph
       (Multi-Document QA), using the EXACT SAME `Xenova/bge-small-en-v1.5` ONNX INT8 embedder
       and identical candidate pool depth as Arm 2.
     - Hop 1 pre-staged to `<= 5,120` Gemma-4 tokens (leaving `+3,072` tokens headroom for
       live GPU Hop 2 refinement so `Hop 1 + Hop 2 <= 8,192` tokens — identical budget to Arm 2).
     - Compact searchable `.kvstore.json.gz` per unique context enabling `< 5 ms` Hop 2
       symbol/entity/BM25+graph lookup over 100% of all blocks on the Colab VM.
  4. `prestage_stats.json` & `upload_chunks/` (`<= 64 MB` chunks + `upload_manifest.json`).

STRICT ISOLATION: Never writes inside `<kvhawk_repo>`. Zero GPU / 0.00 CU.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
LONGBENCH_ROOT = Path(os.environ.get("KVHAWK_LONGBENCH_DIR", str(Path.home() / "kaggle-data" / "longbench_v2")))
DATA_JSON_PATH = LONGBENCH_ROOT / "data.json"
UPSTREAM_REPO_DIR = LONGBENCH_ROOT / "upstream_repo"
MANIFEST_PATH = LONGBENCH_ROOT / "longbench_v2_100_manifest.json"
MANIFEST_SHA_PATH = LONGBENCH_ROOT / "longbench_v2_100_manifest.json.sha256"
ARM2_OUT_PATH = LONGBENCH_ROOT / "arm2_rag_contexts.jsonl"
ARM3_HOP1_OUT_PATH = LONGBENCH_ROOT / "arm3_hop1_contexts.jsonl"
ARM3_STORES_DIR = LONGBENCH_ROOT / "arm3_kvstores"
PRESTAGE_STATS_PATH = LONGBENCH_ROOT / "prestage_stats.json"
UPLOAD_CHUNKS_DIR = LONGBENCH_ROOT / "upload_chunks"

EXPECTED_DATA_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
DATASET_HF_ID = "THUDM/LongBench-v2"
DATASET_HF_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
TOKENIZER_MODEL_ID = "google/gemma-4-26B-A4B-it"

# Apples-to-apples embedder & budget parameters shared across Arm 2 and Arm 3
EMBEDDER_MODEL_ID = "Xenova/bge-small-en-v1.5"
EMBEDDER_MAX_TOKENS = 256
DENSE_CANDIDATE_POOL = 96       # Identical candidate depth for Arm 2 and Arm 3
DENSE_STRIDE_RESERVE = 16       # Strided global coverage for large repos/docs (>96 chunks)
TOTAL_TOKEN_BUDGET = 8192       # Arm 2 and Arm 3 (Hop 1 + Hop 2) share exact 8K token cap
ARM2_CHUNK_TOKENS = 512         # Official fixed 512-token windows
ARM3_BLOCK_MAX_TOKENS = 511     # KVHawk <= 511-token blocks
ARM3_HOP1_TOKEN_BUDGET = 5120   # Leaves +3,072 tokens headroom for live GPU Hop 2
ARM3_HOP2_TOKEN_BUDGET = 3072
RRF_K = 60
MAX_UPLOAD_CHUNK_BYTES = 60 * 1024 * 1024  # 60 MiB (< 64 MB hard cap with safety margin)

# ---------------------------------------------------------------------------
# Tokenization & Lexical Helpers
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}|[0-9]+(?:\.[0-9]+)?")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|[0-9]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "which", "who", "whom", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "only", "own", "same", "than", "too", "very", "can",
    "will", "just", "should", "now", "into", "about", "above", "below", "between",
    "does", "did", "doing", "following", "correct", "answer", "question", "choices",
    "choice", "true", "false", "none", "null", "return", "self", "cls", "import",
    "def", "class", "pass", "else", "elif", "while", "break", "continue", "try",
    "except", "finally", "raise", "yield", "lambda", "async", "await", "const",
    "let", "var", "function", "public", "private", "protected", "static", "void",
    "int", "float", "double", "char", "bool", "string", "struct", "typedef",
})


def tokenize_lexical(text: str) -> list[str]:
    """Identifier-aware lexical tokenizer (preserves snake_case, camelCase parts, numbers)."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower()
        if len(low) >= 2 and low not in _STOPWORDS:
            out.append(low)
        # Split snake_case & camelCase identifiers into sub-tokens too for code recall
        if "_" in raw:
            for part in raw.split("_"):
                pl = part.lower()
                if len(pl) >= 2 and pl != low and pl not in _STOPWORDS:
                    out.append(pl)
        elif any(c.isupper() for c in raw[1:]):
            for part in _CAMEL_RE.findall(raw):
                pl = part.lower()
                if len(pl) >= 2 and pl != low and pl not in _STOPWORDS:
                    out.append(pl)
    return out


def build_query_text(item: dict[str, Any]) -> str:
    """Build strictly leak-free retrieval query from question + choices ONLY (NEVER answer!)."""
    # Defensive assertion: never access item['answer']
    q = str(item["question"]).strip()
    ca = str(item["choice_A"]).strip()
    cb = str(item["choice_B"]).strip()
    cc = str(item["choice_C"]).strip()
    cd = str(item["choice_D"]).strip()
    return f"{q}\n(A) {ca}\n(B) {cb}\n(C) {cc}\n(D) {cd}"


def bm25_score_docs(
    doc_term_freqs: list[dict[str, int]],
    doc_lens: list[int],
    query_terms: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Fast exact Okapi BM25 over a list of documents."""
    n_docs = len(doc_term_freqs)
    if n_docs == 0 or not query_terms:
        return np.zeros((n_docs,), dtype=np.float64)
    q_counts = collections.Counter(query_terms)
    avgdl = max(1.0, float(sum(doc_lens)) / float(n_docs))

    # Document frequency for query terms only (O(N * |Q_unique|))
    df: dict[str, int] = {}
    for qt in q_counts:
        c = 0
        for tf_map in doc_term_freqs:
            if qt in tf_map:
                c += 1
        df[qt] = c

    scores = np.zeros((n_docs,), dtype=np.float64)
    for qt, qf in q_counts.items():
        d_f = df[qt]
        if d_f == 0:
            continue
        idf = math.log(1.0 + (n_docs - d_f + 0.5) / (d_f + 0.5))
        q_weight = idf * (1.0 + math.log1p(qf - 1))
        for i, tf_map in enumerate(doc_term_freqs):
            tf = tf_map.get(qt)
            if tf:
                dl = doc_lens[i]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[i] += q_weight * ((tf * (k1 + 1.0)) / denom)
    return scores


def select_candidate_indices(
    base_scores: np.ndarray,
    k_total: int = DENSE_CANDIDATE_POOL,
    k_stride: int = DENSE_STRIDE_RESERVE,
) -> list[int]:
    """Select <= k_total candidate indices (all N if N <= k_total; else top lexical + global strided)."""
    n = int(base_scores.shape[0])
    if n <= k_total:
        return list(range(n))
    k_top = max(1, k_total - k_stride)
    # Deterministic tie-breaking by ascending index
    order = sorted(range(n), key=lambda i: (-float(base_scores[i]), i))
    chosen: list[int] = order[:k_top]
    chosen_set = set(chosen)
    if k_stride > 0:
        step = max(1.0, float(n) / float(k_stride))
        for s in range(k_stride):
            idx = min(n - 1, int(round(s * step)))
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
    # Fill any remaining slots up to k_total from order
    if len(chosen) < k_total:
        for idx in order[k_top:]:
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
                if len(chosen) >= k_total:
                    break
    return chosen


def rrf_fuse(rankings: list[tuple[list[int], float]], n_items: int, k: int = RRF_K) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion over one or more ranked index lists."""
    scores = np.zeros((n_items,), dtype=np.float64)
    for ranked_ids, weight in rankings:
        if weight <= 0.0:
            continue
        for rank, idx in enumerate(ranked_ids):
            scores[idx] += weight / float(k + rank + 1)
    return scores


# ---------------------------------------------------------------------------
# Fast Parallel ONNX INT8 Embedder Pool (4x1t Skylake-optimal)
# ---------------------------------------------------------------------------
def _embed_worker(args: tuple[str, int, list[str], bool]) -> np.ndarray:
    model_id, max_tokens, texts, is_query = args
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    from kvhawk.onnx_embedder import OnnxInt8Embedder

    emb = OnnxInt8Embedder(
        model_id=model_id,
        max_tokens=max_tokens,
        num_threads=1,
        accelerator="cpu",
    )
    return emb.encode_texts(texts, is_query=is_query, batch_size=16)


class ParallelOnnxEmbedder:
    """Deterministic multi-process `Xenova/bge-small-en-v1.5` ONNX INT8 CPU embedder."""

    def __init__(
        self,
        model_id: str = EMBEDDER_MODEL_ID,
        max_tokens: int = EMBEDDER_MAX_TOKENS,
        n_workers: int = 4,
    ):
        self.model_id = model_id
        self.max_tokens = int(max_tokens)
        self.n_workers = max(1, int(n_workers))
        self._single: Any = None
        self._pool: ProcessPoolExecutor | None = None

    def _get_single(self):
        if self._single is None:
            from kvhawk.onnx_embedder import OnnxInt8Embedder

            self._single = OnnxInt8Embedder(
                model_id=self.model_id,
                max_tokens=self.max_tokens,
                num_threads=min(4, self.n_workers),
                accelerator="cpu",
            )
            self._single.ensure_loaded()
        return self._single

    def encode_texts(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        if self.n_workers <= 1 or len(texts) < 32:
            return self._get_single().encode_texts(texts, is_query=is_query, batch_size=16)
        # Split into balanced shards across workers (keeping exact original index mapping)
        shards: list[list[str]] = [[] for _ in range(self.n_workers)]
        shard_idxs: list[list[int]] = [[] for _ in range(self.n_workers)]
        for i, t in enumerate(texts):
            w = i % self.n_workers
            shards[w].append(t)
            shard_idxs[w].append(i)
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.n_workers)
        tasks = [(self.model_id, self.max_tokens, s, is_query) for s in shards]
        results = list(self._pool.map(_embed_worker, tasks))
        dim = int(results[0].shape[1]) if results and results[0].ndim == 2 else 384
        out = np.empty((len(texts), dim), dtype=np.float32)
        for w, mat in enumerate(results):
            for local_i, orig_i in enumerate(shard_idxs[w]):
                out[orig_i] = mat[local_i]
        return out

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


# ---------------------------------------------------------------------------
# Lossless Code Repo Virtual File Splitter + Language Detector
# ---------------------------------------------------------------------------
_EXPLICIT_PATH_LINE_RE = re.compile(
    r"^(?:(?:#|//|--)\s*(?:File|Path|Filename)\s*:\s*)?"
    r"([A-Za-z0-9_./-]+\.(?:py|pyi|c|h|cc|cpp|cxx|hpp|hh|js|mjs|jsx|ts|tsx|rs|go|java|md|rst|txt|json|yml|yaml|toml|sh|cfg|ini|sql|cmake))\s*$"
)
_CODE_FILE_START_RE = re.compile(
    r"^(?:"
    r"#!|"
    r"#\s*-\*-\s*coding|"
    r"(?:r|u|b)?(?:\"\"\"|''')|"
    r"from\s+[A-Za-z0-9_.]+\s+import\s+|"
    r"import\s+[A-Za-z0-9_.]+|"
    r"#include\s+[<\"']|"
    r"#pragma\s+once|"
    r"#ifndef\s+[A-Za-z0-9_]+|"
    r"package\s+[A-Za-z0-9_.]+|"
    r"use\s+[A-Za-z0-9_:]+|"
    r"pub\s+mod\s+|"
    r"export\s+(?:default|const|function|class|interface|type)\s+|"
    r"(?:/\*|//)\s*(?:Copyright|Licensed|SPDX|@file|File)|"
    r"---\s*$|"
    r"#\s+[A-Z0-9]"
    r")"
)
_FIRST_SYMBOL_RE = re.compile(
    r"^(?:class|def|async\s+def|struct|enum|interface|type|func|fn|pub\s+fn|pub\s+struct|package|module)\s+([A-Za-z_][A-Za-z0-9_]{1,48})"
    r"|^#\s+([A-Za-z0-9_ -]{2,40})",
    re.MULTILINE,
)


def _detect_virtual_file_ext(text: str) -> str:
    """Detect the dominant source language extension for Tree-sitter dispatch."""
    head = text[:20000]
    scores: dict[str, int] = collections.Counter()

    scores[".py"] += 4 * len(re.findall(r"(?:^|\n)(?:def |async def |class \w+[\(:]|from \S+ import |import \w+)", head))
    scores[".cpp"] += 5 * len(re.findall(r"(?:^|\n)(?:#include\s+<|template\s*<|namespace\s+\w+|std::)", head))
    scores[".c"] += 4 * len(re.findall(r"(?:^|\n)(?:#include\s+\"|static\s+(?:inline\s+)?\w+\s+\w+\s*\(|struct\s+\w+\s*\{)", head))
    scores[".ts"] += 5 * len(re.findall(r"(?:^|\n)(?:interface\s+\w+|type\s+\w+\s*=|export\s+(?:async\s+)?function\s+\w+\([^)]*:\s*)", head))
    scores[".js"] += 4 * len(re.findall(r"(?:^|\n)(?:export\s+(?:default|const|function|class)|module\.exports|require\(['\"])", head))
    scores[".rs"] += 5 * len(re.findall(r"(?:^|\n)(?:pub\s+fn\s+|fn\s+\w+\s*\(|impl\s+\w+|use\s+\w+::|let\s+mut\s+)", head))
    scores[".go"] += 5 * len(re.findall(r"(?:^|\n)(?:package\s+\w+\s*$|func\s+(?:\([^)]+\)\s*)?\w+\s*\()", head))
    scores[".java"] += 5 * len(re.findall(r"(?:^|\n)(?:public\s+class\s+|import\s+java\.|@Override)", head))
    scores[".md"] += 3 * len(re.findall(r"(?:^|\n)(?:#{1,4}\s+\S|```|\|[^|\n]+\|[^|\n]+\|)", head))

    best_ext, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 2:
        return ".txt"
    # Disambiguate .c vs .cpp
    if best_ext == ".c" and scores[".cpp"] >= scores[".c"]:
        return ".cpp"
    if best_ext == ".js" and scores[".ts"] > 0:
        return ".ts"
    return best_ext


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_.")
    return slug[:42] if slug else "module"


def split_code_repo_into_virtual_files(context: str, max_lines_per_file: int = 8000) -> list[tuple[str, str]]:
    """Losslessly split concatenated LongBench-v2 Code Repo text into virtual files with extensions.

    Guarantee: `''.join(content for _, content in files) == context` (ZERO characters/lines lost!).
    """
    lines = context.splitlines(keepends=True)
    if not lines:
        return [("repo/file_0000.txt", "")]

    # First check if explicit standalone filepath headers exist (>= 3)
    explicit_starts: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        m = _EXPLICIT_PATH_LINE_RE.match(ln.strip())
        if m:
            explicit_starts.append((i, m.group(1)))

    segments: list[tuple[str | None, list[str]]] = []

    if len(explicit_starts) >= 3:
        prev = 0
        if explicit_starts[0][0] > 0:
            segments.append((None, lines[0 : explicit_starts[0][0]]))
            prev = explicit_starts[0][0]
        for idx, (line_i, path_hint) in enumerate(explicit_starts):
            nxt = explicit_starts[idx + 1][0] if (idx + 1) < len(explicit_starts) else len(lines)
            segments.append((path_hint, lines[line_i:nxt]))
    else:
        # Heuristic split at >= 2 blank lines (`\n\n\n`) when next non-empty line is a file/module start
        cur: list[str] = []
        blank_run = 0
        for ln in lines:
            stripped = ln.strip()
            if not stripped:
                blank_run += 1
                cur.append(ln)
                continue
            is_boundary = False
            if cur and blank_run >= 2:
                # Check if next line looks like a module/file start and current segment has meaningful content
                if len(cur) >= 12 and _CODE_FILE_START_RE.match(ln):
                    is_boundary = True
                elif len(cur) >= max_lines_per_file:
                    is_boundary = True
            elif len(cur) >= max_lines_per_file and not ln[0].isspace():
                is_boundary = True

            if is_boundary:
                segments.append((None, cur))
                cur = [ln]
            else:
                cur.append(ln)
            blank_run = 0
        if cur:
            segments.append((None, cur))

    # Enforce <= 1.2 MB per virtual file (strictly under ast_chunker's 1.5 MB Tree-sitter guard!)
    bounded: list[tuple[str | None, str]] = []
    for path_hint, seg_lines in segments:
        seg_text = "".join(seg_lines)
        if len(seg_text) <= 1_100_000:
            bounded.append((path_hint, seg_text))
        else:
            # Split cleanly at top-level blank lines into <= 900 KB slices (still 100% lossless)
            part: list[str] = []
            part_chars = 0
            part_idx = 0
            for ln in seg_lines:
                part.append(ln)
                part_chars += len(ln)
                if part_chars >= 850_000 and not ln.strip():
                    ph = f"{path_hint}__part{part_idx}" if path_hint else None
                    bounded.append((ph, "".join(part)))
                    part = []
                    part_chars = 0
                    part_idx += 1
            if part:
                ph = f"{path_hint}__part{part_idx}" if path_hint else None
                bounded.append((ph, "".join(part)))

    # Name each virtual file with accurate language extension for Tree-sitter
    out: list[tuple[str, str]] = []
    used_names: set[str] = set()
    for idx, (path_hint, text) in enumerate(bounded):
        if path_hint:
            clean = path_hint.lstrip("/").replace("..", "__")
            if clean in used_names:
                stem, ext = os.path.splitext(clean)
                clean = f"{stem}_{idx:04d}{ext or '.txt'}"
            rel_path = clean
        else:
            ext = _detect_virtual_file_ext(text)
            m = _FIRST_SYMBOL_RE.search(text[:4000])
            sym_slug = _sanitize_slug(m.group(1) or m.group(2)) if m else "chunk"
            rel_path = f"repo/file_{idx:04d}_{sym_slug}{ext}"
        used_names.add(rel_path)
        out.append((rel_path, text))

    # Strict zero-loss verification
    assert sum(len(t) for _, t in out) == len(context), "Virtual file split lost characters!"
    return out


# ---------------------------------------------------------------------------
# Lossless Multi-Document QA Document/Section Splitter + Entity Extractor
# ---------------------------------------------------------------------------
_DOC_HEADING_RE = re.compile(
    r"^(?:"
    r"#{1,4}\s+\S|"
    r"(?:Chapter|Section|Part|Article|Document|Appendix|Exhibit|Schedule|Table|Figure)\s+[0-9IVXLC]+|"
    r"(?:ABSTRACT|INTRODUCTION|CONCLUSION|REFERENCES|TABLE OF CONTENTS|CONTENTS|SUMMARY|PREFACE|OVERVIEW|METHODOLOGY|RESULTS|DISCUSSION)\b|"
    r"[0-9]+(?:\.[0-9]+)*\s+[A-Z][A-Za-z0-9 ,:/-]{2,80}$|"
    r"[A-Z][A-Z0-9 ,:&'/-]{5,90}$"
    r")"
)
_ENTITY_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|and|for|in|on|to)?\s*[A-Z][a-z0-9]+){1,4}|[A-Z]{2,6}(?:-[0-9A-Z]+)?)\b"
)


def split_multidoc_into_sections(context: str) -> list[tuple[str, str, str]]:
    """Losslessly split Multi-Document QA text into `(doc_path, section_title, text)` segments.

    Guarantee: `''.join(t for _, _, t in out) == context` (ZERO characters/lines lost!).
    """
    lines = context.splitlines(keepends=True)
    if not lines:
        return [("doc_0000.txt", "Document 0", "")]

    segments: list[tuple[str, list[str]]] = []
    cur_title = "Document Start"
    cur_lines: list[str] = []
    blank_run = 0

    for ln in lines:
        s = ln.strip()
        if not s:
            blank_run += 1
            cur_lines.append(ln)
            continue
        is_heading = (
            (blank_run >= 2 and len(s) <= 120 and bool(_DOC_HEADING_RE.match(s)))
            or (blank_run >= 3 and len(cur_lines) >= 30 and len(s) <= 100)
        )
        if is_heading and cur_lines and len("".join(cur_lines)) >= 800:
            segments.append((cur_title, cur_lines))
            cur_title = s[:96]
            cur_lines = [ln]
        else:
            if not cur_lines and len(s) <= 120:
                cur_title = s[:96]
            cur_lines.append(ln)
        blank_run = 0

    if cur_lines:
        segments.append((cur_title, cur_lines))

    out: list[tuple[str, str, str]] = []
    for idx, (title, seg_lines) in enumerate(segments):
        txt = "".join(seg_lines)
        slug = _sanitize_slug(title)
        out.append((f"docs/sec_{idx:04d}_{slug}.txt", title, txt))

    assert sum(len(t) for _, _, t in out) == len(context), "Multi-doc split lost characters!"
    return out


def extract_entities(text: str, max_entities: int = 24) -> list[str]:
    """Extract salient proper-noun phrases / acronyms / section IDs for Multi-Doc entity graph."""
    counts = collections.Counter()
    for m in _ENTITY_PHRASE_RE.findall(text):
        clean = " ".join(m.split())
        if len(clean) >= 3 and clean.lower() not in _STOPWORDS:
            counts[clean] += 1
    return [ent for ent, _ in counts.most_common(max_entities)]


# ---------------------------------------------------------------------------
# Fast Tokenizer Wrapper for KVHawk `ast_chunker`
# ---------------------------------------------------------------------------
class FastGemmaTokenAdapter:
    """Thin Rayon-parallel adapter around cached HuggingFace `google/gemma-4-26B-A4B-it` tokenizer."""

    def __init__(self, hf_tokenizer):
        self._tok = hf_tokenizer
        # Use underlying Rust `tokenizers.Tokenizer` directly for Rayon-parallel batch encoding
        self._fast = getattr(hf_tokenizer, "_tokenizer", None)

    @staticmethod
    def _slice_large_text(text: str, slice_chars: int = 32768) -> list[str]:
        if len(text) <= slice_chars:
            return [text]
        out: list[str] = []
        cur: list[str] = []
        cur_len = 0
        for ln in text.splitlines(keepends=True):
            if len(ln) > slice_chars:
                if cur:
                    out.append("".join(cur))
                    cur, cur_len = [], 0
                for off in range(0, len(ln), slice_chars):
                    out.append(ln[off : off + slice_chars])
                continue
            cur.append(ln)
            cur_len += len(ln)
            if cur_len >= slice_chars:
                out.append("".join(cur))
                cur, cur_len = [], 0
        if cur:
            out.append("".join(cur))
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if self._fast is not None and not add_special_tokens:
            if len(text) <= 32768:
                return self._fast.encode(text, add_special_tokens=False).ids
            slices = self._slice_large_text(text, 32768)
            encs = self._fast.encode_batch(slices, add_special_tokens=False)
            ids: list[int] = []
            for e in encs:
                ids.extend(e.ids)
            return ids
        return self._tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        if self._fast is not None:
            return self._fast.decode(ids, skip_special_tokens=skip_special_tokens)
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def token_count(self, text: str) -> int:
        if self._fast is not None:
            if len(text) <= 32768:
                return len(self._fast.encode(text, add_special_tokens=False).ids)
            slices = self._slice_large_text(text, 32768)
            encs = self._fast.encode_batch(slices, add_special_tokens=False)
            return sum(len(e.ids) for e in encs)
        return len(self._tok.encode(text, add_special_tokens=False))


def fallback_line_chunker(
    rel_path: str,
    content: str,
    tok: FastGemmaTokenAdapter,
    block_size: int,
) -> list[tuple[int, int, str, str, list[int]]]:
    """Line-preserving fallback chunker (used by `ast_chunker.chunk_file_ast` for non-AST files)."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return []
    hdr_reserve = 28
    pay_budget = max(32, block_size - hdr_reserve)
    out: list[tuple[int, int, str, str, list[int]]] = []
    cur_lines: list[str] = []
    cur_toks: list[int] = []
    ls = 1
    for idx, ln in enumerate(lines, start=1):
        lt = tok.encode(ln, add_special_tokens=False)
        if len(lt) > pay_budget:
            # Flush current
            if cur_lines:
                body = "".join(cur_lines)
                hdr = f"FILE: {rel_path} | LINES: {ls}-{idx-1}\n"
                ht = tok.encode(hdr, add_special_tokens=False)
                out.append((ls, idx - 1, hdr + body, body, (ht + cur_toks)[:block_size]))
                cur_lines, cur_toks = [], []
            # Slice oversized single line cleanly by tokens
            for off in range(0, len(lt), pay_budget):
                sub_t = lt[off : off + pay_budget]
                sub_body = tok.decode(sub_t, skip_special_tokens=True)
                hdr = f"FILE: {rel_path} | LINES: {idx}-{idx}\n"
                ht = tok.encode(hdr, add_special_tokens=False)
                out.append((idx, idx, hdr + sub_body, sub_body, (ht + sub_t)[:block_size]))
            ls = idx + 1
            continue
        if cur_lines and (len(cur_toks) + len(lt) > pay_budget):
            body = "".join(cur_lines)
            hdr = f"FILE: {rel_path} | LINES: {ls}-{idx-1}\n"
            ht = tok.encode(hdr, add_special_tokens=False)
            out.append((ls, idx - 1, hdr + body, body, (ht + cur_toks)[:block_size]))
            cur_lines, cur_toks = [], []
            ls = idx
        cur_lines.append(ln)
        cur_toks.extend(lt)
    if cur_lines:
        body = "".join(cur_lines)
        hdr = f"FILE: {rel_path} | LINES: {ls}-{len(lines)}\n"
        ht = tok.encode(hdr, add_special_tokens=False)
        out.append((ls, len(lines), hdr + body, body, (ht + cur_toks)[:block_size]))
    return out


# ---------------------------------------------------------------------------
# Stage A: Frozen Deterministic 100-Item Manifest
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def build_manifest(data: list[dict[str, Any]], tok: FastGemmaTokenAdapter) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data_sha = sha256_file(DATA_JSON_PATH)
    assert data_sha == EXPECTED_DATA_SHA256, f"data.json SHA-256 mismatch: {data_sha} != {EXPECTED_DATA_SHA256}"
    upstream_sha = subprocess.check_output(
        ["git", "-C", str(UPSTREAM_REPO_DIR), "rev-parse", "HEAD"], text=True
    ).strip()

    code_items = sorted(
        [d for d in data if d["domain"] == "Code Repository Understanding"],
        key=lambda d: str(d["_id"]),
    )
    assert len(code_items) == 50, f"Expected 50 Code Repo items, got {len(code_items)}"

    md_all = [d for d in data if d["domain"] == "Multi-Document QA"]
    assert len(md_all) == 125, f"Expected 125 Multi-Doc QA items, got {len(md_all)}"

    # Exact (length, difficulty) Hamilton largest-remainder apportionment to 50 items
    strata: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for d in md_all:
        strata[(str(d["length"]), str(d["difficulty"]))].append(d)

    quotas: dict[tuple[str, str], int] = {}
    remainders: dict[tuple[str, str], float] = {}
    for sk, grp in sorted(strata.items()):
        exact = (len(grp) * 50) / len(md_all)
        quotas[sk] = int(exact)
        remainders[sk] = exact - int(exact)
    rem_need = 50 - sum(quotas.values())
    for sk in sorted(remainders.keys(), key=lambda x: (-remainders[x], x))[:rem_need]:
        quotas[sk] += 1
    assert sum(quotas.values()) == 50

    selected_md: list[dict[str, Any]] = []
    for sk in sorted(strata.keys()):
        ordered = sorted(
            strata[sk],
            key=lambda d: hashlib.sha256(f"seed42:{d['_id']}".encode("utf-8")).hexdigest(),
        )
        selected_md.extend(ordered[: quotas[sk]])
    selected_md.sort(key=lambda d: str(d["_id"]))
    assert len(selected_md) == 50

    selected_items = code_items + selected_md
    assert len({d["_id"] for d in selected_items}) == 100

    # Cache token count by context_sha256 so shared contexts tokenize only once
    tok_count_cache: dict[str, int] = {}
    manifest_items: list[dict[str, Any]] = []
    for d in selected_items:
        split = "code_repo" if d["domain"] == "Code Repository Understanding" else "multi_doc_qa"
        ctx = d["context"]
        ctx_sha = hashlib.sha256(ctx.encode("utf-8")).hexdigest()
        if ctx_sha not in tok_count_cache:
            tok_count_cache[ctx_sha] = tok.token_count(ctx)
        sel_hash = hashlib.sha256(f"seed42:{d['_id']}".encode("utf-8")).hexdigest()
        manifest_items.append(
            {
                "_id": str(d["_id"]),
                "split": split,
                "domain": str(d["domain"]),
                "sub_domain": str(d["sub_domain"]),
                "length": str(d["length"]),
                "difficulty": str(d["difficulty"]),
                "selection_hash": sel_hash,
                "context_sha256": ctx_sha,
                "context_chars": len(ctx),
                "context_gemma4_tokens": int(tok_count_cache[ctx_sha]),
            }
        )

    def _summarize(items_meta: list[dict[str, Any]]) -> dict[str, Any]:
        chars = sorted(x["context_chars"] for x in items_meta)
        toks = sorted(x["context_gemma4_tokens"] for x in items_meta)
        n = len(items_meta)
        return {
            "count": n,
            "by_length": dict(sorted(collections.Counter(x["length"] for x in items_meta).items())),
            "by_difficulty": dict(sorted(collections.Counter(x["difficulty"] for x in items_meta).items())),
            "by_length_difficulty": {
                f"{l}|{df}": c
                for (l, df), c in sorted(collections.Counter((x["length"], x["difficulty"]) for x in items_meta).items())
            },
            "by_sub_domain": dict(sorted(collections.Counter(x["sub_domain"] for x in items_meta).items())),
            "chars_min": chars[0],
            "chars_p50": chars[n // 2],
            "chars_max": chars[-1],
            "chars_total": sum(chars),
            "gemma4_tokens_min": toks[0],
            "gemma4_tokens_p50": toks[n // 2],
            "gemma4_tokens_max": toks[-1],
            "gemma4_tokens_total": sum(toks),
            "gt_128k_tokens_count": sum(1 for t in toks if t > 128_000),
        }

    manifest = {
        "schema": "kvhawk_longbench_v2_100_manifest_v1",
        "dataset_hf_id": DATASET_HF_ID,
        "dataset_hf_revision": DATASET_HF_REVISION,
        "dataset_sha256": data_sha,
        "dataset_total_items": len(data),
        "upstream_repo_commit": upstream_sha,
        "tokenizer_model_id": TOKENIZER_MODEL_ID,
        "selection_policy": {
            "code_repo": "ALL 50/50 items with domain == 'Code Repository Understanding' (0% subsampling)",
            "multi_doc_qa": (
                "Stratified 50/125 sample from domain == 'Multi-Document QA' matching exact "
                "(length, difficulty) proportions via Hamilton largest-remainder apportionment; "
                "selected strictly by SHA256(f'seed42:{_id}') ascending with zero inspection of Q/context/A"
            ),
            "multi_doc_qa_population_strata": {
                f"{l}|{df}": len(grp) for (l, df), grp in sorted(strata.items())
            },
            "multi_doc_qa_sample_quotas": {
                f"{l}|{df}": q for (l, df), q in sorted(quotas.items())
            },
        },
        "summary": {
            "overall": _summarize(manifest_items),
            "code_repo": _summarize([x for x in manifest_items if x["split"] == "code_repo"]),
            "multi_doc_qa": _summarize([x for x in manifest_items if x["split"] == "multi_doc_qa"]),
        },
        "items": manifest_items,
    }
    return manifest, selected_items


# ---------------------------------------------------------------------------
# Stage B: Arm 2 (Strong Flat RAG, 8K Token Budget, 512-Token Fixed Windows)
# ---------------------------------------------------------------------------
def chunk_fixed_windows(
    context: str,
    tok: FastGemmaTokenAdapter,
    window_tokens: int = ARM2_CHUNK_TOKENS,
) -> list[dict[str, Any]]:
    """Split context cleanly into non-overlapping `window_tokens`-sized Gemma-4 token windows."""
    ids = tok.encode(context, add_special_tokens=False)
    chunks: list[dict[str, Any]] = []
    for c_idx, off in enumerate(range(0, len(ids), window_tokens)):
        sub_ids = ids[off : off + window_tokens]
        txt = tok.decode(sub_ids, skip_special_tokens=True)
        chunks.append(
            {
                "c_idx": c_idx,
                "token_len": len(sub_ids),
                "content": txt,
            }
        )
    return chunks


def build_arm2_record(
    item: dict[str, Any],
    chunks: list[dict[str, Any]],
    doc_tfs: list[dict[str, int]],
    doc_lens: list[int],
    embedder: ParallelOnnxEmbedder,
    budget_tokens: int = TOTAL_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Run hybrid BM25 + bge-small dense cosine RRF on fixed 512-tok windows up to 8,192 tokens."""
    t0 = time.perf_counter()
    query_text = build_query_text(item)
    q_terms = tokenize_lexical(query_text)
    n = len(chunks)

    bm25_scores = bm25_score_docs(doc_tfs, doc_lens, q_terms)
    cand_idxs = select_candidate_indices(bm25_scores, k_total=DENSE_CANDIDATE_POOL, k_stride=DENSE_STRIDE_RESERVE)

    # Dense scoring with exact shared ONNX bge-small embedder
    cand_texts = [chunks[i]["content"] for i in cand_idxs]
    q_vec = embedder.encode_texts([query_text], is_query=True)[0]
    c_vecs = embedder.encode_texts(cand_texts, is_query=False)
    dense_cos = (c_vecs @ q_vec).astype(np.float64)

    # Rank lists for RRF
    bm25_rank = sorted(range(n), key=lambda i: (-float(bm25_scores[i]), i))
    dense_rank_local = sorted(range(len(cand_idxs)), key=lambda j: (-float(dense_cos[j]), cand_idxs[j]))
    dense_rank = [cand_idxs[j] for j in dense_rank_local]

    fused = rrf_fuse([(bm25_rank, 1.0), (dense_rank, 1.0)], n_items=n, k=RRF_K)
    final_order = sorted(range(n), key=lambda i: (-float(fused[i]), i))

    selected: list[dict[str, Any]] = []
    used_toks = 0
    for idx in final_order:
        tlen = int(chunks[idx]["token_len"])
        if selected and (used_toks + tlen > budget_tokens):
            continue
        selected.append(
            {
                "c_idx": int(chunks[idx]["c_idx"]),
                "token_len": tlen,
                "rrf_score": round(float(fused[idx]), 6),
                "bm25_score": round(float(bm25_scores[idx]), 4),
                "content": chunks[idx]["content"],
            }
        )
        used_toks += tlen
        if used_toks >= budget_tokens - 64:
            break

    # Exact upstream LongBench-v2 `pred.py:85-86` ordering & formatting!
    selected_sorted = sorted(selected, key=lambda x: x["c_idx"])
    formatted_context = "\n\n".join(
        f"Retrieved chunk {idx + 1}: {x['content']}" for idx, x in enumerate(selected_sorted)
    )

    return {
        "_id": str(item["_id"]),
        "domain": str(item["domain"]),
        "sub_domain": str(item["sub_domain"]),
        "length": str(item["length"]),
        "difficulty": str(item["difficulty"]),
        "embedder_model_id": embedder.model_id,
        "embedder_max_tokens": embedder.max_tokens,
        "total_chunks_in_context": n,
        "dense_candidates_scored": len(cand_idxs),
        "selected_chunk_count": len(selected_sorted),
        "selected_tokens": int(used_toks),
        "selected_c_idxs": [x["c_idx"] for x in selected_sorted],
        "retrieval_s": round(time.perf_counter() - t0, 3),
        "retrieved_context": selected_sorted,
        "formatted_context": formatted_context,
    }


# ---------------------------------------------------------------------------
# Stage C: Arm 3 (KVHawk AST/Symbol Graph + Structure-Aware Virtual Memory)
# ---------------------------------------------------------------------------
def build_arm3_context_store(
    ctx_sha: str,
    domain: str,
    context: str,
    tok: FastGemmaTokenAdapter,
) -> dict[str, Any]:
    """Index ONE unique context into a full KVHawk AST/Symbol or Section/Entity virtual memory store."""
    from kvhawk.ast_chunker import chunk_file_ast
    from kvhawk.symbol_graph import SymbolGraphIndex

    t0 = time.perf_counter()
    blocks: list[dict[str, Any]] = []
    n_virtual_files = 0
    n_ast_files = 0
    n_ast_symbols = 0
    n_graph_edges = 0
    sym_to_bids: dict[str, list[int]] = collections.defaultdict(list)
    neighbors: dict[int, list[int]] = collections.defaultdict(list)

    if domain == "Code Repository Understanding":
        from types import SimpleNamespace

        vfiles = split_code_repo_into_virtual_files(context)
        n_virtual_files = len(vfiles)
        sg = SymbolGraphIndex()
        sg_blocks: list[Any] = []
        extra_meta: dict[int, tuple[Any, ...]] = {}
        bid = 0
        for rel_path, fcontent in vfiles:
            ast_chunks, used_ast = chunk_file_ast(
                rel_path=rel_path,
                content=fcontent,
                tok=tok,
                block_size=ARM3_BLOCK_MAX_TOKENS,
                fallback_line_chunker=fallback_line_chunker,
            )
            if used_ast:
                n_ast_files += 1
            for ch in ast_chunks:
                tok_len = min(ARM3_BLOCK_MAX_TOKENS, len(ch.token_ids))
                sym = str(ch.symbol_name or "").strip()
                scope = str(ch.enclosing_scope or "").strip()
                akind = str(ch.ast_kind or "").strip()
                def_syms = tuple(ch.defined_symbols or ())
                refs = tuple(ch.references or ())
                inherits = tuple(ch.inherits or ())
                imports = tuple(ch.imports or ())
                all_syms = tuple(dict.fromkeys(s for s in ((sym,) + def_syms) if s))
                for s_name in all_syms:
                    n_ast_symbols += 1
                    sym_to_bids[s_name.lower()].append(bid)
                    if scope:
                        sym_to_bids[f"{scope}::{s_name}".lower()].append(bid)
                sg_blocks.append(
                    SimpleNamespace(
                        block_id=bid,
                        rel_path=rel_path,
                        namespace="repo",
                        symbol_name=sym,
                        enclosing_scope=scope,
                        ast_kind=akind,
                        edge_ids=(),
                    )
                )
                extra_meta[bid] = (def_syms, imports, refs, inherits)
                blocks.append(
                    {
                        "bid": bid,
                        "rel_path": rel_path,
                        "line_start": int(ch.line_start),
                        "line_end": int(ch.line_end),
                        "symbol": sym,
                        "scope": scope,
                        "ast_kind": akind,
                        "token_len": int(tok_len),
                        "text": ch.text,
                    }
                )
                bid += 1

        # Finalize real KVHawk SymbolGraphIndex edges (callers, callees, inherits, imports)
        sg.build_base(sg_blocks, extra_meta)
        n_graph_edges = int(sg.n_edges)
        for src_b, dsts in sg.out_edges.items():
            for dst_b in dsts:
                if dst_b != src_b:
                    neighbors[int(src_b)].append(int(dst_b))
                    neighbors[int(dst_b)].append(int(src_b))
        # Deduplicate adjacency lists (capped at 16 neighbors per node for compact fast lookup)
        for b_k in list(neighbors.keys()):
            seen = list(dict.fromkeys(neighbors[b_k]))[:16]
            neighbors[b_k] = seen
    else:
        # Multi-Document QA: lossless document/section chunking + Entity Co-Occurrence Graph
        sections = split_multidoc_into_sections(context)
        n_virtual_files = len(sections)
        entity_to_bids: dict[str, list[int]] = collections.defaultdict(list)
        bid = 0
        for rel_path, title, stext in sections:
            raw_chunks = fallback_line_chunker(rel_path, stext, tok, ARM3_BLOCK_MAX_TOKENS)
            for ls, le, _btxt, body, tids in raw_chunks:
                hdr = f"SECTION: {title} | DOC: {rel_path} | LINES: {ls}-{le}\n"
                ht = tok.encode(hdr, add_special_tokens=False)
                # Keep total block tokens strictly <= ARM3_BLOCK_MAX_TOKENS
                body_toks = tok.encode(body, add_special_tokens=False)
                max_body = max(32, ARM3_BLOCK_MAX_TOKENS - len(ht))
                if len(body_toks) > max_body:
                    body = tok.decode(body_toks[:max_body], skip_special_tokens=True)
                    tok_len = ARM3_BLOCK_MAX_TOKENS
                else:
                    tok_len = len(ht) + len(body_toks)
                full_text = hdr + body
                ents = extract_entities(title + "\n" + body, max_entities=16)
                for e in ents:
                    entity_to_bids[e.lower()].append(bid)
                blocks.append(
                    {
                        "bid": bid,
                        "rel_path": rel_path,
                        "line_start": int(ls),
                        "line_end": int(le),
                        "symbol": title[:80],
                        "scope": rel_path,
                        "ast_kind": "doc_section",
                        "token_len": int(tok_len),
                        "text": full_text,
                    }
                )
                bid += 1

        # Build sparse entity co-occurrence graph (ignore overly common entities appearing in >25% of blocks)
        max_df = max(4, int(len(blocks) * 0.25))
        edge_weights: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
        for ent_low, b_list in entity_to_bids.items():
            uniq = list(dict.fromkeys(b_list))
            if 2 <= len(uniq) <= max_df:
                sym_to_bids[ent_low] = uniq[:32]
                # Connect sequential occurrences + hub links (bounded O(|uniq|) so huge docs stay fast)
                if len(uniq) <= 12:
                    for i in range(len(uniq)):
                        for j in range(i + 1, len(uniq)):
                            edge_weights[uniq[i]][uniq[j]] += 1
                            edge_weights[uniq[j]][uniq[i]] += 1
                else:
                    for i in range(len(uniq) - 1):
                        edge_weights[uniq[i]][uniq[i + 1]] += 1
                        edge_weights[uniq[i + 1]][uniq[i]] += 1
            elif len(uniq) == 1:
                sym_to_bids[ent_low] = uniq

        for src_b, ctr in edge_weights.items():
            top_n = [dst for dst, _ in ctr.most_common(12)]
            if top_n:
                neighbors[src_b] = top_n
                n_graph_edges += len(top_n)
        n_ast_symbols = len(sym_to_bids)

    # Precompute compact lexical postings + doc lengths for < 5 ms Hop 2 lookup on Colab VM!
    doc_tfs: list[dict[str, int]] = []
    doc_lens: list[int] = []
    inverted: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for b in blocks:
        toks_lex = tokenize_lexical(b["text"])
        tf = collections.Counter(toks_lex)
        doc_tfs.append(dict(tf))
        doc_lens.append(len(toks_lex))
        b_id = int(b["bid"])
        for term, cnt in tf.items():
            inverted[term].append((b_id, int(cnt)))

    # Compact inverted index: pack as [bid0, tf0, bid1, tf1, ...] to shrink JSON size & speed <5ms Hop 2 lookup.
    # For large repos/docs (n > 300), drop non-discriminative boilerplate terms appearing in >50% of all blocks.
    n_blks = len(blocks)
    max_inv_df = int(n_blks * 0.5) if n_blks > 300 else n_blks
    inv_packed: dict[str, list[int]] = {}
    for term, pairs in inverted.items():
        if len(pairs) > max_inv_df:
            continue
        flat: list[int] = []
        for b_id, cnt in pairs:
            flat.append(b_id)
            flat.append(cnt)
        inv_packed[term] = flat

    store = {
        "schema": "kvhawk_longbench_v2_arm3_store_v1",
        "context_sha256": ctx_sha,
        "domain": domain,
        "n_blocks": len(blocks),
        "n_virtual_files": n_virtual_files,
        "n_ast_files": n_ast_files,
        "n_ast_symbols": n_ast_symbols,
        "n_graph_edges": n_graph_edges,
        "index_build_s": round(time.perf_counter() - t0, 3),
        "doc_lens": doc_lens,
        "sym_to_bids": {k: v[:32] for k, v in sym_to_bids.items()},
        "neighbors": {str(k): v for k, v in neighbors.items()},
        "inverted": inv_packed,
        "blocks": blocks,
    }
    return store


_FAST_STORE_CACHE: dict[str, tuple[int, np.ndarray]] = {}


def _get_store_denom_base(store: dict[str, Any], k1: float = 1.5, b_param: float = 0.75) -> np.ndarray:
    """Lazily cache per-store BM25 length-normalization denominator (pure read-only, keeps `store` JSON-clean)."""
    n = int(store["n_blocks"])
    key = str(store.get("context_sha256", id(store)))
    cached = _FAST_STORE_CACHE.get(key)
    if cached is not None and cached[0] == n:
        return cached[1]
    if len(_FAST_STORE_CACHE) >= 4:
        _FAST_STORE_CACHE.clear()
    dl_np = np.asarray(store["doc_lens"], dtype=np.float32)
    avgdl = max(1.0, float(dl_np.sum()) / float(max(1, n)))
    denom_base = (k1 * (1.0 - b_param + b_param * (dl_np / avgdl))).astype(np.float32)
    _FAST_STORE_CACHE[key] = (n, denom_base)
    return denom_base


def query_arm3_store_fast(
    store: dict[str, Any],
    query_text: str,
    exclude_bids: set[int] | None = None,
    budget_tokens: int = ARM3_HOP2_TOKEN_BUDGET,
) -> tuple[list[dict[str, Any]], float]:
    """Sub-5ms vectorized Hop 2 lookup over 100% of a pre-staged `.kvstore.json.gz` (BM25 + Symbol/Entity + 1-Hop Graph)."""
    t0 = time.perf_counter()
    n = int(store["n_blocks"])
    if n == 0 or budget_tokens <= 0:
        return [], 0.0
    excl = exclude_bids or set()
    inv: dict[str, list[int]] = store["inverted"]
    sym_map: dict[str, list[int]] = store["sym_to_bids"]
    nbrs: dict[str, list[int]] = store["neighbors"]
    blocks: list[dict[str, Any]] = store["blocks"]

    k1, b_param = 1.5, 0.75
    denom_base = _get_store_denom_base(store, k1=k1, b_param=b_param)

    q_terms = tokenize_lexical(query_text)
    q_counts = collections.Counter(q_terms)

    bm25_arr = np.zeros((n,), dtype=np.float32)
    k1_p1 = np.float32(k1 + 1.0)
    for qt, qf in q_counts.items():
        postings = inv.get(qt)
        if not postings:
            continue
        df = len(postings) // 2
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        qw = np.float32(idf * (1.0 + math.log1p(qf - 1)))
        arr = np.asarray(postings, dtype=np.int32)
        bids = arr[0::2]
        tfs = arr[1::2].astype(np.float32)
        # Each bid appears at most once per term's postings list -> direct indexed add is exact & fast
        bm25_arr[bids] += qw * ((tfs * k1_p1) / (tfs + denom_base[bids]))

    if excl:
        excl_valid = [b for b in excl if 0 <= b < n]
        if excl_valid:
            bm25_arr[excl_valid] = 0.0

    nz = np.flatnonzero(bm25_arr > 0.0)
    if nz.size > 128:
        # Partition top-256 then deterministic sort to guarantee exact tie-breaking by ascending bid
        k_part = min(nz.size - 1, 256)
        part_idx = np.argpartition(-bm25_arr[nz], k_part)[: k_part + 1]
        cand_bm25 = nz[part_idx].tolist()
    else:
        cand_bm25 = nz.tolist()
    bm25_top = sorted(cand_bm25, key=lambda i: (-float(bm25_arr[i]), i))[:128]

    # Exact symbol/entity matches
    sym_bonus: dict[int, float] = collections.defaultdict(float)
    raw_idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query_text))
    for ent in extract_entities(query_text, max_entities=16):
        raw_idents.add(ent)
    for ident in raw_idents:
        hits = sym_map.get(ident.lower())
        if hits:
            w = 1.0 / math.sqrt(float(len(hits)))
            for bid in hits:
                if bid not in excl:
                    sym_bonus[bid] += w

    # Combine lexical + symbol rankings via RRF, then 1-hop graph expansion from top seeds
    sym_top = sorted(sym_bonus.keys(), key=lambda i: (-sym_bonus[i], i))[:64]

    seed_scores: dict[int, float] = collections.defaultdict(float)
    for rank, bid in enumerate(bm25_top):
        seed_scores[bid] += 1.0 / float(RRF_K + rank + 1)
    for rank, bid in enumerate(sym_top):
        seed_scores[bid] += 0.85 / float(RRF_K + rank + 1)

    top_seeds = sorted(seed_scores.keys(), key=lambda i: (-seed_scores[i], i))[:12]
    graph_scores: dict[int, float] = collections.defaultdict(float)
    for s_rank, s_bid in enumerate(top_seeds):
        s_w = 0.5 / float(1 + s_rank)
        for nb in nbrs.get(str(s_bid), ()):
            if nb not in excl:
                graph_scores[nb] += s_w
    graph_top = sorted(graph_scores.keys(), key=lambda i: (-graph_scores[i], i))[:64]
    for rank, bid in enumerate(graph_top):
        seed_scores[bid] += 0.45 / float(RRF_K + rank + 1)

    ranked = sorted(seed_scores.keys(), key=lambda i: (-seed_scores[i], i))
    chosen: list[dict[str, Any]] = []
    used = 0
    for bid in ranked:
        blk = blocks[bid]
        tl = int(blk["token_len"])
        # Strict budget enforcement: NEVER exceed budget_tokens (even on the first block)
        if used + tl > budget_tokens:
            continue
        chosen.append(blk)
        used += tl
        if used >= budget_tokens - 64:
            break

    chosen.sort(key=lambda b: int(b["bid"]))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return chosen, round(dt_ms, 3)


def build_arm3_hop1_record(
    item: dict[str, Any],
    store: dict[str, Any],
    embedder: ParallelOnnxEmbedder,
    hop1_budget: int = ARM3_HOP1_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Pre-stage Arm 3 Hop 1 retrieval using BM25 + AST/Entity Symbol Graph + bge-small dense RRF."""
    t0 = time.perf_counter()
    query_text = build_query_text(item)
    n = int(store["n_blocks"])
    blocks: list[dict[str, Any]] = store["blocks"]
    doc_lens: list[int] = store["doc_lens"]
    avgdl = max(1.0, float(sum(doc_lens)) / float(max(1, n)))
    inv: dict[str, list[int]] = store["inverted"]
    sym_map: dict[str, list[int]] = store["sym_to_bids"]
    nbrs: dict[str, list[int]] = store["neighbors"]

    q_terms = tokenize_lexical(query_text)
    q_counts = collections.Counter(q_terms)

    bm25_scores = np.zeros((n,), dtype=np.float64)
    k1, b_param = 1.5, 0.75
    for qt, qf in q_counts.items():
        postings = inv.get(qt)
        if not postings:
            continue
        df = len(postings) // 2
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        qw = idf * (1.0 + math.log1p(qf - 1))
        for j in range(0, len(postings), 2):
            bid = postings[j]
            tf = postings[j + 1]
            dl = doc_lens[bid]
            bm25_scores[bid] += qw * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b_param + b_param * (dl / avgdl))))

    # Symbol / Entity exact match scores
    sym_scores = np.zeros((n,), dtype=np.float64)
    raw_idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query_text))
    for ent in extract_entities(query_text, max_entities=16):
        raw_idents.add(ent)
    for ident in raw_idents:
        hits = sym_map.get(ident.lower())
        if hits:
            w = 1.0 / math.sqrt(float(len(hits)))
            for bid in hits:
                sym_scores[bid] += w

    # Candidate pool selection: EXACT SAME candidate pool size as Arm 2 (DENSE_CANDIDATE_POOL=96)!
    pre_scores = bm25_scores + 3.0 * sym_scores
    cand_idxs = select_candidate_indices(pre_scores, k_total=DENSE_CANDIDATE_POOL, k_stride=DENSE_STRIDE_RESERVE)

    # Dense scoring with EXACT SAME ONNX bge-small embedder as Arm 2!
    cand_texts = [blocks[i]["text"] for i in cand_idxs]
    q_vec = embedder.encode_texts([query_text], is_query=True)[0]
    c_vecs = embedder.encode_texts(cand_texts, is_query=False)
    dense_cos = (c_vecs @ q_vec).astype(np.float64)

    bm25_rank = sorted(range(n), key=lambda i: (-float(bm25_scores[i]), i))
    dense_rank_local = sorted(range(len(cand_idxs)), key=lambda j: (-float(dense_cos[j]), cand_idxs[j]))
    dense_rank = [cand_idxs[j] for j in dense_rank_local]
    sym_rank = [i for i in sorted(range(n), key=lambda i: (-float(sym_scores[i]), i)) if sym_scores[i] > 0.0]

    # Seed RRF (lexical + dense + symbol) -> 1-hop AST/Entity graph expansion!
    seed_fused = rrf_fuse([(bm25_rank, 1.0), (dense_rank, 1.0), (sym_rank, 0.75)], n_items=n, k=RRF_K)
    top_seeds = sorted(range(n), key=lambda i: (-float(seed_fused[i]), i))[:12]

    graph_scores = np.zeros((n,), dtype=np.float64)
    for s_rank, s_bid in enumerate(top_seeds):
        s_w = 1.0 / float(1 + s_rank)
        for nb in nbrs.get(str(s_bid), ()):
            graph_scores[nb] += s_w
    graph_rank = [i for i in sorted(range(n), key=lambda i: (-float(graph_scores[i]), i)) if graph_scores[i] > 0.0]

    final_scores = rrf_fuse(
        [(bm25_rank, 1.0), (dense_rank, 1.0), (sym_rank, 0.75), (graph_rank, 0.5)],
        n_items=n,
        k=RRF_K,
    )
    final_order = sorted(range(n), key=lambda i: (-float(final_scores[i]), i))

    selected: list[dict[str, Any]] = []
    used_toks = 0
    for idx in final_order:
        tl = int(blocks[idx]["token_len"])
        if selected and (used_toks + tl > hop1_budget):
            continue
        blk = blocks[idx]
        selected.append(
            {
                "bid": int(blk["bid"]),
                "rel_path": blk["rel_path"],
                "line_start": int(blk["line_start"]),
                "line_end": int(blk["line_end"]),
                "symbol": blk["symbol"],
                "scope": blk["scope"],
                "ast_kind": blk["ast_kind"],
                "token_len": tl,
                "rrf_score": round(float(final_scores[idx]), 6),
                "from_graph": bool(graph_scores[idx] > 0.0),
                "text": blk["text"],
            }
        )
        used_toks += tl
        if used_toks >= hop1_budget - 64:
            break

    # Preserve clean file/document order
    selected_sorted = sorted(selected, key=lambda x: x["bid"])
    formatted_context = "\n\n".join(x["text"] for x in selected_sorted)

    return {
        "_id": str(item["_id"]),
        "context_sha256": str(store["context_sha256"]),
        "store_filename": f"{store['context_sha256'][:16]}.kvstore.json.gz",
        "domain": str(item["domain"]),
        "sub_domain": str(item["sub_domain"]),
        "length": str(item["length"]),
        "difficulty": str(item["difficulty"]),
        "embedder_model_id": embedder.model_id,
        "embedder_max_tokens": embedder.max_tokens,
        "total_blocks_in_store": n,
        "dense_candidates_scored": len(cand_idxs),
        "hop1_block_count": len(selected_sorted),
        "hop1_tokens": int(used_toks),
        "hop1_graph_expanded_blocks": sum(1 for x in selected_sorted if x["from_graph"]),
        "hop1_bids": [x["bid"] for x in selected_sorted],
        "retrieval_s": round(time.perf_counter() - t0, 3),
        "hop1_blocks": selected_sorted,
        "formatted_context": formatted_context,
    }


# ---------------------------------------------------------------------------
# Stage D: Pack <= 64 MB Uploadable Chunks for < 60s Colab G4 Boot
# ---------------------------------------------------------------------------
def pack_upload_chunks() -> dict[str, Any]:
    UPLOAD_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any stale chunks first
    for old in UPLOAD_CHUNKS_DIR.glob("chunk_*.tar.gz*"):
        old.unlink()
    for old in UPLOAD_CHUNKS_DIR.glob("bundle.tar.gz*"):
        old.unlink()

    # Build a single compressed tarball of all pre-staged artifacts (manifest, prompts, arm2, arm3, stores, driver)
    bundle_tmp = UPLOAD_CHUNKS_DIR / "bundle.tar.gz"
    files_to_pack: list[tuple[Path, str]] = [
        (MANIFEST_PATH, "longbench_v2_100_manifest.json"),
        (MANIFEST_SHA_PATH, "longbench_v2_100_manifest.json.sha256"),
        (ARM2_OUT_PATH, "arm2_rag_contexts.jsonl"),
        (ARM3_HOP1_OUT_PATH, "arm3_hop1_contexts.jsonl"),
        (PRESTAGE_STATS_PATH, "prestage_stats.json"),
        (UPSTREAM_REPO_DIR / "prompts" / "0shot.txt", "upstream_repo/prompts/0shot.txt"),
        (UPSTREAM_REPO_DIR / "prompts" / "0shot_rag.txt", "upstream_repo/prompts/0shot_rag.txt"),
        (UPSTREAM_REPO_DIR / "prompts" / "0shot_no_context.txt", "upstream_repo/prompts/0shot_no_context.txt"),
        (UPSTREAM_REPO_DIR / "pred.py", "upstream_repo/pred.py"),
        (UPSTREAM_REPO_DIR / "result.py", "upstream_repo/result.py"),
    ]
    shootout_driver = LONGBENCH_ROOT / "run_longbench_v2_shootout.py"
    if shootout_driver.is_file():
        files_to_pack.append((shootout_driver, "run_longbench_v2_shootout.py"))
    prestage_script = LONGBENCH_ROOT / "build_manifest_and_prestage.py"
    if prestage_script.is_file():
        files_to_pack.append((prestage_script, "build_manifest_and_prestage.py"))
    for st_file in sorted(ARM3_STORES_DIR.glob("*.kvstore.json.gz")):
        files_to_pack.append((st_file, f"arm3_kvstores/{st_file.name}"))

    with tarfile.open(bundle_tmp, "w:gz", compresslevel=5) as tf:
        for src, arcname in files_to_pack:
            if src.is_file():
                tf.add(src, arcname=arcname)

    total_bytes = bundle_tmp.stat().st_size
    chunks_meta: list[dict[str, Any]] = []
    with bundle_tmp.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(MAX_UPLOAD_CHUNK_BYTES)
            if not buf:
                break
            cname = f"chunk_{idx:03d}.tar.gz.part"
            cpath = UPLOAD_CHUNKS_DIR / cname
            cpath.write_bytes(buf)
            chunks_meta.append(
                {
                    "filename": cname,
                    "bytes": len(buf),
                    "mb": round(len(buf) / (1024.0 * 1024.0), 3),
                    "sha256": hashlib.sha256(buf).hexdigest(),
                }
            )
            idx += 1

    bundle_sha = sha256_file(bundle_tmp)
    bundle_tmp.unlink()

    # Write tiny reassembly helper script
    unpack_script = UPLOAD_CHUNKS_DIR / "unpack_chunks.py"
    unpack_script.write_text(
        """#!/usr/bin/env python3
import hashlib, json, tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
meta = json.loads((root / "upload_manifest.json").read_text(encoding="utf-8"))
out_dir = root.parent
bundle = root / "_reassembled.tar.gz"
h = hashlib.sha256()
with bundle.open("wb") as out:
    for ch in meta["chunks"]:
        data = (root / ch["filename"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == ch["sha256"], f"Corrupt chunk: {ch['filename']}"
        out.write(data)
        h.update(data)
assert h.hexdigest() == meta["bundle_sha256"], "Reassembled bundle SHA-256 mismatch!"
with tarfile.open(bundle, "r:gz") as tf:
    tf.extractall(out_dir)
bundle.unlink()
print(f"Unpacked {len(meta['chunks'])} chunks ({meta['total_mb']} MB) cleanly into {out_dir}")
""",
        encoding="utf-8",
    )

    upload_manifest = {
        "schema": "kvhawk_longbench_v2_upload_chunks_v1",
        "max_chunk_bytes": MAX_UPLOAD_CHUNK_BYTES,
        "bundle_sha256": bundle_sha,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "n_chunks": len(chunks_meta),
        "all_le_64mb": all(c["bytes"] <= 64 * 1024 * 1024 for c in chunks_meta),
        "chunks": chunks_meta,
    }
    (UPLOAD_CHUNKS_DIR / "upload_manifest.json").write_text(
        json.dumps(upload_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return upload_manifest


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def load_existing_jsonl_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    ids.add(str(json.loads(line)["_id"]))
                except Exception:
                    pass
    return ids


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-CU LongBench-v2 Pre-Staging Pipeline")
    ap.add_argument("--limit", type=int, default=0, help="Optional item limit for fast smoke testing (0 = all 100)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel ONNX INT8 CPU workers (default 4)")
    ap.add_argument("--force-rebuild", action="store_true", help="Overwrite existing checkpointed Arm 2/3 outputs")
    ap.add_argument("--pack-only", action="store_true", help="Only pack upload_chunks/ from existing artifacts")
    args = ap.parse_args(argv)

    t_all0 = time.perf_counter()

    if args.pack_only:
        um = pack_upload_chunks()
        if PRESTAGE_STATS_PATH.is_file():
            st = json.loads(PRESTAGE_STATS_PATH.read_text(encoding="utf-8"))
            st["tarball_mb"] = um["total_mb"]
            st["upload_chunks"] = um
            PRESTAGE_STATS_PATH.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
            um = pack_upload_chunks()
            st["tarball_mb"] = um["total_mb"]
            st["upload_chunks"] = um
            PRESTAGE_STATS_PATH.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(um, indent=2))
        return 0

    from transformers import AutoTokenizer

    print(f"[1/5] Loading offline Gemma-4 tokenizer ({TOKENIZER_MODEL_ID})...", flush=True)
    hf_tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL_ID, local_files_only=True)
    tok = FastGemmaTokenAdapter(hf_tok)

    print(f"[2/5] Loading & verifying {DATA_JSON_PATH}...", flush=True)
    with DATA_JSON_PATH.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if MANIFEST_PATH.is_file() and MANIFEST_SHA_PATH.is_file() and not args.force_rebuild:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        m_sha = MANIFEST_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
        raw_by_id = {str(d["_id"]): d for d in raw_data}
        selected_items = [raw_by_id[str(it["_id"])] for it in manifest["items"]]
        print(
            f"  Reused frozen manifest: {len(selected_items)} items "
            f"(code_repo={manifest['summary']['code_repo']['count']}, "
            f"multi_doc_qa={manifest['summary']['multi_doc_qa']['count']}), sha256={m_sha[:16]}...",
            flush=True,
        )
    else:
        manifest, selected_items = build_manifest(raw_data, tok)
        manifest_text = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
        MANIFEST_PATH.write_text(manifest_text, encoding="utf-8")
        m_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        MANIFEST_SHA_PATH.write_text(f"{m_sha}  {MANIFEST_PATH.name}\n", encoding="utf-8")
        print(
            f"  Manifest frozen: {len(selected_items)} items "
            f"(code_repo={manifest['summary']['code_repo']['count']}, "
            f"multi_doc_qa={manifest['summary']['multi_doc_qa']['count']}), sha256={m_sha[:16]}...",
            flush=True,
        )

    work_items = selected_items[: args.limit] if args.limit > 0 else selected_items

    if args.force_rebuild:
        ARM2_OUT_PATH.unlink(missing_ok=True)
        ARM3_HOP1_OUT_PATH.unlink(missing_ok=True)

    ARM3_STORES_DIR.mkdir(parents=True, exist_ok=True)
    done_arm2 = load_existing_jsonl_ids(ARM2_OUT_PATH)
    done_arm3 = load_existing_jsonl_ids(ARM3_HOP1_OUT_PATH)

    embedder = ParallelOnnxEmbedder(
        model_id=EMBEDDER_MODEL_ID,
        max_tokens=EMBEDDER_MAX_TOKENS,
        n_workers=args.workers,
    )

    # Pre-cache fixed chunks by context_sha256 for Arm 2 & stores for Arm 3
    arm2_chunk_cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, int]], list[int]]] = {}
    arm3_store_stats: dict[str, dict[str, Any]] = {}

    try:
        print(
            f"[3/5] Pre-staging Arm 2 (Strong Flat RAG, 8K budget, {EMBEDDER_MODEL_ID}@{EMBEDDER_MAX_TOKENS}) "
            f"[{len(done_arm2)}/{len(work_items)} already done]...",
            flush=True,
        )
        t_arm2 = time.perf_counter()
        with ARM2_OUT_PATH.open("a", encoding="utf-8") as fout2:
            for idx, item in enumerate(work_items, start=1):
                iid = str(item["_id"])
                if iid in done_arm2:
                    continue
                ctx = item["context"]
                ctx_sha = hashlib.sha256(ctx.encode("utf-8")).hexdigest()
                if ctx_sha not in arm2_chunk_cache:
                    # Keep cache bounded to 2 contexts to avoid high RAM
                    if len(arm2_chunk_cache) >= 2:
                        arm2_chunk_cache.clear()
                    chks = chunk_fixed_windows(ctx, tok, window_tokens=ARM2_CHUNK_TOKENS)
                    tfs: list[dict[str, int]] = []
                    dlens: list[int] = []
                    for c in chks:
                        lt = tokenize_lexical(c["content"])
                        tfs.append(dict(collections.Counter(lt)))
                        dlens.append(len(lt))
                    arm2_chunk_cache[ctx_sha] = (chks, tfs, dlens)
                chks, tfs, dlens = arm2_chunk_cache[ctx_sha]
                rec2 = build_arm2_record(item, chks, tfs, dlens, embedder, budget_tokens=TOTAL_TOKEN_BUDGET)
                fout2.write(json.dumps(rec2, ensure_ascii=False) + "\n")
                fout2.flush()
                done_arm2.add(iid)
                if idx % 5 == 0 or idx == len(work_items):
                    print(
                        f"  [Arm 2] {idx:3d}/{len(work_items)} id={iid} dom={item['domain'][:4]} "
                        f"chunks={rec2['total_chunks_in_context']} sel={rec2['selected_chunk_count']} "
                        f"toks={rec2['selected_tokens']} dt={rec2['retrieval_s']:.2f}s",
                        flush=True,
                    )
        arm2_chunk_cache.clear()
        arm2_s = round(time.perf_counter() - t_arm2, 2)

        print(
            f"[4/5] Pre-staging Arm 3 (KVHawk AST/Symbol + Entity Virtual Memory, {EMBEDDER_MODEL_ID}@{EMBEDDER_MAX_TOKENS}) "
            f"[{len(done_arm3)}/{len(work_items)} already done]...",
            flush=True,
        )
        t_arm3 = time.perf_counter()
        hop2_latencies_ms: list[float] = []
        with ARM3_HOP1_OUT_PATH.open("a", encoding="utf-8") as fout3:
            for idx, item in enumerate(work_items, start=1):
                iid = str(item["_id"])
                ctx = item["context"]
                ctx_sha = hashlib.sha256(ctx.encode("utf-8")).hexdigest()
                store_path = ARM3_STORES_DIR / f"{ctx_sha[:16]}.kvstore.json.gz"

                store: dict[str, Any] | None = None
                if store_path.is_file() and not args.force_rebuild:
                    if iid in done_arm3:
                        # Still record compact store stats for summary
                        if ctx_sha not in arm3_store_stats:
                            with gzip.open(store_path, "rt", encoding="utf-8") as gz:
                                st_tmp = json.load(gz)
                            arm3_store_stats[ctx_sha] = {
                                "domain": st_tmp["domain"],
                                "n_blocks": st_tmp["n_blocks"],
                                "n_virtual_files": st_tmp["n_virtual_files"],
                                "n_ast_files": st_tmp["n_ast_files"],
                                "n_ast_symbols": st_tmp["n_ast_symbols"],
                                "n_graph_edges": st_tmp["n_graph_edges"],
                                "store_kb": round(store_path.stat().st_size / 1024.0, 2),
                            }
                        continue
                    with gzip.open(store_path, "rt", encoding="utf-8") as gz:
                        store = json.load(gz)
                else:
                    store = build_arm3_context_store(ctx_sha, str(item["domain"]), ctx, tok)
                    with gzip.open(store_path, "wt", encoding="utf-8", compresslevel=5) as gz:
                        json.dump(store, gz, ensure_ascii=False)

                arm3_store_stats[ctx_sha] = {
                    "domain": store["domain"],
                    "n_blocks": store["n_blocks"],
                    "n_virtual_files": store["n_virtual_files"],
                    "n_ast_files": store["n_ast_files"],
                    "n_ast_symbols": store["n_ast_symbols"],
                    "n_graph_edges": store["n_graph_edges"],
                    "store_kb": round(store_path.stat().st_size / 1024.0, 2),
                }

                if iid in done_arm3:
                    continue

                rec3 = build_arm3_hop1_record(item, store, embedder, hop1_budget=ARM3_HOP1_TOKEN_BUDGET)
                # Benchmark real Hop 2 lookup latency on this exact store (< 5 ms target)
                _, hop2_ms = query_arm3_store_fast(
                    store,
                    str(item["question"]),
                    exclude_bids=set(rec3["hop1_bids"]),
                    budget_tokens=ARM3_HOP2_TOKEN_BUDGET,
                )
                hop2_latencies_ms.append(hop2_ms)
                rec3["hop2_probe_ms"] = hop2_ms
                fout3.write(json.dumps(rec3, ensure_ascii=False) + "\n")
                fout3.flush()
                done_arm3.add(iid)
                if idx % 5 == 0 or idx == len(work_items):
                    print(
                        f"  [Arm 3] {idx:3d}/{len(work_items)} id={iid} dom={item['domain'][:4]} "
                        f"vfiles={store['n_virtual_files']} ast_syms={store['n_ast_symbols']} "
                        f"edges={store['n_graph_edges']} blks={store['n_blocks']} "
                        f"hop1_toks={rec3['hop1_tokens']} hop2_ms={hop2_ms:.2f}ms dt={rec3['retrieval_s']:.2f}s",
                        flush=True,
                    )
        arm3_s = round(time.perf_counter() - t_arm3, 2)
    finally:
        embedder.close()

    # Aggregate pre-staging stats
    code_stores = [v for v in arm3_store_stats.values() if v["domain"] == "Code Repository Understanding"]
    md_stores = [v for v in arm3_store_stats.values() if v["domain"] == "Multi-Document QA"]
    total_blocks = sum(v["n_blocks"] for v in arm3_store_stats.values())
    code_files_parsed = sum(v["n_virtual_files"] for v in code_stores)
    code_ast_files = sum(v["n_ast_files"] for v in code_stores)
    ast_symbols_extracted = sum(v["n_ast_symbols"] for v in code_stores)
    ast_edges_extracted = sum(v["n_graph_edges"] for v in code_stores)
    md_sections_parsed = sum(v["n_virtual_files"] for v in md_stores)
    md_entities_extracted = sum(v["n_ast_symbols"] for v in md_stores)
    md_edges_extracted = sum(v["n_graph_edges"] for v in md_stores)

    hop2_sorted = sorted(hop2_latencies_ms)
    hop2_p50 = hop2_sorted[len(hop2_sorted) // 2] if hop2_sorted else 0.0
    hop2_p95 = hop2_sorted[int(len(hop2_sorted) * 0.95)] if hop2_sorted else 0.0

    # Save initial prestage_stats before packing chunks, then update with tarball_mb
    stats = {
        "schema": "kvhawk_longbench_v2_prestage_stats_v1",
        "compute_units": 0.0,
        "items_processed": len(work_items),
        "unique_contexts_indexed": len(arm3_store_stats),
        "embedder_model_id": EMBEDDER_MODEL_ID,
        "embedder_max_tokens": EMBEDDER_MAX_TOKENS,
        "dense_candidate_pool": DENSE_CANDIDATE_POOL,
        "dense_stride_reserve": DENSE_STRIDE_RESERVE,
        "arm2_token_budget": TOTAL_TOKEN_BUDGET,
        "arm3_hop1_token_budget": ARM3_HOP1_TOKEN_BUDGET,
        "arm3_hop2_token_budget": ARM3_HOP2_TOKEN_BUDGET,
        "arm3_total_token_budget": TOTAL_TOKEN_BUDGET,
        "indexing_s": round(time.perf_counter() - t_all0, 2),
        "arm2_prestage_s": arm2_s,
        "arm3_prestage_s": arm3_s,
        "total_blocks": int(total_blocks),
        "code_files_parsed": int(code_files_parsed),
        "code_ast_files_parsed": int(code_ast_files),
        "ast_symbols_extracted": int(ast_symbols_extracted),
        "ast_graph_edges": int(ast_edges_extracted),
        "md_sections_parsed": int(md_sections_parsed),
        "md_entities_extracted": int(md_entities_extracted),
        "md_graph_edges": int(md_edges_extracted),
        "hop2_lookup_ms_p50": round(float(hop2_p50), 3),
        "hop2_lookup_ms_p95": round(float(hop2_p95), 3),
        "tarball_mb": 0.0,
        "upload_chunks": {},
    }
    PRESTAGE_STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print("[5/5] Packing <= 64 MB uploadable chunks...", flush=True)
    upload_meta = pack_upload_chunks()
    stats["tarball_mb"] = upload_meta["total_mb"]
    stats["upload_chunks"] = upload_meta
    PRESTAGE_STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    # Re-pack once so prestage_stats.json inside bundle has final tarball_mb (fast ~3s)
    upload_meta = pack_upload_chunks()
    stats["tarball_mb"] = upload_meta["total_mb"]
    stats["upload_chunks"] = upload_meta
    PRESTAGE_STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print("\n=== PRE-STAGING COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
