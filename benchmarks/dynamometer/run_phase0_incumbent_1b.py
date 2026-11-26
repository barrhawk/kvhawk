#!/usr/bin/env python3
"""Phase 0 — Real Incumbent Baseline (FAISS IVF-Flat + BM25 + Raw BF16 Re-Prefill) on the EXACT 1.02B Code Slice.

Runs head-to-head on the exact 1,020,001,867-token (2,458,799-block) 1.02B code corpus
(5-pack 138.49M + 8 codeparrot/github-code-clean shards 881.51M) and exact Blackwell G4
hardware envelope using the standalone engine-agnostic Dynamometer harness:
  - Gate A (92 frozen queries):
      Arm I1: FAISS IndexIVFFlat (exact FP32, mmap, nlist=2048, nprobe=64) + BM25 (bm25s Lucene mmap) RRF
      Arm I2: Same + BGE-M3 cross-encoder reranker (identical reranker to KVHawk Tier-1.5)
      Includes isolated Zero-PyTorch CPU RSS, cold (posix_fadvise DONTNEED) & warm p50/p95/max latency,
      exact NVMe footprint breakdown, Class D static vs naive-append behavior, and Honest Misses.
  - Gate B (8 frozen 1.02B -> 32K QA queries into `adapter_kvhawk_e2b_stitch_v1`):
      Arm B-I1: Full Incumbent E2E (FAISS+BM25+BGE-M3 top-64 -> cold text fetch -> Raw BF16 prefill -> decode)
      Arm B-I2: Same-Context Raw BF16 Control (KVHawk's exact qa_1b_packets.json 64-block texts -> Raw BF16 prefill -> decode)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
if os.path.exists("/dev/nvidia0"):
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC), str(_ROOT / "benchmarks" / "research")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.dynamometer.harness import (  # noqa: E402
    DEFAULT_SUITES_DIR,
    RetrievalResponse,
    evaluate_gate_a,
    evaluate_gate_b,
    evaluate_gate_d,
    format_latency_stats,
    get_process_rss_gib,
    load_verified_suite,
    verify_frozen_manifests,
)
from kvhawk.native_ingest import fast_tokenize_and_hash_batch, native_backend_info  # noqa: E402
from kvhawk.mmap_store import open_mmap_snapshot  # noqa: E402
from kvhawk.workspace import BlockMeta  # noqa: E402

_CODE_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,63}")


def log(*args: Any) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def drop_pagecache_path(path: Path) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    targets = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    for p in targets:
        try:
            fd = os.open(str(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Contiguous On-Disk Docstore (O(1) random pread by doc_id, cold-cacheable)
# ---------------------------------------------------------------------------
class FlatDiskDocstoreWriter:
    """Writes (namespace, rel_path, text) records to contiguous binary files with 16-byte index."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._data_f = open(self.out_dir / "docstore_data.bin", "wb")
        self._idx_f = open(self.out_dir / "docstore_idx.bin", "wb")
        self._off = 0
        self.n_docs = 0

    def append(self, namespace: str, rel_path: str, text: str) -> int:
        ns_b = namespace.encode("utf-8", errors="ignore")
        rp_b = rel_path.encode("utf-8", errors="ignore")
        tx_b = text.encode("utf-8", errors="ignore")
        rec = struct.pack("<HHI", len(ns_b), len(rp_b), len(tx_b)) + ns_b + rp_b + tx_b
        self._data_f.write(rec)
        self._idx_f.write(struct.pack("<QI", self._off, len(rec)))
        self._off += len(rec)
        did = self.n_docs
        self.n_docs += 1
        return did

    def close(self) -> dict[str, Any]:
        self._data_f.close()
        self._idx_f.close()
        meta = {"n_docs": self.n_docs, "data_bytes": self._off}
        (self.out_dir / "docstore_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta


class FlatDiskDocstoreReader:
    """Zero-copy mmap index + pread text fetcher (supports true cold NVMe posix_fadvise)."""

    _IDX_DTYPE = np.dtype([("off", "<u8"), ("length", "<u4")])

    def __init__(self, docstore_dir: Path) -> None:
        self.docstore_dir = Path(docstore_dir)
        self.meta = json.loads((self.docstore_dir / "docstore_meta.json").read_text(encoding="utf-8"))
        self.n_docs = int(self.meta["n_docs"])
        self._idx = np.memmap(self.docstore_dir / "docstore_idx.bin", dtype=self._IDX_DTYPE, mode="r", shape=(self.n_docs,))
        self._fd = os.open(str(self.docstore_dir / "docstore_data.bin"), os.O_RDONLY)

    def get(self, doc_id: int) -> tuple[str, str, str]:
        row = self._idx[int(doc_id)]
        raw = os.pread(self._fd, int(row["length"]), int(row["off"]))
        ns_l, rp_l, tx_l = struct.unpack_from("<HHI", raw, 0)
        p = 8
        ns = raw[p : p + ns_l].decode("utf-8", errors="ignore")
        p += ns_l
        rp = raw[p : p + rp_l].decode("utf-8", errors="ignore")
        p += rp_l
        tx = raw[p : p + tx_l].decode("utf-8", errors="ignore")
        return ns, rp, tx

    def close(self) -> None:
        try:
            os.close(self._fd)
        except OSError:
            pass
        self._idx._mmap.close()


# ---------------------------------------------------------------------------
# Streaming BM25S Index Builder (Memory-Bounded, Code-Preserving Tokenizer)
# ---------------------------------------------------------------------------
def tokenize_code_bm25(text: str, max_terms: int = 511) -> list[str]:
    """Code-preserving tokenizer keeping exact snake_case / UPPER_CASE identifiers intact."""
    toks = _CODE_TOK_RE.findall(text)
    if len(toks) > max_terms:
        toks = toks[:max_terms]
    # Keep both exact case-folded token and preserve underscores so exact symbols match cleanly
    return [t.lower() for t in toks]


def build_incumbent_corpus_and_indexes(
    fivepack_root: Path,
    work_dir: Path,
    *,
    target_total_tokens: int = 1_020_000_000,
    n_github_shards: int = 8,
    nlist: int = 2048,
) -> dict[str, Any]:
    """Build exact 1.02B corpus docstore + FAISS IndexIVFFlat (FP32) + BM25 (bm25s mmap)."""
    import bm25s
    import faiss
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    done_flag = work_dir / "incumbent_build_meta.json"
    if done_flag.is_file():
        log("Reusing completed 1.02B Incumbent index at", work_dir)
        return json.loads(done_flag.read_text(encoding="utf-8"))

    work_dir.mkdir(parents=True, exist_ok=True)
    docstore_dir = work_dir / "docstore"
    bm25_dir = work_dir / "bm25s_index"
    faiss_path = work_dir / "faiss_ivfflat_fp32.index"
    vecs_mm_path = work_dir / "tmp_all_vecs_f32.bin"

    t_all0 = time.perf_counter()
    from benchmarks.dynamometer.jax_tpu_embedder import (
        FastAsyncCudaBgeEmbedder,
        JaxTpuBgeSmallEmbedder,
        is_jax_tpu_available,
    )
    use_tpu = is_jax_tpu_available()
    if use_tpu:
        gpu_emb = JaxTpuBgeSmallEmbedder("BAAI/bge-small-en-v1.5", max_length=512, static_batch_size=1024)
        emb_batch_size = 1024
        parity = {"backend": "jax_tpu_bf16", "device": gpu_emb.device_label, "min_cos_sim": gpu_emb.jax_bf16_vs_fp32_min_cos}
        log("BGE-small JAX TPU BF16 parity:", json.dumps(parity))
    else:
        import torch
        from scale_1b_build_and_bench import verify_bge_small_gpu_onnx_parity
        gpu_emb = FastAsyncCudaBgeEmbedder("BAAI/bge-small-en-v1.5", max_length=512, use_compile=True)
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
        emb_batch_size = 1024 if vram_gb >= 20.0 else 512
        parity = verify_bge_small_gpu_onnx_parity(gpu_emb)
        parity["backend"] = "cuda_bf16" if torch.cuda.is_available() else "cpu_fp32"
        parity["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        log(f"BGE-small FastAsyncCUDA/ONNX parity (vram={vram_gb:.1f}GB, bs={emb_batch_size}, compiled={gpu_emb.compiled}):", json.dumps(parity))

    from array import array as py_array

    writer = FlatDiskDocstoreWriter(docstore_dir)
    vecs_fh = open(vecs_mm_path, "wb")
    seen_hashes: set[bytes] = set()
    vocab: dict[str, int] = {}
    doc_tok_ids: list[Any] = []

    def _encode_bm25_doc(text: str) -> Any:
        ids = py_array("I")
        for tok in tokenize_code_bm25(text, max_terms=511):
            tid = vocab.get(tok)
            if tid is None:
                tid = len(vocab)
                vocab[tok] = tid
            ids.append(tid)
        return ids

    # 1) Ingest exact 5-pack (138.49M unique tokens, 429,774 blocks)
    fivepack_tokens = 0
    fivepack_blocks = 0
    for man_p in sorted(fivepack_root.glob("*/*/image_manifest.json")):
        img_dir = man_p.parent
        man = json.loads(man_p.read_text(encoding="utf-8"))
        cm = json.loads((img_dir / "cache_manifest.json").read_text(encoding="utf-8"))
        cname = man["name"]
        snap = open_mmap_snapshot(img_dir, cm, BlockMeta)
        n_blk = int(snap.n_records)
        n_tok = int((img_dir / "token_ids.bin").stat().st_size // 4)
        fivepack_tokens += n_tok
        fivepack_blocks += n_blk

        # Dequantize existing INT8 dense vectors back to L2-normalized FP32 and stream to disk
        v_f32 = (snap.dense_i8[:].astype(np.float32) * snap.dense_sc[:].astype(np.float32)[:, None])
        norms = np.linalg.norm(v_f32, axis=1, keepdims=True)
        v_f32 = np.ascontiguousarray(v_f32 / np.maximum(norms, 1e-8), dtype=np.float32)
        vecs_fh.write(v_f32.tobytes())
        del v_f32, norms

        for i in range(n_blk):
            r = snap.records[i]
            rp = snap._str_pool[int(r["rel_path_off"]) : int(r["rel_path_off"]) + int(r["rel_path_len"])].decode("utf-8", errors="ignore")
            tx = snap._str_pool[int(r["text_off"]) : int(r["text_off"]) + int(r["text_len"])].decode("utf-8", errors="ignore")
            seen_hashes.add(hashlib.sha256(tx.encode("utf-8", errors="ignore")).digest())
            writer.append(cname, rp, tx)
            doc_tok_ids.append(_encode_bm25_doc(tx))
        snap.close()
        log(f"  5-pack ingested {cname:16s}: blocks={n_blk:7,d} tokens={n_tok:10,d} vocab={len(vocab):,d}")

    # 2) Stream exact 8 github-code-clean shards to reach 1,020,001,867+ unique tokens (identical chunking/dedup to scale_1b_build_and_bench.py!)
    needed_new_tokens = max(0, int(target_total_tokens) - int(fivepack_tokens))
    tokens_per_shard = int(math.ceil(needed_new_tokens / max(1, n_github_shards)))
    log(f"Streaming {n_github_shards} real codeparrot/github-code-clean shards: need {needed_new_tokens:,d} tokens (~{tokens_per_shard:,d}/shard)")

    pq_q: queue.Queue[tuple[int, str | None]] = queue.Queue(maxsize=2)
    stop_pf = threading.Event()

    def _prefetch() -> None:
        for i_pq in range(880):
            if stop_pf.is_set():
                break
            fname = f"data/train-{i_pq:05d}-of-00880.parquet"
            try:
                lp = hf_hub_download("codeparrot/github-code-clean", fname, repo_type="dataset")
                pq_q.put((i_pq, lp))
            except Exception as exc:
                log(f"  WARN: prefetch failed for {fname}: {exc}")
        pq_q.put((-1, None))

    threading.Thread(target=_prefetch, daemon=True).start()

    dup_skipped = 0
    leak_skipped = 0
    pq_consumed = 0

    def iter_code_files():
        nonlocal pq_consumed, leak_skipped
        while True:
            i_pq, local_pq = pq_q.get()
            if local_pq is None:
                break
            pq_consumed = i_pq + 1
            pf = pq.ParquetFile(local_pq)
            cols = pf.schema_arrow.names
            code_col = "code" if "code" in cols else ("content" if "content" in cols else cols[0])
            path_col = "path" if "path" in cols else None
            repo_col = "repo_name" if "repo_name" in cols else None
            read_cols = [c for c in (code_col, path_col, repo_col) if c is not None]
            for rb in pf.iter_batches(batch_size=4096, columns=read_cols):
                d_cols = rb.to_pydict()
                codes = d_cols[code_col]
                paths = d_cols[path_col] if path_col else [f"file_{i}.txt" for i in range(len(codes))]
                repos = d_cols[repo_col] if repo_col else ["gh" for _ in range(len(codes))]
                for code_s, p_s, r_s in zip(codes, paths, repos):
                    if not code_s or len(code_s) < 256:
                        continue
                    rel = f"{r_s}/{p_s}".lstrip("/")
                    rel_low = rel.lower()
                    if "kvhawk" in rel_low or "/benchmarks/" in rel_low or "/tests/" in rel_low:
                        leak_skipped += 1
                        continue
                    yield rel, code_s
            try:
                Path(local_pq).unlink(missing_ok=True)
            except OSError:
                pass

    file_iter = iter_code_files()
    gh_tokens_total = 0
    gh_blocks_total = 0

    for sh_i in range(1, n_github_shards + 1):
        sh_name = f"github-code-{sh_i:02d}"
        t_sh = time.perf_counter()
        sh_texts: list[str] = []
        sh_rels: list[str] = []
        sh_tokens = 0

        cand_chunks: list[str] = []
        cand_bodies: list[str] = []
        cand_rels: list[str] = []

        def _flush() -> None:
            nonlocal sh_tokens, dup_skipped
            if not cand_chunks:
                return
            _tm, t_lens, _h64, _ = fast_tokenize_and_hash_batch(cand_chunks, vocab_size=262144, max_tokens=511)
            for idx_c in range(len(cand_chunks)):
                ln_t = int(t_lens[idx_c])
                if ln_t < 160:
                    continue
                dig = hashlib.sha256(cand_bodies[idx_c].encode("utf-8", errors="ignore")).digest()
                if dig in seen_hashes:
                    dup_skipped += 1
                    continue
                seen_hashes.add(dig)
                sh_rels.append(cand_rels[idx_c])
                sh_texts.append(cand_chunks[idx_c])
                sh_tokens += ln_t
                if sh_tokens >= tokens_per_shard:
                    break
            cand_chunks.clear()
            cand_bodies.clear()
            cand_rels.clear()

        for rel, code_s in file_iter:
            lines = code_s.splitlines()
            if not lines:
                continue
            cur_lines: list[str] = []
            cur_chars = 0
            for l_idx, ln in enumerate(lines, start=1):
                cur_lines.append(ln)
                cur_chars += len(ln) + 1
                if cur_chars >= 1900 or l_idx == len(lines):
                    body = "\n".join(cur_lines)
                    cand_chunks.append(f"/* === FILE: {rel} === */\n{body}")
                    cand_bodies.append(body)
                    cand_rels.append(rel)
                    cur_lines = []
                    cur_chars = 0
                    if len(cand_chunks) >= 4096:
                        _flush()
                        if sh_tokens >= tokens_per_shard:
                            break
            if sh_tokens >= tokens_per_shard:
                break
        if sh_tokens < tokens_per_shard:
            _flush()

        t_emb0 = time.perf_counter()
        vecs_f32 = gpu_emb.encode_f32(sh_texts, batch_size=emb_batch_size)
        emb_s = round(time.perf_counter() - t_emb0, 1)
        vecs_fh.write(np.ascontiguousarray(vecs_f32, dtype=np.float32).tobytes())
        del vecs_f32

        for rp, tx in zip(sh_rels, sh_texts):
            writer.append(sh_name, rp, tx)
            doc_tok_ids.append(_encode_bm25_doc(tx))

        gh_tokens_total += sh_tokens
        gh_blocks_total += len(sh_texts)
        log(
            f"  INGESTED {sh_name:14s}: blocks={len(sh_texts):7,d} tokens={sh_tokens:11,d} "
            f"emb={emb_s:5.1f}s ({len(sh_texts)/max(emb_s,1e-6):.0f} ch/s) "
            f"cum_tok={fivepack_tokens + gh_tokens_total:12,d} vocab={len(vocab):,d} wall={time.perf_counter()-t_sh:.1f}s"
        )
        del sh_texts, sh_rels
        gc.collect()

    stop_pf.set()
    vecs_fh.close()
    docstore_meta = writer.close()
    del seen_hashes
    gc.collect()

    # Release embedder before FAISS/BM25 build
    del gpu_emb
    if not use_tpu:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_tokens = fivepack_tokens + gh_tokens_total
    total_blocks = fivepack_blocks + gh_blocks_total
    log(f"Corpus complete: total_blocks={total_blocks:,d} total_tokens={total_tokens:,d} vocab={len(vocab):,d}")

    # 3) Build exact FP32 FAISS IndexIVFFlat (nlist=2048, METRIC_INNER_PRODUCT) from disk-backed memmap
    t_f0 = time.perf_counter()
    all_vecs = np.memmap(vecs_mm_path, dtype=np.float32, mode="r", shape=(total_blocks, 384))

    rng = np.random.default_rng(42)
    train_n = min(150_000, total_blocks)
    train_idx = np.sort(rng.choice(total_blocks, size=train_n, replace=False))
    train_vecs = np.ascontiguousarray(all_vecs[train_idx], dtype=np.float32)

    quantizer = faiss.IndexFlatIP(384)
    index = faiss.IndexIVFFlat(quantizer, 384, nlist, faiss.METRIC_INNER_PRODUCT)
    faiss.omp_set_num_threads(max(1, os.cpu_count() or 8))
    log(f"Training FAISS IndexIVFFlat(d=384, nlist={nlist}, IP) on {train_n:,d} vectors...")
    index.train(train_vecs)
    del train_vecs
    for s0 in range(0, total_blocks, 250_000):
        index.add(np.ascontiguousarray(all_vecs[s0 : s0 + 250_000], dtype=np.float32))
    faiss.write_index(index, str(faiss_path))
    faiss_build_s = round(time.perf_counter() - t_f0, 1)
    all_vecs._mmap.close()
    del index, all_vecs
    vecs_mm_path.unlink(missing_ok=True)
    gc.collect()
    log(f"Saved FAISS IndexIVFFlat -> {faiss_path} ({dir_size_bytes(faiss_path)/(1024**3):.3f} GB) in {faiss_build_s}s")

    # 4) Build BM25S Lucene index (mmap-able on disk)
    t_b0 = time.perf_counter()
    from bm25s.tokenization import Tokenized
    tok_obj = Tokenized(ids=doc_tok_ids, vocab=vocab)
    retriever = bm25s.BM25(method="lucene")
    retriever.index(tok_obj, show_progress=False)
    retriever.save(str(bm25_dir))
    bm25_build_s = round(time.perf_counter() - t_b0, 1)
    del retriever, tok_obj, doc_tok_ids, vocab
    gc.collect()
    log(f"Saved BM25S Lucene index -> {bm25_dir} ({dir_size_bytes(bm25_dir)/(1024**3):.3f} GB) in {bm25_build_s}s")

    faiss_gb = round(dir_size_bytes(faiss_path) / (1024.0 ** 3), 3)
    bm25_gb = round(dir_size_bytes(bm25_dir) / (1024.0 ** 3), 3)
    docstore_gb = round(dir_size_bytes(docstore_dir) / (1024.0 ** 3), 3)
    total_gb = round(faiss_gb + bm25_gb + docstore_gb, 3)

    meta = {
        "actual_unique_tokens": total_tokens,
        "fivepack_tokens": fivepack_tokens,
        "github_tokens": gh_tokens_total,
        "n_blocks": total_blocks,
        "duplicates_dropped": dup_skipped,
        "leak_paths_skipped": leak_skipped,
        "parquet_files_consumed": pq_consumed,
        "bge_small_parity": parity,
        "faiss_index_type": f"IndexIVFFlat(d=384, nlist={nlist}, METRIC_INNER_PRODUCT, FP32, mmap)",
        "bm25_index_type": "bm25s.BM25(method='lucene', mmap=True, code_regex_tokenizer)",
        "nvme_footprint_gb": {
            "faiss_ivfflat_fp32_gb": faiss_gb,
            "bm25s_index_gb": bm25_gb,
            "raw_docstore_gb": docstore_gb,
            "total_incumbent_gb": total_gb,
        },
        "build_timings_s": {
            "faiss_build_s": faiss_build_s,
            "bm25_build_s": bm25_build_s,
            "total_build_s": round(time.perf_counter() - t_all0, 1),
        },
        "docstore_meta": docstore_meta,
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Engine-Agnostic Incumbent Adapter (FAISS IVF-Flat + BM25 RRF [+ BGE-M3])
# ---------------------------------------------------------------------------
class FaissBm25IncumbentEngine:
    """Implements `RetrievalEngine` for Standard FAISS IVF-Flat (mmap) + BM25S (mmap) + optional BGE-M3."""

    def __init__(
        self,
        work_dir: Path,
        *,
        nprobe: int = 64,
        use_bge_m3_reranker: bool = False,
        override_mode: str = "static",  # "static" (standard immutable index) or "naive_append"
        nvme_footprint_gb: dict[str, float] | None = None,
    ) -> None:
        import bm25s
        import faiss
        from kvhawk.onnx_embedder import OnnxInt8Embedder

        self.work_dir = Path(work_dir)
        self.nprobe = int(nprobe)
        self.use_bge_m3_reranker = bool(use_bge_m3_reranker)
        self.override_mode = override_mode
        self.nvme_footprint_gb = nvme_footprint_gb or {}
        self.engine_name = (
            f"incumbent_faiss_ivfflat_bm25_bgem3_{override_mode}"
            if use_bge_m3_reranker
            else f"incumbent_faiss_ivfflat_bm25_rrf_{override_mode}"
        )

        self.faiss_path = self.work_dir / "faiss_ivfflat_fp32.index"
        self.bm25_dir = self.work_dir / "bm25s_index"
        self.docstore_dir = self.work_dir / "docstore"

        faiss.omp_set_num_threads(max(1, os.cpu_count() or 8))
        self.faiss_index = faiss.read_index(str(self.faiss_path), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
        self.faiss_index.nprobe = self.nprobe
        self.bm25 = bm25s.BM25.load(str(self.bm25_dir), mmap=True, load_corpus=False)
        self.docstore = FlatDiskDocstoreReader(self.docstore_dir)
        self.q_embedder = OnnxInt8Embedder("Xenova/bge-small-en-v1.5")

        self.reranker = None
        if self.use_bge_m3_reranker:
            from benchmarks.dynamometer.jax_tpu_embedder import JaxTpuBgeM3Reranker, is_jax_tpu_available
            if is_jax_tpu_available():
                self.reranker = JaxTpuBgeM3Reranker("BAAI/bge-reranker-v2-m3", max_length=512, static_batch_size=24)
            else:
                from kvhawk.onnx_embedder import OnnxCrossEncoderReranker
                self.reranker = OnnxCrossEncoderReranker("bge-m3")
                self.reranker.ensure_loaded()

        self._naive_overrides: list[dict[str, Any]] = []
        self._isolated_cpu_rss_gib: float | None = None

    def _embed_query_f32(self, query: str) -> np.ndarray:
        v = self.q_embedder.encode_texts([query], is_query=True)[0].astype(np.float32)
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            v = v / n
        return np.ascontiguousarray(v.reshape(1, -1), dtype=np.float32)

    def _bm25_vocab(self) -> dict[str, int]:
        v = getattr(self.bm25, "vocab_dict", None)
        if v is None:
            v = getattr(self.bm25, "vocab", {})
        return v

    def _rrf_retrieve_ids(self, query: str, top_k: int = 96) -> list[tuple[int, float, float, float]]:
        k_each = max(top_k, 96)
        # 1) Dense FAISS IVF-Flat FP32
        qv = self._embed_query_f32(query)
        d_scores, d_ids = self.faiss_index.search(qv, k_each)
        d_ids_l = d_ids[0].tolist()
        d_sc_l = d_scores[0].tolist()

        # 2) Sparse BM25S Lucene
        q_toks = tokenize_code_bm25(query, max_terms=64)
        b_ids_l: list[int] = []
        b_sc_l: list[float] = []
        if q_toks:
            vocab = self._bm25_vocab()
            q_in = [[t for t in q_toks if t in vocab]]
            if q_in[0]:
                res = self.bm25.retrieve(q_in, k=min(k_each, self.docstore.n_docs), show_progress=False)
                b_ids_l = [int(x) for x in res.documents[0].tolist()]
                b_sc_l = [float(x) for x in res.scores[0].tolist()]

        # 3) Standard Reciprocal Rank Fusion (k=60)
        rrf: dict[int, float] = {}
        dense_map: dict[int, float] = {}
        bm25_map: dict[int, float] = {}
        for rk, (did, sc) in enumerate(zip(d_ids_l, d_sc_l), start=1):
            if did < 0:
                continue
            rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + rk)
            dense_map[did] = float(sc)
        for rk, (did, sc) in enumerate(zip(b_ids_l, b_sc_l), start=1):
            if did < 0 or sc <= 0.0:
                continue
            rrf[did] = rrf.get(did, 0.0) + 1.0 / (60.0 + rk)
            bm25_map[did] = float(sc)

        ranked = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(did, sc, dense_map.get(did, 0.0), bm25_map.get(did, 0.0)) for did, sc in ranked]

    def retrieve_stage_a(self, query: str, top_k: int = 96, *, expand_graph: bool = False) -> RetrievalResponse:
        ranked = self._rrf_retrieve_ids(query, top_k=top_k)
        hits: list[dict[str, Any]] = []
        for did, rrf_sc, d_sc, b_sc in ranked:
            ns, rp, tx = self.docstore.get(did)
            hits.append({
                "doc_id": did,
                "namespace": ns,
                "rel_path": rp,
                "text": tx,
                "score": round(rrf_sc, 6),
                "dense_cos": round(d_sc, 4),
                "bm25_score": round(b_sc, 4),
            })
        # Naive-append overlay (NO tombstoning of stale docs — honest incumbent behavior!)
        if self.override_mode == "naive_append" and self._naive_overrides:
            q_low = query.lower()
            ov_hits = []
            for ov in self._naive_overrides:
                if ov["override_sym"].lower() in q_low or ov["target_rel_path"].rsplit("/", 1)[-1].lower() in q_low:
                    ov_hits.append({
                        "doc_id": -1,
                        "namespace": ov.get("target_shard", "overlay"),
                        "rel_path": ov["target_rel_path"],
                        "text": ov["override_text"],
                        "score": 1.0,
                        "dense_cos": 0.99,
                        "bm25_score": 25.0,
                    })
            if ov_hits:
                hits = (ov_hits + hits)[:top_k]
        return RetrievalResponse(hits=hits)

    def select_top_k(
        self,
        query: str,
        *,
        candidate_blocks: int = 48,
        max_selected: int = 5,
        expand_graph: bool = True,
        tau_abst: float = 0.25,
    ) -> RetrievalResponse:
        sa = self.retrieve_stage_a(query, top_k=candidate_blocks, expand_graph=expand_graph)
        hits = sa.hits
        if not hits:
            return RetrievalResponse(hits=[], abstained=True)

        if self.reranker is not None:
            texts = [h["text"] for h in hits]
            scores = self.reranker.score_pairs(query, texts)
            if scores is not None:
                order = np.argsort(-np.asarray(scores, dtype=np.float64))
                reranked = []
                for idx in order[:max_selected]:
                    h = dict(hits[int(idx)])
                    h["rerank_score"] = round(float(scores[int(idx)]), 4)
                    h["score"] = h["rerank_score"]
                    reranked.append(h)
                top_sc = reranked[0]["rerank_score"] if reranked else 0.0
                abstained = top_sc < float(tau_abst)
                return RetrievalResponse(hits=[] if abstained else reranked, abstained=abstained)

        # Pure FAISS+BM25 RRF abstention heuristic: abstain only if top dense_cos < 0.58 and bm25 == 0
        top_dense = max((h.get("dense_cos", 0.0) for h in hits[:5]), default=0.0)
        top_bm25 = max((h.get("bm25_score", 0.0) for h in hits[:5]), default=0.0)
        # Standard cosine threshold calibration for BGE-small on out-of-domain negatives
        abstained = (top_dense < 0.62 and top_bm25 < 6.0)
        return RetrievalResponse(hits=[] if abstained else hits[:max_selected], abstained=abstained)

    def apply_live_overrides(self, overrides: list[dict[str, Any]]) -> dict[str, Any]:
        if self.override_mode == "static":
            # Static FAISS IVF-Flat + BM25S has no live zero-rebuild tombstone overlay
            self._naive_overrides = []
            return {"supported": False, "mode": "static_immutable_index", "update_ms": 0.0}
        t0 = time.perf_counter()
        self._naive_overrides = list(overrides)
        return {
            "supported": "naive_append_no_tombstone",
            "mode": "naive_append_no_tombstone",
            "update_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def clear_live_overrides(self) -> None:
        self._naive_overrides = []

    def drop_cold_caches(self) -> None:
        drop_pagecache_path(self.faiss_path)
        drop_pagecache_path(self.bm25_dir)
        drop_pagecache_path(self.docstore_dir)

    def measure_isolated_cpu_rss(self, sample_queries: list[str]) -> float:
        """Measure true Zero-PyTorch CPU RSS of FAISS IVF-Flat (mmap) + BM25S (mmap) in an isolated subprocess."""
        probe_code = f"""
import json, os, sys
sys.path.insert(0, {str(_ROOT)!r})
sys.path.insert(0, {str(_SRC)!r})
import bm25s, faiss, numpy as np
from kvhawk.onnx_embedder import OnnxInt8Embedder
from benchmarks.dynamometer.run_phase0_incumbent_1b import FlatDiskDocstoreReader, tokenize_code_bm25
idx = faiss.read_index({str(self.faiss_path)!r}, faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
idx.nprobe = {self.nprobe}
bm = bm25s.BM25.load({str(self.bm25_dir)!r}, mmap=True, load_corpus=False)
ds = FlatDiskDocstoreReader({str(self.docstore_dir)!r})
emb = OnnxInt8Embedder("Xenova/bge-small-en-v1.5")
for q in {sample_queries!r}:
    v = emb.encode_texts([q], is_query=True)[0].astype(np.float32)
    v = (v / max(float(np.linalg.norm(v)), 1e-8)).reshape(1, -1)
    _, ids = idx.search(v, 24)
    vd = getattr(bm, "vocab_dict", None) or getattr(bm, "vocab", {{}})
    qt = [t for t in tokenize_code_bm25(q) if t in vd]
    if qt:
        bm.retrieve([qt], k=24, show_progress=False)
    for did in ids[0][:5]:
        if did >= 0:
            ds.get(int(did))
assert "torch" not in sys.modules, "torch leaked into CPU RSS probe!"
rss = [int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmRSS:")][0] / (1024.0 ** 2)
print(json.dumps({{"cpu_rss_gib": round(rss, 4)}}))
ds.close()
"""
        probe_env = os.environ.copy()
        probe_env["JAX_PLATFORMS"] = "cpu"
        probe_env["CUDA_VISIBLE_DEVICES"] = ""
        out = subprocess.check_output([sys.executable, "-c", probe_code], text=True, timeout=180, env=probe_env)
        for ln in reversed(out.strip().splitlines()):
            if ln.startswith("{"):
                self._isolated_cpu_rss_gib = float(json.loads(ln)["cpu_rss_gib"])
                return self._isolated_cpu_rss_gib
        return get_process_rss_gib()

    def telemetry_snapshot(self) -> dict[str, Any]:
        return {
            "cpu_rss_gib_zero_torch": self._isolated_cpu_rss_gib,
            "process_rss_gib": get_process_rss_gib(),
            "nvme_footprint_gb": self.nvme_footprint_gb,
            "faiss_nprobe": self.nprobe,
            "use_bge_m3_reranker": self.use_bge_m3_reranker,
        }

    def close(self) -> None:
        self.docstore.close()


# ---------------------------------------------------------------------------
# Gate B Raw BF16 Re-Prefill E2E QA Engine (Incumbent & Same-Context Control)
# ---------------------------------------------------------------------------
class RawBf16ReprefillQAEngine:
    """Runs standard raw BF16 text re-prefill into `adapter_kvhawk_e2b_stitch_v1` (merged Gemma-4 E2B)."""

    def __init__(
        self,
        adapter_dir: Path,
        *,
        retriever: FaissBm25IncumbentEngine | None = None,
        fixed_packets_by_id: dict[str, dict[str, Any]] | None = None,
        cold_io: bool = True,
        engine_name: str = "incumbent_faiss_bm25_raw_bf16_prefill",
    ) -> None:
        import torch
        from huggingface_hub import snapshot_download
        import peft.import_utils as _peft_iu
        import peft.tuners.lora.torchao as _peft_tao
        _peft_iu.is_torchao_available = lambda: False
        _peft_tao.is_torchao_available = lambda: False
        from peft import PeftModel
        from tokenizers import Tokenizer
        from transformers import AutoModelForCausalLM

        self.engine_name = engine_name
        self.retriever = retriever
        self.fixed_packets_by_id = fixed_packets_by_id
        self.cold_io = cold_io
        self.device = torch.device("cuda")

        e2b_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
        e2b_dir = snapshot_download(e2b_id, local_files_only=False)
        self.tk = Tokenizer.from_file(f"{e2b_dir}/tokenizer.json")
        self.bos_id = int(self.tk.token_to_id("<bos>") or 2)
        self.turn_end_id = int(self.tk.token_to_id("<turn|>") or 106)
        self.c_pre = "<|turn>user\n"
        self.c_post = "<turn|>\n<|turn>model\n"
        self.hdr_ids = [self.bos_id] + self.tk.encode(
            f"{self.c_pre}Answer concisely using the code archive below.\n--- ARCHIVE ---\n",
            add_special_tokens=False,
        ).ids

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base_model = AutoModelForCausalLM.from_pretrained(e2b_dir, dtype=dtype, device_map={"": 0})
        if adapter_dir.is_dir() and (adapter_dir / "adapter_config.json").is_file():
            self.model = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
            self.adapter_used = adapter_dir.name
        else:
            self.model = base_model
            self.adapter_used = "base_e2b_no_adapter"
        self.model.eval()
        self.gpu_name = torch.cuda.get_device_name(0)

        # Warmup CUDA kernels + BF16 SDPA once (untimed!) so first query has zero cold-JIT bias
        self._supports_logits_to_keep = True
        with torch.inference_mode():
            w_ids = torch.tensor([self.hdr_ids + [100] * 1024], dtype=torch.long, device=self.device)
            try:
                w_out = self.model(input_ids=w_ids, use_cache=True, logits_to_keep=1)
            except TypeError:
                self._supports_logits_to_keep = False
                w_out = self.model(input_ids=w_ids, use_cache=True)
            _ = self.model(
                input_ids=torch.tensor([[100]], dtype=torch.long, device=self.device),
                past_key_values=w_out.past_key_values,
                use_cache=True,
            )
            del w_out, w_ids
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def answer_e2e(self, query_item: dict[str, Any], *, top_k: int = 64) -> dict[str, Any]:
        import torch

        sym = query_item["sym"]
        val = query_item["val"]
        tgt_rp = query_item["target_rel_path"]

        if self.fixed_packets_by_id is not None:
            pkt = self.fixed_packets_by_id[query_item["id"]]
            routed_texts = list(pkt["routed_texts"])[:top_k]
            if self.cold_io and "cold_route_ms" in pkt:
                route_ms = float(pkt["cold_route_ms"])
                io_ms = float(pkt.get("cold_io_ms", 0.0))
            elif (not self.cold_io) and "warm_route_ms" in pkt:
                route_ms = float(pkt["warm_route_ms"])
                io_ms = float(pkt.get("warm_io_ms", 0.0))
            else:
                route_ms = float(pkt.get("route_ms", 0.0))
                io_ms = float(pkt.get("cold_io_ms", 0.0) if self.cold_io else 0.0)
            needle_in_top64 = bool(pkt.get("needle_in_top64", False))
        else:
            assert self.retriever is not None
            if self.cold_io:
                self.retriever.drop_cold_caches()
            t_r0 = time.perf_counter()
            # Retrieve top-64 via FAISS+BM25 (+ BGE-M3 reranker if enabled on retriever!)
            sa = self.retriever.retrieve_stage_a(sym, top_k=max(top_k, 96), expand_graph=False)
            hits = sa.hits
            if self.retriever.reranker is not None and hits:
                scores = self.retriever.reranker.score_pairs(sym, [h["text"] for h in hits])
                if scores is not None:
                    order = np.argsort(-np.asarray(scores, dtype=np.float64))
                    hits = [hits[int(i)] for i in order[:top_k]]
                else:
                    hits = hits[:top_k]
            else:
                hits = hits[:top_k]
            route_ms = (time.perf_counter() - t_r0) * 1000.0
            # Separate cold docstore text fetch latency check on the exact top-64 doc_ids
            doc_ids = [int(h["doc_id"]) for h in hits if int(h.get("doc_id", -1)) >= 0]
            if self.cold_io and doc_ids:
                drop_pagecache_path(self.retriever.docstore_dir)
                t_io0 = time.perf_counter()
                routed_texts = [self.retriever.docstore.get(did)[2] for did in doc_ids]
                io_ms = (time.perf_counter() - t_io0) * 1000.0
            else:
                routed_texts = [h["text"] for h in hits]
                io_ms = 0.0
            needle_in_top64 = any((val in t and sym in t) for t in routed_texts)

        # Identical relevance-nearest ordering & prompt template to KVHawk Gate B!
        ordered_texts = list(reversed(routed_texts))
        ctx_ids: list[int] = list(self.hdr_ids)
        for txt in ordered_texts:
            ctx_ids.extend(self.tk.encode(txt, add_special_tokens=False).ids[:511])
        q_str = (
            f"\n--- END ARCHIVE ---\nQuestion: In `{tgt_rp}`, what exact literal value is defined for "
            f"`{sym}`? Reply with ONLY the exact value.{self.c_post}"
        )
        q_ids = self.tk.encode(q_str, add_special_tokens=False).ids
        full_ids = ctx_ids + q_ids
        routed_tokens = len(ctx_ids) - len(self.hdr_ids)

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize()
        t_pf0 = time.perf_counter()
        with torch.inference_mode():
            inp = torch.tensor([full_ids], dtype=torch.long, device=self.device)
            # Chunked BF16 prefill (chunk=4096) prevents O(N^2) activation OOM while staying peak Tensor-Core speed!
            # Wait: on Blackwell G4 96GB with SDPA FlashAttention, single-shot or 8192-chunk BF16 prefill fits easily!
            # Use 8192-token chunks so prefill is maximally fast & memory-safe (standard vLLM/HF chunked prefill).
            pkv = None
            last_logits = None
            chunk_sz = 4096
            extra_kw = {"logits_to_keep": 1} if self._supports_logits_to_keep else {}
            for s0 in range(0, inp.shape[1], chunk_sz):
                out = self.model(input_ids=inp[:, s0 : s0 + chunk_sz], past_key_values=pkv, use_cache=True, **extra_kw)
                pkv = out.past_key_values
                last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        t_dec0 = time.perf_counter()
        gen: list[int] = []
        with torch.inference_mode():
            nxt = int(torch.argmax(last_logits[0]).item())
            gen.append(nxt)
            for _ in range(15):
                if nxt == self.turn_end_id:
                    break
                out_d = self.model(
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                    past_key_values=pkv,
                    use_cache=True,
                )
                pkv = out_d.past_key_values
                nxt = int(torch.argmax(out_d.logits[0, -1]).item())
                gen.append(nxt)
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        peak_vram_gib = float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3))

        del pkv, inp, last_logits
        torch.cuda.empty_cache()

        pred = self.tk.decode(gen, skip_special_tokens=True)
        e2e_ms = route_ms + io_ms + prefill_ms + decode_ms
        log(
            f"  [{self.engine_name}] {query_item['id']}: gold={val} pred={pred.strip()[:24]!r} "
            f"in64={needle_in_top64} toks={routed_tokens} route={route_ms:.1f}ms io={io_ms:.1f}ms "
            f"bf16_prefill={prefill_ms:.1f}ms dec={decode_ms:.1f}ms e2e={e2e_ms:.1f}ms vram={peak_vram_gib:.2f}GiB"
        )
        return {
            "pred": pred,
            "needle_in_top64": needle_in_top64,
            "routed_tokens": routed_tokens,
            "route_ms": route_ms,
            "io_ms": io_ms,
            "context_ms": prefill_ms,
            "decode_ms": decode_ms,
            "e2e_total_ms": e2e_ms,
            "peak_vram_gib": peak_vram_gib,
        }


def capture_incumbent_gate_b_packets(
    eng_m3: FaissBm25IncumbentEngine,
    gate_b_suite: dict[str, Any],
    *,
    top_k: int = 64,
) -> list[dict[str, Any]]:
    """Capture Incumbent top-64 routed blocks + exact cold & warm route/io latencies for all 8 Gate B queries."""
    packets: list[dict[str, Any]] = []
    for item in gate_b_suite["qa_1b_needles"]:
        sym = item["sym"]
        val = item["val"]

        # Cold route + cold docstore text fetch
        eng_m3.drop_cold_caches()
        t_c0 = time.perf_counter()
        sa_c = eng_m3.retrieve_stage_a(sym, top_k=max(top_k, 96), expand_graph=False)
        hits_c = sa_c.hits
        if eng_m3.reranker is not None and hits_c:
            scores = eng_m3.reranker.score_pairs(sym, [h["text"] for h in hits_c])
            if scores is not None:
                order = np.argsort(-np.asarray(scores, dtype=np.float64))
                hits_c = [hits_c[int(i)] for i in order[:top_k]]
            else:
                hits_c = hits_c[:top_k]
        else:
            hits_c = hits_c[:top_k]
        cold_route_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)

        doc_ids = [int(h["doc_id"]) for h in hits_c if int(h.get("doc_id", -1)) >= 0]
        drop_pagecache_path(eng_m3.docstore_dir)
        t_io0 = time.perf_counter()
        routed_texts = [eng_m3.docstore.get(did)[2] for did in doc_ids]
        cold_io_ms = round((time.perf_counter() - t_io0) * 1000.0, 2)

        # Warm route latency (pagecache hot!)
        t_w0 = time.perf_counter()
        sa_w = eng_m3.retrieve_stage_a(sym, top_k=max(top_k, 96), expand_graph=False)
        hits_w = sa_w.hits
        if eng_m3.reranker is not None and hits_w:
            scores_w = eng_m3.reranker.score_pairs(sym, [h["text"] for h in hits_w])
            if scores_w is not None:
                order_w = np.argsort(-np.asarray(scores_w, dtype=np.float64))
                hits_w = [hits_w[int(i)] for i in order_w[:top_k]]
        warm_route_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)

        needle_in_top64 = any((val in t and sym in t) for t in routed_texts)
        needle_rank = next((idx for idx, t in enumerate(routed_texts) if (val in t and sym in t)), None)
        packets.append({
            **item,
            "cold_route_ms": cold_route_ms,
            "cold_io_ms": cold_io_ms,
            "warm_route_ms": warm_route_ms,
            "warm_io_ms": 0.0,
            "route_ms": warm_route_ms,
            "n_routed_blocks": len(routed_texts),
            "needle_in_top64": needle_in_top64,
            "needle_rank": needle_rank,
            "routed_paths": [h.get("rel_path", "") for h in hits_c],
            "routed_texts": routed_texts,
        })
        log(
            f"  [INCUMBENT_PKT] {item['id']} ({sym}): in64={needle_in_top64} rank={needle_rank} "
            f"cold_route={cold_route_ms}ms cold_io={cold_io_ms}ms warm_route={warm_route_ms}ms"
        )
    return packets


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0: 1.02B Real Incumbent Baseline (FAISS + BM25 + Raw BF16 Re-Prefill)")
    ap.add_argument("--fivepack-root", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/phase0_incumbent_work"))
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--qa-packets", type=Path, default=None, help="Stage 1 qa_1b_packets.json for Same-Context BF16 control")
    ap.add_argument("--incumbent-packets", type=Path, default=None, help="Pre-captured incumbent_qa_1b_packets.json for --gate-b-only")
    ap.add_argument("--incumbent-packets-out", type=Path, default=Path("/content/incumbent_qa_1b_packets.json"))
    ap.add_argument("--skip-gate-b-decode", action="store_true", help="Run 1.02B build + Gate A + capture Gate B packets only (no GPU LLM decode)")
    ap.add_argument("--gate-b-only", action="store_true", help="Run Gate B Raw BF16 prefill arms only using pre-captured packets")
    ap.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR)
    ap.add_argument("--out-json", type=Path, default=Path("/content/phase0_incumbent_1b_results.json"))
    ap.add_argument("--nprobe", type=int, default=64)
    ap.add_argument("--nlist", type=int, default=2048)
    args = ap.parse_args()

    t0 = time.perf_counter()
    verified_manifests = verify_frozen_manifests(args.suites_dir)
    gate_a_suite = load_verified_suite("gate_a_code_1b_suite.json", args.suites_dir)
    gate_b_suite = load_verified_suite("gate_b_qa_1b_suite.json", args.suites_dir)
    log("Verified frozen Dynamometer SHA-256 manifests:", json.dumps(verified_manifests))

    if args.gate_b_only:
        assert args.adapter_dir is not None and args.incumbent_packets is not None and args.qa_packets is not None
        inc_pkts = json.loads(args.incumbent_packets.read_text(encoding="utf-8"))
        kv_pkts = json.loads(args.qa_packets.read_text(encoding="utf-8"))
        qa_eng = RawBf16ReprefillQAEngine(
            args.adapter_dir,
            fixed_packets_by_id={p["id"]: p for p in inc_pkts},
            cold_io=True,
            engine_name="incumbent_faiss_bm25_bgem3_raw_bf16_cold",
        )
        gate_b_incumbent_cold = evaluate_gate_b(qa_eng, gate_b_suite, top_k=64)
        qa_eng.cold_io = False
        qa_eng.engine_name = "incumbent_faiss_bm25_bgem3_raw_bf16_warm"
        gate_b_incumbent_warm = evaluate_gate_b(qa_eng, gate_b_suite, top_k=64)
        qa_eng.fixed_packets_by_id = {p["id"]: p for p in kv_pkts}
        qa_eng.engine_name = "control_same_context_raw_bf16_prefill"
        gate_b_same_ctx_bf16 = evaluate_gate_b(qa_eng, gate_b_suite, top_k=64)
        report = {
            "schema": "kvhawk.phase0.incumbent_1b_gate_b.v1",
            "gpu": qa_eng.gpu_name,
            "verified_manifests": verified_manifests,
            "gate_b_incumbent_full_cold": gate_b_incumbent_cold,
            "gate_b_incumbent_full_warm": gate_b_incumbent_warm,
            "gate_b_same_context_raw_bf16_control": gate_b_same_ctx_bf16,
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(f"DONE Phase 0 Gate B GPU-Only -> {args.out_json} (wall={report['wall_s']}s)")
        return

    assert args.fivepack_root is not None
    build_meta = build_incumbent_corpus_and_indexes(
        args.fivepack_root,
        args.work_dir,
        nlist=int(args.nlist),
    )

    # Gate A — Arm I1: Pure FAISS IVF-Flat + BM25 RRF (Zero PyTorch CPU RSS measured in isolated subprocess)
    log("\n=== GATE A — ARM I1: FAISS IVF-Flat (FP32 mmap) + BM25S (Lucene mmap) RRF (Static Index) ===")
    eng_rrf = FaissBm25IncumbentEngine(
        args.work_dir,
        nprobe=int(args.nprobe),
        use_bge_m3_reranker=False,
        override_mode="static",
        nvme_footprint_gb=build_meta["nvme_footprint_gb"],
    )
    iso_rss = eng_rrf.measure_isolated_cpu_rss([x["query"] for x in gate_a_suite["class_A_exact"][:5]])
    log(f"Isolated Zero-PyTorch CPU RSS (FAISS IVF-Flat mmap + BM25S mmap): {iso_rss:.4f} GiB")
    gate_a_rrf_static = evaluate_gate_a(eng_rrf, gate_a_suite)

    # Also test naive-append Class D behavior honestly via decoupled Gate D (shows stale hits when no tombstone exists)
    gate_d_suite = load_verified_suite("gate_d_kvlayer_override_suite.json", args.suites_dir)
    eng_rrf.override_mode = "naive_append"
    eng_rrf.engine_name = "incumbent_faiss_ivfflat_bm25_rrf_naive_append"
    class_d_naive_append = evaluate_gate_d(eng_rrf, gate_d_suite, candidate_blocks=24, max_selected=5, tau_abst=0.05)
    eng_rrf.close()
    del eng_rrf
    gc.collect()

    # Gate A — Arm I2: FAISS IVF-Flat + BM25S RRF + BGE-M3 Reranker (Exact same reranker as KVHawk Tier-1.5!)
    log("\n=== GATE A — ARM I2: FAISS IVF-Flat + BM25S RRF + BGE-M3 Reranker ===")
    eng_m3 = FaissBm25IncumbentEngine(
        args.work_dir,
        nprobe=int(args.nprobe),
        use_bge_m3_reranker=True,
        override_mode="static",
        nvme_footprint_gb=build_meta["nvme_footprint_gb"],
    )
    eng_m3._isolated_cpu_rss_gib = iso_rss
    gate_a_m3 = evaluate_gate_a(eng_m3, gate_a_suite)

    # Always capture Incumbent Gate B packets (exact cold/warm route & IO latencies + top-64 texts)
    log("\n=== CAPTURING INCUMBENT GATE B TOP-64 PACKETS (COLD + WARM ROUTE/IO) ===")
    inc_pkts = capture_incumbent_gate_b_packets(eng_m3, gate_b_suite, top_k=64)
    args.incumbent_packets_out.parent.mkdir(parents=True, exist_ok=True)
    args.incumbent_packets_out.write_text(json.dumps(inc_pkts, indent=2), encoding="utf-8")

    # Free BGE-M3 reranker VRAM before loading Gemma-4 E2B BF16 for 31K Gate B prefill!
    if eng_m3.reranker is not None:
        eng_m3.reranker = None
    eng_m3.close()
    del eng_m3
    gc.collect()
    try:
        import torch as _t
        if _t.cuda.is_available():
            _t.cuda.empty_cache()
    except Exception:
        pass

    gate_b_incumbent_cold = None
    gate_b_incumbent_warm = None
    gate_b_same_ctx_bf16 = None
    hw_name = build_meta["bge_small_parity"].get("device")
    if not hw_name:
        try:
            import torch as _t_hw
            hw_name = _t_hw.cuda.get_device_name(0) if _t_hw.cuda.is_available() else "CPU/TPU"
        except Exception:
            hw_name = "CPU/TPU"

    if not args.skip_gate_b_decode:
        assert args.adapter_dir is not None and args.qa_packets is not None
        log("\n=== GATE B — ARM B-I1: FULL INCUMBENT E2E (FAISS+BM25+BGE-M3 -> RAW BF16 PREFILL -> DECODE) ===")
        qa_eng_cold = RawBf16ReprefillQAEngine(
            args.adapter_dir,
            fixed_packets_by_id={p["id"]: p for p in inc_pkts},
            cold_io=True,
            engine_name="incumbent_faiss_bm25_bgem3_raw_bf16_cold",
        )
        gate_b_incumbent_cold = evaluate_gate_b(qa_eng_cold, gate_b_suite, top_k=64)

        log("\n=== GATE B — ARM B-I1 (WARM): FULL INCUMBENT E2E (WARM PAGECACHE -> RAW BF16 PREFILL -> DECODE) ===")
        qa_eng_cold.cold_io = False
        qa_eng_cold.engine_name = "incumbent_faiss_bm25_bgem3_raw_bf16_warm"
        gate_b_incumbent_warm = evaluate_gate_b(qa_eng_cold, gate_b_suite, top_k=64)

        log("\n=== GATE B — ARM B-I2: SAME-CONTEXT RAW BF16 CONTROL (EXACT KVHAWK 64-BLOCK PACKETS -> RAW BF16 PREFILL) ===")
        packets_list = json.loads(args.qa_packets.read_text(encoding="utf-8"))
        qa_eng_cold.fixed_packets_by_id = {p["id"]: p for p in packets_list}
        qa_eng_cold.engine_name = "control_same_context_raw_bf16_prefill"
        gate_b_same_ctx_bf16 = evaluate_gate_b(qa_eng_cold, gate_b_suite, top_k=64)
        hw_name = qa_eng_cold.gpu_name

    report = {
        "schema": "kvhawk.phase0.incumbent_1b.v1",
        "accelerator": hw_name,
        "native_cpp17_active": native_backend_info()["native_cpp17_active"],
        "verified_manifests": verified_manifests,
        "build_meta": build_meta,
        "gate_a_incumbent_rrf_static": gate_a_rrf_static,
        "gate_a_incumbent_rrf_class_d_naive_append": class_d_naive_append,
        "gate_a_incumbent_rrf_bgem3": gate_a_m3,
        "gate_b_incumbent_routing_summary": {
            "n_queries": len(inc_pkts),
            "needle_in_top64_count": sum(1 for p in inc_pkts if p["needle_in_top64"]),
            "needle_in_top64_rate": round(sum(1 for p in inc_pkts if p["needle_in_top64"]) / max(1, len(inc_pkts)), 4),
            "cold_route_latency": format_latency_stats([p["cold_route_ms"] for p in inc_pkts]),
            "cold_io_latency": format_latency_stats([p["cold_io_ms"] for p in inc_pkts]),
            "warm_route_latency": format_latency_stats([p["warm_route_ms"] for p in inc_pkts]),
        },
        "gate_b_incumbent_full_cold": gate_b_incumbent_cold,
        "gate_b_incumbent_full_warm": gate_b_incumbent_warm,
        "gate_b_same_context_raw_bf16_control": gate_b_same_ctx_bf16,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"DONE Phase 0 Incumbent 1.02B Baseline -> {args.out_json} (wall={report['wall_s']}s)")


if __name__ == "__main__":
    main()
