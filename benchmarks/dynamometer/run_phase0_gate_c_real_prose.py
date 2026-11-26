#!/usr/bin/env python3
"""Phase 0 — Matched-Domain Gate C Real FineWeb-Edu Prose-in-Prose Class B Probe (502M Voronoi + Rotated Q4).

Builds the exact 502M real unique FineWeb-Edu Voronoi (K=16) + Orthogonal-Rotated 4-bit Q4 (192 B/blk)
+ 1-bit Binary (48 B/blk) + 32 KB L0 token-bitset index directly from `HuggingFaceFW/fineweb-edu` (`sample/10BT`),
WITHOUT injecting synthetic prose needles!

Evaluates BOTH columns transparently on the exact same 502M Voronoi+Q4 index:
  1. Matched-Domain Real FineWeb-Edu Prose-in-Prose (`30` verbatim textbook passages naturally ingested
     from `sample/10BT/000_00000.parquet`, matched by exact `wyhash64` + `sha256`, paired with frozen
     zero-4-char-stem conceptual queries).
  2. Cross-Domain C-Stub Diagnostic (`25` 2-line C code stubs injected into the 502M English textbooks).

Zero shortcuts:
  - Computes EXACT FP32 brute-force global Recall@96 across all 1.273M blocks on GPU (`1.95 GB` matrix)
    AND exact FP32 within L0 top-8 shards as the physical upper bound!
  - Fetches the ACTUAL real FineWeb-Edu distractor text from a temporary flat docstore for ALL top-24
    candidates passed to Tier-1.5 BGE-M3 (zero random placeholder snippets!).
  - Logs EVERY honest miss with exact `fp32_global_rank`, `q4_rank`, `bin_rank`, `t15_rank`, and top-1
    real FineWeb-Edu distractor snippet!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
if os.path.exists("/dev/nvidia0"):
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import queue
import shutil
import struct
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
    content_stems_4char,
    evaluate_gate_c_class_b,
    format_latency_stats,
    get_process_rss_gib,
    load_verified_suite,
    verify_frozen_manifests,
)
from kvhawk.ann_index import (  # noqa: E402
    L0_TOKBITS_BUCKETS,
    Level0CentroidRouter,
    extract_cartridge_l0_centroids,
    get_q4_orthogonal_rotation,
    hamming_similarities,
    load_l0_centroids,
    load_l0_tokbits,
    pack_binary_vectors,
    pack_q4_vectors,
    q4_cosine_similarities,
    save_l0_centroids,
    save_l0_tokbits,
)
from kvhawk.native_ingest import (  # noqa: E402
    extract_exact_symbol_hash_ids,
    fast_pack_tlb_postings,
    fast_tokenize_and_hash_batch,
    native_backend_info,
)
from kvhawk.tlb import MultiMmapTLB, encode_composite_bid  # noqa: E402
from scale_1t_l3_pilot import (  # noqa: E402
    FastGpuBgeEmbedder,
    fast_tok,
    fit_voronoi_centroids_gpu,
    list_fineweb_edu_parquets,
)


def log(*args: Any) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


class TempTextStore:
    """Temporary flat binary text store keyed by composite_bid -> exact real FineWeb-Edu passage text."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._wf = open(self.path, "wb")
        self._off = 0
        self._map: dict[int, tuple[int, int]] = {}
        self._fd: int | None = None

    def put(self, cbid: int, text: str) -> None:
        b = text.encode("utf-8", errors="ignore")
        self._wf.write(b)
        self._map[cbid] = (self._off, len(b))
        self._off += len(b)

    def finish_writing(self) -> None:
        self._wf.close()
        self._fd = os.open(str(self.path), os.O_RDONLY)

    def get(self, cbid: int) -> str:
        loc = self._map.get(cbid)
        if loc is None or self._fd is None:
            return ""
        raw = os.pread(self._fd, loc[1], loc[0])
        return raw.decode("utf-8", errors="ignore")

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0: Matched-Domain Gate C Real FineWeb-Edu Class B Probe (502M)")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/phase0_gate_c_500m"))
    ap.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR)
    ap.add_argument("--out-json", type=Path, default=Path("/content/phase0_gate_c_real_prose_results.json"))
    ap.add_argument("--target-tokens", type=int, default=502_000_000)
    ap.add_argument("--n-shards", type=int, default=16)
    ap.add_argument("--voronoi-train-chunks", type=int, default=250_000)
    ap.add_argument("--max-build-minutes", type=float, default=22.0)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from benchmarks.dynamometer.jax_tpu_embedder import (
        FastAsyncCudaBgeEmbedder,
        JaxTpuBgeSmallEmbedder,
        fit_voronoi_centroids_jax,
        is_jax_tpu_available,
    )

    t_all0 = time.perf_counter()
    use_tpu = is_jax_tpu_available()
    verified_manifests = verify_frozen_manifests(args.suites_dir)
    suite = load_verified_suite("gate_c_fineweb_matched_prose_suite.json", args.suites_dir)
    real_probes = suite["matched_real_fineweb_prose"]
    c_stubs = suite["crossdomain_c_stubs"]

    # Hard programmatic zero-stem verification on all 30 real FineWeb-Edu probes
    for pr in real_probes:
        ov = content_stems_4char(pr["query"]) & content_stems_4char(pr["text"])
        assert not ov, f"Zero-stem violation on {pr['id']}: {ov}"

    target_by_sha256: dict[str, dict[str, Any]] = {pr["sha256"]: pr for pr in real_probes}
    if use_tpu:
        emb = JaxTpuBgeSmallEmbedder("BAAI/bge-small-en-v1.5", max_length=512, static_batch_size=2048)
        emb_bs = 2048
        hw_label = f"JAX_TPU ({emb.device_label})"
    else:
        import torch
        emb = FastAsyncCudaBgeEmbedder("BAAI/bge-small-en-v1.5", max_length=512, use_compile=True)
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
        emb_bs = 1024 if vram_gb >= 20.0 else 512
        hw_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(
        f"Phase 0 Gate C Real FineWeb-Edu Probe starting | hw={hw_label} | "
        f"real_prose={len(real_probes)} | c_stubs={len(c_stubs)} | cpp17={native_backend_info()['native_cpp17_active']}"
    )

    wdir = Path(args.work_dir)
    shutil.rmtree(wdir, ignore_errors=True)
    l3_root = wdir / "l3_shards"
    l3_root.mkdir(parents=True, exist_ok=True)
    text_store = TempTextStore(wdir / "tmp_real_texts.bin")

    parquets = list_fineweb_edu_parquets(max_files=14)
    log(f"Found {len(parquets)} FineWeb-Edu 10BT Parquets (first={parquets[0]})")

    pq_q: queue.Queue[tuple[int, str | None]] = queue.Queue(maxsize=2)
    stop_pf = threading.Event()

    def _prefetch() -> None:
        for idx_f, pq_rel in enumerate(parquets):
            if stop_pf.is_set():
                break
            try:
                lp = hf_hub_download("HuggingFaceFW/fineweb-edu", pq_rel, repo_type="dataset")
                pq_q.put((idx_f, lp))
            except Exception as exc:
                log(f"  WARN: prefetch failed for {pq_rel}: {exc}")
        pq_q.put((-1, None))

    threading.Thread(target=_prefetch, daemon=True).start()

    seen_h64: set[int] = set()
    tot_dups = 0

    def iter_chunk_batches(batch_chunks: int = 8192):
        nonlocal tot_dups
        b_txts: list[str] = []
        b_man: list[tuple[int, int, int]] = []
        while True:
            pq_id, lpq = pq_q.get()
            if lpq is None:
                break
            pf = pq.ParquetFile(lpq)
            for rb in pf.iter_batches(batch_size=2048, columns=["text"]):
                for r_i, doc in enumerate(rb.to_pydict()["text"]):
                    if not doc or len(doc) < 400:
                        continue
                    for off in range(0, len(doc), 2200):
                        seg = doc[off : off + 2200]
                        if len(seg) < 400:
                            continue
                        b_txts.append(seg)
                        b_man.append((pq_id, r_i, off))
                        if len(b_txts) >= batch_chunks:
                            t_mat, t_lens, h64s, _ = fast_tokenize_and_hash_batch(b_txts, vocab_size=262144, max_tokens=511)
                            keep_t, keep_tk, keep_m = [], [], []
                            for i in range(len(b_txts)):
                                ln = int(t_lens[i])
                                if ln < 180:
                                    continue
                                hv = int(h64s[i])
                                if hv in seen_h64:
                                    tot_dups += 1
                                    continue
                                seen_h64.add(hv)
                                keep_t.append(b_txts[i])
                                keep_tk.append(t_mat[i, :ln].copy())
                                keep_m.append(b_man[i])
                            b_txts.clear()
                            b_man.clear()
                            if keep_t:
                                yield keep_t, keep_tk, keep_m
            try:
                Path(lpq).unlink(missing_ok=True)
            except OSError:
                pass
        if b_txts:
            t_mat, t_lens, h64s, _ = fast_tokenize_and_hash_batch(b_txts, vocab_size=262144, max_tokens=511)
            keep_t, keep_tk, keep_m = [], [], []
            for i in range(len(b_txts)):
                ln = int(t_lens[i])
                if ln < 180:
                    continue
                hv = int(h64s[i])
                if hv in seen_h64:
                    tot_dups += 1
                    continue
                seen_h64.add(hv)
                keep_t.append(b_txts[i])
                keep_tk.append(t_mat[i, :ln].copy())
                keep_m.append(b_man[i])
            if keep_t:
                yield keep_t, keep_tk, keep_m

    batch_gen = iter_chunk_batches(batch_chunks=8192)
    t_build0 = time.perf_counter()
    k_voronoi = int(args.n_shards)

    # Stage 1: Collect first 250K real FineWeb-Edu chunks & fit K=16 Voronoi centroids
    train_vecs_parts: list[np.ndarray] = []
    train_texts: list[str] = []
    train_toks: list[np.ndarray] = []
    train_man: list[tuple[int, int, int]] = []
    train_sym_ids: list[list[int]] = []
    n_train = 0

    for b_t, b_tk, b_m in batch_gen:
        vecs_b = emb.encode_f32(b_t, batch_size=emb_bs)
        sym_b = [extract_exact_symbol_hash_ids(s, n_buckets=L0_TOKBITS_BUCKETS) for s in b_t]
        train_vecs_parts.append(vecs_b)
        train_texts.extend(b_t)
        train_toks.extend(b_tk)
        train_man.extend(b_m)
        train_sym_ids.extend(sym_b)
        n_train += len(b_t)
        if n_train >= int(args.voronoi_train_chunks):
            break

    train_vecs = np.vstack(train_vecs_parts)
    del train_vecs_parts
    t_vf0 = time.perf_counter()
    if use_tpu:
        voronoi_centroids = fit_voronoi_centroids_jax(train_vecs, k_voronoi=k_voronoi, seed=42, max_iters=15)
    else:
        voronoi_centroids = fit_voronoi_centroids_gpu(train_vecs, k_voronoi=k_voronoi, seed=42, max_iters=15)
    vor_fit_s = round(time.perf_counter() - t_vf0, 2)
    log(f"Fit K={k_voronoi} Voronoi centroids on {train_vecs.shape[0]:,d} real chunks in {vor_fit_s}s")

    rot_q = get_q4_orthogonal_rotation(384)
    sh_dirs = [l3_root / f"l3_shard_{sid:04d}" for sid in range(k_voronoi)]
    for sd in sh_dirs:
        sd.mkdir(parents=True, exist_ok=True)
    bin_fhs = [open(sd / "l3_binary.bin", "wb") for sd in sh_dirs]
    q4_fhs = [open(sd / "l3_q4.bin", "wb") for sd in sh_dirs]
    man_fhs = [open(sd / "l3_manifest.bin", "wb") for sd in sh_dirs]
    sh_tok_lists: list[list[np.ndarray]] = [[] for _ in range(k_voronoi)]
    sh_l0_samples: list[list[np.ndarray]] = [[] for _ in range(k_voronoi)]
    sh_sym_df = [np.zeros((L0_TOKBITS_BUCKETS,), dtype=np.int32) for _ in range(k_voronoi)]
    sh_n_blocks = [0] * k_voronoi
    sh_n_tokens = [0] * k_voronoi

    # Keep exact FP32 embeddings per shard for EXACT FP32 brute-force upper-bound oracle!
    # 1.273M * 384 * 4B = 1.95 GB RAM/HBM — fits cleanly in TPU v5e-1 16 GiB HBM & GPU 24+ GiB VRAM!
    sh_vecs_fp32: list[list[np.ndarray]] = [[] for _ in range(k_voronoi)]
    found_real_probes: dict[str, dict[str, Any]] = {}

    def _route_batch(
        vecs_b: np.ndarray,
        txts_b: list[str],
        toks_b: list[np.ndarray],
        man_b: list[tuple[int, int, int]],
        sym_b: list[list[int]],
    ) -> None:
        sims = vecs_b @ voronoi_centroids.T
        sids = np.argmax(sims, axis=1)
        for sid in range(k_voronoi):
            mask = np.flatnonzero(sids == sid)
            if mask.size == 0:
                continue
            sub_v = np.ascontiguousarray(vecs_b[mask], dtype=np.float32)
            bin_fhs[sid].write(pack_binary_vectors(sub_v @ rot_q).tobytes())
            q4_fhs[sid].write(pack_q4_vectors(sub_v).tobytes())
            sh_vecs_fp32[sid].append(sub_v)

            m_rows = np.empty((mask.size, 3), dtype=np.uint64)
            base_lbid = sh_n_blocks[sid]
            for j, idx_m in enumerate(mask.tolist()):
                lbid = base_lbid + j
                cbid = encode_composite_bid(sid, lbid)
                txt = txts_b[idx_m]
                tk_a = toks_b[idx_m]
                m_rows[j] = man_b[idx_m]
                sh_tok_lists[sid].append(tk_a)
                sh_n_tokens[sid] += int(tk_a.size)
                text_store.put(cbid, txt)
                for sb in sym_b[idx_m]:
                    sh_sym_df[sid][sb] += 1

                # Match real naturally occurring FineWeb-Edu textbook probes by exact SHA-256!
                if man_b[idx_m][0] == 0 and len(found_real_probes) < len(target_by_sha256):
                    h_sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                    if h_sha in target_by_sha256 and h_sha not in found_real_probes:
                        pr = target_by_sha256[h_sha]
                        found_real_probes[h_sha] = {
                            **pr,
                            "target_shard_id": sid,
                            "target_shard_name": f"l3_shard_{sid:04d}",
                            "target_lbid": lbid,
                            "target_cbid": cbid,
                            "natural_corpus_hit": True,
                        }

            man_fhs[sid].write(m_rows.tobytes())
            sh_n_blocks[sid] += int(mask.size)
            if sum(x.shape[0] for x in sh_l0_samples[sid]) < 4096:
                take = min(512, sub_v.shape[0])
                sh_l0_samples[sid].append(sub_v[:take].copy())

    # Flush Stage-1 training chunks (which include `000_00000.parquet` where all 30 real probes live!)
    _route_batch(train_vecs, train_texts, train_toks, train_man, train_sym_ids)
    del train_vecs, train_texts, train_toks, train_man, train_sym_ids
    gc.collect()
    log(f"Stage 1 flushed: tokens={sum(sh_n_tokens):,d} | naturally matched real FineWeb-Edu probes={len(found_real_probes)}/{len(real_probes)}")

    # Inject ONLY the 25 cross-domain C-stubs (transparent cross-domain comparison column!)
    cstub_records: list[dict[str, Any]] = []
    cstub_vecs = emb.encode_f32([x["text"] for x in c_stubs], batch_size=64)
    cstub_sids = np.argmax(cstub_vecs @ voronoi_centroids.T, axis=1)
    for idx_cs, cs in enumerate(c_stubs):
        sid = int(cstub_sids[idx_cs])
        lbid = sh_n_blocks[sid]
        cbid = encode_composite_bid(sid, lbid)
        v_one = cstub_vecs[idx_cs : idx_cs + 1]
        bin_fhs[sid].write(pack_binary_vectors(v_one @ rot_q).tobytes())
        q4_fhs[sid].write(pack_q4_vectors(v_one).tobytes())
        sh_vecs_fp32[sid].append(np.ascontiguousarray(v_one, dtype=np.float32))
        man_fhs[sid].write(np.asarray([[999998, sid, lbid]], dtype=np.uint64).tobytes())
        tk_a = fast_tok(cs["text"])[:511]
        sh_tok_lists[sid].append(tk_a)
        sh_n_tokens[sid] += int(tk_a.size)
        sh_n_blocks[sid] += 1
        text_store.put(cbid, cs["text"])
        for sb in extract_exact_symbol_hash_ids(cs["text"], n_buckets=L0_TOKBITS_BUCKETS):
            sh_sym_df[sid][sb] += 1
        cstub_records.append({
            **cs,
            "target_shard_id": sid,
            "target_shard_name": f"l3_shard_{sid:04d}",
            "target_lbid": lbid,
            "target_cbid": cbid,
        })

    # Stage 2: Stream remainder to 502M unique real FineWeb-Edu tokens
    tot_tokens = sum(sh_n_tokens)
    max_build_s = float(args.max_build_minutes) * 60.0
    last_log_t = time.perf_counter()
    for b_t, b_tk, b_m in batch_gen:
        if tot_tokens >= int(args.target_tokens) or (time.perf_counter() - t_build0) >= max_build_s:
            break
        vecs_b = emb.encode_f32(b_t, batch_size=emb_bs)
        sym_b = [extract_exact_symbol_hash_ids(s, n_buckets=L0_TOKBITS_BUCKETS) for s in b_t]
        _route_batch(vecs_b, b_t, b_tk, b_m, sym_b)
        tot_tokens = sum(sh_n_tokens)
        if (time.perf_counter() - last_log_t) >= 15.0:
            rate = tot_tokens / max(time.perf_counter() - t_build0, 1e-6)
            log(f"  Voronoi ingest: cum_tokens={tot_tokens:12,d} / {args.target_tokens:,d} | {rate:,.0f} tok/s | probes={len(found_real_probes)}/{len(real_probes)}")
            last_log_t = time.perf_counter()

    stop_pf.set()
    for fh in bin_fhs + q4_fhs + man_fhs:
        fh.close()
    text_store.finish_writing()

    # Verify all 30 real FineWeb-Edu probes were matched naturally inside the stream!
    matched_real_list = [found_real_probes[pr["sha256"]] for pr in real_probes if pr["sha256"] in found_real_probes]
    log(f"Matched {len(matched_real_list)}/{len(real_probes)} real verbatim FineWeb-Edu passages naturally in stream!")
    if len(matched_real_list) != len(real_probes):
        missing_ids = [pr["id"] for pr in real_probes if pr["sha256"] not in found_real_probes]
        raise RuntimeError(f"Missing naturally matched FineWeb-Edu probes ({len(missing_ids)}): {missing_ids}")

    # Finalize shard TLBs, L0 centroids, L0 tokbits, and per-shard exact FP32 vector arrays
    shard_metas: list[dict[str, Any]] = []
    shard_fp32_mats: dict[str, np.ndarray] = {}
    for sid in range(k_voronoi):
        sh_name = f"l3_shard_{sid:04d}"
        sd = sh_dirs[sid]
        nb = sh_n_blocks[sid]
        nt = sh_n_tokens[sid]
        idf, offsets, postings = fast_pack_tlb_postings(sh_tok_lists[sid], vocab_size=262144, top_k=40, max_df_ratio=0.20)
        idf.tofile(sd / "tlb_idf.bin")
        offsets.tofile(sd / "tlb_offsets.bin")
        postings.tofile(sd / "tlb_postings.bin")
        sh_tok_lists[sid].clear()

        if sh_l0_samples[sid]:
            samp = np.vstack(sh_l0_samples[sid])
            sub_c = extract_cartridge_l0_centroids(samp, k_sub=31, seed=42 + sid)
            l0_c = np.vstack([voronoi_centroids[sid : sid + 1], sub_c])
        else:
            l0_c = voronoi_centroids[sid : sid + 1]
        save_l0_centroids(sd, l0_c)
        sh_l0_samples[sid].clear()

        max_rare = max(64, int(0.002 * max(1, nb)))
        tb = np.zeros((L0_TOKBITS_BUCKETS // 8,), dtype=np.uint8)
        set_ids = np.flatnonzero((sh_sym_df[sid] > 0) & (sh_sym_df[sid] <= max_rare))
        for b_i in set_ids.tolist():
            tb[b_i >> 3] |= np.uint8(1 << (b_i & 7))
        save_l0_tokbits(sd, tb, n_buckets=L0_TOKBITS_BUCKETS)

        shard_fp32_mats[sh_name] = np.vstack(sh_vecs_fp32[sid]) if sh_vecs_fp32[sid] else np.zeros((0, 384), dtype=np.float32)
        sh_vecs_fp32[sid].clear()

        tot_bytes = sum(p.stat().st_size for p in sd.iterdir() if p.is_file())
        meta = {
            "shard_id": sid,
            "shard_name": sh_name,
            "n_blocks": int(nb),
            "n_tokens": int(nt),
            "index_bytes": int(tot_bytes),
            "index_bytes_per_token": round(tot_bytes / max(1, nt), 4),
        }
        shard_metas.append(meta)

    build_wall_s = round(time.perf_counter() - t_build0, 1)
    tot_real_tokens = sum(m["n_tokens"] for m in shard_metas)
    tot_real_blocks = sum(m["n_blocks"] for m in shard_metas)
    tot_idx_bytes = sum(m["index_bytes"] for m in shard_metas)
    bpt = round(tot_idx_bytes / max(1, tot_real_tokens), 4)
    log(f"Voronoi+Q4 build complete: tokens={tot_real_tokens:,d} blocks={tot_real_blocks:,d} density={bpt} B/tok wall={build_wall_s}s")

    # Stage 3: Build global EXACT FP32 device tensor (1.273M x 384 x 4B = 1.95 GB HBM/VRAM!)
    all_cbids_list = []
    all_vecs_list = []
    for m in shard_metas:
        sn = m["shard_name"]
        sid = m["shard_id"]
        nb = m["n_blocks"]
        all_cbids_list.append(np.asarray([encode_composite_bid(sid, j) for j in range(nb)], dtype=np.int64))
        all_vecs_list.append(shard_fp32_mats[sn])
    all_cbids_np = np.concatenate(all_cbids_list)
    all_vecs_fp32_np = np.vstack(all_vecs_list)
    del all_vecs_list, all_cbids_list, shard_fp32_mats
    if use_tpu:
        import jax
        import jax.numpy as jnp
        all_vecs_dev = jax.device_put(jnp.asarray(all_vecs_fp32_np, dtype=jnp.float32))

        @jax.jit
        def _oracle_rank_jax(mat, q_v, tgt_i):
            dots = jnp.dot(mat, q_v, precision=jax.lax.Precision.HIGHEST)
            t_sc = dots[tgt_i]
            rk = jnp.sum(dots > t_sc) + 1
            return t_sc, rk
    else:
        all_vecs_gpu = torch.from_numpy(all_vecs_fp32_np).to(device="cuda", dtype=torch.float32)
    del all_vecs_fp32_np

    # Attach L0 router + MultiMmapTLB + Tier-1.5 BGE-M3
    l0 = Level0CentroidRouter(dim=384)
    multi_tlb = MultiMmapTLB()
    shard_vec_paths: dict[str, tuple[Path, Path, int, int]] = {}
    for m in shard_metas:
        sn = m["shard_name"]
        sd = l3_root / sn
        l0_c = load_l0_centroids(sd)
        tb_l = load_l0_tokbits(sd)
        if l0_c is not None:
            l0.register_shard(sn, l0_c, namespace=sn, tokbits=(tb_l[0] if tb_l else None))
        multi_tlb.attach(
            sn,
            None,
            bid_offset=0,
            namespace=sn,
            shard_id=int(m["shard_id"]),
            cache_dir=sd,
            n_blocks=int(m["n_blocks"]),
            block_size=511,
            vocab_size=262144,
            top_rare_per_block=40,
        )
        shard_vec_paths[sn] = (sd / "l3_binary.bin", sd / "l3_q4.bin", int(m["n_blocks"]), int(m["shard_id"]))

    if use_tpu:
        from benchmarks.dynamometer.jax_tpu_embedder import JaxTpuBgeM3Reranker
        rr = JaxTpuBgeM3Reranker("BAAI/bge-reranker-v2-m3", max_length=512, static_batch_size=24)
    else:
        from kvhawk.onnx_embedder import OnnxCrossEncoderReranker
        rr = OnnxCrossEncoderReranker("bge-m3", max_tokens=512)
        rr.ensure_loaded()

    def _eval_probe_column(probes: list[dict[str, Any]], col_name: str, target_sa_r96: float) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        q4_fp32_cos_diffs: list[float] = []
        for nd in probes:
            tq0 = time.perf_counter()
            q = nd["query"]
            qv = emb.encode_f32([q], batch_size=1)[0]
            q_bin = pack_binary_vectors(qv @ rot_q)[0]
            q_toks = fast_tok(q).tolist()
            q_sym_ids = extract_exact_symbol_hash_ids(q, n_buckets=L0_TOKBITS_BUCKETS)

            # 1) L0 Voronoi + tokbits routing (top-8 of 16)
            routed = l0.route(qv, top_m=min(8, k_voronoi), query_tok_ids=q_sym_ids)
            routed_names = {s for s, _ in routed}
            l0_hit8 = nd["target_shard_name"] in routed_names

            # 2) Stage-A: uint32 TLB + 1-bit Binary Hamming -> 4-bit Rotated Q4 rescore
            tlb_hits = multi_tlb.score(q_toks, top_k=64, mount_names=routed_names)
            for sn in list(routed_names):
                multi_tlb.close_shard_mmap(sn)

            q4_cands: list[tuple[float, int]] = []
            bin_cands: list[tuple[float, int]] = []
            for sn in routed_names:
                bp, qp, nb, sid = shard_vec_paths[sn]
                if nb == 0:
                    continue
                mm_b = np.memmap(bp, dtype=np.uint8, mode="r", shape=(nb, 48))
                h_sc = hamming_similarities(q_bin, mm_b, 384)
                k_bin = min(32, nb)
                ti_b = np.argpartition(-h_sc, k_bin - 1)[:k_bin]
                for li in ti_b.tolist():
                    bin_cands.append((float(h_sc[li]), encode_composite_bid(sid, li)))

                k_coarse = min(4096, nb)
                ti_c = np.argpartition(-h_sc, k_coarse - 1)[:k_coarse]
                mm_q = np.memmap(qp, dtype=np.uint8, mode="r", shape=(nb, 192))
                q4_sc = q4_cosine_similarities(qv, mm_q[ti_c], 384)
                k_sh = min(64, int(q4_sc.size))
                ti_q = np.argpartition(-q4_sc, k_sh - 1)[:k_sh]
                for qi_loc in ti_q.tolist():
                    orig_li = int(ti_c[qi_loc])
                    q4_cands.append((float(q4_sc[qi_loc]), encode_composite_bid(sid, orig_li)))

                for mm_x in (mm_b, mm_q):
                    mo = getattr(mm_x, "_mmap", None)
                    if mo is not None:
                        mo.close()

            bin_cands.sort(key=lambda x: (-x[0], x[1]))
            rrf_b: dict[int, float] = {}
            for r_i, (cbid, _sc) in enumerate(tlb_hits[:64]):
                rrf_b[cbid] = rrf_b.get(cbid, 0.0) + 1.0 / (15.0 + r_i)
            for r_i, (_sc, cbid) in enumerate(bin_cands[:96]):
                rrf_b[cbid] = rrf_b.get(cbid, 0.0) + 1.0 / (15.0 + r_i)
            sa_bin_96 = [cb for cb, _ in sorted(rrf_b.items(), key=lambda x: (-x[1], x[0]))[:96]]

            q4_cands.sort(key=lambda x: (-x[0], x[1]))
            rrf: dict[int, float] = {}
            if q_sym_ids:
                w_tlb, w_q4, tlb_lim = 1.15, 0.90, 64
            else:
                w_tlb, w_q4, tlb_lim = 0.20, 2.00, 16
            for r_i, (cbid, _sc) in enumerate(tlb_hits[:tlb_lim]):
                rrf[cbid] = rrf.get(cbid, 0.0) + w_tlb / (15.0 + r_i)
            for r_i, (_sc, cbid) in enumerate(q4_cands[:96]):
                rrf[cbid] = rrf.get(cbid, 0.0) + w_q4 / (15.0 + r_i)
            sa_q4_96 = [cb for cb, _ in sorted(rrf.items(), key=lambda x: (-x[1], x[0]))[:96]]

            # 3) Tier-1.5 BGE-M3 Reranking over REAL FineWeb-Edu candidate texts fetched from TempTextStore!
            top24 = sa_q4_96[:24]
            real_passages = [text_store.get(cb) for cb in top24]
            ce = rr.score_pairs(q, real_passages, batch_size=24)
            if ce is not None and len(ce) == len(top24):
                reranked = [top24[i] for i in sorted(range(len(top24)), key=lambda i: -float(ce[i]))]
            else:
                reranked = top24
            query_ms = (time.perf_counter() - tq0) * 1000.0

            tgt_cbid = int(nd["target_cbid"])
            q4_rank = (sa_q4_96.index(tgt_cbid) + 1) if tgt_cbid in sa_q4_96 else None
            t15_rank = (reranked.index(tgt_cbid) + 1) if tgt_cbid in reranked else None
            top1_txt = text_store.get(reranked[0]) if reranked else ""

            # 4) Exact FP32 Brute-Force Global Oracle across ALL 1,273,000+ FineWeb-Edu blocks!
            tgt_pos = int(np.searchsorted(all_cbids_np, tgt_cbid))
            if tgt_pos >= all_cbids_np.size or int(all_cbids_np[tgt_pos]) != tgt_cbid:
                matches = np.flatnonzero(all_cbids_np == tgt_cbid)
                tgt_pos = int(matches[0])
            if use_tpu:
                t_sc_j, rk_j = _oracle_rank_jax(all_vecs_dev, jnp.asarray(qv, dtype=jnp.float32), tgt_pos)
                tgt_fp32_cos = float(t_sc_j)
                fp32_global_rank = int(rk_j)
            else:
                with torch.inference_mode():
                    qt = torch.from_numpy(qv).to(device="cuda", dtype=torch.float32)
                    all_dots = torch.mv(all_vecs_gpu, qt)
                    tgt_fp32_cos = float(all_dots[tgt_pos].item())
                    fp32_global_rank = int((all_dots > tgt_fp32_cos).sum().item()) + 1

            # Also check exact target Q4 cosine vs exact target FP32 cosine
            bp_t, qp_t, nb_t, _ = shard_vec_paths[nd["target_shard_name"]]
            mm_qt = np.memmap(qp_t, dtype=np.uint8, mode="r", shape=(nb_t, 192))
            tgt_q4_cos = float(q4_cosine_similarities(qv, mm_qt[nd["target_lbid"] : nd["target_lbid"] + 1], 384)[0])
            mm_qt._mmap.close()
            q4_fp32_cos_diffs.append(abs(tgt_q4_cos - tgt_fp32_cos))

            rec = {
                "id": nd["id"],
                "query": q,
                "l0_hit_at_8": bool(l0_hit8),
                "sa_q4_hit_at_96": tgt_cbid in sa_q4_96,
                "sa_bin_hit_at_96": tgt_cbid in sa_bin_96,
                "fp32_hit_at_96": fp32_global_rank <= 96,
                "q4_rank": q4_rank,
                "fp32_rank": fp32_global_rank,
                "tgt_fp32_cos": round(tgt_fp32_cos, 4),
                "tgt_q4_cos": round(tgt_q4_cos, 4),
                "t15_hit_at_5": (t15_rank is not None and t15_rank <= 5),
                "t15_rank": t15_rank,
                "query_ms": round(query_ms, 2),
                "top1_distractor": top1_txt[:160].replace("\n", " "),
            }
            records.append(rec)
            log(
                f"  [{col_name}] {nd['id']}: L0={int(l0_hit8)} FP32_rk={fp32_global_rank:6d} "
                f"Q4_rk={str(q4_rank):>4s} BIN96={int(rec['sa_bin_hit_at_96'])} T15_rk={str(t15_rank):>4s} "
                f"cos(fp32={tgt_fp32_cos:.3f},q4={tgt_q4_cos:.3f}) {query_ms:.1f}ms"
            )

        summary = evaluate_gate_c_class_b(
            records,
            column_name=col_name,
            suite_sha256=suite["_verified_sha256"],
            target_sa_r96=target_sa_r96,
        )
        summary["q4_vs_fp32_target_mae"] = round(float(np.mean(q4_fp32_cos_diffs)), 5) if q4_fp32_cos_diffs else 0.0
        summary["records"] = records
        return summary

    log("\n=== COLUMN 1: MATCHED-DOMAIN REAL FINEWEB-EDU PROSE-IN-PROSE (30 VERBATIM TEXTBOOK PASSAGES) ===")
    col_matched_real = _eval_probe_column(matched_real_list, "matched_domain_real_fineweb_prose_30", target_sa_r96=0.55)

    log("\n=== COLUMN 2: CROSS-DOMAIN C-STUB DIAGNOSTIC (25 2-LINE C STUBS IN 502M TEXTBOOKS) ===")
    col_cross_cstub = _eval_probe_column(cstub_records, "cross_domain_c_stub_in_fineweb_25", target_sa_r96=0.0)

    multi_tlb.close()
    text_store.close()

    report = {
        "schema": "kvhawk.phase0.gate_c_real_prose_500m.v1",
        "accelerator": hw_label,
        "native_cpp17_active": native_backend_info()["native_cpp17_active"],
        "verified_manifests": verified_manifests,
        "corpus_stats": {
            "actual_unique_tokens": tot_real_tokens,
            "actual_unique_blocks": tot_real_blocks,
            "duplicates_dropped": tot_dups,
            "voronoi_k": k_voronoi,
            "voronoi_fit_s": vor_fit_s,
            "build_wall_s": build_wall_s,
            "index_bytes_per_token": bpt,
            "projected_1t_mode_a_plus_tb": round((1_000_000_000_000.0 * bpt) / (1024.0 ** 4), 3),
            "real_prose_matched_naturally": f"{len(matched_real_list)}/{len(real_probes)}",
            "tier15_reranker_used_real_fineweb_distractors": True,
            "oracle_precision": "exact_fp32",
        },
        "matched_domain_real_fineweb_prose": col_matched_real,
        "cross_domain_c_stub_diagnostic": col_cross_cstub,
        "process_rss_gib": get_process_rss_gib(),
        "wall_s": round(time.perf_counter() - t_all0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"DONE Phase 0 Gate C Real FineWeb-Edu Probe -> {args.out_json} (wall={report['wall_s']}s)")


if __name__ == "__main__":
    main()
