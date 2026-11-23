#!/usr/bin/env python3
"""Stage 2.5: Flat Binary `os.pread` NVMe 3-Bit KV Shard Store & 2-Stage Cascade Router.

Upgrades Stage-2 disk I/O and million-block routing toward 1B-token scale:
  1. `FlatNVMeKVShardStore`: packs frozen Pre-RoPE 3-bit TurboQuant K/V tensors across all global
     layers into contiguous flat binary shard files (`~1 GiB` per shard, `972 B/tok` on Gemma-4-E2B),
     replacing per-block `torch.save` `.pt` files and enabling lock-free `os.pread` page-in directly
     into Stage-1 `PreallocTurboQuantKVCache`.
  2. `TwoStageCascadeRouter`: Stage-A rotated `1-bit` scan (`64 B/blk` in GPU VRAM) -> Top-K coarse
     candidates -> Stage-B exact `INT8` MaxSim gather (`512 B/blk` in Host RAM) + optional `BM25`
     TLB RRF union rerank.
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ


def _packed_coord_bytes(dim: int, bits: int) -> int:
    if bits == 2:
        return dim // 4
    if bits == 3:
        return (dim // 8) * 3
    raise ValueError(f"Unsupported quantization bits={bits}; expected 2 or 3.")


@torch.no_grad()
def _quantize_pre_rope_batch_kv(
    k_sl: torch.Tensor,         # (B, H_kv, S, D)
    v_sl: torch.Tensor,         # (B, H_kv, S, D)
    codec: TQ.TurboQuantCodec,
    k_bits: int | None = None,
    k_thresh: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized MSE-only Pre-RoPE K + V packing across a whole batch `[B, H_kv, S, D]`.

    Produces bitwise-identical outputs to row-by-row `codec.quantize_keys`/`quantize_values`
    (`idx_p`, `norm`) when `k_bits == codec.k_mse_bits`, while skipping unused QJL sketches
    because Pre-RoPE K is re-rotated and freshly quantized at page-in time.
    """
    kb = int(codec.k_mse_bits if k_bits is None else k_bits)
    kt = codec.k_thresh if k_thresh is None else k_thresh
    kf = k_sl.float()
    kn = kf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    ky = codec.pi_k.forward(kf / kn)
    k_idx = torch.bucketize(ky, kt)
    k_idx_p = TQ.pack_2bit(k_idx) if kb == 2 else TQ.pack_3bit(k_idx)

    vf = v_sl.float()
    vn = vf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    vy = codec.pi_v.forward(vf / vn)
    v_idx = torch.bucketize(vy, codec.v_thresh)
    v_idx_p = TQ.pack_2bit(v_idx) if codec.v_mse_bits == 2 else TQ.pack_3bit(v_idx)

    return k_idx_p, kn.to(torch.float16), v_idx_p, vn.to(torch.float16)


class FlatNVMeKVShardStore:
    """Contiguous flat binary NVMe shard store with `os.pread` zero-pickle page-in."""

    def __init__(
        self,
        store_dir: str | Path,
        codecs: dict[int, TQ.TurboQuantCodec],
        shard_max_bytes: int = 1 << 30,
        k_archive_bits: int | None = None,
    ):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.codecs = codecs
        self.global_layers = sorted(codecs.keys())
        self.shard_max_bytes = int(shard_max_bytes)

        self.k_arch_bits: dict[int, int] = {}
        self.k_arch_centroids: dict[int, torch.Tensor] = {}
        self.k_arch_thresh: dict[int, torch.Tensor] = {}
        cb_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for li in self.global_layers:
            c = codecs[li]
            kb = int(c.k_mse_bits if k_archive_bits is None else k_archive_bits)
            self.k_arch_bits[li] = kb
            if kb == int(c.k_mse_bits):
                self.k_arch_centroids[li] = c.k_centroids
                self.k_arch_thresh[li] = c.k_thresh
            else:
                ck = (c.dim, kb, str(c.device))
                if ck not in cb_cache:
                    kc, kt = TQ.solve_beta_lloyd_max(c.dim, kb)
                    cb_cache[ck] = (kc.to(c.device), kt.to(c.device))
                self.k_arch_centroids[li], self.k_arch_thresh[li] = cb_cache[ck]

        self.meta: dict[int, tuple[int, int, int, int, int]] = {}  # bid -> (shard_idx, offset, n_tok, h_kv, byte_len)
        self.shard_paths: list[Path] = []
        self._wfd: int | None = None
        self._cur_shard_idx: int = -1
        self._cur_offset: int = 0
        self._rfds: dict[int, int] = {}
        self.total_bytes_written: int = 0
        self.total_tokens_written: int = 0

    def _open_new_shard(self):
        if self._wfd is not None:
            os.close(self._wfd)
            self._wfd = None
        self._cur_shard_idx = len(self.shard_paths)
        sp = self.store_dir / f"shard_{self._cur_shard_idx:04d}.bin"
        self.shard_paths.append(sp)
        self._wfd = os.open(sp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        self._cur_offset = 0

    def _get_rfd(self, shard_idx: int) -> int:
        rfd = self._rfds.get(shard_idx)
        if rfd is None:
            rfd = os.open(self.shard_paths[shard_idx], os.O_RDONLY)
            self._rfds[shard_idx] = rfd
        return rfd

    def close(self):
        if self._wfd is not None:
            try:
                os.close(self._wfd)
            except OSError:
                pass
            self._wfd = None
        for rfd in list(self._rfds.values()):
            try:
                os.close(rfd)
            except OSError:
                pass
        self._rfds.clear()

    def cleanup(self):
        self.close()
        shutil.rmtree(self.store_dir, ignore_errors=True)

    def save_manifest(self, path: str | Path):
        if self._wfd is not None:
            try:
                os.close(self._wfd)
            except OSError:
                pass
            self._wfd = None
            self._cur_shard_idx = -1
            self._cur_offset = 0
        payload = {
            "k_archive_bits": {str(k): int(v) for k, v in self.k_arch_bits.items()},
            "shard_files": [p.name for p in self.shard_paths],
            "meta": {str(k): list(v) for k, v in self.meta.items()},
            "total_bytes_written": int(self.total_bytes_written),
            "total_tokens_written": int(self.total_tokens_written),
        }
        Path(path).write_text(json.dumps(payload))

    def mount_cartridge_dir(self, part_dir: str | Path) -> list[int]:
        """Mount a flat `.kvrepo` / shard directory (`manifest.json` + `.bin` shards) with zero copy."""
        pdir = Path(part_dir)
        man = json.loads((pdir / "manifest.json").read_text())
        shard_base = len(self.shard_paths)
        for fname in man["shard_files"]:
            self.shard_paths.append(pdir / fname)
        mounted_bids: list[int] = []
        for bid_s, rec in man["meta"].items():
            bid = int(bid_s)
            local_sidx, offset, n_tok, h_kv, blk_bytes = rec
            self.meta[bid] = (
                shard_base + int(local_sidx),
                int(offset),
                int(n_tok),
                int(h_kv),
                int(blk_bytes),
            )
            mounted_bids.append(bid)
        self.total_bytes_written += int(man["total_bytes_written"])
        self.total_tokens_written += int(man["total_tokens_written"])
        return mounted_bids

    def unmount_block_ids(self, block_ids: list[int]) -> int:
        """Unregister unmounted cartridge block IDs in O(delta) without mutating underlying files."""
        removed = 0
        referenced_shards: set[int] | None = None
        removed_shards: set[int] = set()
        for bid in block_ids:
            rec = self.meta.pop(int(bid), None)
            if rec is not None:
                removed += 1
                removed_shards.add(int(rec[0]))
        if removed_shards:
            referenced_shards = {int(rec[0]) for rec in self.meta.values()}
            for sidx in removed_shards - referenced_shards:
                rfd = self._rfds.pop(sidx, None)
                if rfd is not None:
                    try:
                        os.close(rfd)
                    except OSError:
                        pass
        return removed

    @classmethod
    def from_multi_part_dirs(
        cls,
        part_dirs: list[str | Path],
        codecs: dict[int, TQ.TurboQuantCodec],
        work_dir: str | Path,
        k_archive_bits: int | None = 3,
    ) -> "FlatNVMeKVShardStore":
        inst = cls(work_dir, codecs, shard_max_bytes=1 << 30, k_archive_bits=k_archive_bits)
        for pd in part_dirs:
            inst.mount_cartridge_dir(pd)
        return inst

    @torch.no_grad()
    def archive_batch(
        self,
        block_ids: list[int],
        kv_global_pre: dict[int, tuple[torch.Tensor, torch.Tensor]],
        valid_lens: list[int],
        start_indices: list[int] | None = None,
    ):
        B = len(block_ids)
        if B == 0:
            return
        if start_indices is None:
            start_indices = [0] * B

        # Quantize entire batch per global layer on GPU, transfer once per layer to CPU numpy
        layer_cpu: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        h_kv = None
        for li in self.global_layers:
            k_pre_full, v_full = kv_global_pre[li]
            if h_kv is None:
                h_kv = int(k_pre_full.shape[1])
            ki, kn, vi, vn = _quantize_pre_rope_batch_kv(
                k_pre_full, v_full, self.codecs[li],
                k_bits=self.k_arch_bits[li], k_thresh=self.k_arch_thresh[li],
            )
            layer_cpu[li] = (
                ki.cpu().numpy(),
                kn.cpu().numpy(),
                vi.cpu().numpy(),
                vn.cpu().numpy(),
            )

        assert h_kv is not None
        if self._wfd is None:
            self._open_new_shard()

        pending_chunks: list[bytes] = []
        pending_bytes = 0

        def _flush_pending():
            nonlocal pending_chunks, pending_bytes
            if not pending_chunks:
                return
            assert self._wfd is not None
            payload = b"".join(pending_chunks)
            mv = memoryview(payload)
            written = 0
            while written < len(payload):
                written += os.write(self._wfd, mv[written:])
            self._cur_offset += written
            self.total_bytes_written += written
            pending_chunks.clear()
            pending_bytes = 0

        for r in range(B):
            bid = int(block_ids[r])
            s0 = int(start_indices[r])
            n_end = int(valid_lens[r])
            n_tok = n_end - s0
            assert n_tok > 0, f"Empty block_id={bid} valid_len={n_end} start_idx={s0}"

            blk_parts: list[bytes] = []
            blk_bytes = 0
            for li in self.global_layers:
                ki_np, kn_np, vi_np, vn_np = layer_cpu[li]
                for arr in (ki_np, kn_np, vi_np, vn_np):
                    sl = np.ascontiguousarray(arr[r, :, s0:n_end, :])
                    b_raw = sl.tobytes()
                    blk_parts.append(b_raw)
                    blk_bytes += len(b_raw)

            if self._cur_offset + pending_bytes > 0 and (self._cur_offset + pending_bytes + blk_bytes) > self.shard_max_bytes:
                _flush_pending()
                self._open_new_shard()

            offset = self._cur_offset + pending_bytes
            self.meta[bid] = (self._cur_shard_idx, offset, n_tok, h_kv, blk_bytes)
            self.total_tokens_written += n_tok
            pending_chunks.extend(blk_parts)
            pending_bytes += blk_bytes

        _flush_pending()

    @torch.no_grad()
    def archive_single(
        self,
        block_id: int,
        kv_global_pre: dict[int, tuple[torch.Tensor, torch.Tensor]],
        row_idx: int,
        valid_len: int,
        start_idx: int = 0,
    ):
        sliced = {
            li: (k[row_idx : row_idx + 1], v[row_idx : row_idx + 1])
            for li, (k, v) in kv_global_pre.items()
        }
        self.archive_batch([int(block_id)], sliced, [int(valid_len)], [int(start_idx)])

    def stats(self) -> dict:
        return {
            "n_blocks": len(self.meta),
            "n_shards": len(self.shard_paths),
            "total_tokens_archived": int(self.total_tokens_written),
            "total_bytes_written": int(self.total_bytes_written),
            "total_gib_written": round(self.total_bytes_written / float(1 << 30), 4),
            "bytes_per_token": round(self.total_bytes_written / max(1, self.total_tokens_written), 2),
        }

    @torch.no_grad()
    def page_in_blocks_to_triton_cache(
        self,
        model: nn.Module,
        block_ids: list[int],
        cache: TTQ.PreallocTurboQuantKVCache,
    ) -> dict:
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        tm = YD.get_text_model(model)
        dev = cache.device
        cache.seq_len = 0
        cache.slide_k.clear()
        cache.slide_v.clear()
        for li in cache.layer_len:
            cache.layer_len[li] = 0

        metas = [self.meta[int(bid)] for bid in block_ids]
        raw_blocks: list[bytes] = []
        total_read_bytes = 0

        t_disk0 = time.perf_counter()
        for shard_idx, offset, _, _, byte_len in metas:
            rfd = self._get_rfd(shard_idx)
            chunks = []
            rem = byte_len
            cur = offset
            while rem > 0:
                chunk = os.pread(rfd, rem, cur)
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading shard={shard_idx} offset={cur}")
                chunks.append(chunk)
                rem -= len(chunk)
                cur += len(chunk)
            raw_blocks.append(chunks[0] if len(chunks) == 1 else b"".join(chunks))
            total_read_bytes += byte_len
        disk_read_ms = (time.perf_counter() - t_disk0) * 1000.0

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_page0 = time.perf_counter()

        T_paged = sum(m[2] for m in metas)
        pos_ids = torch.arange(T_paged, dtype=torch.long, device=dev).unsqueeze(0)
        dummy = torch.empty((1, T_paged, 1), dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32, device=dev)
        cos_full, sin_full = tm.rotary_emb(dummy, pos_ids, "full_attention")

        cursors = [0] * len(block_ids)
        for li in self.global_layers:
            cache._ensure_cap(li, T_paged + 128)
            codec = cache.codecs[li]
            kb = self.k_arch_bits[li]
            k_cent = self.k_arch_centroids[li]
            k_w = _packed_coord_bytes(codec.dim, kb)
            v_w = _packed_coord_bytes(codec.dim, codec.v_mse_bits)

            k_idx_list, k_norm_list, v_idx_list, v_norm_list = [], [], [], []
            for bi, raw in enumerate(raw_blocks):
                _, _, n_tok, h_kv, _ = metas[bi]
                c = cursors[bi]

                k_idx_n = h_kv * n_tok * k_w
                k_idx_list.append(np.frombuffer(raw, dtype=np.uint8, count=k_idx_n, offset=c).reshape(1, h_kv, n_tok, k_w))
                c += k_idx_n

                k_norm_el = h_kv * n_tok
                k_norm_list.append(np.frombuffer(raw, dtype=np.float16, count=k_norm_el, offset=c).reshape(1, h_kv, n_tok, 1))
                c += k_norm_el * 2

                v_idx_n = h_kv * n_tok * v_w
                v_idx_list.append(np.frombuffer(raw, dtype=np.uint8, count=v_idx_n, offset=c).reshape(1, h_kv, n_tok, v_w))
                c += v_idx_n

                v_norm_el = h_kv * n_tok
                v_norm_list.append(np.frombuffer(raw, dtype=np.float16, count=v_norm_el, offset=c).reshape(1, h_kv, n_tok, 1))
                c += v_norm_el * 2
                cursors[bi] = c

            # Coalesced single CPU concatenation -> 1 H2D copy per tensor + 1 vectorized dequantize
            v_idx_dev = torch.from_numpy(np.concatenate(v_idx_list, axis=2)).to(dev, non_blocking=True)
            v_norm_dev = torch.from_numpy(np.concatenate(v_norm_list, axis=2)).to(dev, non_blocking=True)
            cache.buf_v[li]["idx_p"][:, :, :T_paged, :].copy_(v_idx_dev)
            cache.buf_v[li]["v_norm"][:, :, :T_paged, :].copy_(v_norm_dev)

            k_idx_dev = torch.from_numpy(np.concatenate(k_idx_list, axis=2)).to(dev, non_blocking=True)
            k_norm_dev = torch.from_numpy(np.concatenate(k_norm_list, axis=2)).to(dev, non_blocking=True)
            idx_k = TQ.unpack_2bit(k_idx_dev) if kb == 2 else TQ.unpack_3bit(k_idx_dev)
            k_pre_all = codec.pi_k.inverse(k_cent[idx_k] * k_norm_dev.float())
            k_rot = apply_rotary_pos_emb(k_pre_all, cos_full, sin_full, unsqueeze_dim=1)
            kp_new = codec.quantize_keys(k_rot)
            for fk, val in kp_new.items():
                cache.buf_k[li][fk][:, :, :T_paged, :].copy_(val)
            cache.layer_len[li] = T_paged

        cache.seq_len = T_paged
        if dev.type == "cuda":
            torch.cuda.synchronize()
        page_in_ms = (time.perf_counter() - t_page0) * 1000.0
        return {
            "paged_tokens": int(T_paged),
            "disk_read_ms": round(disk_read_ms, 2),
            "page_in_ms": round(page_in_ms, 2),
            "bytes_read": int(total_read_bytes),
        }


def _compute_bm_gate_weight(sc_bm_sub: torch.Tensor, q_sig_idf: float) -> float:
    """General matchable-IDF symmetric [0, 1] RRF gate (no domain-specific boosts)."""
    bm_max = float(sc_bm_sub.max().item())
    bm_gate = min(1.0, bm_max / max(1e-6, q_sig_idf)) if q_sig_idf > 0.0 else 1.0
    return min(1.0, max(0.0, (bm_gate - 0.15) / 0.20))


def _rrf_fuse_dense_and_bm25(
    sc_i8_sub: torch.Tensor,
    sc_bm_sub: torch.Tensor,
    q_sig_idf: float,
    min_bm: float,
) -> torch.Tensor:
    """Fuse Stage-B INT8 MaxSim ranks with matchable-IDF peak-gated BM25 ranks."""
    n_c = int(sc_i8_sub.shape[0])
    dev = sc_i8_sub.device
    rank_d = torch.empty((n_c,), dtype=torch.float32, device=dev)
    order_d = torch.argsort(sc_i8_sub, descending=True)
    rank_d[order_d] = torch.arange(n_c, dtype=torch.float32, device=dev)
    final_sc = (1.0 / (15.0 + rank_d)) + 1e-4 * sc_i8_sub

    w_bm = _compute_bm_gate_weight(sc_bm_sub, q_sig_idf)
    pos_idx = torch.nonzero(sc_bm_sub >= min_bm, as_tuple=False).squeeze(-1)
    if pos_idx.numel() > 0 and w_bm > 0.0:
        order_b = pos_idx[torch.argsort(sc_bm_sub[pos_idx], descending=True)]
        final_sc[order_b] += w_bm / (15.0 + torch.arange(order_b.numel(), dtype=torch.float32, device=dev))
    return final_sc


class TwoStageCascadeRouter:
    """2-Stage Coarse-to-Fine Router:
      Stage A: GPU VRAM rotated `1-bit` scan (`64 B/blk`) -> Top-K coarse candidates
      Stage B: Host RAM `INT8` MaxSim gather (`512 B/blk`) + optional `BM25` TLB RRF union rerank.
    """

    def __init__(
        self,
        d_u8_gpu: torch.Tensor,          # (N, M_d, Bb) uint8 on GPU (or compute device)
        d_i8_cpu: torch.Tensor,          # (N, M_d, D) int8 on CPU RAM
        d_sc_cpu: torch.Tensor,          # (N, M_d) float16 on CPU RAM
        rot_emb: TQ.FastRandomOrthogonal,
        bm25_tlb: H1B.NativeGemmaTokenTLB | None = None,
        ivf_index: S2.TwoLevelIVFRouterIndex | None = None,
        n_probe: int = 48,
    ):
        self.d_u8 = d_u8_gpu
        self.d_i8_cpu = d_i8_cpu.cpu()
        self.d_sc_cpu = d_sc_cpu.cpu()
        self.rot_emb = rot_emb
        self.bm25_tlb = bm25_tlb
        self.ivf_index = ivf_index
        self.n_probe = int(n_probe)
        self.device = d_u8_gpu.device
        self.N = int(d_u8_gpu.shape[0])
        self.lut = H1B._popcnt_lut(self.device)

    def vram_mib(self) -> float:
        if self.ivf_index is not None:
            return self.ivf_index.memory_mib()
        return round(self.d_u8.numel() * self.d_u8.element_size() / (1024.0 * 1024.0), 3)

    def ram_mib(self) -> float:
        b = self.d_i8_cpu.numel() * self.d_i8_cpu.element_size() + self.d_sc_cpu.numel() * self.d_sc_cpu.element_size()
        return round(b / (1024.0 * 1024.0), 3)

    @torch.no_grad()
    def search_cascade(
        self,
        q_vecs_1q: torch.Tensor,
        q_tok_ids: list[int] | None = None,
        k_coarse: int = 256,
        top_k: int = 16,
        use_rrf: bool = False,
    ) -> tuple[list[int], dict]:
        if q_vecs_1q.ndim == 2:
            q1 = q_vecs_1q.unsqueeze(0)
        else:
            q1 = q_vecs_1q[:1]
        kc = min(int(k_coarse), self.N)
        tk = min(int(top_k), self.N)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Stage A: 1-bit VRAM scan (IVF-accelerated when mounted, else exact 1-bit)
        if self.ivf_index is not None:
            top_coarse, stage1_ms = self.ivf_index.search(
                q1[0].to(self.device), self.rot_emb, n_probe=self.n_probe, top_k=kc,
            )
        else:
            sc_1bit = S2.score_router_1bit(q1, self.d_u8, self.rot_emb, chunk_n=16384)[0]
            top_coarse = torch.topk(sc_1bit, k=kc).indices.cpu().tolist()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            stage1_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bm_top: list[int] = []
        bm_sc_np = None
        q_sig_idf = 0.0
        min_bm = 1e-6
        if use_rrf and self.bm25_tlb is not None and q_tok_ids is not None:
            tlb = self.bm25_tlb
            q_uniq = [int(t) for t in set(q_tok_ids) if 0 <= int(t) < tlb.vocab_size]
            matchable_idfs = [
                float(tlb.idf[t]) for t in q_uniq
                if (tlb.offsets[t + 1] > tlb.offsets[t]) and float(tlb.idf[t]) > 0.0
            ]
            if matchable_idfs:
                matchable_idfs.sort(reverse=True)
                q_sig_idf = float(sum(matchable_idfs[: min(4, len(matchable_idfs))]))
            bm_sc_np, _ = tlb.score_query_ids(q_tok_ids)
            min_bm = max(1e-6, 0.18 * q_sig_idf) if q_sig_idf > 0.0 else 1e-6
            pos_bm = np.flatnonzero(bm_sc_np >= min_bm)
            if pos_bm.size > kc:
                part_sub = np.argpartition(bm_sc_np[pos_bm], -kc)[-kc:]
                top_pos = pos_bm[part_sub]
                bm_top = top_pos[np.argsort(-bm_sc_np[top_pos])].tolist()
            elif pos_bm.size > 0:
                bm_top = pos_bm[np.argsort(-bm_sc_np[pos_bm])].tolist()

        if bm_top:
            seen = set(top_coarse)
            cands = list(top_coarse)
            for idx in bm_top:
                if idx not in seen:
                    seen.add(idx)
                    cands.append(idx)
        else:
            cands = top_coarse

        cand_t = torch.tensor(cands, dtype=torch.long, device=torch.device("cpu"))
        sub_i8 = self.d_i8_cpu[cand_t].to(self.device)
        sub_sc = self.d_sc_cpu[cand_t].to(self.device)
        sc_i8_sub = S2.score_router_int8(q1.to(self.device), sub_i8, sub_sc, chunk_n=len(cands))[0]

        if use_rrf and bm_sc_np is not None and len(bm_top) > 0:
            sc_bm_sub = torch.from_numpy(bm_sc_np[np.asarray(cands, dtype=np.int64)]).to(self.device)
            final_sc = _rrf_fuse_dense_and_bm25(sc_i8_sub, sc_bm_sub, q_sig_idf, min_bm)
        else:
            final_sc = sc_i8_sub

        pick_idx = torch.topk(final_sc, k=min(tk, len(cands))).indices.cpu().tolist()
        out_ids = [int(cands[i]) for i in pick_idx]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        stage2_ms = (time.perf_counter() - t1) * 1000.0
        return out_ids, {
            "stage1_1bit_ms": round(stage1_ms, 3),
            "stage2_rerank_ms": round(stage2_ms, 3),
            "total_ms": round(stage1_ms + stage2_ms, 3),
        }

    @torch.no_grad()
    def evaluate_modes(
        self,
        q_vecs: torch.Tensor,               # (Q, M_q, D)
        q_tok_lists: list[list[int]],
        gt_lists: list[set[int]],
        k_coarse: int = 256,
        top_k: int = 16,
    ) -> dict:
        Q = q_vecs.shape[0]
        kc = min(int(k_coarse), self.N)
        tk = min(int(top_k), self.N)

        # Evaluate 1-bit VRAM scan cleanly
        t_b0 = time.perf_counter()
        sc_1bit = S2.score_router_1bit(q_vecs.to(self.device), self.d_u8, self.rot_emb, chunk_n=16384)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms_1bit = (time.perf_counter() - t_b0) * 1000.0 / max(1, Q)
        top_1bit = torch.topk(sc_1bit, k=tk, dim=-1).indices.cpu().tolist()

        # Full exact INT8 baseline across Host RAM (chunked onto GPU for honest recall comparison)
        t_i0 = time.perf_counter()
        sc_i8_exact = torch.empty((Q, self.N), dtype=torch.float32, device=self.device)
        q_dev = q_vecs.to(self.device)
        for s in range(0, self.N, 8192):
            e = min(self.N, s + 8192)
            sub_i8 = self.d_i8_cpu[s:e].to(self.device)
            sub_sc = self.d_sc_cpu[s:e].to(self.device)
            sc_i8_exact[:, s:e] = S2.score_router_int8(q_dev, sub_i8, sub_sc, chunk_n=8192)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms_int8_exact = (time.perf_counter() - t_i0) * 1000.0 / max(1, Q)
        top_int8_exact = torch.topk(sc_i8_exact, k=tk, dim=-1).indices.cpu().tolist()

        # Native BM25 + 2-Stage Cascades (per query timed honestly)
        top_bm25: list[list[int]] = []
        top_cas_i8: list[list[int]] = []
        top_cas_rrf: list[list[int]] = []
        bm_lats, cas_i8_lats, cas_rrf_lats = [], [], []

        for qi in range(Q):
            if self.bm25_tlb is not None:
                arr_bm, b_ms = self.bm25_tlb.score_query_ids(q_tok_lists[qi])
                bm_lats.append(b_ms)
                part = np.argpartition(arr_bm, -tk)[-tk:]
                top_bm25.append(part[np.argsort(-arr_bm[part])].tolist())

            ids_c1, t_c1 = self.search_cascade(q_vecs[qi : qi + 1], k_coarse=kc, top_k=tk, use_rrf=False)
            top_cas_i8.append(ids_c1)
            cas_i8_lats.append(t_c1["total_ms"])

            if self.bm25_tlb is not None:
                ids_cr, t_cr = self.search_cascade(
                    q_vecs[qi : qi + 1], q_tok_ids=q_tok_lists[qi], k_coarse=kc, top_k=tk, use_rrf=True,
                )
                top_cas_rrf.append(ids_cr)
                cas_rrf_lats.append(t_cr["total_ms"])

        def _score_ranks(ranked: list[list[int]], lat_ms: float) -> dict:
            r1 = r4 = r5 = r16 = 0
            mrr = 0.0
            for gts, row in zip(gt_lists, ranked):
                fr = None
                for r0, did in enumerate(row[:16]):
                    if did in gts:
                        fr = r0 + 1
                        break
                if fr is not None:
                    r16 += 1
                    mrr += 1.0 / float(fr)
                    if fr <= 5:
                        r5 += 1
                    if fr <= 4:
                        r4 += 1
                    if fr == 1:
                        r1 += 1
            n = float(max(1, len(gt_lists)))
            return {
                "n": len(gt_lists),
                "r1_pct": round(100.0 * r1 / n, 2),
                "r4_pct": round(100.0 * r4 / n, 2),
                "r5_pct": round(100.0 * r5 / n, 2),
                "r16_pct": round(100.0 * r16 / n, 2),
                "mrr16": round(mrr / n, 4),
                "median_ms": round(lat_ms, 3),
            }

        modes = {
            "v3_1bit_vram": _score_ranks(top_1bit, ms_1bit),
            "v3_cascade_1bit_to_int8": _score_ranks(top_cas_i8, float(statistics.median(cas_i8_lats)) if cas_i8_lats else 0.0),
            "v3_int8_exact": _score_ranks(top_int8_exact, ms_int8_exact),
        }
        if self.bm25_tlb is not None:
            modes["native_bm25"] = _score_ranks(top_bm25, float(statistics.median(bm_lats)) if bm_lats else 0.0)
            modes["v3_cascade_hybrid_rrf"] = _score_ranks(top_cas_rrf, float(statistics.median(cas_rrf_lats)) if cas_rrf_lats else 0.0)

        return {
            "n_blocks": self.N,
            "n_queries": Q,
            "vram_1bit_mib": self.vram_mib(),
            "ram_int8_mib": self.ram_mib(),
            "modes": modes,
            "top4_cascade_hybrid_rrf": [row[:4] for row in top_cas_rrf] if top_cas_rrf else [row[:4] for row in top_cas_i8],
            "top4_cascade_1bit_to_int8": [row[:4] for row in top_cas_i8],
        }


class DynamicKVRepoOverlay:
    """LSM-Tree Dynamic KV Repository Overlay over a frozen base `(TwoStageCascadeRouter, FlatNVMeKVShardStore)`.

    Supports O(1) tombstone masking, O(delta) live KV block appends, hot `.kvrepo` cartridge
    mount/unmount, and unified Stage-B INT8 + IDF-gated BM25 RRF reranking with zero IVF rebuild
    and zero re-prefill.
    """

    def __init__(
        self,
        base_cascade: TwoStageCascadeRouter,
        store: FlatNVMeKVShardStore,
        next_block_id: int,
    ):
        self.base = base_cascade
        self.store = store
        self.next_bid = int(next_block_id)
        self.tombstones: set[int] = set()
        self.cartridges: dict[str, dict] = {}

    def tombstone(self, block_ids: list[int]) -> float:
        t0 = time.perf_counter()
        for bid in block_ids:
            self.tombstones.add(int(bid))
        return round((time.perf_counter() - t0) * 1000.0, 4)

    def untombstone(self, block_ids: list[int]) -> float:
        t0 = time.perf_counter()
        for bid in block_ids:
            self.tombstones.discard(int(bid))
        return round((time.perf_counter() - t0) * 1000.0, 4)

    @torch.no_grad()
    def append_blocks(
        self,
        name: str,
        kv_global_pre: dict[int, tuple[torch.Tensor, torch.Tensor]],
        d_vecs: torch.Tensor,
        valid_lens: list[int],
        tok_lists: list[list[int]],
        start_indices: list[int] | None = None,
    ) -> tuple[list[int], float]:
        t0 = time.perf_counter()
        B = len(valid_lens)
        assert d_vecs.shape[0] == B and len(tok_lists) == B
        new_bids = list(range(self.next_bid, self.next_bid + B))
        self.next_bid += B

        self.store.archive_batch(new_bids, kv_global_pre, valid_lens, start_indices=start_indices)
        bi8, bsc = S2.quantize_router_int8(d_vecs)
        bi8_cpu = bi8.cpu()
        bsc_cpu = bsc.cpu()
        tok_sets = [set(int(x) for x in tl) for tl in tok_lists]

        prev = self.cartridges.get(name)
        if prev is None:
            self.cartridges[name] = {
                "bids": new_bids,
                "d_i8": bi8_cpu,
                "d_sc": bsc_cpu,
                "tok_sets": tok_sets,
                "tok_lists": [list(tl) for tl in tok_lists],
                "is_external": False,
            }
        else:
            prev["bids"].extend(new_bids)
            prev["d_i8"] = torch.cat([prev["d_i8"], bi8_cpu], dim=0)
            prev["d_sc"] = torch.cat([prev["d_sc"], bsc_cpu], dim=0)
            prev["tok_sets"].extend(tok_sets)
            prev["tok_lists"].extend(list(tl) for tl in tok_lists)
        return new_bids, round((time.perf_counter() - t0) * 1000.0, 3)

    @staticmethod
    @torch.no_grad()
    def save_standalone_cartridge(
        cart_dir: str | Path,
        codecs: dict[int, TQ.TurboQuantCodec],
        kv_global_pre: dict[int, tuple[torch.Tensor, torch.Tensor]],
        d_vecs: torch.Tensor,
        valid_lens: list[int],
        tok_lists: list[list[int]],
        base_bid: int,
        start_indices: list[int] | None = None,
    ) -> list[int]:
        cpath = Path(cart_dir)
        shutil.rmtree(cpath, ignore_errors=True)
        B = len(valid_lens)
        bids = list(range(int(base_bid), int(base_bid) + B))
        st = FlatNVMeKVShardStore(cpath, codecs, shard_max_bytes=1 << 30, k_archive_bits=3)
        st.archive_batch(bids, kv_global_pre, valid_lens, start_indices=start_indices)
        st.save_manifest(cpath / "manifest.json")
        st.close()
        bi8, bsc = S2.quantize_router_int8(d_vecs)
        np.save(cpath / "d_i8.npy", bi8.cpu().numpy())
        np.save(cpath / "d_sc.npy", bsc.cpu().numpy())
        meta = {"bids": bids, "tok_lists": [list(map(int, tl)) for tl in tok_lists]}
        (cpath / "cartridge_meta.json").write_text(json.dumps(meta))
        return bids

    def mount_cartridge(self, name: str, cart_dir: str | Path) -> tuple[list[int], float]:
        t0 = time.perf_counter()
        cpath = Path(cart_dir)
        mounted_bids = self.store.mount_cartridge_dir(cpath)
        meta = json.loads((cpath / "cartridge_meta.json").read_text())
        bids = [int(x) for x in meta["bids"]]
        assert set(bids) == set(mounted_bids), "Cartridge manifest vs meta bid mismatch"
        bi8_cpu = torch.from_numpy(np.load(cpath / "d_i8.npy"))
        bsc_cpu = torch.from_numpy(np.load(cpath / "d_sc.npy"))
        tok_lists = [list(map(int, tl)) for tl in meta["tok_lists"]]
        tok_sets = [set(tl) for tl in tok_lists]
        self.cartridges[name] = {
            "bids": bids,
            "d_i8": bi8_cpu,
            "d_sc": bsc_cpu,
            "tok_sets": tok_sets,
            "tok_lists": tok_lists,
            "is_external": True,
        }
        if bids:
            self.next_bid = max(self.next_bid, max(bids) + 1)
        return bids, round((time.perf_counter() - t0) * 1000.0, 3)

    def unmount_cartridge(self, name: str) -> tuple[int, float]:
        t0 = time.perf_counter()
        cart = self.cartridges.pop(name, None)
        if cart is None:
            return 0, 0.0
        n_removed = self.store.unmount_block_ids(cart["bids"])
        for bid in cart["bids"]:
            self.tombstones.discard(int(bid))
        return n_removed, round((time.perf_counter() - t0) * 1000.0, 3)

    @torch.no_grad()
    def search(
        self,
        q_vecs_1q: torch.Tensor,
        q_tok_ids: list[int] | None = None,
        k_coarse: int = 512,
        top_k: int = 16,
        use_rrf: bool = True,
    ) -> tuple[list[int], dict]:
        if not self.tombstones and not self.cartridges:
            return self.base.search_cascade(
                q_vecs_1q, q_tok_ids=q_tok_ids, k_coarse=k_coarse, top_k=top_k, use_rrf=use_rrf,
            )

        q1 = q_vecs_1q.unsqueeze(0) if q_vecs_1q.ndim == 2 else q_vecs_1q[:1]
        kc = min(int(k_coarse), self.base.N)
        kc_ext = min(self.base.N, kc + len(self.tombstones) + 32)
        tk = int(top_k)

        if self.base.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if self.base.ivf_index is not None:
            raw_coarse, stage1_ms = self.base.ivf_index.search(
                q1[0].to(self.base.device), self.base.rot_emb, n_probe=self.base.n_probe, top_k=kc_ext,
            )
        else:
            sc_1bit = S2.score_router_1bit(q1, self.base.d_u8, self.base.rot_emb, chunk_n=16384)[0]
            raw_coarse = torch.topk(sc_1bit, k=kc_ext).indices.cpu().tolist()
            if self.base.device.type == "cuda":
                torch.cuda.synchronize()
            stage1_ms = (time.perf_counter() - t0) * 1000.0

        top_coarse = [int(b) for b in raw_coarse if int(b) not in self.tombstones][:kc]

        t1 = time.perf_counter()
        bm_top: list[int] = []
        bm_sc_np = None
        q_sig_idf = 0.0
        min_bm = 1e-6
        q_bm_tokens: list[tuple[int, float]] = []

        ov_vocab: set[int] = set()
        for cart in self.cartridges.values():
            for i, b in enumerate(cart["bids"]):
                if int(b) not in self.tombstones:
                    ov_vocab.update(cart["tok_sets"][i])

        tlb = self.base.bm25_tlb
        if use_rrf and tlb is not None and q_tok_ids is not None:
            q_uniq = [int(t) for t in set(q_tok_ids) if 0 <= int(t) < tlb.vocab_size]
            matchable_idfs: list[float] = []
            for t in q_uniq:
                idf_v = float(tlb.idf[t])
                in_tlb = bool(tlb.offsets[t + 1] > tlb.offsets[t])
                if (in_tlb or (t in ov_vocab)) and idf_v > 0.0:
                    q_bm_tokens.append((t, idf_v))
                    matchable_idfs.append(idf_v)
            if matchable_idfs:
                matchable_idfs.sort(reverse=True)
                q_sig_idf = float(sum(matchable_idfs[: min(4, len(matchable_idfs))]))

            min_bm = max(1e-6, 0.18 * q_sig_idf) if q_sig_idf > 0.0 else 1e-6
            bm_sc_np, _ = tlb.score_query_ids(q_tok_ids)
            pos_bm = np.flatnonzero(bm_sc_np >= min_bm)
            if pos_bm.size > 0:
                if pos_bm.size > kc + len(self.tombstones):
                    part_sub = np.argpartition(bm_sc_np[pos_bm], -(kc + len(self.tombstones)))[-(kc + len(self.tombstones)):]
                    top_pos = pos_bm[part_sub]
                    sorted_bm = top_pos[np.argsort(-bm_sc_np[top_pos])].tolist()
                else:
                    sorted_bm = pos_bm[np.argsort(-bm_sc_np[pos_bm])].tolist()
                bm_top = [int(b) for b in sorted_bm if int(b) not in self.tombstones][:kc]

        base_cands = list(top_coarse)
        if bm_top:
            seen_b = set(base_cands)
            for b in bm_top:
                if b not in seen_b:
                    seen_b.add(b)
                    base_cands.append(b)

        ov_bids: list[int] = []
        ov_i8_parts: list[torch.Tensor] = []
        ov_sc_parts: list[torch.Tensor] = []
        ov_bm_vals: list[float] = []
        for cart in self.cartridges.values():
            keep_idx = [i for i, b in enumerate(cart["bids"]) if int(b) not in self.tombstones]
            if not keep_idx:
                continue
            kt = torch.tensor(keep_idx, dtype=torch.long)
            ov_i8_parts.append(cart["d_i8"][kt])
            ov_sc_parts.append(cart["d_sc"][kt])
            tsets = cart["tok_sets"]
            for i in keep_idx:
                ov_bids.append(int(cart["bids"][i]))
                if q_bm_tokens:
                    tset = tsets[i]
                    ov_bm_vals.append(float(sum(idf_v for tid, idf_v in q_bm_tokens if tid in tset)))
                else:
                    ov_bm_vals.append(0.0)

        i8_chunks: list[torch.Tensor] = []
        sc_chunks: list[torch.Tensor] = []
        if base_cands:
            cand_t = torch.tensor(base_cands, dtype=torch.long, device=torch.device("cpu"))
            i8_chunks.append(self.base.d_i8_cpu[cand_t])
            sc_chunks.append(self.base.d_sc_cpu[cand_t])
        if ov_i8_parts:
            i8_chunks.extend(ov_i8_parts)
            sc_chunks.extend(ov_sc_parts)

        cands = base_cands + ov_bids
        if not cands:
            return [], {"stage1_1bit_ms": round(stage1_ms, 3), "stage2_rerank_ms": 0.0, "total_ms": round(stage1_ms, 3)}

        all_i8 = torch.cat(i8_chunks, dim=0).to(self.base.device)
        all_sc = torch.cat(sc_chunks, dim=0).to(self.base.device)
        sc_i8_sub = S2.score_router_int8(q1.to(self.base.device), all_i8, all_sc, chunk_n=len(cands))[0]

        has_any_bm = bool(bm_top) or any(v >= min_bm for v in ov_bm_vals)
        if use_rrf and tlb is not None and has_any_bm:
            bm_list = (
                bm_sc_np[np.asarray(base_cands, dtype=np.int64)].tolist()
                if (bm_sc_np is not None and base_cands)
                else [0.0] * len(base_cands)
            ) + ov_bm_vals
            sc_bm_sub = torch.tensor(bm_list, dtype=torch.float32, device=self.base.device)
            final_sc = _rrf_fuse_dense_and_bm25(sc_i8_sub, sc_bm_sub, q_sig_idf, min_bm)
        else:
            final_sc = sc_i8_sub

        pick_idx = torch.topk(final_sc, k=min(tk, len(cands))).indices.cpu().tolist()
        out_ids = [int(cands[i]) for i in pick_idx]
        if self.base.device.type == "cuda":
            torch.cuda.synchronize()
        stage2_ms = (time.perf_counter() - t1) * 1000.0
        return out_ids, {
            "stage1_1bit_ms": round(stage1_ms, 3),
            "stage2_rerank_ms": round(stage2_ms, 3),
            "total_ms": round(stage1_ms + stage2_ms, 3),
        }
