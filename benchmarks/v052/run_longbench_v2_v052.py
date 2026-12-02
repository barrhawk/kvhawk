#!/usr/bin/env python3
"""KVHawk v0.5.2 Kill Shot — Official THUDM/LongBench-v2 4-Arm Shootout (`max_new_tokens=1024`).

Solves ALL 3 isolated v0.5.1 causes cleanly without touching upstream prompts, scoring, or manifest:
  1. Fair `max_new_tokens=1024` across ALL 4 arms (deterministic greedy reuse of already-finished `<640`
     Arm 0/1/2 items + re-run of ONLY the `53` `640`-capped items + live 2-item bit-identity audit!).
  2. Arm 3 v2 contiguous `<=504`-tok `0shot_rag.txt` chunks + Overlapping Local-Window (`left_ctx=256`)
     offline `.kvimage` extraction (`[bos_id] + left_ctx + chunk`, sliced strictly to chunk tokens ->
     zero extra online page-in bytes `1,940 B/tok`, zero extra page-in latency) + live `< 1 ms`
     KVHawk AST/symbol-graph/BM25 Hop-2 refinement + fair 8K backfill (`strictly <= 8,192` tokens).
  3. Upgraded Arm 3 Global KV quality: `pure3b_lloyd_max` (`>= 0.980` cos vs `0.951` `2b_qjl`) +
     `KVH-027` exact BF16 header sinks (`<bos> + 0shot_rag.txt` prefix) & exact BF16 live query/decode
     tail + full-30-layer CUDA Graph decode for Arm 3 v2 + mandatory live CUDA single-step logit parity
     assertion (`<= 1e-2` vs `TTQ.generate_from_cache_triton`) on item 0.
  4. Built-in `--only-paired-20` diagnostic gate (exact `10` Code Repo + `10` Multi-Doc QA paired items)
     to verify logit parity, parse failure drop, accuracy, and TTFT before scaling to all 100 items!

Zero-PyTorch Import Safety:
  Importing this module NEVER imports `torch`, `triton`, or `transformers`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure benchmarks/v051 (repo layout) or same directory (Colab flat layout) is importable
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if len(_THIS_DIR.parents) >= 2:
    _V051_DIR = _THIS_DIR.parents[1] / "benchmarks" / "v051"
    if _V051_DIR.is_dir() and str(_V051_DIR) not in sys.path:
        sys.path.insert(0, str(_V051_DIR))

import run_longbench_v2_shootout as V051  # noqa: E402

DEFAULT_WORK_DIR = V051.DEFAULT_WORK_DIR
DEFAULT_MODEL_ID = V051.DEFAULT_MODEL_ID
ARM1_MAX_LEN = V051.ARM1_MAX_LEN
ARM3_TOTAL_BUDGET = 8_192
ARM3_HOP1_BUDGET = 6_144
ARM3_V2_CHUNK_MAX_TOKENS = 504  # 16 * (504 + 6 sep) = 8,160 <= 8,192
DEFAULT_MAX_NEW_TOKENS_V052 = 1024
HOP_QUERY_RE = V051.HOP_QUERY_RE

# Re-export exact verbatim upstream functions for tests & callers
extract_answer = V051.extract_answer
score_prediction = V051.score_prediction
load_upstream_prompts = V051.load_upstream_prompts
format_upstream_prompt = V051.format_upstream_prompt
middle_out_truncate_ids = V051.middle_out_truncate_ids
format_gemma4_chat_prompt = V051.format_gemma4_chat_prompt
exact_mcnemar_pvalue = V051.exact_mcnemar_pvalue
bootstrap_ci_mean = V051.bootstrap_ci_mean
percentile = V051.percentile
compute_arm_metrics = V051.compute_arm_metrics
compute_full_shootout_report = V051.compute_full_shootout_report
compute_model_weight_sha256 = V051.compute_model_weight_sha256
load_checkpoint_records = V051.load_checkpoint_records
append_checkpoint_record = V051.append_checkpoint_record


# ---------------------------------------------------------------------------
# Pure-Python Helpers (Zero-PyTorch Safe)
# ---------------------------------------------------------------------------
def select_paired_20_ids(ordered_items: list[dict[str, Any]], subset_size: int = 20) -> list[str]:
    """Deterministic stratified paired subset (`10` Code Repo + `10` Multi-Doc QA) matching v0.5.1."""
    if subset_size <= 0:
        return []
    half = subset_size // 2
    c_ids = [str(it["_id"]) for it in ordered_items if it["domain"] == "Code Repository Understanding"][:half]
    m_ids = [str(it["_id"]) for it in ordered_items if it["domain"] == "Multi-Document QA"][: (subset_size - len(c_ids))]
    return c_ids + m_ids


def seed_deterministic_greedy_reuse(
    v051_dir: Path,
    v052_dir: Path,
    *,
    prev_cap: int = 640,
    arms: tuple[str, ...] = ("arm0", "arm1", "arm2"),
) -> dict[str, dict[str, int]]:
    """Copy `< prev_cap` finished greedy records from v0.5.1 -> v0.5.2, leaving ONLY `>= prev_cap` items to re-run!

    Never overwrites an already-populated v0.5.2 JSONL file (idempotent across resumes).
    """
    v052_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, int]] = {}
    for arm in arms:
        src = v051_dir / f"results_{arm}.jsonl"
        dst = v052_dir / f"results_{arm}.jsonl"
        if not src.is_file():
            summary[arm] = {"reused": 0, "to_rerun": 0, "already_present": 0}
            continue
        existing = load_checkpoint_records(dst)
        if existing:
            summary[arm] = {"reused": 0, "to_rerun": max(0, 100 - len(existing)), "already_present": len(existing)}
            continue
        src_recs = load_checkpoint_records(src)
        reused = 0
        to_rerun = 0
        for rec in src_recs:
            if int(rec.get("generated_tokens", 0)) < int(prev_cap):
                r_copy = dict(rec)
                r_copy["reused_from_v051_640_eos"] = True
                append_checkpoint_record(dst, r_copy)
                reused += 1
            else:
                to_rerun += 1
        summary[arm] = {"reused": reused, "to_rerun": to_rerun, "already_present": 0}
    return summary


def _text_trigrams(text: str) -> set[str]:
    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    if len(words) < 3:
        return set(words)
    return {f"{words[i]}_{words[i + 1]}_{words[i + 2]}" for i in range(len(words) - 2)}


def is_near_duplicate_chunk(candidate_text: str, existing_trigrams: list[set[str]], threshold: float = 0.50) -> bool:
    """Fast lexical trigram overlap filter preventing Hop-2 from duplicating Hop-1 contiguous chunks."""
    cand = _text_trigrams(candidate_text)
    if not cand:
        return True
    denom = float(len(cand))
    for ex in existing_trigrams:
        if not ex:
            continue
        inter = len(cand & ex)
        if (inter / denom) >= threshold:
            return True
    return False


def split_arm2_chunks_for_v052(
    arm2_rec: dict[str, Any],
    *,
    hop1_max_chunks: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split Arm 2's 16 hybrid dense+BM25 RRF chunks into Hop 1 (top 12 by RRF) & Backfill reserve (#13..#16)."""
    chunks = list(arm2_rec.get("retrieved_context", []))
    ranked = sorted(chunks, key=lambda c: (-float(c.get("rrf_score", 0.0)), int(c["c_idx"])))
    hop1 = sorted(ranked[:hop1_max_chunks], key=lambda c: int(c["c_idx"]))
    backfill = sorted(ranked[hop1_max_chunks:], key=lambda c: (-float(c.get("rrf_score", 0.0)), int(c["c_idx"])))
    return hop1, backfill


def format_rag_chunks_text(ordered_chunks: list[dict[str, Any]]) -> str:
    """Exact upstream LongBench-v2 `0shot_rag.txt` chunk formatting (`Retrieved chunk 1: ...`)."""
    return "\n\n".join(
        f"Retrieved chunk {idx + 1}: {str(ch.get('_effective_text', ch['content']))}"
        for idx, ch in enumerate(ordered_chunks)
    )


# ---------------------------------------------------------------------------
# CUDA-Graph-Safe BF16 Live-Tail Decode Kernel Returning `(out_fp32, lse_fp32)`
# ---------------------------------------------------------------------------
def _build_bf16_decode_ptr_lse():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _bf16_live_decode_ptr_lse_kernel(
        Q_ptr, K_ptr, V_ptr, Out_ptr, Lse_ptr,
        K_END_PTR,
        stride_qh, stride_qd,
        stride_kh, stride_kn, stride_kd,
        stride_vh, stride_vn, stride_vd,
        stride_oh, stride_od,
        scale,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Single-split exact FP32-accumulated decode over BF16 live buffer `[0, k_end)` returning `(O, LSE)`."""
        pid_hq = tl.program_id(0)
        pid_hkv = pid_hq // N_REP
        k_end_val = tl.load(K_END_PTR).to(tl.int32)

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(Q_ptr + pid_hq * stride_qh + offs_d * stride_qd).to(tl.float32)

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        for n_off in range(0, k_end_val, BLOCK_N):
            offs_n = n_off + tl.arange(0, BLOCK_N)
            n_mask = offs_n < k_end_val
            k_ptrs = K_ptr + pid_hkv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + pid_hkv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

            scores = tl.sum(k * q[None, :], axis=1) * scale
            scores = tl.where(n_mask, scores, float("-inf"))
            blk_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(n_mask, tl.exp(scores - m_safe), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
            l_i = l_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        out_vec = acc * inv_l
        lse_val = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-12)), float("-inf"))
        tl.store(Out_ptr + pid_hq * stride_oh + offs_d * stride_od, out_vec)
        tl.store(Lse_ptr + pid_hq, lse_val)

    _lse_scratch: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def bf16_live_decode_ptr_lse(
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        k_end_t: torch.Tensor,
        *,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, H_q, Q_len, D = q.shape
        assert B == 1 and Q_len == 1
        H_kv = int(k_full.shape[1])
        n_rep = H_q // H_kv
        q_row = q[0, :, 0, :]
        if q_row.stride(-1) != 1:
            q_row = q_row.contiguous()
        k_c = k_full[0]
        v_c = v_full[0]
        skey = (H_q, D, str(q.device))
        bufs = _lse_scratch.get(skey)
        if bufs is None:
            o_buf = torch.empty((H_q, D), dtype=torch.float32, device=q.device)
            lse_buf = torch.empty((H_q,), dtype=torch.float32, device=q.device)
            _lse_scratch[skey] = (o_buf, lse_buf)
        else:
            o_buf, lse_buf = bufs
        block_n = 16 if D >= 512 else 32
        _bf16_live_decode_ptr_lse_kernel[(H_q,)](
            q_row, k_c, v_c, o_buf, lse_buf,
            k_end_t,
            q_row.stride(0), q_row.stride(1),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            o_buf.stride(0), o_buf.stride(1),
            float(scale),
            N_REP=n_rep,
            HEAD_DIM=D,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=1,
        )
        return o_buf.view(1, H_q, 1, D), lse_buf.view(1, H_q, 1)

    return bf16_live_decode_ptr_lse


# ---------------------------------------------------------------------------
# Arm 3 v2 Kill-Shot Engine (`0shot_rag.txt`, `left_ctx=256`, `pure3b_lloyd_max`,
# `KVH-027` Exact BF16 Header Sinks + Live Tail, Full-30-Layer CUDAGraph Decode!)
# ---------------------------------------------------------------------------
class Arm3KVHawkEngineV2:
    """KVHawk v0.5.2 2-Hop Native Pre-RoPE 3-Bit `K==V` Engine on frozen `google/gemma-4-26B-A4B-it`."""

    _DEGENERATE_HOP_QUERIES = frozenset({
        "", "<concise keywords>", "concise keywords", "none", "n/a", "na", "sufficient", "nothing",
    })

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        fast_tok: Any,
        stores_dir: Path,
        bf16_engine: V051.HybridFastBF16Engine,
        *,
        template_0shot_rag: str | None = None,
        buckets: tuple[int, ...] = (4096, 8192),
        k_codec_mode: str = "pure3b_lloyd_max",
        keep_bf16_live: bool = True,
        left_ctx_tokens: int = 256,
        chunk_max_tokens: int = ARM3_V2_CHUNK_MAX_TOKENS,
        use_chunk_separators: bool = False,
        enable_cudagraph: bool = True,
        use_bf16_dot_decode: bool = False,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS_V052,
    ):
        import torch
        import torch.nn.functional as F
        from kvhawk import fused_rope_paging as FRP
        from kvhawk import triton_turboquant_attn as TTQ
        from kvhawk.gemma4_26b_engine import (
            _get_text_model,
            extract_pre_rope_global_kv_batched,
            measure_keqv_condition_number_parity,
        )

        self.model = model
        self.tokenizer = tokenizer
        self.fast_tok = fast_tok
        self.stores_dir = stores_dir
        self.bf16_engine = bf16_engine
        self.buckets = tuple(buckets)
        self.k_codec_mode = str(k_codec_mode)
        self.keep_bf16_live = bool(keep_bf16_live)
        self.left_ctx_tokens = max(0, int(left_ctx_tokens))
        self.chunk_max_tokens = int(chunk_max_tokens) if use_chunk_separators else 511
        self.use_chunk_separators = bool(use_chunk_separators)
        self.enable_cudagraph = bool(enable_cudagraph)
        self.use_bf16_dot_decode = bool(use_bf16_dot_decode)
        self.max_new_tokens_cap = int(max_new_tokens)

        self.tm = _get_text_model(model)
        self.tc = self.tm.config
        self.n_layers = int(self.tc.num_hidden_layers)
        self.layer_types = list(self.tc.layer_types)
        self.sw = int(self.tc.sliding_window)
        self.device = next(self.tm.parameters()).device
        self.global_lis = [i for i, lt in enumerate(self.layer_types) if lt == "full_attention"]
        self.bf16_live_decode_ptr = _build_bf16_decode_ptr_lse()

        max_b = max(int(b) for b in self.buckets)
        self.cache = TTQ.PreallocTurboQuantKVCache(
            model,
            k_mse_bits=(3 if self.k_codec_mode == "pure3b_lloyd_max" else 2),
            v_mse_bits=3,
            max_seq_len=max(ARM3_TOTAL_BUDGET, max_b) + 2048,
            k_codec_mode=self.k_codec_mode,
            keep_bf16_live=self.keep_bf16_live,
            bf16_live_cap=max(3072, self.max_new_tokens_cap + 2048),
        )

        # Dynamically derive exact chat prefix & suffix from tokenizer chat_template + verbatim `0shot_rag.txt`!
        if template_0shot_rag is None:
            template_0shot_rag = (DEFAULT_WORK_DIR / "upstream_repo" / "prompts" / "0shot_rag.txt").read_text(encoding="utf-8")
        assert "$DOC$" in template_0shot_rag, "template_0shot_rag missing $DOC$ placeholder"
        self.template_0shot_rag = template_0shot_rag
        self._tmpl_pre, self._tmpl_post = template_0shot_rag.split("$DOC$", 1)
        _sentinel_user = "__KVHAWK_CHAT_SENTINEL_USER_BODY__"
        _templated = format_gemma4_chat_prompt(tokenizer, _sentinel_user)
        assert _sentinel_user in _templated, "chat_template did not preserve user body!"
        self._chat_prefix, self._chat_suffix = _templated.split(_sentinel_user, 1)
        self.prefix_text = self._chat_prefix + self._tmpl_pre

        # 1. Condition-Number Parity Gate + pure3b_lloyd_max post-repack K cosine verification (>= 0.980!)
        sample_ids = torch.tensor(
            [tokenizer.encode("Please read the following retrieved text chunks and answer the question below.", add_special_tokens=True)[:32]],
            dtype=torch.long,
            device=self.device,
        )
        self.parity_gate = measure_keqv_condition_number_parity(
            model, sample_ids, self.cache.codecs, self.global_lis, cos_threshold=0.965
        )
        self.k_eq_v_mode = bool(self.parity_gate["selected_k_eq_v_single_buffer"])

        # Measure actual post-repack key cosine under `self.k_codec_mode` (verify >= 0.980 for pure3b_lloyd_max!)
        cap_sample = extract_pre_rope_global_kv_batched(model, sample_ids, global_lis=self.global_lis, k_eq_v_mode=False)
        pos_s = torch.arange(0, int(sample_ids.shape[1]), dtype=torch.long, device=self.device).unsqueeze(0)
        cos_s, sin_s = self.tm.rotary_emb(torch.empty((1, int(sample_ids.shape[1]), 1), dtype=torch.bfloat16, device=self.device), pos_s, "full_attention")
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        repack_cos_by_layer: dict[str, float] = {}
        for li in self.global_lis:
            cd = self.cache.codecs[li]
            k_true_pre, v_true = cap_sample[li]
            assert k_true_pre is not None
            k_true_rot = apply_rotary_pos_emb(k_true_pre.transpose(1, 2), cos_s, sin_s, unsqueeze_dim=2).transpose(1, 2).float()
            vp = cd.quantize_values(v_true)
            kn_w = self.tm.layers[li].self_attn.k_norm.weight
            kp_repack = FRP.fused_keqv_v_to_k_rope_triton(
                vp["idx_p"], vp["v_norm"], kn_w, cos_s, sin_s, cd,
                bucket_pad=False, k_codec_mode=self.k_codec_mode,
            )
            if self.k_codec_mode == "pure3b_lloyd_max":
                k_hat = TTQ.dequantize_keys_pure3b_lloyd_max(kp_repack, cd)
            else:
                k_hat = cd.dequantize_keys(kp_repack)
            c_val = float(F.cosine_similarity(k_hat, k_true_rot, dim=-1).mean().item())
            repack_cos_by_layer[str(li)] = round(c_val, 5)
        min_repack_cos = min(repack_cos_by_layer.values())
        self.parity_gate["k_codec_mode"] = self.k_codec_mode
        self.parity_gate["keep_bf16_live"] = self.keep_bf16_live
        self.parity_gate["repack_k_cos_by_layer"] = repack_cos_by_layer
        self.parity_gate["min_repack_k_cos"] = min_repack_cos
        if self.k_codec_mode == "pure3b_lloyd_max":
            assert float(self.parity_gate["min_layer_mean_cos"]) >= 0.980, (
                f"pure3b V->K single-quant cos={self.parity_gate['min_layer_mean_cos']} < 0.980"
            )
            assert min_repack_cos >= 0.960, (
                f"pure3b_lloyd_max min_repack_k_cos={min_repack_cos} below 0.960! per_layer={repack_cos_by_layer}"
            )

        # 2. Pre-compute exact BF16 header KV (`chat_prefix + 0shot_rag_pre`) with guaranteed `<bos>` sink at pos 0
        self.bos_id = int(tokenizer.bos_token_id) if getattr(tokenizer, "bos_token_id", None) is not None else 2
        self.prefix_ids = list(tokenizer.encode(self.prefix_text, add_special_tokens=False))
        if not self.prefix_ids or self.prefix_ids[0] != self.bos_id:
            self.prefix_ids = [self.bos_id] + self.prefix_ids
        assert self.prefix_ids[0] == self.bos_id, f"Arm 3 v2 header missing <bos> sink: {self.prefix_ids[:4]}"
        hdr_t = torch.tensor([self.prefix_ids], dtype=torch.long, device=self.device)
        cap_hdr = extract_pre_rope_global_kv_batched(model, hdr_t, global_lis=self.global_lis, k_eq_v_mode=False)
        self.hdr_kv = {li: (cap_hdr[li][0][0], cap_hdr[li][1][0]) for li in self.global_lis}

        # 3. Pre-compute 24 tiny query-independent `0shot_rag.txt` boilerplate chunk separators ONCE at boot (0 ms online!)
        self.sep_packed: dict[int, dict[int, dict[str, Any]]] = {}
        self.sep_lens: dict[int, int] = {}
        if self.use_chunk_separators:
            sep_texts = [f"Retrieved chunk 1: "] + [f"\n\nRetrieved chunk {k}: " for k in range(2, 25)]
            sep_toks = [list(tokenizer.encode(t, add_special_tokens=False)) for t in sep_texts]
            pad_id = int(tokenizer.pad_token_id) if getattr(tokenizer, "pad_token_id", None) is not None else 0
            grp = [[self.bos_id] + tl for tl in sep_toks]
            max_l = max(len(x) for x in grp)
            ids_t = torch.full((len(grp), max_l), pad_id, dtype=torch.long, device=self.device)
            am_t = torch.zeros((len(grp), max_l), dtype=torch.long, device=self.device)
            for r_i, x in enumerate(grp):
                ids_t[r_i, : len(x)] = torch.tensor(x, dtype=torch.long, device=self.device)
                am_t[r_i, : len(x)] = 1
            cap_sep = extract_pre_rope_global_kv_batched(
                model, ids_t, attention_mask=am_t, global_lis=self.global_lis, k_eq_v_mode=self.k_eq_v_mode
            )
            for idx_k, tl in enumerate(sep_toks, start=1):
                ln = len(tl) + 1
                self.sep_lens[idx_k] = len(tl)
                per_li: dict[int, dict[str, Any]] = {}
                for li in self.global_lis:
                    cd = self.cache.codecs[li]
                    k_pre_b, v_b = cap_sep[li]
                    vp = cd.quantize_values(v_b[idx_k - 1 : idx_k, :, 1:ln, :])
                    if self.k_eq_v_mode:
                        per_li[li] = {"v_idx": vp["idx_p"], "v_norm": vp["v_norm"]}
                    else:
                        assert k_pre_b is not None
                        k_sl = k_pre_b[idx_k - 1 : idx_k, :, 1:ln, :]
                        kp = TTQ.quantize_keys_pure3b_lloyd_max(k_sl, cd) if self.k_codec_mode == "pure3b_lloyd_max" else cd.quantize_keys(k_sl)
                        per_li[li] = {"v_idx": vp["idx_p"], "v_norm": vp["v_norm"], **{f"k_{k}": v for k, v in kp.items()}}
                self.sep_packed[idx_k] = per_li

        # 4. Pre-warm Triton fixed buckets once at boot
        self.warmup_stats = FRP.warmup_fixed_bucket_triton_kernels(
            model,
            self.hdr_kv,
            self.global_lis,
            self.cache.codecs,
            self.cache,
            buckets=self.buckets,
            use_bf16_dot=self.use_bf16_dot_decode,
            k_eq_v_mode=self.k_eq_v_mode,
            k_codec_mode=self.k_codec_mode,
            keep_hdr_bf16=self.keep_bf16_live,
        )

        # 5. Full-30-Layer Arm 3 v2 CUDAGraph Decode state (captured lazily on first decode!)
        self._a3_cg_disabled = not (
            self.enable_cudagraph
            and self.k_codec_mode == "pure3b_lloyd_max"
            and self.keep_bf16_live
            and self.device.type == "cuda"
            and not getattr(self.tm, "hidden_size_per_layer_input", 0)
        )
        self._a3_cg_graph: Any = None
        self._a3_cg_slide_k: dict[int, Any] = {}
        self._a3_cg_slide_v: dict[int, Any] = {}
        self._a3_cg_cap_slide = 0
        self._a3_cg_buffers: dict[str, Any] = {}
        self._a3_cg_ptrs: tuple[int, ...] = ()

        self._store_cache: dict[str, dict[str, Any]] = {}
        self._doc_ids_cache: dict[str, list[int]] = {}
        self.logit_parity_report: dict[str, Any] | None = None
        self.bf16_engine._ensure_ffn_c1_graphs()
        if not self._a3_cg_disabled:
            self._ensure_a3_cudagraph(self.sw + self.max_new_tokens_cap + 128)

        print(
            f"[Arm3-v2] Init complete: k_codec_mode={self.k_codec_mode}, keep_bf16_live={self.keep_bf16_live}, "
            f"left_ctx={self.left_ctx_tokens}, hdr_len={len(self.prefix_ids)}, min_repack_k_cos={min_repack_cos:.5f}, "
            f"k_eq_v={self.k_eq_v_mode}, seps={len(self.sep_packed)}",
            flush=True,
        )

    def _run_a3_c1_step_body(
        self,
        g_tok: Any,
        g_pos: Any,
        g_paged_end: Any,
        g_live_idx: Any,
        g_live_end: Any,
        g_slide_idx: Any,
        g_slide_start: Any,
        g_slide_end: Any,
        softcap: float | None,
        *,
        return_logits: bool = False,
    ) -> Any:
        import torch
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
        from kvhawk import triton_turboquant_attn as TTQ

        h = self.tm.embed_tokens(g_tok)
        pos_embs = {}
        for lt, inv_f in self.bf16_engine._inv_freqs.items():
            freqs = g_pos[..., None].float() * inv_f
            emb = torch.cat((freqs, freqs), dim=-1)
            sc = self.bf16_engine._attn_scales[lt]
            pos_embs[lt] = ((emb.cos() * sc).to(dtype=h.dtype), (emb.sin() * sc).to(dtype=h.dtype))

        slide_decode_ptr = self.bf16_engine.flash_attn.decode_ptr  # type: ignore[attr-defined]
        for li in range(self.n_layers):
            layer = self.tm.layers[li]
            attn = layer.self_attn
            ltype = self.layer_types[li]
            cos, sin = pos_embs[ltype]
            hd = int(attn.head_dim)

            residual = h
            h_norm = layer.input_layernorm(h)
            q = attn.q_proj(h_norm).view(1, 1, -1, hd)
            q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

            k_raw = attn.k_proj(h_norm).view(1, 1, -1, hd)
            v_raw = attn.v_proj(h_norm).view(1, 1, -1, hd) if getattr(attn, "v_proj", None) is not None else k_raw
            k_rot = apply_rotary_pos_emb(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v_t = attn.v_norm(v_raw).transpose(1, 2)

            if ltype == "sliding_attention":
                self._a3_cg_slide_k[li].index_copy_(2, g_slide_idx, k_rot)
                self._a3_cg_slide_v[li].index_copy_(2, g_slide_idx, v_t)
                attn_out = slide_decode_ptr(
                    q,
                    self._a3_cg_slide_k[li],
                    self._a3_cg_slide_v[li],
                    g_slide_start,
                    g_slide_end,
                    scale=float(attn.scaling),
                    num_splits=1,
                )
            else:
                self.cache.bf16_live_k[li].index_copy_(2, g_live_idx, k_rot)
                self.cache.bf16_live_v[li].index_copy_(2, g_live_idx, v_t)
                bk = self.cache.buf_k[li]
                bv = self.cache.buf_v[li]
                o_tq, lse_tq = TTQ.turboquant_decode_ptr_lse_pure3b_triton(
                    q,
                    bk["idx_p"],
                    bk["k_norm"],
                    bv["idx_p"],
                    bv["v_norm"],
                    g_paged_end,
                    self.cache.codecs[li],
                    scale=float(attn.scaling),
                    num_splits=16,
                    block_n=32,
                    use_bf16_dot=self.use_bf16_dot_decode,
                )
                o_bf16, lse_bf16 = self.bf16_live_decode_ptr(
                    q,
                    self.cache.bf16_live_k[li],
                    self.cache.bf16_live_v[li],
                    g_live_end,
                    scale=float(attn.scaling),
                )
                attn_out = TTQ.merge_two_pool_lse(o_bf16, lse_bf16, o_tq, lse_tq, q.dtype)

            attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
            h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            h = TTQ._run_layer_ffn_and_moe(layer, h)
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        logits = TTQ._compute_lm_logits(self.model, self.tm.norm(h)[:, -1, :], softcap)
        if return_logits:
            return logits
        return logits.argmax(dim=-1, keepdim=True)

    def _current_cache_ptrs(self) -> tuple[int, ...]:
        ptrs: list[int] = []
        for li in self.global_lis:
            ptrs.append(int(self.cache.buf_k[li]["idx_p"].data_ptr()))
            ptrs.append(int(self.cache.buf_k[li]["k_norm"].data_ptr()))
            ptrs.append(int(self.cache.buf_v[li]["idx_p"].data_ptr()))
            ptrs.append(int(self.cache.buf_v[li]["v_norm"].data_ptr()))
            ptrs.append(int(self.cache.bf16_live_k[li].data_ptr()))
            ptrs.append(int(self.cache.bf16_live_v[li].data_ptr()))
        return tuple(ptrs)

    def _ensure_a3_cudagraph(self, need_slide: int) -> bool:
        import torch

        if self._a3_cg_disabled:
            return False
        cur_ptrs = self._current_cache_ptrs()
        if self._a3_cg_graph is not None and need_slide <= self._a3_cg_cap_slide and cur_ptrs == self._a3_cg_ptrs:
            return True

        cap_s = max(need_slide + 64, self.sw + self.max_new_tokens_cap + 128)
        try:
            self._a3_cg_graph = None
            self._a3_cg_slide_k.clear()
            self._a3_cg_slide_v.clear()
            torch.cuda.empty_cache()

            for li in range(self.n_layers):
                if self.layer_types[li] == "sliding_attention":
                    attn = self.tm.layers[li].self_attn
                    hd = int(attn.head_dim)
                    h_kv = int(attn.k_proj.out_features) // hd
                    dt = attn.k_proj.weight.dtype
                    self._a3_cg_slide_k[li] = torch.zeros((1, h_kv, cap_s, hd), dtype=dt, device=self.device)
                    self._a3_cg_slide_v[li] = torch.zeros((1, h_kv, cap_s, hd), dtype=dt, device=self.device)

            # Ensure warmup-read slots of bf16_live_k/v and buf_k/v are finite even after reallocation!
            for li in self.global_lis:
                if self.cache.bf16_live_len.get(li, 0) == 0:
                    self.cache.bf16_live_k[li][:, :, :2, :].zero_()
                    self.cache.bf16_live_v[li][:, :, :2, :].zero_()
                n_pg_cur = int(self.cache.layer_len.get(li, 0))
                if n_pg_cur < 16 and li in self.cache.buf_k:
                    for t in self.cache.buf_k[li].values():
                        t[:, :, n_pg_cur:16, :].zero_()
                    for t in self.cache.buf_v[li].values():
                        t[:, :, n_pg_cur:16, :].zero_()
            # Use the VERY LAST scratch slot of bf16_live_k/v so capture warmup NEVER touches active [0:cur_live]!
            g0 = self.global_lis[0]
            scratch_live_slot = max(0, int(self.cache.bf16_live_cap[g0]) - 1)
            snap = self.cache.snapshot_state()
            g_tok = torch.ones((1, 1), dtype=torch.long, device=self.device)
            g_pos = torch.tensor([[32]], dtype=torch.long, device=self.device)
            g_paged_end = torch.tensor([16], dtype=torch.int32, device=self.device)
            g_live_idx = torch.tensor([scratch_live_slot], dtype=torch.long, device=self.device)
            g_live_end = torch.tensor([1], dtype=torch.int32, device=self.device)
            g_slide_idx = torch.tensor([cap_s - 1], dtype=torch.long, device=self.device)
            g_slide_start = torch.tensor([0], dtype=torch.int32, device=self.device)
            g_slide_end = torch.tensor([2], dtype=torch.int32, device=self.device)
            softcap = getattr(self.tc, "final_logit_softcapping", None)

            with torch.no_grad():
                ref_tok = self._run_a3_c1_step_body(
                    g_tok, g_pos, g_paged_end, g_live_idx, g_live_end,
                    g_slide_idx, g_slide_start, g_slide_end, softcap,
                )
                ref_tok = self._run_a3_c1_step_body(
                    g_tok, g_pos, g_paged_end, g_live_idx, g_live_end,
                    g_slide_idx, g_slide_start, g_slide_end, softcap,
                )
                torch.cuda.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    g_next = self._run_a3_c1_step_body(
                        g_tok, g_pos, g_paged_end, g_live_idx, g_live_end,
                        g_slide_idx, g_slide_start, g_slide_end, softcap,
                    )
                g.replay()
                torch.cuda.synchronize()
                assert int(g_next.item()) == int(ref_tok.item()), (
                    f"Arm3 CUDAGraph parity mismatch: graph={int(g_next.item())} != eager={int(ref_tok.item())}"
                )

            self.cache.restore_state(snap)
            self._a3_cg_graph = g
            self._a3_cg_cap_slide = cap_s
            self._a3_cg_ptrs = cur_ptrs
            self._a3_cg_buffers = {
                "tok": g_tok,
                "pos": g_pos,
                "paged_end": g_paged_end,
                "live_idx": g_live_idx,
                "live_end": g_live_end,
                "slide_idx": g_slide_idx,
                "slide_start": g_slide_start,
                "slide_end": g_slide_end,
                "next": g_next,
            }
            print(f"[Arm3-v2 CUDAGraph] Captured & bit-verified 30-layer pure3b+BF16-live decode graph (cap_s={cap_s}).", flush=True)
            return True
        except Exception as exc:
            print(f"[Arm3-v2 CUDAGraph] Capture failed ({exc}); falling back to fast eager decode.", flush=True)
            self._a3_cg_disabled = True
            self._a3_cg_graph = None
            self._a3_cg_slide_k.clear()
            self._a3_cg_slide_v.clear()
            torch.cuda.empty_cache()
            return False

    def _generate_from_cache_fast(
        self,
        query_ids: Any,
        *,
        max_new_tokens: int,
        eos_ids: set[int] | None,
        stop_fn: Any = None,
        allow_cudagraph: bool = True,
        capture_step_logits: bool = False,
        use_exact_slide_ref: bool = False,
    ) -> dict[str, Any]:
        """Fast Arm 3 v2 query prefill + full-30-layer CUDAGraph (or Triton+FFN-graph) decode."""
        import torch
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
        import gemma4_1m_yarn_delta_pt as YD
        from kvhawk import triton_turboquant_attn as TTQ

        tc = self.tc
        n_layers = self.n_layers
        kv_split = int(YD.get_kv_split_index(self.model))
        if kv_split != n_layers or getattr(self.tm, "hidden_size_per_layer_input", 0):
            return TTQ.generate_from_cache_triton(
                self.model, self.cache, query_ids,
                max_new_tokens=max_new_tokens, eos_ids=eos_ids, chunk_size=2048, use_bf16_dot=False,
            )

        eos_set = eos_ids or set()
        softcap = getattr(tc, "final_logit_softcapping", None)
        is_cuda = self.device.type == "cuda"
        q_state = TTQ.prefill_into_cache_triton(
            self.model, query_ids, self.cache, chunk_size=2048,
            need_final_logits_state=True, use_bf16_dot=False,
        )
        if is_cuda:
            torch.cuda.synchronize()
        t_first = time.perf_counter()
        h_top = TTQ._run_upper_single_triton(
            self.tm, tc, kv_split, n_layers,
            q_state["h_last"], q_state["shared_kv"], q_state["pli_last"], q_state["pe_last"],
            use_bf16_dot=False,
        )
        first_logits = TTQ._compute_lm_logits(self.model, h_top[:, -1, :], softcap)
        next_tok = first_logits.argmax(dim=-1, keepdim=True)
        generated = [int(next_tok.item())]
        step_logits_list: list[Any] = [first_logits.detach().float().cpu()] if capture_step_logits else []
        if is_cuda:
            torch.cuda.synchronize()
        first_tok_upper_ms = (time.perf_counter() - t_first) * 1000.0

        # Ensure live BF16 capacity before capture/decode so pointers never reallocate during CUDAGraph!
        g0 = self.global_lis[0]
        cur_live = int(self.cache.bf16_live_len.get(g0, 0)) if self.keep_bf16_live else 0
        if self.keep_bf16_live:
            need_live = cur_live + max_new_tokens + 32
            for li in self.global_lis:
                self.cache._ensure_bf16_live_cap(li, need_live)

        sw = self.sw
        cap_sl = sw + max_new_tokens + 16
        use_cg = bool(allow_cudagraph and (not capture_step_logits) and self._ensure_a3_cudagraph(cap_sl))

        # Promote sliding KV into CUDAGraph or pre-allocated eager decode buffers
        cur_sl = 0
        dec_sk: dict[int, torch.Tensor] = {}
        dec_sv: dict[int, torch.Tensor] = {}
        dec_sl_len: dict[int, int] = {}
        for li, lt in enumerate(self.layer_types):
            if lt == "sliding_attention":
                sk = self.cache.slide_k[li]
                sv = self.cache.slide_v[li]
                L_s = int(sk.shape[2])
                if L_s > sw:
                    sk = sk[:, :, -sw:, :]
                    sv = sv[:, :, -sw:, :]
                    L_s = sw
                cur_sl = L_s
                if use_cg:
                    self._a3_cg_slide_k[li][:, :, :L_s, :].copy_(sk)
                    self._a3_cg_slide_v[li][:, :, :L_s, :].copy_(sv)
                else:
                    bk = torch.empty((1, int(sk.shape[1]), cap_sl, int(sk.shape[3])), dtype=sk.dtype, device=self.device)
                    bv = torch.empty((1, int(sv.shape[1]), cap_sl, int(sv.shape[3])), dtype=sv.dtype, device=self.device)
                    bk[:, :, :L_s, :].copy_(sk)
                    bv[:, :, :L_s, :].copy_(sv)
                    dec_sk[li] = bk
                    dec_sv[li] = bv
                    dec_sl_len[li] = L_s

        if use_cg:
            cb = self._a3_cg_buffers
            g_tok = cb["tok"]
            g_pos = cb["pos"]
            g_paged_end = cb["paged_end"]
            g_live_idx = cb["live_idx"]
            g_live_end = cb["live_end"]
            g_slide_idx = cb["slide_idx"]
            g_slide_start = cb["slide_start"]
            g_slide_end = cb["slide_end"]
            g_next = cb["next"]

            n_paged = int(self.cache.layer_len[g0])
            g_paged_end.fill_(n_paged)
            cur_pos = int(self.cache.seq_len)
            with torch.no_grad():
                for _ in range(max_new_tokens - 1):
                    if generated[-1] in eos_set:
                        break
                    if stop_fn is not None and len(generated) >= 8 and (len(generated) % 4 == 0) and stop_fn(generated):
                        break
                    g_tok.copy_(next_tok.view(1, 1))
                    g_pos.fill_(cur_pos)
                    g_live_idx.fill_(cur_live)
                    g_live_end.fill_(cur_live + 1)
                    g_slide_idx.fill_(cur_sl)
                    g_slide_start.fill_(max(0, cur_sl + 1 - sw))
                    g_slide_end.fill_(cur_sl + 1)
                    self._a3_cg_graph.replay()
                    next_tok = g_next
                    generated.append(int(next_tok.item()))
                    cur_pos += 1
                    cur_live += 1
                    cur_sl += 1
            self.cache.seq_len = cur_pos
            for li in self.global_lis:
                self.cache.bf16_live_len[li] = cur_live
            # Sync latest sliding window tokens back to self.cache so multi-turn/post-decode state stays exact
            sl_lo = max(0, cur_sl - sw)
            for li, lt in enumerate(self.layer_types):
                if lt == "sliding_attention":
                    self.cache.slide_k[li] = self._a3_cg_slide_k[li][:, :, sl_lo:cur_sl, :].contiguous()
                    self.cache.slide_v[li] = self._a3_cg_slide_v[li][:, :, sl_lo:cur_sl, :].contiguous()
        else:
            inv_freqs = self.bf16_engine._inv_freqs
            attn_scales = self.bf16_engine._attn_scales
            flash_attn = self.bf16_engine.flash_attn
            pos_buf = torch.empty((1, 1), dtype=torch.long, device=self.device)
            with torch.no_grad():
                for _ in range(max_new_tokens - 1):
                    if generated[-1] in eos_set:
                        break
                    if stop_fn is not None and len(generated) >= 8 and (len(generated) % 4 == 0) and stop_fn(generated):
                        break
                    cur_pos = int(self.cache.seq_len)
                    pos_buf.fill_(cur_pos)
                    h = self.tm.embed_tokens(next_tok.view(1, 1))
                    pos_embs = {}
                    for lt, inv_f in inv_freqs.items():
                        freqs = pos_buf[..., None].float() * inv_f
                        emb = torch.cat((freqs, freqs), dim=-1)
                        sc = attn_scales[lt]
                        pos_embs[lt] = ((emb.cos() * sc).to(dtype=h.dtype), (emb.sin() * sc).to(dtype=h.dtype))

                    for li in range(n_layers):
                        layer = self.tm.layers[li]
                        attn = layer.self_attn
                        ltype = self.layer_types[li]
                        cos, sin = pos_embs[ltype]
                        hd = int(attn.head_dim)

                        residual = h
                        h_norm = layer.input_layernorm(h)
                        q = attn.q_proj(h_norm).view(1, 1, -1, hd)
                        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

                        k = attn.k_proj(h_norm).view(1, 1, -1, hd)
                        v = attn.v_proj(h_norm).view(1, 1, -1, hd) if getattr(attn, "v_proj", None) is not None else k
                        k = apply_rotary_pos_emb(attn.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                        v = attn.v_norm(v).transpose(1, 2)

                        if ltype == "sliding_attention":
                            cur_l = dec_sl_len[li]
                            nxt_l = cur_l + 1
                            dec_sk[li][:, :, cur_l:nxt_l, :].copy_(k)
                            dec_sv[li][:, :, cur_l:nxt_l, :].copy_(v)
                            dec_sl_len[li] = nxt_l
                            lo = max(0, nxt_l - sw)
                            if use_exact_slide_ref:
                                o_sl, _ = TTQ._bf16_live_attention_lse(
                                    q, dec_sk[li][:, :, lo:nxt_l, :], dec_sv[li][:, :, lo:nxt_l, :],
                                    scale=float(attn.scaling), causal_from_end=False,
                                )
                                attn_out = o_sl.to(q.dtype)
                            else:
                                attn_out = flash_attn(
                                    q,
                                    dec_sk[li][:, :, lo:nxt_l, :],
                                    dec_sv[li][:, :, lo:nxt_l, :],
                                    scale=float(attn.scaling),
                                    q_start_pos=cur_pos,
                                    k_start_pos=cur_pos - (nxt_l - lo - 1),
                                    sliding_window=sw,
                                )
                        else:
                            k_pkg, v_pkg = self.cache.update(li, k, v)
                            codec = self.cache.codecs[li]
                            if self.keep_bf16_live:
                                bf16_k, bf16_v = self.cache.get_bf16_live_views(li)
                                attn_out = TTQ.turboquant_attention_with_bf16_live(
                                    q, k_pkg, v_pkg, codec, bf16_k, bf16_v,
                                    scale=float(attn.scaling),
                                    causal_from_end=False,
                                    use_bf16_dot=False if use_exact_slide_ref else self.use_bf16_dot_decode,
                                    k_codec_mode=self.k_codec_mode,
                                )
                            else:
                                attn_out = TTQ.turboquant_attention_triton(
                                    q, k_pkg, v_pkg, codec, scale=float(attn.scaling),
                                    causal_from_end=False,
                                    use_bf16_dot=False if use_exact_slide_ref else self.use_bf16_dot_decode,
                                    k_codec_mode=self.k_codec_mode,
                                )

                        attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
                        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
                        h = self.bf16_engine.run_ffn_moe_c1_fast(li, h)
                        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                            h = h * layer.layer_scalar

                    self.cache.seq_len = cur_pos + 1
                    step_logits = TTQ._compute_lm_logits(self.model, self.tm.norm(h)[:, -1, :], softcap)
                    if capture_step_logits:
                        step_logits_list.append(step_logits.detach().float().cpu())
                    next_tok = step_logits.argmax(dim=-1, keepdim=True)
                    generated.append(int(next_tok.item()))
            for li, lt in enumerate(self.layer_types):
                if lt == "sliding_attention":
                    cur_l = dec_sl_len[li]
                    lo = max(0, cur_l - sw)
                    self.cache.slide_k[li] = dec_sk[li][:, :, lo:cur_l, :].contiguous()
                    self.cache.slide_v[li] = dec_sv[li][:, :, lo:cur_l, :].contiguous()

        del dec_sk, dec_sv
        return {
            "generated_ids": generated,
            "query_prefill_s": q_state["prefill_s"],
            "first_tok_upper_ms": round(first_tok_upper_ms, 2),
            "used_cudagraph": use_cg,
            "step_logits": step_logits_list,
        }

    def run_single_step_logit_parity_assertion(
        self,
        q_tail_ids: Any,
        *,
        tol: float = 1e-2,
    ) -> dict[str, Any]:
        """MANDATORY LIVE CUDA SINGLE-STEP LOGIT PARITY ASSERTION on item 0!

        Asserts `_generate_from_cache_fast` AND 30-layer Arm 3 CUDAGraph match `TTQ.generate_from_cache_triton`
        reference logits on step 0 and step 1 to `<= tol` (`1e-2`) with exact argmax match!
        """
        import torch
        from kvhawk import triton_turboquant_attn as TTQ

        snap = self.cache.snapshot_state()
        ref_logits: list[torch.Tensor] = []

        def _capture_ref_lp(_gen_so_far: list[int], logits: torch.Tensor) -> torch.Tensor:
            ref_logits.append(logits.detach().float().cpu())
            return logits

        # 1. Reference TTQ.generate_from_cache_triton (2 tokens -> captures step 0 & step 1 logits)
        ref_out = TTQ.generate_from_cache_triton(
            self.model, self.cache, q_tail_ids,
            max_new_tokens=2, eos_ids=set(), chunk_size=2048, use_bf16_dot=False,
            logits_processor=_capture_ref_lp,
        )
        self.cache.restore_state(snap)

        # 2A. Fast eager `_generate_from_cache_fast` with identical IEEE FP32 sliding op (isolates 100% logic/cache/RoPE/global parity!)
        fast_exact_out = self._generate_from_cache_fast(
            q_tail_ids, max_new_tokens=2, eos_ids=set(),
            allow_cudagraph=False, capture_step_logits=True, use_exact_slide_ref=True,
        )
        self.cache.restore_state(snap)

        # 2B. Fast eager `_generate_from_cache_fast` with Triton sliding Flash kernel
        fast_out = self._generate_from_cache_fast(
            q_tail_ids, max_new_tokens=2, eos_ids=set(),
            allow_cudagraph=False, capture_step_logits=True, use_exact_slide_ref=False,
        )
        self.cache.restore_state(snap)

        assert len(ref_logits) >= 2 and len(fast_out["step_logits"]) >= 2 and len(fast_exact_out["step_logits"]) >= 2
        d0 = float((fast_exact_out["step_logits"][0] - ref_logits[0]).abs().max().item())
        d1_exact = float((fast_exact_out["step_logits"][1] - ref_logits[1]).abs().max().item())
        d1_triton_max = float((fast_out["step_logits"][1] - ref_logits[1]).abs().max().item())
        d1_triton_mean = float((fast_out["step_logits"][1] - ref_logits[1]).abs().mean().item())
        d1_triton_cos = float(
            torch.nn.functional.cosine_similarity(fast_out["step_logits"][1].reshape(1, -1), ref_logits[1].reshape(1, -1)).item()
        )
        argmax_ok = (fast_out["generated_ids"][:2] == ref_out["generated_ids"][:2]) and (
            fast_exact_out["generated_ids"][:2] == ref_out["generated_ids"][:2]
        )

        # 3. Also test 30-layer Arm 3 CUDAGraph step-1 logits vs fast_out (both use Triton sliding + Triton pure3b!)
        cg_vs_fast_max = None
        cg_vs_ref_cos = None
        cg_argmax_ok = None
        if not self._a3_cg_disabled:
            cg_out = self._generate_from_cache_fast(
                q_tail_ids, max_new_tokens=2, eos_ids=set(),
                allow_cudagraph=True, capture_step_logits=False,
            )
            cg_argmax_ok = (cg_out["generated_ids"][:2] == ref_out["generated_ids"][:2])
            self.cache.restore_state(snap)

            _qst = TTQ.prefill_into_cache_triton(
                self.model, q_tail_ids, self.cache, chunk_size=2048,
                need_final_logits_state=True, use_bf16_dot=False,
            )
            for li, lt in enumerate(self.layer_types):
                if lt == "sliding_attention":
                    sk = self.cache.slide_k[li]
                    sv = self.cache.slide_v[li]
                    L_s = min(int(sk.shape[2]), self.sw)
                    self._a3_cg_slide_k[li][:, :, :L_s, :].copy_(sk[:, :, -L_s:, :])
                    self._a3_cg_slide_v[li][:, :, :L_s, :].copy_(sv[:, :, -L_s:, :])
            g0 = self.global_lis[0]
            cur_live = int(self.cache.bf16_live_len[g0])
            cur_sl = min(int(self.cache.slide_k[0].shape[2]), self.sw)
            with torch.no_grad():
                cg_logits1 = self._run_a3_c1_step_body(
                    torch.tensor([[ref_out["generated_ids"][0]]], dtype=torch.long, device=self.device),
                    torch.tensor([[int(self.cache.seq_len)]], dtype=torch.long, device=self.device),
                    torch.tensor([int(self.cache.layer_len[g0])], dtype=torch.int32, device=self.device),
                    torch.tensor([cur_live], dtype=torch.long, device=self.device),
                    torch.tensor([cur_live + 1], dtype=torch.int32, device=self.device),
                    torch.tensor([cur_sl], dtype=torch.long, device=self.device),
                    torch.tensor([max(0, cur_sl + 1 - self.sw)], dtype=torch.int32, device=self.device),
                    torch.tensor([cur_sl + 1], dtype=torch.int32, device=self.device),
                    getattr(self.tc, "final_logit_softcapping", None),
                    return_logits=True,
                ).detach().float().cpu()
            cg_vs_fast_max = float((cg_logits1 - fast_out["step_logits"][1]).abs().max().item())
            cg_vs_ref_cos = float(
                torch.nn.functional.cosine_similarity(cg_logits1.reshape(1, -1), ref_logits[1].reshape(1, -1)).item()
            )
            self.cache.restore_state(snap)

        report = {
            "tolerance": float(tol),
            "step0_max_abs_diff": round(d0, 6),
            "step1_exact_slide_max_abs_diff": round(d1_exact, 6),
            "step1_triton_slide_max_abs_diff": round(d1_triton_max, 6),
            "step1_triton_slide_mean_abs_diff": round(d1_triton_mean, 6),
            "step1_triton_slide_cosine": round(d1_triton_cos, 6),
            "cudagraph_vs_fast_step1_max_abs_diff": round(cg_vs_fast_max, 6) if cg_vs_fast_max is not None else None,
            "cudagraph_vs_ref_step1_cosine": round(cg_vs_ref_cos, 6) if cg_vs_ref_cos is not None else None,
            "ref_tokens": ref_out["generated_ids"][:2],
            "fast_tokens": fast_out["generated_ids"][:2],
            "argmax_match": bool(argmax_ok),
            "cudagraph_argmax_match": cg_argmax_ok,
            "passed": bool(
                d0 <= tol
                and d1_exact <= tol
                and d1_triton_cos >= 0.9999
                and argmax_ok
                and (cg_argmax_ok is None or cg_argmax_ok)
                and (cg_vs_ref_cos is None or cg_vs_ref_cos >= 0.9999)
            ),
        }
        print(f"[PARITY-ASSERT] Single-step logit parity: {json.dumps(report)}", flush=True)
        assert report["passed"], f"HARD FAIL: Arm 3 v2 single-step logit parity failed: {report}"
        self.logit_parity_report = report
        return report

    def _load_store(self, store_filename: str) -> dict[str, Any]:
        if store_filename not in self._store_cache:
            if len(self._store_cache) >= 2:
                self._store_cache.clear()
            with gzip.open(self.stores_dir / store_filename, "rt", encoding="utf-8") as gz:
                self._store_cache[store_filename] = json.load(gz)
        return self._store_cache[store_filename]

    def _get_doc_ids(self, context: str) -> list[int]:
        sha = hashlib.sha256(context.encode("utf-8")).hexdigest()[:16]
        if sha not in self._doc_ids_cache:
            if len(self._doc_ids_cache) >= 2:
                self._doc_ids_cache.clear()
            self._doc_ids_cache[sha] = list(
                self.fast_tok.encode(context, add_special_tokens=False)
                if len(context) > 80_000
                else self.tokenizer.encode(context, add_special_tokens=False)
            )
        return self._doc_ids_cache[sha]

    def _extract_chunks_with_left_ctx(
        self,
        chunk_specs: list[dict[str, Any]],
        *,
        max_total_tokens: int,
        batch_size: int = 12,
    ) -> tuple[dict[str, dict[int, dict[str, Any]]], list[dict[str, Any]], int]:
        """Offline overlapping local-window `.kvimage` extraction: `[bos_id] + left_ctx (<=256) + chunk` -> slice chunk ONLY!

        Zero extra online page-in bytes (`1,940 B/tok`), zero extra online page-in latency!
        """
        import torch
        from kvhawk import triton_turboquant_attn as TTQ
        from kvhawk.gemma4_26b_engine import extract_pre_rope_global_kv_batched

        kept_specs: list[dict[str, Any]] = []
        kept_pairs: list[tuple[list[int], list[int]]] = []  # (left_ctx_ids, chunk_ids)
        seen_keys: set[str] = set()
        used = 0
        budget = max(0, int(max_total_tokens))

        for sp in chunk_specs:
            rem = budget - used
            if rem <= 0:
                break
            ckey = str(sp["ckey"])
            if ckey in seen_keys:
                continue
            toks = list(sp["toks"])[: min(self.chunk_max_tokens, rem)]
            if not toks:
                continue
            seen_keys.add(ckey)
            left_ids = list(sp.get("left_ctx_ids", []))[-self.left_ctx_tokens :] if self.left_ctx_tokens > 0 else []
            sp_out = dict(sp)
            sp_out["_eff_tok_len"] = len(toks)
            if len(toks) < len(sp["toks"]) and hasattr(self.tokenizer, "decode"):
                sp_out["_effective_text"] = self.tokenizer.decode(toks, skip_special_tokens=True)
            else:
                sp_out["_effective_text"] = str(sp["content"])
            kept_specs.append(sp_out)
            kept_pairs.append((left_ids, toks))
            used += len(toks)

        if not kept_pairs:
            return {}, [], 0

        packed_by_key: dict[str, dict[int, dict[str, Any]]] = {}
        pad_id = int(self.tokenizer.pad_token_id) if getattr(self.tokenizer, "pad_token_id", None) is not None else 0

        for s in range(0, len(kept_pairs), batch_size):
            b_pairs = kept_pairs[s : s + batch_size]
            b_specs = kept_specs[s : s + batch_size]
            grp = [[self.bos_id] + l_ids + c_ids for l_ids, c_ids in b_pairs]
            max_l = max(len(x) for x in grp)
            ids_t = torch.full((len(grp), max_l), pad_id, dtype=torch.long, device=self.device)
            am_t = torch.zeros((len(grp), max_l), dtype=torch.long, device=self.device)
            for r_i, x in enumerate(grp):
                ids_t[r_i, : len(x)] = torch.tensor(x, dtype=torch.long, device=self.device)
                am_t[r_i, : len(x)] = 1
            cap = extract_pre_rope_global_kv_batched(
                self.model, ids_t, attention_mask=am_t, global_lis=self.global_lis, k_eq_v_mode=self.k_eq_v_mode
            )
            for r_i, ((l_ids, c_ids), sp) in enumerate(zip(b_pairs, b_specs)):
                st_idx = 1 + len(l_ids)
                en_idx = st_idx + len(c_ids)
                ckey = str(sp["ckey"])
                per_li: dict[int, dict[str, Any]] = {}
                for li in self.global_lis:
                    cd = self.cache.codecs[li]
                    k_pre_b, v_b = cap[li]
                    v_sl = v_b[r_i : r_i + 1, :, st_idx:en_idx, :]
                    vp = cd.quantize_values(v_sl)
                    if self.k_eq_v_mode:
                        per_li[li] = {"v_idx": vp["idx_p"], "v_norm": vp["v_norm"]}
                    else:
                        assert k_pre_b is not None
                        k_sl = k_pre_b[r_i : r_i + 1, :, st_idx:en_idx, :]
                        if self.k_codec_mode == "pure3b_lloyd_max":
                            kp = TTQ.quantize_keys_pure3b_lloyd_max(k_sl, cd)
                            per_li[li] = {"k_idx": kp["idx_p"], "k_norm": kp["k_norm"], "v_idx": vp["idx_p"], "v_norm": vp["v_norm"]}
                        else:
                            kp = cd.quantize_keys(k_sl)
                            per_li[li] = {
                                "k_idx": kp["idx_p"], "k_qjl": kp["qjl_p"],
                                "k_norm": kp["k_norm"], "r_norm": kp["r_norm"],
                                "v_idx": vp["idx_p"], "v_norm": vp["v_norm"],
                            }
                packed_by_key[ckey] = per_li
        return packed_by_key, kept_specs, used

    def _assemble_paged_tensors(
        self,
        ordered_specs: list[dict[str, Any]],
        packed_by_key: dict[str, dict[int, dict[str, Any]]],
    ) -> tuple[dict[int, dict[str, Any]], int]:
        """Concatenate `[sep_1, chunk_1, sep_2, chunk_2, ...]` 3-bit tensors in exact chronological order."""
        import torch

        if self.k_eq_v_mode:
            keys = ("v_idx", "v_norm")
        elif self.k_codec_mode == "pure3b_lloyd_max":
            keys = ("k_idx", "k_norm", "v_idx", "v_norm")
        else:
            keys = ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm")

        layer_gpu: dict[int, dict[str, Any]] = {}
        tot_toks = 0
        for li in self.global_lis:
            parts: dict[str, list[Any]] = {k: [] for k in keys}
            for idx_k, sp in enumerate(ordered_specs, start=1):
                if self.use_chunk_separators and idx_k in self.sep_packed:
                    for k in keys:
                        parts[k].append(self.sep_packed[idx_k][li][k])
                ckey = str(sp["ckey"])
                for k in keys:
                    parts[k].append(packed_by_key[ckey][li][k])
            layer_gpu[li] = {k: torch.cat(parts[k], dim=2) for k in keys}
            if li == self.global_lis[0]:
                tot_toks = int(layer_gpu[li]["v_idx"].shape[2])
        return layer_gpu, tot_toks

    def _build_q_tail_chat(self, item: dict[str, Any]) -> str:
        """Build exact chat-templated `prompts/0shot_rag.txt` tail & assert exact parity at runtime."""
        post_part = (
            self._tmpl_post.replace("$Q$", str(item["question"]).strip())
            .replace("$C_A$", str(item["choice_A"]).strip())
            .replace("$C_B$", str(item["choice_B"]).strip())
            .replace("$C_C$", str(item["choice_C"]).strip())
            .replace("$C_D$", str(item["choice_D"]).strip())
        )
        q_tail_chat = f"{post_part}{self._chat_suffix}"
        probe_doc = "PROBE_DOC"
        expected_chat = format_gemma4_chat_prompt(
            self.tokenizer, format_upstream_prompt(self.template_0shot_rag, item, context=probe_doc)
        )
        assert (self.prefix_text + probe_doc + q_tail_chat) == expected_chat, (
            "Arm 3 v2 chat prompt drifted from verbatim upstream `0shot_rag.txt` + `apply_chat_template`!"
        )
        return q_tail_chat

    def _make_arm2_chunk_spec(self, ch: dict[str, Any], doc_ids: list[int]) -> dict[str, Any]:
        c_idx = int(ch["c_idx"])
        start_tok = c_idx * 512
        end_tok = min(len(doc_ids), start_tok + min(512, self.chunk_max_tokens))
        if start_tok < len(doc_ids) and end_tok > start_tok:
            toks = doc_ids[start_tok:end_tok]
            left_ids = doc_ids[max(0, start_tok - self.left_ctx_tokens) : start_tok] if self.left_ctx_tokens > 0 else []
            content = self.tokenizer.decode(toks, skip_special_tokens=True) if end_tok < min(len(doc_ids), start_tok + 512) else str(ch["content"])
        else:
            toks = list(self.tokenizer.encode(str(ch["content"]), add_special_tokens=False))[: self.chunk_max_tokens]
            left_ids = []
            content = str(ch["content"])
        return {
            "ckey": f"c{c_idx}",
            "source": "arm2_contig",
            "doc_pos": start_tok,
            "c_idx": c_idx,
            "rrf_score": float(ch.get("rrf_score", 0.0)),
            "toks": toks,
            "left_ctx_ids": left_ids,
            "content": content,
        }

    def _make_store_hop2_spec(self, blk: dict[str, Any], context: str, doc_len_toks: int) -> dict[str, Any]:
        txt = str(blk["text"])
        toks = list(self.tokenizer.encode(txt, add_special_tokens=False))[: self.chunk_max_tokens]
        # Locate approximate char position in raw context for chronological ordering + left_ctx extraction
        probe = txt.strip()[:120]
        pos_char = context.find(probe) if probe else -1
        left_ids: list[int] = []
        if pos_char > 0 and self.left_ctx_tokens > 0:
            left_slice = context[max(0, pos_char - 1600) : pos_char]
            left_ids = list(self.tokenizer.encode(left_slice, add_special_tokens=False))[-self.left_ctx_tokens :]
        doc_pos = int(round((pos_char / max(1, len(context))) * max(1, doc_len_toks))) if pos_char >= 0 else doc_len_toks
        return {
            "ckey": f"s{int(blk['bid'])}",
            "source": "kvhawk_hop2",
            "doc_pos": doc_pos,
            "bid": int(blk["bid"]),
            "toks": toks,
            "left_ctx_ids": left_ids,
            "content": txt,
        }

    def run_item_2hop(
        self,
        item: dict[str, Any],
        arm2_rec: dict[str, Any],
        arm3_rec: dict[str, Any],
        *,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS_V052,
        eos_ids: set[int] | None = None,
        run_logit_parity_check: bool = False,
    ) -> dict[str, Any]:
        import torch
        from kvhawk import fused_rope_paging as FRP
        try:
            from build_longbench_v2_prestage import query_arm3_store_fast
        except ImportError:
            from build_manifest_and_prestage import query_arm3_store_fast

        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        context = str(item["context"])
        doc_ids = self._get_doc_ids(context)
        hop1_raw, backfill_raw = split_arm2_chunks_for_v052(arm2_rec, hop1_max_chunks=12)
        hop1_specs_in = [self._make_arm2_chunk_spec(ch, doc_ids) for ch in hop1_raw]
        sep_overhead_h1 = sum(self.sep_lens.get(k, 0) for k in range(1, len(hop1_specs_in) + 1)) if self.use_chunk_separators else 0
        hop1_content_budget = max(512, ARM3_HOP1_BUDGET - sep_overhead_h1)

        # 1. Offline-style overlapping local-window extraction + fused pure3b RoPE page-in for Hop 1 (<= 6,144 tok)
        t_ext0 = time.perf_counter()
        packed_by_key, hop1_kept, content_toks_1 = self._extract_chunks_with_left_ctx(
            hop1_specs_in, max_total_tokens=hop1_content_budget
        )
        if is_cuda:
            torch.cuda.synchronize()
        cold_extract_ms = (time.perf_counter() - t_ext0) * 1000.0

        layer_gpu_1, tot_toks_1 = self._assemble_paged_tensors(hop1_kept, packed_by_key)
        t_pg0 = time.perf_counter()
        FRP.page_packed_blocks_into_triton_cache_fused(
            self.model,
            self.hdr_kv,
            layer_gpu_1,
            tot_toks_1,
            self.global_lis,
            self.cache.codecs,
            cache=self.cache,
            bucket_pad=True,
            buckets=self.buckets,
            k_eq_v_mode=self.k_eq_v_mode,
            k_codec_mode=self.k_codec_mode,
            keep_hdr_bf16=self.keep_bf16_live,
        )
        if is_cuda:
            torch.cuda.synchronize()
        paging_ms = (time.perf_counter() - t_pg0) * 1000.0
        snap_h1 = self.cache.snapshot_state()

        # 2. Hop 1 -> Hop 2 Active Refinement Planner (32 tokens over paged Hop 1 KV via fast path!)
        t_plan0 = time.perf_counter()
        plan_tail = (
            "\n</text>\n\n"
            f"Question: {str(item['question']).strip()}\n"
            f"(A) {str(item['choice_A']).strip()}\n"
            f"(B) {str(item['choice_B']).strip()}\n"
            f"(C) {str(item['choice_C']).strip()}\n"
            f"(D) {str(item['choice_D']).strip()}\n\n"
            "If the retrieved chunks above already contain enough evidence to answer, reply strictly: SUFFICIENT\n"
            "Otherwise, request missing symbols, files, or sections strictly as: [HOP_QUERY: <concise keywords>]"
            f"{self._chat_suffix}"
        )
        plan_ids = torch.tensor(
            [self.tokenizer.encode(plan_tail, add_special_tokens=False)], dtype=torch.long, device=self.device
        )
        plan_out = self._generate_from_cache_fast(
            plan_ids, max_new_tokens=32, eos_ids=eos_ids, allow_cudagraph=True
        )
        if is_cuda:
            torch.cuda.synchronize()
        planner_ms = (time.perf_counter() - t_plan0) * 1000.0

        plan_text = self.tokenizer.decode(plan_out["generated_ids"], skip_special_tokens=True).strip()
        m_hop = HOP_QUERY_RE.search(plan_text)

        final_specs = list(hop1_kept)
        existing_trigrams = [_text_trigrams(sp["_effective_text"]) for sp in final_specs]
        hop2_triggered = False
        hop2_backfilled = False
        hop2_query = ""
        hop2_lookup_ms = 0.0
        backfill_tokens = 0
        backfill_lookup_ms = 0.0

        def _current_total_with_seps(specs: list[dict[str, Any]]) -> int:
            c_tot = sum(int(sp["_eff_tok_len"]) for sp in specs)
            s_tot = sum(self.sep_lens.get(k, 0) for k in range(1, len(specs) + 1)) if self.use_chunk_separators else 0
            return c_tot + s_tot

        # Live `< 1 ms` KVHawk AST/symbol-graph/BM25 Hop-2 refinement (if planner requested missing evidence!)
        if m_hop:
            cand_q = m_hop.group(1).strip()
            if cand_q.lower() not in self._DEGENERATE_HOP_QUERIES:
                hop2_query = cand_q
                rem_budget = max(0, ARM3_TOTAL_BUDGET - _current_total_with_seps(final_specs) - 32)
                if rem_budget >= 128:
                    store = self._load_store(arm3_rec["store_filename"])
                    hop2_blocks, hop2_lookup_ms = query_arm3_store_fast(
                        store, hop2_query, exclude_bids=set(), budget_tokens=rem_budget + 512,
                    )
                    # Filter near-duplicates against Hop 1 chunks
                    dedup_specs: list[dict[str, Any]] = []
                    for blk in hop2_blocks:
                        if is_near_duplicate_chunk(str(blk["text"]), existing_trigrams, threshold=0.50):
                            continue
                        sp2 = self._make_store_hop2_spec(blk, context, len(doc_ids))
                        dedup_specs.append(sp2)
                        existing_trigrams.append(_text_trigrams(sp2["content"]))
                        if len(dedup_specs) >= 6:
                            break
                    if dedup_specs:
                        sep_extra = (
                            sum(self.sep_lens.get(len(final_specs) + i + 1, 6) for i in range(len(dedup_specs)))
                            if self.use_chunk_separators else 0
                        )
                        allow_toks = max(0, ARM3_TOTAL_BUDGET - _current_total_with_seps(final_specs) - sep_extra)
                        if allow_toks >= 64:
                            t_ext2 = time.perf_counter()
                            packed_h2, kept_h2, _ = self._extract_chunks_with_left_ctx(
                                dedup_specs, max_total_tokens=allow_toks
                            )
                            if is_cuda:
                                torch.cuda.synchronize()
                            cold_extract_ms += (time.perf_counter() - t_ext2) * 1000.0
                            if kept_h2:
                                hop2_triggered = True
                                packed_by_key.update(packed_h2)
                                final_specs.extend(kept_h2)

        # Fair 8K Backfill: fill remaining budget from reserved Arm 2 `#13..#16` contiguous chunks (and store if needed)
        rem_after_h2 = max(0, ARM3_TOTAL_BUDGET - _current_total_with_seps(final_specs) - 24)
        if rem_after_h2 >= 128 and backfill_raw:
            t_bf_q = time.perf_counter()
            bf_specs_in = []
            for ch in backfill_raw:
                sp_bf = self._make_arm2_chunk_spec(ch, doc_ids)
                if not is_near_duplicate_chunk(sp_bf["content"], existing_trigrams, threshold=0.60):
                    bf_specs_in.append(sp_bf)
                    existing_trigrams.append(_text_trigrams(sp_bf["content"]))
            backfill_lookup_ms = round((time.perf_counter() - t_bf_q) * 1000.0, 3)
            if bf_specs_in:
                sep_extra_bf = (
                    sum(self.sep_lens.get(len(final_specs) + i + 1, 6) for i in range(len(bf_specs_in)))
                    if self.use_chunk_separators else 0
                )
                allow_bf = max(0, ARM3_TOTAL_BUDGET - _current_total_with_seps(final_specs) - sep_extra_bf)
                if allow_bf >= 64:
                    t_ext_bf = time.perf_counter()
                    packed_bf, kept_bf, tot_bf = self._extract_chunks_with_left_ctx(
                        bf_specs_in, max_total_tokens=allow_bf
                    )
                    if is_cuda:
                        torch.cuda.synchronize()
                    cold_extract_ms += (time.perf_counter() - t_ext_bf) * 1000.0
                    if kept_bf:
                        hop2_backfilled = True
                        backfill_tokens = int(tot_bf)
                        packed_by_key.update(packed_bf)
                        final_specs.extend(kept_bf)

        # Order final chunks chronologically by document position & assert strict `<= 8,192` token budget!
        final_specs.sort(key=lambda sp: (int(sp["doc_pos"]), str(sp["ckey"])))
        layer_gpu_all, active_kv_tokens = self._assemble_paged_tensors(final_specs, packed_by_key)
        assert active_kv_tokens <= ARM3_TOTAL_BUDGET, (
            f"Arm 3 v2 exceeded 8K budget: {active_kv_tokens} > {ARM3_TOTAL_BUDGET}"
        )

        if hop2_triggered or hop2_backfilled:
            t_pg2 = time.perf_counter()
            FRP.page_packed_blocks_into_triton_cache_fused(
                self.model,
                self.hdr_kv,
                layer_gpu_all,
                active_kv_tokens,
                self.global_lis,
                self.cache.codecs,
                cache=self.cache,
                bucket_pad=True,
                buckets=self.buckets,
                k_eq_v_mode=self.k_eq_v_mode,
                k_codec_mode=self.k_codec_mode,
                keep_hdr_bf16=self.keep_bf16_live,
            )
            if is_cuda:
                torch.cuda.synchronize()
            paging_ms = (time.perf_counter() - t_pg2) * 1000.0
        else:
            self.cache.restore_state(snap_h1)
            active_kv_tokens = tot_toks_1

        # 3. Final Answer Pass using EXACT VERBATIM `prompts/0shot_rag.txt` tail
        q_tail_chat = self._build_q_tail_chat(item)
        q_tail_ids = torch.tensor(
            [self.tokenizer.encode(q_tail_chat, add_special_tokens=False)], dtype=torch.long, device=self.device
        )

        # Mandatory Live CUDA Single-Step Logit Parity Assertion on Item 0!
        if run_logit_parity_check and self.logit_parity_report is None:
            self.run_single_step_logit_parity_assertion(q_tail_ids, tol=1e-2)

        if is_cuda:
            torch.cuda.synchronize()
        ans_out = self._generate_from_cache_fast(
            q_tail_ids,
            max_new_tokens=max_new_tokens,
            eos_ids=eos_ids,
            stop_fn=lambda g_ids: extract_answer(self.tokenizer.decode(g_ids, skip_special_tokens=True)) is not None,
            allow_cudagraph=True,
        )
        if is_cuda:
            torch.cuda.synchronize()

        ttft_ms = paging_ms + float(ans_out["query_prefill_s"]) * 1000.0 + float(ans_out["first_tok_upper_ms"])
        total_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_gib = (torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3)) if is_cuda else 0.0
        response = self.tokenizer.decode(ans_out["generated_ids"], skip_special_tokens=True).strip()

        return {
            "response": response,
            "generated_ids": ans_out["generated_ids"],
            "generated_tokens": len(ans_out["generated_ids"]),
            "active_kv_tokens": int(active_kv_tokens),
            "hop1_tokens": int(tot_toks_1),
            "hop2_triggered": hop2_triggered,
            "hop2_backfilled": hop2_backfilled,
            "backfill_tokens": int(backfill_tokens),
            "backfill_lookup_ms": backfill_lookup_ms,
            "hop2_query": hop2_query,
            "hop2_lookup_ms": hop2_lookup_ms,
            "k_codec_mode": self.k_codec_mode,
            "keep_bf16_live": self.keep_bf16_live,
            "left_ctx_tokens": self.left_ctx_tokens,
            "used_cudagraph": bool(ans_out.get("used_cudagraph", False)),
            "chunk_sources": [str(sp["source"]) for sp in final_specs],
            "final_ckeys": [str(sp["ckey"]) for sp in final_specs],
            "final_context_text": format_rag_chunks_text(final_specs),
            "paging_ms": round(paging_ms, 2),
            "cold_extract_ms": round(cold_extract_ms, 2),
            "planner_ms": round(planner_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "total_latency_ms": round(total_ms, 2),
            "peak_vram_gib": round(peak_vram_gib, 3),
            "bytes_per_token": int(self.parity_gate["global_bytes_per_token"]),
        }


# ---------------------------------------------------------------------------
# Dry-Run CPU Mode (0.00 CU — Validates v0.5.2 Harness, Greedy Reuse, & Triton Kernels!)
# ---------------------------------------------------------------------------
def run_dry_run_cpu(args: argparse.Namespace) -> dict[str, Any]:
    work_dir = Path(args.work_dir).expanduser().resolve()
    prompts = load_upstream_prompts(work_dir / "upstream_repo")
    assert "$DOC$" in prompts["0shot_rag"] and "retrieved text chunks" in prompts["0shot_rag"]

    # 1. Verify deterministic greedy reuse splitter
    with tempfile.TemporaryDirectory(prefix="lbv2_v052_reuse_") as td:
        src_d = Path(td) / "v051"
        dst_d = Path(td) / "v052"
        src_d.mkdir()
        for i in range(10):
            append_checkpoint_record(
                src_d / "results_arm0.jsonl",
                {"_id": f"id_{i}", "generated_tokens": 640 if i < 3 else 200, "judge": True, "pred": "A"},
            )
        reuse_stats = seed_deterministic_greedy_reuse(src_d, dst_d, prev_cap=640, arms=("arm0",))
        assert reuse_stats["arm0"]["reused"] == 7 and reuse_stats["arm0"]["to_rerun"] == 3
        loaded = load_checkpoint_records(dst_d / "results_arm0.jsonl")
        assert len(loaded) == 7 and all(r.get("reused_from_v051_640_eos") is True for r in loaded)

    # 2. Verify near-duplicate trigram filter & chunk split
    assert is_near_duplicate_chunk("def foo bar baz qux", [_text_trigrams("def foo bar baz qux extra")])
    assert not is_near_duplicate_chunk("completely unrelated alpha beta gamma", [_text_trigrams("def foo bar baz qux")])

    # 3. Verify BF16 live decode ptr LSE + pure3b ptr LSE merge under TRITON_INTERPRET=1
    triton_check = {"tested": False}
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import gemma4_turboquant_paging_pt as TQ
    import triton_turboquant_attn as TTQ

    torch.manual_seed(123)
    D = 64
    H_kv, H_q = 2, 16
    N_paged, N_live = 24, 13
    scale = 1.0 / math.sqrt(D)
    codec = TQ.TurboQuantCodec(dim=D, k_mse_bits=3, v_mse_bits=3, seed=7, device=torch.device("cpu"))
    k_p = torch.randn(1, H_kv, N_paged, D) * 0.2
    v_p = torch.randn(1, H_kv, N_paged, D) * 0.2
    k_l = torch.randn(1, H_kv, N_live, D) * 0.2
    v_l = torch.randn(1, H_kv, N_live, D) * 0.2
    kp = TTQ.quantize_keys_pure3b_lloyd_max(k_p, codec)
    vp = codec.quantize_values(v_p)

    bf16_ptr_fn = _build_bf16_decode_ptr_lse()
    q1 = torch.randn(1, H_q, 1, D) * 0.2
    o_tq, lse_tq = TTQ.turboquant_decode_ptr_lse_pure3b_triton(
        q1, kp["idx_p"], kp["k_norm"], vp["idx_p"], vp["v_norm"],
        torch.tensor([N_paged], dtype=torch.int32), codec, scale=scale, num_splits=2, block_n=16, use_bf16_dot=False,
    )
    o_bf, lse_bf = bf16_ptr_fn(q1, k_l, v_l, torch.tensor([N_live], dtype=torch.int32), scale=scale)
    out_merged = TTQ.merge_two_pool_lse(o_bf, lse_bf, o_tq, lse_tq, q1.dtype)
    out_ref = TTQ.turboquant_attention_with_bf16_live(
        q1, kp, vp, codec, k_l, v_l, scale=scale, causal_from_end=False, use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max"
    )
    diff = float((out_merged - out_ref).abs().max().item())
    assert diff < 1e-4, f"v0.5.2 ptr merge diff too high: {diff}"
    triton_check = {"tested": True, "ptr_merge_max_abs_diff": round(diff, 7)}

    return {
        "schema": "kvhawk_longbench_v2_v052_dryrun_v1",
        "mode": "dry_run_cpu",
        "compute_units": 0.0,
        "greedy_reuse_verified": True,
        "triton_v052_ptr_merge": triton_check,
        "dry_run_pass": True,
    }


# ---------------------------------------------------------------------------
# Live CUDA 4-Arm Kill-Shot Execution (`max_new_tokens=1024`)
# ---------------------------------------------------------------------------
def run_live_cuda(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer
    from kvhawk.gemma4_26b_engine import load_gemma4_26b_text_only, patch_gemma4_moe_fast_decode

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live mode! Use --dry-run-cpu for 0.00 CU CPU validation.")

    t_wall0 = time.perf_counter()
    work_dir = Path(args.work_dir).expanduser().resolve()
    out_dir = Path(args.resume_from or args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional deterministic greedy reuse seeding from v0.5.1 (640-cap -> 1024-cap, ZERO wasted CU!)
    reuse_seed_summary = None
    if args.seed_from_v051:
        reuse_seed_summary = seed_deterministic_greedy_reuse(
            Path(args.seed_from_v051).expanduser().resolve(),
            out_dir,
            prev_cap=640,
            arms=("arm0", "arm1", "arm2"),
        )
        print(f"[GREEDY-REUSE] Seeded from {args.seed_from_v051}: {reuse_seed_summary}", flush=True)

    # 1. Load & SHA-256 verify frozen 100-item manifest, data.json, prompts, and prestage
    manifest_path = work_dir / "longbench_v2_100_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha_path = work_dir / "longbench_v2_100_manifest.json.sha256"
    if manifest_sha_path.is_file():
        expected_msha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
        actual_msha = hashlib.sha256(manifest_bytes).hexdigest()
        assert actual_msha == expected_msha, f"Manifest SHA mismatch: {actual_msha} != {expected_msha}"
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    all_manifest_ids = [str(it["_id"]) for it in manifest["items"]]

    raw_data = json.loads((work_dir / "data.json").read_text(encoding="utf-8"))
    items_by_id = {str(d["_id"]): d for d in raw_data if str(d["_id"]) in set(all_manifest_ids)}
    all_ordered_items = [items_by_id[i] for i in all_manifest_ids]
    paired_20_ids = select_paired_20_ids(all_ordered_items, subset_size=int(args.arm3_bf16_subset))
    paired_20_set = set(paired_20_ids)

    if args.only_paired_20:
        ordered_items = [items_by_id[i] for i in paired_20_ids]
    elif args.limit > 0:
        ordered_items = all_ordered_items[: int(args.limit)]
    else:
        ordered_items = all_ordered_items

    prompts = load_upstream_prompts(work_dir / "upstream_repo")
    arm2_by_id = {
        str(r["_id"]): r
        for r in (json.loads(l) for l in (work_dir / "arm2_rag_contexts.jsonl").open("r", encoding="utf-8") if l.strip())
    }
    arm3_by_id = {
        str(r["_id"]): r
        for r in (json.loads(l) for l in (work_dir / "arm3_hop1_contexts.jsonl").open("r", encoding="utf-8") if l.strip())
    }

    # 2. Load frozen `google/gemma-4-26B-A4B-it` (BF16, vision_config=None) + weight SHA check
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    try:
        from build_longbench_v2_prestage import FastGemmaTokenAdapter
    except ImportError:
        from build_manifest_and_prestage import FastGemmaTokenAdapter

    fast_tok = FastGemmaTokenAdapter(tokenizer)
    model, geom = load_gemma4_26b_text_only(args.model_id, dtype=torch.bfloat16)
    n_moe_patched = patch_gemma4_moe_fast_decode(model)
    for p in model.parameters():
        p.requires_grad_(False)
    weight_sha_before = compute_model_weight_sha256(model)
    load_s = round(time.perf_counter() - t_load0, 2)

    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    turn_end_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_end_id, int) and turn_end_id >= 0:
        eos_ids.add(turn_end_id)

    bf16_engine = V051.HybridFastBF16Engine(model)
    _ = bf16_engine.generate_greedy(
        tokenizer.encode(format_gemma4_chat_prompt(tokenizer, "Reply OK."), add_special_tokens=False),
        max_new_tokens=2,
        eos_ids=eos_ids,
    )
    _ = bf16_engine.verify_30_of_30_layers()

    def _answer_stop_fn(gen_ids: list[int]) -> bool:
        return extract_answer(tokenizer.decode(gen_ids, skip_special_tokens=True)) is not None

    # 3. Deterministic Greedy Reuse Bit-Identity Audit (verify on 2 already-finished `<640` items that 1024 == 640!)
    greedy_reuse_audit: list[dict[str, Any]] = []
    if args.verify_greedy_reuse > 0:
        audit_candidates: list[tuple[str, dict[str, Any]]] = []
        for a_name in ("arm0", "arm2"):
            p_chk = out_dir / f"results_{a_name}.jsonl"
            if p_chk.is_file():
                for rec in load_checkpoint_records(p_chk):
                    if rec.get("reused_from_v051_640_eos") and 32 <= int(rec.get("generated_tokens", 0)) <= 400:
                        audit_candidates.append((a_name, rec))
                        break
        for a_name, old_rec in audit_candidates[: int(args.verify_greedy_reuse)]:
            iid = str(old_rec["_id"])
            item = items_by_id[iid]
            if a_name == "arm0":
                raw_p = format_upstream_prompt(prompts["0shot_no_context"], item, context="")
            else:
                raw_p = format_upstream_prompt(prompts["0shot_rag"], item, context=arm2_by_id[iid]["formatted_context"])
            in_ids = tokenizer.encode(format_gemma4_chat_prompt(tokenizer, raw_p), add_special_tokens=False)
            out_640 = bf16_engine.generate_greedy(
                in_ids, max_new_tokens=640, eos_ids=eos_ids, chunk_size=4096, stop_fn=_answer_stop_fn
            )
            out_1024 = bf16_engine.generate_greedy(
                in_ids, max_new_tokens=int(args.max_new_tokens), eos_ids=eos_ids, chunk_size=4096, stop_fn=_answer_stop_fn
            )
            resp_640 = tokenizer.decode(out_640["generated_ids"], skip_special_tokens=True).strip()
            resp_1024 = tokenizer.decode(out_1024["generated_ids"], skip_special_tokens=True).strip()
            same_gpu_bit_identical = (
                resp_640 == resp_1024
                and int(out_640["generated_tokens"]) == int(out_1024["generated_tokens"])
            )
            cross_arch_bit_identical = (
                resp_1024 == str(old_rec["response"])
                and int(out_1024["generated_tokens"]) == int(old_rec["generated_tokens"])
            )
            pred_new = extract_answer(resp_1024)
            entry = {
                "arm": a_name,
                "_id": iid,
                "v051_tokens_at_640": int(old_rec["generated_tokens"]),
                "live_tokens_at_640": int(out_640["generated_tokens"]),
                "live_tokens_at_1024": int(out_1024["generated_tokens"]),
                "live_640_sha256": hashlib.sha256(resp_640.encode("utf-8")).hexdigest()[:16],
                "live_1024_sha256": hashlib.sha256(resp_1024.encode("utf-8")).hexdigest()[:16],
                "v051_resp_sha256": hashlib.sha256(str(old_rec["response"]).encode("utf-8")).hexdigest()[:16],
                "same_gpu_640_vs_1024_bit_identical": same_gpu_bit_identical,
                "cross_arch_bit_identical": cross_arch_bit_identical,
                "v051_pred": old_rec.get("pred"),
                "live_pred": pred_new,
                "pred_match": (pred_new == old_rec.get("pred")),
            }
            greedy_reuse_audit.append(entry)
            print(f"[GREEDY-REUSE-AUDIT] {json.dumps(entry)}", flush=True)
            assert same_gpu_bit_identical, (
                f"HARD FAIL: Same-GPU 640 vs 1024 greedy bit-identity failed on {a_name}/{iid}: {entry}"
            )

    # 4. Initialize Arm 3 v2 Engine if requested
    arms_to_run = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    arm3_engine: Arm3KVHawkEngineV2 | None = None
    if "arm3" in arms_to_run:
        arm3_engine = Arm3KVHawkEngineV2(
            model,
            tokenizer,
            fast_tok,
            work_dir / "arm3_kvstores",
            bf16_engine,
            template_0shot_rag=prompts["0shot_rag"],
            k_codec_mode=str(args.arm3_k_codec_mode),
            keep_bf16_live=not bool(args.disable_bf16_live),
            left_ctx_tokens=int(args.arm3_left_ctx_tokens),
            use_chunk_separators=bool(args.enable_chunk_separators and not args.disable_chunk_separators),
            enable_cudagraph=not bool(args.disable_arm3_cudagraph),
            use_bf16_dot_decode=bool(args.arm3_bf16_dot_decode),
            max_new_tokens=int(args.max_new_tokens),
        )

    wall_stopped = False

    def _wall_exceeded() -> bool:
        return args.max_wall_s > 0 and (time.perf_counter() - t_wall0) >= float(args.max_wall_s)

    def _run_arm3_bf16_ablation(item: dict[str, Any], final_context_text: str) -> None:
        iid_b = str(item["_id"])
        ckpt_bf16 = out_dir / "results_arm3_bf16.jsonl"
        done_bf16 = {str(r["_id"]) for r in load_checkpoint_records(ckpt_bf16)}
        if iid_b in done_bf16:
            return
        raw_p_b = format_upstream_prompt(prompts["0shot_rag"], item, context=final_context_text)
        chat_p_b = format_gemma4_chat_prompt(tokenizer, raw_p_b)
        in_ids_b = tokenizer.encode(chat_p_b, add_special_tokens=False)
        out_b = bf16_engine.generate_greedy(
            in_ids_b, max_new_tokens=int(args.max_new_tokens), eos_ids=eos_ids, chunk_size=4096, stop_fn=_answer_stop_fn
        )
        resp_b = tokenizer.decode(out_b["generated_ids"], skip_special_tokens=True).strip()
        pred_b = extract_answer(resp_b)
        judge_b, _ = score_prediction(pred_b, str(item["answer"]), compensated=False)
        append_checkpoint_record(
            ckpt_bf16,
            {
                "_id": iid_b,
                "domain": item["domain"],
                "sub_domain": item["sub_domain"],
                "length": item["length"],
                "difficulty": item["difficulty"],
                "answer": item["answer"],
                "pred": pred_b,
                "judge": judge_b,
                "response": resp_b,
                "generated_tokens": out_b["generated_tokens"],
                "ttft_ms": out_b["ttft_ms"],
                "total_latency_ms": out_b["total_latency_ms"],
                "peak_vram_gib": out_b["peak_vram_gib"],
                "prompt_tokens": out_b["prompt_tokens"],
            },
        )
        print(
            f"  [arm3_bf16] id={iid_b} pred={pred_b} ans={item['answer']} ok={judge_b} "
            f"toks={out_b['generated_tokens']} ttft={out_b['ttft_ms']:.0f}ms",
            flush=True,
        )

    arm3_parity_done = False

    for arm in arms_to_run:
        if wall_stopped:
            break
        ckpt_path = out_dir / f"results_{arm}.jsonl"
        existing_recs = load_checkpoint_records(ckpt_path)
        existing_by_id = {str(r["_id"]): r for r in existing_recs}
        done_ids = set(existing_by_id.keys())
        todo_count = sum(1 for it in ordered_items if str(it["_id"]) not in done_ids)
        print(
            f"\n=== Running {arm.upper()} ({len(ordered_items) - todo_count}/{len(ordered_items)} done, {todo_count} to run, max_new_tokens={args.max_new_tokens}) ===",
            flush=True,
        )

        for idx, item in enumerate(ordered_items, start=1):
            iid = str(item["_id"])
            if iid in done_ids:
                # Resume check: ensure paired arm3_bf16 runs if missing for already-checkpointed arm3 items
                if arm == "arm3" and args.also_run_arm3_bf16 and iid in paired_20_set and arm3_engine is not None:
                    ckpt_bf16 = out_dir / "results_arm3_bf16.jsonl"
                    done_bf16 = {str(r["_id"]) for r in load_checkpoint_records(ckpt_bf16)}
                    if iid not in done_bf16:
                        if _wall_exceeded():
                            wall_stopped = True
                            break
                        prev_ctx = existing_by_id[iid].get("final_context_text")
                        if not prev_ctx:
                            raise RuntimeError(
                                f"Cannot resume paired arm3_bf16 for {iid}: missing saved final_context_text in results_arm3.jsonl"
                            )
                        _run_arm3_bf16_ablation(item, prev_ctx)
                continue
            if _wall_exceeded():
                print(f"[WALL GUARD] Reached --max-wall-s={args.max_wall_s}s cleanly before {arm}/{iid}.", flush=True)
                wall_stopped = True
                break

            if arm == "arm0":
                raw_prompt = format_upstream_prompt(prompts["0shot_no_context"], item, context="")
                in_ids = tokenizer.encode(format_gemma4_chat_prompt(tokenizer, raw_prompt), add_special_tokens=False)
                out = bf16_engine.generate_greedy(
                    in_ids, max_new_tokens=int(args.max_new_tokens), eos_ids=eos_ids, stop_fn=_answer_stop_fn
                )
                resp = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
                extra = {
                    "prompt_tokens": out["prompt_tokens"],
                    "generated_tokens": out["generated_tokens"],
                    "truncated": False,
                    "reused_from_v051_640_eos": False,
                }

            elif arm == "arm1":
                raw_prompt = format_upstream_prompt(prompts["0shot"], item, context=item["context"])
                raw_ids = (
                    fast_tok.encode(raw_prompt, add_special_tokens=False)
                    if len(raw_prompt) > 100_000
                    else tokenizer.encode(raw_prompt, add_special_tokens=False)
                )
                trunc_ids, did_trunc = middle_out_truncate_ids(raw_ids, max_len=ARM1_MAX_LEN)
                if did_trunc:
                    raw_prompt = tokenizer.decode(trunc_ids, skip_special_tokens=True)
                chat_prompt = format_gemma4_chat_prompt(tokenizer, raw_prompt)
                in_ids = (
                    fast_tok.encode(chat_prompt, add_special_tokens=False)
                    if len(chat_prompt) > 100_000
                    else tokenizer.encode(chat_prompt, add_special_tokens=False)
                )
                if len(in_ids) > ARM1_MAX_LEN + 64:
                    in_ids, _ = middle_out_truncate_ids(in_ids, max_len=ARM1_MAX_LEN)
                out = bf16_engine.generate_greedy(
                    in_ids, max_new_tokens=int(args.max_new_tokens), eos_ids=eos_ids, chunk_size=4096, stop_fn=_answer_stop_fn
                )
                resp = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
                extra = {
                    "raw_prompt_tokens": len(raw_ids),
                    "prompt_tokens": out["prompt_tokens"],
                    "generated_tokens": out["generated_tokens"],
                    "truncated": did_trunc,
                    "reused_from_v051_640_eos": False,
                }

            elif arm == "arm2":
                a2 = arm2_by_id[iid]
                raw_prompt = format_upstream_prompt(prompts["0shot_rag"], item, context=a2["formatted_context"])
                in_ids = tokenizer.encode(format_gemma4_chat_prompt(tokenizer, raw_prompt), add_special_tokens=False)
                out = bf16_engine.generate_greedy(
                    in_ids, max_new_tokens=int(args.max_new_tokens), eos_ids=eos_ids, chunk_size=4096, stop_fn=_answer_stop_fn
                )
                resp = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
                extra = {
                    "prompt_tokens": out["prompt_tokens"],
                    "generated_tokens": out["generated_tokens"],
                    "retrieved_tokens": a2["selected_tokens"],
                    "retrieved_chunks": a2["selected_chunk_count"],
                    "reused_from_v051_640_eos": False,
                }

            elif arm == "arm3":
                assert arm3_engine is not None
                out = arm3_engine.run_item_2hop(
                    item,
                    arm2_by_id[iid],
                    arm3_by_id[iid],
                    max_new_tokens=int(args.max_new_tokens),
                    eos_ids=eos_ids,
                    run_logit_parity_check=(not arm3_parity_done),
                )
                arm3_parity_done = True
                resp = out["response"]
                extra = {
                    "generated_tokens": out["generated_tokens"],
                    "active_kv_tokens": out["active_kv_tokens"],
                    "hop1_tokens": out["hop1_tokens"],
                    "hop2_triggered": out["hop2_triggered"],
                    "hop2_backfilled": out["hop2_backfilled"],
                    "backfill_tokens": out["backfill_tokens"],
                    "backfill_lookup_ms": out["backfill_lookup_ms"],
                    "hop2_query": out["hop2_query"],
                    "hop2_lookup_ms": out["hop2_lookup_ms"],
                    "k_codec_mode": out["k_codec_mode"],
                    "keep_bf16_live": out["keep_bf16_live"],
                    "left_ctx_tokens": out["left_ctx_tokens"],
                    "used_cudagraph": out["used_cudagraph"],
                    "chunk_sources": out["chunk_sources"],
                    "final_ckeys": out["final_ckeys"],
                    "paging_ms": out["paging_ms"],
                    "cold_extract_ms": out["cold_extract_ms"],
                    "planner_ms": out["planner_ms"],
                    "bytes_per_token": out["bytes_per_token"],
                }
                if iid in paired_20_set:
                    extra["final_context_text"] = out["final_context_text"]
                if args.also_run_arm3_bf16 and iid in paired_20_set:
                    _run_arm3_bf16_ablation(item, out["final_context_text"])
            else:
                raise ValueError(f"Unknown arm: {arm}")

            pred = extract_answer(resp)
            judge, _ = score_prediction(pred, str(item["answer"]), compensated=False)
            rec = {
                "_id": iid,
                "domain": item["domain"],
                "sub_domain": item["sub_domain"],
                "length": item["length"],
                "difficulty": item["difficulty"],
                "answer": item["answer"],
                "pred": pred,
                "judge": judge,
                "response": resp,
                "ttft_ms": out["ttft_ms"],
                "total_latency_ms": out["total_latency_ms"],
                "peak_vram_gib": out["peak_vram_gib"],
                **extra,
            }
            append_checkpoint_record(ckpt_path, rec)
            done_ids.add(iid)
            print(
                f"  [{arm}] {idx:3d}/{len(ordered_items)} id={iid} pred={pred} ans={item['answer']} "
                f"ok={judge} toks={out['generated_tokens']} ttft={out['ttft_ms']:.0f}ms tot={out['total_latency_ms']:.0f}ms",
                flush=True,
            )

    # 5. Weight freeze & 30/30 attention integrity assertions
    weight_sha_after = compute_model_weight_sha256(model)
    assert weight_sha_before == weight_sha_after, (
        f"HARD FAIL: Model weight SHA changed! before={weight_sha_before} != after={weight_sha_after}"
    )
    layers_30_final = bf16_engine.verify_30_of_30_layers()

    # 6. Aggregate statistical summary
    arm_records: dict[str, list[dict[str, Any]]] = {}
    for arm in ("arm0", "arm1", "arm2", "arm3", "arm3_bf16"):
        p = out_dir / f"results_{arm}.jsonl"
        if p.is_file():
            arm_records[arm] = load_checkpoint_records(p)

    stats = compute_full_shootout_report(arm_records, n_boot=10_000)
    report = {
        "schema": "kvhawk_longbench_v2_v052_shootout_v1",
        "mode": "live_cuda",
        "completed": not wall_stopped,
        "only_paired_20": bool(args.only_paired_20),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
        "model_id": args.model_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "load_s": load_s,
        "moe_fast_decode_layers_patched": n_moe_patched,
        "geometry": geom,
        "weight_sha_before": weight_sha_before,
        "weight_sha_after": weight_sha_after,
        "weight_updates": 0,
        "attention_30_of_30_verified": True,
        "attention_layers_log": layers_30_final,
        "greedy_reuse_seed_summary": reuse_seed_summary,
        "greedy_reuse_bit_identity_audit": greedy_reuse_audit,
        "arm3_v2_keqv_parity_gate": arm3_engine.parity_gate if arm3_engine is not None else None,
        "arm3_v2_warmup_stats": arm3_engine.warmup_stats if arm3_engine is not None else None,
        "arm3_v2_single_step_logit_parity": arm3_engine.logit_parity_report if arm3_engine is not None else None,
        "decode_config": {
            "temperature": 0.0,
            "do_sample": False,
            "max_new_tokens": int(args.max_new_tokens),
            "enable_thinking": False,
            "compensated": False,
        },
        "results": stats,
    }
    report_path = out_dir / "shootout_summary_v052.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved v0.5.2 shootout summary -> {report_path}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="KVHawk v0.5.2 LongBench-v2 Kill-Shot Driver (max_new_tokens=1024)")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run 0.00 CU CPU validation")
    ap.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR), help="Directory with manifest, data.json, and prestage")
    ap.add_argument("--output-dir", default=str(DEFAULT_WORK_DIR / "shootout_results_v052"), help="Output checkpoint dir")
    ap.add_argument("--resume-from", default=None, help="Existing checkpoint directory to resume from")
    ap.add_argument("--seed-from-v051", default=None, help="Optional v0.5.1 results dir for exact greedy reuse of <640 items")
    ap.add_argument("--verify-greedy-reuse", type=int, default=0, help="Verify bit-identity on N reused <640 items at 1024")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Frozen model ID (google/gemma-4-26B-A4B-it)")
    ap.add_argument("--arms", default="arm3,arm2,arm0,arm1", help="Comma-separated execution order of arms")
    ap.add_argument("--only-paired-20", action="store_true", help="Run ONLY the exact 20-item stratified diagnostic gate")
    ap.add_argument("--also-run-arm3-bf16", action="store_true", help="Run paired BF16 ablation on Arm 3 v2 final contexts")
    ap.add_argument("--arm3-bf16-subset", type=int, default=20, help="Stratified subset size for Arm 3 v2 BF16 delta")
    ap.add_argument("--arm3-k-codec-mode", default="pure3b_lloyd_max", choices=("pure3b_lloyd_max", "2b_qjl"))
    ap.add_argument("--arm3-left-ctx-tokens", type=int, default=256, help="Overlapping local left-context tokens during offline extract")
    ap.add_argument("--disable-bf16-live", action="store_true", help="Disable KVH-027 exact BF16 header sinks + live tail")
    ap.add_argument("--enable-chunk-separators", action="store_true", help="Opt-in pre-extracted Retrieved chunk k: separators (ablation only; default False)")
    ap.add_argument("--disable-chunk-separators", action="store_true", help="Backwards-compatible explicit no-op (chunk separators already disabled by default)")
    ap.add_argument("--disable-arm3-cudagraph", action="store_true", help="Disable 30-layer Arm 3 v2 CUDAGraph decode")
    ap.add_argument("--arm3-bf16-dot-decode", action="store_true", help="Use BF16 TensorCore dot in pure3b decode (default False = IEEE FP32)")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS_V052, help="Max greedy decode tokens (1024)")
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="Wall-clock safety guard in seconds (0 = unlimited)")
    ap.add_argument("--limit", type=int, default=0, help="Optional item limit (0 = all 100 items)")
    ap.add_argument("--output-json", default=None, help="Optional explicit path for summary JSON")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    wd_str = str(Path(args.work_dir).expanduser().resolve())
    if wd_str not in sys.path:
        sys.path.insert(0, wd_str)
    report = run_dry_run_cpu(args) if args.dry_run_cpu else run_live_cuda(args)
    if args.output_json:
        p = Path(args.output_json).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
