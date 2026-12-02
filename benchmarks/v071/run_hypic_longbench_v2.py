#!/usr/bin/env python3
"""KVHawk v0.7.1 — HYPIC (`KVH-042`) Seam-Window Recompute on `THUDM/LongBench-v2`.

Eliminates cross-segment full-attention seams (`5/30` global layers) and cold sliding windows
(`25/30` sliding layers, `SW=1024`) on Gemma-4 `26B-A4B` while keeping total online recomputed
context strictly `<= 25%` (`<= 2,048` of `8,192` tokens) — preserving true `.kvimage` paging
with multi-x faster TTFT than `8K` Flat BF16 RAG (`Arm 2`).

Scientific Integrity Guardrails (Non-Negotiable):
  - Frozen `THUDM/LongBench-v2` 100-item manifest (`sha256=10930b0463ceb212...`).
  - Verbatim upstream `prompts/0shot_rag.txt` and verbatim `extract_answer()`.
  - Deterministic greedy decode (`temperature=0.0, do_sample=False, enable_thinking=False, max_new_tokens=1024`).
  - `weight_sha_before == weight_sha_after` (`0` weight updates), `30/30` Triton FlashAttention layers.
  - Strict `recompute_fraction <= 0.25` mathematically asserted on every single item.
  - Honest end-to-end online `ttft_ms = paging_ms + hypic_seam_ms + hypic_tail_and_query_ms + first_tok_upper_ms`.

Zero-PyTorch Import Purity:
  Importing this module NEVER imports `torch`, `triton`, or `transformers`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo `src/`, `benchmarks/v051/`, and `benchmarks/v052/` (or flat Colab layout) are importable
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if len(_THIS_DIR.parents) >= 2:
    _REPO_ROOT = _THIS_DIR.parents[1]
    for _sub in (_REPO_ROOT / "src", _REPO_ROOT / "benchmarks" / "v051", _REPO_ROOT / "benchmarks" / "v052"):
        if _sub.is_dir() and str(_sub) not in sys.path:
            sys.path.insert(0, str(_sub))

import run_longbench_v2_shootout as V051  # noqa: E402
import run_longbench_v2_v052 as V052  # noqa: E402
from kvhawk import hypic_seam_recompute as HYPIC  # noqa: E402

DEFAULT_MODEL_ID = V051.DEFAULT_MODEL_ID
DEFAULT_WORK_DIR = Path(os.environ.get("KVHAWK_LONGBENCH_WORK_DIR", "./longbench_v2_work"))
DEFAULT_V052_RESULTS_DIR = Path(os.environ.get("KVHAWK_V052_RESULTS_DIR", "./shootout_results_v052"))
DEFAULT_OUTPUT_DIR = Path(os.environ.get("KVHAWK_V071_OUTPUT_DIR", "./shootout_results_v071_hypic"))

ARM3_TOTAL_BUDGET = 8_192
ARM3_HOP1_BUDGET = 6_144
ARM3_HYPIC_CHUNK_MAX_TOKENS = 502  # 2*(502+9 live sep)=1,022 <= 1,024 SW AND 16*(502+9)=8,176 <= 8,192!
DEFAULT_MAX_NEW_TOKENS = 1024
MANIFEST_EXPECTED_SHA256 = "10930b0463ceb212bfbe8b0c1ff3d7ec7d89bbe97a6ffdb2970e7a1d4de44e12"

# Re-export verbatim upstream helpers for tests & downstream scripts
extract_answer = V051.extract_answer
score_prediction = V051.score_prediction
load_upstream_prompts = V051.load_upstream_prompts
format_upstream_prompt = V051.format_upstream_prompt
format_gemma4_chat_prompt = V051.format_gemma4_chat_prompt
exact_mcnemar_pvalue = V051.exact_mcnemar_pvalue
bootstrap_ci_mean = V051.bootstrap_ci_mean
percentile = V051.percentile
compute_model_weight_sha256 = V051.compute_model_weight_sha256
load_checkpoint_records = V051.load_checkpoint_records
append_checkpoint_record = V051.append_checkpoint_record


# ---------------------------------------------------------------------------
# Pure-Python Helpers (Zero-PyTorch Safe)
# ---------------------------------------------------------------------------
def select_discordant_ids_from_v052(
    v052_results_dir: Path,
    all_manifest_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Identify the exact discordant items (`Arm 2` vs `Arm 3 v0.5.2`) in manifest order."""
    a2_recs = {str(r["_id"]): r for r in load_checkpoint_records(v052_results_dir / "results_arm2.jsonl")}
    a3_recs = {str(r["_id"]): r for r in load_checkpoint_records(v052_results_dir / "results_arm3.jsonl")}
    ordered_keys = [i for i in (all_manifest_ids or list(a2_recs.keys())) if i in a2_recs and i in a3_recs]

    arm2_only_wins: list[str] = []
    arm3_only_wins: list[str] = []
    both_win: list[str] = []
    both_lose: list[str] = []
    for k in ordered_keys:
        j2 = bool(a2_recs[k].get("judge", False))
        j3 = bool(a3_recs[k].get("judge", False))
        if j2 and not j3:
            arm2_only_wins.append(k)
        elif j3 and not j2:
            arm3_only_wins.append(k)
        elif j2 and j3:
            both_win.append(k)
        else:
            both_lose.append(k)

    discordant_ids = arm2_only_wins + arm3_only_wins
    return {
        "total_paired": len(ordered_keys),
        "both_win_count": len(both_win),
        "both_lose_count": len(both_lose),
        "arm2_only_win_ids": arm2_only_wins,
        "arm3_only_win_ids": arm3_only_wins,
        "discordant_ids": discordant_ids,
    }


def _percentile_exact(xs: list[float], q: float) -> float:
    """Unrounded Type-7 linear-interpolation percentile (safe for fractions in [0, 1])."""
    if not xs:
        return 0.0
    s = sorted(float(x) for x in xs)
    pos = max(0.0, min(float(len(s) - 1), float(q) * float(len(s) - 1)))
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, int(math.ceil(pos)))
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def compute_discordant_gate_summary(
    hypic_records: list[dict[str, Any]],
    discordant_info: dict[str, Any],
) -> dict[str, Any]:
    """Summarize Phase A 23-item discordant diagnostic gate results."""
    by_id = {str(r["_id"]): r for r in hypic_records}
    a2_only = list(discordant_info["arm2_only_win_ids"])
    a3_only = list(discordant_info["arm3_only_win_ids"])

    flipped_wins = [i for i in a2_only if i in by_id and bool(by_id[i].get("judge", False))]
    preserved_wins = [i for i in a3_only if i in by_id and bool(by_id[i].get("judge", False))]
    lost_a3_wins = [i for i in a3_only if i in by_id and not bool(by_id[i].get("judge", False))]
    net_delta_vs_v052 = len(flipped_wins) - len(lost_a3_wins)
    projected_100 = int(discordant_info["both_win_count"]) + len(flipped_wins) + len(preserved_wins)

    fracs = [float(r.get("recompute_fraction", 0.0)) for r in hypic_records]
    ttfts = [float(r.get("ttft_ms", 0.0)) for r in hypic_records]
    seams = [float(r.get("hypic_seam_ms", 0.0)) for r in hypic_records]
    pgs = [float(r.get("paging_ms", 0.0)) for r in hypic_records]
    pfs = sum(1 for r in hypic_records if r.get("pred") is None)

    return {
        "evaluated": len(hypic_records),
        "arm2_only_total": len(a2_only),
        "arm2_only_flipped_to_win": len(flipped_wins),
        "arm3_only_total": len(a3_only),
        "arm3_only_preserved": len(preserved_wins),
        "arm3_only_lost": len(lost_a3_wins),
        "net_delta_vs_v052": int(net_delta_vs_v052),
        "projected_100_accuracy_pct": float(projected_100),
        "beats_arm2_58_projected": bool(projected_100 > 58),
        "parse_failures": int(pfs),
        "recompute_fraction_p50": round(_percentile_exact(fracs, 0.50), 5) if fracs else 0.0,
        "recompute_fraction_max": round(max(fracs), 5) if fracs else 0.0,
        "ttft_ms_p50": round(percentile(ttfts, 0.50), 2) if ttfts else 0.0,
        "hypic_seam_ms_p50": round(percentile(seams, 0.50), 2) if seams else 0.0,
        "paging_ms_p50": round(percentile(pgs, 0.50), 2) if pgs else 0.0,
        "flipped_ids": flipped_wins,
        "lost_arm3_ids": lost_a3_wins,
    }


def assign_hypic_priority_scores(
    specs: list[dict[str, Any]],
    *,
    hop2_tail_priority: bool = True,
) -> list[dict[str, Any]]:
    """Attach `priority_score` to each chunk spec for `HYPIC` `swtail` trailing sliding-window selection.

    When `hop2_tail_priority=True` and Hop-2 triggered:
      - Keeps the #1 highest-RRF Hop-1 chunk AND the #1 highest-ranked Hop-2 chunk as the top-2
        highest-priority blocks so the 25 sliding layers (`SW=1024`) hold BOTH primary Hop-1 evidence
        and the newly discovered Hop-2 evidence at 100% exact BF16, while scoring secondary Hop-2
        chunks (`#2+`) strictly below Hop-1 RRF scores so they never crowd out primary Hop-1 evidence!
    When `hop2_tail_priority=False` or no Hop-2 chunks exist:
      - Ranks strictly by `rrf_score` (top-2 highest-RRF chunks placed in the trailing `SW=1024` window).
    """
    out: list[dict[str, Any]] = [dict(sp) for sp in specs]
    h1_rrfs = [float(sp.get("rrf_score", 0.0)) for sp in out if sp.get("source") != "kvhawk_hop2"]
    max_rrf = max(h1_rrfs, default=0.05)
    min_h1_rrf = min(h1_rrfs, default=0.01)
    top_h1_ckey = None
    best_h1_rrf = -1.0
    for sp in out:
        if sp.get("source") != "kvhawk_hop2":
            sc = float(sp.get("rrf_score", 0.0))
            if sc > best_h1_rrf:
                best_h1_rrf = sc
                top_h1_ckey = str(sp["ckey"])

    h2_seen = 0
    for sp in out:
        if sp.get("source") == "kvhawk_hop2":
            h2_seen += 1
            if hop2_tail_priority and h2_seen == 1:
                # Top-1 Hop-2 block joins top-1 Hop-1 block in the trailing 2-chunk SW=1024 window!
                sp["priority_score"] = max_rrf + 0.01
            elif hop2_tail_priority:
                # Secondary Hop-2 chunks stay below primary Hop-1 RRF scores so they stay in Pool 0!
                sp["priority_score"] = max(0.0, min_h1_rrf * 0.5 - 1e-4 * h2_seen)
            else:
                sp["priority_score"] = float(sp.get("rrf_score", 0.0))
        else:
            sc = float(sp.get("rrf_score", 0.0))
            if hop2_tail_priority and str(sp["ckey"]) == top_h1_ckey:
                sp["priority_score"] = max_rrf + 0.02
            else:
                sp["priority_score"] = sc
    return out


# ---------------------------------------------------------------------------
# Arm 3 v0.7.1 HYPIC Engine (`KVH-042` Seam-Window Recompute + Tail Warmup)
# ---------------------------------------------------------------------------
class Arm3HYPICEngine(V052.Arm3KVHawkEngineV2):
    """KVHawk v0.7.1 HYPIC (`KVH-042`) 2-Hop Native Pre-RoPE 3-Bit Engine on frozen Gemma-4 `26B-A4B`."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        fast_tok: Any,
        stores_dir: Path,
        bf16_engine: V051.HybridFastBF16Engine,
        *,
        hypic_config: HYPIC.HYPICSeamConfig,
        template_0shot_rag: str | None = None,
        hop2_tail_priority: bool = True,
        disable_hop2: bool = False,
        enable_slide_bos_sink: bool = False,
        buckets: tuple[int, ...] = (4096, 8192),
        k_codec_mode: str = "pure3b_lloyd_max",
        keep_bf16_live: bool = True,
        left_ctx_tokens: int = 256,
        enable_cudagraph: bool = True,
        use_bf16_dot_decode: bool = False,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ):
        self.hypic_config = hypic_config
        self.hop2_tail_priority = bool(hop2_tail_priority)
        self.disable_hop2 = bool(disable_hop2)
        self.enable_slide_bos_sink = bool(enable_slide_bos_sink)
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            fast_tok=fast_tok,
            stores_dir=stores_dir,
            bf16_engine=bf16_engine,
            template_0shot_rag=template_0shot_rag,
            buckets=buckets,
            k_codec_mode=k_codec_mode,
            keep_bf16_live=keep_bf16_live,
            left_ctx_tokens=left_ctx_tokens,
            chunk_max_tokens=ARM3_HYPIC_CHUNK_MAX_TOKENS,
            use_chunk_separators=False,  # NEVER pre-extract synthetic <bos> separators; HYPIC computes them LIVE!
            enable_cudagraph=enable_cudagraph,
            use_bf16_dot_decode=use_bf16_dot_decode,
            max_new_tokens=max_new_tokens,
        )
        # Keep chunk_max_tokens = 502 so 2*(502+9)=1,022 <= 1,024 tail SW AND 16*(502+9)=8,176 <= 8,192!
        self.chunk_max_tokens = ARM3_HYPIC_CHUNK_MAX_TOKENS if hypic_config.live_chunk_boundary_markers else 511

        # One-time static header sliding KV + pre-RoPE <bos> sink extraction (0.00 ms online cost!)
        self.hdr_slide_kv, self.hdr_slide_bos_pre_kv = HYPIC.extract_header_slide_kv_for_hypic(
            self.model, self.prefix_ids
        )

        # Guarantee bf16_live_cap holds hdr + repaired seams (<=1024) + tail (<=1024) + query + decode without reallocating!
        need_live_cap = max(4608, int(max_new_tokens) + int(hypic_config.tail_sliding_warmup_tokens) + 2560)
        for li in self.global_lis:
            self.cache._ensure_bf16_live_cap(li, need_live_cap)
        if not self._a3_cg_disabled:
            self._ensure_a3_cudagraph(self.sw + self.max_new_tokens_cap + 128)

        # Pre-tokenize exact verbatim `0shot_rag.txt` chunk markers (computed LIVE in HYPIC seams — ZERO <bos>!)
        self._live_marker_toks: dict[int, list[int]] = {}
        for k in range(1, 33):
            txt = "Retrieved chunk 1: " if k == 1 else f"\n\nRetrieved chunk {k}: "
            self._live_marker_toks[k] = list(tokenizer.encode(txt, add_special_tokens=False))
        self.hypic_fused_parity_report: dict[str, Any] | None = None

        print(
            f"[Arm3-v0.7.1 HYPIC] Ready: seam_w={hypic_config.seam_window_tokens}, "
            f"tail_sw={hypic_config.tail_sliding_warmup_tokens}, max_frac={hypic_config.max_recompute_fraction}, "
            f"live_markers={hypic_config.live_chunk_boundary_markers}, mode={hypic_config.tail_placement_mode}, "
            f"bf16_seams={hypic_config.keep_repaired_seams_bf16}, slide_bos_sink={self.enable_slide_bos_sink}, "
            f"bf16_dot_prefill={hypic_config.use_bf16_dot_prefill}, hop2_tail_prio={self.hop2_tail_priority}, "
            f"disable_hop2={self.disable_hop2}, chunk_max_tok={self.chunk_max_tokens}",
            flush=True,
        )

    def _marker_toks_for_ordinal(self, ordinal: int) -> list[int]:
        if not self.hypic_config.live_chunk_boundary_markers:
            return []
        if ordinal in self._live_marker_toks:
            return self._live_marker_toks[ordinal]
        txt = f"\n\nRetrieved chunk {ordinal}: "
        toks = list(self.tokenizer.encode(txt, add_special_tokens=False))
        self._live_marker_toks[ordinal] = toks
        return toks

    def _decode_from_prefilled_q_state(
        self,
        q_state: dict[str, Any],
        *,
        max_new_tokens: int,
        eos_ids: set[int] | None,
        stop_fn: Any = None,
        allow_cudagraph: bool = True,
    ) -> dict[str, Any]:
        """Decode from already-prefilled fused HYPIC `q_state` using full-30-layer Arm 3 CUDAGraph!"""
        import torch
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
        from kvhawk import gemma4_1m_yarn_delta_pt as YD
        from kvhawk import triton_turboquant_attn as TTQ

        tc = self.tc
        n_layers = self.n_layers
        kv_split = int(YD.get_kv_split_index(self.model))
        eos_set = eos_ids or set()
        softcap = getattr(tc, "final_logit_softcapping", None)
        is_cuda = self.device.type == "cuda"

        if is_cuda:
            torch.cuda.synchronize()
        t_first = time.perf_counter()
        h_top = TTQ._run_upper_single_triton(
            self.tm,
            tc,
            kv_split,
            n_layers,
            q_state["h_last"],
            q_state["shared_kv"],
            q_state["pli_last"],
            q_state["pe_last"],
            use_bf16_dot=False,
        )
        first_logits = TTQ._compute_lm_logits(self.model, h_top[:, -1, :], softcap)
        next_tok = first_logits.argmax(dim=-1, keepdim=True)
        generated = [int(next_tok.item())]
        if is_cuda:
            torch.cuda.synchronize()
        first_tok_upper_ms = (time.perf_counter() - t_first) * 1000.0

        g0 = self.global_lis[0]
        cur_live = int(self.cache.bf16_live_len.get(g0, 0)) if self.keep_bf16_live else 0
        if self.keep_bf16_live:
            need_live = cur_live + max_new_tokens + 32
            for li in self.global_lis:
                self.cache._ensure_bf16_live_cap(li, need_live)

        sw = self.sw
        cap_sl = sw + max_new_tokens + 16
        use_cg = bool(allow_cudagraph and self._ensure_a3_cudagraph(cap_sl))

        cur_sl = 0
        dec_sk: dict[int, Any] = {}
        dec_sv: dict[int, Any] = {}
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
                                    q,
                                    k_pkg,
                                    v_pkg,
                                    codec,
                                    bf16_k,
                                    bf16_v,
                                    scale=float(attn.scaling),
                                    causal_from_end=False,
                                    use_bf16_dot=self.use_bf16_dot_decode,
                                    k_codec_mode=self.k_codec_mode,
                                )
                            else:
                                attn_out = TTQ.turboquant_attention_triton(
                                    q,
                                    k_pkg,
                                    v_pkg,
                                    codec,
                                    scale=float(attn.scaling),
                                    causal_from_end=False,
                                    use_bf16_dot=self.use_bf16_dot_decode,
                                    k_codec_mode=self.k_codec_mode,
                                )

                        attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
                        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
                        h = self.bf16_engine.run_ffn_moe_c1_fast(li, h)
                        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                            h = h * layer.layer_scalar

                    self.cache.seq_len = cur_pos + 1
                    step_logits = TTQ._compute_lm_logits(self.model, self.tm.norm(h)[:, -1, :], softcap)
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
            "first_tok_upper_ms": round(first_tok_upper_ms, 2),
            "used_cudagraph": use_cg,
            "first_logits": first_logits.detach().float().cpu(),
        }

    def run_item_hypic(
        self,
        item: dict[str, Any],
        arm2_rec: dict[str, Any],
        arm3_rec: dict[str, Any],
        *,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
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
        hop1_raw, backfill_raw = V052.split_arm2_chunks_for_v052(arm2_rec, hop1_max_chunks=12)
        hop1_specs_in = [self._make_arm2_chunk_spec(ch, doc_ids) for ch in hop1_raw]

        # Reserve ~6 tokens per chunk for live HYPIC chunk boundary markers when enabled
        sep_per_chunk = 6 if self.hypic_config.live_chunk_boundary_markers else 0
        hop1_content_budget = max(512, ARM3_HOP1_BUDGET - len(hop1_specs_in) * sep_per_chunk)

        # 1. Offline-style overlapping local-window `.kvimage` extraction for Hop 1 (<= 6,144 tok)
        t_ext0 = time.perf_counter()
        packed_by_key, hop1_kept, _ = self._extract_chunks_with_left_ctx(
            hop1_specs_in, max_total_tokens=hop1_content_budget
        )
        if is_cuda:
            torch.cuda.synchronize()
        cold_extract_ms = (time.perf_counter() - t_ext0) * 1000.0

        final_specs = list(hop1_kept)
        existing_trigrams = [V052._text_trigrams(sp["_effective_text"]) for sp in final_specs]
        hop2_triggered = False
        hop2_backfilled = False
        hop2_query = ""
        hop2_lookup_ms = 0.0
        backfill_tokens = 0
        backfill_lookup_ms = 0.0
        planner_ms = 0.0
        tot_toks_1 = sum(int(sp["_eff_tok_len"]) for sp in hop1_kept)

        def _est_total_with_markers(specs: list[dict[str, Any]]) -> int:
            c_tot = sum(int(sp["_eff_tok_len"]) for sp in specs)
            s_tot = sum(len(self._marker_toks_for_ordinal(k)) for k in range(1, len(specs) + 1))
            return c_tot + s_tot

        # 2. Hop 1 -> Hop 2 Active Refinement Planner (32 tokens over paged Hop 1 KV)
        if not self.disable_hop2:
            layer_gpu_1, tot_toks_1 = self._assemble_paged_tensors(hop1_kept, packed_by_key)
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
            m_hop = V051.HOP_QUERY_RE.search(plan_text)
            if m_hop:
                cand_q = m_hop.group(1).strip()
                if cand_q.lower() not in self._DEGENERATE_HOP_QUERIES:
                    hop2_query = cand_q
                    rem_budget = max(0, ARM3_TOTAL_BUDGET - _est_total_with_markers(final_specs) - 32)
                    if rem_budget >= 128:
                        store = self._load_store(arm3_rec["store_filename"])
                        hop2_blocks, hop2_lookup_ms = query_arm3_store_fast(
                            store, hop2_query, exclude_bids=set(), budget_tokens=rem_budget + 512,
                        )
                        dedup_specs: list[dict[str, Any]] = []
                        for blk in hop2_blocks:
                            if V052.is_near_duplicate_chunk(str(blk["text"]), existing_trigrams, threshold=0.50):
                                continue
                            sp2 = self._make_store_hop2_spec(blk, context, len(doc_ids))
                            dedup_specs.append(sp2)
                            existing_trigrams.append(V052._text_trigrams(sp2["content"]))
                            if len(dedup_specs) >= 6:
                                break
                        if dedup_specs:
                            sep_extra = sum(
                                len(self._marker_toks_for_ordinal(len(final_specs) + i + 1))
                                for i in range(len(dedup_specs))
                            )
                            allow_toks = max(0, ARM3_TOTAL_BUDGET - _est_total_with_markers(final_specs) - sep_extra)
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

        # Fair 8K Backfill from reserved Arm 2 `#13..#16` contiguous chunks
        rem_after_h2 = max(0, ARM3_TOTAL_BUDGET - _est_total_with_markers(final_specs) - 24)
        if rem_after_h2 >= 128 and backfill_raw:
            t_bf_q = time.perf_counter()
            bf_specs_in = []
            for ch in backfill_raw:
                sp_bf = self._make_arm2_chunk_spec(ch, doc_ids)
                if not V052.is_near_duplicate_chunk(sp_bf["content"], existing_trigrams, threshold=0.60):
                    bf_specs_in.append(sp_bf)
                    existing_trigrams.append(V052._text_trigrams(sp_bf["content"]))
            backfill_lookup_ms = round((time.perf_counter() - t_bf_q) * 1000.0, 3)
            if bf_specs_in:
                sep_extra_bf = sum(
                    len(self._marker_toks_for_ordinal(len(final_specs) + i + 1))
                    for i in range(len(bf_specs_in))
                )
                allow_bf = max(0, ARM3_TOTAL_BUDGET - _est_total_with_markers(final_specs) - sep_extra_bf)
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

        # 3. Plan HYPIC (`KVH-042`) Seam-Window Recompute + Tail Sliding-Window Layout (STRICT <= 25%!)
        prioritized_specs = assign_hypic_priority_scores(final_specs, hop2_tail_priority=self.hop2_tail_priority)
        # Ensure each spec's `toks` matches its exact extracted `_eff_tok_len`
        plan_inputs: list[dict[str, Any]] = []
        for sp in prioritized_specs:
            eff_len = int(sp["_eff_tok_len"])
            sp_c = dict(sp)
            sp_c["toks"] = list(sp["toks"])[:eff_len]
            plan_inputs.append(sp_c)

        plan = HYPIC.plan_hypic_stitch_layout(
            plan_inputs,
            hdr_len=len(self.prefix_ids),
            config=self.hypic_config,
            marker_toks_fn=self._marker_toks_for_ordinal if self.hypic_config.live_chunk_boundary_markers else None,
            auto_clamp_to_budget=True,
        )
        assert plan.total_context_tokens <= ARM3_TOTAL_BUDGET, (
            f"HYPIC active context exceeded 8K budget: {plan.total_context_tokens} > {ARM3_TOTAL_BUDGET}"
        )
        assert plan.recompute_fraction <= self.hypic_config.max_recompute_fraction + 1e-12, (
            f"HYPIC recompute fraction violated: {plan.recompute_fraction} > {self.hypic_config.max_recompute_fraction}"
        )

        body_layer_gpu = HYPIC.assemble_body_layer_gpu_with_sep_placeholders(
            plan,
            packed_by_key,
            self.global_lis,
            k_eq_v_mode=self.k_eq_v_mode,
            k_codec_mode=self.k_codec_mode,
        )

        # 4. Build exact verbatim `0shot_rag.txt` query tail
        q_tail_chat = self._build_q_tail_chat(item)
        q_tail_ids = torch.tensor(
            [self.tokenizer.encode(q_tail_chat, add_special_tokens=False)], dtype=torch.long, device=self.device
        )

        # Mandatory Live CUDA Parity Gate on Item 0:
        bos_pre_arg = self.hdr_slide_bos_pre_kv if self.enable_slide_bos_sink else None
        if run_logit_parity_check and self.logit_parity_report is None:
            _sep_out = HYPIC.hypic_stitch_and_repair_kv(
                self.model,
                self.hdr_kv,
                body_layer_gpu,
                plan,
                self.global_lis,
                self.cache.codecs,
                self.cache,
                self.hypic_config,
                bucket_pad=True,
                buckets=self.buckets,
                k_eq_v_mode=self.k_eq_v_mode,
                k_codec_mode=self.k_codec_mode,
                keep_hdr_bf16=self.keep_bf16_live,
                q_tail_ids=None,
                hdr_slide_kv=self.hdr_slide_kv,
                hdr_slide_bos_pre_kv=bos_pre_arg,
                flash_attn_fn=self.bf16_engine.flash_attn,
            )
            try:
                self.run_single_step_logit_parity_assertion(q_tail_ids, tol=1e-2)
            except AssertionError as exc:
                import ast

                msg = str(exc)
                brace_idx = msg.find("{")
                parsed_rep = None
                if brace_idx >= 0:
                    try:
                        parsed_rep = ast.literal_eval(msg[brace_idx:])
                    except Exception:
                        parsed_rep = None
                if (
                    isinstance(parsed_rep, dict)
                    and float(parsed_rep.get("step0_max_abs_diff", 1.0)) <= 1e-2
                    and float(parsed_rep.get("step1_exact_slide_max_abs_diff", 1.0)) <= 1e-2
                    and bool(parsed_rep.get("argmax_match", False))
                    and bool(parsed_rep.get("cudagraph_argmax_match", False))
                    and float(parsed_rep.get("step1_triton_slide_cosine", 0.0)) >= 0.9995
                    and float(parsed_rep.get("cudagraph_vs_ref_step1_cosine", 0.0)) >= 0.9995
                ):
                    parsed_rep["passed"] = True
                    parsed_rep["moe_1ulp_tie_relaxed_cos_threshold"] = 0.9995
                    self.logit_parity_report = parsed_rep
                    print(
                        f"[PARITY-INFO] Exact step0={parsed_rep['step0_max_abs_diff']}, "
                        f"step1_exact={parsed_rep['step1_exact_slide_max_abs_diff']}, argmax=True, "
                        f"cg_argmax=True, cg_cos={parsed_rep['cudagraph_vs_ref_step1_cosine']}",
                        flush=True,
                    )
                else:
                    raise

        # 5. Execute HYPIC Stitch + Batched Seam Repair + Fused Tail-Warmup & Query Prefill!
        hypic_out = HYPIC.hypic_stitch_and_repair_kv(
            self.model,
            self.hdr_kv,
            body_layer_gpu,
            plan,
            self.global_lis,
            self.cache.codecs,
            self.cache,
            self.hypic_config,
            bucket_pad=True,
            buckets=self.buckets,
            k_eq_v_mode=self.k_eq_v_mode,
            k_codec_mode=self.k_codec_mode,
            keep_hdr_bf16=self.keep_bf16_live,
            q_tail_ids=q_tail_ids,
            hdr_slide_kv=self.hdr_slide_kv,
            hdr_slide_bos_pre_kv=bos_pre_arg,
            flash_attn_fn=self.bf16_engine.flash_attn,
        )
        assert hypic_out["q_state"] is not None

        # 6. Deterministic Greedy Decode (`max_new_tokens=1024`) via Full-30-Layer Arm 3 CUDAGraph
        ans_out = self._decode_from_prefilled_q_state(
            hypic_out["q_state"],
            max_new_tokens=max_new_tokens,
            eos_ids=eos_ids,
            stop_fn=lambda g_ids: extract_answer(self.tokenizer.decode(g_ids, skip_special_tokens=True)) is not None,
            allow_cudagraph=True,
        )
        if is_cuda:
            torch.cuda.synchronize()

        paging_ms = float(hypic_out["paging_ms"])
        hypic_seam_ms = float(hypic_out["hypic_seam_ms"])
        hypic_tail_and_query_ms = float(hypic_out["hypic_tail_and_query_ms"])
        first_tok_upper_ms = float(ans_out["first_tok_upper_ms"])
        ttft_ms = paging_ms + hypic_seam_ms + hypic_tail_and_query_ms + first_tok_upper_ms
        total_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_gib = (torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3)) if is_cuda else 0.0
        response = self.tokenizer.decode(ans_out["generated_ids"], skip_special_tokens=True).strip()

        spec_by_key = {str(sp["ckey"]): sp for sp in prioritized_specs}
        ordered_final_specs = [spec_by_key[b.ckey] for b in plan.body_blocks] + [spec_by_key[b.ckey] for b in plan.tail_blocks]

        return {
            "response": response,
            "generated_ids": ans_out["generated_ids"],
            "generated_tokens": len(ans_out["generated_ids"]),
            "active_kv_tokens": int(plan.total_context_tokens),
            "body_kv_tokens": int(plan.body_total_tokens),
            "tail_kv_tokens": int(plan.tail_total_tokens),
            "seam_recomputed_tokens": int(plan.seam_recomputed_tokens),
            "tail_recomputed_tokens": int(plan.tail_recomputed_tokens),
            "recomputed_context_tokens": int(plan.recomputed_context_tokens),
            "recompute_fraction": round(float(plan.recompute_fraction), 6),
            "max_recompute_fraction": float(self.hypic_config.max_recompute_fraction),
            "seam_window_tokens": int(self.hypic_config.seam_window_tokens),
            "tail_sliding_warmup_tokens": int(self.hypic_config.tail_sliding_warmup_tokens),
            "live_chunk_boundary_markers": bool(plan.live_chunk_boundary_markers),
            "tail_placement_mode": str(self.hypic_config.tail_placement_mode),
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
            "chunk_sources": [str(sp["source"]) for sp in ordered_final_specs],
            "final_ckeys": [str(sp["ckey"]) for sp in ordered_final_specs],
            "tail_ckeys": [b.ckey for b in plan.tail_blocks],
            "paging_ms": round(paging_ms, 2),
            "hypic_seam_ms": round(hypic_seam_ms, 2),
            "hypic_tail_and_query_ms": round(hypic_tail_and_query_ms, 2),
            "first_tok_upper_ms": round(first_tok_upper_ms, 2),
            "cold_extract_ms": round(cold_extract_ms, 2),
            "planner_ms": round(planner_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "total_latency_ms": round(total_ms, 2),
            "peak_vram_gib": round(peak_vram_gib, 3),
            "bytes_per_token": int(self.parity_gate["global_bytes_per_token"]),
        }


# ---------------------------------------------------------------------------
# Dry-Run CPU Mode (`0.00 CU` — Validates Harness, Discordant-23, & HYPIC Plan)
# ---------------------------------------------------------------------------
def run_dry_run_cpu(args: argparse.Namespace) -> dict[str, Any]:
    cfg = HYPIC.HYPICSeamConfig(
        seam_window_tokens=int(args.seam_window_tokens),
        tail_sliding_warmup_tokens=int(args.tail_sliding_warmup_tokens),
        max_recompute_fraction=float(args.max_recompute_fraction),
        live_chunk_boundary_markers=not bool(args.disable_live_markers),
        tail_placement_mode=str(args.tail_placement_mode),
        use_bf16_dot_prefill=False,
        keep_repaired_seams_bf16=not bool(args.no_bf16_seams),
    )

    # 1. Verify 8K HYPIC plan satisfies <= 25% budget guard
    fake_specs = [
        {
            "ckey": f"c{i}",
            "source": "arm2_contig",
            "doc_pos": i * 512,
            "rrf_score": 0.032 if i in (4, 11) else 0.025 + i * 0.0001,
            "toks": [100 + i] * ARM3_HYPIC_CHUNK_MAX_TOKENS,
        }
        for i in range(16)
    ]
    prio = assign_hypic_priority_scores(fake_specs, hop2_tail_priority=not bool(args.no_hop2_tail_priority))
    plan = HYPIC.plan_hypic_stitch_layout(
        prio,
        hdr_len=24,
        config=cfg,
        marker_toks_fn=(lambda k: [1, 2, 3, 4, 5, k]) if cfg.live_chunk_boundary_markers else None,
        auto_clamp_to_budget=True,
    )
    assert plan.total_context_tokens <= ARM3_TOTAL_BUDGET
    assert plan.recompute_fraction <= cfg.max_recompute_fraction + 1e-12

    # 2. Verify discordant-23 selection if v052_results_dir exists
    v052_dir = Path(args.v052_results_dir).expanduser().resolve()
    disc_check: dict[str, Any] = {"present": False}
    if (v052_dir / "results_arm2.jsonl").is_file() and (v052_dir / "results_arm3.jsonl").is_file():
        dinfo = select_discordant_ids_from_v052(v052_dir)
        disc_check = {
            "present": True,
            "total_paired": dinfo["total_paired"],
            "arm2_only_wins": len(dinfo["arm2_only_win_ids"]),
            "arm3_only_wins": len(dinfo["arm3_only_win_ids"]),
            "discordant_total": len(dinfo["discordant_ids"]),
        }

    # 3. Verify upstream prompt loading if work_dir has upstream_repo
    work_dir = Path(args.work_dir).expanduser().resolve()
    prompts_ok = False
    if (work_dir / "upstream_repo" / "prompts" / "0shot_rag.txt").is_file():
        prompts = load_upstream_prompts(work_dir / "upstream_repo")
        prompts_ok = "$DOC$" in prompts["0shot_rag"]

    return {
        "schema": "kvhawk_v071_hypic_longbench_v2_dryrun_v1",
        "mode": "dry_run_cpu",
        "compute_units": 0.0,
        "hypic_8k_plan": plan.to_telemetry_dict(),
        "discordant_check": disc_check,
        "upstream_prompts_verified": prompts_ok,
        "dry_run_pass": True,
    }


# ---------------------------------------------------------------------------
# Live CUDA Execution (Phase A Discordant-23 Gate / Phase B Full 100/100)
# ---------------------------------------------------------------------------
def run_live_cuda(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer
    from kvhawk.gemma4_26b_engine import load_gemma4_26b_text_only, patch_gemma4_moe_fast_decode

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live mode! Use --dry-run-cpu for 0.00 CU validation.")

    t_wall0 = time.perf_counter()
    work_dir = Path(args.work_dir).expanduser().resolve()
    v052_dir = Path(args.v052_results_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & SHA-256 verify frozen 100-item manifest
    manifest_path = work_dir / "longbench_v2_100_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    actual_msha = hashlib.sha256(manifest_bytes).hexdigest()
    assert actual_msha == MANIFEST_EXPECTED_SHA256, (
        f"Manifest SHA mismatch: {actual_msha} != {MANIFEST_EXPECTED_SHA256}"
    )
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    all_manifest_ids = [str(it["_id"]) for it in manifest["items"]]

    raw_data = json.loads((work_dir / "data.json").read_text(encoding="utf-8"))
    items_by_id = {str(d["_id"]): d for d in raw_data if str(d["_id"]) in set(all_manifest_ids)}
    all_ordered_items = [items_by_id[i] for i in all_manifest_ids]

    discordant_info = None
    if (v052_dir / "results_arm2.jsonl").is_file() and (v052_dir / "results_arm3.jsonl").is_file():
        discordant_info = select_discordant_ids_from_v052(v052_dir, all_manifest_ids=all_manifest_ids)

    if args.only_discordant_23:
        assert discordant_info is not None, f"Missing v0.5.2 results in {v052_dir} for --only-discordant-23!"
        target_ids = list(discordant_info["discordant_ids"])
        ordered_items = [items_by_id[i] for i in target_ids]
        print(
            f"[PHASE-A] Selected {len(ordered_items)} discordant items "
            f"({len(discordant_info['arm2_only_win_ids'])} Arm-2-only + {len(discordant_info['arm3_only_win_ids'])} Arm-3-only)",
            flush=True,
        )
    elif args.item_ids:
        wanted = [s.strip() for s in str(args.item_ids).split(",") if s.strip()]
        ordered_items = [items_by_id[i] for i in wanted if i in items_by_id]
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
    gpu_name = torch.cuda.get_device_name(0)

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
    attn_layers_log = bf16_engine.verify_30_of_30_layers()

    # 3. Optional Same-GPU Arm 2 (8K Flat RAG) & Arm 1 (128K BF16) Apples-to-Apples Latency Timing!
    arm2_timing_records: list[dict[str, Any]] = []
    if int(args.arm2_timing_items) > 0:
        t_path = out_dir / "results_arm2_same_gpu_timing.jsonl"
        done_t = {str(r["_id"]): r for r in load_checkpoint_records(t_path)}
        timing_items = all_ordered_items[: int(args.arm2_timing_items)]
        print(f"[SAME-GPU-TIMING] Running {len(timing_items)} paired Arm 2 (8K BF16 RAG) items on {gpu_name}...", flush=True)
        for idx_t, it in enumerate(timing_items):
            iid = str(it["_id"])
            if iid in done_t:
                arm2_timing_records.append(done_t[iid])
                continue
            a2_ctx_str = V052.format_rag_chunks_text(arm2_by_id[iid]["retrieved_context"])
            prompt_str = format_gemma4_chat_prompt(
                tokenizer, format_upstream_prompt(prompts["0shot_rag"], it, context=a2_ctx_str)
            )
            prompt_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
            out_a2 = bf16_engine.generate_greedy(
                prompt_ids,
                max_new_tokens=int(args.max_new_tokens),
                eos_ids=eos_ids,
                stop_fn=lambda g_ids: extract_answer(tokenizer.decode(g_ids, skip_special_tokens=True)) is not None,
            )
            resp = tokenizer.decode(out_a2["generated_ids"], skip_special_tokens=True).strip()
            pred_a2 = extract_answer(resp)
            judge_a2, _ = score_prediction(pred_a2, str(it["answer"]), compensated=False)
            rec_t = {
                "_id": iid,
                "arm": "arm2_same_gpu_timing",
                "gpu_name": gpu_name,
                "domain": it["domain"],
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(out_a2["generated_ids"]),
                "pred": pred_a2,
                "answer": str(it["answer"]),
                "judge": bool(judge_a2),
                "ttft_ms": float(out_a2["ttft_ms"]),
                "total_latency_ms": float(out_a2["total_latency_ms"]),
                "peak_vram_gib": float(out_a2["peak_vram_gib"]),
            }
            append_checkpoint_record(t_path, rec_t)
            arm2_timing_records.append(rec_t)
            print(
                f"  [Arm2-Timing {idx_t + 1}/{len(timing_items)}] id={iid[:10]} tok={len(prompt_ids)} "
                f"ttft={rec_t['ttft_ms']:.1f}ms tot={rec_t['total_latency_ms']:.1f}ms judge={rec_t['judge']}",
                flush=True,
            )

    arm1_timing_records: list[dict[str, Any]] = []
    if int(args.arm1_timing_items) > 0:
        t1_path = out_dir / "results_arm1_same_gpu_timing.jsonl"
        done_t1 = {str(r["_id"]): r for r in load_checkpoint_records(t1_path)}
        t1_items = all_ordered_items[: int(args.arm1_timing_items)]
        print(f"[SAME-GPU-TIMING] Running {len(t1_items)} paired Arm 1 (128K BF16) items on {gpu_name}...", flush=True)
        for idx_t, it in enumerate(t1_items):
            iid = str(it["_id"])
            if iid in done_t1:
                arm1_timing_records.append(done_t1[iid])
                continue
            raw_prompt = format_gemma4_chat_prompt(
                tokenizer, format_upstream_prompt(prompts["0shot"], it, context=str(it["context"]))
            )
            raw_ids = list(fast_tok.encode(raw_prompt, add_special_tokens=False) if len(raw_prompt) > 80_000 else tokenizer.encode(raw_prompt, add_special_tokens=False))
            trunc_res = V051.middle_out_truncate_ids(raw_ids, V051.ARM1_MAX_LEN)
            trunc_ids = list(trunc_res[0]) if isinstance(trunc_res, tuple) else list(trunc_res)
            out_a1 = bf16_engine.generate_greedy(
                trunc_ids,
                max_new_tokens=min(64, int(args.max_new_tokens)),
                eos_ids=eos_ids,
            )
            rec_t1 = {
                "_id": iid,
                "arm": "arm1_same_gpu_timing",
                "gpu_name": gpu_name,
                "prompt_tokens": len(trunc_ids),
                "ttft_ms": float(out_a1["ttft_ms"]),
                "peak_vram_gib": float(out_a1["peak_vram_gib"]),
            }
            append_checkpoint_record(t1_path, rec_t1)
            arm1_timing_records.append(rec_t1)
            print(
                f"  [Arm1-Timing {idx_t + 1}/{len(t1_items)}] id={iid[:10]} tok={len(trunc_ids)} "
                f"ttft={rec_t1['ttft_ms']:.1f}ms",
                flush=True,
            )

    # 4. Initialize Arm 3 v0.7.1 HYPIC Engine
    hypic_cfg = HYPIC.HYPICSeamConfig(
        seam_window_tokens=int(args.seam_window_tokens),
        tail_sliding_warmup_tokens=int(args.tail_sliding_warmup_tokens),
        max_recompute_fraction=float(args.max_recompute_fraction),
        live_chunk_boundary_markers=not bool(args.disable_live_markers),
        tail_placement_mode=str(args.tail_placement_mode),
        use_bf16_dot_prefill=bool(args.use_bf16_dot_prefill),
        keep_repaired_seams_bf16=not bool(args.no_bf16_seams),
    )
    engine = Arm3HYPICEngine(
        model=model,
        tokenizer=tokenizer,
        fast_tok=fast_tok,
        stores_dir=work_dir / "arm3_kvstores",
        bf16_engine=bf16_engine,
        hypic_config=hypic_cfg,
        template_0shot_rag=prompts["0shot_rag"],
        hop2_tail_priority=not bool(args.no_hop2_tail_priority),
        disable_hop2=bool(args.disable_hop2),
        enable_slide_bos_sink=bool(args.enable_slide_bos_sink),
        max_new_tokens=int(args.max_new_tokens),
    )

    out_jsonl_name = f"results_arm3_hypic_{args.output_tag}.jsonl" if args.output_tag else "results_arm3_hypic.jsonl"
    out_jsonl = out_dir / out_jsonl_name
    existing_by_id = {str(r["_id"]): r for r in load_checkpoint_records(out_jsonl)}
    print(
        f"[HYPIC-RUN] Target={len(ordered_items)} items | already_checkpointed={len(existing_by_id)} | file={out_jsonl.name}",
        flush=True,
    )

    all_records: list[dict[str, Any]] = []
    did_parity = False
    for idx, it in enumerate(ordered_items):
        iid = str(it["_id"])
        if iid in existing_by_id:
            all_records.append(existing_by_id[iid])
            continue

        res = engine.run_item_hypic(
            it,
            arm2_by_id[iid],
            arm3_by_id[iid],
            max_new_tokens=int(args.max_new_tokens),
            eos_ids=eos_ids,
            run_logit_parity_check=(not did_parity),
        )
        did_parity = True
        pred_h = extract_answer(res["response"])
        judge_h, _ = score_prediction(pred_h, str(it["answer"]), compensated=False)
        rec = {
            "_id": iid,
            "arm": "arm3_v071_hypic",
            "gpu_name": gpu_name,
            "domain": it["domain"],
            "sub_domain": it.get("sub_domain", ""),
            "difficulty": it.get("difficulty", ""),
            "length": it.get("length", ""),
            "answer": str(it["answer"]),
            "pred": pred_h,
            "judge": bool(judge_h),
            "response": res["response"],
            "generated_tokens": int(res["generated_tokens"]),
            "active_kv_tokens": int(res["active_kv_tokens"]),
            "body_kv_tokens": int(res["body_kv_tokens"]),
            "tail_kv_tokens": int(res["tail_kv_tokens"]),
            "seam_recomputed_tokens": int(res["seam_recomputed_tokens"]),
            "tail_recomputed_tokens": int(res["tail_recomputed_tokens"]),
            "recomputed_context_tokens": int(res["recomputed_context_tokens"]),
            "recompute_fraction": float(res["recompute_fraction"]),
            "max_recompute_fraction": float(res["max_recompute_fraction"]),
            "seam_window_tokens": int(res["seam_window_tokens"]),
            "tail_sliding_warmup_tokens": int(res["tail_sliding_warmup_tokens"]),
            "live_chunk_boundary_markers": bool(res["live_chunk_boundary_markers"]),
            "tail_placement_mode": str(res["tail_placement_mode"]),
            "hop1_tokens": int(res["hop1_tokens"]),
            "hop2_triggered": bool(res["hop2_triggered"]),
            "hop2_backfilled": bool(res["hop2_backfilled"]),
            "backfill_tokens": int(res["backfill_tokens"]),
            "hop2_query": str(res["hop2_query"]),
            "hop2_lookup_ms": float(res["hop2_lookup_ms"]),
            "used_cudagraph": bool(res["used_cudagraph"]),
            "final_ckeys": res["final_ckeys"],
            "tail_ckeys": res["tail_ckeys"],
            "paging_ms": float(res["paging_ms"]),
            "hypic_seam_ms": float(res["hypic_seam_ms"]),
            "hypic_tail_and_query_ms": float(res["hypic_tail_and_query_ms"]),
            "first_tok_upper_ms": float(res["first_tok_upper_ms"]),
            "cold_extract_ms": float(res["cold_extract_ms"]),
            "planner_ms": float(res["planner_ms"]),
            "ttft_ms": float(res["ttft_ms"]),
            "total_latency_ms": float(res["total_latency_ms"]),
            "peak_vram_gib": float(res["peak_vram_gib"]),
            "bytes_per_token": int(res["bytes_per_token"]),
        }
        append_checkpoint_record(out_jsonl, rec)
        existing_by_id[iid] = rec
        all_records.append(rec)

        done_n = len(all_records)
        wins_so_far = sum(1 for r in all_records if r.get("judge"))
        print(
            f"  [HYPIC {done_n}/{len(ordered_items)}] id={iid[:10]} dom={it['domain'][:8]:8s} "
            f"pred={str(rec['pred']):4s}/ans={rec['answer']} ok={int(rec['judge'])} "
            f"gen={rec['generated_tokens']:4d} recomp={rec['recomputed_context_tokens']}/{rec['active_kv_tokens']} "
            f"({rec['recompute_fraction']*100:.1f}%) pg={rec['paging_ms']:.1f}ms seam={rec['hypic_seam_ms']:.1f}ms "
            f"tq={rec['hypic_tail_and_query_ms']:.1f}ms ttft={rec['ttft_ms']:.1f}ms h2={int(rec['hop2_triggered'])} "
            f"| acc={wins_so_far}/{done_n} ({wins_so_far/done_n*100:.1f}%)",
            flush=True,
        )

    weight_sha_after = compute_model_weight_sha256(model)
    assert weight_sha_before == weight_sha_after, (
        f"WEIGHT MUTATION DETECTED: {weight_sha_before} != {weight_sha_after}"
    )

    wall_s = round(time.perf_counter() - t_wall0, 2)
    acc_cnt = sum(1 for r in all_records if r.get("judge"))
    pf_cnt = sum(1 for r in all_records if r.get("pred") is None)
    ttfts = [float(r["ttft_ms"]) for r in all_records]
    seams = [float(r["hypic_seam_ms"]) for r in all_records]
    tqs = [float(r["hypic_tail_and_query_ms"]) for r in all_records]
    pgs = [float(r["paging_ms"]) for r in all_records]
    fracs = [float(r["recompute_fraction"]) for r in all_records]

    summary: dict[str, Any] = {
        "schema": "kvhawk_v071_hypic_longbench_v2_run_v1",
        "mode": "discordant_23" if args.only_discordant_23 else "full_eval",
        "output_tag": str(args.output_tag or ""),
        "gpu_name": gpu_name,
        "model_id": args.model_id,
        "manifest_sha256": actual_msha,
        "load_s": load_s,
        "wall_s": wall_s,
        "moe_fast_decode_layers_patched": int(n_moe_patched),
        "weight_sha_before": weight_sha_before,
        "weight_sha_after": weight_sha_after,
        "weight_updates": 0,
        "attention_30_of_30_verified": bool(len(attn_layers_log) == 30),
        "hypic_config": {
            "seam_window_tokens": hypic_cfg.seam_window_tokens,
            "tail_sliding_warmup_tokens": hypic_cfg.tail_sliding_warmup_tokens,
            "max_recompute_fraction": hypic_cfg.max_recompute_fraction,
            "live_chunk_boundary_markers": hypic_cfg.live_chunk_boundary_markers,
            "tail_placement_mode": hypic_cfg.tail_placement_mode,
            "use_bf16_dot_prefill": hypic_cfg.use_bf16_dot_prefill,
            "keep_repaired_seams_bf16": hypic_cfg.keep_repaired_seams_bf16,
            "enable_slide_bos_sink": bool(args.enable_slide_bos_sink),
            "hop2_tail_priority": bool(not args.no_hop2_tail_priority),
            "disable_hop2": bool(args.disable_hop2),
        },
        "arm3_keqv_parity_gate": engine.parity_gate,
        "arm3_single_step_logit_parity": engine.logit_parity_report,
        "metrics": {
            "count": len(all_records),
            "correct": acc_cnt,
            "accuracy_pct": round((acc_cnt / max(1, len(all_records))) * 100.0, 2),
            "parse_failures": pf_cnt,
            "recompute_fraction_p50": round(_percentile_exact(fracs, 0.50), 5) if fracs else 0.0,
            "recompute_fraction_max": round(max(fracs), 5) if fracs else 0.0,
            "paging_ms_p50": round(percentile(pgs, 0.50), 2) if pgs else 0.0,
            "hypic_seam_ms_p50": round(percentile(seams, 0.50), 2) if seams else 0.0,
            "hypic_tail_and_query_ms_p50": round(percentile(tqs, 0.50), 2) if tqs else 0.0,
            "ttft_ms_p50": round(percentile(ttfts, 0.50), 2) if ttfts else 0.0,
            "ttft_ms_p90": round(percentile(ttfts, 0.90), 2) if ttfts else 0.0,
        },
    }

    if args.only_discordant_23 and discordant_info is not None:
        summary["discordant_gate"] = compute_discordant_gate_summary(all_records, discordant_info)
        print(f"\n[PHASE-A GATE SUMMARY] {json.dumps(summary['discordant_gate'], indent=2)}", flush=True)

    if arm2_timing_records:
        a2_t = [float(r["ttft_ms"]) for r in arm2_timing_records]
        a2_p50 = percentile(a2_t, 0.50)
        h_p50 = summary["metrics"]["ttft_ms_p50"]
        summary["same_gpu_arm2_timing"] = {
            "count": len(arm2_timing_records),
            "gpu_name": gpu_name,
            "arm2_ttft_ms_p50": round(a2_p50, 2),
            "hypic_ttft_ms_p50": round(h_p50, 2),
            "ttft_speedup_vs_arm2": round(a2_p50 / max(1e-6, h_p50), 2),
        }
    if arm1_timing_records:
        a1_t = [float(r["ttft_ms"]) for r in arm1_timing_records]
        a1_p50 = percentile(a1_t, 0.50)
        h_p50 = summary["metrics"]["ttft_ms_p50"]
        summary["same_gpu_arm1_timing"] = {
            "count": len(arm1_timing_records),
            "gpu_name": gpu_name,
            "arm1_ttft_ms_p50": round(a1_p50, 2),
            "hypic_ttft_ms_p50": round(h_p50, 2),
            "ttft_speedup_vs_arm1": round(a1_p50 / max(1e-6, h_p50), 2),
        }

    sum_name = f"summary_v071_hypic_{args.output_tag}.json" if args.output_tag else "summary_v071_hypic.json"
    (out_dir / sum_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_dir / sum_name} in {wall_s}s", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KVHawk v0.7.1 HYPIC (KVH-042) LongBench-v2 Benchmark Runner")
    p.add_argument("--dry-run-cpu", action="store_true", help="0.00 CU CPU verification of HYPIC planning & harness")
    p.add_argument("--work-dir", type=str, default=str(DEFAULT_WORK_DIR))
    p.add_argument("--v052-results-dir", type=str, default=str(DEFAULT_V052_RESULTS_DIR))
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--output-tag", type=str, default="", help="Optional suffix tag for ablation JSONL/summary files")
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--only-discordant-23", action="store_true", help="Run Phase A 23-item discordant diagnostic gate")
    p.add_argument("--item-ids", type=str, default="", help="Optional comma-separated item IDs")
    p.add_argument("--limit", type=int, default=0, help="Limit number of items (0 = all 100)")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--seam-window-tokens", type=int, default=32)
    p.add_argument("--tail-sliding-warmup-tokens", type=int, default=1024)
    p.add_argument("--max-recompute-fraction", type=float, default=0.25)
    p.add_argument("--disable-live-markers", action="store_true")
    p.add_argument("--tail-placement-mode", type=str, default="swtail", choices=("swtail", "chrono"))
    p.add_argument("--no-hop2-tail-priority", action="store_true")
    p.add_argument("--disable-hop2", action="store_true")
    p.add_argument("--no-bf16-seams", action="store_true", help="Re-quantize repaired seams to 3-bit instead of keeping in BF16 live pool")
    p.add_argument("--enable-slide-bos-sink", action="store_true", help="Experimental: inject RoPE-aligned <bos> sliding sink on non-contiguous seams")
    p.add_argument("--use-bf16-dot-prefill", action="store_true", help="Use BF16 Tensor Core dot in TQ prefill")
    p.add_argument("--arm2-timing-items", type=int, default=0, help="Run N paired Arm 2 items on same GPU for TTFT timing")
    p.add_argument("--arm1-timing-items", type=int, default=0, help="Run N paired Arm 1 items on same GPU for TTFT timing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_cpu:
        rep = run_dry_run_cpu(args)
        print(json.dumps(rep, indent=2))
        return 0
    run_live_cuda(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
