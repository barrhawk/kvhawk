"""Tier B (default `--gpu` backend): REAL 3-bit pre-RoPE paged `.kvimage` on `google/gemma-4-26B-A4B-it`.

Flow (each GPU phase runs in its OWN process, so "serve" is a genuine cold restart):

  plan  (pure Python, no torch)  : chunk the repo into `# FILE:`-headed blocks, pick the blocks that hold the
                                   ground-truth answers + deterministic filler up to ~30K tokens, build 4 questions.
  mint  (process 1, GPU)         : stream-load 26B-A4B as W4A16, run the K==V condition-number gate, extract
                                   pre-RoPE global-layer V per block (each block behind its own <bos> sink),
                                   quantize to 3-bit Lloyd-Max (`pure3b_lloyd_max`, K==V single buffer), write a
                                   SHA-256 pinned `.kvimage` dir to disk.  Reports mint time / bytes / bytes-per-token.
  serve (process 2, GPU, cold)   : re-load 26B-A4B, SHA-256 verify + mmap the `.kvimage`, then per question:
                                   H2D + fused-RoPE page-in of the 3-bit image, live prefill of a short context tail
                                   + the question (BF16 live pool, BF16 <bos>/header sink), greedy decode.  Then the
                                   SAME token sequence is fully prefilled with plain HF BF16 KV on the same GPU as the
                                   baseline, and first-step logits are compared (argmax / top-5 / cosine / KL).

Importing this module never imports torch / triton / transformers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_3BIT_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_CONTEXT_TOKENS = 30_720  # paged + tail; keeps header+context+question+decode inside the 32K Triton bucket
DEFAULT_TAIL_TOKENS = 768        # live-recomputed context tail (warms the 1024-token sliding window), in TTFT
DEFAULT_MAX_NEW_TOKENS = 48
EST_CHARS_PER_TOKEN = 3.3        # CPU-side estimate only; the GPU mint re-budgets with the real Gemma tokenizer
BLOCK_MAX_CHARS = 1500
BLOCK_MAX_TOKENS = 511           # per-block cap (also usable as --segment-tokens 511 for independent micro-blocks)
DEFAULT_SEGMENT_TOKENS = 4096    # default 4K segment minting (4/4 graded, 4/4 1st-tok, 730.9 ms TTFT = 23.54x vs BF16, 32.71 tok/s CUDAGraph at 30K)
DEFAULT_LEFT_CTX_TOKENS = 256    # v0.5.2 [bos]+left_ctx=256 recipe: absorbs post-<bos> spike without storing left_ctx
DEFAULT_HYPIC_SEAM_WINDOW = 0    # HYPIC seam-window repair tokens per body block (0 default for 4K segments; 32 for 511-tok blocks)
W4A16_PRESET = {"quant_attn_shared": True, "lm_head_bits": 8, "tied_lm_head": False}  # v0.6.1 cfg_C_untied
TAG = "[tierb3]"

HEADER_TEXT = ("You are answering questions about a code repository. Read the repository excerpts below; "
               "each excerpt starts with a '# FILE:' header giving the file name and line range.\n\n"
               "=== REPOSITORY EXCERPTS ===\n")
QUESTION_TEMPLATE = "=== END EXCERPTS ===\n\nQuestion: {q}\nAnswer in one short sentence."

_DEF_RE = r"^\s*(?:async\s+def|def|class)\s+{sym}\b"
_FUNC_RE = re.compile(r"^(\s*)(?:async\s+def|def)\s+([A-Za-z_][A-Za-z0-9_]*)")


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def _est_tokens(text: str) -> int:
    return int(math.ceil(len(text) / EST_CHARS_PER_TOKEN))


def group_mint_units(tok_lists: list[list[int]], segment_tokens: int) -> list[list[int]]:
    """Group consecutive block token lists into contiguous mint units up to `segment_tokens`.

    When `segment_tokens <= BLOCK_MAX_TOKENS`, each block is its own independent unit;
    when `segment_tokens > BLOCK_MAX_TOKENS` (e.g. 4096), consecutive blocks are packed
    left-to-right into `<= segment_tokens` segments. Prefix-causal: grouping `toks[:k]`
    produces the exact same segment boundaries as grouping `toks` restricted to `[:k]`.
    """
    units: list[list[int]] = []
    for t in tok_lists:
        if units and segment_tokens > BLOCK_MAX_TOKENS and len(units[-1]) + len(t) <= segment_tokens:
            units[-1] = units[-1] + t
        else:
            units.append(list(t))
    return units


# --------------------------------------------------------------------------------------------
# Pure-Python plan (no torch)
# --------------------------------------------------------------------------------------------
def chunk_file(rel: str, text: str, max_chars: int = BLOCK_MAX_CHARS) -> list[dict]:
    """Split a source file into blocks that prefer to break before top-level statements."""
    lines = text.splitlines()
    out: list[dict] = []
    start = 0
    cur = 0
    for i, line in enumerate(lines):
        top_level = bool(line) and not line[0].isspace()
        if i > start and ((cur >= 0.6 * max_chars and top_level) or cur + len(line) + 1 > max_chars):
            out.append((start, i))
            start, cur = i, 0
        cur += len(line) + 1
    if start < len(lines):
        out.append((start, len(lines)))
    blocks = []
    for a, b in out:
        body = "\n".join(lines[a:b])
        if not body.strip():
            continue
        blocks.append({"rel_path": rel, "line_start": a + 1, "line_end": b,
                       "text": f"# FILE: {rel} (lines {a + 1}-{b})\n{body}\n\n"})
    return blocks


def _py_files(repo: Path) -> list[tuple[str, str]]:
    from .demo import _iter_source_files

    out = []
    for fp in _iter_source_files(repo):
        if fp.suffix != ".py":
            continue
        try:
            out.append((fp.relative_to(repo).as_posix(), fp.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError):
            continue
    return out


def find_callers(files: list[tuple[str, str]], name: str) -> list[dict]:
    """Every `name(` call site that is not its own `def`, with the enclosing function (regex over source)."""
    call = re.compile(rf"\b{re.escape(name)}\s*\(")
    own_def = re.compile(_DEF_RE.format(sym=re.escape(name)))
    out = []
    for rel, txt in files:
        lines = txt.splitlines()
        for i, line in enumerate(lines):
            if not call.search(line) or own_def.match(line):
                continue
            ind = len(line) - len(line.lstrip())
            func = None
            for j in range(i - 1, -1, -1):
                m = _FUNC_RE.match(lines[j])
                if m and len(m.group(1)) < ind:
                    func = m.group(2)
                    break
            if func and func != name:
                out.append({"rel_path": rel, "line": i + 1, "func": func})
    return out


def build_3bit_plan(
    repo: str | Path,
    symbols: list[str],
    callers_of: str | None,
    *,
    model_id: str = DEFAULT_3BIT_MODEL,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    tail_tokens: int = DEFAULT_TAIL_TOKENS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict:
    """Pick answer-bearing blocks + filler (~context_tokens) and the 4 graded questions. Zero torch."""
    repo_p = Path(repo).resolve()
    files = _py_files(repo_p)
    chunks_by_file = {rel: chunk_file(rel, txt) for rel, txt in files}
    questions: list[dict] = []
    required: dict[tuple[str, int], list[int]] = {}

    def _need(rel: str, line: int, qi: int) -> None:
        for c in chunks_by_file.get(rel, []):
            if c["line_start"] <= line <= c["line_end"]:
                required.setdefault((rel, c["line_start"]), []).append(qi)
                return

    for sym in symbols:
        pat = re.compile(_DEF_RE.format(sym=re.escape(sym)))
        truth = [(rel, i + 1) for rel, txt in files for i, ln in enumerate(txt.splitlines()) if pat.match(ln)]
        if not truth:
            continue
        qi = len(questions)
        questions.append({"id": qi, "kind": "def", "symbol": sym,
                          "question": f"In which file is `{sym}` defined? Name the file.",
                          "truth_files": sorted({r for r, _ in truth}), "truth_lines": [f"{r}:{n}" for r, n in truth]})
        for rel, ln in truth:
            _need(rel, ln, qi)
    if callers_of:
        sites = find_callers(files, callers_of)[:6]
        if sites:
            qi = len(questions)
            questions.append({"id": qi, "kind": "callers", "symbol": callers_of,
                              "question": f"Name one function in the excerpts that calls `{callers_of}`, and its file.",
                              "truth_funcs": sorted({s["func"] for s in sites}),
                              "truth_sites": [f"{s['rel_path']}:{s['line']} {s['func']}" for s in sites]})
            for s in sites:
                _need(s["rel_path"], s["line"], qi)

    # Required blocks first, then whole small files (sorted by name) as filler until the budget is reached.
    chosen: dict[tuple[str, int], dict] = {}
    used = 0
    for (rel, ls), qis in required.items():
        c = next(c for c in chunks_by_file[rel] if c["line_start"] == ls)
        chosen[(rel, ls)] = dict(c, required_for=sorted(set(qis)))
        used += min(BLOCK_MAX_TOKENS, _est_tokens(c["text"]))
    for rel, _txt in sorted(files):
        f_chunks = [c for c in chunks_by_file[rel] if (rel, c["line_start"]) not in chosen]
        f_tok = sum(min(BLOCK_MAX_TOKENS, _est_tokens(c["text"])) for c in f_chunks)
        if not f_chunks or f_tok > 6000 or used + f_tok > context_tokens:
            continue
        for c in f_chunks:
            chosen[(rel, c["line_start"])] = dict(c, required_for=[])
        used += f_tok
    blocks = sorted(chosen.values(), key=lambda c: (c["rel_path"], c["line_start"]))

    # Live tail: trailing NON-answer blocks (moved to the end) whose tokens are re-prefilled per question.
    tail: list[dict] = []
    t_used = 0
    for c in reversed(blocks):
        if c["required_for"]:
            continue
        t = min(BLOCK_MAX_TOKENS, _est_tokens(c["text"]))
        if t_used + t > tail_tokens:
            break
        tail.insert(0, c)
        t_used += t
    tail_ids = {id(c) for c in tail}
    blocks = [c for c in blocks if id(c) not in tail_ids] + tail
    for i, c in enumerate(blocks):
        c["idx"] = i
        c["tail"] = id(c) in tail_ids
    return {
        "backend": "3bit",
        "model_id": model_id,
        "w4a16_preset": dict(W4A16_PRESET),
        "k_codec_mode": "pure3b_lloyd_max",
        "repo": str(repo_p),
        "context_tokens_budget": int(context_tokens),
        "tail_tokens_budget": int(tail_tokens),
        "max_new_tokens": int(max_new_tokens),
        "header_text": HEADER_TEXT,
        "question_template": QUESTION_TEMPLATE,
        "blocks": blocks,
        "n_blocks": len(blocks),
        "n_tail_blocks": len(tail),
        "context_files": sorted({c["rel_path"] for c in blocks}),
        "context_chars": sum(len(c["text"]) for c in blocks),
        "context_tokens_est": sum(min(BLOCK_MAX_TOKENS, _est_tokens(c["text"])) for c in blocks),
        "questions": questions,
    }


def grade_answer(q: dict, answer: str) -> bool:
    """Strict-ish source grading: def -> the true file's name appears; callers -> a true caller function is named."""
    a = answer or ""
    if q["kind"] == "def":
        return any(Path(f).name in a for f in q["truth_files"])
    return any(re.search(rf"\b{re.escape(f)}\b", a) for f in q.get("truth_funcs", []))


def dry_run_summary(plan: dict) -> dict:
    return {"dry_run": True, **{k: v for k, v in plan.items() if k != "blocks"},
            "block_index": [f"{c['rel_path']}:{c['line_start']}-{c['line_end']}{' [tail]' if c['tail'] else ''}"
                            f"{' <answer q' + ','.join(map(str, c['required_for'])) + '>' if c['required_for'] else ''}"
                            for c in plan["blocks"]]}


def plan_cached_tail_mount(
    plan_or_manifest: dict,
    *,
    cache_tail_on_mount: bool = True,
    sliding_layers: int = 25,
    global_layers: int = 5,
    sliding_kv_heads: int = 8,
    sliding_head_dim: int = 256,
    global_kv_heads: int = 2,
    global_head_dim: int = 512,
    sliding_window: int = 1024,
) -> dict[str, Any]:
    """Pure-Python (Zero-PyTorch) plan and exact snapshot VRAM budget for cached-tail mount.

    Works on either a `build_3bit_plan()` dict or a `.kvimage` `manifest.json` dict.
    """
    blocks = plan_or_manifest.get("blocks") or []
    first_tail = next((i for i, b in enumerate(blocks) if b.get("tail")), len(blocks))
    if blocks and "token_ids" in blocks[0]:
        n_paged = sum(len(b["token_ids"]) for b in blocks[:first_tail])
        n_tail = sum(len(b["token_ids"]) for b in blocks[first_tail:])
        n_hdr = len(plan_or_manifest.get("header_ids") or [])
    else:
        n_paged = sum(min(BLOCK_MAX_TOKENS, _est_tokens(b["text"])) for b in blocks[:first_tail])
        n_tail = sum(min(BLOCK_MAX_TOKENS, _est_tokens(b["text"])) for b in blocks[first_tail:])
        n_hdr = _est_tokens(str(plan_or_manifest.get("header_text") or HEADER_TEXT))

    eff_slide = min(n_tail, int(sliding_window))
    # 2 (K + V) * 2 bytes (BF16)
    slide_bytes = int(sliding_layers) * 2 * int(sliding_kv_heads) * eff_slide * int(sliding_head_dim) * 2
    global_live_bytes = int(global_layers) * 2 * int(global_kv_heads) * (n_hdr + n_tail) * int(global_head_dim) * 2
    snap_bytes = (slide_bytes + global_live_bytes) if cache_tail_on_mount else 0
    return {
        "cache_tail_on_mount": bool(cache_tail_on_mount),
        "n_header_tokens": int(n_hdr),
        "n_paged_tokens": int(n_paged),
        "n_tail_tokens": int(n_tail),
        "per_query_recomputed_tail_tokens": 0 if cache_tail_on_mount else int(n_tail),
        "snapshot_sliding_layers": int(sliding_layers) if cache_tail_on_mount else 0,
        "snapshot_global_layers": int(global_layers) if cache_tail_on_mount else 0,
        "snapshot_est_bytes": int(snap_bytes),
        "snapshot_est_mib": round(snap_bytes / (1024.0 * 1024.0), 2),
    }


# --------------------------------------------------------------------------------------------
# GPU helpers (torch imported lazily)
# --------------------------------------------------------------------------------------------
def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _codec_fingerprint(codecs: dict) -> str:
    import torch

    h = hashlib.sha256()
    for li in sorted(codecs):
        cd = codecs[li]
        for obj_name in ("pi_v",):
            obj = getattr(cd, obj_name, None)
            for k, v in sorted(vars(obj).items()) if obj is not None else []:
                if isinstance(v, torch.Tensor):
                    h.update(f"{li}.{obj_name}.{k}".encode())
                    h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
        for k, v in sorted(vars(cd).items()):
            if isinstance(v, torch.Tensor) and v.numel() <= 64:
                h.update(f"{li}.{k}".encode())
                h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _load_26b(model_id: str, *, w4a16_cache_dir: str | Path | None = None):
    import torch
    from transformers import AutoTokenizer

    from .gemma4_26b_engine import assert_gemma4_26b_a4b_geometry, load_gemma4_26b_w4a16_streaming

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    model, stats = load_gemma4_26b_w4a16_streaming(
        model_id,
        group_size=128,
        dtype=torch.bfloat16,
        device=torch.device("cuda:0"),
        w4a16_cache_dir=w4a16_cache_dir,
        **W4A16_PRESET,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    geom = assert_gemma4_26b_a4b_geometry(model)
    load_s = time.perf_counter() - t0
    src_tag = "packed-cache" if stats.get("loaded_from_w4a16_cache") else "streaming"
    _log(f"model {model_id} W4A16 cfg_C_untied ({src_tag}) loaded in {load_s:.1f}s | weights {stats.get('total_model_gib')} GiB | "
         f"alloc {round(torch.cuda.memory_allocated() / 2**30, 3)} GiB")
    return tok, model, geom, round(load_s, 2), stats


def _chat_parts(tok) -> tuple[str, str]:
    sent = "__KVHAWK_TIERB3_SENTINEL__"
    msgs = [{"role": "user", "content": sent}]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre, suf = s.split(sent, 1)
    return pre, suf


def _header_ids(tok, plan: dict) -> list[int]:
    pre, _ = _chat_parts(tok)
    ids = list(tok.encode(pre + plan["header_text"], add_special_tokens=False))
    bos = int(tok.bos_token_id) if tok.bos_token_id is not None else 2
    if not ids or ids[0] != bos:
        ids = [bos] + ids
    return ids


def _question_ids(tok, plan: dict, q: dict) -> list[int]:
    _, suf = _chat_parts(tok)
    return list(tok.encode(plan["question_template"].format(q=q["question"]) + suf, add_special_tokens=False))


def _eos_ids(tok) -> set[int]:
    eos: set[int] = set()
    if tok.eos_token_id is not None:
        eos.add(int(tok.eos_token_id))
    for s in ("<turn|>", "<end_of_turn>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", None):
            eos.add(tid)
    return eos


def _env() -> dict:
    import torch
    import transformers
    import triton

    return {"gpu": torch.cuda.get_device_name(0), "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "triton": triton.__version__}


def mint_kvimage(
    plan_path: Path,
    out_dir: Path,
    *,
    segment_tokens: int = DEFAULT_SEGMENT_TOKENS,
    left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS,
    w4a16_cache_dir: str | Path | None = None,
) -> dict:  # pragma: no cover
    import numpy as np
    import torch

    from . import gemma4_turboquant_paging_pt as TQ
    from . import triton_turboquant_attn as TTQ
    from .gemma4_26b_engine import extract_pre_rope_global_kv_batched, measure_keqv_condition_number_parity

    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    tok, model, geom, load_s, load_stats = _load_26b(plan["model_id"], w4a16_cache_dir=w4a16_cache_dir)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    t_mint = time.perf_counter()

    hdr_ids = _header_ids(tok, plan)
    blocks = plan["blocks"]
    toks = [list(tok.encode(b["text"], add_special_tokens=False))[:BLOCK_MAX_TOKENS] for b in blocks]
    truncated = sum(1 for b, t in zip(blocks, toks) if len(tok.encode(b["text"], add_special_tokens=False)) > BLOCK_MAX_TOKENS)
    # Re-budget with the REAL tokenizer: drop non-answer, non-tail filler from the back until we fit.
    budget = int(plan["context_tokens_budget"])
    keep = [True] * len(blocks)
    tot = sum(len(t) for t in toks)
    for i in range(len(blocks) - 1, -1, -1):
        if tot <= budget:
            break
        if not blocks[i]["required_for"] and not blocks[i]["tail"]:
            keep[i] = False
            tot -= len(toks[i])
    blocks = [b for b, k in zip(blocks, keep) if k]
    toks = [t for t, k in zip(toks, keep) if k]
    n_tok = sum(len(t) for t in toks)

    cache = TTQ.PreallocTurboQuantKVCache(model, k_codec_mode="pure3b_lloyd_max", max_seq_len=0)
    codecs = cache.codecs
    global_lis = sorted(codecs)
    gate_codecs = {li: TQ.TurboQuantCodec(int(codecs[li].dim), k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=dev)
                   for li in global_lis}
    sample = torch.tensor([hdr_ids[:1] + toks[0][:31]], dtype=torch.long, device=dev)
    t_g = time.perf_counter()
    gate = measure_keqv_condition_number_parity(model, sample, gate_codecs, global_lis, cos_threshold=0.965)
    gate_ms = (time.perf_counter() - t_g) * 1000.0
    gate_slim = {k: v for k, v in gate.items() if k != "per_layer"}
    _log(f"K==V gate: min_layer_mean_cos={gate.get('min_layer_mean_cos')} selected_k_eq_v={gate.get('selected_k_eq_v_single_buffer')}")
    if not gate.get("selected_k_eq_v_single_buffer"):
        raise SystemExit("K==V condition-number gate FAILED on these weights; refusing to mint a single-buffer image")

    bos = int(tok.bos_token_id) if tok.bos_token_id is not None else 2
    pad = int(tok.pad_token_id) if tok.pad_token_id is not None else 0
    per_li_idx: dict[int, list] = {li: [] for li in global_lis}
    per_li_norm: dict[int, list] = {li: [] for li in global_lis}
    t_ext = time.perf_counter()
    # Mint units: each block alone (segment_tokens <= 511, fully composable blocks), or runs of consecutive
    # blocks prefilled jointly up to `segment_tokens`. When `left_ctx_tokens > 0`, each unit is prefilled as
    # `[bos] + prev_left_ctx + unit_tokens` (block 0 uses the header prefix), absorbing the post-<bos> spike;
    # ONLY `unit_tokens` are quantized and stored in `.kvimage` (same 1,940 B/tok).
    units = group_mint_units(toks, segment_tokens)
    hdr_no_bos = hdr_ids[1:] if (hdr_ids and hdr_ids[0] == bos) else list(hdr_ids)
    left_ctx_tokens = max(0, int(left_ctx_tokens))
    unit_prefixes: list[list[int]] = []
    stream_tail: list[int] = list(hdr_no_bos)
    for u in units:
        if left_ctx_tokens > 0:
            unit_prefixes.append(stream_tail[-left_ctx_tokens:])
            stream_tail = (stream_tail + u)[-left_ctx_tokens:]
        else:
            unit_prefixes.append([])
    if segment_tokens <= BLOCK_MAX_TOKENS:
        bs = 4 if left_ctx_tokens > 0 else 8
    else:
        bs = 1
    with torch.no_grad():
        for s in range(0, len(units), bs):
            batch_u = units[s:s + bs]
            batch_p = unit_prefixes[s:s + bs]
            grp = [[bos] + p + u for p, u in zip(batch_p, batch_u)]
            L = max(len(g) for g in grp)
            ids = torch.full((len(grp), L), pad, dtype=torch.long, device=dev)
            am = torch.zeros((len(grp), L), dtype=torch.long, device=dev)
            for r, g in enumerate(grp):
                ids[r, :len(g)] = torch.tensor(g, dtype=torch.long, device=dev)
                am[r, :len(g)] = 1
            cap = extract_pre_rope_global_kv_batched(model, ids, attention_mask=am, global_lis=global_lis, k_eq_v_mode=True)
            for r, (p, u) in enumerate(zip(batch_p, batch_u)):
                st = 1 + len(p)
                en = st + len(u)
                for li in global_lis:
                    v = cap[li][1][r:r + 1, :, st:en, :]  # keep ONLY unit_tokens (drop <bos> + left_ctx)
                    vp = codecs[li].quantize_values(v)
                    per_li_idx[li].append(vp["idx_p"][0].to("cpu"))
                    per_li_norm[li].append(vp["v_norm"][0].to(torch.float16).to("cpu"))
            del cap
    torch.cuda.synchronize()
    extract_ms = (time.perf_counter() - t_ext) * 1000.0

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    layer_meta = {}
    data_bytes = 0
    for li in global_lis:
        idx = torch.cat(per_li_idx[li], dim=1).contiguous().numpy()   # (H, N, 192) uint8
        nrm = torch.cat(per_li_norm[li], dim=1).contiguous().numpy()  # (H, N, 1) float16
        assert idx.shape[1] == n_tok and nrm.shape[1] == n_tok
        for name, arr in ((f"L{li:02d}_v_idx.u8", idx), (f"L{li:02d}_v_norm.f16", nrm)):
            (out_dir / name).write_bytes(arr.tobytes())
            files[name] = _sha256_file(out_dir / name)
            data_bytes += arr.nbytes
        layer_meta[str(li)] = {"h_kv": int(idx.shape[0]), "idx_cols": int(idx.shape[2]), "head_dim": int(codecs[li].dim)}
    offs = [0]
    for t in toks:
        offs.append(offs[-1] + len(t))
    head_dims = {li: int(codecs[li].dim) for li in global_lis}
    h_kv = {li: int(layer_meta[str(li)]["h_kv"]) for li in global_lis}
    bf16_kv_bpt = sum(2 * h_kv[li] * head_dims[li] * 2 for li in global_lis)       # separate K and V, bf16
    bf16_keqv_bpt = sum(h_kv[li] * head_dims[li] * 2 for li in global_lis)         # single K==V buffer, bf16
    manifest = {
        "format": "kvhawk.kvimage.3bit-prerope.v1",
        "model_id": plan["model_id"], "w4a16_preset": plan["w4a16_preset"], "k_codec_mode": "pure3b_lloyd_max",
        "k_eq_v_single_buffer": True, "global_layers": global_lis, "layers": layer_meta,
        "codec_fingerprint": _codec_fingerprint(codecs), "codec_seeds": {str(li): 1000 + li * 97 for li in global_lis},
        "n_tokens": n_tok, "n_blocks": len(blocks), "block_offsets": offs,
        "segment_tokens": int(segment_tokens), "left_ctx_tokens": int(left_ctx_tokens),
        "blocks": [{k: b[k] for k in ("rel_path", "line_start", "line_end", "required_for", "tail")} | {"token_ids": t}
                   for b, t in zip(blocks, toks)],
        "header_ids": hdr_ids, "plan_questions": plan["questions"], "header_text": plan["header_text"],
        "question_template": plan["question_template"], "max_new_tokens": plan["max_new_tokens"],
        "files_sha256": files,
        "content_sha256": hashlib.sha256("".join(f"{k}:{files[k]}\n" for k in sorted(files)).encode()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    mint_ms = (time.perf_counter() - t_mint) * 1000.0
    disk = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file())
    res = {
        "phase": "mint", "env": _env(), "model_load_s": load_s, "load_stats": {k: load_stats.get(k) for k in
                                                                                ("total_model_gib", "allocated_vram_gib", "peak_vram_gib", "load_s")},
        "image_dir": str(out_dir), "n_tokens": n_tok, "n_blocks": len(blocks), "n_blocks_truncated_511": truncated,
        "n_files": len({b["rel_path"] for b in blocks}), "segment_tokens": int(segment_tokens),
        "left_ctx_tokens": int(left_ctx_tokens),
        "n_mint_units": len(units), "mint_ms": round(mint_ms, 1), "extract_quantize_ms": round(extract_ms, 1),
        "keqv_gate_ms": round(gate_ms, 1), "keqv_gate": gate_slim,
        "kv_data_bytes": int(data_bytes), "disk_bytes_total": int(disk),
        "bytes_per_token_3bit": round(data_bytes / max(1, n_tok), 2),
        "bytes_per_token_bf16_kv": int(bf16_kv_bpt), "bytes_per_token_bf16_keqv": int(bf16_keqv_bpt),
        "compression_vs_bf16_kv": round(bf16_kv_bpt / max(1e-9, data_bytes / max(1, n_tok)), 2),
        "mint_peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "content_sha256": manifest["content_sha256"],
    }
    _log(f"MINT {n_tok:,} tokens / {len(blocks)} blocks -> {data_bytes:,} B KV ({res['bytes_per_token_3bit']} B/tok 3-bit vs "
         f"{bf16_kv_bpt:,} B/tok BF16 K+V) in {mint_ms / 1000:.2f}s (model load {load_s}s excluded)")
    return res


def serve_kvimage(
    image_dir: Path,
    *,
    max_new_tokens: int | None = None,
    bf16_chunk: int = 1024,
    hypic_seam_window: int = DEFAULT_HYPIC_SEAM_WINDOW,
    use_cuda_graph: bool = True,
    cache_tail_on_mount: bool = True,
    w4a16_cache_dir: str | Path | None = None,
) -> dict:  # pragma: no cover
    import numpy as np
    import torch

    from . import fused_rope_paging as FRP
    from . import triton_turboquant_attn as TTQ
    from .block_speculation import SharedCudaGraphPoolManager
    from .gemma4_26b_engine import (
        Gemma4Paged3BitCudaGraphDecodeRunner,
        extract_pre_rope_global_kv_batched,
    )
    from .hypic_seam_recompute import (
        HYPICSeamConfig,
        extract_header_slide_kv_for_hypic,
        hypic_stitch_and_repair_kv,
        plan_hypic_stitch_layout,
    )

    image_dir = Path(image_dir)
    t_v = time.perf_counter()
    man = json.loads((image_dir / "manifest.json").read_text(encoding="utf-8"))
    bad = [k for k, h in man["files_sha256"].items() if _sha256_file(image_dir / k) != h]
    verify_ms = (time.perf_counter() - t_v) * 1000.0
    if bad:
        raise SystemExit(f".kvimage SHA-256 verification FAILED for {bad}; refusing to page")
    _log(f".kvimage verified: {len(man['files_sha256'])} files SHA-256 OK in {verify_ms:.1f} ms")

    tok, model, geom, load_s, load_stats = _load_26b(man["model_id"], w4a16_cache_dir=w4a16_cache_dir)
    dev = torch.device("cuda:0")
    global_lis = [int(x) for x in man["global_layers"]]
    blocks = man["blocks"]
    offs = man["block_offsets"]
    n_tok = int(man["n_tokens"])
    first_tail = next((i for i, b in enumerate(blocks) if b["tail"]), len(blocks))
    n_paged = int(offs[first_tail])
    tail_ids = [t for b in blocks[first_tail:] for t in b["token_ids"]]
    hdr_ids = [int(x) for x in man["header_ids"]]
    mnt = int(max_new_tokens or man["max_new_tokens"])

    # Mount: mmap from disk -> pinned host tensors of the paged prefix (one-time, per process).
    t_m = time.perf_counter()
    host: dict[int, dict[str, Any]] = {}
    for li in global_lis:
        lm = man["layers"][str(li)]
        H, C = int(lm["h_kv"]), int(lm["idx_cols"])
        idx = np.memmap(image_dir / f"L{li:02d}_v_idx.u8", dtype=np.uint8, mode="r", shape=(H, n_tok, C))
        nrm = np.memmap(image_dir / f"L{li:02d}_v_norm.f16", dtype=np.float16, mode="r", shape=(H, n_tok, 1))
        host[li] = {"v_idx": torch.from_numpy(np.ascontiguousarray(idx[:, :n_paged, :])).unsqueeze(0).pin_memory(),
                    "v_norm": torch.from_numpy(np.ascontiguousarray(nrm[:, :n_paged, :])).unsqueeze(0).pin_memory()}
    mount_ms = (time.perf_counter() - t_m) * 1000.0

    hypic_seam_window = max(0, int(hypic_seam_window))
    seg_tok = int(man.get("segment_tokens", BLOCK_MAX_TOKENS))
    body_units = group_mint_units([b["token_ids"] for b in blocks[:first_tail]], seg_tok)

    def _make_hypic(w_seam: int):
        body_spec = [{"ckey": f"u{i}", "toks": u, "doc_pos": i} for i, u in enumerate(body_units)]
        max_seam_frac = max(0.0, 0.25 - len(tail_ids) / max(1, n_tok))
        cfg = HYPICSeamConfig(
            seam_window_tokens=int(w_seam),
            tail_sliding_warmup_tokens=0,
            max_recompute_fraction=max_seam_frac,
            live_chunk_boundary_markers=False,
            repair_first_block_seam=True,
            tail_placement_mode="chrono",
            strict_recompute_budget=True,
            keep_repaired_seams_bf16=True,
        )
        hp = plan_hypic_stitch_layout(body_spec, hdr_len=len(hdr_ids), config=cfg, auto_clamp_to_budget=True)
        return cfg, hp

    h_cfg = h_plan = None
    if hypic_seam_window > 0:
        h_cfg, h_plan = _make_hypic(hypic_seam_window)
        _log(f"HYPIC seam repair enabled: W_seam={hypic_seam_window}, units={len(body_units)}, "
             f"seam_tok={h_plan.seam_recomputed_tokens} ({h_plan.seam_recomputed_tokens / max(1, n_tok) * 100:.2f}%), "
             f"total_recompute_frac={(h_plan.seam_recomputed_tokens + len(tail_ids)) / max(1, n_tok):.4f}")

    cache_cap = FRP.select_kv_bucket(len(hdr_ids) + n_paged) + 512
    live_cap = max(2048, len(hdr_ids) + (h_plan.seam_recomputed_tokens if h_plan is not None else 0) + len(tail_ids) + mnt + 512)
    cache = TTQ.PreallocTurboQuantKVCache(model, k_codec_mode="pure3b_lloyd_max", max_seq_len=cache_cap,
                                         keep_bf16_live=True, bf16_live_cap=live_cap)
    fp = _codec_fingerprint(cache.codecs)
    if fp != man["codec_fingerprint"]:
        raise SystemExit("codec fingerprint mismatch between mint and serve; refusing to page")
    buckets = (FRP.select_kv_bucket(len(hdr_ids) + n_paged),)
    t_h = time.perf_counter()
    hdr_t = torch.tensor([hdr_ids], dtype=torch.long, device=dev)
    cap_h = extract_pre_rope_global_kv_batched(model, hdr_t, global_lis=global_lis, k_eq_v_mode=False)
    hdr_kv = {li: (cap_h[li][0][0], cap_h[li][1][0]) for li in global_lis}
    hdr_slide_kv = hdr_slide_bos_pre_kv = None
    if hypic_seam_window > 0:
        hdr_slide_kv, hdr_slide_bos_pre_kv = extract_header_slide_kv_for_hypic(model, hdr_ids)
    hdr_ms = (time.perf_counter() - t_h) * 1000.0
    t_w = time.perf_counter()
    warm = FRP.warmup_fixed_bucket_triton_kernels(model, hdr_kv, global_lis, cache.codecs, cache, buckets=buckets,
                                                  use_bf16_dot=False, k_eq_v_mode=True, k_codec_mode="pure3b_lloyd_max",
                                                  keep_hdr_bf16=True)
    warm_ms = (time.perf_counter() - t_w) * 1000.0
    cg_runner = None
    cg_capture_ms = 0.0
    cg_mode = "disabled"
    if use_cuda_graph and dev.type == "cuda":
        t_cg = time.perf_counter()
        cg_pool = SharedCudaGraphPoolManager(enable_cuda_graph=True)
        cg_runner = Gemma4Paged3BitCudaGraphDecodeRunner(
            model,
            cache,
            max_decode_steps=max(mnt + 16, 128),
            num_splits=64,
            use_bf16_dot=False,
            graph_pool_manager=cg_pool,
            dtype=torch.bfloat16,
        )
        cg_mode = cg_runner.capture()
        torch.cuda.synchronize()
        cg_capture_ms = (time.perf_counter() - t_cg) * 1000.0
        _log(f"CUDAGraph decode captured: mode={cg_mode} in {cg_capture_ms:.1f} ms")
    cache.seq_len = 0
    for li in global_lis:
        cache.layer_len[li] = 0
        cache.bf16_live_len[li] = 0
    cache.slide_k.clear()
    cache.slide_v.clear()
    snap0 = cache.snapshot_state()
    eos = _eos_ids(tok)

    # Upgrade #1: Cached live-tail sliding + BF16 global KV snapshot on mount (prefill tail ONCE, restore in <2 ms).
    tail_snap: dict[str, Any] | None = None
    mount_page_in_ms = 0.0
    tail_mount_prefill_ms = 0.0
    tail_snapshot_mib = 0.0
    if cache_tail_on_mount:
        cache.restore_state(snap0)
        torch.cuda.synchronize()
        t_mp = time.perf_counter()
        layer_gpu_m = {li: {k: v.to(dev, non_blocking=True) for k, v in host[li].items()} for li in global_lis}
        if h_plan is not None and h_cfg is not None:
            hypic_stitch_and_repair_kv(
                model, hdr_kv, layer_gpu_m, h_plan, global_lis, cache.codecs, cache, h_cfg,
                bucket_pad=True, buckets=buckets, k_eq_v_mode=True, k_codec_mode="pure3b_lloyd_max",
                keep_hdr_bf16=True, hdr_slide_kv=hdr_slide_kv, hdr_slide_bos_pre_kv=hdr_slide_bos_pre_kv,
            )
        else:
            FRP.page_packed_blocks_into_triton_cache_fused(
                model, hdr_kv, layer_gpu_m, n_paged, global_lis, cache.codecs,
                cache=cache, bucket_pad=True, buckets=buckets, k_eq_v_mode=True,
                k_codec_mode="pure3b_lloyd_max", keep_hdr_bf16=True,
            )
        del layer_gpu_m
        torch.cuda.synchronize()
        mount_page_in_ms = (time.perf_counter() - t_mp) * 1000.0
        if tail_ids:
            t_tp = time.perf_counter()
            tail_t = torch.tensor([tail_ids], dtype=torch.long, device=dev)
            TTQ.prefill_into_cache_triton(model, tail_t, cache, chunk_size=2048, use_bf16_dot=False)
            del tail_t
            torch.cuda.synchronize()
            tail_mount_prefill_ms = (time.perf_counter() - t_tp) * 1000.0
        tail_snap = cache.snapshot_state(include_bf16_live=True)
        tail_snapshot_mib = round(TTQ.PreallocTurboQuantKVCache.snapshot_memory_mib(tail_snap), 2)
        torch.cuda.empty_cache()

    _log(f"cold boot: verify {verify_ms:.0f} ms, mount {mount_ms:.0f} ms, header sink {hdr_ms:.0f} ms, "
         f"Triton warmup {warm_ms / 1000:.1f}s, CUDAGraph {cg_capture_ms:.0f} ms ({cg_mode}); "
         f"paged {n_paged:,} tok ({len(body_units)} units) + live tail {len(tail_ids)} tok"
         + (f" [cached tail on mount: {tail_mount_prefill_ms:.1f} ms, snap {tail_snapshot_mib:.1f} MiB]"
            if cache_tail_on_mount else ""))

    questions = man["plan_questions"]
    plan_like = {"question_template": man["question_template"]}
    rows: list[dict] = []
    first_logits_3b: list[Any] = []
    cg_parity_gate: dict[str, Any] | None = None
    for qi, q in enumerate(questions):
        q_ids = _question_ids(tok, plan_like, q)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if cache_tail_on_mount and tail_snap is not None:
            cache.restore_state(tail_snap)
            torch.cuda.synchronize()
            page_ms = (time.perf_counter() - t0) * 1000.0
            h2d_ms = 0.0
            hypic_seam_ms = 0.0
            qt = torch.tensor([q_ids], dtype=torch.long, device=dev)
        else:
            cache.restore_state(snap0)
            layer_gpu = {li: {k: v.to(dev, non_blocking=True) for k, v in host[li].items()} for li in global_lis}
            torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - t0) * 1000.0
            hypic_seam_ms = 0.0
            if h_plan is not None and h_cfg is not None:
                h_out = hypic_stitch_and_repair_kv(
                    model, hdr_kv, layer_gpu, h_plan, global_lis, cache.codecs, cache, h_cfg,
                    bucket_pad=True, buckets=buckets, k_eq_v_mode=True, k_codec_mode="pure3b_lloyd_max",
                    keep_hdr_bf16=True, hdr_slide_kv=hdr_slide_kv, hdr_slide_bos_pre_kv=hdr_slide_bos_pre_kv,
                )
                hypic_seam_ms = float(h_out["hypic_seam_ms"])
            else:
                FRP.page_packed_blocks_into_triton_cache_fused(model, hdr_kv, layer_gpu, n_paged, global_lis, cache.codecs,
                                                               cache=cache, bucket_pad=True, buckets=buckets, k_eq_v_mode=True,
                                                               k_codec_mode="pure3b_lloyd_max", keep_hdr_bf16=True)
            torch.cuda.synchronize()
            page_ms = (time.perf_counter() - t0) * 1000.0
            del layer_gpu
            qt = torch.tensor([tail_ids + q_ids], dtype=torch.long, device=dev)
        capd: dict[str, Any] = {}

        def _lp(gen, logits, capd=capd):
            if not gen and "first" not in capd:
                capd["first"] = logits.detach().float().cpu()
            return logits

        if cg_runner is not None:
            snap_paged = (tail_snap if (cache_tail_on_mount and tail_snap is not None) else cache.snapshot_state()) if qi == 0 else None
            o = cg_runner.generate_from_cache(
                qt, max_new_tokens=mnt, eos_ids=eos, chunk_size=2048,
                logits_processor=_lp, capture_step1_logits=(qi == 0),
            )
        else:
            snap_paged = None
            o = TTQ.generate_from_cache_triton(model, cache, qt, max_new_tokens=mnt, eos_ids=eos, chunk_size=2048,
                                               use_bf16_dot=False, logits_processor=_lp)
        torch.cuda.synchronize()
        ttft = page_ms + float(o["query_prefill_s"]) * 1000.0 + float(o["first_tok_upper_ms"])
        ans = tok.decode([t for t in o["generated_ids"] if t not in eos], skip_special_tokens=True).strip()
        ok = grade_answer(q, ans)
        first_logits_3b.append(capd.get("first"))
        row = {"id": q["id"], "kind": q["kind"], "question": q["question"], "answer_3bit": ans, "pass_3bit": ok,
               "page_in_ms": round(page_ms, 2), "h2d_ms": round(h2d_ms, 2),
               "fused_rope_repack_ms": round(page_ms - h2d_ms - hypic_seam_ms, 2),
               "hypic_seam_ms": round(hypic_seam_ms, 2),
               "live_prefill_tokens": int(qt.shape[1]), "live_prefill_ms": round(float(o["query_prefill_s"]) * 1000.0, 1),
               "first_tok_ms": o["first_tok_upper_ms"], "ttft_3bit_ms": round(ttft, 1),
               "decode_tok_s_3bit": o["decode_tok_s"], "gen_tokens_3bit": len(o["generated_ids"]),
               "used_cuda_graph": bool(o.get("used_cuda_graph", False)),
               "peak_vram_3bit_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "kv_cache_active_mib_3bit": o["kv_cache_mib"], "first_token_3bit": int(o["generated_ids"][0]),
               "gen_ids_3bit": o["generated_ids"],
               "truth": q.get("truth_lines") or q.get("truth_sites")}
        rows.append(row)
        _log(f"Q{q['id']} 3bit: page-in {page_ms:.1f} ms, TTFT {ttft:.0f} ms, {o['decode_tok_s']} tok/s "
             f"({'CUDAGraph' if row['used_cuda_graph'] else 'eager'}), peak "
             f"{row['peak_vram_3bit_gib']} GiB, {'PASS' if ok else 'FAIL'} | {ans[:160]!r}")

        # Mandatory Q0 CUDAGraph vs Eager Triton parity gate (same paged cache state)
        if cg_runner is not None and qi == 0 and snap_paged is not None:
            cache.restore_state(snap_paged)
            cap_e: dict[str, Any] = {}

            def _lp_e(gen, logits, cap_e=cap_e):
                if len(gen) == 1 and "step1" not in cap_e:
                    cap_e["step1"] = logits.detach().float().cpu()
                return logits

            oe = TTQ.generate_from_cache_triton(model, cache, qt, max_new_tokens=mnt, eos_ids=eos, chunk_size=2048,
                                                use_bf16_dot=False, logits_processor=_lp_e)
            torch.cuda.synchronize()
            l_cg = o.get("step1_logits")
            l_eg = cap_e.get("step1")
            s1_argmax = False
            s1_cos = 0.0
            s1_maxdiff = float("inf")
            if l_cg is not None and l_eg is not None:
                a_v, b_v = l_cg.view(-1), l_eg.view(-1)
                s1_argmax = int(a_v.argmax()) == int(b_v.argmax())
                s1_cos = round(float(torch.nn.functional.cosine_similarity(a_v, b_v, dim=0)), 6)
                s1_maxdiff = round(float((a_v - b_v).abs().max()), 5)
            gen_cg = list(o["generated_ids"])
            gen_eg = list(oe["generated_ids"])
            n_match = 0
            for t_a, t_b in zip(gen_cg, gen_eg):
                if t_a != t_b:
                    break
                n_match += 1
            spd = round(float(o["decode_tok_s"]) / max(1e-9, float(oe["decode_tok_s"])), 2) if oe["decode_tok_s"] else 0.0
            gate_ok = bool(s1_argmax and s1_cos >= 0.9999)
            cg_parity_gate = {
                "question_id": q["id"],
                "step1_argmax_match": s1_argmax,
                "step1_logit_cosine": s1_cos,
                "step1_max_abs_diff": s1_maxdiff,
                "multi_step_exact_match": gen_cg == gen_eg,
                "multi_step_prefix_match": n_match,
                "multi_step_total": max(len(gen_cg), len(gen_eg)),
                "decode_tok_s_eager": float(oe["decode_tok_s"]),
                "decode_tok_s_cudagraph": float(o["decode_tok_s"]),
                "cudagraph_speedup": spd,
                "parity_gate_pass": gate_ok,
            }
            _log(f"CUDAGraph parity gate (Q0): step1 argmax={s1_argmax}, cos={s1_cos}, max_diff={s1_maxdiff}, "
                 f"multi-step={n_match}/{max(len(gen_cg), len(gen_eg))} exact={gen_cg == gen_eg}, "
                 f"eager={oe['decode_tok_s']} -> CUDAGraph={o['decode_tok_s']} tok/s ({spd}x) | "
                 f"{'PASS' if gate_ok else 'FAIL'}")
            del snap_paged
    cache_alloc_mib = round(cache.allocated_mib(), 1)
    if cg_runner is not None:
        del cg_runner
    if tail_snap is not None:
        del tail_snap
    del cache, snap0
    torch.cuda.empty_cache()

    # ---------------- Optional diagnostic ablations (same process, same weights) ----------------
    ablations: dict[str, Any] = {}
    abl_logits: dict[str, list] = {}
    abl_list = [v for v in os.environ.get("KVH_TIERB3_ABLATIONS", "").split(",") if v]
    if (
        os.environ.get("KVH_TIERB3_AUTO_HYPIC") == "1"
        and hypic_seam_window == 0
        and sum(1 for r in rows if r["pass_3bit"]) < len(rows)
        and "hypic_w32" not in abl_list
    ):
        abl_list.append("hypic_w32")
    for vname in abl_list:
        try:
            if vname.startswith("hypic_w"):
                w_ab = int(vname.split("hypic_w", 1)[1])
                h_cfg_a, h_plan_a = _make_hypic(w_ab)
                lcap_a = max(2048, len(hdr_ids) + h_plan_a.seam_recomputed_tokens + len(tail_ids) + mnt + 512)
                c2 = TTQ.PreallocTurboQuantKVCache(model, k_codec_mode="pure3b_lloyd_max", max_seq_len=cache_cap,
                                                  keep_bf16_live=True, bf16_live_cap=lcap_a)
                t_a = time.perf_counter()
                hsk_a, hsb_a = extract_header_slide_kv_for_hypic(model, hdr_ids)
                FRP.warmup_fixed_bucket_triton_kernels(model, hdr_kv, global_lis, c2.codecs, c2, buckets=buckets,
                                                       use_bf16_dot=False, k_eq_v_mode=True,
                                                       k_codec_mode="pure3b_lloyd_max", keep_hdr_bf16=True)
                cg2 = None
                if use_cuda_graph and dev.type == "cuda":
                    cg2 = Gemma4Paged3BitCudaGraphDecodeRunner(
                        model, c2, max_decode_steps=max(mnt + 16, 128), num_splits=64,
                        use_bf16_dot=False, graph_pool_manager=SharedCudaGraphPoolManager(enable_cuda_graph=True),
                        dtype=torch.bfloat16,
                    )
                    cg2.capture()
                c2.seq_len = 0
                for li in global_lis:
                    c2.layer_len[li] = 0
                    c2.bf16_live_len[li] = 0
                c2.slide_k.clear()
                c2.slide_v.clear()
                torch.cuda.synchronize()
                setup_ms = (time.perf_counter() - t_a) * 1000.0
                s2 = c2.snapshot_state()
                vrows, vlog = [], []
                for q in questions:
                    c2.restore_state(s2)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    lg = {li: {k: v.to(dev, non_blocking=True) for k, v in host[li].items()} for li in global_lis}
                    h_out_a = hypic_stitch_and_repair_kv(
                        model, hdr_kv, lg, h_plan_a, global_lis, c2.codecs, c2, h_cfg_a,
                        bucket_pad=True, buckets=buckets, k_eq_v_mode=True, k_codec_mode="pure3b_lloyd_max",
                        keep_hdr_bf16=True, hdr_slide_kv=hsk_a, hdr_slide_bos_pre_kv=hsb_a,
                    )
                    del lg
                    torch.cuda.synchronize()
                    pg = (time.perf_counter() - t0) * 1000.0
                    capd2: dict[str, Any] = {}

                    def _lp_h(gen, logits, capd2=capd2):
                        if not gen and "first" not in capd2:
                            capd2["first"] = logits.detach().float().cpu()
                        return logits

                    ids2 = tail_ids + _question_ids(tok, plan_like, q)
                    qt2 = torch.tensor([ids2], dtype=torch.long, device=dev)
                    if cg2 is not None:
                        o2 = cg2.generate_from_cache(qt2, max_new_tokens=mnt, eos_ids=eos, chunk_size=2048,
                                                     logits_processor=_lp_h)
                    else:
                        o2 = TTQ.generate_from_cache_triton(model, c2, qt2,
                                                            max_new_tokens=mnt, eos_ids=eos, chunk_size=2048,
                                                            use_bf16_dot=False, logits_processor=_lp_h)
                    ans2 = tok.decode([t for t in o2["generated_ids"] if t not in eos], skip_special_tokens=True).strip()
                    ttft2 = round(pg + float(o2["query_prefill_s"]) * 1000.0 + float(o2["first_tok_upper_ms"]), 1)
                    vrows.append({"id": q["id"], "answer": ans2, "pass": grade_answer(q, ans2),
                                  "page_plus_seam_ms": round(pg, 2), "hypic_seam_ms": round(float(h_out_a["hypic_seam_ms"]), 2),
                                  "ttft_ms": ttft2, "decode_tok_s": o2["decode_tok_s"],
                                  "used_cuda_graph": bool(o2.get("used_cuda_graph", False))})
                    vlog.append(capd2.get("first"))
                    _log(f"ablation {vname} Q{q['id']}: seam {h_out_a['hypic_seam_ms']:.0f} ms, TTFT {ttft2:.0f} ms, "
                         f"{o2['decode_tok_s']} tok/s, {'PASS' if vrows[-1]['pass'] else 'FAIL'} | {ans2[:140]!r}")
                ablations[vname] = {
                    "setup_ms": round(setup_ms, 1), "rows": vrows,
                    "pass": sum(1 for r in vrows if r["pass"]), "n": len(vrows),
                    "units": len(body_units),
                    "seam_window": w_ab, "seam_tokens": h_plan_a.seam_recomputed_tokens,
                    "seam_recompute_fraction": round(h_plan_a.seam_recomputed_tokens / max(1, n_tok), 4),
                    "recompute_fraction": round((h_plan_a.seam_recomputed_tokens + len(tail_ids)) / max(1, n_tok), 4),
                }
                abl_logits[vname] = vlog
                if cg2 is not None:
                    del cg2
                del c2, s2
                torch.cuda.empty_cache()
                continue
            kmode = "2b_qjl" if "2bqjl" in vname else "pure3b_lloyd_max"
            live = "bf16live" in vname
            full = vname.startswith("fullprefill")
            c2 = TTQ.PreallocTurboQuantKVCache(model, k_codec_mode=kmode, max_seq_len=cache_cap + 2048,
                                              keep_bf16_live=live, bf16_live_cap=2048)
            t_a = time.perf_counter()
            if full:
                ctx_all = hdr_ids + [t for b in blocks for t in b["token_ids"]]
                TTQ.prefill_into_cache_triton(model, torch.tensor([ctx_all], dtype=torch.long, device=dev), c2,
                                              chunk_size=2048, use_bf16_dot=False)
            else:
                FRP.warmup_fixed_bucket_triton_kernels(model, hdr_kv, global_lis, c2.codecs, c2, buckets=buckets,
                                                       use_bf16_dot=False, k_eq_v_mode=True, k_codec_mode=kmode,
                                                       keep_hdr_bf16=live)
                c2.seq_len = 0
                for li in global_lis:
                    c2.layer_len[li] = 0
                    if live:
                        c2.bf16_live_len[li] = 0
                c2.slide_k.clear()
                c2.slide_v.clear()
            torch.cuda.synchronize()
            setup_ms = (time.perf_counter() - t_a) * 1000.0
            s2 = c2.snapshot_state()
            vrows, vlog = [], []
            for q in questions:
                c2.restore_state(s2)
                t0 = time.perf_counter()
                if not full:
                    lg = {li: {k: v.to(dev) for k, v in host[li].items()} for li in global_lis}
                    FRP.page_packed_blocks_into_triton_cache_fused(model, hdr_kv, lg, n_paged, global_lis, c2.codecs,
                                                                   cache=c2, bucket_pad=True, buckets=buckets,
                                                                   k_eq_v_mode=True, k_codec_mode=kmode, keep_hdr_bf16=live)
                    del lg
                torch.cuda.synchronize()
                pg = (time.perf_counter() - t0) * 1000.0
                capd2: dict[str, Any] = {}

                def _lp2(gen, logits, capd2=capd2):
                    if not gen and "first" not in capd2:
                        capd2["first"] = logits.detach().float().cpu()
                    return logits

                ids2 = _question_ids(tok, plan_like, q) if full else tail_ids + _question_ids(tok, plan_like, q)
                o2 = TTQ.generate_from_cache_triton(model, c2, torch.tensor([ids2], dtype=torch.long, device=dev),
                                                    max_new_tokens=mnt, eos_ids=eos, chunk_size=2048,
                                                    use_bf16_dot=False, logits_processor=_lp2)
                ans2 = tok.decode([t for t in o2["generated_ids"] if t not in eos], skip_special_tokens=True).strip()
                vrows.append({"id": q["id"], "answer": ans2, "pass": grade_answer(q, ans2),
                              "ttft_ms": round(pg + float(o2["query_prefill_s"]) * 1000.0 + float(o2["first_tok_upper_ms"]), 1)})
                vlog.append(capd2.get("first"))
                _log(f"ablation {vname} Q{q['id']}: {'PASS' if vrows[-1]['pass'] else 'FAIL'} | {ans2[:140]!r}")
            ablations[vname] = {"setup_ms": round(setup_ms, 1), "rows": vrows,
                                "pass": sum(1 for r in vrows if r["pass"]), "n": len(vrows)}
            abl_logits[vname] = vlog
            del c2, s2
            torch.cuda.empty_cache()
        except Exception as exc:  # diagnostic only; report
            ablations[vname] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
            _log(f"ablation {vname} FAILED: {ablations[vname]['error']}")
            torch.cuda.empty_cache()
    del host
    bf16_first: list[Any] = [None] * len(questions)

    # ---------------- BF16 baseline: full prefill of the identical token sequence, HF DynamicCache ----------------
    from transformers import DynamicCache

    ctx_ids = hdr_ids + [t for b in blocks for t in b["token_ids"]]
    bf16_err = None

    def _bf16_one(full: list[int], chunk: int) -> tuple[list[int], Any, float, float]:
        try:
            past = DynamicCache(config=model.config)
        except TypeError:
            past = DynamicCache()
        x = torch.tensor([full], dtype=torch.long, device=dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, x.shape[1], chunk):
                out = model(input_ids=x[:, s:s + chunk], past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
            fl = out.logits[:, -1, :].float()
            gen = [int(fl.argmax(-1).item())]
            torch.cuda.synchronize()
            ttft_b = (time.perf_counter() - t0) * 1000.0
            del out
            t_d = time.perf_counter()
            for _ in range(mnt - 1):
                if gen[-1] in eos:
                    break
                o2 = model(input_ids=torch.tensor([[gen[-1]]], device=dev), past_key_values=past, use_cache=True, logits_to_keep=1)
                past = o2.past_key_values
                gen.append(int(o2.logits[:, -1, :].argmax(-1).item()))
            torch.cuda.synchronize()
            dec_s = time.perf_counter() - t_d
        del past, x
        return gen, fl.detach().cpu(), ttft_b, dec_s

    chunk = int(bf16_chunk)
    for qi, q in enumerate(questions):
        row = rows[qi]
        full = ctx_ids + _question_ids(tok, plan_like, q)
        got = None
        while got is None:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                got = _bf16_one(full, chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if chunk <= 256:
                    bf16_err = "OOM at prefill chunk 256"
                    break
                _log(f"Q{q['id']} bf16 OOM at chunk {chunk}; retrying with chunk 256")
                chunk = 256
            except Exception as exc:  # report, never hide
                bf16_err = f"{type(exc).__name__}: {exc}"[:500]
                break
        if got is None:
            row["bf16_error"] = bf16_err
            _log(f"Q{q['id']} bf16 baseline FAILED: {bf16_err}")
            continue
        gen, lb, ttft_b, dec_s = got
        bf16_first[qi] = lb
        ans_b = tok.decode([t for t in gen if t not in eos], skip_special_tokens=True).strip()
        l3 = first_logits_3b[qi]
        par: dict[str, Any] = {}
        if l3 is not None:
            a, b = l3.view(-1), lb.view(-1)
            top3 = set(torch.topk(a, 5).indices.tolist())
            topb = set(torch.topk(b, 5).indices.tolist())
            pb = torch.softmax(b, -1)
            kl = float((pb * (torch.log_softmax(b, -1) - torch.log_softmax(a, -1))).sum())
            par = {"first_token_match": int(a.argmax()) == int(b.argmax()), "top5_overlap": len(top3 & topb),
                   "logit_cosine": round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 5),
                   "max_abs_logit_diff": round(float((a - b).abs().max()), 4), "kl_bf16_to_3bit": round(kl, 5)}
        row.update({"answer_bf16": ans_b, "pass_bf16": grade_answer(q, ans_b), "ttft_bf16_ms": round(ttft_b, 1),
                    "full_prefill_tokens": len(full), "bf16_chunk": chunk,
                    "decode_tok_s_bf16": round((len(gen) - 1) / dec_s, 2) if dec_s > 0 and len(gen) > 1 else 0.0,
                    "peak_vram_bf16_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    "same_full_answer": gen == row["gen_ids_3bit"], "parity": par})
        _log(f"Q{q['id']} bf16: TTFT {ttft_b:.0f} ms, peak {row['peak_vram_bf16_gib']} GiB, "
             f"{'PASS' if row['pass_bf16'] else 'FAIL'}, parity {par} | {ans_b[:160]!r}")
    for r in rows:
        r.pop("gen_ids_3bit", None)
    for vname, vlog in abl_logits.items():
        for qi, l3 in enumerate(vlog):
            lb = bf16_first[qi]
            if l3 is not None and lb is not None:
                x, y = l3.view(-1), lb.view(-1)
                pb = torch.softmax(y, -1)
                kl = float((pb * (torch.log_softmax(y, -1) - torch.log_softmax(x, -1))).sum())
                ablations[vname]["rows"][qi]["first_token_match"] = int(x.argmax()) == int(y.argmax())
                ablations[vname]["rows"][qi]["logit_cosine"] = round(float(torch.nn.functional.cosine_similarity(x, y, dim=0)), 5)
                ablations[vname]["rows"][qi]["kl_bf16_to_3bit"] = round(kl, 5)

    def _med(key):
        xs = sorted(r[key] for r in rows if isinstance(r.get(key), (int, float)))
        return round(xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2, 2) if xs else None

    res = {
        "phase": "serve", "env": _env(), "model_load_s": load_s, "verify_ms": round(verify_ms, 1),
        "mount_ms": round(mount_ms, 1), "header_sink_ms": round(hdr_ms, 1), "triton_warmup_ms": round(warm_ms, 1),
        "cache_tail_on_mount": bool(cache_tail_on_mount),
        "mount_page_in_ms": round(mount_page_in_ms, 2),
        "tail_mount_prefill_ms": round(tail_mount_prefill_ms, 2),
        "tail_snapshot_mib": round(tail_snapshot_mib, 2),
        "loaded_from_w4a16_cache": bool(load_stats.get("loaded_from_w4a16_cache", False)),
        "cudagraph_enabled": bool(use_cuda_graph and dev.type == "cuda"),
        "cudagraph_mode": cg_mode,
        "cudagraph_capture_ms": round(cg_capture_ms, 1),
        "cudagraph_parity_gate": cg_parity_gate,
        "warmup_detail": {k: v for k, v in (warm or {}).items() if isinstance(v, (int, float, str, bool))},
        "paged_tokens": n_paged, "paged_units": len(body_units), "live_tail_tokens": len(tail_ids), "header_tokens": len(hdr_ids),
        "context_tokens_total": len(ctx_ids), "cache_allocated_mib_3bit": cache_alloc_mib,
        "left_ctx_tokens": int(man.get("left_ctx_tokens", 0)),
        "segment_tokens": int(man.get("segment_tokens", BLOCK_MAX_TOKENS)),
        "hypic_seam_window": int(hypic_seam_window),
        "hypic_seam_tokens": int(h_plan.seam_recomputed_tokens) if h_plan is not None else 0,
        "hypic_seam_recompute_fraction": round((h_plan.seam_recomputed_tokens if h_plan is not None else 0) / max(1, n_tok), 4),
        "hypic_recompute_fraction": round(((h_plan.seam_recomputed_tokens if h_plan is not None else 0) + len(tail_ids)) / max(1, n_tok), 4),
        "questions": rows, "ablations": ablations, "max_new_tokens": mnt, "bf16_chunk": bf16_chunk, "bf16_error": bf16_err,
        "pass_3bit": sum(1 for r in rows if r["pass_3bit"]), "pass_bf16": sum(1 for r in rows if r.get("pass_bf16")),
        "n_questions": len(rows),
        "first_token_match": sum(1 for r in rows if r.get("parity", {}).get("first_token_match")),
        "page_in_ms_p50": _med("page_in_ms"), "ttft_3bit_ms_p50": _med("ttft_3bit_ms"), "ttft_bf16_ms_p50": _med("ttft_bf16_ms"),
        "decode_tok_s_3bit_p50": _med("decode_tok_s_3bit"), "decode_tok_s_bf16_p50": _med("decode_tok_s_bf16"),
        "peak_vram_3bit_gib_max": max((r["peak_vram_3bit_gib"] for r in rows), default=None),
        "peak_vram_bf16_gib_max": max((r.get("peak_vram_bf16_gib", 0) for r in rows), default=None),
    }
    if res["ttft_bf16_ms_p50"] and res["ttft_3bit_ms_p50"]:
        res["ttft_speedup"] = round(res["ttft_bf16_ms_p50"] / res["ttft_3bit_ms_p50"], 2)
    if res["peak_vram_bf16_gib_max"] and res["peak_vram_3bit_gib_max"]:
        res["peak_vram_ratio_bf16_over_3bit"] = round(res["peak_vram_bf16_gib_max"] / res["peak_vram_3bit_gib_max"], 3)
    return res


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - GPU entry
    ap = argparse.ArgumentParser(prog="python -m kvhawk.demo_tierb_3bit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mint")
    m.add_argument("--plan", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--json", required=True)
    m.add_argument("--segment-tokens", type=int, default=int(os.environ.get("KVH_TIERB3_SEGMENT", DEFAULT_SEGMENT_TOKENS)))
    m.add_argument("--left-ctx", type=int, default=int(os.environ.get("KVH_TIERB3_LEFT_CTX", DEFAULT_LEFT_CTX_TOKENS)))
    m.add_argument("--w4a16-cache-dir", default=os.environ.get("KVH_W4A16_CACHE_DIR") or None)
    s = sub.add_parser("serve")
    s.add_argument("--image", required=True)
    s.add_argument("--json", required=True)
    s.add_argument("--max-new-tokens", type=int, default=None)
    s.add_argument("--hypic-seam-window", type=int, default=int(os.environ.get("KVH_TIERB3_HYPIC_SEAM", DEFAULT_HYPIC_SEAM_WINDOW)))
    s.add_argument("--no-cuda-graph", action="store_true",
                   default=(os.environ.get("KVH_TIERB3_CUDAGRAPH", "1") == "0"))
    s.add_argument("--no-cache-tail", action="store_true",
                   default=(os.environ.get("KVH_TIERB3_CACHE_TAIL", "1") == "0"))
    s.add_argument("--w4a16-cache-dir", default=os.environ.get("KVH_W4A16_CACHE_DIR") or None)
    a = ap.parse_args(argv)
    if a.cmd == "mint":
        res = mint_kvimage(
            Path(a.plan),
            Path(a.out),
            segment_tokens=a.segment_tokens,
            left_ctx_tokens=a.left_ctx,
            w4a16_cache_dir=a.w4a16_cache_dir,
        )
    else:
        res = serve_kvimage(
            Path(a.image),
            max_new_tokens=a.max_new_tokens,
            hypic_seam_window=a.hypic_seam_window,
            use_cuda_graph=(not a.no_cuda_graph),
            cache_tail_on_mount=(not a.no_cache_tail),
            w4a16_cache_dir=a.w4a16_cache_dir,
        )
    Path(a.json).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    _log(f"{a.cmd} done -> {a.json}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
