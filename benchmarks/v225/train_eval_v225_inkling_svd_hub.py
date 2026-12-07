#!/usr/bin/env python3
"""KVHawk v2.2.5 — Phase 2 Step (b): `Inkling-2-Mini` <-> Frozen `v2.3.4` SVD Hub.

Trains strictly the `< 15.0 MB` FP16 pointwise `InvertedTrickshotKVKeySpoke` for
`thinkingmachines/Inkling-2-Mini` (8 global NoPE virtual layers `[5,11,17,23,29,35,41,47]`,
`65% K / 35% V`, `0` active parametrizations, `0` conv1d) anchored against:
  - Frozen `v2.3.4` un-whitened SVD Hub (`v234_stage1_frozen_hub.pt`)
  - Frozen `v2.3.4` `google/gemma-4-E2B-it` `.kvkey` spoke (`v234_stage1_e2b_kvkey_fp16.pt`)

Cross-tokenizer wire protocol (Lock 4):
  - Strictly `(utf8_byte_spans, hub_K, hub_V)` via `Utf8SpanLattice(max_chunk_bytes=6)`
    (`last_subword` pooling across `Inkling-2-Mini` BPE <-> `Gemma-4-E2B` SentencePiece).
  - ZERO source token IDs on the wire (`validate_wire_packet` enforced).

Training recipe (exact `v2.3.4` recipe):
  - Task-blind external zero-`kvhawk` continuation corpus (`>= 1.5M` tokens, zero QA).
  - Stage-0 (`1,500` feature-only steps): direct Pre-RoPE/NoPE K-cosine + consumer-aggregated
    `W_O^T W_O` `cave_value_loss` + Frozen SVD Hub anchor.
  - Stage-1 (`500` BF16 steps -> save Pre-QAT `v225_inkling_bf16_kvkey_fp16.pt` -> `300`
    3-bit STE QAT steps) with BOS-intact clean-suffix `w_t = 0.05 + clip(NLL_clean - NLL_ora, 0, 5)`
    normalized by `w.sum().clamp_min(1.0)` + `key_routing_kl` + `0.25` feature anchor.

Strict Zero-Shot Evaluation (locked `v2.2.8-eval-rev4`, `max_new_tokens` floor `48`):
  - Evaluates BOTH directions (`Inkling->E2B` and `E2B->Inkling`) in BOTH `bf16` and `3bit`
    across all 6 control arms + `mounted` with `ZeroPrefixLeakageGuard`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from benchmarks.v228.train_v226_clean_taskblind import build_taskblind_continuation_corpus
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
    Utf8Span,
    Utf8SpanLattice,
    extract_hf_token_byte_spans,
)
from kvhawk.light.trickshot import (
    InvertedTrickshotKVKeySpoke,
    InvertedTrickshotSpokeConfig,
    apply_rotary_pos_emb_torch,
    bake_cayley_for_export,
    cave_value_loss,
    count_active_parametrizations,
    coupled_attn_output_wo_loss,
    key_routing_kl_loss,
)
from kvhawk.looped_kv_adapter import INKLING2_MINI_DEFAULT_CONFIG, LoopedKVGeometry
from scripts.measure_platos_cave import cave_nullspace_ratio

E2B_MODEL_ID = "google/gemma-4-E2B-it"
INKLING_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
INKLING_GLOBAL_VIRTUAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
E2B_GLOBAL_LAYERS: tuple[int, ...] = (4, 9, 14)
INKLING_MAX_BYTES = int(15.0 * 1024 * 1024)
E2B_MAX_BYTES = int(9.0 * 1024 * 1024)

# Execution order of physical global layers in Inkling-2-Mini (24 phys -> 48 virtual):
# phys 5 (preamble), phys 11/17 x3 passes (loop core), phys 23 (epilogue).
INKLING_PHYS_CALL_TO_VIRTUAL: dict[int, tuple[int, ...]] = {
    5: (5,),
    11: (11, 29, 41),
    17: (17, 35, 47),
    23: (23,),
}
INKLING_VIRTUAL_TO_PHYS: dict[int, int] = {
    v: p for p, vs in INKLING_PHYS_CALL_TO_VIRTUAL.items() for v in vs
}

INKLING_CHAT_HEADER = (
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>"
)
INKLING_CHAT_QUERY_TRAILER = "<|end_message|><|message_model|><|content_text|>"
INKLING_CHAT_TURN2_PREFIX = "<|end_message|><|message_user|><|content_text|>"


def _log(msg: str) -> None:
    print(f"[v225-svd {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class V225SvdHubTrainConfig:
    """Training hyperparameters matching the winning `v2.3.4` SVD-Hub recipe."""

    stage0_steps: int = 1500
    stage0_lr: float = 1e-3
    stage0_min_lr: float = 2e-4
    stage0_batch_tokens: int = 1024
    stage0_train_seqs: int = 360
    stage0_val_seqs: int = 32
    stage0_seq_max_tokens: int = 240

    stage1_bf16_steps: int = 500
    stage1_qat_steps: int = 300
    stage1_bank_size: int = 240
    stage1_lr: float = 3e-4
    stage1_min_lr: float = 6e-5

    weight_decay: float = 1e-2
    min_corpus_tokens: int = 1_500_000
    max_seq_tokens: int = 208
    min_seq_tokens: int = 160
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    fluency_floor: float = 0.05
    delta_nll_cap: float = 5.0

    lambda_logit_kl: float = 1.0
    lambda_key_kl: float = 0.75
    lambda_coupled_wo: float = 0.5
    lambda_o_cos: float = 0.5
    lambda_feature_anchor: float = 0.25
    lambda_warm_start: float = 0.20
    lambda_warm_end: float = 0.05
    seed: int = 2026225

    @property
    def stage1_total_steps(self) -> int:
        return self.stage1_bf16_steps + self.stage1_qat_steps


# ---------------------------------------------------------------------------
# 1. Integrity, Formatting & Cross-Tokenizer Span Helpers
# ---------------------------------------------------------------------------


def verify_locked_strict_eval_sha() -> str:
    """Verify `benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256` before training or eval."""
    sha_file = _REPO_ROOT / "benchmarks" / "v228" / "EVAL_KVLIGHT_STRICT.sha256"
    eval_file = _REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"
    if not sha_file.exists() or not eval_file.exists():
        raise FileNotFoundError(f"Missing strict eval lock files: {sha_file}, {eval_file}")
    expected_line = sha_file.read_text(encoding="utf-8").strip().splitlines()[0]
    expected_sha = expected_line.split()[0]
    h = hashlib.sha256()
    with eval_file.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"Strict eval SHA mismatch: expected {expected_sha}, got {actual_sha}")
    _log(f"Verified locked v2.2.8-eval-rev4 SHA-256: {actual_sha}")
    return actual_sha


def _cosine_anneal(step: int, total_steps: int, start_val: float, end_val: float) -> float:
    frac = min(1.0, max(0.0, float(step - 1) / float(max(1, total_steps - 1))))
    return float(end_val) + 0.5 * (float(start_val) - float(end_val)) * (1.0 + math.cos(math.pi * frac))


def _fit_ridge(x: np.ndarray, y: np.ndarray, reg: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered linear ridge `y_hat = (x - mu_x) @ W + mu_y`."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    mu_x = xf.mean(axis=0, keepdims=True)
    mu_y = yf.mean(axis=0, keepdims=True)
    xc = xf - mu_x
    yc = yf - mu_y
    a = xc.T @ xc + float(reg) * np.eye(xc.shape[1], dtype=np.float64)
    w = np.linalg.solve(a, xc.T @ yc)
    return w.astype(np.float32), mu_x.reshape(-1).astype(np.float32), mu_y.reshape(-1).astype(np.float32)


def _k_cosine_stats_np(k_hat: np.ndarray, k_nat: np.ndarray) -> dict[str, float]:
    kh = np.asarray(k_hat, dtype=np.float32)
    kn = np.asarray(k_nat, dtype=np.float32)
    dot = np.sum(kh * kn, axis=-1)
    nh = np.linalg.norm(kh, axis=-1)
    nn = np.linalg.norm(kn, axis=-1)
    cos = np.clip(dot / np.maximum(nh * nn, 1e-8), -1.0, 1.0)
    mean_cos = float(np.mean(cos))
    theta_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
    return {
        "mean_cos_k": round(mean_cos, 4),
        "theta_eff_deg": round(theta_deg, 2),
        "k_norm_ratio": round(float(np.mean(nh) / max(float(np.mean(nn)), 1e-8)), 4),
    }


def _direct_k_cosine_and_norm_loss(k_hat: Any, k_nat: Any) -> Any:
    import torch.nn.functional as F

    kh = k_hat.float()
    kn = k_nat.float()
    cos_loss = (1.0 - F.cosine_similarity(kh, kn, dim=-1)).mean()
    rel_l2 = (kh - kn).pow(2).sum() / kn.pow(2).sum().clamp(min=1e-8)
    return cos_loss + 0.10 * rel_l2


def _extract_body_byte_spans(
    tokenizer: Any,
    hdr_str: str,
    body_text: str,
) -> tuple[list[int], int, list[tuple[int, int]]]:
    """Tokenize `hdr_str + body_text` and return `(full_ids, hdr_tok_len, body_byte_spans)`."""
    full_str = hdr_str + body_text
    full_ids, full_byte_spans = extract_hf_token_byte_spans(tokenizer, full_str, add_special_tokens=False)
    hdr_byte_len = len(hdr_str.encode("utf-8"))
    body_byte_len = len(body_text.encode("utf-8"))

    hdr_tok_len = len(full_ids)
    for idx, (bs, be) in enumerate(full_byte_spans):
        if be > hdr_byte_len or (bs >= hdr_byte_len and be >= bs):
            hdr_tok_len = idx
            break
    if hdr_tok_len == 0 and hdr_str:
        hdr_tok_len = 1

    body_spans: list[tuple[int, int]] = []
    for bs, be in full_byte_spans[hdr_tok_len:]:
        s = max(0, min(bs - hdr_byte_len, body_byte_len))
        e = max(s, min(be - hdr_byte_len, body_byte_len))
        body_spans.append((s, e))
    return full_ids, hdr_tok_len, body_spans


def _split_text_at_midpoint(text: str) -> tuple[str, str]:
    """Split continuation text cleanly near midpoint on a whitespace boundary."""
    mid = len(text) // 2
    ws = text.find(" ", mid)
    if ws == -1 or ws > int(len(text) * 0.7):
        ws = text.rfind(" ", 0, mid)
    if ws <= 0 or ws >= len(text) - 8:
        ws = mid
    return text[:ws], text[ws:]


def _format_e2b_prefix_query(
    e2b_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    """Format Gemma-4 prefix + query without touching Inkling tokenizer."""
    sentinel = "__KVHAWK_V225_SPLIT__"
    full_str = e2b_tok.apply_chat_template(
        [{"role": "user", "content": prefix_text + sentinel + query_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    sp = full_str.index(sentinel)
    prefix_str = full_str[:sp]
    query_str = full_str[sp + len(sentinel) :]
    assert prefix_str.endswith(prefix_text), "Gemma-4 prefix template must end with prefix_text"
    hdr_str = prefix_str[: len(prefix_str) - len(prefix_text)]
    p_ids, hdr_len, body_bspans = _extract_body_byte_spans(e2b_tok, hdr_str, prefix_text)
    q_ids = e2b_tok.encode(query_str, add_special_tokens=False)
    return p_ids, hdr_len, body_bspans, q_ids


def _format_inkling_prefix_query(
    ink_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    """Format Inkling-2-Mini prefix + query without touching Gemma-4 tokenizer."""
    p_ids, hdr_len, body_bspans = _extract_body_byte_spans(ink_tok, INKLING_CHAT_HEADER, prefix_text)
    q_ids = ink_tok.encode(query_text + INKLING_CHAT_QUERY_TRAILER, add_special_tokens=False)
    return p_ids, hdr_len, body_bspans, q_ids


def _build_inkling_turn2_ids(ink_tok: Any, query_text: str) -> list[int]:
    return ink_tok.encode(INKLING_CHAT_TURN2_PREFIX + query_text + INKLING_CHAT_QUERY_TRAILER, add_special_tokens=False)


# ---------------------------------------------------------------------------
# 2. Inkling-2-Mini Model Loading, Gram Banks, Seam & Cache Mechanics
# ---------------------------------------------------------------------------


def load_inkling_bf16(model_id: str, device: Any) -> tuple[Any, Any, LoopedKVGeometry, dict[str, Any]]:
    """Load pure BF16 `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForCausalLM`)."""
    import torch
    from transformers import AutoConfig, AutoTokenizer

    try:
        from transformers import Inkling2LoopForCausalLM
    except ImportError as exc:
        raise ImportError(
            "Inkling2LoopForCausalLM requires newer transformers (e.g. git+https://github.com/huggingface/transformers.git)"
        ) from exc

    _log(f"Loading PURE BF16 {model_id} onto {device}...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)

    experts_impl = "eager"
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={"": device},
            experts_implementation="grouped_mm",
        )
        experts_impl = "grouped_mm"
    except Exception as exc:
        _log(f"Inkling grouped_mm fallback to eager: {exc}")
        model = Inkling2LoopForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={"": device},
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    geo = LoopedKVGeometry.from_hf_config(
        cfg.to_dict() if hasattr(cfg, "to_dict") else INKLING2_MINI_DEFAULT_CONFIG,
        model_id=model_id,
    )
    assert tuple(geo.full_attention_cache_indices()) == INKLING_GLOBAL_VIRTUAL_LAYERS, (
        f"Expected {INKLING_GLOBAL_VIRTUAL_LAYERS}, got {geo.full_attention_cache_indices()}"
    )
    vram_gib = (
        round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)
        if torch.cuda.is_available() and str(device) != "cpu"
        else 0.0
    )
    meta = {
        "model_id": model_id,
        "experts_implementation": experts_impl,
        "dtype": str(next(model.parameters()).dtype),
        "num_physical_layers": geo.num_physical_layers,
        "num_virtual_layers": geo.num_virtual_layers,
        "global_virtual_layers": list(INKLING_GLOBAL_VIRTUAL_LAYERS),
        "num_kv_heads": geo.num_key_value_heads,
        "head_dim": geo.head_dim,
        "load_time_s": round(time.perf_counter() - t0, 2),
        "vram_allocated_gib": vram_gib,
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tok, geo, meta


def _build_inkling_loss_banks(
    ink_model: Any,
    global_v_layers: tuple[int, ...],
) -> tuple[dict[int, Any], dict[int, Any], dict[int, float], dict[int, int]]:
    """Build trace-normalized `W_O^T W_O` Cave Gram matrices, `W_O`, scaling, and consumer counts."""
    import torch

    tm = getattr(ink_model, "model", ink_model)
    tc = tm.config
    n_q = int(getattr(tc, "num_attention_heads", 24))
    n_kv = int(getattr(tc, "num_key_value_heads", 8))
    d_head = int(getattr(tc, "head_dim", 128))
    g_size = n_q // n_kv

    gram_bank: dict[int, torch.Tensor] = {}
    w_o_bank: dict[int, torch.Tensor] = {}
    attn_scales: dict[int, float] = {}
    consumer_counts: dict[int, int] = {}

    for v_idx in global_v_layers:
        phys_l = INKLING_VIRTUAL_TO_PHYS[v_idx]
        attn = tm.layers[phys_l].self_attn
        o_mod = attn.o_proj
        w_o = getattr(o_mod, "linear", o_mod).weight.detach()
        w_f = w_o.float().cpu()  # (d_model, n_q * d_head)
        d_model = int(w_f.shape[0])
        w_4d = w_f.reshape(d_model, n_kv, g_size, d_head)
        gram = torch.einsum("mgqd,mgqk->gdk", w_4d, w_4d)
        traces = torch.einsum("gdd->g", gram).clamp(min=1e-12)
        gram = gram * (float(d_head) / traces[:, None, None])

        gram_bank[v_idx] = gram
        w_o_bank[v_idx] = w_o
        attn_scales[v_idx] = float(getattr(attn, "scaling", float(d_head) ** -0.5))
        consumer_counts[v_idx] = 1
    return gram_bank, w_o_bank, attn_scales, consumer_counts


def _make_inkling_hybrid_masks(
    q_len: int,
    full_past_len: int,
    swa_past_len: int,
    device: Any,
    dtype: Any,
    sliding_window: int = 1024,
) -> dict[str, Any]:
    """Additive float causal mask dict for Inkling-2-Mini `eager_attention_forward`."""
    import torch

    min_val = float(torch.finfo(dtype).min)

    def _causal_add(past_l: int, window: int | None = None) -> torch.Tensor:
        total_kv = past_l + q_len
        q_pos = torch.arange(past_l, total_kv, device=device).unsqueeze(1)
        k_pos = torch.arange(0, total_kv, device=device).unsqueeze(0)
        allowed = k_pos <= q_pos
        if window is not None:
            allowed = allowed & ((q_pos - k_pos) < int(window))
        mask = torch.zeros((q_len, total_kv), dtype=dtype, device=device)
        mask.masked_fill_(~allowed, min_val)
        return mask.unsqueeze(0).unsqueeze(0)

    # DynamicCache SlidingWindowLayer stores at most (sliding_window - 1) past tokens.
    swa_eff = (int(sliding_window) - 1) if int(swa_past_len) >= int(sliding_window) else int(swa_past_len)
    return {
        "full_attention": _causal_add(full_past_len, window=None),
        "sliding_attention": _causal_add(swa_eff, window=sliding_window),
        "linear_attention": None,
    }


def _make_e2b_hybrid_mask_for_eval(
    q_len: int,
    full_past_len: int,
    swa_past_len: int,
    device: Any,
) -> dict[str, Any]:
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _make_hybrid_attention_mask

    return _make_hybrid_attention_mask(q_len, full_past_len, swa_past_len, device)


def _move_cache_tensors(cache: Any, target_device: Any, *, clone: bool) -> Any:
    """Move or clone all tensors inside a `DynamicCache` (including `conv_states`) to `target_device`."""
    import torch

    out = copy.deepcopy(cache) if clone else cache
    for ly in out.layers:
        for attr in ("keys", "values", "_sliding_window_tensor", "cumulative_length_linear"):
            val = getattr(ly, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(ly, attr, val.detach().to(target_device))
        cs = getattr(ly, "conv_states", None)
        if isinstance(cs, dict):
            ly.conv_states = {
                k: (v.detach().to(target_device) if isinstance(v, torch.Tensor) else v) for k, v in cs.items()
            }
        elif isinstance(cs, list):
            ly.conv_states = [v.detach().to(target_device) if isinstance(v, torch.Tensor) else v for v in cs]
        if hasattr(ly, "device"):
            ly.device = target_device
    return out


def _pad_batch_right(
    seqs: Sequence[Sequence[int]],
    pad_id: int,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Right-pad variable-length token ID lists into `(input_ids, attention_mask, position_ids)`."""
    import torch

    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for b_idx, seq in enumerate(seqs):
        n = len(seq)
        if n > 0:
            inp[b_idx, :n] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[b_idx, :n] = 1
    pos = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
    return inp, mask, pos


def _slice_batch_cache_item(batch_cache: Any, batch_idx: int, batch_size: int) -> Any:
    """Slice one `batch_idx` out of a batched `DynamicCache` into a CPU `B=1` `DynamicCache`."""
    import torch

    cpu_dev = torch.device("cpu")
    out = copy.copy(batch_cache)
    new_layers = []

    def _slice_t(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 1 and int(t.shape[0]) == batch_size:
            return t[batch_idx : batch_idx + 1].detach().cpu().contiguous()
        return t.detach().cpu().clone()

    for ly in batch_cache.layers:
        ly_new = copy.copy(ly)
        for attr in ("keys", "values", "_sliding_window_tensor", "cumulative_length_linear"):
            val = getattr(ly, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(ly_new, attr, _slice_t(val))
        cs = getattr(ly, "conv_states", None)
        if isinstance(cs, dict):
            ly_new.conv_states = {k: (_slice_t(v) if isinstance(v, torch.Tensor) else copy.copy(v)) for k, v in cs.items()}
        elif isinstance(cs, list):
            ly_new.conv_states = [_slice_t(v) if isinstance(v, torch.Tensor) else copy.copy(v) for v in cs]
        for list_attr in ("is_conv_states_initialized", "has_previous_state", "conv_kernel_size"):
            lval = getattr(ly, list_attr, None)
            if isinstance(lval, list):
                setattr(ly_new, list_attr, list(lval))
        if hasattr(ly_new, "device"):
            ly_new.device = cpu_dev
        new_layers.append(ly_new)
    out.layers = new_layers
    return out


def _e2b_logits_from_hidden(e2b_model: Any, hidden_states: Any) -> Any:
    """Compute exact `Gemma4ForConditionalGeneration` logits (with softcap) from last hidden state."""
    import torch

    logits = e2b_model.lm_head(hidden_states)
    softcap = e2b_model.config.get_text_config().final_logit_softcapping
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return logits.float()


def _mount_inkling_spliced_cache(
    *,
    seam_cache: Any,
    transferred_global_kv: dict[int, tuple[Any, Any]] | None,
    hdr_global_kv: dict[int, tuple[Any, Any]] | None,
    total_len: int,
    model_dtype: Any,
    device: Any,
    clone_cache: bool = True,
    splice_seam: bool = False,
) -> tuple[Any, int, int]:
    """Mount transferred Global NoPE KV onto a 48-layer Inkling seam cache.

    Preserves all 40 ephemeral SWA layers (`keys`, `values`, `cumulative_length <= seam`)
    AND all `sconv_kernel_size=4` `conv_states` (`conv_idx=0..3`) cleanly.
    When `splice_seam=True`, splices `[hdr | transferred_donor_prefix | native_seam]`
    on all 8 Global virtual layers instead of overwriting the native seam KV.
    """
    import torch

    cache = _move_cache_tensors(seam_cache, device, clone=clone_cache)
    gset = set(INKLING_GLOBAL_VIRTUAL_LAYERS)
    seam_len = 0
    for v_idx, ly in enumerate(cache.layers):
        if v_idx not in gset:
            if getattr(ly, "keys", None) is not None:
                seam_len = max(seam_len, int(ly.keys.shape[2]))
            continue
        if transferred_global_kv is None:
            # seam_only control: keep only whatever was in seam_cache (<= seam_tokens)
            continue
        k_body, v_body = transferred_global_kv[v_idx]
        if not isinstance(k_body, torch.Tensor):
            k_body = torch.from_numpy(np.asarray(k_body, dtype=np.float32)).to(device=device)
            v_body = torch.from_numpy(np.asarray(v_body, dtype=np.float32)).to(device=device)
        k_body_4d = k_body.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
        v_body_4d = v_body.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
        kh_t = vh_t = None
        if hdr_global_kv is not None and v_idx in hdr_global_kv:
            kh_hdr, vh_hdr = hdr_global_kv[v_idx]
            kh_t = kh_hdr.to(device=device, dtype=model_dtype)
            vh_t = vh_hdr.to(device=device, dtype=model_dtype)
        if splice_seam and getattr(ly, "keys", None) is not None and int(ly.keys.shape[2]) > 0:
            seam_k = ly.keys.detach().to(device=device, dtype=model_dtype)
            seam_v = ly.values.detach().to(device=device, dtype=model_dtype)
            parts_k = ([kh_t] if kh_t is not None else []) + [k_body_4d, seam_k]
            parts_v = ([vh_t] if vh_t is not None else []) + [v_body_4d, seam_v]
            ly.keys = torch.cat(parts_k, dim=2)
            ly.values = torch.cat(parts_v, dim=2)
        elif kh_t is not None and vh_t is not None:
            ly.keys = torch.cat([kh_t, k_body_4d], dim=2)
            ly.values = torch.cat([vh_t, v_body_4d], dim=2)
        else:
            ly.keys = k_body_4d
            ly.values = v_body_4d
        ly.dtype = model_dtype
        ly.device = device
        ly.is_initialized = True
        if hasattr(ly, "cumulative_length"):
            ly.cumulative_length = int(total_len)

    full_past = int(total_len) if transferred_global_kv is not None else int(seam_len)
    return cache, full_past, int(seam_len)


def _capture_inkling_static_header_kv(
    ink_model: Any,
    ink_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    """Precompute static Inkling chat-template header Global KV (prefix-independent boilerplate)."""
    import torch
    from transformers.cache_utils import DynamicCache

    hdr_ids = ink_tok.encode(INKLING_CHAT_HEADER, add_special_tokens=False)
    tc = getattr(ink_model, "model", ink_model).config
    with torch.no_grad():
        inp = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        out = ink_model.model(input_ids=inp, cache=DynamicCache(config=tc), use_cache=True)
        c_out = out.cache
        hdr_kv = {
            v_idx: (c_out.layers[v_idx].keys.detach().clone(), c_out.layers[v_idx].values.detach().clone())
            for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
        }
    return hdr_ids, hdr_kv


def _capture_e2b_static_header_kv(
    e2b_model: Any,
    e2b_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    """Precompute static E2B chat-template header Global KV (prefix-independent boilerplate)."""
    import torch
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    sentinel = "__KVHAWK_HDR__"
    s = e2b_tok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    hdr_str = s[: s.index(sentinel)]
    hdr_ids = e2b_tok.encode(hdr_str, add_special_tokens=False)
    tm = _get_text_model(e2b_model)
    tc = tm.config
    with torch.no_grad():
        inp = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        out = e2b_model(input_ids=inp, past_key_values=DynamicCache(config=tc), use_cache=True)
        c_out = out.past_key_values
        hdr_kv = {
            li: (c_out.layers[li].keys.detach().clone(), c_out.layers[li].values.detach().clone())
            for li in E2B_GLOBAL_LAYERS
        }
    return hdr_ids, hdr_kv


# ---------------------------------------------------------------------------
# 3. Frozen v2.3.4 Hub & E2B Loading + Inkling Ridge Initialization
# ---------------------------------------------------------------------------


def load_frozen_v234_artifacts(
    *,
    frozen_hub_path: Path,
    frozen_e2b_path: Path,
    device: Any,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load 100% FROZEN `v2.3.4` E2B spoke + Frozen SVD Hub payload."""
    import torch

    if not frozen_hub_path.exists():
        raise FileNotFoundError(f"Missing frozen v2.3.4 hub: {frozen_hub_path}")
    if not frozen_e2b_path.exists():
        raise FileNotFoundError(f"Missing frozen v2.3.4 E2B spoke: {frozen_e2b_path}")

    hub_ckpt = torch.load(frozen_hub_path, map_location="cpu", weights_only=False)
    e2b_ckpt = torch.load(frozen_e2b_path, map_location="cpu", weights_only=False)
    e2b_cfg = InvertedTrickshotSpokeConfig.from_dict(e2b_ckpt["config"])
    assert e2b_cfg.k_causal_conv_kernel == 0, "E2B spoke must be strictly pointwise"

    e2b_spoke = InvertedTrickshotKVKeySpoke(e2b_cfg)
    e2b_spoke.load_fp16_state_dict(e2b_ckpt)
    e2b_spoke.to(device).eval()
    for p in e2b_spoke.parameters():
        p.requires_grad_(False)

    e2b_audit = e2b_spoke.audit_budget(E2B_MAX_BYTES)
    assert e2b_audit["within_budget"] and e2b_audit["active_parametrizations"] == 0
    hub_meta = {
        "path": str(frozen_hub_path),
        "schema": hub_ckpt.get("schema"),
        "bytes": int(frozen_hub_path.stat().st_size),
        "effective_ranks": [
            int(hub_ckpt["bands"][b]["effective_rank"])
            for b in sorted(hub_ckpt.get("bands", {}).keys())
        ],
    }
    _log(
        f"Loaded FROZEN v2.3.4 E2B spoke ({e2b_audit['fp16_mb']} MB, frozen=True) & "
        f"Frozen Hub (ranks={hub_meta['effective_ranks']})"
    )
    return e2b_spoke, e2b_audit, hub_meta


def initialize_inkling_from_frozen_hub(
    *,
    inkling_spoke: Any,
    ink_cal_k: dict[int, np.ndarray],
    hub_cal_k: dict[int, np.ndarray],
    ridge_reg: float = 1e-2,
) -> None:
    """Initialize Inkling pointwise `write_k` & `read_heads` K-skips to/from the Frozen SVD Hub."""
    import torch

    with torch.no_grad():
        for b_idx, v_w in sorted(inkling_spoke.config.band_to_write_layer.items()):
            wb = inkling_spoke.write_k[str(b_idx)]
            x_tr = np.asarray(ink_cal_k[v_w], dtype=np.float64).reshape(-1, wb.d_in)
            h_tr = np.asarray(hub_cal_k[b_idx], dtype=np.float64).reshape(-1, wb.d_out)
            n_use = min(x_tr.shape[0], h_tr.shape[0], 8192)
            mu_buf = wb.mu_in.detach().cpu().numpy().astype(np.float64)
            x_std = (x_tr[:n_use] - mu_buf[None, :]) * float(wb.inv_sigma_in.item())
            w_wr, _, _ = _fit_ridge(x_std, h_tr[:n_use], reg=ridge_reg)
            if wb.skip_full is not None:
                wb.skip_full.weight.copy_(torch.from_numpy(w_wr.T).to(wb.skip_full.weight.device))
            if wb.fc2 is not None:
                torch.nn.init.normal_(wb.fc2.weight, std=1e-4 / math.sqrt(float(max(1, wb.fc2.in_features))))

        for v_idx in inkling_spoke.config.global_layer_indices:
            rh = inkling_spoke.read_heads[str(v_idx)]
            b_idx = inkling_spoke.config.layer_to_read_band[v_idx]
            h_tr = np.asarray(hub_cal_k[b_idx], dtype=np.float64).reshape(-1, rh.d_hub)
            y_tr = np.asarray(ink_cal_k[v_idx], dtype=np.float64).reshape(-1, rh.n_kv * rh.d_k)
            n_use = min(h_tr.shape[0], y_tr.shape[0], 8192)
            # Fit low-rank skip on primary band via SVD of ridge matrix
            w_full, _, _ = _fit_ridge(h_tr[:n_use], y_tr[:n_use], reg=ridge_reg)
            if hasattr(rh.k_skip, "down") and hasattr(rh.k_skip, "up"):
                r = int(rh.k_skip.down.out_features)
                u, s, vt = np.linalg.svd(w_full, full_matrices=False)
                rk = min(r, s.shape[0])
                d_mat = np.zeros((rh.k_skip.down.in_features, r), dtype=np.float32)
                u_mat = np.zeros((r, rh.k_skip.up.out_features), dtype=np.float32)
                off = b_idx * rh.d_hub
                s_sqrt = np.sqrt(np.maximum(s[:rk], 0.0))
                d_mat[off : off + rh.d_hub, :rk] = (u[:, :rk] * s_sqrt[None, :]).astype(np.float32)
                u_mat[:rk, :] = (s_sqrt[:, None] * vt[:rk, :]).astype(np.float32)
                rh.k_skip.down.weight.copy_(torch.from_numpy(d_mat.T).to(rh.k_skip.down.weight.device))
                rh.k_skip.up.weight.copy_(torch.from_numpy(u_mat.T).to(rh.k_skip.up.weight.device))
                nn_bias = np.mean(y_tr[:n_use], axis=0) - np.mean(h_tr[:n_use], axis=0) @ w_full
                rh.k_skip.up.bias.copy_(torch.from_numpy(nn_bias.astype(np.float32)).to(rh.k_skip.up.bias.device))
            if rh.k_net is not None:
                torch.nn.init.normal_(rh.k_net.fc2.weight, std=1e-4 / math.sqrt(float(max(1, rh.k_net.fc2.in_features))))


# ---------------------------------------------------------------------------
# 4. Stage-0 Evaluation & Training (Feature-Only)
# ---------------------------------------------------------------------------


def evaluate_v225_stage0(
    *,
    e2b_spoke: Any,
    inkling_spoke: Any,
    val_pairs: list[dict[str, Any]],
    e2b_gram_gpu: dict[int, Any],
    ink_gram_gpu: dict[int, Any],
    device: Any,
    quantize_3bit_ste: bool = False,
) -> dict[str, Any]:
    """Evaluate held-out `theta_eff`, `cos_K`, `sigma_active`, `sigma_null` in BOTH directions."""
    import torch
    import torch.nn.functional as F

    e2b_spoke.eval()
    inkling_spoke.eval()

    ink_rows: dict[int, list[dict[str, float]]] = {v: [] for v in INKLING_GLOBAL_VIRTUAL_LAYERS}
    e2b_rows: dict[int, list[dict[str, float]]] = {l: [] for l in E2B_GLOBAL_LAYERS}

    with torch.inference_mode():
        for pair in val_pairs:
            can_e2b_sp = {
                b: (
                    torch.from_numpy(pair["can_e2b_k"][b].astype(np.float32)).to(device),
                    torch.from_numpy(pair["can_e2b_v"][b].astype(np.float32)).to(device),
                )
                for b in range(3)
            }
            if quantize_3bit_ste:
                from kvhawk.light.mlp_spoke import unit_sphere_3bit_ste

                can_e2b_sp = {b: (unit_sphere_3bit_ste(k), unit_sphere_3bit_ste(v)) for b, (k, v) in can_e2b_sp.items()}

            hat_ink = inkling_spoke.read_from_canonical(can_e2b_sp)
            for vi, v_idx in enumerate(INKLING_GLOBAL_VIRTUAL_LAYERS):
                kh, vh = hat_ink[v_idx]
                kn = torch.from_numpy(pair["ink_k"][vi].astype(np.float32)).to(device)
                vn = torch.from_numpy(pair["ink_v"][vi].astype(np.float32)).to(device)
                mc = float(F.cosine_similarity(kh.float(), kn.float(), dim=-1).clamp(-1.0, 1.0).mean().item())
                dec = cave_nullspace_ratio(vh, vn, ink_gram_gpu[v_idx], top_frac=0.25)
                ink_rows[v_idx].append(
                    {
                        "mean_cos_k": mc,
                        "sigma_active": dec["sigma_active"],
                        "sigma_null": dec["sigma_null"],
                    }
                )

            ink_in = {
                v_idx: (
                    torch.from_numpy(pair["ink_k"][vi].astype(np.float32)).to(device),
                    torch.from_numpy(pair["ink_v"][vi].astype(np.float32)).to(device),
                )
                for vi, v_idx in enumerate(INKLING_GLOBAL_VIRTUAL_LAYERS)
            }
            can_ink_sp = inkling_spoke.write_to_canonical(ink_in, quantize_3bit_ste=quantize_3bit_ste)
            hat_e2b = e2b_spoke.read_from_canonical(can_ink_sp)
            for li_idx, li in enumerate(E2B_GLOBAL_LAYERS):
                kh, vh = hat_e2b[li]
                kn = torch.from_numpy(pair["e2b_k"][li_idx].astype(np.float32)).to(device)
                vn = torch.from_numpy(pair["e2b_v"][li_idx].astype(np.float32)).to(device)
                mc = float(F.cosine_similarity(kh.float(), kn.float(), dim=-1).clamp(-1.0, 1.0).mean().item())
                dec = cave_nullspace_ratio(vh, vn, e2b_gram_gpu[li], top_frac=0.25)
                e2b_rows[li].append(
                    {
                        "mean_cos_k": mc,
                        "sigma_active": dec["sigma_active"],
                        "sigma_null": dec["sigma_null"],
                    }
                )

    def _agg(rows_map: dict[int, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for l, rs in rows_map.items():
            mc = float(np.mean([r["mean_cos_k"] for r in rs]))
            out[str(l)] = {
                "mean_cos_k": round(mc, 4),
                "theta_eff_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, mc)))), 2),
                "sigma_active": round(float(np.mean([r["sigma_active"] for r in rs])), 4),
                "sigma_null": round(float(np.mean([r["sigma_null"] for r in rs])), 4),
            }
        return out

    inkling_spoke.train()
    return {
        "quantize_3bit_ste": bool(quantize_3bit_ste),
        "E2B->Inkling": _agg(ink_rows),
        "Inkling->E2B": _agg(e2b_rows),
    }


def _stage0_step(
    *,
    e2b_spoke: Any,
    inkling_spoke: Any,
    batch_can_e2b_k: Any,
    batch_can_e2b_v: Any,
    batch_e2b_k: Any,
    batch_e2b_v: Any,
    batch_ink_k: Any,
    batch_ink_v: Any,
    e2b_gram: dict[int, Any],
    ink_gram: dict[int, Any],
    e2b_consumers: dict[int, int],
) -> tuple[Any, dict[str, float]]:
    """Stage-0 feature-only step updating ONLY `inkling_spoke` (`e2b_spoke` frozen)."""
    import torch
    import torch.nn.functional as F

    can_e2b = {b: (batch_can_e2b_k[:, b], batch_can_e2b_v[:, b]) for b in range(3)}
    ink_nat = {v_idx: (batch_ink_k[:, i], batch_ink_v[:, i]) for i, v_idx in enumerate(INKLING_GLOBAL_VIRTUAL_LAYERS)}
    e2b_nat = {li: (batch_e2b_k[:, i], batch_e2b_v[:, i]) for i, li in enumerate(E2B_GLOBAL_LAYERS)}

    can_ink = inkling_spoke.write_to_canonical(ink_nat, quantize_3bit_ste=False)
    hat_ink_from_e2b = inkling_spoke.read_from_canonical(can_e2b)
    hat_e2b_from_ink = e2b_spoke.read_from_canonical(can_ink)
    hat_ink_self = inkling_spoke.read_from_canonical(can_ink)

    # E2B -> Hub -> Inkling
    k_2toi = torch.zeros((), device=batch_ink_k.device, dtype=torch.float32)
    v_2toi = torch.zeros((), device=batch_ink_k.device, dtype=torch.float32)
    k_wsum = 0.0
    for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS:
        kh, vh = hat_ink_from_e2b[v_idx]
        kn, vn = ink_nat[v_idx]
        kw = 1.5 if v_idx in (23, 47) else 1.0
        k_2toi = k_2toi + kw * _direct_k_cosine_and_norm_loss(kh, kn)
        v_2toi = v_2toi + cave_value_loss(vh, vn, ink_gram[v_idx])
        k_wsum += kw
    k_2toi = k_2toi / max(k_wsum, 1.0)
    v_2toi = v_2toi / float(len(INKLING_GLOBAL_VIRTUAL_LAYERS))

    # Inkling -> Hub -> E2B (consumer-aggregated Gram)
    k_ito2 = torch.zeros((), device=batch_ink_k.device, dtype=torch.float32)
    v_ito2 = torch.zeros((), device=batch_ink_k.device, dtype=torch.float32)
    ek_w, ev_w = 0.0, 0.0
    for li in E2B_GLOBAL_LAYERS:
        kh, vh = hat_e2b_from_ink[li]
        kn, vn = e2b_nat[li]
        kw = 1.5 if li == 14 else 1.0
        vw = math.sqrt(float(e2b_consumers[li]))
        k_ito2 = k_ito2 + kw * _direct_k_cosine_and_norm_loss(kh, kn)
        v_ito2 = v_ito2 + vw * cave_value_loss(vh, vn, e2b_gram[li])
        ek_w += kw
        ev_w += vw
    k_ito2 = k_ito2 / max(ek_w, 1.0)
    v_ito2 = v_ito2 / max(ev_w, 1.0)

    # Gentle self-reconstruction
    l_self = torch.zeros((), device=batch_ink_k.device, dtype=torch.float32)
    for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS:
        kh, vh = hat_ink_self[v_idx]
        kn, vn = ink_nat[v_idx]
        l_self = l_self + _direct_k_cosine_and_norm_loss(kh, kn) + cave_value_loss(vh, vn, ink_gram[v_idx])
    l_self = l_self / float(len(INKLING_GLOBAL_VIRTUAL_LAYERS))

    # Un-whitened Frozen SVD Hub anchor (Inkling write -> Frozen Hub coords)
    hub_anc = torch.zeros((), device=batch_ink_k.device, dtype=torch.float32)
    hub_k_cos = torch.zeros((), device=batch_ink_k.device, dtype=torch.float32)
    for b_idx in range(3):
        zk_i, zv_i = can_ink[b_idx]
        zk_r, zv_r = can_e2b[b_idx]
        d_hf = zk_i.shape[-2] * zk_i.shape[-1]
        zk_i_f, zk_r_f = zk_i.reshape(-1, d_hf).float(), zk_r.reshape(-1, d_hf).float()
        zv_i_f, zv_r_f = zv_i.reshape(-1, d_hf).float(), zv_r.reshape(-1, d_hf).float()
        cos_k = (1.0 - F.cosine_similarity(zk_i_f, zk_r_f, dim=-1)).mean()
        cos_v = (1.0 - F.cosine_similarity(zv_i_f, zv_r_f, dim=-1)).mean()
        rel_k = (zk_i_f - zk_r_f).pow(2).sum() / zk_r_f.pow(2).sum().clamp(min=1e-8)
        rel_v = (zv_i_f - zv_r_f).pow(2).sum() / zv_r_f.pow(2).sum().clamp(min=1e-8)
        hub_k_cos = hub_k_cos + cos_k
        hub_anc = hub_anc + cos_k + 0.5 * rel_k + cos_v + 0.5 * rel_v
    hub_anc = hub_anc / 3.0
    hub_k_cos = hub_k_cos / 3.0

    total = 0.5 * (k_2toi + v_2toi + k_ito2 + v_ito2) + 0.15 * l_self + 0.10 * hub_k_cos + 0.25 * hub_anc
    return total, {
        "loss": float(total.item()),
        "k_2toi": float(k_2toi.item()),
        "v_2toi": float(v_2toi.item()),
        "k_ito2": float(k_ito2.item()),
        "v_ito2": float(v_ito2.item()),
        "hub_anc": float(hub_anc.item()),
    }


# ---------------------------------------------------------------------------
# 5. Strict Zero-Shot Cross-Family Evaluation (`v2.2.8-eval-rev4`)
# ---------------------------------------------------------------------------


def _greedy_decode_crossfamily(
    *,
    model: Any,
    tokenizer: Any,
    is_inkling: bool,
    prompt_ids: list[int],
    past_key_values: Any | None,
    position_offset: int,
    swa_past_len: int | None,
    max_new_tokens: int,
    device: Any,
    model_dtype: Any,
    return_state: bool = False,
) -> str | tuple[str, Any, int, int, int]:
    """KV-cached greedy decoder matching locked `v2.2.8-eval-rev4` (`\n`/EOS stopping)."""
    import torch

    q_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    q_len = len(prompt_ids)
    full_past = int(position_offset)
    swa_past = full_past if swa_past_len is None else int(swa_past_len)

    def _build_mask(ql: int, fp: int, sp: int) -> Any:
        if is_inkling:
            return _make_inkling_hybrid_masks(ql, fp, sp, device, model_dtype)
        return _make_e2b_hybrid_mask_for_eval(ql, fp, sp, device)

    def _call_model(inp: Any, *, mask: Any, pos: Any, cpos: Any, cache_obj: Any) -> Any:
        if is_inkling:
            return model(
                input_ids=inp,
                attention_mask=mask,
                position_ids=pos,
                cache=cache_obj,
                use_cache=True,
                logits_to_keep=1,
            )
        return model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pos,
            cache_position=cpos,
            past_key_values=cache_obj,
            use_cache=True,
        )

    with torch.inference_mode():
        if past_key_values is not None:
            pos_ids = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device).unsqueeze(0)
            c_pos = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device)
            attn_mask = _build_mask(q_len, full_past, swa_past) if (is_inkling or swa_past != full_past) else None
            out = _call_model(q_t, mask=attn_mask, pos=pos_ids, cpos=c_pos, cache_obj=past_key_values)
        else:
            if is_inkling:
                out = model(input_ids=q_t, use_cache=True, logits_to_keep=1)
            else:
                out = model(input_ids=q_t, use_cache=True)

        eos_ids: set[int] = set()
        for src_obj in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(getattr(model, "config", None), "eos_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        ):
            if src_obj is None:
                continue
            if isinstance(src_obj, (list, tuple, set)):
                eos_ids.update(int(x) for x in src_obj)
            else:
                eos_ids.add(int(src_obj))
        conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        specials = getattr(tokenizer, "all_special_tokens", None)
        if callable(conv_fn):
            for eot_tok in (
                "<end_of_turn>",
                "<turn|>",
                "<|content_model_end_sampling|>",
                "<|end_message|>",
            ):
                if specials is not None and eot_tok not in specials:
                    continue
                try:
                    tid = conv_fn(eot_tok)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eos_ids.add(int(tid))

        cur_cache = getattr(out, "cache", None)
        if cur_cache is None:
            cur_cache = getattr(out, "past_key_values", None)
        cur_pos = full_past + q_len
        cur_full_past = full_past + q_len
        cur_swa_past = swa_past + q_len
        gen_ids: list[int] = []
        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        budget = max(1, int(max_new_tokens))

        for step_idx in range(budget):
            if next_tok in eos_ids:
                break
            gen_ids.append(next_tok)
            cur_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n" in cur_text and cur_text.strip():
                break
            if step_idx + 1 >= budget:
                break
            nxt_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            p_id = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            c_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            step_mask = (
                _build_mask(1, cur_full_past, cur_swa_past)
                if (cur_cache is not None and (is_inkling or cur_swa_past != cur_full_past))
                else None
            )
            step_out = _call_model(nxt_in, mask=step_mask, pos=p_id, cpos=c_pos, cache_obj=cur_cache)
            next_tok = int(torch.argmax(step_out.logits[0, -1, :]).item())
            next_c = getattr(step_out, "cache", None)
            if next_c is None:
                next_c = getattr(step_out, "past_key_values", cur_cache)
            cur_cache = next_c
            cur_pos += 1
            cur_full_past += 1
            cur_swa_past += 1

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if return_state:
        return text, cur_cache, cur_pos, cur_full_past, cur_swa_past
    return text


def run_strict_crossfamily_eval(
    *,
    e2b_model: Any,
    e2b_tok: Any,
    e2b_adapter: Any,
    e2b_spoke: Any,
    ink_model: Any,
    ink_tok: Any,
    inkling_spoke: Any,
    inkling_bf16_spoke: Any | None = None,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    output_json: Path,
    output_md: Path,
    output_jsonl: Path,
    output_attn_mass_json: Path | None = None,
    device: Any,
) -> dict[str, Any]:
    """Evaluate BOTH `Inkling->E2B` and `E2B->Inkling` in BF16 & 3-bit on `v2.2.8-eval-rev4`."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _extract_global_prerope_kv,
        _get_text_model,
    )
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    verify_locked_strict_eval_sha()
    gpu_sku = torch.cuda.get_device_name(device) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu"

    e2b_spoke.to(device).eval()
    inkling_spoke.to(device).eval()
    if inkling_bf16_spoke is not None:
        inkling_bf16_spoke.to(device).eval()
    e2b_model.eval()
    ink_model.eval()

    _, e2b_hdr_kv = _capture_e2b_static_header_kv(e2b_model, e2b_tok, device)
    _, ink_hdr_kv = _capture_inkling_static_header_kv(ink_model, ink_tok, device)

    e2b_tm = _get_text_model(e2b_model)
    e2b_tc = e2b_tm.config
    e2b_dtype = next(e2b_tm.parameters()).dtype
    ink_tm = getattr(ink_model, "model", ink_model)
    ink_tc = ink_tm.config
    ink_dtype = next(ink_tm.parameters()).dtype

    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=10)
    all_tasks = [("code_qa", t) for t in code_tasks] + [("multiturn", t) for t in mt_tasks]
    jsonl_rows: list[dict[str, Any]] = []
    attn_mass_examples: list[dict[str, Any]] = []

    def _eval_direction(
        dir_name: str,
        precision_mode: str,
        oracle_ref: dict[int, tuple[torch.Tensor, torch.Tensor]],
        static_arm_cache: dict[tuple[str, int], dict[str, Any]],
        donor_wire_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]],
    ) -> dict[str, Any]:
        quant3 = precision_mode == "3bit"
        tgt_is_inkling = dir_name == "E2B->Inkling"
        active_ink_spoke = inkling_spoke if (quant3 or inkling_bf16_spoke is None) else inkling_bf16_spoke
        donor_model = e2b_model if tgt_is_inkling else ink_model
        donor_tok = e2b_tok if tgt_is_inkling else ink_tok
        donor_spoke = e2b_spoke if tgt_is_inkling else active_ink_spoke
        donor_cache_tag = "e2b" if tgt_is_inkling else f"inkling:{precision_mode if inkling_bf16_spoke is not None else 'shared'}"
        donor_id = E2B_MODEL_ID if tgt_is_inkling else INKLING_MODEL_ID
        donor_tok_family = "gemma4" if tgt_is_inkling else "inkling2"

        target_model = ink_model if tgt_is_inkling else e2b_model
        target_tok = ink_tok if tgt_is_inkling else e2b_tok
        target_spoke = active_ink_spoke if tgt_is_inkling else e2b_spoke
        target_globals = INKLING_GLOBAL_VIRTUAL_LAYERS if tgt_is_inkling else E2B_GLOBAL_LAYERS
        target_dtype = ink_dtype if tgt_is_inkling else e2b_dtype

        attn_captured: dict[int, torch.Tensor] = {}
        call_counts: dict[int, int] = {}
        capture_active = [False]
        hooks = []

        if tgt_is_inkling:
            for phys_l in (5, 11, 17, 23):
                o_mod = ink_tm.layers[phys_l].self_attn.o_proj

                def _make_ink_hook(pl: int):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                        if not capture_active[0]:
                            return
                        cidx = call_counts.get(pl, 0)
                        call_counts[pl] = cidx + 1
                        v_list = INKLING_PHYS_CALL_TO_VIRTUAL[pl]
                        if cidx < len(v_list):
                            attn_captured[v_list[cidx]] = out.detach().float()

                    return _hk

                hooks.append(o_mod.register_forward_hook(_make_ink_hook(phys_l)))
        else:
            for li in E2B_GLOBAL_LAYERS:
                o_mod = e2b_tm.layers[li].self_attn.o_proj

                def _make_e2b_hook(layer_i: int):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                        if capture_active[0]:
                            attn_captured[layer_i] = out.detach().float()

                    return _hk

                hooks.append(o_mod.register_forward_hook(_make_e2b_hook(li)))

        arms_summary: dict[str, Any] = {}

        try:
            for arm_name in strict_eval.EVAL_ARMS:
                c_strict, c_norm, m_strict, m_norm = 0, 0, 0, 0
                kls, ppls, nlls, acos = [], [], [], []
                for idx, (fam, task) in enumerate(all_tasks):
                    if arm_name in ("native_oracle", "no_context", "seam_only"):
                        cache_key: tuple[Any, ...] = (arm_name, idx)
                    elif arm_name == "counterfactual_nonce_swap" and fam == "multiturn":
                        cache_key = ("mounted", precision_mode, idx)
                    else:
                        cache_key = ()
                    if cache_key and cache_key in static_arm_cache:
                        cached = static_arm_cache[cache_key]
                        ppls.append(cached["ppl"])
                        kls.append(cached["kl"])
                        nlls.append(cached["nll"])
                        acos.append(cached["acos"])
                        if fam == "code_qa":
                            c_strict += cached["s_hit"]
                            c_norm += cached["n_hit"]
                        else:
                            m_strict += cached["s_hit"]
                            m_norm += cached["n_hit"]
                        row_copy = dict(cached["row"])
                        row_copy["arm"] = arm_name
                        row_copy["direction"] = f"{dir_name}:{precision_mode}"
                        jsonl_rows.append(row_copy)
                        continue
                    t_ex0 = time.perf_counter()
                    p_txt = task["prefix_text"]
                    q_txt = task["query_text"] if fam == "code_qa" else task["turns"][0]["query_text"]
                    exp = task["expected_answer"] if fam == "code_qa" else task["turns"][-1]["expected_answer"]
                    cont_txt = task["continuation_text"]
                    is_cf_code = arm_name == "counterfactual_nonce_swap" and fam == "code_qa"
                    if is_cf_code:
                        p_txt, q_txt, exp, cf_map = strict_eval.apply_counterfactual_nonce_swap(
                            p_txt, q_txt, exp, seed=228 + idx
                        )
                        cont_txt = strict_eval.apply_nonce_mapping(cont_txt, cf_map)

                    if tgt_is_inkling:
                        dp_ids, d_hdr_len, d_bspans, _ = _format_e2b_prefix_query(donor_tok, p_txt, q_txt)
                        tp_ids, t_hdr_len, t_bspans, tq_ids = _format_inkling_prefix_query(target_tok, p_txt, q_txt)
                    else:
                        dp_ids, d_hdr_len, d_bspans, _ = _format_inkling_prefix_query(donor_tok, p_txt, q_txt)
                        tp_ids, t_hdr_len, t_bspans, tq_ids = _format_e2b_prefix_query(target_tok, p_txt, q_txt)

                    cont_ids = target_tok.encode(cont_txt, add_special_tokens=False)[:32]
                    if not cont_ids:
                        cont_ids = target_tok.encode(exp, add_special_tokens=False)[:32]
                    if not cont_ids:
                        cont_ids = [int(getattr(target_tok, "eos_token_id", 1) or 1)]
                    eval_ids = tq_ids + cont_ids
                    n_q = len(tq_ids)
                    n_c = len(cont_ids)
                    exp_ids = target_tok.encode(exp, add_special_tokens=False)
                    decode_budget = max(48, len(exp_ids) + 4)
                    is_mt = fam == "multiturn" and len(task.get("turns", ())) >= 2
                    if is_mt:
                        t2_ids = (
                            _build_inkling_turn2_ids(target_tok, task["turns"][1]["query_text"])
                            if tgt_is_inkling
                            else strict_eval._build_multiturn_turn2_ids(target_tok, task["turns"][1]["query_text"])
                        )
                        t1_budget = max(
                            48,
                            len(target_tok.encode(task["turns"][0]["expected_answer"], add_special_tokens=False)) + 4,
                        )
                    else:
                        t2_ids = []
                        t1_budget = decode_budget

                    if arm_name == "native_oracle":
                        full_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                        attn_captured.clear()
                        call_counts.clear()
                        capture_active[0] = True
                        with torch.inference_mode():
                            out = target_model(input_ids=full_t, use_cache=False)
                        capture_active[0] = False
                        o_start = len(tp_ids) + n_q - 1
                        o_end = o_start + n_c
                        logits_c = out.logits[0, o_start:o_end, :].detach().float()
                        o_stack = torch.stack([attn_captured[li][0, o_start:o_end, :] for li in target_globals], dim=0)
                        attn_captured.clear()
                        oracle_ref[idx] = (logits_c.cpu(), o_stack.cpu())
                        arm_logits = logits_c
                        arm_o = o_stack
                        o_l = logits_c
                        o_attn_ref = o_stack

                        if is_mt:
                            _, cur_c, cur_pos, _, cur_swa = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_inkling=tgt_is_inkling,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=t1_budget,
                                device=device,
                                model_dtype=target_dtype,
                                return_state=True,
                            )
                            pred = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_inkling=tgt_is_inkling,
                                prompt_ids=t2_ids,
                                past_key_values=cur_c,
                                position_offset=cur_pos,
                                swa_past_len=cur_swa,
                                max_new_tokens=decode_budget,
                                device=device,
                                model_dtype=target_dtype,
                            )
                        else:
                            pred = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_inkling=tgt_is_inkling,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=decode_budget,
                                device=device,
                                model_dtype=target_dtype,
                            )
                    else:
                        if is_cf_code:
                            full_cf_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                            attn_captured.clear()
                            call_counts.clear()
                            capture_active[0] = True
                            with torch.inference_mode():
                                cf_out = target_model(input_ids=full_cf_t, use_cache=False)
                            capture_active[0] = False
                            o_start = len(tp_ids) + n_q - 1
                            o_end = o_start + n_c
                            o_l = cf_out.logits[0, o_start:o_end, :].detach().float()
                            o_attn_ref = torch.stack(
                                [attn_captured[li][0, o_start:o_end, :] for li in target_globals], dim=0
                            )
                            attn_captured.clear()
                        else:
                            o_logits_cpu, o_attn_cpu = oracle_ref[idx]
                            o_l = o_logits_cpu.to(device)
                            o_attn_ref = o_attn_cpu.to(device)

                        c_start = n_q - 1
                        c_end = c_start + n_c
                        with strict_eval.ZeroPrefixLeakageGuard(
                            target_model,
                            seam_tokens=seam_tokens,
                            query_tokens=max(len(eval_ids), len(t2_ids)),
                            arm_name=arm_name,
                        ):
                            if arm_name == "no_context":
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                attn_captured.clear()
                                call_counts.clear()
                                capture_active[0] = True
                                with torch.inference_mode():
                                    out_eval = target_model(input_ids=c_t, use_cache=False)
                                capture_active[0] = False
                                arm_logits = out_eval.logits[0, c_start:c_end, :].detach().float()
                                arm_o = torch.stack(
                                    [attn_captured[li][0, c_start:c_end, :] for li in target_globals], dim=0
                                )
                                attn_captured.clear()
                                gen_cache = None
                                pos_off = 0
                                swa_len: int | None = None
                            else:
                                seam = min(seam_tokens, len(tp_ids) - t_hdr_len)
                                seam_start_byte = int(t_bspans[-seam][0])
                                matched_keep = [
                                    i for i, (_bs, be) in enumerate(d_bspans) if int(be) <= seam_start_byte
                                ]
                                if not matched_keep:
                                    matched_keep = list(range(max(1, len(d_bspans) - seam)))
                                n_donor_prefix = len(matched_keep)

                                def _get_full_donor_canonical(
                                    sp_tok_ids: list[int],
                                    s_h_len: int,
                                    src_bspans: list[tuple[int, int]],
                                    w_txt: str,
                                ) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
                                    ck = (donor_cache_tag, w_txt)
                                    if ck in donor_wire_cache:
                                        return donor_wire_cache[ck]
                                    d_in = torch.tensor([sp_tok_ids], dtype=torch.long, device=device)
                                    with torch.inference_mode():
                                        if tgt_is_inkling:
                                            d_pre_full, _ = _extract_global_prerope_kv(
                                                donor_model, e2b_adapter, E2B_GLOBAL_LAYERS, d_in
                                            )
                                            d_pre_body = {
                                                li: (
                                                    torch.from_numpy(d_pre_full[li][0][s_h_len:].astype(np.float32)).to(device),
                                                    torch.from_numpy(d_pre_full[li][1][s_h_len:].astype(np.float32)).to(device),
                                                )
                                                for li in E2B_GLOBAL_LAYERS
                                            }
                                        else:
                                            d_out = donor_model.model(
                                                input_ids=d_in, cache=DynamicCache(config=ink_tc), use_cache=True
                                            )
                                            d_c = d_out.cache
                                            d_pre_body = {
                                                v_idx: (
                                                    d_c.layers[v_idx].keys[0, :, s_h_len:, :].float().permute(1, 0, 2),
                                                    d_c.layers[v_idx].values[0, :, s_h_len:, :].float().permute(1, 0, 2),
                                                )
                                                for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                                            }
                                            del d_out, d_c

                                        can_b = donor_spoke.write_to_canonical(d_pre_body, quantize_3bit_ste=False)
                                        # Fix 2: ZERO pool_torch — keep exact raw token canonical tensors
                                        can_k_full = np.stack([can_b[b][0].float().cpu().numpy() for b in range(3)], axis=0)
                                        can_v_full = np.stack([can_b[b][1].float().cpu().numpy() for b in range(3)], axis=0)
                                    bsp_norm = [(int(bs), int(be)) for bs, be in src_bspans]
                                    donor_wire_cache[ck] = (bsp_norm, can_k_full, can_v_full)
                                    return bsp_norm, can_k_full, can_v_full

                                if arm_name == "seam_only":
                                    transferred = None
                                    swa_len = seam
                                else:
                                    if arm_name == "wrong_cartridge":
                                        src_idx = (idx + 1) % len(all_tasks)
                                        src_txt = all_tasks[src_idx][1]["prefix_text"]
                                        if tgt_is_inkling:
                                            sp_ids, s_hdr_len, s_bspans, _ = _format_e2b_prefix_query(
                                                donor_tok, src_txt, q_txt
                                            )
                                        else:
                                            sp_ids, s_hdr_len, s_bspans, _ = _format_inkling_prefix_query(
                                                donor_tok, src_txt, q_txt
                                            )
                                        wire_txt = src_txt
                                    else:
                                        sp_ids, s_hdr_len, s_bspans = dp_ids, d_hdr_len, d_bspans
                                        wire_txt = p_txt

                                    full_bspans, can_k_full, can_v_full = _get_full_donor_canonical(
                                        sp_ids, s_hdr_len, s_bspans, wire_txt
                                    )

                                    if arm_name == "wrong_cartridge":
                                        n_src = len(full_bspans)
                                        src_bytes = max(1, int(full_bspans[-1][1])) if full_bspans else 1
                                        idx_map = np.arange(n_donor_prefix) % max(1, n_src)
                                        can_k_np = can_k_full[:, idx_map].copy()
                                        can_v_np = can_v_full[:, idx_map].copy()
                                        wire_spans_cut = [
                                            (
                                                int(full_bspans[int(j)][0]) + (k // max(1, n_src)) * src_bytes,
                                                int(full_bspans[int(j)][1]) + (k // max(1, n_src)) * src_bytes,
                                            )
                                            for k, j in enumerate(idx_map)
                                        ]
                                    else:
                                        can_k_np = can_k_full[:, matched_keep].copy()
                                        can_v_np = can_v_full[:, matched_keep].copy()
                                        wire_spans_cut = [full_bspans[i] for i in matched_keep]

                                    with torch.inference_mode():
                                        # Lock 4 wire packet: strictly (utf8_byte_spans, hub_K, hub_V) — NO source token IDs!
                                        if quant3:
                                            hdr = KVLightHeader(
                                                global_band_indices=(0, 1, 2),
                                                num_slots=int(can_k_np.shape[1]),
                                                local_seam_tokens=seam_tokens,
                                                pooling_mode="last_subword",
                                                donor_model_id=donor_id,
                                                donor_tokenizer_id=donor_tok_family,
                                            )
                                            raw_bytes = KVLightPayload.pack_from_float(can_k_np, can_v_np, hdr).to_bytes()
                                            can_k_np, can_v_np = KVLightPayload.from_bytes(raw_bytes).unpack_to_float()

                                        pkt = strict_eval.build_strict_wire_packet(
                                            wire_spans_cut,
                                            can_k_np,
                                            can_v_np,
                                        )
                                        strict_eval.validate_wire_packet(pkt)

                                        # Fix 2: Bypass unpool_torch — read directly from raw wire canonical tensors
                                        can_direct = {
                                            b: (
                                                torch.from_numpy(pkt["hub_K"][b]).float().to(device),
                                                torch.from_numpy(pkt["hub_V"][b]).float().to(device),
                                            )
                                            for b in range(3)
                                        }

                                        sp_use = (
                                            strict_eval.build_random_or_shuffled_spoke(target_spoke, seed=228 + idx)
                                            if arm_name == "random_or_shuffled_spoke"
                                            else target_spoke
                                        )
                                        transferred = sp_use.read_from_canonical(can_direct)
                                    swa_len = seam

                                # Build target hybrid cache inside ZeroPrefixLeakageGuard (seam <= seam_tokens only!)
                                hdr_kv_map = ink_hdr_kv if tgt_is_inkling else e2b_hdr_kv
                                first_g = INKLING_GLOBAL_VIRTUAL_LAYERS[0] if tgt_is_inkling else E2B_GLOBAL_LAYERS[0]
                                hdr_len_actual = int(hdr_kv_map[first_g][0].shape[2])
                                total_mount_len = (hdr_len_actual + n_donor_prefix + seam) if transferred is not None else seam
                                seam_ids_t = torch.tensor([tp_ids[-seam:]], dtype=torch.long, device=device)
                                seam_pos_start = (hdr_len_actual + n_donor_prefix) if transferred is not None else (len(tp_ids) - seam)
                                seam_pos_t = torch.arange(
                                    seam_pos_start, seam_pos_start + seam, dtype=torch.long, device=device
                                ).unsqueeze(0)

                                if tgt_is_inkling:
                                    with torch.inference_mode():
                                        seam_out = target_model(
                                            input_ids=seam_ids_t,
                                            position_ids=seam_pos_t,
                                            cache=DynamicCache(config=ink_tc),
                                            use_cache=True,
                                            logits_to_keep=1,
                                        )
                                    gen_cache, pos_off, swa_len = _mount_inkling_spliced_cache(
                                        seam_cache=seam_out.cache,
                                        transferred_global_kv=transferred,
                                        hdr_global_kv=ink_hdr_kv if transferred is not None else None,
                                        total_len=total_mount_len,
                                        model_dtype=ink_dtype,
                                        device=device,
                                        clone_cache=False,
                                        splice_seam=True,
                                    )
                                    swa_layers = {
                                        vi: (gen_cache.layers[vi].keys, gen_cache.layers[vi].values)
                                        for vi in range(len(gen_cache.layers))
                                        if vi not in set(INKLING_GLOBAL_VIRTUAL_LAYERS)
                                    }
                                    strict_eval.assert_ephemeral_local_states_clean(
                                        seam_tokens=seam_tokens,
                                        swa_layer_states=swa_layers,
                                        require_zero_initial=False,
                                    )
                                    del seam_out
                                else:
                                    # Build E2B hybrid cache: [hdr | p-RoPE transferred_donor_prefix | native_seam_48] on Global + 48-tok SWA
                                    with torch.inference_mode():
                                        seam_out = target_model(
                                            input_ids=seam_ids_t,
                                            position_ids=seam_pos_t,
                                            past_key_values=DynamicCache(config=e2b_tc),
                                            use_cache=True,
                                        )
                                        swa_out = seam_out.past_key_values
                                        if transferred is not None:
                                            dummy_h = torch.empty((1, 1, int(e2b_tc.hidden_size)), dtype=e2b_dtype, device=device)
                                            body_pos = torch.arange(
                                                hdr_len_actual, hdr_len_actual + n_donor_prefix, dtype=torch.long, device=device
                                            ).unsqueeze(0)
                                            cos_b, sin_b = e2b_tm.rotary_emb(dummy_h, body_pos, "full_attention")
                                            cos_b, sin_b = cos_b[0].float(), sin_b[0].float()
                                        phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                                        gset_e2b = set(E2B_GLOBAL_LAYERS)
                                        for li in e2b_adapter.plan.physical_layer_indices:
                                            if li in gset_e2b:
                                                sl = swa_out.layers[li]
                                                seam_k = sl.keys.detach()
                                                seam_v = sl.values.detach()
                                                if transferred is None:
                                                    phys_kv[li] = (seam_k, seam_v)
                                                else:
                                                    kh, vh = transferred[li]
                                                    kp = apply_rotary_pos_emb_torch(kh, cos_b, sin_b, sign=+1.0)
                                                    kh_hdr, vh_hdr = e2b_hdr_kv[li]
                                                    phys_kv[li] = (
                                                        torch.cat(
                                                            [kh_hdr, kp.permute(1, 0, 2).unsqueeze(0).to(e2b_dtype), seam_k],
                                                            dim=2,
                                                        ),
                                                        torch.cat(
                                                            [vh_hdr, vh.permute(1, 0, 2).unsqueeze(0).to(e2b_dtype), seam_v],
                                                            dim=2,
                                                        ),
                                                    )
                                            else:
                                                sl = swa_out.layers[li]
                                                phys_kv[li] = (sl.keys.detach(), sl.values.detach())
                                        gen_cache, _ = e2b_adapter.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=e2b_tc)
                                    pos_off = total_mount_len
                                    swa_len = seam
                                    swa_layers = {
                                        li: (gen_cache.layers[li].keys, gen_cache.layers[li].values)
                                        for li in e2b_adapter.plan.physical_layer_indices
                                        if li not in gset_e2b
                                    }
                                    strict_eval.assert_ephemeral_local_states_clean(
                                        seam_tokens=seam_tokens,
                                        swa_layer_states=swa_layers,
                                        require_zero_initial=False,
                                    )
                                    del seam_out, swa_out

                                eval_cache = copy.deepcopy(gen_cache)
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                pos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device).unsqueeze(0)
                                cpos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device)
                                if tgt_is_inkling:
                                    amask = _make_inkling_hybrid_masks(len(eval_ids), pos_off, swa_len, device, ink_dtype)
                                else:
                                    amask = (
                                        _make_e2b_hybrid_mask_for_eval(len(eval_ids), pos_off, swa_len, device)
                                        if swa_len != pos_off
                                        else None
                                    )
                                attn_captured.clear()
                                call_counts.clear()
                                capture_active[0] = True
                                probe_mass = tgt_is_inkling and quant3 and arm_name == "mounted" and idx < 3
                                probe_hooks: list[Any] = []
                                probe_layers: dict[int, dict[str, float]] = {}
                                probe_counts: dict[int, int] = {}
                                if probe_mass:
                                    q_len_cur = len(eval_ids)
                                    m_start = hdr_len_actual
                                    m_end = hdr_len_actual + n_donor_prefix
                                    s_end = pos_off
                                    q_end = pos_off + q_len_cur

                                    def _make_mass_hook(pl: int):
                                        def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                                            cidx = probe_counts.get(pl, 0)
                                            probe_counts[pl] = cidx + 1
                                            v_list = INKLING_PHYS_CALL_TO_VIRTUAL[pl]
                                            if cidx >= len(v_list):
                                                return
                                            v_idx = v_list[cidx]
                                            if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                                                aw = out[1].detach().float()
                                                if int(aw.shape[-1]) != q_end:
                                                    return
                                                h_pct = float(aw[..., :m_start].sum(dim=-1).mean().item() * 100.0)
                                                mp_pct = float(aw[..., m_start:m_end].sum(dim=-1).mean().item() * 100.0)
                                                sm_pct = float(aw[..., m_end:s_end].sum(dim=-1).mean().item() * 100.0)
                                                qs_pct = float(aw[..., s_end:q_end].sum(dim=-1).mean().item() * 100.0)
                                                sk_pct = float((1.0 - aw.sum(dim=-1)).clamp(min=0.0).mean().item() * 100.0)
                                                probe_layers[v_idx] = {
                                                    "header_pct": round(h_pct, 4),
                                                    "learned_sink_pct": round(sk_pct, 4),
                                                    "mounted_prefix_pct": round(mp_pct, 4),
                                                    "native_seam_48_pct": round(sm_pct, 4),
                                                    "query_self_pct": round(qs_pct, 4),
                                                }

                                        return _hk

                                    for phys_l in (5, 11, 17, 23):
                                        probe_hooks.append(
                                            ink_tm.layers[phys_l].self_attn.register_forward_hook(_make_mass_hook(phys_l))
                                        )
                                try:
                                    with torch.inference_mode():
                                        if tgt_is_inkling:
                                            out_eval = target_model(
                                                input_ids=c_t,
                                                attention_mask=amask,
                                                position_ids=pos,
                                                cache=eval_cache,
                                                use_cache=False,
                                            )
                                        else:
                                            out_eval = target_model(
                                                input_ids=c_t,
                                                attention_mask=amask,
                                                position_ids=pos,
                                                cache_position=cpos,
                                                past_key_values=eval_cache,
                                                use_cache=False,
                                            )
                                finally:
                                    for ph in probe_hooks:
                                        ph.remove()
                                capture_active[0] = False
                                if probe_mass and probe_layers:
                                    attn_mass_examples.append(
                                        {
                                            "example_id": f"{fam}:{task['task_id']}",
                                            "hdr_len": hdr_len_actual,
                                            "n_donor_prefix": n_donor_prefix,
                                            "seam_len": seam,
                                            "q_len": len(eval_ids),
                                            "layers": {str(v): probe_layers[v] for v in INKLING_GLOBAL_VIRTUAL_LAYERS if v in probe_layers},
                                        }
                                    )
                                arm_logits = out_eval.logits[0, c_start:c_end, :].detach().float()
                                arm_o = torch.stack(
                                    [attn_captured[li][0, c_start:c_end, :] for li in target_globals], dim=0
                                )
                                attn_captured.clear()
                                del eval_cache

                            if is_mt:
                                _, cur_c, cur_pos, _, cur_swa = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_inkling=tgt_is_inkling,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=t1_budget,
                                    device=device,
                                    model_dtype=target_dtype,
                                    return_state=True,
                                )
                                pred = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_inkling=tgt_is_inkling,
                                    prompt_ids=t2_ids,
                                    past_key_values=cur_c,
                                    position_offset=cur_pos,
                                    swa_past_len=cur_swa,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                    model_dtype=target_dtype,
                                )
                            else:
                                pred = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_inkling=tgt_is_inkling,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                    model_dtype=target_dtype,
                                )
                            if gen_cache is not None:
                                del gen_cache

                    kl = float(
                        F.kl_div(F.log_softmax(arm_logits, dim=-1), F.softmax(o_l, dim=-1), reduction="batchmean").item()
                    )
                    tgt_ids_t = torch.tensor(cont_ids, dtype=torch.long, device=device)
                    nll = float(F.cross_entropy(arm_logits, tgt_ids_t).item())
                    acos_val = float(
                        F.cosine_similarity(
                            arm_o.reshape(-1, arm_o.shape[-1]),
                            o_attn_ref.reshape(-1, o_attn_ref.shape[-1]),
                            dim=-1,
                        )
                        .mean()
                        .item()
                    )
                    ppls.append(math.exp(min(nll, 20.0)))
                    kls.append(kl)
                    nlls.append(nll)
                    acos.append(acos_val)
                    s_hit = int(strict_eval.check_strict_em(pred, exp))
                    n_hit = int(strict_eval.check_normalized_em(pred, exp))
                    if fam == "code_qa":
                        c_strict += s_hit
                        c_norm += n_hit
                    else:
                        m_strict += s_hit
                        m_norm += n_hit
                    row_obj = {
                        "example_id": f"{fam}:{task['task_id']}",
                        "arm": arm_name,
                        "direction": f"{dir_name}:{precision_mode}",
                        "ctx_len": len(tp_ids),
                        "gpu_sku": gpu_sku,
                        "latency_ms": round((time.perf_counter() - t_ex0) * 1000.0, 3),
                        "query_text": q_txt,
                        "expected_answer": exp,
                        "pred_text": pred,
                        "metrics": {
                            "strict_em": float(s_hit),
                            "normalized_em": float(n_hit),
                            "attn_out_cos": acos_val,
                            "neg_full_seq_kl": -kl,
                            "neg_nll": -nll,
                        },
                    }
                    jsonl_rows.append(row_obj)
                    if arm_name in ("native_oracle", "no_context", "seam_only"):
                        static_arm_cache[(arm_name, idx)] = {
                            "ppl": ppls[-1],
                            "kl": kl,
                            "nll": nll,
                            "acos": acos_val,
                            "s_hit": s_hit,
                            "n_hit": n_hit,
                            "row": row_obj,
                        }
                    elif arm_name == "mounted" and fam == "multiturn":
                        static_arm_cache[("mounted", precision_mode, idx)] = {
                            "ppl": ppls[-1],
                            "kl": kl,
                            "nll": nll,
                            "acos": acos_val,
                            "s_hit": s_hit,
                            "n_hit": n_hit,
                            "row": row_obj,
                        }

                arms_summary[arm_name] = {
                    "arm": arm_name,
                    "code_qa_strict_em": round(c_strict / max(1, len(code_tasks)), 4),
                    "code_qa_normalized_em": round(c_norm / max(1, len(code_tasks)), 4),
                    "multiturn_strict_em": round(m_strict / max(1, len(mt_tasks)), 4),
                    "multiturn_normalized_em": round(m_norm / max(1, len(mt_tasks)), 4),
                    "mean_ppl": round(float(np.mean(ppls)), 4),
                    "full_seq_kl_vs_oracle": round(float(np.mean(kls)), 6),
                    "attn_out_cos": round(float(np.mean(acos)), 6),
                    "mean_answer_nll": round(float(np.mean(nlls)), 4),
                }
                _log(
                    f"[{dir_name}:{precision_mode}] {arm_name:24s} | CodeStrict={arms_summary[arm_name]['code_qa_strict_em']:.3f} "
                    f"CodeNorm={arms_summary[arm_name]['code_qa_normalized_em']:.3f} MT={arms_summary[arm_name]['multiturn_strict_em']:.3f} "
                    f"KL={arms_summary[arm_name]['full_seq_kl_vs_oracle']:.4f} AttnCos={arms_summary[arm_name]['attn_out_cos']:.4f}"
                )
        finally:
            for h in hooks:
                h.remove()

        ora_ppl = arms_summary["native_oracle"]["mean_ppl"]
        ora_nll = arms_summary["native_oracle"]["mean_answer_nll"]
        seam_kl = arms_summary["seam_only"]["full_seq_kl_vs_oracle"]
        for rec in arms_summary.values():
            rec["delta_ppl"] = round(rec["mean_ppl"] - ora_ppl, 4)
            for prefix_k, metric_k in (
                ("code_qa_floor_norm_ret_strict", "code_qa_strict_em"),
                ("code_qa_floor_norm_ret_normalized", "code_qa_normalized_em"),
                ("multiturn_floor_norm_ret_strict", "multiturn_strict_em"),
                ("multiturn_floor_norm_ret_normalized", "multiturn_normalized_em"),
            ):
                rec[prefix_k] = round(
                    strict_eval.compute_floor_normalized_retention(
                        rec[metric_k],
                        arms_summary["seam_only"][metric_k],
                        arms_summary["native_oracle"][metric_k],
                    ),
                    4,
                )
            rec["soft_prompt_overfit_check"] = strict_eval.check_soft_prompt_overfit(
                mean_answer_nll=rec["mean_answer_nll"],
                native_oracle_nll=ora_nll,
                full_seq_kl_vs_oracle=rec["full_seq_kl_vs_oracle"],
                baseline_full_seq_kl=seam_kl,
            )
        return {"direction": dir_name, "precision": precision_mode, "arms": arms_summary}

    directions: dict[str, Any] = {}
    any_disq = False
    for dir_name in ("Inkling->E2B", "E2B->Inkling"):
        oracle_ref_dir: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        static_cache_dir: dict[tuple[str, int], dict[str, Any]] = {}
        donor_wire_dir: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}
        bf16_res = _eval_direction(dir_name, "bf16", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        bit3_res = _eval_direction(dir_name, "3bit", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        for r in (bf16_res, bit3_res):
            for rec in r["arms"].values():
                if rec["soft_prompt_overfit_check"]["disqualified"]:
                    any_disq = True
        directions[dir_name] = {
            "bf16": bf16_res,
            "3bit": bit3_res,
            "bf16_vs_3bit_delta": strict_eval.compute_bf16_vs_3bit_delta(bf16_res, bit3_res),
        }

    # Summarize Fix 3 attention-mass probe across N=3 E2B->Inkling mounted (3bit) examples
    per_layer_mean: dict[str, dict[str, float]] = {}
    if attn_mass_examples:
        mass_keys = ("header_pct", "learned_sink_pct", "mounted_prefix_pct", "native_seam_48_pct", "query_self_pct")
        for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS:
            vk = str(v_idx)
            vals = [ex["layers"][vk] for ex in attn_mass_examples if vk in ex.get("layers", {})]
            if vals:
                per_layer_mean[vk] = {mk: round(float(np.mean([r[mk] for r in vals])), 4) for mk in mass_keys}
        overall_mean = (
            {mk: round(float(np.mean([r[mk] for r in per_layer_mean.values()])), 4) for mk in mass_keys}
            if per_layer_mean
            else {}
        )
    else:
        overall_mean = {}

    attn_mass_report = {
        "schema": "kvhawk.v225_mount_fix/attn_mass_v1",
        "direction": "E2B->Inkling",
        "precision": "3bit",
        "arm": "mounted",
        "num_examples": len(attn_mass_examples),
        "sink_note": "Inkling2LoopFullAttention uses explicit learned per-head sink logits (self_attn.sink_proj).",
        "per_layer_mean_pct": per_layer_mean,
        "overall_mean_pct": overall_mean,
        "examples": attn_mass_examples,
    }
    mass_path = output_attn_mass_json or (output_json.parent / "v225_mount_fix_attn_mass.json")
    mass_path.parent.mkdir(parents=True, exist_ok=True)
    mass_path.write_text(json.dumps(attn_mass_report, indent=2), encoding="utf-8")
    _log(f"[Fix 3 Attn-Mass Probe] E2B->Inkling (3bit mounted, N={len(attn_mass_examples)}): {json.dumps(overall_mean)}")

    latency_table = strict_eval.benchmark_context_scaling_latency(spoke=inkling_spoke, device=device)
    report = {
        "schema": "kvhawk.eval_kvlight_strict/v2.2.8-rev4",
        "experiment": "v2.2.5_inkling_frozen_v234_svd_hub_mount_fix",
        "mode": "live_gpu_zero_shot",
        "status": "FAIL" if any_disq else "PASS",
        "disqualification_reason": "Soft-Prompt Overfit" if any_disq else None,
        "directions": directions,
        "attn_mass_probe_overall_pct": overall_mean,
        "context_scaling_latency": latency_table,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    strict_eval.write_markdown_report(report, output_md)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text(
        "\n".join(json.dumps(row) for row in jsonl_rows) + ("\n" if jsonl_rows else ""),
        encoding="utf-8",
    )
    return report


# ---------------------------------------------------------------------------
# 6. CPU Synthetic Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(output_json: Path | None = None) -> dict[str, Any]:
    """Deterministic 0.00 CU CPU dry-run verifying all v2.2.5 SVD-Hub contracts & losses."""
    import torch
    import torch.nn.functional as F
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    t0 = time.perf_counter()
    _log("=== KVHawk v2.2.5 Inkling <-> Frozen v2.3.4 SVD Hub: SYNTHETIC CPU DRY-RUN ===")
    verify_locked_strict_eval_sha()

    corpus = build_taskblind_continuation_corpus(min_tokens=1_500_000, seed=2026225)
    assert corpus["total_tokens"] >= 1_500_000
    assert corpus["disjointness_verified"] is True

    e2b_cfg = InvertedTrickshotSpokeConfig.e2b_default()
    ink_cfg = InvertedTrickshotSpokeConfig.inkling2_mini_default()
    e2b_spoke = InvertedTrickshotKVKeySpoke(e2b_cfg).eval()
    for p in e2b_spoke.parameters():
        p.requires_grad_(False)
    inkling_spoke = InvertedTrickshotKVKeySpoke(ink_cfg)

    e2b_audit = e2b_spoke.audit_budget(E2B_MAX_BYTES)
    ink_audit = inkling_spoke.audit_budget(INKLING_MAX_BYTES)
    assert e2b_audit["within_budget"] and ink_audit["within_budget"]
    assert ink_audit["active_parametrizations"] == 0
    assert ink_cfg.k_causal_conv_kernel == 0
    assert 0.60 <= ink_audit["k_fraction"] <= 0.70, ink_audit

    # Lock 4 Utf8SpanLattice cross-tokenizer alignment & wire packet check
    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    sample_txt = "def dispatch_shard(node_id: str, epoch: int) -> int:\n    return epoch * 17\n"
    spans = lattice.build_spans(sample_txt)
    # Simulated heterogeneous token byte splits (donor coarse, receiver fine)
    donor_bs = [(sp.start_byte, sp.end_byte) for sp in spans]
    recv_bs = []
    for sp in spans:
        mid = (sp.start_byte + sp.end_byte) // 2
        if sp.end_byte - sp.start_byte >= 2:
            recv_bs.extend([(sp.start_byte, mid), (mid, sp.end_byte)])
        else:
            recv_bs.append((sp.start_byte, sp.end_byte))
    mapping = lattice.align_byte_spans(sample_txt, donor_bs, recv_bs)

    torch.manual_seed(2026225)
    n_d = len(donor_bs)
    n_r = len(recv_bs)
    z_latent = torch.randn(mapping.num_spans, 64)
    p_e2b = torch.randn(64, 512) / 8.0
    p_ink = torch.randn(64, 1024) / 8.0

    # Build token-level KV in donor & target spaces
    z_d = Utf8SpanLattice.unpool_torch(z_latent, mapping.donor_token_to_spans, pooling="last_subword")
    z_r = Utf8SpanLattice.unpool_torch(z_latent, mapping.target_token_to_spans, pooling="last_subword")
    e2b_nat = {
        li: ((z_d @ p_e2b).reshape(n_d, 1, 512), torch.tanh(z_d @ p_e2b).reshape(n_d, 1, 512))
        for li in E2B_GLOBAL_LAYERS
    }
    ink_nat = {
        v: ((z_r @ p_ink).reshape(n_r, 8, 128), torch.tanh(z_r @ p_ink).reshape(n_r, 8, 128))
        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
    }

    with torch.no_grad():
        can_e2b = e2b_spoke.write_to_canonical(e2b_nat, quantize_3bit_ste=False)
        can_e2b_sp_k = torch.stack(
            [Utf8SpanLattice.pool_torch(can_e2b[b][0], mapping.donor_span_to_tokens, pooling="last_subword") for b in range(3)],
            dim=1,
        )
        can_e2b_sp_v = torch.stack(
            [Utf8SpanLattice.pool_torch(can_e2b[b][1], mapping.donor_span_to_tokens, pooling="last_subword") for b in range(3)],
            dim=1,
        )
        ink_sp_k = torch.stack(
            [Utf8SpanLattice.pool_torch(ink_nat[v][0], mapping.target_span_to_tokens, pooling="last_subword") for v in INKLING_GLOBAL_VIRTUAL_LAYERS],
            dim=1,
        )
        ink_sp_v = torch.stack(
            [Utf8SpanLattice.pool_torch(ink_nat[v][1], mapping.target_span_to_tokens, pooling="last_subword") for v in INKLING_GLOBAL_VIRTUAL_LAYERS],
            dim=1,
        )
        e2b_sp_k = torch.stack(
            [Utf8SpanLattice.pool_torch(e2b_nat[li][0], mapping.donor_span_to_tokens, pooling="last_subword") for li in E2B_GLOBAL_LAYERS],
            dim=1,
        )
        e2b_sp_v = torch.stack(
            [Utf8SpanLattice.pool_torch(e2b_nat[li][1], mapping.donor_span_to_tokens, pooling="last_subword") for li in E2B_GLOBAL_LAYERS],
            dim=1,
        )

    # Validate Lock 4 wire packet
    pkt = strict_eval.build_strict_wire_packet(
        [(sp.start_byte, sp.end_byte) for sp in mapping.spans],
        can_e2b_sp_k.permute(1, 0, 2, 3).numpy(),
        can_e2b_sp_v.permute(1, 0, 2, 3).numpy(),
    )
    strict_eval.validate_wire_packet(pkt)

    e2b_gram = {li: torch.eye(512).unsqueeze(0) for li in E2B_GLOBAL_LAYERS}
    ink_gram = {v: torch.eye(128).unsqueeze(0).repeat(8, 1, 1) for v in INKLING_GLOBAL_VIRTUAL_LAYERS}

    opt = torch.optim.AdamW(inkling_spoke.write_parameters() + inkling_spoke.read_parameters(), lr=1e-3)
    losses = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        loss, _ = _stage0_step(
            e2b_spoke=e2b_spoke,
            inkling_spoke=inkling_spoke,
            batch_can_e2b_k=can_e2b_sp_k,
            batch_can_e2b_v=can_e2b_sp_v,
            batch_e2b_k=e2b_sp_k,
            batch_e2b_v=e2b_sp_v,
            batch_ink_k=ink_sp_k,
            batch_ink_v=ink_sp_v,
            e2b_gram=e2b_gram,
            ink_gram=ink_gram,
            e2b_consumers={4: 1, 9: 1, 14: 5},
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Expected Stage-0 synthetic loss drop: {losses}"

    # Verify Stage-1 NoPE key_routing_kl + cave_value_loss + coupled_wo + QAT 3-bit STE
    q_ink = torch.randn(6, 24, 128)
    w_o_ink = torch.randn(64, 24 * 128) / math.sqrt(24 * 128)
    gram_23 = torch.einsum("mgqd,mgqk->gdk", w_o_ink.reshape(64, 8, 3, 128), w_o_ink.reshape(64, 8, 3, 128))
    w_t = torch.full((6,), 1.2)
    from kvhawk.light.mlp_spoke import unit_sphere_3bit_ste

    can_sp_qat = {b: (unit_sphere_3bit_ste(can_e2b_sp_k[:, b]), unit_sphere_3bit_ste(can_e2b_sp_v[:, b])) for b in range(3)}
    can_tok_ink = {
        b: (
            Utf8SpanLattice.unpool_torch(can_sp_qat[b][0], mapping.target_token_to_spans, pooling="last_subword"),
            Utf8SpanLattice.unpool_torch(can_sp_qat[b][1], mapping.target_token_to_spans, pooling="last_subword"),
        )
        for b in range(3)
    }
    hat_ink = inkling_spoke.read_from_canonical(can_tok_ink)
    l_kkl = key_routing_kl_loss(q_ink, hat_ink[23][0], ink_nat[23][0], lambda_warm=0.1, token_weights=w_t)
    l_cv = cave_value_loss(hat_ink[23][1], ink_nat[23][1], gram_23)
    l_wo = coupled_attn_output_wo_loss(q_ink, hat_ink[23][0], hat_ink[23][1], ink_nat[23][0], ink_nat[23][1], w_o_ink, token_weights=w_t)
    (l_kkl + l_cv + l_wo).backward()

    bake_cayley_for_export(inkling_spoke)
    payload = inkling_spoke.export_fp16_state_dict()
    assert payload["budget_audit"]["within_budget"] and payload["budget_audit"]["active_parametrizations"] == 0

    report = {
        "schema": "kvhawk.v225_inkling_svd_hub/dry_run",
        "status": "PASS",
        "compute_units": 0.0,
        "corpus_tokens": corpus["total_tokens"],
        "inkling_audit": payload["budget_audit"],
        "e2b_audit": e2b_audit,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"Dry-run PASS: inkling={ink_audit['fp16_mb']}MB k_frac={ink_audit['k_fraction']} loss={losses[0]:.4f}->{losses[-1]:.4f}")
    return report


# ---------------------------------------------------------------------------
# 7. Live GPU Training (`Stage-0` + `Stage-1`) & Strict Evaluation
# ---------------------------------------------------------------------------


def run_live_training_and_eval(
    *,
    frozen_hub_path: Path,
    frozen_e2b_path: Path,
    output_dir: Path,
    cfg: V225SvdHubTrainConfig,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v229.train_v229_trickshot import (
        _build_model_loss_banks,
        compute_prefix_dependence_weights,
        compute_weighted_logit_kl_loss,
        load_gemma4_bf16_cpu_ple,
    )
    from kvhawk.light.mlp_spoke import unit_sphere_3bit_ste

    t_start = time.perf_counter()
    verify_locked_strict_eval_sha()
    if not torch.cuda.is_available():
        raise RuntimeError("Live v2.2.5 SVD-Hub run requires CUDA.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    _log(f"Starting v2.2.5 Inkling <-> Frozen v2.3.4 SVD Hub on {gpu_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    e2b_model, e2b_tok, e2b_adapter, e2b_meta = load_gemma4_bf16_cpu_ple(E2B_MODEL_ID, device)
    ink_model, ink_tok, ink_geo, ink_meta = load_inkling_bf16(INKLING_MODEL_ID, device)

    e2b_spoke, e2b_audit, hub_meta = load_frozen_v234_artifacts(
        frozen_hub_path=frozen_hub_path,
        frozen_e2b_path=frozen_e2b_path,
        device=device,
    )

    corpus = build_taskblind_continuation_corpus(
        min_tokens=cfg.min_corpus_tokens,
        tokenizer=e2b_tok,
        seed=cfg.seed,
    )
    assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True
    _log(f"Corpus verified: files={corpus['num_source_files']} chunks={corpus['num_chunks']} tokens={corpus['total_tokens']:,}")

    ink_cfg = InvertedTrickshotSpokeConfig.inkling2_mini_default(model_id=INKLING_MODEL_ID)
    inkling_spoke = InvertedTrickshotKVKeySpoke(ink_cfg).to(device)
    ink_init_audit = inkling_spoke.audit_budget(INKLING_MAX_BYTES)
    _log(f"Inkling spoke init budget: {ink_init_audit}")
    assert ink_init_audit["within_budget"] and ink_init_audit["active_parametrizations"] == 0

    e2b_gram, e2b_wo, e2b_scales, e2b_consumers = _build_model_loss_banks(e2b_model, E2B_GLOBAL_LAYERS)
    ink_gram, ink_wo, ink_scales, ink_consumers = _build_inkling_loss_banks(ink_model, INKLING_GLOBAL_VIRTUAL_LAYERS)
    e2b_gram_gpu = {li: g.to(device=device, dtype=torch.float32) for li, g in e2b_gram.items()}
    ink_gram_gpu = {v: g.to(device=device, dtype=torch.float32) for v, g in ink_gram.items()}
    e2b_wo_f32 = {li: w.detach().float() for li, w in e2b_wo.items()}
    ink_wo_f32 = {v: w.detach().float() for v, w in ink_wo.items()}

    e2b_tm = b220._get_text_model(e2b_model)
    e2b_tc = e2b_tm.config
    e2b_dtype = next(e2b_tm.parameters()).dtype
    ink_tm = getattr(ink_model, "model", ink_model)
    ink_tc = ink_tm.config
    ink_dtype = next(ink_tm.parameters()).dtype
    bos_id_2b = getattr(e2b_tok, "bos_token_id", None)

    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    rng = np.random.default_rng(cfg.seed)
    chunks = corpus["chunks"]
    perm = rng.permutation(len(chunks))

    # ------------------------------------------------------------------
    # Harvest Stage-0 Span-Aligned Train/Val Pairs (Frozen E2B SVD Hub, B=8)
    # ------------------------------------------------------------------
    n_needed = cfg.stage0_train_seqs + cfg.stage0_val_seqs
    s0_pending: list[dict[str, Any]] = []
    val_chunk_set: set[int] = set()
    t_harv = time.perf_counter()
    ink_pad_id = int(getattr(ink_tok, "pad_token_id", None) or getattr(ink_tok, "eos_token_id", None) or 0)

    for idx_c in perm:
        if len(s0_pending) >= n_needed:
            break
        raw_txt = chunks[int(idx_c)]["text"]
        e_ids_raw, e_bspans = extract_hf_token_byte_spans(e2b_tok, raw_txt, add_special_tokens=False)
        i_ids_raw, i_bspans = extract_hf_token_byte_spans(ink_tok, raw_txt, add_special_tokens=False)
        if len(e_ids_raw) > cfg.stage0_seq_max_tokens - 1 or len(i_ids_raw) > cfg.stage0_seq_max_tokens:
            frac = min(
                (cfg.stage0_seq_max_tokens - 2) / max(1, len(e_ids_raw)),
                (cfg.stage0_seq_max_tokens - 1) / max(1, len(i_ids_raw)),
            )
            cut = max(128, int(len(raw_txt) * frac))
            raw_txt = raw_txt[:cut]
            e_ids_raw, e_bspans = extract_hf_token_byte_spans(e2b_tok, raw_txt, add_special_tokens=False)
            i_ids_raw, i_bspans = extract_hf_token_byte_spans(ink_tok, raw_txt, add_special_tokens=False)
        if len(e_ids_raw) < 64 or len(i_ids_raw) < 64:
            continue

        e_in_ids = ([int(bos_id_2b)] + e_ids_raw) if bos_id_2b is not None else e_ids_raw
        e_off = 1 if bos_id_2b is not None else 0
        mapping = lattice.align_byte_spans(raw_txt, e_bspans, i_bspans)
        if mapping.num_spans < 32:
            continue

        with torch.no_grad():
            e_t = torch.tensor([e_in_ids], dtype=torch.long, device=device)
            p2, _ = b220._extract_global_prerope_kv(e2b_model, e2b_adapter, E2B_GLOBAL_LAYERS, e_t)
            e_kv_body = {
                li: (
                    torch.from_numpy(p2[li][0][e_off:].astype(np.float32)).to(device),
                    torch.from_numpy(p2[li][1][e_off:].astype(np.float32)).to(device),
                )
                for li in E2B_GLOBAL_LAYERS
            }
            can_e2b = e2b_spoke.write_to_canonical(e_kv_body, quantize_3bit_ste=False)
            can_k_sp = np.stack(
                [
                    Utf8SpanLattice.pool_torch(can_e2b[b][0], mapping.donor_span_to_tokens, pooling="last_subword")
                    .half()
                    .cpu()
                    .numpy()
                    for b in range(3)
                ],
                axis=0,
            )
            can_v_sp = np.stack(
                [
                    Utf8SpanLattice.pool_torch(can_e2b[b][1], mapping.donor_span_to_tokens, pooling="last_subword")
                    .half()
                    .cpu()
                    .numpy()
                    for b in range(3)
                ],
                axis=0,
            )
            e_k_sp = np.stack(
                [
                    Utf8SpanLattice.pool_torch(e_kv_body[li][0], mapping.donor_span_to_tokens, pooling="last_subword")
                    .half()
                    .cpu()
                    .numpy()
                    for li in E2B_GLOBAL_LAYERS
                ],
                axis=0,
            )
            e_v_sp = np.stack(
                [
                    Utf8SpanLattice.pool_torch(e_kv_body[li][1], mapping.donor_span_to_tokens, pooling="last_subword")
                    .half()
                    .cpu()
                    .numpy()
                    for li in E2B_GLOBAL_LAYERS
                ],
                axis=0,
            )
        s0_pending.append(
            {
                "chunk_idx": int(idx_c),
                "i_ids_raw": i_ids_raw,
                "target_span_to_tokens": mapping.target_span_to_tokens,
                "can_e2b_k": can_k_sp,
                "can_e2b_v": can_v_sp,
                "e2b_k": e_k_sp,
                "e2b_v": e_v_sp,
            }
        )

    _log(f"  [Harvest E2B+Align] {len(s0_pending)}/{n_needed} seqs ready ({time.perf_counter() - t_harv:.1f}s); running B=8 Inkling harvest...")
    span_pairs: list[dict[str, Any]] = []
    harv_bsz = 8
    for b_start in range(0, len(s0_pending), harv_bsz):
        batch_items = s0_pending[b_start : b_start + harv_bsz]
        i_inp_b, i_mask_b, i_pos_b = _pad_batch_right(
            [it["i_ids_raw"] for it in batch_items],
            ink_pad_id,
            device,
        )
        with torch.no_grad():
            i_out = ink_model.model(
                input_ids=i_inp_b,
                attention_mask=i_mask_b,
                position_ids=i_pos_b,
                cache=DynamicCache(config=ink_tc),
                use_cache=True,
            )
            i_c = i_out.cache
            for bi, it in enumerate(batch_items):
                i_len = len(it["i_ids_raw"])
                s2t = it["target_span_to_tokens"]
                ink_k_sp = np.stack(
                    [
                        Utf8SpanLattice.pool_torch(
                            i_c.layers[v_idx].keys[bi, :, :i_len, :].float().permute(1, 0, 2),
                            s2t,
                            pooling="last_subword",
                        )
                        .half()
                        .cpu()
                        .numpy()
                        for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                    ],
                    axis=0,
                )
                ink_v_sp = np.stack(
                    [
                        Utf8SpanLattice.pool_torch(
                            i_c.layers[v_idx].values[bi, :, :i_len, :].float().permute(1, 0, 2),
                            s2t,
                            pooling="last_subword",
                        )
                        .half()
                        .cpu()
                        .numpy()
                        for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                    ],
                    axis=0,
                )
                span_pairs.append(
                    {
                        "chunk_idx": it["chunk_idx"],
                        "can_e2b_k": it["can_e2b_k"],
                        "can_e2b_v": it["can_e2b_v"],
                        "e2b_k": it["e2b_k"],
                        "e2b_v": it["e2b_v"],
                        "ink_k": ink_k_sp,
                        "ink_v": ink_v_sp,
                    }
                )
            del i_out, i_c
        if len(span_pairs) % 96 == 0 or len(span_pairs) == len(s0_pending):
            _log(f"  [Harvest Inkling B=8] {len(span_pairs)}/{len(s0_pending)} chunks ({time.perf_counter() - t_harv:.1f}s)")
    del s0_pending

    assert len(span_pairs) >= cfg.stage0_val_seqs + 32
    tr_pairs = span_pairs[: -cfg.stage0_val_seqs]
    val_pairs = span_pairs[-cfg.stage0_val_seqs :]
    for p in val_pairs:
        val_chunk_set.add(p["chunk_idx"])

    # Concatenate Stage-0 training spans on GPU for fast Stage-0 optimization
    tr_can_k = torch.from_numpy(np.concatenate([p["can_e2b_k"] for p in tr_pairs], axis=1)).permute(1, 0, 2, 3).to(device)
    tr_can_v = torch.from_numpy(np.concatenate([p["can_e2b_v"] for p in tr_pairs], axis=1)).permute(1, 0, 2, 3).to(device)
    tr_e2b_k = torch.from_numpy(np.concatenate([p["e2b_k"] for p in tr_pairs], axis=1)).permute(1, 0, 2, 3).to(device)
    tr_e2b_v = torch.from_numpy(np.concatenate([p["e2b_v"] for p in tr_pairs], axis=1)).permute(1, 0, 2, 3).to(device)
    tr_ink_k = torch.from_numpy(np.concatenate([p["ink_k"] for p in tr_pairs], axis=1)).permute(1, 0, 2, 3).to(device)
    tr_ink_v = torch.from_numpy(np.concatenate([p["ink_v"] for p in tr_pairs], axis=1)).permute(1, 0, 2, 3).to(device)
    n_tr_spans = int(tr_ink_k.shape[0])
    _log(f"Harvested {len(tr_pairs)} train seqs ({n_tr_spans:,} spans) + {len(val_pairs)} val seqs in {time.perf_counter() - t_harv:.1f}s")

    ink_cal_k_np = {v_idx: tr_ink_k[:, i].float().cpu().numpy() for i, v_idx in enumerate(INKLING_GLOBAL_VIRTUAL_LAYERS)}
    ink_cal_v_np = {v_idx: tr_ink_v[:, i].float().cpu().numpy() for i, v_idx in enumerate(INKLING_GLOBAL_VIRTUAL_LAYERS)}
    hub_cal_k_np = {b: tr_can_k[:, b].float().cpu().numpy() for b in range(3)}
    inkling_spoke.init_stats_from_numpy(ink_cal_k_np, ink_cal_v_np)
    initialize_inkling_from_frozen_hub(inkling_spoke=inkling_spoke, ink_cal_k=ink_cal_k_np, hub_cal_k=hub_cal_k_np)

    step0_eval = evaluate_v225_stage0(
        e2b_spoke=e2b_spoke,
        inkling_spoke=inkling_spoke,
        val_pairs=val_pairs,
        e2b_gram_gpu=e2b_gram_gpu,
        ink_gram_gpu=ink_gram_gpu,
        device=device,
        quantize_3bit_ste=False,
    )
    _log(f"Step-0 Inkling <-> Frozen v2.3.4 SVD Hub Eval: {json.dumps(step0_eval)}")

    # ------------------------------------------------------------------
    # Stage-0: 1,500 Feature-Only Steps
    # ------------------------------------------------------------------
    ink_params = inkling_spoke.write_parameters() + inkling_spoke.read_parameters()
    opt0 = torch.optim.AdamW(ink_params, lr=cfg.stage0_lr, weight_decay=cfg.weight_decay)
    s0_hist: list[dict[str, float]] = []
    t_s0 = time.perf_counter()

    for step in range(1, cfg.stage0_steps + 1):
        cur_lr = _cosine_anneal(step, cfg.stage0_steps, cfg.stage0_lr, cfg.stage0_min_lr)
        for pg in opt0.param_groups:
            pg["lr"] = cur_lr
        idx_t = torch.randint(0, n_tr_spans, (min(cfg.stage0_batch_tokens, n_tr_spans),), device=device)
        opt0.zero_grad(set_to_none=True)
        loss0, m0 = _stage0_step(
            e2b_spoke=e2b_spoke,
            inkling_spoke=inkling_spoke,
            batch_can_e2b_k=tr_can_k[idx_t].float(),
            batch_can_e2b_v=tr_can_v[idx_t].float(),
            batch_e2b_k=tr_e2b_k[idx_t].float(),
            batch_e2b_v=tr_e2b_v[idx_t].float(),
            batch_ink_k=tr_ink_k[idx_t].float(),
            batch_ink_v=tr_ink_v[idx_t].float(),
            e2b_gram=e2b_gram_gpu,
            ink_gram=ink_gram_gpu,
            e2b_consumers=e2b_consumers,
        )
        loss0.backward()
        torch.nn.utils.clip_grad_norm_(ink_params, max_norm=1.0)
        opt0.step()
        s0_hist.append(m0)

        if step == 1 or step % 250 == 0 or step == cfg.stage0_steps:
            _log(
                f"[Stage-0] step {step}/{cfg.stage0_steps} lr={cur_lr:.2e} loss={m0['loss']:.4f} "
                f"k_2toi={m0['k_2toi']:.4f} v_2toi={m0['v_2toi']:.4f} "
                f"k_ito2={m0['k_ito2']:.4f} v_ito2={m0['v_ito2']:.4f} "
                f"hub_anc={m0['hub_anc']:.4f} ({time.perf_counter() - t_s0:.1f}s)"
            )

    del tr_can_k, tr_can_v, tr_e2b_k, tr_e2b_v, tr_ink_k, tr_ink_v, opt0
    gc.collect()
    torch.cuda.empty_cache()

    stage0_eval = evaluate_v225_stage0(
        e2b_spoke=e2b_spoke,
        inkling_spoke=inkling_spoke,
        val_pairs=val_pairs,
        e2b_gram_gpu=e2b_gram_gpu,
        ink_gram_gpu=ink_gram_gpu,
        device=device,
        quantize_3bit_ste=False,
    )
    _log(f"[Stage-0 END EVAL] {json.dumps(stage0_eval)}")

    # ------------------------------------------------------------------
    # Stage-1 Teacher Bank Pre-Harvest (B=8 Inkling + E2B -> CPU RAM)
    # ------------------------------------------------------------------
    train_chunk_indices = [i for i in range(len(chunks)) if i not in val_chunk_set]
    rng.shuffle(train_chunk_indices)
    t_bank = time.perf_counter()
    bank_specs: list[dict[str, Any]] = []
    for ch_idx in train_chunk_indices:
        if len(bank_specs) >= cfg.stage1_bank_size:
            break
        raw_txt = chunks[ch_idx]["text"]
        e_all = e2b_tok.encode(raw_txt, add_special_tokens=False)
        if len(e_all) > cfg.max_seq_tokens:
            raw_txt = raw_txt[: int(len(raw_txt) * (cfg.max_seq_tokens / max(1, len(e_all))))]
        pt, ct = _split_text_at_midpoint(raw_txt)
        ep_raw, e_bs = extract_hf_token_byte_spans(e2b_tok, pt, add_special_tokens=False)
        ec_raw = e2b_tok.encode(ct, add_special_tokens=False)
        ip_raw, i_bs = extract_hf_token_byte_spans(ink_tok, pt, add_special_tokens=False)
        ic_raw = ink_tok.encode(ct, add_special_tokens=False)
        if not (
            len(ep_raw) >= 64
            and len(ip_raw) >= 64
            and len(ec_raw) >= 32
            and len(ic_raw) >= 32
            and (len(ep_raw) + len(ec_raw)) <= cfg.max_seq_tokens
            and (len(ip_raw) + len(ic_raw)) <= cfg.max_seq_tokens
        ):
            continue
        mapping = lattice.align_byte_spans(pt, e_bs, i_bs)
        if mapping.num_spans < 32:
            continue
        e_p_ids = ([int(bos_id_2b)] + ep_raw) if bos_id_2b is not None else ep_raw
        bank_specs.append(
            {
                "e_p_ids": e_p_ids,
                "e_c_ids": ec_raw,
                "i_p_ids": ip_raw,
                "i_c_ids": ic_raw,
                "mapping": mapping,
            }
        )
    assert len(bank_specs) >= 32, f"Insufficient Stage-1 bank specs: {len(bank_specs)}"
    _log(f"[Stage-1 Bank] Sampled {len(bank_specs)} sequences ({time.perf_counter() - t_bank:.1f}s); extracting E2B + B=8 Inkling teachers...")

    e_hdr_len = 1 if bos_id_2b is not None else 0
    # E2B per-item pre-harvest (fast ~15ms/item)
    e_o_cap: dict[int, torch.Tensor] = {}
    e_q_cap: dict[int, torch.Tensor] = {}
    e_oh_h = [e2b_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: e_o_cap.__setitem__(l_i, o)) for li in E2B_GLOBAL_LAYERS]
    e_qh_h = [e2b_tm.layers[li].self_attn.q_norm.register_forward_hook(lambda _m, _i, o, l_i=li: e_q_cap.__setitem__(l_i, o.detach().float())) for li in E2B_GLOBAL_LAYERS]
    try:
        with torch.no_grad():
            for spec in bank_specs:
                e_p_ids = spec["e_p_ids"]
                e_c_ids = spec["e_c_ids"]
                e_split = len(e_p_ids)
                e_t_suf = len(e_c_ids) - 1
                e_seam = min(cfg.seam_tokens, e_split)
                e_full_t = torch.tensor([e_p_ids + e_c_ids], dtype=torch.long, device=device)
                e_targets = torch.tensor(e_c_ids[1:], dtype=torch.long, device=device)

                e_nat_out = e2b_model.model(
                    input_ids=e_full_t,
                    past_key_values=DynamicCache(config=e2b_tc),
                    use_cache=True,
                    return_dict=True,
                )
                e_last_h = e_nat_out.last_hidden_state[0, e_split : e_split + e_t_suf, :].detach()
                e_ora_logits = _e2b_logits_from_hidden(e2b_model, e_last_h)
                e_nll_ora = F.cross_entropy(e_ora_logits, e_targets, reduction="none")
                dummy_h = torch.empty((1, 1, int(e2b_tc.hidden_size)), dtype=e2b_dtype, device=device)
                e_all_pos = torch.arange(0, len(e_p_ids) + len(e_c_ids), dtype=torch.long, device=device).unsqueeze(0)
                cos_all, sin_all = e2b_tm.rotary_emb(dummy_h, e_all_pos, "full_attention")
                e_cos_p = cos_all[0, e_hdr_len:e_split].detach().float()
                e_sin_p = sin_all[0, e_hdr_len:e_split].detach().float()
                e_cos_suf = cos_all[0, e_split : e_split + e_t_suf].detach().float()
                e_sin_suf = sin_all[0, e_split : e_split + e_t_suf].detach().float()

                e_o_ora = {li: e_o_cap[li][0, e_split : e_split + e_t_suf, :].detach().to(torch.float16).cpu() for li in E2B_GLOBAL_LAYERS}
                e_q_suf = {}
                e_pre_hdr = {}
                e_pre_body_gpu = {}
                e_pre_body_cpu = {}
                for li in E2B_GLOBAL_LAYERS:
                    qt = e_q_cap[li][0]
                    if qt.shape[0] != len(e_p_ids) + len(e_c_ids):
                        qt = qt.permute(1, 0, 2)
                    e_q_suf[li] = apply_rotary_pos_emb_torch(qt[e_split : e_split + e_t_suf], e_cos_suf, e_sin_suf).detach().to(torch.float16).cpu()
                    lc = e_nat_out.past_key_values.layers[li]
                    e_pre_hdr[li] = (lc.keys[:, :, :e_hdr_len, :].detach().cpu(), lc.values[:, :, :e_hdr_len, :].detach().cpu())
                    k_post_b = lc.keys[0, :, e_hdr_len:e_split, :].detach().permute(1, 0, 2).float()
                    v_pre_b = lc.values[0, :, e_hdr_len:e_split, :].detach().permute(1, 0, 2).float()
                    k_pre_b = apply_rotary_pos_emb_torch(k_post_b, e_cos_p, e_sin_p, sign=-1.0)
                    e_pre_body_gpu[li] = (k_pre_b, v_pre_b)
                    e_pre_body_cpu[li] = (k_pre_b.to(torch.float16).cpu(), v_pre_b.to(torch.float16).cpu())
                del e_nat_out, e_ora_logits

                can_e2b_tok = e2b_spoke.write_to_canonical(e_pre_body_gpu, quantize_3bit_ste=False)
                can_e2b_span = {
                    b: (
                        Utf8SpanLattice.pool_torch(can_e2b_tok[b][0], spec["mapping"].donor_span_to_tokens, pooling="last_subword").to(torch.float16).cpu(),
                        Utf8SpanLattice.pool_torch(can_e2b_tok[b][1], spec["mapping"].donor_span_to_tokens, pooling="last_subword").to(torch.float16).cpu(),
                    )
                    for b in range(3)
                }

                e_clean_ids = ([int(bos_id_2b)] + e_c_ids) if bos_id_2b is not None else e_c_ids
                e_clean_off = 1 if bos_id_2b is not None else 0
                e_clean_out = e2b_model(input_ids=torch.tensor([e_clean_ids], dtype=torch.long, device=device), use_cache=False)
                e_nll_clean = F.cross_entropy(e_clean_out.logits[0, e_clean_off : e_clean_off + e_t_suf, :].detach().float(), e_targets, reduction="none")
                e_w_t = compute_prefix_dependence_weights(e_nll_clean, e_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap).cpu()
                e_pct_gt1 = float(((e_nll_clean - e_nll_ora) > 1.0).float().mean().item() * 100.0)
                e_seam_out = e2b_model(
                    input_ids=torch.tensor([e_p_ids[-e_seam:]], dtype=torch.long, device=device),
                    position_ids=torch.arange(e_split - e_seam, e_split, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=DynamicCache(config=e2b_tc),
                    use_cache=True,
                )
                e_seam_cpu = _move_cache_tensors(e_seam_out.past_key_values, torch.device("cpu"), clone=False)
                del e_clean_out, e_seam_out, e_pre_body_gpu

                spec.update(
                    {
                        "e_split": e_split,
                        "e_t_suf": e_t_suf,
                        "e_seam": e_seam,
                        "e_last_hidden": e_last_h.to(e2b_dtype).cpu(),
                        "e_cos_p": e_cos_p.to(torch.float16).cpu(),
                        "e_sin_p": e_sin_p.to(torch.float16).cpu(),
                        "e_o_ora": e_o_ora,
                        "e_q_suf": e_q_suf,
                        "e_pre_hdr": e_pre_hdr,
                        "e_pre_body": e_pre_body_cpu,
                        "can_e2b_span": can_e2b_span,
                        "e_w_t": e_w_t,
                        "e_pct_gt1": e_pct_gt1,
                        "e_seam_cache": e_seam_cpu,
                    }
                )
    finally:
        for h in e_oh_h + e_qh_h:
            h.remove()

    # Inkling B=8 batched pre-harvest (i_nat, i_clean, i_seam)
    i_o_cap: dict[int, torch.Tensor] = {}
    i_q_cap: dict[int, torch.Tensor] = {}
    i_o_cnt: dict[int, int] = {}
    i_q_cnt: dict[int, int] = {}
    i_oh_pre, i_qh_pre = [], []
    for pl in (5, 11, 17, 23):
        def _mk_op(p_l: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                c = i_o_cnt.get(p_l, 0)
                i_o_cnt[p_l] = c + 1
                vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                if c < len(vs):
                    i_o_cap[vs[c]] = out
            return _hk
        def _mk_qp(p_l: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                c = i_q_cnt.get(p_l, 0)
                i_q_cnt[p_l] = c + 1
                vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                if c < len(vs):
                    i_q_cap[vs[c]] = out.detach()
            return _hk
        i_oh_pre.append(ink_tm.layers[pl].self_attn.o_proj.register_forward_hook(_mk_op(pl)))
        i_qh_pre.append(ink_tm.layers[pl].self_attn.q_proj.register_forward_hook(_mk_qp(pl)))

    bank_bsz = 8
    try:
        with torch.no_grad():
            for b_start in range(0, len(bank_specs), bank_bsz):
                batch_specs = bank_specs[b_start : b_start + bank_bsz]
                bsz = len(batch_specs)

                # 1) Batched i_nat
                i_o_cap.clear()
                i_q_cap.clear()
                i_o_cnt.clear()
                i_q_cnt.clear()
                inp_b, mask_b, pos_b = _pad_batch_right(
                    [s["i_p_ids"] + s["i_c_ids"] for s in batch_specs],
                    ink_pad_id,
                    device,
                )
                i_nat_b = ink_model.model(
                    input_ids=inp_b,
                    attention_mask=mask_b,
                    position_ids=pos_b,
                    cache=DynamicCache(config=ink_tc),
                    use_cache=True,
                )
                i_nll_ora_list = []
                for bi, spec in enumerate(batch_specs):
                    i_split = len(spec["i_p_ids"])
                    i_t_suf = len(spec["i_c_ids"]) - 1
                    i_last_h = i_nat_b.last_hidden_state[bi, i_split : i_split + i_t_suf, :].detach()
                    i_ora_logits = ink_model.logit_softcap(ink_model.lm_head(i_last_h).float())
                    i_targets = torch.tensor(spec["i_c_ids"][1:], dtype=torch.long, device=device)
                    i_nll_ora_list.append(F.cross_entropy(i_ora_logits, i_targets, reduction="none"))

                    spec["i_split"] = i_split
                    spec["i_t_suf"] = i_t_suf
                    spec["i_seam"] = min(cfg.seam_tokens, i_split)
                    spec["i_last_hidden"] = i_last_h.to(ink_dtype).cpu()
                    spec["i_o_ora"] = {
                        v: i_o_cap[v][bi, i_split : i_split + i_t_suf, :].detach().to(torch.float16).cpu()
                        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                    }
                    spec["i_q_suf"] = {
                        v: i_q_cap[v][bi, :, i_split : i_split + i_t_suf, :].permute(1, 0, 2).detach().to(torch.float16).cpu()
                        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                    }
                    spec["i_pre_body"] = {
                        v: (
                            i_nat_b.cache.layers[v].keys[bi, :, :i_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                            i_nat_b.cache.layers[v].values[bi, :, :i_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                        )
                        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                    }
                    del i_ora_logits, i_targets
                del i_nat_b
                i_o_cap.clear()
                i_q_cap.clear()

                # 2) Batched i_clean (no hooks needed)
                c_inp_b, c_mask_b, c_pos_b = _pad_batch_right(
                    [s["i_c_ids"] for s in batch_specs],
                    ink_pad_id,
                    device,
                )
                i_clean_b = ink_model.model(
                    input_ids=c_inp_b,
                    attention_mask=c_mask_b,
                    position_ids=c_pos_b,
                    use_cache=False,
                )
                for bi, spec in enumerate(batch_specs):
                    i_t_suf = spec["i_t_suf"]
                    c_h = i_clean_b.last_hidden_state[bi, :i_t_suf, :].detach()
                    i_clean_logits = ink_model.logit_softcap(ink_model.lm_head(c_h).float())
                    i_targets = torch.tensor(spec["i_c_ids"][1:], dtype=torch.long, device=device)
                    i_nll_clean = F.cross_entropy(i_clean_logits, i_targets, reduction="none")
                    i_nll_ora = i_nll_ora_list[bi]
                    spec["i_w_t"] = compute_prefix_dependence_weights(
                        i_nll_clean, i_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                    ).cpu()
                    spec["i_pct_gt1"] = float(((i_nll_clean - i_nll_ora) > 1.0).float().mean().item() * 100.0)
                    del i_clean_logits, i_targets
                del i_clean_b, i_nll_ora_list

                # 3) Batched i_seam (exact seam_tokens length; fallback if mixed)
                seam_lens = [s["i_seam"] for s in batch_specs]
                if len(set(seam_lens)) == 1:
                    s_len = seam_lens[0]
                    s_inp_b = torch.tensor(
                        [s["i_p_ids"][-s_len:] for s in batch_specs],
                        dtype=torch.long,
                        device=device,
                    )
                    s_pos_b = torch.stack(
                        [
                            torch.arange(s["i_split"] - s_len, s["i_split"], dtype=torch.long, device=device)
                            for s in batch_specs
                        ],
                        dim=0,
                    )
                    s_masks = _make_inkling_hybrid_masks(s_len, 0, 0, device, ink_dtype)
                    i_seam_b = ink_model.model(
                        input_ids=s_inp_b,
                        attention_mask=s_masks,
                        position_ids=s_pos_b,
                        cache=DynamicCache(config=ink_tc),
                        use_cache=True,
                    )
                    for bi, spec in enumerate(batch_specs):
                        spec["i_seam_cache"] = _slice_batch_cache_item(i_seam_b.cache, bi, bsz)
                    del i_seam_b
                else:
                    for spec in batch_specs:
                        s_len = spec["i_seam"]
                        i_split = spec["i_split"]
                        s_out = ink_model.model(
                            input_ids=torch.tensor([spec["i_p_ids"][-s_len:]], dtype=torch.long, device=device),
                            position_ids=torch.arange(i_split - s_len, i_split, dtype=torch.long, device=device).unsqueeze(0),
                            cache=DynamicCache(config=ink_tc),
                            use_cache=True,
                        )
                        spec["i_seam_cache"] = _move_cache_tensors(s_out.cache, torch.device("cpu"), clone=False)
                        del s_out

                if (b_start + bsz) % 64 == 0 or (b_start + bsz) == len(bank_specs):
                    _log(f"  [Stage-1 Bank B=8] {b_start + bsz}/{len(bank_specs)} items cached ({time.perf_counter() - t_bank:.1f}s)")
    finally:
        for h in i_oh_pre + i_qh_pre:
            h.remove()
    i_o_cap.clear()
    i_q_cap.clear()
    gc.collect()
    torch.cuda.empty_cache()
    _log(f"[Stage-1 Bank Ready] {len(bank_specs)} teacher items on CPU RAM in {time.perf_counter() - t_bank:.1f}s")

    # ------------------------------------------------------------------
    # Stage-1: 500 BF16 Steps -> Save Pre-QAT BF16 -> 300 3-bit STE QAT Steps
    # ------------------------------------------------------------------
    stage1_total = cfg.stage1_total_steps
    opt1 = torch.optim.AdamW(ink_params, lr=cfg.stage1_lr, weight_decay=cfg.weight_decay)
    s1_hist: list[dict[str, float]] = []
    pct_gt_1_hist: list[float] = []
    bf16_ckpt_path = output_dir / "v225_inkling_bf16_kvkey_fp16.pt"
    final_ckpt_path = output_dir / "v225_inkling_kvkey_fp16.pt"
    bf16_audit: dict[str, Any] | None = None
    t_s1 = time.perf_counter()

    bank_perm = rng.permutation(len(bank_specs))
    bank_cursor = 0

    for step in range(1, stage1_total + 1):
        in_qat = step > cfg.stage1_bf16_steps
        cur_lr = _cosine_anneal(step, stage1_total, cfg.stage1_lr, cfg.stage1_min_lr)
        for pg in opt1.param_groups:
            pg["lr"] = cur_lr
        lam_warm = _cosine_anneal(step, stage1_total, cfg.lambda_warm_start, cfg.lambda_warm_end)

        if bank_cursor >= len(bank_perm):
            bank_perm = rng.permutation(len(bank_specs))
            bank_cursor = 0
        item = bank_specs[int(bank_perm[bank_cursor])]
        bank_cursor += 1

        mapping = item["mapping"]
        e_c_ids = item["e_c_ids"]
        i_c_ids = item["i_c_ids"]
        e_split = item["e_split"]
        i_split = item["i_split"]
        e_t_suf = item["e_t_suf"]
        i_t_suf = item["i_t_suf"]
        e_seam = item["e_seam"]
        e_pct_gt1 = item["e_pct_gt1"]
        i_pct_gt1 = item["i_pct_gt1"]

        can_e2b_span = {b: (k.float().to(device), v.float().to(device)) for b, (k, v) in item["can_e2b_span"].items()}
        i_pre_body = {v_idx: (k.float().to(device), v.float().to(device)) for v_idx, (k, v) in item["i_pre_body"].items()}
        i_q_suf = {v_idx: q.float().to(device) for v_idx, q in item["i_q_suf"].items()}
        i_o_ora = {v_idx: o.float().to(device) for v_idx, o in item["i_o_ora"].items()}
        i_w_t = item["i_w_t"].to(device)
        e_pre_body = {li: (k.float().to(device), v.float().to(device)) for li, (k, v) in item["e_pre_body"].items()}
        e_pre_hdr = {li: (k.to(device=device, dtype=e2b_dtype), v.to(device=device, dtype=e2b_dtype)) for li, (k, v) in item["e_pre_hdr"].items()}
        e_q_suf = {li: q.float().to(device) for li, q in item["e_q_suf"].items()}
        e_o_ora = {li: o.float().to(device) for li, o in item["e_o_ora"].items()}
        e_cos_p = item["e_cos_p"].float().to(device)
        e_sin_p = item["e_sin_p"].float().to(device)
        e_w_t = item["e_w_t"].to(device)

        with torch.no_grad():
            i_ora_logits = ink_model.logit_softcap(ink_model.lm_head(item["i_last_hidden"].to(device)).float())
            e_ora_logits = _e2b_logits_from_hidden(e2b_model, item["e_last_hidden"].to(device))

        opt1.zero_grad(set_to_none=True)

        # --- Direction 1: E2B (Frozen) -> Hub -> Inkling (Trainable Read) ---
        can_2toi_sp = {
            b: (
                unit_sphere_3bit_ste(can_e2b_span[b][0]) if in_qat else can_e2b_span[b][0],
                unit_sphere_3bit_ste(can_e2b_span[b][1]) if in_qat else can_e2b_span[b][1],
            )
            for b in range(3)
        }
        can_2toi_tok = {
            b: (
                Utf8SpanLattice.unpool_torch(can_2toi_sp[b][0], mapping.target_token_to_spans, pooling="last_subword"),
                Utf8SpanLattice.unpool_torch(can_2toi_sp[b][1], mapping.target_token_to_spans, pooling="last_subword"),
            )
            for b in range(3)
        }
        ink_hat = inkling_spoke.read_from_canonical(can_2toi_tok)

        i_mount_cache, i_full_past, i_swa_past = _mount_inkling_spliced_cache(
            seam_cache=item["i_seam_cache"],
            transferred_global_kv=ink_hat,
            hdr_global_kv=None,
            total_len=i_split,
            model_dtype=ink_dtype,
            device=device,
            clone_cache=True,
        )
        i_o_cap.clear()
        i_o_cnt.clear()
        i_oh_m = []
        for pl in (5, 11, 17, 23):
            def _mk_om(p_l: int):
                def _hk(_m: Any, _i: Any, out: Any) -> None:
                    c = i_o_cnt.get(p_l, 0)
                    i_o_cnt[p_l] = c + 1
                    vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                    if c < len(vs):
                        i_o_cap[vs[c]] = out
                return _hk
            i_oh_m.append(ink_tm.layers[pl].self_attn.o_proj.register_forward_hook(_mk_om(pl)))
        try:
            i_c_t = torch.tensor([i_c_ids], dtype=torch.long, device=device)
            i_pos = torch.arange(i_full_past, i_full_past + len(i_c_ids), dtype=torch.long, device=device).unsqueeze(0)
            i_masks = _make_inkling_hybrid_masks(len(i_c_ids), i_full_past, i_swa_past, device, ink_dtype)
            i_sp_out = ink_model(
                input_ids=i_c_t,
                attention_mask=i_masks,
                position_ids=i_pos,
                cache=i_mount_cache,
                use_cache=True,
            )
            i_o_mounted = {v: i_o_cap[v][0, :i_t_suf, :].float() for v in INKLING_GLOBAL_VIRTUAL_LAYERS}
        finally:
            for h in i_oh_m:
                h.remove()

        i_lkl = compute_weighted_logit_kl_loss(i_sp_out.logits[0, :i_t_suf, :], i_ora_logits, i_w_t)
        i_w_norm = i_w_t.sum().clamp_min(1.0)
        i_kkl, i_cv, i_kcos, i_wo, i_ocos = (
            torch.zeros((), device=device),
            torch.zeros((), device=device),
            torch.zeros((), device=device),
            torch.zeros((), device=device),
            torch.zeros((), device=device),
        )
        for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS:
            kh, vh = ink_hat[v_idx]
            kr, vr = i_pre_body[v_idx]
            i_kkl = i_kkl + key_routing_kl_loss(
                i_q_suf[v_idx], kh, kr, lambda_warm=lam_warm, token_weights=i_w_t, scale=ink_scales[v_idx]
            )
            i_kcos = i_kcos + _direct_k_cosine_and_norm_loss(kh, kr)
            i_cv = i_cv + cave_value_loss(vh, vr, ink_gram_gpu[v_idx])
            i_wo = i_wo + coupled_attn_output_wo_loss(
                i_q_suf[v_idx], kh, vh, kr, vr, ink_wo_f32[v_idx], lambda_cos=0.25, token_weights=i_w_t, scale=ink_scales[v_idx]
            )
            i_ocos = i_ocos + (((1.0 - F.cosine_similarity(i_o_mounted[v_idx], i_o_ora[v_idx], dim=-1)) * i_w_t).sum() / i_w_norm)
        n_iv = float(len(INKLING_GLOBAL_VIRTUAL_LAYERS))
        loss_2toi = (
            cfg.lambda_logit_kl * i_lkl
            + cfg.lambda_key_kl * (i_kkl / n_iv)
            + (i_cv / n_iv)
            + cfg.lambda_coupled_wo * (i_wo / n_iv)
            + cfg.lambda_o_cos * (i_ocos / n_iv)
            + cfg.lambda_feature_anchor * ((i_kcos / n_iv) + (i_cv / n_iv))
        )
        (0.5 * loss_2toi).backward()
        del i_sp_out, i_mount_cache, i_o_mounted, i_ora_logits

        # --- Direction 2: Inkling (Trainable Write) -> Hub -> E2B (Frozen) ---
        can_ito2_raw = inkling_spoke.write_to_canonical(i_pre_body, quantize_3bit_ste=False)
        can_ito2_sp = {
            b: (
                Utf8SpanLattice.pool_torch(can_ito2_raw[b][0], mapping.target_span_to_tokens, pooling="last_subword"),
                Utf8SpanLattice.pool_torch(can_ito2_raw[b][1], mapping.target_span_to_tokens, pooling="last_subword"),
            )
            for b in range(3)
        }
        # SVD Hub anchor on Inkling canonical write
        hub_anc_s1 = torch.zeros((), device=device)
        for b in range(3):
            zk_i, zv_i = can_ito2_sp[b]
            zk_r, zv_r = can_e2b_span[b]
            dh = zk_i.shape[-2] * zk_i.shape[-1]
            zk_i_f, zk_r_f = zk_i.reshape(-1, dh).float(), zk_r.reshape(-1, dh).float()
            zv_i_f, zv_r_f = zv_i.reshape(-1, dh).float(), zv_r.reshape(-1, dh).float()
            hub_anc_s1 = hub_anc_s1 + (
                (1.0 - F.cosine_similarity(zk_i_f, zk_r_f, dim=-1)).mean()
                + 0.5 * ((zk_i_f - zk_r_f).pow(2).sum() / zk_r_f.pow(2).sum().clamp(min=1e-8))
                + (1.0 - F.cosine_similarity(zv_i_f, zv_r_f, dim=-1)).mean()
                + 0.5 * ((zv_i_f - zv_r_f).pow(2).sum() / zv_r_f.pow(2).sum().clamp(min=1e-8))
            )
        hub_anc_s1 = hub_anc_s1 / 3.0

        can_ito2_wire = {
            b: (
                unit_sphere_3bit_ste(can_ito2_sp[b][0]) if in_qat else can_ito2_sp[b][0],
                unit_sphere_3bit_ste(can_ito2_sp[b][1]) if in_qat else can_ito2_sp[b][1],
            )
            for b in range(3)
        }
        can_ito2_e2b = {
            b: (
                Utf8SpanLattice.unpool_torch(can_ito2_wire[b][0], mapping.donor_token_to_spans, pooling="last_subword"),
                Utf8SpanLattice.unpool_torch(can_ito2_wire[b][1], mapping.donor_token_to_spans, pooling="last_subword"),
            )
            for b in range(3)
        }
        e2b_hat = e2b_spoke.read_from_canonical(can_ito2_e2b)

        e_seam_gpu = _move_cache_tensors(item["e_seam_cache"], device, clone=True)
        phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        gset_e2b = set(E2B_GLOBAL_LAYERS)
        for li in e2b_adapter.plan.physical_layer_indices:
            if li in gset_e2b:
                kh, vh = e2b_hat[li]
                kp = apply_rotary_pos_emb_torch(kh, e_cos_p, e_sin_p, sign=+1.0)
                kh_h, vh_h = e_pre_hdr[li]
                phys_kv[li] = (
                    torch.cat([kh_h, kp.permute(1, 0, 2).unsqueeze(0).to(e2b_dtype)], dim=2),
                    torch.cat([vh_h, vh.permute(1, 0, 2).unsqueeze(0).to(e2b_dtype)], dim=2),
                )
            else:
                sl = e_seam_gpu.layers[li]
                phys_kv[li] = (sl.keys.detach(), sl.values.detach())
        e_mount_cache, _ = e2b_adapter.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=e2b_tc)
        e_o_cap.clear()
        e_oh_m = [e2b_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: e_o_cap.__setitem__(l_i, o)) for li in E2B_GLOBAL_LAYERS]
        try:
            e_c_t = torch.tensor([e_c_ids], dtype=torch.long, device=device)
            e_pos = torch.arange(e_split, e_split + len(e_c_ids), dtype=torch.long, device=device).unsqueeze(0)
            e_cpos = torch.arange(e_split, e_split + len(e_c_ids), dtype=torch.long, device=device)
            e_amask = _make_e2b_hybrid_mask_for_eval(len(e_c_ids), e_split, e_seam, device)
            e_sp_out = e2b_model(
                input_ids=e_c_t,
                attention_mask=e_amask,
                position_ids=e_pos,
                cache_position=e_cpos,
                past_key_values=e_mount_cache,
                use_cache=True,
            )
            e_o_mounted = {li: e_o_cap[li][0, :e_t_suf, :].float() for li in E2B_GLOBAL_LAYERS}
        finally:
            for h in e_oh_m:
                h.remove()

        e_lkl = compute_weighted_logit_kl_loss(e_sp_out.logits[0, :e_t_suf, :], e_ora_logits, e_w_t)
        e_w_norm = e_w_t.sum().clamp_min(1.0)
        e_kkl, e_cv, e_kcos, e_wo, e_ocos = (
            torch.zeros((), device=device),
            torch.zeros((), device=device),
            torch.zeros((), device=device),
            torch.zeros((), device=device),
            torch.zeros((), device=device),
        )
        for li in E2B_GLOBAL_LAYERS:
            kh, vh = e2b_hat[li]
            kr, vr = e_pre_body[li]
            e_kkl = e_kkl + key_routing_kl_loss(
                e_q_suf[li], kh, kr, lambda_warm=lam_warm, cos_p=e_cos_p, sin_p=e_sin_p, token_weights=e_w_t, scale=e2b_scales[li]
            )
            e_kcos = e_kcos + _direct_k_cosine_and_norm_loss(kh, kr)
            e_cv = e_cv + cave_value_loss(vh, vr, e2b_gram_gpu[li])
            e_wo = e_wo + coupled_attn_output_wo_loss(
                e_q_suf[li], kh, vh, kr, vr, e2b_wo_f32[li], lambda_cos=0.25, cos_p=e_cos_p, sin_p=e_sin_p, token_weights=e_w_t, scale=e2b_scales[li]
            )
            e_ocos = e_ocos + (((1.0 - F.cosine_similarity(e_o_mounted[li], e_o_ora[li], dim=-1)) * e_w_t).sum() / e_w_norm)
        n_ev = float(len(E2B_GLOBAL_LAYERS))
        loss_ito2 = (
            cfg.lambda_logit_kl * e_lkl
            + cfg.lambda_key_kl * (e_kkl / n_ev)
            + (e_cv / n_ev)
            + cfg.lambda_coupled_wo * (e_wo / n_ev)
            + cfg.lambda_o_cos * (e_ocos / n_ev)
            + cfg.lambda_feature_anchor * ((e_kcos / n_ev) + (e_cv / n_ev) + hub_anc_s1)
        )
        (0.5 * loss_ito2).backward()
        del e_sp_out, e_mount_cache, e_seam_gpu, e_o_mounted, phys_kv, e_ora_logits

        torch.nn.utils.clip_grad_norm_(ink_params, max_norm=1.0)
        opt1.step()

        step_l = 0.5 * (float(loss_2toi.item()) + float(loss_ito2.item()))
        step_lkl = 0.5 * (float(i_lkl.item()) + float(e_lkl.item()))
        step_kkl = 0.5 * (float(i_kkl.item()) / n_iv + float(e_kkl.item()) / n_ev)
        step_cv = 0.5 * (float(i_cv.item()) / n_iv + float(e_cv.item()) / n_ev)
        pct_gt_1_hist.append(0.5 * (i_pct_gt1 + e_pct_gt1))
        s1_hist.append({"loss": step_l, "logit_kl": step_lkl, "key_kl": step_kkl, "cave_v": step_cv})

        if step == 1 or step % 25 == 0 or step == cfg.stage1_bf16_steps or step == stage1_total:
            tag = "3bit-QAT" if in_qat else "BF16"
            _log(
                f"[Stage-1] step {step:3d}/{stage1_total} ({tag}) lr={cur_lr:.2e} "
                f"loss={step_l:.4f} logit_kl={step_lkl:.4f} key_kl={step_kkl:.4f} "
                f"cave_v={step_cv:.4f} w_t>1={pct_gt_1_hist[-1]:.1f}% ({time.perf_counter() - t_s1:.1f}s)"
            )

        if step == cfg.stage1_bf16_steps:
            bake_cayley_for_export(inkling_spoke)
            bf16_payload = inkling_spoke.export_fp16_state_dict()
            torch.save(bf16_payload, bf16_ckpt_path)
            bf16_audit = dict(bf16_payload["budget_audit"])
            assert bf16_audit["within_budget"] and bf16_audit["active_parametrizations"] == 0
            _log(f"[Pre-QAT Checkpoint Saved] {bf16_ckpt_path} ({bf16_audit['fp16_mb']} MB)")

    del bank_specs
    gc.collect()
    torch.cuda.empty_cache()

    bake_cayley_for_export(inkling_spoke)
    final_payload = inkling_spoke.export_fp16_state_dict()
    torch.save(final_payload, final_ckpt_path)
    final_audit = dict(final_payload["budget_audit"])
    assert final_audit["within_budget"] and final_audit["active_parametrizations"] == 0
    _log(f"[Final QAT Checkpoint Saved] {final_ckpt_path} ({final_audit['fp16_mb']} MB)")

    stage1_final_eval = evaluate_v225_stage0(
        e2b_spoke=e2b_spoke,
        inkling_spoke=inkling_spoke,
        val_pairs=val_pairs,
        e2b_gram_gpu=e2b_gram_gpu,
        ink_gram_gpu=ink_gram_gpu,
        device=device,
        quantize_3bit_ste=True,
    )
    _log(f"[Stage-1 FINAL 3-bit EVAL] {json.dumps(stage1_final_eval)}")

    del opt1
    gc.collect()
    torch.cuda.empty_cache()

    train_summary = {
        "schema": "kvhawk.v225_inkling_svd_hub/train_v1",
        "gpu_name": gpu_name,
        "frozen_hub": hub_meta,
        "frozen_e2b_audit": e2b_audit,
        "inkling_bf16_audit": bf16_audit,
        "inkling_final_audit": final_audit,
        "corpus": {
            "num_source_files": corpus["num_source_files"],
            "num_chunks": corpus["num_chunks"],
            "total_tokens": corpus["total_tokens"],
            "disjointness_verified": corpus["disjointness_verified"],
        },
        "step0_eval": step0_eval,
        "stage0_eval": stage0_eval,
        "stage1_final_3bit_eval": stage1_final_eval,
        "stage0_loss_start": round(s0_hist[0]["loss"], 4),
        "stage0_loss_end": round(s0_hist[-1]["loss"], 4),
        "stage1_loss_start": round(s1_hist[0]["loss"], 4),
        "stage1_loss_end": round(s1_hist[-1]["loss"], 4),
        "stage1_mean_wt_pct_gt_1": round(float(np.mean(pct_gt_1_hist)), 2),
        "train_elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (output_dir / "v225_inkling_svd_train_summary.json").write_text(
        json.dumps(train_summary, indent=2), encoding="utf-8"
    )

    eval_report = run_strict_crossfamily_eval(
        e2b_model=e2b_model,
        e2b_tok=e2b_tok,
        e2b_adapter=e2b_adapter,
        e2b_spoke=e2b_spoke,
        ink_model=ink_model,
        ink_tok=ink_tok,
        inkling_spoke=inkling_spoke,
        seam_tokens=cfg.seam_tokens,
        output_json=output_dir / "v225_inkling_svd_strict_report.json",
        output_md=output_dir / "V225_INKLING_SVD_STRICT_REPORT.md",
        output_jsonl=output_dir / "v225_inkling_svd_strict_examples.jsonl",
        device=device,
    )
    _log(f"All v2.2.5 SVD-Hub train + strict eval finished in {time.perf_counter() - t_start:.1f}s | status={eval_report['status']}")
    return {"train": train_summary, "eval": eval_report}


def run_eval_only(
    *,
    frozen_hub_path: Path,
    frozen_e2b_path: Path,
    inkling_ckpt_path: Path,
    inkling_bf16_ckpt_path: Path | None = None,
    output_dir: Path,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
) -> dict[str, Any]:
    """Run strictly zero-shot `v2.2.8-eval-rev4` evaluation from saved Inkling `.kvkey` checkpoints."""
    import torch
    from benchmarks.v229.train_v229_trickshot import load_gemma4_bf16_cpu_ple

    t_start = time.perf_counter()
    verify_locked_strict_eval_sha()
    if not torch.cuda.is_available():
        raise RuntimeError("Live v2.2.5 strict evaluation requires CUDA.")
    if not inkling_ckpt_path.exists():
        raise FileNotFoundError(f"Missing Inkling spoke checkpoint: {inkling_ckpt_path}")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    _log(f"Starting v2.2.5-mount-fix Strict Eval-Only on {gpu_name} using {inkling_ckpt_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    e2b_model, e2b_tok, e2b_adapter, _ = load_gemma4_bf16_cpu_ple(E2B_MODEL_ID, device)
    ink_model, ink_tok, _, _ = load_inkling_bf16(INKLING_MODEL_ID, device)
    e2b_spoke, _, _ = load_frozen_v234_artifacts(
        frozen_hub_path=frozen_hub_path,
        frozen_e2b_path=frozen_e2b_path,
        device=device,
    )

    def _load_ink_spoke(path: Path) -> Any:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg_s = InvertedTrickshotSpokeConfig.from_dict(ck["config"])
        assert cfg_s.k_causal_conv_kernel == 0, "Inkling spoke must be strictly pointwise"
        sp = InvertedTrickshotKVKeySpoke(cfg_s)
        sp.load_fp16_state_dict(ck)
        sp.to(device).eval()
        for p in sp.parameters():
            p.requires_grad_(False)
        audit = sp.audit_budget(INKLING_MAX_BYTES)
        assert audit["within_budget"] and audit["active_parametrizations"] == 0
        _log(f"Loaded Inkling spoke {path.name} ({audit['fp16_mb']} MB, k_frac={audit['k_fraction']}, active_param=0)")
        return sp

    inkling_spoke = _load_ink_spoke(inkling_ckpt_path)
    inkling_bf16_spoke = (
        _load_ink_spoke(inkling_bf16_ckpt_path)
        if (inkling_bf16_ckpt_path is not None and inkling_bf16_ckpt_path.exists())
        else None
    )

    eval_report = run_strict_crossfamily_eval(
        e2b_model=e2b_model,
        e2b_tok=e2b_tok,
        e2b_adapter=e2b_adapter,
        e2b_spoke=e2b_spoke,
        ink_model=ink_model,
        ink_tok=ink_tok,
        inkling_spoke=inkling_spoke,
        inkling_bf16_spoke=inkling_bf16_spoke,
        seam_tokens=seam_tokens,
        output_json=output_dir / "v225_inkling_svd_strict_report.json",
        output_md=output_dir / "V225_INKLING_SVD_STRICT_REPORT.md",
        output_jsonl=output_dir / "v225_inkling_svd_strict_examples.jsonl",
        output_attn_mass_json=output_dir / "v225_mount_fix_attn_mass.json",
        device=device,
    )
    _log(f"All v2.2.5-mount-fix strict eval finished in {time.perf_counter() - t_start:.1f}s | status={eval_report['status']}")
    return eval_report


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.2.5 Inkling-2-Mini <-> Frozen v2.3.4 SVD Hub")
    ap.add_argument("--synthetic-dry-run", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--frozen-hub", type=Path, default=Path.home() / "kaggle-data" / "v234_stage1_ckpt" / "v234_stage1_frozen_hub.pt")
    ap.add_argument("--frozen-e2b", type=Path, default=Path.home() / "kaggle-data" / "v234_stage1_ckpt" / "v234_stage1_e2b_kvkey_fp16.pt")
    ap.add_argument("--inkling-ckpt", type=Path, default=Path.home() / "kaggle-data" / "v225_inkling_svd_ckpt" / "v225_inkling_kvkey_fp16.pt")
    ap.add_argument("--inkling-bf16-ckpt", type=Path, default=Path.home() / "kaggle-data" / "v225_inkling_svd_ckpt" / "v225_inkling_bf16_kvkey_fp16.pt")
    ap.add_argument("--output-dir", type=Path, default=Path("results/v225_inkling_svd_hub"))
    ap.add_argument("--stage0-steps", type=int, default=1500)
    ap.add_argument("--stage1-bf16-steps", type=int, default=500)
    ap.add_argument("--stage1-qat-steps", type=int, default=300)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    if args.synthetic_dry_run:
        run_synthetic_dry_run(output_json=args.output_json)
        return

    if args.eval_only:
        run_eval_only(
            frozen_hub_path=args.frozen_hub,
            frozen_e2b_path=args.frozen_e2b,
            inkling_ckpt_path=args.inkling_ckpt,
            inkling_bf16_ckpt_path=args.inkling_bf16_ckpt,
            output_dir=args.output_dir,
        )
        return

    cfg = V225SvdHubTrainConfig(
        stage0_steps=args.stage0_steps,
        stage1_bf16_steps=args.stage1_bf16_steps,
        stage1_qat_steps=args.stage1_qat_steps,
    )
    run_live_training_and_eval(
        frozen_hub_path=args.frozen_hub,
        frozen_e2b_path=args.frozen_e2b,
        output_dir=args.output_dir,
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
