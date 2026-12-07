#!/usr/bin/env python3
"""KVHawk v2.2.1 "Plato's Light" (.kvlight v1.0) Stage 1a-v2 — Nonlinear Residual MLP `.kvkey` Spokes
Trained via End-to-End L_KL-splice on Live Pure BF16 `google/gemma-4-E2B-it` <-> `google/gemma-4-E4B-it`.

Upgrades Stage 1a (`d651764`) closed-form linear Procrustes/Ridge spokes to 2-layer nonlinear
Residual MLP `.kvkey` spokes (`< 15.0 MB` FP16 per model) trained via:
  - Stage 0: Fast MLP-only nonlinear Pre-RoPE K/V MSE + Cosine pre-alignment (~4s on GPU).
  - Stage 1: End-to-end answer-weighted L_KL-splice (10x weight on retrieved answer tokens +
             cosine anchor) on 256 strictly disjoint retrieval-dense calibration sequences.
  - Stage 2: Straight-through 3-bit unit-sphere + log-gain STE quantization-aware training (QAT)
             so a single `< 15 MB` FP16 `.kvkey` works at peak fidelity for BOTH BF16 & 3-bit.

Usage:
  # Local CPU dry-run (0.00 CU):
  python3 benchmarks/v221/train_eval_kvlight_mlp_spoke.py --synthetic-dry-run

  # Live Colab GPU Pure BF16 run:
  python3 benchmarks/v221/train_eval_kvlight_mlp_spoke.py \
      --output-json results/v221_kvlight_mlp_spoke_report.json \
      --output-md results/V221_KVLIGHT_MLP_SPOKE_REPORT.md \
      --checkpoint-path /tmp/v221_kvkey_mlp_spokes_fp16.pt
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", Path("/tmp/kvhawk_src"), _REPO_ROOT, Path("/tmp/kvhawk_repo")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

# Verify ZERO_TORCH_OK on `kvhawk.light` BEFORE importing lazy-torch `mlp_spoke`
_TORCH_PRELOADED = "torch" in sys.modules
from kvhawk.insoftmax_mmu import Gemma4KVSharingSpliceAdapter
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
    compute_logit_kl,
    pack_unit_sphere_3bit,
    unpack_unit_sphere_3bit,
)
from kvhawk.light.fit_spoke import MAX_KVKEY_BYTES

_ZERO_TORCH_AFTER_LIGHT_IMPORT = "torch" not in sys.modules

# Reuse exact Stage 1a held-out N=50 eval suite and Gemma-4 splice helpers
from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
    _CAL_CODE_DOMAINS,
    _CAL_DOC_PARAGRAPHS,
    _CAL_QA_FACTS,
    _apply_proportional_rope_np,
    _build_hybrid_global_seam_cache,
    _cosine_fidelity,
    _eval_prompt_with_cache,
    _extract_global_prerope_kv,
    _format_gemma4_prefix_and_query,
    _get_text_model,
    _load_gemma4_bf16,
    _make_hybrid_attention_mask,
    _select_e4b_layer_pairing,
    _summarize_arm,
    build_heldout_eval_suite,
)
from kvhawk.light.mlp_spoke import (
    ResidualMLPKVKeySpoke,
    ResidualMLPSpokeConfig,
    unit_sphere_3bit_ste,
)

# Stage 1a linear baselines (`d651764`) for head-to-head comparison table
STAGE1A_LINEAR_BASELINES = {
    "e4b_to_e2b_bf16_acc_pct": 0.0,
    "e4b_to_e2b_3bit_acc_pct": 0.0,
    "e2b_to_e4b_bf16_acc_pct": 8.0,
    "e2b_to_e4b_3bit_acc_pct": 8.0,
    "e2b_hybrid_oracle_acc_pct": 100.0,
}


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Strictly Disjoint Retrieval-Dense Calibration Corpus (256 Seqs)
# ---------------------------------------------------------------------------

_TRAIN_SEAM_FILLER = (
    "\n\n[LOG BOUNDARY] Routine telemetry scrubbing and parity verification completed across all "
    "buffer segments without exception. Downstream consumers should disregard transient diagnostic "
    "counters and resolve only the registered record fields declared in the upper block."
)

_TRAIN_KEY_PREFIXES = [
    "ANCHOR", "BEACON", "COMPASS", "DRIFT", "ENGINE", "FERRY", "GASKET", "HARBOR",
    "INDEX", "JOURNAL", "KERNEL", "LATCH", "MAGNET", "NOZZLE", "ORBIT", "PISTON",
    "QUARTZ", "RUDDER", "SENSOR", "TURBINE", "VALVE", "WINCH", "YOKE", "ZENITH",
]
_TRAIN_KEY_SUFFIXES = ["TOKEN", "PARAM", "SLOT", "MARKER", "SERIAL", "METRIC", "BADGE", "OFFSET"]
_TRAIN_CODE_WORDS = [
    "MINT", "RUST", "PINE", "ZINC", "LIME", "CLAY", "MOSS", "DUSK",
    "SAND", "PLUM", "FERN", "SAGE", "JADE", "CORK", "TEAL", "COAL",
]
_TRAIN_UNITS = ["kHz", "GHz", "ms", "MB", "kW", "rpm"]

_TRAIN_PROJECTS = [
    "Initiative Acorn", "Initiative Birch", "Initiative Cedar", "Initiative Delta",
    "Initiative Ember", "Initiative Fjord", "Initiative Grove", "Initiative Haven",
    "Initiative Ivory", "Initiative Jasper", "Initiative Kelp", "Initiative Lotus",
    "Initiative Mesa", "Initiative Nimbus", "Initiative Olive", "Initiative Pebble",
    "Initiative Quartz", "Initiative Ridge", "Initiative Spire", "Initiative Timber",
    "Initiative Umber", "Initiative Vale", "Initiative Willow", "Initiative Yew",
]
_TRAIN_HANDLERS = [
    "Alex Rivera", "Mina Park", "Owen Brooks", "Leila Haddad",
    "Jonas Weber", "Sora Tanaka", "Nora Lind", "Devon Patel",
    "Clara Silva", "Hector Ruiz", "Anya Volkov", "Samir Nassar",
    "Freya Holm", "Kieran Doyle", "Tessa Meyer", "Yusuf Demir",
]
_TRAIN_BASES = [
    "Sector Antwerp", "Sector Bilbao", "Sector Catania", "Sector Dundee",
    "Sector Erfurt", "Sector Faro", "Sector Genoa", "Sector Hull",
    "Sector Izmir", "Sector Jerez", "Sector Kiel", "Sector Linz",
    "Sector Malmo", "Sector Nantes", "Sector Oulu", "Sector Parma",
]


def build_retrieval_calibration_corpus(n_sequences: int = 256, seed: int = 2026221) -> list[dict[str, str]]:
    """Build `n_sequences` strictly disjoint retrieval-dense calibration items.

    Every sequence places its facts strictly BEFORE `_TRAIN_SEAM_FILLER` (~50 tokens) so the
    48-token Local-Seam SWA warm-up contains ZERO answer tokens and 100% of retrieval pressure
    flows through Global `.kvlight` layers.
    """
    rng = np.random.default_rng(seed)
    items: list[dict[str, str]] = []

    for i in range(n_sequences):
        bucket = i % 3
        p_doc = _CAL_DOC_PARAGRAPHS[i % len(_CAL_DOC_PARAGRAPHS)].format(idx=20000 + i)
        if bucket == 0:
            # 1-hop arbitrary alphanumeric/numeric key-value copy
            k1 = _TRAIN_KEY_PREFIXES[i % len(_TRAIN_KEY_PREFIXES)]
            k2 = _TRAIN_KEY_SUFFIXES[(i // len(_TRAIN_KEY_PREFIXES)) % len(_TRAIN_KEY_SUFFIXES)]
            field_name = f"{k1}_{k2}_{i % 9 + 1}"
            kind = i % 3
            if kind == 0:
                c1 = chr(ord("A") + int(rng.integers(0, 26)))
                c2 = chr(ord("A") + int(rng.integers(0, 26)))
                num = int(rng.integers(625, 989))
                w = _TRAIN_CODE_WORDS[int(rng.integers(0, len(_TRAIN_CODE_WORDS)))]
                ans = f"{c1}{c2}-{num}-{w}"
            elif kind == 1:
                ans = str(int(rng.integers(5100, 7299)))
            else:
                num = int(rng.integers(105, 395))
                unit = _TRAIN_UNITS[int(rng.integers(0, len(_TRAIN_UNITS)))]
                ans = f"{num}{unit}"
            prefix = (
                f"Telemetry Sheet T-{i + 1:03d}:\n"
                f"{p_doc}\n\n"
                f"REGISTERED FIELD: {field_name} => {ans}\n"
                f"{_TRAIN_SEAM_FILLER}"
            )
            query = (
                f"\n\nLookup: From Telemetry Sheet T-{i + 1:03d}, state the exact registered value "
                f"for {field_name}. Output ONLY the value.\nValue:"
            )
            items.append({"prefix_text": prefix, "query_text": query, "answer_text": ans})
        elif bucket == 1:
            # 2-hop relational bridge QA
            proj = f"{_TRAIN_PROJECTS[i % len(_TRAIN_PROJECTS)]}-{i % 7 + 1}"
            handler = _TRAIN_HANDLERS[(i * 3 + 1) % len(_TRAIN_HANDLERS)]
            base = _TRAIN_BASES[(i * 5 + 2) % len(_TRAIN_BASES)]
            p_doc2 = _CAL_DOC_PARAGRAPHS[(i + 2) % len(_CAL_DOC_PARAGRAPHS)].format(idx=30000 + i)
            prefix = (
                f"Operations Roster R-{i + 1:03d}:\n"
                f"ROSTER ENTRY A: {proj} is coordinated by {handler}.\n\n"
                f"{p_doc}\n\n"
                f"ROSTER ENTRY B: {handler} is deployed at {base}.\n\n"
                f"{p_doc2}"
                f"{_TRAIN_SEAM_FILLER}"
            )
            query = (
                f"\n\nLookup: According to Operations Roster R-{i + 1:03d}, at which sector is the "
                f"coordinator of {proj} deployed? Output ONLY the sector name.\nValue:"
            )
            items.append({"prefix_text": prefix, "query_text": query, "answer_text": base})
        else:
            # Bucket 2: Industrial Almanac / Code constant retrieval
            if i % 2 == 0:
                org, prod, city, yr = _CAL_QA_FACTS[i % len(_CAL_QA_FACTS)]
                org2, prod2, city2, yr2 = _CAL_QA_FACTS[(i * 5 + 3) % len(_CAL_QA_FACTS)]
                prefix = (
                    f"Industrial Almanac Entry #{10000 + i + 1}:\n"
                    f"{org} was incorporated in {yr} in the port city of {city} to fabricate {prod}. "
                    f"Engineers compared {org} against {org2} in {city2} ({yr2}).\n\n"
                    f"{p_doc}"
                    f"{_TRAIN_SEAM_FILLER}"
                )
                query = (
                    f"\n\nLookup: Which port city is home to the manufacturer of {prod} founded in {yr}? "
                    f"Output ONLY the city name.\nValue:"
                )
                items.append({"prefix_text": prefix, "query_text": query, "answer_text": city})
            else:
                mod, fn, p1, p2 = _CAL_CODE_DOMAINS[i % len(_CAL_CODE_DOMAINS)]
                v1 = int(rng.integers(10000, 49999))
                v2 = int(rng.integers(50000, 79999))
                prefix = (
                    f"# module: {mod}_{i:03d}.py\n"
                    f"DEFAULT_{p1.upper()} = {v1}\n"
                    f"MAX_{p2.upper()} = {v2}\n"
                    f"def {fn}_{i}(x): return (x + DEFAULT_{p1.upper()}) % MAX_{p2.upper()}\n\n"
                    f"{p_doc}"
                    f"{_TRAIN_SEAM_FILLER}"
                )
                query = (
                    f"\n\nLookup: In module {mod}_{i:03d}.py, what integer is assigned to "
                    f"DEFAULT_{p1.upper()}? Output ONLY the integer.\nValue:"
                )
                items.append({"prefix_text": prefix, "query_text": query, "answer_text": str(v1)})
    return items


def _collect_open_vocab_stdlib_texts(n_chunks: int = 256, chunk_chars: int = 700) -> list[str]:
    """Harvest diverse real Python stdlib + docstrings on disk (zero network, 10k+ unique tokens)."""
    import sysconfig

    stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
    chunks: list[str] = []
    for p in sorted(stdlib_dir.glob("*.py")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) < chunk_chars:
            continue
        for off in range(0, min(len(txt) - chunk_chars, chunk_chars * 4), chunk_chars):
            chunks.append(txt[off : off + chunk_chars])
            if len(chunks) >= n_chunks:
                return chunks
    return chunks


def _format_retrieval_cal_ids(
    tokenizer: Any,
    item: dict[str, str],
) -> tuple[list[int], list[int], list[int]]:
    """Format retrieval calibration item into `(prefix_ids, query_ids, answer_ids)` in Gemma-4 chat template."""
    p_ids, q_ids = _format_gemma4_prefix_and_query(tokenizer, item["prefix_text"], item["query_text"])
    a_ids = tokenizer.encode(item["answer_text"], add_special_tokens=False)
    if not a_ids:
        a_ids = tokenizer.encode(" " + item["answer_text"], add_special_tokens=False)
    return p_ids, q_ids, a_ids


# ---------------------------------------------------------------------------
# 2. Differentiable TargetRoPE & Evaluation Transfer Helper
# ---------------------------------------------------------------------------


def _apply_proportional_rope_torch(k: Any, cos: Any, sin: Any, sign: float) -> Any:
    """Differentiable forward/inverse proportional RoPE matching HF `rotate_half` `(cos, sin)`."""
    import torch

    half = k.shape[-1] // 2
    x1 = k[..., :half]
    x2 = k[..., half:]
    c = cos[:, None, :half].to(dtype=k.dtype)
    s = (sin[:, None, :half] * float(sign)).to(dtype=k.dtype)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.cat([y1, y2], dim=-1)


def _transfer_prerope_mlp_eval(
    donor_prerope_np: dict[int, tuple[np.ndarray, np.ndarray]],
    donor_spoke: Any,
    target_spoke: Any,
    *,
    quantize_3bit: bool,
    device: Any,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float, int]:
    """Inference-time transfer `donor -> .kvlight v1.0 (BF16 or real packed 3-bit) -> target`."""
    import torch

    t0 = time.perf_counter()
    donor_t = {
        li: (
            torch.from_numpy(kv[0].astype(np.float32)).to(device),
            torch.from_numpy(kv[1].astype(np.float32)).to(device),
        )
        for li, kv in donor_prerope_np.items()
    }
    with torch.inference_mode():
        can_bands = donor_spoke.write_to_canonical(donor_t, quantize_3bit_ste=False)
        n_bands = len(can_bands)
        can_k_4d = np.stack([can_bands[b][0].float().cpu().numpy() for b in range(n_bands)], axis=0)
        can_v_4d = np.stack([can_bands[b][1].float().cpu().numpy() for b in range(n_bands)], axis=0)

        if quantize_3bit:
            hdr = KVLightHeader(
                global_band_indices=tuple(range(n_bands)),
                num_slots=int(can_k_4d.shape[1]),
                local_seam_tokens=DEFAULT_LOCAL_SEAM_TOKENS,
                pooling_mode="token_lock_1to1",
                donor_model_id=donor_spoke.config.model_id,
                donor_tokenizer_id="gemma4",
            )
            payload = KVLightPayload.pack_from_float(can_k_4d, can_v_4d, hdr)
            raw_bytes = payload.to_bytes()
            payload_bytes = len(raw_bytes)
            restored = KVLightPayload.from_bytes(raw_bytes)
            can_k_4d, can_v_4d = restored.unpack_to_float()
        else:
            payload_bytes = int(can_k_4d.astype(np.float16).nbytes + can_v_4d.astype(np.float16).nbytes)

        can_in = {
            b: (
                torch.from_numpy(can_k_4d[b].astype(np.float32)).to(device),
                torch.from_numpy(can_v_4d[b].astype(np.float32)).to(device),
            )
            for b in range(n_bands)
        }
        tgt_out = target_spoke.read_from_canonical(can_in)
        out_np = {
            li: (kv[0].float().cpu().numpy(), kv[1].float().cpu().numpy())
            for li, kv in tgt_out.items()
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out_np, elapsed_ms, payload_bytes


# ---------------------------------------------------------------------------
# 3. Stage 0 Pre-Alignment + Stage 1/2 End-to-End Answer-Weighted L_KL-splice
# ---------------------------------------------------------------------------


def _harvest_seam_swa_states(
    model: Any,
    adapter: Gemma4KVSharingSpliceAdapter,
    global_layers: tuple[int, ...],
    prefix_ids_list: list[list[int]],
    seam_tokens: int,
    device: Any,
) -> list[tuple[int, dict[int, tuple[np.ndarray, np.ndarray]]]]:
    """Pre-harvest frozen target SWA local-seam KV states for all 256 training prefixes."""
    import torch
    from transformers.cache_utils import DynamicCache

    tm = _get_text_model(model)
    tc = tm.config
    swa_layers = [li for li in adapter.plan.physical_layer_indices if li not in set(global_layers)]
    out_list: list[tuple[int, dict[int, tuple[np.ndarray, np.ndarray]]]] = []

    for p_ids in prefix_ids_list:
        total_len = len(p_ids)
        seam = min(int(seam_tokens), total_len)
        seam_start = total_len - seam
        seam_ids = torch.tensor([p_ids[seam_start:]], dtype=torch.long, device=device)
        seam_pos = torch.arange(seam_start, total_len, dtype=torch.long, device=device).unsqueeze(0)
        seam_cache = DynamicCache(config=tc)
        with torch.inference_mode():
            out_seam = model(
                input_ids=seam_ids,
                position_ids=seam_pos,
                past_key_values=seam_cache,
                use_cache=True,
            )
            swa_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for li in swa_layers:
                sl = out_seam.past_key_values.layers[li]
                swa_map[li] = (
                    sl.keys.detach().half().cpu().numpy(),
                    sl.values.detach().half().cpu().numpy(),
                )
        out_list.append((seam, swa_map))
        del out_seam, seam_cache
    return out_list


def prealign_spokes_stage0(
    *,
    direction_name: str,
    donor_spoke: Any,
    target_spoke: Any,
    target_global_layers: tuple[int, ...],
    donor_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    donor_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    target_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    steps: int = 250,
    batch_tokens: int = 2048,
    lr: float = 2e-3,
    device: Any,
    seed: int = 20260,
) -> dict[str, float]:
    """Stage 0: Fast MLP-only nonlinear Pre-RoPE K/V MSE + Cosine pre-alignment (~6s on GPU)."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    donor_spoke.to(device).train()
    target_spoke.to(device).train()

    # Concatenate all calibration tokens on GPU (only ~120-250 MB in FP16)
    d_k_all = {
        li: torch.from_numpy(np.concatenate([x[li][0] for x in donor_cal_prerope], axis=0)).to(device)
        for li in donor_spoke.config.band_to_write_layer.values()
    }
    d_v_all = {
        li: torch.from_numpy(np.concatenate([x[li][1] for x in donor_cal_prerope], axis=0)).to(device)
        for li in donor_spoke.config.band_to_write_layer.values()
    }
    t_k_all = {
        li: torch.from_numpy(np.concatenate([x[li][0] for x in target_cal_prerope], axis=0)).to(device)
        for li in target_global_layers
    }
    t_v_all = {
        li: torch.from_numpy(np.concatenate([x[li][1] for x in target_cal_prerope], axis=0)).to(device)
        for li in target_global_layers
    }
    n_tok = int(next(iter(d_k_all.values())).shape[0])

    params = donor_spoke.write_parameters() + target_spoke.read_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    gen = torch.Generator(device=device).manual_seed(seed)

    last_cos_k = 0.0
    last_cos_v = 0.0
    for step in range(1, steps + 1):
        prog = (step - 1) / max(steps - 1, 1)
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_tok, (min(batch_tokens, n_tok),), generator=gen, device=device)
        donor_b = {li: (d_k_all[li][idx].float(), d_v_all[li][idx].float()) for li in d_k_all}
        can_b = donor_spoke.write_to_canonical(donor_b, quantize_3bit_ste=(step > int(steps * 0.7)))
        tgt_hat = target_spoke.read_from_canonical(can_b)

        loss = torch.zeros((), device=device, dtype=torch.float32)
        ck_sum = 0.0
        cv_sum = 0.0
        for li in target_global_layers:
            kh, vh = tgt_hat[li]
            kr = t_k_all[li][idx].float()
            vr = t_v_all[li][idx].float()
            b_n = kh.shape[0]
            cos_k = F.cosine_similarity(kh.reshape(b_n, -1), kr.reshape(b_n, -1), dim=-1).mean()
            cos_v = F.cosine_similarity(vh.reshape(b_n, -1), vr.reshape(b_n, -1), dim=-1).mean()
            mse_k = F.mse_loss(kh, kr) / (kr.var() + 1e-5)
            mse_v = F.mse_loss(vh, vr) / (vr.var() + 1e-5)
            loss = loss + (1.0 - cos_k) + (1.0 - cos_v) + 0.5 * (mse_k + mse_v)
            ck_sum += float(cos_k.item())
            cv_sum += float(cos_v.item())
        loss = loss / float(len(target_global_layers))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_cos_k = ck_sum / float(len(target_global_layers))
        last_cos_v = cv_sum / float(len(target_global_layers))

    # Measure held-out generalization cosine right after Stage 0 (before KL fine-tuning!)
    ho_cos_k = 0.0
    ho_cos_v = 0.0
    if donor_eval_prerope and target_eval_prerope:
        donor_spoke.eval()
        target_spoke.eval()
        ck_ho: list[float] = []
        cv_ho: list[float] = []
        with torch.inference_mode():
            for pi in range(min(10, len(donor_eval_prerope))):
                dt = {
                    li: (
                        torch.from_numpy(donor_eval_prerope[pi][li][0].astype(np.float32)).to(device),
                        torch.from_numpy(donor_eval_prerope[pi][li][1].astype(np.float32)).to(device),
                    )
                    for li in d_k_all
                }
                rec = target_spoke.read_from_canonical(donor_spoke.write_to_canonical(dt, quantize_3bit_ste=False))
                for li in target_global_layers:
                    ck_ho.append(_cosine_fidelity(rec[li][0].cpu().numpy(), target_eval_prerope[pi][li][0]))
                    cv_ho.append(_cosine_fidelity(rec[li][1].cpu().numpy(), target_eval_prerope[pi][li][1]))
        ho_cos_k = float(np.mean(ck_ho))
        ho_cos_v = float(np.mean(cv_ho))

    elapsed = time.perf_counter() - t0
    _log(
        f"[{direction_name}] Stage 0 Pre-Align ({steps} steps, {n_tok} toks, {elapsed:.1f}s): "
        f"train cosK={last_cos_k:.4f}, cosV={last_cos_v:.4f} | held-out cosK={ho_cos_k:.4f}, cosV={ho_cos_v:.4f}"
    )
    del d_k_all, d_v_all, t_k_all, t_v_all
    torch.cuda.empty_cache()
    return {
        "stage0_steps": steps,
        "stage0_tokens": n_tok,
        "stage0_time_s": round(elapsed, 2),
        "stage0_train_cos_k": round(last_cos_k, 4),
        "stage0_train_cos_v": round(last_cos_v, 4),
        "stage0_heldout_cos_k": round(ho_cos_k, 4),
        "stage0_heldout_cos_v": round(ho_cos_v, 4),
    }


def train_direction_kl_splice(
    *,
    direction_name: str,
    target_model: Any,
    target_adapter: Gemma4KVSharingSpliceAdapter,
    target_global_layers: tuple[int, ...],
    donor_spoke: Any,
    target_spoke: Any,
    cal_prefix_ids: list[list[int]],
    cal_query_ids: list[list[int]],
    cal_answer_ids: list[list[int]],
    donor_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_seam_swa: list[tuple[int, dict[int, tuple[np.ndarray, np.ndarray]]]],
    donor_extra_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    target_extra_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    donor_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    target_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    total_steps: int,
    bf16_steps: int,
    grad_accum: int,
    lr: float,
    answer_kl_weight: float,
    device: Any,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train `(donor_spoke.write, target_spoke.read)` end-to-end via answer-weighted L_KL-splice."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    t0 = time.perf_counter()
    tm = _get_text_model(target_model)
    tc = tm.config
    model_dtype = next(tm.parameters()).dtype
    global_set = set(target_global_layers)

    # Freeze base model 100%
    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    # Stage 0: Fast MLP-only nonlinear Pre-RoPE K/V pre-alignment on retrieval + open-vocab tokens
    stage0_donor = donor_cal_prerope + (donor_extra_prerope or [])
    stage0_target = target_cal_prerope + (target_extra_prerope or [])
    stage0_stats = prealign_spokes_stage0(
        direction_name=direction_name,
        donor_spoke=donor_spoke,
        target_spoke=target_spoke,
        target_global_layers=target_global_layers,
        donor_cal_prerope=stage0_donor,
        target_cal_prerope=stage0_target,
        donor_eval_prerope=donor_eval_prerope,
        target_eval_prerope=target_eval_prerope,
        steps=250,
        lr=2e-3,
        device=device,
        seed=seed,
    )

    donor_spoke.to(device).train()
    target_spoke.to(device).train()

    trainable_params = donor_spoke.write_parameters() + target_spoke.read_parameters()
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)

    max_p_len = max(len(p) for p in cal_prefix_ids)
    with torch.no_grad():
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=model_dtype, device=device)
        full_pos_all = torch.arange(0, max_p_len, dtype=torch.long, device=device).unsqueeze(0)
        cos_all, sin_all = tm.rotary_emb(dummy_h, full_pos_all, "full_attention")
        cos_all = cos_all[0].detach().float()
        sin_all = sin_all[0].detach().float()

    rng = np.random.default_rng(seed)
    n_seqs = len(cal_prefix_ids)
    order: list[int] = []

    def _next_idx() -> int:
        nonlocal order
        if not order:
            order = rng.permutation(n_seqs).tolist()
        return order.pop()

    history: list[dict[str, float]] = []

    for step in range(1, total_steps + 1):
        if step <= 10:
            cur_lr = lr * (step / 10.0)
        else:
            prog = (step - 10) / max(total_steps - 10, 1)
            cur_lr = lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Keep strong cosine anchor (2.0) so gentle KL fine-tuning preserves Pre-RoPE geometry
        lambda_cos = 2.0
        in_qat_phase = step > bf16_steps

        optimizer.zero_grad(set_to_none=True)
        step_ans_kl = 0.0
        step_all_kl = 0.0
        step_cos = 0.0

        for mb in range(grad_accum):
            si = _next_idx()
            p_ids = cal_prefix_ids[si]
            q_ids = cal_query_ids[si]
            a_ids = cal_answer_ids[si]
            # Continuation = query + answer[:-1] so every position predicts next token,
            # with indices [len(q_ids)-1 .. len(q_ids)+len(a_ids)-2] predicting exact answer tokens a_ids!
            c_ids = q_ids + a_ids[:-1] if len(a_ids) > 1 else list(q_ids)
            l_p = len(p_ids)
            l_q = len(q_ids)
            l_c = len(c_ids)
            seam, swa_map = target_seam_swa[si]

            # 1. Native teacher logits on c_ids (frozen, no grad)
            full_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                nat_out = target_model(input_ids=full_t, use_cache=False)
                teacher_probs = F.softmax(nat_out.logits[0, l_p : l_p + l_c, :].float(), dim=-1)
                del nat_out

            # 2. Donor Pre-RoPE -> Write MLP -> (.kvlight BF16 or 3-bit STE) -> Read MLP
            use_3bit = in_qat_phase and (mb != 0)
            donor_t = {
                li: (
                    torch.from_numpy(donor_cal_prerope[si][li][0].astype(np.float32)).to(device),
                    torch.from_numpy(donor_cal_prerope[si][li][1].astype(np.float32)).to(device),
                )
                for li in donor_spoke.config.band_to_write_layer.values()
            }
            can_bands = donor_spoke.write_to_canonical(donor_t, quantize_3bit_ste=use_3bit)
            tgt_hat = target_spoke.read_from_canonical(can_bands)

            # 3. Pre-RoPE K/V cosine anchor loss
            cos_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
            for li in target_global_layers:
                k_hat, v_hat = tgt_hat[li]
                k_ref = torch.from_numpy(target_cal_prerope[si][li][0].astype(np.float32)).to(device)
                v_ref = torch.from_numpy(target_cal_prerope[si][li][1].astype(np.float32)).to(device)
                ck = 1.0 - F.cosine_similarity(k_hat.reshape(l_p, -1), k_ref.reshape(l_p, -1), dim=-1).mean()
                cv = 1.0 - F.cosine_similarity(v_hat.reshape(l_p, -1), v_ref.reshape(l_p, -1), dim=-1).mean()
                cos_loss_acc = cos_loss_acc + 0.5 * (ck + cv)
            cos_loss = cos_loss_acc / float(len(target_global_layers))

            # 4. Apply differentiable TargetRoPE & splice into Hybrid DynamicCache
            phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            cos_p = cos_all[:l_p]
            sin_p = sin_all[:l_p]
            for li in target_adapter.plan.physical_layer_indices:
                if li in global_set:
                    k_hat, v_hat = tgt_hat[li]
                    k_post = _apply_proportional_rope_torch(k_hat, cos_p, sin_p, sign=+1.0)
                    phys_kv[li] = (
                        k_post.permute(1, 0, 2).unsqueeze(0).to(model_dtype),
                        v_hat.permute(1, 0, 2).unsqueeze(0).to(model_dtype),
                    )
                else:
                    phys_kv[li] = (
                        torch.from_numpy(swa_map[li][0]).to(device=device, dtype=model_dtype),
                        torch.from_numpy(swa_map[li][1]).to(device=device, dtype=model_dtype),
                    )
            hybrid_cache, _ = target_adapter.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=tc)

            # 5. Forward frozen target model -> answer-weighted L_KL-splice
            c_t = torch.tensor([c_ids], dtype=torch.long, device=device)
            pos_ids = torch.arange(l_p, l_p + l_c, dtype=torch.long, device=device).unsqueeze(0)
            c_pos = torch.arange(l_p, l_p + l_c, dtype=torch.long, device=device)
            attn_mask = _make_hybrid_attention_mask(l_c, l_p, seam, device)
            spliced_out = target_model(
                input_ids=c_t,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache_position=c_pos,
                past_key_values=hybrid_cache,
                use_cache=True,
            )
            spliced_log_probs = F.log_softmax(spliced_out.logits[0].float(), dim=-1)
            # Per-token KL: shape (l_c,)
            tok_kl = F.kl_div(spliced_log_probs, teacher_probs, reduction="none").sum(dim=-1)
            # Positions [l_q - 1 .. l_c - 1] predict the retrieved answer tokens!
            ans_start = max(0, l_q - 1)
            weights = torch.ones(l_c, device=device, dtype=torch.float32)
            weights[ans_start:] = float(answer_kl_weight)
            kl_loss = (tok_kl * weights).sum() / weights.sum()
            ans_kl_val = float(tok_kl[ans_start:].mean().item())
            all_kl_val = float(tok_kl.mean().item())

            loss = (kl_loss + lambda_cos * cos_loss) / float(grad_accum)
            loss.backward()

            step_ans_kl += ans_kl_val / float(grad_accum)
            step_all_kl += all_kl_val / float(grad_accum)
            step_cos += float(cos_loss.item()) / float(grad_accum)

            del spliced_out, hybrid_cache, phys_kv, teacher_probs, spliced_log_probs, tok_kl

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step == 1 or step % 40 == 0 or step == bf16_steps or step == total_steps:
            phase_tag = "3bit-STE" if in_qat_phase else "BF16"
            _log(
                f"  [{direction_name}] step {step:3d}/{total_steps} ({phase_tag}) | "
                f"ans_KL={step_ans_kl:.4f} | all_KL={step_all_kl:.4f} | cos_loss={step_cos:.4f} | "
                f"lr={cur_lr:.2e} | elapsed={time.perf_counter() - t0:.1f}s"
            )
            history.append(
                {
                    "step": float(step),
                    "ans_kl": round(step_ans_kl, 4),
                    "all_kl": round(step_all_kl, 4),
                    "cos_loss": round(step_cos, 4),
                    "lr": round(cur_lr, 6),
                }
            )

    donor_spoke.eval()
    target_spoke.eval()
    train_s = time.perf_counter() - t0
    return {
        "direction": direction_name,
        "stage0": stage0_stats,
        "total_steps": total_steps,
        "bf16_steps": bf16_steps,
        "qat_steps": max(0, total_steps - bf16_steps),
        "grad_accum": grad_accum,
        "answer_kl_weight": answer_kl_weight,
        "final_ans_kl": round(history[-1]["ans_kl"], 4) if history else 0.0,
        "final_all_kl": round(history[-1]["all_kl"], 4) if history else 0.0,
        "final_cos_loss": round(history[-1]["cos_loss"], 4) if history else 0.0,
        "train_time_s": round(train_s, 2),
        "history": history,
    }


# ---------------------------------------------------------------------------
# 4. Synthetic CPU Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run() -> dict[str, Any]:
    """Verify ZERO_TORCH_OK, < 15 MB FP16 budget, strict disjointness, 3-bit STE parity & grad flow."""
    import torch
    import torch.nn.functional as F

    _log("=== KVHawk v2.2.1 Stage 1a-v2: SYNTHETIC CPU DRY-RUN ===")
    t0 = time.perf_counter()
    assert _TORCH_PRELOADED or _ZERO_TORCH_AFTER_LIGHT_IMPORT, (
        "kvhawk.light must remain ZERO_TORCH_OK on import!"
    )

    # 1. Verify strict disjointness of retrieval calibration corpus & held-out N=50 eval
    cal_items = build_retrieval_calibration_corpus(256)
    eval_prompts = build_heldout_eval_suite(50)
    assert len(cal_items) == 256 and len(eval_prompts) == 50
    cal_blob = "\n".join(x["prefix_text"] + " " + x["query_text"] + " " + x["answer_text"] for x in cal_items).lower()
    for p in eval_prompts:
        pat = r"\b" + re.escape(p["expected_answer"].lower()) + r"\b"
        assert re.search(pat, cal_blob) is None, f"Leakage: {p['expected_answer']}"

    # 2. Instantiate E2B & E4B ResidualMLPKVKeySpoke and audit strict < 15.0 MB FP16 budget
    e2b_cfg = ResidualMLPSpokeConfig(
        model_id="google/gemma-4-E2B-it",
        global_layer_indices=(4, 9, 14),
        band_to_write_layer={0: 4, 1: 9, 2: 14},
        layer_to_read_band={4: 0, 9: 1, 14: 2},
        num_kv_heads=1,
        head_dim=512,
        hidden_dim=256,
        skip_rank=64,
    )
    e4b_cfg = ResidualMLPSpokeConfig(
        model_id="google/gemma-4-E4B-it",
        global_layer_indices=(5, 11, 17, 23),
        band_to_write_layer={0: 5, 1: 17, 2: 23},
        layer_to_read_band={5: 0, 11: 1, 17: 1, 23: 2},
        num_kv_heads=2,
        head_dim=512,
        hidden_dim=256,
        skip_rank=64,
    )
    e2b_spoke = ResidualMLPKVKeySpoke(e2b_cfg)
    e4b_spoke = ResidualMLPKVKeySpoke(e4b_cfg)
    e2b_audit = e2b_spoke.audit_budget()
    e4b_audit = e4b_spoke.audit_budget()
    assert e2b_audit["within_budget"] and e2b_audit["fp16_mb"] < 15.0
    assert e4b_audit["within_budget"] and e4b_audit["fp16_mb"] < 15.0

    # 3. Verify 3-bit unit-sphere STE forward parity with `spec.py` AND backward gradient flow
    torch.manual_seed(221)
    x_test = torch.randn(1, 32, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM, requires_grad=True)
    x_ste = unit_sphere_3bit_ste(x_test)
    packed, lg, mu = pack_unit_sphere_3bit(x_test.detach().numpy())
    x_np = unpack_unit_sphere_3bit(packed, lg, mu)
    ste_parity_err = float(np.max(np.abs(x_ste.detach().numpy() - x_np)))
    assert ste_parity_err < 1e-4, f"3-bit STE vs spec.py parity err too high: {ste_parity_err}"
    x_ste.pow(2).mean().backward()
    assert x_test.grad is not None and torch.isfinite(x_test.grad).all() and x_test.grad.abs().mean().item() > 0.0

    # 4. Mini synthetic nonlinear end-to-end L_KL-splice training test (E4B -> .kvlight 3-bit STE -> E2B)
    s_len = 24
    z = torch.randn(s_len, 64)
    w_e4b = torch.randn(64, 1024) / 8.0
    w_e2b = torch.randn(64, 512) / 8.0
    e4b_k = {l: torch.tanh(z @ w_e4b).reshape(s_len, 2, 512) + 0.5 for l in (5, 17, 23)}
    e4b_v = {l: torch.sin(z @ w_e4b).reshape(s_len, 2, 512) - 0.3 for l in (5, 17, 23)}
    e2b_k = {l: (z @ w_e2b + 0.3 * torch.tanh(z @ w_e2b)).reshape(s_len, 1, 512) + 0.4 for l in (4, 9, 14)}
    e2b_v = {l: (z @ w_e2b - 0.2 * torch.sin(z @ w_e2b)).reshape(s_len, 1, 512) - 0.2 for l in (4, 9, 14)}

    e4b_spoke.init_stats_from_numpy(
        {l: e4b_k[l].numpy() for l in (5, 17, 23)} | {11: e4b_k[17].numpy()},
        {l: e4b_v[l].numpy() for l in (5, 17, 23)} | {11: e4b_v[17].numpy()},
    )
    e2b_spoke.init_stats_from_numpy(
        {l: e2b_k[l].numpy() for l in (4, 9, 14)},
        {l: e2b_v[l].numpy() for l in (4, 9, 14)},
    )

    readout = torch.randn(512, 32) / math.sqrt(512)
    ref_logits = (e2b_k[14].reshape(s_len, 512) + e2b_v[14].reshape(s_len, 512)) @ readout
    ref_probs = F.softmax(ref_logits, dim=-1)

    opt = torch.optim.AdamW(e4b_spoke.write_parameters() + e2b_spoke.read_parameters(), lr=3e-3)
    losses: list[float] = []
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        can = e4b_spoke.write_to_canonical({l: (e4b_k[l], e4b_v[l]) for l in (5, 17, 23)}, quantize_3bit_ste=True)
        rec = e2b_spoke.read_from_canonical(can)
        pred_logits = (rec[14][0].reshape(s_len, 512) + rec[14][1].reshape(s_len, 512)) @ readout
        kl = F.kl_div(F.log_softmax(pred_logits, dim=-1), ref_probs, reduction="batchmean")
        cos_l = 1.0 - F.cosine_similarity(rec[14][0].reshape(s_len, 512), e2b_k[14].reshape(s_len, 512), dim=-1).mean()
        loss = kl + 0.5 * cos_l
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.35, f"Expected strong loss descent, got {losses[0]:.4f} -> {losses[-1]:.4f}"

    report = {
        "mode": "synthetic_dry_run",
        "zero_torch_ok_on_kvhawk_light": _ZERO_TORCH_AFTER_LIGHT_IMPORT,
        "e2b_kvkey_audit": e2b_audit,
        "e4b_kvkey_audit": e4b_audit,
        "ste_3bit_vs_spec_max_err": round(ste_parity_err, 8),
        "synthetic_kl_loss_start": round(losses[0], 4),
        "synthetic_kl_loss_end": round(losses[-1], 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "status": "SYNTHETIC_DRY_RUN_PASS",
    }
    _log(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# 5. Live Pure BF16 GPU Execution (A100 / G4 / L4)
# ---------------------------------------------------------------------------


def _eval_transfer_direction(
    *,
    direction_name: str,
    target_model: Any,
    target_tok: Any,
    target_adapter: Gemma4KVSharingSpliceAdapter,
    target_global_layers: tuple[int, ...],
    donor_spoke: Any,
    target_spoke: Any,
    eval_prompts: list[dict[str, Any]],
    eval_prefix_ids: list[list[int]],
    eval_query_ids: list[list[int]],
    donor_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_native_logits: list[np.ndarray],
    target_native_acc: float,
    seam_tokens: int,
    quantize_3bit: bool,
    device: Any,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    cos_k_list: list[float] = []
    cos_v_list: list[float] = []
    ms_list: list[float] = []
    bytes_list: list[int] = []
    tag = "3bit" if quantize_3bit else "BF16"

    for pi, pr in enumerate(eval_prompts):
        p_ids = eval_prefix_ids[pi]
        q_ids = eval_query_ids[pi]
        transferred, t_ms, p_bytes = _transfer_prerope_mlp_eval(
            donor_eval_prerope[pi],
            donor_spoke,
            target_spoke,
            quantize_3bit=quantize_3bit,
            device=device,
        )
        ms_list.append(t_ms)
        bytes_list.append(p_bytes)
        for li in target_global_layers:
            cos_k_list.append(_cosine_fidelity(transferred[li][0], target_eval_prerope[pi][li][0]))
            cos_v_list.append(_cosine_fidelity(transferred[li][1], target_eval_prerope[pi][li][1]))

        cache, pos_off = _build_hybrid_global_seam_cache(
            target_model,
            target_adapter,
            target_global_layers,
            p_ids,
            transferred,
            seam_tokens=seam_tokens,
            device=device,
        )
        rec = _eval_prompt_with_cache(
            target_model,
            target_tok,
            cache,
            q_ids,
            pr["expected_answer"],
            pos_off,
            device=device,
            swa_past_len=min(seam_tokens, len(p_ids)),
        )
        rec["prompt_id"] = pr["prompt_id"]
        rec["hop_type"] = pr["hop_type"]
        records.append(rec)
        del cache
        if (pi + 1) % 25 == 0:
            hits_so_far = sum(1 for r in records if r["exact_match"])
            _log(f"  [{direction_name} {tag}] {pi + 1}/{len(eval_prompts)} -> {hits_so_far}/{pi + 1} EM")

    summary = _summarize_arm(
        records,
        target_native_logits,
        target_native_acc,
        cosines_k=cos_k_list,
        cosines_v=cos_v_list,
        transfer_ms_list=ms_list,
        payload_bytes_list=bytes_list,
    )
    summary["sample_predictions"] = [
        {
            "prompt_id": r["prompt_id"],
            "expected": r["expected"],
            "prediction": r["prediction"],
            "exact_match": r["exact_match"],
            "nll": round(r["answer_first_tok_nll"], 4),
        }
        for r in records[:8]
    ]
    return summary


def run_live_gpu(
    *,
    e2b_model_id: str,
    e4b_model_id: str,
    n_cal: int,
    n_eval: int,
    seam_tokens: int,
    total_steps: int,
    bf16_steps: int,
    grad_accum: int,
    lr: float,
    answer_kl_weight: float,
    hidden_dim: int,
    skip_rank: int,
    output_json: Path,
    output_md: Path,
    checkpoint_path: Path | None,
) -> dict[str, Any]:
    import torch
    from transformers.cache_utils import DynamicCache

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    _log(f"=== KVHawk v2.2.1 Stage 1a-v2 Live GPU Run on {gpu_name} ===")

    cal_items = build_retrieval_calibration_corpus(n_cal)
    eval_prompts = build_heldout_eval_suite(n_eval)

    # Strict disjointness assertion
    cal_blob = "\n".join(x["prefix_text"] + " " + x["query_text"] + " " + x["answer_text"] for x in cal_items).lower()
    for p in eval_prompts:
        pat = r"\b" + re.escape(p["expected_answer"].lower()) + r"\b"
        assert re.search(pat, cal_blob) is None, f"Leakage: {p['expected_answer']}"

    # ------------------------------------------------------------------
    # PHASE 1: Load Pure BF16 E2B -> Harvest Cal + Eval + Native Ceiling
    # ------------------------------------------------------------------
    model_e2b, tok_e2b, adapter_e2b, meta_e2b = _load_gemma4_bf16(e2b_model_id, device)
    e2b_globals = tuple(meta_e2b["physical_global_layers"])
    torch.cuda.reset_peak_memory_stats(device)

    _log(f"[Phase 1] Harvesting E2B retrieval calibration Pre-RoPE Global KV ({n_cal} seqs)...")
    cal_prefix_ids: list[list[int]] = []
    cal_query_ids: list[list[int]] = []
    cal_answer_ids: list[list[int]] = []
    e2b_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    total_cal_tokens = 0

    for si, item in enumerate(cal_items):
        p_ids, q_ids, a_ids = _format_retrieval_cal_ids(tok_e2b, item)
        cal_prefix_ids.append(p_ids)
        cal_query_ids.append(q_ids)
        cal_answer_ids.append(a_ids)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        prerope, _ = _extract_global_prerope_kv(model_e2b, adapter_e2b, e2b_globals, inp)
        e2b_cal_prerope.append(prerope)
        total_cal_tokens += len(p_ids)
        if (si + 1) % 64 == 0:
            _log(f"  [E2B cal] {si + 1}/{n_cal} seqs ({total_cal_tokens} prefix tokens)")

    e2b_h_kv, e2b_d_head = int(e2b_cal_prerope[0][e2b_globals[0]][0].shape[1]), int(
        e2b_cal_prerope[0][e2b_globals[0]][0].shape[2]
    )

    _log(f"[Phase 1] Harvesting E2B held-out eval prefixes + Native E2B BF16 ceiling (N={n_eval})...")
    eval_prefix_ids: list[list[int]] = []
    eval_query_ids: list[list[int]] = []
    e2b_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    e2b_native_records: list[dict[str, Any]] = []
    e2b_native_logits: list[np.ndarray] = []

    for pi, pr in enumerate(eval_prompts):
        p_ids, q_ids = _format_gemma4_prefix_and_query(tok_e2b, pr["prefix_text"], pr["query_text"])
        eval_prefix_ids.append(p_ids)
        eval_query_ids.append(q_ids)
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        prerope, _ = _extract_global_prerope_kv(model_e2b, adapter_e2b, e2b_globals, p_tensor)
        e2b_eval_prerope.append(prerope)

        nat_cache = DynamicCache(config=_get_text_model(model_e2b).config)
        with torch.inference_mode():
            out_p = model_e2b(input_ids=p_tensor, past_key_values=nat_cache, use_cache=True)
        rec = _eval_prompt_with_cache(
            model_e2b, tok_e2b, out_p.past_key_values, q_ids, pr["expected_answer"], len(p_ids), device=device
        )
        rec["prompt_id"] = pr["prompt_id"]
        rec["hop_type"] = pr["hop_type"]
        e2b_native_records.append(rec)
        e2b_native_logits.append(rec["first_logits"])
        del out_p, nat_cache

    e2b_native_acc = sum(1 for r in e2b_native_records if r["exact_match"]) / max(len(e2b_native_records), 1)
    e2b_native_summary = _summarize_arm(e2b_native_records, e2b_native_logits, e2b_native_acc)
    _log(f"[Phase 1] E2B Native BF16 Ceiling: {e2b_native_summary['accuracy_pct']:.2f}% ({e2b_native_summary['exact_match_hits']}/{n_eval})")

    _log("[Phase 1] Pre-harvesting E2B SWA local-seam states + open-vocab stdlib chunks for Stage 0...")
    e2b_seam_swa = _harvest_seam_swa_states(model_e2b, adapter_e2b, e2b_globals, cal_prefix_ids, seam_tokens, device)
    stdlib_texts = _collect_open_vocab_stdlib_texts(n_chunks=256)
    extra_token_ids: list[list[int]] = []
    e2b_extra_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for txt in stdlib_texts:
        ids = tok_e2b.encode(txt, add_special_tokens=True)[:192]
        if len(ids) < 32:
            continue
        extra_token_ids.append(ids)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        pr_x, _ = _extract_global_prerope_kv(model_e2b, adapter_e2b, e2b_globals, inp)
        e2b_extra_prerope.append(pr_x)
    _log(f"  [E2B open-vocab] harvested {len(extra_token_ids)} stdlib chunks ({sum(len(x) for x in extra_token_ids)} tokens)")
    e2b_harvest_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    del model_e2b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 2: Load Pure BF16 E4B -> Harvest Cal/Eval + Train & Eval E2B -> E4B
    # ------------------------------------------------------------------
    model_e4b, tok_e4b, adapter_e4b, meta_e4b = _load_gemma4_bf16(e4b_model_id, device)
    e4b_globals = tuple(meta_e4b["physical_global_layers"])
    torch.cuda.reset_peak_memory_stats(device)

    _log(f"[Phase 2] Harvesting E4B retrieval calibration + open-vocab Pre-RoPE Global KV ({n_cal} + {len(extra_token_ids)} seqs)...")
    e4b_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for si, p_ids in enumerate(cal_prefix_ids):
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        prerope, _ = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, inp)
        e4b_cal_prerope.append(prerope)
        if (si + 1) % 64 == 0:
            _log(f"  [E4B cal] {si + 1}/{n_cal} seqs")
    e4b_extra_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for ids in extra_token_ids:
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        pr_x, _ = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, inp)
        e4b_extra_prerope.append(pr_x)

    e4b_h_kv, e4b_d_head = int(e4b_cal_prerope[0][e4b_globals[0]][0].shape[1]), int(
        e4b_cal_prerope[0][e4b_globals[0]][0].shape[2]
    )

    _log(f"[Phase 2] Harvesting E4B held-out eval prefixes + Native E4B BF16 ceiling (N={n_eval})...")
    e4b_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    e4b_native_records: list[dict[str, Any]] = []
    e4b_native_logits: list[np.ndarray] = []

    for pi, pr in enumerate(eval_prompts):
        p_ids = eval_prefix_ids[pi]
        q_ids = eval_query_ids[pi]
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        prerope, _ = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, p_tensor)
        e4b_eval_prerope.append(prerope)

        nat_cache = DynamicCache(config=_get_text_model(model_e4b).config)
        with torch.inference_mode():
            out_p = model_e4b(input_ids=p_tensor, past_key_values=nat_cache, use_cache=True)
        rec = _eval_prompt_with_cache(
            model_e4b, tok_e4b, out_p.past_key_values, q_ids, pr["expected_answer"], len(p_ids), device=device
        )
        rec["prompt_id"] = pr["prompt_id"]
        rec["hop_type"] = pr["hop_type"]
        e4b_native_records.append(rec)
        e4b_native_logits.append(rec["first_logits"])
        del out_p, nat_cache

    e4b_native_acc = sum(1 for r in e4b_native_records if r["exact_match"]) / max(len(e4b_native_records), 1)
    e4b_native_summary = _summarize_arm(e4b_native_records, e4b_native_logits, e4b_native_acc)
    _log(f"[Phase 2] E4B Native BF16 Ceiling: {e4b_native_summary['accuracy_pct']:.2f}% ({e4b_native_summary['exact_match_hits']}/{n_eval})")

    e4b_write_layers, e4b_layer_to_band, pairing_info = _select_e4b_layer_pairing(
        e2b_globals,
        e4b_globals,
        len(adapter_e2b.plan.physical_layer_indices),
        len(adapter_e4b.plan.physical_layer_indices),
        {},
        {},
    )
    e2b_spoke_cfg = ResidualMLPSpokeConfig(
        model_id=e2b_model_id,
        global_layer_indices=e2b_globals,
        band_to_write_layer={b: e2b_globals[b] for b in range(len(e2b_globals))},
        layer_to_read_band={e2b_globals[b]: b for b in range(len(e2b_globals))},
        num_kv_heads=e2b_h_kv,
        head_dim=e2b_d_head,
        hidden_dim=hidden_dim,
        skip_rank=skip_rank,
    )
    e4b_spoke_cfg = ResidualMLPSpokeConfig(
        model_id=e4b_model_id,
        global_layer_indices=e4b_globals,
        band_to_write_layer={b: e4b_write_layers[b] for b in range(len(e4b_write_layers))},
        layer_to_read_band=e4b_layer_to_band,
        num_kv_heads=e4b_h_kv,
        head_dim=e4b_d_head,
        hidden_dim=hidden_dim,
        skip_rank=skip_rank,
    )
    e2b_spoke = ResidualMLPKVKeySpoke(e2b_spoke_cfg)
    e4b_spoke = ResidualMLPKVKeySpoke(e4b_spoke_cfg)

    e2b_spoke.init_stats_from_numpy(
        {li: np.concatenate([x[li][0] for x in e2b_cal_prerope], axis=0) for li in e2b_globals},
        {li: np.concatenate([x[li][1] for x in e2b_cal_prerope], axis=0) for li in e2b_globals},
    )
    e4b_spoke.init_stats_from_numpy(
        {li: np.concatenate([x[li][0] for x in e4b_cal_prerope], axis=0) for li in e4b_globals},
        {li: np.concatenate([x[li][1] for x in e4b_cal_prerope], axis=0) for li in e4b_globals},
    )
    e2b_audit = e2b_spoke.audit_budget()
    e4b_audit = e4b_spoke.audit_budget()
    _log(f"Spoke FP16 budget audit: E2B={e2b_audit['fp16_mb']} MB, E4B={e4b_audit['fp16_mb']} MB (cap 15.0 MB)")

    _log("[Phase 2] Pre-harvesting E4B SWA local-seam states & training E2B -> .kvlight -> E4B...")
    e4b_seam_swa = _harvest_seam_swa_states(model_e4b, adapter_e4b, e4b_globals, cal_prefix_ids, seam_tokens, device)
    train_2to4 = train_direction_kl_splice(
        direction_name="E2B->E4B",
        target_model=model_e4b,
        target_adapter=adapter_e4b,
        target_global_layers=e4b_globals,
        donor_spoke=e2b_spoke,
        target_spoke=e4b_spoke,
        cal_prefix_ids=cal_prefix_ids,
        cal_query_ids=cal_query_ids,
        cal_answer_ids=cal_answer_ids,
        donor_cal_prerope=e2b_cal_prerope,
        target_cal_prerope=e4b_cal_prerope,
        target_seam_swa=e4b_seam_swa,
        donor_extra_prerope=e2b_extra_prerope,
        target_extra_prerope=e4b_extra_prerope,
        donor_eval_prerope=e2b_eval_prerope,
        target_eval_prerope=e4b_eval_prerope,
        total_steps=total_steps,
        bf16_steps=bf16_steps,
        grad_accum=grad_accum,
        lr=lr,
        answer_kl_weight=answer_kl_weight,
        device=device,
        seed=20261,
    )
    del e4b_seam_swa

    _log(f"[Phase 2] Evaluating E2B -> .kvlight -> E4B (BF16 & 3-bit) on N={n_eval} held-out prompts...")
    eval_2to4_bf16 = _eval_transfer_direction(
        direction_name="E2B->E4B",
        target_model=model_e4b,
        target_tok=tok_e4b,
        target_adapter=adapter_e4b,
        target_global_layers=e4b_globals,
        donor_spoke=e2b_spoke,
        target_spoke=e4b_spoke,
        eval_prompts=eval_prompts,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e2b_eval_prerope,
        target_eval_prerope=e4b_eval_prerope,
        target_native_logits=e4b_native_logits,
        target_native_acc=e4b_native_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=False,
        device=device,
    )
    eval_2to4_3bit = _eval_transfer_direction(
        direction_name="E2B->E4B",
        target_model=model_e4b,
        target_tok=tok_e4b,
        target_adapter=adapter_e4b,
        target_global_layers=e4b_globals,
        donor_spoke=e2b_spoke,
        target_spoke=e4b_spoke,
        eval_prompts=eval_prompts,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e2b_eval_prerope,
        target_eval_prerope=e4b_eval_prerope,
        target_native_logits=e4b_native_logits,
        target_native_acc=e4b_native_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=True,
        device=device,
    )
    _log(
        f"[Phase 2] E2B->E4B Results: BF16={eval_2to4_bf16['accuracy_pct']:.2f}% "
        f"(NLL={eval_2to4_bf16['mean_answer_first_tok_nll']:.4f}, cosK={eval_2to4_bf16.get('mean_prerope_k_cosine')}, cosV={eval_2to4_bf16.get('mean_prerope_v_cosine')}) | "
        f"3-bit={eval_2to4_3bit['accuracy_pct']:.2f}% "
        f"(NLL={eval_2to4_3bit['mean_answer_first_tok_nll']:.4f}, cosK={eval_2to4_3bit.get('mean_prerope_k_cosine')}, cosV={eval_2to4_3bit.get('mean_prerope_v_cosine')})"
    )
    e4b_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    del model_e4b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 3: Reload Pure BF16 E2B -> Train & Eval E4B -> .kvlight -> E2B
    # ------------------------------------------------------------------
    model_e2b, tok_e2b, adapter_e2b, _ = _load_gemma4_bf16(e2b_model_id, device)
    torch.cuda.reset_peak_memory_stats(device)

    _log("[Phase 3] Training E4B -> .kvlight -> E2B...")
    train_4to2 = train_direction_kl_splice(
        direction_name="E4B->E2B",
        target_model=model_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        cal_prefix_ids=cal_prefix_ids,
        cal_query_ids=cal_query_ids,
        cal_answer_ids=cal_answer_ids,
        donor_cal_prerope=e4b_cal_prerope,
        target_cal_prerope=e2b_cal_prerope,
        target_seam_swa=e2b_seam_swa,
        donor_extra_prerope=e4b_extra_prerope,
        target_extra_prerope=e2b_extra_prerope,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        total_steps=total_steps,
        bf16_steps=bf16_steps,
        grad_accum=grad_accum,
        lr=lr,
        answer_kl_weight=answer_kl_weight,
        device=device,
        seed=20262,
    )
    del e2b_seam_swa

    _log(f"[Phase 3] Evaluating E4B -> .kvlight -> E2B (BF16 & 3-bit) on N={n_eval} held-out prompts...")
    eval_4to2_bf16 = _eval_transfer_direction(
        direction_name="E4B->E2B",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        eval_prompts=eval_prompts,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        target_native_logits=e2b_native_logits,
        target_native_acc=e2b_native_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=False,
        device=device,
    )
    eval_4to2_3bit = _eval_transfer_direction(
        direction_name="E4B->E2B",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        eval_prompts=eval_prompts,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        target_native_logits=e2b_native_logits,
        target_native_acc=e2b_native_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=True,
        device=device,
    )
    _log(
        f"[Phase 3] E4B->E2B Results: BF16={eval_4to2_bf16['accuracy_pct']:.2f}% "
        f"(NLL={eval_4to2_bf16['mean_answer_first_tok_nll']:.4f}, cosK={eval_4to2_bf16.get('mean_prerope_k_cosine')}, cosV={eval_4to2_bf16.get('mean_prerope_v_cosine')}) | "
        f"3-bit={eval_4to2_3bit['accuracy_pct']:.2f}% "
        f"(NLL={eval_4to2_3bit['mean_answer_first_tok_nll']:.4f}, cosK={eval_4to2_3bit.get('mean_prerope_k_cosine')}, cosV={eval_4to2_3bit.get('mean_prerope_v_cosine')})"
    )
    e2b_train_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": "kvhawk.v221_kvkey_mlp_pair/v1.0",
                "e2b_kvkey": e2b_spoke.export_fp16_state_dict(),
                "e4b_kvkey": e4b_spoke.export_fp16_state_dict(),
            },
            checkpoint_path,
        )
        _log(f"Saved FP16 `.kvkey` checkpoint to {checkpoint_path} ({checkpoint_path.stat().st_size / (1024**2):.2f} MB)")

    gate_4to2_bf16 = eval_4to2_bf16["pct_of_native"] >= 92.0
    gate_4to2_3bit = eval_4to2_3bit["pct_of_native"] >= 92.0
    gate_2to4_bf16 = eval_2to4_bf16["pct_of_native"] >= 80.0
    gate_2to4_3bit = eval_2to4_3bit["pct_of_native"] >= 80.0

    report: dict[str, Any] = {
        "benchmark": "kvhawk_v221_kvlight_mlp_kl_spoke_e2b_e4b",
        "gpu": gpu_name,
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "e2b_model_id": e2b_model_id,
            "e4b_model_id": e4b_model_id,
            "weights_dtype": "bfloat16 (pure BF16, 100% frozen)",
            "n_cal_sequences": n_cal,
            "total_cal_prefix_tokens": total_cal_tokens,
            "n_eval_prompts": n_eval,
            "local_seam_tokens": seam_tokens,
            "canonical_geometry": "H_c=4, D_c=128 (512-d)",
            "mlp_hidden_dim": hidden_dim,
            "mlp_skip_rank": skip_rank,
            "total_steps": total_steps,
            "bf16_steps": bf16_steps,
            "qat_3bit_ste_steps": max(0, total_steps - bf16_steps),
            "grad_accum": grad_accum,
            "lr": lr,
            "answer_kl_weight": answer_kl_weight,
        },
        "models": {
            "e2b": meta_e2b,
            "e4b": meta_e4b,
            "peak_vram_gib": {
                "e2b_harvest": e2b_harvest_peak_vram,
                "e4b_train_eval": e4b_peak_vram,
                "e2b_train_eval": e2b_train_peak_vram,
                "overall_max": max(e2b_harvest_peak_vram, e4b_peak_vram, e2b_train_peak_vram),
            },
        },
        "layer_pairing": pairing_info,
        "kvkey_budget": {
            "e2b": e2b_audit,
            "e4b": e4b_audit,
        },
        "training": {
            "e2b_to_e4b": train_2to4,
            "e4b_to_e2b": train_4to2,
        },
        "stage1a_linear_baselines": STAGE1A_LINEAR_BASELINES,
        "arms": {
            "native_e2b_bf16": e2b_native_summary,
            "native_e4b_bf16": e4b_native_summary,
            "e4b_to_e2b_mlp_bf16": eval_4to2_bf16,
            "e4b_to_e2b_mlp_3bit": eval_4to2_3bit,
            "e2b_to_e4b_mlp_bf16": eval_2to4_bf16,
            "e2b_to_e4b_mlp_3bit": eval_2to4_3bit,
        },
        "gates": {
            "e2b_kvkey_lt_15mb": e2b_audit["within_budget"],
            "e4b_kvkey_lt_15mb": e4b_audit["within_budget"],
            "e4b_to_e2b_bf16_ge_92pct_native": gate_4to2_bf16,
            "e4b_to_e2b_3bit_ge_92pct_native": gate_4to2_3bit,
            "e2b_to_e4b_bf16_ge_80pct_native": gate_2to4_bf16,
            "e2b_to_e4b_3bit_ge_80pct_native": gate_2to4_3bit,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, output_md)
    _log(f"Wrote report JSON -> {output_json} and MD -> {output_md}")
    return report


def _write_markdown_report(report: dict[str, Any], output_md: Path) -> None:
    arms = report["arms"]
    cfg = report["config"]
    gates = report["gates"]
    b = report["kvkey_budget"]
    tr = report["training"]

    def _row(label: str, arm: dict[str, Any], baseline: str = "—") -> str:
        cos_k = arm.get("mean_prerope_k_cosine", "—")
        cos_v = arm.get("mean_prerope_v_cosine", "—")
        ms = arm.get("mean_transfer_ms", "—")
        kib = arm.get("mean_kvlight_kib", "—")
        return (
            f"| {label} | **{arm['accuracy_pct']:.1f}%** ({arm['exact_match_hits']}/{arm['n']}) "
            f"| {arm['pct_of_native']:.1f}% | {arm['1hop_pct']:.1f}% | {arm['2hop_pct']:.1f}% "
            f"| {arm['mean_answer_first_tok_nll']:.4f} | {arm['mean_first_tok_kl_vs_native']:.4f} "
            f"| {cos_k} / {cos_v} | {ms} ms | {kib} KiB | {baseline} |"
        )

    lines = [
        "# KVHawk v2.2.1 \"Plato's Light\" (`.kvlight v1.0`) Stage 1a-v2 Report",
        "",
        "Nonlinear Residual MLP `.kvkey` Spokes Trained via Stage-0 Pre-Alignment + Answer-Weighted End-to-End $\\mathcal{L}_{\\text{KL-splice}}$ on Live Pure BF16 `google/gemma-4-E2B-it` <-> `google/gemma-4-E4B-it`.",
        "",
        "## Hardware & Training Summary",
        f"- **GPU:** `{report['gpu']}` | **Peak VRAM:** `{report['models']['peak_vram_gib']['overall_max']:.3f} GiB` | **Total Wall-Clock:** `{report['elapsed_total_s']:.1f} s`",
        f"- **`.kvkey` FP16 Size:** E2B = `{b['e2b']['fp16_mb']:.3f} MB` (`< 15.0 MB`), E4B = `{b['e4b']['fp16_mb']:.3f} MB` (`< 15.0 MB`)",
        f"- **Training Schedule:** Stage 0 (`250` MLP pre-align steps) + `{cfg['total_steps']}` L_KL-splice steps (`{cfg['bf16_steps']}` BF16 + `{cfg['qat_3bit_ste_steps']}` 3-bit unit-sphere STE QAT), `grad_accum={cfg['grad_accum']}`, `lr={cfg['lr']}`, `answer_kl_weight={cfg['answer_kl_weight']}x` on `{cfg['n_cal_sequences']}` strictly disjoint retrieval-dense calibration sequences",
        f"- **Stage 0 Pre-Align Cos (K / V) Train -> Held-Out:** `E4B->E2B`: `{tr['e4b_to_e2b']['stage0']['stage0_train_cos_k']:.4f}/{tr['e4b_to_e2b']['stage0']['stage0_train_cos_v']:.4f}` -> `{tr['e4b_to_e2b']['stage0']['stage0_heldout_cos_k']:.4f}/{tr['e4b_to_e2b']['stage0']['stage0_heldout_cos_v']:.4f}`, `E2B->E4B`: `{tr['e2b_to_e4b']['stage0']['stage0_train_cos_k']:.4f}/{tr['e2b_to_e4b']['stage0']['stage0_train_cos_v']:.4f}` -> `{tr['e2b_to_e4b']['stage0']['stage0_heldout_cos_k']:.4f}/{tr['e2b_to_e4b']['stage0']['stage0_heldout_cos_v']:.4f}`",
        f"- **Training Wall-Clock & Final Answer KL:** `E4B->E2B`: `{tr['e4b_to_e2b']['train_time_s']:.1f} s` (ans KL `{tr['e4b_to_e2b']['final_ans_kl']:.4f}`), `E2B->E4B`: `{tr['e2b_to_e4b']['train_time_s']:.1f} s` (ans KL `{tr['e2b_to_e4b']['final_ans_kl']:.4f}`)",
        "",
        "## Head-to-Head Held-Out Evaluation (`N = 50`: 25 1-Hop + 25 2-Hop)",
        "",
        "| Arm | EM Accuracy | % of Native | 1-Hop | 2-Hop | Answer NLL | KL vs Native | Cos K / V | Mount Latency | `.kvlight` Size | Stage 1a Linear |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        _row("Native `E2B` BF16 Ceiling", arms["native_e2b_bf16"], "100.0%"),
        _row("Native `E4B` BF16 Ceiling", arms["native_e4b_bf16"], "100.0%"),
        _row("**`E4B -> .kvlight (BF16) -> E2B` (MLP)**", arms["e4b_to_e2b_mlp_bf16"], "0.0%"),
        _row("**`E4B -> .kvlight (3-bit) -> E2B` (MLP)**", arms["e4b_to_e2b_mlp_3bit"], "0.0%"),
        _row("**`E2B -> .kvlight (BF16) -> E4B` (MLP)**", arms["e2b_to_e4b_mlp_bf16"], "8.0%"),
        _row("**`E2B -> .kvlight (3-bit) -> E4B` (MLP)**", arms["e2b_to_e4b_mlp_3bit"], "8.0%"),
        "",
        "## Gate Scorecard",
        f"- `e2b_kvkey_lt_15mb`: **{'PASS' if gates['e2b_kvkey_lt_15mb'] else 'FAIL'}** (`{b['e2b']['fp16_mb']:.3f} MB`)",
        f"- `e4b_kvkey_lt_15mb`: **{'PASS' if gates['e4b_kvkey_lt_15mb'] else 'FAIL'}** (`{b['e4b']['fp16_mb']:.3f} MB`)",
        f"- `e4b_to_e2b_bf16_ge_92pct_native`: **{'PASS' if gates['e4b_to_e2b_bf16_ge_92pct_native'] else 'FAIL'}** (`{arms['e4b_to_e2b_mlp_bf16']['pct_of_native']:.1f}%`)",
        f"- `e4b_to_e2b_3bit_ge_92pct_native`: **{'PASS' if gates['e4b_to_e2b_3bit_ge_92pct_native'] else 'FAIL'}** (`{arms['e4b_to_e2b_mlp_3bit']['pct_of_native']:.1f}%`)",
        f"- `e2b_to_e4b_bf16_ge_80pct_native`: **{'PASS' if gates['e2b_to_e4b_bf16_ge_80pct_native'] else 'FAIL'}** (`{arms['e2b_to_e4b_mlp_bf16']['pct_of_native']:.1f}%`)",
        f"- `e2b_to_e4b_3bit_ge_80pct_native`: **{'PASS' if gates['e2b_to_e4b_3bit_ge_80pct_native'] else 'FAIL'}** (`{arms['e2b_to_e4b_mlp_3bit']['pct_of_native']:.1f}%`)",
        "",
    ]
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.2.1 Stage 1a-v2: Nonlinear Residual MLP .kvkey Spokes")
    ap.add_argument("--synthetic-dry-run", action="store_true", help="Run local CPU dry-run (0.00 CU)")
    ap.add_argument("--e2b-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--e4b-model", default="google/gemma-4-E4B-it")
    ap.add_argument("--n-cal", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--seam-tokens", type=int, default=48)
    ap.add_argument("--total-steps", type=int, default=320)
    ap.add_argument("--bf16-steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--answer-kl-weight", type=float, default=10.0)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--skip-rank", type=int, default=64)
    ap.add_argument("--output-json", default="results/v221_kvlight_mlp_spoke_report.json")
    ap.add_argument("--output-md", default="results/V221_KVLIGHT_MLP_SPOKE_REPORT.md")
    ap.add_argument("--checkpoint-path", default="/tmp/v221_kvkey_mlp_spokes_fp16.pt")
    args = ap.parse_args()

    if args.synthetic_dry_run:
        run_synthetic_dry_run()
        return

    run_live_gpu(
        e2b_model_id=args.e2b_model,
        e4b_model_id=args.e4b_model,
        n_cal=args.n_cal,
        n_eval=args.n_eval,
        seam_tokens=args.seam_tokens,
        total_steps=args.total_steps,
        bf16_steps=args.bf16_steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        answer_kl_weight=args.answer_kl_weight,
        hidden_dim=args.hidden_dim,
        skip_rank=args.skip_rank,
        output_json=Path(args.output_json),
        output_md=Path(args.output_md),
        checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
    )


if __name__ == "__main__":
    main()
