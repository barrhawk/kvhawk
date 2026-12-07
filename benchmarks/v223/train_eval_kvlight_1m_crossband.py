#!/usr/bin/env python3
"""KVHawk v2.2.3 "Plato's Light" (.kvlight v1.0) Stage 1a-v3 — Scaled 1M+ Token & Cross-Band
Mixing `.kvkey` MLP Spokes (`E2B <-> .kvlight v1.0 <-> E4B`) for 1-Hop & 2-Hop Transfer.

Fixes `v2.2.1`'s sole remaining gap (2-hop held-out transfer at 0-4% due to `cosV = 0.63-0.66`
and independent per-band mapping) while preserving `< 15.0 MB` FP16 `.kvkey` per model and
the `.kvlight v1.0` Global-Band + 48-tok Local-Seam wire format:
  1. Cross-Band Residual Mixing (`CrossBandResidualMLPSpoke`) across the 3-4 Global Bands
     (including donor L11 utilization on E4B and K->V cross-modal mixing on Read).
  2. Scaled Open-Vocab + Multi-Hop Training (`>= 1,000,000` diverse tokens via disk-backed
     `np.memmap` + mixed 1-hop/2-hop multi-chain KL-splice curriculum) on strictly disjoint seeds.
  3. Value-Weighted Auxiliary Cosine Loss (`lambda_cos_v >= 2.0 * lambda_cos_k`) across both
     Stage 0 pre-alignment and Stage 1/2 end-to-end KL-splice (+ live open-vocab cosine anchor).

Usage:
  # Local CPU dry-run (0.00 CU):
  python3 benchmarks/v223/train_eval_kvlight_1m_crossband.py --synthetic-dry-run

  # Live Colab GPU Pure BF16 run (L4 > A100 > G4):
  python3 benchmarks/v223/train_eval_kvlight_1m_crossband.py \\
      --output-json results/v223_kvlight_1m_crossband_report.json \\
      --output-md results/V223_KVLIGHT_1M_CROSSBAND_REPORT.md \\
      --checkpoint-path /tmp/v223_kvkey_crossband_fp16.pt
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import site
import sys
import sysconfig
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
    _ONE_HOP_SPECS,
    _TWO_HOP_SPECS,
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
from benchmarks.v221.train_eval_kvlight_mlp_spoke import (
    STAGE1A_LINEAR_BASELINES,
    _apply_proportional_rope_torch,
    _format_retrieval_cal_ids,
    _harvest_seam_swa_states,
    _transfer_prerope_mlp_eval,
)
from kvhawk.light.mlp_spoke import (
    CrossBandMLPSpokeConfig,
    CrossBandResidualMLPSpoke,
    unit_sphere_3bit_ste,
)

V221_MLP_BASELINES = {
    "e4b_to_e2b_bf16_acc_pct": 34.0,
    "e4b_to_e2b_bf16_1hop_pct": 68.0,
    "e4b_to_e2b_bf16_2hop_pct": 0.0,
    "e4b_to_e2b_3bit_acc_pct": 32.0,
    "e2b_to_e4b_bf16_acc_pct": 42.0,
    "e2b_to_e4b_bf16_1hop_pct": 80.0,
    "e2b_to_e4b_bf16_2hop_pct": 4.0,
    "e2b_to_e4b_3bit_acc_pct": 40.0,
    "e2b_to_e4b_cos_k": 0.814,
    "e2b_to_e4b_cos_v": 0.6273,
    "e4b_to_e2b_cos_k": 0.7768,
    "e4b_to_e2b_cos_v": 0.6612,
}


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Strictly Disjoint Mixed 1-Hop/2-Hop Retrieval + 1M+ Open-Vocab Corpus
# ---------------------------------------------------------------------------

_TRAIN_SEAM_FILLERS = [
    (
        "\n\n[LOG BOUNDARY] Routine telemetry scrubbing and parity verification completed across all "
        "buffer segments without exception. Downstream consumers should disregard transient diagnostic "
        "counters and resolve only the registered record fields declared in the upper block."
    ),
    (
        "\n\n[CHECKSUM TAIL] Block sequence integrity confirmed by automated dispatch audit. All "
        "downstream parser units must ignore trailing synchronization notes and evaluate strictly "
        "against the verified records logged prior to this boundary."
    ),
    (
        "\n\n[FILING FOOTER] Archival formatting pass finished with zero schema mismatches. "
        "Subsequent retrieval queries apply exclusively to the primary assignments and constants "
        "recorded above this separator."
    ),
]

_FIRST_NAMES = [
    "Alex", "Mina", "Owen", "Leila", "Jonas", "Sora", "Nora", "Devon",
    "Clara", "Hector", "Anya", "Samir", "Freya", "Kieran", "Tessa", "Yusuf",
    "Bram", "Daria", "Emil", "Gita", "Hugo", "Iris", "Jude", "Klara",
    "Liam", "Maya", "Nils", "Orla", "Piotr", "Quinn", "Rafi", "Signe",
    "Tarek", "Uma", "Vera", "Willem", "Xander", "Yara", "Zane", "Amina",
]
_LAST_NAMES = [
    "Rivera", "Park", "Brooks", "Haddad", "Weber", "Tanaka", "Lind", "Patel",
    "Silva", "Ruiz", "Volkov", "Nassar", "Holm", "Doyle", "Meyer", "Demir",
    "Keller", "Sorensen", "Kovac", "Mori", "Bauer", "Costa", "Farah", "Gomez",
    "Iversen", "Jansen", "Khoury", "Larson", "Moreau", "Niemi", "Ortega", "Popov",
]
_ROLE_TITLES = ["Coordinator", "Lead", "Custodian", "Supervisor", "Steward", "Architect"]

_ENTITY_ROOTS = [
    "Acorn", "Birch", "Cedar", "Delta", "Ember", "Fjord", "Grove", "Haven",
    "Ivory", "Jasper", "Kelp", "Lotus", "Mesa", "Nimbus", "Olive", "Pebble",
    "Quartz", "Ridge", "Spire", "Timber", "Umber", "Vale", "Willow", "Yew",
    "Alder", "Beryl", "Cairn", "Dune", "Elm", "Flume", "Gale", "Hearth",
    "Islet", "Kestrel2", "Lichen", "Mallow", "Nettle", "Ochre", "Plinth", "Rowan",
]

_TARGET_KINDS_AND_PLACES = [
    ("Sector", ["Antwerp", "Bilbao", "Catania", "Dundee", "Erfurt", "Faro", "Genoa", "Hull",
                "Izmir", "Jerez", "Kiel", "Linz", "Malmo", "Nantes", "Oulu", "Parma"]),
    ("Yard", ["Aarhus", "Brest", "Cadiz", "Dover", "Emden", "Fiume", "Gdansk2", "Huelva",
              "Koper", "Leith", "Marseille", "Naples", "Ostend", "Piraeus", "Riga", "Split"]),
    ("Relay", ["Akron", "Boise", "Cairns", "Darwin", "Exeter", "Fresno", "Galway", "Hobart",
               "Inchon", "Juneau", "Kobe", "Lille", "Macon", "Naha", "Omaha", "Ponce"]),
    ("Vault2", ["Bern", "Chur", "Delft", "Essen", "Freiburg", "Graz2", "Halle", "Jena",
                "Kassel", "Lubeck", "Mainz", "Neuss", "Passau", "Reims", "Trier", "Ulm"]),
]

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

_EXTRA_FILLERS = [
    (
        "Telemetry bulletin {idx}: dual-ring fiber telemetry multiplexers synchronize frame "
        "counters across redundant optical trunks while holding jitter under 140 microseconds."
    ),
    (
        "Maintenance digest {idx}: cryogenic helium compressors cycle through bypass manifolds "
        "every six hours to purge trace moisture before pressure transducers recalibrate."
    ),
    (
        "Scheduler report {idx}: deterministic work-stealing queues partition sparse matrix tiles "
        "across NUMA nodes so L3 cache miss rates stay below 3.4 percent under heavy batching."
    ),
]


def _build_forbidden_eval_regexes(eval_prompts: list[dict[str, Any]]) -> list[re.Pattern[str]]:
    """Build strict word-boundary regexes covering ALL held-out answers and entities."""
    terms: set[str] = set()
    for p in eval_prompts:
        terms.add(str(p["expected_answer"]).strip())
    for k, v, _ in _ONE_HOP_SPECS:
        terms.add(k)
        terms.add(v)
    for proj, lead, loc in _TWO_HOP_SPECS:
        terms.add(proj)
        terms.add(lead)
        terms.add(loc)
    return [re.compile(r"\b" + re.escape(t.lower()) + r"\b") for t in sorted(terms) if len(t) >= 3]


def _is_clean_of_eval(text: str, forbidden: list[re.Pattern[str]]) -> bool:
    low = text.lower()
    return all(pat.search(low) is None for pat in forbidden)


def build_mixed_multihop_corpus(
    n_sequences: int = 768,
    seed: int = 2026223,
    two_hop_fraction: float = 0.62,
) -> list[dict[str, str]]:
    """Build `n_sequences` mixed 1-hop & multi-chain 2-hop calibration sequences on disjoint seeds.

    Key upgrades over v2.2.1:
      - `~62%` 2-hop sequences with 2-3 distractor relational chains in the same prefix so the
        model MUST perform genuine 2-hop attention composition (not shortcutting the sole entity).
      - Diverse relational templates, entity pools (40x32 names), and variable paragraph fillers.
      - Facts placed strictly BEFORE ~55-token neutral log boundary so 48-tok Local-Seam SWA has 0 answers.
    """
    rng = np.random.default_rng(seed)
    eval_prompts = build_heldout_eval_suite(50)
    forbidden = _build_forbidden_eval_regexes(eval_prompts)
    all_fillers = _CAL_DOC_PARAGRAPHS + _EXTRA_FILLERS
    items: list[dict[str, str]] = []

    for i in range(n_sequences):
        is_two_hop = (rng.random() < two_hop_fraction) if i >= 8 else (i % 2 == 0)
        seam_filler = _TRAIN_SEAM_FILLERS[i % len(_TRAIN_SEAM_FILLERS)]
        p_doc = all_fillers[i % len(all_fillers)].format(idx=40000 + i * 3)
        p_doc2 = all_fillers[(i + 2) % len(all_fillers)].format(idx=40000 + i * 3 + 1)

        if is_two_hop:
            n_chains = 2 if (i % 3 == 0) else 3
            fn_idx = rng.choice(len(_FIRST_NAMES), size=n_chains, replace=False)
            ln_idx = rng.choice(len(_LAST_NAMES), size=n_chains, replace=False)
            ent_idx = rng.choice(len(_ENTITY_ROOTS), size=n_chains, replace=False)
            kind_prefix, place_pool = _TARGET_KINDS_AND_PLACES[i % len(_TARGET_KINDS_AND_PLACES)]
            pl_idx = rng.choice(len(place_pool), size=n_chains, replace=False)

            domain_style = i % 4
            chains: list[tuple[str, str, str]] = []
            for c in range(n_chains):
                title = _ROLE_TITLES[(i + c) % len(_ROLE_TITLES)]
                person = f"{title} {_FIRST_NAMES[int(fn_idx[c])]} {_LAST_NAMES[int(ln_idx[c])]}"
                if domain_style == 0:
                    ent = f"Initiative {_ENTITY_ROOTS[int(ent_idx[c])]}-{(i + c) % 19 + 1}"
                elif domain_style == 1:
                    ent = f"Protocol {_ENTITY_ROOTS[int(ent_idx[c])]}-{(i + c) % 19 + 1}"
                elif domain_style == 2:
                    ent = f"Array {_ENTITY_ROOTS[int(ent_idx[c])]}-{(i + c) % 19 + 1}"
                else:
                    ent = f"Module {_ENTITY_ROOTS[int(ent_idx[c])]}-{(i + c) % 19 + 1}"
                place = f"{kind_prefix} {place_pool[int(pl_idx[c])]}".replace("Vault2", "Vault").replace("Gdansk2", "Gdansk").replace("Graz2", "Graz")
                chains.append((ent, person, place))

            target_idx = int(rng.integers(0, n_chains))
            t_ent, _, t_place = chains[target_idx]

            # Shuffle hop-1 statements and hop-2 statements independently to force true associative lookup
            hop1_order = rng.permutation(n_chains).tolist()
            hop2_order = rng.permutation(n_chains).tolist()
            if domain_style == 0:
                hop1_lines = [f"[LEADERSHIP LOG] {chains[k][0]} is coordinated by {chains[k][1]}." for k in hop1_order]
                hop2_lines = [f"[DEPLOYMENT LOG] {chains[k][1]} is stationed at {chains[k][2]}." for k in hop2_order]
                q_text = (
                    f"\n\nLookup: According to Operations Dossier D-{i + 1:04d}, at which site is the "
                    f"coordinator of {t_ent} stationed? Output ONLY the site name.\nValue:"
                )
            elif domain_style == 1:
                hop1_lines = [f"[OWNERSHIP RECORD] {chains[k][0]} is maintained by {chains[k][1]}." for k in hop1_order]
                hop2_lines = [f"[CLUSTER RECORD] {chains[k][1]} operates out of {chains[k][2]}." for k in hop2_order]
                q_text = (
                    f"\n\nLookup: From Operations Dossier D-{i + 1:04d}, where does the maintainer of "
                    f"{t_ent} operate? Output ONLY the exact location name.\nValue:"
                )
            elif domain_style == 2:
                hop1_lines = [f"[STEWARD ENTRY] {chains[k][0]} reports directly to {chains[k][1]}." for k in hop1_order]
                hop2_lines = [f"[POSTING ENTRY] {chains[k][1]} is assigned to {chains[k][2]}." for k in hop2_order]
                q_text = (
                    f"\n\nLookup: In Operations Dossier D-{i + 1:04d}, to which post is the steward of "
                    f"{t_ent} assigned? Output ONLY the exact post name.\nValue:"
                )
            else:
                hop1_lines = [f"[CUSTODY ENTRY] {chains[k][0]} is supervised by {chains[k][1]}." for k in hop1_order]
                hop2_lines = [f"[STATION ENTRY] {chains[k][1]} is based at {chains[k][2]}." for k in hop2_order]
                q_text = (
                    f"\n\nLookup: Based on Operations Dossier D-{i + 1:04d}, where is the supervisor of "
                    f"{t_ent} based? Output ONLY the exact location name.\nValue:"
                )

            prefix = (
                f"Operations Dossier D-{i + 1:04d}:\n"
                + "\n".join(hop1_lines)
                + f"\n\n{p_doc}\n\n"
                + "\n".join(hop2_lines)
                + f"\n\n{p_doc2}"
                + seam_filler
            )
            item = {"prefix_text": prefix, "query_text": q_text, "answer_text": t_place, "hop_type": "2hop"}
        else:
            # 1-hop with distractor fields in same sheet
            n_fields = 3
            entries: list[tuple[str, str]] = []
            for f_idx in range(n_fields):
                k1 = _TRAIN_KEY_PREFIXES[(i + f_idx * 5) % len(_TRAIN_KEY_PREFIXES)]
                k2 = _TRAIN_KEY_SUFFIXES[((i // 3) + f_idx * 3) % len(_TRAIN_KEY_SUFFIXES)]
                fname = f"{k1}_{k2}_{(i + f_idx) % 9 + 1}"
                kind = (i + f_idx) % 3
                if kind == 0:
                    c1 = chr(ord("A") + int(rng.integers(0, 26)))
                    c2 = chr(ord("A") + int(rng.integers(0, 26)))
                    num = int(rng.integers(625, 989))
                    w = _TRAIN_CODE_WORDS[int(rng.integers(0, len(_TRAIN_CODE_WORDS)))]
                    val = f"{c1}{c2}-{num}-{w}"
                elif kind == 1:
                    val = str(int(rng.integers(5100, 7299)))
                else:
                    num = int(rng.integers(105, 395))
                    unit = _TRAIN_UNITS[int(rng.integers(0, len(_TRAIN_UNITS)))]
                    val = f"{num}{unit}"
                entries.append((fname, val))
            t_field, t_val = entries[int(rng.integers(0, n_fields))]
            reg_lines = [f"REGISTERED FIELD: {fn} => {fv}" for fn, fv in entries]
            prefix = (
                f"Telemetry Sheet T-{i + 1:04d}:\n"
                f"{p_doc}\n\n"
                + "\n".join(reg_lines)
                + f"\n\n{p_doc2}"
                + seam_filler
            )
            q_text = (
                f"\n\nLookup: From Telemetry Sheet T-{i + 1:04d}, state the exact registered value "
                f"for {t_field}. Output ONLY the value.\nValue:"
            )
            item = {"prefix_text": prefix, "query_text": q_text, "answer_text": t_val, "hop_type": "1hop"}

        blob = item["prefix_text"] + " " + item["query_text"] + " " + item["answer_text"]
        assert _is_clean_of_eval(blob, forbidden), f"Eval leakage detected in train item {i}: {item['answer_text']}"
        items.append(item)
    return items


def collect_open_vocab_token_blocks(
    tokenizer: Any,
    *,
    target_tokens: int = 921_600,
    block_len: int = 512,
    seed: int = 2026223,
) -> list[list[int]]:
    """Harvest `>= target_tokens` diverse open-vocab token blocks of exact length `block_len`.

    Scans Python stdlib + site-packages (strictly excluding any `kvhawk` path and filtering out
    every chunk matching any held-out eval answer/entity) so there is zero network reliance and
    100% reproducible, strictly disjoint open-vocab coverage.
    """
    eval_prompts = build_heldout_eval_suite(50)
    forbidden = _build_forbidden_eval_regexes(eval_prompts)
    rng = np.random.default_rng(seed)

    search_roots: list[Path] = []
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    if stdlib.exists():
        search_roots.append(stdlib)
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        p = Path(sp)
        if p.exists():
            search_roots.append(p)

    candidate_files: list[Path] = []
    seen_real: set[Path] = set()
    for root in search_roots:
        for ext in ("*.py", "*.md", "*.rst", "*.txt"):
            for fp in sorted(root.rglob(ext)):
                low_s = str(fp).lower()
                if "kvhawk" in low_s or "__pycache__" in low_s or "test_v22" in low_s:
                    continue
                try:
                    rp = fp.resolve()
                    sz = rp.stat().st_size
                except OSError:
                    continue
                if rp in seen_real or sz < 800 or sz > 600_000:
                    continue
                seen_real.add(rp)
                candidate_files.append(rp)

    # Deterministic seeded shuffle across diverse modules/packages
    perm = rng.permutation(len(candidate_files)).tolist()
    n_target_blocks = math.ceil(target_tokens / block_len)
    bos_id = tokenizer.bos_token_id
    blocks: list[list[int]] = []
    buf: list[int] = []

    for idx in perm:
        if len(blocks) >= n_target_blocks:
            break
        fp = candidate_files[idx]
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) < 600 or not _is_clean_of_eval(txt, forbidden):
            continue
        # Cap per-file contribution to 4096 chars to maximize vocabulary & domain breadth
        snippet = txt[:4096]
        ids = tokenizer.encode(snippet, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        step_tok = block_len - (1 if bos_id is not None else 0)
        while len(buf) >= step_tok and len(blocks) < n_target_blocks:
            chunk = buf[:step_tok]
            buf = buf[step_tok:]
            blk = ([int(bos_id)] + chunk) if bos_id is not None else chunk
            blocks.append(blk[:block_len])

    # Fallback deterministic synthesis if disk corpus is ever tiny (e.g. stripped container)
    synth_i = 0
    all_fillers = _CAL_DOC_PARAGRAPHS + _EXTRA_FILLERS
    while len(blocks) < n_target_blocks:
        para = "\n\n".join(
            all_fillers[(synth_i + k) % len(all_fillers)].format(idx=90000 + synth_i * 4 + k)
            for k in range(6)
        )
        synth_i += 1
        if not _is_clean_of_eval(para, forbidden):
            continue
        ids = tokenizer.encode(para, add_special_tokens=False)
        buf.extend(ids)
        step_tok = block_len - (1 if bos_id is not None else 0)
        while len(buf) >= step_tok and len(blocks) < n_target_blocks:
            chunk = buf[:step_tok]
            buf = buf[step_tok:]
            blk = ([int(bos_id)] + chunk) if bos_id is not None else chunk
            blocks.append(blk[:block_len])

    return blocks[:n_target_blocks]


# ---------------------------------------------------------------------------
# 2. Batched Pre-RoPE Extraction into Disk-Backed `np.memmap` (`1M+` Tokens)
# ---------------------------------------------------------------------------


def _apply_proportional_rope_batch_np(k: np.ndarray, cos: np.ndarray, sin: np.ndarray, sign: float) -> np.ndarray:
    """Exact inverse/forward proportional RoPE on `(B, S, H, D)` using `(S, D)` cos/sin."""
    arr = np.asarray(k, dtype=np.float32)
    half = arr.shape[-1] // 2
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    c = cos[None, :, None, :half].astype(np.float32)
    s = (sin[None, :, None, :half] * float(sign)).astype(np.float32)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return np.concatenate([y1, y2], axis=-1)


def harvest_blocks_to_memmap(
    *,
    model: Any,
    global_layers: tuple[int, ...],
    blocks: list[list[int]],
    mmap_dir: Path,
    prefix: str,
    batch_size: int = 8,
    device: Any,
) -> tuple[np.memmap, np.memmap, int, int, int]:
    """Harvest exact Pre-RoPE Global KV for `len(blocks)` fixed-length blocks into `np.memmap`."""
    import torch
    from transformers.cache_utils import DynamicCache

    t0 = time.perf_counter()
    tm = _get_text_model(model)
    tc = tm.config
    n_blocks = len(blocks)
    block_len = len(blocks[0])
    total_tokens = n_blocks * block_len
    n_layers = len(global_layers)

    # Probe exact (H_kv, D_head) from block 0
    probe_inp = torch.tensor([blocks[0]], dtype=torch.long, device=device)
    probe_cache = DynamicCache(config=tc)
    with torch.inference_mode():
        probe_out = model(input_ids=probe_inp, past_key_values=probe_cache, use_cache=True)
        l0 = probe_out.past_key_values.layers[global_layers[0]]
        h_kv = int(l0.keys.shape[1])
        d_head = int(l0.keys.shape[3])
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=next(tm.parameters()).dtype, device=device)
        pos_ids = torch.arange(0, block_len, dtype=torch.long, device=device).unsqueeze(0)
        cos_t, sin_t = tm.rotary_emb(dummy_h, pos_ids, "full_attention")
        cos_np = cos_t[0].detach().float().cpu().numpy()
        sin_np = sin_t[0].detach().float().cpu().numpy()
    del probe_out, probe_cache

    mmap_dir.mkdir(parents=True, exist_ok=True)
    k_path = mmap_dir / f"{prefix}_ov_k.mmap"
    v_path = mmap_dir / f"{prefix}_ov_v.mmap"
    k_mm = np.memmap(k_path, dtype=np.float16, mode="w+", shape=(total_tokens, n_layers, h_kv, d_head))
    v_mm = np.memmap(v_path, dtype=np.float16, mode="w+", shape=(total_tokens, n_layers, h_kv, d_head))

    tok_cursor = 0
    for start in range(0, n_blocks, batch_size):
        batch = blocks[start : start + batch_size]
        bsz = len(batch)
        inp = torch.tensor(batch, dtype=torch.long, device=device)
        cache = DynamicCache(config=tc)
        with torch.inference_mode():
            out = model(input_ids=inp, past_key_values=cache, use_cache=True)
            for li_idx, li in enumerate(global_layers):
                lc = out.past_key_values.layers[li]
                # (B, H, S, D) -> (B, S, H, D)
                k_post = lc.keys.detach().float().permute(0, 2, 1, 3).cpu().numpy()
                v_val = lc.values.detach().float().permute(0, 2, 1, 3).cpu().numpy()
                k_pre = _apply_proportional_rope_batch_np(k_post, cos_np, sin_np, sign=-1.0)
                n_tok_b = bsz * block_len
                k_mm[tok_cursor : tok_cursor + n_tok_b, li_idx] = k_pre.reshape(n_tok_b, h_kv, d_head).astype(np.float16)
                v_mm[tok_cursor : tok_cursor + n_tok_b, li_idx] = v_val.reshape(n_tok_b, h_kv, d_head).astype(np.float16)
        tok_cursor += bsz * block_len
        del out, cache
        if (start // batch_size + 1) % 50 == 0 or start + bsz >= n_blocks:
            _log(f"  [{prefix} open-vocab mmap] {tok_cursor:,}/{total_tokens:,} tokens ({time.perf_counter() - t0:.1f}s)")

    k_mm.flush()
    v_mm.flush()
    return k_mm, v_mm, total_tokens, h_kv, d_head


# ---------------------------------------------------------------------------
# 3. Stage 0 Pre-Alignment (1M+ Tokens, Value-Weighted) + Stage 1/2 KL-Splice
# ---------------------------------------------------------------------------


def _compute_layer_stats_from_sources(
    global_layers: tuple[int, ...],
    cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    ov_k_mm: np.memmap | None = None,
    ov_v_mm: np.memmap | None = None,
    max_ov_sample: int = 65536,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Assemble representative calibration arrays `(N, H, D)` for clean spoke stat initialization."""
    out_k: dict[int, np.ndarray] = {}
    out_v: dict[int, np.ndarray] = {}
    ov_step = max(1, (ov_k_mm.shape[0] // max_ov_sample)) if ov_k_mm is not None else 1
    for idx, li in enumerate(global_layers):
        k_parts = [x[li][0] for x in cal_prerope]
        v_parts = [x[li][1] for x in cal_prerope]
        if ov_k_mm is not None and ov_v_mm is not None:
            k_parts.append(np.asarray(ov_k_mm[::ov_step, idx]))
            v_parts.append(np.asarray(ov_v_mm[::ov_step, idx]))
        out_k[li] = np.concatenate(k_parts, axis=0)
        out_v[li] = np.concatenate(v_parts, axis=0)
    return out_k, out_v


def prealign_spokes_stage0_1m(
    *,
    direction_name: str,
    donor_spoke: Any,
    target_spoke: Any,
    donor_globals: tuple[int, ...],
    target_globals: tuple[int, ...],
    donor_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    donor_ov_k_mm: np.memmap | None,
    donor_ov_v_mm: np.memmap | None,
    target_ov_k_mm: np.memmap | None,
    target_ov_v_mm: np.memmap | None,
    donor_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    target_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    steps: int = 1200,
    batch_tokens: int = 4096,
    superbatch_tokens: int = 65536,
    steps_per_superbatch: int = 40,
    lambda_cos_k: float = 1.0,
    lambda_cos_v: float = 2.5,
    lr: float = 2.0e-3,
    device: Any,
    seed: int = 2026223,
) -> dict[str, float]:
    """Stage 0: Scaled 1M+ token Cross-Band MLP pre-alignment with Value-Weighted Cosine Loss.

    Streams `65K`-token superbatches from disk-backed `np.memmap` (+ retrieval calibration pool)
    onto GPU so all `1M+` tokens are visited with `< 1.5 GiB` extra VRAM and `< 4 GB` CPU RAM.
    """
    import torch
    import torch.nn.functional as F

    assert lambda_cos_v >= 2.0 * lambda_cos_k, "v2.2.3 requires lambda_cos_v >= 2.0 * lambda_cos_k"
    t0 = time.perf_counter()
    donor_spoke.to(device).train()
    target_spoke.to(device).train()

    # Keep retrieval calibration tokens resident on GPU (~210K tokens ~ 0.6 GB E2B / 1.5 GB E4B?
    # Keep retrieval pool on CPU numpy and mix into each superbatch to minimize VRAM alongside E4B!)
    d_cal_k = {li: np.concatenate([x[li][0] for x in donor_cal_prerope], axis=0) for li in donor_globals}
    d_cal_v = {li: np.concatenate([x[li][1] for x in donor_cal_prerope], axis=0) for li in donor_globals}
    t_cal_k = {li: np.concatenate([x[li][0] for x in target_cal_prerope], axis=0) for li in target_globals}
    t_cal_v = {li: np.concatenate([x[li][1] for x in target_cal_prerope], axis=0) for li in target_globals}
    n_cal_tok = int(next(iter(d_cal_k.values())).shape[0])
    n_ov_tok = int(donor_ov_k_mm.shape[0]) if donor_ov_k_mm is not None else 0
    total_pool_tokens = n_cal_tok + n_ov_tok

    params = donor_spoke.write_parameters() + target_spoke.read_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    def _load_superbatch() -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        # 25% retrieval tokens + 75% contiguous open-vocab block draws across the 1M+ corpus
        n_c = min(n_cal_tok, superbatch_tokens // 4 if n_ov_tok > 0 else superbatch_tokens)
        c_idx = rng.integers(0, n_cal_tok, size=n_c)
        dk_sb = {li: d_cal_k[li][c_idx] for li in donor_globals}
        dv_sb = {li: d_cal_v[li][c_idx] for li in donor_globals}
        tk_sb = {li: t_cal_k[li][c_idx] for li in target_globals}
        tv_sb = {li: t_cal_v[li][c_idx] for li in target_globals}

        if n_ov_tok > 0 and donor_ov_k_mm is not None and target_ov_k_mm is not None:
            n_o = superbatch_tokens - n_c
            # Sample contiguous 512-token spans so memmap disk reads are purely sequential
            span = min(512, n_ov_tok)
            n_spans = max(1, n_o // span)
            starts = rng.integers(0, max(1, n_ov_tok - span + 1), size=n_spans)
            ov_slices_d_k = []
            ov_slices_d_v = []
            ov_slices_t_k = []
            ov_slices_t_v = []
            for st in starts:
                ov_slices_d_k.append(np.asarray(donor_ov_k_mm[st : st + span]))
                ov_slices_d_v.append(np.asarray(donor_ov_v_mm[st : st + span]))
                ov_slices_t_k.append(np.asarray(target_ov_k_mm[st : st + span]))
                ov_slices_t_v.append(np.asarray(target_ov_v_mm[st : st + span]))
            cat_dk = np.concatenate(ov_slices_d_k, axis=0)
            cat_dv = np.concatenate(ov_slices_d_v, axis=0)
            cat_tk = np.concatenate(ov_slices_t_k, axis=0)
            cat_tv = np.concatenate(ov_slices_t_v, axis=0)
            for idx, li in enumerate(donor_globals):
                dk_sb[li] = np.concatenate([dk_sb[li], cat_dk[:, idx]], axis=0)
                dv_sb[li] = np.concatenate([dv_sb[li], cat_dv[:, idx]], axis=0)
            for idx, li in enumerate(target_globals):
                tk_sb[li] = np.concatenate([tk_sb[li], cat_tk[:, idx]], axis=0)
                tv_sb[li] = np.concatenate([tv_sb[li], cat_tv[:, idx]], axis=0)

        return (
            {li: torch.from_numpy(dk_sb[li]).to(device) for li in donor_globals},
            {li: torch.from_numpy(dv_sb[li]).to(device) for li in donor_globals},
            {li: torch.from_numpy(tk_sb[li]).to(device) for li in target_globals},
            {li: torch.from_numpy(tv_sb[li]).to(device) for li in target_globals},
        )

    sb_dk, sb_dv, sb_tk, sb_tv = _load_superbatch()
    sb_len = int(next(iter(sb_dk.values())).shape[0])
    gen = torch.Generator(device=device).manual_seed(seed)

    last_cos_k = 0.0
    last_cos_v = 0.0
    for step in range(1, steps + 1):
        if step > 1 and (step - 1) % steps_per_superbatch == 0:
            del sb_dk, sb_dv, sb_tk, sb_tv
            sb_dk, sb_dv, sb_tk, sb_tv = _load_superbatch()
            sb_len = int(next(iter(sb_dk.values())).shape[0])

        prog = (step - 1) / max(steps - 1, 1)
        cur_lr = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, sb_len, (min(batch_tokens, sb_len),), generator=gen, device=device)
        donor_b = {li: (sb_dk[li][idx].float(), sb_dv[li][idx].float()) for li in donor_globals}
        use_3bit = step > int(steps * 0.68) and (step % 4 != 0)
        can_b = donor_spoke.write_to_canonical(donor_b, quantize_3bit_ste=use_3bit)
        tgt_hat = target_spoke.read_from_canonical(can_b)

        loss = torch.zeros((), device=device, dtype=torch.float32)
        ck_sum = 0.0
        cv_sum = 0.0
        for li in target_globals:
            kh, vh = tgt_hat[li]
            kr = sb_tk[li][idx].float()
            vr = sb_tv[li][idx].float()
            b_n = kh.shape[0]
            cos_k = F.cosine_similarity(kh.reshape(b_n, -1), kr.reshape(b_n, -1), dim=-1).mean()
            cos_v = F.cosine_similarity(vh.reshape(b_n, -1), vr.reshape(b_n, -1), dim=-1).mean()
            mse_k = F.mse_loss(kh, kr) / (kr.var() + 1e-5)
            mse_v = F.mse_loss(vh, vr) / (vr.var() + 1e-5)
            loss = loss + lambda_cos_k * (1.0 - cos_k) + lambda_cos_v * (1.0 - cos_v) + 0.5 * mse_k + 1.25 * mse_v
            ck_sum += float(cos_k.item())
            cv_sum += float(cos_v.item())
        loss = loss / float(len(target_globals))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_cos_k = ck_sum / float(len(target_globals))
        last_cos_v = cv_sum / float(len(target_globals))

        if step == 1 or step % 300 == 0 or step == steps:
            _log(
                f"  [{direction_name} Stage0] step {step:4d}/{steps} | "
                f"cosK={last_cos_k:.4f} cosV={last_cos_v:.4f} | lr={cur_lr:.2e} ({time.perf_counter() - t0:.1f}s)"
            )

    del sb_dk, sb_dv, sb_tk, sb_tv, d_cal_k, d_cal_v, t_cal_k, t_cal_v
    torch.cuda.empty_cache()

    # Measure held-out generalization cosine immediately after Stage 0
    ho_cos_k = 0.0
    ho_cos_v = 0.0
    if donor_eval_prerope and target_eval_prerope:
        donor_spoke.eval()
        target_spoke.eval()
        ck_ho: list[float] = []
        cv_ho: list[float] = []
        with torch.inference_mode():
            for pi in range(min(20, len(donor_eval_prerope))):
                dt = {
                    li: (
                        torch.from_numpy(donor_eval_prerope[pi][li][0].astype(np.float32)).to(device),
                        torch.from_numpy(donor_eval_prerope[pi][li][1].astype(np.float32)).to(device),
                    )
                    for li in donor_globals
                }
                rec = target_spoke.read_from_canonical(donor_spoke.write_to_canonical(dt, quantize_3bit_ste=False))
                for li in target_globals:
                    ck_ho.append(_cosine_fidelity(rec[li][0].cpu().numpy(), target_eval_prerope[pi][li][0]))
                    cv_ho.append(_cosine_fidelity(rec[li][1].cpu().numpy(), target_eval_prerope[pi][li][1]))
        ho_cos_k = float(np.mean(ck_ho))
        ho_cos_v = float(np.mean(cv_ho))

    elapsed = time.perf_counter() - t0
    _log(
        f"[{direction_name}] Stage 0 Complete ({steps} steps, pool={total_pool_tokens:,} toks, {elapsed:.1f}s): "
        f"train cosK={last_cos_k:.4f}, cosV={last_cos_v:.4f} | held-out cosK={ho_cos_k:.4f}, cosV={ho_cos_v:.4f}"
    )
    return {
        "stage0_steps": steps,
        "stage0_pool_tokens": total_pool_tokens,
        "stage0_retrieval_tokens": n_cal_tok,
        "stage0_open_vocab_tokens": n_ov_tok,
        "stage0_time_s": round(elapsed, 2),
        "stage0_train_cos_k": round(last_cos_k, 4),
        "stage0_train_cos_v": round(last_cos_v, 4),
        "stage0_heldout_cos_k": round(ho_cos_k, 4),
        "stage0_heldout_cos_v": round(ho_cos_v, 4),
    }


def train_direction_kl_splice_v223(
    *,
    direction_name: str,
    target_model: Any,
    target_adapter: Gemma4KVSharingSpliceAdapter,
    donor_globals: tuple[int, ...],
    target_globals: tuple[int, ...],
    donor_spoke: Any,
    target_spoke: Any,
    cal_prefix_ids: list[list[int]],
    cal_query_ids: list[list[int]],
    cal_answer_ids: list[list[int]],
    donor_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_seam_swa: list[tuple[int, dict[int, tuple[np.ndarray, np.ndarray]]]],
    donor_ov_k_mm: np.memmap | None,
    donor_ov_v_mm: np.memmap | None,
    target_ov_k_mm: np.memmap | None,
    target_ov_v_mm: np.memmap | None,
    donor_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    target_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] | None = None,
    stage0_steps: int,
    total_steps: int,
    bf16_steps: int,
    grad_accum: int,
    lr: float,
    answer_kl_weight: float,
    lambda_cos_k: float,
    lambda_cos_v: float,
    device: Any,
    seed: int = 2026223,
) -> dict[str, Any]:
    """End-to-end mixed 1-hop/2-hop L_KL-splice + open-vocab Value-Weighted Cosine Anchor."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    assert lambda_cos_v >= 2.0 * lambda_cos_k, "v2.2.3 requires lambda_cos_v >= 2.0 * lambda_cos_k"
    t0 = time.perf_counter()
    tm = _get_text_model(target_model)
    tc = tm.config
    model_dtype = next(tm.parameters()).dtype
    global_set = set(target_globals)

    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    stage0_stats = prealign_spokes_stage0_1m(
        direction_name=direction_name,
        donor_spoke=donor_spoke,
        target_spoke=target_spoke,
        donor_globals=donor_globals,
        target_globals=target_globals,
        donor_cal_prerope=donor_cal_prerope,
        target_cal_prerope=target_cal_prerope,
        donor_ov_k_mm=donor_ov_k_mm,
        donor_ov_v_mm=donor_ov_v_mm,
        target_ov_k_mm=target_ov_k_mm,
        target_ov_v_mm=target_ov_v_mm,
        donor_eval_prerope=donor_eval_prerope,
        target_eval_prerope=target_eval_prerope,
        steps=stage0_steps,
        lambda_cos_k=lambda_cos_k,
        lambda_cos_v=lambda_cos_v,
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

    n_ov_tok = int(donor_ov_k_mm.shape[0]) if donor_ov_k_mm is not None else 0
    history: list[dict[str, float]] = []

    for step in range(1, total_steps + 1):
        if step <= 15:
            cur_lr = lr * (step / 15.0)
        else:
            prog = (step - 15) / max(total_steps - 15, 1)
            cur_lr = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        in_qat_phase = step > bf16_steps
        optimizer.zero_grad(set_to_none=True)
        step_ans_kl = 0.0
        step_all_kl = 0.0
        step_cos_k = 0.0
        step_cos_v = 0.0

        for mb in range(grad_accum):
            si = _next_idx()
            p_ids = cal_prefix_ids[si]
            q_ids = cal_query_ids[si]
            a_ids = cal_answer_ids[si]
            c_ids = q_ids + a_ids[:-1] if len(a_ids) > 1 else list(q_ids)
            l_p = len(p_ids)
            l_q = len(q_ids)
            l_c = len(c_ids)
            seam, swa_map = target_seam_swa[si]

            # 1. Native teacher probs (no grad)
            full_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                nat_out = target_model(input_ids=full_t, use_cache=False)
                teacher_probs = F.softmax(nat_out.logits[0, l_p : l_p + l_c, :].float(), dim=-1)
                del nat_out

            # 2. Donor Pre-RoPE -> CrossBand Write -> (.kvlight BF16 or 3-bit STE) -> CrossBand Read
            use_3bit = in_qat_phase and (mb != 0)
            donor_t = {
                li: (
                    torch.from_numpy(donor_cal_prerope[si][li][0].astype(np.float32)).to(device),
                    torch.from_numpy(donor_cal_prerope[si][li][1].astype(np.float32)).to(device),
                )
                for li in donor_globals
            }
            can_bands = donor_spoke.write_to_canonical(donor_t, quantize_3bit_ste=use_3bit)
            tgt_hat = target_spoke.read_from_canonical(can_bands)

            # 3. Value-Weighted Pre-RoPE Cosine Anchor on retrieval sequence
            cos_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
            ck_mb = 0.0
            cv_mb = 0.0
            for li in target_globals:
                k_hat, v_hat = tgt_hat[li]
                k_ref = torch.from_numpy(target_cal_prerope[si][li][0].astype(np.float32)).to(device)
                v_ref = torch.from_numpy(target_cal_prerope[si][li][1].astype(np.float32)).to(device)
                cos_k = F.cosine_similarity(k_hat.reshape(l_p, -1), k_ref.reshape(l_p, -1), dim=-1).mean()
                cos_v = F.cosine_similarity(v_hat.reshape(l_p, -1), v_ref.reshape(l_p, -1), dim=-1).mean()
                cos_loss_acc = cos_loss_acc + lambda_cos_k * (1.0 - cos_k) + lambda_cos_v * (1.0 - cos_v)
                ck_mb += float(cos_k.item())
                cv_mb += float(cos_v.item())
            cos_loss = cos_loss_acc / float(len(target_globals))

            # 4. TargetRoPE & splice into Hybrid DynamicCache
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
            tok_kl = F.kl_div(spliced_log_probs, teacher_probs, reduction="none").sum(dim=-1)
            ans_start = max(0, l_q - 1)
            weights = torch.ones(l_c, device=device, dtype=torch.float32)
            weights[ans_start:] = float(answer_kl_weight)
            kl_loss = (tok_kl * weights).sum() / weights.sum()
            ans_kl_val = float(tok_kl[ans_start:].mean().item())
            all_kl_val = float(tok_kl.mean().item())

            loss = (kl_loss + cos_loss) / float(grad_accum)
            loss.backward()

            step_ans_kl += ans_kl_val / float(grad_accum)
            step_all_kl += all_kl_val / float(grad_accum)
            step_cos_k += (ck_mb / float(len(target_globals))) / float(grad_accum)
            step_cos_v += (cv_mb / float(len(target_globals))) / float(grad_accum)

            del spliced_out, hybrid_cache, phys_kv, teacher_probs, spliced_log_probs, tok_kl

        # 6. Continuous 1M+ Open-Vocab Manifold Anchor (fast MLP-only step, zero LLM pass!)
        if n_ov_tok >= 512 and donor_ov_k_mm is not None and target_ov_k_mm is not None:
            ov_bs = 1024
            st1 = int(rng.integers(0, max(1, n_ov_tok - 512 + 1)))
            st2 = int(rng.integers(0, max(1, n_ov_tok - 512 + 1)))
            d_k_sl = np.concatenate([np.asarray(donor_ov_k_mm[st1 : st1 + 512]), np.asarray(donor_ov_k_mm[st2 : st2 + 512])], axis=0)
            d_v_sl = np.concatenate([np.asarray(donor_ov_v_mm[st1 : st1 + 512]), np.asarray(donor_ov_v_mm[st2 : st2 + 512])], axis=0)
            t_k_sl = np.concatenate([np.asarray(target_ov_k_mm[st1 : st1 + 512]), np.asarray(target_ov_k_mm[st2 : st2 + 512])], axis=0)
            t_v_sl = np.concatenate([np.asarray(target_ov_v_mm[st1 : st1 + 512]), np.asarray(target_ov_v_mm[st2 : st2 + 512])], axis=0)

            ov_d = {
                li: (
                    torch.from_numpy(d_k_sl[:, idx]).float().to(device),
                    torch.from_numpy(d_v_sl[:, idx]).float().to(device),
                )
                for idx, li in enumerate(donor_globals)
            }
            ov_can = donor_spoke.write_to_canonical(ov_d, quantize_3bit_ste=in_qat_phase)
            ov_hat = target_spoke.read_from_canonical(ov_can)
            ov_loss = torch.zeros((), device=device, dtype=torch.float32)
            for idx, li in enumerate(target_globals):
                kh, vh = ov_hat[li]
                kr = torch.from_numpy(t_k_sl[:, idx]).float().to(device)
                vr = torch.from_numpy(t_v_sl[:, idx]).float().to(device)
                ck_o = 1.0 - F.cosine_similarity(kh.reshape(ov_bs, -1), kr.reshape(ov_bs, -1), dim=-1).mean()
                cv_o = 1.0 - F.cosine_similarity(vh.reshape(ov_bs, -1), vr.reshape(ov_bs, -1), dim=-1).mean()
                mv_o = F.mse_loss(vh, vr) / (vr.var() + 1e-5)
                ov_loss = ov_loss + 0.5 * (lambda_cos_k * ck_o + lambda_cos_v * cv_o) + 0.5 * mv_o
            (ov_loss / float(len(target_globals))).backward()

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step == 1 or step % 40 == 0 or step == bf16_steps or step == total_steps:
            phase_tag = "3bit-STE" if in_qat_phase else "BF16"
            _log(
                f"  [{direction_name}] step {step:3d}/{total_steps} ({phase_tag}) | "
                f"ans_KL={step_ans_kl:.4f} | all_KL={step_all_kl:.4f} | "
                f"cosK={step_cos_k:.4f} cosV={step_cos_v:.4f} | lr={cur_lr:.2e} | elapsed={time.perf_counter() - t0:.1f}s"
            )
            history.append(
                {
                    "step": float(step),
                    "ans_kl": round(step_ans_kl, 4),
                    "all_kl": round(step_all_kl, 4),
                    "cos_k": round(step_cos_k, 4),
                    "cos_v": round(step_cos_v, 4),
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
        "lambda_cos_k": lambda_cos_k,
        "lambda_cos_v": lambda_cos_v,
        "final_ans_kl": round(history[-1]["ans_kl"], 4) if history else 0.0,
        "final_all_kl": round(history[-1]["all_kl"], 4) if history else 0.0,
        "final_train_cos_k": round(history[-1]["cos_k"], 4) if history else 0.0,
        "final_train_cos_v": round(history[-1]["cos_v"], 4) if history else 0.0,
        "train_time_s": round(train_s, 2),
        "history": history,
    }


# ---------------------------------------------------------------------------
# 4. Synthetic CPU Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run() -> dict[str, Any]:
    """Verify ZERO_TORCH_OK, < 15 MB CrossBand FP16 budget, strict disjointness, 3-bit STE & Cross-Band grad flow."""
    import torch
    import torch.nn.functional as F

    _log("=== KVHawk v2.2.3 Stage 1a-v3: SYNTHETIC CPU DRY-RUN ===")
    t0 = time.perf_counter()
    assert _TORCH_PRELOADED or _ZERO_TORCH_AFTER_LIGHT_IMPORT, (
        "kvhawk.light must remain ZERO_TORCH_OK on import!"
    )

    # 1. Verify strict disjointness of mixed 768-seq multi-hop corpus & held-out N=50 eval
    cal_items = build_mixed_multihop_corpus(768)
    eval_prompts = build_heldout_eval_suite(50)
    assert len(cal_items) == 768 and len(eval_prompts) == 50
    n_2hop = sum(1 for x in cal_items if x["hop_type"] == "2hop")
    assert n_2hop >= 400, f"Expected >= 400 2-hop items, got {n_2hop}"
    forbidden = _build_forbidden_eval_regexes(eval_prompts)
    cal_blob = "\n".join(x["prefix_text"] + " " + x["query_text"] + " " + x["answer_text"] for x in cal_items)
    assert _is_clean_of_eval(cal_blob, forbidden), "Leakage found in mixed multihop corpus!"

    # 2. Instantiate E2B & E4B CrossBandResidualMLPSpoke and audit strict < 15.0 MB FP16 budget
    e2b_cfg = CrossBandMLPSpokeConfig(
        model_id="google/gemma-4-E2B-it",
        global_layer_indices=(4, 9, 14),
        band_to_write_layer={0: 4, 1: 9, 2: 14},
        layer_to_read_band={4: 0, 9: 1, 14: 2},
        num_kv_heads=1,
        head_dim=512,
    )
    e4b_cfg = CrossBandMLPSpokeConfig(
        model_id="google/gemma-4-E4B-it",
        global_layer_indices=(5, 11, 17, 23),
        band_to_write_layer={0: 5, 1: 17, 2: 23},
        layer_to_read_band={5: 0, 11: 1, 17: 1, 23: 2},
        num_kv_heads=2,
        head_dim=512,
    )
    e2b_spoke = CrossBandResidualMLPSpoke(e2b_cfg)
    e4b_spoke = CrossBandResidualMLPSpoke(e4b_cfg)
    e2b_audit = e2b_spoke.audit_budget()
    e4b_audit = e4b_spoke.audit_budget()
    assert e2b_audit["within_budget"] and e2b_audit["fp16_mb"] < 15.0
    assert e4b_audit["within_budget"] and e4b_audit["fp16_mb"] < 15.0

    # 3. Verify 3-bit STE parity + Cross-Band mixing necessity on synthetic 2-hop cross-band signal
    torch.manual_seed(223)
    x_test = torch.randn(1, 32, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM, requires_grad=True)
    x_ste = unit_sphere_3bit_ste(x_test)
    packed, lg, mu = pack_unit_sphere_3bit(x_test.detach().numpy())
    x_np = unpack_unit_sphere_3bit(packed, lg, mu)
    ste_parity_err = float(np.max(np.abs(x_ste.detach().numpy() - x_np)))
    assert ste_parity_err < 1e-4

    # Construct synthetic problem where E2B L14 V requires E4B L5 + L11 + L23 (cross-band!)
    s_len = 32
    z0 = torch.randn(s_len, 64)
    z1 = torch.randn(s_len, 64)
    z2 = torch.randn(s_len, 64)
    w0 = torch.randn(64, 1024) / 8.0
    w1 = torch.randn(64, 1024) / 8.0
    w2 = torch.randn(64, 1024) / 8.0
    e4b_k = {
        5: torch.tanh(z0 @ w0).reshape(s_len, 2, 512),
        11: torch.tanh(z1 @ w1).reshape(s_len, 2, 512),
        17: torch.tanh(z1 @ w1).reshape(s_len, 2, 512),
        23: torch.tanh(z2 @ w2).reshape(s_len, 2, 512),
    }
    e4b_v = {
        5: torch.sin(z0 @ w0).reshape(s_len, 2, 512),
        11: torch.sin(z1 @ w1).reshape(s_len, 2, 512),
        17: torch.sin(z1 @ w1).reshape(s_len, 2, 512),
        23: torch.sin(z2 @ w2).reshape(s_len, 2, 512),
    }
    w_e2b = torch.randn(64, 512) / 8.0
    e2b_k = {4: (z0 @ w_e2b).reshape(s_len, 1, 512), 9: (z1 @ w_e2b).reshape(s_len, 1, 512), 14: ((z0 + z1 + z2) @ w_e2b).reshape(s_len, 1, 512)}
    # Target E2B L14 V explicitly depends on shallow band 0 + donor L11 + band 2!
    e2b_v = {4: (z0 @ w_e2b).reshape(s_len, 1, 512), 9: (z1 @ w_e2b).reshape(s_len, 1, 512), 14: ((0.5 * z0 + 0.4 * z1 + 0.5 * z2) @ w_e2b).reshape(s_len, 1, 512)}

    e4b_spoke.init_stats_from_numpy({l: e4b_k[l].numpy() for l in (5, 11, 17, 23)}, {l: e4b_v[l].numpy() for l in (5, 11, 17, 23)})
    e2b_spoke.init_stats_from_numpy({l: e2b_k[l].numpy() for l in (4, 9, 14)}, {l: e2b_v[l].numpy() for l in (4, 9, 14)})

    opt = torch.optim.AdamW(e4b_spoke.write_parameters() + e2b_spoke.read_parameters(), lr=4e-3)
    losses: list[float] = []
    cosv_hist: list[float] = []
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        can = e4b_spoke.write_to_canonical({l: (e4b_k[l], e4b_v[l]) for l in (5, 11, 17, 23)}, quantize_3bit_ste=True)
        rec = e2b_spoke.read_from_canonical(can)
        ck = 1.0 - F.cosine_similarity(rec[14][0].reshape(s_len, 512), e2b_k[14].reshape(s_len, 512), dim=-1).mean()
        cv_sim = F.cosine_similarity(rec[14][1].reshape(s_len, 512), e2b_v[14].reshape(s_len, 512), dim=-1).mean()
        loss = 1.0 * ck + 2.5 * (1.0 - cv_sim) + F.mse_loss(rec[14][1], e2b_v[14])
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        cosv_hist.append(float(cv_sim.item()))

    assert losses[-1] < losses[0] * 0.45, f"Expected cross-band loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert cosv_hist[-1] > 0.70, f"Expected cross-band V cosine > 0.70, got {cosv_hist[-1]:.4f}"

    # Verify save/load FP16 state dict roundtrip
    sd_payload = e4b_spoke.export_fp16_state_dict()
    assert sd_payload["schema"] == "kvhawk.kvkey_crossband_mlp/v1.0"
    e4b_reloaded = CrossBandResidualMLPSpoke(CrossBandMLPSpokeConfig.from_dict(sd_payload["config"]))
    e4b_reloaded.load_fp16_state_dict(sd_payload)

    report = {
        "mode": "synthetic_dry_run",
        "zero_torch_ok_on_kvhawk_light": _ZERO_TORCH_AFTER_LIGHT_IMPORT,
        "mixed_cal_sequences": len(cal_items),
        "mixed_cal_2hop_count": n_2hop,
        "e2b_kvkey_audit": e2b_audit,
        "e4b_kvkey_audit": e4b_audit,
        "ste_3bit_vs_spec_max_err": round(ste_parity_err, 8),
        "crossband_loss_start": round(losses[0], 4),
        "crossband_loss_end": round(losses[-1], 4),
        "crossband_l14_v_cos_end": round(cosv_hist[-1], 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "status": "SYNTHETIC_DRY_RUN_PASS",
    }
    _log(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# 5. Live Pure BF16 GPU Execution (L4 > A100 > G4, <= 7.00 CU)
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
            hits_1h = sum(1 for r in records if r["hop_type"] == "1hop" and r["exact_match"])
            n_1h = sum(1 for r in records if r["hop_type"] == "1hop")
            hits_2h = sum(1 for r in records if r["hop_type"] == "2hop" and r["exact_match"])
            n_2h = sum(1 for r in records if r["hop_type"] == "2hop")
            hits_so_far = sum(1 for r in records if r["exact_match"])
            _log(
                f"  [{direction_name} {tag}] {pi + 1}/{len(eval_prompts)} -> "
                f"{hits_so_far}/{pi + 1} EM (1hop {hits_1h}/{max(n_1h, 1)}, 2hop {hits_2h}/{max(n_2h, 1)})"
            )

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
            "hop_type": r["hop_type"],
            "expected": r["expected"],
            "prediction": r["prediction"],
            "exact_match": r["exact_match"],
            "nll": round(r["answer_first_tok_nll"], 4),
        }
        for r in records[:4] + records[25:29]
    ]
    return summary


def run_live_gpu(
    *,
    e2b_model_id: str,
    e4b_model_id: str,
    n_cal: int,
    open_vocab_tokens: int,
    n_eval: int,
    seam_tokens: int,
    stage0_steps: int,
    total_steps: int,
    bf16_steps: int,
    grad_accum: int,
    lr: float,
    answer_kl_weight: float,
    lambda_cos_k: float,
    lambda_cos_v: float,
    hidden_dim: int,
    skip_rank: int,
    mix_rank: int,
    cross_kv_mix_rank: int,
    harvest_batch_size: int,
    mmap_dir: Path,
    output_json: Path,
    output_md: Path,
    checkpoint_path: Path | None,
) -> dict[str, Any]:
    import torch
    from transformers.cache_utils import DynamicCache

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    _log(f"=== KVHawk v2.2.3 Stage 1a-v3 Live GPU Run on {gpu_name} ===")

    cal_items = build_mixed_multihop_corpus(n_cal)
    eval_prompts = build_heldout_eval_suite(n_eval)
    forbidden = _build_forbidden_eval_regexes(eval_prompts)
    cal_blob = "\n".join(x["prefix_text"] + " " + x["query_text"] + " " + x["answer_text"] for x in cal_items)
    assert _is_clean_of_eval(cal_blob, forbidden), "Leakage in retrieval calibration corpus!"

    # ------------------------------------------------------------------
    # PHASE 1: Load Pure BF16 E2B -> Harvest Cal + 1M Open-Vocab + Eval
    # ------------------------------------------------------------------
    model_e2b, tok_e2b, adapter_e2b, meta_e2b = _load_gemma4_bf16(e2b_model_id, device)
    e2b_globals = tuple(meta_e2b["physical_global_layers"])
    torch.cuda.reset_peak_memory_stats(device)

    _log(f"[Phase 1] Harvesting E2B mixed 1-hop/2-hop calibration Pre-RoPE KV ({n_cal} seqs)...")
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
        if (si + 1) % 128 == 0 or si + 1 == n_cal:
            _log(f"  [E2B cal] {si + 1}/{n_cal} seqs ({total_cal_tokens:,} prefix tokens)")

    _log(f"[Phase 1] Collecting >= {open_vocab_tokens:,} open-vocab 512-tok blocks (strictly scrubbed)...")
    ov_blocks = collect_open_vocab_token_blocks(tok_e2b, target_tokens=open_vocab_tokens, block_len=512)
    e2b_ov_k_mm, e2b_ov_v_mm, total_ov_tokens, e2b_h_kv, e2b_d_head = harvest_blocks_to_memmap(
        model=model_e2b,
        global_layers=e2b_globals,
        blocks=ov_blocks,
        mmap_dir=mmap_dir,
        prefix="e2b",
        batch_size=harvest_batch_size,
        device=device,
    )
    total_train_tokens = total_cal_tokens + total_ov_tokens
    _log(f"[Phase 1] Total diverse training tokens: {total_train_tokens:,} (cal={total_cal_tokens:,} + open_vocab={total_ov_tokens:,})")

    # Quick parity check between batched memmap harvest & single-sequence harvest on block 0
    probe_single, _ = _extract_global_prerope_kv(
        model_e2b, adapter_e2b, e2b_globals, torch.tensor([ov_blocks[0]], dtype=torch.long, device=device)
    )
    batch_parity_err = float(
        np.max(np.abs(np.asarray(e2b_ov_k_mm[:512, 0], dtype=np.float32) - probe_single[e2b_globals[0]][0].astype(np.float32)))
    )
    _log(f"  [E2B batch vs single RoPE parity] max_err={batch_parity_err:.2e}")
    assert batch_parity_err < 1e-2, f"Batched harvest mismatch: {batch_parity_err}"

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
    _log(
        f"[Phase 1] E2B Native BF16 Ceiling: {e2b_native_summary['accuracy_pct']:.2f}% "
        f"(1hop {e2b_native_summary['1hop_pct']:.1f}%, 2hop {e2b_native_summary['2hop_pct']:.1f}%)"
    )

    _log("[Phase 1] Pre-harvesting E2B SWA local-seam states...")
    e2b_seam_swa = _harvest_seam_swa_states(model_e2b, adapter_e2b, e2b_globals, cal_prefix_ids, seam_tokens, device)
    e2b_harvest_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    del model_e2b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 2: Load Pure BF16 E4B -> Harvest Cal/1M/Eval + Train & Eval E2B -> E4B
    # ------------------------------------------------------------------
    model_e4b, tok_e4b, adapter_e4b, meta_e4b = _load_gemma4_bf16(e4b_model_id, device)
    e4b_globals = tuple(meta_e4b["physical_global_layers"])
    torch.cuda.reset_peak_memory_stats(device)

    _log(f"[Phase 2] Harvesting E4B mixed 1-hop/2-hop calibration Pre-RoPE KV ({n_cal} seqs)...")
    e4b_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for si, p_ids in enumerate(cal_prefix_ids):
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        prerope, _ = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, inp)
        e4b_cal_prerope.append(prerope)
        if (si + 1) % 128 == 0 or si + 1 == n_cal:
            _log(f"  [E4B cal] {si + 1}/{n_cal} seqs")

    e4b_ov_k_mm, e4b_ov_v_mm, _, e4b_h_kv, e4b_d_head = harvest_blocks_to_memmap(
        model=model_e4b,
        global_layers=e4b_globals,
        blocks=ov_blocks,
        mmap_dir=mmap_dir,
        prefix="e4b",
        batch_size=harvest_batch_size,
        device=device,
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
    _log(
        f"[Phase 2] E4B Native BF16 Ceiling: {e4b_native_summary['accuracy_pct']:.2f}% "
        f"(1hop {e4b_native_summary['1hop_pct']:.1f}%, 2hop {e4b_native_summary['2hop_pct']:.1f}%)"
    )

    e4b_write_layers, e4b_layer_to_band, pairing_info = _select_e4b_layer_pairing(
        e2b_globals,
        e4b_globals,
        len(adapter_e2b.plan.physical_layer_indices),
        len(adapter_e4b.plan.physical_layer_indices),
        {},
        {},
    )
    e2b_spoke_cfg = CrossBandMLPSpokeConfig(
        model_id=e2b_model_id,
        global_layer_indices=e2b_globals,
        band_to_write_layer={b: e2b_globals[b] for b in range(len(e2b_globals))},
        layer_to_read_band={e2b_globals[b]: b for b in range(len(e2b_globals))},
        num_kv_heads=e2b_h_kv,
        head_dim=e2b_d_head,
        hidden_dim=hidden_dim,
        skip_rank=skip_rank,
        mix_rank=mix_rank,
        cross_kv_mix_rank=cross_kv_mix_rank,
    )
    e4b_spoke_cfg = CrossBandMLPSpokeConfig(
        model_id=e4b_model_id,
        global_layer_indices=e4b_globals,
        band_to_write_layer={b: e4b_write_layers[b] for b in range(len(e4b_write_layers))},
        layer_to_read_band=e4b_layer_to_band,
        num_kv_heads=e4b_h_kv,
        head_dim=e4b_d_head,
        hidden_dim=hidden_dim,
        skip_rank=skip_rank,
        mix_rank=mix_rank,
        cross_kv_mix_rank=cross_kv_mix_rank,
    )
    e2b_spoke = CrossBandResidualMLPSpoke(e2b_spoke_cfg)
    e4b_spoke = CrossBandResidualMLPSpoke(e4b_spoke_cfg)

    e2b_stat_k, e2b_stat_v = _compute_layer_stats_from_sources(e2b_globals, e2b_cal_prerope, e2b_ov_k_mm, e2b_ov_v_mm)
    e4b_stat_k, e4b_stat_v = _compute_layer_stats_from_sources(e4b_globals, e4b_cal_prerope, e4b_ov_k_mm, e4b_ov_v_mm)
    e2b_spoke.init_stats_from_numpy(e2b_stat_k, e2b_stat_v)
    e4b_spoke.init_stats_from_numpy(e4b_stat_k, e4b_stat_v)
    del e2b_stat_k, e2b_stat_v, e4b_stat_k, e4b_stat_v

    e2b_audit = e2b_spoke.audit_budget()
    e4b_audit = e4b_spoke.audit_budget()
    _log(f"Cross-Band Spoke FP16 budget audit: E2B={e2b_audit['fp16_mb']} MB, E4B={e4b_audit['fp16_mb']} MB (cap 15.0 MB)")

    _log("[Phase 2] Pre-harvesting E4B SWA local-seam states & training E2B -> .kvlight -> E4B...")
    e4b_seam_swa = _harvest_seam_swa_states(model_e4b, adapter_e4b, e4b_globals, cal_prefix_ids, seam_tokens, device)
    train_2to4 = train_direction_kl_splice_v223(
        direction_name="E2B->E4B",
        target_model=model_e4b,
        target_adapter=adapter_e4b,
        donor_globals=e2b_globals,
        target_globals=e4b_globals,
        donor_spoke=e2b_spoke,
        target_spoke=e4b_spoke,
        cal_prefix_ids=cal_prefix_ids,
        cal_query_ids=cal_query_ids,
        cal_answer_ids=cal_answer_ids,
        donor_cal_prerope=e2b_cal_prerope,
        target_cal_prerope=e4b_cal_prerope,
        target_seam_swa=e4b_seam_swa,
        donor_ov_k_mm=e2b_ov_k_mm,
        donor_ov_v_mm=e2b_ov_v_mm,
        target_ov_k_mm=e4b_ov_k_mm,
        target_ov_v_mm=e4b_ov_v_mm,
        donor_eval_prerope=e2b_eval_prerope,
        target_eval_prerope=e4b_eval_prerope,
        stage0_steps=stage0_steps,
        total_steps=total_steps,
        bf16_steps=bf16_steps,
        grad_accum=grad_accum,
        lr=lr,
        answer_kl_weight=answer_kl_weight,
        lambda_cos_k=lambda_cos_k,
        lambda_cos_v=lambda_cos_v,
        device=device,
        seed=20262231,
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
        f"(1hop {eval_2to4_bf16['1hop_pct']:.1f}%, 2hop {eval_2to4_bf16['2hop_pct']:.1f}%, "
        f"cosK={eval_2to4_bf16.get('mean_prerope_k_cosine')}, cosV={eval_2to4_bf16.get('mean_prerope_v_cosine')}) | "
        f"3-bit={eval_2to4_3bit['accuracy_pct']:.2f}% "
        f"(1hop {eval_2to4_3bit['1hop_pct']:.1f}%, 2hop {eval_2to4_3bit['2hop_pct']:.1f}%)"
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
    train_4to2 = train_direction_kl_splice_v223(
        direction_name="E4B->E2B",
        target_model=model_e2b,
        target_adapter=adapter_e2b,
        donor_globals=e4b_globals,
        target_globals=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        cal_prefix_ids=cal_prefix_ids,
        cal_query_ids=cal_query_ids,
        cal_answer_ids=cal_answer_ids,
        donor_cal_prerope=e4b_cal_prerope,
        target_cal_prerope=e2b_cal_prerope,
        target_seam_swa=e2b_seam_swa,
        donor_ov_k_mm=e4b_ov_k_mm,
        donor_ov_v_mm=e4b_ov_v_mm,
        target_ov_k_mm=e2b_ov_k_mm,
        target_ov_v_mm=e2b_ov_v_mm,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        stage0_steps=stage0_steps,
        total_steps=total_steps,
        bf16_steps=bf16_steps,
        grad_accum=grad_accum,
        lr=lr,
        answer_kl_weight=answer_kl_weight,
        lambda_cos_k=lambda_cos_k,
        lambda_cos_v=lambda_cos_v,
        device=device,
        seed=20262232,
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
        f"(1hop {eval_4to2_bf16['1hop_pct']:.1f}%, 2hop {eval_4to2_bf16['2hop_pct']:.1f}%, "
        f"cosK={eval_4to2_bf16.get('mean_prerope_k_cosine')}, cosV={eval_4to2_bf16.get('mean_prerope_v_cosine')}) | "
        f"3-bit={eval_4to2_3bit['accuracy_pct']:.2f}% "
        f"(1hop {eval_4to2_3bit['1hop_pct']:.1f}%, 2hop {eval_4to2_3bit['2hop_pct']:.1f}%)"
    )
    e2b_train_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": "kvhawk.v223_kvkey_crossband_pair/v1.0",
                "e2b_kvkey": e2b_spoke.export_fp16_state_dict(),
                "e4b_kvkey": e4b_spoke.export_fp16_state_dict(),
            },
            checkpoint_path,
        )
        _log(f"Saved FP16 `.kvkey` checkpoint to {checkpoint_path} ({checkpoint_path.stat().st_size / (1024**2):.2f} MB)")

    # Clean up memmap scratch directory
    del e2b_ov_k_mm, e2b_ov_v_mm, e4b_ov_k_mm, e4b_ov_v_mm
    shutil.rmtree(mmap_dir, ignore_errors=True)

    gate_cosv_2to4 = (eval_2to4_bf16.get("mean_prerope_v_cosine", 0.0) or 0.0) > 0.85
    gate_cosv_4to2 = (eval_4to2_bf16.get("mean_prerope_v_cosine", 0.0) or 0.0) > 0.85
    gate_2to4_2hop_lift = eval_2to4_bf16["2hop_pct"] > V221_MLP_BASELINES["e2b_to_e4b_bf16_2hop_pct"]
    gate_4to2_2hop_lift = eval_4to2_bf16["2hop_pct"] > V221_MLP_BASELINES["e4b_to_e2b_bf16_2hop_pct"]

    report: dict[str, Any] = {
        "benchmark": "kvhawk_v223_kvlight_1m_crossband_e2b_e4b",
        "gpu": gpu_name,
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "e2b_model_id": e2b_model_id,
            "e4b_model_id": e4b_model_id,
            "weights_dtype": "bfloat16 (pure BF16, 100% frozen)",
            "n_cal_sequences": n_cal,
            "n_cal_2hop": sum(1 for x in cal_items if x["hop_type"] == "2hop"),
            "n_cal_1hop": sum(1 for x in cal_items if x["hop_type"] == "1hop"),
            "total_cal_prefix_tokens": total_cal_tokens,
            "total_open_vocab_tokens": total_ov_tokens,
            "total_train_tokens": total_train_tokens,
            "n_eval_prompts": n_eval,
            "local_seam_tokens": seam_tokens,
            "canonical_geometry": "H_c=4, D_c=128 (512-d)",
            "mlp_hidden_dim": hidden_dim,
            "mlp_skip_rank": skip_rank,
            "crossband_mix_rank": mix_rank,
            "cross_kv_mix_rank": cross_kv_mix_rank,
            "stage0_steps": stage0_steps,
            "total_steps": total_steps,
            "bf16_steps": bf16_steps,
            "qat_3bit_ste_steps": max(0, total_steps - bf16_steps),
            "grad_accum": grad_accum,
            "lr": lr,
            "answer_kl_weight": answer_kl_weight,
            "lambda_cos_k": lambda_cos_k,
            "lambda_cos_v": lambda_cos_v,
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
        "v221_mlp_baselines": V221_MLP_BASELINES,
        "stage1a_linear_baselines": STAGE1A_LINEAR_BASELINES,
        "arms": {
            "native_e2b_bf16": e2b_native_summary,
            "native_e4b_bf16": e4b_native_summary,
            "e4b_to_e2b_crossband_bf16": eval_4to2_bf16,
            "e4b_to_e2b_crossband_3bit": eval_4to2_3bit,
            "e2b_to_e4b_crossband_bf16": eval_2to4_bf16,
            "e2b_to_e4b_crossband_3bit": eval_2to4_3bit,
        },
        "gates": {
            "e2b_kvkey_lt_15mb": e2b_audit["within_budget"],
            "e4b_kvkey_lt_15mb": e4b_audit["within_budget"],
            "train_tokens_ge_1m": total_train_tokens >= 1_000_000,
            "cos_v_e2b_to_e4b_gt_085": gate_cosv_2to4,
            "cos_v_e4b_to_e2b_gt_085": gate_cosv_4to2,
            "e2b_to_e4b_2hop_lift_vs_v221": gate_2to4_2hop_lift,
            "e4b_to_e2b_2hop_lift_vs_v221": gate_4to2_2hop_lift,
            "e4b_to_e2b_bf16_ge_92pct_native": eval_4to2_bf16["pct_of_native"] >= 92.0,
            "e4b_to_e2b_3bit_ge_92pct_native": eval_4to2_3bit["pct_of_native"] >= 92.0,
            "e2b_to_e4b_bf16_ge_80pct_native": eval_2to4_bf16["pct_of_native"] >= 80.0,
            "e2b_to_e4b_3bit_ge_80pct_native": eval_2to4_3bit["pct_of_native"] >= 80.0,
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

    def _row(label: str, arm: dict[str, Any], v221_str: str = "—") -> str:
        cos_k = arm.get("mean_prerope_k_cosine", "—")
        cos_v = arm.get("mean_prerope_v_cosine", "—")
        ms = arm.get("mean_transfer_ms", "—")
        kib = arm.get("mean_kvlight_kib", "—")
        return (
            f"| {label} | **{arm['accuracy_pct']:.1f}%** ({arm['exact_match_hits']}/{arm['n']}) "
            f"| {arm['pct_of_native']:.1f}% | {arm['1hop_pct']:.1f}% | {arm['2hop_pct']:.1f}% "
            f"| {arm['mean_answer_first_tok_nll']:.4f} | {arm['mean_first_tok_kl_vs_native']:.4f} "
            f"| {cos_k} / {cos_v} | {ms} ms | {kib} KiB | {v221_str} |"
        )

    lines = [
        "# KVHawk v2.2.3 \"Plato's Light\" (`.kvlight v1.0`) Stage 1a-v3 Report",
        "",
        "Scaled `1M+` Token + Cross-Band Residual Mixing `.kvkey` Spokes (`CrossBandResidualMLPSpoke`) on Live Pure BF16 `google/gemma-4-E2B-it` <-> `google/gemma-4-E4B-it`.",
        "",
        "## Hardware & Training Summary",
        f"- **GPU:** `{report['gpu']}` | **Peak VRAM:** `{report['models']['peak_vram_gib']['overall_max']:.3f} GiB` | **Total Wall-Clock:** `{report['elapsed_total_s']:.1f} s`",
        f"- **`.kvkey` FP16 Size:** E2B = `{b['e2b']['fp16_mb']:.3f} MB` (`< 15.0 MB`), E4B = `{b['e4b']['fp16_mb']:.3f} MB` (`< 15.0 MB`)",
        f"- **Scaled Disjoint Corpus:** `{cfg['total_train_tokens']:,}` total tokens (`{cfg['total_open_vocab_tokens']:,}` scrubbed open-vocab + `{cfg['total_cal_prefix_tokens']:,}` across `{cfg['n_cal_sequences']}` mixed `{cfg['n_cal_1hop']}` 1-hop / `{cfg['n_cal_2hop']}` 2-hop multi-chain sequences)",
        f"- **Training Schedule:** Stage 0 (`{cfg['stage0_steps']}` 1M+ pre-align steps) + `{cfg['total_steps']}` L_KL-splice steps (`{cfg['bf16_steps']}` BF16 + `{cfg['qat_3bit_ste_steps']}` 3-bit STE QAT), `grad_accum={cfg['grad_accum']}`, `lr={cfg['lr']}`, `answer_kl_weight={cfg['answer_kl_weight']}x`, `lambda_cos_k={cfg['lambda_cos_k']}`, `lambda_cos_v={cfg['lambda_cos_v']}`",
        f"- **Stage 0 Cos (K / V) Train -> Held-Out:** `E2B->E4B`: `{tr['e2b_to_e4b']['stage0']['stage0_train_cos_k']:.4f}/{tr['e2b_to_e4b']['stage0']['stage0_train_cos_v']:.4f}` -> `{tr['e2b_to_e4b']['stage0']['stage0_heldout_cos_k']:.4f}/{tr['e2b_to_e4b']['stage0']['stage0_heldout_cos_v']:.4f}`, `E4B->E2B`: `{tr['e4b_to_e2b']['stage0']['stage0_train_cos_k']:.4f}/{tr['e4b_to_e2b']['stage0']['stage0_train_cos_v']:.4f}` -> `{tr['e4b_to_e2b']['stage0']['stage0_heldout_cos_k']:.4f}/{tr['e4b_to_e2b']['stage0']['stage0_heldout_cos_v']:.4f}`",
        f"- **Training Wall-Clock & Final Answer KL:** `E2B->E4B`: `{tr['e2b_to_e4b']['train_time_s']:.1f} s` (ans KL `{tr['e2b_to_e4b']['final_ans_kl']:.4f}`), `E4B->E2B`: `{tr['e4b_to_e2b']['train_time_s']:.1f} s` (ans KL `{tr['e4b_to_e2b']['final_ans_kl']:.4f}`)",
        "",
        "## Head-to-Head Held-Out Evaluation (`N = 50`: 25 1-Hop + 25 2-Hop)",
        "",
        "| Arm | EM Accuracy | % of Native | 1-Hop | 2-Hop | Answer NLL | KL vs Native | Cos K / V | Mount Latency | `.kvlight` Size | v2.2.1 MLP (1H / 2H) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        _row("Native `E2B` BF16 Ceiling", arms["native_e2b_bf16"], "100.0%"),
        _row("Native `E4B` BF16 Ceiling", arms["native_e4b_bf16"], "100.0%"),
        _row("**`E4B -> .kvlight (BF16) -> E2B` (v2.2.3)**", arms["e4b_to_e2b_crossband_bf16"], "34.0% (68% / 0%)"),
        _row("**`E4B -> .kvlight (3-bit) -> E2B` (v2.2.3)**", arms["e4b_to_e2b_crossband_3bit"], "32.0% (64% / 0%)"),
        _row("**`E2B -> .kvlight (BF16) -> E4B` (v2.2.3)**", arms["e2b_to_e4b_crossband_bf16"], "42.0% (80% / 4%)"),
        _row("**`E2B -> .kvlight (3-bit) -> E4B` (v2.2.3)**", arms["e2b_to_e4b_crossband_3bit"], "40.0% (76% / 4%)"),
        "",
        "## Gate Scorecard",
    ]
    for g_name, g_ok in gates.items():
        lines.append(f"- `{g_name}`: **{'PASS' if g_ok else 'FAIL'}**")
    lines.append("")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.2.3 Stage 1a-v3: 1M+ Token Cross-Band Residual MLP Spokes")
    ap.add_argument("--synthetic-dry-run", action="store_true", help="Run local CPU dry-run (0.00 CU)")
    ap.add_argument("--e2b-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--e4b-model", default="google/gemma-4-E4B-it")
    ap.add_argument("--n-cal", type=int, default=768)
    ap.add_argument("--open-vocab-tokens", type=int, default=921_600)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--seam-tokens", type=int, default=48)
    ap.add_argument("--stage0-steps", type=int, default=1200)
    ap.add_argument("--total-steps", type=int, default=280)
    ap.add_argument("--bf16-steps", type=int, default=180)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--answer-kl-weight", type=float, default=12.0)
    ap.add_argument("--lambda-cos-k", type=float, default=1.5)
    ap.add_argument("--lambda-cos-v", type=float, default=3.5)
    ap.add_argument("--hidden-dim", type=int, default=224)
    ap.add_argument("--skip-rank", type=int, default=48)
    ap.add_argument("--mix-rank", type=int, default=40)
    ap.add_argument("--cross-kv-mix-rank", type=int, default=16)
    ap.add_argument("--harvest-batch-size", type=int, default=8)
    ap.add_argument("--mmap-dir", default="/tmp/v223_kv_cache")
    ap.add_argument("--output-json", default="results/v223_kvlight_1m_crossband_report.json")
    ap.add_argument("--output-md", default="results/V223_KVLIGHT_1M_CROSSBAND_REPORT.md")
    ap.add_argument("--checkpoint-path", default="/tmp/v223_kvkey_crossband_fp16.pt")
    args = ap.parse_args()

    if args.synthetic_dry_run:
        run_synthetic_dry_run()
        return

    run_live_gpu(
        e2b_model_id=args.e2b_model,
        e4b_model_id=args.e4b_model,
        n_cal=args.n_cal,
        open_vocab_tokens=args.open_vocab_tokens,
        n_eval=args.n_eval,
        seam_tokens=args.seam_tokens,
        stage0_steps=args.stage0_steps,
        total_steps=args.total_steps,
        bf16_steps=args.bf16_steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        answer_kl_weight=args.answer_kl_weight,
        lambda_cos_k=args.lambda_cos_k,
        lambda_cos_v=args.lambda_cos_v,
        hidden_dim=args.hidden_dim,
        skip_rank=args.skip_rank,
        mix_rank=args.mix_rank,
        cross_kv_mix_rank=args.cross_kv_mix_rank,
        harvest_batch_size=args.harvest_batch_size,
        mmap_dir=Path(args.mmap_dir),
        output_json=Path(args.output_json),
        output_md=Path(args.output_md),
        checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
    )


if __name__ == "__main__":
    main()
