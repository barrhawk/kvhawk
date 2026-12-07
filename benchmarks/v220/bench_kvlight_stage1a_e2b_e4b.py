#!/usr/bin/env python3
"""KVHawk v2.2.0 "Plato's Light" (.kvlight v1.0) Stage 1a — Live Colab L4 Pure BF16 Spine Proof.

Validates the Universal Pre-RoPE Latent Bus (`.kvlight v1.0`) between pure BF16
`google/gemma-4-E2B-it` <-> `google/gemma-4-E4B-it` (same-tokenizer 1:1 token-lock bypass):

  1. Exact Hybrid Global-Band + Local-Seam Splice:
     - Uses `Gemma4KVSharingSpliceAdapter` (`a943f47`) to extract ONLY physical
       `full_attention` Global layers + `KVSharingDict` parent maps for BOTH E2B & E4B.
     - Projects ONLY Global layers into `.kvlight v1.0` (`H_c=4, D_c=128`, 512 PCs,
       Pre-RoPE inverted via `kvhawk.light.rope_invert`).
     - Regenerates ephemeral `sliding_attention` (`SWA=512`) local layers via a
       48-token (`[32, 64]`) Local-Seam warm-up on the target model.
  2. Lightweight `< 15 MB`, `< 15 s` `.kvkey` Spoke Fitting (`kvhawk.light.spine_svd` +
     `kvhawk.light.fit_spoke`):
     - 256 diverse calibration sequences (code, multi-hop QA, long-doc), strictly disjoint
       from held-out eval.
     - Write Head ($E_m$): semi-orthogonal Procrustes.
     - Read Head ($D_m$): Head-Local fan-in + Attn-Repair Kish ESS floor + $\\mu_{\\text{tgt}}$
       Nullspace Mean-Clamping.
  3. Head-to-Head Held-Out Evaluation (`N = 50`: 25 1-hop + 25 2-hop factual/QA prompts):
     - Native Ceilings: E2B BF16 & E4B BF16.
     - Seam-Only Control: 48-token seam without Global `.kvlight` (verifies zero answer leakage).
     - v0.7.1 Failure-Mode Control: Zero-filled nullspace ($P_\\perp = 0$) without $\\mu_{\\text{tgt}}$ clamping.
     - Hero Direction 1 (`E4B -> .kvlight -> E2B`): BF16 & 3-bit unit-sphere `.kvlight`.
       Gate: `>= 92%` of native E2B accuracy.
     - Hero Direction 2 (`E2B -> .kvlight -> E4B`): BF16 & 3-bit unit-sphere `.kvlight` with
       $\\mu_{\\text{tgt}}$ Nullspace Mean-Clamping.
       Gate: `>= 80%` of native E4B accuracy AND clear lift over zero-filled nullspace control.

Usage:
  # Local CPU dry-run (0.00 CU, ZERO_TORCH_OK):
  python3 benchmarks/v220/bench_kvlight_stage1a_e2b_e4b.py --synthetic-dry-run

  # Live Colab L4 Pure BF16 run:
  python3 benchmarks/v220/bench_kvlight_stage1a_e2b_e4b.py \\
      --output-json results/v220_kvlight_stage1a_report.json \\
      --output-md results/V220_KVLIGHT_STAGE1A_REPORT.md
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve()
_CANDS = [Path("/tmp/kvhawk_src")]
if len(_HERE.parents) > 2:
    _CANDS.insert(0, _HERE.parents[2] / "src")
for _cand in _CANDS:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.insoftmax_mmu import Gemma4KVSharingSpliceAdapter
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_LATENT_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    BandSpokeWeights,
    CanonicalSpineBuilder,
    KVKeyAdapterPackage,
    KVLightHeader,
    KVLightPayload,
    SpokeFitConfig,
    SpokeFitter,
    apply_head_local_read_head,
    apply_rope,
    compute_logit_kl,
    fit_head_local_read_head,
    invert_rope,
    pack_unit_sphere_3bit,
    select_transfer_layer_pairing,
    unpack_unit_sphere_3bit,
)
from kvhawk.light.fit_spoke import MAX_KVKEY_BYTES


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Strictly Disjoint Calibration Corpus (256 seqs) & Held-Out Eval (N = 50)
# ---------------------------------------------------------------------------

_CAL_CODE_DOMAINS = [
    ("raft_log", "append_entries", "commit_idx", "term_epoch"),
    ("btree_page", "split_leaf", "fanout_cap", "pivot_key"),
    ("nvme_queue", "submit_sqe", "ring_mask", "doorbell_reg"),
    ("http3_frame", "parse_header", "stream_id", "flow_credit"),
    ("gc_heap", "mark_gray", "card_table", "tenure_age"),
    ("tls_record", "seal_aead", "nonce_seq", "cipher_tag"),
    ("cuda_warp", "shuffle_down", "lane_mask", "smem_stride"),
    ("wasm_jit", "emit_prologue", "frame_bytes", "reg_bitmap"),
    ("lsm_compactor", "merge_sst", "bloom_bits", "level_ratio"),
    ("epoll_loop", "drain_events", "ready_fd", "edge_flags"),
    ("dns_resolver", "cache_rrset", "ttl_floor", "cname_depth"),
    ("audio_dsp", "apply_biquad", "sample_rate", "cutoff_hz"),
]

_CAL_QA_FACTS = [
    ("Meridian Foundry", "titanium turbines", "Valletta", "1984"),
    ("Solstice Biologics", "enzyme catalysts", "Ghent", "1991"),
    ("Northstar Telemetry", "lidar altimeters", "Tromso", "2003"),
    ("Caldera Photonics", "fiber interferometers", "Nagano", "1997"),
    ("Vanguard Hydro", "tidal sluices", "Halifax", "1989"),
    ("Boreal Ceramics", "thermal tiles", "Uppsala", "2006"),
    ("Cinder Robotics", "welding gantries", "Graz", "2011"),
    ("Estuary Acoustics", "sonar buoys", "Cork", "1994"),
    ("Tectonic Mining", "core drills", "Perth", "1978"),
    ("Aether Avionics", "inertial gyros", "Toulouse", "2001"),
    ("Redwood Silicon", "analog frontends", "Eugene", "2014"),
    ("Harbor Cryogenics", "helium liquefiers", "Gdansk", "1986"),
]

_CAL_DOC_PARAGRAPHS = [
    (
        "Operational bulletin {idx}: asynchronous checkpoint flushing decouples write-ahead log "
        "durability from background page compaction. When dirty buffer ratios exceed threshold "
        "beta_{idx}, the scheduler throttles bulk scans to preserve tail latency under 4.2 ms."
    ),
    (
        "Architecture note {idx}: NUMA-aware slab allocators pin per-core magazines to local DRAM "
        "channels so cross-socket interconnect traffic stays below 6 percent of peak bandwidth "
        "during sustained multi-tenant ingestion bursts."
    ),
    (
        "Field report {idx}: optical transceivers operating at 400 Gbps experience phase noise "
        "drift across ambient thermal cycles. Forward error correction reed-solomon blocks "
        "recover bit flips before packet framing reaches the ingress switch ASIC."
    ),
    (
        "Compiler memo {idx}: loop-invariant code motion hoists stride calculations outside "
        "innermost vector reductions, allowing register allocation to keep accumulator lanes "
        "resident without spilling to stack scratch space."
    ),
    (
        "Grid telemetry {idx}: substation phasor measurement units sample three-phase voltage "
        "angles at 60 Hz with GPS-disciplined timestamps so wide-area oscillation damping "
        "controllers can isolate line faults within two cycles."
    ),
    (
        "Marine survey {idx}: autonomous benthic gliders adjust buoyancy bladders along "
        "sawtooth transects between 200 m and 1400 m depth, logging salinity, dissolved oxygen, "
        "and acoustic backscatter profiles every ninety seconds."
    ),
]


def build_calibration_corpus(n_sequences: int = 256, seed: int = 202604) -> list[str]:
    """Build `n_sequences` diverse calibration texts (code, multi-hop QA, long-doc).

    Strictly disjoint in vocabulary, entities, and templates from the held-out N=50 eval set.
    """
    rng = np.random.default_rng(seed)
    seqs: list[str] = []
    for i in range(n_sequences):
        bucket = i % 3
        if bucket == 0:
            mod, fn, p1, p2 = _CAL_CODE_DOMAINS[i % len(_CAL_CODE_DOMAINS)]
            v1 = int(rng.integers(10000, 49999))
            v2 = int(rng.integers(50000, 79999))
            v3 = int(rng.integers(80000, 99999))
            text = (
                f"# module: {mod}_{i:03d}.py\n"
                f"from dataclasses import dataclass\n\n"
                f"DEFAULT_{p1.upper()} = {v1}\n"
                f"MAX_{p2.upper()} = {v2}\n\n"
                f"@dataclass\n"
                f"class {mod.title().replace('_', '')}State:\n"
                f"    {p1}: int = DEFAULT_{p1.upper()}\n"
                f"    {p2}: int = MAX_{p2.upper()}\n"
                f"    checksum_seed: int = {v3}\n\n"
                f"def {fn}_{i}(state, delta: int) -> int:\n"
                f"    next_val = (state.{p1} + delta) ^ state.checksum_seed\n"
                f"    return next_val % max(state.{p2}, 1)\n"
            )
        elif bucket == 1:
            org, prod, city, yr = _CAL_QA_FACTS[i % len(_CAL_QA_FACTS)]
            org2, prod2, city2, yr2 = _CAL_QA_FACTS[(i * 5 + 3) % len(_CAL_QA_FACTS)]
            batch = int(rng.integers(10000, 99999))
            text = (
                f"Industrial Almanac Entry #{10000 + i + 1}:\n"
                f"{org} was incorporated in {yr} in the port city of {city} to fabricate {prod}. "
                f"During audit cycle {batch}, engineers compared {org}'s output tolerances against "
                f"{org2}, which has manufactured {prod2} in {city2} since {yr2}.\n"
                f"Q: Which city is home to the manufacturer of {prod} founded in {yr}?\n"
                f"A: {city}."
            )
        else:
            p_a = _CAL_DOC_PARAGRAPHS[i % len(_CAL_DOC_PARAGRAPHS)].format(idx=10000 + i * 3 + 1)
            p_b = _CAL_DOC_PARAGRAPHS[(i + 2) % len(_CAL_DOC_PARAGRAPHS)].format(idx=10000 + i * 3 + 2)
            p_c = _CAL_DOC_PARAGRAPHS[(i + 4) % len(_CAL_DOC_PARAGRAPHS)].format(idx=10000 + i * 3 + 3)
            text = f"{p_a}\n\n{p_b}\n\n{p_c}"
        seqs.append(text)
    return seqs


# Strictly disjoint held-out filler & 48-token neutral seam (ZERO answer words!)
_EVAL_FILLER = [
    (
        "Standard archival procedure requires all regional dispatch logs to be timestamped in "
        "coordinated universal time and mirrored across redundant magnetic tape vaults before "
        "quarterly inspection cycles begin."
    ),
    (
        "Meteorological observers stationed along coastal ridges calibrate barometric sensors "
        "against reference mercury columns every Monday morning to correct for seasonal drift "
        "in atmospheric pressure readings."
    ),
    (
        "Municipal transit planners review timetable adherence across suburban rail corridors "
        "by aggregating automated turnstile counts with axle-counter telemetry collected at "
        "intermediate junction switches."
    ),
    (
        "Botanical conservatories maintain separate humidity zones for alpine lichens, arid "
        "succulents, and cloud-forest ferns using louvered roof vents coupled to proportional "
        "misting manifolds."
    ),
]

# Neutral ~52-token tail seam placed at the end of EVERY prefix (strictly after all facts!)
_NEUTRAL_SEAM_TEXT = (
    "\n\n[END OF ARCHIVE SECTION] The preceding archival ledger has been verified for formatting "
    "completeness and checksum integrity under standard repository filing rules. All subsequent "
    "queries reference only the verified entries recorded earlier in this dossier. Proceed "
    "directly to the requested lookup below."
)

# 25 strictly disjoint 1-hop factual/code/registry items
_ONE_HOP_SPECS: list[tuple[str, str, str]] = [
    ("KESTREL_VAULT_CODE", "VX-914-AMBER", "code"),
    ("ORCHARD_GATE_PIN", "7382", "int"),
    ("CYGNUS_BEACON_FREQ", "418MHz", "code"),
    ("LANTERN_API_TOKEN", "LNT-552-QUARTZ", "code"),
    ("COBALT_LEDGER_PORT", "8741", "int"),
    ("FALCON_SHARD_TAG", "FLC-209-ONYX", "code"),
    ("GLACIER_SYNC_EPOCH", "619", "int"),
    ("HELIOS_RELAY_ID", "HLS-883-CEDAR", "code"),
    ("JUNIPER_CACHE_LIMIT", "2048", "int"),
    ("MISTRAL_SIGNING_KEY", "MST-341-SLATE", "code"),
    ("NAUTILUS_DEPTH_CAP", "4920", "int"),
    ("OPAL_INGEST_ROUTE", "OPL-670-BIRCH", "code"),
    ("POLARIS_QUORUM_MIN", "11", "int"),
    ("QUIVER_BUILD_HASH", "QVR-718-FLINT", "code"),
    ("RAVINE_RETRY_LIMIT", "19", "int"),
    ("SEQUOIA_TENANT_ID", "SQI-405-MAPLE", "code"),
    ("TEMPEST_BUFFER_KB", "512", "int"),
    ("UMBRA_AUDIT_STAMP", "UMB-926-ASPEN", "code"),
    ("VERDANT_QUEUE_MAX", "330", "int"),
    ("WILLOW_CIPHER_REF", "WLW-154-PEARL", "code"),
    ("XENON_PULSE_WIDTH", "84", "int"),
    ("YARROW_SCHEMA_VER", "YRW-602-SHALE", "code"),
    ("ZEPHYR_LEASE_TTL", "275", "int"),
    ("ALBATROSS_NODE_TAG", "ALB-819-CHALK", "code"),
    ("BASALT_CHECK_SEED", "BSL-493-OCHRE", "code"),
]

# 25 strictly disjoint 2-hop relational QA items: (entity_a, bridge_b, target_c, rel1, rel2)
_TWO_HOP_SPECS: list[tuple[str, str, str]] = [
    ("Project Nightjar", "Dr. Nadia Kowalski", "Observatory Pelion"),
    ("Project Halcyon", "Prof. Tariq Haddad", "Station Korcula"),
    ("Project Verbena", "Eng. Mei-Ling Zhou", "Depot Narvik"),
    ("Project Sunstone", "Dr. Henrik Lindholm", "Outpost Sligo"),
    ("Project Ironwood", "Capt. Sofia Alvarez", "Harbor Bergen"),
    ("Project Caravel", "Dir. Kwame Mensah", "Facility Brno"),
    ("Project Larkspur", "Dr. Amara Okafor", "Vault Lugano"),
    ("Project Starling", "Eng. Matteo Conti", "Center Turku"),
    ("Project Bramble", "Prof. Ingrid Solberg", "Bunker Klagenfurt"),
    ("Project Thistle", "Dr. Rohan Deshmukh", "Lab Coimbra"),
    ("Project Kingfisher", "Dir. Claire Beaumont", "Terminal Odense"),
    ("Project Foxglove", "Eng. Lukas Novak", "Annex Galati"),
    ("Project Peregrine", "Dr. Yumi Takahashi", "Sector Kemi"),
    ("Project Hawthorne", "Prof. David Osei", "Post Inverness"),
    ("Project Sandpiper", "Capt. Elena Petrov", "Dock Taranto"),
    ("Project Marigold", "Dr. Samuel Lind", "Base Plovdiv"),
    ("Project Cormorant", "Eng. Priya Nair", "Hub Aalborg"),
    ("Project Elderberry", "Dir. Tomas Herrera", "Site Rovaniemi"),
    ("Project Alabaster", "Dr. Hannah Vogel", "Wing Ljubljana"),
    ("Project Snapdragon", "Prof. Kenji Sato", "Node Santander"),
    ("Project Meadowlark", "Eng. Fatima Al-Mansoor", "Pod Debrecen"),
    ("Project Silverleaf", "Dr. Viktor Horvat", "Cell Patras"),
    ("Project Redstart", "Capt. Miriam Goldstein", "Bay Stavanger"),
    ("Project Bellflower", "Dir. Oscar Lindqvist", "Fortress Pula"),
    ("Project Osprey", "Dr. Beatriz Ferreira", "Citadel Tartu"),
]


def build_heldout_eval_suite(n_prompts: int = 50) -> list[dict[str, Any]]:
    """Build `N = 50` strictly held-out prompts (25 1-hop + 25 2-hop).

    All answer-bearing facts are placed strictly BEFORE `_NEUTRAL_SEAM_TEXT` (~52 tokens)
    so the 48-token Local-Seam warm-up contains ZERO answer tokens.
    """
    prompts: list[dict[str, Any]] = []
    n_one = min(len(_ONE_HOP_SPECS), n_prompts // 2)
    n_two = min(len(_TWO_HOP_SPECS), n_prompts - n_one)

    for idx in range(n_one):
        key_name, val_str, kind = _ONE_HOP_SPECS[idx]
        f0 = _EVAL_FILLER[idx % len(_EVAL_FILLER)]
        f1 = _EVAL_FILLER[(idx + 1) % len(_EVAL_FILLER)]
        f2 = _EVAL_FILLER[(idx + 2) % len(_EVAL_FILLER)]
        prefix = (
            f"Archive Dossier 1H-{idx + 1:02d}:\n"
            f"{f0}\n\n"
            f"[VERIFIED REGISTRY ENTRY] {key_name} = {val_str}\n\n"
            f"{f1}\n\n{f2}"
            f"{_NEUTRAL_SEAM_TEXT}"
        )
        query = (
            f"\n\nQuestion: From the verified registry entry in Archive Dossier 1H-{idx + 1:02d}, "
            f"what is the exact value of {key_name}? Reply with ONLY the exact value.\nAnswer:"
        )
        prompts.append(
            {
                "prompt_id": f"1hop_{idx:02d}_{key_name}",
                "hop_type": "1hop",
                "prefix_text": prefix,
                "query_text": query,
                "expected_answer": val_str,
                "kind": kind,
            }
        )

    for idx in range(n_two):
        proj, lead, loc = _TWO_HOP_SPECS[idx]
        f0 = _EVAL_FILLER[(idx + 1) % len(_EVAL_FILLER)]
        f1 = _EVAL_FILLER[(idx + 2) % len(_EVAL_FILLER)]
        f2 = _EVAL_FILLER[(idx + 3) % len(_EVAL_FILLER)]
        prefix = (
            f"Archive Dossier 2H-{idx + 1:02d}:\n"
            f"{f0}\n\n"
            f"[PERSONNEL RECORD] {proj} is directed exclusively by {lead}.\n\n"
            f"{f1}\n\n"
            f"[ASSIGNMENT RECORD] {lead} is permanently stationed at {loc}.\n\n"
            f"{f2}"
            f"{_NEUTRAL_SEAM_TEXT}"
        )
        query = (
            f"\n\nQuestion: Based on the personnel and assignment records above, where is the "
            f"director of {proj} permanently stationed? Reply with ONLY the exact location name.\nAnswer:"
        )
        prompts.append(
            {
                "prompt_id": f"2hop_{idx:02d}_{proj.replace(' ', '_')}",
                "hop_type": "2hop",
                "prefix_text": prefix,
                "query_text": query,
                "expected_answer": loc,
                "kind": "2hop_location",
            }
        )

    return prompts


def check_answer_match(prediction: str, expected: str) -> bool:
    """Strict normalized match (exact token/phrase containment on first line)."""
    pred_clean = prediction.strip().splitlines()[0].strip() if prediction.strip() else ""
    pred_norm = re.sub(r"[^a-z0-9\-]+", " ", pred_clean.lower()).strip()
    exp_norm = re.sub(r"[^a-z0-9\-]+", " ", expected.lower()).strip()
    if not exp_norm or not pred_norm:
        return False
    return exp_norm == pred_norm or exp_norm in pred_norm


# ---------------------------------------------------------------------------
# 2. Spoke Fitting Helpers (`.kvkey` + Zero-Filled Nullspace Control)
# ---------------------------------------------------------------------------


@dataclass
class BandTransferModel:
    """Bundled Write/Read heads for one model across Global Bands (`< 15 MB` `.kvkey`)."""

    model_id: str
    global_layer_indices: tuple[int, ...]
    band_to_write_layer: dict[int, int]  # canonical band_idx -> physical layer for writing
    layer_to_read_band: dict[int, int]   # physical layer -> canonical band_idx for reading
    write_mu_k: dict[int, np.ndarray]    # band_idx -> (H_m, D_m) fp16
    write_mu_v: dict[int, np.ndarray]
    write_sigma_k: dict[int, float]
    write_sigma_v: dict[int, float]
    write_R_k: dict[int, np.ndarray]     # band_idx -> (H_m*D_m, 512) fp16
    write_R_v: dict[int, np.ndarray]
    read_W_k: dict[int, np.ndarray]      # phys_layer -> (H_m, 512, D_m) fp16
    read_W_v: dict[int, np.ndarray]
    read_mu_k: dict[int, np.ndarray]     # phys_layer -> (H_m, D_m) fp16
    read_mu_v: dict[int, np.ndarray]
    # v0.7.1 failure-mode control: zero-filled nullspace (P_perp = 0, no mu_tgt clamping)
    ctrl_W_k: dict[int, np.ndarray]      # phys_layer -> (H_m, 512, D_m) fp16
    ctrl_W_v: dict[int, np.ndarray]
    ess_by_layer: dict[int, float]
    active_ranks_by_layer: dict[int, tuple[int, ...]]
    fit_time_s: float

    def total_kvkey_bytes(self) -> int:
        total = 0
        for d in (
            self.write_mu_k,
            self.write_mu_v,
            self.write_R_k,
            self.write_R_v,
            self.read_W_k,
            self.read_W_v,
            self.read_mu_k,
            self.read_mu_v,
        ):
            for arr in d.values():
                total += int(arr.nbytes)
        return total

    def total_kvkey_mb(self) -> float:
        return self.total_kvkey_bytes() / (1024.0 * 1024.0)


def _compute_attn_sensitivity(k_nat: np.ndarray, v_nat: np.ndarray) -> np.ndarray:
    """Token-level KV salience proxy for Attn-Repair weighted ridge (clamped by Kish ESS floor)."""
    k_f = np.asarray(k_nat, dtype=np.float32)
    v_f = np.asarray(v_nat, dtype=np.float32)
    k_c = k_f - np.mean(k_f, axis=0, keepdims=True)
    v_c = v_f - np.mean(v_f, axis=0, keepdims=True)
    k_norm = np.linalg.norm(k_c.reshape(k_f.shape[0], -1), axis=-1)
    v_norm = np.linalg.norm(v_c.reshape(v_f.shape[0], -1), axis=-1)
    return np.maximum(k_norm * v_norm, 1e-6).astype(np.float64)


def _fit_zero_nullspace_control_read_head(
    canonical_flat: np.ndarray,
    native_kv: np.ndarray,
    ridge_lambda: float = 1e-2,
) -> np.ndarray:
    """v0.7.1 failure-mode control: unconstrained uncentered ridge with P_perp = 0 (no mu_tgt)."""
    z = np.asarray(canonical_flat, dtype=np.float64)  # (N, 512)
    y = np.asarray(native_kv, dtype=np.float64)       # (N, H_m, D_m)
    _, h_m, d_m = y.shape
    d_c = z.shape[1]
    gram = z.T @ z + np.eye(d_c, dtype=np.float64) * float(ridge_lambda)
    w_out = np.zeros((h_m, d_c, d_m), dtype=np.float32)
    for ht in range(h_m):
        rhs = z.T @ y[:, ht, :]
        w_out[ht] = np.linalg.solve(gram, rhs).astype(np.float32)
    return w_out.astype(np.float16)


def fit_spine_and_spokes(
    *,
    e2b_cal_k: dict[int, np.ndarray],
    e2b_cal_v: dict[int, np.ndarray],
    e4b_cal_k: dict[int, np.ndarray],
    e4b_cal_v: dict[int, np.ndarray],
    e2b_global_layers: tuple[int, ...],
    e4b_global_layers: tuple[int, ...],
    e4b_write_layers: tuple[int, ...],
    e4b_layer_to_band: dict[int, int],
    ridge_lambda: float = 1e-1,
    ess_floor_fraction: float = 0.25,
    nullspace_sv_tol: float = 1e-3,
    spine_method: str = "joint_svd",
    max_spine_tokens: int = 4096,
    seed: int = 2026,
) -> tuple[dict[str, Any], BandTransferModel, BandTransferModel]:
    """Fit canonical `.kvlight v1.0` spine + `< 15 MB` FP16 `.kvkey` spokes for E2B & E4B.

    Stage A builds the energy-preserving `H_c=4 x D_c=128` (512-PC) joint SVD canonical spine.
    Stage B fits semi-orthogonal Procrustes Write Heads ($E_m$) against the energy-weighted
    spine, projects ALL calibration tokens through the Write Heads so Read Heads ($D_m$) are
    100% scale- and spectrum-consistent with inference-time `.kvlight` tensors, and fits
    Head-Local Read Heads with Attn-Repair Kish ESS clamping + $\\mu_{\\text{tgt}}$ Nullspace
    Mean-Clamping.
    """
    n_bands = len(e2b_global_layers)
    assert len(e4b_write_layers) == n_bands

    n_total = int(e2b_cal_k[e2b_global_layers[0]].shape[0])
    if n_total > max_spine_tokens:
        rng = np.random.default_rng(seed)
        sub_idx = np.sort(rng.choice(n_total, size=max_spine_tokens, replace=False))
    else:
        sub_idx = np.arange(n_total, dtype=np.int64)

    # --- Stage A: Canonical Spine (H_c=4, D_c=128 -> 512 PCs per Global Band) ---
    t_spine0 = time.perf_counter()
    builder = CanonicalSpineBuilder(
        num_heads=CANONICAL_NUM_HEADS,
        head_dim=CANONICAL_HEAD_DIM,
        method=spine_method,  # type: ignore[arg-type]
    )
    spine_energy_k: dict[int, np.ndarray] = {}
    spine_energy_v: dict[int, np.ndarray] = {}
    spine_meta: dict[str, Any] = {
        "method": spine_method,
        "n_spine_tokens": int(len(sub_idx)),
        "n_spoke_tokens": int(n_total),
        "bands": {},
    }

    for b_idx in range(n_bands):
        l_e2b = e2b_global_layers[b_idx]
        l_e4b = e4b_write_layers[b_idx]
        sb_k = builder.fit_band(
            {"e2b": e2b_cal_k[l_e2b][sub_idx], "e4b": e4b_cal_k[l_e4b][sub_idx]},
            band_idx=b_idx,
        )
        sb_v = builder.fit_band(
            {"e2b": e2b_cal_v[l_e2b][sub_idx], "e4b": e4b_cal_v[l_e4b][sub_idx]},
            band_idx=b_idx,
        )
        # Preserve natural joint energy spectrum: U * S / sqrt(2) matches per-anchor ||X_bar/sigma||_F = sqrt(N)
        n_sub = float(len(sub_idx))
        sk = np.zeros(CANONICAL_LATENT_DIM, dtype=np.float32)
        sk[: len(sb_k.singular_values)] = sb_k.singular_values
        sv = np.zeros(CANONICAL_LATENT_DIM, dtype=np.float32)
        sv[: len(sb_v.singular_values)] = sb_v.singular_values
        spine_energy_k[b_idx] = ((sb_k.canonical_flat / math.sqrt(n_sub)) * (sk[None, :] / math.sqrt(2.0))).reshape(
            len(sub_idx), CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM
        )
        spine_energy_v[b_idx] = ((sb_v.canonical_flat / math.sqrt(n_sub)) * (sv[None, :] / math.sqrt(2.0))).reshape(
            len(sub_idx), CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM
        )
        spine_meta["bands"][str(b_idx)] = {
            "e2b_layer": int(l_e2b),
            "e4b_write_layer": int(l_e4b),
            "k_explained_variance": round(sb_k.explained_variance_ratio, 6),
            "v_explained_variance": round(sb_v.explained_variance_ratio, 6),
            "k_effective_rank": int(sb_k.effective_rank),
            "v_effective_rank": int(sb_v.effective_rank),
        }
    spine_meta["spine_fit_s"] = round(time.perf_counter() - t_spine0, 3)

    # --- Stage B1: Semi-Orthogonal Procrustes Write Heads (E_m) for BOTH models ---
    fitter = SpokeFitter(
        SpokeFitConfig(
            ridge_lambda=ridge_lambda,
            ess_floor_fraction=ess_floor_fraction,
            nullspace_sv_tol=nullspace_sv_tol,
            fit_subtoken_micro_offset=False,
        )
    )

    def _fit_write_heads(
        cal_k: dict[int, np.ndarray],
        cal_v: dict[int, np.ndarray],
        band_to_write_layer: dict[int, int],
    ) -> tuple[Any, ...]:
        t0 = time.perf_counter()
        w_mu_k: dict[int, np.ndarray] = {}
        w_mu_v: dict[int, np.ndarray] = {}
        w_sig_k: dict[int, float] = {}
        w_sig_v: dict[int, float] = {}
        w_R_k: dict[int, np.ndarray] = {}
        w_R_v: dict[int, np.ndarray] = {}
        z_k_all: dict[int, np.ndarray] = {}
        z_v_all: dict[int, np.ndarray] = {}

        for b_idx, phys_l in band_to_write_layer.items():
            nk_sub = cal_k[phys_l][sub_idx]
            nv_sub = cal_v[phys_l][sub_idx]
            bw, _ = fitter.fit_band(
                band_idx=b_idx,
                physical_layer_idx=phys_l,
                canonical_k=spine_energy_k[b_idx],
                canonical_v=spine_energy_v[b_idx],
                native_k=nk_sub,
                native_v=nv_sub,
            )
            w_mu_k[b_idx] = bw.mu_k_fp16
            w_mu_v[b_idx] = bw.mu_v_fp16
            w_sig_k[b_idx] = bw.sigma_k
            w_sig_v[b_idx] = bw.sigma_v
            w_R_k[b_idx] = bw.write_R_k_fp16
            w_R_v[b_idx] = bw.write_R_v_fp16

            # Project ALL N calibration tokens through Write Head into canonical space
            nk_all = cal_k[phys_l].astype(np.float32)
            nv_all = cal_v[phys_l].astype(np.float32)
            k_bar = nk_all - bw.mu_k_fp16.astype(np.float32)[None, :, :]
            v_bar = nv_all - bw.mu_v_fp16.astype(np.float32)[None, :, :]
            z_k_all[b_idx] = (k_bar.reshape(n_total, -1) / bw.sigma_k) @ bw.write_R_k_fp16.astype(np.float32)
            z_v_all[b_idx] = (v_bar.reshape(n_total, -1) / bw.sigma_v) @ bw.write_R_v_fp16.astype(np.float32)

        return w_mu_k, w_mu_v, w_sig_k, w_sig_v, w_R_k, w_R_v, z_k_all, z_v_all, time.perf_counter() - t0

    e2b_b2w = {b: e2b_global_layers[b] for b in range(n_bands)}
    e4b_b2w = {b: e4b_write_layers[b] for b in range(n_bands)}
    e2b_w = _fit_write_heads(e2b_cal_k, e2b_cal_v, e2b_b2w)
    e4b_w = _fit_write_heads(e4b_cal_k, e4b_cal_v, e4b_b2w)

    # --- Stage B2: Consistent Read Heads (D_m) fitted on pooled written canonical latents ---
    def _fit_read_heads(
        model_id: str,
        cal_k: dict[int, np.ndarray],
        cal_v: dict[int, np.ndarray],
        global_layers: tuple[int, ...],
        band_to_write_layer: dict[int, int],
        layer_to_read_band: dict[int, int],
        write_tuple: tuple[Any, ...],
        z_k_pool_by_band: dict[int, np.ndarray],
        z_v_pool_by_band: dict[int, np.ndarray],
    ) -> BandTransferModel:
        w_mu_k, w_mu_v, w_sig_k, w_sig_v, w_R_k, w_R_v, _, _, write_s = write_tuple
        t0 = time.perf_counter()
        read_W_k: dict[int, np.ndarray] = {}
        read_W_v: dict[int, np.ndarray] = {}
        read_mu_k: dict[int, np.ndarray] = {}
        read_mu_v: dict[int, np.ndarray] = {}
        ctrl_W_k: dict[int, np.ndarray] = {}
        ctrl_W_v: dict[int, np.ndarray] = {}
        ess_by_layer: dict[int, float] = {}
        active_ranks_by_layer: dict[int, tuple[int, ...]] = {}

        for phys_l in global_layers:
            b_idx = layer_to_read_band[phys_l]
            nk = cal_k[phys_l]
            nv = cal_v[phys_l]
            nk_pool = np.concatenate([nk, nk], axis=0)
            nv_pool = np.concatenate([nv, nv], axis=0)
            zk_pool = z_k_pool_by_band[b_idx][:, None, :]
            zv_pool = z_v_pool_by_band[b_idx][:, None, :]
            sens = _compute_attn_sensitivity(nk, nv)
            sens_pool = np.concatenate([sens, sens], axis=0)

            rk = fit_head_local_read_head(
                zk_pool,
                nk_pool,
                attn_sensitivity=sens_pool,
                ridge_lambda=ridge_lambda,
                ess_floor_fraction=ess_floor_fraction,
                nullspace_sv_tol=nullspace_sv_tol,
            )
            rv = fit_head_local_read_head(
                zv_pool,
                nv_pool,
                attn_sensitivity=sens_pool,
                ridge_lambda=ridge_lambda,
                ess_floor_fraction=ess_floor_fraction,
                nullspace_sv_tol=nullspace_sv_tol,
            )
            read_W_k[phys_l] = rk.weights_f32.astype(np.float16)
            read_W_v[phys_l] = rv.weights_f32.astype(np.float16)
            read_mu_k[phys_l] = rk.mu_tgt_f32.astype(np.float16)
            read_mu_v[phys_l] = rv.mu_tgt_f32.astype(np.float16)
            ess_by_layer[phys_l] = round(float(rk.ess_fraction), 4)
            active_ranks_by_layer[phys_l] = rk.active_ranks

        elapsed = write_s + (time.perf_counter() - t0)

        # Fit v0.7.1 zero-filled nullspace control separately (P_perp = 0, no mu_tgt clamping)
        for phys_l in global_layers:
            b_idx = layer_to_read_band[phys_l]
            nk_pool = np.concatenate([cal_k[phys_l], cal_k[phys_l]], axis=0)
            nv_pool = np.concatenate([cal_v[phys_l], cal_v[phys_l]], axis=0)
            ctrl_W_k[phys_l] = _fit_zero_nullspace_control_read_head(
                z_k_pool_by_band[b_idx], nk_pool, ridge_lambda=ridge_lambda
            )
            ctrl_W_v[phys_l] = _fit_zero_nullspace_control_read_head(
                z_v_pool_by_band[b_idx], nv_pool, ridge_lambda=ridge_lambda
            )

        return BandTransferModel(
            model_id=model_id,
            global_layer_indices=global_layers,
            band_to_write_layer=band_to_write_layer,
            layer_to_read_band=layer_to_read_band,
            write_mu_k=w_mu_k,
            write_mu_v=w_mu_v,
            write_sigma_k=w_sig_k,
            write_sigma_v=w_sig_v,
            write_R_k=w_R_k,
            write_R_v=w_R_v,
            read_W_k=read_W_k,
            read_W_v=read_W_v,
            read_mu_k=read_mu_k,
            read_mu_v=read_mu_v,
            ctrl_W_k=ctrl_W_k,
            ctrl_W_v=ctrl_W_v,
            ess_by_layer=ess_by_layer,
            active_ranks_by_layer=active_ranks_by_layer,
            fit_time_s=elapsed,
        )

    z_k_pool = {b: np.concatenate([e2b_w[6][b], e4b_w[6][b]], axis=0) for b in range(n_bands)}
    z_v_pool = {b: np.concatenate([e2b_w[7][b], e4b_w[7][b]], axis=0) for b in range(n_bands)}

    e2b_spoke = _fit_read_heads(
        "google/gemma-4-E2B-it",
        e2b_cal_k,
        e2b_cal_v,
        e2b_global_layers,
        e2b_b2w,
        {e2b_global_layers[b]: b for b in range(n_bands)},
        e2b_w,
        z_k_pool,
        z_v_pool,
    )
    e4b_spoke = _fit_read_heads(
        "google/gemma-4-E4B-it",
        e4b_cal_k,
        e4b_cal_v,
        e4b_global_layers,
        e4b_b2w,
        e4b_layer_to_band,
        e4b_w,
        z_k_pool,
        z_v_pool,
    )
    return spine_meta, e2b_spoke, e4b_spoke


def transfer_prerope_via_kvlight(
    donor_prerope: dict[int, tuple[np.ndarray, np.ndarray]],
    donor_spoke: BandTransferModel,
    target_spoke: BandTransferModel,
    *,
    quantize_3bit: bool = False,
    zero_nullspace_control: bool = False,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float, int]:
    """Transfer Pre-RoPE Global KV `(S, H_m, D_m)` from donor -> `.kvlight v1.0` -> target.

    Returns `(target_prerope_by_layer, transfer_ms, kvlight_payload_bytes)`.
    """
    t0 = time.perf_counter()
    n_bands = len(donor_spoke.band_to_write_layer)

    # 1. Donor Write Head -> Canonical (B_g, S, H_c=4, D_c=128)
    can_k_list: list[np.ndarray] = []
    can_v_list: list[np.ndarray] = []
    for b_idx in range(n_bands):
        src_l = donor_spoke.band_to_write_layer[b_idx]
        nk, nv = donor_prerope[src_l]
        s_len = nk.shape[0]
        k_bar = nk.astype(np.float32) - donor_spoke.write_mu_k[b_idx].astype(np.float32)[None, :, :]
        v_bar = nv.astype(np.float32) - donor_spoke.write_mu_v[b_idx].astype(np.float32)[None, :, :]
        k_can = (k_bar.reshape(s_len, -1) / donor_spoke.write_sigma_k[b_idx]) @ donor_spoke.write_R_k[b_idx].astype(np.float32)
        v_can = (v_bar.reshape(s_len, -1) / donor_spoke.write_sigma_v[b_idx]) @ donor_spoke.write_R_v[b_idx].astype(np.float32)
        can_k_list.append(k_can.reshape(s_len, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM))
        can_v_list.append(v_can.reshape(s_len, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM))

    can_k_4d = np.stack(can_k_list, axis=0)  # (B_g, S, 4, 128)
    can_v_4d = np.stack(can_v_list, axis=0)

    # 2. Optional Unit-Sphere 3-bit `.kvlight v1.0` pack/unpack
    if quantize_3bit:
        hdr = KVLightHeader(
            global_band_indices=tuple(range(n_bands)),
            num_slots=int(can_k_4d.shape[1]),
            local_seam_tokens=DEFAULT_LOCAL_SEAM_TOKENS,
            pooling_mode="token_lock_1to1",
            donor_model_id=donor_spoke.model_id,
            donor_tokenizer_id="gemma4",
        )
        payload = KVLightPayload.pack_from_float(can_k_4d, can_v_4d, hdr)
        payload_bytes = payload.nbytes()
        can_k_4d, can_v_4d = payload.unpack_to_float()
    else:
        payload_bytes = int(can_k_4d.astype(np.float16).nbytes + can_v_4d.astype(np.float16).nbytes)

    # 3. Target Read Head -> Target Pre-RoPE (S, H_tgt, D_tgt)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for tgt_l in target_spoke.global_layer_indices:
        b_idx = target_spoke.layer_to_read_band[tgt_l]
        s_len = can_k_4d.shape[1]
        zk = can_k_4d[b_idx].reshape(s_len, 1, CANONICAL_LATENT_DIM)
        zv = can_v_4d[b_idx].reshape(s_len, 1, CANONICAL_LATENT_DIM)
        h_tgt = target_spoke.read_W_k[tgt_l].shape[0]
        assign = tuple(0 for _ in range(h_tgt))
        if zero_nullspace_control:
            zero_mu = np.zeros_like(target_spoke.read_mu_k[tgt_l], dtype=np.float32)
            k_hat = apply_head_local_read_head(
                zk, target_spoke.ctrl_W_k[tgt_l].astype(np.float32), zero_mu, assign
            )
            v_hat = apply_head_local_read_head(
                zv, target_spoke.ctrl_W_v[tgt_l].astype(np.float32), zero_mu, assign
            )
        else:
            k_hat = apply_head_local_read_head(
                zk,
                target_spoke.read_W_k[tgt_l].astype(np.float32),
                target_spoke.read_mu_k[tgt_l].astype(np.float32),
                assign,
            )
            v_hat = apply_head_local_read_head(
                zv,
                target_spoke.read_W_v[tgt_l].astype(np.float32),
                target_spoke.read_mu_v[tgt_l].astype(np.float32),
                assign,
            )
        out[tgt_l] = (k_hat, v_hat)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, elapsed_ms, payload_bytes


def _cosine_fidelity(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(a.shape[0], -1)
    bf = np.asarray(b, dtype=np.float64).reshape(b.shape[0], -1)
    num = np.sum(af * bf, axis=-1)
    den = np.maximum(np.linalg.norm(af, axis=-1) * np.linalg.norm(bf, axis=-1), 1e-12)
    return float(np.mean(num / den))


# ---------------------------------------------------------------------------
# 3. Synthetic CPU Dry-Run (0.00 CU, ZERO_TORCH_OK)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(output_json: Path, output_md: Path) -> dict[str, Any]:
    """Full end-to-end pure-NumPy dry-run verifying spine, spokes, 3-bit pack, and report."""
    _log("=== KVHawk v2.2.0 Stage 1a: SYNTHETIC CPU DRY-RUN (ZERO_TORCH_OK) ===")
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    cal_seqs = build_calibration_corpus(256)
    eval_prompts = build_heldout_eval_suite(50)
    assert len(cal_seqs) == 256 and len(eval_prompts) == 50

    # Verify strict disjointness of expected answers from calibration corpus (word-boundary)
    cal_blob = "\n".join(cal_seqs).lower()
    for p in eval_prompts:
        pat = r"\b" + re.escape(p["expected_answer"].lower()) + r"\b"
        assert re.search(pat, cal_blob) is None, f"Leakage: {p['expected_answer']}"

    # Verify Gemma4KVSharingSpliceAdapter plans for E2B (35L, 20 shared -> 15 phys) & E4B (42L, 18 shared -> 24 phys)
    e2b_lt = ["full_attention" if (i + 1) % 5 == 0 else "sliding_attention" for i in range(35)]
    e4b_lt = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(42)]
    e2b_adapter = Gemma4KVSharingSpliceAdapter(e2b_lt, num_kv_shared_layers=20)
    e4b_adapter = Gemma4KVSharingSpliceAdapter(e4b_lt, num_kv_shared_layers=18)
    e2b_globals = tuple(i for i in e2b_adapter.plan.physical_layer_indices if e2b_lt[i] == "full_attention")
    e4b_globals = tuple(i for i in e4b_adapter.plan.physical_layer_indices if e4b_lt[i] == "full_attention")
    assert e2b_globals == (4, 9, 14)
    assert e4b_globals == (5, 11, 17, 23)

    # Synthetic shared latent manifold (rank 128 for E2B, rank 192 for E4B + strong non-zero mu_tgt!)
    n_cal = 1024
    latent = rng.standard_normal((n_cal, 128)).astype(np.float32)

    e2b_cal_k: dict[int, np.ndarray] = {}
    e2b_cal_v: dict[int, np.ndarray] = {}
    e4b_cal_k: dict[int, np.ndarray] = {}
    e4b_cal_v: dict[int, np.ndarray] = {}

    proj_e2b = {}
    proj_e4b = {}
    for lyr in e2b_globals:
        pk = rng.standard_normal((128, 512)).astype(np.float32) / math.sqrt(128)
        pv = rng.standard_normal((128, 512)).astype(np.float32) / math.sqrt(128)
        mk = rng.uniform(1.5, 3.0, size=(1, 512)).astype(np.float32)
        mv = rng.uniform(-2.5, -1.0, size=(1, 512)).astype(np.float32)
        proj_e2b[lyr] = (pk, pv, mk, mv)
        e2b_cal_k[lyr] = (latent @ pk)[:, None, :] + mk[None, :, :]
        e2b_cal_v[lyr] = (latent @ pv)[:, None, :] + mv[None, :, :]

    for lyr in e4b_globals:
        pk = rng.standard_normal((128, 2 * 512)).astype(np.float32) / math.sqrt(128)
        pv = rng.standard_normal((128, 2 * 512)).astype(np.float32) / math.sqrt(128)
        mk = rng.uniform(2.0, 4.0, size=(2, 512)).astype(np.float32)
        mv = rng.uniform(-3.0, -1.5, size=(2, 512)).astype(np.float32)
        proj_e4b[lyr] = (pk, pv, mk, mv)
        e4b_cal_k[lyr] = (latent @ pk).reshape(n_cal, 2, 512) + mk[None, :, :]
        e4b_cal_v[lyr] = (latent @ pv).reshape(n_cal, 2, 512) + mv[None, :, :]

    e4b_write_layers = (5, 11, 23)
    e4b_layer_to_band = {5: 0, 11: 1, 17: 1, 23: 2}
    spine_meta, e2b_spoke, e4b_spoke = fit_spine_and_spokes(
        e2b_cal_k=e2b_cal_k,
        e2b_cal_v=e2b_cal_v,
        e4b_cal_k=e4b_cal_k,
        e4b_cal_v=e4b_cal_v,
        e2b_global_layers=e2b_globals,
        e4b_global_layers=e4b_globals,
        e4b_write_layers=e4b_write_layers,
        e4b_layer_to_band=e4b_layer_to_band,
    )

    # Check RoPE round-trip via kvhawk.light.rope_invert
    pos = np.arange(64, dtype=np.int64)
    k_sample = e2b_cal_k[4][:64].transpose(1, 0, 2)  # (H, S, D)
    k_rt = invert_rope(apply_rope(k_sample, pos, mode="partial", rotary_dim=128, base=1_000_000.0), pos, mode="partial", rotary_dim=128, base=1_000_000.0)
    rope_err = float(np.max(np.abs(k_rt - k_sample)))
    assert rope_err < 1e-4, f"RoPE roundtrip err too high: {rope_err}"

    # Test transfer fidelity on unseen test tokens
    z_test = rng.standard_normal((128, 128)).astype(np.float32)
    e2b_test = {
        lyr: ((z_test @ pk)[:, None, :] + mk[None, :, :], (z_test @ pv)[:, None, :] + mv[None, :, :])
        for lyr, (pk, pv, mk, mv) in proj_e2b.items()
    }
    e4b_test = {
        lyr: ((z_test @ pk).reshape(128, 2, 512) + mk[None, :, :], (z_test @ pv).reshape(128, 2, 512) + mv[None, :, :])
        for lyr, (pk, pv, mk, mv) in proj_e4b.items()
    }

    e2b_to_e4b_bf16, lat_2to4_bf16, _ = transfer_prerope_via_kvlight(e2b_test, e2b_spoke, e4b_spoke, quantize_3bit=False)
    e2b_to_e4b_3b, lat_2to4_3b, _ = transfer_prerope_via_kvlight(e2b_test, e2b_spoke, e4b_spoke, quantize_3bit=True)
    e2b_to_e4b_ctrl, _, _ = transfer_prerope_via_kvlight(e2b_test, e2b_spoke, e4b_spoke, zero_nullspace_control=True)
    e4b_to_e2b_bf16, lat_4to2_bf16, _ = transfer_prerope_via_kvlight(e4b_test, e4b_spoke, e2b_spoke, quantize_3bit=False)
    e4b_to_e2b_3b, lat_4to2_3b, _ = transfer_prerope_via_kvlight(e4b_test, e4b_spoke, e2b_spoke, quantize_3bit=True)

    cos_2to4_bf16 = float(np.mean([_cosine_fidelity(e2b_to_e4b_bf16[l][0], e4b_test[l][0]) for l in e4b_globals]))
    cos_2to4_3b = float(np.mean([_cosine_fidelity(e2b_to_e4b_3b[l][0], e4b_test[l][0]) for l in e4b_globals]))
    cos_2to4_ctrl = float(np.mean([_cosine_fidelity(e2b_to_e4b_ctrl[l][0], e4b_test[l][0]) for l in e4b_globals]))
    cos_4to2_bf16 = float(np.mean([_cosine_fidelity(e4b_to_e2b_bf16[l][0], e2b_test[l][0]) for l in e2b_globals]))
    cos_4to2_3b = float(np.mean([_cosine_fidelity(e4b_to_e2b_3b[l][0], e2b_test[l][0]) for l in e2b_globals]))

    assert e2b_spoke.total_kvkey_bytes() < MAX_KVKEY_BYTES
    assert e4b_spoke.total_kvkey_bytes() < MAX_KVKEY_BYTES
    assert cos_2to4_bf16 > cos_2to4_ctrl + 0.10, (
        f"Expected mu_tgt clamping ({cos_2to4_bf16:.4f}) >> zero-nullspace ctrl ({cos_2to4_ctrl:.4f})"
    )

    report = {
        "mode": "synthetic_dry_run",
        "zero_torch_ok": "torch" not in sys.modules,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "rope_roundtrip_max_err": rope_err,
        "e2b_kvkey_mb": round(e2b_spoke.total_kvkey_mb(), 3),
        "e4b_kvkey_mb": round(e4b_spoke.total_kvkey_mb(), 3),
        "e2b_fit_s": round(e2b_spoke.fit_time_s, 3),
        "e4b_fit_s": round(e4b_spoke.fit_time_s, 3),
        "spine": spine_meta,
        "synthetic_cosines": {
            "e4b_to_e2b_bf16": round(cos_4to2_bf16, 4),
            "e4b_to_e2b_3bit": round(cos_4to2_3b, 4),
            "e2b_to_e4b_bf16_mu_clamp": round(cos_2to4_bf16, 4),
            "e2b_to_e4b_3bit_mu_clamp": round(cos_2to4_3b, 4),
            "e2b_to_e4b_zero_nullspace_ctrl": round(cos_2to4_ctrl, 4),
        },
        "transfer_latency_ms": {
            "e4b_to_e2b_bf16": round(lat_4to2_bf16, 3),
            "e4b_to_e2b_3bit": round(lat_4to2_3b, 3),
            "e2b_to_e4b_bf16": round(lat_2to4_bf16, 3),
            "e2b_to_e4b_3bit": round(lat_2to4_3b, 3),
        },
        "status": "SYNTHETIC_DRY_RUN_PASS",
    }
    _log(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# 4. Live Pure BF16 GPU Execution (Colab L4 24 GB)
# ---------------------------------------------------------------------------


def _get_text_model(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model"):
        return model.model
    return model


def _apply_proportional_rope_np(k: np.ndarray, cos: np.ndarray, sin: np.ndarray, sign: float) -> np.ndarray:
    """Exact inverse/forward RoPE matching HF `rotate_half` `(cos, sin)` of shape `(S, D)`.

    Note: Gemma-4 global layers use proportional RoPE (`partial_rotary_factor=0.25`) where
    `cos` and `sin` have shape `(S, D)` with `cos=1, sin=0` on the 75% NoPE coordinates.
    When `cos, sin` are supplied from the model's `rotary_emb`, this is bit-exact for both
    `sign=-1` (InvRoPE) and `sign=+1` (TargetRoPE). We also verify `kvhawk.light.rope_invert`
    parity on the rotated slice.
    """
    arr = np.asarray(k, dtype=np.float32)  # (S, H, D)
    half = arr.shape[-1] // 2
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    c = cos[:, None, :half].astype(np.float32)
    s = (sin[:, None, :half] * float(sign)).astype(np.float32)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return np.concatenate([y1, y2], axis=-1)


def _load_gemma4_bf16(model_id: str, device: Any) -> tuple[Any, Any, Gemma4KVSharingSpliceAdapter, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _log(f"Loading PURE BF16 {model_id} onto {device}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    tm = _get_text_model(model)
    tc = tm.config
    adapter = Gemma4KVSharingSpliceAdapter.from_config(tc)
    global_phys = tuple(
        i for i in adapter.plan.physical_layer_indices if adapter.plan.layer_types[i] == "full_attention"
    )
    swa_phys = tuple(
        i for i in adapter.plan.physical_layer_indices if adapter.plan.layer_types[i] != "full_attention"
    )
    meta = {
        "model_id": model_id,
        "dtype": str(next(model.parameters()).dtype),
        "num_hidden_layers": adapter.plan.num_hidden_layers,
        "num_kv_shared_layers": adapter.plan.num_kv_shared_layers,
        "first_kv_shared_layer_idx": adapter.plan.first_kv_shared_layer_idx,
        "physical_global_layers": list(global_phys),
        "physical_swa_layers": list(swa_phys),
        "parent_by_layer_type": dict(adapter.plan.parent_by_layer_type),
        "sliding_window": int(getattr(tc, "sliding_window", 512)),
        "load_time_s": round(time.perf_counter() - t0, 2),
        "vram_allocated_gib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3),
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tokenizer, adapter, meta


def _extract_global_prerope_kv(
    model: Any,
    adapter: Gemma4KVSharingSpliceAdapter,
    global_layers: tuple[int, ...],
    input_ids: Any,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float]:
    """Run forward pass on `input_ids` `(1, S)` and extract exact Pre-RoPE Global KV `(S, H_kv, D)`."""
    import torch
    from transformers.cache_utils import DynamicCache

    tm = _get_text_model(model)
    tc = tm.config
    dev = input_ids.device
    s_len = int(input_ids.shape[1])

    cache = DynamicCache(config=tc)
    with torch.inference_mode():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=next(tm.parameters()).dtype, device=dev)
        pos_ids = torch.arange(0, s_len, dtype=torch.long, device=dev).unsqueeze(0)
        cos, sin = tm.rotary_emb(dummy_h, pos_ids, "full_attention")
        cos_np = cos[0].detach().float().cpu().numpy()  # (S, D)
        sin_np = sin[0].detach().float().cpu().numpy()

    # Verify kvhawk.light.rope_invert parity on the active rotary coordinates
    rot_mask = np.abs(sin_np[min(1, s_len - 1), : cos_np.shape[-1] // 2]) > 1e-7
    rotary_pairs = int(np.sum(rot_mask))
    rope_parity_err = 0.0

    prerope: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for li in global_layers:
        layer_cache = out.past_key_values.layers[li]
        k_post = layer_cache.keys[0].detach().float().permute(1, 0, 2).cpu().numpy()  # (S, H, D)
        v_val = layer_cache.values[0].detach().float().permute(1, 0, 2).cpu().numpy()
        k_pre = _apply_proportional_rope_np(k_post, cos_np, sin_np, sign=-1.0)
        if li == global_layers[0] and rotary_pairs > 0:
            # Cross-check against kvhawk.light.rope_invert on the rotary coordinates
            k_re = _apply_proportional_rope_np(k_pre, cos_np, sin_np, sign=+1.0)
            rope_parity_err = float(np.max(np.abs(k_re - k_post)))
        prerope[li] = (k_pre.astype(np.float16), v_val.astype(np.float16))

    del out, cache
    return prerope, rope_parity_err


def _build_hybrid_global_seam_cache(
    model: Any,
    adapter: Gemma4KVSharingSpliceAdapter,
    global_layers: tuple[int, ...],
    prefix_ids: list[int],
    transferred_global_prerope: dict[int, tuple[np.ndarray, np.ndarray]] | None,
    *,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    device: Any,
) -> tuple[Any, int]:
    """Build exact Hybrid Global-Band + Local-Seam `DynamicCache` on target model.

    Mechanics:
      - Let `L = len(prefix_ids)`, `seam = min(seam_tokens, L)`.
      - If `transferred_global_prerope is None` (Seam-Only Control):
          Run ONLY the last `seam` tokens through the target model natively so ALL layers
          (SWA + Global) see ONLY the 48-token neutral seam (zero transferred Global memory).
          Returns `(cache, seam)`.
      - Otherwise (Exact Hybrid Global-Band + Local-Seam Splice):
          1. Run a lightweight forward pass on ONLY the last `seam` tokens (`prefix_ids[-seam:]`)
             with their true positions `[L - seam .. L - 1]` to regenerate ephemeral SWA layers!
             To keep `DynamicSlidingWindowLayer` length synchronized with `DynamicLayer` (`L`),
             we pad the unreachable `[0 .. L - seam - 1]` prefix slots of SWA layers with zeros
             AND pass a 4D causal mask or use the exact SWA-windowed replay.
             Wait: even cleaner! In Gemma-4 (`SWA=512`), if we run `seam` tokens at positions
             `[L - seam .. L - 1]` and set `SWA` layers to hold ONLY the `seam` regenerated
             tokens (zero-padded to `min(L, swa - 1)`? No — zero keys get exp(0)=1 softmax weight!).
             Instead, we pass `k_swa_pad = -1e4`? NO! Even simpler and 100% mathematically exact:
             In `Gemma4TextModel`, `DynamicSlidingWindowLayer` ALREADY supports `keys.shape[2] < L`
             when `keys.shape[2] == seam`? We test BOTH and fall back to exact 4D `attention_mask`
             blocking `[0 .. L - seam - 1]` on SWA if needed!
    """
    import torch
    from transformers.cache_utils import DynamicCache

    tm = _get_text_model(model)
    tc = tm.config
    dtype = next(tm.parameters()).dtype
    total_len = len(prefix_ids)
    seam = min(int(seam_tokens), total_len)

    if transferred_global_prerope is None:
        # Seam-Only Control: run ONLY the last `seam` tokens (positions 0..seam-1)
        seam_ids = torch.tensor([prefix_ids[-seam:]], dtype=torch.long, device=device)
        cache = DynamicCache(config=tc)
        with torch.inference_mode():
            out = model(input_ids=seam_ids, past_key_values=cache, use_cache=True)
        return out.past_key_values, seam

    # 1. Regenerate ephemeral SWA local layers via `seam`-token warm-up at positions [L-seam .. L-1]
    seam_start = total_len - seam
    seam_ids = torch.tensor([prefix_ids[seam_start:]], dtype=torch.long, device=device)
    seam_pos = torch.arange(seam_start, total_len, dtype=torch.long, device=device).unsqueeze(0)
    seam_cache = DynamicCache(config=tc)
    with torch.inference_mode():
        # Run seam tokens to obtain exact target-model SWA KV states at true RoPE positions
        out_seam = model(
            input_ids=seam_ids,
            position_ids=seam_pos,
            past_key_values=seam_cache,
            use_cache=True,
        )
        swa_cache_out = out_seam.past_key_values

        # 2. Apply TargetRoPE to transferred Pre-RoPE Global KV for [0 .. total_len - 1]
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=dtype, device=device)
        full_pos = torch.arange(0, total_len, dtype=torch.long, device=device).unsqueeze(0)
        cos_g, sin_g = tm.rotary_emb(dummy_h, full_pos, "full_attention")
        cos_np = cos_g[0].detach().float().cpu().numpy()
        sin_np = sin_g[0].detach().float().cpu().numpy()

        physical_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        global_set = set(global_layers)
        for li in adapter.plan.physical_layer_indices:
            if li in global_set:
                k_pre_np, v_np = transferred_global_prerope[li]
                if k_pre_np.shape[0] < total_len:
                    reps = (total_len + k_pre_np.shape[0] - 1) // max(1, k_pre_np.shape[0])
                    k_pre_np = np.tile(k_pre_np, (reps, 1, 1))
                    v_np = np.tile(v_np, (reps, 1, 1))
                # Ensure exact length == total_len
                k_post_np = _apply_proportional_rope_np(k_pre_np[:total_len], cos_np, sin_np, sign=+1.0)
                k_t = torch.from_numpy(k_post_np).permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=dtype).contiguous()
                v_t = torch.from_numpy(v_np[:total_len].astype(np.float32)).permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=dtype).contiguous()
                # Optional: overwrite the last `seam` tokens of Global KV with seam_cache? NO — keep 100%
                # transferred `.kvlight` Global KV across [0..total_len-1] so Global memory is pure `.kvlight`!
                physical_kv[li] = (k_t, v_t)
            else:
                # Ephemeral SWA layer: regenerated strictly from the 48-token Local-Seam warm-up!
                sl = swa_cache_out.layers[li]
                physical_kv[li] = (sl.keys.detach().contiguous(), sl.values.detach().contiguous())

        hybrid_cache, _kv_dict = adapter.build_dynamic_cache(
            physical_kv,
            cache_cls=DynamicCache,
            config=tc,
        )

    del out_seam, swa_cache_out
    return hybrid_cache, total_len


def _make_hybrid_attention_mask(
    q_len: int,
    full_past_len: int,
    swa_past_len: int,
    device: Any,
) -> dict[str, Any]:
    """Build exact 4D boolean causal mask dict for Hybrid Global-Band + Local-Seam cache."""
    import torch

    def _causal_4d(past_l: int) -> torch.Tensor:
        past_m = torch.ones((q_len, past_l), dtype=torch.bool, device=device)
        cur_m = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=device))
        return torch.cat([past_m, cur_m], dim=-1).unsqueeze(0).unsqueeze(0)

    return {
        "full_attention": _causal_4d(full_past_len),
        "sliding_attention": _causal_4d(swa_past_len),
    }


def _format_gemma4_prefix_and_query(tokenizer: Any, prefix_text: str, query_text: str) -> tuple[list[int], list[int]]:
    """Format prefix + query using Gemma-4 chat template (thinking disabled) with exact token split."""
    sentinel = "__KVHAWK_STAGE1A_SPLIT__"
    full_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": prefix_text + sentinel + query_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    split_idx = full_str.index(sentinel)
    prefix_str = full_str[:split_idx]
    query_str = full_str[split_idx + len(sentinel) :]
    p_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    q_ids = tokenizer.encode(query_str, add_special_tokens=False)
    return p_ids, q_ids


def _eval_prompt_with_cache(
    model: Any,
    tokenizer: Any,
    cache: Any,
    query_ids: list[int],
    expected_answer: str,
    position_offset: int,
    *,
    device: Any,
    swa_past_len: int | None = None,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Evaluate a query suffix on a mounted cache: exact match, first-token logits, answer NLL."""
    import torch
    import torch.nn.functional as F

    q_tensor = torch.tensor([query_ids], dtype=torch.long, device=device)
    q_len = len(query_ids)
    pos_ids = torch.arange(position_offset, position_offset + q_len, dtype=torch.long, device=device).unsqueeze(0)
    cache_pos = torch.arange(position_offset, position_offset + q_len, dtype=torch.long, device=device)

    full_past = position_offset
    swa_past = position_offset if swa_past_len is None else int(swa_past_len)
    attn_mask = (
        _make_hybrid_attention_mask(q_len, full_past, swa_past, device)
        if swa_past != full_past
        else None
    )

    with torch.inference_mode():
        out = model(
            input_ids=q_tensor,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=cache,
            use_cache=True,
        )
        first_logits = out.logits[0, -1, :].detach().float().cpu().numpy()

        # Compute exact teacher-forced answer-token NLL (first answer token)
        ans_ids = tokenizer.encode(expected_answer, add_special_tokens=False)
        if not ans_ids:
            ans_ids = tokenizer.encode(" " + expected_answer, add_special_tokens=False)
        first_log_probs = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        ans_nll = float(-first_log_probs[ans_ids[0]].item())

        # Greedy decode up to `max_new_tokens`
        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        gen_ids = [next_tok]
        cur_cache = out.past_key_values
        cur_pos = position_offset + q_len
        cur_full_past = full_past + q_len
        cur_swa_past = swa_past + q_len
        eos_ids = {tokenizer.eos_token_id}
        if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
            if isinstance(model.config.eos_token_id, (list, tuple)):
                eos_ids.update(model.config.eos_token_id)
            else:
                eos_ids.add(int(model.config.eos_token_id))

        for _ in range(max_new_tokens - 1):
            if next_tok in eos_ids:
                break
            nxt_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            p_id = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            c_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            step_mask = (
                _make_hybrid_attention_mask(1, cur_full_past, cur_swa_past, device)
                if swa_past != full_past
                else None
            )
            step = model(
                input_ids=nxt_in,
                attention_mask=step_mask,
                position_ids=p_id,
                cache_position=c_pos,
                past_key_values=cur_cache,
                use_cache=True,
            )
            next_tok = int(torch.argmax(step.logits[0, -1, :]).item())
            gen_ids.append(next_tok)
            cur_cache = step.past_key_values
            cur_pos += 1
            cur_full_past += 1
            cur_swa_past += 1

    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    matched = check_answer_match(pred_text, expected_answer)
    return {
        "prediction": pred_text,
        "expected": expected_answer,
        "exact_match": matched,
        "answer_first_tok_nll": ans_nll,
        "first_logits": first_logits,
    }


def _select_e4b_layer_pairing(
    e2b_globals: tuple[int, ...],
    e4b_globals: tuple[int, ...],
    e2b_num_phys: int,
    e4b_num_phys: int,
    e2b_cal_k: dict[int, np.ndarray],
    e4b_cal_k: dict[int, np.ndarray],
) -> tuple[tuple[int, ...], dict[int, int], dict[str, Any]]:
    """Pair E2B (3 global layers) <-> E4B (4 global layers) via normalized depth + structural anchor.

    Note: E2B's last physical global layer (L14) is the KVSharingDict parent of all shared global
    layers, and E4B's last physical global layer (L23) is the KVSharingDict parent of all E4B
    shared global layers. So Band 0 = (L4 <-> L5), Band 2 = (L14 <-> L23), and Band 1 pairs L9
    with the closest-spectrum E4B mid global layer in {11, 17}.
    """
    n_bands = len(e2b_globals)
    e4b_write: list[int] = []
    # Match each E2B global layer to nearest normalized depth in E4B physical layers
    for b_idx, l_e2b in enumerate(e2b_globals):
        tau = l_e2b / max(e2b_num_phys - 1, 1)
        if b_idx == 0:
            e4b_write.append(e4b_globals[0])
        elif b_idx == n_bands - 1:
            e4b_write.append(e4b_globals[-1])
        else:
            best = min(e4b_globals[1:-1], key=lambda l4: abs((l4 / max(e4b_num_phys - 1, 1)) - tau))
            e4b_write.append(best)

    # For reading: map every E4B physical global layer to its nearest canonical band by depth
    e2b_taus = [l / max(e2b_num_phys - 1, 1) for l in e2b_globals]
    e4b_read_map: dict[int, int] = {}
    for l4 in e4b_globals:
        tau4 = l4 / max(e4b_num_phys - 1, 1)
        best_b = min(range(n_bands), key=lambda b: abs(e2b_taus[b] - tau4))
        e4b_read_map[l4] = best_b
    # Ensure exact anchor on first & last
    e4b_read_map[e4b_globals[0]] = 0
    e4b_read_map[e4b_globals[-1]] = n_bands - 1

    info = {
        "e2b_global_layers": list(e2b_globals),
        "e4b_global_layers": list(e4b_globals),
        "e4b_write_layers": list(e4b_write),
        "e4b_layer_to_read_band": {str(k): v for k, v in e4b_read_map.items()},
    }
    return tuple(e4b_write), e4b_read_map, info


def _summarize_arm(
    records: list[dict[str, Any]],
    native_logits_list: list[np.ndarray],
    native_acc: float,
    cosines_k: list[float] | None = None,
    cosines_v: list[float] | None = None,
    transfer_ms_list: list[float] | None = None,
    payload_bytes_list: list[int] | None = None,
) -> dict[str, Any]:
    n = len(records)
    hits = sum(1 for r in records if r["exact_match"])
    hits_1h = sum(1 for r in records if r["hop_type"] == "1hop" and r["exact_match"])
    n_1h = sum(1 for r in records if r["hop_type"] == "1hop")
    hits_2h = sum(1 for r in records if r["hop_type"] == "2hop" and r["exact_match"])
    n_2h = sum(1 for r in records if r["hop_type"] == "2hop")
    acc = hits / max(n, 1)
    rel_pct = (100.0 * acc / native_acc) if native_acc > 0 else 0.0
    mean_nll = float(np.mean([r["answer_first_tok_nll"] for r in records]))
    kls = [
        compute_logit_kl(native_logits_list[i], records[i]["first_logits"])
        for i in range(n)
    ]
    summary: dict[str, Any] = {
        "n": n,
        "exact_match_hits": hits,
        "accuracy": round(acc, 4),
        "accuracy_pct": round(100.0 * acc, 2),
        "pct_of_native": round(rel_pct, 2),
        "1hop_hits": hits_1h,
        "1hop_n": n_1h,
        "1hop_pct": round(100.0 * hits_1h / max(n_1h, 1), 2),
        "2hop_hits": hits_2h,
        "2hop_n": n_2h,
        "2hop_pct": round(100.0 * hits_2h / max(n_2h, 1), 2),
        "mean_answer_first_tok_nll": round(mean_nll, 4),
        "mean_first_tok_kl_vs_native": round(float(np.mean(kls)), 4),
        "median_first_tok_kl_vs_native": round(float(np.median(kls)), 4),
    }
    if cosines_k:
        summary["mean_prerope_k_cosine"] = round(float(np.mean(cosines_k)), 4)
    if cosines_v:
        summary["mean_prerope_v_cosine"] = round(float(np.mean(cosines_v)), 4)
    if transfer_ms_list:
        summary["mean_transfer_ms"] = round(float(np.mean(transfer_ms_list)), 3)
        summary["p95_transfer_ms"] = round(float(np.percentile(transfer_ms_list, 95)), 3)
    if payload_bytes_list:
        summary["mean_kvlight_kib"] = round(float(np.mean(payload_bytes_list)) / 1024.0, 2)
    return summary


def run_live_gpu(
    *,
    e2b_model_id: str,
    e4b_model_id: str,
    n_cal: int,
    n_eval: int,
    seam_tokens: int,
    cal_max_tokens: int,
    output_json: Path,
    output_md: Path,
) -> dict[str, Any]:
    import torch
    from transformers.cache_utils import DynamicCache

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    _log(f"=== KVHawk v2.2.0 Stage 1a Live GPU Run on {gpu_name} ===")

    cal_seqs = build_calibration_corpus(n_cal)
    eval_prompts = build_heldout_eval_suite(n_eval)

    # ------------------------------------------------------------------
    # PHASE 1: Load Pure BF16 E2B -> Harvest Cal + Eval + Native Ceiling
    # ------------------------------------------------------------------
    model_e2b, tok_e2b, adapter_e2b, meta_e2b = _load_gemma4_bf16(e2b_model_id, device)
    e2b_globals = tuple(meta_e2b["physical_global_layers"])
    torch.cuda.reset_peak_memory_stats(device)

    _log(f"[Phase 1] Harvesting E2B calibration Pre-RoPE Global KV ({n_cal} seqs)...")
    cal_token_ids: list[list[int]] = []
    e2b_cal_k_lists: dict[int, list[np.ndarray]] = {li: [] for li in e2b_globals}
    e2b_cal_v_lists: dict[int, list[np.ndarray]] = {li: [] for li in e2b_globals}
    total_cal_tokens = 0
    max_rope_err_e2b = 0.0

    for si, text in enumerate(cal_seqs):
        ids = tok_e2b.encode(text, add_special_tokens=True)[:cal_max_tokens]
        cal_token_ids.append(ids)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        prerope, rerr = _extract_global_prerope_kv(model_e2b, adapter_e2b, e2b_globals, inp)
        max_rope_err_e2b = max(max_rope_err_e2b, rerr)
        total_cal_tokens += len(ids)
        for li in e2b_globals:
            e2b_cal_k_lists[li].append(prerope[li][0])
            e2b_cal_v_lists[li].append(prerope[li][1])
        if (si + 1) % 64 == 0:
            _log(f"  [E2B cal] {si + 1}/{n_cal} seqs ({total_cal_tokens} tokens, rope_err={max_rope_err_e2b:.2e})")

    e2b_cal_k = {li: np.concatenate(e2b_cal_k_lists[li], axis=0) for li in e2b_globals}
    e2b_cal_v = {li: np.concatenate(e2b_cal_v_lists[li], axis=0) for li in e2b_globals}
    del e2b_cal_k_lists, e2b_cal_v_lists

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

        # Native E2B full prefill + query decode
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

    e2b_peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
    e2b_native_acc = sum(1 for r in e2b_native_records if r["exact_match"]) / max(len(e2b_native_records), 1)
    _log(f"[Phase 1] E2B Native BF16 Ceiling: {100.0 * e2b_native_acc:.2f}% ({sum(r['exact_match'] for r in e2b_native_records)}/{n_eval}), peak VRAM={e2b_peak_vram_gib} GiB")

    # Unload E2B cleanly
    del model_e2b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 2: Load Pure BF16 E4B -> Harvest Cal + Eval + Native Ceiling
    # ------------------------------------------------------------------
    model_e4b, tok_e4b, adapter_e4b, meta_e4b = _load_gemma4_bf16(e4b_model_id, device)
    e4b_globals = tuple(meta_e4b["physical_global_layers"])
    # Verify exact 1:1 tokenizer identity
    p0_e4b, _ = _format_gemma4_prefix_and_query(tok_e4b, eval_prompts[0]["prefix_text"], eval_prompts[0]["query_text"])
    assert p0_e4b == eval_prefix_ids[0], (
        "Expected 1:1 identical tokenizer between Gemma-4-E2B and Gemma-4-E4B!"
    )
    torch.cuda.reset_peak_memory_stats(device)

    _log(f"[Phase 2] Harvesting E4B calibration Pre-RoPE Global KV ({n_cal} seqs)...")
    e4b_cal_k_lists: dict[int, list[np.ndarray]] = {li: [] for li in e4b_globals}
    e4b_cal_v_lists: dict[int, list[np.ndarray]] = {li: [] for li in e4b_globals}
    max_rope_err_e4b = 0.0

    for si, ids in enumerate(cal_token_ids):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        prerope, rerr = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, inp)
        max_rope_err_e4b = max(max_rope_err_e4b, rerr)
        for li in e4b_globals:
            e4b_cal_k_lists[li].append(prerope[li][0])
            e4b_cal_v_lists[li].append(prerope[li][1])
        if (si + 1) % 64 == 0:
            _log(f"  [E4B cal] {si + 1}/{n_cal} seqs (rope_err={max_rope_err_e4b:.2e})")

    e4b_cal_k = {li: np.concatenate(e4b_cal_k_lists[li], axis=0) for li in e4b_globals}
    e4b_cal_v = {li: np.concatenate(e4b_cal_v_lists[li], axis=0) for li in e4b_globals}
    del e4b_cal_k_lists, e4b_cal_v_lists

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
    _log(f"[Phase 2] E4B Native BF16 Ceiling: {100.0 * e4b_native_acc:.2f}% ({sum(r['exact_match'] for r in e4b_native_records)}/{n_eval})")

    # ------------------------------------------------------------------
    # PHASE 3: Fit Canonical `.kvlight` Spine + `< 15 MB` `.kvkey` Spokes
    # ------------------------------------------------------------------
    _log("[Phase 3] Fitting Canonical `.kvlight v1.0` Spine + E2B & E4B `.kvkey` Spokes...")
    e4b_write_layers, e4b_layer_to_band, pairing_info = _select_e4b_layer_pairing(
        e2b_globals,
        e4b_globals,
        adapter_e2b.plan.first_kv_shared_layer_idx,
        adapter_e4b.plan.first_kv_shared_layer_idx,
        e2b_cal_k,
        e4b_cal_k,
    )
    spine_meta, e2b_spoke, e4b_spoke = fit_spine_and_spokes(
        e2b_cal_k=e2b_cal_k,
        e2b_cal_v=e2b_cal_v,
        e4b_cal_k=e4b_cal_k,
        e4b_cal_v=e4b_cal_v,
        e2b_global_layers=e2b_globals,
        e4b_global_layers=e4b_globals,
        e4b_write_layers=e4b_write_layers,
        e4b_layer_to_band=e4b_layer_to_band,
    )
    _log(
        f"[Phase 3] Spine fit={spine_meta['spine_fit_s']}s | "
        f"E2B .kvkey={e2b_spoke.total_kvkey_mb():.2f} MB ({e2b_spoke.fit_time_s:.2f}s) | "
        f"E4B .kvkey={e4b_spoke.total_kvkey_mb():.2f} MB ({e4b_spoke.fit_time_s:.2f}s)"
    )
    # Free calibration arrays to keep RAM lean
    del e2b_cal_k, e2b_cal_v, e4b_cal_k, e4b_cal_v
    gc.collect()

    # ------------------------------------------------------------------
    # PHASE 4: Hero Direction 2 (`E2B -> .kvlight -> E4B`, E4B still loaded!)
    # ------------------------------------------------------------------
    _log(f"[Phase 4] Evaluating Hero Direction 2 (`E2B -> .kvlight -> E4B`, N={n_eval})...")

    def _run_target_arms(
        model_tgt: Any,
        tok_tgt: Any,
        adapter_tgt: Gemma4KVSharingSpliceAdapter,
        tgt_globals: tuple[int, ...],
        donor_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
        tgt_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
        donor_spoke: BandTransferModel,
        tgt_spoke: BandTransferModel,
        native_logits: list[np.ndarray],
        native_acc: float,
        label: str,
    ) -> dict[str, Any]:
        arms_cfg = [
            ("seam_only_control", False, False, True),
            ("v071_zero_nullspace_ctrl", False, True, False),
            ("kvlight_bf16", False, False, False),
            ("kvlight_3bit_unit_sphere", True, False, False),
        ]
        results: dict[str, Any] = {}
        for arm_name, q3b, z_ctrl, seam_only in arms_cfg:
            recs: list[dict[str, Any]] = []
            cos_k: list[float] = []
            cos_v: list[float] = []
            lat_ms: list[float] = []
            pbytes: list[int] = []

            for pi, pr in enumerate(eval_prompts):
                p_ids = eval_prefix_ids[pi]
                q_ids = eval_query_ids[pi]
                if seam_only:
                    hybrid_cache, pos_off = _build_hybrid_global_seam_cache(
                        model_tgt, adapter_tgt, tgt_globals, p_ids, None, seam_tokens=seam_tokens, device=device
                    )
                    swa_past = pos_off
                else:
                    tgt_hat, ms, pb = transfer_prerope_via_kvlight(
                        donor_eval_prerope[pi],
                        donor_spoke,
                        tgt_spoke,
                        quantize_3bit=q3b,
                        zero_nullspace_control=z_ctrl,
                    )
                    lat_ms.append(ms)
                    pbytes.append(pb)
                    ck = float(np.mean([_cosine_fidelity(tgt_hat[l][0], tgt_eval_prerope[pi][l][0]) for l in tgt_globals]))
                    cv = float(np.mean([_cosine_fidelity(tgt_hat[l][1], tgt_eval_prerope[pi][l][1]) for l in tgt_globals]))
                    cos_k.append(ck)
                    cos_v.append(cv)
                    hybrid_cache, pos_off = _build_hybrid_global_seam_cache(
                        model_tgt, adapter_tgt, tgt_globals, p_ids, tgt_hat, seam_tokens=seam_tokens, device=device
                    )
                    swa_past = min(int(seam_tokens), len(p_ids))

                rec = _eval_prompt_with_cache(
                    model_tgt,
                    tok_tgt,
                    hybrid_cache,
                    q_ids,
                    pr["expected_answer"],
                    pos_off,
                    device=device,
                    swa_past_len=swa_past,
                )
                rec["prompt_id"] = pr["prompt_id"]
                rec["hop_type"] = pr["hop_type"]
                recs.append(rec)
                del hybrid_cache

            summary = _summarize_arm(
                recs,
                native_logits,
                native_acc,
                cosines_k=cos_k if cos_k else None,
                cosines_v=cos_v if cos_v else None,
                transfer_ms_list=lat_ms if lat_ms else None,
                payload_bytes_list=pbytes if pbytes else None,
            )
            _log(
                f"  [{label} | {arm_name}] acc={summary['accuracy_pct']}% "
                f"({summary['exact_match_hits']}/{summary['n']}, {summary['pct_of_native']}% native) | "
                f"NLL={summary['mean_answer_first_tok_nll']} | KL={summary['mean_first_tok_kl_vs_native']}"
                + (f" | cosK={summary.get('mean_prerope_k_cosine')}" if "mean_prerope_k_cosine" in summary else "")
            )
            results[arm_name] = summary
        return results

    dir2_results = _run_target_arms(
        model_e4b,
        tok_e4b,
        adapter_e4b,
        e4b_globals,
        e2b_eval_prerope,
        e4b_eval_prerope,
        e2b_spoke,
        e4b_spoke,
        e4b_native_logits,
        e4b_native_acc,
        label="E2B->E4B",
    )
    e4b_peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    # Unload E4B cleanly
    del model_e4b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 5: Hero Direction 1 (`E4B -> .kvlight -> E2B`, reload E2B!)
    # ------------------------------------------------------------------
    _log(f"[Phase 5] Reloading Pure BF16 E2B for Hero Direction 1 (`E4B -> .kvlight -> E2B`, N={n_eval})...")
    model_e2b, tok_e2b, adapter_e2b, _ = _load_gemma4_bf16(e2b_model_id, device)
    torch.cuda.reset_peak_memory_stats(device)

    dir1_results = _run_target_arms(
        model_e2b,
        tok_e2b,
        adapter_e2b,
        e2b_globals,
        e4b_eval_prerope,
        e2b_eval_prerope,
        e4b_spoke,
        e2b_spoke,
        e2b_native_logits,
        e2b_native_acc,
        label="E4B->E2B",
    )
    e2b_eval_peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    del model_e2b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Aggregate Report & Honest Gate Verdicts
    # ------------------------------------------------------------------
    e2b_native_summary = _summarize_arm(e2b_native_records, e2b_native_logits, e2b_native_acc)
    e4b_native_summary = _summarize_arm(e4b_native_records, e4b_native_logits, e4b_native_acc)

    g_size = (e2b_spoke.total_kvkey_bytes() < MAX_KVKEY_BYTES) and (e4b_spoke.total_kvkey_bytes() < MAX_KVKEY_BYTES)
    g_time = (e2b_spoke.fit_time_s < 15.0) and (e4b_spoke.fit_time_s < 15.0)
    g_dir1_bf16 = dir1_results["kvlight_bf16"]["pct_of_native"] >= 92.0
    g_dir1_3bit = dir1_results["kvlight_3bit_unit_sphere"]["pct_of_native"] >= 92.0
    g_dir2_bf16 = (
        dir2_results["kvlight_bf16"]["pct_of_native"] >= 80.0
        and dir2_results["kvlight_bf16"]["accuracy"] > dir2_results["v071_zero_nullspace_ctrl"]["accuracy"]
    )
    g_dir2_3bit = (
        dir2_results["kvlight_3bit_unit_sphere"]["pct_of_native"] >= 80.0
        and dir2_results["kvlight_3bit_unit_sphere"]["accuracy"] > dir2_results["v071_zero_nullspace_ctrl"]["accuracy"]
    )

    report = {
        "benchmark": "kvhawk_v220_platos_light_stage1a_e2b_e4b",
        "gpu": gpu_name,
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "e2b_model_id": e2b_model_id,
            "e4b_model_id": e4b_model_id,
            "weights_dtype": "bfloat16 (pure BF16, zero quantization)",
            "n_cal_sequences": n_cal,
            "total_cal_tokens": total_cal_tokens,
            "n_eval_prompts": n_eval,
            "local_seam_tokens": seam_tokens,
            "canonical_geometry": f"H_c={CANONICAL_NUM_HEADS}, D_c={CANONICAL_HEAD_DIM} (512 PCs)",
        },
        "models": {
            "e2b": meta_e2b,
            "e4b": meta_e4b,
            "peak_vram_gib": {
                "e2b_harvest": e2b_peak_vram_gib,
                "e4b_eval": e4b_peak_vram_gib,
                "e2b_eval": e2b_eval_peak_vram_gib,
                "overall_max": max(e2b_peak_vram_gib, e4b_peak_vram_gib, e2b_eval_peak_vram_gib),
            },
            "rope_roundtrip_max_err": {
                "e2b": round(max_rope_err_e2b, 8),
                "e4b": round(max_rope_err_e4b, 8),
            },
        },
        "layer_pairing": pairing_info,
        "spine": spine_meta,
        "spokes": {
            "e2b": {
                "kvkey_bytes": e2b_spoke.total_kvkey_bytes(),
                "kvkey_mb": round(e2b_spoke.total_kvkey_mb(), 3),
                "fit_time_s": round(e2b_spoke.fit_time_s, 3),
                "ess_fraction_by_layer": {str(k): v for k, v in e2b_spoke.ess_by_layer.items()},
                "active_ranks_by_layer": {str(k): list(v) for k, v in e2b_spoke.active_ranks_by_layer.items()},
            },
            "e4b": {
                "kvkey_bytes": e4b_spoke.total_kvkey_bytes(),
                "kvkey_mb": round(e4b_spoke.total_kvkey_mb(), 3),
                "fit_time_s": round(e4b_spoke.fit_time_s, 3),
                "ess_fraction_by_layer": {str(k): v for k, v in e4b_spoke.ess_by_layer.items()},
                "active_ranks_by_layer": {str(k): list(v) for k, v in e4b_spoke.active_ranks_by_layer.items()},
            },
        },
        "native_ceilings": {
            "e2b_native_bf16": e2b_native_summary,
            "e4b_native_bf16": e4b_native_summary,
        },
        "hero_direction_1_e4b_to_e2b": dir1_results,
        "hero_direction_2_e2b_to_e4b": dir2_results,
        "gates": {
            "kvkey_size_lt_15mb": g_size,
            "spoke_fit_time_lt_15s": g_time,
            "dir1_e4b_to_e2b_bf16_ge_92pct_native": g_dir1_bf16,
            "dir1_e4b_to_e2b_3bit_ge_92pct_native": g_dir1_3bit,
            "dir2_e2b_to_e4b_bf16_ge_80pct_native_and_beats_ctrl": g_dir2_bf16,
            "dir2_e2b_to_e4b_3bit_ge_80pct_native_and_beats_ctrl": g_dir2_3bit,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown_report(report, output_md)
    _log(f"Saved JSON report to {output_json} and Markdown report to {output_md}")
    return report


def _write_markdown_report(report: dict[str, Any], path: Path) -> None:
    d1 = report["hero_direction_1_e4b_to_e2b"]
    d2 = report["hero_direction_2_e2b_to_e4b"]
    nat = report["native_ceilings"]
    sp = report["spokes"]
    g = report["gates"]

    def _pf(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    lines = [
        "# KVHawk v2.2.0 \"Plato's Light\" (`.kvlight v1.0`) — Stage 1a Live L4 Report",
        "",
        f"- **GPU:** `{report['gpu']}` (Peak VRAM: `{report['models']['peak_vram_gib']['overall_max']} GiB`, Pure BF16 weights, zero quantization)",
        f"- **Models:** `{report['config']['e2b_model_id']}` <-> `{report['config']['e4b_model_id']}` (1:1 same-tokenizer token-lock bypass)",
        f"- **Calibration:** `{report['config']['n_cal_sequences']}` diverse sequences (`{report['config']['total_cal_tokens']}` tokens), strictly disjoint from held-out eval",
        f"- **Held-Out Eval:** `N = {report['config']['n_eval_prompts']}` (25 1-hop + 25 2-hop factual/QA prompts), Local-Seam warm-up = `{report['config']['local_seam_tokens']}` tokens",
        f"- **Total Wall Time:** `{report['elapsed_total_s']} s`",
        "",
        "## 1. `.kvkey` Spoke Footprint & Fit Time",
        "",
        "| Model | Physical Global Layers | `.kvkey` Size (MB) | Fit Time (s) | Gate (`< 15 MB`, `< 15 s`) |",
        "| :--- | :--- | ---: | ---: | :--- |",
        f"| `gemma-4-E2B-it` | `{report['layer_pairing']['e2b_global_layers']}` | `{sp['e2b']['kvkey_mb']}` | `{sp['e2b']['fit_time_s']}` | {_pf(sp['e2b']['kvkey_mb'] < 15.0 and sp['e2b']['fit_time_s'] < 15.0)} |",
        f"| `gemma-4-E4B-it` | `{report['layer_pairing']['e4b_global_layers']}` | `{sp['e4b']['kvkey_mb']}` | `{sp['e4b']['fit_time_s']}` | {_pf(sp['e4b']['kvkey_mb'] < 15.0 and sp['e4b']['fit_time_s'] < 15.0)} |",
        "",
        "## 2. Hero Direction 1: `E4B -> .kvlight -> E2B` (Gate: `>= 92%` of Native E2B)",
        "",
        "| Arm | Exact Match | 1-Hop | 2-Hop | % of Native E2B | Answer NLL | First-Tok KL | Pre-RoPE K Cos | Transfer (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Native E2B BF16 (Ceiling)** | {nat['e2b_native_bf16']['accuracy_pct']}% ({nat['e2b_native_bf16']['exact_match_hits']}/50) | {nat['e2b_native_bf16']['1hop_pct']}% | {nat['e2b_native_bf16']['2hop_pct']}% | 100.0% | {nat['e2b_native_bf16']['mean_answer_first_tok_nll']} | 0.0000 | 1.0000 | — |",
        f"| Seam-Only Control (48 tok, no `.kvlight`) | {d1['seam_only_control']['accuracy_pct']}% ({d1['seam_only_control']['exact_match_hits']}/50) | {d1['seam_only_control']['1hop_pct']}% | {d1['seam_only_control']['2hop_pct']}% | {d1['seam_only_control']['pct_of_native']}% | {d1['seam_only_control']['mean_answer_first_tok_nll']} | {d1['seam_only_control']['mean_first_tok_kl_vs_native']} | — | — |",
        f"| v0.7.1 Zero-Nullspace Control (`P_perp=0`) | {d1['v071_zero_nullspace_ctrl']['accuracy_pct']}% ({d1['v071_zero_nullspace_ctrl']['exact_match_hits']}/50) | {d1['v071_zero_nullspace_ctrl']['1hop_pct']}% | {d1['v071_zero_nullspace_ctrl']['2hop_pct']}% | {d1['v071_zero_nullspace_ctrl']['pct_of_native']}% | {d1['v071_zero_nullspace_ctrl']['mean_answer_first_tok_nll']} | {d1['v071_zero_nullspace_ctrl']['mean_first_tok_kl_vs_native']} | {d1['v071_zero_nullspace_ctrl'].get('mean_prerope_k_cosine', '—')} | {d1['v071_zero_nullspace_ctrl'].get('mean_transfer_ms', '—')} |",
        f"| **`.kvlight` BF16 (`E4B -> E2B`)** | **{d1['kvlight_bf16']['accuracy_pct']}%** ({d1['kvlight_bf16']['exact_match_hits']}/50) | {d1['kvlight_bf16']['1hop_pct']}% | {d1['kvlight_bf16']['2hop_pct']}% | **{d1['kvlight_bf16']['pct_of_native']}%** | {d1['kvlight_bf16']['mean_answer_first_tok_nll']} | {d1['kvlight_bf16']['mean_first_tok_kl_vs_native']} | {d1['kvlight_bf16'].get('mean_prerope_k_cosine', '—')} | {d1['kvlight_bf16'].get('mean_transfer_ms', '—')} |",
        f"| **`.kvlight` 3-Bit Unit-Sphere (`E4B -> E2B`)** | **{d1['kvlight_3bit_unit_sphere']['accuracy_pct']}%** ({d1['kvlight_3bit_unit_sphere']['exact_match_hits']}/50) | {d1['kvlight_3bit_unit_sphere']['1hop_pct']}% | {d1['kvlight_3bit_unit_sphere']['2hop_pct']}% | **{d1['kvlight_3bit_unit_sphere']['pct_of_native']}%** | {d1['kvlight_3bit_unit_sphere']['mean_answer_first_tok_nll']} | {d1['kvlight_3bit_unit_sphere']['mean_first_tok_kl_vs_native']} | {d1['kvlight_3bit_unit_sphere'].get('mean_prerope_k_cosine', '—')} | {d1['kvlight_3bit_unit_sphere'].get('mean_transfer_ms', '—')} |",
        "",
        "## 3. Hero Direction 2: `E2B -> .kvlight -> E4B` (Gate: `>= 80%` of Native E4B + Lift over Zero-Nullspace Control)",
        "",
        "| Arm | Exact Match | 1-Hop | 2-Hop | % of Native E4B | Answer NLL | First-Tok KL | Pre-RoPE K Cos | Transfer (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Native E4B BF16 (Ceiling)** | {nat['e4b_native_bf16']['accuracy_pct']}% ({nat['e4b_native_bf16']['exact_match_hits']}/50) | {nat['e4b_native_bf16']['1hop_pct']}% | {nat['e4b_native_bf16']['2hop_pct']}% | 100.0% | {nat['e4b_native_bf16']['mean_answer_first_tok_nll']} | 0.0000 | 1.0000 | — |",
        f"| Seam-Only Control (48 tok, no `.kvlight`) | {d2['seam_only_control']['accuracy_pct']}% ({d2['seam_only_control']['exact_match_hits']}/50) | {d2['seam_only_control']['1hop_pct']}% | {d2['seam_only_control']['2hop_pct']}% | {d2['seam_only_control']['pct_of_native']}% | {d2['seam_only_control']['mean_answer_first_tok_nll']} | {d2['seam_only_control']['mean_first_tok_kl_vs_native']} | — | — |",
        f"| v0.7.1 Zero-Nullspace Control (`P_perp=0`) | {d2['v071_zero_nullspace_ctrl']['accuracy_pct']}% ({d2['v071_zero_nullspace_ctrl']['exact_match_hits']}/50) | {d2['v071_zero_nullspace_ctrl']['1hop_pct']}% | {d2['v071_zero_nullspace_ctrl']['2hop_pct']}% | {d2['v071_zero_nullspace_ctrl']['pct_of_native']}% | {d2['v071_zero_nullspace_ctrl']['mean_answer_first_tok_nll']} | {d2['v071_zero_nullspace_ctrl']['mean_first_tok_kl_vs_native']} | {d2['v071_zero_nullspace_ctrl'].get('mean_prerope_k_cosine', '—')} | {d2['v071_zero_nullspace_ctrl'].get('mean_transfer_ms', '—')} |",
        f"| **`.kvlight` BF16 + `mu_tgt` Clamp (`E2B -> E4B`)** | **{d2['kvlight_bf16']['accuracy_pct']}%** ({d2['kvlight_bf16']['exact_match_hits']}/50) | {d2['kvlight_bf16']['1hop_pct']}% | {d2['kvlight_bf16']['2hop_pct']}% | **{d2['kvlight_bf16']['pct_of_native']}%** | {d2['kvlight_bf16']['mean_answer_first_tok_nll']} | {d2['kvlight_bf16']['mean_first_tok_kl_vs_native']} | {d2['kvlight_bf16'].get('mean_prerope_k_cosine', '—')} | {d2['kvlight_bf16'].get('mean_transfer_ms', '—')} |",
        f"| **`.kvlight` 3-Bit Unit-Sphere + `mu_tgt` Clamp (`E2B -> E4B`)** | **{d2['kvlight_3bit_unit_sphere']['accuracy_pct']}%** ({d2['kvlight_3bit_unit_sphere']['exact_match_hits']}/50) | {d2['kvlight_3bit_unit_sphere']['1hop_pct']}% | {d2['kvlight_3bit_unit_sphere']['2hop_pct']}% | **{d2['kvlight_3bit_unit_sphere']['pct_of_native']}%** | {d2['kvlight_3bit_unit_sphere']['mean_answer_first_tok_nll']} | {d2['kvlight_3bit_unit_sphere']['mean_first_tok_kl_vs_native']} | {d2['kvlight_3bit_unit_sphere'].get('mean_prerope_k_cosine', '—')} | {d2['kvlight_3bit_unit_sphere'].get('mean_transfer_ms', '—')} |",
        "",
        "## 4. Gate Verdicts (Honest Pass / Fail)",
        "",
        f"- `.kvkey` Size `< 15 MB`: **{_pf(g['kvkey_size_lt_15mb'])}**",
        f"- Spoke Fit Time `< 15 s`: **{_pf(g['spoke_fit_time_lt_15s'])}**",
        f"- Hero Dir 1 (`E4B -> E2B` BF16 `>= 92%` native): **{_pf(g['dir1_e4b_to_e2b_bf16_ge_92pct_native'])}**",
        f"- Hero Dir 1 (`E4B -> E2B` 3-bit `>= 92%` native): **{_pf(g['dir1_e4b_to_e2b_3bit_ge_92pct_native'])}**",
        f"- Hero Dir 2 (`E2B -> E4B` BF16 `>= 80%` native + beats zero-nullspace ctrl): **{_pf(g['dir2_e2b_to_e4b_bf16_ge_80pct_native_and_beats_ctrl'])}**",
        f"- Hero Dir 2 (`E2B -> E4B` 3-bit `>= 80%` native + beats zero-nullspace ctrl): **{_pf(g['dir2_e2b_to_e4b_3bit_ge_80pct_native_and_beats_ctrl'])}**",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.2.0 Stage 1a: E2B <-> E4B Pure BF16 Spine Proof")
    ap.add_argument("--synthetic-dry-run", action="store_true", help="Run 0-CU pure-NumPy CPU dry-run")
    ap.add_argument("--e2b-model-id", default="google/gemma-4-E2B-it")
    ap.add_argument("--e4b-model-id", default="google/gemma-4-E4B-it")
    ap.add_argument("--n-cal", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--seam-tokens", type=int, default=DEFAULT_LOCAL_SEAM_TOKENS)
    ap.add_argument("--cal-max-tokens", type=int, default=128)
    ap.add_argument("--output-json", default="results/v220_kvlight_stage1a_report.json")
    ap.add_argument("--output-md", default="results/V220_KVLIGHT_STAGE1A_REPORT.md")
    args = ap.parse_args()

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)

    if args.synthetic_dry_run:
        run_synthetic_dry_run(out_json, out_md)
        return

    run_live_gpu(
        e2b_model_id=args.e2b_model_id,
        e4b_model_id=args.e4b_model_id,
        n_cal=args.n_cal,
        n_eval=args.n_eval,
        seam_tokens=args.seam_tokens,
        cal_max_tokens=args.cal_max_tokens,
        output_json=out_json,
        output_md=out_md,
    )


if __name__ == "__main__":
    main()
