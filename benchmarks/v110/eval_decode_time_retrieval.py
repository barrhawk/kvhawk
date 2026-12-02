#!/usr/bin/env python3
"""KVHawk v1.1.0 Sprint 2 — Live GPU 3-Arm Proof:
Mid-Sentence Decode-Time Retrieval (`LOCKS-SVD` + `KV-Rescue` + Dynamic 3-Bit `.kvimage` Page-In).

Model: `Qwen/Qwen2.5-Coder-7B-Instruct` (BF16 weights, 28 layers, H_q=28, H_kv=4, D=128)
Workload:
  - Initial mounted 3-bit `.kvimage` repo base (`N_base = 8,192` tokens from `src/kvhawk/*.py`
    + high-level `repo_map.md` listing module names WITHOUT their code or constants).
  - Unmounted 3-bit `.kvimage` store: `32` standalone pre-minted Python modules
    (`16` target modules: `8 in_repo` + `8 unseen_external`; plus `16` distractor modules).
    Each page stores:
      * Pre-RoPE 3-bit `uint32` K planes (`k_pre - k_bias`, BOS-stripped)
      * RoPE-free 3-bit `uint32` V planes (`v - v_bias`, BOS-stripped) -> ZERO-COMPUTE page-in!
      * Rank-4 Int8 `LOCKS-SVD` subspace summary (`U_r ∈ R^{d x 4}`, `~2 KiB` / page)

3-Arm Live GPU Comparison (16 multi-hop code-QA probes):
  - Arm A (Blind / No Mid-Sentence Page-In):
      Generates over the 8K mounted base without `target_file.py` (~0% exact recall).
  - Arm B (Stop -> Tool Call -> Full Re-Prefill Baseline):
      Stops generation, fetches `target_file.py`, re-prefills full `8K + target_file + prompt`,
      and restarts generation (accurate, high re-prefill stall latency).
  - Arm C (KVHawk Mid-Sentence Decode-Time Page-In + LOCKS-SVD + KV-Rescue):
      Starts generating over the 8K 3-bit cache -> mid-sentence `KV-Rescue` trigger runs
      `LOCKS-SVD` (`< 0.5 ms`) -> pages pre-minted 3-bit `.kvimage` block directly into the
      active KV cache (BOS-stripped, virtual offset RoPE applied to K, zero-compute V mount)
      -> finishes the exact answer in ONE uninterrupted decode with `KV-Rescue` loop guard active!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1] if (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists() else Path.cwd()
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from kvhawk.decode_time_retrieval import (
    FixedProjectionIndex,
    KVRescueConfig,
    KVRescueGuard,
    LOCKSSVDIndex,
    MidSentencePageInController,
    evaluate_recall_at_k,
    sha256_text,
)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


# ---------------------------------------------------------------------------
# 16-Probe Multi-Hop Code-QA Benchmark (8 in_repo + 8 unseen_external) + 16 Distractors
# ---------------------------------------------------------------------------

TARGET_PROBES: list[dict[str, str]] = [
    # --- 8 in_repo modules (KVHawk-domain subsystems not in initial 8K base) ---
    {
        "page_id": "inrepo_00",
        "file_path": "kv_wal_compactor.py",
        "domain": "in_repo",
        "answer": "0x4B565739",
        "question": "In kv_wal_compactor.py, what is the exact hex value of WAL_SEGMENT_MAGIC?",
        "code": '''# FILE: kv_wal_compactor.py
"""Write-ahead log segment compactor for 3-bit KV image journals."""
WAL_SEGMENT_MAGIC = "0x4B565739"
WAL_MAX_COMPACT_BATCH = 64
WAL_TOMBSTONE_TTL_SEC = 86400

def verify_wal_header(raw_magic: str, batch_count: int) -> bool:
    if raw_magic != WAL_SEGMENT_MAGIC:
        raise ValueError(f"Corrupt WAL magic {raw_magic}, expected {WAL_SEGMENT_MAGIC}")
    return 0 < batch_count <= WAL_MAX_COMPACT_BATCH
''',
    },
    {
        "page_id": "inrepo_01",
        "file_path": "rope_phase_calibrator.py",
        "domain": "in_repo",
        "answer": "734",
        "question": "In rope_phase_calibrator.py, what is the exact integer value of MAX_PHASE_DRIFT_URAD?",
        "code": '''# FILE: rope_phase_calibrator.py
"""Virtual offset RoPE phase drift calibrator for stitched KV blocks."""
MAX_PHASE_DRIFT_URAD = 734
ROPE_BASE_THETA = 1000000.0
CALIBRATION_PROBE_HEADS = 4

def check_phase_budget(measured_urad: int) -> str:
    if measured_urad > MAX_PHASE_DRIFT_URAD:
        return "RECALIBRATE"
    return "LOCKED"
''',
    },
    {
        "page_id": "inrepo_02",
        "file_path": "quant_lut_builder.py",
        "domain": "in_repo",
        "answer": "1.25e-7",
        "question": "In quant_lut_builder.py, what is the exact value of LLOYD_MAX_CONVERGENCE_EPS?",
        "code": '''# FILE: quant_lut_builder.py
"""Offline 3-bit Lloyd-Max centroid lookup-table synthesizer."""
LLOYD_MAX_CONVERGENCE_EPS = "1.25e-7"
CENTROID_GRID_BITS = 3
MAX_EM_ITERATIONS = 120

def converged(delta: float) -> bool:
    return delta <= float(LLOYD_MAX_CONVERGENCE_EPS)
''',
    },
    {
        "page_id": "inrepo_03",
        "file_path": "nvme_crc_guard.py",
        "domain": "in_repo",
        "answer": "0x8F6E37A0",
        "question": "In nvme_crc_guard.py, what is the exact hex value of CRC32C_POLYNOMIAL_TAG?",
        "code": '''# FILE: nvme_crc_guard.py
"""Hardware-accelerated CRC32C page integrity verifier for NVMe KV blocks."""
CRC32C_POLYNOMIAL_TAG = "0x8F6E37A0"
SECTOR_GRANULARITY_BYTES = 4096
STRICT_SCRUB_INTERVAL_S = 1800

def format_scrub_manifest(page_idx: int) -> dict:
    return {"page": page_idx, "poly_tag": CRC32C_POLYNOMIAL_TAG, "sector": SECTOR_GRANULARITY_BYTES}
''',
    },
    {
        "page_id": "inrepo_04",
        "file_path": "tlb_eviction_policy.py",
        "domain": "in_repo",
        "answer": "3840",
        "question": "In tlb_eviction_policy.py, what is the exact integer value of ARC_GHOST_LIST_CAP?",
        "code": '''# FILE: tlb_eviction_policy.py
"""Adaptive Replacement Cache (ARC) eviction controller for KV TLB slots."""
ARC_GHOST_LIST_CAP = 3840
PINNED_SINK_PAGES = 2
EVICTION_HIGH_WATERMARK = 0.92

def should_trim_ghost(current_ghost_len: int) -> bool:
    return current_ghost_len >= ARC_GHOST_LIST_CAP
''',
    },
    {
        "page_id": "inrepo_05",
        "file_path": "zero_copy_ring.py",
        "domain": "in_repo",
        "answer": "6144",
        "question": "In zero_copy_ring.py, what is the exact integer value of MAX_INFLIGHT_DESCRIPTORS?",
        "code": '''# FILE: zero_copy_ring.py
"""Lock-free DMA submission ring for GPU-direct KV page-in transfers."""
MAX_INFLIGHT_DESCRIPTORS = 6144
DMA_PAGE_STRIDE = 16384
COMPLETION_POLL_US = 15

def ring_has_capacity(active_desc: int) -> bool:
    return active_desc < MAX_INFLIGHT_DESCRIPTORS
''',
    },
    {
        "page_id": "inrepo_06",
        "file_path": "attestation_nonce_mgr.py",
        "domain": "in_repo",
        "answer": "27480",
        "question": "In attestation_nonce_mgr.py, what is the exact integer value of NONCE_ROTATION_EPOCH_SEC?",
        "code": '''# FILE: attestation_nonce_mgr.py
"""HMAC attestation nonce rotation manager for signed KV cartridges."""
NONCE_ROTATION_EPOCH_SEC = 27480
REPLAY_WINDOW_SLOTS = 256
ATTESTATION_ALGO = "HMAC-SHA256"

def needs_rotation(elapsed_sec: int) -> bool:
    return elapsed_sec >= NONCE_ROTATION_EPOCH_SEC
''',
    },
    {
        "page_id": "inrepo_07",
        "file_path": "triton_splitk_tuner.py",
        "domain": "in_repo",
        "answer": "1792",
        "question": "In triton_splitk_tuner.py, what is the exact integer value of SPLITK_MIN_TOKENS_THRESHOLD?",
        "code": '''# FILE: triton_splitk_tuner.py
"""Dynamic split-K occupancy selector for 3-bit Triton decode kernels."""
SPLITK_MIN_TOKENS_THRESHOLD = 1792
DEFAULT_NUM_WARPS = 4
MAX_PARTITIONS = 16

def choose_splits(seq_len: int) -> int:
    if seq_len < SPLITK_MIN_TOKENS_THRESHOLD:
        return 1
    return min(MAX_PARTITIONS, max(2, seq_len // SPLITK_MIN_TOKENS_THRESHOLD))
''',
    },
    # --- 8 unseen_external modules (completely unseen Python domains) ---
    {
        "page_id": "unseen_00",
        "file_path": "billing_prorator.py",
        "domain": "unseen_external",
        "answer": "14820",
        "question": "In billing_prorator.py, what is the exact integer value of PRORATION_GRACE_SECONDS?",
        "code": '''# FILE: billing_prorator.py
"""Mid-cycle SaaS subscription invoice proration calculator."""
PRORATION_GRACE_SECONDS = 14820
CURRENCY_MINOR_UNITS = 100
TAX_ROUNDING_MODE = "HALF_EVEN"

def is_within_grace(delta_seconds: int) -> bool:
    return delta_seconds <= PRORATION_GRACE_SECONDS
''',
    },
    {
        "page_id": "unseen_01",
        "file_path": "thermal_throttler.py",
        "domain": "unseen_external",
        "answer": "88750",
        "question": "In thermal_throttler.py, what is the exact integer value of JUNCTION_CUTOFF_MILLIC?",
        "code": '''# FILE: thermal_throttler.py
"""Embedded SoC die thermal telemetry PID governor."""
JUNCTION_CUTOFF_MILLIC = 88750
SENSOR_SAMPLE_HZ = 250
HYSTERESIS_BAND_MILLIC = 2500

def emergency_clamp_required(temp_millic: int) -> bool:
    return temp_millic >= JUNCTION_CUTOFF_MILLIC
''',
    },
    {
        "page_id": "unseen_02",
        "file_path": "raft_quorum_gate.py",
        "domain": "unseen_external",
        "answer": "475",
        "question": "In raft_quorum_gate.py, what is the exact integer value of MAX_ELECTION_JITTER_MS?",
        "code": '''# FILE: raft_quorum_gate.py
"""Raft consensus leader lease and election timeout gatekeeper."""
MAX_ELECTION_JITTER_MS = 475
HEARTBEAT_INTERVAL_MS = 90
MIN_QUORUM_NODES = 3

def compute_timeout_ms(base_ms: int, jitter_frac: float) -> int:
    return base_ms + int(MAX_ELECTION_JITTER_MS * min(1.0, max(0.0, jitter_frac)))
''',
    },
    {
        "page_id": "unseen_03",
        "file_path": "avionics_altimeter.py",
        "domain": "unseen_external",
        "answer": "318",
        "question": "In avionics_altimeter.py, what is the exact integer value of BARO_HYSTERESIS_PASCALS?",
        "code": '''# FILE: avionics_altimeter.py
"""Dual-redundant pitot-static barometric altitude fusion filter."""
BARO_HYSTERESIS_PASCALS = 318
SEA_LEVEL_ISA_PA = 101325
PITOT_DISAGREE_FLAG = "ALT_SPLIT"

def pressure_drift_exceeded(delta_pa: int) -> bool:
    return abs(delta_pa) > BARO_HYSTERESIS_PASCALS
''',
    },
    {
        "page_id": "unseen_04",
        "file_path": "genomics_kmer_filter.py",
        "domain": "unseen_external",
        "answer": "0xC4A91E73",
        "question": "In genomics_kmer_filter.py, what is the exact hex value of KMER_BLOOM_SALT?",
        "code": '''# FILE: genomics_kmer_filter.py
"""FASTQ short-read k-mer Bloom filter and Phred quality trimmer."""
KMER_BLOOM_SALT = "0xC4A91E73"
MIN_PHRED_QUALITY_FLOOR = 29
DEFAULT_KMER_LEN = 31

def bloom_config() -> dict:
    return {"salt": KMER_BLOOM_SALT, "k": DEFAULT_KMER_LEN, "phred": MIN_PHRED_QUALITY_FLOOR}
''',
    },
    {
        "page_id": "unseen_05",
        "file_path": "orderbook_circuit_breaker.py",
        "domain": "unseen_external",
        "answer": "645",
        "question": "In orderbook_circuit_breaker.py, what is the exact integer value of LULD_BAND_BASIS_POINTS?",
        "code": '''# FILE: orderbook_circuit_breaker.py
"""Limit-Up Limit-Down (LULD) matching engine volatility halt monitor."""
LULD_BAND_BASIS_POINTS = 645
AUCTION_COOLOFF_SEC = 300
MAX_CANCEL_RATIO = 0.85

def triggers_volatility_halt(move_bps: int) -> bool:
    return abs(move_bps) >= LULD_BAND_BASIS_POINTS
''',
    },
    {
        "page_id": "unseen_06",
        "file_path": "satellite_ephemeris.py",
        "domain": "unseen_external",
        "answer": "5310",
        "question": "In satellite_ephemeris.py, what is the exact integer value of EPHEMERIS_STALE_SEC?",
        "code": '''# FILE: satellite_ephemeris.py
"""LEO constellation Two-Line Element (TLE) Keplerian propagator."""
EPHEMERIS_STALE_SEC = 5310
KEPLER_SOLVER_MAX_ITERS = 37
EARTH_MU_KM3_S2 = 398600.4418

def tle_requires_uplink(age_sec: int) -> bool:
    return age_sec > EPHEMERIS_STALE_SEC
''',
    },
    {
        "page_id": "unseen_07",
        "file_path": "robotics_ik_solver.py",
        "domain": "unseen_external",
        "answer": "0.0435",
        "question": "In robotics_ik_solver.py, what is the exact value of SINGULARITY_DAMPING_LAMBDA?",
        "code": '''# FILE: robotics_ik_solver.py
"""6-DOF manipulator damped least-squares inverse kinematics solver."""
SINGULARITY_DAMPING_LAMBDA = "0.0435"
MAX_JOINT_TORQUE_NM = 140.0
IK_CONVERGENCE_MM = 0.25

def damping_factor() -> float:
    return float(SINGULARITY_DAMPING_LAMBDA)
''',
    },
]

DISTRACTOR_PAGES: list[dict[str, str]] = [
    {
        "page_id": f"dist_inrepo_{i:02d}",
        "file_path": name,
        "domain": "in_repo",
        "code": code,
    }
    for i, (name, code) in enumerate(
        [
            ("kv_snapshot_gc.py", '# FILE: kv_snapshot_gc.py\n"""Reference-counted KV snapshot garbage collector."""\nGC_GRACE_EPOCHS = 12\nMAX_RECLAIM_MB = 512\n'),
            ("paged_arena_alloc.py", '# FILE: paged_arena_alloc.py\n"""Slab arena allocator for fixed-size 3-bit KV blocks."""\nSLAB_ALIGNMENT = 256\nFREE_LIST_BUCKETS = 32\n'),
            ("stream_priority_mux.py", '# FILE: stream_priority_mux.py\n"""CUDA stream multiplexer for overlapping DMA and decode."""\nHIGH_PRIO_STREAMS = 2\nLOW_PRIO_STREAMS = 4\n'),
            ("kv_metrics_exporter.py", '# FILE: kv_metrics_exporter.py\n"""Prometheus telemetry exporter for KVHawk daemon."""\nSCRAPE_PORT = 9188\nHISTOGRAM_BUCKETS = 16\n'),
            ("hbm_pressure_probe.py", '# FILE: hbm_pressure_probe.py\n"""VRAM watermark monitor for dynamic block spilling."""\nSPILL_THRESHOLD_PCT = 87\nRECOVERY_PCT = 72\n'),
            ("chunk_hash_manifest.py", '# FILE: chunk_hash_manifest.py\n"""Content-addressed SHA-256 chunk manifest builder."""\nMANIFEST_SCHEMA_VER = 4\nHASH_PREFIX_BYTES = 16\n'),
            ("gqa_head_mapper.py", '# FILE: gqa_head_mapper.py\n"""Grouped-query attention head mapping helper."""\nDEFAULT_GQA_RATIO = 7\nHEAD_DIM_ALIGN = 128\n'),
            ("kv_warm_preloader.py", '# FILE: kv_warm_preloader.py\n"""Background NVMe prefetch worker for hot repo blocks."""\nPREFETCH_QUEUE_DEPTH = 16\nIO_URING_ENTRIES = 128\n'),
        ]
    )
] + [
    {
        "page_id": f"dist_unseen_{i:02d}",
        "file_path": name,
        "domain": "unseen_external",
        "code": code,
    }
    for i, (name, code) in enumerate(
        [
            ("audio_biquad_eq.py", '# FILE: audio_biquad_eq.py\n"""Direct-Form II transposed parametric biquad audio filter."""\nSAMPLE_RATE_HZ = 48000\nDEFAULT_Q_FACTOR = 0.7071\n'),
            ("hydro_dam_spillway.py", '# FILE: hydro_dam_spillway.py\n"""Hydroelectric reservoir spillway gate actuator logic."""\nMAX_CREST_METERS = 214.6\nGATE_SLEW_RATE_MM_S = 18\n'),
            ("rail_signal_interlock.py", '# FILE: rail_signal_interlock.py\n"""Vital railway interlocking track-circuit validator."""\nBLOCK_OCCUPANCY_DEBOUNCE_MS = 620\nFAILSAFE_ASPECT = "RED"\n'),
            ("marine_ais_decoder.py", '# FILE: marine_ais_decoder.py\n"""NMEA-0183 AIS maritime transponder packet parser."""\nMMSI_DIGIT_LEN = 9\nVHF_CHANNEL_A = 161.975\n'),
            ("warehouse_agv_router.py", '# FILE: warehouse_agv_router.py\n"""Multi-agent A* corridor reservation planner for AGVs."""\nGRID_CELL_CM = 50\nDEADLOCK_RETRY_MS = 1200\n'),
            ("solar_mppt_tracker.py", '# FILE: solar_mppt_tracker.py\n"""Perturb-and-observe photovoltaic MPPT DC-DC controller."""\nPWM_SWITCH_KHZ = 100\nSTEP_DUTY_DELTA = 0.005\n'),
            ("clinical_ecg_rpeak.py", '# FILE: clinical_ecg_rpeak.py\n"""Pan-Tompkins QRS complex R-peak detector for ECG streams."""\nREFRACTORY_WINDOW_MS = 200\nBANDPASS_LOW_HZ = 5.0\n'),
            ("seismic_pwave_picker.py", '# FILE: seismic_pwave_picker.py\n"""STA/LTA seismic P-wave arrival trigger for accelerometers."""\nSTA_WINDOW_SEC = 1.5\nLTA_WINDOW_SEC = 30.0\n'),
        ]
    )
]


def _collect_initial_base_corpus(src_dir: Path, all_pages: list[dict[str, str]], target_chars: int = 40_000) -> str:
    """Build the initial mounted ~8K-token repo base + high-level repo_map.md (NO target code!)."""
    repo_map_lines = [
        "# REPO_MAP.md — Unmounted `.kvimage` Module Registry",
        "# The modules below are stored in the KVHawk `.kvimage` store and are NOT inlined in this base context.",
    ]
    for p in all_pages:
        first_doc = p["code"].splitlines()[1] if len(p["code"].splitlines()) > 1 else ""
        repo_map_lines.append(f"- `{p['file_path']}` ({p['domain']}): {first_doc.strip('\"')}")
    parts = ["\n".join(repo_map_lines) + "\n\n"]
    total = len(parts[0])
    for py_file in sorted(src_dir.glob("*.py")):
        if py_file.name == "decode_time_retrieval.py":
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        chunk = f"# === MOUNTED FILE: {py_file.name} ===\n{text}\n\n"
        parts.append(chunk)
        total += len(chunk)
        if total >= target_chars:
            break
    return "".join(parts)


# ---------------------------------------------------------------------------
# Pre-Mint Standalone 3-Bit `.kvimage` Pages (Pre-RoPE K + RoPE-Free V + LOCKS-SVD)
# ---------------------------------------------------------------------------


@dataclass
class PreMintedKVImagePage:
    """Standalone pre-minted 3-bit `.kvimage` page ready for mid-sentence virtual-RoPE page-in."""

    page_id: str
    file_path: str
    domain: str
    num_tokens_raw: int
    bos_strip: int
    num_tokens_effective: int
    # Per-layer dict: {"kp_pre": [1,H_kv,3,W,L], "kn_pre": [1,H_kv,L,1], "vp": [1,H_kv,3,W,L], "vn": [1,H_kv,L,1]}
    layers_3bit: dict[int, dict[str, Any]]
    # Probe-layer Pre-RoPE key vectors [L_eff, H_kv*D] (float32 numpy) for LOCKS-SVD indexing
    probe_vectors: np.ndarray


def _pre_mint_kvimage_page(
    model: Any,
    tokenizer: Any,
    page: dict[str, str],
    codec: Any,
    k_biases: list[Any],
    v_biases: list[Any],
    *,
    probe_layer: int = 20,
    bos_strip: int = 1,
) -> PreMintedKVImagePage:
    """Prefill a standalone module ONCE, strip duplicate BOS sink, and store:
      - Pre-RoPE centered 3-bit K planes (`k_pre - k_bias`)
      - Centered RoPE-free 3-bit V planes (`v - v_bias`)
      - Probe-layer Pre-RoPE key matrix for `LOCKSSVDIndex`
    """
    import torch
    from kvhawk.dual_kv_paging import _get_decoder_layers
    from kvhawk.triton_dual_kv_attn import encode_dual_kv_u32_planes_torch

    device = next(model.parameters()).device
    raw_ids = tokenizer.encode(page["code"], add_special_tokens=False)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    token_ids = [int(bos_id)] + list(raw_ids) if bos_strip > 0 else list(raw_ids)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

    layers = _get_decoder_layers(model)
    captured: dict[int, dict[str, Any]] = {}
    probe_vecs_holder: list[np.ndarray] = []
    originals: list[tuple[Any, Any]] = []

    # Capture pre-layernorm residual stream entering `layers[probe_layer]` (matches `out.hidden_states[probe_layer]`)
    def _probe_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        hs = args[0] if args else kwargs["hidden_states"]
        hs_eff = hs[0, bos_strip:, :].float().detach().cpu().numpy()
        probe_vecs_holder.append(hs_eff.astype(np.float32, copy=False))

    probe_handle = layers[probe_layer].register_forward_pre_hook(_probe_pre_hook, with_kwargs=True)

    for li, layer in enumerate(layers):
        attn = layer.self_attn
        orig_fwd = attn.forward
        originals.append((attn, orig_fwd))

        def _make_capture(mod: Any, layer_idx: int, fallback: Any):
            def _cap_forward(
                hidden_states: Any,
                position_embeddings: Any = None,
                attention_mask: Any = None,
                past_key_values: Any = None,
                **kwargs: Any,
            ):
                input_shape = hidden_states.shape[:-1]
                head_dim = int(mod.head_dim)
                hidden_shape = (*input_shape, -1, head_dim)
                k_pre = mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)  # [1, H_kv, L, D]
                v_raw = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                if getattr(mod, "k_norm", None) is not None:
                    k_pre = mod.k_norm(k_pre)

                # Strip leading BOS sink tokens BEFORE storing `.kvimage` page!
                k_eff = k_pre[:, :, bos_strip:, :].float()
                v_eff = v_raw[:, :, bos_strip:, :].float()
                kb = k_biases[layer_idx]
                vb = v_biases[layer_idx]
                if kb is not None:
                    k_eff = k_eff - kb.view(1, -1, 1, head_dim).float()
                if vb is not None:
                    v_eff = v_eff - vb.view(1, -1, 1, head_dim).float()

                kp_pre, kn_pre = encode_dual_kv_u32_planes_torch(k_eff, codec, layer_idx=layer_idx, kind="k")
                vp, vn = encode_dual_kv_u32_planes_torch(v_eff, codec, layer_idx=layer_idx, kind="v")
                captured[layer_idx] = {
                    "kp_pre": kp_pre.contiguous(),
                    "kn_pre": kn_pre.unsqueeze(-1).contiguous(),  # [1, H_kv, L_eff, 1]
                    "vp": vp.contiguous(),
                    "vn": vn.unsqueeze(-1).contiguous(),
                }

                return fallback(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=None,
                    **kwargs,
                )

            return _cap_forward

        attn.forward = _make_capture(attn, li, orig_fwd)

    try:
        with torch.inference_mode():
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        probe_handle.remove()
        for attn, orig_fwd in originals:
            attn.forward = orig_fwd

    n_raw = len(token_ids)
    n_eff = n_raw - bos_strip
    return PreMintedKVImagePage(
        page_id=page["page_id"],
        file_path=page["file_path"],
        domain=page["domain"],
        num_tokens_raw=n_raw,
        bos_strip=bos_strip,
        num_tokens_effective=n_eff,
        layers_3bit=captured,
        probe_vectors=probe_vecs_holder[0],
    )


def _page_in_kvimage_with_virtual_rope(
    page: PreMintedKVImagePage,
    virtual_pos_start: int,
    codec: Any,
    inv_freq: Any,
    attention_scaling: float,
) -> tuple[dict[int, dict[str, Any]], float]:
    """Mount a pre-minted 3-bit `.kvimage` page at `virtual_pos_start`:
      - `V` planes: ZERO-COMPUTE pointer mount (`0.0 ms`!)
      - `K` planes: unpack Pre-RoPE 3-bit K -> apply `_apply_rope_neox` at
        `[virtual_pos_start, virtual_pos_start + L_eff)` -> repack 3-bit `uint32` planes!
    """
    import torch
    from kvhawk.triton_dual_kv_attn import (
        _apply_rope_neox,
        compute_rope_cos_sin_from_inv_freq,
        decode_dual_kv_u32_planes_torch,
        encode_dual_kv_u32_planes_torch,
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    n_eff = page.num_tokens_effective
    device = page.layers_3bit[0]["kp_pre"].device
    pos_ids = torch.arange(virtual_pos_start, virtual_pos_start + n_eff, device=device, dtype=torch.long)
    cos, sin = compute_rope_cos_sin_from_inv_freq(
        pos_ids, inv_freq, attention_scaling=attention_scaling, dtype=torch.float32
    )  # [1, 1, L_eff, D]

    mounted_layers: dict[int, dict[str, Any]] = {}
    with torch.inference_mode():
        for li, blk in page.layers_3bit.items():
            # 1. Unpack Pre-RoPE 3-bit K -> apply virtual offset RoPE -> repack 3-bit uint32
            k_pre_f32 = decode_dual_kv_u32_planes_torch(
                blk["kp_pre"], blk["kn_pre"].squeeze(-1), codec, layer_idx=li, kind="k"
            )
            k_roped = _apply_rope_neox(k_pre_f32, cos, sin)
            kp_roped, kn_roped = encode_dual_kv_u32_planes_torch(k_roped, codec, layer_idx=li, kind="k")
            # 2. V is RoPE-free -> direct zero-compute mount!
            mounted_layers[li] = {
                "ki": kp_roped.contiguous(),
                "kn": kn_roped.unsqueeze(-1).contiguous(),
                "vi": blk["vp"],  # zero-compute pointer mount!
                "vn": blk["vn"],
            }

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return mounted_layers, elapsed_ms


# ---------------------------------------------------------------------------
# Multi-Pool Dynamic 3-Bit Attention Context (Base 3-bit + Dynamic Paged 3-bit + BF16 Live)
# ---------------------------------------------------------------------------


class DynamicDecodeRetrievalContext:
    """Patches Qwen2.5-Coder-7B attention to attend over:
      1. Mounted 8K 3-bit base (`PreallocDualKV3BitCache`, `pos_offset = 0`)
      2. Zero or more dynamically paged-in 3-bit `.kvimage` blocks (each with its own `pos_offset`)
      3. BF16 live tail (prompt + generated decode tokens)
    AND records the probe-layer Pre-RoPE key vector (`k_pre - k_bias`) on every forward step
    with ZERO extra forward passes so `LOCKSSVDIndex` can score live mid-decode queries!
    """

    def __init__(self, model: Any, cache: Any, *, probe_layer: int = 20) -> None:
        self.model = model
        self.cache = cache
        self.probe_layer = int(probe_layer)
        self.paged_blocks: list[dict[str, Any]] = []  # [{"layers": ..., "pos_offset": int, "n_tokens": int}]
        self.probe_k_history: list[np.ndarray] = []
        self._originals: list[tuple[Any, Any]] = []
        self._probe_handle: Any = None

    def clear_paged_blocks(self) -> None:
        self.paged_blocks.clear()
        self.probe_k_history.clear()

    def mount_paged_block(self, mounted_layers: dict[int, dict[str, Any]], pos_offset: int, n_tokens: int) -> None:
        self.paged_blocks.append(
            {
                "layers": mounted_layers,
                "pos_offset": int(pos_offset),
                "n_tokens": int(n_tokens),
            }
        )

    def get_recent_query_window(self, last_n: int = 28) -> np.ndarray:
        """Return the most recent `last_n` prompt/decode probe-layer Pre-RoPE key vectors `(W, d)`."""
        if not self.probe_k_history:
            raise RuntimeError("No probe vectors captured yet")
        stacked = np.vstack(self.probe_k_history)
        return stacked[-last_n:].astype(np.float32, copy=False)

    def __enter__(self) -> DynamicDecodeRetrievalContext:
        import torch
        from kvhawk.dual_kv_paging import _get_decoder_layers
        from kvhawk.triton_dual_kv_attn import (
            _apply_rope_neox,
            _bf16_live_attention_lse,
            dual_kv_3bit_parallel_broadcast_decode,
            dual_kv_decode_u32_triton,
            dual_kv_prefill_chunked_3bit_lse,
            merge_two_pool_lse,
        )
        stream_zeros_cache: dict[int, Any] = {}

        def _get_zero_stream_ids(n_tok: int, dev: Any) -> Any:
            t = stream_zeros_cache.get(n_tok)
            if t is None:
                t = torch.zeros((n_tok,), dtype=torch.int32, device=dev)
                stream_zeros_cache[n_tok] = t
            return t

        layers = _get_decoder_layers(self.model)
        cache = self.cache
        ctx = self

        def _combine_lse(lse_a: Any, lse_b: Any) -> Any:
            m = torch.maximum(lse_a, lse_b)
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            return m_safe + torch.log(
                (
                    torch.where(torch.isfinite(lse_a), torch.exp(lse_a - m_safe), torch.zeros_like(m_safe))
                    + torch.where(torch.isfinite(lse_b), torch.exp(lse_b - m_safe), torch.zeros_like(m_safe))
                ).clamp(min=1e-12)
            )

        # Capture pre-layernorm residual stream entering `layers[probe_layer]` for LOCKS-SVD
        def _live_probe_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if cache.ingest_mode != "3bit":
                hs = args[0] if args else kwargs["hidden_states"]
                hs_np = hs[0].float().detach().cpu().numpy()
                ctx.probe_k_history.append(hs_np.astype(np.float32, copy=False))

        self._probe_handle = layers[self.probe_layer].register_forward_pre_hook(_live_probe_pre_hook, with_kwargs=True)

        for li, layer in enumerate(layers):
            attn = layer.self_attn
            orig_fwd = attn.forward
            self._originals.append((attn, orig_fwd))

            def _make_patched(mod: Any, layer_idx: int, fallback: Any):
                def _patched_forward(
                    hidden_states: Any,
                    position_embeddings: Any = None,
                    attention_mask: Any = None,
                    past_key_values: Any = None,
                    past_key_value: Any = None,
                    **kwargs: Any,
                ) -> tuple[Any, Any]:
                    pkv = past_key_values if past_key_values is not None else past_key_value
                    if pkv is not cache:
                        return fallback(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            **kwargs,
                        )

                    input_shape = hidden_states.shape[:-1]
                    _, seq_len = int(input_shape[0]), int(input_shape[1])
                    head_dim = int(mod.head_dim)
                    hidden_shape = (*input_shape, -1, head_dim)

                    q = mod.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    k_pre = mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    v = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    if getattr(mod, "q_norm", None) is not None:
                        q = mod.q_norm(q)
                    if getattr(mod, "k_norm", None) is not None:
                        k_pre = mod.k_norm(k_pre)

                    cos, sin = position_embeddings
                    if cos.ndim == 3:
                        cos = cos.unsqueeze(1)
                        sin = sin.unsqueeze(1)
                    q = _apply_rope_neox(q, cos, sin)
                    k = _apply_rope_neox(k_pre, cos, sin)
                    scale = float(getattr(mod, "scaling", head_dim ** -0.5))

                    # Pool 3: BF16 live tail (prompt + generated tokens)
                    lk, lv = cache.append_bf16_live(layer_idx, k, v)
                    o_merged, lse_merged = _bf16_live_attention_lse(
                        q, lk, lv, scale=scale, causal_from_end=(seq_len > 1)
                    )

                    # Pool 1: Mounted 8K 3-bit base
                    views3 = cache.get_3bit_views(layer_idx)
                    if views3 is not None:
                        ki, kn, vi, vn = views3
                        if seq_len == 1:
                            o_3b, lse_3b = dual_kv_decode_u32_triton(
                                q, ki, kn, vi, vn,
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=cache.pos_offset,
                                attention_scaling=cache.attention_scaling,
                                num_splits=cache.num_splits,
                                block_n=cache.block_n,
                                use_bf16_dot=cache.use_bf16_dot,
                                return_lse=True,
                            )
                        else:
                            # Fused single-read Triton broadcast across all `C` live-tail query tokens!
                            n_base_tok = int(ki.shape[4])
                            q_b = q[0].permute(1, 0, 2).unsqueeze(2).contiguous()  # [C, H_q, 1, D]
                            o_b, lse_b = dual_kv_3bit_parallel_broadcast_decode(
                                q_b, ki, kn, vi, vn,
                                _get_zero_stream_ids(n_base_tok, q.device),
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=cache.pos_offset,
                                attention_scaling=cache.attention_scaling,
                                block_m=64,
                                block_n=64,
                                num_stages=1,
                                return_lse=True,
                            )
                            o_3b = o_b.squeeze(2).permute(1, 0, 2).unsqueeze(0)
                            lse_3b = lse_b.squeeze(2).permute(1, 0).unsqueeze(0)
                        o_merged = merge_two_pool_lse(o_merged, lse_merged, o_3b, lse_3b, torch.float32)
                        lse_merged = _combine_lse(lse_merged, lse_3b)

                    # Pool 2: Dynamically paged-in 3-bit `.kvimage` block(s)
                    for pb in ctx.paged_blocks:
                        bl = pb["layers"][layer_idx]
                        p_off = pb["pos_offset"]
                        if seq_len == 1:
                            o_pb, lse_pb = dual_kv_decode_u32_triton(
                                q, bl["ki"], bl["kn"], bl["vi"], bl["vn"],
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=p_off,
                                attention_scaling=cache.attention_scaling,
                                num_splits=1,
                                block_n=cache.block_n,
                                use_bf16_dot=cache.use_bf16_dot,
                                return_lse=True,
                            )
                        else:
                            o_pb, lse_pb = dual_kv_prefill_chunked_3bit_lse(
                                q, bl["ki"], bl["kn"], bl["vi"], bl["vn"],
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=p_off,
                                attention_scaling=cache.attention_scaling,
                            )
                        o_merged = merge_two_pool_lse(o_merged, lse_merged, o_pb, lse_pb, torch.float32)
                        lse_merged = _combine_lse(lse_merged, lse_pb)

                    attn_out = o_merged.to(q.dtype).transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_out = mod.o_proj(attn_out)
                    return attn_out, None

                return _patched_forward

            attn.forward = _make_patched(attn, li, orig_fwd)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._probe_handle is not None:
            self._probe_handle.remove()
            self._probe_handle = None
        for attn, orig_fwd in self._originals:
            attn.forward = orig_fwd
        self._originals.clear()


# ---------------------------------------------------------------------------
# Prompt Builder & Answer Checker
# ---------------------------------------------------------------------------


def _build_probe_prompt(tokenizer: Any, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise code inspection assistant. "
                "Always begin your answer with 'From <filename>, the exact value of <CONSTANT_NAME> is ' followed by the exact constant value from the mounted code."
            ),
        },
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _check_exact_answer(generated: str, expected: str) -> bool:
    return expected.lower() in generated.lower()


def _prefill_base_3bit_cache(
    model: Any,
    base_ids: Any,
    codec: Any,
    k_biases: list[Any],
    v_biases: list[Any],
    inv_freq: Any,
    attn_scaling: float,
    *,
    chunk_size: int = 512,
    probe_layer: int = 20,
) -> tuple[Any, np.ndarray]:
    """Prefill the initial 8K repo base into `PreallocDualKV3BitCache` and return `(cache, base_probe_mean)`."""
    import torch
    from kvhawk.dual_kv_paging import DualKVGeometry, _get_decoder_layers
    from kvhawk.triton_dual_kv_attn import FusedDualKVAttentionContext, PreallocDualKV3BitCache

    device = base_ids.device
    n_base = int(base_ids.shape[1])
    geom = DualKVGeometry.from_hf_config(model.config)
    cache = PreallocDualKV3BitCache(
        geom,
        device=device,
        model_dtype=next(model.parameters()).dtype,
        max_3bit_seq_len=n_base,
        bf16_live_cap=512,
        codec=codec,
        k_biases=k_biases,
        v_biases=v_biases,
        inv_freq=inv_freq,
        attention_scaling=attn_scaling,
        packing="uint32",
    )
    cache.ingest_mode = "3bit"

    # Compute corpus mean of probe_layer residual hidden states (for zero-shot anisotropy centering)
    d_model = int(model.config.hidden_size)
    probe_sum = np.zeros((d_model,), dtype=np.float64)
    probe_cnt = 0
    probe_mod = _get_decoder_layers(model)[probe_layer].self_attn

    def _mean_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any], _out: Any) -> None:
        nonlocal probe_sum, probe_cnt
        hs = args[0] if args else kwargs["hidden_states"]
        flat = hs[0].float().detach().cpu().numpy()
        probe_sum += flat.sum(axis=0, dtype=np.float64)
        probe_cnt += int(flat.shape[0])

    handle = probe_mod.register_forward_hook(_mean_hook, with_kwargs=True)
    try:
        with FusedDualKVAttentionContext(model, cache), torch.inference_mode():
            for start in range(0, n_base, chunk_size):
                end = min(n_base, start + chunk_size)
                chunk = base_ids[:, start:end]
                pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
                _ = model(
                    input_ids=chunk,
                    position_ids=pos,
                    cache_position=pos[0],
                    past_key_values=cache,
                    use_cache=True,
                )
    finally:
        handle.remove()

    cache.ingest_mode = "live"
    base_mean = (probe_sum / max(1, probe_cnt)).astype(np.float32)
    return cache, base_mean


def _run_synthetic_loop_trap_suite() -> dict[str, Any]:
    """Run 10 diverse adversarial loop traps through `KVRescueGuard`."""
    traps: list[tuple[str, list[tuple[int, str]]]] = [
        ("wait_hesitation", [(100 + (i % 2), "Wait... " if i % 2 == 0 else "let me check. ") for i in range(40)]),
        ("single_token_stutter", [(777, " retry") for _ in range(30)]),
        ("3gram_cycle", [(10 + (i % 3), [" the", " value", " is"][i % 3]) for i in range(36)]),
        ("5gram_stall", [(20 + (i % 5), [" Let", " me", " verify", " that", "."][i % 5]) for i in range(40)]),
        ("sentence_loop", [(300 + (i % 8), [" According", " to", " the", " file", ",", " we", " need", " more."][i % 8]) for i in range(48)]),
        ("ellipsis_collapse", [(500, "....") for _ in range(28)]),
        ("comment_repeat", [(600 + (i % 4), [" #", " TODO", ":", " check\n"][i % 4]) for i in range(36)]),
        ("binary_oscillation", [(700 + (i % 2), " yes," if i % 2 == 0 else " no,") for i in range(32)]),
        ("json_key_loop", [(800 + (i % 4), [' "status"', ":", ' "pending"', ","][i % 4]) for i in range(36)]),
        ("6gram_recheck", [(900 + (i % 6), [" Wait,", " actually", " let", " me", " re-read", " it."][i % 6]) for i in range(42)]),
    ]
    caught = 0
    details: list[dict[str, Any]] = []
    for name, seq in traps:
        guard = KVRescueGuard(KVRescueConfig(max_page_ins=0))
        hit_step = -1
        reason = "missed"
        min_lz = 1.0
        for tid, txt in seq:
            dec = guard.step(tid, txt, entropy_bits=0.5)
            min_lz = min(min_lz, dec.lz_ratio)
            if dec.trigger_loop_break:
                hit_step = dec.step_idx
                reason = dec.reason
                caught += 1
                break
        details.append({"trap": name, "caught": hit_step >= 0, "step": hit_step, "reason": reason, "min_lz": round(min_lz, 4)})
    return {
        "total": len(traps),
        "caught": caught,
        "catch_rate": round(caught / len(traps), 4),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.1.0 Sprint 2 — Live Mid-Sentence Decode-Time Retrieval")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--n-base", type=int, default=8192)
    parser.add_argument("--probe-layer", type=int, default=14)
    parser.add_argument("--top-k-mount", type=int, default=1)
    parser.add_argument("--virtual-window", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--src-dir", default=str(REPO_ROOT / "src" / "kvhawk"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "results" / "v110_decode_time_retrieval_report.json"))
    parser.add_argument("--out-md", default=str(REPO_ROOT / "results" / "V110_DECODE_TIME_RETRIEVAL_REPORT.md"))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kvhawk.dual_kv_paging import DualKV3BitCodec, DualKVGeometry, _get_kv_biases, _get_rotary_emb

    t_wall0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required for live v1.1.0 Sprint 2 proof"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mib = round(torch.cuda.get_device_properties(0).total_memory / (2**20), 1)
    print(f"[v1.1.0-dtr] GPU={gpu_name} ({gpu_total_mib} MiB), model={args.model_id}, N_base={args.n_base}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()

    geom = DualKVGeometry.from_hf_config(model.config, model_id=args.model_id)
    codec = DualKV3BitCodec(geom.head_dim, num_layers=geom.num_layers)
    k_biases, v_biases = _get_kv_biases(model, geom)
    rotary_emb = _get_rotary_emb(model)
    inv_freq = rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    attn_scaling = float(getattr(rotary_emb, "attention_scaling", 1.0))

    all_pages = list(TARGET_PROBES) + list(DISTRACTOR_PAGES)
    corpus_text = _collect_initial_base_corpus(Path(args.src_dir), all_pages, target_chars=55_000)
    base_tokens = tokenizer.encode(corpus_text, add_special_tokens=True)
    while len(base_tokens) < args.n_base:
        base_tokens = base_tokens + base_tokens[1:]
    base_tokens = base_tokens[: args.n_base]
    base_ids = torch.tensor([base_tokens], dtype=torch.long, device=device)

    # 1. Prefill initial 8K mounted repo base into 3-bit cache ONCE
    t_pf0 = time.perf_counter()
    cache, base_probe_mean = _prefill_base_3bit_cache(
        model, base_ids, codec, k_biases, v_biases, inv_freq, attn_scaling,
        chunk_size=512, probe_layer=args.probe_layer,
    )
    base_prefill_s = round(time.perf_counter() - t_pf0, 2)
    base_snap = cache.snapshot_live_state()
    print(f"[v1.1.0-dtr] Initial {args.n_base}-tok 3-bit base prefilled in {base_prefill_s}s ({cache.memory_mib():.1f} MiB)", flush=True)

    # 2. Pre-mint all 32 unmounted `.kvimage` pages (Pre-RoPE 3-bit K + RoPE-free 3-bit V) & build LOCKS-SVD index
    t_mint0 = time.perf_counter()
    minted_pages: dict[str, PreMintedKVImagePage] = {}
    for p in all_pages:
        mp = _pre_mint_kvimage_page(
            model, tokenizer, p, codec, k_biases, v_biases,
            probe_layer=args.probe_layer, bos_strip=1,
        )
        minted_pages[p["page_id"]] = mp

    # Compute centering mean strictly from in-repo `.kvimage` pages (ZERO unseen-module leakage!)
    in_repo_raw_vecs = np.vstack(
        [minted_pages[p["page_id"]].probe_vectors for p in all_pages if p["domain"] == "in_repo"]
    )
    in_repo_page_mean = in_repo_raw_vecs.mean(axis=0).astype(np.float32)

    locks_index = LOCKSSVDIndex(rank=4, weighted=False)
    fixed_index = FixedProjectionIndex(proj_dim=4)
    fixed_index.fit(in_repo_raw_vecs - in_repo_page_mean.reshape(1, -1))

    for p in all_pages:
        mp = minted_pages[p["page_id"]]
        locks_index.add_page(
            page_id=mp.page_id,
            file_path=mp.file_path,
            vectors=mp.probe_vectors,
            bos_strip=mp.bos_strip,
            domain=mp.domain,
            global_mean=in_repo_page_mean,
            content_sha256=sha256_text(p["code"]),
        )
        fixed_index.add_page(
            page_id=mp.page_id,
            file_path=mp.file_path,
            vectors=mp.probe_vectors - in_repo_page_mean.reshape(1, -1),
            domain=mp.domain,
        )
    # Warm up LOCKS-SVD contiguous Int8-dequantized scoring pack once before timing probes
    _ = locks_index.query(np.zeros((int(model.config.hidden_size),), dtype=np.float32), top_k=1)
    mint_s = round(time.perf_counter() - t_mint0, 2)
    print(
        f"[v1.1.0-dtr] Pre-minted {len(minted_pages)} 3-bit .kvimage pages in {mint_s}s "
        f"(LOCKS-SVD index={locks_index.total_index_bytes / 1024:.1f} KiB)",
        flush=True,
    )

    # 3. Run 3-Arm Live GPU Evaluation across all 16 probes
    arm_a_records: list[dict[str, Any]] = []
    arm_b_records: list[dict[str, Any]] = []
    arm_c_records: list[dict[str, Any]] = []
    retrieval_queries: list[tuple[np.ndarray, str, str]] = []

    eos_id = tokenizer.eos_token_id
    ctx = DynamicDecodeRetrievalContext(model, cache, probe_layer=args.probe_layer)

    with ctx, torch.inference_mode():
        for p_idx, probe in enumerate(TARGET_PROBES):
            prompt_str = _build_probe_prompt(tokenizer, probe["question"])
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            n_prompt = len(prompt_ids)

            # ---------------- ARM A: Blind (No Mid-Sentence Page-In) ----------------
            cache.restore_live_state(base_snap)
            ctx.clear_paged_blocks()
            pos_p = torch.arange(args.n_base, args.n_base + n_prompt, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=prompt_t, position_ids=pos_p, cache_position=pos_p[0], past_key_values=cache, use_cache=True)
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            gen_a: list[int] = [next_tok]
            cur_pos = args.n_base + n_prompt
            for _ in range(args.max_new_tokens - 1):
                if next_tok == eos_id:
                    break
                tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                out = model(input_ids=tok_t, position_ids=pos_t, cache_position=pos_t[0], past_key_values=cache, use_cache=True)
                next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                gen_a.append(next_tok)
                cur_pos += 1
            text_a = tokenizer.decode(gen_a, skip_special_tokens=True).strip()
            ok_a = _check_exact_answer(text_a, probe["answer"])
            arm_a_records.append(
                {"page_id": probe["page_id"], "file_path": probe["file_path"], "domain": probe["domain"], "correct": ok_a, "output": text_a[:160]}
            )

            # ---------------- ARM C: KVHawk Mid-Sentence Decode-Time Page-In ----------------
            # Reserve virtual RoPE window [N_base, N_base + V_WIN) so mid-sentence `.kvimage`
            # page-in mounts right-aligned flush before the prompt with ZERO position collision
            # and ZERO RoPE discontinuity in the active generated sentence!
            cache.restore_live_state(base_snap)
            ctx.clear_paged_blocks()
            guard = KVRescueGuard(
                KVRescueConfig(
                    tau_entropy_bits=1.8,
                    tau_lz_ratio=0.44,
                    max_page_ins=1,
                    cooldown_tokens=8,
                    min_tokens_before_page_in=2,
                    enable_semantic_cues=True,
                )
            )
            ctrl = MidSentencePageInController(locks_index, guard, top_k_pages=args.top_k_mount)

            p_start = args.n_base + args.virtual_window
            pos_p = torch.arange(p_start, p_start + n_prompt, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=prompt_t, position_ids=pos_p, cache_position=pos_p[0], past_key_values=cache, use_cache=True)
            logits_np = out.logits[0, -1, :].float().detach().cpu().numpy()
            next_tok = int(np.argmax(logits_np))
            gen_c: list[int] = []
            cur_pos = p_start + n_prompt
            page_in_ms = 0.0
            seam_refresh_ms = 0.0
            scoring_ms = 0.0
            triggered = False
            trigger_step = -1
            trigger_reason = "none"
            mounted_files: list[str] = []
            loop_breaks_c = 0
            q_vec_captured: np.ndarray | None = None

            for step in range(args.max_new_tokens):
                tok_text = tokenizer.decode([next_tok], skip_special_tokens=False)
                dec = guard.step(next_tok, tok_text, logits=logits_np)

                if dec.trigger_loop_break:
                    loop_breaks_c += 1
                    break

                # Record token into generated output
                gen_c.append(next_tok)
                if next_tok == eos_id:
                    break

                # If KV-Rescue triggered mid-sentence page-in, mount top-k `.kvimage` block(s) NOW
                # into the reserved virtual RoPE window flush before `p_start`, then perform a tiny
                # HyPIC live-tail seam refresh (ONLY `prompt + gen_c`, ~80 tokens — ZERO re-prefill
                # of the 8K base or the paged-in `.kvimage` block!) and continue decoding seamlessly!
                if dec.trigger_page_in and not triggered:
                    q_vec = ctx.get_recent_query_window(last_n=36) - in_repo_page_mean.reshape(1, -1)
                    q_vec_captured = q_vec
                    ev = ctrl.plan_page_in(
                        q_vec,
                        current_virtual_pos=p_start,
                        step_idx=step,
                        trigger_reason=dec.reason,
                    )
                    if ev is not None:
                        scoring_ms = ev.scoring_ms
                        t_pi_total = 0.0
                        total_page_toks = sum(minted_pages[pid].num_tokens_effective for pid in ev.page_ids)
                        vpos = max(args.n_base, p_start - total_page_toks)
                        for pid in ev.page_ids:
                            mp = minted_pages[pid]
                            mounted_layers, pi_ms = _page_in_kvimage_with_virtual_rope(
                                mp, vpos, codec, inv_freq, attn_scaling
                            )
                            ctx.mount_paged_block(mounted_layers, pos_offset=vpos, n_tokens=mp.num_tokens_effective)
                            vpos += mp.num_tokens_effective
                            t_pi_total += pi_ms
                        page_in_ms = t_pi_total

                        # HyPIC Live-Tail Seam Refresh: refresh ONLY the ~80-token BF16 live tail
                        # (`prompt + partial sentence`) over the untouched 8K 3-bit base + newly
                        # mounted 3-bit `.kvimage` block!
                        torch.cuda.synchronize()
                        t_sr0 = time.perf_counter()
                        cache.restore_live_state(base_snap)
                        tail_ids = prompt_ids + gen_c
                        tail_t = torch.tensor([tail_ids], dtype=torch.long, device=device)
                        pos_tail = torch.arange(p_start, p_start + len(tail_ids), device=device, dtype=torch.long).unsqueeze(0)
                        out = model(
                            input_ids=tail_t,
                            position_ids=pos_tail,
                            cache_position=pos_tail[0],
                            past_key_values=cache,
                            use_cache=True,
                        )
                        torch.cuda.synchronize()
                        seam_refresh_ms = (time.perf_counter() - t_sr0) * 1000.0
                        logits_np = out.logits[0, -1, :].float().detach().cpu().numpy()
                        next_tok = int(np.argmax(logits_np))
                        cur_pos = p_start + len(tail_ids)
                        triggered = True
                        trigger_step = step
                        trigger_reason = dec.reason
                        mounted_files = list(ev.file_paths)
                        continue

                tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                out = model(input_ids=tok_t, position_ids=pos_t, cache_position=pos_t[0], past_key_values=cache, use_cache=True)
                logits_np = out.logits[0, -1, :].float().detach().cpu().numpy()
                next_tok = int(np.argmax(logits_np))
                cur_pos += 1

            # Capture query vector even if probe did not trigger (for complete 16/16 LOCKS-SVD Recall@K eval)
            if q_vec_captured is None:
                q_vec_captured = ctx.get_recent_query_window(last_n=36) - in_repo_page_mean.reshape(1, -1)
            retrieval_queries.append((q_vec_captured, probe["page_id"], probe["domain"]))

            text_c = tokenizer.decode(gen_c, skip_special_tokens=True).strip()
            ok_c = _check_exact_answer(text_c, probe["answer"])
            arm_c_records.append(
                {
                    "page_id": probe["page_id"],
                    "file_path": probe["file_path"],
                    "domain": probe["domain"],
                    "correct": ok_c,
                    "triggered": triggered,
                    "trigger_step": trigger_step,
                    "trigger_reason": trigger_reason,
                    "mounted_files": mounted_files,
                    "target_hit": probe["file_path"] in mounted_files,
                    "scoring_ms": round(scoring_ms, 4),
                    "page_in_ms": round(page_in_ms, 2),
                    "seam_refresh_ms": round(seam_refresh_ms, 2),
                    "total_stall_ms": round(scoring_ms + page_in_ms + seam_refresh_ms, 2),
                    "loop_breaks": loop_breaks_c,
                    "output": text_c[:160],
                }
            )

            print(
                f"[probe {p_idx + 1:02d}/16] {probe['file_path']} ({probe['domain']}) | "
                f"ArmA={'OK' if ok_a else 'MISS'} | ArmC={'OK' if ok_c else 'MISS'} "
                f"(trig={trigger_reason}@{trigger_step}, hit={probe['file_path'] in mounted_files}, "
                f"score={scoring_ms:.3f}ms, pagein={page_in_ms:.1f}ms, seam={seam_refresh_ms:.1f}ms)",
                flush=True,
            )

    # ---------------- ARM B: Stop -> Tool Call -> Full Re-Prefill Baseline ----------------
    # Outside DynamicDecodeRetrievalContext, run real HF BF16 full re-prefill of (8K base + target_file + prompt)
    # and decode the exact answer for all 16 probes!
    print("[v1.1.0-dtr] Running Arm B (Stop -> Tool Call -> Full Re-Prefill Baseline)...", flush=True)
    with torch.inference_mode():
        for p_idx, probe in enumerate(TARGET_PROBES):
            prompt_str = _build_probe_prompt(tokenizer, probe["question"])
            file_ids = tokenizer.encode("\n" + probe["code"] + "\n", add_special_tokens=False)
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            full_ids = torch.tensor([base_tokens + file_ids + prompt_ids], dtype=torch.long, device=device)

            torch.cuda.synchronize()
            t_b0 = time.perf_counter()
            try:
                out_b = model(input_ids=full_ids, use_cache=True, logits_to_keep=1)
            except TypeError:
                out_b = model(input_ids=full_ids, use_cache=True)
            torch.cuda.synchronize()
            reprefill_ms = (time.perf_counter() - t_b0) * 1000.0

            past_kv = out_b.past_key_values
            next_tok = int(torch.argmax(out_b.logits[:, -1, :], dim=-1).item())
            gen_b: list[int] = [next_tok]
            for _ in range(args.max_new_tokens - 1):
                if next_tok == eos_id:
                    break
                tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                out_b = model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
                past_kv = out_b.past_key_values
                next_tok = int(torch.argmax(out_b.logits[:, -1, :], dim=-1).item())
                gen_b.append(next_tok)
            del past_kv, out_b
            torch.cuda.empty_cache()

            text_b = tokenizer.decode(gen_b, skip_special_tokens=True).strip()
            ok_b = _check_exact_answer(text_b, probe["answer"])
            arm_b_records.append(
                {
                    "page_id": probe["page_id"],
                    "file_path": probe["file_path"],
                    "domain": probe["domain"],
                    "correct": ok_b,
                    "reprefill_tokens": int(full_ids.shape[1]),
                    "reprefill_stall_ms": round(reprefill_ms, 2),
                    "output": text_b[:160],
                }
            )
            print(
                f"[armB {p_idx + 1:02d}/16] {probe['file_path']} | ArmB={'OK' if ok_b else 'MISS'} "
                f"| reprefill_stall={reprefill_ms:.1f}ms ({int(full_ids.shape[1])} tok)",
                flush=True,
            )

    # 4. Evaluate LOCKS-SVD vs Fixed Linear Projection on all 16 live mid-decode queries
    # Warm up pack cache
    _ = locks_index.query(retrieval_queries[0][0], top_k=8)
    locks_eval = evaluate_recall_at_k(locks_index, retrieval_queries, ks=(1, 2, 4, 8))
    fixed_eval = evaluate_recall_at_k(fixed_index, retrieval_queries, ks=(1, 2, 4, 8))
    loop_trap_eval = _run_synthetic_loop_trap_suite()

    # Aggregate 3-arm summary
    acc_a = sum(1 for r in arm_a_records if r["correct"]) / len(arm_a_records)
    acc_b = sum(1 for r in arm_b_records if r["correct"]) / len(arm_b_records)
    acc_c = sum(1 for r in arm_c_records if r["correct"]) / len(arm_c_records)

    stall_b_list = [r["reprefill_stall_ms"] for r in arm_b_records]
    stall_c_list = [r["total_stall_ms"] for r in arm_c_records if r["triggered"]]
    pagein_c_list = [r["page_in_ms"] for r in arm_c_records if r["triggered"]]
    seam_c_list = [r["seam_refresh_ms"] for r in arm_c_records if r["triggered"]]
    score_c_list = [r["scoring_ms"] for r in arm_c_records if r["triggered"]]

    mean_stall_b = statistics.mean(stall_b_list)
    mean_stall_c = statistics.mean(stall_c_list) if stall_c_list else 0.0
    speedup_x = round(mean_stall_b / mean_stall_c, 2) if mean_stall_c > 0 else 0.0
    parity_ratio = round(acc_c / acc_b, 4) if acc_b > 0 else 0.0
    total_runaway_loops = sum(r["loop_breaks"] for r in arm_c_records)

    wall_s = round(time.time() - t_wall0, 2)
    report: dict[str, Any] = {
        "benchmark": "kvhawk_v110_sprint2_decode_time_retrieval",
        "model_id": args.model_id,
        "gpu": gpu_name,
        "gpu_total_mib": gpu_total_mib,
        "n_base_tokens": args.n_base,
        "num_store_pages": len(all_pages),
        "num_probes": len(TARGET_PROBES),
        "top_k_mount": args.top_k_mount,
        "probe_layer": args.probe_layer,
        "base_prefill_s": base_prefill_s,
        "store_mint_s": mint_s,
        "locks_svd_index_bytes": locks_index.total_index_bytes,
        "locks_svd_bytes_per_page": round(locks_index.total_index_bytes / len(all_pages), 1),
        "wall_time_s": wall_s,
        "arms_summary": {
            "arm_a_blind": {
                "exact_recall": round(acc_a, 4),
                "correct": sum(1 for r in arm_a_records if r["correct"]),
                "total": len(arm_a_records),
                "stall_ms_mean": 0.0,
            },
            "arm_b_reprefill": {
                "exact_recall": round(acc_b, 4),
                "correct": sum(1 for r in arm_b_records if r["correct"]),
                "total": len(arm_b_records),
                "stall_ms_mean": round(mean_stall_b, 2),
                "stall_ms_median": round(statistics.median(stall_b_list), 2),
            },
            "arm_c_kvhawk_dtr": {
                "exact_recall": round(acc_c, 4),
                "correct": sum(1 for r in arm_c_records if r["correct"]),
                "total": len(arm_c_records),
                "parity_vs_arm_b": parity_ratio,
                "triggered_count": sum(1 for r in arm_c_records if r["triggered"]),
                "target_hit_count": sum(1 for r in arm_c_records if r["target_hit"]),
                "scoring_ms_mean": round(statistics.mean(score_c_list), 4) if score_c_list else 0.0,
                "page_in_ms_mean": round(statistics.mean(pagein_c_list), 2) if pagein_c_list else 0.0,
                "seam_refresh_ms_mean": round(statistics.mean(seam_c_list), 2) if seam_c_list else 0.0,
                "stall_ms_mean": round(mean_stall_c, 2),
                "stall_ms_median": round(statistics.median(stall_c_list), 2) if stall_c_list else 0.0,
                "stall_speedup_vs_arm_b_x": speedup_x,
                "live_runaway_loops": total_runaway_loops,
            },
        },
        "locks_svd_vs_fixed_projection": {
            "locks_svd": locks_eval,
            "fixed_projection": fixed_eval,
        },
        "kv_rescue_loop_guard": {
            "live_arm_c_runaway_loops": total_runaway_loops,
            "synthetic_loop_traps": loop_trap_eval,
        },
        "probes": {
            "arm_a": arm_a_records,
            "arm_b": arm_b_records,
            "arm_c": arm_c_records,
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[v1.1.0-dtr] Wrote JSON receipt -> {out_json}", flush=True)
    print(
        f"[v1.1.0-dtr] SUMMARY: ArmA={acc_a:.1%} | ArmB={acc_b:.1%} ({mean_stall_b:.1f}ms) | "
        f"ArmC={acc_c:.1%} ({mean_stall_c:.1f}ms, {speedup_x:.2f}x faster) | "
        f"LOCKS-SVD Unseen R@4={locks_eval['unseen_external']['recall@4']:.1%} vs Fixed={fixed_eval['unseen_external']['recall@4']:.1%} | "
        f"Traps={loop_trap_eval['caught']}/{loop_trap_eval['total']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
