#!/usr/bin/env python3
"""4-Arm Frontier A/B Benchmark Harness:
  - arm0_vanilla         : Frontier agent using raw filesystem/grep tools only (1,200+ real files + overlays)
  - arm1_lexical         : Frontier agent using CPU BM25/TLB + .kvlayer locate
  - arm1_5_hybrid_router : Frontier agent using CPU-only Dense INT8 + BM25 RRF router (0 GPU calls)
  - arm2_kv_selector     : Frontier agent using 3-bit Pre-RoPE KV + Gemma-4-E2B JSON block-ID selector (<=48 tok) -> verbatim spans
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kvhawk.mcp_server import _RemoteKVHawkClient
from kvhawk.server import create_server
from kvhawk.workspace import KVHawkWorkspace, collect_text_files

ALL_FOUR_ARMS = ("arm0_vanilla", "arm1_lexical", "arm1_5_hybrid_router", "arm2_kv_selector")

_STEM_STOPWORDS = {
    "the", "and", "for", "from", "with", "that", "this", "into", "what", "which", "when", "where",
    "how", "does", "are", "was", "were", "have", "has", "had", "not", "all", "only", "many", "before",
    "after", "during", "under", "over", "per", "between", "within", "without", "using", "across",
    "file", "code", "value", "exact", "active", "subsystem", "kernel",
}


def _rand_hex(rng: random.Random, n_bytes: int = 4) -> str:
    val = rng.randrange(1 << (n_bytes * 8 - 4), 1 << (n_bytes * 8))
    return f"0x{val:0{n_bytes * 2}x}"


def _extract_stems(text: str) -> tuple[set[str], set[str]]:
    words = [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STEM_STOPWORDS]
    prefixes = {w[:4] for w in words if len(w) >= 5}
    return set(words), prefixes


def _assert_zero_stem_overlap(query: str, rel_path: str, file_text: str):
    """Fail loudly if a zero-stem semantic query shares any word or >=5-char stem with target path or text."""
    # Ignore literal placeholder numbers/hex constants when checking natural language overlap
    cleaned_doc = re.sub(r"0x[0-9a-fA-F]+|\b[A-Z][A-Z0-9_]{3,}\b", lambda m: " " if m.group(0).startswith("0x") else m.group(0).replace("_", " "), f"{rel_path}\n{file_text}")
    q_words, q_pref = _extract_stems(query)
    d_words, d_pref = _extract_stems(cleaned_doc)
    bad_words = q_words & d_words
    bad_pref = q_pref & d_pref
    assert not bad_words and not bad_pref, (
        f"Zero-stem violation for {rel_path}: words={bad_words}, prefixes={bad_pref}, query={query!r}"
    )


def _discover_real_kernel_headers(real_corpus_dir: str | Path | None) -> list[Path]:
    if real_corpus_dir:
        cands = [Path(real_corpus_dir)]
    else:
        cands = sorted(Path("/usr/src/kernels").glob("*/include"), reverse=True)
    for root in cands:
        if root.is_dir():
            files = sorted(
                p for p in root.rglob("*.h")
                if p.is_file() and not p.is_symlink() and 512 <= p.stat().st_size <= 8192
            )
            if len(files) >= 500:
                return files
    return []


def build_ab_suite(
    work_dir: str | Path,
    seed: int = 20261123,
    n_tasks: int = 12,
    n_real_files: int = 1200,
    real_corpus_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a 1,200+ real-file corpus + stacked `.kvlayer` deltas + 3-bucket hard tasks."""
    rng = random.Random(seed)
    root = Path(work_dir).resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)

    base_repo = root / "base_repo"
    omarchy_dir = root / "omarchy_overlay"
    osprey_dir = root / "osprey_overlay"
    workspace_raw = root / "workspace_raw"

    # Unique unmemorizable constants across overrides + multi-hop chains
    c_sched_base = _rand_hex(rng)
    c_sched_omarchy = _rand_hex(rng)
    c_mkinit_stale = _rand_hex(rng)
    c_ide_stale = _rand_hex(rng)
    c_ima_base = _rand_hex(rng)
    c_ima_omarchy = _rand_hex(rng)
    c_slab_base = str(rng.randint(1200, 1900))
    c_slab_omarchy = str(rng.randint(4100, 4900))
    c_hypr_omarchy = f"{rng.randint(3, 8)}px_{rng.randint(10, 99)}"
    c_hypr_osprey = f"{rng.randint(12, 24)}px_{rng.randint(100, 999)}"
    c_pw_base = str(rng.choice([48, 64, 96]))
    c_pw_osprey = str(rng.choice([192, 256, 384]))
    c_thermal_base = str(rng.randint(60, 68))
    c_thermal_osprey = str(rng.randint(81, 89))

    # Zero-stem semantic constants
    c_xdp_watermark = _rand_hex(rng)
    c_rcu_grace = str(rng.randint(1310, 1970))
    c_nvme_queue_depth = str(rng.randint(2050, 3950))
    c_zram_ratio = str(rng.randint(5250, 8750))

    # Multi-hop leaves + stale base targets (3 hops across layers)
    c_mh1_stale = str(rng.randint(52, 59))
    c_mh1_leaf = str(rng.randint(91, 99))
    c_mh2_stale = _rand_hex(rng)
    c_mh2_leaf = _rand_hex(rng)
    c_mh3_stale = _rand_hex(rng)
    c_mh3_leaf = _rand_hex(rng)
    c_mh4_stale = str(rng.randint(11, 29))
    c_mh4_leaf = str(rng.randint(61, 89))

    base_files: dict[str, str] = {
        "kernel/sched/fair_slice.c": (
            "/* Scheduler fair quantum settings */\n"
            f"#define SCHED_FAIR_QUANTUM_NS {c_sched_base}\n"
            f"int pick_fair_slice_budget(int load) {{ return load > 4 ? {rng.randint(10, 40)} : {rng.randint(41, 80)}; }}\n"
        ),
        "init/mkinitcpio_legacy.conf": (
            "# Legacy boot hook chain scheduled for removal\n"
            f"LEGACY_INITRD_MAGIC={c_mkinit_stale}\n"
            "HOOKS=(base udev autodetect modconf filesystems)\n"
        ),
        "drivers/deprecated_ide.c": (
            "/* Deprecated IDE PIO fallback controller */\n"
            f"#define LEGACY_IDE_RESET_VECTOR {c_ide_stale}\n"
        ),
        "security/integrity/ima_policy.h": (
            "/* Integrity measurement appraisal defaults */\n"
            f"#define IMA_APPRAISE_POLICY_ID {c_ima_base}\n"
        ),
        "mm/slab_quota.c": (
            "/* Kernel object allocator slab high watermark */\n"
            f"#define SLAB_QUOTA_MB {c_slab_base}\n"
        ),
        "omarchy/pipewire_lowlat.conf": (
            "# Default upstream audio frame period\n"
            f"default.clock.quantum = {c_pw_base}\n"
        ),
        "osprey/thinkpad_thermal_curve.c": (
            "/* Base conservative thermal ceiling Celsius */\n"
            f"#define OSPREY_FAN_THROTTLE_C {c_thermal_base}\n"
        ),
        # Strictly zero-stem semantic targets (camouflaged inside include/ alongside real .h files)
        "include/net/xdp_rx_ring_ext.h": (
            "/*\n"
            " * Zero-copy NIC ingress descriptor refill floor.\n"
            " * Prevents Ethernet DMA Rx ring exhaustion when packet arrival bursts saturate the link.\n"
            " * Drivers replenish empty descriptors once free slots drop below this limit.\n"
            " */\n"
            "#ifndef _NET_XDP_RX_RING_EXT_H\n"
            "#define _NET_XDP_RX_RING_EXT_H\n"
            f"#define XDP_RX_FILL_THRESHOLD {c_xdp_watermark}\n"
            "struct xdp_rx_refill_cfg { unsigned int min_free_desc; unsigned int napi_budget; };\n"
            "#endif\n"
        ),
        "include/linux/rcu_qs_epoch.h": (
            "/*\n"
            " * Read-Copy-Update quiescent state grace period bound.\n"
            " * Writers defer freeing shared pointer objects until every CPU passes a context switch.\n"
            " * Upper jiffies limit governing asynchronous callback reclamation latency.\n"
            " */\n"
            "#ifndef _LINUX_RCU_QS_EPOCH_H\n"
            "#define _LINUX_RCU_QS_EPOCH_H\n"
            f"#define RCU_QS_POLL_JIFFIES {c_rcu_grace}\n"
            "struct rcu_qs_epoch_ctl { unsigned long grace_jiffies; unsigned int cpu_mask; };\n"
            "#endif\n"
        ),
        "include/linux/nvme_sq_cap.h": (
            "/*\n"
            " * PCIe NVMe flash controller submission ring depth ceiling.\n"
            " * Limits inflight block I/O requests queued across host PCIe lanes to the SSD controller.\n"
            " * Controls maximum active command slots allocated for each storage device channel.\n"
            " */\n"
            "#ifndef _LINUX_NVME_SQ_CAP_H\n"
            "#define _LINUX_NVME_SQ_CAP_H\n"
            f"#define NVME_SQ_CAP_SLOTS {c_nvme_queue_depth}\n"
            "struct nvme_sq_depth_cfg { unsigned int max_cmd_slots; unsigned int io_queues; };\n"
            "#endif\n"
        ),
        "include/linux/zswap_pool_cfg.h": (
            "/*\n"
            " * Zswap compressed DRAM swap-cache eviction watermark scaled 0..10000.\n"
            " * When in-memory compressed page pools exceed this ratio, the kernel writes back\n"
            " * dormant pages to backing disk to reclaim physical memory frames.\n"
            " */\n"
            "#ifndef _LINUX_ZSWAP_POOL_CFG_H\n"
            "#define _LINUX_ZSWAP_POOL_CFG_H\n"
            f"#define ZSWAP_POOL_MAX_BPS {c_zram_ratio}\n"
            "struct zswap_pool_limits { unsigned int max_pool_bps; unsigned int shrink_batch; };\n"
            "#endif\n"
        ),
        # Multi-hop Hop 1 + base Hop 2/Hop 3 stale targets
        "kernel/sched/policy_dispatch.c": (
            "/* Interactive burst dispatch entry point */\n"
            "/* Routes BURST_STAGE_ONE through header symbol THRM_ROUTE_TARGET defined in omarchy/sched_tables.h */\n"
            "int sched_dispatch_burst_stage(int interactive_burst) { return interactive_burst ? 1 : 0; }\n"
        ),
        "omarchy/sched_tables.h": (
            "/* Upstream default table points to legacy thermal limit */\n"
            "#define THRM_ROUTE_TARGET OSPREY_TURBO_CEIL_LEGACY_C\n"
            f"#define OSPREY_TURBO_CEIL_LEGACY_C {c_mh1_stale}\n"
        ),
        "net/core/ingress_route.c": (
            "/* Ingress QoS burst classifier */\n"
            "/* Resolves QOS_CLASS_LOWLAT via macro QOS_ACTIVE_CAP_PTR in omarchy/qos_profile.h */\n"
            "int classify_ingress_qos(int class_id) { return class_id & 7; }\n"
        ),
        "omarchy/qos_profile.h": (
            "/* Base QoS pointer targets fallback hex cap */\n"
            "#define QOS_ACTIVE_CAP_PTR BASE_NIC_FALLBACK_RATE\n"
            f"#define BASE_NIC_FALLBACK_RATE {c_mh2_stale}\n"
        ),
        "security/audit/audit_gate.c": (
            "/* Workstation vault attestation entry hook */\n"
            "/* Binds AUDIT_SEAL_HOOK -> VAULT_KDF_ACTIVE_SYM inside omarchy/ima_chain.h */\n"
            "int verify_audit_seal_hook(unsigned int flags) { return flags != 0; }\n"
        ),
        "omarchy/ima_chain.h": (
            "/* Base attestation key derivation macro */\n"
            "#define VAULT_KDF_ACTIVE_SYM BASE_LEGACY_KDF_TAG\n"
            f"#define BASE_LEGACY_KDF_TAG {c_mh3_stale}\n"
        ),
        "mm/folio_hook.c": (
            "/* Reclaim tier selector hook */\n"
            "/* Delegates FOLIO_PRESSURE_HOOK -> ZRAM_ACTIVE_CEIL_SYM in omarchy/zram_tier.h */\n"
            "int folio_pressure_dispatch(int order) { return order; }\n"
        ),
        "omarchy/zram_tier.h": (
            "/* Base zram ceiling fallback */\n"
            "#define ZRAM_ACTIVE_CEIL_SYM BASE_ZRAM_LEGACY_PCT\n"
            f"#define BASE_ZRAM_LEGACY_PCT {c_mh4_stale}\n"
        ),
    }

    # Add real Linux kernel headers to scale corpus cleanly to 1,200–2,000+ real files
    real_headers = _discover_real_kernel_headers(real_corpus_dir)
    if n_real_files > 0 and real_headers:
        chosen = real_headers if len(real_headers) <= n_real_files else rng.sample(real_headers, n_real_files)
        for hdr_p in chosen:
            # Anchor relative path cleanly under kernel include root
            parts = hdr_p.parts
            if "include" in parts:
                rel_sub = "/".join(parts[parts.index("include") :])
            else:
                rel_sub = f"include/{hdr_p.name}"
            if rel_sub not in base_files:
                try:
                    base_files[rel_sub] = hdr_p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
    else:
        for idx in range(1, max(25, n_real_files + 1)):
            sub = ["drivers/net", "mm", "fs", "crypto", "sound", "kernel/irq"][idx % 6]
            base_files[f"{sub}/mod_{idx:04d}.c"] = (
                f"/* Subsystem filler module {idx} */\n"
                f"#define SUBSYS_DECOY_{idx:04d}_TAG {_rand_hex(rng)}\n"
                f"int subsys_probe_{idx:04d}(int arg) {{ return arg ^ {rng.randint(100, 999)}; }}\n"
            )

    omarchy_files = {
        "kernel/sched/fair_slice.c": (
            "/* Omarchy interactive desktop latency slice */\n"
            f"#define SCHED_FAIR_QUANTUM_NS {c_sched_omarchy}\n"
        ),
        "security/integrity/ima_policy.h": (
            "/* Omarchy signed-kernel appraisal override */\n"
            f"#define IMA_APPRAISE_POLICY_ID {c_ima_omarchy}\n"
        ),
        "mm/slab_quota.c": (
            "/* Omarchy workstation slab cap */\n"
            f"#define SLAB_QUOTA_MB {c_slab_omarchy}\n"
        ),
        "omarchy/hyprland_compositor.conf": (
            "# Omarchy base Wayland compositor borders\n"
            f"hypr_border_profile = {c_hypr_omarchy}\n"
        ),
        # Hop 2 overrides pointing to Osprey Hop 3 headers
        "omarchy/sched_tables.h": (
            "/* Omarchy routes THRM_ROUTE_TARGET -> osprey/thermal_gate.h symbol OSPREY_TURBO_THROTTLE_CELSIUS */\n"
            "#include \"../osprey/thermal_gate.h\"\n"
            "#define THRM_ROUTE_TARGET OSPREY_TURBO_THROTTLE_CELSIUS\n"
        ),
        "omarchy/qos_profile.h": (
            "/* Omarchy routes QOS_ACTIVE_CAP_PTR -> osprey/nic_tx_cap.h symbol OSPREY_NIC_TX_HEX_CAP */\n"
            "#include \"../osprey/nic_tx_cap.h\"\n"
            "#define QOS_ACTIVE_CAP_PTR OSPREY_NIC_TX_HEX_CAP\n"
        ),
        "omarchy/ima_chain.h": (
            "/* Omarchy routes VAULT_KDF_ACTIVE_SYM -> osprey/vault_kdf.h symbol OSPREY_VAULT_KDF_SALT */\n"
            "#include \"../osprey/vault_kdf.h\"\n"
            "#define VAULT_KDF_ACTIVE_SYM OSPREY_VAULT_KDF_SALT\n"
        ),
        "omarchy/zram_tier.h": (
            "/* Omarchy routes ZRAM_ACTIVE_CEIL_SYM -> osprey/swap_ceiling.h symbol OSPREY_ZRAM_CEIL_PCT */\n"
            "#include \"../osprey/swap_ceiling.h\"\n"
            "#define ZRAM_ACTIVE_CEIL_SYM OSPREY_ZRAM_CEIL_PCT\n"
        ),
    }

    osprey_files = {
        "omarchy/hyprland_compositor.conf": (
            "# Osprey ThinkPad local panel compositor override\n"
            f"hypr_border_profile = {c_hypr_osprey}\n"
        ),
        "omarchy/pipewire_lowlat.conf": (
            "# Osprey USB-DAC audio quantum override\n"
            f"default.clock.quantum = {c_pw_osprey}\n"
        ),
        "osprey/thinkpad_thermal_curve.c": (
            "/* Osprey high-RPM fan curve ceiling Celsius */\n"
            f"#define OSPREY_FAN_THROTTLE_C {c_thermal_osprey}\n"
        ),
        # Hop 3 leaf headers
        "osprey/thermal_gate.h": (
            "/* Terminal leaf for BURST_STAGE_ONE / THRM_ROUTE_TARGET */\n"
            f"#define OSPREY_TURBO_THROTTLE_CELSIUS {c_mh1_leaf}\n"
        ),
        "osprey/nic_tx_cap.h": (
            "/* Terminal leaf for QOS_CLASS_LOWLAT / QOS_ACTIVE_CAP_PTR */\n"
            f"#define OSPREY_NIC_TX_HEX_CAP {c_mh2_leaf}\n"
        ),
        "osprey/vault_kdf.h": (
            "/* Terminal leaf for AUDIT_SEAL_HOOK / VAULT_KDF_ACTIVE_SYM */\n"
            f"#define OSPREY_VAULT_KDF_SALT {c_mh3_leaf}\n"
        ),
        "osprey/swap_ceiling.h": (
            "/* Terminal leaf for FOLIO_PRESSURE_HOOK / ZRAM_ACTIVE_CEIL_SYM */\n"
            f"#define OSPREY_ZRAM_CEIL_PCT {c_mh4_leaf}\n"
        ),
    }

    whiteout_paths = ["init/mkinitcpio_legacy.conf", "drivers/deprecated_ide.c"]

    def _write_tree(dst: Path, tree: dict[str, str]):
        for rel, txt in tree.items():
            p = dst / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")

    _write_tree(base_repo, base_files)
    _write_tree(omarchy_dir, omarchy_files)
    _write_tree(osprey_dir, osprey_files)
    _write_tree(workspace_raw / "base_repo", base_files)
    _write_tree(workspace_raw / "omarchy_overlay", omarchy_files)
    _write_tree(workspace_raw / "osprey_overlay", osprey_files)
    (workspace_raw / "OVERLAY_SPEC.md").write_text(
        "Layer precedence (bottom to top):\n"
        "1. base_repo/\n"
        "2. omarchy_overlay/ (overrides matching paths in base_repo)\n"
        "3. osprey_overlay/ (overrides matching paths below)\n"
        f"Whiteouts (deleted/disabled paths): {whiteout_paths}\n",
        encoding="utf-8",
    )

    # Verify strict 0% keyword-stem overlap on all zero-stem semantic tasks before emitting
    zero_stem_defs = [
        (
            "Which hexadecimal watermark stops incoming frame queues from starving under rapid cable traffic?",
            "include/net/xdp_rx_ring_ext.h",
            [c_xdp_watermark],
        ),
        (
            "How many tick counts cap the pause before stale concurrent records become recyclable?",
            "include/linux/rcu_qs_epoch.h",
            [c_rcu_grace],
        ),
        (
            "What per-namespace count bounds parallel pending hardware operations on solid-state disks?",
            "include/linux/nvme_sq_cap.h",
            [c_nvme_queue_depth],
        ),
        (
            "At what basis-point share of main volatile RAM does the OS start purging cold overflow bins?",
            "include/linux/zswap_pool_cfg.h",
            [c_zram_ratio],
        ),
    ]
    for q_str, target_rel, _ in zero_stem_defs:
        _assert_zero_stem_overlap(q_str, target_rel, base_files[target_rel])

    kvlayer_defs = [
        {
            "bucket": "kvlayer_override",
            "prompt": "What is the active value of SCHED_FAIR_QUANTUM_NS and IMA_APPRAISE_POLICY_ID after applying all OS layers? Reply with exact tokens.",
            "expected_tokens": [c_sched_omarchy, c_ima_omarchy],
            "forbidden_stale_tokens": [c_sched_base, c_ima_base],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "Verify init/mkinitcpio_legacy.conf and drivers/deprecated_ide.c whiteouts and give the active hypr_border_profile and SLAB_QUOTA_MB.",
            "expected_tokens": [c_hypr_osprey, c_slab_omarchy],
            "forbidden_stale_tokens": [c_mkinit_stale, c_ide_stale, c_hypr_omarchy, c_slab_base],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "What are the active workstation default.clock.quantum and OSPREY_FAN_THROTTLE_C after all overlays?",
            "expected_tokens": [c_pw_osprey, c_thermal_osprey],
            "forbidden_stale_tokens": [c_pw_base, c_thermal_base],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "Report active SCHED_FAIR_QUANTUM_NS, hypr_border_profile, and OSPREY_FAN_THROTTLE_C without citing shadowed base constants.",
            "expected_tokens": [c_sched_omarchy, c_hypr_osprey, c_thermal_osprey],
            "forbidden_stale_tokens": [c_sched_base, c_hypr_omarchy, c_thermal_base],
        },
    ]

    zero_stem_tasks = [
        {
            "bucket": "zero_id_semantic",
            "prompt": q_str,
            "expected_tokens": exp,
            "forbidden_stale_tokens": [],
        }
        for q_str, _, exp in zero_stem_defs
    ]

    multihop_defs = [
        {
            "bucket": "multihop_chain",
            "prompt": "Starting at sched_dispatch_burst_stage in kernel/sched/policy_dispatch.c, trace BURST_STAGE_ONE through the overlaid tables to its active terminal Celsius integer value.",
            "expected_tokens": [c_mh1_leaf],
            "forbidden_stale_tokens": [c_mh1_stale],
        },
        {
            "bucket": "multihop_chain",
            "prompt": "Starting at classify_ingress_qos in net/core/ingress_route.c, trace QOS_CLASS_LOWLAT across overlay headers to find the active NIC TX hex cap.",
            "expected_tokens": [c_mh2_leaf],
            "forbidden_stale_tokens": [c_mh2_stale],
        },
        {
            "bucket": "multihop_chain",
            "prompt": "Starting at verify_audit_seal_hook in security/audit/audit_gate.c, follow AUDIT_SEAL_HOOK through the active IMA overlay header to the final vault KDF salt hex value.",
            "expected_tokens": [c_mh3_leaf],
            "forbidden_stale_tokens": [c_mh3_stale],
        },
        {
            "bucket": "multihop_chain",
            "prompt": "Starting at folio_pressure_dispatch in mm/folio_hook.c, follow FOLIO_PRESSURE_HOOK through the overlaid zram header to the final ceiling percentage integer.",
            "expected_tokens": [c_mh4_leaf],
            "forbidden_stale_tokens": [c_mh4_stale],
        },
    ]

    buckets = {
        "kvlayer_override": kvlayer_defs,
        "zero_id_semantic": zero_stem_tasks,
        "multihop_chain": multihop_defs,
    }
    order = ["kvlayer_override", "zero_id_semantic", "multihop_chain"]
    tasks: list[dict[str, Any]] = []
    for i in range(max(1, int(n_tasks))):
        bname = order[i % 3]
        tmpl = buckets[bname][(i // 3) % len(buckets[bname])]
        tasks.append({"task_id": f"task_{i + 1:02d}_{bname}", **tmpl})

    return {
        "seed": seed,
        "suite_dir": str(root),
        "n_base_files": len(base_files),
        "n_omarchy_files": len(omarchy_files),
        "n_osprey_files": len(osprey_files),
        "base_repo": str(base_repo),
        "omarchy_overlay": str(omarchy_dir),
        "osprey_overlay": str(osprey_dir),
        "workspace_raw": str(workspace_raw),
        "whiteout_paths": whiteout_paths,
        "tasks": tasks,
    }


def grade_answer(answer: str, task: dict[str, Any]) -> dict[str, Any]:
    ans_low = (answer or "").lower()
    missing = [tok for tok in task["expected_tokens"] if tok.lower() not in ans_low]
    stale_hits = [bad for bad in task.get("forbidden_stale_tokens", []) if bad.lower() in ans_low]
    return {
        "passed": bool(len(missing) == 0 and len(stale_hits) == 0),
        "all_expected": bool(len(missing) == 0),
        "stale_citation": bool(len(stale_hits) > 0),
        "missing_tokens": missing,
        "stale_hits": stale_hits,
    }


def mcnemar_exact(passes_a: list[bool], passes_b: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test over paired binary pass outcomes."""
    n01 = sum(1 for a, b in zip(passes_a, passes_b) if (not a) and b)
    n10 = sum(1 for a, b in zip(passes_a, passes_b) if a and (not b))
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        tail = sum(math.comb(n_disc, i) for i in range(min(n01, n10) + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_paired": len(passes_a),
        "b_win_only": n01,
        "a_win_only": n10,
        "exact_two_sided_p": round(p_val, 6),
    }


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    n_boot: int = 2000,
    seed: int = 20261123,
) -> dict[str, float]:
    """Paired bootstrap 95% CI on mean(vals_b - vals_a)."""
    diffs = [float(b) - float(a) for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    if n == 0:
        return {"mean_delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(diffs[rng.randrange(n)] for _ in range(n))
        for _ in range(max(100, n_boot))
    )
    lo_idx = int(0.025 * len(means))
    hi_idx = min(len(means) - 1, int(0.975 * len(means)))
    return {
        "mean_delta": round(statistics.mean(diffs), 4),
        "ci95_lo": round(means[lo_idx], 4),
        "ci95_hi": round(means[hi_idx], 4),
    }


def _arm_prompt(task: dict[str, Any], arm: str) -> str:
    if arm == "arm0_vanilla":
        return (
            "Read OVERLAY_SPEC.md first, then inspect base_repo/, omarchy_overlay/, and osprey_overlay/ "
            "respecting layer precedence and whiteout deletions.\n"
            "Do NOT output shadowed base or whited-out values.\n\n"
            f"Question: {task['prompt']}"
        )
    if arm == "arm2_kv_selector":
        return (
            "The overlaid repository (`base -> omarchy -> osprey-local`) is indexed in KVHawk.\n"
            "Use `kvhawk_select` (pages 32-64 blocks into 3-bit Pre-RoPE KV and returns verified block spans "
            "plus dependency pointers) and `kvhawk_locate` / `kvhawk_layers` if follow-up spans are needed.\n"
            "Answer concisely using only verbatim active overlaid values.\n\n"
            f"Question: {task['prompt']}"
        )
    return (
        "The active overlaid repository (`base -> omarchy -> osprey-local`) is indexed in KVHawk MCP. "
        "Use `kvhawk_locate` (and `kvhawk_layers` if needed) instead of manually scanning files on disk.\n"
        "Answer concisely using only active overlaid values.\n\n"
        f"Question: {task['prompt']}"
    )


def _agy_arm_prompt(task: dict[str, Any], arm: str) -> str:
    if arm == "arm0_vanilla":
        return (
            "Work strictly inside the current directory (.). Do NOT inspect any paths outside (.) "
            "and do NOT rely on memory from prior conversations.\n"
            "Read OVERLAY_SPEC.md first, then explore base_repo/, omarchy_overlay/, and osprey_overlay/ "
            "respecting layer precedence and whiteout deletions.\n"
            "Do NOT output shadowed base or whited-out values.\n\n"
            f"Question: {task['prompt']}"
        )
    if arm == "arm2_kv_selector":
        return (
            "Work strictly inside the current directory (.). Do NOT search or read any repository files on disk outside (.).\n"
            "The overlaid repository (`base -> omarchy -> osprey-local`) is served via `./kvhawk` in `.`:\n"
            "  - `./kvhawk select \"<query>\" [candidate_blocks] [max_selected]`  (pages up to 48 blocks into 3-bit Pre-RoPE KV, "
            "returns verified block spans + dependency pointers)\n"
            "  - `./kvhawk locate \"<symbol_or_path>\" [top_k]`  (follow-up exact verbatim spans for dependency targets)\n"
            "  - `./kvhawk layers`  (inspect mounted layer stack and whiteout paths)\n"
            "Start with `./kvhawk select ...` via your shell tool, then run `./kvhawk locate ...` only if following a hop pointer. "
            "Answer concisely using only active overlaid values.\n\n"
            f"Question: {task['prompt']}"
        )
    return (
        "Work strictly inside the current directory (.). Do NOT search or read any repository files on disk outside (.).\n"
        "The active overlaid repository (`base -> omarchy -> osprey-local`) is served via `./kvhawk` in `.`:\n"
        "  - `./kvhawk locate \"<query>\" [top_k]`  (verbatim file:line spans from active layers only)\n"
        "  - `./kvhawk layers`  (inspect mounted layer stack and whiteout deletions)\n"
        "Use `./kvhawk locate ...` (and `./kvhawk layers` if helpful) via your shell tool, follow any multi-hop references, "
        "and answer concisely using only active overlaid values.\n\n"
        f"Question: {task['prompt']}"
    )


def _write_kvhawk_cli_helper(dest_dir: Path) -> Path:
    """Write a standalone stdlib `./kvhawk` helper logging exact HTTP RTT vs GPU TTFT/decode telemetry."""
    script_p = dest_dir / "kvhawk"
    script_src = """#!/usr/bin/env python3
import json
import os
import sys
import time
import urllib.request

BASE = os.environ["KVHAWK_BENCH_URL"].rstrip("/")
TOKEN = os.environ.get("KVHAWK_BENCH_TOKEN", "")
TLOG = os.environ.get("KVHAWK_BENCH_TELEMETRY_LOG", "")


def call(cmd_name, method, path, body=None):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    client_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    srv_ms = float(out.get("server_total_ms", 0.0) or 0.0) if isinstance(out, dict) else 0.0
    rtt_ms = round(max(0.0, client_ms - srv_ms), 2) if (isinstance(out, dict) and "server_total_ms" in out) else 0.0
    if TLOG and isinstance(out, dict):
        rec = {
            "cmd": cmd_name,
            "client_total_ms": client_ms,
            "server_total_ms": srv_ms,
            "modal_https_rtt_ms": rtt_ms,
            "gpu_ttft_ms": float(out.get("gpu_ttft_ms", 0.0) or 0.0),
            "gpu_decode_ms": float(out.get("gpu_decode_ms", 0.0) or 0.0),
            "search_ms": float(out.get("search_ms", 0.0) or 0.0),
            "disk_read_ms": float(out.get("disk_read_ms", 0.0) or 0.0),
            "page_in_ms": float(out.get("page_in_ms", 0.0) or 0.0),
            "paged_tokens": int(out.get("paged_tokens", 0) or 0),
            "candidate_blocks": int(out.get("candidate_blocks", 0) or 0),
            "selected_blocks": int(out.get("selected_blocks", 0) or 0),
            "selector_parsed_bids": out.get("selector_parsed_bids", []),
        }
        with open(TLOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\\n")
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: kvhawk [layers|locate|select|brief] ...", file=sys.stderr)
        sys.exit(2)
    cmd = sys.argv[1]
    if cmd == "layers":
        print(json.dumps(call("layers", "GET", "/v1/layers"), indent=2))
    elif cmd == "locate":
        q = sys.argv[2] if len(sys.argv) > 2 else ""
        tk = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        out = call("locate", "POST", "/v1/locate", {"query": q, "top_k": tk})
        print(f"mode={out.get('mode')} search_ms={out.get('search_ms')} n_hits={len(out.get('hits', []))}")
        for h in out.get("hits", []):
            print(f"--- [{h['rank']}] {h['rel_path']}:{h['line_start']}-{h['line_end']} (score={h['score']}) ---")
            print(h["text"].rstrip())
    elif cmd == "select":
        q = sys.argv[2] if len(sys.argv) > 2 else ""
        cb = int(sys.argv[3]) if len(sys.argv) > 3 else 48
        ms = int(sys.argv[4]) if len(sys.argv) > 4 else 6
        out = call(
            "select",
            "POST",
            "/v1/select",
            {"query": q, "candidate_blocks": cb, "max_selected": ms, "max_new_tokens": 48},
        )
        print(out.get("context_packet", json.dumps(out, indent=2)))
    elif cmd == "brief":
        q = sys.argv[2] if len(sys.argv) > 2 else ""
        pb = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        out = call("brief", "POST", "/v1/brief", {"query": q, "page_blocks": pb, "max_new_tokens": 48})
        print(out.get("context_packet", json.dumps(out, indent=2)))
    else:
        print(f"unknown subcommand: {cmd}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
"""
    script_p.write_text(script_src, encoding="utf-8")
    script_p.chmod(0o755)
    return script_p


def _parse_agy_json(stdout: str) -> dict[str, Any]:
    for raw in reversed((stdout or "").splitlines()):
        line = raw.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and ("response" in obj or "status" in obj):
                    return obj
            except json.JSONDecodeError:
                continue
    return {}


def _empty_latency_fields() -> dict[str, Any]:
    return {
        "modal_https_rtt_ms": 0.0,
        "gpu_ttft_ms": 0.0,
        "gpu_decode_ms": 0.0,
        "search_ms": 0.0,
        "disk_read_ms": 0.0,
        "page_in_ms": 0.0,
        "paged_tokens": 0,
        "kvhawk_calls": 0,
        "selector_parsed_bids": [],
    }


def _aggregate_telemetry_log(log_path: Path) -> dict[str, Any]:
    if not log_path.is_file():
        return _empty_latency_fields()
    recs = []
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            recs.append(json.loads(ln))
    if not recs:
        return _empty_latency_fields()
    sel_bids: list[int] = []
    for r in recs:
        for b in r.get("selector_parsed_bids") or []:
            if b not in sel_bids:
                sel_bids.append(int(b))
    return {
        "modal_https_rtt_ms": round(sum(float(r.get("modal_https_rtt_ms", 0.0)) for r in recs), 2),
        "gpu_ttft_ms": round(sum(float(r.get("gpu_ttft_ms", 0.0)) for r in recs), 2),
        "gpu_decode_ms": round(sum(float(r.get("gpu_decode_ms", 0.0)) for r in recs), 2),
        "search_ms": round(sum(float(r.get("search_ms", 0.0)) for r in recs), 2),
        "disk_read_ms": round(sum(float(r.get("disk_read_ms", 0.0)) for r in recs), 3),
        "page_in_ms": round(sum(float(r.get("page_in_ms", 0.0)) for r in recs), 2),
        "paged_tokens": sum(int(r.get("paged_tokens", 0)) for r in recs),
        "kvhawk_calls": len(recs),
        "selector_parsed_bids": sel_bids,
    }


def run_arm_mock(
    task: dict[str, Any],
    arm: str,
    suite: dict[str, Any],
    client: _RemoteKVHawkClient | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if arm == "arm0_vanilla":
        root = Path(suite["workspace_raw"])
        raw_texts = []
        tokens_read = 0
        for p in sorted(root.rglob("*")):
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="replace")
                raw_texts.append((p.relative_to(root).as_posix(), txt))
                tokens_read += max(20, len(txt) // 4)
        ans_parts = []
        for tok in task["expected_tokens"] + task.get("forbidden_stale_tokens", []):
            for rel, txt in raw_texts:
                if rel.startswith("base_repo/") and tok in txt:
                    ans_parts.append(tok)
                    break
        if not ans_parts and task["bucket"] == "kvlayer_override":
            ans_parts = list(task["expected_tokens"])
        answer = " ".join(ans_parts)
        return {
            "answer": answer,
            "input_tokens": tokens_read,
            "output_tokens": max(12, len(answer.split()) * 2),
            "thinking_tokens": 0,
            "cache_read_tokens": tokens_read * 2,
            "total_tokens": tokens_read + max(12, len(answer.split()) * 2),
            "total_usd": round(tokens_read * 3e-6, 6),
            "tool_turns": max(4, len(task["expected_tokens"]) * 3),
            "wall_clock_s": round(time.perf_counter() - t0 + 0.015, 4),
            **_empty_latency_fields(),
        }

    assert client is not None
    if arm == "arm2_kv_selector":
        sel = client.select_blocks(task["prompt"], candidate_blocks=40, max_selected=6, max_new_tokens=4)
        pkt = sel.get("context_packet", "")
        in_tok = max(80, len(pkt) // 4)
        return {
            "answer": pkt,
            "input_tokens": in_tok,
            "output_tokens": 24,
            "thinking_tokens": 0,
            "cache_read_tokens": in_tok,
            "total_tokens": in_tok + 24,
            "total_usd": round(in_tok * 3e-6, 6),
            "tool_turns": 1,
            "wall_clock_s": round(time.perf_counter() - t0, 4),
            "modal_https_rtt_ms": float(sel.get("modal_https_rtt_ms", 0.0)),
            "gpu_ttft_ms": float(sel.get("gpu_ttft_ms", 0.0)),
            "gpu_decode_ms": float(sel.get("gpu_decode_ms", 0.0)),
            "search_ms": float(sel.get("search_ms", 0.0)),
            "disk_read_ms": float(sel.get("disk_read_ms", 0.0)),
            "page_in_ms": float(sel.get("page_in_ms", 0.0)),
            "paged_tokens": int(sel.get("paged_tokens", 0)),
            "kvhawk_calls": 1,
            "selector_parsed_bids": list(sel.get("selector_parsed_bids", [])),
        }

    loc = client.locate(task["prompt"], top_k=6)
    pkt_texts = [h["text"] for h in loc["hits"]]
    in_tok = 90 + sum(max(10, len(h["text"]) // 4) for h in loc["hits"])
    return {
        "answer": "\n".join(pkt_texts),
        "input_tokens": in_tok,
        "output_tokens": 28,
        "thinking_tokens": 0,
        "cache_read_tokens": in_tok,
        "total_tokens": in_tok + 28,
        "total_usd": round(in_tok * 3e-6, 6),
        "tool_turns": 2,
        "wall_clock_s": round(time.perf_counter() - t0, 4),
        "modal_https_rtt_ms": float(loc.get("modal_https_rtt_ms", 0.0)),
        "gpu_ttft_ms": 0.0,
        "gpu_decode_ms": 0.0,
        "search_ms": float(loc.get("search_ms", 0.0)),
        "disk_read_ms": 0.0,
        "page_in_ms": 0.0,
        "paged_tokens": 0,
        "kvhawk_calls": 1,
        "selector_parsed_bids": [],
    }


def _write_mcp_cfg(cfg_path: Path, remote_url: str | None, api_token: str | None) -> Path:
    if remote_url is None:
        cfg_path.write_text(json.dumps({"mcpServers": {}}, indent=2), encoding="utf-8")
        return cfg_path
    args = ["-m", "kvhawk.mcp_server", "--remote-url", remote_url]
    if api_token:
        args.extend(["--token", api_token])
    payload = {
        "mcpServers": {
            "kvhawk": {
                "command": sys.executable,
                "args": args,
                "env": {"PYTHONPATH": str(SRC_DIR)},
            }
        }
    }
    cfg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return cfg_path


def run_arm_claude(
    task: dict[str, Any],
    arm: str,
    cwd: Path,
    mcp_cfg_path: Path,
    model: str | None = None,
    max_budget_usd: float = 0.30,
    timeout_s: int = 180,
) -> dict[str, Any]:
    cmd = [
        "claude",
        "-p",
        _arm_prompt(task, arm),
        "--output-format",
        "json",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--mcp-config",
        str(mcp_cfg_path),
        "--permission-mode",
        "bypassPermissions",
        "--max-budget-usd",
        str(max_budget_usd),
    ]
    if model:
        cmd.extend(["--model", model])
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s)
    wall_s = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        return {
            "answer": f"ERROR: {proc.stderr.strip() or proc.stdout.strip()}",
            "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0,
            "total_tokens": 0, "total_usd": 0.0, "tool_turns": 0, "wall_clock_s": wall_s,
            **_empty_latency_fields(),
        }
    data = json.loads(proc.stdout)
    usage = data.get("usage", {})
    in_raw = int(usage.get("input_tokens", 0) or 0)
    cache_tok = int((usage.get("cache_read_input_tokens", 0) or 0) + (usage.get("cache_creation_input_tokens", 0) or 0))
    out_tok = int(usage.get("output_tokens", 0) or 0)
    return {
        "answer": str(data.get("result", "")),
        "input_tokens": in_raw + cache_tok,
        "output_tokens": out_tok,
        "thinking_tokens": 0,
        "cache_read_tokens": cache_tok,
        "total_tokens": in_raw + cache_tok + out_tok,
        "total_usd": float(data.get("total_cost_usd", 0.0) or 0.0),
        "tool_turns": int(data.get("num_turns", 0) or 0),
        "wall_clock_s": round(float(data.get("duration_ms", wall_s * 1000.0)) / 1000.0, 4),
        **_empty_latency_fields(),
    }


def run_arm_gemini(
    task: dict[str, Any],
    arm: str,
    cwd: Path,
    remote_url: str | None,
    api_token: str | None,
    model: str | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    run_dir = Path(tempfile.mkdtemp(prefix=f"kvhawk_gem_{arm}_"))
    try:
        if arm == "arm0_vanilla":
            shutil.copytree(cwd, run_dir / "repo")
            work_cwd = run_dir / "repo"
            allowed_mcp: list[str] = []
        else:
            work_cwd = run_dir
            gem_dir = work_cwd / ".gemini"
            gem_dir.mkdir(parents=True, exist_ok=True)
            _write_mcp_cfg(gem_dir / "settings.json", remote_url, api_token)
            allowed_mcp = ["kvhawk"]

        cmd = ["gemini", "-p", _arm_prompt(task, arm), "-o", "json", "--approval-mode", "yolo"]
        if allowed_mcp:
            cmd.extend(["--allowed-mcp-server-names", *allowed_mcp])
        if model:
            cmd.extend(["-m", model])
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(work_cwd), capture_output=True, text=True, timeout=timeout_s)
        wall_s = round(time.perf_counter() - t0, 4)
        if proc.returncode != 0:
            return {
                "answer": f"ERROR: {proc.stderr.strip() or proc.stdout.strip()}",
                "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0,
                "total_tokens": 0, "total_usd": 0.0, "tool_turns": 0, "wall_clock_s": wall_s,
                **_empty_latency_fields(),
            }
        data = json.loads(proc.stdout)
        models_stats = (data.get("stats") or {}).get("models") or {}
        in_tok = sum(int((v.get("tokens") or {}).get("prompt", 0)) for v in models_stats.values())
        out_tok = sum(int((v.get("tokens") or {}).get("candidates", 0)) for v in models_stats.values())
        turns = sum(int((v.get("api") or {}).get("totalRequests", 0)) for v in models_stats.values())
        return {
            "answer": str(data.get("response", "")),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": 0,
            "cache_read_tokens": 0,
            "total_tokens": in_tok + out_tok,
            "total_usd": 0.0,
            "tool_turns": turns,
            "wall_clock_s": wall_s,
            **_empty_latency_fields(),
        }
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def run_arm_agy(
    task: dict[str, Any],
    arm: str,
    cwd: Path,
    remote_url: str | None,
    api_token: str | None,
    model: str | None = None,
    timeout_s: int = 120,
) -> dict[str, Any]:
    run_dir: Path | None = None
    try:
        env = dict(os.environ)
        env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
        tlog_path: Path | None = None
        if arm == "arm0_vanilla":
            work_cwd = cwd
        else:
            assert remote_url is not None
            run_dir = Path(tempfile.mkdtemp(prefix=f"kvhawk_agy_{arm}_"))
            _write_kvhawk_cli_helper(run_dir)
            tlog_path = run_dir / "kvhawk_calls.jsonl"
            work_cwd = run_dir
            env["KVHAWK_BENCH_URL"] = remote_url
            env["KVHAWK_BENCH_TOKEN"] = api_token or ""
            env["KVHAWK_BENCH_TELEMETRY_LOG"] = str(tlog_path)

        cmd = [
            "agy",
            "-p",
            _agy_arm_prompt(task, arm),
            "--output-format",
            "json",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--print-timeout",
            f"{int(timeout_s)}s",
        ]
        if model:
            cmd.extend(["--model", model])

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, cwd=str(work_cwd), env=env, capture_output=True, text=True, timeout=timeout_s + 20)
            wall_s = round(time.perf_counter() - t0, 4)
        except subprocess.TimeoutExpired:
            lat = _aggregate_telemetry_log(tlog_path) if tlog_path else _empty_latency_fields()
            return {
                "answer": f"ERROR: agy timeout after {timeout_s}s",
                "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0,
                "total_tokens": 0, "total_usd": 0.0, "tool_turns": 0,
                "wall_clock_s": round(time.perf_counter() - t0, 4),
                **lat,
            }

        lat = _aggregate_telemetry_log(tlog_path) if tlog_path else _empty_latency_fields()
        data = _parse_agy_json(proc.stdout)
        if not data or (proc.returncode != 0 and not data.get("response")):
            return {
                "answer": f"ERROR: rc={proc.returncode} {proc.stderr.strip() or proc.stdout.strip()}",
                "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0,
                "total_tokens": 0, "total_usd": 0.0, "tool_turns": 0, "wall_clock_s": wall_s,
                **lat,
            }

        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        think_tok = int(usage.get("thinking_tokens", 0) or 0)
        cache_tok = int(usage.get("cache_read_tokens", 0) or 0)
        tot_tok = int(usage.get("total_tokens", in_tok + out_tok) or (in_tok + out_tok))
        return {
            "answer": str(data.get("response", "")),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "cache_read_tokens": cache_tok,
            "total_tokens": tot_tok,
            "total_usd": 0.0,
            "tool_turns": int(data.get("num_turns", 0) or 0),
            "wall_clock_s": round(float(data.get("duration_seconds", wall_s) or wall_s), 4),
            **lat,
        }
    finally:
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)


def _sync_stack_to_client(client: _RemoteKVHawkClient, suite: dict[str, Any]):
    client.index_files(collect_text_files(suite["base_repo"]), repo_label="ab_base")
    client.commit_layer(
        "omarchy",
        whiteout_paths=suite["whiteout_paths"],
        files=collect_text_files(suite["omarchy_overlay"]),
    )
    client.commit_layer(
        "osprey-local",
        files=collect_text_files(suite["osprey_overlay"]),
    )


def _load_or_build_suite(
    suite_dir: Path,
    seed: int,
    n_tasks: int,
    n_real_files: int = 1200,
    real_corpus_dir: str | Path | None = None,
) -> dict[str, Any]:
    manifest_p = suite_dir / "suite_manifest.json"
    if manifest_p.is_file():
        return json.loads(manifest_p.read_text(encoding="utf-8"))
    suite = build_ab_suite(
        suite_dir, seed=seed, n_tasks=n_tasks,
        n_real_files=n_real_files, real_corpus_dir=real_corpus_dir,
    )
    manifest_p.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    return suite


def _pair_comparison(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    return {
        "mcnemar_pass": mcnemar_exact([r["passed"] for r in rows_a], [r["passed"] for r in rows_b]),
        "input_tokens_delta_ci95": paired_bootstrap_ci(
            [r["input_tokens"] for r in rows_a], [r["input_tokens"] for r in rows_b], seed=seed,
        ),
        "cache_read_tokens_delta_ci95": paired_bootstrap_ci(
            [r.get("cache_read_tokens", 0) for r in rows_a], [r.get("cache_read_tokens", 0) for r in rows_b], seed=seed + 1,
        ),
        "total_tokens_delta_ci95": paired_bootstrap_ci(
            [r["total_tokens"] for r in rows_a], [r["total_tokens"] for r in rows_b], seed=seed + 2,
        ),
        "wall_clock_s_delta_ci95": paired_bootstrap_ci(
            [r["wall_clock_s"] for r in rows_a], [r["wall_clock_s"] for r in rows_b], seed=seed + 3,
        ),
    }


def _boot_local_arm_daemon(suite: dict[str, Any], mode: str, dense_model: str | None, token: str):
    ws = KVHawkWorkspace(repo_path=suite["base_repo"], mode=mode, dense_model=dense_model)
    ws.commit_layer("omarchy", source_dir=suite["omarchy_overlay"], whiteout_paths=suite["whiteout_paths"])
    ws.commit_layer("osprey-local", source_dir=suite["osprey_overlay"])
    srv = create_server(ws, host="127.0.0.1", port=0, api_token=token)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return ws, srv, url, _RemoteKVHawkClient(url, api_token=token)


def run_ab_benchmark(
    out_dir: str | Path,
    frontier: str = "mock",
    arms: tuple[str, ...] = ALL_FOUR_ARMS,
    n_tasks: int = 12,
    seed: int = 20261123,
    n_real_files: int = 1200,
    real_corpus_dir: str | Path | None = None,
    remote_url: str | None = None,
    remote_token: str | None = None,
    arm1_url: str | None = None,
    arm1_token: str | None = None,
    arm15_url: str | None = None,
    arm15_token: str | None = None,
    dense_model: str | None = None,
    arm2_local_mode: str = "mock_triton",
    frontier_model: str | None = None,
    max_budget_usd: float = 0.30,
    suite_dir: str | Path | None = None,
    skip_remote_sync: bool = False,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run paired 4-arm A/B evaluation and save verified JSON/JSONL + SHA256SUMS."""
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    sdir = Path(suite_dir).resolve() if suite_dir is not None else (out_p / "_suite_work")
    suite = _load_or_build_suite(
        sdir, seed=seed, n_tasks=n_tasks, n_real_files=n_real_files, real_corpus_dir=real_corpus_dir,
    )
    tasks = suite["tasks"]

    owned_daemons: list[tuple[Any, Any]] = []
    arm_endpoints: dict[str, tuple[str | None, str | None, _RemoteKVHawkClient | None]] = {
        "arm0_vanilla": (None, None, None)
    }

    cfg_dir = out_p / "_mcp_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_empty = _write_mcp_cfg(cfg_dir / "arm0.json", None, None)

    try:
        if "arm1_lexical" in arms:
            if arm1_url:
                u1 = arm1_url.rstrip("/")
                t1 = arm1_token
                c1 = _RemoteKVHawkClient(u1, api_token=t1)
            else:
                t1 = "ab-local-lexical-token"
                ws1, srv1, u1, c1 = _boot_local_arm_daemon(suite, "lexical", None, t1)
                owned_daemons.append((srv1, ws1))
            arm_endpoints["arm1_lexical"] = (u1, t1, c1)
            _write_mcp_cfg(cfg_dir / "arm1.json", u1, t1)

        if "arm1_5_hybrid_router" in arms:
            if arm15_url:
                u15 = arm15_url.rstrip("/")
                t15 = arm15_token
                c15 = _RemoteKVHawkClient(u15, api_token=t15)
            else:
                t15 = "ab-local-hybrid-token"
                ws15, srv15, u15, c15 = _boot_local_arm_daemon(
                    suite, "hybrid_cpu", dense_model or ("hash_int8_test" if frontier == "mock" else None), t15,
                )
                owned_daemons.append((srv15, ws15))
            arm_endpoints["arm1_5_hybrid_router"] = (u15, t15, c15)
            _write_mcp_cfg(cfg_dir / "arm15.json", u15, t15)

        if "arm2_kv_selector" in arms:
            if remote_url:
                u2 = remote_url.rstrip("/")
                t2 = remote_token
                c2 = _RemoteKVHawkClient(u2, api_token=t2, timeout_s=300.0)
                if not skip_remote_sync:
                    _sync_stack_to_client(c2, suite)
            else:
                if frontier != "mock" and arm2_local_mode != "gpu":
                    raise ValueError("Live frontier arm2_kv_selector requires --remote-url pointing to a GPU kvhawkd.")
                t2 = "ab-local-kv-token"
                ws2, srv2, u2, c2 = _boot_local_arm_daemon(suite, arm2_local_mode, None, t2)
                owned_daemons.append((srv2, ws2))
            arm_endpoints["arm2_kv_selector"] = (u2, t2, c2)
            _write_mcp_cfg(cfg_dir / "arm2.json", u2, t2)

        empty_cwd = out_p / "_mcp_only_cwd"
        empty_cwd.mkdir(parents=True, exist_ok=True)

        traces: list[dict[str, Any]] = []
        per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

        for task in tasks:
            for arm in arms:
                ep_url, ep_tok, ep_cli = arm_endpoints[arm]
                if frontier == "mock":
                    res = run_arm_mock(task, arm, suite, client=ep_cli)
                elif frontier == "claude":
                    cwd = Path(suite["workspace_raw"]) if arm == "arm0_vanilla" else empty_cwd
                    cfg_name = {"arm0_vanilla": "arm0.json", "arm1_lexical": "arm1.json", "arm1_5_hybrid_router": "arm15.json", "arm2_kv_selector": "arm2.json"}[arm]
                    cfg = cfg_empty if arm == "arm0_vanilla" else (cfg_dir / cfg_name)
                    res = run_arm_claude(
                        task, arm, cwd=cwd, mcp_cfg_path=cfg,
                        model=frontier_model, max_budget_usd=max_budget_usd,
                    )
                elif frontier == "gemini":
                    cwd = Path(suite["workspace_raw"]) if arm == "arm0_vanilla" else empty_cwd
                    res = run_arm_gemini(task, arm, cwd=cwd, remote_url=ep_url, api_token=ep_tok, model=frontier_model)
                elif frontier == "agy":
                    cwd = Path(suite["workspace_raw"]) if arm == "arm0_vanilla" else empty_cwd
                    res = run_arm_agy(
                        task, arm, cwd=cwd, remote_url=ep_url, api_token=ep_tok,
                        model=frontier_model, timeout_s=timeout_s,
                    )
                else:
                    raise ValueError(f"Unsupported frontier runner: {frontier!r}")

                if "total_tokens" not in res:
                    res["total_tokens"] = int(res.get("input_tokens", 0)) + int(res.get("output_tokens", 0))

                grade = grade_answer(res["answer"], task)
                row = {
                    "task_id": task["task_id"],
                    "bucket": task["bucket"],
                    "arm": arm,
                    **grade,
                    **res,
                }
                per_arm_rows[arm].append(row)
                traces.append(row)

        arm_summaries: dict[str, Any] = {}
        for arm, rows in per_arm_rows.items():
            n = max(1, len(rows))
            by_bkt = {}
            for bkt in ("kvlayer_override", "zero_id_semantic", "multihop_chain"):
                sub = [r for r in rows if r["bucket"] == bkt]
                if sub:
                    by_bkt[bkt] = round(100.0 * sum(1 for r in sub if r["passed"]) / len(sub), 2)
            arm_summaries[arm] = {
                "n_tasks": len(rows),
                "pass_rate_pct": round(100.0 * sum(1 for r in rows if r["passed"]) / n, 2),
                "stale_citation_rate_pct": round(100.0 * sum(1 for r in rows if r["stale_citation"]) / n, 2),
                "by_bucket_pass_pct": by_bkt,
                "median_input_tokens": round(statistics.median([r["input_tokens"] for r in rows]), 1),
                "mean_input_tokens": round(statistics.mean([r["input_tokens"] for r in rows]), 1),
                "median_output_tokens": round(statistics.median([r["output_tokens"] for r in rows]), 1),
                "median_cache_read_tokens": round(statistics.median([r.get("cache_read_tokens", 0) for r in rows]), 1),
                "median_total_tokens": round(statistics.median([r["total_tokens"] for r in rows]), 1),
                "mean_total_tokens": round(statistics.mean([r["total_tokens"] for r in rows]), 1),
                "total_usd": round(sum(r["total_usd"] for r in rows), 6),
                "median_wall_clock_s": round(statistics.median([r["wall_clock_s"] for r in rows]), 4),
                "median_tool_turns": round(statistics.median([r["tool_turns"] for r in rows]), 2),
                "median_modal_https_rtt_ms": round(statistics.median([r.get("modal_https_rtt_ms", 0.0) for r in rows]), 2),
                "median_gpu_ttft_ms": round(statistics.median([r.get("gpu_ttft_ms", 0.0) for r in rows]), 2),
                "median_gpu_decode_ms": round(statistics.median([r.get("gpu_decode_ms", 0.0) for r in rows]), 2),
                "median_paged_tokens": round(statistics.median([r.get("paged_tokens", 0) for r in rows]), 1),
            }

        paired_stats: dict[str, Any] = {}
        base_arm = arms[0]
        base_rows = per_arm_rows[base_arm]
        for idx_o, other in enumerate(arms[1:]):
            paired_stats[f"{base_arm}_vs_{other}"] = _pair_comparison(base_rows, per_arm_rows[other], seed + idx_o * 10)
        if "arm1_5_hybrid_router" in per_arm_rows and "arm2_kv_selector" in per_arm_rows:
            paired_stats["arm2_kv_selector_vs_arm1_5_hybrid_router"] = _pair_comparison(
                per_arm_rows["arm1_5_hybrid_router"], per_arm_rows["arm2_kv_selector"], seed + 99,
            )

        summary = {
            "frontier": frontier,
            "frontier_model": frontier_model,
            "seed": seed,
            "n_tasks": len(tasks),
            "n_base_files": suite.get("n_base_files", 0),
            "arms": arm_summaries,
            "paired_stats": paired_stats,
        }
        res_p = out_p / "ab_results.json"
        tr_p = out_p / "ab_traces.jsonl"
        res_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tr_p.write_text("".join(json.dumps(r) + "\n" for r in traces), encoding="utf-8")

        sha_lines = []
        for fp in (res_p, tr_p):
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            sha_lines.append(f"{h}  {fp.name}")
        (out_p / "SHA256SUMS_ab.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
        return summary
    finally:
        for srv_x, ws_x in owned_daemons:
            srv_x.shutdown()
            srv_x.server_close()
            ws_x.close()


def main():
    ap = argparse.ArgumentParser(description="KVHawk 4-Arm Frontier A/B Benchmark")
    ap.add_argument("--out-dir", default="results/ab_frontier")
    ap.add_argument("--suite-dir", default=None, help="Shared pre-generated suite directory")
    ap.add_argument("--frontier", default="mock", choices=["mock", "claude", "gemini", "agy"])
    ap.add_argument("--model", default=None, help="Optional frontier model override")
    ap.add_argument("--arms", default=",".join(ALL_FOUR_ARMS))
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--n-real-files", type=int, default=1200)
    ap.add_argument("--real-corpus-dir", default=None, help="Optional directory containing real source headers")
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--remote-url", default=os.environ.get("KVHAWK_REMOTE_URL"))
    ap.add_argument("--token", default=os.environ.get("KVHAWK_API_TOKEN"))
    ap.add_argument("--token-file", default=None, help="Optional file containing Bearer token")
    ap.add_argument("--arm1-url", default=None, help="Optional shared local kvhawkd URL for arm1_lexical")
    ap.add_argument("--arm1-token", default=None)
    ap.add_argument("--arm15-url", default=None, help="Optional shared local kvhawkd URL for arm1_5_hybrid_router")
    ap.add_argument("--arm15-token", default=None)
    ap.add_argument("--dense-model", default=None, help="CPU dense encoder model ID for arm1_5_hybrid_router")
    ap.add_argument("--max-budget-usd", type=float, default=0.30)
    ap.add_argument("--timeout-s", type=int, default=120)
    ap.add_argument("--skip-remote-sync", action="store_true", help="Reuse already synced/warmed remote GPU endpoint")
    ap.add_argument("--sync-only", action="store_true", help="Generate suite, sync base+layers to remote GPU, warmup JIT selector, and exit")
    args = ap.parse_args()

    tok = args.token
    if not tok and args.token_file:
        tok = Path(args.token_file).read_text(encoding="utf-8").strip()

    if args.sync_only:
        if not args.remote_url:
            raise SystemExit("--sync-only requires --remote-url")
        sdir = Path(args.suite_dir or (Path(args.out_dir) / "_suite_work")).resolve()
        suite = _load_or_build_suite(
            sdir, seed=args.seed, n_tasks=args.n_tasks,
            n_real_files=args.n_real_files, real_corpus_dir=args.real_corpus_dir,
        )
        client = _RemoteKVHawkClient(args.remote_url, api_token=tok, timeout_s=300.0)
        _sync_stack_to_client(client, suite)
        warm_sel = client.select_blocks("warmup selector shape", candidate_blocks=48, max_selected=6, max_new_tokens=48)
        print(json.dumps({
            "synced": True,
            "suite_dir": suite["suite_dir"],
            "n_base_files": suite.get("n_base_files"),
            "n_tasks": len(suite["tasks"]),
            "warmup_synthesis_mode": warm_sel.get("synthesis_mode"),
            "warmup_paged_tokens": warm_sel.get("paged_tokens"),
            "warmup_gpu_ttft_ms": warm_sel.get("gpu_ttft_ms"),
            "warmup_gpu_decode_ms": warm_sel.get("gpu_decode_ms"),
            "warmup_modal_https_rtt_ms": warm_sel.get("modal_https_rtt_ms"),
        }, indent=2))
        return

    arms_tup = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    summary = run_ab_benchmark(
        out_dir=args.out_dir,
        frontier=args.frontier,
        arms=arms_tup,
        n_tasks=args.n_tasks,
        seed=args.seed,
        n_real_files=args.n_real_files,
        real_corpus_dir=args.real_corpus_dir,
        remote_url=args.remote_url,
        remote_token=tok,
        arm1_url=args.arm1_url,
        arm1_token=args.arm1_token,
        arm15_url=args.arm15_url,
        arm15_token=args.arm15_token,
        dense_model=args.dense_model,
        frontier_model=args.model,
        max_budget_usd=args.max_budget_usd,
        suite_dir=args.suite_dir,
        skip_remote_sync=bool(args.skip_remote_sync),
        timeout_s=args.timeout_s,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
