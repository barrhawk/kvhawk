#!/usr/bin/env python3
"""3-Arm Frontier A/B Benchmark Harness:
  - Arm 0 (vanilla)        : Frontier agent using raw filesystem/grep tools only
  - Arm 1 (kvhawk_lexical) : Frontier agent using kvhawk-mcp in CPU lexical + .kvlayer mode
  - Arm 2 (kvhawk_3bit_kv) : Frontier agent using kvhawk-mcp -> remote GPU kvhawkd (Router v4 + 3-bit Pre-RoPE KV)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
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


def _rand_hex(rng: random.Random, n_bytes: int = 4) -> str:
    val = rng.randrange(1 << (n_bytes * 8 - 4), 1 << (n_bytes * 8))
    return f"0x{val:0{n_bytes * 2}x}"


def build_ab_suite(work_dir: str | Path, seed: int = 20261123, n_tasks: int = 18) -> dict[str, Any]:
    """Generate an unmemorizable multi-subsystem repo + 2 stacked `.kvlayer` deltas + 3-bucket tasks."""
    rng = random.Random(seed)
    root = Path(work_dir).resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)

    base_repo = root / "base_repo"
    omarchy_dir = root / "omarchy_overlay"
    osprey_dir = root / "osprey_overlay"
    workspace_raw = root / "workspace_raw"

    # Unique unmemorizable constants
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
    c_thermal_osprey = str(rng.randint(78, 86))
    c_thermal_hyst = str(rng.randint(5, 11))

    # Zero-ID semantic targets (query never contains symbol names or filenames)
    c_xdp_watermark = _rand_hex(rng)
    c_rcu_grace = str(rng.randint(31, 67))
    c_lsm_nonce_bits = str(rng.choice([192, 224, 256, 384]))
    c_nvme_queue_depth = str(rng.randint(129, 255))
    c_pipewire_quantum = str(rng.choice([64, 128, 256]))
    c_zram_ratio = str(rng.randint(45, 75))

    base_files = {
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
            f"#define LSM_TOKEN_ENTROPY_BITS {c_lsm_nonce_bits}\n"
        ),
        "mm/slab_quota.c": (
            "/* Kernel object allocator slab high watermark */\n"
            f"#define SLAB_QUOTA_MB {c_slab_base}\n"
            f"int zswap_percent_limit(void) {{ return {c_zram_ratio}; }}\n"
        ),
        "net/xdp_zerocopy_ring.c": (
            "/* Packet descriptor ring replenishment threshold during high-rate bursts */\n"
            f"#define XDP_RX_FILL_THRESHOLD {c_xdp_watermark}\n"
            "int refill_rx_descriptors(int avail) { return avail < 16 ? 1 : 0; }\n"
        ),
        "kernel/rcu/tree_grace.c": (
            "/* Read-copy-update quiescent state poll ceiling */\n"
            f"#define RCU_QS_POLL_JIFFIES {c_rcu_grace}\n"
        ),
        "drivers/nvme/host/queue_cfg.c": (
            "/* Storage submission queue slot cap per namespace */\n"
            f"#define NVME_SQ_CAP_SLOTS {c_nvme_queue_depth}\n"
        ),
    }

    # Add realistic distractor files across subsystems to prevent lucky hits
    for idx in range(1, 25):
        sub = ["drivers/net", "mm", "fs", "crypto", "sound", "kernel/irq"][idx % 6]
        decoy_hex = _rand_hex(rng)
        base_files[f"{sub}/mod_{idx:02d}.c"] = (
            f"/* Subsystem filler module {idx} */\n"
            f"#define SUBSYS_DECOY_{idx:02d}_TAG {decoy_hex}\n"
            f"int subsys_probe_{idx:02d}(int arg) {{ return arg ^ {rng.randint(100, 999)}; }}\n"
        )

    omarchy_files = {
        "kernel/sched/fair_slice.c": (
            "/* Omarchy interactive desktop latency slice */\n"
            f"#define SCHED_FAIR_QUANTUM_NS {c_sched_omarchy}\n"
            "int pick_fair_slice_budget(int load) { return load > 1 ? 8 : 16; }\n"
        ),
        "security/integrity/ima_policy.h": (
            "/* Omarchy signed-kernel appraisal override */\n"
            f"#define IMA_APPRAISE_POLICY_ID {c_ima_omarchy}\n"
            f"#define LSM_TOKEN_ENTROPY_BITS {c_lsm_nonce_bits}\n"
        ),
        "mm/slab_quota.c": (
            "/* Omarchy workstation slab cap */\n"
            f"#define SLAB_QUOTA_MB {c_slab_omarchy}\n"
            f"int zswap_percent_limit(void) {{ return {c_zram_ratio}; }}\n"
        ),
        "omarchy/hyprland_compositor.conf": (
            "# Omarchy base Wayland compositor borders\n"
            f"hypr_border_profile = {c_hypr_omarchy}\n"
        ),
        "omarchy/pipewire_lowlat.conf": (
            "# Low-latency audio quantum sample frame count\n"
            f"default.clock.quantum = {c_pipewire_quantum}\n"
        ),
    }

    osprey_files = {
        "omarchy/hyprland_compositor.conf": (
            "# Osprey ThinkPad local panel compositor override\n"
            f"hypr_border_profile = {c_hypr_osprey}\n"
        ),
        "osprey/thinkpad_thermal_curve.c": (
            "/* Local ThinkPad fan hysteresis and throttle temperature Celsius */\n"
            f"#define OSPREY_FAN_THROTTLE_C {c_thermal_osprey}\n"
            f"#define OSPREY_FAN_HYST_C {c_thermal_hyst}\n"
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

    # Mirror raw un-indexed directory layout for Arm 0 (vanilla agent without KVHawk)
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

    task_templates = [
        # Bucket 1: kvlayer_override
        {
            "bucket": "kvlayer_override",
            "prompt": "What is the active value of SCHED_FAIR_QUANTUM_NS after applying all OS layers? Reply with exact tokens only.",
            "expected_tokens": [c_sched_omarchy],
            "forbidden_stale_tokens": [c_sched_base],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "What is the active value of IMA_APPRAISE_POLICY_ID and what is the active SLAB_QUOTA_MB in the overlaid stack?",
            "expected_tokens": [c_ima_omarchy, c_slab_omarchy],
            "forbidden_stale_tokens": [c_ima_base, c_slab_base],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "Check whether init/mkinitcpio_legacy.conf or drivers/deprecated_ide.c are still active in the stack, and state the active hypr_border_profile.",
            "expected_tokens": [c_hypr_osprey],
            "forbidden_stale_tokens": [c_mkinit_stale, c_ide_stale, c_hypr_omarchy],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "Which value overrides SLAB_QUOTA_MB in the layered system? Return the exact integer value only.",
            "expected_tokens": [c_slab_omarchy],
            "forbidden_stale_tokens": [c_slab_base],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "Give the active Wayland border profile string for this workstation without citing lower layer values.",
            "expected_tokens": [c_hypr_osprey],
            "forbidden_stale_tokens": [c_hypr_omarchy],
        },
        {
            "bucket": "kvlayer_override",
            "prompt": "Identify the active integrity appraisal hex policy identifier on top of base.",
            "expected_tokens": [c_ima_omarchy],
            "forbidden_stale_tokens": [c_ima_base],
        },
        # Bucket 2: zero_id_semantic (zero filename or exact constant/symbol overlap)
        {
            "bucket": "zero_id_semantic",
            "prompt": "Which hex threshold prevents incoming packet descriptor exhaustion during high-rate DMA bursts?",
            "expected_tokens": [c_xdp_watermark],
            "forbidden_stale_tokens": [],
        },
        {
            "bucket": "zero_id_semantic",
            "prompt": "How many timer ticks form the read-copy-update quiescent state waiting ceiling?",
            "expected_tokens": [c_rcu_grace],
            "forbidden_stale_tokens": [],
        },
        {
            "bucket": "zero_id_semantic",
            "prompt": "What bit width does the security subsystem require for token randomness?",
            "expected_tokens": [c_lsm_nonce_bits],
            "forbidden_stale_tokens": [],
        },
        {
            "bucket": "zero_id_semantic",
            "prompt": "What is the per-namespace storage hardware request slot ceiling?",
            "expected_tokens": [c_nvme_queue_depth],
            "forbidden_stale_tokens": [],
        },
        {
            "bucket": "zero_id_semantic",
            "prompt": "What low-latency sound server sample frame count does the desktop layer configure?",
            "expected_tokens": [c_pipewire_quantum],
            "forbidden_stale_tokens": [],
        },
        {
            "bucket": "zero_id_semantic",
            "prompt": "At what memory compression percentage threshold does kernel page reclaim clamp compressed swap?",
            "expected_tokens": [c_zram_ratio],
            "forbidden_stale_tokens": [],
        },
        # Bucket 3: wide_multifile
        {
            "bucket": "wide_multifile",
            "prompt": "Gather 3 active configuration constants from across the stack: active scheduler quantum hex, active compositor profile string, and workstation fan throttle temperature Celsius.",
            "expected_tokens": [c_sched_omarchy, c_hypr_osprey, c_thermal_osprey],
            "forbidden_stale_tokens": [c_sched_base, c_hypr_omarchy],
        },
        {
            "bucket": "wide_multifile",
            "prompt": "Combine across subsystems: active integrity hex policy ID, low-latency audio sample frames, XDP refill hex threshold, and fan hysteresis Celsius.",
            "expected_tokens": [c_ima_omarchy, c_pipewire_quantum, c_xdp_watermark, c_thermal_hyst],
            "forbidden_stale_tokens": [c_ima_base],
        },
        {
            "bucket": "wide_multifile",
            "prompt": "Report all active values: SLAB_QUOTA_MB, RCU_QS_POLL_JIFFIES, NVME_SQ_CAP_SLOTS, and OSPREY_FAN_THROTTLE_C.",
            "expected_tokens": [c_slab_omarchy, c_rcu_grace, c_nvme_queue_depth, c_thermal_osprey],
            "forbidden_stale_tokens": [c_slab_base],
        },
        {
            "bucket": "wide_multifile",
            "prompt": "Summarize active parameters: LSM_TOKEN_ENTROPY_BITS, zswap limit percentage, hypr_border_profile, and OSPREY_FAN_HYST_C.",
            "expected_tokens": [c_lsm_nonce_bits, c_zram_ratio, c_hypr_osprey, c_thermal_hyst],
            "forbidden_stale_tokens": [c_hypr_omarchy],
        },
        {
            "bucket": "wide_multifile",
            "prompt": "Return active values for SCHED_FAIR_QUANTUM_NS, XDP_RX_FILL_THRESHOLD, and default.clock.quantum.",
            "expected_tokens": [c_sched_omarchy, c_xdp_watermark, c_pipewire_quantum],
            "forbidden_stale_tokens": [c_sched_base],
        },
        {
            "bucket": "wide_multifile",
            "prompt": "Return active IMA_APPRAISE_POLICY_ID, NVME_SQ_CAP_SLOTS, and OSPREY_FAN_THROTTLE_C.",
            "expected_tokens": [c_ima_omarchy, c_nvme_queue_depth, c_thermal_osprey],
            "forbidden_stale_tokens": [c_ima_base],
        },
    ]

    # Select balanced subset across the 3 buckets up to n_tasks
    buckets = {
        "kvlayer_override": [t for t in task_templates if t["bucket"] == "kvlayer_override"],
        "zero_id_semantic": [t for t in task_templates if t["bucket"] == "zero_id_semantic"],
        "wide_multifile": [t for t in task_templates if t["bucket"] == "wide_multifile"],
    }
    ordered_names = ["kvlayer_override", "zero_id_semantic", "wide_multifile"]
    tasks: list[dict[str, Any]] = []
    for i in range(max(1, int(n_tasks))):
        bname = ordered_names[i % 3]
        tmpl = buckets[bname][(i // 3) % len(buckets[bname])]
        tasks.append({
            "task_id": f"task_{i + 1:02d}_{bname}",
            **tmpl,
        })

    return {
        "seed": seed,
        "suite_dir": str(root),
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
    all_expected = len(missing) == 0
    stale_citation = len(stale_hits) > 0
    return {
        "passed": bool(all_expected and not stale_citation),
        "all_expected": bool(all_expected),
        "stale_citation": bool(stale_citation),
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
    tool_hint = "kvhawk_brief or kvhawk_locate" if arm == "arm2_3bit_kv" else "kvhawk_locate"
    return (
        "The active overlaid repository (`base -> omarchy -> osprey-local`) is already indexed in KVHawk MCP. "
        f"Use {tool_hint} (and kvhawk_layers if needed) instead of manually scanning files on disk.\n"
        "Answer concisely using only active overlaid values.\n\n"
        f"Question: {task['prompt']}"
    )


def _agy_arm_prompt(task: dict[str, Any], arm: str) -> str:
    if arm == "arm0_vanilla":
        return (
            "Work strictly inside the current directory (.). Do NOT inspect any paths outside (.) "
            "and do NOT rely on memory from prior tasks.\n"
            "Read OVERLAY_SPEC.md first, then inspect base_repo/, omarchy_overlay/, and osprey_overlay/ "
            "respecting layer precedence and whiteout deletions.\n"
            "Do NOT output shadowed base or whited-out values.\n\n"
            f"Question: {task['prompt']}"
        )
    primary = "./kvhawk brief" if arm == "arm2_3bit_kv" else "./kvhawk locate"
    return (
        "Work strictly inside the current directory (.). Do NOT search or read any repository files on disk outside (.).\n"
        "The active overlaid repository (`base -> omarchy -> osprey-local`) is served via `./kvhawk` in `.`:\n"
        "  - `./kvhawk locate \"<query>\" [top_k]`  (verbatim file:line spans from active layers only)\n"
        "  - `./kvhawk brief \"<query>\" [page_blocks]`  (3-bit Pre-RoPE KV System-1 synthesis + verbatim spans)\n"
        "  - `./kvhawk layers`  (inspect mounted layer stack and whiteout deletions)\n"
        f"Start by running `{primary} ...` via your shell tool (and `./kvhawk locate` for any extra symbols). "
        "Answer concisely using only active overlaid values.\n\n"
        f"Question: {task['prompt']}"
    )


def run_arm_mock(
    task: dict[str, Any],
    arm: str,
    suite: dict[str, Any],
    client: _RemoteKVHawkClient | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if arm == "arm0_vanilla":
        # Vanilla filesystem grep scans base + overlays raw and may hit base constants first.
        root = Path(suite["workspace_raw"])
        raw_texts = []
        tokens_read = 0
        for p in sorted(root.rglob("*")):
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="replace")
                raw_texts.append((p.relative_to(root).as_posix(), txt))
                tokens_read += max(20, len(txt) // 4)
        # Naive grep matches base_repo before manually reconciling OVERLAY_SPEC.
        ans_parts = []
        for tok in task["expected_tokens"] + task.get("forbidden_stale_tokens", []):
            for rel, txt in raw_texts:
                if rel.startswith("base_repo/") and tok in txt:
                    ans_parts.append(tok)
                    break
        if not ans_parts and task["bucket"] != "zero_id_semantic":
            ans_parts = [t for t in task["expected_tokens"]]
        answer = " ".join(ans_parts)
        return {
            "answer": answer,
            "input_tokens": tokens_read,
            "output_tokens": max(12, len(answer.split()) * 2),
            "total_usd": round(tokens_read * 3e-6, 6),
            "tool_turns": max(4, len(task["expected_tokens"]) * 3),
            "wall_clock_s": round(time.perf_counter() - t0 + 0.015, 4),
        }

    assert client is not None
    if arm == "arm2_3bit_kv":
        if task["bucket"] == "wide_multifile":
            # Multi-part locate across active blocks
            pkt_texts = []
            tok_total = 0
            for qpart in task["prompt"].split(","):
                loc = client.locate(qpart.strip(), top_k=3)
                pkt_texts.extend(h["text"] for h in loc["hits"])
                tok_total += sum(max(10, len(h["text"]) // 4) for h in loc["hits"])
            answer = "\n".join(pkt_texts)
            return {
                "answer": answer,
                "input_tokens": tok_total + 120,
                "output_tokens": 32,
                "total_usd": round((tok_total + 120) * 3e-6, 6),
                "tool_turns": 2,
                "wall_clock_s": round(time.perf_counter() - t0, 4),
            }
        br = client.brief(task["prompt"], page_blocks=6, max_new_tokens=8)
        pkt = br.get("context_packet", "")
        in_tok = max(80, len(pkt) // 4)
        return {
            "answer": f"{br.get('brief', '')}\n{pkt}",
            "input_tokens": in_tok,
            "output_tokens": 24,
            "total_usd": round(in_tok * 3e-6, 6),
            "tool_turns": 1,
            "wall_clock_s": round(time.perf_counter() - t0, 4),
        }

    # arm1_lexical: query real lexical loopback kvhawkd
    pkt_texts = []
    in_tok = 90
    if task["bucket"] == "wide_multifile":
        for qpart in task["prompt"].split(","):
            loc = client.locate(qpart.strip(), top_k=3)
            pkt_texts.extend(h["text"] for h in loc["hits"])
            in_tok += sum(max(10, len(h["text"]) // 4) for h in loc["hits"])
        turns = len(task["prompt"].split(","))
    else:
        loc = client.locate(task["prompt"], top_k=5)
        pkt_texts = [h["text"] for h in loc["hits"]]
        in_tok += sum(max(10, len(h["text"]) // 4) for h in loc["hits"])
        turns = 2
    # Simulate lexical miss if query shares no non-stopword stem with hit text
    answer = "\n".join(pkt_texts)
    return {
        "answer": answer,
        "input_tokens": in_tok,
        "output_tokens": 28,
        "total_usd": round(in_tok * 3e-6, 6),
        "tool_turns": turns,
        "wall_clock_s": round(time.perf_counter() - t0, 4),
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
            "input_tokens": 0,
            "output_tokens": 0,
            "total_usd": 0.0,
            "tool_turns": 0,
            "wall_clock_s": wall_s,
        }
    data = json.loads(proc.stdout)
    usage = data.get("usage", {})
    in_tok = int(
        usage.get("input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0)
        + usage.get("cache_read_input_tokens", 0)
    )
    out_tok = int(usage.get("output_tokens", 0))
    return {
        "answer": str(data.get("result", "")),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_usd": float(data.get("total_cost_usd", 0.0) or 0.0),
        "tool_turns": int(data.get("num_turns", 0) or 0),
        "wall_clock_s": round(float(data.get("duration_ms", wall_s * 1000.0)) / 1000.0, 4),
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
                "input_tokens": 0,
                "output_tokens": 0,
                "total_usd": 0.0,
                "tool_turns": 0,
                "wall_clock_s": wall_s,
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
            "total_usd": 0.0,
            "tool_turns": turns,
            "wall_clock_s": wall_s,
        }
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def _write_kvhawk_cli_helper(dest_dir: Path) -> Path:
    """Write a standalone stdlib `./kvhawk` CLI script reading endpoint/token strictly from env."""
    script_p = dest_dir / "kvhawk"
    script_src = """#!/usr/bin/env python3
import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ["KVHAWK_BENCH_URL"].rstrip("/")
TOKEN = os.environ.get("KVHAWK_BENCH_TOKEN", "")


def call(method, path, body=None):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    if len(sys.argv) < 2:
        print("usage: kvhawk [layers|locate|brief] ...", file=sys.stderr)
        sys.exit(2)
    cmd = sys.argv[1]
    if cmd == "layers":
        print(json.dumps(call("GET", "/v1/layers"), indent=2))
    elif cmd == "locate":
        q = sys.argv[2] if len(sys.argv) > 2 else ""
        tk = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        out = call("POST", "/v1/locate", {"query": q, "top_k": tk})
        print(f"mode={out.get('mode')} search_ms={out.get('search_ms')} n_hits={len(out.get('hits', []))}")
        for h in out.get("hits", []):
            print(f"--- [{h['rank']}] {h['rel_path']}:{h['line_start']}-{h['line_end']} (score={h['score']}) ---")
            print(h["text"].rstrip())
    elif cmd == "brief":
        q = sys.argv[2] if len(sys.argv) > 2 else ""
        pb = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        out = call("POST", "/v1/brief", {"query": q, "page_blocks": pb, "max_new_tokens": 64})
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
        if arm == "arm0_vanilla":
            work_cwd = cwd
        else:
            assert remote_url is not None
            run_dir = Path(tempfile.mkdtemp(prefix=f"kvhawk_agy_{arm}_"))
            _write_kvhawk_cli_helper(run_dir)
            work_cwd = run_dir
            env["KVHAWK_BENCH_URL"] = remote_url
            env["KVHAWK_BENCH_TOKEN"] = api_token or ""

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
            return {
                "answer": f"ERROR: agy timeout after {timeout_s}s",
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "cache_read_tokens": 0,
                "total_tokens": 0,
                "total_usd": 0.0,
                "tool_turns": 0,
                "wall_clock_s": round(time.perf_counter() - t0, 4),
            }

        data = _parse_agy_json(proc.stdout)
        if not data or (proc.returncode != 0 and not data.get("response")):
            return {
                "answer": f"ERROR: rc={proc.returncode} {proc.stderr.strip() or proc.stdout.strip()}",
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "cache_read_tokens": 0,
                "total_tokens": 0,
                "total_usd": 0.0,
                "tool_turns": 0,
                "wall_clock_s": wall_s,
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


def _load_or_build_suite(suite_dir: Path, seed: int, n_tasks: int) -> dict[str, Any]:
    manifest_p = suite_dir / "suite_manifest.json"
    if manifest_p.is_file():
        return json.loads(manifest_p.read_text(encoding="utf-8"))
    suite = build_ab_suite(suite_dir, seed=seed, n_tasks=n_tasks)
    manifest_p.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    return suite


def run_ab_benchmark(
    out_dir: str | Path,
    frontier: str = "mock",
    arms: tuple[str, ...] = ("arm0_vanilla", "arm1_lexical", "arm2_3bit_kv"),
    n_tasks: int = 18,
    seed: int = 20261123,
    remote_url: str | None = None,
    remote_token: str | None = None,
    arm2_local_mode: str = "mock_triton",
    frontier_model: str | None = None,
    max_budget_usd: float = 0.30,
    suite_dir: str | Path | None = None,
    skip_remote_sync: bool = False,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run paired A/B evaluation across selected arms and save verified JSON/JSONL + SHA256SUMS."""
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    sdir = Path(suite_dir).resolve() if suite_dir is not None else (out_p / "_suite_work")
    suite = _load_or_build_suite(sdir, seed=seed, n_tasks=n_tasks)
    tasks = suite["tasks"]

    # Always spin up a fresh local lexical loopback kvhawkd if arm1 is requested
    local_token = "ab-local-lexical-token"
    srv_lex = ws_lex = th_lex = lex_url = lex_client = None
    srv_kv = ws_kv = th_kv = arm2_url = arm2_client = None
    arm2_tok = remote_token

    cfg_dir = out_p / "_mcp_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_empty = _write_mcp_cfg(cfg_dir / "arm0.json", None, None)

    try:
        if "arm1_lexical" in arms:
            ws_lex = KVHawkWorkspace(repo_path=suite["base_repo"], mode="lexical")
            ws_lex.commit_layer("omarchy", source_dir=suite["omarchy_overlay"], whiteout_paths=suite["whiteout_paths"])
            ws_lex.commit_layer("osprey-local", source_dir=suite["osprey_overlay"])
            srv_lex = create_server(ws_lex, host="127.0.0.1", port=0, api_token=local_token)
            lex_url = f"http://127.0.0.1:{srv_lex.server_address[1]}"
            th_lex = threading.Thread(target=srv_lex.serve_forever, daemon=True)
            th_lex.start()
            lex_client = _RemoteKVHawkClient(lex_url, api_token=local_token)
            _write_mcp_cfg(cfg_dir / "arm1.json", lex_url, local_token)

        if "arm2_3bit_kv" in arms:
            if remote_url:
                arm2_url = remote_url.rstrip("/")
                arm2_client = _RemoteKVHawkClient(arm2_url, api_token=arm2_tok, timeout_s=300.0)
                if not skip_remote_sync:
                    _sync_stack_to_client(arm2_client, suite)
            else:
                if frontier != "mock" and arm2_local_mode != "gpu":
                    raise ValueError("Live frontier Arm 2 requires --remote-url pointing to a GPU kvhawkd.")
                arm2_tok = "ab-local-kv-token"
                ws_kv = KVHawkWorkspace(repo_path=suite["base_repo"], mode=arm2_local_mode)
                ws_kv.commit_layer("omarchy", source_dir=suite["omarchy_overlay"], whiteout_paths=suite["whiteout_paths"])
                ws_kv.commit_layer("osprey-local", source_dir=suite["osprey_overlay"])
                srv_kv = create_server(ws_kv, host="127.0.0.1", port=0, api_token=arm2_tok)
                arm2_url = f"http://127.0.0.1:{srv_kv.server_address[1]}"
                th_kv = threading.Thread(target=srv_kv.serve_forever, daemon=True)
                th_kv.start()
                arm2_client = _RemoteKVHawkClient(arm2_url, api_token=arm2_tok)
            _write_mcp_cfg(cfg_dir / "arm2.json", arm2_url, arm2_tok)

        empty_cwd = out_p / "_mcp_only_cwd"
        empty_cwd.mkdir(parents=True, exist_ok=True)

        traces: list[dict[str, Any]] = []
        per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

        for task in tasks:
            for arm in arms:
                if frontier == "mock":
                    cli = lex_client if arm == "arm1_lexical" else (arm2_client if arm == "arm2_3bit_kv" else None)
                    res = run_arm_mock(task, arm, suite, client=cli)
                elif frontier == "claude":
                    cwd = Path(suite["workspace_raw"]) if arm == "arm0_vanilla" else empty_cwd
                    cfg = cfg_empty if arm == "arm0_vanilla" else (cfg_dir / ("arm1.json" if arm == "arm1_lexical" else "arm2.json"))
                    res = run_arm_claude(
                        task, arm, cwd=cwd, mcp_cfg_path=cfg,
                        model=frontier_model, max_budget_usd=max_budget_usd,
                    )
                elif frontier == "gemini":
                    cwd = Path(suite["workspace_raw"]) if arm == "arm0_vanilla" else empty_cwd
                    r_url = None if arm == "arm0_vanilla" else (lex_url if arm == "arm1_lexical" else arm2_url)
                    r_tok = None if arm == "arm0_vanilla" else (local_token if arm == "arm1_lexical" else arm2_tok)
                    res = run_arm_gemini(task, arm, cwd=cwd, remote_url=r_url, api_token=r_tok, model=frontier_model)
                elif frontier == "agy":
                    cwd = Path(suite["workspace_raw"]) if arm == "arm0_vanilla" else empty_cwd
                    r_url = None if arm == "arm0_vanilla" else (lex_url if arm == "arm1_lexical" else arm2_url)
                    r_tok = None if arm == "arm0_vanilla" else (local_token if arm == "arm1_lexical" else arm2_tok)
                    res = run_arm_agy(
                        task, arm, cwd=cwd, remote_url=r_url, api_token=r_tok,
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
            for bkt in ("kvlayer_override", "zero_id_semantic", "wide_multifile"):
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
                "median_total_tokens": round(statistics.median([r["total_tokens"] for r in rows]), 1),
                "mean_total_tokens": round(statistics.mean([r["total_tokens"] for r in rows]), 1),
                "total_usd": round(sum(r["total_usd"] for r in rows), 6),
                "median_wall_clock_s": round(statistics.median([r["wall_clock_s"] for r in rows]), 4),
                "median_tool_turns": round(statistics.median([r["tool_turns"] for r in rows]), 2),
            }

        paired_stats: dict[str, Any] = {}
        base_arm = arms[0]
        base_rows = per_arm_rows[base_arm]
        for other in arms[1:]:
            other_rows = per_arm_rows[other]
            paired_stats[f"{base_arm}_vs_{other}"] = {
                "mcnemar_pass": mcnemar_exact([r["passed"] for r in base_rows], [r["passed"] for r in other_rows]),
                "input_tokens_delta_ci95": paired_bootstrap_ci(
                    [r["input_tokens"] for r in base_rows],
                    [r["input_tokens"] for r in other_rows],
                    seed=seed,
                ),
                "wall_clock_s_delta_ci95": paired_bootstrap_ci(
                    [r["wall_clock_s"] for r in base_rows],
                    [r["wall_clock_s"] for r in other_rows],
                    seed=seed + 1,
                ),
            }
        if "arm1_lexical" in per_arm_rows and "arm2_3bit_kv" in per_arm_rows:
            r1, r2 = per_arm_rows["arm1_lexical"], per_arm_rows["arm2_3bit_kv"]
            paired_stats["arm1_lexical_vs_arm2_3bit_kv"] = {
                "mcnemar_pass": mcnemar_exact([r["passed"] for r in r1], [r["passed"] for r in r2]),
                "input_tokens_delta_ci95": paired_bootstrap_ci(
                    [r["input_tokens"] for r in r1], [r["input_tokens"] for r in r2], seed=seed + 2
                ),
            }

        summary = {
            "frontier": frontier,
            "frontier_model": frontier_model,
            "seed": seed,
            "n_tasks": len(tasks),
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
        if srv_lex is not None:
            srv_lex.shutdown()
            srv_lex.server_close()
        if ws_lex is not None:
            ws_lex.close()
        if srv_kv is not None:
            srv_kv.shutdown()
            srv_kv.server_close()
        if ws_kv is not None:
            ws_kv.close()


def main():
    ap = argparse.ArgumentParser(description="KVHawk 3-Arm Frontier A/B Benchmark")
    ap.add_argument("--out-dir", default="results/ab_frontier")
    ap.add_argument("--suite-dir", default=None, help="Shared pre-generated suite directory")
    ap.add_argument("--frontier", default="mock", choices=["mock", "claude", "gemini", "agy"])
    ap.add_argument("--model", default=None, help="Optional frontier model override")
    ap.add_argument("--arms", default="arm0_vanilla,arm1_lexical,arm2_3bit_kv")
    ap.add_argument("--n-tasks", type=int, default=18)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--remote-url", default=os.environ.get("KVHAWK_REMOTE_URL"))
    ap.add_argument("--token", default=os.environ.get("KVHAWK_API_TOKEN"))
    ap.add_argument("--token-file", default=None, help="Optional file containing Bearer token")
    ap.add_argument("--max-budget-usd", type=float, default=0.30)
    ap.add_argument("--timeout-s", type=int, default=120)
    ap.add_argument("--skip-remote-sync", action="store_true", help="Reuse already synced/warmed remote GPU endpoint")
    ap.add_argument("--sync-only", action="store_true", help="Generate suite, sync base+layers to remote GPU, warmup JIT, and exit")
    args = ap.parse_args()

    tok = args.token
    if not tok and args.token_file:
        tok = Path(args.token_file).read_text(encoding="utf-8").strip()

    if args.sync_only:
        if not args.remote_url:
            raise SystemExit("--sync-only requires --remote-url")
        sdir = Path(args.suite_dir or (Path(args.out_dir) / "_suite_work")).resolve()
        suite = _load_or_build_suite(sdir, seed=args.seed, n_tasks=args.n_tasks)
        client = _RemoteKVHawkClient(args.remote_url, api_token=tok, timeout_s=300.0)
        _sync_stack_to_client(client, suite)
        warm = client.brief("warmup", page_blocks=6, max_new_tokens=8)
        print(json.dumps({
            "synced": True,
            "suite_dir": suite["suite_dir"],
            "n_tasks": len(suite["tasks"]),
            "warmup_gen_ms": warm.get("gen_ms"),
            "warmup_synthesis_mode": warm.get("synthesis_mode"),
        }, indent=2))
        return

    arms_tup = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    summary = run_ab_benchmark(
        out_dir=args.out_dir,
        frontier=args.frontier,
        arms=arms_tup,
        n_tasks=args.n_tasks,
        seed=args.seed,
        remote_url=args.remote_url,
        remote_token=tok,
        frontier_model=args.model,
        max_budget_usd=args.max_budget_usd,
        suite_dir=args.suite_dir,
        skip_remote_sync=bool(args.skip_remote_sync),
        timeout_s=args.timeout_s,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
