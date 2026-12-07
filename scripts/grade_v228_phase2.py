#!/usr/bin/env python3
"""Post-hoc Phase 2 rubric grader for locked v2.2.8-eval-rev5 strict eval outputs (zero-torch)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXPECTED_SHA256 = "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"
LOWER_IS_BETTER_METRICS = frozenset({"oracle_cont_kl", "oracle_cont_nll"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
    *,
    lower_is_better: bool = False,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diffs = (b - a) if lower_is_better else (a - b)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser(description="Post-hoc Phase 2 rubric grader for v2.2.8-eval-rev5")
    p.add_argument("--jsonl", required=True, type=Path, help="Raw per-example JSONL from eval_kvlight_strict.py")
    p.add_argument("--eval-script", default=Path("benchmarks/v228/eval_kvlight_strict.py"), type=Path)
    p.add_argument("--baseline-arm", default="wrong_cartridge", help="Name of baseline arm in JSONL")
    p.add_argument("--target-delta", type=float, default=0.0, help="Min required improvement delta over baseline")
    p.add_argument("--resamples", type=int, default=1000)
    args = p.parse_args()

    # 1. Integrity check against locked v2.2.8-eval-rev5
    if not args.eval_script.exists():
        print(f"RED: Evaluator missing at {args.eval_script}")
        sys.exit(2)
    actual_sha = sha256_file(args.eval_script)
    if actual_sha != EXPECTED_SHA256:
        print(f"RED: SHA-256 MISMATCH!\n  expected: {EXPECTED_SHA256}\n  actual:   {actual_sha}")
        sys.exit(2)
    print(f"[OK] SHA-256 locked (v2.2.8-eval-rev5): {actual_sha}")

    # 2. Load raw records
    rows = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("RED: Empty JSONL file.")
        sys.exit(2)

    skus: dict[str, set[str]] = defaultdict(set)
    bucket: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    arms, directions, metrics = set(), set(), set()

    for r in rows:
        arm = r["arm"]
        direction = r.get("direction", "default")
        ex_id = r["example_id"]
        arms.add(arm)
        directions.add(direction)
        if "gpu_sku" in r:
            skus[arm].add(r["gpu_sku"])
        for m_name, m_val in r.get("metrics", {}).items():
            metrics.add(m_name)
            bucket[(arm, direction, m_name)][ex_id] = float(m_val)

    # 3. GPU SKU consistency check
    all_skus = {s for s_set in skus.values() for s in s_set}
    sku_warning = len(all_skus) > 1
    if sku_warning:
        print(f"[WARN] Mixed GPU SKUs detected across arms: {dict(skus)} — do NOT compare raw latency across SKUs.")
    else:
        print(f"[OK] Uniform GPU SKU: {next(iter(all_skus), 'UNKNOWN')}")

    # 4. Paired bootstrap per (arm, direction, metric) vs baseline
    print(f"\n=== Paired Bootstrap ({args.resamples} resamples) vs '{args.baseline_arm}' ===")
    arm_pass_counts: dict[tuple[str, str], int] = defaultdict(int)
    arm_total_counts: dict[tuple[str, str], int] = defaultdict(int)
    catastrophic_collapse = False

    for arm in sorted(arms - {args.baseline_arm}):
        for direction in sorted(directions):
            for metric in sorted(metrics):
                a_map = bucket[(arm, direction, metric)]
                b_map = bucket[(args.baseline_arm, direction, metric)]
                shared = sorted(set(a_map) & set(b_map))
                if not shared:
                    continue
                a_arr = np.array([a_map[i] for i in shared], dtype=np.float64)
                b_arr = np.array([b_map[i] for i in shared], dtype=np.float64)
                lower_better = metric in LOWER_IS_BETTER_METRICS
                mean_d, lo, hi = paired_bootstrap_ci(
                    a_arr, b_arr, args.resamples, lower_is_better=lower_better
                )
                passed = lo >= args.target_delta
                arm_total_counts[(arm, direction)] += 1
                if passed:
                    arm_pass_counts[(arm, direction)] += 1
                if arm == "mounted" and mean_d < -0.10:
                    catastrophic_collapse = True
                flag = "PASS" if passed else "FAIL"
                dir_tag = "(-)" if lower_better else "(+)"
                print(
                    f"  [{flag}] {arm:24s} | {direction:20s} | {metric:16s} {dir_tag} | "
                    f"n={len(shared):4d} | gain={mean_d:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}])"
                )

    # 5. Final Verdict
    print("\n=== PHASE 2 VERDICT ===")
    if catastrophic_collapse:
        print("RED: Catastrophic collapse detected on 'mounted' (gain < -0.10). Halt downstream promotion.")
        sys.exit(1)

    mounted_keys = [k for k in arm_total_counts if k[0] == "mounted"]
    dir_pass = bool(mounted_keys) and all(
        arm_pass_counts[k] >= max(1, arm_total_counts[k] - 1) for k in mounted_keys
    )
    if dir_pass and not sku_warning:
        print("GREEN: Bidirectional quality & SKU gates passed.")
    elif dir_pass and sku_warning:
        print("YELLOW: Quality passed, but GPU SKUs differed.")
    else:
        print("YELLOW/RED: Not all mounted directions cleared the metric gate.")


if __name__ == "__main__":
    main()
