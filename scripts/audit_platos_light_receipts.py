#!/usr/bin/env python3
"""One-Command Public Skeptic Verifier for Plato's Light receipts (ZERO_TORCH_OK).

Pure Python standard library at top-level — zero `torch`, `numpy`, or `scipy`
imports on startup. Only lazily imports `torch` inside `audit_pls_hub_file()`
if a `.pt`/`.pth` checkpoint is passed via `--pls-hub`.

Verifies from disk in seconds:
  1. Optional locked evaluator SHA-256 (`benchmarks/v228/eval_kvlight_strict.py`
     vs `3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33`).
  2. Per-track exact accuracy (`normalized_em`) & `oracle_cont_kl` tables across
     all 7 arms (`native_oracle`, `mounted`, `counterfactual_nonce_swap`,
     `wrong_cartridge`, `seam_only`, `random_or_shuffled_spoke`, `no_context`).
  3. True dual-directional counterfactual flip audit (`mounted` AND
     `counterfactual_nonce_swap` both `normalized_em == 1.0` with distinct
     ground-truth answers), listing every flip verbatim.
  4. Exact pure-Python statistical significance (`math.comb` only):
       - One-sided Fisher's Exact Test (`mounted` & `cf_swap` vs `wrong_cartridge`)
       - Exact Binomial upper-tail p-values for dual flips under blind guess
         rates `p_side = 0.05` (`p_dual = 0.0025`) and `p_side = 0.10` (`p_dual = 0.01`)
       - Paired bootstrap 95% CI on `oracle_cont_kl` reduction (`mounted` vs
         `wrong_cartridge` and `seam_only`, seed=228, 1,000 resamples)
  5. Optional PLS hub (`--pls-hub *_pls_hub.pt`) DC-mean baseline (`||mu||/sigma`,
     `DC_only_angle_deg`) and Pythagorean centered dynamic `rel_l2`, `R²`, and
     `centered_angle_deg` for BOTH cross-family directions.
  6. Optional Triton mount benchmark (`--triton-bench triton_mount_*_bench.json`)
     sum/ratio verification to `0.01 ms`, `native_prefill_mode == "single_shot"`,
     and zero-synthetic-constant enforcement.
  7. Automatic Honesty Red-Flag Warnings:
       - `native_oracle < 0.50` on any track
       - Any negative control arm with `> 0` EM hits
       - `||mu|| / sigma > 1.0` on any PLS hub target
       - Asymmetric 0% EM failure, mixed GPU SKUs, soft-prompt overfit, or tamper
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

LOCKED_EVAL_REV5_SHA256 = "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"

CANONICAL_TRACKS: tuple[str, ...] = (
    "track_a_semantic_cf",
    "track_b_code_qa",
    "multiturn",
)

CANONICAL_ARMS: tuple[str, ...] = (
    "native_oracle",
    "mounted",
    "counterfactual_nonce_swap",
    "wrong_cartridge",
    "seam_only",
    "random_or_shuffled_spoke",
    "no_context",
)

NEGATIVE_CONTROL_ARMS: tuple[str, ...] = (
    "wrong_cartridge",
    "seam_only",
    "random_or_shuffled_spoke",
    "no_context",
)

DEFAULT_BOOTSTRAP_SEED = 228
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DUAL_FLIP_SIDE_RATES: tuple[float, ...] = (0.05, 0.10)


# ---------------------------------------------------------------------------
# Pure-Python Helpers & Exact Statistics (ZERO numpy / scipy / torch)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Compute exact SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fisher_exact_greater(k1: int, n1: int, k2: int, n2: int) -> float:
    """Exact one-sided Fisher's Exact Test p-value (`H1: p1 > p2`).

    Uses exact integer combinatorics via `math.comb` (hypergeometric upper tail):
        P(X >= k1) = sum_{x=k1}^{min(n1, K)} C(K, x) * C(M - K, n1 - x) / C(M, n1)
    where K = k1 + k2 and M = n1 + n2.
    """
    if n1 <= 0 or n2 <= 0:
        raise ValueError(f"Sample sizes must be positive, got n1={n1}, n2={n2}")
    if k1 < 0 or k1 > n1 or k2 < 0 or k2 > n2:
        raise ValueError(f"Invalid hit counts: k1={k1}/{n1}, k2={k2}/{n2}")

    total_m = n1 + n2
    total_k = k1 + k2
    upper = min(n1, total_k)
    lower = max(k1, total_k - n2)
    if lower > upper:
        return 0.0

    num = 0
    for x in range(lower, upper + 1):
        num += math.comb(total_k, x) * math.comb(total_m - total_k, n1 - x)
    denom = math.comb(total_m, n1)
    if num <= 0:
        return 0.0
    if num >= denom:
        return 1.0
    # Use log-ratio so arbitrarily large exact integers never overflow float64.
    val = math.exp(math.log(num) - math.log(denom))
    return min(1.0, max(0.0, val))


def binomial_upper_tail(k: int, n: int, p: float) -> float:
    """Exact Binomial upper-tail p-value `P(X >= k)` for `X ~ Binomial(n, p)`."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must lie in [0, 1], got {p}")
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0

    log_p = math.log(p)
    log_q = math.log1p(-p)
    # Compute terms in log-space and sum via log-sum-exp to prevent overflow/underflow.
    log_terms: list[float] = []
    for x in range(k, n + 1):
        c = math.comb(n, x)
        log_terms.append(math.log(c) + x * log_p + (n - x) * log_q)
    max_lt = max(log_terms)
    total = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, max(0.0, total))


def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching `numpy.percentile(..., method='linear')`."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if q <= 0.0:
        return float(sorted_vals[0])
    if q >= 1.0:
        return float(sorted_vals[-1])
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def paired_bootstrap_kl_reduction(
    mounted_kls: Sequence[float],
    baseline_kls: Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI on `oracle_cont_kl` reduction (`baseline - mounted`).

    Positive reduction means `mounted` achieved LOWER (better) KL than `baseline`.
    Deterministic pure-Python `random.Random(seed)` with `n_resamples` resamples.
    """
    if len(mounted_kls) != len(baseline_kls):
        raise ValueError(
            f"Paired KL lengths differ: mounted={len(mounted_kls)} vs baseline={len(baseline_kls)}"
        )
    n = len(mounted_kls)
    if n == 0:
        return {
            "n_pairs": 0,
            "mounted_mean_kl": None,
            "baseline_mean_kl": None,
            "mean_reduction": None,
            "ci_low": None,
            "ci_high": None,
            "significant": False,
            "seed": int(seed),
            "n_resamples": int(n_resamples),
        }

    diffs = [float(b) - float(m) for m, b in zip(mounted_kls, baseline_kls)]
    mean_mounted = sum(float(m) for m in mounted_kls) / n
    mean_baseline = sum(float(b) for b in baseline_kls) / n
    mean_diff = sum(diffs) / n

    rng = random.Random(int(seed))
    choices = rng.choices
    inv_n = 1.0 / n
    boot_means = [sum(choices(diffs, k=n)) * inv_n for _ in range(int(n_resamples))]
    boot_means.sort()
    ci_low = percentile_linear(boot_means, 0.025)
    ci_high = percentile_linear(boot_means, 0.975)

    return {
        "n_pairs": n,
        "mounted_mean_kl": round(mean_mounted, 6),
        "baseline_mean_kl": round(mean_baseline, 6),
        "mean_reduction": round(mean_diff, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "significant": bool(ci_low > 0.0),
        "seed": int(seed),
        "n_resamples": int(n_resamples),
    }


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p == 0.0:
        return "<1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _sanitize_cell(text: str, max_len: int | None = None) -> str:
    s = str(text).replace("\r\n", "\\n").replace("\n", "\\n").replace("|", "\\|").strip()
    if max_len is not None and len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


def _l2_norm_flat(arr: Any) -> float:
    """Compute exact float64 Euclidean norm of a tensor, ndarray, or nested sequence."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().tolist()
    elif hasattr(arr, "tolist"):
        arr = arr.tolist()

    sq_sum = 0.0
    stack: list[Any] = [arr]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        else:
            v = float(item)
            sq_sum += v * v
    return math.sqrt(sq_sum)


# ---------------------------------------------------------------------------
# 1. Locked Evaluator SHA-256 Check
# ---------------------------------------------------------------------------


def audit_eval_script(
    eval_script_path: Path,
    expected_sha256: str = LOCKED_EVAL_REV5_SHA256,
) -> dict[str, Any]:
    """Verify SHA-256 lock on `benchmarks/v228/eval_kvlight_strict.py`."""
    p = Path(eval_script_path)
    warnings: list[dict[str, Any]] = []
    if not p.exists():
        warnings.append(
            {
                "code": "EVAL_SCRIPT_MISSING",
                "severity": "CRITICAL",
                "message": f"Locked eval script not found at {p}",
            }
        )
        return {
            "path": str(p),
            "exists": False,
            "expected_sha256": expected_sha256,
            "actual_sha256": None,
            "verified": False,
            "warnings": warnings,
        }

    actual = sha256_file(p)
    verified = actual == expected_sha256
    if not verified:
        warnings.append(
            {
                "code": "EVAL_SCRIPT_SHA256_MISMATCH",
                "severity": "CRITICAL",
                "message": (
                    f"Locked evaluator SHA-256 mismatch for {p}: "
                    f"expected {expected_sha256}, got {actual}"
                ),
            }
        )
    return {
        "path": str(p),
        "exists": True,
        "expected_sha256": expected_sha256,
        "actual_sha256": actual,
        "verified": verified,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 2. JSONL Per-Track, Dual-Flip, Significance & Honesty Audit
# ---------------------------------------------------------------------------


def audit_jsonl_records(
    records: Sequence[dict[str, Any]],
    *,
    source_label: str = "<memory>",
    sha256: str | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Audit parsed `v2.2.8-eval-rev5` strict JSONL records."""
    if not records:
        raise ValueError(f"No JSONL records found in {source_label}")

    direction_order: list[str] = []
    seen_dirs: set[str] = set()
    by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        direction = str(rec.get("direction", "default"))
        if direction not in seen_dirs:
            seen_dirs.add(direction)
            direction_order.append(direction)
        by_dir[direction].append(rec)

    directions_out: dict[str, Any] = {}
    all_warnings: list[dict[str, Any]] = []

    for direction in direction_order:
        d_recs = by_dir[direction]
        dir_warnings: list[dict[str, Any]] = []

        # Track and arm discovery preserving canonical order first
        found_tracks = {str(r["track"]) for r in d_recs}
        tracks = [t for t in CANONICAL_TRACKS if t in found_tracks] + sorted(
            found_tracks - set(CANONICAL_TRACKS)
        )

        found_arms = {str(r["arm"]) for r in d_recs}
        arms = [a for a in CANONICAL_ARMS if a in found_arms] + sorted(
            found_arms - set(CANONICAL_ARMS)
        )

        # GPU SKU consistency check within direction
        skus_by_arm: dict[str, set[str]] = defaultdict(set)
        for r in d_recs:
            if "gpu_sku" in r and r["gpu_sku"]:
                skus_by_arm[str(r["arm"])].add(str(r["gpu_sku"]))
        all_skus = sorted({s for ss in skus_by_arm.values() for s in ss})
        if len(all_skus) > 1:
            dir_warnings.append(
                {
                    "code": "MIXED_GPU_SKU",
                    "severity": "RED_FLAG",
                    "direction": direction,
                    "message": (
                        f"[{direction}] Mixed GPU SKUs across arms: {all_skus}; "
                        "do not compare raw latency across arms."
                    ),
                }
            )

        # Index records by (arm, track, example_id) and group by (arm, track)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        by_arm_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_arm_track_eid: dict[tuple[str, str, str], dict[str, Any]] = {}

        for r in d_recs:
            arm = str(r["arm"])
            tr = str(r["track"])
            eid = str(r["example_id"])
            grouped[(arm, tr)].append(r)
            by_arm_all[arm].append(r)
            by_arm_track_eid[(arm, tr, eid)] = r

        def _summarize_bucket(bucket: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(bucket)
            if n == 0:
                return {
                    "n": 0,
                    "norm_em_hits": 0,
                    "norm_em": None,
                    "strict_em_hits": 0,
                    "strict_em": None,
                    "mean_kl": None,
                    "mean_nll": None,
                    "mean_attn_cos": None,
                }
            norm_hits = sum(
                1 for r in bucket if float(r.get("metrics", {}).get("normalized_em", 0.0)) >= 1.0
            )
            strict_hits = sum(
                1 for r in bucket if float(r.get("metrics", {}).get("strict_em", 0.0)) >= 1.0
            )
            kls = [float(r["metrics"]["oracle_cont_kl"]) for r in bucket if "oracle_cont_kl" in r.get("metrics", {})]
            nlls = [float(r["metrics"]["oracle_cont_nll"]) for r in bucket if "oracle_cont_nll" in r.get("metrics", {})]
            coss = [float(r["metrics"]["attn_out_cos"]) for r in bucket if "attn_out_cos" in r.get("metrics", {})]
            return {
                "n": n,
                "norm_em_hits": norm_hits,
                "norm_em": round(norm_hits / n, 6),
                "strict_em_hits": strict_hits,
                "strict_em": round(strict_hits / n, 6),
                "mean_kl": round(sum(kls) / len(kls), 6) if kls else None,
                "mean_nll": round(sum(nlls) / len(nlls), 6) if nlls else None,
                "mean_attn_cos": round(sum(coss) / len(coss), 6) if coss else None,
            }

        # 1. Per-track & overall accuracy/KL table across all arms
        arm_table: dict[str, dict[str, Any]] = {}
        for arm in arms:
            arm_entry: dict[str, Any] = {"tracks": {}, "overall": _summarize_bucket(by_arm_all[arm])}
            for tr in tracks:
                arm_entry["tracks"][tr] = _summarize_bucket(grouped[(arm, tr)])
            arm_table[arm] = arm_entry

        # 2. True Dual-Directional Counterfactual Flip Audit
        dual_flips_by_track: dict[str, dict[str, Any]] = {}
        all_flips: list[dict[str, Any]] = []
        total_paired = 0
        total_distinct_gt = 0
        total_dual_flips = 0

        for tr in tracks:
            m_eids = {str(r["example_id"]) for r in grouped[("mounted", tr)]}
            c_eids = {str(r["example_id"]) for r in grouped[("counterfactual_nonce_swap", tr)]}
            shared_eids = sorted(m_eids & c_eids)

            flips: list[dict[str, Any]] = []
            distinct_gt = 0
            m_hits = 0
            c_hits = 0
            for eid in shared_eids:
                rm = by_arm_track_eid[("mounted", tr, eid)]
                rc = by_arm_track_eid[("counterfactual_nonce_swap", tr, eid)]
                rw = by_arm_track_eid.get(("wrong_cartridge", tr, eid))

                m_em = float(rm.get("metrics", {}).get("normalized_em", 0.0))
                c_em = float(rc.get("metrics", {}).get("normalized_em", 0.0))
                if m_em >= 1.0:
                    m_hits += 1
                if c_em >= 1.0:
                    c_hits += 1

                m_gt = str(rm.get("expected_answer", ""))
                c_gt = str(rc.get("expected_answer", ""))
                is_distinct = m_gt != c_gt
                if is_distinct:
                    distinct_gt += 1

                if m_em >= 1.0 and c_em >= 1.0 and is_distinct:
                    m_kl = float(rm.get("metrics", {}).get("oracle_cont_kl", float("nan")))
                    c_kl = float(rc.get("metrics", {}).get("oracle_cont_kl", float("nan")))
                    m_pred = str(rm.get("pred_text", ""))
                    c_pred = str(rc.get("pred_text", ""))
                    w_pred = str(rw.get("pred_text", "<missing>")) if rw is not None else "<missing>"
                    w_kl = (
                        float(rw.get("metrics", {}).get("oracle_cont_kl", float("nan")))
                        if rw is not None
                        else None
                    )
                    w_kl_str = f"{w_kl:.3f}" if w_kl is not None else "n/a"
                    verbatim = (
                        f"{eid} | {m_gt} -> {_sanitize_cell(m_pred)} (KL={m_kl:.3f}) "
                        f"| {c_gt} -> {_sanitize_cell(c_pred)} (KL={c_kl:.3f}) "
                        f"| {_sanitize_cell(w_pred)} (KL={w_kl_str})"
                    )
                    flip_rec = {
                        "track": tr,
                        "task_id": eid,
                        "mounted_gt": m_gt,
                        "mounted_pred": m_pred,
                        "mounted_kl": round(m_kl, 6),
                        "cf_gt": c_gt,
                        "cf_pred": c_pred,
                        "cf_kl": round(c_kl, 6),
                        "wrong_pred": w_pred,
                        "wrong_kl": round(w_kl, 6) if w_kl is not None else None,
                        "verbatim": verbatim,
                    }
                    flips.append(flip_rec)
                    all_flips.append(flip_rec)

            binom_p = {}
            for p_side in DUAL_FLIP_SIDE_RATES:
                p_dual = round(p_side * p_side, 8)
                key = f"p_side_{p_side:.2f}"
                binom_p[key] = {
                    "p_side": p_side,
                    "p_dual": p_dual,
                    "p_value": binomial_upper_tail(len(flips), distinct_gt, p_dual) if distinct_gt > 0 else None,
                }

            dual_flips_by_track[tr] = {
                "n_paired": len(shared_eids),
                "n_distinct_gt": distinct_gt,
                "mounted_hits": m_hits,
                "cf_swap_hits": c_hits,
                "dual_flip_count": len(flips),
                "dual_flip_rate": round(len(flips) / distinct_gt, 6) if distinct_gt > 0 else None,
                "binomial_tail": binom_p,
                "flips": flips,
            }
            total_paired += len(shared_eids)
            total_distinct_gt += distinct_gt
            total_dual_flips += len(flips)

        overall_binom_p = {}
        for p_side in DUAL_FLIP_SIDE_RATES:
            p_dual = round(p_side * p_side, 8)
            key = f"p_side_{p_side:.2f}"
            overall_binom_p[key] = {
                "p_side": p_side,
                "p_dual": p_dual,
                "p_value": (
                    binomial_upper_tail(total_dual_flips, total_distinct_gt, p_dual)
                    if total_distinct_gt > 0
                    else None
                ),
            }

        # 3. Exact Fisher's Exact Tests (mounted vs wrong_cartridge, cf_swap vs wrong_cartridge)
        fisher_by_track: dict[str, dict[str, Any]] = {}
        for tr in tracks:
            m_b = arm_table.get("mounted", {}).get("tracks", {}).get(tr)
            c_b = arm_table.get("counterfactual_nonce_swap", {}).get("tracks", {}).get(tr)
            w_b = arm_table.get("wrong_cartridge", {}).get("tracks", {}).get(tr)

            p_m_vs_w = None
            if m_b and w_b and m_b["n"] > 0 and w_b["n"] > 0:
                p_m_vs_w = fisher_exact_greater(
                    m_b["norm_em_hits"], m_b["n"], w_b["norm_em_hits"], w_b["n"]
                )
            p_c_vs_w = None
            if c_b and w_b and c_b["n"] > 0 and w_b["n"] > 0:
                p_c_vs_w = fisher_exact_greater(
                    c_b["norm_em_hits"], c_b["n"], w_b["norm_em_hits"], w_b["n"]
                )
            fisher_by_track[tr] = {
                "mounted_hits": m_b["norm_em_hits"] if m_b else 0,
                "mounted_n": m_b["n"] if m_b else 0,
                "cf_swap_hits": c_b["norm_em_hits"] if c_b else 0,
                "cf_swap_n": c_b["n"] if c_b else 0,
                "wrong_hits": w_b["norm_em_hits"] if w_b else 0,
                "wrong_n": w_b["n"] if w_b else 0,
                "mounted_vs_wrong_p": p_m_vs_w,
                "cf_swap_vs_wrong_p": p_c_vs_w,
            }

        m_ov = arm_table.get("mounted", {}).get("overall")
        c_ov = arm_table.get("counterfactual_nonce_swap", {}).get("overall")
        w_ov = arm_table.get("wrong_cartridge", {}).get("overall")
        fisher_overall = {
            "mounted_hits": m_ov["norm_em_hits"] if m_ov else 0,
            "mounted_n": m_ov["n"] if m_ov else 0,
            "cf_swap_hits": c_ov["norm_em_hits"] if c_ov else 0,
            "cf_swap_n": c_ov["n"] if c_ov else 0,
            "wrong_hits": w_ov["norm_em_hits"] if w_ov else 0,
            "wrong_n": w_ov["n"] if w_ov else 0,
            "mounted_vs_wrong_p": (
                fisher_exact_greater(m_ov["norm_em_hits"], m_ov["n"], w_ov["norm_em_hits"], w_ov["n"])
                if m_ov and w_ov and m_ov["n"] > 0 and w_ov["n"] > 0
                else None
            ),
            "cf_swap_vs_wrong_p": (
                fisher_exact_greater(c_ov["norm_em_hits"], c_ov["n"], w_ov["norm_em_hits"], w_ov["n"])
                if c_ov and w_ov and c_ov["n"] > 0 and w_ov["n"] > 0
                else None
            ),
        }

        # 4. Paired bootstrap 95% CI on oracle_cont_kl reduction (mounted vs wrong_cartridge & seam_only)
        kl_bootstrap: dict[str, Any] = {}
        for baseline_arm in ("wrong_cartridge", "seam_only"):
            # Overall pairs across all tracks sorted deterministically by (track, example_id)
            m_map_all = {
                (str(r["track"]), str(r["example_id"])): float(r["metrics"]["oracle_cont_kl"])
                for r in by_arm_all.get("mounted", [])
                if "oracle_cont_kl" in r.get("metrics", {})
            }
            b_map_all = {
                (str(r["track"]), str(r["example_id"])): float(r["metrics"]["oracle_cont_kl"])
                for r in by_arm_all.get(baseline_arm, [])
                if "oracle_cont_kl" in r.get("metrics", {})
            }
            shared_all = sorted(set(m_map_all) & set(b_map_all))
            overall_ci = paired_bootstrap_kl_reduction(
                [m_map_all[k] for k in shared_all],
                [b_map_all[k] for k in shared_all],
                n_resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            )

            per_track_ci: dict[str, Any] = {}
            for tr in tracks:
                m_map_tr = {
                    str(r["example_id"]): float(r["metrics"]["oracle_cont_kl"])
                    for r in grouped[("mounted", tr)]
                    if "oracle_cont_kl" in r.get("metrics", {})
                }
                b_map_tr = {
                    str(r["example_id"]): float(r["metrics"]["oracle_cont_kl"])
                    for r in grouped[(baseline_arm, tr)]
                    if "oracle_cont_kl" in r.get("metrics", {})
                }
                shared_tr = sorted(set(m_map_tr) & set(b_map_tr))
                per_track_ci[tr] = paired_bootstrap_kl_reduction(
                    [m_map_tr[k] for k in shared_tr],
                    [b_map_tr[k] for k in shared_tr],
                    n_resamples=bootstrap_resamples,
                    seed=bootstrap_seed,
                )

            kl_bootstrap[f"mounted_vs_{baseline_arm}"] = {
                "baseline_arm": baseline_arm,
                "overall": overall_ci,
                "tracks": per_track_ci,
            }

        # 5. Honesty Checks (Automatic Red-Flag Warnings)
        # (a) native_oracle < 0.50 on any track
        oracle_entry = arm_table.get("native_oracle")
        if oracle_entry:
            for tr in tracks:
                tr_stat = oracle_entry["tracks"][tr]
                if tr_stat["n"] > 0 and tr_stat["norm_em"] is not None and tr_stat["norm_em"] < 0.50:
                    dir_warnings.append(
                        {
                            "code": "ORACLE_LOW_ACCURACY",
                            "severity": "RED_FLAG",
                            "direction": direction,
                            "track": tr,
                            "hits": tr_stat["norm_em_hits"],
                            "n": tr_stat["n"],
                            "norm_em": tr_stat["norm_em"],
                            "message": (
                                f"[{direction}] native_oracle on '{tr}' is "
                                f"{tr_stat['norm_em_hits']}/{tr_stat['n']} ({tr_stat['norm_em']:.1%} < 50.0%) — "
                                "harness/formatting mismatch disqualifies clean EM claims on this track."
                            ),
                        }
                    )

        # (b) Negative control > 0 EM hits
        for neg_arm in NEGATIVE_CONTROL_ARMS:
            if neg_arm not in arm_table:
                continue
            for tr in tracks:
                hits_detail = [
                    {
                        "example_id": str(r["example_id"]),
                        "expected_answer": str(r.get("expected_answer", "")),
                        "pred_text": str(r.get("pred_text", "")),
                    }
                    for r in grouped[(neg_arm, tr)]
                    if float(r.get("metrics", {}).get("normalized_em", 0.0)) > 0.0
                ]
                if hits_detail:
                    n_tr = len(grouped[(neg_arm, tr)])
                    hit_desc = ", ".join(
                        f"{h['example_id']} ({h['expected_answer']} -> {_sanitize_cell(h['pred_text'], 60)})"
                        for h in hits_detail
                    )
                    dir_warnings.append(
                        {
                            "code": "NEGATIVE_CONTROL_HIT",
                            "severity": "RED_FLAG",
                            "direction": direction,
                            "arm": neg_arm,
                            "track": tr,
                            "hits": len(hits_detail),
                            "n": n_tr,
                            "examples": hits_detail,
                            "message": (
                                f"[{direction}] Negative control '{neg_arm}' scored "
                                f"{len(hits_detail)}/{n_tr} ({len(hits_detail)/n_tr:.1%}) EM on '{tr}': {hit_desc}"
                            ),
                        }
                    )

        # (c) Soft-prompt overfit disqualifier (rev5 rule: mounted NLL < oracle NLL while KL > 0.05)
        if oracle_entry and "mounted" in arm_table:
            o_nll = oracle_entry["overall"]["mean_nll"]
            m_nll = arm_table["mounted"]["overall"]["mean_nll"]
            m_kl = arm_table["mounted"]["overall"]["mean_kl"]
            if o_nll is not None and m_nll is not None and m_kl is not None:
                if m_nll < o_nll - 1e-6 and m_kl > 0.05:
                    dir_warnings.append(
                        {
                            "code": "SOFT_PROMPT_OVERFIT",
                            "severity": "RED_FLAG",
                            "direction": direction,
                            "message": (
                                f"[{direction}] Soft-prompt overfit signal: mounted mean NLL "
                                f"({m_nll:.4f}) < native_oracle ({o_nll:.4f}) with KL={m_kl:.4f}."
                            ),
                        }
                    )

            # (d) Asymmetric 0% EM failure transparency flag
            m_ov_hits = arm_table["mounted"]["overall"]["norm_em_hits"]
            m_ov_n = arm_table["mounted"]["overall"]["n"]
            o_ov_em = oracle_entry["overall"]["norm_em"]
            if m_ov_n > 0 and m_ov_hits == 0 and (o_ov_em is not None and o_ov_em >= 0.50):
                dir_warnings.append(
                    {
                        "code": "MOUNTED_ZERO_EM",
                        "severity": "RED_FLAG",
                        "direction": direction,
                        "message": (
                            f"[{direction}] Asymmetric transfer failure: mounted scored 0/{m_ov_n} (0.0%) EM "
                            f"across all tracks while native_oracle scored {o_ov_em:.1%}."
                        ),
                    }
                )

        directions_out[direction] = {
            "direction": direction,
            "gpu_skus": all_skus,
            "tracks": tracks,
            "arms": arms,
            "arm_table": arm_table,
            "dual_flips": {
                "overall": {
                    "n_paired": total_paired,
                    "n_distinct_gt": total_distinct_gt,
                    "dual_flip_count": total_dual_flips,
                    "dual_flip_rate": (
                        round(total_dual_flips / total_distinct_gt, 6) if total_distinct_gt > 0 else None
                    ),
                    "binomial_tail": overall_binom_p,
                },
                "tracks": dual_flips_by_track,
                "all_flips": all_flips,
            },
            "fisher_exact": {
                "overall": fisher_overall,
                "tracks": fisher_by_track,
            },
            "kl_bootstrap": kl_bootstrap,
            "warnings": dir_warnings,
        }
        all_warnings.extend(dir_warnings)

    return {
        "source": source_label,
        "sha256": sha256,
        "n_records": len(records),
        "directions_order": direction_order,
        "directions": directions_out,
        "warnings": all_warnings,
    }


def audit_jsonl_file(
    jsonl_path: Path,
    *,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Load and audit a `v2.2.8-eval-rev5` JSONL file from disk."""
    p = Path(jsonl_path)
    if not p.exists():
        raise FileNotFoundError(f"JSONL file not found: {p}")
    digest = sha256_file(p)
    records = [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return audit_jsonl_records(
        records,
        source_label=str(p),
        sha256=digest,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )


# ---------------------------------------------------------------------------
# 3. PLS Hub DC-Mean Baseline & Pythagorean Centered Dynamic Geometry Audit
# ---------------------------------------------------------------------------


def _dc_stats_from_mu_sigma(norm_mu: float, sigma: float) -> dict[str, float]:
    """Compute exact DC-mean ratio `||mu||/sigma`, `DC_only_angle_deg`, and `DC_only_rel_l2`."""
    eps = 1e-12
    ratio = norm_mu / max(sigma, eps)
    denom = math.sqrt(1.0 + ratio * ratio)
    dc_cos = min(1.0, max(-1.0, ratio / denom))
    dc_angle_deg = math.degrees(math.acos(dc_cos))
    dc_rel_l2 = 1.0 / denom
    return {
        "norm_mu": round(norm_mu, 6),
        "sigma": round(sigma, 6),
        "mu_over_sigma": round(ratio, 6),
        "dc_only_cos": round(dc_cos, 6),
        "dc_only_angle_deg": round(dc_angle_deg, 4),
        "dc_only_rel_l2": round(dc_rel_l2, 6),
    }


def _extract_pls_family_dc(pls_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract family A & B DC-mean / dynamic-sigma statistics from grouped or flat PLS dicts."""
    if "band_hubs" in pls_dict and pls_dict["band_hubs"]:
        band_hubs = pls_dict["band_hubs"]
        norm_mu_a = _l2_norm_flat(pls_dict["mu_A"])
        sigma_a = float(band_hubs[0]["sigma_A"])

        mu_b_sq = 0.0
        sig_b_sq = 0.0
        bands_detail: list[dict[str, Any]] = []
        for idx, bh in enumerate(band_hubs):
            n_mb = _l2_norm_flat(bh["mu_B"])
            sb = float(bh["sigma_B"])
            mu_b_sq += n_mb * n_mb
            sig_b_sq += sb * sb
            b_stats = _dc_stats_from_mu_sigma(n_mb, sb)
            b_stats["band"] = idx
            b_stats["d_b"] = int(bh.get("d_b", 0))
            b_stats["effective_rank"] = int(bh.get("effective_rank", bh.get("rank", 0)))
            bands_detail.append(b_stats)

        norm_mu_b = math.sqrt(mu_b_sq)
        sigma_b = math.sqrt(sig_b_sq)
        return {
            "grouped": True,
            "num_bands": len(band_hubs),
            "d_a": int(pls_dict.get("d_a", 0)),
            "d_b": int(pls_dict.get("d_b", 0)),
            "n_samples": int(pls_dict.get("n_samples", 0)),
            "family_A": _dc_stats_from_mu_sigma(norm_mu_a, sigma_a),
            "family_B": _dc_stats_from_mu_sigma(norm_mu_b, sigma_b),
            "family_B_bands": bands_detail,
        }

    norm_mu_a = _l2_norm_flat(pls_dict["mu_A"])
    norm_mu_b = _l2_norm_flat(pls_dict["mu_B"])
    sigma_a = float(pls_dict["sigma_A"])
    sigma_b = float(pls_dict["sigma_B"])
    return {
        "grouped": False,
        "num_bands": 1,
        "d_a": int(pls_dict.get("d_a", 0)),
        "d_b": int(pls_dict.get("d_b", 0)),
        "n_samples": int(pls_dict.get("n_samples", 0)),
        "family_A": _dc_stats_from_mu_sigma(norm_mu_a, sigma_a),
        "family_B": _dc_stats_from_mu_sigma(norm_mu_b, sigma_b),
        "family_B_bands": [],
    }


def _infer_phase0_target_family(phase_key: str) -> str:
    """Infer whether a `phase0_*` dict targets family 'A' or family 'B'.

    Conventions across KVHawk v2.4.3*:
      - `phase0_e2q`, `phase0_e2i`, `phase0_e2l`, `phase0_a2b`, `*_to_b` -> target 'B'
      - `phase0_q2e`, `phase0_i2e`, `phase0_l2e`, `phase0_b2a`, `*_to_a` -> target 'A'
    """
    k = phase_key.lower()
    if k.endswith("2e") or k.endswith("b2a") or k.endswith("_to_a"):
        return "A"
    if "e2" in k or "a2b" in k or k.endswith("_to_b"):
        return "B"
    return "B"


def _pythagorean_centered_from_rel_l2(rel_l2: float, mu_over_sigma: float) -> dict[str, Any]:
    """Derive exact Pythagorean centered dynamic `rel_l2`, `R²`, and `centered_angle_deg`.

    Since `||X||_F^2 = N * (||mu||^2 + sigma^2) = ||X - mu||_F^2 * (1 + (||mu||/sigma)^2)`:
      - `centered_rel_l2 = rel_l2 * sqrt(1 + (||mu||/sigma)^2)`
      - `centered_r2     = 1 - centered_rel_l2^2`
      - `centered_angle  = arccos(sqrt(max(0, centered_r2)))` (OLS/PLS projection identity)
    """
    scale = math.sqrt(1.0 + mu_over_sigma * mu_over_sigma)
    centered_rel_l2 = float(rel_l2) * scale
    centered_r2 = 1.0 - centered_rel_l2 * centered_rel_l2
    if centered_r2 >= 0.0:
        cos_c = math.sqrt(min(1.0, centered_r2))
        centered_angle_deg = math.degrees(math.acos(cos_c))
    else:
        cos_c = 0.0
        centered_angle_deg = 90.0
    return {
        "pythagorean_scale": round(scale, 6),
        "centered_rel_l2": round(centered_rel_l2, 6),
        "centered_r2": round(centered_r2, 6),
        "centered_cos_ols": round(cos_c, 6),
        "centered_angle_deg": round(centered_angle_deg, 4),
        "r2_negative": bool(centered_r2 < 0.0),
    }


def audit_pls_hub_dict(
    ckpt: dict[str, Any],
    *,
    source_label: str = "<memory>",
    sha256: str | None = None,
) -> dict[str, Any]:
    """Audit a deserialized `*_pls_hub.pt` dict (pure Python, zero torch required)."""
    warnings: list[dict[str, Any]] = []
    schema = str(ckpt.get("schema", "unknown"))
    hub_dim = int(ckpt.get("hub_dim", 0))
    num_bands = int(ckpt.get("num_bands", 1))

    if "pls_k" not in ckpt:
        raise ValueError(f"PLS hub checkpoint {source_label} missing required 'pls_k' key")

    k_dc = _extract_pls_family_dc(ckpt["pls_k"])
    v_dc = _extract_pls_family_dc(ckpt["pls_v"]) if "pls_v" in ckpt else None

    # Red-flag check: ||mu|| / sigma > 1.0 on Keys or Values
    for tensor_kind, dc_info in (("K", k_dc), ("V", v_dc)):
        if dc_info is None:
            continue
        for fam_label, fam_key in (("Family A (source/E4B)", "family_A"), ("Family B (partner)", "family_B")):
            stats = dc_info[fam_key]
            if stats["mu_over_sigma"] > 1.0:
                warnings.append(
                    {
                        "code": "PLS_HIGH_DC_MEAN",
                        "severity": "RED_FLAG",
                        "source": source_label,
                        "tensor": tensor_kind,
                        "family": fam_key,
                        "mu_over_sigma": stats["mu_over_sigma"],
                        "dc_only_angle_deg": stats["dc_only_angle_deg"],
                        "message": (
                            f"[PLS Hub {tensor_kind} {fam_label}] ||mu||/sigma = "
                            f"{stats['mu_over_sigma']:.4f} > 1.0 (constant DC-only baseline angle = "
                            f"{stats['dc_only_angle_deg']:.2f} deg). NEVER present uncentered cosine/angle "
                            "without centered R^2 and centered_angle_deg!"
                        ),
                    }
                )

    # Audit every phase0_* direction in the checkpoint
    phase0_keys = [k for k in ckpt.keys() if k.startswith("phase0_")]
    directions: dict[str, Any] = {}
    for pk in phase0_keys:
        p0 = ckpt[pk]
        if not isinstance(p0, dict) or "rel_l2_k" not in p0:
            continue
        target_fam = _infer_phase0_target_family(pk)
        target_dc = k_dc["family_A"] if target_fam == "A" else k_dc["family_B"]
        pyth = _pythagorean_centered_from_rel_l2(
            float(p0["rel_l2_k"]),
            float(target_dc["mu_over_sigma"]),
        )
        entry: dict[str, Any] = {
            "phase0_key": pk,
            "target_family": target_fam,
            "uncentered_angle_deg": round(float(p0.get("angle_deg", float("nan"))), 4),
            "uncentered_mean_cos_k": round(float(p0.get("mean_cos_k", float("nan"))), 6),
            "uncentered_rel_l2_k": round(float(p0["rel_l2_k"]), 6),
            "sigma_active_cross": round(float(p0["sigma_active_cross"]), 6)
            if "sigma_active_cross" in p0
            else None,
            "sigma_null_cross": round(float(p0["sigma_null_cross"]), 6)
            if "sigma_null_cross" in p0
            else None,
            "target_norm_mu": target_dc["norm_mu"],
            "target_sigma": target_dc["sigma"],
            "target_mu_over_sigma": target_dc["mu_over_sigma"],
            "dc_only_angle_deg": target_dc["dc_only_angle_deg"],
            "dc_only_rel_l2": target_dc["dc_only_rel_l2"],
            "pythagorean": pyth,
        }
        # Preserve stored held-out centered values when present in newer hubs
        if "centered_r2_k" in p0:
            entry["stored_centered_r2_k"] = round(float(p0["centered_r2_k"]), 6)
        if "centered_rel_l2_k" in p0:
            entry["stored_centered_rel_l2_k"] = round(float(p0["centered_rel_l2_k"]), 6)
        if "centered_angle_deg" in p0:
            entry["stored_centered_angle_deg"] = round(float(p0["centered_angle_deg"]), 4)
        if "dc_only_angle_deg" in p0:
            entry["stored_dc_only_angle_deg"] = round(float(p0["dc_only_angle_deg"]), 4)
        directions[pk] = entry

    return {
        "source": source_label,
        "sha256": sha256,
        "schema": schema,
        "hub_dim": hub_dim,
        "num_bands": num_bands,
        "pls_k_dc": k_dc,
        "pls_v_dc": v_dc,
        "directions": directions,
        "warnings": warnings,
    }


def audit_pls_hub_file(pls_hub_path: Path) -> dict[str, Any]:
    """Lazily load `*_pls_hub.pt` (imports `torch` ONLY here!) and audit it."""
    p = Path(pls_hub_path)
    if not p.exists():
        raise FileNotFoundError(f"PLS hub checkpoint not found: {p}")
    digest = sha256_file(p)
    if p.suffix.lower() == ".json":
        ckpt = json.loads(p.read_text(encoding="utf-8"))
    else:
        # Strict lazy import so top-level module remains ZERO_TORCH_OK.
        import torch

        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint in {p}, got {type(ckpt).__name__}")
    return audit_pls_hub_dict(ckpt, source_label=str(p), sha256=digest)


# ---------------------------------------------------------------------------
# 4. Triton Mount Benchmark Arithmetic & Anti-Synthetic Verifier
# ---------------------------------------------------------------------------


def _ratio_within_rounding(
    reported: float,
    num: float,
    den: float,
    *,
    input_round_half: float = 0.0005,
    output_tol: float = 0.015,
    scale: float = 1.0,
) -> tuple[bool, float, float, float]:
    """Verify `reported ≈ scale * num / den` with exact 3-decimal input rounding intervals."""
    if den <= 0.0:
        return False, float("nan"), float("nan"), float("nan")
    calc = scale * num / den
    den_lo = max(1e-9, den - input_round_half)
    den_hi = den + input_round_half
    num_lo = max(0.0, num - input_round_half)
    num_hi = num + input_round_half
    lo = scale * num_lo / den_hi - output_tol
    hi = scale * num_hi / den_lo + output_tol
    ok = lo <= reported <= hi
    return ok, calc, lo, hi


def audit_triton_bench_dict(
    data: dict[str, Any],
    *,
    source_label: str = "<memory>",
    sha256: str | None = None,
    tol_ms: float = 0.01,
) -> dict[str, Any]:
    """Verify all sums (`<= 0.01 ms`), speedup ratios, `single_shot` mode, and zero synthetic constants."""
    warnings: list[dict[str, Any]] = []
    errors: list[str] = []

    schema = str(data.get("schema", "unknown"))
    device = str(data.get("device", "unknown"))
    rows = data.get("rows", [])
    if not isinstance(rows, list) or not rows:
        errors.append("Triton benchmark JSON has no 'rows' entries.")

    # Parity verification
    parity = data.get("parity", [])
    max_parity_diff = max((float(x.get("max_abs_diff_fp32", 0.0)) for x in parity), default=0.0)
    parity_ok = bool(parity) and max_parity_diff < 1e-5
    if not parity_ok:
        errors.append(f"Parity check failed or missing (max_abs_diff_fp32={max_parity_diff:.3e}).")

    # Zero-synthetic-constant structural checks
    native_model = data.get("native_model")
    has_native_model = (
        isinstance(native_model, dict)
        and bool(native_model.get("model_id"))
        and float(native_model.get("weights_vram_gib", 0.0)) > 0.0
    )
    if not has_native_model:
        msg = "Missing real 'native_model' metadata block (synthetic prefill suspected)."
        errors.append(msg)
        warnings.append({"code": "TRITON_SYNTHETIC_CONSTANT", "severity": "CRITICAL", "message": msg})

    top_real_seam = data.get("real_seam_ms")
    per_row_real_seams = [
        float(r["real_seam_ms"])
        for r in rows
        if isinstance(r, dict) and r.get("real_seam_ms") is not None
    ]
    all_rows_have_real_seam = (
        len(rows) > 0
        and len(per_row_real_seams) == len(rows)
        and all(abs(s - 4.5) >= 1e-6 and s > 0.0 for s in per_row_real_seams)
    )
    has_valid_top_seam = top_real_seam is not None and abs(float(top_real_seam) - 4.5) >= 1e-6 and float(top_real_seam) > 0.0
    if not (has_valid_top_seam or all_rows_have_real_seam):
        msg = f"Missing or synthetic real_seam_ms (top={top_real_seam!r}, per_row={per_row_real_seams!r}; 4.5 ms placeholder forbidden)."
        errors.append(msg)
        warnings.append({"code": "TRITON_SYNTHETIC_CONSTANT", "severity": "CRITICAL", "message": msg})

    row_audits: list[dict[str, Any]] = []
    max_sum_err_ms = 0.0
    all_single_shot = True
    zero_synthetic_constants = has_native_model and (has_valid_top_seam or all_rows_have_real_seam)

    by_ctx: dict[int, dict[str, Any]] = {}
    for row in rows:
        ctx = int(row["context_len"])
        by_ctx[ctx] = row
        row_errs: list[str] = []

        # Synthetic constant checks per row
        if "real_seam_ms" not in row:
            zero_synthetic_constants = False
            row_errs.append(f"ctx={ctx}: missing 'real_seam_ms' (legacy synthetic 'seam_ms' detected)")
        if "real_native_prefill_ms" not in row:
            zero_synthetic_constants = False
            row_errs.append(
                f"ctx={ctx}: missing 'real_native_prefill_ms' (legacy synthetic 'native_prefill_ms' detected)"
            )

        seam_ms = float(row.get("real_seam_ms", row.get("seam_ms", 0.0)))
        native_ms = float(row.get("real_native_prefill_ms", row.get("native_prefill_ms", 0.0)))

        if abs(seam_ms - 4.5) < 1e-6:
            zero_synthetic_constants = False
            row_errs.append(f"ctx={ctx}: seam_ms == 4.5 (synthetic placeholder constant)")
        if ctx == 4096 and (abs(native_ms - 42.0) < 1e-6 or abs(native_ms - 47.7) < 1e-6):
            zero_synthetic_constants = False
            row_errs.append(f"ctx={ctx}: native_prefill_ms == {native_ms} (synthetic constant)")

        mode = row.get("native_prefill_mode")
        if mode != "single_shot":
            all_single_shot = False
            row_errs.append(f"ctx={ctx}: native_prefill_mode={mode!r} != 'single_shot'")

        # Exact sum checks (<= tol_ms = 0.01 ms)
        calc_eager_ttft = (
            float(row["eager_unpack_ms"])
            + float(row["eager_h2d_ms"])
            + float(row["eager_spoke_ms"])
            + seam_ms
        )
        err_eager = abs(float(row["eager_ttft_ms"]) - calc_eager_ttft)

        calc_fused_gpu = (
            float(row["fused_h2d_ms"])
            + float(row["triton_unpack_ms"])
            + float(row["fused_spoke_ms"])
            + seam_ms
        )
        err_fused_gpu = abs(float(row["fused_gpu_mount_ms"]) - calc_fused_gpu)

        calc_fused_tot = float(row["parse_ms"]) + float(row["fused_gpu_mount_ms"])
        err_fused_tot = abs(float(row["fused_total_ttft_ms"]) - calc_fused_tot)

        row_max_sum_err = max(err_eager, err_fused_gpu, err_fused_tot)
        max_sum_err_ms = max(max_sum_err_ms, row_max_sum_err)

        for label, err_val, rep_v, calc_v in (
            ("eager_ttft_ms", err_eager, float(row["eager_ttft_ms"]), calc_eager_ttft),
            ("fused_gpu_mount_ms", err_fused_gpu, float(row["fused_gpu_mount_ms"]), calc_fused_gpu),
            ("fused_total_ttft_ms", err_fused_tot, float(row["fused_total_ttft_ms"]), calc_fused_tot),
        ):
            if err_val > tol_ms:
                row_errs.append(
                    f"ctx={ctx}: {label} sum mismatch rep={rep_v:.3f} vs calc={calc_v:.3f} "
                    f"(diff={err_val:.4f} ms > {tol_ms} ms)"
                )

        # Ratio checks (interval-verified for 3-decimal rounded timings)
        ratio_checks: dict[str, Any] = {}
        for rname, num, den, scale in (
            ("unpack_speedup_x", float(row["eager_unpack_ms"]), float(row["triton_unpack_ms"]), 1.0),
            ("ttft_speedup_x", float(row["eager_ttft_ms"]), float(row["fused_total_ttft_ms"]), 1.0),
            ("vs_native_gpu_x", native_ms, float(row["fused_gpu_mount_ms"]), 1.0),
            ("vs_native_total_x", native_ms, float(row["fused_total_ttft_ms"]), 1.0),
            (
                "triton_unpack_share_pct",
                float(row["triton_unpack_ms"]),
                float(row["fused_total_ttft_ms"]),
                100.0,
            ),
        ):
            rep_val = float(row[rname])
            ok, calc_val, lo, hi = _ratio_within_rounding(rep_val, num, den, scale=scale)
            ratio_checks[rname] = {
                "reported": rep_val,
                "computed": round(calc_val, 4),
                "ok": ok,
            }
            if not ok:
                row_errs.append(
                    f"ctx={ctx}: {rname} mismatch rep={rep_val} outside [{lo:.3f}, {hi:.3f}] (calc={calc_val:.3f})"
                )

        errors.extend(row_errs)
        row_audits.append(
            {
                "context_len": ctx,
                "native_prefill_mode": mode,
                "real_seam_ms": seam_ms,
                "real_native_prefill_ms": native_ms,
                "fused_gpu_mount_ms": float(row["fused_gpu_mount_ms"]),
                "fused_total_ttft_ms": float(row["fused_total_ttft_ms"]),
                "eager_ttft_ms": float(row["eager_ttft_ms"]),
                "vs_native_gpu_x": float(row["vs_native_gpu_x"]),
                "vs_native_total_x": float(row["vs_native_total_x"]),
                "unpack_speedup_x": float(row["unpack_speedup_x"]),
                "max_sum_err_ms": round(row_max_sum_err, 6),
                "ratios": ratio_checks,
                "ok": len(row_errs) == 0,
                "errors": row_errs,
            }
        )

    # Top-level summary checks
    if 4096 in by_ctx and "speedup_4k_vs_native" in data:
        if abs(float(data["speedup_4k_vs_native"]) - float(by_ctx[4096]["vs_native_gpu_x"])) > 0.01:
            errors.append(
                f"speedup_4k_vs_native={data['speedup_4k_vs_native']} != row(4096).vs_native_gpu_x={by_ctx[4096]['vs_native_gpu_x']}"
            )
    if 32768 in by_ctx and "speedup_32k_vs_native" in data:
        if abs(float(data["speedup_32k_vs_native"]) - float(by_ctx[32768]["vs_native_gpu_x"])) > 0.01:
            errors.append(
                f"speedup_32k_vs_native={data['speedup_32k_vs_native']} != row(32768).vs_native_gpu_x={by_ctx[32768]['vs_native_gpu_x']}"
            )

    if not all_single_shot:
        warnings.append(
            {
                "code": "TRITON_NOT_SINGLE_SHOT",
                "severity": "CRITICAL",
                "message": f"[{source_label}] One or more rows do not have native_prefill_mode == 'single_shot'.",
            }
        )
    if not zero_synthetic_constants:
        warnings.append(
            {
                "code": "TRITON_SYNTHETIC_CONSTANT",
                "severity": "CRITICAL",
                "message": f"[{source_label}] Synthetic constants detected in Triton benchmark JSON.",
            }
        )
    if errors and not warnings:
        warnings.append(
            {
                "code": "TRITON_ARITHMETIC_MISMATCH",
                "severity": "CRITICAL",
                "message": f"[{source_label}] Triton benchmark arithmetic verification failed: {errors[0]}",
            }
        )

    verified = (
        len(errors) == 0
        and parity_ok
        and all_single_shot
        and zero_synthetic_constants
        and max_sum_err_ms <= tol_ms
    )

    return {
        "source": source_label,
        "sha256": sha256,
        "schema": schema,
        "device": device,
        "native_model": native_model,
        "real_seam_tokens": data.get("real_seam_tokens"),
        "real_seam_ms": top_real_seam,
        "parity_ok": parity_ok,
        "max_parity_diff_fp32": max_parity_diff,
        "all_single_shot": all_single_shot,
        "zero_synthetic_constants": zero_synthetic_constants,
        "max_sum_err_ms": round(max_sum_err_ms, 6),
        "tol_ms": tol_ms,
        "speedup_4k_vs_native": data.get("speedup_4k_vs_native"),
        "speedup_32k_vs_native": data.get("speedup_32k_vs_native"),
        "production_ready": data.get("production_ready"),
        "verified": verified,
        "rows": row_audits,
        "errors": errors,
        "warnings": warnings,
    }


def audit_triton_bench_file(path: Path, *, tol_ms: float = 0.01) -> dict[str, Any]:
    """Load and audit a `triton_mount_*_bench.json` file from disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Triton benchmark JSON not found: {p}")
    digest = sha256_file(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    return audit_triton_bench_dict(data, source_label=str(p), sha256=digest, tol_ms=tol_ms)


# ---------------------------------------------------------------------------
# 5. Combined Audit Assembly + Markdown & Console Rendering
# ---------------------------------------------------------------------------


def build_audit_report(
    *,
    jsonl_paths: Sequence[Path] = (),
    eval_script_path: Path | None = None,
    pls_hub_paths: Sequence[Path] = (),
    triton_bench_paths: Sequence[Path] = (),
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    title: str = "Plato's Light — Independent Public Skeptic Receipt Audit",
) -> dict[str, Any]:
    """Run all requested receipt verifications and assemble a unified report dict."""
    eval_audit = audit_eval_script(eval_script_path) if eval_script_path is not None else None
    jsonl_audits = [
        audit_jsonl_file(
            p,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        for p in jsonl_paths
    ]
    pls_audits = [audit_pls_hub_file(p) for p in pls_hub_paths]
    triton_audits = [audit_triton_bench_file(p) for p in triton_bench_paths]

    all_warnings: list[dict[str, Any]] = []
    if eval_audit is not None:
        all_warnings.extend(eval_audit["warnings"])
    for ja in jsonl_audits:
        all_warnings.extend(ja["warnings"])
    for pa in pls_audits:
        all_warnings.extend(pa["warnings"])
    for ta in triton_audits:
        all_warnings.extend(ta["warnings"])

    integrity_ok = True
    if eval_audit is not None and not eval_audit["verified"]:
        integrity_ok = False
    if any(not ta["verified"] for ta in triton_audits):
        integrity_ok = False

    return {
        "schema": "kvhawk.platos_light_public_audit/v1.0",
        "title": title,
        "locked_eval_sha256": LOCKED_EVAL_REV5_SHA256,
        "bootstrap_seed": int(bootstrap_seed),
        "bootstrap_resamples": int(bootstrap_resamples),
        "integrity_ok": integrity_ok,
        "eval_script": eval_audit,
        "jsonl_audits": jsonl_audits,
        "pls_hub_audits": pls_audits,
        "triton_bench_audits": triton_audits,
        "red_flag_warnings": all_warnings,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render release-grade GitHub-Flavored Markdown audit report."""
    lines: list[str] = []
    lines.append(f"# {report['title']}")
    lines.append("")
    lines.append(f"- **Audit Schema:** `{report['schema']}`")
    lines.append(
        f"- **Cryptographic & Arithmetic Integrity:** "
        f"`{'PASS' if report['integrity_ok'] else 'FAIL'}`"
    )
    lines.append(
        f"- **Bootstrap Config:** `seed={report['bootstrap_seed']}`, "
        f"`resamples={report['bootstrap_resamples']}` (pure Python stdlib, zero scipy/torch)"
    )
    lines.append(f"- **Automatic Honesty Red-Flag Warnings:** `{len(report['red_flag_warnings'])}`")

    ev = report.get("eval_script")
    if ev is not None:
        status = "VERIFIED" if ev["verified"] else "MISMATCH"
        lines.append(
            f"- **Locked `eval_kvlight_strict.py` SHA-256:** `{status}` "
            f"(`{ev['actual_sha256']}` vs `{ev['expected_sha256']}`)"
        )
    lines.append("")

    # Section 0: Automatic Honesty Red-Flag Warnings (front and center!)
    lines.append("## Automatic Honesty Red-Flag Warnings")
    lines.append("")
    if not report["red_flag_warnings"]:
        lines.append("- None triggered.")
    else:
        for w in report["red_flag_warnings"]:
            lines.append(f"- **[{w['severity']}: `{w['code']}`]** {w['message']}")
    lines.append("")

    # Section 1: Executive Summary across all JSONL directions
    if report["jsonl_audits"]:
        lines.append("## Executive Summary Scorecard (All Audited Directions)")
        lines.append("")
        lines.append(
            "| Source | Direction | Track A Mounted | Track A CF-Swap | Track A Wrong | "
            "Track A Dual-Flips | All Dual-Flips | Fisher `p` (TrA M vs W) | Binom `p` (`p_side=0.05`) | "
            "KL Reduction vs Wrong [95% CI] | KL Reduction vs Seam [95% CI] |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ja in report["jsonl_audits"]:
            src_name = Path(ja["source"]).name
            for d_name in ja["directions_order"]:
                d = ja["directions"][d_name]
                ta_m = d["arm_table"].get("mounted", {}).get("tracks", {}).get("track_a_semantic_cf")
                ta_c = (
                    d["arm_table"]
                    .get("counterfactual_nonce_swap", {})
                    .get("tracks", {})
                    .get("track_a_semantic_cf")
                )
                ta_w = d["arm_table"].get("wrong_cartridge", {}).get("tracks", {}).get("track_a_semantic_cf")
                ta_df = d["dual_flips"]["tracks"].get("track_a_semantic_cf")
                ov_df = d["dual_flips"]["overall"]
                ta_fi = d["fisher_exact"]["tracks"].get("track_a_semantic_cf")
                kl_w = d["kl_bootstrap"]["mounted_vs_wrong_cartridge"]["overall"]
                kl_s = d["kl_bootstrap"]["mounted_vs_seam_only"]["overall"]

                def _em_cell(b: dict[str, Any] | None) -> str:
                    if not b or b["n"] == 0:
                        return "n/a"
                    return f"{b['norm_em_hits']}/{b['n']} ({b['norm_em']:.0%})"

                df_cell = (
                    f"{ta_df['dual_flip_count']}/{ta_df['n_distinct_gt']}"
                    if ta_df
                    else "n/a"
                )
                all_df_cell = f"{ov_df['dual_flip_count']}/{ov_df['n_distinct_gt']}"
                fi_cell = _fmt_p(ta_fi["mounted_vs_wrong_p"]) if ta_fi else "n/a"
                bi_cell = (
                    _fmt_p(ta_df["binomial_tail"]["p_side_0.05"]["p_value"])
                    if ta_df
                    else "n/a"
                )
                klw_cell = (
                    f"{kl_w['mean_reduction']:+.3f} [{kl_w['ci_low']:+.3f}, {kl_w['ci_high']:+.3f}]"
                    if kl_w["mean_reduction"] is not None
                    else "n/a"
                )
                kls_cell = (
                    f"{kl_s['mean_reduction']:+.3f} [{kl_s['ci_low']:+.3f}, {kl_s['ci_high']:+.3f}]"
                    if kl_s["mean_reduction"] is not None
                    else "n/a"
                )
                lines.append(
                    f"| `{src_name}` | `{d_name}` | {_em_cell(ta_m)} | {_em_cell(ta_c)} | "
                    f"{_em_cell(ta_w)} | {df_cell} | {all_df_cell} | {fi_cell} | {bi_cell} | {klw_cell} | {kls_cell} |"
                )
        lines.append("")

    # Section 2: Detailed Per-JSONL & Per-Direction Receipts
    for ja in report["jsonl_audits"]:
        lines.append(f"## Receipt File: `{Path(ja['source']).name}`")
        lines.append("")
        lines.append(f"- **Path:** `{ja['source']}`")
        if ja.get("sha256"):
            lines.append(f"- **SHA-256:** `{ja['sha256']}`")
        lines.append(f"- **Total Records:** `{ja['n_records']}`")
        lines.append("")

        for d_name in ja["directions_order"]:
            d = ja["directions"][d_name]
            tracks = d["tracks"]
            lines.append(f"### Direction: `{d_name}`")
            if d["gpu_skus"]:
                lines.append(f"- **GPU SKU(s):** `{', '.join(d['gpu_skus'])}`")
            lines.append("")

            # 2a. Per-track accuracy & KL table
            lines.append("#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)")
            lines.append("")
            hdr = ["Arm"]
            sep = ["---"]
            for tr in tracks:
                hdr.append(f"{tr} EM")
                hdr.append(f"{tr} KL")
                sep.extend(["---:", "---:"])
            hdr.extend(["Overall EM", "Overall KL", "Attn-Out Cos"])
            sep.extend(["---:", "---:", "---:"])
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("|" + "|".join(sep) + "|")

            for arm in d["arms"]:
                row_cells = [f"`{arm}`"]
                ae = d["arm_table"][arm]
                for tr in tracks:
                    ts = ae["tracks"][tr]
                    if ts["n"] > 0:
                        row_cells.append(f"{ts['norm_em_hits']}/{ts['n']} ({ts['norm_em']:.3f})")
                        row_cells.append(f"{ts['mean_kl']:.4f}" if ts["mean_kl"] is not None else "n/a")
                    else:
                        row_cells.extend(["n/a", "n/a"])
                ov = ae["overall"]
                row_cells.append(
                    f"{ov['norm_em_hits']}/{ov['n']} ({ov['norm_em']:.3f})" if ov["n"] > 0 else "n/a"
                )
                row_cells.append(f"{ov['mean_kl']:.4f}" if ov["mean_kl"] is not None else "n/a")
                row_cells.append(f"{ov['mean_attn_cos']:.4f}" if ov["mean_attn_cos"] is not None else "n/a")
                lines.append("| " + " | ".join(row_cells) + " |")
            lines.append("")

            # 2b. Exact Statistical Significance
            lines.append("#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)")
            lines.append("")
            lines.append(
                "| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | "
                "Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | "
                "Binom `p` (`p_side=0.10`, `p_dual=0.01`) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
            for scope_label, fi, df in [
                (tr, d["fisher_exact"]["tracks"][tr], d["dual_flips"]["tracks"][tr])
                for tr in tracks
            ] + [("**OVERALL (pooled)**", d["fisher_exact"]["overall"], d["dual_flips"]["overall"])]:
                b05 = df["binomial_tail"]["p_side_0.05"]["p_value"]
                b10 = df["binomial_tail"]["p_side_0.10"]["p_value"]
                lines.append(
                    f"| {scope_label} | "
                    f"{fi['mounted_hits']}/{fi['mounted_n']} vs {fi['wrong_hits']}/{fi['wrong_n']} (`p={_fmt_p(fi['mounted_vs_wrong_p'])}`) | "
                    f"{fi['cf_swap_hits']}/{fi['cf_swap_n']} vs {fi['wrong_hits']}/{fi['wrong_n']} (`p={_fmt_p(fi['cf_swap_vs_wrong_p'])}`) | "
                    f"{df['dual_flip_count']}/{df['n_distinct_gt']} | "
                    f"`{_fmt_p(b05)}` | `{_fmt_p(b10)}` |"
                )
            lines.append("")

            lines.append(
                "| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | "
                "Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |"
            )
            lines.append("|---|---|---:|---:|---:|---:|---:|---|")
            for comp_key in ("mounted_vs_wrong_cartridge", "mounted_vs_seam_only"):
                comp = d["kl_bootstrap"][comp_key]
                bname = comp["baseline_arm"]
                for scope_label, ci in [
                    ("**OVERALL**", comp["overall"]),
                ] + [(tr, comp["tracks"][tr]) for tr in tracks]:
                    if ci["n_pairs"] == 0:
                        continue
                    lines.append(
                        f"| `mounted` vs `{bname}` | {scope_label} | {ci['n_pairs']} | "
                        f"{ci['mounted_mean_kl']:.4f} | {ci['baseline_mean_kl']:.4f} | "
                        f"{ci['mean_reduction']:+.4f} | [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] | "
                        f"`{'YES' if ci['significant'] else 'NO'}` |"
                    )
            lines.append("")

            # 2c. True Dual-Directional Counterfactual Flips Verbatim
            flips = d["dual_flips"]["all_flips"]
            lines.append(
                f"#### 3. True Dual-Directional Counterfactual Flips "
                f"(`{len(flips)}/{d['dual_flips']['overall']['n_distinct_gt']}` verbatim)"
            )
            lines.append("")
            if not flips:
                lines.append("_No dual-directional counterfactual flips recorded for this direction._")
            else:
                lines.append(
                    "| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |"
                )
                lines.append("|---|---|---|---|")
                for fl in flips:
                    wkl = f"{fl['wrong_kl']:.3f}" if fl["wrong_kl"] is not None else "n/a"
                    lines.append(
                        f"| `{fl['task_id']}` | `{fl['mounted_gt']}` -> `{_sanitize_cell(fl['mounted_pred'])}` ({fl['mounted_kl']:.3f}) "
                        f"| `{fl['cf_gt']}` -> `{_sanitize_cell(fl['cf_pred'])}` ({fl['cf_kl']:.3f}) "
                        f"| `{_sanitize_cell(fl['wrong_pred'])}` ({wkl}) |"
                    )
            lines.append("")

    # Section 3: PLS Hub DC-Mean Baseline & Pythagorean Centered Geometry Audit
    for pa in report["pls_hub_audits"]:
        lines.append(f"## PLS Hub Geometry & DC-Mean Baseline Audit: `{Path(pa['source']).name}`")
        lines.append("")
        lines.append(f"- **Path:** `{pa['source']}`")
        if pa.get("sha256"):
            lines.append(f"- **SHA-256:** `{pa['sha256']}`")
        lines.append(
            f"- **Schema:** `{pa['schema']}` | `hub_dim={pa['hub_dim']}` | `num_bands={pa['num_bands']}`"
        )
        lines.append("")

        lines.append("### DC-Mean Baseline (`||mu|| / sigma` & Constant-Mean `DC_only_angle_deg`)")
        lines.append("")
        lines.append("| Tensor | Family | `||mu||` | `sigma` | `||mu|| / sigma` | `DC_only_angle_deg` | `DC_only_rel_l2` | Red Flag (`>1.0`) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for tk, dc in (("K (`pls_k`)", pa["pls_k_dc"]), ("V (`pls_v`)", pa["pls_v_dc"])):
            if dc is None:
                continue
            for flab, fkey in (("Family A", "family_A"), ("Family B", "family_B")):
                st = dc[fkey]
                rf = "YES (>1.0)" if st["mu_over_sigma"] > 1.0 else "no"
                lines.append(
                    f"| {tk} | {flab} | {st['norm_mu']:.4f} | {st['sigma']:.4f} | "
                    f"**{st['mu_over_sigma']:.4f}** | {st['dc_only_angle_deg']:.2f}° | "
                    f"{st['dc_only_rel_l2']:.4f} | `{rf}` |"
                )
        lines.append("")

        if pa["directions"]:
            lines.append("### Cross-Family Transfer: Uncentered vs Pythagorean Centered Dynamic Geometry")
            lines.append("")
            lines.append(
                "| Phase 0 Direction | Target | Uncentered Angle | Uncentered `rel_l2_k` | "
                "`||mu||/sigma` | `DC_only_angle` | **Centered `rel_l2`** | **Centered `R²`** | "
                "**Centered Angle** | `sigma_active_cross` |"
            )
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for pk, dd in pa["directions"].items():
                py = dd["pythagorean"]
                sig_act = f"{dd['sigma_active_cross']:.4f}" if dd["sigma_active_cross"] is not None else "n/a"
                lines.append(
                    f"| `{pk}` | Family {dd['target_family']} | {dd['uncentered_angle_deg']:.2f}° | "
                    f"{dd['uncentered_rel_l2_k']:.4f} | {dd['target_mu_over_sigma']:.4f} | "
                    f"{dd['dc_only_angle_deg']:.2f}° | **{py['centered_rel_l2']:.4f}** | "
                    f"**{py['centered_r2']:.4f}** | **{py['centered_angle_deg']:.2f}°** | {sig_act} |"
                )
            lines.append("")

        bands = pa["pls_k_dc"].get("family_B_bands") or []
        if bands:
            lines.append("### Per-Band Key DC-Mean Breakdown (Family B)")
            lines.append("")
            lines.append("| Band | `d_b` | Eff. Rank | `||mu_B||` | `sigma_B` | `||mu||/sigma` | `DC_only_angle_deg` |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for b in bands:
                lines.append(
                    f"| {b['band']} | {b['d_b']} | {b['effective_rank']} | "
                    f"{b['norm_mu']:.4f} | {b['sigma']:.4f} | {b['mu_over_sigma']:.4f} | {b['dc_only_angle_deg']:.2f}° |"
                )
            lines.append("")

    # Section 4: Triton Mount Benchmark Arithmetic & Anti-Synthetic Verification
    for ta in report["triton_bench_audits"]:
        lines.append(f"## Triton Mount Benchmark Verification: `{Path(ta['source']).name}`")
        lines.append("")
        lines.append(f"- **Path:** `{ta['source']}`")
        if ta.get("sha256"):
            lines.append(f"- **SHA-256:** `{ta['sha256']}`")
        lines.append(f"- **Schema:** `{ta['schema']}` | **Device:** `{ta['device']}`")
        if isinstance(ta.get("native_model"), dict):
            nm = ta["native_model"]
            lines.append(
                f"- **Native Model:** `{nm.get('model_id')}` (`{nm.get('dtype')}`, "
                f"`attn={nm.get('attn_implementation')}`, `weights={nm.get('weights_vram_gib')} GiB`)"
            )
        lines.append(
            f"- **Checks:** `verified={ta['verified']}` | `max_sum_err_ms={ta['max_sum_err_ms']:.4f} ms` "
            f"(limit `{ta['tol_ms']} ms`) | `all_single_shot={ta['all_single_shot']}` | "
            f"`zero_synthetic_constants={ta['zero_synthetic_constants']}` | "
            f"`parity_ok={ta['parity_ok']}` (`max_abs_diff={ta['max_parity_diff_fp32']:.2e}`)"
        )
        lines.append("")
        lines.append(
            "| Context | Mode | Real Seam (ms) | Fused GPU Mount (ms) | Fused Total TTFT (ms) | "
            "Real Native Prefill (ms) | vs Native GPU | vs Native Total | Unpack Speedup | Max Sum Err (ms) | Row OK |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in ta["rows"]:
            lines.append(
                f"| {r['context_len']:,} | `{r['native_prefill_mode']}` | {r['real_seam_ms']:.3f} | "
                f"{r['fused_gpu_mount_ms']:.3f} | {r['fused_total_ttft_ms']:.3f} | "
                f"{r['real_native_prefill_ms']:.3f} | {r['vs_native_gpu_x']:.2f}x | "
                f"{r['vs_native_total_x']:.2f}x | {r['unpack_speedup_x']:.2f}x | "
                f"{r['max_sum_err_ms']:.4f} | `{'PASS' if r['ok'] else 'FAIL'}` |"
            )
        if ta["errors"]:
            lines.append("")
            lines.append("**Verification Errors:**")
            for e in ta["errors"]:
                lines.append(f"- {e}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_terminal_summary(report: dict[str, Any]) -> str:
    """Render concise, clean console output for one-command terminal verification."""
    out: list[str] = []
    bar = "=" * 78
    out.append(bar)
    out.append(f"  {report['title']}")
    out.append(bar)
    out.append(
        f"  Integrity: {'PASS' if report['integrity_ok'] else 'FAIL'} | "
        f"Red-Flag Warnings: {len(report['red_flag_warnings'])} | "
        f"Bootstrap: seed={report['bootstrap_seed']}, N={report['bootstrap_resamples']}"
    )
    ev = report.get("eval_script")
    if ev is not None:
        out.append(
            f"  Eval SHA-256: {'OK' if ev['verified'] else 'MISMATCH'} "
            f"({ev['actual_sha256'] or 'MISSING'})"
        )

    if report["red_flag_warnings"]:
        out.append("\n[RED-FLAG HONESTY WARNINGS]")
        for w in report["red_flag_warnings"]:
            out.append(f"  ! [{w['severity']}:{w['code']}] {w['message']}")

    for ja in report["jsonl_audits"]:
        out.append(f"\n[JSONL] {ja['source']} (records={ja['n_records']})")
        for d_name in ja["directions_order"]:
            d = ja["directions"][d_name]
            out.append(f"\n  --- Direction: {d_name} ---")
            tracks = d["tracks"]
            header = f"  {'Arm':26s} | " + " | ".join(f"{t[:19]:19s}" for t in tracks) + " | Overall KL"
            out.append(header)
            out.append("  " + "-" * (len(header) - 2))
            for arm in d["arms"]:
                ae = d["arm_table"][arm]
                cells = []
                for t in tracks:
                    ts = ae["tracks"][t]
                    if ts["n"] > 0:
                        cell = f"{ts['norm_em_hits']:2d}/{ts['n']:2d} ({ts['norm_em']:6.1%})"
                        cells.append(f"{cell:19s}")
                    else:
                        cells.append(f"{'n/a':19s}")
                kl = ae["overall"]["mean_kl"]
                kl_s = f"{kl:7.4f}" if kl is not None else "    n/a"
                out.append(f"  {arm:26s} | " + " | ".join(cells) + f" | {kl_s}")

            # Compact stats per track
            out.append("  Significance:")
            for t in tracks:
                fi = d["fisher_exact"]["tracks"][t]
                df = d["dual_flips"]["tracks"][t]
                b05 = df["binomial_tail"]["p_side_0.05"]["p_value"]
                b10 = df["binomial_tail"]["p_side_0.10"]["p_value"]
                out.append(
                    f"    {t:20s} | Fisher(M vs W)={_fmt_p(fi['mounted_vs_wrong_p']):>9s} | "
                    f"Fisher(CF vs W)={_fmt_p(fi['cf_swap_vs_wrong_p']):>9s} | "
                    f"DualFlips={df['dual_flip_count']:2d}/{df['n_distinct_gt']:2d} "
                    f"(p05={_fmt_p(b05)}, p10={_fmt_p(b10)})"
                )
            for ckey in ("mounted_vs_wrong_cartridge", "mounted_vs_seam_only"):
                ci = d["kl_bootstrap"][ckey]["overall"]
                if ci["n_pairs"] > 0:
                    out.append(
                        f"    KL_red({ckey:26s}): {ci['mean_reduction']:+.4f} nats "
                        f"95% CI [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] "
                        f"({'SIG' if ci['significant'] else 'ns'})"
                    )
            flips = d["dual_flips"]["all_flips"]
            if flips:
                out.append(f"  Dual-Directional Counterfactual Flips ({len(flips)}):")
                for fl in flips:
                    out.append(f"    * {fl['verbatim']}")

    for pa in report["pls_hub_audits"]:
        out.append(f"\n[PLS HUB] {pa['source']} (schema={pa['schema']}, bands={pa['num_bands']})")
        for pk, dd in pa["directions"].items():
            py = dd["pythagorean"]
            out.append(
                f"  {pk:12s} (Target {dd['target_family']}): ||mu||/sigma={dd['target_mu_over_sigma']:.4f}, "
                f"DC_only={dd['dc_only_angle_deg']:.2f} deg | "
                f"uncentered={dd['uncentered_angle_deg']:.2f} deg (rel_l2={dd['uncentered_rel_l2_k']:.4f}) -> "
                f"centered_rel_l2={py['centered_rel_l2']:.4f}, R2={py['centered_r2']:.4f}, "
                f"centered_angle={py['centered_angle_deg']:.2f} deg"
            )

    for ta in report["triton_bench_audits"]:
        out.append(
            f"\n[TRITON BENCH] {ta['source']} | verified={ta['verified']} | "
            f"max_sum_err={ta['max_sum_err_ms']:.4f} ms | "
            f"single_shot={ta['all_single_shot']} | zero_synthetic={ta['zero_synthetic_constants']}"
        )
        for r in ta["rows"]:
            out.append(
                f"  ctx={r['context_len']:5d}: gpu_mount={r['fused_gpu_mount_ms']:6.3f} ms, "
                f"total_ttft={r['fused_total_ttft_ms']:7.3f} ms, "
                f"native={r['real_native_prefill_ms']:8.3f} ms ({r['native_prefill_mode']}) -> "
                f"{r['vs_native_gpu_x']:5.2f}x GPU / {r['vs_native_total_x']:5.2f}x total "
                f"[{'OK' if r['ok'] else 'FAIL'}]"
            )

    out.append(bar)
    return "\n".join(out)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="One-Command Public Skeptic Verifier for Plato's Light receipts (ZERO_TORCH_OK)."
    )
    p.add_argument(
        "--jsonl",
        action="extend",
        nargs="+",
        type=Path,
        default=[],
        help="One or more v2.2.8-eval-rev5 strict example JSONL paths (repeatable).",
    )
    p.add_argument(
        "--eval-script",
        type=Path,
        default=None,
        help="Optional path to benchmarks/v228/eval_kvlight_strict.py to verify locked SHA-256.",
    )
    p.add_argument(
        "--pls-hub",
        action="extend",
        nargs="+",
        type=Path,
        default=[],
        help="Optional path(s) to *_pls_hub.pt checkpoint(s) for DC-mean & Pythagorean centered audit.",
    )
    p.add_argument(
        "--triton-bench",
        action="extend",
        nargs="+",
        type=Path,
        default=[],
        help="Optional path(s) to triton_mount_*_bench.json for exact sum/ratio & anti-synthetic verification.",
    )
    p.add_argument("--out-json", type=Path, default=None, help="Optional output path for JSON audit report.")
    p.add_argument("--out-md", type=Path, default=None, help="Optional output path for Markdown audit report.")
    p.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Number of paired bootstrap resamples (default: {DEFAULT_BOOTSTRAP_RESAMPLES}).",
    )
    p.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Deterministic PRNG seed for paired bootstrap (default: {DEFAULT_BOOTSTRAP_SEED}).",
    )
    p.add_argument(
        "--title",
        type=str,
        default="Plato's Light — Independent Public Skeptic Receipt Audit",
        help="Optional title for the generated Markdown report.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress console table summary (still writes --out-json / --out-md).",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not (args.jsonl or args.eval_script or args.pls_hub or args.triton_bench):
        print(
            "ERROR: Provide at least one of --jsonl, --eval-script, --pls-hub, or --triton-bench.",
            file=sys.stderr,
        )
        return 2

    report = build_audit_report(
        jsonl_paths=args.jsonl,
        eval_script_path=args.eval_script,
        pls_hub_paths=args.pls_hub,
        triton_bench_paths=args.triton_bench,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        title=args.title,
    )

    if not args.quiet:
        print(render_terminal_summary(report))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown(report), encoding="utf-8")

    return 0 if report["integrity_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
