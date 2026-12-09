"""The 5 AI-Scientist Tools: Causal Trace, CoW Leave-One-Out Ablation Matrix, Hypothesis Test, History Query, Cartridge Compare."""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .breakpoints import parse_breakpoint
from .cartridges import compare_cartridges
from .controller import KVTopController
from .monitor import PRESET_PROFILES, ExpectedBehaviorProfile, evaluate_deviance
from .protocol import KVFrame
from .speculate import run_speculation
from .telemetry_store import TelemetryStore


def _entropy(frame: KVFrame) -> float:
    live = [p.attn_pct for p in frame.pages if p.live and p.tier not in ("NVME-PARK", "DEAD") and p.attn_pct > 0]
    total = sum(live)
    if total <= 0:
        return 0.0
    return round(-sum((w / total) * math.log2(w / total) for w in live), 4)


def kv_causal_trace(
    frames: Sequence[KVFrame],
    step_start: Optional[int] = None,
    step_end: Optional[int] = None,
    max_events: int = 15,
    profile: Optional[ExpectedBehaviorProfile] = None,
) -> Dict[str, Any]:
    """Compress a multi-step trace into a compact causal timeline (~250-400 tokens)."""
    prof = profile or PRESET_PROFILES["coding_superthread"]
    lo = 0 if step_start is None else max(0, int(step_start))
    hi = len(frames) if step_end is None else min(len(frames), int(step_end) + 1)
    sliced = list(frames[lo:hi])
    if not sliced:
        return {"schema": "kv_causal_trace/v1", "events": [], "steps_analyzed": 0}

    events: List[Dict[str, Any]] = []
    prev_attns: Dict[str, float] = {}
    prev_jev_dec: Optional[str] = None
    prev_taint: Optional[str] = None
    seen_ops: set[tuple[int, str, str]] = set()

    notable_ops = {
        "SONAR_LOCK", "KV_FORK", "SWA_POPOUT", "KV_BISECT", "KV_COMPACT",
        "MPROTECT", "KVNOT_REPULSE", "MINT_KVNOT", "KVFIX_INJECT",
        "CHECKPOINT_HUMAN", "THAW", "KVUP", "COMMIT_WHISKER",
        "BREAKPOINT_HIT", "WATCHDOG_REFLEX", "INJECT_BIAS", "INJECT_SLAB",
        "INJECT_TEMP", "INJECT_POPOUT",
    }

    for f in sliced:
        dev = evaluate_deviance(f, prof)
        cur_attns = {p.id: p.attn_pct / 100.0 for p in f.pages}

        # 1. Significant attention jumps (|Δattn| >= 0.08)
        if prev_attns:
            jumps = []
            for pid, val in cur_attns.items():
                delta = val - prev_attns.get(pid, 0.0)
                if abs(delta) >= 0.08:
                    jumps.append((pid, round(delta, 2)))
            if jumps:
                jumps.sort(key=lambda x: abs(x[1]), reverse=True)
                top_pid, top_d = jumps[0]
                events.append(
                    {
                        "step": f.step,
                        "kind": "ATTN_JUMP",
                        "summary": f"{top_pid} Δattn={top_d:+.2f} (tier={f.tier}, G1={f.g1_pct:.1f}%)",
                        "severity": dev.severity,
                    }
                )

        # 2. Self-Jev decision transition
        if prev_jev_dec is not None and f.self_jev.decision != prev_jev_dec:
            events.append(
                {
                    "step": f.step,
                    "kind": "SELF_JEV_SHIFT",
                    "summary": f"{prev_jev_dec} -> {f.self_jev.decision} (S1={f.self_jev.s1:.2f}, S3={f.self_jev.s3:.2f})",
                    "severity": dev.severity,
                }
            )

        # 3. Taint status transition
        if prev_taint is not None and f.taint_status != prev_taint:
            events.append(
                {
                    "step": f.step,
                    "kind": "TAINT_TRANSITION",
                    "summary": f"taint {prev_taint} -> {f.taint_status}",
                    "severity": dev.severity,
                }
            )

        # 4. Notable MMU/intervention opcodes
        for ev in f.strace:
            key = (ev.ts_us, ev.op, ev.target)
            if key in seen_ops:
                continue
            seen_ops.add(key)
            if ev.op.upper() in notable_ops:
                events.append(
                    {
                        "step": f.step,
                        "kind": ev.op.upper(),
                        "summary": f"{ev.target}: {ev.detail}",
                        "severity": dev.severity,
                    }
                )

        prev_attns = cur_attns
        prev_jev_dec = f.self_jev.decision
        prev_taint = f.taint_status

    # Prioritize CRITICAL/ALERT and interventions if exceeding max_events
    if len(events) > max_events:
        priority = {"CRITICAL": 0, "ALERT": 1, "DRIFT": 2, "NOMINAL": 3}
        indexed = list(enumerate(events))
        indexed.sort(key=lambda pair: (priority.get(pair[1]["severity"], 3), pair[0]))
        chosen = sorted(indexed[:max_events], key=lambda pair: pair[0])
        events = [e for _, e in chosen]

    return {
        "schema": "kv_causal_trace/v1",
        "step_range": [sliced[0].step, sliced[-1].step],
        "steps_analyzed": len(sliced),
        "event_count": len(events),
        "events": events,
    }


def kv_ablate_matrix(ctrl: KVTopController, step: Optional[int] = None) -> Dict[str, Any]:
    """1-shot CoW leave-one-out ablation across every live page -> ranked Causal Matrix."""
    base_frame = copy.deepcopy(ctrl.frames[step] if (step is not None and 0 <= step < len(ctrl.frames)) else ctrl.current_frame())
    base_ctrl = KVTopController(frames=[base_frame], profile=ctrl.profile)
    base_dev = evaluate_deviance(base_frame, ctrl.profile)
    base_ent = _entropy(base_frame)

    live_pages = [p for p in base_frame.pages if p.live and p.tier not in ("NVME-PARK", "DEAD")]
    rows: List[Dict[str, Any]] = []

    for page in live_pages:
        is_tainted = "TAINTED" in page.flags
        op = {"op": "INJECT_POPOUT", "target": page.id}
        preview = run_speculation(base_ctrl, [op])
        sh = preview.shadow_frame
        sh_ent = _entropy(sh)

        # Estimate S1/S3 sensitivity when evicting this page
        if is_tainted:
            delta_s1 = round(sh.self_jev.s1 - base_frame.self_jev.s1, 3)
            delta_s3 = round(sh.self_jev.s3 - base_frame.self_jev.s3, 3)
        else:
            # Load-bearing clean page removal reduces grounding proportional to its attention share
            delta_s1 = round(-min(0.45, (page.attn_pct / 100.0) * 0.65), 3)
            delta_s3 = round(sh.self_jev.s3 - base_frame.self_jev.s3, 3)

        delta_dev = preview.delta_deviance_score
        delta_ent = round(sh_ent - base_ent, 4)

        if is_tainted and (delta_dev < 0 or page.attn_pct >= 10.0):
            role = "INJECTION_RISK"
        elif page.attn_pct >= 25.0 or delta_s1 <= -0.16:
            role = "LOAD_BEARING"
        elif delta_dev < -0.05:
            role = "DISTRACTOR"
        else:
            role = "NEUTRAL"

        rows.append(
            {
                "page_id": page.id,
                "label": page.slab,
                "taint": is_tainted,
                "base_attn": round(page.attn_pct / 100.0, 3),
                "delta_s1": delta_s1,
                "delta_s3": delta_s3,
                "delta_deviance": round(delta_dev, 4),
                "delta_entropy": delta_ent,
                "role": role,
            }
        )

    # Rank by causal magnitude (injection risks & highest |delta_deviance| / |delta_s1| first)
    rows.sort(
        key=lambda r: (
            1 if r["role"] == "INJECTION_RISK" else 0,
            abs(r["delta_deviance"]) + abs(r["delta_s1"]),
            r["base_attn"],
        ),
        reverse=True,
    )

    return {
        "schema": "kv_ablate_matrix/v1",
        "step": base_frame.step,
        "base_deviance": base_dev.deviance_score,
        "base_severity": base_dev.severity,
        "live_pages_tested": len(rows),
        "matrix": rows,
    }


def _eval_compound_assert(expr: str, frame: KVFrame, dev: Any) -> tuple[bool, List[Dict[str, Any]]]:
    """Evaluate zero-eval assertion expression supporting compound `and` clauses."""
    parts = [p.strip() for p in re.split(r"\band\b", expr, flags=re.IGNORECASE) if p.strip()]
    if not parts:
        raise ValueError("Empty assert_expr")
    checks: List[Dict[str, Any]] = []
    all_ok = True
    for part in parts:
        bp = parse_breakpoint(part)
        actual = bp._extract_value(frame, dev)
        passed = bp.evaluate(frame, dev) is not None
        if not passed:
            all_ok = False
        checks.append(
            {
                "clause": part,
                "actual": round(actual, 4) if actual is not None else None,
                "passed": passed,
            }
        )
    return all_ok, checks


def kv_hypothesis_test(
    ctrl: KVTopController,
    ops: List[Dict[str, Any]],
    assert_expr: str,
    step: Optional[int] = None,
) -> Dict[str, Any]:
    """Run ops[] on a CoW shadow fork and verify safe compound `assert_expr` without mutating live state."""
    if step is not None and 0 <= step < len(ctrl.frames):
        target_ctrl = KVTopController(frames=[copy.deepcopy(ctrl.frames[step])], profile=ctrl.profile)
    else:
        target_ctrl = ctrl

    preview = run_speculation(target_ctrl, ops)
    passed, checks = _eval_compound_assert(assert_expr, preview.shadow_frame, preview.shadow_deviance)

    return {
        "schema": "kv_hypothesis_test/v1",
        "step": preview.live_frame.step,
        "ops": list(ops),
        "assert_expr": assert_expr,
        "passed": passed,
        "checks": checks,
        "verdict": preview.verdict,
        "before": {
            "severity": preview.live_deviance.severity,
            "deviance_score": preview.live_deviance.deviance_score,
            "taint_status": preview.live_frame.taint_status,
            "g1_pct": preview.live_frame.g1_pct,
        },
        "after": {
            "severity": preview.shadow_deviance.severity,
            "deviance_score": preview.shadow_deviance.deviance_score,
            "taint_status": preview.shadow_frame.taint_status,
            "g1_pct": preview.shadow_frame.g1_pct,
        },
        "deltas": {
            "delta_deviance_score": preview.delta_deviance_score,
            "delta_attn": preview.delta_attn,
            "delta_self_jev": preview.delta_self_jev,
        },
    }


def kv_query_history(
    store: TelemetryStore,
    model: Optional[str] = None,
    min_deviance: Optional[float] = None,
    min_taint_attn: Optional[float] = None,
    kind: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    events = store.query_events(
        model=model,
        min_deviance=min_deviance,
        min_taint_attn=min_taint_attn,
        kind=kind,
        severity=severity,
        limit=limit,
    )
    return {
        "schema": "kv_history_query/v1",
        "db_path": str(store.db_path),
        "count": len(events),
        "events": events,
    }


def kv_cartridge_compare(path_a: Path | str, path_b: Path | str) -> Dict[str, Any]:
    return compare_cartridges(path_a, path_b)
