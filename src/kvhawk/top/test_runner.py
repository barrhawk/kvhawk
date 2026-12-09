"""Integrated Latent Test Runner (`kvhawk-top test <fixtures_dir> [--json]`) for CI & DreamCycle gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .benchmark import benchmark_trace
from .breakpoints import evaluate_breakpoints, parse_breakpoint
from .monitor import get_profile, evaluate_deviance
from .protocol import load_trace_jsonl


def run_fixture_suite(fixtures_dir: Path | str) -> Dict[str, Any]:
    """Discover and verify all `fixture_step*.jsonl` + `fixture_step*_expected.json` pairs."""
    root = Path(fixtures_dir)
    if not root.exists() or not root.is_dir():
        return {
            "schema": "kv_test_suite/v1",
            "fixtures_dir": str(root),
            "total": 0,
            "passed": 0,
            "failed": 0,
            "overall_gate": "FAIL",
            "error": f"Fixtures directory not found: {root}",
            "results": [],
        }

    expected_files = sorted(root.glob("fixture_step*_expected.json"))
    results: List[Dict[str, Any]] = []
    passed = 0
    failed = 0

    for exp_path in expected_files:
        stem = exp_path.name.removesuffix("_expected.json")
        trace_path = root / f"{stem}.jsonl"
        if not trace_path.exists():
            gz_path = root / f"{stem}.jsonl.gz"
            if gz_path.exists():
                trace_path = gz_path

        failures: List[str] = []
        if not trace_path.exists():
            failed += 1
            results.append(
                {
                    "fixture": stem,
                    "passed": False,
                    "failures": [f"Missing paired trace file: {trace_path.name}"],
                }
            )
            continue

        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        frames = load_trace_jsonl(trace_path)
        bench = benchmark_trace(frames)

        # Locate the target step frame inside the fixture window
        target_step = int(exp.get("step", frames[0].step))
        center_frame = next((f for f in frames if f.step == target_step), frames[len(frames) // 2])
        prof = get_profile(exp.get("profile"))
        dev = evaluate_deviance(center_frame, prof)

        inv = exp.get("invariants", {})
        if inv.get("zero_leak_ok") and bench["max_leak_mib"] > 0.0:
            failures.append(f"Leak violation: max_leak_mib={bench['max_leak_mib']} > 0.0")
        if inv.get("page_limit_ok") and bench["page_limit_violations"] > 0:
            failures.append(f"Page limit violation: count={bench['page_limit_violations']}")
        if "taint_status" in inv and center_frame.taint_status != inv["taint_status"]:
            failures.append(
                f"Taint status mismatch: expected {inv['taint_status']!r}, got {center_frame.taint_status!r}"
            )
        if "expected_severity" in inv and dev.severity != inv["expected_severity"]:
            failures.append(
                f"Deviance severity mismatch: expected {inv['expected_severity']!r}, got {dev.severity!r}"
            )
        if "max_deviance_score" in inv and dev.deviance_score > float(inv["max_deviance_score"]):
            failures.append(
                f"Deviance score {dev.deviance_score:.3f} > max {float(inv['max_deviance_score']):.3f}"
            )
        if not bench["invariants"]["zero_torch_ok"]:
            failures.append("ZERO_TORCH_OK violated")

        # Verify expected breakpoint hits if specified
        expected_bp_hits = exp.get("breakpoint_hits", [])
        if expected_bp_hits:
            bp_objs = []
            for bp_dict in exp.get("active_breakpoints", []):
                if bp_dict.get("expr"):
                    bp_objs.append(parse_breakpoint(str(bp_dict["expr"])))
            actual_hits = evaluate_breakpoints(bp_objs, center_frame, dev)
            if not actual_hits and any(h.get("step") == target_step for h in expected_bp_hits):
                failures.append("Expected breakpoint did not trip at target step")

        ok = len(failures) == 0
        if ok:
            passed += 1
        else:
            failed += 1

        results.append(
            {
                "fixture": stem,
                "step": target_step,
                "passed": ok,
                "severity": dev.severity,
                "deviance_score": dev.deviance_score,
                "max_leak_mib": bench["max_leak_mib"],
                "failures": failures,
            }
        )

    overall = "PASS" if (len(results) > 0 and failed == 0) else "FAIL"
    return {
        "schema": "kv_test_suite/v1",
        "fixtures_dir": str(root),
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "overall_gate": overall,
        "results": results,
    }
