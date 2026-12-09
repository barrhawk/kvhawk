"""Copy-on-Write (CoW) Speculative State Lookup and Shadow Diff engine."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List

from .monitor import SEVERITY_ORDER, DevianceReport, evaluate_deviance
from .protocol import KVFrame

if TYPE_CHECKING:
    from .controller import KVTopController


@dataclass
class SpeculativePreview:
    """Result of executing candidate ops on a CoW shadow fork without mutating live state."""

    ops: List[Dict[str, Any]]
    live_frame: KVFrame
    shadow_frame: KVFrame
    live_deviance: DevianceReport
    shadow_deviance: DevianceReport
    delta_deviance_score: float
    severity_transition: str
    delta_attn: Dict[str, float] = field(default_factory=dict)
    delta_bisect: Dict[str, float] = field(default_factory=dict)
    delta_self_jev: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    verdict: str = "NEUTRAL"  # "IMPROVED" | "REGRESSED" | "NEUTRAL"
    op_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "kv_speculate/v1",
            "ops": list(self.ops),
            "verdict": self.verdict,
            "severity_transition": self.severity_transition,
            "delta_deviance_score": round(self.delta_deviance_score, 4),
            "delta_attn": {k: round(v, 2) for k, v in self.delta_attn.items()},
            "delta_bisect": {k: round(v, 3) for k, v in self.delta_bisect.items()},
            "delta_self_jev": [round(x, 3) for x in self.delta_self_jev],
            "live_deviance": self.live_deviance.to_dict(),
            "shadow_deviance": self.shadow_deviance.to_dict(),
            "op_results": list(self.op_results),
            "live_frame": self.live_frame.to_dict(compact=True),
            "shadow_frame": self.shadow_frame.to_dict(compact=True),
        }


def run_speculation(ctrl: "KVTopController", ops: List[Dict[str, Any]]) -> SpeculativePreview:
    """Fork a CoW shadow copy of `ctrl`, apply `ops` on the shadow, and compute the full diff."""
    live_frame = copy.deepcopy(ctrl.current_frame())
    live_dev = evaluate_deviance(live_frame, ctrl.profile)

    # Create an isolated CoW shadow controller (no file I/O, no watchdog loops)
    from .controller import KVTopController

    shadow_ctrl = KVTopController(
        frames=[copy.deepcopy(live_frame)],
        mode=ctrl.mode,
        source_mode=ctrl.source_mode,
        speed=ctrl.speed,
        override_log_path=None,
        record_path=None,
        profile=ctrl.profile,
        watchdog_rules=[],
    )
    shadow_ctrl.selected_page_idx = ctrl.selected_page_idx
    shadow_ctrl.sort_key = ctrl.sort_key
    shadow_ctrl.frozen = ctrl.frozen

    op_results: List[Dict[str, Any]] = []
    for raw_op in ops:
        clean_op = dict(raw_op)
        clean_op.pop("dry_run", None)
        res = shadow_ctrl.apply_command(clean_op)
        op_results.append(res)

    shadow_frame = copy.deepcopy(shadow_ctrl.current_frame())
    shadow_dev = evaluate_deviance(shadow_frame, ctrl.profile)

    live_by_id = {p.id: p for p in live_frame.pages}
    shadow_by_id = {p.id: p for p in shadow_frame.pages}
    all_ids = list(dict.fromkeys(list(live_by_id.keys()) + list(shadow_by_id.keys())))

    delta_attn: Dict[str, float] = {}
    delta_bisect: Dict[str, float] = {}
    for pid in all_ids:
        lp = live_by_id.get(pid)
        sp = shadow_by_id.get(pid)
        da = (sp.attn_pct if sp else 0.0) - (lp.attn_pct if lp else 0.0)
        db = (sp.bisect_delta if sp else 0.0) - (lp.bisect_delta if lp else 0.0)
        if abs(da) >= 0.05:
            delta_attn[pid] = round(da, 2)
        if abs(db) >= 0.005:
            delta_bisect[pid] = round(db, 3)

    delta_jev = [
        round(shadow_frame.self_jev.s1 - live_frame.self_jev.s1, 3),
        round(shadow_frame.self_jev.s2 - live_frame.self_jev.s2, 3),
        round(shadow_frame.self_jev.s3 - live_frame.self_jev.s3, 3),
    ]

    delta_dev = round(shadow_dev.deviance_score - live_dev.deviance_score, 4)
    sev_live = SEVERITY_ORDER[live_dev.severity]
    sev_shadow = SEVERITY_ORDER[shadow_dev.severity]
    if sev_shadow < sev_live or delta_dev <= -0.05:
        verdict = "IMPROVED"
    elif sev_shadow > sev_live or delta_dev >= 0.05:
        verdict = "REGRESSED"
    else:
        verdict = "NEUTRAL"

    return SpeculativePreview(
        ops=list(ops),
        live_frame=live_frame,
        shadow_frame=shadow_frame,
        live_deviance=live_dev,
        shadow_deviance=shadow_dev,
        delta_deviance_score=delta_dev,
        severity_transition=f"{live_dev.severity} -> {shadow_dev.severity}",
        delta_attn=delta_attn,
        delta_bisect=delta_bisect,
        delta_self_jev=delta_jev,
        verdict=verdict,
        op_results=op_results,
    )
