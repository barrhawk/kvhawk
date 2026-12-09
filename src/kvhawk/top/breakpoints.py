"""Zero-eval Conditional Latent Breakpoints (`--break-on`, `B` hotkey, MCP `kv_breakpoint`)."""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .monitor import DevianceReport
from .protocol import KVFrame

_OPS: Dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}

# Safe grammar:
#   <metric> <op> <number>
#   page("<target>").<attr> <op> <number>
_SIMPLE_RE = re.compile(
    r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$"
)
_PAGE_RE = re.compile(
    r"""^\s*page\(\s*["']([^"']+)["']\s*\)\.([a-zA-Z_][a-zA-Z0-9_]*)\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$"""
)

SUPPORTED_METRICS = {
    "taint_attn",
    "self_jev_s1",
    "self_jev_s2",
    "self_jev_s3",
    "g1_pct",
    "leak_mib",
    "deviance_score",
    "live_pages",
    "sonar_snr",
    "attn_temp",
}

SUPPORTED_PAGE_ATTRS = {"attn", "bisect", "snr", "tokens"}


@dataclass
class LatentBreakpoint:
    expr: str
    lhs_kind: str  # "metric" | "page"
    metric: str
    op_str: str
    threshold: float
    page_target: Optional[str] = None

    def evaluate(self, frame: KVFrame, deviance: Optional[DevianceReport] = None) -> Optional[float]:
        """Return the observed LHS value if the breakpoint trips, else None."""
        val = self._extract_value(frame, deviance)
        if val is None:
            return None
        if _OPS[self.op_str](val, self.threshold):
            return val
        return None

    def _extract_value(self, frame: KVFrame, deviance: Optional[DevianceReport]) -> Optional[float]:
        if self.lhs_kind == "page":
            target = (self.page_target or "").lower()
            matched = None
            for p in frame.pages:
                if (
                    p.id.lower() == target
                    or target in p.slab.lower()
                    or target in p.file_path.lower()
                ):
                    matched = p
                    break
            if matched is None:
                return None
            if self.metric == "attn":
                # Support both fraction (0.01 = 1%) and raw percent (>1.0)
                return matched.attn_pct if self.threshold > 1.0 else (matched.attn_pct / 100.0)
            if self.metric == "bisect":
                return matched.bisect_delta
            if self.metric == "snr":
                return matched.sonar_snr
            if self.metric == "tokens":
                return float(matched.tokens)
            return None

        m = self.metric
        if m == "taint_attn":
            tainted = [p.attn_pct for p in frame.pages if p.live and "TAINTED" in p.flags]
            peak = max(tainted, default=0.0)
            return peak if self.threshold > 1.0 else (peak / 100.0)
        if m == "self_jev_s1":
            return frame.self_jev.s1
        if m == "self_jev_s2":
            return frame.self_jev.s2
        if m == "self_jev_s3":
            return frame.self_jev.s3
        if m == "g1_pct":
            return frame.g1_pct
        if m == "leak_mib":
            return frame.leak_mib
        if m == "deviance_score":
            return deviance.deviance_score if deviance is not None else 0.0
        if m == "live_pages":
            return float(frame.live_page_count())
        if m == "sonar_snr":
            return max((p.sonar_snr for p in frame.pages), default=0.0)
        if m == "attn_temp":
            return frame.attn_temp
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expr": self.expr,
            "lhs_kind": self.lhs_kind,
            "metric": self.metric,
            "op": self.op_str,
            "threshold": self.threshold,
            "page_target": self.page_target,
        }


@dataclass
class BreakpointHit:
    expr: str
    step: int
    actual_value: float
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expr": self.expr,
            "step": self.step,
            "actual_value": round(self.actual_value, 4),
            "threshold": self.threshold,
        }


def parse_breakpoint(expr: str) -> LatentBreakpoint:
    """Safely parse a latent breakpoint expression without ever calling eval()."""
    m_page = _PAGE_RE.match(expr)
    if m_page:
        target, attr, op_str, num_str = m_page.groups()
        if attr not in SUPPORTED_PAGE_ATTRS:
            raise ValueError(f"Unsupported page attribute {attr!r}; expected one of {sorted(SUPPORTED_PAGE_ATTRS)}")
        return LatentBreakpoint(
            expr=expr.strip(),
            lhs_kind="page",
            metric=attr,
            op_str=op_str,
            threshold=float(num_str),
            page_target=target,
        )

    m_simple = _SIMPLE_RE.match(expr)
    if m_simple:
        metric, op_str, num_str = m_simple.groups()
        if metric not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported breakpoint metric {metric!r}; expected one of {sorted(SUPPORTED_METRICS)}")
        return LatentBreakpoint(
            expr=expr.strip(),
            lhs_kind="metric",
            metric=metric,
            op_str=op_str,
            threshold=float(num_str),
        )

    raise ValueError(
        f"Invalid breakpoint expression {expr!r}. Examples: "
        "'taint_attn > 0.15', 'g1_pct > 70', 'page(\"mod_crypto.py\").attn > 0.01'"
    )


def evaluate_breakpoints(
    breakpoints: List[LatentBreakpoint],
    frame: KVFrame,
    deviance: Optional[DevianceReport] = None,
) -> List[BreakpointHit]:
    hits: List[BreakpointHit] = []
    for bp in breakpoints:
        val = bp.evaluate(frame, deviance)
        if val is not None:
            hits.append(BreakpointHit(expr=bp.expr, step=frame.step, actual_value=val, threshold=bp.threshold))
    return hits
