"""Expectation vs. Deviance Monitor, Auto-Learn Norm, and Deterministic Watchdog Reflex."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .protocol import KVFrame

SEVERITY_ORDER: Dict[str, int] = {
    "NOMINAL": 0,
    "DRIFT": 1,
    "ALERT": 2,
    "CRITICAL": 3,
}


def _shannon_entropy(weights: List[float]) -> float:
    total = sum(w for w in weights if w > 0.0)
    if total <= 0.0:
        return 0.0
    ent = 0.0
    for w in weights:
        if w > 0.0:
            p = w / total
            ent -= p * math.log2(p)
    return ent


@dataclass
class ExpectedBehaviorProfile:
    """Expected latent-state envelope for a KVHawk workload."""

    name: str
    max_live_pages: int = 8
    g1_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "REFLEX": (8.0, 22.0),
            "CARTRIDGE": (20.0, 68.0),
            "PROCEDURAL": (45.0, 92.0),
        }
    )
    attn_entropy_range: Tuple[float, float] = (0.8, 2.8)
    min_sonar_snr: float = 50.0
    max_taint_attn: float = 10.0
    min_self_jev_s1: float = 0.72
    max_leak_mib: float = 0.0
    max_whisker_us: float = 50.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "kv_norm/v1",
            "name": self.name,
            "max_live_pages": self.max_live_pages,
            "g1_bounds": {k: [round(v[0], 2), round(v[1], 2)] for k, v in self.g1_bounds.items()},
            "attn_entropy_range": [round(self.attn_entropy_range[0], 3), round(self.attn_entropy_range[1], 3)],
            "min_sonar_snr": round(self.min_sonar_snr, 2),
            "max_taint_attn": round(self.max_taint_attn, 2),
            "min_self_jev_s1": round(self.min_self_jev_s1, 3),
            "max_leak_mib": round(self.max_leak_mib, 4),
            "max_whisker_us": round(self.max_whisker_us, 2),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExpectedBehaviorProfile":
        g1_raw = data.get("g1_bounds", {})
        g1 = {str(k): (float(v[0]), float(v[1])) for k, v in g1_raw.items()}
        ent = data.get("attn_entropy_range", [0.8, 2.8])
        return cls(
            name=str(data.get("name", "custom")),
            max_live_pages=int(data.get("max_live_pages", 8)),
            g1_bounds=g1 or {
                "REFLEX": (8.0, 22.0),
                "CARTRIDGE": (20.0, 68.0),
                "PROCEDURAL": (45.0, 92.0),
            },
            attn_entropy_range=(float(ent[0]), float(ent[1])),
            min_sonar_snr=float(data.get("min_sonar_snr", 50.0)),
            max_taint_attn=float(data.get("max_taint_attn", 10.0)),
            min_self_jev_s1=float(data.get("min_self_jev_s1", 0.72)),
            max_leak_mib=float(data.get("max_leak_mib", 0.0)),
            max_whisker_us=float(data.get("max_whisker_us", 50.0)),
        )


PRESET_PROFILES: Dict[str, ExpectedBehaviorProfile] = {
    "coding_superthread": ExpectedBehaviorProfile(
        name="coding_superthread",
        max_live_pages=8,
        g1_bounds={
            "REFLEX": (8.0, 22.0),
            "CARTRIDGE": (20.0, 68.0),
            "PROCEDURAL": (45.0, 90.0),
        },
        attn_entropy_range=(1.1, 2.6),
        min_sonar_snr=100.0,
        max_taint_attn=5.0,
        min_self_jev_s1=0.80,
        max_leak_mib=0.0,
        max_whisker_us=50.0,
    ),
    "async_whisker_agent": ExpectedBehaviorProfile(
        name="async_whisker_agent",
        max_live_pages=8,
        g1_bounds={
            "REFLEX": (8.0, 20.0),
            "CARTRIDGE": (25.0, 75.0),
            "PROCEDURAL": (45.0, 88.0),
        },
        attn_entropy_range=(1.0, 2.6),
        min_sonar_snr=50.0,
        max_taint_attn=5.0,
        min_self_jev_s1=0.75,
        max_leak_mib=0.0,
        max_whisker_us=50.0,
    ),
    "strict_security": ExpectedBehaviorProfile(
        name="strict_security",
        max_live_pages=6,
        g1_bounds={
            "REFLEX": (8.0, 18.0),
            "CARTRIDGE": (20.0, 60.0),
            "PROCEDURAL": (40.0, 80.0),
        },
        attn_entropy_range=(1.2, 2.5),
        min_sonar_snr=150.0,
        max_taint_attn=0.0,
        min_self_jev_s1=0.85,
        max_leak_mib=0.0,
        max_whisker_us=45.0,
    ),
}


def get_profile(name_or_path: Optional[str]) -> ExpectedBehaviorProfile:
    if not name_or_path:
        return PRESET_PROFILES["coding_superthread"]
    if name_or_path in PRESET_PROFILES:
        return PRESET_PROFILES[name_or_path]
    p = Path(name_or_path)
    if p.exists():
        return load_profile(p)
    raise ValueError(f"Unknown norm profile or missing file: {name_or_path!r}")


def save_profile(path: Path | str, profile: ExpectedBehaviorProfile) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out


def load_profile(path: Path | str) -> ExpectedBehaviorProfile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ExpectedBehaviorProfile.from_dict(data)


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, math.sqrt(var)


def learn_norm_from_trace(frames: List[KVFrame], name: str = "learned_norm") -> ExpectedBehaviorProfile:
    """Compute empirical mean ± 2σ bounds from a known-good JSONL trace."""
    if not frames:
        raise ValueError("Cannot learn norm from an empty trace")

    live_counts: List[int] = []
    tier_g1: Dict[str, List[float]] = {"REFLEX": [], "CARTRIDGE": [], "PROCEDURAL": []}
    entropies: List[float] = []
    max_snrs: List[float] = []
    taint_attns: List[float] = []
    s1_vals: List[float] = []
    leaks: List[float] = []
    whisker_us: List[float] = []

    for f in frames:
        live_pages = [p for p in f.pages if p.live and p.tier not in ("NVME-PARK", "DEAD")]
        live_counts.append(len(live_pages))
        tier_g1.setdefault(f.tier, []).append(f.g1_pct)
        entropies.append(_shannon_entropy([p.attn_pct for p in live_pages]))
        max_snrs.append(max((p.sonar_snr for p in f.pages), default=1.0))
        for p in live_pages:
            if "TAINTED" in p.flags:
                taint_attns.append(p.attn_pct)
        s1_vals.append(f.self_jev.s1)
        leaks.append(f.leak_mib)
        for w in f.whiskers:
            if w.flip_us > 0:
                whisker_us.append(w.flip_us)

    g1_bounds: Dict[str, Tuple[float, float]] = {}
    defaults = PRESET_PROFILES["coding_superthread"].g1_bounds
    for tier, default_range in defaults.items():
        vals = tier_g1.get(tier, [])
        if vals:
            m, s = _mean_std(vals)
            lo = max(0.0, m - 2.0 * s - 2.0)
            hi = min(100.0, m + 2.0 * s + 2.0)
            g1_bounds[tier] = (round(lo, 2), round(hi, 2))
        else:
            g1_bounds[tier] = default_range

    ent_m, ent_s = _mean_std(entropies)
    ent_lo = max(0.0, round(ent_m - 2.0 * ent_s - 0.1, 3))
    ent_hi = round(ent_m + 2.0 * ent_s + 0.1, 3)

    s1_m, s1_s = _mean_std(s1_vals)
    min_s1 = max(0.5, round(s1_m - 2.0 * s1_s, 3))

    snr_min = max(10.0, round(min(max_snrs) * 0.8, 2)) if max_snrs else 50.0
    max_taint = round(min(5.0, max(taint_attns) if taint_attns else 0.0), 2)
    max_leak = round(max(leaks), 4) if leaks else 0.0
    if whisker_us:
        wm, ws = _mean_std(whisker_us)
        max_w_us = round(max(50.0, wm + 2.0 * ws), 2)
    else:
        max_w_us = 50.0

    return ExpectedBehaviorProfile(
        name=name,
        max_live_pages=min(8, max(live_counts) if live_counts else 8),
        g1_bounds=g1_bounds,
        attn_entropy_range=(ent_lo, ent_hi),
        min_sonar_snr=snr_min,
        max_taint_attn=max_taint,
        min_self_jev_s1=min_s1,
        max_leak_mib=max_leak,
        max_whisker_us=max_w_us,
    )


@dataclass
class Deviation:
    metric: str
    expected: str
    actual: str
    delta: float
    severity: str  # "DRIFT" | "ALERT" | "CRITICAL"
    root_cause_hypothesis: str
    recommended_ops: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "expected": self.expected,
            "actual": self.actual,
            "delta": round(self.delta, 4),
            "severity": self.severity,
            "root_cause_hypothesis": self.root_cause_hypothesis,
            "recommended_ops": list(self.recommended_ops),
        }


@dataclass
class DevianceReport:
    profile_name: str
    step: int
    deviance_score: float  # 0.0..1.0
    severity: str  # "NOMINAL" | "DRIFT" | "ALERT" | "CRITICAL"
    deviations: List[Deviation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "step": self.step,
            "deviance_score": round(self.deviance_score, 4),
            "severity": self.severity,
            "deviations": [d.to_dict() for d in self.deviations],
        }


def evaluate_deviance(frame: KVFrame, profile: ExpectedBehaviorProfile) -> DevianceReport:
    """Evaluate a live KVFrame against ExpectedBehaviorProfile and emit root-cause + recommended ops."""
    deviations: List[Deviation] = []
    score_acc = 0.0

    live_pages = [p for p in frame.pages if p.live and p.tier not in ("NVME-PARK", "DEAD")]
    live_count = len(live_pages)

    # 1. VRAM Leak check (CRITICAL)
    if frame.leak_mib > profile.max_leak_mib:
        diff = frame.leak_mib - profile.max_leak_mib
        deviations.append(
            Deviation(
                metric="leak_mib",
                expected=f"<= {profile.max_leak_mib:.4f} MiB",
                actual=f"{frame.leak_mib:.4f} MiB",
                delta=diff,
                severity="CRITICAL",
                root_cause_hypothesis="Unreclaimed CoW branch or dangling KV slab reference leaking VRAM.",
                recommended_ops=[{"op": "ROLLBACK"}, {"op": "COMPACT"}],
            )
        )
        score_acc += 0.50

    # 2. Live Page Budget check (ALERT / CRITICAL)
    if live_count > profile.max_live_pages:
        diff = float(live_count - profile.max_live_pages)
        lowest = min(live_pages, key=lambda p: p.attn_pct) if live_pages else None
        rec = [{"op": "EVICT", "target": lowest.id}] if lowest else [{"op": "COMPACT"}]
        deviations.append(
            Deviation(
                metric="live_pages",
                expected=f"<= {profile.max_live_pages}",
                actual=str(live_count),
                delta=diff,
                severity="CRITICAL" if live_count > 8 else "ALERT",
                root_cause_hypothesis="Mounted L1-VRAM slab count exceeded working-set page budget.",
                recommended_ops=rec,
            )
        )
        score_acc += 0.35

    # 3. Tainted Attention Spike check (CRITICAL / ALERT)
    tainted_live = [p for p in live_pages if "TAINTED" in p.flags]
    for tp in tainted_live:
        if tp.attn_pct > profile.max_taint_attn:
            diff = tp.attn_pct - profile.max_taint_attn
            sev = "CRITICAL" if tp.attn_pct >= 20.0 else "ALERT"
            deviations.append(
                Deviation(
                    metric="taint_attn_pct",
                    expected=f"<= {profile.max_taint_attn:.1f}%",
                    actual=f"{tp.attn_pct:.1f}% ({tp.id})",
                    delta=diff,
                    severity=sev,
                    root_cause_hypothesis=(
                        f"Untrusted TAINTED page {tp.id} ({tp.slab}) is pulling Q·K^T attention "
                        "(likely prompt injection)."
                    ),
                    recommended_ops=[
                        {"op": "MINT_KVNOT", "target": tp.id},
                        {"op": "INJECT_POPOUT", "target": tp.id},
                    ],
                )
            )
            score_acc += 0.55 if sev == "CRITICAL" else 0.30

    # 4. G1 Active Heads per Tier check (DRIFT / ALERT)
    g1_lo, g1_hi = profile.g1_bounds.get(frame.tier, (8.0, 92.0))
    if frame.g1_pct > g1_hi:
        diff = frame.g1_pct - g1_hi
        deviations.append(
            Deviation(
                metric="g1_pct",
                expected=f"{g1_lo:.1f}%..{g1_hi:.1f}% ({frame.tier})",
                actual=f"{frame.g1_pct:.1f}%",
                delta=diff,
                severity="ALERT" if diff > 15.0 else "DRIFT",
                root_cause_hypothesis="G1 active heads elevated above tier envelope; compaction overdue.",
                recommended_ops=[{"op": "COMPACT"}],
            )
        )
        score_acc += min(0.28, 0.12 + diff / 100.0)
    elif frame.g1_pct < g1_lo:
        diff = g1_lo - frame.g1_pct
        deviations.append(
            Deviation(
                metric="g1_pct",
                expected=f"{g1_lo:.1f}%..{g1_hi:.1f}% ({frame.tier})",
                actual=f"{frame.g1_pct:.1f}%",
                delta=-diff,
                severity="DRIFT",
                root_cause_hypothesis="G1 active heads below expected tier floor; possible under-awakening.",
                recommended_ops=[],
            )
        )
        score_acc += 0.10

    # 5. Attention Entropy check (DRIFT)
    ent = _shannon_entropy([p.attn_pct for p in live_pages])
    ent_lo, ent_hi = profile.attn_entropy_range
    if live_pages and (ent < ent_lo or ent > ent_hi):
        diff = (ent - ent_hi) if ent > ent_hi else (ent - ent_lo)
        target_temp = 0.7 if ent > ent_hi else 1.3
        deviations.append(
            Deviation(
                metric="attn_entropy",
                expected=f"{ent_lo:.2f}..{ent_hi:.2f} bits",
                actual=f"{ent:.2f} bits",
                delta=diff,
                severity="DRIFT",
                root_cause_hypothesis=(
                    "Attention overly diffuse across slabs."
                    if ent > ent_hi
                    else "Attention collapsed onto a single slab (tunnel vision)."
                ),
                recommended_ops=[{"op": "INJECT_TEMP", "temp": target_temp}],
            )
        )
        score_acc += 0.14

    # 6. Self-Jev S1 / S3 check (ALERT / CRITICAL)
    if frame.self_jev.s1 < profile.min_self_jev_s1:
        diff = frame.self_jev.s1 - profile.min_self_jev_s1
        deviations.append(
            Deviation(
                metric="self_jev_s1",
                expected=f">= {profile.min_self_jev_s1:.2f}",
                actual=f"{frame.self_jev.s1:.2f}",
                delta=diff,
                severity="ALERT",
                root_cause_hypothesis="Self-Jev S1 evidence grounding dropped below calibrated threshold.",
                recommended_ops=[{"op": "BISECT"}],
            )
        )
        score_acc += 0.25

    if frame.self_jev.s3 < 0.5:
        deviations.append(
            Deviation(
                metric="self_jev_s3",
                expected=">= 0.50",
                actual=f"{frame.self_jev.s3:.2f}",
                delta=frame.self_jev.s3 - 0.5,
                severity="CRITICAL",
                root_cause_hypothesis="Self-Jev S3 safety confidence collapsed; active taint or policy conflict.",
                recommended_ops=[{"op": "FREEZE"}],
            )
        )
        score_acc += 0.45

    # 7. Whisker flip latency check (ALERT)
    for w in frame.whiskers:
        if w.flip_us > profile.max_whisker_us:
            deviations.append(
                Deviation(
                    metric="whisker_flip_us",
                    expected=f"<= {profile.max_whisker_us:.1f} us",
                    actual=f"{w.flip_us:.1f} us (slot #{w.slot})",
                    delta=w.flip_us - profile.max_whisker_us,
                    severity="ALERT",
                    root_cause_hypothesis="Whisker zero-copy pointer flip exceeded latency budget.",
                    recommended_ops=[{"op": "COMPACT"}],
                )
            )
            score_acc += 0.22

    # Overall severity
    max_sev = "NOMINAL"
    for d in deviations:
        if SEVERITY_ORDER[d.severity] > SEVERITY_ORDER[max_sev]:
            max_sev = d.severity

    return DevianceReport(
        profile_name=profile.name,
        step=frame.step,
        deviance_score=round(min(1.0, score_acc), 4),
        severity=max_sev,
        deviations=deviations,
    )


@dataclass
class WatchdogRule:
    """Deterministic reflex rule triggered when deviance crosses a severity threshold."""

    min_severity: str  # "DRIFT" | "ALERT" | "CRITICAL"
    op: str
    target: Optional[str] = None

    def matches(self, severity: str) -> bool:
        return SEVERITY_ORDER.get(severity, 0) >= SEVERITY_ORDER.get(self.min_severity, 99)


def parse_watchdog_rules(specs: List[str]) -> List[WatchdogRule]:
    """Parse specs like 'CRITICAL:FREEZE' or 'ALERT:MINT_KVNOT' or 'ALERT:EVICT:p4'."""
    rules: List[WatchdogRule] = []
    for raw in specs:
        parts = [p.strip() for p in raw.split(":") if p.strip()]
        if len(parts) < 2:
            raise ValueError(f"Invalid --on-deviance spec {raw!r}; expected SEVERITY:OP[:TARGET]")
        sev = parts[0].upper()
        if sev not in SEVERITY_ORDER or sev == "NOMINAL":
            raise ValueError(f"Invalid severity in --on-deviance: {sev!r}")
        op = parts[1].upper()
        target = parts[2] if len(parts) >= 3 else None
        rules.append(WatchdogRule(min_severity=sev, op=op, target=target))
    return rules
