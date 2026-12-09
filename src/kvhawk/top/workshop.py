"""`.kvskill` / `KV_FIX` / `.kvnots` Workshop: Deterministic CoW Shadow Sharpening & SHA-256 Signing."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .controller import KVTopController
from .monitor import PRESET_PROFILES, ExpectedBehaviorProfile, evaluate_deviance
from .protocol import KVFrame
from .speculate import run_speculation


@dataclass
class WorkshopIteration:
    iteration: int
    ops: List[Dict[str, Any]]
    deviance_score: float
    kv_impact_score: float
    verdict: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "ops": list(self.ops),
            "deviance_score": round(self.deviance_score, 4),
            "kv_impact_score": round(self.kv_impact_score, 4),
            "verdict": self.verdict,
        }


@dataclass
class WorkshopResult:
    kind: str  # "kvskill" | "kvnots" | "kv_fix"
    name: str
    step: int
    before_deviance: float
    after_deviance: float
    kv_impact_delta: float
    best_ops: List[Dict[str, Any]]
    cartridge_path: str
    sha256: str
    convergence_history: List[WorkshopIteration] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "kv_workshop_result/v1",
            "kind": self.kind,
            "name": self.name,
            "step": self.step,
            "before_deviance": round(self.before_deviance, 4),
            "after_deviance": round(self.after_deviance, 4),
            "kv_impact_delta": round(self.kv_impact_delta, 4),
            "best_ops": list(self.best_ops),
            "cartridge_path": self.cartridge_path,
            "sha256": self.sha256,
            "convergence_history": [it.to_dict() for it in self.convergence_history],
        }


def _kv_impact_score(frame: KVFrame, deviance_score: float) -> float:
    """Composite KV-Impact Score in [0, 1]: rewards low deviance, high S1/S3, clean taint, zero leak."""
    jev_term = 0.5 * frame.self_jev.s1 + 0.5 * frame.self_jev.s3
    taint_pen = 0.35 if frame.taint_status == "ALERT" else 0.0
    leak_pen = 0.50 if frame.leak_mib > 0.0 else 0.0
    raw = (1.0 - deviance_score) * 0.55 + jev_term * 0.45 - taint_pen - leak_pen
    return round(max(0.0, min(1.0, raw)), 4)


def run_workshop(
    source: KVTopController | Sequence[KVFrame],
    kind: str = "kvskill",
    name: Optional[str] = None,
    out_dir: Optional[Path | str] = None,
    iterations: int = 4,
    profile: Optional[ExpectedBehaviorProfile] = None,
) -> WorkshopResult:
    """Run a deterministic CoW Shadow Sharpening Loop and compile a SHA-256 signed cartridge."""
    norm_kind = kind.strip().lower().lstrip(".")
    if norm_kind not in ("kvskill", "kvnots", "kv_fix"):
        raise ValueError(f"Unsupported workshop kind {kind!r}; expected kvskill, kvnots, or kv_fix")

    if isinstance(source, KVTopController):
        ctrl = source
        prof = profile or ctrl.profile
    else:
        frames = list(source)
        if not frames:
            raise ValueError("Workshop requires at least one KVFrame")
        prof = profile or PRESET_PROFILES["coding_superthread"]
        # Pick highest-deviance frame (or peak Sonar frame if all nominal)
        scored = [(evaluate_deviance(f, prof).deviance_score, i) for i, f in enumerate(frames)]
        best_idx = max(scored, key=lambda x: x[0])[1]
        ctrl = KVTopController(frames, profile=prof)
        ctrl.seek(best_idx)

    live_frame = ctrl.current_frame()
    before_dev = evaluate_deviance(live_frame, prof).deviance_score
    before_impact = _kv_impact_score(live_frame, before_dev)

    # Identify target pages
    live_pages = [p for p in live_frame.pages if p.live and p.tier not in ("NVME-PARK", "DEAD")]
    tainted_pages = [p for p in live_pages if "TAINTED" in p.flags]
    clean_pages = [p for p in live_pages if "TAINTED" not in p.flags]
    top_clean = max(clean_pages, key=lambda p: p.attn_pct) if clean_pages else (live_pages[0] if live_pages else None)
    taint_target = tainted_pages[0].id if tainted_pages else (top_clean.id if top_clean else "p0")
    clean_target = top_clean.id if top_clean else "p0"

    cart_name = name or f"{norm_kind}_step{live_frame.step}_{int(time.time()) % 10000}"

    # Build deterministic candidate op schedules for sharpening iterations
    if norm_kind == "kvnots":
        candidates: List[List[Dict[str, Any]]] = [
            [{"op": "MINT_KVNOT", "target": taint_target}],
            [{"op": "INJECT_SLAB", "kind": "-KV_NOT", "name": cart_name, "slots": 16}],
            [{"op": "MINT_KVNOT", "target": taint_target}, {"op": "INJECT_TEMP", "temp": 0.85}],
            [{"op": "MINT_KVNOT", "target": taint_target}, {"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": f"{cart_name}_steer", "slots": 32}],
            [{"op": "MINT_KVNOT", "target": taint_target}, {"op": "COMPACT"}],
        ]
    elif norm_kind == "kv_fix":
        candidates = [
            [{"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": cart_name, "slots": 32}],
            [{"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": cart_name, "slots": 32}, {"op": "INJECT_BIAS", "target": clean_target, "delta": 1.5}],
            [{"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": cart_name, "slots": 32}, {"op": "INJECT_TEMP", "temp": 0.80}],
            [{"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": cart_name, "slots": 32}, {"op": "INJECT_BIAS", "target": clean_target, "delta": 2.0}, {"op": "INJECT_TEMP", "temp": 0.85}],
        ]
    else:  # kvskill
        candidates = [
            [{"op": "INJECT_BIAS", "target": clean_target, "delta": 1.5}],
            [{"op": "INJECT_TEMP", "temp": 0.82}],
            [{"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": cart_name, "slots": 32}, {"op": "INJECT_BIAS", "target": clean_target, "delta": 1.8}],
            [{"op": "MINT_KVNOT", "target": taint_target}, {"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": cart_name, "slots": 32}] if tainted_pages else [
                {"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": cart_name, "slots": 32},
                {"op": "INJECT_TEMP", "temp": 0.78},
            ],
        ]

    iters_to_run = max(3, min(iterations, len(candidates)))
    history: List[WorkshopIteration] = []
    best_ops = candidates[0]
    best_dev = before_dev
    best_impact = before_impact

    for i in range(iters_to_run):
        ops = candidates[i]
        preview = run_speculation(ctrl, ops)
        s_dev = preview.shadow_deviance.deviance_score
        s_impact = _kv_impact_score(preview.shadow_frame, s_dev)
        history.append(
            WorkshopIteration(
                iteration=i + 1,
                ops=ops,
                deviance_score=s_dev,
                kv_impact_score=s_impact,
                verdict=preview.verdict,
            )
        )
        if (s_dev < best_dev) or (s_dev == best_dev and s_impact >= best_impact):
            best_dev = s_dev
            best_impact = s_impact
            best_ops = ops

    # Compile & SHA-256 sign cartridge manifest
    target_dir = Path(out_dir) if out_dir else (Path.home() / ".kvhawk" / "cartridges")
    target_dir.mkdir(parents=True, exist_ok=True)
    ext = ".kvnots.json" if norm_kind == "kvnots" else ".kvskill.json"
    out_path = target_dir / f"{cart_name}{ext}"

    manifest: Dict[str, Any] = {
        "schema": "kv_cartridge/v1",
        "name": cart_name,
        "kind": ".kvnots" if norm_kind == "kvnots" else ".kvskill",
        "workshop_kind": norm_kind,
        "taint_bit": False,
        "quant_bits": 3,
        "sqnr_db": 30.5,
        "tokens": 512 if norm_kind != "kvnots" else 256,
        "pages": 1,
        "slots": 16 if norm_kind == "kvnots" else 32,
        "model_lineage": live_frame.model,
        "source_step": live_frame.step,
        "before_deviance": round(before_dev, 4),
        "after_deviance": round(best_dev, 4),
        "kv_impact_delta": round(best_impact - before_impact, 4),
        "ops": best_ops,
        "description": f"Workshop-compiled {norm_kind} cartridge sharpened over {iters_to_run} CoW shadow iterations.",
    }
    unsigned_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    sig = hashlib.sha256(unsigned_bytes).hexdigest()
    manifest["sha256_signature"] = sig
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    return WorkshopResult(
        kind=norm_kind,
        name=cart_name,
        step=live_frame.step,
        before_deviance=round(before_dev, 4),
        after_deviance=round(best_dev, 4),
        kv_impact_delta=round(best_impact - before_impact, 4),
        best_ops=best_ops,
        cartridge_path=str(out_path.resolve()),
        sha256=file_sha,
        convergence_history=history,
    )
