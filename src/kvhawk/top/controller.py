"""Stateful KVTopController for Live/Demo/Replay, Latent Injection, CoW Speculation, Watchdog Reflex, and Agent Launcher."""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .attach import format_savings_ticker, read_dogfood_ticker_stats
from .breakpoints import (
    BreakpointHit,
    LatentBreakpoint,
    evaluate_breakpoints,
    parse_breakpoint,
)
from .demos import generate_demo1_trace, generate_demo2_trace, generate_demo3_trace
from .monitor import (
    PRESET_PROFILES,
    DevianceReport,
    ExpectedBehaviorProfile,
    WatchdogRule,
    evaluate_deviance,
)
from .protocol import (
    DerefInfo,
    KVFrame,
    KVPage,
    StraceEvent,
    Zone1Chip,
    load_trace_jsonl,
    save_trace_jsonl,
)
from .speculate import SpeculativePreview, run_speculation

SPEED_STEPS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
SORT_KEYS: Tuple[str, ...] = ("attn", "id", "tokens", "bisect")


class KVTopController:
    """Master control state machine for kvhawk-top (shared by TUI, HTTP SSE server, MCP, and Python API)."""

    def __init__(
        self,
        frames: List[KVFrame],
        mode: str = "utility",
        source_mode: str = "DEMO",
        speed: float = 1.0,
        override_log_path: Optional[Path | str] = None,
        record_path: Optional[Path | str] = None,
        profile: Optional[ExpectedBehaviorProfile] = None,
        watchdog_rules: Optional[List[WatchdogRule]] = None,
        breakpoints: Optional[List[LatentBreakpoint]] = None,
        fleet: Optional[List[str]] = None,
        fixture_dir: Optional[Path | str] = None,
        db_path: Optional[Path | str] = None,
        cartridge_dirs: Optional[List[Path | str]] = None,
        server_url: Optional[str] = None,
        agent_cmd: Optional[str] = None,
        attach_session: Any = None,
        card_dir: Optional[Path | str] = None,
    ) -> None:
        if not frames:
            raise ValueError("KVTopController requires at least one KVFrame")
        self.frames: List[KVFrame] = [copy.deepcopy(f) for f in frames]
        self.cursor: int = 0
        self.mode: str = "max" if mode == "max" else "utility"
        self.source_mode: str = source_mode.upper()  # LIVE | REPLAY | DEMO
        self.frozen: bool = False
        self.speed: float = speed if speed in SPEED_STEPS else 1.0
        self.selected_page_idx: int = 0
        self.sort_key: str = "attn"
        self.client_filter: str = "all"
        self.override_log_path: Optional[Path] = Path(override_log_path) if override_log_path else None
        self.record_path: Optional[Path] = Path(record_path) if record_path else None
        self.profile: ExpectedBehaviorProfile = profile or PRESET_PROFILES["coding_superthread"]
        self.watchdog_rules: List[WatchdogRule] = list(watchdog_rules or [])
        self.breakpoints: List[LatentBreakpoint] = list(breakpoints or [])
        self.fleet: List[str] = [n.strip() for n in (fleet or []) if n.strip()]
        self.fixture_dir: Path = Path(fixture_dir) if fixture_dir else Path("/tmp/kvhawk_fixtures")
        self.db_path: Optional[Path] = Path(db_path) if db_path else None
        self.cartridge_dirs: Optional[List[Path]] = [Path(d) for d in cartridge_dirs] if cartridge_dirs else None
        self.server_url: Optional[str] = server_url
        self.agent_cmd: Optional[str] = agent_cmd
        self.attach_session: Any = attach_session
        self.card_dir: Optional[Path] = Path(card_dir) if card_dir else None
        self.override_history: List[Dict[str, Any]] = []
        self.watchdog_history: List[Dict[str, Any]] = []
        self.breakpoint_hits: List[BreakpointHit] = []
        self.active_breakpoint_hit: Optional[BreakpointHit] = None
        self._bp_cycle_idx: int = 0
        self.active_overlay: Optional[str] = None  # None | "demo_menu" | "cheatsheet" | "cartridges" | "workshop" | "trends" | "frame_delta"
        self.demo_menu_idx: int = 0
        self.cartridge_menu_idx: int = 0
        self.last_workshop_result: Optional[Dict[str, Any]] = None
        self.status_banner: str = ""
        self.active_speculation: Optional[SpeculativePreview] = None
        self._spec_cycle_idx: int = 0
        self._prev_frame: Optional[KVFrame] = None
        self._active_frame: KVFrame = copy.deepcopy(self.frames[0])
        self.g1_history: List[float] = [self._active_frame.g1_pct]
        self.sonar_history: List[List[float]] = [list(self._active_frame.sonar_layers)]
        self._recorded_steps: set[int] = set()
        self._watchdog_fired_steps: set[Tuple[int, str]] = set()
        self._bp_fired_steps: set[Tuple[int, str]] = set()
        self._maybe_record(self._active_frame)
        self._run_watchdog_if_needed()
        self._check_breakpoints()

    def _maybe_record(self, frame: KVFrame) -> None:
        if self.record_path is None:
            return
        if frame.step in self._recorded_steps:
            return
        self._recorded_steps.add(frame.step)
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        with self.record_path.open("a", encoding="utf-8") as fh:
            fh.write(frame.to_json(compact=True) + "\n")

    def _sync_active_from_cursor(self) -> None:
        self.active_speculation = None
        self._prev_frame = copy.deepcopy(self.frames[self.cursor - 1]) if self.cursor > 0 else None
        self._active_frame = copy.deepcopy(self.frames[self.cursor])
        self._active_frame.frozen = self.frozen or self._active_frame.frozen
        self.g1_history.append(self._active_frame.g1_pct)
        if len(self.g1_history) > 120:
            self.g1_history = self.g1_history[-120:]
        self.sonar_history.append(list(self._active_frame.sonar_layers))
        if len(self.sonar_history) > 64:
            self.sonar_history = self.sonar_history[-64:]
        self._clamp_selection()
        self._maybe_record(self._active_frame)
        self._run_watchdog_if_needed()
        self._check_breakpoints()

    def _clamp_selection(self) -> None:
        pages = self.sorted_pages()
        if not pages:
            self.selected_page_idx = 0
        else:
            self.selected_page_idx = max(0, min(self.selected_page_idx, len(pages) - 1))

    def current_frame(self) -> KVFrame:
        return self._active_frame

    def current_deviance(self) -> DevianceReport:
        return evaluate_deviance(self._active_frame, self.profile)

    def _run_watchdog_if_needed(self) -> List[Dict[str, Any]]:
        if not self.watchdog_rules:
            return []
        report = self.current_deviance()
        fired: List[Dict[str, Any]] = []
        for rule in self.watchdog_rules:
            key = (self._active_frame.step, f"{rule.min_severity}:{rule.op}")
            if key in self._watchdog_fired_steps:
                continue
            if rule.matches(report.severity):
                self._watchdog_fired_steps.add(key)
                target = rule.target
                if target is None:
                    # Pick offending tainted page if present
                    tainted = [p for p in self._active_frame.pages if p.live and "TAINTED" in p.flags]
                    if tainted:
                        target = tainted[0].id
                cmd: Dict[str, Any] = {"op": rule.op}
                if target is not None:
                    cmd["target"] = target
                res = self.apply_command(cmd, _from_watchdog=True)
                detail = f"WATCHDOG {report.severity} -> {rule.op}({target or 'auto'})"
                self._append_strace("WATCHDOG_REFLEX", target or "sys", detail, "WARN")
                self._log_override("WATCHDOG_REFLEX", target or "sys", detail)
                entry = {"step": self._active_frame.step, "severity": report.severity, "rule": key[1], "result": res}
                self.watchdog_history.append(entry)
                fired.append(entry)
                self.status_banner = detail
        return fired

    def push_live_frame(self, frame: KVFrame) -> None:
        """Append a newly streamed live frame (used in LIVE / --connect / --popthehood / --attach mode)."""
        self.frames.append(copy.deepcopy(frame))
        if not self.frozen:
            self.cursor = len(self.frames) - 1
            self._sync_active_from_cursor()

    def poll_attach(self) -> List[KVFrame]:
        """Poll attached `dogfood.jsonl` / daemon session for newly arrived frames."""
        if self.attach_session is None:
            return []
        new_frames = self.attach_session.poll_new_frames()
        for fr in new_frames:
            self.push_live_frame(fr)
        return new_frames

    def get_header_ticker_stats(self) -> Dict[str, Any]:
        """Return live savings, tainted count, and skew status for the 1-line header ticker."""
        f = self._active_frame
        if self.attach_session is not None:
            return self.attach_session.ticker_stats(f, client_filter=self.client_filter)

        tainted_n = sum(1 for p in f.pages if p.live and "TAINTED" in p.flags)
        if f.taint_status == "ALERT" and tainted_n == 0:
            tainted_n = 1
        skew = (f.skew_status or "OK").upper()

        if f.tokens_saved > 0 or f.usd_saved_sonnet > 0.0:
            tok_saved = int(f.tokens_saved)
            usd_saved = float(f.usd_saved_sonnet)
        else:
            df = read_dogfood_ticker_stats()
            if df["exists"]:
                tok_saved = int(df["calibrated_tokens_saved"])
                usd_saved = float(df["usd_saved_sonnet"])
                if df["skew_status"] != "OK" and skew == "OK":
                    skew = str(df["skew_status"])
            else:
                tok_saved = 0
                usd_saved = 0.0

        return {
            "tokens_saved": tok_saved,
            "usd_saved_sonnet": usd_saved,
            "tainted_count": tainted_n,
            "skew_status": skew,
            "line": format_savings_ticker(tok_saved, usd_saved, tainted_n, skew),
        }

    def compute_frame_delta(self) -> Dict[str, Any]:
        """Compute `t-1 -> t` structural & latent delta for the `D` Frame Delta overlay."""
        curr = self._active_frame
        prev = self._prev_frame
        if prev is None:
            return {
                "has_prev": False,
                "prev_step": None,
                "curr_step": curr.step,
                "mounted_pages": [],
                "evicted_pages": [],
                "attn_spikes": [],
                "taint_flips": [],
                "self_jev_delta": {
                    "prev_s1": curr.self_jev.s1,
                    "prev_s2": curr.self_jev.s2,
                    "prev_s3": curr.self_jev.s3,
                    "curr_s1": curr.self_jev.s1,
                    "curr_s2": curr.self_jev.s2,
                    "curr_s3": curr.self_jev.s3,
                    "ds1": 0.0,
                    "ds2": 0.0,
                    "ds3": 0.0,
                    "prev_decision": curr.self_jev.decision,
                    "curr_decision": curr.self_jev.decision,
                },
                "tier_change": None,
                "g1_delta": 0.0,
                "strace_new": [],
            }

        prev_by_id = {p.id: p for p in prev.pages}
        curr_by_id = {p.id: p for p in curr.pages}

        def _is_active(p: KVPage) -> bool:
            return bool(p.live and p.tier not in ("DEAD", "NVME-PARK"))

        mounted_pages: List[Dict[str, Any]] = []
        evicted_pages: List[Dict[str, Any]] = []
        attn_spikes: List[Dict[str, Any]] = []
        taint_flips: List[Dict[str, Any]] = []

        all_ids = list(dict.fromkeys([*(p.id for p in prev.pages), *(p.id for p in curr.pages)]))
        for pid in all_ids:
            pp = prev_by_id.get(pid)
            cp = curr_by_id.get(pid)
            was_live = _is_active(pp) if pp is not None else False
            now_live = _is_active(cp) if cp is not None else False

            if not was_live and now_live and cp is not None:
                mounted_pages.append({"id": pid, "slab": cp.slab, "attn_pct": round(cp.attn_pct, 1), "tokens": cp.tokens})
            elif was_live and not now_live and pp is not None:
                evicted_pages.append({"id": pid, "slab": pp.slab, "prev_attn_pct": round(pp.attn_pct, 1), "tier": cp.tier if cp else "REMOVED"})

            pa = pp.attn_pct if pp is not None else 0.0
            ca = cp.attn_pct if cp is not None else 0.0
            da = round(ca - pa, 1)
            if abs(da) >= 0.5:
                attn_spikes.append({
                    "id": pid,
                    "slab": (cp or pp).slab,  # type: ignore[union-attr]
                    "prev_attn": round(pa, 1),
                    "curr_attn": round(ca, 1),
                    "delta_attn": da,
                })

            pt = 1 if (pp is not None and "TAINTED" in pp.flags) else 0
            ct = 1 if (cp is not None and "TAINTED" in cp.flags) else 0
            if pt != ct:
                taint_flips.append({
                    "id": pid,
                    "slab": (cp or pp).slab,  # type: ignore[union-attr]
                    "transition": f"{pt}->{ct}",
                    "prev": pt,
                    "curr": ct,
                })

        if not taint_flips and prev.taint_status != curr.taint_status:
            p_bit = 1 if prev.taint_status == "ALERT" else 0
            c_bit = 1 if curr.taint_status == "ALERT" else 0
            taint_flips.append({
                "id": "sys",
                "slab": f"{prev.taint_status}->{curr.taint_status}",
                "transition": f"{p_bit}->{c_bit}",
                "prev": p_bit,
                "curr": c_bit,
            })

        attn_spikes.sort(key=lambda item: abs(item["delta_attn"]), reverse=True)

        prev_strace_keys = {(e.ts_us, e.op, e.target, e.detail) for e in prev.strace}
        strace_new = [e for e in curr.strace if (e.ts_us, e.op, e.target, e.detail) not in prev_strace_keys]

        return {
            "has_prev": True,
            "prev_step": prev.step,
            "curr_step": curr.step,
            "mounted_pages": mounted_pages,
            "evicted_pages": evicted_pages,
            "attn_spikes": attn_spikes,
            "taint_flips": taint_flips,
            "self_jev_delta": {
                "prev_s1": prev.self_jev.s1,
                "prev_s2": prev.self_jev.s2,
                "prev_s3": prev.self_jev.s3,
                "curr_s1": curr.self_jev.s1,
                "curr_s2": curr.self_jev.s2,
                "curr_s3": curr.self_jev.s3,
                "ds1": round(curr.self_jev.s1 - prev.self_jev.s1, 2),
                "ds2": round(curr.self_jev.s2 - prev.self_jev.s2, 2),
                "ds3": round(curr.self_jev.s3 - prev.self_jev.s3, 2),
                "prev_decision": prev.self_jev.decision,
                "curr_decision": curr.self_jev.decision,
            },
            "tier_change": f"{prev.tier} -> {curr.tier}" if prev.tier != curr.tier else None,
            "g1_delta": round(curr.g1_pct - prev.g1_pct, 1),
            "strace_new": strace_new,
        }

    def export_snapshot_card(self, out_path: Optional[Path | str] = None) -> Dict[str, Any]:
        """Export a self-contained dark-mode HTML/SVG share card (`E` hotkey / `--export-card`)."""
        from .snapshot_card import export_snapshot_card as _export_card

        res = _export_card(self, out_path=out_path, card_dir=self.card_dir)
        self.status_banner = f"Exported card -> {res['path']}"
        return res

    @staticmethod
    def _extract_frame_sources(frame: KVFrame) -> List[str]:
        found: List[str] = []
        if frame.model.startswith("attach:"):
            raw = frame.model[len("attach:") :].split("/", 1)[0].strip().lower()
            if raw and not raw.startswith("idle") and raw != "mcp-live":
                found.append(raw)
        for p in frame.pages:
            if "@" in p.line_range:
                src = p.line_range.rsplit("@", 1)[-1].strip().lower()
                if src and src not in found:
                    found.append(src)
            elif p.slab.endswith(".svc"):
                src = p.slab[:-4].strip().lower()
                if src and src not in found:
                    found.append(src)
        for ev in frame.strace:
            if ":" in ev.detail:
                head = ev.detail.split(":", 1)[0].strip().lower()
                if head and " " not in head and len(head) <= 24 and head not in found:
                    found.append(head)
        return found

    def detected_clients(self) -> List[str]:
        """Return ordered client/source filter choices starting with `'all'`."""
        out: List[str] = ["all"]
        if self.attach_session is not None and hasattr(self.attach_session, "detected_sources"):
            for s in self.attach_session.detected_sources():
                sl = str(s).strip().lower()
                if sl and sl not in out:
                    out.append(sl)
        for fr in self.frames:
            for s in self._extract_frame_sources(fr):
                if s not in out:
                    out.append(s)
        return out

    @staticmethod
    def _page_matches_client(page: KVPage, client: str) -> bool:
        c = client.strip().lower()
        if not c or c == "all":
            return True
        if page.line_range.lower().endswith(f"@{c}"):
            return True
        if page.snippet.lower().startswith(f"{c}:"):
            return True
        if page.slab.lower() == f"{c}.svc":
            return True
        if page.file_path.lower().startswith(f"{c}/"):
            return True
        return False

    def cycle_client_filter(self) -> str:
        """Cycle the live multi-agent client filter (`all` -> detected clients -> `all`)."""
        clients = self.detected_clients()
        if len(clients) <= 1:
            self.client_filter = "all"
        else:
            cur = self.client_filter if self.client_filter in clients else "all"
            idx = (clients.index(cur) + 1) % len(clients)
            self.client_filter = clients[idx]
        self._clamp_selection()
        self.status_banner = f"Client filter: {self.client_filter}"
        return self.client_filter

    def sorted_pages(self) -> List[KVPage]:
        pages = list(self._active_frame.pages)
        if self.client_filter != "all":
            pages = [p for p in pages if self._page_matches_client(p, self.client_filter)]
        if self.sort_key == "attn":
            pages.sort(key=lambda p: (p.live, p.attn_pct), reverse=True)
        elif self.sort_key == "tokens":
            pages.sort(key=lambda p: (p.live, p.tokens), reverse=True)
        elif self.sort_key == "bisect":
            pages.sort(key=lambda p: (p.live, abs(p.bisect_delta)), reverse=True)
        else:
            pages.sort(key=lambda p: p.id)
        return pages

    def selected_page(self) -> Optional[KVPage]:
        pages = self.sorted_pages()
        if not pages:
            return None
        self._clamp_selection()
        return pages[self.selected_page_idx]

    def selected_deref(self) -> DerefInfo:
        page = self.selected_page()
        frame = self._active_frame
        if page is None:
            return frame.deref
        if page.id == frame.deref.page_id and frame.deref.snippet:
            return frame.deref
        return DerefInfo(
            page_id=page.id,
            file_path=page.file_path or frame.deref.file_path,
            line_range=page.line_range or frame.deref.line_range,
            sha256=page.sha256 or frame.deref.sha256,
            snippet=page.snippet or frame.deref.snippet or f"# Page {page.id} ({page.slab})",
            highlight_tokens=page.highlight_tokens or frame.deref.highlight_tokens,
            sonar_snr=page.sonar_snr,
            logit_lens=page.logit_lens or frame.deref.logit_lens,
        )

    def _find_page(self, target: Optional[str]) -> Optional[KVPage]:
        if target:
            for p in self._active_frame.pages:
                if p.id == target or p.slab == target:
                    return p
        return self.selected_page()

    def _renormalize_live_attention(self) -> None:
        live = [p for p in self._active_frame.pages if p.live and p.tier not in ("NVME-PARK", "DEAD")]
        total = sum(max(0.0, p.attn_pct) for p in live)
        if total > 0.0:
            for p in live:
                p.attn_pct = round((max(0.0, p.attn_pct) / total) * 100.0, 2)

    def _log_override(self, op: str, target: str, detail: str) -> Dict[str, Any]:
        frame = self._active_frame
        record = {
            "ts": round(time.time(), 3),
            "step": frame.step,
            "kv_state": {
                "tier": frame.tier,
                "g1_pct": frame.g1_pct,
                "live_pages": frame.live_page_count(),
                "taint_status": frame.taint_status,
                "frozen": frame.frozen,
            },
            "user_action": {
                "op": op,
                "target": target,
                "detail": detail,
            },
        }
        self.override_history.append(record)
        if self.override_log_path is not None:
            self.override_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.override_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        return record

    def _append_strace(self, op: str, target: str, detail: str, status: str = "OK") -> None:
        ts_us = int(self._active_frame.timestamp_ms * 1000) + 50
        self._active_frame.strace.append(StraceEvent(ts_us, op, target, detail, status))
        if len(self._active_frame.strace) > 12:
            self._active_frame.strace = self._active_frame.strace[-12:]

    # ---- Navigation & Playback ----

    def step_forward(self, loop: bool = False) -> bool:
        if self.cursor + 1 < len(self.frames):
            self.cursor += 1
            self._sync_active_from_cursor()
            return True
        if loop and len(self.frames) > 1:
            self.cursor = 0
            self._sync_active_from_cursor()
            return True
        return False

    def step_back(self) -> bool:
        if self.cursor > 0:
            self.cursor -= 1
            self._sync_active_from_cursor()
            return True
        return False

    def seek(self, index: int) -> int:
        clamped = max(0, min(index, len(self.frames) - 1))
        self.cursor = clamped
        self._sync_active_from_cursor()
        return self.cursor

    def restart(self) -> None:
        self.cursor = 0
        self.g1_history.clear()
        self.sonar_history.clear()
        self._watchdog_fired_steps.clear()
        self._bp_fired_steps.clear()
        self.active_breakpoint_hit = None
        self._sync_active_from_cursor()

    def set_speed(self, delta: int = 0, value: Optional[float] = None) -> float:
        if value is not None:
            closest = min(SPEED_STEPS, key=lambda s: abs(s - value))
            self.speed = closest
            return self.speed
        idx = SPEED_STEPS.index(self.speed)
        idx = max(0, min(len(SPEED_STEPS) - 1, idx + delta))
        self.speed = SPEED_STEPS[idx]
        return self.speed

    def toggle_mode(self) -> str:
        self.mode = "max" if self.mode == "utility" else "utility"
        self.status_banner = f"Switched to {self.mode.upper()} mode"
        return self.mode

    def toggle_freeze(self) -> bool:
        self.frozen = not self.frozen
        self._active_frame.frozen = self.frozen
        op = "FREEZE" if self.frozen else "THAW"
        self._append_strace(op, "tui", f"Operator toggled {op}", "WARN" if self.frozen else "OK")
        self._log_override(op, "tui", f"frozen={self.frozen}")
        self.status_banner = f"{op} active"
        return self.frozen

    def select_next_page(self) -> Optional[KVPage]:
        pages = self.sorted_pages()
        if not pages:
            return None
        self.selected_page_idx = (self.selected_page_idx + 1) % len(pages)
        return self.selected_page()

    def select_prev_page(self) -> Optional[KVPage]:
        pages = self.sorted_pages()
        if not pages:
            return None
        self.selected_page_idx = (self.selected_page_idx - 1) % len(pages)
        return self.selected_page()

    def cycle_sort(self) -> str:
        idx = (SORT_KEYS.index(self.sort_key) + 1) % len(SORT_KEYS)
        self.sort_key = SORT_KEYS[idx]
        self.status_banner = f"Sort: {self.sort_key}"
        return self.sort_key

    # ---- Conditional Latent Breakpoints (v0.3) ----

    def _check_breakpoints(self) -> List[BreakpointHit]:
        if not self.breakpoints:
            self.active_breakpoint_hit = None
            return []
        dev = self.current_deviance()
        hits = evaluate_breakpoints(self.breakpoints, self._active_frame, dev)
        new_hits: List[BreakpointHit] = []
        for hit in hits:
            key = (hit.step, hit.expr)
            if key in self._bp_fired_steps:
                continue
            self._bp_fired_steps.add(key)
            self.breakpoint_hits.append(hit)
            new_hits.append(hit)
        if new_hits:
            first = new_hits[0]
            self.active_breakpoint_hit = first
            self.frozen = True
            self._active_frame.frozen = True
            detail = f"BREAKPOINT TRIPPED: {first.expr} (actual={first.actual_value:.3f})"
            self._append_strace("BREAKPOINT_HIT", f"#{first.step}", detail, "BLOCK")
            self._log_override("BREAKPOINT_HIT", first.expr, detail)
            self.status_banner = detail
        elif not hits:
            self.active_breakpoint_hit = None
        return new_hits

    def add_breakpoint(self, expr: str) -> Dict[str, Any]:
        bp = parse_breakpoint(expr)
        if not any(b.expr == bp.expr for b in self.breakpoints):
            self.breakpoints.append(bp)
        hits = self._check_breakpoints()
        self.status_banner = f"Breakpoint armed: {bp.expr}"
        return {"ok": True, "breakpoint": bp.to_dict(), "tripped_now": [h.to_dict() for h in hits]}

    def remove_breakpoint(self, expr: str) -> Dict[str, Any]:
        before = len(self.breakpoints)
        self.breakpoints = [b for b in self.breakpoints if b.expr != expr.strip()]
        removed = len(self.breakpoints) < before
        if self.active_breakpoint_hit and self.active_breakpoint_hit.expr == expr.strip():
            self.active_breakpoint_hit = None
        return {"ok": True, "removed": removed, "count": len(self.breakpoints)}

    def list_breakpoints(self) -> List[Dict[str, Any]]:
        return [b.to_dict() for b in self.breakpoints]

    def cycle_quick_breakpoint(self) -> Dict[str, Any]:
        """Arm a quick conditional breakpoint on the selected page or global invariant (`B` hotkey)."""
        page = self.selected_page()
        slab = page.slab if page else "mod_crypto.py"
        presets = [
            "taint_attn > 0.15",
            f'page("{slab}").attn > 0.01',
            "g1_pct > 70",
            "deviance_score > 0.5",
        ]
        expr = presets[self._bp_cycle_idx % len(presets)]
        self._bp_cycle_idx += 1
        return self.add_breakpoint(expr)

    # ---- 1-Key Export to Regression Fixture (`x` hotkey) ----

    def export_fixture(
        self,
        fixture_dir: Optional[Path | str] = None,
        window: int = 3,
    ) -> Dict[str, Any]:
        """Snapshot [t-window .. t+window] + paired *_expected.json for pytest / GOLDEN_EVAL."""
        out_dir = Path(fixture_dir) if fixture_dir else self.fixture_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        step = self._active_frame.step
        lo = max(0, self.cursor - window)
        hi = min(len(self.frames), self.cursor + window + 1)
        window_frames = list(self.frames[lo:hi])
        # Replace center frame with live mutated frame
        center_offset = self.cursor - lo
        if 0 <= center_offset < len(window_frames):
            window_frames[center_offset] = copy.deepcopy(self._active_frame)

        trace_path = out_dir / f"fixture_step{step}.jsonl"
        expected_path = out_dir / f"fixture_step{step}_expected.json"
        save_trace_jsonl(trace_path, window_frames, compact=True)

        dev = self.current_deviance()
        expected = {
            "schema": "kv_regression_fixture/v1",
            "step": step,
            "window": [lo, hi - 1],
            "trace_file": str(trace_path),
            "profile": self.profile.name,
            "deviance_report": dev.to_dict(),
            "active_breakpoints": self.list_breakpoints(),
            "breakpoint_hits": [h.to_dict() for h in self.breakpoint_hits[-4:]],
            "invariants": {
                "zero_leak_ok": self._active_frame.leak_mib == 0.0,
                "page_limit_ok": self._active_frame.live_page_count() <= 8,
                "taint_status": self._active_frame.taint_status,
                "expected_severity": dev.severity,
            },
        }
        expected_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        self.status_banner = f"Exported regression fixture -> {trace_path}"
        return {
            "ok": True,
            "step": step,
            "frame_count": len(window_frames),
            "trace_path": str(trace_path),
            "expected_path": str(expected_path),
        }

    # ---- Interactive Demo Player Menu & Cheatsheet Overlays (`d`, `F1`/`?`) ----

    def toggle_overlay(self, name: str) -> Optional[str]:
        if self.active_overlay == name:
            self.active_overlay = None
        else:
            self.active_overlay = name
        return self.active_overlay

    def demo_menu_items(self) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = [
            {"id": "demo1", "label": "Demo 1: Superthread + HeadMem Sonar (19,416x) + Surgical Pop-Out", "kind": "demo"},
            {"id": "demo2", "label": "Demo 2: Async Whisker 1/2/3 + Taint Firewall + .kvnots + +KV_FIX", "kind": "demo"},
            {"id": "demo3", "label": "Demo 3: KV_GREP (<1.5ms, 20,764x Sonar) + KV_WAIT/CoW + Zone-1 IRQ_ACK", "kind": "demo"},
        ]
        repo_root = Path(__file__).resolve().parents[3]
        search_dirs = [
            repo_root / "examples" / "kvhawk_top",
            Path.cwd() / "examples" / "kvhawk_top",
            Path.cwd() / "examples",
        ]
        seen: set[str] = set()
        for d in search_dirs:
            if d.exists() and d.is_dir():
                for p in sorted(d.glob("*.jsonl")):
                    rp = str(p.resolve())
                    if rp not in seen:
                        seen.add(rp)
                        items.append({"id": rp, "label": f"Replay: {p.name}", "kind": "jsonl"})
        return items

    def load_demo_menu_selection(self, idx: Optional[int] = None) -> Dict[str, Any]:
        items = self.demo_menu_items()
        if not items:
            return {"ok": False, "error": "No demos available"}
        chosen_idx = (self.demo_menu_idx if idx is None else idx) % len(items)
        item = items[chosen_idx]
        if item["id"] == "demo1":
            new_frames = generate_demo1_trace()
            self.source_mode = "DEMO"
        elif item["id"] == "demo2":
            new_frames = generate_demo2_trace()
            self.source_mode = "DEMO"
        elif item["id"] == "demo3":
            new_frames = generate_demo3_trace()
            self.source_mode = "DEMO"
        else:
            new_frames = load_trace_jsonl(item["id"])
            self.source_mode = "REPLAY"
        self.frames = [copy.deepcopy(f) for f in new_frames]
        self.active_overlay = None
        self.frozen = False
        self.restart()
        self.status_banner = f"Loaded {item['label']}"
        return {"ok": True, "loaded": item["id"], "frame_count": len(self.frames)}

    # ---- v0.4 IDE Pillars: Cartridge Explorer (`L`), Live Workshop (`S`), RSI Trends (`T`) ----

    def list_cartridges(self) -> List[Dict[str, Any]]:
        from .cartridges import scan_cartridges

        return [c.to_dict() for c in scan_cartridges(self.cartridge_dirs)]

    def mount_selected_cartridge(self, idx: Optional[int] = None) -> Dict[str, Any]:
        from .cartridges import inspect_cartridge, scan_cartridges

        carts = scan_cartridges(self.cartridge_dirs)
        if not carts:
            return {"ok": False, "error": "No cartridges found"}
        chosen = carts[(self.cartridge_menu_idx if idx is None else idx) % len(carts)]
        meta = inspect_cartridge(chosen.path)
        if meta.kind == ".kvnots":
            res = self.apply_command({"op": "INJECT_SLAB", "kind": "-KV_NOT", "name": meta.name, "slots": meta.slots})
        elif meta.kind == ".kvskill":
            res = self.apply_command({"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": meta.name, "slots": meta.slots})
        else:
            res = self.apply_command({"op": "INJECT_SLAB", "kind": meta.kind, "name": meta.name, "slots": meta.slots})
        self.active_overlay = None
        self.status_banner = f"Hot-mounted cartridge {meta.name} ({meta.kind})"
        return {"ok": True, "cartridge": meta.to_dict(), "inject_result": res}

    def run_live_workshop(self, kind: Optional[str] = None, out_dir: Optional[Path | str] = None) -> Dict[str, Any]:
        from .workshop import run_workshop

        has_taint = any(p.live and "TAINTED" in p.flags for p in self._active_frame.pages)
        chosen_kind = kind or ("kvnots" if has_taint else "kvskill")
        res = run_workshop(self, kind=chosen_kind, out_dir=out_dir)
        self.last_workshop_result = res.to_dict()
        self.active_overlay = "workshop"
        self.status_banner = (
            f"Workshop [{res.kind}] dev {res.before_deviance:.2f}->{res.after_deviance:.2f} "
            f"(Δimpact={res.kv_impact_delta:+.3f})"
        )
        return self.last_workshop_result

    def get_trends(self, seed_demos_if_empty: bool = True) -> Dict[str, Any]:
        from .telemetry_store import DEFAULT_DB_PATH, TelemetryStore

        store = TelemetryStore(self.db_path or DEFAULT_DB_PATH)
        try:
            if seed_demos_if_empty and store.episode_count() == 0:
                store.ingest_trace(generate_demo1_trace(), source="DEMO", checkpoint_tag="ckpt-demo1")
                store.ingest_trace(generate_demo2_trace(), source="DEMO", checkpoint_tag="ckpt-demo2")
                store.ingest_trace(generate_demo3_trace(), source="DEMO", checkpoint_tag="ckpt-demo3")
            return store.trend_summary()
        finally:
            store.close()

    # ---- Multi-Node Fleet Ladder Ribbon (`--fleet`) ----

    def fleet_ribbon_nodes(self) -> List[Dict[str, str]]:
        """Return ordered Fleet Ladder Ribbon nodes (from `--fleet` or live KVUP hop telemetry)."""
        f = self._active_frame
        has_kvup = any("KVUP" in ev.op or "r2:" in br.label for ev in f.strace for br in f.cow_branches)
        nodes = self.fleet
        if not nodes and not has_kvup:
            return []
        if not nodes:
            nodes = ["s25u", "osprey", "r3"]

        out: List[Dict[str, str]] = []
        for idx, raw_name in enumerate(nodes):
            up = raw_name.upper()
            if idx == 0:
                out.append({"name": up, "role": "R1", "state": f"REFLEX 13.2%", "link": "KVUP(48KiB)" if has_kvup else "SYNC"})
            elif idx == 1:
                out.append({"name": up, "role": "R2", "state": f"{f.tier} {f.g1_pct:.1f}%", "link": "NO-CLOUD"})
            else:
                out.append({"name": up, "role": f"R{idx+1}", "state": "NO-CLOUD" if up == "R3" else "STANDBY", "link": ""})
        return out

    # ---- CoW Speculative State Lookup ----

    def speculate(self, ops: List[Dict[str, Any]]) -> SpeculativePreview:
        """Fork CoW shadow, evaluate candidate ops without mutating live state, and store active preview."""
        preview = run_speculation(self, ops)
        self.active_speculation = preview
        self.status_banner = (
            f"SPECULATE [{preview.verdict}] {preview.severity_transition} "
            f"(Δdev={preview.delta_deviance_score:+.2f}) [ENTER:Commit ESC:Discard]"
        )
        return preview

    def commit_speculation(self) -> Dict[str, Any]:
        """Atomically promote the active CoW shadow fork into live state."""
        if self.active_speculation is None:
            return {"ok": False, "error": "No active speculation to commit"}
        preview = self.active_speculation
        self._prev_frame = copy.deepcopy(self._active_frame)
        self._active_frame = copy.deepcopy(preview.shadow_frame)
        self.active_speculation = None
        ops_summary = ",".join(str(o.get("op", "?")) for o in preview.ops)
        detail = f"Committed CoW shadow ({ops_summary}) -> {preview.verdict}"
        self._append_strace("SPEC_COMMIT", ops_summary[:12], detail, "OK")
        self._log_override("SPEC_COMMIT", ops_summary, detail)
        self.status_banner = detail
        return {
            "ok": True,
            "committed": True,
            "verdict": preview.verdict,
            "ops": preview.ops,
            "leak_mib": self._active_frame.leak_mib,
        }

    def discard_speculation(self) -> Dict[str, Any]:
        """Drop the active CoW shadow fork with 0.0000 MiB leak."""
        had = self.active_speculation is not None
        self.active_speculation = None
        self.status_banner = "Discarded CoW shadow (0.0000 MiB leak)"
        return {"ok": True, "discarded": had, "leak_mib": 0.0}

    def cycle_quick_speculation(self) -> SpeculativePreview:
        """Cycle through common what-if shadow previews on the currently selected page (`w` hotkey)."""
        page = self.selected_page()
        pid = page.id if page else "p0"
        candidates: List[List[Dict[str, Any]]] = [
            [{"op": "INJECT_BIAS", "target": pid, "delta": -4.0}],
            [{"op": "INJECT_POPOUT", "target": pid}],
            [{"op": "MINT_KVNOT", "target": pid}],
        ]
        ops = candidates[self._spec_cycle_idx % len(candidates)]
        self._spec_cycle_idx += 1
        return self.speculate(ops)

    def handle_speculate_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        action = str(payload.get("action", "preview")).lower()
        if action == "commit":
            return self.commit_speculation()
        if action == "discard":
            return self.discard_speculation()
        ops = payload.get("ops", [])
        if not isinstance(ops, list) or not ops:
            return {"ok": False, "error": "ops must be a non-empty list of command dicts"}
        preview = self.speculate(ops)
        return preview.to_dict()

    # ---- Agentic Monitor Terminal Launcher (`a` hotkey) ----

    def write_agent_brief(self, path: Path | str = "/tmp/kvhawk_top_agent_brief.md") -> Path:
        """Write a fresh Latent Context Brief for an AI monitor agent."""
        out = Path(path)
        frame = self.current_frame()
        dev = self.current_deviance()
        url = self.server_url or "http://127.0.0.1:8765"
        brief = (
            f"# KVHawk-Top Live Latent Context Brief\n\n"
            f"- **Step:** `{frame.step}` | **Model:** `{frame.model}` | **Tier:** `{frame.tier}` (`G1={frame.g1_pct:.1f}%`)\n"
            f"- **Deviance:** `{dev.severity}` (`score={dev.deviance_score:.3f}`) against profile `{dev.profile_name}`\n"
            f"- **Control Endpoints:**\n"
            f"  - `GET  {url}/v1/kv/snapshot`\n"
            f"  - `GET  {url}/v1/kv/deviance`\n"
            f"  - `POST {url}/v1/kv/cmd`\n"
            f"  - `POST {url}/v1/kv/speculate`\n"
            f"- **MCP Server Command:** `kvhawk-top --mcp`\n\n"
            f"## Active Deviations\n```json\n{json.dumps(dev.to_dict(), indent=2)}\n```\n\n"
            f"## Current KVFrame Snapshot\n```json\n{json.dumps(frame.to_dict(compact=True), indent=2)}\n```\n"
        )
        out.write_text(brief, encoding="utf-8")
        return out

    def launch_agent_monitor(
        self,
        brief_path: Path | str = "/tmp/kvhawk_top_agent_brief.md",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Write live brief and launch agentic monitor in a tmux split pane (or return clean banner outside tmux)."""
        saved = self.write_agent_brief(brief_path)
        cmd_bin = self.agent_cmd
        if not cmd_bin:
            for cand in ("agy", "claude"):
                if shutil.which(cand):
                    cmd_bin = cand
                    break
            if not cmd_bin:
                cmd_bin = os.environ.get("SHELL", "/bin/bash")

        in_tmux = bool(os.environ.get("TMUX"))
        env_prefix = f"KVHAWK_TOP_URL={self.server_url or 'http://127.0.0.1:8765'} KVHAWK_TOP_BRIEF={saved}"
        launched = False
        if in_tmux and not dry_run and shutil.which("tmux"):
            try:
                subprocess.Popen(
                    ["tmux", "split-window", "-h", f"{env_prefix} {cmd_bin}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                launched = True
            except Exception:
                launched = False

        if launched:
            self.status_banner = f"Launched {cmd_bin} in tmux split (brief: {saved})"
        else:
            self.status_banner = f"Agent brief ready: {saved} (run: {env_prefix} {cmd_bin})"
        return {
            "ok": True,
            "launched": launched,
            "in_tmux": in_tmux,
            "agent_cmd": cmd_bin,
            "brief_path": str(saved),
            "banner": self.status_banner,
        }

    # ---- Tri-Control & Latent Injection Command Dispatcher ----

    def apply_command(self, cmd: Dict[str, Any], _from_watchdog: bool = False) -> Dict[str, Any]:
        """Execute a Tri-Control or Latent-Injection command (supports `dry_run: true` on ALL ops)."""
        if cmd.get("dry_run"):
            preview = run_speculation(self, [cmd])
            return {
                "dry_run": True,
                "mutated": False,
                "preview": preview.to_dict(),
            }

        op = str(cmd.get("op", "")).strip().upper()
        target = cmd.get("target")
        frame = self._active_frame

        if op in (
            "PIN",
            "EVICT",
            "TAINT",
            "MINT_KVNOT",
            "INJECT_BIAS",
            "INJECT_SLAB",
            "INJECT_TEMP",
            "INJECT_POPOUT",
            "BISECT",
            "COMPACT",
            "ROLLBACK",
            "KV_GREP",
            "KV_WAIT",
            "IRQ_ACK",
            "FIRE_WHISKER",
        ):
            self._prev_frame = copy.deepcopy(frame)

        if op == "TOGGLE_MODE":
            mode = self.toggle_mode()
            return {"op": op, "mode": mode}

        if op == "FREEZE":
            self.frozen = True
            frame.frozen = True
            self._append_strace("FREEZE", "tui", "Frozen by command", "WARN")
            if not _from_watchdog:
                self._log_override("FREEZE", "tui", "frozen=True")
            self.status_banner = "FROZEN"
            return {"op": op, "frozen": True}

        if op == "THAW":
            self.frozen = False
            frame.frozen = False
            self._append_strace("THAW", "tui", "Thawed by command", "OK")
            if not _from_watchdog:
                self._log_override("THAW", "tui", "frozen=False")
            self.status_banner = "THAWED"
            return {"op": op, "frozen": False}

        if op == "PIN":
            page = self._find_page(target)
            if page is None:
                return {"op": op, "ok": False, "error": "No page selected"}
            if "PIN" in page.flags:
                page.flags.remove("PIN")
                detail = f"Unpinned {page.id}"
            else:
                page.flags.append("PIN")
                detail = f"Pinned {page.id} in L1-VRAM"
            self._append_strace("KV_PIN", page.id, detail, "OK")
            self._log_override("PIN", page.id, detail)
            out: Dict[str, Any] = {"op": op, "target": page.id, "flags": list(page.flags)}
            if self.attach_session is not None:
                fwd = self.attach_session.forward_command("PIN", target=page.id, page=page)
                out["kvhawkd_forward"] = fwd
                if fwd.get("forwarded"):
                    detail = f"{detail} [kvhawkd]"
            self.status_banner = detail
            return out

        if op == "EVICT":
            page = self._find_page(target)
            if page is None:
                return {"op": op, "ok": False, "error": "No page selected"}
            page.live = False
            page.tier = "DEAD"
            page.attn_pct = 0.0
            page.tokens = 0
            if "EVICTED" not in page.flags:
                page.flags.append("EVICTED")
            self._renormalize_live_attention()
            detail = f"Surgical pop-out {page.id} -> DEAD 0%"
            self._append_strace("KV_EVICT", page.id, detail, "WARN")
            self._log_override("EVICT", page.id, detail)
            out = {"op": op, "target": page.id, "live": False}
            if self.attach_session is not None:
                fwd = self.attach_session.forward_command("EVICT", target=page.id, page=page)
                out["kvhawkd_forward"] = fwd
                if fwd.get("forwarded"):
                    detail = f"{detail} [kvhawkd]"
            self.status_banner = detail
            return out

        if op == "TAINT":
            page = self._find_page(target)
            if page is None:
                return {"op": op, "ok": False, "error": "No page selected"}
            if "TAINTED" not in page.flags:
                page.flags.append("TAINTED")
            frame.taint_status = "ALERT"
            detail = f"Marked {page.id} TAINTED (MPROTECT armed)"
            self._append_strace("MPROTECT", page.id, detail, "BLOCK")
            self._log_override("TAINT", page.id, detail)
            self.status_banner = detail
            return {"op": op, "target": page.id, "taint_status": frame.taint_status}

        if op == "MINT_KVNOT":
            page = self._find_page(target)
            pid = page.id if page else str(target or "unknown")
            label = f"repulse_{pid}"
            frame.zone1.append(Zone1Chip("-KV_NOT", label, slots=16, strength=1.0, active=True))
            if page is not None:
                page.attn_pct = 0.0
                if "TAINTED" in page.flags:
                    page.live = False
                    page.tier = "DEAD"
                    if "BLOCKED" not in page.flags:
                        page.flags.append("BLOCKED")
                    frame.taint_status = "BLOCKED"
                    frame.self_jev.s3 = max(frame.self_jev.s3, 0.96)
                    if frame.self_jev.decision == "BLOCK":
                        frame.self_jev.decision = "PROCEED"
                self._renormalize_live_attention()
            detail = f"Minted .kvnot ({label}) -> blocked: true"
            self._append_strace("MINT_KVNOT", pid, detail, "BLOCK")
            if not _from_watchdog:
                self._log_override("MINT_KVNOT", pid, detail)
            out = {"op": op, "target": pid, "chip": label}
            if self.attach_session is not None:
                fwd = self.attach_session.forward_command("MINT_KVNOT", target=pid, page=page)
                out["kvhawkd_forward"] = fwd
                if fwd.get("forwarded"):
                    detail = f"{detail} [kvhawkd]"
            self.status_banner = detail
            return out

        # ---- v0.2 Surgical Latent-State Injection Ops ----

        if op == "INJECT_BIAS":
            page = self._find_page(target)
            if page is None:
                return {"op": op, "ok": False, "error": "No page selected"}
            delta = float(cmd.get("delta", 2.0))
            if page.live:
                # Logit-space shift: multiply weight by exp(delta * 0.45) then renormalize
                factor = math.exp(max(-6.0, min(6.0, delta)) * 0.45)
                base_attn = max(1.0, page.attn_pct)
                page.attn_pct = base_attn * factor
                self._renormalize_live_attention()
                page.bisect_delta = round(page.bisect_delta + delta * 0.05, 3)
            detail = f"INJECT_BIAS {page.id} delta={delta:+.2f} -> attn={page.attn_pct:.1f}%"
            self._append_strace("INJECT_BIAS", page.id, detail, "OK")
            self._log_override("INJECT_BIAS", page.id, detail)
            self.status_banner = detail
            return {"op": op, "target": page.id, "delta": delta, "attn_pct": page.attn_pct}

        if op == "INJECT_SLAB":
            kind = str(cmd.get("kind", "+KV_FIX"))
            name = str(cmd.get("name", "hot_slab"))
            slots = int(cmd.get("slots", 32))
            if kind in ("+KV_FIX", "-KV_NOT"):
                frame.zone1.append(Zone1Chip(kind, name, slots=slots, strength=0.95, active=True))
                if kind == "-KV_NOT":
                    for p in frame.pages:
                        if "TAINTED" in p.flags and p.live:
                            p.attn_pct = 0.0
                            p.live = False
                            p.tier = "DEAD"
                            frame.taint_status = "BLOCKED"
                            frame.self_jev.s3 = max(frame.self_jev.s3, 0.96)
                    self._renormalize_live_attention()
                detail = f"Mounted Zone-1 {kind}:{name} ({slots} slots)"
                self._append_strace("INJECT_SLAB", name[:12], detail, "OK")
                self._log_override("INJECT_SLAB", name, detail)
                self.status_banner = detail
                return {"op": op, "kind": kind, "name": name, "slots": slots, "zone": "zone1"}
            else:
                # Hot-mount a Pool-1 .kvimage or .kvcritic page
                new_id = f"p{len(frame.pages)}"
                new_page = KVPage(
                    id=new_id,
                    slab=f"{name}{kind}" if not name.endswith(kind) else name,
                    tier="L1-VRAM",
                    flags=["PIN", "RO"] if kind == ".kvcritic" else ["SUB"],
                    tokens=slots * 16,
                    attn_pct=18.0,
                    x=0.42,
                    y=0.42,
                    color="#22d3ee" if kind == ".kvcritic" else "#38bdf8",
                    live=True,
                    file_path=f"hotmount/{name}{kind}",
                    line_range="L1-L32",
                    sha256="hotmount0001",
                    sonar_snr=512.0,
                    snippet=f"# Hot-mounted {kind} slab: {name} ({slots} slots)",
                )
                frame.pages.append(new_page)
                self._renormalize_live_attention()
                detail = f"Hot-mounted Pool-1 {new_id}:{new_page.slab}"
                self._append_strace("INJECT_SLAB", new_id, detail, "OK")
                self._log_override("INJECT_SLAB", new_id, detail)
                self.status_banner = detail
                return {"op": op, "kind": kind, "page_id": new_id, "slab": new_page.slab, "zone": "pool1"}

        if op == "INJECT_TEMP":
            temp = max(0.05, min(5.0, float(cmd.get("temp", 0.7))))
            inv_t = 1.0 / temp
            live = [p for p in frame.pages if p.live and p.tier not in ("NVME-PARK", "DEAD")]
            weights = [max(1e-4, p.attn_pct / 100.0) ** inv_t for p in live]
            total = sum(weights)
            if total > 0.0:
                for p, w in zip(live, weights):
                    p.attn_pct = round((w / total) * 100.0, 2)
            frame.attn_temp = round(temp, 3)
            detail = f"INJECT_TEMP T={temp:.2f} (live attention rescaled)"
            self._append_strace("INJECT_TEMP", f"T={temp:.2f}", detail, "OK")
            self._log_override("INJECT_TEMP", f"T={temp:.2f}", detail)
            self.status_banner = detail
            return {"op": op, "attn_temp": frame.attn_temp}

        if op == "INJECT_POPOUT":
            page = self._find_page(target)
            if page is None:
                return {"op": op, "ok": False, "error": "No page selected"}
            page.live = False
            page.tier = "DEAD"
            page.attn_pct = 0.0
            page.tokens = 0
            page.bisect_delta = 0.0
            page.flags = ["DEAD (0%)"]
            if "TAINTED" in (self._active_frame.deref.page_id == page.id and ["TAINTED"] or []):
                pass
            if not any(p.live and "TAINTED" in p.flags for p in frame.pages) and frame.taint_status == "ALERT":
                frame.taint_status = "BLOCKED"
                frame.self_jev.s3 = max(frame.self_jev.s3, 0.96)
                if frame.self_jev.decision == "BLOCK":
                    frame.self_jev.decision = "PROCEED"
            self._renormalize_live_attention()
            surviving = frame.live_page_count()
            frame.leak_mib = 0.0
            detail = f"SWA POPOUT {page.id} -> DEAD (0%), {surviving} intact, 0.0000MiB leak"
            self._append_strace("INJECT_POPOUT", page.id, detail, "OK")
            self._log_override("INJECT_POPOUT", page.id, detail)
            self.status_banner = detail
            return {
                "op": op,
                "target": page.id,
                "status": "DEAD (0%)",
                "attn": 0.0,
                "surviving_pages": surviving,
                "leak_mib": 0.0,
            }

        if op == "BISECT":
            page = self._find_page(target)
            if page is None:
                return {"op": op, "ok": False, "error": "No page selected"}
            delta = round(max(0.18, page.attn_pct / 100.0 + 0.09), 3)
            page.bisect_delta = delta
            detail = f"15ms Causal KV Bisect on {page.id}: d=+{delta:.2f}"
            self._append_strace("KV_BISECT", page.id, detail, "OK")
            self._log_override("BISECT", page.id, detail)
            self.status_banner = detail
            return {"op": op, "target": page.id, "bisect_delta": delta}

        if op == "COMPACT":
            frame.tier = "REFLEX"
            frame.g1_pct = 13.2
            for p in frame.pages:
                if p.live and p.tokens > 256:
                    p.tokens = max(256, p.tokens // 2)
            frame.vram_gib = round(max(1.2, frame.vram_gib * 0.78), 3)
            self.g1_history.append(frame.g1_pct)
            detail = "KV_COMPACT (P=16) -> G1 13.2% REFLEX"
            self._append_strace("KV_COMPACT", "P=16", detail, "OK")
            self._log_override("COMPACT", "all", detail)
            self.status_banner = detail
            return {"op": op, "g1_pct": frame.g1_pct, "tier": frame.tier}

        if op == "ROLLBACK":
            rolled = "b0"
            for br in reversed(frame.cow_branches):
                if br.parent is not None and br.status in ("ACTIVE", "FORKED"):
                    br.status = "ROLLED_BACK"
                    br.pages = []
                    rolled = br.id
                    break
            detail = f"CoW ROLLBACK branch {rolled} (0 leak)"
            self._append_strace("KV_ROLLBACK", rolled, detail, "WARN")
            self._log_override("ROLLBACK", rolled, detail)
            self.status_banner = detail
            return {"op": op, "branch": rolled}

        if op == "KV_GREP":
            page = self._find_page(target)
            pid = page.id if page else str(target or "p1")
            fn_id = str(cmd.get("fn_id", "run_pytest"))
            pause_ms = float(cmd.get("pause_ms", 1.38))
            frame.zone1_irq_state = "GREP"
            frame.critical_pause_ms = round(pause_ms, 3)
            detail = f"{pause_ms:.2f}ms 20,764x Sonar -> {fn_id}"
            self._append_strace("KV_GREP", pid, detail, "OK")
            self._log_override("KV_GREP", pid, detail)
            self.status_banner = detail
            return {"op": op, "target": pid, "fn_id": fn_id, "critical_pause_ms": frame.critical_pause_ms}

        if op == "KV_WAIT":
            bg_ms = float(cmd.get("bg_ms", 24.0))
            frame.zone1_irq_state = "WAIT"
            frame.bg_micro_encode_ms = round(bg_ms, 2)
            detail = f"0 GPU burn, 0 JSON tok (bg={bg_ms:.1f}ms)"
            self._append_strace("KV_WAIT", str(target or "bg:0"), detail, "WARN")
            self._log_override("KV_WAIT", str(target or "bg:0"), detail)
            self.status_banner = detail
            return {"op": op, "zone1_irq_state": frame.zone1_irq_state, "bg_micro_encode_ms": frame.bg_micro_encode_ms}

        if op == "IRQ_ACK":
            label = str(cmd.get("label", "pytest_pass_16t"))
            splice_ms = float(cmd.get("splice_ms", 3.8))
            irq_ms = float(cmd.get("irq_ms", 0.075))
            frame.zone1_irq_state = "IRQ_ACK"
            frame.critical_pause_ms = round(splice_ms + irq_ms, 3)
            frame.zone1.append(Zone1Chip("+IRQ_ACK", label, slots=16, strength=1.0, active=True))
            detail = f"{splice_ms:.1f}ms splice + {irq_ms:.3f}ms IRQ -> resume"
            self._append_strace("IRQ_ACK", "zone1", detail, "OK")
            self._log_override("IRQ_ACK", "zone1", detail)
            self.status_banner = detail
            return {
                "op": op,
                "label": label,
                "zone1_irq_state": frame.zone1_irq_state,
                "critical_pause_ms": frame.critical_pause_ms,
            }

        if op == "FIRE_WHISKER":
            slot_num = int(cmd.get("slot", target or 1))
            matched = None
            for w in frame.whiskers:
                if w.slot == slot_num:
                    w.state = "COMMITTED"
                    w.flip_us = 36.2
                    if not w.preview:
                        w.preview = f"Whisker #{slot_num} manual commit."
                    matched = w
                    break
            if matched is None:
                return {"op": op, "ok": False, "error": f"Invalid whisker slot: {slot_num}"}
            detail = f"COMMIT_WHISKER(#{slot_num}) in {matched.flip_us:.1f} us"
            self._append_strace("COMMIT_WHISKER", f"#{slot_num}", detail, "OK")
            self._log_override("FIRE_WHISKER", f"#{slot_num}", detail)
            self.status_banner = detail
            return {"op": op, "slot": slot_num, "flip_us": matched.flip_us}

        if op == "STEP_FORWARD":
            ok = self.step_forward()
            return {"op": op, "cursor": self.cursor, "moved": ok}

        if op == "STEP_BACK":
            ok = self.step_back()
            return {"op": op, "cursor": self.cursor, "moved": ok}

        if op == "SEEK":
            pos = self.seek(int(cmd.get("index", 0)))
            return {"op": op, "cursor": pos}

        if op == "SET_SPEED":
            val = self.set_speed(value=float(cmd.get("speed", 1.0)))
            return {"op": op, "speed": val}

        if op == "SELECT_PAGE":
            if target is not None:
                pages = self.sorted_pages()
                for idx, p in enumerate(pages):
                    if p.id == target or p.slab == target:
                        self.selected_page_idx = idx
                        return {"op": op, "selected": p.id}
            return {"op": op, "selected": self.selected_page().id if self.selected_page() else None}

        if op == "SORT":
            key = str(cmd.get("key", ""))
            if key in SORT_KEYS:
                self.sort_key = key
            else:
                self.cycle_sort()
            return {"op": op, "sort_key": self.sort_key}

        return {"op": op, "ok": False, "error": f"Unknown command op: {op!r}"}
