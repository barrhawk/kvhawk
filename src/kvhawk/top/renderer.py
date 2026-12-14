"""Rich dual-mode renderer: Utility Mode (htop/k9s, 80x24-safe) & Max Mode (24-bit TrueColor Braille)."""

from __future__ import annotations

import math
from typing import List, Optional

from rich import box
from rich.console import Group, RenderableType
from rich.layout import Layout
from rich.panel import Panel
from rich.style import Style
from rich.table import Table
from rich.text import Text

from .braille import BrailleCanvas, render_g1_ecg, render_sonar_waterfall
from .controller import KVTopController
from .protocol import KVFrame, KVPage


def _tier_color(tier: str) -> str:
    if tier == "PROCEDURAL":
        return "#f472b6"
    if tier == "CARTRIDGE":
        return "#fbbf24"
    return "#34d399"


def _bar(pct: float, width: int, fill_color: str, empty_color: str = "#334155") -> Text:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    t = Text()
    if filled > 0:
        t.append("█" * filled, style=fill_color)
    if filled < width:
        t.append("░" * (width - filled), style=empty_color)
    return t


def _render_header(ctrl: KVTopController, width: int) -> Text:
    f = ctrl.current_frame()
    compact = width < 105
    state_label = "FROZEN" if (ctrl.frozen or f.frozen) else ctrl.source_mode
    state_style = "bold black on #f59e0b" if state_label == "FROZEN" else (
        "bold black on #38bdf8" if state_label == "REPLAY" else "bold black on #34d399"
    )
    taint_style = (
        "bold white on #dc2626"
        if f.taint_status == "ALERT"
        else ("bold black on #fbbf24" if f.taint_status == "BLOCKED" else "bold #34d399")
    )

    hdr = Text(no_wrap=True, overflow="ellipsis")
    hdr.append(" KVHAWK-TOP ", style="bold black on #38bdf8")
    hdr.append(" ")
    if not compact:
        hdr.append(f.model, style="bold #e2e8f0")
        hdr.append(" · ", style="#64748b")
    hdr.append(f"{f.tier}", style=f"bold {_tier_color(f.tier)}")
    hdr.append(f" G1:{f.g1_pct:4.1f}%", style=_tier_color(f.tier))
    hdr.append(" · ", style="#64748b")
    live_n = f.live_page_count()
    hdr.append(f"Pg:{live_n}/8", style="bold #e2e8f0" if live_n <= 8 else "bold #f43f5e")
    hdr.append(" · ", style="#64748b")
    hdr.append(f"{f.vram_gib:.2f}G", style="#38bdf8")
    if not compact:
        hdr.append(f" (leak:{f.leak_mib:.4f}MiB)", style="#34d399" if f.leak_mib == 0 else "bold #f43f5e")
    else:
        hdr.append(f" {f.leak_mib:.4f}M", style="#34d399" if f.leak_mib == 0 else "bold #f43f5e")
    hdr.append(" · ", style="#64748b")
    hdr.append(f" {f.taint_status} ", style=taint_style)
    if f.zone1_irq_state:
        irq_col = (
            "bold black on #22d3ee" if f.zone1_irq_state == "IRQ_ACK"
            else ("bold black on #fbbf24" if f.zone1_irq_state in ("WAIT", "SPEC_FORK") else "bold black on #38bdf8")
        )
        hdr.append(" ")
        hdr.append(f" Z1-IRQ:{f.zone1_irq_state} ", style=irq_col)
        if f.critical_pause_ms > 0.0:
            pause_col = "#34d399" if f.critical_pause_ms < 5.0 else "bold #f43f5e"
            if not compact and f.bg_micro_encode_ms > 0.0:
                hdr.append(
                    f" cp:{f.critical_pause_ms:.2f}ms/bg:{f.bg_micro_encode_ms:.1f}ms",
                    style=pause_col,
                )
            else:
                hdr.append(f" cp:{f.critical_pause_ms:.2f}ms", style=pause_col)
    hdr.append(" ", style="")
    hdr.append(f" {state_label} ", style=state_style)
    cf = (getattr(ctrl, "client_filter", "all") or "all").strip().lower()
    cf_style = "bold black on #a78bfa" if cf != "all" else "bold #cbd5e1 on #1e293b"
    hdr.append(" ")
    hdr.append(f" [{cf}] ", style=cf_style)
    hdr.append(f" {ctrl.speed:g}x", style="#94a3b8")
    hdr.append(f" #{f.step}/{len(ctrl.frames)-1}", style="#64748b")
    if ctrl.mode == "max":
        hdr.append(" [MAX]", style="bold #f472b6")
    return hdr


def _render_savings_ticker(ctrl: KVTopController, width: int) -> Text:
    stats = ctrl.get_header_ticker_stats()
    tok_s = stats["line"]
    # Colorize each segment while keeping exact ASCII text:
    # Saved: 142K tok ($0.43 Sonnet) | Tainted: 1 | Skew: OK
    t = Text(no_wrap=True, overflow="ellipsis")
    parts = tok_s.split(" | ")
    saved_part = parts[0] if len(parts) > 0 else tok_s
    taint_part = parts[1] if len(parts) > 1 else "Tainted: 0"
    skew_part = parts[2] if len(parts) > 2 else "Skew: OK"

    t.append(" ")
    t.append(saved_part, style="bold #34d399 on #0f172a")
    t.append(" | ", style="#64748b on #0f172a")
    taint_col = "bold #f43f5e on #0f172a" if stats["tainted_count"] > 0 else "#94a3b8 on #0f172a"
    t.append(taint_part, style=taint_col)
    t.append(" | ", style="#64748b on #0f172a")
    skew_col = "bold #fbbf24 on #0f172a" if stats["skew_status"] != "OK" else "#34d399 on #0f172a"
    t.append(skew_part, style=skew_col)
    return t


def _render_footer(ctrl: KVTopController, width: int) -> Text:
    foot = Text(no_wrap=True, overflow="ellipsis")
    if ctrl.active_speculation is not None:
        foot.append(
            " SPECULATIVE CoW SHADOW ACTIVE: [ENTER] COMMIT  [ESC] DISCARD  [w] Cycle What-If  [q] Quit ",
            style="bold black on #f59e0b",
        )
        return foot
    if width < 100:
        keys = "m:Mode SPC:Frz D:Delta E:Card w:Spec B:Brk d:Demo F1/?:Help q:Quit"
    else:
        keys = (
            "m:Mode  SPC:Frz  TAB:Client  j/k:Sel  D:Delta  E:Card  i:Inj  w:Spec  B:Break  x:Fix  d:Demo  a:Agt  "
            "p/e/t/n:MMU  F1/?:Help  q:Quit"
        )
    foot.append(" " + keys, style="#94a3b8 on #0f172a")
    if ctrl.status_banner and width >= 100:
        foot.append(f"  | {ctrl.status_banner}", style="bold #38bdf8 on #0f172a")
    return foot


def _render_fleet_ribbon(ctrl: KVTopController, width: int) -> Optional[Text]:
    nodes = ctrl.fleet_ribbon_nodes()
    if not nodes:
        return None
    rib = Text(no_wrap=True, overflow="ellipsis")
    rib.append(" FLEET ", style="bold black on #a78bfa")
    rib.append(" ")
    for idx, node in enumerate(nodes):
        col = "#34d399" if idx == 0 else ("#38bdf8" if idx == 1 else "#94a3b8")
        rib.append(f"{node['name']} ", style=f"bold {col}")
        rib.append(f"[{node['role']}: {node['state']}]", style=col)
        if idx < len(nodes) - 1:
            link = node.get("link") or "SYNC"
            if link == "NO-CLOUD":
                rib.append(" ──▶ ", style="#64748b")
            else:
                rib.append(f" ──{link}──▶ ", style="bold #fbbf24")
    return rib


def _render_breakpoint_banner(ctrl: KVTopController, width: int) -> Optional[Text]:
    hit = ctrl.active_breakpoint_hit
    if hit is None:
        return None
    b = Text(no_wrap=True, overflow="ellipsis")
    b.append(" BREAKPOINT HIT ", style="bold white on #dc2626")
    b.append(
        f" step #{hit.step}: {hit.expr} (actual={hit.actual_value:.3f}) — AUTO-FROZEN [SPACE:Thaw  x:Export Fixture] ",
        style="bold #fef08a on #7f1d1d",
    )
    return b


def _render_demo_menu_overlay(ctrl: KVTopController, width: int, height: int) -> Layout:
    items = ctrl.demo_menu_items()
    lines: List[Text] = [
        Text("Select a demo or replay trace (j/k: Move, ENTER: Load, d/ESC: Close):", style="bold #94a3b8"),
        Text(""),
    ]
    sel = ctrl.demo_menu_idx % max(1, len(items))
    for idx, item in enumerate(items):
        is_sel = idx == sel
        t = Text(no_wrap=True, overflow="ellipsis")
        prefix = " ▸ " if is_sel else "   "
        badge = "[DEMO]  " if item["kind"] == "demo" else "[JSONL] "
        t.append(prefix, style="bold #38bdf8" if is_sel else "#64748b")
        t.append(badge, style="bold #34d399" if item["kind"] == "demo" else "bold #fbbf24")
        t.append(item["label"], style="bold black on #38bdf8" if is_sel else "#e2e8f0")
        lines.append(t)

    panel = Panel(
        Group(*lines),
        title="[bold #38bdf8]KVHAWK-TOP INTERACTIVE DEMO & REPLAY PLAYER[/]",
        border_style="#38bdf8",
        box=box.DOUBLE,
        padding=(1, 2),
    )
    root = Layout()
    root.split_column(
        Layout(name="header", size=1),
        Layout(name="menu", ratio=1),
        Layout(name="footer", size=1),
    )
    root["header"].update(_render_header(ctrl, width))
    root["menu"].update(panel)
    root["footer"].update(Text(" j/k:Move  ENTER:Load Trace  d/ESC:Close Menu  q:Quit", style="bold #94a3b8 on #0f172a"))
    return root


def _render_cartridge_explorer_overlay(ctrl: KVTopController, width: int, height: int) -> Layout:
    carts = ctrl.list_cartridges()
    tbl = Table(expand=True, box=box.SIMPLE, show_header=True, header_style="bold #94a3b8")
    tbl.add_column("NAME", ratio=2, no_wrap=True, overflow="ellipsis")
    tbl.add_column("KIND", width=10, no_wrap=True)
    tbl.add_column("Q", width=4, no_wrap=True)
    tbl.add_column("SQNR", width=7, no_wrap=True)
    tbl.add_column("TOK", width=6, justify="right", no_wrap=True)
    if width >= 100:
        tbl.add_column("TAINT", width=6, no_wrap=True)
        tbl.add_column("SHA256", width=12, no_wrap=True)
        tbl.add_column("LINEAGE", ratio=2, no_wrap=True, overflow="ellipsis")

    sel = ctrl.cartridge_menu_idx % max(1, len(carts))
    for idx, c in enumerate(carts[: max(3, height - 8)]):
        is_sel = idx == sel
        style = Style(bgcolor="#1e293b", bold=True) if is_sel else Style()
        prefix = "▸ " if is_sel else "  "
        row = [
            Text(f"{prefix}{c['name']}", style="#38bdf8" if is_sel else "#e2e8f0"),
            Text(c["kind"], style="#34d399" if c["kind"] == ".kvskill" else ("#f43f5e" if c["kind"] == ".kvnots" else "#a78bfa")),
            Text(f"{c['quant_bits']}b", style="#cbd5e1"),
            Text(f"{c['sqnr_db']:.1f}dB", style="#cbd5e1"),
            Text(str(c["tokens"]), style="#cbd5e1"),
        ]
        if width >= 100:
            row.extend(
                [
                    Text("YES" if c["taint_bit"] else "NO", style="#f43f5e" if c["taint_bit"] else "#34d399"),
                    Text(c["sha256"][:10], style="#64748b"),
                    Text(c["model_lineage"], style="#94a3b8"),
                ]
            )
        tbl.add_row(*row, style=style)

    panel = Panel(
        tbl if carts else Text("No cartridges found. Run `kvhawk-top workshop` to compile one.", style="#94a3b8"),
        title="[bold #38bdf8]CARTRIDGE EXPLORER & INSPECTOR (L)[/]",
        border_style="#38bdf8",
        box=box.DOUBLE,
        padding=(0, 1),
    )
    root = Layout()
    root.split_column(Layout(name="header", size=1), Layout(name="body", ratio=1), Layout(name="footer", size=1))
    root["header"].update(_render_header(ctrl, width))
    root["body"].update(panel)
    root["footer"].update(Text(" j/k:Browse  ENTER:Hot-Mount via INJECT_SLAB  L/ESC:Close  q:Quit", style="bold #94a3b8 on #0f172a"))
    return root


def _render_workshop_overlay(ctrl: KVTopController, width: int, height: int) -> Layout:
    res = ctrl.last_workshop_result
    lines: List[Text] = []
    if not res:
        lines.append(Text("No workshop pass run yet. Press S to run CoW Shadow Sharpening.", style="#94a3b8"))
    else:
        hdr = Text(no_wrap=True, overflow="ellipsis")
        hdr.append(f"Compiled [{res['kind']}] ", style="bold #34d399")
        hdr.append(f"{res['name']} ", style="bold #38bdf8")
        hdr.append(f"sha:{res['sha256'][:12]}", style="#64748b")
        lines.append(hdr)

        conv = Text(no_wrap=True, overflow="ellipsis")
        conv.append(f"Deviance: {res['before_deviance']:.3f} -> {res['after_deviance']:.3f}  ", style="bold #fbbf24")
        conv.append(f"KV-Impact Δ: {res['kv_impact_delta']:+.3f}  ", style="bold #34d399")
        conv.append(f"Step: #{res['step']}", style="#94a3b8")
        lines.append(conv)
        lines.append(Text(f"Saved -> {res['cartridge_path']}", style="#cbd5e1", no_wrap=True, overflow="ellipsis"))
        lines.append(Text(""))
        for it in res.get("convergence_history", [])[:5]:
            t = Text(no_wrap=True, overflow="ellipsis")
            ops_s = ", ".join(str(o.get("op")) for o in it["ops"])
            t.append(f"  Iter {it['iteration']}: ", style="bold #a78bfa")
            t.append(f"dev={it['deviance_score']:.3f} impact={it['kv_impact_score']:.3f} [{it['verdict']}] ", style="#e2e8f0")
            t.append(f"ops=[{ops_s}]", style="#94a3b8")
            lines.append(t)

    panel = Panel(
        Group(*lines),
        title="[bold #34d399].kvskill / KV_FIX / .kvnots WORKSHOP (S)[/]",
        border_style="#34d399",
        box=box.DOUBLE,
        padding=(0, 1),
    )
    root = Layout()
    root.split_column(Layout(name="header", size=1), Layout(name="body", ratio=1), Layout(name="footer", size=1))
    root["header"].update(_render_header(ctrl, width))
    root["body"].update(panel)
    root["footer"].update(Text(" S/ESC:Close Workshop  L:Open Cartridge Explorer  q:Quit", style="bold #94a3b8 on #0f172a"))
    return root


def _render_trends_overlay(ctrl: KVTopController, width: int, height: int) -> Layout:
    trends = ctrl.get_trends(seed_demos_if_empty=True)
    series = trends.get("series", {})
    spark_w = max(16, min(50, width - 32))
    spark_h = 2

    def _spark(vals: List[float], scale_max: float) -> Text:
        norm = [min(100.0, (v / max(1e-6, scale_max)) * 100.0) for v in vals] if vals else [0.0]
        return render_g1_ecg(norm, spark_w, spark_h)

    s1_vals = series.get("self_jev_s1", [])
    dev_vals = series.get("mean_deviance", [])
    g1_vals = series.get("g1_mean", [])
    snr_vals = series.get("peak_sonar_snr", [])
    taint_vals = series.get("taint_blocks", [])

    lines: List[RenderableType] = [
        Text(
            f"Episodes: {trends['episode_count']}  |  Gate Pass Rate: {trends['pass_rate']*100:.1f}%  |  DB: {trends['db_path']}",
            style="bold #38bdf8",
            no_wrap=True,
            overflow="ellipsis",
        ),
        Text(f"Self-Jev S1  (latest={s1_vals[-1] if s1_vals else 0:.3f}):", style="bold #34d399"),
        _spark(s1_vals, 1.0),
        Text(f"Mean Deviance (latest={dev_vals[-1] if dev_vals else 0:.3f}):", style="bold #fbbf24"),
        _spark(dev_vals, 1.0),
        Text(
            f"G1 Mean: {g1_vals[-1] if g1_vals else 0:.1f}%  |  Peak Sonar SNR: {snr_vals[-1] if snr_vals else 0:,.0f}x  |  Taint Blocks: {sum(taint_vals)}",
            style="#e2e8f0",
            no_wrap=True,
            overflow="ellipsis",
        ),
    ]

    panel = Panel(
        Group(*lines),
        title="[bold #a78bfa]LONG-TERM RSI TREND VIEW (T)[/]",
        border_style="#a78bfa",
        box=box.DOUBLE,
        padding=(0, 1),
    )
    root = Layout()
    root.split_column(Layout(name="header", size=1), Layout(name="body", ratio=1), Layout(name="footer", size=1))
    root["header"].update(_render_header(ctrl, width))
    root["body"].update(panel)
    root["footer"].update(Text(" T/ESC:Close RSI Trends  q:Quit", style="bold #94a3b8 on #0f172a"))
    return root


def _render_frame_delta_overlay(ctrl: KVTopController, width: int, height: int) -> Layout:
    delta = ctrl.compute_frame_delta()
    lines: List[Text] = []
    if not delta["has_prev"]:
        lines.append(
            Text(
                f"Step #{delta['curr_step']}: no t-1 frame yet (advance '.' or mutate state to see t-1 -> t delta).",
                style="#94a3b8",
                no_wrap=True,
                overflow="ellipsis",
            )
        )
    else:
        hdr_info = Text(no_wrap=True, overflow="ellipsis")
        hdr_info.append(f"Transition: step #{delta['prev_step']} -> #{delta['curr_step']}", style="bold #38bdf8")
        if delta["tier_change"]:
            hdr_info.append(f"  | Tier: {delta['tier_change']}", style="bold #fbbf24")
        if abs(delta["g1_delta"]) >= 0.05:
            hdr_info.append(f"  | G1: {delta['g1_delta']:+.1f}%", style="#34d399")
        lines.append(hdr_info)

        # +mounted pages
        mnt = delta["mounted_pages"]
        t_mnt = Text(no_wrap=True, overflow="ellipsis")
        t_mnt.append("+mounted: ", style="bold #34d399")
        if mnt:
            t_mnt.append(", ".join(f"+{m['id']}:{m['slab']}({m['attn_pct']:.0f}%)" for m in mnt[:4]), style="#86efac")
        else:
            t_mnt.append("(none)", style="#64748b")
        lines.append(t_mnt)

        # -evicted pages
        evc = delta["evicted_pages"]
        t_evc = Text(no_wrap=True, overflow="ellipsis")
        t_evc.append("-evicted: ", style="bold #f43f5e")
        if evc:
            t_evc.append(", ".join(f"-{e['id']}:{e['slab']}({e['prev_attn_pct']:.0f}%->0)" for e in evc[:4]), style="#fca5a5")
        else:
            t_evc.append("(none)", style="#64748b")
        lines.append(t_evc)

        # Top +/-dAttn spikes
        lines.append(Text("Top +/-Δattn spikes:", style="bold #fbbf24", no_wrap=True, overflow="ellipsis"))
        spikes = delta["attn_spikes"][:4]
        if spikes:
            for sp in spikes:
                st = Text(no_wrap=True, overflow="ellipsis")
                col = "#34d399" if sp["delta_attn"] > 0 else "#f43f5e"
                st.append(f"  {sp['id']} ({sp['slab'][:18]}): ", style="#e2e8f0")
                st.append(f"{sp['delta_attn']:+.1f}% ", style=f"bold {col}")
                st.append(f"({sp['prev_attn']:.1f}% -> {sp['curr_attn']:.1f}%)", style="#94a3b8")
                lines.append(st)
        else:
            lines.append(Text("  (no attention shifts >= 0.5%)", style="#64748b"))

        # taint: 0->1 flips
        tflips = delta["taint_flips"]
        t_taint = Text(no_wrap=True, overflow="ellipsis")
        t_taint.append("Taint flips: ", style="bold #f43f5e")
        if tflips:
            t_taint.append(
                ", ".join(f"{fl['id']} taint: {fl['transition']} ({fl['slab']})" for fl in tflips[:3]),
                style="bold #fca5a5",
            )
        else:
            t_taint.append("(none)", style="#64748b")
        lines.append(t_taint)

        # Self-Jev delta
        sj = delta["self_jev_delta"]
        t_sj = Text(no_wrap=True, overflow="ellipsis")
        t_sj.append("Self-Jev delta: ", style="bold #a78bfa")
        t_sj.append(
            f"S1:{sj['ds1']:+.2f} S2:{sj['ds2']:+.2f} S3:{sj['ds3']:+.2f} "
            f"[{sj['prev_decision']} -> {sj['curr_decision']}]",
            style="#e2e8f0",
        )
        lines.append(t_sj)

    panel = Panel(
        Group(*lines),
        title="[bold #38bdf8]FRAME DELTA (t-1 -> t) (D / ESC to close)[/]",
        border_style="#38bdf8",
        box=box.DOUBLE,
        padding=(0, 1),
    )
    root = Layout()
    root.split_column(
        Layout(name="header", size=1),
        Layout(name="ticker", size=1),
        Layout(name="delta", ratio=1),
        Layout(name="footer", size=1),
    )
    root["header"].update(_render_header(ctrl, width))
    root["ticker"].update(_render_savings_ticker(ctrl, width))
    root["delta"].update(panel)
    root["footer"].update(Text(" D/ESC:Close Frame Delta  ./,:Step  q:Quit", style="bold #94a3b8 on #0f172a"))
    return root


def _render_cheatsheet_overlay(ctrl: KVTopController, width: int, height: int) -> Layout:
    def _ln(txt: str, style: str = "#e2e8f0") -> Text:
        return Text(txt, style=style, no_wrap=True, overflow="ellipsis")

    lines: List[Text] = [
        _ln("HOTKEYS", "bold #38bdf8"),
        _ln("  m:Mode  SPC:Freeze  TAB:Client  j/k:Sel  s:Sort  p/e/t/n:PIN/EVICT/TAINT/KVNOT"),
        _ln("  b/c/r:Bisect/Compact/Rollback  i/I:Inject Bias/Temp  1..4:Whisker"),
        _ln("  w/ENT/ESC:CoW Speculate/Commit/Discard  B:Breakpoint  x:Fixture"),
        _ln("  D:Frame Delta (t-1->t)  E:Export Dark-Mode Card  L:Carts  S:Workshop"),
        _ln("  T:RSI Trends  a:Agent  d:Demo  F1/?:Help  ./,:Step  +-:Speed  q:Quit"),
        _ln("CLI SUBCOMMANDS & FLAGS", "bold #34d399"),
        _ln("  ls-cartridges | workshop | trends | test <dir> | demo", "#cbd5e1"),
        _ln("  --attach --export-card --popthehood --learn-norm --on-deviance", "#cbd5e1"),
        _ln("  --break-on --fleet --diff --mcp", "#cbd5e1"),
        _ln("MCP TOOLS (kvhawk-top --mcp, 16 tools)", "bold #a78bfa"),
        _ln("  kv_pop_the_hood, kv_snapshot, kv_expectation_check, kv_inject,", "#cbd5e1"),
        _ln("  kv_speculate, kv_bisect, kv_benchmark, kv_diff, kv_replay_slice,", "#cbd5e1"),
        _ln("  kv_breakpoint, kv_export_fixture, kv_causal_trace, kv_ablate_matrix,", "#cbd5e1"),
        _ln("  kv_hypothesis_test, kv_query_history, kv_cartridge_compare", "#cbd5e1"),
    ]
    panel = Panel(
        Group(*lines),
        title="[bold #fbbf24]KVHAWK-TOP v0.4 MASTER CHEATSHEET (F1 / ? / ESC to close)[/]",
        border_style="#fbbf24",
        box=box.DOUBLE,
        padding=(0, 1),
    )
    root = Layout()
    root.split_column(
        Layout(name="header", size=1),
        Layout(name="help", ratio=1),
        Layout(name="footer", size=1),
    )
    root["header"].update(_render_header(ctrl, width))
    root["help"].update(panel)
    root["footer"].update(Text(" Press F1, ?, or ESC to close Cheatsheet  |  q:Quit", style="bold black on #fbbf24"))
    return root


def _render_deviance_strip(ctrl: KVTopController, width: int) -> Text:
    dev = ctrl.current_deviance()
    sev_styles = {
        "NOMINAL": "bold black on #34d399",
        "DRIFT": "bold black on #fbbf24",
        "ALERT": "bold white on #ea580c",
        "CRITICAL": "bold white on #dc2626",
    }
    bar = Text(no_wrap=True, overflow="ellipsis")
    bar.append(" EXPECT/DEVIANCE ", style="bold #e2e8f0 on #1e293b")
    bar.append(" ")
    bar.append(f" {dev.severity} ", style=sev_styles.get(dev.severity, "bold white"))
    bar.append(f" score={dev.deviance_score:.2f} [{dev.profile_name}]", style="#cbd5e1")
    if ctrl.current_frame().attn_temp != 1.0:
        bar.append(f" T={ctrl.current_frame().attn_temp:.2f}", style="bold #a78bfa")
    if dev.deviations:
        top = dev.deviations[0]
        bar.append(" · ", style="#64748b")
        bar.append(f"{top.metric}: {top.actual} (exp {top.expected})", style="#fbbf24")
        if width >= 110 and top.recommended_ops:
            rec_op = top.recommended_ops[0]
            bar.append(f" -> rec:{rec_op.get('op')}", style="bold #38bdf8")
    else:
        bar.append(" · All latent invariants within expected envelope", style="#34d399")
    return bar


def _render_speculative_panel(ctrl: KVTopController, width: int) -> Panel:
    spec = ctrl.active_speculation
    assert spec is not None
    v_col = "#34d399" if spec.verdict == "IMPROVED" else ("#f43f5e" if spec.verdict == "REGRESSED" else "#fbbf24")
    ops_str = ", ".join(
        f"{o.get('op')}({o.get('target', o.get('temp', o.get('name', '')))})" for o in spec.ops
    )
    line1 = Text(no_wrap=True, overflow="ellipsis")
    line1.append(f"CoW Shadow Ops: ", style="bold #94a3b8")
    line1.append(ops_str, style="bold #38bdf8")
    line1.append("  Verdict: ", style="#94a3b8")
    line1.append(f"[{spec.verdict}] ", style=f"bold {v_col}")
    line1.append(f"{spec.severity_transition} (Δdev={spec.delta_deviance_score:+.3f})", style="#e2e8f0")

    line2 = Text(no_wrap=True, overflow="ellipsis")
    line2.append("Δ_attn: ", style="bold #94a3b8")
    if spec.delta_attn:
        for pid, da in list(spec.delta_attn.items())[:5]:
            c = "#34d399" if da > 0 else "#f43f5e"
            line2.append(f"{pid}:{da:+.1f}% ", style=c)
    else:
        line2.append("(no shift) ", style="#64748b")
    ds1, ds2, ds3 = spec.delta_self_jev
    line2.append(f"| Δ_Self-Jev:[{ds1:+.2f},{ds2:+.2f},{ds3:+.2f}] ", style="#a78bfa")
    line2.append("[ENTER] COMMIT  [ESC] DISCARD", style="bold black on #fbbf24")

    return Panel(
        Group(line1, line2),
        title="[bold #f59e0b]SPECULATIVE CoW SHADOW DIFF[/]",
        border_style="#f59e0b",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_kv_htop(ctrl: KVTopController, width: int, height: int) -> Panel:
    compact = width < 55
    pages = ctrl.sorted_pages()
    sel_idx = ctrl.selected_page_idx

    tbl = Table(
        expand=True,
        box=None,
        padding=(0, 1 if not compact else 0),
        show_header=True,
        header_style="bold #94a3b8",
    )
    tbl.add_column("ID", width=3, no_wrap=True)
    tbl.add_column("SLAB", ratio=2, no_wrap=True, overflow="ellipsis")
    if not compact:
        tbl.add_column("TIER", width=9, no_wrap=True)
        tbl.add_column("FLAGS", ratio=2, no_wrap=True, overflow="ellipsis")
        tbl.add_column("TOK", width=5, justify="right", no_wrap=True)
    tbl.add_column("ATTN%", width=10 if compact else 14, no_wrap=True)
    tbl.add_column("Δ", width=6, justify="right", no_wrap=True)

    max_rows = max(3, height - 4)
    for idx, p in enumerate(pages[:max_rows]):
        is_sel = idx == sel_idx
        row_style = Style(bgcolor="#1e293b", bold=True) if is_sel else Style()
        flag_str = ",".join(p.flags) if p.flags else "-"
        flag_style = "#f43f5e" if "TAINTED" in p.flags else ("#38bdf8" if "PIN" in p.flags else "#94a3b8")
        bar_w = 4 if compact else 6
        attn_cell = Text()
        attn_cell.append_text(_bar(p.attn_pct, bar_w, "#f43f5e" if "TAINTED" in p.flags else p.color))
        attn_cell.append(f" {p.attn_pct:4.0f}%", style=p.color if p.live else "#64748b")

        delta_style = "#f43f5e" if (p.bisect_delta >= 0.35 and "TAINTED" in p.flags) else (
            "#34d399" if p.bisect_delta >= 0.15 else "#94a3b8"
        )
        prefix = "▸" if is_sel else " "
        id_cell = Text(f"{prefix}{p.id}", style=p.color if p.live else "#64748b")
        slab_cell = Text(p.slab, style="#e2e8f0" if p.live else "#64748b")
        delta_cell = Text(f"{p.bisect_delta:+.2f}", style=delta_style)

        if compact:
            tbl.add_row(id_cell, slab_cell, attn_cell, delta_cell, style=row_style)
        else:
            tier_cell = Text(p.tier, style="#34d399" if p.tier == "L1-VRAM" else "#64748b")
            tbl.add_row(
                id_cell,
                slab_cell,
                tier_cell,
                Text(flag_str, style=flag_style),
                Text(str(p.tokens), style="#cbd5e1"),
                attn_cell,
                delta_cell,
                style=row_style,
            )

    title = f"[bold #38bdf8]KV-HTOP[/] [dim](sort:{ctrl.sort_key})[/]"
    return Panel(tbl, title=title, border_style="#334155", box=box.ROUNDED, padding=(0, 0))


def _render_cow_and_whiskers(ctrl: KVTopController, width: int, height: int) -> Panel:
    f = ctrl.current_frame()
    lines: List[Text] = []

    # Compact CoWKVTree DAG
    for br in f.cow_branches[:3]:
        t = Text(no_wrap=True, overflow="ellipsis")
        prefix = "├─ " if br.parent else "● "
        st_col = (
            "#34d399" if br.status == "ACTIVE"
            else ("#38bdf8" if br.status == "FORKED" else ("#f43f5e" if br.status == "ROLLED_BACK" else "#94a3b8"))
        )
        t.append(prefix, style="#64748b")
        t.append(f"{br.id}:{br.label}", style="bold #e2e8f0" if br.status == "ACTIVE" else "#cbd5e1")
        t.append(f" [{br.status}]", style=st_col)
        lines.append(t)

    # Zone-1 chips (+KV_FIX, -KV_NOT, +IRQ_ACK)
    chip_line = Text(no_wrap=True, overflow="ellipsis")
    chip_line.append("Zone1: ", style="bold #94a3b8")
    if not f.zone1:
        chip_line.append("(none)", style="#64748b")
    else:
        for z in f.zone1[:3]:
            if z.kind == "+KV_FIX":
                col = "bold black on #34d399"
            elif z.kind == "+IRQ_ACK":
                col = "bold black on #22d3ee"
            else:
                col = "bold white on #dc2626"
            chip_line.append(f" {z.kind}:{z.label} ", style=col)
            chip_line.append(" ")
    lines.append(chip_line)

    if f.zone1_irq_state or f.critical_pause_ms > 0.0 or f.bg_micro_encode_ms > 0.0:
        irq_line = Text(no_wrap=True, overflow="ellipsis")
        irq_col = "#22d3ee" if f.zone1_irq_state == "IRQ_ACK" else ("#fbbf24" if f.zone1_irq_state in ("WAIT", "SPEC_FORK") else "#38bdf8")
        pause_ok = f.critical_pause_ms < 5.0
        irq_line.append("Z1-IRQ ", style=f"bold {irq_col}")
        irq_line.append(f"[{f.zone1_irq_state or 'IDLE'}] ", style=f"bold {irq_col}")
        irq_line.append(
            f"pause={f.critical_pause_ms:.3f}ms ({'<5ms' if pause_ok else '>=5ms'}) ",
            style="#34d399" if pause_ok else "bold #f43f5e",
        )
        irq_line.append(f"bg_enc={f.bg_micro_encode_ms:.1f}ms", style="#94a3b8")
        lines.append(irq_line)

    # Whisker Slots 1..4
    max_w = max(2, height - len(lines) - 2)
    for w in f.whiskers[: min(4, max_w)]:
        wt = Text(no_wrap=True, overflow="ellipsis")
        st_col = (
            "#34d399" if w.state in ("READY", "COMMITTED")
            else ("#fbbf24" if w.state in ("WAIT", "LISTEN") else "#64748b")
        )
        wt.append(f"W{w.slot} ", style="bold #a78bfa")
        wt.append(f"{w.state:<6} ", style=f"bold {st_col}")
        if w.wait_cond or w.listen_cond:
            wt.append(f"w:{w.wait_cond or '-'} l:{w.listen_cond or '-'} ", style="#94a3b8")
        if w.flip_us > 0:
            wt.append(f"({w.flip_us:.1f}µs) ", style="bold #34d399")
        if w.preview:
            wt.append(f"» {w.preview}", style="#e2e8f0")
        lines.append(wt)

    return Panel(
        Group(*lines),
        title="[bold #a78bfa]CoWKVTree & WHISKER[/]",
        border_style="#334155",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_strace_and_jev(ctrl: KVTopController, width: int, height: int) -> Panel:
    f = ctrl.current_frame()
    lines: List[Text] = []

    # Self-Jev S1/S2/S3 calibrated bars
    jev = f.self_jev
    dec_col = (
        "#34d399" if jev.decision == "PROCEED"
        else ("#f43f5e" if jev.decision == "BLOCK" else "#fbbf24")
    )
    bar_w = 5 if width < 55 else 8
    jev_line = Text(no_wrap=True, overflow="ellipsis")
    jev_line.append("Self-Jev ", style="bold #e2e8f0")
    jev_line.append(f"[{jev.decision}] ", style=f"bold {dec_col}")
    for lbl, val, col in (("S1", jev.s1, "#38bdf8"), ("S2", jev.s2, "#a78bfa"), ("S3", jev.s3, "#34d399")):
        jev_line.append(f"{lbl}:", style="#94a3b8")
        jev_line.append_text(_bar(val * 100.0, bar_w, col if val >= jev.threshold else "#f43f5e"))
        jev_line.append(f"{val:.2f} ", style="#cbd5e1")
    lines.append(jev_line)

    # Microsecond MMU opcode stream
    max_events = max(2, height - 4)
    cf = (getattr(ctrl, "client_filter", "all") or "all").strip().lower()
    strace_evs = f.strace
    if cf != "all":
        strace_evs = [ev for ev in f.strace if ev.detail.lower().startswith(f"{cf}:")]
    for ev in strace_evs[-max_events:]:
        if ev.op == "KV_GREP":
            st_col = "#38bdf8"
        elif ev.op == "KV_WAIT":
            st_col = "#fbbf24"
        elif ev.op == "IRQ_ACK":
            st_col = "#22d3ee"
        else:
            st_col = (
                "#f43f5e" if ev.status == "BLOCK"
                else ("#fbbf24" if ev.status == "WARN" else ("#a78bfa" if ev.status == "FORK" else "#34d399"))
            )
        et = Text(no_wrap=True, overflow="ellipsis")
        et.append(f"{ev.ts_us:7d}µs ", style="#64748b")
        et.append(f"{ev.op:<14} ", style=f"bold {st_col}")
        et.append(f"{ev.target:<7} ", style="#38bdf8")
        et.append(ev.detail, style="#cbd5e1")
        lines.append(et)

    return Panel(
        Group(*lines),
        title="[bold #34d399]KV-STRACE & SELF-JEV[/]",
        border_style="#334155",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_deref_inspector(ctrl: KVTopController, width: int, height: int) -> Panel:
    d = ctrl.selected_deref()
    lines: List[Text] = []

    meta = Text(no_wrap=True, overflow="ellipsis")
    meta.append(f"{d.page_id} ", style="bold #38bdf8")
    meta.append(f"{d.file_path}:{d.line_range}", style="bold #e2e8f0")
    meta.append(f" sha:{d.sha256[:10]}", style="#64748b")
    lines.append(meta)

    snr_line = Text(no_wrap=True, overflow="ellipsis")
    snr_line.append("HeadMem Sonar: ", style="#94a3b8")
    snr_col = "#f472b6" if d.sonar_snr >= 10000 else ("#fbbf24" if d.sonar_snr >= 1000 else "#34d399")
    snr_line.append(f"{d.sonar_snr:,.1f}x SNR", style=f"bold {snr_col}")
    lines.append(snr_line)

    # Snippet with highlighted tokens
    max_snip = max(1, height - 6)
    for raw_line in d.snippet.splitlines()[:max_snip]:
        st = Text(raw_line, style="#cbd5e1", no_wrap=True, overflow="ellipsis")
        for tok in d.highlight_tokens:
            if tok:
                st.highlight_words([tok], style="bold black on #fbbf24")
        lines.append(st)

    # W_U Logit-Lens top-5
    ll = Text(no_wrap=True, overflow="ellipsis")
    ll.append("W_U Top-5: ", style="bold #94a3b8")
    for tok, prob in d.logit_lens[:5]:
        ll.append(f"{tok}", style="bold #38bdf8")
        ll.append(f"({prob:.2f}) ", style="#94a3b8")
    lines.append(ll)

    return Panel(
        Group(*lines),
        title="[bold #fbbf24]DEREF INSPECTOR[/]",
        border_style="#334155",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_utility_mode(ctrl: KVTopController, width: int, height: int) -> Layout:
    has_spec = ctrl.active_speculation is not None
    fleet_bar = _render_fleet_ribbon(ctrl, width)
    bp_bar = _render_breakpoint_banner(ctrl, width)

    rows: List[Layout] = [Layout(name="header", size=1), Layout(name="ticker", size=1)]
    used_h = 3
    if fleet_bar is not None:
        rows.append(Layout(name="fleet", size=1))
        used_h += 1
    rows.append(Layout(name="deviance", size=1))
    used_h += 1
    if bp_bar is not None:
        rows.append(Layout(name="bp", size=1))
        used_h += 1
    if has_spec:
        rows.append(Layout(name="speculate", size=4))
        used_h += 4
    rows.append(Layout(name="body", ratio=1))
    rows.append(Layout(name="footer", size=1))

    root = Layout()
    root.split_column(*rows)
    body_h = max(8, height - used_h)

    top_h = body_h // 2
    bot_h = body_h - top_h
    left_w = width // 2
    right_w = width - left_w

    root["body"].split_column(
        Layout(name="top", ratio=1),
        Layout(name="bottom", ratio=1),
    )
    root["body"]["top"].split_row(
        Layout(name="htop", ratio=1),
        Layout(name="cow", ratio=1),
    )
    root["body"]["bottom"].split_row(
        Layout(name="strace", ratio=1),
        Layout(name="deref", ratio=1),
    )

    root["header"].update(_render_header(ctrl, width))
    root["ticker"].update(_render_savings_ticker(ctrl, width))
    if fleet_bar is not None:
        root["fleet"].update(fleet_bar)
    root["deviance"].update(_render_deviance_strip(ctrl, width))
    if bp_bar is not None:
        root["bp"].update(bp_bar)
    if has_spec:
        root["speculate"].update(_render_speculative_panel(ctrl, width))
    root["body"]["top"]["htop"].update(_render_kv_htop(ctrl, left_w, top_h))
    root["body"]["top"]["cow"].update(_render_cow_and_whiskers(ctrl, right_w, top_h))
    root["body"]["bottom"]["strace"].update(_render_strace_and_jev(ctrl, left_w, bot_h))
    root["body"]["bottom"]["deref"].update(_render_deref_inspector(ctrl, right_w, bot_h))
    root["footer"].update(_render_footer(ctrl, width))
    return root


# ---- MAX MODE (24-bit TrueColor Braille & Half-Block Visualizer) ----


def _render_braille_radar(ctrl: KVTopController, width: int, height: int) -> Panel:
    f = ctrl.current_frame()
    inner_w = max(16, width - 4)
    inner_h = max(6, height - 3)
    canvas = BrailleCanvas(inner_w, inner_h)

    cx = canvas.px_w // 2
    cy = canvas.px_h // 2

    # Subtle radar rings
    max_r = min(cx, cy) - 2
    if max_r >= 4:
        canvas.draw_circle(cx, cy, max_r, "#1e293b", filled=False)
        canvas.draw_circle(cx, cy, max_r * 0.55, "#1e293b", filled=False)

    # Decode cursor at center
    canvas.draw_circle(cx, cy, 2.2, "#f8fafc", filled=True)
    canvas.put_label(max(0, cx // 2 - 2), max(0, cy // 4), "DECODE", "#f8fafc")

    # Render each page orb + pulsing attention beams
    for p in f.pages:
        px = max(3, min(canvas.px_w - 4, int(p.x * (canvas.px_w - 6)) + 3))
        py = max(3, min(canvas.px_h - 4, int(p.y * (canvas.px_h - 6)) + 3))
        is_tainted = "TAINTED" in p.flags
        orb_col = "#f43f5e" if is_tainted else (p.color if p.live else "#475569")

        # Animated attention beam from decode cursor to spiking orbs
        if p.live and p.attn_pct >= 12.0:
            canvas.draw_line(
                cx,
                cy,
                px,
                py,
                color=orb_col,
                phase=f.step % 4,
                dashed=p.attn_pct < 30.0,
            )

        # Orb radius scales with attention
        radius = 1.6 + min(3.4, p.attn_pct / 18.0) if p.live else 1.2
        canvas.draw_circle(px, py, radius, orb_col, filled=p.live)

        # Pulsing red alarm rings if a TAINTED orb spikes!
        if is_tainted and p.attn_pct >= 15.0:
            pulse = 1.2 + (f.step % 3) * 1.1
            canvas.draw_circle(px, py, radius + pulse, "#ef4444", filled=False)
            canvas.draw_circle(px, py, radius + pulse + 1.8, "#fca5a5", filled=False)

        lbl_x = max(0, min(inner_w - 8, px // 2 - 2))
        lbl_y = max(0, min(inner_h - 1, py // 4 + 1))
        tag = f"{p.id}:{p.attn_pct:.0f}%"
        canvas.put_label(lbl_x, lbl_y, tag, orb_col)

    # Ghost markers for active CoW Speculative Shadow Diff
    if ctrl.active_speculation is not None:
        for sp in ctrl.active_speculation.shadow_frame.pages:
            da = ctrl.active_speculation.delta_attn.get(sp.id, 0.0)
            if abs(da) >= 1.0:
                spx = max(3, min(canvas.px_w - 4, int(sp.x * (canvas.px_w - 6)) + 3))
                spy = max(3, min(canvas.px_h - 4, int(sp.y * (canvas.px_h - 6)) + 3))
                ghost_r = 1.6 + min(3.4, sp.attn_pct / 18.0) if sp.live else 1.2
                canvas.draw_circle(spx, spy, ghost_r + 1.5, "#f59e0b", filled=False)
                gx = max(0, min(inner_w - 6, spx // 2 - 2))
                gy = max(0, min(inner_h - 1, spy // 4 - 1))
                canvas.put_label(gx, gy, f"◌{da:+.0f}%", "#f59e0b")

    title = "[bold #38bdf8]2D BRAILLE LATENT-SPACE RADAR[/] [dim](Q·K^T beams)[/]"
    border = "#dc2626" if f.taint_status == "ALERT" else "#38bdf8"
    return Panel(canvas.render(), title=title, border_style=border, box=box.ROUNDED, padding=(0, 1))


def _render_sonar_panel(ctrl: KVTopController, width: int, height: int) -> Panel:
    f = ctrl.current_frame()
    inner_w = max(14, width - 4)
    inner_h = max(4, height - 4)
    wf = render_sonar_waterfall(ctrl.sonar_history, inner_w, inner_h)
    peak_snr = max((p.sonar_snr for p in f.pages), default=1.0)
    caption = Text(no_wrap=True, overflow="ellipsis")
    caption.append("L0 ──── Global Layers ──── L15  ", style="#94a3b8")
    caption.append(f"Peak SNR: {peak_snr:,.1f}x", style="bold #f472b6" if peak_snr >= 10000 else "bold #34d399")
    return Panel(
        Group(wf, caption),
        title="[bold #f472b6]HEADMEM SONAR WATERFALL[/]",
        border_style="#334155",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_ecg_and_oom(ctrl: KVTopController, width: int, height: int) -> Panel:
    f = ctrl.current_frame()
    inner_w = max(14, width - 4)
    ecg_h = max(3, height - 6)
    ecg = render_g1_ecg(ctrl.g1_history, inner_w, ecg_h)

    # 3-bit KV vs BF16 OOM meter
    ratio = (f.vram_gib / max(0.01, f.bf16_vram_gib)) * 100.0
    savings = f.bf16_vram_gib / max(0.01, f.vram_gib)
    bar_w = max(8, min(28, inner_w - 28))
    meter = Text(no_wrap=True, overflow="ellipsis")
    meter.append("3-bit KV ", style="bold #34d399")
    meter.append_text(_bar(ratio, bar_w, "#34d399", "#ef4444"))
    meter.append(f" {f.vram_gib:.2f}G vs BF16 {f.bf16_vram_gib:.1f}G ({savings:.1f}x)", style="#e2e8f0")

    g1_line = Text(no_wrap=True, overflow="ellipsis")
    g1_line.append(f"G1 Active: {f.g1_pct:4.1f}% [{f.tier}]", style=f"bold {_tier_color(f.tier)}")
    g1_line.append(f"  Leak: {f.leak_mib:.4f} MiB", style="#34d399" if f.leak_mib == 0 else "bold #f43f5e")

    return Panel(
        Group(ecg, g1_line, meter),
        title="[bold #34d399]G1 AWAKENING ECG & 3-BIT OOM METER[/]",
        border_style="#334155",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_token_stream_panel(ctrl: KVTopController, width: int, height: int) -> Panel:
    f = ctrl.current_frame()
    stream = Text()
    for tok in f.token_stream:
        stream.append(tok.text, style=Style(color=tok.color, bold=True))

    legend = Text(no_wrap=True, overflow="ellipsis")
    legend.append("Orbs: ", style="#94a3b8")
    for p in f.pages[:5]:
        col = p.color if p.live else "#64748b"
        legend.append(f"●{p.id}:{p.slab.split('.')[0]} ", style=col)

    d = ctrl.selected_deref()
    deref_line = Text(no_wrap=True, overflow="ellipsis")
    deref_line.append("DEREF ", style="bold #fbbf24")
    deref_line.append(f"{d.page_id} -> {d.file_path}:{d.line_range}", style="#e2e8f0")

    note_line = Text(no_wrap=True, overflow="ellipsis")
    if f.event_note:
        note_line.append("▸ " + f.event_note, style="italic #38bdf8")

    return Panel(
        Group(stream, Text(""), legend, deref_line, note_line),
        title="[bold #fbbf24]DEREF-ATTRIBUTED TOKEN STREAM[/]",
        border_style="#334155",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def _render_max_mode(ctrl: KVTopController, width: int, height: int) -> Layout:
    has_spec = ctrl.active_speculation is not None
    fleet_bar = _render_fleet_ribbon(ctrl, width)
    bp_bar = _render_breakpoint_banner(ctrl, width)

    rows: List[Layout] = [Layout(name="header", size=1), Layout(name="ticker", size=1)]
    used_h = 3
    if fleet_bar is not None:
        rows.append(Layout(name="fleet", size=1))
        used_h += 1
    rows.append(Layout(name="deviance", size=1))
    used_h += 1
    if bp_bar is not None:
        rows.append(Layout(name="bp", size=1))
        used_h += 1
    if has_spec:
        rows.append(Layout(name="speculate", size=4))
        used_h += 4
    rows.append(Layout(name="body", ratio=1))
    rows.append(Layout(name="footer", size=1))

    root = Layout()
    root.split_column(*rows)
    body_h = max(10, height - used_h)

    top_h = int(body_h * 0.56)
    bot_h = body_h - top_h
    left_w = width // 2
    right_w = width - left_w

    root["body"].split_column(
        Layout(name="top", ratio=56),
        Layout(name="bottom", ratio=44),
    )
    root["body"]["top"].split_row(
        Layout(name="radar", ratio=1),
        Layout(name="sonar", ratio=1),
    )
    root["body"]["bottom"].split_row(
        Layout(name="ecg", ratio=1),
        Layout(name="tokens", ratio=1),
    )

    root["header"].update(_render_header(ctrl, width))
    root["ticker"].update(_render_savings_ticker(ctrl, width))
    if fleet_bar is not None:
        root["fleet"].update(fleet_bar)
    root["deviance"].update(_render_deviance_strip(ctrl, width))
    if bp_bar is not None:
        root["bp"].update(bp_bar)
    if has_spec:
        root["speculate"].update(_render_speculative_panel(ctrl, width))
    root["body"]["top"]["radar"].update(_render_braille_radar(ctrl, left_w, top_h))
    root["body"]["top"]["sonar"].update(_render_sonar_panel(ctrl, right_w, top_h))
    root["body"]["bottom"]["ecg"].update(_render_ecg_and_oom(ctrl, left_w, bot_h))
    root["body"]["bottom"]["tokens"].update(_render_token_stream_panel(ctrl, right_w, bot_h))
    root["footer"].update(_render_footer(ctrl, width))
    return root


def render_frame(ctrl: KVTopController, width: int = 120, height: int = 36) -> RenderableType:
    """Render current controller state (or active overlay) in Utility or Max Mode."""
    if ctrl.active_overlay == "cheatsheet":
        return _render_cheatsheet_overlay(ctrl, width, height)
    if ctrl.active_overlay == "demo_menu":
        return _render_demo_menu_overlay(ctrl, width, height)
    if ctrl.active_overlay == "cartridges":
        return _render_cartridge_explorer_overlay(ctrl, width, height)
    if ctrl.active_overlay == "workshop":
        return _render_workshop_overlay(ctrl, width, height)
    if ctrl.active_overlay == "trends":
        return _render_trends_overlay(ctrl, width, height)
    if ctrl.active_overlay == "frame_delta":
        return _render_frame_delta_overlay(ctrl, width, height)
    if ctrl.mode == "max":
        return _render_max_mode(ctrl, width, height)
    return _render_utility_mode(ctrl, width, height)
