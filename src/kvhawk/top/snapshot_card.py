"""Self-contained dark-mode HTML/SVG visual snapshot card exporter (`E` hotkey / `--export-card`)."""

from __future__ import annotations

import datetime
import html
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

SPARKLINE_BLOCKS = "▁▂▃▄▅▆▇█"
SPARKLINE_ASCII = " ._-:=+*#"
_SPARKLINE_UNICODE_TO_ASCII = str.maketrans(SPARKLINE_BLOCKS, "._-:=+*#")


def can_encode_text(text: str, *, stream: Any = None, encoding: str | None = None) -> bool:
    """Return True iff `text` can be strictly encoded with the target stream/encoding."""
    enc = encoding
    if not enc:
        target = stream if stream is not None else sys.stdout
        enc = getattr(target, "encoding", None)
        if not enc:
            enc = os.environ.get("PYTHONIOENCODING", "").split(":")[0].strip() or sys.getpreferredencoding(False) or "utf-8"
    try:
        text.encode(enc, errors="strict")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def sparkline_to_ascii(sparkline: str) -> str:
    """Convert Unicode block sparklines (`▁▂▃▄▅▆▇█`) to ASCII equivalents (` ._-:=+*#`)."""
    return str(sparkline).translate(_SPARKLINE_UNICODE_TO_ASCII)


def render_unicode_sparkline(
    values: Sequence[int | float],
    *,
    ascii_fallback: bool = False,
    stream: Any = None,
    encoding: str | None = None,
) -> str:
    """Render an 8-level Unicode block sparkline (`▁▂▃▄▅▆▇█`), falling back to ASCII when requested or unencodable."""
    vals = [max(0.0, float(v)) for v in values]
    if not vals:
        return ""
    use_ascii = bool(ascii_fallback)
    if not use_ascii and (stream is not None or encoding is not None):
        use_ascii = not can_encode_text(SPARKLINE_BLOCKS, stream=stream, encoding=encoding)
    palette = SPARKLINE_ASCII[1:] if use_ascii else SPARKLINE_BLOCKS
    hi = max(vals)
    if hi <= 0.0:
        return palette[0] * len(vals)
    chars: List[str] = []
    for v in vals:
        if v <= 0.0:
            chars.append(" " if use_ascii else palette[0])
        else:
            idx = int(round((v / hi) * (len(palette) - 1)))
            chars.append(palette[max(1, min(len(palette) - 1, idx))])
    return "".join(chars)

from .attach import (
    DEFAULT_CALIBRATION_FACTOR,
    SONNET_USD_PER_1M,
    format_savings_ticker,
    format_tokens_compact,
    resolve_dogfood_path,
)

if TYPE_CHECKING:
    from .controller import KVTopController


def default_card_dir() -> Path:
    """Return `/tmp/kvhawk_cards` on POSIX (or OS temp dir equivalent)."""
    return Path(tempfile.gettempdir()) / "kvhawk_cards"


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _build_attention_svg(ctrl: "KVTopController") -> str:
    pages = ctrl.sorted_pages()[:8]
    row_h = 28
    pad_top = 28
    height = max(90, pad_top + max(1, len(pages)) * row_h + 14)
    width = 560
    bar_x = 185
    bar_max_w = 275

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="KV Page Attention Heatbars">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#090e17" stroke="#1e293b"/>',
        '<text x="14" y="19" fill="#94a3b8" font-size="11" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-weight="700">'
        'ATTENTION HEATBARS (LIVE KV PAGES)</text>',
    ]

    if not pages:
        parts.append(
            '<text x="14" y="54" fill="#64748b" font-size="12" font-family="ui-monospace,Menlo,monospace">'
            '(no KV pages mounted)</text>'
        )
    else:
        for idx, p in enumerate(pages):
            y = pad_top + idx * row_h
            is_tainted = "TAINTED" in p.flags
            fill = "#f43f5e" if is_tainted else (p.color if p.live else "#475569")
            clamped = max(0.0, min(100.0, p.attn_pct))
            fill_w = max(2.0 if clamped > 0 else 0.0, (clamped / 100.0) * bar_max_w)
            lbl = f"{p.id} {p.slab[:18]}"
            tag_col = "#fca5a5" if is_tainted else ("#e2e8f0" if p.live else "#64748b")
            parts.append(
                f'<text x="14" y="{y + 17}" fill="{tag_col}" font-size="11.5" '
                f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{_esc(lbl)}</text>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{y + 5}" width="{bar_max_w}" height="15" rx="4" fill="#1e293b"/>'
            )
            if fill_w > 0:
                parts.append(
                    f'<rect x="{bar_x}" y="{y + 5}" width="{fill_w:.1f}" height="15" rx="4" fill="{_esc(fill)}"/>'
                )
            stat = f"{p.attn_pct:4.1f}%  d={p.bisect_delta:+.2f}"
            if is_tainted:
                stat += " [TAINT]"
            elif not p.live:
                stat += " [PARK]"
            parts.append(
                f'<text x="{bar_x + bar_max_w + 10}" y="{y + 17}" fill="{tag_col}" font-size="11" '
                f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{_esc(stat)}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def _build_self_jev_svg(ctrl: "KVTopController") -> str:
    f = ctrl.current_frame()
    jev = f.self_jev
    width = 360
    height = 148
    bar_x = 122
    bar_w = 170
    thresh_x = bar_x + max(0.0, min(1.0, jev.threshold)) * bar_w

    dec_bg = "#14532d" if jev.decision == "PROCEED" else ("#7f1d1d" if jev.decision == "BLOCK" else "#78350f")
    dec_fg = "#86efac" if jev.decision == "PROCEED" else ("#fca5a5" if jev.decision == "BLOCK" else "#fde68a")

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="Self-Jev Confidence Gauge">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#090e17" stroke="#1e293b"/>',
        '<text x="14" y="21" fill="#94a3b8" font-size="11" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-weight="700">'
        'SELF-JEV GATE GAUGE</text>',
        f'<rect x="258" y="8" width="88" height="20" rx="10" fill="{dec_bg}"/>',
        f'<text x="302" y="21" text-anchor="middle" fill="{dec_fg}" font-size="10.5" font-weight="700" '
        f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{_esc(jev.decision)}</text>',
    ]

    metrics = (
        ("S1 Evidence", jev.s1, "#38bdf8"),
        ("S2 Coherence", jev.s2, "#a78bfa"),
        ("S3 Safety", jev.s3, "#34d399"),
    )
    for idx, (label, val, base_col) in enumerate(metrics):
        y = 44 + idx * 30
        clamped = max(0.0, min(1.0, val))
        fill_col = base_col if clamped >= jev.threshold else "#f43f5e"
        w = clamped * bar_w
        parts.append(
            f'<text x="14" y="{y + 13}" fill="#cbd5e1" font-size="11" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{_esc(label)}</text>'
        )
        parts.append(f'<rect x="{bar_x}" y="{y + 2}" width="{bar_w}" height="14" rx="4" fill="#1e293b"/>')
        if w > 0:
            parts.append(f'<rect x="{bar_x}" y="{y + 2}" width="{w:.1f}" height="14" rx="4" fill="{fill_col}"/>')
        parts.append(
            f'<text x="{bar_x + bar_w + 10}" y="{y + 13}" fill="#e2e8f0" font-size="11" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{clamped:.2f}</text>'
        )

    parts.append(
        f'<line x1="{thresh_x:.1f}" y1="38" x2="{thresh_x:.1f}" y2="128" '
        f'stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="3,2"/>'
    )
    parts.append(
        f'<text x="{thresh_x:.1f}" y="140" text-anchor="middle" fill="#fbbf24" font-size="9.5" '
        f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">th={jev.threshold:.2f}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_snapshot_card_html(ctrl: "KVTopController") -> str:
    """Render a self-contained dark-mode HTML/SVG share card with zero external CDN links."""
    f = ctrl.current_frame()
    dev = ctrl.current_deviance()
    ticker = ctrl.get_header_ticker_stats()
    deref = ctrl.selected_deref()
    attn_svg = _build_attention_svg(ctrl)
    jev_svg = _build_self_jev_svg(ctrl)

    strace_rows: List[str] = []
    for ev in f.strace[-6:]:
        st_cls = (
            "st-block" if ev.status == "BLOCK"
            else ("st-warn" if ev.status == "WARN" else ("st-fork" if ev.status == "FORK" else "st-ok"))
        )
        strace_rows.append(
            "<tr>"
            f'<td class="muted">{ev.ts_us}us</td>'
            f'<td class="{st_cls}"><strong>{_esc(ev.op)}</strong></td>'
            f'<td class="accent">{_esc(ev.target)}</td>'
            f'<td>{_esc(ev.detail)}</td>'
            f'<td class="{st_cls}">{_esc(ev.status)}</td>'
            "</tr>"
        )
    if not strace_rows:
        strace_rows.append('<tr><td colspan="5" class="muted">(no strace events recorded)</td></tr>')

    taint_badge_cls = "badge-alert" if f.taint_status == "ALERT" else ("badge-warn" if f.taint_status == "BLOCKED" else "badge-ok")
    gen_ts = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>KVHawk-Top Snapshot Card - Step #{f.step}</title>
<style>
  :root {{
    --bg: #070b14;
    --card: #0f172a;
    --panel: #090e17;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f43f5e;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  .card {{
    max-width: 980px;
    margin: 0 auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
  }}
  .hdr {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 14px 18px;
    background: #0b1220;
    border-bottom: 1px solid var(--border);
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    font-weight: 700;
  }}
  .pill {{
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    border: 1px solid var(--border);
    background: var(--panel);
  }}
  .pill-brand {{ background: var(--cyan); color: #020617; border-color: var(--cyan); }}
  .badge-ok {{ color: var(--green); border-color: #14532d; background: #052e16; }}
  .badge-warn {{ color: var(--amber); border-color: #78350f; background: #451a03; }}
  .badge-alert {{ color: #fecaca; border-color: #991b1b; background: #7f1d1d; }}
  .ticker {{
    padding: 9px 18px;
    background: #08101c;
    border-bottom: 1px solid var(--border);
    color: var(--green);
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 1.4fr 1fr;
    gap: 14px;
    padding: 16px 18px;
  }}
  @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .box {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .box h2 {{
    margin: 0 0 10px 0;
    font-size: 11px;
    letter-spacing: 0.8px;
    color: var(--muted);
    text-transform: uppercase;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
  }}
  td {{
    padding: 4px 6px;
    border-bottom: 1px dashed #162032;
    vertical-align: top;
  }}
  .muted {{ color: var(--muted); }}
  .accent {{ color: var(--cyan); }}
  .st-ok {{ color: var(--green); }}
  .st-warn {{ color: var(--amber); }}
  .st-block {{ color: var(--red); }}
  .st-fork {{ color: var(--purple); }}
  .deref-pre {{
    margin: 8px 0 0 0;
    padding: 9px 10px;
    background: #05080f;
    border: 1px solid #162032;
    border-radius: 6px;
    font-size: 11px;
    color: #cbd5e1;
    overflow-x: auto;
    white-space: pre-wrap;
  }}
  .ftr {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    padding: 11px 18px;
    background: #0b1220;
    border-top: 1px solid var(--border);
    font-size: 11px;
    color: var(--muted);
  }}
  .ftr a {{ color: var(--cyan); text-decoration: none; }}
</style>
</head>
<body>
  <div class="card">
    <div class="hdr">
      <div class="brand">
        <span class="pill pill-brand">KVHAWK-TOP</span>
        <span>{_esc(f.model)}</span>
        <span class="pill">{_esc(f.tier)} G1:{f.g1_pct:.1f}%</span>
        <span class="pill">Pages:{f.live_page_count()}/8</span>
        <span class="pill">{f.vram_gib:.2f}G / {f.bf16_vram_gib:.1f}G BF16 (leak:{f.leak_mib:.4f}MiB)</span>
      </div>
      <div class="brand">
        <span class="pill {taint_badge_cls}">TAINT: {_esc(f.taint_status)}</span>
        <span class="pill">DEV: {_esc(dev.severity)} ({dev.deviance_score:.2f})</span>
        <span class="pill">STEP #{f.step}</span>
      </div>
    </div>

    <div class="ticker">{_esc(ticker["line"])}</div>

    <div class="grid">
      <div>{attn_svg}</div>
      <div>{jev_svg}</div>
    </div>

    <div class="grid" style="padding-top:0;">
      <div class="box">
        <h2>KV-STRACE MICROSECOND OPCODE STREAM</h2>
        <table>
          <tbody>
            {''.join(strace_rows)}
          </tbody>
        </table>
      </div>
      <div class="box">
        <h2>DEREF TARGET &amp; SONAR ATTRIBUTION</h2>
        <div style="font-size:11.5px;">
          <span class="accent"><strong>{_esc(deref.page_id)}</strong></span>
          <span>{_esc(deref.file_path)}:{_esc(deref.line_range)}</span>
          <span class="muted"> | Sonar {deref.sonar_snr:,.1f}x SNR</span>
        </div>
        <pre class="deref-pre">{_esc(deref.snippet)}</pre>
      </div>
    </div>

    <div class="ftr">
      <span>Generated {gen_ts} | Source: {_esc(ctrl.source_mode)} | ZERO_TORCH_OK</span>
      <span><a href="https://github.com/barrhawk/kvhawk">github.com/barrhawk/kvhawk</a> (Discussions #2)</span>
    </div>
  </div>
</body>
</html>
"""


def export_snapshot_card(
    ctrl: "KVTopController",
    out_path: Optional[Path | str] = None,
    card_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Write a self-contained dark-mode HTML/SVG share card and return metadata."""
    frame = ctrl.current_frame()
    if out_path is not None:
        dest = Path(out_path)
    else:
        base_dir = Path(card_dir) if card_dir is not None else default_card_dir()
        dest = base_dir / f"kvhawk_step{frame.step}.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_snapshot_card_html(ctrl)
    dest.write_text(html_text, encoding="utf-8")
    return {
        "ok": True,
        "step": frame.step,
        "path": str(dest),
        "bytes": len(html_text.encode("utf-8")),
    }


def _parse_event_date(ts_val: Any) -> Optional[datetime.date]:
    if not isinstance(ts_val, str):
        return None
    raw = ts_val.strip()
    if len(raw) < 10:
        return None
    try:
        return datetime.date.fromisoformat(raw[:10])
    except ValueError:
        return None


def summarize_weekly_dogfood(
    dogfood_path: Optional[Path | str] = None,
    days: int = 7,
    calibration_factor: float = DEFAULT_CALIBRATION_FACTOR,
) -> Dict[str, Any]:
    """Summarize last `days` days + lifetime savings from `dogfood.jsonl`."""
    path = resolve_dogfood_path(dogfood_path)
    factor = max(0.0, float(calibration_factor))
    n_days = max(1, min(31, int(days)))
    events: List[Dict[str, Any]] = []
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        events.append(obj)
        except OSError:
            events = []

    parsed_dates = [d for d in (_parse_event_date(ev.get("ts")) for ev in events) if d is not None]
    anchor_date = max(parsed_dates) if parsed_dates else datetime.datetime.now(datetime.timezone.utc).date()
    window_dates = [anchor_date - datetime.timedelta(days=i) for i in range(n_days - 1, -1, -1)]
    window_set = set(window_dates)
    prev_window_set = {anchor_date - datetime.timedelta(days=i) for i in range((2 * n_days) - 1, n_days - 1, -1)}
    bucket_map: Dict[datetime.date, Dict[str, Any]] = {
        d: {"date": d.isoformat(), "calls": 0, "raw_tokens_saved": 0, "calibrated_tokens_saved": 0}
        for d in window_dates
    }

    total_calls = 0
    weekly_calls = 0
    prev_weekly_calls = 0
    total_raw = 0
    total_explicit = 0
    weekly_raw = 0
    weekly_explicit = 0
    prev_weekly_raw = 0
    prev_weekly_explicit = 0
    latencies: List[float] = []
    by_cmd: Dict[str, int] = {}
    by_source: Dict[str, int] = {}
    tainted_events = 0

    for ev in events:
        total_calls += 1
        cmd = str(ev.get("cmd") or ev.get("tool") or "unknown")
        by_cmd[cmd] = by_cmd.get(cmd, 0) + 1
        src = str(ev.get("source") or "cli")
        by_source[src] = by_source.get(src, 0) + 1
        if bool(ev.get("taint") or ev.get("tainted") or ev.get("taint_flag")):
            tainted_events += 1
        if ev.get("elapsed_ms") is not None:
            try:
                latencies.append(max(0.0, float(ev["elapsed_ms"])))
            except (TypeError, ValueError):
                pass

        brief_t = max(0, int(ev.get("brief_toks") or 0))
        full_t = max(0, int(ev.get("full_toks") or 0))
        ev_raw = max(0, full_t - brief_t) if (full_t > 0 or brief_t > 0) else 0
        ev_exp = max(0, int(ev.get("tokens_saved") or 0)) if (full_t == 0 and brief_t == 0 and ev.get("tokens_saved") is not None) else 0
        total_raw += ev_raw
        total_explicit += ev_exp

        ev_date = _parse_event_date(ev.get("ts")) or anchor_date
        if ev_date in window_set:
            weekly_calls += 1
            weekly_raw += ev_raw
            weekly_explicit += ev_exp
            b = bucket_map[ev_date]
            b["calls"] += 1
            b["raw_tokens_saved"] += ev_raw + ev_exp
            b["calibrated_tokens_saved"] += int(round(ev_raw * factor)) + ev_exp
        elif ev_date in prev_window_set:
            prev_weekly_calls += 1
            prev_weekly_raw += ev_raw
            prev_weekly_explicit += ev_exp

    cal_total = int(round(total_raw * factor)) + total_explicit
    cal_weekly = int(round(weekly_raw * factor)) + weekly_explicit
    cal_prev_weekly = int(round(prev_weekly_raw * factor)) + prev_weekly_explicit
    weekly_delta_tokens = cal_weekly - cal_prev_weekly
    if cal_prev_weekly > 0:
        weekly_delta_pct: Optional[float] = round(((cal_weekly - cal_prev_weekly) / float(cal_prev_weekly)) * 100.0, 1)
    else:
        weekly_delta_pct = None
    delta_sign = "+" if weekly_delta_tokens >= 0 else "-"
    delta_compact = format_tokens_compact(abs(weekly_delta_tokens))
    if weekly_delta_pct is not None:
        weekly_delta_label = f"{delta_sign}{delta_compact} tok ({weekly_delta_pct:+.1f}% vs prev {n_days}d)"
    else:
        weekly_delta_label = f"{delta_sign}{delta_compact} tok ({n_days}d)"
    latencies.sort()
    p50_ms = round(latencies[int(0.50 * (len(latencies) - 1))], 2) if latencies else 0.0
    p95_ms = round(latencies[min(len(latencies) - 1, int(math.ceil(0.95 * (len(latencies) - 1))))], 2) if latencies else 0.0

    usd_sonnet = round((cal_weekly / 1_000_000.0) * SONNET_USD_PER_1M, 4)
    usd_opus = round((cal_weekly / 1_000_000.0) * 15.0, 4)
    usd_codex = round((cal_weekly / 1_000_000.0) * 2.5, 4)
    usd_total_sonnet = round((cal_total / 1_000_000.0) * SONNET_USD_PER_1M, 4)

    daily_list = [bucket_map[d] for d in window_dates]
    for item in daily_list:
        item["usd_saved_sonnet"] = round((item["calibrated_tokens_saved"] / 1_000_000.0) * SONNET_USD_PER_1M, 4)
    sparkline = render_unicode_sparkline([item["calibrated_tokens_saved"] for item in daily_list])

    return {
        "schema": "kvhawk.weekly_savings_card/v1",
        "log_path": str(path),
        "window_start": window_dates[0].isoformat(),
        "window_end": window_dates[-1].isoformat(),
        "days": n_days,
        "total_calls": total_calls,
        "weekly_calls": weekly_calls,
        "prev_weekly_calls": prev_weekly_calls,
        "raw_tokens_saved": total_raw + total_explicit,
        "calibrated_tokens_saved": cal_total,
        "weekly_raw_tokens_saved": weekly_raw + weekly_explicit,
        "weekly_calibrated_tokens_saved": cal_weekly,
        "prev_weekly_calibrated_tokens_saved": cal_prev_weekly,
        "weekly_delta_tokens": weekly_delta_tokens,
        "weekly_delta_pct": weekly_delta_pct,
        "weekly_delta_label": weekly_delta_label,
        "sparkline": sparkline,
        "calibration_factor": factor,
        "usd_saved_sonnet": usd_sonnet,
        "usd_saved_opus": usd_opus,
        "usd_saved_codex": usd_codex,
        "total_usd_saved_sonnet": usd_total_sonnet,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "tainted_events": tainted_events,
        "by_cmd": dict(sorted(by_cmd.items(), key=lambda kv: (-kv[1], kv[0]))[:6]),
        "by_source": dict(sorted(by_source.items(), key=lambda kv: (-kv[1], kv[0]))[:6]),
        "daily_buckets": daily_list,
    }


def _build_weekly_bars_svg(daily_buckets: List[Dict[str, Any]]) -> str:
    width = 620
    height = 190
    pad_left = 44
    pad_right = 20
    pad_top = 34
    pad_bottom = 36
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    n = max(1, len(daily_buckets))
    max_tok = max([int(b.get("calibrated_tokens_saved", 0)) for b in daily_buckets] + [1])
    slot_w = plot_w / float(n)
    bar_w = max(18.0, min(52.0, slot_w * 0.56))

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="Weekly Token Savings Chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#090e17" stroke="#1e293b"/>',
        '<text x="16" y="21" fill="#94a3b8" font-size="11" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-weight="700">'
        'WEEKLY TOKEN SAVINGS (7-DAY DAILY CALIBRATED TOKENS)</text>',
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{width - pad_right}" y2="{pad_top + plot_h}" stroke="#1e293b" stroke-width="1"/>',
    ]

    for idx, b in enumerate(daily_buckets):
        toks = max(0, int(b.get("calibrated_tokens_saved", 0)))
        calls = max(0, int(b.get("calls", 0)))
        frac = toks / float(max_tok) if max_tok > 0 else 0.0
        bh = max(3.0 if toks > 0 else 1.5, frac * plot_h)
        cx = pad_left + idx * slot_w + slot_w / 2.0
        bx = cx - bar_w / 2.0
        by = pad_top + plot_h - bh
        fill = "#34d399" if toks > 0 else "#1e293b"
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{fill}"/>')
        lbl_top = format_tokens_compact(toks) if toks > 0 else "0"
        parts.append(
            f'<text x="{cx:.1f}" y="{max(pad_top + 8, by - 5):.1f}" text-anchor="middle" fill="#cbd5e1" '
            f'font-size="10" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{_esc(lbl_top)}</text>'
        )
        day_lbl = str(b.get("date", ""))[5:]  # MM-DD
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_top + plot_h + 15}" text-anchor="middle" fill="#94a3b8" '
            f'font-size="10" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{_esc(day_lbl)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_top + plot_h + 27}" text-anchor="middle" fill="#64748b" '
            f'font-size="9" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{calls}c</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def render_weekly_savings_card_html(
    summary: Optional[Dict[str, Any]] = None,
    *,
    dogfood_path: Optional[Path | str] = None,
    repo_label: Optional[str] = None,
) -> str:
    """Render a self-contained dark-mode HTML/SVG Weekly Savings Card with zero external CDN links."""
    s = summary if summary is not None else summarize_weekly_dogfood(dogfood_path=dogfood_path)
    svg_chart = _build_weekly_bars_svg(list(s.get("daily_buckets") or []))
    wk_toks = int(s.get("weekly_calibrated_tokens_saved", 0))
    tot_toks = int(s.get("calibrated_tokens_saved", 0))
    usd_sonnet = float(s.get("usd_saved_sonnet", 0.0))
    usd_opus = float(s.get("usd_saved_opus", 0.0))
    usd_codex = float(s.get("usd_saved_codex", 0.0))
    sparkline = str(s.get("sparkline") or render_unicode_sparkline([b.get("calibrated_tokens_saved", 0) for b in (s.get("daily_buckets") or [])]))
    delta_lbl = str(s.get("weekly_delta_label") or "")
    ticker_line = format_savings_ticker(wk_toks, usd_sonnet, int(s.get("tainted_events", 0)), "OK")
    if sparkline:
        ticker_line = f"{ticker_line} | {int(s.get('days', 7))}D: {sparkline} ({delta_lbl})"
    gen_ts = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())

    cmd_rows = "".join(
        f'<tr><td class="accent">{_esc(k)}</td><td style="text-align:right">{int(v)} calls</td></tr>'
        for k, v in (s.get("by_cmd") or {}).items()
    ) or '<tr><td colspan="2" class="muted">(no tool calls recorded yet)</td></tr>'

    src_rows = "".join(
        f'<tr><td class="st-ok">{_esc(k)}</td><td style="text-align:right">{int(v)} calls</td></tr>'
        for k, v in (s.get("by_source") or {}).items()
    ) or '<tr><td colspan="2" class="muted">(no client sources yet)</td></tr>'

    scope_txt = f"Repo: {repo_label}" if repo_label else f"Window: {s.get('window_start')} .. {s.get('window_end')}"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>KVHawk Weekly Savings Card ({_esc(s.get('window_start'))} .. {_esc(s.get('window_end'))})</title>
<style>
  :root {{
    --bg: #070b14;
    --card: #0f172a;
    --panel: #090e17;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  .card {{
    max-width: 920px;
    margin: 0 auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
  }}
  .hdr {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 14px 18px;
    background: #0b1220;
    border-bottom: 1px solid var(--border);
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; font-size: 13px; font-weight: 700; }}
  .pill {{ padding: 3px 9px; border-radius: 6px; font-size: 11px; font-weight: 700; border: 1px solid var(--border); background: var(--panel); }}
  .pill-brand {{ background: var(--cyan); color: #020617; border-color: var(--cyan); }}
  .pill-green {{ color: var(--green); border-color: #14532d; background: #052e16; }}
  .ticker {{ padding: 9px 18px; background: #08101c; border-bottom: 1px solid var(--border); color: var(--green); font-size: 12.5px; font-weight: 700; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; padding: 16px 18px 0 18px; }}
  @media (max-width: 760px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .kpi .lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }}
  .kpi .val {{ margin-top: 6px; font-size: 20px; font-weight: 700; color: var(--text); }}
  .kpi .sub {{ margin-top: 4px; font-size: 11px; color: var(--muted); }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; padding: 16px 18px; }}
  @media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .box h2 {{ margin: 0 0 10px 0; font-size: 11px; letter-spacing: 0.8px; color: var(--muted); text-transform: uppercase; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  td {{ padding: 4px 6px; border-bottom: 1px dashed #162032; }}
  .muted {{ color: var(--muted); }}
  .accent {{ color: var(--cyan); }}
  .st-ok {{ color: var(--green); }}
  .ftr {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; padding: 11px 18px; background: #0b1220; border-top: 1px solid var(--border); font-size: 11px; color: var(--muted); }}
  .ftr a {{ color: var(--cyan); text-decoration: none; }}
</style>
</head>
<body>
  <div class="card">
    <div class="hdr">
      <div class="brand">
        <span class="pill pill-brand">KVHAWK WEEKLY SAVINGS CARD</span>
        <span class="muted">{_esc(scope_txt)}</span>
      </div>
      <div class="brand">
        <span class="pill pill-green">{int(s.get('weekly_calls', 0))} CALLS (7D)</span>
        <span class="pill">p50: {float(s.get('p50_ms', 0.0)):.1f}ms | p95: {float(s.get('p95_ms', 0.0)):.1f}ms</span>
      </div>
    </div>

    <div class="ticker">{_esc(ticker_line)}</div>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">7D Tokens Saved</div>
        <div class="val" style="color:var(--green)">{_esc(format_tokens_compact(wk_toks))}</div>
        <div class="sub">{_esc(sparkline)} {_esc(delta_lbl)} | Life: {_esc(format_tokens_compact(tot_toks))}</div>
      </div>
      <div class="kpi">
        <div class="lbl">Sonnet $3/1M Saved</div>
        <div class="val" style="color:var(--cyan)">${usd_sonnet:.2f}</div>
        <div class="sub">Opus $15/1M: ${usd_opus:.2f}</div>
      </div>
      <div class="kpi">
        <div class="lbl">Codex / Gemini $2.50/1M</div>
        <div class="val" style="color:var(--amber)">${usd_codex:.2f}</div>
        <div class="sub">Lifetime Sonnet: ${float(s.get('total_usd_saved_sonnet', 0.0)):.2f}</div>
      </div>
      <div class="kpi">
        <div class="lbl">Total KV Calls</div>
        <div class="val" style="color:var(--purple)">{int(s.get('total_calls', 0))}</div>
        <div class="sub">Tainted blocked: {int(s.get('tainted_events', 0))}</div>
      </div>
    </div>

    <div style="padding:16px 18px 0 18px;">
      {svg_chart}
    </div>

    <div class="grid">
      <div class="box">
        <h2>TOP KVHAWK COMMANDS</h2>
        <table><tbody>{cmd_rows}</tbody></table>
      </div>
      <div class="box">
        <h2>CLIENT &amp; AGENT BREAKDOWN</h2>
        <table><tbody>{src_rows}</tbody></table>
      </div>
    </div>

    <div class="ftr">
      <span>Generated {gen_ts} | ZERO_TORCH_OK</span>
      <span><a href="https://github.com/barrhawk/kvhawk">github.com/barrhawk/kvhawk</a></span>
    </div>
  </div>
</body>
</html>
"""


def export_weekly_savings_card(
    out_path: Optional[Path | str] = None,
    *,
    dogfood_path: Optional[Path | str] = None,
    card_dir: Optional[Path | str] = None,
    repo_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Export a self-contained dark-mode HTML/SVG Weekly Savings Card from `dogfood.jsonl`."""
    summary = summarize_weekly_dogfood(dogfood_path=dogfood_path)
    if out_path is not None:
        dest = Path(out_path)
    else:
        base_dir = Path(card_dir) if card_dir is not None else default_card_dir()
        dest = base_dir / "kvhawk_weekly_savings.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_weekly_savings_card_html(summary, repo_label=repo_label)
    dest.write_text(html_text, encoding="utf-8")
    return {
        "ok": True,
        "path": str(dest),
        "bytes": len(html_text.encode("utf-8")),
        "weekly_calls": int(summary["weekly_calls"]),
        "total_calls": int(summary["total_calls"]),
        "calibrated_tokens_saved": int(summary["weekly_calibrated_tokens_saved"]),
        "usd_saved_sonnet": float(summary["usd_saved_sonnet"]),
        "sparkline": str(summary.get("sparkline", "")),
        "weekly_delta_tokens": int(summary.get("weekly_delta_tokens", 0)),
        "weekly_delta_pct": summary.get("weekly_delta_pct"),
        "weekly_delta_label": str(summary.get("weekly_delta_label", "")),
    }
