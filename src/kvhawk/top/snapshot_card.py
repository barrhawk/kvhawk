"""Self-contained dark-mode HTML/SVG visual snapshot card exporter (`E` hotkey / `--export-card`)."""

from __future__ import annotations

import html
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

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
