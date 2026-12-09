#!/usr/bin/env python3
"""Build docs/leaderboard/index.html: static SHA-256 receipt leaderboard from results/**/*.json.

Pure stdlib, no JS, no CDN.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

_KEYS = ("schema", "model_id", "benchmark", "branch", "integrity_ok", "ok", "passed", "verdict",
         "accuracy", "recall", "saved_pct", "token_savings_pct", "wall_s")


def _headline(d: object) -> str:
    if not isinstance(d, dict):
        return f"{type(d).__name__}[{len(d)}]" if isinstance(d, list) else "-"
    out = []
    for k in _KEYS:
        v = d.get(k)
        if isinstance(v, (str, int, float, bool)):
            out.append(f"{k}={v}")
        if len(out) >= 4:
            break
    return ", ".join(out) or "keys: " + ", ".join(list(d)[:4])


def collect(root: Path) -> list[dict]:
    rows = []
    for p in sorted((root / "results").rglob("*.json")):
        try:
            raw = p.read_bytes()
            d = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError):
            d = None
            raw = b""
        rel = p.relative_to(root).as_posix()
        rows.append({"file": rel, "sha": hashlib.sha256(raw).hexdigest(), "head": _headline(d),
                     "valid": d is not None})
    return rows


def render(rows: list[dict], repo_url: str) -> str:
    e = html.escape
    tr = "\n".join(
        f'<tr><td><a href="{e(repo_url)}/{e(r["file"])}">{e(r["file"])}</a></td>'
        f'<td><code>{r["sha"][:16]}</code></td><td>{e(r["head"])}</td>'
        f'<td class="{"ok" if r["valid"] else "bad"}">{"verified" if r["valid"] else "unparseable"}</td></tr>'
        for r in rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>KVHawk receipt leaderboard</title>
<style>
html,body{{margin:0;background:#090d16;color:#e2e8f0;font:13px ui-monospace,monospace}}
main{{max-width:1100px;margin:0 auto;padding:24px}}
h1{{color:#38bdf8}}table{{width:100%;border-collapse:collapse}}
th,td{{border-bottom:1px solid #1e293b;padding:6px 8px;text-align:left;vertical-align:top}}
th{{color:#38bdf8}}a{{color:#38bdf8}}code{{color:#34d399}}.ok{{color:#34d399}}.bad{{color:#f87171}}
</style></head><body><main>
<h1>KVHawk receipt leaderboard</h1>
<p>{len(rows)} checked-in result files. SHA-256 is over the raw file bytes (first 16 hex shown).</p>
<table><thead><tr><th>File</th><th>SHA-256</th><th>Headline</th><th>Status</th></tr></thead>
<tbody>
{tr}
</tbody></table></main></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--repo-url", default="https://github.com/barrhawk/kvhawk/blob/main")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "docs" / "leaderboard" / "index.html"
    rows = collect(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows, a.repo_url), encoding="utf-8")
    print(f"wrote {out} ({len(rows)} receipts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
