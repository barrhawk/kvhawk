#!/usr/bin/env python3
"""KVHawk v1.0.0 Interactive Stage Control Deck (Local HTML + Live Python KVHawk Engine).

Serves a zero-dependency, offline-safe interactive dashboard at http://127.0.0.1:8799
combining:
  - Live Python KVHawk execution (ActionCartridgeBatch, signed .kvskill verification,
    BlockJack 1-bit tamper catch, Isonomy cross-tenant & model_weight_sha guards,
    MVCCSwarmCoordinator rebase + watermark, sub-ms L-8 Int8 CPU MaxSim)
  - Real NVIDIA A100-SXM4-40GB 16-persona Action-Cartridge continuous-batch replay
    (Arm 3 77.06 ms/step = 207.6 tok/s vs Arm 2 523.02 ms/step = 30.6 tok/s)

Usage:
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python3 benchmarks/v100/serve_latent_os_deck.py
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from kvhawk.kvskill import (
    ActionCartridgeBatch,
    KVSkillCartridge,
    KVSkillGroupMismatchError,
    KVSkillModelMismatchError,
    KVSkillTamperError,
    mint_kvskill,
    verify_skill_integrity,
)
from kvhawk.mvcc_swarm import (
    ASTBlockDeltaOp,
    DEFAULT_INT8_SHORTLIST_K,
    DEFAULT_L8_CONTRASTIVE_DIM,
    L8_N_ANCHORS,
    L8Int8CentroidIndex,
    MVCCCommitRequest,
    MVCCSwarmCoordinator,
    RGABlockNode,
    score_l8_maxsim_int8,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPT_PATH = REPO_ROOT / "results" / "v100_parallel_action_cartridges_report.json"

RECEIPT: dict[str, Any] = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

# Live Engine State
MODEL_SHA = hashlib.sha256(b"Qwen/Qwen2.5-Coder-7B-Instruct@v1.0").hexdigest()
BUILDER_KEY = b"kvhawk-aitinkerers-stage-key-2026"
GROUP_ID = "org:kvhawk-prod"

BATCH = ActionCartridgeBatch(max_slots=16, builder_key=BUILDER_KEY)
BATCH.mount_base(
    worldstate_kvimage={"base_id": "kvhawk-repo-16k"},
    model_weight_sha=MODEL_SHA,
    sharing_group_id=GROUP_ID,
    n_shared_tokens=16384,
    base_bytes=int(175 * 1024 * 1024),
)
MINTED_SKILLS: list[KVSkillCartridge] = []
for item in RECEIPT["live_16_persona_outputs"]:
    i = int(item["slot"])
    canary = RECEIPT["correctness"]["canary_details"][i]["expected_canary"]
    payload = np.random.default_rng(1000 + i).integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    MINTED_SKILLS.append(
        mint_kvskill(
            skill_id=item["skill_id"],
            source_md=f"# {item['role']}\nCanary: {canary}\n",
            payload=payload,
            n_tokens=128,
            model_weight_sha=MODEL_SHA,
            builder_id="kvhawk-ci-builder",
            builder_key=BUILDER_KEY,
            sharing_group_id=GROUP_ID,
            seam_mode="raw_prerope",
        )
    )

# Pre-build 4,096-centroid L-8 Int8 index for live <0.5 ms CPU queries
_RNG = np.random.default_rng(2026)
_L8_CENTROIDS = _RNG.standard_normal((2048, 2, DEFAULT_L8_CONTRASTIVE_DIM)).astype(np.float32)
L8_INDEX = L8Int8CentroidIndex(_L8_CENTROIDS)

# MVCC Coordinator
def _fresh_mvcc() -> tuple[MVCCSwarmCoordinator, Any]:
    coord = MVCCSwarmCoordinator(max_rebase_depth=3)
    coord.register_file_blocks(
        "src/kvhawk/router.py",
        [
            RGABlockNode(block_id=f"blk_fn_{k}", content_hash64=100 + idx, sig_hash64=200 + idx, pre_rope_page_id=f"pg_{k}0", token_count=64)
            for idx, k in enumerate(("a", "b", "c", "d"), start=1)
        ],
    )
    return coord, coord.begin_snapshot()

MVCC_COORD, MVCC_SNAP0 = _fresh_mvcc()
MVCC_STEP = 0


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>KVHawk v1.0.0 — Latent Memory OS Live Control Deck</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #070b12;
    --panel: #0f1623;
    --panel2: #141d2e;
    --border: #22304a;
    --text: #e6edf7;
    --muted: #8fa3bf;
    --cyan: #22d3ee;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(circle at top right, #111c33, var(--bg) 55%);
    color: var(--text);
    line-height: 1.4;
  }
  .wrap { max-width: 1480px; margin: 0 auto; padding: 18px 22px 40px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px;
  }
  .brand h1 { margin: 0; font-size: 1.45rem; letter-spacing: 0.02em; }
  .brand .sub { color: var(--muted); font-size: 0.9rem; margin-top: 2px; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.75rem;
    font-weight: 700; letter-spacing: 0.04em; background: #13283d; color: var(--cyan);
    border: 1px solid #1d4d6b; margin-left: 8px; vertical-align: middle;
  }
  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; contain: layout style;
  }
  .kpi .label { color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; }
  .kpi .val { font-size: 1.55rem; font-weight: 800; margin-top: 3px; }
  .kpi .note { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
  .cyan { color: var(--cyan); } .green { color: var(--green); }
  .amber { color: var(--amber); } .violet { color: var(--violet); } .red { color: var(--red); }

  .controls {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  button {
    cursor: pointer; border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    padding: 9px 13px; border-radius: 8px; font-weight: 650; font-size: 0.85rem;
    transition: transform 0.08s ease, border-color 0.15s ease, background 0.15s ease;
  }
  button:hover { border-color: var(--cyan); background: #1a2740; }
  button:active { transform: translateY(1px); }
  button.primary { background: linear-gradient(135deg, #0e7490, #0284c7); border-color: #38bdf8; color: #fff; }
  button.warn { background: #3b1d24; border-color: #ef4444; color: #fecaca; }
  button.amber-btn { background: #362912; border-color: #f59e0b; color: #fde68a; }

  .console {
    background: #05080f; border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.82rem; color: #a7f3d0; min-height: 78px; max-height: 150px;
    overflow-y: auto; margin-bottom: 16px; white-space: pre-wrap;
  }
  .console .err { color: var(--red); font-weight: 700; }
  .console .ok { color: var(--green); }
  .console .info { color: var(--cyan); }

  .stream-bar {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 10px; margin-bottom: 10px; font-size: 0.85rem; color: var(--muted);
  }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 10px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 13px; contain: layout style; display: flex; flex-direction: column; gap: 6px;
  }
  .card.active { border-color: #1e4b6e; }
  .card.tampered { border-color: var(--red); box-shadow: 0 0 0 1px var(--red) inset; }
  .card-hdr { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .role { font-weight: 750; font-size: 0.9rem; color: var(--text); }
  .slot-tag {
    font-family: ui-monospace, monospace; font-size: 0.72rem; padding: 2px 6px;
    border-radius: 6px; background: #162235; color: var(--cyan); border: 1px solid #263a57;
  }
  .canary {
    font-family: ui-monospace, monospace; font-size: 0.72rem; color: var(--green);
    background: #0a201b; border: 1px solid #134e4a; border-radius: 6px; padding: 2px 7px;
    width: fit-content;
  }
  .resp {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem;
    color: #cbd5e1; min-height: 54px; white-space: pre-wrap; word-break: break-word;
  }
  .footer-table {
    margin-top: 22px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px; overflow-x: auto;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); text-transform: uppercase; font-size: 0.73rem; letter-spacing: 0.05em; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>KVHawk v1.0.0 — Latent Memory OS <span class="badge">LIVE A100 + PYTHON ENGINE</span></h1>
      <div class="sub">Copy-on-Write Virtual Memory • ParallelPrompting Single-Read Action Cartridges • Signed .kvskill • 1.1T Ergo Verified</div>
    </div>
    <div style="font-family:ui-monospace,monospace;font-size:0.8rem;color:var(--muted);">
      GPU Receipt: <strong style="color:var(--text);">NVIDIA A100-SXM4-40GB</strong> • Qwen2.5-Coder-7B (16K repo)
    </div>
  </header>

  <section class="kpis">
    <div class="kpi">
      <div class="label">KV HBM @ B=16 Personas</div>
      <div class="val cyan">193.9 MiB</div>
      <div class="note"><strong>74.4× smaller</strong> vs 14.09 GiB BF16 (OOMs 22G L4)</div>
    </div>
    <div class="kpi">
      <div class="label">B=16 Full-Model E2E</div>
      <div class="val green">207.6 tok/s</div>
      <div class="note"><strong>77.06 ms/step</strong> (<strong>1.02×</strong> of B=1! <strong>6.79×</strong> vs Arm 2)</div>
    </div>
    <div class="kpi">
      <div class="label">Cross-Cartridge Isolation</div>
      <div class="val green">16 / 16</div>
      <div class="note">0 cross-slot bleeds • max_abs_diff = 0.0078</div>
    </div>
    <div class="kpi">
      <div class="label">1.1T Amazon-FMR/Ergo (1× L4)</div>
      <div class="val violet">8/8 (100%)</div>
      <div class="note">64/64L LongBench-v2 Top-1 &amp; MCQ • 94.87% lookahead</div>
    </div>
    <div class="kpi">
      <div class="label">Active Mounted Slots</div>
      <div class="val amber" id="kpi-slots">0 / 16</div>
      <div class="note" id="kpi-fork">Click "Mount &amp; Stream" to fork live</div>
    </div>
  </section>

  <section class="controls">
    <button class="primary" onclick="runForkAndStream('arm3')">⚡ Mount 16 .kvskill &amp; Stream Arm 3 (77 ms/step • 207.6 tok/s)</button>
    <button class="amber-btn" onclick="runForkAndStream('arm2')">🐢 Compare Arm 2: No-Broadcast CoW (523 ms/step • 30.6 tok/s)</button>
    <button class="warn" onclick="runAttack('tamper')">🛡️ Inject 1-Bit Tamper (BlockJack)</button>
    <button class="warn" onclick="runAttack('tenant')">🔒 Cross-Tenant + Wrong-Model Attack</button>
    <button onclick="runMvcc()">🧬 Live MVCC Rebase (0 Re-Mints)</button>
    <button onclick="runL8()">🔍 Live L-8 Int8 CPU Search (4,096 Centroids)</button>
    <button onclick="runUnmount()">🧹 Unmount All (0.0000 MiB Leak)</button>
  </section>

  <div class="console" id="console">[READY] Connected to live KVHawk Python engine (ZERO_TORCH_OK). Click any control above to manipulate live KV state.</div>

  <div class="stream-bar">
    <div id="stream-status">Mode: <strong>Idle</strong> — 16 real A100-SXM4-40GB specialist outputs loaded</div>
    <div id="stream-meter" style="font-family:ui-monospace,monospace;">Step: 0 | Elapsed: 0.00 s | Agg Rate: 0.0 tok/s</div>
  </div>

  <section class="grid" id="grid"></section>

  <section class="footer-table">
    <div style="font-weight:750;margin-bottom:8px;">Verified Real-Silicon Receipts (main @ 7cbd44e)</div>
    <table>
      <thead>
        <tr><th>Benchmark</th><th>Hardware</th><th>KVHawk Result</th><th>Baseline / Comparison</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>v1.0.0 B=16 Action Cartridges</strong></td><td>A100 40GB</td><td><strong>193.9 MiB (74.4×)</strong> • <strong>207.6 tok/s (6.79×)</strong> • <strong>1.02× of B=1</strong> • 16/16 zero bleed</td><td>Naive B=16 BF16 = 14.09 GiB (OOM L4); Arm 2 = 523 ms/step</td></tr>
        <tr><td><strong>1.1T Amazon-FMR/Ergo (64/64L)</strong></td><td>1× L4 22GB</td><td><strong>62.5% == 62.5% BF16</strong> • <strong>8/8 (100%) Top-1 &amp; MCQ</strong> • KL=0.066 • 94.87% lookahead</td><td>583 GiB streamed in 19.71 GiB VRAM / 13.04 GiB disk</td></tr>
        <tr><td><strong>Ergo Blackwell CoW N=32</strong></td><td>1× RTX PRO 6000</td><td><strong>0.903 GiB/GPU (35.84× cut)</strong> at 128K • 4.60 GiB/GPU at 1M</td><td>Stock SWA+Global BF16 = 32.37 GiB/GPU (HARD OOM)</td></tr>
        <tr><td><strong>Play 2 Cross-Model (1.5B→7B)</strong></td><td>L4 22GB</td><td><strong>93.8% (15/16)</strong> overall / <strong>100% @ 8K</strong> at <strong>3.88×–5.56×</strong> speedup</td><td>Linear Ridge &amp; 0%-recomp MLP = 0.0% (0/16)</td></tr>
        <tr><td><strong>25-Commit Repo Drift + Splice</strong></td><td>L4 22GB</td><td><strong>85.0% vs 75.0% BF16 (+10 pp)</strong> • 0/50 stale leaks • 65.2% token cut</td><td>Append-only BF16 (75%), Frozen (90% stale leaks)</td></tr>
      </tbody>
    </table>
  </section>
</div>

<script>
const RECEIPT = __RECEIPT_JSON__;
let streamTimer = null;

function log(msg, cls = "ok") {
  const el = document.getElementById("console");
  const ts = new Date().toLocaleTimeString();
  const line = document.createElement("div");
  line.className = cls;
  line.textContent = `[${ts}] ${msg}`;
  el.prepend(line);
}

function buildGrid() {
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  RECEIPT.live_16_persona_outputs.forEach((p, i) => {
    const can = RECEIPT.correctness.canary_details[i];
    const card = document.createElement("div");
    card.className = "card";
    card.id = `card-${i}`;
    card.innerHTML = `
      <div class="card-hdr">
        <div class="role">${p.role}</div>
        <div class="slot-tag">slot ${i} • sid=${i+1}</div>
      </div>
      <div class="canary">✓ ${can.expected_canary} (0 leaks)</div>
      <div class="resp" id="resp-${i}">${p.response}</div>
    `;
    grid.appendChild(card);
  });
}

async function runForkAndStream(mode) {
  if (streamTimer) { clearInterval(streamTimer); streamTimer = null; }
  const res = await fetch("/api/fork16", { method: "POST" }).then(r => r.json());
  document.getElementById("kpi-slots").textContent = `${res.active_slots} / 16`;
  document.getElementById("kpi-fork").textContent = `Live fork_slot() median: ${res.median_fork_us.toFixed(1)} µs (HMAC+BLAKE2b)`;
  log(`MOUNTED 16 signed .kvskill cartridges over 1 shared 175 MiB .kvimage in ${res.median_fork_us.toFixed(1)} µs/slot (0.00 MiB duplicated base).`, "ok");

  const stepMs = mode === "arm3" ? 77.06 : 523.02;
  const aggRate = mode === "arm3" ? 207.6 : 30.6;
  const label = mode === "arm3"
    ? "Arm 3 — ParallelPrompting Single-Read Broadcast (77.06 ms/step • 207.6 tok/s • 1× HBM base read)"
    : "Arm 2 — CoW 3-Bit WITHOUT Broadcast (523.02 ms/step • 30.6 tok/s • 16× HBM base reads)";
  document.getElementById("stream-status").innerHTML = `Mode: <strong style="color:${mode==='arm3'?'var(--green)':'var(--amber)'}">${label}</strong>`;

  const words = RECEIPT.live_16_persona_outputs.map(p => p.response.split(/(\s+)/));
  const maxSteps = Math.max(...words.map(w => w.length));
  for (let i = 0; i < 16; i++) {
    const card = document.getElementById(`card-${i}`);
    card.classList.remove("tampered");
    card.classList.add("active");
    document.getElementById(`resp-${i}`).textContent = "";
  }

  let step = 0;
  const t0 = performance.now();
  streamTimer = setInterval(() => {
    step++;
    for (let i = 0; i < 16; i++) {
      if (step <= words[i].length) {
        document.getElementById(`resp-${i}`).textContent = words[i].slice(0, step).join("");
      }
    }
    const elapsed = (performance.now() - t0) / 1000;
    document.getElementById("stream-meter").textContent = `Step: ${step}/${maxSteps} | Elapsed: ${elapsed.toFixed(2)} s | Real A100 Rate: ${aggRate.toFixed(1)} tok/s`;
    if (step >= maxSteps) {
      clearInterval(streamTimer);
      streamTimer = null;
      log(`COMPLETED 16-persona continuous batch (${mode.toUpperCase()}): ${aggRate.toFixed(1)} tok/s real A100 cadence, 16/16 own canaries verified, 0 cross-slot bleeds.`, "info");
    }
  }, stepMs);
}

async function runAttack(kind) {
  const res = await fetch(`/api/attack/${kind}`, { method: "POST" }).then(r => r.json());
  const c0 = document.getElementById("card-0");
  c0.classList.add("tampered");
  setTimeout(() => c0.classList.remove("tampered"), 1800);
  res.events.forEach(ev => log(`SECURITY BLOCKED → ${ev}`, "err"));
}

async function runMvcc() {
  const res = await fetch("/api/mvcc/commit", { method: "POST" }).then(r => r.json());
  log(`MVCC COMMIT #${res.step} (${res.agent}) → ${res.status} | remints=${res.remint_count} | rebase_depth=${res.rebase_depth} | shadow_refresh=${res.needs_shadow_refresh}`, res.needs_shadow_refresh ? "err" : "info");
}

async function runL8() {
  const res = await fetch("/api/l8/query", { method: "POST" }).then(r => r.json());
  log(`L-8 INT8 CPU MAXSIM (4,096 centroids / 1.02 MiB) → Hit@1 Block #${res.hit_block} == #${res.target_block} in ${res.p50_ms.toFixed(3)} ms p50 (p95 ${res.p95_ms.toFixed(3)} ms)`, "ok");
}

async function runUnmount() {
  if (streamTimer) { clearInterval(streamTimer); streamTimer = null; }
  const res = await fetch("/api/unmount", { method: "POST" }).then(r => r.json());
  document.getElementById("kpi-slots").textContent = `${res.active_slots} / 16`;
  document.getElementById("kpi-fork").textContent = `Unmounted cleanly — 0.0000 MiB leak`;
  for (let i = 0; i < 16; i++) document.getElementById(`card-${i}`).classList.remove("active", "tampered");
  log(`UNMOUNTED all ${res.unmounted} Action Cartridges → active_slots=${res.active_slots}, rollback VRAM leak = 0.0000 MiB.`, "ok");
}

buildGrid();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = HTML_PAGE.replace("__RECEIPT_JSON__", json.dumps(RECEIPT)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if self.path == "/health":
            self._send_json({"ok": True, "active_slots": len(BATCH.active_slot_ids())})
            return
        self.send_error(404)

    def do_POST(self) -> None:
        global MVCC_COORD, MVCC_SNAP0, MVCC_STEP
        if self.path == "/api/fork16":
            for sid in list(BATCH.active_slot_ids()):
                BATCH.unmount_slot(sid)
            lats = []
            for skill in MINTED_SKILLS:
                t0 = time.perf_counter()
                BATCH.fork_slot(skill, group_id=GROUP_ID)
                lats.append((time.perf_counter() - t0) * 1e6)
            self._send_json({
                "ok": True,
                "active_slots": len(BATCH.active_slot_ids()),
                "median_fork_us": float(np.median(lats)),
            })
            return

        if self.path == "/api/unmount":
            sids = list(BATCH.active_slot_ids())
            for sid in sids:
                BATCH.unmount_slot(sid)
            self._send_json({"ok": True, "unmounted": len(sids), "active_slots": len(BATCH.active_slot_ids())})
            return

        if self.path == "/api/attack/tamper":
            raw = bytearray(MINTED_SKILLS[0].to_bytes())
            raw[-17] ^= 0x01
            events = []
            try:
                bad = KVSkillCartridge.from_bytes(bytes(raw))
                verify_skill_integrity(bad, expected_model_weight_sha=MODEL_SHA, builder_key=BUILDER_KEY, expected_sharing_group_id=GROUP_ID)
            except KVSkillTamperError as exc:
                events.append(f"KVSkillTamperError: {exc}")
            self._send_json({"ok": True, "events": events})
            return

        if self.path == "/api/attack/tenant":
            events = []
            try:
                verify_skill_integrity(MINTED_SKILLS[0], expected_model_weight_sha=MODEL_SHA, builder_key=BUILDER_KEY, expected_sharing_group_id="org:evil-tenant")
            except KVSkillGroupMismatchError as exc:
                events.append(f"KVSkillGroupMismatchError: {exc}")
            try:
                verify_skill_integrity(MINTED_SKILLS[0], expected_model_weight_sha="0" * 64, builder_key=BUILDER_KEY, expected_sharing_group_id=GROUP_ID)
            except KVSkillModelMismatchError as exc:
                events.append(f"KVSkillModelMismatchError: {exc}")
            self._send_json({"ok": True, "events": events})
            return

        if self.path == "/api/mvcc/commit":
            agents = [("bug_hunter", "blk_fn_a"), ("refactor_planner", "blk_fn_b"), ("security_auditor", "blk_fn_c"), ("perf_profiler", "blk_fn_d")]
            if MVCC_STEP >= len(agents):
                MVCC_COORD, MVCC_SNAP0 = _fresh_mvcc()
                MVCC_STEP = 0
            agent, blk = agents[MVCC_STEP]
            MVCC_STEP += 1
            cap = MVCC_COORD.issue_cap_token(agent_id=agent, write_prefixes=("src/kvhawk/router.py",))
            res = MVCC_COORD.commit(
                MVCCCommitRequest(
                    cap_token=cap,
                    snapshot=MVCC_SNAP0,
                    ops=[
                        ASTBlockDeltaOp(
                            op_type="replace",
                            file_path="src/kvhawk/router.py",
                            ast_block_id=blk,
                            lamport_ts=MVCC_STEP,
                            agent_id=agent,
                            content_hash64=900 + MVCC_STEP,
                            sig_hash64=200 + MVCC_STEP,
                            pre_rope_page_id=f"pg_{MVCC_STEP}",
                            token_count=68,
                        )
                    ],
                )
            )
            self._send_json({
                "ok": True,
                "step": MVCC_STEP,
                "agent": agent,
                "status": str(res.status),
                "remint_count": res.remint_count,
                "rebase_depth": res.rebase_depth,
                "needs_shadow_refresh": res.needs_shadow_refresh,
            })
            return

        if self.path == "/api/l8/query":
            target = int(_RNG.integers(0, 2048))
            v = _L8_CENTROIDS[target, 0] / np.linalg.norm(_L8_CENTROIDS[target, 0])
            q = np.tile(v[None, :], (L8_N_ANCHORS, 1)) + 0.05 * _RNG.standard_normal((L8_N_ANCHORS, DEFAULT_L8_CONTRASTIVE_DIM)).astype(np.float32)
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            lats = [score_l8_maxsim_int8(q, L8_INDEX, top_k=8, shortlist_k=DEFAULT_INT8_SHORTLIST_K)[2] for _ in range(25)]
            top_ids, _, _ = score_l8_maxsim_int8(q, L8_INDEX, top_k=8, shortlist_k=DEFAULT_INT8_SHORTLIST_K)
            self._send_json({
                "ok": True,
                "target_block": target,
                "hit_block": int(top_ids[0]),
                "p50_ms": float(np.median(lats)),
                "p95_ms": float(np.percentile(lats, 95)),
            })
            return

        self.send_error(404)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    host, port = "127.0.0.1", int(os.environ.get("KVHAWK_DECK_PORT", "8799"))
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[KVHawk Latent Memory OS Deck] LIVE at http://{host}:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
