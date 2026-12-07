#!/usr/bin/env python3
"""KVHawk v2.6.0 — Live Reactive Voice Whisker + O(1) World-State HTTP Server & Glass-Box UI.

Runs locally on `http://127.0.0.1:8792` using Python stdlib `ThreadingHTTPServer`
+ real `WhiskerLiveEngine` (121M Whisker-Zero v2 + KVHawkPagedRuntime + Ollama + Kokoro-82M).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_SRC = SCRIPT_DIR.parents[1]
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from kvhawk.live.whisker_daemon import WhiskerLiveConfig, WhiskerLiveEngine

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>KVHawk Whisker-Live v2.6.0 — Reactive Voice & World-State Console</title>
<style>
  :root {
    --bg: #070a0f; --panel: #0f1520; --border: #1e2a3d; --accent: #38bdf8;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444; --purple: #a855f7;
    --text: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--bg); color: var(--text); }
  header { padding: 14px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; background: #0a0f18; }
  h1 { margin: 0; font-size: 16px; letter-spacing: 0.5px; color: var(--accent); }
  .pill { padding: 4px 10px; border-radius: 999px; font-size: 12px; border: 1px solid var(--border); background: var(--panel); }
  .pill.ok { border-color: var(--green); color: var(--green); }
  .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; padding: 16px 20px; max-width: 1440px; margin: 0 auto; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .card h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  input[type=text], select { background: #070b12; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; font-family: inherit; font-size: 13px; }
  input[type=text] { flex: 1; min-width: 220px; }
  button { cursor: pointer; background: #162235; color: var(--text); border: 1px solid #2b3f5e; border-radius: 6px; padding: 9px 13px; font-family: inherit; font-size: 12px; font-weight: 600; transition: 0.12s; }
  button:hover { border-color: var(--accent); color: #fff; }
  button.primary { background: #0c4a6e; border-color: var(--accent); }
  button.mic { background: #3b0764; border-color: var(--purple); }
  button.mic.live { background: #7f1d1d; border-color: var(--red); animation: pulse 1.2s infinite; }
  button.warn { background: #451a03; border-color: var(--amber); color: #fde68a; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.65; } }
  .slots { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 10px; }
  .slot { border: 1px solid var(--border); border-radius: 8px; padding: 10px; background: #090e17; transition: 0.15s; }
  .slot.ARMING { border-color: var(--amber); box-shadow: 0 0 12px rgba(245,158,11,0.22); }
  .slot.READY { border-color: var(--accent); box-shadow: 0 0 14px rgba(56,189,248,0.28); }
  .slot.COMMITTED { border-color: var(--green); box-shadow: 0 0 14px rgba(34,197,94,0.28); }
  .slot.DROPPED { border-color: var(--red); opacity: 0.78; }
  .slot-head { display: flex; justify-content: space-between; font-size: 12px; font-weight: 700; margin-bottom: 6px; }
  .badge { padding: 2px 7px; border-radius: 4px; font-size: 11px; }
  .badge.IDLE { background: #1e293b; color: #94a3b8; }
  .badge.ARMING { background: #78350f; color: #fde68a; }
  .badge.READY { background: #0c4a6e; color: #7dd3fc; }
  .badge.COMMITTED { background: #14532d; color: #86efac; }
  .badge.DROPPED { background: #7f1d1d; color: #fca5a5; }
  .reply-box { margin-top: 12px; padding: 12px; border-radius: 8px; background: #060a10; border: 1px solid #1d3557; min-height: 76px; }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .metric { background: #090e17; border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-size: 17px; font-weight: 700; margin-top: 2px; color: var(--accent); }
  .bar-bg { height: 7px; background: #1e293b; border-radius: 99px; overflow: hidden; margin-top: 5px; }
  .bar-fg { height: 100%; background: var(--green); transition: width 0.2s; }
  .log { height: 270px; overflow-y: auto; font-size: 11.5px; background: #05080d; border: 1px solid var(--border); border-radius: 6px; padding: 8px; line-height: 1.5; }
  .log-line { border-bottom: 1px dashed #131c2b; padding: 2px 0; }
  .small { font-size: 11px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <h1>⚡ KVHAWK WHISKER-LIVE v2.6.0 // 121M BRAINSTEM + O(1) PAGED KV + OLLAMA + KOKORO-82M</h1>
  <div class="row">
    <span id="statusPill" class="pill ok">ONLINE // 3-BIT STE KV</span>
    <select id="modelSelect" title="Ollama Cortex Model">
      <option value="qwen2.5-coder:1.5b">Ollama: qwen2.5-coder:1.5b (fast)</option>
      <option value="hawkalphaquick:latest">Ollama: hawkalphaquick (Gemma-4)</option>
      <option value="qwen2.5-coder:7b">Ollama: qwen2.5-coder:7b</option>
    </select>
    <select id="voiceSelect" title="Kokoro-82M Voice">
      <option value="am_onyx">Kokoro: am_onyx</option>
      <option value="af_nova">Kokoro: af_nova</option>
      <option value="am_fenrir">Kokoro: am_fenrir</option>
      <option value="bf_emma">Kokoro: bf_emma</option>
    </select>
  </div>
</header>

<div class="grid">
  <!-- LEFT: LIVE VOICE / STREAMING PARTIAL -> COMMIT / DROP -->
  <div class="card">
    <h2>1. Live Speculative Voice Whisker Stream</h2>
    <div class="row" style="margin-bottom:10px;">
      <button id="micBtn" class="mic">🎙️ Start Live Mic (WebSpeech)</button>
      <input id="utterInput" type="text" placeholder="Type live (auto-arms whisker while you type!) or speak..." />
      <button id="sendFinalBtn" class="primary">Send Final (Commit / Pivot)</button>
    </div>
    <div class="small" style="margin-bottom:10px;">
      As you type or speak, interim partials stream into <b>Whisker-Zero v2 (121M)</b> -> fires <code>&lt;arm_whisker:k&gt;</code> -> pre-generates Ollama reply + Kokoro-82M WAV in CoW Slot <code>k</code> BEFORE you finish!
    </div>
    <div class="row" style="margin-bottom:10px;">
      <button onclick="runDemoConfirm()">▶ Demo: Confirm Hit (GPU)</button>
      <button class="warn" onclick="runDemoPivot()">⚡ Demo: Mid-Sentence Pivot (GPU → Git)</button>
      <button onclick="sendTick('hp_crit')">🩸 Reflex: HP Crit</button>
      <button onclick="sendTick('build_fail')">🔥 Interrupt: Build Fail</button>
      <button onclick="sendTick('clean_idle')">💤 Tick: Clean Idle</button>
      <button id="hbBtn" onclick="toggleHeartbeat()">⏱️ Start 1Hz World Loop</button>
    </div>

    <div class="reply-box">
      <div class="row" style="justify-content:space-between;margin-bottom:6px;">
        <span id="replyHeader" class="small">Standing by for live partial or voice turn...</span>
        <audio id="audioPlayer" controls style="height:28px;"></audio>
      </div>
      <div id="replyText" style="font-size:14px;line-height:1.45;color:#fff;"></div>
    </div>

    <h2 style="margin-top:14px;">2. CoW Speculative Whisker Slots (s0..s3, Zero-RoPE Flip)</h2>
    <div id="slotsGrid" class="slots"></div>
  </div>

  <!-- RIGHT: GLASS-BOX NEURAL TELEMETRY & OPCODE STREAM -->
  <div class="card">
    <h2>3. Glass-Box Whisker-Zero v2 Telemetry (Live Silicon)</h2>
    <div class="metrics">
      <div class="metric"><div class="k">Last Opcode</div><div id="mOpcode" class="v" style="font-size:14px;">&lt;noop&gt;</div></div>
      <div class="metric"><div class="k">Brain Latency</div><div id="mBrainMs" class="v">0 ms</div></div>
      <div class="metric"><div class="k">O(1) KV Pages</div><div id="mPages" class="v">0</div></div>
      <div class="metric">
        <div class="k">L-4 Interrupt Prob</div>
        <div id="mL4" class="v">0.000</div>
        <div class="bar-bg"><div id="barL4" class="bar-fg" style="width:0%;background:var(--red);"></div></div>
      </div>
      <div class="metric">
        <div class="k">G1 Active Heads</div>
        <div id="mG1" class="v">0%</div>
        <div class="bar-bg"><div id="barG1" class="bar-fg" style="width:0%;"></div></div>
      </div>
      <div class="metric"><div class="k">Speculative Saved</div><div id="mSaved" class="v" style="color:var(--green);">0 ms</div></div>
      <div class="metric"><div class="k">Commits / Drops</div><div id="mCD" class="v">0 / 0</div></div>
      <div class="metric"><div class="k">Last Commit Wait</div><div id="mDispatch" class="v">0 ms</div></div>
      <div class="metric"><div class="k">3-Bit KV SNR</div><div id="mSnr" class="v">12.3 dB</div></div>
    </div>

    <h2 style="margin-top:14px;">4. Live Event & Opcode Ledger</h2>
    <div id="eventLog" class="log"></div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let partialTimer = null;
let hbInterval = null;
let recognition = null;
let micActive = false;

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {})
  });
  return await res.json();
}

function playAudioB64(b64) {
  if (!b64) return;
  const src = "data:audio/wav;base64," + b64;
  const ap = $("audioPlayer");
  ap.src = src;
  ap.play().catch(() => {});
}

function renderState(st) {
  if (!st || !st.stats) return;
  const s = st.stats;
  $("mOpcode").textContent = s.last_opcode || "<noop>";
  $("mBrainMs").textContent = s.last_brain_ms + " ms";
  $("mPages").textContent = st.live_pages + " (pool " + st.active_whiskers_in_pool + ")";
  $("mL4").textContent = Number(s.last_l4_interrupt_prob).toFixed(3);
  $("barL4").style.width = Math.min(100, s.last_l4_interrupt_prob * 100) + "%";
  $("mG1").textContent = Math.round(s.last_g1_active_frac * 100) + "% (" + s.last_exec_mode + ")";
  $("barG1").style.width = Math.min(100, s.last_g1_active_frac * 100) + "%";
  $("mSaved").textContent = Math.round(s.total_speculative_ms_saved) + " ms";
  $("mCD").textContent = s.whisker_commits + " / " + s.whisker_drops;
  $("mDispatch").textContent = s.last_commit_dispatch_ms + " ms";
  $("mSnr").textContent = s.last_kv_snr_db + " dB";

  const sg = $("slotsGrid");
  sg.innerHTML = (st.slots || []).map(sl => `
    <div class="slot ${sl.status}">
      <div class="slot-head">
        <span>s${sl.slot_id} :: ${sl.domain.toUpperCase()}</span>
        <span class="badge ${sl.status}">${sl.status}</span>
      </div>
      <div class="small">Partial: ${sl.partial_text || "—"}</div>
      <div class="small" style="margin-top:4px;color:#cbd5e1;">${sl.reply_text ? sl.reply_text.slice(0,110) : "Empty CoW buffer"}</div>
      <div class="small" style="margin-top:4px;">LLM ${sl.llm_ms}ms | Kokoro ${sl.tts_ms}ms ${sl.has_audio ? "🔊 WAV READY" : ""}</div>
    </div>
  `).join("");

  const lg = $("eventLog");
  lg.innerHTML = (st.events || []).slice().reverse().map(e =>
    `<div class="log-line"><span style="color:#64748b">[${e.ts}]</span> <b style="color:#38bdf8">${e.kind}</b> ${JSON.stringify(Object.fromEntries(Object.entries(e).filter(([k])=>!["ts","kind"].includes(k))))}</div>`
  ).join("");
}

async function pollState() {
  try {
    const res = await fetch("/api/state");
    renderState(await res.json());
  } catch (e) {}
}

async function sendPartial(txt) {
  if (!txt || txt.trim().length < 4) return;
  const r = await postJSON("/api/partial", { text: txt });
  if (r.state) renderState(r.state);
}

async function sendFinal(txt) {
  if (!txt || !txt.trim()) return;
  $("replyHeader").textContent = "Resolving Phase 2 on Whisker-Zero v2...";
  const r = await postJSON("/api/final", { text: txt });
  if (r.state) renderState(r.state);
  $("replyHeader").innerHTML =
    `<b>${(r.action || "").toUpperCase()}</b> | opcode=<code>${r.brain?.opcode || ""}</code> | dispatch=<b>${r.dispatch_ms}ms</b> | saved=<b style="color:#22c55e">${r.ms_saved}ms</b>`;
  $("replyText").textContent = r.reply_text || "";
  playAudioB64(r.audio_wav_b64);
}

async function sendTick(scenario) {
  const r = await postJSON("/api/tick", { scenario });
  if (r.state) renderState(r.state);
}

async function runDemoConfirm() {
  $("utterInput").value = "Hey check our Qualia GPU and Plato's Light training status...";
  await sendPartial($("utterInput").value);
  $("replyHeader").textContent = "Armed GPU whisker slot — waiting 3.5s for speculative Ollama + Kokoro pre-render while you finish speaking...";
  setTimeout(async () => {
    const fin = "Hey check our Qualia GPU and Plato's Light training status right now.";
    $("utterInput").value = fin;
    await sendFinal(fin);
  }, 3500);
}

async function runDemoPivot() {
  $("utterInput").value = "Hey check our Qualia GPU training status...";
  await sendPartial($("utterInput").value);
  $("replyHeader").textContent = "Armed GPU slot — simulating mid-sentence pivot to GIT in 1.2s...";
  setTimeout(async () => {
    const fin = "Actually wait, check our git branch and internal repo status instead.";
    $("utterInput").value = fin;
    await sendFinal(fin);
  }, 1200);
}

function toggleHeartbeat() {
  if (hbInterval) {
    clearInterval(hbInterval);
    hbInterval = null;
    $("hbBtn").textContent = "⏱️ Start 1Hz World Loop";
  } else {
    hbInterval = setInterval(() => sendTick("clean_idle"), 1000);
    $("hbBtn").textContent = "⏹️ Stop 1Hz World Loop";
  }
}

$("utterInput").addEventListener("input", e => {
  clearTimeout(partialTimer);
  const val = e.target.value;
  if (val.trim().length >= 5) {
    partialTimer = setTimeout(() => sendPartial(val), 280);
  }
});

$("utterInput").addEventListener("keydown", e => {
  if (e.key === "Enter") {
    clearTimeout(partialTimer);
    sendFinal($("utterInput").value);
  }
});
$("sendFinalBtn").addEventListener("click", () => sendFinal($("utterInput").value));

$("modelSelect").addEventListener("change", async e => {
  renderState(await postJSON("/api/config", { ollama_model: e.target.value }));
});
$("voiceSelect").addEventListener("change", async e => {
  renderState(await postJSON("/api/config", { kokoro_voice: e.target.value }));
});

$("micBtn").addEventListener("click", () => {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    alert("Browser WebSpeech API unavailable here (use Chrome/Edge or type live in the input box!).");
    return;
  }
  if (micActive && recognition) {
    recognition.stop();
    micActive = false;
    $("micBtn").classList.remove("live");
    $("micBtn").textContent = "🎙️ Start Live Mic (WebSpeech)";
    return;
  }
  recognition = new SR();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = "en-US";
  recognition.onresult = ev => {
    let interim = "", finalTxt = "";
    for (let i = ev.resultIndex; i < ev.results.length; i++) {
      if (ev.results[i].isFinal) finalTxt += ev.results[i][0].transcript;
      else interim += ev.results[i][0].transcript;
    }
    if (interim.trim()) {
      $("utterInput").value = interim.trim();
      sendPartial(interim.trim());
    }
    if (finalTxt.trim()) {
      $("utterInput").value = finalTxt.trim();
      sendFinal(finalTxt.trim());
    }
  };
  recognition.onend = () => {
    micActive = false;
    $("micBtn").classList.remove("live");
    $("micBtn").textContent = "🎙️ Start Live Mic (WebSpeech)";
  };
  recognition.start();
  micActive = true;
  $("micBtn").classList.add("live");
  $("micBtn").textContent = "🔴 Listening (Streaming Partials...)";
});

setInterval(pollState, 1200);
pollState();
</script>
</body>
</html>
"""


def make_handler(engine: WhiskerLiveEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # keep console clean

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                self._send_json(engine.get_state())
            elif self.path == "/health":
                self._send_json({"ok": True, "params": engine.model.parameter_count()})
            else:
                self._send_json({"error": "not_found"}, status=404)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/partial":
                    self._send_json(engine.on_partial(str(body.get("text", ""))))
                elif self.path == "/api/final":
                    self._send_json(engine.on_final(str(body.get("text", ""))))
                elif self.path == "/api/tick":
                    self._send_json(engine.on_world_tick(str(body.get("scenario", "clean_idle"))))
                elif self.path == "/api/config":
                    self._send_json(
                        engine.set_runtime_options(
                            ollama_model=body.get("ollama_model"),
                            kokoro_voice=body.get("kokoro_voice"),
                        )
                    )
                else:
                    self._send_json({"error": "not_found"}, status=404)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.6.0 Whisker-Live Reactive Voice & World-State Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--ollama-model", default="qwen2.5-coder:1.5b")
    ap.add_argument("--voice", default="am_onyx")
    ap.add_argument("--no-tts", action="store_true")
    args = ap.parse_args()

    cfg = WhiskerLiveConfig(
        ollama_model=args.ollama_model,
        kokoro_voice=args.voice,
        enable_tts=not args.no_tts,
    )
    print(f"[whisker-live] Booting 121M Whisker-Zero v2 + PagedRuntime + Kokoro-82M...", flush=True)
    engine = WhiskerLiveEngine(cfg)
    print(
        f"[whisker-live] READY on http://{args.host}:{args.port} | "
        f"brain={engine.model.parameter_count():,} params ({engine.brain_load_ms:.0f}ms) | "
        f"kokoro={'OK' if engine.kokoro else 'OFF'} ({engine.tts_load_ms:.0f}ms) | "
        f"ollama={cfg.ollama_model}",
        flush=True,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
