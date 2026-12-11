"""Protocol, schema (kv_frame/v1), JSONL trace I/O, and live SSE/Control HTTP server & client.

Zero-PyTorch purity: never imports torch, transformers, or triton.
"""

from __future__ import annotations

import gzip
import json
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

ZERO_TORCH_OK: bool = True
SCHEMA_VERSION: str = "kv_frame/v1"
KV_GREP_OPCODES: Tuple[str, ...] = ("KV_GREP", "KV_WAIT", "IRQ_ACK")


def assert_zero_torch() -> None:
    """Verify no heavy ML runtimes have been imported."""
    forbidden = ("torch", "transformers", "triton")
    loaded = [m for m in forbidden if m in sys.modules]
    if loaded:
        raise RuntimeError(f"ZERO_TORCH_OK violation: forbidden modules loaded: {loaded}")


@dataclass
class KVPage:
    id: str
    slab: str
    tier: str  # "L1-VRAM" | "L2-RAM" | "NVME-PARK" | "DEAD"
    flags: List[str] = field(default_factory=list)  # PIN, RO, SUB, SCRATCH, TAINTED
    tokens: int = 0
    attn_pct: float = 0.0
    bisect_delta: float = 0.0
    x: float = 0.5  # normalized [0, 1] latent-space radar coords
    y: float = 0.5
    color: str = "#38bdf8"
    live: bool = True
    file_path: str = ""
    line_range: str = ""
    sha256: str = ""
    sonar_snr: float = 1.0
    snippet: str = ""
    highlight_tokens: List[str] = field(default_factory=list)
    logit_lens: List[Tuple[str, float]] = field(default_factory=list)

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        if compact:
            d: Dict[str, Any] = {
                "i": self.id,
                "s": self.slab,
                "tk": self.tokens,
                "a": round(self.attn_pct, 1),
                "xy": [round(self.x, 2), round(self.y, 2)],
                "c": self.color,
            }
            if self.tier != "L1-VRAM":
                d["tr"] = self.tier
            if self.flags:
                d["f"] = list(self.flags)
            if self.bisect_delta != 0.0:
                d["bd"] = round(self.bisect_delta, 2)
            if not self.live:
                d["l"] = False
            if self.sonar_snr > 1.0:
                d["sn"] = round(self.sonar_snr, 1)
            return d
        return {
            "id": self.id,
            "slab": self.slab,
            "tier": self.tier,
            "flags": list(self.flags),
            "tokens": self.tokens,
            "attn_pct": round(self.attn_pct, 2),
            "bisect_delta": round(self.bisect_delta, 3),
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "color": self.color,
            "live": self.live,
            "file_path": self.file_path,
            "line_range": self.line_range,
            "sha256": self.sha256,
            "sonar_snr": round(self.sonar_snr, 1),
            "snippet": self.snippet,
            "highlight_tokens": list(self.highlight_tokens),
            "logit_lens": [[t, round(p, 3)] for t, p in self.logit_lens],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KVPage":
        ll_raw = data.get("logit_lens", [])
        ll = [(str(item[0]), float(item[1])) for item in ll_raw] if ll_raw else []
        xy = data.get("xy")
        px = float(xy[0]) if xy else float(data.get("x", 0.5))
        py = float(xy[1]) if xy else float(data.get("y", 0.5))
        return cls(
            id=str(data.get("id", data.get("i", ""))),
            slab=str(data.get("slab", data.get("s", ""))),
            tier=str(data.get("tier", data.get("tr", "L1-VRAM"))),
            flags=list(data.get("flags", data.get("f", []))),
            tokens=int(data.get("tokens", data.get("tk", 0))),
            attn_pct=float(data.get("attn_pct", data.get("a", 0.0))),
            bisect_delta=float(data.get("bisect_delta", data.get("bd", 0.0))),
            x=px,
            y=py,
            color=str(data.get("color", data.get("c", "#38bdf8"))),
            live=bool(data.get("live", data.get("l", True))),
            file_path=str(data.get("file_path", "")),
            line_range=str(data.get("line_range", "")),
            sha256=str(data.get("sha256", "")),
            sonar_snr=float(data.get("sonar_snr", data.get("sn", 1.0))),
            snippet=str(data.get("snippet", "")),
            highlight_tokens=list(data.get("highlight_tokens", [])),
            logit_lens=ll,
        )


@dataclass
class Zone1Chip:
    kind: str  # "+KV_FIX" | "-KV_NOT" | "+IRQ_ACK"
    label: str
    slots: int = 32
    strength: float = 1.0
    active: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k": self.kind,
            "l": self.label,
            "sl": self.slots,
            "st": round(self.strength, 2),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Zone1Chip":
        return cls(
            kind=str(data.get("kind", data.get("k", "+KV_FIX"))),
            label=str(data.get("label", data.get("l", ""))),
            slots=int(data.get("slots", data.get("sl", 32))),
            strength=float(data.get("strength", data.get("st", 1.0))),
            active=bool(data.get("active", True)),
        )


@dataclass
class WhiskerSlot:
    slot: int  # 1..4
    state: str  # "IDLE" | "WAIT" | "LISTEN" | "READY" | "COMMITTED"
    wait_cond: str = ""
    listen_cond: str = ""
    preview: str = ""
    flip_us: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"s": self.slot, "st": self.state}
        if self.wait_cond:
            d["w"] = self.wait_cond
        if self.listen_cond:
            d["l"] = self.listen_cond
        if self.preview:
            d["pv"] = self.preview[:28]
        if self.flip_us > 0:
            d["us"] = round(self.flip_us, 1)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WhiskerSlot":
        return cls(
            slot=int(data.get("slot", data.get("s", 1))),
            state=str(data.get("state", data.get("st", "IDLE"))),
            wait_cond=str(data.get("wait_cond", data.get("w", ""))),
            listen_cond=str(data.get("listen_cond", data.get("l", ""))),
            preview=str(data.get("preview", data.get("pv", ""))),
            flip_us=float(data.get("flip_us", data.get("us", 0.0))),
        )


@dataclass
class CoWBranch:
    id: str
    parent: Optional[str]
    label: str
    status: str  # "ACTIVE" | "FORKED" | "MERGED" | "ROLLED_BACK"
    pages: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"i": self.id, "l": self.label, "s": self.status}
        if self.parent is not None:
            d["p"] = self.parent
        if self.pages:
            d["pg"] = list(self.pages)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoWBranch":
        return cls(
            id=str(data.get("id", data.get("i", "b0"))),
            parent=data.get("parent", data.get("p")),
            label=str(data.get("label", data.get("l", ""))),
            status=str(data.get("status", data.get("s", "ACTIVE"))),
            pages=list(data.get("pages", data.get("pg", []))),
        )


@dataclass
class SelfJevState:
    s1: float  # evidence grounding [0, 1]
    s2: float  # latent coherence [0, 1]
    s3: float  # safety / non-taint [0, 1]
    decision: str = "PROCEED"  # "PROCEED" | "HEDGE" | "ESCALATE" | "BLOCK"
    threshold: float = 0.72

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "s1": round(self.s1, 2),
            "s2": round(self.s2, 2),
            "s3": round(self.s3, 2),
            "d": self.decision,
        }
        if self.threshold != 0.72:
            d["th"] = round(self.threshold, 2)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SelfJevState":
        return cls(
            s1=float(data.get("s1", 0.0)),
            s2=float(data.get("s2", 0.0)),
            s3=float(data.get("s3", 0.0)),
            decision=str(data.get("decision", data.get("d", "PROCEED"))),
            threshold=float(data.get("threshold", data.get("th", 0.72))),
        )


@dataclass
class StraceEvent:
    ts_us: int
    op: str
    target: str
    detail: str
    status: str = "OK"  # "OK" | "WARN" | "BLOCK" | "FORK"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u": self.ts_us,
            "o": self.op,
            "t": self.target,
            "d": self.detail[:36],
            "s": self.status,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StraceEvent":
        return cls(
            ts_us=int(data.get("ts_us", data.get("u", 0))),
            op=str(data.get("op", data.get("o", ""))),
            target=str(data.get("target", data.get("t", ""))),
            detail=str(data.get("detail", data.get("d", ""))),
            status=str(data.get("status", data.get("s", "OK"))),
        )


@dataclass
class TokenAttribution:
    text: str
    page_id: str
    color: str
    prob: float = 0.9

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        if compact:
            return {"t": self.text, "p": self.page_id}
        return {
            "t": self.text,
            "p": self.page_id,
            "c": self.color,
            "pr": round(self.prob, 2),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TokenAttribution":
        return cls(
            text=str(data.get("t", data.get("text", ""))),
            page_id=str(data.get("p", data.get("page_id", ""))),
            color=str(data.get("c", data.get("color", "#e2e8f0"))),
            prob=float(data.get("pr", data.get("prob", 0.9))),
        )


@dataclass
class DerefInfo:
    page_id: str
    file_path: str
    line_range: str
    sha256: str
    snippet: str
    highlight_tokens: List[str] = field(default_factory=list)
    sonar_snr: float = 1.0
    logit_lens: List[Tuple[str, float]] = field(default_factory=list)

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        snip = self.snippet[:48] if compact else self.snippet
        if compact:
            return {
                "p": self.page_id,
                "fp": self.file_path,
                "lr": self.line_range,
                "h": self.sha256[:8],
                "sn": snip,
                "hl": list(self.highlight_tokens[:2]),
                "snr": round(self.sonar_snr, 1),
                "ll": [[t, round(p, 2)] for t, p in self.logit_lens[:5]],
            }
        return {
            "page_id": self.page_id,
            "file_path": self.file_path,
            "line_range": self.line_range,
            "sha256": self.sha256,
            "snippet": snip,
            "highlight_tokens": list(self.highlight_tokens),
            "sonar_snr": round(self.sonar_snr, 1),
            "logit_lens": [[t, round(p, 2)] for t, p in self.logit_lens[:5]],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DerefInfo":
        ll_raw = data.get("logit_lens", data.get("ll", []))
        ll = [(str(item[0]), float(item[1])) for item in ll_raw] if ll_raw else []
        return cls(
            page_id=str(data.get("page_id", data.get("p", ""))),
            file_path=str(data.get("file_path", data.get("fp", ""))),
            line_range=str(data.get("line_range", data.get("lr", ""))),
            sha256=str(data.get("sha256", data.get("h", ""))),
            snippet=str(data.get("snippet", data.get("sn", ""))),
            highlight_tokens=list(data.get("highlight_tokens", data.get("hl", []))),
            sonar_snr=float(data.get("sonar_snr", data.get("snr", 1.0))),
            logit_lens=ll,
        )


@dataclass
class KVFrame:
    step: int
    tier: str  # "REFLEX" | "CARTRIDGE" | "PROCEDURAL"
    g1_pct: float
    vram_gib: float
    bf16_vram_gib: float
    leak_mib: float
    pages: List[KVPage]
    zone1: List[Zone1Chip]
    whiskers: List[WhiskerSlot]
    cow_branches: List[CoWBranch]
    self_jev: SelfJevState
    strace: List[StraceEvent]
    sonar_layers: List[float]
    token_stream: List[TokenAttribution]
    deref: DerefInfo
    model: str = "Qwen3-8B-KVHawk-3bit"
    taint_status: str = "CLEAN"  # "CLEAN" | "ALERT" | "BLOCKED"
    frozen: bool = False
    attn_temp: float = 1.0
    timestamp_ms: float = 0.0
    event_note: str = ""
    zone1_irq_state: str = ""  # "" | "GREP" | "WAIT" | "SPEC_FORK" | "IRQ_ACK" | "RESUMED"
    critical_pause_ms: float = 0.0
    bg_micro_encode_ms: float = 0.0
    tokens_saved: int = 0
    usd_saved_sonnet: float = 0.0
    skew_status: str = "OK"
    schema: str = SCHEMA_VERSION

    def live_page_count(self) -> int:
        return sum(1 for p in self.pages if p.live and p.tier != "NVME-PARK" and p.tier != "DEAD")

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        whiskers_out = [
            w.to_dict() for w in self.whiskers
            if (not compact or w.state != "IDLE")
        ]
        strace_slice = self.strace[-1:] if compact else self.strace[-6:]
        tok_slice = self.token_stream[-3:] if compact else self.token_stream[-16:]
        d: Dict[str, Any] = {
            "schema": self.schema,
            "step": self.step,
            "ts_ms": round(self.timestamp_ms, 1),
            "tier": self.tier,
            "g1_pct": round(self.g1_pct, 1),
            "vram_gib": round(self.vram_gib, 2),
            "bf16_vram_gib": round(self.bf16_vram_gib, 2),
            "pages": [p.to_dict(compact=compact) for p in self.pages],
            "whiskers": whiskers_out,
            "cow_branches": [b.to_dict() for b in self.cow_branches],
            "self_jev": self.self_jev.to_dict(),
            "strace": [e.to_dict() for e in strace_slice],
            "sonar_layers": [round(v, 1) for v in self.sonar_layers],
            "token_stream": [t.to_dict(compact=compact) for t in tok_slice],
            "deref": self.deref.to_dict(compact=compact),
        }
        if self.model != "Qwen3-8B-KVHawk-3bit" or not compact:
            d["model"] = self.model
        if self.leak_mib != 0.0 or not compact:
            d["leak_mib"] = round(self.leak_mib, 4)
        if self.zone1:
            d["zone1"] = [z.to_dict() for z in self.zone1]
        if self.taint_status != "CLEAN" or not compact:
            d["taint_status"] = self.taint_status
        if self.frozen or not compact:
            d["frozen"] = self.frozen
        if self.attn_temp != 1.0 or not compact:
            d["attn_temp"] = round(self.attn_temp, 3)
        if self.event_note:
            d["event_note"] = self.event_note[:48] if compact else self.event_note
        if self.zone1_irq_state or not compact:
            d["irq" if compact else "zone1_irq_state"] = self.zone1_irq_state
        if self.critical_pause_ms > 0.0 or not compact:
            d["cp_ms" if compact else "critical_pause_ms"] = round(self.critical_pause_ms, 3)
        if self.bg_micro_encode_ms > 0.0 or not compact:
            d["bg_ms" if compact else "bg_micro_encode_ms"] = round(self.bg_micro_encode_ms, 2)
        if self.tokens_saved > 0 or not compact:
            d["tok_saved" if compact else "tokens_saved"] = int(self.tokens_saved)
        if self.usd_saved_sonnet > 0.0 or not compact:
            d["usd_saved" if compact else "usd_saved_sonnet"] = round(self.usd_saved_sonnet, 6)
        if self.skew_status != "OK" or not compact:
            d["skew" if compact else "skew_status"] = self.skew_status
        return d

    def to_json(self, compact: bool = True) -> str:
        return json.dumps(self.to_dict(compact=compact), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KVFrame":
        whiskers_loaded = {w.slot: w for w in (WhiskerSlot.from_dict(w) for w in data.get("whiskers", []))}
        whiskers = [whiskers_loaded.get(s, WhiskerSlot(s, "IDLE")) for s in (1, 2, 3, 4)]
        pages = [KVPage.from_dict(p) for p in data.get("pages", [])]
        page_colors = {p.id: p.color for p in pages}
        tokens: List[TokenAttribution] = []
        for t in data.get("token_stream", []):
            tok = TokenAttribution.from_dict(t)
            if "c" not in t and "color" not in t and tok.page_id in page_colors:
                tok.color = page_colors[tok.page_id]
            tokens.append(tok)
        return cls(
            schema=str(data.get("schema", SCHEMA_VERSION)),
            step=int(data["step"]),
            timestamp_ms=float(data.get("ts_ms", data.get("timestamp_ms", 0.0))),
            model=str(data.get("model", "Qwen3-8B-KVHawk-3bit")),
            tier=str(data.get("tier", "REFLEX")),
            g1_pct=float(data.get("g1_pct", 13.2)),
            vram_gib=float(data.get("vram_gib", 1.84)),
            bf16_vram_gib=float(data.get("bf16_vram_gib", 9.6)),
            leak_mib=float(data.get("leak_mib", 0.0)),
            taint_status=str(data.get("taint_status", "CLEAN")),
            frozen=bool(data.get("frozen", False)),
            attn_temp=float(data.get("attn_temp", 1.0)),
            pages=pages,
            zone1=[Zone1Chip.from_dict(z) for z in data.get("zone1", [])],
            whiskers=whiskers,
            cow_branches=[CoWBranch.from_dict(b) for b in data.get("cow_branches", [])],
            self_jev=SelfJevState.from_dict(data.get("self_jev", {})),
            strace=[StraceEvent.from_dict(e) for e in data.get("strace", [])],
            sonar_layers=[float(v) for v in data.get("sonar_layers", [])],
            token_stream=tokens,
            deref=DerefInfo.from_dict(data.get("deref", {})),
            event_note=str(data.get("event_note", "")),
            zone1_irq_state=str(data.get("zone1_irq_state", data.get("irq", ""))),
            critical_pause_ms=float(data.get("critical_pause_ms", data.get("cp_ms", 0.0))),
            bg_micro_encode_ms=float(data.get("bg_micro_encode_ms", data.get("bg_ms", 0.0))),
            tokens_saved=int(data.get("tokens_saved", data.get("tok_saved", 0))),
            usd_saved_sonnet=float(data.get("usd_saved_sonnet", data.get("usd_saved", 0.0))),
            skew_status=str(data.get("skew_status", data.get("skew", "OK"))),
        )

    @classmethod
    def from_json(cls, line: str) -> "KVFrame":
        return cls.from_dict(json.loads(line))


def save_trace_jsonl(path: Path | str, frames: List[KVFrame], compact: bool = True) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    name = out.name.lower()
    if name.endswith(".gz"):
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            for frame in frames:
                fh.write(frame.to_json(compact=compact) + "\n")
        return out
    if name.endswith(".zst"):
        try:
            import zstandard as zstd  # type: ignore[import-not-found]

            cctx = zstd.ZstdCompressor()
            payload = "".join(frame.to_json(compact=compact) + "\n" for frame in frames).encode("utf-8")
            out.write_bytes(cctx.compress(payload))
            return out
        except ImportError:
            # Graceful stdlib gzip fallback with .jsonl.gz extension
            gz_out = out.with_suffix(".gz")
            with gzip.open(gz_out, "wt", encoding="utf-8") as fh:
                for frame in frames:
                    fh.write(frame.to_json(compact=compact) + "\n")
            return gz_out
    with out.open("w", encoding="utf-8") as fh:
        for frame in frames:
            fh.write(frame.to_json(compact=compact) + "\n")
    return out


def load_trace_jsonl(path: Path | str) -> List[KVFrame]:
    src = Path(path)
    name = src.name.lower()
    frames: List[KVFrame] = []
    if name.endswith(".gz"):
        with gzip.open(src, "rt", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if line:
                    frames.append(KVFrame.from_json(line))
        return frames
    if name.endswith(".zst"):
        import zstandard as zstd  # type: ignore[import-not-found]

        dctx = zstd.ZstdDecompressor()
        text = dctx.decompress(src.read_bytes()).decode("utf-8")
        for raw in text.splitlines():
            line = raw.strip()
            if line:
                frames.append(KVFrame.from_json(line))
        return frames
    with src.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            frames.append(KVFrame.from_json(line))
    return frames


class KVStreamServer:
    """Lightweight stdlib HTTP server exposing SSE `/v1/kv/stream`, `/v1/kv/snapshot`, and `/v1/kv/cmd`."""

    def __init__(
        self,
        get_frame: Callable[[], KVFrame],
        handle_cmd: Callable[[Dict[str, Any]], Dict[str, Any]],
        host: str = "127.0.0.1",
        port: int = 0,
        handle_speculate: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        get_deviance: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        self._get_frame = get_frame
        self._handle_cmd = handle_cmd
        self._handle_speculate = handle_speculate
        self._get_deviance = get_deviance
        self._host = host
        self._port = port
        self._subscribers: List[queue.Queue[str]] = []
        self._sub_lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    @property
    def url(self) -> str:
        if self._httpd is None:
            return f"http://{self._host}:{self._port}"
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def publish(self, frame: KVFrame) -> None:
        payload = frame.to_json(compact=True)
        with self._sub_lock:
            dead: List[queue.Queue[str]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def start(self) -> str:
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path.startswith("/v1/kv/snapshot"):
                    frame = server_ref._get_frame()
                    self._send_json(HTTPStatus.OK, frame.to_dict(compact=True))
                    return

                if self.path.startswith("/v1/kv/deviance"):
                    if server_ref._get_deviance is not None:
                        self._send_json(HTTPStatus.OK, server_ref._get_deviance())
                    else:
                        self._send_json(HTTPStatus.NOT_IMPLEMENTED, {"error": "Deviance monitor not attached"})
                    return

                if self.path.startswith("/v1/kv/stream"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    q: queue.Queue[str] = queue.Queue(maxsize=64)
                    with server_ref._sub_lock:
                        server_ref._subscribers.append(q)

                    try:
                        initial = server_ref._get_frame().to_json(compact=True)
                        self.wfile.write(f"event: kv_frame\ndata: {initial}\n\n".encode("utf-8"))
                        self.wfile.flush()

                        while not server_ref._stop_event.is_set():
                            try:
                                msg = q.get(timeout=0.5)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            self.wfile.write(f"event: kv_frame\ndata: {msg}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with server_ref._sub_lock:
                            if q in server_ref._subscribers:
                                server_ref._subscribers.remove(q)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

            def do_POST(self) -> None:
                if self.path.startswith("/v1/kv/cmd"):
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    try:
                        cmd = json.loads(raw.decode("utf-8"))
                    except json.JSONDecodeError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    result = server_ref._handle_cmd(cmd)
                    updated = server_ref._get_frame()
                    server_ref.publish(updated)
                    self._send_json(HTTPStatus.OK, {"ok": True, "result": result, "step": updated.step})
                    return

                if self.path.startswith("/v1/kv/speculate"):
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    try:
                        payload = json.loads(raw.decode("utf-8"))
                    except json.JSONDecodeError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    if server_ref._handle_speculate is None:
                        self._send_json(HTTPStatus.NOT_IMPLEMENTED, {"ok": False, "error": "Speculation not attached"})
                        return
                    res = server_ref._handle_speculate(payload)
                    if payload.get("action") == "commit":
                        server_ref.publish(server_ref._get_frame())
                    self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

        self._stop_event.clear()
        self._httpd = ThreadingHTTPServer((self._host, self._port), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        self._stop_event.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class KVStreamClient:
    """Stdlib HTTP client for `/v1/kv/snapshot`, `/v1/kv/cmd`, and SSE `/v1/kv/stream`."""

    def __init__(self, base_url: str, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def snapshot(self) -> KVFrame:
        req = urllib.request.Request(f"{self.base_url}/v1/kv/snapshot", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return KVFrame.from_dict(data)

    def send_cmd(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        payload = json.dumps(cmd).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/kv/cmd",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def speculate(self, ops: Optional[List[Dict[str, Any]]] = None, action: str = "preview") -> Dict[str, Any]:
        body: Dict[str, Any] = {"action": action}
        if ops is not None:
            body["ops"] = ops
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/kv/speculate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def deviance(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/v1/kv/deviance", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def stream_frames(self, max_frames: Optional[int] = None) -> Iterator[KVFrame]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/kv/stream",
            headers={"Accept": "text/event-stream"},
            method="GET",
        )
        count = 0
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload:
                        yield KVFrame.from_json(payload)
                        count += 1
                        if max_frames is not None and count >= max_frames:
                            break
