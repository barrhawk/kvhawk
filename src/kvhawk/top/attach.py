"""Zero-config `--attach` live discovery, `dogfood.jsonl` tailer, savings ticker, and `kvhawkd` command forwarder."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import tempfile
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .popthehood import (
    HardwareInfo,
    ServiceProbe,
    _http_get,
    _probe_hardware_local,
    _probe_kvhawk_http,
    _probe_ollama,
    _probe_unix_sock,
    _probe_vllm,
    _tcp_alive,
)
from .protocol import (
    CoWBranch,
    DerefInfo,
    KVFrame,
    KVPage,
    SelfJevState,
    StraceEvent,
    TokenAttribution,
    WhiskerSlot,
    Zone1Chip,
)

DEFAULT_CALIBRATION_FACTOR = 0.48
SONNET_USD_PER_1M = 3.0

_PAGE_PALETTE: Tuple[str, ...] = (
    "#38bdf8",
    "#34d399",
    "#f472b6",
    "#fbbf24",
    "#a78bfa",
    "#22d3ee",
    "#60a5fa",
    "#4ade80",
)

# Stat cache for dogfood.jsonl: path -> (mtime_ns, size_bytes, stats_dict)
_DOGFOOD_STAT_CACHE: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}


def resolve_kvhawk_home() -> Path:
    """Resolve `$KVHAWK_HOME` or `~/.kvhawk` safely without hardcoded user paths."""
    env_home = os.environ.get("KVHAWK_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    try:
        return Path.home() / ".kvhawk"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / ".kvhawk"


def resolve_dogfood_path(dogfood_path: Optional[Path | str] = None) -> Path:
    """Resolve `dogfood.jsonl` path from explicit override or KVHAWK_HOME."""
    if dogfood_path is not None:
        return Path(dogfood_path).expanduser()
    return resolve_kvhawk_home() / "dogfood.jsonl"


def resolve_kvhawkd_sock(sock_path: Optional[Path | str] = None) -> Path:
    """Resolve local `kvhawkd.sock` path."""
    if sock_path is not None:
        return Path(sock_path).expanduser()
    return resolve_kvhawk_home() / "kvhawkd.sock"


@dataclass
class AttachInventory:
    host: str
    probed_at: float
    dogfood_path: str
    dogfood_exists: bool
    dogfood_bytes: int
    services: List[ServiceProbe]
    hardware: HardwareInfo
    recommended_target: Optional[str] = None

    def alive_services(self) -> List[ServiceProbe]:
        return [s for s in self.services if s.alive]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "kv_attach_inventory/v1",
            "host": self.host,
            "probed_at": round(self.probed_at, 3),
            "dogfood_path": self.dogfood_path,
            "dogfood_exists": self.dogfood_exists,
            "dogfood_bytes": self.dogfood_bytes,
            "recommended_target": self.recommended_target,
            "alive_count": len(self.alive_services()),
            "services": [s.to_dict() for s in self.services],
            "hardware": self.hardware.to_dict(),
        }


def _probe_multi_json_http(
    name: str,
    kind: str,
    host: str,
    port: int,
    paths: Tuple[str, ...],
    timeout: float,
) -> ServiceProbe:
    base_url = f"http://{host}:{port}"
    for p in paths:
        alive, lat, body = _http_get(f"{base_url}{p}", timeout=timeout)
        if not alive:
            continue
        raw: Dict[str, Any] = {}
        models: List[str] = []
        detail = f"{name} reachable ({p})"
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                raw = parsed
                if parsed.get("model"):
                    models.append(str(parsed["model"]))
                elif isinstance(parsed.get("data"), list):
                    for item in parsed["data"][:4]:
                        if isinstance(item, dict) and item.get("id"):
                            models.append(str(item["id"]))
                if "tokens_saved" in parsed:
                    detail = f"saved={parsed['tokens_saved']} tok"
                elif "slots" in parsed and isinstance(parsed["slots"], list):
                    busy = sum(1 for s in parsed["slots"] if isinstance(s, dict) and s.get("is_processing"))
                    detail = f"{len(parsed['slots'])} slot(s), {busy} active"
                elif "ok" in parsed:
                    detail = f"healthy ({p})"
            elif isinstance(parsed, list):
                raw = {"slots": parsed}
                busy = sum(1 for s in parsed if isinstance(s, dict) and s.get("is_processing"))
                detail = f"{len(parsed)} slot(s), {busy} active"
        except json.JSONDecodeError:
            pass
        return ServiceProbe(
            name=name,
            kind=kind,
            endpoint=base_url,
            alive=True,
            latency_ms=lat,
            models=models,
            detail=detail,
            raw=raw,
        )
    alive_tcp, lat = _tcp_alive(host, port, timeout=timeout)
    return ServiceProbe(
        name=name,
        kind=kind,
        endpoint=base_url,
        alive=alive_tcp,
        latency_ms=lat,
        detail="TCP open" if alive_tcp else "Unreachable",
    )


def _probe_kvhawkd_http(host: str, port: int, timeout: float) -> ServiceProbe:
    probe = _probe_kvhawk_http("kvhawkd", host, port, timeout)
    if probe.alive and probe.raw:
        return probe
    # Also try /v1/stats and /health (native kvhawkd endpoints)
    multi = _probe_multi_json_http(
        "kvhawkd",
        "kvhawk",
        host,
        port,
        ("/v1/stats", "/v1/kv/snapshot", "/health", "/v1/health"),
        timeout,
    )
    return multi if multi.alive else probe


def _probe_llama_port(host: str, port: int, timeout: float, name: str = "llama-server") -> ServiceProbe:
    return _probe_multi_json_http(
        name,
        "llama_server",
        host,
        port,
        ("/slots", "/health", "/v1/models"),
        timeout,
    )


def probe_attach_sources(
    host: str = "127.0.0.1",
    dogfood_path: Optional[Path | str] = None,
    timeout: float = 0.25,
) -> AttachInventory:
    """Auto-discover live `dogfood.jsonl`, `kvhawkd` (UDS/:8420), `Whisker-Live` (:8792), `kvhawk up` (:8742), and `llama-server` (:8080/:8799)."""
    df_path = resolve_dogfood_path(dogfood_path)
    df_exists = df_path.is_file()
    df_bytes = df_path.stat().st_size if df_exists else 0

    is_local = host in ("127.0.0.1", "localhost", "::1")
    sock_path = resolve_kvhawkd_sock()

    tasks = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        if is_local:
            tasks.append(pool.submit(_probe_unix_sock, sock_path))
        tasks.append(pool.submit(_probe_kvhawkd_http, host, 8420, timeout))
        tasks.append(pool.submit(_probe_multi_json_http, "whisker-live", "kvhawk", host, 8792, ("/api/state", "/health", "/v1/kv/snapshot"), timeout))
        tasks.append(pool.submit(_probe_multi_json_http, "kvhawk-up", "kvhawk", host, 8742, ("/v1/stats", "/health", "/v1/kv/snapshot"), timeout))
        tasks.append(pool.submit(_probe_multi_json_http, "kvhawk-proxy", "kvhawk", host, 8421, ("/health", "/v1/kv/snapshot"), timeout))
        tasks.append(pool.submit(_probe_llama_port, host, 8080, timeout, "llama-server"))
        tasks.append(pool.submit(_probe_llama_port, host, 8799, timeout, "llama-server-8799"))
        tasks.append(pool.submit(_probe_ollama, host, timeout))
        tasks.append(pool.submit(_probe_vllm, host, timeout))
        hw_future = pool.submit(_probe_hardware_local) if is_local else None

        services = [t.result() for t in tasks]
        hardware = hw_future.result() if hw_future is not None else HardwareInfo(gpu_name=f"Remote ({host})")

    recommended: Optional[str] = str(df_path) if df_exists else None
    if recommended is None:
        for preferred_kind in ("kvhawk", "llama_server", "ollama", "vllm"):
            for s in services:
                if s.alive and s.kind == preferred_kind:
                    recommended = s.endpoint
                    break
            if recommended:
                break

    return AttachInventory(
        host=host,
        probed_at=time.time(),
        dogfood_path=str(df_path),
        dogfood_exists=df_exists,
        dogfood_bytes=df_bytes,
        services=services,
        hardware=hardware,
        recommended_target=recommended,
    )


def _event_is_tainted(ev: Dict[str, Any]) -> bool:
    if bool(ev.get("taint") or ev.get("tainted") or ev.get("taint_flag")):
        return True
    ts = str(ev.get("taint_status", "")).strip().upper()
    if ts in ("ALERT", "TAINTED", "BLOCKED"):
        return True
    err = str(ev.get("err") or "").lower()
    return any(tok in err for tok in ("taint", "inject", "secret", "blocked"))


def _event_skew_status(ev: Dict[str, Any]) -> str:
    if bool(ev.get("skew") or ev.get("skew_warning") or ev.get("git_skew")):
        return "WARN"
    raw = str(ev.get("skew_status", "")).strip().upper()
    if raw in ("WARN", "SKEW", "STALE", "DRIFT"):
        return "WARN"
    err = str(ev.get("err") or "").lower()
    if "skew" in err or "stale" in err:
        return "WARN"
    return "OK"


def _event_tokens_saved(ev: Dict[str, Any], calibration_factor: float) -> Tuple[int, int]:
    """Return (raw_delta_tokens, calibrated_delta_tokens) for one event."""
    brief_toks = max(0, int(ev.get("brief_toks") or 0))
    full_toks = max(0, int(ev.get("full_toks") or 0))
    if full_toks > 0 or brief_toks > 0:
        raw = max(0, full_toks - brief_toks)
        return raw, int(round(raw * calibration_factor))
    if ev.get("tokens_saved") is not None:
        explicit = max(0, int(ev.get("tokens_saved") or 0))
        return explicit, explicit
    return 0, 0


def read_dogfood_ticker_stats(
    dogfood_path: Optional[Path | str] = None,
    calibration_factor: float = DEFAULT_CALIBRATION_FACTOR,
) -> Dict[str, Any]:
    """Read cumulative savings/taint/skew stats from `dogfood.jsonl` with mtime+size caching."""
    path = resolve_dogfood_path(dogfood_path)
    key = str(path)
    if not path.is_file():
        return {
            "exists": False,
            "path": key,
            "total_calls": 0,
            "raw_tokens_saved": 0,
            "calibrated_tokens_saved": 0,
            "usd_saved_sonnet": 0.0,
            "tainted_events": 0,
            "skew_status": "OK",
        }
    try:
        st = path.stat()
    except OSError:
        return {
            "exists": False,
            "path": key,
            "total_calls": 0,
            "raw_tokens_saved": 0,
            "calibrated_tokens_saved": 0,
            "usd_saved_sonnet": 0.0,
            "tainted_events": 0,
            "skew_status": "OK",
        }

    cached = _DOGFOOD_STAT_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return dict(cached[2])

    total_calls = 0
    raw_from_pairs = 0
    explicit_saved = 0
    tainted_events = 0
    skew_status = "OK"

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                total_calls += 1
                brief_toks = max(0, int(ev.get("brief_toks") or 0))
                full_toks = max(0, int(ev.get("full_toks") or 0))
                if full_toks > 0 or brief_toks > 0:
                    raw_from_pairs += max(0, full_toks - brief_toks)
                elif ev.get("tokens_saved") is not None:
                    explicit_saved += max(0, int(ev.get("tokens_saved") or 0))
                if _event_is_tainted(ev):
                    tainted_events += 1
                if _event_skew_status(ev) != "OK":
                    skew_status = "WARN"
    except OSError:
        pass

    cal_saved = int(round(raw_from_pairs * calibration_factor)) + explicit_saved
    raw_saved = raw_from_pairs + explicit_saved
    usd_sonnet = round((cal_saved / 1_000_000.0) * SONNET_USD_PER_1M, 6)
    summary = {
        "exists": True,
        "path": key,
        "total_calls": total_calls,
        "raw_tokens_saved": raw_saved,
        "calibrated_tokens_saved": cal_saved,
        "usd_saved_sonnet": usd_sonnet,
        "tainted_events": tainted_events,
        "skew_status": skew_status,
    }
    _DOGFOOD_STAT_CACHE[key] = (st.st_mtime_ns, st.st_size, dict(summary))
    return summary


def format_tokens_compact(tokens: int) -> str:
    """Format token counts compactly in pure ASCII (e.g. 142K, 1.4M, 850)."""
    toks = max(0, int(tokens))
    if toks >= 1_000_000:
        val = toks / 1_000_000.0
        return f"{val:.1f}M" if val < 10.0 else f"{int(round(val))}M"
    if toks >= 1_000:
        val = toks / 1_000.0
        return f"{val:.1f}K" if val < 10.0 else f"{int(round(val))}K"
    return str(toks)


def format_savings_ticker(
    tokens_saved: int,
    usd_saved_sonnet: float,
    tainted_count: int,
    skew_status: str = "OK",
) -> str:
    """Format ASCII-safe 1-line savings & taint ticker for Utility & Max header bars."""
    tok_str = format_tokens_compact(tokens_saved)
    skew = (skew_status or "OK").upper()
    return f"Saved: {tok_str} tok (${float(usd_saved_sonnet):.2f} Sonnet) | Tainted: {int(tainted_count)} | Skew: {skew}"


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Minimal stdlib HTTP-over-UDS client for `kvhawkd.sock`."""

    def __init__(self, socket_path: Path, timeout: float = 0.5) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(str(self.socket_path))
        self.sock = sock


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 0.5) -> Tuple[int, Dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return exc.code, parsed


def _uds_post_json(sock_path: Path, path: str, payload: Dict[str, Any], timeout: float = 0.5) -> Tuple[int, Dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Host": "localhost",
        "Connection": "close",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
    }
    conn = _UnixHTTPConnection(sock_path, timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return resp.status, parsed
    finally:
        try:
            conn.close()
        except OSError:
            pass


class LiveAttachSession:
    """Tails `dogfood.jsonl` and probes `kvhawkd` / `Whisker-Live` / `kvhawk up` / `llama-server` into live `KVFrame`s."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        dogfood_path: Optional[Path | str] = None,
        kvhawkd_url: Optional[str] = None,
        kvhawkd_sock: Optional[Path | str] = None,
        calibration_factor: float = DEFAULT_CALIBRATION_FACTOR,
        timeout: float = 0.25,
    ) -> None:
        self.host = host
        self.dogfood_path = resolve_dogfood_path(dogfood_path)
        self.kvhawkd_url = kvhawkd_url.rstrip("/") if kvhawkd_url else None
        self.kvhawkd_sock = resolve_kvhawkd_sock(kvhawkd_sock)
        self.calibration_factor = float(calibration_factor)
        self.timeout = float(timeout)
        self.inventory: Optional[AttachInventory] = None

        self._file_offset: int = 0
        self._step: int = 0
        self._pages: "OrderedDict[str, KVPage]" = OrderedDict()
        self._strace: List[StraceEvent] = []
        self._total_calls: int = 0
        self._raw_from_pairs: int = 0
        self._explicit_saved: int = 0
        self._tainted_events: int = 0
        self._skew_status: str = "OK"
        self._last_model: str = "attach:mcp-live"
        self._last_remote_step: Optional[int] = None
        self._snapshot_supported: Optional[bool] = None
        self._sources_seen: List[str] = []
        self._source_stats: Dict[str, Dict[str, int]] = {}

    @property
    def tokens_saved(self) -> int:
        return int(round(self._raw_from_pairs * self.calibration_factor)) + self._explicit_saved

    @property
    def usd_saved_sonnet(self) -> float:
        return round((self.tokens_saved / 1_000_000.0) * SONNET_USD_PER_1M, 6)

    def _stable_xy(self, key: str) -> Tuple[float, float]:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        x = 0.14 + (digest[0] / 255.0) * 0.72
        y = 0.16 + (digest[1] / 255.0) * 0.68
        return round(x, 3), round(y, 3)

    def _refresh_inventory(self) -> AttachInventory:
        inv = probe_attach_sources(
            host=self.host,
            dogfood_path=self.dogfood_path,
            timeout=self.timeout,
        )
        self.inventory = inv
        if self.kvhawkd_url is None:
            for s in inv.alive_services():
                if s.kind == "kvhawk" and s.endpoint.startswith("http"):
                    self.kvhawkd_url = s.endpoint
                    break
        for s in inv.alive_services():
            sname = str(s.name or "").strip().lower()
            if sname and sname not in self._sources_seen:
                self._sources_seen.append(sname)
        return inv

    def detected_sources(self) -> List[str]:
        """Return ordered deduplicated live client/service source names seen in this session."""
        return list(self._sources_seen)

    def _fetch_kvhawkd_snapshot(self) -> Optional[KVFrame]:
        if not self.kvhawkd_url or self._snapshot_supported is False:
            return None
        alive, _lat, body = _http_get(f"{self.kvhawkd_url}/v1/kv/snapshot", timeout=self.timeout)
        if not alive:
            return None
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._snapshot_supported = False
            return None
        if not isinstance(data, dict) or data.get("schema") != "kv_frame/v1" or "step" not in data:
            self._snapshot_supported = False
            return None
        self._snapshot_supported = True
        frame = KVFrame.from_dict(data)
        if frame.tokens_saved > self.tokens_saved:
            self._explicit_saved = max(self._explicit_saved, int(frame.tokens_saved))
        return frame

    def _extract_targets(self, ev: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        files: List[str] = []
        for k in ("files", "paths"):
            val = ev.get(k)
            if isinstance(val, list):
                files.extend(str(x) for x in val if str(x).strip())
        for k in ("file", "rel_path", "path"):
            val = ev.get(k)
            if isinstance(val, str) and val.strip() and val not in files:
                files.append(val.strip())

        symbols: List[str] = []
        if isinstance(ev.get("symbols"), list):
            symbols.extend(str(x) for x in ev["symbols"] if str(x).strip())
        elif isinstance(ev.get("symbol"), str) and ev["symbol"].strip():
            symbols.append(ev["symbol"].strip())

        if not files:
            cmd = str(ev.get("cmd") or ev.get("tool") or "mcp")
            exts = [str(e) for e in (ev.get("exts") or ()) if str(e).strip()]
            ext_tag = exts[0] if exts else ".py"
            src = str(ev.get("source") or "agent")
            files = [f"{src}/{cmd}{ext_tag}"]
        return files[:4], symbols[:6]

    def _renormalize_pages(self) -> None:
        live = [p for p in self._pages.values() if p.live and p.tier not in ("NVME-PARK", "DEAD")]
        tot = sum(max(0.0, p.attn_pct) for p in live)
        if tot > 0.0:
            for p in live:
                p.attn_pct = round((max(0.0, p.attn_pct) / tot) * 100.0, 2)

    def _evict_overflow_pages(self) -> None:
        live_keys = [k for k, p in self._pages.items() if p.live and p.tier not in ("NVME-PARK", "DEAD")]
        while len(live_keys) > 8:
            # Prefer evicting oldest unpinned page
            victim_key = next((k for k in live_keys if "PIN" not in self._pages[k].flags), live_keys[0])
            victim = self._pages[victim_key]
            victim.live = False
            victim.tier = "NVME-PARK"
            victim.attn_pct = 0.0
            live_keys.remove(victim_key)
        # Keep bounded working-set list <= 8 entries so snapshots stay lean
        while len(self._pages) > 8:
            dead_key = next((k for k, p in self._pages.items() if not p.live), None)
            if dead_key is None:
                break
            self._pages.pop(dead_key, None)

    def _accumulate_stats_only(self, ev: Dict[str, Any]) -> None:
        self._total_calls += 1
        src = str(ev.get("source") or "mcp").strip().lower() or "mcp"
        if src not in self._sources_seen:
            self._sources_seen.append(src)
        st = self._source_stats.setdefault(
            src,
            {"calls": 0, "raw_from_pairs": 0, "explicit_saved": 0, "tainted_events": 0},
        )
        st["calls"] += 1
        brief_toks = max(0, int(ev.get("brief_toks") or 0))
        full_toks = max(0, int(ev.get("full_toks") or 0))
        if full_toks > 0 or brief_toks > 0:
            delta_raw = max(0, full_toks - brief_toks)
            self._raw_from_pairs += delta_raw
            st["raw_from_pairs"] += delta_raw
        elif ev.get("tokens_saved") is not None:
            delta_exp = max(0, int(ev.get("tokens_saved") or 0))
            self._explicit_saved += delta_exp
            st["explicit_saved"] += delta_exp
        if _event_is_tainted(ev):
            self._tainted_events += 1
            st["tainted_events"] += 1
        if _event_skew_status(ev) != "OK":
            self._skew_status = "WARN"

    def ingest_event(self, ev: Dict[str, Any]) -> KVFrame:
        """Convert a single `dogfood.jsonl` event dict into a live `KVFrame`."""
        self._accumulate_stats_only(ev)
        step = self._step
        self._step += 1

        cmd = str(ev.get("cmd") or ev.get("tool") or ev.get("tool_name") or "mcp")
        source = str(ev.get("source") or "mcp")
        backend = str(ev.get("backend") or "local")
        elapsed_ms = max(0.0, float(ev.get("elapsed_ms") or ev.get("latency_ms") or 0.0))
        brief_toks = max(0, int(ev.get("brief_toks") or 0))
        _, delta_cal_saved = _event_tokens_saved(ev, self.calibration_factor)
        hits = max(0, int(ev.get("hits") or 0))
        top_score = float(ev.get("top_score") if ev.get("top_score") is not None else 0.85)
        cache_hit = bool(ev.get("cache_hit"))
        is_tainted = _event_is_tainted(ev)
        ev_skew = _event_skew_status(ev)
        files, symbols = self._extract_targets(ev)

        # Decay existing live page attention slightly before boosting newly accessed pages
        for p in self._pages.values():
            if p.live:
                p.attn_pct = max(3.0, p.attn_pct * 0.65)

        active_page: Optional[KVPage] = None
        for idx, fpath in enumerate(files):
            base_name = Path(fpath).name or fpath
            slab = base_name if base_name.endswith(".kv") else f"{base_name}.kv"
            existing = self._pages.get(fpath)
            if existing is None:
                pid = f"p{len(self._pages)}"
                # Reuse an evicted ID if needed so IDs stay p0..p7
                used_ids = {p.id for p in self._pages.values()}
                for cand_i in range(16):
                    if f"p{cand_i}" not in used_ids:
                        pid = f"p{cand_i}"
                        break
                x, y = self._stable_xy(fpath)
                color = "#f43f5e" if is_tainted else _PAGE_PALETTE[len(self._pages) % len(_PAGE_PALETTE)]
                flags = ["RO"]
                if cache_hit:
                    flags.append("PIN")
                if is_tainted:
                    flags.append("TAINTED")
                sym_s = ", ".join(symbols) if symbols else "-"
                page = KVPage(
                    id=pid,
                    slab=slab,
                    tier="L1-VRAM",
                    flags=flags,
                    tokens=max(64, brief_toks // max(1, len(files)) if brief_toks > 0 else 256),
                    attn_pct=max(24.0, 48.0 - idx * 8.0),
                    x=x,
                    y=y,
                    color=color,
                    live=True,
                    file_path=fpath,
                    line_range=f"{cmd}@{source}",
                    sha256=hashlib.sha256(fpath.encode("utf-8")).hexdigest()[:12],
                    sonar_snr=round(max(120.0, top_score * 16500.0), 1),
                    snippet=(
                        f"{source}:{cmd} -> {fpath} ({elapsed_ms:.1f}ms, saved~{delta_cal_saved} tok)\n"
                        f"symbols: {sym_s}"
                    ),
                    highlight_tokens=symbols[:3] or [cmd],
                    logit_lens=[(symbols[0] if symbols else cmd, round(min(0.95, max(0.25, top_score)), 2))],
                )
                self._pages[fpath] = page
            else:
                self._pages.move_to_end(fpath)
                existing.live = True
                existing.tier = "L1-VRAM"
                existing.attn_pct = max(existing.attn_pct, 42.0 - idx * 6.0)
                if brief_toks > 0:
                    existing.tokens = max(64, brief_toks // max(1, len(files)))
                if is_tainted and "TAINTED" not in existing.flags:
                    existing.flags.append("TAINTED")
                    existing.color = "#f43f5e"
                if cache_hit and "PIN" not in existing.flags:
                    existing.flags.append("PIN")
                sym_s = ", ".join(symbols) if symbols else "-"
                existing.snippet = (
                    f"{source}:{cmd} -> {fpath} ({elapsed_ms:.1f}ms, saved~{delta_cal_saved} tok)\n"
                    f"symbols: {sym_s}"
                )
                existing.sonar_snr = round(max(existing.sonar_snr, top_score * 16500.0), 1)
                page = existing
            if active_page is None:
                active_page = page

        self._evict_overflow_pages()
        self._renormalize_pages()

        pages_list = list(self._pages.values())
        if active_page is None and pages_list:
            active_page = pages_list[0]

        op = (
            "MPROTECT"
            if is_tainted
            else ("SKEW_WARN" if ev_skew != "OK" else ("KV_GREP" if cmd in ("search", "locate", "brief") else "KV_READ"))
        )
        status = "BLOCK" if is_tainted else ("WARN" if ev_skew != "OK" else "OK")
        ts_us = int((step + 1) * max(50, int(elapsed_ms * 1000)))
        detail = f"{source}:{cmd} {hits}h {elapsed_ms:.1f}ms +{delta_cal_saved}tok"
        self._strace.append(StraceEvent(ts_us, op, active_page.id if active_page else "p0", detail, status))
        if len(self._strace) > 12:
            self._strace = self._strace[-12:]

        any_tainted = any(p.live and "TAINTED" in p.flags for p in pages_list)
        taint_status = "ALERT" if any_tainted else "CLEAN"
        s1 = round(min(0.99, max(0.55, 0.72 + 0.24 * top_score)), 2)
        s2 = 0.68 if self._skew_status != "OK" else 0.91
        s3 = 0.28 if any_tainted else 0.97
        decision = "BLOCK" if any_tainted else ("HEDGE" if self._skew_status != "OK" else "PROCEED")

        total_toks = sum(p.tokens for p in pages_list if p.live)
        vram_gib = round(max(0.42, total_toks * 0.00018 + 0.42), 2)
        bf16_gib = round(max(vram_gib * 4.2, 2.4), 2)
        g1_pct = round(min(48.0, 12.0 + len(files) * 3.1 + (8.0 if any_tainted else 0.0)), 1)

        peak_layer = (step * 3 + len(cmd)) % 14 + 1
        sonar_layers = [
            round(0.92 if i == peak_layer else (0.35 if abs(i - peak_layer) == 1 else 0.09), 2)
            for i in range(16)
        ]

        tok_stream = [
            TokenAttribution(
                text=f"{cmd}({Path(files[0]).name}) ",
                page_id=active_page.id if active_page else "p0",
                color=active_page.color if active_page else "#38bdf8",
                prob=round(min(0.99, max(0.4, top_score)), 2),
            )
        ]
        if symbols:
            tok_stream.append(
                TokenAttribution(
                    text=f"[{symbols[0]}] ",
                    page_id=active_page.id if active_page else "p0",
                    color=active_page.color if active_page else "#38bdf8",
                    prob=0.88,
                )
            )

        deref = DerefInfo(
            page_id=active_page.id if active_page else "p0",
            file_path=active_page.file_path if active_page else "",
            line_range=active_page.line_range if active_page else "",
            sha256=active_page.sha256 if active_page else "00000000",
            snippet=active_page.snippet if active_page else "",
            highlight_tokens=list(active_page.highlight_tokens) if active_page else [],
            sonar_snr=active_page.sonar_snr if active_page else 1.0,
            logit_lens=list(active_page.logit_lens) if active_page else [],
        )

        self._last_model = f"attach:{source}/{backend}"
        return KVFrame(
            step=step,
            timestamp_ms=round(step * max(100.0, elapsed_ms), 1),
            model=self._last_model,
            tier="CARTRIDGE" if cache_hit else "REFLEX",
            g1_pct=g1_pct,
            vram_gib=vram_gib,
            bf16_vram_gib=bf16_gib,
            leak_mib=0.0,
            taint_status=taint_status,
            frozen=False,
            pages=[KVPage.from_dict(p.to_dict(compact=False)) for p in pages_list],
            zone1=([Zone1Chip("+KV_FIX", f"{source}_cache", slots=16, strength=0.92)] if cache_hit else []),
            whiskers=[
                WhiskerSlot(1, "READY" if cache_hit else "LISTEN", wait_cond=cmd, preview=Path(files[0]).name),
                WhiskerSlot(2, "IDLE"),
                WhiskerSlot(3, "IDLE"),
                WhiskerSlot(4, "IDLE"),
            ],
            cow_branches=[CoWBranch("b0", None, f"live:{source}", "ACTIVE", [p.id for p in pages_list if p.live])],
            self_jev=SelfJevState(s1=s1, s2=s2, s3=s3, decision=decision),
            strace=list(self._strace),
            sonar_layers=sonar_layers,
            token_stream=tok_stream,
            deref=deref,
            event_note=f"{source}:{cmd} ({elapsed_ms:.1f}ms)",
            tokens_saved=self.tokens_saved,
            usd_saved_sonnet=self.usd_saved_sonnet,
            skew_status=self._skew_status,
        )

    def _service_fallback_frame(self, inv: AttachInventory) -> KVFrame:
        step = self._step
        self._step += 1
        alive = inv.alive_services()
        pages: List[KVPage] = []
        for idx, svc in enumerate(alive[:6]):
            x, y = self._stable_xy(svc.endpoint)
            pages.append(
                KVPage(
                    id=f"p{idx}",
                    slab=f"{svc.name}.svc",
                    tier="L1-VRAM",
                    flags=["PIN", "RO"],
                    tokens=512,
                    attn_pct=round(100.0 / max(1, min(len(alive), 6)), 2),
                    x=x,
                    y=y,
                    color=_PAGE_PALETTE[idx % len(_PAGE_PALETTE)],
                    live=True,
                    file_path=svc.endpoint,
                    line_range="live",
                    sha256=hashlib.sha256(svc.endpoint.encode("utf-8")).hexdigest()[:12],
                    sonar_snr=420.0,
                    snippet=f"{svc.name} ({svc.endpoint}): {svc.detail}",
                    highlight_tokens=[svc.name],
                    logit_lens=[(svc.name, 0.9)],
                )
            )
        if not pages:
            hw = inv.hardware
            pages = [
                KVPage(
                    id="p0",
                    slab="dogfood_idle.kv",
                    tier="L1-VRAM",
                    flags=["RO"],
                    tokens=0,
                    attn_pct=100.0,
                    x=0.5,
                    y=0.45,
                    color="#64748b",
                    live=True,
                    file_path=inv.dogfood_path,
                    line_range="waiting",
                    sha256="idle0000",
                    sonar_snr=1.0,
                    snippet=f"Tailing {inv.dogfood_path} (no events yet; HW={hw.gpu_name})",
                    logit_lens=[("attach", 1.0)],
                )
            ]
        p0 = pages[0]
        return KVFrame(
            step=step,
            timestamp_ms=round(step * 250.0, 1),
            model=f"attach:{alive[0].name}" if alive else f"attach:idle({inv.host})",
            tier="REFLEX",
            g1_pct=13.2,
            vram_gib=round(max(0.42, inv.hardware.vram_used_mib / 1024.0), 2),
            bf16_vram_gib=2.4,
            leak_mib=0.0,
            taint_status="CLEAN",
            frozen=False,
            pages=pages,
            zone1=[],
            whiskers=[WhiskerSlot(i, "IDLE") for i in (1, 2, 3, 4)],
            cow_branches=[CoWBranch("b0", None, "attach:live", "ACTIVE", [p.id for p in pages])],
            self_jev=SelfJevState(0.92, 0.90, 0.97, "PROCEED"),
            strace=[StraceEvent(step * 1000, "ATTACH_PROBE", p0.id, f"{len(alive)} live service(s)", "OK")],
            sonar_layers=[0.1] * 16,
            token_stream=[TokenAttribution(f"attach({p0.slab}) ", p0.id, p0.color, 0.9)],
            deref=DerefInfo(p0.id, p0.file_path, p0.line_range, p0.sha256, p0.snippet, p0.highlight_tokens, p0.sonar_snr, p0.logit_lens),
            event_note=f"Attached to {inv.host} ({len(alive)} live svc)",
            tokens_saved=self.tokens_saved,
            usd_saved_sonnet=self.usd_saved_sonnet,
            skew_status=self._skew_status,
        )

    def initial_frames(self, tail_limit: int = 24) -> List[KVFrame]:
        """Probe endpoints and load existing `dogfood.jsonl` events into initial live `KVFrame`s."""
        inv = self._refresh_inventory()
        frames: List[KVFrame] = []
        if self.dogfood_path.is_file():
            events: List[Dict[str, Any]] = []
            try:
                with self.dogfood_path.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            obj = json.loads(s)
                            if isinstance(obj, dict):
                                events.append(obj)
                        except json.JSONDecodeError:
                            continue
                    self._file_offset = fh.tell()
            except OSError:
                events = []

            if events:
                split_idx = max(0, len(events) - max(1, tail_limit))
                for ev in events[:split_idx]:
                    self._accumulate_stats_only(ev)
                for ev in events[split_idx:]:
                    frames.append(self.ingest_event(ev))

        if not frames:
            remote_frame = self._fetch_kvhawkd_snapshot()
            if remote_frame is not None:
                self._last_remote_step = remote_frame.step
                frames = [remote_frame]
            else:
                frames = [self._service_fallback_frame(inv)]
        return frames

    def poll_new_frames(self) -> List[KVFrame]:
        """Non-blocking tail of newly appended `dogfood.jsonl` lines and live `kvhawkd` snapshots."""
        new_frames: List[KVFrame] = []
        if self.dogfood_path.is_file():
            try:
                sz = self.dogfood_path.stat().st_size
            except OSError:
                sz = -1
            if sz >= 0:
                if sz < self._file_offset:
                    self._file_offset = 0
                if sz > self._file_offset:
                    try:
                        with self.dogfood_path.open("r", encoding="utf-8", errors="replace") as fh:
                            fh.seek(self._file_offset)
                            chunk = fh.read()
                            self._file_offset = fh.tell()
                        for line in chunk.splitlines():
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                ev = json.loads(s)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(ev, dict):
                                new_frames.append(self.ingest_event(ev))
                    except OSError:
                        pass
        else:
            self._file_offset = 0

        if not new_frames and self.kvhawkd_url and self._snapshot_supported is not False:
            remote_frame = self._fetch_kvhawkd_snapshot()
            if remote_frame is not None and remote_frame.step != self._last_remote_step:
                self._last_remote_step = remote_frame.step
                new_frames.append(remote_frame)
        return new_frames

    def ticker_stats(self, frame: Optional[KVFrame] = None, client_filter: str = "all") -> Dict[str, Any]:
        """Return live cumulative savings, active tainted count, and skew status (optionally per client)."""
        flt = (client_filter or "all").strip().lower()
        tainted_n = 0
        skew = self._skew_status
        if flt != "all" and flt in self._source_stats:
            st = self._source_stats[flt]
            tok_saved = int(round(st["raw_from_pairs"] * self.calibration_factor)) + st["explicit_saved"]
            usd_sonnet = round((tok_saved / 1_000_000.0) * SONNET_USD_PER_1M, 6)
            tainted_n = st["tainted_events"]
            return {
                "tokens_saved": tok_saved,
                "usd_saved_sonnet": usd_sonnet,
                "tainted_count": tainted_n,
                "skew_status": skew,
                "client_filter": flt,
                "line": format_savings_ticker(tok_saved, usd_sonnet, tainted_n, skew),
            }
        if frame is not None:
            tainted_n = sum(1 for p in frame.pages if p.live and "TAINTED" in p.flags)
            if frame.taint_status == "ALERT" and tainted_n == 0:
                tainted_n = 1
            if frame.skew_status and frame.skew_status != "OK":
                skew = frame.skew_status
        else:
            tainted_n = self._tainted_events
        return {
            "tokens_saved": self.tokens_saved,
            "usd_saved_sonnet": self.usd_saved_sonnet,
            "tainted_count": tainted_n,
            "skew_status": skew,
            "client_filter": flt,
            "line": format_savings_ticker(self.tokens_saved, self.usd_saved_sonnet, tainted_n, skew),
        }

    def forward_command(
        self,
        op: str,
        target: Optional[str] = None,
        page: Optional[KVPage] = None,
    ) -> Dict[str, Any]:
        """Safely forward `PIN`, `EVICT`, or `MINT_KVNOT` to live `kvhawkd` with graceful fallback."""
        op_u = op.strip().upper()
        if op_u not in ("PIN", "EVICT", "MINT_KVNOT"):
            return {"ok": True, "forwarded": False, "reason": "op_local_only"}

        payload: Dict[str, Any] = {"op": op_u, "target": target or (page.id if page else "p0")}
        if page is not None:
            payload["slab"] = page.slab
            payload["file_path"] = page.file_path

        # 1. Try HTTP kvhawkd endpoint if discovered/configured
        if self.kvhawkd_url:
            try:
                status, resp = _http_post_json(f"{self.kvhawkd_url}/v1/kv/cmd", payload, timeout=self.timeout)
                if 200 <= status < 300:
                    return {"ok": True, "forwarded": True, "transport": "http", "endpoint": self.kvhawkd_url, "response": resp}
                # Graceful native kvhawkd fallback when /v1/kv/cmd is absent (404/405)
                if op_u == "EVICT" and page is not None:
                    st2, resp2 = _http_post_json(f"{self.kvhawkd_url}/v1/unmount", {"name": page.slab}, timeout=self.timeout)
                    if 200 <= st2 < 300:
                        return {"ok": True, "forwarded": True, "transport": "http-unmount", "endpoint": self.kvhawkd_url, "response": resp2}
            except Exception:
                pass

        # 2. Try local UDS kvhawkd.sock if present
        is_local = self.host in ("127.0.0.1", "localhost", "::1")
        if is_local and self.kvhawkd_sock.exists():
            try:
                status, resp = _uds_post_json(self.kvhawkd_sock, "/v1/kv/cmd", payload, timeout=self.timeout)
                if 200 <= status < 300:
                    return {"ok": True, "forwarded": True, "transport": "uds", "endpoint": str(self.kvhawkd_sock), "response": resp}
            except Exception:
                pass

        return {
            "ok": True,
            "forwarded": False,
            "transport": "local_fallback",
            "reason": "kvhawkd_unreachable",
        }
