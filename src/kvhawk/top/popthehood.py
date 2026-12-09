"""`--popthehood` zero-config auto-discovery & live KVFrame synthesizer for KVHawk/Ollama/llama-server/vLLM."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .protocol import (
    CoWBranch,
    DerefInfo,
    KVFrame,
    KVPage,
    KVStreamClient,
    SelfJevState,
    StraceEvent,
    TokenAttribution,
    WhiskerSlot,
)


@dataclass
class ServiceProbe:
    name: str
    kind: str  # "kvhawk" | "ollama" | "llama_server" | "vllm"
    endpoint: str
    alive: bool
    latency_ms: float = 0.0
    models: List[str] = field(default_factory=list)
    detail: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "endpoint": self.endpoint,
            "alive": self.alive,
            "latency_ms": round(self.latency_ms, 1),
            "models": list(self.models),
            "detail": self.detail,
        }


@dataclass
class HardwareInfo:
    gpu_name: str = "CPU / Integrated"
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    backend: str = "none"  # "nvidia-smi" | "drm" | "none"
    active_ai_procs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpu_name": self.gpu_name,
            "vram_used_mib": round(self.vram_used_mib, 1),
            "vram_total_mib": round(self.vram_total_mib, 1),
            "backend": self.backend,
            "active_ai_procs": list(self.active_ai_procs),
        }


@dataclass
class HoodInventory:
    host: str
    probed_at: float
    services: List[ServiceProbe]
    hardware: HardwareInfo
    recommended_target: Optional[str] = None

    def alive_services(self) -> List[ServiceProbe]:
        return [s for s in self.services if s.alive]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "kv_hood_inventory/v1",
            "host": self.host,
            "probed_at": round(self.probed_at, 3),
            "recommended_target": self.recommended_target,
            "alive_count": len(self.alive_services()),
            "services": [s.to_dict() for s in self.services],
            "hardware": self.hardware.to_dict(),
        }


def _http_get(url: str, timeout: float = 0.25) -> Tuple[bool, float, str]:
    t0 = time.monotonic()
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(32768).decode("utf-8", errors="replace")
            return True, (time.monotonic() - t0) * 1000.0, body
    except urllib.error.HTTPError as exc:
        # An HTTP 404/405 still proves a server is listening on that port
        return True, (time.monotonic() - t0) * 1000.0, f"HTTP {exc.code}"
    except Exception:
        return False, (time.monotonic() - t0) * 1000.0, ""


def _tcp_alive(host: str, port: int, timeout: float = 0.20) -> Tuple[bool, float]:
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, (time.monotonic() - t0) * 1000.0
    except OSError:
        return False, (time.monotonic() - t0) * 1000.0


def _probe_unix_sock(path: Path) -> ServiceProbe:
    t0 = time.monotonic()
    exists = path.exists()
    alive = False
    if exists:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(0.15)
                s.connect(str(path))
                alive = True
        except OSError:
            alive = False
    return ServiceProbe(
        name="kvhawkd-sock",
        kind="kvhawk",
        endpoint=f"unix://{path}",
        alive=alive,
        latency_ms=(time.monotonic() - t0) * 1000.0,
        detail="Unix socket live" if alive else ("Socket file present (idle)" if exists else "Not running"),
    )


def _probe_kvhawk_http(name: str, host: str, port: int, timeout: float) -> ServiceProbe:
    url = f"http://{host}:{port}"
    alive, lat, body = _http_get(f"{url}/v1/kv/snapshot", timeout=timeout)
    if not alive:
        alive_tcp, lat = _tcp_alive(host, port, timeout=timeout)
        return ServiceProbe(name=name, kind="kvhawk", endpoint=url, alive=alive_tcp, latency_ms=lat, detail="TCP open" if alive_tcp else "Unreachable")
    models: List[str] = []
    raw: Dict[str, Any] = {}
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict) and "model" in parsed:
            models.append(str(parsed["model"]))
            raw = parsed
    except json.JSONDecodeError:
        pass
    return ServiceProbe(
        name=name,
        kind="kvhawk",
        endpoint=url,
        alive=True,
        latency_ms=lat,
        models=models,
        detail="Native KVHawk HTTP live",
        raw=raw,
    )


def _probe_ollama(host: str, timeout: float) -> ServiceProbe:
    url = f"http://{host}:11434/api/ps"
    alive, lat, body = _http_get(url, timeout=timeout)
    models: List[str] = []
    raw: Dict[str, Any] = {}
    detail = "Unreachable"
    if alive:
        detail = "Ollama API reachable"
        try:
            parsed = json.loads(body)
            raw = parsed if isinstance(parsed, dict) else {}
            for m in raw.get("models", []):
                if isinstance(m, dict) and m.get("name"):
                    models.append(str(m["name"]))
            detail = f"{len(models)} loaded model(s)" if models else "Ollama idle (0 loaded)"
        except json.JSONDecodeError:
            pass
    return ServiceProbe(
        name="ollama",
        kind="ollama",
        endpoint=f"http://{host}:11434",
        alive=alive,
        latency_ms=lat,
        models=models,
        detail=detail,
        raw=raw,
    )


def _probe_llama_server(host: str, timeout: float) -> ServiceProbe:
    url = f"http://{host}:8080/slots"
    alive, lat, body = _http_get(url, timeout=timeout)
    raw: Dict[str, Any] = {}
    detail = "Unreachable"
    if alive:
        detail = "llama-server reachable"
        try:
            parsed = json.loads(body)
            if isinstance(parsed, list):
                raw = {"slots": parsed}
                busy = sum(1 for s in parsed if isinstance(s, dict) and s.get("is_processing"))
                detail = f"{len(parsed)} slot(s), {busy} active"
        except json.JSONDecodeError:
            pass
    return ServiceProbe(
        name="llama-server",
        kind="llama_server",
        endpoint=f"http://{host}:8080",
        alive=alive,
        latency_ms=lat,
        detail=detail,
        raw=raw,
    )


def _probe_vllm(host: str, timeout: float) -> ServiceProbe:
    url = f"http://{host}:8000/metrics"
    alive, lat, body = _http_get(url, timeout=timeout)
    raw: Dict[str, Any] = {}
    detail = "Unreachable"
    if alive:
        detail = "vLLM metrics reachable"
        m_cache = re.search(r"vllm:gpu_cache_usage_perc\s+([0-9.]+)", body)
        m_running = re.search(r"vllm:num_requests_running\s+([0-9.]+)", body)
        if m_cache:
            raw["gpu_cache_usage_perc"] = float(m_cache.group(1))
        if m_running:
            raw["num_requests_running"] = float(m_running.group(1))
        if raw:
            detail = f"cache={raw.get('gpu_cache_usage_perc', 0)*100:.1f}% reqs={int(raw.get('num_requests_running', 0))}"
    return ServiceProbe(
        name="vllm",
        kind="vllm",
        endpoint=f"http://{host}:8000",
        alive=alive,
        latency_ms=lat,
        detail=detail,
        raw=raw,
    )


def _probe_hardware_local() -> HardwareInfo:
    info = HardwareInfo()
    # 1. Try nvidia-smi with strict short timeout
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=0.30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                info.gpu_name = parts[0]
                info.vram_used_mib = float(parts[1])
                info.vram_total_mib = float(parts[2])
                info.backend = "nvidia-smi"
    except Exception:
        pass

    # 2. Fallback: /sys/class/drm VRAM inspection (AMD/Intel)
    if info.backend == "none":
        drm_root = Path("/sys/class/drm")
        if drm_root.exists():
            for card in sorted(drm_root.glob("card[0-9]*/device")):
                tot = card / "mem_info_vram_total"
                used = card / "mem_info_vram_used"
                if tot.exists() and used.exists():
                    try:
                        info.vram_total_mib = int(tot.read_text(encoding="utf-8").strip()) / (1024 * 1024)
                        info.vram_used_mib = int(used.read_text(encoding="utf-8").strip()) / (1024 * 1024)
                        info.gpu_name = card.parent.name
                        info.backend = "drm"
                        break
                    except Exception:
                        pass

    # 3. Active AI process scan (lightweight /proc or ps)
    keywords = ("ollama", "llama-server", "vllm", "kvhawk", "python")
    procs: List[Dict[str, Any]] = []
    try:
        ps = subprocess.run(
            ["ps", "-eo", "pid,comm,rss,args"],
            capture_output=True,
            text=True,
            timeout=0.25,
            check=False,
        )
        if ps.returncode == 0:
            my_pid = os.getpid()
            for line in ps.stdout.splitlines()[1:]:
                parts = line.strip().split(None, 3)
                if len(parts) < 4:
                    continue
                pid = int(parts[0])
                if pid == my_pid:
                    continue
                comm, rss_kb, args = parts[1], int(parts[2]), parts[3]
                low = (comm + " " + args).lower()
                if any(k in low for k in keywords) and "kvhawk-top" not in low:
                    procs.append({"pid": pid, "comm": comm, "rss_mib": round(rss_kb / 1024.0, 1), "cmd": args[:60]})
                    if len(procs) >= 8:
                        break
    except Exception:
        pass
    info.active_ai_procs = procs
    return info


def probe_hood(host: str = "127.0.0.1", timeout: float = 0.25) -> HoodInventory:
    """Zero-config parallel probe of KVHawk daemons, Ollama, llama-server, vLLM, and local hardware."""
    is_local = host in ("127.0.0.1", "localhost", "::1")
    tasks = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        if is_local:
            tasks.append(pool.submit(_probe_unix_sock, Path.home() / ".kvhawk" / "kvhawkd.sock"))
        tasks.append(pool.submit(_probe_kvhawk_http, "kvhawkd", host, 8420, timeout))
        tasks.append(pool.submit(_probe_kvhawk_http, "whisker-live", host, 8792, timeout))
        tasks.append(pool.submit(_probe_kvhawk_http, "kvhawk-up", host, 8742, timeout))
        tasks.append(pool.submit(_probe_ollama, host, timeout))
        tasks.append(pool.submit(_probe_llama_server, host, timeout))
        tasks.append(pool.submit(_probe_vllm, host, timeout))
        hw_future = pool.submit(_probe_hardware_local) if is_local else None

        services = [t.result() for t in tasks]
        hardware = hw_future.result() if hw_future is not None else HardwareInfo(gpu_name=f"Remote ({host})")

    recommended: Optional[str] = None
    for preferred_kind in ("kvhawk", "ollama", "llama_server", "vllm"):
        for s in services:
            if s.alive and s.kind == preferred_kind:
                recommended = s.endpoint
                break
        if recommended:
            break

    return HoodInventory(
        host=host,
        probed_at=time.time(),
        services=services,
        hardware=hardware,
        recommended_target=recommended,
    )


class PopTheHoodAdapter:
    """Synthesizes live `kv_frame/v1` frames from auto-discovered KVHawk/Ollama/llama-server/vLLM or hardware idle."""

    def __init__(self, inventory: HoodInventory) -> None:
        self.inventory = inventory
        self._step = 0

    def next_frame(self) -> KVFrame:
        step = self._step
        self._step += 1
        alive = self.inventory.alive_services()
        hw = self.inventory.hardware
        vram_gib = round(hw.vram_used_mib / 1024.0, 2) if hw.vram_used_mib > 0 else 0.42
        bf16_gib = round(max(vram_gib * 4.2, 2.4), 2)

        # 1. Native KVHawk live HTTP endpoint
        for s in alive:
            if s.kind == "kvhawk" and s.endpoint.startswith("http"):
                try:
                    return KVStreamClient(s.endpoint, timeout=0.5).snapshot()
                except Exception:
                    pass

        # 2. Ollama live adapter
        for s in alive:
            if s.kind == "ollama":
                models = s.raw.get("models", [])
                pages: List[KVPage] = []
                for idx, m in enumerate(models[:8]):
                    name = str(m.get("name", f"ollama-{idx}"))
                    size_vram = float(m.get("size_vram", 0)) / (1024 ** 3)
                    pages.append(
                        KVPage(
                            id=f"p{idx}",
                            slab=f"{name}.kv",
                            tier="L1-VRAM",
                            flags=["PIN", "RO"],
                            tokens=int(m.get("context_length", 4096)),
                            attn_pct=round(100.0 / max(1, len(models)), 1),
                            x=0.25 + 0.15 * idx,
                            y=0.35 + 0.10 * (idx % 3),
                            color="#38bdf8",
                            live=True,
                            file_path=f"ollama://{self.inventory.host}:11434/{name}",
                            line_range="live",
                            sha256=str(m.get("digest", "ollama"))[:16],
                            sonar_snr=420.0,
                            snippet=f"Ollama loaded model: {name} (VRAM {size_vram:.2f} GiB)",
                        )
                    )
                if not pages:
                    pages = [self._idle_page("p0", "ollama_idle.kv", f"ollama://{self.inventory.host}:11434")]
                model_name = s.models[0] if s.models else "ollama-idle"
                return self._build_frame(step, f"Ollama:{model_name}", pages, vram_gib, bf16_gib, "OLLAMA_POLL", s.endpoint, s.detail)

        # 3. llama-server / vLLM live adapter
        for s in alive:
            if s.kind in ("llama_server", "vllm"):
                pages = [
                    KVPage(
                        id="p0",
                        slab=f"{s.name}_kv.slab",
                        tier="L1-VRAM",
                        flags=["RO"],
                        tokens=2048,
                        attn_pct=100.0,
                        x=0.50,
                        y=0.40,
                        color="#34d399",
                        live=True,
                        file_path=s.endpoint,
                        line_range="live",
                        sha256="live0000",
                        sonar_snr=310.0,
                        snippet=f"{s.name} live telemetry: {s.detail}",
                    )
                ]
                return self._build_frame(step, f"{s.name}@{self.inventory.host}", pages, vram_gib, bf16_gib, "SERVER_POLL", s.endpoint, s.detail)

        # 4. Graceful Hardware / Idle Monitor fallback
        idle_pages: List[KVPage] = [
            self._idle_page(
                "p0",
                f"hw_{hw.backend}.mon",
                f"hw://{self.inventory.host}/{hw.gpu_name}",
                snippet=f"IDLE monitor ({hw.gpu_name}): VRAM {hw.vram_used_mib:.0f}/{hw.vram_total_mib:.0f} MiB, {len(hw.active_ai_procs)} AI proc(s)",
            )
        ]
        return self._build_frame(
            step,
            f"IDLE-HW ({hw.gpu_name})",
            idle_pages,
            vram_gib,
            bf16_gib,
            "HOOD_IDLE",
            self.inventory.host,
            f"0 live LLM servers; {len(hw.active_ai_procs)} AI proc(s) scanned",
        )

    @staticmethod
    def _idle_page(pid: str, slab: str, path: str, snippet: str = "Idle monitor: no active LLM server") -> KVPage:
        return KVPage(
            id=pid,
            slab=slab,
            tier="L1-VRAM",
            flags=["RO"],
            tokens=0,
            attn_pct=100.0,
            x=0.50,
            y=0.45,
            color="#64748b",
            live=True,
            file_path=path,
            line_range="idle",
            sha256="idle0000",
            sonar_snr=1.0,
            snippet=snippet,
            logit_lens=[("idle", 1.0)],
        )

    @staticmethod
    def _build_frame(
        step: int,
        model: str,
        pages: List[KVPage],
        vram_gib: float,
        bf16_gib: float,
        op: str,
        target: str,
        detail: str,
    ) -> KVFrame:
        p0 = pages[0]
        return KVFrame(
            step=step,
            timestamp_ms=round(step * 250.0, 1),
            model=model,
            tier="REFLEX",
            g1_pct=13.2,
            vram_gib=vram_gib,
            bf16_vram_gib=bf16_gib,
            leak_mib=0.0,
            taint_status="CLEAN",
            frozen=False,
            pages=pages,
            zone1=[],
            whiskers=[WhiskerSlot(i, "IDLE") for i in (1, 2, 3, 4)],
            cow_branches=[CoWBranch("b0", None, "popthehood:live", "ACTIVE", [p.id for p in pages])],
            self_jev=SelfJevState(0.95, 0.95, 1.0, "PROCEED", 0.72),
            strace=[StraceEvent(step * 1000 + 50, op, target[:18], detail[:36], "OK")],
            sonar_layers=[0.08] * 16,
            token_stream=[TokenAttribution(" [live]", p0.id, p0.color, 1.0)],
            deref=DerefInfo(
                page_id=p0.id,
                file_path=p0.file_path,
                line_range=p0.line_range,
                sha256=p0.sha256,
                snippet=p0.snippet,
                sonar_snr=p0.sonar_snr,
                logit_lens=p0.logit_lens or [("live", 1.0)],
            ),
            event_note=detail,
        )
