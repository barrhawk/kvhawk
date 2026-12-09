"""Remote HTTP Daemon (`kvhawkd`) exposing a KVHawkWorkspace over LAN/Tailscale/cloud or local UDS."""
from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import gzip
import hmac
import inspect
import json
import math
import os
import signal
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .workspace import KVHawkWorkspace

DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_REQUEST_TIMEOUT_S = 30.0
DEFAULT_MAX_CONCURRENT_REQUESTS = 8

READ_ROUTES: frozenset[str] = frozenset({
    "/health",
    "/healthz",
    "/v1/health",
    "/metrics",
    "/v1/models",
    "/v1/stats",
    "/v1/layers",
    "/v1/workspaces",
    "/v1/search",
    "/v1/locate",
    "/v1/brief",
    "/v1/select",
    "/v1/symbol",
    "/v1/graph",
    "/v1/read",
    "/v1/impact",
    "/v1/verify",
    "/v1/judge",
    "/v1/dma/blocks",
    "/v1/chat/completions",
    "/v1/messages",
})

WRITE_ROUTES: frozenset[str] = frozenset({
    "/v1/index",
    "/v1/patch",
    "/v1/mount",
    "/v1/mount_image",
    "/v1/unmount",
    "/v1/layers/commit",
    "/v1/layers/load",
    "/v1/layers/pop",
})


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds `max_body_bytes`."""


class DaemonMetrics:
    """Thread-safe request, error, latency, and workspace gauge metrics for `kvhawkd`."""

    def __init__(self, max_latency_samples: int = 1024):
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.requests_total = 0
        self.errors_4xx = 0
        self.errors_5xx = 0
        self.status_counts: dict[str, int] = {"2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0}
        self.route_counts: dict[str, int] = {}
        self.latency_ms_sum = 0.0
        self.latency_ms_count = 0
        self.latency_ms_max = 0.0
        self._latency_samples: collections.deque[float] = collections.deque(maxlen=max(16, int(max_latency_samples)))

    def record(self, method: str, route: str, status: int, latency_ms: float) -> None:
        lat = max(0.0, float(latency_ms))
        st = int(status)
        with self._lock:
            self.requests_total += 1
            if 200 <= st < 300:
                self.status_counts["2xx"] += 1
            elif 300 <= st < 400:
                self.status_counts["3xx"] += 1
            elif 400 <= st < 500:
                self.status_counts["4xx"] += 1
                self.errors_4xx += 1
            elif 500 <= st < 600:
                self.status_counts["5xx"] += 1
                self.errors_5xx += 1
            rkey = f"{method} {route}"
            self.route_counts[rkey] = self.route_counts.get(rkey, 0) + 1
            self.latency_ms_sum += lat
            self.latency_ms_count += 1
            if lat > self.latency_ms_max:
                self.latency_ms_max = lat
            self._latency_samples.append(lat)

    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = min(len(sorted_vals) - 1, max(0, int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1))
        return round(sorted_vals[idx], 3)

    def _workspace_gauges(self, workspace: KVHawkWorkspace) -> dict[str, Any]:
        try:
            st = workspace.stats()
        except Exception:
            st = {}
        active = int(st.get("active_blocks", 0) or 0)
        tombstoned = int(st.get("tombstoned_blocks", 0) or 0)
        total = int(st.get("total_blocks", active + tombstoned) or 0)
        return {
            "active_blocks": active,
            "tombstoned_blocks": tombstoned,
            "total_blocks": total,
            "n_files": int(st.get("n_files", 0) or 0),
            "n_symbols": int(st.get("n_symbols", 0) or 0),
            "n_graph_edges": int(st.get("n_graph_edges", 0) or 0),
            "mode": str(st.get("mode", "unknown")),
        }

    def snapshot(self, workspace: KVHawkWorkspace) -> dict[str, Any]:
        with self._lock:
            samples = sorted(self._latency_samples)
            lat_count = self.latency_ms_count
            lat_sum = self.latency_ms_sum
            lat_max = self.latency_ms_max
            req_total = self.requests_total
            err_4xx = self.errors_4xx
            err_5xx = self.errors_5xx
            status_counts = dict(self.status_counts)
            route_counts = dict(self.route_counts)
            uptime_s = max(0.0, time.monotonic() - self.started_at)

        gauges = self._workspace_gauges(workspace)
        avg_ms = (lat_sum / lat_count) if lat_count > 0 else 0.0
        return {
            "uptime_s": round(uptime_s, 3),
            "requests_total": req_total,
            "errors_4xx": err_4xx,
            "errors_5xx": err_5xx,
            "status_counts": status_counts,
            "routes": route_counts,
            "latency_ms": {
                "count": lat_count,
                "sum": round(lat_sum, 3),
                "avg": round(avg_ms, 3),
                "p50": self._percentile(samples, 50.0),
                "p95": self._percentile(samples, 95.0),
                "max": round(lat_max, 3),
            },
            "active_blocks": gauges["active_blocks"],
            "tombstoned_blocks": gauges["tombstoned_blocks"],
            "total_blocks": gauges["total_blocks"],
            "gauges": gauges,
        }

    def render_prometheus(self, workspace: KVHawkWorkspace) -> str:
        snap = self.snapshot(workspace)
        lat = snap["latency_ms"]
        gauges = snap["gauges"]
        lines = [
            "# HELP kvhawk_requests_total Total HTTP requests handled by kvhawkd.",
            "# TYPE kvhawk_requests_total counter",
            f"kvhawk_requests_total {snap['requests_total']}",
            "# HELP kvhawk_requests_4xx_total Total HTTP 4xx responses returned by kvhawkd.",
            "# TYPE kvhawk_requests_4xx_total counter",
            f"kvhawk_requests_4xx_total {snap['errors_4xx']}",
            "# HELP kvhawk_requests_5xx_total Total HTTP 5xx responses returned by kvhawkd.",
            "# TYPE kvhawk_requests_5xx_total counter",
            f"kvhawk_requests_5xx_total {snap['errors_5xx']}",
            "# HELP kvhawk_request_duration_ms_sum Cumulative HTTP request duration in milliseconds.",
            "# TYPE kvhawk_request_duration_ms_sum counter",
            f"kvhawk_request_duration_ms_sum {lat['sum']}",
            "# HELP kvhawk_request_duration_ms_count Total timed HTTP requests.",
            "# TYPE kvhawk_request_duration_ms_count counter",
            f"kvhawk_request_duration_ms_count {lat['count']}",
            "# HELP kvhawk_request_duration_ms_p50 Recent p50 HTTP request latency in milliseconds.",
            "# TYPE kvhawk_request_duration_ms_p50 gauge",
            f"kvhawk_request_duration_ms_p50 {lat['p50']}",
            "# HELP kvhawk_request_duration_ms_p95 Recent p95 HTTP request latency in milliseconds.",
            "# TYPE kvhawk_request_duration_ms_p95 gauge",
            f"kvhawk_request_duration_ms_p95 {lat['p95']}",
            "# HELP kvhawk_request_duration_ms_max Maximum observed HTTP request latency in milliseconds.",
            "# TYPE kvhawk_request_duration_ms_max gauge",
            f"kvhawk_request_duration_ms_max {lat['max']}",
            "# HELP kvhawk_active_blocks Number of active indexed blocks in workspace.",
            "# TYPE kvhawk_active_blocks gauge",
            f"kvhawk_active_blocks {gauges['active_blocks']}",
            "# HELP kvhawk_tombstoned_blocks Number of tombstoned blocks in workspace.",
            "# TYPE kvhawk_tombstoned_blocks gauge",
            f"kvhawk_tombstoned_blocks {gauges['tombstoned_blocks']}",
            "# HELP kvhawk_total_blocks Total blocks (active + tombstoned) in workspace.",
            "# TYPE kvhawk_total_blocks gauge",
            f"kvhawk_total_blocks {gauges['total_blocks']}",
            "# HELP kvhawk_files_indexed Number of indexed files in workspace.",
            "# TYPE kvhawk_files_indexed gauge",
            f"kvhawk_files_indexed {gauges['n_files']}",
            "# HELP kvhawk_uptime_seconds Daemon uptime in seconds.",
            "# TYPE kvhawk_uptime_seconds gauge",
            f"kvhawk_uptime_seconds {snap['uptime_s']}",
        ]
        if snap["routes"]:
            lines.append("# HELP kvhawk_route_requests_total HTTP requests partitioned by method and route.")
            lines.append("# TYPE kvhawk_route_requests_total counter")
            for rkey, cnt in sorted(snap["routes"].items()):
                method, _, route = rkey.partition(" ")
                esc_method = method.replace("\\", "\\\\").replace('"', '\\"')
                esc_route = route.replace("\\", "\\\\").replace('"', '\\"')
                lines.append(f'kvhawk_route_requests_total{{method="{esc_method}",route="{esc_route}"}} {cnt}')
        return "\n".join(lines) + "\n"


def _check_auth(headers, api_token: str | None) -> bool:
    if not api_token:
        return True
    auth = headers.get("Authorization", "")
    expected = f"Bearer {api_token}"
    return hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8"))


def _resolve_auth_role(headers, api_token: str | None, read_token: str | None) -> str | None:
    """Resolve caller role: 'admin', 'read', or None (unauthorized)."""
    if not api_token and not read_token:
        return "admin"
    auth = headers.get("Authorization", "")
    auth_b = auth.encode("utf-8")
    if api_token and hmac.compare_digest(auth_b, f"Bearer {api_token}".encode("utf-8")):
        return "admin"
    if read_token and hmac.compare_digest(auth_b, f"Bearer {read_token}".encode("utf-8")):
        return "read"
    return None


def _emit_log(json_logs: bool, event: str, message: str, **fields: Any) -> None:
    if json_logs:
        rec = {
            "ts": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "service": "kvhawkd",
            "event": event,
            "message": message,
            **fields,
        }
        sys.stderr.write(json.dumps(rec, separators=(",", ":")) + "\n")
    else:
        sys.stderr.write(f"[kvhawkd] {message}\n")


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if callable `fn` explicitly accepts keyword argument `name` or `**kwargs`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _parse_block_ids(raw_bids: Any) -> tuple[int, ...]:
    """Validate and convert `block_ids` list, strictly rejecting booleans and non-integers."""
    if not isinstance(raw_bids, list) or not raw_bids:
        raise ValueError("DMABlockRequest requires a non-empty 'block_ids' list")
    out: list[int] = []
    for b in raw_bids:
        if isinstance(b, bool) or not isinstance(b, int):
            raise ValueError(f"DMABlockRequest block_ids must contain integers, got {type(b).__name__}: {b!r}")
        out.append(int(b))
    return tuple(out)


def _resolve_request_tenant(headers: Any, body_tenant: Any) -> str | None:
    """Normalize `X-KVHawk-Tenant` header and body `tenant_id`, raising `PermissionError` on mismatch."""
    raw_hdr = headers.get("X-KVHawk-Tenant")
    hdr_t = str(raw_hdr).strip() if raw_hdr is not None else ""
    has_body = body_tenant is not None
    body_t = str(body_tenant).strip() if has_body else ""
    if hdr_t:
        if has_body and body_t != hdr_t:
            raise PermissionError("Forbidden: tenant_id mismatch with X-KVHawk-Tenant header")
        return hdr_t
    return body_t if has_body and body_t else None


def _instantiate_lazy_gateway(gw_cls: Any, ws_cur: Any, judge_eng: Any, dma_res: Any) -> Any:
    """Instantiate `UnifiedAIGateway` passing only the keyword arguments its `__init__` accepts.

    Defaults to air-gapped `GatewayConfig(mode="local_only")` when no external URLs are
    configured so an unconfigured daemon never attempts outbound cloud escalation.
    """
    avail: dict[str, Any] = {
        "workspace": ws_cur,
        "judge_engine": judge_eng,
        "dma_resolver": dma_res,
    }
    try:
        from .gateway import GatewayConfig

        avail["config"] = GatewayConfig(mode="local_only")
    except Exception:
        pass
    try:
        sig = inspect.signature(gw_cls.__init__)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs = avail
        else:
            kwargs = {k: v for k, v in avail.items() if k in params}
    except (TypeError, ValueError):
        kwargs = {}
    return gw_cls(**kwargs)


def _dispatch_gateway_route(
    gw: Any,
    path: str,
    req: dict[str, Any],
    ws_cur: Any,
) -> dict[str, Any]:
    """Dispatch `/v1/chat/completions` or `/v1/messages` to a `UnifiedAIGateway` instance."""
    if path == "/v1/chat/completions":
        candidates = ("handle_chat_completions", "chat_completions", "handle_openai_chat")
    else:
        candidates = ("handle_messages", "messages", "handle_anthropic_messages")
    for meth_name in candidates:
        fn = getattr(gw, meth_name, None)
        if callable(fn):
            if _accepts_kwarg(fn, "workspace"):
                res = fn(req, workspace=ws_cur)
            else:
                res = fn(req)
            return res.to_dict() if hasattr(res, "to_dict") else dict(res)
    raise NotImplementedError(f"Attached gateway does not implement handler for {path}")


def _completion_to_sse_chunks(completion: dict[str, Any], chunk_chars: int = 64):
    """Convert an OpenAI `chat.completion` dict into OpenAI SSE `chat.completion.chunk` byte frames."""
    comp_id = str(completion.get("id") or f"chatcmpl-{int(time.time() * 1000)}")
    created = int(completion.get("created") or time.time())
    model = str(completion.get("model") or "kvhawk-local-system1")
    choices = completion.get("choices") or []

    def _frame(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")

    if not choices:
        yield _frame({
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
        })
        yield b"data: [DONE]\n\n"
        return

    for idx, ch in enumerate(choices):
        c_idx = int(ch.get("index", idx))
        msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
        role = str(msg.get("role") or "assistant")
        content = msg.get("content")
        tool_calls = msg.get("tool_calls")
        finish_reason = ch.get("finish_reason") or "stop"

        yield _frame({
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": c_idx, "delta": {"role": role}, "finish_reason": None}],
        })
        if isinstance(content, str) and content:
            step = max(1, int(chunk_chars))
            for pos in range(0, len(content), step):
                yield _frame({
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": c_idx, "delta": {"content": content[pos : pos + step]}, "finish_reason": None}],
                })
        if tool_calls:
            yield _frame({
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": c_idx, "delta": {"tool_calls": tool_calls}, "finish_reason": None}],
            })
        yield _frame({
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": c_idx, "delta": {}, "finish_reason": finish_reason}],
        })
    yield b"data: [DONE]\n\n"


def _build_handler_class(
    workspace: KVHawkWorkspace,
    api_token: str | None = None,
    read_token: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    json_logs: bool = False,
    metrics: DaemonMetrics | None = None,
    multiplexer: Any = None,
    judge_engine: Any | None = None,
    dma_resolver: Any | None = None,
    gateway: Any | None = None,
    gpu_backend: Any | None = None,
    proxy_backend: Any | None = None,
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP request handler class bound to `workspace` (reused by TCP and UDS servers)."""
    metrics_obj = metrics if metrics is not None else DaemonMetrics()
    max_body = int(max_body_bytes)
    req_timeout = float(request_timeout_s) if request_timeout_s is not None and float(request_timeout_s) > 0 else None
    max_conc = int(max_concurrent_requests) if max_concurrent_requests is not None else 0
    concurrency_sem = threading.BoundedSemaphore(max_conc) if max_conc > 0 else None
    _s1_lock = threading.RLock()
    _lazy_judge_engines: dict[int, Any] = {}
    _lazy_dma_resolvers: dict[int, Any] = {}
    _lazy_gateways: dict[int, Any] = {}

    def _get_judge_engine(ws_cur: Any) -> Any:
        if judge_engine is not None:
            return judge_engine
        wid = id(ws_cur)
        with _s1_lock:
            eng = _lazy_judge_engines.get(wid)
            if eng is None:
                from .system1_judge import System1JudgeEngine

                eng = System1JudgeEngine(workspace=ws_cur, dma_resolver=_get_dma_resolver(ws_cur))
                _lazy_judge_engines[wid] = eng
            return eng

    def _get_dma_resolver(ws_cur: Any) -> Any:
        if dma_resolver is not None:
            return dma_resolver
        wid = id(ws_cur)
        with _s1_lock:
            res = _lazy_dma_resolvers.get(wid)
            if res is None:
                from .system1_judge import ZeroCopyDMABlockResolver

                res = ZeroCopyDMABlockResolver(workspace=ws_cur)
                _lazy_dma_resolvers[wid] = res
            return res

    def _get_gateway(ws_cur: Any) -> Any | None:
        if gateway is not None:
            return gateway
        wid = id(ws_cur)
        with _s1_lock:
            gw_cached = _lazy_gateways.get(wid)
            if gw_cached is not None:
                return gw_cached
            try:
                from .gateway import UnifiedAIGateway  # type: ignore[import-not-found]
            except ImportError:
                return None
            try:
                gw_inst = _instantiate_lazy_gateway(
                    UnifiedAIGateway,
                    ws_cur,
                    _get_judge_engine(ws_cur),
                    _get_dma_resolver(ws_cur),
                )
            except Exception:
                return None
            _lazy_gateways[wid] = gw_inst
            return gw_inst

    server_started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = req_timeout

        @contextlib.contextmanager
        def _borrow_workspace(self, req: dict | None = None):
            if multiplexer is None:
                yield workspace
                return
            req_root = self.headers.get("X-KVHawk-Workspace")
            if not req_root and isinstance(req, dict):
                req_root = req.get("workspace_root") or req.get("repo_root")
            if req_root and hasattr(multiplexer, "borrow"):
                with multiplexer.borrow(req_root) as ws_cur:
                    yield ws_cur
                return
            if req_root:
                yield multiplexer.resolve(req_root)
                return
            if hasattr(multiplexer, "borrow"):
                with multiplexer.borrow(None) as ws_cur:
                    yield ws_cur
                return
            yield workspace

        def _drain_small_body(self, max_drain: int = 65536) -> None:
            cl_raw = self.headers.get("Content-Length")
            if not cl_raw:
                return
            try:
                cl = int(cl_raw)
            except ValueError:
                return
            if 0 < cl <= max_drain:
                try:
                    self.rfile.read(cl)
                except OSError:
                    pass

        def setup(self) -> None:
            super().setup()
            if req_timeout is not None and getattr(self, "connection", None) is not None:
                try:
                    self.connection.settimeout(req_timeout)
                except OSError:
                    pass

        def address_string(self) -> str:
            addr = getattr(self, "client_address", None)
            if isinstance(addr, tuple) and addr:
                return str(addr[0])
            if isinstance(addr, str) and addr:
                return addr
            return "unix"

        def log_message(self, format: str, *args: Any) -> None:
            if json_logs:
                # Structured per-request access logs are emitted in _send_bytes; only emit unexpected stdlib messages.
                if getattr(self, "_structured_logged", False):
                    return
                _emit_log(True, "http", format % args, client=self.address_string())
            else:
                sys.stderr.write(f"[kvhawkd] {self.address_string()} - {format % args}\n")

        def _begin_request(self, method: str) -> tuple[str, str]:
            self._req_t0 = time.perf_counter()
            self._req_method = method
            self._structured_logged = False
            parsed = urlsplit(self.path)
            self._req_route = parsed.path or "/"
            return self._req_route, parsed.query

        def _send_bytes(
            self,
            status: int,
            raw: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            lat_ms = (time.perf_counter() - getattr(self, "_req_t0", time.perf_counter())) * 1000.0
            method = getattr(self, "_req_method", self.command or "GET")
            route = getattr(self, "_req_route", self.path.split("?", 1)[0])
            metrics_obj.record(method, route, status, lat_ms)
            if json_logs:
                self._structured_logged = True
                _emit_log(
                    True,
                    "access",
                    f"{method} {route} -> {status}",
                    client=self.address_string(),
                    method=method,
                    path=route,
                    status=int(status),
                    bytes=len(raw),
                    latency_ms=round(lat_ms, 3),
                )
            ae = (self.headers.get("Accept-Encoding") or "").lower()
            use_gzip = ("gzip" in ae) and len(raw) >= 512
            payload_bytes = gzip.compress(raw, compresslevel=5) if use_gzip else raw
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(str(hk), str(hv))
            self.send_header("Content-Length", str(len(payload_bytes)))
            if self.close_connection:
                self.send_header("Connection", "close")
            else:
                self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(payload_bytes)

        def _send_json(self, status: int, payload: dict, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, raw, "application/json", extra_headers=extra_headers)

        def _send_sse_stream(self, chunks) -> None:
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            total_bytes = 0
            try:
                for chunk in chunks:
                    if not chunk:
                        continue
                    data = chunk if isinstance(chunk, (bytes, bytearray)) else str(chunk).encode("utf-8")
                    self.wfile.write(data)
                    self.wfile.flush()
                    total_bytes += len(data)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            lat_ms = (time.perf_counter() - getattr(self, "_req_t0", time.perf_counter())) * 1000.0
            method = getattr(self, "_req_method", self.command or "POST")
            route = getattr(self, "_req_route", self.path.split("?", 1)[0])
            metrics_obj.record(method, route, 200, lat_ms)
            if json_logs:
                self._structured_logged = True
                _emit_log(
                    True,
                    "access",
                    f"{method} {route} -> 200 (sse)",
                    client=self.address_string(),
                    method=method,
                    path=route,
                    status=200,
                    bytes=total_bytes,
                    latency_ms=round(lat_ms, 3),
                )

        def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
            raw = text.encode("utf-8")
            self._send_bytes(status, raw, content_type)

        def _read_json(self) -> dict:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = bytearray()
                while True:
                    size_line = self.rfile.readline(65536)
                    if not size_line:
                        break
                    size_str = size_line.split(b";", 1)[0].strip()
                    if not size_str:
                        continue
                    try:
                        size = int(size_str, 16)
                    except ValueError as exc:
                        raise ValueError(f"Invalid chunk size: {size_str!r}") from exc
                    if size < 0:
                        raise ValueError("Invalid negative chunk size")
                    if size == 0:
                        while True:
                            trailer = self.rfile.readline(65536)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    if max_body > 0 and (len(chunks) + size) > max_body:
                        raise PayloadTooLargeError(
                            f"Chunked request body exceeds max_body_bytes ({max_body})"
                        )
                    part = self.rfile.read(size)
                    if len(part) < size:
                        raise ValueError("Truncated chunked request body")
                    chunks.extend(part)
                    self.rfile.read(2)  # trailing CRLF after chunk payload
                if not chunks:
                    return {}
                return json.loads(chunks.decode("utf-8"))

            cl_raw = self.headers.get("Content-Length")
            if not cl_raw:
                return {}
            try:
                cl = int(cl_raw)
            except ValueError as exc:
                raise ValueError(f"Invalid Content-Length: {cl_raw!r}") from exc
            if cl < 0:
                raise ValueError(f"Invalid negative Content-Length: {cl}")
            if max_body > 0 and cl > max_body:
                raise PayloadTooLargeError(
                    f"Request Content-Length {cl} exceeds max_body_bytes ({max_body})"
                )
            if cl == 0:
                return {}
            body = self.rfile.read(cl)
            if len(body) < cl:
                raise ValueError("Truncated request body")
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            path, query_str = self._begin_request("GET")
            role = _resolve_auth_role(self.headers, api_token, read_token)
            if role is None:
                self.close_connection = True
                self._send_json(401, {"error": "Unauthorized"})
                return
            acquired_slot = False
            if concurrency_sem is not None and path not in ("/health", "/healthz", "/v1/health"):
                acquired_slot = concurrency_sem.acquire(blocking=False)
                if not acquired_slot:
                    self._send_json(
                        503,
                        {"error": "Service Unavailable: max concurrent requests exceeded", "retry_after": 1},
                        extra_headers={"Retry-After": "1"},
                    )
                    return
            try:
                self._handle_get_inner(path, query_str)
            finally:
                if acquired_slot and concurrency_sem is not None:
                    concurrency_sem.release()

        def _handle_get_inner(self, path: str, query_str: str) -> None:
            if path in ("/health", "/healthz", "/v1/health"):
                with self._borrow_workspace() as ws_cur:
                    st = ws_cur.stats()
                if multiplexer is not None:
                    st["multi_workspace"] = True
                    st["active_workspaces"] = len(multiplexer.list_workspaces())
                from . import __version__ as _kvhawk_version

                self._send_json(200, {**st, "ok": True, "version": _kvhawk_version, "started_at": server_started_at})
            elif path == "/v1/workspaces":
                if multiplexer is not None:
                    self._send_json(200, {"multi_workspace": True, "workspaces": multiplexer.list_workspaces()})
                else:
                    self._send_json(200, {"multi_workspace": False, "workspaces": [{"repo_path": str(workspace.repo_path) if workspace.repo_path else None}]})
            elif path == "/metrics":
                with self._borrow_workspace() as ws_cur:
                    qs = parse_qs(query_str)
                    fmt = (qs.get("format", [""])[0] or "").lower()
                    if fmt == "json":
                        self._send_json(200, metrics_obj.snapshot(ws_cur))
                    else:
                        self._send_text(
                            200,
                            metrics_obj.render_prometheus(ws_cur),
                            content_type="text/plain; version=0.0.4; charset=utf-8",
                        )
            elif path == "/v1/models":
                now_ts = int(time.time())
                seen_ids: set[str] = set()
                models_data: list[dict[str, Any]] = []
                with self._borrow_workspace() as ws_cur:
                    gw_obj = _get_gateway(ws_cur)
                candidates = ["kvhawk-managed-hybrid", "kvhawk-local-system1"]
                gpu_obj = gpu_backend if gpu_backend is not None else getattr(self.server, "kvhawk_gpu_backend", None)
                if gpu_obj is not None and hasattr(gpu_obj, "config"):
                    g_mid = getattr(gpu_obj.config, "model_id", None)
                    if g_mid and str(g_mid) not in candidates:
                        candidates.insert(0, str(g_mid))
                proxy_obj = proxy_backend if proxy_backend is not None else getattr(self.server, "kvhawk_proxy", None)
                if proxy_obj is not None:
                    p_mid = getattr(proxy_obj, "upstream_model", None)
                    if p_mid and str(p_mid) not in candidates:
                        candidates.append(str(p_mid))
                if gw_obj is not None and hasattr(gw_obj, "config"):
                    cfg = gw_obj.config
                    for attr in ("local_model", "managed_model", "self_hosted_model"):
                        m_id = getattr(cfg, attr, None)
                        if m_id and str(m_id) not in candidates:
                            candidates.append(str(m_id))
                for m_id in candidates:
                    if m_id in seen_ids:
                        continue
                    seen_ids.add(m_id)
                    models_data.append({
                        "id": m_id,
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "kvhawk",
                    })
                self._send_json(200, {"object": "list", "data": models_data})
            elif path == "/v1/stats":
                with self._borrow_workspace() as ws_cur:
                    ws_st = ws_cur.stats()
                    snap = metrics_obj.snapshot(ws_cur)
                    gw_obj = _get_gateway(ws_cur)
                gw_stats: dict[str, Any] | None = None
                if gw_obj is not None and hasattr(gw_obj, "stats"):
                    try:
                        gw_stats = gw_obj.stats()
                    except Exception:
                        gw_stats = None
                watcher_obj = getattr(self.server, "kvhawk_watcher", None)
                watcher_stats = watcher_obj.stats() if (watcher_obj is not None and hasattr(watcher_obj, "stats")) else None
                gpu_obj = gpu_backend if gpu_backend is not None else getattr(self.server, "kvhawk_gpu_backend", None)
                gpu_stats = gpu_obj.stats() if (gpu_obj is not None and hasattr(gpu_obj, "stats")) else None
                proxy_obj = proxy_backend if proxy_backend is not None else getattr(self.server, "kvhawk_proxy", None)
                proxy_stats = proxy_obj.stats() if (proxy_obj is not None and hasattr(proxy_obj, "stats")) else None
                stats_payload: dict[str, Any] = {
                    "ok": True,
                    "workspace": ws_st,
                    "metrics": snap,
                    "gateway": gw_stats,
                    "watcher": watcher_stats,
                    "gpu": gpu_stats,
                    "proxy": proxy_stats,
                    "secrets_redacted": int(proxy_stats.get("secrets_redacted", 0)) if proxy_stats is not None else 0,
                    "max_concurrent_requests": max_conc,
                }
                if proxy_stats is not None:
                    stats_payload["tokens_saved"] = int(proxy_stats.get("tokens_saved", 0))
                    stats_payload["usd_saved"] = float(proxy_stats.get("usd_saved", 0.0))
                    stats_payload["local_handled"] = int(proxy_stats.get("local_handled", 0))
                    stats_payload["upstream_forwarded"] = int(proxy_stats.get("upstream_forwarded", 0))
                    stats_payload["baseline_prompt_tokens"] = int(proxy_stats.get("baseline_prompt_tokens", 0))
                    stats_payload["forwarded_prompt_tokens"] = int(proxy_stats.get("forwarded_prompt_tokens", 0))
                    stats_payload["upstream_retries"] = int(proxy_stats.get("upstream_retries", 0))
                self._send_json(200, stats_payload)
            elif path == "/v1/layers":
                with self._borrow_workspace() as ws_cur:
                    self._send_json(200, {"layers": ws_cur.list_layers()})
            else:
                self._send_json(404, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            path, _ = self._begin_request("POST")
            role = _resolve_auth_role(self.headers, api_token, read_token)
            if role is None:
                self._drain_small_body()
                self.close_connection = True
                self._send_json(401, {"error": "Unauthorized"})
                return
            if role == "read" and path in WRITE_ROUTES:
                self._drain_small_body()
                self.close_connection = True
                self._send_json(403, {"error": f"Forbidden: read-only token cannot access {path}"})
                return
            acquired_slot = False
            if concurrency_sem is not None:
                acquired_slot = concurrency_sem.acquire(blocking=False)
                if not acquired_slot:
                    self._drain_small_body()
                    self._send_json(
                        503,
                        {"error": "Service Unavailable: max concurrent requests exceeded", "retry_after": 1},
                        extra_headers={"Retry-After": "1"},
                    )
                    return
            try:
                self._handle_post_inner(path)
            finally:
                if acquired_slot and concurrency_sem is not None:
                    concurrency_sem.release()

        def _handle_post_inner(self, path: str) -> None:
            try:
                req = self._read_json()
                with self._borrow_workspace(req) as ws_cur:
                    if path == "/v1/index":
                        if "files" in req:
                            out = ws_cur.index_files(
                                req["files"],
                                repo_label=req.get("repo_label", req.get("repo_path", "<remote>")),
                                max_blocks=int(req.get("max_blocks", 50000)),
                            )
                        else:
                            out = ws_cur.index_repo(req["repo_path"], max_blocks=int(req.get("max_blocks", 50000)))
                    elif path == "/v1/locate":
                        out = ws_cur.locate(
                            req["query"],
                            top_k=int(req.get("top_k", 8)),
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                            expand_graph=bool(req.get("expand_graph", False)),
                            path_glob=req.get("path_glob"),
                            exclude_glob=req.get("exclude_glob"),
                            include_tests=req.get("include_tests"),
                            ast_kind=req.get("ast_kind"),
                            rerank=req.get("rerank"),
                        )
                    elif path == "/v1/brief":
                        out = ws_cur.brief(
                            req["query"],
                            page_blocks=int(req.get("page_blocks", 8)),
                            max_new_tokens=int(req.get("max_new_tokens", 128)),
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                            expand_graph=bool(req.get("expand_graph", False)),
                        )
                    elif path == "/v1/select":
                        out = ws_cur.select_blocks(
                            req["query"],
                            candidate_blocks=int(req.get("candidate_blocks", 40)),
                            max_selected=int(req.get("max_selected", 6)),
                            max_new_tokens=int(req.get("max_new_tokens", 48)),
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                            expand_graph=bool(req.get("expand_graph", True)),
                            path_glob=req.get("path_glob"),
                            exclude_glob=req.get("exclude_glob"),
                            include_tests=req.get("include_tests"),
                            ast_kind=req.get("ast_kind"),
                            max_tokens=req.get("max_tokens"),
                        )
                    elif path == "/v1/symbol":
                        out = ws_cur.find_symbol(
                            req["name"],
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                            top_k=int(req.get("top_k", 16)),
                        )
                    elif path == "/v1/graph":
                        out = ws_cur.graph_neighbors(
                            block_id=req.get("block_id"),
                            symbol=req.get("symbol"),
                            rel_path=req.get("rel_path"),
                            direction=str(req.get("direction", "both")),
                            depth=int(req.get("depth", 1)),
                            max_nodes=int(req.get("max_nodes", 24)),
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                            include_text=bool(req.get("include_text", False)),
                        )
                    elif path == "/v1/read":
                        out = ws_cur.read_file_span(
                            req["rel_path"],
                            line_start=int(req.get("line_start", 1)),
                            line_end=int(req["line_end"]) if req.get("line_end") is not None else None,
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                        )
                    elif path == "/v1/search":
                        out = ws_cur.search(
                            req["query"],
                            top_k=int(req.get("top_k", 8)),
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                            expand_graph=bool(req.get("expand_graph", True)),
                            strategy=str(req.get("strategy", "auto")),
                            path_glob=req.get("path_glob"),
                            exclude_glob=req.get("exclude_glob"),
                            include_tests=req.get("include_tests"),
                            ast_kind=req.get("ast_kind"),
                            max_tokens=req.get("max_tokens"),
                            rerank=req.get("rerank"),
                        )
                    elif path == "/v1/impact":
                        out = ws_cur.impact_analysis(
                            base_ref=req.get("base_ref"),
                            changed_files=req.get("changed_files"),
                            depth=int(req.get("depth", 2)),
                            max_nodes=int(req.get("max_nodes", 32)),
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                            include_text=bool(req.get("include_text", False)),
                        )
                    elif path == "/v1/verify":
                        out = ws_cur.verify_citations(
                            symbols=req.get("symbols"),
                            files=req.get("files"),
                            spans=req.get("spans"),
                            namespace=req.get("namespace"),
                            namespaces=req.get("namespaces"),
                        )
                    elif path == "/v1/mount_image":
                        out = ws_cur.mount_image(
                            req["name"],
                            req["image"],
                            namespace=req.get("namespace"),
                            verify=bool(req.get("verify", True)),
                            store_dir=req.get("store_dir"),
                        )
                    elif path == "/v1/patch":
                        if "content" in req:
                            out = ws_cur.patch_content(req["path"], req["content"])
                        else:
                            out = ws_cur.patch_file(req["path"])
                    elif path == "/v1/mount":
                        out = ws_cur.mount_cartridge(
                            req["name"],
                            req["path"],
                            namespace=req.get("namespace"),
                        )
                    elif path == "/v1/unmount":
                        out = ws_cur.unmount_cartridge(req["name"])
                    elif path == "/v1/layers/commit":
                        out = ws_cur.commit_layer(
                            req["name"],
                            source_dir=req.get("source_dir"),
                            whiteout_paths=req.get("whiteout_paths"),
                            layer_dir=req.get("layer_dir"),
                            max_blocks=int(req.get("max_blocks", 20000)),
                            files=req.get("files"),
                        )
                    elif path == "/v1/layers/load":
                        out = ws_cur.load_layer(req["layer_dir"], verify=bool(req.get("verify", True)))
                    elif path == "/v1/layers/pop":
                        out = ws_cur.pop_layer(name=req.get("name"))
                    elif path == "/v1/judge":
                        eff_tenant = _resolve_request_tenant(self.headers, req.get("tenant_id"))
                        if eff_tenant is not None and req.get("tenant_id") != eff_tenant:
                            req = dict(req)
                            req["tenant_id"] = eff_tenant
                        from .system1_contracts import JudgeRequest

                        j_req = JudgeRequest.from_dict(req)
                        eng = _get_judge_engine(ws_cur)
                        if _accepts_kwarg(eng.judge_batch, "workspace"):
                            j_resp = eng.judge_batch(j_req, workspace=ws_cur)
                        else:
                            j_resp = eng.judge_batch(j_req)
                        out = j_resp.to_dict() if hasattr(j_resp, "to_dict") else dict(j_resp)
                    elif path == "/v1/dma/blocks":
                        eff_tenant = _resolve_request_tenant(self.headers, req.get("tenant_id"))
                        from .system1_contracts import DMABlockRequest

                        bids = _parse_block_ids(req.get("block_ids"))
                        dma_req = DMABlockRequest(
                            block_ids=bids,
                            workspace=str(req["workspace"]) if req.get("workspace") is not None else None,
                            tenant_id=eff_tenant,
                            include_text=bool(req.get("include_text", False)),
                            allow_tombstoned=bool(req.get("allow_tombstoned", False)),
                        )
                        resolver = _get_dma_resolver(ws_cur)
                        dma_resp = resolver.resolve(dma_req, workspace=ws_cur)
                        out = dma_resp.to_dict() if hasattr(dma_resp, "to_dict") else dict(dma_resp)
                    elif path in ("/v1/chat/completions", "/v1/messages"):
                        eff_tenant = _resolve_request_tenant(self.headers, req.get("tenant_id"))
                        if eff_tenant is not None and req.get("tenant_id") != eff_tenant:
                            req = dict(req)
                            req["tenant_id"] = eff_tenant
                        want_stream = path == "/v1/chat/completions" and bool(req.get("stream"))
                        proxy_obj = proxy_backend if proxy_backend is not None else getattr(self.server, "kvhawk_proxy", None)
                        gpu_obj = gpu_backend if gpu_backend is not None else getattr(self.server, "kvhawk_gpu_backend", None)
                        if path == "/v1/chat/completions" and proxy_obj is not None:
                            if want_stream and hasattr(proxy_obj, "handle_chat_completions_stream"):
                                stream_it = iter(proxy_obj.handle_chat_completions_stream(req, workspace=ws_cur))
                                first_chunk = next(stream_it, None)
                                def _chained():
                                    if first_chunk is not None:
                                        yield first_chunk
                                    yield from stream_it
                                self._send_sse_stream(_chained())
                                return
                            out = proxy_obj.handle_chat_completions(req, workspace=ws_cur)
                        elif path == "/v1/chat/completions" and gpu_obj is not None:
                            out = gpu_obj.handle_chat_completions(req, workspace=ws_cur)
                        else:
                            gw_obj = _get_gateway(ws_cur)
                            if gw_obj is None:
                                self._send_json(
                                    501,
                                    {
                                        "error": "UnifiedAIGateway is not configured or unavailable",
                                        "route": path,
                                        "status": 501,
                                    },
                                )
                                return
                            out = _dispatch_gateway_route(gw_obj, path, req, ws_cur)
                        if want_stream:
                            self._send_sse_stream(_completion_to_sse_chunks(out))
                            return
                    else:
                        self._send_json(404, {"error": f"Unknown route: {path}"})
                        return
                self._send_json(200, out)
            except PayloadTooLargeError as exc:
                self.close_connection = True
                self._send_json(413, {"error": str(exc)})
            except TimeoutError as exc:
                self.close_connection = True
                try:
                    self._send_json(408, {"error": f"Request timeout: {exc}"})
                except OSError:
                    pass
            except PermissionError as exc:
                self._send_json(403, {"error": str(exc)})
            except NotImplementedError as exc:
                self._send_json(501, {"error": str(exc), "route": path, "status": 501})
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except KeyError as exc:
                self._send_json(400, {"error": f"Missing required field: {exc}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    Handler.metrics = metrics_obj  # type: ignore[attr-defined]
    return Handler


def create_server(
    workspace: KVHawkWorkspace,
    host: str = "127.0.0.1",
    port: int = 8420,
    api_token: str | None = None,
    read_token: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    json_logs: bool = False,
    tls_cert: str | None = None,
    tls_key: str | None = None,
    multiplexer: Any = None,
    judge_engine: Any | None = None,
    dma_resolver: Any | None = None,
    gateway: Any | None = None,
    gpu_backend: Any | None = None,
    proxy_backend: Any | None = None,
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP(S) server bound to `workspace`."""
    if bool(tls_cert) != bool(tls_key):
        raise ValueError("Both tls_cert and tls_key must be provided together to enable TLS.")

    metrics = DaemonMetrics()
    handler_cls = _build_handler_class(
        workspace,
        api_token=api_token,
        read_token=read_token,
        max_body_bytes=max_body_bytes,
        request_timeout_s=request_timeout_s,
        json_logs=json_logs,
        metrics=metrics,
        multiplexer=multiplexer,
        judge_engine=judge_engine,
        dma_resolver=dma_resolver,
        gateway=gateway,
        gpu_backend=gpu_backend,
        proxy_backend=proxy_backend,
        max_concurrent_requests=max_concurrent_requests,
    )
    srv = ThreadingHTTPServer((host, int(port)), handler_cls)
    srv.daemon_threads = True
    srv.metrics = metrics  # type: ignore[attr-defined]
    srv.kvhawk_gpu_backend = gpu_backend  # type: ignore[attr-defined]
    srv.kvhawk_proxy = proxy_backend  # type: ignore[attr-defined]
    srv.max_concurrent_requests = int(max_concurrent_requests)  # type: ignore[attr-defined]

    if tls_cert and tls_key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile=str(tls_cert), keyfile=str(tls_key))
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)

    return srv


def main():
    from . import __version__
    ap = argparse.ArgumentParser(description="KVHawk System-1 remote HTTP / local UDS daemon")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--unix-socket", default=None, help="Bind local Unix domain socket path instead of TCP host:port")
    ap.add_argument("--repo", default=None, help="Initial repository directory to index")
    ap.add_argument("--mode", default="auto", choices=["auto", "lexical", "hybrid_cpu", "gpu", "mock_triton"])
    ap.add_argument("--dense-model", default=None, help="Optional CPU dense encoder model ID or preset (bge-small, arctic-xs, arctic-s, minilm)")
    ap.add_argument("--dense-max-tokens", type=int, default=None, help="Max token length for CPU ONNX dense encoder")
    ap.add_argument("--reranker", nargs="?", const="auto", default=None, help="Optional Stage-2 / Tier-1.5 cross-encoder reranker (auto, bge-m3, bge-reranker-v2-m3, ms-marco-minilm, off, or model path)")
    ap.add_argument("--reranker-top-n", type=int, default=24, help="Candidate pool size sent to Stage-2 cross-encoder reranker")
    ap.add_argument("--selector-adapter", default=None, help="Optional BF16 L15..L34 PEFT safetensors adapter path for Tier-2 GPU selector")
    ap.add_argument("--multi-workspace", action="store_true", help="Enable roots-aware LRU multi-workspace UDS/HTTP multiplexer (~/.kvhawk/workspaces/<repo_hash>/)")
    ap.add_argument("--workspace-cache-root", default=None, help="Override cache root for --multi-workspace (default: ~/.kvhawk/workspaces)")
    ap.add_argument("--max-workspaces", type=int, default=8, help="Maximum LRU workspaces kept open in --multi-workspace mode")
    ap.add_argument("--use-coreml", action="store_true", help="Enable bucketed CoreML execution provider on macOS if available")
    ap.add_argument("--accelerator", default=None, choices=["auto", "cpu", "openvino", "coreml"], help="ONNX execution accelerator (auto, cpu, openvino, coreml)")
    ap.add_argument("--iris-xe", action="store_true", help="Shortcut for --accelerator openvino --openvino-device GPU (Intel Iris Xe FP16)")
    ap.add_argument("--openvino-device", default=None, help="OpenVINO device_type (GPU, GPU_FP16, HETERO:GPU,CPU, AUTO:GPU,CPU, CPU)")
    ap.add_argument("--model", default=None, help="Path/repo id for Gemma-4-E2B weights (gpu mode)")
    ap.add_argument("--router", default=None, help="Path to router checkpoint (.pt)")
    ap.add_argument("--shard-dir", default=None, help="Directory for 3-bit KV shards")
    ap.add_argument("--persist", action="store_true", help="Enable .kvhawk/ binary mmap persistence & zero-copy reload")
    ap.add_argument("--cache-dir", default=None, help="Override directory for .kvhawk mmap cache & blob store")
    ap.add_argument("--watch", action="store_true", help="Enable debounced inotify/watchdog file watcher")
    ap.add_argument("--debounce-ms", type=int, default=75, help="Watcher debounce window in milliseconds")
    ap.add_argument("--git-layers", action="store_true", help="Enable commit-SHA-pinned .kvlayer git branch stacking")
    ap.add_argument("--secret-policy", default="block", choices=["block", "redact"], help="Inline secret firewall policy")
    ap.add_argument("--no-secret-firewall", action="store_true", help="Disable .gitignore + secret firewall (not recommended)")
    ap.add_argument("--namespace", default="default", help="Root namespace name for the indexed repository")
    ap.add_argument("--no-ast", action="store_true", help="Disable Tree-sitter AST chunking and symbol graph")
    ap.add_argument("--mount-image", action="append", default=[], help="Pre-mount portable [namespace=]<image_ref_or_path>")
    ap.add_argument("--store", default=None, help="Override .kvimage store directory for --mount-image")
    ap.add_argument("--require-signature", action="store_true", help="Require valid cryptographic signature on --mount-image")
    ap.add_argument("--key", default=None, help="Signing/public key path for --require-signature")
    ap.add_argument("--token", default=os.environ.get("KVHAWK_API_TOKEN"), help="Optional admin Bearer token")
    ap.add_argument("--read-token", default=os.environ.get("KVHAWK_READ_TOKEN"), help="Optional read-only Bearer token")
    ap.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES, help="Maximum request payload size in bytes")
    ap.add_argument("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S, help="Per-request socket timeout in seconds")
    ap.add_argument("--json-logs", action="store_true", help="Emit structured JSON logs to stderr")
    ap.add_argument("--tls-cert", default=None, help="Path to PEM TLS certificate file")
    ap.add_argument("--tls-key", default=None, help="Path to PEM TLS private key file")
    ap.add_argument("--prewarm", action="store_true", help="Preload GPU model/router or CPU dense encoder before binding server")
    args = ap.parse_args()

    ws_common_kwargs = dict(
        mode=args.mode,
        model_dir=args.model,
        router_ckpt=args.router,
        shard_dir=args.shard_dir,
        dense_model=args.dense_model,
        persist=args.persist,
        watch=args.watch,
        debounce_ms=args.debounce_ms,
        git_layers=args.git_layers,
        secret_firewall=not args.no_secret_firewall,
        secret_policy=args.secret_policy,
        dense_max_tokens=args.dense_max_tokens,
        namespace=args.namespace,
        ast_chunking=not args.no_ast,
        use_coreml=args.use_coreml,
        accelerator="openvino" if args.iris_xe else args.accelerator,
        openvino_device=args.openvino_device or ("GPU" if args.iris_xe else None),
        reranker=args.reranker,
        reranker_top_n=args.reranker_top_n,
        selector_adapter=args.selector_adapter,
    )
    ws = KVHawkWorkspace(
        repo_path=args.repo,
        cache_dir=args.cache_dir,
        **ws_common_kwargs,
    )
    mux = None
    if args.multi_workspace:
        from .local_daemon import DEFAULT_WORKSPACES_ROOT, WorkspaceMultiplexer

        mux = WorkspaceMultiplexer(
            default_workspace=ws,
            cache_root=args.workspace_cache_root or DEFAULT_WORKSPACES_ROOT,
            max_workspaces=args.max_workspaces,
            ws_kwargs=ws_common_kwargs,
        )
    for idx, m_spec in enumerate(args.mount_image or ()):
        if "=" in m_spec:
            ns_name, img_ref = m_spec.split("=", 1)
        else:
            img_ref = m_spec
            ns_name = Path(img_ref).name if Path(img_ref).exists() else img_ref.split(":", 1)[0]
        ws.mount_image(
            f"img_{idx}_{ns_name}",
            img_ref,
            namespace=ns_name,
            verify=True,
            store_dir=args.store,
            require_signature=args.require_signature,
            key_path=args.key,
        )
    if args.prewarm:
        ws.warmup()

    if not args.unix_socket and args.host not in ("127.0.0.1", "localhost", "::1") and not (args.token or args.read_token):
        _emit_log(
            args.json_logs,
            "security_warning",
            f"[SECURITY WARN] Binding unauthenticated HTTP daemon on {args.host}:{args.port}; set --token / --read-token before exposing to LAN/Tailscale.",
            host=args.host,
            port=args.port,
        )

    if args.unix_socket:
        from .local_daemon import create_unix_server

        srv = create_unix_server(
            ws,
            socket_path=args.unix_socket,
            api_token=args.token,
            read_token=args.read_token,
            max_body_bytes=args.max_body_bytes,
            request_timeout_s=args.request_timeout,
            json_logs=args.json_logs,
            multiplexer=mux,
        )
        listen_desc = f"unix://{args.unix_socket}"
    else:
        srv = create_server(
            ws,
            host=args.host,
            port=args.port,
            api_token=args.token,
            read_token=args.read_token,
            max_body_bytes=args.max_body_bytes,
            request_timeout_s=args.request_timeout,
            json_logs=args.json_logs,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            multiplexer=mux,
        )
        scheme = "https" if (args.tls_cert and args.tls_key) else "http"
        listen_desc = f"{scheme}://{args.host}:{args.port}"

    stop_once = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        if stop_once.is_set():
            return
        stop_once.set()
        _emit_log(args.json_logs, "shutdown", f"Received signal {signum}; shutting down gracefully", signal=signum)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except (OSError, ValueError):
                pass

    _emit_log(args.json_logs, "startup", f"Listening on {listen_desc} | stats={json.dumps(ws.stats())}", listen=listen_desc)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if mux is not None:
            mux.close_all()
        else:
            ws.close()
        _emit_log(args.json_logs, "stopped", f"Stopped {listen_desc}", listen=listen_desc)


if __name__ == "__main__":
    main()
