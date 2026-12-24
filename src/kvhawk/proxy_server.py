"""Zero-config transparent OpenAI / Ollama / llama-server proxy with `--max-ctx` guardrail (`ZERO_TORCH_OK`)."""
from __future__ import annotations

import argparse
import collections
import copy
import http.server
import json
import os
import queue
import signal
import socketserver
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_PROXY_HOST = "127.0.0.1"
DEFAULT_PROXY_PORT = 8421
DEFAULT_PROXY_UPSTREAM = "http://127.0.0.1:11434"
DEFAULT_MAX_CTX = 8192


def estimate_tokens(text: str) -> int:
    """Fast zero-dep token estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _extract_message_text(msg: Any) -> str:
    if not isinstance(msg, Mapping):
        return "" if msg is None else str(msg)
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _set_message_text(msg: Any, new_text: str) -> Any:
    if not isinstance(msg, Mapping):
        return copy.deepcopy(msg)
    out = copy.deepcopy(dict(msg))
    content = out.get("content")
    if isinstance(content, list):
        def _is_text_blk(blk: Any) -> bool:
            if isinstance(blk, str):
                return True
            if isinstance(blk, Mapping):
                btype = str(blk.get("type") or "").lower()
                return btype == "text" or (not btype and isinstance(blk.get("text"), str))
            return False

        has_non_text = any(not _is_text_blk(blk) for blk in content)
        if has_non_text:
            new_blocks: list[Any] = []
            inserted = False
            for blk in content:
                if _is_text_blk(blk):
                    if not inserted:
                        new_blocks.append({"type": "text", "text": new_text})
                        inserted = True
                else:
                    new_blocks.append(blk)
            if not inserted and new_text:
                new_blocks.insert(0, {"type": "text", "text": new_text})
            out["content"] = new_blocks
            return out
    out["content"] = new_text
    return out


def _estimate_message_tokens(msg: Any) -> int:
    if not isinstance(msg, Mapping):
        return 0 if msg is None else estimate_tokens(str(msg))
    # Include a small per-message framing overhead (~4 tokens)
    return 4 + estimate_tokens(_extract_message_text(msg))


def compact_text_middle(text: str, target_tokens: int) -> str:
    """Compact an oversized text/file dump cleanly by preserving head + tail within `target_tokens`."""
    raw_toks = estimate_tokens(text)
    if raw_toks <= target_tokens:
        return text
    budget_chars = max(64, int(target_tokens) * 4)
    marker_tpl = "\n\n[... compacted {saved} tokens by kvhawk proxy ...]\n\n"
    head_chars = max(24, int(budget_chars * 0.45))
    tail_chars = max(24, budget_chars - head_chars - 56)
    if head_chars + tail_chars >= len(text):
        return text
    dropped_chars = max(0, len(text) - head_chars - tail_chars)
    saved_toks = max(1, (dropped_chars + 3) // 4)
    marker = marker_tpl.format(saved=saved_toks)
    return text[:head_chars].rstrip() + marker + text[-tail_chars:].lstrip()


def compact_prompt_to_budget(prompt: str, max_ctx: int) -> tuple[str, dict[str, int]]:
    """Enforce `--max-ctx` on raw `/v1/completions` or `/api/generate` prompt strings."""
    raw_toks = estimate_tokens(prompt)
    budget = max(32, int(max_ctx))
    if raw_toks <= budget:
        return prompt, {
            "raw_tokens": raw_toks,
            "compacted_tokens": raw_toks,
            "tokens_saved": 0,
            "max_ctx": budget,
            "compacted": 0,
        }
    compacted = compact_text_middle(prompt, budget)
    comp_toks = estimate_tokens(compacted)
    return compacted, {
        "raw_tokens": raw_toks,
        "compacted_tokens": comp_toks,
        "tokens_saved": max(0, raw_toks - comp_toks),
        "max_ctx": budget,
        "compacted": 1,
    }


def compact_messages_to_budget(
    messages: Sequence[Mapping[str, Any]],
    max_ctx: int,
) -> tuple[list[Any], dict[str, int]]:
    """Compact/page oversized middle messages while preserving system prompt + latest user turn."""
    budget = max(32, int(max_ctx))
    msgs: list[Any] = [
        copy.deepcopy(dict(m)) if isinstance(m, Mapping) else copy.deepcopy(m)
        for m in messages
    ]
    raw_tokens = sum(_estimate_message_tokens(m) for m in msgs)
    if raw_tokens <= budget or not msgs:
        return msgs, {
            "raw_tokens": raw_tokens,
            "compacted_tokens": raw_tokens,
            "tokens_saved": 0,
            "compacted_turns": 0,
            "dropped_turns": 0,
            "max_ctx": budget,
        }

    # Partition into: leading system/developer prompts, middle history, and latest user turn (+ trailing msgs if any)
    sys_end = 0
    while (
        sys_end < len(msgs)
        and isinstance(msgs[sys_end], Mapping)
        and str(msgs[sys_end].get("role") or "").lower() in ("system", "developer")
    ):
        sys_end += 1

    last_user_idx: int | None = None
    for idx in range(len(msgs) - 1, sys_end - 1, -1):
        m_idx = msgs[idx]
        if isinstance(m_idx, Mapping) and str(m_idx.get("role") or "").lower() == "user":
            last_user_idx = idx
            break
    if last_user_idx is None:
        last_user_idx = len(msgs) - 1 if len(msgs) > sys_end else sys_end

    system_msgs = msgs[:sys_end]
    tail_msgs = msgs[last_user_idx:] if last_user_idx < len(msgs) else []
    middle_msgs = msgs[sys_end:last_user_idx]

    compacted_turns = 0
    dropped_turns = 0

    def _total(s: list[Any], m: list[Any], t: list[Any]) -> int:
        return sum(_estimate_message_tokens(x) for x in s) + sum(_estimate_message_tokens(x) for x in m) + sum(
            _estimate_message_tokens(x) for x in t
        )

    # Pass 1: compact oversized middle messages (file dumps, long tool outputs) while keeping structure
    if _total(system_msgs, middle_msgs, tail_msgs) > budget and middle_msgs:
        pinned_toks = sum(_estimate_message_tokens(x) for x in system_msgs) + sum(_estimate_message_tokens(x) for x in tail_msgs)
        mid_budget = max(0, budget - pinned_toks)
        per_msg_cap = max(48, mid_budget // max(1, len(middle_msgs))) if mid_budget > 0 else 48
        new_mid: list[Any] = []
        for m in middle_msgs:
            if not isinstance(m, Mapping):
                new_mid.append(m)
                continue
            mt = _estimate_message_tokens(m)
            if mt > per_msg_cap:
                txt = _extract_message_text(m)
                new_txt = compact_text_middle(txt, max(24, per_msg_cap - 4))
                new_mid.append(_set_message_text(m, new_txt))
                compacted_turns += 1
            else:
                new_mid.append(m)
        middle_msgs = new_mid

    # Pass 2: page out oldest middle turns if still over budget
    paged_summary_added = False
    while middle_msgs and _total(system_msgs, middle_msgs, tail_msgs) > budget:
        middle_msgs.pop(0)
        dropped_turns += 1

    if dropped_turns > 0 and middle_msgs is not None:
        marker_msg = {
            "role": "assistant",
            "content": f"[kvhawk proxy: paged {dropped_turns} earlier context turn(s) to fit --max-ctx {budget}]",
        }
        if _total(system_msgs, [marker_msg, *middle_msgs], tail_msgs) <= budget:
            middle_msgs.insert(0, marker_msg)
            paged_summary_added = True
    _ = paged_summary_added

    # Pass 3: if system + latest user turn ALONE exceed budget, compact oversized latest user payload (keeping tail question)
    if _total(system_msgs, middle_msgs, tail_msgs) > budget and tail_msgs:
        sys_toks = sum(_estimate_message_tokens(x) for x in system_msgs)
        avail_tail = max(32, budget - sys_toks)
        per_tail = max(24, avail_tail // len(tail_msgs))
        new_tail: list[Any] = []
        for m in tail_msgs:
            if not isinstance(m, Mapping):
                new_tail.append(m)
                continue
            if _estimate_message_tokens(m) > per_tail:
                txt = _extract_message_text(m)
                new_tail.append(_set_message_text(m, compact_text_middle(txt, max(20, per_tail - 4))))
                compacted_turns += 1
            else:
                new_tail.append(m)
        tail_msgs = new_tail

    # Pass 4: last-resort system truncation only if system alone exceeds budget
    if _total(system_msgs, middle_msgs, tail_msgs) > budget and system_msgs:
        tail_toks = sum(_estimate_message_tokens(x) for x in tail_msgs)
        avail_sys = max(24, budget - tail_toks)
        per_sys = max(20, avail_sys // len(system_msgs))
        new_sys: list[Any] = []
        for m in system_msgs:
            if not isinstance(m, Mapping):
                new_sys.append(m)
                continue
            if _estimate_message_tokens(m) > per_sys:
                txt = _extract_message_text(m)
                new_sys.append(_set_message_text(m, compact_text_middle(txt, max(16, per_sys - 4))))
                compacted_turns += 1
            else:
                new_sys.append(m)
        system_msgs = new_sys

    final_msgs = [*system_msgs, *middle_msgs, *tail_msgs]
    comp_tokens = sum(_estimate_message_tokens(m) for m in final_msgs)
    return final_msgs, {
        "raw_tokens": raw_tokens,
        "compacted_tokens": comp_tokens,
        "tokens_saved": max(0, raw_tokens - comp_tokens),
        "compacted_turns": compacted_turns,
        "dropped_turns": dropped_turns,
        "max_ctx": budget,
    }


class _ProxyTelemetryBridge:
    """Zero-PyTorch bridge emitting live `KVFrameRingEmitter` snapshots/SSE for `kvhawk proxy`."""

    _PALETTE: tuple[str, ...] = ("#38bdf8", "#34d399", "#a78bfa", "#fbbf24")

    def __init__(self, *, model_name: str = "kvhawk-proxy") -> None:
        self._lock = threading.Lock()
        self._step = 0
        self._tokens_saved_total = 0
        self._t0 = time.perf_counter()
        self._model_name = str(model_name or "kvhawk-proxy")[:32]
        self._subscribers: list[queue.Queue[str]] = []
        self._sub_lock = threading.Lock()
        self._recent_pages: collections.deque[tuple[str, str, int]] = collections.deque(maxlen=4)
        self._proto: Any = None
        self.emitter: Any = None
        try:
            from .top import protocol as _kv_proto
            from .top.emitter import KVFrameRingEmitter

            self._proto = _kv_proto
            self.emitter = KVFrameRingEmitter(maxlen=256, on_publish=self._publish_frame)
            self.emitter.start()
        except Exception:
            self._proto = None
            self.emitter = None

    @property
    def active(self) -> bool:
        return self._proto is not None and self.emitter is not None

    def _publish_frame(self, frame: Any) -> None:
        try:
            payload = frame.to_json(compact=True)
        except Exception:
            return
        with self._sub_lock:
            dead: list[queue.Queue[str]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def _build_idle_frame(self) -> dict[str, Any]:
        if not self.active:
            return {
                "schema": "kv_frame/v1",
                "step": 0,
                "model": self._model_name,
                "tokens_saved": self._tokens_saved_total,
                "event_note": "kvhawk proxy ready",
            }
        p = self._proto
        page = p.KVPage(
            id="p0",
            slab="proxy.kv",
            tier="L1-VRAM",
            flags=["RO"],
            tokens=0,
            attn_pct=100.0,
            x=0.5,
            y=0.5,
            color="#38bdf8",
            live=True,
        )
        fr = p.KVFrame(
            step=0,
            timestamp_ms=round((time.perf_counter() - self._t0) * 1000.0, 1),
            model=self._model_name,
            tier="PROCEDURAL",
            g1_pct=0.0,
            vram_gib=0.0,
            bf16_vram_gib=0.0,
            leak_mib=0.0,
            pages=[page],
            zone1=[],
            whiskers=[p.WhiskerSlot(1, "IDLE")],
            cow_branches=[p.CoWBranch("b0", None, "proxy:idle", "ACTIVE", ["p0"])],
            self_jev=p.SelfJevState(0.95, 0.94, 0.98, "PROCEED"),
            strace=[p.StraceEvent(0, "KV_PROXY", "p0", "proxy awaiting requests", "OK")],
            sonar_layers=[0.1] * 8,
            token_stream=[p.TokenAttribution("idle", "p0", "#38bdf8", 0.9)],
            deref=p.DerefInfo("p0", "proxy", "0", "00000000", "kvhawk proxy ready"),
            event_note="kvhawk proxy ready",
            tokens_saved=self._tokens_saved_total,
            usd_saved_sonnet=round((self._tokens_saved_total / 1_000_000.0) * 3.0, 6),
        )
        return fr.to_dict(compact=True)

    def snapshot_dict(self) -> dict[str, Any]:
        if self.active:
            fr = self.emitter.latest()
            if fr is not None:
                return fr.to_dict(compact=True)
        return self._build_idle_frame()

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=64)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def format_sse(self, payload_json: str) -> bytes:
        if self._proto is not None and hasattr(self._proto, "format_sse_event"):
            return self._proto.format_sse_event("frame", payload_json)
        return f"event: frame\ndata: {payload_json}\n\n".encode("utf-8")

    def emit_proxy_event(
        self,
        *,
        route: str,
        model: str,
        raw_tokens: int,
        compacted_tokens: int,
        tokens_saved: int,
        max_ctx: int,
        elapsed_ms: float,
    ) -> None:
        with self._lock:
            self._step += 1
            step = self._step
            self._tokens_saved_total += max(0, int(tokens_saved))
            total_saved = self._tokens_saved_total
            slab_name = f"{Path(str(model or 'llm')).name[:18]}.kv"
            self._recent_pages.appendleft((slab_name, route, max(1, compacted_tokens)))
            recent = list(self._recent_pages)

        if not self.active:
            return
        try:
            p = self._proto
            n_p = max(1, len(recent))
            pages = [
                p.KVPage(
                    id=f"p{idx}",
                    slab=s_name,
                    tier="L1-VRAM",
                    flags=["PIN", "RO"] if idx == 0 else ["RO"],
                    tokens=tk,
                    attn_pct=round(60.0 if idx == 0 else (40.0 / max(1, n_p - 1)), 1),
                    x=round(0.2 + 0.2 * idx, 2),
                    y=round(0.3 + 0.15 * (idx % 2), 2),
                    color=self._PALETTE[idx % len(self._PALETTE)],
                    live=True,
                )
                for idx, (s_name, _rt, tk) in enumerate(recent)
            ]
            pct_saved = round((100.0 * tokens_saved) / max(1, raw_tokens), 1)
            note = f"{route} {model}: {raw_tokens}->{compacted_tokens} tok (saved {tokens_saved}, ctx<={max_ctx})"
            frame = p.KVFrame(
                step=step,
                timestamp_ms=round((time.perf_counter() - self._t0) * 1000.0, 1),
                model=str(model or self._model_name)[:32],
                tier="PROCEDURAL",
                g1_pct=pct_saved,
                vram_gib=round(compacted_tokens * 0.000128, 3),
                bf16_vram_gib=round(raw_tokens * 0.000256, 3),
                leak_mib=0.0,
                pages=pages,
                zone1=[p.Zone1Chip(route, f"{compacted_tokens}t", "OK")],
                whiskers=[p.WhiskerSlot(1, "KV_PROXY" if tokens_saved == 0 else "KV_COMPACT")],
                cow_branches=[p.CoWBranch("b0", None, f"proxy:{model[:16]}", "ACTIVE", [pg.id for pg in pages])],
                self_jev=p.SelfJevState(0.96, 0.95, 0.98, "PROCEED"),
                strace=[
                    p.StraceEvent(
                        step,
                        "KV_COMPACT" if tokens_saved > 0 else "KV_PROXY",
                        "p0",
                        f"ctx {raw_tokens}->{compacted_tokens}/{max_ctx} ({elapsed_ms:.1f}ms)",
                        "OK",
                    )
                ],
                sonar_layers=[min(1.0, max(0.05, compacted_tokens / max(1.0, float(max_ctx))))] * 8,
                token_stream=[p.TokenAttribution(route, "p0", "#38bdf8", 0.95)],
                deref=p.DerefInfo("p0", route, f"0-{compacted_tokens}", "00000000", note[:72]),
                event_note=note[:96],
                tokens_saved=total_saved,
                usd_saved_sonnet=round((total_saved / 1_000_000.0) * 3.0, 6),
            )
            self.emitter.emit(frame)
        except Exception:
            pass

    def stats(self) -> dict[str, Any]:
        base = dict(self.emitter.stats()) if self.active else {"emitted": self._step, "dropped": 0, "published": self._step}
        with self._sub_lock:
            base["sse_subscribers"] = len(self._subscribers)
        base["tokens_saved_total"] = self._tokens_saved_total
        return base

    def stop(self) -> None:
        if self.emitter is not None:
            try:
                self.emitter.stop()
            except Exception:
                pass


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class KVHawkProxyServer:
    """Transparent local OpenAI / Ollama / llama-server HTTP proxy with `--max-ctx` guardrail & live KV telemetry."""

    def __init__(
        self,
        *,
        upstream_url: str = DEFAULT_PROXY_UPSTREAM,
        host: str = DEFAULT_PROXY_HOST,
        port: int = DEFAULT_PROXY_PORT,
        max_ctx: int = DEFAULT_MAX_CTX,
        timeout_s: float = 120.0,
        scrub_secrets: bool | None = None,
        prune_superseded: bool | None = None,
    ) -> None:
        self.upstream_url = str(upstream_url).rstrip("/")
        self.host = str(host)
        self.port = int(port)
        self.max_ctx = max(32, int(max_ctx))
        self.timeout_s = float(timeout_s)
        self.scrub_secrets = scrub_secrets
        self.prune_superseded = prune_superseded
        self.bridge = _ProxyTelemetryBridge(model_name="kvhawk-proxy")
        self._stats_lock = threading.Lock()
        self.requests_total = 0
        self.compacted_requests = 0
        self.tokens_saved_total = 0
        self.raw_tokens_total = 0
        self.compacted_tokens_total = 0
        self.secrets_redacted_total = 0
        self.superseded_pruned_total = 0
        self.superseded_tokens_saved_total = 0
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.bound_port}"

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "ok": True,
                "upstream_url": self.upstream_url,
                "host": self.host,
                "port": self.bound_port,
                "max_ctx": self.max_ctx,
                "requests_total": self.requests_total,
                "compacted_requests": self.compacted_requests,
                "raw_tokens_total": self.raw_tokens_total,
                "compacted_tokens_total": self.compacted_tokens_total,
                "tokens_saved_total": self.tokens_saved_total,
                "secrets_redacted_total": self.secrets_redacted_total,
                "superseded_pruned_total": self.superseded_pruned_total,
                "superseded_tokens_saved_total": self.superseded_tokens_saved_total,
                "kv_emitter": self.bridge.stats(),
            }

    def _record_metrics(
        self,
        *,
        raw_tokens: int,
        compacted_tokens: int,
        tokens_saved: int,
        secrets_redacted: int = 0,
        superseded_pruned: int = 0,
        superseded_tokens_saved: int = 0,
        did_compact: bool | None = None,
    ) -> None:
        with self._stats_lock:
            self.requests_total += 1
            compacted_flag = (tokens_saved > 0) if did_compact is None else bool(did_compact)
            if compacted_flag:
                self.compacted_requests += 1
            self.raw_tokens_total += max(0, int(raw_tokens))
            self.compacted_tokens_total += max(0, int(compacted_tokens))
            self.tokens_saved_total += max(0, int(tokens_saved))
            self.secrets_redacted_total += max(0, int(secrets_redacted))
            self.superseded_pruned_total += max(0, int(superseded_pruned))
            self.superseded_tokens_saved_total += max(0, int(superseded_tokens_saved))

    def start(self) -> dict[str, Any]:
        proxy_ref = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: Any, extra_headers: Mapping[str, str] | None = None) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                if path in ("/health", "/healthz"):
                    self._send_json(200, proxy_ref.stats())
                    return
                if path == "/v1/kv/snapshot":
                    self._send_json(200, proxy_ref.bridge.snapshot_dict())
                    return
                if path == "/v1/kv/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    q = proxy_ref.bridge.subscribe()
                    try:
                        snap = json.dumps(proxy_ref.bridge.snapshot_dict(), separators=(",", ":"))
                        self.wfile.write(proxy_ref.bridge.format_sse(snap))
                        self.wfile.flush()
                        while True:
                            try:
                                msg = q.get(timeout=1.0)
                                self.wfile.write(proxy_ref.bridge.format_sse(msg))
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                    except (OSError, BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        proxy_ref.bridge.unsubscribe(q)
                    return
                if path in ("/v1/models", "/api/tags"):
                    self._forward_request("GET", path, None)
                    return
                self._send_json(404, {"error": f"Unknown GET route: {path}"})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                if path not in ("/v1/chat/completions", "/v1/completions", "/api/chat", "/api/generate"):
                    self._send_json(404, {"error": f"Unknown POST route: {path}"})
                    return
                try:
                    clen = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    clen = 0
                raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                    return

                self._forward_request("POST", path, payload)

            def _forward_request(self, method: str, path: str, payload: dict[str, Any] | None) -> None:
                t0 = time.perf_counter()
                raw_tokens = 0
                compacted_tokens = 0
                tokens_saved = 0
                secrets_redacted = 0
                superseded_pruned = 0
                superseded_tokens_saved = 0
                did_compact = False
                model_name = "unknown"

                out_payload = payload
                if payload is not None:
                    from .context_pruner import prune_superseded_enabled, prune_superseded_tool_outputs
                    from .secret_scrubber import scrub_secrets as _scrub_text, scrub_secrets_in_obj

                    out_payload = copy.deepcopy(payload)
                    model_name = str(out_payload.get("model") or "local-llm")
                    if path in ("/v1/chat/completions", "/api/chat") and isinstance(out_payload.get("messages"), list):
                        scrubbed_msgs, s_findings = scrub_secrets_in_obj(
                            out_payload["messages"],
                            enabled=proxy_ref.scrub_secrets,
                        )
                        secrets_redacted = len(s_findings)
                        pre_prune_tokens = sum(_estimate_message_tokens(m) for m in scrubbed_msgs if isinstance(m, Mapping))
                        work_msgs = scrubbed_msgs
                        if prune_superseded_enabled(proxy_ref.prune_superseded):
                            prune_res = prune_superseded_tool_outputs(work_msgs)
                            work_msgs = prune_res["messages"]
                            superseded_pruned = int(prune_res["pruned_count"])
                            superseded_tokens_saved = int(prune_res["tokens_pruned"])
                        out_payload["messages"] = work_msgs
                        comp_msgs, cstats = compact_messages_to_budget(out_payload["messages"], proxy_ref.max_ctx)
                        out_payload["messages"] = comp_msgs
                        raw_tokens = max(pre_prune_tokens, int(cstats["raw_tokens"]))
                        compacted_tokens = int(cstats["compacted_tokens"])
                        tokens_saved = max(0, raw_tokens - compacted_tokens)
                        did_compact = bool(
                            int(cstats.get("tokens_saved", 0)) > 0
                            or int(cstats.get("compacted_turns", 0)) > 0
                            or int(cstats.get("dropped_turns", 0)) > 0
                        )
                    elif path in ("/v1/completions", "/api/generate") and isinstance(out_payload.get("prompt"), str):
                        scrubbed_prompt, s_findings = _scrub_text(
                            out_payload["prompt"],
                            enabled=proxy_ref.scrub_secrets,
                        )
                        secrets_redacted = len(s_findings)
                        out_payload["prompt"] = scrubbed_prompt
                        comp_prompt, cstats = compact_prompt_to_budget(out_payload["prompt"], proxy_ref.max_ctx)
                        out_payload["prompt"] = comp_prompt
                        raw_tokens = cstats["raw_tokens"]
                        compacted_tokens = cstats["compacted_tokens"]
                        tokens_saved = cstats["tokens_saved"]
                        did_compact = bool(int(cstats.get("compacted", 0)) > 0 or int(tokens_saved) > 0)

                target_url = f"{proxy_ref.upstream_url}{path}"
                req_headers: dict[str, str] = {"Accept": self.headers.get("Accept") or "application/json"}
                auth = self.headers.get("Authorization")
                if auth:
                    req_headers["Authorization"] = auth
                body_bytes: bytes | None = None
                if out_payload is not None:
                    body_bytes = json.dumps(out_payload).encode("utf-8")
                    req_headers["Content-Type"] = "application/json"

                req = urllib.request.Request(target_url, data=body_bytes, headers=req_headers, method=method)
                is_stream = bool(out_payload and out_payload.get("stream"))
                extra_hdrs = {
                    "X-KVHawk-Tokens-Saved": str(tokens_saved),
                    "X-KVHawk-Ctx-Budget": str(proxy_ref.max_ctx),
                    "X-KVHawk-Raw-Tokens": str(raw_tokens),
                    "X-KVHawk-Compacted-Tokens": str(compacted_tokens),
                    "X-KVHawk-Secrets-Redacted": str(secrets_redacted),
                    "X-KVHawk-Superseded-Pruned": str(superseded_pruned),
                }

                def _emit_post_metrics() -> None:
                    if method == "POST":
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        proxy_ref._record_metrics(
                            raw_tokens=raw_tokens,
                            compacted_tokens=compacted_tokens,
                            tokens_saved=tokens_saved,
                            secrets_redacted=secrets_redacted,
                            superseded_pruned=superseded_pruned,
                            superseded_tokens_saved=superseded_tokens_saved,
                            did_compact=did_compact,
                        )
                        proxy_ref.bridge.emit_proxy_event(
                            route=path,
                            model=model_name,
                            raw_tokens=raw_tokens,
                            compacted_tokens=compacted_tokens,
                            tokens_saved=tokens_saved,
                            max_ctx=proxy_ref.max_ctx,
                            elapsed_ms=elapsed_ms,
                        )

                try:
                    with urllib.request.urlopen(req, timeout=proxy_ref.timeout_s) as resp:
                        status = int(resp.status)
                        ctype = resp.headers.get("Content-Type") or "application/json"
                        if is_stream:
                            self.send_response(status)
                            self.send_header("Content-Type", ctype)
                            self.send_header("Transfer-Encoding", "chunked")
                            for hk, hv in extra_hdrs.items():
                                self.send_header(hk, hv)
                            self.end_headers()
                            while True:
                                chunk = resp.read(4096)
                                if not chunk:
                                    break
                                self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                                self.wfile.flush()
                            _emit_post_metrics()
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        else:
                            resp_bytes = resp.read()
                            _emit_post_metrics()
                            self.send_response(status)
                            self.send_header("Content-Type", ctype)
                            self.send_header("Content-Length", str(len(resp_bytes)))
                            for hk, hv in extra_hdrs.items():
                                self.send_header(hk, hv)
                            self.end_headers()
                            self.wfile.write(resp_bytes)
                except urllib.error.HTTPError as exc:
                    err_bytes = exc.read()
                    _emit_post_metrics()
                    self.send_response(int(exc.code))
                    self.send_header("Content-Type", exc.headers.get("Content-Type") or "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    for hk, hv in extra_hdrs.items():
                        self.send_header(hk, hv)
                    self.end_headers()
                    self.wfile.write(err_bytes)
                except Exception as exc:
                    _emit_post_metrics()
                    self._send_json(
                        502,
                        {"error": "upstream_unreachable", "upstream": target_url, "detail": str(exc)},
                        extra_headers=extra_hdrs,
                    )

        self._httpd = _ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="kvhawk-proxy")
        self._thread.start()
        return self.stats()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.bridge.stop()


def add_proxy_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--upstream",
        default=os.environ.get("KVHAWK_PROXY_UPSTREAM", DEFAULT_PROXY_UPSTREAM),
        help=f"Upstream OpenAI / Ollama / llama-server URL (default: {DEFAULT_PROXY_UPSTREAM})",
    )
    p.add_argument("--host", default=DEFAULT_PROXY_HOST, help=f"Proxy bind host (default: {DEFAULT_PROXY_HOST})")
    p.add_argument("--port", type=int, default=DEFAULT_PROXY_PORT, help=f"Proxy bind port (default: {DEFAULT_PROXY_PORT})")
    p.add_argument("--max-ctx", type=int, default=DEFAULT_MAX_CTX, help=f"Maximum context token budget guardrail (default: {DEFAULT_MAX_CTX})")
    p.add_argument("--timeout", type=float, default=120.0, help="Upstream request timeout in seconds (default: 120.0)")
    p.add_argument("--once", action="store_true", help="Start proxy, verify /health, print summary, and exit (for smoke checks)")
    p.add_argument("--json", action="store_true", help="Emit JSON output with --once")


def run_proxy_cli(args: argparse.Namespace) -> int:
    srv = KVHawkProxyServer(
        upstream_url=args.upstream,
        host=args.host,
        port=int(args.port),
        max_ctx=int(args.max_ctx),
        timeout_s=float(getattr(args, "timeout", 120.0)),
    )
    try:
        info = srv.start()
        if getattr(args, "once", False):
            if getattr(args, "json", False):
                print(json.dumps(info, indent=2))
            else:
                print(f"kvhawk proxy: http://{info['host']}:{info['port']} -> {info['upstream_url']} (max_ctx={info['max_ctx']})")
            return 0
        print(
            f"kvhawk proxy listening on http://{info['host']}:{info['port']} -> {info['upstream_url']} "
            f"(max_ctx={info['max_ctx']})\n"
            f"  Telemetry: http://{info['host']}:{info['port']}/v1/kv/snapshot (run `kvhawk top` in another tab)",
            flush=True,
        )
        stop_evt = threading.Event()

        def _sig(_signum: int, _frame: Any) -> None:
            stop_evt.set()

        try:
            signal.signal(signal.SIGINT, _sig)
            signal.signal(signal.SIGTERM, _sig)
        except Exception:
            pass
        while not stop_evt.is_set():
            stop_evt.wait(timeout=0.5)
        return 0
    finally:
        srv.stop()
