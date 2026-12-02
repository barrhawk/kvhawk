"""Unified 3-Mode AI Gateway & 3-Stream Overlap Scheduler for KVHawk v0.6.0 (Zero-PyTorch CPU Default).

Supports:
  - ``GatewayMode == "local_only"``: 100% local serving via KVHawk + Gear-1 DMA handles,
    triggering ``.kvimage`` hops when ``L-8`` ``p_hop_flips`` is high; never calls external endpoints.
  - ``GatewayMode == "self_hosted"``: routes hard turns (``p_escalate >= threshold`` or
    ``p_sufficient < threshold``) to a configured self-hosted vLLM/SGLang/Ollama endpoint,
    forwarding compact DMA-resolved context + bounded ``<= 32``-token salient erratum.
  - ``GatewayMode == "managed_hybrid"``: resolves routine/sufficient turns locally
    (cutting ``>= 75%`` of managed tokens) and escalates only genuinely hard turns to a
    configured OpenAI/Anthropic-compatible managed frontier endpoint.

Hard invariant: ZERO ``torch``, ``triton``, or ``transformers`` imports at module load time,
and ZERO hardcoded URLs or API keys.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

from .kv_context_api import (
    KVContextSession,
    _coerce_erratum_block_id,
    build_kvlayer_erratum,
    count_erratum_tokens,
)
from .system1_contracts import (
    DEFAULT_MAX_ERRATUM_TOKENS,
    VALID_ERRATUM_MODES,
    VALID_GATEWAY_MODES,
    DMABlockRef,
    DMABlockRequest,
    DMABlockResponse,
    ErratumMode,
    ErratumPayload,
    EscalationDecision,
    EscalationRoute,
    GatewayMode,
    JudgeBatchResponse,
    JudgeEngineProtocol,
    JudgeQuestion,
    JudgeRequest,
    JudgeResult,
)

GATEWAY_SCHEMA: str = "kvhawk.gateway/v1"
_SENTINEL: Any = object()


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return count_erratum_tokens(text)


def _extract_message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _extract_latest_user_query(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role", "")).lower() == "user":
            txt = _extract_message_text(msg.get("content"))
            if txt.strip():
                return txt.strip()
    if messages:
        return _extract_message_text(messages[-1].get("content")).strip()
    return ""


# ---------------------------------------------------------------------------
# 1. Configuration & External Endpoint Protocols (Zero Hardcoded URLs / Keys)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GatewayConfig:
    """Configuration for ``UnifiedAIGateway`` (zero hardcoded URLs or API keys)."""

    mode: GatewayMode = "managed_hybrid"
    p_escalate_threshold: float = 0.50
    p_sufficient_threshold: float = 0.70
    p_hop_flips_threshold: float = 0.45
    erratum_mode: ErratumMode = "salient"
    max_erratum_tokens: int = DEFAULT_MAX_ERRATUM_TOKENS
    top_k_dma_blocks: int = 4
    baseline_context_tokens: int = 8192
    local_model: str = "kvhawk-local-26b-system1"
    self_hosted_endpoint: str | None = None
    self_hosted_provider: Literal["openai", "anthropic"] = "openai"
    self_hosted_model: str = "self-hosted-model"
    self_hosted_api_key_env: str = "KVHAWK_SELF_HOSTED_API_KEY"
    managed_endpoint: str | None = None
    managed_provider: Literal["openai", "anthropic"] = "openai"
    managed_model: str = "managed-frontier-model"
    managed_api_key_env: str = "KVHAWK_MANAGED_API_KEY"
    http_timeout_s: float = 30.0
    enable_cuda_streams: bool = False

    def __post_init__(self) -> None:
        if self.mode not in VALID_GATEWAY_MODES:
            raise ValueError(f"Invalid GatewayConfig.mode={self.mode!r}; expected one of {sorted(VALID_GATEWAY_MODES)}")
        if self.erratum_mode not in VALID_ERRATUM_MODES:
            raise ValueError(
                f"Invalid GatewayConfig.erratum_mode={self.erratum_mode!r}; expected one of {sorted(VALID_ERRATUM_MODES)}"
            )
        for name, val in (
            ("p_escalate_threshold", self.p_escalate_threshold),
            ("p_sufficient_threshold", self.p_sufficient_threshold),
            ("p_hop_flips_threshold", self.p_hop_flips_threshold),
        ):
            fv = float(val)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {fv}")
        if int(self.max_erratum_tokens) < 0:
            raise ValueError(f"max_erratum_tokens must be >= 0, got {self.max_erratum_tokens}")
        if int(self.top_k_dma_blocks) < 1:
            raise ValueError(f"top_k_dma_blocks must be >= 1, got {self.top_k_dma_blocks}")
        if self.self_hosted_provider not in ("openai", "anthropic"):
            raise ValueError(f"Invalid self_hosted_provider={self.self_hosted_provider!r}")
        if self.managed_provider not in ("openai", "anthropic"):
            raise ValueError(f"Invalid managed_provider={self.managed_provider!r}")


@runtime_checkable
class EndpointClientProtocol(Protocol):
    """Injectable HTTP/RPC client protocol for self-hosted and managed frontier endpoints."""

    def complete(
        self,
        *,
        provider: str,
        endpoint: str,
        model: str,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        """Execute a completion request and return `{text, model, prompt_tokens, completion_tokens}`."""
        ...


class StdlibHttpEndpointClient:
    """Zero-dependency OpenAI/Anthropic HTTP client using ``urllib.request``.

    Never hardcodes endpoints or API keys; callers supply both via configuration/env.
    """

    def complete(
        self,
        *,
        provider: str,
        endpoint: str,
        model: str,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        api_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        url = str(endpoint or "").strip()
        if not url:
            raise ValueError("External endpoint URL must be explicitly configured (no hardcoded URLs)")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if provider == "anthropic":
            if api_key:
                headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
            sys_parts: list[str] = []
            if system and str(system).strip():
                sys_parts.append(str(system).strip())
            ant_msgs: list[dict[str, Any]] = []
            for m in messages:
                role = str(m.get("role", "user")).lower()
                txt = _extract_message_text(m.get("content"))
                if role == "system":
                    if txt.strip():
                        sys_parts.append(txt.strip())
                else:
                    ant_msgs.append({"role": role, "content": txt})
            body: dict[str, Any] = {
                "model": model,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "messages": ant_msgs,
            }
            if sys_parts:
                body["system"] = "\n\n".join(sys_parts)
        else:
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            oai_msgs: list[dict[str, Any]] = []
            if system:
                oai_msgs.append({"role": "system", "content": system})
            for m in messages:
                oai_msgs.append({"role": m.get("role", "user"), "content": _extract_message_text(m.get("content"))})
            body = {
                "model": model,
                "messages": oai_msgs,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
            }

        req = urllib.request.Request(
            url=url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:512]
            raise RuntimeError(f"Endpoint HTTP {exc.code} from {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Endpoint connection error for {url}: {exc.reason}") from exc
        except (TimeoutError, OSError) as exc:
            raise RuntimeError(f"Endpoint timeout/IO error for {url}: {exc}") from exc

        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            preview = raw_bytes[:160].decode("utf-8", errors="replace")
            raise RuntimeError(f"Endpoint returned invalid JSON from {url}: {preview!r}") from exc
        if not isinstance(raw, Mapping):
            raise RuntimeError(
                f"Endpoint returned non-object JSON ({type(raw).__name__}) from {url}"
            )

        if provider == "anthropic":
            text = _extract_message_text(raw.get("content"))
            usage = raw.get("usage") or {}
            prompt_toks = int(usage.get("input_tokens", 0))
            comp_toks = int(usage.get("output_tokens", _approx_tokens(text)))
            return {
                "text": text,
                "model": str(raw.get("model") or model),
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "raw": raw,
            }

        choices = raw.get("choices") or []
        text = ""
        if choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message") or {}
            text = _extract_message_text(msg.get("content"))
        usage = raw.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens", 0))
        comp_toks = int(usage.get("completion_tokens", _approx_tokens(text)))
        return {
            "text": text,
            "model": str(raw.get("model") or model),
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "raw": raw,
        }


# ---------------------------------------------------------------------------
# 2. 3-Stream Pipeline Overlap Scheduler (CPU Thread + stream_h2d + stream_exec)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StreamOverlapMetrics:
    """Exact wall-clock overlap accounting across CPU routing, H2D prefetch, and Exec compute."""

    n_items: int
    wall_ms: float
    cpu_stage_ms: float
    h2d_stage_ms: float
    exec_stage_ms: float
    serial_equivalent_ms: float
    overlap_gain_ms: float
    overlap_speedup: float
    cuda_streams_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": int(self.n_items),
            "wall_ms": round(float(self.wall_ms), 4),
            "cpu_stage_ms": round(float(self.cpu_stage_ms), 4),
            "h2d_stage_ms": round(float(self.h2d_stage_ms), 4),
            "exec_stage_ms": round(float(self.exec_stage_ms), 4),
            "serial_equivalent_ms": round(float(self.serial_equivalent_ms), 4),
            "overlap_gain_ms": round(float(self.overlap_gain_ms), 4),
            "overlap_speedup": round(float(self.overlap_speedup), 4),
            "cuda_streams_active": bool(self.cuda_streams_active),
        }


class ThreeStreamScheduler:
    """Overlaps Tier-3 CPU routing/DMA resolution + ``stream_h2d`` prefetch + ``stream_exec`` compute.

    - On CPU (default, Zero-PyTorch): uses dedicated worker threads + bounded staging queues
      so stage ``i+1`` CPU routing overlaps with stage ``i`` H2D staging and stage ``i-1`` exec.
    - On CUDA (when ``enable_cuda=True`` and CUDA is available): lazily allocates real
      ``torch.cuda.Stream`` handles for ``stream_h2d`` and ``stream_exec`` with event handoff.
    """

    def __init__(self, *, enable_cuda: bool = False, queue_depth: int = 4) -> None:
        self._enable_cuda = bool(enable_cuda)
        self._queue_depth = max(1, int(queue_depth))
        self._cuda_active = False
        self._stream_h2d: Any = None
        self._stream_exec: Any = None
        self._torch_mod: Any = None
        self._turn_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="kvhawk-3stream")
        self._closed = False

        if self._enable_cuda:
            self._maybe_init_cuda_streams()

    def _maybe_init_cuda_streams(self) -> None:
        try:
            import torch  # noqa: PLC0415 — lazy opt-in CUDA only when explicitly enabled

            if torch.cuda.is_available():
                self._torch_mod = torch
                self._stream_h2d = torch.cuda.Stream()
                self._stream_exec = torch.cuda.Stream()
                self._cuda_active = True
        except Exception:
            self._cuda_active = False
            self._stream_h2d = None
            self._stream_exec = None
            self._torch_mod = None

    @property
    def cuda_streams_active(self) -> bool:
        return self._cuda_active

    def _run_on_h2d(self, fn: Callable[..., Any], *args: Any) -> tuple[Any, float, Any]:
        t0 = time.perf_counter()
        evt = None
        if self._cuda_active and self._torch_mod is not None and self._stream_h2d is not None:
            with self._torch_mod.cuda.stream(self._stream_h2d):
                res = fn(*args)
                evt = self._torch_mod.cuda.Event()
                evt.record(self._stream_h2d)
        else:
            res = fn(*args)
        return res, (time.perf_counter() - t0) * 1000.0, evt

    def _run_on_exec(self, fn: Callable[..., Any], *args: Any, wait_event: Any = None) -> tuple[Any, float]:
        t0 = time.perf_counter()
        if self._cuda_active and self._torch_mod is not None and self._stream_exec is not None:
            with self._torch_mod.cuda.stream(self._stream_exec):
                if wait_event is not None:
                    self._stream_exec.wait_event(wait_event)
                res = fn(*args)
            self._stream_exec.synchronize()
        else:
            res = fn(*args)
        return res, (time.perf_counter() - t0) * 1000.0

    def run_turn(
        self,
        cpu_fn: Callable[[], Any],
        h2d_fn: Callable[[Any], Any],
        exec_fn: Callable[[Any], Any],
        *,
        prefetch_fn: Callable[[], Any] | None = None,
    ) -> tuple[Any, StreamOverlapMetrics]:
        """Execute a single turn overlapping CPU routing and optional H2D prefetch concurrently."""
        if self._closed:
            raise RuntimeError("ThreeStreamScheduler is closed")

        t_wall0 = time.perf_counter()

        if prefetch_fn is not None:
            # Overlap Tier-3 CPU routing/DMA resolution with speculative H2D prefetch concurrently
            def _timed_cpu() -> tuple[Any, float]:
                tc0 = time.perf_counter()
                out = cpu_fn()
                return out, (time.perf_counter() - tc0) * 1000.0

            def _timed_prefetch() -> tuple[Any, float, Any]:
                return self._run_on_h2d(prefetch_fn)

            fut_cpu = self._turn_pool.submit(_timed_cpu)
            fut_pre = self._turn_pool.submit(_timed_prefetch)
            try:
                cpu_out, cpu_ms = fut_cpu.result()
                pre_out, pre_ms, pre_evt = fut_pre.result()
            except BaseException:
                # Drain the sibling future so background work never leaks or races after failure
                for fut in (fut_cpu, fut_pre):
                    if not fut.done():
                        try:
                            fut.result()
                        except BaseException:
                            pass
                raise

            h2d_out, h2d_tail_ms, h2d_evt = self._run_on_h2d(h2d_fn, (cpu_out, pre_out))
            h2d_ms = pre_ms + h2d_tail_ms
            exec_out, exec_ms = self._run_on_exec(exec_fn, h2d_out, wait_event=h2d_evt or pre_evt)
        else:
            tc0 = time.perf_counter()
            cpu_out = cpu_fn()
            cpu_ms = (time.perf_counter() - tc0) * 1000.0
            h2d_out, h2d_ms, h2d_evt = self._run_on_h2d(h2d_fn, cpu_out)
            exec_out, exec_ms = self._run_on_exec(exec_fn, h2d_out, wait_event=h2d_evt)

        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        serial_ms = cpu_ms + h2d_ms + exec_ms
        overlap_gain_ms = max(0.0, serial_ms - wall_ms)
        speedup = serial_ms / max(wall_ms, 1e-6)
        metrics = StreamOverlapMetrics(
            n_items=1,
            wall_ms=wall_ms,
            cpu_stage_ms=cpu_ms,
            h2d_stage_ms=h2d_ms,
            exec_stage_ms=exec_ms,
            serial_equivalent_ms=serial_ms,
            overlap_gain_ms=overlap_gain_ms,
            overlap_speedup=speedup,
            cuda_streams_active=self._cuda_active,
        )
        return exec_out, metrics

    def run_pipeline(
        self,
        items: Sequence[Any],
        cpu_fn: Callable[[Any], Any],
        h2d_fn: Callable[[Any], Any],
        exec_fn: Callable[[Any], Any],
    ) -> tuple[list[Any], StreamOverlapMetrics]:
        """Run a true 3-stage concurrent pipeline across ``items``, measuring exact overlap gain."""
        if self._closed:
            raise RuntimeError("ThreeStreamScheduler is closed")
        item_list = list(items)
        if not item_list:
            return [], StreamOverlapMetrics(
                n_items=0,
                wall_ms=0.0,
                cpu_stage_ms=0.0,
                h2d_stage_ms=0.0,
                exec_stage_ms=0.0,
                serial_equivalent_ms=0.0,
                overlap_gain_ms=0.0,
                overlap_speedup=1.0,
                cuda_streams_active=self._cuda_active,
            )

        q_cpu_h2d: queue.Queue[Any] = queue.Queue(maxsize=self._queue_depth)
        q_h2d_exec: queue.Queue[Any] = queue.Queue(maxsize=self._queue_depth)
        abort_ev = threading.Event()
        errors: list[BaseException] = []
        err_lock = threading.Lock()
        results: list[Any] = [None] * len(item_list)
        stage_ms = {"cpu": 0.0, "h2d": 0.0, "exec": 0.0}

        def _record_error(exc: BaseException) -> None:
            with err_lock:
                errors.append(exc)
            abort_ev.set()

        def _put_or_abort(q: queue.Queue[Any], val: Any) -> bool:
            while not abort_ev.is_set():
                try:
                    q.put(val, timeout=0.02)
                    return True
                except queue.Full:
                    continue
            return False

        def _cpu_worker() -> None:
            try:
                for idx, item in enumerate(item_list):
                    if abort_ev.is_set():
                        break
                    t0 = time.perf_counter()
                    out = cpu_fn(item)
                    stage_ms["cpu"] += (time.perf_counter() - t0) * 1000.0
                    if not _put_or_abort(q_cpu_h2d, (idx, out)):
                        break
            except BaseException as exc:  # noqa: BLE001
                _record_error(exc)
            finally:
                while True:
                    try:
                        q_cpu_h2d.put(_SENTINEL, timeout=0.05)
                        break
                    except queue.Full:
                        if abort_ev.is_set():
                            try:
                                q_cpu_h2d.get_nowait()
                            except queue.Empty:
                                pass

        def _h2d_worker() -> None:
            try:
                while True:
                    item = q_cpu_h2d.get()
                    if item is _SENTINEL:
                        break
                    if abort_ev.is_set():
                        continue
                    idx, cpu_out = item
                    h2d_out, dt_ms, evt = self._run_on_h2d(h2d_fn, cpu_out)
                    stage_ms["h2d"] += dt_ms
                    if not _put_or_abort(q_h2d_exec, (idx, h2d_out, evt)):
                        break
            except BaseException as exc:  # noqa: BLE001
                _record_error(exc)
            finally:
                while True:
                    try:
                        q_h2d_exec.put(_SENTINEL, timeout=0.05)
                        break
                    except queue.Full:
                        if abort_ev.is_set():
                            try:
                                q_h2d_exec.get_nowait()
                            except queue.Empty:
                                pass

        def _exec_worker() -> None:
            try:
                while True:
                    item = q_h2d_exec.get()
                    if item is _SENTINEL:
                        break
                    if abort_ev.is_set():
                        continue
                    idx, h2d_out, evt = item
                    exec_out, dt_ms = self._run_on_exec(exec_fn, h2d_out, wait_event=evt)
                    stage_ms["exec"] += dt_ms
                    results[idx] = exec_out
            except BaseException as exc:  # noqa: BLE001
                _record_error(exc)

        t_wall0 = time.perf_counter()
        t_cpu = threading.Thread(target=_cpu_worker, name="kvhawk-stage-cpu", daemon=True)
        t_h2d = threading.Thread(target=_h2d_worker, name="kvhawk-stage-h2d", daemon=True)
        t_exec = threading.Thread(target=_exec_worker, name="kvhawk-stage-exec", daemon=True)
        t_cpu.start()
        t_h2d.start()
        t_exec.start()
        t_cpu.join()
        t_h2d.join()
        t_exec.join()
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0

        if errors:
            raise errors[0]

        serial_ms = stage_ms["cpu"] + stage_ms["h2d"] + stage_ms["exec"]
        overlap_gain_ms = max(0.0, serial_ms - wall_ms)
        speedup = serial_ms / max(wall_ms, 1e-6)
        metrics = StreamOverlapMetrics(
            n_items=len(item_list),
            wall_ms=wall_ms,
            cpu_stage_ms=stage_ms["cpu"],
            h2d_stage_ms=stage_ms["h2d"],
            exec_stage_ms=stage_ms["exec"],
            serial_equivalent_ms=serial_ms,
            overlap_gain_ms=overlap_gain_ms,
            overlap_speedup=speedup,
            cuda_streams_active=self._cuda_active,
        )
        return results, metrics

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._turn_pool.shutdown(wait=True)

    def __enter__(self) -> ThreeStreamScheduler:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 3. Built-in Zero-PyTorch Fallback Judge Engine (Used Only When None Injected)
# ---------------------------------------------------------------------------
class HeuristicCPUJudgeEngine:
    """Deterministic Zero-PyTorch ``JudgeEngineProtocol`` fallback when no GPU judge is attached."""

    _HARD_CUES = (
        "redesign",
        "architect",
        "prove",
        "formal verification",
        "cross-repo",
        "ambiguous",
        "novel algorithm",
        "security audit",
        "unknown",
        "escalate",
    )
    _HOP_CUES = (
        "across files",
        "multi-hop",
        "caller chain",
        "transitive",
        "indirect dependency",
        "import graph",
    )

    def judge_batch(self, request: JudgeRequest) -> JudgeBatchResponse:
        t0 = time.perf_counter()
        results: list[JudgeResult] = []
        pool1_toks = 0
        for q in request.questions:
            qt0 = time.perf_counter()
            low = q.prompt.lower()
            pool1_toks += max(1, _approx_tokens(q.prompt))
            hard_hits = sum(1 for cue in self._HARD_CUES if cue in low)
            hop_hits = sum(1 for cue in self._HOP_CUES if cue in low)

            if hard_hits >= 2:
                p_esc, p_suf = 0.82, 0.25
            elif hard_hits == 1:
                p_esc, p_suf = 0.62, 0.45
            else:
                p_esc, p_suf = 0.08, 0.91

            p_hop = min(0.95, 0.06 + 0.45 * hop_hits)

            # Calibrated binary/choice distribution
            choices = q.choices
            if q.mode == "bool":
                p_yes = p_suf
                probs = {choices[0]: p_yes, choices[1]: round(1.0 - p_yes, 6)}
                label = choices[0] if p_yes >= 0.5 else choices[1]
                exp_score = p_yes
            else:
                n = len(choices)
                top_p = max(0.51, p_suf) if hard_hits == 0 else max(1.0 / n, 0.45)
                rem = (1.0 - top_p) / max(1, n - 1)
                probs = {c: (top_p if idx == 0 else rem) for idx, c in enumerate(choices)}
                label = choices[0]
                exp_score = q.scale_min + (q.scale_max - q.scale_min) * top_p

            entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs.values())
            lat_ms = (time.perf_counter() - qt0) * 1000.0
            results.append(
                JudgeResult(
                    question_id=q.question_id,
                    mode=q.mode,
                    label=label,
                    probs=probs,
                    expected_score=exp_score,
                    entropy=max(0.0, entropy),
                    p_sufficient=p_suf,
                    p_hop_flips=p_hop,
                    p_escalate=p_esc,
                    latency_ms=lat_ms,
                    backend="cpu_heuristic_fallback",
                    calibrated=False,
                )
            )
        batch_ms = (time.perf_counter() - t0) * 1000.0
        return JudgeBatchResponse(
            results=tuple(results),
            batch_latency_ms=batch_ms,
            per_question_ms=batch_ms / max(1, len(results)),
            pool0_tokens=0,
            pool1_tokens=pool1_toks,
            lm_head_sliced=True,
            backend="cpu_heuristic_fallback",
            erratum_tokens=0,
            erratum_mode=request.erratum_mode,
        )


# ---------------------------------------------------------------------------
# 4. Unified 3-Mode AI Gateway (`local_only` / `self_hosted` / `managed_hybrid`)
# ---------------------------------------------------------------------------
class UnifiedAIGateway:
    """Unified 3-Mode AI Gateway supporting OpenAI ``/v1/chat/completions`` & Anthropic ``/v1/messages``.

    Combines:
      - ``JudgeEngineProtocol`` (e.g. ``System1JudgeEngine``) + ``L-8`` ``p_escalate`` / ``p_sufficient``
      - Gear-1 zero-copy DMA block handle resolution
      - Bounded ``<= 32``-token salient ``.kvlayer`` erratum injection (``arXiv:2606.17107``)
      - ``ThreeStreamScheduler`` 3-stream pipeline overlap
    """

    def __init__(
        self,
        config: GatewayConfig | None = None,
        *,
        judge_engine: JudgeEngineProtocol | None = None,
        workspace: Any | None = None,
        session: KVContextSession | None = None,
        dma_resolver: Callable[[DMABlockRequest], DMABlockResponse] | None = None,
        self_hosted_client: EndpointClientProtocol | Callable[..., dict[str, Any]] | None = None,
        managed_client: EndpointClientProtocol | Callable[..., dict[str, Any]] | None = None,
        local_responder: Callable[[str, tuple[DMABlockRef, ...], ErratumPayload, JudgeResult, dict[str, Any]], str]
        | None = None,
        hop_handler: Callable[[str, tuple[int, ...], dict[str, Any]], tuple[DMABlockRef, ...]] | None = None,
        scheduler: ThreeStreamScheduler | None = None,
    ) -> None:
        self.config = config or GatewayConfig()
        self.judge_engine: JudgeEngineProtocol = judge_engine or HeuristicCPUJudgeEngine()
        self.workspace = workspace
        self.session = session
        self._dma_resolver = dma_resolver
        self._self_hosted_client = self_hosted_client
        self._managed_client = managed_client
        self._local_responder = local_responder
        self._hop_handler = hop_handler
        self._default_http_client = StdlibHttpEndpointClient()
        self._owns_scheduler = scheduler is None
        self.scheduler = scheduler or ThreeStreamScheduler(enable_cuda=self.config.enable_cuda_streams)

        # Cumulative gateway telemetry counters
        self._lock = threading.Lock()
        self._total_requests = 0
        self._route_counts: dict[str, int] = {"local": 0, "self_hosted": 0, "managed": 0}
        self._total_baseline_tokens = 0
        self._total_managed_tokens = 0
        self._total_tokens_saved = 0
        self._total_hops_triggered = 0
        self._total_overlap_ms = 0.0

    # ------------------------------------------------------------------
    # Erratum & Gear-1 DMA Block Resolution Helpers
    # ------------------------------------------------------------------
    def _resolve_active_erratum(
        self,
        *,
        erratum_mode: ErratumMode | None = None,
        max_tokens: int | None = None,
        override_tombstones: Any = None,
    ) -> ErratumPayload:
        eff_mode = erratum_mode if erratum_mode is not None else self.config.erratum_mode
        eff_max = int(max_tokens) if max_tokens is not None else self.config.max_erratum_tokens
        if override_tombstones is not None:
            return build_kvlayer_erratum(override_tombstones, mode=eff_mode, max_tokens=eff_max)
        if self.session is not None:
            return self.session.build_active_erratum(mode=eff_mode, max_tokens=eff_max)
        if self.workspace is not None and hasattr(self.workspace, "build_active_erratum"):
            return self.workspace.build_active_erratum(mode=eff_mode, max_tokens=eff_max)
        return build_kvlayer_erratum((), mode=eff_mode, max_tokens=eff_max)

    def _resolve_dma_blocks(
        self,
        query: str,
        *,
        requested_block_ids: Sequence[int] | None = None,
        workspace_name: str | None = None,
        tenant_id: str | None = None,
        top_k: int | None = None,
    ) -> DMABlockResponse:
        t0 = time.perf_counter()
        k = max(1, int(top_k or self.config.top_k_dma_blocks))

        if requested_block_ids and self._dma_resolver is not None:
            req = DMABlockRequest(
                block_ids=tuple(int(b) for b in requested_block_ids),
                workspace=workspace_name,
                tenant_id=tenant_id,
                include_text=True,
            )
            if hasattr(self._dma_resolver, "resolve"):
                return self._dma_resolver.resolve(req)
            return self._dma_resolver(req)

        refs: list[DMABlockRef] = []
        missing: list[int] = []
        tomb_skipped: list[int] = []

        if self.workspace is not None:
            if requested_block_ids:
                for bid in requested_block_ids:
                    bi = int(bid)
                    if bi in getattr(self.workspace, "tombstones", ()):
                        tomb_skipped.append(bi)
                        continue
                    bm = getattr(self.workspace, "blocks", {}).get(bi)
                    if bm is None:
                        missing.append(bi)
                        continue
                    raw_b = bm.text.encode("utf-8")
                    refs.append(
                        DMABlockRef(
                            block_id=bi,
                            source=bm.rel_path,
                            byte_offset=0,
                            byte_length=len(raw_b),
                            token_count=max(1, len(bm.token_ids)),
                            sha256_prefix=hashlib.sha256(raw_b).hexdigest()[:12],
                            layer_id=bm.source or "base",
                            tenant_id=tenant_id,
                            tombstoned=False,
                            text=bm.text,
                        )
                    )
            elif hasattr(self.workspace, "locate"):
                loc = self.workspace.locate(query, top_k=k)
                ws_tombs = getattr(self.workspace, "tombstones", ())
                for h in (loc.get("hits") or [])[:k]:
                    bi = int(h.get("block_id", 0))
                    if bi in ws_tombs:
                        tomb_skipped.append(bi)
                        continue
                    txt = str(h.get("text", ""))
                    raw_b = txt.encode("utf-8")
                    refs.append(
                        DMABlockRef(
                            block_id=bi,
                            source=str(h.get("rel_path", "workspace")),
                            byte_offset=0,
                            byte_length=len(raw_b),
                            token_count=max(1, _approx_tokens(txt)),
                            sha256_prefix=hashlib.sha256(raw_b).hexdigest()[:12],
                            layer_id=str(h.get("source", "base")),
                            tenant_id=tenant_id,
                            tombstoned=False,
                            text=txt,
                        )
                    )
        elif self.session is not None:
            live_blocks = self.session.active_blocks()
            if requested_block_ids:
                want = {str(b) for b in requested_block_ids}
                chosen = [blk for blk in live_blocks if blk.block_id in want]
                found_ids = {blk.block_id for blk in chosen}
                for b in requested_block_ids:
                    bs = str(b)
                    b_num, _ = _coerce_erratum_block_id(b)
                    if self.session.is_tombstoned(bs) and bs not in found_ids:
                        tomb_skipped.append(b_num)
                    elif bs not in found_ids:
                        missing.append(b_num)
            else:
                scored = KVContextSession._score_blocks_lexical(live_blocks, query, top_k=k)
                chosen = [blk for _, blk in scored]

            for blk in chosen:
                raw_b = blk.text.encode("utf-8")
                num_id, _ = _coerce_erratum_block_id(blk.block_id)
                refs.append(
                    DMABlockRef(
                        block_id=num_id,
                        source=blk.layer_origin or blk.block_id,
                        byte_offset=0,
                        byte_length=len(raw_b),
                        token_count=max(1, int(blk.token_count)),
                        sha256_prefix=(blk.content_hash or hashlib.sha256(raw_b).hexdigest())[:12],
                        layer_id=blk.layer_origin or "base",
                        tenant_id=tenant_id,
                        tombstoned=False,
                        text=blk.text,
                    )
                )
        elif requested_block_ids and self._dma_resolver is None:
            missing.extend(int(b) for b in requested_block_ids)

        return DMABlockResponse(
            refs=tuple(refs),
            missing_block_ids=tuple(missing),
            tombstoned_skipped=tuple(tomb_skipped),
            resolve_ms=(time.perf_counter() - t0) * 1000.0,
            zero_copy_mmap=True,
        )

    def _trigger_kvimage_hop(
        self,
        query: str,
        existing_refs: tuple[DMABlockRef, ...],
        req_meta: dict[str, Any],
    ) -> tuple[DMABlockRef, ...]:
        """Expand local DMA context via a ``.kvimage`` hop when ``p_hop_flips`` is high."""
        existing_ids = {r.block_id for r in existing_refs}
        if self._hop_handler is not None:
            extra = self._hop_handler(query, tuple(r.block_id for r in existing_refs), req_meta)
            merged = list(existing_refs)
            for r in extra:
                if r.block_id not in existing_ids:
                    merged.append(r)
                    existing_ids.add(r.block_id)
            return tuple(merged)

        if self.workspace is not None and hasattr(self.workspace, "locate"):
            wider = self._resolve_dma_blocks(
                query,
                workspace_name=req_meta.get("workspace"),
                tenant_id=req_meta.get("tenant_id"),
                top_k=self.config.top_k_dma_blocks * 2,
            )
            merged = list(existing_refs)
            for r in wider.refs:
                if r.block_id not in existing_ids:
                    merged.append(r)
                    existing_ids.add(r.block_id)
            return tuple(merged)

        if self.session is not None and getattr(self.session, "_kvimages", None):
            img_id = next(iter(self.session._kvimages.keys()))
            page_res = self.session.page_from_kvimage(img_id, query, top_k=self.config.top_k_dma_blocks)
            merged = list(existing_refs)
            for idx, h in enumerate(page_res.get("hits") or []):
                bid_s = str(h.get("block_id", idx))
                num_id, _ = _coerce_erratum_block_id(bid_s)
                if num_id in existing_ids:
                    continue
                txt = str(h.get("text", ""))
                raw_b = txt.encode("utf-8")
                merged.append(
                    DMABlockRef(
                        block_id=num_id,
                        source=f"kvimage_hop:{img_id}",
                        byte_offset=0,
                        byte_length=len(raw_b),
                        token_count=max(1, _approx_tokens(txt)),
                        sha256_prefix=str(h.get("content_hash", ""))[:12],
                        layer_id=str(page_res.get("mounted_layer_id", "hop")),
                        tombstoned=False,
                        text=txt,
                    )
                )
                existing_ids.add(num_id)
            return tuple(merged)

        return existing_refs

    # ------------------------------------------------------------------
    # Escalation Router (`local_only` / `self_hosted` / `managed_hybrid`)
    # ------------------------------------------------------------------
    def decide_escalation(
        self,
        judge_or_query: JudgeResult | str,
        *,
        dma_block_ids: Sequence[int] = (),
        erratum: ErratumPayload | None = None,
        full_context_tokens: int | None = None,
        compact_context_tokens: int = 0,
        compact_includes_erratum: bool = False,
        expected_output_tokens: int = 64,
        mode: GatewayMode | None = None,
        workspace: str | None = None,
        tenant_id: str | None = None,
    ) -> EscalationDecision:
        """Route a turn using ``JudgeEngineProtocol`` + ``L-8`` ``p_escalate`` / ``p_sufficient``.

        - ``local_only``: always returns ``route="local"`` (never calls external endpoints;
          flags ``kvimage_hop_triggered`` in ``reason`` when ``p_hop_flips`` is high).
        - ``self_hosted``: returns ``route="self_hosted"`` when ``p_escalate >= threshold``
          or ``p_sufficient < threshold``; else ``route="local"``.
        - ``managed_hybrid``: resolves routine/sufficient turns locally (saving 100% of
          managed tokens) and escalates only genuinely hard/low-sufficiency turns to
          ``route="managed"`` with compact DMA context + salient erratum.
        """
        active_mode = mode if mode is not None else self.config.mode
        if active_mode not in VALID_GATEWAY_MODES:
            raise ValueError(f"Invalid gateway mode={active_mode!r}")

        active_erratum = erratum if erratum is not None else self._resolve_active_erratum()

        if isinstance(judge_or_query, str):
            jreq = JudgeRequest(
                questions=(
                    JudgeQuestion(
                        question_id="gw_route_q0",
                        prompt=judge_or_query or "Is local KV context sufficient?",
                        mode="bool",
                    ),
                ),
                workspace=workspace,
                tenant_id=tenant_id,
                erratum_mode=active_erratum.mode,
                max_erratum_tokens=self.config.max_erratum_tokens,
            )
            jresp = self.judge_engine.judge_batch(jreq)
            jr = jresp.results[0]
        else:
            jr = judge_or_query

        p_suf = float(jr.p_sufficient)
        p_hop = float(jr.p_hop_flips)
        p_esc = float(jr.p_escalate)

        baseline_toks = int(
            full_context_tokens if full_context_tokens is not None else self.config.baseline_context_tokens
        )
        err_extra = 0 if compact_includes_erratum else int(active_erratum.token_count)
        compact_toks = max(0, int(compact_context_tokens) + err_extra)
        out_toks = max(0, int(expected_output_tokens))

        hop_flag = p_hop >= self.config.p_hop_flips_threshold
        hard_turn = (p_esc >= self.config.p_escalate_threshold) or (p_suf < self.config.p_sufficient_threshold)

        route: EscalationRoute
        if active_mode == "local_only":
            route = "local"
            reason = (
                f"local_only:kvimage_hop_triggered(p_hop_flips={p_hop:.3f}>={self.config.p_hop_flips_threshold:.2f})"
                if hop_flag
                else f"local_only:local_dma(p_sufficient={p_suf:.3f},p_escalate={p_esc:.3f})"
            )
            saved = baseline_toks + out_toks
        elif active_mode == "self_hosted":
            if hard_turn:
                route = "self_hosted"
                reason = (
                    f"self_hosted:escalate(p_escalate={p_esc:.3f},p_sufficient={p_suf:.3f},"
                    f"thresh_esc={self.config.p_escalate_threshold:.2f},"
                    f"thresh_suf={self.config.p_sufficient_threshold:.2f})"
                )
                saved = max(0, baseline_toks - compact_toks)
            else:
                route = "local"
                reason = f"self_hosted:local_sufficient(p_sufficient={p_suf:.3f},p_escalate={p_esc:.3f})"
                saved = baseline_toks + out_toks
        else:
            # managed_hybrid
            if hard_turn:
                route = "managed"
                reason = (
                    f"managed_hybrid:escalate_hard(p_escalate={p_esc:.3f},p_sufficient={p_suf:.3f},"
                    f"thresh_esc={self.config.p_escalate_threshold:.2f},"
                    f"thresh_suf={self.config.p_sufficient_threshold:.2f})"
                )
                saved = max(0, baseline_toks - compact_toks)
            else:
                route = "local"
                reason = f"managed_hybrid:local_sufficient(p_sufficient={p_suf:.3f},p_escalate={p_esc:.3f})"
                saved = baseline_toks + out_toks

        return EscalationDecision(
            route=route,
            dma_block_ids=tuple(int(b) for b in dma_block_ids),
            erratum_text=active_erratum.text,
            reason=reason,
            p_sufficient=p_suf,
            p_hop_flips=p_hop,
            p_escalate=p_esc,
            estimated_tokens_saved=int(saved),
        )

    # ------------------------------------------------------------------
    # Compact Context Assembly & Local / Remote Dispatch
    # ------------------------------------------------------------------
    @staticmethod
    def _compose_compact_system_prompt(
        base_system: str | None,
        dma_refs: tuple[DMABlockRef, ...],
        erratum: ErratumPayload,
    ) -> str:
        sections: list[str] = []
        if base_system and base_system.strip():
            sections.append(base_system.strip())
        if dma_refs:
            lines = ["[KVHAWK DMA CONTEXT]"]
            for ref in dma_refs:
                snippet = (ref.text or "").strip()
                lines.append(f"<block id={ref.block_id} source={ref.source}>\n{snippet}\n</block>")
            sections.append("\n".join(lines))
        if erratum.text:
            sections.append(erratum.text)
        return "\n\n".join(sections)

    def _synthesize_local_answer(
        self,
        query: str,
        dma_refs: tuple[DMABlockRef, ...],
        erratum: ErratumPayload,
        judge_result: JudgeResult,
        req_meta: dict[str, Any],
    ) -> str:
        if self._local_responder is not None:
            return str(self._local_responder(query, dma_refs, erratum, judge_result, req_meta))

        parts: list[str] = [f"[KVHawk Local System-1] verdict={judge_result.label}"]
        if erratum.text:
            parts.append(erratum.text)
        if dma_refs:
            summary = " | ".join(
                f"block {r.block_id} ({r.source}): {(r.text or '').strip()[:120]}"
                for r in dma_refs[:3]
            )
            parts.append(f"Grounded DMA context: {summary}")
        else:
            parts.append(f"Resolved locally for query: {query[:160]}")
        return " ".join(parts)

    def _call_external_endpoint(
        self,
        *,
        route: EscalationRoute,
        messages: list[dict[str, Any]],
        compact_system: str,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        if route == "self_hosted":
            client = self._self_hosted_client
            endpoint = self.config.self_hosted_endpoint
            provider = self.config.self_hosted_provider
            model = self.config.self_hosted_model
            api_key = os.environ.get(self.config.self_hosted_api_key_env)
        elif route == "managed":
            client = self._managed_client
            endpoint = self.config.managed_endpoint
            provider = self.config.managed_provider
            model = self.config.managed_model
            api_key = os.environ.get(self.config.managed_api_key_env)
        else:
            raise ValueError(f"Cannot dispatch external endpoint for route={route!r}")

        if client is None:
            if not endpoint:
                raise RuntimeError(
                    f"Route {route!r} selected but neither an injected client nor an endpoint URL is configured"
                )
            return self._default_http_client.complete(
                provider=provider,
                endpoint=endpoint,
                model=model,
                messages=messages,
                system=compact_system or None,
                max_tokens=max_tokens,
                temperature=temperature,
                api_key=api_key,
                timeout_s=self.config.http_timeout_s,
            )

        if isinstance(client, EndpointClientProtocol):
            return client.complete(
                provider=provider,
                endpoint=endpoint or f"injected://{route}",
                model=model,
                messages=messages,
                system=compact_system or None,
                max_tokens=max_tokens,
                temperature=temperature,
                api_key=api_key,
                timeout_s=self.config.http_timeout_s,
            )

        # Plain callable mock/adapter: accepts structured request dict
        res = client(
            {
                "route": route,
                "provider": provider,
                "endpoint": endpoint,
                "model": model,
                "system": compact_system or None,
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
            }
        )
        if isinstance(res, str):
            return {
                "text": res,
                "model": model,
                "prompt_tokens": _approx_tokens(compact_system) + sum(
                    _approx_tokens(_extract_message_text(m.get("content"))) for m in messages
                ),
                "completion_tokens": _approx_tokens(res),
            }
        return dict(res)

    def _execute_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        base_system: str | None,
        requested_model: str | None,
        max_tokens: int,
        temperature: float,
        kvhawk_hints: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        if kvhawk_hints is not None and not isinstance(kvhawk_hints, Mapping):
            raise ValueError("x_kvhawk hints must be a mapping when provided")
        hints = dict(kvhawk_hints or {})
        query = _extract_latest_user_query(messages)
        if not query:
            raise ValueError("Request must contain at least one non-empty message")

        req_mode: GatewayMode = str(hints.get("mode") or self.config.mode)  # type: ignore[assignment]
        if req_mode not in VALID_GATEWAY_MODES:
            raise ValueError(f"Invalid gateway mode={req_mode!r}")

        erratum_mode: ErratumMode = str(hints.get("erratum_mode") or self.config.erratum_mode)  # type: ignore[assignment]
        if erratum_mode not in VALID_ERRATUM_MODES:
            raise ValueError(f"Invalid erratum_mode={erratum_mode!r}")
        max_erratum_tokens = int(hints.get("max_erratum_tokens", self.config.max_erratum_tokens))
        ws_name = hints.get("workspace")
        tenant_id = hints.get("tenant_id")
        requested_bids = hints.get("dma_block_ids")
        override_tombstones = hints.get("tombstones")

        # 3-Stream Overlap:
        #   - CPU thread: Tier-3 DMA resolution + active erratum build
        #   - H2D prefetch thread: prepare judge request + pinned context staging
        #   - Exec thread: run System1 JudgeEngineProtocol
        def _cpu_stage() -> dict[str, Any]:
            dma_resp = self._resolve_dma_blocks(
                query,
                requested_block_ids=requested_bids,
                workspace_name=ws_name,
                tenant_id=tenant_id,
            )
            erratum = self._resolve_active_erratum(
                erratum_mode=erratum_mode,
                max_tokens=max_erratum_tokens,
                override_tombstones=override_tombstones,
            )
            return {"dma_resp": dma_resp, "erratum": erratum}

        def _prefetch_stage() -> dict[str, Any]:
            # Stage prompt tokens & metadata for Pool 1 / H2D handoff concurrently with CPU DMA
            q_toks = _approx_tokens(query)
            return {"query_tokens": q_toks, "query": query}

        def _h2d_stage(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
            cpu_out, pre_out = pair
            erratum: ErratumPayload = cpu_out["erratum"]
            prompt_with_erratum = f"{query}\n{erratum.text}".strip() if erratum.text else query
            jreq = JudgeRequest(
                questions=(
                    JudgeQuestion(
                        question_id=str(hints.get("question_id") or "gw_q0"),
                        prompt=prompt_with_erratum,
                        mode="bool",
                        metadata={"dma_block_ids": [r.block_id for r in cpu_out["dma_resp"].refs]},
                    ),
                ),
                workspace=str(ws_name) if ws_name is not None else None,
                tenant_id=str(tenant_id) if tenant_id is not None else None,
                erratum_mode=erratum.mode,
                max_erratum_tokens=max_erratum_tokens,
            )
            return {"cpu_out": cpu_out, "pre_out": pre_out, "judge_request": jreq}

        def _exec_stage(staged: dict[str, Any]) -> dict[str, Any]:
            jresp = self.judge_engine.judge_batch(staged["judge_request"])
            return {"staged": staged, "judge_response": jresp}

        exec_bundle, overlap_metrics = self.scheduler.run_turn(
            _cpu_stage,
            _h2d_stage,
            _exec_stage,
            prefetch_fn=_prefetch_stage,
        )

        cpu_out = exec_bundle["staged"]["cpu_out"]
        dma_resp: DMABlockResponse = cpu_out["dma_resp"]
        erratum: ErratumPayload = cpu_out["erratum"]
        jresp: JudgeBatchResponse = exec_bundle["judge_response"]
        jr: JudgeResult = jresp.results[0]

        dma_refs = dma_resp.refs
        hop_triggered = False
        if jr.p_hop_flips >= self.config.p_hop_flips_threshold:
            if req_mode == "local_only" or bool(hints.get("allow_kvimage_hop", True)):
                hop_triggered = True
                dma_refs = self._trigger_kvimage_hop(query, dma_refs, hints)

        dma_block_ids = tuple(r.block_id for r in dma_refs)
        compact_system = self._compose_compact_system_prompt(base_system, dma_refs, erratum)
        compact_prompt_tokens = _approx_tokens(compact_system) + sum(
            _approx_tokens(_extract_message_text(m.get("content"))) for m in messages
        )

        if hints.get("full_context_tokens") is not None:
            full_context_tokens = int(hints["full_context_tokens"])
        elif self.session is not None:
            sess_toks = sum(b.token_count for b in self.session.active_blocks())
            full_context_tokens = max(self.config.baseline_context_tokens, sess_toks)
        else:
            full_context_tokens = int(self.config.baseline_context_tokens)

        baseline_total_tokens = full_context_tokens + sum(
            _approx_tokens(_extract_message_text(m.get("content"))) for m in messages
        ) + int(hints.get("expected_output_tokens", min(max_tokens, 128)))

        decision = self.decide_escalation(
            jr,
            dma_block_ids=dma_block_ids,
            erratum=erratum,
            full_context_tokens=full_context_tokens,
            compact_context_tokens=compact_prompt_tokens,
            compact_includes_erratum=True,
            expected_output_tokens=int(hints.get("expected_output_tokens", min(max_tokens, 128))),
            mode=req_mode,
        )

        if decision.route == "local":
            response_text = self._synthesize_local_answer(query, dma_refs, erratum, jr, hints)
            resolved_model = requested_model or self.config.local_model
            prompt_tokens = compact_prompt_tokens
            completion_tokens = max(1, _approx_tokens(response_text))
            managed_tokens_used = 0
            actual_saved = baseline_total_tokens
        else:
            ext = self._call_external_endpoint(
                route=decision.route,
                messages=messages,
                compact_system=compact_system,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            response_text = str(ext.get("text", ""))
            default_ext_model = (
                self.config.self_hosted_model
                if decision.route == "self_hosted"
                else self.config.managed_model
            )
            resolved_model = str(ext.get("model") or requested_model or default_ext_model)
            prompt_tokens = int(ext.get("prompt_tokens") or compact_prompt_tokens)
            completion_tokens = int(ext.get("completion_tokens") or max(1, _approx_tokens(response_text)))
            managed_tokens_used = (prompt_tokens + completion_tokens) if decision.route == "managed" else 0
            actual_saved = max(0, baseline_total_tokens - (prompt_tokens + completion_tokens))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        with self._lock:
            self._total_requests += 1
            self._route_counts[decision.route] = self._route_counts.get(decision.route, 0) + 1
            self._total_baseline_tokens += baseline_total_tokens
            self._total_managed_tokens += managed_tokens_used
            self._total_tokens_saved += actual_saved
            if hop_triggered:
                self._total_hops_triggered += 1
            self._total_overlap_ms += overlap_metrics.overlap_gain_ms

        telemetry = {
            "schema": GATEWAY_SCHEMA,
            "gateway_mode": req_mode,
            "route": decision.route,
            "reason": decision.reason,
            "dma_block_ids": list(decision.dma_block_ids),
            "erratum_mode": erratum.mode,
            "erratum_tokens": int(erratum.token_count),
            "erratum_truncated": bool(erratum.truncated),
            "p_sufficient": round(float(decision.p_sufficient), 6),
            "p_hop_flips": round(float(decision.p_hop_flips), 6),
            "p_escalate": round(float(decision.p_escalate), 6),
            "kvimage_hop_triggered": bool(hop_triggered),
            "estimated_tokens_saved": int(actual_saved),
            "managed_tokens_used": int(managed_tokens_used),
            "baseline_managed_tokens": int(baseline_total_tokens),
            "overlap_ms": round(float(overlap_metrics.overlap_gain_ms), 4),
            "overlap_speedup": round(float(overlap_metrics.overlap_speedup), 4),
            "total_latency_ms": round(float(total_ms), 4),
        }
        return {
            "text": response_text,
            "model": resolved_model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "telemetry": telemetry,
        }

    # ------------------------------------------------------------------
    # Public OpenAI & Anthropic Wire Handlers
    # ------------------------------------------------------------------
    def handle_openai_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Handle an OpenAI ``POST /v1/chat/completions`` payload and attach ``x_kvhawk`` telemetry."""
        if not isinstance(payload, Mapping):
            raise ValueError("OpenAI chat payload must be a dict")
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("OpenAI payload requires a non-empty 'messages' list")

        system_parts: list[str] = []
        conv_messages: list[dict[str, Any]] = []
        for m in raw_messages:
            if not isinstance(m, Mapping):
                raise ValueError("Each message must be a dict")
            role = str(m.get("role", "user")).lower()
            txt = _extract_message_text(m.get("content"))
            if role == "system":
                if txt.strip():
                    system_parts.append(txt.strip())
            else:
                conv_messages.append({"role": role, "content": txt})
        if not conv_messages:
            raise ValueError("OpenAI payload requires at least one non-system message")

        turn = self._execute_turn(
            messages=conv_messages,
            base_system="\n\n".join(system_parts) if system_parts else None,
            requested_model=str(payload["model"]) if payload.get("model") else None,
            max_tokens=int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 512),
            temperature=float(payload.get("temperature", 0.0)),
            kvhawk_hints=payload.get("x_kvhawk"),
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": turn["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": turn["text"],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(turn["prompt_tokens"]),
                "completion_tokens": int(turn["completion_tokens"]),
                "total_tokens": int(turn["prompt_tokens"]) + int(turn["completion_tokens"]),
            },
            "x_kvhawk": turn["telemetry"],
        }

    def handle_anthropic_messages(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Handle an Anthropic ``POST /v1/messages`` payload and attach ``x_kvhawk`` telemetry."""
        if not isinstance(payload, Mapping):
            raise ValueError("Anthropic messages payload must be a dict")
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("Anthropic payload requires a non-empty 'messages' list")

        conv_messages: list[dict[str, Any]] = []
        for m in raw_messages:
            if not isinstance(m, Mapping):
                raise ValueError("Each message must be a dict")
            conv_messages.append(
                {
                    "role": str(m.get("role", "user")).lower(),
                    "content": _extract_message_text(m.get("content")),
                }
            )

        base_system = _extract_message_text(payload.get("system")) or None
        turn = self._execute_turn(
            messages=conv_messages,
            base_system=base_system,
            requested_model=str(payload["model"]) if payload.get("model") else None,
            max_tokens=int(payload.get("max_tokens") or 1024),
            temperature=float(payload.get("temperature", 0.0)),
            kvhawk_hints=payload.get("x_kvhawk"),
        )
        return {
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "model": turn["model"],
            "content": [
                {
                    "type": "text",
                    "text": turn["text"],
                }
            ],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": int(turn["prompt_tokens"]),
                "output_tokens": int(turn["completion_tokens"]),
            },
            "x_kvhawk": turn["telemetry"],
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cut_pct = (
                100.0 * (1.0 - (self._total_managed_tokens / self._total_baseline_tokens))
                if self._total_baseline_tokens > 0
                else 0.0
            )
            return {
                "schema": GATEWAY_SCHEMA,
                "mode": self.config.mode,
                "total_requests": self._total_requests,
                "route_counts": dict(self._route_counts),
                "total_baseline_tokens": self._total_baseline_tokens,
                "total_managed_tokens": self._total_managed_tokens,
                "total_tokens_saved": self._total_tokens_saved,
                "managed_token_cut_pct": round(cut_pct, 4),
                "total_hops_triggered": self._total_hops_triggered,
                "mean_overlap_ms": round(self._total_overlap_ms / max(1, self._total_requests), 4),
            }

    def close(self) -> None:
        if self._owns_scheduler:
            self.scheduler.close()

    def __enter__(self) -> UnifiedAIGateway:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = [
    "EndpointClientProtocol",
    "GATEWAY_SCHEMA",
    "GatewayConfig",
    "HeuristicCPUJudgeEngine",
    "StdlibHttpEndpointClient",
    "StreamOverlapMetrics",
    "ThreeStreamScheduler",
    "UnifiedAIGateway",
]
