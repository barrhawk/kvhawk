"""Non-blocking thread-safe ring-buffer producer hook (`KVFrameRingEmitter`) for runtime drop-in."""

from __future__ import annotations

import collections
import threading
import time
from typing import Callable, Deque, Dict, Optional

from .protocol import KVFrame, KVStreamServer


class KVFrameRingEmitter:
    """Thread-safe, non-blocking ring-buffer emitter (<50 us emit, drops oldest if full).

    Drop-in usage inside `kv_isa_runtime.py`, `vllm_connector.py`, or `Whisker-Live`:
        emitter = KVFrameRingEmitter(server=kv_stream_server)
        emitter.start()
        emitter.emit(frame)  # never blocks inference
    """

    def __init__(
        self,
        maxlen: int = 256,
        server: Optional[KVStreamServer] = None,
        on_publish: Optional[Callable[[KVFrame], None]] = None,
    ) -> None:
        self._maxlen = max(1, maxlen)
        self._ring: Deque[KVFrame] = collections.deque(maxlen=self._maxlen)
        self._latest: Optional[KVFrame] = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._server = server
        self._on_publish = on_publish
        self._thread: Optional[threading.Thread] = None

        self.emitted: int = 0
        self.dropped: int = 0
        self.published: int = 0
        self.last_emit_us: float = 0.0

    def emit(self, frame: KVFrame) -> None:
        """Enqueue a KVFrame without blocking. Drops oldest frame if ring is full."""
        t0 = time.perf_counter_ns()
        with self._lock:
            if len(self._ring) >= self._maxlen:
                self.dropped += 1
            self._ring.append(frame)
            self._latest = frame
            self.emitted += 1
        self._wake.set()
        self.last_emit_us = (time.perf_counter_ns() - t0) / 1000.0

    def latest(self) -> Optional[KVFrame]:
        with self._lock:
            return self._latest

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._drain_loop, daemon=True, name="kvhawk-ring-emitter")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _drain_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=0.1)
            self._wake.clear()
            while True:
                with self._lock:
                    if not self._ring:
                        break
                    frame = self._ring.popleft()
                try:
                    if self._server is not None:
                        self._server.publish(frame)
                    if self._on_publish is not None:
                        self._on_publish(frame)
                    self.published += 1
                except Exception:
                    pass

    def stats(self) -> Dict[str, float | int]:
        with self._lock:
            queued = len(self._ring)
        return {
            "emitted": self.emitted,
            "dropped": self.dropped,
            "published": self.published,
            "queued": queued,
            "last_emit_us": round(self.last_emit_us, 2),
        }
