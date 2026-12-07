"""KVHawk v2.6.0 Live Reactive AI Runtime (`Whisker-Live`).

Lazy-loaded to preserve strict `ZERO_TORCH_OK` invariant on `kvhawk` and `kvhawk.light`.
"""
from __future__ import annotations

__all__ = ["WhiskerLiveEngine", "WhiskerLiveConfig"]


def __getattr__(name: str):
    if name in ("WhiskerLiveEngine", "WhiskerLiveConfig"):
        from kvhawk.live import whisker_daemon as _wd

        return getattr(_wd, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
