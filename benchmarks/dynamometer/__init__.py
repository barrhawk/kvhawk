"""KVHawk Standalone Engine-Agnostic Dynamometer Evaluation Harness.

Zero dependency on `kvhawk` or `torch`. Any retrieval or end-to-end context
engine can implement `RetrievalEngine` / `EndToEndQAEngine` and be scored
deterministically against SHA-256-frozen manifests.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "DEFAULT_SUITES_DIR",
    "EndToEndQAEngine",
    "RetrievalEngine",
    "RetrievalResponse",
    "content_stems_4char",
    "evaluate_gate_a",
    "evaluate_gate_b",
    "evaluate_gate_c_class_b",
    "evaluate_gate_d",
    "format_latency_stats",
    "get_process_rss_gib",
    "load_verified_suite",
    "normalize_answer",
    "verify_frozen_manifests",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = import_module(".harness", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
