"""Pytest path configuration so frozen core and benchmark modules resolve cleanly."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("src", "src/kvhawk", "benchmarks"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
