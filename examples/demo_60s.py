#!/usr/bin/env python3
"""Thin wrapper: `python examples/demo_60s.py [args]` == `kvhawk demo [args]` (Tier A CPU by default)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kvhawk.demo import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
