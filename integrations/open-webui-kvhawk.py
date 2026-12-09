"""
title: KVHawk
author: barrhawk
version: 2.7.0
requirements: kvhawk
"""
from __future__ import annotations

import json
from typing import Any

try:
    from pydantic import BaseModel
except ImportError:  # stdlib fallback
    class BaseModel:  # type: ignore
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)


class Tools:
    class Valves(BaseModel):
        repo_path: str = "."
        mode: str = "hybrid_cpu"

    def __init__(self) -> None:
        self.valves = self.Valves()

    def _ws(self):
        import kvhawk
        return kvhawk.open(self.valves.repo_path, mode=self.valves.mode)

    @staticmethod
    def _j(x: Any) -> str:
        return json.dumps(x, default=str)

    def kvhawk_brief(self, task: str) -> str:
        """Brief the repo for a task."""
        return self._j(self._ws().brief(task))

    def kvhawk_search(self, query: str) -> str:
        """Search the repo."""
        return self._j(self._ws().search(query))

    def kvhawk_impact(self) -> str:
        """Impact of current changes."""
        return self._j(self._ws().impact())

    def kvhawk_recall(self, query: str = "") -> str:
        """Recall remembered facts."""
        return self._j(self._ws().recall(query))
