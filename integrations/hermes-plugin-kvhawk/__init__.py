"""Hermes Agent plugin for KVHawk. Works standalone if the hermes host API is absent."""
from __future__ import annotations

import json
from typing import Any


def _ws(repo: str = "."):
    import kvhawk
    return kvhawk.open(repo)


def _j(x: Any) -> str:
    return json.dumps(x, default=str)


def kvhawk_brief(task: str, repo: str = ".") -> str:
    return _j(_ws(repo).brief(task))


def kvhawk_search(query: str, repo: str = ".") -> str:
    return _j(_ws(repo).search(query))


def kvhawk_impact(repo: str = ".") -> str:
    return _j(_ws(repo).impact())


def kvhawk_handoff(note: str = "", repo: str = ".") -> str:
    return _j(_ws(repo).handoff(note))


def kvhawk_pickup(handoff_id: str | None = None, repo: str = ".") -> str:
    return _j(_ws(repo).pickup(handoff_id))


TOOLS = {f.__name__: f for f in (kvhawk_brief, kvhawk_search, kvhawk_impact, kvhawk_handoff, kvhawk_pickup)}


def register(ctx: Any = None) -> dict[str, Any]:
    """Hermes entrypoint; registers tools when the host ctx supports it."""
    reg = getattr(ctx, "register_tool", None)
    if callable(reg):
        for n, f in TOOLS.items():
            reg(n, f)
    return TOOLS
