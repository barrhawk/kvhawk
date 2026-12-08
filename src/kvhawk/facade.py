"""Human 3-line Python facade: ``ws = kvhawk.open("."); ws.brief("fix login")``.

Lazy: the engine/MCP handler are only built on first use; nothing here imports PyTorch.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_ASSUMED_AGENT = "kvhawk-cli"


class DailyWorkspace:
    """Daily-driver wrapper over the engine workspace + the MCP tool handlers (same logic agents call)."""

    def __init__(self, path: str | Path = ".", *, mode: str = "hybrid_cpu", profile: str = "daily", **engine_kw: Any):
        self.path = Path(path).expanduser().resolve()
        self.mode = mode
        self.profile = profile
        self._engine_kw = engine_kw
        self._engine: Any = None
        self._server: Any = None

    # -- lazy plumbing -------------------------------------------------
    @property
    def engine(self) -> Any:
        if self._engine is None:
            from .workspace import KVHawkWorkspace as _Engine

            kw = {"persist": True, "watch": False, "git_layers": False}
            kw.update(self._engine_kw)
            self._engine = _Engine(repo_path=str(self.path), mode=self.mode, **kw)
        return self._engine

    @property
    def server(self) -> Any:
        if self._server is None:
            from .mcp_server import MCPServer

            self._server = MCPServer(self.engine, profile=self.profile)
        return self._server

    def call(self, tool: str, **args: Any) -> Any:
        """Invoke any MCP tool by name in-process (identical semantics to the stdio server)."""
        args = {k: v for k, v in args.items() if v is not None}
        out = self.server._call_tool(tool, args)
        return self.server._attach_savings(tool, out)

    # -- API -----------------------------------------------------------
    def search(self, query: str, **kw: Any) -> Any:
        return self.call("kvhawk_search", query=query, **kw)

    def brief(self, query: str, **kw: Any) -> Any:
        if "max_tokens" in kw and kw["max_tokens"] is not None:
            kw["max_tokens"] = int(kw["max_tokens"])
        return self.call("kvhawk_brief", task=query, **kw)

    def graph(self, symbol: str, **kw: Any) -> Any:
        return self.call("kvhawk_graph", symbol=symbol, **kw)

    def impact(self, **kw: Any) -> Any:
        return self.call("kvhawk_impact", **kw)

    def select_tests(self, **kw: Any) -> Any:
        return self.call("kvhawk_select_tests", **kw)

    def remember(self, fact: str, **kw: Any) -> Any:
        return self.call("kvhawk_remember", fact=fact, **kw)

    def recall(self, query: str = "", **kw: Any) -> Any:
        return self.call("kvhawk_recall", query=query, **kw)

    def handoff(self, note: str = "", **kw: Any) -> Any:
        kw.setdefault("from_agent", _ASSUMED_AGENT)
        kw.setdefault("to_agent", "next-agent")
        kw.setdefault("task", note or "continue")
        return self.call("kvhawk_handoff", note=note, **kw)

    def pickup(self, handoff_id: str | None = None, **kw: Any) -> Any:
        agent = kw.pop("agent_id", None) or handoff_id or "next-agent"
        return self.call("kvhawk_pickup", agent_id=agent, **kw)

    def status(self) -> dict[str, Any]:
        out = self.call("kvhawk_status")
        if isinstance(out, dict):
            out = dict(out)
            out["session_savings"] = self.server._session_savings()
        return json.loads(json.dumps(out, default=str))

    def install_skills(self, *, dry_run: bool = False, **kw: Any) -> dict[str, Any]:
        from .agent_kits import install_agent_kits

        return install_agent_kits(self.path, dry_run=dry_run, **kw)

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            finally:
                self._engine = None
                self._server = None

    def __enter__(self) -> "DailyWorkspace":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def open_workspace(path: str | Path = ".", *, mode: str = "hybrid_cpu", profile: str = "daily", **kw: Any) -> DailyWorkspace:
    return DailyWorkspace(path, mode=mode, profile=profile, **kw)
