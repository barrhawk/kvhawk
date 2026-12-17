"""Human 3-line Python facade: ``ws = kvhawk.open("."); ws.brief("fix login")``.

Lazy: the engine/MCP handler are only built on first use; nothing here imports PyTorch.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

_ASSUMED_AGENT = "kvhawk-cli"
_LOGGED_TOOLS: dict[str, str] = {
    "kvhawk_brief": "brief",
    "kvhawk_handoff": "handoff",
    "kvhawk_pickup": "pickup",
    "kvhawk_remember": "remember",
    "kvhawk_recall": "recall",
    "kvhawk_select_tests": "test",
    "kvhawk_impact": "impact",
    "kvhawk_search": "search",
    "kvhawk_graph": "graph",
    "kvhawk_read": "read",
    "kvhawk_read_many": "read_many",
}


def _collect_exts(items: Any, exts: set[str]) -> None:
    if not isinstance(items, list):
        return
    for item in items:
        fp = None
        if isinstance(item, str):
            fp = item
        elif isinstance(item, dict):
            fp = item.get("file") or item.get("rel_path") or item.get("test_file")
        if fp:
            suf = Path(str(fp)).suffix.lower()
            if suf:
                exts.add(suf)


def _extract_dogfood_metrics(tool: str, out: Any) -> tuple[int, int, int, list[str]]:
    if not isinstance(out, dict):
        return 0, 0, 0, []
    sv = out.get("_kvhawk_savings")
    sv_d = sv if isinstance(sv, dict) else {}
    exts: set[str] = set()
    brief_toks = 0
    full_toks = 0
    hits = 0

    if tool == "kvhawk_brief":
        brief_toks = int(out.get("tokens_brief") or sv_d.get("returned_tokens_est") or 0)
        full_toks = int(out.get("tokens_full_files") or sv_d.get("baseline_tokens_est") or 0)
        cits = out.get("citations") or []
        hits = len(cits) or len(out.get("snippets") or [])
        _collect_exts(cits, exts)
    elif tool == "kvhawk_search":
        brief_toks = int(sv_d.get("returned_tokens_est") or 0)
        full_toks = int(sv_d.get("baseline_tokens_est") or 0)
        hs = out.get("hits") or []
        hits = len(hs)
        _collect_exts(hs, exts)
    elif tool == "kvhawk_read":
        brief_toks = int(sv_d.get("returned_tokens_est") or 0)
        full_toks = int(sv_d.get("baseline_tokens_est") or 0)
        hits = 1 if out.get("rel_path") else 0
        _collect_exts([out], exts)
    elif tool == "kvhawk_read_many":
        brief_toks = int(sv_d.get("returned_tokens_est") or 0)
        full_toks = int(sv_d.get("baseline_tokens_est") or 0)
        sps = out.get("spans") or []
        hits = len(sps)
        _collect_exts(sps, exts)
    elif tool == "kvhawk_recall":
        ms = out.get("matches") or []
        hits = int(out.get("n_matches") or len(ms))
    elif tool == "kvhawk_pickup":
        pk = out.get("packets") or []
        hits = int(out.get("count") or len(pk))
    elif tool == "kvhawk_select_tests":
        tests = out.get("selected_tests") or []
        hits = len(tests)
        _collect_exts(tests, exts)
    elif tool == "kvhawk_impact":
        imp = out.get("impacted_files") or out.get("changed_files") or out.get("affected") or []
        hits = len(imp)
        _collect_exts(imp, exts)
    elif tool == "kvhawk_graph":
        nodes = out.get("nodes") or out.get("seeds") or out.get("edges") or []
        hits = len(nodes)
        _collect_exts(nodes, exts)
    elif tool in ("kvhawk_remember", "kvhawk_handoff"):
        hits = 1 if out.get("ok", True) else 0

    return brief_toks, full_toks, hits, sorted(exts)


class DailyWorkspace:
    """Daily-driver wrapper over the engine workspace + the MCP tool handlers (same logic agents call)."""

    def __init__(
        self,
        path: str | Path = ".",
        *,
        mode: str = "hybrid_cpu",
        profile: str = "daily",
        log_dogfood: bool = True,
        **engine_kw: Any,
    ):
        self.path = Path(path).expanduser().resolve()
        self.mode = mode
        self.profile = profile
        self.log_dogfood = bool(log_dogfood)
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

            self._server = MCPServer(self.engine, profile=self.profile, log_dogfood=False)
        return self._server

    def call(self, tool: str, **args: Any) -> Any:
        """Invoke any MCP tool by name in-process (identical semantics to the stdio server)."""
        args = {k: v for k, v in args.items() if v is not None}
        log_cmd = _LOGGED_TOOLS.get(tool) if self.log_dogfood else None
        t0 = time.perf_counter() if log_cmd else 0.0
        try:
            out = self.server._call_tool(tool, args)
            res = self.server._attach_savings(tool, out)
        except Exception as exc:
            if log_cmd:
                from .dogfood import log_dogfood_event

                log_dogfood_event(
                    log_cmd,
                    self.path,
                    self.mode,
                    (time.perf_counter() - t0) * 1000.0,
                    err=exc,
                )
            raise
        if log_cmd:
            from .dogfood import log_dogfood_event

            b_toks, f_toks, hits, exts = _extract_dogfood_metrics(tool, res)
            log_dogfood_event(
                log_cmd,
                self.path,
                self.mode,
                (time.perf_counter() - t0) * 1000.0,
                brief_toks=b_toks,
                full_toks=f_toks,
                hits=hits,
                exts=exts,
                source="facade",
            )
        return res

    # -- API -----------------------------------------------------------
    def search(self, query: str, **kw: Any) -> Any:
        return self.call("kvhawk_search", query=query, **kw)

    def read(self, rel_path: str, **kw: Any) -> Any:
        return self.call("kvhawk_read", rel_path=rel_path, **kw)

    def read_many(self, spans: list[dict[str, Any]] | None = None, **kw: Any) -> Any:
        return self.call("kvhawk_read_many", spans=spans, **kw)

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

    def scope(self, **kw: Any) -> dict[str, Any]:
        from .scope_viz import run_scope

        return run_scope(self.path, **kw)

    def bench(self, **kw: Any) -> dict[str, Any]:
        from .bench_cli import run_repo_bench

        kw.setdefault("mode", self.mode if self.mode in ("lexical", "hybrid_cpu") else "lexical")
        return run_repo_bench(self.path, **kw)

    def check(self, **kw: Any) -> dict[str, Any]:
        from .precommit_check import run_precommit_check

        return run_precommit_check(self.path, **kw)

    def relay(self, task: str = "", **kw: Any) -> dict[str, Any]:
        from .precommit_check import run_quota_relay

        return run_quota_relay(self.path, task=task, **kw)

    def status(self) -> dict[str, Any]:
        out = self.call("kvhawk_status")
        if isinstance(out, dict):
            out = dict(out)
            out["session_savings"] = self.server._session_savings()
        return json.loads(json.dumps(out, default=str))

    def install_skills(self, *, dry_run: bool = False, **kw: Any) -> dict[str, Any]:
        from .agent_kits import install_agent_kits

        return install_agent_kits(self.path, dry_run=dry_run, **kw)

    def calibrate(self, *, mode: str | None = None, max_queries: int = 3) -> dict[str, Any]:
        from .dogfood import calibrate_repo

        return calibrate_repo(self.path, mode=mode or self.mode, max_queries=max_queries)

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
