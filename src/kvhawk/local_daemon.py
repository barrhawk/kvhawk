"""Local Unix Domain Socket (AF_UNIX) IPC server, client, and daemon lifecycle manager for KVHawk."""
from __future__ import annotations

import collections
import contextlib
import gzip
import hashlib
import http.client
import json
import os
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .server import (
    DEFAULT_MAX_BODY_BYTES,
    DEFAULT_REQUEST_TIMEOUT_S,
    DaemonMetrics,
    _build_handler_class,
)
from .workspace import KVHawkWorkspace

try:
    DEFAULT_SOCKET_PATH: Path = Path.home() / ".kvhawk" / "kvhawkd.sock"
    DEFAULT_WORKSPACES_ROOT: Path = Path.home() / ".kvhawk" / "workspaces"
except RuntimeError:
    _fallback_home = Path(os.environ.get("KVHAWK_HOME") or (Path(tempfile.gettempdir()) / ".kvhawk"))
    DEFAULT_SOCKET_PATH = _fallback_home / "kvhawkd.sock"
    DEFAULT_WORKSPACES_ROOT = _fallback_home / "workspaces"


def workspace_repo_hash(repo_path: str | Path) -> str:
    resolved = str(Path(repo_path).expanduser().resolve())
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


class _WorkspaceEntry:
    __slots__ = ("ws", "repo_path", "last_used", "refcount", "evicted", "closed")

    def __init__(self, ws: KVHawkWorkspace, repo_path: str, last_used: float):
        self.ws = ws
        self.repo_path = repo_path
        self.last_used = last_used
        self.refcount = 0
        self.evicted = False
        self.closed = False


class WorkspaceMultiplexer:
    """Thread-safe, refcounted LRU-capped multi-workspace router mapping `repo_path` -> `~/.kvhawk/workspaces/<repo_hash>/`."""

    def __init__(
        self,
        default_workspace: KVHawkWorkspace | None = None,
        cache_root: str | Path = DEFAULT_WORKSPACES_ROOT,
        max_workspaces: int = 8,
        ws_kwargs: dict[str, Any] | None = None,
    ):
        self._lock = threading.RLock()
        self.default_workspace = default_workspace
        self.cache_root = Path(cache_root).expanduser()
        self.max_workspaces = max(1, int(max_workspaces))
        self._ws_kwargs: dict[str, Any] = dict(ws_kwargs or {})
        self._lru: collections.OrderedDict[str, _WorkspaceEntry] = collections.OrderedDict()
        self._evicted_pending: list[_WorkspaceEntry] = []
        if default_workspace is not None and default_workspace.repo_path is not None:
            rhash = workspace_repo_hash(default_workspace.repo_path)
            self._lru[rhash] = _WorkspaceEntry(
                default_workspace, str(default_workspace.repo_path.resolve()), time.monotonic()
            )

    @staticmethod
    def _close_entry_safely(entry: _WorkspaceEntry) -> None:
        if entry.closed:
            return
        entry.closed = True
        try:
            entry.ws.close()
        except Exception:
            pass

    def _acquire_entry(self, repo_path: str | Path | None = None, *, hold_ref: bool = False) -> tuple[_WorkspaceEntry | None, KVHawkWorkspace, list[_WorkspaceEntry]]:
        to_close: list[_WorkspaceEntry] = []
        with self._lock:
            if not repo_path:
                if self.default_workspace is not None:
                    if self.default_workspace.repo_path is not None:
                        dh = workspace_repo_hash(self.default_workspace.repo_path)
                        d_ent = self._lru.get(dh)
                        if d_ent is not None:
                            self._lru.move_to_end(dh)
                            d_ent.last_used = time.monotonic()
                            if hold_ref:
                                d_ent.refcount += 1
                            return d_ent, d_ent.ws, to_close
                    return None, self.default_workspace, to_close
                if self._lru:
                    last_k = next(reversed(self._lru))
                    ent = self._lru[last_k]
                    self._lru.move_to_end(last_k)
                    ent.last_used = time.monotonic()
                    if hold_ref:
                        ent.refcount += 1
                    return ent, ent.ws, to_close
                ws = KVHawkWorkspace(repo_path=None, **self._ws_kwargs)
                self.default_workspace = ws
                return None, ws, to_close

            root = Path(str(repo_path)).expanduser().resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"Workspace root directory does not exist: {root}")
            rhash = workspace_repo_hash(root)
            hit = self._lru.get(rhash)
            if hit is not None:
                self._lru.move_to_end(rhash)
                hit.last_used = time.monotonic()
                if hold_ref:
                    hit.refcount += 1
                return hit, hit.ws, to_close

            # Evict LRU workspace if at capacity; prefer idle entries (refcount == 0) first
            while len(self._lru) >= self.max_workspaces:
                victim_k: str | None = None
                for cand_k, cand_ent in self._lru.items():
                    if cand_ent.refcount <= 0:
                        victim_k = cand_k
                        break
                if victim_k is None:
                    victim_k = next(iter(self._lru))
                evict_ent = self._lru.pop(victim_k)
                evict_ent.evicted = True
                if evict_ent.ws is self.default_workspace:
                    self.default_workspace = None
                if evict_ent.refcount <= 0:
                    to_close.append(evict_ent)
                else:
                    self._evicted_pending.append(evict_ent)

            cdir = self.cache_root / rhash
            cdir.mkdir(parents=True, exist_ok=True)
            kw = dict(self._ws_kwargs)
            kw["persist"] = True
            kw["cache_dir"] = str(cdir)
            ws = KVHawkWorkspace(repo_path=root, **kw)
            ent = _WorkspaceEntry(ws, str(root), time.monotonic())
            if hold_ref:
                ent.refcount += 1
            self._lru[rhash] = ent
            if self.default_workspace is None:
                self.default_workspace = ws
            return ent, ws, to_close

    @contextlib.contextmanager
    def borrow(self, repo_path: str | Path | None = None):
        """Borrow a workspace with an in-flight lease so concurrent LRU eviction never closes it mid-request."""
        ent, ws, to_close = self._acquire_entry(repo_path, hold_ref=True)
        for ev in to_close:
            self._close_entry_safely(ev)
        try:
            yield ws
        finally:
            if ent is not None:
                close_after: _WorkspaceEntry | None = None
                with self._lock:
                    ent.refcount = max(0, ent.refcount - 1)
                    if ent.evicted and ent.refcount == 0:
                        if ent in self._evicted_pending:
                            self._evicted_pending.remove(ent)
                        close_after = ent
                if close_after is not None:
                    self._close_entry_safely(close_after)

    def resolve(self, repo_path: str | Path | None = None) -> KVHawkWorkspace:
        _ent, ws, to_close = self._acquire_entry(repo_path, hold_ref=False)
        for ev in to_close:
            self._close_entry_safely(ev)
        return ws

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._lock:
            now = time.monotonic()
            out: list[dict[str, Any]] = []
            for rhash, ent in self._lru.items():
                out.append({
                    "repo_hash": rhash,
                    "repo_path": ent.repo_path,
                    "cache_dir": str(self.cache_root / rhash),
                    "n_blocks": len(ent.ws.blocks),
                    "in_flight": ent.refcount,
                    "idle_s": round(max(0.0, now - ent.last_used), 2),
                })
            return out

    def close_all(self) -> None:
        with self._lock:
            entries = list(self._lru.values()) + list(self._evicted_pending)
            self._lru.clear()
            self._evicted_pending.clear()
            d_ws = self.default_workspace
            self.default_workspace = None
        seen: set[int] = set()
        for ent in entries:
            if id(ent.ws) not in seen:
                seen.add(id(ent.ws))
                self._close_entry_safely(ent)
        if d_ws is not None and id(d_ws) not in seen:
            try:
                d_ws.close()
            except Exception:
                pass


class UnixDaemonHTTPError(RuntimeError):
    """Raised when a local UDS daemon HTTP request returns a 4xx/5xx status."""

    def __init__(self, status: int, reason: str, body: str, payload: Any = None):
        self.status = int(status)
        self.code = int(status)
        self.reason = str(reason)
        self.body = body
        self.payload = payload
        detail = payload.get("error") if isinstance(payload, dict) and "error" in payload else body
        super().__init__(f"HTTP {status} {reason}: {detail}")


def _require_af_unix() -> None:
    if not hasattr(socket, "AF_UNIX") or not hasattr(socketserver, "ThreadingUnixStreamServer"):
        raise RuntimeError("Unix domain sockets (AF_UNIX) are not supported on this platform.")


def _socket_is_live(socket_path: Path, timeout_s: float = 0.5) -> bool:
    """Return True if an active listener accepts a connection on `socket_path`."""
    _require_af_unix()
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(timeout_s)
    try:
        probe.connect(str(socket_path))
        return True
    except OSError:
        return False
    finally:
        try:
            probe.close()
        except OSError:
            pass


if hasattr(socketserver, "ThreadingUnixStreamServer"):

    class _KVHawkUnixHTTPServer(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
        allow_reuse_address = True
        server_name = "localhost"
        server_port = 0

        def __init__(self, socket_path: Path, handler_cls: type, metrics: DaemonMetrics):
            self.socket_path = Path(socket_path)
            self.metrics = metrics
            super().__init__(str(self.socket_path), handler_cls)
            try:
                os.chmod(self.socket_path, 0o600)
            except OSError:
                pass

        def server_close(self) -> None:
            try:
                super().server_close()
            finally:
                try:
                    if self.socket_path.exists() or self.socket_path.is_symlink():
                        st = os.lstat(self.socket_path)
                        if stat.S_ISSOCK(st.st_mode):
                            self.socket_path.unlink(missing_ok=True)
                except OSError:
                    pass

else:
    _KVHawkUnixHTTPServer = None  # type: ignore[assignment,misc]


def create_unix_server(
    workspace: KVHawkWorkspace,
    socket_path: str | Path = DEFAULT_SOCKET_PATH,
    api_token: str | None = None,
    read_token: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    json_logs: bool = False,
    metrics: DaemonMetrics | None = None,
    multiplexer: WorkspaceMultiplexer | None = None,
):
    """Create a multi-threaded HTTP-over-AF_UNIX server bound to `workspace` (or `multiplexer`)."""
    _require_af_unix()
    sock_p = Path(socket_path).expanduser()
    sock_p.parent.mkdir(parents=True, exist_ok=True)

    # Clean stale socket file safely without clobbering a live daemon.
    if sock_p.exists() or sock_p.is_symlink():
        if _socket_is_live(sock_p):
            raise OSError(f"Unix socket is already active and accepting connections: {sock_p}")
        sock_p.unlink(missing_ok=True)

    metrics_obj = metrics if metrics is not None else DaemonMetrics()
    handler_cls = _build_handler_class(
        workspace,
        api_token=api_token,
        read_token=read_token,
        max_body_bytes=max_body_bytes,
        request_timeout_s=request_timeout_s,
        json_logs=json_logs,
        metrics=metrics_obj,
        multiplexer=multiplexer,
    )
    return _KVHawkUnixHTTPServer(sock_p, handler_cls, metrics_obj)


class _UnixHTTPConnection(http.client.HTTPConnection):
    """`http.client.HTTPConnection` transport dialed directly over a local AF_UNIX socket."""

    def __init__(self, socket_path: str | Path, timeout: float = DEFAULT_REQUEST_TIMEOUT_S):
        super().__init__("localhost", timeout=timeout)
        self._socket_path = str(Path(socket_path).expanduser())

    def connect(self) -> None:
        _require_af_unix()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None:
            sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


class UnixSocketKVHawkClient:
    """Zero-dependency HTTP-over-UDS client for talking to a local `kvhawkd --unix-socket` daemon."""

    def __init__(
        self,
        socket_path: str | Path = DEFAULT_SOCKET_PATH,
        token: str | None = None,
        timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    ):
        self.socket_path = Path(socket_path).expanduser()
        self.token = token
        self.timeout_s = float(timeout_s)

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Any:
        method_u = str(method).upper()
        req_path = path if str(path).startswith("/") else f"/{path}"
        headers: dict[str, str] = {
            "Host": "localhost",
            "Connection": "close",
            "Accept-Encoding": "gzip",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if extra_headers:
            headers.update(extra_headers)

        body_bytes: bytes | None = None
        if payload is not None:
            body_bytes = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body_bytes))

        conn = _UnixHTTPConnection(self.socket_path, timeout=self.timeout_s)
        try:
            try:
                conn.request(method_u, req_path, body=body_bytes, headers=headers)
            except (BrokenPipeError, ConnectionResetError):
                # Server may have already sent an early 401/403/413 response before body write finished.
                pass
            resp = conn.getresponse()
            raw = resp.read()
            if (resp.getheader("Content-Encoding") or "").lower().strip() == "gzip" and raw:
                raw = gzip.decompress(raw)
            ctype = (resp.getheader("Content-Type") or "").lower()
            text = raw.decode("utf-8", errors="replace")
            parsed: Any = None
            if "application/json" in ctype:
                try:
                    parsed = json.loads(text) if text else {}
                except json.JSONDecodeError:
                    parsed = None
            if resp.status >= 400:
                raise UnixDaemonHTTPError(resp.status, resp.reason, text, payload=parsed)
            if parsed is not None:
                return parsed
            return text
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def health(self) -> dict[str, Any]:
        out = self.request("GET", "/health")
        if not isinstance(out, dict):
            raise RuntimeError(f"Unexpected non-JSON /health response: {out!r}")
        return out

    def metrics(self, fmt: str = "prometheus") -> str | dict[str, Any]:
        if str(fmt).lower() == "json":
            return self.request("GET", "/metrics?format=json")
        return self.request("GET", "/metrics")


def _resolve_daemon_command() -> list[str]:
    cand = Path(sys.executable).resolve().parent / "kvhawkd"
    if cand.is_file() and os.access(cand, os.X_OK):
        return [str(cand)]
    return [sys.executable, "-m", "kvhawk.server"]


def ensure_local_daemon(
    socket_path: str | Path = DEFAULT_SOCKET_PATH,
    *,
    repo_path: str | Path | None = None,
    mode: str = "hybrid_cpu",
    dense_model: str | None = None,
    dense_dim: int | None = None,
    api_token: str | None = None,
    read_token: str | None = None,
    persist: bool = True,
    watch: bool = False,
    git_layers: bool = False,
    prewarm: bool = False,
    accelerator: str | None = None,
    openvino_device: str | None = None,
    reranker: str | None = None,
    multi_workspace: bool = False,
    json_logs: bool = False,
    max_body_bytes: int | None = None,
    request_timeout_s: float | None = None,
    startup_timeout_s: float = 120.0,
    poll_interval_s: float = 0.05,
    extra_args: list[str] | tuple[str, ...] = (),
    daemon_cmd: list[str] | None = None,
) -> dict[str, Any]:
    """Ensure a healthy local `kvhawkd` is listening on `socket_path`, spawning detached if needed."""
    _require_af_unix()
    sock_p = Path(socket_path).expanduser()
    sock_p.parent.mkdir(parents=True, exist_ok=True)
    probe_token = api_token or read_token
    client = UnixSocketKVHawkClient(sock_p, token=probe_token, timeout_s=min(2.0, max(0.5, startup_timeout_s)))

    try:
        health = client.health()
        if isinstance(health, dict) and health.get("ok"):
            if repo_path is not None and health.get("repo_path") and not health.get("multi_workspace"):
                req_root = Path(repo_path).expanduser().resolve()
                live_root = Path(str(health["repo_path"])).resolve()
                if req_root != live_root:
                    raise RuntimeError(
                        f"Existing daemon on {sock_p} serves repo {str(live_root)!r}, "
                        f"cannot reuse for requested {str(req_root)!r}; pass a dedicated --unix-socket path."
                    )
            return {
                "started": False,
                "already_running": True,
                "socket_path": str(sock_p),
                "health": health,
            }
    except Exception as exc:
        if "cannot reuse for requested" in str(exc):
            raise

    cmd = list(daemon_cmd) if daemon_cmd is not None else _resolve_daemon_command()
    cmd.extend(["--unix-socket", str(sock_p), "--mode", str(mode)])
    if repo_path is not None:
        cmd.extend(["--repo", str(Path(repo_path).expanduser())])
    if dense_model is not None:
        cmd.extend(["--dense-model", str(dense_model)])
    if dense_dim is not None:
        cmd.extend(["--dense-dim", str(int(dense_dim))])
    if persist:
        cmd.append("--persist")
    if watch:
        cmd.append("--watch")
    if git_layers:
        cmd.append("--git-layers")
    if prewarm:
        cmd.append("--prewarm")
    if accelerator:
        cmd.extend(["--accelerator", str(accelerator)])
    if openvino_device:
        cmd.extend(["--openvino-device", str(openvino_device)])
    if reranker:
        cmd.extend(["--reranker", str(reranker)])
    if multi_workspace:
        cmd.append("--multi-workspace")
    if json_logs:
        cmd.append("--json-logs")
    if max_body_bytes is not None:
        cmd.extend(["--max-body-bytes", str(int(max_body_bytes))])
    if request_timeout_s is not None:
        cmd.extend(["--request-timeout", str(float(request_timeout_s))])
    cmd.extend(str(a) for a in extra_args)

    env = dict(os.environ)
    if api_token:
        env["KVHAWK_API_TOKEN"] = api_token
    if read_token:
        env["KVHAWK_READ_TOKEN"] = read_token
    src_dir = str(Path(__file__).resolve().parents[1])
    cur_pp = env.get("PYTHONPATH", "")
    if src_dir not in cur_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{cur_pp}" if cur_pp else src_dir

    fd_err, err_path_s = tempfile.mkstemp(prefix="kvhawkd_boot_", suffix=".log")
    os.close(fd_err)
    err_path = Path(err_path_s)

    def _read_boot_tail() -> str:
        try:
            txt = err_path.read_text(encoding="utf-8", errors="replace").strip()
            return txt[-1500:]
        except OSError:
            return ""
        finally:
            try:
                err_path.unlink(missing_ok=True)
            except OSError:
                pass

    with err_path.open("wb") as err_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err_fh,
            env=env,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.monotonic() + float(startup_timeout_s)
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _read_boot_tail()
            raise RuntimeError(
                f"Detached kvhawkd exited prematurely with code {rc}"
                + (f"; stderr tail:\n{tail}" if tail else "")
            )
        try:
            health = client.health()
            if isinstance(health, dict) and health.get("ok"):
                try:
                    err_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return {
                    "started": True,
                    "already_running": False,
                    "pid": proc.pid,
                    "socket_path": str(sock_p),
                    "health": health,
                }
        except Exception as exc:
            last_err = exc
        time.sleep(max(0.01, float(poll_interval_s)))

    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    tail = _read_boot_tail()
    raise TimeoutError(
        f"kvhawkd did not become healthy on {sock_p} within {startup_timeout_s}s (last_err={last_err})"
        + (f"; stderr tail:\n{tail}" if tail else "")
    )
