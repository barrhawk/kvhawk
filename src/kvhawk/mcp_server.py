"""KVHawk Stdio MCP Server (`kvhawk-mcp`) supporting Local CPU/GPU Mode and Remote `kvhawkd` Proxy Mode."""
from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import queue
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .workspace import collect_text_files

PROTOCOL_VERSION = "2024-11-05"

AGENT_TOOLS_SPEC = [
    {
        "name": "kvhawk_search",
        "description": "Unified sub-15ms code/doc retrieval fusing lexical BM25, 512-tok ONNX INT8 embeddings, optional cross-encoder reranker, 1-hop AST symbol/import graph, and 3-bit KV selection when GPU/remote is attached.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Symbol, identifier, error string, or natural-language query."},
                "top_k": {"type": "integer", "default": 8},
                "namespace": {"type": "string", "description": "Optional single repo/image namespace filter."},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "expand_graph": {"type": "boolean", "default": True, "description": "Expand top hits across 1-hop AST dependency edges."},
                "strategy": {"type": "string", "default": "auto", "enum": ["auto", "locate", "brief", "select"]},
                "path_glob": {"type": "string", "description": "Optional glob filter to include matching relative paths (e.g. 'src/**/*.py')."},
                "exclude_glob": {"type": "string", "description": "Optional glob filter to exclude matching relative paths (e.g. 'docs/**')."},
                "include_tests": {"type": "boolean", "description": "Set true to disable default mild test demotion, or false to exclude test files."},
                "ast_kind": {"type": "string", "description": "Optional AST node kind or category filter (e.g. 'function', 'class', 'struct', 'function_definition')."},
                "max_tokens": {"type": "integer", "description": "Optional hard token budget cap on the returned context_packet."},
                "rerank": {"type": "boolean", "description": "Override Stage-2 ONNX cross-encoder reranking when configured."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "kvhawk_graph",
        "description": "Exact/prefix AST symbol lookup and caller/callee/#include/import/inherits/tests traversal cleanly within requested namespaces (metadata + typed edges by default; set include_text=true for code snippets).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "block_id": {"type": "integer"},
                "symbol": {"type": "string"},
                "rel_path": {"type": "string"},
                "direction": {"type": "string", "default": "both", "enum": ["out", "in", "both"]},
                "depth": {"type": "integer", "default": 1},
                "max_nodes": {"type": "integer", "default": 16},
                "namespace": {"type": "string"},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "include_text": {"type": "boolean", "default": False, "description": "Include verbatim block text in seeds/neighbors (default false for slim <10KB responses)."},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_read",
        "description": "Read verbatim line spans directly out of mmap / .kvimage / .kvlayer blocks with zero local checkout required.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rel_path": {"type": "string", "description": "Relative file path inside the workspace or mounted cartridge."},
                "line_start": {"type": "integer", "default": 1, "description": "1-based starting line number."},
                "line_end": {"type": "integer", "description": "Optional 1-based inclusive ending line number (defaults to line_start+119, capped at 400 lines)."},
                "namespace": {"type": "string", "description": "Optional repo/cartridge namespace filter."},
                "namespaces": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["rel_path"],
        },
    },
    {
        "name": "kvhawk_impact",
        "description": "Compute transitive callers/importers and affected test targets for git diff or changed files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_ref": {"type": "string"},
                "changed_files": {"type": "array", "items": {"type": "string"}},
                "depth": {"type": "integer", "default": 2},
                "max_nodes": {"type": "integer", "default": 32},
                "namespace": {"type": "string"},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "include_text": {"type": "boolean", "default": False},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_status",
        "description": "Inspect active branch/HEAD SHA, indexed files/blocks/symbols/edges, namespaces, watcher health, and mounted .kvimage/.kvlayer cartridges.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
]

TOOLS_SPEC = [
    *AGENT_TOOLS_SPEC,
    {
        "name": "kvhawk_stats",
        "description": "Inspect KVHawk System-1 engine mode, indexed files/blocks, active tombstones, and mounted cartridges.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "kvhawk_index",
        "description": "Index or re-index a repository directory into KVHawk virtual memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Path to repository root to index."},
                "max_blocks": {"type": "integer", "default": 50000},
            },
            "required": ["repo_path"],
        },
    },
    {
        "name": "kvhawk_locate",
        "description": "Sub-15ms hybrid/TLB search over the indexed archive returning verbatim code spans with exact file:line ranges.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Symbol, identifier, error string, or natural-language code query."},
                "top_k": {"type": "integer", "default": 8},
                "namespace": {"type": "string", "description": "Optional single repo namespace filter."},
                "namespaces": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of repo namespaces to search.",
                },
                "expand_graph": {"type": "boolean", "default": False, "description": "Expand top hits across 1-hop AST symbol/import edges."},
                "path_glob": {"type": "string"},
                "exclude_glob": {"type": "string"},
                "include_tests": {"type": "boolean"},
                "ast_kind": {"type": "string"},
                "rerank": {"type": "boolean"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "kvhawk_brief",
        "description": "Page top-K blocks off NVMe into 3-bit Pre-RoPE KV memory (zero prefill on GPU; verbatim extract on CPU) and return a grounded <kvhawk_context> packet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "page_blocks": {"type": "integer", "default": 8},
                "max_new_tokens": {"type": "integer", "default": 128},
                "namespace": {"type": "string"},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "expand_graph": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "kvhawk_select",
        "description": "Page a wide 32-64 block candidate pool into 3-bit Pre-RoPE KV memory, constrain Gemma-4-E2B strictly to JSON block-ID selection, and return resolved verbatim spans with zero <system1_synthesis> prose.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "candidate_blocks": {"type": "integer", "default": 40},
                "max_selected": {"type": "integer", "default": 6},
                "max_new_tokens": {"type": "integer", "default": 48},
                "namespace": {"type": "string"},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "expand_graph": {"type": "boolean", "default": True},
                "path_glob": {"type": "string"},
                "exclude_glob": {"type": "string"},
                "include_tests": {"type": "boolean"},
                "ast_kind": {"type": "string"},
                "max_tokens": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "kvhawk_symbol",
        "description": "Exact/prefix AST symbol definition lookup returning function, class, struct, and macro blocks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Exact or prefix symbol/function/struct name."},
                "top_k": {"type": "integer", "default": 16},
                "namespace": {"type": "string"},
                "namespaces": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name"],
        },
    },
    {
        "name": "kvhawk_patch",
        "description": "O(1) tombstone stale blocks for a modified/deleted file and append fresh delta blocks with zero re-indexing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative or absolute path of modified file."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "kvhawk_mount",
        "description": "Hot-mount an external .kvrepo cartridge or secondary codebase directory into the active search overlay under an isolated namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "path": {"type": "string"},
                "namespace": {"type": "string", "description": "Optional namespace name (defaults to cartridge/repo name)."},
            },
            "required": ["name", "path"],
        },
    },
    {
        "name": "kvhawk_unmount",
        "description": "Unmount a previously mounted .kvrepo cartridge or secondary directory with zero stale residue.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "kvhawk_layers",
        "description": "List stacked .kvlayer deltas in bottom-to-top order with parent links, shadowed block counts, and SHA-256 digests.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "kvhawk_layer_commit",
        "description": "Commit and stack a new Docker-style delta .kvlayer from modified/added files and/or whiteout deletions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Unique layer name (e.g. omarchy, local-dotfiles)."},
                "source_dir": {"type": "string", "description": "Optional directory tree of added or overriding files."},
                "whiteout_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional relative file or directory paths to hide/delete from lower layers.",
                },
                "layer_dir": {"type": "string", "description": "Optional portable output directory to save .kvlayer artifacts."},
                "max_blocks": {"type": "integer", "default": 20000},
            },
            "required": ["name"],
        },
    },
    {
        "name": "kvhawk_layer_load",
        "description": "Verify SHA-256 integrity and stack a saved .kvlayer bundle on top of the active base/layer stack without re-encoding.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layer_dir": {"type": "string", "description": "Path to saved .kvlayer directory containing layer_manifest.json."},
                "verify": {"type": "boolean", "default": True},
            },
            "required": ["layer_dir"],
        },
    },
    {
        "name": "kvhawk_layer_pop",
        "description": "Rollback the top stacked .kvlayer (LIFO), unmounting its blocks and restoring shadowed paths underneath.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Optional name guard that must match the current top layer."},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_verify",
        "description": "Verify cited symbols, files, and code snippets against live untombstoned repository state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbols": {"type": "array", "items": {"type": "string"}},
                "files": {"type": "array", "items": {"type": "string"}},
                "spans": {"type": "array", "items": {"type": "object"}},
                "namespace": {"type": "string"},
                "namespaces": {"type": "array", "items": {"type": "string"}},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_mount_image",
        "description": "Mount a portable SHA-256 verified .kvimage snapshot zero-reencode under an isolated namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "image": {"type": "string", "description": "Image ref <name:tag> or directory path."},
                "namespace": {"type": "string"},
                "verify": {"type": "boolean", "default": True},
                "store_dir": {"type": "string"},
            },
            "required": ["name", "image"],
        },
    },
]


def _file_uri_to_local_path(uri: str) -> str | None:
    s = str(uri or "").strip()
    if not s:
        return None
    if s.startswith("file://"):
        parsed = urlsplit(s)
        path_str = unquote(parsed.path or "")
        if os.name == "nt" and len(path_str) >= 3 and path_str[0] == "/" and path_str[2] == ":":
            path_str = path_str[1:]
        return path_str or None
    return s


class _RemoteKVHawkClient:
    """Zero-dependency HTTP/HTTPS proxy client with persistent keep-alive pooling & gzip compression."""

    def __init__(
        self,
        base_url: str,
        api_token: str | None = None,
        timeout_s: float = 120.0,
        pool_size: int = 8,
        workspace_root: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token
        self.timeout_s = float(timeout_s)
        self.workspace_root = workspace_root
        parsed = urlsplit(self.base_url)
        self._scheme = (parsed.scheme or "http").lower()
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=max(1, int(pool_size)))

    def _new_conn(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=self.timeout_s)
        return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)

    def _borrow_conn(self) -> tuple[http.client.HTTPConnection, bool]:
        try:
            return self._pool.get_nowait(), True
        except queue.Empty:
            return self._new_conn(), False

    def _return_conn(self, conn: http.client.HTTPConnection) -> None:
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except Exception:
                pass

    def _req(self, method: str, path: str, body: dict | None = None) -> dict:
        req_path = f"{self._base_path}{path}" if self._base_path else path
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "Connection": "keep-alive",
        }
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(data))
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        if self.workspace_root:
            headers["X-KVHawk-Workspace"] = str(self.workspace_root)

        t0 = time.perf_counter()
        last_exc: Exception | None = None
        raw = b""
        status = 0
        for attempt in range(2):
            if attempt == 0:
                conn, from_pool = self._borrow_conn()
            else:
                conn, from_pool = self._new_conn(), False
            reusable = False
            try:
                try:
                    conn.request(method, req_path, body=data, headers=headers)
                except (BrokenPipeError, ConnectionResetError):
                    if from_pool:
                        raise
                    # Fresh connection closed early by server (e.g. 401/403/413): read status response.
                resp = conn.getresponse()
                raw = resp.read()
                status = int(resp.status)
                if (resp.getheader("Content-Encoding") or "").lower().strip() == "gzip" and raw:
                    raw = gzip.decompress(raw)
                conn_hdr = (resp.getheader("Connection") or "").lower()
                reusable = (not resp.will_close) and ("close" not in conn_hdr)
                if status >= 400:
                    err_body = raw.decode("utf-8", errors="replace")
                    raise RuntimeError(f"kvhawkd HTTP {status}: {err_body}")
                out = json.loads(raw.decode("utf-8"))
                last_exc = None
                break
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError, OSError) as exc:
                last_exc = exc
                reusable = False
                try:
                    conn.close()
                except Exception:
                    pass
                # Only retry once when a pooled keep-alive connection went stale; never retry timeouts or fresh sockets.
                if attempt == 1 or not from_pool or isinstance(exc, TimeoutError):
                    raise
            finally:
                if reusable:
                    self._return_conn(conn)
                else:
                    try:
                        conn.close()
                    except Exception:
                        pass
        if last_exc is not None:
            raise last_exc

        client_total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if isinstance(out, dict):
            out["client_total_ms"] = client_total_ms
            if "server_total_ms" in out:
                out["modal_https_rtt_ms"] = round(max(0.0, client_total_ms - float(out["server_total_ms"])), 2)
        return out

    def stats(self) -> dict:
        return self._req("GET", "/health")

    def index_repo(self, repo_path: str, max_blocks: int = 50000) -> dict:
        return self._req("POST", "/v1/index", {"repo_path": repo_path, "max_blocks": int(max_blocks)})

    def index_files(self, files: dict[str, str], repo_label: str = "<remote>", max_blocks: int = 50000) -> dict:
        return self._req(
            "POST",
            "/v1/index",
            {"files": files, "repo_label": repo_label, "max_blocks": int(max_blocks)},
        )

    def locate(
        self,
        query: str,
        top_k: int = 8,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = False,
        path_glob: str | None = None,
        exclude_glob: str | None = None,
        include_tests: bool | None = None,
        ast_kind: str | list[str] | None = None,
        rerank: bool | None = None,
    ) -> dict:
        payload: dict = {"query": query, "top_k": int(top_k)}
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        if expand_graph:
            payload["expand_graph"] = True
        if path_glob is not None:
            payload["path_glob"] = path_glob
        if exclude_glob is not None:
            payload["exclude_glob"] = exclude_glob
        if include_tests is not None:
            payload["include_tests"] = include_tests
        if ast_kind is not None:
            payload["ast_kind"] = ast_kind
        if rerank is not None:
            payload["rerank"] = rerank
        return self._req("POST", "/v1/locate", payload)

    def brief(
        self,
        query: str,
        page_blocks: int = 8,
        max_new_tokens: int = 128,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = False,
    ) -> dict:
        payload: dict = {
            "query": query,
            "page_blocks": int(page_blocks),
            "max_new_tokens": int(max_new_tokens),
        }
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        if expand_graph:
            payload["expand_graph"] = True
        return self._req("POST", "/v1/brief", payload)

    def select_blocks(
        self,
        query: str,
        candidate_blocks: int = 40,
        max_selected: int = 6,
        max_new_tokens: int = 48,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = True,
        path_glob: str | None = None,
        exclude_glob: str | None = None,
        include_tests: bool | None = None,
        ast_kind: str | list[str] | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        payload: dict = {
            "query": query,
            "candidate_blocks": int(candidate_blocks),
            "max_selected": int(max_selected),
            "max_new_tokens": int(max_new_tokens),
            "expand_graph": bool(expand_graph),
        }
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        if path_glob is not None:
            payload["path_glob"] = path_glob
        if exclude_glob is not None:
            payload["exclude_glob"] = exclude_glob
        if include_tests is not None:
            payload["include_tests"] = include_tests
        if ast_kind is not None:
            payload["ast_kind"] = ast_kind
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        return self._req("POST", "/v1/select", payload)

    def find_symbol(
        self,
        name: str,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        top_k: int = 16,
    ) -> dict:
        payload: dict = {"name": name, "top_k": int(top_k)}
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        return self._req("POST", "/v1/symbol", payload)

    def graph_neighbors(
        self,
        block_id: int | None = None,
        symbol: str | None = None,
        rel_path: str | None = None,
        direction: str = "both",
        depth: int = 1,
        max_nodes: int = 24,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        include_text: bool = False,
    ) -> dict:
        payload: dict = {
            "direction": direction,
            "depth": int(depth),
            "max_nodes": int(max_nodes),
            "include_text": bool(include_text),
        }
        if block_id is not None:
            payload["block_id"] = int(block_id)
        if symbol is not None:
            payload["symbol"] = symbol
        if rel_path is not None:
            payload["rel_path"] = rel_path
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        return self._req("POST", "/v1/graph", payload)

    def read_file_span(
        self,
        rel_path: str,
        line_start: int = 1,
        line_end: int | None = None,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
    ) -> dict:
        payload: dict = {"rel_path": rel_path, "line_start": int(line_start)}
        if line_end is not None:
            payload["line_end"] = int(line_end)
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        return self._req("POST", "/v1/read", payload)

    def patch_file(self, path: str) -> dict:
        return self._req("POST", "/v1/patch", {"path": path})

    def patch_content(self, path: str, content: str | None) -> dict:
        return self._req("POST", "/v1/patch", {"path": path, "content": content})

    def mount_cartridge(self, name: str, path: str, namespace: str | None = None) -> dict:
        payload: dict = {"name": name, "path": path}
        if namespace is not None:
            payload["namespace"] = namespace
        return self._req("POST", "/v1/mount", payload)

    def unmount_cartridge(self, name: str) -> dict:
        return self._req("POST", "/v1/unmount", {"name": name})

    def list_layers(self) -> list[dict]:
        return self._req("GET", "/v1/layers")["layers"]

    def commit_layer(
        self,
        name: str,
        source_dir: str | None = None,
        whiteout_paths: list[str] | None = None,
        layer_dir: str | None = None,
        max_blocks: int = 20000,
        files: dict[str, str] | None = None,
    ) -> dict:
        return self._req(
            "POST",
            "/v1/layers/commit",
            {
                "name": name,
                "source_dir": source_dir,
                "whiteout_paths": whiteout_paths,
                "layer_dir": layer_dir,
                "max_blocks": int(max_blocks),
                "files": files,
            },
        )

    def load_layer(self, layer_dir: str, verify: bool = True) -> dict:
        return self._req("POST", "/v1/layers/load", {"layer_dir": layer_dir, "verify": bool(verify)})

    def pop_layer(self, name: str | None = None) -> dict:
        return self._req("POST", "/v1/layers/pop", {"name": name} if name is not None else {})

    def search(
        self,
        query: str,
        top_k: int = 8,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        expand_graph: bool = True,
        strategy: str = "auto",
        path_glob: str | None = None,
        exclude_glob: str | None = None,
        include_tests: bool | None = None,
        ast_kind: str | list[str] | None = None,
        max_tokens: int | None = None,
        rerank: bool | None = None,
    ) -> dict:
        payload: dict = {
            "query": query,
            "top_k": int(top_k),
            "expand_graph": bool(expand_graph),
            "strategy": strategy,
        }
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        if path_glob is not None:
            payload["path_glob"] = path_glob
        if exclude_glob is not None:
            payload["exclude_glob"] = exclude_glob
        if include_tests is not None:
            payload["include_tests"] = include_tests
        if ast_kind is not None:
            payload["ast_kind"] = ast_kind
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if rerank is not None:
            payload["rerank"] = rerank
        return self._req("POST", "/v1/search", payload)

    def impact_analysis(
        self,
        base_ref: str | None = None,
        changed_files: list[str] | None = None,
        depth: int = 2,
        max_nodes: int = 32,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        include_text: bool = False,
    ) -> dict:
        payload: dict = {"depth": int(depth), "max_nodes": int(max_nodes), "include_text": bool(include_text)}
        if base_ref is not None:
            payload["base_ref"] = base_ref
        if changed_files is not None:
            payload["changed_files"] = list(changed_files)
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        return self._req("POST", "/v1/impact", payload)

    def verify_citations(
        self,
        symbols: list[str] | None = None,
        files: list[str] | None = None,
        spans: list[dict[str, Any]] | None = None,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
    ) -> dict:
        payload: dict = {}
        if symbols is not None:
            payload["symbols"] = list(symbols)
        if files is not None:
            payload["files"] = list(files)
        if spans is not None:
            payload["spans"] = list(spans)
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        return self._req("POST", "/v1/verify", payload)

    def mount_image(
        self,
        name: str,
        image: str,
        namespace: str | None = None,
        verify: bool = True,
        store_dir: str | None = None,
    ) -> dict:
        payload: dict = {"name": name, "image": image, "verify": bool(verify)}
        if namespace is not None:
            payload["namespace"] = namespace
        if store_dir is not None:
            payload["store_dir"] = store_dir
        return self._req("POST", "/v1/mount_image", payload)


class _UnixMCPClient(_RemoteKVHawkClient):
    """Zero-dependency MCP proxy backend talking to a local `kvhawkd --unix-socket` daemon."""

    def __init__(
        self,
        socket_path: str | Path,
        api_token: str | None = None,
        timeout_s: float = 120.0,
        workspace_root: str | None = None,
    ):
        from .local_daemon import UnixSocketKVHawkClient

        self.socket_path = Path(socket_path).expanduser()
        self.base_url = f"unix://{self.socket_path}"
        self.api_token = api_token
        self.timeout_s = float(timeout_s)
        self.workspace_root = workspace_root
        self._uds = UnixSocketKVHawkClient(self.socket_path, token=api_token, timeout_s=self.timeout_s)

    def close(self) -> None:
        pass

    def _req(self, method: str, path: str, body: dict | None = None) -> dict:
        t0 = time.perf_counter()
        extra_h = {"X-KVHawk-Workspace": str(self.workspace_root)} if self.workspace_root else None
        out = self._uds.request(method, path, payload=body, extra_headers=extra_h)
        if not isinstance(out, dict):
            raise RuntimeError(f"Unexpected non-JSON response from UDS daemon on {path}")
        out["client_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out


class MCPServer:
    """Minimal spec-compliant MCP JSON-RPC 2.0 handler over any local or remote KVHawk backend."""

    def __init__(self, backend: Any, profile: str = "full"):
        self.backend = backend
        prof = str(profile or "full").strip().lower()
        self.profile = "agent" if prof == "agent" else "full"
        self._active_root: str | None = None

    def _apply_roots_from_params(self, params: dict) -> None:
        if not isinstance(params, dict):
            return
        cand_uris: list[str] = []
        roots = params.get("roots")
        if isinstance(roots, list):
            for r in roots:
                if isinstance(r, dict) and r.get("uri"):
                    cand_uris.append(str(r["uri"]))
                elif isinstance(r, str):
                    cand_uris.append(r)
        wfolders = params.get("workspaceFolders")
        if isinstance(wfolders, list):
            for wf in wfolders:
                if isinstance(wf, dict) and wf.get("uri"):
                    cand_uris.append(str(wf["uri"]))
        if params.get("rootUri"):
            cand_uris.append(str(params["rootUri"]))
        if params.get("rootPath"):
            cand_uris.append(str(params["rootPath"]))
        for uri in cand_uris:
            local_p = _file_uri_to_local_path(uri)
            if local_p and Path(local_p).is_dir():
                resolved = str(Path(local_p).resolve())
                self._active_root = resolved
                if hasattr(self.backend, "workspace_root"):
                    self.backend.workspace_root = resolved
                break

    def _call_tool(self, name: str, args: dict) -> dict:
        if name in ("kvhawk_stats", "kvhawk_status"):
            return self.backend.stats()
        if name == "kvhawk_search":
            res = self.backend.search(
                args["query"],
                top_k=int(args.get("top_k", 8)),
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
                expand_graph=bool(args.get("expand_graph", True)),
                strategy=str(args.get("strategy", "auto")),
                path_glob=args.get("path_glob"),
                exclude_glob=args.get("exclude_glob"),
                include_tests=args.get("include_tests"),
                ast_kind=args.get("ast_kind"),
                max_tokens=args.get("max_tokens"),
                rerank=args.get("rerank"),
            )
            if isinstance(res, dict) and "context_packet" in res and isinstance(res.get("hits"), list):
                slim = dict(res)
                slim["hits"] = [
                    {k: v for k, v in h.items() if k != "text"} if isinstance(h, dict) else h
                    for h in res["hits"]
                ]
                return slim
            return res
        if name == "kvhawk_read":
            return self.backend.read_file_span(
                args["rel_path"],
                line_start=int(args.get("line_start", 1)),
                line_end=int(args["line_end"]) if args.get("line_end") is not None else None,
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
            )
        if name == "kvhawk_index":
            max_b = int(args.get("max_blocks", 50000))
            if isinstance(self.backend, _RemoteKVHawkClient):
                if isinstance(args.get("files"), dict):
                    return self.backend.index_files(
                        args["files"],
                        repo_label=args.get("repo_path", "<remote>"),
                        max_blocks=max_b,
                    )
                local_root = Path(args["repo_path"])
                if local_root.is_dir():
                    files = collect_text_files(local_root)
                    return self.backend.index_files(files, repo_label=str(local_root), max_blocks=max_b)
            return self.backend.index_repo(args["repo_path"], max_blocks=max_b)
        if name == "kvhawk_locate":
            return self.backend.locate(
                args["query"],
                top_k=int(args.get("top_k", 8)),
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
                expand_graph=bool(args.get("expand_graph", False)),
                path_glob=args.get("path_glob"),
                exclude_glob=args.get("exclude_glob"),
                include_tests=args.get("include_tests"),
                ast_kind=args.get("ast_kind"),
                rerank=args.get("rerank"),
            )
        if name == "kvhawk_brief":
            return self.backend.brief(
                args["query"],
                page_blocks=int(args.get("page_blocks", 8)),
                max_new_tokens=int(args.get("max_new_tokens", 128)),
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
                expand_graph=bool(args.get("expand_graph", False)),
            )
        if name == "kvhawk_select":
            return self.backend.select_blocks(
                args["query"],
                candidate_blocks=int(args.get("candidate_blocks", 40)),
                max_selected=int(args.get("max_selected", 6)),
                max_new_tokens=int(args.get("max_new_tokens", 48)),
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
                expand_graph=bool(args.get("expand_graph", True)),
                path_glob=args.get("path_glob"),
                exclude_glob=args.get("exclude_glob"),
                include_tests=args.get("include_tests"),
                ast_kind=args.get("ast_kind"),
                max_tokens=args.get("max_tokens"),
            )
        if name == "kvhawk_symbol":
            return self.backend.find_symbol(
                args["name"],
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
                top_k=int(args.get("top_k", 16)),
            )
        if name == "kvhawk_graph":
            return self.backend.graph_neighbors(
                block_id=args.get("block_id"),
                symbol=args.get("symbol"),
                rel_path=args.get("rel_path"),
                direction=str(args.get("direction", "both")),
                depth=int(args.get("depth", 1)),
                max_nodes=int(args.get("max_nodes", 16)),
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
                include_text=bool(args.get("include_text", False)),
            )
        if name == "kvhawk_patch":
            if "content" in args:
                return self.backend.patch_content(args["path"], args["content"])
            return self.backend.patch_file(args["path"])
        if name == "kvhawk_mount":
            return self.backend.mount_cartridge(
                args["name"],
                args["path"],
                namespace=args.get("namespace"),
            )
        if name == "kvhawk_unmount":
            return self.backend.unmount_cartridge(args["name"])
        if name == "kvhawk_layers":
            return {"layers": self.backend.list_layers()}
        if name == "kvhawk_layer_commit":
            max_b = int(args.get("max_blocks", 20000))
            if isinstance(self.backend, _RemoteKVHawkClient):
                inline_files = args.get("files")
                src_dir = args.get("source_dir")
                if inline_files is None and src_dir and Path(src_dir).is_dir():
                    inline_files = collect_text_files(src_dir)
                    src_dir = None
                return self.backend.commit_layer(
                    args["name"],
                    source_dir=src_dir,
                    whiteout_paths=args.get("whiteout_paths"),
                    layer_dir=args.get("layer_dir"),
                    max_blocks=max_b,
                    files=inline_files,
                )
            return self.backend.commit_layer(
                args["name"],
                source_dir=args.get("source_dir"),
                whiteout_paths=args.get("whiteout_paths"),
                layer_dir=args.get("layer_dir"),
                max_blocks=max_b,
                files=args.get("files"),
            )
        if name == "kvhawk_layer_load":
            return self.backend.load_layer(args["layer_dir"], verify=bool(args.get("verify", True)))
        if name == "kvhawk_layer_pop":
            return self.backend.pop_layer(name=args.get("name"))
        if name == "kvhawk_impact":
            return self.backend.impact_analysis(
                base_ref=args.get("base_ref"),
                changed_files=args.get("changed_files"),
                depth=int(args.get("depth", 2)),
                max_nodes=int(args.get("max_nodes", 32)),
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
                include_text=bool(args.get("include_text", False)),
            )
        if name == "kvhawk_verify":
            return self.backend.verify_citations(
                symbols=args.get("symbols"),
                files=args.get("files"),
                spans=args.get("spans"),
                namespace=args.get("namespace"),
                namespaces=args.get("namespaces"),
            )
        if name == "kvhawk_mount_image":
            return self.backend.mount_image(
                args["name"],
                args["image"],
                namespace=args.get("namespace"),
                verify=bool(args.get("verify", True)),
                store_dir=args.get("store_dir"),
            )
        raise KeyError(f"Unknown tool: {name}")

    def handle_message(self, msg: dict) -> dict | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications carry no id and expect no reply
        if req_id is None:
            if method in ("notifications/roots/list_changed", "roots/list_changed"):
                self._apply_roots_from_params(params)
            return None

        try:
            if method == "initialize":
                self._apply_roots_from_params(params)
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "kvhawk-mcp", "version": "0.3.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": AGENT_TOOLS_SPEC if self.profile == "agent" else TOOLS_SPEC}
            elif method == "tools/call":
                tname = params.get("name", "")
                targs = params.get("arguments") or {}
                try:
                    out = self._call_tool(tname, targs)
                    if tname == "kvhawk_status" and isinstance(out, dict) and isinstance(out.get("layers"), list):
                        # Keep MCP status compact by omitting raw per-block ID arrays (n_added_blocks/n_shadowed_blocks preserved)
                        out = dict(out)
                        out["layers"] = [
                            {k: v for k, v in lyr.items() if k not in ("added_bids", "shadowed_bids")}
                            if isinstance(lyr, dict) else lyr
                            for lyr in out["layers"]
                        ]
                    use_compact = (
                        tname in ("kvhawk_graph", "kvhawk_impact")
                        and not bool(targs.get("include_text", False))
                    )
                    serialized = (
                        json.dumps(out, separators=(",", ":"))
                        if use_compact
                        else json.dumps(out, indent=2)
                    )
                    if tname == "kvhawk_graph" and use_compact and isinstance(out, dict) and len(serialized.encode("utf-8")) > 9600:
                        # Hard <10 KB MCP wire cap for default slim kvhawk_graph responses (even on wide seed sets)
                        trimmed = dict(out)
                        seeds_l = list(trimmed.get("seeds") or ())
                        nbrs = list(trimmed.get("neighbors") or ())
                        eds = list(trimmed.get("edges") or ())
                        while len(serialized.encode("utf-8")) > 9600 and (len(nbrs) > 2 or len(eds) > 4 or len(seeds_l) > 2):
                            if len(nbrs) > 4:
                                nbrs = nbrs[: max(4, int(len(nbrs) * 0.75))]
                                trimmed["neighbors"] = nbrs
                            elif len(eds) > 6:
                                eds = eds[: max(6, int(len(eds) * 0.75))]
                                trimmed["edges"] = eds
                            elif len(seeds_l) > 2:
                                seeds_l = seeds_l[: max(2, int(len(seeds_l) * 0.75))]
                                trimmed["seeds"] = seeds_l
                            elif len(nbrs) > 2:
                                nbrs = nbrs[: len(nbrs) - 1]
                                trimmed["neighbors"] = nbrs
                            elif len(eds) > 4:
                                eds = eds[: len(eds) - 1]
                                trimmed["edges"] = eds
                            else:
                                break
                            serialized = json.dumps(trimmed, separators=(",", ":"))
                    result = {
                        "content": [{"type": "text", "text": serialized}],
                        "isError": False,
                    }
                except Exception as exc:
                    result = {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }


def run_stdio(backend: Any, stdin=None, stdout=None, profile: str = "full"):
    in_f = stdin or sys.stdin
    out_f = stdout or sys.stdout
    srv = MCPServer(backend, profile=profile)
    for line in in_f:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        else:
            resp = srv.handle_message(msg)
        if resp is not None:
            out_f.write(json.dumps(resp) + "\n")
            out_f.flush()


def main():
    ap = argparse.ArgumentParser(description="KVHawk System-1 MCP stdio server")
    ap.add_argument("--repo", default=None, help="Initial repository path to index (local mode)")
    ap.add_argument("--mode", default="auto", choices=["auto", "lexical", "hybrid_cpu", "gpu", "mock_triton"])
    ap.add_argument("--dense-model", default=None, help="CPU dense encoder model ID or preset (bge-small, arctic-xs, arctic-s, minilm)")
    ap.add_argument("--dense-max-tokens", type=int, default=None, help="Max token length for CPU ONNX dense encoder")
    ap.add_argument("--reranker", nargs="?", const="auto", default=None, help="Optional Stage-2 / Tier-1.5 cross-encoder reranker (auto, bge-m3, bge-reranker-v2-m3, ms-marco-minilm, off)")
    ap.add_argument("--reranker-top-n", type=int, default=24, help="Candidate pool size sent to Stage-2 cross-encoder reranker")
    ap.add_argument("--selector-adapter", default=None, help="Optional BF16 L15..L34 PEFT safetensors adapter path for Tier-2 GPU selector")
    ap.add_argument("--use-coreml", action="store_true", help="Enable bucketed CoreML execution provider on macOS if available")
    ap.add_argument("--accelerator", default=None, choices=["auto", "cpu", "openvino", "coreml"], help="ONNX execution accelerator (auto, cpu, openvino, coreml)")
    ap.add_argument("--iris-xe", action="store_true", help="Shortcut for --accelerator openvino --openvino-device GPU (Intel Iris Xe FP16)")
    ap.add_argument("--openvino-device", default=None, help="OpenVINO device_type (GPU, GPU_FP16, HETERO:GPU,CPU, AUTO:GPU,CPU, CPU)")
    ap.add_argument("--model", default=None, help="Gemma-4-E2B weights path (gpu mode)")
    ap.add_argument("--router", default=None, help="Router checkpoint path (.pt)")
    ap.add_argument("--shard-dir", default=None, help="Directory for 3-bit KV shards")
    ap.add_argument("--persist", action="store_true", help="Enable .kvhawk/ binary mmap persistence & zero-copy reload")
    ap.add_argument("--cache-dir", default=None, help="Override directory for .kvhawk mmap cache & blob store")
    ap.add_argument("--watch", action="store_true", help="Enable debounced inotify/watchdog file watcher")
    ap.add_argument("--debounce-ms", type=int, default=75, help="Watcher debounce window in milliseconds")
    ap.add_argument("--git-layers", action="store_true", help="Enable commit-SHA-pinned .kvlayer git branch stacking")
    ap.add_argument("--secret-policy", default="block", choices=["block", "redact"], help="Inline secret firewall policy")
    ap.add_argument("--no-secret-firewall", action="store_true", help="Disable .gitignore + secret firewall (not recommended)")
    ap.add_argument("--namespace", default="default", help="Root namespace name for the indexed repository")
    ap.add_argument("--no-ast", action="store_true", help="Disable Tree-sitter AST chunking and symbol graph")
    ap.add_argument("--profile", default="agent", choices=["agent", "full"], help="MCP tool surface profile (default: 5-tool agent profile)")
    ap.add_argument("--admin-tools", action="store_true", help="Expose full admin/mutating MCP tools (shortcut for --profile full)")
    ap.add_argument("--mount-image", action="append", default=[], help="Pre-mount portable [namespace=]<image_ref_or_path>")
    ap.add_argument("--store", default=None, help="Override .kvimage store directory for --mount-image")
    ap.add_argument("--remote-url", default=os.environ.get("KVHAWK_REMOTE_URL"), help="Remote kvhawkd URL (proxy mode)")
    ap.add_argument("--unix-socket", default=None, help="Local kvhawkd Unix domain socket path (UDS proxy mode)")
    ap.add_argument("--token", default=os.environ.get("KVHAWK_API_TOKEN"), help="Bearer token for remote/UDS kvhawkd")
    ap.add_argument("--token-file", default=os.environ.get("KVHAWK_API_TOKEN_FILE"), help="Path to file containing bearer token for remote/UDS kvhawkd")
    args = ap.parse_args()

    api_token = args.token
    if not api_token and args.token_file:
        tf = Path(args.token_file).expanduser()
        if tf.is_file():
            raw_t = tf.read_text(encoding="utf-8").strip()
            if "=" in raw_t and "\n" not in raw_t and raw_t.startswith("KVHAWK_"):
                raw_t = raw_t.split("=", 1)[1].strip()
            api_token = raw_t or None

    prof = "full" if args.admin_tools else args.profile

    if args.unix_socket:
        backend = _UnixMCPClient(args.unix_socket, api_token=api_token)
        sys.stderr.write(f"[kvhawk-mcp] UDS proxy mode ({prof}) -> {args.unix_socket}\n")
    elif args.remote_url:
        backend = _RemoteKVHawkClient(args.remote_url, api_token=api_token)
        sys.stderr.write(f"[kvhawk-mcp] Proxy mode ({prof}) -> {args.remote_url}\n")
    else:
        from .workspace import KVHawkWorkspace

        backend = KVHawkWorkspace(
            repo_path=args.repo,
            mode=args.mode,
            model_dir=args.model,
            router_ckpt=args.router,
            shard_dir=args.shard_dir,
            dense_model=args.dense_model,
            persist=args.persist,
            cache_dir=args.cache_dir,
            watch=args.watch,
            debounce_ms=args.debounce_ms,
            git_layers=args.git_layers,
            secret_firewall=not args.no_secret_firewall,
            secret_policy=args.secret_policy,
            dense_max_tokens=args.dense_max_tokens,
            namespace=args.namespace,
            ast_chunking=not args.no_ast,
            use_coreml=args.use_coreml,
            accelerator="openvino" if args.iris_xe else args.accelerator,
            openvino_device=args.openvino_device or ("GPU" if args.iris_xe else None),
            reranker=args.reranker,
            reranker_top_n=args.reranker_top_n,
            selector_adapter=args.selector_adapter,
        )
        for idx, m_spec in enumerate(args.mount_image or ()):
            if "=" in m_spec:
                ns_name, img_ref = m_spec.split("=", 1)
            else:
                img_ref = m_spec
                ns_name = Path(img_ref).name if Path(img_ref).exists() else img_ref.split(":", 1)[0]
            backend.mount_image(f"img_{idx}_{ns_name}", img_ref, namespace=ns_name, verify=True, store_dir=args.store)
        sys.stderr.write(f"[kvhawk-mcp] Local mode ({prof}) ready | stats={json.dumps(backend.stats())}\n")

    try:
        run_stdio(backend, profile=prof)
    finally:
        if hasattr(backend, "close"):
            backend.close()


if __name__ == "__main__":
    main()
