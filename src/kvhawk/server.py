"""Remote HTTP Daemon (`kvhawkd`) exposing a KVHawkWorkspace over LAN/Tailscale/cloud."""
from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .workspace import KVHawkWorkspace


def _check_auth(headers, api_token: str | None) -> bool:
    if not api_token:
        return True
    auth = headers.get("Authorization", "")
    expected = f"Bearer {api_token}"
    return hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8"))


def create_server(
    workspace: KVHawkWorkspace,
    host: str = "127.0.0.1",
    port: int = 8420,
    api_token: str | None = None,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP server bound to `workspace`."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any):
            sys.stderr.write(f"[kvhawkd] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: int, payload: dict):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = bytearray()
                while True:
                    size_line = self.rfile.readline()
                    if not size_line:
                        break
                    size_str = size_line.split(b";", 1)[0].strip()
                    if not size_str:
                        continue
                    size = int(size_str, 16)
                    if size == 0:
                        while True:
                            trailer = self.rfile.readline()
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    chunks.extend(self.rfile.read(size))
                    self.rfile.read(2)  # trailing CRLF after chunk payload
                if not chunks:
                    return {}
                return json.loads(chunks.decode("utf-8"))
            cl = int(self.headers.get("Content-Length", "0") or 0)
            if cl <= 0:
                return {}
            body = self.rfile.read(cl)
            return json.loads(body.decode("utf-8"))

        def do_GET(self):
            if not _check_auth(self.headers, api_token):
                self._send_json(401, {"error": "Unauthorized"})
                return
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"ok": True, **workspace.stats()})
            elif path == "/v1/layers":
                self._send_json(200, {"layers": workspace.list_layers()})
            else:
                self._send_json(404, {"error": f"Unknown route: {path}"})

        def do_POST(self):
            if not _check_auth(self.headers, api_token):
                self._send_json(401, {"error": "Unauthorized"})
                return
            path = self.path.split("?", 1)[0]
            try:
                req = self._read_json()
                if path == "/v1/index":
                    if "files" in req:
                        out = workspace.index_files(
                            req["files"],
                            repo_label=req.get("repo_label", req.get("repo_path", "<remote>")),
                            max_blocks=int(req.get("max_blocks", 50000)),
                        )
                    else:
                        out = workspace.index_repo(req["repo_path"], max_blocks=int(req.get("max_blocks", 50000)))
                elif path == "/v1/locate":
                    out = workspace.locate(
                        req["query"],
                        top_k=int(req.get("top_k", 8)),
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                        expand_graph=bool(req.get("expand_graph", False)),
                    )
                elif path == "/v1/brief":
                    out = workspace.brief(
                        req["query"],
                        page_blocks=int(req.get("page_blocks", 8)),
                        max_new_tokens=int(req.get("max_new_tokens", 128)),
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                        expand_graph=bool(req.get("expand_graph", False)),
                    )
                elif path == "/v1/select":
                    out = workspace.select_blocks(
                        req["query"],
                        candidate_blocks=int(req.get("candidate_blocks", 40)),
                        max_selected=int(req.get("max_selected", 6)),
                        max_new_tokens=int(req.get("max_new_tokens", 48)),
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                        expand_graph=bool(req.get("expand_graph", True)),
                    )
                elif path == "/v1/symbol":
                    out = workspace.find_symbol(
                        req["name"],
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                        top_k=int(req.get("top_k", 16)),
                    )
                elif path == "/v1/graph":
                    out = workspace.graph_neighbors(
                        block_id=req.get("block_id"),
                        symbol=req.get("symbol"),
                        rel_path=req.get("rel_path"),
                        direction=str(req.get("direction", "both")),
                        depth=int(req.get("depth", 1)),
                        max_nodes=int(req.get("max_nodes", 24)),
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                    )
                elif path == "/v1/search":
                    out = workspace.search(
                        req["query"],
                        top_k=int(req.get("top_k", 8)),
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                        expand_graph=bool(req.get("expand_graph", True)),
                        strategy=str(req.get("strategy", "auto")),
                    )
                elif path == "/v1/impact":
                    out = workspace.impact_analysis(
                        base_ref=req.get("base_ref"),
                        changed_files=req.get("changed_files"),
                        depth=int(req.get("depth", 2)),
                        max_nodes=int(req.get("max_nodes", 32)),
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                    )
                elif path == "/v1/verify":
                    out = workspace.verify_citations(
                        symbols=req.get("symbols"),
                        files=req.get("files"),
                        spans=req.get("spans"),
                        namespace=req.get("namespace"),
                        namespaces=req.get("namespaces"),
                    )
                elif path == "/v1/mount_image":
                    out = workspace.mount_image(
                        req["name"],
                        req["image"],
                        namespace=req.get("namespace"),
                        verify=bool(req.get("verify", True)),
                        store_dir=req.get("store_dir"),
                    )
                elif path == "/v1/patch":
                    if "content" in req:
                        out = workspace.patch_content(req["path"], req["content"])
                    else:
                        out = workspace.patch_file(req["path"])
                elif path == "/v1/mount":
                    out = workspace.mount_cartridge(
                        req["name"],
                        req["path"],
                        namespace=req.get("namespace"),
                    )
                elif path == "/v1/unmount":
                    out = workspace.unmount_cartridge(req["name"])
                elif path == "/v1/layers/commit":
                    out = workspace.commit_layer(
                        req["name"],
                        source_dir=req.get("source_dir"),
                        whiteout_paths=req.get("whiteout_paths"),
                        layer_dir=req.get("layer_dir"),
                        max_blocks=int(req.get("max_blocks", 20000)),
                        files=req.get("files"),
                    )
                elif path == "/v1/layers/load":
                    out = workspace.load_layer(req["layer_dir"], verify=bool(req.get("verify", True)))
                elif path == "/v1/layers/pop":
                    out = workspace.pop_layer(name=req.get("name"))
                else:
                    self._send_json(404, {"error": f"Unknown route: {path}"})
                    return
                self._send_json(200, out)
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except KeyError as exc:
                self._send_json(400, {"error": f"Missing required field: {exc}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer((host, int(port)), Handler)


def main():
    ap = argparse.ArgumentParser(description="KVHawk System-1 remote HTTP server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--repo", default=None, help="Initial repository directory to index")
    ap.add_argument("--mode", default="auto", choices=["auto", "lexical", "hybrid_cpu", "gpu", "mock_triton"])
    ap.add_argument("--dense-model", default=None, help="Optional CPU dense encoder model ID or preset (minilm, arctic-xs, arctic-s, bge-small)")
    ap.add_argument("--dense-max-tokens", type=int, default=None, help="Max token length for CPU ONNX dense encoder")
    ap.add_argument("--use-coreml", action="store_true", help="Enable bucketed CoreML execution provider on macOS if available")
    ap.add_argument("--model", default=None, help="Path/repo id for Gemma-4-E2B weights (gpu mode)")
    ap.add_argument("--router", default=None, help="Path to router checkpoint (.pt)")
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
    ap.add_argument("--token", default=os.environ.get("KVHAWK_API_TOKEN"), help="Optional Bearer token")
    ap.add_argument("--prewarm", action="store_true", help="Preload GPU model/router or CPU dense encoder before binding HTTP port")
    args = ap.parse_args()

    ws = KVHawkWorkspace(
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
    )
    if args.prewarm:
        ws.warmup()
    srv = create_server(ws, host=args.host, port=args.port, api_token=args.token)
    sys.stderr.write(f"[kvhawkd] Listening on http://{args.host}:{args.port} | stats={json.dumps(ws.stats())}\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        ws.close()


if __name__ == "__main__":
    main()
