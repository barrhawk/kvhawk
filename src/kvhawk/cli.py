"""Unified Docker-style CLI (`kvhawk`) for portable `.kvimage` context snapshots & live workspaces."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .images import KVImageStore


def _print_json(obj: Any):
    print(json.dumps(obj, indent=2))


def _is_repo_dir(target: str) -> bool:
    p = Path(target)
    return p.exists() and p.is_dir() and not (p / "image_manifest.json").is_file()


def _open_workspace(
    target: str,
    mode: str = "hybrid_cpu",
    dense_model: str | None = None,
    dense_max_tokens: int | None = None,
    ast_chunking: bool = True,
    persist: bool = False,
    watch: bool = False,
    git_layers: bool = False,
    store_dir: str | None = None,
    mount_refs: list[str] | None = None,
    use_coreml: bool = False,
):
    from .workspace import KVHawkWorkspace

    if _is_repo_dir(target):
        ws = KVHawkWorkspace(
            repo_path=target,
            mode=mode,
            dense_model=dense_model,
            dense_max_tokens=dense_max_tokens,
            persist=persist,
            watch=watch,
            git_layers=git_layers,
            ast_chunking=ast_chunking,
            use_coreml=use_coreml,
        )
    else:
        ws = KVHawkWorkspace(
            repo_path=None,
            mode=mode,
            dense_model=dense_model,
            dense_max_tokens=dense_max_tokens,
            persist=False,
            watch=False,
            git_layers=False,
            ast_chunking=ast_chunking,
            use_coreml=use_coreml,
        )
        ws.mount_image("root", target, namespace="default", verify=True, store_dir=store_dir)

    for idx, m_spec in enumerate(mount_refs or ()):
        if "=" in m_spec:
            ns_name, img_ref = m_spec.split("=", 1)
        else:
            img_ref = m_spec
            ns_name = Path(img_ref).name if Path(img_ref).exists() else img_ref.split(":", 1)[0]
        m_name = f"{ns_name}_{idx}" if ns_name == "root" else ns_name
        ws.mount_image(m_name, img_ref, namespace=ns_name, verify=True, store_dir=store_dir)
    return ws


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="kvhawk", description="KVHawk — The Docker of AI Memory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Compile a directory into a portable SHA-256 verified .kvimage")
    p_build.add_argument("path", help="Source repository or markdown vault path")
    p_build.add_argument("-t", "--tag", required=True, help="Image reference <name[:tag]>")
    p_build.add_argument("--mode", default="hybrid_cpu", choices=["hybrid_cpu", "lexical"])
    p_build.add_argument("--dense-model", default=None, help="ONNX encoder ID or preset (minilm, arctic-xs, arctic-s, bge-small)")
    p_build.add_argument("--dense-max-tokens", type=int, default=None)
    p_build.add_argument("--no-ast", action="store_true")
    p_build.add_argument("--secret-policy", default="block", choices=["block", "redact"])
    p_build.add_argument("--no-secret-firewall", action="store_true")
    p_build.add_argument("-o", "--out", default=None, help="Optional .kvimg.tar.gz export path")
    p_build.add_argument("--store", default=None, help="Override image registry directory")

    p_imgs = sub.add_parser("images", help="List locally stored .kvimage bundles")
    p_imgs.add_argument("--store", default=None)
    p_imgs.add_argument("--json", action="store_true")

    p_insp = sub.add_parser("inspect", help="Print .kvimage manifest metadata")
    p_insp.add_argument("ref", help="Image reference <name[:tag]> or directory path")
    p_insp.add_argument("--store", default=None)

    p_ver_i = sub.add_parser("verify-image", help="Verify every SHA-256 checksum inside a .kvimage")
    p_ver_i.add_argument("ref", help="Image reference <name[:tag]> or directory path")
    p_ver_i.add_argument("--store", default=None)

    p_exp = sub.add_parser("export", help="Export a verified .kvimage to a portable .kvimg.tar.gz archive")
    p_exp.add_argument("ref")
    p_exp.add_argument("-o", "--out", required=True)
    p_exp.add_argument("--store", default=None)

    p_imp = sub.add_parser("import", help="Import & verify a .kvimg.tar.gz, directory, or URL into the local registry")
    p_imp.add_argument("source", help=".kvimg.tar.gz file, directory, or https:// URL")
    p_imp.add_argument("-t", "--tag", default=None, help="Optional target <name[:tag]> override")
    p_imp.add_argument("--no-verify", action="store_true")
    p_imp.add_argument("--store", default=None)

    p_rm = sub.add_parser("rm", help="Remove a .kvimage from the local registry")
    p_rm.add_argument("ref")
    p_rm.add_argument("--store", default=None)

    p_run = sub.add_parser("run", help="Launch kvhawk-mcp stdio server against a repo or .kvimage")
    p_run.add_argument("target", help="Repository directory or .kvimage ref/path")
    p_run.add_argument("--mount", action="append", default=[], help="Extra [namespace=]<image_ref> to pre-mount")
    p_run.add_argument("--mode", default="hybrid_cpu", choices=["auto", "lexical", "hybrid_cpu", "gpu", "mock_triton"])
    p_run.add_argument("--dense-model", default=None)
    p_run.add_argument("--dense-max-tokens", type=int, default=None)
    p_run.add_argument("--profile", default="agent", choices=["agent", "full"])
    p_run.add_argument("--admin-tools", action="store_true")
    p_run.add_argument("--no-watch", action="store_true")
    p_run.add_argument("--no-git-layers", action="store_true")
    p_run.add_argument("--no-ast", action="store_true")
    p_run.add_argument("--use-coreml", action="store_true")
    p_run.add_argument("--store", default=None)

    p_srch = sub.add_parser("search", help="One-shot hybrid + symbol graph search over a repo or .kvimage")
    p_srch.add_argument("target")
    p_srch.add_argument("query")
    p_srch.add_argument("--top-k", type=int, default=8)
    p_srch.add_argument("--no-expand-graph", action="store_true")
    p_srch.add_argument("--namespace", default=None)
    p_srch.add_argument("--mode", default="hybrid_cpu", choices=["lexical", "hybrid_cpu"])
    p_srch.add_argument("--dense-model", default=None)
    p_srch.add_argument("--store", default=None)

    p_gr = sub.add_parser("graph", help="Query AST symbol definitions and caller/callee edges")
    p_gr.add_argument("target")
    p_gr.add_argument("--symbol", default=None)
    p_gr.add_argument("--file", default=None)
    p_gr.add_argument("--direction", default="both", choices=["out", "in", "both"])
    p_gr.add_argument("--depth", type=int, default=1)
    p_gr.add_argument("--namespace", default=None)
    p_gr.add_argument("--store", default=None)

    p_imp_a = sub.add_parser("impact", help="Analyze caller/test blast radius from git diff or changed files")
    p_imp_a.add_argument("repo")
    p_imp_a.add_argument("--base", default=None)
    p_imp_a.add_argument("--depth", type=int, default=2)
    p_imp_a.add_argument("--file", action="append", default=[])

    p_ver = sub.add_parser("verify", help="Verify symbols and files against active repository state")
    p_ver.add_argument("target")
    p_ver.add_argument("--symbol", action="append", default=[])
    p_ver.add_argument("--file", action="append", default=[])
    p_ver.add_argument("--namespace", default=None)
    p_ver.add_argument("--store", default=None)

    p_dae = sub.add_parser("daemon", help="Forward flags to kvhawkd HTTP daemon")
    p_dae.add_argument("daemon_args", nargs=argparse.REMAINDER)

    args = ap.parse_args(argv)
    if args.cmd == "daemon":
        from .server import main as server_main

        sys.argv = ["kvhawkd", *(args.daemon_args or [])]
        server_main()
        return

    if args.cmd in ("build", "images", "inspect", "verify-image", "export", "import", "rm"):
        store = KVImageStore(args.store)
        if args.cmd == "build":
            from .onnx_embedder import resolve_onnx_model_spec

            _, d_max = resolve_onnx_model_spec(args.dense_model, args.dense_max_tokens)
            res = store.build_image(
                args.path,
                args.tag,
                mode=args.mode,
                dense_model=args.dense_model,
                dense_max_tokens=d_max,
                ast_chunking=not args.no_ast,
                secret_firewall=not args.no_secret_firewall,
                secret_policy=args.secret_policy,
                out_tar=args.out,
            )
            _print_json(res)
            return
        if args.cmd == "images":
            imgs = store.list_images()
            if args.json:
                _print_json({"images": imgs})
            elif not imgs:
                print("REPOSITORY\tTAG\tMODE\tFILES\tBLOCKS\tSYMBOLS\tSIZE_MB\tDIGEST")
            else:
                print("REPOSITORY\tTAG\tMODE\tFILES\tBLOCKS\tSYMBOLS\tSIZE_MB\tDIGEST")
                for im in imgs:
                    sz_mb = round(float(im.get("total_bytes", 0)) / (1024 * 1024), 2)
                    dig = str(im.get("content_sha256", ""))[:12]
                    print(f"{im.get('name')}\t{im.get('tag')}\t{im.get('mode')}\t{im.get('n_files')}\t{im.get('n_blocks')}\t{im.get('n_symbols')}\t{sz_mb}\t{dig}")
            return
        if args.cmd == "inspect":
            _print_json(store.inspect_image(args.ref))
            return
        if args.cmd == "verify-image":
            _print_json(store.verify_image(args.ref))
            return
        if args.cmd == "export":
            _print_json(store.export_image(args.ref, args.out))
            return
        if args.cmd == "import":
            _print_json(store.import_image(args.source, ref=args.tag, verify=not args.no_verify))
            return
        if args.cmd == "rm":
            _print_json(store.remove_image(args.ref))
            return

    if args.cmd == "run":
        from .mcp_server import run_stdio

        prof = "full" if args.admin_tools else args.profile
        is_dir = _is_repo_dir(args.target)
        ws = _open_workspace(
            args.target,
            mode=args.mode,
            dense_model=args.dense_model,
            dense_max_tokens=args.dense_max_tokens,
            ast_chunking=not args.no_ast,
            persist=is_dir,
            watch=is_dir and not args.no_watch,
            git_layers=is_dir and not args.no_git_layers,
            store_dir=args.store,
            mount_refs=args.mount,
            use_coreml=args.use_coreml,
        )
        try:
            sys.stderr.write(f"[kvhawk] MCP stdio profile={prof} | stats={json.dumps(ws.stats())}\n")
            run_stdio(ws, profile=prof)
        finally:
            ws.close()
        return

    if args.cmd == "search":
        ws = _open_workspace(
            args.target,
            mode=args.mode,
            dense_model=args.dense_model,
            persist=_is_repo_dir(args.target),
            store_dir=args.store,
        )
        try:
            _print_json(ws.search(args.query, top_k=args.top_k, namespace=args.namespace, expand_graph=not args.no_expand_graph))
        finally:
            ws.close()
        return

    if args.cmd == "graph":
        ws = _open_workspace(args.target, mode="lexical", persist=_is_repo_dir(args.target), store_dir=args.store)
        try:
            if args.symbol and not args.file:
                res = ws.graph_neighbors(symbol=args.symbol, direction=args.direction, depth=args.depth, namespace=args.namespace)
                if not res["seeds"]:
                    res["symbol_matches"] = ws.find_symbol(args.symbol, namespace=args.namespace)
                _print_json(res)
            else:
                _print_json(ws.graph_neighbors(symbol=args.symbol, rel_path=args.file, direction=args.direction, depth=args.depth, namespace=args.namespace))
        finally:
            ws.close()
        return

    if args.cmd == "impact":
        ws = _open_workspace(args.repo, mode="lexical", persist=True)
        try:
            _print_json(ws.impact_analysis(base_ref=args.base, changed_files=args.file or None, depth=args.depth))
        finally:
            ws.close()
        return

    if args.cmd == "verify":
        ws = _open_workspace(args.target, mode="lexical", persist=_is_repo_dir(args.target), store_dir=args.store)
        try:
            _print_json(ws.verify_citations(symbols=args.symbol or None, files=args.file or None, namespace=args.namespace))
        finally:
            ws.close()
        return


if __name__ == "__main__":
    main()
