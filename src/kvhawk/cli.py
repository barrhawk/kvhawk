"""Unified Docker-style CLI (`kvhawk`) for portable `.kvimage` context snapshots & live workspaces."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import __version__
from .images import KVImageStore, OCIRegistryClient, generate_signing_key
from .ops import (
    format_doctor_fix_table,
    init_mcp_config,
    pull_onnx_model,
    run_doctor,
    run_doctor_fix,
)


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
    dense_dim: int | None = None,
    ast_chunking: bool = True,
    persist: bool = False,
    watch: bool = False,
    git_layers: bool = False,
    store_dir: str | None = None,
    mount_refs: list[str] | None = None,
    use_coreml: bool = False,
    accelerator: str | None = None,
    openvino_device: str | None = None,
    require_signature: bool = False,
    key_path: str | None = None,
    reranker: str | bool | None = None,
    max_blocks: int = 50000,
):
    from .workspace import KVHawkWorkspace

    if _is_repo_dir(target):
        ws = KVHawkWorkspace(
            repo_path=target,
            mode=mode,
            dense_model=dense_model,
            dense_max_tokens=dense_max_tokens,
            dense_dim=dense_dim,
            persist=persist,
            watch=watch,
            git_layers=git_layers,
            ast_chunking=ast_chunking,
            use_coreml=use_coreml,
            accelerator=accelerator,
            openvino_device=openvino_device,
            reranker=reranker,
            max_blocks=int(max_blocks),
        )
    else:
        ws = KVHawkWorkspace(
            repo_path=None,
            mode=mode,
            dense_model=dense_model,
            dense_max_tokens=dense_max_tokens,
            dense_dim=dense_dim,
            persist=False,
            watch=False,
            git_layers=False,
            ast_chunking=ast_chunking,
            use_coreml=use_coreml,
            accelerator=accelerator,
            openvino_device=openvino_device,
            reranker=reranker,
        )
        ws.mount_image(
            "root",
            target,
            namespace="default",
            verify=True,
            store_dir=store_dir,
            require_signature=require_signature,
            key_path=key_path,
        )

    for idx, m_spec in enumerate(mount_refs or ()):
        if "=" in m_spec:
            ns_name, img_ref = m_spec.split("=", 1)
        else:
            img_ref = m_spec
            ns_name = Path(img_ref).name if Path(img_ref).exists() else img_ref.split(":", 1)[0]
        m_name = f"{ns_name}_{idx}" if ns_name == "root" else ns_name
        ws.mount_image(
            m_name,
            img_ref,
            namespace=ns_name,
            verify=True,
            store_dir=store_dir,
            require_signature=require_signature,
            key_path=key_path,
        )
    return ws


def _search_dogfood_metrics(target: Any, hits: list) -> tuple[int, int, int, float | None]:
    """Privacy-safe numbers only: (brief_toks, full_toks, n_files, top_score)."""
    paths: list[str] = []
    snippet_chars = 0
    top: float | None = None
    for h in hits:
        if not isinstance(h, dict):
            continue
        p = h.get("file") or h.get("rel_path")
        if p and str(p) not in paths:
            paths.append(str(p))
        snippet_chars += len(str(h.get("text") or h.get("snippet") or ""))
        for k in ("score", "fused_score", "rerank_score"):
            v = h.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                top = float(v) if top is None else max(top, float(v))
                break
    full_bytes = 0
    try:
        root = Path(str(target)).expanduser()
        for p in paths:
            try:
                full_bytes += (root / p).stat().st_size
            except OSError:
                pass
    except Exception:
        pass
    return snippet_chars // 4, full_bytes // 4, len(paths), top


def main(argv: list[str] | None = None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "top":
        from .top.cli import main as top_main

        rc = top_main(raw_argv[1:])
        if rc:
            raise SystemExit(rc)
        return
    if raw_argv and raw_argv[0] == "mcp":
        from .mcp_server import main as mcp_main

        sys.argv = ["kvhawk mcp", *raw_argv[1:]]
        mcp_main()
        return
    if raw_argv in (["-h"], ["--help"]):
        from .tui import render_fancy_help

        from .tui import _encode_safe
        print(_encode_safe(render_fancy_help(prog="kvhawk"), sys.stdout))
        return
    if not raw_argv:
        from .tui import run_walkthrough

        sys.exit(run_walkthrough("."))
    if raw_argv[0] == "/update":
        raw_argv[0] = "update"
    argv = raw_argv

    ap = argparse.ArgumentParser(prog="kvhawk", description="KVHawk - The Docker of AI Memory")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--skipcutscene", action="store_true", dest="top_skip", help="Zero-prompt diagnostics card (never reads stdin)")
    ap.add_argument("--democutscene", action="store_true", dest="top_demo", help="Launch the full interactive onboarding cutscene (Step 0 -> Step 3)")
    ap.add_argument("--json", action="store_true", dest="top_json", help="With --skipcutscene: JSON output")
    ap.add_argument("--persona", choices=["coding_agents", "local_llm", "kv_research"], default=None, dest="top_persona")
    ap.add_argument("--size", choices=["small", "big", "offline"], default=None, dest="top_size")
    ap.add_argument("--wire", action="store_true", dest="top_wire")
    ap.add_argument("--install-skills", action="store_true", dest="top_skills")
    sub = ap.add_subparsers(dest="cmd", required=False)
    from .cli_daily import DAILY_COMMANDS, add_daily_parsers, run_daily

    add_daily_parsers(sub)
    sub.add_parser("top", help="Launch kvhawk-top KV-Space IDE & Terminal KV-State Visualizer")
    sub.add_parser("mcp", help="Launch KVHawk stdio MCP server (alias for kvhawk-mcp)")

    p_pack = sub.add_parser("pack", help="Pack repo into a token-budgeted, secret-scrubbed prompt bundle")
    p_pack.add_argument("path", nargs="?", default=".", help="Repository or file path (default: .)")
    p_pack.add_argument("--max-tokens", type=int, default=16000, help="Maximum packed token budget (default: 16000)")
    p_pack.add_argument("--detail", default="skeleton", choices=["skeleton", "focused", "full"], help="AST packing detail tier (default: skeleton)")
    p_pack.add_argument("-o", "--out", default=None, help="Optional output file path")
    p_pack.add_argument("--copy", action="store_true", help="Copy packed context to system clipboard")
    p_pack.add_argument("--no-scrub", action="store_true", help="Disable outbound secret redaction")
    p_pack.add_argument("--json", action="store_true", help="Emit structured JSON summary + packed text")

    p_warm = sub.add_parser("warm", help="Warm .kvhawk mmap cache for a repository")
    p_warm.add_argument("path", nargs="?", default=".", help="Repository path (default: .)")
    p_warm.add_argument("--mode", default="lexical", choices=["lexical", "hybrid_cpu", "auto"])
    p_warm.add_argument("--max-blocks", type=int, default=50000)
    p_warm.add_argument("--json", action="store_true")

    p_build = sub.add_parser("build", help="Compile a directory into a portable SHA-256 verified .kvimage")
    p_build.add_argument("path", help="Source repository or markdown vault path")
    p_build.add_argument("-t", "--tag", required=True, help="Image reference <name[:tag]>")
    p_build.add_argument("--mode", default="hybrid_cpu", choices=["hybrid_cpu", "lexical"])
    p_build.add_argument("--dense-model", default=None, help="ONNX encoder ID or preset (minilm, arctic-xs, arctic-s, bge-small, code, lean, lean-v2, lean-v1)")
    p_build.add_argument("--dense-max-tokens", type=int, default=None)
    p_build.add_argument("--dense-dim", type=int, default=None, help="Optional Matryoshka embedding dimension (e.g., 384, 256, 128)")
    p_build.add_argument("--no-ast", action="store_true")
    p_build.add_argument("--use-coreml", action="store_true")
    p_build.add_argument("--accelerator", default=None, choices=["auto", "cpu", "openvino", "coreml"], help="ONNX execution accelerator (auto, cpu, openvino, coreml)")
    p_build.add_argument("--iris-xe", action="store_true", help="Shortcut for --accelerator openvino --openvino-device GPU (Intel Iris Xe FP16 ingestion)")
    p_build.add_argument("--openvino-device", default=None, help="OpenVINO device_type (GPU, GPU_FP16, HETERO:GPU,CPU, AUTO:GPU,CPU, CPU)")
    p_build.add_argument("--max-blocks", type=int, default=50000, help="Maximum chunks to index into the .kvimage (default: 50000)")
    p_build.add_argument("--secret-policy", default="block", choices=["block", "redact"])
    p_build.add_argument("--no-secret-firewall", action="store_true")
    p_build.add_argument("-o", "--out", default=None, help="Optional .kvimg.tar.gz export path")
    p_build.add_argument("--store", default=None, help="Override image registry directory")
    p_build.add_argument("--shortlist", action="store_true", help="Extract top-K AST/TLB domain/symbol tokens into shortlist.json")
    p_build.add_argument("--shortlist-k", type=int, default=1024, help="Maximum tokens in shortlist.json (default: 1024)")

    p_imgs = sub.add_parser("images", help="List locally stored .kvimage bundles")
    p_imgs.add_argument("--store", default=None)
    p_imgs.add_argument("--json", action="store_true")

    p_insp = sub.add_parser("inspect", help="Print .kvimage manifest metadata")
    p_insp.add_argument("ref", help="Image reference <name[:tag]> or directory path")
    p_insp.add_argument("--store", default=None)

    p_ver_i = sub.add_parser("verify-image", help="Verify every SHA-256 checksum and optional signature inside a .kvimage")
    p_ver_i.add_argument("ref", help="Image reference <name[:tag]> or directory path")
    p_ver_i.add_argument("--require-signature", action="store_true", help="Require a valid image_signature.json")
    p_ver_i.add_argument("--key", default=None, help="Path to verification key (or uses KVHAWK_SIGNING_KEY)")
    p_ver_i.add_argument("--store", default=None)

    try:
        _default_home = os.environ.get("KVHAWK_HOME") or str(Path.home() / ".kvhawk")
    except RuntimeError:
        _default_home = str(Path(tempfile.gettempdir()) / ".kvhawk")
    p_kg = sub.add_parser("keygen", help="Generate Ed25519 or HMAC-SHA256 signing keys for .kvimage bundles")
    p_kg.add_argument(
        "--out-dir",
        default=str(Path(_default_home) / "keys"),
        help="Directory to write signing key files",
    )
    p_kg.add_argument("--scheme", default="auto", choices=["auto", "ed25519", "hmac-sha256"])

    p_sg = sub.add_parser("sign", help="Sign a verified .kvimage bundle")
    p_sg.add_argument("ref", help="Image reference <name[:tag]> or directory path")
    p_sg.add_argument("--key", default=None, help="Path to private/HMAC signing key (or uses KVHAWK_SIGNING_KEY)")
    p_sg.add_argument("--store", default=None)

    p_pu = sub.add_parser("push", help="Push a .kvimage to a file:// or OCI Distribution v2 HTTP(S) registry")
    p_pu.add_argument("ref", help="Local image reference <name[:tag]> or directory path")
    p_pu.add_argument("registry", help="Registry URL (e.g., file:///path or https://registry.example.com)")
    p_pu.add_argument("--remote-ref", default=None, help="Optional remote repository[:tag] override")
    p_pu.add_argument("--token", default=os.environ.get("KVHAWK_REGISTRY_TOKEN"), help="Optional registry Bearer token")
    p_pu.add_argument("--store", default=None)

    p_pl = sub.add_parser("pull", help="Pull a .kvimage from a file:// or OCI Distribution v2 HTTP(S) registry")
    p_pl.add_argument("remote_ref", help="Remote <repo[:tag]>")
    p_pl.add_argument("registry", help="Registry URL (e.g., file:///path or https://registry.example.com)")
    p_pl.add_argument("-t", "--tag", default=None, help="Optional local <name[:tag]> override")
    p_pl.add_argument("--token", default=os.environ.get("KVHAWK_REGISTRY_TOKEN"), help="Optional registry Bearer token")
    p_pl.add_argument("--require-signature", action="store_true")
    p_pl.add_argument("--key", default=None, help="Path to verification key")
    p_pl.add_argument("--no-verify", action="store_true")
    p_pl.add_argument("--store", default=None)

    p_exp = sub.add_parser("export", help="Export a verified .kvimage to a portable .kvimg.tar.gz archive")
    p_exp.add_argument("ref")
    p_exp.add_argument("-o", "--out", required=True)
    p_exp.add_argument("--store", default=None)

    p_imp = sub.add_parser("import", help="Import & verify a .kvimg.tar.gz, directory, or URL into the local registry")
    p_imp.add_argument("source", help=".kvimg.tar.gz file, directory, or https:// URL")
    p_imp.add_argument("-t", "--tag", default=None, help="Optional target <name[:tag]> override")
    p_imp.add_argument("--require-signature", action="store_true")
    p_imp.add_argument("--key", default=None)
    p_imp.add_argument("--no-verify", action="store_true")
    p_imp.add_argument("--store", default=None)

    p_rm = sub.add_parser("rm", help="Remove a .kvimage from the local registry")
    p_rm.add_argument("ref")
    p_rm.add_argument("--store", default=None)

    p_doc = sub.add_parser("doctor", help="Inspect host CPU/ONNX/Tree-sitter/KVImage/UDS health")
    p_doc.add_argument("--store", default=None)
    p_doc.add_argument("--unix-socket", default=None)
    p_doc.add_argument("--cache-dir", default=None, help="ONNX cache directory to check/repair")
    p_doc.add_argument("--port", type=int, default=8420, help="Daemon port to check for collisions (default: 8420)")
    p_doc.add_argument("--mcp-root", action="append", default=None, help="Root directory to scan for stale MCP configs")
    p_doc.add_argument("--fix", action="store_true", help="Self-heal stale UDS sockets, missing cache dirs, port collisions, and stale MCP configs")
    p_doc.add_argument("--dry-run", action="store_true", help="Preview doctor --fix repairs without writing changes")
    p_doc.add_argument("--json", action="store_true")

    p_mod = sub.add_parser("model", help="Manage local ONNX INT8 embedding models")
    mod_sub = p_mod.add_subparsers(dest="model_cmd", required=True)
    p_mpull = mod_sub.add_parser("pull", help="Fetch and pin an ONNX INT8/ColBERT model preset or repo")
    p_mpull.add_argument("preset_or_id", help="Model/reranker preset (minilm, arctic-xs, arctic-s, bge-small, code, lean, lean-v2, lean-v1, bge-base, hawk-colbert-code, hawk-colbert-lean), HF ID, or local dir")
    p_mpull.add_argument("--cache-dir", default=None)

    p_init = sub.add_parser("init", help="Generate/merge slim 3-tool MCP client config files")
    p_init.add_argument("target", nargs="?", default=".", help="Target root directory or explicit .json config path")
    p_init.add_argument(
        "--client",
        action="append",
        dest="clients",
        choices=["claude", "claude_code", "claude_desktop", "cursor", "antigravity", "hermes", "codex", "opencode", "windsurf"],
        default=None,
        help="MCP client config to generate (repeatable; defaults to claude, cursor, antigravity)",
    )
    p_init.add_argument("--profile", default=None, choices=["agent", "daily", "full"], help="MCP tool profile (default: agent; daily when --skills)")
    p_init.add_argument("--daily", action="store_true", help="Shortcut for --profile daily")
    p_init.add_argument("--skills", "--install-skills", action="store_true", dest="skills", help="Also install the KVHawk agent skill/rules")
    p_init.add_argument("--skills-scope", default="project", choices=["project", "user", "both"])
    p_init.add_argument("--auto", action="store_true", help="Auto-select detected clients")
    p_init.add_argument("--project-dir", default=".", help="Project directory passed to `kvhawk run`")
    p_init.add_argument("--mode", default="hybrid_cpu", choices=["auto", "lexical", "hybrid_cpu", "gpu", "mock_triton"])
    p_init.add_argument("--dense-model", default=None, help="Optional ONNX encoder ID or preset (e.g., bge-small, code, lean, lean-v2, lean-v1)")
    p_init.add_argument("--dense-dim", type=int, default=None, help="Optional Matryoshka embedding dimension (e.g., 384, 256, 128)")
    p_init.add_argument("--resolve-python", action="store_true", help="Resolve full venv executable and absolute project path")
    p_init.add_argument("--remote-url", default=None, help="Configure MCP thin proxy targeting remote kvhawkd URL")
    p_init.add_argument("--token", default=None, help="Optional Bearer token written to remote proxy config")
    p_init.add_argument("--git-hooks", action="store_true", help="Install non-destructive post-commit/post-checkout git hooks for silent background reindexing")
    p_init.add_argument("--remove-git-hooks", action="store_true", help="Remove KVHawk-managed git hooks cleanly")
    p_init.add_argument("--write", action="store_true", help="Write/merge config files atomically")

    p_run = sub.add_parser("run", help="Launch kvhawk-mcp stdio server against a repo, .kvimage, or local UDS daemon")
    p_run.add_argument("target", nargs="?", default=".", help="Repository directory or .kvimage ref/path (defaults to '.' or MCP roots)")
    p_run.add_argument("--mount", action="append", default=[], help="Extra [namespace=]<image_ref> to pre-mount")
    p_run.add_argument("--mode", default="hybrid_cpu", choices=["auto", "lexical", "hybrid_cpu", "gpu", "mock_triton"])
    p_run.add_argument("--dense-model", default=None, help="ONNX encoder ID or preset (bge-small, arctic-xs, arctic-s, minilm, code, lean, lean-v2, lean-v1)")
    p_run.add_argument("--dense-max-tokens", type=int, default=None)
    p_run.add_argument("--dense-dim", type=int, default=None, help="Optional Matryoshka embedding dimension (e.g., 384, 256, 128)")
    p_run.add_argument("--reranker", nargs="?", const="auto", default=None, help="Optional Stage-2 / Tier-1.5 reranker (auto, minilm, bge-base, bge-m3, hawk-colbert-code, hawk-colbert-lean, off)")
    p_run.add_argument("--multi-workspace", action="store_true", help="Use roots-aware multi-workspace UDS multiplexer")
    p_run.add_argument("--profile", default="agent", choices=["agent", "daily", "full"])
    p_run.add_argument("--admin-tools", action="store_true")
    p_run.add_argument("--no-watch", action="store_true")
    p_run.add_argument("--no-git-layers", action="store_true")
    p_run.add_argument("--no-ast", action="store_true")
    p_run.add_argument("--use-coreml", action="store_true")
    p_run.add_argument("--accelerator", default=None, choices=["auto", "cpu", "openvino", "coreml"])
    p_run.add_argument("--iris-xe", action="store_true", help="Enable Intel Iris Xe OpenVINO GPU FP16 acceleration")
    p_run.add_argument("--openvino-device", default=None, help="OpenVINO device_type (GPU, HETERO:GPU,CPU, CPU)")
    p_run.add_argument("--require-signature", action="store_true")
    p_run.add_argument("--key", default=None)
    p_run.add_argument("--use-daemon", action="store_true", help="Route MCP calls through local UDS kvhawkd daemon")
    p_run.add_argument("--unix-socket", default=None, help="Override Unix domain socket path for daemon mode")
    p_run.add_argument("--token", default=os.environ.get("KVHAWK_API_TOKEN"), help="Optional Bearer token for daemon mode")
    p_run.add_argument("--store", default=None)

    p_srch = sub.add_parser("search", help="One-shot hybrid + symbol graph search over a repo, .kvimage, or UDS daemon")
    p_srch.add_argument("target")
    p_srch.add_argument("query")
    p_srch.add_argument("--top-k", type=int, default=8)
    p_srch.add_argument("--no-expand-graph", action="store_true")
    p_srch.add_argument("--namespace", default=None)
    p_srch.add_argument("--path-glob", default=None)
    p_srch.add_argument("--exclude-glob", default=None)
    p_srch.add_argument("--include-tests", action="store_true", default=None)
    p_srch.add_argument("--exclude-tests", action="store_true")
    p_srch.add_argument("--ast-kind", default=None)
    p_srch.add_argument("--max-tokens", type=int, default=None)
    p_srch.add_argument("--compact", action="store_true", help="Return compact 1-line hit previews without context_packet dumps")
    p_srch.add_argument("--reranker", nargs="?", const="auto", default=None, help="Optional Stage-2 / Tier-1.5 reranker (auto, minilm, bge-base, bge-m3, hawk-colbert-code, hawk-colbert-lean, off)")
    p_srch.add_argument("--mode", default="hybrid_cpu", choices=["lexical", "hybrid_cpu"])
    p_srch.add_argument("--dense-model", default=None, help="ONNX encoder ID or preset (bge-small, arctic-xs, arctic-s, minilm, code, lean, lean-v2, lean-v1)")
    p_srch.add_argument("--dense-dim", type=int, default=None, help="Optional Matryoshka embedding dimension (e.g., 384, 256, 128)")
    p_srch.add_argument("--accelerator", default=None, choices=["auto", "cpu", "openvino", "coreml"])
    p_srch.add_argument("--iris-xe", action="store_true")
    p_srch.add_argument("--openvino-device", default=None)
    p_srch.add_argument("--require-signature", action="store_true")
    p_srch.add_argument("--key", default=None)
    p_srch.add_argument("--use-daemon", action="store_true", help="Query via local UDS kvhawkd daemon")
    p_srch.add_argument("--unix-socket", default=None, help="Override Unix domain socket path for daemon mode")
    p_srch.add_argument("--token", default=os.environ.get("KVHAWK_API_TOKEN"), help="Optional Bearer token for daemon mode")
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

    p_dae = sub.add_parser("daemon", add_help=False, help="Forward flags to kvhawkd HTTP / UDS daemon")
    p_dae.add_argument("daemon_args", nargs=argparse.REMAINDER)

    from .demo import add_demo_arguments
    from .proxy_server import add_proxy_arguments
    from .up_gateway import add_up_gateway_arguments

    p_demo = sub.add_parser(
        "demo",
        help="60-second demo: mint+mount a repo, repeat queries, .kvlayer errata + rollback, tamper rejection (--gpu for Tier B)",
    )
    add_demo_arguments(p_demo)

    p_up = sub.add_parser(
        "up",
        help="One-command local hybrid gateway: auto-detect hardware tier, mint/watch .kvimage/.kvlayer, OpenAI HTTP + MCP server",
    )
    add_up_gateway_arguments(p_up)

    p_proxy = sub.add_parser(
        "proxy",
        help="Zero-config transparent OpenAI / Ollama / llama-server proxy with --max-ctx guardrail & live telemetry",
    )
    add_proxy_arguments(p_proxy)

    p_gbnf = sub.add_parser("gbnf", help="Gemma-4 native tool-call GBNF compiler and argument healer")
    gbnf_sub = p_gbnf.add_subparsers(dest="gbnf_cmd", required=True)
    p_gbnf_compile = gbnf_sub.add_parser("compile", help="Compile OpenAI/JSON-Schema tools JSON into Gemma-4 .gbnf grammar")
    p_gbnf_compile.add_argument("--tools", required=True, help="Path to tools schema JSON file")
    p_gbnf_compile.add_argument("--out", default=None, help="Output .gbnf file path (prints to stdout if omitted)")
    p_gbnf_compile.add_argument("--no-parallel", action="store_true", help="Disallow multiple parallel tool calls per turn")
    p_gbnf_compile.add_argument("--force-tool", action="store_true", help="Disable direct-text abstention branch")
    p_gbnf_heal = gbnf_sub.add_parser("heal", help="Parse, heal minor key/enum typos, and validate Gemma-4 tool calls")
    p_gbnf_heal.add_argument("--tools", required=True, help="Path to tools schema JSON file")
    p_gbnf_heal.add_argument("--text", required=True, help="Raw Gemma-4 tool-call text or JSON payload")
    p_gbnf_heal.add_argument("--max-edit-distance", type=int, default=2, help="Max Levenshtein distance for key/enum repair (default: 2)")
    p_gbnf_heal.add_argument("--json", action="store_true", help="Emit structured JSON result")

    args = ap.parse_args(argv)
    if args.cmd is None:
        from .tui import run_skipcutscene, run_walkthrough

        if args.top_demo:
            sys.exit(int(run_walkthrough(".", persona=args.top_persona) or 0))
        if args.top_skip or args.top_json or args.top_size or args.top_wire or args.top_skills or args.top_persona:
            sys.exit(run_skipcutscene(".", size=args.top_size, wire=args.top_wire,
                                      install_skills=args.top_skills, persona=args.top_persona,
                                      json_out=args.top_json))
        ap.error("a subcommand is required (run `kvhawk -h`)")
    if args.cmd in DAILY_COMMANDS:
        rc = run_daily(args)
        if rc:
            sys.exit(rc)
        return
    if args.cmd == "demo":
        from .demo import run_demo

        sys.exit(run_demo(args))

    if args.cmd == "up":
        from .up_gateway import run_up_gateway

        sys.exit(run_up_gateway(args))

    if args.cmd == "proxy":
        from .proxy_server import run_proxy_cli

        sys.exit(run_proxy_cli(args))

    if args.cmd == "gbnf":
        from .gemma4_gbnf import compile_gemma4_tools_to_gbnf, heal_and_validate_tool_calls

        raw_tools = json.loads(Path(args.tools).read_text(encoding="utf-8"))
        if isinstance(raw_tools, dict):
            tools_list = raw_tools["tools"] if "tools" in raw_tools else [raw_tools]
        else:
            tools_list = list(raw_tools)

        if args.gbnf_cmd == "compile":
            gbnf_txt = compile_gemma4_tools_to_gbnf(
                tools_list,
                allow_parallel=not bool(args.no_parallel),
                allow_text_abstention=not bool(args.force_tool),
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(gbnf_txt, encoding="utf-8")
                print(f"Wrote Gemma-4 GBNF grammar ({len(gbnf_txt)} bytes) -> {out_path}")
            else:
                sys.stdout.write(gbnf_txt)
            return

        if args.gbnf_cmd == "heal":
            healed, err = heal_and_validate_tool_calls(
                args.text,
                tools_list,
                max_edit_distance=int(args.max_edit_distance),
            )
            ok = err is None
            if args.json:
                _print_json({"ok": ok, "calls": healed, "error": err})
            else:
                if ok:
                    print(f"OK: healed {len(healed)} tool call(s)")
                    for c in healed:
                        print(f"  {c['name']}({json.dumps(c['arguments'])})")
                else:
                    print(f"REJECTED: {err}")
            if not ok:
                sys.exit(1)
            return

    if args.cmd == "daemon":
        from .server import main as server_main

        d_args = list(args.daemon_args or [])
        if d_args and d_args[0] == "--":
            d_args = d_args[1:]
        sys.argv = ["kvhawkd", *d_args]
        server_main()
        return

    if args.cmd == "keygen":
        _print_json(generate_signing_key(args.out_dir, scheme=args.scheme))
        return

    if args.cmd == "doctor":
        if getattr(args, "fix", False) or getattr(args, "dry_run", False):
            res = run_doctor_fix(
                store_dir=args.store,
                socket_path=args.unix_socket,
                cache_dir=getattr(args, "cache_dir", None),
                mcp_roots=getattr(args, "mcp_root", None),
                port=int(getattr(args, "port", 8420)),
                fix=bool(getattr(args, "fix", False)),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            if args.json:
                _print_json(res)
            else:
                print(format_doctor_fix_table(res))
            return
        res = run_doctor(store_dir=args.store, socket_path=args.unix_socket)
        if args.json:
            _print_json(res)
        else:
            py = res["python"]
            ort = res["onnxruntime"]
            hw = res.get("hardware", {})
            ts = res["tree_sitter"]
            st = res["image_store"]
            uds = res["uds_daemon"]
            gpu = res["optional_gpu"]
            print(f"kvhawk doctor: {'OK' if res['ok'] else 'WARN'}")
            print(f"  python: {py['version']} ({py['implementation']})")
            print(f"  onnxruntime: {ort['available']} (version={ort['version']}, providers={ort['providers']})")
            print(
                f"  hardware: recommended={hw.get('recommended_accelerator')} avx_vnni={hw.get('has_avx_vnni')} "
                f"intel_hybrid={hw.get('is_intel_hybrid')} (P={hw.get('p_cores_physical')},E={hw.get('e_cores_physical')}) "
                f"intel_igpu={hw.get('intel_igpu_detected')} render_rw={hw.get('intel_render_rw')}"
            )
            if hw.get("hint"):
                print(f"  hint: {hw['hint']}")
            print(f"  tree_sitter: {ts['available']} (language_pack={ts['language_pack_available']}, languages={ts['language_count']})")
            print(f"  image_store: {st['store_dir']} ({st['kvimage_count']} images)")
            print(f"  uds_daemon: healthy={uds.get('healthy')} socket={uds.get('socket_path')}")
            print(
                f"  gpu_imported: torch={gpu['torch_imported']} triton={gpu['triton_imported']} transformers={gpu['transformers_imported']}"
            )
        return

    if args.cmd == "model":
        if args.model_cmd == "pull":
            _print_json(pull_onnx_model(args.preset_or_id, cache_dir=args.cache_dir))
            return

    if args.cmd == "pack":
        from .pack_cmd import pack_repository
        from .tui import _encode_safe

        res = pack_repository(
            args.path,
            max_tokens=int(args.max_tokens),
            detail=args.detail,
            out_path=args.out,
            copy=bool(args.copy),
            scrub=not bool(args.no_scrub),
        )
        if args.json:
            _print_json(res)
        else:
            if not args.out:
                print(_encode_safe(res["text"], sys.stdout), end="" if res["text"].endswith("\n") else "\n")
            else:
                print(
                    _encode_safe(
                        f"Packed {res['files_included']}/{res['files_total']} files "
                        f"({res['tokens_packed']} tok, saved {res['tokens_saved']} tok, "
                        f"secrets_redacted={res['secrets_redacted']}) -> {res['out_path']}",
                        sys.stdout,
                    )
                )
            if args.copy and res.get("clipboard_message"):
                sys.stderr.write(_encode_safe(res["clipboard_message"] + "\n", sys.stderr))
        return

    if args.cmd == "warm":
        ws = _open_workspace(
            args.path,
            mode=args.mode,
            persist=_is_repo_dir(args.path),
            max_blocks=int(args.max_blocks),
        )
        try:
            st = ws.stats()
            if args.json:
                _print_json({"ok": True, "stats": st})
            else:
                print(f"Warmed {args.path} ({st.get('n_files', 0)} files, {st.get('n_blocks', 0)} blocks)")
        finally:
            ws.close()
        return

    if args.cmd == "init":
        clients = tuple(args.clients) if args.clients else ("claude", "cursor", "antigravity")
        if args.auto and not args.clients:
            from .agent_kits import detect_installed_clients
            from .ops import MCP_CLIENT_RELATIVE_PATHS

            auto = tuple(d["id"] for d in detect_installed_clients() if d["detected"] and d["id"] in MCP_CLIENT_RELATIVE_PATHS)
            clients = auto or clients
        profile = args.profile or ("daily" if (args.daily or args.skills) else "agent")
        _print_json(
            init_mcp_config(
                args.target,
                clients=clients,
                project_dir=args.project_dir,
                mode=args.mode,
                write=args.write,
                resolve_python=args.resolve_python,
                remote_url=args.remote_url,
                token=args.token,
                profile=profile,
                install_skills=args.skills,
                skills_scope=args.skills_scope,
                install_git_hooks=bool(args.git_hooks),
                remove_git_hooks=bool(args.remove_git_hooks),
                dense_model=args.dense_model,
                dense_dim=args.dense_dim,
            )
        )
        return

    if args.cmd in ("build", "images", "inspect", "verify-image", "sign", "push", "pull", "export", "import", "rm"):
        store = KVImageStore(args.store)
        if args.cmd == "build":
            from .onnx_embedder import resolve_onnx_model_spec

            _, d_max = resolve_onnx_model_spec(args.dense_model, args.dense_max_tokens)
            acc = "openvino" if args.iris_xe else args.accelerator
            ov_dev = args.openvino_device or ("GPU" if args.iris_xe else None)
            res = store.build_image(
                args.path,
                args.tag,
                mode=args.mode,
                dense_model=args.dense_model,
                dense_max_tokens=d_max,
                dense_dim=args.dense_dim,
                ast_chunking=not args.no_ast,
                secret_firewall=not args.no_secret_firewall,
                secret_policy=args.secret_policy,
                out_tar=args.out,
                use_coreml=args.use_coreml,
                accelerator=acc,
                openvino_device=ov_dev,
                max_blocks=args.max_blocks,
                shortlist=bool(getattr(args, "shortlist", False)),
                shortlist_k=int(getattr(args, "shortlist_k", 1024)),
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
            _print_json(
                store.verify_image(
                    args.ref,
                    key_path=args.key,
                    require_signature=args.require_signature,
                )
            )
            return
        if args.cmd == "sign":
            _print_json(store.sign_image(args.ref, key_path=args.key))
            return
        if args.cmd == "push":
            client = OCIRegistryClient(args.registry, token=args.token, store=store)
            _print_json(client.push_image(args.ref, remote_ref=args.remote_ref))
            return
        if args.cmd == "pull":
            client = OCIRegistryClient(args.registry, token=args.token, store=store)
            _print_json(
                client.pull_image(
                    args.remote_ref,
                    local_ref=args.tag,
                    verify=not args.no_verify,
                    require_signature=args.require_signature,
                    key_path=args.key,
                )
            )
            return
        if args.cmd == "export":
            _print_json(store.export_image(args.ref, args.out))
            return
        if args.cmd == "import":
            _print_json(
                store.import_image(
                    args.source,
                    ref=args.tag,
                    verify=not args.no_verify,
                    key_path=args.key,
                    require_signature=args.require_signature,
                )
            )
            return
        if args.cmd == "rm":
            _print_json(store.remove_image(args.ref))
            return

    if args.cmd == "run":
        from .mcp_server import _UnixMCPClient, _hydrate_proxy_repo_identity, run_stdio

        prof = "full" if args.admin_tools else args.profile
        acc = "openvino" if args.iris_xe else args.accelerator
        ov_dev = args.openvino_device or ("GPU" if args.iris_xe else None)
        if args.use_daemon or args.unix_socket or args.multi_workspace:
            from .local_daemon import DEFAULT_SOCKET_PATH, ensure_local_daemon

            sock_p = Path(args.unix_socket) if args.unix_socket else DEFAULT_SOCKET_PATH
            if args.use_daemon or args.multi_workspace:
                ensure_local_daemon(
                    socket_path=sock_p,
                    repo_path=args.target if _is_repo_dir(args.target) else None,
                    mode=args.mode,
                    dense_model=args.dense_model,
                    dense_dim=args.dense_dim,
                    api_token=args.token,
                    persist=True,
                    watch=not args.no_watch,
                    git_layers=not args.no_git_layers,
                    prewarm=(args.dense_model != "hash_int8_test"),
                    accelerator=acc,
                    openvino_device=ov_dev,
                    reranker=args.reranker,
                    multi_workspace=args.multi_workspace,
                )
            backend = _UnixMCPClient(
                sock_p,
                api_token=args.token,
                workspace_root=(str(Path(args.target).resolve()) if (args.multi_workspace and _is_repo_dir(args.target)) else None),
            )
            _hydrate_proxy_repo_identity(backend)
            sys.stderr.write(f"[kvhawk] MCP stdio UDS proxy profile={prof} -> {sock_p}\n")
            run_stdio(backend, profile=prof)
            return

        is_dir = _is_repo_dir(args.target)
        ws = _open_workspace(
            args.target,
            mode=args.mode,
            dense_model=args.dense_model,
            dense_max_tokens=args.dense_max_tokens,
            dense_dim=args.dense_dim,
            ast_chunking=not args.no_ast,
            persist=is_dir,
            watch=is_dir and not args.no_watch,
            git_layers=is_dir and not args.no_git_layers,
            store_dir=args.store,
            mount_refs=args.mount,
            use_coreml=args.use_coreml,
            accelerator=acc,
            openvino_device=ov_dev,
            require_signature=args.require_signature,
            key_path=args.key,
            reranker=args.reranker,
        )
        try:
            sys.stderr.write(f"[kvhawk] MCP stdio profile={prof} | stats={json.dumps(ws.stats())}\n")
            run_stdio(ws, profile=prof)
        finally:
            ws.close()
        return

    if args.cmd == "search":
        acc = "openvino" if args.iris_xe else args.accelerator
        ov_dev = args.openvino_device or ("GPU" if args.iris_xe else None)
        if args.use_daemon or args.unix_socket:
            from .local_daemon import DEFAULT_SOCKET_PATH, UnixSocketKVHawkClient, ensure_local_daemon

            sock_p = Path(args.unix_socket) if args.unix_socket else DEFAULT_SOCKET_PATH
            tok = args.token or os.environ.get("KVHAWK_READ_TOKEN")
            if args.use_daemon:
                is_repo_target = _is_repo_dir(args.target)
                ensure_local_daemon(
                    socket_path=sock_p,
                    repo_path=args.target if is_repo_target else None,
                    mode=args.mode,
                    dense_model=args.dense_model,
                    dense_dim=args.dense_dim,
                    api_token=args.token,
                    read_token=os.environ.get("KVHAWK_READ_TOKEN"),
                    persist=True,
                    watch=is_repo_target,
                    git_layers=is_repo_target,
                    prewarm=(args.dense_model != "hash_int8_test"),
                    accelerator=acc,
                    openvino_device=ov_dev,
                    reranker=args.reranker,
                )
            client = UnixSocketKVHawkClient(sock_p, token=tok)
            inc_tests = False if args.exclude_tests else args.include_tests
            payload: dict[str, Any] = {
                "query": args.query,
                "top_k": int(args.top_k),
                "expand_graph": not args.no_expand_graph,
            }
            if args.namespace is not None:
                payload["namespace"] = args.namespace
            if args.path_glob is not None:
                payload["path_glob"] = args.path_glob
            if args.exclude_glob is not None:
                payload["exclude_glob"] = args.exclude_glob
            if inc_tests is not None:
                payload["include_tests"] = inc_tests
            if args.ast_kind is not None:
                payload["ast_kind"] = args.ast_kind
            if args.max_tokens is not None:
                payload["max_tokens"] = args.max_tokens
            if args.compact:
                payload["compact"] = True
            if args.reranker is not None:
                payload["reranker"] = args.reranker
            _print_json(client.request("POST", "/v1/search", payload))
            return

        inc_tests = False if args.exclude_tests else args.include_tests
        ws = _open_workspace(
            args.target,
            mode=args.mode,
            dense_model=args.dense_model,
            dense_dim=args.dense_dim,
            persist=_is_repo_dir(args.target),
            store_dir=args.store,
            accelerator=acc,
            openvino_device=ov_dev,
            require_signature=args.require_signature,
            key_path=args.key,
            reranker=args.reranker,
        )
        try:
            import time as _time
            from .dogfood import log_dogfood_event

            _t0 = _time.perf_counter()
            if args.namespace == "agent-logs" and "agent-logs" not in ws.list_namespaces():
                from .episode_ingest import search_episode_logs

                sres = search_episode_logs(args.query, store_dir=args.store, top_k=args.top_k)
            else:
                sres = ws.search(
                    args.query,
                    top_k=args.top_k,
                    namespace=args.namespace,
                    expand_graph=not args.no_expand_graph,
                    path_glob=args.path_glob,
                    exclude_glob=args.exclude_glob,
                    include_tests=inc_tests,
                    ast_kind=args.ast_kind,
                    max_tokens=args.max_tokens,
                    compact=bool(args.compact),
                )
            _hits = sres.get("hits") or [] if isinstance(sres, dict) else []
            _exts = sorted({Path(str(h.get("file") or h.get("rel_path"))).suffix.lower() for h in _hits if isinstance(h, dict) and (h.get("file") or h.get("rel_path"))})
            if _is_repo_dir(args.target):
                _bt, _ft, _nf, _ts = _search_dogfood_metrics(args.target, _hits)
                log_dogfood_event("search", args.target, args.mode, (_time.perf_counter() - _t0) * 1000.0, brief_toks=_bt, full_toks=_ft, hits=len(_hits), exts=[e for e in _exts if e], n_files=_nf, top_score=_ts, source="cli")
            _print_json(sres)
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
        import time as _time
        from .dogfood import log_dogfood_event

        ws = _open_workspace(args.repo, mode="lexical", persist=True)
        try:
            _t0 = _time.perf_counter()
            ires = ws.impact_analysis(base_ref=args.base, changed_files=args.file or None, depth=args.depth)
            _imp = (ires.get("impacted_files") or ires.get("changed_files") or []) if isinstance(ires, dict) else []
            _exts = sorted({Path(str(x)).suffix.lower() for x in _imp if isinstance(x, str) and Path(x).suffix})
            if _is_repo_dir(args.repo):
                log_dogfood_event("impact", args.repo, "lexical", (_time.perf_counter() - _t0) * 1000.0, hits=len(_imp), exts=_exts)
            _print_json(ires)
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
