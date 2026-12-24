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

from . import __version__
from .agent_kits import MCP_INSTRUCTIONS
from .git_layers import read_git_head_sha_pure
from .layers import compact_layer_dict
from .workspace import collect_text_files

PROTOCOL_VERSION = "2024-11-05"
MAX_READ_MANY_SPANS = 20
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)

MUTATING_MCP_TOOLS: frozenset[str] = frozenset({
    "kvhawk_index",
    "kvhawk_patch",
    "kvhawk_edit_symbol",
    "kvhawk_mount",
    "kvhawk_mount_image",
    "kvhawk_unmount",
    "kvhawk_layer_commit",
    "kvhawk_layer_load",
    "kvhawk_layer_pop",
    "kvhawk_remember",
    "kvhawk_forget",
    "kvhawk_handoff",
    "kvhawk_mount_kvlayer",
    "kvhawk_pin_block",
    "kvhawk_drop_kvlayer",
    "kvhawk_rollback_kvlayer",
    "kvhawk_page_from_kvimage",
})


def is_mutating_mcp_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> bool:
    """Return True if an MCP tool call mutates daemon/workspace/store state."""
    if tool_name in MUTATING_MCP_TOOLS:
        return True
    if tool_name == "kvhawk_pickup":
        return bool((arguments or {}).get("consume", True))
    return False

AGENT_TOOLS_SPEC = [
    {
        "name": "kvhawk_search",
        "description": "Sub-15ms hybrid code/doc search fusing BM25, ONNX INT8 embeddings, optional reranker, and 1-hop AST dependency graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Symbol, identifier, error string, or natural-language query."},
                "top_k": {"type": "integer", "default": 8},
                "namespace": {"type": "string", "description": "Optional single repo/image namespace filter (pass 'agent-logs' to search distilled AI agent episode logs)."},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "expand_graph": {"type": "boolean", "default": True, "description": "Expand top hits across 1-hop AST dependency edges."},
                "strategy": {"type": "string", "default": "auto", "enum": ["auto", "locate", "brief", "select"]},
                "path_glob": {"type": "string", "description": "Optional glob filter to include matching relative paths (e.g. 'src/**/*.py')."},
                "exclude_glob": {"type": "string", "description": "Optional glob filter to exclude matching relative paths (e.g. 'docs/**')."},
                "include_tests": {"type": "boolean", "description": "Set true to disable default mild test demotion, or false to exclude test files."},
                "ast_kind": {"type": "string", "description": "Optional AST node kind or category filter (e.g. 'function', 'class', 'struct', 'function_definition')."},
                "max_tokens": {"type": "integer", "description": "Optional hard token budget cap on the returned context_packet."},
                "rerank": {"type": "boolean", "description": "Override Stage-2 ONNX cross-encoder reranking when configured."},
                "include_text": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include verbatim context_packet text (set false for ~150-token symbol/line outline).",
                },
                "compact": {
                    "type": "boolean",
                    "default": False,
                    "description": "Alias for include_text=false: omit context_packet and return compact hit outlines.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "kvhawk_graph",
        "description": "Exact/prefix AST symbol lookup and caller/callee/import/inherits traversal (slim metadata + edges by default; include_text=true for code).",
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
        "description": "Read verbatim line spans directly from mmap / .kvimage / .kvlayer blocks with zero local checkout required.",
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
        "description": "Compute transitive callers, breaking-change warnings, risk level, and affected tests for git diff, diff_text, symbols, or changed files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_ref": {"type": "string"},
                "changed_files": {"type": "array", "items": {"type": "string"}},
                "symbols": {"type": "array", "items": {"type": "string"}, "description": "Explicit symbols to trace inbound callers and breaking impact for."},
                "diff_text": {"type": "string", "description": "Unified diff text (e.g. git diff) to parse changed files, renamed/removed defs, and signature changes."},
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
        "description": "Inspect branch/HEAD SHA, indexed counts, namespaces, watcher health, and compact .kvlayer summaries (verbose=true for raw bid lists).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "verbose": {"type": "boolean", "default": False, "description": "Include full raw layer bid/file arrays (default false for compact <80-line status)."},
            },
            "required": [],
        },
    },
]

SYSTEM1_TOOLS_SPEC = [
    {
        "name": "kvhawk_judge",
        "description": "Zero-CoT System-1 judgment engine (Bool/Choice/Score/Batch N=1..32) with calibrated probabilities, sliced lm_head, L-8 WSM hop probe signals, and bounded <=32-token .kvlayer erratum overrides.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Batch of 1..32 JudgeQuestion objects (question_id, prompt, mode, choices, scale_min, scale_max).",
                },
                "question_id": {"type": "string", "description": "Optional single-question ID when using 'prompt' shorthand."},
                "prompt": {"type": "string", "description": "Single-question prompt shorthand (alternative to 'questions')."},
                "mode": {"type": "string", "default": "bool", "enum": ["bool", "choice", "score"]},
                "choices": {"type": "array", "items": {"type": "string"}},
                "scale_min": {"type": "number", "default": 0.0},
                "scale_max": {"type": "number", "default": 1.0},
                "workspace": {"type": "string"},
                "cartridge_id": {"type": "string"},
                "tenant_id": {"type": "string"},
                "temperature": {"type": "number", "default": 1.0},
                "include_l8_probe": {"type": "boolean", "default": True},
                "erratum_mode": {"type": "string", "default": "salient", "enum": ["none", "dry", "salient"]},
                "max_erratum_tokens": {"type": "integer", "default": 32},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_emit_ref",
        "description": "Emit Gear-1 pass-by-reference zero-copy DMA block handles (<0.1ms) with tombstone exclusion and tenant isolation (omits raw prose unless include_text=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "block_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "One or more block IDs to resolve into zero-copy DMA references.",
                },
                "workspace": {"type": "string"},
                "tenant_id": {"type": "string"},
                "include_text": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include raw block prose in returned refs (default false for zero-copy pass-by-reference).",
                },
                "allow_tombstoned": {
                    "type": "boolean",
                    "default": False,
                    "description": "Allow resolving tombstoned .kvlayer blocks (default false).",
                },
            },
            "required": ["block_ids"],
        },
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
                "include_graph_stubs": {
                    "type": "boolean",
                    "default": False,
                    "description": "Attach compact zero-body signature stubs of 1-hop imported types, callees, and top callers.",
                },
                "git_recency_boost": {
                    "type": "boolean",
                    "default": True,
                    "description": "Gently boost files modified in git working tree or recent 5 commits.",
                },
                "path_glob": {"type": "string"},
                "exclude_glob": {"type": "string"},
                "include_tests": {"type": "boolean"},
                "ast_kind": {"type": "string"},
                "rerank": {"type": "boolean"},
                "compact": {
                    "type": "boolean",
                    "default": True,
                    "description": "Return compact 1-line <=140-char hit previews (default true; pass false for full chunk text).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "kvhawk_brief",
        "description": "Compile a disk-verified architectural brief (<= max_tokens) with citations, callers, invariants, edit-ready snippets, and session delta tracking.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Architectural or coding task description for Chief-of-Staff brief synthesis."},
                "max_tokens": {"type": "integer", "default": 600, "description": "Hard token budget cap for the compiled architectural brief."},
                "top_k": {"type": "integer", "default": 8, "description": "Maximum number of verified citations to include."},
                "include_snippets": {"type": "boolean", "default": True, "description": "Include top 3 edit-ready verbatim line-numbered snippets (<=25 lines each)."},
                "session_id": {"type": "string", "description": "Optional session ID to skip unchanged snippets across turns via content-hash delta tracking."},
                "upstream_local_url": {"type": "string", "description": "Optional local kvhawk up OpenAI-compatible URL to polish the 3-line summary."},
                "query": {"type": "string", "description": "Legacy query string for direct KVHawk workspace brief."},
                "page_blocks": {"type": "integer", "default": 8},
                "max_new_tokens": {"type": "integer", "default": 128},
                "namespace": {"type": "string"},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "expand_graph": {"type": "boolean", "default": False},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_read_many",
        "description": "Batch-read up to 20 verbatim file line spans or named symbols (`symbol='ClassName.method'`) in one call from mmap / .kvimage / .kvlayer blocks, returning git_head_sha and aggregated token savings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spans": {
                    "type": "array",
                    "maxItems": MAX_READ_MANY_SPANS,
                    "description": "List of 1..20 span requests ({rel_path?, symbol?, line_start?, line_end?, namespace?, namespaces?}).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "rel_path": {"type": "string", "description": "Relative file path to read (optional when 'symbol' is specified)."},
                            "symbol": {"type": "string", "description": "Optional symbol name (e.g., 'ClassName.method' or 'func_name') to resolve exact line span."},
                            "line_start": {"type": "integer", "default": 1, "description": "1-based starting line number."},
                            "line_end": {"type": "integer", "description": "Optional 1-based inclusive ending line number."},
                            "namespace": {"type": "string", "description": "Optional repo/cartridge namespace filter."},
                            "namespaces": {"type": "array", "items": {"type": "string"}},
                            "match_lines": {
                                "description": "Optional [start, end] line range to keep Tier-0 full body when detail='focused'.",
                            },
                            "match_symbols": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional symbol names to keep Tier-0 full body when detail='focused'.",
                            },
                        },
                    },
                },
                "symbol": {
                    "type": "string",
                    "description": "Direct symbol lookup (e.g., 'ClassName.method') when reading a single symbol without spans.",
                },
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Direct list of symbol names to resolve and batch-read.",
                },
                "namespace": {"type": "string", "description": "Optional default namespace when omitted on a span item."},
                "namespaces": {"type": "array", "items": {"type": "string"}},
                "detail": {
                    "type": "string",
                    "enum": ["full", "focused", "skeleton"],
                    "default": "full",
                    "description": "AST packing tier: 'full' (verbatim), 'focused' (matched full + collapsed signatures), or 'skeleton' (signatures + docstrings).",
                },
                "line_numbers": {
                    "type": "boolean",
                    "description": "Prefix lines with `L<n>: ` (defaults to True for 'focused'/'skeleton', False for 'full').",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Optional hard token budget cap across returned spans (progressively degrades overflow spans to Tier 1/2).",
                },
                "include_graph_stubs": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include compact zero-body signature stubs of 1-hop imported types, callees, and top callers.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID enabling Merkle hash unchanged-stub dedup and unified diff delta responses.",
                },
                "force_full": {
                    "type": "boolean",
                    "default": False,
                    "description": "Bypass session delta dedup and force full span bodies.",
                },
                "scrub_secrets": {
                    "type": "boolean",
                    "default": True,
                    "description": "Automatically redact outbound high-confidence secrets/tokens (default: True).",
                },
            },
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
        "name": "kvhawk_edit_symbol",
        "description": "Surgically replace, insert before/after, or delete a named symbol (`func`, `Class`, or `Class.method`) with AST syntax rollback guard and atomic write.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rel_path": {"type": "string", "description": "Relative file path to edit."},
                "symbol_name": {"type": "string", "description": "Target symbol (`func_name`, `ClassName`, or `ClassName.method_name`)."},
                "new_source": {"type": "string", "default": "", "description": "Replacement or inserted source code (omitted when mode='delete')."},
                "mode": {
                    "type": "string",
                    "enum": ["replace", "insert_after", "insert_before", "delete"],
                    "default": "replace",
                    "description": "Surgical edit operation.",
                },
                "dry_run": {"type": "boolean", "default": False, "description": "Preview diff & hashes without modifying disk."},
                "expected_sha256": {"type": "string", "description": "Optional optimistic-lock SHA-256 hash/prefix of target file before edit."},
            },
            "required": ["rel_path", "symbol_name"],
        },
    },
    {
        "name": "kvhawk_find_references",
        "description": "Find exact symbol definition(s) and cross-file word-boundary references with enclosing symbol context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol_name": {"type": "string", "description": "Symbol name (`func`, `Class`, or `Class.method`)."},
                "max_results": {"type": "integer", "default": 50, "description": "Maximum total references to return (default: 50)."},
            },
            "required": ["symbol_name"],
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
                "preserve_namespaces": {"type": "boolean", "description": "Preserve internal per-block layer namespaces if multi-layer image."},
                "load_sidecar": {"type": "boolean", "default": True, "description": "Attach bundled < 1 MiB sidecar_v1 retrieval expert if present."},
                "tenant_salt": {"type": "string", "description": "Optional HijackKV tenant isolation salt for sidecar_v1."},
            },
            "required": ["name", "image"],
        },
    },
    *SYSTEM1_TOOLS_SPEC,
]

CHIEF_OF_STAFF_TOOLS_SPEC = [
    {
        "name": "kvhawk_preflight",
        "description": "One-call preflight: auto-reads git diff HEAD (if omitted), runs impact + test selection + added-line secret scan, returns compact verdict.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "diff_text": {"type": "string", "description": "Optional unified diff text (auto-reads git diff HEAD when omitted)."},
                "changed_files": {"type": "array", "items": {"type": "string"}, "description": "Optional list of changed relative file paths."},
                "max_tests": {"type": "integer", "default": 6},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_select_tests",
        "description": "Map changed files, symbols, diff_text, and callers to ranked test targets and a ready-to-run pytest command.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "changed_files": {"type": "array", "items": {"type": "string"}},
                "symbols": {"type": "array", "items": {"type": "string"}},
                "diff_text": {"type": "string"},
                "max_tests": {"type": "integer", "default": 8},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_remember",
        "description": "Persist a durable repo invariant atomically with inline secret redaction so it survives /compact and restarts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "Repo invariant, rule, or architectural decision to persist."},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags for structured filtering."},
                "key": {"type": "string", "description": "Optional stable key to create or update."},
            },
            "required": ["fact"],
        },
    },
    {
        "name": "kvhawk_recall",
        "description": "Recall persisted institutional repo invariants matching optional query and/or tags.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": "", "description": "Optional search query over stored facts/keys/tags."},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tag filter."},
                "top_k": {"type": "integer", "default": 10},
            },
            "required": [],
        },
    },
    {
        "name": "kvhawk_forget",
        "description": "Delete a persisted repo invariant by key atomically.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Key of the stored invariant to remove."},
            },
            "required": ["key"],
        },
    },
    {
        "name": "kvhawk_handoff",
        "description": "Sign and persist a secret-scrubbed HMAC+BlockJack KVPacket handoff to another agent inbox for zero-text KV or Tier-2 brief pickup.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "from_agent": {"type": "string", "description": "Sender agent ID."},
                "to_agent": {"type": "string", "description": "Recipient agent ID."},
                "task": {"type": "string", "description": "Task description for the receiving agent."},
                "kvimage_sha": {"type": "string", "default": "", "description": "Optional .kvimage SHA-256."},
                "kvlayer_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional .kvlayer IDs."},
                "pinned_blocks": {"type": "array", "items": {"type": "integer"}, "description": "Optional pinned block IDs."},
                "model_weight_sha": {"type": "string", "default": "", "description": "Optional model weight SHA-256 for Tier-1 matching."},
                "l8_hop_b64": {"type": "string", "description": "Optional base64 L-8 hop vector."},
                "note": {"type": "string", "default": "", "description": "Optional short handoff note (secret-scrubbed)."},
            },
            "required": ["from_agent", "to_agent", "task"],
        },
    },
    {
        "name": "kvhawk_pickup",
        "description": "Verify HMAC+BlockJack handoff packets in an agent inbox; returns Tier-1 zero-text KV mount descriptors or auto-resolved Tier-2 verified briefs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Recipient agent ID whose inbox to read."},
                "agent_model_sha": {"type": "string", "default": "", "description": "Receiver model weight SHA-256 (matches Tier-1 when equal)."},
                "consume": {"type": "boolean", "default": True, "description": "Consume verified packets from inbox after pickup."},
                "include_snippets": {"type": "boolean", "default": True, "description": "Include verbatim snippets on Tier-2 brief resolution."},
                "max_tokens": {"type": "integer", "default": 500, "description": "Token budget cap for Tier-2 brief resolution."},
            },
            "required": ["agent_id"],
        },
    },
]

TOOLS_SPEC.extend(CHIEF_OF_STAFF_TOOLS_SPEC)

# Lean daily-driver surface (`--profile daily`): search -> graph -> read -> brief -> impact -> tests -> memory -> handoff.
DAILY_TOOL_NAMES: tuple[str, ...] = (
    "kvhawk_search",
    "kvhawk_graph",
    "kvhawk_find_references",
    "kvhawk_read",
    "kvhawk_read_many",
    "kvhawk_edit_symbol",
    "kvhawk_brief",
    "kvhawk_impact",
    "kvhawk_select_tests",
    "kvhawk_preflight",
    "kvhawk_remember",
    "kvhawk_recall",
    "kvhawk_handoff",
    "kvhawk_pickup",
    "kvhawk_status",
)

MCP_PROFILES: tuple[str, ...] = ("agent", "daily", "full")

MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "kvhawk_brief",
        "description": "Get an edit-ready KVHawk brief (verified citations + snippets) for a task within a token budget.",
        "arguments": [
            {"name": "query", "description": "Task, symbol, or question to brief on.", "required": True},
            {"name": "max_tokens", "description": "Token budget for the brief (default 600).", "required": False},
        ],
    },
    {
        "name": "kvhawk_impact",
        "description": "Run blast-radius + test selection for the current change before finishing a refactor.",
        "arguments": [
            {"name": "base_ref", "description": "Git ref to diff against (default HEAD).", "required": False},
        ],
    },
    {
        "name": "kvhawk_handoff",
        "description": "Package current work into a KVHawk handoff for another agent or a later session.",
        "arguments": [
            {"name": "note", "description": "Free-form note for the next agent.", "required": False},
        ],
    },
    {
        "name": "kvhawk_pickup",
        "description": "Resume work from the latest KVHawk handoff addressed to this agent.",
        "arguments": [],
    },
    {
        "name": "kvhawk_onboard",
        "description": "Map an unfamiliar repository with KVHawk (brief + graph) before touching any code.",
        "arguments": [],
    },
]


class _RPCError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)


def _est_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def _savings_dict(returned: int, baseline: int) -> dict[str, Any]:
    returned = max(0, int(returned))
    baseline = max(returned, int(baseline))
    saved = baseline - returned
    return {
        "returned_tokens_est": returned,
        "baseline_tokens_est": baseline,
        "saved_tokens_est": saved,
        "saved_pct": round(100.0 * saved / baseline, 2) if baseline > 0 else 0.0,
    }


def _build_prompt(name: str, args: dict[str, Any]) -> dict[str, Any]:
    spec = next((p for p in MCP_PROMPTS if p["name"] == name), None)
    if spec is None:
        raise _RPCError(-32602, f"Unknown prompt: {name}")
    for a in spec["arguments"]:
        if a.get("required") and not str(args.get(a["name"], "")).strip():
            raise _RPCError(-32602, f"Prompt {name!r} missing required argument {a['name']!r}")
    if name == "kvhawk_brief":
        q = str(args["query"]).strip()
        try:
            mt = int(args.get("max_tokens") or 600)
        except (TypeError, ValueError):
            raise _RPCError(-32602, "max_tokens must be an integer")
        text = (
            f"Use the KVHawk MCP tools to prepare context for this task: {q}\n"
            f"1. Call kvhawk_brief with task={json.dumps(q)} and max_tokens={mt}.\n"
            "2. If a cited symbol needs more context, call kvhawk_graph(symbol=...) for callers/callees and "
            "kvhawk_read(rel_path, line_start, line_end) for the exact span.\n"
            "3. Do not grep or read whole files first. Cite path:line for every claim."
        )
    elif name == "kvhawk_impact":
        ref = str(args.get("base_ref") or "HEAD").strip() or "HEAD"
        text = (
            f"Before finishing, check the blast radius of the current change against {ref}.\n"
            f"1. Call kvhawk_impact with base_ref={json.dumps(ref)} (or kvhawk_preflight for impact + tests at once).\n"
            "2. Call kvhawk_select_tests with the changed files and run only those tests first.\n"
            "3. Report impacted callers, selected tests, and anything you could not verify."
        )
    elif name == "kvhawk_handoff":
        note = str(args.get("note") or "").strip()
        text = (
            "Hand this work off with KVHawk.\n"
            "1. Call kvhawk_handoff with from_agent=<your agent id>, to_agent=<next agent id or 'any'>, "
            "task=<one-line goal>, and pinned_blocks for the blocks the next agent must see."
            + (f"\n2. Use this note verbatim: {note}" if note else "\n2. Include a short note: done, remaining, gotchas.")
            + "\n3. Save any durable repo invariants discovered with kvhawk_remember."
        )
    elif name == "kvhawk_pickup":
        text = (
            "Resume prior work with KVHawk.\n"
            "1. Call kvhawk_pickup with agent_id=<your agent id> to load the pending handoff.\n"
            "2. Call kvhawk_recall(query=<task keywords>) for stored repo invariants.\n"
            "3. Summarize what is done and what remains before editing; verify cited blocks with kvhawk_read."
        )
    else:  # kvhawk_onboard
        text = (
            "Map this repository with KVHawk before changing anything.\n"
            "1. Call kvhawk_status to confirm the index is ready.\n"
            "2. Call kvhawk_brief with task=\"overview of architecture, entry points, and tests\" and max_tokens=800.\n"
            "3. For the 2-3 most central symbols, call kvhawk_graph(symbol=..., depth=1).\n"
            "4. Call kvhawk_recall(query=\"invariants\") and store new durable findings with kvhawk_remember.\n"
            "Report a short map: modules, entry points, test layout, and invariants."
        )
    return {
        "description": spec["description"],
        "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
    }


KV_EDIT_TOOLS_SPEC = [
    {
        "name": "kvhawk_mount_kvlayer",
        "description": "Mount or replace a Pre-RoPE .kvlayer overlay in O(1) with zero token recomputation (preserves pinned .kvimage prefix and active tail).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layer_id": {"type": "string", "description": "Unique identifier for the .kvlayer overlay."},
                "blocks": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of KV block dicts containing block_id, text, and optional metadata.",
                },
                "metadata": {"type": "object"},
                "tenant_salt": {"type": "string", "description": "Optional HijackKV tenant isolation salt."},
                "checkpoint_id": {"type": "string", "description": "Optional explicit checkpoint identifier."},
                "scoped_checkpoint": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, checkpoint only this layer_id so rollback does not alter sibling layers.",
                },
            },
            "required": ["layer_id", "blocks"],
        },
    },
    {
        "name": "kvhawk_pin_block",
        "description": "Pin a KV block into the immutable prefix set so .kvlayer drops or rollbacks never evict it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "block_id": {"type": "string", "description": "Block ID to pin."},
                "block": {"type": "object", "description": "Optional explicit block payload if not already mounted."},
                "reason": {"type": "string", "default": "pinned"},
                "metadata": {"type": "object"},
                "tenant_salt": {"type": "string"},
            },
            "required": ["block_id"],
        },
    },
    {
        "name": "kvhawk_drop_kvlayer",
        "description": "Drop a mounted .kvlayer overlay in O(1) while preserving pinned blocks and active tail.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layer_id": {"type": "string", "description": "Mounted .kvlayer identifier to drop."},
                "tenant_salt": {"type": "string", "description": "Optional HijackKV tenant isolation salt."},
            },
            "required": ["layer_id"],
        },
    },
    {
        "name": "kvhawk_rollback_kvlayer",
        "description": "Rollback the .kvlayer overlay stack in O(1) to a prior checkpoint with recomputed_tokens == 0.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "checkpoint_id": {"type": "string", "description": "Target checkpoint identifier to restore."},
            },
            "required": ["checkpoint_id"],
        },
    },
    {
        "name": "kvhawk_page_from_kvimage",
        "description": "Page top-K Pre-RoPE blocks from a .kvimage into an overlay .kvlayer with zero recomputation and optional tenant_salt isolation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_id": {"type": "string", "description": "Registered .kvimage or workspace namespace ID."},
                "query": {"type": "string", "description": "Query used to select top-K blocks."},
                "top_k": {"type": "integer", "default": 4},
                "tenant_salt": {"type": "string"},
                "mount_as_layer": {"type": "string"},
            },
            "required": ["image_id", "query"],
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
        self.repo_path: str | None = workspace_root
        self._persist_dir: Path | None = (Path(workspace_root) / ".kvhawk") if workspace_root else None
        self.server_version: str | None = None
        self.server_commit_sha: str | None = None
        self.server_git_head_sha: str | None = None
        self.server_started_at: str | None = None
        self._hydrated_identity: bool = False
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
        out = self._req("GET", "/health")
        if isinstance(out, dict):
            self._hydrated_identity = True
            if out.get("version") is not None:
                self.server_version = str(out["version"])
            if out.get("commit_sha") is not None:
                self.server_commit_sha = str(out["commit_sha"])
            if out.get("git_head_sha"):
                self.server_git_head_sha = str(out["git_head_sha"])
            if out.get("started_at") is not None:
                self.server_started_at = str(out["started_at"])
        return out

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
        include_graph_stubs: bool = False,
        git_recency_boost: bool = True,
        compact: bool | None = None,
    ) -> dict:
        payload: dict = {"query": query, "top_k": int(top_k)}
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        if expand_graph:
            payload["expand_graph"] = True
        if include_graph_stubs:
            payload["include_graph_stubs"] = True
        if not git_recency_boost:
            payload["git_recency_boost"] = False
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
        if compact is not None:
            payload["compact"] = bool(compact)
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

    def read_many(
        self,
        spans: list[dict[str, Any]] | None = None,
        *,
        symbol: str | None = None,
        symbols: list[str] | None = None,
        namespace: str | None = None,
        namespaces: list[str] | None = None,
        detail: str = "full",
        max_tokens: int | None = None,
        include_graph_stubs: bool = False,
        session_id: str | None = None,
        force_full: bool = False,
        scrub_secrets: bool | None = None,
        line_numbers: bool | None = None,
    ) -> dict:
        payload: dict[str, Any] = {"detail": str(detail or "full")}
        if spans is not None:
            payload["spans"] = spans
        if symbol is not None:
            payload["symbol"] = symbol
        if symbols is not None:
            payload["symbols"] = list(symbols)
        if namespace is not None:
            payload["namespace"] = namespace
        if namespaces is not None:
            payload["namespaces"] = list(namespaces)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if include_graph_stubs:
            payload["include_graph_stubs"] = True
        if session_id is not None:
            payload["session_id"] = session_id
        if force_full:
            payload["force_full"] = True
        if scrub_secrets is not None:
            payload["scrub_secrets"] = bool(scrub_secrets)
        if line_numbers is not None:
            payload["line_numbers"] = bool(line_numbers)
        return self._req("POST", "/v1/read_many", payload)

    def patch_file(self, path: str) -> dict:
        return self._req("POST", "/v1/patch", {"path": path})

    def patch_content(self, path: str, content: str | None) -> dict:
        return self._req("POST", "/v1/patch", {"path": path, "content": content})

    def edit_symbol(
        self,
        rel_path: str,
        symbol_name: str,
        new_source: str = "",
        *,
        mode: str = "replace",
        dry_run: bool = False,
        expected_sha256: str | None = None,
    ) -> dict:
        payload: dict[str, Any] = {
            "rel_path": rel_path,
            "symbol_name": symbol_name,
            "new_source": new_source,
            "mode": str(mode or "replace"),
            "dry_run": bool(dry_run),
        }
        if expected_sha256 is not None:
            payload["expected_sha256"] = expected_sha256
        return self._req("POST", "/v1/edit_symbol", payload)

    def find_references(self, symbol_name: str, *, max_results: int = 50) -> dict:
        return self._req("POST", "/v1/find_references", {"symbol_name": symbol_name, "max_results": int(max_results)})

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
        include_text: bool | None = None,
        compact: bool | None = None,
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
        if include_text is not None:
            payload["include_text"] = bool(include_text)
        if compact is not None:
            payload["compact"] = bool(compact)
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

    def judge(self, payload: dict[str, Any]) -> dict:
        return self._req("POST", "/v1/judge", dict(payload))

    def resolve_dma_blocks(
        self,
        block_ids: list[int],
        *,
        workspace: str | None = None,
        tenant_id: str | None = None,
        include_text: bool = False,
        allow_tombstoned: bool = False,
    ) -> dict:
        payload: dict[str, Any] = {
            "block_ids": [int(b) for b in block_ids],
            "include_text": bool(include_text),
            "allow_tombstoned": bool(allow_tombstoned),
        }
        if workspace is not None:
            payload["workspace"] = workspace
        if tenant_id is not None:
            payload["tenant_id"] = tenant_id
        return self._req("POST", "/v1/dma/blocks", payload)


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
        self.repo_path: str | None = workspace_root
        self._persist_dir: Path | None = (Path(workspace_root) / ".kvhawk") if workspace_root else None
        self.server_version: str | None = None
        self.server_commit_sha: str | None = None
        self.server_git_head_sha: str | None = None
        self.server_started_at: str | None = None
        self._hydrated_identity: bool = False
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


def _hydrate_proxy_repo_identity(backend: Any) -> None:
    """Fetch /health on a proxy backend to populate repo_path, _persist_dir, and server skew fields."""
    if not isinstance(backend, _RemoteKVHawkClient):
        return
    backend._hydrated_identity = True
    try:
        health = backend.stats()
        if isinstance(health, dict):
            if health.get("version") is not None:
                backend.server_version = str(health["version"])
            if health.get("commit_sha") is not None:
                backend.server_commit_sha = str(health["commit_sha"])
            if health.get("git_head_sha"):
                backend.server_git_head_sha = str(health["git_head_sha"])
            if health.get("started_at") is not None:
                backend.server_started_at = str(health["started_at"])
            if health.get("repo_path"):
                rp = str(health["repo_path"])
                backend.repo_path = rp
                rp_path = Path(rp)
                backend._persist_dir = (rp_path / ".kvhawk") if rp_path.exists() else None
    except Exception:
        pass


def _shas_differ(local_sha: str | None, remote_sha: str | None) -> bool:
    if not local_sha or not remote_sha:
        return False
    a = str(local_sha).strip().lower()
    b = str(remote_sha).strip().lower()
    if not a or not b or a == "unknown" or b == "unknown":
        return False
    if a == b:
        return False
    if min(len(a), len(b)) >= 7 and (a.startswith(b) or b.startswith(a)):
        return False
    return True


def _format_skew_warning(local_sha: str, remote_sha: str) -> str:
    return (
        f"git HEAD skew: local={local_sha[:12]} != daemon={remote_sha[:12]}; "
        "line spans are recon-only - verify local file before edit."
    )


_DOGFOOD_MCP_TOOLS = frozenset({
    "kvhawk_search", "kvhawk_locate", "kvhawk_select",
    "kvhawk_brief", "kvhawk_read", "kvhawk_read_many", "kvhawk_graph", "kvhawk_impact",
    "kvhawk_edit_symbol", "kvhawk_find_references",
    "kvhawk_preflight", "kvhawk_select_tests", "kvhawk_remember", "kvhawk_recall",
    "kvhawk_forget", "kvhawk_handoff", "kvhawk_pickup",
})


class MCPServer:
    """Minimal spec-compliant MCP JSON-RPC 2.0 handler over any local or remote KVHawk backend."""

    def __init__(
        self,
        backend: Any,
        profile: str = "full",
        enable_kv_edit: bool = False,
        kv_session: Any | None = None,
        enable_system1_tools: bool = False,
        judge_engine: Any | None = None,
        dma_resolver: Any | None = None,
        enable_chief_of_staff: bool = True,
        chief_of_staff: Any | None = None,
        store_dir: str | Path | None = None,
        agent_bus: Any | None = None,
        log_dogfood: bool = True,
        dogfood_source: str = "mcp",
        session_id: str | None = None,
        read_only: bool = False,
        client_cwd: str | Path | None = None,
    ):
        self.backend = backend
        self._log_dogfood = bool(log_dogfood)
        self._dogfood_source = str(dogfood_source or "mcp")
        self._session_id = str(session_id) if session_id else os.urandom(4).hex()
        self._read_only = bool(read_only)
        self._client_cwd: Path | None = Path(client_cwd).expanduser() if client_cwd is not None else None
        self.negotiated_protocol_version: str = PROTOCOL_VERSION
        prof = str(profile or "full").strip().lower()
        self.profile = prof if prof in ("agent", "daily") else "full"
        self._savings_totals = {"calls": 0, "returned_tokens_est": 0, "baseline_tokens_est": 0}
        self.enable_kv_edit = bool(enable_kv_edit)
        self.enable_system1_tools = bool(enable_system1_tools)
        self.enable_chief_of_staff = bool(enable_chief_of_staff)
        self._kv_session = kv_session
        self._judge_engine = judge_engine
        self._dma_resolver = dma_resolver
        self._chief_of_staff = chief_of_staff
        self._agent_bus = agent_bus
        self._store_dir = Path(store_dir).expanduser().resolve() if store_dir is not None else None
        self._active_root: str | None = None
        self._fallback_session_delta: Any = None

    def _dogfood_log(self, tname: Any, targs: Any, out: Any, t0: float, err: Any) -> None:
        """Privacy-safe dogfood row for real work tools. Never raises."""
        try:
            if not self._log_dogfood or tname not in _DOGFOOD_MCP_TOOLS:
                return
            from .dogfood import log_dogfood_event

            ms = (time.perf_counter() - t0) * 1000.0
            b = self.backend
            backend_kind = "uds" if isinstance(b, _UnixMCPClient) else "remote_http" if isinstance(b, _RemoteKVHawkClient) else "local"
            repo = self._active_root or getattr(b, "repo_path", None) or getattr(b, "workspace_root", None) or "unknown"
            mode = getattr(b, "mode", None)
            mode = mode if isinstance(mode, str) and mode else "mcp"
            btoks = ftoks = hits = 0
            exts: list[str] = []
            nfiles = None
            top = None
            reranker = getattr(b, "reranker_active", None)
            if not isinstance(reranker, bool):
                reranker = None
            if isinstance(out, dict):
                sv = out.get("_kvhawk_savings")
                if isinstance(sv, dict):
                    btoks = int(sv.get("returned_tokens_est") or 0)
                    ftoks = int(sv.get("baseline_tokens_est") or 0)
                hl = out.get("hits")
                if not isinstance(hl, list):
                    if isinstance(out.get("results"), list):
                        hl = out.get("results")
                    elif isinstance(out.get("spans"), list):
                        hl = out.get("spans")
                    else:
                        hl = None
                paths: list[str] = []
                scores: list[float] = []
                if hl is not None:
                    hits = len(hl)
                    for h in hl:
                        if not isinstance(h, dict):
                            continue
                        p = h.get("file") or h.get("rel_path") or h.get("path")
                        if p and str(p) not in paths:
                            paths.append(str(p))
                        for k in ("score", "fused_score", "rerank_score"):
                            v = h.get(k)
                            if isinstance(v, (int, float)) and not isinstance(v, bool):
                                scores.append(float(v))
                                break
                if not paths:
                    for key in ("rel_path", "file", "path"):
                        if isinstance(out.get(key), str) and out[key]:
                            paths = [out[key]]
                            break
                    for key in ("files", "paths"):
                        if isinstance(out.get(key), list):
                            paths = [str(x) for x in out[key] if isinstance(x, str)]
                            break
                if paths:
                    nfiles = len(paths)
                    exts = sorted({Path(p).suffix.lower() for p in paths if Path(p).suffix})
                if hl is None and paths:
                    hits = len(paths)
                if scores:
                    top = scores[0]
                if isinstance(out.get("reranker_active"), bool):
                    reranker = out["reranker_active"]
            sid = None
            if isinstance(targs, dict) and targs.get("session_id"):
                sid = str(targs.get("session_id"))
            log_dogfood_event(
                tname[len("kvhawk_"):],
                repo,
                mode,
                ms,
                brief_toks=btoks,
                full_toks=ftoks,
                hits=hits,
                exts=exts,
                err=err,
                source=self._dogfood_source,
                backend=backend_kind,
                session_id=sid or self._session_id,
                top_score=top,
                n_files=nfiles,
                reranker_active=reranker,
            )
        except Exception:
            pass

    def _get_chief_of_staff(self) -> Any:
        if self._chief_of_staff is None:
            from .chief_of_staff import ChiefOfStaffEngine

            if isinstance(self.backend, _RemoteKVHawkClient) and not getattr(self.backend, "repo_path", None):
                _hydrate_proxy_repo_identity(self.backend)

            repo_root = (
                self._active_root
                or getattr(self.backend, "repo_path", None)
                or getattr(self.backend, "workspace_root", None)
            )
            store_dir = self._store_dir or getattr(self.backend, "_persist_dir", None)
            self._chief_of_staff = ChiefOfStaffEngine(
                workspace=self.backend,
                repo_root=repo_root,
                store_dir=store_dir,
            )
        return self._chief_of_staff

    def _get_agent_bus(self) -> Any:
        if self._agent_bus is None:
            from .kv_agent_bus import KVAgentBus

            chief = self._get_chief_of_staff()
            store_dir = (
                self._store_dir
                or getattr(chief, "store_dir", None)
                or getattr(self.backend, "_persist_dir", None)
            )
            self._agent_bus = KVAgentBus(
                store_dir=store_dir,
                workspace=self.backend,
                chief=chief,
            )
        return self._agent_bus

    def _get_kv_session(self) -> Any:
        if self._kv_session is None:
            from .kv_context_api import KVContextSession

            self._kv_session = KVContextSession(workspace=self.backend)
        return self._kv_session

    def _get_dma_resolver(self) -> Any:
        if self._dma_resolver is None:
            from .system1_judge import ZeroCopyDMABlockResolver

            self._dma_resolver = ZeroCopyDMABlockResolver(workspace=self.backend)
        return self._dma_resolver

    def _get_judge_engine(self) -> Any:
        if self._judge_engine is None:
            from .system1_judge import System1JudgeEngine

            self._judge_engine = System1JudgeEngine(
                workspace=self.backend,
                dma_resolver=self._get_dma_resolver(),
            )
        return self._judge_engine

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

    def _attach_git_skew(self, tname: str, out: Any) -> Any:
        """Attach `git_head_sha` and concise `skew_warning` when client CWD git HEAD differs from daemon."""
        if tname not in ("kvhawk_search", "kvhawk_read", "kvhawk_read_many") or not isinstance(out, dict):
            return out
        res = dict(out)
        raw_sha = res.get("git_head_sha")
        daemon_sha: str | None = str(raw_sha) if (isinstance(raw_sha, str) and raw_sha and raw_sha != "unknown") else None

        if daemon_sha is None:
            if isinstance(self.backend, _RemoteKVHawkClient):
                if (
                    not getattr(self.backend, "_hydrated_identity", False)
                    and not getattr(self.backend, "server_git_head_sha", None)
                    and not getattr(self.backend, "server_commit_sha", None)
                ):
                    _hydrate_proxy_repo_identity(self.backend)
                cand = getattr(self.backend, "server_git_head_sha", None) or getattr(self.backend, "server_commit_sha", None)
                if isinstance(cand, str) and cand and cand != "unknown":
                    daemon_sha = cand
            else:
                if hasattr(self.backend, "current_git_head_sha"):
                    try:
                        c_sha = self.backend.current_git_head_sha()
                        if isinstance(c_sha, str) and c_sha and c_sha != "unknown":
                            daemon_sha = c_sha
                    except Exception:
                        pass
                if daemon_sha is None and getattr(self.backend, "repo_path", None):
                    daemon_sha = read_git_head_sha_pure(Path(str(self.backend.repo_path)))

        res["git_head_sha"] = daemon_sha

        compare_sha = daemon_sha
        if compare_sha is None and isinstance(self.backend, _RemoteKVHawkClient):
            sc = getattr(self.backend, "server_commit_sha", None)
            if isinstance(sc, str) and sc and sc != "unknown":
                compare_sha = sc

        local_dir: Path | None = None
        if self._client_cwd is not None:
            local_dir = self._client_cwd
        elif self._active_root:
            local_dir = Path(self._active_root)
        elif isinstance(self.backend, _RemoteKVHawkClient):
            try:
                local_dir = Path.cwd()
            except OSError:
                local_dir = None
        elif getattr(self.backend, "repo_path", None):
            local_dir = Path(str(self.backend.repo_path))

        local_sha = read_git_head_sha_pure(local_dir) if local_dir is not None else None
        if _shas_differ(local_sha, compare_sha):
            res["skew_warning"] = _format_skew_warning(str(local_sha), str(compare_sha))
        return res

    def _has_mounted_namespace(self, ns_name: str) -> bool:
        try:
            if hasattr(self.backend, "list_namespaces"):
                nss = self.backend.list_namespaces()
                if isinstance(nss, (list, tuple, set)):
                    return ns_name in nss
            if hasattr(self.backend, "stats"):
                st = self.backend.stats()
                if isinstance(st, dict) and isinstance(st.get("namespaces"), list):
                    return ns_name in st["namespaces"]
        except Exception:
            return False
        return False

    def _resolve_agent_logs_dir(self) -> Path:
        from .episode_ingest import default_agent_logs_dir

        env_dir = os.environ.get("KVHAWK_AGENT_LOGS_DIR", "").strip()
        if env_dir:
            return Path(env_dir).expanduser()
        if self._store_dir is not None:
            if (self._store_dir / "episodes.jsonl").is_file() or (self._store_dir / "watermarks.json").is_file():
                return self._store_dir
            sub = self._store_dir / "agent_logs"
            if (sub / "episodes.jsonl").is_file() or (sub / "watermarks.json").is_file():
                return sub
        return default_agent_logs_dir()

    def _search_agent_logs_mcp(self, args: dict, *, compact_mode: bool) -> dict[str, Any]:
        import re as _re
        from .episode_ingest import search_episode_logs

        ep_res = search_episode_logs(
            args["query"],
            store_dir=self._resolve_agent_logs_dir(),
            agent=args.get("agent"),
            verdict=args.get("verdict"),
            host=args.get("host"),
            repo=args.get("repo"),
            top_k=int(args.get("top_k", 8)),
        )
        raw_hits = ep_res.get("hits") or []
        span_re = _re.compile(r"#L(\d+)(?:-L?(\d+))?$")

        def _parse_lines(sref: str) -> tuple[int, int]:
            m = span_re.search(sref or "")
            if not m:
                return 1, 1
            ls = int(m.group(1))
            le = int(m.group(2)) if m.group(2) else ls
            return ls, max(ls, le)

        if compact_mode:
            compact_hits = []
            for idx, h in enumerate(raw_hits):
                ls, le = _parse_lines(str(h.get("source_ref") or ""))
                ag = str(h.get("agent") or "generic")
                vd = str(h.get("verdict") or "INFO")
                eid = str(h.get("episode_id") or "")
                compact_hits.append({
                    "rank": int(h.get("rank", idx + 1)),
                    "block_id": idx + 1,
                    "episode_id": eid,
                    "agent": ag,
                    "verdict": vd,
                    "host": h.get("host", ""),
                    "repo": h.get("repo", ""),
                    "ts": h.get("ts", ""),
                    "goal": h.get("goal", ""),
                    "error_sig": h.get("error_sig", ""),
                    "source_ref": h.get("source_ref", ""),
                    "rel_path": f"cards/{ag}/{eid}.md",
                    "line_start": ls,
                    "line_end": le,
                    "symbol_name": f"{ag}:{vd}:{eid}",
                    "enclosing_scope": h.get("session_id", ""),
                    "ast_kind": "episode_card",
                    "score": h.get("score", 0.0),
                    "namespace": "agent-logs",
                })
            return {
                "query": ep_res["query"],
                "namespace": "agent-logs",
                "mode": "episode_bm25",
                "hits": compact_hits,
                "graph_dependencies": [],
                "total_episodes": ep_res["total_episodes"],
                "compression_ratio": ep_res["compression_ratio"],
                "elapsed_ms": ep_res["elapsed_ms"],
            }

        full_hits: list[dict[str, Any]] = []
        pkt_blocks: list[str] = [
            f'<kvhawk_context namespace="agent-logs" hits="{len(raw_hits)}" compression_ratio="{ep_res["compression_ratio"]}x">'
        ]
        max_toks = int(args["max_tokens"]) if args.get("max_tokens") is not None else None
        used_chars = len(pkt_blocks[0])

        for idx, h in enumerate(raw_hits):
            ls, le = _parse_lines(str(h.get("source_ref") or ""))
            ag = str(h.get("agent") or "generic")
            vd = str(h.get("verdict") or "INFO")
            eid = str(h.get("episode_id") or "")
            h_out = dict(h)
            h_out.update({
                "rank": int(h.get("rank", idx + 1)),
                "block_id": idx + 1,
                "rel_path": f"cards/{ag}/{eid}.md",
                "line_start": ls,
                "line_end": le,
                "symbol_name": f"{ag}:{vd}:{eid}",
                "enclosing_scope": h.get("session_id", ""),
                "ast_kind": "episode_card",
                "namespace": "agent-logs",
            })
            full_hits.append(h_out)

            lines = [
                f"[{h_out['rank']}] [{ag}|{vd}] id={eid} host={h.get('host', '')} repo={h.get('repo') or '-'} ts={h.get('ts', '')}",
                f"goal: {h.get('goal', '')}",
            ]
            if h.get("error_sig"):
                lines.append(f"error_sig: {h['error_sig']}")
            if h.get("files_touched"):
                lines.append(f"files: {', '.join(h['files_touched'][:8])}")
            if h.get("commands_run"):
                lines.append(f"commands: {'; '.join(h['commands_run'][:4])}")
            if h.get("summary"):
                lines.append(f"summary: {h['summary']}")
            if h.get("source_ref"):
                lines.append(f"source_ref: {h['source_ref']}")
            block_txt = "\n".join(lines)
            if max_toks is not None and idx > 0 and (used_chars + len(block_txt)) // 4 > max_toks:
                continue
            pkt_blocks.append(block_txt)
            used_chars += len(block_txt) + 1

        pkt_blocks.append("</kvhawk_context>")
        out_res: dict[str, Any] = {
            "query": ep_res["query"],
            "namespace": "agent-logs",
            "mode": "episode_bm25",
            "hits": full_hits,
            "context_packet": "\n".join(pkt_blocks),
            "graph_dependencies": [],
            "total_episodes": ep_res["total_episodes"],
            "filtered_episodes": ep_res["filtered_episodes"],
            "compression_ratio": ep_res["compression_ratio"],
            "elapsed_ms": ep_res["elapsed_ms"],
        }
        raw_b = int(ep_res.get("total_raw_bytes") or 0)
        tot_ep = max(1, int(ep_res.get("total_episodes") or 1))
        if raw_b > 0 and full_hits:
            est_raw_per_ep = max(1, (raw_b // tot_ep) // 4)
            out_res["baseline_tokens_est"] = est_raw_per_ep * len(full_hits)
        return out_res

    def _call_tool(self, name: str, args: dict) -> dict:
        out = self._call_tool_raw(name, args)
        return self._attach_git_skew(name, out)

    def _call_tool_raw(self, name: str, args: dict) -> dict:
        if name in ("kvhawk_stats", "kvhawk_status"):
            verbose = bool(args.get("verbose", False))
            try:
                out = self.backend.stats(verbose=verbose)
            except TypeError:
                out = self.backend.stats()
            if not verbose and isinstance(out, dict) and isinstance(out.get("layers"), list):
                out = dict(out)
                out["layers"] = [
                    compact_layer_dict(lyr) if isinstance(lyr, dict) else lyr
                    for lyr in out["layers"]
                ]
            return out
        if name == "kvhawk_search":
            compact_mode = bool(args.get("compact", False)) or not bool(args.get("include_text", True))
            req_ns = args.get("namespace")
            req_nss = args.get("namespaces")
            wants_agent_logs = (
                req_ns == "agent-logs"
                or (not req_ns and isinstance(req_nss, list) and req_nss == ["agent-logs"])
            )
            if wants_agent_logs and not self._has_mounted_namespace("agent-logs"):
                return self._search_agent_logs_mcp(args, compact_mode=compact_mode)
            search_kw: dict[str, Any] = {
                "top_k": int(args.get("top_k", 8)),
                "namespace": args.get("namespace"),
                "namespaces": args.get("namespaces"),
                "expand_graph": bool(args.get("expand_graph", True)),
                "strategy": str(args.get("strategy", "auto")),
                "path_glob": args.get("path_glob"),
                "exclude_glob": args.get("exclude_glob"),
                "include_tests": args.get("include_tests"),
                "ast_kind": args.get("ast_kind"),
                "max_tokens": args.get("max_tokens"),
                "rerank": args.get("rerank"),
            }
            if compact_mode:
                try:
                    res = self.backend.search(args["query"], include_text=False, **search_kw)
                except TypeError:
                    res = self.backend.search(args["query"], **search_kw)
            else:
                res = self.backend.search(args["query"], **search_kw)
            if compact_mode and isinstance(res, dict):
                raw_hits = res.get("hits") if isinstance(res.get("hits"), list) else []
                compact_hits = [
                    {
                        "rank": int(h.get("rank", idx + 1)),
                        "block_id": h.get("block_id"),
                        "rel_path": h.get("rel_path", ""),
                        "line_start": h.get("line_start"),
                        "line_end": h.get("line_end"),
                        "symbol_name": h.get("symbol_name") or "",
                        "enclosing_scope": h.get("enclosing_scope") or "",
                        "ast_kind": h.get("ast_kind") or "",
                        "score": h.get("score"),
                        "namespace": h.get("namespace") or "default",
                    }
                    if isinstance(h, dict)
                    else h
                    for idx, h in enumerate(raw_hits)
                ]
                out_compact: dict[str, Any] = {
                    "query": res.get("query", args["query"]),
                    "hits": compact_hits,
                    "graph_dependencies": list(res.get("graph_dependencies") or res.get("dependencies") or []),
                    "git_head_sha": res.get("git_head_sha"),
                }
                if res.get("related_headers"):
                    out_compact["related_headers"] = list(res["related_headers"])
                if "baseline_tokens_est" in res:
                    out_compact["_srv_baseline_tokens_est"] = res["baseline_tokens_est"]
                if "file_baseline_tokens_est" in res:
                    out_compact["_srv_file_baseline_tokens_est"] = res["file_baseline_tokens_est"]
                return out_compact
            if isinstance(res, dict) and "context_packet" in res and isinstance(res.get("hits"), list):
                slim = dict(res)
                slim["hits"] = [
                    {k: v for k, v in h.items() if k not in ("text", "file_baseline_tokens_est")}
                    if isinstance(h, dict)
                    else h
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
        if name == "kvhawk_read_many":
            raw_spans = args.get("spans")
            top_symbol = args.get("symbol")
            top_symbols = args.get("symbols")
            if (not isinstance(raw_spans, list) or not raw_spans) and not top_symbol and not top_symbols:
                raise ValueError("kvhawk_read_many requires non-empty 'spans', 'symbol', or 'symbols'.")
            default_ns = args.get("namespace")
            default_nss = args.get("namespaces")
            detail = str(args.get("detail") or "full")
            max_tokens = int(args["max_tokens"]) if args.get("max_tokens") is not None else None
            include_graph_stubs = bool(args.get("include_graph_stubs", False))
            session_id = args.get("session_id")
            force_full = bool(args.get("force_full", False))
            line_numbers = bool(args["line_numbers"]) if ("line_numbers" in args and args.get("line_numbers") is not None) else None

            if hasattr(self.backend, "read_many"):
                rm_kwargs: dict[str, Any] = {
                    "symbol": top_symbol,
                    "symbols": top_symbols,
                    "namespace": default_ns,
                    "namespaces": default_nss,
                    "detail": detail,
                    "max_tokens": max_tokens,
                    "include_graph_stubs": include_graph_stubs,
                    "session_id": session_id,
                    "force_full": force_full,
                }
                if line_numbers is not None:
                    rm_kwargs["line_numbers"] = line_numbers
                if "scrub_secrets" in args and args.get("scrub_secrets") is not None:
                    rm_kwargs["scrub_secrets"] = bool(args["scrub_secrets"])
                return self.backend.read_many(raw_spans, **rm_kwargs)

            from .ast_skeleton import estimate_tokens, pack_spans_skeleton
            from .session_delta import SessionDeltaCursor

            work_list = list(raw_spans) if isinstance(raw_spans, list) else []
            if top_symbol and not work_list:
                work_list.append({"symbol": str(top_symbol)})
            if isinstance(top_symbols, list):
                for s_i in top_symbols:
                    work_list.append({"symbol": str(s_i)})
            truncated = len(work_list) > MAX_READ_MANY_SPANS
            work_spans = work_list[:MAX_READ_MANY_SPANS]
            span_results: list[dict[str, Any]] = []
            for idx, item in enumerate(work_spans):
                if not isinstance(item, dict) or not str(item.get("rel_path") or "").strip():
                    raise ValueError(f"kvhawk_read_many spans[{idx}] must be an object with a non-empty 'rel_path'.")
                ls = int(item["line_start"]) if item.get("line_start") is not None else 1
                le = int(item["line_end"]) if item.get("line_end") is not None else None
                ns = item["namespace"] if item.get("namespace") is not None else default_ns
                nss = item["namespaces"] if item.get("namespaces") is not None else default_nss
                span_out = self.backend.read_file_span(
                    str(item["rel_path"]),
                    line_start=ls,
                    line_end=le,
                    namespace=ns,
                    namespaces=nss,
                )
                d_sp = dict(span_out) if isinstance(span_out, dict) else {"result": span_out}
                if item.get("match_lines") is not None:
                    d_sp["match_lines"] = item["match_lines"]
                if item.get("match_symbols") is not None:
                    d_sp["match_symbols"] = item["match_symbols"]
                span_results.append(d_sp)
            tokens_raw = sum(estimate_tokens(str(s.get("text") or "")) for s in span_results)
            if detail != "full" or max_tokens is not None or line_numbers is True:
                sk_out = pack_spans_skeleton(
                    span_results,
                    detail=detail,
                    max_tokens=max_tokens,
                    line_numbers=line_numbers,
                )
                span_results = sk_out["spans"]
            if session_id is not None and str(session_id).strip():
                if self._fallback_session_delta is None:
                    self._fallback_session_delta = SessionDeltaCursor()
                span_results, _dm = self._fallback_session_delta.apply(
                    str(session_id), span_results, force_full=force_full
                )
            for s in span_results:
                s.pop("match_lines", None)
                s.pop("match_symbols", None)
            tokens_packed = sum(estimate_tokens(str(s.get("text") or "")) for s in span_results)
            first_sha = next(
                (s.get("git_head_sha") for s in span_results if isinstance(s, dict) and s.get("git_head_sha")),
                None,
            )
            out_many: dict[str, Any] = {
                "spans": span_results,
                "n_spans": len(span_results),
                "git_head_sha": first_sha,
                "detail": detail,
                "tokens_raw": tokens_raw,
                "tokens_packed": tokens_packed,
                "tokens_saved": max(0, tokens_raw - tokens_packed),
            }
            if truncated:
                out_many["truncated"] = True
                out_many["requested_spans"] = len(raw_spans)
                out_many["max_spans"] = MAX_READ_MANY_SPANS
            return out_many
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
            compact_mode = bool(args.get("compact", True))
            loc_kw: dict[str, Any] = {
                "top_k": int(args.get("top_k", 8)),
                "namespace": args.get("namespace"),
                "namespaces": args.get("namespaces"),
                "expand_graph": bool(args.get("expand_graph", False)),
                "path_glob": args.get("path_glob"),
                "exclude_glob": args.get("exclude_glob"),
                "include_tests": args.get("include_tests"),
                "ast_kind": args.get("ast_kind"),
                "rerank": args.get("rerank"),
                "compact": compact_mode,
            }
            if args.get("include_graph_stubs"):
                loc_kw["include_graph_stubs"] = True
            if "git_recency_boost" in args and not bool(args.get("git_recency_boost", True)):
                loc_kw["git_recency_boost"] = False
            try:
                return self.backend.locate(args["query"], **loc_kw)
            except TypeError:
                loc_kw.pop("compact", None)
                loc_kw.pop("include_graph_stubs", None)
                loc_kw.pop("git_recency_boost", None)
                return self.backend.locate(args["query"], **loc_kw)
        if name == "kvhawk_brief":
            if args.get("task"):
                return self._get_chief_of_staff().brief(
                    task=str(args["task"]),
                    max_tokens=int(args.get("max_tokens", 600)),
                    top_k=int(args.get("top_k", 8)),
                    upstream_local_url=args.get("upstream_local_url"),
                    include_snippets=bool(args.get("include_snippets", True)),
                    session_id=args.get("session_id"),
                )
            if args.get("query"):
                return self.backend.brief(
                    args["query"],
                    page_blocks=int(args.get("page_blocks", 8)),
                    max_new_tokens=int(args.get("max_new_tokens", 128)),
                    namespace=args.get("namespace"),
                    namespaces=args.get("namespaces"),
                    expand_graph=bool(args.get("expand_graph", False)),
                )
            raise ValueError("kvhawk_brief requires 'task' (or legacy 'query')")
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
        if name == "kvhawk_edit_symbol":
            if isinstance(self.backend, _RemoteKVHawkClient):
                return self.backend.edit_symbol(
                    args["rel_path"],
                    args["symbol_name"],
                    args.get("new_source", ""),
                    mode=str(args.get("mode", "replace")),
                    dry_run=bool(args.get("dry_run", False)),
                    expected_sha256=args.get("expected_sha256"),
                )
            from .symbol_edit import edit_symbol_in_file

            root = (
                args.get("root")
                or self._active_root
                or getattr(self.backend, "repo_path", None)
                or getattr(self.backend, "workspace_root", None)
                or os.getcwd()
            )
            res = edit_symbol_in_file(
                root,
                args["rel_path"],
                args["symbol_name"],
                args.get("new_source", ""),
                mode=str(args.get("mode", "replace")),
                dry_run=bool(args.get("dry_run", False)),
                expected_sha256=args.get("expected_sha256"),
            )
            if res.get("ok") and not res.get("dry_run") and hasattr(self.backend, "patch_file"):
                try:
                    self.backend.patch_file(str(Path(root) / str(res["path"])))
                except Exception:
                    pass
            return res
        if name == "kvhawk_find_references":
            if isinstance(self.backend, _RemoteKVHawkClient):
                return self.backend.find_references(
                    args["symbol_name"],
                    max_results=int(args.get("max_results", 50)),
                )
            from .symbol_edit import find_symbol_references

            root = (
                args.get("root")
                or self._active_root
                or getattr(self.backend, "repo_path", None)
                or getattr(self.backend, "workspace_root", None)
                or os.getcwd()
            )
            return find_symbol_references(
                root,
                args["symbol_name"],
                max_results=int(args.get("max_results", 50)),
            )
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
            if args.get("base_ref") and not args.get("diff_text") and not args.get("symbols"):
                return self.backend.impact_analysis(
                    base_ref=args.get("base_ref"),
                    changed_files=args.get("changed_files"),
                    depth=int(args.get("depth", 2)),
                    max_nodes=int(args.get("max_nodes", 32)),
                    namespace=args.get("namespace"),
                    namespaces=args.get("namespaces"),
                    include_text=bool(args.get("include_text", False)),
                )
            return self._get_chief_of_staff().impact(
                symbols=args.get("symbols"),
                changed_files=args.get("changed_files"),
                diff_text=args.get("diff_text"),
            )
        if name == "kvhawk_preflight":
            return self._get_chief_of_staff().preflight(
                diff_text=args.get("diff_text"),
                changed_files=args.get("changed_files"),
                max_tests=int(args.get("max_tests", 6)),
            )
        if name == "kvhawk_select_tests":
            return self._get_chief_of_staff().select_tests(
                changed_files=args.get("changed_files"),
                symbols=args.get("symbols"),
                diff_text=args.get("diff_text"),
                max_tests=int(args.get("max_tests", 8)),
            )
        if name == "kvhawk_remember":
            return self._get_chief_of_staff().remember(
                fact=args["fact"],
                tags=args.get("tags"),
                key=args.get("key"),
            )
        if name == "kvhawk_recall":
            return self._get_chief_of_staff().recall(
                query=str(args.get("query", "")),
                tags=args.get("tags"),
                top_k=int(args.get("top_k", 10)),
            )
        if name == "kvhawk_forget":
            return self._get_chief_of_staff().forget(key=args["key"])
        if name == "kvhawk_handoff":
            return self._get_agent_bus().handoff(
                from_agent=args["from_agent"],
                to_agent=args["to_agent"],
                task=args["task"],
                kvimage_sha=str(args.get("kvimage_sha", "")),
                kvlayer_ids=args.get("kvlayer_ids"),
                pinned_blocks=args.get("pinned_blocks"),
                model_weight_sha=str(args.get("model_weight_sha", "")),
                l8_hop_b64=args.get("l8_hop_b64"),
                note=str(args.get("note", "")),
            )
        if name == "kvhawk_pickup":
            return self._get_agent_bus().pickup(
                agent_id=args["agent_id"],
                agent_model_sha=str(args.get("agent_model_sha", "")),
                consume=bool(args.get("consume", True)),
                include_snippets=bool(args.get("include_snippets", True)),
                max_tokens=int(args.get("max_tokens", 500)),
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
            kw_m: dict[str, Any] = {
                "namespace": args.get("namespace"),
                "verify": bool(args.get("verify", True)),
                "store_dir": args.get("store_dir"),
            }
            if "preserve_namespaces" in args:
                kw_m["preserve_namespaces"] = bool(args["preserve_namespaces"])
            if "load_sidecar" in args:
                kw_m["load_sidecar"] = bool(args["load_sidecar"])
            if "tenant_salt" in args:
                kw_m["tenant_salt"] = args["tenant_salt"]
            return self.backend.mount_image(args["name"], args["image"], **kw_m)
        if self.enable_kv_edit:
            if name == "kvhawk_mount_kvlayer":
                kw: dict[str, Any] = {
                    "metadata": args.get("metadata"),
                    "checkpoint_id": args.get("checkpoint_id"),
                    "scoped_checkpoint": bool(args.get("scoped_checkpoint", False)),
                }
                if "tenant_salt" in args:
                    kw["tenant_salt"] = args["tenant_salt"]
                return self._get_kv_session().mount_kvlayer(args["layer_id"], args["blocks"], **kw)
            if name == "kvhawk_pin_block":
                kw = {
                    "block": args.get("block"),
                    "reason": str(args.get("reason", "pinned")),
                    "metadata": args.get("metadata"),
                }
                if "tenant_salt" in args:
                    kw["tenant_salt"] = args["tenant_salt"]
                return self._get_kv_session().pin_block(args["block_id"], **kw)
            if name == "kvhawk_drop_kvlayer":
                kw = {}
                if "tenant_salt" in args:
                    kw["tenant_salt"] = args["tenant_salt"]
                return self._get_kv_session().drop_kvlayer(args["layer_id"], **kw)
            if name == "kvhawk_rollback_kvlayer":
                return self._get_kv_session().rollback_kvlayer(args["checkpoint_id"])
            if name == "kvhawk_page_from_kvimage":
                kw = {
                    "top_k": int(args.get("top_k", 4)),
                    "mount_as_layer": args.get("mount_as_layer"),
                }
                if "tenant_salt" in args:
                    kw["tenant_salt"] = args["tenant_salt"]
                return self._get_kv_session().page_from_kvimage(args["image_id"], args["query"], **kw)
        if self.profile == "full" or self.enable_system1_tools:
            if name == "kvhawk_judge":
                if isinstance(self.backend, _RemoteKVHawkClient):
                    return self.backend.judge(args)
                import inspect as _inspect
                from .system1_contracts import JudgeRequest

                j_req = JudgeRequest.from_dict(args)
                eng = self._get_judge_engine()
                sig_params = _inspect.signature(eng.judge_batch).parameters
                accepts_ws = "workspace" in sig_params or any(
                    p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                )
                if accepts_ws:
                    j_resp = eng.judge_batch(j_req, workspace=self.backend)
                else:
                    j_resp = eng.judge_batch(j_req)
                return j_resp.to_dict() if hasattr(j_resp, "to_dict") else dict(j_resp)
            if name == "kvhawk_emit_ref":
                raw_bids = args.get("block_ids")
                if not isinstance(raw_bids, list) or not raw_bids:
                    raise ValueError("kvhawk_emit_ref requires a non-empty 'block_ids' list")
                parsed_bids: list[int] = []
                for b in raw_bids:
                    if isinstance(b, bool) or not isinstance(b, int):
                        raise ValueError(
                            f"kvhawk_emit_ref block_ids must contain integers, got {type(b).__name__}: {b!r}"
                        )
                    parsed_bids.append(int(b))
                include_text = bool(args.get("include_text", False))
                allow_tomb = bool(args.get("allow_tombstoned", False))
                if isinstance(self.backend, _RemoteKVHawkClient):
                    return self.backend.resolve_dma_blocks(
                        parsed_bids,
                        workspace=args.get("workspace"),
                        tenant_id=args.get("tenant_id"),
                        include_text=include_text,
                        allow_tombstoned=allow_tomb,
                    )
                from .system1_contracts import DMABlockRequest

                dma_req = DMABlockRequest(
                    block_ids=tuple(parsed_bids),
                    workspace=str(args["workspace"]) if args.get("workspace") is not None else None,
                    tenant_id=str(args["tenant_id"]) if args.get("tenant_id") is not None else None,
                    include_text=include_text,
                    allow_tombstoned=allow_tomb,
                )
                dma_resp = self._get_dma_resolver().resolve(dma_req, workspace=self.backend)
                return dma_resp.to_dict() if hasattr(dma_resp, "to_dict") else dict(dma_resp)
        raise KeyError(f"Unknown tool: {name}")

    def _repo_roots(self) -> list[Path]:
        roots: list[Path] = []
        for cand in (
            self._active_root,
            getattr(self.backend, "repo_path", None),
            getattr(self.backend, "workspace_root", None),
        ):
            if cand:
                try:
                    p = Path(str(cand))
                    if p.is_dir() and p not in roots:
                        roots.append(p)
                except OSError:
                    continue
        return roots

    def _baseline_tokens_for_hits(self, hits: Any, out: dict[str, Any] | None = None) -> int:
        """Estimated tokens of reading every hit's whole file (consumes server baseline_tokens_est or disk/workspace)."""
        if isinstance(out, dict):
            srv_base = int(out.get("baseline_tokens_est") or out.get("_srv_baseline_tokens_est") or 0)
            if srv_base > 0:
                return srv_base
            fb_map = out.get("file_baseline_tokens_est") or out.get("_srv_file_baseline_tokens_est")
            if isinstance(fb_map, dict) and fb_map:
                if isinstance(hits, list) and hits:
                    seen_fb: set[str] = set()
                    acc_fb = 0
                    for h in hits:
                        rp = str(h.get("rel_path") or "") if isinstance(h, dict) else ""
                        if rp and rp not in seen_fb:
                            seen_fb.add(rp)
                            acc_fb += max(0, int(fb_map.get(rp) or 0))
                        if len(seen_fb) >= 32:
                            break
                    if acc_fb > 0:
                        return acc_fb
                else:
                    acc_all = sum(max(0, int(v or 0)) for v in fb_map.values())
                    if acc_all > 0:
                        return acc_all

        if not isinstance(hits, list):
            return 0
        rels: list[tuple[str, str | None, int]] = []
        seen_rels: set[str] = set()
        for h in hits:
            if not isinstance(h, dict):
                continue
            rp = h.get("rel_path")
            if rp and str(rp) not in seen_rels:
                seen_rels.add(str(rp))
                h_ns = str(h["namespace"]) if h.get("namespace") else None
                h_fb = max(0, int(h.get("file_baseline_tokens_est") or 0))
                rels.append((str(rp), h_ns, h_fb))
            if len(rels) >= 32:
                break

        hit_fb_sum = sum(h_fb for (_rp, _ns, h_fb) in rels)
        if hit_fb_sum > 0:
            return hit_fb_sum

        has_est_fn = hasattr(self.backend, "estimate_file_baseline_tokens")
        has_layers = bool(getattr(self.backend, "_layer_stack", None))
        roots = self._repo_roots()
        total_toks = 0
        for rp, h_ns, _h_fb in rels:
            if has_est_fn and (has_layers or not roots):
                try:
                    est_t = int(self.backend.estimate_file_baseline_tokens(rp, namespace=h_ns) or 0)
                    if est_t > 0:
                        total_toks += est_t
                        continue
                except Exception:
                    pass
            found_disk = False
            for root in roots:
                try:
                    fp = root / rp
                    if fp.is_file():
                        total_toks += (fp.stat().st_size + 3) // 4
                        found_disk = True
                        break
                except OSError:
                    continue
            if not found_disk and has_est_fn:
                try:
                    total_toks += max(0, int(self.backend.estimate_file_baseline_tokens(rp, namespace=h_ns) or 0))
                except Exception:
                    continue
        return total_toks

    def _attach_savings(self, tname: str, out: Any) -> Any:
        """Add `_kvhawk_savings` to search/brief/read/read_many/locate/select results (copy; never mutates backend objects)."""
        if (
            tname not in ("kvhawk_search", "kvhawk_brief", "kvhawk_read", "kvhawk_read_many", "kvhawk_locate", "kvhawk_select")
            or not isinstance(out, dict)
        ):
            return out
        cleaned_spans: list[Any] | None = None
        try:
            if tname == "kvhawk_read" and isinstance(out.get("text"), str):
                n_lines = max(1, int(out.get("n_lines") or 0))
                total = int(out.get("total_indexed_lines") or 0)
                returned = _est_tokens(out["text"])
                srv_base = int(out.get("baseline_tokens_est") or 0)
                if srv_base > 0:
                    baseline = srv_base
                elif hasattr(self.backend, "estimate_file_baseline_tokens") and out.get("rel_path"):
                    est_b = int(
                        self.backend.estimate_file_baseline_tokens(
                            str(out["rel_path"]),
                            namespace=out.get("namespace"),
                        )
                        or 0
                    )
                    baseline = est_b if est_b > 0 else (returned * total // n_lines if total > n_lines else returned)
                else:
                    baseline = returned * total // n_lines if total > n_lines else returned
            elif tname == "kvhawk_read_many" and isinstance(out.get("spans"), list):
                returned = 0
                file_baselines: dict[tuple[str, str], int] = {}
                file_returned: dict[tuple[str, str], int] = {}
                cleaned_spans = []
                has_est_fn = hasattr(self.backend, "estimate_file_baseline_tokens")
                for sp in out["spans"]:
                    if not isinstance(sp, dict):
                        cleaned_spans.append(sp)
                        continue
                    txt = sp.get("text") if isinstance(sp.get("text"), str) else ""
                    ret_i = _est_tokens(txt)
                    returned += ret_i
                    rp_s = str(sp.get("rel_path") or "")
                    ns_s = str(sp.get("namespace") or "")
                    fkey = (ns_s, rp_s)
                    file_returned[fkey] = file_returned.get(fkey, 0) + ret_i
                    if fkey not in file_baselines:
                        n_lines = max(1, int(sp.get("n_lines") or 0))
                        total = int(sp.get("total_indexed_lines") or 0)
                        srv_b = int(sp.get("baseline_tokens_est") or 0)
                        raw_sp_t = int(sp.get("tokens_raw") or ret_i)
                        if srv_b > 0:
                            base_i = srv_b
                        elif has_est_fn and rp_s:
                            est_b = int(
                                self.backend.estimate_file_baseline_tokens(rp_s, namespace=sp.get("namespace")) or 0
                            )
                            base_i = est_b if est_b > 0 else (raw_sp_t * total // n_lines if total > n_lines else raw_sp_t)
                        else:
                            base_i = raw_sp_t * total // n_lines if total > n_lines else raw_sp_t
                        file_baselines[fkey] = max(ret_i, base_i)
                    cleaned_spans.append(
                        {
                            k: v
                            for k, v in sp.items()
                            if k not in ("baseline_tokens_est", "file_baseline_tokens_est", "git_head_sha")
                        }
                    )
                baseline = sum(max(file_baselines[fk], file_returned.get(fk, 0)) for fk in file_baselines)
            elif tname == "kvhawk_brief" and "tokens_full_files" in out and "tokens_brief" in out:
                returned = int(out["tokens_brief"])
                baseline = int(out["tokens_full_files"])
                if baseline <= 0 or out.get("token_savings_pct") is None:
                    res = dict(out)
                    res["_kvhawk_savings"] = {
                        "returned_tokens_est": max(0, returned),
                        "baseline_tokens_est": 0,
                        "saved_tokens_est": 0,
                        "saved_pct": None,
                    }
                    return res
            else:
                out_for_ret = {
                    k: v
                    for k, v in out.items()
                    if k
                    not in (
                        "baseline_tokens_est",
                        "file_baseline_tokens_est",
                        "_srv_baseline_tokens_est",
                        "_srv_file_baseline_tokens_est",
                    )
                }
                returned = _est_tokens(json.dumps(out_for_ret, separators=(",", ":"), default=str))
                baseline = self._baseline_tokens_for_hits(out.get("hits"), out=out)
            sv = _savings_dict(returned, baseline)
        except Exception:
            return out
        tot = self._savings_totals
        tot["calls"] += 1
        tot["returned_tokens_est"] += sv["returned_tokens_est"]
        tot["baseline_tokens_est"] += sv["baseline_tokens_est"]
        res = dict(out)
        res.pop("_srv_baseline_tokens_est", None)
        res.pop("_srv_file_baseline_tokens_est", None)
        if cleaned_spans is not None:
            res["spans"] = cleaned_spans
        res["_kvhawk_savings"] = sv
        return res

    def _session_savings(self) -> dict[str, Any]:
        tot = self._savings_totals
        sv = _savings_dict(tot["returned_tokens_est"], tot["baseline_tokens_est"])
        sv["calls"] = int(tot["calls"])
        return sv

    def handle_message(self, msg: dict, *, read_only: bool = False) -> dict | None:
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications carry no id and expect no reply
        if "id" not in msg or req_id is None:
            if not isinstance(method, str) or not method.strip():
                if "id" not in msg and ("result" in msg or "error" in msg):
                    return None
                return {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request: missing method"},
                }
            if method in ("notifications/roots/list_changed", "roots/list_changed"):
                self._apply_roots_from_params(params)
            return None

        if not isinstance(method, str) or not method.strip():
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }

        try:
            if method == "initialize":
                self._apply_roots_from_params(params)
                req_pv = str(params.get("protocolVersion") or "").strip() if isinstance(params, dict) else ""
                if req_pv in SUPPORTED_PROTOCOL_VERSIONS:
                    neg_pv = req_pv
                elif req_pv:
                    neg_pv = SUPPORTED_PROTOCOL_VERSIONS[0]
                else:
                    neg_pv = PROTOCOL_VERSION
                self.negotiated_protocol_version = neg_pv
                result = {
                    "protocolVersion": neg_pv,
                    "capabilities": {"tools": {}, "prompts": {}},
                    "serverInfo": {"name": "kvhawk-mcp", "version": __version__},
                    "instructions": MCP_INSTRUCTIONS,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                if self.profile == "agent":
                    tools = list(AGENT_TOOLS_SPEC)
                    if self.enable_system1_tools:
                        tools.extend(SYSTEM1_TOOLS_SPEC)
                    if self.enable_chief_of_staff:
                        seen_names = {t["name"] for t in tools}
                        for t in TOOLS_SPEC:
                            if t["name"] in ("kvhawk_brief", "kvhawk_read_many") and t["name"] not in seen_names:
                                tools.append(t)
                                seen_names.add(t["name"])
                        for t in CHIEF_OF_STAFF_TOOLS_SPEC:
                            if t["name"] not in seen_names:
                                tools.append(t)
                                seen_names.add(t["name"])
                elif self.profile == "daily":
                    by_name = {t["name"]: t for t in TOOLS_SPEC}
                    cos_names = {t["name"] for t in CHIEF_OF_STAFF_TOOLS_SPEC}
                    tools = [
                        by_name[n]
                        for n in DAILY_TOOL_NAMES
                        if n in by_name and (self.enable_chief_of_staff or n not in cos_names or n == "kvhawk_brief")
                    ]
                else:
                    tools = list(TOOLS_SPEC)
                if self.enable_kv_edit:
                    tools.extend(KV_EDIT_TOOLS_SPEC)
                result = {"tools": tools}
            elif method == "prompts/list":
                result = {"prompts": [dict(p) for p in MCP_PROMPTS]}
            elif method == "prompts/get":
                pname = str(params.get("name", ""))
                pargs = params.get("arguments") or {}
                if not isinstance(pargs, dict):
                    raise _RPCError(-32602, "prompts/get 'arguments' must be an object")
                result = _build_prompt(pname, pargs)
            elif method == "tools/call":
                tname = str(params.get("name", ""))
                targs = params.get("arguments") or {}
                if (read_only or self._read_only) and is_mutating_mcp_tool(
                    tname, targs if isinstance(targs, dict) else None
                ):
                    raise _RPCError(
                        -32003,
                        f"Forbidden: read-only token cannot invoke mutating tool '{tname}'",
                    )
                _t0 = time.perf_counter()
                try:
                    out = self._call_tool(tname, targs)
                    out = self._attach_savings(tname, out)
                    self._dogfood_log(tname, targs, out, _t0, None)
                    if tname in ("kvhawk_status", "kvhawk_stats") and isinstance(out, dict):
                        out = dict(out)
                        out["session_savings"] = self._session_savings()
                    if (
                        tname in ("kvhawk_status", "kvhawk_stats")
                        and not bool(targs.get("verbose", False))
                        and isinstance(out, dict)
                        and isinstance(out.get("layers"), list)
                    ):
                        # Keep MCP status compact (<80 lines) by replacing raw bid/file arrays with counts
                        out = dict(out)
                        out["layers"] = [
                            compact_layer_dict(lyr) if isinstance(lyr, dict) else lyr
                            for lyr in out["layers"]
                        ]
                    search_compact = tname == "kvhawk_search" and (
                        bool(targs.get("compact", False)) or not bool(targs.get("include_text", True))
                    )
                    locate_compact = tname == "kvhawk_locate" and bool(targs.get("compact", True))
                    use_compact = (
                        (tname in ("kvhawk_graph", "kvhawk_impact") and not bool(targs.get("include_text", False)))
                        or tname == "kvhawk_preflight"
                        or search_compact
                        or locate_compact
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
                    self._dogfood_log(tname, targs, None, _t0, exc)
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
        except _RPCError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": exc.code, "message": exc.message},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }


def run_stdio(
    backend: Any,
    stdin=None,
    stdout=None,
    profile: str = "full",
    enable_kv_edit: bool = False,
    enable_system1_tools: bool = False,
    enable_chief_of_staff: bool = True,
    store_dir: str | Path | None = None,
):
    in_f = stdin or sys.stdin
    out_f = stdout or sys.stdout
    srv = MCPServer(
        backend,
        profile=profile,
        enable_kv_edit=enable_kv_edit,
        enable_system1_tools=enable_system1_tools,
        enable_chief_of_staff=enable_chief_of_staff,
        store_dir=store_dir,
    )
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
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--repo", default=None, help="Initial repository path to index (local mode)")
    ap.add_argument("--mode", default="auto", choices=["auto", "lexical", "hybrid_cpu", "gpu", "mock_triton"])
    ap.add_argument("--dense-model", default=None, help="CPU dense encoder model ID or preset (bge-small, arctic-xs, arctic-s, minilm, code, lean, lean-v2, lean-v1)")
    ap.add_argument("--dense-max-tokens", type=int, default=None, help="Max token length for CPU ONNX dense encoder")
    ap.add_argument("--dense-dim", type=int, default=None, help="Optional Matryoshka embedding dimension for CPU ONNX dense encoder (e.g., 384, 256, 128)")
    ap.add_argument("--reranker", nargs="?", const="auto", default=None, help="Optional Stage-2 / Tier-1.5 reranker (auto, minilm, bge-base, bge-m3, bge-reranker-v2-m3, ms-marco-minilm, hawk-colbert-code, hawk-colbert-lean, off)")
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
    ap.add_argument("--profile", default="agent", choices=["agent", "daily", "full"], help="MCP tool surface profile (agent: 13-tool slim default; daily: lean 12-tool daily driver; full: everything)")
    ap.add_argument("--admin-tools", action="store_true", help="Expose full admin/mutating MCP tools (shortcut for --profile full)")
    ap.add_argument("--enable-kv-edit", action="store_true", help="Opt-in: expose Pre-RoPE .kvlayer self-editing context verbs on MCP")
    ap.add_argument("--enable-system1-tools", action="store_true", help="Opt-in: expose Open System-1 kvhawk_judge and Gear-1 DMA kvhawk_emit_ref tools on MCP")
    ap.add_argument("--enable-chief-of-staff", action="store_true", help="Expose Chief-of-Staff tools on --profile agent (default: enabled)")
    ap.add_argument("--no-chief-of-staff", action="store_true", help="Opt-out for --profile agent: expose only the 5 core search/graph/read/impact/status tools")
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
        _hydrate_proxy_repo_identity(backend)
        sys.stderr.write(f"[kvhawk-mcp] UDS proxy mode ({prof}) -> {args.unix_socket}\n")
    elif args.remote_url:
        backend = _RemoteKVHawkClient(args.remote_url, api_token=api_token)
        _hydrate_proxy_repo_identity(backend)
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
            dense_dim=args.dense_dim,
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
        run_stdio(
            backend,
            profile=prof,
            enable_kv_edit=bool(args.enable_kv_edit),
            enable_system1_tools=bool(args.enable_system1_tools),
            enable_chief_of_staff=not bool(args.no_chief_of_staff),
            store_dir=args.cache_dir,
        )
    finally:
        if hasattr(backend, "close"):
            backend.close()


if __name__ == "__main__":
    main()
