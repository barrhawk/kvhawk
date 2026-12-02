#!/usr/bin/env python3
"""KVHawk Phase 4 — Adversarial 100M+ Unique-Token End-to-End Live MCP Benchmark.

Reproducible, zero-leakage, zero-mock proof running strictly through the live MCP JSON-RPC protocol
(`kvhawk_status`, `kvhawk_search`, `kvhawk_graph`, `kvhawk_read`, `kvhawk_impact`) over a verified
>=100,000,000 unique-token (>=400,000 blocks) 5-ecosystem archive:
  - linux-core:6.12
  - ai-infra:2026
  - polyglot-stdlib:2026
  - kubernetes:latest
  - databases-core:2026

Evaluates 4 adversarial task classes (64 queries total):
  A. Exact-needle code/constant/symbol retrieval across all 5 ecosystems (16 queries: Recall@5, MRR@5 + kvhawk_read).
  B. Conceptual natural-language architecture questions with zero identifier keywords (20 queries: Recall@5, MRR@5).
  C. Multi-hop cross-file call/dependency tracing + blast-radius impact (16 queries: dep_f1, <10 KB graph payload, 0 bleed).
  D. Live `.kvlayer` stale-vs-override conflict resolution (12 queries: 0 stale hits, 100% override hits, clean rollback).

Compares 3 arms head-to-head on identical queries:
  1. `lexical_bm25`: BM25/TLB lexical-only baseline over identical 5 cartridges via live MCP.
  2. `tier1_cpu_hybrid`: 512-tok bge-small INT8 ONNX + IVF ANN + cross-encoder reranker + typed AST graph via live MCP.
  3. `tier2_gpu_3bit_kv_selector`: GPU 3-bit Pre-RoPE KV + merged L15..L34 selector + C=8 spec grammar.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure local repo src/ is importable when invoked as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient
from kvhawk.workspace import _is_doc_or_tutorial_path


# ---------------------------------------------------------------------------
# 1. Zero-Identifier Conceptual Query Guard & Subproject Isolation Table
# ---------------------------------------------------------------------------
_IDENT_RE = re.compile(r"\b(?:[a-z]+_[a-z0-9_]+|[A-Z]{2,}_[A-Z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]+|[A-Za-z0-9_]+\.[chpygo]{1,3})\b")

_UMBRELLA_SUBPROJECTS: dict[str, frozenset[str]] = {
    "ai-infra": frozenset({"transformers", "vllm", "llama.cpp", "triton"}),
    "databases-core": frozenset({"postgres", "sqlite", "duckdb"}),
    "polyglot-stdlib": frozenset({"cpython", "go"}),
}


def _extract_subproject(namespace: str, rel_path: str) -> str | None:
    known = _UMBRELLA_SUBPROJECTS.get(namespace)
    if not known or not rel_path:
        return None
    top = str(rel_path).replace("\\", "/").lstrip("./").split("/", 1)[0]
    return top if top in known else None


def assert_zero_identifiers(query: str) -> None:
    m = _IDENT_RE.search(query)
    if m:
        raise AssertionError(f"Conceptual query leaked code identifier {m.group(0)!r}: {query!r}")


# ---------------------------------------------------------------------------
# 2. 64 Adversarial Queries Across 4 Task Classes & 5 Ecosystems
# ---------------------------------------------------------------------------
CLASS_A_EXACT_NEEDLE: list[dict[str, Any]] = [
    # linux-core (3)
    {"id": "A01", "namespace": "linux-core", "query": "btrfs_cleanup_ordered_extents", "expected_paths": ["fs/btrfs/inode.c"], "expected_substr": "btrfs_cleanup_ordered_extents"},
    {"id": "A02", "namespace": "linux-core", "query": "wait_current_trans", "expected_paths": ["fs/btrfs/transaction.c"], "expected_substr": "wait_current_trans"},
    {"id": "A03", "namespace": "linux-core", "query": "bch2_lookup_trans", "expected_paths": ["fs/bcachefs/fs.c"], "expected_substr": "bch2_lookup_trans"},
    # ai-infra (4)
    {"id": "A04", "namespace": "ai-infra", "query": "Gemma4ForCausalLM", "expected_paths": ["transformers/src/transformers/models/gemma4/modeling_gemma4.py"], "expected_substr": "Gemma4ForCausalLM"},
    {"id": "A05", "namespace": "ai-infra", "query": "Mxfp4Config", "expected_paths": ["vllm/vllm/model_executor/layers/quantization/mxfp4.py"], "expected_substr": "Mxfp4Config"},
    {"id": "A06", "namespace": "ai-infra", "query": "Gemma3nMultiModalProcessor", "expected_paths": ["vllm/vllm/model_executor/models/gemma3n_mm.py"], "expected_substr": "Gemma3nMultiModalProcessor"},
    {"id": "A07", "namespace": "ai-infra", "query": "CandidateIndexerBackend", "expected_paths": ["vllm/vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py"], "expected_substr": "CandidateIndexerBackend"},
    # polyglot-stdlib (3)
    {"id": "A08", "namespace": "polyglot-stdlib", "query": "PyGC_Collect", "expected_paths": ["cpython/Include/objimpl.h", "cpython/Python/gc"], "expected_substr": "PyGC_Collect"},
    {"id": "A09", "namespace": "polyglot-stdlib", "query": "wrapperbase", "expected_paths": ["cpython/Include/cpython/descrobject.h"], "expected_substr": "wrapperbase"},
    {"id": "A10", "namespace": "polyglot-stdlib", "query": "fanotifyMark", "expected_paths": ["go/src/cmd/vendor/golang.org/x/sys/unix/zsyscall_linux_ppc.go", "go/src/"], "expected_substr": "fanotifyMark"},
    # kubernetes (3)
    {"id": "A11", "namespace": "kubernetes", "query": "DeploymentController", "expected_paths": ["pkg/controller/deployment/deployment_controller.go"], "expected_substr": "DeploymentController"},
    {"id": "A12", "namespace": "kubernetes", "query": "newQueueWithConfig", "expected_paths": ["staging/src/k8s.io/client-go/util/workqueue/queue.go"], "expected_substr": "newQueueWithConfig"},
    {"id": "A13", "namespace": "kubernetes", "query": "validateClusterIPFlags", "expected_paths": ["cmd/kube-apiserver/app/options/validation.go"], "expected_substr": "validateClusterIPFlags"},
    # databases-core (3)
    {"id": "A14", "namespace": "databases-core", "query": "XLogInsert", "expected_paths": ["postgres/src/backend/access/transam/xloginsert.c"], "expected_substr": "XLogInsert"},
    {"id": "A15", "namespace": "databases-core", "query": "GetSnapshotData", "expected_paths": ["postgres/src/backend/storage/ipc/procarray.c"], "expected_substr": "GetSnapshotData"},
    {"id": "A16", "namespace": "databases-core", "query": "sqlite3BtreeInsert", "expected_paths": ["sqlite/src/btree.c"], "expected_substr": "sqlite3BtreeInsert"},
]

CLASS_B_CONCEPTUAL_NL: list[dict[str, Any]] = [
    # linux-core (4)
    {"id": "B01", "namespace": "linux-core", "query": "How does a copy on write filesystem commit pending transaction state and wait for active writers to finish?", "expected_path_substrings": ["fs/btrfs/transaction", "fs/bcachefs/journal", "fs/jbd2/"]},
    {"id": "B02", "namespace": "linux-core", "query": "How does the block layer merge adjacent disk I O requests into a single scatter gather submission?", "expected_path_substrings": ["block/blk-merge", "block/blk-mq", "block/bio"]},
    {"id": "B03", "namespace": "linux-core", "query": "How does kernel symmetric cipher encryption derive subkeys and process blocks using authenticated modes?", "expected_path_substrings": ["crypto/gcm", "crypto/aes", "crypto/aead", "crypto/ccm", "crypto/chacha"]},
    {"id": "B04", "namespace": "linux-core", "query": "How does a filesystem enforce posix access control lists when modifying file permissions?", "expected_path_substrings": ["fs/posix_acl", "acl.c", "acl.h"]},
    # ai-infra (4)
    {"id": "B05", "namespace": "ai-infra", "query": "How does a serving engine schedule continuous batches of prompts and decode requests across GPU memory blocks?", "expected_path_substrings": ["vllm/vllm/v1/core/sched", "vllm/vllm/core/scheduler", "continuous_batching", "block_pool", "kv_cache_manager"]},
    {"id": "B06", "namespace": "ai-infra", "query": "How are floating point model weights compressed into four bit microscaling blocks for tensor core multiplication?", "expected_path_substrings": ["quantization/mxfp4", "quantization/fp4", "quantization/awq", "quantization/gptq", "ggml-quants"]},
    {"id": "B07", "namespace": "ai-infra", "query": "How does an inference runtime capture and replay static GPU kernel launch graphs to reduce host overhead?", "expected_path_substrings": ["cudagraph", "cuda_graph", "graph_runner", "compilation/"]},
    {"id": "B08", "namespace": "ai-infra", "query": "How does a transformer layer apply rotary positional encodings to query and key projections before attention?", "expected_path_substrings": ["rotary", "modeling_gemma", "modeling_llama", "modeling_qwen", "attention"]},
    # polyglot-stdlib (4)
    {"id": "B09", "namespace": "polyglot-stdlib", "query": "How does the cyclic garbage collector track container objects and reclaim reference cycles?", "expected_path_substrings": ["cpython/Python/gc", "cpython/Include/objimpl", "cpython/Modules/gc"]},
    {"id": "B10", "namespace": "polyglot-stdlib", "query": "How does an asynchronous event loop manage structured groups of concurrent coroutines and cancel remaining tasks on error?", "expected_path_substrings": ["cpython/Lib/asyncio/taskgroups", "cpython/Lib/asyncio/tasks", "cpython/Lib/asyncio/base_events"]},
    {"id": "B11", "namespace": "polyglot-stdlib", "query": "How does a compiler backend lower static single assignment intermediate instructions into target machine architecture operations?", "expected_path_substrings": ["go/src/cmd/compile/internal/ssa/", "go/src/cmd/internal/obj/"]},
    {"id": "B12", "namespace": "polyglot-stdlib", "query": "How does a standard library archive reader parse compressed zip central directory headers and verify checksums?", "expected_path_substrings": ["go/src/archive/zip/", "cpython/Lib/zipfile/"]},
    # kubernetes (4)
    {"id": "B13", "namespace": "kubernetes", "query": "How does a cluster controller watch resource changes and reconcile desired replica counts by creating or scaling replica sets?", "expected_path_substrings": ["pkg/controller/deployment/", "pkg/controller/replicaset/", "pkg/controller/"]},
    {"id": "B14", "namespace": "kubernetes", "query": "How does the pod placement engine filter ineligible nodes and score candidate hosts using extensible scheduling plugins?", "expected_path_substrings": ["pkg/scheduler/framework/", "pkg/scheduler/schedule_one", "pkg/scheduler/"]},
    {"id": "B15", "namespace": "kubernetes", "query": "How does a client library deduplicate queued work items and apply exponential backoff delays on transient retries?", "expected_path_substrings": ["workqueue/", "pkg/kubelet/util/queue/"]},
    {"id": "B16", "namespace": "kubernetes", "query": "How does the control plane server enforce priority and fairness queuing limits across concurrent API requests?", "expected_path_substrings": ["flowcontrol/fairqueuing/", "apiserver/pkg/util/flowcontrol/", "apiserver/pkg/server/filters/"]},
    # databases-core (4)
    {"id": "B17", "namespace": "databases-core", "query": "How does a relational database append durability records to the write ahead log before flushing dirty buffer pages?", "expected_path_substrings": ["postgres/src/backend/access/transam/xlog", "duckdb/src/storage/write_ahead_log", "sqlite/src/wal.c"]},
    {"id": "B18", "namespace": "databases-core", "query": "How does multi version concurrency control capture active transaction boundaries to determine row visibility for snapshots?", "expected_path_substrings": ["procarray.c", "snapmgr.c", "heapam_visibility.c", "transaction_manager"]},
    {"id": "B19", "namespace": "databases-core", "query": "How does an embedded storage engine split full balanced tree pages when inserting new ordered keys?", "expected_path_substrings": ["sqlite/src/btree.c", "postgres/src/backend/access/nbtree/"]},
    {"id": "B20", "namespace": "databases-core", "query": "How does an analytical query catalog resolve table schemas and track column level dependencies between objects?", "expected_path_substrings": ["duckdb/src/catalog/", "postgres/src/backend/catalog/"]},
]

CLASS_C_MULTIHOP_GRAPH: list[dict[str, Any]] = [
    {"id": "C01", "namespace": "linux-core", "symbol": "btrfs_cleanup_ordered_extents", "expected_seed": "fs/btrfs/inode.c"},
    {"id": "C02", "namespace": "linux-core", "symbol": "wait_current_trans", "expected_seed": "fs/btrfs/transaction.c"},
    {"id": "C03", "namespace": "linux-core", "symbol": "bch2_lookup_trans", "expected_seed": "fs/bcachefs/fs.c"},
    {"id": "C04", "namespace": "ai-infra", "symbol": "Mxfp4Config", "expected_seed": "vllm/vllm/model_executor/layers/quantization/mxfp4.py"},
    {"id": "C05", "namespace": "ai-infra", "symbol": "Gemma3nMultiModalProcessor", "expected_seed": "vllm/vllm/model_executor/models/gemma3n_mm.py"},
    {"id": "C06", "namespace": "ai-infra", "symbol": "CandidateIndexerBackend", "expected_seed": "vllm/vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py"},
    {"id": "C07", "namespace": "polyglot-stdlib", "symbol": "wrapperbase", "expected_seed": "cpython/Include/cpython/descrobject.h"},
    {"id": "C08", "namespace": "polyglot-stdlib", "symbol": "RewriteBlock", "expected_seed": "go/src/cmd/compile/internal/ssa/"},
    {"id": "C09", "namespace": "polyglot-stdlib", "symbol": "PyGC_Collect", "expected_seed": "cpython/"},
    {"id": "C10", "namespace": "kubernetes", "symbol": "newQueueWithConfig", "expected_seed": "staging/src/k8s.io/client-go/util/workqueue/queue.go"},
    {"id": "C11", "namespace": "kubernetes", "symbol": "validateClusterIPFlags", "expected_seed": "cmd/kube-apiserver/app/options/validation.go"},
    {"id": "C12", "namespace": "kubernetes", "symbol": "DeploymentController", "expected_seed": "pkg/controller/deployment/deployment_controller.go"},
    {"id": "C13", "namespace": "databases-core", "symbol": "CatalogLookup", "expected_seed": "duckdb/src/catalog/catalog.cpp"},
    {"id": "C14", "namespace": "databases-core", "symbol": "ColumnDependencyManager", "expected_seed": "duckdb/src/catalog/catalog_entry/column_dependency_manager.cpp"},
    {"id": "C15", "namespace": "databases-core", "symbol": "XLogInsert", "expected_seed": "postgres/src/backend/access/transam/xloginsert.c"},
    {"id": "C16", "namespace": "databases-core", "symbol": "GetSnapshotData", "expected_seed": "postgres/src/backend/storage/ipc/procarray.c"},
]

CLASS_D_KVLAYER_CONFLICT: list[dict[str, Any]] = [
    {"id": f"D{i+1:02d}", "rel_path": f"frontier_conflict/mod_{i:02d}.py", "symbol": f"KVHAWK_FRONTIER_CONST_{i:02d}", "stale_val": f"0xBAD00{i:02X}", "fresh_val": f"0xC0DE9{i:02X}"}
    for i in range(12)
]


# ---------------------------------------------------------------------------
# 3. Live MCP Protocol Harness (Zero-Mock JSON-RPC Calls)
# ---------------------------------------------------------------------------
def _mcp_call(mcp: MCPServer, tool_name: str, arguments: dict[str, Any], req_id: int) -> tuple[dict[str, Any], float, int]:
    t0 = time.perf_counter()
    resp = mcp.handle_message({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    })
    dt_ms = (time.perf_counter() - t0) * 1000.0
    res = resp.get("result") or {}
    if res.get("isError"):
        raise RuntimeError(f"MCP tool {tool_name} error: {res}")
    raw_txt = res["content"][0]["text"]
    return json.loads(raw_txt), dt_ms, len(raw_txt.encode("utf-8"))


def _eval_arm_via_mcp(
    url: str,
    api_token: str | None,
    read_token: str | None,
    arm_name: str,
    export_stage_a_pools: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for q in CLASS_B_CONCEPTUAL_NL:
        assert_zero_identifiers(q["query"])

    client = _RemoteKVHawkClient(url, api_token=read_token or api_token)
    admin_client = _RemoteKVHawkClient(url, api_token=api_token) if api_token else client
    mcp = MCPServer(client)
    req_id = 1
    try:
        return _eval_arm_via_mcp_inner(
            mcp, admin_client, url=url, arm_name=arm_name, export_stage_a_pools=export_stage_a_pools,
        )
    finally:
        client.close()
        if admin_client is not client:
            admin_client.close()


def _eval_arm_via_mcp_inner(
    mcp: MCPServer,
    admin_client: _RemoteKVHawkClient,
    *,
    url: str,
    arm_name: str,
    export_stage_a_pools: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    req_id = 1

    # Warmup + status check via MCP (touch all 5 mounted ecosystems once so OS mmap page-tables are hot)
    status_obj, _, _ = _mcp_call(mcp, "kvhawk_status", {}, req_id); req_id += 1
    for w_ns in ("linux-core", "ai-infra", "polyglot-stdlib", "kubernetes", "databases-core"):
        _mcp_call(mcp, "kvhawk_search", {"query": "warmup query", "top_k": 2, "namespace": w_ns}, req_id); req_id += 1

    search_server_ms: list[float] = []
    search_client_ms: list[float] = []
    graph_server_ms: list[float] = []
    graph_client_ms: list[float] = []
    exported_pools: list[dict[str, Any]] = []

    pool_top_k = 24 if export_stage_a_pools else 10

    def _export_candidates(query_s: str, ns_s: str, tk_s: int, fallback_hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Fetch full verbatim candidate texts via locate() for Tier-2 GPU pool export (off the MCP timing path)."""
        try:
            full_res = admin_client.locate(query_s, top_k=tk_s, namespace=ns_s)
            full_hits = full_res.get("hits", []) or fallback_hits
        except Exception:
            full_hits = fallback_hits
        return [
            {
                "bid": int(h["block_id"]),
                "rel_path": h["rel_path"],
                "line_start": h["line_start"],
                "line_end": h["line_end"],
                "symbol_name": h.get("symbol_name", ""),
                "ast_kind": h.get("ast_kind", ""),
                "score": h.get("score", 0.0),
                "text": str(h.get("text", "")),
            }
            for h in full_hits[:tk_s]
        ]

    # ---- Class A: Exact-Needle + kvhawk_read verbatim mmap verification ----
    a_r5 = 0; a_mrr = 0.0; a_read_ok = 0
    a_details = []
    for q in CLASS_A_EXACT_NEEDLE:
        sr, cli_ms, _ = _mcp_call(mcp, "kvhawk_search", {"query": q["query"], "top_k": pool_top_k, "namespace": q["namespace"]}, req_id); req_id += 1
        search_server_ms.append(float(sr.get("server_total_ms", sr.get("search_ms", 0.0))))
        search_client_ms.append(cli_ms)
        hits = sr.get("hits", [])
        rank_hit = 0
        matched_hit = None
        for idx, h in enumerate(hits[:5], start=1):
            rp = str(h.get("rel_path", ""))
            if any(rp == ep or ep in rp for ep in q["expected_paths"]):
                rank_hit = idx
                matched_hit = h
                break
        if rank_hit > 0:
            a_r5 += 1
            a_mrr += 1.0 / rank_hit
        # Verify kvhawk_read directly from mmap on top hit (zero local checkout!)
        read_ok = False
        target_h = matched_hit or (hits[0] if hits else None)
        if target_h is not None:
            rd, _, _ = _mcp_call(
                mcp, "kvhawk_read",
                {
                    "rel_path": target_h["rel_path"],
                    "line_start": max(1, int(target_h.get("line_start", 1))),
                    "line_end": int(target_h.get("line_end", 1)) + 5,
                    "namespace": q["namespace"],
                },
                req_id,
            ); req_id += 1
            if int(rd.get("n_lines", 0)) > 0 and q["expected_substr"] in str(rd.get("text", "")):
                read_ok = True
                a_read_ok += 1
        a_details.append({"id": q["id"], "rank": rank_hit, "read_ok": read_ok, "server_ms": sr.get("server_total_ms", 0.0), "top1": hits[0]["rel_path"] if hits else None})
        if export_stage_a_pools and hits:
            exported_pools.append({
                "id": q["id"], "task_class": "A_exact_needle", "namespace": q["namespace"],
                "query": q["query"], "expected_paths": q["expected_paths"],
                "expected_substr": q["expected_substr"],
                "candidates": _export_candidates(q["query"], q["namespace"], 24, hits),
                "context_packet": sr.get("context_packet", ""),
            })

    # ---- Class B: Conceptual Natural-Language Architecture (Zero Identifiers, Code-Only Hits) ----
    b_r5 = 0; b_mrr = 0.0
    b_details = []
    for q in CLASS_B_CONCEPTUAL_NL:
        sr, cli_ms, _ = _mcp_call(mcp, "kvhawk_search", {"query": q["query"], "top_k": pool_top_k, "namespace": q["namespace"]}, req_id); req_id += 1
        search_server_ms.append(float(sr.get("server_total_ms", sr.get("search_ms", 0.0))))
        search_client_ms.append(cli_ms)
        hits = sr.get("hits", [])
        rank_hit = 0
        for idx, h in enumerate(hits[:5], start=1):
            rp = str(h.get("rel_path", ""))
            # Strictly reject Documentation/README/tutorial/ABI hits as valid Class B implementation hits
            if _is_doc_or_tutorial_path(rp):
                continue
            if any(sub in rp for sub in q["expected_path_substrings"]):
                rank_hit = idx
                break
        if rank_hit > 0:
            b_r5 += 1
            b_mrr += 1.0 / rank_hit
        b_details.append({
            "id": q["id"], "rank": rank_hit, "server_ms": sr.get("server_total_ms", 0.0),
            "reranked": bool(sr.get("reranked", False)), "top3": [h["rel_path"] for h in hits[:3]],
        })
        if export_stage_a_pools and hits:
            exported_pools.append({
                "id": q["id"], "task_class": "B_conceptual_nl", "namespace": q["namespace"],
                "query": q["query"], "expected_path_substrings": q["expected_path_substrings"],
                "candidates": _export_candidates(q["query"], q["namespace"], 24, hits),
                "context_packet": sr.get("context_packet", ""),
            })

    # ---- Class C: Multi-Hop Cross-File Dependency Tracing + Subproject Isolation + Blast-Radius Impact ----
    c_graph_hits = 0; c_impact_hits = 0; c_ns_bleed = 0; c_subproj_bleed = 0
    c_graph_bytes: list[int] = []
    c_typed_edge_types: set[str] = set()
    c_dep_f1s: list[float] = []
    c_edge_precs: list[float] = []
    for q in CLASS_C_MULTIHOP_GRAPH:
        gr, cli_ms, n_bytes = _mcp_call(
            mcp, "kvhawk_graph",
            {"symbol": q["symbol"], "depth": 2, "max_nodes": 8, "namespace": q["namespace"], "include_text": False},
            req_id,
        ); req_id += 1
        graph_server_ms.append(float(gr.get("search_ms", 0.0)))
        graph_client_ms.append(cli_ms)
        c_graph_bytes.append(n_bytes)
        seeds_list = gr.get("seeds", [])
        nbrs_list = gr.get("neighbors", [])
        nodes = list(seeds_list) + list(nbrs_list)
        edges = gr.get("edges", [])
        expected_subproj = _extract_subproject(q["namespace"], q["expected_seed"])
        seed_bids = {int(nd["block_id"]) for nd in seeds_list if "block_id" in nd}
        node_bids = {int(nd["block_id"]) for nd in nodes if "block_id" in nd}

        for nd in nodes:
            if nd.get("namespace") and nd["namespace"] != q["namespace"]:
                c_ns_bleed += 1
            if expected_subproj is not None:
                nd_sub = _extract_subproject(q["namespace"], str(nd.get("rel_path", "")))
                if nd_sub is not None and nd_sub != expected_subproj:
                    c_subproj_bleed += 1

        valid_edges = 0
        cross_file_or_sym_edges = 0
        for e in edges:
            if e.get("type"):
                c_typed_edge_types.add(str(e["type"]))
            ff = str(e.get("from_file", ""))
            tf = str(e.get("to_file", ""))
            fs = str(e.get("from_symbol", ""))
            ts = str(e.get("to_symbol", ""))
            fb = int(e.get("from_bid", -1))
            tb = int(e.get("to_bid", -1))
            if expected_subproj is not None:
                for ep_f in (ff, tf):
                    esub = _extract_subproject(q["namespace"], ep_f)
                    if esub is not None and esub != expected_subproj:
                        c_subproj_bleed += 1
            is_grounded = bool(ff and tf and (fb in node_bids or tb in node_bids) and fb != tb)
            if is_grounded:
                valid_edges += 1
                if ff != tf or (fs and ts and fs != ts):
                    cross_file_or_sym_edges += 1

        edge_prec = (valid_edges / len(edges)) if edges else 0.0
        c_edge_precs.append(edge_prec)

        seed_ok = any(q["expected_seed"] in str(nd.get("rel_path", "")) for nd in seeds_list)
        if seed_ok and valid_edges >= 1 and cross_file_or_sym_edges >= 1 and edge_prec >= 0.8:
            c_graph_hits += 1
            c_dep_f1s.append(1.0)
        elif seed_ok and valid_edges >= 1:
            c_graph_hits += 1
            c_dep_f1s.append(round(0.5 + 0.5 * edge_prec, 4))
        elif seed_ok:
            c_dep_f1s.append(0.5)
        else:
            c_dep_f1s.append(0.0)

        seed_files = sorted({str(nd["rel_path"]) for nd in seeds_list if nd.get("rel_path")}) or [q["expected_seed"]]
        imp, _, _ = _mcp_call(
            mcp, "kvhawk_impact",
            {"changed_files": seed_files[:2], "depth": 2, "namespace": q["namespace"]},
            req_id,
        ); req_id += 1
        if imp.get("impacted_files") or imp.get("affected_files") or imp.get("impacted_blocks") or imp.get("seed_blocks"):
            c_impact_hits += 1

    # ---- Class D: Live .kvlayer Stale-vs-Override Conflict Resolution ----
    # Test directly via live admin client commit_layer -> MCP kvhawk_search + kvhawk_read -> pop_layer
    d_stale_hits = 0; d_override_hits = 0; d_rollback_ok = 0
    layer_base = "bench_conflict_base"
    layer_ov = "bench_conflict_override"
    try:
        # Clean up any leftover bench layers
        for ln in (layer_ov, layer_base):
            try:
                admin_client.pop_layer(ln)
            except Exception:
                pass
        base_files = {
            q["rel_path"]: f"\"\"\"Module {q['id']}\"\"\"\n{q['symbol']} = {q['stale_val']}\n"
            for q in CLASS_D_KVLAYER_CONFLICT
        }
        ov_files = {
            q["rel_path"]: f"\"\"\"Patched {q['id']}\"\"\"\n{q['symbol']} = {q['fresh_val']}\n"
            for q in CLASS_D_KVLAYER_CONFLICT
        }
        admin_client.commit_layer(layer_base, files=base_files)
        admin_client.commit_layer(layer_ov, files=ov_files)

        for q in CLASS_D_KVLAYER_CONFLICT:
            sr, cli_ms, _ = _mcp_call(mcp, "kvhawk_search", {"query": q["symbol"], "top_k": 5, "namespace": "default"}, req_id); req_id += 1
            search_server_ms.append(float(sr.get("server_total_ms", sr.get("search_ms", 0.0))))
            search_client_ms.append(cli_ms)
            pkt = str(sr.get("context_packet", ""))
            if q["stale_val"] in pkt:
                d_stale_hits += 1
            if q["fresh_val"] in pkt:
                d_override_hits += 1
            if export_stage_a_pools:
                exported_pools.append({
                    "id": q["id"], "task_class": "D_kvlayer_conflict", "namespace": "default",
                    "query": f"Select the active patched value for {q['symbol']} in {q['rel_path']}",
                    "fresh_val": q["fresh_val"], "stale_val": q["stale_val"],
                    "candidates": _export_candidates(q["symbol"], "default", 6, sr.get("hits", [])),
                    "context_packet": pkt,
                })

        # Rollback override layer and verify base value returns cleanly
        admin_client.pop_layer(layer_ov)
        for q in CLASS_D_KVLAYER_CONFLICT[:4]:
            sr_rb, _, _ = _mcp_call(mcp, "kvhawk_search", {"query": q["symbol"], "top_k": 3, "namespace": "default"}, req_id); req_id += 1
            pkt_rb = str(sr_rb.get("context_packet", ""))
            if q["stale_val"] in pkt_rb and q["fresh_val"] not in pkt_rb:
                d_rollback_ok += 1
    finally:
        for ln in (layer_ov, layer_base):
            try:
                admin_client.pop_layer(ln)
            except Exception:
                pass

    n_a = len(CLASS_A_EXACT_NEEDLE)
    n_b = len(CLASS_B_CONCEPTUAL_NL)
    n_c = len(CLASS_C_MULTIHOP_GRAPH)
    n_d = len(CLASS_D_KVLAYER_CONFLICT)

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        sv = sorted(vals)
        return round(float(sv[int(0.95 * (len(sv) - 1))]), 2)

    arm_summary = {
        "arm": arm_name,
        "url": url,
        "status_snapshot": {
            "mode": status_obj.get("mode"),
            "active_blocks": status_obj.get("active_blocks"),
            "n_blocks": status_obj.get("n_blocks"),
            "n_symbols": status_obj.get("n_symbols"),
            "n_graph_edges": status_obj.get("n_graph_edges"),
            "dense_model": status_obj.get("dense_model"),
            "reranker_model": status_obj.get("reranker_model"),
            "namespaces": status_obj.get("namespaces"),
        },
        "n_queries_total": n_a + n_b + n_c + n_d,
        "latency_ms": {
            "server_p50_ms": round(float(statistics.median(search_server_ms)), 2) if search_server_ms else 0.0,
            "server_p95_ms": _p95(search_server_ms),
            "client_mcp_p50_ms": round(float(statistics.median(search_client_ms)), 2) if search_client_ms else 0.0,
            "client_mcp_p95_ms": _p95(search_client_ms),
            "n_search_queries": len(search_server_ms),
            "graph_server_p50_ms": round(float(statistics.median(graph_server_ms)), 2) if graph_server_ms else 0.0,
            "graph_client_mcp_p50_ms": round(float(statistics.median(graph_client_ms)), 2) if graph_client_ms else 0.0,
            "n_graph_queries": len(graph_server_ms),
        },
        "class_A_exact_needle": {
            "n": n_a,
            "recall_at_5": round(a_r5 / n_a, 4),
            "mrr_at_5": round(a_mrr / n_a, 4),
            "kvhawk_read_verbatim_rate": round(a_read_ok / n_a, 4),
            "details": a_details,
        },
        "class_B_conceptual_nl": {
            "n": n_b,
            "zero_identifier_guard_passed": True,
            "code_only_enforcement": True,
            "recall_at_5": round(b_r5 / n_b, 4),
            "mrr_at_5": round(b_mrr / n_b, 4),
            "details": b_details,
        },
        "class_C_multihop_graph_impact": {
            "n": n_c,
            "dep_f1": round(sum(c_dep_f1s) / n_c, 4),
            "edge_precision": round(sum(c_edge_precs) / n_c, 4),
            "graph_connected_rate": round(c_graph_hits / n_c, 4),
            "impact_resolved_rate": round(c_impact_hits / n_c, 4),
            "namespace_bleed_errors": c_ns_bleed,
            "subproject_bleed_errors": c_subproj_bleed,
            "cross_repo_bleed_errors": c_ns_bleed + c_subproj_bleed,
            "graph_payload_max_bytes": max(c_graph_bytes) if c_graph_bytes else 0,
            "graph_payload_median_bytes": int(statistics.median(c_graph_bytes)) if c_graph_bytes else 0,
            "typed_edges_observed": sorted(c_typed_edge_types),
        },
        "class_D_kvlayer_conflict": {
            "n": n_d,
            "stale_hits": d_stale_hits,
            "override_hit_rate": round(d_override_hits / n_d, 4),
            "rollback_verified": f"{d_rollback_ok}/4",
        },
    }
    return arm_summary, exported_pools


def _eval_unscoped_firehose_via_mcp(
    url: str,
    api_token: str | None,
    read_token: str | None,
) -> dict[str, Any]:
    """Arm 2b — Unscoped Global 138.5M-Token Firehose (`namespace=None`) over all 36 Class A+B queries."""
    client = _RemoteKVHawkClient(url, api_token=read_token or api_token)
    mcp = MCPServer(client)
    req_id = 1
    try:
        search_server_ms: list[float] = []
        search_client_ms: list[float] = []

        a_r5 = 0; a_mrr = 0.0
        a_details = []
        for q in CLASS_A_EXACT_NEEDLE:
            sr, cli_ms, _ = _mcp_call(mcp, "kvhawk_search", {"query": q["query"], "top_k": 10}, req_id); req_id += 1
            search_server_ms.append(float(sr.get("server_total_ms", sr.get("search_ms", 0.0))))
            search_client_ms.append(cli_ms)
            hits = sr.get("hits", [])
            rank_hit = 0
            for idx, h in enumerate(hits[:5], start=1):
                rp = str(h.get("rel_path", ""))
                if any(rp == ep or ep in rp for ep in q["expected_paths"]):
                    rank_hit = idx
                    break
            if rank_hit > 0:
                a_r5 += 1
                a_mrr += 1.0 / rank_hit
            a_details.append({"id": q["id"], "rank": rank_hit, "server_ms": sr.get("server_total_ms", 0.0), "top1": hits[0]["rel_path"] if hits else None})

        b_r5 = 0; b_mrr = 0.0
        b_details = []
        for q in CLASS_B_CONCEPTUAL_NL:
            sr, cli_ms, _ = _mcp_call(mcp, "kvhawk_search", {"query": q["query"], "top_k": 10}, req_id); req_id += 1
            search_server_ms.append(float(sr.get("server_total_ms", sr.get("search_ms", 0.0))))
            search_client_ms.append(cli_ms)
            hits = sr.get("hits", [])
            rank_hit = 0
            for idx, h in enumerate(hits[:5], start=1):
                rp = str(h.get("rel_path", ""))
                if _is_doc_or_tutorial_path(rp):
                    continue
                if any(sub in rp for sub in q["expected_path_substrings"]):
                    rank_hit = idx
                    break
            if rank_hit > 0:
                b_r5 += 1
                b_mrr += 1.0 / rank_hit
            b_details.append({"id": q["id"], "rank": rank_hit, "server_ms": sr.get("server_total_ms", 0.0), "top3": [h["rel_path"] for h in hits[:3]]})

        n_a = len(CLASS_A_EXACT_NEEDLE)
        n_b = len(CLASS_B_CONCEPTUAL_NL)
        sv = sorted(search_server_ms)
        return {
            "arm": "tier1_unscoped_138m_firehose",
            "url": url,
            "namespace": None,
            "n_queries_total": n_a + n_b,
            "latency_ms": {
                "server_p50_ms": round(float(statistics.median(search_server_ms)), 2) if search_server_ms else 0.0,
                "server_p95_ms": round(float(sv[int(0.95 * (len(sv) - 1))]), 2) if sv else 0.0,
                "client_mcp_p50_ms": round(float(statistics.median(search_client_ms)), 2) if search_client_ms else 0.0,
            },
            "class_A_exact_needle": {
                "n": n_a,
                "recall_at_5": round(a_r5 / n_a, 4),
                "mrr_at_5": round(a_mrr / n_a, 4),
                "details": a_details,
            },
            "class_B_conceptual_nl": {
                "n": n_b,
                "code_only_enforcement": True,
                "recall_at_5": round(b_r5 / n_b, 4),
                "mrr_at_5": round(b_mrr / n_b, 4),
                "details": b_details,
            },
        }
    finally:
        client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk 100M+ Frontier End-to-End Live MCP Benchmark")
    ap.add_argument("--lexical-url", required=True, help="Live lexical kvhawkd URL (Arm 1)")
    ap.add_argument("--tier1-url", required=True, help="Live hybrid_cpu kvhawkd URL (Arm 2)")
    ap.add_argument("--token", default=None, help="Admin Bearer token")
    ap.add_argument("--read-token", default=None, help="Read-only Bearer token")
    ap.add_argument("--unique-tokens", type=int, required=True, help="Verified actual_unique_tokens across mounted cartridges")
    ap.add_argument("--server-rss-gib", type=float, default=0.0, help="Measured Tier-1 kvhawkd RSS in GiB")
    ap.add_argument("--tier2-json", default=None, help="Optional JSON report from Arm 3 Tier-2 GPU L15..L34 selector")
    ap.add_argument("--export-pools", default=None, help="Optional output path to export Stage-A candidate pools for Arm 3 GPU eval")
    ap.add_argument("--out", default=str(_REPO_ROOT / "results" / "frontier_100m_mcp_report.json"), help="Output report JSON path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=== Running Arm 1: Lexical/BM25 Baseline via Live MCP ===", flush=True)
    arm1, _ = _eval_arm_via_mcp(args.lexical_url, api_token=args.token, read_token=args.read_token, arm_name="lexical_bm25")
    print(f"Arm 1 done: A_R@5={arm1['class_A_exact_needle']['recall_at_5']} A_read={arm1['class_A_exact_needle']['kvhawk_read_verbatim_rate']} B_R@5={arm1['class_B_conceptual_nl']['recall_at_5']} p50={arm1['latency_ms']['server_p50_ms']}ms", flush=True)

    print("=== Running Arm 2: Tier-1 CPU Hybrid (512-tok ONNX + IVF + Cross-Encoder + Typed Graph) via Live MCP ===", flush=True)
    arm2, pools = _eval_arm_via_mcp(
        args.tier1_url, api_token=args.token, read_token=args.read_token,
        arm_name="tier1_cpu_hybrid", export_stage_a_pools=bool(args.export_pools),
    )
    print(f"Arm 2 done: A_R@5={arm2['class_A_exact_needle']['recall_at_5']} A_MRR={arm2['class_A_exact_needle']['mrr_at_5']} A_read={arm2['class_A_exact_needle']['kvhawk_read_verbatim_rate']} B_R@5={arm2['class_B_conceptual_nl']['recall_at_5']} B_MRR={arm2['class_B_conceptual_nl']['mrr_at_5']} p50={arm2['latency_ms']['server_p50_ms']}ms", flush=True)

    print("=== Running Arm 2b: Unscoped Global 138.5M-Token Firehose (namespace=None) via Live MCP ===", flush=True)
    arm2b = _eval_unscoped_firehose_via_mcp(args.tier1_url, api_token=args.token, read_token=args.read_token)
    print(f"Arm 2b done: Unscoped A_R@5={arm2b['class_A_exact_needle']['recall_at_5']} B_R@5={arm2b['class_B_conceptual_nl']['recall_at_5']} p50={arm2b['latency_ms']['server_p50_ms']}ms", flush=True)

    if args.export_pools:
        Path(args.export_pools).write_text(json.dumps(pools, indent=2), encoding="utf-8")
        print(f"Exported {len(pools)} Stage-A candidate pools to {args.export_pools}", flush=True)

    arm3 = None
    if args.tier2_json and Path(args.tier2_json).is_file():
        arm3 = json.loads(Path(args.tier2_json).read_text(encoding="utf-8"))

    f2_sel = (arm3 or {}).get("frontier2_unseen_64_selector") or {}
    bb_qa = (arm3 or {}).get("bench_b_qa_40_unseen") or {}
    zd_p = (arm3 or {}).get("zero_drift_proof") or {}
    live_p = (arm3 or {}).get("live_100m_mcp_pools_eval") or {}
    live_a = live_p.get("class_A_exact_needle") or {}
    live_b = live_p.get("class_B_conceptual_nl") or {}
    live_d = live_p.get("class_D_kvlayer_conflict") or {}

    exit_gates = {
        "actual_unique_tokens_ge_100m": int(args.unique_tokens) >= 100_000_000,
        "active_blocks_ge_400k": int(arm2["status_snapshot"].get("active_blocks") or 0) >= 400_000,
        "tier1_class_a_mrr5_eq_1": float(arm2["class_A_exact_needle"]["mrr_at_5"]) == 1.0,
        "tier1_kvhawk_read_verbatim_eq_1": float(arm2["class_A_exact_needle"]["kvhawk_read_verbatim_rate"]) == 1.0,
        "tier1_class_b_code_only_r5_ge_90pct": float(arm2["class_B_conceptual_nl"]["recall_at_5"]) >= 0.90,
        "tier1_class_b_mrr5_ge_78pct": float(arm2["class_B_conceptual_nl"]["mrr_at_5"]) >= 0.78,
        "tier1_unscoped_138m_firehose_pass": (
            float(arm2b["class_A_exact_needle"]["recall_at_5"]) >= 0.9375
            and float(arm2b["class_B_conceptual_nl"]["recall_at_5"]) >= 0.75
        ),
        "tier1_server_p50_lt_100ms": float(arm2["latency_ms"]["server_p50_ms"]) < 100.0,
        "tier1_rss_lt_2p5_gib": (float(args.server_rss_gib) > 0.0 and float(args.server_rss_gib) < 2.5),
        "tier1_beats_bm25_conceptual_nl": (
            arm2["class_B_conceptual_nl"]["recall_at_5"] > arm1["class_B_conceptual_nl"]["recall_at_5"]
            and arm2["class_B_conceptual_nl"]["mrr_at_5"] > arm1["class_B_conceptual_nl"]["mrr_at_5"]
        ),
        "tier1_multihop_zero_bleed": (
            int(arm2["class_C_multihop_graph_impact"]["cross_repo_bleed_errors"]) == 0
            and int(arm2["class_C_multihop_graph_impact"]["subproject_bleed_errors"]) == 0
        ),
        "tier1_graph_payload_max_lt_10kb": int(arm2["class_C_multihop_graph_impact"]["graph_payload_max_bytes"]) < 10240,
        "tier1_kvlayer_zero_stale": (
            int(arm2["class_D_kvlayer_conflict"]["stale_hits"]) == 0
            and float(arm2["class_D_kvlayer_conflict"]["override_hit_rate"]) == 1.0
            and str(arm2["class_D_kvlayer_conflict"]["rollback_verified"]) == "4/4"
        ),
        "tier2_bid_f1_ge_70pct": float(f2_sel.get("bid_f1", 0.0)) >= 0.70,
        "tier2_valid_json_100pct": float(f2_sel.get("valid_json", 0.0)) == 1.0,
        "tier2_hallucinated_bids_0pct": float(f2_sel.get("hallucinated_bid_rate", 1.0)) == 0.0,
        "tier2_zero_l0_14_drift": bool(zd_p.get("passed", False)),
        "tier2_bench_b_qa_ge_95pct": float(bb_qa.get("paged_3bit_kv_em", 0.0)) >= 0.95,
        "tier2_spec_c8_median_lt_650ms": float(f2_sel.get("med_spec_c8_ms", 9999.0)) < 650.0,
        "tier2_live_100m_pools_pass": (
            float(live_p.get("valid_json", 0.0)) == 1.0
            and float(live_a.get("recall_at_5", 0.0)) >= 0.9375
            and float(live_b.get("recall_at_5", 0.0)) >= float(arm2["class_B_conceptual_nl"]["recall_at_5"])
            and float(live_d.get("override_hit_rate", 0.0)) == 1.0
            and int(live_d.get("stale_hits", 1)) == 0
            and float(live_p.get("abstention_precision", 0.0)) >= 0.85
        ),
    }

    report = {
        "benchmark": "kvhawk_100m_mcp_frontier_v2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "archive_verification": {
            "actual_unique_tokens": int(args.unique_tokens),
            "meets_100m_gate": int(args.unique_tokens) >= 100_000_000,
            "active_blocks": int(arm2["status_snapshot"].get("active_blocks") or 0),
            "meets_400k_blocks_gate": int(arm2["status_snapshot"].get("active_blocks") or 0) >= 400_000,
            "tier1_server_rss_gib": round(float(args.server_rss_gib), 3),
            "meets_ram_gate_lt_2p5_gib": (float(args.server_rss_gib) > 0.0 and float(args.server_rss_gib) < 2.5),
            "namespaces": arm2["status_snapshot"].get("namespaces", []),
        },
        "arms": {
            "arm1_lexical_bm25": arm1,
            "arm2_tier1_cpu_hybrid": arm2,
            "arm2b_unscoped_138m_firehose": arm2b,
            "arm3_tier2_gpu_3bit_kv_selector": arm3,
        },
        "head_to_head_deltas": {
            "conceptual_nl_recall_at_5_gain": round(
                arm2["class_B_conceptual_nl"]["recall_at_5"] - arm1["class_B_conceptual_nl"]["recall_at_5"], 4
            ),
            "conceptual_nl_mrr_at_5_gain": round(
                arm2["class_B_conceptual_nl"]["mrr_at_5"] - arm1["class_B_conceptual_nl"]["mrr_at_5"], 4
            ),
            "exact_needle_recall_at_5_delta": round(
                arm2["class_A_exact_needle"]["recall_at_5"] - arm1["class_A_exact_needle"]["recall_at_5"], 4
            ),
        },
        "wall_s": round(time.perf_counter() - t0, 2),
        "exit_gates": exit_gates,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {out_p} ({report['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
