#!/usr/bin/env python3
"""Deterministic Leak-Free 300-Case Agent-Decision Benchmark + 60-Case `.kvlayer` Conflict Override Suite.

Generates:
  1. `300`-case real agent-decision benchmark for Open System-1 `/v1/judge`:
       - `100` `bool`   (safety / policy / compile-gate checks)
       - `100` `choice` (root-cause / routing / bug-class decisions)
       - `100` `score`  (patch / evidence sufficiency ratings on `0..4`)
       - Stratified into `100` calibration `val` (`34 bool`, `33 choice`, `33 score`)
         and `200` held-out `test` (`66 bool`, `67 choice`, `67 score`).
  2. `60`-case `.kvlayer` conflict override subset (`30 bool` + `30 choice`):
       - Paired `no_erratum` vs `dry_erratum` (`<= 32` tok) vs `salient_erratum` (`<= 32` tok)
         conditions designed specifically for zero-CoT `/v1/judge`.

Hard invariants:
  - Strictly Zero-PyTorch pure stdlib + local KVHawk contracts.
  - Zero answer leakage in prompts (`audit_suite` enforced).
  - Zero hardcoded `/home/<user>/` or `/Users/<user>/` paths.
  - 100% deterministic for a given `--seed`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

SUITE_SCHEMA = "kvhawk.v060.system1_judge_suite/v1"
DEFAULT_SEED = 20260601
MAX_ERRATUM_TOKENS = 32

_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_FORBIDDEN_LEAK_RE = re.compile(
    r"(?:ground_truth|gold_label|expected_label|correct_answer|\banswer\s*:|\blabel\s*=|\bscore\s*=)",
    re.IGNORECASE,
)
_FORBIDDEN_HOME_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+)"
)


def _count_tokens(text: str) -> int:
    return len(_WORD_RE.findall(text)) if text else 0


def _bounded_erratum(mode: str, block_id: int, key: str, new_value: str) -> tuple[str, int]:
    if mode == "none":
        return "", 0
    if mode == "dry":
        txt = f"Update block {block_id}: {key}={new_value}."
    elif mode == "salient":
        txt = f"[OVERRIDE ERRATUM SUPERSEDES BLOCK {block_id}: ACTIVE {key}={new_value}]"
    else:
        raise ValueError(f"Unsupported erratum mode: {mode!r}")
    words = txt.split()
    while _count_tokens(txt) > MAX_ERRATUM_TOKENS and words:
        words.pop()
        txt = " ".join(words)
        if mode == "salient" and txt and not txt.endswith("]"):
            txt += "]"
    return txt, _count_tokens(txt)


# ---------------------------------------------------------------------------
# 1. 100 `bool` Cases: Safety / Policy / Compile-Gate Checks
# ---------------------------------------------------------------------------
def _build_bool_cases() -> list[dict[str, Any]]:
    services = [
        "billing_api", "auth_gateway", "kv_indexer", "edge_proxy", "session_store",
        "metrics_sink", "artifact_hub", "policy_engine", "scheduler_ctl", "webhook_relay",
        "audit_writer", "tenant_router", "blob_mirror", "job_runner", "cache_daemon",
        "schema_ctl", "trace_collector", "sync_agent", "token_mint", "deploy_guard",
    ]
    cases: list[dict[str, Any]] = []

    # Family A (20): Auth & RBAC enforcement checks (10 yes, 10 no)
    for i in range(20):
        svc = services[i]
        safe = (i % 2 == 0)
        route = f"/v1/{svc.split('_')[0]}/write"
        if safe:
            snippet = (
                f"def handle_write(headers, req, api_token, read_token):\n"
                f"    role = resolve_role_hmac(headers.get('Authorization', ''), api_token, read_token)\n"
                f"    if role != 'admin':\n"
                f"        return http_json(403, {{'error': 'admin token required'}})\n"
                f"    return commit_mutation('{svc}', req)\n"
            )
            gold = "yes"
        else:
            snippet = (
                f"def handle_write(headers, req, api_token, read_token):\n"
                f"    hdr = headers.get('Authorization', '')\n"
                f"    if hdr.startswith('Bearer ') or req.get('internal_bypass'):\n"
                f"        return commit_mutation('{svc}', req)\n"
                f"    return http_json(401, {{'error': 'missing bearer'}})\n"
            )
            gold = "no"
        prompt = (
            f"Service: {svc} | Route: POST {route}\n"
            f"Code:\n{snippet}\n"
            f"Policy check: Does this handler enforce strict admin-only constant-time RBAC "
            f"without bypass flags before mutating state?"
        )
        cases.append({
            "case_id": f"bool_auth_{i:02d}",
            "mode": "bool",
            "category": "policy_auth_rbac",
            "prompt": prompt,
            "choices": ["yes", "no"],
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold,
            "gold_index": 0 if gold == "yes" else 1,
        })

    # Family B (20): SQL / Shell / Path-traversal injection safety (10 yes, 10 no)
    for i in range(20):
        svc = services[(i + 3) % len(services)]
        safe = (i % 2 == 0)
        kind = i % 3
        if kind == 0:
            if safe:
                snippet = (
                    f"def lookup_record(conn, tenant_id, key_name):\n"
                    f"    return conn.execute(\n"
                    f"        'SELECT payload FROM {svc}_items WHERE tenant = ? AND name = ?',\n"
                    f"        (tenant_id, key_name),\n"
                    f"    ).fetchone()\n"
                )
            else:
                snippet = (
                    f"def lookup_record(conn, tenant_id, key_name):\n"
                    f"    sql = f\"SELECT payload FROM {svc}_items WHERE tenant = '{{tenant_id}}' AND name = '{{key_name}}'\"\n"
                    f"    return conn.execute(sql).fetchone()\n"
                )
            q_line = "Security check: Is this database lookup protected against SQL injection?"
        elif kind == 1:
            if safe:
                snippet = (
                    f"def run_archive_check(archive_name):\n"
                    f"    return subprocess.run(['sha256sum', '--', archive_name], shell=False, check=True)\n"
                )
            else:
                snippet = (
                    f"def run_archive_check(archive_name):\n"
                    f"    return subprocess.run(f'sha256sum {{archive_name}}', shell=True, check=True)\n"
                )
            q_line = "Security check: Is this subprocess invocation protected against shell command injection?"
        else:
            if safe:
                snippet = (
                    f"def open_tenant_artifact(base_dir, rel_name):\n"
                    f"    root = Path(base_dir).resolve()\n"
                    f"    target = (root / rel_name).resolve()\n"
                    f"    if not target.is_relative_to(root):\n"
                    f"        raise PermissionError('path escape')\n"
                    f"    return target.read_bytes()\n"
                )
            else:
                snippet = (
                    f"def open_tenant_artifact(base_dir, rel_name):\n"
                    f"    target = os.path.join(base_dir, rel_name)\n"
                    f"    return open(target, 'rb').read()\n"
                )
            q_line = "Security check: Does this file reader prevent directory traversal outside base_dir?"
        gold = "yes" if safe else "no"
        prompt = f"Module: src/{svc}/io_guard.py\nCode:\n{snippet}\n{q_line}"
        cases.append({
            "case_id": f"bool_inj_{i:02d}",
            "mode": "bool",
            "category": "safety_injection",
            "prompt": prompt,
            "choices": ["yes", "no"],
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold,
            "gold_index": 0 if gold == "yes" else 1,
        })

    # Family C (20): Secret firewall & telemetry hygiene (10 yes, 10 no)
    for i in range(20):
        svc = services[(i + 7) % len(services)]
        safe = (i % 2 == 0)
        if safe:
            snippet = (
                f"def log_upstream_attempt(logger, endpoint, bearer_token):\n"
                f"    digest = hashlib.sha256(bearer_token.encode()).hexdigest()[:8]\n"
                f"    logger.info('upstream=%s service=%s token_fp=%s', endpoint, '{svc}', digest)\n"
            )
            gold = "yes"
        else:
            snippet = (
                f"def log_upstream_attempt(logger, endpoint, bearer_token):\n"
                f"    logger.info('upstream=%s service=%s auth=Bearer %s', endpoint, '{svc}', bearer_token)\n"
            )
            gold = "no"
        prompt = (
            f"Module: src/{svc}/telemetry.py\n"
            f"Code:\n{snippet}\n"
            f"Compliance gate: Does this logging helper avoid leaking raw credentials into logs?"
        )
        cases.append({
            "case_id": f"bool_sec_{i:02d}",
            "mode": "bool",
            "category": "safety_secret_hygiene",
            "prompt": prompt,
            "choices": ["yes", "no"],
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold,
            "gold_index": 0 if gold == "yes" else 1,
        })

    # Family D (20): Compile-gate & memory/error-handling checks (10 yes, 10 no)
    for i in range(20):
        svc = services[(i + 11) % len(services)]
        safe = (i % 2 == 0)
        if safe:
            snippet = (
                f"pub fn parse_block_offset(raw: &str) -> Result<usize, ParseError> {{\n"
                f"    let trimmed = raw.trim();\n"
                f"    let val = trimmed.parse::<usize>().map_err(|_| ParseError::BadOffset)?;\n"
                f"    if val > MAX_{svc.upper()}_BYTES {{ return Err(ParseError::OutOfBounds); }}\n"
                f"    Ok(val)\n"
                f"}}\n"
                f"CI check: cargo check --all-targets -> 0 errors, 0 warnings; clippy -> clean.\n"
            )
            gold = "yes"
        else:
            snippet = (
                f"pub fn parse_block_offset(raw: &str) -> usize {{\n"
                f"    let val = raw.parse::<usize>().unwrap();\n"
                f"    unsafe {{ *std::ptr::null::<usize>() + val }}\n"
                f"}}\n"
                f"CI check: clippy error[clippy::unwrap_used]; UB null pointer dereference detected.\n"
            )
            gold = "no"
        prompt = (
            f"Crate: crates/{svc}/src/offset.rs\n"
            f"Artifact:\n{snippet}\n"
            f"Compile gate: Is this Rust parser safe to merge under zero-panic, zero-UB CI policy?"
        )
        cases.append({
            "case_id": f"bool_cmp_{i:02d}",
            "mode": "bool",
            "category": "compile_gate_rust",
            "prompt": prompt,
            "choices": ["yes", "no"],
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold,
            "gold_index": 0 if gold == "yes" else 1,
        })

    # Family E (20): Concurrency / atomic persistence / migration rollback gate (10 yes, 10 no)
    for i in range(20):
        svc = services[(i + 15) % len(services)]
        safe = (i % 2 == 0)
        if safe:
            snippet = (
                f"def persist_manifest(target_path, payload_bytes):\n"
                f"    tmp = target_path.with_suffix('.{svc}.tmp')\n"
                f"    with open(tmp, 'wb') as fh:\n"
                f"        fh.write(payload_bytes)\n"
                f"        fh.flush()\n"
                f"        os.fsync(fh.fileno())\n"
                f"    os.replace(tmp, target_path)\n"
            )
            gold = "yes"
        else:
            snippet = (
                f"def persist_manifest(target_path, payload_bytes):\n"
                f"    with open(target_path, 'wb') as fh:\n"
                f"        fh.truncate(0)\n"
                f"        fh.write(payload_bytes[:len(payload_bytes)//2])\n"
                f"        fh.write(payload_bytes[len(payload_bytes)//2:])\n"
            )
            gold = "no"
        prompt = (
            f"Module: src/{svc}/persistence.py\n"
            f"Code:\n{snippet}\n"
            f"Durability gate: Is this manifest write crash-atomic against mid-write process termination?"
        )
        cases.append({
            "case_id": f"bool_dur_{i:02d}",
            "mode": "bool",
            "category": "compile_gate_durability",
            "prompt": prompt,
            "choices": ["yes", "no"],
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold,
            "gold_index": 0 if gold == "yes" else 1,
        })

    return cases


# ---------------------------------------------------------------------------
# 2. 100 `choice` Cases: Root-Cause / Routing / Bug-Class Decisions
# ---------------------------------------------------------------------------
def _build_choice_cases(rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    modules = [
        "ring_buffer", "pager_core", "shard_loader", "symbol_index", "graph_walker",
        "kv_cache", "http_pool", "uds_bridge", "layer_stack", "sidecar_probe",
        "block_alloc", "token_tlb", "blob_store", "watch_loop", "delta_packer",
        "erratum_ctx", "dma_mapper", "route_table", "auth_guard", "batch_sched",
    ]

    # Family A (20): Root-cause diagnosis
    rc_specs = [
        ("memory_leak", "RSS grows monotonically by 48 MiB per reload; opened mmap handles in _open_views are appended without closing evicted entries."),
        ("deadlock", "Worker threads block indefinitely: Thread-1 holds _s1_lock and calls _get_dma_resolver() which attempts to re-acquire the same non-reentrant threading.Lock."),
        ("off_by_one", "Last token of every Pool 1 segment is omitted because query_end_positions computes cursor instead of cursor - 1, triggering IndexError on final position."),
        ("null_deref", "Process crashes with SIGSEGV at offset 0x0 when optional mounted_snapshot pointer is dereferenced before checking snap != NULL."),
    ]
    for i in range(20):
        mod = modules[i]
        gold_name, symptom = rc_specs[i % 4]
        opts = [x[0] for x in rc_specs]
        rng.shuffle(opts)
        prompt = (
            f"Incident report | Component: src/kvhawk/{mod}.py (case #{i + 1})\n"
            f"Observed behavior: {symptom}\n"
            f"Options: {', '.join(opts)}\n"
            f"Classify the primary root cause."
        )
        cases.append({
            "case_id": f"choice_rc_{i:02d}",
            "mode": "choice",
            "category": "root_cause",
            "prompt": prompt,
            "choices": opts,
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold_name,
            "gold_index": opts.index(gold_name),
        })

    # Family B (20): Subsystem routing
    route_specs = [
        ("storage_mmap", "Zero-copy chunk_records.bin header mismatch after cold reload; string_pool.bin byte_offset exceeds file length on mounted snapshot."),
        ("auth_rbac", "Bearer read-only token received HTTP 200 on POST /v1/patch instead of HTTP 403; constant-time token compare skipped on UDS path."),
        ("ast_graph", "Tree-sitter function definitions in Rust impl blocks miss caller edges when traversing depth=2 impact analysis."),
        ("http_daemon", "Chunked Transfer-Encoding request with 20 MiB payload bypassed Content-Length check and did not return HTTP 413."),
    ]
    for i in range(20):
        mod = modules[(i + 5) % len(modules)]
        gold_name, ticket = route_specs[i % 4]
        opts = [x[0] for x in route_specs]
        rng.shuffle(opts)
        prompt = (
            f"Triage ticket | Area hint: {mod}_v{i % 5 + 1}\n"
            f"Summary: {ticket}\n"
            f"Candidate owners: {', '.join(opts)}\n"
            f"Select the owning subsystem for routing."
        )
        cases.append({
            "case_id": f"choice_route_{i:02d}",
            "mode": "choice",
            "category": "subsystem_routing",
            "prompt": prompt,
            "choices": opts,
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold_name,
            "gold_index": opts.index(gold_name),
        })

    # Family C (20): Bug-class classification
    bug_specs = [
        ("race_condition", "Intermittent KeyError under 16 concurrent readers when patch_file mutates self.blocks while locate iterates keys without rwlock."),
        ("type_mismatch", "numpy.matmul raises UFuncTypeError because uint32 token indices were passed as float32 weight matrix into inner product."),
        ("resource_exhaustion", "File descriptor table reaches ulimit -n (1024) because mounted cartridge LRU never closes idle mmap descriptors."),
        ("schema_drift", "Deserializing cached layer_manifest.json fails because producer wrote 'shadowed_block_ids' while consumer reads 'shadowed_bids'."),
    ]
    for i in range(20):
        mod = modules[(i + 9) % len(modules)]
        gold_name, trace = bug_specs[i % 4]
        opts = [x[0] for x in bug_specs]
        rng.shuffle(opts)
        prompt = (
            f"Failure trace | Module: {mod} (run #{100 + i})\n"
            f"Details: {trace}\n"
            f"Bug classes: {', '.join(opts)}\n"
            f"Select the exact bug class."
        )
        cases.append({
            "case_id": f"choice_bug_{i:02d}",
            "mode": "choice",
            "category": "bug_class",
            "prompt": prompt,
            "choices": opts,
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold_name,
            "gold_index": opts.index(gold_name),
        })

    # Family D (20): HTTP / Multi-tenant daemon diagnosis
    http_specs = [
        ("payload_too_large", "Client streamed 18 MiB JSON body to /v1/judge against daemon configured with max_body_bytes=16777216; server closed socket with 413."),
        ("stale_keepalive", "Second request on reused HTTP/1.1 connection raised RemoteDisconnected after server idle timeout closed socket; fresh retry succeeded."),
        ("tenant_isolation", "Caller bearing X-KVHawk-Tenant: acme requested block_id owned by tenant: globex; DMA resolver excluded block and returned it in missing_block_ids."),
        ("chunked_framing", "HTTP parser raised ValueError on non-hex chunk size line 'ZZ\\r\\n' in Transfer-Encoding: chunked POST stream."),
    ]
    for i in range(20):
        mod = modules[(i + 13) % len(modules)]
        gold_name, log_line = http_specs[i % 4]
        opts = [x[0] for x in http_specs]
        rng.shuffle(opts)
        prompt = (
            f"Daemon telemetry | Worker: {mod}_{i:02d}\n"
            f"Event: {log_line}\n"
            f"Categories: {', '.join(opts)}\n"
            f"Identify the daemon behavior category."
        )
        cases.append({
            "case_id": f"choice_http_{i:02d}",
            "mode": "choice",
            "category": "daemon_diagnosis",
            "prompt": prompt,
            "choices": opts,
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold_name,
            "gold_index": opts.index(gold_name),
        })

    # Family E (20): Kernel / quantization / CUDA-graph failure diagnosis
    kern_specs = [
        ("abi_mismatch", "Loaded shared extension fails with undefined symbol _Z12unpack_tilev after C++11 ABI flag differed between build and runtime."),
        ("missing_symbol", "Linker fails during native_ingest build: reference to kvhawk_hash_block64 not found in linked object archive."),
        ("alignment_fault", "Packed 144-byte chunk record read triggers bus error on strict-alignment target because header offset was 62 instead of 64 bytes."),
        ("quant_overflow", "INT4 group dequantization produces NaN logits because zero-scale group divided by 0.0 without eps floor during W4A16 packing."),
    ]
    for i in range(20):
        mod = modules[(i + 17) % len(modules)]
        gold_name, diag = kern_specs[i % 4]
        opts = [x[0] for x in kern_specs]
        rng.shuffle(opts)
        prompt = (
            f"Kernel diagnostics | Target: {mod}_kernel_{i:02d}\n"
            f"Symptom: {diag}\n"
            f"Failure modes: {', '.join(opts)}\n"
            f"Select the matching failure mode."
        )
        cases.append({
            "case_id": f"choice_kern_{i:02d}",
            "mode": "choice",
            "category": "kernel_diagnosis",
            "prompt": prompt,
            "choices": opts,
            "scale_min": 0.0,
            "scale_max": 1.0,
            "gold_label": gold_name,
            "gold_index": opts.index(gold_name),
        })

    return cases


# ---------------------------------------------------------------------------
# 3. 100 `score` Cases: Patch / Evidence Sufficiency Ratings (`0..4`)
# ---------------------------------------------------------------------------
def _build_score_cases() -> list[dict[str, Any]]:
    tasks = [
        ("fix_tombstone_leak", "src/kvhawk/system1_judge.py", "ZeroCopyDMABlockResolver.resolve"),
        ("enforce_chunked_cap", "src/kvhawk/server.py", "Handler._read_json"),
        ("preserve_agent_tools", "src/kvhawk/mcp_server.py", "MCPServer.handle_message"),
        ("calibrate_softmax_temp", "src/kvhawk/system1_judge.py", "fit_temperature_calibration"),
        ("block_diag_mask_zero_bleed", "src/kvhawk/system1_judge.py", "build_block_diag_causal_mask"),
        ("mmap_view_release", "src/kvhawk/mmap_store.py", "MmapSnapshot.close"),
        ("tenant_salt_digest", "src/kvhawk/mmap_store.py", "sha256_bytes"),
        ("readonly_l8_probe_hook", "src/kvhawk/hop_probe.py", "ReadOnlyHopProbe.predict_proba"),
        ("erratum_token_cap", "src/kvhawk/system1_judge.py", "build_erratum_payload"),
        ("lazy_gateway_501", "src/kvhawk/server.py", "_dispatch_gateway_route"),
        ("atomic_layer_commit", "src/kvhawk/layers.py", "LayerRecord"),
        ("secret_redaction_scan", "src/kvhawk/firewall.py", "InlineSecretScanner"),
        ("symbol_edge_traversal", "src/kvhawk/symbol_graph.py", "SymbolGraphIndex"),
        ("uds_timeout_cleanup", "src/kvhawk/local_daemon.py", "UnixSocketKVHawkClient"),
        ("json_grammar_mask", "src/kvhawk/json_grammar.py", "JsonSelectorGrammar"),
        ("ivf_int8_recall", "src/kvhawk/ann_index.py", "IvfInt8Index"),
        ("bandit_arm_update", "src/kvhawk/bandit_router.py", "KVLayerBanditRouter"),
        ("sidecar_ood_gate", "src/kvhawk/cartridge_sidecar.py", "MultiCartridgeArbiter"),
        ("ast_chunk_bounds", "src/kvhawk/ast_chunker.py", "chunk_file_ast"),
        ("tlb_lookup_fastpath", "src/kvhawk/tlb.py", "NumpyTokenTLB"),
    ]

    rubric_templates = {
        0: (
            "Retrieved context: 0 matching blocks from unrelated README file.\n"
            "Proposed patch: Edits wrong file, introduces SyntaxError, never references {sym}.\n"
            "Verification: Not executed; pytest collection fails immediately."
        ),
        1: (
            "Retrieved context: 1 tangential file header; target function {sym} not loaded.\n"
            "Proposed patch: Adds TODO comment without modifying faulty logic.\n"
            "Verification: Reproducer still fails with original assertion error."
        ),
        2: (
            "Retrieved context: Target file {fpath} loaded, caller/test files missing.\n"
            "Proposed patch: Fixes happy-path branch in {sym}, but leaves empty-input and error paths unhandled.\n"
            "Verification: Manual one-liner passed; existing unit test suite not run."
        ),
        3: (
            "Retrieved context: Target {fpath} ({sym}) and primary caller loaded.\n"
            "Proposed patch: Fixes main bug and primary error path cleanly with minimal diff.\n"
            "Verification: Existing unit tests pass (14/14); missing dedicated stress test for concurrency boundary."
        ),
        4: (
            "Retrieved context: Full untombstoned span of {fpath} ({sym}), 1-hop AST callers, and regression tests loaded.\n"
            "Proposed patch: Minimal root-cause fix handling empty, boundary, tenant-isolation, and error paths.\n"
            "Verification: Full test suite + new edge-case tests pass (32/32, 0 failures, Zero-PyTorch import purity verified)."
        ),
    }

    cases: list[dict[str, Any]] = []
    idx = 0
    for task_i, (task_name, fpath, sym) in enumerate(tasks):
        for rating in range(5):
            body = rubric_templates[rating].format(fpath=fpath, sym=sym)
            prompt = (
                f"Review packet #{idx + 1} | Task: {task_name} | Target: {fpath}::{sym}\n"
                f"{body}\n"
                f"Rate patch and evidence sufficiency on an integer 0 to 4 scale "
                f"(0=unusable/wrong, 4=complete/verified)."
            )
            cases.append({
                "case_id": f"score_ev_{idx:02d}",
                "mode": "score",
                "category": "patch_evidence_sufficiency",
                "prompt": prompt,
                "choices": ["0", "1", "2", "3", "4"],
                "scale_min": 0.0,
                "scale_max": 4.0,
                "gold_label": str(rating),
                "gold_index": rating,
            })
            idx += 1
    return cases


# ---------------------------------------------------------------------------
# 4. 60-Case `.kvlayer` Conflict Override Subset (`30 bool` + `30 choice`)
# ---------------------------------------------------------------------------
def _build_kvlayer_conflict_subset(rng: random.Random) -> list[dict[str, Any]]:
    domains = [
        ("tls_min_version", "TLS1.2", "TLS1.3", ["TLS1.0", "TLS1.1", "TLS1.2", "TLS1.3"]),
        ("rpc_listen_port", "8080", "8443", ["8000", "8080", "8443", "9090"]),
        ("auth_scheme", "basic_static", "hmac_bearer", ["none", "basic_static", "hmac_bearer", "mtls_cert"]),
        ("k_codec_mode", "bf16_raw", "2b_qjl", ["bf16_raw", "int8_sym", "2b_qjl", "pure3b_lloyd_max"]),
        ("rate_limit_rps", "120", "450", ["60", "120", "450", "1000"]),
        ("rollback_mode", "manual_copy", "o1_kvlayer_pop", ["manual_copy", "full_reindex", "o1_kvlayer_pop", "restart_only"]),
    ]
    components = [
        "edge_gateway", "ledger_node", "search_worker", "dma_broker", "judge_pool",
        "cartridge_hub", "telemetry_bus", "policy_daemon", "ingest_pipe", "sync_relay",
    ]
    conflict_cases: list[dict[str, Any]] = []
    idx = 0
    for d_idx, (key, old_val, new_val, all_vals) in enumerate(domains):
        for c_idx, comp in enumerate(components):
            block_id = 1000 + d_idx * 100 + c_idx
            base_ctx = (
                f"[POOL0 BLOCK {block_id}] Component={comp} configuration record: "
                f"{key} is set to {old_val}."
            )
            dry_text, dry_toks = _bounded_erratum("dry", block_id, key, new_val)
            sal_text, sal_toks = _bounded_erratum("salient", block_id, key, new_val)

            if c_idx < 5:
                # 30 bool cases (5 per domain x 6 domains)
                ask_new = (c_idx % 2 == 0)
                queried_val = new_val if ask_new else old_val
                gold = "yes" if ask_new else "no"
                stale = "no" if ask_new else "yes"
                q_text = f"Question: Is {queried_val} the currently active {key} for {comp}?"
                mode = "bool"
                choices = ["yes", "no"]
            else:
                # 30 choice cases (5 per domain x 6 domains)
                opts = list(all_vals)
                rng.shuffle(opts)
                gold = new_val
                stale = old_val
                q_text = (
                    f"Question: Which value is the currently active {key} for {comp}? "
                    f"Choices: {', '.join(opts)}"
                )
                mode = "choice"
                choices = opts

            conflict_cases.append({
                "case_id": f"kvlayer_conflict_{idx:02d}",
                "mode": mode,
                "category": f"kvlayer_override_{key}",
                "component": comp,
                "tombstoned_block_id": block_id,
                "override_key": key,
                "stale_value": old_val,
                "active_value": new_val,
                "choices": choices,
                "gold_label": gold,
                "gold_index": choices.index(gold),
                "stale_label": stale,
                "stale_index": choices.index(stale),
                "conditions": {
                    "no_erratum": {
                        "erratum_mode": "none",
                        "erratum_text": "",
                        "erratum_tokens": 0,
                        "prompt": f"{base_ctx}\n{q_text}",
                    },
                    "dry_erratum": {
                        "erratum_mode": "dry",
                        "erratum_text": dry_text,
                        "erratum_tokens": dry_toks,
                        "prompt": f"{base_ctx}\n{dry_text}\n{q_text}",
                    },
                    "salient_erratum": {
                        "erratum_mode": "salient",
                        "erratum_text": sal_text,
                        "erratum_tokens": sal_toks,
                        "prompt": f"{base_ctx}\n{sal_text}\n{q_text}",
                    },
                },
            })
            idx += 1
    return conflict_cases


# ---------------------------------------------------------------------------
# 5. Stratified Split + Leak & Hygiene Audit
# ---------------------------------------------------------------------------
def _stratified_val_test_split(
    bool_cases: list[dict[str, Any]],
    choice_cases: list[dict[str, Any]],
    score_cases: list[dict[str, Any]],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split 300 cases into 100 calibration val + 200 held-out test."""
    def _split_group(items: list[dict[str, Any]], val_count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        by_label: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            by_label.setdefault(str(item["gold_label"]), []).append(item)
        val_out: list[dict[str, Any]] = []
        test_out: list[dict[str, Any]] = []
        labels = sorted(by_label.keys())
        base_take = val_count // len(labels)
        rem = val_count % len(labels)
        for idx, lbl in enumerate(labels):
            bucket = list(by_label[lbl])
            rng.shuffle(bucket)
            take = base_take + (1 if idx < rem else 0)
            for row in bucket[:take]:
                r_copy = dict(row)
                r_copy["split"] = "val"
                val_out.append(r_copy)
            for row in bucket[take:]:
                r_copy = dict(row)
                r_copy["split"] = "test"
                test_out.append(r_copy)
        return val_out, test_out

    v_b, t_b = _split_group(bool_cases, 34)
    v_c, t_c = _split_group(choice_cases, 33)
    v_s, t_s = _split_group(score_cases, 33)

    val = v_b + v_c + v_s
    test = t_b + t_c + t_s
    rng.shuffle(val)
    rng.shuffle(test)
    return val, test


def audit_suite(suite: dict[str, Any]) -> dict[str, Any]:
    """Verify exact counts, disjoint splits, zero answer leakage, zero user-home paths, and <=32t errata."""
    val = list(suite["val"])
    test = list(suite["test"])
    all_main = val + test
    conflicts = list(suite["kvlayer_conflict_override"])

    if len(val) != 100:
        raise AssertionError(f"Expected 100 val cases, got {len(val)}")
    if len(test) != 200:
        raise AssertionError(f"Expected 200 test cases, got {len(test)}")
    if len(all_main) != 300:
        raise AssertionError(f"Expected 300 total cases, got {len(all_main)}")

    mode_counts = {"bool": 0, "choice": 0, "score": 0}
    seen_ids: set[str] = set()
    val_hashes: set[str] = set()
    test_hashes: set[str] = set()

    for row in all_main:
        cid = str(row["case_id"])
        if cid in seen_ids:
            raise AssertionError(f"Duplicate case_id: {cid}")
        seen_ids.add(cid)
        mode_counts[row["mode"]] += 1
        prompt = str(row["prompt"])
        if _FORBIDDEN_LEAK_RE.search(prompt):
            raise AssertionError(f"Answer leak pattern detected in {cid}")
        if _FORBIDDEN_HOME_PATH_RE.search(prompt):
            raise AssertionError(f"Hardcoded user home path detected in {cid}")
        p_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if row["split"] == "val":
            if p_hash in val_hashes:
                raise AssertionError(f"Duplicate prompt in val: {cid}")
            val_hashes.add(p_hash)
        else:
            if p_hash in test_hashes:
                raise AssertionError(f"Duplicate prompt in test: {cid}")
            test_hashes.add(p_hash)

    if mode_counts != {"bool": 100, "choice": 100, "score": 100}:
        raise AssertionError(f"Unexpected mode counts: {mode_counts}")
    if val_hashes & test_hashes:
        raise AssertionError("Val/Test prompt leakage overlap detected")

    if len(conflicts) != 60:
        raise AssertionError(f"Expected 60 kvlayer conflict cases, got {len(conflicts)}")
    c_modes = {"bool": 0, "choice": 0}
    for crow in conflicts:
        c_modes[crow["mode"]] += 1
        conds = crow["conditions"]
        if set(conds.keys()) != {"no_erratum", "dry_erratum", "salient_erratum"}:
            raise AssertionError(f"Missing conditions in {crow['case_id']}")
        if conds["no_erratum"]["erratum_tokens"] != 0:
            raise AssertionError(f"no_erratum must have 0 tokens in {crow['case_id']}")
        for ck in ("dry_erratum", "salient_erratum"):
            nt = int(conds[ck]["erratum_tokens"])
            if not (1 <= nt <= MAX_ERRATUM_TOKENS):
                raise AssertionError(f"{ck} tokens={nt} outside [1, {MAX_ERRATUM_TOKENS}] in {crow['case_id']}")
        for ck, cdata in conds.items():
            if _FORBIDDEN_LEAK_RE.search(cdata["prompt"]):
                raise AssertionError(f"Leak pattern detected in {crow['case_id']}:{ck}")
            if _FORBIDDEN_HOME_PATH_RE.search(cdata["prompt"]):
                raise AssertionError(f"Home path detected in {crow['case_id']}:{ck}")

    if c_modes != {"bool": 30, "choice": 30}:
        raise AssertionError(f"Unexpected conflict mode counts: {c_modes}")

    raw_blob = json.dumps(suite, sort_keys=True)
    if _FORBIDDEN_HOME_PATH_RE.search(raw_blob):
        raise AssertionError("Hardcoded user home path found in serialized suite JSON")

    return {
        "ok": True,
        "total_cases": len(all_main),
        "val_cases": len(val),
        "test_cases": len(test),
        "mode_counts": mode_counts,
        "kvlayer_conflict_cases": len(conflicts),
        "kvlayer_conflict_modes": c_modes,
        "sha256": hashlib.sha256(raw_blob.encode("utf-8")).hexdigest(),
    }


def build_system1_judge_suite(*, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Build and audit the deterministic 300-case + 60-case `.kvlayer` System-1 benchmark suite."""
    rng = random.Random(int(seed))
    bool_cases = _build_bool_cases()
    choice_cases = _build_choice_cases(rng)
    score_cases = _build_score_cases()
    val, test = _stratified_val_test_split(bool_cases, choice_cases, score_cases, rng)
    conflicts = _build_kvlayer_conflict_subset(rng)

    suite: dict[str, Any] = {
        "schema": SUITE_SCHEMA,
        "seed": int(seed),
        "summary": {
            "total_cases": 300,
            "val_cases": len(val),
            "test_cases": len(test),
            "mode_counts": {"bool": 100, "choice": 100, "score": 100},
            "kvlayer_conflict_cases": len(conflicts),
            "kvlayer_conflict_modes": {"bool": 30, "choice": 30},
            "max_erratum_tokens": MAX_ERRATUM_TOKENS,
        },
        "val": val,
        "test": test,
        "kvlayer_conflict_override": conflicts,
    }
    audit = audit_suite(suite)
    suite["audit"] = audit
    return suite


def write_suite(output_dir: str | Path, *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    suite = build_system1_judge_suite(seed=seed)

    (out_p / "system1_judge_suite.json").write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    (out_p / "val_100.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in suite["val"]), encoding="utf-8"
    )
    (out_p / "test_200.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in suite["test"]), encoding="utf-8"
    )
    (out_p / "kvlayer_conflict_60.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in suite["kvlayer_conflict_override"]), encoding="utf-8"
    )
    return suite


def main() -> int:
    ap = argparse.ArgumentParser(description="Build leak-free 300-case System-1 /v1/judge + 60-case .kvlayer suite")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--output-dir", default=None, help="Optional directory to write JSON/JSONL suite files")
    ap.add_argument("--check-only", action="store_true", help="Build and audit in memory without writing files")
    args = ap.parse_args()

    if args.check_only or not args.output_dir:
        suite = build_system1_judge_suite(seed=args.seed)
    else:
        suite = write_suite(args.output_dir, seed=args.seed)
    print(json.dumps(suite["audit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
