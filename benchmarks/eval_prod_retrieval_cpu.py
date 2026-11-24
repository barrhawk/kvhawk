#!/usr/bin/env python3
"""Self-contained multi-language CPU retrieval evaluation benchmark for KVHawk.

Builds a synthetic temporary multi-language repository/vault spanning:
  - C (.c / .h)
  - Python (.py)
  - TypeScript (.ts)
  - Rust (.rs)
  - Markdown / Obsidian (.md)

Compares:
  1. lexical                (mode="lexical",    ast_chunking=False, expand_graph=False)
  2. lexical_ast_graph      (mode="lexical",    ast_chunking=True,  expand_graph=True)
  3. hybrid_cpu             (mode="hybrid_cpu", ast_chunking=False, expand_graph=False)
  4. hybrid_cpu_ast_graph   (mode="hybrid_cpu", ast_chunking=True,  expand_graph=True)

Supports:
  --offline                 Deterministic zero-network `hash_int8_test` dense mode
  --onnx-preset <preset>    Real ONNX INT8 preset (e.g. minilm, arctic-xs, arctic-s, bge-small)
  --json-out <path>         Write full JSON benchmark report
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure local src/ is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kvhawk.workspace import KVHawkWorkspace

FORBIDDEN_GPU_MODULES = ("torch", "transformers", "triton")


@dataclass(frozen=True)
class EvalQuery:
    qid: str
    language: str
    category: str
    query: str
    expected_paths: tuple[str, ...]


def _current_rss_mib() -> float:
    """Return current process RSS in MiB (cross-platform, zero extra dependencies)."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 2)
        except OSError:
            pass
    try:
        import resource

        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports ru_maxrss in bytes; Linux/BSD report KiB
        if platform.system() == "Darwin":
            return round(raw / (1024.0 * 1024.0), 2)
        return round(raw / 1024.0, 2)
    except Exception:
        return 0.0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    k = (len(ordered) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 3)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 3)


def build_synthetic_corpus() -> tuple[dict[str, str], list[EvalQuery]]:
    """Construct a realistic multi-language corpus (~30 files) and 20 labeled queries."""
    files: dict[str, str] = {
        # -------------------- C subsystem (headers, drivers, distractors) --------------------
        "c_core/include/ring_guard.h": """#ifndef RING_GUARD_H
#define RING_GUARD_H
#include <stdint.h>

struct ring_guard_slot {
    uint32_t seq_epoch;
    uint32_t owner_cpu;
    uint64_t fence_mask;
};

static inline int ring_guard_acquire(struct ring_guard_slot *slot, uint32_t cpu_id) {
    if ((slot->fence_mask & 1ULL) == 0ULL) {
        slot->owner_cpu = cpu_id;
        slot->fence_mask |= 1ULL;
        slot->seq_epoch += 1U;
        return 1;
    }
    return 0;
}

static inline void ring_guard_release(struct ring_guard_slot *slot) {
    slot->fence_mask &= ~1ULL;
}
#endif
""",
        "c_core/drivers/nvme_submit.c": """#include "ring_guard.h"
#include <stdint.h>

int nvme_enqueue_descriptor(struct ring_guard_slot *slot, uint32_t cpu_id, uint64_t lba) {
    if (!ring_guard_acquire(slot, cpu_id)) {
        return -16;
    }
    uint64_t aligned = lba & ~7ULL;
    ring_guard_release(slot);
    return (int)(aligned & 0x7fff);
}
""",
        "c_core/mm/page_evictor.c": """#include <stdint.h>

struct page_frame_entry {
    uint64_t pfn;
    uint32_t age_ticks;
    uint32_t pin_count;
};

int evict_cold_pageframes(struct page_frame_entry *frames, int count, uint32_t horizon) {
    int reclaimed = 0;
    for (int i = 0; i < count; ++i) {
        if (frames[i].pin_count == 0 && frames[i].age_ticks >= horizon) {
            frames[i].pfn = 0ULL;
            frames[i].age_ticks = 0U;
            reclaimed += 1;
        }
    }
    return reclaimed;
}
""",
        "c_core/net/crc32_fast.c": """#include <stdint.h>

uint32_t compute_castagnoli_checksum(const uint8_t *buf, int len) {
    uint32_t crc = 0xffffffffU;
    for (int i = 0; i < len; ++i) {
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0x82f63b78U & (0U - (crc & 1U)));
        }
    }
    return ~crc;
}
""",
        "c_core/sched/timer_wheel.c": """#include <stdint.h>

struct wheel_bucket {
    uint64_t deadline_ns;
    uint32_t active_timers;
};

int advance_timer_wheel(struct wheel_bucket *b, uint64_t now_ns) {
    if (now_ns >= b->deadline_ns && b->active_timers > 0) {
        b->active_timers -= 1;
        return 1;
    }
    return 0;
}
""",
        "c_core/fs/inode_hash.c": """#include <stdint.h>

uint64_t hash_inode_pair(uint64_t dev_id, uint64_t ino) {
    uint64_t x = dev_id * 0x9e3779b97f4a7c15ULL;
    return (x ^ (ino << 13)) ^ (ino >> 7);
}
""",
        # -------------------- Python subsystem --------------------
        "py_services/crypto/merkle_verifier.py": """\"\"\"Merkle digest tree verification for immutable snapshot chunks.\"\"\"
from __future__ import annotations

import hashlib


def verify_merkle_root(leaves: list[bytes], expected_hex: str) -> bool:
    if not leaves:
        return expected_hex == hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"leaf:" + item).digest() for item in leaves]
    while len(level) > 1:
        nxt: list[bytes] = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            nxt.append(hashlib.sha256(b"node:" + left + right).digest())
        level = nxt
    return level[0].hex() == expected_hex
""",
        "py_services/ingest/snapshot_gate.py": """\"\"\"Ingestion gate that validates incoming bundle chunks before mounting.\"\"\"
from __future__ import annotations

from py_services.crypto.merkle_verifier import verify_merkle_root


class SnapshotAdmissionGate:
    def admit_bundle(self, chunks: list[bytes], manifest_digest: str) -> dict:
        valid = verify_merkle_root(chunks, manifest_digest)
        return {"accepted": valid, "chunk_count": len(chunks)}
""",
        "py_services/storage/tombstone_compactor.py": """\"\"\"Background tombstone compaction for append-only block segments.\"\"\"
from __future__ import annotations


class SegmentCompactor:
    def __init__(self, ratio_threshold: float = 0.25):
        self.ratio_threshold = ratio_threshold

    def compact_tombstone_segments(self, live_ids: list[int], dead_ids: set[int]) -> list[int]:
        total = max(1, len(live_ids) + len(dead_ids))
        dead_ratio = len(dead_ids) / float(total)
        if dead_ratio < self.ratio_threshold:
            return list(live_ids)
        return [bid for bid in live_ids if bid not in dead_ids]
""",
        "py_services/billing/invoice_ledger.py": """\"\"\"Double-entry invoice reconciliation helpers.\"\"\"
from __future__ import annotations


def reconcile_settlement_batch(credits: list[int], debits: list[int]) -> int:
    return sum(credits) - sum(debits)
""",
        "py_services/telemetry/histogram_sampler.py": """\"\"\"Fixed-bucket latency histogram tracker.\"\"\"
from __future__ import annotations


class LatencyHistogram:
    def __init__(self):
        self.samples: list[float] = []

    def observe(self, duration_ms: float) -> None:
        self.samples.append(float(duration_ms))
""",
        "py_services/api/rate_limiter.py": """\"\"\"Token-bucket rate throttling guard for HTTP endpoints.\"\"\"
from __future__ import annotations


class TokenBucketThrottle:
    def __init__(self, capacity: int, refill_per_sec: float):
        self.capacity = capacity
        self.tokens = float(capacity)
        self.refill_per_sec = refill_per_sec

    def consume_quota(self, cost: float, elapsed_s: float) -> bool:
        self.tokens = min(float(self.capacity), self.tokens + elapsed_s * self.refill_per_sec)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
""",
        # -------------------- TypeScript subsystem --------------------
        "ts_edge/consensus/quorumCalc.ts": """export interface ReplicaVote {
    nodeId: string;
    term: number;
    granted: boolean;
}

export function computeQuorumThreshold(totalNodes: number): number {
    return Math.floor(totalNodes / 2) + 1;
}

export function evaluateQuorumVotes(votes: ReplicaVote[], totalNodes: number): boolean {
    const needed = computeQuorumThreshold(totalNodes);
    const grantedCount = votes.filter((v) => v.granted).length;
    return grantedCount >= needed;
}
""",
        "ts_edge/consensus/electionCoordinator.ts": """import { evaluateQuorumVotes, ReplicaVote } from "./quorumCalc";

export class ElectionCoordinator {
    finalizeLeaderElection(ballots: ReplicaVote[], clusterSize: number): string {
        const won = evaluateQuorumVotes(ballots, clusterSize);
        return won ? "leader_elected" : "split_vote_retry";
    }
}
""",
        "ts_edge/cache/sessionSerializer.ts": """export interface UserSessionPayload {
    sessionId: string;
    tenantKey: string;
    expiresEpochMs: number;
}

export function serializeSessionEnvelope(payload: UserSessionPayload): string {
    const header = `${payload.tenantKey}:${payload.sessionId}`;
    return `${header}@${payload.expiresEpochMs}`;
}

export function deserializeSessionEnvelope(wire: string): UserSessionPayload {
    const [left, exp] = wire.split("@");
    const [tenantKey, sessionId] = left.split(":");
    return { sessionId, tenantKey, expiresEpochMs: Number(exp) };
}
""",
        "ts_edge/routing/pathMatcher.ts": """export function normalizeRoutePrefix(rawPath: string): string {
    const trimmed = rawPath.trim().replace(/\\/+$/, "");
    return trimmed.startsWith("/") ? trimmed : `/${trimmed}`;
}
""",
        "ts_edge/ui/toastQueue.ts": """export interface ToastBanner {
    id: string;
    severity: "info" | "warn" | "error";
    message: string;
}

export function enqueueToastBanner(queue: ToastBanner[], item: ToastBanner): ToastBanner[] {
    return [...queue.slice(-4), item];
}
""",
        "ts_edge/metrics/spanFormatter.ts": """export function formatTraceSpanId(traceHex: string, spanIndex: number): string {
    return `${traceHex.slice(0, 16)}-${spanIndex.toString(16).padStart(4, "0")}`;
}
""",
        # -------------------- Rust subsystem --------------------
        "rs_engine/src/wal_codec.rs": """pub struct WalFrameHeader {
    pub lsn: u64,
    pub payload_bytes: u32,
    pub crc32c: u32,
}

pub fn encode_wal_frame(lsn: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + payload.len());
    out.extend_from_slice(&lsn.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    let mut acc: u32 = 0x5a5a_1234;
    for b in payload {
        acc = acc.rotate_left(5) ^ (*b as u32);
    }
    out.extend_from_slice(&acc.to_le_bytes());
    out.extend_from_slice(payload);
    out
}
""",
        "rs_engine/src/journal_writer.rs": """use crate::wal_codec::encode_wal_frame;

pub struct JournalWriter {
    pub next_lsn: u64,
}

impl JournalWriter {
    pub fn append_journal_record(&mut self, data: &[u8]) -> Vec<u8> {
        let lsn = self.next_lsn;
        self.next_lsn += 1;
        encode_wal_frame(lsn, data)
    }
}
""",
        "rs_engine/src/bloom_filter.rs": """pub struct PartitionBloomFilter {
    bits: Vec<u64>,
    seed: u64,
}

impl PartitionBloomFilter {
    pub fn probe_bloom_membership(&self, key_hash: u64) -> bool {
        if self.bits.is_empty() {
            return false;
        }
        let mixed = key_hash.wrapping_mul(self.seed ^ 0x9e37_79b9_7f4a_7c15);
        let word = (mixed as usize) % self.bits.len();
        let bit = ((mixed >> 17) as usize) & 63;
        ((self.bits[word] >> bit) & 1) == 1
    }
}
""",
        "rs_engine/src/config_loader.rs": """pub struct EngineSettings {
    pub max_open_segments: usize,
    pub fsync_interval_ms: u64,
}

pub fn default_engine_settings() -> EngineSettings {
    EngineSettings {
        max_open_segments: 128,
        fsync_interval_ms: 250,
    }
}
""",
        "rs_engine/src/arena_pool.rs": """pub struct SlabArena {
    pub capacity_bytes: usize,
    pub allocated_bytes: usize,
}

impl SlabArena {
    pub fn remaining_slab_bytes(&self) -> usize {
        self.capacity_bytes.saturating_sub(self.allocated_bytes)
    }
}
""",
        "rs_engine/src/metrics_counter.rs": """pub struct AtomicCounterSnapshot {
    pub reads: u64,
    pub writes: u64,
}

pub fn merge_counter_snapshots(a: &AtomicCounterSnapshot, b: &AtomicCounterSnapshot) -> AtomicCounterSnapshot {
    AtomicCounterSnapshot {
        reads: a.reads + b.reads,
        writes: a.writes + b.writes,
    }
}
""",
        # -------------------- Markdown / Obsidian vault --------------------
        "vault/adrs/ADR-014-zero-copy-mmap.md": """---
tags: [architecture, storage, mmap]
status: accepted
---
# ADR-014: Zero-Copy Binary Mmap Cartridge Layout

Related: [[ADR-019-ed25519-signing]], [[Runbook-Cold-Boot-Recovery]]

We store quantized INT8 dense matrices and compressed CSR postings directly in
aligned `.kvhawk/` mmap files so warm restarts map pages into virtual address
space without deserializing JSON arrays or re-embedding unchanged files.
""",
        "vault/adrs/ADR-019-ed25519-signing.md": """---
tags: [security, oci, provenance]
status: accepted
---
# ADR-019: Ed25519 Detached Signatures for Portable Memory Images

Related: [[ADR-014-zero-copy-mmap]], [[Security-Supply-Chain-Checklist]]

Every `.kvimage` published to an OCI v2 artifact registry carries a canonical
SHA-256 manifest digest signed with an Ed25519 private key. Consumers enforce
`require_signature=True` before mounting untrusted external cartridges.
""",
        "vault/runbooks/Runbook-Cold-Boot-Recovery.md": """# Runbook: Cold-Boot Recovery and Cache Rehydration

Links: [[ADR-014-zero-copy-mmap]], [[Incident-2026-09-Stale-Overlay]]

When a container restarts after an unexpected node preemption:
1. Verify `kvhawkd` responds 200 OK on `/health`.
2. Confirm mmap cache magic header and blob SHA-256 checksums match disk.
3. Replay pending overlay layers in chronological order before serving traffic.
""",
        "vault/incidents/Incident-2026-09-Stale-Overlay.md": """# Incident 2026-09: Stale Overlay Tombstone Drift

Backlinks: [[Runbook-Cold-Boot-Recovery]]

Root cause: a hot-patched branch layer was popped without invalidating cached
query descriptors, causing obsolete line citations to surface during brief
generation. Fixed by bumping the workspace generation epoch on every pop_layer.
""",
        "vault/notes/Onboarding-Local-Dev.md": """# Local Developer Onboarding Checklist

Install Python 3.12, run `pytest`, and verify `kvhawk --help` runs without GPU
packages installed. Keep local scratch artifacts outside tracked directories.
""",
        "vault/notes/Release-Checklist-v03.md": """# Release Checklist v0.3

- Confirm multi-OS CI matrix green across Ubuntu, macOS, and Windows.
- Confirm frozen Stage-1 and Stage-2.5 SHA-256 receipts validate cleanly.
- Build and smoke-test the slim non-root Docker runtime image.
""",
    }

    queries: list[EvalQuery] = [
        # ---- C queries (4) ----
        EvalQuery(
            qid="c_direct_evictor",
            language="c",
            category="direct_symbol",
            query="evict_cold_pageframes reclaim unpinned page frames by age horizon",
            expected_paths=("c_core/mm/page_evictor.c",),
        ),
        EvalQuery(
            qid="c_direct_crc",
            language="c",
            category="direct_symbol",
            query="compute_castagnoli_checksum CRC32 polynomial 0x82f63b78",
            expected_paths=("c_core/net/crc32_fast.c",),
        ),
        EvalQuery(
            qid="c_morph_eviction",
            language="c",
            category="morphological",
            query="pageframe eviction reclamation aging horizon unpinned frames",
            expected_paths=("c_core/mm/page_evictor.c",),
        ),
        EvalQuery(
            qid="c_graph_callee",
            language="c",
            category="cross_file_graph",
            query="nvme_enqueue_descriptor lock helper implementation fence_mask",
            expected_paths=("c_core/include/ring_guard.h",),
        ),
        # ---- Python queries (4) ----
        EvalQuery(
            qid="py_direct_compactor",
            language="python",
            category="direct_symbol",
            query="compact_tombstone_segments dead ratio threshold SegmentCompactor",
            expected_paths=("py_services/storage/tombstone_compactor.py",),
        ),
        EvalQuery(
            qid="py_direct_throttle",
            language="python",
            category="direct_symbol",
            query="TokenBucketThrottle consume_quota refill rate limiter",
            expected_paths=("py_services/api/rate_limiter.py",),
        ),
        EvalQuery(
            qid="py_morph_throttling",
            language="python",
            category="morphological",
            query="throttling quota consumption refilling token bucket capacity",
            expected_paths=("py_services/api/rate_limiter.py",),
        ),
        EvalQuery(
            qid="py_graph_callee",
            language="python",
            category="cross_file_graph",
            query="SnapshotAdmissionGate admit_bundle digest tree verification",
            expected_paths=("py_services/crypto/merkle_verifier.py",),
        ),
        # ---- TypeScript queries (4) ----
        EvalQuery(
            qid="ts_direct_serializer",
            language="typescript",
            category="direct_symbol",
            query="serializeSessionEnvelope deserializeSessionEnvelope UserSessionPayload",
            expected_paths=("ts_edge/cache/sessionSerializer.ts",),
        ),
        EvalQuery(
            qid="ts_direct_quorum",
            language="typescript",
            category="direct_symbol",
            query="computeQuorumThreshold evaluateQuorumVotes ReplicaVote",
            expected_paths=("ts_edge/consensus/quorumCalc.ts",),
        ),
        EvalQuery(
            qid="ts_morph_serialization",
            language="typescript",
            category="morphological",
            query="session serialization deserialization envelope tenant expiration",
            expected_paths=("ts_edge/cache/sessionSerializer.ts",),
        ),
        EvalQuery(
            qid="ts_graph_callee",
            language="typescript",
            category="cross_file_graph",
            query="ElectionCoordinator finalizeLeaderElection ballot majority threshold",
            expected_paths=("ts_edge/consensus/quorumCalc.ts",),
        ),
        # ---- Rust queries (4) ----
        EvalQuery(
            qid="rs_direct_bloom",
            language="rust",
            category="direct_symbol",
            query="PartitionBloomFilter probe_bloom_membership bitmask",
            expected_paths=("rs_engine/src/bloom_filter.rs",),
        ),
        EvalQuery(
            qid="rs_direct_wal",
            language="rust",
            category="direct_symbol",
            query="encode_wal_frame WalFrameHeader little endian lsn crc32c",
            expected_paths=("rs_engine/src/wal_codec.rs",),
        ),
        EvalQuery(
            qid="rs_morph_probing",
            language="rust",
            category="morphological",
            query="bloom filtering membership probing hashed partition bits",
            expected_paths=("rs_engine/src/bloom_filter.rs",),
        ),
        EvalQuery(
            qid="rs_graph_callee",
            language="rust",
            category="cross_file_graph",
            query="JournalWriter append_journal_record wire framing encoder",
            expected_paths=("rs_engine/src/wal_codec.rs",),
        ),
        # ---- Markdown / Obsidian queries (4) ----
        EvalQuery(
            qid="md_direct_mmap",
            language="markdown",
            category="direct_symbol",
            query="ADR-014 zero-copy binary mmap cartridge CSR postings",
            expected_paths=("vault/adrs/ADR-014-zero-copy-mmap.md",),
        ),
        EvalQuery(
            qid="md_direct_ed25519",
            language="markdown",
            category="direct_symbol",
            query="ADR-019 Ed25519 detached signature require_signature OCI",
            expected_paths=("vault/adrs/ADR-019-ed25519-signing.md",),
        ),
        EvalQuery(
            qid="md_direct_runbook",
            language="markdown",
            category="direct_symbol",
            query="cold boot recovery preemption health endpoint overlay replay",
            expected_paths=("vault/runbooks/Runbook-Cold-Boot-Recovery.md",),
        ),
        EvalQuery(
            qid="md_morph_tombstone_incident",
            language="markdown",
            category="morphological",
            query="obsolete citation drifting overlay popping generation invalidating",
            expected_paths=("vault/incidents/Incident-2026-09-Stale-Overlay.md",),
        ),
    ]
    return files, queries


def _evaluate_arm(
    repo_dir: Path,
    queries: list[EvalQuery],
    *,
    arm_name: str,
    mode: str,
    dense_model: str | None,
    ast_chunking: bool,
    expand_graph: bool,
    top_k: int,
) -> dict[str, Any]:
    t_mount0 = time.perf_counter()
    ws = KVHawkWorkspace(
        repo_path=repo_dir,
        mode=mode,
        dense_model=dense_model,
        ast_chunking=ast_chunking,
        persist=False,
        watch=False,
        git_layers=False,
    )
    mount_ms = round((time.perf_counter() - t_mount0) * 1000.0, 2)

    try:
        recalls: list[float] = []
        mrrs: list[float] = []
        latencies_ms: list[float] = []
        by_lang: dict[str, dict[str, list[float]]] = {}
        per_query: list[dict[str, Any]] = []

        for q in queries:
            t_q0 = time.perf_counter()
            res = ws.locate(q.query, top_k=top_k, expand_graph=expand_graph)
            q_ms = (time.perf_counter() - t_q0) * 1000.0
            latencies_ms.append(q_ms)

            hits = res.get("hits", [])[:top_k]
            hit_paths = [str(h.get("rel_path", "")) for h in hits]
            expected = set(q.expected_paths)

            matched = expected.intersection(hit_paths)
            recall = len(matched) / float(len(expected)) if expected else 1.0

            rr = 0.0
            for rank_idx, hp in enumerate(hit_paths, start=1):
                if hp in expected:
                    rr = 1.0 / float(rank_idx)
                    break

            recalls.append(recall)
            mrrs.append(rr)
            bucket = by_lang.setdefault(q.language, {"recall": [], "mrr": []})
            bucket["recall"].append(recall)
            bucket["mrr"].append(rr)

            per_query.append({
                "qid": q.qid,
                "language": q.language,
                "category": q.category,
                "recall": round(recall, 4),
                "rr": round(rr, 4),
                "query_ms": round(q_ms, 3),
                "top_paths": hit_paths,
                "expected_paths": list(q.expected_paths),
            })

        ws_stats = ws.stats()
        per_lang_summary = {
            lang: {
                "recall_at_5": round(statistics.fmean(vals["recall"]), 4),
                "mrr": round(statistics.fmean(vals["mrr"]), 4),
                "n_queries": len(vals["recall"]),
            }
            for lang, vals in sorted(by_lang.items())
        }

        return {
            "arm": arm_name,
            "mode": mode,
            "dense_model": dense_model,
            "ast_chunking": ast_chunking,
            "expand_graph": expand_graph,
            "top_k": top_k,
            "n_queries": len(queries),
            "recall_at_5": round(statistics.fmean(recalls), 4) if recalls else 0.0,
            "mrr": round(statistics.fmean(mrrs), 4) if mrrs else 0.0,
            "p50_query_ms": _percentile(latencies_ms, 50.0),
            "p95_query_ms": _percentile(latencies_ms, 95.0),
            "mount_ms": mount_ms,
            "rss_mib": _current_rss_mib(),
            "per_language": per_lang_summary,
            "workspace_stats": {
                "n_blocks": ws_stats.get("n_blocks", 0),
                "ast_parsed_files": ws_stats.get("ast_parsed_files", 0),
                "n_symbols": ws_stats.get("n_symbols", 0),
                "n_graph_edges": ws_stats.get("n_graph_edges", 0),
                "dense_model": ws_stats.get("dense_model"),
            },
            "per_query": per_query,
        }
    finally:
        ws.close()


def run_benchmark(
    *,
    offline: bool = True,
    onnx_preset: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Execute the 4-arm multi-language retrieval benchmark in a temporary workspace."""
    if onnx_preset:
        dense_model = onnx_preset
        offline_used = dense_model == "hash_int8_test"
    elif offline:
        dense_model = "hash_int8_test"
        offline_used = True
    else:
        dense_model = "minilm"
        offline_used = False

    corpus, queries = build_synthetic_corpus()

    with tempfile.TemporaryDirectory(prefix="kvhawk_eval_prod_") as tmp_dir:
        repo_root = Path(tmp_dir) / "polyglot_repo"
        for rel_path, content in corpus.items():
            dst = repo_root / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")

        arm_specs = [
            ("lexical", "lexical", None, False, False),
            ("lexical_ast_graph", "lexical", None, True, True),
            ("hybrid_cpu", "hybrid_cpu", dense_model, False, False),
            ("hybrid_cpu_ast_graph", "hybrid_cpu", dense_model, True, True),
        ]
        arms: dict[str, dict[str, Any]] = {}
        for arm_name, mode, d_model, ast_flag, graph_flag in arm_specs:
            arms[arm_name] = _evaluate_arm(
                repo_root,
                queries,
                arm_name=arm_name,
                mode=mode,
                dense_model=d_model,
                ast_chunking=ast_flag,
                expand_graph=graph_flag,
                top_k=top_k,
            )

    leaked_gpu = [m for m in FORBIDDEN_GPU_MODULES if m in sys.modules]
    return {
        "benchmark": "eval_prod_retrieval_cpu",
        "offline": offline_used,
        "dense_model": dense_model,
        "top_k": top_k,
        "n_files": len(corpus),
        "n_queries": len(queries),
        "languages": sorted({q.language for q in queries}),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "rss_mib": _current_rss_mib(),
        "forbidden_gpu_modules_loaded": leaked_gpu,
        "arms": arms,
    }


def _format_table(report: dict[str, Any]) -> str:
    lines = [
        f"KVHawk Multi-Language CPU Retrieval Benchmark "
        f"(files={report['n_files']}, queries={report['n_queries']}, "
        f"dense={report['dense_model']}, offline={report['offline']})",
        "-" * 96,
        f"{'Arm':<24} {'Recall@5':>9} {'MRR':>8} {'p50 ms':>8} {'p95 ms':>8} {'Mount ms':>10} {'RSS MiB':>9}",
        "-" * 96,
    ]
    for arm_name, data in report["arms"].items():
        lines.append(
            f"{arm_name:<24} "
            f"{data['recall_at_5']:>9.4f} "
            f"{data['mrr']:>8.4f} "
            f"{data['p50_query_ms']:>8.3f} "
            f"{data['p95_query_ms']:>8.3f} "
            f"{data['mount_ms']:>10.2f} "
            f"{data['rss_mib']:>9.2f}"
        )
    lines.append("-" * 96)
    lines.append(
        f"GPU modules loaded: {report['forbidden_gpu_modules_loaded']} | "
        f"Languages: {', '.join(report['languages'])}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="KVHawk multi-language CPU retrieval evaluation benchmark (C/Python/TypeScript/Rust/Markdown)"
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic zero-network hash_int8_test dense mode",
    )
    ap.add_argument(
        "--onnx-preset",
        default=None,
        help="Real ONNX INT8 model preset (minilm, arctic-xs, arctic-s, bge-small) or repo ID",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Evaluation cutoff K (default: 5)",
    )
    ap.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write structured JSON benchmark output",
    )
    args = ap.parse_args(argv)

    use_offline = bool(args.offline or not args.onnx_preset)
    report = run_benchmark(
        offline=use_offline,
        onnx_preset=args.onnx_preset,
        top_k=max(1, int(args.top_k)),
    )
    print(_format_table(report))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
