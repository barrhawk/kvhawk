"""v0.7.4 Multi-Commit 'Live Repo Drift' Workday Benchmark on Live Colab L4.

Proves KVHawk's core day-to-day value on a real ~26K-token Python codebase
(10 `src/kvhawk/*.py` files organized as 9 paged 4K per-file `.kvimage` segments
+ 1 live-tail file) replayed across 25 consecutive developer commits (1-3 files
touched per commit) and 100 live GPU turns (4 questions/commit: 2 drift/freshness
+ 2 untouched-file stability):

  - Arm A: KVHawk Incremental (4K per-file `.kvimage`, re-mint ONLY touched files
           per commit + `.kvlayer` Pool-0 swap + periodic LSM compaction every
           5 commits via `BackgroundKVLSMCompactor`).
  - Arm B: Frozen Stale Control (t=0 `.kvimage`, no `.kvlayer` update; queried at
           commits 5, 10, 15, 20, 25 = 20 turns to prove drift sensitivity).
  - Arm C: Stateless 8K Flat BF16 RAG Baseline (fresh ~8K BF16 prefill per query
           over updated files; commits 1, 5, 10, 15, 20, 25 = 24 turns + 100-turn
           cumulative projection).
  - Arm D: Full ~26K BF16 Prefill Baseline (fresh full-repo BF16 prefill per
           query; commits 1, 10, 18, 25 = 16 turns + 100-turn projection).

Importing this module never imports torch / triton / transformers (Zero-PyTorch
CPU default). Run `--dry-run-cpu` to verify the 25-commit timeline, grader, and
LSM compaction without a GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from kvhawk.kv_lsm_compactor import BackgroundKVLSMCompactor, LSMCompactionConfig

BENCHMARK_SCHEMA = "kvhawk.v074.live_repo_drift/v1"
DEFAULT_MODEL_ID = "google/gemma-4-26B-A4B-it"
DEFAULT_MAX_NEW_TOKENS = 36
DEFAULT_SEGMENT_MAX_TOKENS = 4096
DEFAULT_RAG_BUDGET_TOKENS = 8192
EST_CHARS_PER_TOKEN = 3.3
TRUNCATE_MAX_CHARS = 10500

PAGED_FILES: tuple[str, ...] = (
    "src/kvhawk/watcher.py",
    "src/kvhawk/json_grammar.py",
    "src/kvhawk/git_layers.py",
    "src/kvhawk/firewall.py",
    "src/kvhawk/ops.py",
    "src/kvhawk/tlb.py",
    "src/kvhawk/local_daemon.py",
    "src/kvhawk/bandit_router.py",
    "src/kvhawk/kv_lsm_compactor.py",
)
TAIL_FILE = "src/kvhawk/layers.py"
ALL_FILES: tuple[str, ...] = PAGED_FILES + (TAIL_FILE,)

ARM_B_COMMITS: tuple[int, ...] = (5, 10, 15, 20, 25)
ARM_C_COMMITS: tuple[int, ...] = (1, 5, 10, 15, 20, 25)
ARM_D_COMMITS: tuple[int, ...] = (1, 10, 18, 25)
COMPACTION_INTERVAL = 5

HEADER_TEXT = (
    "You are a senior systems engineer answering precise code questions about the "
    "KVHawk Python repository. Below is the current snapshot of 10 source files: "
    "src/kvhawk/watcher.py (debounced filesystem watcher), "
    "src/kvhawk/json_grammar.py (JSON selector grammar constraints), "
    "src/kvhawk/git_layers.py (git delta layer synchronization), "
    "src/kvhawk/firewall.py (secret and ignore path firewall), "
    "src/kvhawk/ops.py (diagnostics, doctor checks, ONNX model pulls), "
    "src/kvhawk/tlb.py (sharded composite block IDs and token TLB), "
    "src/kvhawk/local_daemon.py (Unix domain socket workspace multiplexer), "
    "src/kvhawk/bandit_router.py (KV layer bandit routing policies), "
    "src/kvhawk/kv_lsm_compactor.py (background LSM .kvlayer compactor), and "
    "src/kvhawk/layers.py (KV layer record schema and block ID strides). "
    "Each excerpt begins with '# FILE: <path>'. Always answer from the CURRENT "
    "code shown below in one concise sentence with exact identifiers or values.\n\n"
    "=== REPOSITORY SNAPSHOT ===\n"
)
QUESTION_TEMPLATE = "=== END SNAPSHOT ===\n\nQuestion: {q}\nAnswer in one concise sentence."


def _log(msg: str) -> None:
    print(f"[v074-drift] {msg}", flush=True)


def _est_tokens(text: str) -> int:
    return int(math.ceil(len(text) / EST_CHARS_PER_TOKEN))


def _truncate_at_top_level(text: str, max_chars: int) -> str:
    """Truncate a Python file cleanly near max_chars at a line boundary."""
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    acc = 0
    best = 0
    fallback = 0
    for i, line in enumerate(lines):
        acc += len(line) + 1
        if acc > max_chars:
            break
        fallback = i + 1
        if acc >= int(0.75 * max_chars) and (not line.strip() or line.startswith(("def ", "class ", "    def "))):
            best = i + 1
    cut = best if best > 0 else max(1, fallback)
    return "\n".join(lines[:cut]).rstrip() + "\n"


def format_file_segment(rel_path: str, body: str) -> str:
    n_lines = len(body.splitlines())
    return f"# FILE: {rel_path} (lines 1-{n_lines})\n{body.rstrip()}\n\n"


def load_base_repo_snapshot(repo_root: str | Path) -> dict[str, str]:
    """Load the 10 real `kvhawk` Python files as the deterministic t=0 snapshot."""
    root = Path(repo_root).resolve()
    snap: dict[str, str] = {}
    for rel in ALL_FILES:
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Required repo file missing: {fp}")
        raw = fp.read_text(encoding="utf-8")
        if rel in PAGED_FILES and len(raw) > 12500:
            raw = _truncate_at_top_level(raw, TRUNCATE_MAX_CHARS)
        snap[rel] = raw
    return snap


# ---------------------------------------------------------------------------
# Deterministic 25-commit refactor / edit timeline + 100 grounded questions
# ---------------------------------------------------------------------------
STABILITY_POOL: tuple[dict[str, Any], ...] = (
    {
        "file": "src/kvhawk/layers.py",
        "question": "In src/kvhawk/layers.py, what is the integer value of KVLAYER_BID_STRIDE?",
        "expected_new": ("100_000_000", "100000000", "100,000,000"),
    },
    {
        "file": "src/kvhawk/layers.py",
        "question": "In src/kvhawk/layers.py, what is the string value of KVLAYER_SCHEMA?",
        "expected_new": ("kvhawk.kvlayer/v1",),
    },
    {
        "file": "src/kvhawk/git_layers.py",
        "question": "In src/kvhawk/git_layers.py, what function checks whether a directory is a git repository?",
        "expected_new": ("is_git_repo",),
    },
    {
        "file": "src/kvhawk/git_layers.py",
        "question": "In src/kvhawk/git_layers.py, what function resolves the path to the .git directory?",
        "expected_new": ("git_dir",),
    },
    {
        "file": "src/kvhawk/json_grammar.py",
        "question": "In src/kvhawk/json_grammar.py, what helper function evicts a key from the vocab cache?",
        "expected_new": ("_evict_vocab_key",),
    },
    {
        "file": "src/kvhawk/firewall.py",
        "question": "In src/kvhawk/firewall.py, what function compiles the secret glob regex?",
        "expected_new": ("_compile_secret_glob_regex",),
    },
    {
        "file": "src/kvhawk/tlb.py",
        "question": "In src/kvhawk/tlb.py, what constant holds the bitmask derived from SHARD_LOCAL_BITS?",
        "expected_new": ("SHARD_LOCAL_MASK",),
    },
    {
        "file": "src/kvhawk/local_daemon.py",
        "question": "In src/kvhawk/local_daemon.py, what internal class stores a cached workspace entry with __slots__?",
        "expected_new": ("_WorkspaceEntry",),
    },
    {
        "file": "src/kvhawk/kv_lsm_compactor.py",
        "question": "In src/kvhawk/kv_lsm_compactor.py, what dataclass represents an immutable versioned snapshot of Pool 0 and .kvlayer state?",
        "expected_new": ("KVSlabGeneration",),
    },
    {
        "file": "src/kvhawk/watcher.py",
        "question": "In src/kvhawk/watcher.py, what event handler class subclasses FileSystemEventHandler?",
        "expected_new": ("_DebouncedEventHandler",),
    },
)


def _replace_required(text: str, old: str, new: str, *, count: int = -1, label: str = "") -> str:
    if old not in text:
        raise ValueError(f"Commit edit failed ({label}): pattern {old!r} not found")
    return text.replace(old, new, count) if count > 0 else text.replace(old, new)


def _extract_top_level_def(text: str, func_name: str) -> tuple[str, str]:
    """Remove a top-level `def func_name(...): ...` block and return (remaining_text, extracted_block)."""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if re.match(rf"^def\s+{re.escape(func_name)}\s*\(", ln):
            start = i
            break
    if start is None:
        raise ValueError(f"Function {func_name!r} not found for move")
    end = len(lines)
    for j in range(start + 1, len(lines)):
        ln = lines[j]
        if ln and not ln[0].isspace() and not ln.startswith("#"):
            end = j
            break
    block = "\n".join(lines[start:end]).rstrip() + "\n"
    remaining = "\n".join(lines[:start] + lines[end:]).rstrip() + "\n"
    return remaining, block


def _insert_after_imports(text: str, block: str) -> str:
    """Insert a moved function cleanly near the top of a target module."""
    lines = text.splitlines()
    insert_at = 0
    for i, ln in enumerate(lines):
        if ln.startswith(("def ", "class ", "async def ")):
            insert_at = i
            break
    if insert_at == 0:
        return text.rstrip() + "\n\n\n" + block
    return "\n".join(lines[:insert_at]) + "\n\n" + block.rstrip() + "\n\n\n" + "\n".join(lines[insert_at:]) + "\n"


def _commit_specs() -> list[dict[str, Any]]:
    """25 realistic sequential commits (1-3 files each) covering renames, defaults, moves, and wiring."""
    return [
        {
            "commit_id": "c01",
            "category": "default_and_rename",
            "summary": "watcher.py: bump debounce_ms 75->180 and rename _is_git_trigger_path -> is_repo_git_trigger",
            "edits": [
                ("replace", "src/kvhawk/watcher.py", "debounce_ms: int = 75", "debounce_ms: int = 180", 1),
                ("replace", "src/kvhawk/watcher.py", "_is_git_trigger_path", "is_repo_git_trigger", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/watcher.py"],
                    "question": "In src/kvhawk/watcher.py, what is the default value of debounce_ms in the watcher constructor?",
                    "expected_new": ["180"],
                    "stale_old": ["75"],
                },
                {
                    "target_files": ["src/kvhawk/watcher.py"],
                    "question": "In src/kvhawk/watcher.py, what is the exact name of the helper function that checks whether a relative posix path is a git trigger path?",
                    "expected_new": ["is_repo_git_trigger"],
                    "stale_old": ["_is_git_trigger_path"],
                },
            ],
        },
        {
            "commit_id": "c02",
            "category": "constant_and_rename",
            "summary": "json_grammar.py: raise _VOCAB_FALLBACK_MAX 16->48 and rename clear_vocab_cache -> purge_grammar_vocab_cache",
            "edits": [
                ("replace", "src/kvhawk/json_grammar.py", "_VOCAB_FALLBACK_MAX = 16", "_VOCAB_FALLBACK_MAX = 48", 1),
                ("replace", "src/kvhawk/json_grammar.py", "clear_vocab_cache", "purge_grammar_vocab_cache", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/json_grammar.py"],
                    "question": "In src/kvhawk/json_grammar.py, what is the integer value of _VOCAB_FALLBACK_MAX?",
                    "expected_new": ["48"],
                    "stale_old": ["16"],
                },
                {
                    "target_files": ["src/kvhawk/json_grammar.py"],
                    "question": "In src/kvhawk/json_grammar.py, what public function clears the vocab cache?",
                    "expected_new": ["purge_grammar_vocab_cache"],
                    "stale_old": ["clear_vocab_cache"],
                },
            ],
        },
        {
            "commit_id": "c03",
            "category": "default_and_rename",
            "summary": "git_layers.py: raise _run_git timeout_s 15.0->42.0 and rename git_head_sha -> resolve_head_commit_sha",
            "edits": [
                ("replace", "src/kvhawk/git_layers.py", "timeout_s: float = 15.0", "timeout_s: float = 42.0", 1),
                ("replace", "src/kvhawk/git_layers.py", "git_head_sha", "resolve_head_commit_sha", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/git_layers.py"],
                    "question": "In src/kvhawk/git_layers.py, what is the default timeout_s parameter in _run_git?",
                    "expected_new": ["42.0", "42"],
                    "stale_old": ["15.0", "15"],
                },
                {
                    "target_files": ["src/kvhawk/git_layers.py"],
                    "question": "In src/kvhawk/git_layers.py, what function resolves and returns the current git HEAD commit SHA?",
                    "expected_new": ["resolve_head_commit_sha"],
                    "stale_old": ["git_head_sha"],
                },
            ],
        },
        {
            "commit_id": "c04",
            "category": "constant_and_rename",
            "summary": "tlb.py: change SHARD_LOCAL_BITS 32->28 and rename encode_composite_bid -> pack_sharded_block_id",
            "edits": [
                ("replace", "src/kvhawk/tlb.py", "SHARD_LOCAL_BITS = 32", "SHARD_LOCAL_BITS = 28", 1),
                ("replace", "src/kvhawk/tlb.py", "encode_composite_bid", "pack_sharded_block_id", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/tlb.py"],
                    "question": "In src/kvhawk/tlb.py, what is the integer value of SHARD_LOCAL_BITS?",
                    "expected_new": ["28"],
                    "stale_old": ["32"],
                },
                {
                    "target_files": ["src/kvhawk/tlb.py"],
                    "question": "In src/kvhawk/tlb.py, what function encodes a (shard_id, local_bid) pair into a composite block ID?",
                    "expected_new": ["pack_sharded_block_id"],
                    "stale_old": ["encode_composite_bid"],
                },
            ],
        },
        {
            "commit_id": "c05",
            "category": "default_param",
            "summary": "kv_lsm_compactor.py: raise tombstone_ratio_watermark 0.15->0.35 and max_erratum_blocks 8->24",
            "edits": [
                ("replace", "src/kvhawk/kv_lsm_compactor.py", "tombstone_ratio_watermark: float = 0.15", "tombstone_ratio_watermark: float = 0.35", 1),
                ("replace", "src/kvhawk/kv_lsm_compactor.py", "max_erratum_blocks: int = 8", "max_erratum_blocks: int = 24", 1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the default value of tombstone_ratio_watermark in LSMCompactionConfig?",
                    "expected_new": ["0.35"],
                    "stale_old": ["0.15"],
                },
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the default value of max_erratum_blocks in LSMCompactionConfig?",
                    "expected_new": ["24"],
                    "stale_old": ["8"],
                },
            ],
        },
        {
            "commit_id": "c06",
            "category": "move_helper",
            "summary": "Move git_lock_active from git_layers.py to watcher.py and bump debounce_ms 180->240",
            "edits": [
                ("move_func", "src/kvhawk/git_layers.py", "src/kvhawk/watcher.py", "git_lock_active"),
                ("replace", "src/kvhawk/watcher.py", "debounce_ms: int = 180", "debounce_ms: int = 240", 1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/watcher.py", "src/kvhawk/git_layers.py"],
                    "question": "In which file is the function git_lock_active currently defined?",
                    "expected_new": ["watcher.py"],
                    "stale_old": ["git_layers.py"],
                },
                {
                    "target_files": ["src/kvhawk/watcher.py"],
                    "question": "In src/kvhawk/watcher.py, what is the default value of debounce_ms in the watcher constructor?",
                    "expected_new": ["240"],
                    "stale_old": ["180", "75"],
                },
            ],
        },
        {
            "commit_id": "c07",
            "category": "schema_and_rename",
            "summary": "bandit_router.py: bump BANDIT_ROUTER_SCHEMA v1->v2 and rename verifier_reward_from_verdict -> score_verdict_reward",
            "edits": [
                ("replace", "src/kvhawk/bandit_router.py", 'BANDIT_ROUTER_SCHEMA = "kvhawk.bandit_router/v1"', 'BANDIT_ROUTER_SCHEMA = "kvhawk.bandit_router/v2"', 1),
                ("replace", "src/kvhawk/bandit_router.py", "verifier_reward_from_verdict", "score_verdict_reward", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/bandit_router.py"],
                    "question": "In src/kvhawk/bandit_router.py, what is the string value of BANDIT_ROUTER_SCHEMA?",
                    "expected_new": ["kvhawk.bandit_router/v2"],
                    "stale_old": ["kvhawk.bandit_router/v1"],
                },
                {
                    "target_files": ["src/kvhawk/bandit_router.py"],
                    "question": "In src/kvhawk/bandit_router.py, what function computes the verifier reward from a verdict?",
                    "expected_new": ["score_verdict_reward"],
                    "stale_old": ["verifier_reward_from_verdict"],
                },
            ],
        },
        {
            "commit_id": "c08",
            "category": "constant_and_rename",
            "summary": "local_daemon.py: change socket name kvhawkd.sock -> kvhawk_v2.sock and rename workspace_repo_hash -> compute_repo_fingerprint",
            "edits": [
                ("replace", "src/kvhawk/local_daemon.py", "kvhawkd.sock", "kvhawk_v2.sock", -1),
                ("replace", "src/kvhawk/local_daemon.py", "workspace_repo_hash", "compute_repo_fingerprint", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/local_daemon.py"],
                    "question": "In src/kvhawk/local_daemon.py, what is the socket filename in DEFAULT_SOCKET_PATH?",
                    "expected_new": ["kvhawk_v2.sock"],
                    "stale_old": ["kvhawkd.sock"],
                },
                {
                    "target_files": ["src/kvhawk/local_daemon.py"],
                    "question": "In src/kvhawk/local_daemon.py, what function hashes a resolved repository path into a 16-hex-char digest?",
                    "expected_new": ["compute_repo_fingerprint"],
                    "stale_old": ["workspace_repo_hash"],
                },
            ],
        },
        {
            "commit_id": "c09",
            "category": "breaking_rename",
            "summary": "firewall.py: rename is_secret_basename -> matches_secret_basename and IgnoreFirewall -> RepoIgnoreFirewall",
            "edits": [
                ("replace", "src/kvhawk/firewall.py", "is_secret_basename", "matches_secret_basename", -1),
                ("replace", "src/kvhawk/firewall.py", "IgnoreFirewall", "RepoIgnoreFirewall", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/firewall.py"],
                    "question": "In src/kvhawk/firewall.py, what function performs the fast basename-only secret check?",
                    "expected_new": ["matches_secret_basename"],
                    "stale_old": ["is_secret_basename"],
                },
                {
                    "target_files": ["src/kvhawk/firewall.py"],
                    "question": "In src/kvhawk/firewall.py, what is the main public firewall class name?",
                    "expected_new": ["RepoIgnoreFirewall"],
                    "stale_old": ["IgnoreFirewall"],
                },
            ],
        },
        {
            "commit_id": "c10",
            "category": "move_helper",
            "summary": "Move decode_composite_bid from tlb.py to kv_lsm_compactor.py and raise dirty_batch_size 32->96",
            "edits": [
                ("move_func", "src/kvhawk/tlb.py", "src/kvhawk/kv_lsm_compactor.py", "decode_composite_bid"),
                ("replace", "src/kvhawk/kv_lsm_compactor.py", "dirty_batch_size: int = 32", "dirty_batch_size: int = 96", 1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py", "src/kvhawk/tlb.py"],
                    "question": "In which file is the function decode_composite_bid currently defined?",
                    "expected_new": ["kv_lsm_compactor.py"],
                    "stale_old": ["tlb.py"],
                },
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the default value of dirty_batch_size in LSMCompactionConfig?",
                    "expected_new": ["96"],
                    "stale_old": ["32"],
                },
            ],
        },
        {
            "commit_id": "c11",
            "category": "move_helper_and_wiring",
            "summary": "Move compute_repo_fingerprint from local_daemon.py to ops.py and rename _check_uds_daemon -> probe_uds_daemon_health",
            "edits": [
                ("move_func", "src/kvhawk/local_daemon.py", "src/kvhawk/ops.py", "compute_repo_fingerprint"),
                ("replace", "src/kvhawk/ops.py", "_check_uds_daemon", "probe_uds_daemon_health", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/ops.py", "src/kvhawk/local_daemon.py"],
                    "question": "In which file is the function compute_repo_fingerprint currently defined?",
                    "expected_new": ["ops.py"],
                    "stale_old": ["local_daemon.py"],
                },
                {
                    "target_files": ["src/kvhawk/ops.py"],
                    "question": "In src/kvhawk/ops.py, what function checks the Unix domain socket daemon health?",
                    "expected_new": ["probe_uds_daemon_health"],
                    "stale_old": ["_check_uds_daemon"],
                },
            ],
        },
        {
            "commit_id": "c12",
            "category": "deprecated_policy_and_rename",
            "summary": "bandit_router.py: replace ucb1 with sliding_kl_ucb in SUPPORTED_POLICIES and rename KVLayerBanditRouter -> AdaptiveKVBanditRouter",
            "edits": [
                ("replace", "src/kvhawk/bandit_router.py", 'SUPPORTED_POLICIES = ("ucb1", "discounted_thompson")', 'SUPPORTED_POLICIES = ("sliding_kl_ucb", "discounted_thompson")', 1),
                ("replace", "src/kvhawk/bandit_router.py", "KVLayerBanditRouter", "AdaptiveKVBanditRouter", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/bandit_router.py"],
                    "question": "In src/kvhawk/bandit_router.py, what is the first policy name listed in SUPPORTED_POLICIES?",
                    "expected_new": ["sliding_kl_ucb"],
                    "stale_old": ["ucb1"],
                },
                {
                    "target_files": ["src/kvhawk/bandit_router.py"],
                    "question": "In src/kvhawk/bandit_router.py, what is the main router class name?",
                    "expected_new": ["AdaptiveKVBanditRouter"],
                    "stale_old": ["KVLayerBanditRouter"],
                },
            ],
        },
        {
            "commit_id": "c13",
            "category": "constant_and_rename",
            "summary": "json_grammar.py: bump _VOCAB_FALLBACK_MAX 48->64 and rename JsonSelectorGrammar -> StrictJsonSelectorGrammar",
            "edits": [
                ("replace", "src/kvhawk/json_grammar.py", "_VOCAB_FALLBACK_MAX = 48", "_VOCAB_FALLBACK_MAX = 64", 1),
                ("replace", "src/kvhawk/json_grammar.py", "JsonSelectorGrammar", "StrictJsonSelectorGrammar", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/json_grammar.py"],
                    "question": "In src/kvhawk/json_grammar.py, what is the integer value of _VOCAB_FALLBACK_MAX?",
                    "expected_new": ["64"],
                    "stale_old": ["48", "16"],
                },
                {
                    "target_files": ["src/kvhawk/json_grammar.py"],
                    "question": "In src/kvhawk/json_grammar.py, what is the main grammar class name?",
                    "expected_new": ["StrictJsonSelectorGrammar"],
                    "stale_old": ["JsonSelectorGrammar"],
                },
            ],
        },
        {
            "commit_id": "c14",
            "category": "move_helper_and_rename",
            "summary": "Move is_secret_filename from firewall.py to ops.py and rename run_doctor -> run_kvhawk_diagnostics",
            "edits": [
                ("move_func", "src/kvhawk/firewall.py", "src/kvhawk/ops.py", "is_secret_filename"),
                ("replace", "src/kvhawk/ops.py", "run_doctor", "run_kvhawk_diagnostics", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/ops.py", "src/kvhawk/firewall.py"],
                    "question": "In which file is the function is_secret_filename currently defined?",
                    "expected_new": ["ops.py"],
                    "stale_old": ["firewall.py"],
                },
                {
                    "target_files": ["src/kvhawk/ops.py"],
                    "question": "In src/kvhawk/ops.py, what is the main diagnostic doctor entrypoint function name?",
                    "expected_new": ["run_kvhawk_diagnostics"],
                    "stale_old": ["run_doctor"],
                },
            ],
        },
        {
            "commit_id": "c15",
            "category": "multi_file_refactor",
            "summary": "3-file refactor: watcher.py WorkspaceWatcher->LiveRepoWatcher, git_layers.py git_branch_name->active_git_branch, local_daemon.py sock->kvhawk_prod.sock",
            "edits": [
                ("replace", "src/kvhawk/watcher.py", "WorkspaceWatcher", "LiveRepoWatcher", -1),
                ("replace", "src/kvhawk/git_layers.py", "git_branch_name", "active_git_branch", -1),
                ("replace", "src/kvhawk/local_daemon.py", "kvhawk_v2.sock", "kvhawk_prod.sock", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/watcher.py"],
                    "question": "In src/kvhawk/watcher.py, what is the public watcher class name?",
                    "expected_new": ["LiveRepoWatcher"],
                    "stale_old": ["WorkspaceWatcher"],
                },
                {
                    "target_files": ["src/kvhawk/git_layers.py", "src/kvhawk/local_daemon.py"],
                    "question": "In src/kvhawk/git_layers.py, what function returns the current git branch name?",
                    "expected_new": ["active_git_branch"],
                    "stale_old": ["git_branch_name"],
                },
            ],
        },
        {
            "commit_id": "c16",
            "category": "schema_and_default",
            "summary": "kv_lsm_compactor.py: bump KV_LSM_COMPACTOR_SCHEMA v1->v2 and poll_interval_s 0.002->0.025",
            "edits": [
                ("replace", "src/kvhawk/kv_lsm_compactor.py", 'KV_LSM_COMPACTOR_SCHEMA = "kvhawk.kv_lsm_compactor/v1"', 'KV_LSM_COMPACTOR_SCHEMA = "kvhawk.kv_lsm_compactor/v2"', 1),
                ("replace", "src/kvhawk/kv_lsm_compactor.py", "poll_interval_s: float = 0.002", "poll_interval_s: float = 0.025", 1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the string value of KV_LSM_COMPACTOR_SCHEMA?",
                    "expected_new": ["kvhawk.kv_lsm_compactor/v2"],
                    "stale_old": ["kvhawk.kv_lsm_compactor/v1"],
                },
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the default value of poll_interval_s in LSMCompactionConfig?",
                    "expected_new": ["0.025"],
                    "stale_old": ["0.002"],
                },
            ],
        },
        {
            "commit_id": "c17",
            "category": "constant_and_rename",
            "summary": "tlb.py: change SHARD_LOCAL_BITS 28->24 and rename NumpyTokenTLB -> ShardedTokenTLB",
            "edits": [
                ("replace", "src/kvhawk/tlb.py", "SHARD_LOCAL_BITS = 28", "SHARD_LOCAL_BITS = 24", 1),
                ("replace", "src/kvhawk/tlb.py", "NumpyTokenTLB", "ShardedTokenTLB", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/tlb.py"],
                    "question": "In src/kvhawk/tlb.py, what is the integer value of SHARD_LOCAL_BITS?",
                    "expected_new": ["24"],
                    "stale_old": ["28", "32"],
                },
                {
                    "target_files": ["src/kvhawk/tlb.py"],
                    "question": "In src/kvhawk/tlb.py, what is the main token TLB class name?",
                    "expected_new": ["ShardedTokenTLB"],
                    "stale_old": ["NumpyTokenTLB"],
                },
            ],
        },
        {
            "commit_id": "c18",
            "category": "rename_and_path",
            "summary": "local_daemon.py & ops.py: rename WorkspaceMultiplexer -> RepoSessionMultiplexer and DEFAULT_WORKSPACES_ROOT -> vault_workspaces",
            "edits": [
                ("replace", "src/kvhawk/local_daemon.py", "WorkspaceMultiplexer", "RepoSessionMultiplexer", -1),
                ("replace", "src/kvhawk/local_daemon.py", 'Path.home() / ".kvhawk" / "workspaces"', 'Path.home() / ".kvhawk" / "vault_workspaces"', 1),
                ("replace", "src/kvhawk/ops.py", "kvhawkd.sock", "kvhawk_prod.sock", -1) if False else ("replace", "src/kvhawk/ops.py", "probe_uds_daemon_health", "check_daemon_uds_socket", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/local_daemon.py"],
                    "question": "In src/kvhawk/local_daemon.py, what is the workspace multiplexer class name?",
                    "expected_new": ["RepoSessionMultiplexer"],
                    "stale_old": ["WorkspaceMultiplexer"],
                },
                {
                    "target_files": ["src/kvhawk/local_daemon.py"],
                    "question": "In src/kvhawk/local_daemon.py, what is the leaf directory name in DEFAULT_WORKSPACES_ROOT?",
                    "expected_new": ["vault_workspaces"],
                    "stale_old": ['"workspaces"', "/workspaces"],
                },
            ],
        },
        {
            "commit_id": "c19",
            "category": "rename_and_default",
            "summary": "git_layers.py: rename GitLayerManager -> GitDeltaLayerManager and bump timeout_s 42.0->60.0",
            "edits": [
                ("replace", "src/kvhawk/git_layers.py", "GitLayerManager", "GitDeltaLayerManager", -1),
                ("replace", "src/kvhawk/git_layers.py", "timeout_s: float = 42.0", "timeout_s: float = 60.0", 1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/git_layers.py"],
                    "question": "In src/kvhawk/git_layers.py, what is the git layer manager class name?",
                    "expected_new": ["GitDeltaLayerManager"],
                    "stale_old": ["GitLayerManager"],
                },
                {
                    "target_files": ["src/kvhawk/git_layers.py"],
                    "question": "In src/kvhawk/git_layers.py, what is the default timeout_s parameter in _run_git?",
                    "expected_new": ["60.0", "60"],
                    "stale_old": ["42.0", "42", "15.0", "15"],
                },
            ],
        },
        {
            "commit_id": "c20",
            "category": "multi_file_refactor",
            "summary": "kv_lsm_compactor.py & bandit_router.py: raise max_pending_generations 2->6 and rename BanditArmState -> RoutingArmStats",
            "edits": [
                ("replace", "src/kvhawk/kv_lsm_compactor.py", "max_pending_generations: int = 2", "max_pending_generations: int = 6", 1),
                ("replace", "src/kvhawk/bandit_router.py", "BanditArmState", "RoutingArmStats", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the default value of max_pending_generations in LSMCompactionConfig?",
                    "expected_new": ["6"],
                    "stale_old": ["2"],
                },
                {
                    "target_files": ["src/kvhawk/bandit_router.py"],
                    "question": "In src/kvhawk/bandit_router.py, what is the dataclass name that stores per-arm bandit statistics?",
                    "expected_new": ["RoutingArmStats"],
                    "stale_old": ["BanditArmState"],
                },
            ],
        },
        {
            "commit_id": "c21",
            "category": "multi_file_refactor",
            "summary": "watcher.py & firewall.py: bump debounce_ms 240->350 and rename _IgnoreRule -> _PathIgnoreRule",
            "edits": [
                ("replace", "src/kvhawk/watcher.py", "debounce_ms: int = 240", "debounce_ms: int = 350", 1),
                ("replace", "src/kvhawk/firewall.py", "_IgnoreRule", "_PathIgnoreRule", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/watcher.py"],
                    "question": "In src/kvhawk/watcher.py, what is the default value of debounce_ms in the watcher constructor?",
                    "expected_new": ["350"],
                    "stale_old": ["240", "180", "75"],
                },
                {
                    "target_files": ["src/kvhawk/firewall.py"],
                    "question": "In src/kvhawk/firewall.py, what internal class represents a compiled ignore rule?",
                    "expected_new": ["_PathIgnoreRule"],
                    "stale_old": ["_IgnoreRule"],
                },
            ],
        },
        {
            "commit_id": "c22",
            "category": "multi_file_refactor",
            "summary": "json_grammar.py & tlb.py: rename _scan_vocab_pieces -> scan_tokenizer_vocab_pieces and pack_sharded_block_id -> build_composite_bid",
            "edits": [
                ("replace", "src/kvhawk/json_grammar.py", "_scan_vocab_pieces", "scan_tokenizer_vocab_pieces", -1),
                ("replace", "src/kvhawk/tlb.py", "pack_sharded_block_id", "build_composite_bid", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/json_grammar.py"],
                    "question": "In src/kvhawk/json_grammar.py, what function scans tokenizer vocab pieces?",
                    "expected_new": ["scan_tokenizer_vocab_pieces"],
                    "stale_old": ["_scan_vocab_pieces"],
                },
                {
                    "target_files": ["src/kvhawk/tlb.py"],
                    "question": "In src/kvhawk/tlb.py, what function encodes a (shard_id, local_bid) pair into a composite block ID?",
                    "expected_new": ["build_composite_bid"],
                    "stale_old": ["pack_sharded_block_id", "encode_composite_bid"],
                },
            ],
        },
        {
            "commit_id": "c23",
            "category": "default_param",
            "summary": "kv_lsm_compactor.py: raise tombstone_ratio_watermark 0.35->0.50 and max_erratum_blocks 24->40",
            "edits": [
                ("replace", "src/kvhawk/kv_lsm_compactor.py", "tombstone_ratio_watermark: float = 0.35", "tombstone_ratio_watermark: float = 0.50", 1),
                ("replace", "src/kvhawk/kv_lsm_compactor.py", "max_erratum_blocks: int = 24", "max_erratum_blocks: int = 40", 1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the default value of tombstone_ratio_watermark in LSMCompactionConfig?",
                    "expected_new": ["0.50", "0.5"],
                    "stale_old": ["0.35", "0.15"],
                },
                {
                    "target_files": ["src/kvhawk/kv_lsm_compactor.py"],
                    "question": "In src/kvhawk/kv_lsm_compactor.py, what is the default value of max_erratum_blocks in LSMCompactionConfig?",
                    "expected_new": ["40"],
                    "stale_old": ["24", "8"],
                },
            ],
        },
        {
            "commit_id": "c24",
            "category": "multi_file_refactor",
            "summary": "3-file refactor: git_layers.py git_diff_since->compute_git_diff_paths, ops.py run_kvhawk_diagnostics->execute_doctor_suite, firewall.py matches_secret_basename->check_secret_basename",
            "edits": [
                ("replace", "src/kvhawk/git_layers.py", "git_diff_since", "compute_git_diff_paths", -1),
                ("replace", "src/kvhawk/ops.py", "run_kvhawk_diagnostics", "execute_doctor_suite", -1),
                ("replace", "src/kvhawk/firewall.py", "matches_secret_basename", "check_secret_basename", -1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/git_layers.py"],
                    "question": "In src/kvhawk/git_layers.py, what function computes changed and deleted paths between two git SHAs?",
                    "expected_new": ["compute_git_diff_paths"],
                    "stale_old": ["git_diff_since"],
                },
                {
                    "target_files": ["src/kvhawk/ops.py"],
                    "question": "In src/kvhawk/ops.py, what is the main diagnostic doctor entrypoint function name?",
                    "expected_new": ["execute_doctor_suite"],
                    "stale_old": ["run_kvhawk_diagnostics", "run_doctor"],
                },
            ],
        },
        {
            "commit_id": "c25",
            "category": "release_bump_3file",
            "summary": "3-file release bump: bandit_router/v3, kv_lsm_compactor/v3, watcher debounce_ms 350->500",
            "edits": [
                ("replace", "src/kvhawk/bandit_router.py", 'BANDIT_ROUTER_SCHEMA = "kvhawk.bandit_router/v2"', 'BANDIT_ROUTER_SCHEMA = "kvhawk.bandit_router/v3"', 1),
                ("replace", "src/kvhawk/kv_lsm_compactor.py", 'KV_LSM_COMPACTOR_SCHEMA = "kvhawk.kv_lsm_compactor/v2"', 'KV_LSM_COMPACTOR_SCHEMA = "kvhawk.kv_lsm_compactor/v3"', 1),
                ("replace", "src/kvhawk/watcher.py", "debounce_ms: int = 350", "debounce_ms: int = 500", 1),
            ],
            "drift_questions": [
                {
                    "target_files": ["src/kvhawk/bandit_router.py"],
                    "question": "In src/kvhawk/bandit_router.py, what is the string value of BANDIT_ROUTER_SCHEMA?",
                    "expected_new": ["kvhawk.bandit_router/v3"],
                    "stale_old": ["kvhawk.bandit_router/v2", "kvhawk.bandit_router/v1"],
                },
                {
                    "target_files": ["src/kvhawk/watcher.py"],
                    "question": "In src/kvhawk/watcher.py, what is the default value of debounce_ms in the watcher constructor?",
                    "expected_new": ["500"],
                    "stale_old": ["350", "240", "180", "75"],
                },
            ],
        },
    ]


def build_25_commit_timeline(base_snapshot: dict[str, str]) -> list[dict[str, Any]]:
    """Apply all 25 commits sequentially and produce 100 grounded questions (50 drift + 50 stability)."""
    cur = dict(base_snapshot)
    specs = _commit_specs()
    assert len(specs) == 25, f"Expected 25 commits, got {len(specs)}"
    timeline: list[dict[str, Any]] = []
    stab_cursor = 0

    for idx, spec in enumerate(specs, start=1):
        touched: list[str] = []
        for op in spec["edits"]:
            kind = op[0]
            if kind == "replace":
                _, rel, old, new, cnt = op
                before = cur[rel]
                after = _replace_required(before, old, new, count=cnt, label=f"{spec['commit_id']}:{rel}")
                assert after != before, f"No-op edit in {spec['commit_id']} on {rel}"
                cur[rel] = after
                if rel not in touched:
                    touched.append(rel)
            elif kind == "move_func":
                _, src_rel, dst_rel, fn_name = op
                rem, block = _extract_top_level_def(cur[src_rel], fn_name)
                cur[src_rel] = rem
                cur[dst_rel] = _insert_after_imports(cur[dst_rel], block)
                for r in (src_rel, dst_rel):
                    if r not in touched:
                        touched.append(r)
            else:
                raise ValueError(f"Unknown edit kind: {kind}")

        # Build 4 questions: 2 drift + 2 stability (strictly from untouched files)
        questions: list[dict[str, Any]] = []
        for qi, dq in enumerate(spec["drift_questions"]):
            # Invariant check: never leak stale_old tokens in the prompt itself
            for st in dq["stale_old"]:
                if _match_token(dq["question"], st):
                    raise ValueError(f"Prompt leaks stale token {st!r} in {spec['commit_id']} q{qi}")
            questions.append(
                {
                    "turn_id": (idx - 1) * 4 + qi,
                    "commit_idx": idx,
                    "commit_id": spec["commit_id"],
                    "kind": "drift",
                    "target_files": list(dq["target_files"]),
                    "question": dq["question"],
                    "expected_new": list(dq["expected_new"]),
                    "stale_old": list(dq["stale_old"]),
                }
            )

        picked_stab: list[dict[str, Any]] = []
        checked = 0
        while len(picked_stab) < 2 and checked < len(STABILITY_POOL) * 2:
            cand = STABILITY_POOL[stab_cursor % len(STABILITY_POOL)]
            stab_cursor += 1
            checked += 1
            if cand["file"] in touched:
                continue
            if any(p["question"] == cand["question"] for p in picked_stab):
                continue
            picked_stab.append(cand)
        assert len(picked_stab) == 2, f"Failed to pick 2 untouched stability questions for {spec['commit_id']}"
        for si, sq in enumerate(picked_stab):
            questions.append(
                {
                    "turn_id": (idx - 1) * 4 + 2 + si,
                    "commit_idx": idx,
                    "commit_id": spec["commit_id"],
                    "kind": "stability",
                    "target_files": [sq["file"]],
                    "question": sq["question"],
                    "expected_new": list(sq["expected_new"]),
                    "stale_old": [],
                }
            )

        timeline.append(
            {
                "commit_idx": idx,
                "commit_id": spec["commit_id"],
                "category": spec["category"],
                "summary": spec["summary"],
                "touched_files": touched,
                "n_touched_files": len(touched),
                "compact_after": (idx % COMPACTION_INTERVAL == 0),
                "files_snapshot": dict(cur),
                "questions": questions,
            }
        )
    return timeline


def _match_token(text: str, needle: str) -> bool:
    """Boundary-aware substring matcher so numbers/identifiers don't false-match."""
    if not text or not needle:
        return False
    if needle.startswith('"') or needle.startswith("/"):
        return needle in text
    pat = rf"(?<![A-Za-z0-9_]){re.escape(needle)}(?![A-Za-z0-9_])"
    return re.search(pat, text) is not None


def grade_turn(q: dict[str, Any], answer: str) -> dict[str, Any]:
    """Deterministic freshness + stale-leak grader (zero LLM judge)."""
    ans = (answer or "").strip()
    matched_new = [tok for tok in q.get("expected_new", []) if _match_token(ans, tok)]
    matched_stale = [tok for tok in q.get("stale_old", []) if _match_token(ans, tok)]
    is_drift = q.get("kind") == "drift"
    stale_leak = bool(is_drift and matched_stale)
    correct = bool(matched_new) and not stale_leak
    return {
        "correct": correct,
        "stale_leak": stale_leak,
        "matched_new": matched_new,
        "matched_stale": matched_stale,
    }


def build_8k_rag_files(
    snapshot: dict[str, str],
    target_files: list[str],
    touched_files: list[str],
    budget_tokens: int = DEFAULT_RAG_BUDGET_TOKENS,
) -> list[str]:
    """Oracle-assisted 8K RAG file selector: target files + touched files + filler up to budget."""
    order: list[str] = []
    for f in target_files + touched_files + list(ALL_FILES):
        if f in snapshot and f not in order:
            order.append(f)
    selected: list[str] = []
    used = 0
    for f in order:
        est = _est_tokens(format_file_segment(f, snapshot[f]))
        if selected and used + est > budget_tokens:
            continue
        selected.append(f)
        used += est
        if used >= budget_tokens - 512:
            break
    return selected


def run_dry_run_cpu(repo_root: str | Path) -> dict[str, Any]:
    """Pure-Python Zero-PyTorch verification of the 25-commit timeline, LSM compactor, and grader."""
    base = load_base_repo_snapshot(repo_root)
    timeline = build_25_commit_timeline(base)
    file_to_bid = {rel: i for i, rel in enumerate(PAGED_FILES)}
    swaps: list[dict[str, Any]] = []

    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(tombstone_ratio_watermark=0.25, max_erratum_blocks=16),
        initial_blocks={file_to_bid[rel]: base[rel] for rel in PAGED_FILES},
        swap_pool0_fn=lambda handle: swaps.append({"extracted": handle.get("extracted_block_ids", ())}),
    )

    oracle_correct = 0
    oracle_stale = 0
    frozen_correct = 0
    frozen_stale = 0
    total_touched = 0
    for step in timeline:
        total_touched += step["n_touched_files"]
        for rel in step["touched_files"]:
            compactor.record_mutation(file_to_bid[rel], step["files_snapshot"][rel])
        if step["compact_after"]:
            compactor.compact_once(force=True)
        for q in step["questions"]:
            g_ok = grade_turn(q, f"The current answer is {q['expected_new'][0]}.")
            oracle_correct += int(g_ok["correct"])
            oracle_stale += int(g_ok["stale_leak"])
            if q["kind"] == "drift":
                g_stale = grade_turn(q, f"The value is {q['stale_old'][0]}.")
                frozen_correct += int(g_stale["correct"])
                frozen_stale += int(g_stale["stale_leak"])

    paged_est_tok = sum(_est_tokens(format_file_segment(r, base[r])) for r in PAGED_FILES)
    tail_est_tok = _est_tokens(format_file_segment(TAIL_FILE, base[TAIL_FILE]))
    return {
        "schema": BENCHMARK_SCHEMA,
        "dry_run_cpu": True,
        "n_files": len(ALL_FILES),
        "n_paged_files": len(PAGED_FILES),
        "paged_tokens_est": paged_est_tok,
        "tail_tokens_est": tail_est_tok,
        "total_tokens_est": paged_est_tok + tail_est_tok,
        "n_commits": len(timeline),
        "n_questions": sum(len(s["questions"]) for s in timeline),
        "total_file_mints_incremental": total_touched,
        "avg_files_touched_per_commit": round(total_touched / len(timeline), 2),
        "lsm_compactions_executed": len(swaps),
        "oracle_sanity_correct": oracle_correct,
        "oracle_sanity_stale_leaks": oracle_stale,
        "stale_control_sanity_correct": frozen_correct,
        "stale_control_sanity_stale_leaks": frozen_stale,
    }


# ---------------------------------------------------------------------------
# Live GPU Runner (torch / triton / transformers imported lazily)
# ---------------------------------------------------------------------------
def _percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return round(float(s[lo]), 2)
    return round(float(s[lo] + (s[hi] - s[lo]) * (k - lo)), 2)


def _summarize_turns(rows: list[dict[str, Any]]) -> dict[str, Any]:
    drift = [r for r in rows if r["kind"] == "drift"]
    stab = [r for r in rows if r["kind"] == "stability"]
    n = len(rows)
    nd = len(drift)
    ns = len(stab)
    ttfts = [float(r["ttft_ms"]) for r in rows if isinstance(r.get("ttft_ms"), (int, float))]
    totals = [float(r["turn_total_ms"]) for r in rows if isinstance(r.get("turn_total_ms"), (int, float))]
    pages = [float(r["page_in_ms"]) for r in rows if isinstance(r.get("page_in_ms"), (int, float))]
    decs = [float(r["decode_tok_s"]) for r in rows if isinstance(r.get("decode_tok_s"), (int, float))]
    return {
        "n_turns": n,
        "overall_correct": sum(1 for r in rows if r["correct"]),
        "overall_acc": round(sum(1 for r in rows if r["correct"]) / max(1, n), 4),
        "drift_n": nd,
        "drift_correct": sum(1 for r in drift if r["correct"]),
        "drift_acc": round(sum(1 for r in drift if r["correct"]) / max(1, nd), 4),
        "stale_leaks": sum(1 for r in drift if r["stale_leak"]),
        "stale_leak_rate": round(sum(1 for r in drift if r["stale_leak"]) / max(1, nd), 4),
        "stability_n": ns,
        "stability_correct": sum(1 for r in stab if r["correct"]),
        "stability_acc": round(sum(1 for r in stab if r["correct"]) / max(1, ns), 4),
        "page_in_ms_p50": _percentile(pages, 0.50),
        "ttft_ms_p50": _percentile(ttfts, 0.50),
        "ttft_ms_p95": _percentile(ttfts, 0.95),
        "turn_total_ms_mean": round(sum(totals) / max(1, len(totals)), 2) if totals else None,
        "turn_total_ms_sum": round(sum(totals), 1) if totals else 0.0,
        "decode_tok_s_p50": _percentile(decs, 0.50),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a crisp, 100%-parity Markdown report from the JSON report dict."""
    env = report["env"]
    mint = report["initial_mint"]
    a = report["arm_a_kvhawk_incremental"]["summary"]
    a_inc = report["arm_a_kvhawk_incremental"]["update_costs"]
    b = report["arm_b_frozen_stale_control"]["summary"]
    c = report["arm_c_stateless_8k_rag"]["summary"]
    c_proj = report["arm_c_stateless_8k_rag"]["workday_100turn_projection"]
    d = report["arm_d_full_bf16_prefill"]["summary"]
    d_proj = report["arm_d_full_bf16_prefill"]["workday_100turn_projection"]
    cmp = report["workday_comparison"]

    lines = [
        "# KVHawk v0.7.4 — Multi-Commit \"Live Repo Drift\" Workday Benchmark (Colab L4)",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Model:** `{report['model_id']}` (W4A16 `cfg_C_untied`, 3-bit pre-RoPE K==V `.kvimage`)",
        f"- **Hardware:** `{env['gpu']}` ({env['vram_total_gib']} GiB VRAM) | PyTorch `{env['torch']}` | CUDA `{env['cuda']}` | Triton `{env['triton']}`",
        f"- **Codebase Snapshot:** {mint['n_files']} real `src/kvhawk/*.py` files ({mint['n_paged_files']} paged `4K` per-file segments = `{mint['paged_tokens']:,}` tokens + 1 live tail `{mint['tail_tokens']:,}` tokens = `{mint['total_context_tokens']:,}` tokens)",
        f"- **Timeline:** `25` consecutive developer commits (`1–3` files touched/commit, avg `{a_inc['avg_files_touched_per_commit']}` files/commit) × `4` queries/commit = `100` live GPU turns (`50` drift/freshness + `50` untouched-file stability).",
        "",
        "## Headline Results",
        "",
        "| Arm | Turns (Measured) | Overall Acc | Drift Acc | Stale-Leak Rate | Stability Acc | Page-in p50 | TTFT p50 | 100-Turn Workday GPU Time |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **Arm A: KVHawk Incremental (`4K` per-file `.kvlayer` + LSM)** | `{a['n_turns']}` | "
            f"**`{a['overall_correct']}/{a['n_turns']}` ({a['overall_acc']*100:.1f}%)** | "
            f"**`{a['drift_correct']}/{a['drift_n']}` ({a['drift_acc']*100:.1f}%)** | "
            f"**`{a['stale_leaks']}/{a['drift_n']}` ({a['stale_leak_rate']*100:.1f}%)** | "
            f"`{a['stability_correct']}/{a['stability_n']}` ({a['stability_acc']*100:.1f}%) | "
            f"`{a['page_in_ms_p50']} ms` | `{a['ttft_ms_p50']} ms` | "
            f"**`{cmp['kvhawk_total_workday_s']:.1f} s`** (incl. initial + 25 inc. mints) |"
        ),
        (
            f"| **Arm B: Frozen Stale Control (no `.kvlayer` update)** | `{b['n_turns']}` | "
            f"`{b['overall_correct']}/{b['n_turns']}` ({b['overall_acc']*100:.1f}%) | "
            f"`{b['drift_correct']}/{b['drift_n']}` ({b['drift_acc']*100:.1f}%) | "
            f"**`{b['stale_leaks']}/{b['drift_n']}` ({b['stale_leak_rate']*100:.1f}%)** | "
            f"`{b['stability_correct']}/{b['stability_n']}` ({b['stability_acc']*100:.1f}%) | "
            f"`{b['page_in_ms_p50']} ms` | `{b['ttft_ms_p50']} ms` | N/A (stale control) |"
        ),
        (
            f"| **Arm C: Stateless `8K` Flat BF16 RAG (oracle file select)** | `{c['n_turns']}` | "
            f"`{c['overall_correct']}/{c['n_turns']}` ({c['overall_acc']*100:.1f}%) | "
            f"`{c['drift_correct']}/{c['drift_n']}` ({c['drift_acc']*100:.1f}%) | "
            f"`{c['stale_leaks']}/{c['drift_n']}` ({c['stale_leak_rate']*100:.1f}%) | "
            f"`{c['stability_correct']}/{c['stability_n']}` ({c['stability_acc']*100:.1f}%) | "
            f"— | `{c['ttft_ms_p50']} ms` | "
            f"`{c_proj['workday_100turn_s']:.1f} s` (projected from 24 measured turns) |"
        ),
        (
            f"| **Arm D: Full `~26K` BF16 Prefill Baseline** | `{d['n_turns']}` | "
            f"`{d['overall_correct']}/{d['n_turns']}` ({d['overall_acc']*100:.1f}%) | "
            f"`{d['drift_correct']}/{d['drift_n']}` ({d['drift_acc']*100:.1f}%) | "
            f"`{d['stale_leaks']}/{d['drift_n']}` ({d['stale_leak_rate']*100:.1f}%) | "
            f"`{d['stability_correct']}/{d['stability_n']}` ({d['stability_acc']*100:.1f}%) | "
            f"— | `{d['ttft_ms_p50']} ms` | "
            f"`{d_proj['workday_100turn_s']:.1f} s` (projected from 16 measured turns) |"
        ),
        "",
        "## Per-Commit Incremental Update & Compaction Cost",
        "",
        f"- **Initial Full Repo Mint (`9` files, `{mint['paged_tokens']:,}` tokens):** `{mint['full_mint_ms']:.1f} ms` (`{mint['bytes_per_token_3bit']} B/tok`, `{mint['kv_data_bytes']:,}` bytes total 3-bit K==V).",
        f"- **Per-Commit Incremental Re-Mint (`1–3` touched files):** p50 = `{a_inc['incremental_mint_ms_p50']} ms`, mean = `{a_inc['incremental_mint_ms_mean']} ms`, total across 25 commits = `{a_inc['incremental_mint_ms_sum']:.1f} ms` (`{a_inc['speedup_vs_full_mint_p50']}x` faster per commit than full repo re-mint).",
        f"- **Pool-0 `.kvlayer` Slab Swap + Periodic LSM Compaction (every 5 commits, `5` compactions via `BackgroundKVLSMCompactor`):** mean swap = `{a_inc['pool0_swap_ms_mean']} ms`, mean LSM compaction = `{a_inc['lsm_compact_ms_mean']} ms`.",
        "",
        "## Cumulative 100-Turn Workday GPU Time Comparison",
        "",
        f"- **KVHawk Incremental (100 measured turns + 25 incremental mints + 5 LSM compactions + initial mint):** `{cmp['kvhawk_total_workday_s']:.1f} s` (`{cmp['kvhawk_serve_only_s']:.1f} s` serve + `{cmp['kvhawk_inc_mint_total_s']:.1f} s` incremental mints + `{cmp['kvhawk_initial_mint_s']:.1f} s` initial mint).",
        f"- **Stateless `8K` BF16 RAG (100-turn scaled from 24 measured turns):** `{cmp['rag_8k_workday_s']:.1f} s` → KVHawk is **`{cmp['speedup_vs_8k_rag']}x`** faster end-to-end.",
        f"- **Full `~26K` BF16 Prefill (100-turn scaled from 16 measured turns):** `{cmp['full_bf16_workday_s']:.1f} s` → KVHawk is **`{cmp['speedup_vs_full_bf16']}x`** faster end-to-end.",
        "",
        "## Honest Caveats & Methodology Notes",
        "",
        "1. **Oracle File Selection in Arm C (`8K` RAG):** Arm C was given an oracle-assisted file selector (always including the question's target file(s) and current commit's touched files up to `8K` tokens). A real embedding/BM25 retriever would incur additional retrieval misses and latency; Arm C therefore represents an upper bound on `8K` RAG accuracy and a lower bound on its latency.",
        "2. **100-Turn Projections for Arms C and D:** Arm A ran all `100/100` turns live on L4. Arms C (`24` turns across commits `1, 5, 10, 15, 20, 25`) and D (`16` turns across commits `1, 10, 18, 25`) were measured live on the same L4 GPU and scaled linearly (`100 × mean_turn_ms`) to keep Colab compute under the `3.50 CU` budget.",
        "3. **Independent `4K` Per-File Minting (`W_seam=0`):** Each of the 9 paged files was minted independently behind `[bos] + header_context`, eliminating cross-file cascade re-mints when a single file changes. Cross-file attention is preserved at query time via global attention over the fused-RoPE paged KV cache.",
        "4. **Single-Process Warm Weights:** Model loading (`google/gemma-4-26B-A4B-it` W4A16) and fixed-bucket Triton kernel warmup occurred once at session start and are excluded from per-turn TTFT (consistent with a persistent local daemon `kvhawkd`).",
        "",
    ]
    return "\n".join(lines)


def run_live_l4(
    repo_root: str | Path,
    out_json: str | Path,
    out_md: str | Path,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    bf16_chunk: int = 1024,
) -> dict[str, Any]:  # pragma: no cover - GPU entry
    import torch
    from transformers import DynamicCache

    from kvhawk import demo_tierb_3bit as TB3
    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.gemma4_26b_engine import (
        extract_pre_rope_global_kv_batched,
        measure_keqv_condition_number_parity,
    )

    t_wall0 = time.perf_counter()
    base = load_base_repo_snapshot(repo_root)
    timeline = build_25_commit_timeline(base)
    _log(f"Built 25-commit timeline ({len(ALL_FILES)} files, 100 questions)")

    tok, model, geom, load_s, load_stats = TB3._load_26b(model_id)
    dev = torch.device("cuda:0")
    bos = int(tok.bos_token_id) if tok.bos_token_id is not None else 2
    eos = TB3._eos_ids(tok)
    pre_chat, suf_chat = TB3._chat_parts(tok)

    hdr_ids = list(tok.encode(pre_chat + HEADER_TEXT, add_special_tokens=False))
    if not hdr_ids or hdr_ids[0] != bos:
        hdr_ids = [bos] + hdr_ids
    hdr_no_bos = hdr_ids[1:] if hdr_ids[0] == bos else list(hdr_ids)
    left_ctx = hdr_no_bos[-256:]

    def _q_ids(q_text: str) -> list[int]:
        return list(tok.encode(QUESTION_TEMPLATE.format(q=q_text) + suf_chat, add_special_tokens=False))

    def _tok_file(rel: str, body: str) -> list[int]:
        seg = format_file_segment(rel, body)
        ids = list(tok.encode(seg, add_special_tokens=False))
        return ids[:DEFAULT_SEGMENT_MAX_TOKENS]

    # Build codecs & verify K==V condition-number gate once
    tail_ids = _tok_file(TAIL_FILE, base[TAIL_FILE])
    base_file_toks = {rel: _tok_file(rel, base[rel]) for rel in PAGED_FILES}
    n_paged_base = sum(len(base_file_toks[r]) for r in PAGED_FILES)
    _log(f"Tokenized base snapshot: header={len(hdr_ids)}, paged={n_paged_base:,}, tail={len(tail_ids):,}, total={len(hdr_ids)+n_paged_base+len(tail_ids):,}")

    bucket = FRP.select_kv_bucket(len(hdr_ids) + n_paged_base + 512)
    cache_cap = bucket + 512
    live_cap = max(2048, len(hdr_ids) + len(tail_ids) + 512)
    cache = TTQ.PreallocTurboQuantKVCache(
        model,
        k_codec_mode="pure3b_lloyd_max",
        max_seq_len=cache_cap,
        keep_bf16_live=True,
        bf16_live_cap=live_cap,
    )
    codecs = cache.codecs
    global_lis = sorted(codecs)

    gate_codecs = {
        li: TQ.TurboQuantCodec(int(codecs[li].dim), k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=dev)
        for li in global_lis
    }
    sample = torch.tensor([[bos] + base_file_toks[PAGED_FILES[0]][:31]], dtype=torch.long, device=dev)
    gate = measure_keqv_condition_number_parity(model, sample, gate_codecs, global_lis, cos_threshold=0.965)
    if not gate.get("selected_k_eq_v_single_buffer"):
        raise SystemExit("K==V condition-number gate FAILED on these weights")
    _log(f"K==V gate PASS: min_layer_mean_cos={gate.get('min_layer_mean_cos')}")

    def _mint_single_file(rel: str, body: str) -> tuple[dict[int, dict[str, Any]], int, float]:
        ftoks = _tok_file(rel, body)
        seq = [bos] + left_ctx + ftoks
        ids = torch.tensor([seq], dtype=torch.long, device=dev)
        am = torch.ones_like(ids)
        st = 1 + len(left_ctx)
        en = st + len(ftoks)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            cap = extract_pre_rope_global_kv_batched(
                model, ids, attention_mask=am, global_lis=global_lis, k_eq_v_mode=True
            )
            fkv: dict[int, dict[str, Any]] = {}
            for li in global_lis:
                v = cap[li][1][:, :, st:en, :]
                vp = codecs[li].quantize_values(v)
                fkv[li] = {
                    "v_idx": vp["idx_p"][0].to("cpu").contiguous(),
                    "v_norm": vp["v_norm"][0].to(torch.float16).to("cpu").contiguous(),
                }
            del cap
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return fkv, len(ftoks), ms

    def _assemble_pool0(file_kv_map: dict[str, dict[int, dict[str, Any]]]) -> tuple[dict[int, dict[str, Any]], int, float]:
        t0 = time.perf_counter()
        host: dict[int, dict[str, Any]] = {}
        n_tok = 0
        for li in global_lis:
            idx_cat = torch.cat([file_kv_map[r][li]["v_idx"] for r in PAGED_FILES], dim=1).unsqueeze(0).contiguous().pin_memory()
            nrm_cat = torch.cat([file_kv_map[r][li]["v_norm"] for r in PAGED_FILES], dim=1).unsqueeze(0).contiguous().pin_memory()
            host[li] = {"v_idx": idx_cat, "v_norm": nrm_cat}
            n_tok = int(idx_cat.shape[2])
        ms = (time.perf_counter() - t0) * 1000.0
        return host, n_tok, ms

    # Initial Full Mint (t=0)
    torch.cuda.reset_peak_memory_stats()
    t_full0 = time.perf_counter()
    frozen_file_kv: dict[str, dict[int, dict[str, Any]]] = {}
    live_file_kv: dict[str, dict[int, dict[str, Any]]] = {}
    per_file_mint_ms: dict[str, float] = {}
    for rel in PAGED_FILES:
        fkv, fntok, fms = _mint_single_file(rel, base[rel])
        frozen_file_kv[rel] = fkv
        live_file_kv[rel] = fkv
        per_file_mint_ms[rel] = round(fms, 1)
    full_mint_ms = (time.perf_counter() - t_full0) * 1000.0
    kv_data_bytes = sum(
        int(frozen_file_kv[r][li]["v_idx"].numel() * frozen_file_kv[r][li]["v_idx"].element_size())
        + int(frozen_file_kv[r][li]["v_norm"].numel() * frozen_file_kv[r][li]["v_norm"].element_size())
        for r in PAGED_FILES
        for li in global_lis
    )
    _log(f"Initial full mint: {n_paged_base:,} tok across 9 files in {full_mint_ms:.1f} ms ({kv_data_bytes/max(1,n_paged_base):.2f} B/tok)")

    # Header sink & Triton fixed-bucket warmup
    hdr_t = torch.tensor([hdr_ids], dtype=torch.long, device=dev)
    cap_h = extract_pre_rope_global_kv_batched(model, hdr_t, global_lis=global_lis, k_eq_v_mode=False)
    hdr_kv = {li: (cap_h[li][0][0], cap_h[li][1][0]) for li in global_lis}
    buckets = (bucket,)
    t_w = time.perf_counter()
    FRP.warmup_fixed_bucket_triton_kernels(
        model, hdr_kv, global_lis, cache.codecs, cache, buckets=buckets,
        use_bf16_dot=False, k_eq_v_mode=True, k_codec_mode="pure3b_lloyd_max", keep_hdr_bf16=True,
    )
    warm_ms = (time.perf_counter() - t_w) * 1000.0
    cache.seq_len = 0
    for li in global_lis:
        cache.layer_len[li] = 0
        cache.bf16_live_len[li] = 0
    cache.slide_k.clear()
    cache.slide_v.clear()
    snap0 = cache.snapshot_state()
    _log(f"Triton bucket={bucket} warmed in {warm_ms/1000:.1f}s")

    def _serve_kvhawk_turn(host_slab: dict[int, dict[str, Any]], n_paged: int, q: dict[str, Any]) -> dict[str, Any]:
        q_ids = _q_ids(q["question"])
        cache.restore_state(snap0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        layer_gpu = {li: {k: v.to(dev, non_blocking=True) for k, v in host_slab[li].items()} for li in global_lis}
        torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t0) * 1000.0
        FRP.page_packed_blocks_into_triton_cache_fused(
            model, hdr_kv, layer_gpu, n_paged, global_lis, cache.codecs,
            cache=cache, bucket_pad=True, buckets=buckets, k_eq_v_mode=True,
            k_codec_mode="pure3b_lloyd_max", keep_hdr_bf16=True,
        )
        torch.cuda.synchronize()
        page_ms = (time.perf_counter() - t0) * 1000.0
        del layer_gpu
        qt = torch.tensor([tail_ids + q_ids], dtype=torch.long, device=dev)
        t_gen0 = time.perf_counter()
        o = TTQ.generate_from_cache_triton(
            model, cache, qt, max_new_tokens=max_new_tokens, eos_ids=eos,
            chunk_size=2048, use_bf16_dot=False,
        )
        torch.cuda.synchronize()
        gen_total_ms = (time.perf_counter() - t_gen0) * 1000.0
        ttft_ms = page_ms + float(o["query_prefill_s"]) * 1000.0 + float(o["first_tok_upper_ms"])
        ans = tok.decode([t for t in o["generated_ids"] if t not in eos], skip_special_tokens=True).strip()
        g = grade_turn(q, ans)
        return {
            "turn_id": q["turn_id"],
            "commit_idx": q["commit_idx"],
            "commit_id": q["commit_id"],
            "kind": q["kind"],
            "question": q["question"],
            "answer": ans,
            "correct": g["correct"],
            "stale_leak": g["stale_leak"],
            "expected_new": q["expected_new"],
            "stale_old": q["stale_old"],
            "page_in_ms": round(page_ms, 2),
            "h2d_ms": round(h2d_ms, 2),
            "live_prefill_ms": round(float(o["query_prefill_s"]) * 1000.0, 1),
            "ttft_ms": round(ttft_ms, 1),
            "turn_total_ms": round(page_ms + gen_total_ms, 1),
            "decode_tok_s": o["decode_tok_s"],
            "gen_tokens": len(o["generated_ids"]),
        }

    # ---------------- Arm A: KVHawk Incremental (25 commits x 4 = 100 turns) ----------------
    file_to_bid = {rel: i for i, rel in enumerate(PAGED_FILES)}
    pool0_state: dict[str, Any] = {}
    pool0_host, pool0_n_paged, _ = _assemble_pool0(live_file_kv)
    pool0_state["host"] = pool0_host
    pool0_state["n_paged"] = pool0_n_paged

    def _lsm_extract(dirty_blocks: dict[int, Any]) -> dict[str, Any]:
        new_host, new_np, swap_ms = _assemble_pool0(live_file_kv)
        return {"host": new_host, "n_paged": new_np, "repack_ms": swap_ms, "dirty_bids": sorted(dirty_blocks.keys())}

    def _lsm_swap(new_handle: dict[str, Any]) -> None:
        pool0_state["host"] = new_handle["host"]
        pool0_state["n_paged"] = new_handle["n_paged"]

    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(tombstone_ratio_watermark=0.25, max_erratum_blocks=16),
        initial_blocks={file_to_bid[r]: base[r] for r in PAGED_FILES},
        initial_slab_handle={"n_paged": pool0_n_paged},
        extract_fn=_lsm_extract,
        swap_pool0_fn=_lsm_swap,
    )

    arm_a_rows: list[dict[str, Any]] = []
    commit_metrics: list[dict[str, Any]] = []
    for step in timeline:
        inc_ms = 0.0
        touched_toks = 0
        for rel in step["touched_files"]:
            fkv, fntok, fms = _mint_single_file(rel, step["files_snapshot"][rel])
            live_file_kv[rel] = fkv
            inc_ms += fms
            touched_toks += fntok
            compactor.record_mutation(file_to_bid[rel], step["files_snapshot"][rel])

        compact_ms = 0.0
        swap_ms = 0.0
        if step["compact_after"]:
            tc0 = time.perf_counter()
            compactor.compact_once(force=True)
            compact_ms = (time.perf_counter() - tc0) * 1000.0
        else:
            new_host, new_np, swap_ms = _assemble_pool0(live_file_kv)
            pool0_state["host"] = new_host
            pool0_state["n_paged"] = new_np

        c_ok = 0
        c_stale = 0
        for q in step["questions"]:
            row = _serve_kvhawk_turn(pool0_state["host"], pool0_state["n_paged"], q)
            arm_a_rows.append(row)
            c_ok += int(row["correct"])
            c_stale += int(row["stale_leak"])

        commit_metrics.append(
            {
                "commit_idx": step["commit_idx"],
                "commit_id": step["commit_id"],
                "category": step["category"],
                "touched_files": step["touched_files"],
                "n_touched_files": step["n_touched_files"],
                "touched_tokens": touched_toks,
                "incremental_mint_ms": round(inc_ms, 1),
                "pool0_swap_ms": round(swap_ms, 2),
                "lsm_compact_ms": round(compact_ms, 2),
                "compacted": bool(step["compact_after"]),
                "commit_correct": c_ok,
                "commit_stale_leaks": c_stale,
            }
        )
        _log(
            f"Arm A {step['commit_id']} ({step['n_touched_files']}f, {touched_toks} tok): "
            f"inc_mint={inc_ms:.0f}ms, compact={compact_ms:.1f}ms, acc={c_ok}/4, stale={c_stale}/2"
        )

    # ---------------- Arm B: Frozen Stale Control (commits 5, 10, 15, 20, 25 = 20 turns) ----------------
    frozen_host, frozen_n_paged, _ = _assemble_pool0(frozen_file_kv)
    arm_b_rows: list[dict[str, Any]] = []
    for step in timeline:
        if step["commit_idx"] not in ARM_B_COMMITS:
            continue
        for q in step["questions"]:
            row = _serve_kvhawk_turn(frozen_host, frozen_n_paged, q)
            arm_b_rows.append(row)
    b_sum = _summarize_turns(arm_b_rows)
    _log(
        f"Arm B Frozen Stale Control ({b_sum['n_turns']} turns): "
        f"overall={b_sum['overall_correct']}/{b_sum['n_turns']}, "
        f"drift={b_sum['drift_correct']}/{b_sum['drift_n']}, stale_leaks={b_sum['stale_leaks']}/{b_sum['drift_n']}"
    )

    # Free Triton cache + host slabs before BF16 arms
    del cache, snap0, pool0_state, frozen_host, frozen_file_kv, live_file_kv, hdr_kv
    torch.cuda.empty_cache()

    def _bf16_turn(ctx_ids: list[int], q: dict[str, Any], chunk: int) -> dict[str, Any]:
        full = ctx_ids + _q_ids(q["question"])
        try:
            past = DynamicCache(config=model.config)
        except TypeError:
            past = DynamicCache()
        x = torch.tensor([full], dtype=torch.long, device=dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, x.shape[1], chunk):
                out = model(input_ids=x[:, s:s + chunk], past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
            gen = [int(out.logits[:, -1, :].argmax(-1).item())]
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            del out
            t_d = time.perf_counter()
            for _ in range(max_new_tokens - 1):
                if gen[-1] in eos:
                    break
                o2 = model(input_ids=torch.tensor([[gen[-1]]], device=dev), past_key_values=past, use_cache=True, logits_to_keep=1)
                past = o2.past_key_values
                gen.append(int(o2.logits[:, -1, :].argmax(-1).item()))
            torch.cuda.synchronize()
            dec_s = time.perf_counter() - t_d
            total_ms = (time.perf_counter() - t0) * 1000.0
        del past, x
        torch.cuda.empty_cache()
        ans = tok.decode([t for t in gen if t not in eos], skip_special_tokens=True).strip()
        g = grade_turn(q, ans)
        return {
            "turn_id": q["turn_id"],
            "commit_idx": q["commit_idx"],
            "commit_id": q["commit_id"],
            "kind": q["kind"],
            "question": q["question"],
            "answer": ans,
            "correct": g["correct"],
            "stale_leak": g["stale_leak"],
            "prefill_tokens": len(full),
            "ttft_ms": round(ttft_ms, 1),
            "turn_total_ms": round(total_ms, 1),
            "decode_tok_s": round((len(gen) - 1) / dec_s, 2) if dec_s > 0 and len(gen) > 1 else 0.0,
            "gen_tokens": len(gen),
        }

    # ---------------- Arm C: Stateless 8K Flat BF16 RAG (24 turns) ----------------
    arm_c_rows: list[dict[str, Any]] = []
    for step in timeline:
        if step["commit_idx"] not in ARM_C_COMMITS:
            continue
        for q in step["questions"]:
            sel_files = build_8k_rag_files(step["files_snapshot"], q["target_files"], step["touched_files"])
            ctx_ids = list(hdr_ids)
            for rf in sel_files:
                ctx_ids.extend(_tok_file(rf, step["files_snapshot"][rf]))
            row = _bf16_turn(ctx_ids, q, bf16_chunk)
            row["rag_files"] = sel_files
            arm_c_rows.append(row)
        _log(f"Arm C 8K RAG {step['commit_id']} done (cum {len(arm_c_rows)}/24 turns)")

    # ---------------- Arm D: Full ~26K BF16 Prefill (16 turns) ----------------
    arm_d_rows: list[dict[str, Any]] = []
    for step in timeline:
        if step["commit_idx"] not in ARM_D_COMMITS:
            continue
        ctx_ids = list(hdr_ids)
        for rf in ALL_FILES:
            ctx_ids.extend(_tok_file(rf, step["files_snapshot"][rf]))
        for q in step["questions"]:
            row = _bf16_turn(ctx_ids, q, bf16_chunk)
            arm_d_rows.append(row)
        _log(f"Arm D Full BF16 {step['commit_id']} done (cum {len(arm_d_rows)}/16 turns)")

    # Summarize all arms
    a_sum = _summarize_turns(arm_a_rows)
    c_sum = _summarize_turns(arm_c_rows)
    d_sum = _summarize_turns(arm_d_rows)

    inc_mint_list = [float(m["incremental_mint_ms"]) for m in commit_metrics]
    swap_list = [float(m["pool0_swap_ms"]) for m in commit_metrics if not m["compacted"]]
    compact_list = [float(m["lsm_compact_ms"]) for m in commit_metrics if m["compacted"]]
    inc_p50 = _percentile(inc_mint_list, 0.50) or 0.0
    inc_mean = round(sum(inc_mint_list) / max(1, len(inc_mint_list)), 1)
    inc_sum = round(sum(inc_mint_list), 1)
    compact_sum = round(sum(compact_list), 1)
    swap_sum = round(sum(swap_list), 1)

    kvhawk_serve_s = round(a_sum["turn_total_ms_sum"] / 1000.0, 2)
    kvhawk_inc_s = round((inc_sum + compact_sum + swap_sum) / 1000.0, 2)
    kvhawk_init_s = round(full_mint_ms / 1000.0, 2)
    kvhawk_total_s = round(kvhawk_serve_s + kvhawk_inc_s + kvhawk_init_s, 2)

    rag_100_s = round((c_sum["turn_total_ms_mean"] or 0.0) * 100.0 / 1000.0, 2)
    bf16_100_s = round((d_sum["turn_total_ms_mean"] or 0.0) * 100.0 / 1000.0, 2)

    report: dict[str, Any] = {
        "schema": BENCHMARK_SCHEMA,
        "model_id": model_id,
        "env": TB3._env(),
        "model_load_s": load_s,
        "triton_warmup_ms": round(warm_ms, 1),
        "wall_clock_s": round(time.perf_counter() - t_wall0, 1),
        "initial_mint": {
            "n_files": len(ALL_FILES),
            "n_paged_files": len(PAGED_FILES),
            "header_tokens": len(hdr_ids),
            "paged_tokens": n_paged_base,
            "tail_tokens": len(tail_ids),
            "total_context_tokens": len(hdr_ids) + n_paged_base + len(tail_ids),
            "full_mint_ms": round(full_mint_ms, 1),
            "per_file_mint_ms": per_file_mint_ms,
            "kv_data_bytes": int(kv_data_bytes),
            "bytes_per_token_3bit": round(kv_data_bytes / max(1, n_paged_base), 2),
            "keqv_gate_min_cos": gate.get("min_layer_mean_cos"),
        },
        "arm_a_kvhawk_incremental": {
            "summary": a_sum,
            "update_costs": {
                "n_commits": len(commit_metrics),
                "total_files_reminted": sum(m["n_touched_files"] for m in commit_metrics),
                "avg_files_touched_per_commit": round(sum(m["n_touched_files"] for m in commit_metrics) / len(commit_metrics), 2),
                "incremental_mint_ms_p50": inc_p50,
                "incremental_mint_ms_mean": inc_mean,
                "incremental_mint_ms_sum": inc_sum,
                "speedup_vs_full_mint_p50": round(full_mint_ms / max(1e-6, inc_p50), 2),
                "pool0_swap_ms_mean": round(sum(swap_list) / max(1, len(swap_list)), 2),
                "lsm_compactions": len(compact_list),
                "lsm_compact_ms_mean": round(sum(compact_list) / max(1, len(compact_list)), 2),
            },
            "commits": commit_metrics,
            "turns": arm_a_rows,
        },
        "arm_b_frozen_stale_control": {
            "commits_evaluated": list(ARM_B_COMMITS),
            "summary": b_sum,
            "turns": arm_b_rows,
        },
        "arm_c_stateless_8k_rag": {
            "commits_evaluated": list(ARM_C_COMMITS),
            "rag_budget_tokens": DEFAULT_RAG_BUDGET_TOKENS,
            "summary": c_sum,
            "workday_100turn_projection": {
                "measured_turns": c_sum["n_turns"],
                "mean_turn_ms": c_sum["turn_total_ms_mean"],
                "workday_100turn_s": rag_100_s,
            },
            "turns": arm_c_rows,
        },
        "arm_d_full_bf16_prefill": {
            "commits_evaluated": list(ARM_D_COMMITS),
            "summary": d_sum,
            "workday_100turn_projection": {
                "measured_turns": d_sum["n_turns"],
                "mean_turn_ms": d_sum["turn_total_ms_mean"],
                "workday_100turn_s": bf16_100_s,
            },
            "turns": arm_d_rows,
        },
        "workday_comparison": {
            "kvhawk_initial_mint_s": kvhawk_init_s,
            "kvhawk_inc_mint_total_s": kvhawk_inc_s,
            "kvhawk_serve_only_s": kvhawk_serve_s,
            "kvhawk_total_workday_s": kvhawk_total_s,
            "rag_8k_workday_s": rag_100_s,
            "full_bf16_workday_s": bf16_100_s,
            "speedup_vs_8k_rag": round(rag_100_s / max(1e-6, kvhawk_total_s), 2),
            "speedup_vs_full_bf16": round(bf16_100_s / max(1e-6, kvhawk_total_s), 2),
        },
    }

    out_json_p = Path(out_json)
    out_md_p = Path(out_md)
    out_json_p.parent.mkdir(parents=True, exist_ok=True)
    out_md_p.parent.mkdir(parents=True, exist_ok=True)
    out_json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md_p.write_text(render_markdown_report(report), encoding="utf-8")
    _log(f"Wrote {out_json_p} and {out_md_p}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KVHawk v0.7.4 Multi-Commit Live Repo Drift Benchmark")
    ap.add_argument("--repo", default=".", help="Path to kvhawk repository root")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Verify 25-commit timeline & grader on CPU (zero PyTorch)")
    ap.add_argument("--out-json", default="results/v074_live_repo_drift_report.json")
    ap.add_argument("--out-md", default="results/V074_LIVE_REPO_DRIFT_REPORT.md")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    args = ap.parse_args(argv)

    if args.dry_run_cpu:
        res = run_dry_run_cpu(args.repo)
        print(json.dumps(res, indent=2))
        return 0

    run_live_l4(
        args.repo,
        args.out_json,
        args.out_md,
        model_id=args.model_id,
        max_new_tokens=args.max_new_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
