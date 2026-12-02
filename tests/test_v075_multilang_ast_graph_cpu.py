#!/usr/bin/env python3
"""Zero-PyTorch CPU tests for v0.7.5: First-class TypeScript/JS, Rust, Go, and C/C++
AST chunking, symbol/call-graph extraction (Tree-sitter + regex/lexer fallback),
.kvimage mount, .kvlayer errata (0 stale hits + rollback), and `kvhawk demo` auto-picking.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"

_BLOCKER = r"""
import sys
BLOCKED = {"torch", "triton", "transformers"}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"Blocked forbidden GPU module: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
"""


def _run_blocked(code: str, timeout: int = 240) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.pop("KVHAWK_HOME", None)
    return subprocess.run(
        [sys.executable, "-c", _BLOCKER + "\n" + code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _seed_typescript_repo(root: Path) -> Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "crypto.ts").write_text(
        textwrap.dedent(
            """\
            export interface DigestConfig {
                rounds: number;
                salt: string;
            }

            export type TokenHash = string;

            export function computeTokenDigest(raw: string, cfg: DigestConfig): TokenHash {
                let acc = cfg.salt + ":" + raw;
                for (let i = 0; i < cfg.rounds; i++) {
                    acc = acc.split("").reverse().join("");
                }
                return acc;
            }

            export function verifySignatureToken(raw: string, expected: TokenHash, cfg: DigestConfig): boolean {
                const actual = computeTokenDigest(raw, cfg);
                return actual === expected;
            }
            """
        ),
        encoding="utf-8",
    )
    (root / "src" / "session.ts").write_text(
        textwrap.dedent(
            """\
            import { DigestConfig, TokenHash, verifySignatureToken } from "./crypto";

            export enum SessionRole {
                Admin = "admin",
                Viewer = "viewer",
            }

            export class SessionVault {
                private cfg: DigestConfig;

                constructor(cfg: DigestConfig) {
                    this.cfg = cfg;
                }

                authorizeSession(raw: string, expected: TokenHash): boolean {
                    return verifySignatureToken(raw, expected, this.cfg);
                }
            }

            export function createSessionVault(rounds: number): SessionVault {
                return new SessionVault({ rounds, salt: "kvhawk-ts" });
            }
            """
        ),
        encoding="utf-8",
    )
    (root / "src" / "gateway.ts").write_text(
        textwrap.dedent(
            """\
            import { createSessionVault, SessionVault } from "./session";
            import { computeTokenDigest } from "./crypto";

            export function handleApiAuth(rawToken: string, expectedHash: string): boolean {
                const vault: SessionVault = createSessionVault(4);
                return vault.authorizeSession(rawToken, expectedHash);
            }

            export function issueApiToken(rawToken: string): string {
                return computeTokenDigest(rawToken, { rounds: 4, salt: "kvhawk-ts" });
            }
            """
        ),
        encoding="utf-8",
    )
    return root


def _seed_rust_repo(root: Path) -> Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "storage.rs").write_text(
        textwrap.dedent(
            """\
            pub struct BlockStore {
                pub capacity: usize,
                pub entries: Vec<u64>,
            }

            pub fn compute_block_checksum(payload: &[u8]) -> u64 {
                let mut acc: u64 = 0x517cc1b727220a95;
                for &b in payload {
                    acc = acc.wrapping_mul(31).wrapping_add(b as u64);
                }
                acc
            }

            impl BlockStore {
                pub fn with_capacity(capacity: usize) -> Self {
                    Self { capacity, entries: Vec::with_capacity(capacity) }
                }

                pub fn append_digest(&mut self, digest: u64) -> usize {
                    self.entries.push(digest);
                    self.entries.len()
                }
            }
            """
        ),
        encoding="utf-8",
    )
    (root / "src" / "consensus.rs").write_text(
        textwrap.dedent(
            """\
            use crate::storage::{BlockStore, compute_block_checksum};

            pub trait ConsensusNode {
                fn propose_payload(&mut self, data: &[u8]) -> u64;
            }

            pub enum NodeRole {
                Follower,
                Leader,
            }

            pub struct RaftCoordinator {
                pub role: NodeRole,
                pub store: BlockStore,
            }

            impl RaftCoordinator {
                pub fn commit_log_entry(&mut self, data: &[u8]) -> u64 {
                    let digest = compute_block_checksum(data);
                    let _len = self.store.append_digest(digest);
                    digest
                }
            }

            impl ConsensusNode for RaftCoordinator {
                fn propose_payload(&mut self, data: &[u8]) -> u64 {
                    self.commit_log_entry(data)
                }
            }
            """
        ),
        encoding="utf-8",
    )
    (root / "src" / "runner.rs").write_text(
        textwrap.dedent(
            """\
            use crate::storage::{BlockStore, compute_block_checksum};
            use crate::consensus::{ConsensusNode, NodeRole, RaftCoordinator};

            pub fn run_cluster_step(payload: &[u8]) -> u64 {
                let store = BlockStore::with_capacity(64);
                let mut coord = RaftCoordinator { role: NodeRole::Leader, store };
                let committed = coord.propose_payload(payload);
                committed ^ compute_block_checksum(payload)
            }
            """
        ),
        encoding="utf-8",
    )
    return root


def _seed_go_repo(root: Path) -> Path:
    (root / "pkg" / "store").mkdir(parents=True, exist_ok=True)
    (root / "pkg" / "router").mkdir(parents=True, exist_ok=True)
    (root / "cmd" / "server").mkdir(parents=True, exist_ok=True)
    (root / "pkg" / "store" / "shard_db.go").write_text(
        textwrap.dedent(
            """\
            package store

            type ShardRecord struct {
                Key   string
                Value string
            }

            type ShardStore struct {
                records map[string]string
            }

            func NewShardStore() *ShardStore {
                return &ShardStore{records: make(map[string]string)}
            }

            func ComputeShardHash(key string) int {
                sum := 0
                for _, ch := range key {
                    sum = (sum * 31) + int(ch)
                }
                return sum
            }

            func (s *ShardStore) LookupShardKey(key string) string {
                return s.records[key]
            }
            """
        ),
        encoding="utf-8",
    )
    (root / "pkg" / "router" / "router.go").write_text(
        textwrap.dedent(
            """\
            package router

            import "myapp/pkg/store"

            type Dispatcher interface {
                RouteLookup(key string) string
            }

            type ShardRouter struct {
                db *store.ShardStore
            }

            func NewShardRouter(db *store.ShardStore) *ShardRouter {
                return &ShardRouter{db: db}
            }

            func (r *ShardRouter) RouteLookup(key string) string {
                _ = store.ComputeShardHash(key)
                return r.db.LookupShardKey(key)
            }
            """
        ),
        encoding="utf-8",
    )
    (root / "cmd" / "server" / "main.go").write_text(
        textwrap.dedent(
            """\
            package main

            import (
                "myapp/pkg/router"
                "myapp/pkg/store"
            )

            func HandleClientQuery(key string) string {
                db := store.NewShardStore()
                rt := router.NewShardRouter(db)
                return rt.RouteLookup(key)
            }
            """
        ),
        encoding="utf-8",
    )
    return root


def _seed_cpp_repo(root: Path) -> Path:
    (root / "include").mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "include" / "queue.hpp").write_text(
        textwrap.dedent(
            """\
            #pragma once

            namespace engine {

            struct WorkPacket {
                int id;
                int weight;
            };

            class WorkQueue {
            public:
                int enqueue_work_packet(const WorkPacket& pkt);
            };

            int compute_packet_priority(int id, int weight);

            } // namespace engine
            """
        ),
        encoding="utf-8",
    )
    (root / "src" / "queue.cpp").write_text(
        textwrap.dedent(
            """\
            #include "queue.hpp"

            namespace engine {

            int compute_packet_priority(int id, int weight) {
                return (weight * 17) ^ (id + 3);
            }

            int WorkQueue::enqueue_work_packet(const WorkPacket& pkt) {
                return compute_packet_priority(pkt.id, pkt.weight);
            }

            } // namespace engine
            """
        ),
        encoding="utf-8",
    )
    (root / "src" / "scheduler.cpp").write_text(
        textwrap.dedent(
            """\
            #include "queue.hpp"

            namespace engine {

            class TaskScheduler {
            public:
                explicit TaskScheduler(WorkQueue* q) : queue_(q) {}

                int dispatch_scheduled_job(int id, int weight) {
                    WorkPacket pkt{id, weight};
                    int prio = compute_packet_priority(id, weight);
                    return queue_->enqueue_work_packet(pkt) + prio;
                }

            private:
                WorkQueue* queue_;
            };

            int run_scheduler_batch(WorkQueue* q, int count) {
                TaskScheduler sched(q);
                int total = 0;
                for (int i = 0; i < count; ++i) {
                    total += sched.dispatch_scheduled_job(i, 5);
                }
                return total;
            }

            } // namespace engine
            """
        ),
        encoding="utf-8",
    )
    return root


_LANG_SPECS = [
    pytest.param(
        "typescript",
        _seed_typescript_repo,
        "computeTokenDigest",
        "src/crypto.ts",
        8,
        "src/gateway.ts",
        ("computeTokenDigest", "computeTokenDigestV2"),
        id="typescript",
    ),
    pytest.param(
        "rust",
        _seed_rust_repo,
        "compute_block_checksum",
        "src/storage.rs",
        6,
        "src/consensus.rs",
        ("compute_block_checksum", "compute_block_checksum_v2"),
        id="rust",
    ),
    pytest.param(
        "go",
        _seed_go_repo,
        "ComputeShardHash",
        "pkg/store/shard_db.go",
        16,
        "pkg/router/router.go",
        ("ComputeShardHash", "ComputeShardHashV2"),
        id="go",
    ),
    pytest.param(
        "cpp",
        _seed_cpp_repo,
        "compute_packet_priority",
        "src/queue.cpp",
        5,
        "src/scheduler.cpp",
        ("compute_packet_priority", "compute_packet_priority_v2"),
        id="cpp",
    ),
]


@pytest.mark.parametrize(
    "lang,seeder,target_sym,expected_file,expected_line,expected_caller_file,rename_pair",
    _LANG_SPECS,
)
def test_multilang_image_mount_find_symbol_callers_and_kvlayer_zero_torch(
    tmp_path: Path,
    lang: str,
    seeder,
    target_sym: str,
    expected_file: str,
    expected_line: int,
    expected_caller_file: str,
    rename_pair: tuple[str, str],
):
    repo = seeder(tmp_path / f"repo_{lang}")
    store_dir = tmp_path / f"store_{lang}"
    old_sym, new_sym = rename_pair

    code = textwrap.dedent(
        f"""
        import json, re
        from pathlib import Path
        from kvhawk.images import KVImageStore
        from kvhawk.workspace import KVHawkWorkspace

        repo = Path({str(repo)!r})
        store_dir = Path({str(store_dir)!r})
        store = KVImageStore(store_dir)
        ref = "{lang}-fixture:v1"
        built = store.build_image(repo, ref, mode="lexical")
        assert built["n_files"] >= 3, built
        assert built["n_blocks"] >= 3, built
        assert built["n_symbols"] >= 3, built
        assert built["n_graph_edges"] >= 1, built

        ws = KVHawkWorkspace(repo_path=None, mode="lexical")
        try:
            m = ws.mount_image("root", ref, namespace="default", verify=True, store_dir=store_dir)
            assert m["verified"] is True
            assert m["reencoded_files"] == 0

            # 1) find_symbol rank-1 exact file & line match
            fs = ws.find_symbol({target_sym!r})
            assert fs["n_matches"] >= 1, fs
            top = fs["hits"][0]
            assert top["rel_path"] == {expected_file!r}, f"Expected {{ {expected_file!r} }} got {{top}}"
            assert int(top["line_start"]) <= {expected_line} <= int(top["line_end"]), top
            orig_bid = top["block_id"]

            # 2) graph_neighbors(direction="in") finds real cross-file caller
            gn = ws.graph_neighbors(symbol={target_sym!r}, direction="in", depth=1)
            caller_files = {{n["rel_path"] for n in gn["neighbors"]}}
            assert {expected_caller_file!r} in caller_files, f"Expected caller {{ {expected_caller_file!r} }} in {{caller_files}}"

            # 3) .kvlayer rename -> tombstoned_blocks > 0, 0 stale hits, rollback restores original
            pat = re.compile(rf"\\b{re.escape(old_sym)}\\b")
            patched = {{}}
            for fp in sorted(repo.rglob("*")):
                if fp.is_file():
                    txt = fp.read_text(encoding="utf-8")
                    if pat.search(txt):
                        patched[fp.relative_to(repo).as_posix()] = pat.sub({new_sym!r}, txt)
            assert len(patched) >= 2, patched

            layer_dir = store_dir / "layers" / "rename_test"
            lr = ws.commit_layer("rename_test", files=patched, layer_dir=layer_dir)
            assert lr["n_shadowed_blocks"] > 0, lr

            post_old_sym = ws.find_symbol({old_sym!r})
            post_old_search = ws.search({old_sym!r}, top_k=20)
            post_old_graph = ws.graph_neighbors(symbol={old_sym!r}, direction="both")
            stale = []
            for h in post_old_search.get("hits", []):
                if h["block_id"] in ws.tombstones or pat.search(h.get("text") or ""):
                    stale.append(("search", h["block_id"], h["rel_path"]))
            for h in post_old_sym.get("hits", []):
                if h.get("symbol_name") == {old_sym!r} or h["block_id"] in ws.tombstones or pat.search(h.get("text") or ""):
                    stale.append(("find_symbol", h["block_id"], h["rel_path"]))
            for h in post_old_graph.get("seeds", []):
                if h.get("symbol_name") == {old_sym!r}:
                    stale.append(("graph", h["block_id"], h["rel_path"]))
            assert len(stale) == 0, f"Stale hits after rename: {{stale}}"

            post_new_sym = ws.find_symbol({new_sym!r})
            assert post_new_sym["n_matches"] >= 1, post_new_sym
            assert post_new_sym["hits"][0]["rel_path"] == {expected_file!r}
            assert str(post_new_sym["hits"][0].get("source", "")).startswith("layer:")

            # Rollback restores exact original block
            pr = ws.pop_layer("rename_test")
            assert pr["restored_blocks"] > 0
            rb_old = ws.find_symbol({old_sym!r})
            rb_new = ws.find_symbol({new_sym!r})
            assert rb_old["n_matches"] >= 1 and rb_old["hits"][0]["block_id"] == orig_bid
            assert rb_new["n_matches"] == 0
        finally:
            ws.close()

        leaked = [m for m in ("torch", "triton", "transformers") if m in sys.modules]
        assert not leaked, leaked
        print("MULTILANG_OK:{lang}")
        """
    )
    proc = _run_blocked(code)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"MULTILANG_OK:{lang}" in proc.stdout


@pytest.mark.parametrize(
    "lang,seeder,target_sym,expected_file,expected_caller_file",
    [
        ("typescript", _seed_typescript_repo, "computeTokenDigest", "src/crypto.ts", "src/gateway.ts"),
        ("rust", _seed_rust_repo, "compute_block_checksum", "src/storage.rs", "src/consensus.rs"),
        ("go", _seed_go_repo, "ComputeShardHash", "pkg/store/shard_db.go", "pkg/router/router.go"),
        ("cpp", _seed_cpp_repo, "compute_packet_priority", "src/queue.cpp", "src/scheduler.cpp"),
    ],
)
def test_multilang_regex_fallback_without_tree_sitter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
    seeder,
    target_sym: str,
    expected_file: str,
    expected_caller_file: str,
):
    """Verify zero-dependency regex/lexer fallback extracts defs, imports, and cross-file callers when tree-sitter is absent."""
    from kvhawk import ast_chunker
    from kvhawk.workspace import KVHawkWorkspace

    monkeypatch.setattr(ast_chunker, "_get_parser", lambda _lang: None)
    repo = seeder(tmp_path / f"fb_repo_{lang}")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        fs = ws.find_symbol(target_sym)
        assert fs["n_matches"] >= 1, fs
        assert fs["hits"][0]["rel_path"] == expected_file
        gn = ws.graph_neighbors(symbol=target_sym, direction="in", depth=1)
        caller_files = {n["rel_path"] for n in gn["neighbors"]}
        assert expected_caller_file in caller_files, f"Fallback callers={caller_files}"
    finally:
        ws.close()


@pytest.mark.parametrize(
    "lang,seeder",
    [
        pytest.param("rust", _seed_rust_repo, id="demo-rust"),
        pytest.param("typescript", _seed_typescript_repo, id="demo-typescript"),
        pytest.param("go", _seed_go_repo, id="demo-go"),
        pytest.param("cpp", _seed_cpp_repo, id="demo-cpp"),
    ],
)
def test_kvhawk_demo_auto_pick_multilang_zero_flags_zero_torch(tmp_path: Path, lang: str, seeder):
    """`kvhawk demo <multilang_repo>` auto-picks defs, callers, and rename target with zero manual flags and passes all Tier A checks."""
    repo = seeder(tmp_path / f"demo_repo_{lang}")
    out_json = tmp_path / f"demo_{lang}.json"
    code = textwrap.dedent(
        f"""
        from kvhawk.cli import main
        try:
            main(["demo", {str(repo)!r}, "--no-color", "--repeats", "2", "--json", {str(out_json)!r}])
        except SystemExit as e:
            assert e.code == 0, f"demo exited with code={{e.code}}"
        leaked = [m for m in ("torch", "triton", "transformers") if m in sys.modules]
        assert not leaked, leaked
        print("DEMO_OK:{lang}")
        """
    )
    proc = _run_blocked(code)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"DEMO_OK:{lang}" in proc.stdout
    assert "ALL CHECKS PASSED" in proc.stdout
    assert "stale hits = 0" in proc.stdout

    data = json.loads(out_json.read_text(encoding="utf-8"))
    ta = data["tier_a"]
    assert ta["ok"] is True
    assert ta["all_queries_correct"] is True
    assert ta["errata"]["applied"] is True
    assert ta["errata"]["stale_hits"] == 0
    assert ta["errata"]["tombstoned_blocks"] > 0
    assert ta["errata"]["rollback_ok"] is True
