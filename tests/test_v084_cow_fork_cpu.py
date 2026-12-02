"""CPU unit & parity tests for Play 1: Copy-on-Write `fork()` KV Trees (`kvhawk.cow_fork_kv`).

Strict `ZERO_TORCH_OK`: runs with a `sys.meta_path` blocker prohibiting `torch`,
`triton`, and `transformers`.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kvhawk.cow_fork_kv import (  # noqa: E402
    COW_FORK_KV_SCHEMA,
    DEFAULT_3BIT_BYTES_PER_TOKEN,
    DEFAULT_BF16_BYTES_PER_TOKEN,
    BlockJackFaultError,
    CoWKVTree,
    KVBranchHandle,
    KVCommitSnapshot,
)


def _make_base_tree(num_segments: int = 8, tokens_per_seg: int = 2048) -> CoWKVTree:
    tree = CoWKVTree(
        bytes_per_token_bf16=DEFAULT_BF16_BYTES_PER_TOKEN,
        bytes_per_token_3bit=DEFAULT_3BIT_BYTES_PER_TOKEN,
        model_weights_gib=14.2,
        gpu_vram_gib=22.0,
    )
    seg_3bit = tokens_per_seg * DEFAULT_3BIT_BYTES_PER_TOKEN
    seg_bf16 = tokens_per_seg * DEFAULT_BF16_BYTES_PER_TOKEN
    segs = [
        {
            "file_key": f"src/kvhawk/seg_{i}.py",
            "payload": np.full((32,), i, dtype=np.uint8),
            "token_count": tokens_per_seg,
            "nbytes": seg_3bit,
            "bf16_equiv_nbytes": seg_bf16,
        }
        for i in range(num_segments)
    ]
    handle = tree.mount_base(segs)
    assert isinstance(handle, KVBranchHandle)
    assert handle.branch_id == "base"
    assert len(handle.file_keys) == num_segments
    return tree


def test_zero_torch_ok_strict_meta_path_blocker() -> None:
    """Strict `sys.meta_path` blocker proves ZERO `torch`/`triton`/`transformers` on import."""
    code = f"""
import sys

class _BlockGPUImports:
    BLOCKED = ("torch", "triton", "transformers")
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in self.BLOCKED:
            raise ImportError(f"ZERO_TORCH_OK violated: attempted to import {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockGPUImports())
sys.path.insert(0, {str(SRC_DIR)!r})
sys.path.insert(0, {str(REPO_ROOT)!r})

import kvhawk
import kvhawk.cow_fork_kv as cow
import benchmarks.v084.eval_cow_fork_rlvr as eval_mod

assert hasattr(kvhawk, "CoWKVTree")
assert cow.COW_FORK_KV_SCHEMA == "kvhawk.cow_fork_kv/v1"
assert "torch" not in sys.modules
assert "triton" not in sys.modules
assert "transformers" not in sys.modules
print("ZERO_TORCH_OK_VERIFIED")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "ZERO_TORCH_OK_VERIFIED" in proc.stdout


def test_32_branch_lifecycle_refcount_integrity_and_zero_leaks() -> None:
    """32-branch fork -> commit_delta -> verify isolation -> rollback -> drop leaves 0 leaked pages."""
    tree = _make_base_tree(num_segments=8, tokens_per_seg=2048)
    base_pages_before = {fk: tree.get_branch_segments("base")[fk].page_id for fk in tree.file_keys}
    for pid in base_pages_before.values():
        assert tree.get_page(pid).refcount == 1

    fork_commits: dict[str, str] = {}
    for b in range(32):
        bid = f"b{b:02d}"
        h = tree.fork("base", bid)
        fork_commits[bid] = h.head_commit_id

    # After 32 forks, zero delta pages exist and every base page has refcount == 33 (base + 32 forks)
    acct_after_fork = tree.active_memory_accounting()
    assert acct_after_fork["num_delta_pages"] == 0
    assert acct_after_fork["branch_private_delta_bytes"] == 0
    for pid in base_pages_before.values():
        assert tree.get_page(pid).refcount == 33

    # Each branch mutates segment b % 8
    delta_page_ids: list[str] = []
    for b in range(32):
        bid = f"b{b:02d}"
        fk = tree.file_keys[b % 8]
        snap = tree.commit_delta(
            bid,
            fk,
            np.full((32,), 50 + b, dtype=np.uint8),
            token_count=2048,
            nbytes=2048 * DEFAULT_3BIT_BYTES_PER_TOKEN,
            bf16_equiv_nbytes=2048 * DEFAULT_BF16_BYTES_PER_TOKEN,
        )
        assert isinstance(snap, KVCommitSnapshot)
        assert snap.new_page_id is not None
        delta_page_ids.append(snap.new_page_id)

    # Verify isolation: every branch sees ONLY its own delta on b % 8 and base on the other 7
    for b in range(32):
        bid = f"b{b:02d}"
        fk_mut = tree.file_keys[b % 8]
        segs = tree.get_branch_segments(bid, verify_mac=True)
        assert not segs[fk_mut].is_base
        assert int(segs[fk_mut].payload[0]) == 50 + b
        for i, fk in enumerate(tree.file_keys):
            if fk != fk_mut:
                assert segs[fk].is_base
                assert segs[fk].page_id == base_pages_before[fk]
                assert int(segs[fk].payload[0]) == i

    # Rollback all 32 branches to fork_commit -> frees ALL 32 delta pages immediately!
    freed_total = 0
    for b in range(32):
        bid = f"b{b:02d}"
        res = tree.rollback(bid, fork_commits[bid])
        assert res["commits_reverted"] == 1
        assert res["freed_pages_count"] == 1
        freed_total += res["freed_pages_count"]
    assert freed_total == 32

    acct_post_rb = tree.active_memory_accounting()
    assert acct_post_rb["num_delta_pages"] == 0
    assert acct_post_rb["branch_private_delta_bytes"] == 0
    assert acct_post_rb["total_physical_pages"] == 8

    # Drop all 32 branches -> base refcounts return to exact 1!
    for b in range(32):
        tree.drop_branch(f"b{b:02d}")
    for pid in base_pages_before.values():
        assert tree.get_page(pid).refcount == 1
    assert tree.list_branches() == ["base"]


def test_nested_grandchild_fork_refcount_safety() -> None:
    """Dropping parent after child forked from its delta keeps delta alive until child drops."""
    tree = _make_base_tree(num_segments=4, tokens_per_seg=1024)
    tree.fork("base", "parent")
    snap = tree.commit_delta("parent", "src/kvhawk/seg_1.py", np.full((16,), 77, dtype=np.uint8))
    delta_pid = snap.new_page_id
    assert delta_pid is not None
    assert tree.get_page(delta_pid).refcount == 1

    tree.fork("parent", "child")
    assert tree.get_page(delta_pid).refcount == 2

    tree.drop_branch("parent")
    # Delta must still be alive for child!
    assert tree.get_page(delta_pid).refcount == 1
    child_segs = tree.get_branch_segments("child", verify_mac=True)
    assert int(child_segs["src/kvhawk/seg_1.py"].payload[0]) == 77

    drop_child = tree.drop_branch("child")
    assert delta_pid in drop_child["freed_page_ids"]
    assert tree.active_memory_accounting()["num_delta_pages"] == 0


def test_o1_fork_rollback_switch_latency_under_50_us() -> None:
    """Median `fork()`, `rollback()`, and `switch_branch()` latencies are all `< 50 us`."""
    tree = _make_base_tree(num_segments=8, tokens_per_seg=2048)
    fork_us: list[float] = []
    switch_us: list[float] = []
    rollback_us: list[float] = []
    fork_commits: dict[str, str] = {}

    for b in range(32):
        bid = f"lat_{b:02d}"
        t0 = time.perf_counter_ns()
        h = tree.fork("base", bid)
        fork_us.append((time.perf_counter_ns() - t0) / 1000.0)
        fork_commits[bid] = h.head_commit_id
        tree.commit_delta(bid, tree.file_keys[b % 8], np.full((16,), b, dtype=np.uint8))

    for b in range(32):
        bid = f"lat_{b:02d}"
        t0 = time.perf_counter_ns()
        tree.switch_branch(bid, verify_mac=True)
        switch_us.append((time.perf_counter_ns() - t0) / 1000.0)

    for b in range(32):
        bid = f"lat_{b:02d}"
        res = tree.rollback(bid, fork_commits[bid])
        rollback_us.append(res["latency_us"])

    assert statistics.median(fork_us) < 50.0, f"fork median={statistics.median(fork_us):.2f} us >= 50 us"
    assert statistics.median(switch_us) < 50.0, f"switch median={statistics.median(switch_us):.2f} us >= 50 us"
    assert statistics.median(rollback_us) < 50.0, f"rollback median={statistics.median(rollback_us):.2f} us >= 50 us"


def test_blockjack_mac_guard_cross_branch_tamper_rejection() -> None:
    """Tampering with MACs, virtual maps, or page pointers raises `BlockJackFaultError`."""
    tree = _make_base_tree(num_segments=8, tokens_per_seg=2048)
    tree.fork("base", "b0")
    tree.fork("base", "b1")
    tree.commit_delta("b0", "src/kvhawk/seg_0.py", np.full((16,), 11, dtype=np.uint8))
    tree.commit_delta("b1", "src/kvhawk/seg_0.py", np.full((16,), 22, dtype=np.uint8))

    # 1. Immutable base cannot be mutated directly
    with pytest.raises(PermissionError):
        tree.commit_delta("base", "src/kvhawk/seg_0.py", np.full((16,), 99, dtype=np.uint8))

    # 2. Cross-branch MAC substitution fails immediately
    st0 = tree._branches["b0"]
    st1 = tree._branches["b1"]
    orig_mac = st0.page_table_mac
    st0.page_table_mac = st1.page_table_mac
    with pytest.raises(BlockJackFaultError):
        tree.switch_branch("b0", verify_mac=True)
    st0.page_table_mac = orig_mac
    assert tree.verify_branch_isolation("b0") is True

    # 3. Silent virtual_map pointer redirection to sibling's delta fails immediately
    orig_pid = st0.virtual_map["src/kvhawk/seg_0.py"]
    st0.virtual_map["src/kvhawk/seg_0.py"] = st1.virtual_map["src/kvhawk/seg_0.py"]
    with pytest.raises(BlockJackFaultError):
        tree.get_branch_segments("b0", verify_mac=True)
    st0.virtual_map["src/kvhawk/seg_0.py"] = orig_pid

    # 4. 1-bit flip on physical page data_ptr fails immediately
    page = tree.get_page(orig_pid)
    orig_ptr = page.data_ptr
    page.data_ptr = orig_ptr ^ 0x1
    with pytest.raises(BlockJackFaultError):
        tree.verify_branch_isolation("b0")
    page.data_ptr = orig_ptr
    assert tree.verify_branch_isolation("b0") is True


def test_exact_vram_accounting_n16_and_n32() -> None:
    """Verify exact shared base + delta vs broken BF16 prefix-caching math at N=16 and N=32."""
    tree = _make_base_tree(num_segments=8, tokens_per_seg=2048)

    for b in range(16):
        bid = f"b{b:02d}"
        tree.fork("base", bid)
        tree.commit_delta(
            bid,
            tree.file_keys[b % 8],
            np.full((16,), b, dtype=np.uint8),
            token_count=2048,
            nbytes=2048 * DEFAULT_3BIT_BYTES_PER_TOKEN,
            bf16_equiv_nbytes=2048 * DEFAULT_BF16_BYTES_PER_TOKEN,
        )

    a16 = tree.active_memory_accounting()
    assert a16["shared_base_mib"] == pytest.approx(175.0, rel=1e-4)
    assert a16["branch_private_delta_mib"] == pytest.approx(350.0, rel=1e-4)
    assert a16["total_cow_mib"] == pytest.approx(525.0, rel=1e-4)
    assert a16["naive_bf16_prefix_broken_mib"] == pytest.approx(8960.0, rel=1e-4)
    assert a16["savings_vs_bf16_prefix_broken"] == pytest.approx(8960.0 / 525.0, rel=1e-3)
    assert a16["l4_22gib_oom_analysis"]["kvhawk_cow_fits_22gib_l4"] is True
    assert a16["l4_22gib_oom_analysis"]["bf16_prefix_broken_oom_22gib_l4"] is True

    for b in range(16, 32):
        bid = f"b{b:02d}"
        tree.fork("base", bid)
        tree.commit_delta(
            bid,
            tree.file_keys[b % 8],
            np.full((16,), b, dtype=np.uint8),
            token_count=2048,
            nbytes=2048 * DEFAULT_3BIT_BYTES_PER_TOKEN,
            bf16_equiv_nbytes=2048 * DEFAULT_BF16_BYTES_PER_TOKEN,
        )

    a32 = tree.active_memory_accounting()
    assert a32["shared_base_mib"] == pytest.approx(175.0, rel=1e-4)
    assert a32["branch_private_delta_mib"] == pytest.approx(700.0, rel=1e-4)
    assert a32["total_cow_mib"] == pytest.approx(875.0, rel=1e-4)
    assert a32["naive_bf16_prefix_broken_mib"] == pytest.approx(17024.0, rel=1e-4)
    assert a32["savings_vs_bf16_prefix_broken"] == pytest.approx(17024.0 / 875.0, rel=1e-3)
    assert a32["l4_22gib_oom_analysis"]["kvhawk_cow_fits_22gib_l4"] is True
    assert a32["l4_22gib_oom_analysis"]["bf16_prefix_broken_oom_22gib_l4"] is True


def test_cli_dry_run_cpu_and_report_parity(tmp_path: Path) -> None:
    """`eval_cow_fork_rlvr.py --dry-run-cpu` produces valid JSON + MD with exact numeric parity."""
    out_json = tmp_path / "cow_report.json"
    out_md = tmp_path / "cow_report.md"
    script = REPO_ROOT / "benchmarks" / "v084" / "eval_cow_fork_rlvr.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--dry-run-cpu", "--out-json", str(out_json), "--out-md", str(out_md)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    md = out_md.read_text(encoding="utf-8")

    assert data["schema"] == "kvhawk.v084.cow_fork_rlvr/v1"
    assert data["mode"] == "dry_run_cpu"
    assert data["phase_n16"]["isolation_passed"] == 16
    assert data["phase_n32"]["isolation_passed"] == 32
    assert data["phase_n16"]["post_rollback_delta_pages"] == 0
    assert data["phase_n32"]["post_rollback_delta_pages"] == 0

    # Check exact JSON-vs-MD parity on key numbers
    a16 = data["phase_n16"]["memory_accounting"]
    a32 = data["phase_n32"]["memory_accounting"]
    assert f"{a16['total_cow_mib']:.2f} MiB" in md
    assert f"{a16['naive_bf16_prefix_broken_mib']:.2f} MiB" in md
    assert f"{a16['savings_vs_bf16_prefix_broken']:.2f}x" in md
    assert f"{a32['total_cow_mib']:.2f} MiB" in md
    assert f"{a32['naive_bf16_prefix_broken_mib']:.2f} MiB" in md
    assert f"{a32['savings_vs_bf16_prefix_broken']:.2f}x" in md


def test_committed_live_report_json_vs_md_parity_if_present() -> None:
    """If `results/v084_cow_fork_rlvr_report.json` exists, verify 100% JSON-vs-MD parity."""
    rep_json = REPO_ROOT / "results" / "v084_cow_fork_rlvr_report.json"
    rep_md = REPO_ROOT / "results" / "V084_COW_FORK_RLVR_REPORT.md"
    if not rep_json.exists():
        pytest.skip("Live GPU report not yet generated")
    assert rep_md.exists(), "Markdown report missing alongside JSON report"
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    md = rep_md.read_text(encoding="utf-8")

    assert data["schema"] == "kvhawk.v084.cow_fork_rlvr/v1"
    a16 = data["phase_n16"]["memory_accounting"]
    a32 = data["phase_n32"]["memory_accounting"]
    assert f"{a16['total_cow_mib']:.2f} MiB" in md
    assert f"{a16['savings_vs_bf16_prefix_broken']:.2f}x" in md
    assert f"{a32['total_cow_mib']:.2f} MiB" in md
    assert f"{a32['savings_vs_bf16_prefix_broken']:.2f}x" in md
    assert f"{data['phase_n16']['isolation_passed']}/{data['phase_n16']['isolation_total']}" in md
    assert f"{data['cudagraph_decode']['mean_tok_s']:.2f} tok/s" in md
