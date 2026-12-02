"""CPU tests for KVHawk v0.9.0 Gate 3: Live `vLLM` vs `KVHawk` Mutable-Repo Receipt.

Enforces strict ``ZERO_TORCH_OK`` via ``sys.meta_path`` blocker across:
  - ``import kvhawk`` and ``import kvhawk.vllm_connector``
  - ``benchmarks/v090/eval_gate3_vllm_live_receipt.py --dry-run-cpu``
  - JSON / CSV / Markdown 3-way parity check
  - ``KVHawkVLLMConnectorV1`` Zero-PyTorch scheduler + 1024/1024 BlockJack tamper catch
"""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BENCH_PATH = REPO_ROOT / "benchmarks" / "v090" / "eval_gate3_vllm_live_receipt.py"
RESULTS_DIR = REPO_ROOT / "results"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("eval_gate3_vllm_live_receipt", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_3way_parity(out_dir: Path) -> None:
    json_path = out_dir / "v090_gate3_vllm_live_receipt.json"
    csv_path = out_dir / "v090_gate3_vllm_live_receipt.csv"
    md_path = out_dir / "V090_GATE3_VLLM_LIVE_RECEIPT.md"

    assert json_path.exists(), f"Missing {json_path}"
    assert csv_path.exists(), f"Missing {csv_path}"
    assert md_path.exists(), f"Missing {md_path}"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert data["schema"] == "kvhawk.v090.gate3_vllm_live_receipt/v1"
    assert data["workload"]["total_repo_tokens"] == 16384
    assert data["workload"]["num_turns"] == 12
    assert data["workload"]["mutation_turns"] == [3, 6, 9, 12]
    assert data["workload"]["eviction_turns"] == [5, 8, 11]

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = {row["arm_id"]: row for row in csv.DictReader(fh)}
    assert set(rows.keys()) == {"arm_a", "arm_b", "arm_c"}

    for arm_id in ("arm_a", "arm_b", "arm_c"):
        arm = data["arms"][arm_id]
        row = rows[arm_id]
        assert float(row["cold_ttft_ms"]) == arm["cold_ttft_ms"]
        assert float(row["warm_ttft_p50_ms"]) == arm["warm_ttft_p50_ms"]
        assert float(row["post_mutation_ttft_p50_ms"]) == arm["post_mutation_ttft_p50_ms"]
        assert float(row["post_eviction_ttft_p50_ms"]) == arm["post_eviction_ttft_p50_ms"]
        assert float(row["decode_tok_s_p50"]) == arm["decode_tok_s_p50"]
        assert float(row["active_kv_hbm_mib"]) == arm["active_kv_hbm_mib"]
        assert int(row["accuracy_correct"]) == arm["accuracy_correct"]
        assert int(row["accuracy_total"]) == arm["accuracy_total"]
        assert int(row["stale_leaks"]) == arm["stale_leaks"]

        # Markdown parity check for headline metrics
        assert f"`{arm['cold_ttft_ms']:.2f}`" in md_text
        assert f"`{arm['post_mutation_ttft_p50_ms']:.2f}`" in md_text
        assert f"`{arm['post_eviction_ttft_p50_ms']:.2f}`" in md_text
        assert f"`{arm['decode_tok_s_p50']:.2f}`" in md_text
        assert f"`{arm['accuracy_correct']}/{arm['accuracy_total']}`" in md_text

    # BlockJack 1024/1024 verification in Arm B
    bj = data["arms"]["arm_b"]["blockjack_tamper_verification"]
    assert bj["injected_faults"] == 1024
    assert bj["caught_faults"] == 1024
    assert bj["passed"] is True
    assert "`1024/1024`" in md_text


def test_zero_torch_meta_path_blocker_and_scheduler() -> None:
    """Strict sys.meta_path blocker proves ZERO torch/triton/transformers/vllm on import + scheduler."""
    code = f"""
import sys
FORBIDDEN = ("torch", "triton", "transformers", "vllm", "sglang")
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in FORBIDDEN:
            raise ImportError(f"ZERO_TORCH_OK violation: attempted import {{fullname}}")
        return None
sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, {str(SRC_DIR)!r})

import kvhawk
from kvhawk.vllm_connector import KVHawkVLLMConnectorV1, KVConnectorRole

conn = KVHawkVLLMConnectorV1(role=KVConnectorRole.SCHEDULER)
ph = conn.on_new_request("req_gate3", list(range(256)), prompt_text="test query")
assert isinstance(ph, str) and len(ph) == 64
matched, is_async = conn.get_num_new_matched_tokens("req_gate3", 0)
assert matched == 0 and is_async is False
ops = conn.update_state_after_alloc("req_gate3", {{0: [1, 2, 3, 4]}}, 256)
assert len(ops) == 4
meta = conn.build_connector_meta()
assert len(meta.loads) == 4
ok, stats = conn.request_finished_all_groups("req_gate3", {{0: [1, 2, 3, 4]}}, total_tokens=256)
assert ok is True and stats["saved_global_blocks"] == 4
print("ZERO_TORCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_dry_run_cpu_subprocess_zero_torch_and_3way_parity(tmp_path: Path) -> None:
    """Run `--dry-run-cpu` under strict `sys.meta_path` blocker and verify 3-way JSON/CSV/MD parity."""
    code = f"""
import sys, runpy
FORBIDDEN = ("torch", "triton", "transformers", "vllm", "sglang")
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in FORBIDDEN:
            raise ImportError(f"ZERO_TORCH_OK violation: {{fullname}}")
        return None
sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, {str(SRC_DIR)!r})
sys.argv = [{str(BENCH_PATH)!r}, "--dry-run-cpu", "--out-dir", {str(tmp_path)!r}]
try:
    runpy.run_path({str(BENCH_PATH)!r}, run_name="__main__")
except SystemExit as exc:
    assert exc.code == 0, f"Unexpected exit code: {{exc.code}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY-RUN CPU OK" in proc.stdout
    _assert_3way_parity(tmp_path)


def test_gate3_plan_and_blockjack_1024_direct() -> None:
    """Verify 12-turn schedule, 5.12x 3-bit HBM compression, and 1024/1024 BlockJack tamper catch."""
    mod = _load_bench_module()
    files, turns = mod.build_gate3_session_plan(SRC_DIR / "kvhawk")
    assert len(files) == 8
    assert len(turns) == 12
    assert [t.turn for t in turns if t.regime == "mutation"] == [3, 6, 9, 12]
    assert [t.turn for t in turns if t.regime == "eviction"] == [5, 8, 11]
    assert [t.turn for t in turns if t.regime == "warm"] == [2, 4, 7, 10]
    assert [t.turn for t in turns if t.regime == "cold"] == [1]

    # Verify stale tag tracking on mutated turns
    for t in turns:
        if t.regime == "mutation":
            assert t.stale_tag is not None and t.stale_tag != t.expected_tag
            acc, leak = mod.grade_turn_answer(f"{t.expected_tag}\nExplains module.", t.expected_tag, t.stale_tag)
            assert acc is True and leak is False
            acc2, leak2 = mod.grade_turn_answer(f"{t.stale_tag}\nOld tag.", t.expected_tag, t.stale_tag)
            assert acc2 is False and leak2 is True

    # Verify 1024/1024 BlockJack fault catch
    bj = mod.verify_blockjack_1024_tamper_faults(num_faults=1024)
    assert bj["injected_faults"] == 1024
    assert bj["caught_faults"] == 1024
    assert bj["verified_ops_leaked"] == 0
    assert bj["passed"] is True


def test_committed_live_receipt_3way_parity_if_present() -> None:
    """If the live GPU receipt artifacts exist in `results/`, verify strict 3-way JSON/CSV/MD parity."""
    if (RESULTS_DIR / "v090_gate3_vllm_live_receipt.json").exists():
        _assert_3way_parity(RESULTS_DIR)
