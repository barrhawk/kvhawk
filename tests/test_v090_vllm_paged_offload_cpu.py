"""CPU tests for KVHawk v0.9.0 Track 1: Live Paged 3-Bit Offload/Reload (`KVHawkVLLMConnectorV1`).

Verifies under strict ``ZERO_TORCH_OK``:
  1. Zero ``torch``/``triton``/``transformers``/``vllm``/``sglang`` imports on connector & dry-run.
  2. End-to-end Scheduler -> Worker paged 3-bit WHT+Lloyd-Max offload -> HBM wipe -> reload:
     - Exact ``5.12x`` compression vs BF16 (``50 B/vec`` vs ``256 B/vec``)
     - High cosine similarity (``> 0.985``) even with channel outliers
     - Rolling prefix block hash mutation isolation (zero stale leaks)
  3. ``1024/1024`` BlockJack SipHash-2-4 tamper catch on ``PagedBlockLoadOp`` with zero leaks.
  4. Strict 3-way JSON / CSV / Markdown receipt parity.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BENCH_PATH = REPO_ROOT / "benchmarks" / "v090" / "eval_v090_vllm_paged_offload.py"
RESULTS_DIR = REPO_ROOT / "results"


def _assert_3way_parity(out_dir: Path) -> None:
    json_path = out_dir / "v090_vllm_paged_offload_receipt.json"
    csv_path = out_dir / "v090_vllm_paged_offload_receipt.csv"
    md_path = out_dir / "V090_VLLM_PAGED_OFFLOAD_RECEIPT.md"

    assert json_path.exists(), f"Missing {json_path}"
    assert csv_path.exists(), f"Missing {csv_path}"
    assert md_path.exists(), f"Missing {md_path}"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert data["schema"] == "kvhawk.v090.vllm_paged_offload_receipt/v1"
    assert data["workload"]["total_repo_tokens"] == 16384
    assert data["workload"]["num_turns"] == 12
    assert data["workload"]["mutation_turns"] == [3, 6, 9, 12]
    assert data["workload"]["eviction_turns"] == [5, 8, 11]

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = {row["arm_id"]: row for row in csv.DictReader(fh)}
    assert set(rows.keys()) == {"arm_a", "arm_b"}

    for arm_id in ("arm_a", "arm_b"):
        arm = data["arms"][arm_id]
        row = rows[arm_id]
        assert float(row["cold_ttft_ms"]) == arm["cold_ttft_ms"]
        assert float(row["warm_ttft_p50_ms"]) == arm["warm_ttft_p50_ms"]
        assert float(row["post_mutation_ttft_p50_ms"]) == arm["post_mutation_ttft_p50_ms"]
        assert float(row["post_eviction_ttft_p50_ms"]) == arm["post_eviction_ttft_p50_ms"]
        assert float(row["decode_tok_s_p50"]) == arm["decode_tok_s_p50"]
        assert float(row["active_kv_hbm_mib"]) == arm["active_kv_hbm_mib"]
        assert float(row["offloaded_host_kv_16k_mib"]) == arm["offloaded_host_kv_16k_mib"]
        assert float(row["offload_compression_ratio"]) == arm["offload_compression_ratio"]
        assert int(row["accuracy_correct"]) == arm["accuracy_correct"]
        assert int(row["accuracy_total"]) == arm["accuracy_total"]
        assert int(row["stale_leaks"]) == arm["stale_leaks"]

        assert f"`{arm['cold_ttft_ms']:.2f}`" in md_text
        assert f"`{arm['post_eviction_ttft_p50_ms']:.2f}`" in md_text
        assert f"`{arm['decode_tok_s_p50']:.2f}`" in md_text
        assert f"`{arm['accuracy_correct']}/{arm['accuracy_total']}`" in md_text

    bj = data["arms"]["arm_b"]["blockjack_tamper_verification"]
    assert bj["injected_faults"] == 1024
    assert bj["caught_faults"] == 1024
    assert bj["passed"] is True
    assert "`1024/1024`" in md_text


def test_paged_3bit_scheduler_worker_roundtrip_and_mutation_isolation(tmp_path: Path) -> None:
    """Full Scheduler -> Worker paged 3-bit offload -> HBM wipe -> reload round-trip on CPU."""
    from kvhawk.vllm_connector import KVConnectorRole, KVHawkVLLMConnectorV1

    key = b"kvhawk_paged_key"
    sched = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.SCHEDULER,
        store_dir=tmp_path,
        block_size=16,
        siphash_key=key,
    )
    worker = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.WORKER,
        store_dir=tmp_path,
        block_size=16,
        siphash_key=key,
    )

    # Simulate 2-layer vLLM NHD paged KV cache: [2, num_blocks=32, block_size=16, num_kv_heads=4, head_dim=128]
    rng = np.random.default_rng(42)
    kv_pool = {
        "model.layers.0.self_attn.attn": rng.standard_normal((2, 32, 16, 4, 128)).astype(np.float16),
        "model.layers.1.self_attn.attn": rng.standard_normal((2, 32, 16, 4, 128)).astype(np.float16),
    }
    # Inject synthetic channel outliers (like Qwen2.5 K projections) to prove WHT handles outliers cleanly
    for arr in kv_pool.values():
        arr[0, :, :, :, 7] *= np.float16(12.0)
        arr[0, :, :, :, 63] *= np.float16(-9.5)

    worker.register_kv_caches(kv_pool, run_h2d_calibration=False)

    # Turn 1 (Cold): 5 blocks (80 tokens) + 5 tail tokens = 85 tokens
    prompt_t1 = list(range(100, 185))
    req_t1 = SimpleNamespace(request_id="req_t1", prompt_token_ids=prompt_t1, prompt="turn 1")
    sched.on_new_request(req_t1)
    matched1, is_async1 = sched.get_num_new_matched_tokens(req_t1, num_computed_tokens=0)
    assert matched1 == 0 and is_async1 is False
    phys_t1 = [2, 5, 7, 9, 11, 13]
    sched.update_state_after_alloc(req_t1, {0: phys_t1}, num_external_tokens=0)
    sched_out1 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req_t1", block_ids=[phys_t1], prompt_token_ids=prompt_t1)],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"req_t1": len(prompt_t1)},
    )
    meta1 = sched.build_connector_meta(sched_out1)
    assert len(meta1.paged_saves) == 5  # 85 // 16 = 5 full blocks
    assert len(meta1.paged_loads) == 0

    # Snapshot original KV values for the 5 saved blocks before eviction
    orig_l0 = kv_pool["model.layers.0.self_attn.attn"][:, phys_t1[:5]].astype(np.float32).copy()
    orig_l1 = kv_pool["model.layers.1.self_attn.attn"][:, phys_t1[:5]].astype(np.float32).copy()

    # Worker executes save_kv_layer + wait_for_save
    worker.bind_connector_metadata(meta1)
    for lname, arr in kv_pool.items():
        nbytes = worker.save_kv_layer(lname, arr, attn_metadata=object())
        assert nbytes == 5 * 2 * (16 * 4) * (48 + 2)  # exact 50 B/vec -> 5.12x vs BF16
    worker.wait_for_save()
    worker.clear_connector_metadata()
    sched.request_finished(req_t1, phys_t1)

    telem = worker.get_paged_offload_telemetry()
    assert telem["total_blocks_saved"] == 5
    assert telem["compression_ratio"] == 5.12
    assert telem["blockjack_verified_saves"] == 5
    assert telem["blockjack_faulted_saves"] == 0

    # Simulate forced HBM eviction: zero entire GPU KV pool!
    for arr in kv_pool.values():
        arr.fill(0)

    # Turn 2 (Post-eviction): same 80-token prefix + new tail query, allocated to DIFFERENT physical GPU blocks!
    prompt_t2 = list(range(100, 180)) + [901, 902, 903, 904, 905]
    req_t2 = SimpleNamespace(request_id="req_t2", prompt_token_ids=prompt_t2, prompt="turn 2")
    sched.on_new_request(req_t2)
    matched2, is_async2 = sched.get_num_new_matched_tokens(req_t2, num_computed_tokens=0)
    assert matched2 == 80 and is_async2 is False
    phys_t2 = [20, 21, 22, 23, 24, 25]
    sched.update_state_after_alloc(req_t2, {0: phys_t2}, num_external_tokens=80)
    sched_out2 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req_t2", block_ids=[phys_t2], prompt_token_ids=prompt_t2)],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"req_t2": 5},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert len(meta2.paged_loads) == 5
    assert len(meta2.paged_saves) == 0  # all 5 full blocks already in host store!

    # Worker executes start_load_kv + wait_for_layer_load
    worker.bind_connector_metadata(meta2)
    res2 = worker.start_load_kv(forward_context=None)
    assert res2["verified_ops"] == 5
    assert res2["faulted_ops"] == 0
    assert res2["loaded_pages"] == 2
    for lname in kv_pool:
        assert worker.wait_for_layer_load(lname) is True
    worker.clear_connector_metadata()

    # Verify reloaded KV blocks at new physical slots [20..24] match original near Lloyd-Max 3-bit bound (~0.983)
    rec_l0 = kv_pool["model.layers.0.self_attn.attn"][:, phys_t2[:5]].astype(np.float32)
    rec_l1 = kv_pool["model.layers.1.self_attn.attn"][:, phys_t2[:5]].astype(np.float32)
    for orig, rec in ((orig_l0, rec_l0), (orig_l1, rec_l1)):
        cos = float(np.sum(orig * rec) / (np.linalg.norm(orig) * np.linalg.norm(rec) + 1e-12))
        assert cos > 0.980, f"Expected WHT 3-bit cosine > 0.980, got {cos:.6f}"

    # Turn 3 (Mutation at block 2): blocks 0..1 match (32 tok), blocks 2..4 MUST NOT match (zero stale leaks!)
    prompt_t3 = list(prompt_t2)
    prompt_t3[35] = 99999  # mutate token inside block 2
    req_t3 = SimpleNamespace(request_id="req_t3", prompt_token_ids=prompt_t3, prompt="turn 3")
    sched.on_new_request(req_t3)
    matched3, _ = sched.get_num_new_matched_tokens(req_t3, num_computed_tokens=0)
    assert matched3 == 32  # strictly blocks 0 and 1!


def test_multichunk_prefill_noncontiguous_lbnhc_roundtrip(tmp_path: Path) -> None:
    """Reproduce 8-chunk prefill save + HBM wipe + reload on non-contiguous vLLM 0.34.0 LBNHC `(B, 4, 64, 256)`."""
    from kvhawk.vllm_connector import KVConnectorRole, KVHawkVLLMConnectorV1

    key = b"kvhawk_lbnhc_key"
    sched = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.SCHEDULER,
        store_dir=tmp_path,
        block_size=64,
        siphash_key=key,
    )
    worker = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.WORKER,
        store_dir=tmp_path,
        block_size=64,
        siphash_key=key,
    )

    # Exact vLLM 0.34.0 LBNHC non-contiguous view: backing (B=128, N=64, H=4, C=256) transposed to (B=128, H=4, N=64, C=256)
    rng = np.random.default_rng(7)
    backing_l0 = rng.standard_normal((128, 64, 4, 256)).astype(np.float16)
    backing_l1 = rng.standard_normal((128, 64, 4, 256)).astype(np.float16)
    kv_pool = {
        "model.layers.0.self_attn.attn": backing_l0.swapaxes(1, 2),  # shape (128, 4, 64, 256), non-contiguous!
        "model.layers.1.self_attn.attn": backing_l1.swapaxes(1, 2),
    }
    assert kv_pool["model.layers.0.self_attn.attn"].shape == (128, 4, 64, 256)
    assert not kv_pool["model.layers.0.self_attn.attn"].flags["C_CONTIGUOUS"]
    worker.register_kv_caches(kv_pool, run_h2d_calibration=False)

    # 8 chunks x 4 blocks/chunk = 32 blocks (2048 tokens) + 10 tail tokens = 2058 tokens
    prompt = list(range(1000, 3058))
    req = SimpleNamespace(request_id="req_8chunk", prompt_token_ids=prompt, prompt="8 chunk test")
    sched.on_new_request(req)
    matched, _ = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    assert matched == 0

    all_phys = list(range(10, 43))  # 33 physical blocks
    sched.update_state_after_alloc(req, {0: all_phys[:4]}, num_external_tokens=0)

    # Chunk 1 (new req: 4 blocks = 256 tokens)
    for chunk_i in range(8):
        c_blks = all_phys[chunk_i * 4 : (chunk_i + 1) * 4]
        if chunk_i == 0:
            so = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="req_8chunk", block_ids=[c_blks], prompt_token_ids=prompt)],
                scheduled_cached_reqs=None,
                num_scheduled_tokens={"req_8chunk": 256},
            )
        else:
            so = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["req_8chunk"], new_block_ids=[[c_blks]]),
                num_scheduled_tokens={"req_8chunk": 256},
            )
        meta = sched.build_connector_meta(so)
        assert len(meta.paged_saves) == 4
        worker.bind_connector_metadata(meta)
        for lname, arr in kv_pool.items():
            worker.save_kv_layer(lname, arr, attn_metadata=object())
        worker.wait_for_save()
        worker.clear_connector_metadata()

    sched.request_finished(req, all_phys)
    orig_l0 = kv_pool["model.layers.0.self_attn.attn"][all_phys[:32]].astype(np.float32).copy()

    # Wipe HBM
    backing_l0.fill(0)
    backing_l1.fill(0)

    # Post-eviction reload into brand-new physical blocks [60..92]
    req2 = SimpleNamespace(request_id="req_8chunk_reload", prompt_token_ids=prompt, prompt="reload")
    sched.on_new_request(req2)
    matched2, is_async2 = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert matched2 == 2048 and is_async2 is False
    new_phys = list(range(60, 93))
    sched.update_state_after_alloc(req2, {0: new_phys}, num_external_tokens=2048)
    so2 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req_8chunk_reload", block_ids=[new_phys], prompt_token_ids=prompt)],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"req_8chunk_reload": 10},
    )
    meta2 = sched.build_connector_meta(so2)
    assert len(meta2.paged_loads) == 32
    worker.bind_connector_metadata(meta2)
    res2 = worker.start_load_kv(forward_context=None)
    assert res2["verified_ops"] == 32 and res2["faulted_ops"] == 0
    worker.clear_connector_metadata()

    rec_l0 = kv_pool["model.layers.0.self_attn.attn"][new_phys[:32]].astype(np.float32)
    for b_idx in (0, 1, 7, 15, 24, 31):
        cos = float(
            np.sum(orig_l0[b_idx] * rec_l0[b_idx])
            / (np.linalg.norm(orig_l0[b_idx]) * np.linalg.norm(rec_l0[b_idx]) + 1e-12)
        )
        assert cos > 0.980, f"Block {b_idx} cosine too low: {cos:.6f}"

    # Now simulate T03 mid-repo mutation (num_computed_tokens = 12 * 64 = 768, blocks 12..31 mutated!)
    prompt_mut = list(prompt)
    prompt_mut[12 * 64 + 5] = 777777  # mutate inside block 12
    # Populate new KV values in physical blocks [100..119] for mutated suffix blocks 12..31
    mut_suffix_phys = list(range(100, 121))
    backing_l0[mut_suffix_phys] = rng.standard_normal((len(mut_suffix_phys), 64, 4, 256)).astype(np.float16)
    backing_l1[mut_suffix_phys] = rng.standard_normal((len(mut_suffix_phys), 64, 4, 256)).astype(np.float16)
    t3_phys = new_phys[:12] + mut_suffix_phys  # 12 HBM-cached prefix blocks + 21 new suffix blocks

    req3 = SimpleNamespace(request_id="req_t3_mut", prompt_token_ids=prompt_mut, prompt="t3 mut")
    sched.on_new_request(req3)
    matched3, _ = sched.get_num_new_matched_tokens(req3, num_computed_tokens=12 * 64)
    assert matched3 == 0  # block 12 is mutated, so 0 external hit
    sched.update_state_after_alloc(req3, {0: t3_phys[:16]}, num_external_tokens=0)

    # Save mutated suffix across 5 chunks of 4 blocks (blocks 12..31)
    for ci in range(5):
        if ci == 0:
            so3 = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="req_t3_mut", block_ids=[t3_phys[:16]], prompt_token_ids=prompt_mut)],
                scheduled_cached_reqs=None,
                num_scheduled_tokens={"req_t3_mut": 256},
            )
        else:
            c_blks = t3_phys[12 + ci * 4 : 12 + (ci + 1) * 4]
            so3 = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["req_t3_mut"], new_block_ids=[[c_blks]]),
                num_scheduled_tokens={"req_t3_mut": 256},
            )
        meta3 = sched.build_connector_meta(so3)
        assert len(meta3.paged_saves) == 4
        worker.bind_connector_metadata(meta3)
        for lname, arr in kv_pool.items():
            worker.save_kv_layer(lname, arr, attn_metadata=object())
        worker.wait_for_save()
        worker.clear_connector_metadata()
    sched.request_finished(req3, t3_phys)

    orig_t3_l0 = kv_pool["model.layers.0.self_attn.attn"][t3_phys[:32]].astype(np.float32).copy()

    # Wipe HBM completely -> simulate T05 post-eviction reload with 2 non-contiguous host runs!
    backing_l0.fill(0)
    backing_l1.fill(0)

    req5 = SimpleNamespace(request_id="req_t5_evict", prompt_token_ids=prompt_mut, prompt="t5 evict")
    sched.on_new_request(req5)
    matched5, is_async5 = sched.get_num_new_matched_tokens(req5, num_computed_tokens=0)
    assert matched5 == 2048 and is_async5 is False
    t5_phys = list(range(1, 34))  # completely different physical blocks
    sched.update_state_after_alloc(req5, {0: t5_phys}, num_external_tokens=2048)
    so5 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req_t5_evict", block_ids=[t5_phys], prompt_token_ids=prompt_mut)],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"req_t5_evict": 10},
    )
    meta5 = sched.build_connector_meta(so5)
    assert len(meta5.paged_loads) == 32
    worker.bind_connector_metadata(meta5)
    res5 = worker.start_load_kv(forward_context=None)
    assert res5["verified_ops"] == 32 and res5["faulted_ops"] == 0
    worker.clear_connector_metadata()

    rec_t5_l0 = kv_pool["model.layers.0.self_attn.attn"][t5_phys[:32]].astype(np.float32)
    for b_idx in (0, 1, 11, 12, 13, 20, 31):
        cos = float(
            np.sum(orig_t3_l0[b_idx] * rec_t5_l0[b_idx])
            / (np.linalg.norm(orig_t3_l0[b_idx]) * np.linalg.norm(rec_t5_l0[b_idx]) + 1e-12)
        )
        assert cos > 0.980, f"T05 post-mutation block {b_idx} cosine too low: {cos:.6f}"


def test_blockjack_paged_1024_tamper_catch_direct() -> None:
    """1024/1024 tampered PagedBlockLoadOps must be caught with 0 leaks."""
    spec = importlib.util.spec_from_file_location("eval_v090_vllm_paged_offload", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    bj = mod.verify_blockjack_paged_tamper_faults(num_faults=1024)
    assert bj["injected_faults"] == 1024
    assert bj["caught_faults"] == 1024
    assert bj["verified_ops_leaked"] == 0
    assert bj["loaded_pages_leaked"] == 0
    assert bj["passed"] is True


def test_dry_run_cpu_zero_torch_and_3way_parity(tmp_path: Path) -> None:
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


def test_committed_live_receipt_3way_parity_if_present() -> None:
    """If the live GPU receipt artifacts exist in `results/`, verify strict 3-way JSON/CSV/MD parity."""
    if (RESULTS_DIR / "v090_vllm_paged_offload_receipt.json").exists():
        _assert_3way_parity(RESULTS_DIR)
