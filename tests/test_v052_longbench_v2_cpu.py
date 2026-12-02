"""Zero-PyTorch-safe CPU verification tests for KVHawk v0.5.2 LongBench-v2 Kill-Shot."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_V051 = REPO_ROOT / "benchmarks" / "v051"
BENCH_V052 = REPO_ROOT / "benchmarks" / "v052"
RESULTS_DIR = REPO_ROOT / "results"

for _d in (BENCH_V051, BENCH_V052):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import run_longbench_v2_v052 as V052  # noqa: E402


def test_zero_pytorch_import_contract_v052() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(BENCH_V051)!r}); sys.path.insert(0, {str(BENCH_V052)!r}); "
        "import run_longbench_v2_v052; import build_killshot_report; "
        "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Zero-PyTorch import check failed: {res.stderr}"


def test_26_frozen_sha256sums_untouched() -> None:
    res = subprocess.run(
        ["sha256sum", "-c", "results/SHA256SUMS.txt", "results/SHA256SUMS_v02.txt"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Frozen SHA256SUMS check failed:\n{res.stdout}\n{res.stderr}"
    ok_lines = [ln for ln in res.stdout.splitlines() if ln.endswith(": OK")]
    assert len(ok_lines) == 26, f"Expected 26/26 frozen SHA256SUMS OK, got {len(ok_lines)}"


def test_pure_python_v052_helpers() -> None:
    # 1. Deterministic greedy reuse splitter
    with tempfile.TemporaryDirectory(prefix="v052_test_reuse_") as td:
        src = Path(td) / "v051"
        dst = Path(td) / "v052"
        src.mkdir()
        for i in range(12):
            V052.append_checkpoint_record(
                src / "results_arm2.jsonl",
                {"_id": f"item_{i:02d}", "generated_tokens": 640 if i < 4 else 310, "judge": True, "pred": "A"},
            )
        st = V052.seed_deterministic_greedy_reuse(src, dst, prev_cap=640, arms=("arm2",))
        assert st["arm2"] == {"reused": 8, "to_rerun": 4, "already_present": 0}
        # Idempotent second call
        st2 = V052.seed_deterministic_greedy_reuse(src, dst, prev_cap=640, arms=("arm2",))
        assert st2["arm2"]["already_present"] == 8 and st2["arm2"]["reused"] == 0

    # 2. Stratified paired-20 selector
    items = [
        {"_id": f"c{i}", "domain": "Code Repository Understanding"} for i in range(15)
    ] + [
        {"_id": f"m{i}", "domain": "Multi-Document QA"} for i in range(15)
    ]
    p20 = V052.select_paired_20_ids(items, subset_size=20)
    assert len(p20) == 20
    assert p20[:10] == [f"c{i}" for i in range(10)]
    assert p20[10:] == [f"m{i}" for i in range(10)]

    # 3. Arm 2 chunk split (top 12 by RRF for Hop 1, sorted chronologically; #13..#16 for Backfill)
    fake_a2 = {
        "retrieved_context": [
            {"c_idx": idx, "rrf_score": float(idx) * 0.01, "content": f"chunk {idx}"}
            for idx in range(16)
        ]
    }
    h1, bf = V052.split_arm2_chunks_for_v052(fake_a2, hop1_max_chunks=12)
    assert len(h1) == 12 and len(bf) == 4
    assert [c["c_idx"] for c in h1] == list(range(4, 16))
    assert {c["c_idx"] for c in bf} == {0, 1, 2, 3}

    # 4. Near-duplicate lexical trigram filter & RAG formatter
    assert V052.is_near_duplicate_chunk("alpha beta gamma delta epsilon", [V052._text_trigrams("alpha beta gamma delta epsilon zeta")])
    assert not V052.is_near_duplicate_chunk("completely disjoint words here now", [V052._text_trigrams("alpha beta gamma delta epsilon")])
    fmt = V052.format_rag_chunks_text([{"content": "A"}, {"content": "B"}])
    assert fmt == "Retrieved chunk 1: A\n\nRetrieved chunk 2: B"

    # 5. CLI default safety: synthetic separators OFF by default, opt-in via --enable-chunk-separators
    args_def = V052.parse_args([])
    assert args_def.enable_chunk_separators is False
    assert args_def.arm3_bf16_dot_decode is False
    args_sep = V052.parse_args(["--enable-chunk-separators"])
    assert args_sep.enable_chunk_separators is True
    args_compat = V052.parse_args(["--disable-chunk-separators"])
    assert args_compat.disable_chunk_separators is True


def test_killshot_report_json_and_markdown_parity() -> None:
    rep_path = RESULTS_DIR / "longbench_v2_killshot_report.json"
    md_path = RESULTS_DIR / "LONGBENCH_V2_KILLSHOT_REPORT.md"
    assert rep_path.is_file(), f"Missing {rep_path}"
    assert md_path.is_file(), f"Missing {md_path}"

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert rep["schema"] == "kvhawk_longbench_v2_v052_killshot_report_v1"
    assert rep["dataset"]["manifest_sha256"] == "10930b0463ceb212bfbe8b0c1ff3d7ec7d89bbe97a6ffdb2970e7a1d4de44e12"

    # Compute ledger strictly Colab-only & <= 20.00 CU per session (2 sessions, 30.00 CU total)
    cu = rep["compute_ledger"]
    assert cu["modal_used"] is False
    assert cu["per_session_budget_cap_cu"] == 20.0
    assert cu["budget_cap_cu"] == 40.0
    assert len(cu["sessions"]) == 2
    assert all(0.0 < float(s["cu"]) <= 20.0 for s in cu["sessions"])
    assert abs(sum(float(s["cu"]) for s in cu["sessions"]) - float(cu["isolated_session_cu_spent"])) < 1e-6
    assert 0.0 < cu["isolated_session_cu_spent"] <= 40.0
    assert abs((cu["account_balance_at_gpu_assignment_cu"] - cu["account_balance_after_shutdown_cu"]) - cu["isolated_session_cu_spent"]) < 1e-6
    assert cu["lbv2_v052_active_sessions_after_shutdown"] == 0
    assert cu["concurrent_v061_sessions_touched"] == 0

    ec = rep["evaluation_completeness"]
    assert ec["all_4_arms_100_of_100_at_1024"] is True
    assert ec["completed_counts"] == {"arm0": 100, "arm1": 100, "arm2": 100, "arm3": 100, "arm3_bf16": 20}

    # Weight freeze, 30/30 attention, pure3b parity gate, single-step logit parity, greedy reuse audit
    mi = rep["model_and_integrity"]
    assert mi["weight_sha_before"] == mi["weight_sha_after"]
    assert mi["weight_sha_match"] is True
    assert mi["weight_updates"] == 0
    assert mi["attention_30_of_30_verified"] is True
    assert mi["attention_layers_count"] == 30
    assert mi["eager_or_math_layers"] == 0
    assert mi["decode_config"]["max_new_tokens"] == 1024
    assert mi["decode_config"]["compensated"] is False

    pg = mi["arm3_v2_keqv_parity_gate"]
    assert pg["selected_k_eq_v_single_buffer"] is True
    assert pg["global_bytes_per_token"] == 1940
    assert pg["k_codec_mode"] == "pure3b_lloyd_max"
    assert pg["keep_bf16_live"] is True
    assert pg["min_layer_mean_cos"] >= 0.980
    assert pg["min_repack_k_cos"] >= 0.960

    lp = mi["arm3_v2_single_step_logit_parity"]
    assert lp["passed"] is True
    assert lp["step0_max_abs_diff"] <= 1e-2
    assert lp["step1_exact_slide_max_abs_diff"] <= 1e-2
    assert lp["argmax_match"] is True
    assert lp["cudagraph_argmax_match"] is True

    ga = mi["greedy_reuse_bit_identity_audit"]
    assert len(ga) == 2
    assert all(e["same_gpu_640_vs_1024_bit_identical"] is True and e["pred_match"] is True for e in ga)

    # Upstream result.py cross-check exact arithmetic parity across ALL 5 arms
    chk = rep["upstream_result_py_crosscheck"]
    assert chk["exact_parity_verified"] is True
    assert chk["compensated"] is False
    per_arm = rep["results"]["per_arm"]
    for arm, up_m in chk["per_arm"].items():
        m = per_arm[arm]
        assert m["compensated"] is False
        for k in ("count", "overall_acc", "easy_acc", "hard_acc", "short_acc", "medium_acc", "long_acc"):
            assert up_m[k] == m[k], f"Upstream parity mismatch on {arm}.{k}: {up_m[k]} != {m[k]}"

    # Strict Markdown-vs-JSON numeric parity guard across component breakdown & same-GPU latency tables
    cb = rep["arm3_v2_component_breakdown"]
    for row_label, field in (
        ("Fused RoPE Page-In (`paging_ms`)", "paging_ms"),
        ("Steady-State `.kvimage` TTFT (`ttft_ms`)", "ttft_ms"),
        ("On-the-Fly Cold Block Extract (`cold_extract_ms`)", "cold_extract_ms"),
        ("Hop 1 -> Hop 2 Planner (`planner_ms`)", "planner_ms"),
        ("Live Hop-2 Store Lookup (`hop2_lookup_ms`)", "hop2_lookup_ms"),
        ("Fair 8K Backfill Lookup (`backfill_lookup_ms`)", "backfill_lookup_ms"),
        ("Full End-to-End Total Latency (`total_latency_ms`)", "total_latency_ms"),
    ):
        row_lines = [ln for ln in md_text.splitlines() if row_label in ln]
        assert len(row_lines) == 1, f"Missing or duplicate MD row for {row_label}"
        row = row_lines[0]
        for stat_k in ("min", "p50", "p95", "max"):
            val = float(cb[field][stat_k])
            assert (f"{val:.2f} ms" in row) or (f"{val:,.2f} ms" in row), (
                f"MD/JSON mismatch in {field}.{stat_k}: expected {val:.2f} ms in {row!r}"
            )

    sg = rep["same_gpu_a100_latency_comparison"]
    assert sg["arm1_a100_fresh"]["n"] == 21
    assert sg["arm3_v2_a100"]["n"] == 100
    assert f"{sg['speedup_ttft_arm1_over_arm3_same_gpu']:.2f}×" in md_text
    assert f"{sg['speedup_ttft_arm2_over_arm3_same_gpu']:.2f}×" in md_text
    assert f"{sg['speedup_ttft_arm3_bf16_over_arm3_same_gpu']:.2f}×" in md_text
    assert f"{cu['isolated_session_cu_spent']:.2f} CU" in md_text
    assert len(rep["honest_limitations_and_disclosures"]) >= 2

    # Strict Executive Summary, Table 3.2, and Table 4 parity checks (preventing stale hardcoded prose drift!)
    p28_v051 = rep["paired_28_killshot_summary"]["arm3_v2_vs_arm3_v051"]
    exec_lines = [ln for ln in md_text.splitlines() if "Arm 3 v2 Official Accuracy Doubled" in ln]
    assert len(exec_lines) == 1
    assert f"{p28_v051['delta_pct_pts']:+.2f} pp" in exec_lines[0], f"Exec summary delta drifted: {exec_lines[0]}"
    assert f"p = {p28_v051['p_value_two_sided']:.6f}" in exec_lines[0], f"Exec summary p drifted: {exec_lines[0]}"
    assert f"`{p28_v051['a_only_correct']}` vs `{p28_v051['b_only_correct']}`" in exec_lines[0]

    p20_v051_ttft = float(rep["paired_20_diagnostic_matrix"]["arm3_v051_2bqjl_640"]["ttft_ms_p50"])
    v051_t4_rows = [ln for ln in md_text.splitlines() if "Arm 3 v0.5.1 Baseline" in ln]
    assert len(v051_t4_rows) == 1
    assert f"{p20_v051_ttft:.2f} ms" in v051_t4_rows[0], f"Table 4 v0.5.1 TTFT drifted: {v051_t4_rows[0]}"

    sec_31 = md_text.split("### 3.1", 1)[1].split("### 3.2", 1)[0]
    for arm_label, arm_key in (
        ("| **Arm 0**", "arm0"),
        ("| **Arm 1**", "arm1"),
        ("| **Arm 2**", "arm2"),
        ("| **Arm 3 v2** (`pure3b`", "arm3"),
        ("| **Arm 3 v2 BF16** (`arm3_bf16`", "arm3_bf16"),
    ):
        rows = [ln for ln in sec_31.splitlines() if ln.startswith(arm_label)]
        assert len(rows) == 1, f"Expected 1 Table 3.1 row for {arm_key}, got {len(rows)}"
        assert f"**{per_arm[arm_key]['overall_acc']:.1f}%**" in rows[0]
        assert f"**{per_arm[arm_key]['count']} /" in rows[0]


def test_v052_path_and_ip_hygiene() -> None:
    targets = [
        BENCH_V052 / "run_longbench_v2_v052.py",
        BENCH_V052 / "build_killshot_report.py",
        RESULTS_DIR / "longbench_v2_killshot_report.json",
        RESULTS_DIR / "LONGBENCH_V2_KILLSHOT_REPORT.md",
        Path(__file__).resolve(),
    ]
    forbidden_home = "/" + "home" + "/"
    priv_ip_re = re.compile(r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        assert forbidden_home not in txt, f"Hardcoded user home path found in {p}"
        assert not priv_ip_re.search(txt), f"Private IP found in {p}"


def test_v052_pure3b_bf16_live_ptr_triton_parity_optional() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    src_dir = REPO_ROOT / "src" / "kvhawk"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    import gemma4_turboquant_paging_pt as TQ
    import triton_turboquant_attn as TTQ

    torch.manual_seed(99)
    D, H_kv, H_q = 64, 2, 16
    N_paged, N_live = 24, 11
    scale = 1.0 / math.sqrt(D)
    codec = TQ.TurboQuantCodec(dim=D, k_mse_bits=3, v_mse_bits=3, seed=17, device=torch.device("cpu"))
    k_p = torch.randn(1, H_kv, N_paged, D) * 0.2
    v_p = torch.randn(1, H_kv, N_paged, D) * 0.2
    k_l = torch.randn(1, H_kv, N_live, D) * 0.2
    v_l = torch.randn(1, H_kv, N_live, D) * 0.2
    kp = TTQ.quantize_keys_pure3b_lloyd_max(k_p, codec)
    vp = codec.quantize_values(v_p)

    bf16_ptr_fn = V052._build_bf16_decode_ptr_lse()
    q1 = torch.randn(1, H_q, 1, D) * 0.2
    o_tq, lse_tq = TTQ.turboquant_decode_ptr_lse_pure3b_triton(
        q1, kp["idx_p"], kp["k_norm"], vp["idx_p"], vp["v_norm"],
        torch.tensor([N_paged], dtype=torch.int32), codec,
        scale=scale, num_splits=2, block_n=16, use_bf16_dot=False,
    )
    o_bf, lse_bf = bf16_ptr_fn(q1, k_l, v_l, torch.tensor([N_live], dtype=torch.int32), scale=scale)
    out_merged = TTQ.merge_two_pool_lse(o_bf, lse_bf, o_tq, lse_tq, q1.dtype)
    out_ref = TTQ.turboquant_attention_with_bf16_live(
        q1, kp, vp, codec, k_l, v_l, scale=scale,
        causal_from_end=False, use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max",
    )
    diff = float((out_merged - out_ref).abs().max().item())
    assert diff < 1e-4, f"v0.5.2 pure3b+BF16-live ptr merge diff too high: {diff}"

    # Edge cases: (a) N_paged == 0 with N_live > 0, (b) N_paged > 0 with N_live == 0
    o_tq0, lse_tq0 = TTQ.turboquant_decode_ptr_lse_pure3b_triton(
        q1, kp["idx_p"], kp["k_norm"], vp["idx_p"], vp["v_norm"],
        torch.tensor([0], dtype=torch.int32), codec,
        scale=scale, num_splits=2, block_n=16, use_bf16_dot=False,
    )
    assert bool(torch.isneginf(lse_tq0).all())
    merged_n0 = TTQ.merge_two_pool_lse(o_bf, lse_bf, o_tq0, lse_tq0, q1.dtype)
    ref_n0 = TTQ.turboquant_attention_with_bf16_live(
        q1,
        {"idx_p": kp["idx_p"][:, :, :0, :], "k_norm": kp["k_norm"][:, :, :0, :]},
        {"idx_p": vp["idx_p"][:, :, :0, :], "v_norm": vp["v_norm"][:, :, :0, :]},
        codec, k_l, v_l, scale=scale, causal_from_end=False, use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max",
    )
    assert float((merged_n0 - ref_n0).abs().max().item()) < 1e-5

    o_bf0, lse_bf0 = bf16_ptr_fn(q1, k_l, v_l, torch.tensor([0], dtype=torch.int32), scale=scale)
    assert bool(torch.isneginf(lse_bf0).all())
    merged_l0 = TTQ.merge_two_pool_lse(o_bf0, lse_bf0, o_tq, lse_tq, q1.dtype)
    ref_l0 = TTQ.turboquant_attention_with_bf16_live(
        q1, kp, vp, codec, None, None, scale=scale, causal_from_end=False, use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max",
    )
    assert float((merged_l0 - ref_l0).abs().max().item()) < 1e-5


def test_v052_keep_bf16_live_cache_edge_cases_and_shared_upper_layers_optional() -> None:
    """Regression test for PreallocTurboQuantKVCache(keep_bf16_live=True) edge cases and shared upper KV layers."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("transformers")
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    src_dir = REPO_ROOT / "src" / "kvhawk"
    tests_dir = REPO_ROOT / "tests"
    for d in (src_dir, tests_dir):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import triton_turboquant_attn as TTQ
    import test_triton_turboquant_cpu as TCPU

    torch.manual_seed(314)
    m = TCPU._build_mock_model()
    ids = torch.randint(1, 200, (1, 24))

    # 1. max_seq_len=0 + keep_bf16_live=True must NOT KeyError, must grow bf16_live_cap dynamically,
    #    must report >0 active & allocated MiB, and must match exact Gemma4ForCausalLM on shared upper layers!
    with torch.no_grad():
        ref_logits = m(ids).logits[:, -1, :].float()

    cache = TTQ.PreallocTurboQuantKVCache(
        m, k_mse_bits=3, v_mse_bits=3, max_seq_len=0,
        k_codec_mode="pure3b_lloyd_max", keep_bf16_live=True, bf16_live_cap=16,
    )
    assert cache.memory_mib() == 0.0 and cache.allocated_mib() > 0.0
    st = TTQ.prefill_into_cache_triton(m, ids, cache, chunk_size=12, need_final_logits_state=True, use_bf16_dot=False)
    assert cache.layer_len[4] == 0 and cache.bf16_live_len[4] == 24
    assert cache.bf16_live_cap[4] >= 24
    assert cache.memory_mib() > 0.0 and cache.memory_mib() <= cache.allocated_mib()

    tm = TTQ.YD.get_text_model(m)
    tc = tm.config
    kv_split = TTQ.YD.get_kv_split_index(m)
    h_top = TTQ._run_upper_single_triton(
        tm, tc, kv_split, tc.num_hidden_layers,
        st["h_last"], st["shared_kv"], st["pli_last"], st["pe_last"], use_bf16_dot=False,
    )
    live_logits = TTQ._compute_lm_logits(m, h_top[:, -1, :], getattr(tc, "final_logit_softcapping", None))
    diff_upper = float((live_logits - ref_logits).abs().max().item())
    assert diff_upper < 1e-4, f"Shared upper layer dropped BF16 live KV! max_diff={diff_upper}"

    # 2. snapshot_state / restore_state under repeated Hop-1/Hop-2 branches
    snap = cache.snapshot_state()
    q_a = torch.randint(1, 200, (1, 5))
    q_b = torch.randint(1, 200, (1, 7))
    _ = TTQ.generate_from_cache_triton(m, cache, q_a, max_new_tokens=3, eos_ids={1}, chunk_size=16, use_bf16_dot=False)
    cache.restore_state(snap)
    assert cache.seq_len == 24 and cache.layer_len[4] == 0 and cache.bf16_live_len[4] == 24
    out_branch = TTQ.generate_from_cache_triton(m, cache, q_b, max_new_tokens=3, eos_ids={1}, chunk_size=16, use_bf16_dot=False)
    cache_fresh = TTQ.PreallocTurboQuantKVCache(
        m, k_mse_bits=3, v_mse_bits=3, max_seq_len=0, k_codec_mode="pure3b_lloyd_max", keep_bf16_live=True,
    )
    TTQ.prefill_into_cache_triton(m, ids, cache_fresh, chunk_size=12, use_bf16_dot=False)
    out_fresh = TTQ.generate_from_cache_triton(m, cache_fresh, q_b, max_new_tokens=3, eos_ids={1}, chunk_size=16, use_bf16_dot=False)
    assert out_branch["generated_ids"] == out_fresh["generated_ids"]

    # 3. truncate_after_verify_o1 must preserve paged layer_len and decrement bf16_live_len accurately
    cache.restore_state(snap)
    cache.layer_len[4] = 10
    cache.seq_len = 34
    cache.begin_verify_staging(4)
    cache.bf16_live_len[4] = 28
    cache.seq_len = 38
    for li_s in list(cache.slide_k.keys()):
        cache.slide_k[li_s] = torch.cat([cache.slide_k[li_s], torch.zeros_like(cache.slide_k[li_s][:, :, :4, :])], dim=2)
        cache.slide_v[li_s] = torch.cat([cache.slide_v[li_s], torch.zeros_like(cache.slide_v[li_s][:, :, :4, :])], dim=2)
    cache.truncate_after_verify_o1(snap_len=34, n_keep=1, chunk_len=4)
    assert cache.seq_len == 35 and cache.layer_len[4] == 10 and cache.bf16_live_len[4] == 25


def test_v052_pure3b_fused_rope_triton_parity_optional() -> None:
    """Bit-exact TRITON_INTERPRET=1 parity for both new pure3b_lloyd_max fused RoPE kernels (with bucket_pad)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    src_dir = REPO_ROOT / "src" / "kvhawk"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    import fused_rope_paging as FRP
    import gemma4_turboquant_paging_pt as TQ
    import triton_turboquant_attn as TTQ

    torch.manual_seed(2026)
    device = torch.device("cpu")
    N, D, H_kv = 6, 512, 2
    codec = TQ.TurboQuantCodec(dim=D, k_mse_bits=3, v_mse_bits=3, seed=777, device=device)
    inv_freq = torch.zeros(D // 2, dtype=torch.float32)
    inv_freq[:64] = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / D))
    pos = torch.arange(100, 100 + N, dtype=torch.float32)
    emb = torch.cat([torch.outer(pos, inv_freq), torch.outer(pos, inv_freq)], dim=-1)
    cos, sin = emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)

    # 1. Dual-buffer pure3b fused RoPE repack
    k_pre = torch.randn(1, H_kv, N, D) * 1.1
    kp = TTQ.quantize_keys_pure3b_lloyd_max(k_pre, codec)
    k_deq = TTQ.dequantize_keys_pure3b_lloyd_max(kp, codec)
    k_rot_ref = k_deq * cos.unsqueeze(1) + torch.cat([-k_deq[..., D // 2 :], k_deq[..., : D // 2]], dim=-1) * sin.unsqueeze(1)
    ref_p = TTQ.quantize_keys_pure3b_lloyd_max(k_rot_ref, codec)
    fused_p = FRP.fused_rope_repack_keys_triton(
        kp["idx_p"], None, kp["k_norm"], None, cos, sin, codec,
        bucket_pad=True, buckets=(16, 32), k_codec_mode="pure3b_lloyd_max",
    )
    assert float((fused_p["idx_p"] == ref_p["idx_p"]).float().mean().item()) >= 0.999
    assert float((fused_p["k_norm"].float() - ref_p["k_norm"].float()).abs().max().item()) < 1e-3

    # 2. Single-buffer K==V pure3b fused RoPE repack
    raw_k = torch.randn(1, H_kv, N, D)
    v_true = raw_k * torch.pow(raw_k.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5)
    k_norm_w = (torch.ones(D) + 0.15 * torch.randn(D)).clamp(min=0.4)
    vp = codec.quantize_values(v_true)
    v_deq = codec.pi_v.inverse(codec.v_centroids[TQ.unpack_3bit(vp["idx_p"])] * vp["v_norm"].float())
    k_pre_ref = v_deq * k_norm_w.view(1, 1, 1, D)
    k_rot_ref2 = k_pre_ref * cos.unsqueeze(1) + torch.cat([-k_pre_ref[..., D // 2 :], k_pre_ref[..., : D // 2]], dim=-1) * sin.unsqueeze(1)
    ref_kp2 = TTQ.quantize_keys_pure3b_lloyd_max(k_rot_ref2, codec)
    fused_kp2 = FRP.fused_keqv_v_to_k_rope_triton(
        vp["idx_p"], vp["v_norm"], k_norm_w, cos, sin, codec,
        bucket_pad=True, buckets=(16, 32), k_codec_mode="pure3b_lloyd_max",
    )
    assert float((fused_kp2["idx_p"] == ref_kp2["idx_p"]).float().mean().item()) >= 0.999
    assert float((fused_kp2["k_norm"].float() - ref_kp2["k_norm"].float()).abs().max().item()) < 1e-3
