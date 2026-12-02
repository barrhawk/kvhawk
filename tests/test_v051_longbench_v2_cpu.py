"""Zero-PyTorch-safe CPU verification tests for v0.5.1 LongBench-v2 4-Arm Shootout."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_V051 = REPO_ROOT / "benchmarks" / "v051"
RESULTS_DIR = REPO_ROOT / "results"

if str(BENCH_V051) not in sys.path:
    sys.path.insert(0, str(BENCH_V051))

import run_longbench_v2_shootout as SH


def test_frozen_manifest_sha256_and_stratification() -> None:
    man_path = BENCH_V051 / "longbench_v2_100_manifest.json"
    sha_path = BENCH_V051 / "longbench_v2_100_manifest.json.sha256"
    assert man_path.is_file()
    assert sha_path.is_file()

    raw = man_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    recorded_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == recorded_sha
    assert actual_sha == "10930b0463ceb212bfbe8b0c1ff3d7ec7d89bbe97a6ffdb2970e7a1d4de44e12"

    man = json.loads(raw.decode("utf-8"))
    assert man["dataset_hf_id"] == "THUDM/LongBench-v2"
    assert man["dataset_hf_revision"] == "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
    assert man["dataset_sha256"] == "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"

    items = man["items"]
    assert len(items) == 100
    assert len({it["_id"] for it in items}) == 100
    assert sum(1 for it in items if it["domain"] == "Code Repository Understanding") == 50
    assert sum(1 for it in items if it["domain"] == "Multi-Document QA") == 50


def test_verbatim_extract_answer_and_compensated_false() -> None:
    cases = [
        ("The correct answer is (A).", "A"),
        ("The correct answer is **(B)**", "B"),
        ("After analysis, The correct answer is C.", "C"),
        ("***The correct answer is (D)***", "D"),
        ("The correct answer is (E)", None),
        ("Answer: A", None),
        ("", None),
        ("   ", None),
        ("The correct answer is (A) and not (B)", "A"),
    ]
    for resp, expected in cases:
        assert SH.extract_answer(resp) == expected

    assert SH.score_prediction(None, "A", compensated=False) == (False, 0.0)
    assert SH.score_prediction("B", "A", compensated=False) == (False, 0.0)
    assert SH.score_prediction("A", "A", compensated=False) == (True, 1.0)
    with pytest.raises(AssertionError):
        SH.score_prediction(None, "A", compensated=True)


def test_middle_out_truncation_128k() -> None:
    ids = list(range(200_000))
    trunc, flag = SH.middle_out_truncate_ids(ids, max_len=128_000)
    assert flag is True
    assert len(trunc) == 128_000
    assert trunc[:64_000] == ids[:64_000]
    assert trunc[64_000:] == ids[-64_000:]

    exact = list(range(128_000))
    same, flag2 = SH.middle_out_truncate_ids(exact, max_len=128_000)
    assert flag2 is False
    assert same == exact


def test_exact_mcnemar_and_bootstrap_ci() -> None:
    # b=10, c=0 -> exact two-sided binomial p = 2 * (1 / 2^10) = 0.001953125
    res = SH.exact_mcnemar_pvalue([True] * 10 + [False] * 5, [False] * 15)
    assert res["n_paired"] == 15
    assert res["a_only_correct"] == 10
    assert res["b_only_correct"] == 0
    assert abs(res["p_value_two_sided"] - 0.001953) < 1e-5

    # b=1, c=13 -> exact two-sided p = 2 * (C(14,0)+C(14,1)) / 2^14 = 30 / 16384 = 0.0018310547
    a = [True] * 16 + [False] * 34
    b = [True] * 15 + [False] * 1 + [True] * 13 + [False] * 21
    res2 = SH.exact_mcnemar_pvalue(a, b)
    assert res2["a_only_correct"] == 1
    assert res2["b_only_correct"] == 13
    assert res2["delta_pct_pts"] == -24.0
    assert abs(res2["p_value_two_sided"] - 0.001831) < 1e-6

    # Tied discordant == 0 -> p == 1.0
    assert SH.exact_mcnemar_pvalue([True, False], [True, False])["p_value_two_sided"] == 1.0

    # Deterministic bootstrap 95% CI
    ci1 = SH.bootstrap_ci_mean([1.0] * 50 + [0.0] * 50, n_boot=1000, seed=42)
    ci2 = SH.bootstrap_ci_mean([1.0] * 50 + [0.0] * 50, n_boot=1000, seed=42)
    assert ci1 == ci2
    assert 35.0 <= ci1[0] <= 50.0 <= ci1[1] <= 65.0

    # Type-7 linear interpolation percentile matches statistics.median on even & odd lengths
    import statistics
    for arr in ([1.0], [10.0, 20.0], [10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 100.0]):
        assert SH.percentile(arr, 0.50) == round(statistics.median(arr), 2)
    assert SH.percentile([0.0, 10.0, 20.0, 30.0, 40.0], 0.25) == 10.0
    assert SH.percentile([0.0, 10.0, 20.0, 30.0, 40.0], 0.75) == 30.0
    assert SH.percentile([10.0, 20.0, 30.0, 40.0], 0.95) == 38.5
    assert SH.percentile([], 0.50) == 0.0


def test_report_json_schema_and_arithmetic_parity() -> None:
    rep_path = RESULTS_DIR / "longbench_v2_report.json"
    md_path = RESULTS_DIR / "LONGBENCH_V2_REPORT.md"
    assert rep_path.is_file()
    assert md_path.is_file()

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["schema"] == "kvhawk_longbench_v2_report_v1"
    assert rep["dataset"]["manifest_sha256"] == "10930b0463ceb212bfbe8b0c1ff3d7ec7d89bbe97a6ffdb2970e7a1d4de44e12"

    # Compute ledger integrity (strictly Colab-only, <= 15 CU Phase 1, <= 25 CU Phase 2 resume)
    cu = rep["compute_ledger"]
    assert cu["modal_used"] is False
    assert cu["phase1_budget_cap_cu"] == 15.0
    assert cu["phase1_cu_spent"] <= 15.0
    assert cu["phase2_resume_budget_cap_cu"] == 25.0
    assert cu["phase2_resume_cu_spent"] <= 25.0
    assert cu["budget_cap_cu"] == 40.0
    assert cu["total_cu_spent"] <= 40.0
    assert abs((cu["phase1_cu_spent"] + cu["phase2_resume_cu_spent"]) - cu["total_cu_spent"]) < 1e-6
    assert abs(sum(s["cu"] for s in cu["sessions"]) - cu["total_cu_spent"]) < 1e-6
    assert cu["lbv2_active_sessions_after_shutdown"] == 0

    # Weight freeze & 30/30 attention integrity + Arm 3 fixes verified
    mi = rep["model_and_integrity"]
    assert mi["weight_sha_before"] == mi["weight_sha_after"]
    assert mi["weight_sha_match"] is True
    assert mi["weight_updates"] == 0
    assert mi["attention_30_of_30_verified"] is True
    assert mi["attention_layers_count"] == 30
    assert mi["eager_or_math_layers"] == 0
    assert mi["arm3_keqv_parity_gate"]["selected_k_eq_v_single_buffer"] is True
    assert mi["arm3_keqv_parity_gate"]["global_bytes_per_token"] == 1940
    assert mi["arm3_bos_sink_fix_applied"] is True
    assert mi["arm3_fair_8k_backfill_applied"] is True
    assert mi["decode_config"]["compensated"] is False

    # Full 420/420 completeness across all 4 arms (100 each) + 20 paired arm3_bf16
    ec = rep["evaluation_completeness"]
    assert ec["completed"] is True
    assert ec["all_4_arms_100_of_100"] is True
    assert ec["total_official_evaluations"] == 420
    for arm_k in ("arm0", "arm1", "arm2", "arm3"):
        assert ec["completed_counts"][arm_k] == 100
    assert ec["completed_counts"]["arm3_bf16"] == 20

    # Upstream result.py cross-check exact arithmetic parity with per_arm metrics
    chk = rep["upstream_result_py_crosscheck"]
    assert chk["exact_parity_verified"] is True
    assert chk["compensated"] is False
    per_arm = rep["results"]["per_arm"]
    for arm, up_m in chk["per_arm"].items():
        m = per_arm[arm]
        assert m["compensated"] is False
        for key in ("count", "overall_acc", "easy_acc", "hard_acc", "short_acc", "medium_acc", "long_acc"):
            assert up_m[key] == m[key], f"Mismatch for {arm}.{key}: {up_m[key]} != {m[key]}"

    # Ablations + honest miss disclosure present
    assert rep["bos_sink_and_8k_backfill_ablation"]["before_sinkless_5k"]["n"] == 50
    assert rep["bos_sink_and_8k_backfill_ablation"]["after_bos_sink_8k_backfill"]["n"] == 50
    assert rep["sliding_bridge_20_ablation"]["arm3_3bit_keqv_1024bridge"]["n"] == 20
    assert len(rep["honest_misses_and_root_causes"]) >= 3
    assert rep["results"]["paired_comparisons"]["arm3_vs_arm2"]["delta_pct_pts"] == -26.0
    assert rep["results"]["paired_comparisons"]["arm3_vs_arm1"]["delta_pct_pts"] == -14.0
    assert rep["results"]["paired_comparisons"]["arm2_vs_arm1"]["delta_pct_pts"] == 12.0
    assert rep["results"]["paired_comparisons"]["arm3_vs_arm3_bf16"]["delta_pct_pts"] == -10.0

    # Strict 640-cap diagnostic consistency (total reaching 640 >= parse failures at 640)
    diag = rep["secondary_parsed_only_and_640_cap_diagnostic"]
    for arm_k in ("arm0", "arm1", "arm2", "arm3", "arm3_bf16"):
        assert diag[arm_k]["hit_640_cap"] >= diag[arm_k]["parse_failures_at_640_cap"]
    assert diag["arm3"]["hit_640_cap"] == 42
    assert diag["arm3"]["parse_failures_at_640_cap"] == 41

    # Strict Markdown-vs-JSON table parity guard (catches hardcoded wrong numbers in LONGBENCH_V2_REPORT.md!)
    md_text = md_path.read_text(encoding="utf-8")
    cb = rep["arm3_component_breakdown"]
    for row_label, field in (
        ("Live Hop-2 Store Lookup (`hop2_lookup_ms`)", "hop2_lookup_ms"),
        ("Fair 8K Backfill Lookup (`backfill_lookup_ms`)", "backfill_lookup_ms"),
        ("Fused RoPE Page-In (`paging_ms`)", "paging_ms"),
        ("Steady-State `.kvimage` TTFT (`ttft_ms`)", "ttft_ms"),
        ("On-the-Fly Cold Block Extract (`cold_extract_ms`)", "cold_extract_ms"),
        ("Hop 1 -> Hop 2 Planner (`planner_ms`)", "planner_ms"),
        ("Full End-to-End Total Latency (`total_latency_ms`)", "total_latency_ms"),
    ):
        row_lines = [ln for ln in md_text.splitlines() if row_label in ln]
        assert len(row_lines) == 1, f"Missing or duplicate MD row for {row_label}"
        row = row_lines[0]
        for stat_k in ("min", "p50", "p95", "max"):
            val = float(cb[field][stat_k])
            assert (f"{val:.2f} ms" in row) or (f"{val:,.2f} ms" in row), (
                f"MD/JSON mismatch in {field}.{stat_k}: expected {val:.2f} ms in row {row!r}"
            )
    bf16_sp = rep["results"]["ttft_speedup_arm1_over_arm3"]["arm3_bf16_paired_20"]
    assert f"{bf16_sp['speedup_arm1_over_arm3_bf16']:.2f}×" in md_text
    assert "(cd benchmarks/v051 && sha256sum -c longbench_v2_100_manifest.json.sha256)" in md_text


def test_v051_path_and_ip_hygiene() -> None:
    targets = [
        BENCH_V051 / "build_longbench_v2_prestage.py",
        BENCH_V051 / "run_longbench_v2_shootout.py",
        BENCH_V051 / "longbench_v2_100_manifest.json",
        BENCH_V051 / "longbench_v2_100_manifest.json.sha256",
        RESULTS_DIR / "longbench_v2_report.json",
        RESULTS_DIR / "LONGBENCH_V2_REPORT.md",
        Path(__file__).resolve(),
    ]
    forbidden_home = "/home/" + "osprey"
    priv_ip_re = re.compile(r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        assert forbidden_home not in txt, f"Hardcoded user path found in {p}"
        assert not priv_ip_re.search(txt), f"Private IP found in {p}"


def test_zero_pytorch_import_contract() -> None:
    import subprocess

    code = (
        f"import sys; sys.path.insert(0, {str(BENCH_V051)!r}); "
        "import run_longbench_v2_shootout; import build_longbench_v2_prestage; "
        "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Zero-PyTorch import check failed: {res.stderr}"


def test_triton_flash_bf16_and_decode_ptr_parity_optional() -> None:
    # Must set TRITON_INTERPRET=1 BEFORE importing triton so tl.zeros binds to interpreter!
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    import torch.nn.functional as F
    flash_fn = SH._build_triton_bf16_flash_kernels()
    torch.manual_seed(42)

    # Sliding hd=256 prefill + decode_ptr
    q256 = torch.randn((1, 4, 24, 256), dtype=torch.float32) * 0.2
    k256 = torch.randn((1, 2, 24, 256), dtype=torch.float32) * 0.2
    v256 = torch.randn((1, 2, 24, 256), dtype=torch.float32) * 0.2
    scale256 = 1.0 / math.sqrt(256.0)
    out256 = flash_fn(q256, k256, v256, scale=scale256, q_start_pos=0, k_start_pos=0, sliding_window=16)
    qp = torch.arange(24)[:, None]
    kp = torch.arange(24)[None, :]
    ref256 = F.scaled_dot_product_attention(
        q256, k256.repeat_interleave(2, dim=1), v256.repeat_interleave(2, dim=1),
        attn_mask=(kp <= qp) & (kp > qp - 16), scale=scale256,
    )
    assert float((out256 - ref256).abs().max().item()) < 1e-4

    out256_ptr = flash_fn.decode_ptr(
        q256[:, :, -1:, :], k256, v256,
        torch.tensor([8], dtype=torch.int32), torch.tensor([24], dtype=torch.int32),
        scale=scale256, num_splits=1,
    )
    assert float((out256_ptr - ref256[:, :, -1:, :]).abs().max().item()) < 1e-4

    # Global hd=512 non-contiguous pre-allocated KV slice prefill + decode + decode_ptr (with empty splits!)
    q512 = torch.randn((1, 4, 20, 512), dtype=torch.float32) * 0.2
    k512_cap = torch.randn((1, 2, 64, 512), dtype=torch.float32) * 0.2
    v512_cap = torch.randn((1, 2, 64, 512), dtype=torch.float32) * 0.2
    k512 = k512_cap[:, :, :20, :]
    v512 = v512_cap[:, :, :20, :]
    scale512 = 1.0 / math.sqrt(512.0)
    out512 = flash_fn(q512, k512, v512, scale=scale512, q_start_pos=0, k_start_pos=0, sliding_window=0)
    ref512 = F.scaled_dot_product_attention(
        q512, k512.repeat_interleave(2, dim=1), v512.repeat_interleave(2, dim=1), is_causal=True, scale=scale512
    )
    assert float((out512 - ref512).abs().max().item()) < 1e-4

    out512_ptr = flash_fn.decode_ptr(
        q512[:, :, -1:, :], k512_cap, v512_cap,
        torch.tensor([0], dtype=torch.int32), torch.tensor([20], dtype=torch.int32),
        scale=scale512, num_splits=32,
    )
    assert float((out512_ptr - ref512[:, :, -1:, :]).abs().max().item()) < 1e-4


def test_arm3_extract_blocks_prepends_bos_and_slices_1_to_L_plus_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard for the fatal sinkless-block bug: pos 0 MUST be <bos> and MUST be sliced off (1:L+1)."""
    torch = pytest.importorskip("torch")
    import types

    BOS_ID = 2
    PAD_ID = 0
    captured_calls: list[tuple[list[list[int]], list[list[int]]]] = []
    quant_v_seen: list[list[float]] = []
    quant_k_seen: list[list[float]] = []

    class FakeTokenizer:
        bos_token_id = BOS_ID
        pad_token_id = PAD_ID

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [10 + i for i in range(len(text.split()))]

    class FakeCodec:
        def quantize_values(self, v: torch.Tensor) -> dict[str, torch.Tensor]:
            # Marker channel 0 encodes the token id from fake extractor
            quant_v_seen.append(v[0, 0, :, 0].tolist())
            return {"idx_p": v[..., :2].to(torch.uint8), "v_norm": v[..., :1].to(torch.float16)}

        def quantize_keys(self, k: torch.Tensor) -> dict[str, torch.Tensor]:
            quant_k_seen.append(k[0, 0, :, 0].tolist())
            return {
                "idx_p": k[..., :2].to(torch.uint8),
                "qjl_p": k[..., :1].to(torch.uint8),
                "k_norm": k[..., :1].to(torch.float16),
                "r_norm": k[..., :1].to(torch.float16),
            }

    def fake_extract(model, ids_t, attention_mask=None, global_lis=None, k_eq_v_mode=False):
        captured_calls.append((ids_t.tolist(), attention_mask.tolist()))
        B, S = ids_t.shape
        # Put token id directly into channel 0 so we can prove pos 0 (<bos>=2) is NEVER quantized!
        vals = ids_t.to(torch.float32)[:, None, :, None].expand(B, 2, S, 8).clone()
        keys = vals * 10.0
        return {li: ((None if k_eq_v_mode else keys), vals) for li in global_lis}

    fake_pkg = types.ModuleType("kvhawk")
    fake_eng_mod = types.ModuleType("kvhawk.gemma4_26b_engine")
    fake_eng_mod.extract_pre_rope_global_kv_batched = fake_extract  # type: ignore[attr-defined]
    fake_pkg.gemma4_26b_engine = fake_eng_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kvhawk", fake_pkg)
    monkeypatch.setitem(sys.modules, "kvhawk.gemma4_26b_engine", fake_eng_mod)

    for k_eq_v in (True, False):
        captured_calls.clear()
        quant_v_seen.clear()
        quant_k_seen.clear()

        eng = object.__new__(SH.Arm3KVHawkEngine)
        eng.model = None
        eng.tokenizer = FakeTokenizer()
        eng.bos_id = BOS_ID
        eng.device = torch.device("cpu")
        eng.global_lis = [5]
        eng.k_eq_v_mode = k_eq_v
        eng.cache = types.SimpleNamespace(codecs={5: FakeCodec()})

        blocks = [
            {"bid": 7, "text": "alpha beta gamma"},
            {"bid": 11, "text": "one two three four five"},
        ]
        packed, kept, used = eng._extract_blocks_per_bid(blocks, max_total_tokens=100, batch_size=8)
        assert used == 8
        assert [b["bid"] for b in kept] == [7, 11]
        assert len(captured_calls) == 1
        ids_mat, am_mat = captured_calls[0]
        # Row 0: [<bos>, 10, 11, 12, pad, pad], mask=[1, 1, 1, 1, 0, 0]
        assert ids_mat[0] == [BOS_ID, 10, 11, 12, PAD_ID, PAD_ID]
        assert am_mat[0] == [1, 1, 1, 1, 0, 0]
        # Row 1: [<bos>, 10, 11, 12, 13, 14], mask=[1, 1, 1, 1, 1, 1]
        assert ids_mat[1] == [BOS_ID, 10, 11, 12, 13, 14]
        assert am_mat[1] == [1, 1, 1, 1, 1, 1]

        # Pos 0 (<bos> = 2.0) MUST be sliced off -> only [10..12] and [10..14] quantized!
        assert quant_v_seen == [[10.0, 11.0, 12.0], [10.0, 11.0, 12.0, 13.0, 14.0]]
        assert int(packed[7][5]["v_idx"].shape[2]) == 3
        assert int(packed[11][5]["v_idx"].shape[2]) == 5
        if not k_eq_v:
            assert quant_k_seen == [[100.0, 110.0, 120.0], [100.0, 110.0, 120.0, 130.0, 140.0]]
            assert int(packed[7][5]["k_idx"].shape[2]) == 3
            assert int(packed[11][5]["k_idx"].shape[2]) == 5


def test_arm3_extract_blocks_dedup_budget_and_truncation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard duplicate bid deduplication, max_total_tokens<=0, and _effective_text truncation parity."""
    torch = pytest.importorskip("torch")
    import types

    class FakeTokenizer:
        bos_token_id = 2
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [100 + i for i in range(len(text.split()))]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in ids)

    class FakeCodec:
        def quantize_values(self, v: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"idx_p": v[..., :2].to(torch.uint8), "v_norm": v[..., :1].to(torch.float16)}

    def fake_extract(model, ids_t, attention_mask=None, global_lis=None, k_eq_v_mode=False):
        B, S = ids_t.shape
        vals = torch.ones((B, 2, S, 8), dtype=torch.float32)
        return {li: (None, vals) for li in global_lis}

    fake_pkg = types.ModuleType("kvhawk")
    fake_eng_mod = types.ModuleType("kvhawk.gemma4_26b_engine")
    fake_eng_mod.extract_pre_rope_global_kv_batched = fake_extract  # type: ignore[attr-defined]
    fake_pkg.gemma4_26b_engine = fake_eng_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kvhawk", fake_pkg)
    monkeypatch.setitem(sys.modules, "kvhawk.gemma4_26b_engine", fake_eng_mod)

    eng = object.__new__(SH.Arm3KVHawkEngine)
    eng.model = None
    eng.tokenizer = FakeTokenizer()
    eng.bos_id = 2
    eng.device = torch.device("cpu")
    eng.global_lis = [5]
    eng.k_eq_v_mode = True
    eng.cache = types.SimpleNamespace(codecs={5: FakeCodec()})

    # 1. Duplicate bids deduplicated & final block truncated to remaining budget with _effective_text set
    blocks = [
        {"bid": 3, "text": "a b c"},
        {"bid": 3, "text": "duplicate should be skipped"},
        {"bid": 4, "text": "d e f g h"},
    ]
    packed, kept, used = eng._extract_blocks_per_bid(blocks, max_total_tokens=5, batch_size=8)
    assert used == 5
    assert [b["bid"] for b in kept] == [3, 4]
    assert int(packed[3][5]["v_idx"].shape[2]) == 3
    assert int(packed[4][5]["v_idx"].shape[2]) == 2
    assert "_effective_text" not in kept[0]
    assert kept[1]["_effective_text"] == "w100 w101"

    # 2. Zero budget returns cleanly without exceeding budget
    p0, k0, u0 = eng._extract_blocks_per_bid(blocks, max_total_tokens=0)
    assert (p0, k0, u0) == ({}, [], 0)


def test_arm3_run_item_2hop_fair_8k_backfill_and_sparse_hop2_topup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Arm 3 tops up to 8K both on SUFFICIENT and on sparse Hop-2 without double-paging."""
    torch = pytest.importorskip("torch")
    import types

    class FakeTokenizer:
        bos_token_id = 2
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (i % 50) for i in range(max(1, len(text.split())))]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            if ids == [9001]:
                return "SUFFICIENT"
            if ids == [9002]:
                return "[HOP_QUERY: missing_symbol]"
            return "The correct answer is (B)"

    class FakeCodec:
        def quantize_values(self, v: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"idx_p": v[..., :2].to(torch.uint8), "v_norm": v[..., :1].to(torch.float16)}

    class FakeCache:
        def __init__(self):
            self.codecs = {5: FakeCodec()}
            self.restored = False

        def snapshot_state(self):
            return {"snap": True}

        def restore_state(self, snap):
            self.restored = True

    page_calls: list[int] = []

    def fake_page(model, hdr_kv, layer_gpu, tot_toks, global_lis, codecs, cache=None, **kw):
        page_calls.append(int(tot_toks))

    plan_token_holder = {"tok": 9001}

    def fake_gen_triton(model, cache, plan_ids, **kw):
        return {"generated_ids": [plan_token_holder["tok"]]}

    def fake_extract(model, ids_t, attention_mask=None, global_lis=None, k_eq_v_mode=False):
        B, S = ids_t.shape
        vals = torch.ones((B, 2, S, 8), dtype=torch.float32)
        return {li: (None, vals) for li in global_lis}

    def fake_query(store, query, exclude_bids=None, budget_tokens=0):
        ex = set(exclude_bids or set())
        if "missing_symbol" in query:
            # Sparse Hop-2 hit: only 150 tokens
            cands = [{"bid": 20, "text": " ".join(["h2"] * 150)}]
        else:
            # Backfill candidates
            cands = [
                {"bid": 30, "text": " ".join(["bf1"] * 400)},
                {"bid": 31, "text": " ".join(["bf2"] * 400)},
            ]
        return [b for b in cands if b["bid"] not in ex], 0.42

    fake_pkg = types.ModuleType("kvhawk")
    fake_frp = types.ModuleType("kvhawk.fused_rope_paging")
    fake_frp.page_packed_blocks_into_triton_cache_fused = fake_page  # type: ignore[attr-defined]
    fake_ttq = types.ModuleType("kvhawk.triton_turboquant_attn")
    fake_ttq.generate_from_cache_triton = fake_gen_triton  # type: ignore[attr-defined]
    fake_eng = types.ModuleType("kvhawk.gemma4_26b_engine")
    fake_eng.extract_pre_rope_global_kv_batched = fake_extract  # type: ignore[attr-defined]
    fake_pkg.fused_rope_paging = fake_frp  # type: ignore[attr-defined]
    fake_pkg.triton_turboquant_attn = fake_ttq  # type: ignore[attr-defined]
    fake_pkg.gemma4_26b_engine = fake_eng  # type: ignore[attr-defined]
    fake_prestage = types.ModuleType("build_longbench_v2_prestage")
    fake_prestage.query_arm3_store_fast = fake_query  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "kvhawk", fake_pkg)
    monkeypatch.setitem(sys.modules, "kvhawk.fused_rope_paging", fake_frp)
    monkeypatch.setitem(sys.modules, "kvhawk.triton_turboquant_attn", fake_ttq)
    monkeypatch.setitem(sys.modules, "kvhawk.gemma4_26b_engine", fake_eng)
    monkeypatch.setitem(sys.modules, "build_longbench_v2_prestage", fake_prestage)

    eng = object.__new__(SH.Arm3KVHawkEngine)
    eng.model = None
    eng.tokenizer = FakeTokenizer()
    eng.bos_id = 2
    eng.device = torch.device("cpu")
    eng.global_lis = [5]
    eng.k_eq_v_mode = True
    eng.buckets = (4096, 8192)
    eng.tail_bridge_tokens = 0
    eng.hdr_kv = {}
    eng.cache = FakeCache()
    eng.parity_gate = {"global_bytes_per_token": 1940}
    eng._chat_prefix = "<bos><|turn>user\n"
    eng._chat_suffix = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    tmpl = "Read:\n$DOC$\nQ: $Q$\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$"
    eng._tmpl_pre, eng._tmpl_post = tmpl.split("$DOC$", 1)
    eng.prefix_text = eng._chat_prefix + eng._tmpl_pre
    eng._load_store = lambda fn: {"blocks": []}
    eng._generate_from_cache_fast = lambda q_ids, **kw: {
        "generated_ids": [1, 2, 3],
        "query_prefill_s": 0.05,
        "first_tok_upper_ms": 10.0,
    }

    item = {
        "_id": "test_1",
        "question": "Which?",
        "choice_A": "A1",
        "choice_B": "B1",
        "choice_C": "C1",
        "choice_D": "D1",
    }
    hop1_rec = {
        "store_filename": "fake.json.gz",
        "hop1_blocks": [{"bid": i, "text": " ".join(["h1"] * 400)} for i in range(12)],  # 4800 tok
    }

    # Case 1: Planner replies SUFFICIENT -> fair 8K backfill adds 800 tok, single post-plan page-in
    page_calls.clear()
    plan_token_holder["tok"] = 9001
    out1 = eng.run_item_2hop(item, hop1_rec, tmpl)
    assert out1["hop2_triggered"] is False
    assert out1["hop2_backfilled"] is True
    assert out1["backfill_tokens"] == 800
    assert out1["active_kv_tokens"] == 5600
    assert page_calls == [4800, 5600]

    # Case 2: Planner triggers sparse Hop-2 (150 tok) -> backfill ALSO tops up remaining budget, STILL only 1 post-plan page-in!
    page_calls.clear()
    plan_token_holder["tok"] = 9002
    out2 = eng.run_item_2hop(item, hop1_rec, tmpl)
    assert out2["hop2_triggered"] is True
    assert out2["hop2_backfilled"] is True
    assert out2["backfill_tokens"] == 800
    assert out2["active_kv_tokens"] == 5750
    assert 20 in out2["final_bids"] and 30 in out2["final_bids"] and 31 in out2["final_bids"]
    assert page_calls == [4800, 5750]


def test_compute_full_shootout_report_all_pairs_and_backfill_metrics() -> None:
    """Verify compute_arm_metrics logs backfill stats and compute_full_shootout_report covers all arm pairs."""
    def _mk(arm: str, judges: list[bool]) -> list[dict]:
        recs = []
        for idx, j in enumerate(judges):
            recs.append(
                {
                    "_id": f"id_{idx}",
                    "domain": "Code Repository Understanding" if idx % 2 == 0 else "Multi-Document QA",
                    "length": ["short", "medium", "long"][idx % 3],
                    "difficulty": "easy" if idx % 2 == 0 else "hard",
                    "pred": "A" if j else "B",
                    "judge": j,
                    "ttft_ms": 100.0 + idx,
                    "total_latency_ms": 500.0 + idx,
                    "peak_vram_gib": 48.0,
                    "hop2_triggered": (arm == "arm3" and idx == 0),
                    "hop2_lookup_ms": 0.5 if (arm == "arm3" and idx == 0) else 0.0,
                    "hop2_backfilled": (arm == "arm3" and idx > 0),
                    "backfill_lookup_ms": 0.8 + idx * 0.1 if (arm == "arm3" and idx > 0) else 0.0,
                }
            )
        return recs

    arm_records = {
        "arm0": _mk("arm0", [True, False, False, False]),
        "arm1": _mk("arm1", [True, True, False, False]),
        "arm2": _mk("arm2", [True, True, True, False]),
        "arm3": _mk("arm3", [True, False, True, True]),
        "arm3_bf16": _mk("arm3_bf16", [True, True, True, True]),
    }
    rep = SH.compute_full_shootout_report(arm_records, n_boot=200)
    assert rep["per_arm"]["arm3"]["hop2_triggered_count"] == 1
    assert rep["per_arm"]["arm3"]["hop2_backfilled_count"] == 3
    assert rep["per_arm"]["arm3"]["backfill_lookup_ms_p50"] == 1.0
    for pair in (
        "arm3_vs_arm1",
        "arm3_vs_arm2",
        "arm3_vs_arm0",
        "arm3_vs_arm3_bf16",
        "arm2_vs_arm1",
        "arm2_vs_arm0",
        "arm1_vs_arm0",
    ):
        assert pair in rep["paired_comparisons"], f"Missing paired comparison: {pair}"
