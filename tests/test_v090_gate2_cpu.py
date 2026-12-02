#!/usr/bin/env python3
"""v0.9.0 Gate 2 CPU Test Suite (0.00 CU, strict sys.meta_path ZERO_TORCH_OK).

Covers:
1. Strict `sys.meta_path` Zero-PyTorch blocker across `kvhawk`, `kvhawk.mla_kv_paging`,
   `kvhawk.mvcc_swarm`, and `benchmarks.v090.eval_gate2_l8_contrastive`.
2. `MLA_3B_FP16KPE` default wire profile (`k_pe_mode="fp16"`, `324 B/layer/tok`, `FCD=0.0002`)
   with `"3bit"` (`220 B/layer/tok`) preserved as opt-in max-compression.
3. `L8Int8CentroidIndex` / `score_l8_maxsim_int8` exact recall (shortlist + full + Bloom)
   and sub-millisecond / `< 2 ms` CPU speed at 4,096 centroids (2,048 blocks, `d=256`, 64 anchors).
4. `MVCCSwarmCoordinator(max_rebase_depth=3)` rebase-depth watermark triggering
   `needs_shadow_refresh=True` at depth 3 and resetting on shadow refresh.
5. `benchmarks/v090/eval_gate2_l8_contrastive.py --dry-run-cpu` mode.
6. JSON-vs-MD report parity (`results/v090_gate2_l8_contrastive_report.json` vs
   `results/V090_GATE2_L8_CONTRASTIVE_REPORT.md`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_FORBIDDEN_PREFIXES = (
    "torch",
    "transformers",
    "triton",
    "modal",
    "bitsandbytes",
    "accelerate",
    "deepspeed",
    "vllm",
)


class _ZeroTorchBlocker:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in _FORBIDDEN_PREFIXES:
            raise ImportError(f"Zero-PyTorch blocker forbids importing {fullname!r}")
        return None


_BLOCKER = _ZeroTorchBlocker()


@pytest.fixture(autouse=True, scope="module")
def _enforce_zero_torch_meta_path():
    sys.meta_path.insert(0, _BLOCKER)
    try:
        for mod in _FORBIDDEN_PREFIXES:
            assert mod not in sys.modules, f"Forbidden module already loaded: {mod}"
        yield
        for mod in _FORBIDDEN_PREFIXES:
            assert mod not in sys.modules, f"Forbidden module leaked during test run: {mod}"
    finally:
        if _BLOCKER in sys.meta_path:
            sys.meta_path.remove(_BLOCKER)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_zero_pytorch_imports_gate2():
    import benchmarks.v090.eval_gate2_l8_contrastive as eval_g2
    import kvhawk
    import kvhawk.mla_kv_paging as mla_mod
    import kvhawk.mvcc_swarm as mvcc_mod

    assert hasattr(mla_mod, "DEFAULT_MLA_WIRE_PROFILE")
    assert hasattr(mvcc_mod, "L8Int8CentroidIndex")
    assert hasattr(mvcc_mod, "score_l8_maxsim_int8")
    assert hasattr(eval_g2, "run_dry_run_cpu")
    for mod in _FORBIDDEN_PREFIXES:
        assert mod not in sys.modules


def test_mla_3b_fp16kpe_default_and_3bit_optin():
    from kvhawk.mla_kv_paging import (
        DEEPSEEK_V2_LITE_FP16KPE_GEOMETRY,
        DEEPSEEK_V2_LITE_GEOMETRY,
        DEFAULT_K_PE_MODE,
        DEFAULT_MLA_WIRE_PROFILE,
        MLA_3B_FP16KPE_FCD_KL,
        MLA_3B_FP16KPE_WIRE_BYTES_PER_LAYER,
        MLA3BitCodec,
        MLAGeometry,
    )

    assert DEFAULT_K_PE_MODE == "fp16"
    assert DEFAULT_MLA_WIRE_PROFILE == "MLA_3B_FP16KPE"
    assert MLA_3B_FP16KPE_WIRE_BYTES_PER_LAYER == 324
    assert MLA_3B_FP16KPE_FCD_KL == pytest.approx(0.0002)

    g_default = MLAGeometry(
        model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
        num_layers=27,
        num_attention_heads=16,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    assert g_default.k_pe_mode == "fp16"
    assert g_default.wire_profile == "MLA_3B_FP16KPE"
    assert g_default.wire_bytes_per_layer == 324
    assert g_default.bytes_per_layer_3bit == 322
    assert g_default == DEEPSEEK_V2_LITE_FP16KPE_GEOMETRY

    fake_cfg = SimpleNamespace(
        _name_or_path="deepseek-ai/DeepSeek-V2-Lite-Chat",
        num_hidden_layers=27,
        num_attention_heads=16,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    assert MLAGeometry.from_hf_config(fake_cfg) == DEEPSEEK_V2_LITE_FP16KPE_GEOMETRY
    assert MLAGeometry.from_hf_config(fake_cfg, k_pe_mode="3bit") == DEEPSEEK_V2_LITE_GEOMETRY

    # Codec default is fp16; 3bit remains opt-in
    c_default = MLA3BitCodec(512, 64, num_layers=2)
    c_3bit = MLA3BitCodec(512, 64, num_layers=2, k_pe_mode="3bit")
    assert c_default.k_pe_mode == "fp16"
    assert c_3bit.k_pe_mode == "3bit"
    assert c_default.fingerprint() != c_3bit.fingerprint()


def test_l8_int8_centroid_index_exact_recall_and_cpu_speed():
    from kvhawk.mvcc_swarm import (
        DEFAULT_INT8_SHORTLIST_K,
        DEFAULT_L8_CONTRASTIVE_DIM,
        L8_BLOOM_BYTES,
        L8_N_ANCHORS,
        L8Int8CentroidIndex,
        build_bloom_filter,
        score_l8_maxsim_int8,
    )

    rng = np.random.default_rng(2026)
    n_blocks = 2048
    d_proj = DEFAULT_L8_CONTRASTIVE_DIM  # 256
    centroids = rng.standard_normal((n_blocks, 2, d_proj)).astype(np.float32)
    block_paths = [f"src/pkg_{i // 64}/file_{i % 64}.py" for i in range(n_blocks)]

    index = L8Int8CentroidIndex(centroids, block_paths=block_paths)
    assert index.n_blocks == 2048
    assert index.n_centroids == 4096
    assert index.dim == 256
    assert index.centroids_i8.dtype == np.int8
    # 4096 * 256 B int8 + 4096 * 4 B fp32 scales = 1,064,960 B (~1.02 MiB)
    assert index.int8_nbytes == 4096 * 256 + 4096 * 4

    # Verify exact Hit@1 recall across 10 distinct planted target blocks
    for tgt in (0, 17, 128, 420, 777, 1023, 1337, 1600, 1999, 2047):
        v = centroids[tgt, tgt % 2].copy()
        v /= np.linalg.norm(v)
        q = np.tile(v[None, :], (L8_N_ANCHORS, 1)) + 0.05 * rng.standard_normal((L8_N_ANCHORS, d_proj)).astype(np.float32)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        top_ids_short, _, _ = score_l8_maxsim_int8(q, index, top_k=8, shortlist_k=DEFAULT_INT8_SHORTLIST_K)
        top_ids_full, _, _ = index.score_maxsim(q, top_k=8, shortlist_k=None)
        assert int(top_ids_short[0]) == tgt
        assert int(top_ids_full[0]) == tgt

    # Bloom pre-filter check
    tgt_b = 777
    v_b = centroids[tgt_b, 0] / np.linalg.norm(centroids[tgt_b, 0])
    q_b = np.tile(v_b[None, :], (L8_N_ANCHORS, 1)).astype(np.float32)
    bloom = build_bloom_filter(["src/pkg_12/"], n_bytes=L8_BLOOM_BYTES)
    top_bloom, _, _ = score_l8_maxsim_int8(q_b, index, top_k=8, use_bloom_filter=True, path_prefix_bloom=bloom)
    assert int(top_bloom[0]) == tgt_b

    # Latency benchmark at 4,096 centroids (unfiltered): warmup + median over 30 runs
    for _ in range(5):
        _ = score_l8_maxsim_int8(q_b, index, top_k=8, shortlist_k=DEFAULT_INT8_SHORTLIST_K)
    lats = [score_l8_maxsim_int8(q_b, index, top_k=8, shortlist_k=DEFAULT_INT8_SHORTLIST_K)[2] for _ in range(30)]
    p50_ms = float(np.median(lats))
    assert p50_ms < 2.0, f"Expected Int8 CPU MaxSim p50 < 2.0 ms (target < 1.0 ms with 1 thread), got {p50_ms:.3f} ms"


def test_mvcc_rebase_depth_watermark_triggers_at_3_and_resets():
    from kvhawk.mvcc_swarm import (
        ASTBlockDeltaOp,
        CapPerm,
        DEFAULT_MAX_REBASE_DEPTH,
        MVCCCommitRequest,
        MVCCStatus,
        MVCCSwarmCoordinator,
        RGABlockNode,
        hash64,
    )

    assert DEFAULT_MAX_REBASE_DEPTH == 3
    coord = MVCCSwarmCoordinator(
        swarm_id="watermark-test",
        master_key=b"watermark-test-32-byte-secret!!!",
    )
    assert coord.max_rebase_depth == 3

    fp = "src/kvhawk/hot.py"
    coord.register_file_blocks(
        fp,
        [
            RGABlockNode(
                block_id=f"b_{i}",
                content_hash64=hash64(f"c{i}"),
                sig_hash64=hash64(f"def f{i}():"),
                pre_rope_page_id=f"p{i}",
            )
            for i in range(6)
        ],
    )

    snap0 = coord.begin_snapshot()
    expected = [
        (MVCCStatus.S1_CLEAN_COMMIT, 0, False),
        (MVCCStatus.S2_STALE_DISJOINT_REBASE, 1, False),
        (MVCCStatus.S2_STALE_DISJOINT_REBASE, 2, False),
        (MVCCStatus.S2_STALE_DISJOINT_REBASE, 3, True),
        (MVCCStatus.S2_STALE_DISJOINT_REBASE, 4, True),
    ]
    for i, (exp_status, exp_depth, exp_refresh) in enumerate(expected):
        cap = coord.issue_cap_token(f"w-{i}", perm_mask=int(CapPerm.ALL), write_prefixes=("src/kvhawk/",))
        op = ASTBlockDeltaOp(
            op_type="REPLACE",
            file_path=fp,
            ast_block_id=f"b_{i}",
            lamport_ts=i + 1,
            agent_id=f"w-{i}",
            content_hash64=hash64(f"new_{i}"),
            sig_hash64=hash64(f"def f{i}():"),
            pre_rope_page_id=f"p{i}_v1",
        )
        res = coord.commit(MVCCCommitRequest(cap_token=cap, snapshot=snap0, ops=[op]))
        assert res.ok is True
        assert res.status == exp_status
        assert res.rebase_depth == exp_depth
        assert res.needs_shadow_refresh is exp_refresh
        assert res.to_dict()["rebase_depth"] == exp_depth
        assert res.to_dict()["needs_shadow_refresh"] is exp_refresh

    assert coord.get_rebase_depth(fp) == 4

    # Shadow refresh commit resets depth to 0
    snap_now = coord.begin_snapshot()
    cap_s = coord.issue_cap_token("shadow", perm_mask=int(CapPerm.ALL), write_prefixes=("src/kvhawk/",))
    op_s = ASTBlockDeltaOp(
        op_type="REPLACE",
        file_path=fp,
        ast_block_id="b_5",
        lamport_ts=99,
        agent_id="shadow",
        content_hash64=hash64("refreshed"),
        sig_hash64=hash64("def f5():"),
        pre_rope_page_id="p5_refreshed",
    )
    res_s = coord.commit(MVCCCommitRequest(cap_token=cap_s, snapshot=snap_now, ops=[op_s], is_shadow_refresh=True))
    assert res_s.ok is True
    assert res_s.rebase_depth == 0
    assert res_s.needs_shadow_refresh is False
    assert coord.get_rebase_depth(fp) == 0


def test_dry_run_cpu_mode_gate2():
    from benchmarks.v090.eval_gate2_l8_contrastive import run_dry_run_cpu

    res = run_dry_run_cpu(REPO_ROOT)
    assert res["mode"] == "dry_run_cpu"
    assert res["mla_default"]["verified"] is True
    assert res["mla_default"]["default_wire_profile"] == "MLA_3B_FP16KPE"
    assert res["mla_default"]["default_wire_bytes_per_layer"] == 324
    assert res["rebase_watermark"]["verified"] is True
    assert res["rebase_watermark"]["needs_shadow_refresh_at_watermark"] is True
    assert res["synthetic_target_hit1"] is True
    assert res["int8_cpu_maxsim"]["n_scale_centroids"] == 4096


def test_v090_gate2_report_json_vs_md_parity():
    from benchmarks.v090.eval_gate2_l8_contrastive import render_markdown_report

    json_path = REPO_ROOT / "results" / "v090_gate2_l8_contrastive_report.json"
    md_path = REPO_ROOT / "results" / "V090_GATE2_L8_CONTRASTIVE_REPORT.md"
    if not json_path.is_file() or not md_path.is_file():
        pytest.skip("Live L4 Gate 2 report artifacts not yet generated")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")
    assert md == render_markdown_report(data)
    assert data["schema"] == "kvhawk.v090_gate2_l8_contrastive_report/v1"
    assert f"{data['l8_contrastive']['after_heldout_recall_at_8'] * 100:.2f}%" in md
    assert f"{data['int8_cpu_maxsim']['int8_cpu_maxsim_p50_ms']:.4f} ms" in md
    assert f"{data['gpu_maxsim']['gpu_maxsim_p50_ms']:.4f} ms" in md
    assert "MLA_3B_FP16KPE" in md
    assert "324 B/layer/tok" in md
    assert "max_rebase_depth=3" in md
