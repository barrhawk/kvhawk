"""Zero-PyTorch CPU tests for KVHawk v0.9.0 Play 2 — Cross-Model KV Teleportation."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kvhawk.cross_model_teleport import (
    CROSS_MODEL_TELEPORT_SCHEMA,
    CrossModelTeleportAdapter,
    CrossModelTeleportSpec,
    MLPValueAdapter,
    MLPValueAdapterLayer,
    MultiLayerKeyProjector,
    TeleportRiskPolicy,
    compute_linear_cka_numpy,
    compute_mean_cosine_numpy,
    compute_r2_numpy,
    fit_ridge_cv_numpy,
    parse_xtp1_tlv,
    plan_selective_recompute,
    quantize_3bit_groupwise_numpy,
    roundtrip_3bit_groupwise_numpy,
    select_top_k_source_layers,
    serialize_xtp1_tlv,
)


def test_zero_torch_import_purity() -> None:
    """Importing kvhawk and kvhawk.cross_model_teleport MUST NOT import torch."""
    code = (
        "import sys; import kvhawk; import kvhawk.cross_model_teleport as cmt; "
        "assert 'torch' not in sys.modules, 'torch was imported!'; "
        "assert cmt.CROSS_MODEL_TELEPORT_SCHEMA == 'kvhawk.cross_model_teleport/v1'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(SRC_DIR), "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


def test_cka_and_multilayer_source_selector() -> None:
    rng = np.random.default_rng(123)
    n, d_src, d_dst = 256, 32, 64
    src_layers = [rng.normal(size=(n, d_src)) for _ in range(8)]
    # Plant target layer 0 as linear combo of src layers 2 and 5, target layer 1 from src 1 and 7
    w_a = rng.normal(size=(d_src, d_dst))
    w_b = rng.normal(size=(d_src, d_dst))
    dst0 = src_layers[2] @ w_a + 0.8 * (src_layers[5] @ w_b) + 0.05 * rng.normal(size=(n, d_dst))
    dst1 = src_layers[1] @ w_a + 0.9 * (src_layers[7] @ w_b) + 0.05 * rng.normal(size=(n, d_dst))

    assert compute_linear_cka_numpy(src_layers[0], src_layers[0]) == pytest.approx(1.0, abs=1e-6)
    assert compute_linear_cka_numpy(src_layers[0], src_layers[1]) < 0.25

    for metric in ("cka", "ridge_r2"):
        sel, scores = select_top_k_source_layers(src_layers, [dst0, dst1], top_k=2, metric=metric)
        assert sel.shape == (2, 2)
        assert scores.shape == (2, 8)
        assert set(sel[0].tolist()) == {2, 5}
        assert set(sel[1].tolist()) == {1, 7}


def test_multilayer_key_projector_and_mlp_value_adapter_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_tr, n_va = 300, 80
    d_src, d_dst = 16, 32
    src_k = [rng.normal(size=(n_tr + n_va, d_src)).astype(np.float32) for _ in range(4)]
    true_w = rng.normal(scale=0.3, size=(2 * d_src, d_dst)).astype(np.float32)
    true_b = rng.normal(size=(d_dst,)).astype(np.float32)
    x_cat = np.concatenate([src_k[1], src_k[3]], axis=-1)
    y_dst = x_cat @ true_w + true_b[None, :]

    w, b, lam, val_cos, val_r2 = fit_ridge_cv_numpy(
        x_cat[:n_tr], y_dst[:n_tr], x_cat[n_tr:], y_dst[n_tr:]
    )
    assert val_cos > 0.999
    assert val_r2 > 0.999
    assert lam > 0.0

    kp = MultiLayerKeyProjector(
        src_layer_indices=np.array([[1, 3]], dtype=np.int64),
        weights=[w],
        biases=[b],
        best_lambdas=[lam],
        val_cosines=[val_cos],
        val_r2s=[val_r2],
    )
    pred_k = kp.project_layer_numpy(0, [a[n_tr:] for a in src_k])
    assert compute_mean_cosine_numpy(pred_k, y_dst[n_tr:]) > 0.999

    # Zero-init SwiGLU residual MLP layer must match Ridge skip identically
    d_in, h_dim = 2 * d_src, 24
    v_layer = MLPValueAdapterLayer(
        w_skip=w,
        b_skip=b,
        x_mean=np.mean(x_cat[:n_tr], axis=0).astype(np.float32),
        x_std=np.maximum(np.std(x_cat[:n_tr], axis=0), 1e-4).astype(np.float32),
        ln_weight=np.ones((d_in,), dtype=np.float32),
        ln_bias=np.zeros((d_in,), dtype=np.float32),
        w_up=rng.normal(scale=0.1, size=(d_in, h_dim)).astype(np.float32),
        b_up=np.zeros((h_dim,), dtype=np.float32),
        w_down=np.zeros((h_dim, d_dst), dtype=np.float32),
        b_down=np.zeros((d_dst,), dtype=np.float32),
        w_gate=rng.normal(scale=0.1, size=(d_in, h_dim)).astype(np.float32),
        b_gate=np.zeros((h_dim,), dtype=np.float32),
        activation="swiglu",
    )
    va = MLPValueAdapter(
        src_layer_indices=np.array([[1, 3]], dtype=np.int64),
        layers=[v_layer],
        val_cosines=[val_cos],
        val_r2s=[val_r2],
    )
    pred_v = va.forward_layer_numpy(0, [a[n_tr:] for a in src_k])
    assert np.allclose(pred_v, pred_k, atol=1e-4)

    spec = CrossModelTeleportSpec(
        src_num_layers=4,
        src_num_kv_heads=1,
        src_head_dim=d_src,
        dst_num_layers=1,
        dst_num_kv_heads=2,
        dst_head_dim=d_dst // 2,
        top_k_src_layers=2,
        mlp_hidden_dim=h_dim,
    )
    bundle = CrossModelTeleportAdapter(spec=spec, key_projector=kp, value_adapter=va)
    npz_p, json_p = bundle.save(tmp_path / "test_adapter")
    assert npz_p.exists() and json_p.exists()
    reloaded = CrossModelTeleportAdapter.load(tmp_path / "test_adapter", verify_sha256=True)
    assert reloaded.spec.schema == CROSS_MODEL_TELEPORT_SCHEMA
    assert reloaded.footprint_bytes_fp16 == bundle.footprint_bytes_fp16
    pred_v2 = reloaded.value_adapter.forward_layer_numpy(0, [a[n_tr:] for a in src_k])
    assert compute_mean_cosine_numpy(pred_v2, pred_v) > 0.9999


def test_3bit_groupwise_quantization_and_xtp1_tlv() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(size=(128, 512)).astype(np.float32)
    q, mins, scales = quantize_3bit_groupwise_numpy(x, group_size=64)
    assert q.dtype == np.uint8
    assert int(q.min()) >= 0 and int(q.max()) <= 7
    assert mins.shape == (128, 8) and scales.shape == (128, 8)
    deq = roundtrip_3bit_groupwise_numpy(x, group_size=64)
    assert compute_mean_cosine_numpy(deq, x) > 0.98

    spec = CrossModelTeleportSpec()
    map_k = np.tile(np.arange(6, dtype=np.uint16), (28, 1))
    map_v = np.tile(np.arange(6, dtype=np.uint16), (28, 1))
    recomp = np.array([0, 1, 2, 3, 512, 513, 4095], dtype=np.uint32)
    blob = serialize_xtp1_tlv(spec, map_k, map_v, seq_len=4096, recompute_indices=recomp)
    hdr = parse_xtp1_tlv(blob)
    assert hdr.dst_layers == 28 and hdr.top_k_src == 6 and hdr.quant_bits == 3
    assert hdr.seq_len == 4096 and hdr.has_recompute_mask and hdr.is_three_bit
    assert np.array_equal(hdr.recompute_indices, recomp)

    # Corrupt one payload byte -> CRC-32 error
    bad = bytearray(blob)
    bad[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-32"):
        parse_xtp1_tlv(bytes(bad))


def test_selective_recompute_planner_and_ravel_risk_policy() -> None:
    t = 1000
    attn = np.full((t,), 0.001, dtype=np.float32)
    attn[450] = 0.95  # Sharp needle peak
    plan = plan_selective_recompute(
        attn, recompute_ratio=0.10, sink_tokens=4, local_tail_tokens=32, span_dilation_radius=12
    )
    assert plan.seq_len == t
    assert plan.selected_indices.size == 100
    # Sinks preserved
    assert np.all(plan.mask[:4])
    # Needle + contiguous span preserved
    assert np.all(plan.mask[450 - 12 : 450 + 13])

    policy = TeleportRiskPolicy()
    high = policy.decide(
        prompt_tokens=4096,
        matched_tokens=4000,
        tail_query="What is exact hex literal 0x9E4B2F1D at line 412?",
        historical_fcd=0.35,
    )
    assert high.trigger_selective_recompute is True
    assert high.recompute_ratio == pytest.approx(0.15)

    low = policy.decide(
        prompt_tokens=2048,
        matched_tokens=2000,
        tail_query="Summarize the overall module purpose briefly.",
        historical_fcd=0.02,
    )
    assert low.recompute_ratio == pytest.approx(0.05)


def test_play2_report_json_and_markdown_parity() -> None:
    """Verify Play 2 JSON and Markdown receipts once generated on GPU."""
    json_path = REPO_ROOT / "results" / "v090_play2_cross_model_teleport_report.json"
    md_path = REPO_ROOT / "results" / "V090_PLAY2_CROSS_MODEL_TELEPORT_REPORT.md"
    if not json_path.exists():
        pytest.skip("GPU receipt not generated yet.")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")

    assert data["schema"] == "kvhawk.v090_play2_cross_model_teleport_report/v1"
    meta = data["meta"]
    assert set(meta["train_files"]).isdisjoint(set(meta["eval_files"]))
    assert meta["rope_sanity_cosine"] > 0.999

    arms = data["arms"]
    for key in (
        "arm0_cold_7b_bf16",
        "arm1_linear_1to1_ridge",
        "arm2_multilayer_mlp_3bit",
        "arm3_hybrid_5pct",
        "arm3_hybrid_10pct",
        "arm3_hybrid_15pct",
        "arm3_hybrid_ravel_gated",
    ):
        assert key in arms
        assert arms[key]["label"] in md
        assert 0.0 <= arms[key]["niah_f1"] <= 1.0
        assert arms[key]["mean_ttft_ms"] > 0.0
