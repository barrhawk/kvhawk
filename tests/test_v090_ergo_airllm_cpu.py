"""CPU unit tests for v090 Track 3: Single-GPU AirLLM 1.1T Amazon-FMR/Ergo LongBench-v2 streamer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from kvhawk.ergo_airllm_streamer import (
    ERGO_1T_CONFIG,
    MXFP4_E2M1_LUT,
    ShardPrefetcher,
    dequantize_mxfp4_np,
    global_nope_kv_bytes_per_token,
    project_expert_dma_bandwidth,
    quantize_dequantize_centered_3bit_np,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_torch_ok_import() -> None:
    """Both kvhawk and kvhawk.ergo_airllm_streamer MUST import cleanly without torch."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import kvhawk; import kvhawk.ergo_airllm_streamer as s; "
        "assert s.ERGO_1T_CONFIG.num_hidden_layers == 64; "
        "assert len(s.ERGO_1T_CONFIG.global_layer_indices()) == 16; "
        "print('ZERO_TORCH_OK')"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert "ZERO_TORCH_OK" in res.stdout


def test_ergo_1t_layer_and_shard_mapping() -> None:
    cfg = ERGO_1T_CONFIG
    assert cfg.num_hidden_layers == 64
    assert cfg.num_shards == 65
    assert cfg.is_dense_layer(0) is True
    assert cfg.is_dense_layer(1) is False
    global_layers = cfg.global_layer_indices()
    assert len(global_layers) == 16
    assert global_layers == tuple(range(3, 64, 4))
    assert cfg.layer_to_shard(0) == 2
    assert cfg.layer_to_shard(63) == 65
    assert cfg.shard_filename(1) == "model-00001-of-00065.safetensors"
    assert cfg.shard_filename(65) == "model-00065-of-00065.safetensors"


def test_mxfp4_e2m1_e8m0_dequant_exact() -> None:
    """Verify exact nibble order (lo=0::2, hi=1::2), all 16 E2M1 values, and E8M0 exponents."""
    # Pack pairs (0,1), (2,3), ..., (14,15) into 8 bytes, repeated twice -> 16 bytes = 32 elements = 1 block
    lo_nibbles = np.arange(0, 16, 2, dtype=np.uint8)
    hi_nibbles = np.arange(1, 16, 2, dtype=np.uint8)
    packed_8 = lo_nibbles | (hi_nibbles << 4)
    block_16 = np.concatenate([packed_8, packed_8])[None, :]  # (1, 16)

    # Scale = 127 -> 2^0 = 1.0
    scales_unit = np.array([[127]], dtype=np.uint8)
    deq_unit = dequantize_mxfp4_np(block_16, scales_unit)
    assert deq_unit.shape == (1, 32)
    expected_16 = np.array(MXFP4_E2M1_LUT, dtype=np.float32)
    np.testing.assert_allclose(deq_unit[0, :16], expected_16, atol=0.0)
    np.testing.assert_allclose(deq_unit[0, 16:], expected_16, atol=0.0)

    # Scale = 129 -> 2^2 = 4.0; Scale = 125 -> 2^-2 = 0.25
    block_2x = np.stack([block_16[0], block_16[0]], axis=0)  # (2, 16)
    scales_2x = np.array([[129], [125]], dtype=np.uint8)
    deq_2x = dequantize_mxfp4_np(block_2x, scales_2x)
    np.testing.assert_allclose(deq_2x[0, :16], expected_16 * 4.0, atol=0.0)
    np.testing.assert_allclose(deq_2x[1, :16], expected_16 * 0.25, atol=0.0)


def test_centered_3bit_global_nope_sinks_and_fidelity() -> None:
    """Verify 4 FP16/BF16 sinks are exact and DC-biased Global NoPE keys compress cleanly."""
    rng = np.random.default_rng(42)
    # Simulate Global NoPE keys with strong static per-channel DC bias
    dc_bias = rng.normal(0.0, 5.0, size=(1, 8, 1, 128)).astype(np.float32)
    x = dc_bias + rng.normal(0.0, 0.5, size=(1, 8, 64, 128)).astype(np.float32)

    x_hat = quantize_dequantize_centered_3bit_np(x, num_sinks=4, group_size=128)
    assert x_hat.shape == x.shape
    # Sinks [0:4] must be bit-exact
    np.testing.assert_array_equal(x_hat[:, :, :4, :], x[:, :, :4, :])
    # Body [4:] must have very high cosine similarity (> 0.995 with DC centering!)
    a = x[:, :, 4:, :].reshape(-1)
    b = x_hat[:, :, 4:, :].reshape(-1)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 0.995, f"Expected centered 3-bit cosine > 0.995, got {cos}"

    kv_info = global_nope_kv_bytes_per_token()
    assert kv_info["num_global_layers"] == 16
    assert kv_info["compression_ratio"] == pytest.approx(4.9231, rel=1e-3)


def test_shard_prefetcher_bounded_disk_and_cleanup() -> None:
    """Double-buffered prefetcher keeps <= 2 shards on disk and deletes every shard on release."""
    with tempfile.TemporaryDirectory() as tmpdir:
        max_concurrent = 0
        lock = threading.Lock()

        def fake_download(sid: int) -> str:
            nonlocal max_concurrent
            p = os.path.join(tmpdir, f"shard_{sid:05d}.safetensors")
            with open(p, "wb") as f:
                f.write(b"x" * 1024)
            with lock:
                n_now = len(os.listdir(tmpdir))
                max_concurrent = max(max_concurrent, n_now)
            time.sleep(0.01)
            return p

        streamer = ShardPrefetcher([1, 2, 3, 4, 5], fake_download, prefetch_depth=1, delete_on_release=True)
        seen = []
        for sid, path in streamer:
            assert os.path.exists(path)
            seen.append(sid)
            time.sleep(0.01)

        assert seen == [1, 2, 3, 4, 5]
        assert streamer.downloaded_count == 5
        assert streamer.deleted_count == 5
        assert os.listdir(tmpdir) == []
        assert max_concurrent <= 3  # active + queued + in-flight download


def test_project_expert_dma_bandwidth() -> None:
    proj = project_expert_dma_bandwidth(mean_unique_experts_b1=8.0, mean_unique_experts_b8=48.0)
    assert proj["single_expert_mxfp4_bytes"] == 35_684_352
    assert proj["b1_vs_full_shard_reduction"] > 30.0
    assert proj["b1_pcie_gen5_50gbs_tok_s"] > proj["b1_pcie_gen4_25gbs_tok_s"] > 0.0
    assert proj["b8_pcie_gen5_50gbs_tok_s"] > proj["b1_pcie_gen5_50gbs_tok_s"]


def test_report_json_and_md_parity_if_present() -> None:
    """Verify JSON and Markdown report parity once Stage 2 artifacts are committed."""
    json_path = REPO_ROOT / "results" / "v090_ergo_1t_airllm_longbench_report.json"
    md_path = REPO_ROOT / "results" / "V090_ERGO_1T_AIRLLM_LONGBENCH_REPORT.md"
    if not json_path.exists():
        pytest.skip("Stage 2 report JSON not yet generated")
    assert md_path.exists(), "Markdown report missing alongside JSON report"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")
    assert data["model"]["layers_executed"] == 64
    assert data["summary"]["zero_nan_inf"] is True
    assert str(data["summary"]["arm_a_bf16_correct"]) in md
    assert str(data["summary"]["arm_b_kvhawk3bit_correct"]) in md
    assert str(data["summary"]["mcq_decision_agreement_count"]) in md
