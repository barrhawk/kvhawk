"""Zero-PyTorch CPU unit & report-parity tests for v0.7.5 Non-Gemma Dual-Buffer `K != V` 3-Bit `.kvimage`."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kvhawk.dual_kv_paging import (
    DUAL_KV_CODEC_MODE,
    DUAL_KV_IMAGE_SCHEMA,
    DualKV3BitCodec,
    DualKV3BitImage,
    DualKVGeometry,
    fwht_normalized_np,
    pack_3bit_np,
    unpack_3bit_np,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
REPORT_JSON = RESULTS_DIR / "v075_non_gemma_dual_kv_report.json"
REPORT_MD = RESULTS_DIR / "V075_NON_GEMMA_DUAL_KV_REPORT.md"

# Add benchmarks/v075 for direct dry-run & renderer imports without torch
if str(REPO_ROOT / "benchmarks" / "v075") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "v075"))

import eval_non_gemma_dual_kv_l4 as bench  # noqa: E402


def test_strict_zero_pytorch_meta_path_blocker() -> None:
    """Importing `kvhawk`, `kvhawk.dual_kv_paging`, and the v075 benchmark must import ZERO torch/triton/transformers."""
    script = f"""
import sys
BLOCKED = ("torch", "triton", "transformers")
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ImportError(f"Blocked forbidden GPU import: {{fullname}}")
        return None
sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
sys.path.insert(0, {str(REPO_ROOT / "benchmarks" / "v075")!r})
import kvhawk
import kvhawk.dual_kv_paging
import eval_non_gemma_dual_kv_l4
for mod in BLOCKED:
    assert mod not in sys.modules, f"Unexpected GPU module loaded: {{mod}}"
print("ZERO_PYTORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_PYTORCH_OK" in proc.stdout


@pytest.mark.parametrize(
    "model_id,layers,kv_heads,head_dim,exp_bf16,exp_3bit",
    [
        ("Qwen/Qwen2.5-Coder-7B-Instruct", 28, 4, 128, 57_344, 11_200),
        ("meta-llama/Meta-Llama-3-8B-Instruct", 32, 8, 128, 131_072, 25_600),
        ("Qwen/Qwen3-32B", 64, 8, 128, 262_144, 51_200),
        ("Qwen/Qwen2.5-Coder-1.5B-Instruct", 28, 2, 128, 28_672, 5_600),
    ],
)
def test_dual_kv_geometry_bytes_per_token_math(
    model_id: str,
    layers: int,
    kv_heads: int,
    head_dim: int,
    exp_bf16: int,
    exp_3bit: int,
) -> None:
    geom = DualKVGeometry(model_id=model_id, num_layers=layers, num_kv_heads=kv_heads, head_dim=head_dim)
    assert geom.bytes_per_token_bf16 == exp_bf16
    assert geom.bytes_per_token_3bit == exp_3bit
    assert geom.compression_ratio == pytest.approx(5.12, abs=1e-6)
    assert geom.segment_nbytes(4096) == 4096 * exp_3bit


def test_dual_kv_geometry_from_hf_config() -> None:
    cfg = SimpleNamespace(
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        hidden_size=3584,
        rope_theta=1_000_000.0,
        _name_or_path="Qwen/Qwen2.5-Coder-7B-Instruct",
    )
    geom = DualKVGeometry.from_hf_config(cfg)
    assert geom.num_layers == 28
    assert geom.num_kv_heads == 4
    assert geom.head_dim == 128
    assert geom.bytes_per_token_3bit == 11_200
    assert geom.bytes_per_token_bf16 == 57_344


def test_fwht_3bit_pack_and_codec_roundtrip_np() -> None:
    rng = np.random.default_rng(12345)
    # 3-bit pack/unpack exactness
    raw_idx = rng.integers(0, 8, size=(4, 16, 128), dtype=np.uint8)
    packed = pack_3bit_np(raw_idx)
    assert packed.shape == (4, 16, 48)
    assert np.array_equal(unpack_3bit_np(packed), raw_idx)

    # FWHT involution / orthogonality
    x = rng.standard_normal((8, 128)).astype(np.float32)
    x_rt = fwht_normalized_np(fwht_normalized_np(x))
    assert np.allclose(x, x_rt, atol=1e-5)

    # DualKV3BitCodec encode/decode cosine quality
    codec = DualKV3BitCodec(128, num_layers=2, base_seed=99)
    assert len(codec.fingerprint()) == 64
    for kind in ("k", "v"):
        vec = rng.standard_normal((4, 32, 128)).astype(np.float32)
        p, n = codec.encode_np(vec, layer_idx=0, kind=kind)
        dec = codec.decode_np(p, n, layer_idx=0, kind=kind)
        cos = np.sum(vec * dec, axis=-1) / (
            np.linalg.norm(vec, axis=-1) * np.linalg.norm(dec, axis=-1) + 1e-8
        )
        assert float(cos.mean()) > 0.975, f"Low 3-bit cosine for {kind}: {cos.mean()}"


def test_manifest_sha256_roundtrip_tamper_and_incremental_swap(tmp_path: Path) -> None:
    geom = DualKVGeometry(model_id="Qwen/Qwen2.5-Coder-7B-Instruct", num_layers=2, num_kv_heads=4, head_dim=128)
    codec = DualKV3BitCodec(128, num_layers=2)
    img = DualKV3BitImage(tmp_path, geometry=geom, codec_fingerprint=codec.fingerprint())

    rng = np.random.default_rng(7)
    for i, T in enumerate((12, 18, 10)):
        ki = rng.integers(0, 255, size=(2, 4, T, 48), dtype=np.uint8)
        kn = rng.uniform(0.5, 2.0, size=(2, 4, T)).astype(np.float16)
        vi = rng.integers(0, 255, size=(2, 4, T, 48), dtype=np.uint8)
        vn = rng.uniform(0.5, 2.0, size=(2, 4, T)).astype(np.float16)
        img.write_segment(
            seg_id=f"file_{i}",
            rel_path=f"src/kvhawk/f{i}.py",
            k_idx=ki,
            k_norm=kn,
            v_idx=vi,
            v_norm=vn,
        )
    img.save_manifest()

    reopened = DualKV3BitImage.open(tmp_path, verify=True)
    assert reopened.total_tokens == 40
    assert reopened.total_segment_bytes == 40 * geom.bytes_per_token_3bit
    assert [s.token_start for s in reopened.segments] == [0, 12, 30]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == DUAL_KV_IMAGE_SCHEMA
    assert manifest["codec_mode"] == DUAL_KV_CODEC_MODE

    # Incremental swap of segment 1 (size 18 -> 24) leaves segment 0 & 2 untouched
    seg0_sha_before = reopened.segments[0].sha256
    seg2_sha_before = reopened.segments[2].sha256
    T_new = 24
    reopened.swap_segment(
        1,
        k_idx=np.zeros((2, 4, T_new, 48), dtype=np.uint8),
        k_norm=np.ones((2, 4, T_new), dtype=np.float16),
        v_idx=np.zeros((2, 4, T_new, 48), dtype=np.uint8),
        v_norm=np.ones((2, 4, T_new), dtype=np.float16),
    )
    assert reopened.segments[0].sha256 == seg0_sha_before
    assert reopened.segments[0].generation_id == 1
    assert reopened.segments[1].generation_id == 2
    assert reopened.segments[2].sha256 == seg2_sha_before
    assert [s.token_start for s in reopened.segments] == [0, 12, 36]
    reopened.verify_all_sha256()

    # BlockJack tamper suite
    bj = bench.run_blockjack_tamper_suite(reopened)
    assert bj["all_attacks_caught"] is True
    assert bj["attacks_caught"] == 3

    # Corrupt 1 byte on disk -> verify_all_sha256 must fail
    seg0_path = tmp_path / reopened.segments[0].filename
    raw = bytearray(seg0_path.read_bytes())
    raw[0] ^= 0x01
    seg0_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reopened.verify_all_sha256()


def test_dry_run_cpu_mode() -> None:
    res = bench.run_dry_run_cpu(REPO_ROOT)
    assert res["dry_run"] is True
    assert res["n_questions"] == 4
    assert res["swap_target_present"] is True
    assert res["geometry"]["bytes_per_token_3bit"] == 11_200
    assert res["geometry"]["bytes_per_token_bf16"] == 57_344
    assert res["blockjack_tamper"]["all_attacks_caught"] is True


def test_v075_json_vs_md_report_parity() -> None:
    """Verify live L4 JSON report and Markdown report exist and match on every headline metric."""
    assert REPORT_JSON.is_file(), f"Missing live L4 JSON report: {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing live L4 Markdown report: {REPORT_MD}"

    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")

    assert data["schema"] == bench.BENCHMARK_SCHEMA
    assert data["model_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert data["geometry"]["bytes_per_token_3bit"] == 11_200
    assert data["geometry"]["bytes_per_token_bf16"] == 57_344
    assert data["blockjack_tamper"]["all_attacks_caught"] is True
    assert data["summary"]["first_token_match"] == "4/4"
    assert data["summary"]["mean_logit_cosine"] >= 0.98
    assert data["summary"]["mean_kl_bf16_to_paged"] < 0.15
    assert data["kvlayer_swap"]["segments_reminted"] == 1
    assert data["kvlayer_swap"]["new_generation_id"] == 2

    summ = data["summary"]
    for token in (
        data["model_id"],
        f"{data['geometry']['bytes_per_token_3bit']:,}",
        f"{data['geometry']['bytes_per_token_bf16']:,}",
        summ["graded_paged"],
        summ["first_token_match"],
        f"{summ['mean_page_in_ms']} ms",
        f"{summ['mean_paged_ttft_ms']} ms",
        f"{summ['mean_bf16_ttft_ms']} ms",
        f"{summ['mean_ttft_speedup']}x",
        f"{data['kvlayer_swap']['incremental_remint_ms']} ms",
        f"{data['blockjack_tamper']['attacks_caught']}/{data['blockjack_tamper']['attacks_tested']}",
    ):
        assert token in md, f"Markdown report missing JSON headline metric: {token!r}"
