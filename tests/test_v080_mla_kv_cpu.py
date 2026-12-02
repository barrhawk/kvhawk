"""Zero-PyTorch CPU tests for v0.8.0 Rung 3 3-Bit Pre-RoPE MLA `.kvimage` Backend."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _BlockTorchFinder:
    """Strict `sys.meta_path` hook that fails if torch/triton/transformers are imported."""

    BLOCKED = ("torch", "triton", "transformers")

    def find_spec(self, fullname: str, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in self.BLOCKED:
            raise ImportError(f"Zero-PyTorch violation: attempted to import {fullname!r}")
        return None


def test_zero_pytorch_import_strict():
    """Importing `kvhawk`, `kvhawk.mla_kv_paging`, and the v080 benchmark imports ZERO torch/triton/transformers."""
    finder = _BlockTorchFinder()
    saved_modules = {}
    for mod in list(sys.modules):
        if mod.split(".", 1)[0] in _BlockTorchFinder.BLOCKED:
            saved_modules[mod] = sys.modules.pop(mod)

    sys.meta_path.insert(0, finder)
    try:
        for name in (
            "kvhawk",
            "kvhawk.mla_kv_paging",
            "benchmarks.v080.eval_mla_deepseek_l4",
        ):
            if name in sys.modules:
                importlib.reload(sys.modules[name])
            else:
                importlib.import_module(name)
        for blocked in _BlockTorchFinder.BLOCKED:
            assert blocked not in sys.modules, f"{blocked} leaked into sys.modules"
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(saved_modules)


def test_mla_geometry_exact_bytes_per_token_presets():
    """Exact byte accounting for DeepSeek-V2-Lite, DeepSeek-V3, and GLM-5.3."""
    from kvhawk.mla_kv_paging import (
        DEEPSEEK_V2_LITE_GEOMETRY,
        DEEPSEEK_V3_GEOMETRY,
        GLM_5_3_GEOMETRY,
        MLAGeometry,
    )

    # DeepSeek-V2-Lite (27L, 16H, c_KV=512, nope=128, rope=64, v=128)
    v2l = DEEPSEEK_V2_LITE_GEOMETRY
    assert v2l.c_kv_packed_bytes == 192
    assert v2l.c_kv_bytes_per_vec_3bit == 194
    assert v2l.k_pe_bytes_per_vec == 26
    assert v2l.bytes_per_layer_3bit == 220
    assert v2l.bytes_per_token_3bit == 27 * 220 == 5_940
    assert v2l.bytes_per_token_bf16_mla == 27 * (512 + 64) * 2 == 31_104
    assert v2l.bytes_per_token_bf16_mha == 27 * 16 * (128 + 64 + 128) * 2 == 276_480
    assert v2l.compression_vs_bf16_mla == pytest.approx(31_104 / 5_940, rel=1e-6)
    assert v2l.compression_vs_bf16_mha == pytest.approx(276_480 / 5_940, rel=1e-6)
    assert v2l.compression_vs_bf16_mha > 46.5

    # DeepSeek-V2-Lite with FP16 k_pe mode
    v2l_fp16 = MLAGeometry(
        model_id=v2l.model_id,
        num_layers=27,
        num_attention_heads=16,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        k_pe_mode="fp16",
    )
    assert v2l_fp16.k_pe_bytes_per_vec == 128
    assert v2l_fp16.bytes_per_layer_3bit == 322
    assert v2l_fp16.bytes_per_token_3bit == 27 * 322 == 8_694
    assert v2l_fp16.compression_vs_bf16_mla == pytest.approx(31_104 / 8_694, rel=1e-6)
    assert v2l_fp16.compression_vs_bf16_mha == pytest.approx(276_480 / 8_694, rel=1e-6)

    # DeepSeek-V3 (61L, 128H, c_KV=512, rope=64)
    v3 = DEEPSEEK_V3_GEOMETRY
    assert v3.bytes_per_token_3bit == 61 * 220 == 13_420
    assert v3.bytes_per_token_bf16_mla == 61 * 576 * 2 == 70_272
    assert v3.bytes_per_token_bf16_mha == 61 * 128 * 320 * 2 == 4_997_120
    assert v3.compression_vs_bf16_mha == pytest.approx(4_997_120 / 13_420, rel=1e-6)
    assert v3.compression_vs_bf16_mha > 372.0

    # GLM-5.3 (78L, 64H, c_KV=512, rope=64)
    glm = GLM_5_3_GEOMETRY
    assert glm.bytes_per_token_3bit == 78 * 220 == 17_160
    assert glm.bytes_per_token_bf16_mla == 78 * 576 * 2 == 89_856
    assert glm.bytes_per_token_bf16_mha == 78 * 64 * 320 * 2 == 3_194_880
    assert glm.compression_vs_bf16_mha == pytest.approx(3_194_880 / 17_160, rel=1e-6)

    # from_hf_config duck-typing & dict roundtrip
    fake_cfg = SimpleNamespace(
        _name_or_path="deepseek-ai/DeepSeek-V2-Lite-Chat",
        num_hidden_layers=27,
        num_attention_heads=16,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        rope_theta=10_000.0,
    )
    parsed_default = MLAGeometry.from_hf_config(fake_cfg)
    assert parsed_default == v2l_fp16
    assert parsed_default.k_pe_mode == "fp16"
    assert parsed_default.wire_profile == "MLA_3B_FP16KPE"
    assert parsed_default.wire_bytes_per_layer == 324
    assert MLAGeometry.from_dict(parsed_default.to_dict()) == v2l_fp16

    parsed = MLAGeometry.from_hf_config(fake_cfg, k_pe_mode="3bit")
    assert parsed == v2l
    assert MLAGeometry.from_dict(parsed.to_dict()) == v2l

    # Validation checks
    with pytest.raises(ValueError):
        MLAGeometry("bad", 4, 8, 300, 128, 64, 128)  # non-power-of-2 kv_lora_rank
    with pytest.raises(ValueError):
        MLAGeometry("bad", 4, 8, 512, 128, 64, 128, k_pe_mode="int8")


@pytest.mark.parametrize("k_pe_mode", ["3bit", "fp16"])
def test_mla_codec_manifest_sha256_blockjack_and_swap(tmp_path: Path, k_pe_mode: str):
    """Full CPU roundtrip: 3-bit MLA codec, `.kvimage` manifest, SHA-256 tamper, BlockJack, `.kvlayer` swap."""
    from benchmarks.v080.eval_mla_deepseek_l4 import run_blockjack_tamper_suite
    from kvhawk.kv_block_guard import BlockJackMACGuard
    from kvhawk.mla_kv_paging import MLA3BitCodec, MLA3BitImage, MLAGeometry

    geom = MLAGeometry(
        model_id="test/mla-tiny",
        num_layers=4,
        num_attention_heads=8,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        k_pe_mode=k_pe_mode,
    )
    codec = MLA3BitCodec.from_geometry(geom)
    assert codec.fingerprint() == MLA3BitCodec.from_geometry(geom).fingerprint()

    rng = np.random.Generator(np.random.PCG64(123))
    L, T = geom.num_layers, 12
    c_raw = rng.standard_normal((L, T, geom.kv_lora_rank)).astype(np.float32)
    k_raw = rng.standard_normal((L, T, geom.qk_rope_head_dim)).astype(np.float32)

    c_idx = np.empty((L, T, geom.c_kv_packed_bytes), dtype=np.uint8)
    c_norm = np.empty((L, T), dtype=np.float16)
    k_pay = np.empty(
        (L, T, geom.k_pe_packed_bytes if k_pe_mode == "3bit" else geom.qk_rope_head_dim),
        dtype=np.uint8 if k_pe_mode == "3bit" else np.float16,
    )
    k_norm = np.empty((L, T), dtype=np.float16) if k_pe_mode == "3bit" else None

    for li in range(L):
        cp, cn = codec.encode_c_kv_np(c_raw[li], layer_idx=li)
        kp, kn = codec.encode_k_pe_np(k_raw[li], layer_idx=li)
        c_idx[li], c_norm[li] = cp, cn
        k_pay[li] = kp
        if k_norm is not None and kn is not None:
            k_norm[li] = kn

        c_hat = codec.decode_c_kv_np(cp, cn, layer_idx=li)
        k_hat = codec.decode_k_pe_np(kp, kn, layer_idx=li)
        c_cos = float(np.sum(c_raw[li] * c_hat) / (np.linalg.norm(c_raw[li]) * np.linalg.norm(c_hat)))
        k_cos = float(np.sum(k_raw[li] * k_hat) / (np.linalg.norm(k_raw[li]) * np.linalg.norm(k_hat)))
        assert c_cos > 0.97
        assert k_cos > (0.97 if k_pe_mode == "3bit" else 0.9999)

    img_dir = tmp_path / f"mla_{k_pe_mode}"
    img = MLA3BitImage(img_dir, geometry=geom, codec_fingerprint=codec.fingerprint())
    m0 = img.write_segment(
        seg_id="file_a",
        rel_path="src/a.py",
        c_kv_idx=c_idx,
        c_kv_norm=c_norm,
        k_pe_payload=k_pay,
        k_pe_norm=k_norm,
    )
    m1 = img.write_segment(
        seg_id="file_b",
        rel_path="src/b.py",
        c_kv_idx=c_idx,
        c_kv_norm=c_norm,
        k_pe_payload=k_pay,
        k_pe_norm=k_norm,
    )
    img.save_manifest()
    assert m0.nbytes == geom.segment_nbytes(T)
    assert m1.token_start == T
    assert img.total_tokens == 2 * T

    # Verify-once open + BlockJack tamper suite (3/3 caught)
    reopened = MLA3BitImage.open(img_dir, verify_once=True)
    assert reopened.is_sha256_verified is True
    bj = run_blockjack_tamper_suite(reopened)
    assert bj["all_attacks_caught"] is True
    assert bj["attacks_caught"] == 3

    # Incremental `.kvlayer` swap on segment 0 leaves segment 1 untouched
    guard = BlockJackMACGuard()
    guard.register_tenant("t0", b"0123456789abcdef0123456789abcdef")
    reopened.bind_blockjack_guard(guard, "t0")
    c_idx_mut = c_idx.copy()
    c_idx_mut[0, 0, 0] ^= 0x33
    updated = reopened.swap_segment(
        0,
        c_kv_idx=c_idx_mut,
        c_kv_norm=c_norm,
        k_pe_payload=k_pay,
        k_pe_norm=k_norm,
        source_sha256="cafebabe",
        blockjack_guard=guard,
        tenant_id="t0",
    )
    assert updated.generation_id == 2
    assert reopened.segments[1].sha256 == m1.sha256
    assert reopened.is_sha256_verified is False  # invalidated after swap
    assert reopened.verify_blockjack_guard(guard, "t0") == 2
    reopened.verify_all_sha256()
    assert reopened.is_sha256_verified is True

    # On-disk bit-flip caught by SHA-256 verification
    seg_path = img_dir / reopened.segments[0].filename
    raw = bytearray(seg_path.read_bytes())
    raw[0] ^= 0xFF
    seg_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reopened.verify_all_sha256()


def test_dry_run_cpu_mode():
    """Verify `--dry-run-cpu` runs cleanly without PyTorch."""
    from benchmarks.v080.eval_mla_deepseek_l4 import run_dry_run_cpu

    res = run_dry_run_cpu(REPO_ROOT, k_pe_mode="3bit")
    assert res["mode"] == "dry_run_cpu"
    assert res["geometry"]["bytes_per_token_3bit"] == 5_940
    assert res["geometry"]["bytes_per_token_bf16_mla"] == 31_104
    assert res["geometry"]["bytes_per_token_bf16_mha"] == 276_480
    assert res["codec_c_kv_mean_cosine"] > 0.98
    assert res["codec_k_pe_mean_cosine"] > 0.98
    assert res["blockjack_tamper"]["all_attacks_caught"] is True
    assert res["incremental_swap_verified"] is True


def test_json_vs_md_report_parity():
    """Verify `render_markdown_report` reproduces exact numbers from JSON (and live report if present)."""
    from benchmarks.v080.eval_mla_deepseek_l4 import render_markdown_report

    json_path = REPO_ROOT / "results" / "v080_mla_deepseek_report.json"
    md_path = REPO_ROOT / "results" / "V080_MLA_DEEPSEEK_REPORT.md"
    if json_path.is_file() and md_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        md_text = md_path.read_text(encoding="utf-8")
        rendered = render_markdown_report(data)
        assert md_text == rendered
        # Key headline numbers must appear verbatim in MD
        assert f"{data['geometry']['bytes_per_token_3bit']:,}" in md_text
        assert f"{data['geometry']['bytes_per_token_bf16_mla']:,}" in md_text
        assert f"{data['geometry']['bytes_per_token_bf16_mha']:,}" in md_text
        assert data["summary"]["graded_paged"] in md_text
        assert data["summary"]["first_token_match"] in md_text
        assert f"{data['summary']['mean_ttft_speedup']}x" in md_text
        assert f"{data['blockjack_tamper']['attacks_caught']}/{data['blockjack_tamper']['attacks_tested']}" in md_text
    else:
        # Synthetic parity check before live GPU run
        from kvhawk.mla_kv_paging import DEEPSEEK_V2_LITE_GEOMETRY, DEEPSEEK_V3_GEOMETRY, GLM_5_3_GEOMETRY
        from benchmarks.v080.eval_mla_deepseek_l4 import PRIOR_RUNG_REFERENCES

        sample = {
            "schema": "kvhawk.v080.mla_deepseek_v2_lite/v1",
            "model_id": "deepseek-ai/DeepSeek-V2-Lite-Chat",
            "hardware": {
                "gpu_name": "TEST-GPU",
                "vram_total_gib": 40.0,
                "model_load_s": 5.0,
                "model_weights_gib": 30.0,
                "peak_vram_gib": 34.0,
                "used_remote_code": False,
            },
            "geometry": DEEPSEEK_V2_LITE_GEOMETRY.to_dict(),
            "unquantized_parity": {
                "selected_rope_interleaved": 1.0,
                "unquantized_k_max_abs_diff_l0": 0.0,
                "unquantized_v_max_abs_diff_l0": 0.0,
            },
            "prior_rung_references": PRIOR_RUNG_REFERENCES,
            "mla_family_presets": {
                "deepseek_v3": DEEPSEEK_V3_GEOMETRY.to_dict(),
                "glm_5_3": GLM_5_3_GEOMETRY.to_dict(),
            },
            "context": {
                "header_tokens": 200,
                "paged_tokens": 16000,
                "tail_tokens": 500,
                "total_context_tokens": 16700,
                "n_segments": 5,
                "left_ctx_tokens": 256,
                "segment_max_tokens": 4096,
            },
            "mint": {
                "mint_total_s": 10.0,
                "mint_tokens": 16000,
                "mint_tok_per_s": 1600.0,
                "n_segments": 5,
                "per_segment_ms": [2000.0] * 5,
                "total_segment_bytes": 16000 * 5940,
                "bytes_per_token_3bit": 5940,
                "bytes_per_token_bf16_mla": 31104,
                "bytes_per_token_bf16_mha": 276480,
                "compression_vs_bf16_mla": 5.2364,
                "compression_vs_bf16_mha": 46.5455,
            },
            "cold_open_sha256_verify_ms": 120.0,
            "pinned_host_preload": {"preload_ms": 40.0, "total_bytes": 16000 * 5940, "pinned": True},
            "summary": {
                "graded_paged": "4/4",
                "graded_bf16": "4/4",
                "first_token_match": "4/4",
                "mean_logit_cosine": 0.995,
                "mean_kl_bf16_to_paged": 0.03,
                "mean_page_in_ms": 45.0,
                "mean_blockjack_verify_us": 8.5,
                "mean_paged_ttft_ms": 120.0,
                "mean_bf16_ttft_ms": 2400.0,
                "mean_ttft_speedup": 20.0,
            },
            "questions": [
                {
                    "id": 0,
                    "symbol": "KVImageStore",
                    "paged_correct": True,
                    "bf16_correct": True,
                    "first_token_match": True,
                    "logit_cosine": 0.995,
                    "kl_bf16_to_paged": 0.03,
                    "page_in_ms": 45.0,
                    "paged_ttft_ms": 120.0,
                    "bf16_ttft_ms": 2400.0,
                    "ttft_speedup": 20.0,
                }
            ],
            "kvlayer_swap": {
                "target_file": "src/kvhawk/images.py",
                "target_seg_index": 0,
                "old_symbol": "KVImageStore",
                "new_symbol": "MLAKVImageStore",
                "new_generation_id": 2,
                "segments_reminted": 1,
                "segments_untouched": 4,
                "incremental_remint_ms": 2000.0,
                "full_mint_ms": 10000.0,
                "remint_speedup": 5.0,
                "checks": [
                    {"check": "new_symbol_file", "passed": True, "stale_hit": False, "answer": "src/kvhawk/images.py"}
                ],
                "all_passed": True,
                "stale_hits": 0,
            },
            "blockjack_tamper": {
                "tenant_id": "tenant-test",
                "clean_segments_verified": 5,
                "attacks_tested": 3,
                "attacks_caught": 3,
                "all_attacks_caught": True,
            },
        }
        md = render_markdown_report(sample)
        assert "5,940" in md
        assert "31,104" in md
        assert "276,480" in md
        assert "20.0x" in md
        assert "3/3" in md
