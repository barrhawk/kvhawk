"""CPU tests (`0 CU`) for KVHawk v2.3.5b (`benchmarks/v235/bench_triton_mount_qwen3_32k.py`
and `parse_kvlight_packed_buffers` in `src/kvhawk/light/triton_mount.py`).

Strictly verifies:
  1. `ZERO_TORCH_OK` import purity (`"torch" not in sys.modules`, `"triton" not in sys.modules`,
     `"transformers" not in sys.modules`) for `kvhawk.light`, `kvhawk.light.triton_mount`, and
     `benchmarks/v235/bench_triton_mount_qwen3_32k.py`.
  2. `parse_kvlight_packed_buffers(raw_bytes)` bit-exactness across `bytes`, `bytearray`,
     `memoryview`, `KVLightPayload`, and compressed `.npz` fallback.
  3. Exact 6-band 3-bit wire compression accounting (`2,400 B/tok`, `75.0 MiB @ 32K` vs
     Qwen3-8B native BF16 KV `147,456 B/tok`, `4.50 GiB @ 32K` = `61.44x`).
  4. Isolated-subprocess `TRITON_INTERPRET=1` 6-band parity (`max_abs_diff == 0.0 < 1e-6`),
     exact `GroupedBandPLSResidualSpoke` (`101,220,096` params, `hidden_dim=160`, `180` state_dict
     keys), bit-exact batched vs per-layer `apply_rotary_pos_emb_torch` TargetRoPE across all 36
     layers, `DynamicCache` splice shape `(36, 1, 8, L, 128)`, and end-to-end `--dry-run-cpu` CLI.
  5. AST & static verification of zero top-level torch/triton imports and zero synthetic constants.
"""
from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCH_PATH = _REPO_ROOT / "benchmarks" / "v235" / "bench_triton_mount_qwen3_32k.py"
_TRITON_MOUNT_PATH = _REPO_ROOT / "src" / "kvhawk" / "light" / "triton_mount.py"

for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Order-independent ZERO_TORCH_OK is verified in a fresh subprocess below so multi-file pytest collection stays clean.
import kvhawk.light  # noqa: E402, F401
from benchmarks.v235 import bench_triton_mount_qwen3_32k as bench_q3  # noqa: E402
from kvhawk.light.spec import (  # noqa: E402
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    KVLightHeader,
    KVLightPayload,
)
from kvhawk.light.triton_mount import parse_kvlight_packed_buffers  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Strict ZERO_TORCH_OK Import Purity
# ---------------------------------------------------------------------------


def test_zero_torch_ok_in_process_and_subprocess() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import kvhawk.light; "
                "import kvhawk.light.triton_mount; "
                "import benchmarks.v235.bench_triton_mount_qwen3_32k; "
                "assert 'torch' not in sys.modules, 'torch leaked on import!'; "
                "assert 'triton' not in sys.modules, 'triton leaked on import!'; "
                "assert 'transformers' not in sys.modules, 'transformers leaked on import!'; "
                "print('V235B_ZERO_TORCH_OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "V235B_ZERO_TORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Wire Byte Counts & `parse_kvlight_packed_buffers` Verification
# ---------------------------------------------------------------------------


def test_wire_compression_constants_and_accounting() -> None:
    assert bench_q3.QWEN3_NATIVE_KV_BYTES_PER_TOK == 36 * 8 * 128 * 2 * 2 == 147_456
    assert bench_q3.KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK == 2_400
    assert bench_q3.KVLIGHT_6BAND_MEAN_OFFSET_BYTES == 12_288
    assert pytest.approx(bench_q3.WIRE_COMPRESSION_PAYLOAD_X, rel=0, abs=1e-9) == 61.44
    assert pytest.approx(bench_q3.QWEN3_NATIVE_KV_BYTES_PER_TOK * 32768 / (1024.0 ** 3), abs=1e-9) == 4.5
    assert pytest.approx(bench_q3.KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK * 32768 / (1024.0 ** 2), abs=1e-9) == 75.0

    for ctx_len in (17, 64, 128, 513):
        pl = bench_q3._make_6band_payload(ctx_len, seed=900 + ctx_len)
        raw = pl.to_bytes()
        packed_h2d = (
            pl.k_packed_3bit.nbytes
            + pl.v_packed_3bit.nbytes
            + pl.k_log_gain_fp16.nbytes
            + pl.v_log_gain_fp16.nbytes
            + pl.k_mean_offset_fp16.nbytes
            + pl.v_mean_offset_fp16.nbytes
        )
        stats = bench_q3.compute_wire_compression_stats(ctx_len, len(raw), packed_h2d)
        assert stats["kvlight_payload_bytes_per_tok"] == 2_400
        assert stats["kvlight_token_payload_bytes"] == 2_400 * ctx_len
        assert stats["wire_compression_payload_x"] == 61.44
        assert stats["native_kv_bytes"] == 147_456 * ctx_len

    with pytest.raises(ValueError, match="payload byte mismatch"):
        bench_q3.compute_wire_compression_stats(64, 1000, 12_288 + 999)


@pytest.mark.parametrize("num_slots", [0, 1, 17, 65])
def test_parse_kvlight_packed_buffers_variants_and_compressed_fallback(num_slots: int) -> None:
    torch_before = "torch" in sys.modules
    triton_before = "triton" in sys.modules
    pl = bench_q3._make_6band_payload(num_slots, seed=300 + num_slots)
    raw = pl.to_bytes()
    ref = KVLightPayload.from_bytes(raw)

    for inp in (raw, bytearray(raw), memoryview(raw), pl):
        parsed = parse_kvlight_packed_buffers(inp)
        assert parsed.header.num_slots == num_slots
        assert parsed.header.num_global_bands == 6
        assert parsed.seam_text_utf8 == ref.seam_text_utf8
        assert np.array_equal(parsed.k_packed_3bit, ref.k_packed_3bit)
        assert np.array_equal(parsed.v_packed_3bit, ref.v_packed_3bit)
        assert np.array_equal(parsed.k_log_gain_fp16, ref.k_log_gain_fp16, equal_nan=True)
        assert np.array_equal(parsed.v_log_gain_fp16, ref.v_log_gain_fp16, equal_nan=True)
        assert np.array_equal(parsed.k_mean_offset_fp16, ref.k_mean_offset_fp16, equal_nan=True)
        assert np.array_equal(parsed.v_mean_offset_fp16, ref.v_mean_offset_fp16, equal_nan=True)

    # Also test ZIP_DEFLATED fallback (`np.savez_compressed`)
    buf = io.BytesIO()
    hdr_json = json.dumps(pl.header.to_dict(), separators=(",", ":")).encode("utf-8")
    np.savez_compressed(
        buf,
        header_json=np.frombuffer(hdr_json, dtype=np.uint8),
        seam_text_utf8=np.frombuffer(pl.seam_text_utf8, dtype=np.uint8),
        k_packed_3bit=pl.k_packed_3bit,
        v_packed_3bit=pl.v_packed_3bit,
        k_log_gain_fp16=pl.k_log_gain_fp16,
        v_log_gain_fp16=pl.v_log_gain_fp16,
        k_mean_offset_fp16=pl.k_mean_offset_fp16,
        v_mean_offset_fp16=pl.v_mean_offset_fp16,
    )
    parsed_comp = parse_kvlight_packed_buffers(buf.getvalue())
    assert np.array_equal(parsed_comp.k_packed_3bit, ref.k_packed_3bit)
    assert np.array_equal(parsed_comp.v_packed_3bit, ref.v_packed_3bit)
    if not torch_before:
        assert "torch" not in sys.modules
    if not triton_before:
        assert "triton" not in sys.modules


# ---------------------------------------------------------------------------
# 3. Live `TRITON_INTERPRET=1` 6-Band Parity, Spoke + RoPE + DynamicCache Splice, & CLI
# ---------------------------------------------------------------------------


def test_triton_interpret_6band_spoke_rope_splice_and_cli_dry_run(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    env["TRITON_INTERPRET"] = "1"
    out_json = tmp_path / "v235b_dryrun.json"

    # 3a. Verify spoke geometry, checkpoint round-trip, batched vs per-layer RoPE bit-exactness, & splice
    verify_script = """
import numpy as np
import torch
from benchmarks.v235 import bench_triton_mount_qwen3_32k as bq3
from kvhawk.light.trickshot import apply_rotary_pos_emb_torch

SpokeCls = bq3._build_grouped_band_pls_spoke_class()
spoke = SpokeCls().init_deterministic_random_(seed=77).eval()
assert spoke.num_bands == 6
assert len(spoke.layers) == 36
assert spoke.hidden_dim == 160
assert spoke.param_count() == 101_220_096, f"param_count={spoke.param_count()}"
assert len(spoke.state_dict()) == 180, f"state_dict len={len(spoke.state_dict())}"

# Verify from_checkpoint strict round-trip (matching v243b fp16 ckpt schema)
fake_ckpt = {
    "schema": "kvhawk.v243b_pls_spoke_ckpt/v1",
    "step": 800,
    "precision": "3bit",
    "config": {
        "schema": "kvhawk.v243b_pls_spoke/v1",
        "spoke_kind": "grouped_band_pls_residual",
        "family": "Qwen3",
        "model_id": "Qwen/Qwen3-8B",
        "layer_groups": [list(g) for g in bq3.QWEN3_LAYER_GROUPS],
        "n_kv": 8,
        "d_head": 128,
        "c_heads": 4,
        "c_dim": 128,
        "hidden_dim": 160,
        "fc2_clamp": 0.05,
        "out_scale": 1.0,
    },
    "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in spoke.state_dict().items()},
}
spoke_re = SpokeCls.from_checkpoint(fake_ckpt).eval()
assert spoke_re.param_count() == 101_220_096

# Verify batched 6-layer band RoPE is bit-exact with per-layer RoPE + splice matches seam_cache
L = 64
seam_len = 48
q3_cfg, rot_emb, seam_cache = bq3._build_cpu_qwen3_rotary_and_seam(L, seam_len, torch.device("cpu"), torch.float32)
rng = np.random.default_rng(1234)
k_can = torch.from_numpy(rng.standard_normal((6, L, 4, 128)).astype(np.float32))
v_can = torch.from_numpy(rng.standard_normal((6, L, 4, 128)).astype(np.float32))

with torch.inference_mode():
    cache = spoke.read_and_splice_dynamic_cache(
        k_can,
        v_can,
        rotary_emb=rot_emb,
        seam_cache=seam_cache,
        q3_config=q3_cfg,
        cache_dtype=torch.float32,
        seam_len=seam_len,
    )
    kv_dict = spoke.read_from_canonical((k_can, v_can))
    dummy_h = torch.empty((1, 1, bq3.QWEN3_HIDDEN_SIZE), dtype=torch.float32)
    pos_ids = torch.arange(0, L, dtype=torch.long).unsqueeze(0)
    cos_all, sin_all = rot_emb(dummy_h, pos_ids)
    cos_f, sin_f = cos_all[0].float(), sin_all[0].float()

assert bq3._get_cache_num_layers(cache) == 36
prefix_len = L - seam_len
for li in range(36):
    kl, vl = bq3._get_cache_layer_kv(cache, li)
    assert tuple(kl.shape) == (1, 8, L, 128), f"Layer {li} K shape {kl.shape}"
    assert tuple(vl.shape) == (1, 8, L, 128), f"Layer {li} V shape {vl.shape}"
    # Check prefix matches per-layer TargetRoPE bit-identically
    kh_ref, vh_ref = kv_dict[li]
    kp_ref = apply_rotary_pos_emb_torch(kh_ref, cos_f, sin_f, sign=+1.0).permute(1, 0, 2).unsqueeze(0)
    vp_ref = vh_ref.permute(1, 0, 2).unsqueeze(0)
    assert torch.equal(kl[:, :, :prefix_len, :], kp_ref[:, :, :prefix_len, :]), f"Layer {li} K prefix mismatch"
    assert torch.equal(vl[:, :, :prefix_len, :], vp_ref[:, :, :prefix_len, :]), f"Layer {li} V prefix mismatch"
    # Check seam tail matches seam_cache bit-identically
    sk, sv = bq3._get_cache_layer_kv(seam_cache, li)
    assert torch.equal(kl[:, :, prefix_len:, :], sk), f"Layer {li} K seam mismatch"
    assert torch.equal(vl[:, :, prefix_len:, :], sv), f"Layer {li} V seam mismatch"

print("SPOKE_ROPE_SPLICE_VERIFIED")
"""
    proc1 = subprocess.run(
        [sys.executable, "-c", verify_script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SPOKE_ROPE_SPLICE_VERIFIED" in proc1.stdout

    # 3b. Run CLI `--dry-run-cpu` without pre-setting TRITON_INTERPRET in env (tests auto-enable)
    env_no_triton_var = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env_no_triton_var["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(_BENCH_PATH),
            "--dry-run-cpu",
            "--lengths",
            "64",
            "--output-json",
            str(out_json),
        ],
        env=env_no_triton_var,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[PARITY]" in proc2.stdout
    assert "[DRYRUN]" in proc2.stdout
    assert out_json.exists()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["schema"] == "kvhawk.v235b_triton_mount_qwen3_32k/v1"
    assert report["mode"] == "dry_run_cpu"
    assert report["num_bands"] == 6
    assert report["all_parity_ok"] is True
    assert report["zero_synthetic_constants"] is True
    assert report["wire_compression_summary"]["native_bf16_bytes_per_tok"] == 147_456
    assert report["wire_compression_summary"]["kvlight_6band_3bit_bytes_per_tok"] == 2_400
    assert report["wire_compression_summary"]["compression_ratio_x"] == 61.44
    assert len(report["parity"]) == 2
    for prow in report["parity"]:
        assert prow["num_bands"] == 6
        assert prow["max_abs_diff_fp32"] < 1e-6
        assert prow["bit_exact_fp32"] is True
    assert len(report["rows"]) == 1
    row = report["rows"][0]
    assert row["context_len"] == 64
    assert row["spliced_dynamic_cache_shape"] == [36, 1, 8, 64, 128]
    assert row["kvlight_payload_bytes_per_tok"] == 2_400
    assert row["wire_compression_payload_x"] == 61.44
    # Zero synthetic constants: native CUDA timings must be None on CPU dry-run
    assert row["real_native_prefill_ms"] is None
    assert row["vs_native_gpu_x"] is None
    assert row["vs_native_total_x"] is None
    assert row["native_prefill_mode"] == "cpu_dry_run_not_measured"


# ---------------------------------------------------------------------------
# 4. AST & Static Checks
# ---------------------------------------------------------------------------


def test_ast_zero_top_level_torch_and_real_cuda_spec() -> None:
    for path in (_TRITON_MOUNT_PATH, _BENCH_PATH):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("torch", "triton", "transformers")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("torch", "triton", "transformers")

    bench_src = _BENCH_PATH.read_text(encoding="utf-8")
    assert "torch.cuda.Event(enable_timing=True)" in bench_src
    assert 'attn_implementation="sdpa"' in bench_src
    assert "Qwen/Qwen3-8B" in bench_src
    assert "(4096, 8192, 16384, 32768)" in bench_src
    assert "parse_kvlight_packed_buffers" in bench_src
    assert "unpack_kvlight_3bit_triton" in bench_src
    assert "GroupedBandPLSResidualSpoke" in bench_src
    assert "apply_rotary_pos_emb_torch" in bench_src
    assert "cpu_dry_run_formula" not in bench_src
