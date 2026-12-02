"""CPU unit, TRITON_INTERPRET=1 kernel parity, VRAM accounting & report-parity tests
for v0.8.0 Rung 4 Fused Split-K Triton 3-Bit Dual-KV (`K != V`) Decode Kernel.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kvhawk.dual_kv_paging import DualKV3BitCodec, DualKVGeometry
from kvhawk.triton_dual_kv_attn import compute_dual_kv_active_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
REPORT_JSON = RESULTS_DIR / "v080_fused_dual_kv_report.json"
REPORT_MD = RESULTS_DIR / "V080_FUSED_DUAL_KV_REPORT.md"

if str(REPO_ROOT / "benchmarks" / "v080") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "v080"))

import eval_fused_dual_kv_l4 as bench  # noqa: E402


def test_strict_zero_pytorch_meta_path_blocker() -> None:
    """Importing `kvhawk`, `kvhawk.triton_dual_kv_attn`, and `eval_fused_dual_kv_l4`
    must import ZERO `torch`, `triton`, or `transformers` at module level.
    """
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
sys.path.insert(0, {str(REPO_ROOT / "benchmarks" / "v080")!r})
import kvhawk
import kvhawk.triton_dual_kv_attn
import eval_fused_dual_kv_l4
for mod in BLOCKED:
    assert mod not in sys.modules, f"Unexpected GPU module loaded: {{mod}}"
print("ZERO_PYTORCH_V080_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_PYTORCH_V080_OK" in proc.stdout


@pytest.mark.parametrize("ctx", [8_192, 16_384, 32_768, 65_536])
def test_active_vram_byte_accounting_512x(ctx: int) -> None:
    """Exact active KV VRAM accounting across 8K-64K proves 5.12x cut (11,200 vs 57,344 B/tok)."""
    info = compute_dual_kv_active_bytes(
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        paged_3bit_tokens=ctx,
        bf16_live_tokens=0,
    )
    assert info["bytes_per_token_3bit"] == 11_200
    assert info["bytes_per_token_bf16"] == 57_344
    assert info["paged_3bit_bytes"] == ctx * 11_200
    assert info["equivalent_bf16_bytes"] == ctx * 57_344
    assert info["paged_compression_ratio"] == pytest.approx(5.12, abs=1e-6)
    assert info["total_compression_ratio"] == pytest.approx(5.12, abs=1e-6)


def test_active_vram_hybrid_3bit_plus_bf16_live() -> None:
    """Hybrid 16K 3-bit paged + 512 BF16 live tail accounting is exact."""
    info = compute_dual_kv_active_bytes(
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        paged_3bit_tokens=16_384,
        bf16_live_tokens=512,
    )
    assert info["total_tokens"] == 16_896
    assert info["paged_compression_ratio"] == pytest.approx(5.12, abs=1e-6)
    assert info["total_active_bytes"] == 16_384 * 11_200 + 512 * 57_344
    assert 4.4 < info["total_compression_ratio"] < 4.6


def test_triton_interpret_kernel_parity_no_bias_and_with_kbias() -> None:
    """Run `dual_kv_decode_pure3b_triton` under `TRITON_INTERPRET=1` and verify
    `max_abs_diff < 1e-3`, `cos >= 0.9999`, and `lse_diff < 1e-3` vs PyTorch FP32 reference
    both without bias and with Qwen2.5-scale `k_proj.bias` (`|b| ~ 100`) + `v_proj.bias`.
    """
    script = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import sys
sys.path.insert(0, {str(REPO_ROOT / "src")!r})

import torch
import torch.nn.functional as F
from kvhawk.dual_kv_paging import DualKV3BitCodec, DualKVGeometry
from kvhawk.triton_dual_kv_attn import (
    PreallocDualKV3BitCache,
    dual_kv_decode_pure3b_triton,
    dual_kv_decode_reference_pytorch,
    merge_two_pool_lse,
    _bf16_live_attention_lse,
)

torch.manual_seed(123)
H_q, H_kv, D, K_len = 28, 4, 128, 128
codec = DualKV3BitCodec(D, num_layers=2, base_seed=77)
q = torch.randn(1, H_q, 1, D)
k_raw = torch.randn(1, H_kv, K_len, D)
v_raw = torch.randn(1, H_kv, K_len, D)
k_idx, k_norm = codec.encode_torch(k_raw, layer_idx=0, kind="k")
v_idx, v_norm = codec.encode_torch(v_raw, layer_idx=0, kind="v")

# 1. No bias
o1, lse1 = dual_kv_decode_pure3b_triton(
    q, k_idx, k_norm, v_idx, v_norm, codec, layer_idx=0,
    num_splits=4, block_n=32, use_bf16_dot=False, return_lse=True,
)
r1, rlse1 = dual_kv_decode_reference_pytorch(
    q, k_idx, k_norm, v_idx, v_norm, codec, layer_idx=0, return_lse=True,
)
d1 = (o1 - r1).abs().max().item()
c1 = F.cosine_similarity(o1.reshape(-1), r1.reshape(-1), dim=0).item()
ld1 = (lse1 - rlse1).abs().max().item()
assert d1 < 1e-3 and c1 >= 0.9999 and ld1 < 1e-3, f"No-bias failed: d={{d1}}, c={{c1}}, ld={{ld1}}"

# 2. Huge Qwen2.5-style k_proj.bias (|b|~100) + v_proj.bias + pos_offset=37
k_bias = torch.randn(H_kv, D) * 50.0
v_bias = torch.randn(H_kv, D) * 2.0
inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, D // 2, dtype=torch.float32) * 2.0 / D))
o2, lse2 = dual_kv_decode_pure3b_triton(
    q, k_idx, k_norm, v_idx, v_norm, codec, layer_idx=0,
    k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=37,
    num_splits=4, block_n=32, use_bf16_dot=False, return_lse=True,
)
r2, rlse2 = dual_kv_decode_reference_pytorch(
    q, k_idx, k_norm, v_idx, v_norm, codec, layer_idx=0,
    k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=37, return_lse=True,
)
d2 = (o2 - r2).abs().max().item()
c2 = F.cosine_similarity(o2.reshape(-1), r2.reshape(-1), dim=0).item()
ld2 = (lse2 - rlse2).abs().max().item()
assert d2 < 1e-3 and c2 >= 0.9999 and ld2 < 1e-3, f"With-bias failed: d={{d2}}, c={{c2}}, ld={{ld2}}"

# 3. Two-pool LSE merge + PreallocDualKV3BitCache snapshot/restore
geom = DualKVGeometry(model_id="test", num_layers=2, num_kv_heads=H_kv, head_dim=D)
cache = PreallocDualKV3BitCache(geom, device="cpu", max_3bit_seq_len=64, bf16_live_cap=32, k_biases=[k_bias, None], v_biases=[v_bias, None], inv_freq=inv_freq)
cache.append_bf16_live(0, torch.randn(1, H_kv, 8, D), torch.randn(1, H_kv, 8, D))
cache.append_3bit_post_rope(0, torch.randn(1, H_kv, 32, D), torch.randn(1, H_kv, 32, D), pos_start=8)
snap = cache.snapshot_live_state()
cache.append_bf16_live(0, torch.randn(1, H_kv, 4, D), torch.randn(1, H_kv, 4, D))
assert cache.get_seq_length(0) == 44
cache.restore_live_state(snap)
assert cache.get_seq_length(0) == 40
lk, lv = cache.get_bf16_live_views(0)
o_live, lse_live = _bf16_live_attention_lse(q, lk, lv, scale=D**-0.5, causal_from_end=False)
merged = merge_two_pool_lse(o_live, lse_live, o2, lse2, torch.float32)
assert merged.shape == (1, H_q, 1, D) and torch.isfinite(merged).all()
print(f"TRITON_INTERPRET_OK d1={{d1:.2e}} c1={{c1:.6f}} d2={{d2:.2e}} c2={{c2:.6f}}")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TRITON_INTERPRET test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TRITON_INTERPRET_OK" in proc.stdout


def test_benchmark_dry_run_cpu() -> None:
    """Zero-PyTorch `--dry-run-cpu` mode runs cleanly and validates 5.12x scaling."""
    res = bench.run_dry_run_cpu(REPO_ROOT)
    assert res["schema"] == bench.BENCHMARK_SCHEMA
    assert res["all_checks_passed"] is True
    assert res["plan_summary"]["n_questions"] == 4
    assert len(res["vram_scaling_8k_64k"]) == 4


def test_v080_report_json_md_parity() -> None:
    """Verify `results/v080_fused_dual_kv_report.json` and `results/V080_FUSED_DUAL_KV_REPORT.md` parity."""
    if not REPORT_JSON.exists() or not REPORT_MD.exists():
        pytest.skip("Live GPU report not yet generated")
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")

    assert data["schema"] == bench.BENCHMARK_SCHEMA
    assert data["mode"] == "live_gpu"
    assert data["microbenchmark"]["parity_all_passed"] is True
    for row in data["microbenchmark"]["context_scaling"]:
        assert row["active_kv_vram_ratio"] == pytest.approx(5.12, abs=0.05)
        assert f"{row['context_tokens']:,}" in md

    summ = data["qwen25_e2e"]["summary"]
    assert f"{summ['first_token_matches']}/{summ['n_questions']}" in md
    assert f"{summ['fused_graded_correct']}/{summ['n_questions']}" in md
    assert f"{summ['active_kv_vram_ratio']:.2f}x" in md
    assert f"{summ['mean_logit_cosine']:.6f}" in md
