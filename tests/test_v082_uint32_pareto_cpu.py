"""CPU unit, TRITON_INTERPRET=1 v2 uint32 kernel parity, 2b/3b/4b/BF16 byte-accounting,
dry-run CPU, and JSON-vs-MD report parity tests for v0.8.2 Campaign #3a.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
REPORT_JSON = RESULTS_DIR / "v082_uint32_pareto_report.json"
REPORT_MD = RESULTS_DIR / "V082_UINT32_PARETO_REPORT.md"

if str(REPO_ROOT / "benchmarks" / "v082") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "v082"))

import eval_uint32_pareto as bench  # noqa: E402


def test_strict_zero_pytorch_meta_path_blocker_v082() -> None:
    """Importing `kvhawk`, `kvhawk.triton_dual_kv_attn`, and `eval_uint32_pareto`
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
sys.path.insert(0, {str(REPO_ROOT / "benchmarks" / "v082")!r})
import kvhawk
import kvhawk.triton_dual_kv_attn
import eval_uint32_pareto
for mod in BLOCKED:
    assert mod not in sys.modules, f"Unexpected GPU module loaded: {{mod}}"
print("ZERO_PYTORCH_V082_OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_PYTORCH_V082_OK" in proc.stdout


def test_bitwidth_2b_3b_4b_bf16_byte_accounting_all_3_archetypes() -> None:
    """Exact byte/token & compression ratios across 2b/3b/4b/BF16 for GQA, MLA, and Gemma-4 K==V."""
    # 1. Qwen2.5-Coder-7B (Pure GQA, 28L x 4H x 128D, K != V)
    q2 = bench.compute_bitwidth_bytes_per_token(archetype="gqa_dual_kv", bits=2, num_layers=28, num_kv_heads=4, head_dim=128)
    q3 = bench.compute_bitwidth_bytes_per_token(archetype="gqa_dual_kv", bits=3, num_layers=28, num_kv_heads=4, head_dim=128)
    q4 = bench.compute_bitwidth_bytes_per_token(archetype="gqa_dual_kv", bits=4, num_layers=28, num_kv_heads=4, head_dim=128)
    q16 = bench.compute_bitwidth_bytes_per_token(archetype="gqa_dual_kv", bits=16, num_layers=28, num_kv_heads=4, head_dim=128)
    assert q2["bytes_per_token"] == 7_616
    assert q3["bytes_per_token"] == 11_200
    assert q4["bytes_per_token"] == 14_784
    assert q16["bytes_per_token"] == 57_344
    assert q3["compression_vs_bf16"] == pytest.approx(5.12, abs=1e-4)
    assert q2["bytes_per_token"] < q3["bytes_per_token"] < q4["bytes_per_token"] < q16["bytes_per_token"]

    # 2. DeepSeek-V2-Lite (MLA, 27L x (512 + 64))
    m2 = bench.compute_bitwidth_bytes_per_token(archetype="mla", bits=2, num_layers=27, kv_lora_rank=512, qk_rope_head_dim=64, num_mha_heads=16)
    m3 = bench.compute_bitwidth_bytes_per_token(archetype="mla", bits=3, num_layers=27, kv_lora_rank=512, qk_rope_head_dim=64, num_mha_heads=16)
    m4 = bench.compute_bitwidth_bytes_per_token(archetype="mla", bits=4, num_layers=27, kv_lora_rank=512, qk_rope_head_dim=64, num_mha_heads=16)
    m16 = bench.compute_bitwidth_bytes_per_token(archetype="mla", bits=16, num_layers=27, kv_lora_rank=512, qk_rope_head_dim=64, num_mha_heads=16)
    assert m2["bytes_per_token"] == 3_996
    assert m3["bytes_per_token"] == 5_940
    assert m4["bytes_per_token"] == 7_884
    assert m16["bytes_per_token"] == 31_104
    assert m3["compression_vs_bf16"] == pytest.approx(5.2364, abs=1e-3)
    assert m3["compression_vs_bf16_mha"] == pytest.approx(46.5455, abs=1e-3)

    # 3. Gemma-4-26B-A4B (Hybrid K==V, 5/30 global layers x 2H x 512D)
    g2 = bench.compute_bitwidth_bytes_per_token(archetype="gemma4_hybrid_keqv", bits=2, num_layers=30, num_kv_heads=2, head_dim=512, num_global_layers=5)
    g3 = bench.compute_bitwidth_bytes_per_token(archetype="gemma4_hybrid_keqv", bits=3, num_layers=30, num_kv_heads=2, head_dim=512, num_global_layers=5)
    g4 = bench.compute_bitwidth_bytes_per_token(archetype="gemma4_hybrid_keqv", bits=4, num_layers=30, num_kv_heads=2, head_dim=512, num_global_layers=5)
    assert g2["bytes_per_token"] == 1_300
    assert g3["bytes_per_token"] == 1_940
    assert g4["bytes_per_token"] == 2_580
    assert g3["compression_vs_dual_bf16"] == pytest.approx(10.5567, abs=1e-3)


def test_triton_interpret_u32_kernel_parity_batched_and_kbias() -> None:
    """Verify v2 `dual_kv_decode_u32_triton` under `TRITON_INTERPRET=1` (`cos >= 0.9999`)
    for both `B=1` and `B=4`, with and without Qwen2.5 `k_proj.bias` (`|b|~100`) + `v_proj.bias`,
    plus `PreallocDualKV3BitCache(packing='uint32')` exact byte footprint (48 B/vec).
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
    dual_kv_decode_reference_pytorch,
    dual_kv_decode_u32_triton,
    encode_dual_kv_u32_planes_torch,
    pack_3bit_u32_planes_torch,
    repack_u8_to_u32_planes_torch,
    unpack_3bit_u32_planes_torch,
)

torch.manual_seed(2026)
H_q, H_kv, D, K_len = 28, 4, 128, 128
codec = DualKV3BitCodec(D, num_layers=2, base_seed=77)

# Bit-exact round-trip & 48 B/vec check
idx_raw = torch.randint(0, 8, (1, H_kv, K_len, D), dtype=torch.uint8)
p_u32 = pack_3bit_u32_planes_torch(idx_raw)
assert p_u32.shape == (1, H_kv, 3, D // 32, K_len)
assert p_u32.element_size() * 3 * (D // 32) == 48
assert torch.equal(unpack_3bit_u32_planes_torch(p_u32), idx_raw)

q = torch.randn(1, H_q, 1, D)
k_raw = torch.randn(1, H_kv, K_len, D)
v_raw = torch.randn(1, H_kv, K_len, D)
k_u8, kn = codec.encode_torch(k_raw, layer_idx=0, kind="k")
v_u8, vn = codec.encode_torch(v_raw, layer_idx=0, kind="v")
k_p, _ = encode_dual_kv_u32_planes_torch(k_raw, codec, layer_idx=0, kind="k")
v_p, _ = encode_dual_kv_u32_planes_torch(v_raw, codec, layer_idx=0, kind="v")
assert torch.equal(k_p, repack_u8_to_u32_planes_torch(k_u8))

# 1. No-bias B=1
o1, lse1 = dual_kv_decode_u32_triton(
    q, k_p, kn, v_p, vn, codec, layer_idx=0, num_splits=4, block_n=32, use_bf16_dot=False, return_lse=True
)
r1, rlse1 = dual_kv_decode_reference_pytorch(
    q, k_u8, kn, v_u8, vn, codec, layer_idx=0, return_lse=True
)
c1 = F.cosine_similarity(o1.reshape(-1), r1.reshape(-1), dim=0).item()
d1 = (o1 - r1).abs().max().item()
assert c1 >= 0.9999 and d1 < 1e-3, f"No-bias failed: c1={{c1}}, d1={{d1}}"

# 2. Qwen2.5-scale k_bias (|b|~100) + v_bias + pos_offset=37
k_bias = torch.randn(H_kv, D) * 50.0
v_bias = torch.randn(H_kv, D) * 2.0
inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, D // 2, dtype=torch.float32) * 2.0 / D))
o2, lse2 = dual_kv_decode_u32_triton(
    q, k_p, kn, v_p, vn, codec, layer_idx=0,
    k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=37,
    num_splits=4, block_n=32, use_bf16_dot=False, return_lse=True,
)
r2, rlse2 = dual_kv_decode_reference_pytorch(
    q, k_u8, kn, v_u8, vn, codec, layer_idx=0,
    k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=37, return_lse=True,
)
c2 = F.cosine_similarity(o2.reshape(-1), r2.reshape(-1), dim=0).item()
d2 = (o2 - r2).abs().max().item()
assert c2 >= 0.9999 and d2 < 1e-3, f"With-bias failed: c2={{c2}}, d2={{d2}}"

# 3. Batched B=4 with k_bias
B = 4
qb = torch.randn(B, H_q, 1, D)
kb_raw = torch.randn(B, H_kv, 64, D)
vb_raw = torch.randn(B, H_kv, 64, D)
kpb, knb = encode_dual_kv_u32_planes_torch(kb_raw, codec, layer_idx=0, kind="k")
vpb, vnb = encode_dual_kv_u32_planes_torch(vb_raw, codec, layer_idx=0, kind="v")
ob, _ = dual_kv_decode_u32_triton(
    qb, kpb, knb, vpb, vnb, codec, layer_idx=0,
    k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=13,
    num_splits=2, block_n=32, use_bf16_dot=False, return_lse=True,
)
for bi in range(B):
    ku8_i, kn_i = codec.encode_torch(kb_raw[bi:bi+1], layer_idx=0, kind="k")
    vu8_i, vn_i = codec.encode_torch(vb_raw[bi:bi+1], layer_idx=0, kind="v")
    ri, _ = dual_kv_decode_reference_pytorch(
        qb[bi:bi+1], ku8_i, kn_i, vu8_i, vn_i, codec, layer_idx=0,
        k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=13, return_lse=True,
    )
    cb = F.cosine_similarity(ob[bi:bi+1].reshape(-1), ri.reshape(-1), dim=0).item()
    assert cb >= 0.9999, f"Batch {{bi}} failed: cb={{cb}}"

# 4. PreallocDualKV3BitCache(packing="uint32")
geom = DualKVGeometry(model_id="test", num_layers=2, num_kv_heads=H_kv, head_dim=D)
cache = PreallocDualKV3BitCache(geom, device="cpu", max_3bit_seq_len=64, bf16_live_cap=32, packing="uint32", k_biases=[k_bias, None], v_biases=[v_bias, None], inv_freq=inv_freq)
cache.append_3bit_post_rope(0, torch.randn(1, H_kv, 32, D), torch.randn(1, H_kv, 32, D), pos_start=0)
ki, kn_v, vi, vn_v = cache.get_3bit_views(0)
assert ki.shape == (1, H_kv, 3, D // 32, 32) and ki.dtype == torch.int32
assert cache.active_bytes_breakdown()["paged_compression_ratio"] == 5.12
print(f"V082_U32_INTERPRET_OK c1={{c1:.6f}} c2={{c2:.6f}}")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TRITON_INTERPRET u32 test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "V082_U32_INTERPRET_OK" in proc.stdout


def test_dry_run_cpu_mode_v082() -> None:
    """Zero-PyTorch `--dry-run-cpu` mode runs cleanly and validates N=20 plan + 5.12x scaling."""
    res = bench.run_dry_run_cpu(REPO_ROOT)
    assert res["schema"] == bench.BENCHMARK_SCHEMA
    assert res["all_checks_passed"] is True
    assert res["plan_summary"]["n_questions"] == 20
    assert res["plan_summary"]["n_segments"] == 8
    assert len(res["vram_scaling"]) == 16


def test_v082_report_json_md_parity() -> None:
    """Verify `results/v082_uint32_pareto_report.json` and `results/V082_UINT32_PARETO_REPORT.md` parity."""
    if not REPORT_JSON.exists() or not REPORT_MD.exists():
        pytest.skip("Live GPU v0.8.2 Pareto report not yet generated")
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")

    assert data["schema"] == bench.BENCHMARK_SCHEMA
    assert data["mode"] == "live_gpu"
    assert data["microbenchmark"]["parity_all_passed"] is True
    assert len(data["microbenchmark"]["scaling_matrix"]) == 16
    for row in data["microbenchmark"]["scaling_matrix"]:
        assert row["active_kv_vram_ratio"] == pytest.approx(5.12, abs=0.05)
        assert f"{row['v2_u32_kbias_ms']:.4f} ms" in md

    e2e = data["qwen25_e2e"]
    assert f"{e2e['bf16_baseline']['mean_decode_tok_s']:.2f} tok/s" in md
    assert f"{e2e['v2_u32_cudagraph']['mean_decode_tok_s']:.2f} tok/s" in md

    pareto = data["pareto_frontier"]
    assert pareto["n_questions"] == 20
    assert len(pareto["archetypes"]) >= 2
    for arch_key, arch_data in pareto["archetypes"].items():
        assert arch_key in md
        assert len(arch_data["cells"]) == 12  # 4 bit-widths x 3 seam modes
        for cell in arch_data["cells"]:
            assert f"{cell['graded_correct']}/{cell['n_questions']}" in md
