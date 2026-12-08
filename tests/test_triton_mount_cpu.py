"""CPU tests (`0 CU`) for `kvhawk.light.triton_mount` and `benchmarks/v228/bench_triton_mount_modal.py`.

Strictly verifies:
  1. `ZERO_TORCH_OK` import purity (`"torch" not in sys.modules` and `"triton" not in sys.modules`)
     before, during, and after CPU/NumPy fallback execution.
  2. Bit-exact parity (`max_abs_diff == 0.0` in `fp32`) against `KVLightPayload.unpack_to_float()`
     across 3-band and 8-band payloads, arbitrary `num_slots` (including `0`, `1`, `7`, `17`,
     `131`, `513` non-multiples of 8), and non-power-of-2 `head_dim=24`.
  3. Live `@triton.jit` kernel (`_kvlight_unpack_3bit_kernel`) execution under `TRITON_INTERPRET=1`
     (in an isolated subprocess so the pytest process stays `ZERO_TORCH_OK`), verifying
     `fp32` bit-exactness, `bf16`/`fp16` contiguous outputs, and `mount_kvlight_bytes_fast`
     with a `CrossBandResidualMLPSpoke`.
  4. AST/syntax validation of `src/kvhawk/light/triton_mount.py` and
     `benchmarks/v228/bench_triton_mount_modal.py`.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRITON_MOUNT_PATH = _REPO_ROOT / "src" / "kvhawk" / "light" / "triton_mount.py"
_MODAL_BENCH_PATH = _REPO_ROOT / "benchmarks" / "v228" / "bench_triton_mount_modal.py"

# Record pre-import torch/triton state (isolated subprocess test enforces strict ZERO_TORCH_OK even in mixed runs)
_TORCH_BEFORE_IMPORT = "torch" in sys.modules
_TRITON_BEFORE_IMPORT = "triton" in sys.modules

from kvhawk.light.fit_spoke import SpokeFitConfig, SpokeFitter  # noqa: E402
from kvhawk.light.spec import (  # noqa: E402
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    KNOWN_MODEL_BAND_PROFILES,
    KVLightHeader,
    KVLightPayload,
    pack_unit_sphere_3bit,
    unpack_unit_sphere_3bit,
)
from kvhawk.light.triton_mount import (  # noqa: E402
    KVLightMountResult,
    mount_kvlight_bytes_fast,
    unpack_kvlight_3bit_cpu,
    unpack_kvlight_3bit_triton,
    unpack_kvlight_payload_cpu,
)

if not _TORCH_BEFORE_IMPORT:
    assert "torch" not in sys.modules, "importing kvhawk.light.triton_mount eagerly imported torch"
if not _TRITON_BEFORE_IMPORT:
    assert "triton" not in sys.modules, "importing kvhawk.light.triton_mount eagerly imported triton"


def _make_payload(num_bands: int, num_slots: int, seed: int, *, band_indices: tuple[int, ...] | None = None) -> KVLightPayload:
    rng = np.random.default_rng(seed)
    b_idx = band_indices if band_indices is not None else tuple(range(num_bands))
    k_mean = rng.standard_normal((num_bands, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.45
    v_mean = rng.standard_normal((num_bands, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.35
    scale = np.exp(rng.uniform(-0.6, 0.6, size=(num_bands, num_slots, CANONICAL_NUM_HEADS, 1))).astype(np.float32)
    k = k_mean + rng.standard_normal((num_bands, num_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * scale
    v = v_mean + rng.standard_normal((num_bands, num_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * scale
    hdr = KVLightHeader(
        global_band_indices=b_idx,
        num_slots=num_slots,
        local_seam_tokens=48,
        pooling_mode="last_subword",
    )
    return KVLightPayload.pack_from_float(k, v, hdr, seam_text_utf8=b"seam tail utf8")


# ---------------------------------------------------------------------------
# 1. Strict ZERO_TORCH_OK Import & Fallback Purity
# ---------------------------------------------------------------------------


def test_zero_torch_ok_import_and_cpu_fallback_purity() -> None:
    torch_before = "torch" in sys.modules
    triton_before = "triton" in sys.modules

    pl = _make_payload(3, 17, seed=11)
    k_cpu, v_cpu = unpack_kvlight_payload_cpu(pl)
    k_tri_fb, v_tri_fb = unpack_kvlight_3bit_triton(
        pl.k_packed_3bit,
        pl.k_log_gain_fp16,
        pl.k_mean_offset_fp16,
        pl.v_packed_3bit,
        pl.v_log_gain_fp16,
        pl.v_mean_offset_fp16,
        use_triton=False,
    )
    res = mount_kvlight_bytes_fast(pl.to_bytes(), spoke=None, device="cpu", use_triton=False)
    assert isinstance(res, KVLightMountResult)
    assert res.backend == "numpy_fallback"
    assert k_cpu.shape == (3, 17, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)
    assert np.array_equal(k_cpu, k_tri_fb)
    assert np.array_equal(v_cpu, v_tri_fb)

    if not torch_before:
        assert "torch" not in sys.modules
    if not triton_before:
        assert "triton" not in sys.modules


def test_zero_torch_ok_fresh_subprocess() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, numpy as np; "
                "import kvhawk.light as kl; "
                "import kvhawk.light.triton_mount as tm; "
                "assert 'torch' not in sys.modules, 'torch imported at module import!'; "
                "assert 'triton' not in sys.modules, 'triton imported at module import!'; "
                "rng = np.random.default_rng(11); "
                "k = rng.standard_normal((3, 17, 4, 128)).astype(np.float32); "
                "v = rng.standard_normal((3, 17, 4, 128)).astype(np.float32); "
                "hdr = kl.KVLightHeader(global_band_indices=(4, 9, 14), num_slots=17, local_seam_tokens=48); "
                "pl = kl.KVLightPayload.pack_from_float(k, v, hdr); "
                "res = tm.mount_kvlight_bytes_fast(pl.to_bytes(), spoke=None, device='cpu', use_triton=False); "
                "assert res.backend == 'numpy_fallback'; "
                "assert 'torch' not in sys.modules, 'torch imported during CPU mount!'; "
                "assert 'triton' not in sys.modules, 'triton imported during CPU mount!'; "
                "print('SUBPROC_ZERO_TORCH_OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SUBPROC_ZERO_TORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Bit-Exact Parity vs KVLightPayload.unpack_to_float() (Multiple Shapes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_bands", "num_slots", "band_indices"),
    [
        (3, 0, KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"].global_band_indices),
        (3, 1, KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"].global_band_indices),
        (3, 7, KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"].global_band_indices),
        (3, 17, KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"].global_band_indices),
        (3, 131, KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"].global_band_indices),
        (8, 23, KNOWN_MODEL_BAND_PROFILES["inkling-2-mini"].global_band_indices),
        (8, 513, KNOWN_MODEL_BAND_PROFILES["inkling-2-mini"].global_band_indices),
    ],
)
def test_cpu_unpack_bit_exact_parity_across_shapes(
    num_bands: int,
    num_slots: int,
    band_indices: tuple[int, ...],
) -> None:
    pl = _make_payload(num_bands, num_slots, seed=100 + num_bands * 1000 + num_slots, band_indices=band_indices)
    raw = pl.to_bytes()
    restored = KVLightPayload.from_bytes(raw)
    k_ref, v_ref = restored.unpack_to_float()

    k_cpu, v_cpu = unpack_kvlight_payload_cpu(restored)
    k_fb, v_fb = unpack_kvlight_3bit_triton(
        restored.k_packed_3bit,
        restored.k_log_gain_fp16,
        restored.k_mean_offset_fp16,
        restored.v_packed_3bit,
        restored.v_log_gain_fp16,
        restored.v_mean_offset_fp16,
        use_triton=False,
    )

    assert k_cpu.dtype == np.float32 and v_cpu.dtype == np.float32
    assert k_cpu.flags["C_CONTIGUOUS"] and v_cpu.flags["C_CONTIGUOUS"]
    assert np.array_equal(k_cpu, k_ref)
    assert np.array_equal(v_cpu, v_ref)
    assert np.array_equal(k_fb, k_ref)
    assert np.array_equal(v_fb, v_ref)

    mount_res = mount_kvlight_bytes_fast(raw, spoke=None, device="cpu", use_triton=False)
    assert mount_res.seam_text_utf8 == b"seam tail utf8"
    assert mount_res.header.num_slots == num_slots
    assert len(mount_res.canonical_bands) == num_bands
    for b_i in range(num_bands):
        kb, vb = mount_res.canonical_bands[b_i]
        assert np.array_equal(kb, k_ref[b_i])
        assert np.array_equal(vb, v_ref[b_i])


def test_non_canonical_head_dim_and_kvkey_package_mount() -> None:
    rng = np.random.default_rng(77)
    # Non-power-of-2 head_dim=24 (multiple of 8)
    b_g, s_len, h_c, d_c = 2, 19, 4, 24
    kx = rng.standard_normal((b_g, s_len, h_c, d_c)).astype(np.float32)
    vx = rng.standard_normal((b_g, s_len, h_c, d_c)).astype(np.float32)
    kp, klg, kmu = pack_unit_sphere_3bit(kx)
    vp, vlg, vmu = pack_unit_sphere_3bit(vx)
    k_ref = unpack_unit_sphere_3bit(kp, klg, kmu, head_dim=d_c)
    v_ref = unpack_unit_sphere_3bit(vp, vlg, vmu, head_dim=d_c)
    k_got, v_got = unpack_kvlight_3bit_cpu(kp, klg, kmu, vp, vlg, vmu, head_dim=d_c)
    assert np.array_equal(k_got, k_ref)
    assert np.array_equal(v_got, v_ref)

    # End-to-end CPU mount with KVKeyAdapterPackage (ZERO_TORCH_OK)
    n_slots = 64
    pl = _make_payload(3, n_slots, seed=88, band_indices=(4, 9, 14))
    can_k = {b: rng.standard_normal((n_slots, 4, 128)).astype(np.float32) for b in range(3)}
    can_v = {b: rng.standard_normal((n_slots, 4, 128)).astype(np.float32) for b in range(3)}
    nat_k = {b: rng.standard_normal((n_slots, 2, 64)).astype(np.float32) for b in range(3)}
    nat_v = {b: rng.standard_normal((n_slots, 2, 64)).astype(np.float32) for b in range(3)}
    fitter = SpokeFitter(SpokeFitConfig(ridge_lambda=1e-2))
    pkg = fitter.fit_model_package(
        model_id="test-cpu-mount",
        tokenizer_id="gemma4",
        rope_mode="partial",
        rope_base=1_000_000.0,
        rope_rotary_dim=64,
        global_band_indices=(4, 9, 14),
        canonical_bands_k=can_k,
        canonical_bands_v=can_v,
        native_bands_k=nat_k,
        native_bands_v=nat_v,
    )
    torch_before = "torch" in sys.modules
    res = mount_kvlight_bytes_fast(pl.to_bytes(), spoke=pkg, device="cpu", use_triton=False)
    assert res.backend == "numpy_fallback"
    assert set(res.mounted_kv.keys()) == {4, 9, 14}
    for phys_l in (4, 9, 14):
        kh, vh = res.mounted_kv[phys_l]
        assert kh.shape == (n_slots, 2, 64)
        assert vh.shape == (n_slots, 2, 64)
    if not torch_before:
        assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 3. Live `@triton.jit` Kernel Parity Under `TRITON_INTERPRET=1` (Isolated Subprocess)
# ---------------------------------------------------------------------------


def test_triton_kernel_interpret_bit_exact_and_mount() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    env["TRITON_INTERPRET"] = "1"
    script = """
import numpy as np
import torch
from kvhawk.light.spec import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    KNOWN_MODEL_BAND_PROFILES,
    KVLightHeader,
    KVLightPayload,
    pack_unit_sphere_3bit,
    unpack_unit_sphere_3bit,
)
from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke
from kvhawk.light.triton_mount import (
    mount_kvlight_bytes_fast,
    unpack_kvlight_3bit_triton,
    unpack_kvlight_payload_triton,
)

rng = np.random.default_rng(2026)

# 1. 3-band & 8-band non-multiple-of-8 slots + empty slot edge case
for n_bands, n_slots, b_idx in (
    (3, 0, KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"].global_band_indices),
    (3, 17, KNOWN_MODEL_BAND_PROFILES["gemma-4-e2b"].global_band_indices),
    (8, 23, KNOWN_MODEL_BAND_PROFILES["inkling-2-mini"].global_band_indices),
):
    k = rng.standard_normal((n_bands, n_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32)
    v = rng.standard_normal((n_bands, n_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32)
    hdr = KVLightHeader(global_band_indices=b_idx, num_slots=n_slots)
    pl = KVLightPayload.pack_from_float(k, v, hdr, seam_text_utf8=b"interpret seam")
    k_ref, v_ref = pl.unpack_to_float()

    k_tri, v_tri = unpack_kvlight_payload_triton(pl, out_dtype=torch.float32, device="cpu", use_triton=True)
    assert k_tri.is_contiguous() and v_tri.is_contiguous()
    assert k_tri.dtype == torch.float32 and v_tri.dtype == torch.float32
    k_diff = float(np.max(np.abs(k_tri.numpy() - k_ref))) if n_slots > 0 else 0.0
    v_diff = float(np.max(np.abs(v_tri.numpy() - v_ref))) if n_slots > 0 else 0.0
    assert k_diff == 0.0 and v_diff == 0.0, f"TRITON_INTERPRET fp32 diff: k={k_diff}, v={v_diff}"

    # Verify bf16 and fp16 contiguous outputs
    for dt, rtol, atol in ((torch.bfloat16, 2e-2, 2e-2), (torch.float16, 2e-3, 2e-3)):
        k_dt, v_dt = unpack_kvlight_payload_triton(pl, out_dtype=dt, device="cpu", use_triton=True)
        assert k_dt.is_contiguous() and v_dt.is_contiguous()
        assert k_dt.dtype == dt and v_dt.dtype == dt
        if n_slots > 0:
            np.testing.assert_allclose(k_dt.float().numpy(), k_ref, rtol=rtol, atol=atol)
            np.testing.assert_allclose(v_dt.float().numpy(), v_ref, rtol=rtol, atol=atol)

# 2. Non-power-of-2 head_dim=24 + non-contiguous strided inputs
kx = rng.standard_normal((2, 19, 4, 24)).astype(np.float32)
vx = rng.standard_normal((2, 19, 4, 24)).astype(np.float32)
kp, klg, kmu = pack_unit_sphere_3bit(kx)
vp, vlg, vmu = pack_unit_sphere_3bit(vx)
k_ref24 = unpack_unit_sphere_3bit(kp, klg, kmu, head_dim=24)
v_ref24 = unpack_unit_sphere_3bit(vp, vlg, vmu, head_dim=24)
# Create sliced non-contiguous views along S
kp_big = torch.zeros((2, 32, 4, 9), dtype=torch.uint8)
kp_big[:, :19] = torch.from_numpy(kp)
vp_big = torch.zeros((2, 32, 4, 9), dtype=torch.uint8)
vp_big[:, :19] = torch.from_numpy(vp)
k_t24, v_t24 = unpack_kvlight_3bit_triton(
    kp_big[:, :19],
    torch.from_numpy(klg),
    torch.from_numpy(kmu),
    vp_big[:, :19],
    torch.from_numpy(vlg),
    torch.from_numpy(vmu),
    head_dim=24,
    out_dtype=torch.float32,
    device="cpu",
    use_triton=True,
)
assert float(np.max(np.abs(k_t24.numpy() - k_ref24))) == 0.0
assert float(np.max(np.abs(v_t24.numpy() - v_ref24))) == 0.0

# 3. End-to-end mount_kvlight_bytes_fast with CrossBandResidualMLPSpoke
pl_e2b = KVLightPayload.pack_from_float(
    rng.standard_normal((3, 19, 4, 128)).astype(np.float32),
    rng.standard_normal((3, 19, 4, 128)).astype(np.float32),
    KVLightHeader(global_band_indices=(4, 9, 14), num_slots=19),
    seam_text_utf8=b"e2b seam",
)
spoke_cfg = CrossBandMLPSpokeConfig(
    model_id="gemma-4-e2b",
    global_layer_indices=(4, 9, 14),
    band_to_write_layer={0: 4, 1: 9, 2: 14},
    layer_to_read_band={4: 0, 9: 1, 14: 2},
    num_kv_heads=1,
    head_dim=512,
)
spoke = CrossBandResidualMLPSpoke(spoke_cfg).eval()
res = mount_kvlight_bytes_fast(pl_e2b.to_bytes(), spoke=spoke, device="cpu", out_dtype=torch.bfloat16, use_triton=True)
assert res.backend == "triton_interpret"
assert set(res.mounted_kv.keys()) == {4, 9, 14}
for phys_l in (4, 9, 14):
    kh, vh = res.mounted_kv[phys_l]
    assert kh.shape == (19, 1, 512) and vh.shape == (19, 1, 512)
print("TRITON_INTERPRET_PARITY_AND_MOUNT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TRITON_INTERPRET_PARITY_AND_MOUNT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. AST & Syntax Validation of Triton Kernel + Modal Benchmark Script
# ---------------------------------------------------------------------------


def test_triton_mount_and_modal_bench_ast_validation() -> None:
    mount_src = _TRITON_MOUNT_PATH.read_text(encoding="utf-8")
    mount_tree = ast.parse(mount_src, filename=str(_TRITON_MOUNT_PATH))

    # Verify ZERO top-level torch/triton imports
    for node in mount_tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                assert root_pkg not in ("torch", "triton"), f"Forbidden top-level import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            assert root_pkg not in ("torch", "triton"), f"Forbidden top-level from-import {node.module}"

    func_names = {n.name for n in ast.walk(mount_tree) if isinstance(n, ast.FunctionDef)}
    assert "_kvlight_unpack_3bit_kernel" in func_names
    assert "_unpack_kvlight_side" in func_names
    assert "unpack_kvlight_3bit_triton" in func_names
    assert "mount_kvlight_bytes_fast" in func_names

    # Verify @triton.jit decorator on _kvlight_unpack_3bit_kernel
    kernel_defs = [
        n for n in ast.walk(mount_tree) if isinstance(n, ast.FunctionDef) and n.name == "_kvlight_unpack_3bit_kernel"
    ]
    assert len(kernel_defs) == 1
    dec_dumps = [ast.dump(d) for d in kernel_defs[0].decorator_list]
    assert any("triton" in d and "jit" in d for d in dec_dumps), f"Missing @triton.jit decorator: {dec_dumps}"

    # Verify Modal benchmark script syntax, A100-40GB target, and entrypoints
    bench_src = _MODAL_BENCH_PATH.read_text(encoding="utf-8")
    bench_tree = ast.parse(bench_src, filename=str(_MODAL_BENCH_PATH))
    bench_funcs = {n.name for n in ast.walk(bench_tree) if isinstance(n, ast.FunctionDef)}
    assert "verify_parity" in bench_funcs
    assert "run_ttft_benchmark" in bench_funcs
    assert "run_a100_bench" in bench_funcs
    assert 'gpu="A100-40GB"' in bench_src
    assert "(4096, 8192, 16384, 32768)" in bench_src
