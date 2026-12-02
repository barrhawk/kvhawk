#!/usr/bin/env python3
"""CPU verification tests (0.00 CU, Zero-PyTorch default) for `kvhawk.hop_probe` and trajectory harness.

Covers:
  1. Zero-PyTorch import hygiene: `import kvhawk` and `import kvhawk.hop_probe` NEVER load
     `torch`, `triton`, `transformers`, `sklearn`, `modal`, or `colab`.
  2. Serialized footprint `< 2 MiB` (`< 2,097,152` bytes) for `hidden_size=2816` (Gemma 4 26B-A4B)
     and `hidden_size=1536` (Gemma 4 E2B), lossless save/load round-trip, and >2 MiB budget guard.
  3. Exact `compute_auroc` math across edge cases (perfect, inverted, all-tied, partial ties,
     single-class, empty, invalid inputs) and `compute_ece` / `route_decision`.
  4. Synthetic trajectory training achieving `AUROC >= 0.90` on held-out split for all 3 heads.
  5. Single-sample CPU inference latency `< 1.0 ms` at `hidden_size=2816`.
  6. `0.0` hidden-state mutation & `0.0` logit drift (read-only guarantee, including read-only arrays).
  7. End-to-end `--dry-run-cpu --strict` CLI smoke test of `benchmarks/v041/harvest_hop_probe_trajectories.py`.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from kvhawk.hop_probe import (
    HEAD_NAMES,
    MAX_PROBE_SERIALIZED_BYTES,
    ReadOnlyHopProbe,
    RoutingPolicy,
    compute_auroc,
    compute_ece,
    evaluate_hop_probe,
    route_decision,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HARVEST_SCRIPT = REPO_ROOT / "benchmarks" / "v041" / "harvest_hop_probe_trajectories.py"


def test_zero_pytorch_import_hygiene():
    """Fresh subprocess verifying `import kvhawk` and `import kvhawk.hop_probe` load ZERO GPU/ML stacks."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import sys; "
        "import kvhawk; "
        "import kvhawk.hop_probe; "
        "forbidden = ('torch', 'triton', 'transformers', 'sklearn', 'modal', 'colab'); "
        "leaked = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not leaked, f'Forbidden imports leaked: {leaked}'; "
        "print('IMPORT_HYGIENE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "IMPORT_HYGIENE_OK" in proc.stdout


def test_compute_auroc_exact_edge_cases():
    # Perfect separation -> 1.0
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0, abs=1e-12)
    # Perfectly inverted -> 0.0
    assert compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0, abs=1e-12)
    # All identical scores (complete tie) -> exact 0.5
    assert compute_auroc([1, 0, 1, 0, 1, 0], [0.42] * 6) == pytest.approx(0.5, abs=1e-12)
    # Partial tie exact trapezoidal/mid-rank check:
    # sorted: (0.1, 0) r=1; (0.5, 1) r=2.5; (0.5, 0) r=2.5; (0.9, 1) r=4 -> U = (2.5+4) - 3 = 3.5 -> 3.5/4 = 0.875
    assert compute_auroc([1, 0, 1, 0], [0.5, 0.5, 0.9, 0.1]) == pytest.approx(0.875, abs=1e-12)
    # Another tie case: [0, 1, 0, 1, 1] with scores [0.2, 0.2, 0.2, 0.8, 0.9]
    # ranks for 0.2 group (positions 1,2,3): avg=2.0 -> pos ranks = 2.0 + 4 + 5 = 11.0; U = 11 - 6 = 5; 5/(3*2) = 5/6
    assert compute_auroc([0, 1, 0, 1, 1], [0.2, 0.2, 0.2, 0.8, 0.9]) == pytest.approx(5.0 / 6.0, abs=1e-12)

    # Single-class or empty -> NaN
    assert math.isnan(compute_auroc([], []))
    assert math.isnan(compute_auroc([1, 1, 1], [0.2, 0.5, 0.9]))
    assert math.isnan(compute_auroc([0, 0, 0], [0.2, 0.5, 0.9]))

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        compute_auroc([0, 1], [0.5])
    with pytest.raises(ValueError):
        compute_auroc([0, 1], [0.5, float("nan")])
    with pytest.raises(ValueError):
        compute_auroc([0, 2], [0.1, 0.9])


def test_compute_ece_and_routing_policy():
    # Perfectly calibrated predictions -> ECE == 0.0
    assert compute_ece([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0], n_bins=10) == pytest.approx(0.0, abs=1e-12)
    # Completely miscalibrated -> ECE == 1.0
    assert compute_ece([0, 0, 1, 1], [1.0, 1.0, 0.0, 0.0], n_bins=10) == pytest.approx(1.0, abs=1e-12)
    # Invalid inputs must raise ValueError (never silently return 0.0 on NaN)
    with pytest.raises(ValueError, match="non-finite"):
        compute_ece([0, 1], [float("nan"), float("nan")])
    with pytest.raises(ValueError, match="binary"):
        compute_ece([0, 2], [0.1, 0.9])

    pol = RoutingPolicy()
    assert route_decision(0.90, 0.10, 0.05, policy=pol) == "answer"
    assert route_decision(0.15, 0.85, 0.10, policy=pol) == "hop"
    assert route_decision(0.10, 0.15, 0.90, policy=pol) == "escalate"
    assert route_decision(0.75, 0.10, 0.92, policy=pol) == "escalate"  # hard escalate overrides


@pytest.mark.parametrize(
    "hidden_size,arch,bottleneck",
    [
        (2816, "mlp", 64),     # Gemma 4 26B-A4B compact bottleneck MLP
        (2816, "linear", 0),   # Gemma 4 26B-A4B direct linear
        (1536, "mlp", 64),     # Gemma 4 E2B compact bottleneck MLP
    ],
)
def test_serialized_size_under_2mib_and_roundtrip(tmp_path: Path, hidden_size: int, arch: str, bottleneck: int):
    probe = ReadOnlyHopProbe(hidden_size=hidden_size, bottleneck=bottleneck, arch=arch, seed=7)
    info = probe.save(tmp_path / f"probe_{hidden_size}_{arch}.npz", compress=True)
    assert info["total_bytes"] < MAX_PROBE_SERIALIZED_BYTES, (
        f"Serialized probe too large: {info['total_bytes']:,} >= {MAX_PROBE_SERIALIZED_BYTES:,}"
    )

    reloaded = ReadOnlyHopProbe.load(info["npz_path"])
    rng = np.random.default_rng(123)
    x = rng.standard_normal((16, hidden_size)).astype(np.float32)
    p0 = probe.predict_proba(x)
    p1 = reloaded.predict_proba(x)
    assert np.allclose(p0, p1, atol=0.0, rtol=0.0)

    # Also verify reloading from the sidecar JSON path works
    reloaded_j = ReadOnlyHopProbe.load(info["json_path"])
    assert np.allclose(p0, reloaded_j.predict_proba(x), atol=0.0, rtol=0.0)

    # Oversized bottleneck for hidden_size=2816 must be rejected (> 2 MiB)
    with pytest.raises(ValueError, match="2 MiB"):
        ReadOnlyHopProbe(hidden_size=2816, bottleneck=256, arch="mlp")


@pytest.mark.parametrize("arch", ["mlp", "linear"])
def test_synthetic_training_auroc_latency_and_readonly_guarantee(tmp_path: Path, arch: str):
    hidden_size = 2816
    rng = np.random.default_rng(2026)

    # Build synthetic frozen hidden-state dataset (1600 train/val + 400 held-out)
    raw_b = rng.standard_normal((3, hidden_size)).astype(np.float64)
    q_mat, _ = np.linalg.qr(raw_b.T)
    basis = q_mat[:, :3].T.astype(np.float32)

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        reg = rng.choice(3, size=n, p=(0.40, 0.35, 0.25))
        X = rng.normal(0.0, 0.5, size=(n, hidden_size)).astype(np.float32)
        Y = np.zeros((n, 3), dtype=np.float32)
        for c in range(3):
            m = reg == c
            Y[m, c] = 1.0
            X[m] += 2.2 * basis[c][None, :]
            for other in range(3):
                if other != c:
                    X[m] -= 0.7 * basis[other][None, :]
        return X, Y

    X_tr, Y_tr = _gen(1200)
    X_val, Y_val = _gen(300)
    X_test, Y_test = _gen(400)

    probe = ReadOnlyHopProbe(hidden_size=hidden_size, bottleneck=64, arch=arch, seed=42)
    probe.fit_numpy(X_tr, Y_tr, X_val=X_val, Y_val=Y_val, epochs=60, lr=4e-3, weight_decay=1e-3, seed=42)

    # 1. Verify held-out AUROC >= 0.90 on ALL 3 heads
    ev = evaluate_hop_probe(probe, X_test, Y_test, target_auroc=0.90, bench_latency_iters=300)
    for hname in HEAD_NAMES:
        auc = ev["per_head"][hname]["auroc"]
        assert auc is not None and auc >= 0.90, f"{arch} head {hname} AUROC={auc} < 0.90"
    assert ev["meets_target_auroc"] is True
    assert ev["routing_accuracy"] >= 0.85

    # 2. Verify < 1.0 ms single-sample CPU inference latency at hidden_size=2816
    assert ev["cpu_latency_ms"] < 1.0, f"{arch} CPU latency too slow: {ev['cpu_latency_ms']:.4f} ms"

    # Explicit independent timing check
    h_single = X_test[0].copy()
    h_before = h_single.copy()
    t0 = time.perf_counter()
    for _ in range(200):
        pred = probe.predict_dict(h_single)
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / 200.0
    assert lat_ms < 1.0, f"Single-sample inference exceeded 1.0 ms: {lat_ms:.4f} ms"
    assert pred["action"] in ("answer", "hop", "escalate")

    # 3. Verify 0.0 hidden-state mutation (both mutable and read-only arrays)
    assert np.array_equal(h_single, h_before), "Probe mutated input hidden state!"
    h_ro = X_test[1].copy()
    h_ro.setflags(write=False)
    pred_ro = probe.predict_dict(h_ro)
    assert 0.0 <= pred_ro["p_sufficient"] <= 1.0

    # 4. Verify serialized artifact < 2 MiB
    save_info = probe.save(tmp_path / f"trained_{arch}.npz")
    assert save_info["total_bytes"] < MAX_PROBE_SERIALIZED_BYTES


def test_harvest_script_dry_run_cpu_cli_smoke(tmp_path: Path):
    """Run `benchmarks/v041/harvest_hop_probe_trajectories.py --dry-run-cpu --strict` in a fresh subprocess."""
    out_dir = tmp_path / "hop_probe_dry_run"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""

    # Run via a thin wrapper that ALSO verifies torch/triton/transformers were never imported during --dry-run-cpu!
    wrapper = (
        "import runpy, sys\n"
        f"sys.argv = [{str(HARVEST_SCRIPT)!r}, '--dry-run-cpu', '--strict', "
        f"'--output-dir', {str(out_dir)!r}, '--n-trajectories', '2600', '--epochs', '50']\n"
        "try:\n"
        f"    runpy.run_path({str(HARVEST_SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    if exc.code not in (0, None):\n"
        "        raise\n"
        "forbidden = ('torch', 'triton', 'transformers', 'modal', 'colab')\n"
        "leaked = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]\n"
        "assert not leaked, f'Forbidden imports in --dry-run-cpu: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", wrapper],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CLI dry-run failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DONE |" in proc.stdout

    report_path = out_dir / "harvest_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["total_trajectories"] >= 2500
    assert set(report["corpus_counts"].keys()) == {"five_pack", "fineweb_edu", "kvshare_arena", "axis_b_heldout"}
    assert report["readonly_drift_check"]["max_abs_logit_diff"] == 0.0
    assert report["readonly_drift_check"]["max_abs_hidden_diff"] == 0.0
    assert report["artifact"]["total_bytes"] < MAX_PROBE_SERIALIZED_BYTES
    assert report["eval_kvshare_arena"]["min_auroc"] >= 0.82
    assert report["eval_axis_b_heldout"]["min_auroc"] >= 0.82
    assert report["all_heldout_gates_pass"] is True


def test_cross_dir_save_load_and_corrupt_shape_guard(tmp_path: Path):
    probe = ReadOnlyHopProbe(hidden_size=128, bottleneck=16, arch="mlp", seed=11)
    info = probe.save(tmp_path / "weights" / "probe.npz", json_path=tmp_path / "meta" / "probe.json")
    reloaded = ReadOnlyHopProbe.load(info["json_path"])
    x = np.random.default_rng(12).standard_normal((8, 128)).astype(np.float32)
    assert np.allclose(probe.predict_proba(x), reloaded.predict_proba(x), atol=0.0, rtol=0.0)

    # Corrupted tensor shape in .npz must raise ValueError
    bad_npz = tmp_path / "bad.npz"
    np.savez(
        bad_npz,
        w1=np.zeros((64, 16), dtype=np.float32),
        b1=np.zeros((16,), dtype=np.float32),
        w2=np.zeros((16, 3), dtype=np.float32),
        b2=np.zeros((3,), dtype=np.float32),
        feat_mean=np.zeros((128,), dtype=np.float32),
        feat_inv_std=np.ones((128,), dtype=np.float32),
    )
    bad_json = tmp_path / "bad.json"
    meta = json.loads(Path(info["json_path"]).read_text(encoding="utf-8"))
    meta["weights_file"] = "bad.npz"
    bad_json.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="shape mismatch"):
        ReadOnlyHopProbe.load(bad_json)


def test_lazy_torch_fit_and_readonly_gemma4_multimodal_hook():
    """Verify lazy `fit_torch`, `resolve_probe_hook_module`, and `attach_readonly_torch_hook` with 0.0 logit drift.

    Executes in an isolated subprocess when `torch` is installed so running this test in a shared
    pytest process never pollutes `sys.modules['torch']` for downstream Zero-PyTorch isolation tests.
    """
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed in Zero-PyTorch CPU environment")

    script = r"""
import numpy as np
import torch
import torch.nn as nn
from kvhawk.hop_probe import (
    ReadOnlyHopProbe,
    attach_readonly_torch_hook,
    evaluate_hop_probe,
    resolve_probe_hook_module,
)

rng = np.random.default_rng(314)
d = 64
raw_b = rng.standard_normal((3, d)).astype(np.float64)
q_mat, _ = np.linalg.qr(raw_b.T)
basis = q_mat[:, :3].T.astype(np.float32)

def _gen(n: int):
    reg = rng.choice(3, size=n, p=(0.4, 0.35, 0.25))
    X = rng.normal(0.0, 0.4, size=(n, d)).astype(np.float32)
    Y = np.zeros((n, 3), dtype=np.float32)
    for c in range(3):
        m = reg == c
        Y[m, c] = 1.0
        X[m] += 2.0 * basis[c][None, :]
    return X, Y

X_tr, Y_tr = _gen(300)
X_val, Y_val = _gen(120)
X_te, Y_te = _gen(150)

probe = ReadOnlyHopProbe(hidden_size=d, bottleneck=16, arch="mlp", seed=7)
w1_init = probe.w1.copy()
probe.fit_torch(X_tr, Y_tr, epochs=0)
assert np.array_equal(w1_init, probe.w1), "fit_torch(epochs=0) unexpectedly mutated w1!"

probe.fit_torch(X_tr, Y_tr, X_val=X_val, Y_val=Y_val, epochs=40, lr=5e-3, seed=7)
ev = evaluate_hop_probe(probe, X_te, Y_te, target_auroc=0.90)
assert ev["min_auroc"] is not None and ev["min_auroc"] >= 0.90

class _FakeModelOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state

class _FakeDecoderLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim)
    def forward(self, x: torch.Tensor):
        return (torch.tanh(self.lin(x)), None)

class _FakeLanguageModel(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_FakeDecoderLayer(dim) for _ in range(3)])
        self.norm = nn.LayerNorm(dim)
    def forward(self, x: torch.Tensor):
        h = x
        for layer in self.layers:
            h = layer(h)[0]
        return _FakeModelOutput(self.norm(h))

class _FakeGemma4Wrapper(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.language_model = _FakeLanguageModel(dim)
    def forward(self, x: torch.Tensor):
        return self.language_model(x)

class _FakeGemma4ForConditionalGeneration(nn.Module):
    def __init__(self, dim: int, vocab: int = 32) -> None:
        super().__init__()
        self.model = _FakeGemma4Wrapper(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
    def forward(self, x: torch.Tensor):
        out = self.model(x)
        return self.lm_head(out.last_hidden_state)

torch.manual_seed(99)
model = _FakeGemma4ForConditionalGeneration(d).eval()
x_in = torch.randn((1, 5, d), dtype=torch.float32)

with torch.no_grad():
    logits_base = model(x_in).clone()
    for target_mod in (
        resolve_probe_hook_module(model, layer_offset=-1),
        resolve_probe_hook_module(model, layer_offset=-2),
        model.model,
    ):
        sink = []
        handle = attach_readonly_torch_hook(target_mod, probe, sink)
        try:
            logits_probed = model(x_in)
        finally:
            handle.remove()
        assert len(sink) == 1
        assert sink[0]["action"] in ("answer", "hop", "escalate")
        assert float((logits_base - logits_probed).abs().max().item()) == 0.0
print("LAZY_TORCH_SUBPROCESS_OK")
"""
    torch_loaded_before = "torch" in sys.modules
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Lazy torch subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LAZY_TORCH_SUBPROCESS_OK" in proc.stdout
    assert ("torch" in sys.modules) == torch_loaded_before


@pytest.mark.parametrize("arch", ["mlp", "linear"])
@pytest.mark.parametrize("standardize", [True, False])
def test_numpy2_dtypes_readonly_and_non_contiguous_inputs(arch: str, standardize: bool):
    """Regression test for NumPy 2.x `copy=False` crash on float64/float16, read-only, and non-contiguous inputs."""
    rng = np.random.default_rng(77)
    d = 64
    probe = ReadOnlyHopProbe(hidden_size=d, bottleneck=16, arch=arch, standardize=standardize, seed=7)
    base_2d = rng.standard_normal((8, d)).astype(np.float32)
    base_1d = base_2d[0].copy()

    ref_2d = probe.predict_proba(base_2d)
    ref_1d = probe.predict_proba(base_1d)
    assert np.allclose(ref_1d, ref_2d[0], atol=1e-6)

    for dtype, atol in ((np.float32, 1e-6), (np.float64, 1e-6), (np.float16, 2e-2)):
        # 1D and 2D mutable
        arr_1d = base_1d.astype(dtype)
        arr_2d = base_2d.astype(dtype)
        snap_1d = arr_1d.copy()
        snap_2d = arr_2d.copy()

        p1 = probe.predict_proba(arr_1d)
        p2 = probe.predict_proba(arr_2d)
        d1 = probe.predict_dict(arr_1d)
        assert p1.shape == (3,) and p1.dtype == np.float32
        assert p2.shape == (8, 3) and p2.dtype == np.float32
        assert np.allclose(p1, ref_1d, atol=atol)
        assert np.allclose(p2, ref_2d, atol=atol)
        assert d1["action"] in ("answer", "hop", "escalate")
        assert np.array_equal(arr_1d, snap_1d), f"Mutated {dtype} 1D input!"
        assert np.array_equal(arr_2d, snap_2d), f"Mutated {dtype} 2D input!"

        # Strictly read-only (`flags.writeable = False`)
        ro_1d = arr_1d.copy()
        ro_2d = arr_2d.copy()
        ro_1d.setflags(write=False)
        ro_2d.setflags(write=False)
        assert not ro_1d.flags.writeable and not ro_2d.flags.writeable
        assert np.allclose(probe.predict_proba(ro_1d), p1, atol=0.0, rtol=0.0)
        assert np.allclose(probe.predict_proba(ro_2d), p2, atol=0.0, rtol=0.0)
        assert probe.predict_dict(ro_1d)["action"] == d1["action"]

        # Non-contiguous strided views (1D step=2 and 2D strided + Fortran-order)
        padded_1d = np.zeros((d * 2,), dtype=dtype)
        padded_1d[::2] = arr_1d
        nc_1d = padded_1d[::2]
        assert not nc_1d.flags.c_contiguous
        nc_1d_ro = nc_1d.view()
        nc_1d_ro.setflags(write=False)
        assert np.allclose(probe.predict_proba(nc_1d), p1, atol=1e-6)
        assert np.allclose(probe.predict_proba(nc_1d_ro), p1, atol=1e-6)

        padded_2d = np.zeros((16, d * 2), dtype=dtype)
        padded_2d[::2, ::2] = arr_2d
        nc_2d = padded_2d[::2, ::2]
        assert not nc_2d.flags.c_contiguous
        nc_2d_ro = nc_2d.view()
        nc_2d_ro.setflags(write=False)
        assert np.allclose(probe.predict_proba(nc_2d), p2, atol=1e-6)
        assert np.allclose(probe.predict_proba(nc_2d_ro), p2, atol=1e-6)

        f_2d = np.asfortranarray(arr_2d)
        assert f_2d.flags.f_contiguous and not f_2d.flags.c_contiguous
        f_2d.setflags(write=False)
        assert np.allclose(probe.predict_proba(f_2d), p2, atol=1e-6)

    # Plain Python list input (coerces via float64 in NumPy)
    p_list = probe.predict_proba(base_1d.tolist())
    assert np.allclose(p_list, ref_1d, atol=1e-6)

