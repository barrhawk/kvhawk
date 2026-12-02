"""CPU unit tests for Intel Iris Xe (OpenVINO FP16 GPU EP) & Raptor Lake hybrid P-core / AVX-VNNI optimizations."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np

from kvhawk.cli import main as cli_main
from kvhawk.onnx_embedder import (
    OnnxInt8Embedder,
    _parse_cpulist_count,
    _recommended_cpu_threads,
    _select_onnx_candidates,
    detect_intel_hardware,
)
from kvhawk.ops import run_doctor


def test_parse_cpulist_and_raptor_lake_hybrid_threads():
    assert _parse_cpulist_count("0-11") == 12
    assert _parse_cpulist_count("12-19") == 8
    assert _parse_cpulist_count("0,2,4-7") == 6
    assert _parse_cpulist_count("") == 0

    # Raptor Lake P-series (e.g., X1 Yoga Gen 8 i7-1370P: 6P + 8E = 14 physical -> P + min(4, E) = 10)
    hw_p = {
        "is_intel_hybrid": True,
        "physical_cores": 14,
        "p_cores_physical": 6,
        "e_cores_physical": 8,
        "has_avx_vnni": True,
    }
    assert _recommended_cpu_threads(hw_p) == 10

    # Raptor Lake U-series (e.g., i7-1365U: 2P + 8E = 10 physical -> P + min(4, E) = 6)
    hw_u = {
        "is_intel_hybrid": True,
        "physical_cores": 10,
        "p_cores_physical": 2,
        "e_cores_physical": 8,
        "has_avx_vnni": True,
    }
    assert _recommended_cpu_threads(hw_u) == 6

    # Non-hybrid Skylake (4 physical cores)
    hw_skl = {
        "is_intel_hybrid": False,
        "physical_cores": 4,
        "p_cores_physical": 0,
        "e_cores_physical": 0,
        "has_avx_vnni": False,
    }
    assert _recommended_cpu_threads(hw_skl) == 4


def test_onnx_candidate_selection_iris_xe_fp16_vs_avx_vnni():
    # OpenVINO GPU (Iris Xe) must prefer clean FP16/FP32 graphs over x86 quint8_avx2
    gpu_cands = _select_onnx_candidates(prefer_fp16_gpu=True)
    assert gpu_cands[0] == "onnx/model_fp16.onnx"
    assert gpu_cands[1] == "onnx/model.onnx"
    assert gpu_cands.index("onnx/model.onnx") < gpu_cands.index("onnx/model_quint8_avx2.onnx")

    # Raptor Lake AVX-VNNI CPU prefers quint8_avx2 (activates ORT MLAS vpdpbusd microkernel)
    with mock.patch("kvhawk.onnx_embedder.platform.machine", return_value="x86_64"), mock.patch(
        "kvhawk.onnx_embedder._cpu_flags", return_value={"avx2", "avx_vnni"}
    ):
        cpu_cands = _select_onnx_candidates(prefer_fp16_gpu=False)
        assert cpu_cands[0] == "onnx/model_quint8_avx2.onnx"


def test_openvino_iris_xe_session_bucketing_and_graceful_fallback(tmp_path: Path):
    # Create a tiny local mock model dir with tokenizer + FP16 & INT8 dummy files
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    model_dir = tmp_path / "mock_minilm"
    (model_dir / "onnx").mkdir(parents=True)
    tok = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "kernel": 2, "iris": 3, "xe": 4, "omarchy": 5}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(model_dir / "tokenizer.json"))
    (model_dir / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")
    (model_dir / "onnx" / "model_fp16.onnx").write_bytes(b"fake-fp16")
    (model_dir / "onnx" / "model_quint8_avx2.onnx").write_bytes(b"fake-int8")

    observed_shapes: list[tuple[int, int]] = []
    captured_providers: list = []

    class _FakeIO:
        def __init__(self, name: str, shape):
            self.name = name
            self.shape = shape

    class _FakeSession:
        def __init__(self, path, sess_options=None, providers=None, active_providers=None):
            self.path = path
            self.providers = providers
            if active_providers is not None:
                self._active_providers = list(active_providers)
            elif providers and isinstance(providers[0], tuple):
                self._active_providers = [providers[0][0], "CPUExecutionProvider"]
            elif providers:
                self._active_providers = [providers[0]]
            else:
                self._active_providers = ["CPUExecutionProvider"]
            captured_providers.append((path, providers))

        def get_providers(self):
            return list(self._active_providers)

        def get_inputs(self):
            return [_FakeIO("input_ids", ["B", "L"]), _FakeIO("attention_mask", ["B", "L"])]

        def get_outputs(self):
            return [_FakeIO("last_hidden_state", ["B", "L", 16])]

        def run(self, _out, feed):
            ids = feed["input_ids"]
            b, l = ids.shape
            observed_shapes.append((b, l))
            # Deterministic non-zero hidden states derived from token IDs
            out = np.zeros((b, l, 16), dtype=np.float32)
            for r in range(b):
                for c in range(l):
                    out[r, c, int(ids[r, c]) % 16] = 1.0 + 0.1 * c
            return [out]

    fake_hw = {
        "is_intel_hybrid": True,
        "physical_cores": 14,
        "p_cores_physical": 6,
        "e_cores_physical": 8,
        "has_avx2": True,
        "has_avx_vnni": True,
        "intel_igpu_detected": True,
        "intel_gpu_device_ids": ["0xa7a0"],
        "render_nodes": ["/dev/dri/renderD128"],
        "intel_render_rw": True,
    }

    with mock.patch("kvhawk.onnx_embedder.detect_intel_hardware", return_value=fake_hw), mock.patch(
        "onnxruntime.get_available_providers",
        return_value=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
    ), mock.patch("onnxruntime.InferenceSession", side_effect=_FakeSession):
        emb = OnnxInt8Embedder(
            model_id=str(model_dir),
            max_tokens=128,
            accelerator="iris-xe",
            openvino_device="GPU_FP16",
            openvino_cache_dir=tmp_path / "ov_cache",
        )
        # 69 texts -> 1 full batch of 64 + 1 tail batch of 5 (padded statically to 8, then sliced back to 5!)
        texts = [f"kernel iris xe omarchy {i}" for i in range(69)]
        vecs = emb.encode_texts(texts)

    assert vecs.shape == (69, 16)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert emb._active_provider == "OpenVINOExecutionProvider"
    assert emb._active_device == "GPU"
    assert emb.default_batch_size() == 64
    assert (tmp_path / "ov_cache").is_dir()

    # On AVX-VNNI CPUs, `auto` keeps fast L3-resident ORT AVX-VNNI INT8 (bs=32) instead of OpenVINO GPU
    with mock.patch("kvhawk.onnx_embedder.detect_intel_hardware", return_value=fake_hw):
        emb_auto = OnnxInt8Embedder(model_id=str(model_dir), accelerator="auto")
        assert not emb_auto._wants_openvino_gpu({"OpenVINOExecutionProvider", "CPUExecutionProvider"})
        assert emb_auto.default_batch_size() == 32

    # Verify FP16 model was chosen for Iris Xe + static (B, L) bucket shapes (64, 32) and (8, 32)
    loaded_path, loaded_provs = captured_providers[0]
    assert loaded_path.endswith("model_fp16.onnx")
    assert loaded_provs[0][0] == "OpenVINOExecutionProvider"
    ov_opts = loaded_provs[0][1]
    assert ov_opts["device_type"] == "GPU"
    assert ov_opts["precision"] == "FP16"
    assert ov_opts["enable_opencl_throttling"] == "False"
    assert observed_shapes == [(64, 32), (8, 32)]

    # Verify graceful fallback to CPUExecutionProvider (and re-resolution to quint8_avx2) if OpenVINO init fails
    fallback_calls: list[tuple[str, list]] = []

    def _failing_ov_session(path, sess_options=None, providers=None):
        fallback_calls.append((path, providers))
        if providers and isinstance(providers[0], tuple) and providers[0][0] == "OpenVINOExecutionProvider":
            raise RuntimeError("mock OpenCL driver missing")
        return _FakeSession(path, sess_options=sess_options, providers=providers)

    with mock.patch("kvhawk.onnx_embedder.detect_intel_hardware", return_value=fake_hw), mock.patch(
        "kvhawk.onnx_embedder.platform.machine",
        return_value="x86_64",
    ), mock.patch(
        "kvhawk.onnx_embedder._cpu_flags",
        return_value={"avx2", "avx_vnni"},
    ), mock.patch(
        "onnxruntime.get_available_providers",
        return_value=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
    ), mock.patch("onnxruntime.InferenceSession", side_effect=_failing_ov_session):
        emb_fb = OnnxInt8Embedder(model_id=str(model_dir), accelerator="openvino", openvino_cache_dir=tmp_path / "ov2")
        vecs_fb = emb_fb.encode_texts(["kernel iris xe"])

    assert vecs_fb.shape == (1, 16)
    assert emb_fb._active_provider == "CPUExecutionProvider"
    assert emb_fb._active_device == "CPU_AVX_VNNI"
    assert emb_fb._provider_fallback_reason is not None
    assert fallback_calls[-1][0].endswith("model_quint8_avx2.onnx")

    # Verify SILENT ORT fallback (when ORT returns a CPU-only session without raising!) is ALSO caught
    # and re-resolved to x86 quint8_avx2 instead of staying on slow FP32 + ORT_DISABLE_ALL!
    silent_calls: list[tuple[str, list]] = []

    def _silent_ov_fallback(path, sess_options=None, providers=None):
        silent_calls.append((path, providers))
        return _FakeSession(path, sess_options=sess_options, providers=providers, active_providers=["CPUExecutionProvider"])

    with mock.patch("kvhawk.onnx_embedder.detect_intel_hardware", return_value=fake_hw), mock.patch(
        "kvhawk.onnx_embedder.platform.machine",
        return_value="x86_64",
    ), mock.patch(
        "kvhawk.onnx_embedder._cpu_flags",
        return_value={"avx2", "avx_vnni"},
    ), mock.patch(
        "onnxruntime.get_available_providers",
        return_value=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
    ), mock.patch("onnxruntime.InferenceSession", side_effect=_silent_ov_fallback):
        emb_sil = OnnxInt8Embedder(model_id=str(model_dir), accelerator="iris-xe", openvino_cache_dir=tmp_path / "ov3")
        vecs_sil = emb_sil.encode_texts(["kernel iris xe"])

    assert vecs_sil.shape == (1, 16)
    assert emb_sil._active_provider == "CPUExecutionProvider"
    assert emb_sil._active_device == "CPU_AVX_VNNI"
    assert "did not bind" in (emb_sil._provider_fallback_reason or "")
    assert silent_calls[-1][0].endswith("model_quint8_avx2.onnx")


def test_doctor_and_cli_iris_xe_flags_zero_torch(tmp_path: Path, capsys):
    doc = run_doctor(store_dir=tmp_path / "imgs", socket_path=tmp_path / "nonexistent.sock")
    assert "hardware" in doc
    assert "recommended_accelerator" in doc["hardware"]
    assert "recommended_cpu_threads" in doc["platform"]
    hw = detect_intel_hardware()
    assert isinstance(hw["intel_igpu_detected"], bool)

    # Smoke test `kvhawk build --iris-xe` cleanly falling back to hash_int8_test (zero PyTorch)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "demo.c").write_text("#define IRIS_XE_TEST 0x42\nint main(void){return IRIS_XE_TEST;}\n", encoding="utf-8")
    cli_main([
        "build",
        str(repo),
        "-t",
        "iris-demo:v1",
        "--dense-model",
        "hash_int8_test",
        "--iris-xe",
        "--store",
        str(tmp_path / "imgs"),
    ])
    out = json.loads(capsys.readouterr().out)
    assert out["ref"] == "iris-demo:v1"
    assert out["n_files"] == 1

    # Strict subprocess zero-torch import check
    code = (
        "import sys; "
        "from kvhawk.onnx_embedder import detect_intel_hardware, OnnxInt8Embedder; "
        "h = detect_intel_hardware(); "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; "
        "print('ZERO_TORCH_OK', h['physical_cores'])"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert "ZERO_TORCH_OK" in proc.stdout
