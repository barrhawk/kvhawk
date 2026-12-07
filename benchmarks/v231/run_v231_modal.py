#!/usr/bin/env python3
"""Modal A100-40GB runner for KVHawk v2.3.3 Pre-RoPE Causal Depthwise conv1d(k=5) (<= $1.00 cap)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
_CKPT_LOCAL_DIR = Path.home() / "kaggle-data" / "v233_causal_conv_ckpt"
_RESULTS_LOCAL_DIR = _REPO_ROOT / "results"


def _read_hf_token() -> str:
    if not modal.is_local():
        return ""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.exists():
        return tok_path.read_text(encoding="utf-8").strip()
    return ""


app = modal.App("kvhawk-v233-causal-conv-k5")
out_vol = modal.Volume.from_name("v233-causal-conv-out", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=5.19.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "numpy",
        "huggingface_hub",
        "scipy",
        "pillow",
        "protobuf",
    )
    .env(
        {
            "TRANSFORMERS_NO_TF": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(_REPO_ROOT / "src"), "/workspace/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(_REPO_ROOT / "benchmarks"), "/workspace/benchmarks", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(_REPO_ROOT / "scripts"), "/workspace/scripts", ignore=["**/__pycache__", "**/*.pyc"])
)

_secrets = [modal.Secret.from_dict({"HF_TOKEN": _read_hf_token()})]


@app.function(
    gpu="A100-40GB",
    image=image,
    volumes={"/out_vol": out_vol},
    secrets=_secrets,
    timeout=1700,
)
def run_v233_on_a100() -> dict:
    """Run v2.3.3 Pre-RoPE Causal Depthwise conv1d(k=5) on full-CUDA A100-40GB and persist outputs to volume."""
    t0 = time.perf_counter()
    out_dir = Path("/out_vol/v233_run")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace"

    cmd = [
        sys.executable,
        "/workspace/benchmarks/v231/train_v231_inverted_trickshot.py",
        "--full-cuda",
        "--hub-mode",
        "svd_unwhitened",
        "--k-causal-conv",
        "5",
        "--e2b-out",
        str(out_dir / "v233_causal_conv_e2b_kvkey_fp16.pt"),
        "--e4b-out",
        str(out_dir / "v233_causal_conv_e4b_kvkey_fp16.pt"),
        "--hub-out",
        str(out_dir / "v233_causal_conv_frozen_hub.pt"),
        "--output-json",
        str(out_dir / "v233_causal_conv_train_summary.json"),
        "--eval-json",
        str(out_dir / "v233_causal_conv_strict_report.json"),
        "--eval-md",
        str(out_dir / "V233_CAUSAL_CONV_STRICT_REPORT.md"),
        "--eval-jsonl",
        str(out_dir / "v233_causal_conv_strict_examples.jsonl"),
        "--cave-json",
        str(out_dir / "v233_causal_conv_cave_report.json"),
        "--cave-md",
        str(out_dir / "V233_CAUSAL_CONV_CAVE_REPORT.md"),
    ]
    proc = subprocess.run(cmd, cwd="/workspace", env=env, check=False)
    elapsed_s = round(time.perf_counter() - t0, 2)
    out_vol.commit()

    text_files = {}
    for fname in (
        "v233_causal_conv_train_summary.json",
        "v233_causal_conv_strict_report.json",
        "V233_CAUSAL_CONV_STRICT_REPORT.md",
        "v233_causal_conv_strict_examples.jsonl",
        "v233_causal_conv_cave_report.json",
        "V233_CAUSAL_CONV_CAVE_REPORT.md",
    ):
        fpath = out_dir / fname
        if fpath.exists():
            text_files[fname] = fpath.read_text(encoding="utf-8")

    return {
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "text_files": text_files,
        "saved_files": sorted(p.name for p in out_dir.iterdir()),
    }


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    res = run_v233_on_a100.remote()
    wall_s = round(time.perf_counter() - t0, 2)
    # Modal A100-40GB list rate: $2.10/hr ($0.00058333/s)
    est_usd = round((res["elapsed_s"] / 3600.0) * 2.10, 4)

    _RESULTS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    _CKPT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in res["text_files"].items():
        (_RESULTS_LOCAL_DIR / fname).write_text(content, encoding="utf-8")
        (_CKPT_LOCAL_DIR / fname).write_text(content, encoding="utf-8")

    print(
        f"Modal v2.3.3 finished: rc={res['returncode']} gpu_elapsed_s={res['elapsed_s']} "
        f"wall_s={wall_s} est_a100_40gb_usd=${est_usd:.4f} files={res['saved_files']}"
    )
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])
