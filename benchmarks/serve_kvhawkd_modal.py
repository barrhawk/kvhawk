#!/usr/bin/env python3
"""Scale-to-zero Modal GPU deployment for `kvhawkd` (Router v4 + 3-bit Pre-RoPE KV + Triton)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = "/models/gemma-4-e2b-it-qat-q4_0-unquantized"

app = modal.App("kvhawk-gpu-daemon")
vol = modal.Volume.from_name("hawktalk-gemma4-weights", create_if_missing=False)
api_secret = modal.Secret.from_name("kvhawk-api-token")

# Match cached Stage-1 / v0.2 base image layers so builds hit Modal cache cleanly.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("espeak-ng", "libsndfile1")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.19.0",
        "accelerate>=1.2.0",
        "safetensors>=0.4.5",
        "huggingface_hub[hf_transfer]>=0.28.0",
        "datasets>=2.20.0",
        "soundfile",
        "sentencepiece",
        "protobuf",
        "pillow",
        "numpy",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TRANSFORMERS_NO_TF": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "ACC_TMP_DIR": "/tmp",
    })
    .add_local_dir(str(REPO / "src" / "kvhawk"), "/workspace/src/kvhawk")
    .add_local_file(
        str(REPO / "benchmarks" / "worker_stage2_nope_router.py"),
        "/workspace/benchmarks/worker_stage2_nope_router.py",
    )
    .add_local_file(
        str(REPO / "checkpoints" / "stage2_v4_code_router_e2b.pt"),
        "/workspace/checkpoints/stage2_v4_code_router_e2b.pt",
    )
    .add_local_file(
        str(REPO / "checkpoints" / "stage2_v3_router_e2b.pt"),
        "/workspace/checkpoints/stage2_v3_router_e2b.pt",
    )
)


@app.function(
    gpu=["L4", "A10G", "A100-40GB"],
    image=image,
    volumes={"/models": vol},
    secrets=[api_secret],
    min_containers=0,
    max_containers=1,
    scaledown_window=180,
    timeout=3600,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8420, startup_timeout=240.0)
def kvhawkd_gpu():
    """Start Bearer-authenticated prewarmed `kvhawkd` inside the Modal GPU container."""
    token = os.environ.get("KVHAWK_API_TOKEN", "")
    if not token:
        raise RuntimeError("Missing KVHAWK_API_TOKEN secret in Modal container environment.")

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace/src/kvhawk:/workspace/benchmarks"
    env["E2B_MODEL_DIR"] = MODEL_DIR

    cmd = [
        sys.executable,
        "-m",
        "kvhawk.server",
        "--host",
        "0.0.0.0",
        "--port",
        "8420",
        "--mode",
        "gpu",
        "--model",
        MODEL_DIR,
        "--router",
        "/workspace/checkpoints/stage2_v4_code_router_e2b.pt",
        "--shard-dir",
        "/tmp/kvhawk_shards",
        "--prewarm",
    ]
    subprocess.Popen(cmd, env=env)
