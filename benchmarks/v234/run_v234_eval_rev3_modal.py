#!/usr/bin/env python3
"""Modal A100-40GB Eval-Only runner for KVHawk v2.2.8-eval-rev3 against saved v2.3.4 checkpoints."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
_CKPT_LOCAL_DIR = Path.home() / "kaggle-data" / "v234_stage1_ckpt"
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


app = modal.App("kvhawk-v234-eval-rev3")
out_vol = modal.Volume.from_name("v234-eval-rev3-out", create_if_missing=True)
hf_vol = modal.Volume.from_name("kvhawk-hf-cache", create_if_missing=True)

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
        "hf_transfer",
        "scipy",
        "pillow",
        "protobuf",
    )
    .env(
        {
            "TRANSFORMERS_NO_TF": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(_REPO_ROOT / "src"), "/workspace/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(_REPO_ROOT / "benchmarks"), "/workspace/benchmarks", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(
        str(_CKPT_LOCAL_DIR / "v234_stage1_e2b_kvkey_fp16.pt"),
        "/workspace/v234_stage1_ckpt/v234_stage1_e2b_kvkey_fp16.pt",
    )
    .add_local_file(
        str(_CKPT_LOCAL_DIR / "v234_stage1_e4b_kvkey_fp16.pt"),
        "/workspace/v234_stage1_ckpt/v234_stage1_e4b_kvkey_fp16.pt",
    )
    .add_local_file(
        str(_CKPT_LOCAL_DIR / "v234_stage1_frozen_hub.pt"),
        "/workspace/v234_stage1_ckpt/v234_stage1_frozen_hub.pt",
    )
)

_secrets = [modal.Secret.from_dict({"HF_TOKEN": _read_hf_token()})]


def _run_stream(cmd: list[str], env: dict[str, str], log_f) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd="/workspace",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_f.write(line)
        log_f.flush()
    return proc.wait()


@app.function(
    gpu="A100-40GB",
    image=image,
    volumes={"/out_vol": out_vol, "/root/.cache/huggingface": hf_vol},
    secrets=_secrets,
    timeout=1800,
)
def run_v234_eval_rev3_on_a100() -> dict:
    """Run eval-only v2.2.8-eval-rev3 against saved v2.3.4 checkpoints on A100-40GB."""
    t0 = time.perf_counter()
    out_dir = Path("/out_vol/v234_eval_rev3")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "v234_eval_rev3_run.log"

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace"

    sha_cmd = ["sha256sum", "-c", "/workspace/benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256"]
    eval_cmd = [
        sys.executable,
        "/workspace/benchmarks/v228/eval_kvlight_strict.py",
        "--e2b-checkpoint",
        "/workspace/v234_stage1_ckpt/v234_stage1_e2b_kvkey_fp16.pt",
        "--e4b-checkpoint",
        "/workspace/v234_stage1_ckpt/v234_stage1_e4b_kvkey_fp16.pt",
        "--seam-tokens",
        "48",
        "--output-json",
        str(out_dir / "v234_eval_rev3_strict_report.json"),
        "--output-md",
        str(out_dir / "V234_EVAL_REV3_STRICT_REPORT.md"),
        "--output-jsonl",
        str(out_dir / "v234_eval_rev3_strict_examples.jsonl"),
    ]

    with log_path.open("w", encoding="utf-8") as log_f:
        rc = _run_stream(sha_cmd, env, log_f)
        if rc == 0:
            rc = _run_stream(eval_cmd, env, log_f)
        out_vol.commit()

    elapsed_s = round(time.perf_counter() - t0, 2)
    out_vol.commit()

    text_files = {}
    for fname in (
        "v234_eval_rev3_strict_report.json",
        "V234_EVAL_REV3_STRICT_REPORT.md",
        "v234_eval_rev3_strict_examples.jsonl",
        "v234_eval_rev3_run.log",
    ):
        fpath = out_dir / fname
        if fpath.exists():
            text_files[fname] = fpath.read_text(encoding="utf-8")

    return {
        "returncode": rc,
        "elapsed_s": elapsed_s,
        "text_files": text_files,
        "saved_files": sorted(p.name for p in out_dir.iterdir()),
    }


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    res = run_v234_eval_rev3_on_a100.remote()
    wall_s = round(time.perf_counter() - t0, 2)
    # Modal A100-40GB list rate: $2.10/hr ($0.00058333/s)
    est_usd = round((res["elapsed_s"] / 3600.0) * 2.10, 4)

    _RESULTS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    _CKPT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in res["text_files"].items():
        if fname != "v234_eval_rev3_run.log":
            (_RESULTS_LOCAL_DIR / fname).write_text(content, encoding="utf-8")
        (_CKPT_LOCAL_DIR / fname).write_text(content, encoding="utf-8")

    print(
        f"Modal v2.3.4 eval-rev3 finished: rc={res['returncode']} gpu_elapsed_s={res['elapsed_s']} "
        f"wall_s={wall_s} est_a100_40gb_usd=${est_usd:.4f} files={res['saved_files']}"
    )
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])
