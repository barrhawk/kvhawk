#!/usr/bin/env python3
"""Modal A100-80GB runner for KVHawk v2.2.5 (`Inkling-2-Mini` <-> Frozen `v2.3.4` SVD Hub)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
_V234_CKPT_DIR = Path.home() / "kaggle-data" / "v234_stage1_ckpt"
_CKPT_LOCAL_DIR = Path.home() / "kaggle-data" / "v225_inkling_svd_ckpt"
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


app = modal.App("kvhawk-v225-inkling-svd-hub")
out_vol = modal.Volume.from_name("v225-inkling-svd-hub-out", create_if_missing=True)
hf_vol = modal.Volume.from_name("kvhawk-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch",
        "git+https://github.com/huggingface/transformers.git",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "tiktoken",
        "numpy",
        "huggingface_hub",
        "hf_transfer",
        "scipy",
        "pillow",
        "protobuf",
        "kernels",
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
    .add_local_dir(str(_REPO_ROOT / "scripts"), "/workspace/scripts", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(
        str(_V234_CKPT_DIR / "v234_stage1_frozen_hub.pt"),
        "/workspace/v234_stage1_ckpt/v234_stage1_frozen_hub.pt",
    )
    .add_local_file(
        str(_V234_CKPT_DIR / "v234_stage1_e2b_kvkey_fp16.pt"),
        "/workspace/v234_stage1_ckpt/v234_stage1_e2b_kvkey_fp16.pt",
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
    gpu="A100-80GB",
    image=image,
    volumes={"/out_vol": out_vol, "/root/.cache/huggingface": hf_vol},
    secrets=_secrets,
    timeout=3600,
)
def run_v225_on_a100_80gb() -> dict:
    """Train & strict-evaluate `Inkling-2-Mini` <-> Frozen `v2.3.4` SVD Hub on A100-80GB."""
    t0 = time.perf_counter()
    out_dir = Path("/out_vol/v225_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "v225_inkling_svd_run.log"

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace"

    sha_cmd = ["sha256sum", "-c", "/workspace/benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256"]
    run_cmd = [
        sys.executable,
        "/workspace/benchmarks/v225/train_eval_v225_inkling_svd_hub.py",
        "--frozen-hub",
        "/workspace/v234_stage1_ckpt/v234_stage1_frozen_hub.pt",
        "--frozen-e2b",
        "/workspace/v234_stage1_ckpt/v234_stage1_e2b_kvkey_fp16.pt",
        "--output-dir",
        str(out_dir),
        "--stage0-steps",
        "1500",
        "--stage1-bf16-steps",
        "500",
        "--stage1-qat-steps",
        "300",
    ]

    with log_path.open("w", encoding="utf-8") as log_f:
        rc = _run_stream(sha_cmd, env, log_f)
        if rc == 0:
            rc = _run_stream(run_cmd, env, log_f)
        out_vol.commit()
        hf_vol.commit()

    elapsed_s = round(time.perf_counter() - t0, 2)
    out_vol.commit()

    text_files = {}
    for fname in (
        "v225_inkling_svd_train_summary.json",
        "v225_inkling_svd_strict_report.json",
        "V225_INKLING_SVD_STRICT_REPORT.md",
        "v225_inkling_svd_strict_examples.jsonl",
        "v225_inkling_svd_run.log",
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


@app.function(
    gpu="A100-80GB",
    image=image,
    volumes={"/out_vol": out_vol, "/root/.cache/huggingface": hf_vol},
    secrets=_secrets,
    timeout=4500,
)
def run_v225_eval_only_on_a100_80gb() -> dict:
    """Run strictly zero-shot `v2.2.8-eval-rev4` evaluation from `/out_vol/v225_run/v225_inkling_*_kvkey_fp16.pt`."""
    t0 = time.perf_counter()
    out_dir = Path("/out_vol/v225_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "v225_inkling_svd_eval_run.log"

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace"

    sha_cmd = ["sha256sum", "-c", "/workspace/benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256"]
    eval_cmd = [
        sys.executable,
        "/workspace/benchmarks/v225/train_eval_v225_inkling_svd_hub.py",
        "--eval-only",
        "--frozen-hub",
        "/workspace/v234_stage1_ckpt/v234_stage1_frozen_hub.pt",
        "--frozen-e2b",
        "/workspace/v234_stage1_ckpt/v234_stage1_e2b_kvkey_fp16.pt",
        "--inkling-ckpt",
        str(out_dir / "v225_inkling_kvkey_fp16.pt"),
        "--inkling-bf16-ckpt",
        str(out_dir / "v225_inkling_bf16_kvkey_fp16.pt"),
        "--output-dir",
        str(out_dir),
    ]

    with log_path.open("w", encoding="utf-8") as log_f:
        rc = _run_stream(sha_cmd, env, log_f)
        if rc == 0:
            rc = _run_stream(eval_cmd, env, log_f)
        out_vol.commit()

    elapsed_s = round(time.perf_counter() - t0, 2)
    text_files = {}
    for fname in (
        "v225_inkling_svd_train_summary.json",
        "v225_inkling_svd_strict_report.json",
        "V225_INKLING_SVD_STRICT_REPORT.md",
        "v225_inkling_svd_strict_examples.jsonl",
        "v225_mount_fix_attn_mass.json",
        "v225_inkling_svd_eval_run.log",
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
def main(synthetic_dry_run: bool = False, eval_only: bool = False) -> None:
    if synthetic_dry_run:
        proc = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "benchmarks/v225/train_eval_v225_inkling_svd_hub.py"),
                "--synthetic-dry-run",
            ],
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
        return

    t0 = time.perf_counter()
    res = run_v225_eval_only_on_a100_80gb.remote() if eval_only else run_v225_on_a100_80gb.remote()
    wall_s = round(time.perf_counter() - t0, 2)
    # Modal A100-80GB list rate: $2.50/hr ($0.00069444/s)
    est_usd = round((res["elapsed_s"] / 3600.0) * 2.50, 4)

    _RESULTS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    _CKPT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in res["text_files"].items():
        if not fname.endswith(".log"):
            (_RESULTS_LOCAL_DIR / fname).write_text(content, encoding="utf-8")
        (_CKPT_LOCAL_DIR / fname).write_text(content, encoding="utf-8")

    dl = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "get",
            "--force",
            "v225-inkling-svd-hub-out",
            "/v225_run",
            str(_CKPT_LOCAL_DIR),
        ],
        check=False,
    )
    if dl.returncode != 0:
        print(f"[WARN] modal volume get returned {dl.returncode}", file=sys.stderr)
    nested_dir = _CKPT_LOCAL_DIR / "v225_run"
    if nested_dir.is_dir():
        for p in nested_dir.iterdir():
            dest = _CKPT_LOCAL_DIR / p.name
            if p.is_file():
                p.replace(dest)
        nested_dir.rmdir()

    print(
        f"Modal v2.2.5 Inkling SVD Hub finished: rc={res['returncode']} gpu_elapsed_s={res['elapsed_s']} "
        f"wall_s={wall_s} est_a100_80gb_usd=${est_usd:.4f} files={res['saved_files']}"
    )
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic-dry-run", action="store_true")
    args = p.parse_args()
    if args.synthetic_dry_run:
        proc = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "benchmarks/v225/train_eval_v225_inkling_svd_hub.py"),
                "--synthetic-dry-run",
            ],
            check=False,
        )
        raise SystemExit(proc.returncode)
    print("Run via: modal run benchmarks/v225/run_v225_svd_hub_modal.py")
