#!/usr/bin/env python3
"""Modal A100-40GB runner for KVHawk v2.3.4 Stage-1 Resume from v2.3.2 Pointwise SVD-Hub."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
_V232_CKPT_DIR = Path.home() / "kaggle-data" / "v232_svd_hub_ckpt"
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


app = modal.App("kvhawk-v234-stage1-from-v232")
out_vol = modal.Volume.from_name("v234-stage1-from-v232-out", create_if_missing=True)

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
    .add_local_dir(str(_REPO_ROOT / "scripts"), "/workspace/scripts", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(_V232_CKPT_DIR), "/workspace/v232_svd_hub_ckpt")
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
    volumes={"/out_vol": out_vol},
    secrets=_secrets,
    timeout=1350,
)
def run_v234_on_a100() -> dict:
    """Resume Stage-1 directly from v2.3.2 pointwise SVD-Hub checkpoints on A100-40GB."""
    t0 = time.perf_counter()
    out_dir = Path("/out_vol/v234_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "v234_stage1_run.log"

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace"

    e2b_out = out_dir / "v234_stage1_e2b_kvkey_fp16.pt"
    e4b_out = out_dir / "v234_stage1_e4b_kvkey_fp16.pt"
    hub_out = out_dir / "v234_stage1_frozen_hub.pt"

    train_cmd = [
        sys.executable,
        "/workspace/benchmarks/v231/train_v231_inverted_trickshot.py",
        "--full-cuda",
        "--resume-stage1-only",
        "--resume-e2b",
        "/workspace/v232_svd_hub_ckpt/v232_svd_hub_e2b_kvkey_fp16.pt",
        "--resume-e4b",
        "/workspace/v232_svd_hub_ckpt/v232_svd_hub_e4b_kvkey_fp16.pt",
        "--resume-hub",
        "/workspace/v232_svd_hub_ckpt/v232_svd_hub_frozen_hub.pt",
        "--stage1-bf16-steps",
        "500",
        "--stage1-qat-steps",
        "300",
        "--bf16-e2b-out",
        str(out_dir / "v234_stage1_bf16_e2b_kvkey_fp16.pt"),
        "--bf16-e4b-out",
        str(out_dir / "v234_stage1_bf16_e4b_kvkey_fp16.pt"),
        "--e2b-out",
        str(e2b_out),
        "--e4b-out",
        str(e4b_out),
        "--hub-out",
        str(hub_out),
        "--output-json",
        str(out_dir / "v234_stage1_train_summary.json"),
        "--skip-eval",
        "--skip-cave",
    ]
    eval_cmd = [
        sys.executable,
        "/workspace/benchmarks/v228/eval_kvlight_strict.py",
        "--e2b-checkpoint",
        str(e2b_out),
        "--e4b-checkpoint",
        str(e4b_out),
        "--seam-tokens",
        "48",
        "--output-json",
        str(out_dir / "v234_stage1_strict_report.json"),
        "--output-md",
        str(out_dir / "V234_STAGE1_STRICT_REPORT.md"),
        "--output-jsonl",
        str(out_dir / "v234_stage1_strict_examples.jsonl"),
    ]
    cave_cmd = [
        sys.executable,
        "/workspace/scripts/measure_platos_cave.py",
        "--checkpoint-dir",
        str(out_dir),
        "--e2b-ckpt",
        str(e2b_out),
        "--e4b-ckpt",
        str(e4b_out),
        "--hub-ckpt",
        str(hub_out),
        "--seam-tokens",
        "48",
        "--run-collapse-forensics",
        "--out-json",
        str(out_dir / "v234_stage1_cave_report.json"),
        "--out-md",
        str(out_dir / "V234_STAGE1_CAVE_REPORT.md"),
    ]

    with log_path.open("w", encoding="utf-8") as log_f:
        rc = _run_stream(train_cmd, env, log_f)
        out_vol.commit()
        if rc == 0:
            rc = _run_stream(eval_cmd, env, log_f)
            out_vol.commit()
        if rc == 0:
            rc = _run_stream(cave_cmd, env, log_f)
            out_vol.commit()

    elapsed_s = round(time.perf_counter() - t0, 2)
    out_vol.commit()

    text_files = {}
    for fname in (
        "v234_stage1_train_summary.json",
        "v234_stage1_strict_report.json",
        "V234_STAGE1_STRICT_REPORT.md",
        "v234_stage1_strict_examples.jsonl",
        "v234_stage1_cave_report.json",
        "V234_STAGE1_CAVE_REPORT.md",
        "v234_stage1_run.log",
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
    res = run_v234_on_a100.remote()
    wall_s = round(time.perf_counter() - t0, 2)
    # Modal A100-40GB list rate: $2.10/hr ($0.00058333/s)
    est_usd = round((res["elapsed_s"] / 3600.0) * 2.10, 4)

    _RESULTS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    _CKPT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in res["text_files"].items():
        if fname != "v234_stage1_run.log":
            (_RESULTS_LOCAL_DIR / fname).write_text(content, encoding="utf-8")
        (_CKPT_LOCAL_DIR / fname).write_text(content, encoding="utf-8")

    # Download all .pt checkpoints and files from Modal volume into _CKPT_LOCAL_DIR
    dl = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "get",
            "--force",
            "v234-stage1-from-v232-out",
            "/v234_run",
            str(_CKPT_LOCAL_DIR),
        ],
        check=False,
    )
    if dl.returncode != 0:
        print(f"[WARN] modal volume get returned {dl.returncode}", file=sys.stderr)

    print(
        f"Modal v2.3.4 finished: rc={res['returncode']} gpu_elapsed_s={res['elapsed_s']} "
        f"wall_s={wall_s} est_a100_40gb_usd=${est_usd:.4f} files={res['saved_files']}"
    )
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])
