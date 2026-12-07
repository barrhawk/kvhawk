#!/usr/bin/env python3
"""Modal H100 runner for KVHawk v2.4.3b (`E4B <-> 6-Band PLS Hub <-> Qwen/Qwen3-8B`).

Supports `--dry-run-cpu` locally (0.00 CU / $0.00) and live `H100` (`timeout=5400`,
hard cap <= $3.50, `kvhawk-hf-cache` + `v243b-qwen3-out` volumes).
"""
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
_CKPT_LOCAL_DIR = Path.home() / "kaggle-data" / "v243b_pls_e4b_qwen3_ckpt"
_RESULTS_LOCAL_DIR = _REPO_ROOT / "results"
H100_USD_PER_HOUR = 3.95
HARD_CAP_USD = 3.50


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


app = modal.App("kvhawk-v243b-pls-hub-e4b-qwen3")
out_vol = modal.Volume.from_name("v243b-qwen3-out", create_if_missing=True)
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
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(_REPO_ROOT / "src"), "/workspace/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(_REPO_ROOT / "benchmarks"), "/workspace/benchmarks", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(_REPO_ROOT / "scripts"), "/workspace/scripts", ignore=["**/__pycache__", "**/*.pyc"])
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
    gpu="H100",
    image=image,
    volumes={
        "/out_vol": out_vol,
        "/root/.cache/huggingface": hf_vol,
    },
    secrets=_secrets,
    timeout=5400,
)
def run_v243b_on_h100(
    num_bands: int = 6,
    stage1_bf16_steps: int = 500,
    stage1_qat_steps: int = 300,
) -> dict:
    """Train & strict-evaluate `v2.4.3b` (`E4B <-> 6-Band PLS Hub <-> Qwen3-8B`) on Modal H100."""
    import contextlib

    t0 = time.perf_counter()
    out_dir = Path("/out_vol/v243b_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "v243b_pls_run.log"

    if "/workspace/src" not in sys.path:
        sys.path.insert(0, "/workspace/src")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace"

    sha_cmd = ["sha256sum", "-c", "/workspace/benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256"]
    grade_script = Path("/workspace/scripts/grade_v228_phase2.py")
    jsonl_path = out_dir / "v243b_pls_strict_examples.jsonl"

    class _Tee:
        def __init__(self, stream, fp) -> None:
            self._s = stream
            self._fp = fp

        def write(self, data: str) -> int:
            self._s.write(data)
            self._s.flush()
            self._fp.write(data)
            self._fp.flush()
            return len(data)

        def flush(self) -> None:
            self._s.flush()
            self._fp.flush()

    rc = 0
    with log_path.open("w", encoding="utf-8") as log_f:
        rc = _run_stream(sha_cmd, env, log_f)
        if rc == 0:
            from benchmarks.v243.train_eval_v243b_pls_e4b_qwen3 import V243bTrainConfig, run_live_v243b

            cfg = V243bTrainConfig(
                num_bands=int(num_bands),
                stage1_bf16_steps=int(stage1_bf16_steps),
                stage1_qat_steps=int(stage1_qat_steps),
            )
            tee_out = _Tee(sys.stdout, log_f)
            tee_err = _Tee(sys.stderr, log_f)
            with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                run_live_v243b(output_dir=out_dir, cfg=cfg, on_commit=out_vol.commit)
            out_vol.commit()
            hf_vol.commit()

        if rc == 0 and grade_script.exists() and jsonl_path.exists():
            for base_arm in ("wrong_cartridge", "seam_only"):
                _run_stream(
                    [
                        sys.executable,
                        str(grade_script),
                        "--jsonl",
                        str(jsonl_path),
                        "--eval-script",
                        "/workspace/benchmarks/v228/eval_kvlight_strict.py",
                        "--baseline-arm",
                        base_arm,
                    ],
                    env,
                    log_f,
                )
        out_vol.commit()
        hf_vol.commit()

    elapsed_s = round(time.perf_counter() - t0, 2)
    est_usd = round((elapsed_s / 3600.0) * H100_USD_PER_HOUR, 4)
    text_files: dict[str, str] = {}
    for fname in (
        "v243b_pls_train_summary.json",
        "v243b_pls_strict_report.json",
        "V243B_PLS_STRICT_REPORT.md",
        "v243b_pls_strict_examples.jsonl",
        "v243b_pls_run.log",
    ):
        fp = out_dir / fname
        if fp.exists():
            text_files[fname] = fp.read_text(encoding="utf-8")

    return {
        "returncode": rc,
        "elapsed_s": elapsed_s,
        "est_usd": est_usd,
        "saved_files": sorted(p.name for p in out_dir.iterdir()),
        "text_files": text_files,
    }


@app.local_entrypoint()
def main(
    dry_run_cpu: bool = False,
    num_bands: int = 6,
    stage1_bf16_steps: int = 500,
    stage1_qat_steps: int = 300,
) -> None:
    if dry_run_cpu:
        proc = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "benchmarks/v243/train_eval_v243b_pls_e4b_qwen3.py"),
                "--dry-run-cpu",
            ],
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
        return

    t0 = time.perf_counter()
    res = run_v243b_on_h100.remote(
        num_bands=num_bands,
        stage1_bf16_steps=stage1_bf16_steps,
        stage1_qat_steps=stage1_qat_steps,
    )
    wall_s = round(time.perf_counter() - t0, 2)
    print(
        f"[v243b Modal H100 complete] rc={res['returncode']} gpu_s={res['elapsed_s']} wall_s={wall_s} "
        f"est_usd=${res['est_usd']:.4f} (cap=${HARD_CAP_USD:.2f}) files={res['saved_files']}",
        flush=True,
    )

    _RESULTS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    _CKPT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, txt in res["text_files"].items():
        if not fname.endswith(".log"):
            (_RESULTS_LOCAL_DIR / fname).write_text(txt, encoding="utf-8")
        (_CKPT_LOCAL_DIR / fname).write_text(txt, encoding="utf-8")

    dl = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "get",
            "--force",
            "v243b-qwen3-out",
            "/v243b_run",
            str(_CKPT_LOCAL_DIR),
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    print(f"[modal volume get] rc={dl.returncode}\n{dl.stdout}\n{dl.stderr}", flush=True)
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Modal H100 runner for KVHawk v2.4.3b PLS Hub (E4B <-> Qwen3-8B)")
    p.add_argument("--dry-run-cpu", "--synthetic-dry-run", dest="dry_run_cpu", action="store_true")
    args = p.parse_args()
    if args.dry_run_cpu:
        proc = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "benchmarks/v243/train_eval_v243b_pls_e4b_qwen3.py"),
                "--dry-run-cpu",
            ],
            check=False,
        )
        raise SystemExit(proc.returncode)
    print("Use `modal run benchmarks/v243/run_v243b_qwen3_modal.py` for H100 or pass `--dry-run-cpu`.", flush=True)
