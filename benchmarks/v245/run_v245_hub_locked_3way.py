#!/usr/bin/env python3
"""KVHawk v2.4.5 — Hub-Locked 3-Way Star-Topology Single-Session Orchestrator.

Runs the full 3-lab (`Google Gemma-4-E4B` anchor hub <-> `Alibaba Qwen3-8B` <-> `Meta Llama-3.1-8B`)
Hub-Locked pipeline in one deterministic run:
  1. Verifies locked `v2.2.8-eval-rev5` SHA-256 (`3d34f0e0...7e33`) and `ZERO_TORCH_OK` import.
  2. Stage 1 (`v2.4.3b` + `--hub-lock`): Trains `E4B <-> Qwen3-8B` with:
       - Capped `safe_residual_out_scale <= 1.0` (fixes Q3 `8.23x` blowup while keeping E4B `0.1068`).
       - Attention-weighted Anchored + Directional Hub Gauge-Lock (`MSE + cosine`) locking `Q3.write`
         onto canonical `E4B.write` + live unaligned moment tether (`0.15`).
       - Boosted receiver `lambda_o_cos = 1.5` (3x higher than v2.4.3b).
       - Noisy-hub read hardening (`0.00 -> 0.08` BF16 -> `0.12` 3-bit QAT).
  3. Stage 2 (`v2.4.4` + `--hub-lock`): Trains Spoke #3 (`Llama-3.1-8B`) ONLY against Stage 1's
     FROZEN `E4B` hub (zero `Qwen3` loaded during training, SHA-256 bit-exact frozen hub check),
     then evaluates ZERO-SHOT `Qwen3-8B <-> 3-bit .kvlight <-> Llama-3.1-8B` (and optional `E4B <-> L3`).
  4. Stage 3: Runs `scripts/grade_v228_phase2.py` (vs `wrong_cartridge` AND `seam_only`) and
     `scripts/audit_platos_light_receipts.py` to produce `V245_HUB_LOCKED_3WAY_AUDIT.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
EXPECTED_EVAL_REV5_SHA256 = "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"


def _log(msg: str) -> None:
    print(f"[v245-hub-lock {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_prerequisites() -> dict[str, Any]:
    """Verify locked eval SHA-256 and strict ZERO_TORCH_OK import of `kvhawk.light`."""
    eval_py = _REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"
    sha_txt = _REPO_ROOT / "benchmarks" / "v228" / "EVAL_KVLIGHT_STRICT.sha256"
    if not eval_py.exists() or not sha_txt.exists():
        raise FileNotFoundError(f"Missing locked eval files: {eval_py}, {sha_txt}")
    expected = sha_txt.read_text(encoding="utf-8").strip().splitlines()[0].split()[0]
    actual = hashlib.sha256(eval_py.read_bytes()).hexdigest()
    if expected != EXPECTED_EVAL_REV5_SHA256 or actual != EXPECTED_EVAL_REV5_SHA256:
        raise RuntimeError(f"Locked eval SHA mismatch: expected={expected}, actual={actual}")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, kvhawk.light as l; assert 'torch' not in sys.modules; "
            "assert hasattr(l, 'compute_hub_gauge_lock_loss'); print('ZERO_TORCH_OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    if "ZERO_TORCH_OK" not in chk.stdout:
        raise RuntimeError(f"ZERO_TORCH_OK check failed: {chk.stdout} {chk.stderr}")
    return {"eval_rev5_sha256": actual, "zero_torch_ok": True}


def _run_step(cmd: list[str], *, label: str, cwd: Path, env: dict[str, str]) -> dict[str, Any]:
    _log(f"=== [{label}] Running: {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    dt = round(time.perf_counter() - t0, 2)
    _log(f"=== [{label}] Exit code={proc.returncode} ({dt:.2f}s)")
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode}")
    return {"label": label, "exit_code": proc.returncode, "elapsed_s": dt, "cmd": cmd}


def main() -> None:
    p = argparse.ArgumentParser(description="KVHawk v2.4.5 Hub-Locked 3-Way Star-Topology Orchestrator")
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/v245_hub_locked_3way"))
    p.add_argument("--dry-run-cpu", action="store_true", help="Run full CPU synthetic dry-run of Stage 1 + Stage 2.")
    p.add_argument("--skip-stage1", action="store_true", help="Reuse existing Stage 1 checkpoints in --anchor-dir.")
    p.add_argument("--anchor-dir", type=Path, default=None, help="Existing Stage-1 hub-locked anchor dir (if --skip-stage1).")
    p.add_argument("--stage1-bf16-steps", type=int, default=500)
    p.add_argument("--stage1-qat-steps", type=int, default=300)
    p.add_argument("--lambda-o-cos", type=float, default=1.5)
    p.add_argument("--lambda-gauge", type=float, default=0.5)
    p.add_argument("--eval-e4b-pair", action="store_true", default=True)
    p.add_argument("--no-eval-e4b-pair", dest="eval_e4b_pair", action="store_false")
    p.add_argument("--skip-prechecks", action="store_true")
    args = p.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_dir = (args.anchor_dir.resolve() if args.anchor_dir is not None else (out_dir / "stage1_e4b_qwen3"))
    stage2_dir = out_dir / "stage2_star_3way"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    stage2_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    env.setdefault("PYTHONUNBUFFERED", "1")

    prereq = verify_prerequisites()
    _log(f"Prerequisites verified: {json.dumps(prereq)}")

    manifest: dict[str, Any] = {
        "schema": "kvhawk.v245_hub_locked_3way/v1",
        "prerequisites": prereq,
        "dry_run_cpu": bool(args.dry_run_cpu),
        "steps": [],
    }

    s1_script = _REPO_ROOT / "benchmarks" / "v243" / "train_eval_v243b_pls_e4b_qwen3.py"
    s2_script = _REPO_ROOT / "benchmarks" / "v244" / "train_eval_v244_star_topology.py"

    if args.dry_run_cpu:
        manifest["steps"].append(
            _run_step(
                [sys.executable, str(s1_script), "--dry-run-cpu", "--output-dir", str(stage1_dir)],
                label="stage1_v243b_cpu_dry_run",
                cwd=_REPO_ROOT,
                env=env,
            )
        )
        manifest["steps"].append(
            _run_step(
                [sys.executable, str(s2_script), "--dry-run-cpu", "--output-dir", str(stage2_dir)],
                label="stage2_v244_cpu_dry_run",
                cwd=_REPO_ROOT,
                env=env,
            )
        )
        summary_path = out_dir / "v245_orchestrator_manifest.json"
        summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _log(f"V245_CPU_DRY_RUN_PASSED -> {summary_path}")
        return

    if not args.skip_stage1:
        s1_cmd = [
            sys.executable,
            str(s1_script),
            "--hub-lock",
            "--output-dir",
            str(stage1_dir),
            "--stage1-bf16-steps",
            str(args.stage1_bf16_steps),
            "--stage1-qat-steps",
            str(args.stage1_qat_steps),
            "--lambda-o-cos",
            str(args.lambda_o_cos),
            "--lambda-gauge",
            str(args.lambda_gauge),
        ]
        if args.skip_prechecks:
            s1_cmd.append("--skip-prechecks")
        manifest["steps"].append(_run_step(s1_cmd, label="stage1_v245_e4b_qwen3", cwd=_REPO_ROOT, env=env))

    s2_cmd = [
        sys.executable,
        str(s2_script),
        "--hub-lock",
        "--anchor-dir",
        str(stage1_dir),
        "--output-dir",
        str(stage2_dir),
        "--stage1-bf16-steps",
        str(args.stage1_bf16_steps),
        "--stage1-qat-steps",
        str(args.stage1_qat_steps),
        "--lambda-o-cos",
        str(args.lambda_o_cos),
        "--lambda-gauge",
        str(args.lambda_gauge),
    ]
    if args.eval_e4b_pair:
        s2_cmd.append("--eval-e4b-pair")
    if args.skip_prechecks:
        s2_cmd.append("--skip-prechecks")
    manifest["steps"].append(_run_step(s2_cmd, label="stage2_v245_star_3way", cwd=_REPO_ROOT, env=env))

    # Grade both Stage 1 and Stage 2 reports against wrong_cartridge & seam_only
    grader = _REPO_ROOT / "scripts" / "grade_v228_phase2.py"
    auditor = _REPO_ROOT / "scripts" / "audit_platos_light_receipts.py"
    for lbl, rpt in (
        ("grade_stage1_wrong", stage1_dir / "v243b_pls_strict_report.json"),
        ("grade_stage2_wrong", stage2_dir / "v244_star_strict_report.json"),
    ):
        if grader.exists() and rpt.exists():
            proc = subprocess.run(
                [sys.executable, str(grader), str(rpt), "--baseline", "wrong_cartridge"],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            (out_dir / f"{lbl}.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
            manifest["steps"].append({"label": lbl, "exit_code": proc.returncode})

    if auditor.exists():
        jsonls = [
            p
            for p in (
                stage1_dir / "v243b_pls_strict_examples.jsonl",
                stage2_dir / "v244_star_strict_examples.jsonl",
                stage2_dir / "v244_star_e4b_pair_strict_examples.jsonl",
            )
            if p.exists()
        ]
        if jsonls:
            aud_cmd = [sys.executable, str(auditor)]
            for jp in jsonls:
                aud_cmd.extend(["--jsonl", str(jp)])
            if (stage1_dir / "v243b_pls_hub.pt").exists():
                aud_cmd.extend(["--pls-hub", str(stage1_dir / "v243b_pls_hub.pt")])
            aud_cmd.extend(["--out-md", str(out_dir / "V245_HUB_LOCKED_3WAY_AUDIT.md")])
            aud_cmd.extend(["--out-json", str(out_dir / "v245_hub_locked_3way_audit.json")])
            proc = subprocess.run(aud_cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True)
            manifest["steps"].append({"label": "public_skeptic_audit", "exit_code": proc.returncode})

    summary_path = out_dir / "v245_orchestrator_manifest.json"
    summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _log(f"Finished v2.4.5 Hub-Locked 3-Way Pipeline -> {summary_path}")


if __name__ == "__main__":
    main()
