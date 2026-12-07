#!/usr/bin/env python3
"""KVHawk v2.0.9 — Rank-16 Dual-Mask Zero-Forgetting `Inkling-2-Mini` SFT -> Dr.GRPO RLVR.

Reuses the exact v2.0.8 Dual-Mask Zero-Forgetting harness (`ControlMaskedQOLoRA`,
`SeamIsolatedShortConv`, `LeafPostConvKVLoRA`, `LMinus8UncertaintyGate`, `G1` router,
`CartridgeHop2Adapter`, 100% frozen trunk) while scaling LoRA capacity from Rank-8
(`alpha=16.0`) back to Rank-16 (`alpha=32.0`) and restoring the full `120` SFT / `90`
Winsorized Dr.GRPO RLVR schedule so both `0.0` BF16 bit-exact zero-forgetting AND
`>= 90%` Live CoW `N = 40` hold simultaneously in one unified checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (
    SCRIPT_DIR.parents[1]
    if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists()
    else Path.cwd()
)
for _p in (REPO_ROOT / "src", REPO_ROOT / "benchmarks" / "v208"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_inkling2_v208_dualmask as _v208  # noqa: E402

DEFAULT_V209_GDRIVE_CKPT_DIR = "gdrive:geminiapp/kvhawkreflections/checkpoints/v209_inkling2_r16_dualmask"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="KVHawk v2.0.9 Inkling-2-Mini Rank-16 Dual-Mask Zero-Forgetting SFT -> RLVR Pipeline"
    )
    p.add_argument("--model-id", default=_v208.INKLING2_MODEL_ID)
    p.add_argument("--live-gpu", action="store_true", help="Run full live GPU Bit-Exact Gate + Step 3 SFT -> RLVR")
    p.add_argument("--sft-steps", type=int, default=120)
    p.add_argument("--rlvr-steps", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-stream-n", type=int, default=500)
    p.add_argument("--eval-limit", type=int, default=40)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rlvr-lr", type=float, default=4e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--vocab-chunk-size", type=int, default=256)
    p.add_argument("--ckpt-interval-min", type=float, default=15.0)
    p.add_argument("--ckpt-path", type=Path, default=Path("/tmp/v209_inkling_ckpt/latest.pt"))
    p.add_argument(
        "--final-ckpt-path",
        type=Path,
        default=Path("/tmp/v209_inkling_ckpt/final_inkling2_v209_r16_dualmask.pt"),
    )
    p.add_argument("--gdrive-ckpt-dir", type=str, default=DEFAULT_V209_GDRIVE_CKPT_DIR)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--synthetic-dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=209)
    return p.parse_args()


def _tag_v209_receipt(receipt: dict[str, Any], *, mode: str, report_json: Path | None) -> dict[str, Any]:
    receipt["schema_version"] = (
        "kvhawk.v209.inkling2_r16_dualmask_synthetic_receipt.v1"
        if mode == "synthetic"
        else "kvhawk.v209.inkling2_r16_dualmask_step3_receipt.v1"
    )
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    args = parse_args()
    if args.synthetic_dry_run:
        receipt = _v208.run_v208_synthetic_dry_run(args)
        receipt = _tag_v209_receipt(receipt, mode="synthetic", report_json=args.report_json)
        print(json.dumps(receipt, indent=2), flush=True)
        return
    if args.live_gpu:
        receipt = _v208.run_v208_live_gpu_pipeline(args)
        receipt = _tag_v209_receipt(receipt, mode="live", report_json=args.report_json)
        print(json.dumps(receipt, indent=2), flush=True)
        return
    raise RuntimeError("Pass --live-gpu for live Colab GPU execution or --synthetic-dry-run for 0-CU CPU verification.")


if __name__ == "__main__":
    main()
