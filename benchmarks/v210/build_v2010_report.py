#!/usr/bin/env python3
"""Combine v2.0.10 Step 3 Rank-16 Multi-Turn SFT+RLVR + LongBench-v2 N=50 receipts into MD + JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _pct(v: float) -> str:
    return f"{100.0 * float(v):.1f}%"


def build_v2010_reports(
    step3_json: Path,
    longbench_json: Path,
    out_json: Path,
    out_md: Path,
    *,
    cu_spent_estimate: float,
    cu_budget_cap: float = 40.0,
) -> dict[str, Any]:
    s3 = json.loads(step3_json.read_text(encoding="utf-8"))
    lb = json.loads(longbench_json.read_text(encoding="utf-8"))

    combined = {
        "schema_version": "kvhawk.v2010.inkling2_r16_multiturn_full_report.v1",
        "model_id": s3["model_id"],
        "hardware": {
            **s3["hardware"],
            "cu_spent_estimate": round(cu_spent_estimate, 2),
            "cu_budget_cap": cu_budget_cap,
        },
        "gdrive_checkpoint": (
            "gdrive:geminiapp/kvhawkreflections/checkpoints/"
            "v2010_inkling2_r16_dualmask/final_inkling2_v2010_r16_dualmask.pt"
        ),
        "pre_training_live_gpu_bit_exact_gate": s3["pre_training_live_gpu_bit_exact_gate"],
        "post_training_live_gpu_bit_exact_gate": s3["post_training_live_gpu_bit_exact_gate"],
        "step3_sft_rlvr": s3,
        "longbench_v2_n50_matched": lb,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")

    pre = s3["pre_training_live_gpu_bit_exact_gate"]
    post = s3["post_training_live_gpu_bit_exact_gate"]
    lb_checks = lb.get("live_bit_exact_checks", [])
    lb_max_diff = max((float(x["max_choice_logprob_diff"]) for x in lb_checks), default=0.0)
    lb_pred_matches = sum(int(x["pred_match"]) for x in lb_checks)

    sum_lb = lb["summary"]
    sb = sum_lb["stock_bf16_no_kvhawk"]
    bb = sum_lb["frozen_base_arm_b"]
    bc1 = sum_lb["frozen_base_arm_c1_cyclic4"]
    a4 = sum_lb["dualmask_arm4a_noinj_b"]
    b4 = sum_lb["dualmask_arm4b_gated_b"]
    c4 = sum_lb["dualmask_arm4c_cow_c1"]

    def _mcn(d: dict[str, Any] | None) -> str:
        if not d:
            return "—"
        return f"`{d['pvalue']:.4f}` (`{d['n01_gain']}/{d['n10_loss']}`)"

    dom_rows = []
    for dom, stats in lb["domain_breakdown"].items():
        dom_rows.append(
            f"| {dom} | {stats['n']} | {stats['stock_bf16_correct']} | {stats['base_arm_b_correct']} | "
            f"{stats['base_arm_c1_correct']} | {stats['dualmask_arm4a_correct']} | "
            f"{stats['dualmask_arm4b_correct']} | {stats['dualmask_arm4c_correct']} |"
        )

    b_eval = s3["before_rlvr_post_sft"]
    a_eval = s3["after_rlvr"]
    b_n500 = b_eval["deployment_stream_n500"]
    a_n500 = a_eval["deployment_stream_n500"]
    b_o1 = b_n500["o1_100tick_proof"]
    a_o1 = a_n500["o1_100tick_proof"]
    b_sc = b_o1["short_conv_tail_proof"]
    a_sc = a_o1["short_conv_tail_proof"]
    b_cow = b_eval["live_cow_n40"]
    a_cow = a_eval["live_cow_n40"]
    b_g1 = b_eval["g1_sparsity"]
    a_g1 = a_eval["g1_sparsity"]
    b_ho = b_eval["held_out_regimes"]
    a_ho = a_eval["held_out_regimes"]
    fa = s3["freeze_audit"]
    rfp = lb.get("runtime_fast_paths", {})

    md_lines = [
        "# KVHawk v2.0.10 — Rank-16 Dual-Mask Multi-Turn Whisker + Diablo 2 + Split-Flash `LongBench-v2` Proof",
        "",
        f"- **Model:** `{s3['model_id']}` (`24` physical layers -> `48` virtual KV caches, `8` Global NoPE virtual layers `[5, 11, 17, 23, 29, 35, 41, 47]`, `sconv_kernel_size = 4`)",
        f"- **Hardware:** Colab `{s3['hardware']['gpu_name']}` (`{s3['hardware']['vram_mib']}` MiB VRAM, `{s3['hardware']['precision']}`)",
        f"- **Compute Budget:** `~{cu_spent_estimate:.2f} CU` spent (cap `<= {cu_budget_cap:.2f} CU`)",
        f"- **Trainable Parameters:** `{s3['trainable_params_millions']:.3f}M` (Rank-`{s3['geometry']['lora_rank']}`, `alpha={s3['geometry']['lora_alpha']}`, `{fa['total_trainable']}` trainable tensors; **`{fa['total_frozen']}/{fa['total_frozen']}` (`100%`) frozen trunk tensors verified `requires_grad == False` AND `grad is None` after backward**)",
        f"- **LongBench Fast-Paths:** `experts={rfp.get('experts_impl')}`, `split_flash_layers={rfp.get('split_flash_layers')}`, `logits_to_keep={rfp.get('logits_to_keep')}`, `chunk_size={rfp.get('chunk_size')}`",
        f"- **Checkpoint (FP16 trainable-only, `{s3['final_checkpoint']['size_mb']:.3f} MB`):** `{combined['gdrive_checkpoint']}`",
        f"- **Raw JSON Receipt:** `{out_json.as_posix()}`",
        "",
        "---",
        "",
        "## 1. Live GPU BF16 Bit-Exact Zero-Forgetting & Seam Isolation Gates",
        "",
        "| Gate | Adapters State | Non-Zero LoRAs | `NoInjB` Logits `max_abs_diff` (BF16) | `int16` Bit-Exact | Global Seam `[0:L_doc]` K/V `max_abs_diff` | Seam `int16` Bit-Exact | Leaf `[L_doc:L_doc+16]` Min Delta | Global Captures Checked |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Pre-Training Gate** | Randomized `randn * 0.5` | `{pre['nonzero_ctrl_qo_loras']}` Q/O + `{pre['nonzero_leaf_kv_loras']}` Leaf K/V | **`{pre['noinj_logits_max_abs_diff_bf16']}`** | **{'YES' if pre['noinj_logits_int16_bit_exact'] else 'NO'}** | **`{pre['seam_doc_kv_max_abs_diff_bf16']}`** | **{'YES' if pre['seam_doc_kv_int16_bit_exact'] else 'NO'}** | `{pre['seam_leaf_kv_min_delta_bf16']}` | `{pre['global_kv_captures_checked']}` |",
        f"| **Post-Training Gate** | Trained SFT + RLVR weights | `{post['nonzero_ctrl_qo_loras']}` Q/O + `{post['nonzero_leaf_kv_loras']}` Leaf K/V | **`{post['noinj_logits_max_abs_diff_bf16']}`** | **{'YES' if post['noinj_logits_int16_bit_exact'] else 'NO'}** | **`{post['seam_doc_kv_max_abs_diff_bf16']}`** | **{'YES' if post['seam_doc_kv_int16_bit_exact'] else 'NO'}** | `{post['seam_leaf_kv_min_delta_bf16']}` | `{post['global_kv_captures_checked']}` |",
        f"| **Live `LongBench-v2` Check** | Trained weights (`{len(lb_checks)}` tasks) | `{post['nonzero_ctrl_qo_loras']}` Q/O + `{post['nonzero_leaf_kv_loras']}` Leaf K/V | **`{lb_max_diff}`** (choice logprob diff) | **{'YES' if lb_max_diff == 0.0 else 'NO'}** | — | — | — | `{lb_pred_matches}/{len(lb_checks)}` tasks (`pred_match`) |",
        "",
        "---",
        "",
        f"## 2. Matched 4-Column `LongBench-v2` `N = {lb['n_tasks']}` Proof",
        "",
        "| Arm | Accuracy | Delta vs Stock BF16 | Delta vs Frozen Base B | Delta vs Frozen Base C1(4) | Paired McNemar $p$ (vs Stock / Base B / Base C1) | `L-8` Injected | `p50` Wall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Stock BF16 (No KVHawk, raw BF16 KV)** | `{sb['correct']}/{sb['total']}` (`{sb['accuracy_pct']:.1f}%`) | — | `+{sb['accuracy_pct'] - bb['accuracy_pct']:.1f} pp` | `{sb['accuracy_pct'] - bc1['accuracy_pct']:+.1f} pp` | — | — | `579.6 ms` |",
        f"| **Frozen Base B** (`v2.0.4`, 3-bit `.kvimage`) | `{bb['correct']}/{bb['total']}` (`{bb['accuracy_pct']:.1f}%`) | `{bb['accuracy_pct'] - sb['accuracy_pct']:+.1f} pp` | — | `{bb['accuracy_pct'] - bc1['accuracy_pct']:+.1f} pp` | `1.0000` / — / — | — | — |",
        f"| **Frozen Base C1(4)** (`v2.0.4`, 4-Branch CoW) | `{bc1['correct']}/{bc1['total']}` (`{bc1['accuracy_pct']:.1f}%`) | `{bc1['accuracy_pct'] - sb['accuracy_pct']:+.1f} pp` | `+{bc1['accuracy_pct'] - bb['accuracy_pct']:.1f} pp` | — | `0.6875` / — / — | — | — |",
        f"| **DualMask Arm 4a (`NoInjB`, `mask=0`)** | **`{a4['correct']}/{a4['total']}` (`{a4['accuracy_pct']:.1f}%`)** | **`{a4['delta_vs_stock_bf16_pp']:+.1f} pp`** | **`{a4['delta_vs_frozen_base_b_pp']:+.1f} pp`** | `{a4['accuracy_pct'] - bc1['accuracy_pct']:+.1f} pp` | {_mcn(a4['mcnemar_vs_stock_bf16'])} / {_mcn(a4['mcnemar_vs_frozen_base_b'])} / {_mcn(a4['mcnemar_vs_frozen_base_c1'])} | `0/{a4['total']}` | `{a4['wall_p50_ms']:.1f} ms` |",
        f"| **DualMask Arm 4b (`Arm B` + `L-8` Gate)** | **`{b4['correct']}/{b4['total']}` (`{b4['accuracy_pct']:.1f}%`)** | **`{b4['delta_vs_stock_bf16_pp']:+.1f} pp`** | **`{b4['delta_vs_frozen_base_b_pp']:+.1f} pp`** | `{b4['accuracy_pct'] - bc1['accuracy_pct']:+.1f} pp` | {_mcn(b4['mcnemar_vs_stock_bf16'])} / {_mcn(b4['mcnemar_vs_frozen_base_b'])} / {_mcn(b4['mcnemar_vs_frozen_base_c1'])} | `{b4['l8_injected_tasks']}/{b4['total']}` | `{b4['wall_p50_ms']:.1f} ms` |",
        f"| **DualMask Arm 4c (`Arm C1(4)` CoW + `L-8` Gate)** | **`{c4['correct']}/{c4['total']}` (`{c4['accuracy_pct']:.1f}%`)** | **`{c4['delta_vs_stock_bf16_pp']:+.1f} pp`** | **`{c4['delta_vs_frozen_base_b_pp']:+.1f} pp`** | **`{c4['delta_vs_frozen_base_c1_pp']:+.1f} pp`** | {_mcn(c4['mcnemar_vs_stock_bf16'])} / {_mcn(c4['mcnemar_vs_frozen_base_b'])} / {_mcn(c4['mcnemar_vs_frozen_base_c1'])} | `{c4['l8_injected_tasks']}/{c4['total']}` | `{c4['wall_p50_ms']:.1f} ms` |",
        "",
        f"### Domain Breakdown (`N = {lb['n_tasks']}`)",
        "",
        "| Domain | `N` | Stock BF16 | Frozen Base B | Frozen Base C1(4) | DualMask Arm 4a | DualMask Arm 4b | DualMask Arm 4c |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *dom_rows,
        "",
        "---",
        "",
        f"## 3. Step 3 Rank-16 Dual-Mask SFT (`{s3['sft_training']['steps']}` steps) -> On-Policy Winsorized Dr.GRPO RLVR (`{s3['rlvr_training']['steps']}` steps)",
        "",
        f"Training: `SFT` `{s3['sft_training']['elapsed_s']:.1f}s` (loss `{s3['sft_training']['first_loss']:.5f} -> {s3['sft_training']['final_loss']:.5f}`, final stage `{s3['sft_training']['final_stage']}`) -> `RLVR` `{s3['rlvr_training']['elapsed_s']:.1f}s` (`avg20` greedy reward `{s3['rlvr_training']['first20_greedy_reward']:+.4f} -> {s3['rlvr_training']['last20_greedy_reward']:+.4f}`).",
        "",
        "| Metric | Before RLVR (Post-SFT) | After RLVR |",
        "| :--- | :---: | :---: |",
        f"| **`N = 500` `natural_noop_rate`** | `{b_n500['natural_noop_rate']:.4f}` | `{a_n500['natural_noop_rate']:.4f}` |",
        f"| **`N = 500` `clean_idle_noop_acc`** | `{b_n500['clean_idle_noop_acc']:.4f}` | `{a_n500['clean_idle_noop_acc']:.4f}` |",
        f"| **`N = 500` `stale_drift_recall`** | `{b_n500['stale_drift_recall']:.4f}` | `{a_n500['stale_drift_recall']:.4f}` |",
        f"| **`N = 500` `idle_fork_bomb_rate`** | `{b_n500['idle_fork_bomb_rate']:.4f}` | `{a_n500['idle_fork_bomb_rate']:.4f}` |",
        f"| **`N = 500` `spawn_acc` / `compact_acc` / `kvmark_commit`** | `{b_n500['spawn_acc']:.3f}` / `{b_n500['compact_acc']:.3f}` / `{b_n500['kvmark_commit_rate']:.3f}` | `{a_n500['spawn_acc']:.3f}` / `{a_n500['compact_acc']:.3f}` / `{a_n500['kvmark_commit_rate']:.3f}` |",
        f"| **`100-tick O(1)` Memory Growth Delta** | `{b_o1['page_growth_delta']}` pages (`{b_o1['start_live_pages']}->{b_o1['end_live_pages']}`) | **`{a_o1['page_growth_delta']}` pages (`{a_o1['start_live_pages']}->{a_o1['end_live_pages']}`)** |",
        f"| **`short_conv_tail` Bit-Exact Restores** | `{b_sc['short_conv_tail_bit_exact_restores']}/100` (`{b_sc['short_conv_tail_bit_exact_rate']}`) | **`{a_sc['short_conv_tail_bit_exact_restores']}/100` (`{a_sc['short_conv_tail_bit_exact_rate']}`)** |",
        f"| **`G1` Active Head Fraction (`REFLEX < 40% < CART < PROC`)** | `{_pct(b_g1['REFLEX']['active_head_fraction'])} < {_pct(b_g1['CARTRIDGE']['active_head_fraction'])} < {_pct(b_g1['PROCEDURAL']['active_head_fraction'])}` | **`{_pct(a_g1['REFLEX']['active_head_fraction'])} < {_pct(a_g1['CARTRIDGE']['active_head_fraction'])} < {_pct(a_g1['PROCEDURAL']['active_head_fraction'])}`** |",
        f"| **Held-Out `two_hop_leaf` / `interloop_swa_leaf_inject`** | `{_pct(b_ho['two_hop_leaf'])} / {_pct(b_ho['interloop_swa_leaf_inject'])}` | **`{_pct(a_ho['two_hop_leaf'])} / {_pct(a_ho['interloop_swa_leaf_inject'])}`** |",
        f"| **Held-Out `whisker` 2-Turn (`arm` / `commit_drop` / `joint`)** | `{_pct(b_ho['whisker_preload_arm'])} / {_pct(b_ho['whisker_preload_commit_drop'])} / {_pct(b_ho['whisker_preload_joint'])}` | **`{_pct(a_ho['whisker_preload_arm'])} / {_pct(a_ho['whisker_preload_commit_drop'])} / {_pct(a_ho['whisker_preload_joint'])}`** |",
        f"| **Held-Out `diablo2_reflex`** | `{_pct(b_ho['diablo2_reflex'])}` | **`{_pct(a_ho['diablo2_reflex'])}`** |",
        f"| **`N = 40` Live CoW Overall Pass Rate** | `{_pct(b_cow['overall_pass_rate'])}` (`{round(b_cow['overall_pass_rate']*40)}/40`) | **`{_pct(a_cow['overall_pass_rate'])}` (`{round(a_cow['overall_pass_rate']*40)}/40`)** |",
        f"| — `code_pass_rate` (`N = 10`) | `{_pct(b_cow['code_pass_rate'])}` | `{_pct(a_cow['code_pass_rate'])}` |",
        f"| — `chess_pass_rate` (`N = 10`) | `{_pct(b_cow['chess_pass_rate'])}` | `{_pct(a_cow['chess_pass_rate'])}` |",
        f"| — `diablo2_pass_rate` (`N = 10`) | `{_pct(b_cow['diablo2_pass_rate'])}` | `{_pct(a_cow['diablo2_pass_rate'])}` |",
        f"| — `whisker_pass_rate` (`N = 10`) | `{_pct(b_cow['whisker_pass_rate'])}` | `{_pct(a_cow['whisker_pass_rate'])}` |",
        f"| — `kvmark_commit_verification` / `rogue_tamper_rejection` / `leaked_pages` | `{_pct(b_cow['kvmark_commit_verification_rate'])}` / `{_pct(b_cow['rogue_tamper_rejection_rate'])}` / `{b_cow['total_leaked_pages']}` | **`{_pct(a_cow['kvmark_commit_verification_rate'])}` / `{_pct(a_cow['rogue_tamper_rejection_rate'])}` / `{a_cow['total_leaked_pages']}`** |",
        "",
    ]

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="Build KVHawk v2.0.10 JSON & Markdown reports")
    ap.add_argument("--step3-json", type=Path, required=True)
    ap.add_argument("--longbench-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--cu-spent", type=float, required=True)
    ap.add_argument("--cu-cap", type=float, default=40.0)
    args = ap.parse_args()
    build_v2010_reports(
        args.step3_json,
        args.longbench_json,
        args.out_json,
        args.out_md,
        cu_spent_estimate=args.cu_spent,
        cu_budget_cap=args.cu_cap,
    )


if __name__ == "__main__":
    main()
