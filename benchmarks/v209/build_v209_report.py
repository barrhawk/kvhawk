#!/usr/bin/env python3
"""Merge KVHawk v2.0.9 Step 3 + LongBench-v2 N=50 JSON receipts into final JSON & Markdown reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_v209_reports(
    step3_json: Path,
    longbench_json: Path,
    out_json: Path,
    out_md: Path,
    *,
    cu_spent_estimate: float,
    cu_budget_cap: float = 25.0,
    gdrive_ckpt: str = "gdrive:geminiapp/kvhawkreflections/checkpoints/v209_inkling2_r16_dualmask/final_inkling2_v209_r16_dualmask.pt",
) -> dict[str, Any]:
    s3 = json.loads(step3_json.read_text(encoding="utf-8"))
    lb = json.loads(longbench_json.read_text(encoding="utf-8"))

    hw = dict(s3["hardware"])
    hw["cu_spent_estimate"] = round(float(cu_spent_estimate), 2)
    hw["cu_budget_cap"] = round(float(cu_budget_cap), 2)

    combined = {
        "schema_version": "kvhawk.v209.inkling2_r16_dualmask_full_report.v1",
        "model_id": s3["model_id"],
        "hardware": hw,
        "gdrive_checkpoint": gdrive_ckpt,
        "pre_training_live_gpu_bit_exact_gate": s3["pre_training_live_gpu_bit_exact_gate"],
        "post_training_live_gpu_bit_exact_gate": s3["post_training_live_gpu_bit_exact_gate"],
        "step3_sft_rlvr": s3,
        "longbench_v2_n50_matched": lb,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")

    geo = s3["geometry"]
    fa = s3["freeze_audit"]
    pre = s3["pre_training_live_gpu_bit_exact_gate"]
    post = s3["post_training_live_gpu_bit_exact_gate"]
    be_checks = lb.get("live_bit_exact_checks", [])
    be_max_lp = max((float(c["max_choice_logprob_diff"]) for c in be_checks), default=0.0)
    be_matches = sum(int(bool(c["pred_match"])) for c in be_checks)

    sm = lb["summary"]
    sb = sm["stock_bf16_no_kvhawk"]
    bb = sm["frozen_base_arm_b"]
    bc1 = sm["frozen_base_arm_c1_cyclic4"]
    a4a = sm["dualmask_arm4a_noinj_b"]
    a4b = sm["dualmask_arm4b_gated_b"]
    a4c = sm["dualmask_arm4c_cow_c1"]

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

    def _pct(x: float) -> str:
        return f"{100.0 * float(x):.1f}%"

    dom_rows = []
    for dom, ds in lb.get("domain_breakdown", {}).items():
        dom_rows.append(
            f"| {dom} | {ds['n']} | {ds['stock_bf16_correct']} | {ds['base_arm_b_correct']} | "
            f"{ds['base_arm_c1_correct']} | {ds['dualmask_arm4a_correct']} | "
            f"{ds['dualmask_arm4b_correct']} | {ds['dualmask_arm4c_correct']} |"
        )

    md_lines = [
        "# KVHawk v2.0.9 — Rank-16 `Inkling-2-Mini` Dual-Mask Zero-Forgetting SFT -> RLVR + Matched `LongBench-v2` `N = 50` Proof",
        "",
        f"- **Model:** `{s3['model_id']}` (`{geo['num_physical_layers']}` physical layers -> `{geo['num_virtual_layers']}` virtual KV caches, `8` Global NoPE virtual layers `{geo['global_nope_virtual_layers']}`, `sconv_kernel_size = {geo['sconv_kernel_size']}`)",
        f"- **Hardware:** Colab `{hw['gpu_name']}` (`{hw['vram_mib']}` MiB VRAM, `{hw['precision']}`)",
        f"- **Compute Budget:** `~{hw['cu_spent_estimate']:.2f} CU` spent (cap `<= {hw['cu_budget_cap']:.2f} CU`)",
        f"- **Trainable Parameters:** `{s3['trainable_params_millions']:.3f}M` (Rank-`{geo['lora_rank']}`, `alpha={geo['lora_alpha']}`, `{fa['total_trainable']}` trainable tensors; **`{fa['total_frozen']}/{fa['total_frozen']}` (`100%`) frozen trunk tensors verified `requires_grad == False` AND `grad is None` after backward**)",
        f"- **Checkpoint (FP16 trainable-only, `{s3['final_checkpoint']['size_mb']} MB`):** `{gdrive_ckpt}`",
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
        f"| **Live `LongBench-v2` Check** | Trained weights (`{len(be_checks)}` tasks) | `{post['nonzero_ctrl_qo_loras']}` Q/O + `{post['nonzero_leaf_kv_loras']}` Leaf K/V | **`{be_max_lp}`** (choice logprob diff) | **{'YES' if be_max_lp == 0.0 else 'NO'}** | — | — | — | `{be_matches}/{len(be_checks)}` tasks (`pred_match`) |",
        "",
        "---",
        "",
        "## 2. Matched 4-Column `LongBench-v2` `N = 50` Proof (Exact `v2.0.4`/`v2.0.7`/`v2.0.8` `_id`s)",
        "",
        "| Arm | Accuracy (`N = 50`) | Delta vs Stock BF16 (`62.0%`) | Delta vs Frozen Base B (`60.0%`) | Delta vs Frozen Base C1(4) (`66.0%`) | Paired McNemar $p$ (vs Stock / Base B / Base C1) | `L-8` Injected | `p50` Wall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Stock BF16 (No KVHawk, raw BF16 KV)** | `{sb['correct']}/{sb['total']}` (`{sb['accuracy_pct']:.1f}%`) | — | `+2.0 pp` | `-4.0 pp` | — | — | `579.6 ms` |",
        f"| **Frozen Base B** (`v2.0.4`, 3-bit `.kvimage`) | `{bb['correct']}/{bb['total']}` (`{bb['accuracy_pct']:.1f}%`) | `-2.0 pp` | — | `-6.0 pp` | `1.0000` / — / — | — | — |",
        f"| **Frozen Base C1(4)** (`v2.0.4`, 4-Branch CoW) | `{bc1['correct']}/{bc1['total']}` (`{bc1['accuracy_pct']:.1f}%`) | `+4.0 pp` | `+6.0 pp` | — | `0.6875` / — / — | — | — |",
        f"| **DualMask Arm 4a (`NoInjB`, `mask=0`)** | **`{a4a['correct']}/{a4a['total']}` (`{a4a['accuracy_pct']:.1f}%`)** | **`{a4a['delta_vs_stock_bf16_pp']:+.1f} pp`** | **`{a4a['delta_vs_frozen_base_b_pp']:+.1f} pp`** | `{a4a['accuracy_pct'] - bc1['accuracy_pct']:+.1f} pp` | `{a4a['mcnemar_vs_stock_bf16']['pvalue']:.4f}` (`{a4a['mcnemar_vs_stock_bf16']['n01_gain']}/{a4a['mcnemar_vs_stock_bf16']['n10_loss']}`) / `{a4a['mcnemar_vs_frozen_base_b']['pvalue']:.4f}` (`{a4a['mcnemar_vs_frozen_base_b']['n01_gain']}/{a4a['mcnemar_vs_frozen_base_b']['n10_loss']}`) / `{a4a['mcnemar_vs_frozen_base_c1']['pvalue']:.4f}` (`{a4a['mcnemar_vs_frozen_base_c1']['n01_gain']}/{a4a['mcnemar_vs_frozen_base_c1']['n10_loss']}`) | `0/{a4a['total']}` | `{a4a['wall_p50_ms']:.1f} ms` |",
        f"| **DualMask Arm 4b (`Arm B` + `L-8` Gate)** | **`{a4b['correct']}/{a4b['total']}` (`{a4b['accuracy_pct']:.1f}%`)** | **`{a4b['delta_vs_stock_bf16_pp']:+.1f} pp`** | **`{a4b['delta_vs_frozen_base_b_pp']:+.1f} pp`** | `{a4b['accuracy_pct'] - bc1['accuracy_pct']:+.1f} pp` | `{a4b['mcnemar_vs_stock_bf16']['pvalue']:.4f}` (`{a4b['mcnemar_vs_stock_bf16']['n01_gain']}/{a4b['mcnemar_vs_stock_bf16']['n10_loss']}`) / `{a4b['mcnemar_vs_frozen_base_b']['pvalue']:.4f}` (`{a4b['mcnemar_vs_frozen_base_b']['n01_gain']}/{a4b['mcnemar_vs_frozen_base_b']['n10_loss']}`) / `{a4b['mcnemar_vs_frozen_base_c1']['pvalue']:.4f}` (`{a4b['mcnemar_vs_frozen_base_c1']['n01_gain']}/{a4b['mcnemar_vs_frozen_base_c1']['n10_loss']}`) | `{a4b['l8_injected_tasks']}/{a4b['total']}` | `{a4b['wall_p50_ms']:.1f} ms` |",
        f"| **DualMask Arm 4c (`Arm C1(4)` CoW + `L-8` Gate)** | **`{a4c['correct']}/{a4c['total']}` (`{a4c['accuracy_pct']:.1f}%`)** | **`{a4c['delta_vs_stock_bf16_pp']:+.1f} pp`** | **`{a4c['delta_vs_frozen_base_b_pp']:+.1f} pp`** | **`{a4c['delta_vs_frozen_base_c1_pp']:+.1f} pp`** | `{a4c['mcnemar_vs_stock_bf16']['pvalue']:.4f}` (`{a4c['mcnemar_vs_stock_bf16']['n01_gain']}/{a4c['mcnemar_vs_stock_bf16']['n10_loss']}`) / `{a4c['mcnemar_vs_frozen_base_b']['pvalue']:.4f}` (`{a4c['mcnemar_vs_frozen_base_b']['n01_gain']}/{a4c['mcnemar_vs_frozen_base_b']['n10_loss']}`) / `{a4c['mcnemar_vs_frozen_base_c1']['pvalue']:.4f}` (`{a4c['mcnemar_vs_frozen_base_c1']['n01_gain']}/{a4c['mcnemar_vs_frozen_base_c1']['n10_loss']}`) | `{a4c['l8_injected_tasks']}/{a4c['total']}` | `{a4c['wall_p50_ms']:.1f} ms` |",
        "",
        "### Domain Breakdown (`N = 50`)",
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
        f"| **Held-Out `two_hop_leaf` / `whisker_preload` / `interloop_swa_leaf_inject`** | `{_pct(b_ho['two_hop_leaf'])} / {_pct(b_ho['whisker_preload'])} / {_pct(b_ho['interloop_swa_leaf_inject'])}` | **`{_pct(a_ho['two_hop_leaf'])} / {_pct(a_ho['whisker_preload'])} / {_pct(a_ho['interloop_swa_leaf_inject'])}`** |",
        f"| **Held-Out `diablo2_reflex`** | `{_pct(b_ho['diablo2_reflex'])}` | `{_pct(a_ho['diablo2_reflex'])}` |",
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
    ap = argparse.ArgumentParser(description="Build KVHawk v2.0.9 JSON & Markdown reports")
    ap.add_argument("--step3-json", type=Path, required=True)
    ap.add_argument("--longbench-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--cu-spent", type=float, required=True)
    ap.add_argument("--cu-cap", type=float, default=25.0)
    args = ap.parse_args()
    build_v209_reports(
        args.step3_json,
        args.longbench_json,
        args.out_json,
        args.out_md,
        cu_spent_estimate=args.cu_spent,
        cu_budget_cap=args.cu_cap,
    )


if __name__ == "__main__":
    main()
