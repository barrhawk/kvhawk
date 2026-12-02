"""Render publication 3-panel figure for the 64-Layer 1.1T Amazon-FMR/Ergo LongBench-v2 Shootout."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
RECEIPT_JSON = WORKSPACE_ROOT / "results" / "kvhawk_ergo_1t_longbench_8x_receipt.json"
OUT_SVG = WORKSPACE_ROOT / "figures" / "kvhawk_ergo_1t_longbench_8x.svg"
OUT_PNG = WORKSPACE_ROOT / "figures" / "kvhawk_ergo_1t_longbench_8x.png"


def main() -> None:
    data = json.loads(RECEIPT_JSON.read_text(encoding="utf-8"))
    s = data["summary"]
    rows = data["per_task_results"]
    cow = s["n32_128k_cow_proof"]

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    fig.suptitle(
        "Full 64-Layer 1.1T Amazon-FMR/Ergo vs KVHawk 3-Bit Global NoPE on LongBench-v2 (N = 50, 8x RTX PRO 6000)",
        fontsize=11.5,
        fontweight="bold",
    )

    # Panel A: Accuracy & Decision Agreement (%)
    ax = axes[0]
    cats = ["LongBench-v2\nAccuracy", "MCQ Choice\nAgreement", "262K-Vocab\nTop-1 Match"]
    arm_a_vals = [s["arm_a_accuracy_pct"], 100.0, 100.0]
    arm_b_vals = [s["arm_b_accuracy_pct"], s["mcq_agreement_pct"], s["top1_262k_vocab_agreement_pct"]]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, arm_a_vals, width=w, color=colors.theme_blue, label="Stock Ergo 64L BF16 KV")
    b2 = ax.bar(x + w / 2, arm_b_vals, width=w, color=colors.theme_orange, label="KVHawk 3-Bit Global NoPE (g=128)")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_title(f"A. Accuracy & Agreement (McNemar p = {s['mcnemar_two_sided_p_value']:.2f})", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)
    for bar in list(b1[:1]) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    # Panel B: Per-Task TTFT (ms, log scale): Full 64L BF16 Prefill vs KVHawk .kvimage Hydration
    ax2 = axes[1]
    toks_k = [r["total_tokens"] / 1000.0 for r in rows]
    ttft_a_s = [r["arm_a_full_ttft_ms"] / 1000.0 for r in rows]
    ttft_b_s = [r["arm_b_hydrated_ttft_ms"] / 1000.0 for r in rows]
    ax2.scatter(toks_k, ttft_a_s, color=colors.theme_blue, marker="o", s=26, alpha=0.82, label="Stock 64L BF16 Prefill TTFT")
    ax2.scatter(toks_k, ttft_b_s, color=colors.theme_orange, marker="s", s=26, alpha=0.85, label="KVHawk 3-Bit Hydrated TTFT")
    ax2.set_yscale("log")
    ax2.set_xlabel("Prompt Length (k tokens, Ergo Tokenizer)")
    ax2.set_ylabel("Time to First Token (s, log scale)")
    ax2.set_title("B. Per-Task TTFT Across 32K–64K Contexts", fontsize=10)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="center right", fontsize=8, framealpha=0.92)

    # Panel C: Per-GPU KV HBM (Single LongBench Peak & Live N=32 @ 128K Branch Proof)
    ax3 = axes[2]
    mem_cats = ["Single Task Peak\n(63K Context)", "N = 32 Parallel\n128K Branches"]
    mx = np.arange(len(mem_cats))
    m_stock = [s["arm_a_peak_kv_hbm_gib_per_gpu"], cow["stock_bf16_required_gib_per_gpu"]]
    m_kvhawk = [s["arm_b_peak_kv_hbm_gib_per_gpu"], cow["kvhawk_cow_3bit_gib_per_gpu"]]
    mb1 = ax3.bar(mx - w / 2, m_stock, width=w, color=colors.theme_blue, label="Stock SWA+Global BF16")
    mb2 = ax3.bar(mx + w / 2, m_kvhawk, width=w, color=colors.theme_orange, label="KVHawk CoW 3-Bit (g=128)")
    headroom = s["free_kv_headroom_gib_per_gpu"]
    ax3.axhline(headroom, color=colors.theme_red, linestyle="--", linewidth=1.3, label=f"Physical KV Ceiling ({headroom:.1f} GiB/GPU)")
    ax3.set_ylim(0, max(m_stock) * 1.24)
    ax3.set_ylabel("Per-GPU KV Memory (GiB / GPU)")
    ax3.set_xticks(mx)
    ax3.set_xticklabels(mem_cats, fontsize=9)
    ax3.set_title("C. Per-GPU KV HBM & Live N = 32 CoW Fit", fontsize=10)
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    for idx_b, bar in enumerate(mb1):
        h = bar.get_height()
        tag = f"{h:.2f} GiB\n(OOM @ #{cow['stock_bf16_oom_at_branch']})" if idx_b == 1 and cow["stock_bf16_oom_at_branch"] else f"{h:.2f} GiB"
        ax3.text(bar.get_x() + bar.get_width() / 2 + (0.06 if idx_b == 1 else 0.0), h + 0.6, tag, ha="center", va="bottom", fontsize=7.8)
    for bar in mb2:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f} GiB", ha="center", va="bottom", fontsize=8)

    qualia.style(fig)
    qualia.save_figure(fig, str(OUT_SVG))
    fig.savefig(str(OUT_PNG), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_SVG} and {OUT_PNG}")


if __name__ == "__main__":
    main()
