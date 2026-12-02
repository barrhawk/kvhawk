"""Render 4-panel publication figure for the Flagship v1.0.0 1.1T Amazon-FMR/Ergo Launch Suite."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
RECEIPT_JSON = WORKSPACE_ROOT / "results" / "kvhawk_ergo_1t_flagship_v1_receipt.json"
OUT_SVG = WORKSPACE_ROOT / "figures" / "kvhawk_ergo_1t_flagship_v1.svg"
OUT_PNG = WORKSPACE_ROOT / "figures" / "kvhawk_ergo_1t_flagship_v1.png"


def main() -> None:
    d = json.loads(RECEIPT_JSON.read_text(encoding="utf-8"))
    p1 = d["proof_1_b16_128k_action_cartridges"]
    p2 = d["proof_2_ergo_dspark_specstream_kvh249"]
    p3 = d["proof_3_bursts_outlast_kvh260"]
    p4 = d["proof_4_mid_sentence_decode_pagein_shelfkv_kvh246"]

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    fig.suptitle(
        "KVHawk v1.0.0 Flagship Proofs on Full 64-Layer 1.1T Amazon-FMR/Ergo + Ergo-dspark (8x RTX PRO 6000)",
        fontsize=11.5,
        fontweight="bold",
    )

    # Panel A: B=16 128K Action-Cartridge Swarm Step Latency (ms) & Aggregate Throughput
    ax = axes[0, 0]
    modes = ["B = 1 Single\n(128K)", "KVHawk B = 16\nBroadcast 3-Bit", "16x Sequential\nNon-Broadcast"]
    lat_ms = [p1["b1_step_median_ms"], p1["b16_step_median_ms"], round(p1["b1_step_median_ms"] * 16.0, 1)]
    bar_cols = [colors.theme_blue, colors.theme_orange, colors.theme_red]
    bars = ax.bar(np.arange(3), lat_ms, width=0.52, color=bar_cols)
    ax.set_yscale("log")
    ax.set_ylim(bottom=max(10.0, min(lat_ms) * 0.4), top=max(lat_ms) * 2.8)
    ax.set_ylabel("Decode Step Latency (ms, log scale)")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(modes, fontsize=9)
    ax.set_title(
        f"A. 128K B = 16 Action-Cartridge Swarm ({p1['b16_vs_b1_step_latency_ratio_x']:.2f}x of B = 1, {p1['b16_aggregate_tok_s']:.1f} tok/s)",
        fontsize=9.8,
    )
    ax.grid(axis="y", which="both", alpha=0.25)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * 1.12, f"{h:.1f} ms", ha="center", va="bottom", fontsize=8.2)

    # Panel B: B=16 128K Per-GPU KV VRAM + SpecStream (KVH-249) Mount Latency Hiding
    ax2 = axes[0, 1]
    vram_labels = ["Unwindowed\n64L BF16", "Stock Ergo\nSWA+Global BF16", "KVHawk CoW\n3-Bit (B = 16)"]
    vram_vals = [
        p1["unwindowed_64l_bf16_gib_per_gpu"],
        p1["stock_swa_global_bf16_gib_per_gpu"],
        p1["kvhawk_b16_kv_gib_per_gpu"],
    ]
    b_vram = ax2.bar(np.arange(3), vram_vals, width=0.52, color=[colors.theme_red, colors.theme_blue, colors.theme_orange])
    ax2.axhline(21.614, color=colors.theme_green, linestyle="--", linewidth=1.3, label="8x RTX PRO 6000 KV Ceiling (21.6 GiB/GPU)")
    ax2.set_ylim(0, max(vram_vals) * 1.22)
    ax2.set_ylabel("Per-GPU KV Memory at B = 16 (GiB / GPU)")
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(vram_labels, fontsize=9)
    ax2.set_title(
        f"B. B = 16 128K KV HBM ({p1['vram_cut_vs_unwindowed_bf16_x']:.1f}x / {p1['vram_cut_vs_swa_global_bf16_x']:.1f}x Cut) & SpecStream ({p2['mount_latency_hidden_pct']:.1f}% Hidden)",
        fontsize=9.5,
    )
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.92)
    for b in b_vram:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + max(vram_vals) * 0.02, f"{h:.2f} GiB", ha="center", va="bottom", fontsize=8.2)

    # Panel C: BurstsOutlast (KVH-260) 3-Minute Arrival Burst Hit Rate & Backlog
    ax3 = axes[1, 0]
    s_lru = p3["stock_bf16_lru"]
    k_bud = p3["kvhawk_3bit_working_set_budgeter"]
    c_x = np.arange(2)
    w = 0.34
    b_hit = ax3.bar(
        c_x - w / 2,
        [s_lru["cache_hit_rate_pct"], s_lru["backlog_after_3min_burst_minutes"]],
        width=w,
        color=colors.theme_blue,
        label="Stock vLLM/SGLang BF16 LRU",
    )
    b_kv = ax3.bar(
        c_x + w / 2,
        [k_bud["cache_hit_rate_pct"], k_bud["backlog_after_3min_burst_minutes"]],
        width=w,
        color=colors.theme_orange,
        label="KVHawk 3-Bit + Working-Set Budgeter",
    )
    ax3.set_ylim(0, max(115.0, s_lru["backlog_after_3min_burst_minutes"] * 1.22))
    ax3.set_ylabel("Percent (%) / Queue Backlog (Minutes)")
    ax3.set_xticks(c_x)
    ax3.set_xticklabels(["Burst Cache Hit Rate (%)", "Post-Burst Queue Backlog (min)"], fontsize=9)
    ax3.set_title("C. BurstsOutlast (KVH-260): 3-Min 128K Arrival Burst", fontsize=9.8)
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=8, framealpha=0.92)
    for idx_i, b in enumerate(b_hit):
        h = b.get_height()
        unit = "%" if idx_i == 0 else " min"
        ax3.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f}{unit}", ha="center", va="bottom", fontsize=8)
    for idx_i, b in enumerate(b_kv):
        h = b.get_height()
        unit = "%" if idx_i == 0 else " min"
        ax3.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f}{unit}", ha="center", va="bottom", fontsize=8)

    # Panel D: Live v1.0.0 Primitive #1 — Mid-Sentence Decode-Time Page-In + ShelfKV (KVH-246)
    ax4 = axes[1, 1]
    d_cats = ["Control (No Page-In)\nExact Bug Fix", "Gate-2 L8 Router\nTop-1 File Recall", "Live Mid-Sentence\nPage-In Bug Fix"]
    d_vals = [
        p4["control_unmounted_recovery_pct"],
        p4["router_top1_recall_pct"],
        p4["mid_sentence_pagein_recovery_pct"],
    ]
    d_cols = [colors.theme_red, colors.theme_blue, colors.theme_orange]
    dbars = ax4.bar(np.arange(3), d_vals, width=0.50, color=d_cols)
    ax4.set_ylim(0, 116)
    ax4.set_ylabel("Accuracy / Recall (%)")
    ax4.set_xticks(np.arange(3))
    ax4.set_xticklabels(d_cats, fontsize=8.8)
    ax4.set_title(
        f"D. Mid-Sentence Decode Page-In ({p4['total_retrieve_and_splice_median_ms']:.2f} ms, 0 Re-Prefill, N = {p4['n_scenarios']})",
        fontsize=9.6,
    )
    ax4.grid(axis="y", alpha=0.25)
    for b in dbars:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)

    qualia.style(fig)
    qualia.save_figure(fig, str(OUT_SVG))
    fig.savefig(str(OUT_PNG), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_SVG} and {OUT_PNG}")


if __name__ == "__main__":
    main()
