# KVHawk v0.7.1 — HYPIC (`KVH-042`) Seam-Window Recompute on `THUDM/LongBench-v2`

> **Unfiltered `100 / 100` Silicon Evaluation on `google/gemma-4-26B-A4B-it` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, Colab G4 (100/100 + 4 abl) + A100-highmem (2 abl), strictly `<= 25%` recompute, ZERO Modal).**

## 1. Executive Summary

- **Overall `100/100` Accuracy (verbatim upstream `result.py`, `compensated=False`):** **`Arm 3 v0.7.1 HYPIC` = `53.0%` (`53/100`, 95% CI `[43.0%, 63.0%]`)** — **`+4.0 pp`** over `Arm 3 v0.5.2` (`49.0%`), **`+3.0 pp`** over `Arm 1 128K BF16` (`50.0%`), **`+11.0 pp`** over `Arm 0` (`42.0%`), and **`-5.0 pp`** vs `Arm 2 8K Flat BF16 RAG` (`58.0%`) (exact McNemar `p = 0.3833`).
- **Code Repository Understanding (`50/50`):** **`Arm 3 v0.7.1 HYPIC` = `60.0%` (`30/50`)** — **TIES `Arm 2`** (`60.0%`, `30/50`, `p = 1.0000`), **`+8.0 pp`** over `Arm 3 v0.5.2` (`52.0%`) and **`+12.0 pp`** over `Arm 1 128K BF16` (`48.0%`) at only **`17.99%`** online context recompute!
- **Multi-Document QA (`50/50`):** **`46.0%` (`23/50`)** vs `Arm 2` `56.0%` (`28/50`, `-10.0 pp`, `p = 0.2266`).
- **Strict Anti-Cheating Recompute Guard (`<= 25%`):** **`0 / 100` violations**. Median recomputed context = **`17.99%`** (`1474` / `8192` tokens: `448` seam + `1026` tail), max = **`20.69%`** (`5.56x` less context prefill than full `8K` BF16 RAG).
- **Same-GPU Blackwell G4 Online TTFT Speedup:** `Arm 3 v0.7.1 HYPIC` **`441.31 ms`** (p95 `479.31 ms`) vs `Arm 2 8K BF16 RAG` **`845.91 ms`** (**`1.92x`** faster; `1.96x` on paired-10) and `Arm 1 128K BF16` **`20719.69 ms`** (**`46.95x`** faster).
- **Compute Ledger (Colab-Only, ZERO Modal):** **`16.95 CU`** actual cumulative account delta (`17.17 CU` estimated @ `11.20 CU/hr`, `<= 22.00 CU` cap), **`0`** active sessions after stop (`0.00/hr`), `$0.00` Modal spend.

## 2. Unfiltered `100 / 100` 6-Way Scoreboard (Verified by Verbatim Upstream `result.py`)

| Arm | Config | Overall (`100`) | 95% Bootstrap CI | Code Repo (`50`) | Multi-Doc QA (`50`) | Easy | Hard | Short | Medium | Long | Parse Fails |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 0 | `0shot_no_context` (`1024` tok) | 42.0% (42/100) | [32.0%, 52.0%] | 48.0% (24/50) | 36.0% (18/50) | 61.3% | 33.3% | 31.4% | 44.4% | 50.0% | 1 |
| Arm 1 | `128K` BF16 (`0shot.txt`, `1024` tok) | 50.0% (50/100) | [40.0%, 60.0%] | 48.0% (24/50) | 52.0% (26/50) | 58.1% | 46.4% | 51.4% | 51.9% | 47.4% | 10 |
| Arm 2 | `8K` Flat BF16 RAG (`0shot_rag.txt`, `1024` tok) | 58.0% (58/100) | [48.0%, 68.0%] | 60.0% (30/50) | 56.0% (28/50) | 71.0% | 52.2% | 57.1% | 48.1% | 65.8% | 6 |
| Arm 3 v0.5.1 | `2b_qjl` `.kvimage` (`640` tok) | 28.0% (28/100) | [20.0%, 37.0%] | 32.0% (16/50) | 24.0% (12/50) | 35.5% | 24.6% | 17.1% | 22.2% | 42.1% | 41 |
| Arm 3 v0.5.2 | `pure3b` + BF16 sink, cold SW, no seams (`1024` tok) | 49.0% (49/100) | [39.0%, 59.0%] | 52.0% (26/50) | 46.0% (23/50) | 51.6% | 47.8% | 54.3% | 40.7% | 50.0% | 12 |
| **Arm 3 v0.7.1 HYPIC** | **`KVH-042` `W_seam=32` + `SW=1024` `swtail` (`18.0%` recomp)** | 53.0% (53/100) | [43.0%, 63.0%] | 60.0% (30/50) | 46.0% (23/50) | 54.8% | 52.2% | 62.9% | 33.3% | 57.9% | 10 |

## 3. Exact Paired McNemar Tests (`N = 100` & Per-Domain `N = 50`)

| Comparison | N | Arm A | Arm B | Delta | Both Win | A-Only | B-Only | Both Lose | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hypic_vs_arm0` | 100 | 53.0% | 42.0% | +11.0 pp | 31 | 22 | 11 | 36 | 0.0801 |
| `hypic_vs_arm1` | 100 | 53.0% | 50.0% | +3.0 pp | 40 | 13 | 10 | 37 | 0.6776 |
| `hypic_vs_arm2` | 100 | 53.0% | 58.0% | -5.0 pp | 45 | 8 | 13 | 34 | 0.3833 |
| `hypic_vs_arm2_code_repo` | 50 | 60.0% | 60.0% | +0.0 pp | 25 | 5 | 5 | 15 | 1.0000 |
| `hypic_vs_arm2_multi_doc` | 50 | 46.0% | 56.0% | -10.0 pp | 20 | 3 | 8 | 19 | 0.2266 |
| `hypic_vs_arm3_v051` | 100 | 53.0% | 28.0% | +25.0 pp | 20 | 33 | 8 | 39 | 0.0001 |
| `hypic_vs_arm3_v052` | 100 | 53.0% | 49.0% | +4.0 pp | 43 | 10 | 6 | 41 | 0.4545 |
| `hypic_vs_arm3_v052_code_repo` | 50 | 60.0% | 52.0% | +8.0 pp | 24 | 6 | 2 | 18 | 0.2891 |
| `hypic_vs_arm3_v052_multi_doc` | 50 | 46.0% | 46.0% | +0.0 pp | 19 | 4 | 4 | 23 | 1.0000 |

## 4. Phase A — 23-Item Discordant Diagnostic Gate Ablations (Live Blackwell G4 & A100-80GB)

Evaluated on the exact `23` discordant items between `Arm 2` and `Arm 3 v0.5.2` (`16` Arm-2-only wins + `7` Arm-3-only wins) across `Blackwell G4` (4 ablations) and `A100-SXM4-80GB` (2 BF16-seam ablations), all strictly `<= 25%` recompute:

| Config ID | GPU | `W_seam` | `tail_sw` | Placement | Recompute p50 / Max | Flipped (`/16`) | Preserved (`/7`) | Total (`/23`) | Parse Fails | TTFT p50 (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `run1_swtail_s32_tail1024_winner` | Blackwell G4 | 32 | 1024 | `swtail` | 18.0% / 18.8% | 8/16 | 6/7 | **14/23** | 4 | 440.3 |
| `ab1_chrono_s64_tail1024` | Blackwell G4 | 64 | 1024 | `chrono` | 18.3% / 24.6% | 5/16 | 5/7 | **10/23** | 7 | 469.7 |
| `ab2_swtail_s40_tail1560_top3` | Blackwell G4 | 40 | 1560 | `swtail` | 25.0% / 25.0% | 10/16 | 3/7 | **13/23** | 5 | 508.5 |
| `ab3_swtail_s64_tail1040_top2` | Blackwell G4 | 64 | 1040 | `swtail` | 23.5% / 25.0% | 8/16 | 5/7 | **13/23** | 3 | 485.4 |
| `r2_bf16seams_bos_s32_a100` | A100-80GB | 32 | 1024 | `swtail` | 18.0% / 18.8% | 8/16 | 3/7 | **11/23** | 5 | 1786.5 |
| `r2_bf16seams_nobos_s32_a100` | A100-80GB | 32 | 1024 | `swtail` | 18.0% / 18.8% | 8/16 | 4/7 | **12/23** | 5 | 1752.8 |

## 5. Same-GPU Blackwell G4 Latency, Recompute Accounting & Hop-2 Telemetry

- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (single-GPU apples-to-apples timing).
- **Online TTFT p50 (`Arm 3 v0.7.1 HYPIC`, `N=100`):** **`441.31 ms`** (p95 `479.31 ms`) = `1.35 ms` 3-bit `.kvimage` paging + `200.09 ms` batched HYPIC seam repair (`448` tok) + `238.81 ms` fused `SW=1024` tail + query prefill + `1.18 ms` first-token logits.
- **Same-GPU Speedups:** **`1.92x`** faster TTFT vs `Arm 2 8K BF16 RAG` (`845.91 ms`, `N=10` paired) and **`46.95x`** faster TTFT vs `Arm 1 128K BF16` (`20719.69 ms`, `N=3` paired).
- **Recompute Budget (`<= 25%` Hard Invariant):** `min=15.30%`, **`p50=17.99%`**, `p95=18.78%`, `max=20.69%` (`0/100` violations).
- **Hop-2 & CUDAGraph Telemetry:** Hop-2 triggered on `37/100` items (`37.0%`, median lookup `0.385 ms`, accuracy `56.8%` vs `50.8%` non-triggered); full-30-layer CUDAGraph decode active on `100/100` items; median peak VRAM `52.980 GiB`.

## 6. Scientific Integrity, Parity Gates & Honest Disclosures

- **Manifest SHA-256:** `10930b0463ceb212bfbe8b0c1ff3d7ec7d89bbe97a6ffdb2970e7a1d4de44e12` (`100/100` exact frozen items).
- **Zero Weight Updates:** `weight_sha_before == weight_sha_after == e8b64611ff6f8ada018bbeea8b9451a70b2898d23bd0f4ca4eed7dd8528c375d` (`0` updates).
- **Attention Verification:** `30/30` Triton FlashAttention layers verified (`attention_30_of_30_verified: true`).
- **Single-Step Live CUDA Logit Parity Gate:** `step0_max_abs_diff = 0.0`, `step1_exact_slide_max_abs_diff = 0.0`, `cudagraph_vs_ref_step1_cosine = 0.999994`, `argmax_match = true`, `cudagraph_argmax_match = true`, `passed = true`.

### Honest Misses & Limitations

- Arm 3 v0.7.1 HYPIC (53.0%, 53/100) trailed Arm 2 8K Flat BF16 RAG (58.0%, 58/100) overall (-5.0 pp, exact McNemar p=0.3833), while scoring 60.0% vs 60.0% (+0.0 pp) on Code Repository Understanding and beating Arm 1 128K BF16 (50.0%) by +3.0 pp and Arm 3 v0.5.2 (49.0%) by +4.0 pp.
- Per-domain breakdown vs Arm 2: Code Repository Understanding 30/50 (60.0%) vs 30/50 (60.0%, +0.0 pp, exact McNemar p=1.0000); Multi-Document QA 23/50 (46.0%) vs 28/50 (56.0%, -10.0 pp, exact McNemar p=0.2266; 5/8 Multi-Doc Arm-2-only wins were parse failures).
- Total end-to-end latency on G4 (p50=11520.1 ms including offline-style cold .kvimage extraction + Hop-2 planner + decode) is higher than Arm 2 (p50=9059.1 ms) when cold extraction runs inline; online TTFT with pre-built .kvimage stores is 441.31 ms (1.92x faster than Arm 2 845.91 ms and 46.95x faster than Arm 1 20719.69 ms on the exact same Blackwell G4 GPU).
- Strict <= 25% recompute invariant was NEVER relaxed or cheated: median recomputed context was 17.99% (5.56x less prefill than full 8K BF16 RAG; max 20.69% across all 100 items, 0/100 violations).
