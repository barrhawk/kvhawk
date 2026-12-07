# KVHawk v2.0.10 — Rank-16 Dual-Mask Multi-Turn Whisker + Diablo 2 + Split-Flash `LongBench-v2` Proof

- **Model:** `thinkingmachines/Inkling-2-Mini` (`24` physical layers -> `48` virtual KV caches, `8` Global NoPE virtual layers `[5, 11, 17, 23, 29, 35, 41, 47]`, `sconv_kernel_size = 4`)
- **Hardware:** Colab `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97250` MiB VRAM, `bfloat16 (pure BF16 resident, 0 CPU offload, 0 weight quantization)`)
- **Compute Budget:** `~8.57 CU` spent (cap `<= 40.00 CU`)
- **Trainable Parameters:** `6.578M` (Rank-`16`, `alpha=32.0`, `214` trainable tensors; **`717/717` (`100%`) frozen trunk tensors verified `requires_grad == False` AND `grad is None` after backward**)
- **LongBench Fast-Paths:** `experts=grouped_mm`, `split_flash_layers=4`, `logits_to_keep=True`, `chunk_size=4096`
- **Checkpoint (FP16 trainable-only, `12.618 MB`):** `gdrive:geminiapp/kvhawkreflections/checkpoints/v2010_inkling2_r16_dualmask/final_inkling2_v2010_r16_dualmask.pt`
- **Raw JSON Receipt:** `results/v2010_inkling2_r16_multiturn_report.json`

---

## 1. Live GPU BF16 Bit-Exact Zero-Forgetting & Seam Isolation Gates

| Gate | Adapters State | Non-Zero LoRAs | `NoInjB` Logits `max_abs_diff` (BF16) | `int16` Bit-Exact | Global Seam `[0:L_doc]` K/V `max_abs_diff` | Seam `int16` Bit-Exact | Leaf `[L_doc:L_doc+16]` Min Delta | Global Captures Checked |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Training Gate** | Randomized `randn * 0.5` | `48` Q/O + `8` Leaf K/V | **`0.0`** | **YES** | **`0.0`** | **YES** | `262.0` | `16` |
| **Post-Training Gate** | Trained SFT + RLVR weights | `48` Q/O + `8` Leaf K/V | **`0.0`** | **YES** | **`0.0`** | **YES** | `0.078125` | `16` |
| **Live `LongBench-v2` Check** | Trained weights (`3` tasks) | `48` Q/O + `8` Leaf K/V | **`0.0`** (choice logprob diff) | **YES** | — | — | — | `3/3` tasks (`pred_match`) |

---

## 2. Matched 4-Column `LongBench-v2` `N = 50` Proof

| Arm | Accuracy | Delta vs Stock BF16 | Delta vs Frozen Base B | Delta vs Frozen Base C1(4) | Paired McNemar $p$ (vs Stock / Base B / Base C1) | `L-8` Injected | `p50` Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock BF16 (No KVHawk, raw BF16 KV)** | `31/50` (`62.0%`) | — | `+2.0 pp` | `-4.0 pp` | — | — | `579.6 ms` |
| **Frozen Base B** (`v2.0.4`, 3-bit `.kvimage`) | `30/50` (`60.0%`) | `-2.0 pp` | — | `-6.0 pp` | `1.0000` / — / — | — | — |
| **Frozen Base C1(4)** (`v2.0.4`, 4-Branch CoW) | `33/50` (`66.0%`) | `+4.0 pp` | `+6.0 pp` | — | `0.6875` / — / — | — | — |
| **DualMask Arm 4a (`NoInjB`, `mask=0`)** | **`28/50` (`56.0%`)** | **`-6.0 pp`** | **`-4.0 pp`** | `-10.0 pp` | `0.2500` (`0/3`) / `0.5000` (`0/2`) / `0.1250` (`1/6`) | `0/50` | `244.1 ms` |
| **DualMask Arm 4b (`Arm B` + `L-8` Gate)** | **`28/50` (`56.0%`)** | **`-6.0 pp`** | **`-4.0 pp`** | `-10.0 pp` | `0.2500` (`0/3`) / `0.5000` (`0/2`) / `0.1250` (`1/6`) | `1/50` | `484.2 ms` |
| **DualMask Arm 4c (`Arm C1(4)` CoW + `L-8` Gate)** | **`31/50` (`62.0%`)** | **`+0.0 pp`** | **`+2.0 pp`** | **`-4.0 pp`** | `1.0000` (`3/3`) / `1.0000` (`4/3`) / `0.5000` (`0/2`) | `1/50` | `1207.6 ms` |

### Domain Breakdown (`N = 50`)

| Domain | `N` | Stock BF16 | Frozen Base B | Frozen Base C1(4) | DualMask Arm 4a | DualMask Arm 4b | DualMask Arm 4c |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Long In-context Learning | 6 | 4 | 4 | 4 | 4 | 4 | 4 |
| Long Structured Data Understanding | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Multi-Document QA | 22 | 14 | 12 | 13 | 11 | 11 | 12 |
| Single-Document QA | 21 | 13 | 14 | 16 | 13 | 13 | 15 |

---

## 3. Step 3 Rank-16 Dual-Mask SFT (`135` steps) -> On-Policy Winsorized Dr.GRPO RLVR (`120` steps)

Training: `SFT` `1708.2s` (loss `0.50806 -> 0.00472`, final stage `3`) -> `RLVR` `920.8s` (`avg20` greedy reward `+0.7290 -> +0.7575`).

| Metric | Before RLVR (Post-SFT) | After RLVR |
| :--- | :---: | :---: |
| **`N = 500` `natural_noop_rate`** | `0.7600` | `0.7600` |
| **`N = 500` `clean_idle_noop_acc`** | `1.0000` | `1.0000` |
| **`N = 500` `stale_drift_recall`** | `1.0000` | `1.0000` |
| **`N = 500` `idle_fork_bomb_rate`** | `0.0000` | `0.0000` |
| **`N = 500` `spawn_acc` / `compact_acc` / `kvmark_commit`** | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |
| **`100-tick O(1)` Memory Growth Delta** | `0` pages (`3->3`) | **`0` pages (`3->3`)** |
| **`short_conv_tail` Bit-Exact Restores** | `100/100` (`1.0`) | **`100/100` (`1.0`)** |
| **`G1` Active Head Fraction (`REFLEX < 40% < CART < PROC`)** | `5.1% < 80.1% < 97.1%` | **`2.3% < 79.2% < 97.7%`** |
| **Held-Out `two_hop_leaf` / `interloop_swa_leaf_inject`** | `95.0% / 100.0%` | **`95.0% / 100.0%`** |
| **Held-Out `whisker` 2-Turn (`arm` / `commit_drop` / `joint`)** | `100.0% / 100.0% / 100.0%` | **`100.0% / 100.0% / 100.0%`** |
| **Held-Out `diablo2_reflex`** | `100.0%` | **`100.0%`** |
| **`N = 40` Live CoW Overall Pass Rate** | `80.0%` (`32/40`) | **`97.5%` (`39/40`)** |
| — `code_pass_rate` (`N = 10`) | `20.0%` | `90.0%` |
| — `chess_pass_rate` (`N = 10`) | `100.0%` | `100.0%` |
| — `diablo2_pass_rate` (`N = 10`) | `100.0%` | `100.0%` |
| — `whisker_pass_rate` (`N = 10`) | `100.0%` | `100.0%` |
| — `kvmark_commit_verification` / `rogue_tamper_rejection` / `leaked_pages` | `100.0%` / `100.0%` / `0` | **`100.0%` / `100.0%` / `0`** |
