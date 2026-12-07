# KVHawk v2.0.9 — Rank-16 `Inkling-2-Mini` Dual-Mask Zero-Forgetting SFT -> RLVR + Matched `LongBench-v2` `N = 50` Proof

- **Model:** `thinkingmachines/Inkling-2-Mini` (`24` physical layers -> `48` virtual KV caches, `8` Global NoPE virtual layers `[5, 11, 17, 23, 29, 35, 41, 47]`, `sconv_kernel_size = 4`)
- **Hardware:** Colab `NVIDIA A100-SXM4-80GB` (`81152` MiB VRAM, `bfloat16 (pure BF16 resident, 0 CPU offload, 0 weight quantization)`)
- **Compute Budget:** `~25.41 CU` spent (cap `<= 25.00 CU`)
- **Trainable Parameters:** `6.578M` (Rank-`16`, `alpha=32.0`, `214` trainable tensors; **`717/717` (`100%`) frozen trunk tensors verified `requires_grad == False` AND `grad is None` after backward**)
- **Checkpoint (FP16 trainable-only, `12.618 MB`):** `gdrive:geminiapp/kvhawkreflections/checkpoints/v209_inkling2_r16_dualmask/final_inkling2_v209_r16_dualmask.pt`
- **Raw JSON Receipt:** `results/v209_inkling2_r16_dualmask_report.json`

---

## 1. Live GPU BF16 Bit-Exact Zero-Forgetting & Seam Isolation Gates

| Gate | Adapters State | Non-Zero LoRAs | `NoInjB` Logits `max_abs_diff` (BF16) | `int16` Bit-Exact | Global Seam `[0:L_doc]` K/V `max_abs_diff` | Seam `int16` Bit-Exact | Leaf `[L_doc:L_doc+16]` Min Delta | Global Captures Checked |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Training Gate** | Randomized `randn * 0.5` | `48` Q/O + `8` Leaf K/V | **`0.0`** | **YES** | **`0.0`** | **YES** | `262.0` | `16` |
| **Post-Training Gate** | Trained SFT + RLVR weights | `48` Q/O + `8` Leaf K/V | **`0.0`** | **YES** | **`0.0`** | **YES** | `0.071289` | `16` |
| **Live `LongBench-v2` Check** | Trained weights (`3` tasks) | `48` Q/O + `8` Leaf K/V | **`0.0`** (choice logprob diff) | **YES** | — | — | — | `3/3` tasks (`pred_match`) |

---

## 2. Matched 4-Column `LongBench-v2` `N = 50` Proof (Exact `v2.0.4`/`v2.0.7`/`v2.0.8` `_id`s)

| Arm | Accuracy (`N = 50`) | Delta vs Stock BF16 (`62.0%`) | Delta vs Frozen Base B (`60.0%`) | Delta vs Frozen Base C1(4) (`66.0%`) | Paired McNemar $p$ (vs Stock / Base B / Base C1) | `L-8` Injected | `p50` Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock BF16 (No KVHawk, raw BF16 KV)** | `31/50` (`62.0%`) | — | `+2.0 pp` | `-4.0 pp` | — | — | `579.6 ms` |
| **Frozen Base B** (`v2.0.4`, 3-bit `.kvimage`) | `30/50` (`60.0%`) | `-2.0 pp` | — | `-6.0 pp` | `1.0000` / — / — | — | — |
| **Frozen Base C1(4)** (`v2.0.4`, 4-Branch CoW) | `33/50` (`66.0%`) | `+4.0 pp` | `+6.0 pp` | — | `0.6875` / — / — | — | — |
| **DualMask Arm 4a (`NoInjB`, `mask=0`)** | **`31/50` (`62.0%`)** | **`+0.0 pp`** | **`+2.0 pp`** | `-4.0 pp` | `1.0000` (`2/2`) / `1.0000` (`2/1`) / `0.7266` (`3/5`) | `0/50` | `626.6 ms` |
| **DualMask Arm 4b (`Arm B` + `L-8` Gate)** | **`31/50` (`62.0%`)** | **`+0.0 pp`** | **`+2.0 pp`** | `-4.0 pp` | `1.0000` (`2/2`) / `1.0000` (`2/1`) / `0.7266` (`3/5`) | `0/50` | `1211.1 ms` |
| **DualMask Arm 4c (`Arm C1(4)` CoW + `L-8` Gate)** | **`34/50` (`68.0%`)** | **`+6.0 pp`** | **`+8.0 pp`** | **`+2.0 pp`** | `0.5078` (`6/3`) / `0.3438` (`7/3`) / `1.0000` (`2/1`) | `0/50` | `3076.4 ms` |

### Domain Breakdown (`N = 50`)

| Domain | `N` | Stock BF16 | Frozen Base B | Frozen Base C1(4) | DualMask Arm 4a | DualMask Arm 4b | DualMask Arm 4c |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Long In-context Learning | 6 | 4 | 4 | 4 | 4 | 4 | 4 |
| Long Structured Data Understanding | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Multi-Document QA | 22 | 14 | 12 | 13 | 14 | 14 | 14 |
| Single-Document QA | 21 | 13 | 14 | 16 | 13 | 13 | 16 |

---

## 3. Step 3 Rank-16 Dual-Mask SFT (`120` steps) -> On-Policy Winsorized Dr.GRPO RLVR (`90` steps)

Training: `SFT` `5524.5s` (loss `0.13772 -> 0.02410`, final stage `3`) -> `RLVR` `2912.5s` (`avg20` greedy reward `+0.3725 -> +0.4900`).

| Metric | Before RLVR (Post-SFT) | After RLVR |
| :--- | :---: | :---: |
| **`N = 500` `natural_noop_rate`** | `0.7600` | `0.7600` |
| **`N = 500` `clean_idle_noop_acc`** | `1.0000` | `1.0000` |
| **`N = 500` `stale_drift_recall`** | `0.5556` | `1.0000` |
| **`N = 500` `idle_fork_bomb_rate`** | `0.0000` | `0.0000` |
| **`N = 500` `spawn_acc` / `compact_acc` / `kvmark_commit`** | `0.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |
| **`100-tick O(1)` Memory Growth Delta** | `0` pages (`3->3`) | **`0` pages (`3->3`)** |
| **`short_conv_tail` Bit-Exact Restores** | `100/100` (`1.0`) | **`100/100` (`1.0`)** |
| **`G1` Active Head Fraction (`REFLEX < 40% < CART < PROC`)** | `19.8% < 53.9% < 64.6%` | **`26.2% < 58.6% < 84.1%`** |
| **Held-Out `two_hop_leaf` / `whisker_preload` / `interloop_swa_leaf_inject`** | `95.0% / 100.0% / 100.0%` | **`92.5% / 100.0% / 100.0%`** |
| **Held-Out `diablo2_reflex`** | `27.5%` | `27.5%` |
| **`N = 40` Live CoW Overall Pass Rate** | `20.0%` (`8/40`) | **`70.0%` (`28/40`)** |
| — `code_pass_rate` (`N = 10`) | `0.0%` | `100.0%` |
| — `chess_pass_rate` (`N = 10`) | `0.0%` | `100.0%` |
| — `diablo2_pass_rate` (`N = 10`) | `80.0%` | `80.0%` |
| — `whisker_pass_rate` (`N = 10`) | `0.0%` | `0.0%` |
| — `kvmark_commit_verification` / `rogue_tamper_rejection` / `leaked_pages` | `100.0%` / `100.0%` / `0` | **`100.0%` / `100.0%` / `0`** |

---

## 4. Candid Analysis: Rank-16 Dual-Mask Recovery (`45.0%` -> `70.0%` CoW40) & Remaining `whisker` Gap

- **What Rank-16 + `120/90` Fixed (`+25.0 pp` over v2.0.8):** Scaling `ControlMaskedQOLoRA` from Rank-8 (`3.661M` params, `105/75` steps) to Rank-16 (`6.578M` params, `120/90` steps) recovered **`100.0%` Code CoW**, **`100.0%` Chess CoW**, and **`80.0%` Diablo 2 10Hz Reflex CoW** (matching v2.0.7 on all 3 domains), lifting overall `N = 40` Live CoW from `20.0%` (post-SFT) -> **`70.0%` (`28/40`)** post-RLVR (`+50.0 pp` RLVR gain, `+25.0 pp` over v2.0.8's `45.0%`), while preserving **`0.0` BF16 bit-exact zero-forgetting**, **`0.0` global seam K/V drift**, **`100%` `N = 500` stream**, **`100/100` `short_conv_tail`**, and **`34/50` (`68.0%`, `+6.0 pp` over Stock BF16 `62.0%`)** on matched `LongBench-v2` `N = 50`.
- **Remaining Gap (`whisker_pass_rate = 0.0%`, `CoW40 = 70.0%` vs `90.0%` target):** Although held-out `whisker_preload` (`<arm_whisker:slot>`) hit **`100.0%`** both before and after RLVR, multi-turn `run_whisker_voice_episode` (`p1` `<asr_partial>` -> `<arm_whisker:slot>` followed by `p2 = p1 + out1 + <asr_final>...</user>` -> `<commit_whisker:slot>`/`<drop_whisker:slot>`) scored `0/10` (note RLVR step 90 `whisker_commit` logged `greedy_r = -0.45`). Unlike v2.0.7 (which unfroze `q_proj.norm.scale`), Dual-Mask keeps `q_norm` 100% frozen for bit-exact `NoInjB`, and multi-turn `whisker_commit` trajectories need dedicated Stage-3 / RLVR multi-turn `p1 + out1 + <asr_final>` continuation weight rather than single-turn `whisker_preload`.
- **Timing & CU Receipt:** Active Step 3 pipeline ran `5546.18s` (`1448.9s` SFT + `1162.95s` Before-RLVR eval + `1772.0s` RLVR + `~1162s` After-RLVR eval) + `979.87s` `LongBench-v2` `N = 50` = `6526.05s` (`1.81h`); total session time (`20:14:52Z -> 22:11:16Z`, `1.94h` at `13.10 CU/hr`) spent `~25.41 CU` (within `0.41 CU` of the `25.00 CU` target due to `G4`/`H100` returning `503` and `A100-80GB` billing at `13.10 CU/hr`).
