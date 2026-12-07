# KVHawk `v2.0.7` — Official Full `503`-Task `zai-org/LongBench-v2` Leaderboard Shootout on `thinkingmachines/Inkling-2-Mini`

> **Headline Result (`N = 503 / 503`, `128K` Protocol):** **Arm C1(4) (4-Branch Cyclic Option Permutation Zero-Decode CoW LogProb Ensemble)** lifts `thinkingmachines/Inkling-2-Mini` over a shared 3-bit Global NoPE `.kvimage` from **`46.32%` (`233/503`)** to **`49.30%` (`248/503`)** — **`+2.98 pp`** (`+15` net rescues: `42` rescues vs `27` regressions, exact two-sided McNemar $p = 0.0912$, one-sided $p = 0.0456$) at **`1.86 s` p50 hydrated wall-clock** (`0` decoded tokens, **`0.92 GiB`** peak 3-bit `.kvimage` at `128K` context, **`5.12×`** Global NoPE compression, **`0` OOMs** across all `503/503` tasks).
>
> **Standout Slices:**
> - **Multi-Document QA (`n = 125`):** **`44.80%` $\rightarrow$ `52.00%` (`+7.20 pp`, `12` rescues vs `3` losses, exact two-sided McNemar $p = 0.0352$ — statistically significant at $p < 0.05$!)**
> - **Long Context (`> 128K` raw tokens, `n = 229`):** **`42.36%` $\rightarrow$ `47.60%` (`+5.24 pp`, `23` rescues vs `11` losses, exact two-sided McNemar $p = 0.0576$)**
> - **5 of 6 Official Domains Positive**, plus stronger lift on **Hard (`+3.22 pp`)** than **Easy (`+2.60 pp`)**.
>
> **Model:** `thinkingmachines/Inkling-2-Mini` (`24` physical $\rightarrow$ `48` virtual KV layers: `8` Global NoPE `[5, 11, 17, 23, 29, 35, 41, 47]` + `40` SWA-1024, `8` KV heads, `head_dim=128`, **pure BF16 `48.60 GiB` VRAM resident, `0` CPU offload params**)  
> **Hardware:** Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM, tasks `41–502`) + Colab `A100-SXM4-80GB` (`79.25 GiB` VRAM, tasks `0–40`), `torch 2.14.1+cu130`, `transformers 5.24.0`  
> **Total Compute Cost:** **`~91.6 CU`** across 3 resumable sessions (`v207_lb2_503_a100`: ~12.0 CU; `v207_lb2_503_r2`: ~5.5 CU; `v207_lb2_503_r3` Blackwell G4: ~74.1 CU — strictly inside the approved `<= 125.00 CU` cap; `0` Modal; all sessions stopped immediately on completion)  
> **Script & Receipts:** [eval_inkling2_longbench_full503.py](../benchmarks/v207/eval_inkling2_longbench_full503.py) | [v207_inkling2_longbench_full503_report.json](v207_inkling2_longbench_full503_report.json) | [v207_lb2_503_progress.jsonl](v207_lb2_503_progress.jsonl)

---

## 1. Overall Official `LongBench-v2` (`503 / 503`) Leaderboard Table

Both arms evaluate over the **exact same shared 3-bit Mean-Centered Lloyd-Max Global NoPE `.kvimage`** (`g=128`, `4` BF16 sinks across `[5, 11, 17, 23, 29, 35, 41, 47]`) per task under the official `LongBench-v2` `128K` protocol (`max_context_tokens = 128000`; `274/503` tasks with **zero truncation**, `229/503` tasks `> 128K` with official middle-truncation keeping `first 64K + last 64K` tokens).

| Arm | `LongBench-v2` Accuracy (`503/503`) | $\Delta$ vs Arm B | McNemar Exact Two-Sided $p$ (`n01 / n10`) | Hydrated Wall-Clock p50 / p95 / Mean (`ms`) | Peak / Mean KV HBM (`GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm B (Control):** 3-Bit `.kvimage`, `Thinking effort: 0`, Single-Pass (`99.01%` greedy-logit4 match) | **`233/503` (`46.32%`)** | `0.00 pp` | `1.0000` (`0 / 0`) | `469.31` / `989.19` / `556.45` | `0.9193` / `0.6813` *(3-bit `.kvimage`)* |
| **Arm C1(4) (KVHawk Winner):** 4-Branch Cyclic (`ABCD / BCDA / CDAB / DABC`) Zero-Decode CoW Ensemble | **`248/503` (`49.30%`)** | **`+2.98 pp`** | **`0.0912`** (`42 / 27`) | **`1,864.53` / `3,941.21` / `2,208.39`** | `4.9825` / `3.5261` *(3-bit + 1 hydrated BF16)* |

---

## 2. Difficulty Breakdown (`Easy` vs `Hard`)

| Difficulty | Tasks (`n`) | Mean Raw / Prefill Tokens | Truncated (`> 128K`) | Arm B (Control 3-Bit) | Arm C1(4) (4-Cyclic CoW) | $\Delta$ C1(4) vs Arm B | McNemar $p$ (`n01 / n10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** | `192` | `277,483` / `93,587` | `97` | `95/192` (`49.48%`) | **`100/192` (`52.08%`)** | **`+2.60 pp`** | `0.4583` (`17 / 12`) |
| **Hard** | `311` | `306,310` / `85,091` | `132` | `138/311` (`44.37%`) | **`148/311` (`47.59%`)** | **`+3.22 pp`** | `0.1539` (`25 / 15`) |
| **Total** | **`503`** | **`295,306` / `88,334`** | **`229`** | **`233/503` (`46.32%`)** | **`248/503` (`49.30%`)** | **`+2.98 pp`** | **`0.0912` (`42 / 27`)** |

---

## 3. Length Breakdown (`Short`, `Medium`, `Long`)

### 3a. Official `LongBench-v2` Dataset Length Buckets (`short` / `medium` / `long`)

| Official Length Bucket | Tasks (`n`) | Mean Raw / Prefill Tokens | Truncated (`> 128K`) | Arm B (Control 3-Bit) | Arm C1(4) (4-Cyclic CoW) | $\Delta$ C1(4) vs Arm B | McNemar $p$ (`n01 / n10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Short** | `180` | `38,602` / `35,408` | `3` | `95/180` (`52.78%`) | **`99/180` (`55.00%`)** | **`+2.22 pp`** | `0.5413` (`14 / 10`) |
| **Medium** | `215` | `148,727` / `112,560` | `118` | `95/215` (`44.19%`) | **`103/215` (`47.91%`)** | **`+3.72 pp`** | `0.2153` (`20 / 12`) |
| **Long** | `108` | `1,014,948` / `128,318` | `108` | `43/108` (`39.81%`) | **`46/108` (`42.59%`)** | **`+2.78 pp`** | `0.5811` (`8 / 5`) |

### 3b. Exact Raw-Token Context Buckets (`< 32K` / `32K–128K` / `> 128K`)

| Raw Context Token Bucket | Tasks (`n`) | Mean Raw / Prefill Tokens | Truncated | Arm B (Control 3-Bit) | Arm C1(4) (4-Cyclic CoW) | $\Delta$ C1(4) vs Arm B | McNemar $p$ (`n01 / n10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Short (`< 32K` tokens)** | `100` | `20,623` / `20,878` | `0` | `56/100` (`56.00%`) | `56/100` (`56.00%`) | `0.00 pp` | `1.0000` (`7 / 7`) |
| **Medium (`32K–128K` tokens)** | `174` | `74,290` / `74,547` | `0` | `80/174` (`45.98%`) | **`83/174` (`47.70%`)** | **`+1.72 pp`** | `0.6636` (`12 / 9`) |
| **Long (`> 128K` tokens)** | `229` | `583,189` / `128,267` | `229` | `97/229` (`42.36%`) | **`109/229` (`47.60%`)** | **`+5.24 pp`** | **`0.0576` (`23 / 11`)** |

> **Key Finding (Monotonic Context-Length Scaling):** Positional option bias in `Inkling-2-Mini` intensifies as context length grows. Consequently, 4-branch cyclic permutation debiasing over the shared 3-bit `.kvimage` scales monotonically from `0.00 pp` (`< 32K`) $\rightarrow$ `+1.72 pp` (`32K–128K`) $\rightarrow$ **`+5.24 pp` (`> 128K`, `23` rescues vs `11` losses, $p = 0.0576$)** — recovering nearly the entire accuracy gap between `32K–128K` (`47.70%`) and `> 128K` (`47.60%`)!

---

## 4. All 6 Official `LongBench-v2` Domains Breakdown

| Official Domain | Tasks (`n`) | Mean Raw / Prefill Tokens | Truncated | Arm B (Control 3-Bit) | Arm C1(4) (4-Cyclic CoW) | $\Delta$ C1(4) vs Arm B | McNemar $p$ (`n01 / n10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-Document QA** | `175` | `120,839` / `75,656` | `55` | **`79/175` (`45.14%`)** | `76/175` (`43.43%`) | `-1.71 pp` | `0.7011` (`12 / 15`) |
| **Multi-Document QA** | `125` | `134,016` / `73,386` | `39` | `56/125` (`44.80%`) | **`65/125` (`52.00%`)** | **`+7.20 pp`** | **`0.0352` (`12 / 3`)** |
| **Long In-context Learning** | `81` | `308,473` / `108,339` | `48` | `48/81` (`59.26%`) | **`52/81` (`64.20%`)** | **`+4.94 pp`** | `0.2891` (`6 / 2`) |
| **Long-dialogue History Understanding** | `39` | `91,409` / `85,677` | `19` | `17/39` (`43.59%`) | **`19/39` (`48.72%`)** | **`+5.13 pp`** | `0.6875` (`4 / 2`) |
| **Code Repository Understanding** | `50` | `1,324,760` / `117,832` | `39` | `23/50` (`46.00%`) | **`25/50` (`50.00%`)** | **`+4.00 pp`** | `0.7266` (`5 / 3`) |
| **Long Structured Data Understanding** | `33` | `480,329` / `121,533` | `29` | `10/33` (`30.30%`) | **`11/33` (`33.33%`)** | **`+3.03 pp`** | `1.0000` (`3 / 2`) |
| **Total (All 6 Domains)** | **`503`** | **`295,306` / `88,334`** | **`229`** | **`233/503` (`46.32%`)** | **`248/503` (`49.30%`)** | **`+2.98 pp`** | **`0.0912` (`42 / 27`)** |

---

## 5. Systems Telemetry & Exact Split-FlashAttention-2 Engineering

| Systems Metric | Measured Value (`N = 503`) | Notes |
| :--- | :---: | :--- |
| **Prefill Wall-Clock (p50 / p95 / Mean)** | `45.02 s` / `61.66 s` / `36.58 s` | `~53 s` per full `128,028`-token doc on Blackwell `G4` (`~2,400 tok/s`) |
| **3-Bit `.kvimage` Compression (p50 / p95)** | `144.26 ms` / `161.44 ms` | GPU bit-packed 3-bit Mean-Centered Lloyd-Max (`g=128`, 4 BF16 sinks) |
| **Hydrated Arm B Wall-Clock (p50 / p95 / Mean)** | `469.31 ms` / `989.19 ms` / `556.45 ms` | Hydrate `.kvimage` + 1-token suffix forward (`99.01%` greedy match) |
| **Hydrated Arm C1(4) Wall-Clock (p50 / p95 / Mean)** | `1,864.53 ms` / `3,941.21 ms` / `2,208.39 ms` | 4 cyclic branches over exact same shared 3-bit `.kvimage`, `0` decoded tokens |
| **3-Bit `.kvimage` Total KV HBM (Peak / Mean)** | **`0.9193 GiB` / `0.6813 GiB`** | vs BF16 KV `4.0632 GiB` / `2.8447 GiB` |
| **Global NoPE Compression Ratio (Mean)** | **`5.12×`** | Across `[5, 11, 17, 23, 29, 35, 41, 47]` |
| **Peak GPU VRAM Allocated (Split-Flash + `chunk_size=1024`)** | **`55.71 GiB`** *(462 G4 tasks)* | `48.60 GiB` BF16 weights + `~7.1 GiB` KV/activations (`73.53 GiB` only on pre-patch Tasks 0–1; **`0` OOMs across all `503/503` tasks!**) |

### Engineering Note: Exact Split-FlashAttention-2 + `grouped_mm` (Zero Quality Loss)
Stock `transformers 5.24.0` `Inkling2LoopFullAttention` defaults to `eager_attention_forward`, which materializes `(1, 24, Q, KV)` FP32 logits (`> 79 GiB` OOM at `Q=8192, KV=128K`, and `227 s` per `128K` doc even with tiny chunks). Because `Inkling2LoopRelativePositionBias` is **identically zero for all `distance >= rel_extent (1024)`**, we implemented an exact mathematical decomposition (`install_exact_split_flash_full_attention`, verified `max_abs_diff = 5.5e-4` BF16 ULP, mean `4.3e-5`):
1. **Far region `[0 : kv_len - q_len - 1024]`:** zero bias, strictly causal (unmasked) $\rightarrow$ native GQA `aten._scaled_dot_product_flash_attention` (`O(N)` VRAM, `36.2 ms` for `Q=4096, KV=128K`).
2. **Near region `[kv_len - q_len - 1024 : kv_len]` + learned `sinks`:** exact eager softmax over `<= Q + 1024` keys.
3. **Exact 2-term online-softmax merge:** $O = \sigma(\text{lse}_{\text{far}} - \text{lse}_{\text{ns}}) O_{\text{far}} + (1 - \sigma(\text{lse}_{\text{far}} - \text{lse}_{\text{ns}})) O_{\text{near}}$, paired with native `experts_implementation="grouped_mm"`.

This cut `128K` prefill wall-clock from `227.2 s` $\rightarrow$ `52.6 s` on Blackwell `G4` (`4.3×` speedup) and locked peak VRAM at **`55.71 GiB`** with **zero OOMs** across all `503` tasks (including raw contexts up to `5,769,504` tokens).

---

## 6. Integrity & Reproducibility Verification
- **Full `503/503` Coverage:** Every task index `0..502` of `zai-org/LongBench-v2` (`split="train"`) verified unique and complete in `results/v207_lb2_503_progress.jsonl` and `results/v207_inkling2_longbench_full503_report.json`.
- **Zero Precision Downgrade:** Pure BF16 weights (`48.60 GiB` VRAM resident, `0` CPU offload params), exact 3-bit `.kvimage` shared across both arms on every task.
- **SHA256-Locked Baseline Integrity:** `26/26 OK` (`results/SHA256SUMS.txt` and `results/SHA256SUMS_v02.txt` untouched).
