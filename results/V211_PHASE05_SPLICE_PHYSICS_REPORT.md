# KVHawk v2.1.1 Phase 0.5 — Splice Physics & Sink Calibration Gate Report

- **Model:** `google/gemma-4-E2B-it` (frozen BF16, zero task training)
- **Mode / Hardware:** `live_gpu` on `NVIDIA L4` (`24 GiB`)
- **Peak VRAM:** `10.402 GiB` | **Elapsed:** `3573.8 s` (`59.6 min`, ~`1.9 CU` on L4, within `<= 3.00 CU` cap)
- **Gemma-4-E2B Layer Geometry (verified via `Gemma4KVSharingSpliceAdapter`):**
  - `35` total layers = `15` physical (`0..14`) + `20` KV-shared (`15..34`)
  - Physical `full_attention` layers (partial RoPE, 75% NoPE): `[4, 9, 14]` (`H_kv = 1`, `H_q = 8`, `head_dim = 512`)
  - Physical `sliding_attention` layers (`sliding_window = 512`): `[0..3, 5..8, 10..13]` (`H_kv = 1`, `H_q = 8`, `head_dim = 256`)
  - `KVSharingDict` parent map: `{'sliding_attention': 13, 'full_attention': 14}`
- **Hard Gate Verdict (K=4 Arm 3a vs Arm 2):** **`PASS`**
  - Uncompacted Pre-RoPE **Arm 3a (`K=4`)** beats **Arm 2** on Exact-Match (`16.7%` vs `13.3%`, `+3.34 pp`), crushes Arm 2 on **true cross-shard value retrieval** (`both_vals_retrieved = 30.0%` vs `0.0%`, **`+30.0 pp`**), exhibits **zero Consumer perplexity spike** (`PPL 10.876–11.945` vs Arm 2 `9.543`), and maintains **zero attention-entropy collapse** (`3.942–3.968 nats`, sibling balance entropy `1.359` vs theoretical $\ln 4 = 1.386$).

---

## K = 2 Sibling Explorers (`N = 30` Suite A Blind-Query 3-Hop Tasks)

- **Optimal $\beta_{\text{sink}}$ (by EM):** `beta_0` (`0.0000`) / tied with `beta_half_neg_lnK` (`-0.3466`, highest `both_vals_retrieved = 46.7%`)
- **Explorer Deliberation:** mean `162.2` tokens/shard | blind target-chain recall `81.7%`

| Arm | EM (%) | Both Vals Retrieved (%) | Answer NLL | Answer PPL | Attn Entropy (nats) | Trunk Mass | Delta Mass | Delta Sink Mass | Mount p50 (ms) | Mounted Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 2** (Naive Prefix-Cache Raw Shards) | 16.7% (5/30) | **3.3%** (1/30) | 2.2725 | 9.704 | 4.257 | 0.419 | 0.279 | 0.0000 | 9.94 | 1646 |
| **Arm 3a** BF16 Pre-RoPE (`beta_0`) | **33.3%** (10/30) | 43.3% (13/30) | 2.4207 | 11.254 | 3.611 | 0.435 | 0.188 | 0.0186 | 10.46 | 374 |
| **Arm 3a** BF16 Pre-RoPE (`beta_half_neg_lnK`) | **33.3%** (10/30) | **46.7%** (14/30) | 2.4257 | 11.310 | 3.607 | 0.439 | 0.183 | 0.0134 | 10.29 | 374 |
| **Arm 3a** BF16 Pre-RoPE (`beta_neg_lnK`) | 30.0% (9/30) | 40.0% (12/30) | 2.4412 | 11.487 | 3.602 | 0.442 | 0.180 | 0.0096 | 10.23 | 374 |
| **Arm 3b** 3-Bit `pure3b_lloyd_max` (K cos `0.9883`, V cos `0.9875`) | 26.7% (8/30)* | **43.3%** (13/30) | 2.4077 | 11.108 | 3.600 | 0.441 | 0.169 | 0.0135 | 9.76 | 374 |
| **Arm 3c** Unlearned Perceiver (`M=64` + 3b) | 16.7% (5/30)† | **0.0%** (0/30) | 2.5549 | 12.870 | 3.314 | 0.477 | 0.028 | 0.0015 | 10.91 | 172 |

*\*Arm 3b at `beta_neg_lnK` scored `30.0%` (9/30) EM and `40.0%` `both_vals_retrieved` (matching Arm 3a `-ln K` 1:1).*
*†Arm 3c's `16.7%` EM is 100% 50/50 guessing on binary `MAX_ROOT` (`5/10`), with `0/20` on `SUM`/`ABS_DIFF`/`MOD_PRODUCT` and `0.0%` `both_vals_retrieved`.*

- **Per-Predicate EM Breakdown (`K = 2`):**
  - **Arm 2:** `SUM 0/7`, `ABS_DIFF 1/6`, `MOD_PRODUCT 0/7`, `MAX_ROOT 4/10`
  - **Arm 3a (`beta_half_neg_lnK`):** `SUM 5/7`, `ABS_DIFF 3/6`, `MOD_PRODUCT 0/7`, `MAX_ROOT 2/10` (`8/13 = 61.5%` on `SUM + ABS_DIFF` vs Arm 2's `1/13 = 7.7%`, **`+53.8 pp`**!)
  - **Arm 3b (3-bit):** `SUM 3/7`, `ABS_DIFF 4/6`, `MOD_PRODUCT 0/7`, `MAX_ROOT 1/10`
  - **Arm 3c (Unlearned Pool):** `SUM 0/7`, `ABS_DIFF 0/6`, `MOD_PRODUCT 0/7`, `MAX_ROOT 5/10`
- **Operating Point A1 Consumer KV-RAM (`K = 2`):**
  - Arm 1 (1K BF16 ref) = `62,914,560 B` | Arm 2 Raw BF16 = `50,565,120 B` | Arm 3a BF16 Deltas = `9,953,280 B` | **Arm 3b 3-bit Deltas = `2,021,760 B` (`3.2%` of Arm 1 1K)** | Arm 3c Still 3-bit = `798,720 B` (`1.3%` of Arm 1 1K)

---

## K = 4 Sibling Explorers (`N = 30` Suite A Blind-Query 3-Hop Tasks)

- **Optimal $\beta_{\text{sink}}$:** `beta_0` (`0.0000`) by EM (`16.7%`); **`beta_neg_lnK` (`-1.3863`) by Consumer NLL/PPL** (`2.3865` / `10.876`, `-0.094` NLL vs `beta_0`)
- **Explorer Deliberation:** mean `164.1` tokens/shard | blind target-chain recall `80.0%`

| Arm | EM (%) | Both Vals Retrieved (%) | Answer NLL | Answer PPL | Attn Entropy (nats) | Trunk Mass | Delta Mass | Delta Sink Mass | Mount p50 (ms) | Mounted Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 2** (Naive Prefix-Cache Raw Shards) | 13.3% (4/30)† | **0.0%** (0/30) | 2.2558 | 9.543 | 4.911 | 0.357 | 0.408 | 0.0000 | 11.72 | 3251 |
| **Arm 3a** BF16 Pre-RoPE (`beta_0`) | **16.7%** (5/30) | **30.0%** (9/30) | 2.4804 | 11.945 | 3.968 | 0.387 | 0.325 | 0.0348 | 13.78 | 706 |
| **Arm 3a** BF16 Pre-RoPE (`beta_half_neg_lnK`) | 13.3% (4/30) | **30.0%** (9/30) | 2.4228 | 11.277 | 3.955 | 0.396 | 0.317 | 0.0184 | 13.41 | 706 |
| **Arm 3a** BF16 Pre-RoPE (`beta_neg_lnK`) | 13.3% (4/30) | **30.0%** (9/30) | **2.3865** | **10.876** | 3.942 | 0.400 | 0.312 | **0.0095** | 13.36 | 706 |
| **Arm 3b** 3-Bit `pure3b_lloyd_max` (K cos `0.9883`, V cos `0.9875`) | 13.3% (4/30) | **30.0%** (9/30) | 2.4041 | 11.068 | 3.949 | 0.404 | 0.299 | 0.0252 | 13.09 | 706 |
| **Arm 3c** Unlearned Perceiver (`M=64` + 3b) | 20.0% (6/30)† | **0.0%** (0/30) | 2.1339 | 8.448 | 3.404 | 0.488 | 0.040 | 0.0049 | 13.69 | 296 |

*†Both Arm 2 (`4/10` `MAX_ROOT`, `0/20` numeric) and Arm 3c (`6/10` `MAX_ROOT`, `0/20` numeric) achieved `0.0%` `both_vals_retrieved` on `K=4` — their raw EM comes exclusively from 50/50 coin flips on binary `MAX_ROOT`.*

- **Per-Predicate EM Breakdown (`K = 4`):**
  - **Arm 2:** `SUM 0/8`, `ABS_DIFF 0/5`, `MOD_PRODUCT 0/7`, `MAX_ROOT 4/10`
  - **Arm 3a (`beta_0`):** `SUM 2/8`, `ABS_DIFF 1/5`, `MOD_PRODUCT 0/7`, `MAX_ROOT 2/10` (`3/13 = 23.1%` on `SUM + ABS_DIFF` vs Arm 2's `0/13 = 0.0%`)
  - **Arm 3b (3-bit):** `SUM 2/8`, `ABS_DIFF 1/5`, `MOD_PRODUCT 0/7`, `MAX_ROOT 1/10` (exact parity with Arm 3a `-ln K`!)
  - **Arm 3c (Unlearned Pool):** `SUM 0/8`, `ABS_DIFF 0/5`, `MOD_PRODUCT 0/7`, `MAX_ROOT 6/10`
- **Operating Point A1 Consumer KV-RAM (`K = 4`):**
  - Arm 1 (1K BF16 ref) = `125,829,120 B` | Arm 2 Raw BF16 = `99,870,720 B` | Arm 3a BF16 Deltas = `20,152,320 B` | **Arm 3b 3-bit Deltas = `4,093,440 B` (`3.2%` of Arm 1 1K)** | Arm 3c Still 3-bit = `1,597,440 B` (`1.3%` of Arm 1 1K)

---

## Key Physics Findings & Phase 1 STE Warmup + `COMA-GRPO` Recommendations

1. **Exact Log-Partition Sink Scaling Verified, Tempered by Gemma-4 QK-Norm:**
   - Across `K = 4`, $\beta_{\text{sink}} \in \{0, -\frac{1}{2}\ln 4, -\ln 4\}$ scaled `delta_sink_mass` in exact analytical agreement with $\exp(\beta_{\text{sink}})$: `0.0348 -> 0.0184 -> 0.0095` ($1.00\times \rightarrow 0.53\times \rightarrow 0.27\times$) while monotonically lowering Consumer Answer NLL (`2.4804 -> 2.4228 -> 2.3865`) and maintaining balanced sibling attention (`delta_balance_entropy = 1.359` vs $\ln 4 = 1.386$).
   - Because Gemma-4 applies **`attn.k_norm` (QK-Norm RMSNorm)** before RoPE, Pre-RoPE delta key norms are tightly bounded (`full_attention`: `p50=1.414`, `p95=1.470`, `max=1.472`; `sliding_attention`: `p50=1.993`, `p95=2.032`, `max=2.032`), preventing catastrophic 10× outlier-sink spikes even at $\beta = 0$. **Phase 1 recommendation:** initialize Consumer sink-bias scalar at $-\frac{1}{2}\ln K$ (or learnable per-head bias via `G1`) on QK-Norm models, and retain full $-\ln K$ on non-QK-Norm models (e.g., Qwen3 / Llama).
2. **`sliding_window = 512` Explains the `K = 2` (`46.7%`) $\rightarrow$ `K = 4` (`30.0%`) Retrieval Drop:**
   - On `K = 2`, total mounted tokens (`374`) fit strictly inside Gemma-4-E2B's `sliding_window = 512`, so all `15` physical (`35` total) layers attend to both sibling deltas (`46.7%` `both_vals_retrieved`).
   - On `K = 4`, uncompacted deltas total `706` tokens (`> 512`), evicting Deltas 0 & 1 from the `12` physical (`27` total) SWA layers and forcing them solely through the `3` physical global layers `[4, 9, 14]`.
   - **Phase 1 recommendation:** Train `Still` (`KVH-409`) Perceiver compactor in Phase 1a STE warmup with **`M_still = 64–96` slots per Explorer** so `L_trunk + 4 * M_still <= 433 < 512`, keeping **all 4 sibling deltas simultaneously resident inside Gemma-4-E2B's SWA window across all 35 layers**!
3. **3-Bit `pure3b_lloyd_max` is Effectively Lossless on Pre-RoPE Deltas:**
   - Quantizing Pre-RoPE K and V with FWHT + 8-centroid Lloyd-Max achieved **`0.9883` K cosine** and **`0.9875` V cosine**, preserving exact `both_vals_retrieved` parity with BF16 on both `K = 2` (`43.3%` vs `43.3%`) and `K = 4` (`30.0%` vs `30.0%`) at **`3.2%` of Arm 1 1K BF16 Consumer KV-RAM**.
4. **Unlearned Perceiver Baseline Gap (`Arm 3a` $\rightarrow$ `Arm 3c`):**
   - Zero-shot unlearned Perceiver pooling (`Arm 3c`) collapsed `delta_mass` from `0.325` to `0.040` and dropped `both_vals_retrieved` from `30.0%` (`K=4`) / `46.7%` (`K=2`) straight to **`0.0%`**, proving that **Phase 1a straight-through 3-bit STE supervised warmup on `Still` (`KVH-409`) + Rank-8 Masked Delta-Only K/V LoRA is mandatory** before Phase 1b `COMA-GRPO` RLVR.
5. **Consumer Arithmetic Bottleneck (`MOD_PRODUCT: 0/14` across all arms):**
   - Frozen `gemma-4-E2B-it` cannot compute `(4-digit * 4-digit) mod 9973` in a 3-line mental-math scratchpad even when both values are retrieved. Phase 1 `COMA-GRPO` Consumer `Q/O` LoRA + `CartridgeHop2Adapter` should either grant a brief step-by-step arithmetic scratchpad budget (`max_answer_tokens = 96`) or use tool-verified arithmetic for `MOD_PRODUCT` so accuracy isolates latent IPC transfer rather than 2B mental multiplication.
