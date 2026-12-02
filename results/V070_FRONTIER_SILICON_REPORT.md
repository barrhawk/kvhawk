# KVHawk v0.7.0 Frontier Live Colab `L4 24GB` (`sm_89`) Silicon Proof Report

- **Version / Branch:** `v0.7.0` on `feat/v070-frontier-next` (base commit `7315b9d`)
- **Provider & Silicon:** Google Colab **`NVIDIA L4` (`sm_89`, `22,563.1 MiB` VRAM)** — **STRICTLY Colab-only, ZERO Modal used (`modal_used: false`)**
- **Software Stack:** `torch 2.14.1+cu130`, `triton 3.8.0`, `transformers 5.22.1`, frozen `google/gemma-4-E2B-it` (`8,839.32 MiB` VRAM, 35 layers, unique global layers `[4, 9, 14]`, `head_dim=512`, `rot_dim=128`, `partial_rotary_factor=0.25`)
- **Unified Run (`v070-l4-1795856728`) + Fused Split-K & Real-NaN/Inf Verify (`v070-l4-1795858502`):** **6 / 6 sub-tracks across ALL 4 `v0.7.0` tracks PASSED (`all_tracks_passed: true`)** (`388.66 s` unified + `70.53 s` Pass 4 verify, `0.00 CU` Pass 4 balance delta)
- **Raw Machine-Readable Artifact:** `results/v070_frontier_silicon_report.json`

---

## Executive Scorecard (Live `NVIDIA L4` `sm_89` Silicon)

| Track | Breakthrough | Key Live `sm_89` Silicon Metrics | Status |
| :--- | :--- | :--- | :---: |
| **Track 1A** | `KVH-025` Single-Row `K=V` Fused 2-Launch Split-K Triton Decode (`H_q=16, H_kv=2, D=512, R=128`, BF16) | Exact **`1.60x` (`-37.5%`)** VRAM cut (`536.87 MB -> 335.54 MB` @ 131K); fused `Q+W` prologue + BF16 `v0..v3` + fused Triton reduce beats Dual-SDPA at **ALL** lengths `8K–131K` (**`0.3901 ms` / `1.832x`** @ 8K, **`1.5943 ms` / `105.24 GB/s` / `3.488x`** @ 65K, **`3.7888 ms` / `2.914x`** @ 131K `gemma4_neox`; `prefix`: **`0.4035 ms` / `1.980x`** @ 8K, **`3.6854 ms` / `2.992x`** @ 131K) and beats apples-to-apples Dual-Triton across **`32K–131K` (`1.01x–1.16x`)**; `B=2` & causal `Q=4` CUDA parity `<= 0.000244` | **PASS** |
| **Track 1B** | `KVH-025` Partial-128 3-Bit Paging + `KVH-027` 4-Token BF16 Sink Guard (Real `Gemma 4 E2B L4` + `26B-A4B`) | Real `E2B L4`: **`0.982807`** (`rot16`, **`+0.031185`** vs naive `0.951622`) and **`0.980930`** (`rot3`, **`8.39x`** vs dual BF16); `4.0x` fewer rotary dims repacked; **`0.0`** sink K/V error with `n_bf16_sinks=4` vs `0.6344`/`0.9383` (real E2B) & `34.00`/`33.95` (`26B-A4B` 50x sink spike, decode attn cos `0.999863` vs `0.861516`) | **PASS** |
| **Track 1C** | `KVH-028` FCA Stair Position Schedule (`M=16` parallel spans over `32K` Pool 0, Real `E2B L4` weights) | `pool0=32,768`, `M=16 x 512 (+16q)` (`active=8,448`, `total=41,216`), bounded `base_pos=8,192 <= 8,192`; live CUDA `1,169.68 ms` (`73.11 ms`/span); **`0.0` cross-span bleed** across all 15 sibling spans under `9,727.42`-delta adversarial span-7 perturbation | **PASS** |
| **Track 2** | Zero-Token Latent `L-8` Memory Paging (Frozen `Gemma 4 E2B` on strictly repo-disjoint OSS Python repos) | Held-out (`pallets__click` + `psf__requests`, 80 queries): **`Recall@5 = 0.3750`** (`+0.1500` / **`1.67x`** vs random `0.2250`, `+0.3750` vs Hop-1-only `0.0`); **`Hit@5 = 0.3750`**, `Recall@10 = 0.6125`, **`MRR = 0.2323`** (`1.68x` random); **`354,705 B` (`0.3383 MiB`)** `< 1 MiB`; **`0.0` logit drift**; **`0` decode tokens**; **`0.1218 ms`** proj (`0.2666 ms` total) vs **`2,494.56 ms`** 32-tok `[HOP_QUERY]` (**`9,358.74x` faster**); **`12` wrong->right flips** (`0.0% -> 15.0%`) | **PASS** |
| **Track 3** | Live CUDA KV-LSM Compactor wired to Live CUDA `TwoPointerModelKVCache` (500 concurrent mutations) | `7` live GPU Pool-0 swaps across `[4, 9, 14]`: **`swap_pool0_slab` p50 = `13,405 ns` (`0.01341 ms`)**, **p95 = `21,695 ns` (`0.02170 ms`)** (`<< 0.1 ms`); **`stale_reads = 0`**, **`lost_writes = 0`**, **`pool1_data_ptr_changes = 0`**, **`final_erratum_count = 0`**, **`final_tombstone_count = 0`**, `294,375` concurrent reads (`0.00179 ms` p50), `10/10` live GPU Two-Pointer decodes clean | **PASS** |
| **Track 4** | Real `Gemma 4 E2B` 3-Bit TurboQuant `KVPoisoningSentinel` & RFC-6962 Attestation (128 live GPU blocks) | Fitted on 64 clean `E2B L4` blocks, evaluated on 64 held-out clean + 40 poisoned blocks (incl. real `NaN`/`+Inf` poison): **`5/5` adversarial attacks detected (`100%`)** (bit-flip, swapped block ID, 100x cosine-preserving spike w/ spoofed metadata, NaN/+Inf, forged HMAC); **`AUROC = 1.000000`**, **`TPR = 1.0000` (`40/40`)**, **`clean_FPR = 0.0000` (`0/64`)**, **`scan_64blocks_p50 = 0.2326 ms`**, live GPU spot-check `min_cosine = 1.0` | **PASS** |

---

## Compute Unit (CU) Ledger & Strict Colab-Only Provenance

- **Hard Ceiling:** `4.50 CU` incremental across ALL `v0.7.0` GPU runs (`L4` rate = `2.33 CU/hr`)
- **Pre-Launch Account Balance:** `2335.20 CU` (external concurrent `lbv2-g4-res-1795845286` active on G4 during Pass 1; strictly untouched)
- **Post-Stop Account Balance:** `2333.14 CU` (`active_v070_sessions_post_run: 0`, `active_sessions_post_run: 0`, `usage_rate_post_run: 0.00/hr`)
- **Gross Account Delta (including external G4 overlap during Pass 1):** `2.06 CU`
- **Estimated L4-Only Wall Ceiling (including idle provisioning retries):** `2.7721 CU`
- **Estimated L4-Only Billed Incremental Burn:** **`1.3917 CU`** (`0.5437` Pass 1 est + `0.63` Pass 2 actual + `0.15` Pass 3 actual + `0.0680` Pass 4 active GPU est / `0.00` balance delta) — **well within `4.50 CU` ceiling**
- **Modal Usage:** **`false`** (ZERO Modal ever)

| Pass | Session | Elapsed | Est. L4 Wall CU | Actual Balance Delta | Purpose & Finding |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `v070-l4-1795853723` | `840 s` | `0.5437 CU` | `1.09 CU`* | Initial run (concurrent with external G4 session); revealed IPython stdout buffering |
| 2 | `v070-l4-1795854644` | `1899 s` | `1.2291 CU` | `0.63 CU` | Captured live pre-Split-K Track 1A bottleneck (`13.006 ms` / `25.8 GB/s` @ 131K), Track 1B/1C/2/3 live data, diagnosed `LSMCompactionTelemetry` JSON bug |
| 3 | `v070-l4-1795856728` | `461 s` | `0.2984 CU` | `0.15 CU` | Full 6/6 sub-tracks unified pass with initial Split-K Track 1A (`388.66 s`) |
| 4 | `v070-l4-1795858502` | `1083 s` (`105 s` GPU) | `0.7009 CU` (`0.0680 CU` active) | `0.00 CU` | Verified fused 2-launch Split-K Track 1A (`8K`: `0.390 ms` = `1.83x` SDPA, `32K–131K` beats apples-to-apples Dual-Triton, `B=2` & `Q=4` CUDA parity) + Track 4 real `NaN`/`+Inf` AUROC (`70.53 s` run) |

\* Pass 1 account delta includes concurrent billing from an external `G4` session (`11.20/hr`).

---

## Track 1 — `KVH-025` + `KVH-027` + `KVH-028` Live `sm_89` Silicon Proof

### 1A. Real `sm_89` CUDA PTX Optimization & Throughput (`src/kvhawk/keqv_single_row.py`)

Exact Gemma-4 `26B-A4B` global layer geometry: `B=1, H_q=16, H_kv=2, head_dim=512, rot_dim=128`, `bfloat16`, `Q_len=1` (plus `B=2` batched Split-K and `Q_len=4` causal parity verified on CUDA).

**Real `sm_89` Silicon Diagnosis & Two-Stage Optimization:**
- Pass 2 revealed that the original `_single_row_keqv_decode_kernel` (`grid=(16, 1)`, `BLOCK_N=32`, holding 5 simultaneous `(32, 128)` FP32 tiles = `20,480` live floats per CTA) suffered severe `sm_89` register spilling and 16/58 SM under-utilization: **`13.006 ms` (`25.80 GB/s`)** at `kv_len=131,072` (`gemma4_neox`), losing to PyTorch Dual-SDPA (`10.928 ms`).
- Pass 3 added `_single_row_keqv_decode_splitk_kernel`, cutting `131K` to `3.881 ms`, but still burned `~30` PyTorch launch ops per call (`_extract_nope_mask` + `q_eff` prep + Python Split-K reduce), losing at `8K` (`0.829 ms`, `0.85x` SDPA) and `32K` (`0.90x` Dual-Triton).
- Pass 4 fused `k_norm.weight` folding and rotary/NoPE routing directly into the Triton CTA prologue (`0` host prep launches), kept `v0..v3` in native BF16 slab registers across softmax (2x lower live register footprint, deferring `v0` load in `prefix` layout), and added `_single_row_splitk_reduce_kernel` (1-launch fused reduction) — benchmarked against a strictly apples-to-apples Dual-Triton baseline using the identical `8/16/32` `n_splits` schedule and identical fused Triton reduce kernel.
- Result: **`2.13x` faster at `8K`** (`0.8294 ms -> 0.3901 ms`), now beating PyTorch Dual-SDPA across **ALL** context lengths `8K–131K` (**`1.832x–3.488x`**) AND beating apples-to-apples Dual-Triton across **`32K–131K` (`1.009x–1.158x`)** while cutting VRAM by an exact **`1.60x` (`-37.5%`)**.

| Layout | `kv_len` | Single-Row VRAM | Dual-KV VRAM | Pre-Fix SR (ms) | **Fused Split-K SR (ms)** | **SR HBM (GB/s)** | Dual-SDPA (ms) | Dual-Triton (ms) | **vs SDPA** | **vs Dual-Triton** | Max Diff vs SDPA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_neox` | `8,192` | `20.97 MB` | `33.55 MB` | `1.0035` | **`0.3901`** | `53.80` | `0.7148` | `0.3420` | **`1.832x`** | `0.877x` | `0.000488` |
| `gemma4_neox` | `32,768` | `83.89 MB` | `134.22 MB` | `3.4867` | **`1.0455`** | `80.25` | `2.8385` | `1.0547` | **`2.715x`** | **`1.009x`** | `0.000977` |
| `gemma4_neox` | `65,536` | `167.77 MB` | `268.44 MB` | `6.6929` | **`1.5943`** | **`105.24`** | `5.5613` | `1.6916` | **`3.488x`** | **`1.061x`** | `0.000488` |
| `gemma4_neox` | `131,072` | `335.54 MB` | `536.87 MB` | `13.0058` | **`3.7888`** | `88.57` | `11.0408` | `4.3325` | **`2.914x`** | **`1.144x`** | `0.000488` |
| `prefix` | `8,192` | `20.97 MB` | `33.55 MB` | `1.0066` | **`0.4035`** | `52.02` | `0.7987` | `0.3522` | **`1.980x`** | `0.873x` | `0.000488` |
| `prefix` | `32,768` | `83.89 MB` | `134.22 MB` | `3.2164` | **`1.0148`** | `82.68` | `2.8160` | `1.0496` | **`2.775x`** | **`1.034x`** | `0.000977` |
| `prefix` | `65,536` | `167.77 MB` | `268.44 MB` | `6.1409` | **`1.8166`** | `92.37` | `5.5859` | `1.8340` | **`3.075x`** | **`1.010x`** | `0.000977` |
| `prefix` | `131,072` | `335.54 MB` | `536.87 MB` | `11.9337` | **`3.6854`** | `91.05` | `11.0275` | `4.2691` | **`2.992x`** | **`1.158x`** | `0.000488` |

**Exact Live CUDA Parity across `k_norm` Regimes, Batched `B=2`, & Causal `Q=4`:**
- `gemma4_neox` (`cond=1.0`, `kv=8,192`): `0.000244` vs single-row PT, `0.000488` vs Dual-SDPA, causal `Q=4` diff `0.000244`
- `gemma4_neox` (`cond=5.0`, `kv=8,192`): `0.000061` vs single-row PT, `0.001953` vs Dual-SDPA, causal `Q=4` diff `0.000244`
- `gemma4_neox` (`B=2`, `cond=5.0`, `kv=4,096`): `0.000122` vs single-row PT
- `prefix` (`cond=1.0`, `kv=8,192`): `0.000031` vs single-row PT, `0.000977` vs Dual-SDPA, causal `Q=4` diff `0.000002`
- `prefix` (`cond=5.0`, `kv=8,192`): `0.000244` vs single-row PT, `0.003906` vs Dual-SDPA, causal `Q=4` diff `0.000244`
- `prefix` (`B=2`, `cond=5.0`, `kv=4,096`): `0.000244` vs single-row PT

### 1B. Live `google/gemma-4-E2B-it` & `26B-A4B` `SingleRow3BitPagedCache` + `KVH-027` BF16 Sink Guard

Live inspection of `google/gemma-4-E2B-it` confirmed its 3 unique global layers (`[4, 9, 14]`) have **`head_dim=512`, `rot_dim=128`, `partial_rotary_factor=0.25`, `H_q=8`, `H_kv=1`, `k_norm cond=1.0`** (`D=256` belongs to the sliding layers).

| Stream (`gemma4_neox`, `D=512, R=128`) | Naive Double-Quant Cos | **KVH-025 Partial `rot16` Cos** | **KVH-025 Partial `rot3` Cos** | Repack Reduction | Guarded Sink K/V Err (`4` BF16) | Unguarded Sink K/V Err (`0` BF16) | Decode Attn Cos (Guarded vs Unguarded) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real `Gemma 4 E2B` `L4` K-stream** (`512` tok) | `0.951622` | **`0.982807`** (`+0.031185`) | **`0.980930`** (`+0.029308`) | `4.0x` | **`0.0` / `0.0`** | `0.0412` / `0.6344` | `0.999722` vs `0.999719` |
| **Real `Gemma 4 E2B` `L4` V-stream** (`512` tok) | `0.951598` | **`0.982726`** (`+0.031128`) | **`0.979609`** (`+0.028011`) | `4.0x` | **`0.0` / `0.0`** | `0.9383` / `0.9383` | `0.999297` vs `0.999291` |
| **`26B-A4B` Geom (`50x` Sink Spike, `cond=1.0`)** | `0.951675` | **`0.982785`** (`+0.031111`) | **`0.978623`** (`+0.026948`) | `4.0x` | **`0.0` / `0.0`** | `34.0000` / `33.9483` | **`0.999863`** vs `0.861516` (`0.086` vs `227.0` max err) |

- 3-bit `V` payload (`body_v_idx`, `body_v_norm`) verified **100% bitwise untouched** across all runs.
- Compression vs Dual BF16: **`4.55x`** (`rot_bits=16`, `450 B/head`) and **`8.39x`** (`rot_bits=3`, `244 B/head`).

### 1C. Live CUDA `KVH-028` FCA Stair Schedule (`M=16` over `32K` Pool 0, Real `E2B L4` Weights)

- Schedule: `pool0_len = 32,768`, `M = 16` parallel spans of `512` tokens + `16` query probe tokens each (`active_len = 8,448`, `total_len = 41,216`).
- Bounded RoPE stair base: **`base_pos = 8,192 <= max_rope_gap (8,192)`** (identical start position for all 16 spans).
- Live CUDA `block_sparse` latency: **`1,169.681 ms` p50 (`1,167.017 ms` min; `73.105 ms`/span amortized)**.
- Adversarial span-7 mutation (`* 1000.0 + 77.0` on K, `* 1000.0 - 42.0` on V): victim output delta **`9,727.4219`**, **`max_cross_span_bleed_other_15 == 0.0`** (exact zero bleed across all 15 sibling spans).
- CUDA `block_sparse` vs `dense_mask` numerical parity (`1024` Pool 0 + `16 x 64` spans): **`0.003906`** max abs diff.

---

## Track 2 — Zero-Token Latent `L-8` Memory Paging (Live Frozen `google/gemma-4-E2B-it`)

- **Strictly Disjoint Real Open-Source Python Multi-Hop Corpora (`0` repo / `0` file / `0` symbol overlap):**
  - **Train (`240` queries, `187` cross-file caller edges):** `Textualize__rich`, `encode__httpx`, `fastapi__fastapi`, `pallets__jinja`
  - **Val (`23` queries, `8` caller edges):** `python-attrs__attrs`
  - **Held-Out Test (`80` queries, `51` caller edges):** `pallets__click`, `psf__requests`
  - `956` unique AST code blocks embedded via `Xenova/bge-small-en-v1.5` (`384`-dim); `32` candidate blocks per query (`3` Hop-1 + `1` tombstoned + `1` oracle target + `27` same-repo distractors).

| Metric (Strictly Held-Out Unseen Repos: `click` + `requests`, `N=80`) | Hop-1 Only | Random Baseline | **KVHawk Latent `L-8` Hop** | Lift / Delta |
| :--- | :---: | :---: | :---: | :---: |
| **`Recall@5`** | `0.0000` | `0.2250` | **`0.3750`** | **`+0.1500` (`1.67x` vs random, `+0.3750` vs Hop-1)** |
| **`Hit@5`** | `0.0000` | `0.2250` | **`0.3750`** | **`+0.1500`** |
| **`Recall@1` / `Recall@10`** | `0.0000` / `0.0000` | `0.0750` / `0.3625` | **`0.1000` / `0.6125`** | `+0.0250` / **`+0.2500`** |
| **`MRR`** | `0.0000` | `0.1386` | **`0.2323`** | **`+0.0937` (`1.68x` vs random)** |
| **End-to-End Exact Answer Accuracy (`flips_wrong_to_right`)** | `0.0000` (`0/80`) | — | **`0.1500` (`12/80`)** | **`+12` wrong -> right flips** |
| **Decode Tokens Spent per Hop** | `0` | — | **`0`** | **`32` tokens saved vs `[HOP_QUERY]`** |
| **Hop Wall Latency (p50)** | — | `2,494.559 ms` (32-tok text `[HOP_QUERY]`) | **`0.26655 ms`** (`0.12177 ms` proj + `0.14478 ms` ret) | **`9,358.74x` faster** |
| **Serialized Artifact Size / Invariants** | — | — | **`354,705 B` (`0.3383 MiB`)** `< 1 MiB` | `max_logit_drift = 0.0`, `excluded_leaks = 0`, SHA-256 verified |

---

## Track 3 — Live CUDA KV-LSM Compactor + `TwoPointerModelKVCache` (500 Concurrent Mutations)

Wired `BackgroundKVLSMCompactor` directly to a live CUDA `TwoPointerModelKVCache` over all 3 unique global layers `[4, 9, 14]` of `google/gemma-4-E2B-it` (`PackedKVSlab` Pool 0 + persistent `DenseKVTail` Pool 1) across 500 interleaved inserts, updates, and deletes with 3 concurrent foreground reader threads and live GPU `TwoPointerKVCacheHandle.decode_attention(...)` probes:

- **Live GPU Pool-0 Swaps (`swap_pool0_slab`):** `7` completed across `[4, 9, 14]` (`8` dirty-only CUDA TurboQuant extractions, `non_dirty_blocks_extracted = 0`)
- **Real GPU `swap_pool0_slab` Latency:** **p50 = `13,405 ns` (`0.013405 ms`)**, **p95 = `21,695 ns` (`0.021695 ms`)** — **`< 0.1 ms`**
- **Zero-Anomaly Concurrency Invariants:**
  - `stale_reads`: **`0`**
  - `lost_writes`: **`0`**
  - `read_your_writes_failures`: **`0`**
  - `pool1_data_ptr_changes`: **`0`** (`0.0` Pool 1 `data_ptr()` change across all 7 GPU swaps!)
  - `pool0_data_ptr_swaps_verified`: **`7 / 7`**
  - `final_erratum_count`: **`0`** (`7` erratum resets, `88` tombstones reclaimed, `6` mid-compaction merges)
  - `final_tombstone_count`: **`0`**
  - `foreground_reader_total_reads`: **`294,375`** (`p50 = 0.00179 ms`, `p99 = 0.00548 ms`)
  - `gpu_twoptr_decode_checks`: **`10 / 10` finite, `0` errors**

---

## Track 4 — Real `Gemma 4 E2B` TurboQuant `KVPoisoningSentinel` & RFC-6962 Attestation

Harvested **128 real `Gemma 4 E2B` global layer `L4` 3-bit TurboQuant `k_norm`/`r_norm` blocks** live on CUDA (`64` calibration blocks: median `k_norm = 1.4697`, median `r_norm = 0.3406`; `64` strictly held-out clean eval blocks + `40` adversarially poisoned blocks):

- **Clean Held-Out Cartridge Attestation:**
  - HMAC-SHA256 signature valid: **`true`**
  - Live GPU Gemma-4 re-extraction spot-check passed: **`true`** (`min_cosine_observed = 1.000000`)
  - Clean Sentinel false positives: **`0 / 64` (`clean_FPR = 0.0000`)**
- **All 5 Adversarial Attack Classes Detected (`5 / 5 = 100%`):**
  1. **1-bit flip in stored quantized KV payload:** DETECTED (RFC-6962 Merkle proof rejected + spot-check failed)
  2. **Swapped block ID (blocks 3 & 19):** DETECTED (spot-check failed, flagged IDs `[3, 19]`)
  3. **`100x` cosine-preserving attention-sink norm spike (rebuilt Merkle root + spoofed norm metadata):** DETECTED (spot-check failed on real payload norms; Sentinel flagged `16/16` spiked blocks)
  4. **`NaN` / `+Inf` poison injection (blocks 7 & 11):** DETECTED (Sentinel flagged `[7, 11]`)
  5. **Forged HMAC signature (1-nibble tamper + wrong attacker key):** DETECTED (`tampered_sig_valid = false`, `wrong_key_sig_valid = false`)
- **Held-Out Real Gemma-4 Sentinel Benchmark (`64` clean + `40` poisoned, incl. real `NaN` & `+Inf`):**
  - **`AUROC = 1.000000`**
  - **`TPR = 1.0000` (`40 / 40`)**
  - **`clean_FPR = 0.0000` (`0 / 64`)**
  - **64-block scan latency:** **`p50 = 0.2326 ms`**, **`p99 = 0.4747 ms`** (`< 0.5 ms`)

---

## Honest Misses, Caveats & Engineering Observations

1. **Track 1A Short-Context & Peak-BW Gap vs Dual-Triton (`kv_len = 8,192` & `131K` min):** Fusing `Q+W` into the CTA prologue and adding `_single_row_splitk_reduce_kernel` cut `8K` latency `2.13x` (`0.8294 ms -> 0.3901 ms`), flipping `8K` vs Dual-SDPA into a **`1.83x–1.98x` win** and flipping `32K` vs apples-to-apples Dual-Triton into a **`1.01x–1.03x` win** (`1.01x–1.16x` across `32K–131K` p50). However, at `8K` Dual-Triton (`0.342–0.352 ms`) is still `~0.05 ms` faster (`0.87x–0.88x`), and because Single-Row holds 3–4 BF16 `v` tiles live across softmax whereas Dual-Triton streams 1 tile at a time, Single-Row's raw HBM utilization (`89–105 GB/s`) still trails Dual-Triton's (`124–159 GB/s`, `3.25–3.31 ms` min at `131K`).
2. **Track 1B Real `E2B` Global Geometry & Post-RMSNorm Sink Ratio:** Live `google/gemma-4-E2B-it` global layers `[4, 9, 14]` have `head_dim=512, rot_dim=128` (not `D=256, R=64`, which are sliding layers). On real `E2B L4` post-`k_norm` tensors, `sink_to_body_norm_ratio` is `~1.0002` because `k_norm` normalizes norms per token; guarding `4` BF16 sinks still cuts sink tensor error to exact `0.0` vs `0.6344`/`0.9383`, while the catastrophic decode collapse (`0.999863` vs `0.861516`, `0.086` vs `227.0` max err) appears under `50x` unnormalized sink spikes (`26B-A4B` regime).
3. **Track 1C Eager PyTorch FCA Throughput:** `fca_parallel_span_attention(..., mode="block_sparse")` executes `1,169.68 ms` for `16` spans over `32K` Pool 0 because each span runs eager FP32 matmul against `32K` Pool 0; a fused Triton/FlashAttention FCA kernel would cut this by an order of magnitude while keeping the exact same `0.0` cross-span bleed schedule.
4. **Track 2 Cross-Repo Zero-Shot Ceiling:** Training a `< 350 KiB` MLP strictly on `240` examples across 4 Python repos achieves `Recall@5 = 0.3750` (`1.67x` random) and `12/80` (`15.0%`) end-to-end exact-match answer flips on 2 completely unseen repos (`click`/`requests`) with zero keyword leakage and zero decode tokens. Scaling the multi-repo training set from `240` to `2,000+` real trajectories is the clear lever to push zero-shot `Recall@5` past `0.65+`.
