# KVHawk v2.2.6 "Plato's Light" (`.kvlight v1.0`) Real-World Semantic & Code QA Report

Evaluated `N=100` unseen real-world Python/repo (`src/kvhawk/` + Python stdlib) comprehension tasks (`1289–3807` tokens, median `2879`) on `NVIDIA A100-SXM4-40GB`.

## Hardware, Compression & TTFT Speedup
- **GPU:** `NVIDIA A100-SXM4-40GB` | **Peak VRAM:** `19.101 GiB` | **Wall-Clock:** `1187.16 s`
- **`.kvkey` FP16 Size:** E2B = `8.525 MB`, E4B = `14.258 MB`
- **`.kvlight v1.0` Mean Payload:** BF16 = `16611.06 KiB` -> 3-bit (`pure3b_lloyd_max`) = `3252.79 KiB` (**`5.11x`** compression)
- **Reader TTFT (`E2B`):** Oracle Native = `225.743 ms` vs Refined 3-bit `.kvlight` = `650.628 ms` (**`0.35x`** TTFT speedup; BF16 = `0.64x`)
- **BF16 vs 3-bit Accuracy Delta (Refined):** `-1.00 pp`

## Real-World Semantic & Code QA Results (`N = 100`: `E4B -> .kvlight -> E2B` + 48-tok Local-Seam)

| Arm | Overall EM | % of Oracle | Symbol Lookup (34) | Cross-Fn Trace (33) | Bug/Config Diag (33) | Cos K / V | Mean TTFT | `.kvlight` Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Oracle (`E2B` Full Native Prefill) | **81.0%** (81/100) | 100.0% | 100.0% | 66.7% | 75.8% | — / — | 225.7 ms | — |
| No-Context (`E2B` Zero Source File) | **0.0%** (0/100) | 0.0% | 0.0% | 0.0% | 0.0% | — / — | — | — |
| Zero-Shot `v2.2.3` (`BF16 .kvlight`) | **51.0%** (51/100) | 63.0% | 73.5% | 18.2% | 60.6% | 0.7994 / 0.7577 | 348.0 ms | 16611.1 KiB |
| Zero-Shot `v2.2.3` (`3-bit .kvlight`) | **50.0%** (50/100) | 61.7% | 73.5% | 15.2% | 60.6% | 0.7919 / 0.7519 | 643.7 ms | 3252.8 KiB |
| **Refined `v2.2.6` (`BF16 .kvlight`)** | **76.0%** (76/100) | 93.8% | 97.1% | 57.6% | 72.7% | 0.8003 / 0.7574 | 350.9 ms | 16611.1 KiB |
| **Refined `v2.2.6` (`3-bit .kvlight`)** | **75.0%** (75/100) | 92.6% | 94.1% | 60.6% | 69.7% | 0.7927 / 0.7515 | 650.6 ms | 3252.8 KiB |

## `v2.2.3` 1-Hop / 2-Hop Regression Gate (`N = 50`)
- **Zero-Shot 3-bit:** `98.0%` (1-hop `96.0%`, 2-hop `100.0%`)
- **Refined BF16:** `98.0%` (1-hop `96.0%`, 2-hop `100.0%`) -> **PASS**
- **Refined 3-bit:** `98.0%` (1-hop `96.0%`, 2-hop `100.0%`) -> **PASS**

## Gate Scorecard
- `zero_nans`: **PASS**
- `e2b_kvkey_lt_15mb`: **PASS**
- `e4b_kvkey_lt_15mb`: **PASS**
- `refined_3bit_beats_nocontext`: **PASS**
- `refined_3bit_lifts_vs_zeroshot`: **PASS**
- `v223_reg_bf16_ge_95pct`: **PASS**
- `v223_reg_3bit_ge_95pct`: **PASS**
