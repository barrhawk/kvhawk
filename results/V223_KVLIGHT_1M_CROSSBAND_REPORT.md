# KVHawk v2.2.3 "Plato's Light" (`.kvlight v1.0`) Stage 1a-v3 Report

Scaled `1M+` Token + Cross-Band Residual Mixing `.kvkey` Spokes (`CrossBandResidualMLPSpoke`) on Live Pure BF16 `google/gemma-4-E2B-it` <-> `google/gemma-4-E4B-it`.

## Hardware & Training Summary
- **GPU:** `NVIDIA L4` | **Peak VRAM:** `17.633 GiB` | **Total Wall-Clock:** `2424.9 s`
- **`.kvkey` FP16 Size:** E2B = `8.525 MB` (`< 15.0 MB`), E4B = `14.258 MB` (`< 15.0 MB`)
- **Scaled Disjoint Corpus:** `1,089,536` total tokens (`921,600` scrubbed open-vocab + `167,936` across `768` mixed `283` 1-hop / `485` 2-hop multi-chain sequences)
- **Training Schedule:** Stage 0 (`1200` 1M+ pre-align steps) + `280` L_KL-splice steps (`180` BF16 + `100` 3-bit STE QAT), `grad_accum=4`, `lr=0.00018`, `answer_kl_weight=12.0x`, `lambda_cos_k=1.5`, `lambda_cos_v=3.5`
- **Stage 0 Cos (K / V) Train -> Held-Out:** `E2B->E4B`: `0.8436/0.7383` -> `0.8676/0.7221`, `E4B->E2B`: `0.8619/0.8189` -> `0.8627/0.7777`
- **Training Wall-Clock & Final Answer KL:** `E2B->E4B`: `653.8 s` (ans KL `0.0036`), `E4B->E2B`: `539.0 s` (ans KL `0.1167`)

## Head-to-Head Held-Out Evaluation (`N = 50`: 25 1-Hop + 25 2-Hop)

| Arm | EM Accuracy | % of Native | 1-Hop | 2-Hop | Answer NLL | KL vs Native | Cos K / V | Mount Latency | `.kvlight` Size | v2.2.1 MLP (1H / 2H) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native `E2B` BF16 Ceiling | **100.0%** (50/50) | 100.0% | 100.0% | 100.0% | 0.0000 | 0.0000 | — / — | — ms | — KiB | 100.0% |
| Native `E4B` BF16 Ceiling | **100.0%** (50/50) | 100.0% | 100.0% | 100.0% | 0.0015 | 0.0000 | — / — | — ms | — KiB | 100.0% |
| **`E4B -> .kvlight (BF16) -> E2B` (v2.2.3)** | **98.0%** (49/50) | 98.0% | 96.0% | 100.0% | 0.1931 | 0.1929 | 0.8521 / 0.7749 | 22.792 ms | 1108.2 KiB | 34.0% (68% / 0%) |
| **`E4B -> .kvlight (3-bit) -> E2B` (v2.2.3)** | **98.0%** (49/50) | 98.0% | 96.0% | 100.0% | 0.1790 | 0.1788 | 0.846 / 0.7695 | 42.93 ms | 224.88 KiB | 32.0% (64% / 0%) |
| **`E2B -> .kvlight (BF16) -> E4B` (v2.2.3)** | **82.0%** (41/50) | 82.0% | 96.0% | 68.0% | 0.1389 | 0.1377 | 0.8607 / 0.7197 | 19.874 ms | 1108.2 KiB | 42.0% (80% / 4%) |
| **`E2B -> .kvlight (3-bit) -> E4B` (v2.2.3)** | **76.0%** (38/50) | 76.0% | 92.0% | 60.0% | 0.1633 | 0.1610 | 0.8557 / 0.7148 | 39.892 ms | 224.88 KiB | 40.0% (76% / 4%) |

## Gate Scorecard
- `e2b_kvkey_lt_15mb`: **PASS**
- `e4b_kvkey_lt_15mb`: **PASS**
- `train_tokens_ge_1m`: **PASS**
- `cos_v_e2b_to_e4b_gt_085`: **FAIL**
- `cos_v_e4b_to_e2b_gt_085`: **FAIL**
- `e2b_to_e4b_2hop_lift_vs_v221`: **PASS**
- `e4b_to_e2b_2hop_lift_vs_v221`: **PASS**
- `e4b_to_e2b_bf16_ge_92pct_native`: **PASS**
- `e4b_to_e2b_3bit_ge_92pct_native`: **PASS**
- `e2b_to_e4b_bf16_ge_80pct_native`: **PASS**
- `e2b_to_e4b_3bit_ge_80pct_native`: **FAIL**
