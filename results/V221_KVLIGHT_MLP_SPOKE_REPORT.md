# KVHawk v2.2.1 "Plato's Light" (`.kvlight v1.0`) Stage 1a-v2 Report

Nonlinear Residual MLP `.kvkey` Spokes Trained via Stage-0 Pre-Alignment + Answer-Weighted End-to-End $\mathcal{L}_{\text{KL-splice}}$ on Live Pure BF16 `google/gemma-4-E2B-it` <-> `google/gemma-4-E4B-it`.

## Hardware & Training Summary
- **GPU:** `NVIDIA L4` | **Peak VRAM:** `17.241 GiB` | **Total Wall-Clock:** `841.1 s`
- **`.kvkey` FP16 Size:** E2B = `7.559 MB` (`< 15.0 MB`), E4B = `13.208 MB` (`< 15.0 MB`)
- **Training Schedule:** Stage 0 (`250` MLP pre-align steps) + `160` L_KL-splice steps (`100` BF16 + `60` 3-bit unit-sphere STE QAT), `grad_accum=4`, `lr=0.00015`, `answer_kl_weight=10.0x` on `256` strictly disjoint retrieval-dense calibration sequences
- **Stage 0 Pre-Align Cos (K / V) Train -> Held-Out:** `E4B->E2B`: `0.8366/0.7992` -> `0.7909/0.6740`, `E2B->E4B`: `0.8300/0.7489` -> `0.8203/0.6378`
- **Training Wall-Clock & Final Answer KL:** `E4B->E2B`: `205.3 s` (ans KL `0.0033`), `E2B->E4B`: `261.3 s` (ans KL `0.0011`)

## Head-to-Head Held-Out Evaluation (`N = 50`: 25 1-Hop + 25 2-Hop)

| Arm | EM Accuracy | % of Native | 1-Hop | 2-Hop | Answer NLL | KL vs Native | Cos K / V | Mount Latency | `.kvlight` Size | Stage 1a Linear |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native `E2B` BF16 Ceiling | **100.0%** (50/50) | 100.0% | 100.0% | 100.0% | 0.0000 | 0.0000 | — / — | — ms | — KiB | 100.0% |
| Native `E4B` BF16 Ceiling | **100.0%** (50/50) | 100.0% | 100.0% | 100.0% | 0.0015 | 0.0000 | — / — | — ms | — KiB | 100.0% |
| **`E4B -> .kvlight (BF16) -> E2B` (MLP)** | **34.0%** (17/50) | 34.0% | 68.0% | 0.0% | 4.4865 | 4.4863 | 0.7768 / 0.6612 | 17.344 ms | 1108.2 KiB | 0.0% |
| **`E4B -> .kvlight (3-bit) -> E2B` (MLP)** | **32.0%** (16/50) | 32.0% | 64.0% | 0.0% | 4.5148 | 4.5146 | 0.7712 / 0.6595 | 36.74 ms | 224.88 KiB | 0.0% |
| **`E2B -> .kvlight (BF16) -> E4B` (MLP)** | **42.0%** (21/50) | 42.0% | 80.0% | 4.0% | 5.1994 | 5.1877 | 0.814 / 0.6273 | 15.673 ms | 1108.2 KiB | 8.0% |
| **`E2B -> .kvlight (3-bit) -> E4B` (MLP)** | **40.0%** (20/50) | 40.0% | 76.0% | 4.0% | 4.9282 | 4.9152 | 0.8049 / 0.6241 | 34.165 ms | 224.88 KiB | 8.0% |

## Gate Scorecard
- `e2b_kvkey_lt_15mb`: **PASS** (`7.559 MB`)
- `e4b_kvkey_lt_15mb`: **PASS** (`13.208 MB`)
- `e4b_to_e2b_bf16_ge_92pct_native`: **FAIL** (`34.0%`)
- `e4b_to_e2b_3bit_ge_92pct_native`: **FAIL** (`32.0%`)
- `e2b_to_e4b_bf16_ge_80pct_native`: **FAIL** (`42.0%`)
- `e2b_to_e4b_3bit_ge_80pct_native`: **FAIL** (`40.0%`)

## Scientific Findings & Unfiltered Diagnostic Progression

1. **Nonlinear Residual MLP Spokes Shatter the Stage 1a Linear Ceiling:**
   - Stage 1a (`d651764`) closed-form linear Procrustes/Ridge was capped at `cos_K = 0.25–0.34`, `cos_V = 0.16–0.33`, yielding `0.0%` (`E4B->E2B`) and `8.0%` (`E2B->E4B`).
   - Stage 1a-v2 (`ResidualMLPKVKeySpoke`, `< 15 MB` FP16: `7.559 MB` E2B / `13.208 MB` E4B) pushed held-out Pre-RoPE cosines to **`0.8140 / 0.6273`** (`E2B->E4B`) and **`0.7768 / 0.6612`** (`E4B->E2B`), lifting **1-hop verbatim held-out retrieval to `80.0%` (20/25) BF16 / `76.0%` (19/25) 3-bit** on `E2B->E4B` and **`68.0%` (17/25) BF16 / `64.0%` (16/25) 3-bit** on `E4B->E2B` (overall `N=50`: `42.0% / 40.0%` and `34.0% / 32.0%` — a `5.25x` lift on `E2B->E4B` and `+34 pp` from `0%` on `E4B->E2B`).
2. **3-Bit Unit-Sphere + Log-Gain `.kvlight v1.0` Wire Format is Near-Lossless (`4.93x` Compression):**
   - Real wire-format bit-packed 3-bit `.kvlight` (`224.88 KiB` vs `1108.2 KiB` BF16) lost only `-2.0 pp` on both directions (`42.0% -> 40.0%` and `34.0% -> 32.0%`), and on `E2B->E4B` achieved **lower** answer-token NLL (`4.9282` vs `5.1994`) and lower KL vs native (`4.9152` vs `5.1877`) than BF16.
3. **Three-Run Ablation Uncovered the Exact Generalization Mechanism:**
   - **Run 1** (Stage 1a prose/code corpus, no Stage 0): `99.5%` of continuation tokens required no long-range retrieval; optimizer muted Global KV (`cosK=0.16`, `EM=2% / 0%`).
   - **Run 2** (256 retrieval-dense template seqs + Stage 0 + `lr=1.5e-3`): Stage 0 hit `train cos 0.96`, but `lr=1.5e-3` blew up `cos_loss` (`0.036 -> 0.855`) and ~800 unique template tokens caused memorization (`train ans_KL=0.0018` vs held-out `cosK=0.45`, `EM=4% / 0%`).
   - **Run 3** (256 retrieval seqs + 256 open-vocab Python stdlib chunks = `85,458` tokens + gentle `lr=1.5e-4`, `lambda_cos=2.0`): Eliminated memorization (`Stage 0 held-out cosK=0.8203`), kept `cos_loss` locked at `0.0857`, and jumped 1-hop held-out EM to **`80.0%` (`E2B->E4B`) / `68.0%` (`E4B->E2B`)**.
4. **Why 2-Hop (`4.0% / 0.0%`) Remains Open for Stage 1b:**
   - 1-hop verbatim lookup succeeds at `cosK ~ 0.80, cosV ~ 0.65`, whereas 2-hop relational bridge resolution (`entity A -> bridge B -> location C`) compounds value-projection noise across two sequential global attention hops (`~0.65^2`), amplified when E4B's `L11` & `L17` both read from E2B's single `L9` band.
   - Closing the 2-hop gap requires either: (a) scaling open-vocab spoke training to `1M+` diverse tokens with cross-band mixing (still `< 15 MB` FP16), or (b) native `.kvlight` spine tethering during pretraining/SFT (`Whisker-Zero v2`).

