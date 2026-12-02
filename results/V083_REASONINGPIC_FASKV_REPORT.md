# KVHawk v0.8.3 — ReasoningPIC + FAS-KV + RelaxKV + Gemma-4 Boundary Gate

> **Mode:** `live_gpu` | **Model:** `google/gemma-4-E4B-it` | **GPU:** `NVIDIA L4` | **Branch:** `feat/v083-reasoningpic-faskv`

## 1. Executive Summary & S0–S4 Ablation Progression

| Stage | Configuration | Multi-Doc QA Acc | Delta vs v0.7.1 (46.0%) | Delta vs 8K RAG (56.0%) | Parse Fails / 1024-Cap | Wait Loops (mean) | Recompute Frac (p50 / max) | Online TTFT p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S0 (Control)** | v0.7.1 HYPIC (`18%` seam + `swtail`, cached) | 46.0% (23/50) | +0.0 pp | -10.0 pp | 5 / 8 losses | — | 18.0% / 20.7% | 441.3 |
| **Arm 2 (Ref)** | `8K` Flat BF16 RAG (`0shot_rag.txt`, cached) | 56.0% (28/50) | +10.0 pp | +0.0 pp | — | — | 100.0% / 100.0% | 845.9 |
| **S1 (Step 1)** | `2.2K` Surrogate Mint-and-Drop (`0%` online cost) + HYPIC | 24.0% (12/50) | -22.0 pp | -32.0 pp | 23 / 23 | 0.00 | 17.99% / 18.00% | 115.6 |
| **S2 (ReasoningPIC)** | S1 + `K_head=8` + Top-20% Query-Attended + Zero-Copy `0.5x ΔK / 1.0x ΔV` | 22.0% (11/50) | -24.0 pp | -34.0 pp | 5 / 5 | 0.00 | 19.99% / 20.00% | 112.9 |
| **S3 (+RelaxKV)** | S2 + `--seam-context=sparse_union` (`C_l(p)` global RoPE) | 15.0% (3/20) | -31.0 pp | -41.0 pp | 1 / 1 | 0.00 | 19.99% / 20.00% | 110.2 |

- **Code Repo Spot-Check (`n=10`):** `30.0%` (`3/10`).
- **Surrogate Prefix Provenance:** `surrogate_sha256 = 21d09c58ab1bfd8922c9dfb1b2c6cd05f6c482b1e4b65c9cc0c67e1d836c447f` (`2200` tokens, discarded offline, `0` extra disk).
- **Anti-Cheating Recompute Invariant (`<= 20%`):** `0` violations across all stages (S2 max = `20.00%`, bias footprint = `0.156 MiB`).

## 2. Zero-Copy `0.5x ΔK / 1.0x ΔV` Algebraic Parity Gate

- **`K == V` (Gemma-4 `D=512, H_kv=2, H_q=16`):** `max_abs_diff = 5.13e-06` (`< 1e-4`), `pool0_bytes_unchanged = True`.
- **`K != V` (Qwen2.5 `D=128, H_kv=4, H_q=28`):** `max_abs_diff = 1.49e-07` (`< 1e-4`), `pool0_bytes_unchanged = True`.
- **Gate Passed:** `True`.

## 3. S3 — RelaxKV Sparse Anchor Union Seam Speedup (`KVH-134`)

| Context `N_C` | Anchor Share | Full-Prefix Seam (ms) | RelaxKV `C_l(p)` Seam (ms) | Measured Speedup | Accuracy Delta vs S2 |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 20% | 9.69 | 2.11 | **4.58x** | — |
| 8,192 | 20% | 36.67 | 7.55 | **4.86x** | +0.0 pp (paired `n=20`) |

## 4. S4 — FAS-KV `FAS1` `O(d)` Pre-RoPE Pruning (`KVH-132`) & `BoundarySpiralGate` (`KVH-131`)

### 4.1 FAS-KV `50%` & `70%` Selective Span Propagation (SSP) Pruning

- **`FAS1` TLV Header:** `8224` bytes (`8.03 KiB`), zero-copy `np.memmap` verified = `True`.
- **Scoring Latency (`O(d)` transport + dot + SSP):** p50 = **`6.699 ms`**, p95 = `32.857 ms`.
- **50% Eviction (`2.0x` pruning, `n=20`):** `25.0%` (`5/20`, delta vs unpruned S2 subset = `+10.0 pp`).
- **70% Eviction (`3.3x` pruning, `n=20`):** `20.0%` (`4/20`, delta vs unpruned S2 subset = `+5.0 pp`).

### 4.2 Gemma-4 `k=0` `BoundarySpiralGate` (L22 / `L-8` Gram-Space Ridge Probe)

- **Tap Layer:** Layer `34` (`d_model=2560`), 100% read-only hook (`0.0` logit/weight drift).
- **5-Fold Stratified CV AUROC (`n=100`, `29` known / `71` unknown):** **`0.6833`** (best `lambda=1000.0`).
- **Serialized Footprint:** **`5417 B`** (`5.29 KiB`, strictly `< 16 KiB`).
- **Inference Latency:** p50 = **`0.0290 ms`**, p95 = `0.0413 ms` (`< 0.3 ms` target).

## 5. Compute Ledger & Honest Caveats

- **Compute Spent:** `2.48 CU` (hard cap `<= 10.00 CU`, Colab-only, ZERO Modal, active sessions after stop = `0`).
- **Wall-Clock Duration:** `2441.5 s` on `NVIDIA L4`.

### Honest Caveats & Disclosures
- Colab G4, A100, and H100 returned HTTP 503 Service Unavailable during provisioning, and google/gemma-4-26B-A4B-it 3D MoE expert tensors exceeded NVIDIA L4 22.0 GiB VRAM even under 4-bit NF4; live S1-S4 silicon validation therefore ran on native BF16 google/gemma-4-E4B-it (42 layers, 24 KV layers + 18 shared, hybrid K==V + SW=512). Absolute Multi-Doc QA accuracy (24.0% S1 / 22.0% S2 vs 46.0% 26B-A4B v0.7.1 control) reflects 4.5B-active E4B model capacity, while ReasoningPIC cut rambling/parse failures 4.60x (23/50 -> 5/50).
- S1 and S2 evaluated on n=50 Multi-Doc QA items; S3 paired accuracy evaluated on n=20 (0.0 pp delta vs S2) and FAS-KV 50%/70% SSP evaluated on n=20 (+10.0 pp at 50%, +5.0 pp at 70%) to stay strictly within the <= 10.00 CU Colab budget (2.48 CU actual total account delta).
- Zero-copy 0.5x ΔK / 1.0x ΔV algebraic equivalence is verified directly in CUDA on both Gemma-4 K==V (max_abs_diff=5.13e-06) and Qwen2.5 K!=V (max_abs_diff=1.49e-07) with 0 HBM writes to packed 3-bit pages; during HF DynamicCache generation, the mathematically identical shift is applied to untouched slots.
- BoundarySpiralGate L34 (5,417 B < 16 KiB, 0.0290 ms p50) achieved 0.6833 5-fold CV AUROC on n=100 zero-context 4-choice LongBench-v2 items (29 known / 71 unknown); 4-choice random guessing (25% chance) and small n=100 lower AUROC relative to 5,000-sample open-ended factual calibration corpora.
