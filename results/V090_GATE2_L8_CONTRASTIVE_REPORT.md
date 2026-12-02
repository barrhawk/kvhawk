# KVHawk v0.9.0 Gate 2: Contrastive L-8 Projection, Int8 CPU MaxSim, Rebase Watermark & MLA Default

- **Schema:** `kvhawk.v090_gate2_l8_contrastive_report/v1`
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (`d_model=3584 -> d_proj=256` InfoNCE ColBERT MaxSim)
- **GPU:** `Tesla T4` (`14.6 GB` VRAM, dtype `torch.float16`)
- **Corpus:** `1048` total AST blocks across `72` files (`1016` train / `32` held-out eval over `242` v0.8.4 repo blocks)

## 1. Zero-Token Layer-8 Contrastive Projection (`d=3584 -> 256`)

| Metric | Before (v0.8.4 Untrained Procrustes `d=2816`) | After (v0.9.0 InfoNCE Contrastive `d=256`) |
| :--- | :---: | :---: |
| **Held-Out Recall@8 (`n=32`)** | **`0.4688`** (`46.88%`) | **`1.0000`** (`100.00%`) |
| Held-Out Hit@1 / MRR | `0.1562` / `0.2404` | `0.8438` / `0.9219` |
| Held-Out Int8 CPU Recall@8 (`shortlist_k=64`) | — | `1.0000` (`100.00%`) |
| Train-Split Recall@8 (`n=64`) | — | `1.0000` (`100.00%`) |
| Projector Size (FP16) / Train Time | `0` trained params | `3.53 MiB` / `5.36 s` (`60` epochs) |

## 2. Int8 Quantized CPU MaxSim & GPU MaxSim (`4,096` Centroids / `2,048` Blocks, Unfiltered)

| Metric | Measured Value |
| :--- | :---: |
| Baseline v0.8.4 FP32 `d=2816` CPU MaxSim | `34.3 ms` (local repro `32.461 ms`) |
| **Int8 CPU MaxSim p50 (`4,096` centroids, `d=256`, `64` anchors)** | **`0.2825 ms`** (p95 `0.4019 ms`, **`121.4x`** vs `34.3 ms`) |
| Int8 Centroid Memory (`4,096 x 256`) | `1,064,960 B` (`1.02 MiB`) |
| **GPU FP16 MaxSim p50 (`4,096` centroids, `d=256`, `64` anchors)** | **`0.1340 ms`** (p95 `0.2147 ms`) |

## 3. MVCC Rebase-Depth Watermark (`max_rebase_depth=3`)

| Metric | Measured Value |
| :--- | :---: |
| Watermark Threshold | `max_rebase_depth=3` |
| `needs_shadow_refresh` Triggered at Chained Rebase Depth `3` | `True` |
| Reset to Depth `0` After Shadow Refresh (`is_shadow_refresh=True`) | `True` |

## 4. Default MLA Wire Profile (`MLA_3B_FP16KPE`)

| Metric | Measured Value |
| :--- | :---: |
| Default `k_pe_mode` / Wire Profile | `fp16` / `MLA_3B_FP16KPE` |
| Default Wire Bytes/Layer/Tok (`FCD=0.0002`) | `324 B/layer/tok` (`.kvseg` `322 B/layer/tok`) |
| Opt-In Max-Compression Profile | `MLA_3B_FULL` (`220 B/layer/tok`) |
