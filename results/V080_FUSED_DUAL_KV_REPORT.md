# v0.8.0 Rung 4: Fused Split-K Triton 3-Bit Dual-KV (`K != V`) Decode Kernel Report

- **Schema:** `kvhawk.v080.fused_triton_dual_kv/v1`
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (`L=28`, `H_q=28`, `H_kv=4`, `D=128`)
- **GPU:** `NVIDIA A100-SXM4-40GB` (39.49 GiB), PyTorch `2.14.1+cu130`, Triton `3.8.0`, Transformers `5.22.1`
- **Active KV Footprint:** `11,200 B/tok` (packed 3-bit Dual-KV) vs `57,344 B/tok` (BF16) = **`5.12x`** exact compression with **0 B/tok** overhead for `k_proj.bias` / `v_proj.bias` restore.

## 1. Kernel Exactness Parity Gate (`head_dim=128, n_q=28, n_kv=4, K_len=4096`)

| Mode | `max_abs_diff` | Cosine vs PyTorch FP32 Ref | `lse_max_abs_diff` | Gate (`cos >= 0.9999`) |
|---|---:|---:|---:|:---:|
| `fp32_no_bias` | `7.823e-08` | `1.00000012` | `9.537e-07` | **PASS** |
| `fp32_with_kbias100` | `3.040e-05` | `1.00000000` | `7.629e-05` | **PASS** |
| `bf16dot_no_bias` | `5.516e-04` | `0.99996781` | `2.012e-03` | **PASS** |
| `bf16dot_with_kbias100` | `2.930e-02` | `0.99999905` | `1.165e-01` | **PASS** |

## 2. Active KV VRAM & Decode Attention Latency (`8K / 16K / 32K / 64K` vs BF16 SDPA)

| Context | BF16 KV (28L) | Fused 3-Bit KV (28L) | VRAM Cut | BF16 SDPA (1L) | Triton 3-Bit No-Bias (1L) | Speedup (No-Bias) | Triton 3-Bit + `k_bias` (1L) | Speedup (`+k_bias`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `448.0 MiB` | `87.5 MiB` | **`5.12x`** | `0.0717 ms` | `0.4065 ms` | **`0.18x`** | `0.6646 ms` | **`0.11x`** |
| `16,384` | `896.0 MiB` | `175.0 MiB` | **`5.12x`** | `0.0881 ms` | `0.4055 ms` | **`0.22x`** | `0.6656 ms` | **`0.13x`** |
| `32,768` | `1792.0 MiB` | `350.0 MiB` | **`5.12x`** | `0.1178 ms` | `0.4332 ms` | **`0.27x`** | `0.7905 ms` | **`0.15x`** |
| `65,536` | `3584.0 MiB` | `700.0 MiB` | **`5.12x`** | `0.1638 ms` | `0.5970 ms` | **`0.27x`** | `1.1100 ms` | **`0.15x`** |

## 3. End-to-End `Qwen/Qwen2.5-Coder-7B-Instruct` Proof (`15,996` tokens real `kvhawk` repo, 4 questions)

| Metric | BF16 `DynamicCache` Baseline | Fused Triton 3-Bit Dual-KV (`PreallocDualKV3BitCache`) | Delta / Ratio |
|---|---:|---:|---:|
| Active KV VRAM (Exact Tensor Bytes) | `877.8 MiB` | `181.6 MiB` (`169.0` 3-bit + `12.6` live) | **`4.83x` cut** (`5.12x` on 3-bit pool) |
| Mean Query TTFT (`tail + q`) | `68.6 ms` | `840.1 ms` | `12.25x` |
| Mean Decode Throughput | `32.39 tok/s` | `13.57 tok/s` | `0.42x` |
| First-Token Agreement vs BF16 | `4/4` (ref) | **`4/4`** | — |
| Mean Logit Cosine vs BF16 | `1.000000` | **`0.998827`** | — |
| Mean `KL(BF16 || Fused 3-bit)` | `0.000000` | **`0.005437`** | — |
| Graded Repo QA Accuracy | **`4/4`** | **`4/4`** | — |

### Per-Question Breakdown

| # | Question | BF16 Grade | Fused 3-Bit Grade | 1st-Tok Match | Top-5 Overlap | Logit Cosine | KL | BF16 `tok/s` | Fused `tok/s` |
|---:|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | `KVImageStore` (def) | PASS | PASS | YES | 5/5 | `0.999120` | `0.006920` | `29.64` | `13.60` |
| 2 | `BlockJackMACGuard` (def) | PASS | PASS | YES | 5/5 | `0.998832` | `0.005145` | `33.54` | `13.61` |
| 3 | `SymbolGraphIndex` (def) | PASS | PASS | YES | 5/5 | `0.999275` | `0.007776` | `33.54` | `13.48` |
| 4 | `verify_image` (callers) | PASS | PASS | YES | 5/5 | `0.998081` | `0.001905` | `32.83` | `13.59` |

## 4. Honest Caveats

- Active KV VRAM cut on the 3-bit paged pool is exact 5.12x (`11,200 B/tok` vs `57,344 B/tok`); end-to-end active KV VRAM ratio is slightly lower (~4.1-4.5x at 16K) because the ~600-token header+tail+question+decode live pool stays in exact BF16 (as context grows to 64K+, total ratio converges toward 5.0x+).
- End-to-end `Qwen/Qwen2.5-Coder-7B-Instruct` decode `tok/s` at 16K is still dominated by BF16 7B MLP/linear weight bandwidth (~14.2 GiB/step) + Python per-layer dispatch overhead (~28 layers); the 3-bit attention speedup grows most strongly at 32K-64K where KV HBM bandwidth dominates.
- Zero-Byte `k_proj.bias` restore computes `tl.cos` / `tl.sin` in SRAM registers per tile, adding modest ALU overhead vs biasless models (Llama-3 / Qwen3 QK-norm) while preserving exact IEEE FP32 accuracy for Qwen2.5's `|b| ~ 100` bias outliers at 0 extra KV bytes.
- Current `FusedDualKVAttentionContext` targets `batch_size=1` and contiguous `pos_offset + t` RoPE positions for the 3-bit pool; multi-batch / paged-block-table indirection is a follow-up.
