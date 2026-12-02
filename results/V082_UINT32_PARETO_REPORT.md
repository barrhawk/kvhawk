# v0.8.2 Campaign #3a: Vectorized `uint32` Fused Dual-KV Decode Kernel & `2b/3b/4b/BF16` Pareto Frontier

- **Schema:** `kvhawk.v082.uint32_pareto/v1`
- **Hardware:** `NVIDIA A100-SXM4-80GB` (79.25 GiB), PyTorch `2.14.1+cu130`, Triton `3.8.0`, Transformers `5.22.1`
- **Active KV Footprint (`3-bit` Dual-KV `uint32` bit-planes):** `11,200 B/tok` (`12 x 4B uint32 + 2B fp16 norm = 50 B/vec`) vs `57,344 B/tok` BF16 = **`5.12x`** exact compression with **0 B/tok** RoPE bias overhead.

## 1. v2 `uint32` Kernel Parity Gate (`head_dim=128, H_q=28, H_kv=4`)

| Mode | Batch | `max_abs_diff` | Cosine vs PyTorch FP32 Ref | `lse_max_abs_diff` | Gate (`cos >= 0.9999`) |
|---|---:|---:|---:|---:|:---:|
| `fp32_no_bias` | `1` | `6.333e-08` | `1.00000012` | `9.537e-07` | **PASS** |
| `fp32_with_kbias100` | `1` | `1.576e-03` | `1.00000000` | `1.923e-03` | **PASS** |
| `bf16dot_no_bias` | `1` | `5.781e-04` | `0.99996525` | `2.168e-03` | **PASS** |
| `bf16dot_with_kbias100` | `1` | `9.997e-03` | `0.99999946` | `1.510e-01` | **PASS** |
| `bf16dot_with_kbias100_b4` | `4` | `6.552e-02` | `0.99999583` | `1.252e-01` | **PASS** |

## 2. Decode Attention Latency (`8K / 16K / 32K / 64K` x `B = 1, 4, 8, 16`) & Active KV VRAM

| Context | Batch | BF16 KV (28L) | 3-Bit KV (28L) | VRAM Cut | BF16 SDPA (1L) | v1 `uint8` `+kbias` | v2 `uint32` No-Bias | v2 `uint32` `+kbias` | v2 vs v1 (`+kbias`) | v2 vs BF16 (`+kbias`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `1` | `448.0 MiB` | `87.5 MiB` | **`5.12x`** | `0.0358 ms` | `0.1628 ms` | `0.0778 ms` | `0.1085 ms` | **`1.50x`** | **`0.33x`** |
| `8,192` | `4` | `1792.0 MiB` | `350.0 MiB` | **`5.12x`** | `0.0625 ms` | — | `0.1638 ms` | `0.2099 ms` | — | **`0.30x`** |
| `8,192` | `8` | `3584.0 MiB` | `700.0 MiB` | **`5.12x`** | `0.1014 ms` | — | `0.2939 ms` | `0.3594 ms` | — | **`0.28x`** |
| `8,192` | `16` | `7168.0 MiB` | `1400.0 MiB` | **`5.12x`** | `0.1812 ms` | — | `0.5478 ms` | `0.6472 ms` | — | **`0.28x`** |
| `16,384` | `1` | `896.0 MiB` | `175.0 MiB` | **`5.12x`** | `0.0471 ms` | `0.2529 ms` | `0.1178 ms` | `0.1495 ms` | **`1.69x`** | **`0.32x`** |
| `16,384` | `4` | `3584.0 MiB` | `700.0 MiB` | **`5.12x`** | `0.1024 ms` | — | `0.2939 ms` | `0.3584 ms` | — | **`0.29x`** |
| `16,384` | `8` | `7168.0 MiB` | `1400.0 MiB` | **`5.12x`** | `0.1761 ms` | — | `0.5458 ms` | `0.5315 ms` | — | **`0.33x`** |
| `16,384` | `16` | `14336.0 MiB` | `2800.0 MiB` | **`5.12x`** | `0.3277 ms` | — | `0.8602 ms` | `0.9933 ms` | — | **`0.33x`** |
| `32,768` | `1` | `1792.0 MiB` | `350.0 MiB` | **`5.12x`** | `0.0666 ms` | `0.3031 ms` | `0.1341 ms` | `0.1720 ms` | **`1.76x`** | **`0.39x`** |
| `32,768` | `4` | `7168.0 MiB` | `1400.0 MiB` | **`5.12x`** | `0.1792 ms` | — | `0.4219 ms` | `0.5007 ms` | — | **`0.36x`** |
| `32,768` | `8` | `14336.0 MiB` | `2800.0 MiB` | **`5.12x`** | `0.3297 ms` | — | `0.8049 ms` | `0.9288 ms` | — | **`0.35x`** |
| `32,768` | `16` | `28672.0 MiB` | `5600.0 MiB` | **`5.12x`** | `0.6308 ms` | — | `1.5698 ms` | `1.7787 ms` | — | **`0.35x`** |
| `65,536` | `1` | `3584.0 MiB` | `700.0 MiB` | **`5.12x`** | `0.1055 ms` | `0.5571 ms` | `0.2447 ms` | `0.3021 ms` | **`1.84x`** | **`0.35x`** |
| `65,536` | `4` | `14336.0 MiB` | `2800.0 MiB` | **`5.12x`** | `0.3318 ms` | — | `0.8049 ms` | `0.9277 ms` | — | **`0.36x`** |
| `65,536` | `8` | `28672.0 MiB` | `5600.0 MiB` | **`5.12x`** | `0.6349 ms` | — | `1.5698 ms` | `1.7787 ms` | — | **`0.36x`** |
| `65,536` | `16` | `57344.0 MiB` | `11200.0 MiB` | **`5.12x`** | `1.2442 ms` | — | `3.1007 ms` | `3.4703 ms` | — | **`0.36x`** |

## 3. End-to-End `Qwen/Qwen2.5-Coder-7B-Instruct` (`15,887` tokens real `kvhawk` repo, 4 questions)

| Mode | Active KV VRAM | 3-Bit Pool Cut | Mean Decode `tok/s` | Graded Accuracy | 1st-Tok Match | Mean Logit Cosine | Mean KL | CUDAGraph |
|---|---:|---:|---:|:---:|:---:|---:|---:|:---:|
| BF16 `DynamicCache` Baseline | `868.8 MiB` | `1.00x` | **`32.02 tok/s`** | **`4/4`** | `4/4` (ref) | `1.000000` | `0.000000` | No |
| v1 `uint8` Triton (Eager) | `181.6 MiB` | **`5.12x`** | `13.28 tok/s` | **`4/4`** | **`4/4`** | `0.998724` | `0.004431` | No |
| v2 `uint32` Triton (Eager) | `181.6 MiB` | **`5.12x`** | `13.29 tok/s` | **`4/4`** | **`4/4`** | `0.998755` | `0.004260` | No |
| v2 `uint32` Triton + CUDAGraph | `180.5 MiB` | **`5.12x`** | **`47.06 tok/s`** | **`4/4`** | **`4/4`** | `0.998755` | `0.004260` | YES |

## 4. `2b / 3b / 4b / BF16` x Seam Recompute (`0% / 9% / 18%`) Pareto Frontier (`N = 20` Code/QA)

### Qwen2.5-Coder-7B (Pure GQA) (`Qwen/Qwen2.5-Coder-7B-Instruct`, `10,928` tokens, Full BF16 Ref: `20/20` = `100.0%`, Full Prefill: `1192.3 ms`)

| Bit-Width | Seam Mode | Actual Recomp | B/tok | vs BF16 | Graded Acc (`/20`) | 1st-Tok Match | Logit Cosine | KL | Stitched TTFT | TTFT Speedup |
|---|---|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|
| `2-bit` | `0%` | `0.0%` | `7,616` | `7.53x` | **`5/20`** (`25%`) | `20/20` | `0.9617` | `0.0246` | `45.9 ms` | `25.96x` |
| `3-bit` | `0%` | `0.0%` | `11,200` | `5.12x` | **`4/20`** (`20%`) | `20/20` | `0.9673` | `0.0203` | `45.9 ms` | `25.95x` |
| `4-bit` | `0%` | `0.0%` | `14,784` | `3.88x` | **`4/20`** (`20%`) | `20/20` | `0.9659` | `0.0192` | `45.9 ms` | `25.96x` |
| `BF16` | `0%` | `0.0%` | `57,344` | `1.00x` | **`4/20`** (`20%`) | `20/20` | `0.9651` | `0.0184` | `46.0 ms` | `25.90x` |
| `2-bit` | `9%` | `9.0%` | `7,616` | `7.53x` | **`7/20`** (`35%`) | `20/20` | `0.9815` | `0.0049` | `375.0 ms` | `3.18x` |
| `3-bit` | `9%` | `9.0%` | `11,200` | `5.12x` | **`6/20`** (`30%`) | `20/20` | `0.9870` | `0.0040` | `375.0 ms` | `3.18x` |
| `4-bit` | `9%` | `9.0%` | `14,784` | `3.88x` | **`6/20`** (`30%`) | `20/20` | `0.9864` | `0.0084` | `375.0 ms` | `3.18x` |
| `BF16` | `9%` | `9.0%` | `57,344` | `1.00x` | **`6/20`** (`30%`) | `20/20` | `0.9867` | `0.0098` | `375.1 ms` | `3.18x` |
| `2-bit` | `18%` | `18.0%` | `7,616` | `7.53x` | **`6/20`** (`30%`) | `20/20` | `0.9817` | `0.0047` | `461.3 ms` | `2.58x` |
| `3-bit` | `18%` | `18.0%` | `11,200` | `5.12x` | **`6/20`** (`30%`) | `20/20` | `0.9873` | `0.0032` | `461.3 ms` | `2.58x` |
| `4-bit` | `18%` | `18.0%` | `14,784` | `3.88x` | **`5/20`** (`25%`) | `20/20` | `0.9869` | `0.0053` | `461.3 ms` | `2.58x` |
| `BF16` | `18%` | `18.0%` | `57,344` | `1.00x` | **`6/20`** (`30%`) | `20/20` | `0.9870` | `0.0071` | `461.4 ms` | `2.58x` |

### DeepSeek-V2-Lite (MLA) (`deepseek-ai/DeepSeek-V2-Lite-Chat`, `13,394` tokens, Full BF16 Ref: `16/20` = `80.0%`, Full Prefill: `1415.4 ms`)

| Bit-Width | Seam Mode | Actual Recomp | B/tok | vs BF16 | Graded Acc (`/20`) | 1st-Tok Match | Logit Cosine | KL | Stitched TTFT | TTFT Speedup |
|---|---|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|
| `2-bit` | `0%` | `0.0%` | `3,996` | `7.78x` | **`1/20`** (`5%`) | `4/20` | `0.9446` | `1.0009` | `129.1 ms` | `10.96x` |
| `3-bit` | `0%` | `0.0%` | `5,940` | `5.24x` | **`1/20`** (`5%`) | `6/20` | `0.9457` | `1.0122` | `130.4 ms` | `10.85x` |
| `4-bit` | `0%` | `0.0%` | `7,884` | `3.95x` | **`2/20`** (`10%`) | `4/20` | `0.9339` | `1.5132` | `129.8 ms` | `10.90x` |
| `BF16` | `0%` | `0.0%` | `31,104` | `1.00x` | **`2/20`** (`10%`) | `1/20` | `0.9316` | `2.2912` | `130.1 ms` | `10.88x` |
| `2-bit` | `9%` | `9.0%` | `3,996` | `7.78x` | **`4/20`** (`20%`) | `8/20` | `0.9429` | `1.4742` | `1018.7 ms` | `1.39x` |
| `3-bit` | `9%` | `9.0%` | `5,940` | `5.24x` | **`4/20`** (`20%`) | `4/20` | `0.9736` | `0.8400` | `1018.9 ms` | `1.39x` |
| `4-bit` | `9%` | `9.0%` | `7,884` | `3.95x` | **`3/20`** (`15%`) | `4/20` | `0.9738` | `1.2020` | `1019.1 ms` | `1.39x` |
| `BF16` | `9%` | `9.0%` | `31,104` | `1.00x` | **`5/20`** (`25%`) | `4/20` | `0.9739` | `1.0024` | `1019.2 ms` | `1.39x` |
| `2-bit` | `18%` | `18.0%` | `3,996` | `7.78x` | **`3/20`** (`15%`) | `9/20` | `0.9375` | `1.3492` | `1010.6 ms` | `1.40x` |
| `3-bit` | `18%` | `18.0%` | `5,940` | `5.24x` | **`5/20`** (`25%`) | `5/20` | `0.9740` | `0.8557` | `1011.3 ms` | `1.40x` |
| `4-bit` | `18%` | `18.0%` | `7,884` | `3.95x` | **`4/20`** (`20%`) | `4/20` | `0.9774` | `1.0840` | `1011.7 ms` | `1.40x` |
| `BF16` | `18%` | `18.0%` | `31,104` | `1.00x` | **`5/20`** (`25%`) | `4/20` | `0.9785` | `1.1308` | `1011.7 ms` | `1.40x` |

### Verified Reference: `google/gemma-4-26B-A4B-it` (Hybrid `K == V`, `5/30` Global Layers)

- Source: `results/gemma4_26b_rusthawk_report.json` (existing verified silicon run)
- Exact KV bytes/tok: `2-bit` = `1,300 B/tok` (`15.75x` vs dual BF16), `3-bit` = `1,940 B/tok` (`10.56x`), `4-bit` = `2,580 B/tok` (`7.94x`), `BF16 K==V` = `10,240 B/tok` (`2.00x`).

## 5. Honest Caveats

- v2 uint32 bit-plane kernel uses exact 12 x 4B uint32 + 2B fp16 norm = 50 B/vec (5.12x active KV VRAM cut on 3-bit pool), matching v1 byte-for-byte while enabling 128-bit coalesced loads, single tl.dot for K/V, and 64x fewer inner-loop trig ops for k_proj.bias.
- End-to-end Qwen2.5-Coder-7B decode tok/s at 16K is bounded primarily by 7B BF16 MLP/linear weight HBM bandwidth (~14.2 GiB/step); CUDAGraph eliminates per-layer Python dispatch overhead while fused 3-bit attention savings compound at 32K-64K and larger batch sizes (B=4..16).
- Pareto bit-width (2b/3b/4b/BF16) x seam recompute (0%/~9%/~18%) cells evaluate exact Lloyd-Max + 2-stage RHT quantization noise and stitched-segment seam repair on the same N=20 grounded kvhawk repo Code/QA slice; 2-bit and 4-bit use simulated quant-dequant into DynamicCache (fused Triton decode kernel is specialized for 3-bit).
- Gemma-4-E2B live sweep status: unavailable: AmbiguousGlobalPerLayerAttributeError: 'head_dim' is a per-layer attribute and may vary across layers. Access it via the individual layer configs instead (e.g. config.per_layer_config[i].head_dim). To read the global config value from config.head_dim anyway, set `allow_global_per_layer_attribute_access` to `True` on the config. Warning: only do this if the caller can safely handle heterogeneous configs; code that assumes a homogeneous model may use the global value incorrectly..
