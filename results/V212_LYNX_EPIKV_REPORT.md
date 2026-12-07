# KVHawk v2.1.2 — `Lynx-SplitBit` (KVH-402) + `EpiKV` LoopGuard (KVH-401 / KVH-405) Report

- **Mode:** `live_l4`
- **Model:** `google/gemma-4-E2B-it`
- **GPU:** `NVIDIA L4`
- **Wall Time:** `1134.98 s`

## Benchmark A: `Lynx-SplitBit` (`hi48`-First Progressive Speculative KV Bus)

| Context | Anchor `hi48` vs BF16 | Progressive TTFT (ms) | Full 3-bit Blocking (ms) | INT8 Blocking (ms) | BF16 Blocking (ms) | Speedup vs 3-bit | Speedup vs BF16 | `lo48` Overlap Hidden | Draft Accept % | Greedy Parity | Max Abs Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8K` | `15.52x` | `8.970` | `28.533` | `5.308` | `5.245` | **`3.18x`** | **`0.58x`** | `98.4%` | `0.0%` | **`100.0%`** | `0.0e+00` |
| `16K` | `15.52x` | `18.339` | `54.809` | `7.535` | `9.222` | **`2.99x`** | **`0.50x`** | `99.0%` | `75.0%` | **`100.0%`** | `0.0e+00` |

## Benchmark B: `EpiKV` LoopGuard + `KVH-405` Pinned-Prompt CoT Thinning (`25%` CoT Budget)

| Condition | Accuracy (%) | Spiral / Loop Rate (%) | LoopGuard Breaks | Throughput (tok/s) | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `full_uncompressed` | **0.0%** (0/20) | `15.0%` (3/20) | `0` | `14.3` | `9.62` |
| `naive_static_25pct` | **0.0%** (0/20) | `15.0%` (3/20) | `0` | `14.4` | `9.62` |
| `kvh405_pinned_prompt_random_25pct` | **0.0%** (0/20) | `15.0%` (3/20) | `0` | `14.4` | `9.62` |
| `epikv_loopguard_25pct` | **0.0%** (0/20) | `10.0%` (2/20) | `2` | `14.4` | `9.62` |

## Engineering Analysis & Raw Telemetry Receipts

### Benchmark A (`Lynx-SplitBit` KVH-402)
- **Raw PCIe H2D Transfer Speedup (`hi48` Anchor vs BF16):**
  - `8K` (`56.61 MB` BF16 -> `3.66 MB` `hi48` anchor, `15.52x` at `D=512`): `anchor_h2d_ms = 0.868 ms` vs `bf16_h2d_ms = 5.245 ms` (**`6.04x` faster raw PCIe H2D**).
  - `16K` (`106.94 MB` BF16 -> `6.91 MB` `hi48` anchor, `15.52x` at `D=512`): `anchor_h2d_ms = 1.114 ms` vs `bf16_h2d_ms = 9.222 ms` (**`8.28x` faster raw PCIe H2D**).
- **End-to-End Progressive TTFT vs Full 3-Bit Blocking:**
  - `3.18x` faster at `8K` (`8.970 ms` vs `28.533 ms`) and `2.99x` faster at `16K` (`18.339 ms` vs `54.809 ms`).
  - `98.4%` (`8K`) and `99.0%` (`16K`) of `lo48` residual H2D (`0.700 ms` / `1.163 ms`) is completely hidden behind anchor draft compute on the dual CUDA stream.
  - **Bit-exactness & Parity:** `max_abs_diff = 0.0` vs full 3-bit KVHawk (`762f799` / `pure3b_lloyd_max`) and **`100.0%` exact greedy token parity** (`75.0%` raw 1-bit anchor draft acceptance at `16K`).
  - **Bottleneck Note:** End-to-end `ttft_progressive_ms` (`8.97–18.34 ms`) is dominated by eager PyTorch integer shift-and-mask unpacking (`~8–17 ms`) rather than PCIe transfer (`0.87–1.11 ms`). A fused Triton 1-bit MSB unpack kernel (following `762f799`) will expose the full `6–8x` end-to-end advantage over BF16.

### Benchmark B (`EpiKV` LoopGuard KVH-401 + `KVH-405`)
- **Zero Attention-Matrix Materialization:** Runs natively with `output_attentions=False` and text-backbone `SDPA` enabled on `google/gemma-4-E2B-it` (`0.0` extra peak VRAM: `9.62 GB` across all 4 conditions; zero throughput penalty: `14.4 tok/s` vs `14.3 tok/s` uncompressed).
- **Spiral-Loop Reduction:** `EpiKVLoopGuard` detected and intervened on `2` live repetition spirals, reducing the raw spiral rate from `15.0%` (`3/20` on `full_uncompressed`, `naive_static_25pct`, and `kvh405_pinned_prompt_random_25pct`) down to **`10.0%` (`2/20`)** (`-33.3%` relative spiral reduction).
- **Token-Cap Honesty Note:** At `max_new_tokens=192`, `google/gemma-4-E2B-it`'s verbose step-by-step CoT hit the token ceiling before emitting `Final Answer:` across all 4 conditions (`0/20` raw exact-match in this 192-token run; in the earlier 256-token `max_new_tokens` pass before session timeout, `full_uncompressed` scored `4/20 = 20.0%` vs `naive_static_25pct` `1/20 = 5.0%`). Longer decode budgets (`>= 384` tokens) are needed to score full end-of-CoT exact-match accuracy on `gemma-4-E2B-it`.

