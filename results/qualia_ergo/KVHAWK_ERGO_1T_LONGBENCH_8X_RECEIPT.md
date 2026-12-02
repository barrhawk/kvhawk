---
qualia: writeup
---



# Full 64-Layer 1.1T Amazon-FMR/Ergo vs KVHawk LongBench-v2 Shootout (`8x RTX PRO 6000`)

## Executive Summary and Question

Does per-channel mean-centered 3-bit KV-cache quantization on the 16 global non-positional attention layers (`Global NoPE`, layers `{3, 7, ..., 63}`) of `Amazon-FMR/Ergo` [[claim:C-6fc2ae960e60]] preserve long-context reasoning accuracy across the full 64-layer cascade, or does quantization error compound across all 16 global hops?

To answer that question directly on real weights without truncation or layer subsampling, we loaded all 65 `Amazon-FMR/Ergo` shards (**583.07 GiB** [[claim:C-40a6c1a87321]], `1,275` tensors: `layers.0` dense 512-token sliding-window attention \[`SWA-512`\], `47` MoE `SWA-512` layers, and `16` MoE `Global NoPE` layers, `256` routed `MXFP4` experts top-8, `55B` active parameters) across `8x NVIDIA RTX PRO 6000 Blackwell Server Edition` GPUs (`SM120`, `73.357 GiB/GPU` resident weights [[claim:C-9bbae891fc0e]], `21.614 GiB/GPU` physical KV headroom, `TP8 + EP8` with native Triton `3.6.0` `tl.dot_scaled("bf16", "e2m1")` and `--moe-a2a-backend none` PCIe All-Reduce) and evaluated `N = 50` stratified `zai-org/LongBench-v2` multiple-choice tasks (`32,403` to `62,898` exact `Ergo` tokens, median `48,956`) [[claim:C-89deda9365ec]].

Across the `N = 50` benchmark, **Arm B** (`Amazon-FMR/Ergo` + KVHawk centered 3-bit Lloyd-Max Global NoPE `g = 128`, 4 exact `BF16` sink tokens, zero rotary position encoding on all 16 Global layers; `BF16` on the 48 `SWA-512` layers) achieved **66.0%** (`33 / 50`) accuracy compared with **62.0%** (`31 / 50`) for **Arm A** (lossless 64-layer `BF16` KV), an exact two-sided McNemar $p = 0.6875$ (`2` tasks `Arm A` right / `Arm B` wrong vs `4` tasks `Arm A` wrong / `Arm B` right) [[claim:C-53e7ed690315]] [[claim:C-5e04e5967b3f]] [[claim:C-89deda9365ec]]. At the same time, KVHawk cut peak single-request per-GPU KV memory **4.53x** (`0.1085` vs `0.4916 GiB/GPU`) [[claim:C-d5777e1e3b61]], accelerated `.kvimage`-hydrated median time-to-first-token (TTFT) **26.95x** (`2,293.88 ms` vs `61,814.93 ms` full 64-layer prefill) [[claim:C-41d12c1fe69f]], matched steady-state decode speed (`3.70` vs `3.69 tok/s`) [[claim:C-53e7ed690315]], and held all `N = 32`** concurrent **`128K`**-context Copy-on-Write (CoW) branches** live in **0.9037 GiB/GPU** alongside the 1.1T weights while Stock `SWA+Global BF16` hit `CUDA OutOfMemoryError` at branch `#21` (`20` branches max) [[claim:C-682cc0e117b4]] [[claim:C-819bc75a107c]] [[claim:C-89deda9365ec]].

[[figure: C-e645d0733195]]

Figure: Full 64-layer 1.1T `Amazon-FMR/Ergo` evaluation across `N = 50` `zai-org/LongBench-v2` tasks (`32K–63K` tokens) and live `N = 32` `128K` CoW branch scaling on `8x NVIDIA RTX PRO 6000 Blackwell` (`SM120`, `TP8 + EP8`). Panel A compares multiple-choice accuracy (`62.0%` Stock `BF16` vs `66.0%` KVHawk 3-bit Global NoPE, two-sided McNemar $p = 0.6875$), 4-choice decision agreement (`84.0%`, `42 / 50`), and full 262,144-vocabulary greedy first-token agreement (`74.0%`, `37 / 50`). Panel B plots per-task TTFT across prompt lengths on a logarithmic axis for full 64-layer `BF16` prefill versus `.kvimage` hydration + query evaluation. Panel C compares per-GPU KV memory on the longest `LongBench-v2` task (`62,898` tokens) and across `N = 32` parallel `131,072`-token (`128K`) branches (`5%` per-branch delta) against the measured `21.61 GiB/GPU` physical KV ceiling after loading the `73.36 GiB/GPU` 1.1T weights.

---

## Head-to-Head LongBench-v2 Results (`N = 50`, `32K–64K` Tokens)

Every task in `experiments/ergo_self_host/longbench50_cache.jsonl` was formatted using `Amazon-FMR/Ergo`'s native non-thinking chat template (`System<ctrl0>...<ctrl100>\nUser<ctrl0>...<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>`) without truncating a single context token (`32,403` min, `48,956` median, `48,592.0` mean, `62,898` max tokens; `38` hard and `12` easy tasks). On each task, the 64-layer `TP8 + EP8` engine prefilled the document/repository context once, evaluated **Arm A** against the exact `BF16` KV cache, quantized all 16 Global NoPE layers (`{3, 7, ..., 63}`) into KVHawk centered 3-bit Lloyd-Max (`group_size = 128`, 4 exact `BF16` sink tokens, zero rotary encoding), freed the uncompressed Global `BF16` tensors, hydrated **Arm B** from the packed 3-bit `.kvimage`, and evaluated the identical question suffix [[claim:C-89deda9365ec]].

| Evaluation Arm (`64` Layers, `1.1T` Params)                    | `LongBench-v2` Accuracy | Correct (`N = 50`) | MCQ Agreement vs `BF16` | Mean `262K`-Vocab KL (nats) | TTFT `p50` / `p95` (ms)     | Decode (`tok/s`) | Mean / Peak KV HBM (`GiB/GPU`) |
| -------------------------------------------------------------- | ----------------------- | ------------------ | ----------------------- | --------------------------- | --------------------------- | ---------------- | ------------------------------ |
| **Arm A: Stock **`Ergo`** 64L **`BF16`** KV**                  | **62.00%**              | `31 / 50`          | `100.0%` (`50 / 50`)    | `0.000000`                  | `61,814.93` / `78,065.09`   | `3.69`           | `0.3824` / `0.4916`            |
| **Arm B: **`Ergo`** + KVHawk 3-Bit Global NoPE (**`g=128`**)** | **66.00%**              | `33 / 50`          | **84.0%** (`42 / 50`)   | `0.438486` (`p50 = 0.2327`) | **2,293.88** / **2,824.49** | **3.70**         | **0.0867** / **0.1085**        |

Table: Apples-to-apples 64-layer 1.1T `Amazon-FMR/Ergo` shootout on `N = 50` `zai-org/LongBench-v2` (`32K–64K` token) tasks across `8x RTX PRO 6000` (`TP8 + EP8`). [live] [[claim:C-53e7ed690315]]

### Domain Breakdown and Online-Cascading Verification

1. **Code Repository Understanding (**`n = 4`**, all **`hard`**, **`37.8K–43.6K`** tokens)**: Both **Arm A** and **Arm B** scored **100.0%** (`4 / 4`) with `4 / 4` (`100%`) MCQ choice agreement [[claim:C-89deda9365ec]].
2. **Single-Document QA (**`n = 17`**, Legal, Literary, Governmental, Academic, Financial)**: **Arm A** scored `76.47%` (`13 / 17`) vs **Arm B** `82.35%` (`14 / 17`), with `15 / 17` (`88.2%`) choice agreement and `0.3341 nats` mean 262K-vocabulary KL divergence [[claim:C-89deda9365ec]].
3. **Multi-Document QA (**`n = 29`**, Academic, Legal, Governmental, Multi-news)**: **Arm A** scored `48.28%` (`14 / 29`) vs **Arm B** `51.72%` (`15 / 29`), with `23 / 29` (`79.3%`) choice agreement and `0.4974 nats` mean 262K-vocabulary KL [[claim:C-89deda9365ec]].
4. **Online-Cascading 3-Bit Prefill Sub-Audit (**`n = 5`** tasks)**: When quantizing each `8,192`-token chunk live *during* prefill so downstream Global layers attend to already-3-bit-quantized keys/values from earlier layers, `5 / 5` (`100%`) tasks matched hydrated `Arm B`'s exact MCQ decision (`mean KL = 0.3488 nats` vs lossless `BF16`).
5. **Hydration Latency**: Quantizing all 16 Global NoPE layers took `24.7–42.5 ms` per task, and hydrating all 16 Global layers from 3-bit back into GPU tensors took **4.5 to 6.3 ms**, turning `61.81 s` (`p50`) / `78.07 s` (`p95`) full-context prefills into **2.29 s** (`p50`, **26.95x** speedup [[claim:C-41d12c1fe69f]]) and **2.82 s** (`p95`, **27.64x** speedup) query-only evaluations [[claim:C-53e7ed690315]].

---

## Live 8-GPU `N = 32` Parallel `128K`-Context CoW Branch Proof

With all `73.357 GiB/GPU` of 64-layer 1.1T `Amazon-FMR/Ergo` weights resident in VRAM (`21.614 GiB/GPU` free physical KV ceiling) [[claim:C-9bbae891fc0e]], we allocated `N = 32` concurrent `131,072`-token (`128K`) agent branches (`5%` = `6,554` diverged tokens per branch) directly on all 8 GPUs:

- **Stock **`SWA+Global BF16`** KV (**`1.0117 GiB/GPU`** per branch)**: Hit `torch.cuda.OutOfMemoryError` on **branch **`#21` (`20` branches maximum achieved; `32` branches would require `32.3743 GiB/GPU`, exceeding the `21.614 GiB/GPU` physical headroom by `10.76 GiB/GPU`) [[claim:C-682cc0e117b4]] [[claim:C-89deda9365ec]].
- **KVHawk CoW 3-Bit Global NoPE (**`g = 128`**, shared **`128K`** 3-bit base + **`32`** **`6,554`**-token 3-bit **`.kvlayer`** deltas + **`32`** **`48`**-layer **`SWA-512`** **`BF16`** tails)**: Allocated all `32 / 32`** concurrent **`128K`** branches simultaneously** in **0.9037 GiB/GPU** (`74.2604 GiB/GPU` total VRAM including the 1.1T model weights, a **35.82x** KV memory reduction vs Stock `SWA+Global BF16`), minting all 32 branch `.kvlayer` deltas in `436.32 ms` [[claim:C-819bc75a107c]] [[claim:C-89deda9365ec]].
