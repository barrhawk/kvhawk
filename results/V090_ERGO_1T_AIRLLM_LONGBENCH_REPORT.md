# v090 Track 3 (Moonshot): Single-GPU 64-Layer 1.1T `Amazon-FMR/Ergo` AirLLM `LongBench-v2` Proof (BF16 vs KVHawk 3-Bit Centered Global NoPE KV)

**Date (UTC):** `2026-12-02`  
**Artifact JSON:** [v090_ergo_1t_airllm_longbench_report.json](v090_ergo_1t_airllm_longbench_report.json)  
**Evaluator:** [benchmarks/v090/eval_ergo_1t_airllm_longbench.py](../benchmarks/v090/eval_ergo_1t_airllm_longbench.py)  
**Pure-NumPy Streamer Module (`ZERO_TORCH_OK`):** [src/kvhawk/ergo_airllm_streamer.py](../src/kvhawk/ergo_airllm_streamer.py)

---

## 1. Executive Summary

We executed **all 64 transformer layers** of the real **1.1-trillion-parameter (`55B` active)** MoE frontier model **`Amazon-FMR/Ergo`** (`1` dense layer + `63` 256-expert MXFP4 MoE layers; `48` SWA-512 GPT-J RoPE layers + `16` Global NoPE layers; `262,144`-token vocabulary) on a **single 22 GiB NVIDIA L4 GPU** via double-buffered 1-shard AirLLM streaming (`583.07 GiB` streamed once across `65` safetensors shards, immediately deleting each shard after GPU execution).

Both arms were executed through the **exact same 64 loaded layers** on `N = 8` real `zai-org/LongBench-v2` **Code Repository Understanding** tasks (`4,096` tokens/task = `32,768` total tokens):

- **Arm A (Lossless BF16 KV):** Exact BF16 KV on all 64 layers.
- **Arm B (KVHawk 3-Bit Centered Global NoPE KV):** Per-channel centered asymmetric 3-bit KV (`g=128`, `4` exact BF16/FP16 attention sinks, **zero RoPE rotation**) on all **16 Global NoPE layers** (`layer_idx in {3, 7, 11, ..., 63}`), reducing Global KV storage from `65,536 B/tok` to `13,312 B/tok` (**`4.9231x` exact compression**), while keeping the `48` SWA-512 layers in BF16.

| Metric | Arm A (`1.1T BF16 KV`) | Arm B (`1.1T + KVHawk 3-Bit Global NoPE`) | Delta / Ratio |
| :--- | :---: | :---: | :---: |
| **Layers Executed** | `64 / 64` | `64 / 64` | `100%` bit-exact Ergo forward |
| **`LongBench-v2` Code-Repo Accuracy** | **`5 / 8` (`62.5%`)** | **`5 / 8` (`62.5%`)** | **`0.0%` loss** (`2.5x` random `25%`) |
| **A/B/C/D MCQ Decision Agreement** | — | **`8 / 8` (`100.0%`)** | Exact match on all 8 repos |
| **Full 262,144-Vocab Top-1 Token Agreement** | — | **`8 / 8` (`100.0%`)** | Exact match (`'A'/'B'/'C'/'D'`) |
| **Mean 262K-Vocab `KL(BF16 \|\| 3-Bit)`** | `0.000000` | **`0.066163`** | Max `0.259745`, min `0.000610` |
| **Mean Global NoPE Single-Layer Attn Cosine** | `1.000000` | **`0.951325`** | Across all 16 Global NoPE layers |
| **Mean Global NoPE Cumulative Hidden Cosine** | `1.000000` | **`0.975224`** | `0.9991` (L03) → `0.9372` (L63) |
| **Global NoPE KV Bytes / Token (16 Layers)** | `65,536 B/tok` | **`13,312 B/tok`** | **`4.9231x` compression** |
| **NaN / Inf Count** | `0` | `0` | `zero_nan_inf = true` |

---

## 2. Single-GPU AirLLM Streaming Footprint (NVIDIA L4, 22.03 GiB)

| Resource / Timing | Measured Value |
| :--- | :--- |
| **GPU** | `NVIDIA L4` (`22.03 GiB` total VRAM) |
| **Peak GPU VRAM Allocated** | **`19.71 GiB`** (`< 20 GiB` target met) |
| **Peak Local Shard Disk** | **`13.04 GiB`** (`< 25 GiB` target met; `os.remove` after every shard) |
| **Total Shards Streamed** | `65 / 65` (`583.07 GiB` single-pass download) |
| **Mean Download Throughput** | `208.9 MiB/s` (`HF_XET_HIGH_PERFORMANCE=1`) |
| **Mean MXFP4 Dequant Time / MoE Layer** | `2,537.05 ms` (compute `~19.2 s/layer`, 100% hidden behind `~30–35 s` shard prefetch) |
| **End-to-End 64-Layer Wall Time** | **`48.21 min`** (`2,892.72 s`) |

---

## 3. Per-Task `LongBench-v2` Code Repository Results (`N = 8`, `4,096` tok/task)

Every task uses `Amazon-FMR/Ergo`'s official `chat_template.jinja` (`enable_thinking=False`, `<ctrl1><ctrl2>` empty reasoning block) ending with `"The correct answer is ("`. On all `8/8` tasks, the unconstrained argmax across the entire `262,144`-token vocabulary was one of `{'A', 'B', 'C', 'D'}`.

| Task ID | Domain | Gold | Arm A (BF16) | Arm B (KVHawk 3-Bit) | MCQ Agree | 262K Top-1 Agree | `KL(BF16 \|\| 3-Bit)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `66f3ad93821e116aacb2e29f` | Code repo QA | `C` | `A` | `A` | ✅ | ✅ (`'A'`) | `0.033697` |
| `6708a096bb02136c067d1789` | Code repo QA | `D` | `B` | `B` | ✅ | ✅ (`'B'`) | `0.013155` |
| `66fcfb5fbb02136c067c93ae` | Code repo QA | `D` | **`D`** ✅ | **`D`** ✅ | ✅ | ✅ (`'D'`) | `0.000985` |
| `66f530ce821e116aacb32f09` | Code repo QA | `C` | **`C`** ✅ | **`C`** ✅ | ✅ | ✅ (`'C'`) | `0.259745` |
| `66ecf139821e116aacb1e0e1` | Code repo QA | `C` | `A` | `A` | ✅ | ✅ (`'A'`) | `0.118695` |
| `66ed3e90821e116aacb1f82f` | Code repo QA | `C` | **`C`** ✅ | **`C`** ✅ | ✅ | ✅ (`'C'`) | `0.000610` |
| `66fcf36fbb02136c067c919e` | Code repo QA | `D` | **`D`** ✅ | **`D`** ✅ | ✅ | ✅ (`'D'`) | `0.100079` |
| `66fa7c81bb02136c067c6e09` | Code repo QA | `B` | **`B`** ✅ | **`B`** ✅ | ✅ | ✅ (`'B'`) | `0.002338` |
| **Total / Mean** | **8 Code Repo Tasks** | — | **`5/8 (62.5%)`** | **`5/8 (62.5%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | **`0.066163`** |

---

## 4. Bonus Measurement: 62-Layer Router Lookahead Recall & Active-Expert DMA Bandwidth

Logged with zero extra downloads inside the 64-layer streaming loop across all `62` MoE layers (`L02..L63`), comparing `Router_l(pre_ffn_norm(h_{l-1}))` (1-layer-ahead lookahead prediction) against true `Router_l(pre_ffn_norm(h_l))`:

| Metric | Measured Value (62 MoE Layers, `L02..L63`) |
| :--- | :--- |
| **Mean 1-Layer-Ahead Top-8 Exact Recall** | **`63.82%`** (range `41.80%` at `L02` → `76.15%` at `L50`) |
| **Mean 1-Layer-Ahead Top-16 Prefetch Recall** | **`81.31%`** (range `52.47%` at `L02` → **`94.87%`** at `L50`) |
| **Single Routed Expert MXFP4 Footprint** | `35,684,352 B` (**`34.031 MiB`**) |
| **Unique Experts Fired (`B=1` decode)** | **`8.0`** → **`272.25 MiB/layer`** (**`34.0x` DMA cut** vs `9.04 GiB` shard; `17.985 GB` / 63 MoE layers) |
| **Projected Single-GPU `B=1` PCIe `tok/s`** | **`1.39 tok/s`** (PCIe Gen4 `25 GB/s`) · **`2.78 tok/s`** (PCIe Gen5 `50 GB/s`) |
| **Unique Experts Fired (`B=8` speculative batch)** | **`39.941`** (out of 64 max = `1.60x` cross-token expert sharing) → **`1,359.25 MiB/layer`** (**`6.81x` DMA cut**; `89.792 GB` / 63 layers) |
| **Projected Single-GPU `B=8` PCIe `tok/s`** | **`2.23 tok/s`** (PCIe Gen4 `25 GB/s`) · **`4.46 tok/s`** (PCIe Gen5 `50 GB/s`) |

---

## 5. Honest Caveats & Methodology Notes

1. **Sample Size & Context Budget:** To complete all 64 layers (583 GiB) within a single Colab L4 session window without preemption (an earlier `N=16` run reached `L38/63` before a transient Colab backend 503 dropped the VM), the full 64-layer run evaluated `N = 8` real `LongBench-v2` Code Repository Understanding tasks truncated to `4,096` tokens (`70%` head + `30%` tail preservation).
2. **Single-Pass MCQ vs Full CoT Reasoning:** `Amazon-FMR/Ergo` is trained to reason inside `<ctrl1>...<ctrl2>`; here we bypassed multi-step CoT via `<ctrl1><ctrl2>` to evaluate single-pass prefill MCQ logits (`A/B/C/D`), which is ideal for isolating exact KV quantization divergence across all 64 layers (`KL`, `top-1`, `MCQ agreement`), though full CoT generation accuracy would differ.
3. **Fake-Quantized 3-Bit Reference in SDPA:** Arm B applies exact KVHawk 3-bit centered asymmetric quantization (`g=128`, `4` exact BF16 sinks, zero RoPE) via quantize→dequantize before PyTorch SDPA (`enable_gqa=True`). The `4.9231x` Global KV compression ratio is the exact bit-packed memory footprint; fused Triton 3-bit decode kernel speedups are benchmarked separately in `v080/v082`.
4. **Projected PCIe `tok/s`:** Active-expert DMA `tok/s` (`2.78`–`4.46 tok/s` on PCIe Gen5) is a bandwidth-bound upper-bound projection assuming resident attention/shared weights + asynchronous prefetching of active MXFP4 experts from host DRAM/SSD, excluding host DRAM contention and PCIe transfer overhead.
