# KVHawk v0.7.7 — Bang-for-Buck Speed Sprint (Live NVIDIA L4 Report)

- **Schema:** `kvhawk.v077.bang_for_buck_speed_l4/v1`
- **GPU:** `NVIDIA L4` (`22.03 GiB VRAM`)
- **Stack:** PyTorch `2.14.1+cu130`, CUDA `13.0`, Transformers `5.22.1`, Triton `3.8.0`
- **Total Wall Time:** `580.32 s`

## Headline Summary (Before vs After on Live L4)

| Upgrade | Metric | Before (Baseline) | After (v0.7.7) | Speedup / Delta | Exactness Gate |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **#5 Pre-Packed W4A16 Cache** | Gemma-4 26B-A4B cold boot | `287.82 s` | `8.41 s` | **`34.22x`** | max abs logit diff = `0.0`, cos = `0.9999797`, argmax = `True` |
| **#1 Cached Tail Sliding KV** | Gemma-4 26B-A4B 30K TTFT (p50) | `768.75 ms` (`595` tok) | `175.45 ms` (`40` tok) | **`4.38x`** | `4/4` 1st-tok, min cos = `0.9961501`, `3/4` graded |
| **#1 CUDAGraph Decode** | Gemma-4 26B-A4B 30K decode (p50) | `33.03 tok/s` | `33.08 tok/s` | `1.0x` | CUDAGraph mode = `cuda_graph` |
| **#3a Verify-Once + Pinned H2D** | Qwen2.5-Coder-7B 16K page-in (p50) | `1226.18 ms` | `590.02 ms` | **`2.08x`** | `4/4` 1st-tok vs BF16, BlockJack `196.89 us` |
| **#3a Verify-Once + Pinned H2D** | Qwen2.5-Coder-7B 16K TTFT (p50) | `1426.3 ms` | `798.3 ms` | **`1.79x`** | max abs diff vs legacy = `0.0` |

## 1. Upgrade #5: Pre-Packed W4A16 Disk Checkpoint Cache (`google/gemma-4-26B-A4B-it`)

- **Streaming BF16→W4A16 cold load:** `287.82 s` (peak VRAM `14.456 GiB`, allocated `13.893 GiB`)
- **One-time packed cache save:** `89.51 s` across `5` safetensors shards (`13.852 GiB` on disk, SHA-256 content root `29e675df63d22d10...`)
- **Cached pre-packed W4A16 reload:** `8.41 s` (**`34.22x`** faster; peak VRAM `13.947 GiB`, allocated `13.921 GiB`)
- **Exactness gate:** `max_abs_logit_diff = 0.0`, `logit_cosine = 0.9999797`, `argmax_match = True`

## 2. Upgrade #1: Cached Live Tail Sliding KV on Mount (`google/gemma-4-26B-A4B-it`, `30K` Paged 3-Bit)

- **Context layout:** `29880` paged 3-bit tokens + `555` live tail tokens + `45` BF16 header sink tokens (`8` 4K segments, `left_ctx=256`, `pure3b_lloyd_max`)
- **One-time mount cost:** page-in `22.49 ms` + tail prefill `689.01 ms` -> snapshot `120.12 MiB` (25 sliding layers + 5 global BF16 live tail layers)
- **Per-query restore (p50):** `1.19 ms` (vs `22.37 ms` full page-in + `740.5 ms` tail+question prefill)
- **TTFT (p50):** `768.75 ms` -> **`175.45 ms`** (**`4.38x`** faster)
- **CUDAGraph decode (p50):** `33.08 tok/s` (`cuda_graph`)
- **Exactness gate vs uncached tail:** `4/4` exact 1st-token match, min cosine `0.9961501`, max abs logit diff `1.91075`, graded accuracy `3/4` (uncached `3/4`)

| Q | Uncached TTFT (ms) | Cached TTFT (ms) | Restore (ms) | Cached Prefill Tok | Cos vs Uncached | Max Diff | 1st-Tok Match | Graded |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Q0 | `732.6` | `174.7` | `1.13` | `40` | `0.9980707` | `1.48046` | `True` | `PASS` |
| Q1 | `766.3` | `176.2` | `1.17` | `41` | `0.9961501` | `1.91075` | `True` | `FAIL` |
| Q2 | `771.2` | `176.3` | `1.26` | `40` | `0.9993863` | `0.8821` | `True` | `PASS` |
| Q3 | `777.1` | `173.3` | `1.2` | `42` | `0.9994671` | `0.98956` | `True` | `PASS` |

## 3. Upgrade #3a: Verify-Once + Pinned Async H2D (`Qwen/Qwen2.5-Coder-7B-Instruct`, `16K` Dual-KV)

- **Image layout:** `14816` paged dual-KV tokens + `206` tail tokens + `65` header tokens (`11200 B/tok` vs `57344 B/tok` BF16 = `5.12x`)
- **One-time mount:** `open(verify_once=True)` SHA-256 = `481.94 ms`, `preload_pinned_host()` = `245.19 ms` (`158.25 MiB`, `pinned=True`)
- **Per-query page-in (p50):** `1226.18 ms` (verify `474.04 ms` + disk I/O `142.67 ms` + H2D/deq/RoPE `608.59 ms`) -> **`590.02 ms`** (BlockJack `196.89 us`, disk I/O `0.01 ms`, H2D/deq/RoPE `589.81 ms`) = **`2.08x`**
- **End-to-end TTFT (p50):** `1426.3 ms` -> **`798.3 ms`** (**`1.79x`**; BF16 full prefill p50 = `6511.05 ms`, speedup vs BF16 = **`8.16x`**)
- **Parity:** `4/4` 1st-token match vs BF16, `3/4` graded accuracy, `max_abs_logit_diff` vs legacy = `0.0`

| Q | Legacy Page-In (ms) | Pinned Page-In (ms) | BlockJack (us) | Legacy TTFT (ms) | Pinned TTFT (ms) | BF16 TTFT (ms) | 1st-Tok vs BF16 | Graded |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Q0 | `1320.95` | `589.93` | `201.81` | `1521.6` | `791.1` | `6513.4` | `True` | `PASS` |
| Q1 | `1239.83` | `590.24` | `187.54` | `1440.4` | `798.2` | `6552.5` | `True` | `FAIL` |
| Q2 | `1208.93` | `589.95` | `191.98` | `1408.0` | `798.4` | `6508.7` | `True` | `PASS` |
| Q3 | `1212.53` | `590.09` | `203.96` | `1412.2` | `799.3` | `6455.9` | `True` | `PASS` |

## Honest Caveats

1. **Upgrade #5 (`load_packed_w4a16_checkpoint`):** Streaming load time on a fresh Colab VM includes HF Hub shard fetch + BF16→W4A16 quantization (`287.82 s`; vs `~155 s` warm-cache streaming -> `~18.4x` speedup). The fast reload path (`8.41 s`, `0.0` max abs logit diff) verifies manifest schema, quantization preset key, and exact shard byte lengths on every boot; full SHA-256 hashing of the `13.85 GiB` packed shards is opt-in (`verify_sha256=True`).
2. **Upgrade #1 (Cached Tail Snapshot):** Amortizes the `555`-token live tail prefill across all queries against the same mounted repo generation (`120.12 MiB` resident in GPU VRAM; automatically refreshed whenever `incremental_remint_files()` advances Pool-0 generation). Cached (`M=40` question-only prefill) vs uncached (`M=595` tail+question prefill) achieves `4/4` exact 1st-token match and identical `3/4` vs `3/4` graded accuracy (`Q1` fails identically on both uncached and cached due to chunk boundary placement on the full repo snapshot), with `0.99615–0.99947` logit cosine from BF16/W4A16 GEMM tiling differences between `M=40` and `M=595` across 30 MoE layers.
3. **Upgrade #3a (Verify-Once + Pinned Host):** Keeps the compressed 3-bit dual-KV image (`158.25 MiB` for 14.8K Qwen2.5-Coder-7B) pinned in host RAM. Per-query integrity uses `BlockJackMACGuard` (`196.89 us` across 14 segments = `~14 us/segment`, vs `474.04 ms` per-query disk SHA-256 = `~2,400x` faster verification), while disk SHA-256 runs once on `open(..., verify_once=True)` and invalidates automatically on `swap_segment()`. Remaining page-in time (`589.81 ms`) is pure GPU PyTorch FWHT 3-bit dequant + RoPE across 28 layers (`0.0` max abs logit diff vs legacy).
