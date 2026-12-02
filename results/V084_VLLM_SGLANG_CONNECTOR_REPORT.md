# KVHawk v0.8.4 Spec 1 Verification Report: vLLM v1 (`KVConnectorBase_V1` + `SupportsHMA`) & SGLang HiCache

- **Schema:** `kvhawk.v084.vllm_sglang_connector_report/v1`
- **GPU Hardware:** `NVIDIA L4`
- **Total Wall Time:** `110.9 s`

## 1. Exact Hybrid & MLA Wire Accounting

| Architecture | Mode / Geometry | Exact Bytes / Token | Compression |
| :--- | :--- | ---: | ---: |
| Amazon Ergo (`1.1T`, `48` SWA-512 + `16` Global NoPE) | Global 3b (`12.50 KiB/tok`) + SWA-512 BF16 tail (`96.00 MiB`, or `18.75 MiB` 3b) @ `1,048,576` tok | `12.594 GiB` total | **`20.33x`** vs 64L BF16 |
| GLM-5.3 (`MLA_DSA` + 21L FP8 DSA sidecar) | `MLA_3B_FULL` (`220 B/L/tok`) / `MLA_3B_FP16KPE` (`324 B/L/tok`) + `2,688 B/tok` DSA | `13,420 B/tok` | **`5.24x`** vs BF16 MLA |
| DeepSeek-V3 (`61L` MLA) | `MLA_3B_FULL` (`220 B/L/tok`) | `13,420 B/tok` | **`372.4x`** vs BF16 MHA |

## 2. Zero-PyTorch Control Plane, BlockJack MAC Trail & RAVEL-KV

- **Ergo `131,072`-tok 2-Group HMA Allocation:** `2048` global blocks saved, strictly `8` trailing SWA blocks (`512` tok) saved, `2040` expired SWA blocks & `16` draft blocks dropped (`0 B` wasted).
- **BlockJack `1,024`-Entry Single-Bit Flip Suite:** `1024/1024` (`100.0%`) fault capture, `0` false positives, `p50 = 548.55 us`, `p99 = 570.78 us`.
- **RAVEL-KV Risk Gate (`14` features, flat NumPy GBDT):** `p50 = 35.73 us`, `p99 = 48.49 us` (`< 95 us` target); normal -> `3BIT_REDKNOT` (`0.02`), long MLA+lineno -> `MLA_FP16_KPE` (`0.36`), hex-needle -> `BF16_FALLBACK` (`1.0`).
- **SGLang HiCache (`KVHawkHiCacheStorage`):** `8` expired SWA blocks dropped, `8` tail blocks persisted, `batch_exists_v2` synthesized continuity = `16/16`.

## 3. Live Single-GPU Part A: Ergo-Mini-1.8B Hybrid Proxy (`16,384` Tokens)

- **FlashOffloading `B_0..B_3` Staging VRAM:** `32.00 MiB` (`< 64 MiB` target: `True`)
- **64 MiB H2D Startup Bandwidth Calibration:** `11.93 GB/s`
- **Reloaded FCD (`KL(BF16 || 3-bit)`):** `0.0000` (`< 1.5` target: `True`), logit cosine = `0.999995`, top-1 agree = `True`
- **Injected `physical_blocks` Fault (`3001`):** Caught via `get_block_ids_with_load_errors()` = `True` (`[3001]`)

## 4. Live Single-GPU Part B: Real `deepseek-ai/DeepSeek-V2-Lite-Chat` MLA (`4,096` Tokens)

| Mode | Exact Wire Width | FCD `KL(BF16 \|\| cand)` | Logit Cosine | Top-1 Agree |
| :--- | ---: | ---: | ---: | :---: |
| `MLA_3B_FULL` | `220 B/layer/tok` | `0.0012` | `0.983407` | `True` |
| `MLA_3B_FP16KPE` | `324 B/layer/tok` | `0.0002` | `0.997746` | `True` |

- **`MLA_3B_FP16KPE` FCD Improvement vs `MLA_3B_FULL`:** `83.33%` reduction (`fp16_kpe_fcd_improved = True`).
