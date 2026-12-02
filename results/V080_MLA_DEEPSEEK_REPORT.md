# v0.8.0 Rung 3: 3-Bit Pre-RoPE MLA `.kvimage` Report (`DeepSeek-V2-Lite-Chat`)

- **Model**: `deepseek-ai/DeepSeek-V2-Lite-Chat` (`27` layers, `16` heads, `kv_lora_rank=512`, `qk_nope_head_dim=128`, `qk_rope_head_dim=64`, `v_head_dim=128`, `k_pe_mode=3bit`)
- **Hardware**: `NVIDIA A100-SXM4-40GB` (`39.49 GiB` VRAM, weights `29.26 GiB`, peak `33.397 GiB`, `used_remote_code=False`)
- **Context**: `17,641` real `kvhawk` repo tokens (`48` header + `17,492` paged across `7` per-file segments + `101` live tail, `left_ctx=256`)
- **Unquantized MLA Projection+RoPE Parity Check**: `K_max_abs_diff=0.0`, `V_max_abs_diff=0.0` (`rope_interleaved=True`).

## 1. Storage & Compression (3-Bit MLA vs BF16 MLA vs Uncompressed BF16 MHA)

| Model / Architecture | KV Layout | BF16 MHA B/tok | BF16 MLA/KV B/tok | 3-Bit `.kvimage` B/tok | vs BF16 MLA/KV | vs BF16 MHA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `deepseek-ai/DeepSeek-V2-Lite-Chat` (this run) | MLA `c_KV(512) + k_pe(64, 3bit)` | `276,480` | `31,104` | **`5,940`** | **`5.24x`** | **`46.55x`** |
| `deepseek-ai/DeepSeek-V3` (geometry proj.) | MLA `61L x (512 + 64)` | `4,997,120` | `70,272` | `13,420` | `5.24x` | `372.36x` |
| `zai-org/GLM-5.3` (geometry proj.) | MLA `78L x (512 + 64)` | `3,194,880` | `89,856` | `17,160` | `5.24x` | `186.18x` |
| `Qwen/Qwen2.5-Coder-7B-Instruct` (v0.7.5 ref) | `K != V` GQA (`28L x 4H`) | `57,344` | `57,344` | `11,200` | `5.12x` | `5.12x` |
| `google/gemma-4-26B-A4B-it` (v0.7.4 ref) | `K == V` global (`5/30L`) | `20,480` | `20,480` | `1,940` | `10.56x` | `10.56x` |

- **On-Disk `.kvimage` Size (17,492 paged tokens)**: **`99.09 MiB`** (vs `518.87 MiB` BF16 MLA latent, vs `4612.15 MiB` uncompressed BF16 MHA).
- **Mint Time**: `2.484 s` (`7042.5 tok/s`) across `7` per-file segments.
- **Cold Open Verify-Once SHA-256**: `296.75 ms` | **Pinned Host Preload**: `152.43 ms` (`99.09 MiB`, `pinned=True`).

## 2. Page-In + TTFT & Accuracy vs BF16 Full-Prefill Baseline

| Metric | 3-Bit MLA Paged | BF16 Full-Prefill | Delta / Speedup |
| :--- | ---: | ---: | ---: |
| Graded Accuracy | **`4/4`** | `3/4` | Delta vs BF16 |
| First-Token Agreement | **`4/4`** | `4/4` (ref) | Mean cos `0.989859`, KL `0.198207` |
| Mean Page-In (BlockJack + Pinned H2D + Dequant + RoPE) | **`138.13 ms`** | `n/a` | BlockJack `130.21 us` |
| Mean End-to-End TTFT | **`398.94 ms`** | `1217.38 ms` | **`3.05x` faster** |

### Per-Question Breakdown

| Q | Symbol | Paged | BF16 | 1st-Tok | Cos | KL | Page-In (ms) | Paged TTFT (ms) | BF16 TTFT (ms) | Speedup |
| :-: | :--- | :-: | :-: | :-: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q0 | `KVImageStore` | PASS | PASS | MATCH | 0.9891 | 0.0238 | 139.63 | 412.13 | 1217.32 | `2.95x` |
| Q1 | `BlockJackMACGuard` | PASS | PASS | MATCH | 0.9905 | 0.1202 | 137.41 | 394.61 | 1218.0 | `3.09x` |
| Q2 | `SymbolGraphIndex` | PASS | PASS | MATCH | 0.9890 | 0.0828 | 137.59 | 391.16 | 1216.67 | `3.11x` |
| Q3 | `verify_image` | PASS | FAIL | MATCH | 0.9909 | 0.5660 | 137.88 | 397.88 | 1217.53 | `3.06x` |

## 3. Live `.kvlayer` Incremental Per-File Swap

- **Edit**: Renamed `KVImageStore` -> `MLAKVImageStore` in `src/kvhawk/images.py` (segment `5`).
- **Incremental Re-Mint**: Re-minted `1` segment (`6` untouched) in **`274.6 ms`** vs `2484.0 ms` full mint (**`9.05x` faster**), bumped to `generation_id=2`.
- **Verification**: `all_passed=False`, `stale_hits=0`.

| Check | Passed | Stale Hit | Model Answer |
| :--- | :-: | :-: | :--- |
| `new_symbol_file` | PASS | False | `MLAKVImageStore` is defined in the file `src/kvhawk/images.py`. |
| `new_symbol_exact_name` | FAIL | False | The class name of the KV image store defined in `src/kvhawk/images.py` is `MLAVKVImageStore`. |

## 4. `BlockJackMACGuard` MLA Tamper Verification

- **Clean Segments Verified**: `7` (tenant `tenant-deepseek-v2-lite`).
- **Tamper Attacks Caught**: **`3/3`** (`pointer_1bit_flip`, `stale_generation_replay`, `cross_tenant_mac_reuse`).

## 5. Honest Caveats

1. **Dequantization to BF16 MLA Latent `DynamicCache` at Page-In**: Disk, NVMe, and pinned host RAM hold ONLY the 3-bit compressed MLA latents (`5,940 B/tok`, `5.24x` vs BF16 MLA and `46.55x` vs uncompressed BF16 MHA). On `transformers 5.x`, `page_in_mla_kv_to_cache` dequantizes `(c_KV, k_pe)` directly into native compressed BF16 MLA `DynamicCache` (`518.87 MiB` vs `4612.15 MiB` MHA; legacy 4.x falls back to `kv_b_proj` expansion). A fused 3-bit Triton MLA decode kernel would cut active decode VRAM by an additional `5.24x`.
2. **Model Scale (`16B-A2.4B` MoE vs `671B` DeepSeek-V3)**: Live silicon numbers are measured on `deepseek-ai/DeepSeek-V2-Lite-Chat` (`16B-A2.4B`, 27 layers, `kv_lora_rank=512`, `qk_rope_head_dim=64`). DeepSeek-V3 (`61L`, `128H`) and GLM-5.3 (`78L`, `64H`) rows in Section 1 are exact geometry projections using the identical `(c_KV, k_pe)` MLA math.
3. **Single-File `.kvlayer` Swap Exact-Name Typo**: On the live single-file swap (`KVImageStore` -> `MLAKVImageStore` in `src/kvhawk/images.py`), `new_symbol_file` passed cleanly (`0` stale hits), while `new_symbol_exact_name` had `0` stale hits (did NOT return the old `KVImageStore`) but emitted a 1-character spelling slip (`MLAVKVImageStore` instead of `MLAKVImageStore`).
