# v0.7.5 Non-Gemma Dual-Buffer (`K != V`) 3-Bit Pre-RoPE `.kvimage` Report

- **Model**: `Qwen/Qwen2.5-Coder-7B-Instruct` (`28` layers, `4` KV heads, `head_dim=128`, `rope_theta=1,000,000`)
- **Hardware**: `NVIDIA A100-SXM4-40GB` (`39.49 GiB` VRAM, weights `14.186 GiB`, peak `19.817 GiB`)
- **Context**: `16,273` real `kvhawk` repo tokens (`65` header + `15,866` paged across `7` per-file segments + `342` live tail, `left_ctx=256`)

## 1. Storage & Compression (`K != V` Dual-Buffer vs Gemma-4 `K == V`)

| Architecture / Model | KV Buffer Layout | BF16 B/tok | 3-Bit B/tok | Compression | On-Disk Size (Paged) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-Coder-7B-Instruct` (this run) | `K != V` Dual-Buffer (all `28` layers) | `57,344` | `11,200` | **`5.12x`** | `169.47 MiB` (vs `867.67 MiB` BF16) |
| `google/gemma-4-26B-A4B-it` (v0.7.4 ref) | `K == V single-buffer global layers (5/30 global)` | `20,480` | `1,940` | **`10.56x`** | Reference baseline |

- **Mint Time**: `3.831 s` (`4141.7 tok/s`) across `7` per-file segments.
- **Cold Open + SHA-256 Verify**: `510.71 ms`.

## 2. Cold Page-In + TTFT & Accuracy vs BF16 Full-Prefill Baseline

| Metric | 3-Bit Dual-KV Paged | BF16 Full-Prefill | Delta / Speedup |
| :--- | ---: | ---: | ---: |
| Graded Accuracy | **`2/4`** | `3/4` | Delta vs BF16 |
| First-Token Agreement | **`4/4`** | `4/4` (ref) | Mean cos `0.985251`, KL `0.061957` |
| Mean Page-In (Verify + IO + Dequant + RoPE) | `896.93 ms` | `n/a` | Cold-mounted into `DynamicCache` |
| Mean End-to-End TTFT | **`1032.37 ms`** | `1371.42 ms` | **`1.33x` faster** |

### Per-Question Breakdown

| Q | Symbol | Paged | BF16 | 1st-Tok | Cos | KL | Page-In (ms) | Paged TTFT (ms) | BF16 TTFT (ms) | Speedup |
| :-: | :--- | :-: | :-: | :-: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q0 | `KVImageStore` | FAIL | PASS | MATCH | 0.9892 | 0.0951 | 926.53 | 1088.7 | 1369.8 | `1.26x` |
| Q1 | `BlockJackMACGuard` | FAIL | PASS | MATCH | 0.9820 | 0.0994 | 907.78 | 1033.98 | 1371.07 | `1.33x` |
| Q2 | `SymbolGraphIndex` | PASS | PASS | MATCH | 0.9883 | 0.0450 | 883.63 | 1009.63 | 1372.08 | `1.36x` |
| Q3 | `verify_image` | PASS | FAIL | MATCH | 0.9815 | 0.0083 | 869.77 | 997.17 | 1372.72 | `1.38x` |

## 3. Live `.kvlayer` Incremental Per-File Swap

- **Edit**: Renamed `KVImageStore` -> `DualBufferKVImageStore` in `src/kvhawk/images.py` (segment `5`).
- **Incremental Re-Mint**: Re-minted `1` segment (`6` untouched) in **`206.15 ms`** vs `3831.0 ms` full mint (**`18.58x` faster**), bumped to `generation_id=2`.
- **Verification**: `all_passed=False`, `stale_hits=1`.

| Check | Passed | Stale Hit | Model Answer |
| :--- | :-: | :-: | :--- |
| `new_symbol_file` | FAIL | False | `DualBufferKVImageStore` is defined in `src/kvhawk/__init__.py`. |
| `new_symbol_exact_name` | FAIL | True | KVImageStore |

## 4. `BlockJackMACGuard` Dual-KV Tamper Verification

- **Clean Segments Verified**: `7` (tenant `tenant-qwen25-l4`).
- **Tamper Attacks Caught**: **`3/3`** (`pointer_1bit_flip`, `stale_generation_replay`, `cross_tenant_mac_reuse`).

## 5. Honest Caveats

1. **Dual-Buffer `K != V` Compression Ceiling (`5.12x` vs Gemma-4 `10.56x`)**: Standard GQA models (`Qwen2.5-Coder`, `Qwen3-Coder`, `Llama-3`) project distinct `K` and `V` tensors across every layer. Storing both `K_pre_rope` and `V` at 3-bit Lloyd-Max + FP16 norm yields `11,200 B/tok` (`5.12x` vs BF16), whereas Gemma-4's `K == V` shared global layers achieve `1,940 B/tok` (`10.56x` vs BF16).
2. **Zero-Byte `k_proj.bias` Debiasing Required for Qwen2.5**: `Qwen2.5-Coder-7B-Instruct` has large static `k_proj.bias` channel outliers. Without subtracting `k_proj.bias` / `v_proj.bias` before 3-bit quantization (and restoring them before RoPE on page-in), an initial live L4 run collapsed to `0/4` graded, `0.3808` cosine, `15.76` KL. Adding zero-byte projection-bias debiasing lifted the exact same 3-bit payload (`11,200 B/tok`) to `4/4` first-token agreement, `0.9853` mean logit cosine, and `0.0620` mean KL (`254x` KL reduction).
3. **Decompression to BF16 `DynamicCache` at Page-In**: This first non-Gemma backend dequantizes 3-bit `K_pre_rope` and `V` into HuggingFace's standard BF16 `DynamicCache` at page-in time (so disk/NVMe/host-RAM footprint is `5.12x` smaller and prefill is eliminated, while live GPU VRAM during decode holds BF16 `DynamicCache`). A fused Triton 3-bit dual-KV decode kernel is a natural follow-up to cut active decode VRAM by `5.12x` as well.
4. **Cross-File Re-Exports & Hardware Note**: In the live repo context, `src/kvhawk/__init__.py` re-exports `KVImageStore` and `BlockJackMACGuard`, which caused the 3-bit paged model to cite `__init__.py` on Q0/Q1 and retain a stale `KVImageStore` reference in the untouched `__init__.py` segment during the single-file `.kvlayer` swap (even though the model read the brand-new `DualBufferKVImageStore` token from the swapped segment). Peak VRAM (`19.817 GiB`) fits inside a `22.03 GiB` L4 (verified on L4 in run 1); run 2 used Colab `A100-SXM4-40GB` after 3 consecutive Colab L4 `503 Service Unavailable` capacity errors.
