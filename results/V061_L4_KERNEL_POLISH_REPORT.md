# KVHawk v0.6.1 — NVIDIA L4 Kernel Polish & Fixed `Gemma4CudaGraphDecodeRunner` Live Silicon Report

> **Verification over Validation (Live Colab `NVIDIA L4 22.034 GiB` Silicon, Zero Modal):**
> Every number below is measured directly on live Google Colab `NVIDIA L4` silicon (`22.034 GiB` VRAM, `sm_89`, `58` SMs, `300 GB/s` HBM) running `google/gemma-4-26B-A4B-it` (`text_only`). Canonical machine-readable artifact: [`results/v061_l4_kernel_polish_report.json`](v061_l4_kernel_polish_report.json). All three `v0.6.1` targets (`1x1 >= 45.0 / 55–65+ tok/s`, `1q @ 32K <= 70.0 ms`, `16q @ 32K < 220.0 ms` with `0.0` bleed) and `4/4` `0`-drift fixed `Gemma4CudaGraphDecodeRunner` verification **PASSED**; the legacy `v0.6.0` `<= 135.0 ms` `16q` gate remains honestly disclosed below.

---

## 1. Executive Before/After Gate Scorecard (`v0.6.0` `9105055` -> `v0.6.1`)

| Gate / Target | Requirement | `v0.6.0` (`9105055`) Live `L4` | **`v0.6.1` Live `L4`** | Delta / Speedup | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CUDA-Graphed `1x1` Decode `tok/s`** | `>= 45.0 tok/s` (target `55–65+ tok/s`) | `44.91 tok/s` (`cfg_C_untied`) / `44.75` (`cfg_C_tied`) | **`60.93 tok/s`** (`cfg_C_untied`) / **`57.68 tok/s`** (`cfg_C_tied`) | **`+16.02 tok/s` (`1.357x`)** | **PASS** (Target Hit) |
| **Fixed `Gemma4CudaGraphDecodeRunner` `0`-Drift** | `cuda_graph_adaptive_k_exact_match == True` (`0` drift) & `MH32 == 32/32` | `1/4` configs (`cfg_A` only; fix landed in `9105055`, live L4 deferred) | **`4/4` configs `exact_match=True` (`0` drift)**, **`4/4` `MH32=32/32`**, **`332.29–412.57 tok/s`** Adaptive-`K` | **`7.315x`** on `cfg_C_untied` | **PASS** |
| **`/v1/judge` `1q` (`20` tok) @ `32K` Pool 0** | `<= 70.0 ms` p50 | `92.079 ms` (`HONEST MISS`) | **`57.093 ms`** (`2.348x` vs `134.057 ms` eager+full) | **`-34.986 ms` (`1.613x`)** | **PASS** |
| **`/v1/judge` `16q` (`320` tok) @ `32K` Pool 0** | `v0.6.1` target `< 220.0 ms` (`< 13.75 ms/q`); legacy `<= 135.0 ms` | `403.855 ms` (`25.241 ms/q`; Pass 1: `1,195.876 ms`) | **`218.197 ms`** (`13.637 ms/q`) | **`-185.658 ms` (`1.851x` vs v0.6.0 / `5.481x` vs pre-grouped)** | **PASS `< 220 ms`** (legacy `<= 135 ms`: **HONEST MISS**) |
| **`/v1/judge` `16q` Adversarial Cross-Question Bleed** | `0.0` exact bleed | `0.0` (`0.0` logit bleed) | **`0.0`** (`0.0` logit bleed; `solo_vs_batch = 0.095246`) | Exact `0.0` parity | **PASS** |
| **Single Shared CUDA Graph Pool** | `pool_allocations <= 1`, all 7 shapes shared | `6/7` shapes verified in one run | **`all_entries_share_single_pool: true`, `pool_allocations: 1`** across `decode_c{1,5,9,17,33}` + `runner_1q_0` + `runner_16q_1` | All 7 shapes unified | **PASS** |
| **Compute Budget & Privacy** | `<= 3.50 CU` Colab-only, `modal_used == false`, `0` leaked `v061-l4-*` sessions | `6.0686 CU` (`v0.6.0` cap `6.50`) | **`3.0154 CU`** total Colab L4, `modal_used: false`, `0` active `v061-l4-*` sessions, concurrent `lbv2-*` untouched, repo `PRIVATE` | `0.4846 CU` under cap | **PASS** |

---

## 2. Kernels & Fusions Landed in `v0.6.1` (`src/kvhawk/gemma4_26b_engine.py`)

1. **Zero-Extra-VRAM Deepcopy-Safe Fused `QKV` & Shared MLP `gate_up` W4A16 Projections (`fuse_w4a16_qkv_and_gate_up`):**
   - Packs `q_proj + k_proj + v_proj` (`25` sliding layers -> `2816 -> 8192`) and `q_proj + k_proj` (`5` global `K==V` layers -> `2816 -> 9216`) into one contiguous `W4A16SymLinear` (`attn.qkv_proj`), and packs `gate_proj + up_proj` (`30` shared MLP layers -> `2816 -> 4224`) into `mlp.gate_up_proj`.
   - Rebinds individual `q_proj`/`k_proj`/`v_proj` and `gate_proj`/`up_proj` buffers as zero-copy contiguous row views into the fused storage (`types.MethodType` binding so `copy.deepcopy(model)` stays 100% isolated, plus fixed streaming `quantized_linear_modules == 205` accounting) -> **`0` extra bytes of VRAM** (`cfg_C_untied`: exact `13.8519 GiB` weights, `13.893 GiB` allocated).
2. **Split-K W4A16 Linear GEMV & TensorCore Matmul (`_w4a16_sym_gemv_splitk_kernel`, `_w4a16_sym_matmul_splitk_kernel`):**
   - Single packed-byte load (`HALF_BK = BLOCK_K // 2`) and single per-group scalar scale load per output row (eliminating v0.6.0's `2x` duplicate byte loads and `64x` duplicate scale loads on `M > 1`).
   - Exact BF16 INT4 unpacking (`[-7, +7]` exact in BF16) + post-`tl.dot` FP32 group scaling + direct output-dtype store (`BF16`), eliminating ~120 FP32->BF16 cast kernels/token.
   - `BLOCK_M = 32, BLOCK_N = 32, BLOCK_K = 128` for `1q` (`M = 20`) (`1.63x–2.56x` speedup); `BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 128` for `16q` (`M = 320`) (`3.65x–4.15x` speedup).
3. **Split-K MoE Static-Grid GEMV & Full-Group Large-Tile Grouped-Expert W4A16 Kernel (`_w4a16_moe_static_grid_gemv_splitk_kernel`, `_w4a16_moe_grouped_splitk_triton_kernel`):**
   - `M = 1` MoE uses zero-spill 1D register accumulation (`258.9 GB/s` on `moe_gu`), writing `gu` directly in BF16 and `dn` directly in FP32 to eliminate the BF16 round-trip before weighted expert reduction.
   - `1q` (`C = 20`) uses `BLOCK_M = 16, BLOCK_N = 32, BLOCK_K = 128, SPLIT_K = 2` (`1.60x` speedup on `moe_gu`, `1.24x` on `moe_dn`).
   - `16q` (`C = 320`, mean `20` tokens/expert) uses full-group `BLOCK_M = 32, BLOCK_N = 64, BLOCK_K = 128` (1 full group per K-tile, eliminating `BN=128` register spill and halving scale loads/K-loop iterations -> cutting `moe_gu` from `3.1815 ms -> 1.4416 ms`, **`2.21x` speedup**, `-21.5 ms` across 30 layers!).
4. **Zero-Cat, Zero-Mask-Matrix Block-Diagonal Sliding FlashAttention (`_fused_sliding_judge_attn_kernel`):**
   - Replaces `torch.cat([p0_sk, k1])` + `torch.cat([p0_sv, v1])` + boolean-mask `F.scaled_dot_product_attention` across all `25` sliding layers in `Gemma4System1Runner` with exact contiguous-interval FlashAttention (`[k0_lo, s_p0)` + `[k1_lo, k1_hi)`), achieving `1.42x` (`1q`) and `1.48x` (`16q`) per-layer speedup with strict **`0.0` cross-question bleed**.
5. **Unified CUDA-Graph-Safe Triton GQA Decode/Verify Attention (`_fused_gqa_decode_c1_kernel`, `grid = (H_q, C)`):**
   - Replaces PyTorch `F.scaled_dot_product_attention` Math fallback on `head_dim in {256, 512}` with exact FP32 online softmax scanning ONLY valid positions `[max(0, q_pos - SW + 1), q_pos]` — bit-identical across `C in {1, 5, 9, 17, 33}` for `0`-drift speculative verification.
6. **Deepcopy-Safe Fused Single-Kernel Triton RMSNorm (`_fused_rmsnorm_kernel`, `patch_gemma4_fused_rmsnorm`):**
   - Patches all **`331`** `Gemma4RMSNorm` instances via `types.MethodType` (both `with_scale=True` and `with_scale=False`), cutting `~1,986` PyTorch norm kernels per token down to `331` single-kernel launches while preserving BF16 weights (`norm_dtypes: [torch.bfloat16]`).

---

## 3. Four-Config Live `NVIDIA L4` Before/After Decode & `MH32` Verification

Every config was streamed from HuggingFace safetensors onto `NVIDIA L4`, geometry-asserted, and evaluated live with the fixed `Gemma4CudaGraphDecodeRunner` (real separate global `v_cache` + Gate A3 near-tie `C=1` guard from `9105055`). `cfg_C_untied` was measured on canonical Pass 4 (`v061-l4-1795891090`); `cfg_C_tied`, `cfg_B`, and `cfg_A` were measured on Pass 3 (`v061-l4-1795888601`).

| Config | Weight GiB (Alloc / Peak) | `v0.6.0` `1x1` `tok/s` | **`v0.6.1` `1x1` `tok/s`** | `1x1` Speedup | `v0.6.0` CG Adaptive-`K` | **`v0.6.1` CG Adaptive-`K`** | `exact_match` (`0` Drift) | `MH32` Exact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cfg_A`** (W4 experts + BF16 attn/mlp/head) | `15.4385` (`15.617` / `16.212`) | `30.54` | **`35.07`** | **`1.148x`** (`+4.53`) | `195.42` (`True`) | **`332.29`** (`9.48x` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |
| **`cfg_B`** (+W4 attn/shared + BF16 head) | `13.1639` (`13.306` / `14.097`) | `39.92` | **`49.75`** | **`1.246x`** (`+9.83`) | `53.17` (`False`) | **`368.45`** (`7.41x` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |
| **`cfg_C_untied`** (+W4 attn/shared + W8 head) | `13.8519` (`13.893` / `14.456`) | `44.91` | **`60.93`** | **`1.357x`** (`+16.02`) | `56.40` (`False`) | **`412.57`** (`6.77x` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |
| **`cfg_C_tied`** (+W4 attn/shared + W8 tied) | `12.4769` (`12.580` / `14.513`) | `44.75` | **`57.68`** | **`1.289x`** (`+12.93`) | `50.17` (`False`) | **`383.55`** (`6.65x` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |

---

## 4. Isolated W4A16 & Sliding Judge Attention Microbenchmark (Live `NVIDIA L4`, Apples-to-Apples)

Measured on exact Gemma-4 26B-A4B weight shapes (`group_size=128`, BF16 activations, `25` CUDA-event timed iterations; legacy `M=1` includes real `v0.6.0` unfused multi-launch + FP32->BF16 cast):

| Kernel Shape | Weight Size | `M=1` Legacy -> `v0.6.1` (`Speedup`, `GB/s`) | `M=20` (`1q`) Legacy -> `v0.6.1` | `M=320` (`16q`) Legacy -> `v0.6.1` |
| :--- | :---: | :---: | :---: | :---: |
| **`sliding_qkv_fused` (`8192 x 2816`)** | `11.895 MB` | `0.2251 -> 0.0582 ms` (**`3.87x`**, `204.4 GB/s`) | `0.1469 -> 0.0708 ms` (**`2.08x`**) | `1.4603 -> 0.3541 ms` (**`4.12x`**) |
| **`global_qk_fused` (`9216 x 2816`)** | `13.382 MB` | `0.1525 -> 0.0581 ms` (**`2.62x`**, `230.2 GB/s`) | `0.1688 -> 0.0659 ms` (**`2.56x`**) | `1.8551 -> 0.4780 ms` (**`3.88x`**) |
| **`sliding_o_proj` (`2816 x 4096`)** | `5.947 MB` | `0.0785 -> 0.0614 ms` (**`1.28x`**, `96.8 GB/s`) | `0.1060 -> 0.0652 ms` (**`1.63x`**) | `0.7089 -> 0.1763 ms` (**`4.02x`**) |
| **`global_o_proj` (`2816 x 8192`)** | `11.895 MB` | `0.0760 -> 0.0575 ms` (**`1.32x`**, `206.7 GB/s`) | `0.2001 -> 0.0840 ms` (**`2.38x`**) | `1.5521 -> 0.4254 ms` (**`3.65x`**) |
| **`shared_gate_up_fused` (`4224 x 2816`)** | `6.133 MB` | `0.1479 -> 0.0575 ms` (**`2.57x`**, `106.7 GB/s`) | `0.1122 -> 0.0645 ms` (**`1.74x`**) | `0.9055 -> 0.2182 ms` (**`4.15x`**) |
| **`shared_down_proj` (`2816 x 2112`)** | `3.069 MB` | `0.0756 -> 0.0576 ms` (**`1.31x`**, `53.3 GB/s`) | `0.0710 -> 0.0638 ms` (**`1.11x`**) | `0.4134 -> 0.1049 ms` (**`3.94x`**) |
| **`moe_gu_128e` (`128 x 1408 x 2816`)** | `16.355 MB` (`8e`) / `261.7 MB` (`128e`) | `0.0739 -> 0.0632 ms` (**`1.17x`**, `258.9 GB/s`) | `1.6825 -> 1.0501 ms` (**`1.60x`**) | `3.1815 -> 1.4416 ms` (**`2.21x`**) |
| **`moe_dn_128e` (`128 x 2816 x 704`)** | `8.200 MB` (`8e`) / `131.2 MB` (`128e`) | `0.0747 -> 0.0627 ms` (**`1.19x`**, `130.8 GB/s`) | `0.6266 -> 0.5059 ms` (**`1.24x`**) | `1.2457 -> 1.0763 ms` (**`1.16x`**) |
| **`sliding_judge_attn` (`H=16/8, D=256, SW=1024`)** | `1024` Pool 0 + Pool 1 | — | `0.1412 -> 0.0996 ms` (**`1.42x`**, `-1.04 ms / 25L`) | `0.2934 -> 0.1983 ms` (**`1.48x`**, `-2.38 ms / 25L`) |

---

## 5. Pinned `32,768`-Token Pool 0 `/v1/judge` (`1q` & `16q`) Before/After (`cfg_C_untied`)

Evaluated live inside the **exact same single shared `torch.cuda.graph_pool_handle()`** (`pool_allocations == 1`, `all_entries_share_single_pool == true` across `decode_c{1,5,9,17,33}` + `runner_1q_0` + `runner_16q_1`; peak VRAM `15.130 GiB`):

| Metric | `v0.6.0` Pass 1 (Pre-Grouped) | `v0.6.0` Pass 2 (`9105055`) | **`v0.6.1` Live `L4`** | Gate / Target | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1q` (`20` tok) CUDA-Graphed Sliced p50** | `116.287 ms` | `92.079 ms` | **`57.093 ms`** | `<= 70.0 ms` | **PASS** (`-34.986 ms`) |
| **`1q` Eager + Full `lm_head` Baseline p50** | `159.101 ms` | `169.654 ms` | `134.057 ms` | — | **`2.348x`** sliced+CG speedup |
| **`16q` (`320` tok) CUDA-Graphed Sliced Total p50** | `1,195.876 ms` (`74.74 ms/q`) | `403.855 ms` (`25.241 ms/q`) | **`218.197 ms`** (`13.637 ms/q`) | Target `< 220.0 ms` (legacy `<= 135.0 ms`) | **PASS `< 220 ms`** (legacy `<= 135 ms`: **HONEST MISS**) |
| **`16q` Adversarial Slot-0 Cross-Question Bleed** | `0.0` | `0.0` (`0.0` logit) | **`0.0`** (**`0.0` logit**) | `0.0` | **PASS** |
| **`16q` Solo-vs-Batch BF16 Reduction Prob Diff** | `0.003586` | `0.100043` | **`0.095246`** | Disclosed transparently | Consistent BF16 MMA order |

**Honest Legacy-Gate Disclosure (`16q @ 32K` vs legacy `<= 135.0 ms`):** `v0.6.1` **PASSED** its `< 220.0 ms` (`< 13.75 ms/q`) target at **`218.197 ms` (`13.637 ms/q`)** — a **`1.851x`** speedup (`-185.658 ms`) over `v0.6.0` `9105055` and **`5.481x`** over pre-grouped `v0.6.0` with exact `0.0` bleed. It remains `+83.197 ms` above the legacy `v0.6.0` `<= 135.0 ms` gate (`HONEST MISS` on the legacy gate) because `320` tokens x `8` experts activates ~`128/128` experts across 30 layers (`~11.79 GB` MoE weights + `32K` Pool 0 TurboQuant attention across 5 global layers); breaking `<= 135 ms` on `300 GB/s` L4 requires persistent CUTLASS/Marlin W4A16 TensorCore MoE kernels and fused 32K TurboQuant prefill attention.

---

## 6. Exact Compute Unit Ledger (Colab-Only, Zero Modal, `<= 3.50 CU` Cap)

| Session Name | Hardware | Purpose | Duration (min) | CU Spent (`2.33 CU/hr`) |
| :--- | :---: | :--- | :---: | :---: |
| `v061-l4-1795884322` | Colab `L4` | Initial launch aborted on `_build_pinned_pool0_cache` import name typo (clean trap stop) | `5.17` | `0.2006` |
| `v061-l4-1795884695` | Colab `L4` | Pass 1 live L4 (4-config fixed runner + kernel bandwidth diag + 32K Judge `68.665 ms` / `264.277 ms`) | `31.37` | `1.2181` |
| `v061-l4-1795887287` | Colab `L4` | Pass 2 live L4 (1D-acc W4A16 + direct store + unified `C=1..64` GQA + `BM=32` MoE -> `48.29 tok/s`, `69.166 ms`, `252.106 ms`) | `15.60` | `0.6058` |
| `v061-l4-1795888601` | Colab `L4` | Pass 3 live L4 (4-config full sweep + `331` fused Triton RMSNorm + static-loop `sk=1` -> `57.70 tok/s`, `4/4` `0`-drift & `32/32 MH32`) | `17.30` | `0.6718` |
| `v061-l4-1795891090` | Colab `L4` | Pass 4 canonical live L4 (zero-cat Triton sliding judge FlashAttention + `BM=32/BN=64/BK=128` full-group MoE + deepcopy-safe `MethodType` + apples-to-apples microbench -> `60.93 tok/s` `1x1`, `412.57 tok/s` `0`-drift, `57.093 ms` `1q`, `218.197 ms` `16q` **PASS `< 220 ms`**, `0.0` bleed) | `8.22` | `0.3191` |
| **Total `v0.6.1`** | **Colab `L4` only** | **`modal_used = false`, `0` active `v061-l4-*` sessions, concurrent `lbv2-*` untouched** | **`77.66`** | **`3.0154 CU` (`<= 3.50 CU` PASS)** |
