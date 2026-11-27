# KVHawk × Gemma 4 26B-A4B MoE — Native `K==V` 3-Bit Paging, External `KVShareArena` Anchor, & Operation RustHawk Report

> **Branch:** `feat/gemma4-26b-rusthawk` (branched cleanly off `v0.3.0-rc1` = `fbfc7bf`; `main` untouched)
> **Model:** `google/gemma-4-26B-A4B-it` (text-only BF16 backbone, vision tower skipped -> `47.00 GiB` VRAM, 128 MoE experts / `top_k=8` + shared `Gemma4TextMLP`, 100% frozen router & base experts)
> **Compute Discipline:** **Strictly Colab-Only (Zero Modal Ever)** — **25.74 CU total spent** out of **55.00 CU hard cap** (`2,415.93 -> 2,390.19 CU`, `0 active assignments / 0.00 CU/hr`)

---

## 1. Executive Summary & Colab CU Ledger

| Phase | Target Silicon | Budget Ceiling | Actual CU Spent | Status & Key Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **Zero-CU CPU Pre-Staging** | Local CPU (`rustc 1.97.1`, `gcc`, `TRITON_INTERPRET=1`) | 0.00 CU | **0.00 CU** | **PASS:** 19 offline `#![forbid(unsafe_code)]` workspaces, `2,652` frozen golden vectors, `26,206` AST blocks (`126,585` call-graph edges) across 4 `.kvimage` cartridges, `tenant_salt` (`HijackKV`) + `K==V` `TRITON_INTERPRET=1` parity verified |
| **Phase A** | Colab G4 (`RTX PRO 6000 Blackwell 96 GB`, `sm_120`) + Colab A100 (`A100-SXM4-80GB`, `sm_80`) | <= 25.00 CU | **9.36 CU** | **PASS (with honest 64K miss disclosed):** `K==V` single-buffer locked (`min_cos=0.9825`, `cond=1.0`, `1,940 B/tok`), **15.8x–39.7x** TTFT speedup on G4 (**9.3x–16.5x** on A100), **32/32** zero-shot MultiHop-32, **7/8** Gate B, **18/24 -> 19/24** `KVShareArena` (`arXiv:2609.10266`), conditional `stitch-v1` lifted 64K needle QA `0/8 -> 3/8` (not promoted to Phase B) |
| **Phase B ("Operation RustHawk")** | Colab G4 (`RTX PRO 6000 Blackwell 96 GB`, `sm_120`) | <= 20.00 CU | **16.38 CU** | **COMPLETE (Head-to-Head Arm 1 vs Arm 2):** Arm 2 (`KVHawk × 26B-A4B`) nearly doubled final-attempt `#![forbid(unsafe_code)]` compile rate (**78.95% vs 42.11%**, Track B2 **83.33% vs 44.44%**) at **2.27x smaller context** (`5,178` vs `11,777` median tokens) and **-5.05 GiB VRAM** (`48.36` vs `53.41 GiB`); strict 4-gate Pass@3 was `2/19` (Arm 2) vs `3/19` (Arm 1), exposing C-semantics edge cases as the dominant bottleneck |
| **Phase C (`E_129` Plug-In Expert)** | Hard-Gated on Phase B Failure Taxonomy & `>= 8 CU` | <= 10.00 CU | **0.00 CU** | **SKIPPED CLEANLY BY HARD GATE (saved ~10 CU):** Arm 2 failures were dominated by `c_context_semantic_errors` (**12**) rather than `rust_borrow_idiom_errors` (**5**), confirming `E_129` FFN tuning would not address the dominant failure mode |
| **TOTAL** | **Colab Only (Zero Modal)** | **<= 55.00 CU** | **25.74 CU** | **29.26 CU under cap; `0 active assignments / 0.00 CU/hr`** |

---

## 2. Phase A — Native `Gemma 4 26B-A4B` (`K==V`, `D=512`) Port & Condition-Number Parity Gate

### 2.1 Verified Model Geometry (`transformers 5.24.1`, `per_layer_config` schema)
- **Backbone:** `Gemma4ForConditionalGeneration(vision_config=None)` (vision tower stripped; `has_vision_tower=false`; BF16 footprint = **`47.00 GiB`**).
- **Layers:** `30` total (`25` sliding `head_dim=256, H_kv=8, sliding_window=1024, theta=10,000`; `5` global `[5, 11, 17, 23, 29]` `head_dim=512, H_kv=2, GQA=8, attention_k_eq_v=true, partial_rotary_factor=0.25 -> 64 rotary pairs + 192 NoPE pairs, theta=1,000,000`).
- **MoE:** `128` experts (`top_k=8` + shared `Gemma4TextMLP`), `num_kv_shared_layers=0`.

### 2.2 Condition-Number Parity Gate (Real `26B-A4B` Weights Across All 5 Global Layers)
Using `_fused_tq_keqv_v_to_k_rope_512_kernel` (`src/kvhawk/fused_rope_paging.py`), we measured `k_norm.weight` dynamic range and exact cosine parity `cos(V_3bit * k_norm.weight, K_true_pre)` on real `google/gemma-4-26B-A4B-it` weights:

| Global Layer | `k_norm.weight` Range | Condition Ratio (`max/min`) | `std` | Exact FP32 `V*w == K` cos | `cos(V_3bit * w, K_true)` Mean | `cos` Min | Post-RoPE Fused `K==V` cos | Triton vs PT `idx` Match | Triton vs PT `k_norm` Max Diff | Bucket-Pad Exact Diff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L5** | `0.06226` | **1.000** | `0.0` | `0.999997` | **0.98273** | `0.97585` | `0.95119` | `0.999977` | **0.0** | **0.0** |
| **L11** | `0.06006` | **1.000** | `0.0` | `0.999997` | **0.98277** | `0.97584` | `0.95132` | `1.000000` | **0.0** | **0.0** |
| **L17** | `0.06348` | **1.000** | `0.0` | `0.999997` | **0.98274** | `0.97396` | `0.95155` | `1.000000` | **0.0** | **0.0** |
| **L23** | `0.06348` | **1.000** | `0.0` | `0.999997` | **0.98258** | `0.97281` | `0.95139` | `1.000000` | **0.0** | **0.0** |
| **L29** | `0.06152` | **1.000** | `0.0` | `0.999997` | **0.98277** | `0.97492` | `0.95163` | `1.000000` | **0.0** | **0.0** |

- **Gate Outcome:** `min_layer_mean_cos = 0.98258` (`0.98245` on G4) **>= 0.965** -> **Single-Buffer Pre-RoPE `V`-Only 3-Bit Storage LOCKED IN (`1,940 B/tok` global; 2.01x lower NVMe/HBM transfer than dual `K+V` `3,900 B/tok`, ZERO separate `K` NVMe buffer!)**.
- **Native Silicon Triton `GQA=8` (`H_q=16, H_kv=2, D=512`) Split-K Parity:**
  - **Blackwell `sm_120` (G4):** FP32 max diff = `3.1e-7` (`< 1e-5`), BF16 max diff = `0.000122`, bucket-pad diff = `0.0`.
  - **Ampere `sm_80` (A100):** FP32 max diff = `2.5e-7` (`< 1e-5`), BF16 max diff = `0.000244`, bucket-pad diff = `0.0`.

---

## 3. Honest Hybrid-Fast TTFT Crossover Benchmark (`32K / 64K / 128K`)

Respecting `Dao-AILab/flash-attention#2427` (`head_dim=512` unsupported in FA-2), every layer explicitly logged its verified fused kernel and hard-failed on `eager`/`math`:
- **Colab G4 (`NVIDIA RTX PRO 6000 Blackwell 96 GB`, `sm_120`):**
  - 25 sliding `d=256` layers (`L0..L4, L6..L10, L12..L16, L18..L22, L24..L28`): **`sdpa_efficient_sliding_d256`** (`4.022 ms` @ 4K×5K, `max_diff=0.00195`; `triton_flash_sliding_d256` exceeded `sm_120` 101 KB smem limit at `BLOCK=64`).
  - 5 global `d=512` layers (`L5, L11, L17, L23, L29`): **`triton_flash_d512`** (`35.529 ms` @ 4K×32K, `max_diff=0.00195`).
- **Colab A100 (`NVIDIA A100-SXM4-80GB`, `sm_80`):**
  - 25 sliding `d=256` layers: **`triton_flash_sliding_d256`** (`0.958 ms` @ 4K×5K, `max_diff=0.00195`).
  - 5 global `d=512` layers: **`triton_flash_d512`** (`54.580 ms` @ 4K×32K, `max_diff=0.00122`).
- **Zero `eager` or `math` fallback triggered on any layer on either GPU.**

| GPU Silicon | Context | Hybrid-Fast BF16 TTFT | Hybrid-Fast Peak VRAM | KVHawk Cold NVMe (`POSIX_FADV_DONTNEED`) | NVMe Bandwidth | KVHawk Triton `K==V` Page-In | KVHawk Total TTFT | KVHawk Peak VRAM | TTFT Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colab G4 (Blackwell 96 GB)** | **32K** | `3,939.07 ms` | `49.88 GiB` | `6.79 ms` (`62.5 MB`) | `8,778 MB/s` | `17.19 ms` | **`249.76 ms`** | **`48.23 GiB`** | **15.77×** |
| **Colab G4 (Blackwell 96 GB)** | **64K** | `8,304.26 ms` | `50.51 GiB` | `30.78 ms` (`125.9 MB`) | `3,901 MB/s` | `26.68 ms` | **`361.61 ms`** | **`48.29 GiB`** | **22.96×** |
| **Colab G4 (Blackwell 96 GB)** | **128K** | `23,262.00 ms` | `51.76 GiB` | `64.82 ms` (`252.8 MB`) | `3,719 MB/s` | `56.63 ms` | **`586.60 ms`** | **`48.87 GiB`** | **39.66×** |
| **Colab A100-SXM4-80GB** | **32K** | `6,880.91 ms` | `49.76 GiB` | `22.36 ms` (`62.5 MB`) | `2,663 MB/s` | `63.60 ms` | **`738.74 ms`** | **`48.21 GiB`** | **9.31×** |
| **Colab A100-SXM4-80GB** | **64K** | `11,273.01 ms` | `50.39 GiB` | `88.25 ms` (`125.9 MB`) | `1,361 MB/s` | `107.08 ms` | **`1,120.59 ms`** | **`48.27 GiB`** | **10.06×** |
| **Colab A100-SXM4-80GB** | **128K** | `31,924.09 ms` | `51.64 GiB` | `178.69 ms` (`252.8 MB`) | `1,349 MB/s` | `225.42 ms` | **`1,939.41 ms`** | **`48.85 GiB`** | **16.46×** |

---

## 4. Zero-Shot Base `26B-A4B` Control, `KVShareArena` (`arXiv:2609.10266`), & Conditional `stitch-v1`

| Benchmark Suite | Zero-Shot Base `26B-A4B` (0 CU Training) | Post-`stitch-v1` (90 steps, `48.92 GiB` peak VRAM, frozen MoE + frozen global `k_proj`) | Notes |
| :--- | :---: | :---: | :--- |
| **Gate B (`1.02B -> 32K`, `1,024`-tok sliding tail)** | **7/8** (87.5%) | **7/8** (87.5%) | 7/7 exact when target block retrieved; honest retrieval miss on `QA_ai-infra_0` (`GGML_CUDA_CC_BLACKWELL`) |
| **Phase 1 Multi-Hop 32 (`4K` active 3-bit `K==V` loop)** | **32/32** (100.0% Exact!) | **32/32** (100.0% Exact!) | Zero-shot base `26B-A4B` hits 100% exact across all 32 2-hop/3-hop code queries |
| **`64K` 3-Bit Stitched Needle QA (128 independent blocks)** | **0/8** (0.0%) | **3/8** (37.5%) | Triggered conditional `stitch-v1`; recovered depths `6/128`, `36/128`, `84/128` but missed `< 7/8` target |
| **`KVShareArena` (`arXiv:2609.10266`, 24 cases, NO sliding tail)** | **18/24** (75.0%) vs BF16 **24/24** | **19/24** (79.2%) vs BF16 **24/24** | Pure zero-recompute 3-bit `K==V` Pre-RoPE virtual-RoPE paging (`~100 ms` TTFT vs `~460 ms` BF16) |

### `KVShareArena` (`arXiv:2609.10266`) Per-Category Breakdown (`n=24`)
| Category | BF16 Recompute | Zero-Shot `26B-A4B` KVHawk 3-Bit `K==V` | Post-`stitch-v1` KVHawk 3-Bit `K==V` |
| :--- | :---: | :---: | :---: |
| `same_prefix_multiturn` (`n=6`) | 6/6 | 4/6 | 4/6 |
| `reordered_virtual_rope` (`n=6`) | 6/6 | 5/6 | 5/6 |
| `cross_session_doc_reuse` (`n=6`) | 6/6 | 6/6 | 6/6 |
| `position_shifted_composition` (`n=6`) | 6/6 | 3/6 | 4/6 |
| **Total (`n=24`)** | **24/24 (100%)** | **18/24 (75.0%)** | **19/24 (79.2%)** |

- **Phase B Checkpoint Selection:** Because `stitch-v1` only reached `3/8` on 64K needle QA (`recommended_for_phase_b = false`), Phase B ran cleanly on **100% stock `google/gemma-4-26B-A4B-it`** (avoiding any adapter drift during Rust code generation, directly consistent with Phase 2's findings on `ΔW*`).

---

## 5. Phase B — Operation RustHawk: C-to-Safe-Rust Translation Gauntlet (Arm 1 vs Arm 2)

Executed on **Colab G4 (`NVIDIA RTX PRO 6000 Blackwell 96 GB`, `sm_120`)** against all `19` offline `#![forbid(unsafe_code)]` workspaces (`2,652` frozen golden vectors verified natively against pre-compiled `gcc -O2 -Wall -Wextra -Werror` reference binaries, `<= 3` deterministic compiler/clippy/`diff_harness` retries/module, greedy `temperature=0.0`, identical fence stopping).

### 5.1 Head-to-Head Summary (Arm 1 Vanilla Flat vs Arm 2 `KVHawk × 26B-A4B`)
| Metric | Arm 1: Vanilla Flat (`12,288`-tok raw window) | Arm 2: `KVHawk × 26B-A4B` (`.kvimage` + Tree-sitter + `K==V` 3-bit KV + `.kvlayer`) | Delta (Arm 2 vs Arm 1) |
| :--- | :---: | :---: | :---: |
| **Final-Attempt `#![forbid(unsafe_code)]` Compile Rate (All 19)** | 8 / 19 (**42.11%**) | **15 / 19 (78.95%)** | **+36.84 pts (+1.88×)** |
| **Final-Attempt `#![forbid(unsafe_code)]` Compile Rate (Track B2, n=18)** | 8 / 18 (**44.44%**) | **15 / 18 (83.33%)** | **+38.89 pts (+1.88×)** |
| **Any-Attempt `#![forbid(unsafe_code)]` Compile Rate (All 19)** | 13 / 19 (68.42%) | **16 / 19 (84.21%)** | **+15.79 pts** |
| **Final-Attempt `clippy -D warnings` Pass Rate (All 19)** | 5 / 19 (26.32%) | **6 / 19 (31.58%)** | **+5.26 pts** |
| **Any-Attempt `clippy -D warnings` Pass Rate (All 19)** | 8 / 19 (42.11%) | **9 / 19 (47.37%)** | **+5.26 pts** |
| **Strict 4-Gate `Pass@1` (`forbid_unsafe` + `check` + `clippy` + `test` + 100% `diff`)** | 1 / 19 (5.26%) | 1 / 19 (5.26%) | `0.00 pts` |
| **Strict 4-Gate `Pass@3` (All 19 / Track B2)** | **3 / 19 (15.79%)** / 3 / 18 | 2 / 19 (10.53%) / 2 / 18 | `-5.26 pts` (-1 module) |
| **Any-Attempt 100% `diff_harness` Parity (incl. clippy-only misses)** | 5 / 19 (26.32%) | 4 / 19 (21.05%) | `-5.26 pts` (-1 module) |
| **Final-Attempt Golden Vectors Passed (of `2,652` total / `1,446` B2)** | 531 (`20.02%` / `36.72%` B2) | **567 (`21.38%` / `39.21%` B2)** | **+36 vectors (+2.49 pts B2)** |
| **Best-Attempt Golden Vectors Passed (of `1,446` Track B2)** | **786 / 1,446 (54.36%)** | 717 / 1,446 (49.59%) | `-69 vectors` (-4.77 pts) |
| **Median Active / Paged Context Tokens** | `11,777` tokens | **`5,178` tokens** | **2.27× smaller context** |
| **Peak VRAM** | `53.409 GiB` | **`48.359 GiB`** | **-5.050 GiB lower VRAM** |
| **Mean E2E Latency / Module** | `124.87 s` | `149.39 s` | `+24.52 s` (more compiling tries ran `clippy`+`test`+`diff`) |
| **Failure Taxonomy: `rust_borrow_idiom_errors`** | **12** | **5** | **-7 Rust compile/borrow failures** |
| **Failure Taxonomy: `c_context_semantic_errors`** | **4** | **12** | **Dominant failure mode in Arm 2** |

### 5.2 Per-Module Track B1 & Track B2 Results (Arm 1 vs Arm 2)
| Module | Repo | Vectors | Arm 1 Best Diff | Arm 1 Strict Pass@3 | Arm 1 Final Cat | Arm 2 Best Diff | Arm 2 Strict Pass@3 | Arm 2 Final Cat | Arm 2 Paged Toks |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| `cjson_core` | `cJSON` | 1,206 | 0/1206 (no compile) | FAIL | `rust_borrow_idiom` | 0/1206 (no compile) | FAIL | `rust_borrow_idiom` | 4,731 |
| `expat_01_utf8_encode` | `libexpat` | 82 | **82/82** | **PASS@1** | `passed` | **82/82** | **PASS@1** | `passed` | 4,277 |
| `expat_02_charref_entity` | `libexpat` | 80 | 17/80 | FAIL | `c_context_semantic` | **39/80** | FAIL | `c_context_semantic` | 5,449 |
| `expat_03_content_tok` | `libexpat` | 80 | 0/80 (no compile) | FAIL | `rust_borrow_idiom` | 0/80 (compiled att 1) | FAIL | `rust_borrow_idiom` | 5,532 |
| `expat_04_prolog_tok` | `libexpat` | 80 | 0/80 (compiled att 2) | FAIL | `rust_borrow_idiom` | 0/80 (compiled att 3) | FAIL | `c_context_semantic` | 6,053 |
| `expat_05_attr_pos` | `libexpat` | 80 | 0/80 (no compile) | FAIL | `rust_borrow_idiom` | 0/80 (no compile) | FAIL | `rust_borrow_idiom` | 5,661 |
| `expat_06_xmldecl_parse` | `libexpat` | 80 | 0/80 (no compile) | FAIL | `rust_borrow_idiom` | 0/80 (compiled att 3) | FAIL | `c_context_semantic` | 5,742 |
| `lua_01_lstring_hash` | `lua` | 80 | **80/80** | **PASS@2** | `passed` | 16/80 (clippy OK) | FAIL | `c_context_semantic` | 5,507 |
| `lua_02_lstring_intern` | `lua` | 80 | 62/80 | FAIL | `c_context_semantic` | **80/80** (att 1, clippy warn) | FAIL | `c_context_semantic` | 4,993 |
| `lua_03_ltable_ops` | `lua` | 80 | **79/80** | FAIL | `rust_borrow_idiom` | **79/80** (clippy OK) | FAIL | `c_context_semantic` | 5,236 |
| `lua_04_llex_scanner` | `lua` | 80 | 0/80 (no compile) | FAIL | `rust_borrow_idiom` | 0/80 (no compile) | FAIL | `rust_borrow_idiom` | 5,049 |
| `lua_05_lvm_arith` | `lua` | 83 | **76/83** | FAIL | `rust_borrow_idiom` | 0/83 (compiled, clippy OK) | FAIL | `c_context_semantic` | 5,519 |
| `lua_06_lvm_coerce_cmp` | `lua` | 81 | 0/81 (no compile) | FAIL | `rust_borrow_idiom` | **66/81** (clippy OK) | FAIL | `c_context_semantic` | 5,096 |
| `redis_01_sds_core` | `redis` | 80 | **80/80** | **PASS@2** | `passed` | **80/80** | **PASS@2** | `passed` | 5,103 |
| `redis_02_sds_slice_trim` | `redis` | 80 | **80/80** (att 1, clippy warn) | FAIL | `c_context_semantic` | 77/80 (clippy OK) | FAIL | `c_context_semantic` | 5,178 |
| `redis_03_sds_split_join` | `redis` | 80 | **60/80** | FAIL | `rust_borrow_idiom` | 54/80 | FAIL | `c_context_semantic` | 4,849 |
| `redis_04_sds_splitargs` | `redis` | 80 | 29/80 | FAIL | `rust_borrow_idiom` | 29/80 (clippy OK) | FAIL | `c_context_semantic` | 4,982 |
| `redis_05_rax_crud` | `redis` | 80 | **80/80** (clippy warn) | FAIL | `rust_borrow_idiom` | **80/80** (att 3, clippy warn) | FAIL | `rust_borrow_idiom` | 5,239 |
| `redis_06_rax_iter_seek` | `redis` | 80 | **61/80** | FAIL | `c_context_semantic` | 35/80 (clippy OK) | FAIL | `c_context_semantic` | 4,949 |

---

## 6. Phase C Hard-Gate Decision (`E_129` Plug-In MoE Context Expert)

Per the mandatory operator gate, Phase C (`<= 10 CU`) is ONLY triggered if **(a)** `>= 8.0 CU` remains inside the 55 CU cap **AND** **(b)** Arm 2 failures are dominated by `rust_borrow_idiom_errors` rather than `c_context_semantic_errors`.

- **Live Remaining Budget:** `29.26 CU` (`>= 8.0 CU` — satisfied).
- **Arm 2 Deterministic Failure Taxonomy:**
  - `rust_borrow_idiom_errors`: **`5`**
  - `c_context_semantic_errors`: **`12`**
- **Deterministic Gate Output (`evaluate_phase_c_gate`):**
  ```json
  {
    "trigger_phase_c": false,
    "reason": "SKIP_NOT_RUST_IDIOM_DOMINATED: failures NOT dominated by rust_borrow_idiom_errors (rust_borrow_idiom_errors=5 <= c_context_semantic_errors=12)",
    "remaining_cu": 29.26
  }
  ```
- **Decision:** **PHASE C CLEANLY SKIPPED (`0.00 CU` spent, `~10 CU` saved).** Note that `PluginContextExpertE129` (`alpha=0.5` step-0, zero-init `down_proj`, `O(1)` exact `0.0` unlearning) and `benchmarks/rusthawk/run_phase_c_e129.py` remain implemented and unit-tested (`test_gemma4_26b_moe_ffn_and_plugin_e129_unlearning_cpu`), ready if a future Rust-idiom-bottlenecked regime arises.

---

## 7. Honest Misses & Verified Engineering Root Causes

1. **Track B1 (`cJSON` Core) — `0/1` on Both Arms:** `cJSON.c` (`96.8 KB`, `~27.7K` tokens) implements 13 interconnected public functions. During the measured Colab G4 run (`max_new_tokens=2800`), both arms truncated mid-function (`Err(CjsonError` at line 296 on Arm 2) and failed `cargo check`. (`max_new_tokens` has since been raised to `4608` in `run_c_to_rust_eval.py`, and full parity still motivates per-function modular decomposition.)
2. **`64K` Stitched 3-Bit Needle QA (`0/8` zero-shot -> `3/8` post-`stitch-v1`, below `>= 7/8` target):** Post-hoc log inspection revealed that during the measured `stitch-v1` run, `_stitched_3bit_needle_ce_step` skipped post-RoPE 2-bit+1-bit QJL key quantization (training on clean BF16 RoPE'd keys `cos~0.983` rather than inference's `cos~0.951` fused `K==V` keys) and used single-needle synthetic distractors, causing `loss=0.0000` from step 1 through step 90 (starving gradient signal) and leaving 5/8 queries collapsing onto block 6's `0x7F4E29A1`. Both training-distribution bugs are now fixed in `benchmarks/rusthawk/run_phase_a_26b.py` (un-rerun on GPU to preserve CU discipline).
3. **Gate B `QA_ai-infra_0` (`7/8` exact):** `GGML_CUDA_CC_BLACKWELL` (`llama.cpp/ggml/src/ggml-cuda/common.cuh`) was missed in top-64 retrieval from the 5-pack cartridge; all 7 retrieved needles passed `7/7` (100% exact).
4. **Phase B Retrieval, Runtime-Panic, & Blind-Retry Root Causes (Verified Against Harvested Crates):**
   - On `lua_01_lstring_hash` (`16/80`), Lua 5.4's `luaS_hash` (`lstring.c:43-48`) has no `LUAI_HASHLIMIT` macro and iterates **backward** (`for (; l > 0; l--) ... str[l - 1]`); Arm 2's generated `lib.rs` iterated **forward** (`for &byte in _data`), matching only empty/1-byte/palindrome vectors. Additionally, `retrieve_kvhawk_context_for_module` had a dead `len(ranked_blocks) < max_blocks` guard on `pinned_focus` and did not filter `makefile` / `deps/hiredis/*` noise (fixed in `src/kvhawk/rust_port_loop.py`).
   - On `lua_05_lvm_arith` (`0/83`), Arm 2 compiled cleanly (`chk=True`) and `l_castS2U` was present in context, but `lib.rs:21` computed unchecked `x / y` which **panicked** in `diff_harness` (`attempt to divide with overflow` on `i64::MIN / -1`) before emitting JSON (`diff=0/0`).
   - **Blind Retry & Best-Attempt Overwrite:** During the measured Phase B run, `_build_translation_instruction` did not pass the previous attempt's `lib.rs` back on retry, and `best_v = vr` overwrote earlier superior attempts — causing `lua_02_lstring_intern` (Arm 2 Att 1 = `80/80`, clippy-only miss) to regress to `5/80`, and `redis_02_sds_slice_trim` (Arm 1 Att 1 = `80/80`, clippy-only miss) to regress to `77/80`. Both the retry-code feedback loop, targeted clippy-only prompt, panic surfacing, `best_v` ranking, and `summarize_arm` denominator (`2,652` frozen vectors) are now fixed and unit-tested in `src/kvhawk/rust_port_loop.py` and `benchmarks/rusthawk/run_c_to_rust_eval.py`.
5. **Clippy-Only Strict Pass@3 Losses:** On the measured run, `lua_02_lstring_intern` (`80/80`) and `redis_05_rax_crud` (`80/80`, single `clippy::map_entry` warning at `lib.rs:41`) on Arm 2, and `redis_02_sds_slice_trim` (`80/80`) and `redis_05_rax_crud` (`80/80`) on Arm 1, achieved `100%` byte-for-byte differential parity but failed strict Pass@3 solely on `cargo clippy -- -D warnings`.

---

## 8. Integrity, Security Hygiene, & Verification Checklist

- **26/26 Frozen SHA-256 Checksums (`results/SHA256SUMS.txt` + `results/SHA256SUMS_v02.txt`):** `26/26 OK` (zero frozen files touched).
- **Tenant-Scoped Cartridge Hashing (`HijackKV`, arXiv:2607.19957):** `sha256_bytes(data, tenant_salt=...)` and `compute_cartridge_block_key(block_bytes, tenant_salt=...)` implemented and verified (`tenant_salt=None` preserves exact single-tenant SHA-256; non-`None` computes `SHA256(tenant_salt || block_bytes)`).
- **Zero-PyTorch CPU Default & CLI Zero-GPU Import Guard:** Preserved and verified via pytest + wheel check.
- **`TRITON_INTERPRET=1` CPU Kernel Parity:** `test_fused_rope_paging_cpu.py` (including 26B `K==V` `H_kv=2, H_q=16, D=512, p=0.25` kernel + MoE FFN + `E_129` `0.0` unlearning) and `test_triton_turboquant_cpu.py` PASS.
- **Harvest & Off-Host Backup:** Mirrored to `/home/osprey/kaggle-data/kvhawk_tpu_selector/gemma4_26b_rusthawk/harvest/` and `x1yoga:/data/kvhawk_gemma4_26b_rusthawk/`.
- **Colab Session Termination:** Verified `colab sessions` -> `0 active assignments / 0.00 CU/hr`, `2,390.19 CU` remaining; zero Modal imports or runs.
