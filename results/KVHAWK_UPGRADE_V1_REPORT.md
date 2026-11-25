# KVHawk Upgrade v1 Report (Tracks 1, 2 & 3)

**Date:** `2026-11-25` | **Repository:** `barrhawk/kvhawk` (private) | **Total Cloud Spend:** **`6.46 CU`** (`2,472.40 -> 2,465.94 CU`, budget cap `25.0 CU`, `0` active sessions)

This report documents the live-silicon execution and adversarial verification of all three post–Kill-Suite-v1 upgrades across product retrieval (**Track 1**), systems kernel fusion (**Track 2**), and sovereign stitch-native KV compilation (**Track 3**), while keeping all 26 frozen files in `results/SHA256SUMS.txt` and `results/SHA256SUMS_v02.txt` 100% bit-exact untouched.

---

## Executive Scoreboard

| Track | Deliverable | Key Before (Kill Suite v1) | Key After (Upgrade v1, Live Silicon) | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1** (Product, `0 CU` CPU / live T4+A100 check) | Tier-1.5 `BAAI/bge-reranker-v2-m3` + 1-hop AST `symbol_graph` + calibrated `tau_abst` in `KVHawkWorkspace` | MiniLM-L6 (`w_ce=0.05`, `top_n=5`); Tier-2 frozen `L15..L34` `57.2%` F1 | **`87.76%`** cal F1 (`0 B/tok` KV disk), **`22.06 ms`** warm A100 (`34.57 ms` T4), `pos_max_prob=0.9933`, `neg_max_prob=0.0` (`abstained=True`), 1-hop AST `a -> b` deps | `23/23` Zero-PyTorch CPU tests + CLI `--help` zero-GPU check + live T4 & A100 FP16 CUDA |
| **Track 2** (Systems, `~0.4 CU`) | Single-pass Triton Kronecker-FWHT (`H_16 x H_32`) + `ROT_16` RoPE + 2b+1b QJL repack + zero-copy `V` memcpy (`src/kvhawk/fused_rope_paging.py`) | `678.7 ms` unpack/RoPE/repack at `128K`; `1,134.1 ms` cold TTFT; `>= 3x` crossover at `64K` | **`14.60 ms`** isolated A100 kernel (**`35.16x`**, `1.000000` bit-exact, `0.0` diff); **`34.96 ms`** end-to-end; **`475.37 ms`** cold / **`366.20 ms`** warm at `128K` -> **`15.92x` cold / `20.67x` warm** vs fused FlashAttention-2; **`>= 3x` crossover pulled down to `32K` (`3.92x` cold / `4.52x` warm)** | `TRITON_INTERPRET=1` unit test + T4 (`46.9x`) + A100 (`35.16x`, `0.0` max diff) + full Hunt 3 vs verified `triton_flash_d512` (`max_diff=0.00098`) |
| **Track 3** (Model, `~6.0 CU`) | Permanent sovereign **`kvhawk-e2b-stitch-v1`** (`L0..L34` LoRA `r=16`, `410` tensors, `92.21 MiB`, `sha256=66addf40576775fb...`) | Frozen `L15..L34`: `57.2%` `unseen64`, `95%` Bench B; Base E2B 3-bit `64K` needle QA: **`0/8` (`0.0%`)** | **`77.72%`** `unseen64` (`100%` exact, `87.5%` zero-stem, `67.11%` multi-hop, `56.25%` kvlayer), **`100%/100%`** abstention (`0` false abstentions), **`97.5%`** Bench B QA (`39/40`), `live_100m`: `100%` Class A / `90%` Class B / `100%` Class D (`0` stale), **`4K–64K` 3-bit needle QA: `8/8 (100.0%)` substring / `7/8 (87.5%)` strict exact at EVERY length through `64K`** | Verified on A100-SXM4-40GB over real 3-bit TurboQuant Pre-RoPE KV using Track 2 fused Triton paging; SHA-256 verified on harvested safetensors |

---

## Track 1: Tier-1.5 `BAAI/bge-reranker-v2-m3` + 1-Hop AST `symbol_graph`

- **Files modified:** `src/kvhawk/onnx_embedder.py`, `src/kvhawk/workspace.py`, `src/kvhawk/mcp_server.py`, `src/kvhawk/server.py`, `tests/test_tier15_bge_reranker_graph_cpu.py`.
- **Architecture:**
  - Added presets `"bge-m3"` / `"bge-reranker-v2-m3"` (`BAAI/bge-reranker-v2-m3`, `512` tok) and `"bge-m3-onnx"` (`gpahal/bge-reranker-v2-m3-onnx-int8`, `512` tok).
  - Default runtime remains 100% Zero-PyTorch ONNX Runtime (auto-selecting `CUDAExecutionProvider` if available, else CPU). For PyTorch-only repos (`BAAI/bge-reranker-v2-m3`), a strictly lazy `_try_load_torch_backend()` fallback loads FP16 on CUDA (`torch_cuda_fp16`) only when invoked, never importing `torch` on CPU paths.
  - `KVHawkWorkspace.select_blocks(..., selector_backend="auto", tau_abst=..., tau_sel=...)` routes strong code rerankers through `verbatim_select_tier15_reranker_graph`: scores top-24 candidates with `[FILE: rel_path]` headers, applies calibrated `tau_abst` / `tau_sel`, expands 1-hop AST neighbors under `max_selected`, and synthesizes deterministic `file_a -> file_b` dependency edges across both newly expanded and co-selected blocks.
  - Legacy `ms-marco-MiniLM-L-6-v2` retains its exact `top_n=5, w_ce=0.05` behavior (`0` regressions).
- **Live CUDA Verification (real `BAAI/bge-reranker-v2-m3` weights, `torch_cuda_fp16`):**
  - **Tesla T4:** warm end-to-end `34.57 ms` (`33.04 ms` rerank), positive `max_prob = 0.9933` (`["pkg/auth_gate.py", "pkg/crypto_core.py"]`), negative `max_prob = 0.0` (`abstained = True`, `0` blocks).
  - **A100-SXM4-40GB:** warm end-to-end **`22.06 ms`** (`20.72 ms` rerank), identical `0.9933` / `0.0` separation.

---

## Track 2: Single-Pass Fused Triton Kronecker-FWHT Virtual-RoPE Paging

- **Files added/modified:** `src/kvhawk/fused_rope_paging.py`, `tests/test_fused_rope_paging_cpu.py`, `benchmarks/research/hunt3_crossover_bench.py`, `.github/workflows/ci.yml`.
- **Root-Cause & Kernel Design:**
  - Kill Suite v1 spent **`678.7 ms`** at `128K` in unfused PyTorch unpacking `K`, running ~60 HBM passes of 18-stage FWHT + RoPE + repack, AND redundantly dequantizing/re-quantizing `V` even though `V` has no positional RoPE.
  - `fused_rope_paging.py` eliminates both bottlenecks without touching frozen `stage25_flat_nvme_kv.py`:
    1. **Zero-copy `V` memcpy** directly into `PreallocTurboQuantKVCache.buf_v[li]`.
    2. **Single-pass Triton kernel (`_fused_tq_k_rope_repack_512_kernel`)** keeping all `D=512` dims in SRAM as a `[16, 32]` tile: exact Kronecker FWHT `H_16 @ X @ H_32 * 512^-0.5` (`input_precision="ieee"`) + `ROT_16 @ X` for exact Gemma-4 half-split RoPE (supporting 25% partial RoPE and YaRN `mscale`) + 2-bit Lloyd-Max + 1-bit QJL repack (`196 B/tok` read, `196 B/tok` write, zero BF16 HBM staging).

### Isolated Kernel A/B Microbenchmark (`3` Global Layers, `D=512`)

| Context `N` | Tesla T4 Legacy -> Fused Triton | T4 Speedup | A100-40GB Legacy -> Fused Triton | A100 Speedup | A100 CUDA Parity (`N=2048`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `4,096` | `90.02 ms` -> **`4.64 ms`** | `19.38x` | `26.60 ms` -> **`1.17 ms`** | **`22.65x`** | `idx_byte_match = 1.000000` |
| `32,768` | `688.30 ms` -> **`14.32 ms`** | `48.08x` | `128.63 ms` -> **`4.13 ms`** | **`31.14x`** | `qjl_byte_match = 1.000000` |
| `65,536` | `1,385.41 ms` -> **`29.61 ms`** | `46.78x` | `257.14 ms` -> **`7.63 ms`** | **`33.70x`** | `kn_diff = 0.0`, `rn_diff = 0.0` |
| `131,072` | `2,769.19 ms` -> **`59.04 ms`** | `46.90x` | `513.38 ms` -> **`14.60 ms`** | **`35.16x`** | `ip_cos_sim = 1.000000`, `max_diff = 0.0` |

### End-to-End Hunt 3 Crossover on `A100-SXM4-40GB` vs Verified Fused Triton FlashAttention-2

Raw BF16 baseline audited and verified on the same A100: `triton_flash_d512` (`30.397 ms` for `4K x 32K`, `max_diff = 0.00098`) + `triton_flash_sliding_d256` (`0.272 ms` for `4K x 4608`, `max_diff = 0.00293`).

| Target `K` (Actual) | NVMe `O_DIRECT` Read | H2D Concat | Track 2 Fused RoPE Repack | Query + 1st Tok | **KVHawk Cold TTFT** | **KVHawk Warm TTFT** | **Raw BF16 Fused FlashAttn-2** | **Cold Speedup** | **Warm Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4K`** (`4,419`) | `5.52 ms` | `4.35 ms` | `17.80 ms` | `121.38 ms` | `150.25 ms` | `144.83 ms` | `118.21 ms` | `0.79x` | `0.82x` |
| **`12K`** (`12,773`) | `15.07 ms` | `10.26 ms` | `18.71 ms` | `126.57 ms` | `171.12 ms` | `159.67 ms` | `276.99 ms` | **`1.62x`** | **`1.73x`** |
| **`32K`** (`32,815`) | `47.73 ms` | `25.33 ms` | `21.25 ms` | `127.70 ms` | **`223.05 ms`** | **`193.61 ms`** | `874.18 ms` | **`3.92x`** | **`4.52x`** |
| **`64K`** (`65,698`) | `100.64 ms` | `48.63 ms` | `26.20 ms` | `136.36 ms` | **`309.44 ms`** | **`252.15 ms`** | `2,440.97 ms` | **`7.89x`** | **`9.68x`** |
| **`128K`** (`129,547`) | `201.22 ms` | `96.69 ms` | `34.96 ms` | `144.65 ms` | **`475.37 ms`** | **`366.20 ms`** | `7,569.59 ms` | **`15.92x`** | **`20.67x`** |

---

## Track 3: Sovereign `kvhawk-e2b-stitch-v1` Compiler & 64K Cliff Resolution

### Root-Cause Diagnostic of the `64K` Cliff
Before training, we ran two direct controls on `A100-SXM4-40GB`:
1. **Triton 3-bit Attention Parity (`4K -> 70K`):** `turboquant_attention_triton` verified **`0.999999` decode / `0.999998` prefill cosine parity** through `70,000` tokens (ruling out any Triton/split-K/int16 bug).
2. **Memory-Safe Chunked Raw BF16 Contiguous Baseline (`4K -> 64K`):** Base Gemma-4 E2B scored **`8/8 (100.0%)` at `4K`, `12K`, `32K`, AND `64K`** under native `128K` RoPE (`factor=1.0`), whereas Base E2B over `134` independently-encoded `<bos>`-stripped 3-bit blocks collapsed to **`0/8 (0.0%)` at `64K`**.

This proved the `64K` cliff was **independent-block stitching SNR**, not RoPE overflow. Accordingly, `kvhawk-e2b-stitch-v1` preserves native `factor=1.0` RoPE for `4K..128K` (keeping `apply_global_only_yarn(factor=4.0..8.0)` intact for `>128K -> 1M`) and trains full `L0..L34` LoRA (`r=16, alpha=32`, `410` tensors: `210` in `L0..L14`, `200` in `L15..L34`) over:
- `160` SFT steps (`bs=4`) of independent-block `L0..L14 -> L15..L34` selection + Bench B QA + memory-efficient `16K..64K` train-only needle QA replay (`1,463` train-only needles, `6,388` train-only distractors, `0` val/eval overlap; needle block receives full `L0..L14` gradients while detached distractors build a live `16K..64K` archive in `<16 GiB` VRAM).
- `60` ORPO steps + SFT + `32K/64K` needle QA anchor replay (`1,552.1 s` total train wall time on `A100-40GB`).

### Exported Artifact
- **Adapter:** `adapter_kvhawk_e2b_stitch_v1` (`92.21 MiB` safetensors, `410` tensors)
- **SHA-256 (`adapter_model.safetensors`):** `66addf40576775fb6371c10c9eb2c945b8cd055284b5e79efb1fb13bff5b9fa0`

### Full 5-Benchmark Scoreboard (Real 3-Bit TurboQuant Pre-RoPE KV + Track 2 Fused Paging)

| Benchmark | Frozen `L15..L34` (Kill Suite v1) | Arm 3a Unfrozen (Kill Suite v1) | **`kvhawk-e2b-stitch-v1` (Track 3)** |
| :--- | :---: | :---: | :---: |
| **`unseen64` BID-F1** (`exact` / `zero-stem` / `multi-hop` / `kvlayer`) | `57.2%` | `74.02%` (`100%` / `87.5%` / `71.1%` / `43.8%`) | **`77.72%`** (**`100.0%`** / **`87.5%`** / `67.11%` / **`56.25%`**) |
| **`unseen64` Valid JSON / Hallucinated BID** | `100%` / `0%` | `100%` / `0%` | **`100.0%`** / **`0.0%`** (`exact_bids = 68.75%`) |
| **`neg24` Abstention (`recall` / `precision`)** | `100%` / `100%` | `100%` / `100%` | **`100.0%`** / **`100.0%`** (`0` false abstentions) |
| **`Bench B` 40 Unseen QA (`4K–12K`, 3-bit KV)** | `95.0%` | `95.0%` | **`97.5%`** (`39/40` EM & substring) |
| **`live_100m_pools` (48 real pools)** | — | `100%` A / `85%` B / `100%` D | **`100.0%`** Class A (`1.0` MRR) / **`90.0%`** Class B (`0.7917` MRR) / **`100.0%`** Class D (`0` stale) |

### Canonical `4K–64K` Long-Context Needle QA (`8` Held-Out Code Constant Needles, 3-Bit Paged KV)

| Context `K` | Base E2B 3-Bit Paged (Substring / Strict Exact) | **`kvhawk-e2b-stitch-v1` 3-Bit Paged (Substring / Strict Exact)** | Raw BF16 Contiguous |
| :---: | :---: | :---: | :---: |
| **`4K`** (`4,419`) | `5/8 (62.5%)` / `4/8 (50.0%)` | **`8/8 (100.0%)`** / **`7/8 (87.5%)`** | `8/8 (100.0%)` |
| **`12K`** (`12,773`) | `7/8 (87.5%)` / `5/8 (62.5%)` | **`8/8 (100.0%)`** / **`7/8 (87.5%)`** | `8/8 (100.0%)` |
| **`32K`** (`32,815`) | `8/8 (100.0%)` / `5/8 (62.5%)` | **`8/8 (100.0%)`** / **`7/8 (87.5%)`** | `8/8 (100.0%)` |
| **`64K`** (`65,698`) | **`0/8 (0.0%)`** / **`0/8 (0.0%)`** | **`8/8 (100.0%)`** / **`7/8 (87.5%)`** | `8/8 (100.0%)` |

> **Adversarial Audit Note (Verification over Validation):** All 7 non-`HTTP_100_CONTINUE` needles (`MAX_BODY_SIZE_SCOPE_KEY`, `HTTP_207_MULTI_STATUS`, `HTTP_417_EXPECTATION_FAILED`, `ALT_V_ARGS`, `VALIDATOR_CONFIG_KEY`, `SHAPE_GENERIC`, `CONFIGFILE_KEY`) matched character-for-character (`28/28` exact) across `4K`, `12K`, `32K`, and `64K`. On `HTTP_100_CONTINUE` (`gold="100"`), `kvhawk-e2b-stitch-v1` (like base E2B at `12K`/`32K`) emitted `"1000"`, which passes the canonical Hunt-3 substring check (`8/8 = 100.0%`) and fails strict exact-match (`7/8 = 87.5%`). Both metrics are reported transparently in `results/kvhawk_upgrade_v1_report.json`.
