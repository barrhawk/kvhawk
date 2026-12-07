# KVHawk v1.2.0 — Play 3 Report: `CacheReforge` (KVH-261) + `StaticNPU-TreeKV` (KVH-256)

**Bounded Stale-KV Recovery Under Evolving LoRA Adapters + Static-Shape NPU KV Tree Repair**

- **Hardware**: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GiB VRAM, Google Colab `G4`, `bfloat16`)
- **Model**: `Qwen/Qwen2.5-Coder-3B-Instruct` (36 layers, `H_q=16`, `H_kv=2`, `head_dim=128`)
- **Context & Codec**: `6,144` tokens (multi-module Python codebase + 12 exact literal-constant QA probes), Pre-RoPE 3-bit TurboQuant Lloyd-Max Hadamard `.kvimage` (`5.12x` compression vs FP16; FP32 RoPE un-rotation roundtrip max error `1.53e-05`)
- **Raw Data**: [`results/v120_cachereforge_report.json`](v120_cachereforge_report.json)
- **Benchmark Script**: [`benchmarks/v120/eval_v120_cachereforge.py`](../benchmarks/v120/eval_v120_cachereforge.py)
- **Core Module**: [`src/kvhawk/cache_reforge.py`](../src/kvhawk/cache_reforge.py) (`ZERO_TORCH_OK` verified in-process & isolated subprocess)

---

## 1. Executive Summary

When a local LLM hot-swaps or updates a LoRA adapter (sleep-time SFT updates or Cotigo Snapdragon 8 Elite `Q/O/MLP LoRAv3` swaps), mounted 3-bit `.kvimage` caches become stale. Naive reuse causes silent KL divergence and exact-match degradation under larger adapter shifts, while unconditional re-prefill wastes full `O(N^2)` prefill compute even when drift is tiny.

`CacheReforge` (KVH-261) pairs analytical `O(r^2 d)` LoRA weight-drift bounds with a tiny `144`-token (`2.3%` of 6K context) paired Pre-RoPE probe pass (`sink=16`, `strided=64`, `tail=64`) to classify each layer into `KEEP`, `AFFINE_REFORGE`, or `SELECTIVE_RECOMPUTE`, guarded by a hard two-condition `FALLBACK_REMINT` boundary (`mean_drift >= 0.18` or `recompute_layer_frac > 0.50`).

`StaticNPUTreeKVBuffer` (KVH-256) provides a static-shape, pre-allocated KV tree pool and in-place repair descriptor that executes full 36-layer 3-bit KV repair with **strict pointer invariance** and **`0` dynamic tensor reallocations** (`0` bytes CUDA peak delta) at **`6.87 ms` (4K tokens, `596.5K tok/s`)** and **`8.32 ms` (8K tokens, `984.0K tok/s`)**.

---

## 2. Live GPU Results (`Qwen/Qwen2.5-Coder-3B-Instruct`, 6,144-Token Context)

### 2.1 Real SFT Fine-Tuned LoRA Updates (15 AdamW Steps, `r=8, alpha=16, lr=2e-4`)

| Scenario | SFT Loss | Arm 1: Gold Re-Prefill | Arm 2: Naive Stale `.kvimage` | Arm 3: `CacheReforge` | Layer Plan (K / A / R) | Speedup vs Arm 1 | Fallback? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real SFT Full LoRA (`Q/K/V/O/MLP`)** | `2.330 -> 0.341` | `100.0%` EM (`12/12`), `207.5 ms` | `100.0%` EM, `KL=0.0023`, `Top1=100%` | `100.0%` EM, `KL=0.0024`, `Top1=100%`, `91.2 ms` | `32 / 4 / 0` | **`2.28x`** | `False` |
| **Real SFT Cotigo `Q/O/MLP LoRAv3` (`K/V` frozen)** | `2.330 -> 0.376` | `91.7%` EM (`11/12`), `203.5 ms` | `100.0%` EM, `KL=0.0024`, `Top1=100%` | `100.0%` EM, `KL=0.0026`, `Top1=100%`, `40.2 ms` | `33 / 3 / 0` | **`5.06x`** | `False` |

### 2.2 Controlled Drift-Magnitude Sweep (`Q/K/V/O/MLP` Rank-8 LoRA) — Exact Crossover Curve

| Rel. Weight Delta (`||dW||/||W||`) | Mean Probe FCD | Arm 1 Gold EM (`ms`) | Arm 2 Stale EM / KL / Top1 | Arm 3 `CacheReforge` EM / KL / Top1 | KL Reduction | Layer Plan (K / A / R) | Arm 3 Effective `ms` (Speedup) | Fallback Gate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.005`** | `0.0002` | `91.7%` (`205.1 ms`) | `91.7%` / `0.0004` / `100.0%` | `91.7%` / `0.0004` / `100.0%` | `0.0%` (all KEEP) | `36 / 0 / 0` | `31.2 ms` (**`6.58x`**) | `False` |
| **`0.015`** | `0.0010` | `91.7%` (`205.1 ms`) | `91.7%` / `0.0006` / `100.0%` | `91.7%` / `0.0006` / `100.0%` | `0.0%` (all KEEP) | `36 / 0 / 0` | `31.2 ms` (**`6.58x`**) | `False` |
| **`0.030`** | `0.0031` | `91.7%` (`205.0 ms`) | `91.7%` / `0.0008` / `100.0%` | `91.7%` / `0.0008` / `100.0%` | `0.0%` (all KEEP) | `36 / 0 / 0` | `31.1 ms` (**`6.58x`**) | `False` |
| **`0.060`** | `0.0110` | `100.0%` (`205.2 ms`) | `91.7%` / `0.0047` / `100.0%` | `91.7%` / **`0.0032`** / `100.0%` | **`+32.0%`** | `11 / 25 / 0` | `103.3 ms` (**`1.99x`**) | `False` |
| **`0.120`** | `0.0462` | `100.0%` (`205.5 ms`) | `91.7%` / `0.0220` / `100.0%` | **`100.0%`** / **`0.0000`** / `100.0%` | **`+100.0%`** | `1 / 13 / 22` | `236.6 ms` (`0.87x`) | **`True`** (`recompute_frac=0.611 > 0.50`) |
| **`0.250`** | `0.1901` | `50.0%` (`205.1 ms`) | `66.7%` / `1.3521` / `58.3%` | `50.0%` / **`0.0000`** / **`100.0%`** | **`+100.0%`** | `0 / 2 / 34` | `236.2 ms` (`0.87x`) | **`True`** (`mean_fcd=0.1901 >= 0.18`) |

### 2.3 Arm 4: `StaticNPU-TreeKV` (KVH-256) Static-Shape In-Call KV Repair

| Target | Context (`Pages x Size`) | Layers | p50 Latency | p95 Latency | Throughput | Pointer Invariance | Peak CUDA Alloc Delta | Dynamic Tensor Reallocations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPU (`StaticNPUTreeKVBufferTorch`)** | `4,096` (`64 x 64`) | `36` | **`6.87 ms`** | `6.88 ms` | **`596,508 tok/s`** | **`True`** | **`0 B`** | **`0`** |
| **GPU (`StaticNPUTreeKVBufferTorch`)** | `8,192` (`128 x 64`) | `36` | **`8.32 ms`** | `8.61 ms` | **`984,049 tok/s`** | **`True`** | **`0 B`** | **`0`** |
| **CPU (`StaticNPUTreeKVBuffer`, NumPy)** | `512` (`8 x 64`) | `8` | `15.97 ms` | — | `32,055 tok/s` | **`True`** | N/A | **`0`** |

---

## 3. Honest Engineering Findings & Caveats

1. **TurboQuant 3-Bit Lloyd-Max Hadamard is Mandatory on Qwen2.5**:
   - Naive uniform 3-bit groupwise quantization (`min..max / 7`) along `head_dim` collapses `Qwen2.5-Coder-3B-Instruct` to `0.0%` EM because Qwen2 Pre-RoPE keys contain severe channel outliers.
   - Switching to KVHawk's orthogonal Walsh-Hadamard + 8-level Lloyd-Max Gaussian codec restored Gold Arm 1 EM from `0.0% -> 100.0%` (`12/12`) at `5.12x` compression.
2. **Why `keep_fcd_threshold` Must Sit Near the 3-Bit Noise Floor (`~0.010`)**:
   - On realistic 15-step SFT adapters (`mean_drift ~ 0.005`), dequantizing + re-quantizing layers whose true drift is below the 3-bit quantization floor adds tiny re-quantization jitter (`KL 0.0023 -> 0.0024`). Skipping those layers (`KEEP`) preserves accuracy AND yields **`2.28x–6.58x`** speedup.
   - Once real drift rises above the 3-bit floor (`rel = 0.060`), `AFFINE_REFORGE` genuinely reduces logit KL by **`32.0%`** (`0.0047 -> 0.0032`) at **`1.99x`** speedup.
3. **GQA Subspace Bottleneck & Why Bounded Fallback Matters**:
   - In GQA (`d_model=2048 -> H_kv * D = 256`, an `8x` bottleneck), a large arbitrary `Delta W_K` injects components from `H` that do not lie in the span of `K_old`. Pure `K_old -> K_new` affine maps cannot recover out-of-subspace drift above `rel >= 0.12`.
   - `CacheReforge`'s two-gate fallback (`recompute_frac > 0.50` at `rel=0.12`, `mean_fcd >= 0.18` at `rel=0.25`) detects this automatically in `~31 ms` and triggers exact re-minting (`KL = 0.0000`, `Top1 = 100%`) at only `15%` probe overhead (`0.87x`), preventing silent quality collapse.
   - When layer hidden states `H` (or low-rank sketches) are retained, `CacheReforgeEngine.reforge_3bit_layer_direct_delta()` provides exact `O(N r d)` projection without full attention/MLP recompute (verified in CPU unit tests).
4. **Static-Graph NPU Zero-Allocation Engineering**:
   - Using 4D broadcasted `torch.matmul` in `StaticNPUTreeKVBufferTorch` initially triggered `8–16 MiB` of hidden cuBLAS broadcast temporaries. Re-laying out static pools as `(L, H_kv, max_pages * page_size, D)` and using strict 3D `torch.bmm(..., out=...)` eliminated **100%** of temporary allocations (`max_cuda_peak_delta_bytes == 0`).

---

## 4. Verification & Compute Budget

- **CPU Unit Tests**: `9/9 passed` in `0.86s` (`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src pytest -q tests/test_v120_cachereforge_cpu.py`), including strict `ZERO_TORCH_OK` (`assert "torch" not in sys.modules`).
- **SHA-256 Checksum Integrity**: `results/SHA256SUMS.txt` + `results/SHA256SUMS_v02.txt` untouched and verified `26/26 OK`.
- **Colab GPU Session**: `v120-cachereforge-G4` (`NVIDIA RTX PRO 6000 Blackwell`, ~14.7 min total runtime, ~`1.2–1.5 CU` estimated for our session out of `<= 4.00 CU` budget; cleanly terminated via `colab stop --session v120-cachereforge-G4`).
