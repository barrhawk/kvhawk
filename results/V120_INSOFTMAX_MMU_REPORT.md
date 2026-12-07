# KVHawk v1.2.0 — In-Softmax Centroid MMU Report

**Branch:** `feat/v120-gemma4-kvsharing-mmu-fix` (internal; builds on `feat/v120-insoftmax-centroid-mmu`)
**Components:** `CentroidStubBank` (`GatingKVEvict`, KVH-272) + `NoPESalienceSelector` (`VestigeKV`, KVH-281) + `ShelfKVDeskPark` (`ShelfKV`, KVH-246) + `CompAbstainGate` (`CompAbstain`, KVH-279) + `Gemma4KVSharingSpliceAdapter` (`KVSharingDict`)
**Hardware:** Google Colab NVIDIA L4 (23.7 GB VRAM), `torch 2.14.1+cu130`, `transformers 5.23.0` (`ZERO Modal`)
**Compute Spend:** ~0.82 CU (initial dual-model L4 eval) + ~0.72 CU (15.9 min L4 Gemma-4 KVSharing fix verification; session terminated immediately after download)
**Raw Artifact:** [v120_insoftmax_mmu_report.json](v120_insoftmax_mmu_report.json)

---

## 1. Architecture Summary (`ZERO_TORCH_OK`)

Implemented in [insoftmax_mmu.py](../src/kvhawk/insoftmax_mmu.py) (strict `ZERO_TORCH_OK` — verified `torch` and `triton` never imported at module load) and unit-tested in [test_v120_insoftmax_mmu_cpu.py](../tests/test_v120_insoftmax_mmu_cpu.py) (`8/8` passing in `0.50s`):

1. **`CentroidStubBank` (`GatingKVEvict`, KVH-272):** Stores one compact `128 B` Int8 centroid stub + exact `(k_bar_c, v_bar_c, log(N_c))` per unmounted 3-bit `.kvimage` cartridge permanently inside the online log-sum-exp softmax denominator. Preserves exact softmax probability mass (`sum(p_live) + sum(p_stubs) == 1.0`) and exact centroid-to-page swap invariance (`< 1e-5` float32 error). Supports length-normalized semantic ranking (`s_c - log(N_c)`) so longer distractors cannot hijack page-fault selection via `log(N_c)`.
2. **`NoPESalienceSelector` (`VestigeKV`, KVH-281):** Operates natively on the unrotated 75% NoPE tail channels of Gemma-4 global full-attention layers (`L5`, `384 / 512` dims, zero RoPE rotation), Ergo 1.1T Global NoPE layers, and Pre-RoPE / low-frequency RoPE tail fallback for pure-RoPE models (`Qwen2.5-Coder-7B` `L0`). Applies training-free rank-4 corpus boilerplate subspace whitening + power-2 residual norm salience weighting purely in K-space.
3. **`ShelfKVDeskPark` (`ShelfKV`, KVH-246):** Pre-allocated contiguous GPU slab desk slots (`ContiguousGPUShelfPark`) enabling single-DMA `< 1 ms` non-destructive `.kvimage` page-in splices with **ZERO Chain-of-Thought (CoT) token eviction**. Atomically deactivates the paged-in cartridge's centroid stub (and reactivates any LRU-evicted parked slot's stub).
4. **`CompAbstainGate` (`CompAbstain`, KVH-279):** Confidence-calibrated abstention gate (`tau_zscore=1.60`, `tau_margin=0.050`, `tau_mass=0.10`, zero training) that fires `PAGE_IN` only when a centroid clears the confidence floor and emits `ABSTAIN` on negative probes.
5. **`Gemma4KVSharingSpliceAdapter` (`KVSharingDict`):** Explicit KV-sharing splice adapter for `Gemma4ForConditionalGeneration` (`num_kv_shared_layers=18`, 42 layers = 24 physical `0..23` + 18 shared `24..41`). Materializes ONLY the 24 physical layers into `DynamicCache(config=model.config)` (preserving `DynamicSlidingWindowLayer` vs `DynamicLayer` and `DummyLayer` slots), aliases shared layers `24..41` by exact pointer identity to their physical parent layers (`22` sliding / `23` full), and synchronizes `position_ids`, `cache_position`, and Gemma-4's canonical chat-template turn boundaries (`enable_thinking=False`).

---

## 2. Live GPU Benchmark Results (NVIDIA L4, 16 Positive + 4 Negative Probes)

Evaluated via [eval_v120_insoftmax_mmu.py](../benchmarks/v120/eval_v120_insoftmax_mmu.py) across **8 unmounted 3-bit FWHT `.kvimage` cartridges** (`128 B` compact stub each), **16 unseen multi-file constant-lookup tasks**, and **4 negative/abstention probes** whose target modules do not exist in any cartridge.

### 2.1 Primary NoPE-Native Target: `google/gemma-4-E4B-it` (Layer 5, 75% NoPE `384/512`, Zero RoPE)

| Arm | Routing R@1 | Exact Match (EM) | False Page-In (4 Neg) | GPU Splice (Mean / p95) | CoT Evicted | TTFT (ms) | Total (ms) | TTFT / Total Speedup vs Arm 3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Unmounted Control** | — | 0.0% (0/16) | — | — | 0 | — | — | — |
| **Arm 2: External L8 Dot Router** | 31.25% (5/16) | 31.25% (5/16) | 100.0% (4/4) | ~0.13 ms | 0 | — | — | — |
| **Arm 3: Full Re-Prefill Gold** | Oracle (all 8) | 100.0% (16/16) | — | — | 0 | 387.18 | 962.86 | 1.00x / 1.00x |
| **Arm 4: KVHawk In-Softmax MMU** | **87.5% (14/16)** | **75.0% (12/16)** | **0.0% (0/4)** | **0.134 / 0.153 ms** | **0** | **99.44** | **590.42** | **3.89x / 1.63x** |

#### Before vs After: `Gemma4KVSharingSpliceAdapter` + Chat-Template Fix

| Metric (`google/gemma-4-E4B-it`, Arm 4) | Before (`439f01a`, naive `DynamicCache()`) | After (`Gemma4KVSharingSpliceAdapter` + Chat Template) | Delta |
| :--- | :---: | :---: | :---: |
| **Routing R@1** | 87.5% (14/16) | **87.5% (14/16)** | Preserved |
| **Page-In Recall** | 68.75% (11/16) | **75.0% (12/16)** | +6.25 pp |
| **Spliced Readout Fidelity (EM \| Correct Page-In)** | 40.0% (4/10) | **100.0% (12/12)** | **+60.0 pp** |
| **End-to-End Exact Match (EM)** | 25.0% (4/16) | **75.0% (12/16)** | **+50.0 pp (3.0x)** |
| **False Page-In Rate (4 Neg)** | 0.0% (0/4) | **0.0% (0/4)** | Preserved |
| **GPU Splice Mean / p95 (ms)** | 0.132 / 0.148 ms | **0.134 / 0.153 ms** | `< 0.16 ms` |
| **CoT Tokens Evicted** | 0 | **0** | Preserved |
| **TTFT / Total Speedup vs Arm 3** | 3.70x / 1.06x | **3.89x / 1.63x** | +0.19x / +0.57x |

- **100% 3-bit spliced readout fidelity:** After wiring `Gemma4KVSharingSpliceAdapter` (config-aware `DynamicCache(config=model.config)` materializing only physical layers `0..23` with exact `KVSharingDict` aliasing for shared layers `24..41` + synchronized `position_ids`/`cache_position`) and canonical Gemma-4 chat-template turn boundaries (`enable_thinking=False`), every single correctly paged-in 3-bit `.kvimage` cartridge achieves **100.0% (12/12) Exact Match** (and Arm 2 likewise jumps from `6.25%` to `31.25%` = `5/5` on its R@1 hits).
- **Zero-false-positive routing:** Arm 4 preserves **87.5% R@1 (14/16)** and **0.0% false page-in (0/4)** (`pos_z med = 2.155`, `neg_z med = 1.382`; `pos_margin med = 0.1646`, `neg_margin med = 0.0440` — **3.74x** median margin separation). The 4 positive EM misses (`pos_04`, `pos_05`, `pos_07`, `pos_12`) are all clean conservative abstentions (zero spliced readout errors).

### 2.2 Pure-RoPE Target: `Qwen/Qwen2.5-Coder-7B-Instruct` (Layer 0, Pre-RoPE `128/128`)

| Arm | Routing R@1 | Exact Match (EM) | False Page-In (4 Neg) | GPU Splice (Mean / p95) | CoT Evicted | TTFT (ms) | Total (ms) | TTFT / Total Speedup vs Arm 3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Unmounted Control** | — | 0.0% (0/16) | — | — | 0 | — | — | — |
| **Arm 2: External L8 Dot Router** | 100.0% (16/16) | 93.75% (15/16) | 100.0% (4/4) | ~0.13 ms | 0 | — | — | — |
| **Arm 3: Full Re-Prefill Gold** | Oracle (all 8) | 93.75% (15/16) | — | — | 0 | 373.70 | 831.96 | 1.00x / 1.00x |
| **Arm 4: KVHawk In-Softmax MMU** | **100.0% (16/16)** | **81.25% (13/16)** | **25.0% (1/4)** | **0.134 / 0.156 ms** | **0** | **72.50** | **444.39** | **5.15x / 1.87x** |

- **Zero-training 100% R@1 & 5.15x TTFT speedup:** On Qwen2.5-Coder-7B-Instruct, Arm 4 achieves **100.0% R@1 (16/16)**, **81.25% EM (13/16)** over 3-bit FWHT `.kvimage` splices (within 2 conservative abstentions of Arm 3's 93.75% BF16 gold), **25.0% false page-in (1/4)** vs Arm 2's **100.0% (4/4)**, **`0.134 ms` mean (`0.156 ms` p95)** GPU splice latency (`0` CoT tokens evicted), **`5.15x` TTFT speedup**, and **`1.87x` end-to-end speedup**.
- **Error breakdown:** Of the 3 positive EM misses on Qwen2.5, 2 (`pos_01`, `pos_13`) were correctly ranked #1 (`r1=True`) but conservatively abstained (`margin = 0.0416, 0.0478` just below the fixed `tau_margin = 0.050`); only 1 (`pos_06`) missed after a correct 3-bit splice. The single false page-in (`neg_03`: `orbital_telemetry/star_tracker.py`) had `z=1.958, m=0.0951` and still output `UNAVAILABLE` after inspecting the spliced cartridge.

---

## 3. Key Engineering Findings & Caveats

1. **Length-normalized semantic ranking is mandatory when combining `GatingKVEvict` with variable-length cartridges:** In our first GPU pass, including `log(N_c)` directly in the page-fault argmax caused length variance (`~0.15` nats) to overwhelm raw mean-key dot products (`~0.005`), collapsing R@1 to `12.5%–18.75%`. Keeping `log(N_c)` in the exact softmax denominator (`lse_all`) for mass conservation while ranking by length-normalized boilerplate-whitened NoPE/Pre-RoPE excess immediately lifted R@1 to **87.5% on Gemma-4** and **100.0% on Qwen2.5**.
2. **Early NoPE/Pre-RoPE layers carry lexical-symbol identity (`Gemma-4 L5`, `Qwen2.5 L0`), while deeper layers (`L11–L23`) mix context:** Layer-wise ablation on Gemma-4-E4B-it showed `L5` (`75%–87.5%` R@1) decisively outperforming `L11` (`43.8%`), `L17` (`12.5%`), and `L23` (`12.5%`).
3. **Contiguous GPU slab parking (`ShelfKVDeskPark`) eliminates Python loop overhead:** Replacing 56 per-layer `.copy_()` calls (`2.82 ms`) with 1–2 contiguous shape-grouped GPU slab `.copy_()` calls reduced real GPU splice latency by **21x** to **`0.132–0.134 ms` mean (`0.148–0.156 ms` p95)** with `0` CoT tokens evicted.
4. **3-bit `.kvimage` splice requires FWHT + per-channel centering:** Naive per-token 3-bit Lloyd-Max destroyed key outliers (`0%` EM); adding KVHawk's per-channel centered FWHT restored **93.75%** EM on Qwen2.5-Coder-7B (with `81.25%` end-to-end under the conservative `CompAbstain` gate).
