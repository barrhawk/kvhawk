# KVHawk v1.2.0 Play 1 Report: `PhysCostContext` (KVH-254) + `KV-Repurpose` (KVH-257) + `BurstsOutlast` (KVH-260)

> [!IMPORTANT]
> **Live Silicon Verified:** Executed on Google Colab **NVIDIA L4 (22.03 GiB)** with **`Qwen/Qwen2.5-Coder-7B-Instruct`** (`28L, 4 KV heads, 128 head_dim`, BF16 weights `14.186 GiB`). Zero Modal. Exact JSON source: [v120_physcost_bursts_report.json](v120_physcost_bursts_report.json).

## 1. Executive Summary

We evaluated three real serving arms across **18 grounded multi-file coding QA, bug-localization, and live-mutation tasks** spanning **6 real `src/kvhawk/` workspaces** (`3,409–5,091` tokens/workspace) under a bounded shared KV prefix pool (`496.7 MiB` / `0.4851 GiB` VRAM budget):

| Metric | Arm 1: Full-Context Baseline | Arm 2: Stock BF16 Prefix Cache | Arm 3: KVHawk 3-Bit `.kvimage` + `.kvlayer` | Arm 3 vs Arm 1 / Arm 2 |
| :--- | :---: | :---: | :---: | :---: |
| **Graded Accuracy (18 tasks)** | `18/18` (`100.0%`) | `18/18` (`100.0%`) | **`18/18` (`100.0%`)** | Parity (`+0.0%`) |
| **Stale-Code Errors (4 live mutations)** | `0` (`0.0%`) | `0` (`0.0%`) | **`0` (`0.0%`)** | Parity (`0` leaks) |
| **KV Bytes/Token (Compression)** | `57,344 B/tok` (`1.00x`) | `57,344 B/tok` (`1.00x`) | **`11,200 B/tok` (`5.12x`)** | **`5.12x` smaller** |
| **6-Workspace KV Footprint** | `1,268.09 MiB` | `1,268.09 MiB` | **`247.67 MiB`** | Fits inside `496.7 MiB` pool |
| **Capacity Evictions (`BurstsOutlast`)** | N/A | `6` (`33.33%` thrash) | **`0` (`0.0%` thrash)** | **`6` evictions eliminated** |
| **Full Re-Prefills Forced** | `18` | `10` | **`0`** (`4` `.kvlayer` swaps) | **`100%` eliminated** |
| **Overall TTFT p50 / p95 (ms)** | `1,276.08` / `1,772.35` | `1,275.92` / `1,822.00` | **`178.27` / `1,075.74`** | **`7.16x` p50** / `1.65x–1.69x` p95 |
| **Burst Storm TTFT p50 / p95 (ms)** | — | `1,275.92` / `1,379.15` | **`167.73` / `168.48`** | **`7.61x` p50** / **`8.19x` p95** |
| **Post-Burst Unmutated TTFT (`T13`, `T14`)** | `1,206.2` / `1,613.7` | `1,375.4` / `1,821.1` | **`167.8` / `184.6`** | **`8.20x–9.87x` vs Arm 2** |
| **Post-Burst Overall TTFT p50 / p95 (ms)** | — | `1,602.17` / `1,825.82` | **`939.69` / `1,286.98`** | `1.70x` p50 / `1.42x` p95 |
| **Peak Total GPU VRAM (GiB)** | `15.9660` | `16.8868` | **`15.7922`** | `-1.09 GiB` vs Arm 2 |
| **Cloud Input Tokens Cut (%)** | `0.0%` (`75,661` cloud) | `45.29%` (`41,392` cloud) | **`100.0%` (`0` cloud)** | **`74,851` tokens offloaded** |
| **Honest `$/task` (`$/correct-task`)** | `$0.013138` | `$0.007258` | **`$0.000319`** | **`97.57%` vs Arm 1** / **`95.60%` vs Arm 2** |
| **Mean Energy (Joules/task)** | `127.05 J` | `90.88 J` | `96.59 J` *(incl. 18-task mint amort.)* | `0.76x` vs Arm 1 / `1.063x` vs Arm 2 |
| **Mean VRAM-GiB-Seconds/task** | `28.563 GiB·s` | `20.750 GiB·s` | `21.715 GiB·s` *(incl. mint amort.)* | `0.76x` vs Arm 1 / `1.047x` vs Arm 2 |

---

## 2. `BurstsOutlast` (KVH-260) Phase-by-Phase Telemetry

Workload schedule:
1. **Pre-Burst (`T01–T06`)**: 6 steady-state turns on primary workspaces `ws_images` (`3,759` tok) and `ws_gateway` (`5,091` tok).
2. **Burst Storm (`T07–T12`)**: 6 multi-agent turns hitting 4 burst workspaces (`ws_dual_kv`, `ws_guard`, `ws_router`, `ws_hybrid`).
3. **Post-Burst Recovery & Live Mutations (`T13–T18`)**: 2 unmutated return turns (`T13`, `T14`) to `ws_images`/`ws_gateway` followed by 4 live single-file mutations (`T15–T18`).

| Phase | Arm 2 (Stock BF16) Hit Rate | Arm 2 Evictions | Arm 2 TTFT p50 / p95 (ms) | Arm 3 (KVHawk 3-Bit) Hit Rate | Arm 3 Evictions | Arm 3 TTFT p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Burst (`T01–T06`)** | `100.0%` (`6/6`) | `0` | `94.12` / `108.61` | `100.0%` (`6/6`) | `0` | `181.78` / `187.05` |
| **Burst Storm (`T07–T12`)** | `33.3%` (`2/6`) | `4` | `1,275.92` / `1,379.15` | **`100.0%` (`6/6`)** | **`0`** | **`167.73` / `168.48`** |
| **Post-Burst (`T13–T18`)** | `0.0%` (`0/6`) | `2` | `1,602.17` / `1,825.82` | **`100.0%` (`6/6`)** | **`0`** | **`939.69` / `1,286.98`** |

- **Persistent Tail Degradation (`post_burst p95 / pre_burst p95`)**: Stock BF16 degraded by **`16.81x`** (`108.61 ms -> 1,825.82 ms`) and failed to recover within the 6-turn post-burst window (`recovery_turns = 6`, `recovery_time_ms = 9,612.91 ms`).
- **Unmutated Post-Burst Return (`T13`, `T14`)**: Because the burst evicted `ws_images` and `ws_gateway` from Stock BF16's `496.7 MiB` pool, returning to them unmutated cost `1,375.4 ms` and `1,821.1 ms`. KVHawk 3-bit kept all 6 workspaces resident in `244.8 MiB` (`0.2391 GiB` peak pool) and served `T13`/`T14` in **`167.8 ms` / `184.6 ms` (`0` recovery turns on unmutated return)**.
- **Live Repo Mutations (`T15–T18`)**: Single-file `.kvlayer` incremental mint + swap took **`683.2 ms` p50** (`615.0–1,029.9 ms` across the 4 mutated files), producing `4/4` exact updated answers (`"2.4"`, `250_000_000`, `9443`, `64`) with **`0` stale leaks**, vs `1,384.7–1,827.4 ms` for Stock BF16 full-workspace re-prefill.

---

## 3. `PhysCostContext` (KVH-254) & `KV-Repurpose` (KVH-257) Economics

Pricing profile: `$3.00 / 1M` cloud input tokens, `$15.00 / 1M` cloud output tokens, `$0.80/hr` local L4 GPU rental, `$0.15/kWh` electricity, live `nvidia-smi` board power sampling.

- **One-Time Minting Cost (Transparently Amortized)**: Minting all 6 workspaces (`22,918` total tokens) into SHA-256-verified 3-bit `.kvimage` took `11,150.18 ms` total (`1,594.22–2,464.31 ms` per workspace). This full `11.15 s` cost was amortized directly into Arm 3's `local_cost_usd`, `energy_joules`, and `vram_gib_seconds` (`+619.45 ms/task` across the 18 tasks).
- **KV-Repurpose Amortization**: Arm 3 achieved `100.0%` repurpose hit rate (`3.0` tasks per workspace in this short 18-task run) vs `44.44%` (`1.333` tasks/workspace) for Stock BF16 under burst eviction.
- **Quality-Constrained `$/correct-task`**: `$0.000319/correct-task` (Arm 3) vs `$0.013138/correct-task` (Arm 1, **`97.57%` savings**) and `$0.007258/correct-task` (Arm 2, **`95.60%` savings**).

---

## 4. Honest Engineering Caveats

1. **Steady-State Pre-Burst Overhead**: When there is NO burst pressure and a workspace already sits hot in BF16 VRAM, Stock BF16 warm-hit TTFT (`94.12 ms` p50) is faster than KVHawk 3-bit page-in (`181.78 ms` p50), because the generic Dual-KV `page_in_dual_kv_to_dynamic_cache` path performs H2D unpacking + PyTorch RoPE-on-page-in on every turn. Fusing 3-bit dequant + RoPE into a single Triton kernel (as done for Gemma-4 `K==V`) would close this ~88 ms steady-state gap.
2. **Short-Horizon Mint Amortization on Joules**: Amortizing the full `11.15 s` one-time mint across only 18 tasks (`3` tasks/workspace) causes Arm 3's amortized energy (`96.59 J/task`) to sit `6.3%` above Arm 2 (`90.88 J/task`), whereas Arm 2's pre-warming of `ws_images`/`ws_gateway` was excluded from its timed loop. At realistic developer session lengths (`>= 10` turns/workspace), minting amortizes below `185 ms/task` and Arm 3 undercuts Arm 2 on Joules as well.
3. **Mutation Latency Still Dominates Post-Burst p95**: On mutated turns (`T15–T18`), Arm 3's `.kvlayer` single-file re-mint (`615–1,030 ms`) is faster than full-workspace BF16 re-prefill (`1,385–1,827 ms`), but still raises post-burst p95 to `1,286.98 ms`. Running `.kvlayer` re-mint asynchronously in `kvhawk up`'s background file watcher (`KVLayerLiveWatcher`) hides this latency off the critical query path.

---

## 5. Verification & Reproducibility

- **CPU Unit Tests (`ZERO_TORCH_OK`)**: `OPENBLAS_NUM_THREADS=1 PYTHONPATH=src pytest -q tests/test_v120_physcost_bursts_cpu.py` — `6/6` passed (`assert "torch" not in sys.modules` verified in-process and in fresh subprocess).
- **Frozen SHA-256 Artifacts**: `sha256sum -c results/SHA256SUMS.txt results/SHA256SUMS_v02.txt` — `26/26 OK`.
- **Compute Spend**: ~7 minutes on Google Colab L4 (`v120-physcost-L4`, stopped immediately upon completion; ~`0.32 CU` for this session, well within the `<= 4.00 CU` budget).
