# KVHawk v1.2.0 Pre-Freeze Hot-Path Hardening & Live `KVH-027` Attention Wiring Report

- **Schema:** `kvhawk.v120.connector_hardening_kvh027_live/v1`
- **Hardware:** `NVIDIA L4` (`torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, `transformers 5.23.0`)
- **Total Live GPU Wall Time:** `102.13 s` (~`0.11 CU`, strictly `<= 2.50 CU`, ZERO Modal)
- **Raw JSON Receipt:** [`results/v120_connector_kvh027_live_report.json`](v120_connector_kvh027_live_report.json)

---

## Objective 1: All 6 `src/kvhawk/vllm_connector.py` Hot-Path Bugs Nuked

| Bug # | Defect Eliminated | Engineering Fix |
| :--- | :--- | :--- |
| **#1 (Correctness)** | Modulo slot overwrite race (`idx % 4`) & unpinned `bytearray` dead-copy staging in `_stage_and_load_layer` | Bound staging strictly to `CompletionOwnedTransferBank.acquire_slot()`, unified `B_0..B_3` VRAM (saving 32 MiB), consumed `slot.device_buf` directly on GPU (`_dequantize_kv_3bit_g128_gpu`), and re-recorded `slot.event` after GPU consumption. |
| **#5 (Latency)** | Synchronous disk JSON write (`_flush_telemetry()`) in `_start_paged_load_kv` and `wait_for_save` | Removed `_flush_telemetry()` from all serving hot paths; kept telemetry strictly in-memory (`_refresh_telemetry_in_memory()`); disk persistence only on explicit `flush_telemetry()` / `shutdown()`. |
| **#4 (Latency)** | Blanket `cur_stream.wait_stream(self._cuda_stream)` barrier killing layer pipelining | Replaced with pre-allocated per-layer CUDA events (`_layer_ready_events[layer_idx]` / `[layer_name]`) waited on strictly per-layer in `wait_for_layer_load()`. |
| **#3 (Alloc Churn)** | Per-layer `torch.empty` churn (`p_dev`/`r_dev`/`m_dev`) across 28 layers when `1 < len(runs) <= 16` | Pooled reusable GPU scratch slabs (`_get_dev_scratch_slab`, `_get_dev_sink_scratch`) grown once and sliced per step. |
| **#6 (Alloc Churn)** | Hot-path `cudaHostAlloc` (`pin_memory=True`) per sink block in `_save_paged_kv_layer` | Pre-allocated per-layer pinned host sink slab pool (`_alloc_host_sink_slot`). |
| **#2 (Alloc & Stall)** | Unpinned CPU `index_select` fallback (`len(runs) > 16` load) & sync `non_blocking=False` D2H stalls (`len(runs) > 16` save) | Completion-owned 4-slot pinned host gather ring (`_acquire_host_gather_slot`) on load; 100% async `non_blocking=True` pinned D2H (+ deferred scatter for `> 64` runs) on save. |

### Proof A: Live 28-Layer CUDA Before vs After (`NVIDIA L4`, 64 Blocks + Sink)

| Scenario | Metric | BEFORE (`badcf98`) | AFTER (Hardened) | Delta / Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Fragmented (`32` runs `> 16`)** | 28L Reload Total (`ms` p50) | `24.319` | **`20.863`** | **`1.17x`** |
| **Fragmented (`32` runs `> 16`)** | Layer-0 Ready (`ms` p50) | `24.046` | **`20.614`** | **`1.17x`** |
| **Fragmented (`32` runs `> 16`)** | 28L Save Total (`ms` p50) | `36.585` | **`33.990`** | **`1.08x`** |
| **Fragmented (`32` runs `> 16`)** | CUDA Alloc Delta (Load) | `645` | **`506`** | **`-21.6%`** |
| **Fragmented (`32` runs `> 16`)** | Hot-Path Disk Writes (Load + Save) | `10` (`5 + 5`) | **`0` (`0 + 0`)** | **`-100%`** |
| **Medium (`8` runs)** | 28L Reload Total (`ms` p50) | `29.803` | **`27.410`** | **`1.09x`** |
| **Medium (`8` runs)** | CUDA Alloc Delta (Load) | `645` | **`506`** | **`-21.6%`** |
| **Medium (`8` runs)** | Hot-Path Disk Writes (Load + Save) | `10` (`5 + 5`) | **`0` (`0 + 0`)** | **`-100%`** |
| **Legacy `.kvimage` (12L > 4 slots)** | 12L Stage + Dequant (`ms`) | `10.094` | **`9.196`** | **`1.10x`** (`cos = 0.983047`) |

---

## Objective 2: Live Wired `KVH-027` Direct Quantized Attention (`src/kvhawk/live_kvh027_attention.py`)

- **Strict `ZERO_TORCH_OK`:** Verified `assert "torch" not in sys.modules` at module import.
- **Zero Reallocation Churn:** `KVH027LayerKVBuffer` pre-allocates native packed KVH-027 buffers (`alloc_count == 1` across decode appends) and `KVH027DynamicCache` splices directly into HuggingFace `ALL_ATTENTION_FUNCTIONS["kvh027"]` (`patch_hf_model_kvh027`) with ZERO full-cache BF16 materialization.

### Proof B1: Full-Model Attention Decode Latency & Parity (`NVIDIA L4`, `16K–32K`)

| Geometry | BF16 SDPA (`ms`) | 3-Bit Deq+SDPA (`ms`) | 4-Bit Deq+SDPA (`ms`) | **KVH-027 3-Bit (`ms`)** | **KVH-027 4-Bit (`ms`)** | KVH-027 vs BF16 | KVH-027 vs Deq+SDPA | Cosine vs Deq+SDPA | Resident KV (`MiB`: BF16 / 4b / 3b) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-7B 28L @ 16K` (`D=128`) | `2.236` | `121.612` | `73.629` | **`6.595`** | **`6.853`** | `0.34x` / `0.33x` | **`18.44x` / `10.74x`** | `0.999995` / `0.999995` | `896` / `231` / `175` |
| `Qwen2.5-7B 28L @ 32K` (`D=128`) | `8.487` | `271.968` | `201.751` | **`8.028`** | **`6.896`** | **`1.06x` / `1.23x`** | **`33.88x` / `29.26x`** | `0.999992` / `0.999994` | `1792` / `462` / `350` |
| `Gemma-4 NoPE 16L @ 16K` (`D=512`) | `22.675` | `171.500` | `131.940` | **`4.636`** | **`4.014`** | **`4.89x` / `5.65x`** | **`36.99x` / `32.87x`** | `0.999999` / `0.999999` | `1024` / `258` / `194` |
| `Gemma-4 NoPE 16L @ 32K` (`D=512`) | `44.474` | `346.907` | `269.214` | **`6.414`** | **`5.203`** | **`6.93x` / `8.55x`** | **`54.08x` / `51.74x`** | `0.999993` / `0.999995` | `2048` / `516` / `388` |

### Proof B2: Real `Qwen/Qwen2.5-Coder-7B-Instruct` Live 16K End-to-End Decode (`NVIDIA L4`, `16,343` Context Tokens, `16` Greedy Steps)

| Decode Arm | `ms/step` (p50) | `tok/s` | Speedup vs Deq+SDPA | Resident KV (`MiB`) | First-Step Logit Cosine vs BF16 | Greedy Match | Exact Needle Retrieval (`HYPERION_V120_FREEZE`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Native BF16 SDPA (`DynamicCache`)** | `66.924` | `14.94` | `2.89x` | `894.63` (`1.00x`) | `1.000000` | `16/16` (`100%`) | PASS (`HYPERION_V120_FREEZE'`) |
| **Old 3-Bit Dequant→BF16 + SDPA** | `193.415` | `5.17` | `1.00x` | `174.73` (`5.12x`) | — | — | `+126.491 ms` dequant stall per step |
| **Live Wired `KVH-027` 4-Bit (`raw`, `448` dispatches)** | **`63.274`** | **`15.80`** | **`3.06x`** (**`1.06x` vs BF16!**) | **`230.65` (`3.88x`)** | **`0.988522`** | **`14/16` (`87.5%`)** | **PASS (`HYPERION_V120_FREEZE'`)** |

> **Key Takeaway:** Live-wired `KVH-027` 4-bit eliminates **100% of the `+126.49 ms/step` dequant-before-SDPA penalty**, runs **`1.06x` faster end-to-end than Native BF16 SDPA** (`63.274 ms/step` vs `66.924 ms/step`) while cutting resident 16K KV VRAM by **`3.88x`** (`894.63 MiB → 230.65 MiB`), and preserves exact needle retrieval (`HYPERION_V120_FREEZE`, `14/16` greedy match) on real `Qwen/Qwen2.5-Coder-7B-Instruct`.
