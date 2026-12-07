# KVHawk v1.2.0 — `KVH-296` (`Range` Physical-Stripe Transfer Banks) & `KVH-297` (`RequestOrderPIC` Contiguous-Span Order-Invariance Lock)

**Hardware:** Google Colab `NVIDIA L4` (`22.03 GiB` VRAM, PyTorch `2.14.1+cu130`)  
**Compute Spent:** `~0.23 CU` for `v120-range-orderpic` L4 (~5 min @ 2.73 CU/hr; cap `<= 2.50 CU`, ZERO Modal)  
**Receipt JSON:** `results/v120_range_orderpic_report.json`  
**Control Plane:** Strict `ZERO_TORCH_OK` (`assert "torch" not in sys.modules`)  
**SHA-256 Pinned Artifacts:** `26/26 OK` (`results/SHA256SUMS.txt` + `results/SHA256SUMS_v02.txt`; `src/kvhawk/stage25_flat_nvme_kv.py` untouched)

---

## 1. Proof A — `KVH-296` (`Range`) 32x Object-Count Surge on Live Disk -> Pinned-Host -> GPU DMA

**Workload:** Restore an identical **`1,536 MiB` (`1.611 GB`)** 3-bit KV payload across a **`32x`** logical object-count surge (`192` -> `1,536` -> `6,144` logical `.kvlayer` blocks of `8 MiB`, `1 MiB`, and `256 KiB` respectively) from local SSD/NVMe into pre-allocated GPU VRAM.
- **Arm 1 (Naive):** 1 file per logical `.kvlayer` object + per-object unpinned host tensor + per-object H2D `cudaMemcpy`.
- **Arm 2 (KVHawk `Range`):** `PhysicalStripeStore` (`16 MiB` fixed contiguous physical stripes, `96` physical ops regardless of logical object count, zero-copy `os.preadv` directly into pinned host buffer) + `CompletionOwnedTransferBank` (`4 x 16 MiB` pre-allocated pinned-host + GPU slots, each owning its `torch.cuda.Event`).

| Logical Objects | Surge | Object Size | Arm 1 Naive Total (ms) | Arm 1 H2D (ms) | Arm 1 GB/s | Arm 2 Range Total (ms) | Arm 2 DMA (ms) | Arm 2 GB/s | Physical Ops | Coalescing | Speedup (Total) | Speedup (GPU DMA) | Bank Allocs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **192** | 1x | 8,192 KiB | 948.58 | 600.30 | 1.698 | **389.83** | **13.61** | **4.132** | 96 | 2.0x | **2.43x** | **44.1x** | 4 |
| **1,536** | 8x | 1,024 KiB | 977.69 | 682.06 | 1.647 | **392.10** | **12.80** | **4.108** | 96 | 16.0x | **2.49x** | **53.3x** | 4 |
| **6,144** | **32x** | 256 KiB | **1,195.67** | **794.95** | **1.347** | **396.33** | **12.44** | **4.064** | **96** | **64.0x** | **3.02x** | **63.9x** | **4** |

### Key Findings (`KVH-296`)
1. **Flat Latency Under 32x Object Surge:** Naive per-object restore inflates by **`+26.0%`** (`948.58 ms -> 1,195.67 ms`) as logical object count surges `32x`. KVHawk `Range` stays completely flat at **`1.017x`** (`389.83 ms -> 396.33 ms`, **`4.064 GB/s`**) because physical I/O and DMA remain pinned to `96` fixed `16 MiB` stripe transactions (`64.0x` coalescing at `6,144` objects).
2. **Zero Per-Object Allocations:** `CompletionOwnedTransferBank` executed `1,148` slot reuses across all runs with **`4` total allocations** (zero per-object `cudaMalloc` or host-page pinning).
3. **Live Bottleneck Fix (`os.pread` -> zero-copy `os.preadv`):** The initial `os.pread` + `copy_from_host_bytes` implementation spent `678.83 ms` on host I/O (`713.06 ms` total, `2.259 GB/s`) due to an extra 16 MiB Python `bytes` allocation and host-to-host memcpy into pinned memory. Switching `PhysicalStripeStore.read_extent_into_buffer` to zero-copy `os.preadv` directly into `slot._host_np_view` slashed Range restore latency from **`713.06 ms -> 396.33 ms`** (**`1.80x` faster**, lifting end-to-end throughput from `2.26 GB/s -> 4.06 GB/s` and speedup at `6,144` objects from `1.69x -> 3.02x`).

---

## 2. Proof B — `KVH-297` (`RequestOrderPIC`) Live LLM Order-Drift Shootout

**Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (`bf16` on NVIDIA L4)  
**Workload:** `12` multi-file coding queries over a mounted 8-file Python repository (`1,130` prefix tokens) evaluated across `4` distinct request-order permutations (`48` live LLM evals per arm, `96` total evals, greedy decoding).

| Arm | Order Drift % | Drifted Queries | Mean Accuracy | Per-Permutation Accuracy | Base `.kvimage` Mutated? | Canonical Plan Digest Invariant? |
|---|---:|---:|---:|---|---|---|
| **Arm 1:** Scattered Top-k In-Place Seam Repair | **16.67%** | `2 / 12` (`q04`, `q09`) | 97.92% | `[100.0%, 100.0%, 100.0%, 91.67%]` | **YES (`True`)** | N/A |
| **Arm 2:** **KVHawk Immutable `.kvimage` + Contiguous-Span `.kvlayer`** | **0.0%** | **`0 / 12`** | **100.0%** | **`[100.0%, 100.0%, 100.0%, 100.0%]`** | **NO (`False`)** | **YES (`True`)** |

### Key Findings (`KVH-297`)
- Scattered token-level in-place patching mutates shared KV slots across requests, causing `16.67%` cross-request-order answer drift even on a clean 8-file repo (`q04` and `q09` diverged depending on which requests arrived earlier in the permutation, dropping permutation 4 accuracy to `91.67%`).
- `ContiguousSpanRepairPlanner` over a strictly immutable `.kvimage` base (`fdba44db796438dff647169a73c39b8d`) eliminates cross-request mutation completely, locking order drift to **`0.0%`** and accuracy to **`100.0%`** across all 48 evaluations.

---

## 3. Bonus Systems Bottleneck Audit (`src/kvhawk/vllm_connector.py` & DMA Scheduling)

Inspecting `src/kvhawk/vllm_connector.py` surfaced **6 concrete hot-path bottlenecks** that remain in the legacy connector paths and should be prioritized for v1.2.1:

1. **Dead-Copy Staging + Unpinned Host Allocation in `_stage_and_load_layer` (`vllm_connector.py:1872-1897`):**
   - Copies `payload` into an **unpinned** `bytearray(payload[:chunk_n])`, launches async H2D into `self._staging_buffers[slot_idx]`, and then **never reads `self._staging_buffers[slot_idx]`** — immediately running CPU NumPy `dequantize_kv_3bit_g128_np` and a synchronous unpinned `k_dst.copy_(torch.from_numpy(...).to(device=dev))` on the default stream.
   - Furthermore, `slot_idx = idx % NUM_STAGING_BUFFERS` (`line 1817`) overwrites rotating slots without waiting on the prior owner's CUDA event (race condition when `> 4` layers are in flight). `CompletionOwnedTransferBank` (now hooked in `register_kv_caches`) fixes both.
2. **Unpinned Gather Fallback When `len(runs) > 16` in `_start_paged_load_kv` (`vllm_connector.py:1644, 1708-1711`):**
   - When fragmented block mappings exceed 16 contiguous runs (common under 32x object surges), `h_packed.index_select(0, cpu_idx_t).to(dev, non_blocking=True)` allocates a fresh **unpinned** CPU tensor per layer, serializing DMA.
3. **Per-Layer `torch.empty` Allocator Churn in `_start_paged_load_kv` (`vllm_connector.py:1685-1700`):**
   - When `1 < len(runs) <= 16`, allocates fresh `p_dev`, `r_dev`, `m_dev` GPU tensors and issues `3 * len(runs)` separate H2D copies per layer instead of reusing `CompletionOwnedTransferBank` slots.
4. **Full-Stream Stall Defeating Layer Pipelining (`vllm_connector.py:1736`):**
   - `cur_stream.wait_stream(self._cuda_stream)` forces the compute stream to wait for **all** layers' H2D + dequant to finish before Layer 0 attention starts, nullifying per-layer `wait_for_layer_load(layer_name)` overlap.
5. **Synchronous Disk Telemetry Write in Hot Path (`vllm_connector.py:1763, 2182`):**
   - `self._flush_telemetry()` executes `tmp_path.write_text(...)` + `tmp_path.replace(...)` on **every single load step and save step**. Should be rate-limited or moved to a background thread / `shutdown()`.
6. **Hot-Path `cudaHostAlloc` + Synchronous D2H Stall in `_save_paged_kv_layer` (`vllm_connector.py:2006, 2044-2050`):**
   - Line `2006` allocates a fresh `pin_memory=True` tensor per sink block per layer (`cudaHostAlloc` in the forward pass).
   - Line `2044` calls `packed_gpu.to("cpu", non_blocking=False)` **synchronously per layer** when `len(runs) > 16`, stalling the entire GPU pipeline.

---

## 4. Verification Summary

- **CPU Unit Tests (`ZERO_TORCH_OK`):** `18 passed` (`tests/test_v120_range_orderpic_cpu.py`, `tests/test_v084_connector_cpu.py`, `tests/test_v090_vllm_paged_offload_cpu.py`).
- **SHA-256 Pinned Checksums:** `26/26 OK` (`results/SHA256SUMS.txt` + `results/SHA256SUMS_v02.txt`).
- **Colab Cleanup:** Session `v120-range-orderpic` stopped cleanly; sibling session `v120-swebench` untouched.
