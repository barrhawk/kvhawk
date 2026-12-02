# KVHawk v0.9.0 Track 1 — Live `vLLM 0.34.0` Paged 3-Bit Offload/Reload Receipt

- **Timestamp (UTC):** `2026-12-02T22:03:13Z`
- **Mode:** `live_gpu`
- **GPU:** `NVIDIA L4` (`22.03 GiB`)
- **vLLM Version:** `0.34.0`
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct`
- **Workload:** Real `16,384`-token `kvhawk` repo (`8` files x `2,048` tok), `12`-turn developer session (mutations on turns `[3, 6, 9, 12]`, forced HBM evictions on turns `[5, 8, 11]`).

## Single-Column Head-to-Head Results (Same GPU & Workload)

| Metric | Arm A: Stock `vLLM 0.34.0` (Volatile HBM) | Arm B: `vLLM 0.34.0` + `KVHawkVLLMConnectorV1` (Paged 3-Bit Offload) |
| :--- | ---: | ---: |
| **Cold TTFT (ms)** | `5020.14` | `6251.48` |
| **Warm HBM-Hit TTFT p50 / p95 (ms)** | `131.06` / `158.12` | `172.69` / `192.54` |
| **Post-Mutation TTFT p50 / p95 (ms)** | `3707.50` / `4544.18` | `3903.89` / `4740.61` |
| **Post-Eviction TTFT p50 / p95 (ms)** | `5103.42` / `5139.81` | **`352.08`** / `357.40` |
| **Steady-State Decode (tok/s, p50)** | `16.69` | **`16.63`** (`99.6%` of Stock) |
| **Steady-State TPOT (ms/tok, p50)** | `59.937` | `60.115` |
| **Active GPU KV HBM @ 16K (MiB)** | `896.00` | `896.00` |
| **Offloaded Host 3-Bit KV @ 16K (MiB)** | `N/A` (evicted) | **`175.00`** (`4.72x` vs BF16) |
| **Grounded Accuracy** | `12/12` | **`12/12`** |
| **Stale Leaks** | `0` | **`0`** |
| **BlockJack Tamper Catch** | `N/A` | `1024/1024` (`100.00%`) |

## Key Deltas & Live Worker Telemetry

- **Post-Eviction TTFT Speedup (Arm B vs Arm A):** **`14.50x`** (`352.08 ms` vs `5103.42 ms`).
- **Host-RAM 3-Bit Compression vs BF16:** **`4.72x`** (`175.00 MiB` vs `896.00 MiB` @ 16K).
- **Live Paged Offload/Reload Counters:** saved=`968` blocks, reloaded=`768` blocks, BlockJack verified live loads=`768` (faulted=`0`).
- **Arm B Connector Mode:** `vllm_v1_paged_3bit_offload_reload` — KVHawkVLLMConnectorV1 loaded directly inside real vLLM 0.34.0 via KVTransferConfig with real async layer-pipelined 3-bit WHT+Lloyd-Max paged offload to pinned host RAM, BlockJack SipHash-2-4 MAC verification, and H2D dequant reload on HBM eviction.

## Honest Caveats

- Both arms ran sequentially on the exact same NVIDIA L4 (22.03 GiB) with vLLM 0.34.0 and identical 12-turn 16,384-token Qwen2.5-Coder-7B-Instruct prompts.
- Arm B executes real KVConnectorBase_V1 paged 3-bit WHT+Lloyd-Max offload to pinned host RAM during prefill and async layer-pipelined H2D dequant reload directly into vLLM's BF16 paged KV cache on HBM eviction.
- Active GPU KV HBM remains BF16 (896.00 MiB @ 16K) inside vLLM's FlashAttention-2 paged cache while offloaded host-RAM KV is compressed 5.12x to 175.00 MiB @ 16K.
- Reload latency measures pinned host DRAM -> GPU H2D + WHT 3-bit dequant; cold NVMe disk reads would add ~25-45 ms on a 5-7 GB/s Gen4 NVMe drive.
