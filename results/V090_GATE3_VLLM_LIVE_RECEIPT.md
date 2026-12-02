# KVHawk v0.9.0 Gate 3 — Live `vLLM` vs `KVHawk` Mutable-Repo Benchmark Receipt

- **Timestamp (UTC):** `2026-12-02T03:19:58Z`
- **Mode:** `live_gpu`
- **GPU:** `NVIDIA A100-SXM4-40GB` (`39.49 GiB`)
- **vLLM Version:** `0.34.0`
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct`
- **Workload:** Real `16,384`-token `kvhawk` repo (`8` files x `2,048` tok), `12`-turn developer session (mutations on turns `[3, 6, 9, 12]`, forced HBM evictions on turns `[5, 8, 11]`).

## Apples-to-Apples Head-to-Head Results (Same GPU & Workload)

| Metric | Arm A: Stock `vLLM` (Volatile HBM) | Arm B: `vLLM` + `KVHawkVLLMConnectorV1` | Arm C: `KVHawk` Native 3-Bit (`CoWKVTree` + `uint32` + CUDAGraph) |
| :--- | ---: | ---: | ---: |
| **Cold TTFT (ms)** | `1302.61` | `1320.77` | `12591.22` |
| **Warm HBM-Hit TTFT p50 / p95 (ms)** | `49.99` / `53.04` | `48.86` / `49.28` | `825.97` / `830.48` |
| **Post-Mutation TTFT p50 / p95 (ms)** | `962.75` / `1149.35` | `965.73` / `1152.83` | `1953.88` / `2300.33` |
| **Post-Eviction TTFT p50 / p95 (ms)** | `1288.75` / `1291.76` | `1291.73` / `1294.34` | `851.67` / `852.47` |
| **Steady-State Decode (tok/s, p50)** | `78.24` | `75.89` | `43.66` |
| **Steady-State TPOT (ms/tok, p50)** | `12.782` | `13.178` | `22.905` |
| **Active KV HBM @ 16K (MiB)** | `896.00` | `896.00` | `175.00` (`5.12x` smaller) |
| **Grounded Accuracy** | `12/12` | `12/12` | `11/12` |
| **Stale Leaks** | `0` | `0` | `0` |
| **BlockJack Tamper Catch** | `N/A` | `1024/1024` (`100.00%`) | `SipHash-2-4 CoW Page Table` |

## Key Deltas & Fidelity

- **Post-Mutation TTFT Speedup (Arm C vs Arm A):** `0.49x` (`1953.88 ms` vs `962.75 ms`; 1-file re-mint p50 = `1135.25 ms`).
- **Post-Eviction TTFT Speedup (Arm C vs Arm A):** `1.51x` (`851.67 ms` vs `1288.75 ms`; `175 MiB` H2D reload p50 = `28.42 ms`).
- **KV HBM Compression (Arm C vs Arm A):** `5.12x` (`175.00 MiB` vs `896.00 MiB`).
- **Arm C Fidelity vs BF16 (16K Turn 12):** cosine = `0.993744`, KL/FCD = `0.023165`, top-1 match = `True`.
- **Arm B Connector Mode:** `vllm_v1_native_kv_transfer_config` — KVHawkVLLMConnectorV1 loaded directly inside real vLLM v1 via KVTransferConfig(kv_connector='KVHawkVLLMConnectorV1', kv_connector_module_path='kvhawk.vllm_connector').

## Honest Caveats

- All 3 arms ran sequentially on the exact same NVIDIA A100-SXM4-40GB (39.49 GiB) with vLLM 0.34.0 and identical 12-turn 16,384-token Qwen2.5-Coder-7B-Instruct prompts.
- Arm A & Arm B run inside vLLM v1 (BF16 paged KV, 896.0 MiB active KV @ 16K); Arm C runs HF Transformers + KVHawk v2 uint32 Fused Split-K Dual-KV + CUDAGraph (175.0 MiB active KV @ 16K).
- Arm C incremental 1-file re-mint isolates each 2,048-token file segment under independent segment-RoPE + header attention, matching the CoWKVTree architecture; downstream segments are NOT re-prefilled.
- Arm C post-eviction recovery reloads the 175.0 MiB 3-bit segments from pinned host DRAM after zeroing GPU KV HBM; NVMe disk read latency would add ~25-45 ms on a 5-7 GB/s Gen4 NVMe drive.
- Arm B connector integration mode: vllm_v1_native_kv_transfer_config (KVHawkVLLMConnectorV1 loaded directly inside real vLLM v1 via KVTransferConfig(kv_connector='KVHawkVLLMConnectorV1', kv_connector_module_path='kvhawk.vllm_connector').).
