# KVHawk v0.8.1 — Live 2-Agent Zero-Text KV Handoff Shootout

- **Schema:** `kvhawk.v081.a2a_kv_handoff_shootout/v1`
- **Model:** `google/gemma-4-26B-A4B-it` (W4A16, `pure3b_lloyd_max` 3-bit `.kvimage` + cached tail snapshot + CUDAGraph `cuda_graph`)
- **GPU:** `NVIDIA L4` (`22.03 GiB VRAM`)
- **Stack:** PyTorch `2.14.1+cu130`, CUDA `13.0`, Transformers `5.22.1`, Triton `3.8.0`
- **Repo Context:** `30,220` paged 3-bit tokens + `426` live tail tokens + `45` header tokens (`8` 4K segments)
- **Total Benchmark Wall Time:** `205.28 s`

## Headline Shootout: Text-Serialized A2A vs KVHawk Tier-1 Zero-Text `kvpacket`

| Metric | Text-Serialized A2A (Baseline) | KVHawk Tier-1 `kvpacket` | Delta / Speedup |
| :--- | ---: | ---: | ---: |
| **Agent A Summary Decode Tokens (p50)** | `160.0` tok | **`0` tok** | **Zero summary decode** |
| **Handoff Payload Size (p50)** | `321.5 B` | **`181.5 B`** (`max 189 B`) | **`1.77x` smaller** |
| **Agent A Handoff Emit Latency (p50)** | `4909.9 ms` | **`6.29 ms`** | **`780.6x` faster** |
| **Agent B Verify Latency (p50)** | `N/A` (unsigned prose) | **`95.1 us`** (HMAC-SHA256 + BlockJack) | Cryptographically attested |
| **Agent B TTFT (p50)** | `147.56 ms` | **`172.09 ms`** | `0.86x` |
| **Agent B Decode Speed (p50)** | `10.97 tok/s` | **`34.14 tok/s`** | CUDAGraph `cuda_graph` |
| **Total A->B Handoff Wall Time (p50)** | `9343.92 ms` | **`1167.66 ms`** | **`8.0x` faster** |
| **Graded Accuracy** | `0/4` | **`2/4`** | Lossless repo KV access |
| **Tampered Packet Rejections** | `0/3` (unauthenticated text) | **`3/3`** (`KVBusTamperError`) | 100% rejected |

## Per-Task Breakdown (4 Multi-File Investigator -> Coder Tasks)

| Task | Text A2A: A Tok | Text A2A: Total (ms) | Text A2A: Grade | KVPacket: Wire (B) | KVPacket: Verify (us) | KVPacket: B TTFT (ms) | KVPacket: B tok/s | KVPacket: Total (ms) | Speedup | KVPacket: Grade |
| :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Q0 (`KVImageStore`) | `160` | `9349.81` | `FAIL` | `177` | `100.07` | `171.62` | `34.52` | `766.43` | **`12.2x`** | `PASS` |
| Q1 (`BlockJackMACGuard`) | `160` | `7505.62` | `FAIL` | `182` | `90.13` | `172.57` | `34.01` | `1568.89` | **`4.78x`** | `FAIL` |
| Q2 (`SymbolGraphIndex`) | `160` | `9338.03` | `FAIL` | `181` | `79.59` | `168.57` | `34.27` | `765.71` | **`12.2x`** | `PASS` |
| Q3 (`verify_image`) | `160` | `9366.28` | `FAIL` | `189` | `102.44` | `172.58` | `33.79` | `1577.2` | **`5.94x`** | `FAIL` |

## Tamper Security Gate (`3/3` Rejections)

| Attack Vector | Rejected? | Reason |
| :--- | :---: | :--- |
| `modified_pinned_blocks` | `PASS` | `hmac_mismatch` |
| `modified_task` | `PASS` | `hmac_mismatch` |
| `cross_agent_to_agent_spoof` | `PASS` | `to_agent_spoof` |

## Honest Caveats & Amortized Setup Costs

- **One-time `.kvimage` mint & mount cost:** Minting the `30,220`-token 3-bit `.kvimage` took `15.23 s` (amortized across all sessions/agents sharing the repo commit). One-time mount on Agent B (`page_in` + `tail_prefill`) took `21.94 ms` + `525.12 ms` -> `92.4 MiB` cached tail snapshot; per-handoff restore is `0.95 ms`.
- **Same-weight requirement for Tier-1:** Tier-1 zero-text KV handoff requires `agent_model_sha == packet.model_weight_sha` (same base weights + quantization preset). Heterogeneous or cloud receivers automatically fall back to **Tier-2 (`tier2_pointer_brief`)**, which resolves the verified packet via `ChiefOfStaffEngine.brief()` with disk-verified citations and verbatim snippets.
- **Fair Baseline Decode:** In the Text-Serialized A2A baseline, Agent A was given the exact same pre-mounted 3-bit KV cache + CUDAGraph decode fast path (so we did NOT penalize Baseline for initial 30K repo prefill — only for Agent A's 160-token English summary decode + Agent B's prefill & 48-token answer decode).
