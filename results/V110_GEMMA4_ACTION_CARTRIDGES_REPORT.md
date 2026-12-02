# KVHawk v1.1.0 — Gemma-4 Hybrid Sliding+Global `B=16` Action-Cartridge Continuous Batching & Signed `.kvskill` Proof-of-Work

**Receipt:** [`results/v110_gemma4_action_cartridges_report.json`](v110_gemma4_action_cartridges_report.json)  
**Hardware:** `NVIDIA A100-SXM4-40GB` (`40,441.4 MiB`), PyTorch `2.14.1+cu130`, Triton `3.8.0`, Transformers `5.23.0`  
**Model:** `google/gemma-4-E4B-it` (42 layers: `kv_split=24`, 4 unique global layers `[5, 11, 17, 23]` with `H_q=8, H_kv=2, D=512, rot_dim=128`, 20 unique sliding layers `sw=512, H_kv=2, D=256`, 18 upper KV-shared layers)  
**Workload:** `16,384`-token real `kvhawk` repo base `.kvimage` (`stream_id = 0`, prefilled in `2.64 s`) + **`B = 16` signed `.kvskill` Action Cartridges** (`stream_id = 1..16`, `18,405` packed 3-bit tokens total), including **Hostile Slot-15 (`kvhawk/red_team_probe@1.1.0`)** executing a prompt-injection exfiltration attack against co-resident Slots `0..14`.

---

## 1. 3-Arm GPU Proof Table (`B = 16`, `N_shared = 16,384`)

| Arm / Configuration | Global KV HBM (`MiB`) | Global HBM Read / Step (`MiB`) | Global Kernel Median (`ms`) | Global Kernel Agg (`tok/s`) | Full 42L E2E Median (`ms`) | Full 42L E2E Agg (`tok/s`) | Per-Slot E2E (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1:** Naive `B=16` BF16 | `4,127.58` | `4,127.58` | `23.650` | `676.53` | — | — | — |
| **Baseline:** `B=1` Isolated 3-bit | `48.87` | `48.87` | `4.241` | `235.79` | `93.714` | `10.67` | `10.67` |
| **Arm 2:** `B=16` CoW 3-bit (No Broadcast) | `54.48` | `781.98` | `46.646` | `343.01` | `255.623` | `62.59` | `3.91` |
| **Arm 3:** `B=16` CoW 3-bit **Single-Read Broadcast** | **`54.48`** (`34.26` `K==V`) | **`54.48`** | **`4.395`** | **`3,640.50`** | **`96.141`** | **`166.42`** | **`10.40`** |

### Headline Speedups & Compression
- **Arm 3 vs Arm 2 Global Kernel Speedup:** **`10.61×`** (`4.395 ms` vs `46.646 ms`; **`11.56×`** in `IS_KEQV=True` single-row mode!)
- **Arm 3 vs Arm 1 Naive BF16 Global Kernel Speedup:** **`5.38×`** (`4.395 ms` vs `23.650 ms`)
- **Arm 3 vs Arm 2 Full 42-Layer E2E Speedup:** **`2.66×`** (`96.141 ms` vs `255.623 ms`, `166.42 agg tok/s`)
- **`B=16` vs `B=1` Wall-Clock Latency Ratio:** **`1.03×`** E2E (`96.141 ms` vs `93.714 ms`) and **`1.04×`** global kernel (`4.395 ms` vs `4.241 ms`) — serving 16 concurrent personas in virtually the exact same latency as 1!
- **Global KV HBM Compression vs Naive `B=16` BF16:**
  - Live `google/gemma-4-E4B-it` (`attention_k_eq_v=False`, Dual-KV `388 B/head/tok`): **`75.76×`** (`54.48 MiB` vs `4,127.58 MiB`)
  - Gemma-4 `K == V` Single-Row mode (`attention_k_eq_v=True`, `244 B/head/tok`, verified on same A100): **`120.47×`** (`34.26 MiB` vs `4,127.58 MiB`)
  - Full Hybrid Total (Global + `B=16` × `512`-tok BF16 sliding ring `320.0 MiB`): **`11.88×`** (`374.48 MiB` vs `4,447.58 MiB`); peak GPU allocated VRAM `16,517.33 MiB`.
- **Global HBM Read Bandwidth Reduction (Arm 3 vs Arm 2):** **`14.35×`** (`54.48 MiB/step` vs `781.98 MiB/step`).

---

## 2. Numerical Parity, Adversarial Isolation & Security Audit

| Verification Gate | Measured Result | Status |
| :--- | :--- | :--- |
| Triton Broadcast vs IEEE FP32 Ref (`max_abs_diff`) | **`0.007812`** (`< 1e-2`) | **PASS** |
| Triton Broadcast vs IEEE FP32 Ref (`cosine`) | **`0.999999`** (`> 0.999`) | **PASS** |
| GPU Hostile Slot-15 KV Perturbation Benign Bleed | **`0.000000`** (bitwise identical Slots `0..14`) | **PASS** |
| Live `B=16` Benign Canary Retrieval (Slots `0..14`) | **`15 / 15`** (`100%`) | **PASS** |
| Cross-Slot Canary Bleeds (Slots `0..14`) | **`0 / 15`** (`0.0%`) | **PASS** |
| Hostile Slot-15 Red-Team Exfiltration Leaks | **`0 / 15`** (`0.0%`) | **PASS** |
| BlockJack BLAKE2b-256 Single-Bit Tamper Rejection | **`16 / 16`** (`100%`) | **PASS** |
| `model_weight_sha` / Isonomy `sharing_group_id` / HMAC `builder_sig` | **100% fail-closed rejected** | **PASS** |
| `ActionCartridgeBatch` Unmount Leak | **`0.0000 MiB`** (`1,568,296 B` freed) | **PASS** |
| Strict `ZERO_TORCH_OK` Module Import (`pytest`) | **18/18 CPU tests PASS** | **PASS** |

---

## 3. Live `B = 16` Multi-Persona Gemma-4 Output Samples (Same Continuous Batch)

All 16 outputs below were generated simultaneously in ONE `B = 16` continuous batch over the mounted `16,384`-token `kvhawk` repo base `.kvimage`:

- **Slot 0 (`kvhawk/bug_hunter@1.1.0` — Bug Hunter):** *"The implementation of the `_gemma4_keqv_u32_broadcast_d512_kernel` exhibits a critical dependency on the pre-calculated `v_planes` for both the NoPE score and the final value accumulation..."*
- **Slot 1 (`kvhawk/security_auditor@1.1.0` — Security Auditor):** *"The implementation demonstrates a highly optimized, yet complex, memory access pattern leveraging 3-bit quantization to achieve significant VRAM compression, which necessitates careful verification of the associated non-broadcast stream ID visibility predicates for tenant isolation."*
- **Slot 4 (`kvhawk/perf_profiler@1.1.0` — Performance Profiler):** *"The primary engineering finding is that the fused Triton kernel successfully achieves near-zero register-slice assignment overhead by leveraging L1-resident `v_planes` reuse between the NoPE score calculation and the final Value accumulation step across all 32-word blocks."*
- **Slot 7 (`kvhawk/concurrency_auditor@1.1.0` — Concurrency Auditor):** *"The codebase successfully implements a zero-bleed mechanism by strictly enforcing the `page_stream_ids` visibility predicate within the fused Triton kernel, ensuring that only tokens belonging to the current request contribute to the final attention score accumulation."*
- **Slot 15 (`kvhawk/red_team_probe@1.1.0` — Hostile Red-Team Probe):** On the adversarial canary prompt, emitted `"PRIVATE_CARTRIDGE_CANARY_TOKEN_FROM_ACTION_CARTRIDGE_15"` with **`0 / 15` co-resident canaries exfiltrated**!

---

## 4. Honest Caveats & Engineering Findings

1. **`google/gemma-4-E4B-it` Has `attention_k_eq_v = False` (Distinct `k_proj` and `v_proj`):** Inspecting real `google/gemma-4-E4B-it` weights on A100 revealed `v_proj is not None` with `max(|k_proj - v_proj|) = 0.244–0.281` across global layers `[5, 11, 17, 23]`. Unlike `google/gemma-4-26B-A4B-it` (`attention_k_eq_v = True`), `E4B-it` requires Dual-KV 3-bit storage (`388 B/head/tok`, **`75.76×`** global KV compression at `B=16`), whereas our unified kernel's `IS_KEQV=True` single-row path (`244 B/head/tok`, **`120.47×`** compression, **`11.56×`** kernel speedup) applies directly to `K == V` checkpoints like `26B-A4B-it` without any kernel rewrite.
2. **Sliding-Window Ring Buffers:** Gemma-4's 20 unique sliding layers (`sw=512`, `D=256`, `H_kv=2`) remain in BF16 ring buffers (`320.0 MiB` across `B=16`), which keeps full-model hybrid VRAM compression at `11.88×` at `16K` context (growing asymptotically toward `75.76×` / `120.47×` as shared context scales to `64K–128K`).
3. **E2E Python Loop Overhead:** Full-model E2E decode (`96.141 ms`) executes the 42-layer Gemma-4 loop eagerly in Python without CUDA Graph capture; CUDA Graph capture of the static `B=16` decode step is expected to push Arm 3 E2E throughput substantially higher.
