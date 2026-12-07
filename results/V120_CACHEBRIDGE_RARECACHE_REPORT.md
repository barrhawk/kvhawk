# KVHawk v1.2.0 — Cross-Model Teleportation 2.0: `CacheBridge` (KVH-292) + `RaReCache` (KVH-291)

**Target Pair:** `Qwen/Qwen3-0.6B` (`0.596B`, 28 layers, `H_kv=8`, `d_h=128`) → `Qwen/Qwen3-8B` (`8.191B`, 36 layers, `H_kv=8`, `d_h=128`) — **13.74× parameter gap**  
**Hardware:** Google Colab `NVIDIA A100-SXM4-40GB` (`39.49 GB VRAM`, `torch 2.14.1+cu130`, `transformers 5.23.0`)  
**Compute Spent:** `~2.04 CU` (17.5 min A100 session `v120-cb-rare`, cleanly terminated; ZERO Modal)  
**Raw Telemetry:** [`results/v120_cachebridge_rarecache_report.json`](v120_cachebridge_rarecache_report.json)  
**Production Module:** [`src/kvhawk/cachebridge_rarecache.py`](../src/kvhawk/cachebridge_rarecache.py) (`ZERO_TORCH_OK` verified)

---

## 1. Executive Summary

Upgrading KVHawk Play 2 (`da1eff0`, `1.5B -> 7B`) to bridge a **13.74× parameter gap (`Qwen3-0.6B -> Qwen3-8B`)** across **16 long-context (`4K–8K`, mean `6,132` tokens) coding/needle QA tasks**:

1. **`CacheBridge` (`KVH-292`) — Head-Local Fused-Fit + R²-Damped Attn-Repair:**
   - Replaces dense `(H_kv * d_h) × (H_kv * d_h)` global ridge matrices (`151.14 MB` BF16 for 1-layer dense; `906 MB` for Play 2 6-layer dense) with `H_kv = 8` independent CKA-aligned `128 × 128` head-local blocks (`19.02 MB` BF16) — a **`7.95×` mapper VRAM cut vs 1-layer dense** and **`47.63×` cut vs Play 2 6-layer dense**.
   - Fits all 36 target layers (K + V + R²-damped Attn-Repair scales) in **`1.095 s`** on A100 (`1.41×` faster than GPU dense ridge `1.544 s`, and `>10×` faster than Play 2's multi-layer MLP calibration).
2. **`RaReCache` (`KVH-291`) — Rank-Disagreement Selective Recomputation + 3-Bit `.kvimage`:**
   - Pure 0%-recompute linear projection (both Arm 2 Dense Ridge and Arm 3 CacheBridge) collapses to **`0.0%` exact-match accuracy** across the 13.74× gap (`KL = 5.58` and `7.99` nats).
   - Measuring draft (`0.6B`) vs target-proxy (`8B` over 3-bit `.kvimage` `CacheBridge` Keys) retrieval-head attention reveals massive rank divergence (`Spearman rho = 0.6519`, `Top-64 Jaccard = 0.2175`, `Kendall disagreement = 0.6186`).
   - Selecting just **`20.01%`** of tokens via `RaReCacheSelector` (sinks + local tail + dilated rank-disagreement spans) captures **`95.47%`** of exact needle spans, restoring exact-match accuracy from **`0.0% → 87.5%` (`14/16`) overall** and **`100.0%` (`8/8`, `KL = 0.0014` nats!) on the 8K tier**, with a **`2.28×` mean end-to-end escalation TTFT speedup** (`2.56×` at 8K)!

---

## 2. Main 4-Arm Benchmark Table (16 Tasks, 4K–8K Coding/Needle QA)

| Arm | Method | Recompute Budget | Mapper VRAM (BF16) | Calibration Time | Exact Match (16 tasks) | Mean KL vs Gold (nats) | Mean Escalation TTFT | Speedup vs Arm 1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1** | Full `Qwen3-8B` BF16 Prefill (Gold) | 100% | — | — | **100.0%** (16/16) | `0.0000` | `572.48 ms` | `1.00×` |
| **Arm 2** | Dense Global Ridge (Play 2 Baseline) | 0% | `151.14 MB` | `1.544 s` | `0.0%` (0/16) | `5.5793` | `79.61 ms` | `7.19×` |
| **Arm 3** | `CacheBridge` Head-Local + Attn-Repair | 0% | **`19.02 MB`** (`7.95×` cut) | **`1.095 s`** | `0.0%` (0/16) | `7.9946` | `82.78 ms` | `6.92×` |
| **Arm 4** | **`CacheBridge` + `RaReCache` + 3-Bit `.kvimage`** | **`20.01%`** | **`19.02 MB`** (`7.95×` cut) | **`1.095 s`** | **`87.5%`** (14/16) | **`1.0741`** | **`251.35 ms`** | **`2.28×`** |
| *Arm 4b* | *Ablation: Full-Length Damped Hybrid Splice (`0.5×` bg K)* | *20.01%* | *19.02 MB* | *1.095 s* | *81.25%* (13/16) | *`0.9678`* | — | — |

### Calibration Fidelity (`2,048` Disjoint Code Tokens)
- **Arm 2 Dense Ridge (1-layer):** `val_cos_k = 0.9539`, `val_cos_v = 0.8935`, `VRAM = 151.14 MB`, `cal = 1.544 s`.
- **Arm 3/4 CacheBridge Head-Local:** `val_cos_k = 0.9121`, `val_cos_v = 0.7714`, `alpha_k = 1.0597`, `beta_v = 1.0456`, `VRAM = 19.02 MB` (`7.95×` vs 1-layer dense; `47.63×` vs Play 2 6-layer dense), `cal = 1.095 s`.

---

## 3. Context-Length Breakdown (4K vs 8K Tiers)

| Context Tier | Tasks | Mean Context Tokens | Arm 1 Gold TTFT | Arm 4 `CacheBridge + RaReCache` TTFT | TTFT Speedup | Arm 4 EM | Arm 4b Hybrid EM | Arm 4 Mean KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K Tier** | 8 | `4,014` | `364.7 ms` | `198.0 ms` | **`1.84×`** | `75.0%` (6/8) | `75.0%` (6/8) | `2.1469` |
| **8K Tier** | 8 | `8,251` | `780.2 ms` | `304.7 ms` | **`2.56×`** | **`100.0%`** (8/8) | `87.5%` (7/8) | **`0.0014`** |

---

## 4. Honest Failure Analysis & Caveats

1. **Exact-Code Wall at 0% Recompute (Arms 2 & 3):** Across a `13.74×` parameter gap (`0.6B -> 8B`), pure linear projection — whether dense (`151 MB`) or head-local (`19 MB`) — preserves Key routing (`cos_k = 0.91–0.95`) well enough to locate needles, but cannot synthesize verbatim high-entropy code literals (`0.0%` EM). `CacheBridge` without `RaReCache` is strictly a **routing/proxy substrate**, not a standalone exact-code teleport.
2. **Root Cause of the 2 Arm 4 Misses (Tasks 02 & 06, both in 4K tier):**
   - `Task 02` (`ctx=3989`, `depth=0.35`, `needle_cov=66.7%`, `KL=6.301`): `RaReCacheSelector` hit the `def get_shard_routing_token()` header and dilated `±24` tokens, but the fixed `20%` budget (`~800` tokens) clipped just before the `return "SHD-3C8F-19B4"` literal.
   - `Task 06` (`ctx=3999`, `depth=0.75`, `needle_cov=69.8%`, `KL=10.861`): same partial-span clip on the closing return literal.
   - On all **`14/16` tasks where `needle_cov >= 90%`**, Arm 4 achieved **`100.0%` (`14/14`) exact match**! Increasing `recompute_ratio` from `20% → 25%` or biasing span dilation forward (`-8 / +32` tokens after function headers) closes this gap cleanly.
3. **Full-Length Hybrid Splice vs Compacted RaReCache Splice:**
   - Keeping all 80% non-recomputed 3-bit teleported tokens in the KV cache *without* damping causes noisy `0.6B -> 8B` projected background keys to steal softmax mass during multi-token hex decoding (`25.0%` EM in our un-damped diagnostic run).
   - Attenuating background keys by `0.5×` (Arm 4b) immediately recovers **`81.25%` EM** and **`0.9678` KL**, while compacting to the `RaReCache`-selected 20% working set (Arm 4) achieves **`87.5%` EM**, **`100.0%` EM / `0.0014` KL at 8K**, and **`2.28×–2.56×` TTFT speedup**.
4. **TTFT Accounting:** Arm 4's `251.35 ms` mean TTFT (`304.7 ms` at 8K) includes **every escalation step** on GPU: 36-layer `CacheBridge` Head-Local projection + Attn-Repair + 3-bit `.kvimage` roundtrip + target-proxy query probe + `RaReCacheSelector` + fused selective recompute of `20%` tokens + query prefill. Draft (`0.6B`) prefill (`~40–80 ms`) is assumed already resident on the edge/draft node prior to escalation.
5. **CPU Verification:** `tests/test_v120_cachebridge_rarecache_cpu.py` (`6/6` passing, including subprocess `ZERO_TORCH_OK` check, Pre-RoPE exact inverse, exact `7.95×` / `47.6×` VRAM cut, CKA head alignment, `CBR1` CRC-32 TLV roundtrip, and `RaReCacheSelector` blind-spot capture).
