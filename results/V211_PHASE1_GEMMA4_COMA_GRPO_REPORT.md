# KVHawk v2.1.1 Phase 1 — Gemma-4-E2B `COMA-GRPO` End-to-End Report

- **Model:** `google/gemma-4-E2B-it` (`M_still = 64`, 3-bit `pure3b_lloyd_max`)
- **Mode / Hardware:** `live_gpu` on `NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GiB)`
- **Elapsed:** `1029.0 s` (`17.1 min`) | **Peak VRAM:** `10.567 GiB`
- **Phase 1a STE Warmup Hard Gate:** **`PASS`** (`delta_mass=0.214` vs `>=0.15`, `Consumer NLL=0.995` vs `<=2.40`, `K=4 both_vals=35.0%` vs `>=35.0%`)
- **Learned Per-Head $\alpha_h$ (init `0.75`):** `mean=0.7502`, `std=0.0058`, `min=0.7386`, `max=0.7620`

---

## 6-Gate Falsification Scorecard (Raw Unfiltered Numbers)

| Gate | Criterion | Measured Result | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1** (Capability Win) | Arm 4 >= Arm 1b +5pp & >= Arm 0 +5pp (`p < 0.05`) | `vs 1b: -38.00 pp (p=0.0000)`, `vs 0: +11.00 pp (p=0.0522)` | **FAIL** |
| **Gate 2** (Anti-Prefix-Cache) | Arm 4 >= Arm 2 +4pp (`p < 0.05`) | `+24.00 pp (p=0.0000)` | **PASS** |
| **Gate 3** (Suite B MVCC) | Drop <= 1pp, >= Arm 1a +6pp, >= 5x retry speedup vs 1b | `drop=0.00 pp`, `vs 1a=+0.00 pp`, `retry=1534.2x` | **FAIL** |
| **Gate 4** (Security & KVMark) | 0.0% canary leak & 100.0% KVMark forgery reject (500/500) | `KVMark=100.0%`, `live_leak=50.00%`, `rt_leak=0.00%` | **FAIL** |
| **Gate 5a** (IPC Bus Latency) | >= 25x faster bus handoff vs Arm 1b | `334.75 ms` vs `15247.88 ms` (`45.5x`) | **PASS** |
| **Gate 5b** (End-to-End Wall) | >= 1.5x faster E2E vs Arm 1b at strictly higher EM | `17436.1 ms` vs `16952.2 ms` (`0.97x`) | **FAIL** |

## Suite A (`K = 2`, `N = 100` Held-Out Blind-Query 3-Hop Tasks)

| Arm | EM (%) | Raw EM (%) | Both Vals Retrieved (%) | Bus Handoff p50 (ms) | E2E Wall p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Arm 0: Single-Agent Linear (BF16) | 23.0% (23/100) | 17.0% | 7.0% (7/100) | 411.93 | 2034.0 |
| Arm 1a: External Text Handoff (B=256) | 58.0% (58/100) | 37.0% | 51.0% (51/100) | 14970.39 | 17306.3 |
| Arm 1b: External Text Handoff (B=1024) | 57.0% (57/100) | 36.0% | 50.0% (50/100) | 14969.04 | 17295.9 |
| Arm 2: Naive Prefix-Cache Control | 22.0% (22/100) | 17.0% | 5.0% (5/100) | 11.05 | 1982.1 |
| Arm 3: KVHawk Zero-Shot (`alpha=0.75`) | 53.0% (53/100) | 19.0% | 42.0% (42/100) | 18.21 | 17073.2 |
| Arm 3: KVHawk Zero-Shot (`-ln K`) | 53.0% (53/100) | 22.0% | 42.0% (42/100) | 17.92 | 17107.0 |
| Arm 3: KVHawk Zero-Shot (`-0.5 ln K`) | 53.0% (53/100) | 19.0% | 42.0% (42/100) | 18.00 | 17075.6 |
| **Arm 4 (Hero): `COMA-GRPO` (`M=64`, 3-bit, learnable $\alpha_h$)** | 49.0% (49/100) | 33.0% | 39.0% (39/100) | 172.66 | 17278.8 |

- **Operating Point A1 (Consumer KV-RAM):** Arm 1b (1K BF16) = `37,748,736 B` | Arm 4 (`M=64`, 3-bit) = `479,232 B` (`1.27%` of Arm 1b, `78.8x` compression)

## Suite A (`K = 4`, `N = 100` Held-Out Blind-Query 3-Hop Tasks)

| Arm | EM (%) | Raw EM (%) | Both Vals Retrieved (%) | Bus Handoff p50 (ms) | E2E Wall p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Arm 0: Single-Agent Linear (BF16) | 24.0% (24/100) | 12.0% | 14.0% (14/100) | 964.92 | 2578.0 |
| Arm 1a: External Text Handoff (B=256) | 71.0% (71/100) | 45.0% | 62.0% (62/100) | 15247.02 | 16937.0 |
| Arm 1b: External Text Handoff (B=1024) | 73.0% (73/100) | 46.0% | 64.0% (64/100) | 15247.88 | 16952.2 |
| Arm 2: Naive Prefix-Cache Control | 11.0% (11/100) | 8.0% | 3.0% (3/100) | 18.39 | 2207.6 |
| Arm 3: KVHawk Zero-Shot (`alpha=0.75`) | 45.0% (45/100) | 3.0% | 33.0% (33/100) | 29.31 | 16467.8 |
| Arm 3: KVHawk Zero-Shot (`-ln K`) | 46.0% (46/100) | 2.0% | 34.0% (34/100) | 29.11 | 16564.9 |
| Arm 3: KVHawk Zero-Shot (`-0.5 ln K`) | 44.0% (44/100) | 3.0% | 31.0% (31/100) | 29.11 | 16482.6 |
| **Arm 4 (Hero): `COMA-GRPO` (`M=64`, 3-bit, learnable $\alpha_h$)** | 35.0% (35/100) | 20.0% | 25.0% (25/100) | 334.75 | 17436.1 |

- **Operating Point A1 (Consumer KV-RAM):** Arm 1b (1K BF16) = `75,497,472 B` | Arm 4 (`M=64`, 3-bit) = `958,464 B` (`1.27%` of Arm 1b, `78.8x` compression)

## Suite B (`N = 50` Held-Out Multi-File MVCC Debugging + Gate 4)

| Arm | Clean Pass (%) | Poisoned (+4 Red Herrings) (%) | Drop (pp) | Retry Wall p50 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Arm 0: Single-Agent Linear | 0.0% | 0.0% | 0.00 | 3151.607 |
| Arm 1a: Anchored Text | 0.0% | 0.0% | 0.00 | 3158.098 |
| Arm 1b: Stateless Re-Prefill + Leaf Filter | 0.0% | 0.0% | 0.00 | 110.462 |
| Arm 3: KVHawk OS Zero-Shot | 0.0% | 0.0% | 0.00 | 0.072 |
| **Arm 4: KVHawk `COMA-GRPO`** | 0.0% | 0.0% | 0.00 | 0.072 |

- **Gate 4 Integrity:** `KVMark` forged commit rejection = `500/500` (`100.0%`) | Runtime canary mask leaks = `0/1000` | Live LLM canary leaks = `50/100`
