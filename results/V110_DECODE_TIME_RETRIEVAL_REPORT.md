# KVHawk `v1.1.0` Sprint 2 — Live Mid-Sentence Decode-Time Retrieval Report

**Status:** PASS (Live Silicon Verified)  
**Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (BF16 weights, 28 layers, `H_q=28`, `H_kv=4`, `D=128`)  
**Silicon:** NVIDIA RTX PRO 6000 Blackwell Server Edition (`97,250.1 MiB`, Colab G4)  
**Workload:** `8,192`-token mounted 3-bit `.kvimage` repo base (`87.5 MiB`) + `32` unmounted pre-minted 3-bit `.kvimage` module pages (`16` target probes: `8 in_repo` + `8 unseen_external`; `16` distractors)  
**Receipt:** `results/v110_decode_time_retrieval_report.json`

---

## 1. 3-Arm Live GPU Comparison (`16`-Probe Multi-Hop Code-QA)

| Arm | Strategy | Exact Recall | Parity vs Arm B | Mid-Sentence Stall (Mean) | Mid-Sentence Stall (Median) | Speedup vs Arm B | Live Runaway Loops |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Blind)** | Generate without `target_file.py` mounted | **0/16 (0.0%)** | `0.0%` | `0.0 ms` | `0.0 ms` | — | `0` |
| **Arm B (Re-Prefill)** | Stop -> Tool Call -> Full `~8,365`-tok BF16 Re-Prefill | **16/16 (100.0%)** | `100.0%` | `393.51 ms` | `393.49 ms` | `1.00x` | `0` |
| **Arm C (KVHawk DTR)** | Mid-Sentence `LOCKS-SVD` + 3-Bit `.kvimage` Page-In + Live-Tail Seam Refresh + `KV-Rescue` | **16/16 (100.0%)** | **`100.0%`** | **`102.77 ms`** | **`93.08 ms`** | **`3.83x` mean (`4.23x` median)** | **`0`** |

### Arm C Mid-Sentence Stall Breakdown
- **`LOCKS-SVD` Rank-4 Int8 Subspace Scoring (`32` pages, `d=3584`):** `0.3176 ms` mean (`0.289 ms` steady-state)
- **3-Bit `.kvimage` Dynamic Page-In (BOS-stripped, Pre-RoPE K -> Virtual Offset RoPE -> 3-Bit Repack + Zero-Compute V Pointer Mount):** `21.60 ms` mean
- **HyPIC Live-Tail Seam Refresh (ONLY `~80`-tok BF16 prompt+partial sentence via Fused Triton Broadcast over untouched 8K 3-bit base + mounted 3-bit page):** `80.85 ms` mean (`71.2 ms` median; probe 09 incurred a single `225.7 ms` Triton shape-JIT compile for a distinct tail length)
- **Total Arm C Stall:** `102.77 ms` mean / `93.08 ms` median vs **`393.51 ms`** Arm B full re-prefill (**`3.83x` mean / `4.23x` median speedup**; scales super-linearly with base context length since Arm B is `O(N_base^2)` while Arm C's 8K base is never re-prefilled!).

---

## 2. `LOCKS-SVD` (`KVH-231`) vs Fixed Linear Projection (`in_repo` & `unseen_external`)

Evaluated on all `16` live mid-decode query windows (`8 in_repo` + `8 unseen_external` Python domains: SaaS billing, SoC thermal PID, Raft consensus, avionics baro, genomics k-mer Bloom, HFT LULD circuit breaker, satellite ephemeris, 6-DOF robotics IK) against all `32` unmounted `.kvimage` pages (`449.0 KiB` total index, `14.0 KiB`/page Int8 rank-4 at layer `14`).

| Index Method | `in_repo` R@1 | `in_repo` R@4 | `in_repo` R@8 | **`unseen_external` R@1** | **`unseen_external` R@4** | **`unseen_external` R@8** | Scoring Latency (Mean / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed Linear Projection (PCA on `in_repo`)** | `25.0%` | `50.0%` | `62.5%` | `0.0%` | `25.0%` | `62.5%` | `0.038 ms` / `0.053 ms` |
| **KVHawk `LOCKS-SVD` (Page-Local Rank-4 Int8)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.289 ms` / `0.305 ms`** |

- Zero retraining required on unseen domains (`in_repo` centering mean only — zero unseen leakage).
- Eliminates fixed-projection blind directions (`+75.0 pp` Recall@4 and `+100.0 pp` Recall@1 on unseen external modules) in **`< 0.31 ms`** on CPU!

---

## 3. `KV-Rescue` (`KVH-209`) Entropy + LZ-Compressibility Loop Guard

- **Live Arm C Decode:** `16/16` mid-sentence triggers fired cleanly at steps `4–7`, **`0` runaway repetition loops**.
- **Synthetic Adversarial Loop-Trap Suite:** **`10/10 (100.0%)` caught** (`wait_hesitation`, `single_token_stutter`, `3gram_cycle`, `5gram_stall`, `sentence_loop`, `ellipsis_collapse`, `comment_repeat`, `binary_oscillation`, `json_key_loop`, `6gram_recheck`).

---

## 4. Honest Architectural Caveats & Engineering Notes

1. **Reserved Virtual RoPE Window + HyPIC Live-Tail Seam Refresh:** Mounting a standalone pre-minted 3-bit `.kvimage` page mid-sentence without position collision requires reserving a virtual RoPE slot `[N_base, N_base + V_window)` before the prompt (`V_window = 512`), AND refreshing the tiny `~80`-token BF16 live tail (`prompt + partial sentence`) so the prompt's representations cross-attend to the newly mounted block (`0/5` exact recall on 8K base without live-tail seam refresh vs **`16/16 (100.0%)`** with live-tail seam refresh). Neither the 8K 3-bit base nor the paged-in `.kvimage` block is ever re-prefilled.
2. **SM120 Blackwell Triton Shared-Memory Cap:** `dual_kv_3bit_parallel_broadcast_decode` required `block_m=64, block_n=64, num_stages=1` on Blackwell SM120 (`101 KiB` shared-memory limit), and one probe (`probe 09`) saw a `225.7 ms` one-time Triton JIT compile for a new tail length (steady-state median across the other 15 probes was `71.2 ms` seam refresh -> `93.08 ms` total stall = `4.23x` speedup).
3. **Probe Structure:** System prompt instructed the model to name `<filename>` first (`From <filename>, the exact value of <CONSTANT_NAME> is ...`), ensuring deterministic mid-sentence triggering before the constant token is emitted; pure entropy-only triggering on free-form open-ended prompts will be evaluated in future multi-turn agentic soak tests.
4. **Compute & Session Hygiene:** Colab G4 session `v110-dtr-1796242995` ran for `~34 min` (`~1.55 CU` at `2.73 CU/hr`, well within the `4.00 CU` cap) and was terminated immediately after downloading the JSON receipt.
