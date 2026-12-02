# KVHawk v0.9.0 Play 2 — Cross-Model KV Teleportation (`Qwen2.5-Coder-1.5B -> 7B`)

- **Schema:** `kvhawk.v090_play2_cross_model_teleport_report/v1`
- **Hardware:** `NVIDIA L4` (22.0 GiB VRAM)
- **Models:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` -> `Qwen/Qwen2.5-Coder-7B-Instruct`
- **Split Signature:** `6e376cc353215485` (54 train files / 19 held-out eval files, strictly disjoint)
- **Calibration Tokens:** `13927` train / `2457` val (`top_k_src_layers=6`, `mlp_hidden_dim=512`, `3-bit group_size=64`)
- **Adapter Footprint (FP16):** `182.47 MiB` (`191,328,928 bytes`)
- **Pre-RoPE Hook Sanity Check:** max_abs_diff=`0.00000`, cosine=`1.000000`

## 4-Arm Benchmark Results (4K–8K Exact-Code NIAH + Held-Out Code Continuation)

| Arm | Recompute % | Exact-Code NIAH F1 | Exact Match | Mean K Cos | Mean V Cos | Cont. PPL | ΔPPL vs 7B | Cont. KL | Escalation TTFT (ms) | Speedup vs Cold 7B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Arm 0: Cold 7B BF16 Prefill | 100.0% | **100.0%** | 100.0% (16/16) | 1.0000 | 1.0000 | 2.236 | +0.000 | 0.0000 | 1800.6 | **1.00x** |
| Arm 1: Linear 1-to-1 Ridge | 0.0% | **0.0%** | 0.0% (0/16) | 0.9469 | 0.6968 | 11.297 | +9.061 | 1.7069 | 112.0 | **16.07x** |
| Arm 2: Multi-Layer K + SwiGLU MLP V (3-bit) | 0.0% | **0.0%** | 0.0% (0/16) | 0.9633 | 0.8050 | 56443.342 | +56441.106 | 10.1246 | 151.6 | **11.87x** |
| Arm 3a: Hybrid KVHawk Teleport (5% Recomp) | 5.0% | **68.8%** | 68.8% (11/16) | 0.9633 | 0.8050 | 5.660 | +3.424 | 1.0164 | 325.6 | **5.53x** |
| Arm 3b: Hybrid KVHawk Teleport (10% Recomp) | 10.0% | **87.5%** | 87.5% (14/16) | 0.9633 | 0.8050 | 4.449 | +2.213 | 0.7201 | 400.8 | **4.49x** |
| Arm 3c: Hybrid KVHawk Teleport (15% Recomp) | 15.0% | **93.8%** | 93.8% (15/16) | 0.9633 | 0.8050 | 3.851 | +1.615 | 0.6045 | 464.6 | **3.88x** |
| Arm 3d: Hybrid KVHawk (RAVEL-Gated) | 15.0% | **93.8%** | 93.8% (15/16) | 0.9633 | 0.8050 | 4.449 | +2.213 | 0.7201 | 464.6 | **3.88x** |

## 4K vs 8K NIAH Breakdown

| Arm | 4K NIAH F1 (12 probes) | 8K NIAH F1 (4 probes) | 4K TTFT (ms) | 8K TTFT (ms) | 8K Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Arm 0: Cold 7B BF16 Prefill | 100.0% | 100.0% | 1425.2 | 2926.8 | 1.00x |
| Arm 1: Linear 1-to-1 Ridge | 0.0% | 0.0% | 105.2 | 132.6 | 22.08x |
| Arm 2: Multi-Layer K + SwiGLU MLP V (3-bit) | 0.0% | 0.0% | 133.0 | 207.6 | 14.10x |
| Arm 3a: Hybrid KVHawk Teleport (5% Recomp) | 66.7% | 75.0% | 287.5 | 439.9 | 6.65x |
| Arm 3b: Hybrid KVHawk Teleport (10% Recomp) | 83.3% | 100.0% | 358.9 | 526.3 | 5.56x |
| Arm 3c: Hybrid KVHawk Teleport (15% Recomp) | 91.7% | 100.0% | 404.1 | 646.3 | 4.53x |
| Arm 3d: Hybrid KVHawk (RAVEL-Gated) | 91.7% | 100.0% | 404.1 | 646.3 | 4.53x |

## Key Mechanistic Findings

- **Linear 1-to-1 Control (Arm 1):** Mean K cosine `0.9469` vs V cosine `0.6968` -> Exact-Code NIAH F1 `0.0%` (reproduces the exact-code wall).
- **Multi-Layer Top-6 + SwiGLU MLP + 3-Bit KVHawk (Arm 2):** Mean K cosine `0.9633` (+0.0164), Mean V cosine `0.8050` (+0.1082), Exact-Code NIAH F1 `0.0%`.
- **Hybrid KVHawk Teleport (Arm 3, 10%):** Exact-Code NIAH F1 `87.5%` at `4.49x` speedup (`400.8 ms` vs `1800.6 ms` Cold 7B).
- **Hybrid KVHawk Teleport (Arm 3, 15%):** Exact-Code NIAH F1 `93.8%` at `3.88x` speedup (`464.6 ms`).
- **RAVEL-Gated Hybrid (Arm 3 Dynamic):** Exact-Code NIAH F1 `93.8%` at `3.88x` speedup (avg recompute `15.0%`).

