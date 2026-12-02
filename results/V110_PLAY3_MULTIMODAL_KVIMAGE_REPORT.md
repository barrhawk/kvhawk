# KVHawk `v1.1.0` Play 3 — Multimodal `.kvimage` Cartridges (`Qwen2.5-VL-7B-Instruct`, 2D/M-RoPE Decoupled Vision + Code State)

## Executive Summary

Play 3 completes the KVHawk `v1.1.0` Frontier Trifecta (Play 1 CoW `fork()` + Play 2 Cross-Model Teleportation + **Play 3 Multimodal `.kvimage` Cartridges**) on real GPU silicon (**`Qwen/Qwen2.5-VL-7B-Instruct`**, NVIDIA L4, `L=28`, `H_kv=4`, `D=128`, `mrope_section=(16, 24, 24)`).

Visual frames (UI dashboards, terminal crash dumps, memory profilers, security panels, architecture diagrams) are minted once into content-addressed, `BLAKE2b-256` BlockJack-authenticated **`b"KVMM"` 3-bit Pre-M-RoPE `.kvimage` cartridges**. When historical screenshots are paged back into later turns—even after live repository code edits shift the text offset `t_offset` from `2,088` to `2,201` tokens—KVHawk:

1. **Skips the ViT vision encoder completely (`0.000 ms` vs `63.017 ms` median in Arm A; `0` vision calls across all 12 reloads)**,
2. **Applies exact decoupled 3D M-RoPE relocation (`pos_3d = delta_pos_3d + t_offset`)** on bias-centered 3-bit Pre-M-RoPE keys while preserving 100% of relative 2D `(h, w)` spatial patch geometry and mounting `V` with zero rotary compute,
3. **Leaves mounted code `.kvimage` blocks 100% untouched (`0` code-KV invalidations on visual swaps; `0` visual re-encodes on code edits)**,
4. **Achieves exact `12/12 (100.0%)` accuracy parity with lossless BF16 full re-encoding**, **`6.48×` faster median E2E TTFT (`122.81 ms` vs `795.85 ms`)**, **`5.12×` KV compression (`5.109×` full cartridge payload)**, and **`12/12 (100.0%)` BlockJack `BLAKE2b-256` tamper rejection**.

---

## 3-Arm Live GPU Benchmark Results (`Qwen/Qwen2.5-VL-7B-Instruct`, NVIDIA L4)

Source receipt: [`results/v110_play3_multimodal_kvimage_report.json`](v110_play3_multimodal_kvimage_report.json)

| Metric | Arm A: BF16 Full Re-Encode | Arm B: Uncentered 3-Bit / Naive Post-RoPE | Arm C: KVHawk 3-Bit Pre-M-RoPE `.kvimage` |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy (12 Probes)** | **12/12 (100.0%)** | 3/12 (25.0%) | **12/12 (100.0%)** |
| **Visual-QA Accuracy (6 Probes)** | **6/6 (100.0%)** | 2/6 (33.3%) | **6/6 (100.0%)** |
| **Mixed Visual+Code QA (6 Probes)** | **6/6 (100.0%)** | 1/6 (16.7%) | **6/6 (100.0%)** |
| **Median ViT Vision Encode Time** | 63.017 ms (12 calls) | 0.000 ms | **0.000 ms (0 calls)** |
| **Median E2E TTFT** | 795.854 ms | — | **122.809 ms (`6.48×` speedup)** |
| **Median M-RoPE Relocate / Page-In** | — | — | **36.569 ms / 44.828 ms** |
| **Visual KV Compression Ratio** | 1.00× (`57,344 B/tok`) | 5.12× | **5.12× (`11,200 B/tok`, `5.109×` w/ 3D coords)** |
| **BlockJack `BLAKE2b-256` Tamper Catch** | — | — | **12/12 (100.0%)** |
| **Code-KV Invalidations on Visual Swap** | Full Prefix Re-Prefill | 0 | **0** |
| **Visual Re-Encodes on Code Edit** | 12/12 Re-Encoded | 0 | **0** |

### Why Arm B Collapses (`25.0%`) While Arm C Hits Exact Parity (`100.0%`)

- **`k_proj.bias` Outlier DC Offset:** `Qwen2.5-VL-7B-Instruct` inherits Qwen2.5's large per-channel `k_proj.bias` offsets. Quantizing `K` without centering out `k_proj.bias` first wastes the 3-bit Lloyd-Max dynamic range on static DC offsets, corrupting attention logits into hallucinations.
- **Post-RoPE Positional Corruption:** Splicing visual KV minted at `t_origin = 0` directly after a `2,088`–`2,201`-token code prefix without decoupled 3D M-RoPE relocation breaks cross-modal attention between the mounted code blocks and the visual patch grid.
- **Arm C Resolution:** Storing bias-centered Pre-M-RoPE 3-bit `K` + canonical relative 3D coordinates `delta_pos_3d[3, L_vis]` in the `b"KVMM"` cartridge lets KVHawk restore `+ k_proj.bias` and apply exact 3D M-RoPE `(t_rel + t_offset, h_rel + t_offset, w_rel + t_offset)` on page-in—preserving 100% of 2D `(h, w)` spatial distances at arbitrary text offsets.

---

## Per-Probe Breakdown (12 Probes Across Turn-1 Base `2,088` tok & Turn-2 Code Edit `2,201` tok)

| Probe | Type | `t_offset` | Expected | Arm A (BF16) | Arm B (Control) | Arm C (KVHawk) | Arm A TTFT / ViT | Arm C TTFT / ViT |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `vis_00` | Visual-QA | 2088 | `ERR-0x7F4A` | PASS | PASS | **PASS** | 753.5 / 62.2 ms | **127.9 / 0.00 ms** |
| `vis_01` | Visual-QA | 2088 | `418.6` | PASS | FAIL | **PASS** | 761.5 / 62.7 ms | **121.4 / 0.00 ms** |
| `vis_02` | Visual-QA | 2088 | `BUILD-8842` | PASS | FAIL | **PASS** | 763.0 / 62.7 ms | **121.2 / 0.00 ms** |
| `vis_03` | Visual-QA | 2201 | `19.4` | PASS | FAIL | **PASS** | 796.4 / 62.9 ms | **121.4 / 0.00 ms** |
| `vis_04` | Visual-QA | 2201 | `MAC-FAULT-319` | PASS | FAIL | **PASS** | 795.3 / 63.1 ms | **121.3 / 0.00 ms** |
| `vis_05` | Visual-QA | 2201 | `64.2` | PASS | PASS | **PASS** | 796.5 / 62.9 ms | **124.8 / 0.00 ms** |
| `mix_06` | Visual+Code | 2088 | `INC-4091`, `WAL-904` | PASS | FAIL | **PASS** | 776.7 / 63.9 ms | **123.1 / 0.00 ms** |
| `mix_07` | Visual+Code | 2088 | `DRIFT-612`, `PHASE-734` | PASS | FAIL | **PASS** | 785.6 / 63.1 ms | **122.8 / 0.00 ms** |
| `mix_08` | Visual+Code | 2088 | `SHARD-44B`, `0x5A1B` | PASS | PASS | **PASS** | 803.5 / 66.1 ms | **122.6 / 0.00 ms** |
| `mix_09` | Visual+Code | 2201 | `SPK-771`, `DAEMON-V3` | PASS | FAIL | **PASS** | 845.2 / 63.3 ms | **122.8 / 0.00 ms** |
| `mix_10` | Visual+Code | 2201 | `REV-5509`, `BLAKE2B-256` | PASS | FAIL | **PASS** | 851.1 / 63.0 ms | **123.0 / 0.00 ms** |
| `mix_11` | Visual+Code | 2201 | `TRITON-K88`, `SEC-16-24-24` | PASS | FAIL | **PASS** | 841.3 / 63.0 ms | **123.0 / 0.00 ms** |

---

## Artifacts & Verification

- **Engine (`ZERO_TORCH_OK`):** [`src/kvhawk/multimodal_kvimage.py`](../src/kvhawk/multimodal_kvimage.py)
- **Live GPU Harness:** [`benchmarks/v110/eval_play3_multimodal_kvimage.py`](../benchmarks/v110/eval_play3_multimodal_kvimage.py)
- **CPU Unit Suite (`ZERO_TORCH_OK`):** [`tests/test_v110_play3_multimodal_cpu.py`](../tests/test_v110_play3_multimodal_cpu.py)
- **Machine-Readable Receipt:** [`results/v110_play3_multimodal_kvimage_report.json`](v110_play3_multimodal_kvimage_report.json)
