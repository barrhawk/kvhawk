# KVHawk v1.2.0 Play 5 Report: `KVMark` (`KVH-253`) + `Isonomy` (`KVH-239`)

**Branch:** `feat/v120-kvmark-isonomy-security`  
**Silicon:** Google Colab `NVIDIA L4` (`22.03 GiB` VRAM), `torch 2.14.1+cu130`, `transformers 5.23.0`  
**Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (BF16, 28 layers, 4 KV heads, `head_dim=128`, 3-bit Dual-KV compression `5.12x`)  
**Compute Cost:** `~0.34 CU` (7.4 min on L4 at `2.73 CU/hr`; budget cap `4.00 CU`)  
**Raw Telemetry:** [`results/v120_kvmark_isonomy_report.json`](v120_kvmark_isonomy_report.json)

---

## Executive Summary

| Proof | Metric | Unprotected / Baseline | KVHawk v1.2.0 (`KVMark` + `Isonomy`) | Verdict |
| :--- | :--- | ---: | ---: | :--- |
| **Proof A (`KVMark`, KVH-253)** | 16-Task Coding QA Accuracy | `16/16` (BF16 & 3-bit) | **`16/16`** (`16/16` exact pred match) | **PASS (`0.0%` loss)** |
| **Proof A (`KVMark`, KVH-253)** | Dequantized K / V Cosine Sim | `1.000000` | **`0.999954` (K) / `0.999953` (V)** | **PASS (`> 0.999`)** |
| **Proof A (`KVMark`, KVH-253)** | Adversarial Detection (500 trials) | `0/500` (outer MAC only) | **`500/500`** (`0` FN, `100.0%` TPR) | **PASS** |
| **Proof A (`KVMark`, KVH-253)** | Benign False Positives (500 trials) | — | **`0/500`** (`0.0%` FPR) | **PASS** |
| **Proof A (`KVMark`, KVH-253)** | Verify Latency (per-block / full 28L) | — | **`0.1177 ms`** p50 / **`159.47 ms`** full | **Measured** |
| **Proof B (`Isonomy`, KVH-239)** | Attacker ROC-AUC (`N=200` probes) | `1.0000` (total leak) | **`0.5589`** (random-chance band) | **PASS** |
| **Proof B (`Isonomy`, KVH-239)** | Two-Sample KS-Test `p`-value | `1.55e-45` | **`0.1930`** (`p > 0.05`) | **PASS** |
| **Proof B (`Isonomy`, KVH-239)** | Mutual Information `I(Hit; Time)` | `1.0000 bits` | **`0.0270 bits`** (`~0 bits`) | **PASS** |
| **Proof B (`Isonomy`, KVH-239)** | `B=16` Batch Throughput Overhead | `93.35 tok/s` (`2742.4 ms`) | **`88.02 tok/s`** (`2908.6 ms`, **`+6.06%`**) | **Measured** |

---

## Proof A: `KVMark` (`KVH-253`) — Inner-Tensor Fragile Cryptographic Watermarking

### Mechanism (`src/kvhawk/kvmark_isonomy.py`, strict `ZERO_TORCH_OK`)
`KVMarkWatermarker` embeds a 64-bit keyed `BLAKE2b` MAC tag **in-band** directly inside each 32-token KV block's own quantized 3-bit indices (`packed_3bit` `uint8`) and FP16 L2 norms (`norms_fp16`), requiring **zero external sidecar bytes**:
- **Hybrid carrier subspace:** `56` tag bits in keyed pseudorandom FP16 norm mantissa LSBs (`<= 1 ULP <= 2^-10`, zero cosine distortion) + `8` tag bits in keyed pseudorandom 3-bit packed index LSBs (addressed directly in packed 3-byte words without unpacking).
- **Domain-separated binding:** `(tenant_id, model_weight_sha, sharing_group_id, skill_id, layer_idx, kind, block_idx, seq_offset, tensor_shapes, masked_packed_bytes, masked_norm_bytes)`.

### Live L4 Quality & Distortion Results (`Qwen/Qwen2.5-Coder-7B-Instruct`, 731-token multi-file repo)
- **Arm 1 (`BF16` baseline):** `16/16` (`100.0%`)
- **Arm 2 (`3-bit` Pre-RoPE `.kvimage`, unwatermarked):** `16/16` (`100.0%`)
- **Arm 3 (`3-bit` Pre-RoPE `.kvimage` + `KVMark` hybrid 64-bit):** **`16/16` (`100.0%`)**, with **`16/16` exact string-identical predictions** vs Arm 2.
- **Tensor distortion across all 28 layers (`1,288` blocks, `82,432` tag bits, `41,331` bits flipped):**
  - Mean Key cosine similarity: **`0.9999536`** (min layer: `0.9999471`)
  - Mean Value cosine similarity: **`0.9999529`** (min layer: `0.9999442`)

### Live 500-Trial Adversarial Tamper / Swap / Poisoning Audit
| Attack Class | Trials | Detected | False Negatives | Detection Rate |
| :--- | ---: | ---: | ---: | ---: |
| 1-bit flip in `packed_3bit` indices | 150 | 150 | 0 | `100.0%` |
| 1-bit flip in `norms_fp16` scales | 150 | 150 | 0 | `100.0%` |
| Cross-block / cross-layer / tenant / key swap | 100 | 100 | 0 | `100.0%` |
| HijackKV in-memory token splice poisoning | 100 | 100 | 0 | `100.0%` |
| **Total Adversarial** | **500** | **500** | **0** | **`100.0%`** |
| **Benign Clean Blocks (FPR Audit)** | **500** | **0 FP** | — | **`0.0%` FPR** |

- **Verification latency:** per-block p50 = **`0.1177 ms`** (`p95 = 0.1300 ms`), full 28-layer image (`1,288` blocks) = **`159.47 ms`** mean (`158.28 ms` min). Full-image embed time = `185.16 ms`.

---

## Proof B: `Isonomy` (`KVH-239`) — Constant-Time `B=16` Timing-Side-Channel Isolation

### Live L4 Timing Side-Channel Attack vs Defense (`N=200` Interleaved Probes: 100 HIT + 100 MISS)
Shared prefix = `1,024` tokens, probe suffix = `32` tokens (`1,056` total -> public bucket `2048`, `quantum_ms=5.0`, calibrated `target_release_ms=390.0 ms` from 20 offline MISS probes `p50=332.76 ms`, `p99=337.68 ms`).

| Mode | Hit Mean (`ms`) | Miss Mean (`ms`) | Attacker ROC-AUC | KS Stat (`D`) | KS `p`-value | Mutual Info (`bits`) | Target Overruns |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unprotected Shared-Prefix Cache** | `77.18 ± 1.44` | `341.66 ± 8.59` | **`1.0000`** | `1.000` | `1.55e-45` | **`1.0000`** | N/A |
| **KVHawk + `IsonomyScheduler`** | `390.0002 ± 0.00005` | `390.0002 ± 0.00005` | **`0.5589`** | `0.150` | **`0.1930`** | **`0.0270`** | **`0 / 200`** |

### Throughput Overhead (`B=16` Multi-Tenant Batch vs Single-Probe)
- **`B=16` Multi-Tenant Mixed Batch (12 HIT + 4 MISS, 16 lockstep decode steps = 256 tokens/batch):**
  - Unprotected: **`93.35 tok/s`** (`2742.42 ms` mean batch time)
  - `Isonomy`-protected (bucketed prefill `target=1735.0 ms` + GPU dummy-work padding + lockstep `B=16` decode): **`88.02 tok/s`** (`2908.55 ms` mean batch time)
  - **Exact `B=16` throughput overhead:** **`+6.06%`**
- **Single-Probe 50/50 Hit-Miss TTFT Overhead:** **`+86.23%`** (`209.42 ms` average unprotected vs `390.00 ms` constant-time bucket release).

---

## Honest Caveats & Operational Notes

1. **Fundamental TTFT vs Security Trade-off on Pure-Hit Single Probes:** Constant-time bucketed release necessarily holds a solo cache-hit probe until the miss-path bucket deadline (`77.2 ms -> 390.0 ms`, `+86.23%` on a 50/50 hit/miss mix). In multi-tenant `B=16` serving with mixed hits and misses plus multi-token decode, this cost amortizes cleanly to **`+6.06%`**.
2. **Full-Image CPU Verification Cost:** Single-block `KVMark` verification is fast (`0.118 ms` p50), while verifying all `1,288` blocks of a 28-layer `.kvimage` sequentially in Python takes `159.47 ms`. In production, full verification belongs at A2A ingestion / `.kvskill` mount time (or parallelized across CPU threads / spot-checked on hot blocks).
3. **Sub-microsecond Residual Jitter:** `Isonomy`'s hybrid sleep + busy-spin barrier aligns hit and miss release times to `50 ns` standard deviation (`KS p = 0.1930`, `AUC = 0.5589`). A network-level adversary with millions of samples could still probe microarchitectural power/thermal drift if GPU dummy-work kernels do not match exact prefill SM occupancy; `Isonomy` mitigates this with configurable `dummy_work_fn` and strict `sharing_group_id` isolation.
4. **Unit Tests & Integrity:** `tests/test_v120_kvmark_isonomy_cpu.py` passes `9/9` (`ZERO_TORCH_OK` verified, `assert "torch" not in sys.modules`), and `results/SHA256SUMS.txt` + `results/SHA256SUMS_v02.txt` remain `26/26 OK` untouched.
