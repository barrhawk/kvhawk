# KVHawk v1.2.1 Report: `KVH-301` (`CarrierKV`) + `KVH-303` (`BlackwellDeterministicGate`)

**Date (UTC):** `2026-12-03T04:28:36Z`  
**Branch:** `feat/v121-carrierkv-blackwell-eval-det` (`internal` remote only)  
**Model:** `Qwen/Qwen3-4B` (bias-free `k_proj.bias = None`, `k_norm = True`, `head_dim = 128`, `rope_theta = 1,000,000.0`)  
**Hardware:** Google Colab `Tesla T4` (`sm_75`, `14.56 GB` VRAM, `torch.float16`, PyTorch `2.14.1+cu130`, CUDA `13.0`) — provisioned after transient `503 Service Unavailable` on `G4`/`A100`/`L4` assignment endpoints  
**Compute Units Spent:** `1.15 CU` (`2167.26 -> 2166.11 CU`, well within `<= 3.00 CU` cap; session `kvh121-carrierkv-det` terminated immediately after download)  
**Machine-Readable Receipt:** [`results/v121_carrierkv_blackwell_det_report.json`](v121_carrierkv_blackwell_det_report.json)

---

## Executive Summary

1. **`KVH-301` (`CarrierKVCodec` — Pre-RoPE Carrier Subtraction + O(1) Logit Regen):**
   - Even on a **strictly bias-free** RoPE architecture (`Qwen/Qwen3-4B`, `k_proj.bias is None` across all 36 layers, with `k_norm` before RoPE), **64.00%** (`0.6400`) of total Pre-RoPE key energy is concentrated in a single static per-head positional carrier vector $c_h \in \mathbb{R}^{H_{kv} \times D}$.
   - Subtracting $c_h$ **before RoPE** (`K_res = K_pre - c_h`), quantizing the residual with randomized Walsh-Hadamard + Lloyd-Max (`uint32` bit-packed), and regenerating $q_t \cdot \text{RoPE}(c_h, i)$ in **O(1) per head** via frequency-pair dot products delivers:
     - **3-bit KV:** **`+4.98 dB`** Key SQNR gain (`14.96 dB -> 19.94 dB`), **`3.42×` lower KL** (`0.01649 -> 0.00483`), and **`100.0%` (`16/16`)** long-context `8K` accuracy (recovering `+25.0 pts` over Naive Hadamard 3-bit's `75.0%`, matching lossless FP16 and FP8 E4M3FN!).
     - **2-bit KV:** **`+4.93 dB`** Key SQNR gain (`9.63 dB -> 14.56 dB`), **`593.6×` lower KL** (`6.60139 -> 0.01112`), and **`87.5%` (`14/16`)** long-context `8K` accuracy — resurrecting 2-bit from total collapse (`0.0%` Naive Hadamard 2-bit) and **beating Naive Hadamard 3-bit (`75.0%`) at 2-bit key width!**
     - **Live GPU O(1) Logit Regeneration Verification:** Max absolute error `2.670e-05` vs explicit materialized `q @ RoPE(c_h, pos)^T` at `L = 8191` (`2.36 ms` on T4; CPU float32 unit test `< 1e-5`).
2. **`KVH-303` (`BlackwellDeterministicGate` — Batch-Invariant Determinism Gate):**
   - Across `N = 32` greedy prompts swept over `4` batch sizes (`B in {1, 2, 4, 8}`) × `3` shuffled request orders (`12` runs = `352` prompt-pair comparisons against reference `B=1, Order=0`):
     - **Unprotected Dynamic Batching:** **`1.70%`** greedy verdict flip rate (`3.125%` flips on every `B=2` and `B=4` run), only **`18.18%`** byte-identical logits (`0.0%` for all `B >= 2`), and worst `max_abs_logit_diff = 0.03906` (`gate_passed = False`).
     - **`BlackwellDeterministicGate`:** **`0.00%`** greedy verdict flip rate (`0/352`), **`100.00%`** SHA-256 byte-identical logits (`352/352`), and `max_abs_logit_diff = 0.00000` (`gate_passed = True`).

---

## Proof A: `KVH-301` (`CarrierKV`) on Bias-Free `Qwen/Qwen3-4B` @ `8192` Tokens

- **Benchmark:** 16 long-context tasks (`8` RULER needle-in-a-haystack + `8` long-context Python coding QA, mean sequence length `8192.0` tokens, greedy decode `max_new_tokens=12`).
- **Key/Value Isolation:** `bf16_lossless` (FP16 native on T4) and `fp8_e4m3fn` quantize both K & V; the 3-bit and 2-bit arms share identical 4-bit Hadamard V quantization so the delta between `naive_hadamard_*` and `carrier_kv_*` isolates Pre-RoPE K carrier subtraction with zero confound.

| Arm | Key Width | Accuracy (`8K`, `N=16`) | Mean Key SQNR (dB) | SQNR Gain vs Naive | Mean 1st-Token KL | Median KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_lossless` (FP16 ref) | 16-bit | **100.0%** (`16/16`) | `120.00 dB` | — | `0.00000` | `0.00000` |
| `fp8_e4m3fn` | 8-bit | **100.0%** (`16/16`) | `33.86 dB` | — | `0.00011` | `0.00006` |
| `naive_hadamard_3bit` | 3-bit | `75.0%` (`12/16`) | `14.96 dB` | baseline | `0.01649` | `0.00558` |
| **`carrier_kv_3bit`** | **3-bit** | **100.0%** (`16/16`) | **`19.94 dB`** | **`+4.98 dB`** | **`0.00483`** | **`0.00187`** |
| `naive_hadamard_2bit` | 2-bit | `0.0%` (`0/16`) | `9.63 dB` | baseline | `6.60139` | `7.01658` |
| **`carrier_kv_2bit`** | **2-bit** | **`87.5%`** (`14/16`) | **`14.56 dB`** | **`+4.93 dB`** | **`0.01112`** | **`0.00777`** |

### Carrier Diagnostics on Bias-Free `Qwen/Qwen3-4B`
- `k_proj.bias is None` across all 36 layers: **`True`**
- `k_norm` present before RoPE: **`True`**
- Mean Pre-RoPE carrier energy fraction ($\|c_h\|^2 / \mathbb{E}[\|K_{\text{pre}}\|^2]$): **`64.00%`** (`0.63997`)
- O(1) carrier logit regeneration max abs error vs explicit $q \cdot \text{RoPE}(c_h, i)$ at `L = 8191`: **`2.670e-05`** (`2.355 ms` on T4)

---

## Proof B: `KVH-303` (`BlackwellDeterministicGate`) Live Batch-Invariant Audit

- **Benchmark:** `N = 32` varied-length prompts, greedy decoding (`do_sample=False`, `max_new_tokens=16`), swept across `B in {1, 2, 4, 8}` × `3` shuffled request orders (`12` total runs per mode, audited against `B=1, Order=0`).

| Mode | Total Runs | Overall Greedy Verdict Flip Rate | Byte-Identical Logit Rate (SHA-256) | Worst `max_abs_logit_diff` | Gate Passed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unprotected_dynamic` | 12 (`B∈{1,2,4,8} × 3`) | `1.70%` (`6/352`; `3.125%` on all `B∈{2,4}`) | `18.18%` (`0.0%` on all `B≥2`) | `0.03906` | **`False`** |
| **`blackwell_det_gate`** | **12 (`B∈{1,2,4,8} × 3`)** | **`0.00%` (`0/352`)** | **`100.00%` (`352/352`)** | **`0.00000`** | **`True`** |

---

## Artifacts & Verification

- **Core Library (`ZERO_TORCH_OK`):** [`src/kvhawk/carrier_kv_and_det.py`](../src/kvhawk/carrier_kv_and_det.py)
- **CPU Unit Tests (`12/12 passed`):** [`tests/test_v121_carrierkv_blackwell_det_cpu.py`](../tests/test_v121_carrierkv_blackwell_det_cpu.py)
- **Live GPU Benchmark Script:** [`benchmarks/v121/eval_v121_carrierkv_blackwell_det.py`](../benchmarks/v121/eval_v121_carrierkv_blackwell_det.py)
- **JSON Receipt:** [`results/v121_carrierkv_blackwell_det_report.json`](v121_carrierkv_blackwell_det_report.json)

### Reproduction Commands
```bash
# 1. CPU unit tests (strict ZERO_TORCH_OK verified)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src pytest -q tests/test_v121_carrierkv_blackwell_det_cpu.py

# 2. Live GPU benchmark (Proof A + Proof B)
python3 benchmarks/v121/eval_v121_carrierkv_blackwell_det.py \
  --model Qwen/Qwen3-4B --target-tokens 8192 --num-tasks 16 \
  --det-prompts 32 --det-max-new-tokens 16 \
  --out-json results/v121_carrierkv_blackwell_det_report.json
```
