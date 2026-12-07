# KVHawk v1.2.0 Play 4 Report: `TRQ-2Bit` (KVH-236) + `GaugeRoPE` (KVH-266) + `KroneckerAttn` (KVH-265)

**Can `TRQ-2Bit` + `GaugeRoPE` push `.kvimage` past the 3-bit floor to 2-bit without breaking long-context accuracy, and cut the `128 B/L/tok` MLA FP16 `k_pe` tax?**

## 1. Executive Summary & Honest Verdict

- **Hardware & Model**: Live Google Colab **NVIDIA A100-SXM4-40GB** (`Qwen/Qwen2.5-Coder-7B-Instruct`, `L=28`, `H_kv=4`, `D=128`), evaluated on **16 long-context codebase needle/code-QA tasks** across 4 realistic multi-module Python repositories (**mean context length: `14,152` tokens**, range `14,088–14,217` tokens, needle depths `8%–95%`).
- **2-Bit Cliff Proven & Rescued**: Naive 2-bit Lloyd-Max (`Arm 3`) suffers a total catastrophic collapse (**`0/16 = 0.0%`**, `mean KL = 15.3571`, `K_cos = 0.8514`). Adding per-channel mean centering + online 2-bit planar Givens rotation tree + `GaugeRoPE` SO(2) frequency-pair alignment (`Arm 4: TRQ-2Bit + GaugeRoPE`) rescues 2-bit to **`15/16 = 93.75%`** (`mean KL = 0.2949` — a **`52.1x` KL reduction**, **`+5.92 dB` K-SNR**) at **`7,616 B/tok`** (**`7.53x`** vs BF16, **`1.47x`** smaller than 3-bit).
- **Honest Verdict (Pure 2-Bit vs Hybrid 3-Bit K / 2-Bit V)**:
  - **Pure 2-bit (`TRQ-2Bit + GaugeRoPE`)** does **not** strictly match 3-bit on precision-critical exact code retrieval (`15/16` vs `16/16`, `mean KL = 0.2949` vs `0.0233`). On the single miss (`cobalt_compiler_q2`, depth `69%`), 2-bit K attention-score jitter caused the model to echo the identifier `SYMBOL_TABLE_MAGIC` instead of its literal value `SYM-3179-TAU`. Pure 2-bit is recommended for **cold archival / memory-starved NVMe tiering**, not as an unconditional replacement for 3-bit.
  - **Hybrid 3-bit K (`WHT + GaugeRoPE`) / 2-bit V (`TRQ-2Bit`) (`Arm 4b`)** achieves **`16/16 = 100.0%`** exact retrieval with **`mean KL = 0.0742`** (`4.0x` tighter than pure 2-bit) at **`9,408 B/tok`** (**`6.10x`** vs BF16, **`1.19x`** smaller than 3-bit). **Hybrid 3-bit K / 2-bit V is the recommended sub-3-bit production profile.**
- **MLA `k_pe` Tax**: Replacing `128 B/L/tok` FP16 `k_pe` + `194 B/L/tok` 3-bit `c_KV` (`324 B/L/tok` baseline) with `TRQ-2Bit c_KV` (`136 B`) + `GaugeRoPE TRQ-2Bit k_pe` (`18 B`) cuts MLA wire footprint to **`156 B/L/tok`** (**`2.08x`** reduction; **`7.11x`** `k_pe` tax cut). Kronecker-separable `k_pe` (`8x8` SVD + INT8) reaches **`160 B/L/tok`** (rank-1, `2.03x` reduction, but `cos = 0.8216` is too lossy on real keys) and **`180 B/L/tok`** (rank-2, `1.80x` reduction, `cos = 0.9429`).

---

## 2. Live GPU Benchmark Results (`Qwen/Qwen2.5-Coder-7B-Instruct`, 14.2K Context, A100-40GB)

| Arm | Exact Acc (16 tasks) | Mean KL vs BF16 | Median KL | Max KL | Bytes/Tok | Comp vs BF16 | Comp vs 3-Bit | K Cos / SNR (dB) | V Cos / SNR (dB) | GPU Q+DQ (ms, 14.2K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Lossless BF16 KV** | **16/16 (100.0%)** | `0.00000` | `0.00000` | `0.00000` | `57,344` | `1.00x` | `0.20x` | `1.0000` / `126.0` | `1.0000` / `118.0` | `0.01` |
| **Arm 2: KVHawk v1.0.0 3-bit WHT (`g=128`)** | **16/16 (100.0%)** | `0.02326` | `0.01149` | `0.11171` | `11,200` | `5.12x` | `1.00x` | `0.9873` / `16.51` | `0.9818` / `14.68` | `295.8` |
| **Arm 3: Naive 2-bit Control (no TRQ/center)** | **0/16 (0.0%)** | `15.3571` | `16.2530` | `21.7663` | `7,616` | `7.53x` | `1.47x` | `0.8514` / `5.34` | `0.9143` / `7.76` | `26.5` |
| **Arm 4: KVHawk `TRQ-2Bit` + `GaugeRoPE` (2-bit)** | **15/16 (93.75%)** | `0.29489` | `0.26919` | `1.11260` | `7,616` | `7.53x` | `1.47x` | `0.9585` / `11.26` | `0.9398` / `9.49` | `658.1` |
| **Arm 4b: Hybrid 3-bit K (`WHT+Gauge`) / 2-bit V (`TRQ`)** | **16/16 (100.0%)** | `0.07422` | `0.05220` | `0.32818` | `9,408` | `6.10x` | `1.19x` | `0.9873` / `16.54` | `0.9398` / `9.49` | `474.7` |

### Failure Analysis (Single Miss in Arm 4)
- **Task**: `cobalt_compiler_q2` (needle depth `69%`, context length `14,088` tokens).
- **Expected**: `SYM-3179-TAU` | **Arm 4 Predicted**: `SYMBOL_TABLE_MAGIC` (`KL = 0.4634`).
- **Arm 2 (3-bit) & Arm 4b (Hybrid 3b K / 2b V)**: Both predicted `"SYM-3179-TAU"` cleanly. This confirms that **Keys (`K`)** — not Values (`V`) — are the bottleneck for sub-3-bit exact long-context retrieval.

---

## 3. MLA `k_pe` Tax Elimination (`KroneckerAttn` + `GaugeRoPE` + `TRQ-2Bit`)

Reference baseline from `src/kvhawk/mla_kv_paging.py`: `MLA_3B_FP16KPE` (`kv_lora_rank=512`, `qk_rope_head_dim=64`) = **`324 B/L/tok`** (`194 B` 3-bit `c_KV` + `128 B` FP16 `k_pe` + `2 B` 4-byte align).

| MLA Wire Profile | `c_KV` (B/L/tok) | `k_pe` (B/L/tok) | Total Aligned (B/L/tok) | Reduction vs `324 B` | `k_pe` Tax Cut | Real 64D Key Cos / SNR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLA_3B_FP16KPE` (v1.0.0 baseline) | `194` | `128` | **`324`** | `1.00x` | `1.00x` | `1.0000` / lossless |
| `TRQ-2Bit c_KV + GaugeRoPE TRQ-2Bit k_pe` | `136` | `18` | **`156`** | **`2.08x`** | **`7.11x`** | `0.9585` / `11.26` |
| `TRQ-2Bit c_KV + Kronecker Rank-1 INT8 k_pe` | `136` | `22` | **`160`** | **`2.03x`** | **`5.82x`** | `0.8216` / `5.02` *(too lossy)* |
| `TRQ-2Bit c_KV + Kronecker Rank-2 INT8 k_pe` | `136` | `44` | **`180`** | **`1.80x`** | **`2.91x`** | `0.9429` / `9.74` |

---

## 4. Pack/Unpack Latency & Production Caveats

1. **CPU NumPy Reference (`src/kvhawk/sub3bit_trq.py`, `ZERO_TORCH_OK`)**:
   - Single-layer K (`4 heads x 14,217 tokens x 128 dims`) pack: **`505.3 ms`**, unpack: **`375.6 ms`**.
   - Metadata overhead per layer K: **`368 bytes`** (`256 B` FP16 channel mean + `112 B` packed 2-bit Givens angle tree — `< 0.03 B/tok` amortized at 14.2K tokens).
   - Full 28-layer K+V CPU reference projection: `~28.3 s` pack / `~21.0 s` unpack. Pure NumPy is for offline cartridge validation and unit tests; online serving requires a fused Triton/C++ butterfly + uint32 bit-pack kernel.
2. **GPU Eager PyTorch Overhead**:
   - Eager 7-stage Givens butterfly + angle fit took **`658.1 ms`** for the full 14.2K-token 28-layer KV cache on A100 (vs `295.8 ms` for eager 3-bit FWHT). Fusing the 2-bit angle lookup + Givens butterfly into a single Triton register-level kernel will eliminate the `7x` global memory round-trips.
3. **Suite Scope**:
   - The 16-task suite tests exact needle/code-constant retrieval at `~14.2K` tokens. Multi-hop synthesis and `64K–128K` context lengths may widen the `KL` gap between pure 2-bit (`0.295`) and hybrid 3-bit K / 2-bit V (`0.074`), further reinforcing **Hybrid 3-bit K / 2-bit V** as the safer default.

---

## 5. Artifacts & Verification

- Module: [`src/kvhawk/sub3bit_trq.py`](../src/kvhawk/sub3bit_trq.py) (`ZERO_TORCH_OK` verified).
- CPU Tests: [`tests/test_v120_sub3bit_trq_cpu.py`](../tests/test_v120_sub3bit_trq_cpu.py) (`12 passed in 0.84s`).
- Live GPU Benchmark: [`benchmarks/v120/eval_v120_sub3bit_trq.py`](../benchmarks/v120/eval_v120_sub3bit_trq.py).
- Raw Telemetry JSON: [`results/v120_sub3bit_trq_report.json`](v120_sub3bit_trq_report.json).
- Total A100 Benchmark Wall Time: `110.8 s` (session total ~7 min, `~1.27 CU` account delta — well within `<= 4.00 CU` budget).
