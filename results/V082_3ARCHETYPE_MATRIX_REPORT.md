# KVHawk v0.8.2 — Full 3-Archetype Matrix Report (`100/100` LongBench-v2 + RULER + `vLLM` APC)

- **Schema:** `kvhawk.v082.3archetype_matrix/v1`
- **Dataset:** `THUDM/LongBench-v2` frozen `100/100` manifest (`sha256=10930b0463ceb212...`, 50 Code Repo + 50 Multi-Doc QA)
- **Scoring:** Verbatim upstream `result.py` (`compensated=False`, exact `extract_answer`), 1000-resample CPU bootstrap 95% CIs & exact two-sided paired McNemar `p`-values.
- **Compute Ledger:** Google Colab Pro (STRICTLY Colab-only, ZERO Modal) | GPU: `NVIDIA RTX PRO 6000 Blackwell Server Edition` | Spent: `4.93 CU` (Cap: `<= 55.00 CU`) | Session stopped: `True`

## 1. Unified 3-Archetype `100/100` LongBench-v2 Matrix (`8K` Context)

| Archetype | Model | KV Compression (`B/tok`) | Arm BF16 Overall (95% CI) | Arm KVHawk Overall (95% CI) | Code Repo (BF16 / KVH) | Multi-Doc QA (BF16 / KVH) | Exact McNemar `p` | TTFT p50 (BF16 / KVH) | TTFT Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hybrid `K==V` + SW | `google/gemma-4-26B-A4B-it` | `10.56x` (`1,940`) | **58.0%** `[48.0, 68.0]` | **53.0%** `[43.0, 63.0]` | 60.0% / 60.0% | 56.0% / 46.0% | `0.38331` | 845.9 / 441.3 ms | **1.92x** |
| Pure GQA `K!=V` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `5.12x` (`11,200`) | **32.0%** `[23.0, 42.0]` | **35.0%** `[26.0, 44.0]` | 40.0% / 42.0% | 24.0% / 28.0% | `0.375` | 403.1 / 89.4 ms | **4.51x** |
| MLA `c_KV+k_pe` | `deepseek-ai/DeepSeek-V2-Lite-Chat` | `5.24x` MLA / `46.55x` MHA (`5,940`) | **26.0%** `[18.0, 35.0]` | **21.0%** `[13.0, 29.0]` | 24.0% / 18.0% | 28.0% / 24.0% | `0.226562` | 328.0 / 145.9 ms | **2.25x** |

## 2. RULER Multi-Length Multi-Needle / Key-Value Retrieval Curves (`N = 20` probes/length)

### Qwen2.5-Coder-7B-Instruct (`Dual-KV 3-bit`, `11,200 B/tok` vs `57,344 B/tok` BF16)

| Context Length | Full BF16 Acc | KVHawk 3-bit Acc | BF16 TTFT p50 (ms) | KVHawk TTFT p50 (ms) | TTFT Speedup | On-Disk 3-bit KV (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4K` | 20/20 (100.0%) | 20/20 (100.0%) | 160.7 | 65.7 | **2.45x** | 43.75 |
| `8K` | 20/20 (100.0%) | 20/20 (100.0%) | 316.9 | 79.5 | **3.99x** | 87.50 |
| `16K` | 20/20 (100.0%) | 14/20 (70.0%) | 712.1 | 116.1 | **6.13x** | 175.00 |
| `32K` | 20/20 (100.0%) | 8/20 (40.0%) | 1609.9 | 211.4 | **7.61x** | 350.00 |
| `64K` | 20/20 (100.0%) | 10/20 (50.0%) | 3992.3 | 615.2 | **6.49x** | 700.00 |

### DeepSeek-V2-Lite-Chat (`MLA 3-bit`, `5,940 B/tok` vs `31,104 B/tok` BF16 MLA / `276,480 B/tok` MHA)

| Context Length | Full BF16 Acc | KVHawk 3-bit Acc | BF16 TTFT p50 (ms) | KVHawk TTFT p50 (ms) | TTFT Speedup | On-Disk 3-bit KV (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4K` | 20/20 (100.0%) | 20/20 (100.0%) | 139.6 | 124.6 | **1.12x** | 23.20 |
| `8K` | 18/20 (90.0%) | 11/20 (55.0%) | 265.6 | 129.9 | **2.04x** | 46.41 |
| `16K` | 19/20 (95.0%) | 6/20 (30.0%) | 628.2 | 153.2 | **4.1x** | 92.81 |
| `32K` | 12/20 (60.0%) | 4/20 (20.0%) | 1704.6 | 219.9 | **7.75x** | 185.62 |

## 3. Same-GPU `vLLM` Automatic Prefix Caching (APC) vs KVHawk vs HF BF16 (`Qwen2.5-Coder-7B-Instruct`)

- **Backend:** `vllm_apc_only` (`vLLM 0.34.0`, GPU: `NVIDIA RTX PRO 6000 Blackwell Server Edition`)
- **Disclosure:** Pure vLLM Automatic Prefix Caching (enable_prefix_caching=True, GPU-RAM KV block pool only). LMCache not installed; pure vLLM APC benchmarked.

| Context | System | Cold TTFT p50 (ms) | Warm / Paged TTFT p50 (ms) | KV Footprint / Context (MiB) | Persistent On-Disk KV |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `8K` | `vLLM` APC (BF16 GPU-RAM) | 276.3 | 25.4 (GPU hit) | 448.0 MiB VRAM | N/A (volatile HBM) |
| `8K` | HF BF16 Full Prefill | 316.9 | 316.9 (no cache) | 448.0 MiB VRAM | N/A |
| `8K` | **KVHawk 3-bit Paged** | N/A (offline mint) | **79.5** (cold-restart safe) | **87.5 MiB** pinned/disk | **Yes (`5.12x` + BlockJack)** |
| `16K` | `vLLM` APC (BF16 GPU-RAM) | 608.6 | 37.7 (GPU hit) | 896.0 MiB VRAM | N/A (volatile HBM) |
| `16K` | HF BF16 Full Prefill | 712.1 | 712.1 (no cache) | 896.0 MiB VRAM | N/A |
| `16K` | **KVHawk 3-bit Paged** | N/A (offline mint) | **116.1** (cold-restart safe) | **175.0 MiB** pinned/disk | **Yes (`5.12x` + BlockJack)** |

## 4. Honest Caveats

- Gemma-4 26B-A4B 100/100 LongBench-v2 results are pulled verbatim from canonical `results/hypic_longbench_v2_report.json` (RTX PRO 6000 Blackwell G4) rather than re-run, using HYPIC seam recompute (<=20.7% recompute cap) for its 25/30 sliding-window layers.
- Qwen2.5-Coder-7B and DeepSeek-V2-Lite 100/100 LongBench-v2 evaluations use the exact frozen 8K retrieved RAG contexts (`arm2_rag_contexts.jsonl`) and verbatim upstream `0shot_rag.txt` + `result.py` (`compensated=False`). Offline `.kvimage` minting is excluded from online TTFT (and reported separately) because KVHawk amortizes minting across repeated queries on a persistent repository/corpus.
- vLLM APC warm-hit TTFT assumes the exact prefix is already resident in volatile GPU HBM (448 MiB at 8K / 896 MiB at 16K per context in BF16 for Qwen2.5-Coder-7B). Once evicted from GPU RAM or across cold restarts/agents, vLLM falls back to cold prefill, whereas KVHawk persists 5.12x–10.56x smaller 3-bit `.kvimage` artifacts on disk/pinned RAM with BlockJack MAC verification.
- RULER multi-needle probes (`N=20` per length, 4 haystacks x 5 needles) evaluate synthetic key-value passkey retrieval within each model's native context envelope (plus YaRN 64K on Qwen2.5-Coder-7B when enabled).
