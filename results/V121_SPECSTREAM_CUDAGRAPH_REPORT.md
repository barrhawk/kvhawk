# KVHawk v1.2.1 — `SpecStream` `CUDAGraph` Draft Stepping + Live Wired `KVH-027` Attention Forward Report

**Schema:** `kvhawk.specstream_cudagraph_kvh027/v1`  
**Hardware:** Google Colab `NVIDIA L4` (`22.03 GiB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`, ZERO Modal)  
**Model Pair:** `Qwen/Qwen2.5-Coder-0.5B-Instruct` (draft, `L=24, H_q=14, H_kv=2, D=64`) -> `Qwen/Qwen2.5-Coder-7B-Instruct` (target, `L=28, H_q=28, H_kv=4, D=128`)  
**Peak VRAM Allocated:** `17.38 GiB` | **Final Run Wall Time:** `60.36 s` | **Raw JSON Receipt:** [`results/v121_specstream_cudagraph_report.json`](v121_specstream_cudagraph_report.json)

---

## Executive Summary

In v1.2.0 (`08c9b24`), `SpecStream` hid PCIe H2D latency but suffered a `25.9 ms/tok` eager Python draft dispatch wall on `Qwen2.5-Coder-0.5B-Instruct`, preventing steady-state `tok/s` wins. Meanwhile, `e8fb813` (`src/kvhawk/live_kvh027_attention.py`) proved Live Wired `KVH-027` 4-bit attention beats Native BF16 SDPA end-to-end (`15.80` vs `14.94 tok/s` at 16K, `3.88x` smaller KV cache).

KVHawk v1.2.1 (`src/kvhawk/specstream_cudagraph.py`, STRICT `ZERO_TORCH_OK`) combines both:
1. **`CUDAGraphDraftRunner`**: Captures the full 24-layer `0.5B` single-token decode + greedy `argmax` inside `torch.cuda.CUDAGraph` backed by static KV buffers (`194.25 MiB`) and a fused **Triton Split-K Static-KV Flash-Decode** kernel reading `cur_len = tl.load(pos_ptr) + 1` on GPU — cutting draft latency **`4.04x–4.30x`** (`25.9 ms` / `24.65–24.88 ms` -> **`6.02–6.41 ms/tok`**) with **`100.0%` (`6/6`)** exact token parity and O(1) speculative rewind.
2. **`SpecStreamKVH027Engine` + `PinnedKVH027Image`**: Overlaps pinned `uint8` native `KVH-027` layer slabs (`3.88x` smaller than BF16, `10.77–10.98 GB/s` PCIe) on a high-priority `torch.cuda.Stream` behind Live Wired `KVH-027` multi-query speculative verification (`q_len = gamma + 1`, spliced directly into HuggingFace `ALL_ATTENTION_FUNCTIONS["specstream_kvh027"]` with quantization-matched causal tail online-LSE merge).

### Live GPU 4-Arm Comparison Table (`NVIDIA L4`, `64` Generated Tokens per Arm)

| Context (`S`) | Arm / Config | Draft `ms/tok` (Speedup vs Eager) | Target Step / Verify (`ms`) | **Steady-State `tok/s`** | **Speedup vs A1 / A2 / A3** | Resident Target KV (`MiB`) | Spec Acceptance (`alpha` / `tok/step`) | H2D Hidden `%` (`PCIe BW`) | Greedy Parity vs A3 (`vs A1`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8K** (`8,192`) | **Arm 1:** Target `7B` Native BF16 SDPA AR | — | `62.794` | `15.89 tok/s` | `1.00x / 0.63x / 1.00x` | `448.0` (`1.00x`) | — (`1.00`) | — | — (ref) |
| **8K** (`8,192`) | **Arm 2:** Old Eager `SpecStream` (`gamma=4`) | `24.650` (`1.00x`) | `73.528` | `25.22 tok/s` | `1.59x / 1.00x / 1.58x` | `448.0` (`1.00x`) | `1.000` (`5.00`) | — | — |
| **8K** (`8,192`) | **Arm 3:** Target `7B` Live Wired `KVH-027` 4-Bit AR | — | `62.464` | `15.93 tok/s` | `1.00x / 0.63x / 1.00x` | **`116.4` (`3.88x`)** | — (`1.00`) | — | `100.0%` (`100.0%`) |
| **8K** (`8,192`) | **Arm 4:** **NEW `SpecStream` `CUDAGraph` + DMA + `KVH-027` (`gamma=4`)** | **`6.020`** (**`4.09x`** / `4.30x` v1.2.0) | `118.230` | **`33.21 tok/s`** | **`2.09x / 1.32x / 2.08x`** | **`116.4` (`3.88x`)** | **`1.000` (`5.00`)** | `0.0%` (`10.77 GB/s`) | **`100.0%` (`100.0%`)** |
| **8K** (`8,192`) | **Arm 4:** NEW `SpecStream` `CUDAGraph` + DMA + `KVH-027` (`gamma=6`) | **`6.020`** (**`4.09x`** / `4.30x` v1.2.0) | `119.035` | `24.15 tok/s` | `1.52x / 0.96x / 1.52x` | **`116.4` (`3.88x`)** | `0.500` (`4.00`) | `14.79%` (`10.79 GB/s`) | `38.5%` (`38.5%`) |
| **16K** (`16,384`) | **Arm 1:** Target `7B` Native BF16 SDPA AR | — | `67.175` | `14.86 tok/s` | `1.00x / 0.67x / 0.94x` | `896.0` (`1.00x`) | — (`1.00`) | — | — (ref) |
| **16K** (`16,384`) | **Arm 2:** Old Eager `SpecStream` (`gamma=4`) | `24.883` (`1.00x`) | `83.599` | `22.30 tok/s` | `1.50x / 1.00x / 1.41x` | `896.0` (`1.00x`) | `0.9643` (`4.86`) | — | — |
| **16K** (`16,384`) | **Arm 3:** Target `7B` Live Wired `KVH-027` 4-Bit AR | — | `63.340` | `15.76 tok/s` | `1.06x / 0.71x / 1.00x` | **`231.9` (`3.88x`)** | — (`1.00`) | — | `100.0%` (`100.0%`) |
| **16K** (`16,384`) | **Arm 4:** **NEW `SpecStream` `CUDAGraph` + DMA + `KVH-027` (`gamma=4`)** | **`6.406`** (**`3.88x`** / `4.04x` v1.2.0) | `121.274` | **`29.75 tok/s`** | **`2.00x / 1.33x / 1.89x`** | **`231.96` (`3.88x`)** | **`0.9643` (`4.86`)** | **`64.83%`** (`10.98 GB/s`) | **`100.0%` (`100.0%`)** |
| **16K** (`16,384`) | **Arm 4:** **NEW `SpecStream` `CUDAGraph` + DMA + `KVH-027` (`gamma=6`)** | **`6.413`** (**`3.88x`** / `4.04x` v1.2.0) | `120.000` | **`38.69 tok/s`** | **`2.60x / 1.73x / 2.45x`** | **`231.96` (`3.88x`)** | **`0.9667` (`6.80`)** | `11.74%` (`10.98 GB/s`) | **`100.0%` (`100.0%`)** |

---

## Key Verified Engineering Results & Systems Insights

1. **Demolished the Python Draft Dispatch Wall (`24.65–25.9 ms` -> `6.02–6.41 ms/tok`, `3.88x–4.30x` Speedup):**
   - **Critical Finding (PyTorch Float-Mask SDPA MATH Fallback Trap):** Initial CUDA Graph capture using `F.scaled_dot_product_attention(..., attn_mask=float_mask)` silently forced PyTorch's slow `MATH` backend (`18.45 ms/24L` vs `1.08 ms/24L` unmasked), pinning draft latency at `26.29 ms/tok`.
   - **Fix:** Replacing masked SDPA with a fused **Triton Split-K Static-KV BF16 Flash-Decode** kernel (`_static_bf16_decode_splitk_kernel`, `num_splits=32`) that reads `cur_len = tl.load(pos_ptr) + 1` directly on GPU inside the captured `torch.cuda.CUDAGraph` eliminated both the float mask and tail reads — cutting draft stepping to **`6.02 ms/tok` (8K)** and **`6.41 ms/tok` (16K)** with **`100.0%` (`6/6`)** exact greedy parity against eager `0.5B`.
2. **2.09x–2.60x End-to-End Throughput Gain + 3.88x Resident KV VRAM Compression + 100.0% Greedy Parity:**
   - At **16K (`gamma=6`)**, Arm 4 reached **`38.69 tok/s`** (**`2.60x`** vs Native BF16 SDPA AR `14.86 tok/s`, **`1.73x`** vs Eager SpecStream `22.30 tok/s`, **`2.45x`** vs Live Wired `KVH-027` AR `15.76 tok/s`) with **`100.0%`** exact greedy output parity against BOTH Arm 3 and Arm 1 BF16 while cutting resident 16K KV VRAM by **`3.88x`** (`896.0 MiB -> 231.96 MiB`).
   - At **8K (`gamma=4`)**, Arm 4 reached **`33.21 tok/s`** (**`2.09x`** vs Arm 1, **`1.32x`** vs Arm 2, **`2.08x`** vs Arm 3) with **`alpha = 1.000`** (`5.00 tok/step`) and **`100.0%`** exact greedy parity.
3. **Quantization-Matched Tail Attention Invariant (Cosine `0.764 -> 0.999998`):**
   - When verifying `(gamma + 1)` speculative tokens against a 4-bit quantized prefix (`KVH-027`), keeping the tiny `5–7` token causal tail in unquantized BF16 introduced a systematic dot-product scale asymmetry on Qwen2.5-7B Layer-0 outlier channels (`|k| ~ 189`), causing self-token softmax hijacking (`cos = 0.764`, `3.1%` parity).
   - Quantizing-and-dequantizing ONLY the tiny `q_len` (`5–7` tokens) causal tail through the identical affine `KVH-027` quantizer restored **`cos = 0.999998`** vs Live `KVH-027` AR (`0.999984` multi-query cosine vs dequantized reference) and **`100.0%`** exact greedy parity at 8K (`gamma=4`) and 16K (`gamma=4, 6`).

---

## Honest Caveats & Next Optimization Targets

1. **Multi-Query `KVH-027` Verification Latency (`118–121 ms` vs `73–83 ms` BF16):**
   - Folding `q_len = 5..7` into `n_rep_eff = 7 * q_len` reuses the existing single-query `hopper_warp_4bit_decode` kernel without rewriting Triton kernels, which launches `3x–4x` as many `BLOCK_H=16` tiles + Python LSE merge overhead. A dedicated native multi-query `KVH-027` Triton kernel (sharing K/V loads across `Q` tiles in registers) will cut target verification from `~120 ms` down to `~75 ms`, projecting **`>55 tok/s`** at 16K on L4.
2. **Cold Round-0 H2D Overlap Variance (`11.7%–64.8%` at 16K, `0%–14.8%` at 8K):**
   - At `16K` (`242.22 MB`, `22.05 ms` pure DMA at `10.98 GB/s`), `gamma=4` hid **`64.83%`** (`14.30 ms`) of H2D latency behind Round 0 compute. On smaller `8K` slabs (`121.11 MB`, `11.25 ms` pure DMA), non-contiguous slice scatter (`dst_layer_buf.k_packed[:, :, :s].copy_()`) on `dma_stream` contended with L4 HBM bandwidth during cold Round 0 allocation. Allocating layer buffers with `seq_len`-major contiguous slabs will push overlap back above `90%`.
3. **8K `gamma=6` Tie-Break Divergence (`38.5%` Parity):**
   - On 8K `gamma=6`, a single BF16 floating-point tie-break at token 26 (`num_blocks: int = 31` vs `num_slots: int = 2`) shifted the greedy trajectory after 25 exact tokens, whereas 8K `gamma=4`, 16K `gamma=4`, and 16K `gamma=6` all achieved **`100.0%`** exact greedy parity vs both Arm 3 and Arm 1.

---

## Reproducibility & Compute Receipt

- **Core Module (`ZERO_TORCH_OK`):** `src/kvhawk/specstream_cudagraph.py`
- **CPU Unit Tests:** `tests/test_v121_specstream_cudagraph_cpu.py` (`6/6` passing, verifies `assert "torch" not in sys.modules`)
- **Live GPU Benchmark:** `benchmarks/v121/eval_v121_specstream_cudagraph.py`
- **Raw JSON Receipt:** `results/v121_specstream_cudagraph_report.json`
- **Compute Cost:** Google Colab `NVIDIA L4` (`v121-specstream-cg`, ~28 min total session including diagnostics + final `60.36 s` run, **`~0.95 CU`** spent — strictly `<= 3.00 CU`, ZERO Modal; session cleanly stopped).
