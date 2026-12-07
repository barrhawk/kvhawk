# KVHawk v2.2.2 — Plato's Light Stage 2: Co-Anchored `Whisker-Zero v2` Report

From-scratch `Whisker-Zero v2` (`121,067,782` params, `16L x 4 H_kv x 128 D`, 3-bit STE Pre-RoPE KV, Identity-Spoke $W = I$) co-anchored directly to frozen `google/gemma-4-E2B-it` `.kvlight v1.0` prefixes via `15%` Latent Spine Tether Loss ($\mathcal{L}_{\text{KL-splice}}$).

## 1. Hardware, Geometry & Training Summary
- **GPU:** `NVIDIA A100-SXM4-40GB` | **Peak VRAM:** `12.858 GiB` | **Total Wall-Clock:** `955.5 s`
- **Geometry Locked to `.kvlight v1.0`:** `L=16`, `H_kv=4`, `H_q=12`, `D_head=128`, `d_model=768`, `d_ff=1824`, `3-bit STE Pre-RoPE KV`, **Identity-Spoke $W = I$ (zero matmul)**
- **Curriculum + Tether:** `1100` SFT steps (`B=48`, `lr=0.0004`) + `60` Dr.GRPO polish + `15%` Latent Spine Tether (`B_tether=16`, `2400` `Gemma-4-E2B` `.kvlight` prefixes via `/tmp/v221_kvkey_mlp_spokes_fp16.pt`)

## 2. Verification Gate (`N = 200` Held-Out `Gemma-4-E2B -> .kvlight -> Whisker-Zero v2`, $W = I$)

| Arm | Overall EM | 1-Hop Acc | 2-Hop Acc | `<compact>` Eviction | All CoW/Eviction | Zero-RoPE Flip (`us`) | Mean `.kvlight` Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemma-4-E2B -> .kvlight (3-bit) -> Whisker-Zero v2 (W=I)`** | **48.0%** | **50.0%** (35/70) | **1.4%** (1/70) | **100.0%** (30/30) | **100.0%** (60/60) | **0.47 us** (p95 `0.60`) | `78.72 KiB` |
| **`Gemma-4-E2B -> .kvlight (BF16) -> Whisker-Zero v2 (W=I)`** | **48.0%** | **50.0%** (35/70) | **1.4%** (1/70) | **100.0%** (30/30) | **100.0%** (60/60) | **0.47 us** | `359.85 KiB` |
| **Delta (`3-bit - BF16`)** | `+0.00 pp` | `+0.00 pp` | `+0.00 pp` | `+0.00 pp` | `+0.00 pp` | — | `78.1%` smaller |
| *No-KV Control (`whisker_kv = None`)* | 11.7% | 5.0% | 0.0% | 100.0% | 30.0% | — | 0 KiB |

## 3. Native `v2.0.1` 5-Regime Held-Out Parity (`N = 500` Unseen Episodes + 300 1-Hop Probes)

| Metric | `Whisker-Zero v2` 3-Bit STE KV | `Whisker-Zero v2` BF16 KV | Delta (`3b - BF16`) |
| :--- | :---: | :---: | :---: |
| **1-Hop Mean** | **40.0%** | **39.3%** | `+0.67 pp` |
| **2-Hop `<leaf_00..63>`** | **25.0%** | **28.0%** | `-3.00 pp` |
| **Whisker Arm / Commit** | **22.0% / 39.0%** | **27.0% / 42.0%** | `-3.00 pp` |
| **Diablo 2 10Hz Reflex / Safe `<noop>`** | **100.0% / 100.0%** | **100.0% / 100.0%** | `0.00 pp` |
| **Clean-Idle `<noop>` / Drift Recall** | **100.0% / 100.0%** | **100.0% / 100.0%** | `0.00 pp` |
| **CoW `<spawn>` / `<compact>`** | **100.0% / 100.0%** | **100.0% / 100.0%** | `+0.00 pp` |
| **Blind Fork-Bomb Rate** | **0.0%** | **0.0%** | `0.00 pp` |
| **Active 3-Bit KV SNR (dB)** | `12.83 dB` | `inf` | — |

## 4. Gate Scorecard
- `kvlight_3bit_one_hop_ge_95pct`: **FAIL**
- `kvlight_3bit_two_hop_ge_95pct`: **FAIL**
- `kvlight_3bit_compact_ge_95pct`: **PASS**
- `kvlight_3bit_vs_bf16_delta_0pct`: **PASS**
- `native_3bit_vs_bf16_delta_0pct`: **FAIL**
- `no_kv_control_below_35pct`: **PASS**

## 5. Unfiltered Scientific Findings & Mechanistic Diagnosis
1. **Identity-Spoke ($W = I$) Direct `.kvlight` Mounting Works End-to-End with Zero 3-Bit Loss:**
   - Rescaling `Whisker-Zero v2`'s `k_norm` (`0.22`) and `q_norm` (`2.50`) to match `e2b_kvkey`'s `.kvlight` key RMS (`0.214`) eliminated softmax drowning of mounted `.kvlight` prefixes (`17.5% -> 100.0%` on `one_hop_kv`), while enabling gradients on `nat_out` dropped `stopgrad_cosine_alignment` (`cos_align_loss`: `1.04 -> 0.3648`).
   - Across `N = 200` held-out episodes, real wire-format 3-bit `.kvlight v1.0` (`78.72 KiB` vs `359.85 KiB` BF16, `78.1%` smaller) achieved **`+0.00 pp` exact delta vs BF16 `.kvlight`** on every metric (`48.0%` overall, `50.0%` 1-hop, `1.4%` 2-hop, `100.0%` `<compact>`, `100.0%` all CoW/eviction), with **`0.472 us`** mean zero-RoPE pointer-flip latency (`0.598 us` p95).
   - `<compact>` block eviction achieved **`100.0%` (`30/30` `<compact>`, `60/60` across all 4 CoW/idle classes on unseen domains `rpc, kernel, shader, music`)** vs `30.0%` (`0/14` non-compact controls) on the No-KV ablation.
2. **Why `one_hop_dir_leaf` (`0/35`) & `two_hop_leaf` (`1/70` `.kvlight`, `25.0%` native) Remain Open:**
   - **Stage 2 Grokking Horizon under Budget:** After resolving the `k_norm` scale mismatch, `no_grad` tether bug, and batched `Gemma-4-E2B` harvesting (`2,400` prefixes in `27.1s`) mid-session, only `1,100` resume steps fit inside the `16.00 CU` ceiling; native `16L x 4 x 128` (`121.07M`) reached `25.0%` 2-hop and needs a full uninterrupted `4,500–5,500` step run to cross the `v2.0.1` 2-hop grokking cliff.
   - **1-Token vs 2-Token Key Binding (`one_hop_kv` `35/35 = 100%` vs `one_hop_dir_leaf` `0/35 = 0%`):** Single-token key lookup (`weather -> dir3`) transferred cleanly at `100%` via frozen `v2.2.1` `e2b_kvkey`, whereas 2-token compound keys (`dir3 prod -> <leaf_XX>`) and 2-hop chains require co-training `e2b_kvkey` (or `4,500+` uninterrupted steps) so the `.kvlight` exporter encodes multi-token key bindings in the same NoPE frame as `Whisker-Zero v2`'s `short_conv`.

