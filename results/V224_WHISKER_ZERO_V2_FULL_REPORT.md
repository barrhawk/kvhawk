# KVHawk v2.2.4 — Plato's Light Full Curriculum: `Whisker-Zero v2` + `v2.2.3` Cross-Band Spoke

From-scratch `Whisker-Zero v2` (`121,067,782` params, `16L x 4 H_kv x 128 D`, 3-bit STE Pre-RoPE KV, Identity-Spoke $W = I$) co-anchored to `google/gemma-4-E2B-it` `.kvlight v1.0` via co-trained `v2.2.3` `CrossBandResidualMLPSpoke` (`lr=0.0001`) and teacher-gated Latent Spine Tether Loss.

## 1. Hardware, Geometry & Training Summary
- **GPU:** `NVIDIA A100-SXM4-40GB` | **Peak VRAM:** `13.619 GiB` | **Total Wall-Clock:** `3932.3 s`
- **Geometry Locked to `.kvlight v1.0`:** `L=16`, `H_kv=4`, `H_q=12`, `D_head=128`, `d_model=768`, `d_ff=1824`, `3-bit STE Pre-RoPE KV`, **Identity-Spoke $W = I$**
- **Spoke:** `kvhawk.kvkey_crossband_mlp/v1.0` (`is_crossband=True`, `train_write_heads=True`, source `/tmp/v223_artifacts/v223_kvkey_crossband_fp16.pt`)
- **Curriculum + Tether:** `5000` uninterrupted SFT steps (`B=64`, `lr=0.0004`) + `80` Dr.GRPO+Replay polish (`selected=post_grpo`) | Tether `B_tether=24`, `max_nat_items=16`, `3600` prefixes, gated `kl_splice` (`0.0 -> 0.15` above 80% native probe)

## 2. Verification Gate (`N = 200` Held-Out `Gemma-4-E2B -> .kvlight -> Whisker-Zero v2`, $W = I$)

| Arm | Overall EM | 1-Hop Acc (`kv` / `dir_leaf`) | 2-Hop Acc | `<compact>` Eviction | All CoW/Eviction | Zero-RoPE Flip (`us`) | Mean `.kvlight` Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemma-4-E2B -> .kvlight (3-bit) -> Whisker-Zero v2 (W=I)`** | **91.0%** | **92.9%** (`100.0%` / `85.7%`, 65/70) | **81.4%** (57/70) | **100.0%** (30/30) | **100.0%** (60/60) | **0.43 us** (p95 `0.65`) | `78.72 KiB` |
| **`Gemma-4-E2B -> .kvlight (BF16) -> Whisker-Zero v2 (W=I)`** | **91.0%** | **94.3%** (`100.0%` / `88.6%`, 66/70) | **80.0%** (56/70) | **100.0%** (30/30) | **100.0%** (60/60) | **0.42 us** | `359.85 KiB` |
| **Delta (`3-bit - BF16`)** | `+0.00 pp` | `-1.43 pp` | `+1.43 pp` | `+0.00 pp` | `+0.00 pp` | — | `78.1%` smaller |
| *No-KV Control (`whisker_kv = None`)* | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | 0 KiB |

## 3. Pre-GRPO vs Post-GRPO Polish Gates
- **Selected Checkpoint:** `post_grpo` (pre score `3.3443`, post score `3.3729`)
- **Pre-GRPO:** `.kvlight` 1H=`92.9%` (`kv=100.0%`, `dl=85.7%`), 2H=`78.6%`, `<compact>`=`100.0%` | Native 2H=`26.0%`, `<compact>`=`100.0%`
- **Post-GRPO:** `.kvlight` 1H=`92.9%` (`kv=100.0%`, `dl=85.7%`), 2H=`81.4%`, `<compact>`=`100.0%` | Native 2H=`26.0%`, `<compact>`=`100.0%`

## 4. Native `v2.0.1` 5-Regime Held-Out Parity (`N = 500` Unseen Episodes + 300 1-Hop Probes)

| Metric | `Whisker-Zero v2` 3-Bit STE KV | `Whisker-Zero v2` BF16 KV | Delta (`3b - BF16`) |
| :--- | :---: | :---: | :---: |
| **1-Hop Mean** | **50.0%** | **50.3%** | `-0.33 pp` |
| **2-Hop `<leaf_00..63>`** | **26.0%** | **25.0%** | `+1.00 pp` |
| **Whisker Arm / Commit** | **39.0% / 56.0%** | **39.0% / 56.0%** | `+0.00 pp` |
| **Diablo 2 10Hz Reflex / Safe `<noop>`** | **100.0% / 100.0%** | **100.0% / 100.0%** | `0.00 pp` |
| **Clean-Idle `<noop>` / Drift Recall** | **100.0% / 100.0%** | **100.0% / 100.0%** | `0.00 pp` |
| **CoW `<spawn>` / `<compact>`** | **100.0% / 100.0%** | **100.0% / 100.0%** | `+0.00 pp` |
| **Blind Fork-Bomb Rate** | **0.0%** | **0.0%** | `0.00 pp` |
| **Active 3-Bit KV SNR (dB)** | `12.35 dB` | `inf` | — |

## 5. Gate Scorecard
- `kvlight_3bit_one_hop_ge_95pct`: **FAIL**
- `kvlight_3bit_two_hop_ge_95pct`: **FAIL**
- `kvlight_3bit_compact_ge_95pct`: **PASS**
- `kvlight_3bit_vs_bf16_delta_0pct`: **FAIL**
- `native_3bit_vs_bf16_delta_0pct`: **FAIL**
- `no_kv_control_below_35pct`: **PASS**
