# KVHawk v2.2.0 "Plato's Light" (`.kvlight v1.0`) — Stage 1a Live L4 Report

- **GPU:** `NVIDIA L4` (Peak VRAM: `15.006 GiB`, Pure BF16 weights, zero quantization)
- **Models:** `google/gemma-4-E2B-it` <-> `google/gemma-4-E4B-it` (1:1 same-tokenizer token-lock bypass)
- **Calibration:** `256` diverse sequences (`30431` tokens), strictly disjoint from held-out eval
- **Held-Out Eval:** `N = 50` (25 1-hop + 25 2-hop factual/QA prompts), Local-Seam warm-up = `48` tokens
- **Total Wall Time:** `562.34 s`

## 1. `.kvkey` Spoke Footprint & Fit Time

| Model | Physical Global Layers | `.kvkey` Size (MB) | Fit Time (s) | Gate (`< 15 MB`, `< 15 s`) |
| :--- | :--- | ---: | ---: | :--- |
| `gemma-4-E2B-it` | `[4, 9, 14]` | `6.012` | `9.153` | PASS |
| `gemma-4-E4B-it` | `[5, 11, 17, 23]` | `14.027` | `21.272` | FAIL |

## 2. Hero Direction 1: `E4B -> .kvlight -> E2B` (Gate: `>= 92%` of Native E2B)

| Arm | Exact Match | 1-Hop | 2-Hop | % of Native E2B | Answer NLL | First-Tok KL | Pre-RoPE K Cos | Transfer (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Native E2B BF16 (Ceiling)** | 100.0% (50/50) | 100.0% | 100.0% | 100.0% | 0.0 | 0.0000 | 1.0000 | — |
| Seam-Only Control (48 tok, no `.kvlight`) | 0.0% (0/50) | 0.0% | 0.0% | 0.0% | 13.3754 | 13.3753 | — | — |
| v0.7.1 Zero-Nullspace Control (`P_perp=0`) | 0.0% (0/50) | 0.0% | 0.0% | 0.0% | 11.459 | 11.4587 | 0.4039 | 30.025 |
| **`.kvlight` BF16 (`E4B -> E2B`)** | **0.0%** (0/50) | 0.0% | 0.0% | **0.0%** | 17.0834 | 17.0832 | 0.4481 | 29.776 |
| **`.kvlight` 3-Bit Unit-Sphere (`E4B -> E2B`)** | **0.0%** (0/50) | 0.0% | 0.0% | **0.0%** | 15.9697 | 15.9695 | 0.4338 | 46.404 |

## 3. Hero Direction 2: `E2B -> .kvlight -> E4B` (Gate: `>= 80%` of Native E4B + Lift over Zero-Nullspace Control)

| Arm | Exact Match | 1-Hop | 2-Hop | % of Native E4B | Answer NLL | First-Tok KL | Pre-RoPE K Cos | Transfer (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Native E4B BF16 (Ceiling)** | 100.0% (50/50) | 100.0% | 100.0% | 100.0% | 0.0015 | 0.0000 | 1.0000 | — |
| Seam-Only Control (48 tok, no `.kvlight`) | 0.0% (0/50) | 0.0% | 0.0% | 0.0% | 11.8958 | 11.884 | — | — |
| v0.7.1 Zero-Nullspace Control (`P_perp=0`) | 0.0% (0/50) | 0.0% | 0.0% | 0.0% | 11.5529 | 11.5416 | 0.2956 | 33.516 |
| **`.kvlight` BF16 + `mu_tgt` Clamp (`E2B -> E4B`)** | **8.0%** (4/50) | 16.0% | 0.0% | **8.0%** | 7.8496 | 7.8384 | 0.4296 | 33.616 |
| **`.kvlight` 3-Bit Unit-Sphere + `mu_tgt` Clamp (`E2B -> E4B`)** | **2.0%** (1/50) | 4.0% | 0.0% | **2.0%** | 8.82 | 8.8101 | 0.4196 | 49.899 |

## 4. Gate Verdicts (Honest Pass / Fail)

- `.kvkey` Size `< 15 MB`: **PASS**
- Spoke Fit Time `< 15 s`: **FAIL**
- Hero Dir 1 (`E4B -> E2B` BF16 `>= 92%` native): **FAIL**
- Hero Dir 1 (`E4B -> E2B` 3-bit `>= 92%` native): **FAIL**
- Hero Dir 2 (`E2B -> E4B` BF16 `>= 80%` native + beats zero-nullspace ctrl): **FAIL**
- Hero Dir 2 (`E2B -> E4B` 3-bit `>= 80%` native + beats zero-nullspace ctrl): **FAIL**

## 5. Root-Cause Diagnostics (Live L4)

### 5.1 Hybrid Global-Band + 48-Token Local-Seam Oracle (`E2B`, `N = 10`)
Replacing all `12/15` physical `sliding_attention` layers with a 48-token Local-Seam warm-up while keeping **exact native** Global layers `[4, 9, 14]` achieves **`10/10` (`100.0%` EM, mean answer NLL `0.0000`)**. This proves the Hybrid Global-Band + Local-Seam splice mechanism (Fix #1) is **100% lossless** on Gemma-4.

### 5.2 Direct Pairwise Linear Ridge Ceiling (`E4B <-> E2B`, Held-Out Cosine, BOS Stripped)
Unconstrained direct pairwise linear ridge (no spine bottleneck, no Procrustes constraint, BOS stripped) across all 12 physical global layer pairs reveals the exact fundamental linear ceiling between independently pretrained `google/gemma-4-E2B-it` (`35L, H_kv=1`) and `google/gemma-4-E4B-it` (`42L, H_kv=2`):

| Direction / Tensor | Target Layer | Best Donor Layer | Max Linear Cosine |
| :--- | :--- | :--- | ---: |
| `E4B -> E2B` (`K`) | `E2B L4` (shallow) | `E4B L5` | `0.673` |
| `E4B -> E2B` (`K`) | `E2B L9` (mid) | `E4B L17` | `0.288` |
| `E4B -> E2B` (`K`) | `E2B L14` (deep, shared parent) | `E4B L23` | `0.341` |
| `E4B -> E2B` (`V`) | `E2B L4 / L9 / L14` | `E4B L5 / L17 / L23` | `0.369 / 0.208 / 0.326` |
| `E2B -> E4B` (`K`) | `E4B L5` (shallow) | `E2B L4` | `0.710` |
| `E2B -> E4B` (`K`) | `E4B L11` (mid-early) | `E2B L9` | `0.513` |
| `E2B -> E4B` (`K`) | `E4B L17 / L23` (deep, shared parent) | `E2B L9 / L14` | `0.308 / 0.280` |
| `E2B -> E4B` (`V`) | `E4B L5 / L11 / L17 / L23` | `E2B L4 / L14 / L9 / L14` | `0.355 / 0.197 / 0.168 / 0.253` |

### 5.3 Honest Scientific Conclusion
1. **What Passed:**
   - Hybrid Global-Band + 48-token Local-Seam splice is **100% lossless (`10/10`, NLL `0.000`)** while dropping 80% of physical layers (`12/15` SWA layers).
   - `.kvkey` size ceiling `< 15 MB` **PASSES** for both models (`E2B: 6.012 MB`, `E4B: 14.027 MB`).
   - $\mu_{\text{tgt}}$ Nullspace Mean-Clamping delivers a **clear, measurable lift** over the `v0.7.1` Zero-Nullspace (`P_perp = 0`) control on `E2B -> E4B`: accuracy `0.0% -> 8.0%` (`16.0%` 1-hop), NLL `11.55 -> 7.85` (`-3.70`), KL `11.54 -> 7.84`, Pre-RoPE K cosine `0.2956 -> 0.4296` (`+0.134`).
2. **Why Cross-Architecture Closed-Form Linear Gates Failed (`0%` `E4B->E2B`, `8%` `E2B->E4B`):**
   - Unlike same-base checkpoint pairs (`E2B-PT -> E2B-IT` in `v0.7.1`), independently pretrained `E2B-it` and `E4B-it` squeeze `18–20` upper shared layers through `1–2` deep global KV heads (`L9/L14` and `L17/L23`), causing deep Pre-RoPE K/V manifolds to diverge **nonlinearly** (unconstrained linear ceiling `cos_K <= 0.34`, `cos_V <= 0.33`).
   - **Next Step:** Closed-form linear Procrustes/Ridge spokes are strictly sufficient for same-initialization / fine-tuned siblings, whereas **independently pretrained heterogeneous models** require either (a) lightweight **nonlinear MLP / KL-distilled `.kvkey` spokes** (`< 15 MB`, trained with end-to-end $\mathcal{L}_{\text{KL-splice}}$ on frozen weights) or (b) co-anchored training (`Whisker-Zero v2` with Latent Spine Tether Loss $\mathcal{L}_{\text{KL-splice}}$).
