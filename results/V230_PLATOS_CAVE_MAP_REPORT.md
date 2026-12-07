# KVHawk v2.3.0 — Empirical 2D Map of Plato's Cave

- **Mode:** `live_gpu_pure_bf16` | **GPU:** `NVIDIA L4` | **Elapsed:** `588.73s`
- **Eval Suite:** `10` held-out `src/kvhawk/*.py` tasks from `benchmarks/v228/eval_kvlight_strict.py`
- **Cave Boundary Definition:** `Code QA Strict EM >= 80%` and `Full-Seq KL <= 0.25`

## google/gemma-4-E2B-it (`E2B`)
- **Oracle Baseline (Full Prefix):** Strict EM `90.00%`, Norm EM `90.00%`, PPL `136.69`
- **Hybrid Native Baseline (`theta=0, sigma=0`, seam=48):** Strict EM `90.00%`, Full-Seq KL `0.7543`, Delta_PPL `-57.69`

### Axis 1 — Consumer-Aggregated $W_O^\top W_O$ Singular Spectrum (`d_v = 512`)
| Layer | Head | Consumers | 50% Rank | 80% Rank | 90% Rank | 95% Rank | 99% Rank | Part. Ratio | $\lambda_{\max}/\lambda_{50\%}$ | Top-25% Energy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 1 | 150 | 327 | 406 | 453 | 496 | 325.8 | 13.0 | 45.5% |
| 9 | 0 | 1 | 153 | 323 | 399 | 444 | 490 | 281.2 | 20.9 | 44.5% |
| 14 | 0 | 5 | 182 | 344 | 413 | 453 | 494 | 437.6 | 4.3 | 38.1% |

### Axis 2 — Key Angular Cave Radius ($SO(d_k)$ Pre-RoPE Sweep, `V = V_native`)
- **Joint $\theta_{\max}$ (`EM >= 80% & KL_vs_theta0 <= 0.25`):** `20.0°` (interp `23.296°`; EM-80% grid `30.0°` / interp `31.667°`; KL_vs_theta0=0.25 interp `23.296°`; note SWA-48 baseline KL vs full oracle = `0.7543`)

| Angle $\theta$ | Strict EM | Norm EM | KL vs $\theta=0$ | KL vs Oracle | Delta_PPL | High-$\Delta$NLL Top-5 Surv |
|---:|---:|---:|---:|---:|---:|---:|
| 0° | 90.00% | 90.00% | 0.0000 | 0.7543 | -57.69 | 1.0000 |
| 5° | 90.00% | 90.00% | 0.0070 | 0.7746 | -56.52 | 0.9301 |
| 10° | 90.00% | 90.00% | 0.0254 | 0.8103 | -55.48 | 0.8710 |
| 15° | 90.00% | 90.00% | 0.0618 | 0.8558 | -52.03 | 0.8155 |
| 20° | 90.00% | 90.00% | 0.1308 | 0.9321 | -46.32 | 0.7575 |
| 30° | 90.00% | 90.00% | 0.4925 | 1.2008 | -19.91 | 0.6405 |
| 45° | 0.00% | 0.00% | 2.2864 | 2.6307 | +182.08 | 0.4419 |
| 60° | 0.00% | 0.00% | 4.0527 | 4.1449 | +1348.46 | 0.2202 |
| 90° | 0.00% | 0.00% | 5.1564 | 5.0588 | +3216.32 | 0.0030 |

#### Axis 2 Per-Layer Key $\theta_{\max}$
| Global Layer | $\theta_{\max}$ Grid (EM>=80% & KL_t0<=0.25) | $\theta_{\max}$ (EM>=80%) | Interp KL_t0=0.25 | Interp Both (vs $\theta=0$) |
|---:|---:|---:|---:|---:|
| 4 | 30.0° | 60.0° | 37.233° | 37.233° |
| 9 | 30.0° | 45.0° | 37.303° | 37.303° |
| 14 | 30.0° | 30.0° | 31.172° | 31.172° |

### Axis 3 — Value $W_O$-Subspace Cave Radius (`K = K_native`)
| Subspace | $\sigma_{\text{cliff}}$ Grid (EM>=80% & KL_t0<=0.25) | $\sigma$ Interp EM=80% | $\sigma$ Interp KL_t0=0.25 | $\sigma$ Interp Both | Censored >= 2.0? |
|---|---:|---:|---:|---:|---|
| `top25_active` | 0.50 | 1.0 | 0.5081 | 0.5081 | `False` |
| `bot75_nullspace` | 0.75 | 1.625 | 0.7563 | 0.7563 | `False` |
| `bot50_deep_nullspace` | 0.50 | None | 0.7229 | 0.7229 | `False` |
| `isotropic` | 0.50 | 1.5 | 0.6 | 0.6 | `False` |
- **Joint Anisotropy Ratio (`bot75 / top25`, KL_t0<=0.25 & EM>=80%):** `1.488x` (`0.7563 / 0.5081`) | **EM-80% Ratio:** `1.625x` (`1.625 / 1.0`) | **Deep Null (`bot50 / top25`):** `1.423x`

| $\sigma$ | Top-25% EM / KL_t0 | Bot-75% Null EM / KL_t0 | Bot-50% Deep Null EM / KL_t0 | Isotropic EM / KL_t0 |
|---:|---:|---:|---:|---:|
| 0.00 | 90% / 0.000 | 90% / 0.000 | 90% / 0.000 | 90% / 0.000 |
| 0.10 | 90% / 0.012 | 90% / 0.008 | 90% / 0.006 | 90% / 0.008 |
| 0.25 | 90% / 0.066 | 90% / 0.035 | 90% / 0.039 | 90% / 0.045 |
| 0.50 | 90% / 0.242 | 90% / 0.113 | 90% / 0.138 | 90% / 0.178 |
| 0.75 | 90% / 0.487 | 100% / 0.245 | 90% / 0.264 | 90% / 0.358 |
| 1.00 | 80% / 0.768 | 100% / 0.438 | 90% / 0.417 | 90% / 0.550 |
| 1.50 | 10% / 1.481 | 90% / 0.881 | 80% / 0.786 | 80% / 0.978 |
| 2.00 | 0% / 2.161 | 50% / 1.265 | 80% / 1.268 | 60% / 1.382 |

#### Axis 3 Per-Layer Anisotropy Ratios (`bot75 / top25`)
| Global Layer | Top-25% Cliff (KL_t0=0.25) | Bot-75% Null Cliff | Bot-50% Deep Cliff | Anisotropy Ratio (`bot75/top25`) |
|---:|---:|---:|---:|---:|
| 4 | 1.462 | >=2.0 | >=2.0 | >= 1.368x |
| 9 | 1.6619 | >=2.0 | >=2.0 | >= 1.203x |
| 14 | 0.5922 | 0.8419 | 0.8007 | 1.422x |

## google/gemma-4-E4B-it (`E4B`)
- **Oracle Baseline (Full Prefix):** Strict EM `90.00%`, Norm EM `90.00%`, PPL `58.10`
- **Hybrid Native Baseline (`theta=0, sigma=0`, seam=48):** Strict EM `100.00%`, Full-Seq KL `0.3782`, Delta_PPL `-12.48`

### Axis 1 — Consumer-Aggregated $W_O^\top W_O$ Singular Spectrum (`d_v = 512`)
| Layer | Head | Consumers | 50% Rank | 80% Rank | 90% Rank | 95% Rank | 99% Rank | Part. Ratio | $\lambda_{\max}/\lambda_{50\%}$ | Top-25% Energy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0 | 1 | 129 | 302 | 389 | 442 | 495 | 303.8 | 13.8 | 49.8% |
| 5 | 1 | 1 | 120 | 290 | 380 | 437 | 494 | 268.3 | 20.2 | 52.1% |
| 11 | 0 | 1 | 180 | 354 | 425 | 465 | 501 | 425.3 | 5.7 | 39.1% |
| 11 | 1 | 1 | 175 | 347 | 420 | 462 | 501 | 403.7 | 8.2 | 40.0% |
| 17 | 0 | 1 | 160 | 335 | 412 | 458 | 499 | 378.4 | 7.9 | 43.1% |
| 17 | 1 | 1 | 174 | 353 | 426 | 466 | 502 | 361.1 | 10.7 | 40.9% |
| 23 | 0 | 4 | 203 | 369 | 433 | 469 | 501 | 465.9 | 4.4 | 34.3% |
| 23 | 1 | 4 | 170 | 340 | 414 | 457 | 499 | 395.8 | 8.9 | 40.9% |

### Axis 2 — Key Angular Cave Radius ($SO(d_k)$ Pre-RoPE Sweep, `V = V_native`)
- **Joint $\theta_{\max}$ (`EM >= 80% & KL_vs_theta0 <= 0.25`):** `30.0°` (interp `30.04°`; EM-80% grid `30.0°` / interp `37.5°`; KL_vs_theta0=0.25 interp `30.04°`; note SWA-48 baseline KL vs full oracle = `0.3782`)

| Angle $\theta$ | Strict EM | Norm EM | KL vs $\theta=0$ | KL vs Oracle | Delta_PPL | High-$\Delta$NLL Top-5 Surv |
|---:|---:|---:|---:|---:|---:|---:|
| 0° | 100.00% | 100.00% | 0.0000 | 0.3782 | -12.48 | 1.0000 |
| 5° | 100.00% | 100.00% | 0.0030 | 0.3861 | -11.85 | 0.9417 |
| 10° | 100.00% | 100.00% | 0.0086 | 0.3939 | -12.05 | 0.8911 |
| 15° | 100.00% | 100.00% | 0.0230 | 0.4088 | -11.70 | 0.8416 |
| 20° | 100.00% | 100.00% | 0.0515 | 0.4409 | -12.18 | 0.7927 |
| 30° | 100.00% | 100.00% | 0.2462 | 0.6315 | -6.33 | 0.6933 |
| 45° | 60.00% | 60.00% | 1.6436 | 1.9093 | +161.57 | 0.5201 |
| 60° | 0.00% | 0.00% | 3.3361 | 3.4760 | +1193.30 | 0.2944 |
| 90° | 0.00% | 0.00% | 4.5686 | 4.7100 | +3501.70 | 0.0026 |

#### Axis 2 Per-Layer Key $\theta_{\max}$
| Global Layer | $\theta_{\max}$ Grid (EM>=80% & KL_t0<=0.25) | $\theta_{\max}$ (EM>=80%) | Interp KL_t0=0.25 | Interp Both (vs $\theta=0$) |
|---:|---:|---:|---:|---:|
| 5 | 30.0° | 90.0° | 39.743° | 39.743° |
| 11 | 60.0° | 90.0° | 74.386° | 74.386° |
| 17 | 45.0° | 60.0° | 57.449° | 57.449° |
| 23 | 30.0° | 45.0° | 40.955° | 40.955° |

### Axis 3 — Value $W_O$-Subspace Cave Radius (`K = K_native`)
| Subspace | $\sigma_{\text{cliff}}$ Grid (EM>=80% & KL_t0<=0.25) | $\sigma$ Interp EM=80% | $\sigma$ Interp KL_t0=0.25 | $\sigma$ Interp Both | Censored >= 2.0? |
|---|---:|---:|---:|---:|---|
| `top25_active` | 0.50 | 1.125 | 0.744 | 0.744 | `False` |
| `bot75_nullspace` | 1.00 | None | 1.0493 | 1.0493 | `False` |
| `bot50_deep_nullspace` | 1.00 | 1.8333 | 1.1687 | 1.1687 | `False` |
| `isotropic` | 1.00 | 1.8333 | 1.0672 | 1.0672 | `False` |
- **Joint Anisotropy Ratio (`bot75 / top25`, KL_t0<=0.25 & EM>=80%):** `1.41x` (`1.0493 / 0.744`) | **EM-80% Ratio:** `>= 1.778x` (`2.0 / 1.125`) | **Deep Null (`bot50 / top25`):** `1.571x`

| $\sigma$ | Top-25% EM / KL_t0 | Bot-75% Null EM / KL_t0 | Bot-50% Deep Null EM / KL_t0 | Isotropic EM / KL_t0 |
|---:|---:|---:|---:|---:|
| 0.00 | 100% / 0.000 | 100% / 0.000 | 100% / 0.000 | 100% / 0.000 |
| 0.10 | 100% / 0.005 | 100% / 0.004 | 100% / 0.003 | 100% / 0.004 |
| 0.25 | 100% / 0.028 | 100% / 0.018 | 100% / 0.015 | 100% / 0.018 |
| 0.50 | 100% / 0.114 | 100% / 0.067 | 100% / 0.055 | 100% / 0.061 |
| 0.75 | 100% / 0.253 | 100% / 0.142 | 100% / 0.113 | 100% / 0.131 |
| 1.00 | 90% / 0.448 | 100% / 0.229 | 100% / 0.188 | 100% / 0.218 |
| 1.50 | 50% / 1.007 | 100% / 0.441 | 100% / 0.371 | 100% / 0.454 |
| 2.00 | 30% / 1.685 | 80% / 0.706 | 70% / 0.596 | 70% / 0.749 |

#### Axis 3 Per-Layer Anisotropy Ratios (`bot75 / top25`)
| Global Layer | Top-25% Cliff (KL_t0=0.25) | Bot-75% Null Cliff | Bot-50% Deep Cliff | Anisotropy Ratio (`bot75/top25`) |
|---:|---:|---:|---:|---:|
| 5 | >=2.0 | >=2.0 | >=2.0 | >= 1.0x |
| 11 | >=2.0 | >=2.0 | >=2.0 | >= 1.0x |
| 17 | >=2.0 | >=2.0 | >=2.0 | >= 1.0x |
| 23 | 0.8128 | 1.0792 | 1.2004 | 1.328x |

## Axis 4 — Where `v2.2.9-trickshot` Sits on the Cave Map
### `E4B->E2B_bf16` — Mounted Strict EM `0.00%` | KL vs Oracle `2.4844` | Delta_PPL `-4.05` | Top-5 Surv `0.1039`
| Target Layer | $\theta_{\text{eff}}$ | $\theta_{\max}$ (Joint) | K Overshoot | $\sigma_{\text{active}}$ | $\sigma_{\text{act,cliff}}$ (Joint) | V-Act Overshoot | $\sigma_{\text{null}}$ | Inside 2D Cave? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 74.8° | 20.0° | 3.74x | 0.541 | 0.5081 | 1.07x | 0.763 | `False` |
| 9 | 81.1° | 20.0° | 4.05x | 0.541 | 0.5081 | 1.06x | 0.854 | `False` |
| 14 | 81.5° | 20.0° | 4.07x | 0.492 | 0.5081 | 0.97x | 0.886 | `False` |

### `E4B->E2B_3bit` — Mounted Strict EM `0.00%` | KL vs Oracle `2.4886` | Delta_PPL `-3.23` | Top-5 Surv `0.1024`
| Target Layer | $\theta_{\text{eff}}$ | $\theta_{\max}$ (Joint) | K Overshoot | $\sigma_{\text{active}}$ | $\sigma_{\text{act,cliff}}$ (Joint) | V-Act Overshoot | $\sigma_{\text{null}}$ | Inside 2D Cave? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 74.8° | 20.0° | 3.74x | 0.541 | 0.5081 | 1.07x | 0.763 | `False` |
| 9 | 81.2° | 20.0° | 4.06x | 0.541 | 0.5081 | 1.06x | 0.853 | `False` |
| 14 | 81.5° | 20.0° | 4.07x | 0.491 | 0.5081 | 0.97x | 0.886 | `False` |

### `E2B->E4B_bf16` — Mounted Strict EM `0.00%` | KL vs Oracle `2.3389` | Delta_PPL `+75.23` | Top-5 Surv `0.056`
| Target Layer | $\theta_{\text{eff}}$ | $\theta_{\max}$ (Joint) | K Overshoot | $\sigma_{\text{active}}$ | $\sigma_{\text{act,cliff}}$ (Joint) | V-Act Overshoot | $\sigma_{\text{null}}$ | Inside 2D Cave? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 74.8° | 30.0° | 2.49x | 0.737 | 0.744 | 0.99x | 0.555 | `False` |
| 11 | 80.2° | 30.0° | 2.67x | 0.660 | 0.744 | 0.89x | 0.764 | `False` |
| 17 | 85.5° | 30.0° | 2.85x | 0.634 | 0.744 | 0.85x | 0.814 | `False` |
| 23 | 84.4° | 30.0° | 2.81x | 0.547 | 0.744 | 0.74x | 0.862 | `False` |

### `E2B->E4B_3bit` — Mounted Strict EM `0.00%` | KL vs Oracle `2.3377` | Delta_PPL `+76.23` | Top-5 Surv `0.0561`
| Target Layer | $\theta_{\text{eff}}$ | $\theta_{\max}$ (Joint) | K Overshoot | $\sigma_{\text{active}}$ | $\sigma_{\text{act,cliff}}$ (Joint) | V-Act Overshoot | $\sigma_{\text{null}}$ | Inside 2D Cave? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 74.8° | 30.0° | 2.49x | 0.737 | 0.744 | 0.99x | 0.555 | `False` |
| 11 | 80.2° | 30.0° | 2.67x | 0.659 | 0.744 | 0.89x | 0.763 | `False` |
| 17 | 85.5° | 30.0° | 2.85x | 0.633 | 0.744 | 0.85x | 0.813 | `False` |
| 23 | 84.4° | 30.0° | 2.81x | 0.546 | 0.744 | 0.73x | 0.860 | `False` |

## Actionable Target Tolerances for Stage-0 & Trickshot Training
- **Pre-RoPE Key Angular Error $\theta_{\text{eff}}(\ell)$:** MUST sit strictly inside `<= 20.0°` (safety target `<= 15.0°`, i.e., `cos_K >= 0.9659`) at every global layer.
- **Active-$W_O$ Value Relative Error $\sigma_{\text{active}}(\ell)$ (Top-25% $G_{\ell,g}$):** MUST sit strictly inside `<= 0.508` (safety target `<= 0.381`).
- **Cave Nullspace Error $\sigma_{\text{null}}(\ell)$ (Bottom-75% $G_{\ell,g}$):** Allocate ZERO spoke capacity or L2 penalty to nullspace eigenvectors until $\theta_{\text{eff}}$ and $\sigma_{\text{active}}$ are inside the 2D Cave boundary.
