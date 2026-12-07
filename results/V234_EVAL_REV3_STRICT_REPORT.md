# KVHawk v2.2.8 Strict Plato's Light Scorecard (live_gpu_zero_shot)

- **Status:** `PASS`

## E4B->E2B — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.158 | 0.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -477.707 | 1.0183 | 0.8155 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +15762.551 | 6.4881 | 0.6425 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +1434.615 | 4.1097 | 0.6638 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | -393.100 | 2.1795 | 0.7814 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +10548.184 | 4.8411 | 0.6037 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -540.980 | 0.9558 | 0.7978 | `PASS` |

## E4B->E2B — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.158 | 0.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -459.557 | 1.0487 | 0.8255 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +15762.551 | 6.4881 | 0.6425 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +1434.615 | 4.1097 | 0.6638 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | -369.253 | 2.1731 | 0.7913 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +9754.546 | 4.8341 | 0.6043 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.053 | 0.000 | -540.861 | 0.9050 | 0.8064 | `PASS` |

## E2B->E4B — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.000 | 0.200 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.053 | 0.000 | -40.180 | 0.5887 | 0.7899 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +16901.079 | 5.7639 | 0.5518 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +1329.752 | 3.6245 | 0.6133 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +54.453 | 1.8610 | 0.7469 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +5729.396 | 4.3959 | 0.5832 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -69.989 | 0.6929 | 0.7672 | `PASS` |

## E2B->E4B — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.000 | 0.200 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -39.444 | 0.5172 | 0.8114 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +16901.079 | 5.7639 | 0.5518 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +1329.752 | 3.6245 | 0.6133 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +44.411 | 1.8109 | 0.7638 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +5875.178 | 4.4105 | 0.5834 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -70.675 | 0.5976 | 0.7864 | `PASS` |

## Honest Context-Scaling Latency Table
- `production_ready`: `False` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)
| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 4923811 | 3.557 | 57.816 | 5.217 | 4.500 | 71.090 | 42.000 | 0.59x | EAGER_UNPACK_BOTTLENECK (81.3% of TTFT; unpack=57.82ms vs spoke=5.22ms) |
| 16384 | 19669412 | 12.663 | 347.647 | 16.564 | 4.500 | 381.374 | 331.776 | 0.87x | EAGER_UNPACK_BOTTLENECK (91.2% of TTFT; unpack=347.65ms vs spoke=16.56ms) |
| 32768 | 39330212 | 24.112 | 661.282 | 31.469 | 4.500 | 721.363 | 977.479 | 1.35x | EAGER_UNPACK_BOTTLENECK (91.7% of TTFT; unpack=661.28ms vs spoke=31.47ms) |
