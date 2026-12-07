# KVHawk v2.2.8 Strict Plato's Light Scorecard (live_gpu_zero_shot)

- **Status:** `PASS`

## Inkling->E2B — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.895 | 0.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -317.860 | 2.0104 | 0.8136 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +15762.551 | 6.4881 | 0.6425 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +8468.561 | 6.5156 | 0.5795 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | -359.169 | 2.1878 | 0.8056 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +52.281 | 2.6258 | 0.7346 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -446.300 | 1.7876 | 0.7965 | `PASS` |

## Inkling->E2B — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.895 | 0.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -252.480 | 2.1807 | 0.8206 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +15762.551 | 6.4881 | 0.6425 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +8468.561 | 6.5156 | 0.5795 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | -170.516 | 2.3541 | 0.8116 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +68.875 | 2.6443 | 0.7490 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -414.865 | 1.9810 | 0.8076 | `PASS` |

## E2B->Inkling — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.947 | 0.000 | +0.000 | -0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | +7.596 | 1.0779 | 0.5833 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +16.590 | 1.5480 | 0.5047 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +6.524 | 1.1437 | 0.5603 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +8.082 | 1.1173 | 0.5788 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +77.692 | 2.1754 | 0.3542 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | +2.720 | 0.9328 | 0.5828 | `PASS` |

## E2B->Inkling — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 0.000 | 0.947 | 0.000 | +0.000 | -0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | +7.564 | 1.0978 | 0.5821 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +16.590 | 1.5480 | 0.5047 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +6.524 | 1.1437 | 0.5603 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +7.958 | 1.1365 | 0.5770 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +80.209 | 2.1831 | 0.3560 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | +2.739 | 0.9434 | 0.5813 | `PASS` |

## Honest Context-Scaling Latency Table
- `production_ready`: `False` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)
| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 4923811 | 5.128 | 97.521 | 10.989 | 4.500 | 118.138 | 42.000 | 0.36x | EAGER_UNPACK_BOTTLENECK (82.5% of TTFT; unpack=97.52ms vs spoke=10.99ms) |
| 16384 | 19669412 | 19.673 | 455.828 | 36.470 | 4.500 | 516.471 | 331.776 | 0.64x | EAGER_UNPACK_BOTTLENECK (88.3% of TTFT; unpack=455.83ms vs spoke=36.47ms) |
| 32768 | 39330212 | 40.963 | 1113.043 | 71.226 | 4.500 | 1229.732 | 977.479 | 0.80x | EAGER_UNPACK_BOTTLENECK (90.5% of TTFT; unpack=1113.04ms vs spoke=71.23ms) |
