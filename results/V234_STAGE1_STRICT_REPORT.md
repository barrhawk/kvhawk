# KVHawk v2.2.8 Strict Plato's Light Scorecard (live_gpu_zero_shot)

- **Status:** `PASS`

## E4B->E2B — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -288.630 | 1.6297 | 0.8243 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +51848.202 | 8.3026 | 0.5897 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +7413.162 | 6.1668 | 0.6127 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | -141.857 | 2.7627 | 0.7975 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +17437.371 | 6.2843 | 0.5095 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -329.800 | 1.6202 | 0.8091 | `PASS` |

## E4B->E2B — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -283.854 | 1.6145 | 0.8303 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +51848.202 | 8.3026 | 0.5897 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +7413.162 | 6.1668 | 0.6127 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | -128.967 | 2.7137 | 0.8041 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +16392.617 | 6.2794 | 0.5102 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -330.376 | 1.5606 | 0.8147 | `PASS` |

## E2B->E4B — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -7.870 | 1.2634 | 0.8154 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +195822.732 | 8.8957 | 0.4721 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +6757.365 | 5.6861 | 0.5323 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +169.440 | 2.4179 | 0.7810 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +20850.808 | 6.0250 | 0.4656 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -54.434 | 1.2780 | 0.7934 | `PASS` |

## E2B->E4B — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | -16.146 | 1.1515 | 0.8312 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +195822.732 | 8.8957 | 0.4721 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +6757.365 | 5.6861 | 0.5323 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +150.270 | 2.3498 | 0.7944 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +21239.793 | 6.0420 | 0.4657 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -57.205 | 1.1659 | 0.8088 | `PASS` |

## Honest Context-Scaling Latency Table
- `production_ready`: `False` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)
| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 4923811 | 5.980 | 120.233 | 4.634 | 4.500 | 135.348 | 42.000 | 0.31x | EAGER_UNPACK_BOTTLENECK (88.8% of TTFT; unpack=120.23ms vs spoke=4.63ms) |
| 16384 | 19669412 | 28.995 | 705.087 | 16.764 | 4.500 | 755.346 | 331.776 | 0.44x | EAGER_UNPACK_BOTTLENECK (93.3% of TTFT; unpack=705.09ms vs spoke=16.76ms) |
| 32768 | 39330212 | 49.561 | 1316.701 | 32.111 | 4.500 | 1402.873 | 977.479 | 0.70x | EAGER_UNPACK_BOTTLENECK (93.9% of TTFT; unpack=1316.70ms vs spoke=32.11ms) |
