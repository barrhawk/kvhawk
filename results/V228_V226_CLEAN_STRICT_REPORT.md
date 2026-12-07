# KVHawk v2.2.8 Strict Plato's Light Scorecard (live_gpu_zero_shot)

- **Status:** `PASS`

## E4B->E2B — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | +29.849 | 2.9822 | 0.7205 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +47218.240 | 8.2677 | 0.5903 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +7583.126 | 6.1990 | 0.6115 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +33.914 | 2.9804 | 0.7193 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +4345.212 | 5.9280 | 0.5275 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -10.708 | 3.0119 | 0.7140 | `PASS` |

## E4B->E2B — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | 0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | +29.708 | 2.9859 | 0.7201 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +47218.240 | 8.2677 | 0.5903 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +7583.126 | 6.1990 | 0.6115 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +35.025 | 2.9873 | 0.7189 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +4353.685 | 5.9293 | 0.5274 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | -11.291 | 3.0129 | 0.7137 | `PASS` |

## E2B->E4B — `bf16`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | -0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | +307.833 | 3.0625 | 0.6282 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +126388.031 | 8.8636 | 0.4735 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +6615.330 | 5.7405 | 0.5310 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +323.636 | 3.0886 | 0.6266 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +14491.846 | 5.9978 | 0.4790 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | +240.935 | 2.9130 | 0.6173 | `PASS` |

## E2B->E4B — `3bit`
| Arm | CodeQA Strict EM | CodeQA Norm EM | MultiTurn Strict EM | Delta_PPL | Full-Seq KL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 1.000 | 1.000 | +0.000 | -0.0000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | +303.124 | 3.0533 | 0.6283 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | +126388.031 | 8.8636 | 0.4735 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | +6615.330 | 5.7405 | 0.5310 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | +319.187 | 3.0833 | 0.6268 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | +14666.255 | 6.0000 | 0.4789 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | +236.632 | 2.9063 | 0.6175 | `PASS` |

## Honest Context-Scaling Latency Table
- `production_ready`: `False` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)
| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 4923811 | 11.781 | 120.202 | 6.504 | 4.500 | 142.987 | 42.000 | 0.29x | EAGER_UNPACK_BOTTLENECK (84.1% of TTFT; unpack=120.20ms vs spoke=6.50ms) |
| 16384 | 19669412 | 43.896 | 657.012 | 41.222 | 4.500 | 746.630 | 331.776 | 0.44x | EAGER_UNPACK_BOTTLENECK (88.0% of TTFT; unpack=657.01ms vs spoke=41.22ms) |
| 32768 | 39330212 | 85.460 | 1364.336 | 93.534 | 4.500 | 1547.830 | 977.479 | 0.63x | EAGER_UNPACK_BOTTLENECK (88.1% of TTFT; unpack=1364.34ms vs spoke=93.53ms) |
