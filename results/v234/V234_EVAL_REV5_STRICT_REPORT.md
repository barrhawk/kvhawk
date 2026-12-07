# KVHawk v2.2.8-eval-rev5 Strict Plato's Light Scorecard (live_gpu_zero_shot)

- **Schema:** `kvhawk.eval_kvlight_strict/v2.2.8-rev5`
- **Status:** `PASS`

## E4B->E2B — `bf16`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.600 | 0.550 | 0.0000 | 0.006 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.280 | 0.050 | 0.350 | 1.5526 | 1.565 | +1.559 | 0.8158 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 8.5890 | 8.599 | +8.593 | 0.6088 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | 7.0632 | 7.093 | +7.088 | 0.6615 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | 4.0084 | 4.013 | +4.007 | 0.7894 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 8.1537 | 8.171 | +8.165 | 0.6195 | `PASS` |
| `counterfactual_nonce_swap` | 0.360 | 0.100 | 0.100 | 1.0591 | 1.060 | +1.054 | 0.8001 | `PASS` |

## E4B->E2B — `3bit`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.600 | 0.550 | 0.0000 | 0.006 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.360 | 0.050 | 0.250 | 1.5004 | 1.512 | +1.507 | 0.8221 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 8.5890 | 8.599 | +8.593 | 0.6088 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | 7.0632 | 7.093 | +7.088 | 0.6615 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | 4.0011 | 4.007 | +4.002 | 0.7960 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 8.1502 | 8.169 | +8.163 | 0.6196 | `PASS` |
| `counterfactual_nonce_swap` | 0.280 | 0.050 | 0.150 | 1.0424 | 1.043 | +1.038 | 0.8063 | `PASS` |

## E2B->E4B — `bf16`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.950 | 0.0000 | 0.001 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.520 | 0.150 | 0.500 | 1.0956 | 1.102 | +1.101 | 0.7866 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 10.4581 | 10.466 | +10.465 | 0.5034 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | 9.6693 | 9.679 | +9.678 | 0.5756 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | 3.5250 | 3.534 | +3.533 | 0.7464 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 9.2554 | 9.264 | +9.263 | 0.5430 | `PASS` |
| `counterfactual_nonce_swap` | 0.400 | 0.050 | 0.300 | 0.9740 | 0.967 | +0.966 | 0.7659 | `PASS` |

## E2B->E4B — `3bit`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.950 | 0.0000 | 0.001 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.520 | 0.150 | 0.600 | 1.0818 | 1.088 | +1.087 | 0.8177 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 10.4581 | 10.466 | +10.465 | 0.5034 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | 9.6693 | 9.679 | +9.678 | 0.5756 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | 3.4808 | 3.491 | +3.490 | 0.7765 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 9.2472 | 9.255 | +9.255 | 0.5430 | `PASS` |
| `counterfactual_nonce_swap` | 0.400 | 0.150 | 0.350 | 0.8995 | 0.891 | +0.890 | 0.7940 | `PASS` |

## Honest Context-Scaling Latency Table
- `production_ready`: `False` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)
| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 4923811 | 2.318 | 42.630 | 2.441 | 4.500 | 51.888 | 42.000 | 0.81x | EAGER_UNPACK_BOTTLENECK (82.2% of TTFT; unpack=42.63ms vs spoke=2.44ms) |
| 16384 | 19669412 | 7.819 | 190.443 | 10.304 | 4.500 | 213.066 | 331.776 | 1.56x | EAGER_UNPACK_BOTTLENECK (89.4% of TTFT; unpack=190.44ms vs spoke=10.30ms) |
| 32768 | 39330212 | 15.197 | 386.660 | 20.443 | 4.500 | 426.799 | 977.479 | 2.29x | EAGER_UNPACK_BOTTLENECK (90.6% of TTFT; unpack=386.66ms vs spoke=20.44ms) |
