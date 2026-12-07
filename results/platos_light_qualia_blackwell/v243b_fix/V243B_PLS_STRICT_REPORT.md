# KVHawk v2.2.8-eval-rev5 Strict Plato's Light Scorecard (live_gpu_zero_shot)

- **Schema:** `kvhawk.eval_kvlight_strict/v2.2.8-rev5`
- **Status:** `PASS`

## E4B->Qwen3-8B — `bf16`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.050 | 0.0000 | 0.000 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.240 | 0.100 | 0.000 | 3.0140 | 3.017 | +3.016 | 0.7503 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 5.8975 | 5.900 | +5.900 | 0.6290 | `PASS` |
| `seam_only` | 0.000 | 0.050 | 0.000 | 5.1845 | 5.184 | +5.184 | 0.6843 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.050 | 5.2828 | 5.286 | +5.285 | 0.6966 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 5.0933 | 5.095 | +5.095 | 0.5685 | `PASS` |
| `counterfactual_nonce_swap` | 0.080 | 0.000 | 0.000 | 2.7106 | 2.708 | +2.708 | 0.7278 | `PASS` |

## E4B->Qwen3-8B — `3bit`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.050 | 0.0000 | 0.000 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.280 | 0.050 | 0.000 | 3.0135 | 3.016 | +3.016 | 0.7525 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 5.8975 | 5.900 | +5.900 | 0.6290 | `PASS` |
| `seam_only` | 0.000 | 0.050 | 0.000 | 5.1845 | 5.184 | +5.184 | 0.6843 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.050 | 5.3148 | 5.318 | +5.317 | 0.6982 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 5.0999 | 5.102 | +5.101 | 0.5684 | `PASS` |
| `counterfactual_nonce_swap` | 0.160 | 0.000 | 0.000 | 2.7027 | 2.701 | +2.700 | 0.7302 | `PASS` |

## Qwen3-8B->E4B — `bf16`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.950 | 0.0000 | 0.001 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.480 | 0.250 | 0.250 | 1.0619 | 1.065 | +1.064 | 0.8382 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 10.4583 | 10.466 | +10.465 | 0.5033 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | 9.6581 | 9.667 | +9.666 | 0.5756 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.100 | 3.5192 | 3.527 | +3.527 | 0.8136 | `PASS` |
| `random_or_shuffled_spoke` | 0.040 | 0.000 | 0.050 | 4.1576 | 4.165 | +4.164 | 0.7877 | `PASS` |
| `counterfactual_nonce_swap` | 0.600 | 0.000 | 0.000 | 1.0645 | 1.059 | +1.058 | 0.8162 | `PASS` |

## Qwen3-8B->E4B — `3bit`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.950 | 0.0000 | 0.001 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.600 | 0.300 | 0.200 | 1.0660 | 1.069 | +1.068 | 0.8382 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 10.4583 | 10.466 | +10.465 | 0.5033 | `PASS` |
| `seam_only` | 0.000 | 0.000 | 0.000 | 9.6581 | 9.667 | +9.666 | 0.5756 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.100 | 3.5809 | 3.589 | +3.588 | 0.8139 | `PASS` |
| `random_or_shuffled_spoke` | 0.040 | 0.000 | 0.050 | 4.1559 | 4.163 | +4.162 | 0.7878 | `PASS` |
| `counterfactual_nonce_swap` | 0.520 | 0.000 | 0.000 | 1.1695 | 1.165 | +1.164 | 0.8159 | `PASS` |

## Honest Context-Scaling Latency Table
- `production_ready`: `False` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)
| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 9845161 | 9.742 | 245.496 | 8.398 | 4.500 | 268.137 | 42.000 | 0.16x | EAGER_UNPACK_BOTTLENECK (91.6% of TTFT; unpack=245.50ms vs spoke=8.40ms) |
| 16384 | 39336362 | 33.851 | 879.687 | 27.590 | 4.500 | 945.629 | 331.776 | 0.35x | EAGER_UNPACK_BOTTLENECK (93.0% of TTFT; unpack=879.69ms vs spoke=27.59ms) |
| 32768 | 78657962 | 64.897 | 2619.040 | 51.312 | 4.500 | 2739.749 | 977.479 | 0.36x | EAGER_UNPACK_BOTTLENECK (95.6% of TTFT; unpack=2619.04ms vs spoke=51.31ms) |
