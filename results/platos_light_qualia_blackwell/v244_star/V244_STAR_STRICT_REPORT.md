# KVHawk v2.2.8-eval-rev5 Strict Plato's Light Scorecard (live_gpu_zero_shot_star_topology)

- **Schema:** `kvhawk.eval_kvlight_strict/v2.2.8-rev5`
- **Status:** `PASS`

## Qwen3-8B->Llama-3.1-8B — `bf16`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.850 | 1.000 | 0.0000 | 0.075 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.040 | 0.000 | 0.050 | 3.0759 | 3.210 | +3.135 | 0.6953 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 3.6328 | 3.780 | +3.706 | 0.5986 | `PASS` |
| `seam_only` | 0.000 | 0.050 | 0.100 | 3.2528 | 3.395 | +3.320 | 0.6477 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.100 | 3.5135 | 3.650 | +3.576 | 0.6741 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.050 | 4.2190 | 4.425 | +4.350 | 0.5616 | `PASS` |
| `counterfactual_nonce_swap` | 0.040 | 0.000 | 0.000 | 3.4192 | 3.538 | +3.463 | 0.6906 | `PASS` |

## Qwen3-8B->Llama-3.1-8B — `3bit`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.850 | 1.000 | 0.0000 | 0.075 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.040 | 0.000 | 0.100 | 3.0889 | 3.219 | +3.144 | 0.6914 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 3.6328 | 3.780 | +3.706 | 0.5986 | `PASS` |
| `seam_only` | 0.000 | 0.050 | 0.100 | 3.2528 | 3.395 | +3.320 | 0.6477 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.050 | 3.4674 | 3.599 | +3.525 | 0.6717 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.050 | 4.1812 | 4.387 | +4.312 | 0.5639 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | 3.4426 | 3.557 | +3.483 | 0.6870 | `PASS` |

## Llama-3.1-8B->Qwen3-8B — `bf16`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.050 | 0.0000 | 0.000 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | 3.8464 | 3.848 | +3.848 | 0.6607 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 5.8975 | 5.900 | +5.900 | 0.6290 | `PASS` |
| `seam_only` | 0.000 | 0.050 | 0.000 | 5.1845 | 5.184 | +5.184 | 0.6843 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | 4.6593 | 4.660 | +4.660 | 0.6390 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 5.1134 | 5.113 | +5.113 | 0.5697 | `PASS` |
| `counterfactual_nonce_swap` | 0.040 | 0.000 | 0.000 | 3.6360 | 3.637 | +3.636 | 0.6491 | `PASS` |

## Llama-3.1-8B->Qwen3-8B — `3bit`
| Arm | Track A SemCF Norm EM | Track B CodeQA Norm EM | MultiTurn Norm EM | OracleCont KL | OracleCont NLL | Delta_NLL | Attn-Out Cos | Overfit Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `native_oracle` | 1.000 | 0.900 | 0.050 | 0.0000 | 0.000 | +0.000 | 1.0000 | `PASS` |
| `mounted` | 0.000 | 0.000 | 0.000 | 4.0072 | 4.010 | +4.009 | 0.6759 | `PASS` |
| `no_context` | 0.000 | 0.000 | 0.000 | 5.8975 | 5.900 | +5.900 | 0.6290 | `PASS` |
| `seam_only` | 0.000 | 0.050 | 0.000 | 5.1845 | 5.184 | +5.184 | 0.6843 | `PASS` |
| `wrong_cartridge` | 0.000 | 0.000 | 0.000 | 4.8779 | 4.880 | +4.879 | 0.6556 | `PASS` |
| `random_or_shuffled_spoke` | 0.000 | 0.000 | 0.000 | 5.1308 | 5.131 | +5.130 | 0.5758 | `PASS` |
| `counterfactual_nonce_swap` | 0.000 | 0.000 | 0.000 | 3.8639 | 3.865 | +3.864 | 0.6617 | `PASS` |

## Honest Context-Scaling Latency Table
- `production_ready`: `False` (requires `speedup_4k > 1.0` and `speedup_32k > 5.0`)
| Context | wire_bytes | H2D_ms | unpack_ms | spoke_ms | seam_prefill_ms | total_mount_TTFT_ms | native_prefill_ms | speedup_x | Bottleneck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4096 | 9845161 | 4.660 | 126.332 | 14.926 | 4.500 | 150.418 | 42.000 | 0.28x | EAGER_UNPACK_BOTTLENECK (84.0% of TTFT; unpack=126.33ms vs spoke=14.93ms) |
| 16384 | 39336362 | 33.356 | 905.277 | 51.414 | 4.500 | 994.547 | 331.776 | 0.33x | EAGER_UNPACK_BOTTLENECK (91.0% of TTFT; unpack=905.28ms vs spoke=51.41ms) |
| 32768 | 78657962 | 64.172 | 2329.659 | 98.928 | 4.500 | 2497.258 | 977.479 | 0.39x | EAGER_UNPACK_BOTTLENECK (93.3% of TTFT; unpack=2329.66ms vs spoke=98.93ms) |
