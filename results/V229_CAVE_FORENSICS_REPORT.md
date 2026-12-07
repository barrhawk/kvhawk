# KVHawk v2.2.9 — Plato's Cave & Collapse Forensics Report

- **Elapsed:** `120.44s`
- **Prompts:** `5` held-out `src/kvhawk/*.py` files
- **Consumer Gram Aggregation:** E2B `{'4': 1, '9': 1, '14': 5}` | E4B `{'5': 1, '11': 1, '17': 1, '23': 4}`

## Suspect C — Span-Boundary Jitter Code Audit
- Reported events: `137494`
- Verdict: CONFIRMED_TOKEN_MISALIGNMENT: At lines 815-844 of benchmarks/v228/train_v226_clean_taskblind.py, `spans` is padded to `split` (`len(p_ids)`) and `apply_utf8_span_boundary_jitter` is called independently for K (`zk`) and V (`zv`) on every canonical band (`rng` draws distinct shifts `+/-1` at p=0.25 per slot for K vs V and per band), while TargetRoPE (`cos_p, sin_p`), OKV targets (`t_pre_np`), and `o_oracle` remain unshifted at slot `t`. Across 400 steps x 2 directions x 3 bands (~229 prefix tokens), this injected 137,494 +/-1-token K/V/RoPE misalignments, incentivizing spokes to blur/smooth local token identity toward a corpus prior.

## E4B->E2B (bf16)
- High-ΔNLL (>1.5 nats) tokens per doc: `[32, 66, 88, 87, 63]`

| Layer | Consumers | K CrossDoc Ratio | V CrossDoc Ratio | Top-5 Surv (Mount / Wrong) | Entropy (Nat / Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 0.5485 | 0.3502 | 0.144 / 0.0484 | 3.5301 / 4.5394 / 4.5768 | 0.3817 | 0.6183 |
| 9 | 1 | 0.5128 | 0.6040 | 0.1325 / 0.0257 | 3.7306 / 4.8242 / 4.8609 | 0.2741 | 0.7259 |
| 14 | 5 | 0.7474 | 0.4773 | 0.1013 / 0.0453 | 3.7579 / 4.6226 / 4.6384 | 0.2284 | 0.7716 |

## E2B->E4B (bf16)
- High-ΔNLL (>1.5 nats) tokens per doc: `[36, 102, 75, 67, 54]`

| Layer | Consumers | K CrossDoc Ratio | V CrossDoc Ratio | Top-5 Surv (Mount / Wrong) | Entropy (Nat / Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 0.4705 | 0.4473 | 0.0749 / 0.0287 | 3.429 / 4.8046 / 4.8007 | 0.6488 | 0.3512 |
| 11 | 1 | 0.4700 | 0.3010 | 0.1061 / 0.0307 | 3.5365 / 4.641 / 4.6362 | 0.4090 | 0.5910 |
| 17 | 1 | 0.4487 | 0.2921 | 0.0694 / 0.0348 | 3.6552 / 4.7579 / 4.727 | 0.3975 | 0.6025 |
| 23 | 4 | 0.5623 | 0.3112 | 0.0896 / 0.0403 | 3.8783 / 4.759 / 4.748 | 0.3048 | 0.6952 |

## E4B->E2B (3bit)
- High-ΔNLL (>1.5 nats) tokens per doc: `[32, 66, 88, 87, 63]`

| Layer | Consumers | K CrossDoc Ratio | V CrossDoc Ratio | Top-5 Surv (Mount / Wrong) | Entropy (Nat / Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 0.5437 | 0.3450 | 0.1418 / 0.0498 | 3.5301 / 4.5662 / 4.6024 | 0.3814 | 0.6186 |
| 9 | 1 | 0.5091 | 0.5976 | 0.1344 / 0.0262 | 3.7306 / 4.8408 / 4.8763 | 0.2753 | 0.7247 |
| 14 | 5 | 0.7402 | 0.4741 | 0.1022 / 0.0447 | 3.7579 / 4.6364 / 4.6545 | 0.2286 | 0.7714 |

## E2B->E4B (3bit)
- High-ΔNLL (>1.5 nats) tokens per doc: `[36, 102, 75, 67, 54]`

| Layer | Consumers | K CrossDoc Ratio | V CrossDoc Ratio | Top-5 Surv (Mount / Wrong) | Entropy (Nat / Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 0.4665 | 0.4415 | 0.0741 / 0.029 | 3.429 / 4.8116 / 4.8082 | 0.6487 | 0.3513 |
| 11 | 1 | 0.4661 | 0.2973 | 0.1063 / 0.0325 | 3.5365 / 4.6598 / 4.6506 | 0.4089 | 0.5911 |
| 17 | 1 | 0.4428 | 0.2885 | 0.0656 / 0.0343 | 3.6552 / 4.7801 / 4.7518 | 0.3972 | 0.6028 |
| 23 | 4 | 0.5572 | 0.3079 | 0.0888 / 0.0394 | 3.8783 / 4.7685 / 4.7571 | 0.3049 | 0.6951 |

