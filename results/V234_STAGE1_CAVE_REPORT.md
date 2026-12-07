# KVHawk v2.2.9 — Plato's Cave & Collapse Forensics Report

- **Elapsed:** `24.92s`
- **Prompts:** `5` held-out `src/kvhawk/*.py` files
- **Consumer Gram Aggregation:** E2B `{'4': 1, '9': 1, '14': 5}` | E4B `{'5': 1, '11': 1, '17': 1, '23': 4}`

## Suspect C — Span-Boundary Jitter Code Audit
- Reported events: `None`
- Verdict: CONFIRMED_TOKEN_MISALIGNMENT: At lines 815-844 of benchmarks/v228/train_v226_clean_taskblind.py, `spans` is padded to `split` (`len(p_ids)`) and `apply_utf8_span_boundary_jitter` is called independently for K (`zk`) and V (`zv`) on every canonical band (`rng` draws distinct shifts `+/-1` at p=0.25 per slot for K vs V and per band), while TargetRoPE (`cos_p, sin_p`), OKV targets (`t_pre_np`), and `o_oracle` remain unshifted at slot `t`. Across 400 steps x 2 directions x 3 bands (~229 prefix tokens), this injected 137,494 +/-1-token K/V/RoPE misalignments, incentivizing spokes to blur/smooth local token identity toward a corpus prior.

## E4B->E2B (bf16)
- High-ΔNLL (>1.5 nats) tokens per doc: `[36, 67, 87, 84, 65]`

| Layer | Consumers | cos_K | theta_eff | sigma_active | sigma_null | Top-5 Surv (Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 0.4949 | 60.33° | 0.4689 | 0.6583 | 0.3028 / 0.031 | 0.3368 | 0.6632 |
| 9 | 1 | 0.2835 | 73.52° | 0.4839 | 0.8302 | 0.244 / 0.0234 | 0.2536 | 0.7464 |
| 14 | 5 | 0.2440 | 75.87° | 0.3977 | 0.8350 | 0.1749 / 0.0218 | 0.1849 | 0.8151 |

## E2B->E4B (bf16)
- High-ΔNLL (>1.5 nats) tokens per doc: `[33, 105, 78, 67, 53]`

| Layer | Consumers | cos_K | theta_eff | sigma_active | sigma_null | Top-5 Surv (Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 0.6128 | 52.20° | 0.6130 | 0.5314 | 0.4047 / 0.0246 | 0.5710 | 0.4290 |
| 11 | 1 | 0.4395 | 63.92° | 0.5868 | 0.7320 | 0.2977 / 0.0245 | 0.3912 | 0.6088 |
| 17 | 1 | 0.3256 | 70.99° | 0.5962 | 0.7632 | 0.226 / 0.0287 | 0.3789 | 0.6211 |
| 23 | 4 | 0.3355 | 70.39° | 0.5098 | 0.8088 | 0.2095 / 0.0298 | 0.2843 | 0.7157 |

## E4B->E2B (3bit)
- High-ΔNLL (>1.5 nats) tokens per doc: `[36, 67, 87, 84, 65]`

| Layer | Consumers | cos_K | theta_eff | sigma_active | sigma_null | Top-5 Surv (Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 0.4885 | 60.76° | 0.4702 | 0.6588 | 0.2878 / 0.0308 | 0.3377 | 0.6623 |
| 9 | 1 | 0.2767 | 73.93° | 0.4841 | 0.8309 | 0.2325 / 0.0244 | 0.2534 | 0.7466 |
| 14 | 5 | 0.2403 | 76.09° | 0.3979 | 0.8350 | 0.1699 / 0.0224 | 0.1851 | 0.8149 |

## E2B->E4B (3bit)
- High-ΔNLL (>1.5 nats) tokens per doc: `[33, 105, 78, 67, 53]`

| Layer | Consumers | cos_K | theta_eff | sigma_active | sigma_null | Top-5 Surv (Mount / Wrong) | Active Err Frac | Cave Null Frac |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 0.6053 | 52.75° | 0.6143 | 0.5315 | 0.3857 / 0.0241 | 0.5719 | 0.4281 |
| 11 | 1 | 0.4323 | 64.38° | 0.5870 | 0.7319 | 0.2817 / 0.0234 | 0.3914 | 0.6086 |
| 17 | 1 | 0.3165 | 71.54° | 0.5964 | 0.7631 | 0.2052 / 0.0265 | 0.3791 | 0.6209 |
| 23 | 4 | 0.3303 | 70.71° | 0.5095 | 0.8078 | 0.198 / 0.0311 | 0.2846 | 0.7154 |

