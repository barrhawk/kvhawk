# Plato's Light — Qualia Blackwell Suite Independent Skeptic Audit

- **Audit Schema:** `kvhawk.platos_light_public_audit/v1.0`
- **Cryptographic & Arithmetic Integrity:** `PASS`
- **Bootstrap Config:** `seed=228`, `resamples=1000` (pure Python stdlib, zero scipy/torch)
- **Automatic Honesty Red-Flag Warnings:** `26`
- **Locked `eval_kvlight_strict.py` SHA-256:** `VERIFIED` (`3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33` vs `3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33`)

## Automatic Honesty Red-Flag Warnings

- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [E4B->Qwen3-8B:bf16] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:bf16] Negative control 'wrong_cartridge' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:bf16] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [E4B->Qwen3-8B:3bit] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:3bit] Negative control 'wrong_cartridge' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:3bit] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:bf16] Negative control 'wrong_cartridge' scored 2/20 (10.0%) EM on 'multiturn': multiturn:ctx_wal_12_12 (128 -> Answer: 128), multiturn:ctx_scrape_17_17 (9100 -> Answer: 9100)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:bf16] Negative control 'random_or_shuffled_spoke' scored 1/25 (4.0%) EM on 'track_a_semantic_cf': semantic_cf:semcf_06_artifact_mirror_zone (us-west-2 -> Answer: us-west-2)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:bf16] Negative control 'random_or_shuffled_spoke' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:3bit] Negative control 'wrong_cartridge' scored 2/20 (10.0%) EM on 'multiturn': multiturn:ctx_wal_12_12 (128 -> Answer: 128), multiturn:ctx_scrape_17_17 (9100 -> Answer: 9100)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:3bit] Negative control 'random_or_shuffled_spoke' scored 1/25 (4.0%) EM on 'track_a_semantic_cf': semantic_cf:semcf_06_artifact_mirror_zone (us-west-2 -> Answer: us-west-2)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:3bit] Negative control 'random_or_shuffled_spoke' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:bf16] Negative control 'wrong_cartridge' scored 2/20 (10.0%) EM on 'multiturn': multiturn:ctx_router_03_3 (active_standby -> Answer: active_standby), multiturn:ctx_scrape_17_17 (9100 -> Answer: 9100)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:bf16] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> WorkspaceWatcher)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:bf16] Negative control 'seam_only' scored 2/20 (10.0%) EM on 'multiturn': multiturn:ctx_router_03_3 (active_standby -> failover_mode=active_standby.), multiturn:ctx_scrape_17_17 (9100 -> Answer: 9100)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:bf16] Negative control 'random_or_shuffled_spoke' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_router_03_3 (active_standby -> failover_mode=active_standby)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:3bit] Negative control 'wrong_cartridge' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_scrape_17_17 (9100 -> Answer: 9100)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:3bit] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> WorkspaceWatcher)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:3bit] Negative control 'seam_only' scored 2/20 (10.0%) EM on 'multiturn': multiturn:ctx_router_03_3 (active_standby -> failover_mode=active_standby.), multiturn:ctx_scrape_17_17 (9100 -> Answer: 9100)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->Llama-3.1-8B:3bit] Negative control 'random_or_shuffled_spoke' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_router_03_3 (active_standby -> ingress_host=10.0.0.1, failover_mode=active_standby)
- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [Llama-3.1-8B->Qwen3-8B:bf16] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Llama-3.1-8B->Qwen3-8B:bf16] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `MOUNTED_ZERO_EM`]** [Llama-3.1-8B->Qwen3-8B:bf16] Asymmetric transfer failure: mounted scored 0/65 (0.0%) EM across all tracks while native_oracle scored 67.7%.
- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [Llama-3.1-8B->Qwen3-8B:3bit] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Llama-3.1-8B->Qwen3-8B:3bit] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `MOUNTED_ZERO_EM`]** [Llama-3.1-8B->Qwen3-8B:3bit] Asymmetric transfer failure: mounted scored 0/65 (0.0%) EM across all tracks while native_oracle scored 67.7%.

## Executive Summary Scorecard (All Audited Directions)

| Source | Direction | Track A Mounted | Track A CF-Swap | Track A Wrong | Track A Dual-Flips | All Dual-Flips | Fisher `p` (TrA M vs W) | Binom `p` (`p_side=0.05`) | KL Reduction vs Wrong [95% CI] | KL Reduction vs Seam [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v243b_pls_strict_examples.jsonl` | `E4B->Qwen3-8B:bf16` | 6/25 (24%) | 2/25 (8%) | 0/25 (0%) | 2/25 | 2/65 | 0.0111 | 0.0018 | +2.269 [+1.807, +2.796] | +2.171 [+1.608, +2.754] |
| `v243b_pls_strict_examples.jsonl` | `E4B->Qwen3-8B:3bit` | 7/25 (28%) | 4/25 (16%) | 0/25 (0%) | 3/25 | 3/65 | 0.0048 | 3.45e-05 | +2.301 [+1.815, +2.827] | +2.171 [+1.605, +2.763] |
| `v243b_pls_strict_examples.jsonl` | `Qwen3-8B->E4B:bf16` | 12/25 (48%) | 15/25 (60%) | 0/25 (0%) | 7/25 | 7/65 | 4.28e-05 | 2.82e-13 | +2.457 [+2.072, +2.889] | +8.596 [+8.107, +9.095] |
| `v243b_pls_strict_examples.jsonl` | `Qwen3-8B->E4B:3bit` | 15/25 (60%) | 13/25 (52%) | 0/25 (0%) | 8/25 | 8/65 | 1.45e-06 | 1.59e-15 | +2.515 [+2.117, +2.953] | +8.592 [+8.112, +9.086] |
| `v244_star_strict_examples.jsonl` | `Qwen3-8B->Llama-3.1-8B:bf16` | 1/25 (4%) | 1/25 (4%) | 0/25 (0%) | 0/25 | 0/65 | 0.5000 | 1.0000 | +0.438 [+0.328, +0.548] | +0.177 [+0.049, +0.313] |
| `v244_star_strict_examples.jsonl` | `Qwen3-8B->Llama-3.1-8B:3bit` | 1/25 (4%) | 0/25 (0%) | 0/25 (0%) | 0/25 | 0/65 | 0.5000 | 1.0000 | +0.379 [+0.270, +0.480] | +0.164 [+0.045, +0.291] |
| `v244_star_strict_examples.jsonl` | `Llama-3.1-8B->Qwen3-8B:bf16` | 0/25 (0%) | 1/25 (4%) | 0/25 (0%) | 0/25 | 0/65 | 1.0000 | 1.0000 | +0.813 [+0.524, +1.087] | +1.338 [+0.818, +1.843] |
| `v244_star_strict_examples.jsonl` | `Llama-3.1-8B->Qwen3-8B:3bit` | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) | 0/25 | 0/65 | 1.0000 | 1.0000 | +0.871 [+0.573, +1.159] | +1.177 [+0.737, +1.622] |

## Receipt File: `v243b_pls_strict_examples.jsonl`

- **Path:** `results/platos_light_qualia_blackwell/v243b_fix/v243b_pls_strict_examples.jsonl`
- **SHA-256:** `de794e66a78d00cb384d9d1d0168b09a62eacbcd25f98cbce6899a372f01f33f`
- **Total Records:** `1820`

### Direction: `E4B->Qwen3-8B:bf16`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 6/25 (0.240) | 1.6328 | 2/20 (0.100) | 4.6850 | 0/20 (0.000) | 3.0694 | 8/65 (0.123) | 3.0140 | 0.7503 |
| `counterfactual_nonce_swap` | 2/25 (0.080) | 2.1303 | 0/20 (0.000) | 3.4142 | 0/20 (0.000) | 2.7322 | 2/65 (0.031) | 2.7106 | 0.7278 |
| `wrong_cartridge` | 0/25 (0.000) | 4.0053 | 0/20 (0.000) | 5.9396 | 1/20 (0.050) | 6.2228 | 1/65 (0.015) | 5.2828 | 0.6966 |
| `seam_only` | 0/25 (0.000) | 3.6326 | 1/20 (0.050) | 5.6945 | 0/20 (0.000) | 6.6146 | 1/65 (0.015) | 5.1845 | 0.6843 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.0535 | 0/20 (0.000) | 5.6251 | 0/20 (0.000) | 5.8612 | 0/65 (0.000) | 5.0933 | 0.5685 |
| `no_context` | 0/25 (0.000) | 4.0468 | 0/20 (0.000) | 6.9486 | 0/20 (0.000) | 7.1597 | 0/65 (0.000) | 5.8975 | 0.6290 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 6/25 vs 0/25 (`p=0.0111`) | 2/25 vs 0/25 (`p=0.2449`) | 2/25 | `0.0018` | `0.0258` |
| track_b_code_qa | 2/20 vs 0/20 (`p=0.2436`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 0/20 vs 1/20 (`p=1.0000`) | 0/20 vs 1/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 8/65 vs 1/65 (`p=0.0164`) | 2/65 vs 1/65 (`p=0.5000`) | 2/65 | `0.0117` | `0.1380` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 3.0140 | 5.2828 | +2.2688 | [+1.8067, +2.7959] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 1.6328 | 4.0053 | +2.3724 | [+1.7211, +3.2182] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 4.6850 | 5.9396 | +1.2546 | [+0.6821, +1.8547] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 3.0694 | 6.2228 | +3.1534 | [+2.2181, +4.2119] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 3.0140 | 5.1845 | +2.1705 | [+1.6076, +2.7542] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 1.6328 | 3.6326 | +1.9997 | [+1.2064, +2.8460] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 4.6850 | 5.6945 | +1.0095 | [+0.2673, +1.7648] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 3.0694 | 6.6146 | +3.5451 | [+2.5203, +4.8035] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`2/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.061) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.055) | `Answer: zero-trust-strict-replay-protection` (2.861) |
| `semantic_cf:semcf_20_ratelimit_overflow` | `THROTTLE` -> `Answer: THROTTLE` (0.037) | `REJECT` -> `Answer: REJECT` (0.000) | `Answer: overflow_response_action=drop_new_tokens` (1.637) |

### Direction: `E4B->Qwen3-8B:3bit`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 7/25 (0.280) | 1.5594 | 1/20 (0.050) | 4.7485 | 0/20 (0.000) | 3.0963 | 8/65 (0.123) | 3.0135 | 0.7525 |
| `counterfactual_nonce_swap` | 4/25 (0.160) | 1.9797 | 0/20 (0.000) | 3.5108 | 0/20 (0.000) | 2.7984 | 4/65 (0.062) | 2.7027 | 0.7302 |
| `wrong_cartridge` | 0/25 (0.000) | 4.1138 | 0/20 (0.000) | 6.0866 | 1/20 (0.050) | 6.0444 | 1/65 (0.015) | 5.3148 | 0.6982 |
| `seam_only` | 0/25 (0.000) | 3.6326 | 1/20 (0.050) | 5.6945 | 0/20 (0.000) | 6.6146 | 1/65 (0.015) | 5.1845 | 0.6843 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.0612 | 0/20 (0.000) | 5.6133 | 0/20 (0.000) | 5.8850 | 0/65 (0.000) | 5.0999 | 0.5684 |
| `no_context` | 0/25 (0.000) | 4.0468 | 0/20 (0.000) | 6.9486 | 0/20 (0.000) | 7.1597 | 0/65 (0.000) | 5.8975 | 0.6290 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 7/25 vs 0/25 (`p=0.0048`) | 4/25 vs 0/25 (`p=0.0549`) | 3/25 | `3.45e-05` | `0.0020` |
| track_b_code_qa | 1/20 vs 0/20 (`p=0.5000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 0/20 vs 1/20 (`p=1.0000`) | 0/20 vs 1/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 8/65 vs 1/65 (`p=0.0164`) | 4/65 vs 1/65 (`p=0.1826`) | 3/65 | `0.0006` | `0.0276` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 3.0135 | 5.3148 | +2.3013 | [+1.8151, +2.8270] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 1.5594 | 4.1138 | +2.5544 | [+1.8205, +3.4280] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 4.7485 | 6.0866 | +1.3381 | [+0.7085, +2.0116] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 3.0963 | 6.0444 | +2.9481 | [+2.0332, +4.0016] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 3.0135 | 5.1845 | +2.1710 | [+1.6051, +2.7625] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 1.5594 | 3.6326 | +2.0732 | [+1.2569, +2.9121] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 4.7485 | 5.6945 | +0.9460 | [+0.1423, +1.7540] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 3.0963 | 6.6146 | +3.5183 | [+2.5451, +4.7805] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`3/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.140) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.132) | `Answer: zero-trust-strict-replay-protection` (3.019) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.036) | `ISOLATE` -> `Answer: ISOLATE` (0.137) | `Answer: no_preemption` (3.833) |
| `semantic_cf:semcf_20_ratelimit_overflow` | `THROTTLE` -> `Answer: THROTTLE` (0.023) | `REJECT` -> `Answer: REJECT` (0.000) | `Answer: overflow_response_action=drop_new_tokens` (1.808) |

### Direction: `Qwen3-8B->E4B:bf16`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 12/25 (0.480) | 0.4781 | 5/20 (0.250) | 1.6269 | 5/20 (0.250) | 1.2266 | 22/65 (0.338) | 1.0619 | 0.8382 |
| `counterfactual_nonce_swap` | 15/25 (0.600) | 0.6026 | 0/20 (0.000) | 1.3285 | 0/20 (0.000) | 1.3781 | 15/65 (0.231) | 1.0645 | 0.8162 |
| `wrong_cartridge` | 0/25 (0.000) | 2.3614 | 0/20 (0.000) | 4.8103 | 2/20 (0.100) | 3.6754 | 2/65 (0.031) | 3.5192 | 0.8136 |
| `seam_only` | 0/25 (0.000) | 8.9012 | 0/20 (0.000) | 10.5258 | 0/20 (0.000) | 9.7365 | 0/65 (0.000) | 9.6581 | 0.5756 |
| `random_or_shuffled_spoke` | 1/25 (0.040) | 2.9588 | 0/20 (0.000) | 5.2175 | 1/20 (0.050) | 4.5963 | 2/65 (0.031) | 4.1576 | 0.7877 |
| `no_context` | 0/25 (0.000) | 9.2718 | 0/20 (0.000) | 11.9802 | 0/20 (0.000) | 10.4195 | 0/65 (0.000) | 10.4583 | 0.5033 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 12/25 vs 0/25 (`p=4.28e-05`) | 15/25 vs 0/25 (`p=1.45e-06`) | 7/25 | `2.82e-13` | `4.10e-09` |
| track_b_code_qa | 5/20 vs 0/20 (`p=0.0236`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 5/20 vs 2/20 (`p=0.2037`) | 0/20 vs 2/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 22/65 vs 2/65 (`p=2.95e-06`) | 15/65 vs 2/65 (`p=0.0006`) | 7/65 | `3.74e-10` | `4.19e-06` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.0619 | 3.5192 | +2.4573 | [+2.0719, +2.8893] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.4781 | 2.3614 | +1.8833 | [+1.2912, +2.5306] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 1.6269 | 4.8103 | +3.1834 | [+2.4276, +3.9464] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.2266 | 3.6754 | +2.4488 | [+1.9795, +3.0200] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.0619 | 9.6581 | +8.5962 | [+8.1065, +9.0947] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.4781 | 8.9012 | +8.4231 | [+7.6379, +9.2418] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 1.6269 | 10.5258 | +8.8989 | [+7.8709, +9.9194] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.2266 | 9.7365 | +8.5099 | [+7.8331, +9.1620] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`7/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_01_incident_containment` | `QUARANTINE` -> `Answer: QUARANTINE` (0.019) | `ROLLBACK` -> `Answer: ROLLBACK` (0.258) | `Answer: log_and_continue` (1.076) |
| `semantic_cf:semcf_02_oncall_commander` | `Vega` -> `Answer: Vega` (0.786) | `Orion` -> `Answer: Orion` (0.079) | `Answer: N/A` (7.462) |
| `semantic_cf:semcf_03_control_ingress_port` | `8443` -> `Answer: 8443` (0.177) | `5432` -> `Answer: 5432` (0.405) | `Answer: 3113` (0.529) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.241) | `ISOLATE` -> `Answer: ISOLATE` (0.085) | `Answer: None` (1.786) |
| `semantic_cf:semcf_12_interzone_transport` | `MUTUAL_TLS` -> `Answer: MUTUAL_TLS` (0.091) | `PLAIN_TCP` -> `Answer: PLAIN_TCP` (0.292) | `Answer: TCP_STREAM` (1.709) |
| `semantic_cf:semcf_13_db_topology_mode` | `ACTIVE_PASSIVE` -> `Answer: ACTIVE_PASSIVE` (0.159) | `ACTIVE_ACTIVE` -> `Answer: ACTIVE_ACTIVE` (0.075) | `Answer: N/A` (1.232) |
| `semantic_cf:semcf_23_alert_severity_tier` | `CRITICAL` -> `Answer: CRITICAL` (0.085) | `DEFERRED` -> `Answer: DEFERRED` (0.283) | `Answer: LOW` (0.558) |

### Direction: `Qwen3-8B->E4B:3bit`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 15/25 (0.600) | 0.5067 | 6/20 (0.300) | 1.7023 | 4/20 (0.200) | 1.1288 | 25/65 (0.385) | 1.0660 | 0.8382 |
| `counterfactual_nonce_swap` | 13/25 (0.520) | 0.6470 | 0/20 (0.000) | 1.3463 | 0/20 (0.000) | 1.6460 | 13/65 (0.200) | 1.1695 | 0.8159 |
| `wrong_cartridge` | 0/25 (0.000) | 2.4883 | 0/20 (0.000) | 4.8441 | 2/20 (0.100) | 3.6835 | 2/65 (0.031) | 3.5809 | 0.8139 |
| `seam_only` | 0/25 (0.000) | 8.9012 | 0/20 (0.000) | 10.5258 | 0/20 (0.000) | 9.7365 | 0/65 (0.000) | 9.6581 | 0.5756 |
| `random_or_shuffled_spoke` | 1/25 (0.040) | 2.9522 | 0/20 (0.000) | 5.2257 | 1/20 (0.050) | 4.5908 | 2/65 (0.031) | 4.1559 | 0.7878 |
| `no_context` | 0/25 (0.000) | 9.2718 | 0/20 (0.000) | 11.9802 | 0/20 (0.000) | 10.4195 | 0/65 (0.000) | 10.4583 | 0.5033 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 15/25 vs 0/25 (`p=1.45e-06`) | 13/25 vs 0/25 (`p=1.47e-05`) | 8/25 | `1.59e-15` | `9.29e-11` |
| track_b_code_qa | 6/20 vs 0/20 (`p=0.0101`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 4/20 vs 2/20 (`p=0.3307`) | 0/20 vs 2/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 25/65 vs 2/65 (`p=2.37e-07`) | 13/65 vs 2/65 (`p=0.0023`) | 8/65 | `6.79e-12` | `3.04e-07` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.0660 | 3.5809 | +2.5149 | [+2.1173, +2.9534] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.5067 | 2.4883 | +1.9815 | [+1.3635, +2.6895] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 1.7023 | 4.8441 | +3.1418 | [+2.3903, +3.8742] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.1288 | 3.6835 | +2.5546 | [+2.0824, +3.1038] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.0660 | 9.6581 | +8.5920 | [+8.1115, +9.0858] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.5067 | 8.9012 | +8.3944 | [+7.6030, +9.2021] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 1.7023 | 10.5258 | +8.8234 | [+7.7862, +9.8164] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.1288 | 9.7365 | +8.6076 | [+7.9310, +9.2702] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`8/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_00_dr_failover_region` | `eu-central-1` -> `Answer: eu-central-1` (0.227) | `ap-south-1` -> `Answer: ap-south-1` (0.073) | `I do not have access to a "Disaster Recovery Runbook" or any document containing the `primary_failover_region`. The provided text contains technical specifications for system components (like `INCR_RATE_MS`, `shard` (2.724) |
| `semantic_cf:semcf_01_incident_containment` | `QUARANTINE` -> `Answer: QUARANTINE` (0.017) | `ROLLBACK` -> `Answer: ROLLBACK` (0.134) | `Answer: none` (1.170) |
| `semantic_cf:semcf_03_control_ingress_port` | `8443` -> `Answer: 8443` (0.179) | `5432` -> `Answer: 5432` (0.375) | `Answer: 3111` (0.539) |
| `semantic_cf:semcf_04_sla_support_tier` | `PLATINUM` -> `Answer: PLATINUM` (0.243) | `BRONZE` -> `Answer: BRONZE` (0.211) | `Answer: Not found` (1.128) |
| `semantic_cf:semcf_06_artifact_mirror_zone` | `us-west-2` -> `Answer: us-west-2` (0.015) | `ap-northeast-1` -> `Answer: ap-northeast-1` (0.109) | `Answer: us-east-1` (0.298) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.164) | `ISOLATE` -> `Answer: ISOLATE` (0.053) | `Answer: None` (1.854) |
| `semantic_cf:semcf_13_db_topology_mode` | `ACTIVE_PASSIVE` -> `Answer: ACTIVE_PASSIVE` (0.168) | `ACTIVE_ACTIVE` -> `Answer: ACTIVE_ACTIVE` (0.104) | `Answer: N/A` (1.350) |
| `semantic_cf:semcf_24_canary_gate_policy` | `MANUAL_APPROVAL` -> `Answer: MANUAL_APPROVAL` (0.395) | `AUTO_PROMOTE` -> `Answer: AUTO_PROMOTE` (0.349) | `Answer: canary_promotion_policy_25_percent_or_more` (2.639) |

## Receipt File: `v244_star_strict_examples.jsonl`

- **Path:** `results/platos_light_qualia_blackwell/v244_star/v244_star_strict_examples.jsonl`
- **SHA-256:** `32eac1215768f81396c2d8b39b6a519dd1052d09ba99f0347307e8a549d34827`
- **Total Records:** `1820`

### Direction: `Qwen3-8B->Llama-3.1-8B:bf16`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 17/20 (0.850) | 0.0000 | 20/20 (1.000) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 1/25 (0.040) | 2.0818 | 0/20 (0.000) | 3.7731 | 1/20 (0.050) | 3.6213 | 2/65 (0.031) | 3.0759 | 0.6953 |
| `counterfactual_nonce_swap` | 1/25 (0.040) | 2.1926 | 0/20 (0.000) | 3.1684 | 0/20 (0.000) | 5.2031 | 1/65 (0.015) | 3.4192 | 0.6906 |
| `wrong_cartridge` | 0/25 (0.000) | 2.5298 | 0/20 (0.000) | 4.0014 | 2/20 (0.100) | 4.2553 | 2/65 (0.031) | 3.5135 | 0.6741 |
| `seam_only` | 0/25 (0.000) | 2.3111 | 1/20 (0.050) | 3.8196 | 2/20 (0.100) | 3.8630 | 3/65 (0.046) | 3.2528 | 0.6477 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 3.6639 | 0/20 (0.000) | 4.2914 | 1/20 (0.050) | 4.8405 | 1/65 (0.015) | 4.2190 | 0.5616 |
| `no_context` | 0/25 (0.000) | 2.6636 | 0/20 (0.000) | 4.2033 | 0/20 (0.000) | 4.2738 | 0/65 (0.000) | 3.6328 | 0.5986 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 1/25 vs 0/25 (`p=0.5000`) | 1/25 vs 0/25 (`p=0.5000`) | 0/25 | `1.0000` | `1.0000` |
| track_b_code_qa | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 1/20 vs 2/20 (`p=0.8846`) | 0/20 vs 2/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 2/65 vs 2/65 (`p=0.6904`) | 1/65 vs 2/65 (`p=0.8779`) | 0/65 | `1.0000` | `1.0000` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 3.0759 | 3.5135 | +0.4377 | [+0.3283, +0.5477] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 2.0818 | 2.5298 | +0.4481 | [+0.2576, +0.6511] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 3.7731 | 4.0014 | +0.2284 | [+0.0630, +0.4056] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 3.6213 | 4.2553 | +0.6340 | [+0.4860, +0.8033] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 3.0759 | 3.2528 | +0.1769 | [+0.0488, +0.3126] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 2.0818 | 2.3111 | +0.2294 | [-0.0050, +0.4726] | `NO` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 3.7731 | 3.8196 | +0.0465 | [-0.1835, +0.2748] | `NO` |
| `mounted` vs `seam_only` | multiturn | 20 | 3.6213 | 3.8630 | +0.2417 | [+0.0081, +0.4328] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`0/65` verbatim)

_No dual-directional counterfactual flips recorded for this direction._

### Direction: `Qwen3-8B->Llama-3.1-8B:3bit`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 17/20 (0.850) | 0.0000 | 20/20 (1.000) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 1/25 (0.040) | 2.1246 | 0/20 (0.000) | 3.8157 | 2/20 (0.100) | 3.5675 | 3/65 (0.046) | 3.0889 | 0.6914 |
| `counterfactual_nonce_swap` | 0/25 (0.000) | 2.2445 | 0/20 (0.000) | 3.1658 | 0/20 (0.000) | 5.2169 | 0/65 (0.000) | 3.4426 | 0.6870 |
| `wrong_cartridge` | 0/25 (0.000) | 2.5404 | 0/20 (0.000) | 4.0225 | 1/20 (0.050) | 4.0712 | 1/65 (0.015) | 3.4674 | 0.6717 |
| `seam_only` | 0/25 (0.000) | 2.3111 | 1/20 (0.050) | 3.8196 | 2/20 (0.100) | 3.8630 | 3/65 (0.046) | 3.2528 | 0.6477 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 3.5953 | 0/20 (0.000) | 4.2551 | 1/20 (0.050) | 4.8398 | 1/65 (0.015) | 4.1812 | 0.5639 |
| `no_context` | 0/25 (0.000) | 2.6636 | 0/20 (0.000) | 4.2033 | 0/20 (0.000) | 4.2738 | 0/65 (0.000) | 3.6328 | 0.5986 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 1/25 vs 0/25 (`p=0.5000`) | 0/25 vs 0/25 (`p=1.0000`) | 0/25 | `1.0000` | `1.0000` |
| track_b_code_qa | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 2/20 vs 1/20 (`p=0.5000`) | 0/20 vs 1/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 3/65 vs 1/65 (`p=0.3096`) | 0/65 vs 1/65 (`p=1.0000`) | 0/65 | `1.0000` | `1.0000` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 3.0889 | 3.4674 | +0.3785 | [+0.2699, +0.4803] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 2.1246 | 2.5404 | +0.4157 | [+0.2451, +0.5974] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 3.8157 | 4.0225 | +0.2068 | [+0.0146, +0.3982] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 3.5675 | 4.0712 | +0.5037 | [+0.3633, +0.6563] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 3.0889 | 3.2528 | +0.1638 | [+0.0449, +0.2910] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 2.1246 | 2.3111 | +0.1865 | [-0.0269, +0.4079] | `NO` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 3.8157 | 3.8196 | +0.0038 | [-0.2349, +0.2412] | `NO` |
| `mounted` vs `seam_only` | multiturn | 20 | 3.5675 | 3.8630 | +0.2955 | [+0.1275, +0.4520] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`0/65` verbatim)

_No dual-directional counterfactual flips recorded for this direction._

### Direction: `Llama-3.1-8B->Qwen3-8B:bf16`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 0/25 (0.000) | 2.7850 | 0/20 (0.000) | 5.3189 | 0/20 (0.000) | 3.7006 | 0/65 (0.000) | 3.8464 | 0.6607 |
| `counterfactual_nonce_swap` | 1/25 (0.040) | 3.2295 | 0/20 (0.000) | 3.8170 | 0/20 (0.000) | 3.9630 | 1/65 (0.015) | 3.6360 | 0.6491 |
| `wrong_cartridge` | 0/25 (0.000) | 3.2661 | 0/20 (0.000) | 5.8197 | 0/20 (0.000) | 5.2405 | 0/65 (0.000) | 4.6593 | 0.6390 |
| `seam_only` | 0/25 (0.000) | 3.6326 | 1/20 (0.050) | 5.6945 | 0/20 (0.000) | 6.6146 | 1/65 (0.015) | 5.1845 | 0.6843 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.0194 | 0/20 (0.000) | 5.6806 | 0/20 (0.000) | 5.9136 | 0/65 (0.000) | 5.1134 | 0.5697 |
| `no_context` | 0/25 (0.000) | 4.0468 | 0/20 (0.000) | 6.9486 | 0/20 (0.000) | 7.1597 | 0/65 (0.000) | 5.8975 | 0.6290 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 0/25 vs 0/25 (`p=1.0000`) | 1/25 vs 0/25 (`p=0.5000`) | 0/25 | `1.0000` | `1.0000` |
| track_b_code_qa | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 0/65 vs 0/65 (`p=1.0000`) | 1/65 vs 0/65 (`p=0.5000`) | 0/65 | `1.0000` | `1.0000` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 3.8464 | 4.6593 | +0.8130 | [+0.5242, +1.0866] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 2.7850 | 3.2661 | +0.4811 | [+0.2566, +0.7554] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 5.3189 | 5.8197 | +0.5008 | [-0.0799, +1.0086] | `NO` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 3.7006 | 5.2405 | +1.5399 | [+1.0013, +2.1336] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 3.8464 | 5.1845 | +1.3382 | [+0.8181, +1.8426] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 2.7850 | 3.6326 | +0.8476 | [+0.2438, +1.3889] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 5.3189 | 5.6945 | +0.3756 | [-0.6301, +1.3372] | `NO` |
| `mounted` vs `seam_only` | multiturn | 20 | 3.7006 | 6.6146 | +2.9139 | [+2.1999, +3.8084] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`0/65` verbatim)

_No dual-directional counterfactual flips recorded for this direction._

### Direction: `Llama-3.1-8B->Qwen3-8B:3bit`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 0/25 (0.000) | 2.9982 | 0/20 (0.000) | 5.0275 | 0/20 (0.000) | 4.2482 | 0/65 (0.000) | 4.0072 | 0.6759 |
| `counterfactual_nonce_swap` | 0/25 (0.000) | 3.4965 | 0/20 (0.000) | 3.7829 | 0/20 (0.000) | 4.4042 | 0/65 (0.000) | 3.8639 | 0.6617 |
| `wrong_cartridge` | 0/25 (0.000) | 3.4771 | 0/20 (0.000) | 5.7044 | 0/20 (0.000) | 5.8022 | 0/65 (0.000) | 4.8779 | 0.6556 |
| `seam_only` | 0/25 (0.000) | 3.6326 | 1/20 (0.050) | 5.6945 | 0/20 (0.000) | 6.6146 | 1/65 (0.015) | 5.1845 | 0.6843 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.0226 | 0/20 (0.000) | 5.6985 | 0/20 (0.000) | 5.9484 | 0/65 (0.000) | 5.1308 | 0.5758 |
| `no_context` | 0/25 (0.000) | 4.0468 | 0/20 (0.000) | 6.9486 | 0/20 (0.000) | 7.1597 | 0/65 (0.000) | 5.8975 | 0.6290 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 0/25 vs 0/25 (`p=1.0000`) | 0/25 vs 0/25 (`p=1.0000`) | 0/25 | `1.0000` | `1.0000` |
| track_b_code_qa | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 0/65 vs 0/65 (`p=1.0000`) | 0/65 vs 0/65 (`p=1.0000`) | 0/65 | `1.0000` | `1.0000` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 4.0072 | 4.8779 | +0.8706 | [+0.5734, +1.1591] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 2.9982 | 3.4771 | +0.4789 | [+0.2448, +0.7386] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 5.0275 | 5.7044 | +0.6770 | [+0.1472, +1.2817] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 4.2482 | 5.8022 | +1.5540 | [+0.9824, +2.1192] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 4.0072 | 5.1845 | +1.1773 | [+0.7374, +1.6223] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 2.9982 | 3.6326 | +0.6344 | [-0.0012, +1.2157] | `NO` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 5.0275 | 5.6945 | +0.6670 | [-0.0708, +1.4879] | `NO` |
| `mounted` vs `seam_only` | multiturn | 20 | 4.2482 | 6.6146 | +2.3664 | [+1.7374, +3.1016] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`0/65` verbatim)

_No dual-directional counterfactual flips recorded for this direction._

## Triton Mount Benchmark Verification: `v235b_triton_mount_qwen3_32k.json`

- **Path:** `results/platos_light_qualia_blackwell/v235b_triton_mount_qwen3_32k.json`
- **SHA-256:** `ec24af7cf2ce3dc13f9594da192807838ee4c6dbe3ed73ab85ae7e0a187f927d`
- **Schema:** `kvhawk.v235b_triton_mount_qwen3_32k/v1` | **Device:** `NVIDIA RTX PRO 6000 Blackwell Server Edition`
- **Native Model:** `Qwen/Qwen3-8B` (`torch.bfloat16`, `attn=sdpa`, `weights=15.256 GiB`)
- **Checks:** `verified=True` | `max_sum_err_ms=0.0010 ms` (limit `0.01 ms`) | `all_single_shot=True` | `zero_synthetic_constants=True` | `parity_ok=True` (`max_abs_diff=1.43e-06`)

| Context | Mode | Real Seam (ms) | Fused GPU Mount (ms) | Fused Total TTFT (ms) | Real Native Prefill (ms) | vs Native GPU | vs Native Total | Unpack Speedup | Max Sum Err (ms) | Row OK |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4,096 | `single_shot` | 16.269 | 29.190 | 29.464 | 188.068 | 6.44x | 6.38x | 1904.31x | 0.0010 | `PASS` |
| 8,192 | `single_shot` | 16.142 | 44.667 | 44.992 | 398.562 | 8.92x | 8.86x | 2267.69x | 0.0010 | `PASS` |
| 16,384 | `single_shot` | 15.929 | 70.200 | 70.523 | 897.888 | 12.79x | 12.73x | 3372.13x | 0.0000 | `PASS` |
| 32,768 | `single_shot` | 15.908 | 123.429 | 123.736 | 2261.473 | 18.32x | 18.28x | 6083.72x | 0.0000 | `PASS` |
