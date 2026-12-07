# Plato's Light v2.4.5 — Independent Public Skeptic Receipt Audit Pack

- **Audit Schema:** `kvhawk.platos_light_public_audit/v1.0`
- **Cryptographic & Arithmetic Integrity:** `PASS`
- **Bootstrap Config:** `seed=228`, `resamples=1000` (pure Python stdlib, zero scipy/torch)
- **Automatic Honesty Red-Flag Warnings:** `45`
- **Locked `eval_kvlight_strict.py` SHA-256:** `VERIFIED` (`3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33` vs `3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33`)

## Automatic Honesty Red-Flag Warnings

- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [E4B->Qwen3-8B:bf16] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:bf16] Negative control 'wrong_cartridge' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:bf16] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [E4B->Qwen3-8B:3bit] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:3bit] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `MOUNTED_ZERO_EM`]** [Qwen3-8B->E4B:bf16] Asymmetric transfer failure: mounted scored 0/65 (0.0%) EM across all tracks while native_oracle scored 95.4%.
- **[RED_FLAG: `MOUNTED_ZERO_EM`]** [Qwen3-8B->E4B:3bit] Asymmetric transfer failure: mounted scored 0/65 (0.0%) EM across all tracks while native_oracle scored 95.4%.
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
- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [E4B->Qwen3-8B:bf16] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:bf16] Negative control 'wrong_cartridge' scored 1/25 (4.0%) EM on 'track_a_semantic_cf': semantic_cf:semcf_03_control_ingress_port (8443 -> Answer: 8443)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:bf16] Negative control 'wrong_cartridge' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:bf16] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `ORACLE_LOW_ACCURACY`]** [E4B->Qwen3-8B:3bit] native_oracle on 'multiturn' is 1/20 (5.0% < 50.0%) — harness/formatting mismatch disqualifies clean EM claims on this track.
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:3bit] Negative control 'wrong_cartridge' scored 1/25 (4.0%) EM on 'track_a_semantic_cf': semantic_cf:semcf_03_control_ingress_port (8443 -> Answer: 8443)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:3bit] Negative control 'wrong_cartridge' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [E4B->Qwen3-8B:3bit] Negative control 'seam_only' scored 1/20 (5.0%) EM on 'track_b_code_qa': code_qa:repo_sym_watcher (WorkspaceWatcher -> Answer: WorkspaceWatcher)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:bf16] Negative control 'wrong_cartridge' scored 2/25 (8.0%) EM on 'track_a_semantic_cf': semantic_cf:semcf_06_artifact_mirror_zone (us-west-2 -> Answer: us-west-2), semantic_cf:semcf_18_egress_default_rule (DENY_ALL -> Answer: DENY_ALL)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:bf16] Negative control 'random_or_shuffled_spoke' scored 1/20 (5.0%) EM on 'multiturn': multiturn:ctx_tls_06_6 (72 -> Answer: 72)
- **[RED_FLAG: `NEGATIVE_CONTROL_HIT`]** [Qwen3-8B->E4B:3bit] Negative control 'wrong_cartridge' scored 2/25 (8.0%) EM on 'track_a_semantic_cf': semantic_cf:semcf_06_artifact_mirror_zone (us-west-2 -> Answer: us-west-2), semantic_cf:semcf_18_egress_default_rule (DENY_ALL -> Answer: DENY_ALL)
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
| `v234_eval_rev5_strict_examples.jsonl` | `E4B->E2B:bf16` | 7/25 (28%) | 9/25 (36%) | 0/25 (0%) | 2/25 | 4/65 | 0.0048 | 0.0018 | +2.456 [+2.143, +2.784] | +5.511 [+4.953, +6.067] |
| `v234_eval_rev5_strict_examples.jsonl` | `E4B->E2B:3bit` | 9/25 (36%) | 7/25 (28%) | 0/25 (0%) | 4/25 | 5/65 | 0.0008 | 4.74e-07 | +2.501 [+2.192, +2.816] | +5.563 [+4.989, +6.125] |
| `v234_eval_rev5_strict_examples.jsonl` | `E2B->E4B:bf16` | 13/25 (52%) | 10/25 (40%) | 0/25 (0%) | 6/25 | 12/65 | 1.47e-05 | 4.15e-11 | +2.429 [+2.070, +2.815] | +8.574 [+8.052, +9.049] |
| `v234_eval_rev5_strict_examples.jsonl` | `E2B->E4B:3bit` | 13/25 (52%) | 10/25 (40%) | 0/25 (0%) | 7/25 | 15/65 | 1.47e-05 | 2.82e-13 | +2.399 [+2.036, +2.769] | +8.587 [+8.032, +9.089] |
| `v243b_pls_strict_examples.jsonl` | `E4B->Qwen3-8B:bf16` | 16/25 (64%) | 10/25 (40%) | 0/25 (0%) | 7/25 | 7/65 | 4.15e-07 | 2.82e-13 | +2.781 [+2.235, +3.348] | +2.926 [+2.397, +3.467] |
| `v243b_pls_strict_examples.jsonl` | `E4B->Qwen3-8B:3bit` | 16/25 (64%) | 14/25 (56%) | 0/25 (0%) | 10/25 | 10/65 | 4.15e-07 | 3.01e-20 | +3.048 [+2.537, +3.603] | +3.414 [+2.834, +3.977] |
| `v243b_pls_strict_examples.jsonl` | `Qwen3-8B->E4B:bf16` | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) | 0/25 | 0/65 | 1.0000 | 1.0000 | +0.019 [-0.323, +0.370] | +4.575 [+4.138, +5.014] |
| `v243b_pls_strict_examples.jsonl` | `Qwen3-8B->E4B:3bit` | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) | 0/25 | 0/65 | 1.0000 | 1.0000 | +0.067 [-0.179, +0.314] | +4.668 [+4.210, +5.145] |
| `v243b_pls_strict_examples.jsonl` | `E4B->Qwen3-8B:bf16` | 6/25 (24%) | 2/25 (8%) | 0/25 (0%) | 2/25 | 2/65 | 0.0111 | 0.0018 | +2.269 [+1.807, +2.796] | +2.171 [+1.608, +2.754] |
| `v243b_pls_strict_examples.jsonl` | `E4B->Qwen3-8B:3bit` | 7/25 (28%) | 4/25 (16%) | 0/25 (0%) | 3/25 | 3/65 | 0.0048 | 3.45e-05 | +2.301 [+1.815, +2.827] | +2.171 [+1.605, +2.763] |
| `v243b_pls_strict_examples.jsonl` | `Qwen3-8B->E4B:bf16` | 12/25 (48%) | 15/25 (60%) | 0/25 (0%) | 7/25 | 7/65 | 4.28e-05 | 2.82e-13 | +2.457 [+2.072, +2.889] | +8.596 [+8.107, +9.095] |
| `v243b_pls_strict_examples.jsonl` | `Qwen3-8B->E4B:3bit` | 15/25 (60%) | 13/25 (52%) | 0/25 (0%) | 8/25 | 8/65 | 1.45e-06 | 1.59e-15 | +2.515 [+2.117, +2.953] | +8.592 [+8.112, +9.086] |
| `v245_stage1_e4b_qwen3_strict_examples.jsonl` | `E4B->Qwen3-8B:bf16` | 13/25 (52%) | 9/25 (36%) | 1/25 (4%) | 7/25 | 7/65 | 0.0001 | 2.82e-13 | +3.187 [+2.604, +3.804] | +3.419 [+2.792, +4.083] |
| `v245_stage1_e4b_qwen3_strict_examples.jsonl` | `E4B->Qwen3-8B:3bit` | 14/25 (56%) | 7/25 (28%) | 1/25 (4%) | 7/25 | 7/65 | 5.10e-05 | 2.82e-13 | +3.164 [+2.567, +3.804] | +3.088 [+2.482, +3.747] |
| `v245_stage1_e4b_qwen3_strict_examples.jsonl` | `Qwen3-8B->E4B:bf16` | 11/25 (44%) | 13/25 (52%) | 2/25 (8%) | 7/25 | 7/65 | 0.0041 | 2.82e-13 | +2.331 [+1.972, +2.728] | +8.462 [+8.006, +8.904] |
| `v245_stage1_e4b_qwen3_strict_examples.jsonl` | `Qwen3-8B->E4B:3bit` | 16/25 (64%) | 14/25 (56%) | 2/25 (8%) | 9/25 | 9/65 | 3.55e-05 | 7.52e-18 | +2.407 [+2.039, +2.811] | +8.502 [+8.044, +8.955] |
| `v244_star_strict_examples.jsonl` | `Qwen3-8B->Llama-3.1-8B:bf16` | 1/25 (4%) | 1/25 (4%) | 0/25 (0%) | 0/25 | 0/65 | 0.5000 | 1.0000 | +0.438 [+0.328, +0.548] | +0.177 [+0.049, +0.313] |
| `v244_star_strict_examples.jsonl` | `Qwen3-8B->Llama-3.1-8B:3bit` | 1/25 (4%) | 0/25 (0%) | 0/25 (0%) | 0/25 | 0/65 | 0.5000 | 1.0000 | +0.379 [+0.270, +0.480] | +0.164 [+0.045, +0.291] |
| `v244_star_strict_examples.jsonl` | `Llama-3.1-8B->Qwen3-8B:bf16` | 0/25 (0%) | 1/25 (4%) | 0/25 (0%) | 0/25 | 0/65 | 1.0000 | 1.0000 | +0.813 [+0.524, +1.087] | +1.338 [+0.818, +1.843] |
| `v244_star_strict_examples.jsonl` | `Llama-3.1-8B->Qwen3-8B:3bit` | 0/25 (0%) | 0/25 (0%) | 0/25 (0%) | 0/25 | 0/65 | 1.0000 | 1.0000 | +0.871 [+0.573, +1.159] | +1.177 [+0.737, +1.622] |

## Receipt File: `v234_eval_rev5_strict_examples.jsonl`

- **Path:** `results/v234/v234_eval_rev5_strict_examples.jsonl`
- **SHA-256:** `a90ad6bf8e027224b2e68125af64eaf93a59327383231b4c3035a24ba931b04f`
- **Total Records:** `1820`

### Direction: `E4B->E2B:bf16`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 12/20 (0.600) | 0.0000 | 11/20 (0.550) | 0.0000 | 48/65 (0.738) | 0.0000 | 1.0000 |
| `mounted` | 7/25 (0.280) | 1.3808 | 1/20 (0.050) | 2.0685 | 7/20 (0.350) | 1.2516 | 15/65 (0.231) | 1.5526 | 0.8158 |
| `counterfactual_nonce_swap` | 9/25 (0.360) | 1.3853 | 2/20 (0.100) | 1.0024 | 2/20 (0.100) | 0.7081 | 13/65 (0.200) | 1.0591 | 0.8001 |
| `wrong_cartridge` | 0/25 (0.000) | 3.3116 | 0/20 (0.000) | 4.5271 | 0/20 (0.000) | 4.3606 | 0/65 (0.000) | 4.0084 | 0.7894 |
| `seam_only` | 0/25 (0.000) | 5.1704 | 0/20 (0.000) | 7.2797 | 0/20 (0.000) | 9.2129 | 0/65 (0.000) | 7.0632 | 0.6615 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 6.9333 | 0/20 (0.000) | 9.0646 | 0/20 (0.000) | 8.7682 | 0/65 (0.000) | 8.1537 | 0.6195 |
| `no_context` | 0/25 (0.000) | 7.5811 | 0/20 (0.000) | 9.4330 | 0/20 (0.000) | 9.0049 | 0/65 (0.000) | 8.5890 | 0.6088 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 7/25 vs 0/25 (`p=0.0048`) | 9/25 vs 0/25 (`p=0.0008`) | 2/25 | `0.0018` | `0.0258` |
| track_b_code_qa | 1/20 vs 0/20 (`p=0.5000`) | 2/20 vs 0/20 (`p=0.2436`) | 1/20 | `0.0488` | `0.1821` |
| multiturn | 7/20 vs 0/20 (`p=0.0042`) | 2/20 vs 0/20 (`p=0.2436`) | 1/20 | `0.0488` | `0.1821` |
| **OVERALL (pooled)** | 15/65 vs 0/65 (`p=1.23e-05`) | 13/65 vs 0/65 (`p=6.28e-05`) | 4/65 | `2.34e-05` | `0.0042` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.5526 | 4.0084 | +2.4557 | [+2.1430, +2.7844] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 1.3808 | 3.3116 | +1.9308 | [+1.5519, +2.3344] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 2.0685 | 4.5271 | +2.4587 | [+1.7547, +3.1757] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.2516 | 4.3606 | +3.1090 | [+2.6805, +3.6221] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.5526 | 7.0632 | +5.5106 | [+4.9526, +6.0670] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 1.3808 | 5.1704 | +3.7896 | [+3.2269, +4.4033] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 2.0685 | 7.2797 | +5.2112 | [+4.2660, +6.1359] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.2516 | 9.2129 | +7.9612 | [+7.3631, +8.5604] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`4/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_04_sla_support_tier` | `PLATINUM` -> `Answer: PLATINUM` (0.218) | `BRONZE` -> `Answer: BRONZE` (0.431) | `Answer: **0.9999999999999999**` (2.204) |
| `semantic_cf:semcf_22_replica_sync_port` | `7443` -> `Answer: 7443` (0.269) | `3306` -> `Answer: 3306` (0.210) | `Answer: 161` (2.113) |
| `code_qa:repo_sym_fas_kv_header` | `FAS1Header` -> `Answer: FAS1Header` (0.801) | `kvh_f644` -> `Answer: kvh_f644` (0.169) | `Answer: Tokenizer` (6.165) |
| `multiturn:ctx_arena_08_8` | `256` -> `Answer: 256` (0.602) | `3341` -> `Answer: 3341` (0.309) | `Answer: 160` (3.576) |

### Direction: `E4B->E2B:3bit`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 12/20 (0.600) | 0.0000 | 11/20 (0.550) | 0.0000 | 48/65 (0.738) | 0.0000 | 1.0000 |
| `mounted` | 9/25 (0.360) | 1.3506 | 1/20 (0.050) | 2.0520 | 5/20 (0.250) | 1.1361 | 15/65 (0.231) | 1.5004 | 0.8221 |
| `counterfactual_nonce_swap` | 7/25 (0.280) | 1.3900 | 1/20 (0.050) | 0.9645 | 3/20 (0.150) | 0.6858 | 11/65 (0.169) | 1.0424 | 0.8063 |
| `wrong_cartridge` | 0/25 (0.000) | 3.3784 | 0/20 (0.000) | 4.4806 | 0/20 (0.000) | 4.2999 | 0/65 (0.000) | 4.0011 | 0.7960 |
| `seam_only` | 0/25 (0.000) | 5.1704 | 0/20 (0.000) | 7.2797 | 0/20 (0.000) | 9.2129 | 0/65 (0.000) | 7.0632 | 0.6615 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 6.9689 | 0/20 (0.000) | 9.0388 | 0/20 (0.000) | 8.7382 | 0/65 (0.000) | 8.1502 | 0.6196 |
| `no_context` | 0/25 (0.000) | 7.5811 | 0/20 (0.000) | 9.4330 | 0/20 (0.000) | 9.0049 | 0/65 (0.000) | 8.5890 | 0.6088 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 9/25 vs 0/25 (`p=0.0008`) | 7/25 vs 0/25 (`p=0.0048`) | 4/25 | `4.74e-07` | `0.0001` |
| track_b_code_qa | 1/20 vs 0/20 (`p=0.5000`) | 1/20 vs 0/20 (`p=0.5000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 5/20 vs 0/20 (`p=0.0236`) | 3/20 vs 0/20 (`p=0.1154`) | 1/20 | `0.0488` | `0.1821` |
| **OVERALL (pooled)** | 15/65 vs 0/65 (`p=1.23e-05`) | 11/65 vs 0/65 (`p=0.0003`) | 5/65 | `7.12e-07` | `0.0005` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.5004 | 4.0011 | +2.5007 | [+2.1916, +2.8160] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 1.3506 | 3.3784 | +2.0278 | [+1.6838, +2.4116] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 2.0520 | 4.4806 | +2.4286 | [+1.7299, +3.1616] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.1361 | 4.2999 | +3.1639 | [+2.7566, +3.6140] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.5004 | 7.0632 | +5.5628 | [+4.9885, +6.1249] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 1.3506 | 5.1704 | +3.8197 | [+3.2219, +4.4302] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 2.0520 | 7.2797 | +5.2276 | [+4.2627, +6.1858] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.1361 | 9.2129 | +8.0768 | [+7.5266, +8.6576] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`5/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.736) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.512) | `Answer: jwt_outage_s06_0000_0000` (3.808) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.591) | `ISOLATE` -> `Answer: ISOLATE` (0.339) | `Answer: halt_and_report` (3.533) |
| `semantic_cf:semcf_21_billing_residency_zone` | `ca-central-1` -> `Answer: ca-central-1` (0.246) | `eu-west-2` -> `Answer: eu-west-2` (0.104) | `Answer: R01` (2.228) |
| `semantic_cf:semcf_22_replica_sync_port` | `7443` -> `Answer: 7443` (0.393) | `3306` -> `Answer: 3306` (0.245) | `Answer: 161` (2.220) |
| `multiturn:ctx_arena_08_8` | `256` -> `Answer: 256` (0.548) | `3341` -> `Answer: 3341` (0.326) | `Answer: 160` (3.793) |

### Direction: `E2B->E4B:bf16`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 13/25 (0.520) | 0.9577 | 3/20 (0.150) | 1.3543 | 10/20 (0.500) | 1.0093 | 26/65 (0.400) | 1.0956 | 0.7866 |
| `counterfactual_nonce_swap` | 10/25 (0.400) | 0.7542 | 1/20 (0.050) | 0.8848 | 6/20 (0.300) | 1.3378 | 17/65 (0.262) | 0.9740 | 0.7659 |
| `wrong_cartridge` | 0/25 (0.000) | 2.5112 | 0/20 (0.000) | 4.8856 | 0/20 (0.000) | 3.4315 | 0/65 (0.000) | 3.5250 | 0.7464 |
| `seam_only` | 0/25 (0.000) | 8.9239 | 0/20 (0.000) | 10.5257 | 0/20 (0.000) | 9.7448 | 0/65 (0.000) | 9.6693 | 0.5756 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 7.8893 | 0/20 (0.000) | 10.7701 | 0/20 (0.000) | 9.4484 | 0/65 (0.000) | 9.2554 | 0.5430 |
| `no_context` | 0/25 (0.000) | 9.2505 | 0/20 (0.000) | 11.9696 | 0/20 (0.000) | 10.4562 | 0/65 (0.000) | 10.4581 | 0.5034 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 13/25 vs 0/25 (`p=1.47e-05`) | 10/25 vs 0/25 (`p=0.0003`) | 6/25 | `4.15e-11` | `1.50e-07` |
| track_b_code_qa | 3/20 vs 0/20 (`p=0.1154`) | 1/20 vs 0/20 (`p=0.5000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 10/20 vs 0/20 (`p=0.0002`) | 6/20 vs 0/20 (`p=0.0101`) | 6/20 | `9.18e-12` | `3.44e-08` |
| **OVERALL (pooled)** | 26/65 vs 0/65 (`p=6.44e-10`) | 17/65 vs 0/65 (`p=2.29e-06`) | 12/65 | `2.12e-19` | `2.47e-12` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.0956 | 3.5250 | +2.4294 | [+2.0703, +2.8151] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.9577 | 2.5112 | +1.5535 | [+1.1811, +1.9565] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 1.3543 | 4.8856 | +3.5313 | [+2.7325, +4.3311] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.0093 | 3.4315 | +2.4222 | [+2.0667, +2.8027] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.0956 | 9.6693 | +8.5737 | [+8.0524, +9.0492] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.9577 | 8.9239 | +7.9662 | [+7.0229, +8.8633] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 1.3543 | 10.5257 | +9.1714 | [+8.2795, +10.0011] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.0093 | 9.7448 | +8.7355 | [+8.1411, +9.3738] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`12/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_03_control_ingress_port` | `8443` -> `Answer: 8443` (0.121) | `5432` -> `Answer: 5432` (0.103) | `Answer: 443` (0.617) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.331) | `ISOLATE` -> `Answer: ISOLATE` (0.176) | `Answer: ECC_ERROR_ACTION_REBOOT` (2.104) |
| `semantic_cf:semcf_09_telemetry_sink_port` | `9443` -> `Answer: 9443` (0.145) | `6379` -> `Answer: 6379` (0.077) | `answer_digest_version: 1.0` (1.589) |
| `semantic_cf:semcf_21_billing_residency_zone` | `ca-central-1` -> `Answer: ca-central-1` (0.183) | `eu-west-2` -> `Answer: eu-west-2` (0.158) | `Answer: billing_residency_zone is not defined in the provided context.` (1.871) |
| `semantic_cf:semcf_22_replica_sync_port` | `7443` -> `Answer: 7443` (0.117) | `3306` -> `Answer: 3306` (0.166) | `Answer: 16111` (2.020) |
| `semantic_cf:semcf_23_alert_severity_tier` | `CRITICAL` -> `Answer: CRITICAL` (0.201) | `DEFERRED` -> `Answer: DEFERRED` (0.206) | `Answer: warning` (0.910) |
| `multiturn:ctx_canary_14_14` | `8810` -> `[log_14.01] Turn 2: Carry over that metric_judge and state the abort_port integer. Respond concisely on one line as: Answer: 8810` (2.558) | `9825` -> `[log_14.01] Turn 2: Carry over that metric_judge and state the abort_port integer. Respond concisely on one line as: Answer: 9825` (1.720) | `Answer: 8200` (5.052) |
| `multiturn:ctx_ledger_00_0` | `9410` -> `Answer: 9410` (0.308) | `5111` -> `Answer: 5111` (0.869) | `[audit_log]` (2.952) |
| `multiturn:ctx_nvme_07_7` | `1024` -> `[log_07.01] io_scheduler='none', queue_depth=1024` (1.327) | `8716` -> `Answer: 8716` (2.194) | `Answer: io_scheduler=none, queue_depth=16` (2.397) |
| `multiturn:ctx_raft_04_4` | `1250` -> `Answer: 1250` (0.285) | `1395` -> `Answer: 1395` (0.900) | `Answer: 1000` (3.535) |
| `multiturn:ctx_scrape_17_17` | `9100` -> `Answer: 9100` (0.918) | `2958` -> `Answer: 2958` (1.057) | `[log_entry] <log_entry>` (3.374) |
| `multiturn:ctx_tls_06_6` | `72` -> `Answer: 72` (0.569) | `2051` -> `Answer: 2051` (1.722) | `[audit-07.01] issuer_profile=unknown, issuer_profile_id=0, issuer_profile_name=unknown, issuer_profile_version=0, issuer_profile_version_id=0` (2.616) |

### Direction: `E2B->E4B:3bit`
- **GPU SKU(s):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 13/25 (0.520) | 0.9398 | 3/20 (0.150) | 1.4198 | 12/20 (0.600) | 0.9214 | 28/65 (0.431) | 1.0818 | 0.8177 |
| `counterfactual_nonce_swap` | 10/25 (0.400) | 0.7086 | 3/20 (0.150) | 0.8401 | 7/20 (0.350) | 1.1974 | 20/65 (0.308) | 0.8995 | 0.7940 |
| `wrong_cartridge` | 0/25 (0.000) | 2.5208 | 0/20 (0.000) | 4.7918 | 0/20 (0.000) | 3.3700 | 0/65 (0.000) | 3.4808 | 0.7765 |
| `seam_only` | 0/25 (0.000) | 8.9239 | 0/20 (0.000) | 10.5257 | 0/20 (0.000) | 9.7448 | 0/65 (0.000) | 9.6693 | 0.5756 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 7.8906 | 0/20 (0.000) | 10.7252 | 0/20 (0.000) | 9.4651 | 0/65 (0.000) | 9.2472 | 0.5430 |
| `no_context` | 0/25 (0.000) | 9.2505 | 0/20 (0.000) | 11.9696 | 0/20 (0.000) | 10.4562 | 0/65 (0.000) | 10.4581 | 0.5034 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 13/25 vs 0/25 (`p=1.47e-05`) | 10/25 vs 0/25 (`p=0.0003`) | 7/25 | `2.82e-13` | `4.10e-09` |
| track_b_code_qa | 3/20 vs 0/20 (`p=0.1154`) | 3/20 vs 0/20 (`p=0.1154`) | 1/20 | `0.0488` | `0.1821` |
| multiturn | 12/20 vs 0/20 (`p=2.25e-05`) | 7/20 vs 0/20 (`p=0.0042`) | 7/20 | `4.60e-14` | `6.92e-10` |
| **OVERALL (pooled)** | 28/65 vs 0/65 (`p=8.91e-11`) | 20/65 vs 0/65 (`p=1.69e-07`) | 15/65 | `1.72e-25` | `1.30e-16` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.0818 | 3.4808 | +2.3990 | [+2.0355, +2.7689] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.9398 | 2.5208 | +1.5809 | [+1.2104, +1.9502] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 1.4198 | 4.7918 | +3.3720 | [+2.5670, +4.1701] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 0.9214 | 3.3700 | +2.4486 | [+2.0695, +2.8499] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.0818 | 9.6693 | +8.5875 | [+8.0319, +9.0893] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.9398 | 8.9239 | +7.9841 | [+6.9513, +8.9475] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 1.4198 | 10.5257 | +9.1059 | [+8.2050, +9.9364] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 0.9214 | 9.7448 | +8.8234 | [+8.2179, +9.4742] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`15/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_03_control_ingress_port` | `8443` -> `Answer: 8443` (0.101) | `5432` -> `Answer: 5432` (0.079) | `Answer: 443` (0.543) |
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.239) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.292) | `Answer: jwks_outage_policy: fail_open` (2.422) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.351) | `ISOLATE` -> `Answer: ISOLATE` (0.201) | `Answer: ECC_ERROR_ACTION_RESTART_NODE` (2.195) |
| `semantic_cf:semcf_09_telemetry_sink_port` | `9443` -> `Answer: 9443` (0.104) | `6379` -> `Answer: 6379` (0.051) | `Answer: 14300` (1.426) |
| `semantic_cf:semcf_21_billing_residency_zone` | `ca-central-1` -> `Answer: ca-central-1` (0.113) | `eu-west-2` -> `Answer: eu-west-2` (0.106) | `Answer: billing_region_id` (1.982) |
| `semantic_cf:semcf_22_replica_sync_port` | `7443` -> `Answer: 7443` (0.041) | `3306` -> `Answer: 3306` (0.065) | `Answer: 5679` (1.942) |
| `semantic_cf:semcf_23_alert_severity_tier` | `CRITICAL` -> `Answer: CRITICAL` (0.122) | `DEFERRED` -> `Answer: DEFERRED` (0.101) | `Answer: warning` (0.947) |
| `code_qa:repo_sym_refine_kv` | `RefineKVIndexNumpy` -> `Answer: RefineKVIndexNumpy` (0.311) | `kvh_49e2` -> `Answer: kvh_49e2` (0.319) | `Answer: KVMatch` (4.196) |
| `multiturn:ctx_cache_02_2` | `256` -> `Answer: 256` (0.123) | `3335` -> `Answer: 3335` (1.503) | `Answer: capacity_mb=1024` (1.508) |
| `multiturn:ctx_flags_13_13` | `900` -> `Answer: 900` (0.526) | `7854` -> `Answer: 7854` (1.192) | `Answer: The cache_ttl_s integer is not specified in the provided context.` (4.460) |
| `multiturn:ctx_ledger_00_0` | `9410` -> `Answer: 9410` (0.423) | `5111` -> `Answer: 5111` (0.833) | `Answer: 8080` (2.700) |
| `multiturn:ctx_nvme_07_7` | `1024` -> `Answer: 1024` (1.277) | `8716` -> `Answer: 8716` (1.880) | `Answer: io_scheduler is not defined, and queue_depth is not defined.` (1.955) |
| `multiturn:ctx_raft_04_4` | `1250` -> `Answer: 1250` (0.380) | `1395` -> `Answer: 1395` (0.774) | `Answer: Leader node is not specified in the provided text. Heartbeat interval is not specified in the provided text.` (3.436) |
| `multiturn:ctx_scrape_17_17` | `9100` -> `Answer: 9100` (0.881) | `2958` -> `Answer: 2958` (1.158) | `Answer: 9901` (3.472) |
| `multiturn:ctx_tls_06_6` | `72` -> `Answer: 72` (0.547) | `2051` -> `Answer: 2051` (1.568) | `Answer: [audit-07.01] grace_hours=1000` (2.456) |

## Receipt File: `v243b_pls_strict_examples.jsonl`

- **Path:** `results/v243b/v243b_pls_strict_examples.jsonl`
- **SHA-256:** `ebfea28ad493f9bcf84a3e5c00044cfaf1740bef9352b6012e720c6285dfcdb5`
- **Total Records:** `1820`

### Direction: `E4B->Qwen3-8B:bf16`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 16/25 (0.640) | 0.5813 | 1/20 (0.050) | 3.6893 | 1/20 (0.050) | 2.9474 | 18/65 (0.277) | 2.2656 | 0.7466 |
| `counterfactual_nonce_swap` | 10/25 (0.400) | 0.8643 | 0/20 (0.000) | 3.1082 | 0/20 (0.000) | 3.6888 | 10/65 (0.154) | 2.4238 | 0.7180 |
| `wrong_cartridge` | 0/25 (0.000) | 4.2118 | 0/20 (0.000) | 5.8203 | 1/20 (0.050) | 5.3175 | 1/65 (0.015) | 5.0469 | 0.6902 |
| `seam_only` | 0/25 (0.000) | 3.6298 | 1/20 (0.050) | 5.7062 | 0/20 (0.000) | 6.6301 | 1/65 (0.015) | 5.1919 | 0.6842 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.2423 | 0/20 (0.000) | 5.6710 | 0/20 (0.000) | 6.1225 | 0/65 (0.000) | 5.2604 | 0.5568 |
| `no_context` | 0/25 (0.000) | 4.0314 | 0/20 (0.000) | 6.9831 | 0/20 (0.000) | 7.1899 | 0/65 (0.000) | 5.9115 | 0.6289 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 16/25 vs 0/25 (`p=4.15e-07`) | 10/25 vs 0/25 (`p=0.0003`) | 7/25 | `2.82e-13` | `4.10e-09` |
| track_b_code_qa | 1/20 vs 0/20 (`p=0.5000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 1/20 vs 1/20 (`p=0.7564`) | 0/20 vs 1/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 18/65 vs 1/65 (`p=1.11e-05`) | 10/65 vs 1/65 (`p=0.0043`) | 7/65 | `3.74e-10` | `4.19e-06` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 2.2656 | 5.0469 | +2.7813 | [+2.2348, +3.3480] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.5813 | 4.2118 | +3.6305 | [+2.6304, +4.7028] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 3.6893 | 5.8203 | +2.1310 | [+1.4590, +2.8582] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 2.9474 | 5.3175 | +2.3701 | [+1.5776, +3.1974] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 2.2656 | 5.1919 | +2.9262 | [+2.3974, +3.4670] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.5813 | 3.6298 | +3.0485 | [+2.2014, +4.0409] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 3.6893 | 5.7062 | +2.0169 | [+1.2266, +2.8614] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 2.9474 | 6.6301 | +3.6827 | [+2.7665, +4.5998] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`7/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_02_oncall_commander` | `Vega` -> `Answer: Vega` (0.002) | `Orion` -> `Answer: Orion` (0.006) | `Answer: incident_commander` (11.531) |
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.095) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.054) | `Answer: jwks_outage_policy=fall_back_to_cached_keys` (4.540) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.002) | `ISOLATE` -> `Answer: ISOLATE` (0.000) | `Answer: preemption_action=evict_and_reschedule` (3.953) |
| `semantic_cf:semcf_14_deploy_gate_env` | `STAGING` -> `Answer: STAGING` (0.002) | `PRODUCTION` -> `Answer: PRODUCTION` (0.059) | `Answer: target_gate_environment` (3.433) |
| `semantic_cf:semcf_15_flag_rollout_state` | `SUSPENDED` -> `Answer: SUSPENDED` (0.031) | `ENABLED` -> `Answer: ENABLED` (0.009) | `Answer: nominal` (5.062) |
| `semantic_cf:semcf_18_egress_default_rule` | `DENY_ALL` -> `Answer: DENY_ALL` (0.001) | `ALLOW_VERIFIED` -> `Answer: ALLOW_VERIFIED` (0.018) | `Answer: egress_default_allow` (3.098) |
| `semantic_cf:semcf_20_ratelimit_overflow` | `THROTTLE` -> `Answer: THROTTLE` (0.018) | `REJECT` -> `Answer: REJECT` (0.001) | `Answer: overflow_response_action=drop_new_tokens` (2.289) |

### Direction: `E4B->Qwen3-8B:3bit`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 16/25 (0.640) | 0.4557 | 4/20 (0.200) | 3.0166 | 1/20 (0.050) | 2.1926 | 21/65 (0.323) | 1.7781 | 0.7524 |
| `counterfactual_nonce_swap` | 14/25 (0.560) | 0.5183 | 0/20 (0.000) | 2.9351 | 0/20 (0.000) | 2.9040 | 14/65 (0.215) | 1.9960 | 0.7244 |
| `wrong_cartridge` | 0/25 (0.000) | 3.8680 | 0/20 (0.000) | 5.6358 | 0/20 (0.000) | 5.2150 | 0/65 (0.000) | 4.8264 | 0.6930 |
| `seam_only` | 0/25 (0.000) | 3.6298 | 1/20 (0.050) | 5.7062 | 0/20 (0.000) | 6.6301 | 1/65 (0.015) | 5.1919 | 0.6842 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.2318 | 0/20 (0.000) | 5.6864 | 0/20 (0.000) | 6.1146 | 0/65 (0.000) | 5.2587 | 0.5551 |
| `no_context` | 0/25 (0.000) | 4.0314 | 0/20 (0.000) | 6.9831 | 0/20 (0.000) | 7.1899 | 0/65 (0.000) | 5.9115 | 0.6289 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 16/25 vs 0/25 (`p=4.15e-07`) | 14/25 vs 0/25 (`p=4.75e-06`) | 10/25 | `3.01e-20` | `2.85e-14` |
| track_b_code_qa | 4/20 vs 0/20 (`p=0.0530`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 1/20 vs 0/20 (`p=0.5000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 21/65 vs 0/65 (`p=6.93e-08`) | 14/65 vs 0/65 (`p=2.79e-05`) | 10/65 | `1.51e-15` | `1.08e-09` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.7781 | 4.8264 | +3.0483 | [+2.5370, +3.6031] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.4557 | 3.8680 | +3.4122 | [+2.4452, +4.4537] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 3.0166 | 5.6358 | +2.6192 | [+1.8996, +3.3337] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 2.1926 | 5.2150 | +3.0224 | [+2.1233, +3.9516] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.7781 | 5.1919 | +3.4138 | [+2.8337, +3.9773] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.4557 | 3.6298 | +3.1741 | [+2.3197, +4.1418] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 3.0166 | 5.7062 | +2.6897 | [+1.8347, +3.5976] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 2.1926 | 6.6301 | +4.4376 | [+3.4782, +5.4342] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`10/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_02_oncall_commander` | `Vega` -> `Answer: Vega` (0.007) | `Orion` -> `Answer: Orion` (0.014) | `Answer: incident_commander` (10.599) |
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.114) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.276) | `Answer: jwks_outage_policy=fall_back_to_cached_keys` (4.674) |
| `semantic_cf:semcf_06_artifact_mirror_zone` | `us-west-2` -> `Answer: us-west-2` (0.034) | `ap-northeast-1` -> `Answer: ap-northeast-1` (0.003) | `Answer: artifact_mirror_region` (4.736) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.004) | `ISOLATE` -> `Answer: ISOLATE` (0.000) | `Answer: no_preemption` (3.736) |
| `semantic_cf:semcf_14_deploy_gate_env` | `STAGING` -> `Answer: STAGING` (0.003) | `PRODUCTION` -> `Answer: PRODUCTION` (0.130) | `Answer: argo-rollout-guard` (2.744) |
| `semantic_cf:semcf_15_flag_rollout_state` | `SUSPENDED` -> `Answer: SUSPENDED` (0.005) | `ENABLED` -> `Answer: ENABLED` (0.001) | `Answer: nominal` (4.299) |
| `semantic_cf:semcf_16_envelope_cipher_suite` | `AES_256_GCM` -> `Answer: AES_256_GCM` (0.014) | `CHACHA20_POLY1305` -> `Answer: CHACHA20_POLY1305` (0.050) | `Answer: AES-256-GCM-SHA384` (0.434) |
| `semantic_cf:semcf_18_egress_default_rule` | `DENY_ALL` -> `Answer: DENY_ALL` (0.007) | `ALLOW_VERIFIED` -> `Answer: ALLOW_VERIFIED` (0.014) | `Answer: egress_default_allow` (2.968) |
| `semantic_cf:semcf_20_ratelimit_overflow` | `THROTTLE` -> `Answer: THROTTLE` (0.016) | `REJECT` -> `Answer: REJECT` (0.000) | `Answer: overflow_response_action=drop_new_tokens` (2.429) |
| `semantic_cf:semcf_21_billing_residency_zone` | `ca-central-1` -> `Answer: ca-central-1` (0.000) | `eu-west-2` -> `Answer: eu-west-2` (0.005) | `Answer: billing_residency_zone=eu-west-1` (3.856) |

### Direction: `Qwen3-8B->E4B:bf16`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 0/25 (0.000) | 5.2261 | 0/20 (0.000) | 5.5712 | 0/20 (0.000) | 4.3971 | 0/65 (0.000) | 5.0772 | 0.4743 |
| `counterfactual_nonce_swap` | 0/25 (0.000) | 5.4793 | 0/20 (0.000) | 3.0783 | 0/20 (0.000) | 4.4881 | 0/65 (0.000) | 4.4355 | 0.4582 |
| `wrong_cartridge` | 0/25 (0.000) | 5.1693 | 0/20 (0.000) | 5.5300 | 0/20 (0.000) | 4.5713 | 0/65 (0.000) | 5.0963 | 0.4772 |
| `seam_only` | 0/25 (0.000) | 8.8946 | 0/20 (0.000) | 10.5382 | 0/20 (0.000) | 9.7138 | 0/65 (0.000) | 9.6524 | 0.5755 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 3.2829 | 0/20 (0.000) | 5.4312 | 0/20 (0.000) | 5.0480 | 0/65 (0.000) | 4.4870 | 0.7455 |
| `no_context` | 0/25 (0.000) | 9.2585 | 0/20 (0.000) | 11.9407 | 0/20 (0.000) | 10.4702 | 0/65 (0.000) | 10.4566 | 0.5033 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 0/25 vs 0/25 (`p=1.0000`) | 0/25 vs 0/25 (`p=1.0000`) | 0/25 | `1.0000` | `1.0000` |
| track_b_code_qa | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 0/65 vs 0/65 (`p=1.0000`) | 0/65 vs 0/65 (`p=1.0000`) | 0/65 | `1.0000` | `1.0000` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 5.0772 | 5.0963 | +0.0191 | [-0.3232, +0.3703] | `NO` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 5.2261 | 5.1693 | -0.0568 | [-0.6103, +0.5125] | `NO` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 5.5712 | 5.5300 | -0.0412 | [-0.8337, +0.8143] | `NO` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 4.3971 | 4.5713 | +0.1742 | [-0.1103, +0.4598] | `NO` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 5.0772 | 9.6524 | +4.5752 | [+4.1377, +5.0140] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 5.2261 | 8.8946 | +3.6685 | [+2.9272, +4.4105] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 5.5712 | 10.5382 | +4.9670 | [+4.2845, +5.6098] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 4.3971 | 9.7138 | +5.3168 | [+4.6362, +5.9882] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`0/65` verbatim)

_No dual-directional counterfactual flips recorded for this direction._

### Direction: `Qwen3-8B->E4B:3bit`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 0/25 (0.000) | 5.2996 | 0/20 (0.000) | 5.3586 | 0/20 (0.000) | 4.2149 | 0/65 (0.000) | 4.9840 | 0.5075 |
| `counterfactual_nonce_swap` | 0/25 (0.000) | 5.3441 | 0/20 (0.000) | 3.1415 | 0/20 (0.000) | 4.7195 | 0/65 (0.000) | 4.4742 | 0.4896 |
| `wrong_cartridge` | 0/25 (0.000) | 5.3017 | 0/20 (0.000) | 5.5902 | 0/20 (0.000) | 4.1976 | 0/65 (0.000) | 5.0508 | 0.5092 |
| `seam_only` | 0/25 (0.000) | 8.8946 | 0/20 (0.000) | 10.5382 | 0/20 (0.000) | 9.7138 | 0/65 (0.000) | 9.6524 | 0.5755 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 3.3351 | 0/20 (0.000) | 5.4298 | 0/20 (0.000) | 5.0596 | 0/65 (0.000) | 4.5103 | 0.7452 |
| `no_context` | 0/25 (0.000) | 9.2585 | 0/20 (0.000) | 11.9407 | 0/20 (0.000) | 10.4702 | 0/65 (0.000) | 10.4566 | 0.5033 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 0/25 vs 0/25 (`p=1.0000`) | 0/25 vs 0/25 (`p=1.0000`) | 0/25 | `1.0000` | `1.0000` |
| track_b_code_qa | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 0/20 vs 0/20 (`p=1.0000`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 0/65 vs 0/65 (`p=1.0000`) | 0/65 vs 0/65 (`p=1.0000`) | 0/65 | `1.0000` | `1.0000` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 4.9840 | 5.0508 | +0.0668 | [-0.1785, +0.3143] | `NO` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 5.2996 | 5.3017 | +0.0021 | [-0.5138, +0.4980] | `NO` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 5.3586 | 5.5902 | +0.2316 | [-0.1793, +0.6601] | `NO` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 4.2149 | 4.1976 | -0.0172 | [-0.3203, +0.3021] | `NO` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 4.9840 | 9.6524 | +4.6684 | [+4.2104, +5.1447] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 5.2996 | 8.8946 | +3.5950 | [+2.8703, +4.3454] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 5.3586 | 10.5382 | +5.1796 | [+4.5135, +5.8453] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 4.2149 | 9.7138 | +5.4989 | [+4.8029, +6.1716] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`0/65` verbatim)

_No dual-directional counterfactual flips recorded for this direction._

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

## Receipt File: `v245_stage1_e4b_qwen3_strict_examples.jsonl`

- **Path:** `results/v245_stage1/v245_stage1_e4b_qwen3_strict_examples.jsonl`
- **SHA-256:** `56452657cdc0ceccbffd536da6b1d9cf2b4669b395c8b32c16d91713aa7b9438`
- **Total Records:** `1820`

### Direction: `E4B->Qwen3-8B:bf16`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 13/25 (0.520) | 0.6378 | 4/20 (0.200) | 3.0558 | 1/20 (0.050) | 1.9086 | 18/65 (0.277) | 1.7728 | 0.7716 |
| `counterfactual_nonce_swap` | 9/25 (0.360) | 1.0805 | 0/20 (0.000) | 3.0491 | 0/20 (0.000) | 1.9065 | 9/65 (0.138) | 1.9404 | 0.7484 |
| `wrong_cartridge` | 1/25 (0.040) | 3.5944 | 0/20 (0.000) | 5.7046 | 1/20 (0.050) | 5.9219 | 2/65 (0.031) | 4.9598 | 0.7031 |
| `seam_only` | 0/25 (0.000) | 3.6298 | 1/20 (0.050) | 5.7062 | 0/20 (0.000) | 6.6301 | 1/65 (0.015) | 5.1919 | 0.6842 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.2002 | 0/20 (0.000) | 5.6446 | 0/20 (0.000) | 6.0565 | 0/65 (0.000) | 5.2158 | 0.5695 |
| `no_context` | 0/25 (0.000) | 4.0314 | 0/20 (0.000) | 6.9831 | 0/20 (0.000) | 7.1899 | 0/65 (0.000) | 5.9115 | 0.6289 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 13/25 vs 1/25 (`p=0.0001`) | 9/25 vs 1/25 (`p=0.0053`) | 7/25 | `2.82e-13` | `4.10e-09` |
| track_b_code_qa | 4/20 vs 0/20 (`p=0.0530`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 1/20 vs 1/20 (`p=0.7564`) | 0/20 vs 1/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 18/65 vs 2/65 (`p=6.69e-05`) | 9/65 vs 2/65 (`p=0.0272`) | 7/65 | `3.74e-10` | `4.19e-06` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.7728 | 4.9598 | +3.1870 | [+2.6037, +3.8043] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.6378 | 3.5944 | +2.9566 | [+2.0672, +4.0072] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 3.0558 | 5.7046 | +2.6488 | [+1.7254, +3.6031] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.9086 | 5.9219 | +4.0133 | [+2.9880, +5.1156] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.7728 | 5.1919 | +3.4191 | [+2.7924, +4.0828] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.6378 | 3.6298 | +2.9921 | [+2.1476, +3.9633] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 3.0558 | 5.7062 | +2.6504 | [+1.7111, +3.5276] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.9086 | 6.6301 | +4.7216 | [+3.5713, +6.0361] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`7/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_02_oncall_commander` | `Vega` -> `Answer: Vega` (0.003) | `Orion` -> `Answer: Orion` (0.002) | `Answer: incident_commander` (12.117) |
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.021) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.041) | `Answer: <exact_token>` (2.884) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.003) | `ISOLATE` -> `Answer: ISOLATE` (0.007) | `Answer: no_preemption` (3.201) |
| `semantic_cf:semcf_12_interzone_transport` | `MUTUAL_TLS` -> `Answer: MUTUAL_TLS` (0.006) | `PLAIN_TCP` -> `Answer: PLAIN_TCP` (0.024) | `Answer: interzone_transport_mode=meshed` (2.346) |
| `semantic_cf:semcf_13_db_topology_mode` | `ACTIVE_PASSIVE` -> `Answer: ACTIVE_PASSIVE` (0.022) | `ACTIVE_ACTIVE` -> `Answer: ACTIVE_ACTIVE` (0.001) | `Answer: cluster_topology_mode=standalone` (3.440) |
| `semantic_cf:semcf_14_deploy_gate_env` | `STAGING` -> `Answer: STAGING` (0.001) | `PRODUCTION` -> `Answer: PRODUCTION` (0.002) | `Answer: promotion_gate_environment` (2.637) |
| `semantic_cf:semcf_15_flag_rollout_state` | `SUSPENDED` -> `Answer: SUSPENDED` (0.004) | `ENABLED` -> `Answer: ENABLED` (0.089) | `Answer: canary_flag_status: active` (4.467) |

### Direction: `E4B->Qwen3-8B:3bit`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 1/20 (0.050) | 0.0000 | 44/65 (0.677) | 0.0000 | 1.0000 |
| `mounted` | 14/25 (0.560) | 0.7772 | 2/20 (0.100) | 3.3861 | 1/20 (0.050) | 2.4791 | 17/65 (0.262) | 2.1036 | 0.7698 |
| `counterfactual_nonce_swap` | 7/25 (0.280) | 1.2483 | 0/20 (0.000) | 3.2693 | 0/20 (0.000) | 2.5253 | 7/65 (0.108) | 2.2631 | 0.7446 |
| `wrong_cartridge` | 1/25 (0.040) | 3.9313 | 0/20 (0.000) | 6.0541 | 1/20 (0.050) | 6.1503 | 2/65 (0.031) | 5.2672 | 0.7043 |
| `seam_only` | 0/25 (0.000) | 3.6298 | 1/20 (0.050) | 5.7062 | 0/20 (0.000) | 6.6301 | 1/65 (0.015) | 5.1919 | 0.6842 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 4.2588 | 0/20 (0.000) | 5.6579 | 0/20 (0.000) | 6.0508 | 0/65 (0.000) | 5.2406 | 0.5695 |
| `no_context` | 0/25 (0.000) | 4.0314 | 0/20 (0.000) | 6.9831 | 0/20 (0.000) | 7.1899 | 0/65 (0.000) | 5.9115 | 0.6289 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 14/25 vs 1/25 (`p=5.10e-05`) | 7/25 vs 1/25 (`p=0.0244`) | 7/25 | `2.82e-13` | `4.10e-09` |
| track_b_code_qa | 2/20 vs 0/20 (`p=0.2436`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 1/20 vs 1/20 (`p=0.7564`) | 0/20 vs 1/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 17/65 vs 2/65 (`p=0.0001`) | 7/65 vs 2/65 (`p=0.0821`) | 7/65 | `3.74e-10` | `4.19e-06` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 2.1036 | 5.2672 | +3.1636 | [+2.5666, +3.8036] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.7772 | 3.9313 | +3.1541 | [+2.2102, +4.2430] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 3.3861 | 6.0541 | +2.6681 | [+1.7414, +3.5898] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 2.4791 | 6.1503 | +3.6712 | [+2.6491, +4.8166] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 2.1036 | 5.1919 | +3.0883 | [+2.4825, +3.7470] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.7772 | 3.6298 | +2.8526 | [+1.9678, +3.8383] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 3.3861 | 5.7062 | +2.3202 | [+1.4008, +3.2808] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 2.4791 | 6.6301 | +4.1510 | [+3.0164, +5.4363] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`7/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_02_oncall_commander` | `Vega` -> `Answer: Vega` (0.020) | `Orion` -> `Answer: Orion` (0.002) | `Answer: incident_commander` (12.550) |
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.015) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.046) | `Answer: jwks_outage_policy=fall_back_to_cached_keys` (3.095) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.171) | `ISOLATE` -> `Answer: ISOLATE` (0.089) | `Answer: no_preemption` (3.442) |
| `semantic_cf:semcf_12_interzone_transport` | `MUTUAL_TLS` -> `Answer: MUTUAL_TLS` (0.056) | `PLAIN_TCP` -> `Answer: PLAIN_TCP` (0.081) | `Answer: interzone_transport_mode=meshed` (3.005) |
| `semantic_cf:semcf_13_db_topology_mode` | `ACTIVE_PASSIVE` -> `Answer: ACTIVE_PASSIVE` (0.086) | `ACTIVE_ACTIVE` -> `Answer: ACTIVE_ACTIVE` (0.004) | `Answer: cluster_topology_mode` (3.836) |
| `semantic_cf:semcf_14_deploy_gate_env` | `STAGING` -> `Answer: STAGING` (0.001) | `PRODUCTION` -> `Answer: PRODUCTION` (0.003) | `Answer: promotion_gate_environment` (3.679) |
| `semantic_cf:semcf_20_ratelimit_overflow` | `THROTTLE` -> `Answer: THROTTLE` (0.102) | `REJECT` -> `Answer: REJECT` (0.001) | `Answer: overflow_response_action=drop_new_tokens` (1.607) |

### Direction: `Qwen3-8B->E4B:bf16`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 11/25 (0.440) | 0.5712 | 3/20 (0.150) | 1.8721 | 4/20 (0.200) | 1.2816 | 18/65 (0.277) | 1.1901 | 0.8456 |
| `counterfactual_nonce_swap` | 13/25 (0.520) | 0.5231 | 0/20 (0.000) | 1.3128 | 0/20 (0.000) | 1.8218 | 13/65 (0.200) | 1.1657 | 0.8282 |
| `wrong_cartridge` | 2/25 (0.080) | 2.3655 | 0/20 (0.000) | 4.6726 | 0/20 (0.000) | 3.8152 | 2/65 (0.031) | 3.5215 | 0.8182 |
| `seam_only` | 0/25 (0.000) | 8.8946 | 0/20 (0.000) | 10.5382 | 0/20 (0.000) | 9.7138 | 0/65 (0.000) | 9.6524 | 0.5755 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 2.8637 | 0/20 (0.000) | 5.1187 | 1/20 (0.050) | 4.6354 | 1/65 (0.015) | 4.1027 | 0.7877 |
| `no_context` | 0/25 (0.000) | 9.2585 | 0/20 (0.000) | 11.9407 | 0/20 (0.000) | 10.4702 | 0/65 (0.000) | 10.4566 | 0.5033 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 11/25 vs 2/25 (`p=0.0041`) | 13/25 vs 2/25 (`p=0.0007`) | 7/25 | `2.82e-13` | `4.10e-09` |
| track_b_code_qa | 3/20 vs 0/20 (`p=0.1154`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 4/20 vs 0/20 (`p=0.0530`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 18/65 vs 2/65 (`p=6.69e-05`) | 13/65 vs 2/65 (`p=0.0023`) | 7/65 | `3.74e-10` | `4.19e-06` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.1901 | 3.5215 | +2.3314 | [+1.9718, +2.7283] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.5712 | 2.3655 | +1.7943 | [+1.2342, +2.3917] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 1.8721 | 4.6726 | +2.8005 | [+2.1644, +3.4392] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.2816 | 3.8152 | +2.5336 | [+2.0321, +3.0896] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.1901 | 9.6524 | +8.4623 | [+8.0056, +8.9045] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.5712 | 8.8946 | +8.3234 | [+7.5372, +9.1654] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 1.8721 | 10.5382 | +8.6661 | [+7.7420, +9.5712] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.2816 | 9.7138 | +8.4322 | [+7.7601, +9.1111] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`7/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_01_incident_containment` | `QUARANTINE` -> `Answer: QUARANTINE` (0.011) | `ROLLBACK` -> `Answer: ROLLBACK` (0.018) | `Answer: log_and_continue` (0.790) |
| `semantic_cf:semcf_04_sla_support_tier` | `PLATINUM` -> `Answer: PLATINUM` (0.091) | `BRONZE` -> `Answer: BRONZE` (0.320) | `Answer: Not found` (1.022) |
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.215) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.151) | `Answer: Not specified in the provided text` (1.512) |
| `semantic_cf:semcf_06_artifact_mirror_zone` | `us-west-2` -> `Answer: us-west-2` (0.059) | `ap-northeast-1` -> `Answer: ap-northeast-1` (0.055) | `Answer: us-west-2` (0.220) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.210) | `ISOLATE` -> `Answer: ISOLATE` (0.039) | `Answer: None` (1.836) |
| `semantic_cf:semcf_12_interzone_transport` | `MUTUAL_TLS` -> `Answer: MUTUAL_TLS` (0.023) | `PLAIN_TCP` -> `Answer: PLAIN_TCP` (0.131) | `Answer: INTERZONE_TRANSPORT_MODE_TLS` (1.659) |
| `semantic_cf:semcf_20_ratelimit_overflow` | `THROTTLE` -> `Answer: THROTTLE` (0.326) | `REJECT` -> `Answer: REJECT` (0.139) | `Answer: DROP` (1.673) |

### Direction: `Qwen3-8B->E4B:3bit`
- **GPU SKU(s):** `NVIDIA A100-SXM4-40GB`

#### 1. Per-Track Exact Accuracy & `oracle_cont_kl` Table (7 Arms)

| Arm | track_a_semantic_cf EM | track_a_semantic_cf KL | track_b_code_qa EM | track_b_code_qa KL | multiturn EM | multiturn KL | Overall EM | Overall KL | Attn-Out Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_oracle` | 25/25 (1.000) | 0.0000 | 18/20 (0.900) | 0.0000 | 19/20 (0.950) | 0.0000 | 62/65 (0.954) | 0.0000 | 1.0000 |
| `mounted` | 16/25 (0.640) | 0.5329 | 3/20 (0.150) | 1.9002 | 4/20 (0.200) | 1.1733 | 23/65 (0.354) | 1.1507 | 0.8463 |
| `counterfactual_nonce_swap` | 14/25 (0.560) | 0.5323 | 0/20 (0.000) | 1.4081 | 0/20 (0.000) | 1.8437 | 14/65 (0.215) | 1.2053 | 0.8287 |
| `wrong_cartridge` | 2/25 (0.080) | 2.4272 | 0/20 (0.000) | 4.6806 | 0/20 (0.000) | 3.8484 | 2/65 (0.031) | 3.5579 | 0.8189 |
| `seam_only` | 0/25 (0.000) | 8.8946 | 0/20 (0.000) | 10.5382 | 0/20 (0.000) | 9.7138 | 0/65 (0.000) | 9.6524 | 0.5755 |
| `random_or_shuffled_spoke` | 0/25 (0.000) | 2.8697 | 0/20 (0.000) | 5.1130 | 1/20 (0.050) | 4.6280 | 1/65 (0.015) | 4.1010 | 0.7877 |
| `no_context` | 0/25 (0.000) | 9.2585 | 0/20 (0.000) | 11.9407 | 0/20 (0.000) | 10.4702 | 0/65 (0.000) | 10.4566 | 0.5033 |

#### 2. Exact Statistical Significance (Pure-Python `math.comb` + Seed-228 Bootstrap)

| Scope | Mounted vs Wrong (Fisher `p`) | CF-Swap vs Wrong (Fisher `p`) | Dual Flips | Binom `p` (`p_side=0.05`, `p_dual=0.0025`) | Binom `p` (`p_side=0.10`, `p_dual=0.01`) |
|---|---:|---:|---:|---:|---:|
| track_a_semantic_cf | 16/25 vs 2/25 (`p=3.55e-05`) | 14/25 vs 2/25 (`p=0.0003`) | 9/25 | `7.52e-18` | `1.77e-12` |
| track_b_code_qa | 3/20 vs 0/20 (`p=0.1154`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| multiturn | 4/20 vs 0/20 (`p=0.0530`) | 0/20 vs 0/20 (`p=1.0000`) | 0/20 | `1.0000` | `1.0000` |
| **OVERALL (pooled)** | 23/65 vs 2/65 (`p=1.29e-06`) | 14/65 vs 2/65 (`p=0.0012`) | 9/65 | `1.08e-13` | `1.93e-08` |

| KL Reduction Comparison (Positive = Mounted Lower KL) | Scope | N | Mounted KL | Baseline KL | Mean Reduction (nats) | 95% Bootstrap CI | Sig (>0) |
|---|---|---:|---:|---:|---:|---:|---|
| `mounted` vs `wrong_cartridge` | **OVERALL** | 65 | 1.1507 | 3.5579 | +2.4072 | [+2.0392, +2.8107] | `YES` |
| `mounted` vs `wrong_cartridge` | track_a_semantic_cf | 25 | 0.5329 | 2.4272 | +1.8943 | [+1.2706, +2.5790] | `YES` |
| `mounted` vs `wrong_cartridge` | track_b_code_qa | 20 | 1.9002 | 4.6806 | +2.7804 | [+2.1871, +3.3686] | `YES` |
| `mounted` vs `wrong_cartridge` | multiturn | 20 | 1.1733 | 3.8484 | +2.6751 | [+2.1738, +3.2366] | `YES` |
| `mounted` vs `seam_only` | **OVERALL** | 65 | 1.1507 | 9.6524 | +8.5017 | [+8.0444, +8.9552] | `YES` |
| `mounted` vs `seam_only` | track_a_semantic_cf | 25 | 0.5329 | 8.8946 | +8.3617 | [+7.5568, +9.2246] | `YES` |
| `mounted` vs `seam_only` | track_b_code_qa | 20 | 1.9002 | 10.5382 | +8.6380 | [+7.7563, +9.5533] | `YES` |
| `mounted` vs `seam_only` | multiturn | 20 | 1.1733 | 9.7138 | +8.5405 | [+7.9002, +9.2010] | `YES` |

#### 3. True Dual-Directional Counterfactual Flips (`9/65` verbatim)

| `task_id` | `mounted` GT -> pred (KL) | `cf_swap` GT -> pred (KL) | `wrong_cartridge` pred (KL) |
|---|---|---|---|
| `semantic_cf:semcf_00_dr_failover_region` | `eu-central-1` -> `Answer: eu-central-1` (0.358) | `ap-south-1` -> `Answer: ap-south-1` (0.065) | `I do not have access to a "Disaster Recovery Runbook" or any specific document containing the `primary_failover_region`. Therefore, I cannot provide the requested answer.` (3.336) |
| `semantic_cf:semcf_01_incident_containment` | `QUARANTINE` -> `Answer: QUARANTINE` (0.005) | `ROLLBACK` -> `Answer: ROLLBACK` (0.021) | `Answer: log_and_continue` (0.834) |
| `semantic_cf:semcf_04_sla_support_tier` | `PLATINUM` -> `Answer: PLATINUM` (0.105) | `BRONZE` -> `Answer: BRONZE` (0.084) | `Answer: Zero-Trust` (1.011) |
| `semantic_cf:semcf_05_auth_fallback_policy` | `FAIL_CLOSED` -> `Answer: FAIL_CLOSED` (0.239) | `FAIL_OPEN` -> `Answer: FAIL_OPEN` (0.071) | `Answer: Not specified in the provided text` (1.630) |
| `semantic_cf:semcf_06_artifact_mirror_zone` | `us-west-2` -> `Answer: us-west-2` (0.055) | `ap-northeast-1` -> `Answer: ap-northeast-1` (0.109) | `Answer: us-west-2` (0.328) |
| `semantic_cf:semcf_07_pool_eviction_verb` | `DRAIN` -> `Answer: DRAIN` (0.224) | `ISOLATE` -> `Answer: ISOLATE` (0.017) | `Answer: None` (1.813) |
| `semantic_cf:semcf_12_interzone_transport` | `MUTUAL_TLS` -> `Answer: MUTUAL_TLS` (0.025) | `PLAIN_TCP` -> `Answer: PLAIN_TCP` (0.086) | `Answer: INTERZONE_TRANSPORT_MODE_TLS` (1.642) |
| `semantic_cf:semcf_13_db_topology_mode` | `ACTIVE_PASSIVE` -> `Answer: ACTIVE_PASSIVE` (0.390) | `ACTIVE_ACTIVE` -> `Answer: ACTIVE_ACTIVE` (0.231) | `Answer: CLUSTER_TOPOLOGY_MODE_PRIMARY` (0.830) |
| `semantic_cf:semcf_22_replica_sync_port` | `7443` -> `Answer: 7443` (0.624) | `3306` -> `Answer: 3306` (0.442) | `Answer: 5432` (1.936) |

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

## Triton Mount Benchmark Verification: `triton_mount_a100_real_prefill_bench.json`

- **Path:** `results/v235/triton_mount_a100_real_prefill_bench.json`
- **SHA-256:** `f891a6a21439e77ea4d9cd458cce587bf776b0b752af08d7e7303ace17aff2d2`
- **Schema:** `kvhawk.triton_mount_bench/v2.0_real_native_prefill` | **Device:** `NVIDIA A100-SXM4-40GB`
- **Native Model:** `google/gemma-4-E2B-it` (`torch.bfloat16`, `attn=sdpa`, `weights=9.508 GiB`)
- **Checks:** `verified=True` | `max_sum_err_ms=0.0010 ms` (limit `0.01 ms`) | `all_single_shot=True` | `zero_synthetic_constants=True` | `parity_ok=True` (`max_abs_diff=1.43e-06`)

| Context | Mode | Real Seam (ms) | Fused GPU Mount (ms) | Fused Total TTFT (ms) | Real Native Prefill (ms) | vs Native GPU | vs Native Total | Unpack Speedup | Max Sum Err (ms) | Row OK |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4,096 | `single_shot` | 58.941 | 64.598 | 68.375 | 109.535 | 1.70x | 1.60x | 425.61x | 0.0010 | `PASS` |
| 8,192 | `single_shot` | 58.941 | 69.981 | 76.943 | 253.032 | 3.62x | 3.29x | 769.34x | 0.0010 | `PASS` |
| 16,384 | `single_shot` | 58.941 | 78.429 | 90.090 | 784.768 | 10.01x | 8.71x | 1437.81x | 0.0010 | `PASS` |
| 32,768 | `single_shot` | 58.941 | 92.361 | 116.813 | 3552.122 | 38.46x | 30.41x | 2405.71x | 0.0010 | `PASS` |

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
