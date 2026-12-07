# KVHawk v2.4.3b — Cross-Family 3-Bit `.kvlight` Receipt (`Gemma-4-E4B → Qwen3-8B`)

- **Evaluator:** `v2.2.8-eval-rev5` (`ZeroPrefixLeakageGuard` active; receiver never sees prefix text; 0 source token IDs on wire)
- **Donor → Receiver:** `google/gemma-4-E4B-it` (SentencePiece, 4 global layers) → `6-band` (`3,072d`) Span-Aligned PLS Hub → `Qwen/Qwen3-8B` (151K BPE, 36 GQA layers)
- **Hardware:** `NVIDIA A100-SXM4-40GB` · **Training Time:** `1223.9s` (`20.4 min`)
- **Phase-0 Cross-Family PLS Angle:** Forward `E4B → Qwen3-8B = 24.26°` | Reverse `Qwen3-8B → E4B = 35.91°`

## `E4B → 3-bit .kvlight → Qwen3-8B` Scorecard

| Arm | Track A SemCF (`N=25`) | Track B CodeQA (`N=20`) | `OracleCont KL` | `Attn-Out Cos` |
| :--- | ---: | ---: | ---: | ---: |
| `native_oracle` | `100.0%` (25/25) | `90.0%` (18/20) | `0.0000` | `1.0000` |
| `mounted` | `64.0%` (16/25) | `20.0%` (4/20) | `1.7781` | `0.7524` |
| `counterfactual_nonce_swap` | `56.0%` (14/25) | `0.0%` (0/20) | `1.9960` | `0.7244` |
| `wrong_cartridge` | `0.0%` (0/25) | `0.0%` (0/20) | `4.8264` | `0.6930` |
| `seam_only` | `0.0%` (0/25) | `5.0%` (1/20) | `5.1919` | `0.6842` |
| `random_or_shuffled_spoke` | `0.0%` (0/25) | `0.0%` (0/20) | `5.2587` | `0.5551` |
| `no_context` | `0.0%` (0/25) | `0.0%` (0/20) | `5.9115` | `0.6289` |

## Verbatim Paired Counterfactual Double-Flips (`10/25` = `40.0%`)

Every row below flipped cleanly from the base answer to the counterfactual answer inside Qwen3-8B solely from the 3-bit `.kvlight` file produced by Gemma-4-E4B (`~1,760–1,792` tokens deep), while `wrong_cartridge`, `seam_only`, `random_spoke`, and `no_context` all scored `0/25`:

| Task (`ctx_len`) | Base (`mounted`) | Counterfactual Swap (`cf`) | `wrong_cartridge` | `seam_only` |
| :--- | :--- | :--- | :--- | :--- |
| `semcf_02_oncall_commander` (`1779`) | `Answer: Vega` | `Answer: Orion` | `Answer: incident_commander` | `Answer: incident_commander` |
| `semcf_05_auth_fallback_policy` (`1781`) | `Answer: FAIL_CLOSED` | `Answer: FAIL_OPEN` | `Answer: jwks_outage_policy=fall_back_to_` | `Answer: jwks_outage_policy=allow_wit` |
| `semcf_06_artifact_mirror_zone` (`1775`) | `Answer: us-west-2` | `Answer: ap-northeast-1` | `Answer: artifact_mirror_region` | `Answer: artifact_mirror_region` |
| `semcf_07_pool_eviction_verb` (`1788`) | `Answer: DRAIN` | `Answer: ISOLATE` | `Answer: no_preemption` | `Answer: no_action` |
| `semcf_14_deploy_gate_env` (`1770`) | `Answer: STAGING` | `Answer: PRODUCTION` | `Answer: argo-rollout-guard` | `Answer: target_gate_environment` |
| `semcf_15_flag_rollout_state` (`1763`) | `Answer: SUSPENDED` | `Answer: ENABLED` | `Answer: nominal` | `Answer: nominal` |
| `semcf_16_envelope_cipher_suite` (`1786`) | `Answer: AES_256_GCM` | `Answer: CHACHA20_POLY1305` | `Answer: AES-256-GCM-SHA384` | `Answer: AES256-GCM-SIV` |
| `semcf_18_egress_default_rule` (`1792`) | `Answer: DENY_ALL` | `Answer: ALLOW_VERIFIED` | `Answer: egress_default_allow` | `Answer: allow-all` |
| `semcf_20_ratelimit_overflow` (`1760`) | `Answer: THROTTLE` | `Answer: REJECT` | `Answer: overflow_response_action=drop_ne` | `Answer: drop` |
| `semcf_21_billing_residency_zone` (`1787`) | `Answer: ca-central-1` | `Answer: eu-west-2` | `Answer: billing_residency_zone=eu-west-1` | `Answer: billing_residency_zone` |

## Track B Unseen-Repo CodeQA Mounted Hits (`4/20`)

- `code_qa:repo_sym_cross_model_teleport` (`1363` tok): `Answer: CrossModelTeleportSpec` (GT: `CrossModelTeleportSpec`)
- `code_qa:repo_cfg_json_grammar` (`771` tok): `Answer: 16` (GT: `16`)
- `code_qa:repo_sym_pls_hub` (`1343` tok): `Answer: PLSHubResult` (GT: `PLSHubResult`)
- `code_qa:repo_sym_watcher` (`1069` tok): `Answer: WorkspaceWatcher` (GT: `WorkspaceWatcher`)

## Honest Asymmetry & MultiTurn Disclosure

- **Reverse direction (`Qwen3-8B → E4B`):** `36` Qwen3 layers → `4` Gemma-4 global layers (Phase-0 PLS angle `35.91°` vs `24.26°` forward) scored `0.0%` EM (`OracleCont KL = 5.077` BF16 / `4.984` 3-bit). Debugging of the reverse receive path (`random_or_shuffled_spoke` AttnCos `0.7455` > `mounted` `0.4743`) is actively underway.
- **MultiTurn single-token grading (`N=20`):** On `E4B → Qwen3-8B`, Qwen3-8B echoed the field label before the exact value even in `native_oracle` (e.g., `Answer: write_back 256` instead of `Answer: 256`), so the locked single-token grader scored `native_oracle` itself at `1/20` (`5.0%`). All 1,820 raw rows across all 4 direction/precision pairs and all 3 tracks are archived verbatim in [`v243b_pls_strict_examples.jsonl`](v243b_pls_strict_examples.jsonl).
