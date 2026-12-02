# KVHawk v0.7.4 Real Coding-Agent Hybrid Gateway Shootout

- **Compute Units:** `0.00 CU` (CPU-only, Zero-PyTorch verified: `True`)
- **Execution Mode:** `cpu_deterministic_retrieval_patch_pytest`
- **Tokenizer:** `tiktoken:cl100k_base`
- **Target Codebase:** `src/kvhawk/*.py` (`53` files, `722,300` full-repo tokens)
- **KVHawk Setup:** `.kvimage` cold mint `6037.74 ms`, verified warm mount `41.10 ms`, `top_k=8`, `gateway_mode=managed_hybrid`

## Honest Scope Disclosure

> This CPU-only (0.00 CU) benchmark measures real KVImageStore mint/mount, real KVHawkWorkspace + SymbolGraphIndex retrieval, real .kvlayer incremental updates (with 0 stale hits), exact BPE token reduction (tiktoken cl100k_base vs full-repo context), and real pytest Pass@1 on deterministic patch/contract verification. When --live-openai-base-url is not set, it does NOT invoke paid cloud LLM API completions; pass --live-openai-base-url to run live OpenAI-compatible completions.

## Headline Results (20 Real Python Tasks)

| Metric | Full-Repo Baseline | KVHawk `managed_hybrid` Gateway |
| :--- | ---: | ---: |
| Total Input Context Tokens (`20` tasks) | `14,446,665` | `46,972` |
| **Context / Cloud Token Reduction** | `0.00%` | **`99.67%`** |
| Ground-Truth Target-File Recall | `1.0000` (all files sent) | **`1.0000`** |
| Ground-Truth Target-Symbol Recall | `1.0000` (all files sent) | **`1.0000`** |
| Real `pytest` Pass@1 (deterministic patch/contract) | — | **`20/20` (`100.0%`)** |
| Stale Hits After `.kvlayer` Refactor (`5` tasks) | — | **`0`** |
| Retrieval Latency (p50 / mean) | — | **`4.04 ms` / `5.09 ms`** |
| `.kvlayer` Update Latency (p50 / mean) | — | **`83.25 ms` / `75.27 ms`** |

## Breakdown by Category

| Category | Tasks | `pytest` Pass | File Recall | Symbol Recall | Mean Token Cut | Mean Retrieval (ms) | Mean `.kvlayer` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bug_fix` | 5 | `5/5` | `1.0000` | `1.0000` | `99.67%` | `6.17` | `35.24` |
| `caller_refactor` | 5 | `5/5` | `1.0000` | `1.0000` | `99.71%` | `4.06` | `74.44` |
| `symbol_lookup` | 5 | `5/5` | `1.0000` | `1.0000` | `99.68%` | `4.09` | `79.45` |
| `multifile_contract` | 5 | `5/5` | `1.0000` | `1.0000` | `99.64%` | `6.06` | `111.94` |

## Per-Task Verification Matrix

| Task ID | Category | Baseline Tok | KVHawk Tok | Token Cut | File Rec | Sym Rec | Ret (ms) | `.kvlayer` (ms) | `pytest` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `T01_bug_tlb_composite_bid` | `bug_fix` | 722,336 | 2,820 | 99.61% | 1.00 | 1.00 | 16.25 | 32.86 | **PASS** |
| `T02_bug_layers_digest` | `bug_fix` | 722,325 | 2,689 | 99.63% | 1.00 | 1.00 | 4.05 | 9.28 | **PASS** |
| `T03_bug_bandit_reward` | `bug_fix` | 722,330 | 1,946 | 99.73% | 1.00 | 1.00 | 3.70 | 70.15 | **PASS** |
| `T04_bug_firewall_secret_scan` | `bug_fix` | 722,326 | 2,378 | 99.67% | 1.00 | 1.00 | 3.93 | 34.73 | **PASS** |
| `T05_bug_json_grammar_parse` | `bug_fix` | 722,322 | 1,961 | 99.73% | 1.00 | 1.00 | 2.94 | 29.16 | **PASS** |
| `T06_refactor_layers_digest_name` | `caller_refactor` | 722,328 | 2,598 | 99.64% | 1.00 | 1.00 | 5.09 | 6.76 | **PASS** |
| `T07_refactor_up_detect_env` | `caller_refactor` | 722,325 | 1,679 | 99.77% | 1.00 | 1.00 | 3.25 | 68.28 | **PASS** |
| `T08_refactor_erratum_builder` | `caller_refactor` | 722,338 | 2,451 | 99.66% | 1.00 | 1.00 | 3.36 | 114.67 | **PASS** |
| `T09_refactor_block_guard_mac` | `caller_refactor` | 722,331 | 2,045 | 99.72% | 1.00 | 1.00 | 4.59 | 96.87 | **PASS** |
| `T10_refactor_gamma_sanitize` | `caller_refactor` | 722,334 | 1,894 | 99.74% | 1.00 | 1.00 | 4.02 | 85.60 | **PASS** |
| `T11_lookup_poisoning_sentinel` | `symbol_lookup` | 722,345 | 2,351 | 99.67% | 1.00 | 1.00 | 4.84 | 92.51 | **PASS** |
| `T12_lookup_lsm_compactor` | `symbol_lookup` | 722,341 | 2,413 | 99.67% | 1.00 | 1.00 | 4.50 | 55.85 | **PASS** |
| `T13_lookup_system1_contracts` | `symbol_lookup` | 722,340 | 2,580 | 99.64% | 1.00 | 1.00 | 3.39 | 50.92 | **PASS** |
| `T14_lookup_gateway_config` | `symbol_lookup` | 722,329 | 2,019 | 99.72% | 1.00 | 1.00 | 3.43 | 105.07 | **PASS** |
| `T15_lookup_daemon_metrics` | `symbol_lookup` | 722,324 | 2,233 | 99.69% | 1.00 | 1.00 | 4.27 | 92.92 | **PASS** |
| `T16_contract_gateway_system1` | `multifile_contract` | 722,341 | 2,887 | 99.60% | 1.00 | 1.00 | 3.77 | 130.16 | **PASS** |
| `T17_contract_server_gateway` | `multifile_contract` | 722,335 | 2,369 | 99.67% | 1.00 | 1.00 | 3.31 | 81.95 | **PASS** |
| `T18_contract_images_layers` | `multifile_contract` | 722,337 | 2,797 | 99.61% | 1.00 | 1.00 | 5.50 | 95.75 | **PASS** |
| `T19_contract_up_server` | `multifile_contract` | 722,334 | 2,563 | 99.65% | 1.00 | 1.00 | 12.71 | 84.54 | **PASS** |
| `T20_contract_context_block_guard` | `multifile_contract` | 722,344 | 2,299 | 99.68% | 1.00 | 1.00 | 4.99 | 167.31 | **PASS** |
