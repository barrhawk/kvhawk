# KVHawk v2.0 Track 1 — `WhiskerPool` Speculative Pre-Loading & Live `google/gemma-4-E2B-it` Phase 1A Colab L4 Smoke Report

- **Branch:** `feat/v200-whisker-pool-gemma4-phase1a` (pushed strictly to `internal`)
- **Model:** `google/gemma-4-E2B-it` (`vocab_size = 262,144`, BF16 frozen backbone, SDPA text attention, FP32 master weights on trainable control modules)
- **Hardware:** Live Google Colab **NVIDIA L4** (`23.66 GB` VRAM, `torch 2.14.1+cu130`, `transformers 5.23.0`)
- **JSON Artifact:** `results/v200_phase1a_gemma4_whisker_smoke_report.json`
- **Compute Units Spent:** `~0.55 CU` (total account delta `0.67 CU` overlapping with parallel session; well under `<= 5.00 CU` budget; session `v200-whisker-p1a` stopped immediately after download)
- **Overall Verdict:** **PASS (All Phase 1A Hardware, Gradient, Policy, and Whisker Zero-Leak Gates Verified)**

---

## 1. Phase 1A `Gemma-4-E2B-it` 20-Step SFT + Winsorized Dr.GRPO Smoke Gate Summary

| Gate / Metric | Target | Measured (Live Colab L4) | Status |
| :--- | :--- | :--- | :--- |
| **Peak VRAM** | `< 19.0 GB` | **`12.464 GB`** (`6.536 GB` headroom) | **PASS** |
| **NaNs / Infs (Losses & Grads)** | `0` | **`0`** | **PASS** |
| **20-Step Total Loss Trajectory** | Clean decrease (`last < first`) | **`10.6003 -> 6.9624`** (`-3.6379`, strictly monotonic) | **PASS** |
| **Chunked 262K Softcapped Log-Probs** | `vocab_chunk_size = 256`, `softcap = 30.0` | `262,144` vocab, `vocab_chunk_size = 256`, `0` OOMs | **PASS** |
| **Frozen `W_K` / `W_V` Invariant** | `grad is None` on ALL layers | **`109 / 109`** `k_proj`/`v_proj` tensors verified frozen (`grad is None`) | **PASS** |
| **Unfrozen `q_norm` & `G1` Head-Router** | Nonzero grad on step 0 & step 19 | Verified nonzero across Global KV layers `[4, 9, 14]` | **PASS** |
| **`CartridgeHop2Adapter` (`[4, 9, 14]`)** | Nonzero grad on all 3 Global KV layers | Step 0: `L4=0.005989`, `L9=0.008622`, `L14=0.007168`<br>Step 19: `L4=0.054485`, `L9=0.051610`, `L14=0.076066` | **PASS** |
| **`LMinus8DualInterruptProbe`** | Nonzero grad on both heads | Step 0 L1: `15.838783` / Step 19 L1: `0.527134` | **PASS** |
| **`<noop>` Apathy on Drifted States** | `0.0%` | **`0.0%`** | **PASS** |
| **Blind `<spawn>` Fork-Bombing** | `0.0%` | **`0.0%`** | **PASS** |
| **Whisker Anti-Spam Dominance (`K <= 4`)** | Targeted hit > Spam `K=5` | `+0.84` (targeted 1-whisker hit) vs `-1.25` (`K=5` spam) | **PASS** |
| **Elapsed Wall Time** | — | `110.63 s` | **PASS** |

---

## 2. Live GPU `WhiskerPool` O(1) Pointer-Flip TTFA vs Cold Reaction Prefill+Decode TTFA (`Gemma-4-E2B-it`, L4)

Each scenario arms `K = 3` concurrent speculative whiskers (`<= 4` hard cap) over `KVHawkPagedRuntime` via `O(1)` CoW Trunk fork (zero base KV duplication), pre-loads the reaction KV shard and opening `<act:...>` / `<speak>` tokens while the non-KV world unfolds, and compares:
1. **Cold Reaction Prefill+Decode TTFA (ms):** Full GPU prefill of Trunk + reaction event + 1st token decode (`5` trials/scenario).
2. **Whisker O(1) Pointer-Flip TTFA (ms):** `evaluate_triggers()` + `commit_whisker()` O(1) page-table pointer flip + sibling `ref_count--` eviction + ready-to-stream opening tokens (`5` trials/scenario).
3. **Whisker Flip + 1-Tok Continuation Decode (ms):** O(1) pointer flip + 1-token GPU decode step directly over the pre-loaded KV cache.

| Scenario | Prompt Tokens | Cold Prefill+Decode TTFA (ms) | Whisker O(1) Pointer-Flip TTFA (ms) | Whisker Flip + 1-Tok Decode (ms) | Pointer-Flip Speedup | Siblings Evicted | Leaked Pages (Commit / Miss) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mid_utterance_voice` | 903 | `143.184` | **`0.0493`** | `101.974` | **`2903.9x`** | 2 | `0 / 0` |
| `notification_interrupt` | 910 | `142.317` | **`0.0457`** | `77.029` | **`3116.8x`** | 2 | `0 / 0` |
| `d2_hp_drop_stygian_doll` | 916 | `143.339` | **`0.0427`** | `81.654` | **`3358.8x`** | 2 | `0 / 0` |

- **Total Leaked Pages Across All Commits & Misses (`drop_all_whiskers`):** **`0`**

---

## 3. Code & Unit Test Deliverables

- `src/kvhawk/world_state/paged_runtime.py`: Added `MAX_ACTIVE_WHISKERS = 4`, `WhiskerSlot`, `WhiskerCommitReceipt`, `WhiskerDropReceipt`, and `WhiskerPool` (`arm_whisker`, `evaluate_triggers`, `commit_whisker`, `drop_whisker`, `drop_all_whiskers`) under strict `ZERO_TORCH_OK`.
- `src/kvhawk/world_state/dr_grpo_physcost.py`: Added `score_whisker_rollouts(...)` (module-level + `PhysCostContextDrGRPO.score_whisker_rollouts`) enforcing `Hit * Latency_Saved - C_whisker` with hard `K <= 4` anti-spam dominance.
- `src/kvhawk/world_state/__init__.py`: Exported `WhiskerSlot`, `WhiskerPool`, `WhiskerCommitReceipt`, `WhiskerDropReceipt`, `MAX_ACTIVE_WHISKERS` eagerly (`ZERO_TORCH_OK`) and `score_whisker_rollouts` lazily.
- `tests/test_v200_world_state_runtime_cpu.py`: `10/10 PASSED` (`ZERO_TORCH_OK` verified, `arm -> commit` zero-copy flip, sibling `O(1)` eviction with `0` leaked pages, `K <= 4` cap, `drop_all_whiskers` zero leaks).
- `tests/test_v200_world_state_torch_cpu.py`: `9/9 PASSED` (`score_whisker_rollouts` anti-spam dominance hierarchy + Dr.GRPO advantage integration).
- `benchmarks/v200/smoke_phase1a_e2b_colab.py`: Upgraded for real `google/gemma-4-E2B-it` (`transformers 5.23.0` heterogeneous `per_layer_config` + SDPA text backbone), all 3 Global KV layers `[4, 9, 14]`, FP32 master weights on trainable control modules, and live GPU Whisker Pointer-Flip TTFA benchmark.
