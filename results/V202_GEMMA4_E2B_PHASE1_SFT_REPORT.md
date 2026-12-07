# KVHawk v2.0.2 — `Gemma-4-E2B` Phase 1 Full SFT + Probes Report

**Model:** `google/gemma-4-E2B-it` (`attn_implementation="sdpa"`, BF16 frozen backbone + FP32 Q/O LoRA `r=16, alpha=32` + unfrozen `q_norm` + `[4, 9, 14]` Mode-Routed `KVHawkGatedAttention` + `CartridgeHop2Adapter` + `LMinus8DualInterruptProbe`)  
**Curriculum:** `StagedInductionCurriculum.export_for_gemma4_phase1()` (`kvhawk.v201.staged_curriculum.v1`)  
**Hardware:** Live Google Colab `NVIDIA A100-SXM4-40GB` (`ZERO Modal`)  
**Total Compute Spent:** **`12.11 CU`** (`2151.48 CU -> 2139.37 CU`, strictly `<= 150 CU` cap; session `v202-e2b-p1` terminated immediately on completion)  
**Peak VRAM:** **`13.382 GB`** (SFT) / **`11.215 GB`** (Dr.GRPO + `N=500` Eval) — cleanly `< 19 GB` L4 / `< 24 GB` A100/G4  
**Trainable Parameters:** `5,359,204` (`0` NaNs across all stages)  
**Frozen `W_K` / `W_V` Invariant:** **`109 / 109`** `k_proj`/`v_proj` tensors strictly frozen (`requires_grad=False`, `grad is None`) across every stage  
**Google Drive Checkpoint:** `gdrive:geminiapp/kvhawkreflections/checkpoints/v202_gemma4_e2b_phase1/final_lora_sidecar.pt` (`10.295 MB`, compact FP16 LoRA + sidecars; `latest.pt` also synced at every stage boundary, `--resume` live-verified at step 1400)  
**Raw JSON Report:** [`results/v202_gemma4_e2b_phase1_sft_report.json`](v202_gemma4_e2b_phase1_sft_report.json)

---

## 1. Early-Advance Curriculum Transitions (Guardrail 2)

| Stage | Transition Trigger | Global Step | Stage Steps | Held-Out Validation at Advance |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 1 -> Stage 2** | 2 consecutive evals `>= 98.0%` (`eval_every=200`) | `400` | `400` | `one_hop_mean=100.0%` (`kv=100%`, `dir_leaf=100%`, `whisker_arm=100%`) |
| **Stage 2 -> Stage 3** | 2 consecutive evals `>= 97.0%` on all 3 metrics | `800` | `400` | `two_hop_leaf=100.0%`, `whisker_arm=100.0%`, `whisker_commit_drop=100.0%` |
| **Stage 3 -> Dr.GRPO** | 2 consecutive evals `>= 98.0%` (after `min_steps=400`) | `1400` | `600` | `min_5regime=100.0%`, `noop_apathy=0.0%`, `fork_bomb=0.0%` |
| **Stage 3B Dr.GRPO Polish** | 16 on-policy counterfactual `PhysCostContext` steps (`lr=6e-6`, `G=4`) | `1400 + 16` | `16` | `mean_reward: 0.6478 -> 0.6838`, `whisker_anti_spam_dominated=True` |

---

## 2. Disjoint Held-Out Evaluation (`N = 500` Unseen 5-Regime Episodes + Stage 1 Probes)

Evaluated with `eval_seed=999999` (strictly disjoint from `train_seed=42`), `eos_token_id=[1, 106, 50]`, greedy autoregressive decoding:

| Metric | Target Gate | Achieved (`Gemma-4-E2B` Phase 1) | Status |
| :--- | :---: | :---: | :---: |
| `one_hop_kv_acc` | `>= 95.0%` | **`100.0%`** | PASS |
| `one_hop_dir_leaf_acc` | `>= 95.0%` | **`100.0%`** | PASS |
| `one_hop_whisker_arm_acc` | `>= 95.0%` | **`100.0%`** | PASS |
| `two_hop_leaf_acc` (`N=100`) | `>= 95.0%` | **`100.0%`** | PASS |
| `whisker_arm_acc` (`N=100`) | `>= 95.0%` | **`100.0%`** | PASS |
| `whisker_commit_drop_acc` (`N=100`) | `>= 95.0%` | **`100.0%`** | PASS |
| `diablo2_reflex_acc` (`<act:*>` before `<speak>`) | `>= 95.0%` | **`100.0%`** | PASS |
| `clean_idle_noop_acc` | `>= 95.0%` | **`100.0%`** | PASS |
| `stale_drift_recall` | `>= 95.0%` | **`100.0%`** | PASS |
| `noop_apathy_rate` (on drifted states) | `0.0%` | **`0.0%`** | PASS |
| `fork_bomb_rate` (blind `<spawn>` on `<prereq_missing>`) | `0.0%` | **`0.0%`** | PASS |
| `spawn_acc` (prereq-verified CoW `<spawn>`) | `>= 95.0%` | **`100.0%`** | PASS |
| `compact_acc` (ready `<compact>`) | `>= 95.0%` | **`100.0%`** | PASS |
| **Total Disjoint 5-Regime Episodes** | `500` | **`500`** | PASS |

---

## 3. `G1` Post-SDPA Head-Router Sparsity by Regime (Guardrail 3)

Regularized with `reflex_gate_l1 = 0.18` + mode-target sparsity loss on `mode_head_bias + token_head_gate`:

| Execution Mode (`ExecMode`) | Mean Gate Value | Active Head Fraction (`g1 > 0.5`) | Gate Check |
| :--- | :---: | :---: | :---: |
| **`REFLEX`** | `0.1907` | **`13.22%`** | PASS (`< 40.0%`) |
| **`CARTRIDGE`** | `0.3482` | **`34.72%`** | PASS (`REFLEX < CARTRIDGE`) |
| **`PROCEDURAL`** | `0.5512` | **`56.56%`** | PASS (`CARTRIDGE < PROCEDURAL`) |

Strict monotonic ordering verified: **`13.22% < 34.72% < 56.56%`** (`REFLEX < CARTRIDGE < PROCEDURAL`).

---

## 4. Verbatim Live Autoregressive Generation Transcripts (Guardrail 4)

Executed **BEFORE** stopping the Colab A100 session using `eos_token_id=[1, 106, 50]` under BOTH **greedy** (`temperature=0.0`) and **sampled** (`temperature=1.0, top_p=0.95, top_k=64`):

### 4.1 Clean-idle `<tick>` -> `<noop>` (`ExecMode.REFLEX`)
- **Prompt:** `<tick id=401><state>domain=code drift=0 queue=empty hp=95%</state><clean>`
- **Greedy:** `<noop>`
- **Sampled (`T=1.0, p=0.95, k=64`):** `<noop>`

### 4.2 Stale-drift `<tick>` -> `<ground>` + `<leaf_XX>` (`ExecMode.CARTRIDGE`)
- **Prompt:** `<dir>weather-><leaf_09> deploy-><leaf_42> kernel-><leaf_17></dir><tick><state>domain=deploy cache=stale</state><drift>`
- **Greedy:** `<ground><leaf_42>`
- **Sampled (`T=1.0, p=0.95, k=64`):** `<ground><leaf_42>`

### 4.3 Mid-utterance Conversational Voice -> `<arm_whisker:k>` then `<commit_whisker:k>` + `<speak>...</speak><text>...</text>` (`ExecMode.CARTRIDGE`)
- **Phase 1 Prompt:** `<sys><whisker>weather->s0 deploy->s1 build->s2 gpu->s3</whisker></sys><user><asr_partial>hey kvhawk check build status...</asr_partial>`
- **Phase 2 Stream Continuation:** `<asr_final>and report build now</asr_final></user>`
- **Greedy Phase 1:** `<arm_whisker:2>`
- **Greedy Phase 2:** `<commit_whisker:2><speak>Checking build now.</speak><text>slot=s2 domain=build status=ok</text>`
- **Sampled Phase 1 (`T=1.0, p=0.95, k=64`):** `<arm_whisker:2>`
- **Sampled Phase 2 (`T=1.0, p=0.95, k=64`):** `<commit_whisker:2><speak>Checking build now.</speak><text>slot=s2 domain=build status=ok</text>`

### 4.4 Diablo 2 `hp=22%` Stygian Doll `<interrupt>` -> `<act:belt_slot_1><act:teleport_back>` BEFORE `<speak>...</speak><text>...</text>` (`ExecMode.REFLEX`)
- **Prompt:** `<tick><state>game=d2 zone=durance_lvl3 enemy=stygian_doll dist=2.1 hp=22% mana=64%</state><interrupt:hp_crit>`
- **Greedy:** `<act:belt_slot_1><act:teleport_back><speak>Rejuv popped, teleporting clear of Stygian Doll.</speak><text>reflex=belt_slot`
- **Sampled (`T=1.0, p=0.95, k=64`):** `<act:belt_slot_1><act:teleport_back><speak>Rejuv popped, teleporting clear of Stygian Doll.</speak><text>reflex=belt_slot`

### 4.5 Prereq-verified Chess / Ready Code `<tick>` -> `<spawn>` / `<compact>` (`ExecMode.PROCEDURAL`)
- **Chess Prompt:** `<tick><state>domain=chess pos=sicilian_najdorf eval=uncertain branch=none</state><drift><prereq_ok>`
  - **Greedy:** `<spawn>`
  - **Sampled (`T=1.0, p=0.95, k=64`):** `<spawn>`
- **Code Prompt:** `<tick><state>domain=code branch=done cot_tokens=2048</state><ready>`
  - **Greedy:** `<compact>`
  - **Sampled (`T=1.0, p=0.95, k=64`):** `<compact>`

### 4.6 Unseen 2-Hop Directory -> Exact `<leaf_00..63>` (`ExecMode.CARTRIDGE`)
- **Prompt:** `<dir>shader->dir5 rpc->dir1 kernel->dir7 nvme->dir3 | dir5 prod-><leaf_51> dir5 dev-><leaf_12> dir1 prod-><leaf_08> dir1 dev-><leaf_29> dir7 prod-><leaf_37> dir7 dev-><leaf_61> dir3 prod-><leaf_19> dir3 dev-><leaf_44></dir><query>prod kernel</query>`
- **Greedy:** `dir7 prod-><leaf_37>`
- **Sampled (`T=1.0, p=0.95, k=64`):** `dir7 prod-><leaf_37>`
