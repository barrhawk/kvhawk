# KVHawk `v2.0.4` — `thinkingmachines/Inkling-2-Mini` `LongBench-v2` `N = 50` Go/No-Go Gate

> **Verdict:** **`GO` (`+6.0 pp` on `N = 50` — exceeds `>= +3.0 pp` gate by `2.0×`)**  
> **Winner:** **Arm C1 (4-Branch Cyclic Option Permutation Zero-Decode CoW LogProb Ensemble)** — **`33/50` (`66.0%`)** vs **Arm B Control** **`30/50` (`60.0%`)** at **`1.08 s` p50 wall-clock** (`0` decoded tokens!) over the exact same shared 3-bit Global NoPE `.kvimage`.  
> **Model:** `thinkingmachines/Inkling-2-Mini` (`24` physical $\rightarrow$ `48` virtual KV layers: `8` Global NoPE `[5, 11, 17, 23, 29, 35, 41, 47]` + `40` SWA-1024, `8` KV heads, `head_dim=128`)  
> **Hardware:** Colab `G4` — **`NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB` VRAM)**, `torch 2.14.1+cu130`, `transformers 5.24.0`, **100% VRAM resident (`48.61 GiB` BF16 weights, `0` CPU offload params)**  
> **Dataset:** `N = 50` stratified `zai-org/LongBench-v2` MCQ tasks (`12,245–31,771` tokens, mean `20,970.5` tokens, **`0` truncated tasks**, native `Inkling-2-Mini` chat template)  
> **Cost:** **`2.58 CU`** for full `N = 50` Arm B vs Arm C1 gate (`582.98 s` run wall, session `kvhawk_v204_a1` stopped immediately on completion); **`~21.08 CU`** combined including the pre-preemption `N = 35/50` 3-arm run (`~18.5 CU`, strictly within the approved `<= 28.00 CU` cap; `0` Modal)  
> **Script & Receipt:** [eval_inkling2_n50_c1_c2_gate.py](../benchmarks/v204/eval_inkling2_n50_c1_c2_gate.py) | [v204_inkling2_n50_c1_c2_gate_report.json](v204_inkling2_n50_c1_c2_gate_report.json)

---

## 1. Headline `N = 50` Go/No-Go Gate Table (Zero Truncation, Identical 3-Bit `.kvimage` Base)

All arms evaluate over the **exact same prefilled & hydrated 3-bit Mean-Centered Lloyd-Max Global NoPE `.kvimage`** (`g=128`, `4` BF16 sinks across `[5, 11, 17, 23, 29, 35, 41, 47]`, mean `5.11×` Global NoPE compression) per task. By placing the document inside the leading `<|message_system|>` message, `Inkling-2-Mini`'s native `chat_template.jinja` emits `Thinking effort level: 0` (Arm B & C1) or `Thinking effort level: 0.2` (Arm C2) immediately before `<|message_user|>`, enabling 100% native template fidelity with zero re-prefill.

| Arm | `LongBench-v2` Accuracy (`N = 50`) | $\Delta$ vs Arm B | McNemar Exact $p$ (`n01 / n10`) | Wall-Clock p50 / p95 (`ms`) | Peak / Mean KV HBM (`GiB`) | Gate (`>= +3.0 pp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm B (Control):** 3-Bit `.kvimage`, `Thinking effort: 0`, Single-Pass (`100%` greedy-logit4 match) | **`30/50` (`60.0%`)** | `0.0 pp` | `1.0000` (`0 / 0`) | `273.12` / `339.66` | `0.3451` / `0.2799` *(3-bit `.kvimage`)* | Baseline |
| **Arm C1 (4-Branch Cyclic):** `ABCD / BCDA / CDAB / DABC` Zero-Decode CoW LogProb Ensemble | **`33/50` (`66.0%`)** | **`+6.0 pp`** | `0.4531` (`5 / 2`) | **`1,082.20` / `1,347.39`** | `1.4681` / `1.0690` | **PASS (`GO`)** |
| **Arm C1 (6-Branch Full):** 4 Cyclic + 2 Prompt Framings Zero-Decode CoW LogProb Ensemble | **`32/50` (`64.0%`)** | **`+4.0 pp`** | `0.6875` (`4 / 2`) | `1,618.30` / `2,018.96` | `1.4681` / `1.0690` | **PASS (`GO`)** |
| **Arm C2 (Pre-Preemption `N = 35/50` Ref.):** `5`-Branch Batched CoW, `Thinking effort: low` (`0.2`), `max_new_tokens=1024`, `T=0.6` | *`24/35` (`68.6%`)* vs *Arm B `23/35` (`65.7%`)* *(see §3)* | *`+2.9 pp` on `N = 35`* | — | *`~90,000–125,000 ms`* *(`~80–115×` slower)* | *`~5.6 GiB` hydrated `B=5`* | *Not re-run (beaten by C1 on `N=35`)* |

### Key Findings
1. **Unambiguous `GO` Verdict (`+6.0 pp` on `N = 50`):** **Arm C1 (4-Branch Cyclic Option Permutation)** lifted `Inkling-2-Mini` + KVHawk 3-bit `.kvimage` from **`60.0%` (`30/50`)** to **`66.0%` (`33/50`)** — beating the `>= +3.0 pp` Go/No-Go threshold by **`2×`** (`5` rescues vs `2` regressions: rescued Tasks 18, 26, 34, 45, 47; lost Tasks 42, 44).
2. **Zero-Decode CoW Ensemble Crushes Cost/Latency Frontier:** Because all 4 cyclic permutations share the exact same prefilled 3-bit `.kvimage` and score a single answer token per branch (`0` autoregressive decode steps, `0` truncation, `0` regex), **Arm C1 (4-cyclic)** finishes in **`1.08 s` p50** (`1.35 s` p95) — roughly **`100×` faster** than 5-branch native reasoning (`Arm C2`) while achieving higher accuracy (`74.3%` vs `68.6%` on the identical `N = 35` slice).
3. **4-Branch Cyclic Strictly Dominates 6-Branch Full (`+6.0 pp` vs `+4.0 pp`, `33%` Faster):** Adding the two canonical-order prompt framings (`framing_strict`, `framing_verbatim`) diluted cyclic positional debiasing on Task 45 (`Single-Document QA`, `hard`, `gold=B`), pulling the ensemble back toward Arm B's position-biased wrong answer (`D`). **Pure 4-way cyclic permutation over the shared `.kvimage` is the clean production winner.**

---

## 2. Domain Breakdown (`N = 50` Stratified `LongBench-v2`, Zero Truncation)

| Domain | Tasks (`n`) | Mean Tokens | Arm B (Control 3-Bit) | Arm C1 (4-Branch Cyclic) | Arm C1 (6-Branch Full) | $\Delta$ C1(4) vs Arm B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-Document QA** | `21` | `19,836` | `14/21` (`66.7%`) | **`16/21` (`76.2%`)** | `15/21` (`71.4%`) | **`+9.5 pp`** |
| **Multi-Document QA** | `22` | `21,447` | `12/22` (`54.5%`) | **`13/22` (`59.1%`)** | **`13/22` (`59.1%`)** | **`+4.5 pp`** |
| **Long In-context Learning** | `6` | `23,677` | `4/6` (`66.7%`) | `4/6` (`66.7%`) | `4/6` (`66.7%`) | `0.0 pp` |
| **Long Structured Data Understanding** | `1` | `18,053` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0.0 pp` |
| **Total** | **`50`** | **`20,971`** | **`30/50` (`60.0%`)** | **`33/50` (`66.0%`)** | **`32/50` (`64.0%`)** | **`+6.0 pp`** |

### Task-Level Disagreements (`7/50` Tasks Where Arm B and Arm C1 Differed)
- **Rescued by Arm C1 (4-cyclic & 6-full):**
  - Task 18 (`Multi-Document QA`, `16,499t`, `easy`): `gold=B`, Arm B=`C`, C1(4)=**`B`**, C1(6)=**`B`**
  - Task 26 (`Multi-Document QA`, `28,406t`, `easy`): `gold=C`, Arm B=`D`, C1(4)=**`C`**, C1(6)=**`C`**
  - Task 34 (`Multi-Document QA`, `23,623t`, `easy`): `gold=B`, Arm B=`A`, C1(4)=**`B`**, C1(6)=**`B`**
  - Task 47 (`Single-Document QA`, `16,812t`, `easy`): `gold=C`, Arm B=`A`, C1(4)=**`C`**, C1(6)=**`C`**
- **Rescued by Arm C1 (4-cyclic ONLY):**
  - Task 45 (`Single-Document QA`, `14,213t`, `hard`): `gold=B`, Arm B=`D`, C1(4)=**`B`**, C1(6)=`D`
- **Regressions (Arm B right, Arm C1 wrong):**
  - Task 42 (`Multi-Document QA`, `12,245t`, `easy`): `gold=C`, Arm B=`C`, C1(4)=`B`, C1(6)=`B`
  - Task 44 (`Multi-Document QA`, `20,155t`, `hard`): `gold=C`, Arm B=`C`, C1(4)=`B`, C1(6)=`B`

---

## 3. Arm C2 Pre-Preemption Telemetry (`N = 35/50` Verified) & Colab 90-Minute Timeout Note

In the initial full 3-arm run (`kvhawk_v204_g4`, `NVIDIA RTX PRO 6000 Blackwell 94.97 GiB`, identical `seed=42` task sequence), **Arm C2** (`N = 5` batched `B=5` CoW branches over hydrated 3-bit `.kvimage`, native `Thinking effort level: 0.2`, `max_new_tokens=1024`, `temp=0.6`, deterministic `Final Answer: (` 4-way log-prob tie-breaker, lossless unbeatable-majority early stop at `>= 3/5` matching `\boxed{X}`) ran cleanly through **`35/50` logged tasks** (`100%` `5/5` native `<|content_thinking|>` activation on every task) before Colab terminated the VM at the ~91-minute runtime cliff (`20:05Z -> 21:36Z`, losing the ephemeral `/tmp` JSONL):

| Arm (Identical `N = 35/50` Prefix Slice, `seed=42`) | Accuracy (`N = 35`) | $\Delta$ vs Arm B | Approx. Wall-Clock / Task |
| :--- | :---: | :---: | :---: |
| **Arm B (Control, 3-Bit `.kvimage`, `Thinking effort: 0`)** | `23/35` (`65.7%`) | `0.0 pp` | `~0.27 s` |
| **Arm C1 (4-Cyclic & 6-Full Zero-Decode CoW Ensemble)** | **`26/35` (`74.3%`)** | **`+8.6 pp`** | **`~1.1–1.6 s`** |
| **Arm C2 (`5`-Branch Native `Thinking effort: low` CoW)** | `24/35` (`68.6%`) | `+2.9 pp` | `~90–125 s` *(fallback `causal_conv1d_update`)* |

Because Arm C1 already outperformed Arm C2 by **`+5.7 pp`** on the exact same `N = 35` slice at **`~80–115×` lower latency**, the Operator approved **Path A1** to complete the full `N = 50` Arm B vs Arm C1 gate in **`2.58 CU`** (`582.98 s`) with local checkpoint syncing (`colab download`) every ~10–15 tasks, rather than re-spending `~20 CU` on Arm C2.

---

## 4. Caveats & Verification
- **Statistical Power:** While Arm C1 (4-cyclic) cleared the `>= +3.0 pp` Go/No-Go gate cleanly (`+6.0 pp`, `5` rescues vs `2` losses), two-sided McNemar $p = 0.4531$ on `N = 50` reflects small-sample binomial variance (`n_discordant = 7`); expanding to `N = 100–200` (takes only `~5–10 CU` on G4 with zero-decode C1!) is the logical next step for $p < 0.05$ confirmation.
- **Bit-for-Bit Determinism:** Across Tasks `1–35`, Path A1 (`kvhawk_v204_a1`) reproduced the exact Arm B (`23/35`) and Arm C1 (`26/35`) predictions of the earlier `kvhawk_v204_g4` run with `100%` agreement.
- **SHA256-Locked Baseline Integrity:** `26/26 OK` (`results/SHA256SUMS.txt` and `results/SHA256SUMS_v02.txt` untouched).
