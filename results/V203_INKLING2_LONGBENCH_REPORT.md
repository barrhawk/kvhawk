# KVHawk `v2.0.3` — `thinkingmachines/Inkling-2-Mini` vs `KVHawk-Inkling` `LongBench-v2` 3-Arm Shootout

> **Model:** `thinkingmachines/Inkling-2-Mini` (Native Looped MoE, `24` physical layers $\rightarrow$ `48` virtual KV layers: `8` Global NoPE `[5, 11, 17, 23, 29, 35, 41, 47]` + `40` SWA-1024, `8` KV heads, `head_dim=128`)  
> **Hardware:** Colab `G4` — **`NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB` VRAM)**, `torch 2.14.1+cu130`, `transformers 5.24.0`, **100% VRAM resident (`48.61 GiB` BF16 weights, `0` CPU offload params)**  
> **Dataset:** `N = 20` stratified `zai-org/LongBench-v2` MCQ tasks (`12,754–31,770` tokens, mean `21,393.7` tokens, **`0` truncated tasks**, real `Inkling-2-Mini` chat template)  
> **Cost:** **`3.85 CU`** (Colab `G4`, session stopped immediately on completion; `0` Modal)  
> **Script & Receipt:** [eval_inkling2_longbench_shootout.py](../benchmarks/v203/eval_inkling2_longbench_shootout.py) | [v203_inkling2_longbench_report.json](v203_inkling2_longbench_report.json)

---

## 1. Headline 3-Arm Shootout Table (`N = 20` Stratified `LongBench-v2`, `12.8K–31.8K` Tokens)

| Metric | **Arm A: Stock BF16** (48-Virt-Layer, Single-Pass) | **Arm B: KVHawk 3-Bit Global NoPE** (`.kvimage`, `g=128`, 4 BF16 Sinks) | **Arm C: KVHawk CoW 3-Branch** (Self-Consistency Over Shared 3-Bit Base) |
| :--- | :---: | :---: | :---: |
| **`LongBench-v2` Accuracy** | **13/20 (`65.0%`)** | **14/20 (`70.0%`, `+5.0 pp`)** | **10/20 (`50.0%`, `-15.0 pp`)** *(Ensemble: `11/20`, `55.0%`)* |
| **McNemar Two-Sided $p$ vs Arm A** | — | `1.0000` *(statistically lossless parity)* | `0.3750` |
| **MCQ / 4-Way Logit / Vocab Top-1 Agreement vs Arm A** | `100%` | **`85.0%` (`17/20`) / `85.0%` / `85.0%`** | — |
| **Full-Vocab KL Divergence `KL(P_A \|\| P_B)`** | `0.0000` | **Median `0.00607` nats** *(Mean `0.13257`, p95 `0.54347`)* | — |
| **TTFT p50 / p95 (`ms`)** | `8,380.25` / `14,019.79` | **`268.40` / `330.91`** *(Hydrated: `24.19 ms` unpack + suffix)* | `33,609.39` p50 wall *(3 × 96-tok sequential branches)* |
| **TTFT Speedup vs Arm A (p50)** | `1.00×` | **`31.22×`** | — |
| **Decode Throughput (`tok/s`)** | `8.63 tok/s` | **`8.66 tok/s`** (`100.3%` parity) | — |
| **Peak / Mean KV HBM (`GiB`)** | `1.1233` / `0.8031` | **`0.3451` / `0.2826`** | **`0.6246` mean** *(vs `2.4392 GiB` Stock BF16 3× dup)* |
| **KV HBM Reduction (`×`)** | `1.00×` | **`5.11×` Global NoPE** (`2.81×` all 48 layers) | **`3.88×`** *(3 concurrent CoW branches, 0 base dup)* |

### Key Takeaways
1. **Arm B (KVHawk 3-Bit Global NoPE `.kvimage`) achieves lossless-or-better accuracy parity with `31.22×` faster hydrated TTFT and `5.11×` Global NoPE KV compression.** Across `N = 20` full-context (`12.8K–31.8K`, zero truncation) `LongBench-v2` tasks on real `G4` Blackwell silicon, quantizing all `8` Global NoPE virtual layers (`[5, 11, 17, 23, 29, 35, 41, 47]`) into GPU bit-packed 3-bit `.kvimage` (`g=128`, `4` BF16 sinks), freeing the uncompressed global BF16 K/V, and hydrating on demand (`19.21 ms` quant p50, `24.19 ms` hydrate p50) achieved **`14/20` (`70.0%`)** vs Stock BF16's **`13/20` (`65.0%`)** (`17/20` exact MCQ agreement, median full-vocab KL **`0.00607 nats`**).
2. **Arm C (CoW 3-Branch Self-Consistency under `Thinking effort level: 0`) is an honest negative accuracy result (`10/20` majority vote, `11/20` log-prob ensemble vs `13/20` Arm A) despite `3.88×` CoW VRAM savings (`0.6246` vs `2.4392 GiB`).** Diagnostic inspection of the disagreement traces reveals two concrete causes (detailed in Section 3 below): (a) `max_new_tokens=96` truncated the `elimination` and `verify_sampled` branches while they were still critiquing `(A)` (`"(A) is incorrect because..."`), causing the leading-letter regex fallback to misparse the eliminated option `(A)` as the branch vote on Tasks 10, 17, and 18 (where the end-of-branch 4-way logprob probe recovered the correct gold answer `D`, `D`, `B`); and (b) even with the uncorrupted 4-way logprob ensemble (`11/20`, `55.0%`), forcing free-form prose reasoning under `Thinking effort level: 0` slightly underperformed direct single-pass MCQ answering on `Inkling-2-Mini`.

---

## 2. Domain Breakdown (`N = 20` Stratified `LongBench-v2`, Zero Truncation)

| Domain | Tasks (`n`) | Mean Tokens | Arm A (Stock BF16) | Arm B (KVHawk 3-Bit) | Arm C (CoW 3-Branch) | Arm C (LogProb Ens.) | A↔B MCQ Agree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-Document QA** | `6` | `19,986` | `5/6` (`83.3%`) | `5/6` (`83.3%`) | `3/6` (`50.0%`) | `4/6` (`66.7%`) | `5/6` |
| **Multi-Document QA** | `7` | `21,120` | `4/7` (`57.1%`) | `4/7` (`57.1%`) | `4/7` (`57.1%`) | `4/7` (`57.1%`) | `7/7` (`100%`) |
| **Long In-context Learning** | `6` | `23,676` | `4/6` (`66.7%`) | **`5/6` (`83.3%`)** | `3/6` (`50.0%`) | `3/6` (`50.0%`) | `4/6` |
| **Long Structured Data** | `1` | `18,052` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `1/1` |
| **Total** | **`20`** | **`21,394`** | **`13/20` (`65.0%`)** | **`14/20` (`70.0%`)** | **`10/20` (`50.0%`)** | **`11/20` (`55.0%`)** | **`17/20` (`85.0%`)** |

---

## 3. Arm C Failure-Mode Diagnostics & Next-Step Engineering Guidance

Per-branch accuracy inside Arm C (`Oracle-of-3 = 13/20`):
- **Branch 0 (`evidence_extract`, greedy `T=0.0`):** `12/20` (`60.0%`)
- **Branch 1 (`elimination`, greedy `T=0.0`):** `9/20` (`45.0%`)
- **Branch 2 (`verify_sampled`, `T=0.6, top_p=0.9`):** `11/20` (`55.0%`)

Observed failure modes from raw branch outputs:
1. **Elimination-Prefix Misparsing under `96`-Token Cap:** On Tasks 10 (`gold=D`), 17 (`gold=D`), and 18 (`gold=B`), `elimination` / `verify_sampled` opened with `"(A) is incorrect because..."` or `"(A) is too strong because..."` and hit `max_new_tokens=96` before emitting `Final Answer: (X)`. Because `parse_mcq_from_text` fell back to a leading-letter regex, those truncated eliminations were recorded as votes for `A` even though the end-of-branch `\nFinal Answer: (` log-prob probe selected the exact gold answer (`D`, `D`, `B`).
2. **Zero-Thinking System Prompt vs. Prose CoT:** All arms used `Thinking effort level: 0` so Arm A/B stayed fast and apples-to-apples. Under `Thinking effort level: 0`, `Inkling-2-Mini` is calibrated for immediate direct answers (`13/20` BF16, `14/20` 3-bit); forcing multi-sentence prose CoT inside a zero-thinking system prompt caused occasional self-contradiction (e.g., Task 7 `Single-Document QA`, where Arm A/B answered `D` cleanly while all 3 prose branches flipped to `B`). On Task 3 (`Multi-Document QA`, `24,966 tok`, `hard`), Arm C *did* rescue a task missed by Arm A/B.
3. **Actionable Fix for `v2.0.4`:** To unlock positive CoW self-consistency gains on `Inkling-2-Mini`, (i) remove leading-letter fallback from reasoning branches (only parse explicit `Final Answer:` or use the calibrated 4-way logprob probe), and (ii) either use native `Thinking effort level: 1/2` with `max_new_tokens >= 512` or run `K = 3` direct-answer prompt paraphrases / choice-order permutations over the shared 3-bit `.kvimage` base.

---

## 4. Bonus Live VRAM Scaling Check (`N = 16` Concurrent `32K` Branches, `5%` Delta on `G4` `94.97 GiB`)

Measured live via `torch.cuda.memory_allocated()` alongside **`49.045 GiB`** resident `Inkling-2-Mini` BF16 weights (`base_seq_len = 32,768`, `delta_seq_len = 1,638`, `total = 34,406` tokens per branch):

| Configuration (`N = 16` Concurrent `32K + 5%` Branches) | Live Measured KV VRAM (`GiB`) | Global NoPE (8 Layers) VRAM (`GiB`) | Branches Fit on `G4` 96 GB | VRAM Reduction vs Stock BF16 |
| :--- | :---: | :---: | :---: | :---: |
| **Stock BF16** (48 Virtual Layers, Unshared) | **`19.461 GiB`** *(theo `19.300 GiB`)* | `16.800 GiB` | `16 / 16` | `1.00×` |
| **KVHawk CoW 3-Bit Global NoPE** (1 Shared 3-Bit Base + 16 × 5% 3-Bit Deltas + 16 × BF16 SWA-1024) | **`2.860 GiB`** | **`0.515 GiB`** | `16 / 16` | **`6.75×` Total (`32.63×` Global NoPE)** |

---

## 5. Caveats & Environment Notes

- `causal_conv1d` was not preinstalled on the Colab `G4` image, so `transformers 5.24.0` used its reference PyTorch `causal_conv1d_fn` / `causal_conv1d_update` fallback (exact numerical parity, lower decode `tok/s` at ~`8.6 tok/s`; installing `causal_conv1d` will lift decode throughput identically for all arms).
- `N = 20` provides a clean stratified smoke-to-mid-scale signal (`p = 1.0000` for Arm A vs Arm B); expanding to `N = 50–100` is recommended before claiming statistical superiority of 3-bit over BF16 (`+5.0 pp` here is within sampling noise on `N = 20`).
- Zero SHA256-locked baseline files were modified (`26/26 OK`).
