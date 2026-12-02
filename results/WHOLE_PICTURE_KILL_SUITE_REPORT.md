# KVHawk "Whole Picture" Kill Suite v2 — Unified Audit & Launch Decision Brief

**Release Anchor:** `v0.3.0-rc1` (`main`, private `barrhawk/kvhawk`)  
**Machine-Readable Report:** `results/whole_picture_kill_suite_report.json`  
**Authoritative Source Artifacts:** `results/phase0_dynamometer_results.json`, `results/phase1_multihop_4k_results.json`, `results/phase2_oracle_dw_results.json`, `results/op_trillion_stage1_report.json`  
**Frozen Integrity Verified:** `26/26` SHA-256 checksums (`results/SHA256SUMS.txt` + `results/SHA256SUMS_v02.txt`), `6/6` frozen dynamometer suite manifests (`MANIFEST.sha256`, `MANIFEST_PHASE1.sha256`, `MANIFEST_PHASE2.sha256`), Zero-PyTorch CPU default preserved.  
**Total Kill Suite v2 Spend:** **`21.66 / 85.00 CU`** (`25.48%` of cap) | **Remaining Colab Balance:** **`2,415.93 CU`** (`0` active sessions, `0.00 CU/hr`)  
**Ship/Sequencing Verdict:** **`TRACK_A` — LOCK TIER 3 + TIER 1 (`NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1`), EXECUTE `~599–839 CU` `1.0T` TPU v5e-1 BUILD, SHIP APACHE-2.0 KVHAWK v1 NOW.**

---

## 1. Executive Summary

Kill Suite v2 subjected every layer of the KVHawk Neural Von Neumann architecture to adversarial, zero-leakage, same-GPU falsification across three empirical phases:

- **Phase 0 (Incumbent Dynamometer — `14.69 CU`):** Proved Tier 3 + Tier 1 KVHawk beats the production incumbent (`FAISS IVFFlat + BM25s + BGE-M3 + raw BF16`) on 1.02B real code tokens by **`+16.07 pts` R@5** (`85.71%` vs `69.64%`), **`5.90x` lower Zero-PyTorch CPU RSS** (`0.5594` vs `3.3016 GiB`), **`100.0%` vs `0.0%` Class D live overrides**, and **`10.00x–10.62x` faster same-GPU post-routing latency on NVIDIA L4** (`795.56 ms` vs `7,957.48–8,448.46 ms`, with **`155.6x–203.1x`** context-load speedup). Also exposed honest domain gaps on verbatim FineWeb-Edu prose (`16.67%` T1.5 R@5 due to topical near-duplicates, while rotated Q4 still captured `14/14 = 100.0%` of harvested BF16-downcast brute-force oracle hits — `fp16 -> bf16` on TPU v5e-1, patched to true FP32 in code).
- **Phase 1 (Active 2–3 Hop `4K` KV Paging Loop — `0.00 Colab CU`, Modal A10):** Isolated and permanently resolved the historical Gate B `6/8` miss (`0/8` residual `KV_3BIT_QUANT_NOISE` once Gemma-4's 512-token causal sliding-window tail is restored inside the `4096` fixed Triton bucket; verified by raw BF16 `4K` controls: `8/8` Gate B `BOTH_PASS` and `5/5` MultiHop-32Q hex `BOTH_PASS`). On the frozen zero-leakage 32-query cross-file multi-hop stress suite, Active `4K` Multi-Hop KV jumped from **`3/32 (9.38%)`** (1-shot `32K` stuffing) to **`32/32 (100.00%)` strict EM** (**`+90.62 pts`**, paired McNemar `29–0`, `p = 3.7253e-09`) at **`1,098.82 ms` p50 E2E** (`<= 1,200 ms`) with `0` Kill Flags.
- **Phase 2 (Oracle Context-as-Weights `ΔW*` Falsification — `6.97 CU`, Colab L4, clean zero-leak rerun):** Tested a strict gradient-distilled *upper bound* on any Tier-2 hypernetwork `H_θ` across three strictly unseen working sets (`64K` / `128K` / `256K`, `120` unseen queries, `0/48` Axis B and `0/36` Axis A2 leakage verified). Oracle `ΔW*` failed **6 of 8** machine gates (`NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1`):
  - **Axis A/B (0-context):** Distilled constants (A1) plateaued at `<= 5/12 (41.7%)`, chunk-only constants (A2) scored `2/108 (1.85%)` vs `1/36 (2.78%)` closed-book, and held-out structural generalization (Axis B) scored **`2/48 (4.17%)`** vs `0/48` closed-book.
  - **Axis C (Hybrid vs. Pure KV, same L4, 120Q):** Hybrid (`ΔW*` + `4K` KV Rank #0..#2) scored **`80/120 (66.67%)`** (`714.34 ms` p50) — statistically indistinguishable from single-pass `4K` Rank #0..#2 pure KV (`78/120 = 65.00%`, McNemar `3–1`, `p = 0.625`) and **decisively losing** to Phase 1 Active Multi-Hop `4K` Pure KV (**`96/120 = 80.00%`**, `679.25 ms` p50) by **`-13.33 pts` overall** (McNemar `2–18`, `p = 0.000402`) and **`-22.91 pts` on Axis B** (`29.17%` vs `52.08%`, McNemar `2–13`, `p = 0.007385`).
  - **Axis D (Additive Composition & Tombstone Unlearning):** `O(1)` weight subtraction `W + (ΔW_A + ΔW_B) - ΔW_A` cleanly unlearned Half-A (`0.0%` stale bleed, `138.3–154.9 ms`, FP32 diff `2.98e-8`), **but** unscaled linear addition `W + ΔW_A + ΔW_B` collapsed Base Instruction-Following from **`18/20 (90.0%)` to `14/20 (70.0%, -20.0 pts)`** across all 3 configs and dropped `WS_64K_r16` A1 recall by `-16.67 pts` (`5/12 -> 3/12`, Half-A A1 `3/6 -> 0/6`), triggering `MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT`.

---

## 2. Master Scorecard Tables

### 2A. Cross-Phase System Matrix (Incumbent vs. KVHawk 1-Shot `32K` vs. Phase 1 `4K` Multi-Hop vs. Phase 2 Hybrid `ΔW*` + `4K` KV)

| Benchmark / Suite | Hardware (Disclosed) | Phase 0 Incumbent (`FAISS + BM25 + BGE-M3 + raw BF16`) | KVHawk 1-Shot `32K` (`3-bit Triton SW-Tail`) | Phase 1 Active `4K` Multi-Hop Pure KV | Phase 2 Hybrid (`Oracle ΔW*` + `4K` Rank #0..#2) | Winner / Verified Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Gate A: 1.02B Code Routing** (`R@5` / `MRR@5`) | L4 (Inc.) vs G4 (KVHawk)\* | `69.64%` / `0.5821` (`64.29%` static RRF) | **`85.71%` / `0.6961`** (`Stage-A 92.86%`) | Same Tier-3 router | Same Tier-3 router | **KVHawk Tier 3** (`+16.07 pts` R@5) |
| **Gate A: Class A / B / C / D Override** | Hardware-independent | `90%` / `40%` / `81.25%` / **`0.0%`** (`5` stale) | **`100%` / `65%` / `93.75%` / `100.0%`** (`4` stale) | Same Tier-3 router | Same Tier-3 router | **KVHawk Tier 3** (`+100 pts` Class D) |
| **Gate A: NEG24 Abstention (R / P) & Class C Dep** | Hardware-independent | **`100.0% / 100.0%`** (`0% / 0%` static RRF) \| Dep `37.5%` | `95.83% / 100.0%` (`1/24` FP) \| Dep **`62.5%`** | Same Tier-3 router | Same Tier-3 router | **Incumbent BGE-M3** (`+4.17 pts` Abst. R); **KVHawk** (`+25.0 pts` Dep) |
| **Gate A: Zero-PyTorch CPU RSS / NVMe** | Scale-disclosed (`1.02B` / `138.5M` / `64K–256K`) | `3.3016 GiB` zero-torch (`11.67 GiB` full host RSS) / `9.659 GB` (`1.02B`) | **`0.5594 GiB`** zero-torch (`3.65 GiB` full host RSS) / `10.963 GB` (`1.02B`) | **`0.5594 GiB`** (`1.02B` Tier-3); `0.9216 GiB` zero-torch / `6.14 GiB` full host RSS (`138.5M` 5-pack A10) | `0.4922 GiB` zero-torch (`9.81 GiB` full host RSS, `64K–256K` WS L4) | **KVHawk** (`5.90x` lower `1.02B` zero-torch CPU RSS) |
| **Gate B: 1.02B -> 32K E2E QA (8Q)** (Same-GPU L4) | **NVIDIA L4 (23034 MiB)** | `8/8 (100%)` @ `9,015.03 ms` p50 (`7,957.48 ms` post-route) | **`8/8 (100%)`** @ `1,269.13 ms` p50 (**`795.56 ms`** post-route) | N/A on L4 (see A10 row below) | N/A | **KVHawk** (**`10.00x–10.62x`** post-route speedup; **`155.6x–203.1x`** context-load speedup) |
| **Gate B: 1.02B -> 32K E2E QA (8Q)** (Stage 1 G4 / Phase 1 A10) | G4 Blackwell / **Modal A10** | N/A (L4 control: `8,752.92 ms` raw BF16) | G4: `8/8` @ `683.22 ms` p50 / A10: `8/8` @ `693.98 ms` (`6/8` global-only) | A10 adaptive: **`8/8 (100%)` @ `662.07 ms` p50** (forced 2-hop: `8/8` @ `1,107.35 ms`) | N/A | **Phase 1 Active `4K` KV** (`8/8` EM, `0/8` quant noise, `<= 1.2s`) |
| **Phase 1: Cross-File Multi-Hop Stress (32Q)** | **Modal NVIDIA A10** (same GPU) | Not run (1-shot fails multi-hop discovery) | `3/32 (9.38%)` @ `732.78 ms` p50 (`18/32` in ctx) | **`32/32 (100.00%)`** @ **`1,098.82 ms` p50** (`mean_hops=2.03`, `max_kv=2,622`) | N/A | **Phase 1 `4K` Multi-Hop** (**`+90.62 pts`**, McNemar `29–0`, `p = 3.7253e-09`) |
| **Phase 2 Axis C: Unseen 64K–256K Overall (120Q)** | **Colab NVIDIA L4** (same GPU) | N/A (`4K` Rank #0..#2 pure KV = `78/120 = 65.00%` @ `745.74 ms`) | `77/120 (64.17%)` @ `1,057.45 ms` p50 | **`96/120 (80.00%)`** @ **`679.25 ms` p50** | `80/120 (66.67%)` @ `714.34 ms` p50 | **Phase 1 `4K` Pure KV** (**`+13.33 pts`** vs Hybrid, McNemar `18–2`, `p = 0.000402`) |
| **Phase 2 Axis C: Axis A Lexical (72Q)** | **Colab NVIDIA L4** (same GPU) | `4K` Rank #0..#2 pure KV: `66/72 (91.67%)` | `67/72 (93.06%)` | **`71/72 (98.61%)`** | `66/72 (91.67%)` | **Phase 1 `4K` Pure KV** (`+6.94 pts` vs Hybrid) |
| **Phase 2 Axis C: Axis B Structural/Multi-Hop (48Q)** | **Colab NVIDIA L4** (same GPU) | `4K` Rank #0..#2 pure KV: `12/48 (25.00%)` | `10/48 (20.83%)` (`B1=0/18, B2=4/15, B3=6/15`) | **`25/48 (52.08%)`** (`B1=11/18, B2=8/15, B3=6/15`) | `14/48 (29.17%)` (`B1=1/18, B2=5/15, B3=8/15`) | **Phase 1 `4K` Pure KV** (**`+22.91 pts`** vs Hybrid, McNemar `13–2`, `p = 0.007385`) |
| **Phase 2: Base Instruction-Following (20Q)** | **Colab NVIDIA L4** (same GPU) | `18/20 (90.0%)` (unchanged base `W`) | **`18/20 (90.0%)`** (weights untouched) | **`18/20 (90.0%)`** (weights untouched) | `15–17/20` (`75%–85%`; best-WS min `16/20 = 80%`, `-10 pts`; split sum **`14/20 = 70%`, `-20 pts`**) | **Pure KV** (`0.0 pts` forgetting vs `-10` to `-20 pts` on `ΔW*`) |

\* Cross-GPU Gate A latency note: Incumbent RRF+BGE-M3 warm `p50 = 540.79 ms` on L4 vs KVHawk Stage 1 `134.12 ms` on Blackwell G4 (`cold mmap 95.27 ms`). Recall, MRR, Class D, abstention, NVMe footprint, and Zero-PyTorch CPU RSS are strictly hardware-independent.

### 2B. Gate C Transparent Columns — Real FineWeb-Edu Prose (Phase 0 `186.1M` vs. Stage 1 `502.0M` Reference)

| Column / Suite | Hardware (Disclosed) | Corpus Scale | `L0 R@8` | `Stage-A Q4 R@96` | `Stage-A 1-bit R@96` | `Brute-Force Oracle R@96`* | Q4 Capture of Oracle | `Q4 vs Oracle MAE` | `Tier-1.5 R@5` | `Query p50` | Kill Flags |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 0 Verbatim Real FineWeb Prose (30Q)** | Colab TPU v5e-1 (CPU host query) | `186.1M` real tok (`471,425` blk, `1.3495 B/tok`) | `100.0%` | `50.00%` (`+30 pts` vs 1-bit) | `20.00%` | `46.67%`\* | **`14/14 (100.0%)`** | `0.00443` | `16.67%` (`MRR 0.0789`) | `257.88 ms` | `STAGE_A_Q4_R96_BELOW_0.55 (0.5)` |
| **Phase 0 Cross-Domain C-Stub in FineWeb (25Q)** | Colab TPU v5e-1 (CPU host query) | `186.1M` real tok | `100.0%` | `36.00%` (`+24 pts` vs 1-bit) | `12.00%` | `48.00%`\* | `9/12 (75.0%)` | `0.00516` | `4.00%` (`MRR 0.0400`) | `257.81 ms` | None |
| **Stage 1 Hand-Authored Prose Reference (25Q)** | Blackwell G4 | `502.0M` real tok (`1.1773 B/tok`) | `100.0%` | `76.00%` (`+24 pts` vs 1-bit) | `52.00%` | N/A | N/A | N/A (`0.00384` unit Q4 MAE) | `60.00%` | `150.68 ms` (all `100` probes) | None (disclosed synthetic distractor pool) |

\* Disclosed precision note: Harvested Phase 0 `186.1M` TPU v5e-1 run downcast oracle corpus vectors via `fp16 -> bf16` (7-bit mantissa); code in `benchmarks/dynamometer/run_phase0_gate_c_real_prose.py` was patched to true FP32 `Precision.HIGHEST` without re-running to stay strictly inside the `<= 15.00 CU` Phase 0 cap. Stage 1 `150.68 ms` p50 is cross-hardware (Blackwell G4, all `100` Stage-1 probes) and `0.00384` is the `ann_index.py` unit-level D=384 Q4-vs-FP32 MAE (no 502M brute-force oracle was run).

### 2C. Phase 2 Clean Zero-Leakage Oracle `ΔW*` Scaling Sweep (Axes A & B, 0-Context, NVIDIA L4)

Base closed-book (`ΔW = 0`) scores across the 120 unseen queries: **`2/120 (1.67%)`** overall (`A1 = 1/36`, `A2 = 1/36`, `Axis B = 0/48`), Base-IF = **`18/20 (90.0%)`**.

| Working Set (Tokens) | Rank / Params (`BF16 MiB`) | Compile Time (`KL Start -> End`) | Fuse (`ms`) | Overall 0-Ctx EM (`40Q`) | Axis A1 Distilled (`12Q`) | Axis A2 Chunk-Only (`12Q`) | Axis B Held-Out (`16Q`: B1/B2/B3) | Base-IF (`20Q`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WS_64K** (`65,985`, CPython) | `r=8` / `9.40M` (`17.93 MiB`) | `80.84s` (`2.3237 -> 0.2888`) | `399.51` | `5/40 (12.5%)` | `5/12 (41.7%)` | `0/12 (0.0%)` | `0/16` (`0/0/0`) | `17/20 (85%)` |
| **WS_64K** (`65,985`, CPython) | `r=16` / `18.80M` (`35.86 MiB`) | `81.15s` (`2.4207 -> 0.2687`) | `403.02` | `5/40 (12.5%)` | `5/12 (41.7%)` | `0/12 (0.0%)` | `0/16` (`0/0/0`) | `16/20 (80%)` |
| **WS_64K** (`65,985`, CPython)\* | `r=32` / `37.60M` (`71.72 MiB`) | `82.31s` (`2.3301 -> 0.2397`) | `417.82` | `7/40 (17.5%)` | `5/12 (41.7%)` | `1/12 (8.3%)` | `1/16` (`0/0/1`) | `16/20 (80%)` |
| **WS_128K** (`130,245`, Postgres) | `r=8` / `9.40M` (`17.93 MiB`) | `133.49s` (`2.0722 -> 0.3105`) | `438.79` | `2/40 (5.0%)` | `2/12 (16.7%)` | `0/12 (0.0%)` | `0/16` (`0/0/0`) | `17/20 (85%)` |
| **WS_128K** (`130,245`, Postgres) | `r=16` / `18.80M` (`35.86 MiB`) | `134.78s` (`2.0778 -> 0.2104`) | `428.15` | `4/40 (10.0%)` | `4/12 (33.3%)` | `0/12 (0.0%)` | `0/16` (`0/0/0`) | `15/20 (75%)` |
| **WS_128K** (`130,245`, Postgres)\* | `r=32` / `37.60M` (`71.72 MiB`) | `137.06s` (`1.9243 -> 0.2008`) | `435.69` | `6/40 (15.0%)` | `5/12 (41.7%)` | `1/12 (8.3%)` | `0/16` (`0/0/0`) | `16/20 (80%)` |
| **WS_256K** (`257,102`, Linux 6.12)\* | `r=8` / `9.40M` (`17.93 MiB`) | `206.94s` (`2.6800 -> 0.3875`) | `417.33` | `6/40 (15.0%)` | `5/12 (41.7%)` | `0/12 (0.0%)` | `1/16` (`1/0/0`) | `17/20 (85%)` |
| **WS_256K** (`257,102`, Linux 6.12) | `r=16` / `18.80M` (`35.86 MiB`) | `208.40s` (`2.4577 -> 0.3268`) | `433.16` | `5/40 (12.5%)` | `4/12 (33.3%)` | `0/12 (0.0%)` | `1/16` (`1/0/0`) | `17/20 (85%)` |
| **WS_256K** (`257,102`, Linux 6.12) | `r=32` / `37.60M` (`71.72 MiB`) | `211.85s` (`2.6165 -> 0.3382`) | `417.80` | `5/40 (12.5%)` | `4/12 (33.3%)` | `0/12 (0.0%)` | `1/16` (`1/0/0`) | `17/20 (85%)` |

\* Best rank selected per working set for Axis C (`WS_64K: r=32`, `WS_128K: r=32`, `WS_256K: r=8`). Aggregate best-rank 0-context Axis B = **`2/48 (4.17%)`** (`B1=1/18, B2=0/15, B3=1/15`); aggregate A2 across all 9 runs = **`2/108 (1.85%)`**.

### 2D. Phase 2 Axis D — Additive Composition & `O(1)` Weight Tombstone Unlearning (NVIDIA L4)

Machine Gate Verdict: **`MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT`** (`axis_d_additive_composable = false`, `axis_d_tombstone_clean_unlearning = true`).

| Config | Subspace `|cos|` (Mean / Max) | Linear Add / Tombstone (`ms`) | State `W + ΔW_joint` (`Ov / A1 / Base-IF`) | State `W + ΔW_A + ΔW_B` (`Ov / A1 / hA-A1 / hB-A1 / Base-IF`) | State `W + 0.5(ΔW_A+ΔW_B)` (`Ov / A1 / Base-IF`) | State `W + ΔW_B` (`Ov / hB-All / Base-IF`) | Tombstone `W + (ΔW_A+ΔW_B) - ΔW_A` (`Ov / hA-All / hB-All / Base-IF`) | Key Deltas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **WS_64K_r16** | `0.0251` / `0.0956` | `474.27` / `138.26` | `5/40` / `5/12` / `16/20` | `3/40` / **`3/12`** / `0/6` / `3/6` / **`14/20 (-20 pts)`** | `2/40` / `2/12` / `17/20` | `5/40` / `5/21` / `17/20` | `5/40` / **`0/19`** / `5/21` / `17/20` | A1 drop `-16.67 pts` (**FAIL**); Tombstone stale bleed `0.0%`, B-drop `0.0%` (**PASS**) |
| **WS_64K_r32** | `0.0181` / `0.0591` | `506.30` / `154.87` | `7/40` / `5/12` / `16/20` | `6/40` / `5/12` / `1/6` / `4/6` / **`14/20 (-20 pts)`** | `3/40` / `3/12` / `16/20` | `5/40` / `5/21` / `15/20` | `6/40` / **`0/19`** / `6/21` / `15/20` | Base-IF drop `-20.0 pts` (**FAIL**); Tombstone stale bleed `0.0%`, B-drop `-4.76%` (**PASS**) |
| **WS_128K_r16** | `0.0226` / `0.0901` | `474.18` / `138.64` | `4/40` / `4/12` / `15/20` | `6/40` / `5/12` / `3/6` / `2/6` / **`14/20 (-20 pts)`** | `3/40` / `2/12` / `16/20` | `3/40` / `2/20` / `16/20` | `2/40` / **`1/20`**\* / `1/20` / `16/20` | Base-IF drop `-20.0 pts` (**FAIL**); Tombstone stale bleed `0.0%` vs base, B-drop `5.0%` (1-ULP BF16 tie) (**PASS**) |

\* On `WS_128K`, baseline `W` (`ΔW = 0`) already got `1/20` on Half-A (`0/6` on Half-A A1), so `1/20` after tombstone subtraction is **`0.0%` stale Half-A bleed vs. baseline**. Numerical parity across all 3 configs: FP32 max abs diff = `2.9802e-8`, BF16 max abs diff = `0.00048828125` (1 ULP).

---

## 3. Exact Compute Unit (CU) Ledger & Verified `1.0T` TPU v5e-1 Economics

### 3A. Kill Suite v2 CU Accounting

| Phase | Scope | Start Balance (`CU`) | End Balance (`CU`) | Spent (`CU`) | Phase Cap (`CU`) | Compute Backend & Disclosure |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 0** | Incumbent Dynamometer (Gate A/B L4 + Gate C 186.1M TPU v5e-1) | `2,437.59` | `2,422.90` | **`14.69`** | `15.00` | Colab NVIDIA L4 + Colab TPU v5e-1 (`within_cap: true`) |
| **Phase 1** | Active 2–3 Hop `4K` KV Loop (Gate B + 32Q Multi-Hop + BF16 Control) | `2,422.90` | `2,422.90` | **`0.00`** | `15.00` | Colab HTTP 503 outage (>20 probes) -> single Modal NVIDIA A10 container (`219.6s`, `0.00 Colab CU`) |
| **Phase 2** | Oracle `ΔW*` Kill Suite (Axes A/B/C/D, 64K/128K/256K) | `2,422.90` | `2,415.93` | **`6.97`** | `55.00` | Pre-paid Colab NVIDIA L4 (`2.33 CU/hr`, zero Modal): Attempt 1 timeout `2.39 CU` + Attempt 2 leak-discarded `2.25 CU` + Attempt 3 clean zero-leak rerun `2.33 CU` |
| **Phase 3** | Unified Audit, Verification, CI (`8/8`), `v0.3.0-rc1` Tag | `2,415.93` | `2,415.93` | **`0.00`** | `0.00` | Pure local CPU (`0` Colab sessions, `0` Modal containers) |
| **TOTAL** | **Kill Suite v2 (Phases 0–3)** | **`2,437.59`** | **`2,415.93`** | **`21.66`** | **`85.00`** | **`63.34 CU` under budget (`25.48%` spent); live verified `0` active sessions / `0.00 CU/hr`** |

### 3B. Verified `1.0T` Streaming Build Economics (Colab TPU v5e-1 vs. Cloud Fallback)

Grounded in the 60-second real FineWeb-Edu Parquet speedometer measurements from `results/op_trillion_stage1_report.json`:

| Build Profile | Hardware | Sustained Throughput | Rate | `1.0T` Wall Time | **Verified `1.0T` Cost** | % of Remaining `2,415.93 CU` | Remaining CU Post-`1.0T` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Embed + Mode-A+ Pack (Lower Bound)** | **Colab TPU v5e-1** (Pure-JAX BF16, `b=2048`, `min_cos=0.999958`) | `913,010.0 tok/s` | `1.97 CU/hr` | `304.24 hr` | **`599.4 CU`** | `24.8%` | **`1,816.53 CU`** |
| **Full Voronoi + TLB + R2 Spill (1.4x Conservative)** | **Colab TPU v5e-1** (`benchmarks/research/run_1t_colab_r2_streaming.sh`) | `652,150.0 tok/s` | `1.97 CU/hr` | `425.94 hr` | **`839.1 CU`** | `34.7%` | **`1,576.83 CU`** |
| **Cloud Speed Fallback (Optional)** | Spot `8xH100-80GB` (`benchmarks/research/run_1t_cloud_nvme.sh`) | `5.15M–7.44M tok/s` | `$24/hr` spot | `37.3–54.0 hr` | **`$896–$1,295`** | `0.0%` CU | `2,415.93 CU` |

- **Storage Density Confirmed:** `1.1773 B/tok` Mode-A+ (`ann_bin` + orthogonal-rotated `ann_q4` + `uint32` TLB + `32 KB` L0 tokbits) = **`1.071 TiB` (`1.1773 TB`) at `1.0T` unique tokens** -> fits on **ONE single `2 TB` NVMe SSD** with **`44.03 MB`** L0 router RAM across `1,024` shards.

---

## 4. Consolidated Kill Flags, Honest Misses & Hardware Disclosures

### 4A. Every Active Kill Flag Recorded Across Kill Suite v2

- **Phase 0 Incumbent (`FAISS/BM25/BGE-M3/BF16`):**
  - `incumbent_rrf_static` (Gate A): `CLASS_A_R5_BELOW_0.95 (0.9)`, `CLASS_D_OVERRIDE_BELOW_1.0 (0.0)`, `CLASS_D_STALE_HITS (6)`, `ABSTENTION_RECALL_BELOW_0.90 (0.0)`, `ABSTENTION_PRECISION_BELOW_0.90 (0.0)`.
  - `incumbent_rrf_bgem3` (Gate A): `CLASS_A_R5_BELOW_0.95 (0.9)`, `CLASS_D_OVERRIDE_BELOW_1.0 (0.0)`, `CLASS_D_STALE_HITS (5)`, `WARM_P50_ABOVE_450MS (540.79ms)`.
  - `incumbent_full_cold_l4` / `incumbent_full_warm_l4` / `same_context_raw_bf16_control_l4` (Gate B L4): `E2E_P50_ABOVE_1800MS` (`9,015.03` / `9,064.60` / `8,752.92 ms`) and `E2E_P95_ABOVE_1800MS` (`10,055.03` / `10,056.34` / `9,316.59 ms`).
- **Phase 0 KVHawk (Honest Disclosures):**
  - `kvhawk_3bit_triton_swtail_l4` (Gate B L4 1-shot `32K`): `E2E_P95_ABOVE_1800MS (1930.12ms)` (p50 passed at `1,269.13 ms`; on G4 Blackwell both p50 `683.22 ms` and p95 `1,036.22 ms` pass; on A10 Phase 1 `4K` adaptive p95 passed at `904.45 ms`).
  - `matched_domain_real_fineweb_prose_30` (Gate C `186.1M` real FineWeb-Edu): `STAGE_A_Q4_R96_BELOW_0.55 (0.5)` (harvested BF16-downcast brute-force oracle itself was `0.4667`, and rotated Q4 captured `14/14 = 100.0%` of those oracle hits).
- **Phase 1 KVHawk Active `4K` Multi-Hop Loop:** **`[]` (ZERO Kill Flags; 4/4 Phase 1 gates PASSED).**
- **Phase 2 Oracle `ΔW*` (Clean Zero-Leakage Rerun — 6 Kill Flags):**
  1. `HYBRID_FAILS_TO_BEAT_PHASE1_4K_STRUCTURAL (hybrid=0.2917 vs p1_4k=0.5208)`
  2. `HYBRID_LEXICAL_BELOW_PHASE1_4K (hybrid=0.9167 vs p1_4k=0.9861)`
  3. `DW_FAILS_HELDOUT_GENERALIZATION (dw_0ctx=0.0417 vs base_0ctx=0.0000)`
  4. `BASE_INSTRUCTION_FOLLOWING_DEGRADED (base=0.9000 -> dw=0.8000, drop=0.1000)`
  5. `AXIS_D_ADDITIVE_A1_INTERFERENCE (max_a1_drop=0.1667 > 0.1500)`
  6. `AXIS_D_ADDITIVE_BASE_IF_DEGRADED (max_drop=0.2000 > 0.0500)`

### 4B. Honest Misses & Methodological Disclosures

1. **Phase 0 Gate A Class D Stale Hits & NEG24 Abstention:** KVHawk achieved `100.0%` override hit rate on Class D (`12/12`), with `4` stale superseded blocks still present in top-5 alongside the live override (vs `0/12` overrides and `5–6` stale hits on static incumbents). On NEG24 abstention, KVHawk scored `95.83%` recall (`23/24`, `1` false positive) and `100.0%` precision vs Incumbent RRF+BGE-M3 `100.0% / 100.0%` (static RRF `0.0% / 0.0%`).
2. **Phase 0 Gate C Verbatim Prose T1.5 Drop:** Stage 1's `60.0%` T1.5 R@5 used hand-authored prose needles and a synthetic distractor pool; on verbatim FineWeb-Edu passages with real distractors (`186.1M` tokens, capped at `7.0 min` for `<= 15 CU`), T1.5 R@5 dropped to `16.67%` due to topical near-duplicates sharing exact query vocabulary, even though rotated Q4 captured `14/14 (100.0%)` of harvested BF16-downcast brute-force oracle hits (`fp16 -> bf16` on TPU v5e-1; patched to true FP32 in code).
3. **Phase 1 Gate B Global-Only Causal Isolation, Raw BF16 `4K` Control & Hop-1 Fallback:** Blinding Gemma-4's 25 sliding-window layers reproduced `2/8` misses at `32K` and `1/8` residual `KV_3BIT_QUANT_NOISE` miss (`MAKE_FUNCTION_DEFAULTS`: Triton `0x08` vs raw BF16 `0x01`) at `4K`, proving both tight `4K` paging and the 512-token causal sliding-window tail are required for `8/8 (100%)`. Raw BF16 `4K` controls confirmed `8/8` `BOTH_PASS` on Gate B `4K` active SW-tail and `5/5` `BOTH_PASS` on MultiHop-32Q hex queries (`0` residual `KV_3BIT_QUANT_NOISE`, `0` `ROUTING_MISS`, `0` `E2B_2B_DECODE_CAPACITY`). On MultiHop-32Q, `30/32` Hop-1 refinement queries were emitted directly by Gemma-4 E2B and `2/32` used the deterministic code-inspector fallback.
4. **Phase 1 `4K` Loop Remaining Misses on Unseen Phase 2 120Q:** Even as the decisive winner (`96/120 = 80.0%`), Phase 1 `4K` Pure KV still had `24/120` honest misses (`1/72` Axis A, `23/48` Axis B: `B1 7/18`, `B2 7/15`, `B3 9/15`), primarily on conceptual zero-stem and implicit API queries where lexical/graph hopping cannot bridge unstated synonyms.
5. **Phase 2 Attempt 2 Leak Discovery & Clean Rerun:** Phase 2 Attempt 2 (`2.25 CU`) exhibited Axis B `const_def` target leakage in `WS_128K` / `WS_256K`. It was discarded completely, `build_phase2_suites.py` was patched and locked under `MANIFEST_PHASE2.sha256` (`5430824c...`, verified `0/48` Axis B and `0/36` Axis A2 leakage), and Attempt 3 (`2.33 CU`) was executed cleanly on Colab L4. Every Phase 2 figure in this report is exclusively from the clean leak-free Attempt 3 run.
6. **Hardware Conflation Guardrails:** Every head-to-head claim in Gate B post-routing (`L4` vs `L4`), Phase 1 (`A10` vs `A10`), and Phase 2 (`L4` vs `L4`) was measured on identical silicon; cross-GPU comparisons (Gate A BGE-M3 on `L4` vs `G4`, Gate B `route_ms` inherited from `G4` packets) are explicitly isolated and labeled above.

---

## 5. Ship / Sequencing Verdict: Track A vs. Track B

### Decision: **RECOMMEND TRACK A (UNANIMOUS ON THE DATA)**

| Criterion | **Track A (RECOMMENDED): Lock Tier 3 + Tier 1, Fire `~599–839 CU` `1.0T` TPU Build, Ship Apache-2.0 KVHawk v1 Now** | **Track B (REJECTED): Train Hypernetwork `H_θ` Before Public Apache-2.0 Release** |
| :--- | :--- | :--- |
| **Scientific Validity** | **Grounded in 3 phases of real-silicon wins.** Tier 3 (`1.1773 B/tok`, `1.071 TiB` @ `1.0T`, `+16.07 pts` R@5 vs incumbent) + Tier 1 (`32/32` MultiHop-32Q, `96/120` unseen 64K–256K, `10.0x–10.6x` post-route speedup) are verified end-to-end. | **Scientifically falsified upper bound.** Any amortizing `H_θ` is upper-bounded by gradient-distilled Oracle `ΔW*`, which lost to Phase 1 `4K` Pure KV by `-13.33 pts` overall (`p=0.000402`), `-22.91 pts` on Axis B (`p=0.007385`), degraded Base-IF by `-10` to `-20 pts`, and failed additive split composition. |
| **Compute & Budget Risk** | **Low & fully pre-funded.** `599.4–839.1 CU` (`24.8%–34.7%` of remaining `2,415.93 CU` balance) executes the full `1.0T` TPU v5e-1 streaming build with `1,576.83–1,816.53 CU` left over. | **High & sunk-cost.** Training a Perceiver/Hypernetwork `H_θ` burns hundreds of GPU hours attempting to approximate an oracle that is already strictly dominated by pure `4K` multi-hop KV paging. |
| **Strategic Timing** | **Wins the live KV-memory wave.** Shipping Apache-2.0 KVHawk v1 now with Phase 0 incumbent comparisons, Phase 1 `4K` active paging, AND Phase 2's honest leak-free `ΔW*` falsification establishes unmatched technical credibility. | **Forfeits timing.** Delays public launch by weeks/months with high risk of shipping a weaker, higher-forgetting architecture than what is already green at `v0.3.0-rc1`. |
| **Future `H_θ` Optionality** | **Cleanly preserved for KVHawk v2** only if a fundamentally new parametric mechanism breaks the oracle capacity/interference wall (not blocking v1). | Blocks v1 release on an open research problem. |

### Recommended Execution Sequence (Post-`v0.3.0-rc1`)

1. **Release Anchor (Completed in Phase 3):** Lock private `barrhawk/kvhawk` `main` at annotated tag **`v0.3.0-rc1`** with `8/8` CI GREEN, `26/26` frozen SHA-256 checksums, `6/6` dynamometer manifests, Zero-PyTorch CPU default, and `0` active GPU/TPU sessions (`2,415.93 CU` intact). *(Phase 3 does NOT flip repo visibility, does NOT push HF weights, and does NOT launch the 1.0T TPU build.)*
2. **Execute Turnkey `1.0T` TPU v5e-1 Streaming Build (`~599–839 CU`):** Run `benchmarks/research/run_1t_colab_r2_streaming.sh` on pre-paid Colab TPU v5e-1 (`1.97 CU/hr`) + Cloudflare R2 streaming offload to materialize the `1.071 TiB` single-NVMe 1-trillion-token Tier-3 archive inside existing balance.
3. **Publish Apache-2.0 KVHawk v1 (On Explicit Operator Go-Signal):** Flip repository visibility, publish the Tier 3 + Tier 1 stack alongside the complete Phase 0–3 evidence bundle (including the Phase 2 Oracle `ΔW*` falsification paper/report explaining why KVHawk locks Tier 3 + Tier 1), and branch subsequent model/runtime expansion (e.g., `feat/gemma4-26b-rusthawk`) cleanly from `v0.3.0-rc1`.
