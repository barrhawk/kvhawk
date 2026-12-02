# KVHawk v0.4.2 — Multi-Cartridge Retrieval Expert Sidecar (Phase 1 Live Colab L4 Silicon Proof)

**Branch:** `feat/v041-self-editing-kv`  
**Execution Hardware:** Google Colab `NVIDIA L4` (`23,034 MiB` VRAM, `sm_89`), session `kvhawk_v042_sidecar_l4`  
**Compute Policy:** Strictly Colab-Only (**ZERO Modal**), `<= 3.00 CU` ceiling  
**Frozen Models Verified:** `BAAI/bge-small-en-v1.5` (`384-d` FP32 embeddings) + `google/gemma-4-E2B-it` (`hidden_size = 1536`, `35` layers, read-only `L-8` at `layer_offset = -8`)  
**Machine-Readable Report:** [`results/cartridge_sidecar_report.json`](cartridge_sidecar_report.json)  
**Harvest Archive:** `<local_work_dir>/v042_sidecar_l4/harvest/`

---

## 1. Executive Gate Scoreboard (9/9 Live Colab L4 Gates Passed)

| Gate | Requirement | Live Colab L4 Measurement | Status |
| :--- | :--- | :--- | :---: |
| `all_sidecars_under_1mib` | `<= 1,048,576 B` (`1.0 MiB`) per cartridge | `redis`: **`159,436 B` (`0.1521 MiB`)**, `linux-core`: **`159,475 B` (`0.1521 MiB`)** | **PASS** |
| `positive_recall_at_5_lift` | `adapted R@5 > raw q_0 R@5` on BOTH held-out disjoint cartridges | `redis`: `79.38% -> 89.38%` (**`+10.00 pp`**), `linux-core`: `78.75% -> 86.25%` (**`+7.50 pp`**), mean **`+8.75 pp`** | **PASS** |
| `ood_delta_mu_within_0_02` | `max_ood_delta_mu <= +0.02` (held-out cross-cartridge + 4-source external OOD) | **`-0.145981`** (`redis`: `-0.145981`, `linux-core`: `-0.158164`) | **PASS** |
| `ood_recall_drop_within_0_5pct` | Simultaneous-mount cross-cartridge Recall@5 drop `<= 0.5%` | **`0.00%`** (`0.0` drop on both `redis` and `linux-core`) | **PASS** |
| `min_cos_to_q0_ge_0_94` | Hard spherical-cap cosine floor `cos(q_c, q_0) >= 0.94` | **`0.940001`** across all held-out OOD queries | **PASS** |
| `arbitration_beats_global_only` | Multi-cartridge `L-8` routing `> P_global` and `>= 90.0%` | **`91.00%`** (`364/400`, val-calibrated Rule 1) vs single `P_global` **`68.50%`** (`274/400`) (**`+22.50 pp`**) | **PASS** |
| `zero_logit_drift` | `max_abs_logit_diff == 0.0`, `hook_vs_hidden_states_max_diff == 0.0`, `weight_sha_match` | **`0.0`** logit diff, **`0.0`** `L-8` hook diff, **`True`** 32-tensor SHA-256 match | **PASS** |
| `zero_stale_kvlayer_reads` | `0%` stale reads on active tombstones + fresh `.kvlayer` precedence (real BGE scored) | **`0/12`** stale reads (**`0.0%`**), **`12/12`** tombstones filtered, top candidate `.kvlayer` | **PASS** |
| `sidecar_overhead_under_0_25ms` | Combined `N = 2` CPU overhead (`fan_out + arbitrate`) `< 0.25 ms` | **`0.17906 ms`** (`0.08123 ms` fan-out + `0.09783 ms` arbitrate, 1,000 iters) | **PASS** |

---

## 2. Real Corpus Provenance & Zero-Shortcut Guarantees

All retrieval keys, developer domain-jargon queries, 4-source OOD queries, multi-cartridge `L-8` arbitration prompts, and live `.kvlayer` C source patches were constructed deterministically on CPU (`0.00 CU`) via `benchmarks/v042/build_real_sidecar_corpora.py` (`seed = 2026`, schema `kvhawk.v042.real_sidecar_corpora/v1`):

- **`redis` real C/H corpus**: Harvested from pinned `redis/src/*.{c,h}` (`700` comment-stripped pure-C code keys, `360` train pairs, `160` held-out eval pairs; **`0` file overlap**, **`0` symbol overlap**, and **`0` verbatim target symbol leaks** in queries).
- **`linux-core` real C/H corpus**: Harvested from real Linux `7.2.8` kernel headers (`/usr/src/kernels/7.2.8-200.fc44.x86_64/include/{linux,net,asm-generic}`) plus real `linux-core` `.c` blocks from `dataset_s2/mined_blocks.json` (`700` comment-stripped pure-C code keys, `360` train pairs, `160` held-out eval pairs; **`0` file overlap**, **`0` symbol overlap**, and **`0` verbatim target symbol leaks** in queries).
- **Balanced 4-source External OOD corpus**: `100` `ood_cal` queries (build-time OOD gate only) + `100` disjoint `ood_eval` queries (held-out reporting only), stratified identically across ALL 4 non-overlapping sources: **`40` `fineweb_edu`**, **`20` `lua`**, **`20` `libexpat`**, and **`20` `cJSON`** per split, with `0` Linux/kernel/Redis phrasing leakage.
- **Simultaneous Multi-Cartridge `L-8` Arbitration corpus (`1,840` prompts)**: `1,200` train + `240` val + `400` strictly held-out eval prompts across all 4 regimes (`sufficient_4k`, `hop_redis`, `hop_linux`, `escalate_both`), with **`0` symbol overlap** across train/val/eval, **`escalate_both` 100% same-domain** (50% unseen `redis` + 50% unseen `linux-core` symbols absent from both mounted indices — ZERO external path-prefix giveaways), and fixed structure (`6` redis + `6` linux-core index entries; `2` redis + `2` linux-core active 4K blocks). Held-out mean prompt lengths are balanced within `1.9%` (`hop_redis`: `2360.1` chars, `sufficient_4k`: `2368.5` chars, `escalate_both`: `2394.3` chars, `hop_linux`: `2405.0` chars).
- **Live `.kvlayer` tombstone & real C-patch fixtures**: `12` real held-out blocks (`6` `redis` + `6` `linux-core`) paired with realistic in-body C hotfixes and real developer queries, embedded and scored live through frozen `BAAI/bge-small-en-v1.5` + trained `CartridgeQueryAdapter`s.

---

## 3. Retrieval & OOD Interference Results (Frozen `BAAI/bge-small-en-v1.5`)

- **Frozen Embedder Verification**: `embedder_weight_sha256 == embedder_weight_sha_after == bd8fde1fa47c077895110bf363b996940dba2d128f7e57af7ae4547f6c4d4dcf` (`embedder_weights_unchanged = True`, `384-d` FP32, `7.561 s` on L4).
- **Private Adapter Training (Zero Composition)**: Each cartridge trained its own private rank-`32` residual adapter (`epochs = 80`, `lr = 1.0e-2`, `lambda_res = 0.25`, `lambda_orth = 0.05`, `16` train-only hard negatives). Adapters are NEVER summed; runtime executes independent parallel micro-projections (`fan_out_queries`).

| Cartridge (`N_keys = 700`, `N_eval = 160`) | Raw `q_0` R@1 | Adapted `q_c` R@1 | Raw `q_0` R@5 | Adapted `q_c` R@5 | R@5 Lift | Joint Mount R@5 | Raw MRR@10 | Adapted MRR@10 | OOD `delta_mu` (Cross / Ext) | `min cos(q_c, q_0)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`redis`** | `46.88%` | **`65.63%`** (`+18.75 pp`) | `79.38%` | **`89.38%`** | **`+10.00 pp`** | **`89.38%`** (`0.00%` drop) | `0.6046` | **`0.7527`** (`+0.1480`) | `-0.1460` / `-0.1710` | `0.940001` |
| **`linux-core`** | `59.38%` | **`64.38%`** (`+5.00 pp`) | `78.75%` | **`86.25%`** | **`+7.50 pp`** | **`86.25%`** (`0.00%` drop) | `0.6766` | **`0.7341`** (`+0.0574`) | `-0.1582` / `-0.1800` | `0.940001` |

- **Recall@10**: `redis` improved `88.13% -> 95.00%` (`+6.88 pp`); `linux-core` improved `85.00% -> 93.13%` (`+8.13 pp`).
- **Genuine Headroom Proof**: With `700` comment-stripped real C/H keys per cartridge and `0` verbatim symbol leaks, raw `bge-small-en-v1.5` starts at `79.38%` (`redis`) and `78.75%` (`linux-core`) Recall@5. Private residual query adapters deliver **`+10.00 pp`** (`redis`) and **`+7.50 pp`** (`linux-core`) held-out Recall@5 lift (mean **`+8.75 pp`**) and **`+18.75 pp` / `+5.00 pp`** Recall@1 lift, with strictly negative OOD score shift (`delta_mu_ood` in `[-0.180, -0.146]`) and **`0.00%`** simultaneous-mount interference drop across the joint `1,400`-key pool.

---

## 4. Simultaneous Multi-Cartridge `L-8` Probe Arbitration (Frozen `google/gemma-4-E2B-it`)

- **Frozen LLM & Exact `L-8` Read-Only Hook Verification**:
  - Harvested `1,840` real `L-8` (`layer_offset = -8`, `Gemma4TextDecoderLayer` index `27` of `35`, `hidden_size = 1536`) hidden states in `253.53 s` (`7.41 prompts/s`, mean `855.8` tokens/prompt).
  - `weight_sha_before == weight_sha_after == d152fdf5743194aeccb47c00517f37576c6ce1d734ce92991287ed6b1486df40` (`weight_sha_match = True`).
  - `max_abs_logit_diff = 0.0`, `hook_vs_hidden_states_max_diff = 0.0`, `hook_fired = True` via `attach_readonly_torch_hook`.
- **Val-5fold Temperature Calibration (Zero Held-Out Peeking — Calibrated vs Uncalibrated Held-Out ECE)**:
  - `P_global`: `T = (1.104329, 2.280887, 2.588166)`, held-out mean AUROC **`0.9787`** (min **`0.9692`**), `p_escalate` ECE **`0.0444 -> 0.0133`**
  - `P_redis`: `T = (1.337001, 2.72867, 2.834313)`, held-out mean AUROC **`0.9846`** (min **`0.9786`**), `p_escalate` ECE **`0.0451 -> 0.0354`**
  - `P_linux_core`: `T = (1.406389, 2.328374, 2.345337)`, held-out mean AUROC **`0.9848`** (min **`0.9784`**), `p_escalate` ECE **`0.0512 -> 0.0303`**
- **Rule 1 Threshold Calibration (Strictly on `val`, Zero Eval Peeking)**: Val-only grid calibration selected `tau_esc_global = 0.45`, `tau_esc_all = 0.45` (`val_acc`: `91.67% -> 92.08%`), aligning Rule 1's triple-AND abstain threshold with temperature-calibrated probabilities.

### Held-Out Simultaneous-Mount Routing Breakdown (`n = 400`, 100% Same-Domain `escalate_both`)

| Regime (`n = 100` each) | Multi-Cartridge Full Routing | Multi-Cartridge 3-Class Action | Single `P_global` Full Routing | Single `P_global` 3-Class Action | Specialist Abstain + Rescue |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `sufficient_4k` (`ANSWER`) | `93.0%` | `93.0%` | `93.0%` | `93.0%` | — |
| `hop_redis` (`HOP redis`) | **`97.0%`** | `98.0%` | `98.0%` | `98.0%` | `linux-core` abstain + `redis` rescue: **`87/100` (`87.0%`)** |
| `hop_linux` (`HOP linux-core`) | **`96.0%`** | `98.0%` | `0.0%` | `96.0%` | `redis` abstain + `linux-core` rescue: **`87/100` (`87.0%`)** |
| `escalate_both` (`ESCALATE`, 100% same-domain) | `78.0%` | `78.0%` | `83.0%` | `83.0%` | — |
| **Overall (`n = 400`, val-cal Rule 1)** | **`91.00%` (`364/400`)** | **`91.75%` (`367/400`)** | **`68.50%` (`274/400`)** | **`92.50%` (`370/400`)** | **Full routing lift: `+22.50 pp`** |

- **Honest Tradeoff & Sensitivity Disclosures**:
  1. **Unmodified default `ArbitrationConfig(tau_esc_global=0.75, tau_esc_all=0.65)`**: On this stricter 100% same-domain `escalate_both` set with temperature-calibrated probabilities, unmodified defaults achieve **`88.25%`** full routing (`+19.75 pp` vs `P_global`'s `68.50%`), because requiring three calibrated probes to simultaneously exceed `0.75 / 0.65 / 0.65` drops `escalate_both` recall to `67.0%`. Val-only calibration of Rule 1 (`0.45 / 0.45`, zero eval peeking) recovers **`78.0%`** on `escalate_both` and **`91.00%`** overall (`+22.50 pp` vs `P_global`) with ZERO loss on `hop_redis` (`97.0%`) or `hop_linux` (`96.0%`).
  2. **3-class action vs full target-aware routing**: Single `P_global` reaches `92.50%` on 3-class action (`answer`/`hop`/`escalate`), but cannot route between mounted cartridges (`0.0%` target accuracy on `hop_linux`, `68.50%` overall). Mounting `P_redis` + `P_linux_core` raises target-aware routing to **`91.00%`** (`+22.50 pp`), trading `-5.0 pp` on `escalate_both` (`78.0%` vs `83.0%`) for `87/100` specialist rescue on BOTH `hop_redis` and `hop_linux`.
  3. **Live `.kvlayer` real-BGE tombstone & rescue check**: Across `12` real patched held-out blocks embedded by frozen `bge-small-en-v1.5` and scored by the trained adapters (`mean_base_cosine = 0.7019`, `mean_patch_cosine = 0.6758`), tombstone filtering achieved **`0/12` (`0.0%`) stale reads**, **`12/12` tombstones filtered**, and top candidate `.kvlayer` (`linux-core:kvlayer_patch_0001`). On strict per-query top-1 ranking against unpatched corpus distractors without a `.kvlayer` score boost, the slightly edited patch won top-1 on **`5/12`** queries (disclosed honestly: `merge_ranked_candidates` currently applies `.kvlayer` freshness as a tie-breaker rather than a positive z-score prior). Exact-symbol `.kvlayer` rescue over unanimous abstain succeeded on **`8/10` (`80.0%`)** held-out `escalate_both` states.

---

## 5. Serialized Sidecar Footprint, Tenant Isolation & CPU Overhead

Both sidecars were saved with `fp16_probe = True` and `tenant_salt = "kvhawk-v042-l4-tenant-alpha"` (`tenant_tag = 492e293cc738f341`), reloaded with `freeze_probe = True` + SHA-256 verification on Colab L4, and independently re-verified locally on CPU (including `TenantIsolationError` enforcement on wrong tenant salt):

| Cartridge | `query_adapter.npz` | `l8_hop_probe.npz` + `.json` | `alias_graph.json.zst` | `bandit_prior.json` | Manifest | Total Uncompressed (`<= 1.0 MiB`) | Harvested `.tar.gz` SHA-256 (`[:16]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`redis`** | `46,381 B` | `103,897 B` | `221 B` | `7,320 B` | `1,617 B` | **`159,436 B` (`0.1521 MiB`)** | `da85550f5198e70b` |
| **`linux-core`** | `46,385 B` | `103,855 B` | `238 B` | `7,373 B` | `1,624 B` | **`159,475 B` (`0.1521 MiB`)** | `41ca7aa837a27eee` |

- **Combined Sidecar CPU Overhead (`N = 2` mounted, 1,000 iterations)**: `fan_out_n2_ms = 0.08123 ms` + `arbitrate_n2_ms = 0.09783 ms` = **`0.17906 ms`** (`< 0.25 ms` target).

---

## 6. Colab-Only CU Ledger (Zero Modal)

| Field | Value |
| :--- | :--- |
| Session | `kvhawk_v042_sidecar_l4` (`--gpu L4`, stopped & verified `0` active sessions) |
| Modal Usage | **ZERO (`modal_used = false`)** |
| Pre-Track-A Balance | `2377.82 CU` (`Usage rate: 0.00/hr`, `Active assignments: 0`) |
| Final-Run Pre-Launch Balance | `2377.55 CU` (`Usage rate: 0.00/hr`, `Active assignments: 0`) |
| Post-Stop Balance | `2377.36 CU` (`Usage rate: 0.00/hr`, `Active assignments: 0`) |
| Total Cumulative Track A Burn | **`0.46 CU`** across all Track A L4 runs (`final run: 0.19 CU` over `352.9 s` = `5.88 min` remote wall time — strictly **`<= 3.00 CU`** ceiling) |
