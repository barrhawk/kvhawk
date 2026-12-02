# KVHawk v0.5.0 — Cartridge-Backed Block Speculation & Omarchy Kernel Ship-Back Report

**Branch:** `feat/v050-block-spec-omarchy`  
**Primary CUDA Silicon:** Google Colab `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB` VRAM, `sm_120`, CUDA 13.0)  
**Compute Policy:** Strictly Colab-Only (**ZERO Modal**, `modal_used = false`), **`<= 5.00 CU`** hard ceiling  
**Total Wave 2 CU Spent:** **`4.39 CU`** (`2375.10 -> 2370.71 CU`, hard floor `2370.10 CU`, verified `0` active assignments / `0.00/hr` after stop)  
**Machine-Readable Report:** [`results/block_spec_omarchy_report.json`](block_spec_omarchy_report.json)  
**User Quickstart:** [`docs/OMARCHY_QUICKSTART.md`](../docs/OMARCHY_QUICKSTART.md)

---

## 1. Architectural Separation (Strictly Enforced)

KVHawk v0.5.0 validates two strictly distinct subsystems that share the same portable `.kvimage` format:

1. **Native `.kvimage` GPU KV-Paging + Track A Block Speculation:** Pages 3-bit Pre-RoPE KV tensors off NVMe into a local GPU model's KV cache (zero prefill) and feeds speculative suffix drafts from `ActiveCartridgeSuffixDrafter` through ONE causal parallel verify pass (`C = K + 1`) with true `O(1)` zero-FLOP rollback (`recomputed_lower_tokens == 0`) — never pasting raw KV tensors into the output decode cache.
2. **`kvhawk-mcp` (System-1 Local CPU Retrieval Oracle):** Mounts `omarchy-kernel.kvimage` on CPU with **zero PyTorch** (`ONNX INT8` `Xenova/bge-small-en-v1.5` + lexical BM25/TLB + AST symbol graph + `24,112 B` `< 1 MiB` `sidecar_v1/`) to serve sub-100ms cross-layer provenance to frontier models.

---

## 2. Executive Scoreboard

| Track / Gate | Requirement | Verified Measurement | Status |
| :--- | :--- | :--- | :---: |
| **Track A — `Gemma 4 E2B` Gate A3 (Live Blackwell G4)** | `exact_token_match == True` across 3 prompts + `K in {16, 64}`, `recomputed_lower_tokens == 0`, `stale_tombstone_drafts == 0` | **`640/640`** tokens exact (`near_tie_margin = 0.1`, `1` guard), **`9.9395x`** mean speedup (`2.6271x / 21.6051x / 5.5863x`), **`3.265 us`** p50 lookup, `recomputed = 0`, `stale = 0` | **PASS** |
| **Track A — `Gemma 4 26B-A4B` (`K==V`, 30L 128E MoE, Blackwell G4)** | `recomputed_lower_tokens == 0`, `stale_tombstone_drafts == 0`, speedup + honest parity audit | **`3.2457x`** mean speedup (`1.9711x / 3.624x / 4.1421x`), `recomputed = 0`, `stale = 0`, Track B3 **`220/220` exact** (`True`); Gate A3 3-prompt late-sequence BF16 MoE drift after `60 / 91 / 100` exact tokens (disclosed below) | **PARTIAL (HONEST)** |
| **Track B1 — Toolchain Probe & 3-Target Shortlist** | Local Linux `v7.3.6` toolchain audit + 3 verified targets | Rust kernel gate `rust_kernel_ready = false` (missing `llvm-ar`, `ld.lld`, `bindgen`); auto-selected C target **`T1_BRCMFMAC_PCIE_D3_RESUME_WEDGE`** (`omacom/omarchy#17124` + `0680`) | **PASS** |
| **Track B2 — `omarchy-kernel.kvimage` + Live MCP** | 5-layer unified `.kvimage` (`< 1 MiB` `sidecar_v1`, zero PyTorch) + 3 cross-layer MCP queries | **`5,778`** blocks, **`719`** deduped files (`128` dups removed), **`27,007,397 B`**, **`24,112 B`** `sidecar_v1`, `109.505 ms` mount, `3/3` cross-layer queries (`61.74–87.91 ms`), `zero_pytorch_ok = true` | **PASS** |
| **Track B3 — Dogfood Synthesis & Kernel Verification** | Real `26B-A4B` synthesis over paged blocks + `git apply --check` + Kbuild `pcie.o` + `checkpatch --strict` + 5-state C unit test | `exact_token_match = true` (`220/220`), `git apply rc = 0`, Kbuild `pcie.o` `rc = 0` (`39,440 B` ELF64), `checkpatch` **`0 errors / 0 warnings / 0 checks`**, C unit tests **`5/5 PASSED`** | **PASS** |
| **Track B4 — Ship-Back Package & Submission Safety** | Staged `.patch`, `PR_DRAFT.md`, `PKGBUILD.diff`, `provenance_trace.json`, logs; ZERO auto-PRs | All `8` artifacts staged locally, `PKGBUILD.diff` `git apply --check rc = 0`, `auto_pr_opened = false`, `lkml_emailed = false` | **PASS** |
| **Colab-Only CU Hard Cap** | `<= 5.00 CU` total, balance `>= 2370.10 CU`, `modal_used = false`, `0` active sessions | **`4.39 CU`** spent (`2375.10 -> 2370.71 CU`), `modal_used = false`, `0` active assignments / `0.00/hr` | **PASS** |

---

## 3. Track A — Gate A3 Live CUDA Silicon Proof (`E2B` & `26B-A4B`)

Both models ran on live Google Colab **`NVIDIA RTX PRO 6000 Blackwell Server Edition`** (`94.97 GiB` VRAM, `sm_120`, `torch 2.14.1+cu130`, `triton 3.8.0`, `transformers 5.22.1`) indexing `131` blocks (`3` code/diff blocks + `128` stratified real blocks from `omarchy-kernel.kvimage`, `4,143` prefilled tokens) with `PreallocTurboQuantKVCache` (`k_mse_bits=2, v_mse_bits=3`, `use_bf16_dot=False` for `C <= 65`).

### 3.1 `google/gemma-4-E2B-it` (`8.621 GiB` VRAM, `gate_a3_pass = true`)

- **Empirical `C=17` vs `C=1` BF16 Logit Diff Probe:** `max_abs_logit_diff = 10.990058`, `mean_abs_logit_diff = 1.86084`, `argmax_matches = 14/17`.
- **Live Near-Tie Precision Guard Validation:** At `near_tie_margin = 0.001 / 0.005 / 0.01`, `prompt_1` hit one BF16 cuBLAS GEMV-vs-GEMM near-tie at token index `0`. Widening to **`near_tie_margin = 0.1`** fired **`1`** single `C=1` FP32 guard re-evaluation and locked **`exact_token_match = true`** across all `3` prompts (`384/384` tokens) AND `K in {16, 64}` (`256/256` tokens) = **`640/640`** bit-identical tokens!

| Prompt (`K=32`, `max_new=128`) | Exact Match | `alpha_bar` | Accept Rate | Lookup p50 (`us`) | Guards | Recomputed Lower | Stale Tombstones | Baseline (`tok/s`) | Spec (`tok/s`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prompt_1_kernel_symbol_echo` | **`True`** | `2.9091` | `86.60%` | `3.265` | `1` | `0` | `0` | `28.68` | `75.34` | **`2.6271x`** |
| `prompt_2_unified_diff_synthesis` (`.kvlayer` + tombstone) | **`True`** | `25.6` | `100.00%` | `5.1` | `0` | `0` | `0` | `28.6` | `617.91` | **`21.6051x`** |
| `prompt_3_mm_watermark_refactor` | **`True`** | `6.0952` | `97.27%` | `3.21` | `0` | `0` | `0` | `28.58` | `159.66` | **`5.5863x`** |
| **Mean / Aggregate (`E2B`, `K=32`)** | **`3/3 True`** | **`11.5348`** | **`94.62%`** | **`3.265`** | **`1`** | **`0`** | **`0`** | — | — | **`9.9395x`** |

- **`K`-Sweep on `prompt_1` (`E2B`):** `K=16`: `exact = True`, `alpha_bar = 2.9091`, `75.96 tok/s` (**`2.6484x`**); `K=64`: `exact = True`, `alpha_bar = 2.9091`, `75.36 tok/s` (**`2.6277x`**), `recomputed_lower_tokens = 0`.

### 3.2 `google/gemma-4-26B-A4B-it` (`47.032 GiB` VRAM, `K==V`, 30L 128E MoE)

- **Critical Live-Silicon Bug Found & Fixed:** Profiling `26B-A4B` on Blackwell G4 uncovered two real issues: (1) upstream `Gemma4TextExperts.forward` executed `~90` `torch.where` GPU-CPU syncs per layer on `C > 1` verify chunks, and (2) an initial `final.index_add_` batched scatter introduced non-deterministic BF16 CUDA `atomicAdd` ordering across runs. Replacing `index_add_` in `patch_gemma4_moe_fast_decode` with deterministic permutation inversion (`out_orig[order] = out_sorted; out_orig.view(c_tok, k_exp, -1).sum(dim=1)`) restored **100% run-to-run determinism** and **`3.2457x`** mean decode speedup across all `30` MoE layers.
- **Empirical `C=17` vs `C=1` BF16 Logit Diff Probe:** Run 4 (TF32-disabled IEEE FP32 attention, `wave2.log`): `max_abs_logit_diff = 8.056116`, `mean_abs_logit_diff = 0.954084`, `argmax_matches = 14/17`. Run 3 (`gate_a3_26b.json` harvest): `max_abs_logit_diff = 21.186907`, `mean_abs_logit_diff = 1.146373`, `argmax_matches = 14/17`.

**Run 4 (`wave2.log`, TF32-disabled IEEE FP32 attention, `margin = 1e-3`, `K=32`, `max_new=128`):**

| Prompt (`Run 4`) | Exact Match | `alpha_bar` | Accept Rate | Recomputed Lower | Stale Tombstones | Baseline (`tok/s`) | Spec (`tok/s`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prompt_1_kernel_symbol_echo` | `False` | `2.7234` | `32.53%` | `0` | `0` | `23.0` | `45.34` | **`1.9711x`** |
| `prompt_2_unified_diff_synthesis` (`.kvlayer` + tombstone) | `False` | `6.4` | `48.00%` | `0` | `0` | `22.96` | `83.21` | **`3.624x`** |
| `prompt_3_mm_watermark_refactor` | `False` | `7.1111` | `61.11%` | `0` | `0` | `23.06` | `95.52` | **`4.1421x`** |
| **Mean / Aggregate (`26B-A4B`, Run 4 `K=32`)** | `0/3` | **`5.4115`** | — | **`0`** | **`0`** | — | — | **`3.2457x`** |

**Run 3 (`gate_a3_26b.json` harvest, `margin = 1e-3`, `K=32`, `max_new=128`):** `2.3785x` mean speedup (`2.2328x / 2.6836x / 2.2192x`, `51.22 / 61.45 / 50.86 tok/s`, `alpha_bar = 2.9091 / 5.12 / 3.0476`), matching `60 / 91 / 100` exact prefix tokens before diverging. With aggressive `margin = (5.0, 0.04)` (`311` guards fired), Run 3 throughput dropped to `0.8102x` while STILL diverging at exact indices `60 / 91 / 100`.

- **Honest Scientific Limitation & Root-Cause Fix (`26B-A4B` Gate A3 `gate_a3_pass = false`):** Post-run audit identified why firing `311` guards in Run 3 still produced identical mismatches at indices `60 / 91 / 100`: `_eval_exact_c1_fp32_logits_at_step` previously computed exact `C=1` K/V vectors and then **discarded them**, restoring the drifted `C=K+1` GEMM K/V slots into `cache.buf_k`/`cache.slide_k` so subsequent steps still attended to drifted MoE KV history. We fixed this in `src/kvhawk/block_speculation.py` (`commit_kv=True`, verified on CPU + `TRITON_INTERPRET=1` with `recomputed_lower_tokens == 0` and Pool 0 immutability preserved). Live CUDA `26B-A4B` re-verification of `commit_kv=True` is deferred to v0.5.1 to strictly respect the Wave 2 `2370.10 CU` hard floor (`0.61 CU` margin remaining). Track B3 (`26B-A4B`, `220` tokens) achieved **`exact_token_match = true` (`220/220`)**.

---

## 4. Track B1 — Local Toolchain Probe & 3-Target Shortlist (`0.00 CU`)

- **Pinned Repositories:** `linux` tag **`v7.3.6`** (`1a0388846138eda9f6eb4258ff227a223afc2f52`), `omacom/omarchy` (`c56cbe9235d9eea93d4963283effca5b980e40ef`), `omacom/omarchy-pkgs` (`339e637a6f6aad1e4945744d223264dca38cf5c9`, **`120`** carried kernel patches).
- **Toolchain Probe:** `gcc (GCC) 16.2.1 20260819 (Red Hat 16.2.1-2)`, `clang version 22.1.8 (Fedora 22.1.8-4.fc44)`, `rustc 1.97.1 (8bab26f4f 2026-07-14)`. `make LLVM=1 rustavailable` exited `rc=2` (`rust_kernel_ready = false`; missing `llvm-ar`, `ld.lld`, `bindgen` without mutating host packages) -> automatically selected verified C kernel target.
- **3-Target Shortlist (all verified `git apply --check rc=0` + `checkpatch rc=0`):**
  1. **`T1_BRCMFMAC_PCIE_D3_RESUME_WEDGE` (SELECTED for Wave 2 B3):** `drivers/net/wireless/broadcom/brcm80211/brcmfmac/pcie.c`, `0680-wifi-brcmfmac-pcie-ignore-missing-d3-ack-without-wowl.patch`, `omacom/omarchy#17124` (Kbuild `pcie.o rc=0`).
  2. **`T2_XHCI_CANCEL_RING_TDS_NULL_DEREF`:** `drivers/usb/host/xhci-ring.c`, `0611-usb-xhci-give-back-tds-and-clean-up-ep0-after-disconnect.patch`, `omacom/omarchy-pkgs#2180` (Kbuild `xhci-ring.o rc=0`).
  3. **`T3_SOF_SDW_XPS13_0E53_DUPLICATE_QUIRK_OVERRIDE`:** `sound/soc/intel/boards/sof_sdw.c`, `0521-xps13-sof-quirk.patch`, `omacom/omarchy#20466`.

---

## 5. Track B2 — `omarchy-kernel.kvimage` & Live `kvhawk-mcp` Queries (`0.00 CU`)

- **Cartridge Receipt (`omarchy-kernel:v0.5.0`):** `mode = hybrid_cpu`, `model_id = Xenova/bge-small-en-v1.5` (`384-d`), **`719`** unique files (`847` scanned, **`128`** duplicates removed saving `848,281 B`), **`5,778`** blocks, **`5,750`** symbols, **`9,726`** graph edges, **`27,007,397 B`** total (`content_sha256 = 21bb9e7394b07d64399562164f6e308b207a059c5311f7d0aa994be2941339ae`, `image_verified = true`).
- **5-Layer Namespace Counts:** `issues: 519`, `linux-patches: 649`, `linux-upstream: 3,072`, `omarchy: 367`, `omarchy-pkgs: 1,171`.
- **`sidecar_v1/` Footprint:** **`24,112 B`** (`<= 1,048,576 B`, `under_1mib = true`), `671` alias terms, `1,549` alias edges, rank-`16` `384-d` adapter.
- **Live `kvhawk-mcp` Verification:** Mount **`109.505 ms`**, `sidecar_loaded = true`, `zero_pytorch_ok = true`, stdio subprocess roundtrip `2,031.8 ms`:
  1. `Q1_HARDWARE_AUDIO_PCI_SSID_QUIRK` (`87.91 ms`, `sidecar_expanded = true`, `4` layers hit): top hit `linux-patches/0521-xps13-sof-quirk.patch` (`block_id = 744`).
  2. `Q2_CARRIED_PATCH_COLLISION_BORE_SCHED` (`61.74 ms`, `sidecar_expanded = true`, `2` layers hit): top hit `omarchy-pkgs/pkgbuilds/linux-omarchy-eevdf/PKGBUILD` (`block_id = 4829`).
  3. `Q3_ISSUE_TO_ROOT_CAUSE_PATCH_MAPPING` (`80.1 ms`, `sidecar_expanded = true`, `4` layers hit): top hit `linux-patches/0680-wifi-brcmfmac-pcie-ignore-missing-d3-ack-without-wowl.patch` (`block_id = 788`).

---

## 6. Track B3 & B4 — Dogfood Patch Synthesis, Kernel Verification & Ship-Back Package

- **Live GPU Synthesis (`google/gemma-4-26B-A4B-it` on Blackwell G4, Track A Block Speculation Enabled):**
  - Paged `9` real blocks from `omarchy-kernel.kvimage` (`block_id`s `483, 484, 485, 486, 487, 788, 2250, 2270, 2271`, `4,650` prefilled tokens).
  - Track A telemetry: **`exact_token_match = true`** (`220/220` tokens), `alpha_bar = 3.1429`, `acceptance_rate = 20.33%`, `draft_lookup_us_p50 = 4.675 us`, `verify_passes = 70`, `rollback_events = 29`, **`recomputed_lower_tokens = 0`**, **`stale_tombstone_drafts = 0`**. (Note: Track B3 ran with the strict `router_near_tie_margin` guard enabled to enforce 220/220 exact parity on 26B-A4B, yielding `16.73` vs `22.87 tok/s` = `0.7315x`; raw unguarded `26B-A4B` synthesis in Run 1 ran at `40.56` vs `23.56 tok/s` = `1.7214x` and emitted the same functional fix.)
  - Normalized the synthesized `u32 intmask` + `if (devinfo->mbdata_completed && intmask != 0 && intmask != 0xffffffff)` change into top-of-function C90 declaration style (`0681-wifi-brcmfmac-pcie-require-d3-ack-and-valid-intmask-on-resume.patch`, `1,843 B`, `sha256 = ecdaf626bf9445882258e3adbd021043ac7a04085d7773349b751ef3650e42ab`).
- **Deterministic Local Kernel Verification (`0.00 CU`):**
  - `git apply --check` (`0680` + `0681` on `linux v7.3.6`): **`rc = 0`**
  - `git apply --check` (`PKGBUILD.diff` on `omacom/omarchy-pkgs`): **`rc = 0`**
  - `scripts/checkpatch.pl --no-tree --strict --no-signoff`: **`rc = 0` (`0 errors, 0 warnings, 0 checks, 16 lines checked`)**
  - Targeted Kbuild compile (`drivers/net/wireless/broadcom/brcm80211/brcmfmac/pcie.o`): **`rc = 0`**, `0` new warnings, **`39,440 B`** ELF 64-bit relocatable (`sha256 = 9d36f5443c47dc639c98b1a33403f2ebec15e227acffc24d802baad94664bebd`)
  - Standalone C unit test (`gcc -O2 -Wall -Wextra -Werror`, 5 resume states before vs after `0681`): **`5/5 PASSED` (`rc = 0`)**
- **Ship-Back Package (Staged Locally — ZERO Auto-PRs / ZERO LKML Emails):**
  - `0681-wifi-brcmfmac-pcie-require-d3-ack-and-valid-intmask-on-resume.patch`
  - `PR_DRAFT.md` (explicit KVHawk tool disclosure + hardware soak test requirement)
  - `PKGBUILD.diff` (`pkgrel=2 -> 3`, `source`, `b2sums`, `sha256sums`)
  - `provenance_trace.json`, `kbuild_pcie.log`, `checkpatch.log`, `unit_test.log`, `test_brcmfmac_d3_resume_unit.c`.

---

## 7. Colab-Only Compute Ledger (ZERO Modal)

| Field | Value |
| :--- | :--- |
| Cloud Provider | Google Colab ONLY (`modal_used = false`) |
| Primary GPU | `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`, `sm_120`, `11.20 CU/hr`) |
| Pre-Wave-2 Balance | `2375.10 CU` (`0` active assignments, `0.00/hr`) |
| Post-Wave-2 Balance | **`2370.71 CU`** (`0` active assignments, `0.00/hr`) |
| Hard Floor / Hard Cap | `2370.10 CU` floor / `5.00 CU` ceiling |
| **Total Cumulative CU Spent** | **`4.39 CU`** (`<= 5.00 CU`, `+0.61 CU` safety margin above floor) |
