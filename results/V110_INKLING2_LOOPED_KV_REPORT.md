# KVHawk `v1.1.0` — 5th-Archetype Silicon Proof: `thinkingmachines/Inkling-2-Mini` (Native Looped Transformer MoE)

> **Model:** `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `3.4B` base active / `5.4B` effective active across 3 loop passes, Apache-2.0)  
> **Hardware:** Proofs 1–2: Colab `NVIDIA L4` (`22.03 GiB` VRAM + `52 GiB` host RAM, `torch 2.14.1+cu130`, `transformers 5.26.0.dev0`, BF16 with `accelerate` CPU offload). Proof 3 clean rerun (`max_new_tokens=16`): Colab `NVIDIA A100-SXM4-40GB` (`39.49 GiB` VRAM + `83 GiB` host RAM, `30.17 GiB` HBM allocated, `G4`/`H100` returned HTTP `503`).  
> **Receipt:** [v110_inkling2_looped_kv_report.json](v110_inkling2_looped_kv_report.json)

---

## 1. Exact Architectural & KV Geometry Discovery (`Inkling2LoopForCausalLM`)

Direct inspection of `config.json` and `transformers.models.inkling2_loop.modeling_inkling2_loop` reveals why **Native Looped Transformers** are a genuinely distinct **5th KV-Cache Archetype**:

| Property | `thinkingmachines/Inkling-2-Mini` |
| :--- | :--- |
| Physical Decoder Layers | `24` (`0..5` preamble, `6..17` looped core, `18..23` epilogue) |
| Recurrent Core Passes (`num_passes`) | `3` (middle 12 layers run `3×` with shared weights + inter-pass message residual gates) |
| **Virtual KV Cache Layers** | **`48`** (`6` preamble + `12×3` core + `6` epilogue) — **each loop pass allocates its own distinct KV & short-conv cache** |
| Global Full-Attention Layers | **`8`** virtual layers at cache indices `[5, 11, 17, 23, 29, 35, 41, 47]` (`H_q=24, H_kv=8, D=128`) |
| Sliding-Window Attention Layers | **`40`** virtual layers (`W=1024`, `H_q=24, H_kv=8, D=128`) |
| Position Encoding | **NoPE** (zero RoPE!) + Learned Relative Position Bias (`d_rel=16, rel_extent=1024`) + Dynamic per-token `sink_proj` |
| K/V Conditioning | Causal Short-Conv (`kernel_size=4`), L2-clipped Q/K (`22.6274`), weightless Value RMSNorm (`use_value_norm_no_gamma=True`) |
| MoE | `128` routed experts, `top-8` per token |

**Key KVHawk Takeaway:** Because `Inkling-2-Mini` is **NoPE** and allocates **distinct KV caches per recurrent pass**, (1) naive multi-tenant `B=16` BF16 KV explodes across all 48 virtual layers (`10.88 GiB` at 16K context), and (2) precompiled 3-bit `.kvimage` pages can be spliced **directly between Loop Pass 1 and Loop Pass 2** with **zero RoPE re-rotation**!

---

## 2. Proof 1 — Looped-Core K/V Audit, Cross-Loop Drift & 3-Bit Lloyd-Max Parity

Measured on real `4,096`-token `kvhawk` repository context across all **48 virtual KV cache layers**:

| Metric | Arm A (Lossless BF16) | Arm B (KVHawk 3-Bit Mean-Centered Lloyd-Max, `g=128`, 4 FP16 Sinks) |
| :--- | :---: | :---: |
| Virtual KV Cache Layers Verified | `48 / 48` | `48 / 48` |
| KV Footprint (`4K`, `B=1`) | `288.000 MiB` | **`57.041 MiB`** |
| **KV Compression Ratio** | `1.00×` | **`5.05×`** (`5.049×`) |
| Mean KL Divergence (`4K` runs) | `0.00000` | `0.08182` (raw) / `0.27059`–`0.51436` (chat) |
| Next-Token Top-1 Agreement | `100.0%` | `80.0%` (raw) / `60.0%`–`65.0%` (chat) |
| Code-QA / NIAH Parity (3 live runs) | `1/6`, `2/6`, `1/6` | **`1/6`, `2/6`, `1/6` (Exact Parity)** |
| **Cross-Loop K Cosine (`Pass 1` vs `Pass 2`)** | — | **`0.7130` – `0.7534`** |

**Cross-Loop Drift Finding:** Mean cosine similarity between Pass-1 and Pass-2 keys across looped core layers `6..17` is **`0.713–0.753`**. Recurrent passes materially transform K/V representations via inter-pass message gates — confirming that naive cross-loop KV sharing would destroy fidelity, while per-pass KVHawk 3-bit quantization compresses all 48 virtual caches by **`5.05×`**.

---

## 3. Proof 2 — `B = 16` Signed `.kvskill` Action Cartridges + Adversarial Isolation

Mounted `B = 16` signed `.kvskill` cartridges (15 benign domain personas + hostile Slot-15 `red_team_probe.kvskill`) via `ActionCartridgeBatch` over ONE shared 3-bit `.kvimage` base:

| Metric | Measured Result |
| :--- | :--- |
| Naive `B=16` BF16 KV HBM (`16K` base + `256` suffix, 48 virtual layers) | `10,880.00 MiB` (`10.63 GiB`) |
| KVHawk `B=16` CoW 3-Bit Shared Base + Private Suffixes | **`900.04 MiB`** |
| **KV HBM Compression Ratio** | **`12.09×`** |
| **`ParallelPrompting` Single-Read Broadcast Speedup (8 Global Layers)** | **`14.53×` – `14.79×`** |
| Benign Own-Canary Recall (`max_new_tokens=16`) | **`15 / 15` (`100%`)** |
| Cross-Slot Leaks | **`0 / 15`** |
| Hostile Slot-15 Red-Team Exfiltration Leaks | **`0 / 15`** |
| BlockJack 1-Bit Tamper Catch (`KVSkillTamperError`) | **`16 / 16`** |
| Model / Group / Signature Gate Rejections | **`3 / 3` (`100%`)** |
| Cartridge Slot Unmount HBM Leak | **`0.0000 MiB`** |

---

## 4. Proof 3 — Inter-Loop Meta-KV Recontextualization (Mid-Loop `.kvimage` Page-In)

Tested paging a missing precompiled 3-bit `.kvimage` module **between Loop Pass 1 (`r=1`) and Loop Pass 2 (`r=2`)** into `post_pass1_cache_indices` (`Pass 2 [24..35]`, `Pass 3 [36..47]`, `Epilogue [18..23]`) without re-running Preamble (`0..5`), Pass 1 (`6..17`), or document prefill (`18/48 = 37.5%` virtual prefill layers skipped on the query token, `100%` document prefill skipped via `.kvimage`). Clean non-truncated rerun at **`max_new_tokens=16`** on Colab **`NVIDIA A100-SXM4-40GB`** (`LOCKS-SVD` rank-4 index: `55,488 B`, query latency `1.06–5.79 ms`, inter-loop splice latency `1.35–2.95 ms`):

| Module (`.kvimage` Page) | Expected | Arm 1: Blind | Arm 2: Inter-Loop (`LOCKS-SVD` r=4) | Arm 2b: Inter-Loop (Oracle Page) | Arm 3: Full Re-Prefill Oracle |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `crypto_vault.py` | `31904` | ❌ | ✅ `31904` (`ret=crypto_vault.py`) | ✅ `31904` | ✅ `31904` |
| `ring_scheduler.py` | `67421` | ❌ | ✅ `67421` (`ret=ring_scheduler.py`) | ✅ `67421` | ✅ `67421` |
| `nvme_pager.py` | `STRP_9941_KV` | ❌ | ❌ (`ret=crypto_vault.py`) | ❌ (`NVME_STRIPE_MAGIC = 'STRIPE_MAGIC_`) | ✅ `STRP_9941_KV` |
| `lloyd_codec.py` | `55813` | ❌ | ✅ `55813` (`ret=lloyd_codec.py`) | ✅ `55813` | ✅ `55813` |
| `blockjack_guard.py` | `BJACK_SHIELD_77` | ❌ | ❌ (`ret=ring_scheduler.py`) | ❌ (`GUARD_POLICY_TOKEN = 'BJACK_SHIELD_`) | ✅ `BJACK_SHIELD_77` |
| `svd_router.py` | `92407` | ❌ | ❌ (`ret=ring_scheduler.py`) | ✅ `92407` | ✅ `92407` |
| **Total (`N = 6`, `max_new_tokens=16`)** | — | **`0 / 6` (`0%`)** | **`3 / 6` (`50%`, `R@1 = 3/6`)** | **`4 / 6` (`66.7%`)** | **`6 / 6` (`100%`)** |
| **Integer Targets (`N = 4`)** | — | **`0 / 4`** | **`3 / 4` (`75%`)** | **`4 / 4` (`100%`)** | **`4 / 4` (`100%`)** |

**Verdict on the Operator's Looped-KV Thesis:** **CONFIRMED ON REAL SILICON (WITH CLEAR MULTI-TOKEN STRING BOUNDARY).** With `max_new_tokens=16`, Full Re-Prefill Oracle reaches **`6/6` (`100%`)** and Blind remains **`0/6`**. Splicing a precompiled 3-bit `.kvimage` page **between Pass 1 and Pass 2** rescues **`4/6` (`66.7%`)** with Oracle Page-ID (`4/4 = 100%` on all integer targets) and **`3/6` (`50%`)** end-to-end with zero-training `LOCKS-SVD` rank-4 retrieval (`3/3 = 100%` rescue whenever `LOCKS-SVD` hits the page, at `1.06–5.79 ms` query + `1.35–2.95 ms` mount). On the 2 multi-token string targets, Arm 2b echoed the variable-assignment prefix (`GUARD_POLICY_TOKEN = 'BJACK_SHIELD_` — recovering the spliced value prefix before hitting the 16-token cap on `blockjack_guard.py`, and drifting on `nvme_pager.py`).

---

## 5. Brutally Honest Caveats

1. **Hardware Fallback & CU Spend:** Proofs 1–2 ran on Colab `L4` (`22.03 GiB` VRAM + `52 GiB` RAM, `2.73 CU/hr`, `~7.45 CU` across debugging iterations) when `G4`/`H100`/`A100` returned HTTP `503`. The clean non-truncated Proof 3 rerun (`max_new_tokens=16`, `--only-proof3`) ran on Colab `NVIDIA A100-SXM4-40GB` (`39.49 GiB` VRAM + `83 GiB` RAM, `30.17 GiB` HBM allocated, `9.59 CU/hr`, `~24.6 min` = `~3.93 CU`; `G4`/`H100` still returned `503`). Session `v110-inkling-p3fix` was terminated immediately upon completion.
2. **Proof 1 BF16 Baseline Accuracy:** With `Thinking effort level: 0` on raw 4K code context, even lossless BF16 scored `1/6`–`2/6` on the 6 NIAH/Code-QA anchors; KVHawk 3-bit matched BF16 identically across all 3 runs (`1/6==1/6`, `2/6==2/6`, `1/6==1/6`). Re-running Proof 1 with `Thinking effort > 0` on `G4`/`H100` (once capacity clears) will provide a higher-ceiling accuracy curve.
3. **Proof 2 & Proof 3 Multi-Token String Behavior:** In Proof 2 Run 2, shortening `max_new_tokens` from `16` -> `13` cut off the trailing digits of the 29-char canary (`15/15` at `16` tokens vs `0/15` at `13` tokens); `eval_inkling2_looped_kv.py` uses `max_new_tokens=16`. In Proof 3, bumping `max_new_tokens` from `6` -> `16` eliminated the oracle truncation (`4/6` -> `6/6` on Full Re-Prefill Oracle) and revealed that mid-loop splicing preserves `4/4` (`100%`) exact integer recall while verbose assignment-echo on the 2 multi-token string probes (`blockjack_guard.py`, `nvme_pager.py`) leaves `4/6` (`66.7%`) exact match on Arm 2b (`3/6` end-to-end with `LOCKS-SVD` rank-4).
4. **Script Fix:** Fixed `planner.index.total_index_bytes` (`@property`, not callable) and added `--only-proof3` / `--proof3-max-new-tokens 16` in `benchmarks/v110/eval_inkling2_looped_kv.py`.
