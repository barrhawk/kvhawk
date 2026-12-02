# KVHawk: A Copy-on-Write Virtual Memory and Mutable Worldstate Engine for Agentic LLMs

**Authors:** KVHawk Systems Research  
**Date:** December 2026  
**Code & Artifacts:** `v0.9.0-public` (`v0.5.0`–`v0.9.0`, Apache-2.0)

---

## Abstract

Long-horizon software engineering, RLVR trajectory search, and multi-agent reasoning workloads expose a structural bottleneck in contemporary Large Language Model (LLM) serving: monolithic key-value (KV) caches scale linearly in HBM footprint and prefill latency, prefix hashes shatter on single-file edits, and weight-space context distillation degrades base instruction following while failing compositional multi-hop recall. We present **KVHawk**, a **copy-on-write virtual memory and mutable worldstate engine** for **100% frozen LLM backbones** (`0` weight updates). In KVHawk's operating-system architecture, **3-bit quantization is the page format** (spanning hybrid `K==V`, standard Dual-KV GQA, and MLA `c_KV + k_pe` backbones), **Pre-RoPE relocation + Pointer-Splice + MVCC is the MMU**, **sub-50 μs POSIX `fork()`/`rollback()` is the RLVR process scheduler**, and **multi-layer Key-routed sparse recompute is cross-model escalation**. KVHawk decouples persistent context from ephemeral compute by compiling codebases and document corpora into content-addressed, Pre-RoPE 3-bit **`.kvimage`** cartridges (`1,170 B/tok` on Gemma 4 E2B; `1,940 B/tok` single-buffer `K==V` on Gemma 4 26B-A4B; `11,200 B/tok` Dual-KV on Qwen2.5-Coder-7B; `5,940 B/tok` MLA on DeepSeek-V2-Lite; `13,312 B/tok` Global NoPE on 1.1T Amazon-FMR/Ergo), layered with mutable **`.kvlayer`** overlays, sub-microsecond two-pointer Pool 0/Pool 1 memory swaps (`410–420 ns` on Blackwell `sm_120`; `13.4 μs` live CUDA KV-LSM compaction across `500` concurrent mutations with `0` stale reads and `0` lost writes), and read-only `L-8` System-1 introspection.

Across live NVIDIA `T4`, `L4` (`22.034 GiB`), `A100-SXM4-40GB/80GB`, and `RTX PRO 6000 Blackwell` (`G4`) silicon, KVHawk demonstrates:
1. **Virtual-Memory Scale & Compression:** Zero-PyTorch CPU indexing of **`1.522B`** real unique tokens in **`0.5594 GiB`** (`573 MiB`) RAM (`1.1773 B/tok` rotated Q4); `LowRAM` `pure3b_lloyd_max` (`1.55×` faster `128K` E2B repack at `3.82 ms`; `1.53×` faster 26B repack at `7.94 ms`); `KVH-025` `640`-dim single-row `K=V` attention cutting VRAM by **`1.60×`** (`-37.5%`) while beating Dual-SDPA by **`1.832×–3.488×`** (`8K–131K`) and Dual-Triton by **`1.009×–1.158×`** (`32K–131K`); and `v0.8.2` `uint32` fused Triton Dual-KV + CUDAGraph reaching **`47.06 tok/s` (`1.47×` faster than BF16)** at **`5.12×`** active VRAM compression and **`KL = 0.0043`**.
2. **Local `24 GB` 26B-A4B Execution & Speculation:** Streaming `W4A16-sym g128` + `W8A16 lm_head` compresses `google/gemma-4-26B-A4B-it` from `47.00 GiB` to **`12.48–15.44 GiB`**, fitting `128K` KV in **`13.20–15.96 GiB`** on a single `22.034 GiB` L4 (`0` OOM, `32/32 MH32` across all 4 configs), delivering **`60.93 tok/s`** CUDA-graphed `1x1` decode (`1.357×` over `v0.6.0`) and **`412.57 tok/s`** `0`-drift Adaptive-`K` speculative decode (`4/4` configs `0`-drift, `0` lower recompute; `9.94×` mean / `21.61×` diff synthesis on E2B).
3. **Calibrated System-1 `/v1/judge` & Contrastive `L-8` Introspection:** Sliced `lm_head` + zero-cat Triton block-diagonal Pool 1 FlashAttention achieves **`57.093 ms`** (`1q @ 32K`, `2.348×` vs eager+full) and **`218.197 ms`** (`16q @ 32K`, `13.637 ms/q`, `5.481×` vs pre-grouped, **`0.0` cross-question bleed**), **`95.50%` accuracy / `ECE = 0.02906`** on 300 real agent decisions, **`100.00%`** zero-CoT salient `.kvlayer` override accuracy (`conflict60` & `unseen64`, `0` stale leaks), **`99.793%`** managed-token reduction at `1.0000` parity solve rate in our 3-mode gateway, **`9,358.74×`** faster zero-token latent `L-8` hops (`0.26655 ms` vs `2,494.559 ms`, `0` decode tokens), and `v0.9.0` InfoNCE contrastive `L-8` projection lifting held-out Recall@8 to **`100.00%`** (`46.88%` untrained Procrustes / `56.25%` v0.8.4 reference) with **`0.2825 ms`** Int8 CPU MaxSim (**`121.4×`** speedup).
4. **3-Archetype `LongBench-v2` Matrix & Mutable Worldstate MMU:** Full **`100/100`** `THUDM/LongBench-v2` validation across all three KV archetypes (`google/gemma-4-26B-A4B-it` **`53.0%`** vs `50.0%` `128K` BF16 at **`46.95×`** G4 TTFT / `74.99×` A100 TTFT in `v0.5.2` `49.0%`; `Qwen2.5-Coder-7B` **`35.0%`** vs `32.0%` BF16 at **`4.51×`** TTFT with `254×` `k_proj.bias` KL debiasing; `DeepSeek-V2-Lite` **`21.0%`** vs `26.0%` BF16 MLA at **`2.25×`** TTFT; all paired McNemar `p > 0.22`). On a live **25-commit evolving repository**, incremental KVHawk reaches **`85.0%`** vs `75.0%` full BF16 (**`+10 pp`**, **`0/50` stale leaks**, `3.71×` workday speedup); Pointer-Splice FSM editing achieves **`100.0%`** apply rate, **`65.22%`** output token cut, and **`9.19×`** FCD reduction at `L=512`; and `MVCCSwarmCoordinator(max_rebase_depth=3)` bounds multi-agent drift alongside **`AUROC = 1.000000`** (`5/5` attacks caught, `0%` clean FPR, `0.2326 ms` scan) + **`1024/1024`** BlockJack MAC verification.
5. **POSIX CoW `fork()` Scheduler, Live `vLLM 0.34.0`, Cross-Model Teleportation & 1.1T `Amazon-FMR/Ergo`:** `CoWKVTree` executes **`25.1–44.3 µs`** `fork()` with **`19.46×`** VRAM cut at `N=32` (`875 MiB` vs `16.63 GiB` prefix-broken BF16 OOM on 22 GiB L4), **`16/16`** zero bleed, and **`0.0000 MiB`** rollback leak. Live **`vLLM 0.34.0`** on A100-40GB integrates `KVHawkVLLMConnectorV1` (`1024/1024` BlockJack, `5.12×` KV HBM, `1.51×` post-eviction TTFT; live paged 3-bit offload `bd5ac6d` verification in progress). Play 2 cross-model escalation (`Qwen2.5-Coder-1.5B -> 7B`, `arXiv:2608.03893`) breaks the `0.0%` linear-projection wall to **`93.8%`** overall / **`100.0%` @ 8K** at **`3.88×–5.56×`** speedup via multi-layer `K_tel=0.9633` sparse routing. Finally, Track 3 executes all **`64/64` layers** of the **1.1-trillion-parameter `Amazon-FMR/Ergo`** MoE model on a **single 22 GiB L4** (`19.71 GiB` peak VRAM, `13.04 GiB` disk), matching BF16 **`5/8 == 5/8` (`62.5%`)** with **`8/8` (`100.0%`)** MCQ and `262K`-vocab top-1 agreement (`KL = 0.066`, `4.923×` Global NoPE compression, `94.87%` peak 1-layer-ahead router lookahead, `34.0×` B=1 / `6.81×` B=8 active-expert DMA cut). Every empirical limitation — including `8K` Flat RAG's `58.0%` lead on LongBench-v2 and the legacy `16q <= 135 ms` L4 miss — is disclosed unfiltered in Section 7.
6. **`v0.7.1` Seam Repair, Cross-Checkpoint KV Transfer & Runtime Block-Table Security:** `KVH-042` HYPIC seam-window recompute lifts LongBench-v2 Arm 3 to **`53.0%`** (beating `128K` BF16's `50.0%` at **`46.95×`** same-GPU TTFT) while recomputing only **`17.99%`** median context — yet still trails `8K` Flat RAG (`58.0%`, `-5.0 pp`, `p = 0.3833`). Closed-form Ridge-KV lifts `E2B` PT→IT needle reuse from `62.5%` to **`87.5%`** but remains strictly `BLOCKED_FCD_ROT`; the `KVH-045` FCD gate catches a cross-size `E2B → 26B-A4B` transfer whose `93.75%` continuation agreement masks `0/16` needle recall; BlockJack MAC + KVGuard catch **`5/5`** live CUDA fault classes at `0/2,010` false positives; and RefineKV runs **`2.943×`** faster than SDPA at `32K` while still trailing our custom Split-K kernel (Sections 6.3–6.4).

---

## 1. Introduction & Architectural Thesis

Modern LLM serving architectures inherit a flat-memory abstraction: every request materializes its working context as an ephemeral, sequence-ordered BF16/FP16 KV cache via `O(L^2)` prefill or prefix-hash caching (`PagedAttention`/vLLM [Kwon et al., 2023], FlashAttention [Dao et al., 2022; Dao, 2024]). While effective for short, static prompts, monolithic KV caches break down on long-horizon coding and enterprise agentic workflows for three structural reasons:

1. **Prefill & Bandwidth Collapse at Repository Scale:** Re-prefilling `128K` tokens of a frozen `26B-A4B` MoE model takes `20.16 s` on Blackwell `G4` and `56.09 s` on `A100-SXM4-80GB`. Even persistent BF16 NVMe offloading (`galahad-kv`, `arXiv:2610.10845`, `50M` tokens) achieves only `2.8×–4.3×` speedup on static read-only prompts and cannot mutate individual code blocks mid-generation without invalidating downstream prefix hashes (NVIDIA `NOOA`, `arXiv:2611.34147`).
2. **Empirical Falsification of Weight-Space Context Distillation (`ΔW*`):** A natural alternative is compiling repository context into parameter-efficient weight deltas (`ΔW*` LoRA / hypernetworks). In our leak-free Kill Suite v2 falsification (`120` held-out queries on `NVIDIA L4`, `0/48` leak audit), distilling unseen `64K–256K` repositories into FFN-only LoRA adapters (`r ∈ {8, 16, 32}`) **failed 6 of 8 engineering gates** (`NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1`): chunk-only recall collapsed to `2/108 (1.85%)`, zero-context Axis B compositional recall fell to `2/48 (4.17%)`, base instruction following degraded from `90% → 80%` (single adapter) and `70%` (summed `ΔW_A + ΔW_B`), and even hybrid `ΔW* + 4K KV` (`80/120 = 66.67%`, Axis B `29.17%`) lost decisively to pure `4K` multi-hop KV paging on frozen weights (`96/120 = 80.00%`, Axis B `52.08%`) by **`-13.33 pp` (`p = 0.000402`)** overall and **`-22.91 pp` (`p = 0.007385`)** on Axis B.
3. **Rotary Coordinate Drift & Attention-Sink Fragility:** Simply concatenating post-RoPE cached blocks corrupts relative positional geometry [Su et al., 2024] (`PACE`, `arXiv:2611.10240`), while extracting independent blocks without `<bos>` attention sinks [Xiao et al., 2024] or quantizing early sink tokens induces attention collapse (`KVH-027`, `arXiv:2611.30027`).

**Core Architectural Thesis.** *Context should be managed like a copy-on-write operating-system virtual memory and mutable worldstate engine, not ephemeral RAM and not fine-tuned weights.* KVHawk decomposes frozen-weight LLM memory (`0` weight updates) into four orthogonal OS subsystems:

- **Quantization as the Page Format (`.kvimage`):** Repositories and corpora are compiled offline into content-addressed, Merkle-attested Pre-RoPE 3-bit KV pages across all three attention archetypes — Hybrid `K==V` (Gemma 4), Dual-KV GQA with zero-byte `k_proj.bias` debiasing (Qwen2.5-Coder), and MLA `c_KV + k_pe` (DeepSeek-V2-Lite, `MLA_3B_FP16KPE` default) — plus Global NoPE 1.1T MoE (`Amazon-FMR/Ergo`), paired with a Zero-PyTorch CPU index (`Voronoi + rotated Q4 + Level-0 bitsets + Tree-sitter AST CSR`).
- **Pre-RoPE + Pointer-Splice + MVCC as the MMU (`.kvlayer`):** Fused SRAM Triton kernels relocate arbitrary block subsets to exact target RoPE coordinates without re-running transformer prefill. Live edits, git diffs, and multi-agent mutations apply as O(1) tombstones, bounded `<= 32`-token salient errata (`arXiv:2606.17107`), FSM-constrained Pointer-Splice opcodes, and `MVCCSwarmCoordinator(max_rebase_depth=3)` conflict-checked overlays over two-pointer Pool 0/Pool 1 slabs compacted asynchronously in the background with `0` foreground stalls.
- **Sub-50 μs `fork()`/`rollback()` as the RLVR Process Scheduler (`CoWKVTree`):** POSIX copy-on-write page tables spawn isolated trajectory rollouts in `25.1–44.3 µs` with shared base KV pages and `0.0000 MiB` rollback leak, backed by `KVHawkVLLMConnectorV1` (`vLLM 0.34.0`) and `1024/1024` BlockJack MAC verification.
- **Multi-Layer Key-Routed Sparse Recompute as Cross-Model Escalation & System-1 Control:** Read-only `L-8` contrastive introspection (`100.00%` held-out Recall@8, `0.2825 ms` Int8 CPU MaxSim), local `24 GB` `26B-A4B` `/v1/judge` (`57.093 ms` `1q @ 32K`), and multi-layer `K_tel` sparse recompute (`Qwen2.5-Coder-1.5B -> 7B`, `93.8%` overall / `100.0%` @ 8K, `arXiv:2608.03893`) let small models escalate directly to larger models without full cold prefill.

---

## 2. Virtual Memory Storage & Zero-Copy Paging Architecture

### 2.1 Zero-PyTorch CPU Indexing (`1.522B` Tokens in `0.56 GiB` RAM)

KVHawk strictly separates its Tier-3 CPU retrieval oracle (`kvhawk`, `kvhawk-mcp`, `kvhawkd`) from GPU execution: importing core CPU modules never imports `torch`, `triton`, or `transformers`. Each `.kvimage` cartridge stores:
- **Level-0 Token Bitsets (`TokBits`):** `262K`-bucket inverted bitsets (`32 KB`/shard) for exact symbol/identifier pre-filtering.
- **Voronoi + Orthogonal-Rotated Q4 Vector Index:** QR-rotated 4-bit quantized dense embeddings (`BAAI/bge-small-en-v1.5`, `384`-dim ONNX INT8) achieving **`1.1773 B/tok`** total index footprint (`1.071 TiB` projected at `1.0T` unique tokens, fitting on a single `2 TB` NVMe SSD).
- **Tree-sitter AST CSR Symbol Graph & Native Token TLB:** Exact caller/callee traversal and git-diff impact analysis.

In Operation Trillion Stage 1 (`16/16` gates passed), KVHawk indexed **`1,522,038,139`** (`1.522B`) real unique tokens (`1,020,001,867` unscoped code across `13` cartridges + `502,036,272` FineWeb-Edu tokens) inside **`0.5594 GiB` (`573 MiB`)** Zero-PyTorch RSS (`134.12 ms` p50 end-to-end CPU route, `95.27 ms` cold mmap, `85.71%` Tier-1.5 R@5 on `1.02B` code, `90.0%` R@5 on `502M` FineWeb-Edu, `100.0%` Class D live override accuracy). High-throughput C++17 ingestion (`native_ingest`) + BF16 embedding reached **`929,942 tok/s`** on Blackwell `G4` and **`913,010 tok/s`** pure-JAX on `TPU v5e-1` (`0.999958` parity).

### 2.2 Pre-RoPE 3-Bit `K==V` Storage & `LowRAM` `pure3b_lloyd_max`

Gemma 4's hybrid attention architecture aligns natively with Pre-RoPE virtual memory [Google DeepMind, 2026]:
- **`Gemma 4 E2B` (`35` layers):** Only `3` unique global layers (`L4, L9, L14`, `head_dim=512`, `rot_dim=128`, `75%` NoPE) are materialized; upper global layers (`L19, L24, L29, L34`) share KV buffers, yielding `1,164–1,170 B/tok` on NVMe (`1,175.82 MiB` active VRAM at `1,048,576` continuous dense tokens, `26.47×` decode speedup, `4/4` single- and multi-needle recall).
- **`Gemma 4 26B-A4B MoE` (`30` layers):** `25` sliding layers (`W=1024, d=256`) and `5` global layers (`[5, 11, 17, 23, 29]`, `D=512, GQA=8`) with `attention_k_eq_v=True`. Live weight inspection across all 5 global layers confirms `k_norm.weight` condition number **`= 1.000`** and single-buffer reconstruction cosine **`0.98258`** (`cfg_A`) / **`0.98253`** (`cfg_B`/`cfg_C_untied`) / **`0.98250`** (`cfg_C_tied`) (`≈ 0.9826`, well above the `0.965` parity gate). Storing ONLY 3-bit Pre-RoPE `V` reduces NVMe and HBM I/O to **`1,940 B/tok`** (`2.01×` smaller than dual `K+V`), reconstructing `K = RoPE(V_unpack * k_norm.weight)` on-the-fly in Triton SRAM via Kronecker-FWHT (`H_16 × H_32`) + partial `ROT_16` rotation (`35.16×` isolated kernel speedup on A100, `46.90×` on T4, `0.0` exact diff), avoiding the extraction failure modes of low-rank Key SVD (`YAKV`, `arXiv:2604.08426`).

**Dropping 1-Bit QJL via `LowRAM` `pure3b_lloyd_max` (`arXiv:2611.07025`).** Following `LowRAM` — which demonstrates that 1-bit QJL inner-product residual variance in TurboQuant [Zandieh et al., 2025] is amplified exponentially by Softmax and matches upstream vLLM dropping 1-bit QJL in favor of pure Lloyd-Max quantization — KVHawk implements `k_codec_mode="pure3b_lloyd_max"` (pure 3-bit 8-centroid Lloyd-Max, zero QJL sign plane, identical `192 B`/head footprint, halving FWHT passes `8 → 4`). On live `NVIDIA L4` silicon:

| Model & Evaluation | `2b_qjl` (`2b` MSE + `1b` QJL) | `pure3b_lloyd_max` (0 QJL) | Speedup / Parity |
| :--- | :---: | :---: | :---: |
| `Gemma 4 E2B` — `128K` 1-layer Repack | `5.91 ms` | **`3.82 ms`** | **`1.55×` faster** (`< 14.6 ms` gate) |
| `Gemma 4 E2B` — 8-Needle Hunt-3 (`15,852` tok, incl. `HTTP_100_CONTINUE`) | `8/8` strict exact | **`8/8` strict exact** | Exact parity (`"100"`) |
| `Gemma 4 26B-A4B` — `128K` `K==V` 1-layer Repack (`cfg_C_untied`) | `12.37 ms` (`12.18 ms` pass 2) | **`9.17 ms`** (**`7.94 ms`** pass 2) | **`1.35×–1.53×` faster** |
| `Gemma 4 26B-A4B` — `64K` Needle QA (`65,509` tok, `HAWK-7391-ZETA`) | Found (`1.77 tok/s`) | **Found (`1.93 tok/s`)** | Exact parity (`+9%` decode) |

### 2.3 `KVH-025` Single-Row `640`-Dim `K=V`, Partial-128 Repack & `KVH-027` BF16 Sink Guard

Exploiting Gemma 4's global `K=V` + `partial_rotary_factor=0.25` (`D=512, R=128, NoPE=384`) geometry (`arXiv:2611.23035`), **`KVH-025`** packs each global KV token into a single **`640`-dim row** (`row[:128] = K_rot`, `row[128:640] = V`, where the 384 NoPE dims of `V` serve zero-copy as `K_nope` with `k_norm.weight` folded directly into `Q` inside the Triton CTA prologue). This cuts global KV VRAM by an exact **`1.60×` (`-37.5%`)** (`536.87 MB → 335.54 MB` at `131K`). Keeping `v0..v3` in native BF16 registers across softmax with a fused 2-launch Split-K Triton reduce kernel yields the following live `NVIDIA L4` (`sm_89`) decode latencies (`H_q=16, H_kv=2, D=512, R=128`, BF16):

| Layout | `kv_len` | Single-Row VRAM | Dual-KV VRAM | Pre-Fix SR (ms) | **Fused Split-K SR (ms)** | Dual-SDPA (ms) | Dual-Triton (ms) | **vs SDPA** | **vs Dual-Triton** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_neox` | `8,192` | `20.97 MB` | `33.55 MB` | `1.0035` | **`0.3901`** | `0.7148` | `0.3420` | **`1.832×`** | `0.877×` |
| `gemma4_neox` | `32,768` | `83.89 MB` | `134.22 MB` | `3.4867` | **`1.0455`** | `2.8385` | `1.0547` | **`2.715×`** | **`1.009×`** |
| `gemma4_neox` | `65,536` | `167.77 MB` | `268.44 MB` | `6.6929` | **`1.5943`** (`105.24 GB/s`) | `5.5613` | `1.6916` | **`3.488×`** | **`1.061×`** |
| `gemma4_neox` | `131,072` | `335.54 MB` | `536.87 MB` | `13.0058` | **`3.7888`** | `11.0408` | `4.3325` | **`2.914×`** | **`1.144×`** |
| `prefix` | `8,192` | `20.97 MB` | `33.55 MB` | `1.0066` | **`0.4035`** | `0.7987` | `0.3522` | **`1.980×`** | `0.873×` |
| `prefix` | `32,768` | `83.89 MB` | `134.22 MB` | `3.2164` | **`1.0148`** | `2.8160` | `1.0496` | **`2.775×`** | **`1.034×`** |
| `prefix` | `65,536` | `167.77 MB` | `268.44 MB` | `6.1409` | **`1.8166`** | `5.5859` | `1.8340` | **`3.075×`** | **`1.010×`** |
| `prefix` | `131,072` | `335.54 MB` | `536.87 MB` | `11.9337` | **`3.6854`** | `11.0275` | `4.2691` | **`2.992×`** | **`1.158×`** |

**Partial-128 3-Bit Paging & `KVH-027` 4-Token Exact BF16 Sink Guard.** Leaving the 512-dim 3-bit `V` payload 100% bitwise untouched from disk and repacking ONLY the `128` rotary dims (`4.0×` fewer dims) eliminates double-quantization drift on real `Gemma 4 E2B L4` K-streams: cosine jumps from **`0.951622`** (naive double-quant) to **`0.982807`** (`rot16`, `+0.031185`, `4.55×` compression vs dual BF16) and **`0.980930`** (`rot3`, `+0.029308`, **`8.39×`** compression). Protecting the first `n_bf16_sinks=4` tokens in exact unquantized BF16 (`KVH-027`, inspired by `arXiv:2611.30027`) reduces sink K/V max error to **`0.0` / `0.0`** (vs `0.0412 / 0.6344` K/V on real E2B `K`-stream and `0.9383 / 0.9383` on real E2B `V`-stream; and vs `34.0000 / 33.9483` under `50×` `26B-A4B` sink spikes, where decode attention cosine recovers from **`0.861516` → `0.999863`** and max error drops from `227.0` → `0.086`).

### 2.4 Two-Pointer `.kvlayer` Swap, Background KV-LSM Compactor & Zero-CoT Salient Errata

KVHawk's two-pointer Triton decode kernel (`triton_twoptr_attn.py`) splits attention across an immutable **Pool 0** (`.kvimage`/`.kvlayer` slab) and a mutable **Pool 1** (active query/decode tail) merged via exact online softmax. On live Blackwell `sm_120` (`2,000` swaps/geometry, `N_paged=2048 + N_active=1024`), swapping or rolling back Pool 0 completes in **`410 ns`** (`D=512, K==V`, `26B-A4B`) and **`420 ns`** (`D=256, K!=V`, `E2B`) with **`0.0` exact diff** vs single-slab Split-K and **`pool1_data_ptr_unchanged == True`** (`2.40×–2.65×` faster BF16 attention on `26B-A4B`).

To sustain continuous live repository mutations without foreground stalls, **`BackgroundKVLSMCompactor`** (`kv_lsm_compactor.py`) pairs lock-free immutable `KVSlabGeneration` snapshots for foreground readers with dirty-only background re-extraction and atomic mid-compaction LSM memtable merges. Wired live to a CUDA `TwoPointerModelKVCache` across `Gemma 4 E2B` global layers `[4, 9, 14]` under **`500` concurrent mutations** + 3 foreground reader threads (`294,375` reads, `0.00179 ms` p50):
- **`7`** live GPU Pool-0 swaps (`8` dirty-only extractions, `non_dirty_blocks_extracted = 0`), **`swap_pool0_slab` p50 = `13,405 ns` (`13.4 μs`)**, p95 = `21,695 ns` (`21.7 μs`).
- **`stale_reads = 0`**, **`lost_writes = 0`**, **`read_your_writes_failures = 0`**, **`pool1_data_ptr_changes = 0`**, **`final_erratum_count = 0`**, **`final_tombstone_count = 0`** (`88` tombstones reclaimed, `6` mid-compaction merges, `10/10` live GPU Two-Pointer decodes finite).

**Zero-CoT Salient `.kvlayer` Errata (`arXiv:2606.17107`).** Prior to compaction, tombstoning an outdated block alone leaves Pool 0 context priors dominant under single-pass zero-CoT evaluation (`Models Take Notes at Prefill`, `arXiv:2606.17107`). Appending a bounded `<= 32`-token salient override erratum (`[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK ...]`) produces dramatic recovery on live `NVIDIA L4` `26B-A4B` `/v1/judge`:

| Split | `none` (No Erratum) | `dry` (`<= 32` tok) | **`salient`** (`<= 32` tok) | Max Erratum Tok | Stale Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`conflict60`** (`30 bool` + `30 choice`) | `1.67%` (`1/60`) | `25.00%` (`15/60`) | **`100.00%` (`60/60`)** | `8` | **`0`** |
| **`unseen64`** (`64` held-out pairs) | `0.00%` (`0/64`) | `7.81%` (`5/64`) | **`100.00%` (`64/64`)** | `21` | **`0`** |

---

## 3. Local `24 GB` 26B-A4B Execution & Speculative Acceleration

Running `google/gemma-4-26B-A4B-it` (`47.00 GiB` BF16; `90.5%` of weights in `128` routed MoE experts, `top_k=8`) on a single `24 GB` GPU (`NVIDIA L4`, `22.034 GiB` usable VRAM) requires streaming shard-by-shard quantization (`load_gemma4_26b_w4a16_streaming`) that never materializes the full BF16 checkpoint. KVHawk quantizes routed MoE experts and optionally attention/shared-MLP projections to symmetric `W4A16` (`group_size=128`) and `lm_head` to `W8A16`, while keeping **100% of routers and RMSNorm layers strictly in BF16** (`router_dtypes = [bfloat16]`, `norm_dtypes = [bfloat16]`).

### 3.1 `v0.6.1` Fused L4 Kernels & Single Shared CUDA Graph Pool

In `v0.6.0`, unfused per-layer W4A16 GEMVs averaged `~93 GB/s` on L4 (`300 GB/s` peak HBM), landing at `44.91 tok/s` (`cfg_C_untied`). Six surgical kernel upgrades in `v0.6.1` (`src/kvhawk/gemma4_26b_engine.py`) closed the bandwidth gap without adding a single byte of extra weight VRAM:
1. **Zero-Extra-VRAM Deepcopy-Safe Fused `QKV` & Shared `gate_up`:** Packs sliding `q+k+v` (`25` layers, `2816 → 8192`), global `K==V` `q+k` (`5` layers, `2816 → 9216`), and shared `gate+up` (`30` layers, `2816 → 4224`) into contiguous `W4A16SymLinear` modules, rebinding original modules as zero-copy row views via `types.MethodType` (`0` extra VRAM; `cfg_C_untied` exact `13.8519 GiB` weights).
2. **Split-K W4A16 GEMV & TensorCore Matmul:** Eliminates `2×` duplicate packed-byte loads and `64×` duplicate scale loads, unpacks INT4 directly into BF16 (`[-7, +7]` exact), applies post-`tl.dot` FP32 group scaling, and stores directly in BF16 (`3.87×` on `sliding_qkv_fused` `M=1` at `204.4 GB/s`; `3.65×–4.15×` at `M=320`).
3. **Split-K Static-Grid MoE GEMV & Full-Group `BK=128` Grouped-Expert Kernel:** Zero-spill 1D register accumulation for `M=1` (`258.9 GB/s` on `moe_gu`), and `BLOCK_M=32, BLOCK_N=64, BLOCK_K=128` (1 full quantization group per K-tile) for `16q` (`M=320`), cutting `moe_gu` from `3.1815 ms → 1.4416 ms` (**`2.21×`**, `-21.5 ms` across 30 layers).
4. **Unified CUDA-Graph-Safe Triton GQA (`C ∈ {1, 5, 9, 17, 33}`):** Exact FP32 online softmax scanning only valid sliding/global ranges, replacing PyTorch Math SDPA fallback on `head_dim ∈ {256, 512}` for `0`-drift speculative verification.
5. **Fused Single-Kernel Triton `Gemma4RMSNorm`:** Patches all **`331`** norm modules (`with_scale=True/False`) via `types.MethodType`, collapsing `~1,986` PyTorch norm launches/token to `331`.
6. **Single Shared `torch.cuda.graph_pool_handle()`:** Unifies all **7** captured shapes (`decode_c{1,5,9,17,33}`, `runner_1q_0`, `runner_16q_1`) under `pool_allocations == 1` (`all_entries_share_single_pool == true`).

### 3.2 Four-Config Live `NVIDIA L4` Verification & `0`-Drift Speculation

| Config (`google/gemma-4-26B-A4B-it`) | Weight GiB | Peak @ `32K` / `128K` KV (`v0.6.0`) | `v0.6.0` `1x1` (`tok/s`) | **`v0.6.1` `1x1` (`tok/s`)** | **`v0.6.1` CG Adaptive-`K` (`tok/s`)** | `0`-Drift (`exact_match`) | `MH32` Exact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cfg_A`** (W4 experts + BF16 attn/mlp/head) | `15.4385` | `15.606` / `15.962` | `30.54` | **`35.07`** (`1.148×`) | **`332.29`** (`9.48×` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |
| **`cfg_B`** (+W4 attn/shared + BF16 head) | `13.1639` | `13.429` / `13.785` | `39.92` | **`49.75`** (`1.246×`) | **`368.45`** (`7.41×` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |
| **`cfg_C_untied`** (+W4 attn/shared + W8 head) | `13.8519` | `14.165` / `14.522` | `44.91` | **`60.93`** (**`1.357×`**) | **`412.57`** (`6.77×` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |
| **`cfg_C_tied`** (+W4 attn/shared + W8 tied) | `12.4769` | `12.838` / `13.195` | `44.75` | **`57.68`** (`1.289×`) | **`383.55`** (`6.65×` vs `1x1`) | **`True`** (`0` drift) | **`32/32`** |

**Cartridge-Backed Block Speculation & Gate A3 `commit_kv=True` (`0` Lower Recompute).** Complementary to multi-token prediction heads (`G-MTP`, `arXiv:2611.25813`), KVHawk drafts code and diff suffixes in **`3.265 μs`** p50 directly from active `.kvimage`/`.kvlayer` blocks (`ActiveCartridgeSuffixDrafter`), verifies `C = K + 1` tokens in ONE parallel pass, and rolls back rejected tails in **`O(1)` (`recomputed_lower_tokens == 0`, `stale_tombstone_drafts == 0`)**. Gate A3's near-tie `C=1` guard with `commit_kv=True` guarantees **`0`-drift** exact greedy parity across all 4 `26B-A4B` configs (`332.29–412.57 tok/s` CUDA-graphed) and delivered **`9.94×` mean / `21.61×` (`617.91 tok/s`) diff synthesis speedup** on live Blackwell `E2B` (`640/640` exact tokens, `alpha_bar = 11.5348`, up to `25.60` on unified diffs).

---

## 4. Open System-1 `/v1/judge`, `L-8` Introspection & Unified 3-Mode Gateway

### 4.1 `POST /v1/judge`: `26,000×` `lm_head` Slicing & Zero-Cat Block-Diagonal FlashAttention

Agentic workflows repeatedly ask fast structured questions (`Bool`, `Choice`, `Score`) over a pinned `32K` repository context. `POST /v1/judge` avoids full-vocabulary projection (`262,144` logits) by slicing `lm_head[answer_ids]` (`~10` tokens → **`~26,000×` projection reduction**) and executes batched `16q` (`320`-token) Pool 1 evaluations via a zero-cat, zero-mask-matrix Triton block-diagonal sliding FlashAttention kernel (`_fused_sliding_judge_attn_kernel`, `1.42×` `1q` / `1.48×` `16q` per-layer speedup across all 25 sliding layers) inside the same shared CUDA graph pool (`peak VRAM = 15.130 GiB`):

| Metric (`cfg_C_untied`, Pinned `32,768`-Token Pool 0, Live L4) | `v0.6.0` Pass 1 (Pre-Grouped) | `v0.6.0` Pass 2 (`9105055`) | **`v0.6.1` Live L4** | Speedup / Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **`1q` (`20` tok) CUDA-Graphed Sliced p50** | `116.287 ms` | `92.079 ms` | **`57.093 ms`** | **`2.348×`** vs `134.057 ms` eager+full (`1.613×` vs v0.6.0) — **PASS `<= 70 ms`** |
| **`16q` (`320` tok) CUDA-Graphed Sliced Total p50** | `1,195.876 ms` (`74.74 ms/q`) | `403.855 ms` (`25.241 ms/q`) | **`218.197 ms`** (**`13.637 ms/q`**) | **`5.481×`** vs Pass 1 / **`1.851×`** vs Pass 2 — **PASS `< 220 ms`** (legacy `<= 135 ms`: **HONEST MISS**) |
| **`16q` Adversarial Slot-0 Cross-Question Bleed** | `0.0` | `0.0` (`0.0` logit) | **`0.0`** (**`0.0` logit**) | Exact `0.0` isolation (`solo_vs_batch = 0.095246`) — **PASS** |

On our frozen **300-case real agent-decision suite** (`100` stratified val → `200` held-out test, zero leakage, SHA-256 `eaaa4e86...`), scalar post-hoc temperature calibration (`T* = 1.8885`) reduced test ECE from `0.03903` to **`0.02906`** (`<= 0.03` PASS) at **`95.50%` held-out accuracy (`191/200`)** (`bool`: `87.88%` [`58/66`], `choice`: `98.51%` [`66/67`], rubric-anchored `score`: `100.00%` [`67/67`]).

### 4.2 Read-Only `L-8` Introspection, `< 1 MiB` Sidecars, Zero-Token Latent Hop & `KVH-028` FCA

Aligning with mid-depth representation scorers (`arXiv:2611.02230`) and self-supervised working-set prediction (`Self-WSP`, `arXiv:2611.28833`), KVHawk attaches strictly read-only `< 1 MiB` probes to residual layer `L-8` (`0.0` base logit drift):

- **3-Head `L-8` WSM Hop Probe (`hop_probe.py`, `0.1882 MiB`, `0.055 ms` CPU):** Val-selected from a 144-config sweep (`0` test leakage), clearing **`6/6` held-out heads `>= 0.82` AUROC**: `0.8977` mean on `KVShareArena` (`arXiv:2609.10266`, `420` cases: `0.9474` `p_sufficient`, `0.8442` `p_hop_flips`, `0.9016` `p_escalate`) and `0.9074` mean on `Axis B` (`420` cases: `0.9296`, `0.8624`, `0.9302`), `0.9683` in-distribution val.
- **Multi-Cartridge `< 1 MiB` Retrieval Expert Sidecars (`cartridge_sidecar.py`, `0.1521 MiB`):** Per-cartridge query adapters lift held-out R@5 by **`+10.00 pp`** on `redis` (`79.38% → 89.38%`) and **`+7.50 pp`** on `linux-core` (`78.75% → 86.25%`) with **`0.00%` simultaneous-mount interference**, `0/12` stale reads, `0.17906 ms` CPU fan-out, and **`91.00%` (`364/400`)** vs `68.50%` (`+22.50 pp`) multi-cartridge `L-8` arbitration accuracy.
- **Zero-Token Latent `L-8` Memory Paging (`v0.7.0`, `latent_hop_projector.py`):** Projects `h_{L-8}` directly into `384`-dim `.kvimage` embedding space via a **`354,705 B` (`346.39 KiB` / `0.3383 MiB`)** pure-NumPy bottleneck MLP (`bottleneck_dim=96`, `0.0` logit drift, **`0` decode tokens**). Trained on `240` multi-hop trajectories across 4 Python repos (`rich`, `httpx`, `fastapi`, `jinja`; val `23` on `attrs`) and evaluated strictly zero-shot on 2 completely unseen repos (`pallets__click` + `psf__requests`, `80` queries, `0` repo/file/symbol overlap): **`Recall@5 = 0.3750`** (`+0.1500` / **`1.67×`** vs `0.2250` random, `+0.3750` vs `0.0` Hop-1-only), `Recall@10 = 0.6125`, **`MRR = 0.2323`** (`1.68×` random), **`12/80` (`15.0%`)** end-to-end wrong-to-right answer flips, in **`0.26655 ms` p50** (`0.12177 ms` proj + `0.14478 ms` ret) vs `2,494.559 ms` for a 32-token text `[HOP_QUERY]` (**`9,358.74×` faster**).
- **`KVH-028` FCA Stair Position Schedule (`arXiv:2611.32423` + `PACE` `arXiv:2611.10240`):** Assigns identical bounded stair base positions (`base_pos = 8,192 <= max_rope_gap = 8,192`) to `M=16` parallel `512`-token spans + `16` query probes (`active=8,448`, `total=41,216`) over a `32,768`-token Pool 0, preventing PACE rotary drift while guaranteeing **`0.0` cross-span bleed** across all 15 sibling spans under a `9,727.42`-delta adversarial perturbation of span 7 (live CUDA `block_sparse` vs `dense_mask` diff `0.003906`).

### 4.3 Gear-1 Zero-Copy DMA & Unified 3-Mode OpenAI/Anthropic Gateway

KVHawk exposes a drop-in OpenAI/Anthropic-compatible gateway (`gateway.py`, `server.py`) supporting `local_only`, `managed_hybrid`, and `managed_only` modes plus Gear-1 zero-copy DMA block retrieval (`/v1/dma/blocks`). Driven live by the calibrated `26B-A4B` `System1JudgeEngine` across a **100-turn replay**, `managed_hybrid` resolved **`82/100`** routine turns locally and escalated **`18/100`** cross-repo architectural turns with compact DMA slices, slashing managed frontier tokens from **`834,008 → 1,728`** (**`99.793%` managed token cut**) at exact **`1.0000` parity solve rate** (`1.0000` baseline vs `1.0000` hybrid).

---

## 5. Multi-Tenant & Supply-Chain Cartridge Security

Shared KV caching introduces two distinct attack surfaces: online cross-tenant prefix hijacking (`HijackKV`, `arXiv:2607.19957`) and block-table/supply-chain KV poisoning (`BlockJack`, `arXiv:2611.25945`). KVHawk implements defense-in-depth across four layers:

1. **Tenant-Salted Content Addressing & RBAC Isolation:** Every cartridge block key and sidecar tag binds `SHA256(tenant_salt || payload_bytes)` (`TenantIsolationError` on cross-tenant access), complemented by strict HTTP header/RBAC tenant enforcement in `kvhawkd` and `gateway.py`.
2. **RFC-6962 Domain-Separated Merkle Attestation (`kv_attestation.py`):** Every block leaf (`0x00 || block_id || cleartext_sha256 || kv_payload_sha256 || k_norm_mean || k_norm_max || tenant_salt_id`) rolls up via domain-separated internal nodes (`0x01 || left || right`) into a 32-byte `merkle_root` [Laurie et al., 2013] signed with constant-time HMAC-SHA256 (`hmac.compare_digest`), enabling `O(log N)` inclusion proofs.
3. **`O(1)` Mount-Time Cryptographic Spot-Check & Pure-NumPy `KVPoisoningSentinel`:** At mount time, KVHawk verifies Merkle proofs and re-extracts `K` sampled blocks on live silicon (`min_cosine >= 0.99`), while `KVPoisoningSentinel` runs vectorized OOD norm/kurtosis/energy-ratio/non-finite checks across quantized `k_norm`/`r_norm` statistics. Evaluated on **128 live `Gemma 4 E2B` global layer `L4` 3-bit TurboQuant blocks** (`64` calibration, `64` held-out clean, `40` adversarially poisoned):
   - **`5/5` (`100%`) attack classes detected:** (1) 1-bit payload flip (Merkle proof rejected + spot-check failed), (2) swapped block IDs (`[3, 19]` caught), (3) `100×` cosine-preserving attention-sink norm spike with rebuilt Merkle root & spoofed metadata (`16/16` flagged + spot-check failed on real payload norms), (4) `NaN`/`+Inf` poison (`[7, 11]` flagged), and (5) forged HMAC signature (1-nibble tamper & wrong key both rejected).
   - **Held-out Sentinel Metrics:** **`AUROC = 1.000000`**, **`TPR = 1.0000` (`40/40`)**, **`clean_FPR = 0.0000` (`0/64`)**, live GPU spot-check **`min_cosine = 1.000000`**, and **`0.2326 ms` p50** (`0.4747 ms` p99) 64-block scan latency.
4. **Relationship to `BlockJack` (`arXiv:2611.25945`):** While `HijackKV` targets shared prefix content and our Merkle + Sentinel layer authenticates immutable `.kvimage` blocks and detects latent payload tampering, `BlockJack` highlights active runtime manipulation of paged block-table index mappings in multi-tenant serving schedulers. Binding logical-to-physical block-table entries with per-request ephemeral MACs is tracked as a primary security hardening step in Section 7.

---

## 6. Empirical Evaluation & External `THUDM/LongBench-v2` 4-Arm Shootout

### 6.1 Internal End-to-End Suites: Kill Suite v2, RustHawk & Linux `v7.3.6` Kernel Dogfood

- **Kill Suite v2 — Incumbent Dynamometer (`1.02B` Real Code, Identical `NVIDIA L4`):** KVHawk (`85.71%` R@5, `0.5594 GiB` RSS, `100%` Class D, `8/8` Gate B) completed post-route QA in **`795.56 ms` p50** vs **`7,957.48 ms`** for `FAISS IVFFlat + BM25 + BGE-M3 + raw BF16` (**`10.00×` faster**) and **`8,448.46 ms`** for same-context raw BF16 (**`10.62×` faster**).
- **Kill Suite v2 — Active `4K` Multi-Hop vs One-Shot `32K` (`NVIDIA A10`, `32Q`):** Replacing one-shot `32K` stuffing (`3/32 = 9.38%`) with an active 2–3 hop `4K` KV paging loop (`<= 2,622` active tokens, `0` new weights) lifted exact match to **`32/32 (100.00%)`** in `1,098.82 ms` p50 (**`+90.62 pp`**, McNemar `29–0`, **`p = 3.73e-9`**).
- **Operation RustHawk Arm 3 (`19/19` `#![forbid(unsafe_code)]` C-to-Rust Gauntlet, Frozen `26B-A4B`, `2,652` Golden `gcc -O2` Vectors):**

| Arm (`google/gemma-4-26B-A4B-it`, `0` Weight Updates) | `#![forbid(unsafe)]` Compile | `clippy -D warnings` | Unified `gcc` Vectors (`/ 2,652`) | `cJSON` (`/ 1,206`) | Borrow Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 — Vanilla Flat Baseline** | `8/19 (42.11%)` | `5/19 (26.32%)` | `531 (20.02%)` | `0 (0.00%)` | `12` |
| **Arm 2 — KVHawk `v0.4.0`** | `15/19 (78.95%)` | `6/19 (31.58%)` | `567 (21.38%)` | `0 (0.00%)` | `5` |
| **Arm 3 — KVHawk Self-Editing `.kvlayer`** | **`19/19 (100.00%)`** | **`12/19 (63.16%)`** | **`1,758 (66.29%)`** | **`881 (73.05%)`** | **`0`** |

- **Real Linux `v7.3.6` `brcmfmac` Kernel Bugfix (`omacom/omarchy#17124`):** Mounted `omarchy-kernel:v0.5.0` (`5,778` blocks, `5` namespaces, `24,112 B` sidecar, `109.5 ms` CPU mount) and synthesized `0681-wifi-brcmfmac-pcie-require-d3-ack-and-valid-intmask-on-resume.patch` over `9` paged blocks (`220/220` exact on `26B-A4B`): `git apply --check rc=0`, Kbuild `pcie.o` (`39,440 B` ELF64) clean, `checkpatch --strict` **`0 errors / 0 warnings / 0 checks`**, standalone C unit test **`5/5 PASSED`**.

### 6.2 External `THUDM/LongBench-v2` `100/100 × 4` Shootout (`google/gemma-4-26B-A4B-it`)

We evaluated frozen `google/gemma-4-26B-A4B-it` (`weight_sha == e8b64611ff6f8ada...`, `0` weight updates, `30/30` Triton FlashAttention layers) on a frozen stratified 100-item manifest (`50` Code Repository Understanding + `50` Multi-Document QA, SHA-256 `10930b0463ceb212...`) from verbatim upstream `THUDM/LongBench-v2` [Bai et al., 2024] (`commit 2e00731f8d0bff23`, strict `compensated=False`, greedy `temperature=0.0`, 100% cross-verified against upstream `result.py`).

**Honest `v0.5.1` `@640` Failure Analysis (`G4 sm_120`, `490` live evaluations):** At `max_new_tokens=640`, KVHawk Arm 3 achieved **`97.56×`** steady-state TTFT speedup over Arm 1 (`206.62 ms` vs `20,156.85 ms`, `8.95 ms` page-in), but scored only **`28.0%`** official accuracy (vs `40.0%` Arm 0, `42.0%` Arm 1, `54.0%` Arm 2; `p = 0.000013` vs Arm 2). Forensic ablations isolated two root causes: (1) missing `<bos>` sinks during independent block extraction — fixing `[bos_id]` (`1:L+1`) + fair `8K` backfill lifted Code Repo verbatim backtick citations from **`38/50 (76%) → 47/50 (94%)`** and parsed-only Code accuracy by **`+9.5 pp`** (`45.7% → 55.2%`), while increasing Code median length by `+105` tokens (`508.0 → 613.0`); and (2) a **`640`-token verbosity cliff** — **`41/41` (`100%`)** of Arm 3's parse failures hit `640` tokens mid-sentence because empty sliding layers triggered longer verification chains (`p50 = 598.0` vs `483.5` on `arm3_bf16`, `+114.5` tokens). Crucially, on the 20-item paired BF16 control, 3-bit `K==V` quantization itself caused **`0` parsed losses** (`61.5%` vs `52.6%` parsed-only; `4/4` discordant BF16 wins were `640`-cap cutoffs).

**Full `v0.5.2` `@1024` Kill-Shot (`A100-SXM4-80GB`, `100/100 × 4` + Paired Controls):** Four targeted fixes — (i) raising `max_new_tokens` to `1024` across all 4 arms, (ii) contiguous `<= 511`-tok `0shot_rag.txt` chunks extracted inside a `left_ctx=256` local neighborhood window (and eliminating synthetic `"Retrieved chunk k:"` boilerplate separators, which cut paired-20 parse failures `5×` [`25.0% → 5.0%`] and added **`+10.00 pp`** [`45.0% → 55.0%`]), (iii) `pure3b_lloyd_max` + `KVH-027` exact BF16 header sinks & live query/decode tail, and (iv) a 30-layer CUDAGraph decode loop verified to `0.0` step-0/step-1 exact-slide logit diff — **doubled Arm 3's official accuracy (`28.0% → 49.0%`, `+21.00 pp`, `27` vs `6` discordant, McNemar `p = 0.000324`)**:

| Arm (`max_new_tokens=1024`, Strict `compensated=False`) | `n` | Overall (`95% CI`) | Easy | Hard | Short `<32K` | Med `32–128K` | Long `>128K` | Code Repo (`50`) | Multi-Doc (`50`) | Parse Fail (`1024` cap) | Parsed-Only Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 0** (`0shot_no_context`) | `100` | `42.0%` (`[33, 52]`) | `61.3%` | `33.3%` | `31.4%` | `44.4%` | `50.0%` | `48.0%` | `36.0%` | `1.0%` (`0`) | `42.4%` (`42/99`) |
| **Arm 1** (`128K` BF16 middle-out) | `100` | **`50.0%`** (`[40, 60]`) | `58.1%` | `46.4%` | `51.4%` | `51.9%` | `47.4%` | `48.0%` | `52.0%` | `10.00%` (`6`) | `55.6%` (`50/90`) |
| **Arm 2** (`0shot_rag`, 8K BF16) | `100` | **`58.0%`** (`[48, 68]`) | `71.0%` | `52.2%` | `57.1%` | `48.1%` | `65.8%` | `60.0%` | `56.0%` | `6.0%` (`6`) | `61.7%` (`58/94`) |
| **Arm 3 v2** (`pure3b`+`BF16-live`+`left256`) | `100` | **`49.0%`** (`[39, 59]`) | `51.6%` | `47.8%` | `54.3%` | `40.7%` | **`50.0%`** | **`52.0%`** | `46.0%` | **`12.00%`** (`12`) | **`55.7%`** (`49/88`) |
| **Arm 3 v2 BF16** (paired `20` control) | `20` | **`55.0%`** (`[35, 75]`) | `62.5%` | `50.0%` | `50.0%` | `50.0%` | `66.7%` | `70.0%` (`10`) | `40.0%` (`10`) | `5.0%` (`1`) | `57.9%` (`11/19`) |

**Key Paired McNemar & Same-GPU `A100-SXM4-80GB` Latency Results:**
- **Statistical Dead Tie vs Full `128K` BF16 (Arm 1):** `49.0%` vs `50.0%` (`-1.00 pp`, `15` vs `16` discordant, exact 2-sided McNemar **`p = 1.000000`**), while beating Arm 1 by **`+4.0 pp`** on Code Repo (`52.0%` vs `48.0%`) and **`+2.6 pp`** on Long `>128K` (`50.0%` vs `47.4%`) at **`74.99×` faster same-GPU A100 TTFT** (`747.92 ms` vs `56,085.57 ms`, **`4.36 ms`** fused RoPE page-in, `0.78 ms` live Hop-2 lookup) and **`3.72×` faster end-to-end total latency** (`19,597.49 ms` vs `72,865.81 ms`).
- **Exact Paired BF16 Parity (`n=20`):** Arm 3 v2 (`55.0%`, `11/20`) tied exact BF16 `arm3_bf16` (`55.0%`, `11/20`, `2` vs `2` discordant, **`p = 1.000000`**) at **`3.81×` faster TTFT** (`747.92 ms` vs `2,849.69 ms`).
- **vs 8K Flat RAG (Arm 2):** Arm 3 v2 delivered **`3.78×` faster same-GPU TTFT** (`747.92 ms` vs `2,825.42 ms`) and **`1.07×` faster end-to-end latency** (`19,597.49 ms` vs `20,955.87 ms`), while honestly trailing Arm 2 by **`-9.00 pp`** (`49.0%` vs `58.0%`, `7` vs `16` discordant, McNemar `p = 0.093140`, not significant at `α = 0.05`).

### 6.3 `v0.7.1` HYPIC (`KVH-042`) Seam-Window Recompute on `THUDM/LongBench-v2` (`100/100`, Blackwell `G4`)

Arm 3 v2's residual gap to Flat RAG is dominated by cross-chunk *seams*: independently extracted `.kvimage` blocks never attended across chunk boundaries. **HYPIC** keeps the 3-bit Pre-RoPE pages and recomputes only a `W_seam = 32`-token window at every chunk boundary plus a `1024`-token sliding-window warm-up tail (`swtail` placement, `use_bf16_dot_prefill=True`, Hop-2 tail priority), under a hard `<= 25%` recompute invariant that was **never relaxed** (`0/100` items violating the cap). We re-ran the identical frozen 100-item manifest (`10930b0463ceb212...`, `compensated=False`, greedy, `max_new_tokens=1024`, weight SHA unchanged before/after, `0` weight updates) on a `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4`), cross-checked against verbatim upstream `result.py` (`results/hypic_longbench_v2_report.json`).

| Arm (`@1024`, `n=100`) | Overall (`95% CI`) | Code Repo (`50`) | Multi-Doc (`50`) | Parse Fail | Same-`G4` TTFT p50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 1** (`128K` BF16) | `50.0%` | — | — | — | `20,719.69 ms` |
| **Arm 2** (`8K` Flat RAG BF16) | **`58.0%`** (`[48.0, 68.0]`) | `60.0%` (`30/50`) | `56.0%` (`28/50`) | `6` | `845.91 ms` |
| **Arm 3 `v0.7.1` HYPIC** | **`53.0%`** (`[43.0, 63.0]`) | `60.0%` (`30/50`) | `46.0%` (`23/50`) | `10` | **`441.31 ms`** |

- **vs `128K` BF16 (Arm 1):** HYPIC beats Arm 1 (`53.0%` vs `50.0%`, `+3.0 pp`, McNemar `p = 0.6776`, not significant) at **`46.95×`** faster same-GPU TTFT (`441.31 ms` vs `20,719.69 ms`), and improves on Arm 3 `v0.5.2` (`49.0%`) by `+4.0 pp` (`p = 0.4545`).
- **vs `8K` Flat RAG (Arm 2) — honest miss:** HYPIC still **trails Arm 2 overall: `53.0%` vs `58.0%` (`-5.0 pp`, exact McNemar `p = 0.3833`)**. Code Repository Understanding is a dead tie (`60.0%` vs `60.0%`, `p = 1.0000`); the entire deficit sits in Multi-Document QA (`46.0%` vs `56.0%`, `-10.0 pp`, `p = 0.2266`). HYPIC is **`1.92×`** faster in online TTFT than Arm 2 (`441.31 ms` vs `845.91 ms`).
- **Recompute budget:** median recomputed context **`17.99%`** (`1474` of `8,192` active tokens = `448` seam + `1026` tail; `5.56×` less prefill than full `8K` RAG), max **`20.69%`**. The TTFT breaks down as `1.35 ms` 3-bit paging + `200.09 ms` seam repair + `238.81 ms` tail/query prefill. Hop-2 triggered on `37.0%` of items.
- **Disclosure — tail-cap fix landed after the primary run:** the primary `100/100` run was collected *before* the `tail <= 1024` cap fix, so the recorded tail length is `1026` tokens at the median (2 tokens over the configured `1024`-token warm-up). The `<= 25%` invariant holds regardless (max `20.69%`), but the headline numbers come from that pre-fix run.

### 6.4 `v0.7.1` Cross-Checkpoint Ridge-KV + `KVH-045` FCD Gate, BlockJack MAC + KVGuard, and RefineKV (`NVIDIA L4`)

All four experiments ran live on one Colab `NVIDIA L4` (`sm_89`), strictly Colab-only with zero Modal (`results/v071_ridge_fcd_security_report.json`).

- **Ridge-KV (`E2B` PT → IT KV reuse):** A closed-form, identity-anchored ridge bridge mapping `google/gemma-4-E2B` KV into `google/gemma-4-E2B-it` lifts exact needle recall from **`62.5%`** (naive zero-bridge reuse) to **`87.5%`** (native IT = `100.0%`), restoring mid- and late-depth needles to **`100.0%`** / **`100.0%`** (early-depth `62.5%`) and cutting needle KL to `0.6617`. **The strict `KVH-045` Functional Cache Divergence (FCD) verdict is still `BLOCKED_FCD_ROT`**: the bridge clears every needle gate but its continuation top-1 agreement is only `20.83%` (`< 50%` minimum) on a near-tied open-ended prose suffix. We report it as blocked, not passed (cf. cross-checkpoint handoff in `CacheLink`, `arXiv:2610.15509`).
- **Cross-size `E2B → 26B-A4B-it W4A16` stress test — FCD catches the trap:** the `D=256 → 512` bridge reaches only `0.615222` / `0.610928` global K/V cosine; continuation agreement looks healthy at **`93.75%`** while needle recall is **`0/16`** (needle KL `8.1410`). The FCD gate flags `fcd_trap_detected = true` and blocks the transfer (`BLOCKED_FCD_ROT`) — exactly the silent-rot case continuation-only metrics miss.
- **BlockJack MAC + KVGuard (`arXiv:2611.25945`):** per-request block-table MACs plus `5` KVGuard invariants detected **`5/5`** live CUDA fault classes (cross-tenant `data_ptr` swap, Rowhammer 1-bit block-table flip, stale-generation replay, zombie tombstone read, OOB `seq_len`/stride) with **`0/2,010`** clean false positives, **`0.016108%`** live shadow-memory overhead, and **`5.027 µs`** combined p50 check latency (`3.02 µs` MAC alone).
- **RefineKV (`arXiv:2611.28171`) at `32K`:** cluster-summary attention with progressive expansion preserves `16/16` needles and runs **`2.943×`** (`expand_ratio = 0.20`, output cos `0.989671`) and **`2.868×`** (`0.25`, cos `0.992487`) faster than full SDPA (`2.818 ms`). **Honest miss:** it still trails our custom full Triton Split-K kernel (**`0.4716 ms`** vs `0.9574 ms`, `0.493×`), so RefineKV is not on the hot path.

### 6.5 `v0.7.5`–`v0.8.2` 3-Archetype `100/100` `LongBench-v2` Matrix, `k_proj.bias` Debiasing & `uint32` Fused Triton Dual-KV

To prove KVHawk generalizes beyond Gemma 4's `K==V` hybrid geometry, we evaluated all three major LLM KV archetypes on the identical frozen `100/100` `THUDM/LongBench-v2` manifest (`results/v082_3archetype_matrix_report.json`, Blackwell `G4`, `0` weight updates, verbatim upstream `result.py`, `compensated=False`):

| Archetype | Model | 3-Bit KV (`B/tok`) | BF16 Acc (`95% CI`) | KVHawk Acc (`95% CI`) | Exact McNemar `p` | TTFT p50 (BF16 / KVH) | TTFT Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hybrid `K==V` + SW | `google/gemma-4-26B-A4B-it` | `10.56×` (`1,940`) | `58.0%` `[48.0, 68.0]` | **`53.0%`** `[43.0, 63.0]` | `0.38331` | `845.9 / 441.3 ms` | **`1.92×`** |
| Pure GQA `K!=V` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `5.12×` (`11,200`) | `32.0%` `[23.0, 42.0]` | **`35.0%`** `[26.0, 44.0]` | `0.375` | `403.1 / 89.4 ms` | **`4.51×`** |
| MLA `c_KV + k_pe` | `deepseek-ai/DeepSeek-V2-Lite-Chat` | `5.24×` MLA (`5,940`) | `26.0%` `[18.0, 35.0]` | **`21.0%`** `[13.0, 29.0]` | `0.226562` | `328.0 / 145.9 ms` | **`2.25×`** |

- **Zero-Byte `k_proj.bias` Debiasing (`v0.7.5`, `results/v075_non_gemma_dual_kv_report.json`):** `Qwen2.5-Coder-7B-Instruct` exhibits large static `k_proj.bias` channel outliers; naively quantizing raw pre-RoPE keys collapsed an initial live L4 run to `0/4` graded (`0.3808` cosine, `15.76` KL). Subtracting `k_proj.bias` / `v_proj.bias` prior to 3-bit quantization and restoring them before RoPE at page-in costs `0` extra wire bytes (`11,200 B/tok`), cutting mean KL **`254×`** (`15.76 → 0.0620`, cosine `0.985251`, `4/4` first-token match) and enabling the `35.0%` vs `32.0%` LongBench-v2 win above (`p > 0.22` across all three archetypes).
- **`v0.8.2` `uint32` Fused Triton Dual-KV + CUDAGraph (`results/v082_uint32_pareto_report.json`):** Packing 3-bit Dual-KV into `uint32` words with a fused Triton Split-K attention kernel + CUDAGraph on `Qwen2.5-Coder-7B-Instruct` (`15,887` real repo tokens) delivers **`47.06 tok/s`** steady-state decode (**`1.47×`** faster than BF16's `32.02 tok/s`), **`5.12×`** paged / `4.86×` total active VRAM compression (`180.54 MiB` vs `868.82 MiB`), `4/4` graded accuracy, `4/4` first-token match, `0.998755` logit cosine, and **`KL = 0.0043`** (`0.004260`).

### 6.6 `v0.7.4`–`v0.8.4` Mutable Worldstate MMU: 25-Commit Repo Drift & Spec 2 Pointer-Splice

- **25-Commit Live Repository Drift (`v0.7.4`, `results/v074_live_repo_drift_report.json`):** Across `100` developer turns spanning `25` live commits (`39` files re-minted incrementally, `5` LSM compactions), incremental KVHawk achieved **`85.0%` (`85/100`)** overall accuracy vs **`75.0%` (`12/16`)** full BF16 prefill (**`+10.0 pp`**) and `50.0%` frozen-stale control (`9/10` stale leaks), with **`0/50` (`0.0%`) stale leaks**, `96.0%` stability accuracy, **`9.86×`** faster incremental re-mint (`1,594.0 ms` p50), and **`3.71×`** full-workday wall-time speedup vs full BF16 (`492.55 s` vs `1,825.95 s`; `1.20×` vs 8K stateless RAG `589.51 s`, which scored `87.5%` on `24` turns).
- **Spec 2 Pointer-Splice Code Edits (`v0.8.4`, `results/v084_pointer_splice_report.json`):** On `n=10` live `Qwen2.5-Coder-7B` Python refactor tasks, FSM-constrained AST opcodes lifted edit apply rate from `0.0%` (unconstrained SEARCH/REPLACE) to **`100.0%`** (`0` OOB violations, `60.0%` AST-valid) while cutting output tokens **`65.22%`** (`82.8 → 28.8` tok). On Stage 3 KV splicing at span length `L=512`, ReasoningPIC probe-gated splicing cut mean FCD **`9.19×`** (`32.161 → 3.500`) with `100.0%` first-token match and `16.0×` prefill FLOP reduction (eager PyTorch splice latency `164.77 ms` vs `160.78 ms` full prefill; fused Triton scatter pending).

### 6.7 `v0.8.4` Play 1 POSIX `CoWKVTree` `fork()`/`rollback()` Scheduler

Wired live on `NVIDIA L4` (`22.03 GiB`) running `Qwen/Qwen2.5-Coder-7B-Instruct` (`16,384`-token repo, `8` segments, `14.19 GiB` weights, `results/v084_cow_fork_rlvr_report.json`):
- **Sub-50 µs `fork()` & O(1) Page-Table Switch:** Median `fork()` latency is **`44.26 µs`** (`N=16`) and **`25.11 µs`** (`N=32`), branch switch is `58.25–60.37 µs`, and `rollback()` is `170.59–176.30 µs`.
- **`19.46×` VRAM Cut at `N=32` (Prevents L4 OOM):** Sharing the `175.0 MiB` 3-bit base across `32` mutated branches consumes **`875.0 MiB` (`0.8545 GiB`)** total KV (`15.04 GiB` total VRAM — fits cleanly on a single `22 GiB` L4) vs **`16.625 GiB`** (`17,024 MiB`, `30.81 GiB` total → OOM) for prefix-broken BF16 (**`19.456×`** cut) and `28.875 GiB` (`43.06 GiB` total → OOM) for full BF16 duplication (**`33.792×`** cut).
- **Zero Bleed & Zero Rollback Leak:** **`16/16`** (`N=16`) and **`8/8`** (`N=32` spot-check) isolated branch reads passed with `0` cross-branch bleed, `3/3` post-rollback base restores passed, **`0.0000 MiB`** post-rollback delta VRAM leak (`32/32` delta pages freed), and `blockjack_tamper_rejected = True`.

### 6.8 `v0.9.0` Gate 2 Contrastive `L-8` Projection, Int8 CPU MaxSim, MVCC Watermark & MLA Default

Evaluated live on `Qwen/Qwen2.5-Coder-7B-Instruct` (`1,048` AST blocks across `72` files, `results/v090_gate2_l8_contrastive_report.json`):
- **Contrastive `L-8` Projection (`d=3584 → 256`, `3.53 MiB` FP16, `5.36 s` train):** InfoNCE ColBERT MaxSim lifts held-out Recall@8 (`n=32`) from **`46.88%`** (untrained Procrustes; `56.25%` v0.8.4 baseline) to **`100.00%`** (`Hit@1 = 84.38%`, `MRR = 0.9219`), with exact `100.00%` parity under Int8 CPU quantization.
- **`121.4×` Faster Int8 CPU MaxSim:** Across `4,096` centroids (`2,048` blocks, `64` query anchors, `1.02 MiB` Int8 index), Int8 CPU MaxSim runs in **`0.2825 ms`** p50 (`0.4019 ms` p95) vs `34.3 ms` v0.8.4 FP32 baseline (**`121.44×`** speedup; GPU FP16 MaxSim `0.1340 ms` p50).
- **MVCC Watermark & Safe MLA Default:** `MVCCSwarmCoordinator(max_rebase_depth=3)` deterministically triggers `needs_shadow_refresh = True` at chained rebase depth `3` and resets to `0` after shadow refresh. Default MLA wire profile switches to **`MLA_3B_FP16KPE`** (`324 B/layer/tok`, `FCD KL = 0.0002`, `83.33%` lower FCD than opt-in `MLA_3B_FULL` `220 B/layer/tok` `KL = 0.0012`).

### 6.9 `v0.9.0` Gate 3 Live `vLLM 0.34.0` Head-to-Head & Play 2 Cross-Model KV Teleportation

- **Gate 3 Live `vLLM 0.34.0` A100-40GB 3-Arm Receipt (`results/v090_gate3_vllm_live_receipt.json`):** Running `Qwen/Qwen2.5-Coder-7B-Instruct` over a `12`-turn `16,384`-token mutable repo (`4` mutations, `3` forced HBM evictions):
  - **Arm B (`vLLM 0.34.0` + `KVHawkVLLMConnectorV1` via native `KVTransferConfig`):** `12/12` grounded accuracy, `0` stale leaks, **`1024/1024` (`100.00%`)** BlockJack tamper catch, warm HBM-hit TTFT `48.86 ms` vs stock vLLM `49.99 ms` (`75.89` vs `78.24 tok/s`).
  - **Arm C (Native KVHawk 3-bit `CoWKVTree` + `uint32` + CUDAGraph):** **`5.12×`** smaller active KV HBM (`175.00 MiB` vs `896.00 MiB`), **`1.51×`** faster post-eviction TTFT (`851.67 ms` vs `1,288.75 ms`, `28.42 ms` H2D reload), `0` stale leaks, `11/12` accuracy, cosine `0.993744` / `KL = 0.023165`. Live paged 3-bit offload integration inside `KVHawkVLLMConnectorV1` (`bd5ac6d`) is currently undergoing A100 verification.
- **Play 2 Cross-Model KV Teleportation (`Qwen2.5-Coder-1.5B -> 7B`, `arXiv:2608.03893`, `results/v090_play2_cross_model_teleport_report.json`):** On `16` held-out `4K–8K` exact-code NIAH probes (`NVIDIA L4`, `182.47 MiB` FP16 adapter, strictly disjoint `54` train / `19` eval files):
  - Pure linear 1-to-1 Ridge (Arm 1, `K cos = 0.9469`, `V cos = 0.6968`) and pure multi-layer Top-6 + SwiGLU MLP V (Arm 2, `K cos = 0.9633`, `V cos = 0.8050`) both hit the **`0.0%` (`0/16`)** exact-code teleportation wall.
  - Using Arm 2's high-fidelity teleported keys (`K_tel = 0.9633`) to route **selective sparse 7B recomputation** breaks the wall: **`68.8%`** (`11/16`) at `5%` recompute (`5.53×` speedup), **`87.5%`** (`14/16`, **`100.0%` @ 8K**) at `10%` recompute (`4.49×` overall / **`5.56×`** @ 8K), and **`93.8%`** (`15/16`, **`100.0%` @ 8K**) at `15%` recompute or RAVEL-gated dynamic routing (**`3.88×`** overall / `4.53×` @ 8K; `464.6 ms` vs `1,800.6 ms` cold 7B BF16).

### 6.10 `v0.9.0` Track 3: Single-GPU L4 64-Layer 1.1T `Amazon-FMR/Ergo` AirLLM `LongBench-v2` Proof

To validate KVHawk's page format at trillion-parameter scale without multi-node clusters, we streamed all **`64/64` layers** of **`Amazon-FMR/Ergo`** (`1.1T` total / `55B` active, `256` MXFP4 routed experts, `48` SWA-512 + `16` Global NoPE layers, `262,144` vocab) on a **single `22.03 GiB` NVIDIA L4** (`583.07 GiB` streamed once across `65` shards, **`19.71 GiB` peak VRAM**, **`13.04 GiB` peak shard disk**, `48.21 min`, `results/v090_ergo_1t_airllm_longbench_report.json`):
- **Lossless `LongBench-v2` Code-Repo Parity (`N=8`, `4,096` tok/task):** Centered asymmetric 3-bit KV (`g=128`, `4` exact BF16 sinks, zero RoPE) on all `16` Global NoPE layers compressed Global KV **`4.9231×`** (`65,536 → 13,312 B/tok`) while matching exact BF16 at **`5/8 == 5/8` (`62.5%`)** accuracy, **`8/8` (`100.0%`)** A/B/C/D MCQ decision agreement, **`8/8` (`100.0%`)** unconstrained `262,144`-vocab top-1 token agreement, mean **`KL = 0.066163`** (max `0.259745`), `0.975224` cumulative hidden cosine, and `0` NaN/Inf.
- **62-Layer Router Lookahead & Active-Expert DMA Cut:** Measured inside the live 64-layer loop (`L02..L63`), 1-layer-ahead router lookahead achieved `63.82%` mean top-8 recall and `81.31%` mean / **`94.87%` peak** (`L50`) top-16 prefetch recall. Streaming only active MXFP4 experts (`34.031 MiB`/expert) cuts per-layer DMA **`34.0×`** at `B=1` (`272.25 MiB` vs `9.04 GiB` shard; `1.39`–`2.78 tok/s` PCIe Gen4/Gen5 upper bound) and **`6.81×`** at `B=8` (`39.941` unique experts, `1,359.25 MiB`; `2.23`–`4.46 tok/s`).
- **Transparent Blackwell SM120 4-Layer CoW Projection:** Scaling `CoWKVTree` (`N=32` branches) to Ergo's 4-layer Global/SWA geometry on Blackwell `sm_120` (Qualia) projects **`35.84×`** KV compression vs naive BF16 duplication; full 64-layer live Blackwell CoW execution remains future work.

---

## 7. Honest Misses, Limitations & Future Work

Following a verification-over-validation discipline, we enumerate every measured limitation and engineering gap without spin:

1. **LongBench-v2 `-9.00 pp` Gap vs Arm 2 (`49.0%` vs `58.0%`, `p = 0.093140`) & Reuse Caveats:** While Arm 3 v2 ties `128K` BF16 Arm 1 (`p = 1.0`) and exact BF16 `arm3_bf16` (`p = 1.0`), `8K` Flat RAG (Arm 2) retains a `9`-item edge on `n=100`. Two-thirds (`6/9`) of the gap stems from `12` vs `6` `1024`-token cap hits due to longer verification chains when `25/30` sliding layers lack cross-chunk visibility (`55.7%` vs `61.7%` parsed-only). Additionally, `v0.5.2` deterministically reused `<640`-EOS Arm 0/1/2 records from `v0.5.1` (`G4`) after verifying `2/2` same-GPU SHA-256 bit identity (same-GPU A100 latency is strictly reported on fresh A100 runs), and Arm 3 v2 items `21–28` (`8/100`) executed with `use_bf16_dot=True` (`step1_cosine >= 0.999989`, `argmax_match = True`) vs `False` on `92/100`.
2. **Legacy `/v1/judge` `16q <= 135.0 ms` L4 Gate Miss (`218.197 ms`):** `v0.6.1` passed its `< 220.0 ms` (`< 13.75 ms/q`) target at `218.197 ms` (`5.481×` faster than pre-grouped `v0.6.0`), but remains **`+83.197 ms`** above the legacy `<= 135.0 ms` gate. Because `320` tokens × `8` experts activates `~128/128` experts across 30 layers (`~11.79 GB` MoE weights + `32K` Pool 0 attention on `300 GB/s` L4 HBM), breaking `135 ms` requires persistent CUTLASS/Marlin W4A16 TensorCore MoE kernels and fused `32K` TurboQuant prefill attention.
3. **`KVH-025` Short-Context (`8K`) Latency & Peak HBM Bandwidth vs Dual-Triton:** At `kv_len = 8,192`, Fused Split-K Single-Row (`0.3901 ms` `gemma4_neox` / `0.4035 ms` `prefix`) beats Dual-SDPA by `1.832×–1.980×`, but remains **`~0.05 ms` slower** than apples-to-apples Dual-Triton (`0.3420–0.3522 ms`, `0.873×–0.877×`). Holding 3–4 BF16 `v` tiles live across softmax caps Single-Row HBM throughput at `89–105 GB/s` vs Dual-Triton's `124–159 GB/s` (though Single-Row still wins p50 latency across `32K–131K` by `1.009×–1.158×` at `1.60×` lower VRAM).
4. **`KVH-028` Eager FP32 FCA Latency (`1,169.68 ms`):** Our live CUDA FCA stair schedule (`M=16` spans over `32K` Pool 0) verifies `0.0` cross-span bleed and bounded `base_pos = 8,192`, but executes eager FP32 matmuls (`1.17 s` / `73.11 ms` per span). A dedicated fused Triton block-sparse FCA kernel is needed to reduce this by an order of magnitude.
5. **Track 2 Zero-Shot Latent `L-8` Hop Sample Size (`240` Trajectories):** Training the `346.39 KiB` bottleneck MLP on only `240` examples across 4 Python repos achieves `Recall@5 = 0.3750` (`1.67×` random) and `12/80` (`15.0%`) unseen-repo flips on frozen `E2B` with `0` decode tokens. Scaling to `2,000+` multi-repo trajectories and evaluating on `26B-A4B` is required to push zero-shot `Recall@5` past `0.65+`.
6. **Short-Context Crossover (`<= 12K`) & Tier-2 Disk Footprint (`1,170–1,940 B/tok`):** Below `~12K` tokens, raw BF16 prefill or Tier-1.5 CPU reranking outperforms NVMe KV paging; and scalar 3-bit KV storage still expands raw UTF-8 code `~300×`.
7. **`v0.7.1` HYPIC Still Trails `8K` Flat RAG (`53.0%` vs `58.0%`, `-5.0 pp`, `p = 0.3833`):** Seam repair closes the Code Repo gap (`60.0%` vs `60.0%`, `p = 1.0000`) but Multi-Document QA remains `46.0%` vs `56.0%` (`p = 0.2266`) and parse failures are `10` vs `6`. The primary run predates the `tail <= 1024` cap fix (median tail `1026` tokens), and end-to-end latency with inline cold `.kvimage` extraction is higher than Arm 2; the `1.92×` win is online TTFT with pre-built stores.
8. **`v0.7.1` Ridge-KV Remains `BLOCKED_FCD_ROT`; RefineKV Trails Split-K:** Ridge-KV's `87.5%` PT→IT needle recall does not clear the strict FCD continuation-agreement gate (`20.83%`), early-depth needles stay at `62.5%`, and cross-size `E2B → 26B-A4B` transfer is unusable (`0/16` needles). RefineKV (`2.943×` vs SDPA) is still slower than custom Split-K (`0.4716 ms`).
9. **Next Research & Hardening Steps:** (a) **`BlockJack` (`arXiv:2611.25945`) Block-Table MAC Hardening:** landed in `v0.7.1` (`5/5` faults, `0/2,010` FPR) and scaled to `1024/1024` inside `KVHawkVLLMConnectorV1`; next is fusing the MAC check into the paged-attention kernel prologue; (b) **`RefineKV` (`arXiv:2611.28171`) & `AnchorKV` (`arXiv:2608.02901`):** fusing RefineKV expansion into Split-K and zero-eviction `~300 B/tok` disk compression; (c) **`TripleKV` (`arXiv:2611.25112`):** three-tier HBM/DRAM/NVMe eviction and prefetch orchestration; and (d) **`CacheLink` (`arXiv:2610.15509`):** cross-checkpoint functional KV handoff (`E2B` writer → `26B-A4B` reader).
10. **`v0.7.4`–`v0.9.0` Operational Caveats:** (a) **Gate 3 `vLLM 0.34.0` Post-Mutation Latency (`0.49×`):** in the A100 3-arm receipt, native HF+KVHawk Arm C beat vLLM post-eviction (`1.51×`) and cut active KV HBM `5.12×`, but trailed stock vLLM on warm HBM hits (`825.97` vs `49.99 ms`) and post-mutation TTFT (`1,953.88` vs `962.75 ms`); live paged 3-bit offload inside `KVHawkVLLMConnectorV1` (`bd5ac6d`) is under active A100 verification; (b) **Play 2 Pure-Projected Exact-Code Wall (`0.0%`):** zero-recompute cross-model projection alone fails exact-code NIAH (`0/16`), requiring `5%–15%` key-routed sparse 7B recompute (`93.8%` overall / `100.0%` @ 8K) and a `182.47 MiB` FP16 adapter; (c) **Track 3 `1.1T` Ergo Scope:** evaluated `N=8` `LongBench-v2` Code-Repo tasks (`4,096` tok) in single-pass MCQ mode (`<ctrl1><ctrl2>`) with fake-quantized 3-bit SDPA and analytical PCIe `tok/s` upper bounds; and (d) **Qualia Blackwell SM120 4-Layer CoW (`35.84×`):** a 4-layer projection pending full 64-layer live Blackwell execution.

---

## References

- Bai, Y., Tu, S., Zhang, J., et al. (2024). *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-Context Multitasks*. `THUDM/LongBench-v2`, `arXiv:2412.15204`.
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022, `arXiv:2205.14135`.
- Dao, T. (2024). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. ICLR 2024, `arXiv:2307.08691`.
- Google DeepMind (2026). *Gemma 4 Open Model Family (`gemma-4-E2B-it`, `gemma-4-26B-A4B-it`)*.
- Kwon, W., Li, Z., Zhuang, S., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023, `arXiv:2309.06180`.
- Laurie, B., Langley, A., & Kasper, E. (2013). *Certificate Transparency*. IETF RFC 6962.
- Su, J., Ahmed, M., Lu, Y., et al. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing 568, `arXiv:2104.09864`.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024, `arXiv:2309.17453`.
- Zandieh, A., Daliri, M., Hadian, M., & Mirrokni, V. (2025). *TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate*.
- *LowRAM: Pure 3-Bit Lloyd-Max KV Quantization and Softmax Variance Analysis of 1-Bit QJL* (2026). `arXiv:2611.07025`.
- *Models Take Notes at Prefill* (2026). `arXiv:2606.17107`.
- *Single-Row K=V Global Attention Geometry for Gemma 4* (2026). `arXiv:2611.23035`.
- *G-MTP: Generalized Multi-Token Prediction* (2026). `arXiv:2611.25813`.
- *Fast 4-Bit Hopper KV Cache Kernels* (2026). `arXiv:2611.30027`.
- *FCA: Factorized Context Attention* (2026). `arXiv:2611.32423`.
- *PACE: Rotary Coordinate Drift in Long-Context Positional Encoding* (2026). `arXiv:2611.10240`.
- *Mid-Depth Representation Scorers* (2026). `arXiv:2611.02230`.
- *BlockJack: Block-Table Hijacking in Paged LLM Serving* (2026). `arXiv:2611.25945`.
- *TripleKV: Three-Tier Hierarchical KV Cache Management* (2026). `arXiv:2611.25112`.
- *RefineKV: Progressive Precision Refinement for Compressed KV Caches* (2026). `arXiv:2611.28171`.
- *Self-WSP: Self-Supervised Working-Set Prediction* (2026). `arXiv:2611.28833`.
- NVIDIA Research (2026). *Letting Models Manage Their Own Context: Where We Stand* (`NOOA`). `arXiv:2611.34147`.
- *galahad-kv: Persistent NVMe KV Cache Offloading for Gemma 4* (2026). `arXiv:2610.10845`.
- *HijackKV: Cross-Tenant KV Cache Poisoning and Prefix Hijacking* (2026). `arXiv:2607.19957`.
- *KVShareArena: Benchmarking Training-Free KV Cache Reuse* (2026). `arXiv:2609.10266`.
- *YAKV: Low-Rank Key SVD Failure Modes on Structured Extraction* (2026). `arXiv:2604.08426`.
- *AnchorKV: Zero-Eviction Sub-Byte Residual KV Compression* (2026). `arXiv:2608.02901`.
- *CacheLink: Cross-Checkpoint Functional KV Cache Handoff* (2026). `arXiv:2610.15509`.
- *Cross-Model KV Cache Transfer and Sparse Selective Recomputation for Heterogeneous LLM Escalation* (2026). `arXiv:2608.03893`.
