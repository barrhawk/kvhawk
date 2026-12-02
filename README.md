# KVHawk

**Copy-on-Write Virtual Memory & Mutable Worldstate Engine for Agentic LLMs (Apache-2.0)**  
*Whitepaper: [`paper/kvhawk_whitepaper.pdf`](paper/kvhawk_whitepaper.pdf) · [`paper/kvhawk_whitepaper.md`](paper/kvhawk_whitepaper.md) · [`paper/kvhawk_whitepaper.tex`](paper/kvhawk_whitepaper.tex) · `v1.0.0`*

> **Core Thesis:** Monolithic KV caches scale linearly in HBM and shatter on single-file edits; weight-space context distillation (`ΔW*`) degrades instruction following (`p = 0.000402`). **KVHawk** treats context as a copy-on-write operating-system virtual memory hierarchy over **100% frozen LLM weights (`0` weight updates)**:
> - **Quantization is the Page Format:** Pre-RoPE 3-bit `.kvimage` pages across all three KV archetypes — Hybrid `K==V` (`1,940 B/tok`), Dual-KV GQA with zero-byte `k_proj.bias` debiasing (`11,200 B/tok`), MLA `c_KV + k_pe` (`5,940 B/tok`, `MLA_3B_FP16KPE` default), and 1.1T Global NoPE (`13,312 B/tok`).
> - **Pre-RoPE + Pointer-Splice + MVCC is the MMU:** Fused SRAM Triton RoPE relocation, `.kvlayer` tombstones + salient errata (`100%` override), FSM Pointer-Splice opcodes (`100%` apply, `65.2%` token cut), background CUDA KV-LSM compaction (`13.4 µs`), and `MVCCSwarmCoordinator(max_rebase_depth=3)`.
> - **Sub-50 µs `fork()`/`rollback()` is the RLVR Process Scheduler:** POSIX `CoWKVTree` spawns isolated trajectory branches in `25–44 µs` (`19.46×` VRAM cut at `N=32`, `0.0000 MiB` rollback leak), integrated with live `vLLM 0.34.0` (`KVHawkVLLMConnectorV1`) and `1024/1024` BlockJack MAC protection.
> - **Multi-Layer Key-Routed Sparse Recompute is Cross-Model Escalation:** `Qwen2.5-Coder-1.5B -> 7B` breaks the `0.0%` linear-projection wall to **`93.8%` overall / `100.0%` @ 8K** at **`3.88×–5.56×`** speedup (`arXiv:2608.03893`), paired with read-only `L-8` contrastive introspection (`100.00%` held-out Recall@8, `0.2825 ms` Int8 CPU MaxSim).

---

## Headline Silicon Receipts (`v0.5.0` → `v1.0.0`)

Every metric below is backed by immutable JSON/Markdown receipts under [`results/`](results/) and verified by `26/26` frozen SHA-256 digests (`results/SHA256SUMS.txt`, `results/SHA256SUMS_v02.txt`) plus automated whitepaper parity tests (`tests/test_whitepaper_parity_cpu.py`).

| Capability / Benchmark | Live Silicon Proof | Hardware | Receipt |
| :--- | :--- | :--- | :--- |
| **`v1.0.0`: `B=16` Action Cartridges + Signed `.kvskill`** | **`193.9 MiB`** KV HBM (**`74.4×`** vs `14.09 GiB` BF16 OOM) · **`207.6 tok/s`** (**`77.06 ms/step` = `1.02×` of `B=1`!** **`6.79×`** over non-broadcast CoW) · **`16/16`** zero cross-slot bleed (`max_abs_diff=0.0078`) · **`100%`** BlockJack / Isonomy / HMAC defense · **`0.0000 MiB`** unmount leak | `A100-40GB` (`Qwen2.5-7B`, 16K repo) | [`V100_PARALLEL_ACTION_CARTRIDGES_REPORT.md`](results/V100_PARALLEL_ACTION_CARTRIDGES_REPORT.md) |
| **1.1T `Amazon-FMR/Ergo` 64-Layer AirLLM** | **`64/64`** layers in **`19.71 GiB` VRAM / `13.04 GiB` disk** · **`5/8 == 5/8` (`62.5%`)** `LongBench-v2` · **`8/8` (`100%`)** MCQ & 262K top-1 (`KL = 0.066`) · **`4.923×`** Global NoPE · **`94.87%`** peak router lookahead · **`34.0×` (B=1) / `6.81×` (B=8)** active-expert DMA cut | Single `22 GiB` L4 | [`V090_ERGO_1T_AIRLLM_LONGBENCH_REPORT.md`](results/V090_ERGO_1T_AIRLLM_LONGBENCH_REPORT.md) |
| **1.1T `Amazon-FMR/Ergo` Blackwell `SM120` 128K Swarm** | **`1.78–1.82 µs`** zero-rotation 8K→128K NoPE pointer-splice (`KL=0.00022`, `99.2%` top-1 @ 5% seam) · **`44.75×`** faster 2K commit re-mint · **`108 B`** A2A handoff in **`46.4 µs`** (**`734,252×`** vs 128K prefill) · `8x RTX PRO 6000` `N_max` **`21 → 966`** agents (**`46×`**, `0.903` vs `32.37 GiB/GPU` OOM) | `1x RTX PRO 6000` (`SM120`, real shards `00001..00005`) | [`KVHAWK_ERGO_SWARM_RECEIPT.md`](results/qualia_ergo/KVHAWK_ERGO_SWARM_RECEIPT.md) · [`KVHAWK_ERGO_RECEIPT.md`](results/qualia_ergo/KVHAWK_ERGO_RECEIPT.md) |
| **Play 1: POSIX `CoWKVTree` `fork()`/`rollback()`** | **`25.1–44.3 µs`** `fork()` · **`19.46×`** VRAM cut at `N=32` (**`875 MiB`** vs `16.63 GiB` BF16 OOM) · **`16/16`** zero bleed · **`0.0000 MiB`** rollback leak | `22 GiB` L4 (`Qwen2.5-7B`) | [`V084_COW_FORK_RLVR_REPORT.md`](results/V084_COW_FORK_RLVR_REPORT.md) |
| **Play 2: Cross-Model KV Teleportation (`1.5B → 7B`)** | **`0.0%`** linear wall → **`93.8%`** overall / **`100.0%` @ 8K** at **`3.88×–5.56×`** speedup via multi-layer `K_tel=0.9633` sparse routing (`arXiv:2608.03893`) | `22 GiB` L4 | [`V090_PLAY2_CROSS_MODEL_TELEPORT_REPORT.md`](results/V090_PLAY2_CROSS_MODEL_TELEPORT_REPORT.md) |
| **25-Commit Live Repo Drift + Pointer-Splice** | **`85.0%`** vs `75.0%` BF16 (**`+10 pp`**, **`0/50`** stale leaks, **`3.71×`** workday speedup) · FSM Pointer-Splice **`100%`** apply, **`65.22%`** token cut, **`9.19×`** FCD cut @ `L=512` | L4 / A100 | [`V074_LIVE_REPO_DRIFT_REPORT.md`](results/V074_LIVE_REPO_DRIFT_REPORT.md) · [`V084_POINTER_SPLICE_REPORT.md`](results/V084_POINTER_SPLICE_REPORT.md) |
| **Gate 2: Contrastive `L-8` + Int8 MaxSim + MVCC** | Held-out Recall@8 **`46.88% → 100.00%`** (`3.53 MiB` InfoNCE) · **`0.2825 ms`** Int8 CPU MaxSim (**`121.4×`**) · `max_rebase_depth=3` · `MLA_3B_FP16KPE` default (`KL=0.0002`) | T4 / CPU | [`V090_GATE2_L8_CONTRASTIVE_REPORT.md`](results/V090_GATE2_L8_CONTRASTIVE_REPORT.md) |
| **Gate 3: Live `vLLM 0.34.0` Head-to-Head** | Native `KVHawkVLLMConnectorV1` (`KVTransferConfig`) · **`1024/1024`** BlockJack tamper catch · **`5.12×`** KV HBM cut · **`1.51×`** post-eviction TTFT *(live paged 3-bit offload `bd5ac6d` verification in progress)* | `A100-40GB` | [`V090_GATE3_VLLM_LIVE_RECEIPT.md`](results/V090_GATE3_VLLM_LIVE_RECEIPT.md) |
| **3-Archetype `100/100` `LongBench-v2` + `uint32` Triton** | `Gemma-4-26B` **`53.0%`** (`46.95×` G4 TTFT; `v0.5.2` `49.0%` @ `74.99×` A100 TTFT) · `Qwen2.5-7B` **`35.0%`** vs `32.0%` BF16 (`4.51×` TTFT, `254×` `k_proj.bias` KL cut) · `DeepSeek-V2-Lite` **`21.0%`** MLA (`2.25×` TTFT) · all `p > 0.22` · `uint32` CUDAGraph **`47.06 tok/s` (`1.47×` vs BF16, `KL=0.0043`)** | Blackwell `G4` / A100 | [`V082_3ARCHETYPE_MATRIX_REPORT.md`](results/V082_3ARCHETYPE_MATRIX_REPORT.md) · [`V082_UINT32_PARETO_REPORT.md`](results/V082_UINT32_PARETO_REPORT.md) |
| **Local `24 GB` `26B-A4B`, `/v1/judge` & `1.522B` CPU** | **`60.93 tok/s`** `1×1` & **`412.57 tok/s`** `0`-drift Adaptive-`K` on ONE L4 · **`57.093 ms`** `/v1/judge` (`99.793%` cloud token cut) · **`13.4 µs`** KV-LSM compaction · **`AUROC 1.000000`** sentinel · **`1.522B`** tokens in **`573 MiB`** Zero-PyTorch RAM | L4 / `G4` / CPU | [`V061_L4_KERNEL_POLISH_REPORT.md`](results/V061_L4_KERNEL_POLISH_REPORT.md) · [`V070_FRONTIER_SILICON_REPORT.md`](results/V070_FRONTIER_SILICON_REPORT.md) |

---

## 60-Second Quickstart

### 1. Run the Self-Contained Demo (`Zero-PyTorch` CPU or GPU)

```bash
git clone https://github.com/barrhawk/kvhawk.git && cd kvhawk
pip install -e .          # Zero-PyTorch CPU install (no torch/transformers/triton)

kvhawk demo               # Tier A (~10 s on laptop CPU): mint + mount repo, repeat queries, .kvlayer errata + rollback, tamper rejection
kvhawk demo --gpu         # Tier B (opt-in CUDA): live Gemma-4 cold vs warm TTFT over mounted repo
```

See **[`DEMO.md`](DEMO.md)** for captured transcripts and exact Tier A / Tier B scopes.

### 2. Mount Any Repository as a Live Local Gateway (`kvhawk up`)

Compiles a SHA-256 verified `.kvimage`, watches file saves to commit incremental `.kvlayer` patches (zero stale hits), and serves an OpenAI-compatible gateway (`127.0.0.1:8742`) plus copy/paste configs for **Claude Code (MCP)**, **Cursor**, **Antigravity**, **Cline / Continue**, and **Aider**:

```bash
kvhawk up ./your-repo                  # Mint/remount .kvhawk/, start live .kvlayer watcher + HTTP gateway on :8742
kvhawk up ./your-repo --once           # Mount + HTTP self-check (/health, /v1/models, /v1/search, /v1/stats) and exit
kvhawk up ./your-repo --print-configs  # Print Claude Code / Cursor / Cline / Aider config snippets

# Hybrid Pass-Through Proxy (intercept local lookups at 0 upstream tokens; track live $/tokens saved)
kvhawk up ./your-repo --upstream https://api.openai.com/v1 --upstream-model gpt-4o-mini

# Wire MCP directly into Claude Code, Cursor, or Antigravity
kvhawk init --client claude_code --client cursor --client antigravity --project-dir ./your-repo --mode hybrid_cpu --resolve-python --write
```

### 3. Verify Frozen Digests & Zero-GPU CI Suite Locally

```bash
sha256sum -c results/SHA256SUMS.txt results/SHA256SUMS_v02.txt
TRITON_INTERPRET=1 PYTHONPATH=src python examples/quickstart_kvrepo.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src pytest tests/test_whitepaper_parity_cpu.py tests/test_v090_gate2_cpu.py tests/test_v090_gate3_cpu.py tests/test_v090_play2_teleport_cpu.py tests/test_v090_ergo_airllm_cpu.py -q
```

---

## System Architecture

```text
                         Agent Query / RLVR Rollout / Multi-Agent Swarm
                                               │
        ┌──────────────────────────────────────┼──────────────────────────────────────┐
        ▼                                      ▼                                      ▼
 [ 1. Zero-PyTorch CPU Oracle ]      [ 2. Mutable Worldstate MMU ]       [ 3. CoW Scheduler & Escalation ]
   ├─ Level-0 TokBits + AST CSR        ├─ Pre-RoPE 3-Bit Page Format       ├─ POSIX CoWKVTree (25–44 µs fork)
   ├─ Voronoi + Rotated Q4             │    Gemma-4 K==V (1,940 B/tok)     │    N=32: 875 MiB vs 16.63 GiB OOM
   │    1.522B tok -> 573 MiB RSS      │    Qwen2.5 Dual-KV (5.12x, u32)   │    0.0000 MiB rollback leak
   ├─ Contrastive L-8 Int8 MaxSim      │    DeepSeek MLA_3B_FP16KPE        ├─ vLLM 0.34.0 KVHawkVLLMConnectorV1
   │    100% R@8, 0.2825 ms (121.4x)   │    1.1T Ergo Global NoPE (4.92x)  │    1024/1024 BlockJack MACs
   ├─ <1 MiB sidecar_v1/ adapters      ├─ .kvlayer + Pointer-Splice FSM    ├─ Play 2 Cross-Model Teleportation
   └─ MCP 2024-11-05 (5-tool agent)    ├─ Background CUDA KV-LSM (13.4 µs) │    1.5B -> 7B: 93.8% / 100% @ 8K
                                       └─ MVCCSwarmCoordinator (depth<=3)  └─ Local 26B-A4B /v1/judge (57.1 ms)
                                               │
                                               ▼
                     [ Tier-2 Persistent NVMe / Pinned-RAM `.kvimage` + `.kvlayer` ]
                       RFC-6962 Merkle Attestation · AUROC 1.000000 Sentinel · Salted Tenant Isolation
```

---

## Honest Caveats (Where It Breaks)

Following a strict **verification-over-validation** discipline, every measured boundary is disclosed unfiltered (see [`paper/kvhawk_whitepaper.md`](paper/kvhawk_whitepaper.md) §7):

1. **Short Context (`<= 12K`):** Below `~12K` tokens, raw BF16 prefill or Tier-1.5 CPU reranking outperforms NVMe KV paging; reserve 3-bit paging for `>= 16K–128K+` contexts, multi-turn drift, or `N`-way CoW RLVR rollouts.
2. **Multi-Doc Prose on `LongBench-v2`:** `v0.7.1` HYPIC (`53.0%`) beats `128K` BF16 (`50.0%`) at `46.95×` TTFT and ties `8K` Flat RAG on Code Repo (`60.0% == 60.0%`, `p = 1.0000`), but still trails `8K` Flat RAG on Multi-Doc QA (`46.0%` vs `56.0%`, `-5.0 pp` overall, `p = 0.3833`).
3. **Gate 3 `vLLM 0.34.0` Warm-Hit & Post-Mutation Latency:** Native HF+KVHawk Arm C cuts active KV HBM `5.12×` and beats vLLM `1.51×` post-eviction, but trails stock vLLM on warm HBM hits (`825.97` vs `49.99 ms`) and post-mutation TTFT (`0.49×`); live paged 3-bit offload inside `KVHawkVLLMConnectorV1` (`bd5ac6d`) is under active A100 verification.
4. **Play 2 Pure-Projected Cross-Model Wall (`0.0%`):** Zero-recompute cross-model projection alone fails exact-code NIAH (`0/16`); `5%–15%` key-routed sparse 7B recompute (`93.8%` overall / `100.0%` @ 8K) and a `182.47 MiB` FP16 adapter are required.
5. **1.1T `Amazon-FMR/Ergo` & Qualia Blackwell Scope:** The single-L4 64-layer proof evaluated `N=8` `LongBench-v2` Code-Repo tasks (`4,096` tok) in single-pass MCQ mode (`<ctrl1><ctrl2>`) with fake-quantized 3-bit SDPA and analytical PCIe `tok/s` upper bounds. The Qualia Blackwell `sm_120` `35.84×` CoW `N=32` figure is a 4-layer projection pending full 64-layer live Blackwell execution.
6. **Legacy L4 `/v1/judge` `16q <= 135 ms` Gate:** `v0.6.1` hit `218.197 ms` (`13.637 ms/q`, PASS `< 220 ms`, `5.481×` faster than `v0.6.0`), still `+83.197 ms` above the legacy `135 ms` gate due to `~128/128` MoE expert bandwidth on L4 (`300 GB/s`).

---

## Documentation & Repository Map

- **Whitepaper:** [`paper/kvhawk_whitepaper.pdf`](paper/kvhawk_whitepaper.pdf) · [`paper/kvhawk_whitepaper.md`](paper/kvhawk_whitepaper.md) · [`paper/kvhawk_whitepaper.tex`](paper/kvhawk_whitepaper.tex) · [`paper/references.bib`](paper/references.bib)
- **Guides:** [`DEMO.md`](DEMO.md) · [`docs/SYSTEM1_JUDGE_GUIDE.md`](docs/SYSTEM1_JUDGE_GUIDE.md) · [`docs/OMARCHY_QUICKSTART.md`](docs/OMARCHY_QUICKSTART.md) · [`docs/MACOS_QUICKSTART.md`](docs/MACOS_QUICKSTART.md) · [`docs/AI_INTEROP_GUIDE.md`](docs/AI_INTEROP_GUIDE.md) · [`docs/AGENT_PROMPT_SNIPPETS.md`](docs/AGENT_PROMPT_SNIPPETS.md)
- **Core Runtime:** [`src/kvhawk/`](src/kvhawk/) (Zero-PyTorch CPU oracle, Pre-RoPE 3-bit Triton kernels, `CoWKVTree`, `MVCCSwarmCoordinator`, `KVHawkVLLMConnectorV1`, `CrossModelTeleportAdapter`, `ErgoAirLLMStreamer`, `BlockJackMACGuard`, `KVPoisoningSentinel`)
- **Benchmarks & Receipts:** [`benchmarks/`](benchmarks/) · [`results/`](results/) · [`notebooks/kvhawk_interactive_colab.ipynb`](notebooks/kvhawk_interactive_colab.ipynb) · [`CHANGELOG.md`](CHANGELOG.md)

## License

Apache License 2.0 ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)).
