# KVHawk — Open Research, Low-Level Proofs & Engineering Contributor Proposal

**Repository:** `https://github.com/barrhawk/kvhawk` (`Apache-2.0`, `pip install kvhawk`)  
**Target Release Line:** `v2.6.0+` (Daily Driver CPU/MCP + Plato's Light 3-Bit `.kvlight` + Native KV-ISA)  
**Who This Is For:** Research interns, systems/ML students, independent hackers, and open-source contributors who want real, verifiable benchmarks, low-level proofs, and production infrastructure PRs with their name on the receipts.

---

## 0. How We Work (Read This First)

KVHawk runs on one rule: **Verification over Validation.**

1. **No vibes, no cherry-picking.** Every benchmark, break-even claim, or research PR must include a reproducible command, exact hardware/software specs, raw JSON/JSONL outputs, and **negative results when something fails**. A clean negative result that pins down a real failure boundary is worth just as much as a positive win.
2. **Core stays Zero-PyTorch pure.** Anything under core CPU/CLI/MCP/TUI (`pip install kvhawk`) must NEVER import `torch`, `transformers`, or `triton` at import time or runtime. GPU/Triton/ML experiments live cleanly behind optional extras (`pip install -e ".[gpu]"`).
3. **Receipts are hash-locked.** Cross-model `.kvlight` / Plato's Light submissions must pass `python3 scripts/audit_platos_light_receipts.py` and the locked `eval-rev5` zero-leakage suite (`ZeroPrefixLeakageGuard` active).
4. **Credit & Authorship:**
   - Every merged PR is credited in release notes and the repo contributor wall.
   - Merged break-even / ablation / spoke receipts land on the public leaderboard with contributor attribution.
   - Substantive Track A/B proofs or multi-model scaling laws qualify for **co-authorship** on follow-up KVHawk technical reports / papers.

---

## 1. Track A — Break-Even Points & Systems Economics Proofs

*Goal: Replace hand-wavy speed/savings claims with exact crossover curves across hardware, context lengths, and repo sizes.*

### Small / Weekend Tasks (Laptop CPU, 0 GPU)

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **A1** | **Repo-Size Token & Latency Break-Even Curve (`kvhawk brief` vs raw `grep`+`read`)** | Sweep synthetic + real OSS repos of `10`, `50`, `250`, `1K`, `5K`, `25K` files. Measure exact file count & LoC where `kvhawk brief` / `kvhawk search` beats raw file reading on total tokens, p50/p95 latency, and cold-index amortization (how many queries to pay back initial `kvhawk build` time?). | Small (1–2 days) |
| **A2** | **CPU Model Tier Break-Even (`offline` lexical vs `arctic-xs` vs `bge-small` vs `bge-small + INT8 reranker`)** | Measure RAM peak (RSS), disk footprint, index build time, p95 query latency, and retrieval MRR@10 / Recall@5 across `Small` / `Big` / `Offline` tiers on Python, TypeScript, Rust, and C++ repos. Pin the exact crossover where adding the INT8 cross-encoder reranker pays off. | Small (2–3 days) |
| **A3** | **`.kvlayer` Incremental Patch vs Full Rebuild Break-Even** | Vary dirty-file percentage (`0.1%`, `1%`, `5%`, `15%`, `30%`, `50%` of repo modified) and measure wall-clock latency + disk delta for incremental `.kvlayer` updates vs full `.kvimage` recompile. Find the exact compaction trigger threshold. | Small (1–2 days) |
| **A4** | **Prompt-Cache Prefix Stability Economics** | Measure real Anthropic / OpenAI / Gemini API prompt-cache hit rates when serving repo context via byte-identical `.kvimage` blocks vs rolling naive chat context over 20-turn coding sessions. Publish exact $/session break-even table. | Small (2 days) |

### Big / Multi-Week Tasks (GPU / Systems Capstone)

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **A5** | **Cross-Hardware 32K/64K/128K Real-Denominator TTFT Break-Even Matrix** | Measure single-shot native BF16/FP16 FlashAttention/SDPA prefill vs full `.kvlight` mount (`parse + H2D PCIe + Triton 3-bit unpack + spoke projection + 48-tok native seam`) across `2K, 4K, 8K, 16K, 32K, 64K, 128K` tokens on `L4`, `RTX 4090`, `RTX 5090`, `A100`, `H100`, `B200/RTX PRO 6000`, and `Apple M3/M4`. Identify exact context-length crossover (`L*`) per GPU/PCIe gen. | Big (1–2 weeks) |
| **A6** | **Bit-Width vs. Wire-Size vs. Fidelity Pareto Frontier (`2-bit / 3-bit / 4-bit / FP8`)** | Run locked `eval-rev5` across quantization bit-widths + group sizes (`16 / 32 / 64 / 128`) on Pre-RoPE K/V tensors. Map exact bits-per-element knee where `SemCF` flip rate and `OracleCont KL` collapse vs wire compression ratio. | Big (1–2 weeks) |
| **A7** | **Copy-on-Write (`CoWKVTree`) Multi-Branch Concurrency Break-Even** | Benchmark `1, 4, 16, 64, 128` concurrent forked agent branches sharing a `32K`–`128K` base `.kvimage` vs duplicated KV slabs: VRAM savings, fork/rollback latency (`µs`), page-table overhead, and divergence threshold where CoW loses to fresh allocation. | Big (1 week) |

---

## 2. Track B — Low-Level Proofs, Ablations & Security Invariants

*Goal: Stress-test the math, break our assumptions, and publish ironclad proofs.*

### Small / Weekend Tasks (CPU / Math / Security)

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **B1** | **Secret-Firewall Adversarial Recall/Precision Suite** | Build a zero-leak synthetic adversarial dataset (AWS, GCP, OpenAI, Anthropic, GitHub PATs, JWTs, PEM/SSH keys, `.env` edge cases, base64/hex obfuscated secrets, plus benign high-entropy false positives like SHA-256 hashes & UUIDs). Measure precision/recall/latency of `InlineSecretScanner` + PR fixes for misses. | Small (1–2 days) |
| **B2** | **`.kvimage` & `.kvlayer` Cryptographic Fuzz & Tamper Proofs** | Property-based (`hypothesis`) fuzz suite testing single-bit flips, header truncation, Merkle leaf reordering, rollback-replay attacks, and path-traversal payloads against `verify-image` and `KVPoisoningSentinel`. Prove 100% rejection with zero crashes. | Small (2 days) |
| **B3** | **Cross-Platform Numerical Determinism & ULP Bound Audit** | Verify bit-exact or bounded-ULP determinism of INT8 quantization, Pre-RoPE rotation/inversion, and PLS projection across Linux x86_64 (`OpenBLAS`/`MKL`), macOS Apple Silicon (`Accelerate`), and Windows (`MSVC`/ONNX). Document exact max ULP drift per operator. | Small (2–3 days) |
| **B4** | **Side-Channel Isonomy Characterization Under Cloud VM Noise** | Characterize `kvmark_isonomy` wall-clock & timing-leakage bounds (ROC-AUC, KS p-value, mutual information) across bare-metal Linux, GitHub Actions shared VMs, macOS, and Docker containers with competing CPU load. | Small (2 days) |

### Big / Multi-Week Tasks (GPU / ML Research)

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **B5** | **Community Plato's Light Spoke Zoo (Frozen PLS Hub Leaderboard)** | Train and submit 3-bit `.kvlight` spokes onto the frozen hub for new open-weight families: **Phi-4, Mistral-Small, DeepSeek-R1-Distill, Qwen3-4B/14B/32B, Gemma-4-12B, Granite, SmolLM**. Every submission MUST include raw JSONL receipts verified by `scripts/audit_platos_light_receipts.py` (`ZeroPrefixLeakageGuard` enforced). | Big (1–2 weeks) |
| **B6** | **Minimal Native Seam Length & Sliding-Window Boundary Ablation** | Sweep native replay seam lengths (`0, 4, 8, 16, 24, 32, 48, 64, 96, 128` tokens) on hybrid global/sliding-window architectures (`Gemma-4`) and pure global-attention models (`Qwen3` / `Llama-3.1`). Prove the minimum seam length needed to preserve `>=95%` of peak flip rate and explain attention-sink dynamics quantitatively. | Big (1–2 weeks) |
| **B7** | **PLS Hub Dimensionality & Layer-Band Allocation Scaling Law** | Sweep PLS latent rank (`d_hub = 128, 256, 512, 768, 1024, 1536`) and band count (`1, 3, 6, 12` layer bands) across cross-family pairs. Plot cross-family principal angles vs `SemCF` / `CodeQA` / `OracleCont KL` and publish the empirical rank law. | Big (2 weeks) |
| **B8** | **Pre-RoPE Inversion Drift at Long Context (`32K → 128K → 256K`)** | Test Pre-RoPE un-rotation + target re-rotation accuracy under `YaRN`, `NTK-aware`, and `Dynamic` RoPE scaling at extreme positions (`100K+`). Measure FP16 vs FP32 trigonometric precision loss and prove exact error bounds. | Big (1–2 weeks) |
| **B9** | **2-Hop Star-Topology Zero-Shot Greedy EM Recovery** | In `v2.4.5`, 2-hop zero-shot `Qwen3 ↔ Frozen E4B Hub ↔ Llama-3.1` (`0%` pairwise training) achieved strong KL gains (`+0.871` / `+0.379 nats`) while greedy EM remained `0–4%`. Diagnose the logit-calibration / temperature / top-1 boundary gap and prototype a zero-pairwise-training fix. | Big (2–4 weeks, paper-worthy) |

---

## 3. Track C — Real-World Coding-Agent & Local-AI Benchmarks

*Goal: Prove (or disprove) day-to-day value on real developer workflows across both cloud CLIs and local LLMs.*

### Small / Weekend Tasks

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **C1** | **Cloud CLI Token-Savings Shootout (KVHawk MCP + `SKILL.md` vs Vanilla)** | Run 15–20 realistic bug-fix & refactor tasks across 3 medium OSS repos using **Claude Code, Codex, Antigravity (`agy`), Hermes, or Cursor** with and without `kvhawk install-skills` + MCP. Log total input tokens, cache-read tokens, tool calls, wall-clock seconds, and pass rate. | Small (2–3 days) |
| **C2** | **Local-AI Small-Context Survival Benchmark (Ollama / llama.cpp `4K–8K` ctx)** | Run `Qwen3-8B` / `Gemma-4-E2B` / `Qwen2.5-Coder-7B` at `4K` and `8K` context using `kvhawk prompt --local` + `kvhawk brief` vs raw file pasting on multi-file edits. Quantify how much larger a repo a small local model can accurately edit with KVHawk. | Small (2–3 days) |
| **C3** | **Code Retrieval ONNX Model Leaderboard (`MRR@10` / `NDCG@10` / Latency / RAM)** | Benchmark `arctic-xs`, `arctic-s`, `bge-small`, `minilm`, `nomic-embed-code`, `jina-embeddings-v2-base-code`, and INT8 rerankers (`ms-marco-MiniLM-L-2/6`, `bge-reranker-base`, `bge-reranker-v2-m3-onnx-int8`) inside KVHawk's hybrid AST+vector pipeline. | Small (2–3 days) |

### Big / Multi-Week Tasks

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **C4** | **`SWE-bench Lite` / `Aider Polyglot` Reproducible Evaluation Harness** | Build a clean, repeatable evaluation harness comparing vanilla agent vs KVHawk-assisted agent (`brief` + `graph` + `impact` + `select_tests`) on `SWE-bench Lite` (or a locked 50-task subset). Report resolve rate, mean tokens/task, cost/task, and failure taxonomy. | Big (2–3 weeks) |
| **C5** | **Cross-Agent Handoff Fidelity Benchmark (`kvhawk handoff` / `pickup`)** | Evaluate mid-task agent switches (`Claude → Gemini`, `Cloud → Local Ollama`, `Cursor → Codex`) using `kvhawk handoff` / `pickup` vs manual summary vs restarting cold. Measure context recovery accuracy, duplicate file reads avoided, and time-to-first-useful-edit. | Big (1–2 weeks) |

---

## 4. Track D — Core Systems, Language Packs & Ecosystem Adapters

*Goal: Turn KVHawk into effortless daily infrastructure on every language, OS, and inference engine.*

### Small / Weekend Tasks (`good first issue` Goldmine)

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **D1** | **Tree-Sitter AST & Call-Graph Language Packs** | Add or harden symbol definitions, imports, and caller/callee edge extraction + unit tests for any one of: **Rust (traits/macros/impls), Go (interfaces), Zig, Swift, Kotlin, Dart/Flutter, C#, Ruby, PHP, Elixir, Lua**. | Small (1–2 days per language) |
| **D2** | **Hardware & OS Verification Matrix** | Run `kvhawk doctor`, `kvhawk --skipcutscene`, `kvhawk demo`, and full CPU `pytest` on **macOS M1–M4 (CoreML)**, **Intel Core Ultra (OpenVINO)**, **Windows 11 PowerShell/WT**, or **ARM64 Linux / Raspberry Pi 5**. Fix any platform paper-cuts and add verified timing rows to the hardware matrix. | Small (1 day) |
| **D3** | **TUI / Terminal Edge-Case Hardening** | Test `kvhawk` 3-step TUI across `tmux`, `screen`, `iTerm2`, `Ghostty`, `Kitty`, `Alacritty`, `Windows Terminal`, narrow terminals (`60` cols), SSH, and `NO_COLOR`. Fix any resize/key-decoding glitches with tests. | Small (1–2 days) |
| **D4** | **Git-Hook `.kvlayer` Auto-Swap (`kvhawk hooks install`)** | Wire optional `post-checkout` / `post-commit` hooks over existing `git_layers.py` so switching git branches automatically swaps `.kvlayer` overlays in `<10ms` without re-indexing. | Small (1–2 days) |

### Big / Multi-Week Tasks

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **D5** | **Production `vLLM` v1 `KVConnector` Adapter** | Wire KVHawk's 3-bit `.kvimage`/`.kvlight` paging into `vLLM`'s v1 `KVConnectorBase_V1` interface with real end-to-end serving tests and TTFT/throughput benchmarks against vanilla `vLLM` and LMCache. | Big (2–3 weeks) |
| **D6** | **Apple Silicon Metal 3-Bit Unpack Kernel (`MLX` / `llama.cpp`)** | Port the fused 3-bit unit-sphere unpack + Pre-RoPE re-rotation kernel (`triton_mount.py`) to Metal (`MLX` or `llama.cpp` sidecar) so MacBook users get native sub-millisecond `.kvlight` mounts without NVIDIA CUDA. | Big (2–3 weeks) |
| **D7** | **Ecosystem Plugins (Hermes, Open WebUI, Zed, Neovim, Continue/Cline)** | Package official community integrations (e.g., Hermes plugin catalog entry, Open WebUI Tool/Pipe, Zed/Neovim MCP extension, Ollama Modelfile wrapper) with clean docs and smoke tests. | Medium–Big (1 week each) |
| **D8** | **100K-File Monorepo Ingest Stress Test & `native_ingest.cpp` Optimization** | Profile `native_ingest.cpp` vs Python fallback on Linux kernel / Chromium / Kubernetes-scale trees (`50K–100K+` files). Measure throughput (MB/s, files/s), memory ceiling, and push optimizations with benchmarks. | Big (1–2 weeks) |

---

## 5. Track E — `.kvnots` (Latent Anti-Skills) & The 7 Primitives Beyond Text Prompts

*Why this track exists:* Text prompts are flat, 1D, untrusted, timeless strings — and because softmax attention is strictly non-negative ($\alpha_i \ge 0$), writing *"Never call tool X when Y"* puts `X` directly into the KV cache and **increases** attention mass toward the forbidden action (**the Pink-Elephant Bug**). This track tests and proves **`.kvnots`** (sub-4 KB inhibitory latent records that block recurring misfires in `<1–3 ms` with zero weight reload) alongside the full periodic table of native KV-space primitives (`.kvnot`, `.kvgate`, `.kvprior`, `.kvfork`/`.kvdiff`, `.kvclock`/`.kvdecay`, `.kvtaint`, `.kvbridge`/`.kvstyle`).

### Small / Weekend Tasks (CPU / Single Consumer GPU)

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **E1** | **Pink-Elephant Failure Baseline on `1B–4B` Models** | Quantify how often small open models (`Gemma-4-E2B`, `Qwen3-1.7B/4B`, `Llama-3.2-3B`) violate negative text constraints (*"never call tool X when Y"*) as negative rule count (`1, 5, 15, 30` rules) and distractor context length scale up. Publishes the empirical motivation curve for `.kvnots`. | Small (1–2 days) |
| **E2** | **Level-1 `.kvnot` Logit/GBNF Basin Inhibition + Over-Allergy Gate** | Implement cosine misfire-basin matching (`cos(q_now, k_bad) >= tau`) triggering negative logit bias (`logits[a_bad] -= alpha`) or GBNF action masking. Sweep `tau in [0.75..0.95]` and `alpha in [1..10]`, proving misfire elimination while holding the **Over-Allergy Guardrail** (`false_positive_suppression < 0.5%` on valid calls). | Small (2–3 days) |
| **E3** | **Layer-Selection Ablation for `k_bad` Trigger Centroids** | Sweep every transformer layer (early vs mid-to-late KV-producer layers vs final pre-LM-head residual) on `Gemma-4-E2B` and `Qwen3-4B` to find which layer yields maximum ROC-AUC separation between misfire basins and benign tool calls. | Small (2 days) |
| **E4** | **`.kvgate` Zero-Token Conditional Trigger Benchmark** | Store 20–50 conditional skill/rule slabs dormant on disk (`0` active context tokens) and mount a slab **only** when `cos(q, k_trigger) >= tau`. Benchmark trigger precision/recall, lookup latency (`µs`), and context tokens saved vs stuffing all 50 *"if X then Y"* rules into text prompts. | Small (2–3 days) |

### Big / Multi-Week Tasks (GPU Research / Paper-Worthy)

| # | Mission | Deliverable / Receipt | Difficulty |
| :- | :--- | :--- | :--- |
| **E5** | **Level-2 Contrastive KV Steering (`logits_base - alpha * logits_kvnot`)** | Benchmark Classifier-Free Guidance in KV space (mounting compact repulsive `.kvnot` KV slots and subtracting scaled logits) across `BF16`, `Q4_0`, and `3-bit` weights. Map the exact `alpha` schedule vs coherence cliff (perplexity + coding/reasoning retention vs subtle behavioral misfire suppression). | Big (1–2 weeks) |
| **E6** | **Offline Red-Team `.kvnot` Mining (`1.5B–2B` vs `12B–26B` Teacher Delta)** | Run a small edge model (`Gemma-4-E2B` / `Qwen3-1.7B`) against a strong teacher (`Gemma-4-12B/26B` / `Qwen3-32B`) over `10K–50K` tool-calling turns. Cluster failure trigger vectors (`HDBSCAN` / spherical k-means), auto-mint the Top `256–512` highest-leverage `.kvnots` (`<1 MB` total, passing `<0.5%` over-allergy gate), and measure how much of the teacher-student gap closes with **zero weight updates**. | Big (2 weeks, paper-worthy) |
| **E7** | **`.kvclock` / `.kvdecay` × RoPE Interaction Proof** | Implement per-page wall-clock attention-bias decay (`bias = -lambda * delta_t`) combined with RoPE position rebasing when mounting week-old `.kvimage` slabs alongside live turn context. Measure stale-fact suppression vs recency accuracy with **zero re-prefill**. | Big (1–2 weeks) |
| **E8** | **`.kvtaint` Information-Flow Control & Attention-Attribution Threshold** | Tag every KV page with a 1-bit `tainted` provenance flag (sticky OR-propagated across compaction & mounting) and sweep the exact fraction of attention mass from `tainted=1` pages that should block silent tool writes on **AgentDojo / InjecAgent** without triggering false alarms on benign summaries. | Big (2 weeks, paper-worthy) |

---

## 6. How to Claim a Mission & Submit a Receipt

1. **Pick a mission ID** (e.g., `A1`, `B5`, `C1`, `D1-Rust`, `E2`) and comment on the corresponding GitHub Issue / Discussion on `barrhawk/kvhawk` (or open a new issue titled `[Proposal] <ID>: <short title>`) so two people don't duplicate the same sweep.
2. **Keep PRs focused and verifiable:**
   - Put benchmark scripts under `benchmarks/community/<id>_<slug>/`
   - Put raw JSON/JSONL + short Markdown summary under `results/community/<id>_<slug>/`
   - Include: **exact command**, **git SHA**, **CPU/GPU/RAM/OS**, **Python + dependency versions**, **negative controls / failure modes**, and **zero hardcoded local paths or secrets**.
3. **Run local gates before opening a PR:**
   ```bash
   # Pure-CPU zero-torch check (required for all core PRs)
   python3 -c "import sys, kvhawk; assert 'torch' not in sys.modules"
   pytest -q tests/test_v260_daily_driver_tui_cpu.py
   ```
4. **Need a quick scoping check?** Drop your hypothesis + planned hardware in GitHub Discussions (`barrhawk/kvhawk`) — we'll sanity-check the experimental design before you burn GPU hours.

---

*Apache-2.0 · Built for people who prefer `exit_code == 0` and real hardware receipts over press releases.*
