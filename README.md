# KVHawk

[![Version](https://img.shields.io/badge/release-v2.4.0%20Plato's%20Light-0ea5e9)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-22c55e)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6)](pyproject.toml)
[![CPU Install](https://img.shields.io/badge/CPU%20install-Zero--PyTorch-a855f7)](#quickstart)
[![Receipts](https://img.shields.io/badge/receipts-SHA--256%20locked-f59e0b)](results/SHA256SUMS.txt)

**Portable 3-bit working memory for LLMs, with cross-model and cross-family KV-cache swapping.**

> *to my dad for supporting me even when he didn't understand it*
>
> *to internet.dev and jimmy lee for being the most awesome place in seattle, the real frontier of creativity*
>
> *to the deepmind team for making gemma4 so interesting that i decided to start studying how llms work more closely*
>
> *to andy barr, who never stopped believing in me*
>
> *thank you*

---

## TL;DR (Plain English)
hawk cracked platos light 

Every time you switch models, restart a coding session, or hand off a task between agents, the new model has to re-read your entire repository or document from scratch. That prefill pass burns GPU time and VRAM, and a standard KV cache is locked to the exact model checkpoint that generated it. You could not move it from a 2B model to a 4B model, let alone from a Google model to an Alibaba model.

**KVHawk** turns an LLM's KV cache into a small, content-addressed, 3-bit file (`.kvimage` / `.kvlight`) that behaves like virtual memory:

- **Prefill once, mount in milliseconds:** Compress a 32K-token context to 3 bits and mount it in **`116.81 ms`** instead of **`3,552.12 ms`** of live A100 prefill (**`30.41×`** total TTFT speedup; **`0.536 ms`** Triton unpack).
- **Patch on file saves:** Edit one file in a mounted repo and KVHawk updates only the changed slice (`.kvlayer`) rather than re-reading the codebase.
- **Fork and roll back in microseconds:** Spawn isolated copy-on-write agent branches in `25–44 µs` without duplicating VRAM.
- **Zero-GPU local runtime included:** `pip install -e .` installs a pure-CPU ONNX INT8 + Tree-sitter AST symbol-graph gateway (`kvhawk up`) and MCP server for Claude Code, Cursor, Cline, Aider, and Antigravity, with no PyTorch dependency.

### What is new in `v2.4.0` ("Plato's Light")

`v2.4.0` demonstrates **full-context 3-bit KV-cache swapping across model families and incompatible tokenizers without giving the receiver the prefix text:**

- **`Google Gemma-4-E4B` [24] (SentencePiece, 4 global layers) → 3-bit `.kvlight` → `Alibaba Qwen3-8B` [24] (151K BPE, 36 GQA layers):** Gemma-4 reads an unseen `~7K`-character ops document (`1,916–1,958` Gemma-4 tokens / `1,760–1,807` Qwen3 tokens), compresses its pre-RoPE global KV cache through a 6-band cross-covariance PLS hub [8] into a 3-bit `.kvlight` wire file containing zero token IDs, and hands that file to Qwen3-8B. Qwen3 never sees the prefix text, yet retrieves counterfactual facts buried **`6,511–6,628` characters** before the query at **`64.0%` (`16/25`)** accuracy and **`56.0%` (`14/25`)** on single-fact counterfactual swaps (**`10/25` verbatim paired double-flips**), plus **`20.0%` (`4/20`)** on unseen-repo CodeQA. All four negative controls (`wrong_cartridge`, `seam_only`, `random_or_shuffled_spoke`, `no_context`) score **`0.0%` (`0/25`)** on Track A.
- **`Gemma-4-E2B` ↔ `Gemma-4-E4B` (same family, mismatched depth and width):** Bidirectional 3-bit KV transfer between `3L×512d` and `4L×1024d` reaches **`52.0%`** Track A counterfactuals (`40.0%` cf-swap, `7/25` paired double-flips), **`60.0%`** long multi-turn carryover (`>= 500` tokens), and verbatim recovery of random eval-time hex nonces (`kvh_a7d3`, `kvh_26a4`, `kvh_49e2`) buried `1,135–3,882` characters back, with **`0.0%`** across all four negative controls.

---

## Verbatim 3-Bit Cross-Family Flips (`Gemma-4-E4B` → `Qwen3-8B`)

In each pair below, **Gemma-4-E4B** prefilled an unseen ops runbook and wrote a **3-bit `.kvlight` file**. **Qwen3-8B** mounted that file under `ZeroPrefixLeakageGuard` (asserting Qwen3 never receives the prefix tokens). We then changed one fact `~6,550` characters before the query in Gemma-4's input, wrote a second 3-bit file, and asked Qwen3 the identical question:

| Task (`ctx_len` in Qwen3 BPE) | Base 3-Bit `.kvlight` (`mounted`) | Swapped 3-Bit `.kvlight` (`cf`) | `wrong_cartridge` | `seam_only` |
| :--- | :--- | :--- | :--- | :--- |
| **On-Call Commander** (`1,779` tok) | `Answer: Vega` | **`Answer: Orion`** | `Answer: incident_commander` | `Answer: incident_commander` |
| **Cipher Suite** (`1,786` tok) | `Answer: AES_256_GCM` | **`Answer: CHACHA20_POLY1305`** | `Answer: AES-256-GCM-SHA384` | `Answer: AES256-GCM-SIV` |
| **Artifact Mirror** (`1,775` tok) | `Answer: us-west-2` | **`Answer: ap-northeast-1`** | `Answer: artifact_mirror_region` | `Answer: artifact_mirror_region` |
| **Billing Residency** (`1,787` tok) | `Answer: ca-central-1` | **`Answer: eu-west-2`** | `Answer: billing_residency_zone=eu-west-1` | `Answer: billing_residency_zone` |
| **ECC Eviction Verb** (`1,788` tok) | `Answer: DRAIN` | **`Answer: ISOLATE`** | `Answer: no_preemption` | `Answer: no_action` |
| **Egress Default Rule** (`1,792` tok) | `Answer: DENY_ALL` | **`Answer: ALLOW_VERIFIED`** | `Answer: egress_default_allow` | `Answer: allow-all` |

All 10/25 paired double-flips, all 4/20 unseen-repo CodeQA hits (`CrossModelTeleportSpec`, `PLSHubResult`, `WorkspaceWatcher`, `16`), and all 1,820 raw per-example traces are checked into [`results/v243b/V243B_PLS_E4B_QWEN3_RECEIPT.md`](results/v243b/V243B_PLS_E4B_QWEN3_RECEIPT.md), [`v243b_e4b_qwen3_verified_receipt.json`](results/v243b/v243b_e4b_qwen3_verified_receipt.json), and [`v243b_pls_strict_examples.jsonl`](results/v243b/v243b_pls_strict_examples.jsonl).

---

## Comparison with Related Work

Plato's Light builds on the Platonic Representation Hypothesis [6] and joins recent systems exploring cross-model latent and KV-cache transfer [1–5, 7]:

| System / Paper | What Transfers | Context Type | Wire Compression & Mount Latency | Alignment / Training Cost |
| :--- | :--- | :--- | :--- | :--- |
| **DroidSpeak** [5] *(Liu et al., 2024)* | Same-base fine-tuned LLM KV caches | Multi-token shared prefixes | Full precision; selective layer recomputation | Training-free (same base weights required) |
| **Cache-to-Cache (`C2C`)** [3] *(Fu et al., ICLR 2026)* | Cross-model KV caches via neural projector + gating | Multi-token prompts (sharer → receiver fusion) | Full precision (`~2.5×` avg latency speedup vs text handoff) | Trained pairwise neural fuser + layer gates |
| **Closed-Form Linear KV Transfer** [4] *(Heo et al., NVIDIA, Aug 2026)* | Same-family cross-size KV caches (e.g. Qwen3 14B → 32B) | Multi-token prefixes | Full precision | Gradient-free ridge mapping (same family) |
| **Swarm Telepathy (`SwaT`)** [2] *(Alabdulkareem et al., MIT CSAIL, Oct 2026)* | Full KV caches across families (Llama, Qwen, Gemma; incl. VLM → text) | Unseen multi-token contexts | Pairwise full-precision mappers + compaction (`~4×` vs text) | Pairwise mappers (`< 50M` tokens, `< 1` GPU-day) |
| **Plato's Key** [1] *(Cheng, Liu, Yau, & Ré, Stanford Hazy Research, Nov 2026)* | 1 hidden-state key vector at 1 token (12 base models, 8 families; `41%` median vs `55%` self-swap, `99%` `A→B→C`) | Parametric 1-hop facts already stored in weights (`France → Paris`) | Full-precision single vector (interpretability; no KV speedup) | Zero backprop (closed-form Procrustes [9] + 1 global scale) |
| **KVHawk Plato's Light (`v2.4.0`)** | **Full `~2K`-token KV caches across families & tokenizers** (instruct models) | **Unseen counterfactual docs (`64%` / `56%` cf-swap vs `0%` controls)** | **3-bit `.kvlight` wire file + `0.536 ms` Triton unpack (`30.41×` real `32K` TTFT)** | **Shared 6-band PLS hub [8] + residual spokes (`20.4 min` on 1× A100; `240` PLS + `256` Stage-1 seqs from disjoint `1.5M`-tok corpus)** |

**Meaning vs. spelling across tokenizers:** Across mismatched tokenizers (`SentencePiece → 151K BPE`), semantic facts (`64.0%` Track A / `56.0%` cf-swap) and real repository symbols (`20.0%` CodeQA) transfer through pointwise spokes, whereas arbitrary synthetic hex strings (`kvh_XXXX`) drop to `0.0%` (compared with `15.0%` same-family on `Gemma-4-E2B → E4B`). Semantic context aligns across families; exact subword spelling of out-of-distribution nonces remains tokenizer-bound under pointwise projections.

---

## Verified Benchmarks (`v2.4.0`)

All accuracy numbers below come from the SHA-256 locked zero-leakage evaluator ([`benchmarks/v228/eval_kvlight_strict.py`](benchmarks/v228/eval_kvlight_strict.py), `v2.2.8-eval-rev5`, digest in [`EVAL_KVLIGHT_STRICT.sha256`](benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256)): `ZeroPrefixLeakageGuard` verifies the receiver never receives prefix tokens, zero source token IDs cross the wire, and training uses a strictly disjoint `>= 1.5M`-token corpus.

### 1. Cross-Family, Cross-Tokenizer (`Google Gemma-4-E4B` → `Alibaba Qwen3-8B`)

Donor: `google/gemma-4-E4B-it` (SentencePiece, 4 global layers) · Receiver: `Qwen/Qwen3-8B` (151K BPE, 36 GQA layers) · Wire: 6-band (`3,072d`) Span-Aligned PLS Hub + 3-bit `.kvlight` · GPU: `NVIDIA A100-SXM4-40GB` · Receipt: [`results/v243b/V243B_PLS_E4B_QWEN3_RECEIPT.md`](results/v243b/V243B_PLS_E4B_QWEN3_RECEIPT.md).

| Arm (`E4B → 3-bit .kvlight → Qwen3-8B`) | Track A SemCF (`N=25`) | Track B CodeQA (`N=20`) | `OracleCont KL` *(↓ better)* | `Attn-Out Cos` |
| :--- | ---: | ---: | ---: | ---: |
| `native_oracle` *(Qwen3 reads full text)* | `100.0%` (`25/25`) | `90.0%` (`18/20`) | `0.000` | `1.000` |
| **`mounted` (3-bit `.kvlight` from Gemma-4)** | **`64.0%` (`16/25`)** | **`20.0%` (`4/20`)** | **`1.778`** | **`0.752`** |
| **`counterfactual_nonce_swap` (3-bit `.kvlight`)** | **`56.0%` (`14/25`)** *(10/25 double-flips)* | `0.0%` (`0/20`) | **`1.996`** | **`0.724`** |
| `wrong_cartridge` *(mismatched 3-bit file)* | `0.0%` (`0/25`) | `0.0%` (`0/20`) | `4.826` | `0.693` |
| `seam_only` *(last 48 tokens only, no KV)* | `0.0%` (`0/25`) | `5.0%` (`1/20`) | `5.192` | `0.684` |
| `random_or_shuffled_spoke` *(matched norm)* | `0.0%` (`0/25`) | `0.0%` (`0/20`) | `5.259` | `0.555` |
| `no_context` *(question only)* | `0.0%` (`0/25`) | `0.0%` (`0/20`) | `5.912` | `0.629` |

Notes:
- 3-bit QAT outperformed BF16 on counterfactual swaps (`56.0%` / `10/25` double-flips vs. BF16 `40.0%` / `7/25`; `OracleCont KL 1.778` vs. `2.266`).
- MultiTurn (`N=20`) is excluded from this table because Qwen3-8B echoed the field label before the value even in `native_oracle` (e.g., `Answer: write_back 256` instead of `Answer: 256`), causing the locked single-token grader to score `native_oracle` itself at `1/20` (`5.0%`). All 1,820 rows including MultiTurn are preserved verbatim in [`v243b_pls_strict_examples.jsonl`](results/v243b/v243b_pls_strict_examples.jsonl).

### 2. Same-Family Bidirectional (`Gemma-4-E2B` ↔ `Gemma-4-E4B`)

Locked `v2.2.8-eval-rev5` zero-shot run on `NVIDIA RTX PRO 6000 Blackwell` (`G4`, 96 GB): [`results/v234/V234_EVAL_REV5_STRICT_REPORT.md`](results/v234/V234_EVAL_REV5_STRICT_REPORT.md) · [`v234_eval_rev5_strict_report.json`](results/v234/v234_eval_rev5_strict_report.json) · [`v234_eval_rev5_strict_examples.jsonl`](results/v234/v234_eval_rev5_strict_examples.jsonl).

| Direction (`3-bit .kvlight`) | Arm | Track A SemCF (`N=25`) | Track B CodeQA (`N=20`) | Long MultiTurn (`N=20`, `>=500` tok) | `OracleCont KL` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`E2B → E4B`** (`3L×512d → 4L×1024d`) | `native_oracle` | `100.0%` | `90.0%` | `95.0%` | `0.000` |
| **`E2B → E4B`** | **`mounted` (3-bit)** | **`52.0%`** | **`15.0%`** | **`60.0%`** | **`1.082`** |
| **`E2B → E4B`** | **`counterfactual_swap` (3-bit)** | **`40.0%`** *(7/25 double-flips)* | **`15.0%`** *(`kvh_a7d3`, `kvh_26a4`, `kvh_49e2`)* | **`35.0%`** *(7/20 double-flips)* | **`0.900`** |
| **`E2B → E4B`** | All 4 negative controls | **`0.0%`** | **`0.0%`** | **`0.0%`** | `3.481–10.458` |
| **`E4B → E2B`** (`4L×1024d → 3L×512d`) | **`mounted` (3-bit)** | **`36.0%`** | `5.0%` | **`25.0%`** | **`1.500`** |
| **`E4B → E2B`** | **`counterfactual_swap` (3-bit)** | **`28.0%`** *(4/25 double-flips)* | `5.0%` *(`kvh_7442`)* | **`15.0%`** | **`1.042`** |
| **`E4B → E2B`** | All 4 negative controls | **`0.0%`** | **`0.0%`** | **`0.0%`** | `4.001–8.589` |

### 3. Real-Prefill `32K` Mount Latency (`v2.3.5-triton-mount`)

Same-container `NVIDIA A100-SXM4-40GB`, `torch.cuda.synchronize()`, timed against live single-shot `google/gemma-4-E2B-it` BF16 SDPA prefill and a live `48`-token seam prefill (`58.941 ms`). Receipt: [`results/v235/triton_mount_a100_real_prefill_bench.json`](results/v235/triton_mount_a100_real_prefill_bench.json) · Kernel: [`src/kvhawk/light/triton_mount.py`](src/kvhawk/light/triton_mount.py).

| Context | Real Native Prefill | Eager Python Unpack | Fused Triton 3-Bit Unpack | Real GPU Mount (`H2D+Unpack+Spoke+Seam`) | Real Total TTFT *(incl. parse)* | Speedup (GPU / Total) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | `109.54 ms` | `125.40 ms` | **`0.295 ms`** (`426×`) | `64.60 ms` | **`68.38 ms`** | **`1.70×` / `1.60×`** |
| **8K** | `253.03 ms` | `289.15 ms` | **`0.376 ms`** (`769×`) | `69.98 ms` | **`76.94 ms`** | **`3.62×` / `3.29×`** |
| **16K** | `784.77 ms` | `598.75 ms` | **`0.416 ms`** (`1,438×`) | `78.43 ms` | **`90.09 ms`** | **`10.01×` / `8.71×`** |
| **32K** | **`3,552.12 ms`** | `1,290.39 ms` | **`0.536 ms`** (**`2,406×`**) | **`92.36 ms`** | **`116.81 ms`** | **`38.46×` / `30.41×`** |

---

## How Plato's Light Works

```text
  Donor Model (e.g. Gemma-4-E4B)              Receiver Model (e.g. Qwen3-8B / E4B)
  ──────────────────────────────              ──────────────────────────────────
  1. Prefill prefix text once                 5. Never sees prefix text (Lock 2 Guard)
  2. Strip RoPE → Pre-RoPE Global K,V         6. Fused Triton 3-bit unpack (0.536 ms @ 32K)
  3. Write Spoke → Shared PLS Hub (6 bands)   7. Read Spoke → Target Pre-RoPE K,V + Target RoPE
  4. Pack Unit-Sphere 3-Bit .kvlight wire ──▶ 8. Splice 48-token native local seam → Decode
     (utf8_byte_spans + 3-bit K/V; 0 token IDs)
```

Three design decisions separate working cross-family transfer from naive projections that score `0.0%`:

1. **Span-Aligned Cross-Covariance PLS Hub ([`src/kvhawk/light/pls_hub.py`](src/kvhawk/light/pls_hub.py)):** Stacked SVD (`[X_A, X_B]`) lets each family route ~51% private variance into orthogonal hub axes, producing flattering self-roundtrip angles (`14°–17°`) while failing cross-family alignment (`~46°–51°`). Two-block Partial Least Squares [8] on shared UTF-8 byte spans ([`utf8_span_lattice.py`](src/kvhawk/light/utf8_span_lattice.py)) maximizes cross-family covariance directly and drops private modes.
2. **Pre-RoPE 3-Bit Quantization + Fused Triton Unpack ([`spec.py`](src/kvhawk/light/spec.py), [`triton_mount.py`](src/kvhawk/light/triton_mount.py)):** Inverting RoPE [11] before writing lets each receiver apply its own rotary geometry on mount. Unit-sphere 3-bit quantization [10] cuts wire size while a single-launch Triton kernel unpacks `32K` slots in `0.536 ms` (`< 1.5e-6` FP32 parity).
3. **Functional Attention-Output Training + 48-Token Native Seam:** Residual spokes train on `Q/W_O`-weighted attention readout, attention-weighted V concentration, and contrastive wrong-cartridge KL margin on a disjoint `>= 1.5M`-token corpus, leaving local sliding-window layers untouched and replaying only the final `48` tokens natively (analogous to seam recomputation in CacheBlend [15] and cross-context KV reuse in KVCOMM [16]).

---

## Quickstart

### 1. Local CPU Install & Demo (`Zero-PyTorch`)

```bash
git clone https://github.com/barrhawk/kvhawk.git && cd kvhawk
pip install -e .          # Pure CPU install (no torch, transformers, or triton)

kvhawk demo               # ~10 s on laptop CPU: mint + mount repo, live .kvlayer patches, rollback, tamper rejection
kvhawk demo --gpu         # Opt-in CUDA: live Gemma-4 cold vs warm TTFT over mounted repo
```

### 2. Mount Any Repository as a Local Gateway (`kvhawk up`)

Compiles a SHA-256 verified `.kvimage`, watches file saves for incremental `.kvlayer` updates, and serves an OpenAI-compatible gateway (`127.0.0.1:8742`) plus MCP configs for **Claude Code**, **Cursor**, **Antigravity**, **Cline / Continue**, and **Aider**:

```bash
kvhawk up ./your-repo                  # Mint/remount .kvhawk/, start watcher + gateway on :8742
kvhawk up ./your-repo --once           # Mount + HTTP self-check and exit
kvhawk up ./your-repo --print-configs  # Print Claude Code / Cursor / Cline / Aider snippets

# Register MCP directly in Claude Code, Cursor, or Antigravity
kvhawk init --client claude_code --client cursor --client antigravity --project-dir ./your-repo --mode hybrid_cpu --resolve-python --write
```

### 3. Verify Plato's Light & Frozen Digests (`0 GPU`)

```bash
# 1. Verify all 26 frozen receipts + SHA-256 locked evaluator (eval-rev5)
sha256sum -c results/SHA256SUMS.txt results/SHA256SUMS_v02.txt benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256

# 2. Verify Zero-PyTorch import purity on kvhawk + kvhawk.light
PYTHONPATH=src python3 -c "import sys, kvhawk, kvhawk.light; assert not {'torch','transformers','triton'} & set(sys.modules); print('ZERO_TORCH_OK')"

# 3. Run Plato's Light CPU tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src pytest -q \
  tests/test_v220_kvlight_cpu.py tests/test_triton_mount_cpu.py tests/test_v243_pls_hub_cpu.py
```

---

## Core Runtime & Kernels (`v0.5.0`–`v2.4.0`)

Beyond Plato's Light, KVHawk provides a copy-on-write virtual memory engine over frozen LLM weights (`0` weight updates):

| Subsystem | Verified Silicon Result | Hardware | Receipt |
| :--- | :--- | :--- | :--- |
| **8× Blackwell 1.1T `Ergo` (`LongBench-v2` [23] + `N=32` 128K CoW)** | **`66.0%`** vs. Stock BF16 `62.0%` (`p = 0.6875`, `100%` hard Code Repo) · **`26.95×` p50 TTFT** (`2.29 s` vs. `61.81 s`) · `N=32` 128K CoW in **`0.90 GiB/GPU`** (`35.82×` cut; Stock OOMs at `#21`) | `8× RTX PRO 6000` (`SM120`) | [`KVHAWK_ERGO_1T_LONGBENCH_8X_RECEIPT.md`](results/qualia_ergo/KVHAWK_ERGO_1T_LONGBENCH_8X_RECEIPT.md) |
| **Cross-Family `B=16` Action Cartridges [17] (`Qwen2.5/3`, `Llama-3.1`, `Gemma-4`)** | **`74.4×–120.5×`** VRAM cut · **`5.38×`** faster than BF16 SDPA · **`1.01×–1.04×`** of `B=1` latency · **`0/15`** red-team exfil leaks · **`0.0000 MiB`** unmount leak | `A100-40GB` & `L4-22GB` | [`V110_GEMMA4_ACTION_CARTRIDGES_REPORT.md`](results/V110_GEMMA4_ACTION_CARTRIDGES_REPORT.md) |
| **Live `vLLM 0.34.0` [12] Paged 3-Bit Offload (`KVHawkVLLMConnectorV1`)** | **`12/12`** grounded accuracy, `0` stale leaks · **`14.50×`** post-eviction TTFT (`352 ms` vs. `5.10 s`) · **`99.6%`** FA-2 [13] decode · **`4.72×`** host RAM cut | `L4-22GB` & `A100-40GB` | [`V090_VLLM_PAGED_OFFLOAD_RECEIPT.md`](results/V090_VLLM_PAGED_OFFLOAD_RECEIPT.md) |
| **3b/4b Register-Fed Decode Kernels (`KVH-027` [18] + NoPE FlashDecode)** | **`3.71×`** (3-bit) / **`3.55×`** (4-bit) vs. CUTLASS BF16 SDPA at 65K (`8.22×`–`16.77×` on Gemma-4 `D=512`) · **`cos = 0.999998`** · 4-token exact BF16 sink guard [14] | `L4-22GB` & `A100-40GB` | [`V120_HOPPER_WARP_KV_REPORT.md`](results/V120_HOPPER_WARP_KV_REPORT.md) · [`V120_NOPE_FLASHDECODE_REPORT.md`](results/V120_NOPE_FLASHDECODE_REPORT.md) |
| **POSIX `CoWKVTree` `fork()` / `rollback()` + Live Repo Drift** | **`25–44 µs`** `fork()` · **`19.46×`** VRAM cut at `N=32` · `0.0000 MiB` rollback leak · **25-commit repo drift:** `85.0%` vs. `75.0%` BF16 (`0/50` stale leaks, `3.71×` speedup) | `L4-22GB` & `A100-40GB` | [`V084_COW_FORK_RLVR_REPORT.md`](results/V084_COW_FORK_RLVR_REPORT.md) · [`V074_LIVE_REPO_DRIFT_REPORT.md`](results/V074_LIVE_REPO_DRIFT_REPORT.md) |
| **Mid-Sentence DTR + Multimodal `.kvimage` [19] + KV Security [20–22]** | **`16/16`** DTR recall (`4.23×–8.49×` stall speedup) · **`0.000 ms`** ViT re-encode (`6.48×` TTFT on `Qwen2.5-VL-7B`) · **`BlockJack`** `5/5` fault catch · **`KVMark`** `500/500` TPR · **`Isonomy`** timing AUC `1.00 → 0.56` | `RTX PRO 6000` & `L4-22GB` | [`V110_DECODE_TIME_RETRIEVAL_REPORT.md`](results/V110_DECODE_TIME_RETRIEVAL_REPORT.md) · [`V120_KVMARK_ISONOMY_REPORT.md`](results/V120_KVMARK_ISONOMY_REPORT.md) |

---

## Known Limitations

1. **Cross-Family Direction Asymmetry (`Qwen3-8B → Gemma-4-E4B`):** Forward `E4B → 3-bit → Qwen3-8B` sits at `24.26°` Phase-0 PLS angle and hits `64.0%` SemCF / `56.0%` cf-swap / `10/25` double-flips / `20.0%` CodeQA. The reverse direction (`36` Qwen3 layers → `4` Gemma-4 global layers) sits at `35.91°` and currently scores `0.0%` (`OracleCont KL = 5.077` BF16 / `4.984` 3-bit); we are actively debugging a receive-path bug where `random_or_shuffled_spoke` AttnCos (`0.746`) exceeded `mounted` (`0.474`).
2. **Cross-Tokenizer Meaning vs. Random Spelling:** Pointwise spokes transfer semantic facts (`64.0%` / `56.0%` cf-swap) and real repo identifiers (`20.0%`) across tokenizers, but score `0.0%` on random cross-tokenizer hex strings (`kvh_XXXX`). Verbatim cross-tokenizer spelling likely requires a cross-attention read head rather than pointwise token maps.
3. **Hybrid Recurrent Architectures:** Plato's Light transfers full-attention KV layers; hybrid models where `~75%` of layers carry recurrent linear-attention state (e.g., Gated DeltaNet) need a separate recurrent-state bridge beyond the 48-token seam.
4. **3-Band vs. 6-Band `32K` Mount Latency:** The `116.81 ms` (`30.41×`) A100 benchmark times the 3-band same-family wire format. The 6-band cross-family wire format doubles wire bytes (`~+35–50 ms` H2D/parse/spoke, still `~20×+` faster than `3.55 s` prefill).
5. **Short-Context Break-Even (`<= 4K–12K`):** Below `~4K` tokens for `.kvlight` (and `~12K` for NVMe `.kvimage` paging), raw native prefill is competitive with mount + 48-token seam overhead. KVHawk pays off at `>= 8K–128K+` contexts, multi-turn drift, multi-agent `fork()`, and cross-model handoffs.
6. **Same-Model Boundaries:** See [`CHANGELOG.md`](CHANGELOG.md) and [`paper/kvhawk_whitepaper.md`](paper/kvhawk_whitepaper.md) §7 for the `LongBench-v2` Multi-Doc RAG delta (`-5.0 pp`, `p = 0.38`), the zero-training `CoMem-DepthSplit` `j=0` requirement, and `vLLM` active-GPU BF16 scope.

---

## Repository Map

- **Plato's Light Library (`ZERO_TORCH_OK`):** [`src/kvhawk/light/`](src/kvhawk/light/) (`spec.py`, `pls_hub.py`, `triton_mount.py`, `fit_spoke.py`, `rope_invert.py`, `spine_svd.py`, `utf8_span_lattice.py`, `mlp_spoke.py`)
- **Locked Strict Evaluator & Recipes:** [`benchmarks/v228/eval_kvlight_strict.py`](benchmarks/v228/eval_kvlight_strict.py) · [`EVAL_KVLIGHT_STRICT.sha256`](benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256) · [`benchmarks/v243/`](benchmarks/v243/) (`train_eval_v243b_pls_e4b_qwen3.py`, `train_eval_v243_pls_e4b_inkling.py`, `train_eval_v243c_pls_e4b_llama3.py`)
- **Core Runtime & Kernels:** [`src/kvhawk/`](src/kvhawk/) (Zero-PyTorch CPU/MCP gateway, 3-bit Triton kernels, `CoWKVTree`, `MVCCSwarmCoordinator`, `KVHawkVLLMConnectorV1`, `BlockJackMACGuard`, `KVMark` / `Isonomy`)
- **Whitepaper & Guides:** [`paper/kvhawk_whitepaper.pdf`](paper/kvhawk_whitepaper.pdf) · [`DEMO.md`](DEMO.md) · [`docs/KVHAWK_UP_QUICKSTART.md`](docs/KVHAWK_UP_QUICKSTART.md) · [`docs/AI_INTEROP_GUIDE.md`](docs/AI_INTEROP_GUIDE.md) · [`CHANGELOG.md`](CHANGELOG.md)
- **Immutable Receipts & Raw JSONL Traces:** [`results/v243b/`](results/v243b/) · [`results/v234/`](results/v234/) · [`results/v235/`](results/v235/) · [`results/`](results/)

---

## References

1. **V. Cheng, J. Liu, M. Yau, and C. Ré** (Stanford Hazy Research, Nov 2026). *Plato's Key*. [hazyresearch.stanford.edu/blog/2026-11-25-platos-key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
2. **A. Alabdulkareem, I. Tenison, Y. Zhang, Y. Zhu, B. Katz, and D. Gutfreund** (MIT CSAIL & MIT-IBM, Oct 2026). *Swarm Telepathy: Prefill-Free KV-Cache Transfer Across Families*. [`arXiv:2610.15095`](https://arxiv.org/abs/2610.15095).
3. **T. Fu, Z. Min, H. Zhang, J. Yan, G. Dai, W. Ouyang, and Y. Wang** (ICLR 2026). *Cache-to-Cache: Direct Semantic Communication Between Large Language Models*. [`arXiv:2510.03215`](https://arxiv.org/abs/2510.03215).
4. **T. Heo et al.** (NVIDIA Research, Aug 2026). *Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse*. [`arXiv:2608.03893`](https://arxiv.org/abs/2608.03893).
5. **Y. Liu, E. Choukse, S. Lu, J. Jiang, and M. Musuvathi** (2024). *DroidSpeak: KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving*. [`arXiv:2411.02820`](https://arxiv.org/abs/2411.02820).
6. **M. Huh, B. Cheung, T. Wang, and P. Isola** (ICML 2024). *The Platonic Representation Hypothesis*. [`arXiv:2405.07987`](https://arxiv.org/abs/2405.07987).
7. **R. Jha, C. Zhang, V. Shmatikov, and J. X. Morris** (2025). *Harnessing the Universal Geometry of Embeddings (`vec2vec`)*. [`arXiv:2505.12540`](https://arxiv.org/abs/2505.12540).
8. **H. Wold** (1966). *Estimation of principal components and related models by iterative least squares*. In *Multivariate Analysis*, Academic Press; **J. A. Wegelin** (2000). *A Survey of Partial Least Squares (PLS) Methods, with Emphasis on the Two-Block Case*. Univ. of Washington Tech. Rep. 371.
9. **P. H. Schönemann** (1966). *A generalized solution of the orthogonal Procrustes problem*. *Psychometrika*, 31(1), 1–10.
10. **A. Zandieh, M. Daliri, M. Hadian, and V. Mirrokni** (ICLR 2026). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874).
11. **J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu** (Neurocomputing 2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864).
12. **W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica** (SOSP 2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180).
13. **T. Dao** (ICLR 2024). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691).
14. **G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis** (ICLR 2024). *Efficient Streaming Language Models with Attention Sinks*. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453).
15. **J. Yao, H. Li, Y. Liu, S. Ray, Y. Cheng, Q. Zhang, K. Du, S. Lu, and J. Jiang** (EuroSys 2025). *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*. [`arXiv:2405.16444`](https://arxiv.org/abs/2405.16444).
16. **H. Ye, Z. Gao, M. Ma, Q. Wang, Y. Fu, M.-Y. Chung, Y. Lin, Z. Liu, J. Zhang, D. Zhuo, and Y. Chen** (NeurIPS 2025). *KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems*. [`arXiv:2510.12872`](https://arxiv.org/abs/2510.12872).
17. **Z. Zhao and J. Flanigan** (Nov 2026). *Read Once, Answer Many: Parallel Prompting for Shared-Context LLM Inference*. [`arXiv:2611.15130`](https://arxiv.org/abs/2611.15130).
18. **J. Zhang** (Nov 2026). *Fast 4-bit KV-Cache Decoding on Hopper GPUs Without FP4 Hardware*. [`arXiv:2611.30027`](https://arxiv.org/abs/2611.30027).
19. **D. Wang and S. Xu** (Nov 2026). *Editable Video Context: Mid-Context KV-Cache Reuse for Context-Managing Video LLMs*. [`arXiv:2611.18718`](https://arxiv.org/abs/2611.18718).
20. **Q. Wang, J. Boy, J. Sander, Y. Gao, H. Hu, Y. Dong, T. Eisenbarth, and D. Oswald** (Nov 2026). *BlockJack: Cross-Tenant Redirection Fault Attacks on Paged KV Cache Address Translation in LLM Serving*. [`arXiv:2611.25945`](https://arxiv.org/abs/2611.25945).
21. **M. Beheshti and R. Xu** (Nov 2026). *KVMARK: Fragile Watermarking for KV-Cache Integrity in Latent Multi-Agent Systems*. [`arXiv:2611.20454`](https://arxiv.org/abs/2611.20454).
22. **B. Sun and C. Xiao** (Nov 2026). *Isonomy: Isolating Every Request from Timing Side Channels at Nearly Full-Sharing Throughput in Multi-Instance LLM Prefill*. [`arXiv:2611.27596`](https://arxiv.org/abs/2611.27596).
23. **Y. Bai, S. Tu, J. Zhang, H. Peng, X. Wang, X. Lv, S. Cao, J. Xu, L. Hou, Y. Dong, J. Tang, and J. Li** (2024). *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks*. [`arXiv:2412.15204`](https://arxiv.org/abs/2412.15204).
24. **Gemma Team, Google DeepMind** (2026). *Gemma 4 Technical Report*, [`arXiv:2607.02770`](https://arxiv.org/abs/2607.02770); **Qwen Team, Alibaba Cloud** (2025). *Qwen3 Technical Report*, [`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388).

---

## Citation

```bibtex
@software{kvhawk2026,
  title   = {KVHawk v2.4.0: Portable 3-Bit KV-Cache Virtual Memory and Cross-Family KV Swapping (Plato's Light)},
  author  = {KVHawk Contributors (barrhawk)},
  year    = {2026},
  version = {2.4.0},
  url     = {https://github.com/barrhawk/kvhawk},
  license = {Apache-2.0}
}
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)).
