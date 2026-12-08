# KVHawk: the 30-second Daily Driver demo (`v2.6.0`)

```bash
pip install kvhawk            # pure CPU, no torch
kvhawk                        # 3-step walkthrough (falls back to diagnostics on pipes)
kvhawk --skipcutscene         # zero-prompt diagnostics card, never reads stdin
kvhawk brief "how does auth work"   # compact verified context pack + token savings
kvhawk install-skills         # drop KVHawk rules/skill into Claude, Cursor, Antigravity, Codex...
```

Full flag list: [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md). MCP surface: [docs/MCP_TOOLS_REFERENCE.md](docs/MCP_TOOLS_REFERENCE.md).

---

## The 60-second `.kvimage` demo

The demo has one job: show the product loop on a real code repo, and say plainly what it doesn't prove.

> **mount a real repo once → ask questions fast, over and over → patch a stale fact live with a `.kvlayer` (0 stale hits) → roll it back → watch tampered bytes get rejected.**

```bash
pip install kvhawk          # Pure CPU from PyPI. Pulls numpy/onnxruntime/tokenizers/tree-sitter, NOT torch.
kvhawk demo                 # Tier A (default): CPU, zero PyTorch, zero model downloads, ~10 s
kvhawk demo /path/to/repo   # Run the same live mount + errata + tamper demo on your own repo

# Or clone from source (required for Tier B GPU scripts & the 9,100-row skeptic auditor below):
git clone https://github.com/barrhawk/kvhawk.git && cd kvhawk
pip install -e .            # Editable CPU install
kvhawk demo --gpu           # Tier B (opt-in): 3-bit pre-RoPE paged .kvimage on google/gemma-4-26B-A4B-it (~49 GB download, W4A16, fits a 22 GiB L4)
kvhawk demo --gpu --backend hf  # older Tier B: HF bf16 DynamicCache prefix reuse on google/gemma-4-E2B-it (~10 GB)
kvhawk demo --gpu --dry-run # Tier B plan only (blocks, graded questions, model id), no torch import
python examples/demo_60s.py # same as `kvhawk demo`, without installing
```

Useful flags: `kvhawk demo <path/to/your/repo>` mounts your own repo. Symbols, the caller target, and the rename target are picked automatically from top-level Python defs, or you can set them with `--symbol S` (repeatable), `--callers-of F`, `--rename OLD:NEW`, `--ask "free text"`. Also available: `--repeats N`, `--mode hybrid_cpu` (adds ONNX INT8 dense vectors and downloads `bge-small`), `--json out.json`, `--keep`/`--store DIR` to keep the minted image.

By default the target is a **snapshot of the installed `kvhawk` package source** (51 Python files, ~824K indexed tokens). `demo.py` is excluded so the demo can't "find" its own query strings. The snapshot goes in a temp dir, and the install itself is never touched.

## 30-second Plato's Light skeptic audit (CPU, zero PyTorch, zero SciPy)

Before trusting a single cross-family `.kvlight` number in the README, re-verify all **`9,100` raw `eval-rev5` JSONL records** and both **`32K` Triton 3-bit mount benches** locally in ~1 second using Python's standard library alone:

```bash
# 1. Verify frozen SHA-256 manifests (Stage-1/2.5, v0.2, locked eval-rev5 harness)
sha256sum -c results/SHA256SUMS.txt results/SHA256SUMS_v02.txt benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256

# 2. Independently recompute Fisher exact, Binomial dual-flip p-values, 1,000-resample CIs, and Triton math
python3 scripts/audit_platos_light_receipts.py \
  --eval-script benchmarks/v228/eval_kvlight_strict.py \
  --jsonl \
    results/v234/v234_eval_rev5_strict_examples.jsonl \
    results/v243b/v243b_pls_strict_examples.jsonl \
    results/platos_light_qualia_blackwell/v243b_fix/v243b_pls_strict_examples.jsonl \
    results/v245_stage1/v245_stage1_e4b_qwen3_strict_examples.jsonl \
    results/platos_light_qualia_blackwell/v244_star/v244_star_strict_examples.jsonl \
  --triton-bench \
    results/v235/triton_mount_a100_real_prefill_bench.json \
    results/platos_light_qualia_blackwell/v235b_triton_mount_qwen3_32k.json
```

Expected output: **`Cryptographic & Arithmetic Integrity: PASS`** (matching [`results/PLATOS_LIGHT_AUDIT_PACK.md`](results/PLATOS_LIGHT_AUDIT_PACK.md)), with all negative-control caveats surfaced verbatim.

## What each step actually does (Tier A)

| Step | Real code path | What is checked |
| :--- | :--- | :--- |
| 1. Mint | `KVImageStore.build_image` (tree-sitter AST chunking, token TLB, symbol graph, per-file SHA-256 manifest) | Wall-clock mint time, files/blocks/symbols/edges, on-disk bytes |
| 2. Mount | `KVHawkWorkspace.mount_image(verify=True)`: re-hashes every file, mmaps it, no re-encode | Mount time vs mint time |
| 3. Ask | `find_symbol`, `graph_neighbors(direction="in")`, `search`, each run 5× | p50 latency. Each definition answer is **graded against the source file on disk** with an independent regex (rank-1 hit must cover the real `def`/`class` line). Every caller file must really mention the callee. Free-text results are printed but not graded. |
| 4. Errata | `commit_layer(files=...)` renames a function in **every** file that mentions it; then `pop_layer` | The new name resolves from the `layer:` source. **Stale hits** = any hit across `find_symbol(old)` + `search(old, top_k=20)` + `graph_neighbors(old)` that is tombstoned or still contains the old identifier. Must be 0. After rollback, the old name must resolve to the *same block id* and the new name to 0 hits. |
| 5a. Tamper image | Flip 1 bit in `string_pool.bin` on disk → `verify_image` + a fresh `mount_image` | Both refuse. The byte is restored and verification passes again. |
| 5b. Tamper layer | Re-stack the saved errata `.kvlayer` (`load_layer`, verified, no re-encode), then edit 1 byte of a stored block's text in its manifest | `load_layer` raises `Layer checksum mismatch` |
| 5c. BlockJack | Bind every mounted block into `BlockJackMACGuard` + `KVGuardShadowVerifier`, verify every lookup, flip bit 3 of `seq_len` on the answer block | `BlockJackFaultError(block_table_bitflip_or_tamper)` |

### What's caveated

- **5c is not a GPU-memory attack.** On CPU there is no physical KV slab. `data_ptr` is a synthetic logical address. Step 5c runs the same HMAC/shadow-invariant code that guards CUDA block tables (`kv_block_guard.py`) against an in-memory bit flip. It does not demonstrate Rowhammer resistance on real hardware.
- **BlockJack authenticates block-table metadata** (pointer, `seq_len`, generation, tenant), not KV/text content bytes. Content tampering is caught by the SHA-256 checks in 5a and 5b. Those checks run at verify/mount/load time, not on every read.
- **Tier A has no model and no KV tensors.** In Tier A, "mint" means the CPU retrieval index (AST blocks + token TLB + symbol graph), not pre-RoPE 3-bit KV. Tier A answers questions with code locations, not prose.
- The `.kvlayer` errata replaces **whole files** (here, 3 files → 285 blocks tombstoned and re-added). It is not a surgical one-block patch.
- Definition answers for classes point at the class *header* block (e.g. `images.py:260-264`), because that is how the AST chunker splits large classes.
- Lexical mode is the default so the demo needs zero downloads. Free-text ranking is BM25-style and is not graded.

> **Honest caveat (printed by the demo):** the cold mint is a one-time cost. KVHawk is strongest on code repos (symbols, callers, errata) and still trails plain 8K RAG on multi-doc prose (LongBench-v2 Multi-Doc 46% vs 56%, see README §0).

## Bug found by building this demo (fixed in this branch)

The first real run printed `commit: +328 blocks, 0 stale blocks tombstoned ... stale: 9 hits ... FAIL`. A `.kvlayer` committed on top of a **mounted `.kvimage`** never shadowed the image's base blocks. `_find_active_bids_for_paths` only looked at `file_to_bids` and the lexical overlay, while image blocks live in mmap shards. So the old and new versions were both served. Fix: `workspace.py::_find_active_bids_for_paths` now also resolves mounted-image blocks through the new `SymbolGraphIndex.mounted_file_paths()` + `get_file_bids()`. `tests/test_demo_cpu.py` asserts `tombstoned_blocks > 0` and `stale_hits == 0`.

## Tier B (`--gpu`, default `--backend 3bit`): real 3-bit pre-RoPE paged `.kvimage` on Gemma-4 26B-A4B

Code: `src/kvhawk/demo_tierb_3bit.py`. Colab driver: `demo/colab_tier_b_3bit.py`. One live Colab L4 run, transcript in
`demo/transcript_tier_b_3bit.txt`, JSON in `demo/tier_b_3bit_colab_l4.json`.

1. **Plan (CPU, no torch).** The repo (default: the kvhawk package snapshot, `demo*.py` excluded) is cut into `# FILE: path (lines a-b)` blocks. The blocks that hold the ground truth for the 4 questions are always included. Whole small files (sorted by name) are added as filler up to ~30K tokens, and two trailing filler blocks form a *live tail*.
2. **Mint (process 1).** Stream-load `google/gemma-4-26B-A4B-it` as W4A16 (v0.6.1 `cfg_C_untied`, 13.85 GiB). Run the K==V condition-number gate. Prefill each `<= 4,096`-token segment as `[bos] + prev_256_tokens + segment_i` (`--segment-tokens 4096 --left-ctx 256`, default; pass `--segment-tokens 511 --hypic-seam-window 32` for independent 511-token micro-blocks), take ONLY the segment's **pre-RoPE** global-layer V, quantize it to 3-bit Lloyd-Max (`pure3b_lloyd_max`, K==V single buffer), and write a SHA-256 pinned `.kvimage` dir (per-layer `v_idx`/`v_norm` + manifest with block offsets, token ids, codec fingerprint).
3. **Serve (process 2 = genuine cold restart).** Re-load the model, verify every image file's SHA-256, mmap the image into pinned host memory, build the BF16 header sink, and capture the CUDAGraph `C=1` paged 3-bit decode runner (`Gemma4Paged3BitCudaGraphDecodeRunner`, 9.18 s one-time cold-boot capture). Then for each question: H2D copy + fused Triton RoPE/K-from-V repack into `PreallocTurboQuantKVCache` (the **page-in**), optional batched HYPIC seam-window repair (`--hypic-seam-window 0` default for 4K segments; `32` for segment or micro-block seam repair, reusing `hypic_seam_recompute.py`), live prefill of the 523-token tail + question into a BF16 live pool, and CUDAGraph greedy decode (48 tokens max; pass `--no-cuda-graph` for eager Triton). On Q0, a mandatory CUDAGraph-vs-eager parity gate verifies exact single-step & multi-step parity against eager Triton on the same paged cache. **TTFT = page-in (+ seam repair) + live prefill + first token.**
4. **BF16 baseline (same process, same GPU, same token ids).** HF `DynamicCache` full prefill of header + all 30,266 context tokens + question in 1,024-token chunks, then greedy decode.
5. **Parity.** First-step logits, 3-bit vs BF16: argmax agreement, top-5 overlap, cosine, KL.

### Real numbers (NVIDIA L4 22 GiB, torch 2.14.1+cu130, transformers 5.22.1, triton 3.8.0)

Measured on the same 30,266-token repo plan (`demo/tier_b_3bit_colab_l4.json` + earlier independent-block sweep `demo/tier_b_3bit_independent_hypic64_96_serve.json`):

| | **4K segments (`W_seam=0`, default) + CUDAGraph** | **4K segments + HYPIC `W_seam=32` + CUDAGraph** | Indep. 511-tok + HYPIC `W_seam=32` (eager) | BF16 full prefill |
| :--- | :--- | :--- | :--- | :--- |
| Context | 30,266 tok (8 × `<= 4K` segments, `left_ctx=256`, 12 files) + 45 header + Q | same 8 × `<= 4K` segments (256 seam tok = 0.85% seam / 2.57% total recompute) | 30,266 tok (71 indep. blocks, `left_ctx=256`, 9.02% recompute) | same 30,311 + question token ids |
| KV bytes/token (5 global layers) | **1,940 B** (58.7 MB on disk) | **1,940 B** (58.7 MB on disk) | **1,940 B** (58.7 MB on disk) | 20,480 B K+V → **10.56× smaller** |
| One-time mint | **27.66 s** (+160.5 s model load, excluded) | (same `.kvimage`) | 31.84 s (+150.7 s model load, excluded) | n/a |
| Cold boot (serve) | model load 157.5 s, SHA-256 verify 175 ms, mount 76 ms, Triton warmup 14.8 s, CUDAGraph capture 9.18 s | (same process) | model load 147.9 s, SHA-256 verify 176 ms, mount 73 ms | (same process) |
| Page-in (+ seam) per question | **23.98 ms p50** (0% seam recompute) | 1,023 ms p50 (24 ms page-in + 998.5 ms HYPIC seam) | 2,194 ms p50 (23 ms page-in + 2,172 ms HYPIC seam) | n/a |
| TTFT p50 | **730.9 ms** → **23.54× faster** | **1,748.3 ms** → **9.84× faster** | **2,910 ms** → **5.94× faster** | **17,202 ms** |
| Decode p50 | **32.71 tok/s** (CUDAGraph, **4.41×** vs 7.35 tok/s eager Triton) | **32.45 tok/s** (CUDAGraph) | 7.66 tok/s (eager Triton) | 8.84 tok/s (eager HF) |
| Peak VRAM (whole process, incl. 13.9 GiB weights) | 14.94 GiB (3-bit KV cache alloc 277.6 MiB) | 14.94 GiB | 14.70 GiB | 16.99 GiB → 1.14× |
| Graded vs source (4 Qs) | **4/4** (Q0, Q1, Q2, Q3 PASS) | **4/4** (Q0, Q1, Q2, Q3 PASS) | **2/4** (Q1, Q2 PASS) | **4/4** |
| First-token agreement vs BF16 | **4/4** (cos 0.992 / 0.969 / 0.984 / 0.982; KL 0.016–0.240) | **4/4** (cos 0.991 / 0.972 / 0.987 / 0.986; KL 0.010–0.324) | **4/4** (cos 0.974 / 0.974 / 0.976 / 0.779; KL 0.016–0.030 on def Qs) | reference |

Mandatory Q0 CUDAGraph-vs-eager parity gate on the 30K paged cache:
- `step1_argmax_match=True`, `step1_logit_cosine=0.999982`, `step1_max_abs_diff=0.50867`, `multi_step_exact_match=True` (`16/16` tokens identical), eager `7.35 tok/s` → CUDAGraph `32.38 tok/s` (**4.41× speedup**, **PASS**).

Why `4K` segments (`W_seam=0`) remains the default: both `W_seam=0` and `W_seam=32` (256 seam tokens = 0.85% seam recompute across 8 segments) hit **4/4** graded accuracy and **4/4** first-token match, while `W_seam=0` delivers **2.39× lower TTFT** (`730.9 ms` = 23.54× vs BF16, vs `1,748.3 ms` = 9.84× for `W_seam=32`) and lower KL on Q0/Q3.

Earlier independent-block HYPIC sweep (`<= 25%` recompute cap, 71 × 511-tok blocks, L4):
- `W_seam=0` (1.7% tail only): **0/4**, first-token 3/4, TTFT p50 **689.5 ms** (25.08×).
- `W_seam=32` (9.02% total recompute): **2/4** (Q1 `kv_block_guard.py`, Q2 `symbol_graph.py`), first-token **4/4**, KL 0.016–0.030 on def Qs, TTFT p50 **2,910 ms** (5.94×).
- `W_seam=64` (16.32% total recompute): **1/4** (Q2), first-token **4/4**, TTFT p50 **4,660 ms** (3.79×).
- `W_seam=96` (23.60% total recompute): **2/4** (Q2 `symbol_graph.py`, Q3 `export_image`), first-token **4/4**, TTFT p50 **6,761 ms** (2.61×).
- Full Triton 3-bit prefill (no paging, control) scored **4/4** (cos 0.993–0.996).

### Honest caveats

- **Independent 511-token block composability vs 4K segments:** 4K-segment minting (`left_ctx=256`, `W_seam=0`, default) hits **4/4** at 730.9 ms TTFT (23.54× vs BF16), trading per-511-block edit granularity for 4K segment cartridges. Independent 511-token blocks at 30K tokens still cap at 2/4 even with `left_ctx=256` + HYPIC `W_seam=32..96` because stitching 71 independent blocks with 25/30 sliding layers cold weakens binding between interior definitions and `# FILE:` headers.
- **CUDAGraph decode at 30K paged context is 32.71 tok/s on L4 (not 60.93 tok/s):** v0.6.1's 60.93 tok/s was measured on short dense KV. At 30K tokens, each decode step runs Split-K 3-bit Triton attention over 29,743 paged tokens + 568+ BF16 live tokens across the 5 global layers (~13 ms/tok attention + ~17 ms/tok W4A16 MoE/MLP = ~30.6 ms/tok), which is still a **4.41×** zero-drift speedup over eager Triton (`7.35 tok/s`) and **3.70×** faster than eager HF BF16 (`8.84 tok/s`).
- **K==V single buffer is Gemma-4 specific**: global layers have no `v_proj`, so K is rebuilt from the 3-bit V × `k_norm.weight` at page-in. The gate measured min layer-mean cos 0.9826 (threshold 0.965). Other model families need dual K+V (~3.9 KB/tok).
- **Only the 5 global layers are paged.** The 25 sliding-window layers never see the paged context. They see only the live tail + question, and that live prefill dominates TTFT.
- **The BF16 baseline is HF eager/SDPA chunked prefill on W4A16 weights**, not a tuned FlashAttention BF16 server. A faster BF16 prefill would shrink the 23.5× gap. For reference, the same box's full *Triton* 3-bit prefill of the context took ~32 s.
- **VRAM ratio is ~1.14× whole-process** (14.94 vs 16.99 GiB) because the 13.9 GiB of weights dominate at 30K tokens. The KV-only saving is the 10.56× bytes/token.
- Cold mint and model load are one-time but real: ~2.6 min of model load per process on L4, from local disk after a ~49 GB download, plus 9.18 s CUDAGraph capture at cold boot.
- Grading is strict and lexical: a definition answer passes only if it names the true file. A caller answer passes only if it names a true caller function found by regex.
- n = 4 questions, one run, one GPU. This is a demo, not a benchmark.

## Tier B, legacy backend (`--gpu --backend hf`)

Tier B re-mounts the repo on CPU, retrieves the blocks for each question (`find_symbol` + `search`), packs them into one shared context prefix (≤ 24K chars), and runs `google/gemma-4-E2B-it` in bf16:

- **cold TTFT** = a full prefill of context + question for each question,
- the context prefix KV is **minted once**,
- **warm TTFT** = `deepcopy(prefix KV)` + prefill of only the question suffix,
- a greedy answer is decoded from the warm cache, and the first token is cross-checked against the cold first token.

**Honest scope:** this is plain Hugging Face `DynamicCache` prefix reuse over KVHawk-retrieved blocks, not the 3-bit path above. The CPU-side tests (`test_demo_cli_gpu_dry_run_wiring_zero_pytorch` for `--backend hf`, `test_demo_cli_gpu_3bit_dry_run_zero_pytorch` for the default 3-bit backend) run `kvhawk demo --gpu --dry-run` with torch/transformers/triton blocked.

## Real captured transcripts

### Tier A: laptop CPU (`demo/transcript_tier_a.txt`)

Hardware: Intel Core i7-6820HQ (2016 laptop, 4C/8T), 62 GiB RAM, Linux, CPython 3.12, no GPU. The load average was ~7 from other jobs during capture, so treat timings as pessimistic. The local checkout path is redacted to `<repo>`. Nothing else was edited.

```text
$ kvhawk demo --no-color
# host: Intel Core i7-6820HQ (2016 laptop, 4C/8T), 62 GiB RAM, Linux, CPython 3.12, no GPU; load avg ~7 from other jobs during capture
KVHawk 60-second demo  (kvhawk 0.7.1, python 3.12.13, Tier A, CPU only)
mount a real repo once -> ask fast, repeatedly -> patch a stale fact live -> reject tampering
target: snapshot of the installed kvhawk package source (<repo>/src/kvhawk), demo.py excluded

[1] Mint: compile kvhawk/ into a verified .kvimage (one-time cold cost)
    repo   : /tmp/kvhawk_demo_src_olyl1pdc/kvhawk
    mode   : lexical (Zero-PyTorch CPU; tree-sitter AST chunks + token TLB + symbol graph)
    minted : 51 files -> 2640 AST/line blocks, 1422 symbols, 4915 graph edges
    on disk: 10.88 MiB in 10 SHA-256 pinned files (digest 7ddf11d0a811bbf7...)
    time   : 5.90 s  (cold mint -- paid once per repo state)

[2] Mount: a fresh workspace maps the image from disk (verify SHA-256, zero re-encode)
    mounted 2640 blocks (823,886 indexed tokens), verified=True, reencoded_files=0
    time   : 62.1 ms  vs mint 5.90 s  -> 95x cheaper to reuse than to rebuild

[3] Ask: 5 questions x 5 rounds against the mounted store
    Q  where is KVImageStore defined?               -> images.py:260-264 (rank 1/1)  PASS matches source
         first 13.6 ms | repeat p50 0.40 ms over 4 repeats
    Q  where is BlockJackMACGuard defined?          -> kv_block_guard.py:234-238 (rank 1/1)  PASS matches source
         first 0.68 ms | repeat p50 0.42 ms over 4 repeats
    Q  where is SymbolGraphIndex defined?           -> symbol_graph.py:535-539 (rank 1/1)  PASS matches source
         first 0.91 ms | repeat p50 0.67 ms over 4 repeats
    Q  what calls verify_image()?                   -> 6 callers: KVImageStore::import_image (images.py), OCIRegistryClient::pull_image (images.py), export_image (images.py), main (cli.py) ...  PASS every caller file really mentions it
         first 2.70 ms | repeat p50 1.17 ms over 4 repeats
    Q  "where is the layer checksum verified before a kvlayer is stacked"
         -> workspace.py:5744 load_layer
         -> kv_context_api.py:967 checkpoint_kvlayer
         -> mcp_server.py:310
         (free-text BM25-style lexical ranking; shown, not graded)
         first 5.50 ms | repeat p50 3.99 ms over 4 repeats
    => first-ask p50 2.70 ms, repeat-ask p50 0.69 ms (no re-mint; first call pays a one-time lazy symbol-graph warmup)

[4] Errata: .kvlayer renames compute_layer_digest() -> compute_kvlayer_digest() live, then rolls back
    before : find_symbol(compute_layer_digest) -> layers.py:47; 3 files mention it: layers.py, phase_contract_gate.py, workspace.py
    commit : +285 blocks, 285 stale blocks tombstoned, layer sha256 3be66d9421520c43...  in 661.2 ms
    after  : find_symbol(compute_kvlayer_digest) -> layers.py:47 [layer:errata-rename]  PASS served from the errata layer
    stale  : 0 hits still carry 'compute_layer_digest' across find_symbol + search(top-20) + graph  PASS zero stale leaks
    rollback: popped 285 blocks, restored 285 in 7.50 ms; find_symbol(compute_layer_digest) -> same block 1308, compute_kvlayer_digest -> 0 hits  PASS original answer restored

[5] Tamper: flip bytes/bits and watch the integrity checks reject them
    (a) .kvimage : flipped 1 bit at byte 1,628,331 of string_pool.bin on disk
        verify_image -> KVImage checksum mismatch on 'string_pool.bin'  (48.4 ms full re-hash)  PASS rejected
        fresh mount  -> PASS refused, nothing mounted
        byte restored -> verify OK again: True
    (b) .kvlayer : saved errata layer re-stacked verified in 284.5 ms (no re-encode, answer ok=True); then 1 byte of a stored block's text edited
        load_layer -> Layer checksum mismatch (17.3 ms)  PASS rejected, stack untouched
    (c) BlockJack: signed 2640 block-table entries (HMAC-SHA256 + KVGuard shadow) in 533.0 ms; verified lookup p50 7.41 us
        flipped bit 3 of seq_len on block 894 (the 'KVImageStore' answer) -> block_table_bitflip_or_tamper in 25.2 us  PASS rejected
        note: on CPU there is no GPU KV slab; data_ptr is a synthetic logical address. This runs the same MAC/invariant code that guards CUDA block tables, not a GPU-memory attack.

==============================================================================
 SUMMARY (Tier A, CPU, zero PyTorch)
==============================================================================
  mint (one-time)    :     5.90 s   51 files / 2640 blocks / 10.88 MiB
  remount from disk  :    62.1 ms   (95x cheaper than re-minting)
  ask, first / p50   :    2.70 ms / 0.69 ms   answers match source: True
  errata commit      :   661.2 ms   stale hits = 0, rollback ok = True (7.50 ms)
  tamper rejected    : image=True  layer=True  blockjack=True (25.2 us)
  wall clock (steps) :     8.42 s
  verdict            : ALL CHECKS PASSED

Caveat: the cold mint is a one-time cost; KVHawk is strongest on code repos (symbols, callers, errata) and still trails plain 8K RAG on multi-doc prose (LongBench-v2 Multi-Doc 46% vs 56%).
Not shown in Tier A: model-backed answers / TTFT (needs --gpu), dense ONNX retrieval (--mode hybrid_cpu, downloads a model).
total wall clock incl. imports/cleanup: 8.43 s
# exit code: 0
# shell wall clock (process start -> exit, incl. interpreter + imports): 9.45 s
```

### Tier B (3-bit, default): one live Colab L4 run, Tier B part (`demo/transcript_tier_b_3bit.txt`)

Driver: `demo/colab_tier_b_3bit.py` (with `KVH_TIERB3_ABLATIONS=hypic_w32`). Hardware: NVIDIA L4 (23,034 MiB), driver 580.82.07, torch 2.14.1+cu130, transformers 5.22.1, triton 3.8.0. The full transcript also contains the Tier A part of the same run. The L4 session (~13 min, **0.38 CU**, including 4K `W_seam=0` + CUDAGraph + Q0 eager parity gate + 4K `W_seam=32` ablation + BF16 full-prefill baseline) was stopped immediately afterwards, and `colab sessions` reported none.

```text
[6] Tier B (GPU): 3-bit pre-RoPE paged .kvimage on Gemma-4 26B-A4B vs BF16 full prefill
    plan   : 74 blocks from 12 files, ~30,313 tokens (est.), 9 answer-bearing blocks, 2 live-tail blocks
    Q0  In which file is `KVImageStore` defined? Name the file.  (truth: images.py:262)
    Q1  In which file is `BlockJackMACGuard` defined? Name the file.  (truth: kv_block_guard.py:236)
    Q2  In which file is `SymbolGraphIndex` defined? Name the file.  (truth: symbol_graph.py:537)
    Q3  Name one function in the excerpts that calls `verify_image`, and its file.  (truth: cli.py:411 main, images.py:637 export_image, images.py:728 import_image)
    $ python -m kvhawk.demo_tierb_3bit mint --plan /content/tierb3b/plan.json --out /content/tierb3b/repo.kvimage --json /content/tierb3b/mint.json --segment-tokens 4096 --left-ctx 256   (mint, fresh process)
      [tierb3] model google/gemma-4-26B-A4B-it W4A16 cfg_C_untied loaded in 160.5s | weights 13.8519 GiB | alloc 13.893 GiB
      [tierb3] K==V gate: min_layer_mean_cos=0.98264 selected_k_eq_v=True
      [tierb3] MINT 30,266 tokens / 71 blocks -> 58,716,040 B KV (1940.0 B/tok 3-bit vs 20,480 B/tok BF16 K+V) in 27.66s (model load 160.47s excluded)
      [tierb3] mint done -> /content/tierb3b/mint.json
    mint   : 30,266 tokens / 71 blocks / 12 files -> 56.00 MiB 3-bit KV on disk in 27.66 s (+ model load 160.47s, one-time)
    units  : 8 mint segments (<= 4096 tok each, left_ctx=256 tok behind <bos>; no attention across segments)
    bytes  : 1940.0 B/tok (3-bit K==V, 5 global layers) vs 20,480 B/tok BF16 K+V (10.56x smaller); K==V gate min cos 0.98264
    $ python -m kvhawk.demo_tierb_3bit serve --image /content/tierb3b/repo.kvimage --json /content/tierb3b/serve.json --hypic-seam-window 0   (cold restart + serve, fresh process)
      [tierb3] .kvimage verified: 10 files SHA-256 OK in 175.2 ms
      [tierb3] model google/gemma-4-26B-A4B-it W4A16 cfg_C_untied loaded in 157.5s | weights 13.8519 GiB | alloc 13.893 GiB
      [tierb3] CUDAGraph decode captured: mode=cuda_graph in 9179.3 ms
      [tierb3] cold boot: verify 175 ms, mount 76 ms, header sink 4888 ms, Triton warmup 14.8s, CUDAGraph 9179 ms (cuda_graph); paged 29,743 tok (8 units) + live tail 523 tok
      [tierb3] Q0 3bit: page-in 22.5 ms, TTFT 727 ms, 32.38 tok/s (CUDAGraph), peak 14.936 GiB, PASS | '`KVImageStore` is defined in the file `images.py`.'
      [tierb3] CUDAGraph parity gate (Q0): step1 argmax=True, cos=0.999982, max_diff=0.50867, multi-step=16/16 exact=True, eager=7.35 -> CUDAGraph=32.38 tok/s (4.41x) | PASS
      [tierb3] Q1 3bit: page-in 23.7 ms, TTFT 722 ms, 32.64 tok/s (CUDAGraph), peak 14.938 GiB, PASS | '`BlockJackMACGuard` is defined in the file `kv_block_guard.py`.'
      [tierb3] Q2 3bit: page-in 24.3 ms, TTFT 735 ms, 32.78 tok/s (CUDAGraph), peak 14.936 GiB, PASS | '`SymbolGraphIndex` is defined in the file `symbol_graph.py`.'
      [tierb3] Q3 3bit: page-in 25.5 ms, TTFT 753 ms, 32.93 tok/s (CUDAGraph), peak 14.939 GiB, PASS | 'The function `export_image` calls `verify_image` in the file `images.py`.'
      [tierb3] ablation hypic_w32 Q0: seam 1023 ms, TTFT 1764 ms, 32.38 tok/s, PASS | '`KVImageStore` is defined in the file `images.py`.'
      [tierb3] ablation hypic_w32 Q1: seam 998 ms, TTFT 1738 ms, 32.51 tok/s, PASS | '`BlockJackMACGuard` is defined in the file `kv_block_guard.py`.'
      [tierb3] ablation hypic_w32 Q2: seam 999 ms, TTFT 1756 ms, 32.39 tok/s, PASS | '`SymbolGraphIndex` is defined in the file `symbol_graph.py`.'
      [tierb3] ablation hypic_w32 Q3: seam 998 ms, TTFT 1740 ms, 32.55 tok/s, PASS | 'The function `export_image` calls `verify_image` in the file `images.py`.'
      [tierb3] Q0 bf16: TTFT 17498 ms, peak 16.989 GiB, PASS, parity {'first_token_match': True, 'top5_overlap': 4, 'logit_cosine': 0.99246, 'max_abs_logit_diff': 4.7863, 'kl_bf16_to_3bit': 0.01564} | '`KVImageStore` is defined in the `images.py` file.'
      [tierb3] Q1 bf16: TTFT 17235 ms, peak 16.479 GiB, PASS, parity {'first_token_match': True, 'top5_overlap': 4, 'logit_cosine': 0.96869, 'max_abs_logit_diff': 8.3887, 'kl_bf16_to_3bit': 0.03465} | '`BlockJackMACGuard` is defined in the `kv_block_guard.py` file.'
      [tierb3] Q2 bf16: TTFT 17130 ms, peak 16.48 GiB, PASS, parity {'first_token_match': True, 'top5_overlap': 4, 'logit_cosine': 0.98375, 'max_abs_logit_diff': 6.2412, 'kl_bf16_to_3bit': 0.02119} | '`SymbolGraphIndex` is defined in the `symbol_graph.py` file.'
      [tierb3] Q3 bf16: TTFT 17168 ms, peak 16.48 GiB, PASS, parity {'first_token_match': True, 'top5_overlap': 5, 'logit_cosine': 0.98197, 'max_abs_logit_diff': 5.1511, 'kl_bf16_to_3bit': 0.24011} | 'The function `export_image` in `images.py` calls `verify_image`.'
      [tierb3] serve done -> /content/tierb3b/serve.json
    => TTFT p50 730.9 ms (3-bit page-in + live tail/question prefill) vs 17.20 s (BF16 full prefill) -> 23.54x; decode p50 32.71 tok/s; peak VRAM 14.939 vs 16.989 GiB
       CUDAGraph parity (Q0): step1 argmax=True, cos=0.999982, multi-step=16/16 (exact=True), eager 7.35 -> CUDAGraph 32.38 tok/s (4.41x) | PASS
       graded vs source: 3-bit 4/4, BF16 4/4; first-token agreement 4/4
       Honest scope: K==V single-buffer is Gemma-4-specific (global layers); <= 4096-tok segments minted with left_ctx=256 tok (0% seam recompute); sliding layers only see the live tail.
```

### Tier B (`--backend hf`, legacy): one live Colab L4 run (`demo/transcript_tier_b.txt`, JSON in `demo/tier_b_colab_l4.json`)

Driver: `demo/colab_tier_b.py` (uploads a source tarball, `pip install`s it plus `transformers>=5.19`, runs `kvhawk demo --gpu`). Hardware: NVIDIA L4 (23 GiB), driver 580.82.07, torch 2.14.1+cu130, transformers 5.22.1, CPython 3.13. The session lasted about 4.5 minutes and was stopped right after; `colab sessions` then reported none. The only cleanup was collapsing the `Loading weights` progress-bar redraws into their final line.

```text
KVHawk 60-second demo  (kvhawk 0.7.1, python 3.13.16, Tier A + Tier B)
mount a real repo once -> ask fast, repeatedly -> patch a stale fact live -> reject tampering
target: snapshot of the installed kvhawk package source (/usr/local/lib/python3.13/dist-packages/kvhawk), demo.py excluded

[1] Mint: compile kvhawk/ into a verified .kvimage (one-time cold cost)
    repo   : /tmp/kvhawk_demo_src_j4o_ex5u/kvhawk
    mode   : lexical (Zero-PyTorch CPU; tree-sitter AST chunks + token TLB + symbol graph)
    minted : 51 files -> 2683 AST/line blocks, 1422 symbols, 4924 graph edges
    on disk: 10.90 MiB in 10 SHA-256 pinned files (digest 3e3fcb9ca2caf49c...)
    time   : 9.16 s  (cold mint -- paid once per repo state)

[2] Mount: a fresh workspace maps the image from disk (verify SHA-256, zero re-encode)
    mounted 2683 blocks (824,916 indexed tokens), verified=True, reencoded_files=0
    time   : 36.6 ms  vs mint 9.16 s  -> 250x cheaper to reuse than to rebuild

[3] Ask: 5 questions x 5 rounds against the mounted store
    Q  where is KVImageStore defined?               -> images.py:260-262 (rank 1/1)  PASS matches source
         first 5.41 ms | repeat p50 0.27 ms over 4 repeats
    Q  where is BlockJackMACGuard defined?          -> kv_block_guard.py:234-236 (rank 1/1)  PASS matches source
         first 0.50 ms | repeat p50 0.25 ms over 4 repeats
    Q  where is SymbolGraphIndex defined?           -> symbol_graph.py:535-537 (rank 1/1)  PASS matches source
         first 0.51 ms | repeat p50 0.25 ms over 4 repeats
    Q  what calls verify_image()?                   -> 6 callers: KVImageStore::import_image (images.py), OCIRegistryClient::pull_image (images.py), export_image (images.py), main (cli.py) ...  PASS every caller file really mentions it
         first 2.33 ms | repeat p50 0.79 ms over 4 repeats
    Q  "where is the layer checksum verified before a kvlayer is stacked"
         -> workspace.py:5744 load_layer
         -> kv_context_api.py:967 checkpoint_kvlayer
         -> mcp_server.py:310
         (free-text BM25-style lexical ranking; shown, not graded)
         first 3.50 ms | repeat p50 2.60 ms over 4 repeats
    => first-ask p50 2.33 ms, repeat-ask p50 0.30 ms (no re-mint; first call pays a one-time lazy symbol-graph warmup)

[4] Errata: .kvlayer renames compute_layer_digest() -> compute_kvlayer_digest() live, then rolls back
    before : find_symbol(compute_layer_digest) -> layers.py:47; 3 files mention it: layers.py, phase_contract_gate.py, workspace.py
    commit : +288 blocks, 288 stale blocks tombstoned, layer sha256 1649c0e0ca6302aa...  in 504.5 ms
    after  : find_symbol(compute_kvlayer_digest) -> layers.py:47 [layer:errata-rename]  PASS served from the errata layer
    stale  : 0 hits still carry 'compute_layer_digest' across find_symbol + search(top-20) + graph  PASS zero stale leaks
    rollback: popped 288 blocks, restored 288 in 5.52 ms; find_symbol(compute_layer_digest) -> same block 1334, compute_kvlayer_digest -> 0 hits  PASS original answer restored

[5] Tamper: flip bytes/bits and watch the integrity checks reject them
    (a) .kvimage : flipped 1 bit at byte 1,632,349 of string_pool.bin on disk
        verify_image -> KVImage checksum mismatch on 'string_pool.bin'  (33.6 ms full re-hash)  PASS rejected
        fresh mount  -> PASS refused, nothing mounted
        byte restored -> verify OK again: True
    (b) .kvlayer : saved errata layer re-stacked verified in 242.8 ms (no re-encode, answer ok=True); then 1 byte of a stored block's text edited
        load_layer -> Layer checksum mismatch (12.0 ms)  PASS rejected, stack untouched
    (c) BlockJack: signed 2683 block-table entries (HMAC-SHA256 + KVGuard shadow) in 434.2 ms; verified lookup p50 5.53 us
        flipped bit 3 of seq_len on block 912 (the 'KVImageStore' answer) -> block_table_bitflip_or_tamper in 23.6 us  PASS rejected
        note: on CPU there is no GPU KV slab; data_ptr is a synthetic logical address. This runs the same MAC/invariant code that guards CUDA block tables, not a GPU-memory attack.

[6] Tier B (GPU): model-backed answers over the mounted store, cold vs warm TTFT

Loading weights: 100%|██████████| 1951/1951 [00:02<00:00, 690.95it/s]
    model  : google/gemma-4-E2B-it on NVIDIA L4 (bf16), load 51.36 s
    context: 11 retrieved blocks from 8 files, 3074 shared prefix tokens
    Q  Where is KVImageStore defined and what does it do?
       TTFT warm 82.9 ms | A: The `KVImageStore` class is defined in `images.py:260-262`. It is a class definition, but its specific functionality is not detailed in the provided excerpts.
    Q  Where is BlockJackMACGuard defined and what does it do?
       TTFT warm 80.6 ms | A: BlockJackMACGuard is defined in `kv_block_guard.py:234-236`. It is a class definition for a block guard mechanism.
    Q  Where is SymbolGraphIndex defined and what does it do?
       TTFT warm 78.7 ms | A: `SymbolGraphIndex` is defined in `symbol_graph.py:535-537`. It is a class definition for `SymbolGraphIndex`.
    Q  What does compute_layer_digest compute?
       TTFT warm 80.3 ms | A: `compute_layer_digest` computes a deterministic SHA-256 digest over the canonical manifest metadata and any bundle files within a specified layer directory. This digest is used to set the `content_sha256` in the layer manifest file (layers.py:47-84).
    => cold TTFT p50 557.5 ms (full prefill) vs warm TTFT p50 80.4 ms (reused 3074-token prefix KV, minted once in 552.7 ms)
       warm-vs-cold greedy first token identical on 4/4 questions (prefix reuse reproduces the full prefill)
       Honest scope: plain HF bf16 DynamicCache prefix reuse over KVHawk-retrieved blocks -- NOT the 3-bit pre-RoPE paged .kvrepo path.

==============================================================================
 SUMMARY (Tier A, CPU, zero PyTorch)
==============================================================================
  mint (one-time)    :     9.16 s   51 files / 2683 blocks / 10.90 MiB
  remount from disk  :    36.6 ms   (250x cheaper than re-minting)
  ask, first / p50   :    2.33 ms / 0.30 ms   answers match source: True
  errata commit      :   504.5 ms   stale hits = 0, rollback ok = True (5.52 ms)
  tamper rejected    : image=True  layer=True  blockjack=True (23.6 us)
  wall clock (steps) :    11.04 s
  verdict            : ALL CHECKS PASSED

Caveat: the cold mint is a one-time cost; KVHawk is strongest on code repos (symbols, callers, errata) and still trails plain 8K RAG on multi-doc prose (LongBench-v2 Multi-Doc 46% vs 56%).
Not shown in Tier A: model-backed answers / TTFT (needs --gpu), dense ONNX retrieval (--mode hybrid_cpu, downloads a model).
  Tier B: google/gemma-4-E2B-it on NVIDIA L4: cold TTFT p50 557.5 ms -> warm 80.4 ms
total wall clock incl. imports/cleanup: 89.62 s
```

## What Tier A vs Tier B prove

| | Tier A (CPU) | Tier B (GPU) |
| :--- | :--- | :--- |
| Mount once, reuse many times | ✅ mint ~6–9 s, remount 37–62 ms, repeat-ask p50 < 1 ms | ✅ 3-bit `.kvimage` minted once (27.7 s for 8 × 4K segments), cold-restart page-in 24.0 ms, TTFT 730.9 ms vs 17.20 s BF16 (**23.54×**), CUDAGraph decode **32.71 tok/s** (**4.41×** vs eager Triton, 0-drift) |
| Correct answers | ✅ graded against source on disk | ✅ graded against source (4K segments, `left_ctx=256`): **4/4** (`W_seam=0` & `W_seam=32`), matching BF16 **4/4**; first-token match **4/4** (independent 511-tok blocks remain 2/4 with `W_seam=32`) |
| Live errata, 0 stale | ✅ measured across 3 read paths | ❌ not shown on GPU (the errata step runs in the Tier A part of the same run) |
| Tamper rejection | ✅ SHA-256 (image, layer) + BlockJack MAC (metadata, synthetic pointer) | ❌ no GPU-memory fault injection here (see `results/V071_RIDGE_FCD_SECURITY_REPORT.md` for the live CUDA runs) |
| KVHawk 3-bit pre-RoPE paging / compression | ❌ | ✅ 1,940 B/tok vs 20,480 B/tok BF16 K+V (10.56×), real `.kvimage` on disk, SHA-256 verified at cold boot |

## Reproducing the tests

```bash
PYTHONPATH=src TRITON_INTERPRET=1 pytest -q tests/test_demo_cpu.py   # 7 tests, ~13 s, torch/triton/transformers blocked
```
