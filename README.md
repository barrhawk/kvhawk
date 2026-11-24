# KVHawk

**OS Virtual Memory for LLMs: `1M` Active Dense 3-Bit Triton Attention + `596M`-Token Mutable Pre-RoPE KV Swap (`.kvrepo`) in `9.6 GiB` VRAM**

> **What this is (and isn't):** KVHawk is **not** a 600M-token single-pass dense attention transformer. It is an OS-style two-tier virtual-memory engine over a frozen open-weights base model (`google/gemma-4-e2b-it-qat-q4_0-unquantized`): an **active dense 3-bit Triton working set** up to `1,048,576` tokens (`10.80 GB` peak VRAM, `26.47×` kernel speedup over unfused PyTorch TurboQuant) backed by a **mutable, zero-re-prefill Pre-RoPE 3-bit KV swap store** (`.kvrepo` LSM-tree overlay + lock-free `os.pread` flat binary shards) scaled across the **entire Linux `v6.12` kernel (`596,047,056` unique tokens across `86,497` files / `1,166,433` blocks / `646.15 GiB` raw KV)**. Zero external embedding models.

---

## Live Git-Patch Tombstone Proofs

### 1. Warmed Full-511-Token In-Place Capture (`41.06 ms` Commit, Local NVMe A100-40GB, Router v4)

Captured against `24,033` strictly unseen Linux `v6.12` blocks (`11.89M` tokens across `mm/kernel/security/crypto/block/lib/fs/net`) after warming the Triton decode shape and dropping OS page cache via `POSIX_FADV_DONTNEED` (`results/v02/linux_v02_full511_live_git_patch_demo.txt`):

```text
==========================================================================
WARMED FULL-BLOCK IN-PLACE GIT-PATCH DEMO (24,033 unseen Linux blks, Router v4, local NVMe)
==========================================================================
File       : security/integrity/ima/ima.h
Symbol     : IMA_VERITY_REQUIRED
Sentinel   : HAWK_UNMEMORIZABLE_SENTINEL_K9X4M2
Block Len  : base=511 tok -> patched=511 tok (in-place edit)
--- a/security/integrity/ima/ima.h
+++ b/security/integrity/ima/ima.h
-#define IMA_VERITY_REQUIRED 0x80000000   [base_blk=8107]
+#define IMA_VERITY_REQUIRED 0x9f4a7c21d83b   [patch_blk=24033]

[1] PRE-PATCH QUERY  | search=4.25ms | top4=[8107, 7678, 8411, 17733] | cold_disk=0.76ms page_in=13.29ms gen=1027.53ms
    -> pred='0x80000000' (expected='0x80000000' | em=True sub=True)
[2] GIT-PATCH COMMIT | tombstone_ms=0.0032 | l0_l14_encode_ms=30.63 | append_ms=10.336 | cold_pread_ms=0.129 | total_patch_commit_ms=41.06
[3] POST-PATCH QUERY | search=4.435ms | top4=[24033, 6773, 7678, 8046] | ASSERT tombstoned_old_bid_absent_from_top4=PASS (8107 not in [24033, 6773, 7678, 8046]) | patch_blk_hit=True
    -> cold_pread_ms=0.129 (594804B delta) | full_top4_cold_disk=0.68ms page_in=12.93ms gen=1431.86ms
    -> pred='0x9f4a7c21d83b' (expected='0x9f4a7c21d83b' | em=True sub=True stale_v1_leak=False)
==========================================================================
```

- **Total live patch commit:** **`41.06 ms`** (`0.0032 ms` O(1) tombstone + `30.63 ms` Gemma `L0..L14` encode + `10.336 ms` LSM append) on a full `511`-token in-place replacement block.
- **Cold physical NVMe read:** `0.129 ms` for the `594,804 B` patched KV delta (`0.68 ms` full top-4 cold NVMe read + `12.93 ms` virtual RoPE page-in), `stale_v1_leak=False`, exact `0x9f4a7c21d83b`.

### 2. Full `596M`-Token Hot Archive Capture (`61.94 ms` Commit, A10G)

Captured live against all `59` hot Linux `v6.12` shards (`1,166,433` blocks / `596,047,056` tokens) on a `22.1 GiB` NVIDIA A10G (`results/stage25/linux_6_12_live_git_patch_demo.txt`):

```text
==========================================================================
LIVE 1-BLOCK GIT-PATCH TOMBSTONE DEMO (1,166,433 blks / 596,047,056 tok HOT)
==========================================================================
File       : drivers/net/ethernet/broadcom/tg3.h
Symbol     : GRCMBOX_INTERRUPT_1
Sentinel   : HAWK_UNMEMORIZABLE_SENTINEL_K9X4M2
--- a/drivers/net/ethernet/broadcom/tg3.h
+++ b/drivers/net/ethernet/broadcom/tg3.h
-#define GRCMBOX_INTERRUPT_1 0x00005808   [base_blk=709202]
+#define GRCMBOX_INTERRUPT_1 0x9f4a7c21d83b   [patch_blk=1166433]

[1] PRE-PATCH QUERY  | search=16.908ms | top4=[709202, 121370, 620259, 130152] | disk=4.32ms page_in=15.5ms gen=1140.52ms
    -> pred='0x00005808' (expected='0x00005808' | em=True sub=True)
[2] GIT-PATCH COMMIT | tombstone_ms=0.002 | l0_l14_encode_ms=48.8 | append_ms=13.033 | pread_ms=0.141 | total_patch_commit_ms=61.94
[3] POST-PATCH QUERY | search=16.201ms | top4=[1166433, 121370, 620259, 130152] | ASSERT tombstoned_old_bid_absent_from_top4=PASS (709202 not in [1166433, 121370, 620259, 130152]) | patch_blk_hit=True
    -> pread_ms=0.141 (124548B delta) | full_top4_disk=3.94ms page_in=13.7ms gen=13982.4ms
    -> pred='0x9f4a7c21d83b' (expected='0x9f4a7c21d83b' | em=True sub=True stale_v1_leak=False)
==========================================================================
```

*Footnote on `gen=13982.4ms`: In that 596M-token capture, the post-patch block was a `107`-token synthetic stub (`124,548 B`) replacing a `511`-token base block, which altered the active `K_len` shape and triggered a cold Triton JIT autotune recompile (also seen on `needle_obsidian`'s first token in Stage 1). Warming the shape + keeping the patched block at full `511` tokens (v0.2 capture above) removes that JIT spike (`gen=1431.86ms`).*

---

## Architecture

```text
                        Query Tokens / Prompt
                                  │
        ┌─────────────────────────┴──────────────────────────┐
        ▼                                                    ▼
[ L2 Routing & LSM Overlay ]                       [ L1 Active VRAM ]
  ├─ TwoLevelIVFRouterIndex (GPU 1-bit)              ├─ PreallocTurboQuantKVCache
  │    76.64 MiB VRAM @ 596M Linux tokens            │    3-bit Pre-RoPE K/V (`1,175.8 MiB` @ 1M tok)
  │    127.66 MiB VRAM @ 1B virtual tokens (2.43 ms) ├─ Contiguous Virtual RoPE re-rotation
  ├─ Host INT8 Exact MaxSim Rerank (578.45 MiB)      │    (75% NoPE dims untouched in Gemma-4 global)
  ├─ NativeGemmaTokenTLB (228.77 MiB, 262K vocab)    └─ Fused Triton Split-K Decode & Tiled Prefill
  │    Symmetric matchable top-4 IDF RRF gate             Up to 1,048,576 dense active tokens (`10.80 GB`)
  └─ DynamicKVRepoOverlay (LSM-tree + `.kvrepo`)
       O(1) tombstones + O(delta) append + 1.06 ms mount/unmount
                                  │
                                  │ Top-K physical block IDs (~2K–64K paged tokens)
                                  ▼
                 [ L3 NVMe / Shard Store (`os.pread`) ]
                   FlatNVMeKVShardStore (`1,164 B/tok`)
                   Linux v6.12: 350 shard files, 646.15 GiB raw 3-bit KV
                   Zero pickle, lock-free pread -> `0.43–0.45 ms` local NVMe (@ 2K tok)
```

Why Gemma-4-E2B's layer layout fits cleanly:
- **KV sharing below/above `kv_split=15` (`L0..L14`):** All unique global KV tensors come strictly from layers `L4, L9, L14` (`D=512`, `75%` NoPE / `384` dims `inv_freq == 0`, `25%` RoPE), which `L19, L24, L29, L34` share.
- **Pre-RoPE archiving:** Archiving **pre-RoPE** 3-bit keys eliminates chunk-reorder invalidation — retrieved blocks (`511` tokens max) concatenate in arbitrary order and re-rotate to contiguous virtual positions at page-in time, with upper layers (`L15..L34`) attending directly over the fused 3-bit KV cache.
- **Adapter modularity:** Frozen `.kvrepo` shards store `L0..L14` global KV independently of the `0.793 MiB` router checkpoint (`stage2_v3_router_e2b.pt` for prose/science, `stage2_v4_code_router_e2b.pt` for C/systems code) and upper-layer (`L15..L34`) LoRA adapters.

---

## Verified Benchmarks

Every metric below is backed by immutable JSON/JSONL/txt artifacts under [`results/`](results/) and verified by `sha256sum -c results/SHA256SUMS.txt` and `sha256sum -c results/SHA256SUMS_v02.txt`.

### 1. Local NVMe TTFT Crossover (`2K → 64K` Tokens vs. Native HF BF16 SDPA, A100-SXM4-40GB)

Artifact: `results/v02/v02_code_router_and_nvme_crossover_results.json` (`n=5` timed trials per point after warmup; `os.posix_fadvise(POSIX_FADV_DONTNEED)` before cold reads; native baseline runs single-shot `logits_to_keep=1` with zero wasted prompt logits).

| Paged Blocks | Prompt Tokens | Cold NVMe `pread` | KVHawk Cold TTFT | KVHawk Warm TTFT | Native HF BF16 SDPA TTFT | Speedup (Cold / Warm) | Peak VRAM (KVHawk vs. Native) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4` | `2,070` | `0.78 ms` | `116.23 ms` | `111.68 ms` | `103.73 ms` | `0.89× / 0.93×` | `8.77 vs. 9.00 GiB` |
| `16` | `8,217` | `2.88 ms` | `141.37 ms` | `125.84 ms` | `599.31 ms` | **`4.24× / 4.76×`** | `8.96 vs. 9.90 GiB` |
| `32` | `15,563` | `5.51 ms` | `174.02 ms` | `150.21 ms` | `1,710.03 ms` | **`9.83× / 11.38×`** | `9.20 vs. 11.12 GiB` |
| `64` | `31,432` | `11.91 ms` | `252.95 ms` | `193.08 ms` | `7,961.89 ms` | **`31.48× / 41.24×`** | `9.72 vs. 15.85 GiB` |
| `128` | `63,905` | `21.66 ms` | **`423.79 ms`** | **`305.69 ms`** | `39,340.71 ms` | **`92.83× / 128.69×`** | **`10.70 vs. 32.33 GiB`** |

*Note: At `2K` tokens on a fast A100, prefilling raw text is already ~104 ms so KV paging breaks even (`0.89×`). Once active working sets reach `8K–64K` tokens, eliminating `O(T²)` lower/upper prefill gives **`4.24× → 92.83×`** cold local-NVMe TTFT speedup (`128.69×` warm) and **`3.02×`** lower peak VRAM at `64K` (`10.70` vs `32.33 GiB`). Baseline uses HuggingFace Transformers default PyTorch SDPA single-shot (`logits_to_keep=1`); custom FlashAttention-2 sliding-window kernels reduce the baseline's quadratic constant, whereas KVHawk performs zero context prefill FLOPs.*

---

### 2. Code-Contrastive Router v4 (`v3` vs. `v4` on Strictly Disjoint Linux `v6.12` Subsystems)

Artifact: `results/v02/v02_code_router_and_nvme_crossover_results.json`, traces `results/v02/stage25_v4_unseen_linux_qa_traces.jsonl`, checkpoint `checkpoints/stage2_v4_code_router_e2b.pt` (`824,321` params, `0.793 MiB` INT8, drop-in with frozen `stage25_flat_nvme_kv.py`).

- **Zero-leakage subsystem split (asserted in prep & CPU tests):**
  - **Train ONLY:** `{"drivers", "arch", "sound"}` (`80,047` blocks, Kernel-Doc + `#define` macro + C block-comment/struct intent with `in-file sibling 511-tok hard negatives` + `MoCo FIFO queue Q=1024` + `STE 1-bit loss` + diverse prose replay, `600` steps).
  - **Eval ONLY:** `{"mm", "kernel", "security", "crypto", "block", "lib", "fs", "net"}` (`24,033` blocks, `11,891,203` unique tokens, `12.89 GiB` raw 3-bit KV on local NVMe, `60,297 tok/s` ingest, zero file-path or symbol overlap).

| Unseen Linux Suite (`24,033` blocks) | `v3` Dense INT8 R@16 | **`v4` Dense INT8 R@16** (R@4) | Native BM25 TLB R@16 (R@4 / R@1) | `v3` Hybrid RRF R@16 | **`v4` Hybrid RRF R@16** (R@4 / R@1) |
|---|---:|---:|---:|---:|---:|
| **Unseen-KDoc-50** *(0-ID overlap)* | `0.0%` | **`66.0%`** `(46.0%)` | `82.0%` `(76.0% / 40.0%)` | `82.0%` | **`94.0%`** `(78.0% / 62.0%)` |
| **Unseen-Macro-50** | `2.0%` | **`38.0%`** `(4.0%)` | `92.0%` `(74.0% / 44.0%)` | `86.0%` | **`94.0%`** `(84.0% / 64.0%)` |
| **Unseen-Blind-30** *(seed `20261201`)* | `3.33%` | **`26.67%`** `(13.33%)` | `96.67%` `(73.33% / 53.33%)` | `86.67%` | **`96.67%`** `(90.0% / 43.33%)` |

*On unseen zero-overlap Kernel-Docs, code-contrastive training takes dense INT8 recall from **`0.0% → 66.0%`**, pushing Hybrid RRF ahead of pure BM25 on all three unseen suites (`+12 pts` R@16 & `+22 pts` R@1 on KDoc-50; `+10 pts` R@4 & `+20 pts` R@1 on Macro-50; `+16.7 pts` R@4 on Blind-30).*

- **Live Local NVMe 3-Bit KV Page-In QA (`Router v4`, `0` truncation, `0.71–0.74 ms` cold NVMe read on A100-40GB):**
  - **Unseen-Blind-30:** Closed-Book `0.0%` → Live KV **`66.7% EM`** (`907.2 ms`) vs. Raw-Text Oracle `90.0% EM` (`1,004.1 ms`; on `n=27` top-4 hits: `74.1%` vs `100.0%`).
  - **Unseen-Macro-20:** Closed-Book `0.0%` → Live KV **`75.0% EM`** (`542.3 ms`, `1.70×` faster) vs. Oracle `80.0% EM` (`924.1 ms`; on `n=16` hits: `93.8%` vs `100.0%`).
  - **Unseen-KDoc-20:** Closed-Book `0.0%` → Live KV **`40.0% EM`** (`660.9 ms`, `1.62×` faster) vs. Oracle `45.0% EM` (`1,069.5 ms`; on `n=10` hits: `80.0%` vs `90.0%`).

#### Honest `0.793 MiB` Adapter Capacity Tradeoff (Prose Non-Regression A/B)

| Disjoint Prose Suite | Native BM25 R@16 | **`v3` (`stage2_v3_router_e2b.pt`)** | **`v4` (`stage2_v4_code_router_e2b.pt`)** |
|---|---:|---:|---:|
| **NQ-10K (`1,000` q) RRF R@16** | `45.6%` | **`81.2%`** (`76.1%` INT8) | `66.6%` (`53.7%` INT8) |
| **0-KW Paraphrase-40 INT8 R@16** | `0.0%` | **`92.5%`** (`90.0%` RRF) | `65.0%` (`65.0%` RRF) |
| **SciFact OOD (`300` q) RRF R@16** | `71.67%` | **`75.0%`** (`54.0%` INT8) | `67.33%` (`30.67%` INT8) |

Specialization at `824K` parameters (`0.793 MiB` INT8) trades ~15–27 pts of pure-prose zero-keyword recall for `+66 pts` on zero-overlap C Kernel-Docs. Because a router weighs `<1 MiB`, KVHawk treats routers as **per-cartridge domain adapters** paired with each `.kvrepo` vault (`v3` for prose/science, `v4` for C/systems code).

---

### 3. Stage 1 — Active Dense 3-Bit Triton Attention (`4K` → `1M` Tokens, A10/A10G)

Artifact: `results/stage1/master_triton_tq_stage1_modal.json`

| Sequence Length | Single-Needle (4 depths) | Multi-Needle (all 4) | 4-Hop RULER | KV Cache Size | Peak VRAM | Decode Speedup vs. Unfused PyTorch TurboQuant |
|---:|---:|---:|---:|---:|---:|---:|
| `131,072` (`128K`) | `4/4 (100%)` | `4/4 PASS` | `0/1` | `152.07 MiB` | `9.80 GB` | `11.08×` (`2.98 vs. 32.96 ms`) |
| `262,144` (`256K`) | `3/4 (75%)` | `4/4 PASS` | `0/1` | `298.32 MiB` | `9.94 GB` | `15.60×` (`4.11 vs. 64.12 ms`) |
| `524,288` (`512K`) | `4/4 (100%)` | `4/4 PASS` | **PASS (`152459`)** | `590.82 MiB` | `10.23 GB` | `21.63×` (`5.82 vs. 125.97 ms`) |
| `1,048,576` (`1M`) | **`4/4 (100%)`** | **`4/4 PASS`** | `0/1` | **`1,175.82 MiB`** | **`10.80 GB`** | **`26.47×` (`9.45 vs. 250.07 ms`)** |

- **CUDA Parity vs. FP32 Reference (`C=1` decode):** `cos = 0.9999831` at `4K`, `cos = 0.9999799` at `32K`.
- **End-to-End `1M` Decode Throughput:** `7.34 tok/s` across all 35 layers on a single `24 GB` A10G.

---

### 4. Stage 2 / 2.5 — Prose Scaling (`10K` → `200M` Real Unique Tokens + `1B` IVF)

Artifacts: `stage2_v3_results.json`, `stage25_10m_nvme_v2_results.json`, `stage25_100m_nvme_results.json`, `stage25_200m_nvme_results.json`.

- **Strictly Disjoint `10K` Suite (original Router v3 eval):**
  - **NQ-10K (`1,000` queries):** Hybrid RRF **`81.7%` R@16** (`46.2%` R@1) vs. Native BM25 `45.6%` (`23.2%` R@1).
  - **Strict `0`-Keyword Paraphrase (`40` pairs, `0` lexical overlap asserted):** Router INT8 / Cascade **`90.0%` R@16** (`75.0%` R@1) vs. BM25 **`0.0%`**.
  - **SciFact OOD (`5,183` docs, `300` claims):** Hybrid RRF **`75.33%` R@16** vs. BM25 `71.67%`.
- **Multi-Hundred-Million-Token Flat NVMe Scaling (`1,164 B/tok`, `3`-bit Pre-RoPE K + `3`-bit V):**

| Corpus Scale | Blocks | Storage | IVF VRAM | SQuAD Top-4 Recall | 0-KW Para R@16 (BM25=0%) | NVMe KV QA EM / Sub | Oracle Re-Prefill EM / Sub |
|---|---:|---:|---:|---:|---:|---:|---:|
| `9.97M` (`v2`) | `19,570` | `10.81 GiB` | `1.19 MiB` | `85.0%` | `85.0%` (INT8/Cascade) | `32.5% / 62.5%` (`0.43 ms` disk) | `22.5% / 67.5%` |
| `100.12M` | `196,000` | `108.54 GiB` | `12.96 MiB` | `82.5%` | `65.0%` (Cascade) | `32.5% / 55.0%` | `22.5% / 70.0%` |
| `200.28M` | `392,000` | `217.12 GiB` | `25.92 MiB` | `77.5%` | `57.5%` (Cascade/INT8) | `27.5% / 60.0%` | `27.5% / 70.0%` |
| **`1B` Synthetic IVF** | `1,953,125` | *(index bench)* | **`127.66 MiB`** | — | — | Search: **`2.427 ms` med / `2.718 ms` p95** | — |

---

### 5. Full Linux `v6.12` Kernel Archive (`596,047,056` Unique Tokens, Router v3 Baseline + Suite D)

Artifacts: `storage_and_hw_telemetry.json`, `stage25_linux_kernel_nvme_results.json`, `stage25_linux_qa_traces.jsonl`, `stage25_linux_blind30_results.json`, `stage25_linux_blind30_traces.jsonl`.

- **Corpus & Telemetry:** Linux `v6.12` commit `adc218676eef25575469234709c2d87185ca223a`, **`86,497`** files (`1.3717 GiB` raw text) → **`596,047,056` Gemma-4 tokens** across **`1,166,433` blocks** in `59` shards (`40,514.3 s` cumulative L4/A10G ingest).
- **Exact Storage Footprint:** `697,214,765,773 B` (`649.33 GiB` total) = **`646.15 GiB`** raw 3-bit KV (`1,164 B/tok`, `350` files) + `0.91 GiB` L14 router arrays (`76.64 MiB` GPU IVF VRAM + `578.45 MiB` host INT8 + `228.77 MiB` host token TLB) + `2.27 GiB` metadata/staging.
- **Peak Allocated VRAM (solo A10G `22.058 GiB` eval):** **`9,785.82 MiB` (`9.5565 GiB`)**.

| Suite (`1,166,433` hot blocks, `Router v3`) | Prose Dense (`v3_int8_exact`) R@16 | Native BM25 TLB R@16 (R@4) | Frozen Hybrid RRF R@16 (R@4) | Closed-Book EM | Live 3-Bit NVMe KV EM | Raw-Text Oracle EM | On Retrieved Top-4 (`n`): NVMe vs. Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Suite A: Macro-20** | `0.0%` *(OOD)* | `70.0% (60.0%)` | `65.0% (40.0%)` | — | — | — | — |
| **Suite B: KDoc-20** *(0 id overlap)* | `0.0%` *(OOD)* | `50.0% (30.0%)` | `45.0% (25.0%)` | — | — | — | — |
| **Suite C: Eval-40 QA** | — | — | `32.5%` top-4 | `2.5%` | **`22.5%`** *(9× CB)* | `27.5%` | `n=13`: `69.2% vs. 84.6%` |
| **Blind-30 Holdout** *(seed `20261130`, untouched C hex)* | `0.0%` *(OOD)* | **`93.33% (70.0%)`** | `76.67% (56.67%)` | **`0.0%`** | **`53.3% (16/30)`** | `56.7% (17/30)` | **`n=17`: `88.2% (15/17)` vs. `94.1% (16/17)`** |

*(Note how v0.2 Router v4 closed that `0.0%` prose-v3 OOD failure above to `66.0%` dense INT8 / `94.0%` hybrid RRF on `Unseen-KDoc-50`.)*

#### Suite D — Live `DynamicKVRepoOverlay` on the `596M`-Token Archive

- **D1 (`10` unseen Linux v6.13 appends):** `35.97 ms` encode + `11.831 ms` LSM commit → `0.0% → 80.0%` top-4 recall (`10.0%` EM due to E2B prefix confusion across twin synthetic structs in the same top-4 window).
- **D2 (`10` tombstones + git patches):** `0.0026 ms` tombstone + `11.949 ms` commit → **`0.0%` stale block retrieval, `0.0%` stale v1 leakage, `100.0%` patched top-4 recall, `90.0%` EM**.
- **D3 (`.kvrepo` cartridge mount / unmount):** `1.057 ms` mount → **`90.0%` top-4 recall (`30%` EM)**; `98.197 ms` unmount → **`0.0%`**.
- **D4 (`30` untouched base queries):** **`0.0` pts recall delta** (`16.7% → 16.7%`, `56.7%` exact top-4 list match).

---

### 6. Zero-Truncation SQuAD-1K Oracle-EM Audit (`N=40`)

Artifacts: `stage25_squad_oracle_em_summary.json`, `stage25_squad_oracle_em_traces.jsonl`.

- **Truncation check:** **`n_items_with_truncation = 0`** (`max_oracle_full_context_tokens = 1,199 <= 2,560`, median `695`).
- **Frozen Hybrid RRF Top-4 Recall:** `87.5%` | **Closed-Book:** `5.0% EM / 7.5% Sub / 8.5% F1`.
- **Live 3-Bit NVMe KV (`os.pread = 0.45 ms` on local SSD):** **`37.5% EM / 65.0% Sub / 57.0% F1`** (`818.1 ms` median total).
- **Raw-Text Re-Prefill Oracle:** **`22.5% EM / 75.0% Sub / 53.4% F1`** (`1,431.9 ms` median total — **`1.75×` slower**).
- **Why KV EM beat Oracle EM (`n_nvme_em_only = 7` vs. `n_oracle_em_only = 1`):** All 8 `em_diff_cases` confirm **no truncation bug and no superiority claim** — on `6/7` KV-only EM wins (`qi=1, 3, 9, 17, 25, 35`), the Oracle emitted the exact right answer (`oracle_sub=True`) inside a verbose sentence wrapper (e.g., `"68,511 (43.3%)"` vs. KV's `"68,511"`), plus `1` outright KV win (`qi=16`) and `1` outright Oracle win (`qi=30`).

---

## Where It Breaks (Unfiltered Engineering Boundaries)

1. **`0.793 MiB` router capacity tradeoff:** A single `824K`-param INT8 router can excel at prose (`v3`: `81.2%` NQ-10K, `92.5%` 0-KW Para) **or** raw C code (`v4`: `66.0%` dense / `94.0%` hybrid RRF on `Unseen-KDoc-50`), but specializing on Linux drops prose recall ~15–27 pts. Per-cartridge router swap solves this cleanly at `<1 MiB` RAM cost.
2. **Paged-KV vs. raw-text Oracle accuracy gap:** On `Unseen-Blind-30` retrieved hits (`n=27`), 3-bit Pre-RoPE KV page-in gets **`74.1% EM`** vs **`100.0%`** raw-text Oracle (`93.8%` vs `100.0%` on `Unseen-Macro-20`), primarily from empty lower-layer sliding-window state across block stitches and 3-bit RoPE key quantization noise. Fixable via upper-layer (`L15..L34`) paged-KV LoRA training without changing shard format.
3. **`top_rare_per_block = 256` boilerplate hubness crash:** Keeping `64` lowest-DF tokens per block gives high BM25 recall; raising that to `256` fills postings with common boilerplate (`static`, `struct`, `return`), collapsing `native_bm25` `70.0% → 5.0%` on Macro-20 (`results/..._TOP256.json`).
4. **`~470×` disk expansion & base-checkpoint lock-in:** `1.37 GiB` source Linux C expands to `646.15 GiB` of raw 3-bit KV (`1,164 B/tok`), and built `.kvrepo` shards bind strictly to `google/gemma-4-e2b-it-qat-q4_0-unquantized` (though upper-layer `L15..L34` LoRAs and routers swap freely). Networked cloud storage reads (`~313–619 ms`) also negate small-window speedups compared to local NVMe (`0.43–0.78 ms`).
5. **Fixed `511`-token chunk boundary & `4-hop RULER` ceiling:** Lower layers (`L0..L14`) pre-encode blocks independently (tearing multi-block structs/functions), `4-hop RULER` passed on only `1/4` tested lengths (`524K`), and base E2B still struggles to disambiguate twin-prefix identifiers (`D1` `10%` EM).

---

## Stacked Neural Memory Layers (`.kvlayer`)

Stack Docker/OverlayFS-style neural memory deltas directly over a frozen base archive (e.g., `linux-6.12` base → `omarchy.kvlayer` → `osprey-local.kvlayer`) with zero re-encoding:

- **Collision-Free Addressing & Whiteouts:** Each named layer reserves a deterministic non-colliding block-ID range (`layer_base_bid`), automatically tombstones overridden file paths in lower layers, and supports explicit file or directory `whiteout_paths` deletions.
- **Portable SHA-256 Sealed Bundles (`kvhawk.kvlayer/v1`):** `commit_layer()` seals `shard_*.bin`, quantized router vectors, `block_texts.json`, and `layer_manifest.json` under `content_sha256`; `load_layer()` verifies the digest before mounting 3-bit KV shards directly (and cross-loads `block_metas` cleanly into CPU `lexical` mode).
- **Exact LIFO Rollback:** `pop_layer()` unmounts the top layer and restores the exact `shadowed_bids` underneath.

```python
from kvhawk import KVHawkWorkspace

ws = KVHawkWorkspace(repo_path="/path/to/linux", mode="auto")
ws.commit_layer("omarchy", source_dir="/path/to/omarchy-overlay",
                whiteout_paths=["init/mkinitcpio.conf"], layer_dir="/tmp/omarchy.kvlayer")
ws.load_layer("/tmp/local-dotfiles.kvlayer")   # verifies content_sha256, zero re-encode
ws.pop_layer("local-dotfiles")                  # exact LIFO rollback to omarchy
```

---

## Docker-Style `.kvimage` Containers & Unified CLI (`kvhawk`)

Compile any repository or Obsidian/Markdown vault once into a SHA-256-verified `.kvimage` container (`~/.kvhawk/images/<name>/<tag>/`, or exported as a portable `.kvimg.tar.gz`) and mount it anywhere on CPU or GPU with **zero re-encoding** and **zero PyTorch/Transformers/Triton imports**:

```bash
# 1) Compile a repo or Obsidian vault into a signed .kvimage + portable archive
kvhawk build /path/to/repo -t myapp:v1 --dense-model arctic-xs -o myapp_v1.kvimg.tar.gz

# 2) Import, verify every internal SHA-256 blob, inspect, and search offline
kvhawk import myapp_v1.kvimg.tar.gz
kvhawk verify-image myapp:v1
kvhawk search myapp:v1 "lockref atomic transition"

# 3) Serve as a slim 3-tool MCP server or HTTP daemon with mounted image(s)
kvhawk run myapp:v1 --mount stdlib=libc:head --profile agent
kvhawk daemon --host 0.0.0.0 --port 8420 --mount-image myapp:v1 --token "$KVHAWK_API_TOKEN"

# 4) Inspect AST graph blast radius (git diff -> callers + tests) & verify agent citations
kvhawk graph myapp:v1 --symbol lockref_get_not_zero --direction both
kvhawk impact /path/to/repo --base HEAD~1
kvhawk verify myapp:v1 --symbol lockref_get_not_zero --file include/linux/lockref.h
```

CLI subcommands (`13`): `build`, `images`, `inspect`, `verify-image`, `export`, `import`, `rm`, `run`, `daemon`, `search`, `graph`, `impact`, `verify`.

### Live `linux-headers:6.12` Portable `.kvimage` Benchmark (`1,219` real kernel headers, CPU-only)

- **Build & Export (`hybrid_cpu`, `all-MiniLM-L6-v2` INT8, AST + Symbol Graph):** `88.68 s` (`88,678.09 ms`) producing `1,219` files (`1,217` AST-parsed, `3,191` blocks, `31,288` symbols, `4,754` cross-file graph edges), **`14.30 MiB`** (`14,996,650 B`) raw image / **`3.93 MiB`** (`4,118,781 B`) compressed `.kvimg.tar.gz` (`content_sha256`: `7faab902f197...`, `0` PyTorch imports).
- **Clean-Process Import, Verify & Zero-Reencode Mount:** `193.27 ms` verified `.kvimg.tar.gz` import + `803.08 ms` `mount_image(..., namespace="kernel")` with **`0` re-encoded files** and `171.38 MiB` `VmRSS`.
- **Sub-Millisecond Deterministic Checks & Retrieval (`0` PyTorch imports):** Cold-ORT first `search()` `1,147.88 ms` returning `include/linux/file_ref.h`, `include/asm-generic/atomic.h`, and `include/linux/lockref.h` in top-3; `impact_analysis()` `0.18 ms`; `verify_citations()` `0.33 ms` outer (`0.299 ms` inner), verifying `lockref_get_not_zero` (`include/linux/lockref.h:1`) and flagging `hallucinated_sym_x` as `hallucinated`.

---

## MCP Server (`kvhawk-mcp`) & Remote GPU Daemon (`kvhawkd`)

Plug KVHawk into **Antigravity, Claude Code, or Cursor** as a System-1 context backend in two topologies:

- **Slim Agent Profile (`--profile agent`, default):** Exposes only **3 context-lean tools** (`kvhawk_search`, `kvhawk_graph`, `kvhawk_status`) so frontier models never burn tokens parsing admin tool schemas. `kvhawk_search` automatically routes to CPU hybrid+graph or GPU 3-bit Pre-RoPE KV selection.
- **Full / Admin Profile (`--profile full` or `--admin-tools`):** Exposes all **`19` tools**, adding `kvhawk_stats`, `kvhawk_index`, `kvhawk_locate`, `kvhawk_brief`, `kvhawk_select`, `kvhawk_symbol`, `kvhawk_impact`, `kvhawk_verify`, `kvhawk_patch`, `kvhawk_mount`, `kvhawk_mount_image`, `kvhawk_unmount`, `kvhawk_layers`, `kvhawk_layer_commit`, `kvhawk_layer_load`, `kvhawk_layer_pop`.
- **Remote GPU Proxy Mode (`kvhawk-mcp --remote-url` → `kvhawkd`):** Thin stdio proxy forwarding `/v1/search`, `/v1/impact`, `/v1/verify`, `/v1/mount_image`, `/v1/locate`, `/v1/brief`, bounded 3-bit KV `/v1/select`, `/v1/patch`, `/v1/mount`, and `.kvlayer` stack endpoints over authenticated HTTP (`Bearer` token) to any CUDA GPU host.

```bash
# 1) Start remote GPU daemon (on a CUDA box; omit --model/--mode for CPU lexical server)
kvhawkd --host 0.0.0.0 --port 8420 --mode gpu --model google/gemma-4-e2b-it-qat-q4_0-unquantized --router checkpoints/stage2_v4_code_router_e2b.pt --repo /path/to/repo --token "$KVHAWK_API_TOKEN"

# 2) Run local MCP stdio server (slim 3-tool agent default; pass --admin-tools for mutating tools)
kvhawk-mcp --repo /path/to/repo --mode auto

# 3) Run thin MCP stdio proxy targeting remote kvhawkd
kvhawk-mcp --remote-url http://<gpu-host>:8420 --token "$KVHAWK_API_TOKEN"
```

Drop into `mcpServers` config (`claude_desktop_config.json`, `.mcp.json`, or Antigravity MCP config):

```json
{
  "mcpServers": {
    "kvhawk": {
      "command": "python3",
      "args": ["-m", "kvhawk.mcp_server", "--repo", "/path/to/your/repo", "--mode", "hybrid_cpu"],
      "env": { "PYTHONPATH": "/path/to/kvhawk/src" }
    }
  }
}
```

For remote GPU offload (including scale-to-zero Modal `kvhawkd` with `modal deploy benchmarks/serve_kvhawkd_modal.py`), swap `args` to `["-m", "kvhawk.mcp_server", "--remote-url", "https://<kvhawkd-host>", "--token", "<token>"]`. Local `kvhawk_index` and `kvhawk_layer_commit` calls automatically stream inline UTF-8 project trees over HTTPS when targeting `_RemoteKVHawkClient`.

To benchmark Pass@1, stale citation rate, token usage, latency breakdown (`modal_https_rtt_ms`, `gpu_ttft_ms`, `gpu_decode_ms`), and paired 95% CIs across the 4 arms (`arm0_vanilla`, `arm1_lexical`, `arm1_5_hybrid_router`, `arm2_kv_selector`) over `1,200+` real Linux headers and overlays:

```bash
PYTHONPATH=src python benchmarks/eval_frontier_ab.py --frontier agy --n-tasks 12 --n-real-files 1200 --remote-url https://<kvhawkd-host> --token "$KVHAWK_API_TOKEN"
```

---

## Tier 0 Local Context OS (Zero-PyTorch CPU-First Runtime)

`kvhawk` runs a pure CPU-first local context engine (`mode="hybrid_cpu"`, `--persist`, `--watch`, `--git-layers`) with **zero `torch`, `transformers`, or `triton` imports** on the default local runtime path (`torch`/`transformers`/`triton` live in `[project.optional-dependencies] gpu`):

- **512-Token ONNX INT8 CPU Embedder (`onnx_embedder.py`, `tlb.py`):** Presets for `minilm` (`all-MiniLM-L6-v2`, 128 tok), `arctic-xs` (`Snowflake/snowflake-arctic-embed-xs`, 512 tok CLS), `arctic-s` (`Snowflake/snowflake-arctic-embed-s`, 512 tok CLS), and `bge-small` (`Xenova/bge-small-en-v1.5`, 512 tok), with Darwin Apple Silicon P-core affinity detection (`sysctl`), opt-in sequence-bucketed `CoreMLExecutionProvider` (`--use-coreml`), and zero-copy `NumpyTokenTLB` BM25 fusion.
- **Future-Proof `.kvhawk/` Binary `mmap` Persistence (`mmap_store.py`):** Versioned 64-byte header (`model_id`, `vector_dim`, `quant_dtype`, `max_tokens` validated on load) + 144-byte aligned chunk records carrying AST/graph fields (`symbol_name`, `enclosing_scope`, `ast_kind`, `edge_ids`).
- **Commit-SHA Pinned Git `.kvlayer` Stacking (`git_layers.py`):** Pins base `.kvlayer` to commit SHA (supporting `master`, `main`, detached `HEAD`, and `git pull --rebase`), keys `ContentBlobCache` (`.kvb`) strictly by `file_sha256` for `O(1)` reuse across branches/rebases, and supports background tombstone/delta compaction.
- **Debounced `inotify` Watcher + `.git/index.lock` Guard (`watcher.py`):** 75 ms default debounce coalescing atomic editor write/rename sequences while pausing per-file re-encoding whenever `.git/index.lock` is active so branch checkouts trigger one clean `O(1)` layer swap.
- **Dual `.gitignore` + Secret Firewall & Multi-Repo Namespaces (`firewall.py`):** Honors `.gitignore` + `.kvhawkignore` (including `!` negations), hard-blocks secret globs (`.env*`, `*.pem`, `*_token`, `id_rsa`, un-negatable by `!`), scans chunks inline (`sk-`, `ghp_`, `github_pat_`, `AKIA`, `AIza`, `PRIVATE KEY`, etc.) with `block`/`redact` policy prior to index/disk write, and isolates mounted repos and `.kvimage` containers (`mount_repo` / `mount_image(..., namespace=...)`).
- **Universal AST + Markdown/Obsidian Chunking & Symbol Graph (`ast_chunker.py`, `symbol_graph.py`):** Multi-language Tree-sitter AST parsing (`c`, `cpp`, `python`, `javascript`, `typescript`, `tsx`, `rust`, `go`, `java`) plus hierarchical Markdown/Obsidian section chunking (`#`..`######` ATX headings + `[link](path.md)` / `[[WikiLinks]]`), resolving cross-file edges via `kvhawk_symbol`, `kvhawk_graph`, and `impact_analysis`.
- **Finite-State Token-Level `JsonSelectorGrammar` (`json_grammar.py`):** Compiles vocabulary-masked `-1e9` logit constraints directly inside `triton_turboquant_attn.py` (`generate_from_cache_triton(..., logits_processor=...)`) so `kvhawk_select` emits guaranteed-valid bounded JSON index lists (`{"i":[...]}`) with zero prose leakage.

Measured on Intel Core i7-6820HQ (4 physical cores / 8 HT, AVX2) across `1,219` real Linux kernel headers:

| Metric | Measurement (Line / AST + Symbol Graph) | Notes |
| --- | --- | --- |
| Cold ONNX INT8 index (`quint8_avx2`, 4 threads) | **64.984 s** / **79.7 s** | Down from `85.6 s` old PyTorch FP32 baseline (`649.36` / `686.82 MiB` peak RSS) |
| AST coverage & graph scale | **1,217 / 1,219 files** (`3,191` blocks) | **`31,288` symbols**, **`4,754` cross-file edges** persisted in `.kvhawk/` |
| Warm `mmap` cold-process restart | **21.462 ms** / **23.113 ms** | `0` re-encoded clean files (`25.722` / `27.894 ms` total init) |
| Resident memory (`VmRSS`) on mmap reload | **37.11 MiB** / **39.76 MiB** | `67.85 MiB` after lazy graph hydration (`27.27 MiB` AST+graph cache on disk); `141.42 MiB` post-ORT query |
| Query, symbol lookup & graph traversal | **15.411 ms** hybrid / **14.924 ms** `find_symbol` / **14.431 ms** `graph_neighbors` | `0.806 ms` blob-hit `patch_file()`; `14.633 ms` single-chunk ONNX INT8 encode |
| Runtime `sys.modules` guard | **0 PyTorch imports** | Verified clean subprocess check (`torch`, `transformers`, `triton` absent) |

```bash
# Daily-driver local MCP server with AST + symbol graph, mmap persistence, git auto-stacking, watcher, & firewall:
kvhawk run /path/to/repo --mode hybrid_cpu
```

---

## Quickstart & Verification

Run the self-contained CPU quickstart (`TRITON_INTERPRET=1`, no GPU or model download required), verify all SHA-256 digests, and run the full CPU test suite:

```bash
TRITON_INTERPRET=1 PYTHONPATH=src python examples/quickstart_kvrepo.py
sha256sum -c results/SHA256SUMS.txt
sha256sum -c results/SHA256SUMS_v02.txt
TRITON_INTERPRET=1 pytest -v
```

### Repository Map

- [`src/kvhawk/`](src/kvhawk/): Core engine & Triton kernels (`gemma4_1m_yarn_delta_pt.py`, `gemma4_turboquant_paging_pt.py`, `triton_turboquant_attn.py`, `hawk1b_engine.py`, `stage2_nope_kv_router.py`, `stage25_flat_nvme_kv.py`), plus Docker-of-AI-Memory runtime modules (`cli.py`, `images.py`, `json_grammar.py`, `workspace.py`, `ast_chunker.py`, `symbol_graph.py`, `mmap_store.py`, `onnx_embedder.py`, `tlb.py`, `git_layers.py`, `watcher.py`, `firewall.py`, `layers.py`, `server.py`, `mcp_server.py`). Original engine filenames are kept intentionally frozen so all published SHA-256 digests remain verifiable byte-for-byte.
- [`examples/`](examples/): Runnable end-to-end CPU quickstart ([`quickstart_kvrepo.py`](examples/quickstart_kvrepo.py)).
- [`benchmarks/`](benchmarks/): Stage-1 (`1M`), Stage-2/2.5 (`10M`/`100M`/`200M`/Linux `v6.12`), v0.2 code-contrastive Router v4 + NVMe `2K–64K` TTFT crossover workers, scale-to-zero Modal daemon (`serve_kvhawkd_modal.py`), and 4-arm frontier A/B evaluator (`eval_frontier_ab.py`).
- [`tests/`](tests/): CPU parity, 3-bit packing, IVF router, flat `os.pread`, Linux blind holdout, `DynamicKVRepoOverlay`, v0.2 disjoint split, `kvhawkd`/`kvhawk-mcp`, stacked `.kvlayer`, Tier 0 (`test_tier0_cpu.py`), Item 5 AST/symbol graph (`test_ast_symbol_graph_cpu.py`), Docker-of-AI-Memory (`test_docker_memory_cpu.py`), and frontier A/B harness tests (`TRITON_INTERPRET=1`).
- [`results/`](results/): All raw Stage-1, Stage-2.5, and v0.2 JSON/JSONL/txt traces + ablations + `SHA256SUMS.txt` & `SHA256SUMS_v02.txt`.
- [`checkpoints/`](checkpoints/): Frozen Router v3 prose/general checkpoint (`stage2_v3_router_e2b.pt`) and Router v4 Linux C/code checkpoint (`stage2_v4_code_router_e2b.pt`).

---

## Roadmap

1. **Multi-language AST + Graph Evaluation & Code-Aware 512+ Token Benchmark:** Measure Pass@1 uplift across real multi-hop repositories using the `arctic-xs`/`arctic-s`/`bge-small` 512-token ONNX INT8 encoders and Obsidian vaults.
2. **Upper-layer (`L15..L34`) Paged-KV LoRA adapter + `k_nope`-only Router Training:** Train upper layers directly over stitched 3-bit Pre-RoPE KV blocks under `JsonSelectorGrammar`, and allow router upgrades without re-encoding `L0..L14`.
3. **Apple Silicon MLX/Metal 3-bit KV kernel + Registry Push/Pull:** Port the fused 3-bit Pre-RoPE KV pager natively to unified memory via `mx.fast.metal_kernel` and add OCI-style remote registry `kvhawk push` / `kvhawk pull`.
4. **Shipped:** Tier 0 (`mmap` persistence, ONNX INT8 zero-PyTorch engine, git `.kvlayer`, debounced watcher, firewall), Item 5 (Tree-sitter AST + `SymbolGraphIndex`), and Docker-of-AI-Memory upgrade (portable SHA-256 `.kvimage` registry, unified `kvhawk` CLI, slim 3-tool MCP default, Markdown/Obsidian chunking, 512-tok ONNX presets, `impact_analysis`, `verify_citations`, and token-level `JsonSelectorGrammar`).
