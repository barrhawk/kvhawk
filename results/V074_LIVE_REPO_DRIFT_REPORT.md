# KVHawk v0.7.4 — Multi-Commit "Live Repo Drift" Workday Benchmark (Colab L4)

- **Schema:** `kvhawk.v074.live_repo_drift/v1`
- **Model:** `google/gemma-4-26B-A4B-it` (W4A16 `cfg_C_untied`, 3-bit pre-RoPE K==V `.kvimage`)
- **Hardware:** `NVIDIA L4` (22.03 GiB VRAM) | PyTorch `2.14.1+cu130` | CUDA `13.0` | Triton `3.8.0`
- **Codebase Snapshot:** 10 real `src/kvhawk/*.py` files (9 paged `4K` per-file segments = `26,285` tokens + 1 live tail `895` tokens = `27,429` tokens)
- **Timeline:** `25` consecutive developer commits (`1–3` files touched/commit, avg `1.56` files/commit) × `4` queries/commit = `100` live GPU turns (`50` drift/freshness + `50` untouched-file stability).

## Headline Results

| Arm | Turns (Measured) | Overall Acc | Drift Acc | Stale-Leak Rate | Stability Acc | Page-in p50 | TTFT p50 | 100-Turn Workday GPU Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A: KVHawk Incremental (`4K` per-file `.kvlayer` + LSM)** | `100` | **`85/100` (85.0%)** | **`37/50` (74.0%)** | **`0/50` (0.0%)** | `48/50` (96.0%) | `19.44 ms` | `1093.2 ms` | **`492.6 s`** (incl. initial + 25 inc. mints) |
| **Arm B: Frozen Stale Control (no `.kvlayer` update)** | `20` | `10/20` (50.0%) | `0/10` (0.0%) | **`9/10` (90.0%)** | `10/10` (100.0%) | `19.39 ms` | `1092.7 ms` | N/A (stale control) |
| **Arm C: Stateless `8K` Flat BF16 RAG (oracle file select)** | `24` | `21/24` (87.5%) | `12/12` (100.0%) | `0/12` (0.0%) | `9/12` (75.0%) | — | `3388.45 ms` | `589.5 s` (projected from 24 measured turns) |
| **Arm D: Full `~26K` BF16 Prefill Baseline** | `16` | `12/16` (75.0%) | `7/8` (87.5%) | `0/8` (0.0%) | `5/8` (62.5%) | — | `15178.4 ms` | `1826.0 s` (projected from 16 measured turns) |

## Per-Commit Incremental Update & Compaction Cost

- **Initial Full Repo Mint (`9` files, `26,285` tokens):** `15709.2 ms` (`1940.0 B/tok`, `50,992,900` bytes total 3-bit K==V).
- **Per-Commit Incremental Re-Mint (`1–3` touched files):** p50 = `1594.0 ms`, mean = `2128.4 ms`, total across 25 commits = `53209.5 ms` (`9.86x` faster per commit than full repo re-mint).
- **Pool-0 `.kvlayer` Slab Swap + Periodic LSM Compaction (every 5 commits, `5` compactions via `BackgroundKVLSMCompactor`):** mean swap = `13.73 ms`, mean LSM compaction = `5.99 ms`.

## Cumulative 100-Turn Workday GPU Time Comparison

- **KVHawk Incremental (100 measured turns + 25 incremental mints + 5 LSM compactions + initial mint):** `492.6 s` (`423.3 s` serve + `53.5 s` incremental mints + `15.7 s` initial mint).
- **Stateless `8K` BF16 RAG (100-turn scaled from 24 measured turns):** `589.5 s` → KVHawk is **`1.2x`** faster end-to-end.
- **Full `~26K` BF16 Prefill (100-turn scaled from 16 measured turns):** `1826.0 s` → KVHawk is **`3.71x`** faster end-to-end.

## Honest Caveats & Methodology Notes

1. **Oracle File Selection in Arm C (`8K` RAG):** Arm C was given an oracle-assisted file selector (always including the question's target file(s) and current commit's touched files up to `8K` tokens). A real embedding/BM25 retriever would incur additional retrieval misses and latency; Arm C therefore represents an upper bound on `8K` RAG accuracy and a lower bound on its latency.
2. **100-Turn Projections for Arms C and D:** Arm A ran all `100/100` turns live on L4. Arms C (`24` turns across commits `1, 5, 10, 15, 20, 25`) and D (`16` turns across commits `1, 10, 18, 25`) were measured live on the same L4 GPU and scaled linearly (`100 × mean_turn_ms`) to keep Colab compute under the `3.50 CU` budget.
3. **Independent `4K` Per-File Minting (`W_seam=0`):** Each of the 9 paged files was minted independently behind `[bos] + header_context`, eliminating cross-file cascade re-mints when a single file changes. Cross-file attention is preserved at query time via global attention over the fused-RoPE paged KV cache.
4. **Single-Process Warm Weights:** Model loading (`google/gemma-4-26B-A4B-it` W4A16) and fixed-bucket Triton kernel warmup occurred once at session start and are excluded from per-turn TTFT (consistent with a persistent local daemon `kvhawkd`).
