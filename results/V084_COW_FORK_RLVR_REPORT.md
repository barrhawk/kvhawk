# KVHawk v0.8.4 Play 1: Copy-on-Write `fork()` KV Trees for Parallel RLVR & Test-Time Compute

- **Schema:** `kvhawk.v084.cow_fork_rlvr/v1`
- **Mode:** `live_gpu`
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct`
- **GPU:** `NVIDIA L4` (`22.03 GiB` VRAM)
- **Corpus:** `16,384` tokens across `8` real `src/kvhawk/*.py` file segments
- **BlockJackMACGuard Cross-Branch Tamper Rejected:** `True`

## 1. `O(1)` Control-Plane Latencies & Incremental 1-File Re-Mint

| Operation | N=16 Median | N=16 P95 | N=32 Median | N=32 P95 |
| :--- | ---: | ---: | ---: | ---: |
| `CoWKVTree.fork()` (`us`) | `44.26 us` | `78.79 us` | `25.11 us` | `49.64 us` |
| `CoWKVTree.rollback()` (`us`) | `176.30 us` | `192.36 us` | `170.59 us` | `206.18 us` |
| `CoWKVTree.switch_branch()` (`us`) | `60.37 us` | `70.72 us` | `58.25 us` | `60.28 us` |
| `commit_delta()` Page-Table Sign (`us`) | `752.35 us` | `791.00 us` | `752.26 us` | `797.33 us` |
| `commit_delta()` GPU 1-File Re-Mint (`ms`) | `3985.62 ms` | `6483.14 ms` | `4029.19 ms` | `6551.81 ms` |

## 2. Peak Active KV VRAM: KVHawk CoW 3-Bit vs Broken BF16 Prefix Caching

| Parallel Branches | Shared Base (3-bit) | Private Deltas (3-bit) | **KVHawk CoW 3-Bit Total** | **BF16 Prefix-Broken** | **Savings Multiplier** | **22 GiB L4 Fit (KVHawk vs BF16)** |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `N = 16` | `175.00 MiB` | `350.00 MiB` | **`525.00 MiB` (`0.513 GiB`)** | `8960.00 MiB` (`8.750 GiB`) | **`17.07x`** | KVHawk: `FITS` (`14.70 GiB`) vs BF16: `OOM` (`22.94 GiB`) |
| `N = 32` | `175.00 MiB` | `700.00 MiB` | **`875.00 MiB` (`0.855 GiB`)** | `17024.00 MiB` (`16.625 GiB`) | **`19.46x`** | KVHawk: `FITS` (`15.04 GiB`) vs BF16: `OOM` (`30.81 GiB`) |

## 3. Zero Cross-Branch Bleed, Rollback Integrity & CUDAGraph Decode

- **`N = 16` Cross-Branch Isolation:** `16/16` passed (`0` cross-branch bleed)
- **`N = 16` Post-Rollback Recall:** `16/16` recalled original base symbol (`0` stale leaks)
- **`N = 16` Post-Rollback VRAM Delta:** `0.0000 MiB` (`0` remaining delta pages)
- **`N = 32` Cross-Branch Isolation:** `8/8` passed (`0` cross-branch bleed)
- **`N = 32` Post-Rollback VRAM Delta:** `0.0000 MiB` (`0` remaining delta pages)
- **v2 `uint32` Fused Split-K CUDAGraph Decode:** captured=`True`, mean=`14.70 tok/s`, median=`14.69 tok/s`

## 4. Honest Caveats

- The 8 shared base segments are minted sequentially (exact causal attention across the full 16K repo), and each branch's 1-file CoW delta is incrementally minted conditioned on the shared 3-bit base prefix [0..seg_start) without re-minting downstream suffix segments (s+1..7).
- Mid-repo branch mutations preserve exact segment token length (same-token-length symbol replacement) so downstream RoPE positions remain aligned without suffix re-minting; variable-length insertions require segment padding or RoPE realignment on page-in.
- The captured DualKV3BitCUDAGraphDecoder executes against one materialized active 16K 3-bit slot (~175 MiB) alongside the CoWKVTree shared base (~175 MiB) and N private 1-file deltas; switching branches overlays only the 1 dirty segment (~21.875 MiB) via GPU D2D copy without re-capturing the CUDAGraph.
- Naive BF16 prefix-caching VRAM (8.75 GiB at N=16, 16.625 GiB at N=32) is computed from exact Qwen2.5-Coder-7B-Instruct BF16 KV geometry (57,344 B/tok) because 14.2 GiB weights + 16.625 GiB KV = 30.825 GiB physically OOMs a 22 GiB L4 GPU.
