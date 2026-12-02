---
qualia: writeup
---

# Real-Weights Amazon-FMR/Ergo and KVHawk Long-Horizon Agentic Swarm Proof

## Executive Summary and Scope

Using the real trained `Amazon-FMR/Ergo` shards `00001` through `00005` (**40.42 GiB** total [[claim:C-835715b70362]]; `layers.0` dense 512-token sliding-window attention, `layers.1..2` Mixture-of-Experts [MoE] 512-token sliding-window attention, and `layers.3` MoE full-sequence global attention without rotary position embeddings, denoted Global NoPE [[claim:C-6fc2ae960e60]]) on a single `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`SM120`, 94.97 GiB physical GPU memory, `$2.77/hr` preemptible), we executed four live 128K-context (`131,072`-token) multi-agent KV-cache sharing benchmarks in `100.15 s` total wall time (`$0.078` compute spend) [[claim:C-71e97e91035b]].

Running a contiguous `131,072`-token `BF16` prefill across all four real `Amazon-FMR/Ergo` layers required **34,097.69 ms** (`3,844.0 tok/s`) [[claim:C-726c2f6caa7c]] and peaked at **60.624 GiB** of GPU memory [[claim:C-b67a1c8410e5]]. Across all four benchmarks, combining Ergo's architectural Global NoPE invariance with KVHawk's per-channel mean-centered 3-bit `.kvimage` + Copy-on-Write (CoW) `.kvlayer` page engine transforms 128K-to-1M multi-agent repository workflows from memory-bound re-prefill bottlenecks into microsecond page-table operations [[claim:C-71e97e91035b]]:

| Benchmark | Live Silicon Measurement (`Amazon-FMR/Ergo` Shards `00001..00005`) | 64-Layer Cluster / `TP8` Swarm Impact | Invariant / Gate |
| --- | --- | --- | --- |
| **1. Zero-Rotation 8K→128K Pointer-Splice** | Swap **1.78 to 1.82 us** (`0` RoPE rotation); `0%` recompute 128K `cos = 0.9983–0.9994` (`top-1 = 93.8%–96.1%`); `5%` (`410`-tok) seam recompute `cos = 0.99992–0.99997`, `KL = 0.00022–0.00045`, `top-1 = 96.9%–99.2%` | Any pre-minted `.kvimage` cartridge relocates to arbitrary offsets (`+0K` to `+120K`) without rotary re-encoding | **PASS** |
| **2. 25-Commit Mutable 128K Repo (`M = 16` Agents)** | `fork()` **15.76 us/agent**; 2K file `.kvlayer` re-mint **761.96 ms** vs **34,097.69 ms** 128K prefill (**44.75x** speedup); MVCC pointer-splice rebase **1.59 ms** (`1,591.3 us`) | 64L KV HBM drops from **132.63 GiB** (`Append BF16`) and **75.13 GiB** (broken `Prefix BF16`) to **3.63 GiB** (`0.454 GiB/GPU`, **36.51x** / **20.68x** smaller) | `0` bleed, `0` stale leaks, `0.0 MiB` leak, **100%** (`1000/1000`) BlockJack catch |
| **3. Zero-Token `<256 B` A2A KV Handoff** | **108-byte** signed capability packet (`0` summary tokens, **131,072** tokens saved); Merkle + CoW attach **0.0464 ms** (**734,252x** vs 128K prefill, **27,996x** vs 4K summary); full 512-page MAC sweep **102.12 ms** (**333.9x**) | Exact `0.0` continuation logit drift between sender and receiver agents | **PASS** |
| **4. 64-Layer Swarm Scaling (`128K` / `256K` / `1M`)** | Real measured `833.3 B/tok` Global 3-bit (`g=128`) + `96.00 MiB` fixed 48-layer `SWA-512` `BF16` tail + 5% per-agent `.kvlayer` delta | `8x RTX PRO 6000` (`21.34 GiB/GPU`): `N_max` rises from **21 / 10 / 2** (`SWA+Global BF16`) to **966 / 653 / 212** (**46x–106x**); `8x H200` (`400 GiB`): **49 / 24 / 6** to **2,276 / 1,548 / 520** | `N = 64` fits at **1.60 GiB/GPU** (128K) & **7.58 GiB/GPU** (1M) |

Table: Executive summary of the four live 128K real-weights `Amazon-FMR/Ergo` + KVHawk agentic swarm benchmarks [[claim:C-71e97e91035b]].

[[figure:C-4ce7c18f5071]]

Figure: Real-weights `Amazon-FMR/Ergo` (`layers.0..3`) long-horizon swarm evaluation on `1x NVIDIA RTX PRO 6000` (`SM120`). Panel A plots 262,144-vocabulary KL divergence on the 256-token post-block probe when a single pre-minted 8,192-token 3-bit Global NoPE `.kvimage` cartridge is pointer-spliced with zero rotary re-encoding into `+0K`, `+16K`, `+64K`, and `+120K` offsets of a live 128K context (`0%` vs `5%` seam-boundary recompute). Panel B compares 64-layer `TP8` per-GPU KV memory across `M = 16` concurrent agents after 25 repository file commits (`131,072`-token repo of `64 x 2,048`-token files) for Stock Append-Only `BF16`, Stock Prefix-Cache `BF16` (invalidated downstream of mid-repo edits), and KVHawk CoW 3-bit `.kvimage + .kvlayer`. Panel C shows 64-layer `TP8` per-GPU KV memory across `N = 1..64` concurrent agents at 128K and 1M contexts against the `8x RTX PRO 6000` (`21.34 GiB/GPU`) and `8x H200` (`50.0 GiB/GPU`) KV ceilings.

---

## Benchmark 1: Zero-Rotation Global NoPE Pointer-Splice (`8K` into Live `128K`)

Standard Rotary Position Embedding (RoPE) models require inverse and forward trigonometric rotations across every cached key head whenever a pre-encoded document or code module shifts token offset. Because `Amazon-FMR/Ergo` sets `rope_parameters["full_attention"] = null` on every Global attention layer (`layers.3, 7, ..., 63`), Global NoPE keys are natively position-invariant [[claim:C-21718c7ab27e]] [[claim:C-71e97e91035b]].

We minted a standalone 8,192-token module (`block_b_8k`) once at positions `0..8191`, quantized its `layers.3` Global NoPE keys and values into KVHawk per-channel mean-centered 3-bit Lloyd-Max (`group_size = 128` and `64`, 4 `FP16` sink tokens), and spliced its 32 page descriptors (`256` tokens/page) directly into offsets `+0` (`0`), `+16K` (`16,384`), `+64K` (`65,536`), and `+120K` (`122,880`) inside our live `131,072`-token repository with **zero RoPE rotation** [[claim:C-733398f63bad]] [[claim:C-71e97e91035b]]. We measured fidelity against exact contiguous `131,072`-token `BF16` prefills at two evaluation points: (1) a 256-token probe at the end of the spliced 8K block (`offset + 7936 .. offset + 8192`) and (2) a 256-token synthesis query at the full 128K horizon (`131,072 .. 131,328`) [[claim:C-733398f63bad]].

| Splice Offset | Group Size | Seam Recompute | Swap Latency (us) | Block-Probe Attn Cosine | Block-Probe KL (nats) | 128K-Horizon Attn Cosine | 128K-Horizon Max-Abs Err | 128K-Horizon KL (nats) | 128K-Horizon Top-1 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `+0K` (`0`) | 128 | `0%` (`0` tok) | 1.779 | 0.994006 | 0.024703 | 0.999361 | 5.90625 | 0.005693 | 94.53% |
| `+0K` (`0`) | 128 | `5%` (`410` tok) | 1.779 | 0.997136 | 0.015340 | 0.999965 | 1.74219 | 0.000215 | 98.44% |
| `+16K` (`16,384`) | 128 | `0%` (`0` tok) | 1.785 | 0.998293 | 0.005731 | 0.998276 | 7.28125 | 0.016187 | 94.14% |
| `+16K` (`16,384`) | 128 | `5%` (`410` tok) | 1.785 | 0.999487 | 0.002605 | 0.999920 | 2.25000 | 0.000437 | 97.27% |
| `+64K` (`65,536`) | 128 | `0%` (`0` tok) | 1.808 | 0.999344 | 0.002099 | 0.998275 | 7.40625 | 0.018094 | 93.75% |
| `+64K` (`65,536`) | 128 | `5%` (`410` tok) | 1.808 | 0.999854 | 0.000640 | 0.999920 | 2.24219 | 0.000446 | 96.88% |
| `+120K` (`122,880`) | 128 | `0%` (`0` tok) | 1.815 | 0.999531 | 0.001600 | 0.998266 | 7.10938 | 0.017080 | 96.09% |
| `+120K` (`122,880`) | 128 | `5%` (`410` tok) | 1.815 | 0.999904 | 0.000447 | 0.999918 | 2.26172 | 0.000446 | 99.22% |
| `+120K` (`122,880`) | 64 | `0%` (`0` tok) | 1.815 | 0.999444 | 0.001830 | 0.998146 | 6.68750 | 0.018553 | 95.70% |
| `+120K` (`122,880`) | 64 | `5%` (`410` tok) | 1.815 | 0.999884 | 0.000510 | 0.999902 | 2.67188 | 0.000502 | 98.83% |

Table: Zero-rotation Global NoPE 8K `.kvimage` pointer-splice latency and output fidelity across `+0K`, `+16K`, `+64K`, and `+120K` offsets inside a live 128K context (`g=128` rows plus `+120K` `g=64`; full 16-row grid in live table). [live] [[claim:C-733398f63bad]]

Swapping 32 page descriptors in the 512-page 128K table took **1.779 to 1.815 us** [[claim:C-733398f63bad]]. Even with `0%` seam recompute (zero model FLOPs on the spliced 8K block), 128K-horizon attention cosine remained **0.99827 to 0.99936** with **93.75% to 96.09%** top-1 agreement (`97.27%` on the `+120K` block probe) [[claim:C-733398f63bad]]. Because `layers.0..2` apply 512-token sliding-window attention before feeding `layers.3`, the leading tokens of a standalone-minted block lack cross-seam sliding-window context from the preceding file; recomputing just `5%` (`410` tokens) at the left seam repaired that local boundary, cutting 128K-horizon max-abs error by **3.1x to 3.4x** (`7.41` to `2.24`), reducing 128K-horizon KL divergence by **37x to 40x** (`0.01809` to **0.000446 nats**), and lifting top-1 agreement to **96.88% to 99.22%** [[claim:C-733398f63bad]] [[claim:C-71e97e91035b]].

---

## Benchmark 2: Long-Horizon 25-Commit Mutable Repo (`128K`) Across `M = 16` Parallel Agents

We structured the `131,072`-token repository into `64` distinct `2,048`-token source files (`512` content-addressed 256-token `.kvlayer` pages, each sealed with a keyed `BLAKE2b-256` MAC). Agent 0 minted the 128K base once (`59.13 ms` 3-bit quantization after prefill), spawned `M = 16` worker agents via POSIX-style CoW `fork()` (`0` re-prefill, `0` duplicated pages), and executed **25 repository file commits** (`2,048` tokens mutated per commit: 16 concurrent disjoint file edits across early, mid, and late files, followed by 9 overlapping hot-file Multi-Version Concurrency Control [MVCC] edits and cross-agent rebases on `file_08`, `file_24`, and `file_40`) [[claim:C-71e97e91035b]]:

- **Sub-16-microsecond `fork()` and 44.75x faster commits**: Spawning `M = 16` agents over the 512-page 128K tree took **15.758 us/agent** (`252.13 us` total) [[claim:C-c15c3f5acd97]]. Re-minting a mutated `2,048`-token file through real `Amazon-FMR/Ergo` layers + 3-bit quantization + per-page `BLAKE2b-256` MAC sealing averaged **761.96 ms** [[claim:C-06deaf43de22]] versus **34,097.69 ms** [[claim:C-726c2f6caa7c]] for a full 128K `BF16` re-prefill (**44.75x** real-silicon speedup [[claim:C-afb0f970d3f0]]), while non-conflicting MVCC cross-agent file rebases completed via MAC-verified pointer-splice in **1,591.33 us** (`1.59 ms`, **21,427x** faster than 128K re-prefill) [[claim:C-0c7d3e8984cf]].
- **36.51x and 20.68x KV HBM reductions over Append-Only and Prefix-Cache `BF16`**: Across `M = 16` agents (`1,024` logical `2K` file slots), editing early and mid-repo files invalidated downstream prefix hashes in standard Radix Prefix-Cache `BF16`, leaving `589` of `1,024` `2K` blocks materialized in `BF16` (**75.125 GiB** cluster-wide across 64 layers, or `9.391 GiB/GPU` at `TP8`) [[claim:C-ab2c3ca87f76]], while Append-Only `BF16` required **132.625 GiB** (`16.578 GiB/GPU`) [[claim:C-6349bf7b846f]]. KVHawk CoW 3-bit retained full sharing of every unmutated file *after* an edit as well as before it, peaking at `672` physical 256-token pages (immediately tombstoning and reclaiming `24` superseded MVCC conflict pages) for a total 64-layer footprint of **3.633 GiB** (`0.454 GiB/GPU` at `TP8`, **36.51x** smaller than Append-Only `BF16` and **20.68x** smaller than Prefix-Cache `BF16`) [[claim:C-4117173f95b2]] [[claim:C-71e97e91035b]].
- **Strict isolation, zero leaks, and 100% BlockJack defense**: Post-commit byte-for-byte audits across all `16 x 512` agent page slots recorded **0** cross-agent page bleeds [[claim:C-a4e8a8b67c16]], **0** unreferenced stale blocks after MVCC tombstoning [[claim:C-7936c56f1428]], **0.0 MiB** GPU VRAM leak after agent teardown [[claim:C-65cc04bd6490]], and **100.0%** (`1,000 / 1,000`) catch rate against synthetic BlockJack payload bit-flips, MAC bit-flips, and tombstoned-page replay attacks [[claim:C-f80b76c17c06]].

---

## Benchmark 3: Zero-Token Agent-to-Agent (A2A) KV Handoff (`< 256 B`)

When Agent 1 completed its mutated 128K repository investigation and handed off to a fresh receiver agent (`Agent 99`), KVHawk packaged the entire `131,072`-token state into a signed **108-byte** binary capability packet (`magic`, version, source descriptor, `32 B` Merkle root over the 512 page MACs, `16 B` `SWA-512` tail digest, expiration timestamp, and `32 B` keyed `BLAKE2b-256` signature; `< 256 B`, `0` summary tokens generated, **131,072** prompt tokens saved [[claim:C-4abc8748ee85]]) [[claim:C-210ec0a18048]]:

- **Shared-HBM capability + Merkle verification + CoW attach**: **0.0464 ms** (`46.4 us`) [[claim:C-71b21420f1f6]], delivering a **734,252x** speedup over full 128K `BF16` text re-prefill (`34,097.69 ms`) [[claim:C-63ec4b0b0b8c]] and a **27,996x** speedup over a lossy 4K text-summary re-prefill (`1,300.11 ms`), with **0.0** max-abs continuation logit difference between sender and receiver [[claim:C-71e97e91035b]].
- **Zero-trust cross-domain handoff (full 512-page GPU payload `BLAKE2b-256` sweep + attach)**: **102.123 ms** [[claim:C-089828258bd2]], still **333.9x** faster than 128K text re-prefill while cryptographically re-verifying every byte of the 128K `.kvimage` payload prior to attachment [[claim:C-71e97e91035b]].

---

## Benchmark 4: Full 64-Layer Swarm Scaling Envelope (`8x RTX PRO 6000` and `8x H200`)

Combining the measured 64-layer `Amazon-FMR/Ergo` weights footprint (`72.88 GiB/GPU` [[claim:C-bcae5536da32]] plus `0.75 GiB/GPU` `TP8`-sharded `Ergo-dspark`, leaving **21.34 GiB/GPU** = `170.72 GiB` cluster-wide physical KV headroom on `8x RTX PRO 6000` [[claim:C-21718c7ab27e]], and **400.00 GiB** = `50.00 GiB/GPU` KV headroom on `8x H200`) with our measured Global 3-bit (`g=128`) base + 5% per-agent `.kvlayer` delta + per-agent `96.00 MiB` (`12.00 MiB/GPU`) `SWA-512` `BF16` window establishes the exact maximum concurrent agent count (`N_max`) before out-of-memory [[claim:C-0ba0d46c55b1]]:

| Hardware Cluster (`TP8/EP8`) | Context | KV Budget / GPU | `N_max` Unwindowed `BF16` | `N_max` Stock `SWA+Global BF16` | `N_max` KVHawk CoW 3-Bit (`g=128`) | Agent Capacity Multiplier | `N = 64` KVHawk vs Stock `BF16` (GiB/GPU) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `8x RTX PRO 6000` (`96 GB`) | `128K` | 21.34 GiB | 5 | 21 | **966** | **46.00x** | **1.603** vs 64.75 (OOM) |
| `8x H200` (`141 GB`) | `128K` | 50.00 GiB | 12 | 49 | **2,276** | **46.45x** | **1.603** vs 64.75 (OOM) |
| `8x RTX PRO 6000` (`96 GB`) | `256K` | 21.34 GiB | 2 | 10 | **653** | **65.30x** | **2.456** vs 128.75 (OOM) |
| `8x H200` (`141 GB`) | `256K` | 50.00 GiB | 6 | 24 | **1,548** | **64.50x** | **2.456** vs 128.75 (OOM) |
| `8x RTX PRO 6000` (`96 GB`) | `1M` | 21.34 GiB | 0 | 2 | **212** | **106.00x** | **7.575** vs 512.75 (OOM) |
| `8x H200` (`141 GB`) | `1M` | 50.00 GiB | 1 | 6 | **520** | **86.67x** | **7.575** vs 512.75 (OOM) |

Table: Maximum concurrent 64-layer `Amazon-FMR/Ergo` agents (`N_max`) before out-of-memory across `128K`, `256K`, and `1M` contexts (5% mutated `.kvlayer` delta per agent). [live] [[claim:C-0ba0d46c55b1]]

Without KVHawk, even `8x H200` cannot hold `N = 64` concurrent 128K agents (`N_max = 49`), and `8x RTX PRO 6000` caps out at `N_max = 21` agents at 128K and just `N_max = 2` agents at 1M context [[claim:C-0ba0d46c55b1]]. With KVHawk CoW 3-bit Global NoPE, a single `8x RTX PRO 6000` node runs `N = 64` concurrent 128K agents in **1.603 GiB/GPU** and `N = 64` concurrent **1M-context** agents in **7.575 GiB/GPU** (scaling up to `N_max = 212` 1M-context agents before reaching the `21.34 GiB/GPU` physical limit, a **106.0x** agent capacity increase) [[claim:C-0ba0d46c55b1]] [[claim:C-71e97e91035b]].
