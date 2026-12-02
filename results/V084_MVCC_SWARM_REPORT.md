# KVHawk v0.8.4 Multi-Writer MVCC/RGA CRDT Swarm & 354 KiB L-8 Routing Report

- **Schema:** `kvhawk.v084_mvcc_swarm_report/v1`
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (`d_model=3584 -> d_canonical=2816` orthogonal Procrustes)
- **GPU:** `NVIDIA L4` (`22.0 GB` VRAM, dtype `torch.bfloat16`)
- **Repo `.kvimage`:** `50` real `src/kvhawk/*.py` files, `242` AST blocks

## 1. Exact `354.0 KiB` Layer-8 Zero-Token Block Routing (GPU)

| Metric | Measured Value |
| :--- | :---: |
| Wire Payload Size | `362,496 B` (`354.0 KiB`, `2,048 B` hdr + `360,448 B` `64x2816` fp16) |
| Queries Evaluated | `32` real AST symbol/docstring queries over `242` blocks |
| **Recall@8** | **`0.5625`** (`56.2%`) |
| Hit@1 / MRR | `0.2188` / `0.3206` |
| **GPU FP16 MaxSim Latency (p50, 2,048 blocks / 4,096 centroids)** | **`0.142 ms`** (p95 `0.184 ms`) |
| GPU FP16 MaxSim Latency (p50, repo index) | `0.419 ms` |

## 2. 4-Agent Concurrent MVCC + Deterministic 3-Way RGA Rebase & Post-Rebase FCD

| Metric | Measured Value |
| :--- | :---: |
| Concurrent Same-File Disjoint Writers | `4` (`1` `S1:CLEAN_COMMIT` + `3` `S2:STALE_DISJOINT_REBASE`) |
| Pre-RoPE Re-Mints on Rebase | `0` (`0` re-mints) |
| MVCC Commit Latency (p50) | `252.82 us` |
| **Post-Rebase FCD KL vs Full Sequential Prefill** | **`0.3023`** (`0.302327`) |
| Post-Rebase Logit Cosine / Top-1 Match | `0.9696` / `True` |

## 3. Cloud CLI Shadow Minter Bridge (`S7` Guard + End-to-End `.kvlayer` Commit)

| Metric | Measured Value |
| :--- | :---: |
| `S7:CLOUD_CLI_SUBAGENT_FAULT` (`denied_actions: ["bash"]`) Rejected | `True` |
| Compiled L-8 Packet Size | `362,496 B` (`354.0 KiB`) |
| **End-to-End Shadow Minter `.kvlayer` Commit Latency (p50)** | **`83.99 ms`** (p95 `85.37 ms` over `10` trials) |
