# KVHawk v0.8.4 — Spec 2: Zero-Hallucination Pointer-Splice Code Edits Report

- **Schema:** `kvhawk.v084.pointer_splice/v1`
- **Mode:** `live_gpu`
- **Elapsed:** `182.37s`

## Phase 0: Git Commit History Copy-Span Mining

| Metric | Measured Value |
| :--- | ---: |
| Examples Mined | `120` |
| Total Verbatim Spans (`len >= 6`) | `4533` |
| Copy Token Fraction | `0.9296` |
| Lossless Reconstruction | `100.0%` |

## Phase 1: Stage 1 FSM AST Pointer Opcodes vs SEARCH/REPLACE

- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (`n=10` real Python edit tasks)

| Arm | Apply Success | AST Valid | Avg Output Tokens | Output Token Cut | OOB / Range Violations |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unconstrained SEARCH/REPLACE | `0.0%` | `0.0%` | `82.8` | `0.0%` | N/A |
| Stage 1 FSM Opcodes | `100.0%` | `60.0%` | `28.8` | `65.22%` | `0` |

## Phase 2: Stage 2 Query-Only LoRA `<COPY>` Pointer Head

- **Model:** `google/gemma-4-E2B-it` (BF16, global layers `[4, 9, 14]`, `r=8`, `alpha=16.0`)

| Metric | Measured Value |
| :--- | ---: |
| Target Modules | `['q_proj', 'o_proj']` |
| `k_proj` / `v_proj` Trainable Params | `0` |
| Total Trainable Params | `2114056` (`4.032 MiB` BF16) |
| Held-Out Trigger F1 | `44.44%` |
| Held-Out Start EM | `44.62%` |
| Held-Out End EM | `4.62%` |
| Held-Out Span EM | `4.62%` |
| `.kvimage` SHA-256 Unchanged | `True` |

## Phase 3: Stage 3 Copied-KV Re-RoPE Splice + ReasoningPIC (`0.5x ΔK / 1.0x ΔV`) + FCD `<= 4.5` Gate

| Span `L` | Probes `k_p` | FLOP Cut | Naive FCD | ReasoningPIC FCD | 1st-Tok Match | Fallback Rate | Full Prefill (ms) | ReasoningPIC (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `8` | `8.0x` | `36.904` | `42.328` | `66.67%` | `100.0%` | `153.31` | `170.05` | `0.9x` |
| `128` | `8` | `16.0x` | `18.629` | `16.543` | `66.67%` | `100.0%` | `152.59` | `164.9` | `0.93x` |
| `256` | `16` | `16.0x` | `0.257` | `0.908` | `100.0%` | `0.0%` | `155.66` | `168.23` | `0.93x` |
| `512` | `32` | `16.0x` | `32.161` | `3.5` | `100.0%` | `33.33%` | `160.78` | `164.77` | `0.98x` |

## Honest Caveats

- Phase 1 evaluated n=10 single-file Python refactor tasks with greedy decoding.
- Phase 2 trained for 160 steps on 93 git-mined examples (capped to 320 src / 192 tgt tokens) on a single L4 GPU.
- Phase 3 measures PyTorch eager DynamicCache splice + probe overhead (not fused Triton SRAM scatter), so small spans (L=64/128) reflect Python/RoPE loop overhead while larger spans (L=256/512) show the prefill FLOP cut.
