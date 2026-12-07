# KVHawk `v2.5.0` — `Inkling-2-Mini` Official `LongBench-v2` (`N = 20`) Thinking + CoW Scoreboard

- **Model:** `thinkingmachines/Inkling-2-Mini` | **Max Context:** `256000` tok (`3-bit .kvimage`) | **Thinking Effort:** `0.9` | **Max New Tokens:** `3072`
- **Hardware:** `unknown` (`? GiB`) | **Peak VRAM:** `64.145 GiB` | **Decode p50:** `8.18 tok/s` (`p50 = 2279.5 tok`)

## Headline Accuracy Table

| Arm | Accuracy | Delta vs C1(4) | Delta vs T1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Arm B (`effort=0`, 1-pass)** | `11/20` (`55.0%`) | — | — | 3-bit `.kvimage` single-pass |
| **Arm C1(4) (`effort=0`, 4-cyclic)** | `12/20` (`60.0%`) | `0.00 pp` | — | Zero-decode cyclic ensemble |
| **Arm T1 (`effort=0.9`, 1-pass)** | **`17/20` (`85.0%`)** | `+25.00 pp` (`p=0.0625`) | `0.00 pp` | Native reasoning over 3-bit `.kvimage` |
| **Arm T-CoW (Adaptive Cyclic Thinking)** | `16/20` (`80.0%`) | `+20.00 pp` (`p=0.125`) | `-5.00 pp` (`0/1`, `p=1.0`) | Avg `3.1` branches (`0.0%` EE) |

## Domain Breakdown

| Domain | N | Trunc | Arm B | Arm C1(4) | Arm T1 | Arm T-CoW (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Code Repository Understanding | 4 | 3 | 75.0% | 75.0% | **75.0%** | 75.0% (4) |
| Long In-context Learning | 4 | 1 | 50.0% | 50.0% | **100.0%** | 100.0% (4) |
| Long Structured Data Understanding | 3 | 2 | 33.33% | 66.67% | **100.0%** | 100.0% (3) |
| Long-dialogue History Understanding | 3 | 0 | 33.33% | 33.33% | **66.67%** | 66.67% (3) |
| Multi-Document QA | 3 | 0 | 66.67% | 66.67% | **100.0%** | 66.67% (3) |
| Single-Document QA | 3 | 1 | 66.67% | 66.67% | **66.67%** | 66.67% (3) |
