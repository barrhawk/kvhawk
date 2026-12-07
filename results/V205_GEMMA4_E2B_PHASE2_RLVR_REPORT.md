# KVHawk v2.0.5 Phase 2 Mobile RLVR: Live Intra-Agentic CoW Workflow & Control Proof

- **Model:** `google/gemma-4-E2B-it` (`attn_implementation="sdpa"`, BF16)
- **Phase 1 Base Checkpoint:** `/content/final_lora_sidecar.pt`
- **Phase 2 RLVR Steps:** `160` on-policy Winsorized Dr.GRPO (`G=4`, chunked 262K softcapped log-probs `vocab_chunk_size=256`, `logit_softcap=30.0`, `elapsed=1067.28s`)
- **Frozen `W_K`/`W_V` Invariant:** `109/109` strictly frozen (`grad is None`)

## 1. Before (Phase 1 SFT) vs After (Phase 2 RLVR)

| Metric | Phase 1 SFT (Before) | Phase 2 RLVR (After) | Target / Gate |
| :--- | :---: | :---: | :---: |
| **N=500 Realistic 76%-Idle Natural `<noop>` Rate** | `76.00%` | `76.00%` | `~74–78%` |
| **N=500 Clean-Idle `<noop>` Acc** | `100.00%` | `100.00%` | `100.0%` |
| **N=500 Stale-Drift Recall** | `100.00%` | `100.00%` | `100.0%` (`0%` apathy) |
| **N=500 Idle Blind Fork-Bomb Rate** | `0.00%` | `0.00%` | `0.0%` |
| **N=500 Stream Mean PhysCost Reward** | `+0.3770` | `+0.3778` | Higher is better |
| **Live CoW N=40 Overall Verifier Pass Rate** | `75.00%` | `100.00%` | `>= 95.0%` |
| **Live CoW Code (10 real Python AST+pytest)** | `20.00%` | `100.00%` | `100.0%` |
| **Live CoW Chess (10 real legal-move/tactics)** | `100.00%` | `100.00%` | `100.0%` |
| **Live Diablo 2 (10 real 10Hz reflex + TTS flush)** | `100.00%` | `100.00%` | `100.0%` |
| **Live Voice Whisker (10 real O(1) flip)** | `80.00%` | `100.00%` | `100.0%` |
| **KVMARK SHA-256 Commit Verification** | `100.00%` | `100.00%` | `100.0%` |
| **KVMARK Rogue Tamper Rejection** | `100.00%` | `100.00%` | `100.0%` |
| **Mean CoW Fork Latency** | `44.47 us` | `44.10 us` | `< 100 us` |
| **CoT Pages Evicted via `<compact>`** | `100.0%` | `100.0%` | `100.0%` |
| **Whisker O(1) Flip Speedup vs Cold Prefill** | `403.4x` | `429.4x` | `> 100x` |
| **Phase 1 Zero-Reg: `two_hop_leaf_acc`** | `100.00%` | `100.00%` | `>= 98.0%` |
| **Phase 1 Zero-Reg: `whisker_arm_acc`** | `100.00%` | `100.00%` | `>= 98.0%` |
| **Phase 1 Zero-Reg: `whisker_commit_drop_acc`** | `100.00%` | `75.00%` | `>= 98.0%` |
| **Phase 1 Zero-Reg: `diablo2_reflex_acc`** | `100.00%` | `94.20%` | `>= 98.0%` |
| **G1 Head Sparsity (`REFLEX / CARTRIDGE / PROCEDURAL`)** | `6.7% / 17.0% / 41.9%` | `23.9% / 44.0% / 70.7%` | `REFLEX < 40% < CART < PROC` |

## 2. 100-Tick Continuous Live-Stream O(1) KV Memory Stability Proof

- **Start Live Physical Pages:** `3`
- **End Live Physical Pages (after 100 continuous ticks):** `3` (`delta = 0`, `o1_memory_stable = True`)
- **Peak Live Physical Pages (during 3-branch CoW forks):** `6`
- **Natural `<noop>` Rate:** `76.0%`
- **KVMARK Verified Commits:** `6` (`100.0%`), Rogue Overwrites Blocked: `1`
- **Total CoT Pages Garbage-Collected:** `28`
- **Mean CoW Fork Latency:** `7.60 us`
