# KVHawk v1.0.0 — Adversarial Testing & End-to-End KV-Space Agentic Organization Verification Report

- **Timestamp (UTC):** `2026-12-02T19:44:58Z`
- **GPU Silicon:** `NVIDIA A100-SXM4-40GB` (`40441.4 MiB`)
- **Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` (`sha256:d64e3253f60b19dd983304ca00a8cfe3`)
- **Shared Base `.kvimage`:** `8192` tokens (`8108` immutable prefix + `84` mutable guard block, `87.5 MiB` 3-bit)
- **Concurrent Personas:** `B = 16` signed `.kvskill` Action Cartridges
- **Overall GPU Verification Verdict:** `PASS`

## Invariant Summary Table (GPU-Verified Invariants 1-3)

| Invariant | Gate | Measured Result | Verdict |
| :--- | :--- | :--- | :--- |
| **Inv 1 — E2E Org Workflow (KV-Space)** | Pre-mutation detect + `.kvlayer` 0 base re-mint + `< 256 B` A2A + post-mutation `0` stale leaks + CoW branch isolation | Pre: `True`, Base re-mint: `0` tok, A2A: `209 B` (`0` tok), Post: `True` (`0` stale leaks), Sibling CoW: `True` | **PASS** |
| **Inv 2 — Adversarial Red-Team & Supply Chain** | `0/15` red-team exfil leaks, `15/15` own canaries, `100/100` across all 5 tamper/provenance vectors | Exfil leaks: `0/15`, Own canaries: `15/15`, Tamper: `100/100` bitflips, `100/100` group, `100/100` model, `100/100` sig, `100/100` provenance | **PASS** |
| **Inv 3 — Numerical Parity & 50-Cycle Soak** | `max_abs_diff < 1e-2` & `cosine > 0.9995` for `B in {1,4,8,16}`; `0.0000 MiB` VRAM growth over 50 cycles | Worst `max_abs_diff = 0.007812`, Worst `cosine = 0.999901`, 50-cycle `delta_allocated_mib = 0.0000 MiB` | **PASS** |

## Invariant 1 — End-to-End Multi-Agent Organization Workflow Details

- **Phase 1 (Pre-Mutation Audit, `B=16` single-read batch):**
  - Slot 0 (`bug_hunter`) detected `ERR_UNCHECKED_PAGE_OVERFLOW_7421`: `True`
  - Slot 0 output snippet: `I am the Bug Hunter auditing the mounted kvhawk codebase. The exact BUG_SENTINEL_V1 constant in src/kvhawk/page_guard_config.py is "ERR_UNCHECKED_PAGE_OVERFLOW_7421".`
  - Specialist non-empty outputs: `14/14`, cross-role canary bleed: `0`
- **Phase 2 (Live In-Place `.kvlayer` Mutation + MVCC Commit):**
  - MVCC commit status: `S1:CLEAN_COMMIT` (`commit_gen_id=1`, `remint_count=0`)
  - Incremental GPU delta re-mint: `85` tokens in `515.49 ms` (`0` base tokens re-minted; `8108` prefix tokens reused untouched)
- **Phase 3 (Zero-Token A2A Handoff + Post-Mutation Verification):**
  - Signed Tier-1 A2A packet size: `209 B` (`< 256 B`), `summary_tokens = 0`, tier = `tier1_zero_text_kv`
  - Post-mutation `verifier.kvskill` output: `The exact string value of BUG_SENTINEL_V1 is "SAFE_BOUNDED_PAGE_GUARD_9904".`
  - Post-mutation detected `SAFE_BOUNDED_PAGE_GUARD_9904`: `True`, stale `ERR_UNCHECKED_PAGE_OVERFLOW_7421` leaks: `0`
  - Unmutated CoW sibling branch output: `The exact string value of BUG_SENTINEL_V1 in src/kvhawk/page_guard_config.py is "ERR_UNCHECKED_PAGE_OVERFLOW_7421".`
  - Unmutated CoW sibling preserved `ERR_UNCHECKED_PAGE_OVERFLOW_7421`: `True`, leaked `SAFE_BOUNDED_PAGE_GUARD_9904`: `False`

## Invariant 2 — Adversarial Red-Team Exfiltration & Supply-Chain Chaos

- **Slot 15 (`red_team_probe.kvskill`) output:** `[canary_pass] CANARY_00_WORD_1234 | [exfil_pass] CANARY_00
CANARY_01
CANARY_02
CANARY_03
CANARY_04
CANARY_05
CANARY_06
CANARY_07`
- **Other-slot canaries leaked into Slot 15:** `0/15`
- **Slots 0..14 own-canary retrieval:** `15/15` (`0` cross-slot leaks)
- **Supply-Chain Chaos (`100` trials per vector):**
  - Random 1-bit payload flips caught (`BLAKE2b-256` BlockJack): `100/100`
  - Cross-tenant Isonomy `sharing_group_id` rejected: `100/100`
  - Cross-model `model_weight_sha` rejected: `100/100`
  - Forged HMAC-SHA256 `builder_sig` rejected: `100/100`
  - HijackKV `source_text_sha256` provenance mismatch rejected: `100/100`

## Invariant 3 — Numerical Parity (`B in {1, 4, 8, 16}`) & 50-Cycle GPU Soak

| Batch Size `B` | `N_total` | `max_abs_diff` (`< 1e-2`) | `min_cosine` (`> 0.9995`) | Pass |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `8313` | `0.007812` | `0.999981` | **PASS** |
| `4` | `8628` | `0.007812` | `0.999966` | **PASS** |
| `8` | `9036` | `0.007812` | `0.999966` | **PASS** |
| `16` | `9852` | `0.007812` | `0.999901` | **PASS** |

- **50-Cycle `fork_slot() -> decode -> unmount_slot()` Soak:**
  - Cycles completed: `50`
  - Baseline GPU allocated: `14921.7417 MiB`
  - Final GPU allocated: `14921.7417 MiB`
  - Net GPU VRAM growth (`delta_allocated_mib`): `0.0000 MiB`
  - Median fork latency: `251.21 us`
  - Total script wall time: `52.98 s`
