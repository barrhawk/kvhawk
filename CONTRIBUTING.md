# Contributing to KVHawk

Sharp diffs, hard gates, receipts for claims. That's the whole deal.

## Two tracks

| Track | Install | Needs |
| :-- | :-- | :-- |
| **Pure-CPU Daily Driver** (CLI, MCP, SDK, language packs, docs) | `pip install -e ".[dev]"` | Laptop CPU, no GPU |
| **GPU Research** (`.kvlight`, spokes, `.kvnot` experiments) | `pip install -e ".[gpu]"` | CUDA GPU |

## Hard gates (PR is blocked if any fail)

1. **Zero-PyTorch import purity** on core modules:
   ```bash
   python3 -c "import sys, kvhawk; assert 'torch' not in sys.modules"
   ```
2. **Pure-CPU pytest passes** (`pytest -q` on a machine/env without torch).
3. **Zero secrets, zero local paths** (`/home/<you>`, tokens, API keys, internal hostnames).
4. **Research/benchmark claims ship receipts:** SHA-256 receipts verified with
   `python3 scripts/audit_platos_light_receipts.py`, and **negative results are reported**, not buried.

## Missions

[`docs/INTERN_RESEARCH_PROPOSALS.md`](docs/INTERN_RESEARCH_PROPOSALS.md) lists 33 scoped Small & Big missions across Tracks A-E. Claim one by opening an issue with the `research_proposal` template.

## PR etiquette

- Target `main`; branch from it.
- One focused change per PR; no drive-by reformatting.
- Fill in the PR template, including the verification command and its output.
- Add tests for behavior changes.
