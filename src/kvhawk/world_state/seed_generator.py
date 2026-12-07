"""Deterministic stratified Phase 0 dataset generator for KVHawk v2.0.

STRICT ZERO_TORCH_OK: Pure Python stdlib only.

Generates exact 40% clean-idle <noop> / 22% stale-drift <ground> + 2-hop
<leaf_00>..<leaf_63> pointer navigation / 20% verified <spawn> CoW branch /
18% ready <compact> rows stratified across Code (code_v1), Chess (chess_v1),
and Diablo 2 Reflex (d2_v1, including <act:...><speak>...</speak><text>...</text>).
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

PHASE0_DOMAINS: tuple[str, ...] = ("code_v1", "chess_v1", "d2_v1")

# Exact target stratification ratios (sum == 1.00)
PHASE0_STRATA: dict[str, float] = {
    "clean_idle_noop": 0.40,
    "stale_drift_ground": 0.22,
    "verified_spawn_cow": 0.20,
    "ready_compact": 0.18,
}

_CODE_FILES = (
    "src/kvhawk/world_state/paged_runtime.py",
    "src/kvhawk/world_state/gated_attention.py",
    "src/kvhawk/insoftmax_mmu.py",
    "src/kvhawk/kvmark_isonomy.py",
    "src/kvhawk/range_stripe_transfer.py",
    "src/kvhawk/cache_reforge.py",
    "src/kvhawk/carrier_kv_and_det.py",
)

_CHESS_FENS = (
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "r2q1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 b - - 4 9",
    "4rrk1/pp3ppp/2p5/3p4/3P4/2P1PN2/PP3PPP/R4RK1 w - - 0 18",
)

_D2_ACTS = (
    "<act:drink_rejuv>",
    "<act:teleport(412,288)>",
    "<act:cast_static_field>",
    "<act:cast_blizzard(510,320)>",
    "<act:dodge_left>",
)


def _exact_stratum_counts(num_samples: int) -> dict[str, int]:
    """Allocate integer counts matching PHASE0_STRATA with exact sum == num_samples."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    raw = {k: num_samples * ratio for k, ratio in PHASE0_STRATA.items()}
    counts = {k: int(v) for k, v in raw.items()}
    remainder = num_samples - sum(counts.values())
    if remainder > 0:
        # Largest remainder method (Hamilton) for exact proportionality
        order = sorted(
            PHASE0_STRATA.keys(),
            key=lambda k: (raw[k] - counts[k], PHASE0_STRATA[k]),
            reverse=True,
        )
        for k in order[:remainder]:
            counts[k] += 1
    return counts


def _make_leaf_pointer(idx: int) -> str:
    return f"<leaf_{idx:02d}>"


def _build_row(
    sample_idx: int,
    stratum: str,
    domain: str,
    rng: random.Random,
) -> dict[str, Any]:
    tick_id = rng.randint(1000, 999_999)
    hop0 = rng.randint(0, 63)
    hop1 = rng.randint(0, 63)
    p0 = _make_leaf_pointer(hop0)
    p1 = _make_leaf_pointer(hop1)

    if domain == "code_v1":
        target_file = rng.choice(_CODE_FILES)
        git_sha = f"{rng.getrandbits(32):08x}"
        env_ctx = f"repo=kvhawk file={target_file} head={git_sha}"
    elif domain == "chess_v1":
        fen = rng.choice(_CHESS_FENS)
        clock_ms = rng.randint(1500, 180000)
        env_ctx = f"board_fen={fen} clock_ms={clock_ms}"
    else:
        hp_pct = rng.randint(12, 100)
        mana_pct = rng.randint(15, 100)
        frame_hz = rng.choice((5, 8, 10))
        env_ctx = f"zone=chaos_sanctuary hp={hp_pct}% mana={mana_pct}% hz={frame_hz}"

    if stratum == "clean_idle_noop":
        prompt = (
            f"<zone0:os_v2><zone1:{domain}><tick id={tick_id} drift=0> "
            f"{env_ctx} </tick>"
        )
        completion = "<noop>"
        world_drifted = False
        prereq_verified = False
        compact_ready = False
        info_gain = 0.0
        cot_eviction_ratio = 0.0
        pointer_hops: list[str] = []
        reflex_preempt = False

    elif stratum == "stale_drift_ground":
        prompt = (
            f"<zone0:os_v2><zone1:{domain}><tick id={tick_id} drift=1> "
            f"{env_ctx} state_stale=true </tick>"
        )
        if domain == "d2_v1":
            act = rng.choice(_D2_ACTS)
            completion = (
                f"{act}<ground>{p0}{p1}</ground>"
                f"<speak>Boss aura shifted, pulling tactical slab.</speak>"
                f"<text>Grounded {p0}->{p1} after reflex preempt.</text>"
            )
            reflex_preempt = True
        else:
            completion = f"<ground>{p0}{p1}</ground>"
            reflex_preempt = False
        world_drifted = True
        prereq_verified = False
        compact_ready = False
        info_gain = round(rng.uniform(0.65, 1.0), 4)
        cot_eviction_ratio = 0.0
        pointer_hops = [p0, p1]

    elif stratum == "verified_spawn_cow":
        prompt = (
            f"<zone0:os_v2><zone1:{domain}><tick id={tick_id} drift=0> "
            f"{env_ctx} prereq_verified=true branches_active={rng.randint(0, 2)} </tick>"
        )
        branch_tag = f"cow_b{rng.randint(1, 3)}"
        if domain == "d2_v1":
            act = rng.choice(_D2_ACTS)
            completion = (
                f"{act}<spawn branch={branch_tag} ptr={p0}{p1}/>"
                f"<speak>Splitting kite trajectory.</speak>"
                f"<text>Spawned verified CoW branch {branch_tag}.</text>"
            )
            reflex_preempt = True
        else:
            completion = f"<spawn branch={branch_tag} ptr={p0}{p1}/>"
            reflex_preempt = False
        world_drifted = False
        prereq_verified = True
        compact_ready = False
        info_gain = 0.0
        cot_eviction_ratio = 0.0
        pointer_hops = [p0, p1]

    else:  # ready_compact
        cot_pages = rng.randint(4, 24)
        evict_ratio = round(rng.uniform(0.70, 0.96), 4)
        prompt = (
            f"<zone0:os_v2><zone1:{domain}><tick id={tick_id} drift=0> "
            f"{env_ctx} compact_ready=true cot_pages={cot_pages} kvmark=ok </tick>"
        )
        if domain == "d2_v1":
            act = rng.choice(_D2_ACTS)
            completion = (
                f"{act}<compact fold=trunk evict_cot={cot_pages}/>"
                f"<speak>Cleared combat scratch.</speak>"
                f"<text>Folded {cot_pages} CoT pages into trunk.</text>"
            )
            reflex_preempt = True
        else:
            completion = f"<compact fold=trunk evict_cot={cot_pages}/>"
            reflex_preempt = False
        world_drifted = False
        prereq_verified = True
        compact_ready = True
        info_gain = 0.0
        cot_eviction_ratio = evict_ratio
        pointer_hops = []

    action_map = {
        "clean_idle_noop": "<noop>",
        "stale_drift_ground": "<ground>",
        "verified_spawn_cow": "<spawn>",
        "ready_compact": "<compact>",
    }

    return {
        "id": sample_idx,
        "domain": domain,
        "stratum": stratum,
        "action": action_map[stratum],
        "prompt": prompt,
        "completion": completion,
        "world_drifted": world_drifted,
        "prereq_verified": prereq_verified,
        "compact_ready": compact_ready,
        "info_gain": info_gain,
        "cot_eviction_ratio": cot_eviction_ratio,
        "pointer_hops": pointer_hops,
        "reflex_preempt": reflex_preempt,
    }


def generate_stratified_phase0_dataset(
    output_path: str | Path,
    num_samples: int = 50000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate the stratified Phase 0 JSONL dataset deterministically.

    Exact split:
      - 40% clean-idle <noop>
      - 22% stale-drift <ground> + 2-hop <leaf_00>..<leaf_63>
      - 20% verified <spawn> CoW
      - 18% ready <compact>
    Stratified across code_v1, chess_v1, and d2_v1 (with dual-channel reflex
    <act:...><speak>...</speak><text>...</text> payloads).
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    counts = _exact_stratum_counts(num_samples)

    schedule: list[str] = []
    for stratum, count in counts.items():
        schedule.extend([stratum] * count)
    rng.shuffle(schedule)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    domain_counts = {d: 0 for d in PHASE0_DOMAINS}
    stratum_counts = {s: 0 for s in PHASE0_STRATA}
    reflex_count = 0
    hasher = hashlib.sha256()

    with out.open("w", encoding="utf-8") as fh:
        for idx, stratum in enumerate(schedule):
            domain = PHASE0_DOMAINS[idx % len(PHASE0_DOMAINS)]
            row = _build_row(idx, stratum, domain, rng)
            line = json.dumps(row, separators=(",", ":")) + "\n"
            fh.write(line)
            hasher.update(line.encode("utf-8"))
            domain_counts[domain] += 1
            stratum_counts[stratum] += 1
            if row["reflex_preempt"]:
                reflex_count += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "output_path": str(out),
        "num_samples": num_samples,
        "seed": seed,
        "stratum_counts": stratum_counts,
        "stratum_ratios": {k: v / num_samples for k, v in stratum_counts.items()},
        "domain_counts": domain_counts,
        "reflex_preempt_count": reflex_count,
        "elapsed_ms": round(elapsed_ms, 2),
        "sha256": hasher.hexdigest(),
    }
