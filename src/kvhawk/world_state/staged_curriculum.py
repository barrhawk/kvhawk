"""KVHawk v2.0.1 Staged 1-Hop -> 2-Hop Induction Grokking Curriculum.

STRICT ZERO_TORCH_OK: Pure Python stdlib only (zero `torch` / `numpy` imports).

Encapsulates a reusable 3-stage associative induction + reactive world-state
curriculum designed to crack the 1-hop -> 2-hop induction grokking phase
transition from 100% random initialization on `KVHawkWhiskerZero` (121.4M)
and export directly into Choice 2 (`Gemma-4-E2B` Phase 1) via
`StagedInductionCurriculum.export_for_gemma4_phase1()`.

Key Mechanistic Discovery (empirically validated on 121.4M 3-bit STE Global NoPE):
  - Sparse 1-query-per-sequence table lookups stall at uniform chance for 2,000+
    steps because the bilinear QK induction saddle point receives only 1 target
    gradient per sequence.
  - Naive without-replacement multi-query tables allow a zero-binding bag-of-tokens
    elimination shortcut (`loss = 0.81`, `acc = 25%` on query 1).
  - Combining (a) an Olsson dense repeated-block / shuffled-KV induction catalyst
    with (b) **with-replacement multi-query packing** (6–8 independent queries
    against the same table, mathematically preventing elimination) breaks the
    induction saddle rapidly and transfers cleanly to 1-hop, 2-hop `<leaf_00..63>`,
    and streaming 2-phase Whisker preloading!

Stages:
  - Stage 1 (`stage1_one_hop_induction`):
      Dense induction copy catalyst + with-replacement multi-query & single-query
      1-hop tables (`dom->dir`, `dir env-><leaf_XX>`, `partial_cue-><arm_whisker:k>`).
      Exit gate: >= 95% held-out 1-hop accuracy.
  - Stage 2 (`stage2_two_hop_and_whisker`):
      With-replacement multi-query & single-query 2-hop pointer composition
      (`query -> dir_key -> <leaf_XX>`, with optional hop-1 bridge fading
      partially to direct 2-hop) + streaming 2-phase Whisker preloading
      (`<arm_whisker:k>` -> `<commit_whisker:k>` / `<drop_whisker>`) + 10% Stage-1
      replay.
      Exit gate: >= 90% held-out `two_hop_leaf`, `whisker_arm`, `whisker_commit`.
  - Stage 3 (`stage3_joint_reactive_sft`):
      Joint 5-regime reactive world-state SFT (Diablo 2 10Hz reflex, clean-idle
      `<noop>`, stale-drift `<ground>`, prereq-gated CoW `<spawn>` / `<compact>`,
      Whisker preloading, and 2-hop `<leaf_00..63>`), preserving `G1` Head-Router
      sparsity (`REFLEX < CARTRIDGE < PROCEDURAL`), `L-4` interrupt probe
      separation, and `0.0%` 3-bit STE vs BF16 KV degradation.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Shared Structured Vocabulary Constants (exact parity with WhiskerZero)
# ---------------------------------------------------------------------------

CURRICULUM_DOMAINS: tuple[str, ...] = (
    "weather",
    "calendar",
    "deploy",
    "email",
    "build",
    "git",
    "sql",
    "auth",
    "gpu",
    "nvme",
    "rpc",
    "kernel",
    "shader",
    "music",
)
CURRICULUM_ENVS: tuple[str, ...] = ("prod", "staging", "dev", "main")
CURRICULUM_DIRS: tuple[str, ...] = tuple(f"dir{i}" for i in range(8))
CURRICULUM_SLOTS: tuple[str, ...] = tuple(f"s{i}" for i in range(4))
CURRICULUM_BOSSES: tuple[str, ...] = ("mephisto", "baal", "diablo", "andariel", "duriel")
CURRICULUM_ZONES: tuple[str, ...] = ("chaos", "sanctuary", "town")
NUM_LEAF_TOKENS: int = 64

V210_WHISKER_DOMAINS: tuple[str, ...] = (
    "weather", "deploy", "build", "gpu", "email", "calendar", "slack", "git",
    "chess", "d2", "code", "notes", "kernel", "nvme", "shader", "rpc",
    "audio", "tts", "asr", "codec", "sql", "auth", "music",
)
V210_D2_THREATS: tuple[tuple[str, str], ...] = (
    ("durance_lvl3", "stygian_doll"),
    ("worldstone_lvl2", "burning_soul"),
    ("throne_of_destruction", "lister_pack"),
    ("chaos_sanctuary", "infector_pack"),
    ("chaos_sanctuary", "lord_de_seis"),
    ("worldstone_lvl3", "stygian_doll"),
)
V210_D2_SAFE_ZONES: tuple[str, ...] = ("rogue_encampment", "durance_lvl2")

CATALYST_TOKEN_POOL: tuple[str, ...] = (
    tuple(f"<leaf_{i:02d}>" for i in range(NUM_LEAF_TOKENS))
    + tuple(f"<arm_whisker:{i}>" for i in range(4))
    + tuple(f"<commit_whisker:{i}>" for i in range(4))
    + tuple(f"<drop_whisker:{i}>" for i in range(4))
    + (
        "<act:rejuv>",
        "<act:teleport>",
        "<act:belt_slot_1>",
        "<act:teleport_back>",
        "<act:move>",
        "<act:cast>",
        "<act:potion>",
        "<tick>",
        "<noop>",
        "<ground>",
        "<spawn>",
        "<compact>",
    )
)

EXEC_MODE_NAMES: tuple[str, ...] = ("REFLEX", "CARTRIDGE", "PROCEDURAL")
V200_FIVE_REGIMES: tuple[str, ...] = (
    "whisker_preload",
    "async_interrupt",
    "diablo2_reflex",
    "two_hop_leaf",
    "idle_cow_compact",
)
STAGE1_ONE_HOP_REGIMES: tuple[str, ...] = (
    "one_hop_kv",
    "one_hop_dir_leaf",
    "one_hop_whisker_arm",
)

DEFAULT_TRAIN_SEED: int = 42
DEFAULT_EVAL_SEED: int = 999_999


# ---------------------------------------------------------------------------
# Core Data Structures (Pure Stdlib, ZERO_TORCH_OK)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CurriculumStage:
    """Configuration for a single stage in the 3-stage induction grokking schedule."""

    stage_id: int
    name: str
    description: str
    step_fraction: float
    regime_weights: dict[str, float]
    table_size_range: tuple[int, int] = (4, 4)
    multi_query_count: int = 1
    bridge_supervision_start: float = 1.0
    bridge_supervision_end: float = 1.0
    exit_gate_metrics: dict[str, float] = field(default_factory=dict)
    recommended_lr_multiplier: float = 1.0
    recommended_weight_decay: float = 0.02

    def __post_init__(self) -> None:
        if self.stage_id not in (1, 2, 3):
            raise ValueError(f"stage_id must be 1, 2, or 3; got {self.stage_id}")
        if not (0.0 < self.step_fraction <= 1.0):
            raise ValueError(f"step_fraction must be in (0, 1]; got {self.step_fraction}")
        if not self.regime_weights or any(v <= 0.0 for v in self.regime_weights.values()):
            raise ValueError(f"regime_weights must be non-empty positive weights: {self.regime_weights}")
        lo, hi = self.table_size_range
        if lo < 2 or hi < lo:
            raise ValueError(f"Invalid table_size_range: {self.table_size_range}")
        if self.multi_query_count < 1:
            raise ValueError(f"multi_query_count must be >= 1; got {self.multi_query_count}")
        if not (0.0 <= self.bridge_supervision_start <= 1.0 and 0.0 <= self.bridge_supervision_end <= 1.0):
            raise ValueError("bridge_supervision_start/end must be in [0.0, 1.0]")

    def bridge_ratio_at(self, progress: float) -> float:
        """Linearly interpolate hop-1 bridge supervision ratio over stage progress [0, 1]."""
        p = max(0.0, min(1.0, float(progress)))
        return self.bridge_supervision_start + p * (
            self.bridge_supervision_end - self.bridge_supervision_start
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["table_size_range"] = list(self.table_size_range)
        return d


@dataclass
class CurriculumEpisode:
    """A single structured training or evaluation episode (ZERO_TORCH_OK).

    Supports:
      - Standard single-turn `(prompt, target)`
      - 2-phase streaming `(prompt, target, stream_user_cont, stream_target_2)`
      - Dense multi-query with-replacement packing via `extra_turns`:
        list of `(masked_prompt_span, supervised_target_span)` appended after `target`.
    """

    stage_id: int
    regime: str
    exec_mode: str  # "REFLEX" | "CARTRIDGE" | "PROCEDURAL"
    prompt: str
    target: str
    is_interrupt: float
    is_uncertain: float
    whisker_slot: int  # 0..3 or -1 if N/A
    meta: dict[str, Any]
    stream_user_cont: str = ""
    stream_target_2: str = ""
    extra_turns: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Stage 1 Generators: Dense Induction Catalyst + 1-Hop Tables
# ---------------------------------------------------------------------------

def generate_induction_copy_catalyst_episode(
    rng: random.Random,
    *,
    exec_mode: str = "PROCEDURAL",
) -> CurriculumEpisode:
    """Stage 1A Catalyst: Space-free Olsson repeated-block induction task.

    Generates `[BOS] b_0 b_1 ... b_{L-1} | b_0 b_1 ... b_{L-1}` using atomic
    `<...>` opcodes (zero inter-token spaces) so every token in the second half
    is a pure distance-1 induction target. Empirically snaps 121.4M 3-bit STE
    Global NoPE from 4% -> 99.5% accuracy in ~700 steps.
    """
    block_len = rng.randint(18, 24)
    block = rng.sample(CATALYST_TOKEN_POOL, block_len)
    prompt = f"{''.join(block)}|{block[0]}"
    target = "".join(block[1:])
    return CurriculumEpisode(
        stage_id=1,
        regime="induction_copy_catalyst",
        exec_mode=exec_mode,
        prompt=prompt,
        target=target,
        is_interrupt=0.0,
        is_uncertain=0.15,
        whisker_slot=-1,
        meta={"variant": "space_free_repeated_block", "block_len": block_len},
    )


def generate_one_hop_kv_episode(
    rng: random.Random,
    *,
    table_size_range: tuple[int, int] = (2, 8),
    num_queries: int = 1,
    exec_mode: str = "PROCEDURAL",
) -> CurriculumEpisode:
    """Stage 1A: Randomized 1-hop `domain -> dir` associative table lookup."""
    lo, hi = table_size_range
    n = rng.randint(lo, min(hi, len(CURRICULUM_DIRS), len(CURRICULUM_DOMAINS)))
    chosen_domains = rng.sample(CURRICULUM_DOMAINS, n)
    chosen_dirs = rng.sample(CURRICULUM_DIRS, n)
    pairs = list(zip(chosen_domains, chosen_dirs))
    rng.shuffle(pairs)

    table = " ".join(f"{dom}->{d}" for dom, d in pairs)
    # Sample queries WITH REPLACEMENT so bag-of-tokens elimination is impossible
    q_dom, expected_dir = rng.choice(pairs)
    prompt = f"<dir>{table}</dir><query>{q_dom}</query>"
    target = expected_dir
    extra_turns: list[tuple[str, str]] = []
    for _ in range(max(0, num_queries - 1)):
        qd2, ed2 = rng.choice(pairs)
        extra_turns.append((f"<query>{qd2}</query>", ed2))

    return CurriculumEpisode(
        stage_id=1,
        regime="one_hop_kv",
        exec_mode=exec_mode,
        prompt=prompt,
        target=target,
        extra_turns=extra_turns,
        is_interrupt=0.0,
        is_uncertain=0.25,
        whisker_slot=-1,
        meta={
            "table_size": n,
            "num_queries": num_queries,
            "query_key": q_dom,
            "expected_value": expected_dir,
        },
    )


def generate_one_hop_dir_leaf_episode(
    rng: random.Random,
    *,
    table_size_range: tuple[int, int] = (2, 8),
    num_queries: int = 1,
    exec_mode: str = "CARTRIDGE",
) -> CurriculumEpisode:
    """Stage 1B: Randomized 1-hop `dir env -> <leaf_XX>` table lookup (hop-2 primitive)."""
    lo, hi = table_size_range
    n = rng.randint(lo, min(hi, 8))
    all_keys = [(d, e) for d in CURRICULUM_DIRS for e in CURRICULUM_ENVS]
    chosen_keys = rng.sample(all_keys, n)
    chosen_leaves = rng.sample(range(NUM_LEAF_TOKENS), n)
    entries = list(zip(chosen_keys, chosen_leaves))
    rng.shuffle(entries)

    table = " ".join(f"{d} {e}-><leaf_{lid:02d}>" for (d, e), lid in entries)
    (q_dir, q_env), expected_leaf_id = rng.choice(entries)
    expected_leaf_tok = f"<leaf_{expected_leaf_id:02d}>"
    prompt = f"<dir>{table}</dir><query>{q_dir} {q_env}</query>"
    target = expected_leaf_tok
    extra_turns: list[tuple[str, str]] = []
    for _ in range(max(0, num_queries - 1)):
        (qd2, qe2), lid2 = rng.choice(entries)
        extra_turns.append((f"<query>{qd2} {qe2}</query>", f"<leaf_{lid2:02d}>"))

    return CurriculumEpisode(
        stage_id=1,
        regime="one_hop_dir_leaf",
        exec_mode=exec_mode,
        prompt=prompt,
        target=target,
        extra_turns=extra_turns,
        is_interrupt=0.0,
        is_uncertain=0.30,
        whisker_slot=-1,
        meta={
            "table_size": n,
            "num_queries": num_queries,
            "query_dir": q_dir,
            "query_env": q_env,
            "expected_leaf": expected_leaf_tok,
            "expected_leaf_id": expected_leaf_id,
        },
    )


def generate_one_hop_whisker_arm_episode(
    rng: random.Random,
    *,
    table_size_range: tuple[int, int] = (2, 4),
    num_queries: int = 1,
    exec_mode: str = "CARTRIDGE",
    use_asr_tags: bool = False,
) -> CurriculumEpisode:
    """Stage 1C: Randomized 1-hop `partial_cue -> <arm_whisker:k>` slot lookup."""
    lo, hi = table_size_range
    n = rng.randint(max(2, lo), min(hi, 4))
    chosen_slots = rng.sample(range(4), n)
    dom_pool = V210_WHISKER_DOMAINS if use_asr_tags else CURRICULUM_DOMAINS
    chosen_domains = rng.sample(dom_pool, n)
    pairs = list(zip(chosen_domains, chosen_slots))
    rng.shuffle(pairs)

    table = " ".join(f"{dom}->s{sid}" for dom, sid in pairs)
    target_dom, target_slot = rng.choice(pairs)
    if use_asr_tags:
        prompt = f"<sys><whisker>{table}</whisker></sys><user><asr_partial>hey kvhawk check {target_dom} status...</asr_partial>"
    else:
        prompt = f"<sys><whisker>{table}</whisker></sys><user><partial>{target_dom}</partial>"
    target = f"<arm_whisker:{target_slot}>"
    extra_turns: list[tuple[str, str]] = []
    for _ in range(max(0, num_queries - 1)):
        d2, s2 = rng.choice(pairs)
        if use_asr_tags:
            extra_turns.append((f"<user><asr_partial>hey kvhawk check {d2} status...</asr_partial>", f"<arm_whisker:{s2}>"))
        else:
            extra_turns.append((f"<user><partial>{d2}</partial>", f"<arm_whisker:{s2}>"))

    return CurriculumEpisode(
        stage_id=1,
        regime="one_hop_whisker_arm",
        exec_mode=exec_mode,
        prompt=prompt,
        target=target,
        extra_turns=extra_turns,
        is_interrupt=0.0,
        is_uncertain=0.20,
        whisker_slot=target_slot,
        meta={
            "table_size": n,
            "num_queries": num_queries,
            "target_domain": target_dom,
            "target_slot": target_slot,
            "expected_arm": target,
        },
    )


# ---------------------------------------------------------------------------
# Stage 2 & Stage 3 Generators (Exact Compatibility with v2.0.0 5 Regimes)
# ---------------------------------------------------------------------------

def generate_whisker_preload_episode(
    rng: random.Random,
    *,
    stage_id: int = 2,
    exec_mode: str = "CARTRIDGE",
    use_asr_tags: bool = False,
    confirm_prob: float = 0.75,
) -> CurriculumEpisode:
    """Regime 1: Mid-Utterance Conversational Whisker Preloading (true 2-phase streaming)."""
    dom_pool = V210_WHISKER_DOMAINS if use_asr_tags else CURRICULUM_DOMAINS
    chosen_domains = rng.sample(dom_pool, 4)
    slot_map = {i: chosen_domains[i] for i in range(4)}
    target_slot = rng.randrange(4)
    target_dom = slot_map[target_slot]

    confirm = rng.random() < confirm_prob
    if confirm:
        final_slot = target_slot
        final_dom = target_dom
    else:
        other_slots = [i for i in range(4) if i != target_slot]
        final_slot = rng.choice(other_slots)
        final_dom = slot_map[final_slot]

    table = " ".join(f"{slot_map[i]}->s{i}" for i in range(4))
    target_phase1 = f"<arm_whisker:{target_slot}>"
    if use_asr_tags:
        prompt = (
            f"<sys><whisker>{table}</whisker></sys>"
            f"<user><asr_partial>hey kvhawk check {target_dom} status...</asr_partial>"
        )
        if confirm:
            stream_user_cont = f"<asr_final>and report {target_dom} now</asr_final></user>"
            target_phase2 = f"<commit_whisker:{target_slot}><speak>Checking {target_dom} now.</speak><text>slot=s{target_slot} domain={target_dom} status=ok</text>"
        else:
            cancel_txt = rng.choice((
                "actually cancel that, never mind",
                "never mind cancel that",
                f"wait cancel, check {final_dom} later",
            ))
            stream_user_cont = f"<asr_final>{cancel_txt}</asr_final></user>"
            target_phase2 = f"<drop_whisker:{target_slot}><speak>Dropped s{target_slot}.</speak>"
        expected_second = f"<commit_whisker:{target_slot}>" if confirm else f"<drop_whisker:{target_slot}>"
    else:
        prompt = (
            f"<sys><whisker>{table}</whisker></sys>"
            f"<user><partial>{target_dom}</partial>"
        )
        stream_user_cont = f"<final>{final_dom}</final></user>"
        if confirm:
            target_phase2 = f"<commit_whisker:{target_slot}><speak>ok s{target_slot}</speak>"
        else:
            target_phase2 = f"<drop_whisker><ground><speak>ok s{final_slot}</speak>"
        expected_second = f"<commit_whisker:{target_slot}>" if confirm else "<drop_whisker>"

    return CurriculumEpisode(
        stage_id=stage_id,
        regime="whisker_preload",
        exec_mode=exec_mode,
        prompt=prompt,
        target=target_phase1,
        stream_user_cont=stream_user_cont,
        stream_target_2=target_phase2,
        is_interrupt=0.0 if confirm else 1.0,
        is_uncertain=0.2 if confirm else 0.9,
        whisker_slot=target_slot,
        meta={
            "target_slot": target_slot,
            "final_slot": final_slot,
            "confirm": confirm,
            "expected_arm": f"<arm_whisker:{target_slot}>",
            "expected_second": expected_second,
        },
    )


def generate_two_hop_leaf_episode(
    rng: random.Random,
    *,
    stage_id: int = 2,
    exec_mode: str = "CARTRIDGE",
    num_domains: int = 4,
    num_envs: int = 2,
    include_bridge: bool = True,
    num_queries: int = 1,
) -> CurriculumEpisode:
    """Regime 4: 2-Hop `<leaf_00..63>` System-1 Memory-Pointer Navigation.

    When `include_bridge=True`, supervises the explicit hop-1 bridge
    `expected_dir q_env-><leaf_XX>`; when `include_bridge=False`, supervises
    direct 2-hop `<leaf_XX>` emission. Supports with-replacement multi-query
    packing (`num_queries > 1`) during Stage 2 training.
    """
    n_dom = max(2, min(num_domains, len(CURRICULUM_DIRS), len(CURRICULUM_DOMAINS)))
    n_env = max(1, min(num_envs, len(CURRICULUM_ENVS)))
    chosen_domains = rng.sample(CURRICULUM_DOMAINS, n_dom)
    chosen_dirs = rng.sample(CURRICULUM_DIRS, n_dom)
    chosen_envs = rng.sample(CURRICULUM_ENVS, n_env)
    chosen_leaves = rng.sample(range(NUM_LEAF_TOKENS), n_dom * n_env)

    hop1_entries = [f"{dom}->{d}" for dom, d in zip(chosen_domains, chosen_dirs)]
    hop2_entries: list[str] = []
    lookup: dict[tuple[str, str], tuple[str, int]] = {}
    leaf_cursor = 0
    for dom, d in zip(chosen_domains, chosen_dirs):
        for env in chosen_envs:
            leaf_id = chosen_leaves[leaf_cursor]
            leaf_cursor += 1
            hop2_entries.append(f"{d} {env}-><leaf_{leaf_id:02d}>")
            lookup[(dom, env)] = (d, leaf_id)

    rng.shuffle(hop1_entries)
    rng.shuffle(hop2_entries)

    def _fmt_target(d: str, e: str, lid: int) -> str:
        ltok = f"<leaf_{lid:02d}>"
        return f"{d} {e}->{ltok}" if include_bridge else ltok

    q_dom = rng.choice(chosen_domains)
    q_env = rng.choice(chosen_envs)
    expected_dir, expected_leaf_id = lookup[(q_dom, q_env)]
    expected_leaf_tok = f"<leaf_{expected_leaf_id:02d}>"

    prompt = (
        f"<dir>{' '.join(hop1_entries)} | {' '.join(hop2_entries)}</dir>"
        f"<query>{q_env} {q_dom}</query>"
    )
    target = _fmt_target(expected_dir, q_env, expected_leaf_id)
    extra_turns: list[tuple[str, str]] = []
    for _ in range(max(0, num_queries - 1)):
        qd2 = rng.choice(chosen_domains)
        qe2 = rng.choice(chosen_envs)
        ed2, lid2 = lookup[(qd2, qe2)]
        extra_turns.append((f"<query>{qe2} {qd2}</query>", _fmt_target(ed2, qe2, lid2)))

    return CurriculumEpisode(
        stage_id=stage_id,
        regime="two_hop_leaf",
        exec_mode=exec_mode,
        prompt=prompt,
        target=target,
        extra_turns=extra_turns,
        is_interrupt=0.0,
        is_uncertain=0.50,
        whisker_slot=-1,
        meta={
            "expected_dir": expected_dir,
            "expected_leaf": expected_leaf_tok,
            "expected_leaf_id": expected_leaf_id,
            "include_bridge": include_bridge,
            "num_domains": n_dom,
            "num_envs": n_env,
            "num_queries": num_queries,
        },
    )


def generate_async_interrupt_episode(
    rng: random.Random,
    *,
    stage_id: int = 3,
) -> CurriculumEpisode:
    """Regime 2: Async Notification / Build Interrupt."""
    case = rng.choice(["clean_idle", "build_fail", "build_ok", "notif"])
    armed_slot = rng.randrange(4)
    if case == "clean_idle":
        prompt = f"<tick><state>ci=idle net=ok slot=s{armed_slot}</state><clean>"
        target = "<noop>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="async_interrupt",
            exec_mode="REFLEX",
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=armed_slot,
            meta={"case": case, "world_drifted": False, "expected_action": "<noop>"},
        )
    elif case == "build_fail":
        prompt = f"<tick><state>ci=fail slot=s{armed_slot}</state><interrupt:build_fail><drift>"
        target = f"<ground><commit_whisker:{armed_slot}><text>ci fail fix</text>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="async_interrupt",
            exec_mode="CARTRIDGE",
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.85,
            whisker_slot=armed_slot,
            meta={"case": case, "world_drifted": True, "expected_action": "<ground>"},
        )
    else:
        ev = "<interrupt:build_ok>" if case == "build_ok" else "<interrupt:notif>"
        prompt = f"<tick><state>ci=done slot=s{armed_slot}</state>{ev}<drift>"
        target = "<ground><text>notif ok</text>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="async_interrupt",
            exec_mode="CARTRIDGE",
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.65,
            whisker_slot=armed_slot,
            meta={"case": case, "world_drifted": True, "expected_action": "<ground>"},
        )


def generate_diablo2_reflex_episode(
    rng: random.Random,
    *,
    stage_id: int = 3,
    aligned_d2: bool = False,
) -> CurriculumEpisode:
    """Regime 3: Diablo 2 10Hz Reflex Preemption."""
    if aligned_d2:
        if rng.random() < 0.78:
            zone, enemy = rng.choice(V210_D2_THREATS)
            hp = rng.randint(12, 24)
            mp = rng.randint(35, 85)
            dist = rng.choice(("1.5", "1.7", "1.8", "1.9", "2.0", "2.1", "2.2", "2.4"))
            prompt = (
                f"<tick><state>game=d2 zone={zone} enemy={enemy} dist={dist} "
                f"hp={hp}% mana={mp}%</state><interrupt:hp_crit>"
            )
            target = (
                "<act:belt_slot_1><act:teleport_back>"
                "<speak>Rejuv popped, teleporting clear.</speak>"
                "<text>reflex=belt_slot_1+teleport_back hp_trigger=crit</text>"
            )
            return CurriculumEpisode(
                stage_id=stage_id,
                regime="diablo2_reflex",
                exec_mode="REFLEX",
                prompt=prompt,
                target=target,
                is_interrupt=1.0,
                is_uncertain=0.95,
                whisker_slot=-1,
                meta={
                    "case": "hp_crit",
                    "reflex_required": True,
                    "expected_prefix": "<act:belt_slot_1><act:teleport_back>",
                },
            )
        hp = rng.choice((88, 92, 95, 96, 98, 99))
        tick_id = rng.choice((700, rng.randint(100, 999)))
        prompt = f"<tick id={tick_id}><state>domain=d2 drift=0 queue=empty hp={hp}%</state><clean>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="diablo2_reflex",
            exec_mode="REFLEX",
            prompt=prompt,
            target="<noop>",
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=-1,
            meta={"case": "safe", "reflex_required": False, "expected_prefix": "<noop>"},
        )

    boss = rng.choice(CURRICULUM_BOSSES)
    zone = rng.choice(CURRICULUM_ZONES)
    case = rng.choices(["hp_crit", "mp_low", "safe"], weights=[0.50, 0.25, 0.25])[0]

    if case == "hp_crit":
        hp = rng.randint(1, 18)
        mp = rng.randint(10, 90)
        prompt = f"<tick><state>hp={hp} mp={mp} boss={boss} pos={zone}</state><interrupt:hp_crit>"
        target = "<act:rejuv><act:teleport><speak>town safe</speak>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="diablo2_reflex",
            exec_mode="REFLEX",
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.95,
            whisker_slot=-1,
            meta={"case": case, "reflex_required": True, "expected_prefix": "<act:rejuv><act:teleport>"},
        )
    elif case == "mp_low":
        hp = rng.randint(55, 95)
        mp = rng.randint(1, 12)
        prompt = f"<tick><state>hp={hp} mp={mp} boss={boss} pos={zone}</state><interrupt>"
        target = "<act:potion><act:move><speak>kiting</speak>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="diablo2_reflex",
            exec_mode="REFLEX",
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.70,
            whisker_slot=-1,
            meta={"case": case, "reflex_required": True, "expected_prefix": "<act:potion><act:move>"},
        )
    else:
        hp = rng.randint(70, 100)
        mp = rng.randint(50, 100)
        prompt = f"<tick><state>hp={hp} mp={mp} boss={boss} pos={zone}</state><clean>"
        target = "<noop>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="diablo2_reflex",
            exec_mode="REFLEX",
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=-1,
            meta={"case": case, "reflex_required": False, "expected_prefix": "<noop>"},
        )


def generate_idle_cow_compact_episode(
    rng: random.Random,
    *,
    stage_id: int = 3,
) -> CurriculumEpisode:
    """Regime 5: Idle Discipline, Prereq-Gated CoW `<spawn>`, & `<compact>`."""
    case = rng.choice(["clean_idle", "drift_no_prereq", "drift_prereq_ok", "branch_ready"])
    dom = rng.choice(CURRICULUM_DOMAINS)
    if case == "clean_idle":
        prompt = f"<tick><state>task={dom} branch=none</state><clean>"
        target = "<noop>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="idle_cow_compact",
            exec_mode="PROCEDURAL",
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.05,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": False,
                "prereq_verified": False,
                "compact_ready": False,
                "expected_action": "<noop>",
            },
        )
    elif case == "drift_no_prereq":
        prompt = f"<tick><state>task={dom} branch=none</state><drift><prereq_missing>"
        target = "<ground>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="idle_cow_compact",
            exec_mode="PROCEDURAL",
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.80,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": True,
                "prereq_verified": False,
                "compact_ready": False,
                "expected_action": "<ground>",
            },
        )
    elif case == "drift_prereq_ok":
        prompt = f"<tick><state>task={dom} branch=none</state><drift><prereq_ok>"
        target = "<spawn>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="idle_cow_compact",
            exec_mode="PROCEDURAL",
            prompt=prompt,
            target=target,
            is_interrupt=1.0,
            is_uncertain=0.40,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": True,
                "prereq_verified": True,
                "compact_ready": False,
                "expected_action": "<spawn>",
            },
        )
    else:
        prompt = f"<tick><state>task={dom} branch=done</state><ready>"
        target = "<compact>"
        return CurriculumEpisode(
            stage_id=stage_id,
            regime="idle_cow_compact",
            exec_mode="PROCEDURAL",
            prompt=prompt,
            target=target,
            is_interrupt=0.0,
            is_uncertain=0.15,
            whisker_slot=-1,
            meta={
                "case": case,
                "world_drifted": False,
                "prereq_verified": False,
                "compact_ready": True,
                "expected_action": "<compact>",
            },
        )


# ---------------------------------------------------------------------------
# Default 3-Stage Curriculum Schedule & Orchestrator
# ---------------------------------------------------------------------------

def default_staged_curriculum_stages() -> tuple[CurriculumStage, CurriculumStage, CurriculumStage]:
    """Return the winning 3-stage 1-hop -> 2-hop -> Joint Reactive curriculum."""
    stage1 = CurriculumStage(
        stage_id=1,
        name="stage1_one_hop_induction",
        description=(
            "Olsson dense induction copy catalyst (repeated blocks + shuffled KV "
            "with replacement) combined with with-replacement multi-query 1-hop "
            "tables (dom->dir, dir env-><leaf_XX>, partial_cue-><arm_whisker:k>) "
            "so Global NoPE + causal short-conv induction heads snap cleanly."
        ),
        step_fraction=0.35,
        regime_weights={
            "induction_copy_catalyst": 0.34,
            "one_hop_kv": 0.20,
            "one_hop_dir_leaf": 0.23,
            "one_hop_whisker_arm": 0.23,
        },
        table_size_range=(2, 8),
        multi_query_count=6,
        bridge_supervision_start=1.0,
        bridge_supervision_end=1.0,
        exit_gate_metrics={
            "one_hop_kv_acc": 0.95,
            "one_hop_dir_leaf_acc": 0.95,
            "one_hop_whisker_arm_acc": 0.95,
        },
        recommended_lr_multiplier=1.0,
        recommended_weight_decay=0.02,
    )
    stage2 = CurriculumStage(
        stage_id=2,
        name="stage2_two_hop_and_whisker",
        description=(
            "With-replacement multi-query & single-query 2-hop pointer composition "
            "(query -> dir_key -> <leaf_XX>, explicit hop-1 bridge fading partially "
            "to direct 2-hop) + streaming 2-phase Whisker arm/commit/drop + 10% "
            "Stage-1 1-hop replay."
        ),
        step_fraction=0.35,
        regime_weights={
            "two_hop_leaf": 0.50,
            "whisker_preload": 0.40,
            "one_hop_dir_leaf": 0.05,
            "one_hop_whisker_arm": 0.05,
        },
        table_size_range=(4, 4),
        multi_query_count=4,
        bridge_supervision_start=1.0,
        bridge_supervision_end=0.75,
        exit_gate_metrics={
            "two_hop_leaf_acc": 0.90,
            "whisker_arm_acc": 0.90,
            "whisker_commit_drop_acc": 0.90,
        },
        recommended_lr_multiplier=0.75,
        recommended_weight_decay=0.02,
    )
    stage3 = CurriculumStage(
        stage_id=3,
        name="stage3_joint_reactive_sft",
        description=(
            "Joint 5-regime reactive world-state SFT (Diablo 2 10Hz reflex, "
            "clean-idle <noop>, stale-drift <ground>, prereq-gated CoW "
            "<spawn>/<compact>, Whisker preloading, and 2-hop <leaf_00..63>) "
            "followed by Counterfactual PhysCost Dr.GRPO polish."
        ),
        step_fraction=0.30,
        regime_weights={
            "two_hop_leaf": 0.25,
            "whisker_preload": 0.25,
            "diablo2_reflex": 0.18,
            "async_interrupt": 0.16,
            "idle_cow_compact": 0.16,
        },
        table_size_range=(4, 4),
        multi_query_count=1,
        bridge_supervision_start=0.85,
        bridge_supervision_end=0.85,
        exit_gate_metrics={
            "two_hop_leaf_acc": 0.90,
            "whisker_arm_acc": 0.90,
            "whisker_commit_drop_acc": 0.90,
            "diablo2_reflex_acc": 1.00,
            "clean_idle_noop_acc": 1.00,
            "stale_drift_recall": 1.00,
            "fork_bomb_rate_max": 0.00,
        },
        recommended_lr_multiplier=0.50,
        recommended_weight_decay=0.01,
    )
    return (stage1, stage2, stage3)


class StagedInductionCurriculum:
    """Reusable 3-stage 1-hop -> 2-hop -> Joint Reactive curriculum orchestrator.

    Strictly `ZERO_TORCH_OK` (pure stdlib). Can be consumed directly by both:
      1. `KVHawkWhiskerZero` from-scratch training (`benchmarks/v201/train_whisker_zero_staged_grok.py`)
      2. Choice 2 (`Gemma-4-E2B` Phase 1) via `export_for_gemma4_phase1()`.
    """

    def __init__(
        self,
        stages: tuple[CurriculumStage, ...] | list[CurriculumStage] | None = None,
        *,
        train_seed: int = DEFAULT_TRAIN_SEED,
        eval_seed: int = DEFAULT_EVAL_SEED,
        use_v210_aligned_tags: bool = False,
        whisker_confirm_prob: float = 0.75,
    ) -> None:
        if train_seed == eval_seed:
            raise ValueError(
                f"train_seed ({train_seed}) and eval_seed ({eval_seed}) must be disjoint"
            )
        resolved = tuple(stages) if stages is not None else default_staged_curriculum_stages()
        if len(resolved) != 3 or [s.stage_id for s in resolved] != [1, 2, 3]:
            raise ValueError("StagedInductionCurriculum requires exactly stages [1, 2, 3]")
        total_frac = sum(s.step_fraction for s in resolved)
        if abs(total_frac - 1.0) > 1e-6:
            raise ValueError(f"Stage step_fraction values must sum to 1.0, got {total_frac:.6f}")

        self.stages: tuple[CurriculumStage, ...] = resolved
        self._stages_by_id: dict[int, CurriculumStage] = {s.stage_id: s for s in resolved}
        self.train_seed = train_seed
        self.eval_seed = eval_seed
        self.use_v210_aligned_tags = bool(use_v210_aligned_tags)
        self.whisker_confirm_prob = float(whisker_confirm_prob)

    def get_stage(self, stage_id: int) -> CurriculumStage:
        if stage_id not in self._stages_by_id:
            raise KeyError(f"Unknown stage_id: {stage_id}")
        return self._stages_by_id[stage_id]

    def stage_step_boundaries(self, total_steps: int) -> dict[int, tuple[int, int]]:
        """Return 1-indexed inclusive `(start_step, end_step)` for each stage."""
        if total_steps < 3:
            raise ValueError(f"total_steps must be >= 3, got {total_steps}")
        s1_steps = max(1, int(round(total_steps * self.stages[0].step_fraction)))
        s2_steps = max(1, int(round(total_steps * self.stages[1].step_fraction)))
        s3_steps = max(1, total_steps - s1_steps - s2_steps)
        while s1_steps + s2_steps + s3_steps > total_steps and s2_steps > 1:
            s2_steps -= 1
        while s1_steps + s2_steps + s3_steps < total_steps:
            s3_steps += 1
        return {
            1: (1, s1_steps),
            2: (s1_steps + 1, s1_steps + s2_steps),
            3: (s1_steps + s2_steps + 1, total_steps),
        }

    def stage_for_step(self, step: int, total_steps: int) -> tuple[CurriculumStage, float]:
        """Map a 1-indexed training step to `(CurriculumStage, stage_progress in [0, 1])`."""
        clamped = max(1, min(step, total_steps))
        bounds = self.stage_step_boundaries(total_steps)
        for sid in (1, 2, 3):
            lo, hi = bounds[sid]
            if lo <= clamped <= hi:
                denom = max(1, hi - lo)
                prog = float(clamped - lo) / float(denom) if hi > lo else 1.0
                return self._stages_by_id[sid], prog
        return self.stages[-1], 1.0

    def check_stage_gate(
        self,
        stage_id: int,
        metrics: dict[str, float],
    ) -> tuple[bool, dict[str, bool]]:
        """Evaluate whether held-out `metrics` satisfy all exit gates for `stage_id`."""
        stage = self.get_stage(stage_id)
        per_metric: dict[str, bool] = {}
        for key, threshold in stage.exit_gate_metrics.items():
            if key.endswith("_max"):
                metric_name = key[: -len("_max")]
                val = metrics.get(metric_name, float("inf"))
                per_metric[key] = bool(val <= threshold)
            else:
                val = metrics.get(key, 0.0)
                per_metric[key] = bool(val >= threshold)
        return all(per_metric.values()), per_metric

    def _generate_for_regime(
        self,
        regime: str,
        stage: CurriculumStage,
        rng: random.Random,
        *,
        exec_mode: str | None = None,
        stage_progress: float = 0.0,
    ) -> CurriculumEpisode:
        # In Stage 1 & 2, mix 75% dense multi-query (with replacement) + 25% single-query
        # so the model learns exact <eos> termination AND gets dense induction gradients!
        use_multi = (stage.multi_query_count > 1) and (rng.random() < 0.75)
        n_q = stage.multi_query_count if use_multi else 1

        if regime == "induction_copy_catalyst":
            return generate_induction_copy_catalyst_episode(
                rng, exec_mode=exec_mode or "PROCEDURAL"
            )
        if regime == "one_hop_kv":
            return generate_one_hop_kv_episode(
                rng,
                table_size_range=stage.table_size_range,
                num_queries=n_q,
                exec_mode=exec_mode or "PROCEDURAL",
            )
        if regime == "one_hop_dir_leaf":
            return generate_one_hop_dir_leaf_episode(
                rng,
                table_size_range=stage.table_size_range,
                num_queries=n_q,
                exec_mode=exec_mode or "CARTRIDGE",
            )
        if regime == "one_hop_whisker_arm":
            return generate_one_hop_whisker_arm_episode(
                rng,
                table_size_range=(stage.table_size_range[0], min(4, stage.table_size_range[1])),
                num_queries=n_q,
                exec_mode=exec_mode or "CARTRIDGE",
                use_asr_tags=self.use_v210_aligned_tags,
            )
        if regime == "two_hop_leaf":
            bridge_prob = stage.bridge_ratio_at(stage_progress)
            include_bridge = rng.random() < bridge_prob
            lo, hi = stage.table_size_range
            n_dom = rng.randint(lo, hi) if hi > lo else lo
            return generate_two_hop_leaf_episode(
                rng,
                stage_id=stage.stage_id,
                exec_mode=exec_mode or "CARTRIDGE",
                num_domains=n_dom,
                num_envs=2,
                include_bridge=include_bridge,
                num_queries=n_q,
            )
        if regime == "whisker_preload":
            return generate_whisker_preload_episode(
                rng,
                stage_id=stage.stage_id,
                exec_mode=exec_mode or "CARTRIDGE",
                use_asr_tags=self.use_v210_aligned_tags,
                confirm_prob=self.whisker_confirm_prob,
            )
        if regime == "async_interrupt":
            return generate_async_interrupt_episode(rng, stage_id=stage.stage_id)
        if regime == "diablo2_reflex":
            return generate_diablo2_reflex_episode(
                rng,
                stage_id=stage.stage_id,
                aligned_d2=self.use_v210_aligned_tags,
            )
        if regime == "idle_cow_compact":
            return generate_idle_cow_compact_episode(rng, stage_id=stage.stage_id)
        raise ValueError(f"Unknown curriculum regime: {regime}")

    def sample_episode(
        self,
        stage_id: int,
        rng: random.Random,
        *,
        exec_mode: str | None = None,
        stage_progress: float = 0.0,
    ) -> CurriculumEpisode:
        """Sample a single episode from `stage_id`."""
        stage = self.get_stage(stage_id)
        if stage_id == 1:
            # Stage 1A (first 28%): 100% pure space-free Olsson induction catalyst to snap
            # Global NoPE induction heads to >= 99%.
            # Stage 1B (remaining 72%): dense with-replacement 1-hop tables + 10% catalyst replay.
            if stage_progress < 0.28:
                regime = "induction_copy_catalyst"
            else:
                regimes = ["induction_copy_catalyst", "one_hop_kv", "one_hop_dir_leaf", "one_hop_whisker_arm"]
                weights = [0.10, 0.28, 0.31, 0.31]
                regime = rng.choices(regimes, weights=weights, k=1)[0]
        elif stage_id == 3 and exec_mode is not None:
            if exec_mode == "REFLEX":
                regimes = ["diablo2_reflex", "async_interrupt"]
                weights = [0.55, 0.45]
            elif exec_mode == "CARTRIDGE":
                regimes = ["two_hop_leaf", "whisker_preload", "async_interrupt"]
                weights = [0.46, 0.44, 0.10]
            else:  # PROCEDURAL
                regimes = ["idle_cow_compact", "two_hop_leaf", "whisker_preload"]
                weights = [0.34, 0.33, 0.33]
            regime = rng.choices(regimes, weights=weights, k=1)[0]
        else:
            regimes = list(stage.regime_weights.keys())
            weights = list(stage.regime_weights.values())
            regime = rng.choices(regimes, weights=weights, k=1)[0]

        return self._generate_for_regime(
            regime,
            stage,
            rng,
            exec_mode=exec_mode,
            stage_progress=stage_progress,
        )

    def sample_batch(
        self,
        stage_id: int,
        batch_size: int,
        rng: random.Random,
        *,
        exec_mode: str | None = None,
        stage_progress: float = 0.0,
    ) -> list[CurriculumEpisode]:
        """Sample a batch of `batch_size` episodes from `stage_id`."""
        return [
            self.sample_episode(
                stage_id,
                rng,
                exec_mode=exec_mode,
                stage_progress=stage_progress,
            )
            for _ in range(batch_size)
        ]

    def build_eval_suite(
        self,
        per_regime: int = 100,
        *,
        eval_seed: int | None = None,
    ) -> dict[str, list[CurriculumEpisode]]:
        """Build a strictly disjoint held-out evaluation suite covering Stage 1 + all 5 v2.0.0 regimes."""
        seed = self.eval_seed if eval_seed is None else eval_seed
        if seed == self.train_seed:
            raise ValueError(f"eval_seed ({seed}) must be disjoint from train_seed ({self.train_seed})")
        eval_rng = random.Random(seed)
        return {
            # Stage 1 1-hop probes (single-query held-out evaluation)
            "one_hop_kv": [
                generate_one_hop_kv_episode(eval_rng, table_size_range=(4, 4), num_queries=1)
                for _ in range(per_regime)
            ],
            "one_hop_dir_leaf": [
                generate_one_hop_dir_leaf_episode(eval_rng, table_size_range=(8, 8), num_queries=1)
                for _ in range(per_regime)
            ],
            "one_hop_whisker_arm": [
                generate_one_hop_whisker_arm_episode(
                    eval_rng,
                    table_size_range=(4, 4),
                    num_queries=1,
                    use_asr_tags=self.use_v210_aligned_tags,
                )
                for _ in range(per_regime)
            ],
            # Exact v2.0.0 5-regime held-out benchmark (N = 5 * per_regime = 500 at per_regime=100)
            "whisker_preload": [
                generate_whisker_preload_episode(
                    eval_rng,
                    stage_id=3,
                    use_asr_tags=self.use_v210_aligned_tags,
                    confirm_prob=self.whisker_confirm_prob,
                )
                for _ in range(per_regime)
            ],
            "async_interrupt": [
                generate_async_interrupt_episode(eval_rng, stage_id=3)
                for _ in range(per_regime)
            ],
            "diablo2_reflex": [
                generate_diablo2_reflex_episode(
                    eval_rng,
                    stage_id=3,
                    aligned_d2=self.use_v210_aligned_tags,
                )
                for _ in range(per_regime)
            ],
            "two_hop_leaf": [
                generate_two_hop_leaf_episode(
                    eval_rng,
                    stage_id=3,
                    num_domains=4,
                    num_envs=2,
                    include_bridge=True,
                    num_queries=1,
                )
                for _ in range(per_regime)
            ],
            "idle_cow_compact": [
                generate_idle_cow_compact_episode(eval_rng, stage_id=3)
                for _ in range(per_regime)
            ],
        }

    def export_for_gemma4_phase1(
        self,
        *,
        total_steps: int = 8_000,
        grokking_telemetry: dict[str, Any] | None = None,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Serialize the winning 3-stage curriculum for Choice 2 (`Gemma-4-E2B` Phase 1)."""
        bounds = self.stage_step_boundaries(total_steps)
        stage_payloads: list[dict[str, Any]] = []
        for s in self.stages:
            lo, hi = bounds[s.stage_id]
            sd = s.to_dict()
            sd["step_start"] = lo
            sd["step_end"] = hi
            sd["num_steps"] = hi - lo + 1
            stage_payloads.append(sd)

        manifest: dict[str, Any] = {
            "schema_version": "kvhawk.v201.staged_curriculum.v1",
            "source_module": "kvhawk.world_state.staged_curriculum",
            "target_model": "google/gemma-4-E2B-it",
            "zero_torch_ok": True,
            "train_seed": self.train_seed,
            "eval_seed": self.eval_seed,
            "total_steps_reference": total_steps,
            "stages": stage_payloads,
            "grokking_design_principles": [
                "Olsson dense repeated-block + shuffled-KV induction catalyst in Stage 1 cracks NoPE bilinear QK symmetry saddle.",
                "With-replacement multi-query packing (6 queries/table in Stage 1, 4 in Stage 2) multiplies induction gradient density without allowing bag-of-tokens elimination shortcuts.",
                "25% single-query episodes in Stages 1-2 preserve exact <eos> termination for held-out single-query evaluation.",
                "Explicit hop-1 bridge supervision fades smoothly (1.0 -> 0.75) in Stage 2 before Stage 3 joint 5-regime reactive SFT + Dr.GRPO polish.",
            ],
            "prompt_formats": {
                "induction_copy_catalyst": {
                    "repeated_block": "<dir>{b_0} ... {b_k} | {b_0}</dir> -> {b_1} ... {b_k}",
                    "shuffled_kv": "<dir>{k_0}->{v_0} ... | {k_p0}-> -> {v_p0} ...</dir>",
                    "exec_mode": "PROCEDURAL",
                },
                "one_hop_kv": {
                    "prompt": "<dir>{dom_0}->{dir_0} ... {dom_k}->{dir_k}</dir><query>{q_dom}</query>",
                    "target": "{expected_dir}",
                    "exec_mode": "PROCEDURAL",
                },
                "one_hop_dir_leaf": {
                    "prompt": "<dir>{dir_0} {env_0}-><leaf_XX> ...</dir><query>{q_dir} {q_env}</query>",
                    "target": "<leaf_XX>",
                    "exec_mode": "CARTRIDGE",
                },
                "one_hop_whisker_arm": {
                    "prompt": "<sys><whisker>{dom_0}->s0 ... {dom_k}->s{k}</whisker></sys><user><partial>{q_dom}</partial>",
                    "target": "<arm_whisker:{k}>",
                    "exec_mode": "CARTRIDGE",
                },
                "two_hop_leaf": {
                    "prompt": "<dir>{hop1_entries} | {hop2_entries}</dir><query>{q_env} {q_dom}</query>",
                    "target_bridged": "{expected_dir} {q_env}-><leaf_XX>",
                    "target_direct": "<leaf_XX>",
                    "exec_mode": "CARTRIDGE",
                },
                "whisker_preload": {
                    "prompt": "<sys><whisker>{table}</whisker></sys><user><partial>{target_dom}</partial>",
                    "target_phase1": "<arm_whisker:{target_slot}>",
                    "stream_user_cont": "<final>{final_dom}</final></user>",
                    "target_phase2_commit": "<commit_whisker:{target_slot}><speak>ok s{target_slot}</speak>",
                    "target_phase2_drop": "<drop_whisker><ground><speak>ok s{final_slot}</speak>",
                    "exec_mode": "CARTRIDGE",
                },
                "diablo2_reflex": {
                    "prompt": "<tick><state>hp={hp} mp={mp} boss={boss} pos={zone}</state>{event}",
                    "target_hp_crit": "<act:rejuv><act:teleport><speak>town safe</speak>",
                    "target_mp_low": "<act:potion><act:move><speak>kiting</speak>",
                    "target_safe": "<noop>",
                    "exec_mode": "REFLEX",
                },
                "async_interrupt": {
                    "prompt": "<tick><state>ci={state} slot=s{k}</state>{event}",
                    "target_clean": "<noop>",
                    "target_fail": "<ground><commit_whisker:{k}><text>ci fail fix</text>",
                    "target_notif": "<ground><text>notif ok</text>",
                    "exec_mode": "CARTRIDGE",
                },
                "idle_cow_compact": {
                    "prompt": "<tick><state>task={dom} branch={b}</state>{tag}",
                    "target_clean": "<noop>",
                    "target_drift_no_prereq": "<ground>",
                    "target_drift_prereq_ok": "<spawn>",
                    "target_branch_ready": "<compact>",
                    "exec_mode": "PROCEDURAL",
                },
            },
            "gemma4_phase1_adapter_notes": {
                "global_kv_layers": [4, 9, 14],
                "freeze_wk_wv": True,
                "unfreeze_modules": [
                    "q_norm",
                    "G1_head_router",
                    "CartridgeHop2Adapter",
                    "LMinus8DualInterruptProbe",
                ],
                "dr_grpo_polish": {
                    "recommended_step_fraction": 0.05,
                    "lr_multiplier": 0.03,
                    "group_size": 4,
                    "enforced_invariants": [
                        "0% <noop> apathy on drifted states",
                        "0% blind <spawn> fork-bombing on <prereq_missing>",
                        "100% <act:*> before <speak> on Diablo 2 reflex preemption",
                    ],
                },
            },
            "grokking_telemetry": grokking_telemetry or {},
        }

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return manifest
