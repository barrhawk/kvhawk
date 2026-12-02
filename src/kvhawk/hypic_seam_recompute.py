"""KVHawk v0.7.1 — HYPIC (`KVH-042`) Hybrid-Attention Seam-Window Recompute & Tail Warmup.

Solves the two hybrid-attention failure modes isolated in `v0.5.2` on Gemma-4 `26B-A4B`:
  1. Cross-segment full-attention seams (`5/30` global layers `[5,11,17,23,29]`):
     Each pre-extracted `.kvimage` block `B_m` was originally extracted without attending to
     earlier mounted blocks `hdr_kv + B_0 .. B_{m-1}` and without live chunk delimiters.
     HYPIC runs ONE batched, block-causal seam-repair forward pass over the first `W_seam`
     tokens of each stitched `Pool 0` block (including live chunk boundary markers against
     `hdr_kv`'s single `<bos>` sink -> zero secondary sinks!) and overwrites ONLY those exact
     `W_seam` slots in-place inside `PreallocTurboQuantKVCache.buf_k/buf_v`.
  2. Cold sliding-window layers (`25/30` layers, `SW=1024`):
     HYPIC runs the trailing `<= tail_sliding_warmup_tokens` (`<= 1,024`) tokens of the mounted
     context (optionally placing the top-ranked highest-signal blocks at the tail in `swtail`
     mode) live through ALL 30 layers — optionally fused in a single pass with `q_tail_ids` —
     giving all 25 sliding layers a 100% warm `SW=1024` window and all 5 global layers exact
     BF16 KV for the trailing evidence!

Hard Mathematical Budget Invariant (Anti-Cheating Guard):
  `recomputed_context_tokens = seam_recomputed_tokens + tail_recomputed_tokens`
  MUST satisfy `recomputed_context_tokens <= max_recompute_fraction * total_context_tokens`
  (default `max_recompute_fraction = 0.25`, strictly `<= 2,048` of `8,192` tokens).

Zero-PyTorch Import Purity:
  Importing this module NEVER imports `torch`, `triton`, or `transformers`.
  All heavy ML runtime imports are deferred strictly inside runtime execution functions.
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Any


# ---------------------------------------------------------------------------
# Configuration & Plan Structures (Pure Python — Zero-PyTorch Safe)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class HYPICSeamConfig:
    """Configuration for HYPIC (`KVH-042`) seam-window recompute & sliding-window warmup."""

    seam_window_tokens: int = 32
    tail_sliding_warmup_tokens: int = 1024
    max_recompute_fraction: float = 0.25
    live_chunk_boundary_markers: bool = True
    repair_first_block_seam: bool = True
    tail_placement_mode: str = "swtail"  # "swtail" (top-relevance tail) or "chrono" (doc-order tail)
    strict_recompute_budget: bool = True
    use_bf16_dot_prefill: bool = False
    keep_repaired_seams_bf16: bool = True

    def __post_init__(self) -> None:
        if int(self.seam_window_tokens) < 0:
            raise ValueError(f"seam_window_tokens must be >= 0, got {self.seam_window_tokens}")
        if int(self.tail_sliding_warmup_tokens) < 0:
            raise ValueError(
                f"tail_sliding_warmup_tokens must be >= 0, got {self.tail_sliding_warmup_tokens}"
            )
        if not (0.0 <= float(self.max_recompute_fraction) <= 1.0):
            raise ValueError(
                f"max_recompute_fraction must be in [0.0, 1.0], got {self.max_recompute_fraction}"
            )
        if self.tail_placement_mode not in ("swtail", "chrono"):
            raise ValueError(
                f"Unsupported tail_placement_mode={self.tail_placement_mode!r}; expected 'swtail' or 'chrono'"
            )


@dataclasses.dataclass(frozen=True)
class HYPICBlockLayout:
    """Layout metadata for one stitched block in either `Pool 0` (paged body) or `Tail` (live)."""

    ckey: str
    source: str
    doc_pos: int
    priority_score: float
    chunk_ordinal: int  # 1-based ordinal in final prompt (`Retrieved chunk k: `)
    in_tail: bool
    sep_token_ids: tuple[int, ...]
    content_token_ids: tuple[int, ...]
    slot_start: int  # 0-based index in Pool 0 (`buf_k/buf_v`) for body blocks; -1 for tail blocks
    slot_end: int
    virtual_pos_start: int  # Exact RoPE position (`>= h_len`)
    virtual_pos_end: int
    seam_len: int  # Number of tokens at start of this body block recomputed live (`>= len(sep_token_ids)` if >0)
    seam_token_ids: tuple[int, ...]
    seam_slot_indices: tuple[int, ...]
    seam_virtual_positions: tuple[int, ...]

    @property
    def sep_len(self) -> int:
        return len(self.sep_token_ids)

    @property
    def content_len(self) -> int:
        return len(self.content_token_ids)

    @property
    def total_len(self) -> int:
        return len(self.sep_token_ids) + len(self.content_token_ids)


@dataclasses.dataclass(frozen=True)
class HYPICStitchPlan:
    """Complete deterministic HYPIC stitch & recompute plan with verified budget accounting."""

    hdr_len: int
    body_blocks: tuple[HYPICBlockLayout, ...]
    tail_blocks: tuple[HYPICBlockLayout, ...]
    body_total_tokens: int
    tail_total_tokens: int
    total_context_tokens: int
    seam_token_ids: tuple[int, ...]
    seam_slot_indices: tuple[int, ...]
    seam_virtual_positions: tuple[int, ...]
    reserved_sep_slot_indices: tuple[int, ...]
    tail_token_ids: tuple[int, ...]
    seam_recomputed_tokens: int
    tail_recomputed_tokens: int
    recomputed_context_tokens: int
    recompute_fraction: float
    max_recompute_fraction: float
    live_chunk_boundary_markers: bool
    tail_placement_mode: str

    @property
    def is_full_body_contiguous(self) -> bool:
        """True iff every single token in `Pool 0` is recomputed in one contiguous run."""
        if self.body_total_tokens == 0:
            return True
        if self.seam_recomputed_tokens != self.body_total_tokens:
            return False
        expected = tuple(range(self.hdr_len, self.hdr_len + self.body_total_tokens))
        return self.seam_virtual_positions == expected

    def to_telemetry_dict(self) -> dict[str, Any]:
        return {
            "hdr_len": int(self.hdr_len),
            "num_body_blocks": len(self.body_blocks),
            "num_tail_blocks": len(self.tail_blocks),
            "body_total_tokens": int(self.body_total_tokens),
            "tail_total_tokens": int(self.tail_total_tokens),
            "total_context_tokens": int(self.total_context_tokens),
            "seam_recomputed_tokens": int(self.seam_recomputed_tokens),
            "tail_recomputed_tokens": int(self.tail_recomputed_tokens),
            "recomputed_context_tokens": int(self.recomputed_context_tokens),
            "recompute_fraction": round(float(self.recompute_fraction), 6),
            "max_recompute_fraction": float(self.max_recompute_fraction),
            "live_chunk_boundary_markers": bool(self.live_chunk_boundary_markers),
            "tail_placement_mode": str(self.tail_placement_mode),
            "reserved_sep_slots": len(self.reserved_sep_slot_indices),
            "body_ckeys": [b.ckey for b in self.body_blocks],
            "tail_ckeys": [b.ckey for b in self.tail_blocks],
        }


def validate_hypic_plan(plan: HYPICStitchPlan, config: HYPICSeamConfig) -> None:
    """Verify every structural and mathematical invariant of a `HYPICStitchPlan`."""
    if plan.total_context_tokens != (plan.body_total_tokens + plan.tail_total_tokens):
        raise ValueError(
            f"Token accounting mismatch: total={plan.total_context_tokens} != "
            f"body({plan.body_total_tokens}) + tail({plan.tail_total_tokens})"
        )
    if plan.recomputed_context_tokens != (plan.seam_recomputed_tokens + plan.tail_recomputed_tokens):
        raise ValueError(
            f"Recompute accounting mismatch: total={plan.recomputed_context_tokens} != "
            f"seam({plan.seam_recomputed_tokens}) + tail({plan.tail_recomputed_tokens})"
        )
    if len(plan.seam_token_ids) != plan.seam_recomputed_tokens:
        raise ValueError("seam_token_ids length mismatch")
    if len(plan.seam_slot_indices) != plan.seam_recomputed_tokens:
        raise ValueError("seam_slot_indices length mismatch")
    if len(plan.seam_virtual_positions) != plan.seam_recomputed_tokens:
        raise ValueError("seam_virtual_positions length mismatch")
    if len(plan.tail_token_ids) != plan.tail_total_tokens:
        raise ValueError("tail_token_ids length mismatch")

    # Strictly ascending, duplicate-free seam slots within [0, body_total_tokens)
    prev_slot = -1
    for sl, vp in zip(plan.seam_slot_indices, plan.seam_virtual_positions):
        if sl < 0 or sl >= plan.body_total_tokens:
            raise ValueError(f"Seam slot {sl} out of bounds [0, {plan.body_total_tokens})")
        if sl <= prev_slot:
            raise ValueError(f"Seam slots must be strictly ascending, got {sl} after {prev_slot}")
        if vp != plan.hdr_len + sl:
            raise ValueError(f"Position drift: virtual_pos={vp} != hdr_len({plan.hdr_len}) + slot({sl})")
        prev_slot = sl

    # Zero uninitialized separator slots: every reserved separator slot MUST be overwritten by seam repair!
    seam_slot_set = set(plan.seam_slot_indices)
    missing_sep = [s for s in plan.reserved_sep_slot_indices if s not in seam_slot_set]
    if missing_sep:
        raise ValueError(
            f"Uninitialized separator slots detected ({len(missing_sep)} slots not covered by seam repair): "
            f"{missing_sep[:8]}"
        )

    # Hard anti-cheating recompute budget guard + tail window cap guard
    if plan.tail_total_tokens > int(config.tail_sliding_warmup_tokens):
        raise ValueError(
            f"HYPIC tail_total_tokens ({plan.tail_total_tokens}) exceeds "
            f"tail_sliding_warmup_tokens ({config.tail_sliding_warmup_tokens})"
        )
    if plan.total_context_tokens > 0:
        frac = plan.recomputed_context_tokens / float(plan.total_context_tokens)
    else:
        frac = 0.0
    if config.strict_recompute_budget and frac > float(config.max_recompute_fraction) + 1e-12:
        raise ValueError(
            f"HYPIC recompute budget exceeded: {plan.recomputed_context_tokens}/{plan.total_context_tokens} "
            f"({frac:.4f}) > max_recompute_fraction={config.max_recompute_fraction:.4f}"
        )


def _default_marker_tokens_for_ordinal(ordinal: int, marker_toks_fn: Any | None) -> list[int]:
    if marker_toks_fn is None:
        return []
    return [int(x) for x in marker_toks_fn(ordinal)]


def plan_hypic_stitch_layout(
    blocks: list[dict[str, Any]],
    *,
    hdr_len: int,
    config: HYPICSeamConfig,
    marker_toks_fn: Any | None = None,
    auto_clamp_to_budget: bool = True,
) -> HYPICStitchPlan:
    """Compute a deterministic, budget-verified HYPIC layout splitting blocks into `Pool 0` + `Tail`.

    Each entry in `blocks` should provide:
      - `ckey`: str (unique block identifier)
      - `toks`: list[int] (content token IDs)
      - optional `doc_pos`: int (document position for chronological sorting)
      - optional `priority_score`: float (higher -> prioritized for `swtail` trailing sliding window)
      - optional `source`: str (e.g., `"arm2_contig"` or `"kvhawk_hop2"`)
    """
    if hdr_len < 0:
        raise ValueError(f"hdr_len must be >= 0, got {hdr_len}")

    valid_blocks = [b for b in blocks if list(b.get("toks", []))]
    if not valid_blocks:
        plan = HYPICStitchPlan(
            hdr_len=int(hdr_len),
            body_blocks=(),
            tail_blocks=(),
            body_total_tokens=0,
            tail_total_tokens=0,
            total_context_tokens=0,
            seam_token_ids=(),
            seam_slot_indices=(),
            seam_virtual_positions=(),
            reserved_sep_slot_indices=(),
            tail_token_ids=(),
            seam_recomputed_tokens=0,
            tail_recomputed_tokens=0,
            recomputed_context_tokens=0,
            recompute_fraction=0.0,
            max_recompute_fraction=float(config.max_recompute_fraction),
            live_chunk_boundary_markers=bool(config.live_chunk_boundary_markers),
            tail_placement_mode=str(config.tail_placement_mode),
        )
        validate_hypic_plan(plan, config)
        return plan

    use_markers = bool(config.live_chunk_boundary_markers and marker_toks_fn is not None)
    # Estimate total context tokens (including markers) to derive hard recompute budget
    est_sep_lens = [
        len(_default_marker_tokens_for_ordinal(i + 1, marker_toks_fn)) if use_markers else 0
        for i in range(len(valid_blocks))
    ]
    worst_tail_sep = max(est_sep_lens, default=0)
    total_ctx_est = sum(len(b["toks"]) for b in valid_blocks) + sum(est_sep_lens)
    budget_max = int(math.floor(float(config.max_recompute_fraction) * float(total_ctx_est) + 1e-9))

    # 1. Select trailing blocks for Stage 2 sliding-window warmup (`<= tail_sliding_warmup_tokens`)
    # Reserve enough budget for body block separators if live markers are enabled!
    max_tail_cap = int(config.tail_sliding_warmup_tokens)
    if auto_clamp_to_budget:
        # Estimate minimum seam tokens needed for body separators (worst-case all blocks in body)
        min_body_seps = sum(est_sep_lens) if use_markers else 0
        # Leave room for seams if seam_window_tokens > 0 (prefer full tail up to budget - body_seps)
        tail_cap_eff = min(max_tail_cap, max(0, budget_max - min_body_seps))
        if tail_cap_eff == 0 and max_tail_cap > 0 and budget_max > 0 and not use_markers:
            tail_cap_eff = min(max_tail_cap, budget_max)
    else:
        tail_cap_eff = max_tail_cap

    indexed = list(enumerate(valid_blocks))
    tail_indices: list[int] = []
    tail_tok_acc = 0

    if tail_cap_eff > 0 and len(valid_blocks) >= 1:
        if config.tail_placement_mode == "swtail":
            # Rank blocks by priority_score DESC (tie-break: doc_pos DESC so later high-score chunks stay recent)
            candidates = sorted(
                indexed,
                key=lambda iv: (
                    -float(iv[1].get("priority_score", iv[1].get("rrf_score", 0.0))),
                    -int(iv[1].get("doc_pos", iv[0])),
                    str(iv[1].get("ckey", iv[0])),
                ),
            )
            for idx, blk in candidates:
                # Keep at least 1 block in Pool 0 when max_recompute_fraction < 1.0 and >1 block exists
                if len(tail_indices) + 1 >= len(valid_blocks) and float(config.max_recompute_fraction) < 1.0:
                    continue
                # Use worst-case tail ordinal marker length so final tail NEVER exceeds `tail_sliding_warmup_tokens`!
                blk_len = len(blk["toks"]) + worst_tail_sep
                if tail_tok_acc + blk_len <= tail_cap_eff:
                    tail_indices.append(idx)
                    tail_tok_acc += blk_len
            # Preserve forward document chronological order within the tail so contiguous passages/functions NEVER reverse!
            tail_indices.sort(
                key=lambda idx: (
                    int(valid_blocks[idx].get("doc_pos", idx)),
                    str(valid_blocks[idx].get("ckey", idx)),
                )
            )
        else:
            # Chronological mode: sort all blocks by doc_pos and peel trailing blocks from the end
            chrono_indices = sorted(
                range(len(valid_blocks)),
                key=lambda idx: (int(valid_blocks[idx].get("doc_pos", idx)), str(valid_blocks[idx].get("ckey", idx))),
            )
            rev_selected: list[int] = []
            for idx in reversed(chrono_indices):
                if len(rev_selected) + 1 >= len(valid_blocks) and float(config.max_recompute_fraction) < 1.0:
                    break
                blk = valid_blocks[idx]
                blk_len = len(blk["toks"]) + worst_tail_sep
                if tail_tok_acc + blk_len <= tail_cap_eff:
                    rev_selected.append(idx)
                    tail_tok_acc += blk_len
                else:
                    break
            tail_indices = list(reversed(rev_selected))

    # 2. Compute exact ordinal-based separator tokens for body (1..M_body) and tail (M_body+1..M),
    # guaranteeing `tail_total <= max_tail_cap` (and `<= exact_budget_max` when auto_clamp_to_budget=True).
    def _build_ordinals(t_indices: list[int]) -> tuple[list[int], list[list[int]], list[list[int]], list[int], list[int], int, int, int, int]:
        t_set = set(t_indices)
        b_indices = sorted(
            [i for i in range(len(valid_blocks)) if i not in t_set],
            key=lambda idx: (int(valid_blocks[idx].get("doc_pos", idx)), str(valid_blocks[idx].get("ckey", idx))),
        )
        b_seps = [
            _default_marker_tokens_for_ordinal(ord_idx, marker_toks_fn) if use_markers else []
            for ord_idx in range(1, len(b_indices) + 1)
        ]
        t_seps = [
            _default_marker_tokens_for_ordinal(ord_idx, marker_toks_fn) if use_markers else []
            for ord_idx in range(len(b_indices) + 1, len(b_indices) + len(t_indices) + 1)
        ]
        b_lens = [len(b_seps[i]) + len(valid_blocks[bi]["toks"]) for i, bi in enumerate(b_indices)]
        t_lens = [len(t_seps[i]) + len(valid_blocks[ti]["toks"]) for i, ti in enumerate(t_indices)]
        b_tot = sum(b_lens)
        t_tot = sum(t_lens)
        tot_c = b_tot + t_tot
        ex_bmax = int(math.floor(float(config.max_recompute_fraction) * float(tot_c) + 1e-9))
        return b_indices, b_seps, t_seps, b_lens, t_lens, b_tot, t_tot, tot_c, ex_bmax

    (
        body_indices,
        body_seps,
        tail_seps,
        body_block_lens,
        tail_block_lens,
        body_total,
        tail_total,
        total_ctx,
        exact_budget_max,
    ) = _build_ordinals(tail_indices)

    while tail_indices and (
        tail_total > max_tail_cap or (auto_clamp_to_budget and tail_total > exact_budget_max)
    ):
        # Drop the lowest-priority (or earliest chronological) tail block back to Pool 0
        if config.tail_placement_mode == "swtail":
            drop_idx = min(
                tail_indices,
                key=lambda idx: (
                    float(valid_blocks[idx].get("priority_score", valid_blocks[idx].get("rrf_score", 0.0))),
                    int(valid_blocks[idx].get("doc_pos", idx)),
                ),
            )
            tail_indices = [i for i in tail_indices if i != drop_idx]
        else:
            tail_indices = tail_indices[1:]
        (
            body_indices,
            body_seps,
            tail_seps,
            body_block_lens,
            tail_block_lens,
            body_total,
            tail_total,
            total_ctx,
            exact_budget_max,
        ) = _build_ordinals(tail_indices)

    # If live markers are enabled, every body block that has non-empty sep MUST be repaired
    repaired_flags = [
        (True if (len(body_seps[i]) > 0) else (config.seam_window_tokens > 0 and (i > 0 or config.repair_first_block_seam)))
        for i in range(len(body_indices))
    ]

    # 3. Allocate seam_len per body block strictly inside `exact_budget_max - tail_total`
    desired_seams: list[int] = []
    min_required_seams: list[int] = []
    for i in range(len(body_indices)):
        sep_l = len(body_seps[i])
        blk_l = body_block_lens[i]
        if repaired_flags[i]:
            want = min(blk_l, max(sep_l, int(config.seam_window_tokens)))
            desired_seams.append(want)
            min_required_seams.append(sep_l)
        else:
            desired_seams.append(0)
            min_required_seams.append(0)

    seam_budget_rem = exact_budget_max - tail_total
    if auto_clamp_to_budget:
        # If tail + required separators exceed budget, drop separators on body blocks if budget is tiny
        if sum(min_required_seams) > max(0, seam_budget_rem):
            # First try dropping markers on body blocks so we never leave uninitialized sep slots
            body_seps = [[] for _ in body_indices]
            body_block_lens = [len(valid_blocks[bi]["toks"]) for bi in body_indices]
            body_total = sum(body_block_lens)
            total_ctx = body_total + tail_total
            exact_budget_max = int(math.floor(float(config.max_recompute_fraction) * float(total_ctx) + 1e-9))
            seam_budget_rem = max(0, exact_budget_max - tail_total)
            min_required_seams = [0 for _ in body_indices]
            desired_seams = [
                (min(body_block_lens[i], int(config.seam_window_tokens)) if (i > 0 or config.repair_first_block_seam) else 0)
                for i in range(len(body_indices))
            ]

        alloc_seams = list(desired_seams)
        if sum(alloc_seams) > max(0, seam_budget_rem):
            avail = max(0, seam_budget_rem)
            alloc_seams = list(min_required_seams)
            extra_avail = max(0, avail - sum(alloc_seams))
            active_slots = [i for i in range(len(body_indices)) if desired_seams[i] > alloc_seams[i]]
            while extra_avail > 0 and active_slots:
                share = max(1, extra_avail // len(active_slots))
                next_active: list[int] = []
                for i in active_slots:
                    if extra_avail <= 0:
                        break
                    room = desired_seams[i] - alloc_seams[i]
                    add = min(room, share, extra_avail)
                    alloc_seams[i] += add
                    extra_avail -= add
                    if alloc_seams[i] < desired_seams[i]:
                        next_active.append(i)
                active_slots = next_active
    else:
        alloc_seams = list(desired_seams)

    # 4. Materialize exact layouts, slot indices, and virtual RoPE positions
    body_layouts: list[HYPICBlockLayout] = []
    all_seam_toks: list[int] = []
    all_seam_slots: list[int] = []
    all_seam_vpos: list[int] = []
    all_reserved_sep_slots: list[int] = []

    slot_cursor = 0
    for i, bi in enumerate(body_indices):
        blk = valid_blocks[bi]
        sep_t = tuple(int(x) for x in body_seps[i])
        cnt_t = tuple(int(x) for x in blk["toks"])
        full_t = sep_t + cnt_t
        blk_len = len(full_t)
        s_len = int(alloc_seams[i])
        slot_st = slot_cursor
        slot_en = slot_cursor + blk_len
        vpos_st = int(hdr_len) + slot_st
        vpos_en = int(hdr_len) + slot_en

        s_toks = full_t[:s_len]
        s_slots = tuple(range(slot_st, slot_st + s_len))
        s_vpos = tuple(range(vpos_st, vpos_st + s_len))
        if sep_t:
            all_reserved_sep_slots.extend(range(slot_st, slot_st + len(sep_t)))
        if s_len > 0:
            all_seam_toks.extend(s_toks)
            all_seam_slots.extend(s_slots)
            all_seam_vpos.extend(s_vpos)

        body_layouts.append(
            HYPICBlockLayout(
                ckey=str(blk.get("ckey", f"b{bi}")),
                source=str(blk.get("source", "unknown")),
                doc_pos=int(blk.get("doc_pos", bi)),
                priority_score=float(blk.get("priority_score", blk.get("rrf_score", 0.0))),
                chunk_ordinal=i + 1,
                in_tail=False,
                sep_token_ids=sep_t,
                content_token_ids=cnt_t,
                slot_start=slot_st,
                slot_end=slot_en,
                virtual_pos_start=vpos_st,
                virtual_pos_end=vpos_en,
                seam_len=s_len,
                seam_token_ids=s_toks,
                seam_slot_indices=s_slots,
                seam_virtual_positions=s_vpos,
            )
        )
        slot_cursor = slot_en

    tail_layouts: list[HYPICBlockLayout] = []
    all_tail_toks: list[int] = []
    tail_vpos_cursor = int(hdr_len) + slot_cursor
    for j, ti in enumerate(tail_indices):
        blk = valid_blocks[ti]
        sep_t = tuple(int(x) for x in tail_seps[j])
        cnt_t = tuple(int(x) for x in blk["toks"])
        full_t = sep_t + cnt_t
        v_st = tail_vpos_cursor
        v_en = v_st + len(full_t)
        all_tail_toks.extend(full_t)
        tail_layouts.append(
            HYPICBlockLayout(
                ckey=str(blk.get("ckey", f"t{ti}")),
                source=str(blk.get("source", "unknown")),
                doc_pos=int(blk.get("doc_pos", ti)),
                priority_score=float(blk.get("priority_score", blk.get("rrf_score", 0.0))),
                chunk_ordinal=len(body_indices) + j + 1,
                in_tail=True,
                sep_token_ids=sep_t,
                content_token_ids=cnt_t,
                slot_start=-1,
                slot_end=-1,
                virtual_pos_start=v_st,
                virtual_pos_end=v_en,
                seam_len=len(full_t),
                seam_token_ids=full_t,
                seam_slot_indices=(),
                seam_virtual_positions=tuple(range(v_st, v_en)),
            )
        )
        tail_vpos_cursor = v_en

    seam_recomp = len(all_seam_toks)
    tail_recomp = len(all_tail_toks)
    total_recomp = seam_recomp + tail_recomp
    recomp_frac = (total_recomp / float(total_ctx)) if total_ctx > 0 else 0.0

    plan = HYPICStitchPlan(
        hdr_len=int(hdr_len),
        body_blocks=tuple(body_layouts),
        tail_blocks=tuple(tail_layouts),
        body_total_tokens=int(slot_cursor),
        tail_total_tokens=int(tail_recomp),
        total_context_tokens=int(total_ctx),
        seam_token_ids=tuple(all_seam_toks),
        seam_slot_indices=tuple(all_seam_slots),
        seam_virtual_positions=tuple(all_seam_vpos),
        reserved_sep_slot_indices=tuple(all_reserved_sep_slots),
        tail_token_ids=tuple(all_tail_toks),
        seam_recomputed_tokens=int(seam_recomp),
        tail_recomputed_tokens=int(tail_recomp),
        recomputed_context_tokens=int(total_recomp),
        recompute_fraction=float(recomp_frac),
        max_recompute_fraction=float(config.max_recompute_fraction),
        live_chunk_boundary_markers=bool(use_markers and (len(all_reserved_sep_slots) > 0 or len(tail_layouts) > 0)),
        tail_placement_mode=str(config.tail_placement_mode),
    )
    validate_hypic_plan(plan, config)
    return plan


# ---------------------------------------------------------------------------
# Lazy-PyTorch Runtime Helpers (Never Imported at Module Top Level!)
# ---------------------------------------------------------------------------
def _rotate_half_fallback(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: Any, cos: Any, sin: Any, unsqueeze_dim: int = 2) -> Any:
    try:
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        return apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    except Exception:
        c = cos.unsqueeze(unsqueeze_dim)
        s = sin.unsqueeze(unsqueeze_dim)
        return (x * c) + (_rotate_half_fallback(x) * s)


def _masked_attention_exact(
    q: Any,
    k: Any,
    v: Any,
    allow_mask: Any,
    *,
    scale: float,
) -> Any:
    """Exact masked GQA attention `(1, H_q, Q, D) x (1, H_kv, K, D)` with boolean `allow_mask (Q, K)`."""
    import torch
    import torch.nn.functional as F

    _, H_q, Q_len, D = q.shape
    H_kv = int(k.shape[1])
    n_rep = H_q // H_kv
    k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v

    if q.is_cuda:
        # Fast exact CUDA SDPA with explicit boolean mask (Flash/MemEff/Math automatically dispatched)
        return F.scaled_dot_product_attention(
            q,
            k_exp.to(q.dtype),
            v_exp.to(q.dtype),
            attn_mask=allow_mask.unsqueeze(0).unsqueeze(0),
            dropout_p=0.0,
            is_causal=False,
            scale=float(scale),
        )

    # Exact IEEE FP32 attention on CPU for deterministic unit-test parity
    scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * float(scale)
    scores = scores.masked_fill(~allow_mask.unsqueeze(0).unsqueeze(0), -float("inf"))
    m = scores.amax(dim=-1, keepdim=True)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(scores - m_safe)
    p = torch.where(allow_mask.unsqueeze(0).unsqueeze(0), p, torch.zeros_like(p))
    denom = p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    out = torch.matmul(p, v_exp.float()) / denom
    return out.to(q.dtype)


def assemble_body_layer_gpu_with_sep_placeholders(
    plan: HYPICStitchPlan,
    packed_by_key: dict[str, dict[int, dict[str, Any]]],
    global_lis: list[int],
    *,
    k_eq_v_mode: bool = False,
    k_codec_mode: str = "pure3b_lloyd_max",
) -> dict[int, dict[str, Any]]:
    """Assemble 3-bit packed tensors for `plan.body_blocks`, inserting zero-reserved separator slots.

    Every reserved separator slot is guaranteed by `validate_hypic_plan` to lie strictly inside
    `plan.seam_slot_indices` and will be 100% overwritten live during Stage 1 seam repair before
    any token ever reads it.
    """
    import torch

    if k_eq_v_mode:
        keys = ("v_idx", "v_norm")
    elif k_codec_mode == "pure3b_lloyd_max":
        keys = ("k_idx", "k_norm", "v_idx", "v_norm")
    else:
        keys = ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm")

    layer_gpu: dict[int, dict[str, Any]] = {}
    if not plan.body_blocks:
        return layer_gpu

    for li in global_lis:
        parts: dict[str, list[Any]] = {k: [] for k in keys}
        for blk in plan.body_blocks:
            packed_blk = packed_by_key[blk.ckey][li]
            if blk.sep_len > 0:
                for k in keys:
                    ref_t = packed_blk[k]
                    shape = list(ref_t.shape)
                    shape[2] = blk.sep_len
                    parts[k].append(torch.zeros(shape, dtype=ref_t.dtype, device=ref_t.device))
            for k in keys:
                t_blk = packed_blk[k]
                if int(t_blk.shape[2]) != blk.content_len:
                    t_blk = t_blk[:, :, : blk.content_len, :]
                parts[k].append(t_blk)
        layer_gpu[li] = {k: torch.cat(parts[k], dim=2) for k in keys}
        assert int(layer_gpu[li]["v_idx"].shape[2]) == plan.body_total_tokens
    return layer_gpu


def _dequantize_paged_layer_kv(
    cache: Any,
    li: int,
    n_body: int,
    out_dtype: Any,
) -> tuple[Any, Any]:
    """Dequantize `cache.buf_k[li][:n_body]` and `cache.buf_v[li][:n_body]` to `(1, H_kv, n_body, D)`."""
    import torch
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ

    codec = cache.codecs[li]
    k_view, v_view = cache.get_global_views(li)
    k_sl = {fk: t[:, :, :n_body, :] for fk, t in k_view.items()}
    v_sl = {fv: t[:, :, :n_body, :] for fv, t in v_view.items()}
    if getattr(cache, "k_codec_mode", "2b_qjl") == "pure3b_lloyd_max":
        k_hat = TTQ.dequantize_keys_pure3b_lloyd_max(k_sl, codec)
    else:
        idx_k = TQ.unpack_2bit(k_sl["idx_p"]) if int(codec.k_mse_bits) == 2 else TQ.unpack_3bit(k_sl["idx_p"])
        y_k = codec.k_centroids[idx_k]
        if "qjl_p" in k_sl and "r_norm" in k_sl:
            z_k = TQ.unpack_1bit_signs(k_sl["qjl_p"], dtype=torch.float32)
            r_hat = codec.s_qjl.inverse(z_k) * (float(codec.qjl_const) * k_sl["r_norm"].float())
            y_k = y_k + r_hat
        k_hat = codec.pi_k.inverse(y_k * k_sl["k_norm"].float())
    v_rot = codec.dequantize_values_rotated(v_sl, 0, n_body, torch.float32).unsqueeze(0)
    v_hat = codec.pi_v.inverse(v_rot)
    return k_hat.to(out_dtype), v_hat.to(out_dtype)


def _run_live_tail_and_query_fast(
    model: Any,
    tm: Any,
    tc: Any,
    kv_split: int,
    cache: Any,
    live_ids: Any,
    *,
    start_pos: int,
    need_final_logits_state: bool,
    use_bf16_dot: bool,
    flash_attn_fn: Any | None = None,
) -> dict[str, Any]:
    """Fast contiguous prefill for `HYPIC` tail warmup (+ optional fused `q_tail_ids`).

    Uses Triton FlashAttention (when `flash_attn_fn` is provided) for the 25 sliding layers and
    `TTQ.turboquant_attention_with_bf16_live` for the 5 global layers, appending exact BF16 KV
    into `cache.bf16_live_k/v` and populating `cache.slide_k/slide_v` with the exact `SW` window.
    """
    from collections import UserDict
    import torch
    from kvhawk import gemma4_1m_yarn_delta_pt as YD
    from kvhawk import triton_turboquant_attn as TTQ

    C = int(live_ids.shape[1])
    device = live_ids.device
    pos_ids = torch.arange(start_pos, start_pos + C, dtype=torch.long, device=device).unsqueeze(0)
    h = tm.embed_tokens(live_ids)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(live_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    layer_types = list(tc.layer_types)
    unique_lts = getattr(tm, "unique_layer_types", sorted(set(layer_types)))
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in unique_lts}
    shared_kv = UserDict()
    sw = int(tc.sliding_window)

    for li in range(kv_split):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = layer_types[li]
        cos, sin = pos_embs[ltype]
        hd = int(attn.head_dim)
        residual = h
        h_norm = layer.input_layernorm(h)

        q = attn.q_proj(h_norm).view(1, C, -1, hd)
        q = _apply_rope(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

        k_raw = attn.k_proj(h_norm).view(1, C, -1, hd)
        v_raw = attn.v_proj(h_norm).view(1, C, -1, hd) if getattr(attn, "v_proj", None) is not None else k_raw
        k = _apply_rope(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(v_raw).transpose(1, 2)

        if ltype == "sliding_attention":
            ka, va = cache.update(li, k, v)
            if need_final_logits_state and getattr(attn, "store_full_length_kv", False):
                win_len = sw if C == 1 else (sw + C - 1)
                shared_kv[ltype] = (ka[:, :, -win_len:, :], va[:, :, -win_len:, :])
            ku, vu = (ka[:, :, -sw:, :], va[:, :, -sw:, :]) if C == 1 else (ka, va)
            if flash_attn_fn is not None and q.is_cuda and C > 1:
                k_total = int(ku.shape[2])
                k_start_pos = start_pos + C - k_total
                attn_out = flash_attn_fn(
                    q,
                    ku,
                    vu,
                    scale=float(attn.scaling),
                    q_start_pos=start_pos,
                    k_start_pos=k_start_pos,
                    sliding_window=sw,
                )
            elif C == 1 and not use_bf16_dot:
                o_sl, _ = TTQ._bf16_live_attention_lse(
                    q, ku, vu, scale=float(attn.scaling), causal_from_end=False
                )
                attn_out = o_sl.to(q.dtype)
            else:
                attn_out = YD._tiled_online_attention(
                    q,
                    ku,
                    vu,
                    scale=float(attn.scaling),
                    causal_from_end=(C > 1),
                    sliding_window=(sw if C > 1 else None),
                )
        else:
            k_pkg, v_pkg = cache.update(li, k, v)
            codec = cache.codecs[li]
            k_mode = getattr(cache, "k_codec_mode", "2b_qjl")
            bf16_k, bf16_v = cache.get_bf16_live_views(li) if getattr(cache, "keep_bf16_live", False) else (None, None)
            if need_final_logits_state and getattr(attn, "store_full_length_kv", False):
                shared_kv[ltype] = (k_pkg, v_pkg, codec, k_mode, bf16_k, bf16_v)
            if getattr(cache, "keep_bf16_live", False):
                attn_out = TTQ.turboquant_attention_with_bf16_live(
                    q,
                    k_pkg,
                    v_pkg,
                    codec,
                    bf16_k,
                    bf16_v,
                    scale=float(attn.scaling),
                    causal_from_end=(C > 1),
                    use_bf16_dot=use_bf16_dot,
                    k_codec_mode=k_mode,
                )
            else:
                attn_out = TTQ.turboquant_attention_triton(
                    q,
                    k_pkg,
                    v_pkg,
                    codec,
                    scale=float(attn.scaling),
                    causal_from_end=(C > 1),
                    use_bf16_dot=use_bf16_dot,
                    k_codec_mode=k_mode,
                )

        attn_out = attn_out.transpose(1, 2).contiguous().view(1, C, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        h = TTQ._run_layer_ffn_and_moe(layer, h)
        if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    cache.seq_len = start_pos + C
    return {
        "tokens_added": C,
        "total_tokens_seen": int(cache.seq_len),
        "h_last": h[:, -1:, :] if need_final_logits_state else None,
        "shared_kv": shared_kv if need_final_logits_state else None,
        "pli_last": (pli_all[:, -1:, :, :] if (need_final_logits_state and pli_all is not None) else None),
        "pe_last": (
            {lt: (c[:, -1:, :], sn[:, -1:, :]) for lt, (c, sn) in pos_embs.items()}
            if need_final_logits_state
            else None
        ),
    }


def extract_header_slide_kv_for_hypic(
    model: Any,
    prefix_ids: list[int] | Any,
) -> tuple[dict[int, tuple[Any, Any]], dict[int, tuple[Any, Any]]]:
    """Run one-time exact forward pass over static header `prefix_ids` to capture:
      1. `hdr_slide_kv[li] = (k_rot, v)` (shape `(1, H_kv, h_len, hd)`) for exact Block 0 continuation.
      2. `hdr_slide_bos_pre_kv[li] = (bos_k_pre, bos_v)` (shape `(1, H_kv, 1, hd)`) so non-contiguous
         seam runs (`m >= 1`) and Stage 2 tail warmup get a RoPE-aligned `<bos>` sliding sink instead
         of turning `\\n\\nRetrieved chunk k:` into a fake sliding-layer attention sink!
    """
    import torch
    from kvhawk import gemma4_1m_yarn_delta_pt as YD
    from kvhawk import triton_turboquant_attn as TTQ

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = int(YD.get_kv_split_index(model))
    layer_types = list(tc.layer_types)
    sw = int(tc.sliding_window)
    device = next(tm.parameters()).device

    if isinstance(prefix_ids, torch.Tensor):
        ids_t = prefix_ids.to(device=device, dtype=torch.long)
        if ids_t.ndim == 1:
            ids_t = ids_t.unsqueeze(0)
    else:
        ids_t = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)

    H = int(ids_t.shape[1])
    hdr_slide_kv: dict[int, tuple[Any, Any]] = {}
    hdr_slide_bos_pre_kv: dict[int, tuple[Any, Any]] = {}
    if H <= 0:
        return hdr_slide_kv, hdr_slide_bos_pre_kv

    pos_ids = torch.arange(0, H, dtype=torch.long, device=device).unsqueeze(0)
    p_q = torch.arange(H, dtype=torch.long, device=device)[:, None]
    p_k = torch.arange(H, dtype=torch.long, device=device)[None, :]
    allow_global = p_k <= p_q
    allow_slide = allow_global & ((p_q - p_k) < sw)

    with torch.no_grad():
        h = tm.embed_tokens(ids_t)
        pli_all = None
        if getattr(tm, "hidden_size_per_layer_input", 0):
            pli_raw = tm.get_per_layer_inputs(ids_t, h)
            pli_all = tm.project_per_layer_inputs(h, pli_raw)
        unique_lts = getattr(tm, "unique_layer_types", sorted(set(layer_types)))
        pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in unique_lts}

        for li in range(kv_split):
            layer = tm.layers[li]
            attn = layer.self_attn
            ltype = layer_types[li]
            cos, sin = pos_embs[ltype]
            hd = int(attn.head_dim)

            residual = h
            h_norm = layer.input_layernorm(h)
            q = attn.q_proj(h_norm).view(1, H, -1, hd)
            q = _apply_rope(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

            k_raw = attn.k_proj(h_norm).view(1, H, -1, hd)
            v_raw = attn.v_proj(h_norm).view(1, H, -1, hd) if getattr(attn, "v_proj", None) is not None else k_raw
            k_normed = attn.k_norm(k_raw)
            k_rot = _apply_rope(k_normed, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v_t = attn.v_norm(v_raw).transpose(1, 2)

            if ltype == "sliding_attention":
                hdr_slide_kv[li] = (k_rot.detach().contiguous(), v_t.detach().contiguous())
                bos_k_pre = k_normed[:, :1, :, :].transpose(1, 2).detach().contiguous()
                bos_v = v_t[:, :, :1, :].detach().contiguous()
                hdr_slide_bos_pre_kv[li] = (bos_k_pre, bos_v)
                attn_out = _masked_attention_exact(q, k_rot, v_t, allow_slide, scale=float(attn.scaling))
            else:
                attn_out = _masked_attention_exact(q, k_rot, v_t, allow_global, scale=float(attn.scaling))

            attn_out = attn_out.transpose(1, 2).contiguous().view(1, H, -1)
            h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            h = TTQ._run_layer_ffn_and_moe(layer, h)
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                residual = h
                h = residual + layer.post_per_layer_input_norm(
                    layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
                )
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

    return hdr_slide_kv, hdr_slide_bos_pre_kv


def hypic_stitch_and_repair_kv(
    model: Any,
    hdr_kv: dict[int, tuple[Any, Any]],
    body_layer_gpu: dict[int, dict[str, Any]],
    plan: HYPICStitchPlan,
    global_lis: list[int],
    codecs: dict[int, Any],
    cache: Any,
    config: HYPICSeamConfig,
    *,
    bucket_pad: bool = True,
    buckets: tuple[int, ...] = (4096, 8192),
    k_eq_v_mode: bool = False,
    k_codec_mode: str = "pure3b_lloyd_max",
    keep_hdr_bf16: bool = True,
    q_tail_ids: Any | None = None,
    hdr_slide_kv: dict[int, tuple[Any, Any]] | None = None,
    hdr_slide_bos_pre_kv: dict[int, tuple[Any, Any]] | None = None,
    flash_attn_fn: Any | None = None,
    return_seam_hidden_for_test: bool = False,
) -> dict[str, Any]:
    """Execute HYPIC (`KVH-042`) `.kvimage` paging + batched seam-window repair + tail sliding warmup.

    Steps:
      1. Page `Pool 0` (`plan.body_total_tokens`) into `cache` via zero-copy fused Triton RoPE paging.
      2. Run ONE batched block-causal seam-repair forward pass over `plan.seam_token_ids` (`S_total`
         tokens) attending over `[hdr_kv + Pool 0]` with exact virtual RoPE positions. When
         `config.keep_repaired_seams_bf16` is True and `keep_hdr_bf16` + `cache.keep_bf16_live` are
         active, appends exact BF16 repaired seams into `cache.bf16_live_k/v` and compacts `buf_k/buf_v`
         in-place to the non-seam interior (zero quantization loss on seams, zero double-counting,
         zero CUDAGraph pointer changes); otherwise overwrites ONLY those exact `S_total` slots in-place
         inside `cache.buf_k/buf_v`.
      3. Run trailing `plan.tail_token_ids` (`<= tail_sliding_warmup_tokens`) — optionally fused in
         ONE pass with `q_tail_ids` — through all 30 layers so all 25 sliding layers have a 100% warm
         `SW=1024` window and all 5 global layers hold exact BF16 tail KV!
    """
    import torch
    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_1m_yarn_delta_pt as YD
    from kvhawk import triton_turboquant_attn as TTQ

    validate_hypic_plan(plan, config)

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = int(YD.get_kv_split_index(model))
    layer_types = list(tc.layer_types)
    sw = int(tc.sliding_window)
    device = next(tm.parameters()).device
    model_dtype = next(tm.parameters()).dtype
    is_cuda = device.type == "cuda"

    h_len = int(plan.hdr_len)
    n_body = int(plan.body_total_tokens)
    n_tail = int(plan.tail_total_tokens)
    q_len = int(q_tail_ids.shape[1]) if q_tail_ids is not None else 0
    S_total = int(plan.seam_recomputed_tokens)

    cache_live_mode = bool(getattr(cache, "keep_bf16_live", False))
    seams_in_bf16 = bool(
        config.keep_repaired_seams_bf16 and keep_hdr_bf16 and cache_live_mode and S_total > 0
    )

    if is_cuda:
        torch.cuda.synchronize()
    t_pg0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Stage 0: Zero-Copy 3-Bit `.kvimage` Paging of `Pool 0` (`n_body`)
    # ------------------------------------------------------------------
    if n_body > 0:
        FRP.page_packed_blocks_into_triton_cache_fused(
            model,
            hdr_kv,
            body_layer_gpu,
            n_body,
            global_lis,
            codecs,
            cache=cache,
            bucket_pad=bucket_pad,
            buckets=buckets,
            k_eq_v_mode=k_eq_v_mode,
            k_codec_mode=k_codec_mode,
            keep_hdr_bf16=keep_hdr_bf16,
        )
    else:
        # Pure-tail edge case: initialize cache with hdr_kv only
        for li in global_lis:
            cache._ensure_cap(li, max(512, h_len + n_tail + q_len + 128))
            cache.layer_len[li] = 0
            if cache_live_mode:
                cache.bf16_live_len[li] = 0
        cache.slide_k.clear()
        cache.slide_v.clear()
        cache.seq_len = 0
        if h_len > 0:
            pos_hdr = torch.arange(0, h_len, dtype=torch.long, device=device).unsqueeze(0)
            dummy_h = torch.empty((1, h_len, 1), dtype=model_dtype, device=device)
            cos_h, sin_h = tm.rotary_emb(dummy_h, pos_hdr, "full_attention")
            for li in global_lis:
                hk = hdr_kv[li][0].unsqueeze(0).to(device=device, dtype=model_dtype)
                hv = hdr_kv[li][1].unsqueeze(0).to(device=device, dtype=model_dtype)
                hk_rot = _apply_rope(hk.transpose(1, 2), cos_h, sin_h, unsqueeze_dim=2).transpose(1, 2)
                if keep_hdr_bf16 and cache_live_mode:
                    cache.append_bf16_live(li, hk_rot, hv)
                else:
                    cache.update(li, hk_rot, hv)
        cache.seq_len = h_len
        if hdr_slide_kv is not None:
            for li, (sk, sv) in hdr_slide_kv.items():
                cache.slide_k[li] = sk[:, :, -sw:, :].to(device=device, dtype=model_dtype).contiguous()
                cache.slide_v[li] = sv[:, :, -sw:, :].to(device=device, dtype=model_dtype).contiguous()

    if is_cuda:
        torch.cuda.synchronize()
    paging_ms = (time.perf_counter() - t_pg0) * 1000.0

    # ------------------------------------------------------------------
    # Stage 1: Single-Pass Batched HYPIC Seam-Window Repair
    # ------------------------------------------------------------------
    t_seam0 = time.perf_counter()
    seam_h_out = None

    if S_total > 0:
        seam_ids = torch.tensor([list(plan.seam_token_ids)], dtype=torch.long, device=device)
        seam_pos_1d = torch.tensor(list(plan.seam_virtual_positions), dtype=torch.long, device=device)
        seam_slot_1d = torch.tensor(list(plan.seam_slot_indices), dtype=torch.long, device=device)
        seam_pos_ids = seam_pos_1d.unsqueeze(0)

        non_seam_slots_list: list[int] = []
        non_seam_1d = None
        if seams_in_bf16:
            seam_slot_set = set(plan.seam_slot_indices)
            non_seam_slots_list = [s for s in range(n_body) if s not in seam_slot_set]
            if non_seam_slots_list:
                non_seam_1d = torch.tensor(non_seam_slots_list, dtype=torch.long, device=device)

        with torch.no_grad():
            h = tm.embed_tokens(seam_ids)
            pli_all = None
            if getattr(tm, "hidden_size_per_layer_input", 0):
                pli_raw = tm.get_per_layer_inputs(seam_ids, h)
                pli_all = tm.project_per_layer_inputs(h, pli_raw)
            unique_lts = getattr(tm, "unique_layer_types", sorted(set(layer_types)))
            pos_embs = {lt: tm.rotary_emb(h, seam_pos_ids, lt) for lt in unique_lts}

            # Contiguous-run sliding mask:
            #   Within a seam (or when W_seam == block_len across all blocks), `p_q - p_k == i_q - i_k`.
            #   Across a non-contiguous gap between disjoint seams, `p_q - p_k != i_q - i_k` -> masked out!
            p_q = seam_pos_1d[:, None]
            p_k = seam_pos_1d[None, :]
            i_q = torch.arange(S_total, dtype=torch.long, device=device)[:, None]
            i_k = torch.arange(S_total, dtype=torch.long, device=device)[None, :]
            allow_slide_self = (p_k <= p_q) & ((p_q - p_k) < sw) & ((p_q - p_k) == (i_q - i_k))

            use_hdr_slide = bool(hdr_slide_kv is not None and h_len > 0 and plan.seam_virtual_positions[0] == h_len)
            if use_hdr_slide:
                # Header tokens sit at positions [0 .. h_len-1], contiguous immediately before slot 0!
                p_hdr = torch.arange(h_len, dtype=torch.long, device=device)[None, :]
                contig_from_hdr = (p_q - h_len) == i_q
                allow_slide_hdr = contig_from_hdr & ((p_q - p_hdr) < sw)
            else:
                allow_slide_hdr = None

            # Identify non-contiguous seam runs (those NOT contiguous with header or previous seam)
            # so each disjoint seam gets a 1-token RoPE-aligned <bos> sliding sink instead of a fake self-sink!
            gap_run_bos_pos_list: list[int] = []
            gap_token_run_id = [-1] * S_total
            if hdr_slide_bos_pre_kv is not None:
                vpos_list = list(plan.seam_virtual_positions)
                cur_gap_run = -1
                for idx_s, vp in enumerate(vpos_list):
                    is_contig_prev = (idx_s > 0 and vp == vpos_list[idx_s - 1] + 1)
                    is_contig_hdr = (use_hdr_slide and vp == h_len + idx_s)
                    if is_contig_hdr:
                        cur_gap_run = -1
                    elif not is_contig_prev:
                        cur_gap_run = len(gap_run_bos_pos_list)
                        gap_run_bos_pos_list.append(max(0, vp - 1))
                    gap_token_run_id[idx_s] = cur_gap_run

            n_gap_runs = len(gap_run_bos_pos_list)
            bos_gap_cos = bos_gap_sin = None
            allow_slide_gap = None
            if n_gap_runs > 0 and hdr_slide_bos_pre_kv is not None:
                gap_bos_pos_1d = torch.tensor(gap_run_bos_pos_list, dtype=torch.long, device=device)
                bos_gap_cos, bos_gap_sin = tm.rotary_emb(
                    h[:, :n_gap_runs, :], gap_bos_pos_1d.unsqueeze(0), "sliding_attention"
                )
                run_id_t = torch.tensor(gap_token_run_id, dtype=torch.long, device=device)[:, None]
                col_id_t = torch.arange(n_gap_runs, dtype=torch.long, device=device)[None, :]
                allow_slide_gap = (run_id_t == col_id_t) & ((p_q - gap_bos_pos_1d[None, :]) < sw)

            # Compose final sliding attention mask matching `[hdr_slide?, bos_gap?, k_seam]`
            mask_parts_slide = []
            if allow_slide_hdr is not None:
                mask_parts_slide.append(allow_slide_hdr)
            if allow_slide_gap is not None:
                mask_parts_slide.append(allow_slide_gap)
            mask_parts_slide.append(allow_slide_self)
            allow_slide_composed = torch.cat(mask_parts_slide, dim=1) if len(mask_parts_slide) > 1 else allow_slide_self

            # Exact global causal mask over `[0 .. h_len + n_body - 1]`
            total_kv_body = h_len + n_body
            k_pos_all = torch.arange(total_kv_body, dtype=torch.long, device=device)[None, :]
            allow_global = k_pos_all <= p_q

            for li in range(kv_split):
                layer = tm.layers[li]
                attn = layer.self_attn
                ltype = layer_types[li]
                cos, sin = pos_embs[ltype]
                hd = int(attn.head_dim)

                residual = h
                h_norm = layer.input_layernorm(h)
                q = attn.q_proj(h_norm).view(1, S_total, -1, hd)
                q = _apply_rope(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

                k_raw = attn.k_proj(h_norm).view(1, S_total, -1, hd)
                v_raw = attn.v_proj(h_norm).view(1, S_total, -1, hd) if getattr(attn, "v_proj", None) is not None else k_raw
                k_seam = _apply_rope(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                v_seam = attn.v_norm(v_raw).transpose(1, 2)

                if ltype == "sliding_attention":
                    k_parts: list[Any] = []
                    v_parts: list[Any] = []
                    use_hdr_li = bool(use_hdr_slide and hdr_slide_kv is not None and li in hdr_slide_kv)
                    use_gap_li = bool(n_gap_runs > 0 and hdr_slide_bos_pre_kv is not None and li in hdr_slide_bos_pre_kv)
                    if use_hdr_li:
                        hsk, hsv = hdr_slide_kv[li]
                        k_parts.append(hsk.to(device=device, dtype=k_seam.dtype))
                        v_parts.append(hsv.to(device=device, dtype=v_seam.dtype))
                    if use_gap_li:
                        bk_pre, bv_bos = hdr_slide_bos_pre_kv[li]
                        bk_exp = bk_pre.to(device=device, dtype=k_seam.dtype).expand(1, int(k_seam.shape[1]), n_gap_runs, hd)
                        bk_rot = _apply_rope(
                            bk_exp.transpose(1, 2), bos_gap_cos, bos_gap_sin, unsqueeze_dim=2
                        ).transpose(1, 2)
                        bv_exp = bv_bos.to(device=device, dtype=v_seam.dtype).expand(1, int(v_seam.shape[1]), n_gap_runs, hd)
                        k_parts.append(bk_rot)
                        v_parts.append(bv_exp)
                    k_parts.append(k_seam)
                    v_parts.append(v_seam)

                    if use_hdr_li == (allow_slide_hdr is not None) and use_gap_li == (allow_slide_gap is not None):
                        mask_li = allow_slide_composed
                    else:
                        mp_li = []
                        if use_hdr_li and allow_slide_hdr is not None:
                            mp_li.append(allow_slide_hdr)
                        if use_gap_li and allow_slide_gap is not None:
                            mp_li.append(allow_slide_gap)
                        mp_li.append(allow_slide_self)
                        mask_li = torch.cat(mp_li, dim=1) if len(mp_li) > 1 else allow_slide_self

                    k_sl_in = torch.cat(k_parts, dim=2) if len(k_parts) > 1 else k_seam
                    v_sl_in = torch.cat(v_parts, dim=2) if len(v_parts) > 1 else v_seam
                    attn_out = _masked_attention_exact(
                        q, k_sl_in, v_sl_in, mask_li, scale=float(attn.scaling)
                    )
                    if plan.is_full_body_contiguous and n_tail == 0:
                        # No gap runs exist when full body is contiguous
                        cache.slide_k[li] = k_sl_in[:, :, -sw:, :].contiguous()
                        cache.slide_v[li] = v_sl_in[:, :, -sw:, :].contiguous()
                else:
                    # Global attention over exact BF16 hdr + 3-bit paged interior + fresh BF16 seams
                    H_kv = int(k_seam.shape[1])
                    k_work = torch.empty((1, H_kv, total_kv_body, hd), dtype=k_seam.dtype, device=device)
                    v_work = torch.empty((1, H_kv, total_kv_body, hd), dtype=v_seam.dtype, device=device)

                    if keep_hdr_bf16:
                        if h_len > 0:
                            k_work[:, :, :h_len, :].copy_(cache.bf16_live_k[li][:, :, :h_len, :].to(k_seam.dtype))
                            v_work[:, :, :h_len, :].copy_(cache.bf16_live_v[li][:, :, :h_len, :].to(v_seam.dtype))
                        if S_total < n_body:
                            k_hat, v_hat = _dequantize_paged_layer_kv(cache, li, n_body, k_seam.dtype)
                            k_work[:, :, h_len : h_len + n_body, :].copy_(k_hat)
                            v_work[:, :, h_len : h_len + n_body, :].copy_(v_hat)
                    else:
                        if h_len > 0 or S_total < n_body:
                            k_hat_all, v_hat_all = _dequantize_paged_layer_kv(cache, li, h_len + n_body, k_seam.dtype)
                            k_work.copy_(k_hat_all)
                            v_work.copy_(v_hat_all)

                    # Overwrite ALL seam positions in-place with fresh BF16 KV (zero double-counting, zero dummy reads!)
                    k_work.index_copy_(2, seam_pos_1d, k_seam)
                    v_work.index_copy_(2, seam_pos_1d, v_seam)

                    attn_out = _masked_attention_exact(
                        q, k_work, v_work, allow_global, scale=float(attn.scaling)
                    )

                    if seams_in_bf16:
                        # Keep repaired seams in 100% exact BF16 (`bf16_live_k/v`) and compact 3-bit `buf_k/buf_v`
                        # in-place to non-seam interior slots (zero double-counting, zero pointer reallocation!).
                        n_non_seam = len(non_seam_slots_list)
                        if n_non_seam > 0 and non_seam_1d is not None:
                            bk = cache.buf_k[li]
                            bv = cache.buf_v[li]
                            for fk, t_buf in bk.items():
                                kept = t_buf.index_select(2, non_seam_1d)
                                t_buf[:, :, :n_non_seam, :].copy_(kept)
                            for fv, t_buf in bv.items():
                                kept = t_buf.index_select(2, non_seam_1d)
                                t_buf[:, :, :n_non_seam, :].copy_(kept)
                        cache.layer_len[li] = n_non_seam
                        cache.append_bf16_live(li, k_seam, v_seam)
                    else:
                        # Re-quantize ONLY the `S_total` repaired seam tokens and overwrite in-place in `buf_k/buf_v`!
                        codec = cache.codecs[li]
                        if getattr(cache, "k_codec_mode", "2b_qjl") == "pure3b_lloyd_max":
                            kp_seam = TTQ.quantize_keys_pure3b_lloyd_max(k_seam, codec)
                        else:
                            kp_seam = codec.quantize_keys(k_seam)
                        vp_seam = codec.quantize_values(v_seam)

                        write_slots = seam_slot_1d if keep_hdr_bf16 else seam_pos_1d
                        bk = cache.buf_k[li]
                        bv = cache.buf_v[li]
                        for fk, val in kp_seam.items():
                            bk[fk].index_copy_(2, write_slots, val)
                        for fv, val in vp_seam.items():
                            bv[fv].index_copy_(2, write_slots, val)

                    del k_work, v_work

                attn_out = attn_out.transpose(1, 2).contiguous().view(1, S_total, -1)
                h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
                h = TTQ._run_layer_ffn_and_moe(layer, h)
                if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                    residual = h
                    h = residual + layer.post_per_layer_input_norm(
                        layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
                    )
                if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                    h = h * layer.layer_scalar

            if return_seam_hidden_for_test:
                seam_h_out = h

    if is_cuda:
        torch.cuda.synchronize()
    hypic_seam_ms = (time.perf_counter() - t_seam0) * 1000.0

    # ------------------------------------------------------------------
    # Stage 2: Trailing HYPIC Tail Sliding-Window Warmup (+ Optional Fused `q_tail_ids`)
    # ------------------------------------------------------------------
    t_tail0 = time.perf_counter()
    q_state: dict[str, Any] | None = None
    live_parts: list[Any] = []
    if n_tail > 0:
        live_parts.append(torch.tensor([list(plan.tail_token_ids)], dtype=torch.long, device=device))
    if q_tail_ids is not None and q_len > 0:
        live_parts.append(q_tail_ids.to(device=device, dtype=torch.long))

    # If Stage 2 starts with an empty sliding window after a non-contiguous paged body,
    # seed each sliding layer with a 1-token RoPE-aligned <bos> sink at `start_pos - 1`
    # so token 0 of the tail block never turns into a fake sliding-layer attention sink!
    if (
        live_parts
        and n_body > 0
        and not plan.is_full_body_contiguous
        and hdr_slide_bos_pre_kv is not None
        and len(cache.slide_k) == 0
    ):
        bos_pos_t2 = torch.tensor([[max(0, int(cache.seq_len) - 1)]], dtype=torch.long, device=device)
        dummy_h2 = torch.empty((1, 1, 1), dtype=model_dtype, device=device)
        with torch.no_grad():
            bc2, bs2 = tm.rotary_emb(dummy_h2, bos_pos_t2, "sliding_attention")
            for li, (bk_pre, bv_bos) in hdr_slide_bos_pre_kv.items():
                bk_dev = bk_pre.to(device=device, dtype=model_dtype)
                bk_rot = _apply_rope(bk_dev.transpose(1, 2), bc2, bs2, unsqueeze_dim=2).transpose(1, 2)
                cache.slide_k[li] = bk_rot.contiguous()
                cache.slide_v[li] = bv_bos.to(device=device, dtype=model_dtype).contiguous()

    if live_parts:
        live_ids = torch.cat(live_parts, dim=1) if len(live_parts) > 1 else live_parts[0]
        with torch.no_grad():
            q_state = _run_live_tail_and_query_fast(
                model,
                tm,
                tc,
                kv_split,
                cache,
                live_ids,
                start_pos=int(cache.seq_len),
                need_final_logits_state=(q_tail_ids is not None and q_len > 0),
                use_bf16_dot=bool(config.use_bf16_dot_prefill),
                flash_attn_fn=flash_attn_fn,
            )

    if is_cuda:
        torch.cuda.synchronize()
    hypic_tail_and_query_ms = (time.perf_counter() - t_tail0) * 1000.0

    # Sanity invariant check on final cache cursors (zero position drift!)
    expected_seq_len = h_len + n_body + n_tail + q_len
    assert int(cache.seq_len) == expected_seq_len, (
        f"HYPIC position drift: cache.seq_len={cache.seq_len} != expected={expected_seq_len}"
    )
    base_paged = (n_body - S_total) if seams_in_bf16 else (n_body if keep_hdr_bf16 else (h_len + n_body))
    live_extra_paged = 0 if cache_live_mode else (n_tail + q_len)
    expected_paged_len = base_paged + live_extra_paged
    for li in global_lis:
        assert int(cache.layer_len[li]) == expected_paged_len, (
            f"HYPIC layer {li} paged len mismatch: {cache.layer_len[li]} != {expected_paged_len}"
        )

    out: dict[str, Any] = {
        "paging_ms": round(paging_ms, 2),
        "hypic_seam_ms": round(hypic_seam_ms, 2),
        "hypic_tail_and_query_ms": round(hypic_tail_and_query_ms, 2),
        "fused_tail_and_query": bool(n_tail > 0 and q_len > 0),
        "seams_in_bf16": bool(seams_in_bf16),
        "q_state": q_state,
        "plan": plan.to_telemetry_dict(),
    }
    if return_seam_hidden_for_test:
        out["seam_hidden"] = seam_h_out
    return out
