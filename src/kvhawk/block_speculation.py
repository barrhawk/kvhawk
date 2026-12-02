"""KVHawk v0.5.0 Track A: Cartridge-Backed Block Speculation with True O(1) Rollback.

Zero-PyTorch CPU default:
  Importing ``kvhawk.block_speculation`` NEVER imports ``torch``, ``triton``,
  ``transformers``, ``modal``, or ``colab``. All GPU/Triton/PyTorch verification
  helpers lazily import PyTorch/Triton strictly inside function/method bodies.

Architectural Locks:
  1. **LOCK 1 — Zero Raw KV Output Pasting + True O(1) Zero-FLOP Partial-Accept Rollback:**
     Never pastes stored Pre-RoPE ``.kvimage`` KV tensors into the output decode cache.
     Feeds ``[last_accepted_tok] + draft[:K]`` (``C = K + 1``) through ONE causal parallel
     forward pass against the paged KV cache, keeping ``(sw + K + 1)`` sliding-window
     staging buffers so partial-accept rollback is pure O(1) cursor/slice truncation
     (``recomputed_lower_tokens == 0`` ALWAYS). Supports both ``PreallocTurboQuantKVCache``
     (``E2B`` ``K!=V`` and ``26B-A4B`` ``K==V`` 30-layer MoE) and ``TwoPointerKVCacheHandle``
     / ``TwoPointerModelKVCache`` (Pool 1 truncation while Pool 0 ``data_ptr()`` stays
     100% untouched).
  2. **LOCK 2 — Gate A3 Greedy Parity (0 Token Drift) & GEMV vs GEMM Precision Guard:**
     Enforces ``use_bf16_dot=False`` for small-batch (``C <= 64``) Triton attention
     verification at ``temperature == 0``. Whenever ``top1_logit - top2_logit < near_tie_margin``
     (default ``1e-3``) on a verified logit row, re-evaluates that step via exact ``C=1``
     FP32 logit argmax so GEMV vs GEMM rounding never causes token drift.
  3. **LOCK 3 — `.kvlayer` Tombstone Precedence Inside `ActiveCartridgeSuffixDrafter`:**
     Indexes ONLY live (non-tombstoned) currently paged ``.kvimage`` blocks + active
     ``.kvlayer`` overlay blocks + active prompt/generation tail. Longest-match-first
     suffix/n-gram lookup (``n in 6..3``, ``K in 16..64``, optional ``\\n`` / ``}`` snap),
     strict tier precedence ``.kvlayer > active_tail > .kvimage``, O(1) incremental tail
     updates, ``< 20 us`` p50 CPU lookup latency, zero-overhead 1-token fallback on miss,
     and guaranteed ``stale_tombstone_drafts == 0``.
"""
from __future__ import annotations

import os
import statistics
import time
from collections import UserDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

BLOCK_SPEC_SCHEMA = "kvhawk.block_speculation/v1"
DEFAULT_SPEC_GRAPH_SHAPES: tuple[int, ...] = (1, 5, 9, 17, 33)
DEFAULT_JUDGE_GRAPH_SHAPES: dict[str, int] = {"1q": 20, "16q": 320}
DEFAULT_ADAPTIVE_MOE_KS: tuple[int, ...] = (4, 8, 16, 32)


# ---------------------------------------------------------------------------
# 1. Pure-CPU Zero-PyTorch Data Structures & ActiveCartridgeSuffixDrafter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CartridgeBlockTokens:
    """Tokenized representation of a paged `.kvimage` or `.kvlayer` block for suffix drafting."""

    block_id: int | str
    token_ids: tuple[int, ...]
    source: str = "kvimage"  # "kvimage" or "kvlayer"
    layer_id: str = ""


@dataclass(frozen=True)
class DraftResult:
    """Result of a single suffix draft lookup with source and timing provenance."""

    tokens: list[int]
    source: str  # "kvlayer" | "active_tail" | "kvimage" | "miss"
    block_id: int | str | None
    matched_n: int
    lookup_us: float
    snapped: bool = False


@dataclass(frozen=True)
class SpeculationConfig:
    """Configuration for cartridge-backed block speculation and Gate A3 parity guard."""

    max_draft_k: int = 32
    min_n: int = 3
    max_n: int = 6
    temperature: float = 0.0
    near_tie_margin: float = 1e-3
    snap_token_ids: tuple[int, ...] = ()
    min_snap_k: int = 2
    enable_boundary_snap: bool = True
    use_bf16_dot: bool | None = None


def extract_boundary_snap_token_ids(tokenizer: Any | None) -> tuple[int, ...]:
    """Discover token IDs ending in newline (`\\n`) or closing brace (`}`) for clean draft snapping."""
    if tokenizer is None:
        return ()
    snap_ids: set[int] = set()
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
            for tok_str, tok_id in vocab.items():
                if not isinstance(tok_str, str):
                    continue
                if tok_str.endswith("\n") or tok_str.endswith("}") or tok_str in ("<0x0A>", "\u2581}"):
                    snap_ids.add(int(tok_id))
        except Exception:
            pass
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        for s in ("\n", "\n\n", "}", "}\n", " };\n", "};"):
            try:
                ids = encode(s, add_special_tokens=False)
                if ids:
                    snap_ids.add(int(ids[-1]))
            except Exception:
                pass
    return tuple(sorted(snap_ids))


def _coerce_block_items(
    blocks: Sequence[CartridgeBlockTokens | tuple[int | str, Sequence[int]] | Mapping[str, Any]]
    | Mapping[int | str, Sequence[int]],
    default_source: str,
) -> list[CartridgeBlockTokens]:
    """Normalize heterogeneous block inputs into `CartridgeBlockTokens`."""
    out: list[CartridgeBlockTokens] = []
    if isinstance(blocks, Mapping):
        for bid, toks in blocks.items():
            out.append(
                CartridgeBlockTokens(
                    block_id=bid,
                    token_ids=tuple(int(t) for t in toks),
                    source=default_source,
                )
            )
        return out

    for item in blocks:
        if isinstance(item, CartridgeBlockTokens):
            out.append(
                CartridgeBlockTokens(
                    block_id=item.block_id,
                    token_ids=tuple(int(t) for t in item.token_ids),
                    source=default_source,
                    layer_id=item.layer_id,
                )
            )
        elif isinstance(item, Mapping):
            bid = item["block_id"]
            toks = item.get("token_ids", ())
            out.append(
                CartridgeBlockTokens(
                    block_id=bid,
                    token_ids=tuple(int(t) for t in toks),
                    source=default_source,
                    layer_id=str(item.get("layer_id", "")),
                )
            )
        elif isinstance(item, tuple) and len(item) == 2:
            bid, toks = item
            out.append(
                CartridgeBlockTokens(
                    block_id=bid,
                    token_ids=tuple(int(t) for t in toks),
                    source=default_source,
                )
            )
        else:
            raise TypeError(f"Unsupported block specification: {type(item).__name__}")
    return out


class ActiveCartridgeSuffixDrafter:
    """Zero-PyTorch suffix/n-gram drafter with strict `.kvlayer` tombstone precedence.

    Indexes ONLY:
      - Tier 0 (highest precedence): active `.kvlayer` overlay blocks
      - Tier 1 (middle precedence): active prompt / generation tail (O(1) rolling update)
      - Tier 2 (lowest precedence): live (non-tombstoned) currently paged `.kvimage` blocks

    Longest-match-first lookup over ``n in range(max_n, min_n - 1, -1)`` (default ``6..3``),
    breaking ties at each ``n`` strictly by ``.kvlayer > active_tail > .kvimage``.
    Tombstoned base ``block_id``s are purged immediately and never indexed or drafted
    (``stale_tombstone_drafts == 0``).
    """

    def __init__(
        self,
        *,
        min_n: int = 3,
        max_n: int = 6,
        max_draft_k: int = 32,
        snap_token_ids: Iterable[int] = (),
        min_snap_k: int = 2,
        enable_boundary_snap: bool = True,
        kvimage_blocks: (
            Sequence[CartridgeBlockTokens | tuple[int | str, Sequence[int]] | Mapping[str, Any]]
            | Mapping[int | str, Sequence[int]]
            | None
        ) = None,
        kvlayer_blocks: (
            Sequence[CartridgeBlockTokens | tuple[int | str, Sequence[int]] | Mapping[str, Any]]
            | Mapping[int | str, Sequence[int]]
            | None
        ) = None,
        tombstoned_block_ids: Iterable[int | str] = (),
        active_tail: Sequence[int] = (),
    ) -> None:
        if min_n < 1 or max_n < min_n:
            raise ValueError(f"Invalid n-gram range: min_n={min_n}, max_n={max_n}")
        if max_draft_k < 1:
            raise ValueError(f"max_draft_k must be >= 1, got {max_draft_k}")

        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.max_draft_k = int(max_draft_k)
        self.min_snap_k = max(1, int(min_snap_k))
        self.enable_boundary_snap = bool(enable_boundary_snap)
        self._snap_token_ids: frozenset[int] = frozenset(int(t) for t in snap_token_ids)

        # Tombstoned base .kvimage block IDs (never indexed or drafted from Tier 2)
        self._tombstoned_base_ids: set[int | str] = set(tombstoned_block_ids)

        # Live block registries (preserving insertion order; newer overwrites older n-grams)
        self._kvlayer_blocks: dict[int | str, CartridgeBlockTokens] = {}
        self._kvimage_blocks: dict[int | str, CartridgeBlockTokens] = {}

        # Per-n lookup tables:
        #   kvlayer/kvimage: ngram_tuple -> (token_tuple, next_pos, block_id)
        #   active_tail:     ngram_tuple -> next_pos_in_self._tail
        self._kvlayer_idx: dict[int, dict[tuple[int, ...], tuple[tuple[int, ...], int, int | str]]] = {
            n: {} for n in range(self.min_n, self.max_n + 1)
        }
        self._tail_idx: dict[int, dict[tuple[int, ...], int]] = {
            n: {} for n in range(self.min_n, self.max_n + 1)
        }
        self._kvimage_idx: dict[int, dict[tuple[int, ...], tuple[tuple[int, ...], int, int | str]]] = {
            n: {} for n in range(self.min_n, self.max_n + 1)
        }

        self._tail: list[int] = []

        # Telemetry & invariant counters
        self.stale_tombstone_drafts: int = 0
        self.lookup_latencies_us: list[float] = []
        self.source_hit_counts: dict[str, int] = {
            "kvlayer": 0,
            "active_tail": 0,
            "kvimage": 0,
            "miss": 0,
        }

        if kvimage_blocks is not None:
            self.set_kvimage_blocks(kvimage_blocks)
        if kvlayer_blocks is not None:
            self.set_kvlayer_blocks(kvlayer_blocks)
        if active_tail:
            self.reset_tail(active_tail)

    @property
    def active_tail(self) -> list[int]:
        return self._tail

    @property
    def tombstoned_block_ids(self) -> frozenset[int | str]:
        return frozenset(self._tombstoned_base_ids)

    @property
    def snap_token_ids(self) -> frozenset[int]:
        return self._snap_token_ids

    def set_snap_token_ids(self, token_ids: Iterable[int]) -> None:
        self._snap_token_ids = frozenset(int(t) for t in token_ids)

    def _index_block_into(
        self,
        block: CartridgeBlockTokens,
        target_idx: dict[int, dict[tuple[int, ...], tuple[tuple[int, ...], int, int | str]]],
    ) -> None:
        toks = block.token_ids
        length = len(toks)
        if length <= self.min_n:
            return
        bid = block.block_id
        min_n = self.min_n
        max_n = min(self.max_n, length - 1)
        for n in range(min_n, max_n + 1):
            table = target_idx[n]
            for end in range(n, length):
                table[toks[end - n : end]] = (toks, end, bid)

    def _rebuild_kvimage_index(self) -> None:
        for n in range(self.min_n, self.max_n + 1):
            self._kvimage_idx[n].clear()
        tombstones = self._tombstoned_base_ids
        for bid, blk in list(self._kvimage_blocks.items()):
            if bid in tombstones:
                del self._kvimage_blocks[bid]
                continue
            self._index_block_into(blk, self._kvimage_idx)

    def _rebuild_kvlayer_index(self) -> None:
        for n in range(self.min_n, self.max_n + 1):
            self._kvlayer_idx[n].clear()
        for blk in self._kvlayer_blocks.values():
            self._index_block_into(blk, self._kvlayer_idx)

    def set_kvimage_blocks(
        self,
        blocks: (
            Sequence[CartridgeBlockTokens | tuple[int | str, Sequence[int]] | Mapping[str, Any]]
            | Mapping[int | str, Sequence[int]]
        ),
        *,
        tombstoned_block_ids: Iterable[int | str] | None = None,
    ) -> int:
        """Replace currently paged `.kvimage` blocks, strictly excluding tombstoned `block_id`s."""
        if tombstoned_block_ids is not None:
            self._tombstoned_base_ids.update(tombstoned_block_ids)
        self._kvimage_blocks.clear()
        for n in range(self.min_n, self.max_n + 1):
            self._kvimage_idx[n].clear()

        indexed = 0
        tombstones = self._tombstoned_base_ids
        for blk in _coerce_block_items(blocks, default_source="kvimage"):
            if blk.block_id in tombstones:
                continue
            self._kvimage_blocks[blk.block_id] = blk
            self._index_block_into(blk, self._kvimage_idx)
            indexed += 1
        return indexed

    def add_kvimage_block(self, block_id: int | str, token_ids: Sequence[int]) -> bool:
        """Add or replace one live paged `.kvimage` block. Returns False and refuses indexing if tombstoned."""
        if block_id in self._tombstoned_base_ids:
            return False
        replacing = block_id in self._kvimage_blocks
        blk = CartridgeBlockTokens(
            block_id=block_id,
            token_ids=tuple(int(t) for t in token_ids),
            source="kvimage",
        )
        self._kvimage_blocks[block_id] = blk
        if replacing:
            self._rebuild_kvimage_index()
        else:
            self._index_block_into(blk, self._kvimage_idx)
        return True

    def tombstone_blocks(self, block_ids: Iterable[int | str]) -> int:
        """Mark base `.kvimage` `block_id`s as tombstoned and immediately purge them from the index."""
        new_tombs = set(block_ids)
        if not new_tombs:
            return 0
        self._tombstoned_base_ids.update(new_tombs)
        removed = 0
        for bid in new_tombs:
            if bid in self._kvimage_blocks:
                del self._kvimage_blocks[bid]
                removed += 1
        if removed > 0:
            self._rebuild_kvimage_index()
        return removed

    def set_kvlayer_blocks(
        self,
        blocks: (
            Sequence[CartridgeBlockTokens | tuple[int | str, Sequence[int]] | Mapping[str, Any]]
            | Mapping[int | str, Sequence[int]]
        ),
        *,
        tombstoned_block_ids: Iterable[int | str] = (),
    ) -> int:
        """Replace active `.kvlayer` overlay blocks and immediately apply base `.kvimage` tombstones."""
        if tombstoned_block_ids:
            self.tombstone_blocks(tombstoned_block_ids)
        self._kvlayer_blocks.clear()
        for n in range(self.min_n, self.max_n + 1):
            self._kvlayer_idx[n].clear()

        indexed = 0
        for blk in _coerce_block_items(blocks, default_source="kvlayer"):
            self._kvlayer_blocks[blk.block_id] = blk
            self._index_block_into(blk, self._kvlayer_idx)
            indexed += 1
        return indexed

    def add_kvlayer_block(
        self,
        block_id: int | str,
        token_ids: Sequence[int],
        *,
        tombstones: Iterable[int | str] = (),
        layer_id: str = "",
    ) -> None:
        """Mount/replace one `.kvlayer` overlay block and optionally tombstone shadowed base blocks."""
        if tombstones:
            self.tombstone_blocks(tombstones)
        replacing = block_id in self._kvlayer_blocks
        blk = CartridgeBlockTokens(
            block_id=block_id,
            token_ids=tuple(int(t) for t in token_ids),
            source="kvlayer",
            layer_id=layer_id,
        )
        self._kvlayer_blocks[block_id] = blk
        if replacing:
            self._rebuild_kvlayer_index()
        else:
            self._index_block_into(blk, self._kvlayer_idx)

    def clear_kvlayer(self, *, clear_tombstones: bool = False) -> None:
        """Drop all active `.kvlayer` overlay blocks."""
        self._kvlayer_blocks.clear()
        for n in range(self.min_n, self.max_n + 1):
            self._kvlayer_idx[n].clear()
        if clear_tombstones:
            self._tombstoned_base_ids.clear()

    def sync_from_layer_records(
        self,
        layer_records: Sequence[Any],
        block_tokens_by_id: Mapping[int | str, Sequence[int]],
    ) -> dict[str, int]:
        """Synchronize `.kvlayer` overlay and base/overlay tombstones directly from `LayerRecord` stack."""
        tombs: set[int | str] = set()
        live_overlay: dict[int | str, CartridgeBlockTokens] = {}
        for rec in layer_records:
            for sb in getattr(rec, "shadowed_bids", ()):
                tombs.add(sb)
                live_overlay.pop(sb, None)
            layer_name = str(getattr(rec, "name", ""))
            for ab in getattr(rec, "added_bids", ()):
                toks = block_tokens_by_id.get(ab)
                if toks is not None:
                    live_overlay[ab] = CartridgeBlockTokens(
                        block_id=ab,
                        token_ids=tuple(int(t) for t in toks),
                        source="kvlayer",
                        layer_id=layer_name,
                    )
        n_overlay = self.set_kvlayer_blocks(list(live_overlay.values()), tombstoned_block_ids=tombs)
        return {"kvlayer_blocks": n_overlay, "tombstoned_base_blocks": len(self._tombstoned_base_ids)}

    def reset_tail(self, token_ids: Sequence[int] = ()) -> None:
        """Reset active prompt/generation tail and rebuild the tail n-gram table."""
        self._tail.clear()
        for n in range(self.min_n, self.max_n + 1):
            self._tail_idx[n].clear()
        if token_ids:
            self.extend_tail(token_ids)

    def append_tail_token(self, token_id: int) -> None:
        """Rolling O(1) incremental update on one newly accepted output or prompt token."""
        tail = self._tail
        t = len(tail)
        tail.append(int(token_id))
        min_n = self.min_n
        if t >= min_n:
            upper_n = self.max_n if t >= self.max_n else t
            tail_idx = self._tail_idx
            for n in range(min_n, upper_n + 1):
                tail_idx[n][tuple(tail[t - n : t])] = t

    def extend_tail(self, token_ids: Sequence[int]) -> None:
        """Incrementally append a sequence of accepted tokens in O(len(token_ids)) time."""
        append = self.append_tail_token
        for tok in token_ids:
            append(tok)

    def _apply_boundary_snap(self, cand: list[int]) -> tuple[list[int], bool]:
        if not self.enable_boundary_snap or not self._snap_token_ids:
            return cand, False
        n_c = len(cand)
        min_k = self.min_snap_k
        if n_c < min_k:
            return cand, False
        snap_ids = self._snap_token_ids
        for i in range(n_c - 1, min_k - 2, -1):
            if cand[i] in snap_ids:
                return cand[: i + 1], True
        return cand, False

    def draft_with_meta(
        self,
        context_tokens: Sequence[int] | None = None,
        *,
        max_k: int | None = None,
    ) -> DraftResult:
        """Longest-match-first suffix draft with `.kvlayer > active_tail > .kvimage` precedence."""
        t0_ns = time.perf_counter_ns()
        k_lim = self.max_draft_k if max_k is None else int(max_k)
        ctx = self._tail if context_tokens is None else context_tokens
        ctx_len = len(ctx)
        min_n = self.min_n

        if k_lim <= 0 or ctx_len < min_n:
            us = (time.perf_counter_ns() - t0_ns) / 1000.0
            self.lookup_latencies_us.append(us)
            self.source_hit_counts["miss"] += 1
            return DraftResult(tokens=[], source="miss", block_id=None, matched_n=0, lookup_us=us, snapped=False)

        top_n = self.max_n if ctx_len >= self.max_n else ctx_len
        suffix = tuple(ctx[ctx_len - top_n : ctx_len])

        kvlayer_idx = self._kvlayer_idx
        tail_idx = self._tail_idx
        kvimage_idx = self._kvimage_idx
        tombstones = self._tombstoned_base_ids
        tail = self._tail
        tail_len = len(tail)

        for n in range(top_n, min_n - 1, -1):
            key = suffix if n == top_n else suffix[top_n - n :]

            # Tier 0: .kvlayer overlay (highest precedence)
            hit = kvlayer_idx[n].get(key)
            if hit is not None:
                toks, start, bid = hit
                cand = list(toks[start : start + k_lim])
                if cand:
                    cand, snapped = self._apply_boundary_snap(cand)
                    us = (time.perf_counter_ns() - t0_ns) / 1000.0
                    self.lookup_latencies_us.append(us)
                    self.source_hit_counts["kvlayer"] += 1
                    return DraftResult(
                        tokens=cand,
                        source="kvlayer",
                        block_id=bid,
                        matched_n=n,
                        lookup_us=us,
                        snapped=snapped,
                    )

            # Tier 1: active prompt/generation tail (middle precedence)
            t_start = tail_idx[n].get(key)
            if t_start is not None and t_start < tail_len:
                cand = tail[t_start : t_start + k_lim]
                if cand:
                    cand, snapped = self._apply_boundary_snap(cand)
                    us = (time.perf_counter_ns() - t0_ns) / 1000.0
                    self.lookup_latencies_us.append(us)
                    self.source_hit_counts["active_tail"] += 1
                    return DraftResult(
                        tokens=cand,
                        source="active_tail",
                        block_id=None,
                        matched_n=n,
                        lookup_us=us,
                        snapped=snapped,
                    )

            # Tier 2: live (non-tombstoned) paged .kvimage blocks (lowest precedence)
            hit_img = kvimage_idx[n].get(key)
            if hit_img is not None:
                toks, start, bid = hit_img
                if bid in tombstones:
                    # Defensive audit guard: tombstoned base blocks must never be drafted
                    self.stale_tombstone_drafts += 1
                    continue
                cand = list(toks[start : start + k_lim])
                if cand:
                    cand, snapped = self._apply_boundary_snap(cand)
                    us = (time.perf_counter_ns() - t0_ns) / 1000.0
                    self.lookup_latencies_us.append(us)
                    self.source_hit_counts["kvimage"] += 1
                    return DraftResult(
                        tokens=cand,
                        source="kvimage",
                        block_id=bid,
                        matched_n=n,
                        lookup_us=us,
                        snapped=snapped,
                    )

        us = (time.perf_counter_ns() - t0_ns) / 1000.0
        self.lookup_latencies_us.append(us)
        self.source_hit_counts["miss"] += 1
        return DraftResult(tokens=[], source="miss", block_id=None, matched_n=0, lookup_us=us, snapped=False)

    def draft(
        self,
        context_tokens: Sequence[int] | None = None,
        *,
        max_k: int | None = None,
    ) -> list[int]:
        """Return candidate draft token IDs (`[]` for zero-overhead 1-token fallback on miss)."""
        return self.draft_with_meta(context_tokens, max_k=max_k).tokens

    def stats(self) -> dict[str, Any]:
        lats = self.lookup_latencies_us
        if lats:
            p50 = float(statistics.median(lats))
            s_lats = sorted(lats)
            p95 = float(s_lats[min(len(s_lats) - 1, int(0.95 * (len(s_lats) - 1)))])
        else:
            p50 = 0.0
            p95 = 0.0
        return {
            "lookups": len(lats),
            "p50_us": round(p50, 3),
            "p95_us": round(p95, 3),
            "stale_tombstone_drafts": int(self.stale_tombstone_drafts),
            "live_kvimage_blocks": len(self._kvimage_blocks),
            "kvlayer_blocks": len(self._kvlayer_blocks),
            "tombstoned_base_blocks": len(self._tombstoned_base_ids),
            "tail_len": len(self._tail),
            "source_hit_counts": dict(self.source_hit_counts),
        }


# ---------------------------------------------------------------------------
# 1B. Adaptive MoE Draft Policy & Single-Pool Shared CUDA Graph Manager
# ---------------------------------------------------------------------------
class AdaptiveMoEDraftPolicy:
    """Dynamically selects speculative draft length `K in {4, 8, 16, 32}` for MoE models.

    Combines suffix match length (`matched_n`) with an EWMA acceptance rate (`alpha_bar`) so:
      - Low acceptance drops immediately to `K=4` (preventing 128-expert fan-out thrashing
        where `C=33` activates nearly all 128 routed experts on low-match prose!).
      - Strong code/diff suffix matches (`matched_n >= 5..6` with high EWMA `alpha_bar`)
        ramp cleanly to `K=16` and `K=32`.

    Pure-CPU Zero-PyTorch implementation.
    """

    def __init__(
        self,
        *,
        allowed_ks: Sequence[int] = DEFAULT_ADAPTIVE_MOE_KS,
        initial_alpha_bar: float = 0.5,
        ewma_alpha: float = 0.35,
    ) -> None:
        ks = tuple(sorted({int(k) for k in allowed_ks if int(k) > 0}))
        if not ks:
            raise ValueError("allowed_ks must contain at least one positive integer")
        if not (0.0 <= float(initial_alpha_bar) <= 1.0):
            raise ValueError(f"initial_alpha_bar must be in [0, 1], got {initial_alpha_bar}")
        if not (0.0 < float(ewma_alpha) <= 1.0):
            raise ValueError(f"ewma_alpha must be in (0, 1], got {ewma_alpha}")

        self.allowed_ks: tuple[int, ...] = ks
        self.initial_alpha_bar: float = float(initial_alpha_bar)
        self.ewma_alpha: float = float(ewma_alpha)
        self.alpha_bar: float = float(initial_alpha_bar)
        self.observations: int = 0
        self.total_drafted: int = 0
        self.total_accepted: int = 0
        self.consecutive_low_accepts: int = 0
        self.selected_k_history: list[int] = []

    def _snap_to_allowed(self, target_k: int) -> int:
        # Pick largest allowed K <= target_k (falling back to smallest allowed K)
        chosen = self.allowed_ks[0]
        for k in self.allowed_ks:
            if k <= target_k:
                chosen = k
            else:
                break
        return chosen

    def _step_tier(self, k: int, delta: int) -> int:
        idx = self.allowed_ks.index(self._snap_to_allowed(k))
        new_idx = max(0, min(len(self.allowed_ks) - 1, idx + int(delta)))
        return self.allowed_ks[new_idx]

    def select_k(
        self,
        matched_n: int,
        *,
        source: str = "kvimage",
        max_allowed_k: int | None = None,
    ) -> int:
        """Select `K in allowed_ks` (or `0` on miss `matched_n <= 0`) from suffix length + EWMA `alpha_bar`."""
        n = int(matched_n)
        if n <= 0:
            return 0

        a = float(self.alpha_bar)
        if a < 0.25:
            k_sel = self._snap_to_allowed(4)
        elif a < 0.50:
            k_sel = self._snap_to_allowed(8)
        elif a < 0.75:
            k_sel = self._snap_to_allowed(16)
        else:
            k_sel = self._snap_to_allowed(32)

        # Suffix match length modulation: short n-grams (n <= 3) cap fan-out; long n-grams ramp up
        if n <= 3:
            k_sel = min(k_sel, self._snap_to_allowed(8))
            if a < 0.40:
                k_sel = self._snap_to_allowed(4)
        elif n == 4:
            if a < 0.80:
                k_sel = min(k_sel, self._snap_to_allowed(16))
        elif n >= 6:
            if a >= 0.65:
                k_sel = self._snap_to_allowed(32)
            elif a >= 0.45:
                k_sel = self._step_tier(k_sel, +1)
        elif n == 5 and source in ("kvlayer", "active_tail") and a >= 0.55:
            k_sel = self._step_tier(k_sel, +1)

        # Anti-thrashing circuit breaker: repeated poor acceptance forces K=4 immediately
        if self.consecutive_low_accepts >= 2 and a < 0.35:
            k_sel = self._snap_to_allowed(4)

        if max_allowed_k is not None:
            lim = int(max_allowed_k)
            if lim <= 0:
                return 0
            k_sel = min(k_sel, lim)

        self.selected_k_history.append(int(k_sel))
        return int(k_sel)

    def observe(self, drafted: int, accepted: int) -> float:
        """Update EWMA acceptance rate `alpha_bar` after a verify pass."""
        d = int(drafted)
        acc = int(accepted)
        if d <= 0:
            return self.alpha_bar
        step_rate = max(0.0, min(1.0, float(acc) / float(d)))
        self.observations += 1
        self.total_drafted += d
        self.total_accepted += max(0, min(d, acc))
        lr = self.ewma_alpha
        self.alpha_bar = (1.0 - lr) * self.alpha_bar + lr * step_rate
        if step_rate < 0.25:
            self.consecutive_low_accepts += 1
        else:
            self.consecutive_low_accepts = 0
        return self.alpha_bar

    def reset(self) -> None:
        self.alpha_bar = self.initial_alpha_bar
        self.observations = 0
        self.total_drafted = 0
        self.total_accepted = 0
        self.consecutive_low_accepts = 0
        self.selected_k_history.clear()

    def stats(self) -> dict[str, Any]:
        k_dist: dict[str, int] = {}
        for k in self.selected_k_history:
            sk = str(k)
            k_dist[sk] = k_dist.get(sk, 0) + 1
        return {
            "allowed_ks": list(self.allowed_ks),
            "alpha_bar": round(float(self.alpha_bar), 4),
            "observations": int(self.observations),
            "total_drafted": int(self.total_drafted),
            "total_accepted": int(self.total_accepted),
            "consecutive_low_accepts": int(self.consecutive_low_accepts),
            "selected_k_distribution": k_dist,
        }


@dataclass
class CapturedGraphEntry:
    """Single shape entry managed by `SharedCudaGraphPoolManager`."""

    shape_key: str | int
    mode: str  # "cuda_graph" or "eager_fallback"
    pool_handle: Any
    graph: Any = None
    fn: Callable[..., Any] | None = None
    static_output: Any = None
    replays: int = 0
    capture_ms: float = 0.0


class SharedCudaGraphPoolManager:
    """Single shared `torch.cuda.graph_pool_handle()` manager across ALL decode/verify/judge shapes.

    Allocates AT MOST ONE `torch.cuda.graph_pool_handle()` shared across:
      - Speculative decode/verify shapes `C in {1, 5, 9, 17, 33}`
      - Dedicated `/v1/judge` shapes `1q` (`20` tok) and `16q` (`320` tok)

    This prevents separate CUDA graph memory pools from duplicating intermediate HBM workspaces
    and eating the `5.1 GiB` Colab L4 VRAM margin. On CPU or when `TRITON_INTERPRET=1`, provides
    a 100% uniform eager fallback with zero PyTorch import at module load time.
    """

    def __init__(
        self,
        *,
        spec_shapes: Sequence[int] = DEFAULT_SPEC_GRAPH_SHAPES,
        judge_shapes: Mapping[str, int] | None = None,
        enable_cuda_graph: bool = True,
        pool_handle_factory: Callable[[], Any] | None = None,
        pool_handle: Any = None,
    ) -> None:
        self.spec_shapes: tuple[int, ...] = tuple(sorted({int(c) for c in spec_shapes if int(c) > 0}))
        self.judge_shapes: dict[str, int] = (
            {str(k): int(v) for k, v in judge_shapes.items()}
            if judge_shapes is not None
            else dict(DEFAULT_JUDGE_GRAPH_SHAPES)
        )
        self.enable_cuda_graph: bool = bool(enable_cuda_graph)
        self._pool_handle_factory = pool_handle_factory
        self._pool_handle: Any = pool_handle
        self._pool_initialized: bool = pool_handle is not None
        self._pool_allocations: int = 0
        self._graphs: dict[str | int, CapturedGraphEntry] = {}

    def _cuda_graph_available(self) -> bool:
        if not self.enable_cuda_graph:
            return False
        if os.environ.get("TRITON_INTERPRET", "0") == "1":
            return False
        try:
            import torch
        except Exception:
            return False
        return bool(torch.cuda.is_available())

    @property
    def is_cuda_graph_active(self) -> bool:
        return self._cuda_graph_available()

    @property
    def pool_allocations(self) -> int:
        return int(self._pool_allocations)

    @property
    def pool_handle(self) -> Any:
        """Lazily allocate and return the SINGLE shared pool handle (never allocates a 2nd pool)."""
        if not self._pool_initialized:
            if self._pool_handle_factory is not None:
                self._pool_handle = self._pool_handle_factory()
                self._pool_allocations += 1
            elif self._cuda_graph_available():
                import torch

                self._pool_handle = torch.cuda.graph_pool_handle()
                self._pool_allocations += 1
            else:
                # Deterministic single eager sentinel shared by all CPU/interpret entries
                self._pool_handle = ("cpu_eager_shared_pool", id(self))
                self._pool_allocations += 1
            self._pool_initialized = True
        return self._pool_handle

    @property
    def captured_shapes(self) -> list[str | int]:
        return list(self._graphs.keys())

    def has_shape(self, shape_key: str | int) -> bool:
        return shape_key in self._graphs

    def select_spec_shape(self, token_count: int) -> int | None:
        """Select smallest captured speculative shape `C in {1, 5, 9, 17, 33}` covering `token_count`."""
        n = int(token_count)
        if n <= 0:
            return None
        for c in self.spec_shapes:
            if n <= c:
                return c
        return None

    def select_judge_shape(self, token_count: int) -> str | None:
        """Select smallest captured `/v1/judge` shape (`1q` @ 20 tok, `16q` @ 320 tok) covering `token_count`."""
        n = int(token_count)
        if n <= 0:
            return None
        for name, cap in sorted(self.judge_shapes.items(), key=lambda kv: kv[1]):
            if n <= cap:
                return name
        return None

    def capture(
        self,
        shape_key: str | int,
        fn: Callable[..., Any],
        *,
        warmup_iters: int = 2,
    ) -> CapturedGraphEntry:
        """Capture `fn` for `shape_key` into the SINGLE shared CUDA graph pool (or register eager fallback)."""
        pool = self.pool_handle
        t0 = time.perf_counter()

        if self._cuda_graph_available():
            import torch

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(warmup_iters))):
                    _ = fn()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                static_out = fn()
            torch.cuda.synchronize()
            entry = CapturedGraphEntry(
                shape_key=shape_key,
                mode="cuda_graph",
                pool_handle=pool,
                graph=g,
                fn=fn,
                static_output=static_out,
                replays=0,
                capture_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        else:
            entry = CapturedGraphEntry(
                shape_key=shape_key,
                mode="eager_fallback",
                pool_handle=pool,
                graph=None,
                fn=fn,
                static_output=None,
                replays=0,
                capture_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        self._graphs[shape_key] = entry
        return entry

    def replay(self, shape_key: str | int, *args: Any, **kwargs: Any) -> Any:
        """Replay a captured graph (or execute eager fallback) for `shape_key`."""
        if shape_key not in self._graphs:
            raise KeyError(f"Shape {shape_key!r} is not captured in SharedCudaGraphPoolManager")
        entry = self._graphs[shape_key]
        entry.replays += 1
        if entry.mode == "cuda_graph" and entry.graph is not None:
            entry.graph.replay()
            return entry.static_output
        assert entry.fn is not None
        return entry.fn(*args, **kwargs)

    def all_entries_share_single_pool(self) -> bool:
        """Return True iff `pool_allocations <= 1` and every captured shape shares the exact same pool handle."""
        if self._pool_allocations > 1:
            return False
        if not self._graphs:
            return True
        ref = self._pool_handle
        return all(e.pool_handle is ref for e in self._graphs.values())

    def reset(self) -> None:
        """Release all captured graphs cleanly (keeps single-pool accounting intact)."""
        self._graphs.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "cuda_graph_active": self.is_cuda_graph_active,
            "pool_initialized": bool(self._pool_initialized),
            "pool_allocations": int(self._pool_allocations),
            "all_entries_share_single_pool": self.all_entries_share_single_pool(),
            "spec_shapes": list(self.spec_shapes),
            "judge_shapes": dict(self.judge_shapes),
            "captured_shapes": [str(k) for k in self._graphs.keys()],
            "replay_counts": {str(k): int(v.replays) for k, v in self._graphs.items()},
            "capture_modes": {str(k): v.mode for k, v in self._graphs.items()},
        }


# ---------------------------------------------------------------------------
# 2. Lazy-PyTorch Two-Pointer Multi-Layer KV Cache & O(1) Rollback Helpers
# ---------------------------------------------------------------------------
class TwoPointerModelKVCache:
    """Multi-layer KV cache backed by per-global-layer `TwoPointerKVCacheHandle` + sliding staging.

    - Global layers (`full_attention`): each layer holds a `TwoPointerKVCacheHandle` pairing a
      read-only Pool 0 `PackedKVSlab` (`.kvimage`/`.kvlayer`) with a mutable Pool 1 causal tail
      (`PackedKVSlab` or `DenseKVTail`). Supports both `E2B` (`K!=V`) and `26B-A4B` (`K==V`).
    - Sliding layers (`sliding_attention`): `(sw + K + 1)` staging buffer enabling true O(1)
      zero-FLOP partial-accept rollback (`recomputed_lower_tokens == 0`).
    - Pool 0 `data_ptr()` stays 100% untouched across prefill, verify, and rollback.
    """

    def __init__(
        self,
        model: Any,
        *,
        pool0_slabs: Mapping[int, Any] | None = None,
        codecs: Mapping[int, Any] | None = None,
        pool1_mode: str = "packed",  # "packed" or "dense"
        pool1_capacity: int = 2048,
        k_mse_bits: int = 2,
        v_mse_bits: int = 3,
        k_eq_v: bool | None = None,
        pool1_dtype: Any | None = None,
    ) -> None:
        import torch
        from kvhawk import gemma4_1m_yarn_delta_pt as YD
        from kvhawk import gemma4_turboquant_paging_pt as TQ
        from kvhawk.triton_twoptr_attn import (
            DenseKVTail,
            PackedKVSlab,
            TwoPointerKVCacheHandle,
        )

        if pool1_mode not in ("packed", "dense"):
            raise ValueError(f"pool1_mode must be 'packed' or 'dense', got {pool1_mode!r}")

        tm = YD.get_text_model(model)
        tc = tm.config
        self.kv_split = int(YD.get_kv_split_index(model))
        self.layer_types = list(tc.layer_types)
        self.sliding_window = int(tc.sliding_window)
        self.k_mse_bits = int(k_mse_bits)
        self.v_mse_bits = int(v_mse_bits)
        self.pool1_mode = pool1_mode

        dev = next(tm.parameters()).device
        param_dtype = next(tm.parameters()).dtype
        self.device = dev
        self._verify_staging: bool = False
        self._verify_staging_extra: int = 0

        self.slide_k: dict[int, torch.Tensor] = {}
        self.slide_v: dict[int, torch.Tensor] = {}
        self.codecs: dict[int, Any] = {}
        self.h_kv: dict[int, int] = {}
        self.handles: dict[int, TwoPointerKVCacheHandle] = {}
        self.layer_len: dict[int, int] = {}
        self.layer_k_eq_v: dict[int, bool] = {}

        p0_len_ref: int | None = None
        for li in range(self.kv_split):
            if self.layer_types[li] != "full_attention":
                continue
            attn = tm.layers[li].self_attn
            hd = int(attn.head_dim)
            h_kv = int(attn.k_proj.out_features) // hd
            self.h_kv[li] = h_kv

            layer_keqv = (
                bool(k_eq_v)
                if k_eq_v is not None
                else (getattr(attn, "v_proj", None) is None and bool(getattr(tc, "attention_k_eq_v", False)))
            )
            self.layer_k_eq_v[li] = layer_keqv

            if codecs is not None and li in codecs:
                codec = codecs[li]
            else:
                codec = TQ.TurboQuantCodec(
                    hd,
                    k_mse_bits=self.k_mse_bits,
                    v_mse_bits=(self.k_mse_bits if layer_keqv else self.v_mse_bits),
                    seed=1000 + li * 97,
                    device=dev,
                )
            self.codecs[li] = codec

            if pool0_slabs is not None and li in pool0_slabs:
                p0 = pool0_slabs[li]
                layer_keqv = bool(p0.k_eq_v)
                self.layer_k_eq_v[li] = layer_keqv
            else:
                p0 = PackedKVSlab.allocate(
                    h_kv=h_kv,
                    codec=codec,
                    capacity=0,
                    k_eq_v=layer_keqv,
                    device=dev,
                    slab_id=f"pool0_L{li}",
                    read_only=True,
                )

            if p0_len_ref is None:
                p0_len_ref = int(p0.seq_len)
            elif int(p0.seq_len) != p0_len_ref:
                raise ValueError(
                    f"All global Pool 0 slabs must share seq_len, got {p0.seq_len} vs {p0_len_ref} on layer {li}"
                )

            if pool1_mode == "packed":
                p1: Any = PackedKVSlab.allocate(
                    h_kv=h_kv,
                    codec=codec,
                    capacity=max(16, int(pool1_capacity)),
                    k_eq_v=layer_keqv,
                    device=dev,
                    slab_id=f"pool1_L{li}",
                    read_only=False,
                )
            else:
                p1_dt = pool1_dtype if pool1_dtype is not None else param_dtype
                p1 = DenseKVTail.allocate(
                    h_kv=h_kv,
                    head_dim=hd,
                    capacity=max(16, int(pool1_capacity)),
                    dtype=p1_dt,
                    device=dev,
                    k_eq_v=layer_keqv,
                )

            handle = TwoPointerKVCacheHandle(pool0=p0, pool1=p1, codec=codec)
            self.handles[li] = handle
            self.layer_len[li] = int(handle.total_len)

        self.seq_len: int = int(p0_len_ref or 0)

    def pool0_data_ptrs(self) -> dict[int, dict[str, int]]:
        return {li: h.pool0_data_ptrs() for li, h in self.handles.items()}

    def pool1_data_ptrs(self) -> dict[int, dict[str, int]]:
        return {li: h.pool1_data_ptrs() for li, h in self.handles.items()}

    def _ensure_pool1_capacity(self, li: int, need: int) -> None:
        """Exponentially grow mutable Pool 1 when capacity is exceeded, leaving Pool 0 untouched."""
        from kvhawk.triton_twoptr_attn import DenseKVTail, PackedKVSlab

        handle = self.handles[li]
        p1 = handle.pool1
        if need <= int(p1.capacity):
            return
        cur_len = int(p1.seq_len)
        new_cap = max(int(p1.capacity) * 2 if int(p1.capacity) > 0 else 256, int(need))
        if isinstance(p1, PackedKVSlab):
            new_p1: Any = PackedKVSlab.allocate(
                h_kv=p1.h_kv,
                codec=handle.codec,
                capacity=new_cap,
                k_eq_v=p1.k_eq_v,
                device=p1.device,
                slab_id=p1.slab_id,
                read_only=False,
            )
            if cur_len > 0:
                new_p1.append_packed(p1.k_pkg_view(), p1.v_pkg_view())
        else:
            new_p1 = DenseKVTail.allocate(
                h_kv=p1.h_kv,
                head_dim=p1.head_dim,
                capacity=new_cap,
                dtype=p1.dtype,
                device=p1.device,
                k_eq_v=p1.k_eq_v,
            )
            if cur_len > 0:
                new_p1.append(p1.k_view(), p1.v_view())
        handle.pool1 = new_p1

    def update(self, li: int, k: Any, v: Any):
        import torch

        if self.layer_types[li] == "sliding_attention":
            if li not in self.slide_k:
                ka, va = k, v
            else:
                ka = torch.cat([self.slide_k[li], k], dim=2)
                va = torch.cat([self.slide_v[li], v], dim=2)
            sw = self.sliding_window
            keep = (sw + self._verify_staging_extra) if self._verify_staging else sw
            self.slide_k[li] = ka[:, :, -keep:, :].contiguous()
            self.slide_v[li] = va[:, :, -keep:, :].contiguous()
            return ka, va

        handle = self.handles[li]
        c = int(k.shape[2])
        self._ensure_pool1_capacity(li, int(handle.pool1.seq_len) + c)
        handle.append_pool1_dense(k, None if handle.k_eq_v else v)
        self.layer_len[li] = int(handle.total_len)
        return handle

    def begin_verify_staging(self, max_draft_k: int) -> int:
        self._verify_staging = True
        self._verify_staging_extra = max(0, int(max_draft_k)) + 1
        return int(self.seq_len)

    def truncate_after_verify_o1(self, snap_len: int, n_keep: int, chunk_len: int) -> dict[str, Any]:
        """True O(1) zero-FLOP rollback on Pool 1 + sliding staging buffers (Pool 0 untouched!)."""
        snap = int(snap_len)
        keep = int(n_keep)
        c_len = int(chunk_len)
        if not (0 <= keep <= c_len):
            raise ValueError(f"Invalid rollback keep={keep} for chunk_len={c_len}")
        if int(self.seq_len) != snap + c_len:
            raise ValueError(f"Expected TwoPointerModelKVCache.seq_len={snap + c_len}, got {self.seq_len}")

        p0_before = self.pool0_data_ptrs()
        n_reject = c_len - keep
        target_len = snap + keep
        sw = self.sliding_window

        self.seq_len = target_len
        for li, handle in self.handles.items():
            handle.truncate_total(target_len)
            self.layer_len[li] = int(handle.total_len)

        for li in list(self.slide_k.keys()):
            ka = self.slide_k[li]
            va = self.slide_v[li]
            end_idx = int(ka.shape[2]) - n_reject
            if end_idx < 0:
                raise ValueError(f"Sliding staging underflow on layer {li}: staged={ka.shape[2]}, n_reject={n_reject}")
            start_idx = max(0, end_idx - sw)
            self.slide_k[li] = ka[:, :, start_idx:end_idx, :].contiguous()
            self.slide_v[li] = va[:, :, start_idx:end_idx, :].contiguous()

        self._verify_staging = False
        self._verify_staging_extra = 0
        p0_after = self.pool0_data_ptrs()
        assert p0_before == p0_after, "INVARIANT VIOLATION: Pool 0 data_ptr() mutated during O(1) rollback!"
        return {
            "seq_len": target_len,
            "n_keep": keep,
            "n_reject": n_reject,
            "recomputed_lower_tokens": 0,
            "pool0_ptrs_unchanged": True,
        }

    def end_verify_staging(self) -> None:
        self._verify_staging = False
        self._verify_staging_extra = 0
        sw = self.sliding_window
        for li in list(self.slide_k.keys()):
            if int(self.slide_k[li].shape[2]) > sw:
                self.slide_k[li] = self.slide_k[li][:, :, -sw:, :].contiguous()
                self.slide_v[li] = self.slide_v[li][:, :, -sw:, :].contiguous()

    def memory_mib(self) -> float:
        from kvhawk.triton_twoptr_attn import PackedKVSlab

        tot = 0
        for t in list(self.slide_k.values()) + list(self.slide_v.values()):
            tot += t.numel() * t.element_size()
        for handle in self.handles.values():
            for slab in (handle.pool0, handle.pool1):
                n = int(slab.seq_len)
                if n <= 0:
                    continue
                if isinstance(slab, PackedKVSlab):
                    for t in slab.k_pkg_view().values():
                        tot += t.numel() * t.element_size()
                    vp = slab.v_pkg_view()
                    if vp is not None:
                        for t in vp.values():
                            tot += t.numel() * t.element_size()
                else:
                    kv = slab.k_view()
                    tot += kv.numel() * kv.element_size()
                    vv = slab.v_view()
                    if vv is not None:
                        tot += vv.numel() * vv.element_size()
        return tot / (1024.0 * 1024.0)

    def snapshot_state(self) -> dict[str, Any]:
        from kvhawk.triton_twoptr_attn import PackedKVSlab

        p1_snaps: dict[int, dict[str, Any]] = {}
        for li, handle in self.handles.items():
            p1 = handle.pool1
            n = int(p1.seq_len)
            if isinstance(p1, PackedKVSlab):
                p1_snaps[li] = {
                    "kind": "packed",
                    "seq_len": n,
                    "k_pkg": {fk: t.clone() for fk, t in p1.k_pkg_view().items()} if n > 0 else {},
                    "v_pkg": ({fv: t.clone() for fv, t in p1.v_pkg_view().items()} if (n > 0 and not p1.k_eq_v) else None),
                }
            else:
                p1_snaps[li] = {
                    "kind": "dense",
                    "seq_len": n,
                    "k": p1.k_view().clone() if n > 0 else None,
                    "v": (p1.v_view().clone() if (n > 0 and not p1.k_eq_v) else None),
                }
        return {
            "seq_len": int(self.seq_len),
            "layer_len": dict(self.layer_len),
            "slide_k": {k: v.clone() for k, v in self.slide_k.items()},
            "slide_v": {k: v.clone() for k, v in self.slide_v.items()},
            "pool1": p1_snaps,
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.seq_len = int(snap["seq_len"])
        self.layer_len = dict(snap["layer_len"])
        self.slide_k = {k: v.clone() for k, v in snap["slide_k"].items()}
        self.slide_v = {k: v.clone() for k, v in snap["slide_v"].items()}
        for li, p1_snap in snap["pool1"].items():
            handle = self.handles[li]
            n = int(p1_snap["seq_len"])
            self._ensure_pool1_capacity(li, n)
            p1 = handle.pool1
            p1.seq_len = 0
            if n > 0:
                if p1_snap["kind"] == "packed":
                    p1.append_packed(p1_snap["k_pkg"], p1_snap["v_pkg"])
                else:
                    p1.append(p1_snap["k"], p1_snap["v"])
            self.layer_len[li] = int(handle.total_len)
        self._verify_staging = False
        self._verify_staging_extra = 0


def rollback_prealloc_kv_cache_o1(
    cache: Any,
    snap_len: int,
    n_keep: int,
    chunk_len: int,
) -> dict[str, int]:
    """True O(1) zero-FLOP rollback for `PreallocTurboQuantKVCache` (`recomputed_lower_tokens == 0`)."""
    res = cache.truncate_after_verify_o1(snap_len=snap_len, n_keep=n_keep, chunk_len=chunk_len)
    assert res["recomputed_lower_tokens"] == 0
    return res


def rollback_twoptr_kv_cache_o1(
    cache_or_handle: Any,
    *,
    snap_len: int | None = None,
    n_keep: int | None = None,
    chunk_len: int | None = None,
    target_pool1_len: int | None = None,
) -> dict[str, Any]:
    """True O(1) zero-FLOP Pool 1 rollback for `TwoPointerKVCacheHandle` OR `TwoPointerModelKVCache`.

    Guarantees Pool 0 `data_ptr()` stays 100% untouched and `recomputed_lower_tokens == 0`.
    """
    from kvhawk.triton_twoptr_attn import TwoPointerKVCacheHandle

    if isinstance(cache_or_handle, TwoPointerKVCacheHandle):
        p0_before = cache_or_handle.pool0_data_ptrs()
        p0_len_before = int(cache_or_handle.pool0.seq_len)
        if target_pool1_len is not None:
            new_p1 = cache_or_handle.truncate_pool1(int(target_pool1_len))
        elif snap_len is not None and n_keep is not None:
            new_p1 = cache_or_handle.truncate_total(int(snap_len) + int(n_keep))
        else:
            raise ValueError("Provide either target_pool1_len or (snap_len, n_keep)")
        p0_after = cache_or_handle.pool0_data_ptrs()
        assert p0_before == p0_after, "Pool 0 data_ptr() mutated during TwoPointerKVCacheHandle rollback!"
        assert int(cache_or_handle.pool0.seq_len) == p0_len_before
        return {
            "pool0_seq_len": p0_len_before,
            "pool1_seq_len": int(new_p1),
            "total_len": int(cache_or_handle.total_len),
            "pool0_ptrs_unchanged": True,
            "recomputed_lower_tokens": 0,
        }

    if snap_len is None or n_keep is None or chunk_len is None:
        raise ValueError("TwoPointerModelKVCache rollback requires snap_len, n_keep, and chunk_len")
    res = cache_or_handle.truncate_after_verify_o1(snap_len=snap_len, n_keep=n_keep, chunk_len=chunk_len)
    assert res["recomputed_lower_tokens"] == 0
    return res


# ---------------------------------------------------------------------------
# 3. Lock 2 Precision Guard & Unified Forward / Verification Engine
# ---------------------------------------------------------------------------
def check_near_tie_margin(logits_row: Any, margin: float = 1e-3) -> tuple[bool, int, float]:
    """Check whether top1 - top2 logit gap falls below `margin` (GEMV vs GEMM precision guard).

    Returns ``(is_near_tie, argmax_token_id, top1_minus_top2_gap)``.
    """
    import torch

    row = logits_row.detach().float().reshape(-1)
    if int(row.numel()) < 2:
        return False, int(torch.argmax(row).item()), float("inf")
    top2_vals, top2_idx = torch.topk(row, k=2, dim=-1)
    gap = float((top2_vals[0] - top2_vals[1]).item())
    return (gap < float(margin)), int(top2_idx[0].item()), gap


def _compute_exact_fp32_logits(model: Any, h_top: Any, softcap: float | None) -> Any:
    """Compute LM head logits in FP32 (`C=1` or `C=K+1`) with zero full-vocab weight duplication.

    Matches `triton_turboquant_attn._compute_lm_logits`: runs native `head(h_top)` (avoiding a
    multi-GiB `head.weight.float()` copy on 262K-vocab Gemma-4!) then upcasts logits to FP32 and
    applies optional Gemma-4 softcap.
    """
    import torch
    import torch.nn.functional as F
    from kvhawk import gemma4_1m_yarn_delta_pt as YD

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
    if head is not None:
        logits = head(h_top)
    else:
        tm = YD.get_text_model(base)
        logits = F.linear(h_top, tm.embed_tokens.weight)
    logits = logits.float()
    if softcap is not None:
        sc = float(softcap)
        logits = torch.tanh(logits / sc) * sc
    return logits


def _sliding_attention_exact(
    q: Any,
    ku: Any,
    vu: Any,
    *,
    scale: float,
    causal_from_end: bool,
    sliding_window: int | None,
    use_bf16_dot: bool | None,
) -> Any:
    """Exact sliding-window attention ensuring bit-identical C=1 vs C=K+1 math under BF16.

    `YD._tiled_online_attention` dispatches `C == 1` to `F.scaled_dot_product_attention` while
    `C > 1` runs BF16 `torch.bmm(p.to(bf16), v_blk)`, introducing ~0.03125 output drift that flips
    1-bit QJL signs and causes BF16 Gate A3 token drift. For small-batch greedy decode/verify
    (`use_bf16_dot is False` and `C <= 65`, `K_len <= 16384`), compute sliding attention in FP32
    SDPA so `C == 1` and `C = K + 1` match to 0.000000 max diff.
    """
    import torch
    import torch.nn.functional as F
    from kvhawk import gemma4_1m_yarn_delta_pt as YD

    _, H_q, C, _ = q.shape
    H_kv = int(ku.shape[1])
    K_len = int(ku.shape[2])
    n_rep = H_q // H_kv
    if use_bf16_dot is False and C <= 65 and K_len <= 16384:
        orig_dtype = q.dtype
        qf = q.float()
        kf = ku.float()
        vf = vu.float()
        if n_rep > 1:
            kf = kf.repeat_interleave(n_rep, dim=1)
            vf = vf.repeat_interleave(n_rep, dim=1)
        prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
        if q.is_cuda and prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            scores = torch.matmul(qf, kf.transpose(-1, -2)) * float(scale)
            if not (C == 1 and not causal_from_end):
                q_pos = torch.arange(K_len - C, K_len, device=q.device)[:, None]
                k_pos = torch.arange(0, K_len, device=q.device)[None, :]
                valid = k_pos <= q_pos
                if sliding_window is not None:
                    valid = valid & (k_pos > q_pos - int(sliding_window))
                scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
            out = torch.matmul(probs, vf)
        finally:
            if q.is_cuda and prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
        return out.to(orig_dtype)

    return YD._tiled_online_attention(
        q,
        ku,
        vu,
        scale=scale,
        causal_from_end=causal_from_end,
        sliding_window=sliding_window,
    )


def _run_chunk_lower_unified(
    tm: Any,
    tc: Any,
    kv_split: int,
    cache: Any,
    chunk_ids: Any,
    start_pos: int,
    *,
    need_shared_kv: bool = True,
    use_bf16_dot: bool | None = None,
    router_min_gap: Any | None = None,
):
    """Run causal lower layers (`0..kv_split-1`) over `PreallocTurboQuantKVCache` OR `TwoPointerModelKVCache`."""
    import torch
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
    from kvhawk import triton_turboquant_attn as TTQ

    is_twoptr = isinstance(cache, TwoPointerModelKVCache)
    C = int(chunk_ids.shape[1])
    device = chunk_ids.device
    pos_ids = torch.arange(start_pos, start_pos + C, dtype=torch.long, device=device).unsqueeze(0)
    h = tm.embed_tokens(chunk_ids)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(chunk_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}
    shared_kv = UserDict()

    for li in range(kv_split):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pos_embs[ltype]
        residual = h
        h_norm = layer.input_layernorm(h)

        q = attn.q_proj(h_norm).view(1, C, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

        k = attn.k_proj(h_norm).view(1, C, -1, attn.head_dim)
        v = attn.v_proj(h_norm).view(1, C, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k
        k = apply_rotary_pos_emb(attn.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(v).transpose(1, 2)

        if ltype == "sliding_attention":
            ka, va = cache.update(li, k, v)
            sw = int(tc.sliding_window)
            if need_shared_kv and getattr(attn, "store_full_length_kv", False):
                win_len = sw if C == 1 else (sw + C - 1)
                shared_kv[ltype] = (ka[:, :, -win_len:, :], va[:, :, -win_len:, :])
            ku, vu = (ka[:, :, -sw:, :], va[:, :, -sw:, :]) if C == 1 else (ka, va)
            attn_out = _sliding_attention_exact(
                q,
                ku,
                vu,
                scale=float(attn.scaling),
                causal_from_end=(C > 1),
                sliding_window=(sw if C > 1 else None),
                use_bf16_dot=use_bf16_dot,
            )
        elif is_twoptr:
            handle = cache.update(li, k, v)
            if need_shared_kv and getattr(attn, "store_full_length_kv", False):
                shared_kv[ltype] = ("twoptr", handle)
            attn_out = handle.verify_attention(
                q,
                scale=float(attn.scaling),
                causal_from_end=(C > 1),
                use_bf16_dot=use_bf16_dot,
            )
        else:
            k_pkg, v_pkg = cache.update(li, k, v)
            codec = cache.codecs[li]
            k_mode = getattr(cache, "k_codec_mode", None)
            keep_live = bool(getattr(cache, "keep_bf16_live", False))
            bf16_k, bf16_v = cache.get_bf16_live_views(li) if keep_live else (None, None)
            if need_shared_kv and getattr(attn, "store_full_length_kv", False):
                shared_kv[ltype] = (k_pkg, v_pkg, codec, k_mode, bf16_k, bf16_v)
            if keep_live:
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
        h = TTQ._run_layer_ffn_and_moe(layer, h, router_min_gap=router_min_gap)
        if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    cache.seq_len = start_pos + C
    return h, shared_kv, pli_all, pos_embs


def _run_upper_batch_unified(
    tm: Any,
    tc: Any,
    kv_split: int,
    n_layers: int,
    h_batch: Any,
    shared_kv: Any,
    pli_batch: Any,
    pe_batch: dict[str, Any],
    *,
    use_bf16_dot: bool | None = None,
    router_min_gap: Any | None = None,
) -> Any:
    """Run upper layers (`kv_split..n_layers-1`) supporting both Prealloc and TwoPointer shared KV."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
    from kvhawk import triton_turboquant_attn as TTQ

    if kv_split >= n_layers:
        return tm.norm(h_batch)

    C = int(h_batch.shape[1])
    sw = int(tc.sliding_window)
    h = h_batch
    for li in range(kv_split, n_layers):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pe_batch[ltype]
        residual = h
        q = attn.q_proj(layer.input_layernorm(h)).view(1, C, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        if ltype == "sliding_attention":
            ka, va = shared_kv[ltype]
            win_len = sw if C == 1 else (sw + C - 1)
            if ka.shape[2] > win_len:
                ka, va = ka[:, :, -win_len:, :], va[:, :, -win_len:, :]
            attn_out = _sliding_attention_exact(
                q,
                ka,
                va,
                scale=float(attn.scaling),
                causal_from_end=(C > 1),
                sliding_window=(sw if C > 1 else None),
                use_bf16_dot=use_bf16_dot,
            )
        else:
            entry = shared_kv[ltype]
            if isinstance(entry, tuple) and len(entry) == 2 and entry[0] == "twoptr":
                handle = entry[1]
                attn_out = handle.verify_attention(
                    q,
                    scale=float(attn.scaling),
                    causal_from_end=(C > 1),
                    use_bf16_dot=use_bf16_dot,
                )
            else:
                if len(entry) >= 6:
                    k_pkg, v_pkg, codec, k_mode, bf16_k, bf16_v = entry[:6]
                else:
                    k_pkg, v_pkg, codec = entry[:3]
                    k_mode, bf16_k, bf16_v = None, None, None
                if bf16_k is not None:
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
        h = TTQ._run_layer_ffn_and_moe(layer, h, router_min_gap=router_min_gap)
        if pli_batch is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_batch[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar
    return tm.norm(h)


def _eval_exact_c1_fp32_logits_at_step(
    model: Any,
    tm: Any,
    tc: Any,
    kv_split: int,
    n_layers: int,
    cache: Any,
    tok_id: int,
    *,
    snap_len: int,
    step_j: int,
    chunk_len: int,
    softcap: float | None,
    commit_kv: bool = True,
) -> Any:
    """Near-tie GEMV/GEMM precision guard: exact `C=1` FP32 re-evaluation at `snap_len + step_j`.

    Recomputes the single token slot at `pos_abs = snap_len + step_j` (O(1) memory, zero Pool 0
    touch) using exact `C=1` GEMV + FP32 Split-K attention + FP32 `lm_head`. When `commit_kv=True`
    (the default during speculative verification, where `step_j <= last_eval_j` is guaranteed to be
    kept by `n_keep = last_eval_j + 1`), commits the exact `C=1` K/V slot into the staged sliding
    and global/Pool-1 buffers so subsequent steps do not inherit drifted `C=K+1` GEMM K/V state
    (while restoring `pool1.seq_len` so `truncate_after_verify_o1` cursor invariants stay exact).
    """
    import torch
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
    from kvhawk import gemma4_1m_yarn_delta_pt as YD
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.triton_twoptr_attn import PackedKVSlab, twoptr_decode_attention_triton

    pos_abs = int(snap_len) + int(step_j)
    device = cache.device
    sw = int(tc.sliding_window)
    tok_t = torch.tensor([[int(tok_id)]], dtype=torch.long, device=device)
    pos_ids = torch.tensor([[pos_abs]], dtype=torch.long, device=device)

    h = tm.embed_tokens(tok_t)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(tok_t, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}

    is_twoptr = isinstance(cache, TwoPointerModelKVCache)
    shared_kv = UserDict()
    restorers: list[Callable[[], None]] = []

    try:
        for li in range(kv_split):
            layer = tm.layers[li]
            attn = layer.self_attn
            ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]
            residual = h
            h_norm = layer.input_layernorm(h)

            q = attn.q_proj(h_norm).view(1, 1, -1, attn.head_dim)
            q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

            k = attn.k_proj(h_norm).view(1, 1, -1, attn.head_dim)
            v = attn.v_proj(h_norm).view(1, 1, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k
            k = apply_rotary_pos_emb(attn.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v = attn.v_norm(v).transpose(1, 2)

            if ltype == "sliding_attention":
                staged_k = cache.slide_k[li]
                staged_v = cache.slide_v[li]
                prefix_end = int(staged_k.shape[2]) - int(chunk_len) + int(step_j)
                prefix_start = max(0, prefix_end - (sw - 1))
                if prefix_end > prefix_start:
                    ku = torch.cat([staged_k[:, :, prefix_start:prefix_end, :], k], dim=2)
                    vu = torch.cat([staged_v[:, :, prefix_start:prefix_end, :], v], dim=2)
                else:
                    ku, vu = k, v
                if commit_kv and 0 <= prefix_end < int(staged_k.shape[2]):
                    staged_k[:, :, prefix_end : prefix_end + 1, :].copy_(k.to(dtype=staged_k.dtype))
                    staged_v[:, :, prefix_end : prefix_end + 1, :].copy_(v.to(dtype=staged_v.dtype))
                if getattr(attn, "store_full_length_kv", False):
                    shared_kv[ltype] = (ku, vu)
                attn_out = _sliding_attention_exact(
                    q,
                    ku,
                    vu,
                    scale=float(attn.scaling),
                    causal_from_end=False,
                    sliding_window=None,
                    use_bf16_dot=False,
                )
            elif not is_twoptr:
                codec = cache.codecs[li]
                k_mode = getattr(cache, "k_codec_mode", "2b_qjl")
                if getattr(cache, "keep_bf16_live", False):
                    live_len = int(cache.bf16_live_len.get(li, 0))
                    live_idx = live_len - int(chunk_len) + int(step_j)
                    assert 0 <= live_idx < live_len, (
                        f"keep_bf16_live C=1 index out of bounds on layer {li}: "
                        f"live_idx={live_idx}, live_len={live_len}, chunk_len={chunk_len}, step_j={step_j}"
                    )
                    lk = cache.bf16_live_k[li]
                    lv = cache.bf16_live_v[li]
                    if not commit_kv:
                        saved_lk = lk[:, :, live_idx : live_idx + 1, :].clone()
                        saved_lv = lv[:, :, live_idx : live_idx + 1, :].clone()

                        def _make_live_restorer(_lk=lk, _lv=lv, _sk=saved_lk, _sv=saved_lv, _idx=live_idx):
                            def _restore():
                                _lk[:, :, _idx : _idx + 1, :].copy_(_sk)
                                _lv[:, :, _idx : _idx + 1, :].copy_(_sv)
                            return _restore

                        restorers.append(_make_live_restorer())
                    lk[:, :, live_idx : live_idx + 1, :].copy_(k.to(dtype=lk.dtype))
                    lv[:, :, live_idx : live_idx + 1, :].copy_(v.to(dtype=lv.dtype))
                    bf16_k_view = lk[:, :, : live_idx + 1, :]
                    bf16_v_view = lv[:, :, : live_idx + 1, :]
                    k_pkg, v_pkg = cache.get_global_views(li)
                    if getattr(attn, "store_full_length_kv", False):
                        shared_kv[ltype] = (k_pkg, v_pkg, codec, k_mode, bf16_k_view, bf16_v_view)
                    attn_out = TTQ.turboquant_attention_with_bf16_live(
                        q,
                        k_pkg,
                        v_pkg,
                        codec,
                        bf16_k_view,
                        bf16_v_view,
                        scale=float(attn.scaling),
                        causal_from_end=False,
                        use_bf16_dot=False,
                        k_codec_mode=k_mode,
                    )
                else:
                    bk = cache.buf_k[li]
                    bv = cache.buf_v[li]
                    if not commit_kv:
                        saved_k = {fk: t[:, :, pos_abs : pos_abs + 1, :].clone() for fk, t in bk.items()}
                        saved_v = {fv: t[:, :, pos_abs : pos_abs + 1, :].clone() for fv, t in bv.items()}

                        def _make_prealloc_restorer(_bk=bk, _bv=bv, _sk=saved_k, _sv=saved_v, _pos=pos_abs):
                            def _restore():
                                for fk, val in _sk.items():
                                    _bk[fk][:, :, _pos : _pos + 1, :].copy_(val)
                                for fv, val in _sv.items():
                                    _bv[fv][:, :, _pos : _pos + 1, :].copy_(val)
                            return _restore

                        restorers.append(_make_prealloc_restorer())
                    if k_mode == "pure3b_lloyd_max":
                        kp1 = TTQ.quantize_keys_pure3b_lloyd_max(k, codec)
                    else:
                        kp1 = codec.quantize_keys(k)
                    vp1 = codec.quantize_values(v)
                    for fk, val in kp1.items():
                        bk[fk][:, :, pos_abs : pos_abs + 1, :].copy_(val)
                    for fv, val in vp1.items():
                        bv[fv][:, :, pos_abs : pos_abs + 1, :].copy_(val)
                    k_view = {fk: t[:, :, : pos_abs + 1, :] for fk, t in bk.items()}
                    v_view = {fv: t[:, :, : pos_abs + 1, :] for fv, t in bv.items()}
                    if getattr(attn, "store_full_length_kv", False):
                        shared_kv[ltype] = (k_view, v_view, codec, k_mode, None, None)
                    attn_out = TTQ.turboquant_attention_triton(
                        q, k_view, v_view, codec, scale=float(attn.scaling),
                        causal_from_end=False, use_bf16_dot=False, k_codec_mode=k_mode,
                    )
            else:
                handle = cache.handles[li]
                p1 = handle.pool1
                p1_idx = pos_abs - int(handle.pool0.seq_len)
                assert p1_idx >= 0, "Cannot C=1 re-evaluate inside immutable Pool 0"
                orig_p1_len = int(p1.seq_len)
                if isinstance(p1, PackedKVSlab):
                    if commit_kv:
                        def _make_p1_len_restorer(_p1=p1, _olen=orig_p1_len):
                            def _restore():
                                _p1.seq_len = _olen
                            return _restore
                        restorers.append(_make_p1_len_restorer())
                    else:
                        saved_k = {
                            "k_idx": p1.k_idx[:, :, p1_idx : p1_idx + 1, :].clone(),
                            "k_qjl": p1.k_qjl[:, :, p1_idx : p1_idx + 1, :].clone(),
                            "k_norm": p1.k_norm[:, :, p1_idx : p1_idx + 1, :].clone(),
                            "r_norm": p1.r_norm[:, :, p1_idx : p1_idx + 1, :].clone(),
                        }
                        saved_v = (
                            None
                            if p1.k_eq_v
                            else {
                                "v_idx": p1.v_idx[:, :, p1_idx : p1_idx + 1, :].clone(),
                                "v_norm": p1.v_norm[:, :, p1_idx : p1_idx + 1, :].clone(),
                            }
                        )

                        def _make_p1_packed_restorer(_p1=p1, _idx=p1_idx, _olen=orig_p1_len, _sk=saved_k, _sv=saved_v):
                            def _restore():
                                _p1.k_idx[:, :, _idx : _idx + 1, :].copy_(_sk["k_idx"])
                                _p1.k_qjl[:, :, _idx : _idx + 1, :].copy_(_sk["k_qjl"])
                                _p1.k_norm[:, :, _idx : _idx + 1, :].copy_(_sk["k_norm"])
                                _p1.r_norm[:, :, _idx : _idx + 1, :].copy_(_sk["r_norm"])
                                if _sv is not None and _p1.v_idx is not None and _p1.v_norm is not None:
                                    _p1.v_idx[:, :, _idx : _idx + 1, :].copy_(_sv["v_idx"])
                                    _p1.v_norm[:, :, _idx : _idx + 1, :].copy_(_sv["v_norm"])
                                _p1.seq_len = _olen
                            return _restore

                        restorers.append(_make_p1_packed_restorer())
                    kp1 = handle.codec.quantize_keys(k)
                    p1.k_idx[:, :, p1_idx : p1_idx + 1, :].copy_(kp1["idx_p"])
                    p1.k_qjl[:, :, p1_idx : p1_idx + 1, :].copy_(kp1["qjl_p"])
                    p1.k_norm[:, :, p1_idx : p1_idx + 1, :].copy_(kp1["k_norm"])
                    p1.r_norm[:, :, p1_idx : p1_idx + 1, :].copy_(kp1["r_norm"])
                    if not p1.k_eq_v and p1.v_idx is not None and p1.v_norm is not None:
                        vp1 = handle.codec.quantize_values(v)
                        p1.v_idx[:, :, p1_idx : p1_idx + 1, :].copy_(vp1["idx_p"])
                        p1.v_norm[:, :, p1_idx : p1_idx + 1, :].copy_(vp1["v_norm"])
                    p1.seq_len = p1_idx + 1
                else:
                    if commit_kv:
                        def _make_p1_dense_len_restorer(_p1=p1, _olen=orig_p1_len):
                            def _restore():
                                _p1.seq_len = _olen
                            return _restore
                        restorers.append(_make_p1_dense_len_restorer())
                    else:
                        saved_k_t = p1.k[:, :, p1_idx : p1_idx + 1, :].clone()
                        saved_v_t = None if (p1.k_eq_v or p1.v is None) else p1.v[:, :, p1_idx : p1_idx + 1, :].clone()

                        def _make_p1_dense_restorer(_p1=p1, _idx=p1_idx, _olen=orig_p1_len, _sk=saved_k_t, _sv=saved_v_t):
                            def _restore():
                                _p1.k[:, :, _idx : _idx + 1, :].copy_(_sk)
                                if _sv is not None and _p1.v is not None:
                                    _p1.v[:, :, _idx : _idx + 1, :].copy_(_sv)
                                _p1.seq_len = _olen
                            return _restore

                        restorers.append(_make_p1_dense_restorer())
                    p1.k[:, :, p1_idx : p1_idx + 1, :].copy_(k.to(dtype=p1.k.dtype))
                    if not p1.k_eq_v and p1.v is not None:
                        p1.v[:, :, p1_idx : p1_idx + 1, :].copy_(v.to(dtype=p1.v.dtype))
                    p1.seq_len = p1_idx + 1

                if getattr(attn, "store_full_length_kv", False):
                    shared_kv[ltype] = ("twoptr", handle)
                attn_out = twoptr_decode_attention_triton(
                    q,
                    handle.pool0,
                    handle.pool1,
                    handle.codec,
                    scale=float(attn.scaling),
                    use_bf16_dot=False,
                )

            attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
            h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            h = TTQ._run_layer_ffn_and_moe(layer, h)
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                residual = h
                h = residual + layer.post_per_layer_input_norm(
                    layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
                )
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        h_top = _run_upper_batch_unified(
            tm, tc, kv_split, n_layers, h, shared_kv, pli_all, pos_embs, use_bf16_dot=False,
        )
        return _compute_exact_fp32_logits(model, h_top, softcap)[0, 0]
    finally:
        for restore_fn in reversed(restorers):
            restore_fn()


def _prefill_unified(
    model: Any,
    tm: Any,
    tc: Any,
    kv_split: int,
    cache: Any,
    input_ids: Any,
    *,
    chunk_size: int = 2048,
    need_final_logits_state: bool = False,
    use_bf16_dot: bool | None = None,
) -> dict[str, Any]:
    import torch

    T_add = int(input_ids.shape[1])
    start_base = int(cache.seq_len)
    t0 = time.perf_counter()
    h_c = shared_kv = pli_c = pe_c = None
    for s in range(0, T_add, chunk_size):
        e = min(T_add, s + chunk_size)
        is_last = (e >= T_add) and need_final_logits_state
        h_c, shared_kv, pli_c, pe_c = _run_chunk_lower_unified(
            tm,
            tc,
            kv_split,
            cache,
            input_ids[:, s:e],
            start_pos=start_base + s,
            need_shared_kv=is_last,
            use_bf16_dot=use_bf16_dot,
        )
    if input_ids.is_cuda:
        torch.cuda.synchronize()
    return {
        "prefill_s": time.perf_counter() - t0,
        "h_last": h_c[:, -1:, :] if need_final_logits_state and h_c is not None else None,
        "shared_kv": shared_kv if need_final_logits_state else None,
        "pli_last": (pli_c[:, -1:, :, :] if (need_final_logits_state and pli_c is not None) else None),
        "pe_last": (
            {lt: (c[:, -1:, :], sn[:, -1:, :]) for lt, (c, sn) in pe_c.items()}
            if need_final_logits_state and pe_c is not None
            else None
        ),
    }


def greedy_1by1_generate_triton(
    model: Any,
    cache: Any,
    prompt_ids: Sequence[int] | Any,
    *,
    max_new_tokens: int = 64,
    eos_ids: set[int] | Iterable[int] | None = None,
    chunk_size: int = 2048,
    use_bf16_dot: bool | None = False,
) -> dict[str, Any]:
    """Exact 1-by-1 baseline greedy decode supporting both `PreallocTurboQuantKVCache` and `TwoPointerModelKVCache`."""
    import torch
    from kvhawk import gemma4_1m_yarn_delta_pt as YD

    with torch.no_grad():
        tm = YD.get_text_model(model)
        tc = tm.config
        kv_split = int(YD.get_kv_split_index(model))
        n_layers = int(tc.num_hidden_layers)
        softcap = getattr(tc, "final_logit_softcapping", None)
        device = cache.device
        is_cuda = device.type == "cuda"
        eos_set = set(int(x) for x in eos_ids) if eos_ids is not None else set()

        if isinstance(prompt_ids, torch.Tensor):
            p_list = [int(x) for x in prompt_ids.reshape(-1).tolist()]
        else:
            p_list = [int(x) for x in prompt_ids]
        assert len(p_list) >= 1, "prompt_ids must contain at least 1 token"

        # Prefill prompt[:-1] then run prompt[-1] with C=1 so every generated token uses identical C=1 geometry
        t_pref0 = time.perf_counter()
        if len(p_list) > 1:
            p_t = torch.tensor([p_list[:-1]], dtype=torch.long, device=device)
            _prefill_unified(
                model, tm, tc, kv_split, cache, p_t,
                chunk_size=chunk_size, need_final_logits_state=False, use_bf16_dot=use_bf16_dot,
            )
        if is_cuda:
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pref0

        t_dec0 = time.perf_counter()
        generated: list[int] = []
        pending_tok = int(p_list[-1])
        passes = 0
        while len(generated) < max_new_tokens:
            tok_t = torch.tensor([[pending_tok]], dtype=torch.long, device=device)
            h_d, skv_d, pli_d, pe_d = _run_chunk_lower_unified(
                tm, tc, kv_split, cache, tok_t,
                start_pos=int(cache.seq_len), need_shared_kv=True, use_bf16_dot=use_bf16_dot,
            )
            h_top = _run_upper_batch_unified(
                tm, tc, kv_split, n_layers, h_d, skv_d, pli_d, pe_d, use_bf16_dot=use_bf16_dot,
            )
            lg = _compute_exact_fp32_logits(model, h_top, softcap)[0, 0]
            next_id = int(torch.argmax(lg).item())
            generated.append(next_id)
            passes += 1
            if next_id in eos_set or len(generated) >= max_new_tokens:
                break
            pending_tok = next_id

        if is_cuda:
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec0
        tok_per_s = (len(generated) / dec_s) if dec_s > 0 else 0.0
        return {
            "generated_ids": generated,
            "prefill_s": round(prefill_s, 4),
            "decode_s": round(dec_s, 4),
            "tok_per_s": round(tok_per_s, 2),
            "forward_passes": passes,
            "total_tokens_seen": int(cache.seq_len),
            "kv_cache_mib": round(cache.memory_mib(), 2),
        }


def speculative_block_generate_triton(
    model: Any,
    cache: Any,
    prompt_ids: Sequence[int] | Any,
    drafter: ActiveCartridgeSuffixDrafter,
    *,
    max_new_tokens: int = 64,
    max_draft_k: int = 32,
    temperature: float = 0.0,
    near_tie_margin: float = 1e-3,
    router_near_tie_margin: float = 0.0,
    eos_ids: set[int] | Iterable[int] | None = None,
    chunk_size: int = 2048,
    use_bf16_dot: bool | None = None,
    baseline_ids: Sequence[int] | None = None,
    baseline_tok_per_s: float | None = None,
    verify_against_baseline: bool = False,
    reset_drafter_tail: bool = True,
    forced_draft_fn: Callable[[list[int], int], list[int]] | None = None,
    adaptive_policy: AdaptiveMoEDraftPolicy | None = None,
) -> dict[str, Any]:
    """Cartridge-backed block speculative decoding with true O(1) zero-FLOP rollback and Gate A3 parity.

    Supports both `PreallocTurboQuantKVCache` (`E2B` `K!=V` and `26B-A4B` `K==V` 30-layer MoE)
    and `TwoPointerModelKVCache` (`TwoPointerKVCacheHandle` Pool 1 truncation with Pool 0
    `data_ptr()` strictly unchanged).
    """
    import torch
    from kvhawk import gemma4_1m_yarn_delta_pt as YD

    if float(temperature) < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

    with torch.no_grad():
        tm = YD.get_text_model(model)
        tc = tm.config
        kv_split = int(YD.get_kv_split_index(model))
        n_layers = int(tc.num_hidden_layers)
        softcap = getattr(tc, "final_logit_softcapping", None)
        device = cache.device
        is_cuda = device.type == "cuda"
        eos_set = set(int(x) for x in eos_ids) if eos_ids is not None else set()

        if isinstance(prompt_ids, torch.Tensor):
            p_list = [int(x) for x in prompt_ids.reshape(-1).tolist()]
        else:
            p_list = [int(x) for x in prompt_ids]
        assert len(p_list) >= 1, "prompt_ids must contain at least 1 token"

        # Optional internal baseline check (runs on a clean snapshot before speculative decode)
        measured_baseline_ids = list(baseline_ids) if baseline_ids is not None else None
        measured_baseline_tps = float(baseline_tok_per_s) if baseline_tok_per_s is not None else None
        if verify_against_baseline and measured_baseline_ids is None:
            pre_snap = cache.snapshot_state()
            base_res = greedy_1by1_generate_triton(
                model,
                cache,
                p_list,
                max_new_tokens=max_new_tokens,
                eos_ids=eos_set,
                chunk_size=chunk_size,
                use_bf16_dot=(False if temperature == 0.0 else use_bf16_dot),
            )
            measured_baseline_ids = list(base_res["generated_ids"])
            measured_baseline_tps = float(base_res["tok_per_s"])
            cache.restore_state(pre_snap)

        is_twoptr = isinstance(cache, TwoPointerModelKVCache)
        pool0_ptrs_initial = cache.pool0_data_ptrs() if is_twoptr else None

        # Prefill prompt[:-1] once; feed prompt[-1] as the first verify anchor
        t_pref0 = time.perf_counter()
        if len(p_list) > 1:
            p_t = torch.tensor([p_list[:-1]], dtype=torch.long, device=device)
            _prefill_unified(
                model, tm, tc, kv_split, cache, p_t,
                chunk_size=chunk_size,
                need_final_logits_state=False,
                use_bf16_dot=(False if temperature == 0.0 else use_bf16_dot),
            )
        if is_cuda:
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pref0

        if reset_drafter_tail:
            drafter.reset_tail(p_list)
        else:
            drafter.extend_tail(p_list)

        lat_start_idx = len(drafter.lookup_latencies_us)
        t_dec0 = time.perf_counter()

        gen: list[int] = []
        pending_tok = int(p_list[-1])
        verify_passes = 0
        fallback_1tok_passes = 0
        drafted_tot = 0
        accepted_tot = 0
        rollback_events = 0
        recomputed_lower_tokens = 0
        near_tie_guards_triggered = 0
        step_sources: dict[str, int] = {"kvlayer": 0, "active_tail": 0, "kvimage": 0, "miss": 0}
        temp_val = float(temperature)
        nt_margin = float(near_tie_margin)
        rt_margin = float(router_near_tie_margin)
        has_moe = bool(getattr(tc, "enable_moe_block", False))

        while len(gen) < max_new_tokens:
            rem = max_new_tokens - len(gen)
            step_max_k = min(int(max_draft_k), max(0, rem - 1))

            if forced_draft_fn is not None:
                t_d0 = time.perf_counter_ns()
                draft = list(forced_draft_fn(gen, step_max_k))[:step_max_k]
                drafter.lookup_latencies_us.append((time.perf_counter_ns() - t_d0) / 1000.0)
                d_source = "forced"
            elif step_max_k > 0:
                d_res = drafter.draft_with_meta(max_k=step_max_k)
                draft = d_res.tokens
                d_source = d_res.source
                if adaptive_policy is not None and draft:
                    k_dyn = adaptive_policy.select_k(
                        d_res.matched_n,
                        source=d_source,
                        max_allowed_k=step_max_k,
                    )
                    draft = draft[:k_dyn]
                step_sources[d_source] = step_sources.get(d_source, 0) + 1
            else:
                draft = []
                d_source = "miss"

            # Never feed an EOS token into the speculative verify chunk (avoids wasted slot & rollback)
            if draft and eos_set:
                for idx_e, dt in enumerate(draft):
                    if dt in eos_set:
                        draft = draft[:idx_e]
                        break

            # Zero-overhead 1-token fallback on miss (no staging, no rollback needed)
            if not draft:
                fallback_1tok_passes += 1
                step_bf16 = False if temp_val == 0.0 else use_bf16_dot
                tok_t = torch.tensor([[pending_tok]], dtype=torch.long, device=device)
                h_d, skv_d, pli_d, pe_d = _run_chunk_lower_unified(
                    tm, tc, kv_split, cache, tok_t,
                    start_pos=int(cache.seq_len), need_shared_kv=True, use_bf16_dot=step_bf16,
                )
                h_top = _run_upper_batch_unified(
                    tm, tc, kv_split, n_layers, h_d, skv_d, pli_d, pe_d, use_bf16_dot=step_bf16,
                )
                lg = _compute_exact_fp32_logits(model, h_top, softcap)[0, 0]
                verify_passes += 1
                if temp_val == 0.0:
                    pred = int(torch.argmax(lg).item())
                else:
                    probs = torch.softmax(lg / temp_val, dim=-1)
                    pred = int(torch.multinomial(probs, num_samples=1).item())
                gen.append(pred)
                drafter.append_tail_token(pred)
                if pred in eos_set or len(gen) >= max_new_tokens:
                    break
                pending_tok = pred
                continue

            # Speculative parallel causal verify pass (`C = K + 1`, NEVER paste raw KV!)
            drafted_tot += len(draft)
            chunk = [pending_tok] + list(draft)
            C = len(chunk)

            # LOCK 2: enforce use_bf16_dot=False for small-batch greedy verification (K <= 64 -> C = K + 1 <= 65)
            step_bf16 = False if (temp_val == 0.0 and C <= 65) else use_bf16_dot
            snap_len = cache.begin_verify_staging(max_draft_k=len(draft))
            try:
                inp = torch.tensor([chunk], dtype=torch.long, device=device)
                router_min_gap_t = (
                    torch.full((C,), float("inf"), dtype=torch.float32, device=device)
                    if (temp_val == 0.0 and has_moe and rt_margin > 0.0)
                    else None
                )
                h_c, shared_kv, pli_c, pe_c = _run_chunk_lower_unified(
                    tm, tc, kv_split, cache, inp,
                    start_pos=snap_len, need_shared_kv=True, use_bf16_dot=step_bf16,
                    router_min_gap=router_min_gap_t,
                )
                h_top = _run_upper_batch_unified(
                    tm, tc, kv_split, n_layers, h_c, shared_kv, pli_c, pe_c, use_bf16_dot=step_bf16,
                    router_min_gap=router_min_gap_t,
                )
                lg_batch = _compute_exact_fp32_logits(model, h_top, softcap)[0]  # (C, V) FP32
                router_gaps = router_min_gap_t.detach().cpu().tolist() if router_min_gap_t is not None else None
                verify_passes += 1

                all_ok = True
                n_matched = 0
                last_eval_j = 0
                stop_now = False

                for j, d_tok in enumerate(draft):
                    last_eval_j = j
                    lg_row = lg_batch[j]
                    if temp_val == 0.0:
                        is_near_tie, pred, _gap = check_near_tie_margin(lg_row, margin=nt_margin)
                        if (not is_near_tie) and (router_gaps is not None) and (router_gaps[j] < rt_margin):
                            is_near_tie = True
                        if is_near_tie:
                            near_tie_guards_triggered += 1
                            lg_c1 = _eval_exact_c1_fp32_logits_at_step(
                                model, tm, tc, kv_split, n_layers, cache,
                                tok_id=chunk[j],
                                snap_len=snap_len,
                                step_j=j,
                                chunk_len=C,
                                softcap=softcap,
                            )
                            pred = int(torch.argmax(lg_c1).item())
                    else:
                        probs = torch.softmax(lg_row / temp_val, dim=-1)
                        pred = int(torch.multinomial(probs, num_samples=1).item())

                    gen.append(pred)
                    drafter.append_tail_token(pred)
                    if pred == d_tok:
                        n_matched += 1
                        accepted_tot += 1
                        if pred in eos_set or len(gen) >= max_new_tokens:
                            all_ok = False
                            stop_now = True
                            break
                    else:
                        all_ok = False
                        if pred in eos_set or len(gen) >= max_new_tokens:
                            stop_now = True
                        break

                if all_ok and len(gen) < max_new_tokens:
                    bonus_j = len(draft)
                    last_eval_j = bonus_j
                    lg_b = lg_batch[bonus_j]
                    if temp_val == 0.0:
                        is_near_tie, bonus, _gap = check_near_tie_margin(lg_b, margin=nt_margin)
                        if (not is_near_tie) and (router_gaps is not None) and (router_gaps[bonus_j] < rt_margin):
                            is_near_tie = True
                        if is_near_tie:
                            near_tie_guards_triggered += 1
                            lg_c1 = _eval_exact_c1_fp32_logits_at_step(
                                model, tm, tc, kv_split, n_layers, cache,
                                tok_id=chunk[bonus_j],
                                snap_len=snap_len,
                                step_j=bonus_j,
                                chunk_len=C,
                                softcap=softcap,
                            )
                            bonus = int(torch.argmax(lg_c1).item())
                    else:
                        probs = torch.softmax(lg_b / temp_val, dim=-1)
                        bonus = int(torch.multinomial(probs, num_samples=1).item())
                    gen.append(bonus)
                    drafter.append_tail_token(bonus)
                    if bonus in eos_set or len(gen) >= max_new_tokens:
                        stop_now = True

                # LOCK 1: True O(1) zero-FLOP cursor/slice rollback (`recomputed_lower_tokens == 0`)
                # Exact tokens consumed into KV cache = `last_eval_j + 1` (matches 1-by-1 `P + len(gen) - 1`).
                if adaptive_policy is not None:
                    adaptive_policy.observe(len(draft), n_matched)
                n_keep = last_eval_j + 1
                rb = cache.truncate_after_verify_o1(snap_len=snap_len, n_keep=n_keep, chunk_len=C)
                recomputed_lower_tokens += int(rb["recomputed_lower_tokens"])
                if rb["n_reject"] > 0:
                    rollback_events += 1
            except Exception:
                cache.end_verify_staging()
                raise

            if stop_now or not gen or gen[-1] in eos_set or len(gen) >= max_new_tokens:
                break
            pending_tok = gen[-1]

        if is_cuda:
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec0

        assert recomputed_lower_tokens == 0, f"LOCK 1 VIOLATION: recomputed_lower_tokens={recomputed_lower_tokens}"
        assert drafter.stale_tombstone_drafts == 0, (
            f"LOCK 3 VIOLATION: stale_tombstone_drafts={drafter.stale_tombstone_drafts}"
        )
        if is_twoptr and pool0_ptrs_initial is not None:
            assert cache.pool0_data_ptrs() == pool0_ptrs_initial, (
                "LOCK 1 VIOLATION: TwoPointerKVCacheHandle Pool 0 data_ptr() changed!"
            )

        run_lats = drafter.lookup_latencies_us[lat_start_idx:]
        draft_lookup_us_p50 = float(statistics.median(run_lats)) if run_lats else 0.0
        if run_lats:
            s_lats = sorted(run_lats)
            draft_lookup_us_p95 = float(s_lats[min(len(s_lats) - 1, int(0.95 * (len(s_lats) - 1)))])
        else:
            draft_lookup_us_p95 = 0.0

        alpha_bar = float(len(gen)) / float(max(1, verify_passes))
        acceptance_rate = (float(accepted_tot) / float(drafted_tot)) if drafted_tot > 0 else 0.0
        tok_per_s = (float(len(gen)) / dec_s) if dec_s > 0 else 0.0
        speedup_vs_1by1 = (
            round(tok_per_s / measured_baseline_tps, 4)
            if (measured_baseline_tps is not None and measured_baseline_tps > 0.0)
            else None
        )
        exact_token_match = (gen == measured_baseline_ids) if measured_baseline_ids is not None else None

        return {
            "schema": BLOCK_SPEC_SCHEMA,
            "generated_ids": gen,
            "alpha_bar": round(alpha_bar, 4),
            "acceptance_rate": round(acceptance_rate, 4),
            "draft_lookup_us_p50": round(draft_lookup_us_p50, 3),
            "draft_lookup_us_p95": round(draft_lookup_us_p95, 3),
            "verify_passes": int(verify_passes),
            "fallback_1tok_passes": int(fallback_1tok_passes),
            "drafted_tokens": int(drafted_tot),
            "accepted_draft_tokens": int(accepted_tot),
            "rollback_events": int(rollback_events),
            "recomputed_lower_tokens": int(recomputed_lower_tokens),
            "tok_per_s": round(tok_per_s, 2),
            "speedup_vs_1by1": speedup_vs_1by1,
            "exact_token_match": exact_token_match,
            "near_tie_guards_triggered": int(near_tie_guards_triggered),
            "stale_tombstone_drafts": int(drafter.stale_tombstone_drafts),
            "prefill_s": round(prefill_s, 4),
            "decode_s": round(dec_s, 4),
            "total_tokens_seen": int(cache.seq_len),
            "kv_cache_mib": round(cache.memory_mib(), 2),
            "draft_sources": step_sources,
            "adaptive_policy": adaptive_policy.stats() if adaptive_policy is not None else None,
        }


__all__ = [
    "BLOCK_SPEC_SCHEMA",
    "DEFAULT_ADAPTIVE_MOE_KS",
    "DEFAULT_JUDGE_GRAPH_SHAPES",
    "DEFAULT_SPEC_GRAPH_SHAPES",
    "ActiveCartridgeSuffixDrafter",
    "AdaptiveMoEDraftPolicy",
    "CapturedGraphEntry",
    "CartridgeBlockTokens",
    "DraftResult",
    "SharedCudaGraphPoolManager",
    "SpeculationConfig",
    "TwoPointerModelKVCache",
    "check_near_tie_margin",
    "extract_boundary_snap_token_ids",
    "greedy_1by1_generate_triton",
    "rollback_prealloc_kv_cache_o1",
    "rollback_twoptr_kv_cache_o1",
    "speculative_block_generate_triton",
]
