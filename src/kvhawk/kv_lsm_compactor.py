"""Background zero-stall `.kvlayer` LSM compactor for continuous live KV mutations.

Design:
- Foreground readers call `acquire_snapshot()` as an O(1) lock-free atomic reference
  read of an immutable `KVSlabGeneration` (zero blocking during background compaction).
- Foreground writers call `record_mutation(block_id, new_text, is_delete=False)` to
  append to the live `.kvlayer` delta and publish an updated generation immediately
  so readers observe linearizable read-your-writes consistency (zero stale reads).
- When `tombstone_ratio >= tombstone_ratio_watermark` OR
  `erratum_count >= max_erratum_blocks`, a background worker (or deterministic
  `compact_once()`) re-extracts ONLY dirty, non-tombstoned blocks via an injectable
  `extract_fn(dirty_blocks) -> slab_handle`, atomically merges any mutations that
  arrived mid-compaction (LSM memtable-to-L0 merge invariant: zero lost writes,
  zero stale reads), resets compacted errata/tombstones, and swaps Pool 0 via an
  injectable `swap_pool0_fn(new_handle)` callback.

Zero-PyTorch CPU default: pure Python standard library only.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from .taint_guard import merge_taint_bits

KV_LSM_COMPACTOR_SCHEMA = "kvhawk.kv_lsm_compactor/v1"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LSMCompactionConfig:
    """Configuration thresholds for background `.kvlayer` LSM compaction."""

    tombstone_ratio_watermark: float = 0.15
    max_erratum_blocks: int = 8
    dirty_batch_size: int = 32
    max_pending_generations: int = 2
    poll_interval_s: float = 0.002

    def __post_init__(self) -> None:
        if not (0.0 < float(self.tombstone_ratio_watermark) <= 1.0):
            raise ValueError(
                f"tombstone_ratio_watermark must be in (0, 1], got {self.tombstone_ratio_watermark!r}"
            )
        if int(self.max_erratum_blocks) < 1:
            raise ValueError(
                f"max_erratum_blocks must be >= 1, got {self.max_erratum_blocks!r}"
            )
        if int(self.dirty_batch_size) < 1:
            raise ValueError(
                f"dirty_batch_size must be >= 1, got {self.dirty_batch_size!r}"
            )
        if int(self.max_pending_generations) < 1:
            raise ValueError(
                f"max_pending_generations must be >= 1, got {self.max_pending_generations!r}"
            )
        if float(self.poll_interval_s) <= 0.0:
            raise ValueError(
                f"poll_interval_s must be > 0, got {self.poll_interval_s!r}"
            )


@dataclass(frozen=True)
class BlockEntry:
    """Immutable metadata and cleartext payload for a live KV slab block."""

    block_id: int
    text: str
    version: int
    content_sha256: str
    dirty: bool = False
    tainted: bool = False


@dataclass(frozen=True)
class KVSlabGeneration:
    """Immutable versioned snapshot of active Pool 0 + `.kvlayer` delta state."""

    generation_id: int
    active_blocks: Mapping[int, BlockEntry]
    tombstones: frozenset[int]
    erratum_count: int
    slab_handle: Any
    commit_seq: int = 0
    created_at_ns: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.active_blocks, MappingProxyType):
            object.__setattr__(self, "active_blocks", MappingProxyType(dict(self.active_blocks)))
        if not isinstance(self.tombstones, frozenset):
            object.__setattr__(self, "tombstones", frozenset(self.tombstones))

    @property
    def total_slots(self) -> int:
        return len(self.active_blocks) + len(self.tombstones)

    @property
    def tombstone_ratio(self) -> float:
        total = self.total_slots
        if total == 0:
            return 0.0
        return len(self.tombstones) / float(total)

    @property
    def dirty_count(self) -> int:
        return sum(1 for entry in self.active_blocks.values() if entry.dirty)

    def dirty_block_ids(self) -> tuple[int, ...]:
        return tuple(
            sorted(bid for bid, entry in self.active_blocks.items() if entry.dirty)
        )

    @property
    def tainted_count(self) -> int:
        return sum(1 for entry in self.active_blocks.values() if entry.tainted)

    def tainted_block_ids(self) -> tuple[int, ...]:
        return tuple(
            sorted(bid for bid, entry in self.active_blocks.items() if entry.tainted)
        )

    def get_block(self, block_id: int) -> BlockEntry | None:
        if block_id in self.tombstones:
            return None
        return self.active_blocks.get(block_id)


@dataclass
class LSMCompactionTelemetry:
    """Runtime telemetry and invariant audit counters for `BackgroundKVLSMCompactor`."""

    compactions_completed: int = 0
    foreground_stall_ms_max: float = 0.0
    stale_reads_detected: int = 0
    lost_writes_detected: int = 0
    erratum_resets: int = 0
    tombstones_reclaimed: int = 0
    mutations_recorded: int = 0
    snapshots_acquired: int = 0
    dirty_blocks_compacted: int = 0
    mid_compaction_merges: int = 0
    last_swap_ns: int = 0
    last_compaction_error: str | None = None
    taint_preserved_count: int = 0
    taint_violations_detected: int = 0
    taint_preserved: bool = True
    schema: str = KV_LSM_COMPACTOR_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "compactions_completed": int(self.compactions_completed),
            "foreground_stall_ms_max": float(self.foreground_stall_ms_max),
            "stale_reads_detected": int(self.stale_reads_detected),
            "lost_writes_detected": int(self.lost_writes_detected),
            "erratum_resets": int(self.erratum_resets),
            "tombstones_reclaimed": int(self.tombstones_reclaimed),
            "mutations_recorded": int(self.mutations_recorded),
            "snapshots_acquired": int(self.snapshots_acquired),
            "dirty_blocks_compacted": int(self.dirty_blocks_compacted),
            "mid_compaction_merges": int(self.mid_compaction_merges),
            "last_swap_ns": int(self.last_swap_ns),
            "last_compaction_error": self.last_compaction_error,
            "taint_preserved_count": int(self.taint_preserved_count),
            "taint_violations_detected": int(self.taint_violations_detected),
            "taint_preserved": bool(self.taint_preserved),
        }


@dataclass(frozen=True)
class _InflightMutation:
    seq: int
    block_id: int
    new_text: str
    content_sha256: str
    is_delete: bool
    tainted: bool = False


class _ReaderThreadStats:
    """Thread-local lock-free reader counters aggregated lazily in `get_telemetry()`."""

    __slots__ = (
        "last_seq",
        "last_gen_id",
        "snapshots_acquired",
        "stale_reads_detected",
        "max_read_ms",
    )

    def __init__(self) -> None:
        self.last_seq: int = -1
        self.last_gen_id: int = -1
        self.snapshots_acquired: int = 0
        self.stale_reads_detected: int = 0
        self.max_read_ms: float = 0.0


def _default_extract_fn(dirty_blocks: dict[int, BlockEntry]) -> dict[str, Any]:
    return {
        "schema": KV_LSM_COMPACTOR_SCHEMA,
        "extracted_block_ids": tuple(sorted(dirty_blocks.keys())),
        "extracted_versions": {
            bid: entry.version for bid, entry in sorted(dirty_blocks.items())
        },
        "tainted_block_ids": tuple(
            sorted(bid for bid, entry in dirty_blocks.items() if entry.tainted)
        ),
        "built_at_ns": time.time_ns(),
    }


class BackgroundKVLSMCompactor:
    """RocksDB/LSM-style asynchronous background compactor for `.kvlayer` slabs.

    Thread-safety & zero-stall guarantees:
    - `acquire_snapshot()` performs a single lock-free atomic reference read of
      `self._current_generation` and never waits on compaction or foreground writes.
    - `record_mutation()` only holds `_state_lock` for microseconds of pure in-memory
      metadata work and NEVER holds or waits on `_compaction_lock`.
    - `extract_fn(dirty_blocks)` executes completely outside `_state_lock`, while any
      concurrent foreground mutations arriving mid-compaction are journaled and
      replayed deterministically in sequence order before the atomic Pool 0 swap.
    """

    def __init__(
        self,
        config: LSMCompactionConfig | None = None,
        *,
        initial_blocks: Mapping[int, str] | None = None,
        initial_tainted_blocks: Sequence[int] | set[int] | frozenset[int] | None = None,
        initial_slab_handle: Any = None,
        extract_fn: Callable[[dict[int, BlockEntry]], Any] | None = None,
        swap_pool0_fn: Callable[[Any], None] | None = None,
    ) -> None:
        self.config = config if config is not None else LSMCompactionConfig()
        self._using_default_extract: bool = extract_fn is None
        self._extract_fn = extract_fn if extract_fn is not None else _default_extract_fn
        self._active_pool0_handle: Any = initial_slab_handle
        self._swap_pool0_fn = (
            swap_pool0_fn if swap_pool0_fn is not None else self._default_swap_pool0
        )

        self._state_lock = threading.Lock()
        self._compaction_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._reader_tls = threading.local()
        self._reader_stats: list[_ReaderThreadStats] = []

        self._generation_id: int = 0
        self._commit_seq: int = 0
        self._compaction_in_flight: bool = False
        self._inflight_ops: list[_InflightMutation] = []
        self._committed_oracle: dict[int, tuple[int, str | None]] = {}
        self._tainted_oracle: dict[int, bool] = {}
        self._retained_generations: deque[KVSlabGeneration] = deque(
            maxlen=self.config.max_pending_generations
        )

        init_tainted_set = {int(b) for b in (initial_tainted_blocks or ())}
        init_active: dict[int, BlockEntry] = {}
        if initial_blocks:
            for bid, text in sorted(initial_blocks.items()):
                ib = int(bid)
                txt = str(text)
                sha = _sha256_text(txt)
                is_tainted = ib in init_tainted_set
                init_active[ib] = BlockEntry(
                    block_id=ib,
                    text=txt,
                    version=0,
                    content_sha256=sha,
                    dirty=False,
                    tainted=is_tainted,
                )
                self._committed_oracle[ib] = (0, sha)
                self._tainted_oracle[ib] = is_tainted

        self._pool0_block_ids: set[int] = set(init_active.keys())
        self._transient_erratum_counts: dict[int, int] = {}

        if initial_slab_handle is None:
            initial_slab_handle = {
                "schema": KV_LSM_COMPACTOR_SCHEMA,
                "generation_id": 0,
                "initial_block_ids": tuple(sorted(init_active.keys())),
            }
            self._active_pool0_handle = initial_slab_handle

        self._current_generation: KVSlabGeneration = KVSlabGeneration(
            generation_id=0,
            active_blocks=init_active,
            tombstones=frozenset(),
            erratum_count=0,
            slab_handle=initial_slab_handle,
            commit_seq=0,
            created_at_ns=time.time_ns(),
        )
        self._telemetry = LSMCompactionTelemetry()

    def _default_swap_pool0(self, new_handle: Any) -> None:
        self._active_pool0_handle = new_handle

    @property
    def active_pool0_handle(self) -> Any:
        return self._active_pool0_handle

    @property
    def retained_generations(self) -> tuple[KVSlabGeneration, ...]:
        with self._state_lock:
            return tuple(self._retained_generations)

    @property
    def telemetry(self) -> LSMCompactionTelemetry:
        return self.get_telemetry()

    def get_telemetry(self) -> LSMCompactionTelemetry:
        """Return a consistent snapshot copy of compactor telemetry."""
        with self._state_lock:
            t = self._telemetry
            reader_snaps = sum(s.snapshots_acquired for s in self._reader_stats)
            reader_stale = sum(s.stale_reads_detected for s in self._reader_stats)
            reader_max_ms = max((s.max_read_ms for s in self._reader_stats), default=0.0)
            return LSMCompactionTelemetry(
                compactions_completed=t.compactions_completed,
                foreground_stall_ms_max=max(t.foreground_stall_ms_max, reader_max_ms),
                stale_reads_detected=t.stale_reads_detected + reader_stale,
                lost_writes_detected=t.lost_writes_detected,
                erratum_resets=t.erratum_resets,
                tombstones_reclaimed=t.tombstones_reclaimed,
                mutations_recorded=t.mutations_recorded,
                snapshots_acquired=t.snapshots_acquired + reader_snaps,
                dirty_blocks_compacted=t.dirty_blocks_compacted,
                mid_compaction_merges=t.mid_compaction_merges,
                last_swap_ns=t.last_swap_ns,
                last_compaction_error=t.last_compaction_error,
                taint_preserved_count=t.taint_preserved_count,
                taint_violations_detected=t.taint_violations_detected,
                taint_preserved=(t.taint_violations_detected == 0),
            )

    def acquire_snapshot(self) -> KVSlabGeneration:
        """O(1) lock-free atomic snapshot read for foreground readers."""
        stats: _ReaderThreadStats | None = getattr(self._reader_tls, "stats", None)
        if stats is None:
            stats = _ReaderThreadStats()
            self._reader_tls.stats = stats
            with self._state_lock:
                self._reader_stats.append(stats)

        t0 = time.perf_counter()
        snap = self._current_generation
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Per-thread monotonicity audit & stats update (zero locking on hot path).
        if snap.commit_seq < stats.last_seq or snap.generation_id < stats.last_gen_id:
            stats.stale_reads_detected += 1
        else:
            stats.last_seq = snap.commit_seq
            stats.last_gen_id = snap.generation_id

        stats.snapshots_acquired += 1
        if elapsed_ms > stats.max_read_ms:
            stats.max_read_ms = elapsed_ms
        return snap

    def should_compact(self, generation: KVSlabGeneration | None = None) -> bool:
        """Return True if tombstone ratio watermark or erratum ceiling is reached."""
        gen = generation if generation is not None else self._current_generation
        if gen.erratum_count >= self.config.max_erratum_blocks:
            return True
        if gen.tombstones and gen.tombstone_ratio >= self.config.tombstone_ratio_watermark:
            return True
        return False

    def record_mutation(
        self,
        block_id: int,
        new_text: str = "",
        is_delete: bool = False,
        *,
        tainted: bool = False,
    ) -> KVSlabGeneration:
        """Record a foreground update/insert or tombstone delete into the `.kvlayer` delta."""
        bid = int(block_id)
        txt = "" if is_delete else str(new_text)
        sha = "" if is_delete else _sha256_text(txt)

        t0 = time.perf_counter()
        with self._state_lock:
            wait_ms = (time.perf_counter() - t0) * 1000.0
            if wait_ms > self._telemetry.foreground_stall_ms_max:
                self._telemetry.foreground_stall_ms_max = wait_ms

            cur = self._current_generation
            self._commit_seq += 1
            seq = self._commit_seq
            self._generation_id += 1
            gen_id = self._generation_id

            new_active = dict(cur.active_blocks)
            new_tombstones = set(cur.tombstones)
            new_erratum = cur.erratum_count
            effective_tainted = False

            if is_delete:
                new_active.pop(bid, None)
                if bid in self._pool0_block_ids:
                    if bid not in new_tombstones:
                        new_tombstones.add(bid)
                        new_erratum += 1
                else:
                    new_tombstones.discard(bid)
                    removed_transient = self._transient_erratum_counts.pop(bid, 0)
                    new_erratum = max(0, new_erratum - removed_transient)
                self._committed_oracle[bid] = (seq, None)
                self._tainted_oracle[bid] = False
            else:
                prev_entry = cur.active_blocks.get(bid)
                effective_tainted = merge_taint_bits([prev_entry, bool(tainted)])
                new_tombstones.discard(bid)
                new_active[bid] = BlockEntry(
                    block_id=bid,
                    text=txt,
                    version=seq,
                    content_sha256=sha,
                    dirty=True,
                    tainted=effective_tainted,
                )
                new_erratum += 1
                if bid not in self._pool0_block_ids:
                    self._transient_erratum_counts[bid] = (
                        self._transient_erratum_counts.get(bid, 0) + 1
                    )
                self._committed_oracle[bid] = (seq, sha)
                self._tainted_oracle[bid] = effective_tainted

            next_gen = KVSlabGeneration(
                generation_id=gen_id,
                active_blocks=new_active,
                tombstones=frozenset(new_tombstones),
                erratum_count=new_erratum,
                slab_handle=cur.slab_handle,
                commit_seq=seq,
                created_at_ns=time.time_ns(),
            )
            self._retained_generations.append(cur)
            self._current_generation = next_gen
            self._telemetry.mutations_recorded += 1

            if self._compaction_in_flight:
                self._inflight_ops.append(
                    _InflightMutation(
                        seq=seq,
                        block_id=bid,
                        new_text=txt,
                        content_sha256=sha,
                        is_delete=bool(is_delete),
                        tainted=effective_tainted,
                    )
                )

            trigger = self.should_compact(next_gen)

        if trigger:
            self._wake_event.set()
        return next_gen

    def merge_blocks(
        self,
        target_block_id: int,
        source_block_ids: Sequence[int],
        merged_text: str,
        *,
        tainted: bool = False,
    ) -> KVSlabGeneration:
        """Merge source blocks into `target_block_id` while enforcing sticky taint provenance."""
        snap = self._current_generation
        sources: list[Any] = [snap.active_blocks.get(int(sid)) for sid in source_block_ids]
        sources.append(snap.active_blocks.get(int(target_block_id)))
        sources.append(bool(tainted))
        sticky_tainted = merge_taint_bits(sources)
        return self.record_mutation(
            int(target_block_id),
            merged_text,
            is_delete=False,
            tainted=sticky_tainted,
        )

    def compact_once(self, *, force: bool = False) -> bool:
        """Execute one deterministic LSM compaction + atomic Pool 0 swap cycle.

        Returns True if a compaction was executed, False if skipped (nothing to compact).
        """
        with self._compaction_lock:
            # Phase 1: brief state capture (foreground unblocked immediately after).
            with self._state_lock:
                base_gen = self._current_generation
                has_work = bool(base_gen.tombstones) or base_gen.erratum_count > 0 or base_gen.dirty_count > 0
                if not force:
                    if not self.should_compact(base_gen):
                        return False
                elif not has_work:
                    return False

                dirty_blocks: dict[int, BlockEntry] = {
                    bid: entry
                    for bid, entry in sorted(base_gen.active_blocks.items())
                    if entry.dirty and bid not in base_gen.tombstones
                }
                self._compaction_in_flight = True
                self._inflight_ops = []

            # Phase 2: re-extract ONLY dirty/non-tombstoned blocks outside _state_lock.
            try:
                batch_size = self.config.dirty_batch_size
                if not dirty_blocks:
                    new_handle = self._extract_fn({})
                elif len(dirty_blocks) <= batch_size:
                    new_handle = self._extract_fn(dirty_blocks)
                else:
                    sorted_ids = sorted(dirty_blocks.keys())
                    new_handle = None
                    merged_default_ids: list[int] = []
                    merged_default_versions: dict[int, int] = {}
                    for start in range(0, len(sorted_ids), batch_size):
                        batch = {
                            bid: dirty_blocks[bid]
                            for bid in sorted_ids[start : start + batch_size]
                        }
                        chunk_handle = self._extract_fn(batch)
                        if self._using_default_extract and isinstance(chunk_handle, dict):
                            merged_default_ids.extend(chunk_handle.get("extracted_block_ids", ()))
                            merged_default_versions.update(chunk_handle.get("extracted_versions", {}))
                        new_handle = chunk_handle
                    if self._using_default_extract:
                        new_handle = {
                            "schema": KV_LSM_COMPACTOR_SCHEMA,
                            "extracted_block_ids": tuple(sorted(merged_default_ids)),
                            "extracted_versions": dict(sorted(merged_default_versions.items())),
                            "built_at_ns": time.time_ns(),
                        }
            except Exception as exc:
                with self._state_lock:
                    self._compaction_in_flight = False
                    self._inflight_ops = []
                    self._telemetry.last_compaction_error = repr(exc)
                raise

            # Phase 3: LSM memtable-to-L0 merge of mid-compaction writes + atomic Pool 0 swap.
            with self._state_lock:
                try:
                    inflight = list(self._inflight_ops)

                    # All base_gen active blocks are now clean in Pool 0; base tombstones reclaimed.
                    merged_blocks: dict[int, BlockEntry] = {
                        bid: BlockEntry(
                            block_id=entry.block_id,
                            text=entry.text,
                            version=entry.version,
                            content_sha256=entry.content_sha256,
                            dirty=False,
                            tainted=bool(entry.tainted),
                        )
                        for bid, entry in base_gen.active_blocks.items()
                    }
                    compacted_pool0_ids = set(merged_blocks.keys())
                    merged_tombstones: set[int] = set()
                    merged_erratum = 0
                    merged_transient_counts: dict[int, int] = {}

                    # Replay any mutations that arrived while extract_fn was running.
                    for op in inflight:
                        if op.is_delete:
                            merged_blocks.pop(op.block_id, None)
                            if op.block_id in compacted_pool0_ids:
                                if op.block_id not in merged_tombstones:
                                    merged_tombstones.add(op.block_id)
                                    merged_erratum += 1
                            else:
                                merged_tombstones.discard(op.block_id)
                                removed = merged_transient_counts.pop(op.block_id, 0)
                                merged_erratum = max(0, merged_erratum - removed)
                        else:
                            merged_tombstones.discard(op.block_id)
                            prev_merged = merged_blocks.get(op.block_id)
                            sticky_taint = merge_taint_bits([prev_merged, op.tainted])
                            merged_blocks[op.block_id] = BlockEntry(
                                block_id=op.block_id,
                                text=op.new_text,
                                version=op.seq,
                                content_sha256=op.content_sha256,
                                dirty=True,
                                tainted=sticky_taint,
                            )
                            merged_erratum += 1
                            if op.block_id not in compacted_pool0_ids:
                                merged_transient_counts[op.block_id] = (
                                    merged_transient_counts.get(op.block_id, 0) + 1
                                )

                    # Audit LSM merge invariants & sticky-taint provenance against committed oracle.
                    lost = 0
                    taint_violations = 0
                    taint_preserved_now = 0
                    prunable_deleted_ids: list[int] = []
                    for bid, (exp_seq, exp_sha) in self._committed_oracle.items():
                        actual = merged_blocks.get(bid)
                        exp_tainted = bool(self._tainted_oracle.get(bid, False))
                        if exp_sha is None:
                            if actual is not None:
                                lost += 1
                            elif bid not in merged_tombstones:
                                prunable_deleted_ids.append(bid)
                        else:
                            if (
                                actual is None
                                or actual.version != exp_seq
                                or actual.content_sha256 != exp_sha
                            ):
                                lost += 1
                            elif exp_tainted:
                                if actual.tainted:
                                    taint_preserved_now += 1
                                else:
                                    taint_violations += 1
                    if not merged_tombstones.isdisjoint(merged_blocks):
                        self._telemetry.stale_reads_detected += 1
                    if lost > 0:
                        self._telemetry.lost_writes_detected += lost
                    if taint_violations > 0:
                        self._telemetry.taint_violations_detected += taint_violations
                        self._telemetry.taint_preserved = False
                    self._telemetry.taint_preserved_count += taint_preserved_now

                    swap_t0 = time.perf_counter_ns()
                    self._swap_pool0_fn(new_handle)
                    swap_ns = time.perf_counter_ns() - swap_t0
                    self._active_pool0_handle = new_handle

                    # Prune audited deleted oracle entries to keep memory O(live + tombstones).
                    if lost == 0:
                        for dead_bid in prunable_deleted_ids:
                            self._committed_oracle.pop(dead_bid, None)
                            self._tainted_oracle.pop(dead_bid, None)

                    prev_gen = self._current_generation
                    self._generation_id += 1
                    next_gen = KVSlabGeneration(
                        generation_id=self._generation_id,
                        active_blocks=merged_blocks,
                        tombstones=frozenset(merged_tombstones),
                        erratum_count=merged_erratum,
                        slab_handle=new_handle,
                        commit_seq=self._commit_seq,
                        created_at_ns=time.time_ns(),
                    )
                    self._pool0_block_ids = compacted_pool0_ids
                    self._transient_erratum_counts = merged_transient_counts
                    self._retained_generations.append(prev_gen)
                    self._current_generation = next_gen

                    self._telemetry.compactions_completed += 1
                    self._telemetry.erratum_resets += 1
                    self._telemetry.tombstones_reclaimed += len(base_gen.tombstones)
                    self._telemetry.dirty_blocks_compacted += len(dirty_blocks)
                    self._telemetry.last_swap_ns = int(swap_ns)
                    if inflight:
                        self._telemetry.mid_compaction_merges += 1

                    retrigger = self.should_compact(next_gen)
                except Exception as exc:
                    self._telemetry.last_compaction_error = repr(exc)
                    raise
                finally:
                    self._compaction_in_flight = False
                    self._inflight_ops = []

            if retrigger:
                self._wake_event.set()
            return True

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=self.config.poll_interval_s)
            self._wake_event.clear()
            while not self._stop_event.is_set() and self.should_compact():
                try:
                    did_work = self.compact_once(force=False)
                except Exception:
                    # Error already recorded in telemetry; avoid spinning hot.
                    break
                if not did_work:
                    break

    def start_background_worker(self) -> None:
        """Start the asynchronous background compaction thread (idempotent)."""
        with self._lifecycle_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="kvhawk-lsm-compactor",
                daemon=True,
            )
            self._worker_thread.start()
            if self.should_compact():
                self._wake_event.set()

    def stop_background_worker(self, *, drain: bool = False, timeout: float = 5.0) -> None:
        """Stop the background compaction thread and optionally drain remaining dirty blocks."""
        with self._lifecycle_lock:
            self._stop_event.set()
            self._wake_event.set()
            worker = self._worker_thread
            self._worker_thread = None
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        if drain:
            self.flush()

    def flush(self, *, max_rounds: int = 32) -> KVSlabGeneration:
        """Synchronously compact all remaining dirty blocks and tombstones to a clean state."""
        for _ in range(max(1, int(max_rounds))):
            did_work = self.compact_once(force=True)
            snap = self._current_generation
            if not did_work or (snap.erratum_count == 0 and len(snap.tombstones) == 0 and snap.dirty_count == 0):
                return snap
        return self._current_generation

    def __enter__(self) -> BackgroundKVLSMCompactor:
        self.start_background_worker()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop_background_worker(drain=False)


__all__ = [
    "KV_LSM_COMPACTOR_SCHEMA",
    "LSMCompactionConfig",
    "BlockEntry",
    "KVSlabGeneration",
    "LSMCompactionTelemetry",
    "BackgroundKVLSMCompactor",
]
