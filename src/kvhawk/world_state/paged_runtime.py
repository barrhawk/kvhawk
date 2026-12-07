"""KVHawk v2.0 Phase 0 Paged Runtime, System-1 Pointer Tree, and Dual-Channel Router.

STRICT ZERO_TORCH_OK: Pure stdlib + NumPy + ZERO_TORCH_OK v1.2.1-rc1 primitives.
Never imports torch or triton.
"""

from __future__ import annotations

import collections
import hashlib
import re
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from kvhawk.cache_reforge import CacheReforgeEngine, ReforgeConfig
from kvhawk.carrier_kv_and_det import sha256_token_ids
from kvhawk.insoftmax_mmu import CentroidStubBank
from kvhawk.kvmark_isonomy import (
    KVMarkBlockContext,
    KVMarkTamperError,
    KVMarkWatermarker,
)
from kvhawk.looped_kv_adapter import (
    DEFAULT_SCONV_KERNEL_SIZE,
    DEFAULT_SCONV_TAIL_STATES,
    LoopedPageKey,
)
from kvhawk.range_stripe_transfer import PhysicalStripeStore

# Two-Zone Pinned State Register constants
ZONE0_OS_TOKENS = 64
ZONE1_DOMAIN_TOKENS = 192
PINNED_REGISTER_TOKENS = ZONE0_OS_TOKENS + ZONE1_DOMAIN_TOKENS  # 256 tokens
SHADOW_TOKEN_BUFFER_BYTES = PINNED_REGISTER_TOKENS * 2  # 512 bytes (uint16 shadow IDs)
REPREFILL_SLA_MS = 1.0

DEFAULT_MANIFEST_DOMAINS: tuple[str, ...] = ("code_v1", "chess_v1", "d2_v1")
MAX_SPECULATIVE_BRANCHES = 3
MAX_ACTIVE_WHISKERS = 4

# System-1 Pointer Tree constants
POINTER_BRANCHING_FACTOR = 64
LEAF_POINTER_PATTERN = re.compile(r"^<leaf_([0-5][0-9]|6[0-3])>$")
DIRECTORY_CARTRIDGE_TOKENS = 256
GLOBAL3_LEAF_TOKENS = 512
TWO_HOP_1B_L2_RAM_MIB = 127.6
TWO_HOP_SCALE_TOKENS = 1_000_000_000  # 1B tokens
FIVE_HOP_SCALE_TOKENS = 1_000_000_000_000  # 1T tokens


class KVMarkProvenanceError(KVMarkTamperError):
    """Raised when fragile SHA-256 KVMARK sign-margin provenance verification fails."""


class RePrefillSLABreachError(RuntimeError):
    """Raised when a domain adapter hot-swap re-prefill callback exceeds the <1 ms SLA."""


def _clone_short_conv_tail(
    tail: dict[tuple[int, int], np.ndarray] | None,
) -> dict[tuple[int, int], np.ndarray] | None:
    """Return an isolated copy of a `(pass_id, layer_id) -> np.ndarray` short-conv tail map."""
    if tail is None:
        return None
    cloned: dict[tuple[int, int], np.ndarray] = {}
    for key, arr in tail.items():
        if not (isinstance(key, tuple) and len(key) == 2):
            raise ValueError(f"short_conv_tail keys must be (pass_id, layer_id) 2-tuples, got {key!r}")
        p_id, l_id = int(key[0]), int(key[1])
        cloned[(p_id, l_id)] = np.ascontiguousarray(arr).copy()
    return cloned


def _compute_page_kvmark_digest(
    page_id: int,
    domain_id: str,
    token_ids: Sequence[int],
    kv_payload: np.ndarray | None,
    sign_margin: float,
    master_salt: bytes,
    *,
    pass_id: int = 0,
    layer_id: int = 0,
    slot_index: int = 0,
    short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
) -> str:
    """Compute fragile SHA-256 KVMARK provenance digest over page metadata, payload & short-conv tail."""
    h = hashlib.sha256()
    h.update(master_salt)
    h.update(struct.pack("<q", page_id))
    h.update(struct.pack("<qqq", int(pass_id), int(layer_id), int(slot_index)))
    h.update(domain_id.encode("utf-8"))
    h.update(sha256_token_ids(token_ids).encode("ascii"))
    h.update(struct.pack("<d", round(float(sign_margin), 6)))
    if kv_payload is not None:
        arr = np.ascontiguousarray(kv_payload)
        h.update(str(arr.shape).encode("ascii"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(arr.tobytes())
    if short_conv_tail is not None:
        h.update(b"SCONV_TAIL_V1")
        h.update(struct.pack("<q", len(short_conv_tail)))
        for (p_id, l_id) in sorted(short_conv_tail.keys()):
            arr = np.ascontiguousarray(short_conv_tail[(p_id, l_id)])
            h.update(struct.pack("<qq", int(p_id), int(l_id)))
            h.update(str(arr.shape).encode("ascii"))
            h.update(str(arr.dtype).encode("ascii"))
            h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class PhysicalKVPage:
    """Physical KV page managed by KVHawkPagedRuntime with CoW ref-counting, looped indexing, and KVMARK."""

    page_id: int
    block_tokens: int
    tier: str  # "pinned_zone0" | "pinned_zone1" | "l1_hbm" | "l2_ram" | "l3_nvme"
    domain_id: str = "os_v2"
    ref_count: int = 1
    token_ids: list[int] = field(default_factory=list)
    kv_payload: np.ndarray | None = None
    indices_3bit: np.ndarray | None = None
    norms_fp16: np.ndarray | None = None
    kvmark_digest: str = ""
    kvmark_sign_margin: float = 1.0
    is_cot: bool = False
    pinned: bool = False
    dirty: bool = False
    stripe_key: str | None = None
    pass_id: int = 0
    layer_id: int = 0
    slot_index: int = 0
    short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None

    @property
    def looped_key(self) -> LoopedPageKey:
        return LoopedPageKey(self.pass_id, self.layer_id, self.slot_index)

    @property
    def pass_layer(self) -> tuple[int, int]:
        return (self.pass_id, self.layer_id)

    @property
    def kvmark_sha128(self) -> str:
        """First 128 bits (32 hex chars) of the fragile SHA-256 KVMARK digest for dedup/indexing."""
        return self.kvmark_digest[:32]

    def seal_provenance(
        self,
        master_salt: bytes,
        watermarker: KVMarkWatermarker | None = None,
        *,
        tenant_id: str = "operator",
        model_weight_sha: str = "gemma4-v200-phase0",
        layer_idx: int = 0,
    ) -> None:
        """Seal fragile SHA-256 KVMARK digest (and optional 3-bit watermark carrier)."""
        if (
            watermarker is not None
            and self.indices_3bit is not None
            and self.norms_fp16 is not None
        ):
            ctx = KVMarkBlockContext(
                tenant_id=tenant_id,
                model_weight_sha=model_weight_sha,
                layer_idx=layer_idx,
                kind="K",
                block_idx=self.page_id,
                skill_id=self.domain_id,
            )
            wm_idx, wm_norms, _stats = watermarker.embed_unpacked_block(
                self.indices_3bit, self.norms_fp16, context=ctx
            )
            self.indices_3bit = wm_idx
            self.norms_fp16 = wm_norms
            v_res = watermarker.verify_unpacked_block(
                self.indices_3bit, self.norms_fp16, context=ctx
            )
            self.kvmark_sign_margin = float(v_res.score)
        elif self.kv_payload is not None and self.kv_payload.size > 0:
            # Deterministic sign-margin proxy derived from payload RMS
            rms = float(np.sqrt(np.mean(np.square(self.kv_payload.astype(np.float64)))))
            self.kvmark_sign_margin = max(0.25, min(1.0, rms / (rms + 0.1) if rms > 0 else 0.5))
        else:
            self.kvmark_sign_margin = 1.0

        self.kvmark_digest = _compute_page_kvmark_digest(
            self.page_id,
            self.domain_id,
            self.token_ids,
            self.kv_payload,
            self.kvmark_sign_margin,
            master_salt,
            pass_id=self.pass_id,
            layer_id=self.layer_id,
            slot_index=self.slot_index,
            short_conv_tail=self.short_conv_tail,
        )

    def verify_provenance(
        self,
        master_salt: bytes,
        watermarker: KVMarkWatermarker | None = None,
        *,
        min_sign_margin: float = 0.20,
        tenant_id: str = "operator",
        model_weight_sha: str = "gemma4-v200-phase0",
        layer_idx: int = 0,
    ) -> tuple[bool, float]:
        """Verify fragile SHA-256 KVMARK digest & sign-margin provenance."""
        expected = _compute_page_kvmark_digest(
            self.page_id,
            self.domain_id,
            self.token_ids,
            self.kv_payload,
            self.kvmark_sign_margin,
            master_salt,
            pass_id=self.pass_id,
            layer_id=self.layer_id,
            slot_index=self.slot_index,
            short_conv_tail=self.short_conv_tail,
        )
        if expected != self.kvmark_digest:
            return False, 0.0

        margin = float(self.kvmark_sign_margin)
        if (
            watermarker is not None
            and self.indices_3bit is not None
            and self.norms_fp16 is not None
        ):
            ctx = KVMarkBlockContext(
                tenant_id=tenant_id,
                model_weight_sha=model_weight_sha,
                layer_idx=layer_idx,
                kind="K",
                block_idx=self.page_id,
                skill_id=self.domain_id,
            )
            v_res = watermarker.verify_unpacked_block(
                self.indices_3bit, self.norms_fp16, context=ctx
            )
            margin = float(v_res.score)
            if not v_res.passed:
                return False, margin

        return (margin >= min_sign_margin), margin


@dataclass
class BranchDescriptor:
    """Logical execution branch (Trunk or Speculative CoW Branch)."""

    branch_id: str
    parent_id: str | None
    domain_id: str
    zone0_page_ids: list[int] = field(default_factory=list)
    zone1_page_ids: list[int] = field(default_factory=list)
    dynamic_page_ids: list[int] = field(default_factory=list)
    cot_page_ids: list[int] = field(default_factory=list)
    page_index: dict[LoopedPageKey, int] = field(default_factory=dict)
    short_conv_tail: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    active: bool = True
    created_ns: int = field(default_factory=time.perf_counter_ns)
    last_tick_ns: int = field(default_factory=time.perf_counter_ns)
    cow_generation: int = 0

    @property
    def all_page_ids(self) -> list[int]:
        return (
            self.zone0_page_ids
            + self.zone1_page_ids
            + self.dynamic_page_ids
            + self.cot_page_ids
        )

    def register_page(self, page: PhysicalKVPage) -> None:
        """Index a physical page by its `(pass_id, layer_id, slot_index)` key."""
        self.page_index[page.looped_key] = page.page_id

    def lookup_page_id(self, pass_id: int, layer_id: int, slot_index: int = 0) -> int | None:
        """Resolve `(pass_id, layer_id, slot_index)` -> `page_id` (or None)."""
        return self.page_index.get(LoopedPageKey(int(pass_id), int(layer_id), int(slot_index)))

    def pages_for_pass_layer(self, pass_id: int, layer_id: int) -> list[int]:
        """Return all `page_id`s indexed under `(pass_id, layer_id)` sorted by `slot_index`."""
        matches = [
            (k.slot_index, pid)
            for k, pid in self.page_index.items()
            if k.pass_id == int(pass_id) and k.layer_id == int(layer_id)
        ]
        matches.sort(key=lambda pair: pair[0])
        return [pid for _slot, pid in matches]

    def next_slot_index(self, pass_id: int, layer_id: int) -> int:
        """Return next free `slot_index` for `(pass_id, layer_id)` on this branch."""
        slots = [
            k.slot_index
            for k in self.page_index
            if k.pass_id == int(pass_id) and k.layer_id == int(layer_id)
        ]
        return (max(slots) + 1) if slots else 0


@dataclass
class HotSwapReceipt:
    """Telemetry receipt for a Zone-1 domain adapter hot swap."""

    previous_domain: str
    new_domain: str
    re_prefill_ms: float
    within_sla: bool
    zone0_untouched: bool
    shadow_buffer_sha256: str


@dataclass
class TickHeartbeatReceipt:
    """Telemetry receipt for a <tick> heartbeat step."""

    branch_id: str
    emitted_action: str
    evicted_o1: bool
    retained_kv_delta_tokens: int
    committed_page_id: int | None = None
    conv_tail_restored: bool = False


@dataclass
class CompactionReceipt:
    """Telemetry receipt for compact_and_fold() with KVMARK provenance & CoT GC."""

    branch_id: str
    target_branch_id: str
    kvmark_verified: bool
    min_sign_margin: float
    cot_pages_freed: int
    cot_tokens_gc: int
    total_pages_freed: int
    folded_page_id: int


class KVHawkPagedRuntime:
    """Native Reactive World-State Paged Runtime (ZERO_TORCH_OK).

    Features:
      - Two-Zone Pinned State Register:
          * Zone 0: 64-tok Canonical OS Envelope (immutable across swaps)
          * Zone 1: 192-tok Manifest Domain Slab (code_v1, chess_v1, d2_v1)
          * 512-byte shadow token buffer (256 uint16 shadow token IDs)
          * Mandatory < 1 ms re-prefill callback on hot_swap_domain_adapter()
      - O(1) immediate KV slot eviction on <tick> -> <noop>
      - Reference-counted cow_fork() for Trunk + 3 Speculative CoW Branches
      - compact_and_fold() with fragile SHA-256 KVMARK sign-margin verification
        and CoT page garbage collection
      - Wired to v1.2.1-rc1 KVMarkWatermarker, PhysicalStripeStore,
        CentroidStubBank, and CacheReforgeEngine.
    """

    def __init__(
        self,
        *,
        master_key: bytes | str = b"kvhawk-v200-sovereign-key",
        initial_domain: str = "code_v1",
        zone0_tokens: Sequence[int] | None = None,
        zone1_tokens: Sequence[int] | None = None,
        strict_re_prefill_sla: bool = False,
        enable_stripe_store: bool = True,
    ) -> None:
        if initial_domain not in DEFAULT_MANIFEST_DOMAINS:
            raise ValueError(
                f"Unknown initial_domain {initial_domain!r}; expected one of {DEFAULT_MANIFEST_DOMAINS}"
            )
        self._master_salt: bytes = (
            master_key.encode("utf-8") if isinstance(master_key, str) else bytes(master_key)
        )
        self.watermarker = KVMarkWatermarker(self._master_salt, tag_bits=64)
        self.stripe_store: PhysicalStripeStore | None = (
            PhysicalStripeStore(in_memory=True) if enable_stripe_store else None
        )
        self.centroid_bank = CentroidStubBank()
        self.reforge_engine = CacheReforgeEngine(ReforgeConfig())

        self.strict_re_prefill_sla = strict_re_prefill_sla
        self._next_page_id = 1
        self._pages: dict[int, PhysicalKVPage] = {}
        self._free_page_ids: list[int] = []
        self._branches: dict[str, BranchDescriptor] = {}
        self._domain_registry: set[str] = set(DEFAULT_MANIFEST_DOMAINS)

        # 512-byte shadow token buffer: 64 Zone-0 + 192 Zone-1 = 256 x uint16
        self.shadow_token_buffer = bytearray(SHADOW_TOKEN_BUFFER_BYTES)

        # Telemetry counters
        self.evicted_tick_slots = 0
        self.total_cow_forks = 0
        self.total_compactions = 0
        self.total_hot_swaps = 0
        self.active_domain = initial_domain

        # Initialize Two-Zone Pinned State Register
        z0_toks = list(zone0_tokens) if zone0_tokens is not None else list(range(1, ZONE0_OS_TOKENS + 1))
        z1_toks = list(zone1_tokens) if zone1_tokens is not None else list(range(1000, 1000 + ZONE1_DOMAIN_TOKENS))
        self._validate_zone_len(z0_toks, ZONE0_OS_TOKENS, "Zone 0")
        self._validate_zone_len(z1_toks, ZONE1_DOMAIN_TOKENS, "Zone 1")

        self._write_shadow_tokens(0, z0_toks)
        self._write_shadow_tokens(ZONE0_OS_TOKENS, z1_toks)

        z0_page = self._alloc_page(
            block_tokens=ZONE0_OS_TOKENS,
            tier="pinned_zone0",
            domain_id="os_v2",
            token_ids=z0_toks,
            kv_payload=np.ones((ZONE0_OS_TOKENS, 8), dtype=np.float16),
            pinned=True,
        )
        z1_page = self._alloc_page(
            block_tokens=ZONE1_DOMAIN_TOKENS,
            tier="pinned_zone1",
            domain_id=initial_domain,
            token_ids=z1_toks,
            kv_payload=np.full((ZONE1_DOMAIN_TOKENS, 8), 0.5, dtype=np.float16),
            pinned=True,
        )
        self._zone0_page_id = z0_page.page_id
        self._zone1_page_id = z1_page.page_id

        # Create Trunk branch
        self._branches["trunk"] = BranchDescriptor(
            branch_id="trunk",
            parent_id=None,
            domain_id=initial_domain,
            zone0_page_ids=[self._zone0_page_id],
            zone1_page_ids=[self._zone1_page_id],
        )

    @staticmethod
    def _validate_zone_len(tokens: Sequence[int], expected: int, label: str) -> None:
        if len(tokens) != expected:
            raise ValueError(f"{label} requires exactly {expected} tokens, got {len(tokens)}")

    def _write_shadow_tokens(self, offset_tokens: int, tokens: Sequence[int]) -> None:
        """Pack uint16 shadow token IDs into the 512-byte shadow token buffer."""
        byte_offset = offset_tokens * 2
        packed = struct.pack(f"<{len(tokens)}H", *(int(t) & 0xFFFF for t in tokens))
        self.shadow_token_buffer[byte_offset : byte_offset + len(packed)] = packed

    def read_shadow_tokens(self) -> tuple[list[int], list[int]]:
        """Unpack (zone0_tokens[64], zone1_tokens[192]) from the 512-byte shadow buffer."""
        all_toks = list(struct.unpack(f"<{PINNED_REGISTER_TOKENS}H", self.shadow_token_buffer))
        return all_toks[:ZONE0_OS_TOKENS], all_toks[ZONE0_OS_TOKENS:]

    def alloc_page(
        self,
        *,
        block_tokens: int,
        tier: str = "l1_hbm",
        domain_id: str | None = None,
        token_ids: Sequence[int] = (),
        kv_payload: np.ndarray | None = None,
        indices_3bit: np.ndarray | None = None,
        norms_fp16: np.ndarray | None = None,
        is_cot: bool = False,
        pinned: bool = False,
        pass_id: int = 0,
        layer_id: int = 0,
        slot_index: int = 0,
        short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
        branch_id: str | None = None,
    ) -> PhysicalKVPage:
        """Allocate, seal with KVMARK (including `short_conv_tail`), and optionally index a KV page."""
        page_id = self._free_page_ids.pop() if self._free_page_ids else self._next_page_id
        if page_id == self._next_page_id:
            self._next_page_id += 1

        eff_domain = domain_id if domain_id is not None else self.active_domain
        tail_clone = _clone_short_conv_tail(short_conv_tail)
        page = PhysicalKVPage(
            page_id=page_id,
            block_tokens=block_tokens,
            tier=tier,
            domain_id=eff_domain,
            ref_count=1,
            token_ids=list(token_ids),
            kv_payload=kv_payload.copy() if kv_payload is not None else None,
            indices_3bit=indices_3bit.copy() if indices_3bit is not None else None,
            norms_fp16=norms_fp16.copy() if norms_fp16 is not None else None,
            is_cot=is_cot,
            pinned=pinned,
            pass_id=int(pass_id),
            layer_id=int(layer_id),
            slot_index=int(slot_index),
            short_conv_tail=tail_clone,
        )
        page.seal_provenance(self._master_salt, self.watermarker, layer_idx=int(layer_id))
        self._pages[page_id] = page

        if branch_id is not None:
            branch = self.get_branch(branch_id)
            if is_cot:
                branch.cot_page_ids.append(page_id)
            else:
                branch.dynamic_page_ids.append(page_id)
            branch.register_page(page)
            if tail_clone:
                for k, v in tail_clone.items():
                    branch.short_conv_tail[k] = v.copy()
        return page

    def _alloc_page(
        self,
        *,
        block_tokens: int,
        tier: str,
        domain_id: str,
        token_ids: Sequence[int],
        kv_payload: np.ndarray | None = None,
        indices_3bit: np.ndarray | None = None,
        norms_fp16: np.ndarray | None = None,
        is_cot: bool = False,
        pinned: bool = False,
        pass_id: int = 0,
        layer_id: int = 0,
        slot_index: int = 0,
        short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> PhysicalKVPage:
        return self.alloc_page(
            block_tokens=block_tokens,
            tier=tier,
            domain_id=domain_id,
            token_ids=token_ids,
            kv_payload=kv_payload,
            indices_3bit=indices_3bit,
            norms_fp16=norms_fp16,
            is_cot=is_cot,
            pinned=pinned,
            pass_id=pass_id,
            layer_id=layer_id,
            slot_index=slot_index,
            short_conv_tail=short_conv_tail,
        )

    def get_page(self, page_id: int) -> PhysicalKVPage:
        return self._pages[page_id]

    def get_page_by_key(
        self,
        branch_id: str,
        pass_id: int,
        layer_id: int,
        slot_index: int = 0,
    ) -> PhysicalKVPage:
        """Resolve `(pass_id, layer_id, slot_index)` on `branch_id` to its `PhysicalKVPage`."""
        branch = self.get_branch(branch_id)
        pid = branch.lookup_page_id(pass_id, layer_id, slot_index)
        if pid is None:
            raise KeyError(
                f"No page indexed at LoopedPageKey(pass_id={pass_id}, layer_id={layer_id}, "
                f"slot_index={slot_index}) on branch {branch_id!r}"
            )
        return self._pages[pid]

    def get_short_conv_tail(self, branch_id: str = "trunk") -> dict[tuple[int, int], np.ndarray]:
        """Return an isolated snapshot of `branch_id`'s boundary short-conv tail states."""
        branch = self.get_branch(branch_id)
        return _clone_short_conv_tail(branch.short_conv_tail) or {}

    def set_short_conv_tail(
        self,
        branch_id: str,
        short_conv_tail: dict[tuple[int, int], np.ndarray],
    ) -> None:
        """Replace `branch_id`'s active boundary short-conv tail states with an isolated copy."""
        branch = self.get_branch(branch_id)
        branch.short_conv_tail = _clone_short_conv_tail(short_conv_tail) or {}

    def get_branch(self, branch_id: str = "trunk") -> BranchDescriptor:
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch_id {branch_id!r}")
        return self._branches[branch_id]

    @property
    def active_speculative_branches(self) -> list[str]:
        return [
            bid
            for bid, desc in self._branches.items()
            if bid != "trunk" and desc.active
        ]

    @property
    def live_page_count(self) -> int:
        return len(self._pages)

    def register_domain(self, domain_id: str) -> None:
        self._domain_registry.add(domain_id)

    def hot_swap_domain_adapter(
        self,
        domain_id: str,
        domain_tokens: Sequence[int],
        re_prefill_cb: Callable[[str, bytes], np.ndarray | None],
    ) -> HotSwapReceipt:
        """Hot-swap Zone-1 (192-tok) Manifest Domain Slab with mandatory < 1 ms re-prefill callback.

        Zone 0 (64-tok Canonical OS Envelope) is strictly untouched.
        """
        if domain_id not in self._domain_registry:
            raise ValueError(
                f"Unregistered domain {domain_id!r}; registered={sorted(self._domain_registry)}"
            )
        if not callable(re_prefill_cb):
            raise TypeError("re_prefill_cb is mandatory and must be callable")
        self._validate_zone_len(domain_tokens, ZONE1_DOMAIN_TOKENS, "Zone 1")

        prev_domain = self.active_domain
        zone0_before = self._pages[self._zone0_page_id].kvmark_digest

        # Update Zone-1 portion of the 512-byte shadow token buffer
        self._write_shadow_tokens(ZONE0_OS_TOKENS, domain_tokens)
        shadow_snapshot = bytes(self.shadow_token_buffer)

        # Invoke mandatory < 1 ms re-prefill callback
        t0 = time.perf_counter()
        new_kv = re_prefill_cb(domain_id, shadow_snapshot)
        re_prefill_ms = (time.perf_counter() - t0) * 1000.0
        within_sla = re_prefill_ms < REPREFILL_SLA_MS

        if self.strict_re_prefill_sla and not within_sla:
            raise RePrefillSLABreachError(
                f"Zone-1 hot-swap re-prefill took {re_prefill_ms:.3f} ms (SLA < {REPREFILL_SLA_MS} ms)"
            )

        # Replace Zone-1 pinned slab in-place on its dedicated page
        z1_page = self._pages[self._zone1_page_id]
        z1_page.domain_id = domain_id
        z1_page.token_ids = list(domain_tokens)
        z1_page.kv_payload = (
            np.ascontiguousarray(new_kv)
            if new_kv is not None
            else np.full((ZONE1_DOMAIN_TOKENS, 8), 0.5, dtype=np.float16)
        )
        z1_page.seal_provenance(self._master_salt, self.watermarker)

        self.active_domain = domain_id
        for desc in self._branches.values():
            if desc.active:
                desc.domain_id = domain_id
        self.total_hot_swaps += 1

        zone0_after = self._pages[self._zone0_page_id].kvmark_digest
        return HotSwapReceipt(
            previous_domain=prev_domain,
            new_domain=domain_id,
            re_prefill_ms=re_prefill_ms,
            within_sla=within_sla,
            zone0_untouched=(zone0_before == zone0_after),
            shadow_buffer_sha256=hashlib.sha256(shadow_snapshot).hexdigest(),
        )

    def handle_tick_heartbeat(
        self,
        branch_id: str,
        tick_tokens: Sequence[int],
        emitted_action: str,
        *,
        kv_payload: np.ndarray | None = None,
        is_cot: bool = False,
        pass_id: int = 0,
        layer_id: int = 0,
        slot_index: int | None = None,
        short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
        pre_tick_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> TickHeartbeatReceipt:
        """Process a <tick> heartbeat.

        When emitted_action == '<noop>', executes O(1) immediate KV slot eviction:
        zero dynamic pages allocated, zero KV retention growth, and restores the exact
        pre-tick `short_conv_tail` so causal short-conv state is never corrupted.
        Otherwise commits the tick tokens into a tracked physical page indexed by
        `(pass_id, layer_id, slot_index)` and advances `branch.short_conv_tail`.
        """
        branch = self.get_branch(branch_id)
        branch.last_tick_ns = time.perf_counter_ns()
        saved_conv_tail = (
            _clone_short_conv_tail(pre_tick_conv_tail)
            if pre_tick_conv_tail is not None
            else _clone_short_conv_tail(branch.short_conv_tail)
        )

        if emitted_action.strip() == "<noop>":
            self.evicted_tick_slots += 1
            branch.short_conv_tail = saved_conv_tail if saved_conv_tail is not None else {}
            return TickHeartbeatReceipt(
                branch_id=branch_id,
                emitted_action="<noop>",
                evicted_o1=True,
                retained_kv_delta_tokens=0,
                committed_page_id=None,
                conv_tail_restored=True,
            )

        payload = (
            kv_payload
            if kv_payload is not None
            else np.full((max(1, len(tick_tokens)), 8), 0.75, dtype=np.float16)
        )
        eff_slot = (
            int(slot_index)
            if slot_index is not None
            else branch.next_slot_index(pass_id, layer_id)
        )
        page = self.alloc_page(
            block_tokens=len(tick_tokens),
            tier="l1_hbm",
            domain_id=branch.domain_id,
            token_ids=tick_tokens,
            kv_payload=payload,
            is_cot=is_cot,
            pinned=False,
            pass_id=pass_id,
            layer_id=layer_id,
            slot_index=eff_slot,
            short_conv_tail=short_conv_tail,
            branch_id=branch_id,
        )

        return TickHeartbeatReceipt(
            branch_id=branch_id,
            emitted_action=emitted_action,
            evicted_o1=False,
            retained_kv_delta_tokens=len(tick_tokens),
            committed_page_id=page.page_id,
            conv_tail_restored=False,
        )

    def append_cot_page(
        self,
        branch_id: str,
        cot_tokens: Sequence[int],
        kv_payload: np.ndarray | None = None,
        *,
        pass_id: int = 0,
        layer_id: int = 0,
        slot_index: int | None = None,
        short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> PhysicalKVPage:
        """Append a transient Chain-of-Thought page eligible for GC on compact_and_fold()."""
        branch = self.get_branch(branch_id)
        payload = (
            kv_payload
            if kv_payload is not None
            else np.full((max(1, len(cot_tokens)), 8), 0.6, dtype=np.float16)
        )
        eff_slot = (
            int(slot_index)
            if slot_index is not None
            else branch.next_slot_index(pass_id, layer_id)
        )
        return self.alloc_page(
            block_tokens=len(cot_tokens),
            tier="l1_hbm",
            domain_id=branch.domain_id,
            token_ids=cot_tokens,
            kv_payload=payload,
            is_cot=True,
            pinned=False,
            pass_id=pass_id,
            layer_id=layer_id,
            slot_index=eff_slot,
            short_conv_tail=short_conv_tail,
            branch_id=branch_id,
        )

    def cow_fork(
        self,
        parent_branch_id: str = "trunk",
        branch_id: str | None = None,
    ) -> BranchDescriptor:
        """O(1) reference-counted Copy-on-Write branch fork (Trunk + max 3 speculative branches)."""
        if len(self.active_speculative_branches) >= MAX_SPECULATIVE_BRANCHES:
            raise RuntimeError(
                f"Speculative CoW branch limit reached ({MAX_SPECULATIVE_BRANCHES}); "
                "compact_and_fold() or abort a branch before forking."
            )
        parent = self.get_branch(parent_branch_id)
        if not parent.active:
            raise RuntimeError(f"Cannot fork inactive branch {parent_branch_id!r}")

        self.total_cow_forks += 1
        new_id = branch_id or f"cow_{self.total_cow_forks}"
        if new_id in self._branches and self._branches[new_id].active:
            raise ValueError(f"Active branch {new_id!r} already exists")

        child = BranchDescriptor(
            branch_id=new_id,
            parent_id=parent_branch_id,
            domain_id=parent.domain_id,
            zone0_page_ids=list(parent.zone0_page_ids),
            zone1_page_ids=list(parent.zone1_page_ids),
            dynamic_page_ids=list(parent.dynamic_page_ids),
            cot_page_ids=list(parent.cot_page_ids),
            page_index=dict(parent.page_index),
            short_conv_tail=_clone_short_conv_tail(parent.short_conv_tail) or {},
            cow_generation=parent.cow_generation + 1,
        )
        # Increment ref_count on every shared physical page (zero payload copies!)
        for pid in child.all_page_ids:
            self._pages[pid].ref_count += 1

        self._branches[new_id] = child
        return child

    def copy_on_write_mutate(
        self,
        branch_id: str,
        page_id: int,
        new_tokens: Sequence[int],
        new_kv_payload: np.ndarray,
        *,
        short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> PhysicalKVPage:
        """Mutate a page on a branch, splitting into a private copy if ref_count > 1."""
        branch = self.get_branch(branch_id)
        old_page = self._pages[page_id]
        if old_page.pinned:
            raise RuntimeError("Cannot CoW-mutate pinned Zone 0/1 pages directly; use hot_swap_domain_adapter")

        eff_tail = (
            _clone_short_conv_tail(short_conv_tail)
            if short_conv_tail is not None
            else _clone_short_conv_tail(old_page.short_conv_tail)
        )

        if old_page.ref_count > 1:
            old_page.ref_count -= 1
            new_page = self._alloc_page(
                block_tokens=len(new_tokens),
                tier=old_page.tier,
                domain_id=branch.domain_id,
                token_ids=new_tokens,
                kv_payload=new_kv_payload,
                is_cot=old_page.is_cot,
                pinned=False,
                pass_id=old_page.pass_id,
                layer_id=old_page.layer_id,
                slot_index=old_page.slot_index,
                short_conv_tail=eff_tail,
            )
            target_list = branch.cot_page_ids if old_page.is_cot else branch.dynamic_page_ids
            idx = target_list.index(page_id)
            target_list[idx] = new_page.page_id
            if branch.page_index.get(old_page.looped_key) == page_id:
                branch.page_index[new_page.looped_key] = new_page.page_id
            if eff_tail:
                for k, v in eff_tail.items():
                    branch.short_conv_tail[k] = v.copy()
            return new_page

        # Exclusive owner: mutate in-place and re-seal KVMARK provenance
        old_page.token_ids = list(new_tokens)
        old_page.block_tokens = len(new_tokens)
        old_page.kv_payload = np.ascontiguousarray(new_kv_payload)
        old_page.short_conv_tail = eff_tail
        old_page.dirty = True
        old_page.seal_provenance(self._master_salt, self.watermarker, layer_idx=old_page.layer_id)
        if eff_tail:
            for k, v in eff_tail.items():
                branch.short_conv_tail[k] = v.copy()
        return old_page

    def _release_page_ref(self, page_id: int) -> bool:
        """Decrement ref_count and recycle physical page if ref_count hits 0."""
        page = self._pages.get(page_id)
        if page is None:
            return False
        page.ref_count -= 1
        if page.ref_count <= 0 and not page.pinned:
            page.short_conv_tail = None
            del self._pages[page_id]
            self._free_page_ids.append(page_id)
            return True
        return False

    def compact_and_fold(
        self,
        branch_id: str,
        folded_summary_tokens: Sequence[int],
        *,
        kv_summary_payload: np.ndarray | None = None,
        short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
        pass_id: int = 0,
        layer_id: int = 0,
        verify_kvmark: bool = True,
        min_sign_margin: float = 0.20,
    ) -> CompactionReceipt:
        """Verify fragile SHA-256 KVMARK sign-margin provenance, GC CoT pages, and fold into parent."""
        if branch_id == "trunk":
            raise ValueError("Cannot fold 'trunk' into itself; fork a speculative branch first")
        branch = self.get_branch(branch_id)
        if not branch.active:
            raise RuntimeError(f"Branch {branch_id!r} is already inactive")

        target_id = branch.parent_id or "trunk"
        target = self.get_branch(target_id)

        # 1. Verify fragile SHA-256 KVMARK sign-margin provenance on ALL branch pages
        # (including short_conv_tail hashes so tampered conv states are rejected)
        min_margin = 1.0
        if verify_kvmark:
            for pid in branch.all_page_ids:
                page = self._pages[pid]
                ok, margin = page.verify_provenance(
                    self._master_salt,
                    self.watermarker,
                    min_sign_margin=min_sign_margin,
                    layer_idx=page.layer_id,
                )
                min_margin = min(min_margin, margin)
                if not ok:
                    raise KVMarkProvenanceError(
                        f"KVMARK provenance verification failed on page {pid} "
                        f"(branch={branch_id}, margin={margin:.4f} < {min_sign_margin:.4f})"
                    )

        # Snapshot verified erratum short-conv tail BEFORE freeing branch state
        committed_tail = (
            _clone_short_conv_tail(short_conv_tail)
            if short_conv_tail is not None
            else (_clone_short_conv_tail(branch.short_conv_tail) if branch.short_conv_tail else None)
        )

        # 2. Garbage-collect all CoT pages and release all branch page references + discarded tails
        cot_pages_freed = 0
        cot_tokens_gc = 0
        total_pages_freed = 0

        for pid in branch.cot_page_ids:
            page = self._pages.get(pid)
            toks = page.block_tokens if page is not None else 0
            freed = self._release_page_ref(pid)
            if freed:
                cot_pages_freed += 1
                cot_tokens_gc += toks
                total_pages_freed += 1

        for pid in branch.zone0_page_ids + branch.zone1_page_ids + branch.dynamic_page_ids:
            if self._release_page_ref(pid):
                total_pages_freed += 1

        branch.active = False
        branch.cot_page_ids.clear()
        branch.dynamic_page_ids.clear()
        branch.zone0_page_ids.clear()
        branch.zone1_page_ids.clear()
        branch.page_index.clear()
        branch.short_conv_tail.clear()

        # 3. Allocate verified folded summary page on target branch & commit erratum conv tail
        summary_payload = (
            kv_summary_payload
            if kv_summary_payload is not None
            else np.full((max(1, len(folded_summary_tokens)), 8), 0.85, dtype=np.float16)
        )
        eff_slot = target.next_slot_index(pass_id, layer_id)
        folded_page = self.alloc_page(
            block_tokens=len(folded_summary_tokens),
            tier="l1_hbm",
            domain_id=target.domain_id,
            token_ids=folded_summary_tokens,
            kv_payload=summary_payload,
            is_cot=False,
            pinned=False,
            pass_id=pass_id,
            layer_id=layer_id,
            slot_index=eff_slot,
            short_conv_tail=committed_tail,
            branch_id=target_id,
        )

        # Optionally persist folded summary to v1.2.1 PhysicalStripeStore
        if self.stripe_store is not None and folded_page.kv_payload is not None:
            self.stripe_store.put_block(
                folded_page.page_id,
                folded_page.kv_payload.tobytes(),
                token_end=max(1, folded_page.block_tokens),
            )
            folded_page.stripe_key = f"fold:{branch_id}->p{folded_page.page_id}"

        self.total_compactions += 1
        return CompactionReceipt(
            branch_id=branch_id,
            target_branch_id=target_id,
            kvmark_verified=verify_kvmark,
            min_sign_margin=min_margin,
            cot_pages_freed=cot_pages_freed,
            cot_tokens_gc=cot_tokens_gc,
            total_pages_freed=total_pages_freed,
            folded_page_id=folded_page.page_id,
        )


# ---------------------------------------------------------------------------
# System1PointerTree: 64-way <leaf_00>..<leaf_63> hierarchical B-Tree navigator
# ---------------------------------------------------------------------------

@dataclass
class PointerNode:
    """Node in the 64-way System-1 B-Tree pointer hierarchy."""

    path: tuple[int, ...]
    is_leaf: bool
    cartridge_tokens: int
    centroid: np.ndarray
    payload_ref: str = ""
    children: dict[int, "PointerNode"] = field(default_factory=dict)

    @property
    def pointer_tokens(self) -> list[str]:
        return [f"<leaf_{idx:02d}>" for idx in self.path]


@dataclass
class PointerNavigationResult:
    """Result of 2-hop or 5-hop Beam-2 CoW pointer descent."""

    mode: str  # "2hop_1B" | "5hop_1T_beam2"
    selected_paths: list[list[str]]
    resolved_payload_refs: list[str]
    hop_count: int
    cow_forks_used: int
    l2_ram_mib_budget: float


class System1PointerTree:
    """64-way hierarchical <leaf_00>..<leaf_63> B-Tree pointer navigator.

    Supports:
      - 2-hop mode (1B tokens = 127.6 MiB L2 RAM budget, 512-tok Global-3 leaves,
        256-tok Directory Cartridges).
      - 5-hop mode (1T tokens = 64^5 leaf address space, Beam-2 CoW descent).
    """

    def __init__(
        self,
        *,
        branching_factor: int = POINTER_BRANCHING_FACTOR,
        centroid_dim: int = 16,
        directory_tokens: int = DIRECTORY_CARTRIDGE_TOKENS,
        leaf_tokens: int = GLOBAL3_LEAF_TOKENS,
    ) -> None:
        if branching_factor != 64:
            raise ValueError("System1PointerTree requires branching_factor=64 (<leaf_00>..<leaf_63>)")
        self.branching_factor = branching_factor
        self.centroid_dim = centroid_dim
        self.directory_tokens = directory_tokens
        self.leaf_tokens = leaf_tokens
        self.root = PointerNode(
            path=(),
            is_leaf=False,
            cartridge_tokens=directory_tokens,
            centroid=np.zeros(centroid_dim, dtype=np.float32),
            payload_ref="root",
        )

    @staticmethod
    def format_leaf_pointer(idx: int) -> str:
        if not (0 <= idx < POINTER_BRANCHING_FACTOR):
            raise ValueError(f"Pointer index out of range [0, 63]: {idx}")
        return f"<leaf_{idx:02d}>"

    @staticmethod
    def parse_leaf_pointer(token: str) -> int:
        m = LEAF_POINTER_PATTERN.match(token.strip())
        if not m:
            raise ValueError(f"Invalid leaf pointer token {token!r}; expected <leaf_00>..<leaf_63>")
        return int(m.group(1))

    @staticmethod
    def capacity_spec(num_hops: int) -> dict[str, Any]:
        """Return exact architectural capacity & L2 RAM footprint metrics."""
        if num_hops == 2:
            return {
                "num_hops": 2,
                "branching_factor": POINTER_BRANCHING_FACTOR,
                "directory_cartridge_tokens": DIRECTORY_CARTRIDGE_TOKENS,
                "global3_leaf_tokens": GLOBAL3_LEAF_TOKENS,
                "addressable_leaf_slots": POINTER_BRANCHING_FACTOR ** 2,
                "target_scale_tokens": TWO_HOP_SCALE_TOKENS,
                "l2_ram_mib": TWO_HOP_1B_L2_RAM_MIB,
            }
        if num_hops == 5:
            return {
                "num_hops": 5,
                "branching_factor": POINTER_BRANCHING_FACTOR,
                "directory_cartridge_tokens": DIRECTORY_CARTRIDGE_TOKENS,
                "global3_leaf_tokens": GLOBAL3_LEAF_TOKENS,
                "addressable_leaf_slots": POINTER_BRANCHING_FACTOR ** 5,
                "target_scale_tokens": FIVE_HOP_SCALE_TOKENS,
                "beam_width": 2,
            }
        return {
            "num_hops": num_hops,
            "branching_factor": POINTER_BRANCHING_FACTOR,
            "directory_cartridge_tokens": DIRECTORY_CARTRIDGE_TOKENS,
            "global3_leaf_tokens": GLOBAL3_LEAF_TOKENS,
            "addressable_leaf_slots": POINTER_BRANCHING_FACTOR ** num_hops,
        }

    def insert_leaf(
        self,
        path: Sequence[int],
        payload_ref: str,
        centroid: np.ndarray | None = None,
    ) -> PointerNode:
        """Insert a Global-3 leaf at the given 64-way path (depth 2 for 1B, depth 5 for 1T)."""
        if not path:
            raise ValueError("Path must be non-empty")
        node = self.root
        for depth_idx, slot in enumerate(path):
            if not (0 <= slot < self.branching_factor):
                raise ValueError(f"Slot {slot} out of [0, 63]")
            is_last = depth_idx == len(path) - 1
            if slot not in node.children:
                vec = (
                    np.asarray(centroid, dtype=np.float32)
                    if centroid is not None
                    else self._default_centroid(path[: depth_idx + 1])
                )
                node.children[slot] = PointerNode(
                    path=tuple(path[: depth_idx + 1]),
                    is_leaf=is_last,
                    cartridge_tokens=self.leaf_tokens if is_last else self.directory_tokens,
                    centroid=vec,
                    payload_ref=payload_ref if is_last else f"dir:{path[: depth_idx + 1]}",
                )
            else:
                # Update internal directory centroid with running average
                if centroid is not None and not is_last:
                    c = np.asarray(centroid, dtype=np.float32)
                    node.children[slot].centroid = 0.5 * node.children[slot].centroid + 0.5 * c
            node = node.children[slot]
        node.is_leaf = True
        node.cartridge_tokens = self.leaf_tokens
        node.payload_ref = payload_ref
        if centroid is not None:
            node.centroid = np.asarray(centroid, dtype=np.float32)
        return node

    def _default_centroid(self, path: Sequence[int]) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(str(tuple(path)).encode()).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.centroid_dim).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    def navigate_2hop(self, hop0_token: str, hop1_token: str) -> PointerNavigationResult:
        """Execute deterministic 2-hop (<leaf_XX>, <leaf_YY>) 1B-token pointer lookup."""
        i0 = self.parse_leaf_pointer(hop0_token)
        i1 = self.parse_leaf_pointer(hop1_token)
        if i0 not in self.root.children:
            raise KeyError(f"Missing L1 directory cartridge at {hop0_token}")
        l1 = self.root.children[i0]
        if i1 not in l1.children:
            raise KeyError(f"Missing Global-3 leaf at {hop0_token}{hop1_token}")
        leaf = l1.children[i1]
        return PointerNavigationResult(
            mode="2hop_1B",
            selected_paths=[[hop0_token, hop1_token]],
            resolved_payload_refs=[leaf.payload_ref],
            hop_count=2,
            cow_forks_used=0,
            l2_ram_mib_budget=TWO_HOP_1B_L2_RAM_MIB,
        )

    def beam2_cow_descent(
        self,
        query_vec: np.ndarray,
        *,
        depth: int = 5,
        beam_width: int = 2,
        runtime: KVHawkPagedRuntime | None = None,
    ) -> PointerNavigationResult:
        """Execute 5-hop (1T-token) Beam-2 CoW pointer descent over the 64-way B-Tree."""
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = q / (np.linalg.norm(q) + 1e-8)

        beam: list[tuple[float, PointerNode]] = [(0.0, self.root)]
        cow_forks_used = 0

        for _hop in range(depth):
            candidates: list[tuple[float, PointerNode]] = []
            for score_so_far, node in beam:
                if not node.children:
                    candidates.append((score_so_far, node))
                    continue
                for child in node.children.values():
                    c = child.centroid
                    cos = float(np.dot(q_norm, c / (np.linalg.norm(c) + 1e-8)))
                    candidates.append((score_so_far + cos, child))
            candidates.sort(key=lambda pair: pair[0], reverse=True)
            beam = candidates[:beam_width]

            # If wired to a live KVHawkPagedRuntime, exercise Beam-2 CoW fork & fold per hop
            if runtime is not None and len(beam) > 1:
                active_branches: list[str] = []
                for b_idx, (_sc, b_node) in enumerate(beam):
                    if len(runtime.active_speculative_branches) < MAX_SPECULATIVE_BRANCHES:
                        desc = runtime.cow_fork("trunk", branch_id=f"beam_h{_hop}_b{b_idx}")
                        active_branches.append(desc.branch_id)
                        cow_forks_used += 1
                # Fold speculative beam branches cleanly so trunk stays bounded
                for bid in active_branches:
                    runtime.compact_and_fold(bid, folded_summary_tokens=[1, 2, 3, 4])

        return PointerNavigationResult(
            mode="5hop_1T_beam2" if depth == 5 else f"{depth}hop_beam{beam_width}",
            selected_paths=[node.pointer_tokens for _sc, node in beam],
            resolved_payload_refs=[node.payload_ref for _sc, node in beam],
            hop_count=depth,
            cow_forks_used=cow_forks_used,
            l2_ram_mib_budget=TWO_HOP_1B_L2_RAM_MIB,
        )


# ---------------------------------------------------------------------------
# PreemptibleDualChannelRouter: <act:...>, <speak>...</speak>, <text>...</text>
# ---------------------------------------------------------------------------

_TAG_TOKEN_RE = re.compile(r"(<act:[^>]+>|</?speak>|</?text>)")


@dataclass
class InterruptReceipt:
    """Telemetry receipt for an emergency reflex interrupt."""

    reason: str
    flushed_tts_tokens: int
    urgent_act_enqueued: str | None
    interrupt_latency_us: float


class PreemptibleDualChannelRouter:
    """Concurrent <act:...>, <speak>...</speak>, <text>...</text> token router.

    Supports immediate TTS ring-buffer flush via trigger_emergency_interrupt()
    for 5-10 Hz Diablo 2 Reflex preemption.
    """

    def __init__(self, *, tts_ring_capacity: int = 256) -> None:
        self.act_queue: collections.deque[str] = collections.deque()
        self.tts_ring_buffer: collections.deque[str] = collections.deque(maxlen=tts_ring_capacity)
        self.text_buffer: list[str] = []
        self._active_channel: str = "text"
        self.interrupt_count: int = 0
        self.total_flushed_tts_tokens: int = 0

    def feed_token(self, token: str) -> None:
        """Route a single token or composite chunk across <act:...>, <speak>, and <text>."""
        parts = _TAG_TOKEN_RE.split(token)
        for part in parts:
            if not part:
                continue
            if part.startswith("<act:") and part.endswith(">"):
                self.act_queue.append(part)
            elif part == "<speak>":
                self._active_channel = "speak"
            elif part == "</speak>":
                self._active_channel = "text"
            elif part == "<text>":
                self._active_channel = "text"
            elif part == "</text>":
                self._active_channel = "text"
            else:
                if self._active_channel == "speak":
                    self.tts_ring_buffer.append(part)
                else:
                    self.text_buffer.append(part)

    def feed_stream(self, tokens: Iterable[str]) -> None:
        for tok in tokens:
            self.feed_token(tok)

    def trigger_emergency_interrupt(
        self,
        reason: str,
        *,
        urgent_act: str | None = None,
    ) -> InterruptReceipt:
        """Immediately flush TTS ring buffer and preempt with urgent reflex action."""
        t0 = time.perf_counter()
        flushed = len(self.tts_ring_buffer)
        self.tts_ring_buffer.clear()
        self._active_channel = "text"
        self.interrupt_count += 1
        self.total_flushed_tts_tokens += flushed
        if urgent_act is not None:
            self.act_queue.appendleft(urgent_act)
        latency_us = (time.perf_counter() - t0) * 1_000_000.0
        return InterruptReceipt(
            reason=reason,
            flushed_tts_tokens=flushed,
            urgent_act_enqueued=urgent_act,
            interrupt_latency_us=latency_us,
        )

    def drain_actions(self) -> list[str]:
        out = list(self.act_queue)
        self.act_queue.clear()
        return out

    def drain_tts(self) -> str:
        out = "".join(self.tts_ring_buffer)
        self.tts_ring_buffer.clear()
        return out

    def drain_text(self) -> str:
        out = "".join(self.text_buffer)
        self.text_buffer.clear()
        return out


# ---------------------------------------------------------------------------
# WhiskerPool: Speculative Pre-Loading & O(1) Pointer-Flip Primitive (K <= 4)
# ---------------------------------------------------------------------------


@dataclass
class WhiskerSlot:
    """Armed speculative reaction whisker sharing Trunk pages via O(1) CoW ref-counting."""

    whisker_id: str
    trigger_predicate: Callable[[dict[str, Any]], bool] | str
    branch: BranchDescriptor
    shared_page_ids: list[int]
    preloaded_page_ids: list[int]
    preloaded_first_tokens: list[Any]
    armed_ns: int = field(default_factory=time.perf_counter_ns)
    active: bool = True

    @property
    def all_page_ids(self) -> list[int]:
        return self.branch.all_page_ids


@dataclass
class WhiskerCommitReceipt:
    """Telemetry receipt for an O(1) Whisker pointer-flip commit onto Trunk."""

    whisker_id: str
    opening_tokens: list[Any]
    flip_latency_ms: float
    siblings_dropped: int
    sibling_pages_freed: int
    committed_page_ids: list[int]
    trunk_cow_generation: int

    @property
    def preloaded_first_tokens(self) -> list[Any]:
        return self.opening_tokens


@dataclass
class WhiskerDropReceipt:
    """Telemetry receipt for O(1) Whisker eviction via ref_count--."""

    whisker_id: str
    pages_freed: int
    eviction_us: float


class WhiskerPool:
    """Speculative Pre-Loading Whisker Pool over KVHawkPagedRuntime (ZERO_TORCH_OK).

    Arms up to `max_active_whiskers` (hard cap K <= 4) speculative reaction shards by
    O(1) CoW-forking the Trunk (zero base KV duplication) and pre-loading reaction KV
    pages + opening `<act:...>`/`<speak>` tokens while the non-KV world unfolds.

    When a trigger fires:
      - `commit_whisker(whisker_id)` flips the Trunk's active page-table pointer directly
        onto the pre-loaded Whisker shard in O(1) (< 1 ms), drops all sibling unfired
        Whiskers via `ref_count--` (O(1) eviction, 0 leaked pages), and returns the
        ready-to-stream opening tokens.
      - `drop_whisker(whisker_id)` / `drop_all_whiskers()` evict expired/missed whiskers
        in O(1) with 0 leaked pages.
    """

    def __init__(
        self,
        runtime: KVHawkPagedRuntime,
        *,
        max_active_whiskers: int = MAX_ACTIVE_WHISKERS,
    ) -> None:
        if not (1 <= max_active_whiskers <= MAX_ACTIVE_WHISKERS):
            raise ValueError(
                f"max_active_whiskers must be in [1, {MAX_ACTIVE_WHISKERS}], got {max_active_whiskers}"
            )
        self.runtime = runtime
        self.max_active_whiskers = int(max_active_whiskers)
        self._slots: dict[str, WhiskerSlot] = {}
        self.total_armed: int = 0
        self.total_committed: int = 0
        self.total_dropped: int = 0

    @property
    def active_whisker_ids(self) -> list[str]:
        return list(self._slots.keys())

    @property
    def active_count(self) -> int:
        return len(self._slots)

    def get_whisker(self, whisker_id: str) -> WhiskerSlot:
        if whisker_id not in self._slots:
            raise KeyError(f"Unknown active whisker_id {whisker_id!r}")
        return self._slots[whisker_id]

    def _materialize_preloaded_pages(
        self,
        domain_id: str,
        preloaded_kv_pages: Sequence[Any],
    ) -> list[int]:
        """Materialize reaction KV shard pages into runtime._pages (no base duplication)."""
        page_ids: list[int] = []
        for idx, item in enumerate(preloaded_kv_pages):
            if isinstance(item, int):
                page = self.runtime.get_page(item)
                page.ref_count += 1
                page_ids.append(page.page_id)
            elif isinstance(item, PhysicalKVPage):
                if item.page_id in self.runtime._pages:
                    self.runtime._pages[item.page_id].ref_count += 1
                    page_ids.append(item.page_id)
                else:
                    alloc = self.runtime._alloc_page(
                        block_tokens=item.block_tokens,
                        tier=item.tier,
                        domain_id=item.domain_id or domain_id,
                        token_ids=item.token_ids,
                        kv_payload=item.kv_payload,
                        indices_3bit=item.indices_3bit,
                        norms_fp16=item.norms_fp16,
                        is_cot=item.is_cot,
                        pinned=False,
                        pass_id=item.pass_id,
                        layer_id=item.layer_id,
                        slot_index=item.slot_index,
                        short_conv_tail=item.short_conv_tail,
                    )
                    page_ids.append(alloc.page_id)
            elif isinstance(item, dict):
                toks = list(item.get("token_ids", [9000 + idx]))
                payload = item.get("kv_payload")
                arr = (
                    np.asarray(payload)
                    if payload is not None
                    else np.full((max(1, len(toks)), 8), 0.75, dtype=np.float16)
                )
                alloc = self.runtime._alloc_page(
                    block_tokens=int(item.get("block_tokens", len(toks))),
                    tier=str(item.get("tier", "l1_hbm")),
                    domain_id=str(item.get("domain_id", domain_id)),
                    token_ids=toks,
                    kv_payload=arr,
                    is_cot=bool(item.get("is_cot", False)),
                    pinned=False,
                    pass_id=int(item.get("pass_id", 0)),
                    layer_id=int(item.get("layer_id", 0)),
                    slot_index=int(item.get("slot_index", idx)),
                    short_conv_tail=item.get("short_conv_tail"),
                )
                page_ids.append(alloc.page_id)
            elif isinstance(item, np.ndarray):
                n_toks = int(item.shape[0]) if item.ndim >= 1 and item.shape[0] > 0 else 1
                alloc = self.runtime._alloc_page(
                    block_tokens=n_toks,
                    tier="l1_hbm",
                    domain_id=domain_id,
                    token_ids=list(range(9100 + idx * 16, 9100 + idx * 16 + n_toks)),
                    kv_payload=item,
                    is_cot=False,
                    pinned=False,
                    slot_index=idx,
                )
                page_ids.append(alloc.page_id)
            else:
                raise TypeError(
                    f"Unsupported preloaded_kv_pages entry type: {type(item).__name__}"
                )
        return page_ids

    def arm_whisker(
        self,
        whisker_id: str,
        trigger_predicate: Callable[[dict[str, Any]], bool] | str,
        preloaded_kv_pages: Sequence[Any],
        preloaded_first_tokens: Sequence[Any],
        *,
        preloaded_short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> WhiskerSlot:
        """O(1) CoW-fork Trunk and pre-load a speculative reaction KV shard + opening tokens + conv tail."""
        if whisker_id in self._slots:
            raise ValueError(f"Whisker {whisker_id!r} is already armed")
        if len(self._slots) >= self.max_active_whiskers:
            raise RuntimeError(
                f"WhiskerPool cap reached ({self.max_active_whiskers} active whiskers; hard cap K <= {MAX_ACTIVE_WHISKERS})"
            )

        trunk = self.runtime.get_branch("trunk")
        if not trunk.active:
            raise RuntimeError("Cannot arm whisker on inactive trunk")

        # O(1) CoW-fork of Trunk page-table pointers (zero base KV payload duplication)
        shared_page_ids = list(trunk.all_page_ids)
        for pid in shared_page_ids:
            self.runtime._pages[pid].ref_count += 1

        preloaded_page_ids = self._materialize_preloaded_pages(
            trunk.domain_id, preloaded_kv_pages
        )

        whisker_page_index = dict(trunk.page_index)
        whisker_conv_tail = _clone_short_conv_tail(trunk.short_conv_tail) or {}
        for pid in preloaded_page_ids:
            pg = self.runtime.get_page(pid)
            whisker_page_index[pg.looped_key] = pid
            if pg.short_conv_tail:
                for k, v in pg.short_conv_tail.items():
                    whisker_conv_tail[k] = v.copy()
        if preloaded_short_conv_tail is not None:
            for k, v in (_clone_short_conv_tail(preloaded_short_conv_tail) or {}).items():
                whisker_conv_tail[k] = v

        branch = BranchDescriptor(
            branch_id=f"whisker:{whisker_id}",
            parent_id="trunk",
            domain_id=trunk.domain_id,
            zone0_page_ids=list(trunk.zone0_page_ids),
            zone1_page_ids=list(trunk.zone1_page_ids),
            dynamic_page_ids=list(trunk.dynamic_page_ids) + list(preloaded_page_ids),
            cot_page_ids=list(trunk.cot_page_ids),
            page_index=whisker_page_index,
            short_conv_tail=whisker_conv_tail,
            cow_generation=trunk.cow_generation + 1,
        )

        slot = WhiskerSlot(
            whisker_id=whisker_id,
            trigger_predicate=trigger_predicate,
            branch=branch,
            shared_page_ids=shared_page_ids,
            preloaded_page_ids=preloaded_page_ids,
            preloaded_first_tokens=list(preloaded_first_tokens),
        )
        self._slots[whisker_id] = slot
        self.total_armed += 1
        self.runtime.total_cow_forks += 1
        return slot

    def evaluate_triggers(self, world_event: dict[str, Any]) -> str | None:
        """Evaluate callable trigger predicates across armed whiskers; return first matching ID."""
        for wid, slot in self._slots.items():
            if callable(slot.trigger_predicate) and bool(slot.trigger_predicate(world_event)):
                return wid
        return None

    def drop_whisker(self, whisker_id: str) -> WhiskerDropReceipt:
        """O(1) eviction of an unfired/expired whisker via ref_count-- (0 leaked pages/tails)."""
        if whisker_id not in self._slots:
            raise KeyError(f"Unknown active whisker_id {whisker_id!r}")
        t0 = time.perf_counter()
        slot = self._slots.pop(whisker_id)
        freed = 0
        for pid in slot.all_page_ids:
            if self.runtime._release_page_ref(pid):
                freed += 1
        slot.active = False
        slot.branch.active = False
        slot.branch.zone0_page_ids.clear()
        slot.branch.zone1_page_ids.clear()
        slot.branch.dynamic_page_ids.clear()
        slot.branch.cot_page_ids.clear()
        slot.branch.page_index.clear()
        slot.branch.short_conv_tail.clear()
        self.total_dropped += 1
        eviction_us = (time.perf_counter() - t0) * 1_000_000.0
        return WhiskerDropReceipt(
            whisker_id=whisker_id,
            pages_freed=freed,
            eviction_us=eviction_us,
        )

    def drop_all_whiskers(self) -> int:
        """O(1) eviction of all armed whiskers (0 leaked pages). Returns total pages freed."""
        total_freed = 0
        for wid in list(self._slots.keys()):
            rec = self.drop_whisker(wid)
            total_freed += rec.pages_freed
        return total_freed

    def commit_whisker(self, whisker_id: str) -> WhiskerCommitReceipt:
        """O(1) pointer flip of Trunk onto the fired Whisker shard + sibling eviction (< 1 ms).

        Drops all sibling unfired Whiskers via `ref_count--` (0 leaked pages) and flips
        both `page_index` and `short_conv_tail` onto Trunk in O(1).
        """
        if whisker_id not in self._slots:
            raise KeyError(f"Unknown active whisker_id {whisker_id!r}")

        t0 = time.perf_counter()
        winner = self._slots.pop(whisker_id)

        # 1. Drop all unfired sibling whiskers in O(1) via ref_count--
        sibling_ids = list(self._slots.keys())
        sibling_pages_freed = 0
        for sib_id in sibling_ids:
            rec = self.drop_whisker(sib_id)
            sibling_pages_freed += rec.pages_freed

        # 2. O(1) pointer flip: Trunk adopts winner's page-table lists, page_index & short_conv_tail
        trunk = self.runtime.get_branch("trunk")
        old_trunk_pages = list(trunk.all_page_ids)

        trunk.zone0_page_ids = winner.branch.zone0_page_ids
        trunk.zone1_page_ids = winner.branch.zone1_page_ids
        trunk.dynamic_page_ids = winner.branch.dynamic_page_ids
        trunk.cot_page_ids = winner.branch.cot_page_ids
        trunk.page_index = winner.branch.page_index
        trunk.short_conv_tail = winner.branch.short_conv_tail
        trunk.cow_generation = winner.branch.cow_generation
        trunk.last_tick_ns = time.perf_counter_ns()

        for pid in old_trunk_pages:
            self.runtime._release_page_ref(pid)

        winner.active = False
        winner.branch.active = False
        self.total_committed += 1
        flip_latency_ms = (time.perf_counter() - t0) * 1000.0

        return WhiskerCommitReceipt(
            whisker_id=whisker_id,
            opening_tokens=list(winner.preloaded_first_tokens),
            flip_latency_ms=flip_latency_ms,
            siblings_dropped=len(sibling_ids),
            sibling_pages_freed=sibling_pages_freed,
            committed_page_ids=list(winner.preloaded_page_ids),
            trunk_cow_generation=trunk.cow_generation,
        )
