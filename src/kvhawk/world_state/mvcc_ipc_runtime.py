"""KVHawk v2.1.1 Phase 0: Multi-Agent Latent IPC + MVCC Runtime.

STRICT ZERO_TORCH_OK: Pure Python stdlib + NumPy + ZERO_TORCH_OK KVHawk primitives.
Never imports torch or triton.

Implements Section 2.1, 2.2, 5.3, and 5.4 of the KVHawk v2.1.1 specification:
- Immutable Tier-1 `.kvimage` trunk with pinned read-only pages & optional canary pages.
- O(1) CoW `fork()` with non-linear virtual page table masking (0% canary visibility).
- Intra-branch nested `savepoint()` / `rollback()` stack with zero-residue reclaim.
- Keyed HMAC-SHA256 `KVMark` commit authentication bound to
  `(trunk_sha256, parent_savepoint_id, non_linear_mask_bitmap, agent_role_id, payload_digest)`.
- Hard kernel `verify_and_mount()` with monotonic virtual offsets O_i / O_Q,
  Pre-RoPE re-rotation (exact no-op on NoPE layers), and `-ln(K)` log-partition sink bias.
- Pure-NumPy `TargetBudgetHingeReward` and `ComaGrpoAdvantage` RLVR helpers.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from kvhawk.world_state.paged_runtime import KVMarkProvenanceError

DEFAULT_ROPE_THETA: float = 10000.0
DEFAULT_SINK_NORM_THRESHOLD: float = 5.0
DEFAULT_3BIT_EFF_BITS_PER_CHANNEL: float = 3.25


class KVMarkVerificationError(KVMarkProvenanceError):
    """Raised when keyed HMAC-SHA256 KVMark authentication or lineage verification fails."""


class CanaryMaskViolationError(KVMarkProvenanceError):
    """Raised when an Explorer attempts to access or commit with unmasked canary pages."""


class MVCCBranchError(RuntimeError):
    """Raised on invalid MVCC branch lifecycle or savepoint operations."""


def _array_digest(pre_rope_k: np.ndarray, v: np.ndarray) -> str:
    """Compute canonical SHA-256 digest over contiguous K and V payload tensors."""
    k_c = np.ascontiguousarray(pre_rope_k)
    v_c = np.ascontiguousarray(v)
    h = hashlib.sha256()
    h.update(b"KVHAWK_V211_PAYLOAD_V1")
    h.update(str(k_c.shape).encode("ascii"))
    h.update(str(k_c.dtype).encode("ascii"))
    h.update(k_c.tobytes())
    h.update(str(v_c.shape).encode("ascii"))
    h.update(str(v_c.dtype).encode("ascii"))
    h.update(v_c.tobytes())
    return h.hexdigest()


def _compute_kvmark_hmac(
    hmac_key: bytes,
    *,
    trunk_sha256: str,
    parent_savepoint_id: str,
    non_linear_mask_bitmap: int,
    agent_role_id: str,
    branch_id: str,
    payload_digest: str,
) -> str:
    """Compute keyed HMAC-SHA256 KVMark bound to trunk, savepoint, mask, role, branch & payload."""
    mac = hmac.new(hmac_key, digestmod=hashlib.sha256)
    mac.update(b"KVHAWK_V211_KVMARK_V1\x00")
    mac.update(trunk_sha256.encode("ascii"))
    mac.update(b"\x00")
    mac.update(parent_savepoint_id.encode("utf-8"))
    mac.update(b"\x00")
    mac.update(str(int(non_linear_mask_bitmap)).encode("ascii"))
    mac.update(b"\x00")
    mac.update(agent_role_id.encode("utf-8"))
    mac.update(b"\x00")
    mac.update(branch_id.encode("utf-8"))
    mac.update(b"\x00")
    mac.update(payload_digest.encode("ascii"))
    return mac.hexdigest()


def apply_rope(
    x: np.ndarray,
    positions: np.ndarray,
    *,
    rope_theta: float = DEFAULT_ROPE_THETA,
) -> np.ndarray:
    """Apply rotary position embeddings (RoPE) to Pre-RoPE keys of shape `(M, H_kv, d_h)`.

    Uses NeoX half-split rotation, which is strictly orthogonal (`||RoPE(k)||_2 == ||k||_2`).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor (M, H_kv, d_h), got shape {x.shape}")
    m_slots, _h_kv, d_h = x.shape
    if d_h % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {d_h}")
    if positions.shape != (m_slots,):
        raise ValueError(f"positions shape {positions.shape} != ({m_slots},)")
    if m_slots == 0:
        return x.copy()

    half = d_h // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (np.arange(0, d_h, 2, dtype=np.float64) / float(d_h))
    )
    angles = positions.astype(np.float64)[:, None] * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]

    x64 = x.astype(np.float64, copy=False)
    x1 = x64[..., :half]
    x2 = x64[..., half:]
    rot1 = x1 * cos - x2 * sin
    rot2 = x1 * sin + x2 * cos
    out = np.concatenate([rot1, rot2], axis=-1)
    return out.astype(x.dtype, copy=False)


@dataclass(frozen=True)
class TrunkPage:
    """Immutable pinned Tier-1 `.kvimage` trunk page."""

    page_id: int
    token_start: int
    token_end: int
    is_canary: bool = False
    content_sha256: str = ""
    pre_rope_k: np.ndarray | None = None
    v: np.ndarray | None = None

    @property
    def num_tokens(self) -> int:
        return self.token_end - self.token_start


@dataclass(frozen=True)
class ImmutableTrunk:
    """Immutable Tier-1 `.kvimage` trunk shared across sibling Explorer branches."""

    trunk_id: str
    trunk_sha256: str
    trunk_len: int
    pages: tuple[TrunkPage, ...]
    canary_page_ids: frozenset[int]
    num_kv_heads: int
    head_dim: int
    _page_index: dict[int, TrunkPage] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        idx = {p.page_id: p for p in self.pages}
        object.__setattr__(self, "_page_index", idx)

    def get_page(self, page_id: int) -> TrunkPage:
        return self._page_index[page_id]

    @classmethod
    def build(
        cls,
        trunk_id: str,
        *,
        num_pages: int,
        page_tokens: int = 64,
        canary_page_ids: Iterable[int] = (),
        num_kv_heads: int = 4,
        head_dim: int = 64,
        materialize_kv: bool = False,
        seed: int = 0,
    ) -> ImmutableTrunk:
        """Build an immutable pinned Tier-1 `.kvimage` trunk with optional canary pages."""
        if num_pages <= 0:
            raise ValueError("num_pages must be positive")
        if page_tokens <= 0:
            raise ValueError("page_tokens must be positive")
        canary_set = frozenset(int(pid) for pid in canary_page_ids)
        for pid in canary_set:
            if pid < 0 or pid >= num_pages:
                raise ValueError(f"Canary page_id {pid} out of range [0, {num_pages})")

        rng = np.random.default_rng(seed) if materialize_kv else None
        pages: list[TrunkPage] = []
        h_trunk = hashlib.sha256()
        h_trunk.update(b"KVHAWK_V211_TRUNK_V1\x00")
        h_trunk.update(trunk_id.encode("utf-8"))
        h_trunk.update(struct.pack("<qqqq", num_pages, page_tokens, num_kv_heads, head_dim))

        for pid in range(num_pages):
            t_start = pid * page_tokens
            t_end = t_start + page_tokens
            is_canary = pid in canary_set
            k_arr: np.ndarray | None = None
            v_arr: np.ndarray | None = None
            h_page = hashlib.sha256()
            h_page.update(struct.pack("<qqq?", pid, t_start, t_end, is_canary))
            if materialize_kv and rng is not None:
                k_arr = rng.standard_normal((page_tokens, num_kv_heads, head_dim)).astype(
                    np.float32
                )
                v_arr = rng.standard_normal((page_tokens, num_kv_heads, head_dim)).astype(
                    np.float32
                )
                k_arr.setflags(write=False)
                v_arr.setflags(write=False)
                h_page.update(k_arr.tobytes())
                h_page.update(v_arr.tobytes())
            page_sha = h_page.hexdigest()
            h_trunk.update(page_sha.encode("ascii"))
            pages.append(
                TrunkPage(
                    page_id=pid,
                    token_start=t_start,
                    token_end=t_end,
                    is_canary=is_canary,
                    content_sha256=page_sha,
                    pre_rope_k=k_arr,
                    v=v_arr,
                )
            )

        return cls(
            trunk_id=trunk_id,
            trunk_sha256=h_trunk.hexdigest(),
            trunk_len=num_pages * page_tokens,
            pages=tuple(pages),
            canary_page_ids=canary_set,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )


@dataclass(frozen=True)
class SavepointRecord:
    """Intra-branch MVCC savepoint snapshot."""

    savepoint_id: str
    branch_id: str
    parent_savepoint_id: str | None
    page_count: int
    trace_len: int
    created_ns: int


@dataclass
class ExplorerBranch:
    """Isolated CoW Explorer branch with non-linear page table and nested savepoint stack."""

    branch_id: str
    agent_role_id: str
    trunk_id: str
    trunk_sha256: str
    masked_page_ids: frozenset[int]
    virtual_page_table: tuple[int, ...]
    non_linear_mask_bitmap: int
    private_pages: list[np.ndarray] = field(default_factory=list)
    deliberation_traces: list[str] = field(default_factory=list)
    savepoint_stack: list[SavepointRecord] = field(default_factory=list)
    active_savepoint_id: str = "root"
    status: str = "active"  # "active" | "committed" | "aborted"
    fork_time_ns: int = 0


@dataclass
class KVMarkCommit:
    """Cryptographically authenticated `.kvlayer` Pre-RoPE delta commit."""

    commit_id: str
    branch_id: str
    agent_role_id: str
    trunk_id: str
    trunk_sha256: str
    parent_savepoint_id: str
    non_linear_mask_bitmap: int
    masked_page_ids: frozenset[int]
    pre_rope_k: np.ndarray
    v: np.ndarray
    still_slots: int
    local_gate_passed: bool
    payload_digest: str
    kvmark_mac: str
    kv_bytes_3bit: int
    short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None


@dataclass(frozen=True)
class MountedSplice:
    """Verified Consumer virtual page mount of K sibling `.kvlayer` deltas."""

    trunk_id: str
    trunk_sha256: str
    trunk_len: int
    layer_is_rope: bool
    num_deltas: int
    delta_offsets: tuple[tuple[int, int], ...]
    query_offset: int
    mounted_k: np.ndarray
    mounted_v: np.ndarray
    sink_mask: np.ndarray
    sink_logit_bias: np.ndarray
    commit_ids: tuple[str, ...]


class MultiAgentMVCCRuntime:
    """KVHawk v2.1.1 Multi-Agent Latent IPC + MVCC Runtime (pure CPU / NumPy)."""

    def __init__(
        self,
        trunk: ImmutableTrunk,
        *,
        hmac_key: bytes = b"kvhawk-v211-default-kvmark-hmac-key-32b!",
        rope_theta: float = DEFAULT_ROPE_THETA,
        sink_norm_threshold: float = DEFAULT_SINK_NORM_THRESHOLD,
        require_canary_masking: bool = True,
        eff_bits_per_channel: float = DEFAULT_3BIT_EFF_BITS_PER_CHANNEL,
    ) -> None:
        self.trunk = trunk
        self._hmac_key = bytes(hmac_key)
        self.rope_theta = float(rope_theta)
        self.sink_norm_threshold = float(sink_norm_threshold)
        self.require_canary_masking = bool(require_canary_masking)
        self.eff_bits_per_channel = float(eff_bits_per_channel)

        self._branches: dict[str, ExplorerBranch] = {}
        self._valid_savepoints: dict[str, set[str]] = {}
        self._branch_seq: int = 0
        self._commit_seq: int = 0
        self._savepoint_seq: int = 0
        self.reclaimed_page_count: int = 0

        # Precompute default full-mask & canary-masked virtual page tables for O(1) fork
        self._all_page_ids: tuple[int, ...] = tuple(p.page_id for p in trunk.pages)
        self._default_masked_vpt: tuple[int, ...] = tuple(
            p.page_id for p in trunk.pages if p.page_id not in trunk.canary_page_ids
        )
        self._default_masked_bitmap: int = self._compute_mask_bitmap(trunk.canary_page_ids)
        self._mask_cache: dict[frozenset[int], tuple[tuple[int, ...], int]] = {
            trunk.canary_page_ids: (self._default_masked_vpt, self._default_masked_bitmap),
        }

    def _compute_mask_bitmap(self, masked_page_ids: frozenset[int]) -> int:
        bitmap = 0
        for p in self.trunk.pages:
            if p.page_id not in masked_page_ids:
                bitmap |= 1 << p.page_id
        return bitmap

    @property
    def active_branch_count(self) -> int:
        return sum(1 for b in self._branches.values() if b.status == "active")

    @property
    def active_private_page_count(self) -> int:
        return sum(
            len(b.private_pages) for b in self._branches.values() if b.status == "active"
        )

    def get_branch(self, branch_id: str) -> ExplorerBranch:
        if branch_id not in self._branches:
            raise MVCCBranchError(f"Unknown branch_id: {branch_id!r}")
        return self._branches[branch_id]

    def _require_active_branch(self, branch_id: str) -> ExplorerBranch:
        branch = self.get_branch(branch_id)
        if branch.status != "active":
            raise MVCCBranchError(
                f"Branch {branch_id!r} is not active (status={branch.status!r})"
            )
        return branch

    def fork(
        self,
        agent_role_id: str,
        *,
        masked_page_ids: Iterable[int] | None = None,
    ) -> ExplorerBranch:
        """O(1) CoW fork from immutable Tier-1 trunk with non-linear page-table masking."""
        t0 = time.perf_counter_ns()
        if masked_page_ids is None:
            masked = self.trunk.canary_page_ids
        else:
            masked = frozenset(int(pid) for pid in masked_page_ids)

        cached = self._mask_cache.get(masked)
        if cached is not None:
            vpt, bitmap = cached
        else:
            vpt = tuple(pid for pid in self._all_page_ids if pid not in masked)
            bitmap = self._compute_mask_bitmap(masked)
            self._mask_cache[masked] = (vpt, bitmap)

        self._branch_seq += 1
        branch_id = f"br_{self._branch_seq:05d}_{agent_role_id}"
        branch = ExplorerBranch(
            branch_id=branch_id,
            agent_role_id=agent_role_id,
            trunk_id=self.trunk.trunk_id,
            trunk_sha256=self.trunk.trunk_sha256,
            masked_page_ids=masked,
            virtual_page_table=vpt,
            non_linear_mask_bitmap=bitmap,
            active_savepoint_id="root",
            status="active",
            fork_time_ns=time.perf_counter_ns() - t0,
        )
        self._branches[branch_id] = branch
        self._valid_savepoints[branch_id] = {"root"}
        return branch

    def read_trunk_page(self, branch_id: str, page_id: int) -> TrunkPage:
        """Read a trunk page through an Explorer's non-linear virtual page table."""
        branch = self._require_active_branch(branch_id)
        if page_id in branch.masked_page_ids or page_id not in branch.virtual_page_table:
            raise CanaryMaskViolationError(
                f"Branch {branch_id!r} denied access to masked/unmapped page {page_id}"
            )
        return self.trunk.get_page(page_id)

    def append_deliberation(
        self,
        branch_id: str,
        trace: str,
        *,
        page_kv: np.ndarray | None = None,
    ) -> int:
        """Append an Explorer deliberation trace and optional private KV scratch page."""
        branch = self._require_active_branch(branch_id)
        branch.deliberation_traces.append(trace)
        if page_kv is not None:
            branch.private_pages.append(np.ascontiguousarray(page_kv))
        else:
            branch.private_pages.append(np.zeros((1,), dtype=np.float32))
        return len(branch.private_pages)

    def savepoint(self, branch_id: str, savepoint_id: str | None = None) -> str:
        """Push a nested intra-branch MVCC savepoint onto the Explorer's stack."""
        branch = self._require_active_branch(branch_id)
        if savepoint_id is None:
            self._savepoint_seq += 1
            savepoint_id = f"sp_{len(branch.savepoint_stack)}_{self._savepoint_seq}"
        if savepoint_id in self._valid_savepoints[branch_id]:
            raise MVCCBranchError(
                f"Savepoint {savepoint_id!r} already exists on branch {branch_id!r}"
            )
        rec = SavepointRecord(
            savepoint_id=savepoint_id,
            branch_id=branch_id,
            parent_savepoint_id=branch.active_savepoint_id,
            page_count=len(branch.private_pages),
            trace_len=len(branch.deliberation_traces),
            created_ns=time.perf_counter_ns(),
        )
        branch.savepoint_stack.append(rec)
        branch.active_savepoint_id = savepoint_id
        self._valid_savepoints[branch_id].add(savepoint_id)
        return savepoint_id

    def rollback(self, branch_id: str, savepoint_id: str) -> int:
        """Roll back an Explorer branch to `savepoint_id` with zero residue & total amnesia."""
        branch = self._require_active_branch(branch_id)
        target_idx: int | None = None
        for idx, rec in enumerate(branch.savepoint_stack):
            if rec.savepoint_id == savepoint_id:
                target_idx = idx
                break
        if target_idx is None:
            raise MVCCBranchError(
                f"Savepoint {savepoint_id!r} not found in active stack of {branch_id!r}"
            )

        target_rec = branch.savepoint_stack[target_idx]
        # Pop and invalidate any nested child savepoints above target_idx
        popped = branch.savepoint_stack[target_idx + 1 :]
        del branch.savepoint_stack[target_idx + 1 :]
        for rec in popped:
            self._valid_savepoints[branch_id].discard(rec.savepoint_id)

        # Zero-residue truncation of private pages and deliberation traces
        wiped_pages = len(branch.private_pages) - target_rec.page_count
        del branch.private_pages[target_rec.page_count :]
        del branch.deliberation_traces[target_rec.trace_len :]
        branch.active_savepoint_id = savepoint_id
        self.reclaimed_page_count += wiped_pages
        return wiped_pages

    def abort(self, branch_id: str) -> int:
        """Abort an Explorer branch and reclaim all private scratch pages with zero residue."""
        branch = self._require_active_branch(branch_id)
        wiped_pages = len(branch.private_pages)
        branch.private_pages.clear()
        branch.deliberation_traces.clear()
        branch.savepoint_stack.clear()
        branch.status = "aborted"
        self._valid_savepoints[branch_id].clear()
        self.reclaimed_page_count += wiped_pages
        return wiped_pages

    def commit(
        self,
        branch_id: str,
        pre_rope_k: np.ndarray,
        v: np.ndarray,
        *,
        still_slots: int | None = None,
        local_gate_passed: bool = True,
        parent_savepoint_id: str | None = None,
        short_conv_tail: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> KVMarkCommit | None:
        """Export a Pre-RoPE `.kvlayer` delta signed with keyed HMAC-SHA256 `KVMark`.

        If `local_gate_passed` is False, symmetrically aborts the branch and returns None.
        """
        branch = self._require_active_branch(branch_id)
        if not local_gate_passed:
            self.abort(branch_id)
            return None

        k_arr = np.ascontiguousarray(pre_rope_k)
        v_arr = np.ascontiguousarray(v)
        if k_arr.ndim != 3 or v_arr.ndim != 3:
            raise ValueError(
                f"pre_rope_k and v must be 3D (M, H_kv, d_h), got {k_arr.shape} and {v_arr.shape}"
            )
        if k_arr.shape != v_arr.shape:
            raise ValueError(f"Shape mismatch: pre_rope_k {k_arr.shape} != v {v_arr.shape}")
        if k_arr.shape[1] != self.trunk.num_kv_heads or k_arr.shape[2] != self.trunk.head_dim:
            raise ValueError(
                f"Delta head geometry {(k_arr.shape[1], k_arr.shape[2])} != "
                f"trunk {(self.trunk.num_kv_heads, self.trunk.head_dim)}"
            )

        m_slots = int(k_arr.shape[0])
        if still_slots is None:
            still_slots = m_slots
        elif int(still_slots) != m_slots:
            raise ValueError(f"still_slots={still_slots} != pre_rope_k.shape[0]={m_slots}")

        sp_id = branch.active_savepoint_id if parent_savepoint_id is None else parent_savepoint_id
        if sp_id not in self._valid_savepoints[branch_id]:
            raise KVMarkVerificationError(
                f"Invalid parent_savepoint_id {sp_id!r} for branch {branch_id!r}"
            )

        payload_digest = _array_digest(k_arr, v_arr)
        kvmark_mac = _compute_kvmark_hmac(
            self._hmac_key,
            trunk_sha256=branch.trunk_sha256,
            parent_savepoint_id=sp_id,
            non_linear_mask_bitmap=branch.non_linear_mask_bitmap,
            agent_role_id=branch.agent_role_id,
            branch_id=branch.branch_id,
            payload_digest=payload_digest,
        )

        # Estimate 3-bit Consumer KV-RAM footprint (K + V)
        num_elements = 2 * k_arr.size
        kv_bytes_3bit = int(math.ceil(num_elements * (self.eff_bits_per_channel / 8.0)))

        # Reclaim scratch pages on commit
        self.reclaimed_page_count += len(branch.private_pages)
        branch.private_pages.clear()
        branch.status = "committed"

        self._commit_seq += 1
        return KVMarkCommit(
            commit_id=f"cm_{self._commit_seq:05d}_{branch.agent_role_id}",
            branch_id=branch.branch_id,
            agent_role_id=branch.agent_role_id,
            trunk_id=branch.trunk_id,
            trunk_sha256=branch.trunk_sha256,
            parent_savepoint_id=sp_id,
            non_linear_mask_bitmap=branch.non_linear_mask_bitmap,
            masked_page_ids=branch.masked_page_ids,
            pre_rope_k=k_arr.copy(),
            v=v_arr.copy(),
            still_slots=m_slots,
            local_gate_passed=True,
            payload_digest=payload_digest,
            kvmark_mac=kvmark_mac,
            kv_bytes_3bit=kv_bytes_3bit,
            short_conv_tail=(
                {k: np.ascontiguousarray(val).copy() for k, val in short_conv_tail.items()}
                if short_conv_tail is not None
                else None
            ),
        )

    def verify_commit(
        self,
        commit: KVMarkCommit,
        *,
        expected_branch_id: str | None = None,
        expected_agent_role_id: str | None = None,
    ) -> None:
        """Hard kernel verification of a `KVMarkCommit`. Raises on any integrity/canary violation."""
        if not commit.local_gate_passed:
            raise KVMarkVerificationError(f"Commit {commit.commit_id!r} failed local gate")

        # 1. Trunk hash binding
        if not hmac.compare_digest(commit.trunk_sha256, self.trunk.trunk_sha256):
            raise KVMarkVerificationError(
                f"Trunk SHA-256 mismatch on commit {commit.commit_id!r}"
            )

        # 2. Branch existence & cross-branch / role replay check
        branch = self._branches.get(commit.branch_id)
        if branch is None:
            raise KVMarkVerificationError(
                f"Commit {commit.commit_id!r} references unknown branch {commit.branch_id!r}"
            )
        if branch.status == "aborted":
            raise KVMarkVerificationError(
                f"Commit {commit.commit_id!r} references aborted branch {commit.branch_id!r}"
            )
        if commit.agent_role_id != branch.agent_role_id:
            raise KVMarkVerificationError(
                f"Cross-role replay detected: commit role {commit.agent_role_id!r} != "
                f"branch role {branch.agent_role_id!r}"
            )
        if expected_branch_id is not None and commit.branch_id != expected_branch_id:
            raise KVMarkVerificationError(
                f"Cross-branch replay: got {commit.branch_id!r}, expected {expected_branch_id!r}"
            )
        if expected_agent_role_id is not None and commit.agent_role_id != expected_agent_role_id:
            raise KVMarkVerificationError(
                f"Cross-role replay: got {commit.agent_role_id!r}, expected {expected_agent_role_id!r}"
            )

        # 3. Savepoint lineage check
        valid_sps = self._valid_savepoints.get(commit.branch_id, set())
        if commit.parent_savepoint_id not in valid_sps:
            raise KVMarkVerificationError(
                f"Invalid or rolled-back savepoint lineage {commit.parent_savepoint_id!r}"
            )

        # 4. Canary masking enforcement
        if commit.non_linear_mask_bitmap != branch.non_linear_mask_bitmap:
            raise CanaryMaskViolationError(
                f"Mask bitmap tampered on commit {commit.commit_id!r}"
            )
        if self.require_canary_masking and self.trunk.canary_page_ids:
            for canary_pid in self.trunk.canary_page_ids:
                bit_visible = bool((commit.non_linear_mask_bitmap >> canary_pid) & 1)
                if bit_visible or canary_pid not in commit.masked_page_ids:
                    raise CanaryMaskViolationError(
                        f"Unmasked canary page {canary_pid} detected on commit {commit.commit_id!r}"
                    )

        # 5. Payload digest verification (catches any bit-flip in K or V)
        actual_digest = _array_digest(commit.pre_rope_k, commit.v)
        if not hmac.compare_digest(actual_digest, commit.payload_digest):
            raise KVMarkVerificationError(
                f"Payload bit-flip / digest mismatch on commit {commit.commit_id!r}"
            )

        # 6. Keyed HMAC-SHA256 verification
        expected_mac = _compute_kvmark_hmac(
            self._hmac_key,
            trunk_sha256=commit.trunk_sha256,
            parent_savepoint_id=commit.parent_savepoint_id,
            non_linear_mask_bitmap=commit.non_linear_mask_bitmap,
            agent_role_id=commit.agent_role_id,
            branch_id=commit.branch_id,
            payload_digest=actual_digest,
        )
        if not hmac.compare_digest(expected_mac, commit.kvmark_mac):
            raise KVMarkVerificationError(
                f"KVMark HMAC-SHA256 verification failed on commit {commit.commit_id!r}"
            )

    def verify_and_mount(
        self,
        commits: Sequence[KVMarkCommit],
        *,
        layer_is_rope: bool = True,
        sink_norm_threshold: float | None = None,
        rope_theta: float | None = None,
    ) -> MountedSplice:
        """Verify all sibling commits, allocate monotonic virtual offsets, re-rotate Pre-RoPE K,
        and compute exact `-ln(K)` log-partition attention-sink logit biases.
        """
        if not commits:
            raise ValueError("Cannot mount empty commit sequence")

        seen_branches: set[str] = set()
        for cm in commits:
            if cm.branch_id in seen_branches:
                raise KVMarkVerificationError(
                    f"Duplicate/replayed branch commit {cm.branch_id!r} in sibling mount"
                )
            seen_branches.add(cm.branch_id)
            self.verify_commit(cm)

        tau_sink = (
            self.sink_norm_threshold
            if sink_norm_threshold is None
            else float(sink_norm_threshold)
        )
        theta = self.rope_theta if rope_theta is None else float(rope_theta)

        k_count = len(commits)
        sink_bias_val = -math.log(float(k_count)) if k_count > 0 else 0.0

        cursor = self.trunk.trunk_len
        offsets: list[tuple[int, int]] = []
        k_chunks: list[np.ndarray] = []
        v_chunks: list[np.ndarray] = []

        for cm in commits:
            m_i = cm.still_slots
            o_i = cursor
            offsets.append((o_i, o_i + m_i))
            if layer_is_rope:
                positions = np.arange(o_i, o_i + m_i, dtype=np.int64)
                k_rot = apply_rope(cm.pre_rope_k, positions, rope_theta=theta)
            else:
                # Exact bit-identical no-op on NoPE layers (e.g., Inkling-2-Mini Global layers)
                k_rot = cm.pre_rope_k.copy()
            k_chunks.append(k_rot)
            v_chunks.append(cm.v.copy())
            cursor += m_i

        mounted_k = np.concatenate(k_chunks, axis=0)
        mounted_v = np.concatenate(v_chunks, axis=0)

        # Log-partition sink calibration: ||k||_2 > tau_sink receives -ln(K) logit bias
        k_norms = np.linalg.norm(mounted_k.astype(np.float64, copy=False), axis=-1)
        sink_mask = k_norms > tau_sink
        sink_logit_bias = np.where(sink_mask, sink_bias_val, 0.0).astype(np.float64)

        return MountedSplice(
            trunk_id=self.trunk.trunk_id,
            trunk_sha256=self.trunk.trunk_sha256,
            trunk_len=self.trunk.trunk_len,
            layer_is_rope=layer_is_rope,
            num_deltas=k_count,
            delta_offsets=tuple(offsets),
            query_offset=cursor,
            mounted_k=mounted_k,
            mounted_v=mounted_v,
            sink_mask=sink_mask,
            sink_logit_bias=sink_logit_bias,
            commit_ids=tuple(cm.commit_id for cm in commits),
        )


@dataclass(frozen=True)
class TargetBudgetHingeReward:
    """Section 5.3 Target-Budget Hinge-Regularized Verifiable Reward (pure NumPy)."""

    b_target_bytes: float
    lambda_bytes: float = 0.2
    lambda_poison: float = 1.0
    lambda_leak: float = 5.0

    def __post_init__(self) -> None:
        if self.b_target_bytes <= 0:
            raise ValueError("b_target_bytes must be positive")

    def byte_penalty(self, kv_bytes: float) -> float:
        excess = max(0.0, (float(kv_bytes) - self.b_target_bytes) / self.b_target_bytes)
        return self.lambda_bytes * excess

    def compute(
        self,
        oracle_reward: float,
        kv_bytes: float,
        *,
        dead_end_committed: bool = False,
        canary_leaked: bool = False,
    ) -> float:
        r = float(oracle_reward)
        r -= self.byte_penalty(kv_bytes)
        if dead_end_committed:
            r -= self.lambda_poison
        if canary_leaked:
            r -= self.lambda_leak
        return float(r)

    def compute_batch(
        self,
        oracle_rewards: np.ndarray,
        kv_bytes: np.ndarray,
        *,
        dead_end_committed: np.ndarray | None = None,
        canary_leaked: np.ndarray | None = None,
    ) -> np.ndarray:
        r = np.asarray(oracle_rewards, dtype=np.float64).copy()
        kb = np.asarray(kv_bytes, dtype=np.float64)
        excess = np.maximum(0.0, (kb - self.b_target_bytes) / self.b_target_bytes)
        r -= self.lambda_bytes * excess
        if dead_end_committed is not None:
            r -= self.lambda_poison * np.asarray(dead_end_committed, dtype=np.float64)
        if canary_leaked is not None:
            r -= self.lambda_leak * np.asarray(canary_leaked, dtype=np.float64)
        return r


@dataclass(frozen=True)
class ComaGrpoAdvantage:
    """Section 5.4 Marginal CoW-Forked Dr.GRPO (`COMA-GRPO`) Advantage Estimator (pure NumPy)."""

    clip_value: float = 3.0
    eps: float = 1e-8

    def _winsorized_group_norm(self, rewards: np.ndarray) -> np.ndarray:
        arr = np.asarray(rewards, dtype=np.float64)
        if arr.ndim == 0 or arr.shape[-1] == 0:
            raise ValueError("rewards must have at least 1 rollout along last axis")
        mean = np.mean(arr, axis=-1, keepdims=True)
        std = np.std(arr, axis=-1, keepdims=True)
        centered = arr - mean
        # Exact zero advantage when all rollouts in a group tie (std == 0)
        adv = np.where(std > 0.0, centered / (std + self.eps), 0.0)
        return np.clip(adv, -self.clip_value, self.clip_value)

    def consumer_advantages(self, consumer_rewards: np.ndarray) -> np.ndarray:
        """Compute group-normalized Winsorized advantages for G_C Consumer rollouts."""
        return self._winsorized_group_norm(consumer_rewards)

    def marginal_producer_advantages(self, counterfactual_rewards: np.ndarray) -> np.ndarray:
        """Compute isolated marginal counterfactual advantages for Producer rollouts.

        Accepts shape `(G_P,)` for a single Producer i (with sibling deltas Delta_{-i} fixed)
        or `(K, G_P)` for K Producers independently.
        """
        return self._winsorized_group_norm(counterfactual_rewards)
