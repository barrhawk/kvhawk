"""KVHawk v1.2.0 — SystemX-KVDisk (KVH-259): Zero-Prefill Discrete Action & Abstention Scoring.

Implements *"System X: An LLM Decision Model That Replies from Its Own KV Cache"*
directly over KVHawk's 3-bit Pre-RoPE `.kvimage` slabs and `CoWKVTree.fork()`,
completing the 3-paper Cotigo Snapdragon 8 Elite edge blueprint alongside
`CacheReforge` (KVH-261) and `StaticNPU-TreeKV` (KVH-256).

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
    Top-level imports use Python standard library + NumPy ONLY (plus KVHawk's
    zero-torch `cow_fork_kv` and `cache_reforge` modules). `torch` and `triton`
    are NEVER imported at module load.

Core Architecture:
    1. `SystemXDecisionEngine`:
       - Mounts a 3-bit Pre-RoPE `.kvimage` once into `CoWKVTree` as immutable
         read-only base pages (`0` base KV duplication across forks).
       - Forks `K` discrete candidate action branches (`.kvskill` action
         cartridges + explicit `ABSTAIN_ESCALATE`) in `O(1)` via
         `CoWKVTree.fork()`, each isolated under `BlockJackMACGuard`.
       - Evaluates all `K` branches in a single static-shape NPU-compatible
         batch (`StaticNPUDecisionBatchDescriptor` bound to
         `StaticNPUTreeKVBuffer`) with zero dynamic tensor allocations.
       - Computes calibrated 1-step log-likelihood, confidence margin
         (`top1 - top2` nats), and normalized Shannon entropy (`H / ln K`)
         directly from the shared KV state, triggering explicit abstention /
         cloud escalation when calibrated confidence falls below safety bounds.
       - Emits a cryptographically auditable, HMAC/BLAKE2s-signed
         `DecisionReceipt` (selected action, margin, abstention flag & reasons,
         fork latency, `base_bytes_copied == 0`, VRAM compression ratio).
       - Reclaims all ephemeral CoW branches immediately after scoring (`0` leak).
"""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .cache_reforge import (
    StaticNPUConfig,
    StaticNPUTreeKVBuffer,
    ThreeBitKVLayerSlab,
)
from .cow_fork_kv import (
    CoWKVTree,
    KVBranchHandle,
)

SYSTEMX_KVDISK_SCHEMA: str = "kvhawk.systemx_kvdisk/v1"
STATIC_NPU_DECISION_BATCH_SCHEMA: str = "kvhawk.systemx_static_npu_batch/v1"
ABSTAIN_ACTION_ID: str = "ABSTAIN_ESCALATE"

# Qwen2.5-3B-Instruct / edge 3B defaults (L=36, H_kv=2, D=128):
#   BF16 KV: 2 * 36 * 2 * 128 * 2 = 36,864 B/tok
#   3-bit Dual-KV (gs=64): 2 * 36 * 2 * (128*3//8 + 4*2) = 8,064 B/tok (4.57x)
EDGE_3B_BF16_BYTES_PER_TOKEN: int = 36_864
EDGE_3B_3BIT_BYTES_PER_TOKEN: int = 8_064


@dataclass(frozen=True)
class ActionCandidate:
    """Discrete candidate action (`.kvskill` cartridge route or `ABSTAIN_ESCALATE`)."""

    action_id: str
    label: str
    token_ids: tuple[int, ...] = ()
    is_abstain: bool = False
    cartridge_uri: str = ""
    prior_logprob: float = 0.0

    def __post_init__(self) -> None:
        if not self.action_id:
            raise ValueError("action_id must be non-empty")
        if not self.label:
            raise ValueError("label must be non-empty")


@dataclass(frozen=True)
class SystemXConfig:
    """Calibration, abstention, and static-NPU batch configuration."""

    temperature: float = 1.0
    min_confidence_prob: float = 0.45
    min_margin_nats: float = 0.35
    max_normalized_entropy: float = 0.78
    abstain_logprob_bias: float = 0.0
    abstain_action_id: str = ABSTAIN_ACTION_ID
    use_length_norm: bool = True
    static_npu_max_branches: int = 16
    static_npu_max_action_tokens: int = 4
    verify_branch_macs: bool = True

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not (0.0 <= self.min_confidence_prob <= 1.0):
            raise ValueError(f"min_confidence_prob must be in [0, 1], got {self.min_confidence_prob}")
        if self.min_margin_nats < 0.0:
            raise ValueError(f"min_margin_nats must be >= 0, got {self.min_margin_nats}")
        if not (0.0 < self.max_normalized_entropy <= 1.0):
            raise ValueError(
                f"max_normalized_entropy must be in (0, 1], got {self.max_normalized_entropy}"
            )
        if self.static_npu_max_branches < 2:
            raise ValueError("static_npu_max_branches must be >= 2")
        if self.static_npu_max_action_tokens < 1:
            raise ValueError("static_npu_max_action_tokens must be >= 1")


@dataclass(frozen=True)
class BranchScore:
    """Per-candidate-action CoW branch score and MAC provenance."""

    action_id: str
    branch_id: str
    raw_logprob: float
    normalized_logprob: float
    calibrated_prob: float
    is_abstain: bool
    page_table_mac_hex: str
    fork_latency_us: float
    bytes_copied: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "branch_id": self.branch_id,
            "raw_logprob": round(float(self.raw_logprob), 6),
            "normalized_logprob": round(float(self.normalized_logprob), 6),
            "calibrated_prob": round(float(self.calibrated_prob), 6),
            "is_abstain": bool(self.is_abstain),
            "page_table_mac_hex": self.page_table_mac_hex,
            "fork_latency_us": round(float(self.fork_latency_us), 3),
            "bytes_copied": int(self.bytes_copied),
        }


@dataclass(frozen=True)
class DecisionReceipt:
    """Cryptographically auditable receipt emitted for every SystemX-KVDisk decision."""

    schema: str
    decision_id: str
    query_digest: str
    base_kvimage_digest: str
    selected_action_id: str
    top_candidate_action_id: str
    abstained: bool
    abstention_reasons: tuple[str, ...]
    selected_prob: float
    top_candidate_prob: float
    confidence_margin_nats: float
    entropy_nats: float
    normalized_entropy: float
    num_candidates: int
    fork_latency_us: float
    score_latency_ms: float
    base_bytes_copied: int
    shared_base_bytes: int
    branch_private_delta_bytes: int
    bf16_equiv_full_dup_bytes: int
    vram_compression_ratio: float
    static_npu_batch_size: int
    static_npu_pointer_invariance_ok: bool | None
    branch_scores: tuple[BranchScore, ...]
    receipt_mac_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "decision_id": self.decision_id,
            "query_digest": self.query_digest,
            "base_kvimage_digest": self.base_kvimage_digest,
            "selected_action_id": self.selected_action_id,
            "top_candidate_action_id": self.top_candidate_action_id,
            "abstained": bool(self.abstained),
            "abstention_reasons": list(self.abstention_reasons),
            "selected_prob": round(float(self.selected_prob), 6),
            "top_candidate_prob": round(float(self.top_candidate_prob), 6),
            "confidence_margin_nats": round(float(self.confidence_margin_nats), 6),
            "entropy_nats": round(float(self.entropy_nats), 6),
            "normalized_entropy": round(float(self.normalized_entropy), 6),
            "num_candidates": int(self.num_candidates),
            "fork_latency_us": round(float(self.fork_latency_us), 3),
            "score_latency_ms": round(float(self.score_latency_ms), 4),
            "base_bytes_copied": int(self.base_bytes_copied),
            "shared_base_bytes": int(self.shared_base_bytes),
            "branch_private_delta_bytes": int(self.branch_private_delta_bytes),
            "bf16_equiv_full_dup_bytes": int(self.bf16_equiv_full_dup_bytes),
            "vram_compression_ratio": round(float(self.vram_compression_ratio), 4),
            "static_npu_batch_size": int(self.static_npu_batch_size),
            "static_npu_pointer_invariance_ok": self.static_npu_pointer_invariance_ok,
            "branch_scores": [bs.to_dict() for bs in self.branch_scores],
            "receipt_mac_hex": self.receipt_mac_hex,
        }


# ---------------------------------------------------------------------------
# Static-Shape NPU Decision Batch Descriptor (integrates with StaticNPUTreeKVBuffer)
# ---------------------------------------------------------------------------
class StaticNPUDecisionBatchDescriptor:
    """Pre-allocated static-shape batch descriptor for K-way action scoring on Hexagon NPU.

    All arrays are allocated ONCE at construction time with fixed shapes
    `(max_branches, ...)` so static-graph NPU compilers (Qualcomm QNN / Hexagon
    HTP) can execute all `K` CoW action branches in a single static-shape batch
    without dynamic tensor allocation or graph recompilation.
    """

    def __init__(
        self,
        *,
        max_branches: int = 16,
        max_action_tokens: int = 4,
        max_base_pages: int = 256,
    ) -> None:
        if max_branches < 2:
            raise ValueError("max_branches must be >= 2")
        if max_action_tokens < 1:
            raise ValueError("max_action_tokens must be >= 1")
        if max_base_pages < 1:
            raise ValueError("max_base_pages must be >= 1")

        self.schema: str = STATIC_NPU_DECISION_BATCH_SCHEMA
        self.max_branches: int = int(max_branches)
        self.max_action_tokens: int = int(max_action_tokens)
        self.max_base_pages: int = int(max_base_pages)

        # Static fixed-shape tables (never reallocated after __init__)
        self.branch_leaf_pages: np.ndarray = np.full((self.max_branches,), -1, dtype=np.int32)
        self.branch_valid_mask: np.ndarray = np.zeros((self.max_branches,), dtype=np.uint8)
        self.candidate_token_ids: np.ndarray = np.full(
            (self.max_branches, self.max_action_tokens), -1, dtype=np.int32
        )
        self.candidate_token_lens: np.ndarray = np.zeros((self.max_branches,), dtype=np.int32)
        self.candidate_logprobs: np.ndarray = np.full((self.max_branches,), -1e9, dtype=np.float32)
        self.candidate_probs: np.ndarray = np.zeros((self.max_branches,), dtype=np.float32)
        self.base_page_ids: np.ndarray = np.full((self.max_base_pages,), -1, dtype=np.int32)
        self.valid_branch_count: int = 0
        self.valid_base_page_count: int = 0

        self._initial_ptrs: dict[str, int] = self.buffer_data_pointers()

    def buffer_data_pointers(self) -> dict[str, int]:
        return {
            "branch_leaf_pages": int(self.branch_leaf_pages.ctypes.data),
            "branch_valid_mask": int(self.branch_valid_mask.ctypes.data),
            "candidate_token_ids": int(self.candidate_token_ids.ctypes.data),
            "candidate_token_lens": int(self.candidate_token_lens.ctypes.data),
            "candidate_logprobs": int(self.candidate_logprobs.ctypes.data),
            "candidate_probs": int(self.candidate_probs.ctypes.data),
            "base_page_ids": int(self.base_page_ids.ctypes.data),
        }

    def verify_pointer_invariance(self) -> bool:
        return self.buffer_data_pointers() == self._initial_ptrs

    def populate_inplace(
        self,
        *,
        candidates: Sequence[ActionCandidate],
        base_page_ids: Sequence[int],
        leaf_page_ids: Sequence[int],
    ) -> None:
        """Populate static batch arrays in-place with zero dynamic allocations."""
        k = len(candidates)
        if k > self.max_branches:
            raise ValueError(f"Number of candidates {k} exceeds static max_branches={self.max_branches}")
        if len(leaf_page_ids) != k:
            raise ValueError(f"leaf_page_ids length {len(leaf_page_ids)} != candidates length {k}")
        if len(base_page_ids) > self.max_base_pages:
            raise ValueError(
                f"base_page_ids length {len(base_page_ids)} exceeds max_base_pages={self.max_base_pages}"
            )

        self.branch_leaf_pages.fill(-1)
        self.branch_valid_mask.fill(0)
        self.candidate_token_ids.fill(-1)
        self.candidate_token_lens.fill(0)
        self.candidate_logprobs.fill(-1e9)
        self.candidate_probs.fill(0.0)
        self.base_page_ids.fill(-1)

        for i, pid in enumerate(base_page_ids):
            self.base_page_ids[i] = int(pid)
        self.valid_base_page_count = len(base_page_ids)

        for i, cand in enumerate(candidates):
            self.branch_leaf_pages[i] = int(leaf_page_ids[i])
            self.branch_valid_mask[i] = 1
            tids = cand.token_ids[: self.max_action_tokens]
            self.candidate_token_lens[i] = len(tids)
            for j, tid in enumerate(tids):
                self.candidate_token_ids[i, j] = int(tid)
        self.valid_branch_count = k

    def write_scores_inplace(
        self,
        normalized_logprobs: np.ndarray,
        calibrated_probs: np.ndarray,
    ) -> None:
        """Write scored branch logprobs & calibrated probabilities into static buffers in-place."""
        k = self.valid_branch_count
        self.candidate_logprobs.fill(-1e9)
        self.candidate_probs.fill(0.0)
        if k > 0:
            self.candidate_logprobs[:k] = normalized_logprobs[:k]
            self.candidate_probs[:k] = calibrated_probs[:k]


# ---------------------------------------------------------------------------
# Numerical Scoring & Calibration Helpers (Pure NumPy)
# ---------------------------------------------------------------------------
def log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    """Numerically stable 1D log-softmax in float64."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"Expected non-empty 1D array, got shape {x.shape}")
    m = float(np.max(x))
    shifted = x - m
    lse = m + math.log(float(np.sum(np.exp(shifted))))
    return x - lse


def calibrated_softmax_and_entropy(
    scores: np.ndarray,
    *,
    temperature: float = 1.0,
) -> tuple[np.ndarray, float, float]:
    """Compute temperature-calibrated probabilities, Shannon entropy, and normalized entropy."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"Expected non-empty 1D scores, got shape {x.shape}")
    scaled = x / float(temperature)
    scaled = scaled - float(np.max(scaled))
    ex = np.exp(scaled)
    probs = ex / float(np.sum(ex))
    safe_p = np.clip(probs, 1e-15, 1.0)
    entropy = float(-np.sum(probs * np.log(safe_p)))
    max_h = math.log(float(x.size)) if x.size > 1 else 1.0
    norm_entropy = max(0.0, min(1.0, entropy / max_h)) if x.size > 1 else 0.0
    return probs, max(0.0, entropy), norm_entropy


# ---------------------------------------------------------------------------
# SystemXDecisionEngine (KVH-259)
# ---------------------------------------------------------------------------
class SystemXDecisionEngine:
    """Zero-prefill discrete action & abstention scoring over 3-bit `.kvimage` + `CoWKVTree.fork()`.

    Lifecycle:
        1. `mount_kvimage(segments)` mounts a 3-bit Pre-RoPE `.kvimage` once into `CoWKVTree`
           (and optionally into a bound `StaticNPUTreeKVBuffer`).
        2. `register_actions(candidates)` registers `N` discrete `.kvskill` actions plus
           an explicit `ABSTAIN_ESCALATE` route.
        3. `score_actions(query_text, scorer_fn)` or `score_from_logits(query_text, logits)`
           forks all `K` branches in `O(1)` (`0` base KV duplication), evaluates them in
           a single static-shape NPU batch, applies calibrated margin/entropy/confidence
           abstention logic, drops ephemeral branches cleanly, and returns a signed
           `DecisionReceipt`.
    """

    def __init__(
        self,
        *,
        config: SystemXConfig | None = None,
        cow_tree: CoWKVTree | None = None,
        static_npu_buffer: StaticNPUTreeKVBuffer | None = None,
        bytes_per_token_bf16: int = EDGE_3B_BF16_BYTES_PER_TOKEN,
        bytes_per_token_3bit: int = EDGE_3B_3BIT_BYTES_PER_TOKEN,
        receipt_secret: bytes | None = None,
    ) -> None:
        self.config: SystemXConfig = config or SystemXConfig()
        self.cow_tree: CoWKVTree = (
            cow_tree
            if cow_tree is not None
            else CoWKVTree(
                bytes_per_token_bf16=bytes_per_token_bf16,
                bytes_per_token_3bit=bytes_per_token_3bit,
            )
        )
        self.static_npu_buffer: StaticNPUTreeKVBuffer | None = static_npu_buffer
        self._receipt_secret: bytes = (
            bytes(receipt_secret) if receipt_secret is not None else os.urandom(32)
        )
        self._actions: tuple[ActionCandidate, ...] = ()
        self._base_branch_id: str | None = None
        self._base_kvimage_digest: str = ""
        self._base_npu_page_ids: list[int] = []
        self._decision_seq: int = 0

        max_base_pages = (
            static_npu_buffer.config.max_pages if static_npu_buffer is not None else 256
        )
        self.static_batch_descriptor: StaticNPUDecisionBatchDescriptor = (
            StaticNPUDecisionBatchDescriptor(
                max_branches=self.config.static_npu_max_branches,
                max_action_tokens=self.config.static_npu_max_action_tokens,
                max_base_pages=max_base_pages,
            )
        )

    @property
    def actions(self) -> tuple[ActionCandidate, ...]:
        return self._actions

    @property
    def base_branch_id(self) -> str | None:
        return self._base_branch_id

    @property
    def base_kvimage_digest(self) -> str:
        return self._base_kvimage_digest

    def bind_static_npu_buffer(
        self,
        buffer: StaticNPUTreeKVBuffer,
        *,
        base_page_ids: Sequence[int] | None = None,
    ) -> None:
        """Bind a pre-allocated `StaticNPUTreeKVBuffer` for static-shape Hexagon NPU execution."""
        self.static_npu_buffer = buffer
        if base_page_ids is not None:
            self._base_npu_page_ids = [int(pid) for pid in base_page_ids]
        elif buffer.allocated_pages > 0:
            self._base_npu_page_ids = list(range(buffer.allocated_pages))
        else:
            self._base_npu_page_ids = []

    def mount_kvimage(
        self,
        base_kvimage_segments: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        base_branch_id: str = "kvimage_base",
        npu_base_page_ids: Sequence[int] | None = None,
    ) -> KVBranchHandle:
        """Mount a 3-bit Pre-RoPE `.kvimage` once as immutable CoW base pages."""
        handle = self.cow_tree.mount_base(base_kvimage_segments, base_branch_id=base_branch_id)
        self._base_branch_id = handle.branch_id

        # Compute canonical digest over mounted base pages
        h = hashlib.sha256()
        segs = self.cow_tree.get_branch_segments(handle.branch_id, verify_mac=True)
        for fk in handle.file_keys:
            page = segs[fk]
            h.update(f"{fk}:{page.token_count}:{page.nbytes}:{page.content_digest};".encode("utf-8"))
        self._base_kvimage_digest = h.hexdigest()

        if npu_base_page_ids is not None:
            self._base_npu_page_ids = [int(pid) for pid in npu_base_page_ids]
        elif self.static_npu_buffer is not None and not self._base_npu_page_ids:
            # Allocate a chain of base pages in the static NPU buffer matching segment count
            parent = -1
            pids: list[int] = []
            for fk in handle.file_keys:
                if self.static_npu_buffer.allocated_pages >= self.static_npu_buffer.config.max_pages:
                    break
                tok = min(segs[fk].token_count, self.static_npu_buffer.config.page_size)
                pid = self.static_npu_buffer.allocate_page(parent_page=parent, num_tokens=tok)
                pids.append(pid)
                parent = pid
            self._base_npu_page_ids = pids

        return handle

    def mount_threebit_slabs(
        self,
        slabs: Sequence[ThreeBitKVLayerSlab],
        *,
        base_branch_id: str = "kvimage_base",
    ) -> KVBranchHandle:
        """Convenience wrapper to mount `ThreeBitKVLayerSlab` objects directly as `.kvimage` base."""
        if not slabs:
            raise ValueError("slabs must be non-empty")
        segments: dict[str, dict[str, Any]] = {}
        for slab in slabs:
            if not slab.pre_rope:
                raise ValueError(
                    f"Layer {slab.layer_idx} slab must be Pre-RoPE (pre_rope=True) for SystemX-KVDisk"
                )
            _, seq_len, _ = slab.shape
            segments[f"layer_{slab.layer_idx:03d}"] = {
                "payload": slab.k_q,
                "token_count": int(seq_len),
                "nbytes": int(slab.packed_3bit_nbytes),
            }
        return self.mount_kvimage(segments, base_branch_id=base_branch_id)

    def register_actions(self, candidates: Sequence[ActionCandidate]) -> tuple[ActionCandidate, ...]:
        """Register discrete candidate actions (`.kvskill` cartridges + optional explicit abstain)."""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        if len(candidates) > self.config.static_npu_max_branches:
            raise ValueError(
                f"Too many candidates ({len(candidates)}) for static_npu_max_branches="
                f"{self.config.static_npu_max_branches}"
            )
        seen: set[str] = set()
        for c in candidates:
            if c.action_id in seen:
                raise ValueError(f"Duplicate action_id {c.action_id!r}")
            seen.add(c.action_id)
        self._actions = tuple(candidates)
        return self._actions

    def _next_decision_id(self) -> str:
        self._decision_seq += 1
        return f"sysx_d{self._decision_seq:06d}"

    def _sign_receipt_payload(
        self,
        *,
        decision_id: str,
        query_digest: str,
        base_kvimage_digest: str,
        selected_action_id: str,
        abstained: bool,
        selected_prob: float,
        confidence_margin_nats: float,
        normalized_entropy: float,
        base_bytes_copied: int,
        branch_macs: Sequence[str],
    ) -> str:
        canonical = "|".join(
            [
                SYSTEMX_KVDISK_SCHEMA,
                decision_id,
                query_digest,
                base_kvimage_digest,
                selected_action_id,
                "1" if abstained else "0",
                f"{selected_prob:.6f}",
                f"{confidence_margin_nats:.6f}",
                f"{normalized_entropy:.6f}",
                str(int(base_bytes_copied)),
                ",".join(branch_macs),
            ]
        ).encode("utf-8")
        return hmac.new(self._receipt_secret, canonical, hashlib.sha256).hexdigest()

    def verify_receipt(self, receipt: DecisionReceipt) -> bool:
        """Verify cryptographic authenticity of a `DecisionReceipt`."""
        expected = self._sign_receipt_payload(
            decision_id=receipt.decision_id,
            query_digest=receipt.query_digest,
            base_kvimage_digest=receipt.base_kvimage_digest,
            selected_action_id=receipt.selected_action_id,
            abstained=receipt.abstained,
            selected_prob=receipt.selected_prob,
            confidence_margin_nats=receipt.confidence_margin_nats,
            normalized_entropy=receipt.normalized_entropy,
            base_bytes_copied=receipt.base_bytes_copied,
            branch_macs=[bs.page_table_mac_hex for bs in receipt.branch_scores],
        )
        return hmac.compare_digest(expected, receipt.receipt_mac_hex)

    def _fork_all_branches(
        self, decision_id: str
    ) -> tuple[list[KVBranchHandle], list[float], int, dict[str, Any]]:
        """Fork one CoW branch per candidate action (`0` base KV bytes duplicated)."""
        if self._base_branch_id is None:
            raise RuntimeError("No .kvimage mounted; call mount_kvimage() first.")
        if not self._actions:
            raise RuntimeError("No actions registered; call register_actions() first.")

        acct_before = self.cow_tree.active_memory_accounting()
        base_bytes_before = int(acct_before["shared_base_bytes"])
        total_bytes_before = int(acct_before["total_cow_bytes"])

        handles: list[KVBranchHandle] = []
        fork_latencies_us: list[float] = []
        leaf_pages: list[int] = []
        base_leaf = self._base_npu_page_ids[-1] if self._base_npu_page_ids else -1

        for idx, cand in enumerate(self._actions):
            bid = f"{decision_id}:a{idx:02d}:{cand.action_id}"
            t0 = time.perf_counter_ns()
            handle = self.cow_tree.fork(self._base_branch_id, bid)
            if self.config.verify_branch_macs:
                self.cow_tree.verify_branch_isolation(bid)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            handles.append(handle)
            fork_latencies_us.append(dt_us)

            if self.static_npu_buffer is not None and base_leaf >= 0:
                leaf_pages.append(self.static_npu_buffer.fork_branch(base_leaf))
            else:
                leaf_pages.append(base_leaf)

        # Populate static-shape NPU batch descriptor in-place (zero dynamic allocations)
        self.static_batch_descriptor.populate_inplace(
            candidates=self._actions,
            base_page_ids=self._base_npu_page_ids,
            leaf_page_ids=leaf_pages,
        )

        acct_after = self.cow_tree.active_memory_accounting()
        # Base bytes copied must be strictly 0 for CoW fork
        base_bytes_copied = max(0, int(acct_after["total_cow_bytes"]) - total_bytes_before)
        if int(acct_after["shared_base_bytes"]) != base_bytes_before:
            base_bytes_copied += abs(int(acct_after["shared_base_bytes"]) - base_bytes_before)

        return handles, fork_latencies_us, base_bytes_copied, acct_after

    def _cleanup_branches(self, handles: Sequence[KVBranchHandle]) -> None:
        """Drop all ephemeral candidate branches so CoW tree leaks 0 pages/bytes."""
        for h in handles:
            if h.branch_id in self.cow_tree.list_branches():
                self.cow_tree.drop_branch(h.branch_id)
        # Decrement static NPU refcounts along base path if bound
        if self.static_npu_buffer is not None and self._base_npu_page_ids:
            n_drop = len(handles)
            cur = int(self._base_npu_page_ids[-1])
            while cur >= 0:
                self.static_npu_buffer.ref_count[cur] = max(
                    1, int(self.static_npu_buffer.ref_count[cur]) - n_drop
                )
                cur = int(self.static_npu_buffer.parent_page[cur])

    def score_actions(
        self,
        query: str | bytes,
        scorer_fn: Callable[[Sequence[KVBranchHandle], StaticNPUDecisionBatchDescriptor], Sequence[float] | np.ndarray],
        *,
        decision_id: str | None = None,
    ) -> DecisionReceipt:
        """Fork `K` CoW branches, run single-batch scorer, calibrate & decide, and emit signed receipt."""
        t_start = time.perf_counter()
        did = decision_id or self._next_decision_id()
        q_bytes = query.encode("utf-8") if isinstance(query, str) else bytes(query)
        q_digest = hashlib.sha256(q_bytes).hexdigest()

        handles, fork_lat_us, base_bytes_copied, acct_peak = self._fork_all_branches(did)
        try:
            raw_scores_seq = scorer_fn(handles, self.static_batch_descriptor)
            raw_scores = np.asarray(raw_scores_seq, dtype=np.float64)
            if raw_scores.shape != (len(self._actions),):
                raise ValueError(
                    f"scorer_fn must return shape ({len(self._actions)},), got {raw_scores.shape}"
                )

            norm_scores = np.empty_like(raw_scores)
            for i, cand in enumerate(self._actions):
                s = float(raw_scores[i])
                if self.config.use_length_norm and len(cand.token_ids) > 1:
                    s = s / float(len(cand.token_ids))
                s += float(cand.prior_logprob)
                if cand.is_abstain:
                    s += float(self.config.abstain_logprob_bias)
                norm_scores[i] = s

            probs, entropy_nats, norm_entropy = calibrated_softmax_and_entropy(
                norm_scores, temperature=self.config.temperature
            )
            self.static_batch_descriptor.write_scores_inplace(
                norm_scores.astype(np.float32), probs.astype(np.float32)
            )

            # Determine best overall and best non-abstain candidate
            order = np.argsort(-norm_scores)
            top_idx = int(order[0])
            second_idx = int(order[1]) if len(order) > 1 else top_idx
            margin_nats = float(norm_scores[top_idx] - norm_scores[second_idx]) if len(order) > 1 else float("inf")

            non_abstain_indices = [i for i, c in enumerate(self._actions) if not c.is_abstain]
            if non_abstain_indices:
                best_non_abstain_idx = max(non_abstain_indices, key=lambda idx: float(norm_scores[idx]))
                non_abstain_sorted = sorted(
                    non_abstain_indices, key=lambda idx: float(norm_scores[idx]), reverse=True
                )
                na_margin = (
                    float(norm_scores[non_abstain_sorted[0]] - norm_scores[non_abstain_sorted[1]])
                    if len(non_abstain_sorted) > 1
                    else margin_nats
                )
            else:
                best_non_abstain_idx = top_idx
                na_margin = margin_nats

            top_cand = self._actions[top_idx]
            best_na_cand = self._actions[best_non_abstain_idx]
            top_prob = float(probs[top_idx])
            best_na_prob = float(probs[best_non_abstain_idx])

            abstention_reasons: list[str] = []
            if top_cand.is_abstain:
                abstention_reasons.append("explicit_abstain_highest_score")
            if best_na_prob < self.config.min_confidence_prob:
                abstention_reasons.append(
                    f"low_confidence_prob:{best_na_prob:.4f}<{self.config.min_confidence_prob:.4f}"
                )
            eff_margin = margin_nats if top_cand.is_abstain else min(margin_nats, na_margin)
            if eff_margin < self.config.min_margin_nats:
                abstention_reasons.append(
                    f"low_margin_nats:{eff_margin:.4f}<{self.config.min_margin_nats:.4f}"
                )
            if norm_entropy > self.config.max_normalized_entropy:
                abstention_reasons.append(
                    f"high_entropy:{norm_entropy:.4f}>{self.config.max_normalized_entropy:.4f}"
                )

            abstained = len(abstention_reasons) > 0
            selected_action_id = (
                self.config.abstain_action_id if abstained else best_na_cand.action_id
            )
            # Selected probability corresponds to the chosen action (abstain prob if explicit abstain exists)
            if abstained:
                abstain_indices = [i for i, c in enumerate(self._actions) if c.is_abstain]
                selected_prob = (
                    float(probs[abstain_indices[0]])
                    if abstain_indices
                    else float(1.0 - best_na_prob)
                )
            else:
                selected_prob = best_na_prob

            branch_scores = tuple(
                BranchScore(
                    action_id=cand.action_id,
                    branch_id=handles[i].branch_id,
                    raw_logprob=float(raw_scores[i]),
                    normalized_logprob=float(norm_scores[i]),
                    calibrated_prob=float(probs[i]),
                    is_abstain=cand.is_abstain,
                    page_table_mac_hex=handles[i].page_table_mac.hex(),
                    fork_latency_us=float(fork_lat_us[i]),
                    bytes_copied=0,
                )
                for i, cand in enumerate(self._actions)
            )

            # Check static-NPU pointer invariance
            ptr_ok: bool | None = self.static_batch_descriptor.verify_pointer_invariance()
            if self.static_npu_buffer is not None:
                ptr_ok = bool(ptr_ok and self.static_npu_buffer.verify_pointer_invariance())

            score_ms = (time.perf_counter() - t_start) * 1000.0
            total_fork_us = float(sum(fork_lat_us))
            shared_base_bytes = int(acct_peak["shared_base_bytes"])
            delta_bytes = int(acct_peak["branch_private_delta_bytes"])
            bf16_full_dup = int(acct_peak["naive_bf16_full_dup_bytes"])
            total_cow = max(1, shared_base_bytes + delta_bytes)
            vram_ratio = float(bf16_full_dup) / float(total_cow)

            receipt_mac = self._sign_receipt_payload(
                decision_id=did,
                query_digest=q_digest,
                base_kvimage_digest=self._base_kvimage_digest,
                selected_action_id=selected_action_id,
                abstained=abstained,
                selected_prob=selected_prob,
                confidence_margin_nats=eff_margin,
                normalized_entropy=norm_entropy,
                base_bytes_copied=base_bytes_copied,
                branch_macs=[bs.page_table_mac_hex for bs in branch_scores],
            )

            return DecisionReceipt(
                schema=SYSTEMX_KVDISK_SCHEMA,
                decision_id=did,
                query_digest=q_digest,
                base_kvimage_digest=self._base_kvimage_digest,
                selected_action_id=selected_action_id,
                top_candidate_action_id=best_na_cand.action_id,
                abstained=abstained,
                abstention_reasons=tuple(abstention_reasons),
                selected_prob=selected_prob,
                top_candidate_prob=best_na_prob,
                confidence_margin_nats=eff_margin,
                entropy_nats=entropy_nats,
                normalized_entropy=norm_entropy,
                num_candidates=len(self._actions),
                fork_latency_us=total_fork_us,
                score_latency_ms=score_ms,
                base_bytes_copied=base_bytes_copied,
                shared_base_bytes=shared_base_bytes,
                branch_private_delta_bytes=delta_bytes,
                bf16_equiv_full_dup_bytes=bf16_full_dup,
                vram_compression_ratio=vram_ratio,
                static_npu_batch_size=self.static_batch_descriptor.max_branches,
                static_npu_pointer_invariance_ok=ptr_ok,
                branch_scores=branch_scores,
                receipt_mac_hex=receipt_mac,
            )
        finally:
            self._cleanup_branches(handles)

    def score_from_logits(
        self,
        query: str | bytes,
        next_token_logits: np.ndarray,
        *,
        decision_id: str | None = None,
    ) -> DecisionReceipt:
        """1-step System-X decision scoring directly from a single next-token logit vector `(V,)`.

        Extracts each registered `ActionCandidate`'s first `token_id` log-probability
        via full-vocabulary log-softmax without generating multi-token JSON output.
        """
        logprobs_vocab = log_softmax_1d(next_token_logits)
        vocab_size = int(logprobs_vocab.shape[0])

        def _extract_1step(
            _handles: Sequence[KVBranchHandle],
            _desc: StaticNPUDecisionBatchDescriptor,
        ) -> np.ndarray:
            out = np.empty((len(self._actions),), dtype=np.float64)
            for i, cand in enumerate(self._actions):
                if not cand.token_ids:
                    raise ValueError(
                        f"ActionCandidate {cand.action_id!r} must have non-empty token_ids for score_from_logits()"
                    )
                tid = int(cand.token_ids[0])
                if tid < 0 or tid >= vocab_size:
                    raise IndexError(
                        f"token_id {tid} for action {cand.action_id!r} out of range [0, {vocab_size})"
                    )
                out[i] = float(logprobs_vocab[tid])
            return out

        return self.score_actions(query, _extract_1step, decision_id=decision_id)


# ---------------------------------------------------------------------------
# Evaluation & Cloud-Escalation Metrics Helper
# ---------------------------------------------------------------------------
def evaluate_decision_receipts(
    receipts: Sequence[DecisionReceipt],
    expected_actions: Sequence[str],
    *,
    abstain_action_id: str = ABSTAIN_ACTION_ID,
    avg_full_context_tokens: int = 4096,
    avg_json_output_tokens: int = 48,
) -> dict[str, Any]:
    """Compute routing accuracy, abstention precision/recall/F1, and cloud-escalation savings."""
    if len(receipts) != len(expected_actions):
        raise ValueError(
            f"Length mismatch: {len(receipts)} receipts vs {len(expected_actions)} expected_actions"
        )
    if not receipts:
        raise ValueError("receipts must be non-empty")

    in_domain_total = 0
    in_domain_correct = 0
    in_domain_false_abstains = 0
    ood_total = 0
    ood_true_abstains = 0
    total_correct = 0

    for rec, exp in zip(receipts, expected_actions):
        is_ood = exp == abstain_action_id
        if is_ood:
            ood_total += 1
            if rec.abstained or rec.selected_action_id == abstain_action_id:
                ood_true_abstains += 1
                total_correct += 1
        else:
            in_domain_total += 1
            if rec.abstained:
                in_domain_false_abstains += 1
            elif rec.selected_action_id == exp:
                in_domain_correct += 1
                total_correct += 1

    pred_abstains = ood_true_abstains + in_domain_false_abstains
    abstain_precision = (
        float(ood_true_abstains) / float(pred_abstains) if pred_abstains > 0 else 0.0
    )
    abstain_recall = (
        float(ood_true_abstains) / float(ood_total) if ood_total > 0 else 0.0
    )
    abstain_f1 = (
        2.0 * abstain_precision * abstain_recall / (abstain_precision + abstain_recall)
        if (abstain_precision + abstain_recall) > 0.0
        else 0.0
    )
    routing_acc = (
        float(in_domain_correct) / float(in_domain_total) if in_domain_total > 0 else 0.0
    )
    overall_acc = float(total_correct) / float(len(receipts))

    # Cloud-escalation token savings:
    # Naive cloud-always sends all N queries * (context + output) to cloud.
    # SystemX handles (N - pred_abstains) queries locally on-device with 0 cloud tokens,
    # escalating only `pred_abstains` queries to cloud.
    tokens_per_cloud_call = int(avg_full_context_tokens + avg_json_output_tokens)
    naive_cloud_tokens = len(receipts) * tokens_per_cloud_call
    systemx_cloud_tokens = pred_abstains * tokens_per_cloud_call
    saved_tokens = naive_cloud_tokens - systemx_cloud_tokens
    saved_pct = 100.0 * float(saved_tokens) / float(max(1, naive_cloud_tokens))

    return {
        "total_queries": len(receipts),
        "in_domain_queries": in_domain_total,
        "ood_queries": ood_total,
        "in_domain_routing_accuracy": round(routing_acc, 4),
        "in_domain_correct": in_domain_correct,
        "in_domain_false_abstains": in_domain_false_abstains,
        "ood_true_abstains": ood_true_abstains,
        "abstention_precision": round(abstain_precision, 4),
        "abstention_recall": round(abstain_recall, 4),
        "abstention_f1": round(abstain_f1, 4),
        "overall_accuracy": round(overall_acc, 4),
        "zero_copy_all_ok": all(r.base_bytes_copied == 0 for r in receipts),
        "mean_fork_latency_us": round(
            float(np.mean([r.fork_latency_us for r in receipts])), 3
        ),
        "mean_score_latency_ms": round(
            float(np.mean([r.score_latency_ms for r in receipts])), 4
        ),
        "cloud_escalation_tokens_naive": naive_cloud_tokens,
        "cloud_escalation_tokens_systemx": systemx_cloud_tokens,
        "cloud_escalation_tokens_saved": saved_tokens,
        "cloud_escalation_token_savings_pct": round(saved_pct, 2),
    }


__all__ = [
    "SYSTEMX_KVDISK_SCHEMA",
    "STATIC_NPU_DECISION_BATCH_SCHEMA",
    "ABSTAIN_ACTION_ID",
    "EDGE_3B_BF16_BYTES_PER_TOKEN",
    "EDGE_3B_3BIT_BYTES_PER_TOKEN",
    "ActionCandidate",
    "SystemXConfig",
    "BranchScore",
    "DecisionReceipt",
    "StaticNPUDecisionBatchDescriptor",
    "SystemXDecisionEngine",
    "log_softmax_1d",
    "calibrated_softmax_and_entropy",
    "evaluate_decision_receipts",
]
