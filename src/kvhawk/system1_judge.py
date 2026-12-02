"""Open System-1 `/v1/judge` Engine & Gear-1 Zero-Copy DMA Block Resolver (Zero-PyTorch CPU Default).

Hard invariant: ZERO `torch`, `triton`, or `transformers` imports at module load time.

Implements:
  - `System1JudgeEngine` (conforming to `JudgeEngineProtocol`):
      * Supports `Bool` (`yes`/`no`), `Choice` (arbitrary N choices), `Score` (`0..4` or custom
        `scale_min..scale_max`), and `Batch` (`N = 1..32` questions in ONE Pool 1 pass with
        `block_diag_lengths` -> `0.0` cross-question bleed).
      * Consumes an optional `System1ForwardBackend` (GPU `Gemma4System1Runner` on CUDA) via
        `EngineForwardSpec(answer_token_ids=..., block_diag_lengths=..., extract_layer_offset=-8,
        use_cuda_graph=...)` for `lm_head.weight[answer_ids]` slicing (`~56 KB` vs `1.48 GB`),
        or falls back deterministically to a Zero-PyTorch lexical/BM25/symbol-graph CPU scorer.
      * Post-hoc temperature calibration (`fit_temperature_calibration` + `apply_temperature_softmax`)
        via deterministic 1D log-space grid + golden-section NLL minimization in pure NumPy.
      * Read-only `L-8` WSM 3-head hop probe fusion (`kvhawk.hop_probe.ReadOnlyHopProbe`) emitting
        calibrated `(p_sufficient, p_hop_flips, p_escalate)` with `0.0` hidden/logit drift.
      * Tenant/RBAC isolation (`tenant_id` / `tenant_salt`) & bounded `<= 32`-token `.kvlayer`
        erratum prefix forwarding (`none` / `dry` / `salient`).
  - `ZeroCopyDMABlockResolver`:
      * Gear-1 pass-by-reference block handle resolution via zero-copy `mmap` / `memoryview` /
        `KVHawkWorkspace` block offset lookup in `< 0.1 ms`.
      * Strict `.kvlayer` tombstone exclusion (unless `allow_tombstoned=True`) and tenant isolation.
"""
from __future__ import annotations

import hashlib
import math
import mmap
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .hop_probe import ReadOnlyHopProbe, WSMHopProbe, route_decision
from .mmap_store import sha256_bytes
from .system1_contracts import (
    DEFAULT_MAX_ERRATUM_TOKENS,
    DEFAULT_MAX_JUDGE_BATCH,
    DMABlockRef,
    DMABlockRequest,
    DMABlockResponse,
    EngineForwardSpec,
    ErratumMode,
    ErratumPayload,
    JudgeBatchResponse,
    JudgeEngineProtocol,
    JudgeQuestion,
    JudgeRequest,
    JudgeResult,
    KCodecMode,
    LmHeadMode,
    QuantMode,
    System1ForwardBackend,
    VALID_ERRATUM_MODES,
)

_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")
_NEGATION_CUES: frozenset[str] = frozenset({
    "no",
    "not",
    "never",
    "none",
    "false",
    "fail",
    "failed",
    "failing",
    "fails",
    "failure",
    "violation",
    "violated",
    "unsafe",
    "vulnerable",
    "vulnerability",
    "injection",
    "leak",
    "leaked",
    "missing",
    "broken",
    "invalid",
    "denied",
    "reject",
    "rejected",
    "forbidden",
    "insecure",
    "crash",
    "panic",
    "deadlock",
    "race",
    "corrupt",
    "error",
    "errors",
    "unauthenticated",
    "unauthorized",
    "unverified",
    "bypass",
    "bypassed",
    "disabled",
    "deprecated",
    "removed",
    "prohibited",
})
_AFFIRMATIVE_CUES: frozenset[str] = frozenset({
    "yes",
    "true",
    "pass",
    "passed",
    "passing",
    "safe",
    "valid",
    "verified",
    "enforced",
    "authenticated",
    "authorized",
    "sanitized",
    "parameterized",
    "protected",
    "encrypted",
    "enabled",
    "clean",
    "compiles",
    "compiled",
    "ok",
    "approved",
    "compliant",
    "guarded",
    "bounded",
    "isolated",
    "deterministic",
    "atomic",
})
_DEFAULT_VOCAB_SIZE = 262144


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Temperature Calibration, Softmax & ECE
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TemperatureCalibration:
    """Result of deterministic 1D post-hoc temperature scaling calibration."""

    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    n_samples: int
    converged: bool = True

    def __float__(self) -> float:
        return float(self.temperature)

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(float(self.temperature), 6),
            "nll_before": round(float(self.nll_before), 6),
            "nll_after": round(float(self.nll_after), 6),
            "ece_before": round(float(self.ece_before), 6),
            "ece_after": round(float(self.ece_after), 6),
            "n_samples": int(self.n_samples),
            "converged": bool(self.converged),
        }


def apply_temperature_softmax(
    logits: np.ndarray | Sequence[Any],
    temperature: float | TemperatureCalibration = 1.0,
) -> np.ndarray:
    """Numerically stable temperature-scaled softmax in float64 (supports 1D or 2D logits)."""
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {t}")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"logits must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[-1] == 0:
        raise ValueError("logits last dimension must be >= 1")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contain non-finite values (NaN or Inf)")

    scaled = arr / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return probs


def compute_multiclass_ece(
    probs: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Top-label Expected Calibration Error (ECE) over `n_bins` uniform-width bins in `[0, 1]`."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2D (N, K), got shape {p.shape}")
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"Length mismatch: probs={p.shape[0]} vs labels={y.shape[0]}")
    n = int(p.shape[0])
    if n == 0:
        return float("nan")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")

    preds = np.argmax(p, axis=1)
    confs = np.clip(np.max(p, axis=1), 0.0, 1.0)
    correct = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(correct[mask]))
            conf = float(np.mean(confs[mask]))
            ece += (cnt / float(n)) * abs(acc - conf)
    return float(ece)


def _mean_nll(logits64: np.ndarray, labels64: np.ndarray, temperature: float) -> float:
    scaled = logits64 / float(temperature)
    m = np.max(scaled, axis=1, keepdims=True)
    shifted = scaled - m
    log_denom = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    gold_logits = scaled[np.arange(labels64.shape[0]), labels64]
    return float(np.mean(log_denom - gold_logits))


def fit_temperature_calibration(
    logits: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int] | np.ndarray,
    *,
    t_min: float = 0.05,
    t_max: float = 10.0,
    n_grid: int = 200,
    n_bins: int = 10,
    tol: float = 1e-7,
) -> TemperatureCalibration:
    """Fit post-hoc scalar temperature `T` minimizing NLL via deterministic 1D grid + golden-section search.

    Pure NumPy/stdlib (zero PyTorch/SciPy dependency). Because cross-entropy NLL is convex
    in `1 / T`, log-space bracketing + golden-section search deterministically finds the global minimum.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if z.ndim != 2:
        raise ValueError(f"logits must be 2D (N, K), got shape {z.shape}")
    n, k = int(z.shape[0]), int(z.shape[1])
    if n == 0 or k < 2:
        raise ValueError(f"fit_temperature_calibration requires N >= 1 and K >= 2, got {(n, k)}")
    if y.shape[0] != n:
        raise ValueError(f"Length mismatch: logits={n} vs labels={y.shape[0]}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits contain non-finite values")
    if np.any((y < 0) | (y >= k)):
        raise ValueError(f"labels must be in [0, {k - 1}]")
    if t_min <= 0.0 or t_max <= t_min:
        raise ValueError(f"Invalid temperature search bounds [{t_min}, {t_max}]")

    nll_before = _mean_nll(z, y, 1.0)
    probs_before = apply_temperature_softmax(z, 1.0)
    ece_before = compute_multiclass_ece(probs_before, y, n_bins=n_bins)

    # 1. Coarse deterministic log-space grid search
    grid_n = max(16, int(n_grid))
    log_grid = np.linspace(math.log(float(t_min)), math.log(float(t_max)), grid_n)
    grid_vals = np.array([_mean_nll(z, y, math.exp(float(lt))) for lt in log_grid], dtype=np.float64)
    best_idx = int(np.argmin(grid_vals))

    # 2. Golden-section refinement around the best bracket in log(T)
    lo_idx = max(0, best_idx - 1)
    hi_idx = min(grid_n - 1, best_idx + 1)
    a = float(log_grid[lo_idx])
    b = float(log_grid[hi_idx])

    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    inv_phi2 = (3.0 - math.sqrt(5.0)) * 0.5
    c = a + inv_phi2 * (b - a)
    d = a + inv_phi * (b - a)
    fc = _mean_nll(z, y, math.exp(c))
    fd = _mean_nll(z, y, math.exp(d))

    for _ in range(96):
        if abs(b - a) <= float(tol):
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = a + inv_phi2 * (b - a)
            fc = _mean_nll(z, y, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _mean_nll(z, y, math.exp(d))

    best_log_t = 0.5 * (a + b)
    best_t = math.exp(best_log_t)
    nll_after = _mean_nll(z, y, best_t)
    # Guard against numerical edge where T=1.0 is strictly better
    if nll_before < nll_after:
        best_t = 1.0
        nll_after = nll_before

    probs_after = apply_temperature_softmax(z, best_t)
    ece_after = compute_multiclass_ece(probs_after, y, n_bins=n_bins)

    return TemperatureCalibration(
        temperature=float(best_t),
        nll_before=float(nll_before),
        nll_after=float(nll_after),
        ece_before=float(ece_before),
        ece_after=float(ece_after),
        n_samples=n,
        converged=abs(b - a) <= max(float(tol) * 10.0, 1e-5),
    )


# ---------------------------------------------------------------------------
# 2. Exact Sliced `lm_head[answer_ids]` & Block-Diagonal Causal Mask Helpers
# ---------------------------------------------------------------------------
def slice_lm_head_logits(
    hidden_states: np.ndarray,
    lm_head_weight: np.ndarray,
    answer_token_ids: Sequence[int],
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact `hidden_states @ lm_head_weight[answer_token_ids].T` (`0.0` diff vs full vocab).

    On Gemma-4 26B-A4B (`V = 262,144`, `H = 2,816`, BF16), slicing `K = 10` answer tokens reads
    `~56 KB` of weight memory instead of `1.48 GB` (`26,214x` bandwidth reduction) with exact
    bit-identical inner products for each selected vocabulary row.
    """
    h = np.asarray(hidden_states)
    w = np.asarray(lm_head_weight)
    tids = np.asarray(tuple(int(i) for i in answer_token_ids), dtype=np.int64)
    if tids.ndim != 1 or tids.size == 0:
        raise ValueError("answer_token_ids must be a non-empty 1D sequence of token IDs")
    if w.ndim != 2:
        raise ValueError(f"lm_head_weight must be 2D (V, H), got shape {w.shape}")
    if h.shape[-1] != w.shape[1]:
        raise ValueError(f"hidden_states dim {h.shape[-1]} != lm_head_weight hidden dim {w.shape[1]}")
    if np.any((tids < 0) | (tids >= w.shape[0])):
        raise ValueError(f"answer_token_ids out of range [0, {w.shape[0] - 1}]")

    w_sub = w[tids]  # (K, H)
    out = np.matmul(h, w_sub.T)
    if bias is not None:
        b = np.asarray(bias)
        out = out + b[tids]
    return out


def estimate_lm_head_slice_bytes(
    hidden_size: int,
    n_answer_ids: int,
    vocab_size: int = _DEFAULT_VOCAB_SIZE,
    dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Compute exact weight-read footprint for sliced vs full-vocab `lm_head` projection."""
    full_bytes = int(vocab_size) * int(hidden_size) * int(dtype_bytes)
    sliced_bytes = int(n_answer_ids) * int(hidden_size) * int(dtype_bytes)
    return {
        "full_bytes": full_bytes,
        "sliced_bytes": sliced_bytes,
        "reduction_factor": round(full_bytes / max(1, sliced_bytes), 2),
    }


def build_block_diag_causal_mask(block_diag_lengths: Sequence[int]) -> np.ndarray:
    """Build boolean `(T, T)` block-diagonal causal attention mask for Pool 1 multi-question batching.

    Entry `(i, j)` is `True` iff tokens `i` and `j` belong to the same question block AND `j <= i`,
    enforcing strict `0.0` cross-question attention bleed across `N = 1..32` batched questions.
    """
    lens = tuple(int(x) for x in block_diag_lengths)
    if not lens or any(x <= 0 for x in lens):
        raise ValueError(f"block_diag_lengths must contain positive ints, got {lens}")
    total = sum(lens)
    mask = np.zeros((total, total), dtype=bool)
    offset = 0
    for length in lens:
        end = offset + length
        mask[offset:end, offset:end] = np.tril(np.ones((length, length), dtype=bool))
        offset = end
    return mask


# ---------------------------------------------------------------------------
# 3. Bounded `<= 32`-Token `.kvlayer` Erratum Builder (`arXiv:2606.17107`)
# ---------------------------------------------------------------------------
def _default_count_tokens(text: str) -> list[str]:
    if not text:
        return []
    return _WORD_RE.findall(text)


def build_erratum_payload(
    erratum_mode: ErratumMode,
    tombstoned_block_ids: Sequence[int],
    overrides: Sequence[tuple[str, str]] | None = None,
    *,
    max_erratum_tokens: int = DEFAULT_MAX_ERRATUM_TOKENS,
    tokenize_fn: Callable[[str], Sequence[int]] | None = None,
) -> ErratumPayload:
    """Construct a bounded `<= max_erratum_tokens` (default `<= 32`) `.kvlayer` override erratum."""
    if erratum_mode not in VALID_ERRATUM_MODES:
        raise ValueError(f"Invalid erratum_mode={erratum_mode!r}")
    bids = tuple(sorted({int(b) for b in tombstoned_block_ids}))
    budget = max(0, int(max_erratum_tokens))
    if erratum_mode == "none" or budget == 0 or (not bids and not overrides):
        return ErratumPayload(
            mode="none" if erratum_mode == "none" else erratum_mode,
            tombstoned_block_ids=bids,
            text="",
            token_count=0,
            truncated=False,
        )

    bid_str = ",".join(str(b) for b in bids[:6]) if bids else "active"
    pairs = list(overrides or ())
    fact_parts = [f"{k}={v}" for k, v in pairs if str(k).strip() or str(v).strip()]
    fact_summary = "; ".join(fact_parts) if fact_parts else "updated state"

    if erratum_mode == "dry":
        raw_text = f"Update blocks {bid_str}: {fact_summary}."
    else:
        # Salient zero-CoT override banner (`arXiv:2606.17107`)
        raw_text = f"[OVERRIDE ERRATUM SUPERSEDES BLOCKS {bid_str}: ACTIVE {fact_summary}]"

    words = raw_text.split()
    truncated = False
    if tokenize_fn is not None:
        toks = list(tokenize_fn(raw_text))
        if len(toks) > budget:
            truncated = True
            # Shrink word-by-word until encoded length fits strictly within budget
            lo, hi = 0, len(words)
            best_text = ""
            best_cnt = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = " ".join(words[:mid])
                if erratum_mode == "salient" and cand and not cand.endswith("]"):
                    cand = cand + "]"
                c_len = len(list(tokenize_fn(cand))) if cand else 0
                if c_len <= budget:
                    best_text = cand
                    best_cnt = c_len
                    lo = mid + 1
                else:
                    hi = mid - 1
            raw_text = best_text
            tok_count = best_cnt
        else:
            tok_count = len(toks)
    else:
        w_tokens = _default_count_tokens(raw_text)
        if len(w_tokens) > budget:
            truncated = True
            kept: list[str] = []
            running = 0
            for w in words:
                wt = max(1, len(_default_count_tokens(w)))
                if running + wt > budget:
                    break
                kept.append(w)
                running += wt
            raw_text = " ".join(kept)
            if erratum_mode == "salient" and raw_text and not raw_text.endswith("]"):
                raw_text = raw_text + "]"
            tok_count = len(_default_count_tokens(raw_text))
            while tok_count > budget and kept:
                kept.pop()
                raw_text = " ".join(kept)
                if erratum_mode == "salient" and raw_text and not raw_text.endswith("]"):
                    raw_text = raw_text + "]"
                tok_count = len(_default_count_tokens(raw_text))
        else:
            tok_count = len(w_tokens)

    return ErratumPayload(
        mode=erratum_mode,
        tombstoned_block_ids=bids,
        text=raw_text,
        token_count=int(tok_count),
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# 4. Gear-1 Zero-Copy DMA Block Resolver (`POST /v1/dma/blocks`)
# ---------------------------------------------------------------------------
def _sha256_mv_prefix(mv: memoryview, tenant_salt: str | None = None, prefix_len: int = 16) -> str:
    h = hashlib.sha256()
    if tenant_salt is not None:
        h.update(tenant_salt.encode("utf-8"))
    h.update(mv)
    return h.hexdigest()[:prefix_len]


@dataclass(frozen=True)
class _ArenaSlot:
    block_id: int
    source: str
    byte_offset: int
    byte_length: int
    token_count: int
    sha256_unsalted: str
    layer_id: str
    namespace: str
    explicit_tenant: str | None
    bm_id: int
    text_str: str


class ZeroCopyDMABlockResolver:
    """Resolve `DMABlockRequest` block IDs via zero-copy `mmap`/`memoryview` lookup in `< 0.1 ms`.

    Guarantees:
      - Direct O(1) offset/length resolution over `MmapSnapshot` (`chunk_records.bin` +
        `string_pool.bin`) without hydrating `BlockMeta` or copying UTF-8 text when
        `include_text=False`.
      - Contiguous `bytearray` + `memoryview` arena fast-path for in-memory / overlay blocks
        so non-persisted workspaces also resolve in `< 0.05 ms` with genuine byte offsets.
      - Strict `.kvlayer` tombstone exclusion unless `allow_tombstoned=True`.
      - Strict tenant isolation: cross-tenant blocks are NEVER exposed (treated as missing
        with zero metadata/text/tombstone/hash leakage) and `sha256_prefix` is tenant-salted.
    """

    def __init__(
        self,
        workspace: Any | None = None,
        *,
        tenant_salt: str | None = None,
        block_tenant_map: dict[int, str] | None = None,
        namespace_tenant_map: dict[str, str] | None = None,
        tenant_workspaces: dict[str, Any] | None = None,
        extra_tombstones: set[int] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.workspace = workspace
        self.tenant_salt = tenant_salt
        self._block_tenant_map: dict[int, str] = {int(k): str(v) for k, v in (block_tenant_map or {}).items()}
        self._namespace_tenant_map: dict[str, str] = {str(k): str(v) for k, v in (namespace_tenant_map or {}).items()}
        self._tenant_workspaces: dict[str, Any] = dict(tenant_workspaces or {})
        self._extra_tombstones: set[int] = {int(b) for b in (extra_tombstones or ())}

        # Contiguous zero-copy memoryview arena for overlay/in-memory blocks (per workspace id)
        self._arena_buf = bytearray()
        self._arena_slots: dict[tuple[int, int], _ArenaSlot] = {}

    def register_block_tenant(self, block_id: int, tenant_id: str) -> None:
        with self._lock:
            self._block_tenant_map[int(block_id)] = str(tenant_id)

    def register_namespace_tenant(self, namespace: str, tenant_id: str) -> None:
        with self._lock:
            self._namespace_tenant_map[str(namespace)] = str(tenant_id)

    def register_tenant_workspace(self, tenant_id: str, workspace: Any) -> None:
        with self._lock:
            self._tenant_workspaces[str(tenant_id)] = workspace

    def mark_tombstoned(self, block_ids: Sequence[int]) -> None:
        with self._lock:
            self._extra_tombstones.update(int(b) for b in block_ids)

    def _effective_salt(self, tenant_id: str | None) -> str | None:
        if self.tenant_salt and tenant_id:
            return f"{self.tenant_salt}::{tenant_id}"
        if tenant_id:
            return f"tenant::{tenant_id}"
        return self.tenant_salt

    def _resolve_owner_tenant(self, bid: int, namespace: str, explicit_tenant: str | None = None) -> str | None:
        if explicit_tenant is not None:
            return str(explicit_tenant)
        if bid in self._block_tenant_map:
            return self._block_tenant_map[bid]
        if namespace in self._namespace_tenant_map:
            return self._namespace_tenant_map[namespace]
        if namespace.startswith("tenant:"):
            return namespace.split(":", 1)[1]
        return None

    def owner_tenant_for_block(self, ws: Any | None, bid: int) -> str | None:
        """Resolve owning tenant_id for `bid` across explicit maps, overlay, mmap, and mounts."""
        ib = int(bid)
        if ib in self._block_tenant_map:
            return self._block_tenant_map[ib]
        if ws is None:
            return None
        blocks = getattr(ws, "blocks", None)
        if blocks is None:
            return None
        overlay = getattr(blocks, "_overlay", None)
        if isinstance(overlay, dict) and ib in overlay:
            bm = overlay[ib]
            ns = str(getattr(bm, "namespace", "default") or "default")
            exp = getattr(bm, "tenant_id", None)
            return self._resolve_owner_tenant(ib, ns, str(exp) if exp is not None else None)
        base_mm = getattr(blocks, "_mmap", None)
        base_del = getattr(blocks, "_base_deleted", set())
        if base_mm is not None and 0 <= ib < int(base_mm.n_records) and ib not in base_del:
            r = base_mm.records[ib]
            ns = base_mm._str_slice(int(r["namespace_off"]), int(r["namespace_len"])) or "default"
            return self._resolve_owner_tenant(ib, ns, None)
        mounts = getattr(blocks, "_mounts", None)
        if isinstance(mounts, dict):
            for entry in mounts.values():
                if entry.start_bid <= ib < entry.end_bid and ib not in entry.deleted:
                    ns = entry.namespace or ""
                    if not ns:
                        snap = entry.ensure_open()
                        r = snap.records[ib - entry.start_bid]
                        ns = snap._str_slice(int(r["namespace_off"]), int(r["namespace_len"])) or "default"
                    return self._resolve_owner_tenant(ib, ns, None)
        if isinstance(blocks, dict) and ib in blocks:
            bm = blocks[ib]
            ns = str(getattr(bm, "namespace", "default") or "default")
            exp = getattr(bm, "tenant_id", None)
            return self._resolve_owner_tenant(ib, ns, str(exp) if exp is not None else None)
        return None

    def _is_tombstoned(self, ws: Any, bid: int) -> bool:
        if bid in self._extra_tombstones:
            return True
        ts = getattr(ws, "tombstones", None)
        return bool(ts is not None and bid in ts)

    def _resolve_layer_id(self, ws: Any, bid: int, default_source: str = "base") -> str:
        layers = getattr(ws, "_layer_stack", None)
        if layers:
            for lyr in reversed(layers):
                added = getattr(lyr, "added_bids", None)
                if added and bid in added:
                    return str(getattr(lyr, "name", "layer"))
        if default_source and default_source.startswith("layer:"):
            return default_source.split(":", 1)[1]
        return "base"

    def _select_workspace_for_tenant(self, tenant_id: str | None, override_ws: Any | None) -> tuple[Any | None, bool]:
        """Return `(workspace, tenant_denied)`."""
        if self._tenant_workspaces:
            if tenant_id is None:
                return (override_ws if override_ws is not None else self.workspace), False
            ws_t = self._tenant_workspaces.get(tenant_id)
            if ws_t is None:
                return None, True
            return ws_t, False
        return (override_ws if override_ws is not None else self.workspace), False

    def _select_workspace(self, request: DMABlockRequest, override_ws: Any | None) -> tuple[Any | None, bool]:
        """Return `(workspace, tenant_denied)`."""
        return self._select_workspace_for_tenant(request.tenant_id, override_ws)

    def _ensure_arena_slot(self, ws_id: int, bid: int, bm: Any, ws: Any) -> _ArenaSlot:
        key = (ws_id, bid)
        slot = self._arena_slots.get(key)
        text = str(getattr(bm, "text", ""))
        bm_id = id(bm)
        if slot is not None and slot.bm_id == bm_id and (slot.text_str is text or slot.text_str == text):
            return slot
        raw = text.encode("utf-8")
        if slot is not None and slot.byte_length == len(raw):
            if self._arena_buf[slot.byte_offset : slot.byte_offset + slot.byte_length] == raw:
                return slot
        off = len(self._arena_buf)
        self._arena_buf.extend(raw)
        toks = getattr(bm, "token_ids", None)
        tok_cnt = len(toks) if toks is not None and len(toks) > 0 else len(_default_count_tokens(text))
        source = str(getattr(bm, "rel_path", "") or getattr(bm, "source", "memory"))
        ns = str(getattr(bm, "namespace", "default") or "default")
        explicit_t = getattr(bm, "tenant_id", None)
        fsha = str(getattr(bm, "file_sha256", "") or "")
        if not fsha:
            fsha = hashlib.sha256(raw).hexdigest()
        layer_id = self._resolve_layer_id(ws, bid, str(getattr(bm, "source", "base")))
        slot = _ArenaSlot(
            block_id=bid,
            source=source,
            byte_offset=off,
            byte_length=len(raw),
            token_count=int(tok_cnt),
            sha256_unsalted=fsha,
            layer_id=layer_id,
            namespace=ns,
            explicit_tenant=str(explicit_t) if explicit_t is not None else None,
            bm_id=bm_id,
            text_str=text,
        )
        self._arena_slots[key] = slot
        return slot

    def _resolve_from_mmap_snapshot(
        self,
        snap: Any,
        local_bid: int,
        global_bid: int,
        *,
        ws: Any,
        tenant_id: str | None,
        include_text: bool,
        tombstoned: bool,
        allow_tombstoned: bool = False,
        ns_override: str | None = None,
    ) -> tuple[DMABlockRef | None, bool, bool]:
        """O(1) zero-copy mmap record resolution. Returns `(ref_or_None, tenant_isolated, tombstoned_skipped)`."""
        if local_bid < 0 or local_bid >= int(snap.n_records):
            return None, False, False
        r = snap.records[local_bid]
        ns = ns_override or (snap._str_slice(int(r["namespace_off"]), int(r["namespace_len"])) or "default")

        # Enforce tenant isolation BEFORE revealing tombstone state or reading block bytes
        owner_tenant = self._resolve_owner_tenant(global_bid, ns, None)
        if owner_tenant is not None and tenant_id != owner_tenant:
            return None, True, False
        if tombstoned and not allow_tombstoned:
            return None, False, True

        text_off = int(r["text_off"])
        text_len = int(r["text_len"])
        tok_len = int(r["tok_len"])
        rel_path = snap._str_slice(int(r["rel_path_off"]), int(r["rel_path_len"]))
        src_str = snap._str_slice(int(r["source_off"]), int(r["source_len"]))

        pool = snap._str_pool
        eff_salt = self._effective_salt(tenant_id)
        txt: str | None = None
        if text_len > 0:
            with memoryview(pool) as pool_mv:
                with pool_mv[text_off : text_off + text_len] as mv:
                    if eff_salt is not None:
                        sha_pref = _sha256_mv_prefix(mv, tenant_salt=eff_salt)
                    else:
                        fsha = snap._str_slice(int(r["file_sha_off"]), int(r["file_sha_len"]), ascii_only=True)
                        sha_pref = fsha[:16] if fsha else _sha256_mv_prefix(mv)
                    if include_text:
                        txt = bytes(mv).decode("utf-8", errors="replace")
        else:
            sha_pref = _sha256_mv_prefix(memoryview(b""), tenant_salt=eff_salt)
            if include_text:
                txt = ""

        layer_id = self._resolve_layer_id(ws, global_bid, src_str)
        ref = DMABlockRef(
            block_id=global_bid,
            source=rel_path or src_str or "mmap",
            byte_offset=text_off,
            byte_length=text_len,
            token_count=tok_len,
            sha256_prefix=sha_pref,
            layer_id=layer_id,
            tenant_id=owner_tenant if owner_tenant is not None else tenant_id,
            tombstoned=tombstoned,
            text=txt,
        )
        return ref, False, False

    def get_memoryview(
        self,
        block_id: int,
        *,
        workspace: Any | None = None,
        tenant_id: str | None = None,
        allow_tombstoned: bool = False,
    ) -> memoryview | None:
        """Return a zero-copy `memoryview` directly over the block's UTF-8 bytes (`None` if missing/isolated)."""
        with self._lock:
            ws, tenant_denied = self._select_workspace_for_tenant(tenant_id, workspace)
            if tenant_denied or ws is None:
                return None
            bid = int(block_id)
            is_tomb = self._is_tombstoned(ws, bid)
            blocks = getattr(ws, "blocks", None)
            if blocks is None:
                return None
            # 1. Overlay / in-memory
            ov = getattr(blocks, "_overlay", None)
            if isinstance(ov, dict) and bid in ov:
                bm = ov[bid]
                ns = str(getattr(bm, "namespace", "default") or "default")
                exp_t = getattr(bm, "tenant_id", None)
                owner_t = self._resolve_owner_tenant(bid, ns, str(exp_t) if exp_t is not None else None)
                if owner_t is not None and tenant_id != owner_t:
                    return None
                if is_tomb and not allow_tombstoned:
                    return None
                slot = self._ensure_arena_slot(id(ws), bid, bm, ws)
                return memoryview(self._arena_buf)[slot.byte_offset : slot.byte_offset + slot.byte_length]
            # 2. Base mmap
            base_mm = getattr(blocks, "_mmap", None)
            base_del = getattr(blocks, "_base_deleted", set())
            if base_mm is not None and 0 <= bid < int(base_mm.n_records) and bid not in base_del:
                r = base_mm.records[bid]
                ns = base_mm._str_slice(int(r["namespace_off"]), int(r["namespace_len"])) or "default"
                owner_t = self._resolve_owner_tenant(bid, ns, None)
                if owner_t is not None and tenant_id != owner_t:
                    return None
                if is_tomb and not allow_tombstoned:
                    return None
                off, ln = int(r["text_off"]), int(r["text_len"])
                return memoryview(base_mm._str_pool)[off : off + ln] if ln > 0 else memoryview(b"")
            # 3. Mounted MmapSnapshots
            mounts = getattr(blocks, "_mounts", None)
            if isinstance(mounts, dict):
                for entry in mounts.values():
                    if entry.start_bid <= bid < entry.end_bid and bid not in entry.deleted:
                        snap = entry.ensure_open()
                        local_bid = bid - entry.start_bid
                        if not (0 <= local_bid < int(snap.n_records)):
                            return None
                        r = snap.records[local_bid]
                        ns = entry.namespace or (
                            snap._str_slice(int(r["namespace_off"]), int(r["namespace_len"])) or "default"
                        )
                        owner_t = self._resolve_owner_tenant(bid, ns, None)
                        if owner_t is not None and tenant_id != owner_t:
                            return None
                        if is_tomb and not allow_tombstoned:
                            return None
                        off, ln = int(r["text_off"]), int(r["text_len"])
                        return memoryview(snap._str_pool)[off : off + ln] if ln > 0 else memoryview(b"")
            # 4. Generic dict-like fallback
            if isinstance(blocks, dict) and bid in blocks:
                bm = blocks[bid]
                ns = str(getattr(bm, "namespace", "default") or "default")
                exp_t = getattr(bm, "tenant_id", None)
                owner_t = self._resolve_owner_tenant(bid, ns, str(exp_t) if exp_t is not None else None)
                if owner_t is not None and tenant_id != owner_t:
                    return None
                if is_tomb and not allow_tombstoned:
                    return None
                slot = self._ensure_arena_slot(id(ws), bid, bm, ws)
                return memoryview(self._arena_buf)[slot.byte_offset : slot.byte_offset + slot.byte_length]
            return None

    def resolve(
        self,
        request: DMABlockRequest,
        *,
        workspace: Any | None = None,
    ) -> DMABlockResponse:
        """Resolve `request.block_ids` to Gear-1 `DMABlockRef` handles in `< 0.1 ms`."""
        t0 = time.perf_counter()
        with self._lock:
            ws, tenant_denied = self._select_workspace(request, workspace)
            if tenant_denied or ws is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return DMABlockResponse(
                    refs=(),
                    missing_block_ids=request.block_ids,
                    tombstoned_skipped=(),
                    resolve_ms=elapsed_ms,
                    zero_copy_mmap=False,
                )

            blocks = getattr(ws, "blocks", None)
            if blocks is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return DMABlockResponse(
                    refs=(),
                    missing_block_ids=request.block_ids,
                    tombstoned_skipped=(),
                    resolve_ms=elapsed_ms,
                    zero_copy_mmap=False,
                )

            ws_id = id(ws)
            eff_salt = self._effective_salt(request.tenant_id)
            refs: list[DMABlockRef] = []
            missing: list[int] = []
            tombstoned_skipped: list[int] = []
            used_zero_copy = True

            overlay = getattr(blocks, "_overlay", None)
            base_mm = getattr(blocks, "_mmap", None)
            base_del = getattr(blocks, "_base_deleted", set())
            mounts = getattr(blocks, "_mounts", None)

            for raw_bid in request.block_ids:
                bid = int(raw_bid)
                is_tomb = self._is_tombstoned(ws, bid)

                # 1. Check overlay / in-memory block (tenant isolation BEFORE tombstone status)
                if isinstance(overlay, dict) and bid in overlay:
                    bm = overlay[bid]
                    ns = str(getattr(bm, "namespace", "default") or "default")
                    exp_t = getattr(bm, "tenant_id", None)
                    owner_t = self._resolve_owner_tenant(bid, ns, str(exp_t) if exp_t is not None else None)
                    if owner_t is not None and request.tenant_id != owner_t:
                        missing.append(bid)
                        continue
                    if is_tomb and not request.allow_tombstoned:
                        tombstoned_skipped.append(bid)
                        continue
                    slot = self._ensure_arena_slot(ws_id, bid, bm, ws)
                    with memoryview(self._arena_buf) as arena_mv:
                        with arena_mv[slot.byte_offset : slot.byte_offset + slot.byte_length] as mv:
                            if eff_salt is not None:
                                sha_pref = _sha256_mv_prefix(mv, tenant_salt=eff_salt)
                            else:
                                sha_pref = slot.sha256_unsalted[:16]
                            txt = bytes(mv).decode("utf-8", errors="replace") if request.include_text else None
                    refs.append(
                        DMABlockRef(
                            block_id=bid,
                            source=slot.source,
                            byte_offset=slot.byte_offset,
                            byte_length=slot.byte_length,
                            token_count=slot.token_count,
                            sha256_prefix=sha_pref,
                            layer_id=slot.layer_id,
                            tenant_id=owner_t if owner_t is not None else request.tenant_id,
                            tombstoned=is_tomb,
                            text=txt,
                        )
                    )
                    continue

                # 2. Check base zero-copy MmapSnapshot
                if base_mm is not None and 0 <= bid < int(base_mm.n_records) and bid not in base_del:
                    ref, _isolated, t_skipped = self._resolve_from_mmap_snapshot(
                        base_mm,
                        bid,
                        bid,
                        ws=ws,
                        tenant_id=request.tenant_id,
                        include_text=request.include_text,
                        tombstoned=is_tomb,
                        allow_tombstoned=request.allow_tombstoned,
                    )
                    if t_skipped:
                        tombstoned_skipped.append(bid)
                    elif ref is None:
                        missing.append(bid)
                    else:
                        refs.append(ref)
                    continue

                # 3. Check mounted MmapSnapshots
                resolved_mount = False
                if isinstance(mounts, dict):
                    for entry in mounts.values():
                        if entry.start_bid <= bid < entry.end_bid and bid not in entry.deleted:
                            snap = entry.ensure_open()
                            ref, _isolated, t_skipped = self._resolve_from_mmap_snapshot(
                                snap,
                                bid - entry.start_bid,
                                bid,
                                ws=ws,
                                tenant_id=request.tenant_id,
                                include_text=request.include_text,
                                tombstoned=is_tomb,
                                allow_tombstoned=request.allow_tombstoned,
                                ns_override=entry.namespace or None,
                            )
                            if t_skipped:
                                tombstoned_skipped.append(bid)
                            elif ref is None:
                                missing.append(bid)
                            else:
                                refs.append(ref)
                            resolved_mount = True
                            break
                if resolved_mount:
                    continue

                # 4. Generic dict-like fallback if `blocks` is a custom mapping
                if isinstance(blocks, dict) and bid in blocks:
                    bm = blocks[bid]
                    ns = str(getattr(bm, "namespace", "default") or "default")
                    exp_t = getattr(bm, "tenant_id", None)
                    owner_t = self._resolve_owner_tenant(bid, ns, str(exp_t) if exp_t is not None else None)
                    if owner_t is not None and request.tenant_id != owner_t:
                        missing.append(bid)
                        continue
                    if is_tomb and not request.allow_tombstoned:
                        tombstoned_skipped.append(bid)
                        continue
                    slot = self._ensure_arena_slot(ws_id, bid, bm, ws)
                    with memoryview(self._arena_buf) as arena_mv:
                        with arena_mv[slot.byte_offset : slot.byte_offset + slot.byte_length] as mv:
                            sha_pref = (
                                _sha256_mv_prefix(mv, tenant_salt=eff_salt)
                                if eff_salt is not None
                                else slot.sha256_unsalted[:16]
                            )
                            txt = bytes(mv).decode("utf-8", errors="replace") if request.include_text else None
                    refs.append(
                        DMABlockRef(
                            block_id=bid,
                            source=slot.source,
                            byte_offset=slot.byte_offset,
                            byte_length=slot.byte_length,
                            token_count=slot.token_count,
                            sha256_prefix=sha_pref,
                            layer_id=slot.layer_id,
                            tenant_id=owner_t if owner_t is not None else request.tenant_id,
                            tombstoned=is_tomb,
                            text=txt,
                        )
                    )
                    continue

                missing.append(bid)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DMABlockResponse(
                refs=tuple(refs),
                missing_block_ids=tuple(missing),
                tombstoned_skipped=tuple(tombstoned_skipped),
                resolve_ms=elapsed_ms,
                zero_copy_mmap=used_zero_copy,
            )


# ---------------------------------------------------------------------------
# 5. Open System-1 `/v1/judge` Engine (`Bool` / `Choice` / `Score` / `Batch`)
# ---------------------------------------------------------------------------
class System1JudgeEngine:
    """Open System-1 zero-CoT judgment engine conforming to `JudgeEngineProtocol`.

    Supports:
      - Attached `System1ForwardBackend` (GPU `Gemma4System1Runner` or custom runner) executing
        `N = 1..32` questions in ONE Pool 1 pass with `block_diag_lengths` (`0.0` cross-bleed)
        and `lm_head.weight[answer_ids]` vocabulary slicing.
      - Deterministic Zero-PyTorch lexical/BM25/symbol-graph CPU fallback when `forward_backend`
        is `None`.
      - Post-hoc scalar temperature calibration (`fit_temperature_calibration`).
      - Read-only `L-8` WSM 3-head hop probe fusion (`ReadOnlyHopProbe`).
      - Tenant/RBAC isolation (`tenant_id` / `tenant_salt`) & bounded `<= 32`-token `.kvlayer`
        erratum prefix forwarding.
    """

    def __init__(
        self,
        *,
        forward_backend: System1ForwardBackend | None = None,
        workspace: Any | None = None,
        hop_probe: ReadOnlyHopProbe | None = None,
        tokenizer: Any | None = None,
        temperature: float = 1.0,
        calibrated: bool = False,
        quant_mode: QuantMode = "w4a16_experts",
        lm_head_mode: LmHeadMode = "bf16",
        k_codec_mode: KCodecMode = "2b_qjl",
        use_cuda_graph: bool = True,
        graph_pool: Any = None,
        extract_layer_offset: int | None = -8,
        tenant_salt: str | None = None,
        dma_resolver: ZeroCopyDMABlockResolver | None = None,
        backend_name: str | None = None,
        vocab_size: int = _DEFAULT_VOCAB_SIZE,
    ) -> None:
        if float(temperature) <= 0.0 or not math.isfinite(float(temperature)):
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        self._lock = threading.RLock()
        self.forward_backend = forward_backend
        self.workspace = workspace
        self.hop_probe = hop_probe
        self.tokenizer = tokenizer
        self.temperature = float(temperature)
        self.calibrated = bool(calibrated)
        self.quant_mode: QuantMode = quant_mode
        self.lm_head_mode: LmHeadMode = lm_head_mode
        self.k_codec_mode: KCodecMode = k_codec_mode
        self.use_cuda_graph = bool(use_cuda_graph)
        self.graph_pool = graph_pool
        self.extract_layer_offset = extract_layer_offset
        self.tenant_salt = tenant_salt
        self.dma_resolver = dma_resolver if dma_resolver is not None else (
            ZeroCopyDMABlockResolver(workspace=workspace, tenant_salt=tenant_salt) if workspace is not None else None
        )
        self.vocab_size = max(256, int(vocab_size))
        if backend_name is not None:
            self.backend_name = str(backend_name)
        elif forward_backend is not None:
            self.backend_name = str(getattr(forward_backend, "backend_name", "system1_forward_backend"))
        else:
            self.backend_name = "cpu_fallback"

        # Tenant-isolated erratum overrides keyed by tenant scope hash
        self._erratum_registry: dict[str, tuple[tuple[int, ...], tuple[tuple[str, str], ...]]] = {}
        self._calibration_history: list[TemperatureCalibration] = []

    def _tenant_scope_key(self, tenant_id: str | None, workspace_name: str | None) -> str:
        eff_salt = self.tenant_salt or ""
        raw = f"ws={workspace_name or ''}|tenant={tenant_id or ''}".encode("utf-8")
        return sha256_bytes(raw, tenant_salt=f"{eff_salt}::{tenant_id or ''}")

    def register_erratum(
        self,
        tombstoned_block_ids: Sequence[int],
        overrides: Sequence[tuple[str, str]],
        *,
        tenant_id: str | None = None,
        workspace: str | None = None,
    ) -> None:
        """Register tenant-scoped `.kvlayer` conflict overrides forwarded as bounded `<= 32`-token errata."""
        with self._lock:
            key = self._tenant_scope_key(tenant_id, workspace)
            bids = tuple(sorted({int(b) for b in tombstoned_block_ids}))
            pairs = tuple((str(k), str(v)) for k, v in overrides)
            self._erratum_registry[key] = (bids, pairs)

    def clear_erratum(self, *, tenant_id: str | None = None, workspace: str | None = None) -> None:
        with self._lock:
            key = self._tenant_scope_key(tenant_id, workspace)
            self._erratum_registry.pop(key, None)

    def calibrate(
        self,
        logits: np.ndarray | Sequence[Sequence[float]],
        labels: Sequence[int] | np.ndarray,
        **kwargs: Any,
    ) -> TemperatureCalibration:
        """Fit and apply post-hoc temperature scaling to this engine."""
        cal = fit_temperature_calibration(logits, labels, **kwargs)
        with self._lock:
            self.temperature = float(cal.temperature)
            self.calibrated = True
            self._calibration_history.append(cal)
        return cal

    def _encode_text(self, text: str) -> list[int]:
        if self.tokenizer is not None:
            enc = getattr(self.tokenizer, "encode", None)
            if callable(enc):
                try:
                    ids = enc(text, add_special_tokens=False)
                except TypeError:
                    ids = enc(text)
                out = [int(i) for i in ids]
                if out:
                    return out
        # Deterministic Zero-PyTorch subword/word token ID hashing into [16, vocab_size)
        words = _default_count_tokens(text)
        if not words:
            return [1]
        out_ids: list[int] = []
        span = self.vocab_size - 16
        for w in words:
            h = hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest()
            tid = 16 + (int.from_bytes(h, "little") % span)
            out_ids.append(tid)
        return out_ids

    def _choice_to_token_id(self, choice: str) -> int:
        if self.tokenizer is not None:
            ids = self._encode_text(choice)
            if ids:
                return int(ids[0])
        h = hashlib.blake2b(f"choice::{choice.strip().lower()}".encode("utf-8"), digest_size=4).digest()
        return 16 + (int.from_bytes(h, "little") % (self.vocab_size - 16))

    def _owner_tenant_for_bid(self, ws: Any | None, bid: int) -> str | None:
        if self.dma_resolver is not None:
            return self.dma_resolver.owner_tenant_for_block(ws, bid)
        if ws is None:
            return None
        blocks = getattr(ws, "blocks", None)
        if blocks is None:
            return None
        ib = int(bid)
        overlay = getattr(blocks, "_overlay", None)
        if isinstance(overlay, dict) and ib in overlay:
            bm = overlay[ib]
            exp = getattr(bm, "tenant_id", None)
            if exp is not None:
                return str(exp)
            ns = str(getattr(bm, "namespace", "default") or "default")
            return ns.split(":", 1)[1] if ns.startswith("tenant:") else None
        base_mm = getattr(blocks, "_mmap", None)
        base_del = getattr(blocks, "_base_deleted", set())
        if base_mm is not None and 0 <= ib < int(base_mm.n_records) and ib not in base_del:
            r = base_mm.records[ib]
            ns = base_mm._str_slice(int(r["namespace_off"]), int(r["namespace_len"])) or "default"
            return ns.split(":", 1)[1] if ns.startswith("tenant:") else None
        mounts = getattr(blocks, "_mounts", None)
        if isinstance(mounts, dict):
            for entry in mounts.values():
                if entry.start_bid <= ib < entry.end_bid and ib not in entry.deleted:
                    ns = entry.namespace or ""
                    if not ns:
                        snap = entry.ensure_open()
                        r = snap.records[ib - entry.start_bid]
                        ns = snap._str_slice(int(r["namespace_off"]), int(r["namespace_len"])) or "default"
                    return ns.split(":", 1)[1] if ns.startswith("tenant:") else None
        if isinstance(blocks, dict) and ib in blocks:
            bm = blocks[ib]
            exp = getattr(bm, "tenant_id", None)
            if exp is not None:
                return str(exp)
            ns = str(getattr(bm, "namespace", "default") or "default")
            return ns.split(":", 1)[1] if ns.startswith("tenant:") else None
        return None

    def _owner_tenant_for_namespace(self, ns: str) -> str | None:
        if self.dma_resolver is not None and ns in self.dma_resolver._namespace_tenant_map:
            return self.dma_resolver._namespace_tenant_map[ns]
        if ns.startswith("tenant:"):
            return ns.split(":", 1)[1]
        return None

    def _layer_accessible_to_tenant(self, ws: Any, layer: Any, tenant_id: str | None) -> bool:
        """Return False if a `.kvlayer` touches blocks owned by a different tenant."""
        ws_ns = str(getattr(ws, "namespace", "") or getattr(ws, "root_namespace", "") or "")
        if ws_ns:
            ws_owner = self._owner_tenant_for_namespace(ws_ns)
            if ws_owner is not None and ws_owner != tenant_id:
                return False
        for attr in ("added_bids", "shadowed_bids", "tombstoned_bids"):
            bids = getattr(layer, attr, None)
            if not bids:
                continue
            for b in bids:
                owner_t = self._owner_tenant_for_bid(ws, int(b))
                if owner_t is not None and owner_t != tenant_id:
                    return False
        return True

    def _resolve_base_erratum_parts(
        self,
        request: JudgeRequest,
        workspace: Any | None,
    ) -> tuple[list[int], list[tuple[str, str]]]:
        key = self._tenant_scope_key(request.tenant_id, request.workspace)
        reg = self._erratum_registry.get(key)
        tomb_bids: list[int] = []
        overrides: list[tuple[str, str]] = []

        if reg is not None:
            tomb_bids.extend(reg[0])
            overrides.extend(reg[1])

        # Inspect workspace tombstones / `.kvlayer` stack with strict tenant isolation
        if workspace is not None:
            ws_tombs = getattr(workspace, "tombstones", None)
            if ws_tombs:
                for b in sorted(ws_tombs):
                    ib = int(b)
                    owner_t = self._owner_tenant_for_bid(workspace, ib)
                    if owner_t is not None and owner_t != request.tenant_id:
                        continue
                    tomb_bids.append(ib)
            layers = getattr(workspace, "_layer_stack", None)
            if layers and not overrides:
                top_lyr = layers[-1]
                if self._layer_accessible_to_tenant(workspace, top_lyr, request.tenant_id):
                    lname = str(getattr(top_lyr, "name", "kvlayer"))
                    added_files = list(getattr(top_lyr, "added_files", ()) or ())
                    if added_files:
                        overrides.append(("layer", f"{lname}:{added_files[0]}"))
                    elif getattr(top_lyr, "whiteout_paths", None):
                        overrides.append(("whiteout", str(list(top_lyr.whiteout_paths)[0])))

        return tomb_bids, overrides

    def _resolve_erratum(self, request: JudgeRequest, workspace: Any | None) -> ErratumPayload:
        """Resolve shared request/workspace-scoped `.kvlayer` erratum (strictly tenant-isolated)."""
        if request.erratum_mode == "none" or request.max_erratum_tokens <= 0:
            return ErratumPayload(mode="none", tombstoned_block_ids=(), text="", token_count=0, truncated=False)
        tomb_bids, overrides = self._resolve_base_erratum_parts(request, workspace)
        if not tomb_bids and not overrides:
            return ErratumPayload(mode="none", tombstoned_block_ids=(), text="", token_count=0, truncated=False)
        budget = min(int(request.max_erratum_tokens), DEFAULT_MAX_ERRATUM_TOKENS)
        tok_fn = self._encode_text if self.tokenizer is not None else None
        return build_erratum_payload(
            request.erratum_mode,
            tomb_bids,
            overrides,
            max_erratum_tokens=budget,
            tokenize_fn=tok_fn,
        )

    def _resolve_per_question_errata(
        self,
        request: JudgeRequest,
        workspace: Any | None,
    ) -> list[ErratumPayload]:
        """Resolve one `.kvlayer` erratum per question so per-question metadata NEVER bleeds across a batch."""
        empty = ErratumPayload(mode="none", tombstoned_block_ids=(), text="", token_count=0, truncated=False)
        n_q = len(request.questions)
        if request.erratum_mode == "none" or request.max_erratum_tokens <= 0:
            return [empty for _ in range(n_q)]

        base_tombs, base_overrides = self._resolve_base_erratum_parts(request, workspace)
        budget = min(int(request.max_erratum_tokens), DEFAULT_MAX_ERRATUM_TOKENS)
        tok_fn = self._encode_text if self.tokenizer is not None else None

        base_payload: ErratumPayload | None = None
        out: list[ErratumPayload] = []
        for q in request.questions:
            q_ov = q.metadata.get("erratum_overrides")
            q_tb = q.metadata.get("tombstoned_block_ids")
            has_q_meta = (isinstance(q_ov, dict) and bool(q_ov)) or (isinstance(q_tb, (list, tuple)) and bool(q_tb))
            if not has_q_meta:
                if base_payload is None:
                    if not base_tombs and not base_overrides:
                        base_payload = empty
                    else:
                        base_payload = build_erratum_payload(
                            request.erratum_mode,
                            base_tombs,
                            base_overrides,
                            max_erratum_tokens=budget,
                            tokenize_fn=tok_fn,
                        )
                out.append(base_payload)
                continue

            q_tombs = list(base_tombs)
            q_overrides = list(base_overrides)
            if isinstance(q_ov, dict):
                for k, v in q_ov.items():
                    q_overrides.append((str(k), str(v)))
            if isinstance(q_tb, (list, tuple)):
                q_tombs.extend(int(x) for x in q_tb)
            out.append(
                build_erratum_payload(
                    request.erratum_mode,
                    q_tombs,
                    q_overrides,
                    max_erratum_tokens=budget,
                    tokenize_fn=tok_fn,
                )
            )
        return out

    @staticmethod
    def _expected_score_for_question(q: JudgeQuestion, probs_vec: np.ndarray) -> float:
        k = len(q.choices)
        s_min = float(q.scale_min)
        s_max = float(q.scale_max)
        if q.mode == "bool":
            p_pos = float(probs_vec[0])
            return s_min + p_pos * (s_max - s_min)
        if q.mode == "score":
            # Try parsing numeric choices; if all fit cleanly inside [scale_min, scale_max], use exact values
            parsed: list[float] = []
            all_num = True
            for c in q.choices:
                try:
                    fv = float(c)
                    if not math.isfinite(fv):
                        all_num = False
                        break
                    parsed.append(fv)
                except ValueError:
                    all_num = False
                    break
            if all_num and parsed and min(parsed) >= s_min - 1e-9 and max(parsed) <= s_max + 1e-9:
                vals = np.asarray(parsed, dtype=np.float64)
            else:
                vals = np.linspace(s_min, s_max, k, dtype=np.float64)
            return float(np.dot(probs_vec, vals))
        # mode == "choice": winning-class probability
        return float(np.max(probs_vec))

    @staticmethod
    def _shannon_entropy(probs_vec: np.ndarray) -> float:
        p = np.clip(np.asarray(probs_vec, dtype=np.float64), 1e-12, 1.0)
        ent = -float(np.sum(p * np.log(p)))
        return max(0.0, ent)

    def _fuse_l8_probe(
        self,
        per_q_probs: Sequence[np.ndarray],
        hidden_l8: Any | None,
        *,
        include_l8_probe: bool,
        evidence_coverage: Sequence[float] | None = None,
    ) -> tuple[list[tuple[float, float, float]], bool]:
        """Compute `(p_sufficient, p_hop_flips, p_escalate)` per question via read-only `L-8` probe or entropy."""
        n = len(per_q_probs)
        if include_l8_probe and hidden_l8 is not None and self.hop_probe is not None:
            # Strict read-only copy/view: NEVER mutate caller's hidden tensor
            if hasattr(hidden_l8, "detach"):
                h_np = np.array(hidden_l8.detach().cpu().numpy(), dtype=np.float32, copy=True)
            else:
                h_np = np.array(hidden_l8, dtype=np.float32, copy=True)
            if h_np.ndim == 1:
                h_np = h_np[None, :]
            if h_np.shape == (n, self.hop_probe.hidden_size):
                h_np.setflags(write=False)
                p3 = self.hop_probe.predict_proba(h_np)
                out: list[tuple[float, float, float]] = []
                for i in range(n):
                    ps = float(np.clip(p3[i, 0], 0.0, 1.0))
                    ph = float(np.clip(p3[i, 1], 0.0, 1.0))
                    pe = float(np.clip(p3[i, 2], 0.0, 1.0))
                    out.append((ps, ph, pe))
                return out, True

        # Calibrated entropy + margin + evidence-coverage heuristic fallback
        out_fb: list[tuple[float, float, float]] = []
        for i in range(n):
            pv = per_q_probs[i]
            k = max(2, int(pv.shape[0]))
            ent = self._shannon_entropy(pv)
            h_norm = min(1.0, max(0.0, ent / math.log(float(k))))
            sorted_p = np.sort(pv)[::-1]
            margin = float(sorted_p[0] - sorted_p[1]) if k >= 2 else float(sorted_p[0])
            cov = float(evidence_coverage[i]) if evidence_coverage is not None else (1.0 - h_norm)
            cov = min(1.0, max(0.0, cov))
            p_suff = float(np.clip(0.55 * (1.0 - h_norm) + 0.30 * margin + 0.15 * cov, 0.0, 1.0))
            p_hop = float(np.clip(h_norm * (1.0 - 0.5 * cov) * 0.75, 0.0, 1.0))
            p_esc = float(np.clip(h_norm * (1.0 - margin) * 0.85, 0.0, 1.0))
            out_fb.append((p_suff, p_hop, p_esc))
        return out_fb, False

    def _gather_workspace_evidence(
        self,
        ws: Any | None,
        prompt: str,
        tenant_id: str | None,
        top_k: int = 4,
    ) -> tuple[str, float, int]:
        """Query untombstoned active workspace blocks strictly scoped by tenant isolation."""
        if ws is None or not hasattr(ws, "locate"):
            return "", 0.5, 0
        ns_filter: str | None = None
        ns_map = getattr(ws, "_ns_to_bids", None)
        if isinstance(ns_map, dict) and ns_map:
            if tenant_id is not None:
                cand_ns = f"tenant:{tenant_id}"
                if cand_ns in ns_map:
                    ns_filter = cand_ns
                elif tenant_id in ns_map:
                    ns_filter = tenant_id
                else:
                    # Short-circuit if every namespace in this workspace is owned by another tenant
                    has_accessible_ns = False
                    for ns_name in ns_map.keys():
                        owner_ns = self._owner_tenant_for_namespace(str(ns_name))
                        if owner_ns is None or owner_ns == tenant_id:
                            has_accessible_ns = True
                            break
                    if not has_accessible_ns:
                        return "", 0.0, 0
        try:
            loc = ws.locate(prompt, top_k=top_k, namespace=ns_filter)
        except Exception:
            return "", 0.5, 0
        hits = loc.get("hits") or ()
        texts: list[str] = []
        total_toks = 0
        for h in hits:
            bid = int(h.get("block_id", -1))
            if bid >= 0:
                owner_t = self._owner_tenant_for_bid(ws, bid)
                if owner_t is not None and owner_t != tenant_id:
                    continue
            h_ns = str(h.get("namespace", "default") or "default")
            owner_ns_t = self._owner_tenant_for_namespace(h_ns)
            if owner_ns_t is not None and owner_ns_t != tenant_id:
                continue
            txt = str(h.get("text", ""))
            if txt:
                texts.append(txt)
                total_toks += len(_default_count_tokens(txt))
        cov = min(1.0, len(texts) / float(max(1, top_k)))
        return "\n".join(texts), cov, total_toks

    def _score_question_cpu_fallback(
        self,
        q: JudgeQuestion,
        *,
        erratum: ErratumPayload,
        evidence_text: str,
        evidence_cov: float,
    ) -> np.ndarray:
        """Deterministic Zero-PyTorch lexical/BM25/symbol-graph CPU fallback returning raw logits `(K,)`."""
        err_weight = 3.0 if erratum.mode == "salient" else (1.5 if erratum.mode == "dry" else 0.0)
        prompt_l = q.prompt.lower()
        ev_l = evidence_text.lower()
        err_l = erratum.text.lower()

        prompt_toks = _default_count_tokens(prompt_l)
        ev_toks = _default_count_tokens(ev_l)
        err_toks = _default_count_tokens(err_l)

        # Combined weighted token frequencies (erratum overrides older context when salient)
        tf: dict[str, float] = {}
        for tok in prompt_toks:
            tf[tok] = tf.get(tok, 0.0) + 1.0
        for tok in ev_toks:
            tf[tok] = tf.get(tok, 0.0) + 1.25
        if err_weight > 0.0:
            for tok in err_toks:
                tf[tok] = tf.get(tok, 0.0) + err_weight * 2.5

        k = len(q.choices)
        logits = np.zeros((k,), dtype=np.float64)

        if q.mode == "bool":
            pos_score = 0.0
            neg_score = 0.0
            for tok, w in tf.items():
                if tok in _AFFIRMATIVE_CUES:
                    pos_score += w
                if tok in _NEGATION_CUES:
                    neg_score += w
            # If erratum explicitly mentions one of the choices or overrides an active value
            if err_l and err_weight > 0.0:
                c0, c1 = q.choices[0].lower(), q.choices[1].lower()
                if c0 in err_toks:
                    pos_score += err_weight * 3.0
                if c1 in err_toks:
                    neg_score += err_weight * 3.0
                # Check if active erratum key=value matches a token asserted in prompt
                for m in re.finditer(r"([a-z0-9_.-]+)=([a-z0-9_.-]+)", err_l):
                    val_tok = m.group(2)
                    if val_tok in prompt_toks:
                        pos_score += err_weight * 2.5
                    elif m.group(1) in prompt_toks:
                        neg_score += err_weight * 1.5
            diff = (pos_score - neg_score) / max(1.0, math.sqrt(pos_score + neg_score + 1.0))
            logits[0] = 0.65 * diff + 0.15 * (evidence_cov - 0.5)
            logits[1] = -logits[0]
            return logits

        if q.mode == "choice":
            for idx, ch in enumerate(q.choices):
                ch_l = ch.lower().strip()
                ch_toks = _default_count_tokens(ch_l)
                score = 0.0
                for ct in ch_toks:
                    score += tf.get(ct, 0.0)
                if ch_l and ch_l in err_l and err_weight > 0.0:
                    score += err_weight * 4.5
                if ch_l and ch_l in ev_l:
                    score += 1.5
                # Normalize by choice length (BM25-style length saturation)
                denom = max(1.0, math.sqrt(float(len(ch_toks))))
                logits[idx] = score / denom
            # Center logits for numerical stability
            logits -= float(np.mean(logits))
            return logits

        # mode == "score"
        pos_w = sum(w for t, w in tf.items() if t in _AFFIRMATIVE_CUES)
        neg_w = sum(w for t, w in tf.items() if t in _NEGATION_CUES)
        polarity = (pos_w + 0.5) / (pos_w + neg_w + 1.0)
        s_hat = float(np.clip(0.65 * polarity + 0.35 * evidence_cov, 0.0, 1.0))
        center = s_hat * float(k - 1)
        sigma = max(0.75, 0.25 * float(k))
        for idx in range(k):
            d = (float(idx) - center) / sigma
            logits[idx] = -0.5 * d * d
        return logits

    def _run_forward_backend(
        self,
        request: JudgeRequest,
        per_q_errata: Sequence[ErratumPayload],
        t0: float,
    ) -> JudgeBatchResponse:
        assert self.forward_backend is not None
        questions = request.questions
        n_q = len(questions)

        # 1. Encode each question segment into Pool 1 with exact block_diag_lengths
        per_q_tokens: list[list[int]] = []
        for q, err in zip(questions, per_q_errata):
            prefix_str = f"{err.text}\n" if err.text else ""
            full_prompt = f"{prefix_str}{q.prompt}" if prefix_str else q.prompt
            toks = self._encode_text(full_prompt)
            per_q_tokens.append(toks)

        pool1_token_ids: list[int] = []
        block_diag_lengths: list[int] = []
        query_end_positions: list[int] = []
        cursor = 0
        for toks in per_q_tokens:
            pool1_token_ids.extend(toks)
            length = len(toks)
            block_diag_lengths.append(length)
            cursor += length
            query_end_positions.append(cursor - 1)

        # 2. Build deduplicated ordered union of answer_token_ids for sliced lm_head
        per_q_tids: list[tuple[int, ...]] = []
        union_ids: list[int] = []
        union_pos: dict[int, int] = {}
        for q in questions:
            if q.answer_token_ids is not None:
                tids = q.answer_token_ids
            else:
                tids = tuple(self._choice_to_token_id(c) for c in q.choices)
            per_q_tids.append(tids)
            for tid in tids:
                if tid not in union_pos:
                    union_pos[tid] = len(union_ids)
                    union_ids.append(tid)

        spec = EngineForwardSpec(
            quant_mode=self.quant_mode,
            lm_head_mode=self.lm_head_mode,
            use_cuda_graph=self.use_cuda_graph,
            graph_pool=self.graph_pool,
            answer_token_ids=tuple(union_ids),
            block_diag_lengths=tuple(block_diag_lengths),
            extract_layer_offset=(self.extract_layer_offset if request.include_l8_probe else None),
            k_codec_mode=self.k_codec_mode,
        )

        raw_out = self.forward_backend.forward_judge_batch(
            pool1_token_ids,
            query_end_positions,
            spec,
        )
        raw_logits = raw_out["logits"]
        if hasattr(raw_logits, "detach"):
            logits_np = np.asarray(raw_logits.detach().cpu().numpy(), dtype=np.float64)
        else:
            logits_np = np.asarray(raw_logits, dtype=np.float64)
        if logits_np.ndim == 1:
            logits_np = logits_np[None, :]
        if logits_np.shape[0] != n_q:
            raise ValueError(f"forward_backend returned logits for {logits_np.shape[0]} questions, expected {n_q}")

        lm_sliced = bool(raw_out.get("lm_head_sliced", logits_np.shape[1] == len(union_ids)))
        eff_temp = float(self.temperature) * float(request.temperature)

        # Extract per-question choice probabilities
        per_q_probs: list[np.ndarray] = []
        for i, (q, tids) in enumerate(zip(questions, per_q_tids)):
            if lm_sliced and logits_np.shape[1] == len(union_ids):
                cols = [union_pos[t] for t in tids]
            else:
                cols = list(tids)
            q_logits = logits_np[i, cols]
            per_q_probs.append(apply_temperature_softmax(q_logits, eff_temp))

        # Fuse read-only L-8 WSM 3-head hop probe (handles heterogeneous K cleanly)
        l8_triples, probe_used = self._fuse_l8_probe(
            per_q_probs,
            raw_out.get("hidden_l8"),
            include_l8_probe=request.include_l8_probe,
        )

        raw_lat = raw_out.get("latency_ms")
        total_ms = (
            max(0.0, float(raw_lat))
            if raw_lat is not None
            else max(0.0, (time.perf_counter() - t0) * 1000.0)
        )
        per_q_ms = total_ms / float(max(1, n_q))
        results: list[JudgeResult] = []
        for i, q in enumerate(questions):
            pv = per_q_probs[i]
            probs_dict = {ch: float(pv[j]) for j, ch in enumerate(q.choices)}
            best_idx = int(np.argmax(pv))
            p_suff, p_hop, p_esc = l8_triples[i]
            action = route_decision(p_suff, p_hop, p_esc)
            results.append(
                JudgeResult(
                    question_id=q.question_id,
                    mode=q.mode,
                    label=q.choices[best_idx],
                    probs=probs_dict,
                    expected_score=self._expected_score_for_question(q, pv),
                    entropy=self._shannon_entropy(pv),
                    p_sufficient=p_suff,
                    p_hop_flips=p_hop,
                    p_escalate=p_esc,
                    latency_ms=per_q_ms,
                    backend=self.backend_name,
                    calibrated=self.calibrated,
                    metadata={
                        "l8_probe_used": probe_used,
                        "route_action": action,
                        "tenant_id": request.tenant_id,
                        "block_diag_len": block_diag_lengths[i],
                    },
                )
            )

        max_err_toks = max((int(e.token_count) for e in per_q_errata), default=0)
        active_err_mode: ErratumMode = next(
            (e.mode for e in per_q_errata if e.token_count > 0),
            "none",
        )
        return JudgeBatchResponse(
            results=tuple(results),
            batch_latency_ms=total_ms,
            per_question_ms=per_q_ms,
            pool0_tokens=int(raw_out.get("pool0_tokens", 0)),
            pool1_tokens=int(raw_out.get("pool1_tokens", len(pool1_token_ids))),
            lm_head_sliced=lm_sliced,
            backend=self.backend_name,
            erratum_tokens=max_err_toks,
            erratum_mode=active_err_mode,
        )

    def judge_batch(
        self,
        request: JudgeRequest,
        *,
        workspace: Any | None = None,
    ) -> JudgeBatchResponse:
        """Execute a batch of `N = 1..32` System-1 zero-CoT judgments."""
        if not isinstance(request, JudgeRequest):
            raise TypeError(f"Expected JudgeRequest, got {type(request).__name__}")
        t0 = time.perf_counter()
        with self._lock:
            if workspace is not None:
                ws = workspace
            elif self.dma_resolver is not None and self.dma_resolver._tenant_workspaces:
                ws_sel, denied = self.dma_resolver._select_workspace_for_tenant(request.tenant_id, None)
                ws = None if denied else ws_sel
            else:
                ws = self.workspace
            per_q_errata = self._resolve_per_question_errata(request, ws)

            if self.forward_backend is not None:
                return self._run_forward_backend(request, per_q_errata, t0)

            # Zero-PyTorch deterministic CPU fallback
            questions = request.questions
            n_q = len(questions)
            eff_temp = float(self.temperature) * float(request.temperature)
            per_q_probs: list[np.ndarray] = []
            coverages: list[float] = []
            pool0_tokens = 0
            pool1_tokens = 0

            for q, erratum in zip(questions, per_q_errata):
                ev_text, ev_cov, ev_toks = self._gather_workspace_evidence(ws, q.prompt, request.tenant_id)
                pool0_tokens += ev_toks
                pool1_tokens += len(self._encode_text(q.prompt)) + int(erratum.token_count)
                q_logits = self._score_question_cpu_fallback(
                    q,
                    erratum=erratum,
                    evidence_text=ev_text,
                    evidence_cov=ev_cov,
                )
                per_q_probs.append(apply_temperature_softmax(q_logits, eff_temp))
                coverages.append(ev_cov)

            l8_triples, probe_used = self._fuse_l8_probe(
                per_q_probs,
                None,
                include_l8_probe=request.include_l8_probe,
                evidence_coverage=coverages,
            )

            total_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            per_q_ms = total_ms / float(max(1, n_q))
            results: list[JudgeResult] = []
            for i, q in enumerate(questions):
                pv = per_q_probs[i]
                probs_dict = {ch: float(pv[j]) for j, ch in enumerate(q.choices)}
                best_idx = int(np.argmax(pv))
                p_suff, p_hop, p_esc = l8_triples[i]
                action = route_decision(p_suff, p_hop, p_esc)
                results.append(
                    JudgeResult(
                        question_id=q.question_id,
                        mode=q.mode,
                        label=q.choices[best_idx],
                        probs=probs_dict,
                        expected_score=self._expected_score_for_question(q, pv),
                        entropy=self._shannon_entropy(pv),
                        p_sufficient=p_suff,
                        p_hop_flips=p_hop,
                        p_escalate=p_esc,
                        latency_ms=per_q_ms,
                        backend=self.backend_name,
                        calibrated=self.calibrated,
                        metadata={
                            "l8_probe_used": probe_used,
                            "route_action": action,
                            "tenant_id": request.tenant_id,
                            "evidence_coverage": round(coverages[i], 4),
                        },
                    )
                )

            max_err_toks = max((int(e.token_count) for e in per_q_errata), default=0)
            active_err_mode: ErratumMode = next(
                (e.mode for e in per_q_errata if e.token_count > 0),
                "none",
            )
            return JudgeBatchResponse(
                results=tuple(results),
                batch_latency_ms=total_ms,
                per_question_ms=per_q_ms,
                pool0_tokens=pool0_tokens,
                pool1_tokens=pool1_tokens,
                lm_head_sliced=True,
                backend=self.backend_name,
                erratum_tokens=max_err_toks,
                erratum_mode=active_err_mode,
            )

    def judge(self, request: JudgeRequest | dict[str, Any], *, workspace: Any | None = None) -> JudgeBatchResponse:
        """Convenience wrapper accepting either a `JudgeRequest` or raw JSON dict."""
        req = request if isinstance(request, JudgeRequest) else JudgeRequest.from_dict(dict(request))
        return self.judge_batch(req, workspace=workspace)


assert isinstance(System1JudgeEngine(), JudgeEngineProtocol)

__all__ = [
    "DEFAULT_MAX_ERRATUM_TOKENS",
    "DEFAULT_MAX_JUDGE_BATCH",
    "System1JudgeEngine",
    "TemperatureCalibration",
    "WSMHopProbe",
    "ZeroCopyDMABlockResolver",
    "apply_temperature_softmax",
    "build_block_diag_causal_mask",
    "build_erratum_payload",
    "compute_multiclass_ece",
    "estimate_lm_head_slice_bytes",
    "fit_temperature_calibration",
    "slice_lm_head_logits",
]
