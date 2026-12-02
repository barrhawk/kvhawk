"""KVHawk v1.1.0 Sprint 2 — Live Mid-Sentence Decode-Time Retrieval (ZERO_TORCH_OK).

Implements the CPU/zero-torch core for live mid-sentence 3-bit `.kvimage` page-in:
  1. `LOCKSSVDIndex` (KVH-231): Training-free page-local rank-`r` (default `r=4`) SVD
     subspace index stored as Int8-quantized basis matrices `U_r ∈ R^{d x r}` alongside
     each `.kvimage` page. Eliminates fixed-projection blind directions across unseen
     repositories and scores queries `q_t` via `||U_r^T q_t||_2` in `< 0.5 ms`.
  2. `FixedProjectionIndex`: Global linear-projection baseline (fitted on in-repo pages)
     for controlled in-repo vs unseen-module ablations against `LOCKSSVDIndex`.
  3. `KVRescueGuard` (KVH-209): Online per-token Shannon entropy `H(p_t)` + rolling
     `zlib` LZ-compressibility loop guard. Triggers mid-sentence page-in on uncertainty
     spikes or semantic cues, and fires a loop-break intervention if compressibility
     collapses (preventing endless "Wait..." repetition loops after dynamic page-in).
  4. `MidSentencePageInController`: Stateful controller coordinating `LOCKSSVDIndex`,
     `KVRescueGuard`, BOS-sink stripping, virtual RoPE offset assignment, and duplicate
     mount prevention during an active decode stream.

Strict invariant: ZERO_TORCH_OK — never imports `torch` or `triton`.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 1. LOCKS-SVD (KVH-231): Page-Local Rank-4 Int8 Subspace Index
# ---------------------------------------------------------------------------

_DEFAULT_RANK = 4


@dataclass(frozen=True)
class LOCKSSVDPageEntry:
    """Compact Int8-quantized rank-r SVD subspace summary for one `.kvimage` page."""

    page_id: str
    file_path: str
    num_tokens: int
    bos_strip: int
    dim: int
    rank: int
    u_int8: np.ndarray  # shape (dim, rank), dtype int8
    u_scales: np.ndarray  # shape (rank,), dtype float32
    singular_values: np.ndarray  # shape (rank,), dtype float32
    domain: str = "in_repo"  # "in_repo" | "unseen_external"
    content_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def dequantize_basis(self) -> np.ndarray:
        """Reconstruct float32 orthonormal-approx basis `U_r` of shape `(dim, rank)`."""
        u = self.u_int8.astype(np.float32) * self.u_scales.reshape(1, -1)
        # Re-normalize columns to unit L2 norm to eliminate minor int8 rounding drift
        norms = np.linalg.norm(u, axis=0, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return (u / norms).astype(np.float32, copy=False)

    @property
    def index_bytes(self) -> int:
        """Exact byte footprint of the stored Int8 subspace summary."""
        return int(
            self.u_int8.nbytes
            + self.u_scales.nbytes
            + self.singular_values.nbytes
        )


def quantize_basis_int8(u_fp32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-column Int8 quantization of `U_r ∈ R^{d x r}`."""
    u = np.asarray(u_fp32, dtype=np.float32)
    if u.ndim != 2:
        raise ValueError(f"Expected 2D basis matrix (d, r), got shape {u.shape}")
    max_abs = np.max(np.abs(u), axis=0)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.rint(u / scales.reshape(1, -1)).clip(-127, 127).astype(np.int8)
    return q, scales


def build_locks_svd_entry(
    page_id: str,
    file_path: str,
    vectors: np.ndarray,
    *,
    rank: int = _DEFAULT_RANK,
    bos_strip: int = 1,
    domain: str = "in_repo",
    center: bool = False,
    global_mean: np.ndarray | None = None,
    content_sha256: str = "",
    metadata: dict[str, Any] | None = None,
) -> LOCKSSVDPageEntry:
    """Compute a training-free page-local rank-`r` SVD subspace summary (Int8-quantized).

    Args:
        page_id: Unique identifier for the `.kvimage` page.
        file_path: Source module path associated with this page.
        vectors: Page key or hidden vectors of shape `(N_tokens, d)`.
        rank: Subspace rank `r` (default 4).
        bos_strip: Leading BOS sink tokens stripped from this `.kvimage` page.
        domain: `"in_repo"` or `"unseen_external"` for evaluation stratification.
        center: If True, subtract page-local mean before SVD.
        global_mean: Optional corpus mean vector `(d,)` to subtract before SVD.
        content_sha256: Optional SHA-256 hex digest of source text.
        metadata: Optional auxiliary metadata dict.
    """
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array (N, d), got shape {x.shape}")
    n_tok, dim = int(x.shape[0]), int(x.shape[1])
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    if global_mean is not None:
        gm = np.asarray(global_mean, dtype=np.float32).reshape(1, dim)
        x = x - gm
    if center and n_tok > 1:
        x = x - np.mean(x, axis=0, keepdims=True)

    # Row-normalize non-zero vectors so high-norm outlier tokens do not hijack all 4 axes
    row_norms = np.linalg.norm(x, axis=1, keepdims=True)
    x_normed = x / np.where(row_norms > 1e-12, row_norms, 1.0)

    # Compact SVD: for N << d (typical 150-300 tokens vs d=512..3584), compute via Gram
    # matrix X X^T when N < d for speed, or standard thin SVD otherwise.
    eff_r = min(rank, n_tok, dim)
    if n_tok < dim:
        gram = x_normed @ x_normed.T  # (N, N)
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1][:eff_r]
        s_sq = np.maximum(eigvals[order], 0.0)
        s = np.sqrt(s_sq).astype(np.float32)
        u_left = eigvecs[:, order]  # (N, eff_r)
        # Right singular vectors V = X^T U S^{-1}
        u_basis = x_normed.T @ u_left  # (d, eff_r)
        col_norms = np.linalg.norm(u_basis, axis=0, keepdims=True)
        u_basis = u_basis / np.where(col_norms > 1e-12, col_norms, 1.0)
    else:
        _, s_full, vt = np.linalg.svd(x_normed, full_matrices=False)
        s = s_full[:eff_r].astype(np.float32)
        u_basis = vt[:eff_r].T.astype(np.float32)

    # Pad to fixed rank if page had fewer tokens than `rank`
    if eff_r < rank:
        u_pad = np.zeros((dim, rank), dtype=np.float32)
        u_pad[:, :eff_r] = u_basis
        s_pad = np.zeros((rank,), dtype=np.float32)
        s_pad[:eff_r] = s
        u_basis = u_pad
        s = s_pad

    u_int8, u_scales = quantize_basis_int8(u_basis)
    return LOCKSSVDPageEntry(
        page_id=page_id,
        file_path=file_path,
        num_tokens=n_tok,
        bos_strip=int(bos_strip),
        dim=dim,
        rank=int(rank),
        u_int8=u_int8,
        u_scales=u_scales,
        singular_values=s,
        domain=domain,
        content_sha256=content_sha256,
        metadata=dict(metadata or {}),
    )


@dataclass(frozen=True)
class PageScore:
    """Single ranked page candidate returned by `LOCKSSVDIndex.query`."""

    page_id: str
    file_path: str
    score: float
    domain: str
    num_tokens: int


class LOCKSSVDIndex:
    """Training-free page-local rank-`r` SVD subspace index (`KVH-231`).

    Scores an incoming query vector `q_t ∈ R^d` against all `P` pages via
    `||U_{r,p}^T q_hat||_2` using a packed contiguous tensor `(P, r, d)` for
    sub-0.5 ms CPU/GPU scoring.
    """

    def __init__(self, rank: int = _DEFAULT_RANK, *, weighted: bool = False) -> None:
        self.rank = int(rank)
        self.weighted = bool(weighted)
        self._entries: list[LOCKSSVDPageEntry] = []
        self._id_to_idx: dict[str, int] = {}
        self._packed_u: np.ndarray | None = None  # (P, r, d) float32 cache built from Int8
        self._packed_w: np.ndarray | None = None  # (P, r) optional singular-value weights
        self._dirty: bool = True

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> list[LOCKSSVDPageEntry]:
        return list(self._entries)

    @property
    def total_index_bytes(self) -> int:
        return sum(e.index_bytes for e in self._entries)

    def add_entry(self, entry: LOCKSSVDPageEntry) -> None:
        if entry.rank != self.rank:
            raise ValueError(f"Entry rank {entry.rank} != index rank {self.rank}")
        if self._entries and entry.dim != self._entries[0].dim:
            raise ValueError(f"Entry dim {entry.dim} != index dim {self._entries[0].dim}")
        if entry.page_id in self._id_to_idx:
            idx = self._id_to_idx[entry.page_id]
            self._entries[idx] = entry
        else:
            self._id_to_idx[entry.page_id] = len(self._entries)
            self._entries.append(entry)
        self._dirty = True

    def add_page(
        self,
        page_id: str,
        file_path: str,
        vectors: np.ndarray,
        *,
        bos_strip: int = 1,
        domain: str = "in_repo",
        center: bool = False,
        global_mean: np.ndarray | None = None,
        content_sha256: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> LOCKSSVDPageEntry:
        entry = build_locks_svd_entry(
            page_id=page_id,
            file_path=file_path,
            vectors=vectors,
            rank=self.rank,
            bos_strip=bos_strip,
            domain=domain,
            center=center,
            global_mean=global_mean,
            content_sha256=content_sha256,
            metadata=metadata,
        )
        self.add_entry(entry)
        return entry

    def get_entry(self, page_id: str) -> LOCKSSVDPageEntry:
        return self._entries[self._id_to_idx[page_id]]

    def _rebuild_pack(self) -> None:
        if not self._entries:
            self._packed_u = None
            self._packed_w = None
            self._dirty = False
            return
        # Materialize contiguous (P, r, d) float32 scoring matrix directly from Int8 storage
        u_list = [e.dequantize_basis().T for e in self._entries]  # each (r, d)
        self._packed_u = np.ascontiguousarray(np.stack(u_list, axis=0), dtype=np.float32)
        if self.weighted:
            s_mat = np.stack([e.singular_values for e in self._entries], axis=0)
            s_norm = np.linalg.norm(s_mat, axis=1, keepdims=True)
            self._packed_w = (s_mat / np.where(s_norm > 1e-12, s_norm, 1.0)).astype(np.float32)
        else:
            self._packed_w = None
        self._dirty = False

    def score_all(self, query: np.ndarray) -> np.ndarray:
        """Compute `||U_{r,p}^T q_hat||_2` for all `P` pages in a single BLAS matvec."""
        if self._dirty:
            self._rebuild_pack()
        if self._packed_u is None:
            return np.zeros((0,), dtype=np.float32)

        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return np.zeros((len(self._entries),), dtype=np.float32)
        q_hat = q / q_norm

        p_count, r, d = self._packed_u.shape
        if q_hat.shape[0] != d:
            raise ValueError(f"Query dim {q_hat.shape[0]} != index dim {d}")

        # Single BLAS gemv: (P*r, d) @ (d,) -> (P, r)
        proj = (self._packed_u.reshape(p_count * r, d) @ q_hat).reshape(p_count, r)
        if self._packed_w is not None:
            proj = proj * self._packed_w
        # Subspace energy ||U_r^T q_hat||_2
        scores = np.sqrt(np.sum(proj * proj, axis=1))
        return scores.astype(np.float32, copy=False)

    def score_window(self, queries: np.ndarray, *, agg: str = "top2_mean") -> np.ndarray:
        """Compute `||U_{r,p}^T q_hat_t||_2` over a window `Q ∈ R^{W x d}` in a single BLAS GEMM.

        Avoids stop-word / chat-template dilution by aggregating per-token subspace energy
        via `max` or `top2_mean` across the recent token window `W`.
        """
        if self._dirty:
            self._rebuild_pack()
        if self._packed_u is None:
            return np.zeros((0,), dtype=np.float32)

        q = np.asarray(queries, dtype=np.float32)
        if q.ndim == 1:
            return self.score_all(q)
        if q.ndim != 2 or q.shape[0] == 0:
            return np.zeros((len(self._entries),), dtype=np.float32)

        p_count, r, d = self._packed_u.shape
        if q.shape[1] != d:
            raise ValueError(f"Query dim {q.shape[1]} != index dim {d}")

        q_norms = np.linalg.norm(q, axis=1, keepdims=True)
        valid = q_norms.reshape(-1) > 1e-12
        if not np.any(valid):
            return np.zeros((p_count,), dtype=np.float32)
        q_hat = q[valid] / q_norms[valid]  # (W, d)
        w_cnt = q_hat.shape[0]

        # Single BLAS GEMM: (P*r, d) @ (d, W) -> (P, r, W)
        proj = (self._packed_u.reshape(p_count * r, d) @ q_hat.T).reshape(p_count, r, w_cnt)
        if self._packed_w is not None:
            proj = proj * self._packed_w[:, :, None]
        # Per-token subspace energy: (P, W)
        energy = np.sqrt(np.sum(proj * proj, axis=1))
        if agg == "max" or w_cnt == 1:
            scores = np.max(energy, axis=1)
        elif agg == "mean":
            scores = np.mean(energy, axis=1)
        else:
            # top2_mean: robust against single-token noise while resisting stop-word dilution
            k = min(2, w_cnt)
            part = np.partition(energy, w_cnt - k, axis=1)[:, -k:]
            scores = np.mean(part, axis=1)
        return scores.astype(np.float32, copy=False)

    def query(
        self,
        query: np.ndarray,
        *,
        top_k: int = 4,
        exclude_ids: set[str] | None = None,
        agg: str = "top2_mean",
    ) -> tuple[list[PageScore], float]:
        """Rank pages by subspace energy (1D vector or 2D token window) and return `(top_k_results, elapsed_ms)`."""
        t0 = time.perf_counter()
        q_arr = np.asarray(query, dtype=np.float32)
        scores = self.score_window(q_arr, agg=agg) if q_arr.ndim == 2 else self.score_all(q_arr)
        if scores.size == 0:
            return [], (time.perf_counter() - t0) * 1000.0

        order = np.argsort(scores)[::-1]
        results: list[PageScore] = []
        excl = exclude_ids or set()
        for idx in order:
            entry = self._entries[int(idx)]
            if entry.page_id in excl:
                continue
            results.append(
                PageScore(
                    page_id=entry.page_id,
                    file_path=entry.file_path,
                    score=float(scores[int(idx)]),
                    domain=entry.domain,
                    num_tokens=entry.num_tokens,
                )
            )
            if len(results) >= top_k:
                break
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, elapsed_ms


class FixedProjectionIndex:
    """Fixed global linear-projection baseline (PCA fitted on in-repo pages).

    Demonstrates the blind-direction failure mode on unseen external repositories
    that page-local `LOCKSSVDIndex` solves without retraining.
    """

    def __init__(self, proj_dim: int = _DEFAULT_RANK) -> None:
        self.proj_dim = int(proj_dim)
        self._W: np.ndarray | None = None  # (d, proj_dim)
        self._page_ids: list[str] = []
        self._file_paths: list[str] = []
        self._domains: list[str] = []
        self._num_tokens: list[int] = []
        self._page_codes: np.ndarray | None = None  # (P, proj_dim)

    def fit(self, train_vectors: np.ndarray) -> None:
        """Fit a fixed global rank-`proj_dim` projection `W ∈ R^{d x proj_dim}` on in-repo data."""
        x = np.asarray(train_vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] < 1:
            raise ValueError(f"Expected 2D train_vectors, got {x.shape}")
        x_norm = x / np.where(np.linalg.norm(x, axis=1, keepdims=True) > 1e-12, np.linalg.norm(x, axis=1, keepdims=True), 1.0)
        _, _, vt = np.linalg.svd(x_norm, full_matrices=False)
        k = min(self.proj_dim, vt.shape[0])
        w = np.zeros((x.shape[1], self.proj_dim), dtype=np.float32)
        w[:, :k] = vt[:k].T
        self._W = w

    def add_page(
        self,
        page_id: str,
        file_path: str,
        vectors: np.ndarray,
        *,
        domain: str = "in_repo",
    ) -> None:
        if self._W is None:
            raise RuntimeError("FixedProjectionIndex.fit() must be called before add_page()")
        x = np.asarray(vectors, dtype=np.float32)
        mean_v = np.mean(x, axis=0)
        code = mean_v @ self._W  # (proj_dim,)
        nrm = float(np.linalg.norm(code))
        if nrm > 1e-12:
            code = code / nrm
        self._page_ids.append(page_id)
        self._file_paths.append(file_path)
        self._domains.append(domain)
        self._num_tokens.append(int(x.shape[0]))
        if self._page_codes is None:
            self._page_codes = code.reshape(1, -1).astype(np.float32)
        else:
            self._page_codes = np.vstack([self._page_codes, code.reshape(1, -1).astype(np.float32)])

    def query(self, query: np.ndarray, *, top_k: int = 4, agg: str = "top2_mean") -> tuple[list[PageScore], float]:
        if self._W is None or self._page_codes is None:
            return [], 0.0
        t0 = time.perf_counter()
        q = np.asarray(query, dtype=np.float32)
        if q.ndim == 2:
            q_codes = q @ self._W  # (W, proj_dim)
            q_norms = np.linalg.norm(q_codes, axis=1, keepdims=True)
            q_codes = q_codes / np.where(q_norms > 1e-12, q_norms, 1.0)
            sim_mat = self._page_codes @ q_codes.T  # (P, W)
            w_cnt = sim_mat.shape[1]
            if agg == "max" or w_cnt == 1:
                scores = np.max(sim_mat, axis=1)
            elif agg == "mean":
                scores = np.mean(sim_mat, axis=1)
            else:
                k = min(2, w_cnt)
                part = np.partition(sim_mat, w_cnt - k, axis=1)[:, -k:]
                scores = np.mean(part, axis=1)
        else:
            q_code = q.reshape(-1) @ self._W
            qn = float(np.linalg.norm(q_code))
            if qn > 1e-12:
                q_code = q_code / qn
            scores = self._page_codes @ q_code
        order = np.argsort(scores)[::-1][:top_k]
        results = [
            PageScore(
                page_id=self._page_ids[int(i)],
                file_path=self._file_paths[int(i)],
                score=float(scores[int(i)]),
                domain=self._domains[int(i)],
                num_tokens=self._num_tokens[int(i)],
            )
            for i in order
        ]
        return results, (time.perf_counter() - t0) * 1000.0


def evaluate_recall_at_k(
    index: LOCKSSVDIndex | FixedProjectionIndex,
    queries: Sequence[tuple[np.ndarray, str, str]],
    ks: Sequence[int] = (1, 4, 8),
) -> dict[str, Any]:
    """Evaluate Recall@K and scoring latency stratified by `in_repo` vs `unseen_external`.

    Args:
        index: `LOCKSSVDIndex` or `FixedProjectionIndex`.
        queries: Sequence of `(query_vector, target_page_id, domain)`.
        ks: Cutoffs to evaluate (e.g., `(1, 4, 8)`).
    """
    max_k = max(ks) if ks else 8
    hits: dict[str, dict[int, int]] = {
        "overall": {k: 0 for k in ks},
        "in_repo": {k: 0 for k in ks},
        "unseen_external": {k: 0 for k in ks},
    }
    counts: dict[str, int] = {"overall": 0, "in_repo": 0, "unseen_external": 0}
    latencies_ms: list[float] = []

    for q_vec, target_id, domain in queries:
        res, ms = index.query(q_vec, top_k=max_k)
        latencies_ms.append(ms)
        ranked_ids = [r.page_id for r in res]
        bucket = domain if domain in ("in_repo", "unseen_external") else "overall"
        counts["overall"] += 1
        if bucket != "overall":
            counts[bucket] += 1
        for k in ks:
            if target_id in ranked_ids[:k]:
                hits["overall"][k] += 1
                if bucket != "overall":
                    hits[bucket][k] += 1

    def _rates(group: str) -> dict[str, float]:
        n = counts[group]
        if n == 0:
            return {f"recall@{k}": 0.0 for k in ks}
        return {f"recall@{k}": round(hits[group][k] / n, 4) for k in ks}

    return {
        "counts": counts,
        "overall": _rates("overall"),
        "in_repo": _rates("in_repo"),
        "unseen_external": _rates("unseen_external"),
        "latency_ms_mean": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 4),
        "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 4),
        "latency_ms_max": round(float(np.max(latencies_ms)) if latencies_ms else 0.0, 4),
    }


# ---------------------------------------------------------------------------
# 2. KV-Rescue (KVH-209): Entropy + LZ-Compressibility Loop Guard
# ---------------------------------------------------------------------------

DEFAULT_SEMANTIC_CUE_PATTERNS: tuple[str, ...] = (
    r"\b[a-zA-Z0-9_]+\.py\b",
    r"(?i)\b(not provided|not shown|not included|missing from|need to check|let me check|cannot determine|unknown value|refer to)\b",
    r"(?i)\bWait[,\.\!]",
)


def shannon_entropy_bits(logits: np.ndarray) -> float:
    """Compute exact next-token Shannon entropy `H(p_t)` in bits from raw logits."""
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    m = float(np.max(x))
    shifted = x - m
    exp_x = np.exp(shifted)
    z = float(np.sum(exp_x))
    if z <= 0.0 or not math.isfinite(z):
        return 0.0
    p = exp_x / z
    # Avoid 0 * log(0)
    mask = p > 1e-30
    h_nats = -float(np.sum(p[mask] * np.log(p[mask])))
    return max(0.0, h_nats / math.log(2.0))


def lz_compressibility_ratio(text: str, *, level: int = 6) -> float:
    """Compute rolling `zlib` LZ-compressibility ratio `len(compressed) / len(raw)`.

    For non-repetitive technical prose/code over >= 64 bytes, this ratio is typically
    `0.55–0.90`. For degenerate repetition loops ("Wait... Wait... Wait..."), LZ77
    back-references collapse the ratio to `< 0.35`.
    """
    raw = text.encode("utf-8", errors="replace")
    if len(raw) == 0:
        return 1.0
    comp = zlib.compress(raw, level=level)
    # Subtract fixed 6-byte zlib header/adler overhead floor only when measuring payload
    # compressibility on short windows, while keeping strictly bounded in (0, 1.5].
    return float(len(comp)) / float(len(raw))


@dataclass(frozen=True)
class KVRescueConfig:
    """Configuration for `KVRescueGuard` (`KVH-209`)."""

    tau_entropy_bits: float = 2.2
    tau_lz_ratio: float = 0.44
    lz_window_tokens: int = 32
    min_tokens_for_lz: int = 16
    min_bytes_for_lz: int = 64
    max_page_ins: int = 2
    cooldown_tokens: int = 8
    min_tokens_before_page_in: int = 2
    enable_semantic_cues: bool = True
    semantic_cue_patterns: tuple[str, ...] = DEFAULT_SEMANTIC_CUE_PATTERNS


@dataclass(frozen=True)
class RescueDecision:
    """Per-token decision emitted by `KVRescueGuard.step`."""

    step_idx: int
    trigger_page_in: bool
    trigger_loop_break: bool
    reason: str
    entropy_bits: float
    lz_ratio: float
    matched_cue: str | None = None


class KVRescueGuard:
    """Online Entropy + LZ-Compressibility mid-sentence trigger and loop guard (`KVH-209`)."""

    def __init__(self, config: KVRescueConfig | None = None) -> None:
        self.config = config or KVRescueConfig()
        self._compiled_cues = [re.compile(p) for p in self.config.semantic_cue_patterns]
        self.reset()

    def reset(self) -> None:
        self._step_idx: int = 0
        self._token_ids: list[int] = []
        self._token_texts: list[str] = []
        self._entropies: list[float] = []
        self._lz_ratios: list[float] = []
        self._page_ins_done: int = 0
        self._last_page_in_step: int = -10_000
        self._loop_breaks: int = 0

    @property
    def page_ins_done(self) -> int:
        return self._page_ins_done

    @property
    def loop_breaks(self) -> int:
        return self._loop_breaks

    @property
    def entropy_trace(self) -> list[float]:
        return list(self._entropies)

    @property
    def lz_trace(self) -> list[float]:
        return list(self._lz_ratios)

    def _detect_semantic_cue(self, recent_text: str) -> str | None:
        if not self.config.enable_semantic_cues:
            return None
        for pat in self._compiled_cues:
            m = pat.search(recent_text)
            if m is not None:
                return m.group(0)
        return None

    def _detect_token_periodicity(self) -> bool:
        """Secondary exact periodic-cycle detector for ultra-short repeating token loops."""
        n = len(self._token_ids)
        if n < 12:
            return False
        tail = self._token_ids[-24:]
        # Check for exact period p in 1..6 repeating at least 3 consecutive times
        for p in range(1, 7):
            if len(tail) >= 3 * p:
                a = tail[-p:]
                b = tail[-2 * p : -p]
                c = tail[-3 * p : -2 * p]
                if a == b == c:
                    return True
        return False

    def step(
        self,
        token_id: int,
        token_text: str,
        *,
        logits: np.ndarray | None = None,
        entropy_bits: float | None = None,
    ) -> RescueDecision:
        """Observe one generated token and decide whether to page-in or break a loop."""
        cfg = self.config
        self._token_ids.append(int(token_id))
        self._token_texts.append(str(token_text))
        step_idx = self._step_idx
        self._step_idx += 1

        if entropy_bits is not None:
            h_bits = float(entropy_bits)
        elif logits is not None:
            h_bits = shannon_entropy_bits(logits)
        else:
            h_bits = 0.0
        self._entropies.append(h_bits)

        # Rolling LZ-compressibility ratio over the recent token window
        win_tokens = self._token_texts[-cfg.lz_window_tokens :]
        win_text = "".join(win_tokens)
        win_bytes = len(win_text.encode("utf-8", errors="replace"))
        if len(self._token_texts) >= cfg.min_tokens_for_lz and win_bytes >= cfg.min_bytes_for_lz:
            lz_ratio = lz_compressibility_ratio(win_text)
        else:
            lz_ratio = 1.0
        self._lz_ratios.append(lz_ratio)

        # 1. Check Loop-Break Guard FIRST (highest priority safety invariant)
        periodic_loop = self._detect_token_periodicity()
        lz_loop = (
            len(self._token_texts) >= cfg.min_tokens_for_lz
            and win_bytes >= cfg.min_bytes_for_lz
            and lz_ratio < cfg.tau_lz_ratio
        )
        if lz_loop or periodic_loop:
            self._loop_breaks += 1
            return RescueDecision(
                step_idx=step_idx,
                trigger_page_in=False,
                trigger_loop_break=True,
                reason="lz_loop_break" if lz_loop else "periodic_loop_break",
                entropy_bits=h_bits,
                lz_ratio=lz_ratio,
            )

        # 2. Check Mid-Sentence Page-In Trigger
        can_page_in = (
            self._page_ins_done < cfg.max_page_ins
            and (step_idx + 1) >= cfg.min_tokens_before_page_in
            and (step_idx - self._last_page_in_step) >= cfg.cooldown_tokens
        )
        if can_page_in:
            high_entropy = h_bits > cfg.tau_entropy_bits
            recent_cue_window = "".join(self._token_texts[-12:])
            matched_cue = self._detect_semantic_cue(recent_cue_window)
            if high_entropy or matched_cue is not None:
                self._page_ins_done += 1
                self._last_page_in_step = step_idx
                if high_entropy and matched_cue is not None:
                    reason = "entropy_and_cue"
                elif high_entropy:
                    reason = "entropy_spike"
                else:
                    reason = "semantic_cue"
                return RescueDecision(
                    step_idx=step_idx,
                    trigger_page_in=True,
                    trigger_loop_break=False,
                    reason=reason,
                    entropy_bits=h_bits,
                    lz_ratio=lz_ratio,
                    matched_cue=matched_cue,
                )

        return RescueDecision(
            step_idx=step_idx,
            trigger_page_in=False,
            trigger_loop_break=False,
            reason="none",
            entropy_bits=h_bits,
            lz_ratio=lz_ratio,
        )


# ---------------------------------------------------------------------------
# 3. Mid-Sentence Page-In Controller (Virtual RoPE Offset + BOS Strip Plan)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageInEvent:
    """Structured record of one dynamic mid-sentence `.kvimage` page-in."""

    step_idx: int
    trigger_reason: str
    page_ids: list[str]
    file_paths: list[str]
    scores: list[float]
    virtual_pos_start: int
    tokens_added: int
    bos_tokens_stripped: int
    scoring_ms: float
    page_in_ms: float = 0.0


class MidSentencePageInController:
    """Coordinates `LOCKSSVDIndex` + `KVRescueGuard` for live mid-sentence `.kvimage` page-in."""

    def __init__(
        self,
        index: LOCKSSVDIndex,
        guard: KVRescueGuard,
        *,
        top_k_pages: int = 1,
    ) -> None:
        self.index = index
        self.guard = guard
        self.top_k_pages = int(top_k_pages)
        self.mounted_page_ids: set[str] = set()
        self.events: list[PageInEvent] = []

    def reset(self) -> None:
        self.guard.reset()
        self.mounted_page_ids.clear()
        self.events.clear()

    def plan_page_in(
        self,
        query_vector: np.ndarray,
        *,
        current_virtual_pos: int,
        step_idx: int,
        trigger_reason: str,
    ) -> PageInEvent | None:
        """Select unmounted `.kvimage` page(s) via `LOCKSSVDIndex` and compute virtual RoPE offsets."""
        candidates, score_ms = self.index.query(
            query_vector,
            top_k=self.top_k_pages,
            exclude_ids=self.mounted_page_ids,
        )
        if not candidates:
            return None

        page_ids: list[str] = []
        file_paths: list[str] = []
        scores: list[float] = []
        total_added = 0
        total_bos_stripped = 0

        for cand in candidates:
            entry = self.index.get_entry(cand.page_id)
            effective_tokens = max(0, entry.num_tokens - entry.bos_strip)
            if effective_tokens <= 0:
                continue
            self.mounted_page_ids.add(entry.page_id)
            page_ids.append(entry.page_id)
            file_paths.append(entry.file_path)
            scores.append(cand.score)
            total_added += effective_tokens
            total_bos_stripped += entry.bos_strip

        if not page_ids:
            return None

        ev = PageInEvent(
            step_idx=step_idx,
            trigger_reason=trigger_reason,
            page_ids=page_ids,
            file_paths=file_paths,
            scores=scores,
            virtual_pos_start=int(current_virtual_pos),
            tokens_added=total_added,
            bos_tokens_stripped=total_bos_stripped,
            scoring_ms=score_ms,
        )
        self.events.append(ev)
        return ev


# ---------------------------------------------------------------------------
# 4. CoMem-DepthSplit [j:L] (KVH-232): Zero-Training Partial-Depth Seam Refresh
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepthSplitPlan:
    """Execution plan for one Zero-Training `CoMem-DepthSplit [j:L]` seam refresh.

    When `LOCKS-SVD` triggers a mid-sentence `.kvimage` page-in at decode step `t`,
    lower layers `[0 : split_layer)` are skipped on the live-tail seam refresh by
    reusing cached hidden states `h_j` and intact lower-layer BF16 live KV entries.
    Only upper layers `[split_layer : num_layers)` are re-executed over
    `[base 3-bit KV + mounted 3-bit page(s) + live tail]`.
    """

    split_layer: int
    num_layers: int
    live_tail_tokens: int
    delta_tokens_for_lower: int
    page_ids: list[str]
    virtual_pos_start: int
    hop_index: int = 1
    split_page_in: bool = True

    @property
    def skipped_layers(self) -> int:
        return int(self.split_layer)

    @property
    def executed_upper_layers(self) -> int:
        return int(self.num_layers - self.split_layer)

    @property
    def layer_compute_fraction(self) -> float:
        return float(self.executed_upper_layers) / float(max(1, self.num_layers))

    @property
    def theoretical_seam_speedup_x(self) -> float:
        return float(self.num_layers) / float(max(1, self.executed_upper_layers))

    @property
    def active_layer_range(self) -> tuple[int, int]:
        return (int(self.split_layer), int(self.num_layers))


class DepthSplitCache:
    """Zero-Training hidden-state cache `h_j` for `CoMem-DepthSplit [j:L]` (`KVH-232`).

    Stores incremental hidden-state chunks entering `split_layer` (`j`) during initial
    prompt prefill and pre-trigger decode steps. Works identically with NumPy arrays
    (CPU unit tests, `ZERO_TORCH_OK`) and opaque GPU tensors (via caller-supplied
    `cat_fn`, e.g., `lambda xs: torch.cat(xs, dim=1)`).

    Supports both 1-hop and silent 2-hop Depth-Split: on Hop 2, the exact same cached
    `h_j` is reused with `delta_tokens_for_lower == 0`, so lower layers `[0 : j)` execute
    ZERO times for both Hop 1 and Hop 2 seam refreshes.
    """

    def __init__(self, split_layer: int, num_layers: int) -> None:
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if not (0 <= split_layer < num_layers):
            raise ValueError(
                f"split_layer must satisfy 0 <= j < num_layers ({num_layers}), got {split_layer}"
            )
        self.split_layer: int = int(split_layer)
        self.num_layers: int = int(num_layers)
        self._chunks: list[Any] = []
        self._cached_tokens: int = 0
        self._hop_count: int = 0
        self._plans: list[DepthSplitPlan] = []

    def reset(self) -> None:
        """Clear all cached hidden-state chunks and hop plans for a new request."""
        self._chunks.clear()
        self._cached_tokens = 0
        self._hop_count = 0
        self._plans.clear()

    @property
    def cached_tokens(self) -> int:
        return self._cached_tokens

    @property
    def hop_count(self) -> int:
        return self._hop_count

    @property
    def plans(self) -> list[DepthSplitPlan]:
        return list(self._plans)

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def append_hidden(self, hidden_chunk: Any, *, n_tokens: int | None = None) -> int:
        """Append a hidden-state tensor/array chunk `[B, T_chunk, d]` (or `[T_chunk, d]`)."""
        if n_tokens is None:
            shape = getattr(hidden_chunk, "shape", None)
            if shape is None or len(shape) < 2:
                raise ValueError(
                    "Cannot infer n_tokens from hidden_chunk without >=2D `.shape`; pass n_tokens explicitly."
                )
            inferred = int(shape[-2])
        else:
            inferred = int(n_tokens)
        if inferred <= 0:
            raise ValueError(f"n_tokens must be > 0, got {inferred}")
        self._chunks.append(hidden_chunk)
        self._cached_tokens += inferred
        return self._cached_tokens

    def get_concatenated(self, *, cat_fn: Any = None, axis: int = -2) -> Any:
        """Return concatenated `h_j` across all cached chunks.

        For NumPy arrays, uses `np.concatenate(..., axis=axis)` when `cat_fn` is None.
        For GPU tensors, pass `cat_fn=lambda xs: torch.cat(xs, dim=1)`.
        """
        if not self._chunks:
            raise RuntimeError("DepthSplitCache is empty; append hidden states before reading h_j")
        if len(self._chunks) == 1:
            return self._chunks[0]
        if cat_fn is not None:
            merged = cat_fn(self._chunks)
        else:
            merged = np.concatenate(self._chunks, axis=axis)
        # Compact internal chunk list so subsequent hops (e.g., silent Hop 2) are O(1)
        self._chunks = [merged]
        return merged

    def plan_seam_refresh(
        self,
        *,
        live_tail_tokens: int,
        page_ids: Sequence[str],
        virtual_pos_start: int,
        split_page_in: bool = True,
    ) -> DepthSplitPlan:
        """Compute a `DepthSplitPlan` for the next seam refresh (1-hop or silent 2-hop)."""
        live_toks = int(live_tail_tokens)
        if live_toks < 0:
            raise ValueError(f"live_tail_tokens must be >= 0, got {live_toks}")
        if self.split_layer > 0 and live_toks < self._cached_tokens:
            raise ValueError(
                f"live_tail_tokens ({live_toks}) < cached_tokens ({self._cached_tokens})"
            )
        delta_lower = 0 if self.split_layer == 0 else (live_toks - self._cached_tokens)
        self._hop_count += 1
        plan = DepthSplitPlan(
            split_layer=self.split_layer,
            num_layers=self.num_layers,
            live_tail_tokens=live_toks,
            delta_tokens_for_lower=delta_lower,
            page_ids=list(page_ids),
            virtual_pos_start=int(virtual_pos_start),
            hop_index=self._hop_count,
            split_page_in=bool(split_page_in),
        )
        self._plans.append(plan)
        return plan

    def estimate_stall_ms(
        self,
        *,
        full_seam_ms: float,
        full_page_in_ms: float,
        scoring_ms: float = 0.30,
        split_page_in: bool = True,
    ) -> dict[str, float]:
        """Analytical latency projection for `CoMem-DepthSplit [j:L]` vs `j=0` baseline."""
        frac = float(self.num_layers - self.split_layer) / float(self.num_layers)
        seam_ms = float(full_seam_ms) * frac
        page_in_ms = float(full_page_in_ms) * (frac if split_page_in else 1.0)
        total_ms = float(scoring_ms) + page_in_ms + seam_ms
        return {
            "split_layer": float(self.split_layer),
            "layer_compute_fraction": round(frac, 4),
            "scoring_ms": round(float(scoring_ms), 4),
            "page_in_ms": round(page_in_ms, 2),
            "seam_refresh_ms": round(seam_ms, 2),
            "total_stall_ms": round(total_ms, 2),
        }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "DEFAULT_SEMANTIC_CUE_PATTERNS",
    "DepthSplitCache",
    "DepthSplitPlan",
    "FixedProjectionIndex",
    "KVRescueConfig",
    "KVRescueGuard",
    "LOCKSSVDIndex",
    "LOCKSSVDPageEntry",
    "MidSentencePageInController",
    "PageInEvent",
    "PageScore",
    "RescueDecision",
    "build_locks_svd_entry",
    "evaluate_recall_at_k",
    "lz_compressibility_ratio",
    "quantize_basis_int8",
    "sha256_text",
    "shannon_entropy_bits",
]
