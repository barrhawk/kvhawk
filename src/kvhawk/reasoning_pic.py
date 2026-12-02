"""KVHawk v0.8.3 — ReasoningPIC Zero-Copy Repair & RelaxKV Sparse Anchor Controller (`KVH-116`, `KVH-134`).

Implements:
  - **Module A (ReasoningPIC, arXiv:2611.41720v1):**
    * Step 2: Online top-20% query-attended + mandatory `K_head=8` chunk-head pinning
      (`|S| / N_C <= 0.20`, strictly inside the `<= 0.25` anti-cheating invariant).
    * Step 3: Per-chunk mean-shift bias tensors:
        `chunk_k_bias[m, l, h] = 0.5 * delta_k_mean[m, l, h]`
        `chunk_v_bias[m, l, h] = 1.0 * delta_v_mean[m, l, h]`
      applied zero-copy via attention linearity (scalar logit offset `delta_l[t, m]` +
      epilogue untouched softmax mass `m_mass[t, m] * chunk_v_bias[m]`), cleanly decoupling
      `0.5x ΔK` vs `1.0x ΔV` even on Gemma-4 single-buffer `K == V` layers without mutating
      any 3-bit base page in HBM.
  - **Module C (RelaxKV, arXiv:2609.33503v1):**
    * Sparse anchor union `U = U_{l=1..L} A_l`, active layer closure `R_l = {i in U : h_i >= l}`,
      and sparse causal context `C_l(p) = Prefix(P) U (U ∩ {j <= p})` preserving exact global
      RoPE position IDs `p` and `j` (cutting seam attention FLOPs from `O(rho * N_C^2)` to
      `O(rho^2 * N_C^2)`).

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Pure Python stdlib + NumPy ONLY. NEVER imports `torch`, `triton`, or `transformers`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

REASONING_PIC_SCHEMA: str = "kvhawk.reasoning_pic/v1"
HARD_MAX_RECOMPUTE_FRACTION: float = 0.25
DEFAULT_RECOMPUTE_RATIO: float = 0.20
DEFAULT_CHUNK_HEAD_PIN: int = 8
DEFAULT_K_SHIFT_SCALE: float = 0.5
DEFAULT_V_SHIFT_SCALE: float = 1.0
DEFAULT_GEMMA4_26B_GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29)


@dataclass(frozen=True)
class ReasoningPICConfig:
    """Configuration for ReasoningPIC 3-step zero-copy repair & RelaxKV seam context."""

    recompute_ratio: float = DEFAULT_RECOMPUTE_RATIO
    chunk_head_pin: int = DEFAULT_CHUNK_HEAD_PIN
    k_shift_scale: float = DEFAULT_K_SHIFT_SCALE
    v_shift_scale: float = DEFAULT_V_SHIFT_SCALE
    relax_kv_sparse_union: bool = True
    relax_kv_min_context: int = 4096
    probe_layers: tuple[int, ...] = DEFAULT_GEMMA4_26B_GLOBAL_LAYERS

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.recompute_ratio) <= HARD_MAX_RECOMPUTE_FRACTION):
            raise ValueError(
                f"recompute_ratio={self.recompute_ratio} violates hard anti-cheating cap "
                f"[0.0, {HARD_MAX_RECOMPUTE_FRACTION}]"
            )
        if int(self.chunk_head_pin) < 0:
            raise ValueError(f"chunk_head_pin must be >= 0, got {self.chunk_head_pin}")


@dataclass(frozen=True)
class ChunkSpan:
    """Contiguous chunk span `[start, end)` inside the spliced context (0-based chunk-body coords)."""

    chunk_id: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, int(self.end) - int(self.start))


@dataclass(frozen=True)
class ReasoningPICSelection:
    """Result of Step 2: mandatory chunk-head pinning + top-K suffix-query selection."""

    n_chunks: int
    total_chunk_tokens: int
    budget_tokens: int
    pinned_head_indices: np.ndarray  # int64 sorted
    query_selected_indices: np.ndarray  # int64 sorted
    selected_indices: np.ndarray  # int64 sorted union S
    recomputed_mask: np.ndarray  # bool[total_chunk_tokens]
    untouched_mask: np.ndarray  # bool[total_chunk_tokens]
    token_chunk_ids: np.ndarray  # int32[total_chunk_tokens]
    per_chunk_selected: tuple[np.ndarray, ...]  # tuple of int64 arrays S_m

    @property
    def recompute_fraction(self) -> float:
        if self.total_chunk_tokens <= 0:
            return 0.0
        return float(len(self.selected_indices)) / float(self.total_chunk_tokens)


@dataclass(frozen=True)
class ChunkBiasTensors:
    """Tiny FP16 per-chunk mean-shift bias tensors for zero-copy Triton SRAM fusion."""

    chunk_k_bias: np.ndarray  # float16[M, L, H_kv, D]  (= 0.5 * delta_k_mean)
    chunk_v_bias: np.ndarray  # float16[M, L, H_kv, D]  (= 1.0 * delta_v_mean)
    per_chunk_counts: np.ndarray  # int32[M]  (|S_m|)
    k_shift_scale: float
    v_shift_scale: float

    @property
    def total_bytes(self) -> int:
        return int(self.chunk_k_bias.nbytes + self.chunk_v_bias.nbytes)

    @property
    def total_mib(self) -> float:
        return float(self.total_bytes) / (1024.0 * 1024.0)


@dataclass(frozen=True)
class RelaxKVPlan:
    """Module C (arXiv:2609.33503v1): Sparse causal anchor union plan preserving global RoPE IDs."""

    prefix_len: int
    total_len: int
    n_layers: int
    anchor_union_global: np.ndarray  # int64 sorted global positions U
    max_active_layer: np.ndarray  # int32[len(U)] -> h_i = max{l : i in A_l}
    active_by_layer: tuple[np.ndarray, ...]  # per-layer sorted global positions R_l
    context_union_global: np.ndarray  # int64 sorted Prefix(P) U U (exact global RoPE positions!)
    anchor_fraction: float
    theoretical_flop_speedup: float

    def causal_context_for_position(self, layer_idx: int, pos_global: int) -> np.ndarray:
        """Return exact global RoPE position IDs `C_l(p) = Prefix(P) U (U ∩ {j <= p})`."""
        if not (0 <= int(layer_idx) < self.n_layers):
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {self.n_layers})")
        p = int(pos_global)
        ctx = self.context_union_global
        return ctx[ctx <= p]


def select_recompute_tokens(
    chunk_spans: Sequence[ChunkSpan],
    suffix_attn_scores: np.ndarray,
    config: ReasoningPICConfig | None = None,
) -> ReasoningPICSelection:
    """Step 2 of ReasoningPIC: mandatory `K_head=8` non-initial chunk pinning + top-K suffix scoring.

    Guarantees `|S| / N_C <= config.recompute_ratio <= 0.25`.
    """
    cfg = config or ReasoningPICConfig()
    scores = np.asarray(suffix_attn_scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError(f"suffix_attn_scores must be 1D (N_C,), got shape {scores.shape}")
    n_total = int(scores.shape[0])
    n_chunks = len(chunk_spans)

    token_chunk_ids = np.full((n_total,), -1, dtype=np.int32)
    for sp in chunk_spans:
        s = max(0, int(sp.start))
        e = min(n_total, int(sp.end))
        if e > s:
            token_chunk_ids[s:e] = int(sp.chunk_id)

    budget = int(math.floor(float(cfg.recompute_ratio) * float(n_total)))
    budget = min(n_total, max(0, budget))

    # 1. Mandatory chunk-head pinning (K_head = 8) on every non-initial chunk (m >= 1)
    pinned_list: list[int] = []
    if cfg.chunk_head_pin > 0 and budget > 0:
        for idx_m, sp in enumerate(chunk_spans):
            if idx_m == 0:
                continue
            s = max(0, int(sp.start))
            e = min(n_total, int(sp.end))
            take = min(int(cfg.chunk_head_pin), max(0, e - s))
            for pos in range(s, s + take):
                pinned_list.append(pos)

    # If pinned heads exceed budget (tiny context with many chunks), respect hard budget cap
    pinned_unique = sorted(set(pinned_list))
    if len(pinned_unique) > budget:
        pinned_unique = pinned_unique[:budget]
    pinned_arr = np.asarray(pinned_unique, dtype=np.int64)

    pinned_mask = np.zeros((n_total,), dtype=bool)
    if len(pinned_arr) > 0:
        pinned_mask[pinned_arr] = True

    # 2. Fill remaining budget with highest suffix-query attention scores u_i
    rem = max(0, budget - len(pinned_arr))
    if rem > 0:
        cand_scores = np.where(pinned_mask, -np.inf, scores)
        order = np.argsort(-cand_scores, kind="mergesort")
        q_sel = np.sort(order[:rem]).astype(np.int64)
    else:
        q_sel = np.empty((0,), dtype=np.int64)

    recomputed_mask = pinned_mask.copy()
    if len(q_sel) > 0:
        recomputed_mask[q_sel] = True

    selected_indices = np.flatnonzero(recomputed_mask).astype(np.int64)
    untouched_mask = ~recomputed_mask

    per_chunk_sel: list[np.ndarray] = []
    for sp in chunk_spans:
        s = max(0, int(sp.start))
        e = min(n_total, int(sp.end))
        if e > s:
            m_sel = selected_indices[(selected_indices >= s) & (selected_indices < e)]
        else:
            m_sel = np.empty((0,), dtype=np.int64)
        per_chunk_sel.append(m_sel)

    sel = ReasoningPICSelection(
        n_chunks=n_chunks,
        total_chunk_tokens=n_total,
        budget_tokens=budget,
        pinned_head_indices=pinned_arr,
        query_selected_indices=q_sel,
        selected_indices=selected_indices,
        recomputed_mask=recomputed_mask,
        untouched_mask=untouched_mask,
        token_chunk_ids=token_chunk_ids,
        per_chunk_selected=tuple(per_chunk_sel),
    )
    assert sel.recompute_fraction <= HARD_MAX_RECOMPUTE_FRACTION + 1e-12, (
        f"ReasoningPIC recompute fraction {sel.recompute_fraction:.4f} exceeded {HARD_MAX_RECOMPUTE_FRACTION}"
    )
    return sel


def compute_chunk_mean_shifts(
    k_recomp: np.ndarray,
    k_offline: np.ndarray,
    v_recomp: np.ndarray,
    v_offline: np.ndarray,
    selection: ReasoningPICSelection,
    config: ReasoningPICConfig | None = None,
    *,
    dtype: Any = np.float16,
) -> ChunkBiasTensors:
    """Step 3 of ReasoningPIC: compute per-chunk `0.5x ΔK_mean` and `1.0x ΔV_mean` bias tensors.

    Args:
        k_recomp, k_offline, v_recomp, v_offline:
            Arrays of shape `(L, H_kv, N_C, D)` (or `(L, H_kv, |S|, D)` when aligned with
            `selection.selected_indices` — both full-length and compact-S shapes are supported!).
        selection: `ReasoningPICSelection` from Step 2.
        config: `ReasoningPICConfig` (default `k_shift_scale=0.5`, `v_shift_scale=1.0`).
        dtype: Output bias dtype (default `np.float16`, `< 4 MiB` for `M=16, L=30, H_kv=4, D=512`).
    """
    cfg = config or ReasoningPICConfig()
    kr = np.asarray(k_recomp, dtype=np.float32)
    ko = np.asarray(k_offline, dtype=np.float32)
    vr = np.asarray(v_recomp, dtype=np.float32)
    vo = np.asarray(v_offline, dtype=np.float32)
    if kr.ndim != 4 or ko.shape != kr.shape or vr.shape != kr.shape or vo.shape != kr.shape:
        raise ValueError(
            f"KV tensors must share 4D shape (L, H_kv, T, D); got {kr.shape}, {ko.shape}, {vr.shape}, {vo.shape}"
        )

    n_layers, n_kv_heads, t_len, head_dim = kr.shape
    m_chunks = selection.n_chunks
    k_bias = np.zeros((m_chunks, n_layers, n_kv_heads, head_dim), dtype=np.float32)
    v_bias = np.zeros((m_chunks, n_layers, n_kv_heads, head_dim), dtype=np.float32)
    counts = np.zeros((m_chunks,), dtype=np.int32)

    compact_mode = (t_len == len(selection.selected_indices)) and (t_len != selection.total_chunk_tokens)
    pos_to_compact: dict[int, int] | None = None
    if compact_mode:
        pos_to_compact = {int(pos): idx for idx, pos in enumerate(selection.selected_indices)}
    elif t_len != selection.total_chunk_tokens:
        raise ValueError(
            f"KV length {t_len} matches neither total_chunk_tokens={selection.total_chunk_tokens} "
            f"nor |S|={len(selection.selected_indices)}"
        )

    for m in range(m_chunks):
        s_m = selection.per_chunk_selected[m]
        cnt = len(s_m)
        counts[m] = cnt
        if cnt == 0:
            continue
        if compact_mode:
            assert pos_to_compact is not None
            idx = np.asarray([pos_to_compact[int(p)] for p in s_m], dtype=np.int64)
        else:
            idx = s_m
        dk = np.mean(kr[:, :, idx, :] - ko[:, :, idx, :], axis=2)  # (L, H_kv, D)
        dv = np.mean(vr[:, :, idx, :] - vo[:, :, idx, :], axis=2)  # (L, H_kv, D)
        k_bias[m] = float(cfg.k_shift_scale) * dk
        v_bias[m] = float(cfg.v_shift_scale) * dv

    return ChunkBiasTensors(
        chunk_k_bias=np.ascontiguousarray(k_bias.astype(dtype)),
        chunk_v_bias=np.ascontiguousarray(v_bias.astype(dtype)),
        per_chunk_counts=counts,
        k_shift_scale=float(cfg.k_shift_scale),
        v_shift_scale=float(cfg.v_shift_scale),
    )


def build_relaxkv_sparse_anchor_plan(
    layer_anchors: Sequence[Sequence[int]] | np.ndarray,
    *,
    prefix_len: int,
    total_len: int,
    n_layers: int | None = None,
) -> RelaxKVPlan:
    """Build RelaxKV sparse anchor union & active layer closure (arXiv:2609.33503v1 §Method).

    Args:
        layer_anchors: Either a list of per-layer global anchor index sequences `[A_0, ..., A_{L-1}]`
            OR a single shared 1D anchor array `S` (broadcast across all `n_layers`).
            All anchor indices are global RoPE positions in `[prefix_len, total_len)`.
        prefix_len: Length of system/header prefix `P` (`[0, prefix_len)`).
        total_len: Total sequence length `|P| + N_C`.
        n_layers: Number of transformer layers (required if `layer_anchors` is a 1D shared set).
    """
    p_len = max(0, int(prefix_len))
    t_len = max(p_len, int(total_len))

    if isinstance(layer_anchors, np.ndarray) and layer_anchors.ndim == 1:
        if n_layers is None or int(n_layers) <= 0:
            raise ValueError("n_layers must be provided and > 0 when passing a shared 1D anchor array")
        L = int(n_layers)
        shared = sorted({int(i) for i in layer_anchors.tolist() if p_len <= int(i) < t_len})
        per_layer_sets = [shared for _ in range(L)]
    else:
        L = len(layer_anchors) if n_layers is None else int(n_layers)
        if L <= 0 or len(layer_anchors) != L:
            raise ValueError(f"Expected {L} per-layer anchor lists, got {len(layer_anchors)}")
        per_layer_sets = [
            sorted({int(i) for i in layer_anchors[l] if p_len <= int(i) < t_len})
            for l in range(L)
        ]

    # U = union_l A_l, h_i = max{l : i in A_l}
    h_map: dict[int, int] = {}
    for l, a_l in enumerate(per_layer_sets):
        for pos in a_l:
            h_map[pos] = l

    u_sorted = np.asarray(sorted(h_map.keys()), dtype=np.int64)
    h_arr = np.asarray([h_map[int(pos)] for pos in u_sorted], dtype=np.int32)

    active_by_layer: list[np.ndarray] = []
    for l in range(L):
        r_l = u_sorted[h_arr >= l]
        active_by_layer.append(r_l.astype(np.int64))

    prefix_pos = np.arange(0, p_len, dtype=np.int64)
    ctx_union = np.concatenate([prefix_pos, u_sorted]) if len(u_sorted) > 0 else prefix_pos

    n_body = max(1, t_len - p_len)
    anchor_frac = float(len(u_sorted)) / float(n_body)

    # Exact seam-attention column comparison: full causal prefix vs C_l(p) = Prefix(P) U (U ∩ {j <= p})
    full_cols = 0.0
    sparse_cols = 0.0
    for l in range(L):
        r_l = active_by_layer[l]
        if len(r_l) == 0:
            continue
        full_cols += float(np.sum(r_l + 1))
        # Position index in ctx_union via searchsorted
        sparse_cols += float(np.sum(np.searchsorted(ctx_union, r_l, side="right")))
    speedup = (full_cols / sparse_cols) if sparse_cols > 0.0 else 1.0

    return RelaxKVPlan(
        prefix_len=p_len,
        total_len=t_len,
        n_layers=L,
        anchor_union_global=u_sorted,
        max_active_layer=h_arr,
        active_by_layer=tuple(active_by_layer),
        context_union_global=ctx_union,
        anchor_fraction=anchor_frac,
        theoretical_flop_speedup=speedup,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Algebraic Reference for Zero-Copy 0.5x ΔK / 1.0x ΔV Fusion
# ---------------------------------------------------------------------------
def zero_copy_biased_attention_numpy(
    q: np.ndarray,
    k_base: np.ndarray,
    v_base: np.ndarray,
    *,
    token_chunk_ids: np.ndarray,
    untouched_mask: np.ndarray,
    chunk_k_bias: np.ndarray,
    chunk_v_bias: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Zero-copy SRAM-linear attention reference (never mutates `k_base` or `v_base`).

    Args:
        q: `(H_q, T_q, D)`
        k_base, v_base: `(H_kv, N, D)` (already containing fresh KV at recomputed slots `S`,
            and untouched base KV at `C_m \\ S_m`).
        token_chunk_ids: `int32[N]` mapping each KV token to its chunk `m in [0, M)` (or `-1`).
        untouched_mask: `bool[N]` (`True` iff token `i in C_m \\ S_m`).
        chunk_k_bias: `(M, H_kv, D)` (`= 0.5 * delta_k_mean`).
        chunk_v_bias: `(M, H_kv, D)` (`= 1.0 * delta_v_mean`).
        scale: Attention scale `1 / sqrt(D)` (or Gemma-4 `1.0`).

    Returns:
        `(H_q, T_q, D)` FP64 output mathematically identical to dense shifted attention.
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k_base, dtype=np.float64)
    v64 = np.asarray(v_base, dtype=np.float64)
    kb64 = np.asarray(chunk_k_bias, dtype=np.float64)
    vb64 = np.asarray(chunk_v_bias, dtype=np.float64)
    cids = np.asarray(token_chunk_ids, dtype=np.int32)
    umask = np.asarray(untouched_mask, dtype=bool)

    h_q, t_q, d = q64.shape
    h_kv, n_kv, _ = k64.shape
    m_chunks = kb64.shape[0]
    n_rep = h_q // h_kv

    out = np.zeros((h_q, t_q, d), dtype=np.float64)
    for hq in range(h_q):
        hkv = hq // n_rep
        # Base raw logits without touching k_base
        logits = (q64[hq] @ k64[hkv].T) * float(scale)  # (T_q, N)

        # Precompute one scalar logit offset per chunk: delta_l[t, m] = dot(q[t], chunk_k_bias[m]) * scale
        delta_l = (q64[hq] @ kb64[:, hkv, :].T) * float(scale)  # (T_q, M)
        for m in range(m_chunks):
            cols = umask & (cids == m)
            if np.any(cols):
                logits[:, cols] += delta_l[:, m : m + 1]

        # Exact softmax
        m_max = np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits - m_max)
        probs /= np.sum(probs, axis=-1, keepdims=True)

        # Base value accumulation + epilogue per-chunk untouched softmax mass * chunk_v_bias[m]
        o_hq = probs @ v64[hkv]  # (T_q, D)
        for m in range(m_chunks):
            cols = umask & (cids == m)
            if np.any(cols):
                m_mass = np.sum(probs[:, cols], axis=-1, keepdims=True)  # (T_q, 1)
                o_hq += m_mass * vb64[m, hkv][None, :]
        out[hq] = o_hq
    return out


def explicit_shifted_attention_numpy(
    q: np.ndarray,
    k_base: np.ndarray,
    v_base: np.ndarray,
    *,
    token_chunk_ids: np.ndarray,
    untouched_mask: np.ndarray,
    chunk_k_bias: np.ndarray,
    chunk_v_bias: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Explicitly materializes shifted `k_hat` and `v_hat` for algebraic equivalence tests."""
    q64 = np.asarray(q, dtype=np.float64)
    k_hat = np.array(k_base, dtype=np.float64, copy=True)
    v_hat = np.array(v_base, dtype=np.float64, copy=True)
    kb64 = np.asarray(chunk_k_bias, dtype=np.float64)
    vb64 = np.asarray(chunk_v_bias, dtype=np.float64)
    cids = np.asarray(token_chunk_ids, dtype=np.int32)
    umask = np.asarray(untouched_mask, dtype=bool)

    h_q, t_q, d = q64.shape
    h_kv = k_hat.shape[0]
    m_chunks = kb64.shape[0]
    n_rep = h_q // h_kv

    for m in range(m_chunks):
        cols = umask & (cids == m)
        if np.any(cols):
            k_hat[:, cols, :] += kb64[m][:, None, :]
            v_hat[:, cols, :] += vb64[m][:, None, :]

    out = np.zeros((h_q, t_q, d), dtype=np.float64)
    for hq in range(h_q):
        hkv = hq // n_rep
        logits = (q64[hq] @ k_hat[hkv].T) * float(scale)
        m_max = np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits - m_max)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out[hq] = probs @ v_hat[hkv]
    return out


__all__ = [
    "DEFAULT_CHUNK_HEAD_PIN",
    "DEFAULT_GEMMA4_26B_GLOBAL_LAYERS",
    "DEFAULT_K_SHIFT_SCALE",
    "DEFAULT_RECOMPUTE_RATIO",
    "DEFAULT_V_SHIFT_SCALE",
    "HARD_MAX_RECOMPUTE_FRACTION",
    "REASONING_PIC_SCHEMA",
    "ChunkBiasTensors",
    "ChunkSpan",
    "ReasoningPICConfig",
    "ReasoningPICSelection",
    "RelaxKVPlan",
    "build_relaxkv_sparse_anchor_plan",
    "compute_chunk_mean_shifts",
    "explicit_shifted_attention_numpy",
    "select_recompute_tokens",
    "zero_copy_biased_attention_numpy",
]
