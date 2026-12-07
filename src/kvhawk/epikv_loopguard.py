"""KVHawk v2.1.2 — KVH-401 (`EpiKV` Attention-Matrix-Free Epiphany LoopGuard)
+ KVH-405 (Pinned-Prompt Per-Head Staggered Cyclic CoT Thinning).

Solves two failure modes of KV-cache compression on long Chain-of-Thought (CoT)
reasoning traces:
  1. **Prompt Corruption:** Evicting Tier-1 `.kvimage` prompt/repo tokens destroys
     task constraints and causes hallucination. `KVH-405` hard-pins 100% of Tier-1
     prompt tokens across every KV head regardless of CoT budget.
  2. **Reasoning Collapse & Infinite CoT Spirals:** Naive static-score or sliding-
     window CoT eviction drops pivotal intermediate reasoning transitions ("Wait,",
     "Therefore,", key derived equations), causing models to loop endlessly.
     `EpiKV` computes an **attention-matrix-free** epiphany score directly from the
     forward-pass hidden-state shift norm:
         `e_t = ||h_t - h_{t-1}||_2`  (+ optional local `O(D)` query-key relevance)
     requiring ZERO `O(N^2)` attention matrix materialization (fully compatible with
     FlashAttention / SDPA / paged 3-bit KV). Under tight CoT budgets (e.g. `25%`
     retention = `4x` CoT compression), `EpiKVLoopGuard`:
       - Hard-pins 100% of Tier-1 prompt tokens `[0, prompt_len)`.
       - Pins top-epiphany pivot CoT tokens + recent sliding window across all heads.
       - Applies zero-score per-head staggered cyclic thinning (`KVH-405`) to non-pivot
         filler CoT tokens so complementary KV heads preserve broad trajectory coverage.
       - Monitors lexical n-gram repetition AND hidden-state shift stagnation to fire
         a live spiral-loop circuit-breaker before burning `max_new_tokens`.

STRICT ZERO_TORCH_OK:
    Pure NumPy + Python stdlib. Zero PyTorch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

EPIKV_SCHEMA = "kvhawk.epikv_loopguard/v1"


@dataclass
class EpiKVConfig:
    """Configuration for `EpiKVLoopGuard` (`KVH-401` + `KVH-405`)."""

    cot_budget_ratio: float = 0.25          # 25% CoT retention -> 4x CoT compression
    recent_window: int = 32                 # Always keep last W CoT tokens
    pivot_fraction: float = 0.45            # Share of CoT budget reserved for epiphany pivots
    epiphany_z_threshold: float = 1.25      # Adaptive z-score threshold for live pivot flag
    relevance_weight: float = 0.20          # Weight of local O(D) q·k cosine relevance
    num_kv_heads: int = 4                   # Number of KV heads for staggered cyclic thinning
    loop_ngram_size: int = 8                # Lexical n-gram size for spiral detection
    loop_repeat_threshold: int = 3          # Repeated n-gram count to trip circuit-breaker
    loop_cycle_max_period: int = 12         # Max short-cycle token period to detect
    loop_hidden_stagnation_eps: float = 0.045  # Normalized ||h_t - h_{t-1}|| / ||h_t|| floor
    loop_stagnation_window: int = 16        # Consecutive stagnant steps to trip breaker


@dataclass
class EpiphanyStepRecord:
    """Per-CoT-step attention-matrix-free epiphany telemetry."""

    cot_index: int
    token_id: int
    delta_norm: float
    rel_shift: float
    local_relevance: float
    epiphany_score: float
    z_score: float
    is_pivot: bool


@dataclass
class LoopBreakerStatus:
    """Live spiral-loop circuit-breaker status."""

    triggered: bool
    reason: str
    repeat_count: int = 0
    rolling_rel_shift: float = 1.0
    suggested_action: str = "continue"


@dataclass
class RetentionPlan:
    """Per-head retained KV indices separating Tier-1 prompt from Tier-2 CoT `.kvlayer`."""

    prompt_len: int
    cot_len: int
    cot_budget: int
    per_head_indices: dict[int, np.ndarray]
    prompt_indices: np.ndarray
    pivot_cot_positions: np.ndarray         # Absolute positions in [prompt_len, prompt_len+cot_len)
    recent_cot_positions: np.ndarray        # Absolute positions in [prompt_len, prompt_len+cot_len)
    unified_indices: np.ndarray             # Union of retained positions across heads (sorted)
    compression_ratio: float                # cot_len / retained_cot_per_head
    prompt_retention_pct: float = 100.0
    extra: dict[str, float] = field(default_factory=dict)


class EpiKVLoopGuard:
    """Attention-matrix-free Epiphany Pivot Pinner + Pinned-Prompt CoT Thinner + LoopGuard.

    Complexity per decode step:
      - Time:   `O(D)` (single vector subtraction + L2 norm)
      - Memory: `O(1)` per step (`O(N_cot)` scalar history; ZERO `O(N^2)` attention matrix!)
    """

    def __init__(self, config: EpiKVConfig | None = None) -> None:
        self.config = config if config is not None else EpiKVConfig()
        self.reset()

    def reset(self) -> None:
        """Reset all per-sequence streaming CoT state."""
        self._prev_h: np.ndarray | None = None
        self._token_ids: list[int] = []
        self._delta_norms: list[float] = []
        self._rel_shifts: list[float] = []
        self._epiphany_scores: list[float] = []
        self._records: list[EpiphanyStepRecord] = []
        # Welford online mean/M2 for delta_norm
        self._count: int = 0
        self._mean: float = 0.0
        self._m2: float = 0.0

    @property
    def cot_len(self) -> int:
        return len(self._token_ids)

    @property
    def records(self) -> list[EpiphanyStepRecord]:
        return self._records

    @property
    def epiphany_scores(self) -> np.ndarray:
        return np.asarray(self._epiphany_scores, dtype=np.float32)

    # ------------------------------------------------------------------
    # O(D) Attention-Matrix-Free Epiphany Scoring
    # ------------------------------------------------------------------

    def observe_step(
        self,
        token_id: int,
        hidden_state: np.ndarray,
        query_vec: np.ndarray | None = None,
        key_vec: np.ndarray | None = None,
    ) -> EpiphanyStepRecord:
        """Record a single CoT decode step using ONLY forward-pass hidden state `h_t`
        (and optional local `q_t, k_t` vectors — zero `O(N^2)` attention matrix).
        """
        h = np.asarray(hidden_state, dtype=np.float32).reshape(-1)
        h_norm = float(np.linalg.norm(h)) + 1e-8

        if self._prev_h is None:
            # First CoT token: baseline anchor shift
            delta_norm = h_norm * 0.25
        else:
            diff = h - self._prev_h
            delta_norm = float(np.linalg.norm(diff))
        self._prev_h = h.copy()

        rel_shift = delta_norm / h_norm

        # Optional O(D) local query-key cosine relevance (zero N x N matrix!)
        local_rel = 0.0
        if query_vec is not None and key_vec is not None:
            q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            k = np.asarray(key_vec, dtype=np.float32).reshape(-1)
            denom = (float(np.linalg.norm(q)) * float(np.linalg.norm(k))) + 1e-8
            if q.shape == k.shape:
                local_rel = max(0.0, float(np.dot(q, k)) / denom)

        # Online Welford statistics before updating with current sample
        if self._count >= 2:
            var = self._m2 / max(self._count - 1, 1)
            std = math.sqrt(max(var, 1e-12))
            z_score = (delta_norm - self._mean) / std
        else:
            z_score = 0.0

        self._count += 1
        d1 = delta_norm - self._mean
        self._mean += d1 / self._count
        d2 = delta_norm - self._mean
        self._m2 += d1 * d2

        # Combined epiphany score: primarily ||h_t - h_{t-1}||_2 modulated by local q·k
        score = delta_norm * (1.0 + self.config.relevance_weight * local_rel)
        is_pivot = (self._count > 2) and (z_score >= self.config.epiphany_z_threshold)

        rec = EpiphanyStepRecord(
            cot_index=len(self._token_ids),
            token_id=int(token_id),
            delta_norm=delta_norm,
            rel_shift=rel_shift,
            local_relevance=local_rel,
            epiphany_score=score,
            z_score=z_score,
            is_pivot=is_pivot,
        )
        self._token_ids.append(int(token_id))
        self._delta_norms.append(delta_norm)
        self._rel_shifts.append(rel_shift)
        self._epiphany_scores.append(score)
        self._records.append(rec)
        return rec

    # ------------------------------------------------------------------
    # Live Spiral-Loop Detection & Circuit-Breaker
    # ------------------------------------------------------------------

    def check_spiral_loop(self) -> LoopBreakerStatus:
        """Detect infinite CoT repetition spirals via:
          1. Repeated lexical n-grams (`loop_ngram_size` appearing >= `loop_repeat_threshold`).
          2. Short cyclic token period (`p in 1..loop_cycle_max_period` repeating >= 3x).
          3. Hidden-state shift stagnation (`rolling_rel_shift < eps` over window).
        """
        toks = self._token_ids
        n = len(toks)
        cfg = self.config

        # 1. Exact lexical n-gram repetition in trailing window
        ng = cfg.loop_ngram_size
        if n >= ng * cfg.loop_repeat_threshold:
            tail = toks[-min(n, 160):]
            counts: dict[tuple[int, ...], int] = {}
            max_cnt = 0
            for i in range(len(tail) - ng + 1):
                gram = tuple(tail[i : i + ng])
                c = counts.get(gram, 0) + 1
                counts[gram] = c
                if c > max_cnt:
                    max_cnt = c
            if max_cnt >= cfg.loop_repeat_threshold:
                rolling = float(np.mean(self._rel_shifts[-min(n, cfg.loop_stagnation_window):]))
                return LoopBreakerStatus(
                    triggered=True,
                    reason=f"lexical_{ng}gram_repeat_x{max_cnt}",
                    repeat_count=max_cnt,
                    rolling_rel_shift=rolling,
                    suggested_action="inject_final_answer_pivot",
                )

        # 2. Short cyclic period detection (e.g. repeating a 2..12 token phrase 3x consecutively)
        for period in range(1, cfg.loop_cycle_max_period + 1):
            need = period * 3
            if n >= need:
                seg1 = toks[-period:]
                seg2 = toks[-2 * period : -period]
                seg3 = toks[-3 * period : -2 * period]
                if seg1 == seg2 == seg3:
                    rolling = float(np.mean(self._rel_shifts[-min(n, cfg.loop_stagnation_window):]))
                    return LoopBreakerStatus(
                        triggered=True,
                        reason=f"cyclic_period_{period}_x3",
                        repeat_count=3,
                        rolling_rel_shift=rolling,
                        suggested_action="inject_final_answer_pivot",
                    )

        # 3. Hidden-state stagnation detection (attention-matrix-free semantic collapse)
        win = cfg.loop_stagnation_window
        if n >= win + 2:
            recent_shifts = self._rel_shifts[-win:]
            rolling = float(np.mean(recent_shifts))
            if rolling < cfg.loop_hidden_stagnation_eps:
                return LoopBreakerStatus(
                    triggered=True,
                    reason=f"hidden_state_stagnation_{rolling:.4f}",
                    repeat_count=win,
                    rolling_rel_shift=rolling,
                    suggested_action="inject_final_answer_pivot",
                )
            return LoopBreakerStatus(
                triggered=False,
                reason="healthy",
                repeat_count=0,
                rolling_rel_shift=rolling,
                suggested_action="continue",
            )

        rolling = float(np.mean(self._rel_shifts)) if self._rel_shifts else 1.0
        return LoopBreakerStatus(
            triggered=False,
            reason="healthy",
            repeat_count=0,
            rolling_rel_shift=rolling,
            suggested_action="continue",
        )

    # ------------------------------------------------------------------
    # Tier-1 Prompt Hard-Pinning + Epiphany Pivots + KVH-405 Per-Head Thinning
    # ------------------------------------------------------------------

    @staticmethod
    def _staggered_cyclic_sample(
        candidates: np.ndarray,
        k: int,
        head_idx: int,
    ) -> np.ndarray:
        """Zero-score deterministic staggered cyclic selection of `k` items for KV head `head_idx`."""
        m = int(candidates.shape[0])
        if k <= 0 or m == 0:
            return np.empty((0,), dtype=np.int64)
        if k >= m:
            return np.sort(candidates.astype(np.int64))
        # Evenly spaced grid shifted by head_idx so different heads cover complementary tokens
        stride = m / float(k)
        raw = np.floor((np.arange(k, dtype=np.float64) * stride) + (head_idx % max(1, int(math.ceil(stride))))).astype(np.int64)
        raw = raw % m
        uniq = np.unique(raw)
        # If modulo collided (only possible on tiny m), top up deterministically
        if uniq.shape[0] < k:
            mask = np.ones(m, dtype=bool)
            mask[uniq] = False
            extra = np.nonzero(mask)[0][: k - uniq.shape[0]]
            uniq = np.sort(np.concatenate([uniq, extra]))
        return np.sort(candidates[uniq].astype(np.int64))

    def select_retained_indices(
        self,
        prompt_len: int,
        cot_len: int | None = None,
        cot_budget_ratio: float | None = None,
        num_kv_heads: int | None = None,
    ) -> RetentionPlan:
        """Build `EpiKV + KVH-405` per-head retention plan:
          - 100% of Tier-1 prompt `[0, prompt_len)` hard-pinned on EVERY head.
          - Recent window of CoT pinned on EVERY head.
          - Top-epiphany pivot CoT tokens pinned on EVERY head.
          - Remaining CoT budget filled via zero-score per-head staggered cyclic thinning.
        """
        n_cot = self.cot_len if cot_len is None else int(cot_len)
        ratio = self.config.cot_budget_ratio if cot_budget_ratio is None else float(cot_budget_ratio)
        h_kv = self.config.num_kv_heads if num_kv_heads is None else int(num_kv_heads)

        prompt_idx = np.arange(prompt_len, dtype=np.int64)
        if n_cot <= 0:
            per_head = {h: prompt_idx.copy() for h in range(h_kv)}
            return RetentionPlan(
                prompt_len=prompt_len,
                cot_len=0,
                cot_budget=0,
                per_head_indices=per_head,
                prompt_indices=prompt_idx,
                pivot_cot_positions=np.empty((0,), dtype=np.int64),
                recent_cot_positions=np.empty((0,), dtype=np.int64),
                unified_indices=prompt_idx.copy(),
                compression_ratio=1.0,
                prompt_retention_pct=100.0,
            )

        cot_budget = max(1, int(round(n_cot * ratio)))
        cot_budget = min(cot_budget, n_cot)

        if cot_budget >= n_cot:
            all_idx = np.arange(prompt_len + n_cot, dtype=np.int64)
            per_head = {h: all_idx.copy() for h in range(h_kv)}
            return RetentionPlan(
                prompt_len=prompt_len,
                cot_len=n_cot,
                cot_budget=n_cot,
                per_head_indices=per_head,
                prompt_indices=prompt_idx,
                pivot_cot_positions=np.empty((0,), dtype=np.int64),
                recent_cot_positions=np.arange(prompt_len, prompt_len + n_cot, dtype=np.int64),
                unified_indices=all_idx,
                compression_ratio=1.0,
                prompt_retention_pct=100.0,
            )

        # 1. Recent window (always retained)
        w_eff = min(self.config.recent_window, max(1, cot_budget // 2))
        recent_rel = np.arange(n_cot - w_eff, n_cot, dtype=np.int64)
        recent_abs = prompt_len + recent_rel

        # 2. Top-Epiphany Pivot tokens from earlier CoT [0, n_cot - w_eff)
        earlier_len = n_cot - w_eff
        remaining_after_recent = cot_budget - w_eff
        p_target = int(round(cot_budget * self.config.pivot_fraction))
        p_eff = min(earlier_len, remaining_after_recent, max(1, p_target) if remaining_after_recent > 0 else 0)

        scores = self.epiphany_scores[:earlier_len]
        if scores.shape[0] < earlier_len:
            pad = np.zeros(earlier_len - scores.shape[0], dtype=np.float32)
            scores = np.concatenate([scores, pad])

        if p_eff > 0:
            # Stable top-k selection by descending epiphany score
            top_rel = np.argsort(-scores, kind="mergesort")[:p_eff]
            pivot_rel = np.sort(top_rel.astype(np.int64))
        else:
            pivot_rel = np.empty((0,), dtype=np.int64)
        pivot_abs = prompt_len + pivot_rel

        # 3. Non-pivot filler candidates -> per-head staggered cyclic thinning (KVH-405)
        filler_mask = np.ones(earlier_len, dtype=bool)
        if pivot_rel.size > 0:
            filler_mask[pivot_rel] = False
        filler_abs = prompt_len + np.nonzero(filler_mask)[0].astype(np.int64)
        r_eff = max(0, cot_budget - w_eff - p_eff)

        per_head: dict[int, np.ndarray] = {}
        union_set: set[int] = set(prompt_idx.tolist())
        union_set.update(pivot_abs.tolist())
        union_set.update(recent_abs.tolist())

        for h in range(h_kv):
            filler_h = self._staggered_cyclic_sample(filler_abs, r_eff, head_idx=h)
            union_set.update(filler_h.tolist())
            idx_h = np.sort(np.concatenate([prompt_idx, pivot_abs, filler_h, recent_abs]))
            per_head[h] = idx_h

        unified = np.array(sorted(union_set), dtype=np.int64)
        retained_cot_per_head = int(per_head[0].shape[0] - prompt_len)
        return RetentionPlan(
            prompt_len=prompt_len,
            cot_len=n_cot,
            cot_budget=cot_budget,
            per_head_indices=per_head,
            prompt_indices=prompt_idx,
            pivot_cot_positions=pivot_abs,
            recent_cot_positions=recent_abs,
            unified_indices=unified,
            compression_ratio=float(n_cot) / max(float(retained_cot_per_head), 1.0),
            prompt_retention_pct=100.0,
            extra={
                "recent_count": float(w_eff),
                "pivot_count": float(p_eff),
                "filler_per_head_count": float(r_eff),
                "union_cot_coverage_pct": 100.0 * float(unified.shape[0] - prompt_len) / float(n_cot),
            },
        )

    # ------------------------------------------------------------------
    # Ablation Baselines (KVH-405 Random-Only & Naive Static Eviction)
    # ------------------------------------------------------------------

    @classmethod
    def select_kvh405_pinned_prompt_random(
        cls,
        prompt_len: int,
        cot_len: int,
        cot_budget_ratio: float = 0.25,
        recent_window: int = 32,
        num_kv_heads: int = 4,
    ) -> RetentionPlan:
        """`KVH-405` ablation: 100% Pinned-Prompt + Recent Window + Per-Head Staggered
        Cyclic CoT Thinning (NO epiphany pivot pinning).
        """
        prompt_idx = np.arange(prompt_len, dtype=np.int64)
        cot_budget = min(cot_len, max(1, int(round(cot_len * cot_budget_ratio))))
        if cot_budget >= cot_len:
            all_idx = np.arange(prompt_len + cot_len, dtype=np.int64)
            return RetentionPlan(
                prompt_len=prompt_len,
                cot_len=cot_len,
                cot_budget=cot_len,
                per_head_indices={h: all_idx.copy() for h in range(num_kv_heads)},
                prompt_indices=prompt_idx,
                pivot_cot_positions=np.empty((0,), dtype=np.int64),
                recent_cot_positions=np.arange(prompt_len, prompt_len + cot_len, dtype=np.int64),
                unified_indices=all_idx,
                compression_ratio=1.0,
            )

        w_eff = min(recent_window, max(1, cot_budget // 2))
        recent_abs = prompt_len + np.arange(cot_len - w_eff, cot_len, dtype=np.int64)
        earlier_abs = prompt_len + np.arange(0, cot_len - w_eff, dtype=np.int64)
        r_eff = max(0, cot_budget - w_eff)

        per_head: dict[int, np.ndarray] = {}
        union_set: set[int] = set(prompt_idx.tolist()) | set(recent_abs.tolist())
        for h in range(num_kv_heads):
            sampled = cls._staggered_cyclic_sample(earlier_abs, r_eff, head_idx=h)
            union_set.update(sampled.tolist())
            per_head[h] = np.sort(np.concatenate([prompt_idx, sampled, recent_abs]))

        unified = np.array(sorted(union_set), dtype=np.int64)
        return RetentionPlan(
            prompt_len=prompt_len,
            cot_len=cot_len,
            cot_budget=cot_budget,
            per_head_indices=per_head,
            prompt_indices=prompt_idx,
            pivot_cot_positions=np.empty((0,), dtype=np.int64),
            recent_cot_positions=recent_abs,
            unified_indices=unified,
            compression_ratio=float(cot_len) / max(float(cot_budget), 1.0),
        )

    @staticmethod
    def select_naive_static_eviction(
        prompt_len: int,
        cot_len: int,
        static_scores: Sequence[float] | np.ndarray,
        cot_budget_ratio: float = 0.25,
        sink_tokens: int = 4,
    ) -> np.ndarray:
        """Naive static-score CoT eviction baseline (uniform across all heads, keeps
        `sink_tokens` + top static-score CoT tokens without epiphany awareness or
        per-head staggered diversity).
        """
        prompt_idx = np.arange(prompt_len, dtype=np.int64)
        cot_budget = min(cot_len, max(1, int(round(cot_len * cot_budget_ratio))))
        if cot_budget >= cot_len:
            return np.arange(prompt_len + cot_len, dtype=np.int64)

        s_eff = min(sink_tokens, cot_budget)
        sink_rel = np.arange(s_eff, dtype=np.int64)
        rem = cot_budget - s_eff
        scores = np.asarray(static_scores, dtype=np.float32)[:cot_len]
        if scores.shape[0] < cot_len:
            scores = np.pad(scores, (0, cot_len - scores.shape[0]))
        if rem > 0 and s_eff < cot_len:
            cand_scores = scores[s_eff:]
            top_rel = s_eff + np.argsort(-cand_scores, kind="mergesort")[:rem]
            cot_rel = np.sort(np.concatenate([sink_rel, top_rel]))
        else:
            cot_rel = sink_rel
        return np.sort(np.concatenate([prompt_idx, prompt_len + cot_rel]))


__all__ = [
    "EPIKV_SCHEMA",
    "EpiKVConfig",
    "EpiphanyStepRecord",
    "LoopBreakerStatus",
    "RetentionPlan",
    "EpiKVLoopGuard",
]
