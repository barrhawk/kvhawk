"""RAVEL-KV Risk Gate: Zero-PyTorch Flat NumPy GBDT Router (`< 95 us` CPU target).

Routes every KV-cache prefix-match request into one of three precision/pruning tiers
based on a 14-feature vector extracted from request metadata + tail query:
  - `risk < 0.18`            -> `THREE_BIT_REDKNOT` (`3BIT + RedKnot`)
  - `0.18 <= risk < 0.42`    -> `MLA_FP16_KPE` (`MLA_3B_FP16KPE`, no local head pruning)
  - `risk >= 0.42`           -> `BF16_FALLBACK` (lossless BF16 fallback)

Zero-PyTorch guarantee:
    Uses Python stdlib + NumPy ONLY. Importing this module NEVER imports `torch`,
    `triton`, `transformers`, `vllm`, or `sglang`.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np

from .connector_wire import ArchEnum, QuantMode

RAVEL_GATE_SCHEMA = "kvhawk.ravel_risk_gate/v084"
RAVEL_FEATURE_DIM = 14
RAVEL_LOW_THRESHOLD = 0.18
RAVEL_HIGH_THRESHOLD = 0.42

# Compiled lightweight regexes evaluated only on bounded tail query window (<= 512 chars)
_RE_HEX = re.compile(r"(?:0x[0-9a-fA-F]{4,}|[0-9a-fA-F]{12,})")
_RE_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_RE_LINENO = re.compile(r"(?:(?:line|L|#L|:)\s*\d{2,6})")
_RE_AST_SYM = re.compile(r"(?:::|->|\bdef\b|\bclass\b|\bfn\b|\bstruct\b|[{}()\[\]])")


class RouteMode(str, Enum):
    THREE_BIT_REDKNOT = "3BIT_REDKNOT"
    MLA_FP16_KPE = "MLA_FP16_KPE"
    BF16_FALLBACK = "BF16_FALLBACK"


@dataclass(frozen=True)
class RavelDecision:
    """Routing decision returned by `RavelKVRiskGate.route(...)`."""

    risk_score: float
    route_mode: RouteMode
    quant_mode: QuantMode
    allow_redknot_pruning: bool
    latency_us: float
    features: tuple[float, ...]


def _shannon_entropy_fast(text: str) -> float:
    """Fast character Shannon entropy in bits/char (C-speed str.count over unique chars)."""
    n = len(text)
    if n <= 1:
        return 0.0
    inv_n = 1.0 / float(n)
    log2 = math.log2
    cnt = text.count
    ent = 0.0
    for ch in set(text):
        p = cnt(ch) * inv_n
        ent -= p * log2(p)
    return ent


def extract_ravel_features(
    *,
    prompt_tokens: int,
    matched_tokens: int,
    tail_query: str = "",
    arch_enum: int = ArchEnum.ERGO_HYBRID,
    historical_fcd: float = 0.05,
    swa_tail_tokens: int = 512,
    swa_win: int = 512,
) -> np.ndarray:
    """Extract the exact 14-feature float32 vector for `RavelKVRiskGate`.

    Features:
      0. `prompt_len_log2`      : `log2(max(prompt_tokens, 1))`
      1. `matched_ratio`        : `matched_tokens / max(prompt_tokens, 1)`
      2. `tail_query_len`       : `min(len(tail_query), 512) / 512.0`
      3. `tail_query_entropy`   : Shannon entropy of tail query (bits/char)
      4. `hex_literal_density`  : fraction of tail query chars inside hex literals
      5. `uuid_density`         : UUID match count scaled per 100 chars
      6. `line_number_density`  : line-number / exact-offset density
      7. `ast_symbol_density`   : AST symbol / delimiter density
      8. `arch_ergo_hybrid`     : one-hot `ERGO_HYBRID`
      9. `arch_mla_dsa`         : one-hot `MLA_DSA`
     10. `arch_mla_std`         : one-hot `MLA_STD`
     11. `arch_gqa_hybrid`      : one-hot `GQA_HYBRID`
     12. `historical_fcd_ema`   : tenant/arch historical FCD
     13. `swa_tail_coverage`    : `min(swa_tail_tokens / max(swa_win, 1), 1.0)`
    """
    p_tok = max(int(prompt_tokens), 1)
    m_ratio = max(0.0, min(1.0, float(matched_tokens) / float(p_tok)))
    tail = tail_query[-512:] if len(tail_query) > 512 else tail_query
    t_len = len(tail)
    inv_t = 1.0 / float(max(t_len, 1))

    if t_len > 0:
        ent = _shannon_entropy_fast(tail)
        hex_chars = sum(m.end() - m.start() for m in _RE_HEX.finditer(tail))
        hex_dens = min(1.0, hex_chars * inv_t)
        uuid_cnt = len(_RE_UUID.findall(tail))
        uuid_dens = min(1.0, uuid_cnt * 36.0 * inv_t)
        line_cnt = len(_RE_LINENO.findall(tail))
        line_dens = min(1.0, line_cnt * 8.0 * inv_t)
        ast_cnt = len(_RE_AST_SYM.findall(tail))
        ast_dens = min(1.0, ast_cnt * 2.0 * inv_t)
    else:
        ent = 0.0
        hex_dens = 0.0
        uuid_dens = 0.0
        line_dens = 0.0
        ast_dens = 0.0

    arch = int(arch_enum)
    swa_cov = 1.0 if swa_win <= 0 else min(1.0, max(0.0, float(swa_tail_tokens) / float(swa_win)))

    return np.array(
        [
            math.log2(float(p_tok)),
            m_ratio,
            t_len / 512.0,
            ent,
            hex_dens,
            uuid_dens,
            line_dens,
            ast_dens,
            1.0 if arch == ArchEnum.ERGO_HYBRID else 0.0,
            1.0 if arch == ArchEnum.MLA_DSA else 0.0,
            1.0 if arch == ArchEnum.MLA_STD else 0.0,
            1.0 if arch == ArchEnum.GQA_HYBRID else 0.0,
            float(historical_fcd),
            swa_cov,
        ],
        dtype=np.float32,
    )


class RavelKVRiskGate:
    """Flat NumPy GBDT ensemble predicting KV quantization risk in `< 95 us` on CPU.

    Stores `T` depth-2 decision trees in flat contiguous NumPy arrays (no Python
    per-node recursion, no PyTorch, no scikit-learn dependency):
      - `root_feat` `(T,)` int32, `root_thr` `(T,)` float32
      - `left_feat` `(T,)` int32, `left_thr` `(T,)` float32
      - `right_feat` `(T,)` int32, `right_thr` `(T,)` float32
      - `leaves` `(T, 4)` float32  (0=LL, 1=LR, 2=RL, 3=RR)
    """

    def __init__(
        self,
        *,
        low_threshold: float = RAVEL_LOW_THRESHOLD,
        high_threshold: float = RAVEL_HIGH_THRESHOLD,
        base_score: float = 0.06,
    ) -> None:
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.base_score = float(base_score)
        self._init_default_ensemble()

    def _init_default_ensemble(self) -> None:
        """Calibrated 12-tree depth-2 flat GBDT ensemble over the 14 RAVEL features."""
        # Each tuple: (r_feat, r_thr, l_feat, l_thr, ri_feat, ri_thr, (LL, LR, RL, RR))
        trees = [
            # Tree 0: Hex literal needle detector (strong BF16 trigger)
            (4, 0.08, 4, 0.02, 4, 0.18, (0.00, 0.04, 0.28, 0.46)),
            # Tree 1: UUID literal detector (strong BF16 trigger)
            (5, 0.05, 4, 0.06, 5, 0.15, (0.00, 0.10, 0.34, 0.48)),
            # Tree 2: Historical FCD EMA feedback
            (12, 0.25, 12, 0.12, 12, 0.75, (-0.01, 0.04, 0.18, 0.42)),
            # Tree 3: Line-number + AST symbol exact-locator pressure (pushes toward FP16 k_pe)
            (6, 0.06, 7, 0.15, 7, 0.10, (0.00, 0.02, 0.07, 0.12)),
            # Tree 4: Ultra-long MLA context (>= 32K tokens, log2 >= 15) -> FP16 k_pe protection
            (0, 14.5, 10, 0.5, 10, 0.5, (0.00, 0.02, 0.03, 0.12)),
            # Tree 5: MLA_DSA long context -> FP16 k_pe protection
            (9, 0.5, 0, 15.0, 0, 14.0, (0.00, 0.03, 0.04, 0.13)),
            # Tree 6: High tail query entropy + hex interaction (cryptographic/hash needle)
            (3, 4.3, 4, 0.05, 4, 0.05, (0.00, 0.08, 0.02, 0.24)),
            # Tree 7: Missing SWA tail coverage penalty
            (13, 0.5, 8, 0.5, 13, 0.9, (0.04, 0.18, 0.02, 0.00)),
            # Tree 8: Very low matched prefix ratio reduces quantization gain vs risk
            (1, 0.25, 0, 12.0, 1, 0.85, (0.03, 0.06, 0.01, -0.01)),
            # Tree 9: Ergo hybrid with healthy SWA tail & low hex -> safe for 3BIT+RedKnot
            (8, 0.5, 12, 0.30, 4, 0.06, (0.00, 0.05, -0.02, 0.16)),
            # Tree 10: Tail query length + line-number interaction
            (2, 0.4, 6, 0.10, 6, 0.08, (0.00, 0.03, 0.02, 0.07)),
            # Tree 11: Combined hex + historical FCD safety margin
            (4, 0.10, 12, 0.50, 12, 0.20, (0.00, 0.20, 0.16, 0.30)),
        ]
        n = len(trees)
        self.root_feat = np.array([t[0] for t in trees], dtype=np.intp)
        self.root_thr = np.array([t[1] for t in trees], dtype=np.float32)
        self.left_feat = np.array([t[2] for t in trees], dtype=np.intp)
        self.left_thr = np.array([t[3] for t in trees], dtype=np.float32)
        self.right_feat = np.array([t[4] for t in trees], dtype=np.intp)
        self.right_thr = np.array([t[5] for t in trees], dtype=np.float32)
        self.leaves = np.array([t[6] for t in trees], dtype=np.float32)
        self._tree_idx = np.arange(n, dtype=np.intp)
        # Pre-unpacked tuple mirror for single-request ultra-low-latency CPU inference (< 25 us)
        self._trees_fast = tuple(
            (t[0], float(t[1]), t[2], float(t[3]), t[4], float(t[5]), t[6]) for t in trees
        )

    def predict_risk(self, features: np.ndarray | Sequence[float]) -> float:
        """Evaluate all depth-2 trees with zero NumPy per-call dispatch overhead (`~2-4 us`)."""
        f = features
        acc = self.base_score
        for rf, rt, lf, lt, rif, rit, lv in self._trees_fast:
            if f[rf] >= rt:
                acc += lv[3] if f[rif] >= rit else lv[2]
            else:
                acc += lv[1] if f[lf] >= lt else lv[0]
        return 0.0 if acc < 0.0 else (1.0 if acc > 1.0 else acc)

    def predict_risk_batch(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Vectorized flat NumPy GBDT inference over `(B, 14)` feature matrix."""
        x = np.asarray(feature_matrix, dtype=np.float32)
        go_right = x[:, self.root_feat] >= self.root_thr[None, :]
        child_feat = np.where(go_right, self.right_feat[None, :], self.left_feat[None, :])
        child_thr = np.where(go_right, self.right_thr[None, :], self.left_thr[None, :])
        b_idx = np.arange(x.shape[0], dtype=np.intp)[:, None]
        go_child_right = x[b_idx, child_feat] >= child_thr
        leaf_col = (go_right.astype(np.intp) << 1) | go_child_right.astype(np.intp)
        raw = self.base_score + self.leaves[self._tree_idx[None, :], leaf_col].sum(axis=1)
        return np.clip(raw, 0.0, 1.0)

    def route(
        self,
        *,
        prompt_tokens: int,
        matched_tokens: int,
        tail_query: str = "",
        arch_enum: int = ArchEnum.ERGO_HYBRID,
        historical_fcd: float = 0.05,
        swa_tail_tokens: int = 512,
        swa_win: int = 512,
    ) -> RavelDecision:
        """Extract features, evaluate flat NumPy GBDT, and emit routing decision."""
        t0 = time.perf_counter_ns()
        feats = extract_ravel_features(
            prompt_tokens=prompt_tokens,
            matched_tokens=matched_tokens,
            tail_query=tail_query,
            arch_enum=arch_enum,
            historical_fcd=historical_fcd,
            swa_tail_tokens=swa_tail_tokens,
            swa_win=swa_win,
        )
        risk = self.predict_risk(feats)
        arch = int(arch_enum)
        is_mla = arch in (ArchEnum.MLA_DSA, ArchEnum.MLA_STD)

        if risk < self.low_threshold:
            route_mode = RouteMode.THREE_BIT_REDKNOT
            quant_mode = QuantMode.MLA_3B_FULL if is_mla else QuantMode.THREE_BIT_G128
            allow_redknot = True
        elif risk < self.high_threshold:
            route_mode = RouteMode.MLA_FP16_KPE
            quant_mode = QuantMode.MLA_3B_FP16KPE if is_mla else QuantMode.THREE_BIT_G128
            allow_redknot = False
        else:
            route_mode = RouteMode.BF16_FALLBACK
            quant_mode = QuantMode.BF16_FALLBACK
            allow_redknot = False

        dt_us = (time.perf_counter_ns() - t0) / 1_000.0
        return RavelDecision(
            risk_score=risk,
            route_mode=route_mode,
            quant_mode=quant_mode,
            allow_redknot_pruning=allow_redknot,
            latency_us=dt_us,
            features=tuple(float(x) for x in feats),
        )
