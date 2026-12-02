"""KVHawk v0.8.4 — Stage 3: Copied-KV Re-RoPE Splice + ReasoningPIC (`0.5x ΔK / 1.0x ΔV`) + FCD `<= 4.5` Gate.

Implements:
  - `CopiedKVSplicePlan`: computes boundary + salience probe indices
    (`k_p = min(64, max(8, ceil(0.0625 * L)))`, e.g., 32 probes = 6.25% of a 512-tok span
    = 16.0x prefill FLOP cut), unselected row indices, `alpha_k=0.5`, `alpha_v=1.0`,
    and `fcd_threshold=4.5`.
  - `compute_scaled_jsd_100(p_pre, p_post)`: base-2 Jensen-Shannon Divergence scaled to
    `[0.0, 100.0]` (`0.0` identical, `100.0` disjoint), matching `KVH-045`.
  - `splice_copied_kv_with_reasoning_pic(...)`:
      1. Unpacks Pre-RoPE KV span `[i*..j*]` from `.kvimage` and scatters preliminary
         Re-RoPE states into `[P_live, P_live + L)`.
      2. Runs compact boundary + salience probe pass (`k_p` positions).
      3. Applies v0.8.3 ReasoningPIC mean residual shift (`alpha_k=0.5`, `alpha_v=1.0`)
         to unselected rows PRIOR to target-offset RoPE.
      4. Evaluates 1-token post-repair verification at `P_live + L - 1`: commits if
         `FCD <= 4.5`, else cleanly falls back to chunked prefill of the exact copied
         token IDs.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Pure Python stdlib + NumPy at import time. PyTorch is imported lazily only when
  PyTorch tensors are passed into `splice_copied_kv_with_reasoning_pic`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

POINTER_SPLICE_KV_SCHEMA: str = "kvhawk.pointer_splice_kv/v1"

DEFAULT_ALPHA_K: float = 0.5
DEFAULT_ALPHA_V: float = 1.0
DEFAULT_FCD_THRESHOLD: float = 4.5
DEFAULT_PROBE_FRACTION: float = 0.0625  # 1/16 -> 16.0x prefill FLOP cut at L=512
MIN_PROBES: int = 8
MAX_PROBES: int = 64


def compute_probe_count(span_len: int) -> int:
    """Compute compact probe count `k_p = min(64, max(8, ceil(0.0625 * L)))` (clamped to `L`)."""
    l_val = max(1, int(span_len))
    raw = min(MAX_PROBES, max(MIN_PROBES, int(math.ceil(DEFAULT_PROBE_FRACTION * float(l_val)))))
    return min(l_val, raw)


@dataclass(frozen=True)
class CopiedKVSplicePlan:
    """Execution plan for Stage 3 Copied-KV Re-RoPE Splice + ReasoningPIC repair."""

    src_start: int  # inclusive i* in source .kvimage
    src_end: int  # inclusive j* in source .kvimage
    dst_offset: int  # P_live target starting position in live KV cache
    probe_indices: tuple[int, ...]  # sorted relative indices in [0, L)
    unselected_indices: tuple[int, ...]  # sorted relative indices in [0, L) \ probe_indices
    alpha_k: float = DEFAULT_ALPHA_K
    alpha_v: float = DEFAULT_ALPHA_V
    fcd_threshold: float = DEFAULT_FCD_THRESHOLD

    def __post_init__(self) -> None:
        if self.src_start < 0 or self.src_end < self.src_start:
            raise ValueError(f"Invalid source span [{self.src_start}..{self.src_end}]")
        if self.dst_offset < 0:
            raise ValueError(f"dst_offset must be >= 0, got {self.dst_offset}")

    @property
    def span_len(self) -> int:
        return int(self.src_end - self.src_start + 1)

    @property
    def probe_count(self) -> int:
        return len(self.probe_indices)

    @property
    def probe_fraction(self) -> float:
        return float(self.probe_count) / float(max(1, self.span_len))

    @property
    def prefill_flop_cut_x(self) -> float:
        return float(self.span_len) / float(max(1, self.probe_count))

    @property
    def dst_positions(self) -> np.ndarray:
        return np.arange(self.dst_offset, self.dst_offset + self.span_len, dtype=np.int64)

    @property
    def probe_dst_positions(self) -> np.ndarray:
        return np.asarray([self.dst_offset + i for i in self.probe_indices], dtype=np.int64)

    @property
    def verify_dst_position(self) -> int:
        return int(self.dst_offset + self.span_len - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_start": self.src_start,
            "src_end": self.src_end,
            "span_len": self.span_len,
            "dst_offset": self.dst_offset,
            "probe_count": self.probe_count,
            "probe_fraction": round(self.probe_fraction, 6),
            "prefill_flop_cut_x": round(self.prefill_flop_cut_x, 3),
            "alpha_k": self.alpha_k,
            "alpha_v": self.alpha_v,
            "fcd_threshold": self.fcd_threshold,
            "verify_dst_position": self.verify_dst_position,
        }


def build_copied_kv_splice_plan(
    src_start: int,
    src_end: int,
    dst_offset: int,
    *,
    salience_scores: Sequence[float] | np.ndarray | None = None,
    alpha_k: float = DEFAULT_ALPHA_K,
    alpha_v: float = DEFAULT_ALPHA_V,
    fcd_threshold: float = DEFAULT_FCD_THRESHOLD,
) -> CopiedKVSplicePlan:
    """Build a `CopiedKVSplicePlan` with boundary pins + top-salience interior probes."""
    s = int(src_start)
    e = int(src_end)
    if s < 0 or e < s:
        raise ValueError(f"Invalid source span [{s}..{e}]")
    span_len = e - s + 1
    k_p = compute_probe_count(span_len)

    if k_p >= span_len:
        probe_set = set(range(span_len))
    else:
        probe_set: set[int] = set()
        # Pin head & tail boundaries (up to 4 head + 4 tail tokens)
        n_head = min(4, k_p // 2)
        n_tail = min(4, k_p - n_head)
        for i in range(n_head):
            probe_set.add(i)
        for i in range(span_len - n_tail, span_len):
            probe_set.add(i)

        rem = k_p - len(probe_set)
        if rem > 0:
            interior = [i for i in range(span_len) if i not in probe_set]
            if salience_scores is not None and len(salience_scores) == span_len:
                sc = np.asarray(salience_scores, dtype=np.float64)
                interior.sort(key=lambda idx: (-float(sc[idx]), idx))
                for idx in interior[:rem]:
                    probe_set.add(int(idx))
            else:
                # Evenly spaced interior probes
                lin = np.linspace(0, len(interior) - 1, num=rem)
                for pos in lin:
                    probe_set.add(int(interior[int(round(float(pos)))]))
                # Top up deterministically if rounding collided
                for idx in interior:
                    if len(probe_set) >= k_p:
                        break
                    probe_set.add(int(idx))

    probe_sorted = tuple(sorted(probe_set))
    unselected_sorted = tuple(i for i in range(span_len) if i not in probe_set)
    return CopiedKVSplicePlan(
        src_start=s,
        src_end=e,
        dst_offset=int(dst_offset),
        probe_indices=probe_sorted,
        unselected_indices=unselected_sorted,
        alpha_k=float(alpha_k),
        alpha_v=float(alpha_v),
        fcd_threshold=float(fcd_threshold),
    )


def _to_prob_numpy(x: Any, *, from_logits: bool, eps: float) -> np.ndarray:
    if hasattr(x, "detach"):
        arr = x.detach().float().cpu().numpy()
    else:
        arr = np.asarray(x, dtype=np.float64)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Distribution array must be non-empty")
    if from_logits:
        m = float(np.max(arr))
        ex = np.exp(arr - m)
        s = float(np.sum(ex))
        return ex / max(s, eps)
    arr = np.clip(arr, 0.0, None)
    s = float(np.sum(arr))
    if s <= 0.0:
        return np.full_like(arr, 1.0 / float(arr.size))
    return arr / s


def compute_scaled_jsd_100(
    p_pre: Any,
    p_post: Any,
    *,
    from_logits: bool = False,
    eps: float = 1e-12,
) -> float:
    """Compute base-2 Jensen-Shannon Divergence scaled to `[0.0, 100.0]` (matching `KVH-045`).

    Properties:
      - `compute_scaled_jsd_100(p, p) == 0.0` (identical distributions)
      - `compute_scaled_jsd_100([1, 0], [0, 1]) == 100.0` (disjoint distributions)
      - Symmetric and bounded in `[0.0, 100.0]`.
    """
    p = _to_prob_numpy(p_pre, from_logits=from_logits, eps=eps)
    q = _to_prob_numpy(p_post, from_logits=from_logits, eps=eps)
    if p.shape != q.shape:
        raise ValueError(f"Distribution shape mismatch: {p.shape} vs {q.shape}")
    m = 0.5 * (p + q)
    # Compute 0.5 * KL_2(p || m) + 0.5 * KL_2(q || m) safely for exact zeros
    kl_p = np.where(p > 0.0, p * np.log2(np.maximum(p, eps) / np.maximum(m, eps)), 0.0)
    kl_q = np.where(q > 0.0, q * np.log2(np.maximum(q, eps) / np.maximum(m, eps)), 0.0)
    jsd_bits = 0.5 * float(np.sum(kl_p)) + 0.5 * float(np.sum(kl_q))
    jsd_bits = max(0.0, min(1.0, jsd_bits))
    return float(jsd_bits * 100.0)


def apply_rope_numpy(
    x: np.ndarray,
    positions: np.ndarray,
    *,
    rope_theta: float = 10000.0,
) -> np.ndarray:
    """Apply standard NeoX-style half-rotation RoPE to array `(..., T, D)` at `positions`."""
    arr = np.asarray(x, dtype=np.float32)
    head_dim = arr.shape[-1]
    half = head_dim // 2
    if half == 0:
        return arr.copy()
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    pos = np.asarray(positions, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)  # (T, D/2)
    cos = np.cos(freqs).astype(np.float32)
    sin = np.sin(freqs).astype(np.float32)
    # Broadcast leading dimensions
    lead_shape = (1,) * (arr.ndim - 2) + cos.shape
    cos_b = cos.reshape(lead_shape)
    sin_b = sin.reshape(lead_shape)
    x1 = arr[..., :half]
    x2 = arr[..., half : 2 * half]
    out = arr.copy()
    out[..., :half] = x1 * cos_b - x2 * sin_b
    out[..., half : 2 * half] = x2 * cos_b + x1 * sin_b
    return out


def apply_rope_torch_positions(
    x: Any,
    positions: Any,
    *,
    cos: Any | None = None,
    sin: Any | None = None,
    rope_theta: float = 10000.0,
) -> Any:
    """Lazy-Torch half-rotation RoPE application onto `(..., T, D)` at target `positions`."""
    import torch

    head_dim = int(x.shape[-1])
    half = head_dim // 2
    if half == 0:
        return x.clone()
    if cos is None or sin is None:
        inv_freq = 1.0 / (
            float(rope_theta)
            ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / float(head_dim))
        )
        pos_t = (
            positions.to(device=x.device, dtype=torch.float32)
            if hasattr(positions, "to")
            else torch.tensor(positions, device=x.device, dtype=torch.float32)
        )
        freqs = torch.outer(pos_t, inv_freq)  # (T, D/2)
        cos_h = torch.cos(freqs).to(dtype=x.dtype)
        sin_h = torch.sin(freqs).to(dtype=x.dtype)
        lead = (1,) * (x.ndim - 2) + tuple(cos_h.shape)
        cos_h = cos_h.reshape(lead)
        sin_h = sin_h.reshape(lead)
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        return torch.cat([x1 * cos_h - x2 * sin_h, x2 * cos_h + x1 * sin_h], dim=-1)
    # Full-dim cos/sin from HF rotary_emb
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x * cos.to(dtype=x.dtype)) + (rot * sin.to(dtype=x.dtype))


@dataclass
class CopiedKVSpliceResult:
    """Outcome of Stage 3 Copied-KV Re-RoPE Splice + ReasoningPIC + FCD `<= 4.5` Gate."""

    plan: CopiedKVSplicePlan
    k_committed_post_rope: Any  # (L, H_kv, span_len, D)
    v_committed: Any  # (L, H_kv, span_len, D)
    fcd_score: float
    committed: bool
    fallback_triggered: bool
    first_token_match: bool | None
    latency_ms: float
    delta_k_norm: float
    delta_v_norm: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "fcd_score": round(self.fcd_score, 4),
            "committed": self.committed,
            "fallback_triggered": self.fallback_triggered,
            "first_token_match": self.first_token_match,
            "latency_ms": round(self.latency_ms, 3),
            "delta_k_norm": round(self.delta_k_norm, 6),
            "delta_v_norm": round(self.delta_v_norm, 6),
        }


def splice_copied_kv_with_reasoning_pic(
    k_cached_pre_rope: Any,  # (L_layers, H_kv, S_src, D)
    v_cached: Any,  # (L_layers, H_kv, S_src, D)
    plan: CopiedKVSplicePlan,
    *,
    probe_fn: Callable[[CopiedKVSplicePlan], tuple[Any, Any]],
    verify_fn: Callable[[Any, Any, CopiedKVSplicePlan], tuple[Any, Any]],
    fallback_prefill_fn: Callable[[CopiedKVSplicePlan], tuple[Any, Any]] | None = None,
    rope_fn: Callable[[Any, np.ndarray], Any] | None = None,
    rope_theta: float = 10000.0,
    verify_from_logits: bool = True,
) -> CopiedKVSpliceResult:
    """Execute Stage 3 Copied-KV Re-RoPE Splice with ReasoningPIC (`0.5x ΔK / 1.0x ΔV`) + FCD `<= 4.5` Gate.

    Works seamlessly on both NumPy arrays (CPU / `ZERO_TORCH_OK`) and PyTorch tensors (GPU).
    """
    t0 = time.perf_counter()
    is_torch = hasattr(k_cached_pre_rope, "detach")

    s0 = plan.src_start
    s1 = plan.src_end + 1  # exclusive
    dst_pos = plan.dst_positions

    if is_torch:
        import torch

        k_span_pre = k_cached_pre_rope[:, :, s0:s1, :].clone()
        v_span = v_cached[:, :, s0:s1, :].clone()

        # 1. Compact boundary + salience probe pass
        k_probe_pre, v_probe = probe_fn(plan)
        p_idx = torch.tensor(plan.probe_indices, dtype=torch.long, device=k_span_pre.device)

        # 2. ReasoningPIC mean residual shift (0.5x ΔK / 1.0x ΔV) on Pre-RoPE K and V
        dk = (k_probe_pre.float() - k_span_pre[:, :, p_idx, :].float()).mean(dim=2, keepdim=True)
        dv = (v_probe.float() - v_span[:, :, p_idx, :].float()).mean(dim=2, keepdim=True)
        dk_norm = float(dk.norm().item())
        dv_norm = float(dv.norm().item())

        if plan.unselected_indices:
            u_idx = torch.tensor(plan.unselected_indices, dtype=torch.long, device=k_span_pre.device)
            k_span_pre[:, :, u_idx, :] = (
                k_span_pre[:, :, u_idx, :].float() + float(plan.alpha_k) * dk
            ).to(dtype=k_span_pre.dtype)
            v_span[:, :, u_idx, :] = (
                v_span[:, :, u_idx, :].float() + float(plan.alpha_v) * dv
            ).to(dtype=v_span.dtype)

        # Overwrite probe positions with exact contextual KV
        k_span_pre[:, :, p_idx, :] = k_probe_pre.to(dtype=k_span_pre.dtype)
        v_span[:, :, p_idx, :] = v_probe.to(dtype=v_span.dtype)

        # 3. Apply target-offset RoPE AFTER Pre-RoPE shift
        if rope_fn is not None:
            k_span_post = rope_fn(k_span_pre, dst_pos)
        else:
            k_span_post = apply_rope_torch_positions(k_span_pre, dst_pos, rope_theta=rope_theta)
    else:
        k_span_pre = np.asarray(k_cached_pre_rope[:, :, s0:s1, :], dtype=np.float32).copy()
        v_span = np.asarray(v_cached[:, :, s0:s1, :], dtype=np.float32).copy()

        # 1. Compact boundary + salience probe pass
        k_probe_pre, v_probe = probe_fn(plan)
        k_probe_pre = np.asarray(k_probe_pre, dtype=np.float32)
        v_probe = np.asarray(v_probe, dtype=np.float32)
        p_idx = np.asarray(plan.probe_indices, dtype=np.int64)

        # 2. ReasoningPIC mean residual shift (0.5x ΔK / 1.0x ΔV) on Pre-RoPE K and V
        dk = np.mean(k_probe_pre - k_span_pre[:, :, p_idx, :], axis=2, keepdims=True)
        dv = np.mean(v_probe - v_span[:, :, p_idx, :], axis=2, keepdims=True)
        dk_norm = float(np.linalg.norm(dk))
        dv_norm = float(np.linalg.norm(dv))

        if plan.unselected_indices:
            u_idx = np.asarray(plan.unselected_indices, dtype=np.int64)
            k_span_pre[:, :, u_idx, :] = k_span_pre[:, :, u_idx, :] + float(plan.alpha_k) * dk
            v_span[:, :, u_idx, :] = v_span[:, :, u_idx, :] + float(plan.alpha_v) * dv

        # Overwrite probe positions with exact contextual KV
        k_span_pre[:, :, p_idx, :] = k_probe_pre
        v_span[:, :, p_idx, :] = v_probe

        # 3. Apply target-offset RoPE AFTER Pre-RoPE shift
        if rope_fn is not None:
            k_span_post = rope_fn(k_span_pre, dst_pos)
        else:
            k_span_post = apply_rope_numpy(k_span_pre, dst_pos, rope_theta=rope_theta)

    # 4. 1-token post-repair verification step at P_live + L - 1
    p_ref, p_post = verify_fn(k_span_post, v_span, plan)
    fcd = compute_scaled_jsd_100(p_ref, p_post, from_logits=verify_from_logits)

    # Check exact 1st-token argmax agreement
    p_ref_np = _to_prob_numpy(p_ref, from_logits=verify_from_logits, eps=1e-12)
    p_post_np = _to_prob_numpy(p_post, from_logits=verify_from_logits, eps=1e-12)
    first_tok_match = int(np.argmax(p_ref_np)) == int(np.argmax(p_post_np))

    # 5. FCD <= 4.5 Gate
    if fcd <= float(plan.fcd_threshold):
        committed = True
        fallback_triggered = False
        k_out, v_out = k_span_post, v_span
    else:
        committed = False
        fallback_triggered = True
        if fallback_prefill_fn is not None:
            k_out, v_out = fallback_prefill_fn(plan)
        else:
            k_out, v_out = k_span_post, v_span

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CopiedKVSpliceResult(
        plan=plan,
        k_committed_post_rope=k_out,
        v_committed=v_out,
        fcd_score=fcd,
        committed=committed,
        fallback_triggered=fallback_triggered,
        first_token_match=first_tok_match,
        latency_ms=elapsed_ms,
        delta_k_norm=dk_norm,
        delta_v_norm=dv_norm,
    )
