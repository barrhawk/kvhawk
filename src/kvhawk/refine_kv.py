"""KVH-034 RefineKV: Importance x Distortion 32-Token Cluster-Skipping Attention.

Zero-PyTorch CPU default:
    Top-level imports use Python standard library + NumPy ONLY. All `torch` and `triton`
    implementations are lazily imported strictly inside their respective functions so
    `import kvhawk` and `import kvhawk.refine_kv` remain 100% Zero-PyTorch pure.

Algorithm (`KVH-034`):
1. Partition a `(B, H_kv, N, D)` KV cache into contiguous `cluster_size`-token clusters
   (default `cluster_size=32`, yielding a `32x` smaller coarse index) storing:
       - `k_centroid`: `(B, H_kv, C, D)`
       - `v_centroid`: `(B, H_kv, C, D)`
       - `delta_c`:    `(B, H_kv, C)` per-cluster distortion radius `max_{t in c} ||k_t - k_centroid[c]||_2`
       - `counts`:     `(C,)` exact valid token count per cluster (`32` for full clusters, `N % 32` for tail)
2. Given query `q` of shape `(B, H_q, Q, D)` with `H_q = H_kv * n_rep`:
   - Score all `C` centroids with exact cluster-size weighting `s_c = (q . k_centroid) * scale + log(count_c)`.
   - Compute `GQA-any` cluster importance: `importance_c = max_{h_q in group(h_kv)} softmax(s_c)`.
   - Rank clusters by `risk_c = importance_c * delta_c` and select ONLY the top `expand_ratio`
     (e.g. `0.10..0.25`) high-risk clusters for exact token-level expansion.
   - Approximate all remaining low-risk clusters via their `(k_centroid, v_centroid)` weighted
     by `count_c` and combine with exact expanded tokens via exact online softmax!
3. Provides three parity-verified paths:
   - Pure-NumPy CPU reference (`RefineKVIndexNumpy`, `refine_kv_attention_numpy`)
   - Pure-PyTorch reference (`RefineKVIndex`, `refine_kv_attention_pytorch`)
   - Fused zero-gather-copy Split-K Triton kernel (`refine_kv_attention_triton`) for live `32K` CUDA speedup.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

REFINE_KV_SCHEMA = "kvhawk.refine_kv/v1"
DEFAULT_CLUSTER_SIZE = 32


def _validate_expand_ratio(expand_ratio: float) -> float:
    r = float(expand_ratio)
    if not math.isfinite(r) or r < 0.0 or r > 1.0:
        raise ValueError(f"expand_ratio must be in [0.0, 1.0], got {expand_ratio!r}")
    return r


def _compute_k_exp(num_clusters: int, expand_ratio: float) -> int:
    if num_clusters <= 0:
        raise ValueError(f"num_clusters must be positive, got {num_clusters}")
    r = _validate_expand_ratio(expand_ratio)
    if r == 0.0:
        return 0
    if r >= 1.0:
        return int(num_clusters)
    return max(1, min(int(num_clusters), int(math.ceil(r * num_clusters))))


def _validate_qkv_and_index(q: Any, k: Any, v: Any, idx: Any) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D tensors/arrays, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if tuple(k.shape) != tuple(v.shape):
        raise ValueError(f"K and V shapes must match, got k={tuple(k.shape)}, v={tuple(v.shape)}")
    b, h_q, q_len, d = q.shape
    bk, h_kv, n, dk = k.shape
    if b != bk or d != dk:
        raise ValueError(f"Q/K shape mismatch: q={tuple(q.shape)}, k={tuple(k.shape)}")
    if q_len <= 0 or n <= 0:
        raise ValueError(f"Query and KV lengths must be positive, got q_len={q_len}, kv_len={n}")
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"h_q={h_q} must be divisible by positive h_kv={h_kv}")
    ib, ih, _, idim = idx.k_centroid.shape
    if (int(ib), int(ih), int(idx.seq_len), int(idim)) != (int(b), int(h_kv), int(n), int(d)):
        raise ValueError(
            f"RefineKVIndex shape mismatch: index expects (B={ib}, H_kv={ih}, N={idx.seq_len}, D={idim}), "
            f"got K=(B={b}, H_kv={h_kv}, N={n}, D={d})"
        )


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Implementation (Zero-PyTorch CPU Default)
# ---------------------------------------------------------------------------
@dataclass
class RefineKVIndexNumpy:
    """Pure-NumPy 32-token coarse cluster index `(k_centroid, v_centroid, delta_c, counts)`."""

    k_centroid: np.ndarray  # (B, H_kv, C, D) float32
    v_centroid: np.ndarray  # (B, H_kv, C, D) float32
    delta_c: np.ndarray  # (B, H_kv, C) float32
    counts: np.ndarray  # (C,) int32
    log_counts: np.ndarray  # (C,) float32
    cluster_size: int
    seq_len: int
    distortion_metric: str = "key_max_l2"

    @property
    def num_clusters(self) -> int:
        return int(self.k_centroid.shape[2])

    @property
    def coarse_compression_ratio(self) -> float:
        return float(self.seq_len) / float(max(1, self.num_clusters))

    @classmethod
    def build(
        cls,
        k: np.ndarray,
        v: np.ndarray,
        *,
        cluster_size: int = DEFAULT_CLUSTER_SIZE,
        distortion_metric: str = "key_max_l2",
    ) -> RefineKVIndexNumpy:
        cs = int(cluster_size)
        if cs <= 0:
            raise ValueError(f"cluster_size must be positive, got {cs}")
        if distortion_metric not in ("key_max_l2", "key_rms_l2", "kv_max_l2"):
            raise ValueError(f"Unsupported distortion_metric: {distortion_metric!r}")

        ka = np.asarray(k, dtype=np.float32)
        va = np.asarray(v, dtype=np.float32)
        if ka.ndim != 4 or va.ndim != 4 or ka.shape != va.shape:
            raise ValueError(f"Expected matching 4D (B, H_kv, N, D) K/V arrays, got K={ka.shape}, V={va.shape}")
        b, h_kv, n, d = ka.shape
        if n == 0:
            raise ValueError("Cannot build RefineKVIndex on empty sequence (N=0).")

        c = (n + cs - 1) // cs
        pad = c * cs - n
        if pad > 0:
            kp = np.pad(ka, ((0, 0), (0, 0), (0, pad), (0, 0)), mode="constant")
            vp = np.pad(va, ((0, 0), (0, 0), (0, pad), (0, 0)), mode="constant")
        else:
            kp = ka
            vp = va

        kp = kp.reshape(b, h_kv, c, cs, d)
        vp = vp.reshape(b, h_kv, c, cs, d)

        counts = np.full((c,), cs, dtype=np.int32)
        if pad > 0:
            counts[-1] = n - (c - 1) * cs
        counts_f = counts.astype(np.float32)
        denom = counts_f[None, None, :, None]

        k_cent = np.sum(kp, axis=3) / denom
        v_cent = np.sum(vp, axis=3) / denom

        # Mask padded tail slots when computing distortion radius
        valid_mask = np.ones((c, cs), dtype=bool)
        if pad > 0:
            valid_mask[-1, counts[-1] :] = False

        dk = kp - k_cent[:, :, :, None, :]
        dk_norm = np.linalg.norm(dk, axis=-1)  # (B, H_kv, C, cs)
        dk_norm = np.where(valid_mask[None, None, :, :], dk_norm, 0.0)

        if distortion_metric == "key_max_l2":
            delta = np.max(dk_norm, axis=-1)
        elif distortion_metric == "key_rms_l2":
            delta = np.sqrt(np.sum(dk_norm * dk_norm, axis=-1) / counts_f[None, None, :])
        else:
            dv = vp - v_cent[:, :, :, None, :]
            dv_norm = np.linalg.norm(dv, axis=-1)
            dv_norm = np.where(valid_mask[None, None, :, :], dv_norm, 0.0)
            delta = np.max(np.sqrt(dk_norm * dk_norm + dv_norm * dv_norm), axis=-1)

        return cls(
            k_centroid=k_cent.astype(np.float32),
            v_centroid=v_cent.astype(np.float32),
            delta_c=delta.astype(np.float32),
            counts=counts,
            log_counts=np.log(counts_f).astype(np.float32),
            cluster_size=cs,
            seq_len=n,
            distortion_metric=distortion_metric,
        )


def full_attention_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float | None = None,
) -> np.ndarray:
    """Exact FP32/FP64 GQA attention reference in pure NumPy."""
    qa = np.asarray(q, dtype=np.float64)
    ka = np.asarray(k, dtype=np.float64)
    va = np.asarray(v, dtype=np.float64)
    b, h_q, q_len, d = qa.shape
    _, h_kv, n, _ = ka.shape
    if h_q % h_kv != 0:
        raise ValueError(f"h_q={h_q} must be divisible by h_kv={h_kv}")
    n_rep = h_q // h_kv
    sc = (d ** -0.5) if scale is None else float(scale)

    out = np.empty((b, h_q, q_len, d), dtype=np.float64)
    for bi in range(b):
        for hq in range(h_q):
            hkv = hq // n_rep
            scores = (qa[bi, hq] @ ka[bi, hkv].T) * sc  # (Q, N)
            m = np.max(scores, axis=-1, keepdims=True)
            p = np.exp(scores - m)
            p /= np.sum(p, axis=-1, keepdims=True)
            out[bi, hq] = p @ va[bi, hkv]
    return out.astype(np.float32)


def refine_kv_attention_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    index: RefineKVIndexNumpy | None = None,
    *,
    expand_ratio: float = 0.20,
    cluster_size: int = DEFAULT_CLUSTER_SIZE,
    scale: float | None = None,
    pin_boundary_clusters: bool = True,
    return_metadata: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy RefineKV exact online-softmax cluster-skipping attention."""
    qa = np.asarray(q, dtype=np.float32)
    ka = np.asarray(k, dtype=np.float32)
    va = np.asarray(v, dtype=np.float32)
    idx = index if index is not None else RefineKVIndexNumpy.build(ka, va, cluster_size=cluster_size)
    _validate_qkv_and_index(qa, ka, va, idx)
    b, h_q, q_len, d = qa.shape
    _, h_kv, n, _ = ka.shape
    n_rep = h_q // h_kv
    sc = (d ** -0.5) if scale is None else float(scale)

    c = idx.num_clusters
    cs = idx.cluster_size
    k_exp = _compute_k_exp(c, expand_ratio)

    out = np.empty((b, h_q, q_len, d), dtype=np.float32)
    selected_clusters = np.empty((b, h_kv, k_exp), dtype=np.int32)

    for bi in range(b):
        for hkv in range(h_kv):
            hq0 = hkv * n_rep
            hq1 = hq0 + n_rep
            q_grp = qa[bi, hq0:hq1].astype(np.float64)  # (n_rep, Q, D)
            kc = idx.k_centroid[bi, hkv].astype(np.float64)  # (C, D)
            vc = idx.v_centroid[bi, hkv].astype(np.float64)  # (C, D)
            lc = idx.log_counts.astype(np.float64)  # (C,)

            # 1. Coarse centroid logits with log(count_c) weighting
            coarse_scores = np.einsum("rqd,cd->rqc", q_grp, kc) * sc + lc[None, None, :]
            cm = np.max(coarse_scores, axis=-1, keepdims=True)
            lse = cm + np.log(np.sum(np.exp(coarse_scores - cm), axis=-1, keepdims=True))
            log_cp = coarse_scores - lse

            # 2. GQA-any importance in log-space (mathematically identical to importance_c * delta_c,
            #    immune to float32 softmax underflow when <bos> attention sinks dominate logits!)
            log_importance_c = np.max(log_cp, axis=(0, 1))  # (C,)
            delta_f = idx.delta_c[bi, hkv].astype(np.float64)
            log_delta = np.where(delta_f > 0.0, np.log(np.maximum(delta_f, 1e-12)), -1e9)
            log_risk_c = log_importance_c + log_delta
            if pin_boundary_clusters and 2 <= k_exp < c:
                log_risk_c[0] = 1e9
                log_risk_c[-1] = 1e9

            if k_exp == 0:
                top_ids = np.empty((0,), dtype=np.int32)
            elif k_exp >= c:
                top_ids = np.arange(c, dtype=np.int32)
            else:
                # Deterministic tie-breaking by cluster index
                top_ids = np.argsort(-log_risk_c, kind="mergesort")[:k_exp].astype(np.int32)
            selected_clusters[bi, hkv] = top_ids

            # 3. Unexpanded coarse online-softmax state (m_c, l_c, o_c)
            if k_exp < c:
                masked_scores = coarse_scores.copy()
                if k_exp > 0:
                    masked_scores[:, :, top_ids] = -np.inf
                m_c = np.max(masked_scores, axis=-1, keepdims=True)  # (n_rep, Q, 1)
                w_c = np.where(np.isfinite(masked_scores), np.exp(masked_scores - m_c), 0.0)
                l_c = np.sum(w_c, axis=-1, keepdims=True)
                o_c = np.einsum("rqc,cd->rqd", w_c, vc)
            else:
                m_c = np.full((n_rep, q_len, 1), -np.inf, dtype=np.float64)
                l_c = np.zeros((n_rep, q_len, 1), dtype=np.float64)
                o_c = np.zeros((n_rep, q_len, d), dtype=np.float64)

            # 4. Exact fine online-softmax over expanded clusters' tokens
            if k_exp > 0:
                tok_grid = top_ids[:, None] * cs + np.arange(cs, dtype=np.int32)[None, :]
                tok_flat = tok_grid.reshape(-1)
                valid_tok = tok_flat[tok_flat < n]
                k_fin = ka[bi, hkv, valid_tok].astype(np.float64)  # (M, D)
                v_fin = va[bi, hkv, valid_tok].astype(np.float64)  # (M, D)
                fine_scores = np.einsum("rqd,md->rqm", q_grp, k_fin) * sc
                m_f = np.max(fine_scores, axis=-1, keepdims=True)
                w_f = np.exp(fine_scores - m_f)
                l_f = np.sum(w_f, axis=-1, keepdims=True)
                o_f = np.einsum("rqm,md->rqd", w_f, v_fin)
            else:
                m_f = np.full((n_rep, q_len, 1), -np.inf, dtype=np.float64)
                l_f = np.zeros((n_rep, q_len, 1), dtype=np.float64)
                o_f = np.zeros((n_rep, q_len, d), dtype=np.float64)

            # 5. Exact online softmax merge
            m_new = np.maximum(m_c, m_f)
            alpha_c = np.where(l_c > 0.0, np.exp(m_c - m_new), 0.0)
            alpha_f = np.where(l_f > 0.0, np.exp(m_f - m_new), 0.0)
            l_new = l_c * alpha_c + l_f * alpha_f
            o_new = (o_c * alpha_c + o_f * alpha_f) / np.maximum(l_new, 1e-12)
            out[bi, hq0:hq1] = o_new.astype(np.float32)

    if return_metadata:
        meta = {
            "num_clusters": c,
            "expanded_clusters": k_exp,
            "expand_ratio_effective": round(float(k_exp) / float(c), 6),
            "selected_clusters": selected_clusters,
            "coarse_compression_ratio": idx.coarse_compression_ratio,
        }
        return out, meta
    return out


# ---------------------------------------------------------------------------
# Lazy-Imported PyTorch & Fused Triton CUDA Implementation
# ---------------------------------------------------------------------------
@dataclass
class RefineKVIndex:
    """PyTorch GPU/CPU 32-token coarse cluster index `(k_centroid, v_centroid, delta_c, counts)`."""

    k_centroid: Any  # torch.Tensor (B, H_kv, C, D)
    v_centroid: Any  # torch.Tensor (B, H_kv, C, D)
    delta_c: Any  # torch.Tensor (B, H_kv, C) float32
    log_delta_c: Any  # torch.Tensor (B, H_kv, C) float32 (precomputed for underflow-free log_risk)
    counts: Any  # torch.Tensor (C,) int32
    log_counts: Any  # torch.Tensor (C,) float32
    cluster_size: int
    seq_len: int
    distortion_metric: str = "key_max_l2"
    _triton_workspace: dict[tuple[int, int, int, int], tuple[Any, Any, Any, Any]] | None = None

    @property
    def num_clusters(self) -> int:
        return int(self.k_centroid.shape[2])

    @property
    def coarse_compression_ratio(self) -> float:
        return float(self.seq_len) / float(max(1, self.num_clusters))

    def coarse_index_bytes(self) -> int:
        total = 0
        for t in (self.k_centroid, self.v_centroid, self.delta_c, self.counts, self.log_counts):
            total += int(t.numel()) * int(t.element_size())
        return total

    @classmethod
    def build(
        cls,
        k: Any,
        v: Any,
        *,
        cluster_size: int = DEFAULT_CLUSTER_SIZE,
        distortion_metric: str = "key_max_l2",
    ) -> RefineKVIndex:
        import torch
        import torch.nn.functional as F

        cs = int(cluster_size)
        if cs <= 0:
            raise ValueError(f"cluster_size must be positive, got {cs}")
        if distortion_metric not in ("key_max_l2", "key_rms_l2", "kv_max_l2"):
            raise ValueError(f"Unsupported distortion_metric: {distortion_metric!r}")
        if k.ndim != 4 or v.ndim != 4 or tuple(k.shape) != tuple(v.shape):
            raise ValueError(f"Expected matching 4D (B, H_kv, N, D) K/V tensors, got K={tuple(k.shape)}, V={tuple(v.shape)}")

        b, h_kv, n, d = k.shape
        if n == 0:
            raise ValueError("Cannot build RefineKVIndex on empty sequence (N=0).")
        dev = k.device
        orig_dtype = k.dtype

        c = (n + cs - 1) // cs
        pad = c * cs - n
        if pad > 0:
            kp = F.pad(k, (0, 0, 0, pad))
            vp = F.pad(v, (0, 0, 0, pad))
        else:
            kp = k
            vp = v

        kp = kp.reshape(b, h_kv, c, cs, d)
        vp = vp.reshape(b, h_kv, c, cs, d)

        counts = torch.full((c,), cs, dtype=torch.int32, device=dev)
        if pad > 0:
            counts[-1] = int(n - (c - 1) * cs)
        counts_f = counts.float()
        denom = counts_f.view(1, 1, c, 1)

        k_cent_f = kp.float().sum(dim=3) / denom
        v_cent_f = vp.float().sum(dim=3) / denom

        dk_norm = torch.linalg.norm(kp.float() - k_cent_f.unsqueeze(3), dim=-1)  # (B, H_kv, C, cs)
        if pad > 0:
            valid = torch.ones((c, cs), dtype=torch.bool, device=dev)
            valid[-1, int(counts[-1].item()) :] = False
            dk_norm = dk_norm.masked_fill(~valid.view(1, 1, c, cs), 0.0)

        if distortion_metric == "key_max_l2":
            delta = dk_norm.amax(dim=-1)
        elif distortion_metric == "key_rms_l2":
            delta = torch.sqrt((dk_norm * dk_norm).sum(dim=-1) / counts_f.view(1, 1, c))
        else:
            dv_norm = torch.linalg.norm(vp.float() - v_cent_f.unsqueeze(3), dim=-1)
            if pad > 0:
                dv_norm = dv_norm.masked_fill(~valid.view(1, 1, c, cs), 0.0)
            delta = torch.sqrt(dk_norm * dk_norm + dv_norm * dv_norm).amax(dim=-1)

        delta_f = delta.float().contiguous()
        log_delta_f = torch.where(
            delta_f > 0.0,
            torch.log(delta_f.clamp(min=1e-12)),
            torch.full_like(delta_f, -1e9),
        ).contiguous()
        return cls(
            k_centroid=k_cent_f.to(dtype=orig_dtype).contiguous(),
            v_centroid=v_cent_f.to(dtype=orig_dtype).contiguous(),
            delta_c=delta_f,
            log_delta_c=log_delta_f,
            counts=counts,
            log_counts=torch.log(counts_f).contiguous(),
            cluster_size=cs,
            seq_len=int(n),
            distortion_metric=distortion_metric,
            _triton_workspace={},
        )


def _coarse_score_and_select_torch(
    q: Any,
    index: RefineKVIndex,
    *,
    expand_ratio: float,
    scale: float,
    pin_boundary_clusters: bool = True,
) -> tuple[Any, Any, Any, Any, int]:
    """Compute coarse `(m_c, l_c, o_c)` for unexpanded clusters and `top_idx` (`(B, H_kv, K_exp)` int32)."""
    import torch
    import torch.nn.functional as F

    b, h_q, q_len, d = q.shape
    h_kv = int(index.k_centroid.shape[1])
    c = index.num_clusters
    n_rep = h_q // h_kv
    k_exp = _compute_k_exp(c, expand_ratio)

    # Reshape q to (B, H_kv, n_rep * Q, D) safely for both contiguous and transposed/sliced Q tensors
    q_grp = q.reshape(b, h_kv, n_rep * q_len, d)
    kc = index.k_centroid  # (B, H_kv, C, D)
    vc = index.v_centroid  # (B, H_kv, C, D)

    # Coarse logits: (B, H_kv, n_rep * Q, C) in FP32
    if q_grp.dtype == kc.dtype and q_grp.is_cuda:
        coarse_scores = torch.matmul(q_grp, kc.transpose(-1, -2)).float() * float(scale)
    else:
        coarse_scores = torch.matmul(q_grp.float(), kc.float().transpose(-1, -2)) * float(scale)
    coarse_scores = coarse_scores + index.log_counts.view(1, 1, 1, c)

    # Underflow-free GQA-any log_risk_c = max_{h_q}(log_softmax(s_c)) + log(delta_c)
    # Mathematically identical ordering to risk_c = importance_c * delta_c, immune to <bos> sink underflow!
    log_importance_c = F.log_softmax(coarse_scores, dim=-1).amax(dim=2)
    log_risk_c = log_importance_c + index.log_delta_c
    # Pin attention-sink cluster 0 and most-recent local cluster C-1 strictly within the K_exp budget
    if pin_boundary_clusters and 2 <= k_exp < c:
        log_risk_c[:, :, 0] = 1e9
        log_risk_c[:, :, -1] = 1e9

    if k_exp == 0:
        top_idx = torch.empty((b, h_kv, 0), dtype=torch.int32, device=q.device)
    elif k_exp >= c:
        top_idx = torch.arange(c, dtype=torch.int32, device=q.device).view(1, 1, c).expand(b, h_kv, c).contiguous()
    else:
        top_idx = torch.topk(log_risk_c, k=k_exp, dim=-1, largest=True, sorted=False).indices.to(torch.int32).contiguous()

    # Unexpanded coarse online-softmax state (m_c, l_c, o_c)
    if k_exp < c:
        if k_exp > 0:
            mask_idx = top_idx.long().unsqueeze(2).expand(b, h_kv, n_rep * q_len, k_exp)
            coarse_scores.scatter_(-1, mask_idx, float("-inf"))
        m_c = coarse_scores.amax(dim=-1, keepdim=True)  # (B, H_kv, n_rep*Q, 1)
        m_c_safe = torch.where(torch.isfinite(m_c), m_c, torch.zeros_like(m_c))
        w_c = torch.exp(coarse_scores - m_c_safe)
        l_c = w_c.sum(dim=-1, keepdim=True)
        if vc.is_cuda and vc.dtype in (torch.bfloat16, torch.float16):
            o_c = torch.matmul(w_c.to(vc.dtype), vc).float()
        else:
            o_c = torch.matmul(w_c, vc.float())  # (B, H_kv, n_rep*Q, D)
    else:
        m_c = torch.full((b, h_kv, n_rep * q_len, 1), float("-inf"), dtype=torch.float32, device=q.device)
        l_c = torch.zeros((b, h_kv, n_rep * q_len, 1), dtype=torch.float32, device=q.device)
        o_c = torch.zeros((b, h_kv, n_rep * q_len, d), dtype=torch.float32, device=q.device)

    return top_idx, m_c, l_c, o_c, k_exp


def refine_kv_attention_pytorch(
    q: Any,
    k: Any,
    v: Any,
    index: RefineKVIndex | None = None,
    *,
    expand_ratio: float = 0.20,
    cluster_size: int = DEFAULT_CLUSTER_SIZE,
    scale: float | None = None,
    pin_boundary_clusters: bool = True,
    return_metadata: bool = False,
) -> Any:
    """Pure-PyTorch RefineKV attention reference (supports arbitrary Q_len >= 1 and B >= 1)."""
    import torch

    idx = index if index is not None else RefineKVIndex.build(k, v, cluster_size=cluster_size)
    _validate_qkv_and_index(q, k, v, idx)
    b, h_q, q_len, d = q.shape
    _, h_kv, n, _ = k.shape
    n_rep = h_q // h_kv
    sc = (d ** -0.5) if scale is None else float(scale)

    cs = idx.cluster_size
    top_idx, m_c, l_c, o_c, k_exp = _coarse_score_and_select_torch(
        q, idx, expand_ratio=expand_ratio, scale=sc, pin_boundary_clusters=pin_boundary_clusters
    )

    if k_exp == 0:
        out = (o_c / l_c.clamp(min=1e-12)).reshape(b, h_q, q_len, d).to(dtype=q.dtype)
    else:
        # Build token offsets for selected clusters: (B, H_kv, k_exp * cs)
        offs = torch.arange(cs, dtype=torch.int64, device=q.device).view(1, 1, 1, cs)
        tok_idx = (top_idx.long().unsqueeze(-1) * cs + offs).reshape(b, h_kv, k_exp * cs)
        valid_tok = tok_idx < n
        tok_safe = tok_idx.clamp(max=n - 1)

        gather_idx = tok_safe.unsqueeze(-1).expand(b, h_kv, k_exp * cs, d)
        k_fin = torch.gather(k, dim=2, index=gather_idx)  # (B, H_kv, M, D)
        v_fin = torch.gather(v, dim=2, index=gather_idx)

        q_grp = q.reshape(b, h_kv, n_rep * q_len, d)
        fine_scores = torch.matmul(q_grp.float(), k_fin.float().transpose(-1, -2)) * sc
        if not bool(valid_tok.all().item()):
            fine_scores = fine_scores.masked_fill(~valid_tok.unsqueeze(2), float("-inf"))

        m_f = fine_scores.amax(dim=-1, keepdim=True)
        m_f_safe = torch.where(torch.isfinite(m_f), m_f, torch.zeros_like(m_f))
        w_f = torch.where(torch.isfinite(fine_scores), torch.exp(fine_scores - m_f_safe), torch.zeros_like(fine_scores))
        l_f = w_f.sum(dim=-1, keepdim=True)
        o_f = torch.matmul(w_f, v_fin.float())

        m_new = torch.maximum(m_c, m_f)
        m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        alpha_c = torch.where(l_c > 0.0, torch.exp(m_c - m_new_safe), torch.zeros_like(l_c))
        alpha_f = torch.where(l_f > 0.0, torch.exp(m_f - m_new_safe), torch.zeros_like(l_f))
        l_new = l_c * alpha_c + l_f * alpha_f
        o_new = (o_c * alpha_c + o_f * alpha_f) / l_new.clamp(min=1e-12)
        out = o_new.reshape(b, h_q, q_len, d).to(dtype=q.dtype)

    if return_metadata:
        meta = {
            "num_clusters": idx.num_clusters,
            "expanded_clusters": int(k_exp),
            "expand_ratio_effective": round(float(k_exp) / float(idx.num_clusters), 6),
            "selected_clusters": top_idx,
            "coarse_compression_ratio": idx.coarse_compression_ratio,
        }
        return out, meta
    return out


_TRITON_KERNELS_CACHE: tuple[Any, Any] | None = None


def _get_refine_kv_triton_kernels() -> tuple[Any, Any]:
    global _TRITON_KERNELS_CACHE
    if _TRITON_KERNELS_CACHE is not None:
        return _TRITON_KERNELS_CACHE

    import triton
    import triton.language as tl

    @triton.jit
    def _refine_kv_expanded_splitk_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        TOP_IDX_ptr,
        PART_M_ptr,
        PART_L_ptr,
        PART_O_ptr,
        scale,
        kv_len,
        k_exp,
        h_q,
        n_rep,
        num_splits,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_tb, stride_th, stride_tc,
        stride_pm_b, stride_pm_h, stride_pm_s,
        stride_po_b, stride_po_h, stride_po_s, stride_po_d,
        CLUSTER_SIZE: tl.constexpr,
        TILE_N: tl.constexpr,
        CHUNK_DIM: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
    ):
        pid0 = tl.program_id(0)
        si = tl.program_id(1)
        bi = pid0 // h_q
        hq = pid0 % h_q
        hkv = hq // n_rep

        offs_c = tl.arange(0, CHUNK_DIM)
        q_base = Q_ptr + bi * stride_qb + hq * stride_qh
        q0 = tl.load(q_base + (0 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
        if NUM_CHUNKS >= 2:
            q1 = tl.load(q_base + (1 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
        if NUM_CHUNKS >= 4:
            q2 = tl.load(q_base + (2 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            q3 = tl.load(q_base + (3 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)

        k_head_base = K_ptr + bi * stride_kb + hkv * stride_kh
        v_head_base = V_ptr + bi * stride_vb + hkv * stride_vh
        t_head_base = TOP_IDX_ptr + bi * stride_tb + hkv * stride_th

        clusters_per_split = tl.cdiv(k_exp, num_splits)
        c_start = si * clusters_per_split
        c_end = tl.minimum(c_start + clusters_per_split, k_exp)

        m_i = -float("inf")
        l_i = 0.0
        acc0 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        if NUM_CHUNKS >= 2:
            acc1 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        if NUM_CHUNKS >= 4:
            acc2 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
            acc3 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)

        offs_n_local = tl.arange(0, TILE_N)

        for ci in range(c_start, c_end):
            cid = tl.load(t_head_base + ci * stride_tc).to(tl.int32)
            base_tok = cid * CLUSTER_SIZE
            for sub in tl.static_range(0, CLUSTER_SIZE, TILE_N):
                offs_n = base_tok + sub + offs_n_local
                valid_n = offs_n < kv_len

                k_ptrs = k_head_base + offs_n[:, None] * stride_kn
                v_ptrs = v_head_base + offs_n[:, None] * stride_vn

                k0 = tl.load(k_ptrs + (0 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                s = tl.sum(k0 * q0[None, :], axis=1)
                if NUM_CHUNKS >= 2:
                    k1 = tl.load(k_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                    s = s + tl.sum(k1 * q1[None, :], axis=1)
                if NUM_CHUNKS >= 4:
                    k2 = tl.load(k_ptrs + (2 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                    k3 = tl.load(k_ptrs + (3 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                    s = s + tl.sum(k2 * q2[None, :], axis=1) + tl.sum(k3 * q3[None, :], axis=1)

                s = tl.where(valid_n, s * scale, -float("inf"))
                m_ij = tl.max(s, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                m_safe = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_safe), 0.0)
                p = tl.where(valid_n, tl.exp(s - m_safe), 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=0)

                v0 = tl.load(v_ptrs + (0 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                acc0 = acc0 * alpha + tl.sum(p[:, None] * v0, axis=0)
                if NUM_CHUNKS >= 2:
                    v1 = tl.load(v_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                    acc1 = acc1 * alpha + tl.sum(p[:, None] * v1, axis=0)
                if NUM_CHUNKS >= 4:
                    v2 = tl.load(v_ptrs + (2 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                    v3 = tl.load(v_ptrs + (3 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)
                    acc2 = acc2 * alpha + tl.sum(p[:, None] * v2, axis=0)
                    acc3 = acc3 * alpha + tl.sum(p[:, None] * v3, axis=0)
                m_i = m_new

        pm_off = bi * stride_pm_b + hq * stride_pm_h + si * stride_pm_s
        tl.store(PART_M_ptr + pm_off, m_i)
        tl.store(PART_L_ptr + pm_off, l_i)
        po_base = PART_O_ptr + bi * stride_po_b + hq * stride_po_h + si * stride_po_s
        tl.store(po_base + (0 * CHUNK_DIM + offs_c) * stride_po_d, acc0)
        if NUM_CHUNKS >= 2:
            tl.store(po_base + (1 * CHUNK_DIM + offs_c) * stride_po_d, acc1)
        if NUM_CHUNKS >= 4:
            tl.store(po_base + (2 * CHUNK_DIM + offs_c) * stride_po_d, acc2)
            tl.store(po_base + (3 * CHUNK_DIM + offs_c) * stride_po_d, acc3)

    @triton.jit
    def _refine_kv_merge_with_coarse_kernel(
        PART_M_ptr,
        PART_L_ptr,
        PART_O_ptr,
        COARSE_M_ptr,
        COARSE_L_ptr,
        COARSE_O_ptr,
        OUT_ptr,
        h_q,
        num_splits,
        stride_pm_b, stride_pm_h, stride_pm_s,
        stride_po_b, stride_po_h, stride_po_s, stride_po_d,
        stride_cm_b, stride_cm_h,
        stride_co_b, stride_co_h, stride_co_d,
        stride_ob, stride_oh, stride_od,
        CHUNK_DIM: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bi = pid // h_q
        hq = pid % h_q

        offs_s = tl.arange(0, SPLIT_PAD)
        valid_s = offs_s < num_splits
        pm_base = bi * stride_pm_b + hq * stride_pm_h
        ms = tl.load(PART_M_ptr + pm_base + offs_s * stride_pm_s, mask=valid_s, other=-float("inf"))
        ls = tl.load(PART_L_ptr + pm_base + offs_s * stride_pm_s, mask=valid_s, other=0.0)

        cm_off = bi * stride_cm_b + hq * stride_cm_h
        mc = tl.load(COARSE_M_ptr + cm_off)
        lc = tl.load(COARSE_L_ptr + cm_off)

        m_fine = tl.max(ms, axis=0)
        m_global = tl.maximum(m_fine, mc)
        m_safe = tl.where(m_global > -1e30, m_global, 0.0)

        w_splits = tl.where(valid_s & (ls > 0.0), tl.exp(ms - m_safe), 0.0)
        w_coarse = tl.where(lc > 0.0, tl.exp(mc - m_safe), 0.0)
        l_total = tl.sum(ls * w_splits, axis=0) + lc * w_coarse
        inv_l = 1.0 / tl.maximum(l_total, 1e-12)

        offs_c = tl.arange(0, CHUNK_DIM)
        po_base = PART_O_ptr + bi * stride_po_b + hq * stride_po_h
        co_base = COARSE_O_ptr + bi * stride_co_b + hq * stride_co_h
        out_base = OUT_ptr + bi * stride_ob + hq * stride_oh

        # Chunk 0
        o_p0 = tl.load(
            po_base + offs_s[:, None] * stride_po_s + (0 * CHUNK_DIM + offs_c[None, :]) * stride_po_d,
            mask=valid_s[:, None],
            other=0.0,
        )
        o_c0 = tl.load(co_base + (0 * CHUNK_DIM + offs_c) * stride_co_d)
        res0 = (tl.sum(o_p0 * w_splits[:, None], axis=0) + o_c0 * w_coarse) * inv_l
        tl.store(out_base + (0 * CHUNK_DIM + offs_c) * stride_od, res0)

        if NUM_CHUNKS >= 2:
            o_p1 = tl.load(
                po_base + offs_s[:, None] * stride_po_s + (1 * CHUNK_DIM + offs_c[None, :]) * stride_po_d,
                mask=valid_s[:, None],
                other=0.0,
            )
            o_c1 = tl.load(co_base + (1 * CHUNK_DIM + offs_c) * stride_co_d)
            res1 = (tl.sum(o_p1 * w_splits[:, None], axis=0) + o_c1 * w_coarse) * inv_l
            tl.store(out_base + (1 * CHUNK_DIM + offs_c) * stride_od, res1)

        if NUM_CHUNKS >= 4:
            o_p2 = tl.load(
                po_base + offs_s[:, None] * stride_po_s + (2 * CHUNK_DIM + offs_c[None, :]) * stride_po_d,
                mask=valid_s[:, None],
                other=0.0,
            )
            o_c2 = tl.load(co_base + (2 * CHUNK_DIM + offs_c) * stride_co_d)
            res2 = (tl.sum(o_p2 * w_splits[:, None], axis=0) + o_c2 * w_coarse) * inv_l
            tl.store(out_base + (2 * CHUNK_DIM + offs_c) * stride_od, res2)

            o_p3 = tl.load(
                po_base + offs_s[:, None] * stride_po_s + (3 * CHUNK_DIM + offs_c[None, :]) * stride_po_d,
                mask=valid_s[:, None],
                other=0.0,
            )
            o_c3 = tl.load(co_base + (3 * CHUNK_DIM + offs_c) * stride_co_d)
            res3 = (tl.sum(o_p3 * w_splits[:, None], axis=0) + o_c3 * w_coarse) * inv_l
            tl.store(out_base + (3 * CHUNK_DIM + offs_c) * stride_od, res3)

    _TRITON_KERNELS_CACHE = (_refine_kv_expanded_splitk_kernel, _refine_kv_merge_with_coarse_kernel)
    return _TRITON_KERNELS_CACHE


def _resolve_triton_chunks(head_dim: int) -> tuple[int, int]:
    d = int(head_dim)
    if d in (16, 32, 64, 128):
        return 1, d
    if d == 256:
        return 2, 128
    if d == 512:
        return 4, 128
    raise ValueError(f"Triton RefineKV supports power-of-2 head_dim in {{16,32,64,128,256,512}}, got {d}")


def refine_kv_attention_triton(
    q: Any,
    k: Any,
    v: Any,
    index: RefineKVIndex | None = None,
    *,
    expand_ratio: float = 0.20,
    cluster_size: int = DEFAULT_CLUSTER_SIZE,
    scale: float | None = None,
    num_splits: int | None = None,
    pin_boundary_clusters: bool = True,
    return_metadata: bool = False,
) -> Any:
    """Fast zero-gather-copy Split-K Triton RefineKV decode attention (`Q_len == 1`).

    Falls back cleanly to `refine_kv_attention_pytorch` when `Q_len > 1`, `expand_ratio == 0.0`,
    or `cluster_size` is not a power of 2.
    """
    import torch
    import triton

    idx = index if index is not None else RefineKVIndex.build(k, v, cluster_size=cluster_size)
    _validate_qkv_and_index(q, k, v, idx)
    b, h_q, q_len, d = q.shape
    _, h_kv, n, _ = k.shape
    n_rep = h_q // h_kv
    sc = (d ** -0.5) if scale is None else float(scale)

    cs = idx.cluster_size
    is_pow2_cs = (cs > 0) and ((cs & (cs - 1)) == 0)

    if q_len != 1 or not is_pow2_cs or d not in (16, 32, 64, 128, 256, 512):
        return refine_kv_attention_pytorch(
            q,
            k,
            v,
            idx,
            expand_ratio=expand_ratio,
            cluster_size=cs,
            scale=sc,
            pin_boundary_clusters=pin_boundary_clusters,
            return_metadata=return_metadata,
        )

    top_idx, m_c, l_c, o_c, k_exp = _coarse_score_and_select_torch(
        q, idx, expand_ratio=expand_ratio, scale=sc, pin_boundary_clusters=pin_boundary_clusters
    )

    if k_exp == 0:
        out = (o_c / l_c.clamp(min=1e-12)).reshape(b, h_q, 1, d).to(dtype=q.dtype)
        if return_metadata:
            return out, {
                "num_clusters": idx.num_clusters,
                "expanded_clusters": 0,
                "expand_ratio_effective": 0.0,
                "selected_clusters": top_idx,
                "coarse_compression_ratio": idx.coarse_compression_ratio,
                "backend": "triton_coarse_only",
            }
        return out

    num_chunks, chunk_dim = _resolve_triton_chunks(d)
    if num_splits is None:
        # Target ~128 CTAs on L4 (58 SMs) while keeping >= 2 clusters per split
        target_splits = max(1, min(32, (128 + b * h_q - 1) // max(1, b * h_q)))
        n_splits = max(1, min(target_splits, max(1, k_exp // 2)))
    else:
        n_splits = max(1, min(int(num_splits), k_exp))

    split_pad = int(triton.next_power_of_2(n_splits))
    tile_n = 16 if cs >= 16 else cs

    q3 = q[:, :, 0, :]
    cm_2d = m_c.reshape(b, h_q).contiguous()
    cl_2d = l_c.reshape(b, h_q).contiguous()
    co_3d = o_c.reshape(b, h_q, d).contiguous()

    ws_key = (int(b), int(h_q), int(n_splits), int(d))
    ws_dict = idx._triton_workspace
    if ws_dict is not None and ws_key in ws_dict and ws_dict[ws_key][0].device == q.device:
        part_m, part_l, part_o, out_4d = ws_dict[ws_key]
    else:
        part_m = torch.empty((b, h_q, n_splits), dtype=torch.float32, device=q.device)
        part_l = torch.empty((b, h_q, n_splits), dtype=torch.float32, device=q.device)
        part_o = torch.empty((b, h_q, n_splits, d), dtype=torch.float32, device=q.device)
        out_4d = torch.empty((b, h_q, 1, d), dtype=torch.float32, device=q.device)
        if ws_dict is not None:
            ws_dict[ws_key] = (part_m, part_l, part_o, out_4d)
    out_3d = out_4d[:, :, 0, :]

    exp_kernel, merge_kernel = _get_refine_kv_triton_kernels()
    exp_kernel[(b * h_q, n_splits)](
        q3, k, v, top_idx, part_m, part_l, part_o,
        float(sc), int(n), int(k_exp), int(h_q), int(n_rep), int(n_splits),
        q3.stride(0), q3.stride(1), q3.stride(2),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        top_idx.stride(0), top_idx.stride(1), top_idx.stride(2),
        part_m.stride(0), part_m.stride(1), part_m.stride(2),
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        CLUSTER_SIZE=cs,
        TILE_N=tile_n,
        CHUNK_DIM=chunk_dim,
        NUM_CHUNKS=num_chunks,
        num_warps=4,
    )
    merge_kernel[(b * h_q,)](
        part_m, part_l, part_o,
        cm_2d, cl_2d, co_3d,
        out_3d,
        int(h_q), int(n_splits),
        part_m.stride(0), part_m.stride(1), part_m.stride(2),
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        cm_2d.stride(0), cm_2d.stride(1),
        co_3d.stride(0), co_3d.stride(1), co_3d.stride(2),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        CHUNK_DIM=chunk_dim,
        NUM_CHUNKS=num_chunks,
        SPLIT_PAD=split_pad,
        num_warps=4,
    )
    # Never return an aliased view into the reusable FP32 workspace buffer!
    out = out_4d.clone() if q.dtype == torch.float32 else out_4d.to(dtype=q.dtype)
    if return_metadata:
        return out, {
            "num_clusters": idx.num_clusters,
            "expanded_clusters": int(k_exp),
            "expand_ratio_effective": round(float(k_exp) / float(idx.num_clusters), 6),
            "selected_clusters": top_idx,
            "coarse_compression_ratio": idx.coarse_compression_ratio,
            "num_splits": int(n_splits),
            "backend": "triton_splitk",
        }
    return out


def refine_kv_attention(
    q: Any,
    k: Any,
    v: Any,
    index: RefineKVIndex | None = None,
    *,
    expand_ratio: float = 0.20,
    cluster_size: int = DEFAULT_CLUSTER_SIZE,
    scale: float | None = None,
    backend: str = "auto",
    num_splits: int | None = None,
    pin_boundary_clusters: bool = True,
    return_metadata: bool = False,
) -> Any:
    """Unified dispatch for RefineKV attention (`backend in {'auto', 'triton', 'pytorch'}`)."""
    import os

    if backend not in ("auto", "triton", "pytorch"):
        raise ValueError(f"Unsupported backend={backend!r}; choose 'auto', 'triton', or 'pytorch'.")

    use_triton = False
    if backend == "triton":
        use_triton = True
    elif backend == "auto":
        use_triton = bool(q.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1") and int(q.shape[2]) == 1

    if use_triton:
        return refine_kv_attention_triton(
            q, k, v, index,
            expand_ratio=expand_ratio,
            cluster_size=cluster_size,
            scale=scale,
            num_splits=num_splits,
            pin_boundary_clusters=pin_boundary_clusters,
            return_metadata=return_metadata,
        )
    return refine_kv_attention_pytorch(
        q, k, v, index,
        expand_ratio=expand_ratio,
        cluster_size=cluster_size,
        scale=scale,
        pin_boundary_clusters=pin_boundary_clusters,
        return_metadata=return_metadata,
    )


__all__ = [
    "REFINE_KV_SCHEMA",
    "DEFAULT_CLUSTER_SIZE",
    "RefineKVIndexNumpy",
    "full_attention_numpy",
    "refine_kv_attention_numpy",
    "RefineKVIndex",
    "refine_kv_attention_pytorch",
    "refine_kv_attention_triton",
    "refine_kv_attention",
]
