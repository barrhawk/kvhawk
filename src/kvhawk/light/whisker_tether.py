"""KVHawk v2.2.0 "Plato's Light" — `Whisker-Zero v2` Identity-Spoke ($W = I$) Tether Loss.

Strictly `ZERO_TORCH_OK` on import: NumPy reference math is available on pure CPU,
while PyTorch training helpers lazily import `torch` only when invoked in Phase 1 GPU runs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .spec import CANONICAL_HEAD_DIM, CANONICAL_NUM_HEADS
from .spine_svd import compute_logit_kl


@dataclass(frozen=True)
class WhiskerZeroV2Config:
    """Architecture & Latent Spine Tether config for `KVHawk-Whisker-Zero v2`."""

    num_layers: int = 16
    num_kv_heads: int = CANONICAL_NUM_HEADS  # 4
    head_dim: int = CANONICAL_HEAD_DIM  # 128
    quant_bits: int = 3  # 3-bit STE
    identity_spoke: bool = True  # W = I (zero projection)
    tether_kl_weight: float = 0.15  # 10-20% Latent Spine Tether Loss
    tether_cos_weight: float = 0.10
    kl_temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.num_kv_heads != CANONICAL_NUM_HEADS or self.head_dim != CANONICAL_HEAD_DIM:
            raise ValueError(
                f"Whisker-Zero v2 identity spoke requires H_kv={CANONICAL_NUM_HEADS}, "
                f"D={CANONICAL_HEAD_DIM}; got H_kv={self.num_kv_heads}, D={self.head_dim}"
            )
        if not (0.0 <= self.tether_kl_weight <= 1.0):
            raise ValueError(f"tether_kl_weight must be in [0, 1], got {self.tether_kl_weight}")
        if self.kl_temperature <= 0.0:
            raise ValueError(f"kl_temperature must be > 0, got {self.kl_temperature}")


# ---------------------------------------------------------------------------
# Pure NumPy CPU Reference Primitives (`ZERO_TORCH_OK`)
# ---------------------------------------------------------------------------


def identity_spoke_mount_np(
    kvlight_k: np.ndarray,
    kvlight_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mount `.kvlight` Pre-RoPE K/V directly onto `Whisker-Zero v2` with $W = I$ (zero projection)."""
    k = np.asarray(kvlight_k, dtype=np.float32)
    v = np.asarray(kvlight_v, dtype=np.float32)
    if k.shape[-2:] != (CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM):
        raise ValueError(
            f"Expected trailing shape ({CANONICAL_NUM_HEADS}, {CANONICAL_HEAD_DIM}), got {k.shape}"
        )
    if v.shape != k.shape:
        raise ValueError(f"K and V shapes must match: {k.shape} vs {v.shape}")
    return k, v


def stopgrad_cosine_alignment_loss_np(
    whisker_kv: np.ndarray,
    canonical_kv: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """CPU reference for stop-grad cosine alignment loss `1 - mean(cos(whisker, sg(canonical)))`."""
    w = np.asarray(whisker_kv, dtype=np.float64)
    c = np.asarray(canonical_kv, dtype=np.float64)
    if w.shape != c.shape:
        raise ValueError(f"Shape mismatch: whisker={w.shape}, canonical={c.shape}")
    dot = np.sum(w * c, axis=-1)
    norm_w = np.maximum(np.linalg.norm(w, axis=-1), eps)
    norm_c = np.maximum(np.linalg.norm(c, axis=-1), eps)
    cos = np.clip(dot / (norm_w * norm_c), -1.0, 1.0)
    return float(1.0 - np.mean(cos))


def kl_splice_tether_loss_np(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    whisker_kv: np.ndarray | None = None,
    canonical_kv: np.ndarray | None = None,
    config: WhiskerZeroV2Config | None = None,
) -> dict[str, float]:
    """CPU reference for combined KL-splice + stop-grad cosine tether loss."""
    cfg = config or WhiskerZeroV2Config()
    t = cfg.kl_temperature
    kl = compute_logit_kl(teacher_logits / t, student_logits / t) * (t * t)
    cos_loss = (
        stopgrad_cosine_alignment_loss_np(whisker_kv, canonical_kv)
        if (whisker_kv is not None and canonical_kv is not None)
        else 0.0
    )
    total = cfg.tether_kl_weight * kl + cfg.tether_cos_weight * cos_loss
    return {
        "total_tether_loss": float(total),
        "kl_splice_loss": float(kl),
        "cos_align_loss": float(cos_loss),
    }


# ---------------------------------------------------------------------------
# Lazy-PyTorch Phase 1 Training Helpers (NEVER imported at module load time)
# ---------------------------------------------------------------------------


def stopgrad_cosine_alignment_torch(
    whisker_kv: Any,
    canonical_kv: Any,
    eps: float = 1e-8,
) -> Any:
    """Stop-grad cosine alignment loss `1 - mean(cos(whisker_kv, canonical_kv.detach()))`."""
    import torch
    import torch.nn.functional as F

    target = canonical_kv.detach()
    cos = F.cosine_similarity(whisker_kv.float(), target.float(), dim=-1, eps=eps)
    return (1.0 - cos).mean()


def kl_splice_tether_loss_torch(
    student_logits: Any,
    teacher_logits: Any,
    whisker_kv: Any | None = None,
    canonical_kv: Any | None = None,
    config: WhiskerZeroV2Config | None = None,
) -> dict[str, Any]:
    """Compute Phase 1 `Whisker-Zero v2` KL-splice + stop-grad cosine tether loss in PyTorch.

    Mounts live `.kvlight` prefixes directly with $W = I$ and penalizes KL divergence
    against the donor/teacher continuation logits (`teacher_logits.detach()`).
    """
    import torch.nn.functional as F

    cfg = config or WhiskerZeroV2Config()
    t = float(cfg.kl_temperature)
    log_p_student = F.log_softmax(student_logits.float() / t, dim=-1)
    p_teacher = F.softmax(teacher_logits.detach().float() / t, dim=-1)
    kl_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (t * t)

    if whisker_kv is not None and canonical_kv is not None:
        cos_loss = stopgrad_cosine_alignment_torch(whisker_kv, canonical_kv)
    else:
        cos_loss = kl_loss.new_zeros(())

    total = cfg.tether_kl_weight * kl_loss + cfg.tether_cos_weight * cos_loss
    return {
        "total_tether_loss": total,
        "kl_splice_loss": kl_loss,
        "cos_align_loss": cos_loss,
    }
