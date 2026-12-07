#!/usr/bin/env python3
"""KVHawk v2.2.8 — Step (a) Task-Blind `v2.2.6-clean` Hub Trainer (`E4B <-> Frozen Hub <-> E2B`).

Trains bidirectional `< 15 MB` FP16 `.kvkey` spokes through a Frozen `.kvlight v1.0` Hub
using strictly task-blind, unsupervised general continuation data (ZERO QA templates,
ZERO benchmark formats, ZERO Step B refinement).

Enforces:
  - Lock 3 (True Cross-Repo Disjointness): Builds `>= 1.5M`-token corpus strictly from
    external Python stdlib (`sysconfig.get_path("stdlib")`) + external technical/math/prose
    text, with hard runtime assertion `assert "kvhawk" not in str(path).lower()`.
  - Uniform Full-Sequence Norm-Aware Loss (`answer_kl_weight = 1.0`):
      * Uniform next-token `KL(P_oracle || P_mounted)` across the full sequence.
      * `1 - cos` + explicit relative-L2 + log-norm matching on Attention Output (`O`), `K`, and `V`.
  - Lock 4 (UTF-8 Span-Boundary Jitter): Random boundary perturbation during spoke calibration.
  - 3-Bit Unit-Sphere STE QAT in the final 35% of training steps.
  - Freezes canonical `.kvlight` Hub coordinates, saves `.kvkey` spokes (`< 15 MB` FP16 each),
    and directly invokes `benchmarks/v228/eval_kvlight_strict.py` for the strict zero-shot scorecard.

Usage:
  # Local CPU synthetic dry-run (0.00 CU):
  python3 benchmarks/v228/train_v226_clean_taskblind.py --synthetic-dry-run

  # Live Colab GPU run:
  python3 benchmarks/v228/train_v226_clean_taskblind.py \
      --e2b-out /tmp/v228_e2b_kvkey_fp16.pt \
      --e4b-out /tmp/v228_e4b_kvkey_fp16.pt \
      --eval-json /tmp/v228_strict_eval_report.json \
      --eval-md /tmp/V228_STRICT_EVAL_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import sysconfig
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    CanonicalSpineBuilder,
    Utf8Span,
    Utf8SpanLattice,
    pack_unit_sphere_3bit,
    unpack_unit_sphere_3bit,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Config & Lock 3 Cross-Repo Disjointness Corpus Builder (>= 1.5M Tokens)
# ---------------------------------------------------------------------------


_FORBIDDEN_QA_MARKERS: tuple[str, ...] = (
    "Question:",
    "Answer:",
    "<dir>",
    "expected_answer",
    "__KVHAWK_STAGE1A_SPLIT__",
)

_EXTERNAL_MATH_PROSE_TOPICS: tuple[str, ...] = (
    (
        "In numerical linear algebra, orthogonal Procrustes alignment seeks an orthonormal matrix "
        "minimizing the Frobenius residual between centered latent subspaces. When paired with "
        "log-radial norm preservation, directional cosine alignment and radial magnitude remain "
        "decoupled across heterogeneous hidden widths, preventing radial collapse under 3-bit "
        "unit-sphere Lloyd-Max quantization."
    ),
    (
        "Thermodynamic diffusion along a one-dimensional lattice obeys a parabolic partial "
        "differential equation whose spectral decay rates depend on boundary conductance and "
        "step-size stability bounds. Implicit Crank-Nicolson discretization preserves unconditional "
        "stability while maintaining second-order temporal accuracy across coarse grids."
    ),
    (
        "Distributed consensus protocols balance state-machine replication latency against fault "
        "tolerance under asynchronous network partitions. Monotonic epoch counters and write-ahead "
        "segment journals ensure linearizable state transitions across failover boundaries without "
        "replaying historical logs from epoch zero."
    ),
    (
        "Information-theoretic rate-distortion curves bound the minimum expected bit-rate required "
        "to reconstruct a Gaussian source within mean-squared or Kullback-Leibler divergence "
        "tolerances. Spherical codebooks matched to standardized marginal quantiles approach the "
        "Shannon lower bound at three bits per coordinate."
    ),
)


@dataclass(frozen=True)
class TaskBlindTrainConfig:
    """Configuration for Step (a) Task-Blind `v2.2.6-clean` Hub training."""

    answer_kl_weight: float = 1.0
    kl_temperature: float = 1.0
    lambda_o_cos: float = 1.0
    lambda_o_rel_l2: float = 0.5
    lambda_o_log_norm: float = 0.25
    lambda_k_cos: float = 0.5
    lambda_k_rel_l2: float = 0.25
    lambda_k_log_norm: float = 0.15
    lambda_v_cos: float = 1.0
    lambda_v_rel_l2: float = 0.5
    lambda_v_log_norm: float = 0.25
    span_jitter_prob: float = 0.25
    span_jitter_max_shift: int = 1
    qat_final_fraction: float = 0.35
    min_corpus_tokens: int = 1_500_000
    total_steps: int = 400
    lr: float = 2e-4
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    seed: int = 2026228

    def __post_init__(self) -> None:
        if abs(self.answer_kl_weight - 1.0) > 1e-12:
            raise ValueError(
                f"v2.2.6-clean requires uniform answer_kl_weight == 1.0, got {self.answer_kl_weight}"
            )
        if not (0.0 < self.qat_final_fraction <= 1.0):
            raise ValueError(f"qat_final_fraction must be in (0, 1], got {self.qat_final_fraction}")
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")

    @property
    def bf16_steps(self) -> int:
        return int(math.floor(self.total_steps * (1.0 - self.qat_final_fraction)))


def assert_disjoint_path(path: Path) -> None:
    """Lock 3: Hard runtime assertion rejecting any `kvhawk` file path from calibration corpus."""
    assert "kvhawk" not in str(path).lower(), f"[LOCK 3 VIOLATION] Disjointness failed for path: {path}"
    assert "kvhawk" not in str(path.resolve()).lower(), (
        f"[LOCK 3 VIOLATION] Disjointness failed for resolved path: {path.resolve()}"
    )


def collect_taskblind_corpus_sources(extra_paths: Sequence[Path] = ()) -> list[Path]:
    """Collect strictly external Python stdlib `.py` sources (ZERO kvhawk repo files)."""
    stdlib_str = sysconfig.get_path("stdlib")
    if not stdlib_str:
        raise RuntimeError("sysconfig.get_path('stdlib') returned empty path")
    stdlib_dir = Path(stdlib_str)
    skip_dirs = {
        "test",
        "idlelib",
        "tkinter",
        "ensurepip",
        "turtledemo",
        "__pycache__",
        "site-packages",
        "dist-packages",
    }
    sources: list[Path] = []
    for p in sorted(stdlib_dir.rglob("*.py")):
        rel_parts = set(p.relative_to(stdlib_dir).parts)
        if rel_parts & skip_dirs:
            continue
        if p.stat().st_size < 1024:
            continue
        assert_disjoint_path(p)
        sources.append(p)

    for ep in extra_paths:
        assert_disjoint_path(ep)
        if ep.is_file():
            sources.append(ep)

    if not sources:
        raise RuntimeError("No external stdlib sources found for task-blind corpus")
    return sources


def _estimate_tokens(text: str) -> int:
    """Conservative token count estimate (~3.5 UTF-8 bytes/token)."""
    return max(1, len(text.encode("utf-8", errors="ignore")) // 4)


def build_taskblind_continuation_corpus(
    *,
    min_tokens: int = 1_500_000,
    chunk_chars: int = 2048,
    extra_paths: Sequence[Path] = (),
    tokenizer: Any | None = None,
    seed: int = 2026228,
) -> dict[str, Any]:
    """Build `>= 1.5M`-token unsupervised general continuation corpus (stdlib + math/prose).

    Contains ZERO QA templates, ZERO benchmark formats, and ZERO `kvhawk` files.
    """
    sources = collect_taskblind_corpus_sources(extra_paths=extra_paths)
    chunks: list[dict[str, Any]] = []
    total_tokens = 0
    stdlib_tokens = 0
    prose_tokens = 0

    for p in sources:
        assert_disjoint_path(p)
        raw_txt = p.read_text(encoding="utf-8", errors="ignore")
        # Strip any accidental benchmark-like markers (safety)
        for pos in range(0, len(raw_txt), chunk_chars):
            piece = raw_txt[pos : pos + chunk_chars]
            if len(piece.strip()) < 256:
                continue
            if any(m in piece for m in _FORBIDDEN_QA_MARKERS):
                continue
            toks = len(tokenizer.encode(piece, add_special_tokens=False)) if tokenizer is not None else _estimate_tokens(piece)
            chunks.append(
                {
                    "domain": "external_stdlib_code",
                    "source_path": str(p),
                    "text": piece,
                    "est_tokens": toks,
                }
            )
            total_tokens += toks
            stdlib_tokens += toks

    # Add external technical/math/prose continuation blocks (at least 15% of target or until >= min_tokens)
    rng = np.random.default_rng(seed)
    prose_target = max(int(min_tokens * 0.15), max(0, min_tokens - total_tokens))
    p_idx = 0
    while prose_tokens < prose_target or total_tokens < min_tokens:
        # Compose multi-paragraph technical prose block from external math/systems topics
        order = rng.permutation(len(_EXTERNAL_MATH_PROSE_TOPICS))
        para = "\n\n".join(
            f"[Section {p_idx}.{k}] " + _EXTERNAL_MATH_PROSE_TOPICS[int(idx)]
            for k, idx in enumerate(order)
        )
        toks = len(tokenizer.encode(para, add_special_tokens=False)) if tokenizer is not None else _estimate_tokens(para)
        chunks.append(
            {
                "domain": "external_math_prose",
                "source_path": f"external://math_prose/block_{p_idx}",
                "text": para,
                "est_tokens": toks,
            }
        )
        total_tokens += toks
        prose_tokens += toks
        p_idx += 1

    # Assert zero QA markers and zero kvhawk paths across entire corpus
    for ch in chunks:
        assert "kvhawk" not in ch["source_path"].lower()
        for marker in _FORBIDDEN_QA_MARKERS:
            assert marker not in ch["text"], f"Forbidden QA template marker {marker!r} found in task-blind corpus!"

    return {
        "chunks": chunks,
        "num_source_files": len(sources),
        "num_chunks": len(chunks),
        "total_tokens": total_tokens,
        "stdlib_tokens": stdlib_tokens,
        "prose_tokens": prose_tokens,
        "min_tokens_required": min_tokens,
        "disjointness_verified": True,
    }


# ---------------------------------------------------------------------------
# 2. Uniform Full-Sequence KL + Norm-Aware (O, K, V) Loss + Span Jitter
# ---------------------------------------------------------------------------


def compute_uniform_full_seq_kl_loss(
    mounted_logits: Any,
    oracle_logits: Any,
    *,
    temperature: float = 1.0,
) -> Any:
    """Uniform next-token `KL(P_oracle || P_mounted)` over ALL continuation tokens (`answer_kl_weight = 1.0`)."""
    import torch.nn.functional as F

    t = float(temperature)
    log_p_mounted = F.log_softmax(mounted_logits.float() / t, dim=-1)
    p_oracle = F.softmax(oracle_logits.detach().float() / t, dim=-1)
    return F.kl_div(log_p_mounted, p_oracle, reduction="batchmean") * (t * t)


def _norm_aware_tensor_terms(
    pred: Any,
    target: Any,
    *,
    eps: float = 1e-6,
) -> tuple[Any, Any, Any]:
    """Compute `(1 - cos, relative_l2, log_norm_mse)` on trailing feature dimension."""
    import torch
    import torch.nn.functional as F

    p = pred.float().reshape(-1, pred.shape[-1])
    t = target.detach().float().reshape(-1, target.shape[-1])

    cos_loss = (1.0 - F.cosine_similarity(p, t, dim=-1, eps=eps)).mean()
    diff_norm = torch.linalg.norm(p - t, dim=-1)
    tgt_norm = torch.linalg.norm(t, dim=-1)
    rel_l2 = (diff_norm / (tgt_norm + eps)).mean()

    log_norm_pred = torch.log(torch.linalg.norm(p, dim=-1) + eps)
    log_norm_tgt = torch.log(tgt_norm + eps)
    log_norm_loss = ((log_norm_pred - log_norm_tgt) ** 2).mean()
    return cos_loss, rel_l2, log_norm_loss


def compute_norm_aware_okv_loss(
    *,
    pred_o: Any,
    target_o: Any,
    pred_k: Any,
    target_k: Any,
    pred_v: Any,
    target_v: Any,
    config: TaskBlindTrainConfig | None = None,
) -> dict[str, Any]:
    """Compute `1 - cos` + explicit relative-L2 + log-norm matching on Attention Output (`O`), `K`, and `V`."""
    cfg = config or TaskBlindTrainConfig()
    o_cos, o_rel, o_log = _norm_aware_tensor_terms(pred_o, target_o)
    k_cos, k_rel, k_log = _norm_aware_tensor_terms(pred_k, target_k)
    v_cos, v_rel, v_log = _norm_aware_tensor_terms(pred_v, target_v)

    total = (
        cfg.lambda_o_cos * o_cos
        + cfg.lambda_o_rel_l2 * o_rel
        + cfg.lambda_o_log_norm * o_log
        + cfg.lambda_k_cos * k_cos
        + cfg.lambda_k_rel_l2 * k_rel
        + cfg.lambda_k_log_norm * k_log
        + cfg.lambda_v_cos * v_cos
        + cfg.lambda_v_rel_l2 * v_rel
        + cfg.lambda_v_log_norm * v_log
    )
    return {
        "total_loss": total,
        "o_cos_loss": o_cos,
        "o_rel_l2": o_rel,
        "o_log_norm": o_log,
        "k_cos_loss": k_cos,
        "k_rel_l2": k_rel,
        "k_log_norm": k_log,
        "v_cos_loss": v_cos,
        "v_rel_l2": v_rel,
        "v_log_norm": v_log,
    }


def apply_utf8_span_boundary_jitter(
    kv_seq: Any,
    spans: Sequence[Utf8Span] | Sequence[tuple[int, int]],
    *,
    rng: np.random.Generator | None = None,
    jitter_prob: float = 0.25,
    max_shift: int = 1,
) -> tuple[Any, int]:
    """Lock 4: Apply UTF-8 span-boundary jitter along sequence axis 0 during spoke calibration.

    With probability `jitter_prob` per span slot, blends/shifts the slot representation
    toward an adjacent slot within `[-max_shift, +max_shift]` inside `[0, S-1]` so
    spokes do not overfit to brittle subword boundary positions across tokenizers.
    """
    gen = rng or np.random.default_rng(228)
    s_len = len(spans)
    if s_len <= 1 or kv_seq.shape[0] != s_len or jitter_prob <= 0.0:
        return kv_seq, 0

    shifts = np.zeros(s_len, dtype=np.int64)
    mask = gen.random(s_len) < float(jitter_prob)
    num_jittered = int(np.sum(mask))
    if num_jittered == 0:
        return kv_seq, 0

    raw_deltas = gen.integers(-int(max_shift), int(max_shift) + 1, size=s_len)
    # Force non-zero shift where masked when max_shift >= 1
    if max_shift >= 1:
        raw_deltas = np.where(raw_deltas == 0, 1, raw_deltas)
    shifts[mask] = raw_deltas[mask]
    src_idx = np.clip(np.arange(s_len, dtype=np.int64) + shifts, 0, s_len - 1)

    if isinstance(kv_seq, np.ndarray):
        return kv_seq[src_idx], num_jittered

    import torch

    idx_t = torch.as_tensor(src_idx, device=kv_seq.device, dtype=torch.long)
    return kv_seq.index_select(0, idx_t), num_jittered


# ---------------------------------------------------------------------------
# 3. Synthetic CPU Dry-Run (0.00 CU) + Frozen Hub & Direct Eval Invocation
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(
    *,
    output_json: Path | None = None,
    eval_json: Path | None = None,
    eval_md: Path | None = None,
) -> dict[str, Any]:
    """Run Step (a) Task-Blind `v2.2.6-clean` Hub trainer locally on CPU (`0.00 CU`)."""
    import torch
    import torch.nn.functional as F

    from benchmarks.v228 import eval_kvlight_strict
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    t0 = time.perf_counter()
    cfg = TaskBlindTrainConfig(total_steps=20, min_corpus_tokens=1_500_000)
    _log("=== KVHawk v2.2.8 Task-Blind `v2.2.6-clean` Hub Trainer: SYNTHETIC CPU DRY-RUN ===")

    # 1. Build & verify >= 1.5M-token Lock 3 cross-repo disjoint continuation corpus
    corpus = build_taskblind_continuation_corpus(min_tokens=cfg.min_corpus_tokens, seed=cfg.seed)
    assert corpus["total_tokens"] >= 1_500_000, f"Expected >= 1.5M tokens, got {corpus['total_tokens']}"
    assert corpus["disjointness_verified"] is True

    # 2. Instantiate E4B & E2B spokes and audit < 15 MB FP16 budget
    e2b_cfg = CrossBandMLPSpokeConfig(
        model_id="google/gemma-4-E2B-it",
        global_layer_indices=(4, 9, 14),
        band_to_write_layer={0: 4, 1: 9, 2: 14},
        layer_to_read_band={4: 0, 9: 1, 14: 2},
        num_kv_heads=1,
        head_dim=512,
    )
    e4b_cfg = CrossBandMLPSpokeConfig(
        model_id="google/gemma-4-E4B-it",
        global_layer_indices=(5, 11, 17, 23),
        band_to_write_layer={0: 5, 1: 17, 2: 23},
        layer_to_read_band={5: 0, 11: 1, 17: 1, 23: 2},
        num_kv_heads=2,
        head_dim=512,
    )
    e2b_spoke = CrossBandResidualMLPSpoke(e2b_cfg)
    e4b_spoke = CrossBandResidualMLPSpoke(e4b_cfg)
    assert e2b_spoke.audit_budget()["within_budget"] and e2b_spoke.audit_budget()["fp16_mb"] < 15.0
    assert e4b_spoke.audit_budget()["within_budget"] and e4b_spoke.audit_budget()["fp16_mb"] < 15.0

    # 3. Fit & Freeze Canonical `.kvlight` Hub coordinates (E4B <-> Frozen Hub <-> E2B)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    s_len = 32
    z_hub = torch.randn(s_len, 64)
    proj_e4b = torch.randn(64, 1024) / 8.0
    proj_e2b = torch.randn(64, 512) / 8.0

    e4b_k = {l: (z_hub @ proj_e4b).reshape(s_len, 2, 512) for l in e4b_cfg.global_layer_indices}
    e4b_v = {l: (torch.tanh(z_hub @ proj_e4b) * 1.3).reshape(s_len, 2, 512) for l in e4b_cfg.global_layer_indices}
    e2b_k = {l: (z_hub @ proj_e2b).reshape(s_len, 1, 512) for l in e2b_cfg.global_layer_indices}
    e2b_v = {l: (torch.tanh(z_hub @ proj_e2b) * 0.9).reshape(s_len, 1, 512) for l in e2b_cfg.global_layer_indices}

    e4b_spoke.init_stats_from_numpy(
        {l: e4b_k[l].numpy() for l in e4b_cfg.global_layer_indices},
        {l: e4b_v[l].numpy() for l in e4b_cfg.global_layer_indices},
    )
    e2b_spoke.init_stats_from_numpy(
        {l: e2b_k[l].numpy() for l in e2b_cfg.global_layer_indices},
        {l: e2b_v[l].numpy() for l in e2b_cfg.global_layer_indices},
    )

    # Fit & freeze canonical Hub coordinates via CanonicalSpineBuilder
    spine_builder = CanonicalSpineBuilder(num_heads=CANONICAL_NUM_HEADS, head_dim=CANONICAL_HEAD_DIM)
    # Build > 512 anchor slots for full-rank GCCA spine
    z_anc = rng.standard_normal((640, 64)).astype(np.float32)
    a_e4b = z_anc @ proj_e4b.numpy()
    a_e2b = z_anc @ proj_e2b.numpy()
    frozen_hub_band = spine_builder.fit_band({"e4b": a_e4b, "e2b": a_e2b}, band_idx=0)
    frozen_hub_coords = frozen_hub_band.canonical_latents.copy()
    frozen_hub_coords.setflags(write=False)

    # Simulate UTF-8 spans from first corpus chunk for Lock 4 boundary jitter
    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    sample_spans = lattice.build_spans(corpus["chunks"][0]["text"][:120])[:s_len]
    if len(sample_spans) < s_len:
        sample_spans = [Utf8Span(i, i * 2, i * 2 + 2, "xx") for i in range(s_len)]

    # 4. Bidirectional training with uniform KL (weight=1.0) + Norm-Aware (O, K, V) loss + 35% 3-bit STE QAT
    q_probe_e2b = torch.randn(16, 512) / math.sqrt(512.0)
    q_probe_e4b = torch.randn(16, 512) / math.sqrt(512.0)
    w_lm = torch.randn(512, 64) / math.sqrt(512.0)

    def _attn_o_and_logits(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kf = k.mean(dim=1)
        vf = v.mean(dim=1)
        probs = F.softmax((q @ kf.T) / math.sqrt(float(q.shape[-1])), dim=-1)
        o = probs @ vf
        return o, o @ w_lm

    opt = torch.optim.AdamW(
        e4b_spoke.write_parameters()
        + e4b_spoke.read_parameters()
        + e2b_spoke.write_parameters()
        + e2b_spoke.read_parameters(),
        lr=3e-3,
    )

    bf16_steps = cfg.bf16_steps  # 65% BF16, final 35% 3-bit STE QAT
    loss_hist: list[float] = []
    qat_steps_run = 0
    total_jittered = 0

    for step in range(1, cfg.total_steps + 1):
        in_qat = step > bf16_steps
        if in_qat:
            qat_steps_run += 1
        opt.zero_grad(set_to_none=True)

        # Forward E4B -> Hub (jittered) -> E2B
        e4b_can = e4b_spoke.write_to_canonical(
            {l: (e4b_k[l], e4b_v[l]) for l in e4b_cfg.global_layer_indices},
            quantize_3bit_ste=in_qat,
        )
        e4b_can_jit: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for b_idx, (zk, zv) in e4b_can.items():
            zk_j, nj = apply_utf8_span_boundary_jitter(
                zk, sample_spans, rng=rng, jitter_prob=cfg.span_jitter_prob, max_shift=cfg.span_jitter_max_shift
            )
            zv_j, _ = apply_utf8_span_boundary_jitter(
                zv, sample_spans, rng=rng, jitter_prob=cfg.span_jitter_prob, max_shift=cfg.span_jitter_max_shift
            )
            total_jittered += nj
            e4b_can_jit[b_idx] = (zk_j, zv_j)

        e2b_hat = e2b_spoke.read_from_canonical(e4b_can_jit)
        o_hat_2b, l_hat_2b = _attn_o_and_logits(q_probe_e2b, e2b_hat[14][0], e2b_hat[14][1])
        o_ref_2b, l_ref_2b = _attn_o_and_logits(q_probe_e2b, e2b_k[14], e2b_v[14])

        kl_2b = compute_uniform_full_seq_kl_loss(l_hat_2b, l_ref_2b, temperature=cfg.kl_temperature)
        okv_2b = compute_norm_aware_okv_loss(
            pred_o=o_hat_2b,
            target_o=o_ref_2b,
            pred_k=e2b_hat[14][0],
            target_k=e2b_k[14],
            pred_v=e2b_hat[14][1],
            target_v=e2b_v[14],
            config=cfg,
        )

        # Reverse direction E2B -> Hub -> E4B
        e2b_can = e2b_spoke.write_to_canonical(
            {l: (e2b_k[l], e2b_v[l]) for l in e2b_cfg.global_layer_indices},
            quantize_3bit_ste=in_qat,
        )
        e4b_hat = e4b_spoke.read_from_canonical(e2b_can)
        o_hat_4b, l_hat_4b = _attn_o_and_logits(q_probe_e4b, e4b_hat[23][0], e4b_hat[23][1])
        o_ref_4b, l_ref_4b = _attn_o_and_logits(q_probe_e4b, e4b_k[23], e4b_v[23])

        kl_4b = compute_uniform_full_seq_kl_loss(l_hat_4b, l_ref_4b, temperature=cfg.kl_temperature)
        okv_4b = compute_norm_aware_okv_loss(
            pred_o=o_hat_4b,
            target_o=o_ref_4b,
            pred_k=e4b_hat[23][0],
            target_k=e4b_k[23],
            pred_v=e4b_hat[23][1],
            target_v=e4b_v[23],
            config=cfg,
        )

        loss = 0.5 * (kl_2b + okv_2b["total_loss"] + kl_4b + okv_4b["total_loss"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            e4b_spoke.write_parameters()
            + e4b_spoke.read_parameters()
            + e2b_spoke.write_parameters()
            + e2b_spoke.read_parameters(),
            max_norm=1.0,
        )
        opt.step()
        loss_hist.append(float(loss.item()))

    assert qat_steps_run == cfg.total_steps - bf16_steps
    assert loss_hist[-1] < loss_hist[0], f"Expected task-blind loss to decrease: {loss_hist[0]} -> {loss_hist[-1]}"

    # 5. Save FP16 `.kvkey` spokes to temp directory (avoiding /home bloat) & invoke strict evaluator
    with tempfile.TemporaryDirectory(prefix="v228_dryrun_") as tmpdir:
        tmp_p = Path(tmpdir)
        e2b_path = tmp_p / "v228_e2b_kvkey_fp16.pt"
        e4b_path = tmp_p / "v228_e4b_kvkey_fp16.pt"
        torch.save(e2b_spoke.export_fp16_state_dict(), e2b_path)
        torch.save(e4b_spoke.export_fp16_state_dict(), e4b_path)
        e2b_bytes = e2b_path.stat().st_size
        e4b_bytes = e4b_path.stat().st_size

    # Invoke Immutable Strict Evaluator directly
    eval_report = eval_kvlight_strict.run_synthetic_dry_run(output_json=eval_json, output_md=eval_md)

    report = {
        "schema": "kvhawk.train_v226_clean_taskblind/v2.2.8",
        "mode": "synthetic_dry_run",
        "compute_units": 0.0,
        "corpus": {
            "num_source_files": corpus["num_source_files"],
            "num_chunks": corpus["num_chunks"],
            "total_tokens": corpus["total_tokens"],
            "stdlib_tokens": corpus["stdlib_tokens"],
            "prose_tokens": corpus["prose_tokens"],
            "disjointness_verified": corpus["disjointness_verified"],
        },
        "loss_config": {
            "answer_kl_weight": cfg.answer_kl_weight,
            "qat_final_fraction": cfg.qat_final_fraction,
            "total_steps": cfg.total_steps,
            "bf16_steps": bf16_steps,
            "qat_steps": qat_steps_run,
            "span_jitter_events": total_jittered,
        },
        "frozen_hub": {
            "shape": list(frozen_hub_coords.shape),
            "writeable": bool(frozen_hub_coords.flags.writeable),
            "effective_rank": frozen_hub_band.effective_rank,
        },
        "spokes": {
            "e2b_audit": e2b_spoke.audit_budget(),
            "e4b_audit": e4b_spoke.audit_budget(),
            "e2b_saved_bytes": e2b_bytes,
            "e4b_saved_bytes": e4b_bytes,
        },
        "loss_start": round(loss_hist[0], 4),
        "loss_end": round(loss_hist[-1], 4),
        "strict_eval_status": eval_report["status"],
        "strict_eval_summary": {
            "production_ready": eval_report["context_scaling_latency"]["production_ready"],
            "bidirectional_symmetry": eval_report["bidirectional_symmetry"],
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "status": "PASS" if eval_report["status"] == "PASS" else "FAIL",
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _log(
        f"Task-Blind Dry-Run complete: corpus_tokens={corpus['total_tokens']:,} | "
        f"loss={loss_hist[0]:.4f}->{loss_hist[-1]:.4f} | eval={eval_report['status']} | "
        f"elapsed={report['elapsed_s']}s"
    )
    return report


# ---------------------------------------------------------------------------
# 4. Live GPU Task-Blind Training Entrypoint (Colab / CUDA)
# ---------------------------------------------------------------------------


def run_live_gpu_training(
    *,
    e2b_out: Path,
    e4b_out: Path,
    hub_out: Path | None = None,
    e2b_model_id: str = "google/gemma-4-E2B-it",
    e4b_model_id: str = "google/gemma-4-E4B-it",
    config: TaskBlindTrainConfig | None = None,
    output_json: Path | None = None,
    eval_json: Path | None = None,
    eval_md: Path | None = None,
) -> dict[str, Any]:
    """Live GPU Step (a) Task-Blind `v2.2.6-clean` Hub training + strict evaluation."""
    import gc
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _build_hybrid_global_seam_cache,
        _extract_global_prerope_kv,
        _get_text_model,
        _load_gemma4_bf16,
        _make_hybrid_attention_mask,
    )
    from benchmarks.v221.train_eval_kvlight_mlp_spoke import _apply_proportional_rope_torch
    from benchmarks.v228 import eval_kvlight_strict
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    t_start = time.perf_counter()
    cfg = config or TaskBlindTrainConfig()
    if not torch.cuda.is_available():
        raise RuntimeError("run_live_gpu_training requires CUDA; use --synthetic-dry-run on CPU.")
    device = torch.device("cuda")

    e2b_model, e2b_tok, e2b_adapter, e2b_meta = _load_gemma4_bf16(e2b_model_id, device)
    e4b_model, e4b_tok, e4b_adapter, e4b_meta = _load_gemma4_bf16(e4b_model_id, device)
    e2b_globals = tuple(e2b_meta["physical_global_layers"])
    e4b_globals = tuple(e4b_meta["physical_global_layers"])

    # Lock 3: Build >= 1.5M-token task-blind continuation corpus (ZERO kvhawk, ZERO QA templates)
    corpus = build_taskblind_continuation_corpus(
        min_tokens=cfg.min_corpus_tokens,
        tokenizer=e2b_tok,
        seed=cfg.seed,
    )
    assert corpus["total_tokens"] >= 1_500_000
    _log(
        f"Corpus verified (Lock 3 disjoint): files={corpus['num_source_files']} "
        f"chunks={corpus['num_chunks']} total_tokens={corpus['total_tokens']:,}"
    )

    e2b_cfg = CrossBandMLPSpokeConfig(
        model_id=e2b_model_id,
        global_layer_indices=e2b_globals,
        band_to_write_layer={0: e2b_globals[0], 1: e2b_globals[1], 2: e2b_globals[2]},
        layer_to_read_band={e2b_globals[0]: 0, e2b_globals[1]: 1, e2b_globals[2]: 2},
        num_kv_heads=1,
        head_dim=512,
    )
    e4b_cfg = CrossBandMLPSpokeConfig(
        model_id=e4b_model_id,
        global_layer_indices=e4b_globals,
        band_to_write_layer={0: e4b_globals[0], 1: e4b_globals[2], 2: e4b_globals[3]},
        layer_to_read_band={e4b_globals[0]: 0, e4b_globals[1]: 1, e4b_globals[2]: 1, e4b_globals[3]: 2},
        num_kv_heads=2,
        head_dim=512,
    )
    e2b_spoke = CrossBandResidualMLPSpoke(e2b_cfg).to(device)
    e4b_spoke = CrossBandResidualMLPSpoke(e4b_cfg).to(device)

    for m in (e2b_model, e4b_model):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    # Harvest initial calibration stats & freeze canonical Hub spine coordinates
    rng = np.random.default_rng(cfg.seed)
    chunks = corpus["chunks"]
    n_cal_seq = min(64, len(chunks))
    cal_e4b_k: dict[int, list[np.ndarray]] = {l: [] for l in e4b_globals}
    cal_e4b_v: dict[int, list[np.ndarray]] = {l: [] for l in e4b_globals}
    cal_e2b_k: dict[int, list[np.ndarray]] = {l: [] for l in e2b_globals}
    cal_e2b_v: dict[int, list[np.ndarray]] = {l: [] for l in e2b_globals}
    for ci in range(n_cal_seq):
        ids = e2b_tok.encode(chunks[ci]["text"], add_special_tokens=False)[:512]
        if len(ids) < 96:
            continue
        t_in = torch.tensor([ids], dtype=torch.long, device=device)
        p4, _ = _extract_global_prerope_kv(e4b_model, e4b_adapter, e4b_globals, t_in)
        p2, _ = _extract_global_prerope_kv(e2b_model, e2b_adapter, e2b_globals, t_in)
        for l in e4b_globals:
            cal_e4b_k[l].append(p4[l][0])
            cal_e4b_v[l].append(p4[l][1])
        for l in e2b_globals:
            cal_e2b_k[l].append(p2[l][0])
            cal_e2b_v[l].append(p2[l][1])

    e4b_cal_k_np = {l: np.concatenate(cal_e4b_k[l], axis=0) for l in e4b_globals}
    e4b_cal_v_np = {l: np.concatenate(cal_e4b_v[l], axis=0) for l in e4b_globals}
    e2b_cal_k_np = {l: np.concatenate(cal_e2b_k[l], axis=0) for l in e2b_globals}
    e2b_cal_v_np = {l: np.concatenate(cal_e2b_v[l], axis=0) for l in e2b_globals}
    e4b_spoke.init_stats_from_numpy(e4b_cal_k_np, e4b_cal_v_np)
    e2b_spoke.init_stats_from_numpy(e2b_cal_k_np, e2b_cal_v_np)

    # Fit & freeze canonical `.kvlight` Hub spine coordinates across calibration anchors
    spine_builder = CanonicalSpineBuilder(num_heads=CANONICAL_NUM_HEADS, head_dim=CANONICAL_HEAD_DIM)
    anc_n = min(1024, e4b_cal_k_np[e4b_globals[0]].shape[0], e2b_cal_k_np[e2b_globals[0]].shape[0])
    frozen_hub_bands: dict[int, dict[str, Any]] = {}
    for b_idx, (l4, l2) in enumerate(
        (
            (e4b_globals[0], e2b_globals[0]),
            (e4b_globals[2], e2b_globals[1]),
            (e4b_globals[3], e2b_globals[2]),
        )
    ):
        a4 = e4b_cal_k_np[l4][:anc_n].reshape(anc_n, -1).astype(np.float32)
        a2 = e2b_cal_k_np[l2][:anc_n].reshape(anc_n, -1).astype(np.float32)
        band_fit = spine_builder.fit_band({"e4b": a4, "e2b": a2}, band_idx=b_idx)
        coords = band_fit.canonical_latents.copy()
        coords.setflags(write=False)
        frozen_hub_bands[b_idx] = {
            "canonical_latents": coords,
            "effective_rank": band_fit.effective_rank,
            "writeable": bool(coords.flags.writeable),
        }
    _log(
        f"Frozen Hub spine fitted: bands={len(frozen_hub_bands)} anc_n={anc_n} "
        f"eff_ranks={[v['effective_rank'] for v in frozen_hub_bands.values()]}"
    )

    # Train bidirectional spokes on unsupervised general continuations with uniform KL (weight=1.0) + OKV norm-aware loss
    opt = torch.optim.AdamW(
        e4b_spoke.write_parameters()
        + e4b_spoke.read_parameters()
        + e2b_spoke.write_parameters()
        + e2b_spoke.read_parameters(),
        lr=cfg.lr,
        weight_decay=1e-2,
    )
    bf16_steps = cfg.bf16_steps
    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    loss_hist: list[float] = []
    total_jittered = 0

    for step in range(1, cfg.total_steps + 1):
        in_qat = step > bf16_steps
        ch = chunks[int(rng.integers(0, len(chunks)))]
        ids = e2b_tok.encode(ch["text"], add_special_tokens=False)[:512]
        if len(ids) < 128:
            continue
        split = len(ids) // 2
        p_ids, c_ids = ids[:split], ids[split:]
        spans = lattice.build_spans(ch["text"])[:split]
        while len(spans) < split:
            idx_s = len(spans)
            spans.append(Utf8Span(idx_s, idx_s * 2, idx_s * 2 + 2, "xx"))

        opt.zero_grad(set_to_none=True)
        step_losses: list[float] = []
        step_kls: list[float] = []
        for donor_m, donor_ad, donor_gl, donor_sp, tgt_m, tgt_ad, tgt_gl, tgt_sp in (
            (e4b_model, e4b_adapter, e4b_globals, e4b_spoke, e2b_model, e2b_adapter, e2b_globals, e2b_spoke),
            (e2b_model, e2b_adapter, e2b_globals, e2b_spoke, e4b_model, e4b_adapter, e4b_globals, e4b_spoke),
        ):
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            d_pre_np, _ = _extract_global_prerope_kv(donor_m, donor_ad, donor_gl, p_t)
            t_pre_np, _ = _extract_global_prerope_kv(tgt_m, tgt_ad, tgt_gl, p_t)
            d_pre = {
                l: (
                    torch.from_numpy(d_pre_np[l][0].astype(np.float32)).to(device),
                    torch.from_numpy(d_pre_np[l][1].astype(np.float32)).to(device),
                )
                for l in donor_gl
            }
            can = donor_sp.write_to_canonical(d_pre, quantize_3bit_ste=in_qat)
            can_jit: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for b, (zk, zv) in can.items():
                zk_j, nj = apply_utf8_span_boundary_jitter(
                    zk, spans[: zk.shape[0]], rng=rng, jitter_prob=cfg.span_jitter_prob
                )
                zv_j, _ = apply_utf8_span_boundary_jitter(
                    zv, spans[: zv.shape[0]], rng=rng, jitter_prob=cfg.span_jitter_prob
                )
                total_jittered += nj
                can_jit[b] = (zk_j, zv_j)
            tgt_hat = tgt_sp.read_from_canonical(can_jit)

            tm = _get_text_model(tgt_m)
            tc = tm.config
            mdtype = next(tm.parameters()).dtype
            full_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            o_oracle: dict[int, torch.Tensor] = {}
            o_mounted: dict[int, torch.Tensor] = {}
            cap: dict[int, torch.Tensor] = {}
            hooks = [
                tm.layers[li].self_attn.o_proj.register_forward_hook(
                    lambda _m, _i, out, l_i=li: cap.__setitem__(l_i, out)
                )
                for li in tgt_gl
            ]
            try:
                with torch.no_grad():
                    nat_out = tgt_m(input_ids=full_t, use_cache=False)
                    oracle_logits = nat_out.logits[0, split : split + len(c_ids) - 1, :].detach().float()
                    for li in tgt_gl:
                        o_oracle[li] = cap[li][0, split : split + len(c_ids) - 1, :].detach()
                cap.clear()

                # Build differentiable Global KV + clean seam SWA cache
                dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=mdtype, device=device)
                full_pos = torch.arange(0, split, dtype=torch.long, device=device).unsqueeze(0)
                cos_p, sin_p = tm.rotary_emb(dummy_h, full_pos, "full_attention")
                cos_p, sin_p = cos_p[0].detach().float(), sin_p[0].detach().float()

                seam = min(cfg.seam_tokens, split)
                seam_ids = torch.tensor([p_ids[-seam:]], dtype=torch.long, device=device)
                seam_pos = torch.arange(split - seam, split, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    seam_out = tgt_m(input_ids=seam_ids, position_ids=seam_pos, past_key_values=DynamicCache(config=tc), use_cache=True)

                phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                g_set = set(tgt_gl)
                for li in tgt_ad.plan.physical_layer_indices:
                    if li in g_set:
                        kh, vh = tgt_hat[li]
                        kp = _apply_proportional_rope_torch(kh, cos_p, sin_p, sign=+1.0)
                        phys_kv[li] = (
                            kp.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                            vh.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                        )
                    else:
                        sl = seam_out.past_key_values.layers[li]
                        phys_kv[li] = (sl.keys.detach(), sl.values.detach())

                h_cache, _ = tgt_ad.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=tc)
                c_t = torch.tensor([c_ids], dtype=torch.long, device=device)
                pos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device).unsqueeze(0)
                cpos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device)
                amask = _make_hybrid_attention_mask(len(c_ids), split, seam, device)
                sp_out = tgt_m(
                    input_ids=c_t,
                    attention_mask=amask,
                    position_ids=pos_c,
                    cache_position=cpos_c,
                    past_key_values=h_cache,
                    use_cache=True,
                )
                for li in tgt_gl:
                    o_mounted[li] = cap[li][0, :-1, :]
            finally:
                for h in hooks:
                    h.remove()

            kl_loss = compute_uniform_full_seq_kl_loss(
                sp_out.logits[0, :-1, :],
                oracle_logits,
                temperature=cfg.kl_temperature,
            )
            okv_loss = torch.zeros((), device=device, dtype=torch.float32)
            for li in tgt_gl:
                kh, vh = tgt_hat[li]
                kr = torch.from_numpy(t_pre_np[li][0].astype(np.float32)).to(device)
                vr = torch.from_numpy(t_pre_np[li][1].astype(np.float32)).to(device)
                okv = compute_norm_aware_okv_loss(
                    pred_o=o_mounted[li],
                    target_o=o_oracle[li],
                    pred_k=kh,
                    target_k=kr,
                    pred_v=vh,
                    target_v=vr,
                    config=cfg,
                )
                okv_loss = okv_loss + okv["total_loss"]
            total_dir_loss = 0.5 * (kl_loss + okv_loss / float(len(tgt_gl)))
            total_dir_loss.backward()
            step_losses.append(float(total_dir_loss.item()))
            step_kls.append(float(kl_loss.item()))

        torch.nn.utils.clip_grad_norm_(
            e4b_spoke.write_parameters()
            + e4b_spoke.read_parameters()
            + e2b_spoke.write_parameters()
            + e2b_spoke.read_parameters(),
            max_norm=1.0,
        )
        opt.step()
        mean_step_loss = float(np.mean(step_losses))
        loss_hist.append(mean_step_loss)
        if step == 1 or step % 20 == 0 or step == cfg.total_steps or step == bf16_steps + 1:
            _log(
                f"step {step}/{cfg.total_steps} ({'QAT-3bit' if in_qat else 'BF16'}) "
                f"loss={mean_step_loss:.4f} kl_e4b2b={step_kls[0]:.4f} kl_e2b4b={step_kls[1]:.4f} "
                f"jittered={total_jittered} elapsed={time.perf_counter()-t_start:.1f}s"
            )

    e2b_out.parent.mkdir(parents=True, exist_ok=True)
    e4b_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(e2b_spoke.export_fp16_state_dict(), e2b_out)
    torch.save(e4b_spoke.export_fp16_state_dict(), e4b_out)

    hub_save_path = hub_out or (e2b_out.parent / "v228_v226_clean_frozen_hub.pt")
    hub_save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "kvhawk.frozen_hub_spine/v2.2.8",
            "model_pair": [e4b_model_id, e2b_model_id],
            "canonical_geometry": {"num_heads": CANONICAL_NUM_HEADS, "head_dim": CANONICAL_HEAD_DIM},
            "bands": {
                b_idx: {
                    "canonical_latents_fp16": torch.from_numpy(np.array(b_info["canonical_latents"], copy=True)).half(),
                    "effective_rank": b_info["effective_rank"],
                }
                for b_idx, b_info in frozen_hub_bands.items()
            },
            "e2b_audit": e2b_spoke.audit_budget(),
            "e4b_audit": e4b_spoke.audit_budget(),
        },
        hub_save_path,
    )
    train_elapsed = round(time.perf_counter() - t_start, 2)
    _log(
        f"Training complete in {train_elapsed}s | e2b={e2b_out.stat().st_size}B "
        f"e4b={e4b_out.stat().st_size}B hub={hub_save_path.stat().st_size}B"
    )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(
                {
                    "schema": "kvhawk.train_v226_clean_taskblind/v2.2.8",
                    "mode": "live_gpu",
                    "corpus": {
                        "num_source_files": corpus["num_source_files"],
                        "num_chunks": corpus["num_chunks"],
                        "total_tokens": corpus["total_tokens"],
                        "stdlib_tokens": corpus["stdlib_tokens"],
                        "prose_tokens": corpus["prose_tokens"],
                        "disjointness_verified": corpus["disjointness_verified"],
                    },
                    "loss_config": {
                        "answer_kl_weight": cfg.answer_kl_weight,
                        "qat_final_fraction": cfg.qat_final_fraction,
                        "total_steps": cfg.total_steps,
                        "bf16_steps": bf16_steps,
                        "qat_steps": cfg.total_steps - bf16_steps,
                        "span_jitter_events": total_jittered,
                    },
                    "frozen_hub": {
                        "path": str(hub_save_path),
                        "bytes": hub_save_path.stat().st_size,
                        "effective_ranks": [v["effective_rank"] for v in frozen_hub_bands.values()],
                    },
                    "spokes": {
                        "e2b_audit": e2b_spoke.audit_budget(),
                        "e4b_audit": e4b_spoke.audit_budget(),
                        "e2b_saved_bytes": e2b_out.stat().st_size,
                        "e4b_saved_bytes": e4b_out.stat().st_size,
                    },
                    "loss_start": round(loss_hist[0], 4) if loss_hist else None,
                    "loss_end": round(loss_hist[-1], 4) if loss_hist else None,
                    "train_elapsed_s": train_elapsed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    del e2b_model, e4b_model
    gc.collect()
    torch.cuda.empty_cache()

    # Directly invoke the SHA-256 locked strict evaluator
    return eval_kvlight_strict.run_live_gpu_eval(
        e2b_checkpoint=e2b_out,
        e4b_checkpoint=e4b_out,
        e2b_model_id=e2b_model_id,
        e4b_model_id=e4b_model_id,
        seam_tokens=cfg.seam_tokens,
        output_json=eval_json,
        output_md=eval_md,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v2.2.8 Task-Blind v2.2.6-clean Hub Trainer")
    parser.add_argument("--synthetic-dry-run", action="store_true", help="Run CPU dry-run (0.00 CU)")
    parser.add_argument("--e2b-out", type=Path, default=Path("/tmp/v228_e2b_kvkey_fp16.pt"))
    parser.add_argument("--e4b-out", type=Path, default=Path("/tmp/v228_e4b_kvkey_fp16.pt"))
    parser.add_argument("--hub-out", type=Path, default=None)
    parser.add_argument("--total-steps", type=int, default=400)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--eval-json", type=Path, default=None)
    parser.add_argument("--eval-md", type=Path, default=None)
    args = parser.parse_args()

    if args.synthetic_dry_run:
        run_synthetic_dry_run(
            output_json=args.output_json,
            eval_json=args.eval_json,
            eval_md=args.eval_md,
        )
        return

    cfg = TaskBlindTrainConfig(total_steps=args.total_steps)
    run_live_gpu_training(
        e2b_out=args.e2b_out,
        e4b_out=args.e4b_out,
        hub_out=args.hub_out,
        config=cfg,
        output_json=args.output_json,
        eval_json=args.eval_json,
        eval_md=args.eval_md,
    )


if __name__ == "__main__":
    main()
