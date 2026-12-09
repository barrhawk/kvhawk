#!/usr/bin/env python3
"""KVHawk v2.4.4 — True O(N) Star-Topology Zero-Shot Cross-Lab Teleport:
`Alibaba Qwen3-8B -> 3-bit .kvlight -> Meta Llama-3.1-8B` AND
`Meta Llama-3.1-8B -> 3-bit .kvlight -> Alibaba Qwen3-8B`
with ZERO pairwise training between Qwen3-8B and Llama-3.1-8B!

Architecture (Strict O(N) Star Topology — 0 pairwise adapter matrix, 0 hub drift):
  - Frozen Anchor Hub (from `v2.4.3b`, `--anchor-dir`):
      * `v243b_e4b_bf16.pt` & `v243b_e4b_qat3bit.pt` (FROZEN `E4B` spoke defining the
        canonical `6-band x 512d = 3,072d` hub; SHA-256 verified bit-exact before & after).
      * `v243b_qwen3_bf16.pt` & `v243b_qwen3_qat3bit.pt` (FROZEN `Qwen3-8B` spoke; NEVER
        loaded during Phase 0 or Phase 1 so zero Qwen3 leakage into Llama-3.1 is possible).
  - Spoke #3 (`NousResearch/Meta-Llama-3.1-8B-Instruct` -> Exact Same `6-Band x 512d` Hub):
      * 32 standard GQA RoPE layers `(0..31)` (`H_kv=8, D=128`, `1,024d/layer`, `32,768d` total).
      * Contiguous 6-band partition:
          `((0..4), (5..9), (10..14), (15..19), (20..25), (26..31))`
          widths `(5, 5, 5, 5, 6, 6)` layers = `(5120, 5120, 5120, 5120, 6144, 6144)` dims
          -> each band maps into `band_dim = 512` (`4 x 128`).
  - Phase 0 (Closed-Form Ridge Fit onto FROZEN `Z_anchor`):
      * On `N = 24,000` span-aligned tokens of `(E4B, Llama-3.1-8B)` from task-blind stdlib:
          - Compute FROZEN `Z_anchor = frozen_e4b_bf16.write_to_canonical(E4B_KV)`.
          - Per band `b = 0..5`: fit `W_hub_to_L[b]` and scale-regularized `W_L_to_hub[b]`
            (`reg_n_x = n * 1e-3 * (sigma_L,b^2 / g_dim)`).
          - Initialize `l3_spoke` with scale-normalized `read_mlp.out_scale = 2.0 * (sigma_L,b / sqrt(g_dim))`
            and `write_mlp.out_scale = 1.0`.
          - Evaluate held-out Phase 0 cross-family alignment (`E4B <-> Frozen Hub <-> Llama3`)
            with both uncentered and centered dynamic `R^2`.
  - Phase 1 (Train ONLY `l3_spoke` against FROZEN `e4b_spoke`; `Qwen3-8B` NEVER LOADED):
      * 500 BF16 steps against `frozen_e4b_bf16` -> save `v244_llama3_star_bf16.pt`.
      * 300 3-bit STE QAT steps against `frozen_e4b_qat3bit` (`quantize_3bit_ste=True`)
        -> save `v244_llama3_star_qat3bit.pt`.
      * Per-matrix RMS-scaled AdamW LR on `pls_base` (`weight_decay=0.0`), standard AdamW on
        `residual_parameters`. Assert frozen `e4b_spoke` SHA-256 unchanged!
  - Phase 2 (ZERO-SHOT TRANSITIVE EVALUATION on Locked `v2.2.8-eval-rev5`):
      * Unload `E4B` from VRAM, load `Qwen/Qwen3-8B` + frozen `v243b_qwen3_{bf16,qat3bit}.pt`
        alongside `Llama-3.1-8B` + `v244_llama3_star_{bf16,qat3bit}.pt`.
      * Evaluate `Qwen3-8B -> 3-bit .kvlight -> Llama-3.1-8B` and
        `Llama-3.1-8B -> 3-bit .kvlight -> Qwen3-8B` (both `bf16` & `3bit`) across all
        `N = 65` tasks (`25` SemCF + `20` CodeQA + `20` MultiTurn), all 7 arms, real 3-bit
        `.kvlight` wire roundtrip, `ZeroPrefixLeakageGuard`, per-bucket JSONL flush, and
        `scripts/grade_v228_phase2.py` vs both `wrong_cartridge` and `seam_only`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from benchmarks.v228.train_v226_clean_taskblind import build_taskblind_continuation_corpus
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    HubLockConfig,
    KVLightHeader,
    KVLightPayload,
    PLSHubResult,
    Utf8SpanLattice,
    attention_weighted_v_concentration_loss,
    compute_hub_gauge_lock_loss,
    compute_token_attention_weights,
    compute_unaligned_moment_tether,
    evaluate_true_cross_family_angle,
    extract_hf_token_byte_spans,
    fit_cross_covariance_pls_hub,
    hub_read_noise_schedule,
    inject_hub_read_noise,
    safe_residual_out_scale,
    wrong_cartridge_contrastive_kl_margin_loss,
)
from kvhawk.light.trickshot import apply_rotary_pos_emb_torch

E4B_MODEL_ID = "google/gemma-4-E4B-it"
QWEN3_MODEL_ID = "Qwen/Qwen3-8B"
LLAMA3_PRIMARY_MODEL_ID = "NousResearch/Meta-Llama-3.1-8B-Instruct"
LLAMA3_FALLBACK_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

E4B_GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23)
E4B_NUM_KV_HEADS = 2
E4B_HEAD_DIM = 512

QWEN3_NUM_LAYERS = 36
QWEN3_LAYERS: tuple[int, ...] = tuple(range(QWEN3_NUM_LAYERS))
QWEN3_NUM_KV_HEADS = 8
QWEN3_NUM_Q_HEADS = 32
QWEN3_HEAD_DIM = 128

LLAMA3_NUM_LAYERS = 32
LLAMA3_LAYERS: tuple[int, ...] = tuple(range(LLAMA3_NUM_LAYERS))
LLAMA3_NUM_KV_HEADS = 8
LLAMA3_NUM_Q_HEADS = 32
LLAMA3_HEAD_DIM = 128

HUB_NUM_BANDS = 6
BAND_DIM = CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM  # 512
HUB_DIM = HUB_NUM_BANDS * BAND_DIM  # 3072

QWEN3_LAYER_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5),
    (6, 7, 8, 9, 10, 11),
    (12, 13, 14, 15, 16, 17),
    (18, 19, 20, 21, 22, 23),
    (24, 25, 26, 27, 28, 29),
    (30, 31, 32, 33, 34, 35),
)

# Exact 6-band partition of Llama-3.1-8B's 32 layers (widths: 5,5,5,5,6,6 = 32 layers)
# Per-band flat dims: (5120, 5120, 5120, 5120, 6144, 6144) -> 6 x 512d frozen hub!
LLAMA3_STAR_LAYER_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8, 9),
    (10, 11, 12, 13, 14),
    (15, 16, 17, 18, 19),
    (20, 21, 22, 23, 24, 25),
    (26, 27, 28, 29, 30, 31),
)
LLAMA3_STAR_GROUP_DIMS: tuple[int, ...] = tuple(
    len(g) * LLAMA3_NUM_KV_HEADS * LLAMA3_HEAD_DIM for g in LLAMA3_STAR_LAYER_GROUPS
)

EXPECTED_EVAL_REV5_SHA256 = "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"

ANCHOR_CKPT_FILES: dict[str, str] = {
    "e4b_bf16": "v243b_e4b_bf16.pt",
    "e4b_qat3bit": "v243b_e4b_qat3bit.pt",
    "qwen3_bf16": "v243b_qwen3_bf16.pt",
    "qwen3_qat3bit": "v243b_qwen3_qat3bit.pt",
}


def _log(msg: str) -> None:
    print(f"[v244-star {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class V244StarTrainConfig:
    """Configuration for v2.4.4 O(N) Star-Topology Spoke #3 (Llama-3.1-8B -> Frozen E4B Hub)."""

    num_bands: int = HUB_NUM_BANDS
    ridge_reg_z: float = 1e-4
    ridge_reg_x: float = 1e-3
    phase0_train_seqs: int = 240
    phase0_val_seqs: int = 32
    phase0_seq_max_tokens: int = 320
    phase0_max_rows: int = 24_000

    stage1_bank_size: int = 256
    stage1_bf16_steps: int = 500
    stage1_qat_steps: int = 300
    stage1_bf16_lr: float = 2e-4
    stage1_bf16_min_lr: float = 4e-5
    stage1_qat_lr: float = 4e-5
    stage1_qat_min_lr: float = 1e-5
    pls_base_rel_lr_bf16: float = 1.5e-3
    pls_base_rel_lr_qat: float = 4.0e-4
    weight_decay: float = 1e-2

    llama3_band_hidden_dim: int = 160
    fc2_clamp: float = 0.05
    residual_out_scale: float = 1.0

    min_corpus_tokens: int = 1_500_000
    max_seq_tokens: int = 384
    min_seq_tokens: int = 160
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    fluency_floor: float = 0.05
    delta_nll_cap: float = 5.0

    contrastive_margin: float = 0.5
    lambda_logit_kl: float = 1.0
    lambda_contrastive_margin: float = 1.0
    lambda_coupled_wo: float = 0.5
    lambda_v_conc: float = 1.0
    lambda_o_cos: float = 1.5

    # v2.4.5 Hub-Locked Star-Topology recipe (locks Spoke #3 onto exact frozen E4B hub gauge)
    hub_lock: bool = True
    max_residual_out_scale: float = 1.0
    gauge_bank_rows: int = 2048
    gauge_batch_size: int = 256
    lambda_gauge_mse: float = 0.50
    lambda_gauge_cos: float = 0.50
    lambda_moment_tether: float = 0.15
    read_noise_rel_std_bf16: float = 0.08
    read_noise_rel_std_qat: float = 0.12
    read_noise_rank_mix: float = 0.35

    seed: int = 2026244

    @property
    def hub_dim(self) -> int:
        return int(self.num_bands) * CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM

    @property
    def stage1_total_steps(self) -> int:
        return int(self.stage1_bf16_steps) + int(self.stage1_qat_steps)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_strict_eval_sha() -> str:
    """Verify `benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256` matches locked `v2.2.8-eval-rev5`."""
    sha_file = _REPO_ROOT / "benchmarks" / "v228" / "EVAL_KVLIGHT_STRICT.sha256"
    eval_file = _REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"
    if not sha_file.exists() or not eval_file.exists():
        raise FileNotFoundError(f"Missing strict eval lock files: {sha_file}, {eval_file}")
    expected_sha = sha_file.read_text(encoding="utf-8").strip().splitlines()[0].split()[0]
    if expected_sha != EXPECTED_EVAL_REV5_SHA256:
        raise RuntimeError(
            f"EVAL_KVLIGHT_STRICT.sha256 mismatch: expected rev5 {EXPECTED_EVAL_REV5_SHA256}, got {expected_sha}"
        )
    actual_sha = sha256_file(eval_file)
    if actual_sha != expected_sha:
        raise RuntimeError(f"Strict eval SHA mismatch: expected {expected_sha}, got {actual_sha}")
    _log(f"Verified locked v2.2.8-eval-rev5 SHA-256: {actual_sha}")
    return actual_sha


def compute_spoke_state_sha256(spoke: Any) -> str:
    """Deterministic SHA-256 over ALL parameters & buffers of a spoke module (bit-exact)."""
    h = hashlib.sha256()
    sd = spoke.state_dict()
    for k in sorted(sd.keys()):
        v = sd[k].detach().cpu().contiguous()
        arr = v.numpy()
        h.update(k.encode("utf-8"))
        h.update(b"|")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"|")
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(b"|")
        h.update(arr.tobytes())
    return h.hexdigest()


def freeze_spoke(spoke: Any) -> str:
    """Hard-freeze a spoke (`eval()`, `requires_grad_(False)`) and return its SHA-256 digest."""
    spoke.eval()
    for p in spoke.parameters():
        p.requires_grad_(False)
        p.grad = None
    n_trainable = sum(int(p.numel()) for p in spoke.parameters() if p.requires_grad)
    if n_trainable != 0:
        raise RuntimeError(f"Expected 0 trainable params on frozen spoke, got {n_trainable}")
    return compute_spoke_state_sha256(spoke)


def _cosine_anneal(step: int, total_steps: int, start_val: float, end_val: float) -> float:
    frac = min(1.0, max(0.0, float(step - 1) / float(max(1, total_steps - 1))))
    return float(end_val) + 0.5 * (float(start_val) - float(end_val)) * (1.0 + math.cos(math.pi * frac))


def cut_donor_prefix_at_seam_byte(
    donor_bspans: Sequence[tuple[int, int]],
    seam_start_byte: int,
) -> list[int]:
    """Return donor token indices strictly before `seam_start_byte` (0% `Utf8SpanLattice`)."""
    keep = [i for i, (_bs, be) in enumerate(donor_bspans) if int(be) <= int(seam_start_byte)]
    if not keep:
        keep = [0]
    return keep


def _split_text_at_midpoint(text: str) -> tuple[str, str]:
    mid = len(text) // 2
    ws = text.find(" ", mid)
    if ws == -1 or ws > int(len(text) * 0.7):
        ws = text.rfind(" ", 0, mid)
    if ws <= 0 or ws >= len(text) - 8:
        ws = mid
    return text[:ws], text[ws:]


def _extract_body_byte_spans(
    tokenizer: Any,
    hdr_str: str,
    body_text: str,
) -> tuple[list[int], int, list[tuple[int, int]]]:
    full_str = hdr_str + body_text
    full_ids, full_byte_spans = extract_hf_token_byte_spans(tokenizer, full_str, add_special_tokens=False)
    hdr_byte_len = len(hdr_str.encode("utf-8"))
    body_byte_len = len(body_text.encode("utf-8"))

    hdr_tok_len = len(full_ids)
    for idx, (bs, be) in enumerate(full_byte_spans):
        if be > hdr_byte_len or (bs >= hdr_byte_len and be >= bs):
            hdr_tok_len = idx
            break
    if hdr_tok_len == 0 and hdr_str:
        hdr_tok_len = 1

    body_spans: list[tuple[int, int]] = []
    for bs, be in full_byte_spans[hdr_tok_len:]:
        s = max(0, min(bs - hdr_byte_len, body_byte_len))
        e = max(s, min(be - hdr_byte_len, body_byte_len))
        body_spans.append((s, e))
    return full_ids, hdr_tok_len, body_spans


def _format_chat_prefix_query(
    tokenizer: Any,
    prefix_text: str,
    query_text: str,
    *,
    tag: str,
    enable_thinking: bool | None = None,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    """Split `apply_chat_template(...)` at sentinel into prefix + query."""
    sentinel = f"__KVHAWK_V244_{tag}_SPLIT__"
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    full_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": prefix_text + sentinel + query_text}],
        **kwargs,
    )
    sp = full_str.index(sentinel)
    prefix_str = full_str[:sp]
    query_str = full_str[sp + len(sentinel) :]
    assert prefix_str.endswith(prefix_text), f"{tag} template must end with prefix_text"
    hdr_str = prefix_str[: len(prefix_str) - len(prefix_text)]
    p_ids, hdr_len, body_bspans = _extract_body_byte_spans(tokenizer, hdr_str, prefix_text)
    q_ids = tokenizer.encode(query_str, add_special_tokens=False)
    return p_ids, hdr_len, body_bspans, q_ids


def _format_e4b_prefix_query(
    e4b_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    return _format_chat_prefix_query(e4b_tok, prefix_text, query_text, tag="E4B", enable_thinking=False)


def _format_qwen3_prefix_query(
    q3_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    return _format_chat_prefix_query(q3_tok, prefix_text, query_text, tag="QWEN3", enable_thinking=False)


def _format_llama3_prefix_query(
    l3_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    return _format_chat_prefix_query(l3_tok, prefix_text, query_text, tag="LLAMA3", enable_thinking=None)


def _build_qwen3_turn2_ids(q3_tok: Any, turn2_query: str) -> list[int]:
    """Encode Qwen3 MultiTurn Turn 2 user turn with `enable_thinking=False`."""
    sentinel = "__KVHAWK_V244_Q3_T2_A1__"
    rendered = q3_tok.apply_chat_template(
        [
            {"role": "user", "content": "__T1__"},
            {"role": "assistant", "content": sentinel},
            {"role": "user", "content": turn2_query},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    idx = rendered.index(sentinel)
    t2_str = rendered[idx + len(sentinel) :]
    return q3_tok.encode(t2_str, add_special_tokens=False)


def _build_llama3_turn2_ids(l3_tok: Any, turn2_query: str) -> list[int]:
    """Encode Llama-3.1 MultiTurn Turn 2 user turn cleanly."""
    sentinel = "__KVHAWK_V244_L3_T2_A1__"
    rendered = l3_tok.apply_chat_template(
        [
            {"role": "user", "content": "__T1__"},
            {"role": "assistant", "content": sentinel},
            {"role": "user", "content": turn2_query},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    idx = rendered.index(sentinel)
    t2_str = rendered[idx + len(sentinel) :]
    return l3_tok.encode(t2_str, add_special_tokens=False)


# ---------------------------------------------------------------------------
# 1. Phase 0 Closed-Form Star Ridge Fit onto FROZEN Hub Coordinates (ZERO_TORCH_OK)
# ---------------------------------------------------------------------------


@dataclass
class StarBandRidgeResult:
    """Closed-form ridge projection between one layer band of Spoke #3 and FROZEN Hub band `b`."""

    band_index: int
    g_dim: int
    band_dim: int
    n_samples: int
    mu_L: np.ndarray  # (g_dim,) float32
    sigma_L: float
    mu_Z: np.ndarray  # (band_dim,) float32
    sigma_Z: float
    W_L_to_hub: np.ndarray  # (g_dim, band_dim) float32
    W_hub_to_L: np.ndarray  # (band_dim, g_dim) float32
    ridge_reg_z: float
    ridge_reg_x: float
    reg_n_z: float
    reg_n_x: float
    mu_z_rel_norm: float
    layer_group: tuple[int, ...] = ()

    def project_L_to_hub(self, X_L_b: np.ndarray) -> np.ndarray:
        x = np.asarray(X_L_b, dtype=np.float64).reshape(-1, self.g_dim)
        return (
            (x - self.mu_L.astype(np.float64)[None, :]) @ self.W_L_to_hub.astype(np.float64)
            + self.mu_Z.astype(np.float64)[None, :]
        ).astype(np.float32)

    def reconstruct_hub_to_L(self, Z_b: np.ndarray) -> np.ndarray:
        z = np.asarray(Z_b, dtype=np.float64).reshape(-1, self.band_dim)
        return (
            (z - self.mu_Z.astype(np.float64)[None, :]) @ self.W_hub_to_L.astype(np.float64)
            + self.mu_L.astype(np.float64)[None, :]
        ).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "band_index": int(self.band_index),
            "g_dim": int(self.g_dim),
            "band_dim": int(self.band_dim),
            "n_samples": int(self.n_samples),
            "mu_L": self.mu_L,
            "sigma_L": float(self.sigma_L),
            "mu_Z": self.mu_Z,
            "sigma_Z": float(self.sigma_Z),
            "W_L_to_hub": self.W_L_to_hub,
            "W_hub_to_L": self.W_hub_to_L,
            "ridge_reg_z": float(self.ridge_reg_z),
            "ridge_reg_x": float(self.ridge_reg_x),
            "reg_n_z": float(self.reg_n_z),
            "reg_n_x": float(self.reg_n_x),
            "mu_z_rel_norm": float(self.mu_z_rel_norm),
            "layer_group": list(self.layer_group),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StarBandRidgeResult":
        return cls(
            band_index=int(d["band_index"]),
            g_dim=int(d["g_dim"]),
            band_dim=int(d["band_dim"]),
            n_samples=int(d["n_samples"]),
            mu_L=np.asarray(d["mu_L"], dtype=np.float32),
            sigma_L=float(d["sigma_L"]),
            mu_Z=np.asarray(d["mu_Z"], dtype=np.float32),
            sigma_Z=float(d["sigma_Z"]),
            W_L_to_hub=np.asarray(d["W_L_to_hub"], dtype=np.float32),
            W_hub_to_L=np.asarray(d["W_hub_to_L"], dtype=np.float32),
            ridge_reg_z=float(d["ridge_reg_z"]),
            ridge_reg_x=float(d["ridge_reg_x"]),
            reg_n_z=float(d["reg_n_z"]),
            reg_n_x=float(d["reg_n_x"]),
            mu_z_rel_norm=float(d["mu_z_rel_norm"]),
            layer_group=tuple(int(x) for x in d.get("layer_group", ())),
        )


@dataclass
class StarSpokeRidgeResult:
    """Complete multi-band closed-form ridge fit onto FROZEN anchor hub coordinates `Z_anchor`."""

    num_bands: int
    band_dim: int
    group_dims: tuple[int, ...]
    n_samples: int
    bands: tuple[StarBandRidgeResult, ...]

    @property
    def d_total(self) -> int:
        return int(sum(self.group_dims))

    def project_L_to_hub(self, X_L: np.ndarray) -> np.ndarray:
        """Project `(N, sum(group_dims))` -> `(num_bands, N, band_dim)` float32."""
        x = np.asarray(X_L, dtype=np.float64).reshape(-1, self.d_total)
        parts: list[np.ndarray] = []
        off = 0
        for bh in self.bands:
            parts.append(bh.project_L_to_hub(x[:, off : off + bh.g_dim]))
            off += bh.g_dim
        return np.stack(parts, axis=0).astype(np.float32)

    def reconstruct_hub_to_L(self, Z_anchor: np.ndarray) -> np.ndarray:
        """Reconstruct `(num_bands, N, band_dim)` -> `(N, sum(group_dims))` float32."""
        z = np.asarray(Z_anchor, dtype=np.float64)
        if z.ndim == 4:
            z = z.reshape(self.num_bands, z.shape[1], self.band_dim)
        parts = [bh.reconstruct_hub_to_L(z[b]) for b, bh in enumerate(self.bands)]
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_bands": int(self.num_bands),
            "band_dim": int(self.band_dim),
            "group_dims": list(self.group_dims),
            "n_samples": int(self.n_samples),
            "bands": [b.to_dict() for b in self.bands],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StarSpokeRidgeResult":
        return cls(
            num_bands=int(d["num_bands"]),
            band_dim=int(d["band_dim"]),
            group_dims=tuple(int(x) for x in d["group_dims"]),
            n_samples=int(d["n_samples"]),
            bands=tuple(StarBandRidgeResult.from_dict(x) for x in d["bands"]),
        )


def fit_star_spoke_to_frozen_hub(
    Z_anchor: np.ndarray,
    X_L: np.ndarray,
    *,
    group_dims: Sequence[int],
    layer_groups: Sequence[Sequence[int]] | None = None,
    ridge_reg_z: float = 1e-4,
    ridge_reg_x: float = 1e-3,
    max_rows: int = 24_000,
    label: str = "kv",
    use_cuda: bool | None = None,
) -> StarSpokeRidgeResult:
    """Closed-form ridge fit mapping Spoke #3 bands <-> FROZEN canonical hub `Z_anchor`.

    For each band `b = 0..num_bands-1` (supporting non-uniform `group_dims`, e.g.
    `(5120, 5120, 5120, 5120, 6144, 6144)` for Llama-3.1-8B's `[5,5,5,5,6,6]` partition):
      1. Center `X_L,b` (`mu_L,b`, `sigma_L,b`) and `Z_anchor,b` (`mu_Z,b`, `sigma_Z,b`).
      2. `W_hub_to_L[b] = solve(Z_b^T Z_b + reg_n_z I, Z_b^T X_L_c,b)`
         with `reg_n_z = n * ridge_reg_z * max(sigma_Z,b^2 / band_dim, 1e-8)`.
      3. `W_L_to_hub[b] = solve(X_L_c,b^T X_L_c,b + reg_n_x I, X_L_c,b^T Z_b)`
         with `reg_n_x = n * ridge_reg_x * max(sigma_L,b^2 / g_dim, 1e-8)`.
         Uses exact Woodbury dual `X_c^T solve(X_c X_c^T + reg_n_x I_N, Z_b)` when `n < g_dim`
         (mathematically identical to primal, making full-dim CPU verification instant).

    Strictly `ZERO_TORCH_OK` on module import; runs on CUDA float32 when available (`< 2s/band`)
    and pure NumPy float64 on CPU.
    """
    g_dims = tuple(int(g) for g in group_dims)
    num_bands = len(g_dims)
    if num_bands < 1:
        raise ValueError("group_dims must be non-empty")

    z_arr = np.asarray(Z_anchor)
    if z_arr.ndim == 4:
        # (num_bands, N, C_H, C_D) -> (num_bands, N, band_dim)
        z_arr = z_arr.reshape(z_arr.shape[0], z_arr.shape[1], -1)
    if z_arr.ndim != 3:
        raise ValueError(f"Expected Z_anchor shape (num_bands, N, band_dim), got {z_arr.shape}")
    if int(z_arr.shape[0]) != num_bands:
        raise ValueError(f"Z_anchor bands {z_arr.shape[0]} != len(group_dims) {num_bands}")

    x_arr = np.asarray(X_L)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected X_L shape (N, sum(group_dims)), got {x_arr.shape}")
    if int(x_arr.shape[0]) != int(z_arr.shape[1]):
        raise ValueError(f"Sample mismatch: Z_anchor N={z_arr.shape[1]} vs X_L N={x_arr.shape[0]}")
    if int(x_arr.shape[1]) != sum(g_dims):
        raise ValueError(f"Feature dim mismatch: X_L D={x_arr.shape[1]} vs sum(group_dims)={sum(g_dims)}")

    n_raw = int(x_arr.shape[0])
    if n_raw < 2:
        raise ValueError(f"Need at least 2 span-aligned rows, got N={n_raw}")
    if max_rows > 0 and n_raw > int(max_rows):
        idx_sub = np.linspace(0, n_raw - 1, int(max_rows), dtype=np.int64)
        z_in = np.asarray(z_arr[:, idx_sub, :])
        x_in = np.asarray(x_arr[idx_sub, :])
        _log(f"[Phase 0 Star-Ridge:{label}] Subsampled calibration rows {n_raw:,} -> {len(idx_sub):,} (strided)")
    else:
        z_in = z_arr
        x_in = x_arr

    n = int(x_in.shape[0])
    band_dim = int(z_in.shape[2])
    lg_tuples: tuple[tuple[int, ...], ...] = (
        tuple(tuple(int(i) for i in g) for g in layer_groups)
        if layer_groups is not None
        else tuple(() for _ in range(num_bands))
    )

    if use_cuda is None:
        use_cuda = False
        try:
            import torch as _t_mod

            if _t_mod.cuda.is_available():
                major, _minor = _t_mod.cuda.get_device_capability(0)
                use_cuda = int(major) >= 7
        except Exception:
            use_cuda = False

    bands_out: list[StarBandRidgeResult] = []
    off = 0

    if use_cuda:
        import torch

        dev = torch.device("cuda")
        eye_b = torch.eye(band_dim, dtype=torch.float32, device=dev)
        for b, g_dim in enumerate(g_dims):
            tb0 = time.perf_counter()
            xb = torch.from_numpy(np.ascontiguousarray(x_in[:, off : off + g_dim])).to(device=dev, dtype=torch.float32)
            zb_raw = torch.from_numpy(np.ascontiguousarray(z_in[b])).to(device=dev, dtype=torch.float32)
            off += g_dim

            mu_l = xb.mean(dim=0)
            xc = xb - mu_l.unsqueeze(0)
            sigma_l = max(float(torch.linalg.matrix_norm(xc, ord="fro").item() / math.sqrt(float(n))), 1e-8)

            mu_z = zb_raw.mean(dim=0)
            zc = zb_raw - mu_z.unsqueeze(0)
            sigma_z = max(float(torch.linalg.matrix_norm(zc, ord="fro").item() / math.sqrt(float(n))), 1e-8)
            mu_z_rel = float(torch.linalg.vector_norm(mu_z).item()) / sigma_z

            reg_n_z = float(n) * float(ridge_reg_z) * max((sigma_z ** 2) / float(band_dim), 1e-8)
            gz = zc.T @ zc
            gz = 0.5 * (gz + gz.T) + reg_n_z * eye_b
            w_h2l = torch.linalg.solve(gz, zc.T @ xc)

            reg_n_x = float(n) * float(ridge_reg_x) * max((sigma_l ** 2) / float(g_dim), 1e-8)
            if n >= g_dim:
                gx = xc.T @ xc
                gx = 0.5 * (gx + gx.T) + reg_n_x * torch.eye(g_dim, dtype=torch.float32, device=dev)
                w_l2h = torch.linalg.solve(gx, xc.T @ zc)
                del gx
            else:
                kx = xc @ xc.T
                kx = 0.5 * (kx + kx.T) + reg_n_x * torch.eye(n, dtype=torch.float32, device=dev)
                w_l2h = xc.T @ torch.linalg.solve(kx, zc)
                del kx

            bands_out.append(
                StarBandRidgeResult(
                    band_index=b,
                    g_dim=g_dim,
                    band_dim=band_dim,
                    n_samples=n,
                    mu_L=mu_l.cpu().numpy().astype(np.float32),
                    sigma_L=float(sigma_l),
                    mu_Z=mu_z.cpu().numpy().astype(np.float32),
                    sigma_Z=float(sigma_z),
                    W_L_to_hub=w_l2h.cpu().numpy().astype(np.float32),
                    W_hub_to_L=w_h2l.cpu().numpy().astype(np.float32),
                    ridge_reg_z=float(ridge_reg_z),
                    ridge_reg_x=float(ridge_reg_x),
                    reg_n_z=float(reg_n_z),
                    reg_n_x=float(reg_n_x),
                    mu_z_rel_norm=float(mu_z_rel),
                    layer_group=lg_tuples[b],
                )
            )
            del xb, zb_raw, xc, zc, gz, w_h2l, w_l2h
            torch.cuda.synchronize(dev)
            _log(
                f"[Phase 0 Star-Ridge:{label}] Band {b + 1}/{num_bands} (g_dim={g_dim}, N={n:,}) "
                f"fitted on CUDA in {time.perf_counter() - tb0:.2f}s | sigma_L={sigma_l:.3f} "
                f"sigma_Z={sigma_z:.3f} mu_Z_rel={mu_z_rel:.4f}"
            )
        del eye_b
        torch.cuda.empty_cache()
    else:
        eye_b_np = np.eye(band_dim, dtype=np.float64)
        for b, g_dim in enumerate(g_dims):
            tb0 = time.perf_counter()
            xb = np.asarray(x_in[:, off : off + g_dim], dtype=np.float64)
            zb_raw = np.asarray(z_in[b], dtype=np.float64)
            off += g_dim

            mu_l = np.mean(xb, axis=0)
            xc = xb - mu_l[None, :]
            sigma_l = max(float(np.linalg.norm(xc, ord="fro") / math.sqrt(float(n))), 1e-8)

            mu_z = np.mean(zb_raw, axis=0)
            zc = zb_raw - mu_z[None, :]
            sigma_z = max(float(np.linalg.norm(zc, ord="fro") / math.sqrt(float(n))), 1e-8)
            mu_z_rel = float(np.linalg.norm(mu_z)) / sigma_z

            reg_n_z = float(n) * float(ridge_reg_z) * max((sigma_z ** 2) / float(band_dim), 1e-8)
            gz = zc.T @ zc
            gz = 0.5 * (gz + gz.T) + reg_n_z * eye_b_np
            w_h2l = np.linalg.solve(gz, zc.T @ xc)

            reg_n_x = float(n) * float(ridge_reg_x) * max((sigma_l ** 2) / float(g_dim), 1e-8)
            if n >= g_dim:
                gx = xc.T @ xc
                gx = 0.5 * (gx + gx.T) + reg_n_x * np.eye(g_dim, dtype=np.float64)
                w_l2h = np.linalg.solve(gx, xc.T @ zc)
            else:
                kx = xc @ xc.T
                kx = 0.5 * (kx + kx.T) + reg_n_x * np.eye(n, dtype=np.float64)
                w_l2h = xc.T @ np.linalg.solve(kx, zc)

            bands_out.append(
                StarBandRidgeResult(
                    band_index=b,
                    g_dim=g_dim,
                    band_dim=band_dim,
                    n_samples=n,
                    mu_L=mu_l.astype(np.float32),
                    sigma_L=float(sigma_l),
                    mu_Z=mu_z.astype(np.float32),
                    sigma_Z=float(sigma_z),
                    W_L_to_hub=w_l2h.astype(np.float32),
                    W_hub_to_L=w_h2l.astype(np.float32),
                    ridge_reg_z=float(ridge_reg_z),
                    ridge_reg_x=float(ridge_reg_x),
                    reg_n_z=float(reg_n_z),
                    reg_n_x=float(reg_n_x),
                    mu_z_rel_norm=float(mu_z_rel),
                    layer_group=lg_tuples[b],
                )
            )
            _log(
                f"[Phase 0 Star-Ridge:{label}] Band {b + 1}/{num_bands} (g_dim={g_dim}, N={n:,}) "
                f"fitted on CPU in {time.perf_counter() - tb0:.2f}s | sigma_L={sigma_l:.3f} "
                f"sigma_Z={sigma_z:.3f} mu_Z_rel={mu_z_rel:.4f}"
            )

    return StarSpokeRidgeResult(
        num_bands=num_bands,
        band_dim=band_dim,
        group_dims=g_dims,
        n_samples=n,
        bands=tuple(bands_out),
    )


# ---------------------------------------------------------------------------
# 2. Lazy-Torch Spokes (100% Checkpoint-Compatible with v2.4.3b)
# ---------------------------------------------------------------------------


def _build_pls_spoke_classes():
    """Construct spoke modules lazily so module import stays `ZERO_TORCH_OK`.

    Exact parameter/buffer schema compatibility with `v2.4.3b` so `v243b_e4b_*.pt` and
    `v243b_qwen3_*.pt` load with `strict=True`, while `GroupedBandPLSResidualSpoke` supports
    non-uniform `group_dims` (`[5120, 5120, 5120, 5120, 6144, 6144]`) and `init_from_star_ridge_fit`.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from kvhawk.light.mlp_spoke import unit_sphere_3bit_ste

    class _RMSNormF32(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-12) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * rms) * self.weight

    class _ClampedZeroInitResidualMLP(nn.Module):
        """`RMSNorm -> fc1 -> SiLU -> clamped(fc2) * out_scale`, zero-init at step 0."""

        def __init__(
            self,
            d_in: int,
            d_out: int,
            hidden_dim: int = 384,
            fc2_clamp: float = 0.05,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.fc2_clamp = float(fc2_clamp)
            self.norm = _RMSNormF32(d_in, eps=1e-12)
            self.fc1 = nn.Linear(d_in, hidden_dim, bias=True, dtype=torch.float32)
            self.act = nn.SiLU()
            self.fc2 = nn.Linear(hidden_dim, d_out, bias=True, dtype=torch.float32)
            self.register_buffer("out_scale", torch.tensor(float(out_scale), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.fc1(self.norm(x.float())))
            w2 = self.fc2.weight.clamp(-self.fc2_clamp, self.fc2_clamp)
            b2 = self.fc2.bias.clamp(-self.fc2_clamp, self.fc2_clamp)
            return F.linear(h, w2, b2) * self.out_scale

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            self.fc2.weight.clamp_(-self.fc2_clamp, self.fc2_clamp)
            self.fc2.bias.clamp_(-self.fc2_clamp, self.fc2_clamp)

    class PLSResidualSpoke(nn.Module):
        """Full-hub PLS spoke (frozen E4B anchor defining canonical `6-band x 512d` hub)."""

        def __init__(
            self,
            *,
            family: str,
            model_id: str,
            layers: Sequence[int],
            n_kv: int,
            d_head: int,
            num_bands: int = HUB_NUM_BANDS,
            c_heads: int = CANONICAL_NUM_HEADS,
            c_dim: int = CANONICAL_HEAD_DIM,
            hidden_dim: int = 384,
            fc2_clamp: float = 0.05,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.family = str(family)
            self.model_id = str(model_id)
            self.layers = tuple(int(x) for x in layers)
            self.n_kv = int(n_kv)
            self.d_head = int(d_head)
            self.flat_dim = len(self.layers) * self.n_kv * self.d_head
            self.num_bands = int(num_bands)
            self.c_heads = int(c_heads)
            self.c_dim = int(c_dim)
            self.hub_dim = self.num_bands * self.c_heads * self.c_dim
            self.hidden_dim = int(hidden_dim)
            self.fc2_clamp = float(fc2_clamp)
            self.out_scale = float(out_scale)

            for kv in ("k", "v"):
                self.register_buffer(f"mu_{kv}", torch.zeros(self.flat_dim, dtype=torch.float32))
                wr = nn.Linear(self.flat_dim, self.hub_dim, bias=False, dtype=torch.float32)
                rd = nn.Linear(self.hub_dim, self.flat_dim, bias=False, dtype=torch.float32)
                nn.init.zeros_(wr.weight)
                nn.init.zeros_(rd.weight)
                setattr(self, f"pls_write_{kv}", wr)
                setattr(self, f"pls_read_{kv}", rd)
                setattr(
                    self,
                    f"write_mlp_{kv}",
                    _ClampedZeroInitResidualMLP(
                        self.flat_dim,
                        self.hub_dim,
                        hidden_dim=self.hidden_dim,
                        fc2_clamp=self.fc2_clamp,
                        out_scale=self.out_scale,
                    ),
                )
                setattr(
                    self,
                    f"read_mlp_{kv}",
                    _ClampedZeroInitResidualMLP(
                        self.hub_dim,
                        self.flat_dim,
                        hidden_dim=self.hidden_dim,
                        fc2_clamp=self.fc2_clamp,
                        out_scale=self.out_scale,
                    ),
                )

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            for kv in ("k", "v"):
                getattr(self, f"write_mlp_{kv}").clamp_fc2_()
                getattr(self, f"read_mlp_{kv}").clamp_fc2_()

        def config_dict(self) -> dict[str, Any]:
            return {
                "schema": "kvhawk.v243b_pls_spoke/v1",
                "spoke_kind": "full_pls_residual",
                "family": self.family,
                "model_id": self.model_id,
                "layers": list(self.layers),
                "n_kv": self.n_kv,
                "d_head": self.d_head,
                "num_bands": self.num_bands,
                "c_heads": self.c_heads,
                "c_dim": self.c_dim,
                "hidden_dim": self.hidden_dim,
                "fc2_clamp": self.fc2_clamp,
                "out_scale": self.out_scale,
            }

        def export_checkpoint(self, *, step: int, precision: str) -> dict[str, Any]:
            self.clamp_fc2_()
            n_params = sum(int(p.numel()) for p in self.parameters())
            sd = {
                k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.state_dict().items()
            }
            return {
                "schema": "kvhawk.v243b_pls_spoke_ckpt/v1",
                "step": int(step),
                "precision": str(precision),
                "config": self.config_dict(),
                "param_counts": {
                    "total_params": n_params,
                    "total_fp16_mb": round(n_params * 2 / (1024.0 ** 2), 3),
                },
                "state_dict": sd,
            }

        @classmethod
        def from_checkpoint(cls, ckpt: dict[str, Any]) -> "PLSResidualSpoke":
            cfg = ckpt["config"]
            sp = cls(
                family=cfg["family"],
                model_id=cfg["model_id"],
                layers=cfg["layers"],
                n_kv=cfg["n_kv"],
                d_head=cfg["d_head"],
                num_bands=cfg["num_bands"],
                c_heads=cfg["c_heads"],
                c_dim=cfg["c_dim"],
                hidden_dim=cfg["hidden_dim"],
                fc2_clamp=cfg["fc2_clamp"],
                out_scale=cfg["out_scale"],
            )
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
            sp.load_state_dict(sd, strict=True)
            return sp

        def write_to_canonical(
            self,
            kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
            *,
            quantize_3bit_ste: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            xk = torch.cat(
                [kv_by_layer[li][0].float().reshape(kv_by_layer[li][0].shape[0], -1) for li in self.layers],
                dim=-1,
            )
            xv = torch.cat(
                [kv_by_layer[li][1].float().reshape(kv_by_layer[li][1].shape[0], -1) for li in self.layers],
                dim=-1,
            )
            s_len = int(xk.shape[0])
            xc_k = xk - self.mu_k[None, :]
            xc_v = xv - self.mu_v[None, :]
            zk_flat = self.pls_write_k(xc_k) + self.write_mlp_k(xc_k)
            zv_flat = self.pls_write_v(xc_v) + self.write_mlp_v(xc_v)
            zk = zk_flat.reshape(s_len, self.num_bands, self.c_heads, self.c_dim).permute(1, 0, 2, 3).contiguous()
            zv = zv_flat.reshape(s_len, self.num_bands, self.c_heads, self.c_dim).permute(1, 0, 2, 3).contiguous()
            if quantize_3bit_ste:
                zk = unit_sphere_3bit_ste(zk)
                zv = unit_sphere_3bit_ste(zv)
            return zk, zv

        def read_from_canonical(
            self,
            canonical_kv: tuple[torch.Tensor, torch.Tensor] | dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            if isinstance(canonical_kv, dict):
                zk = torch.stack([canonical_kv[b][0].float() for b in range(self.num_bands)], dim=0)
                zv = torch.stack([canonical_kv[b][1].float() for b in range(self.num_bands)], dim=0)
            else:
                zk, zv = canonical_kv
                zk, zv = zk.float(), zv.float()

            s_len = int(zk.shape[1])
            zk_flat = zk.permute(1, 0, 2, 3).reshape(s_len, self.hub_dim)
            zv_flat = zv.permute(1, 0, 2, 3).reshape(s_len, self.hub_dim)

            xk_rec = (self.pls_read_k(zk_flat) + self.read_mlp_k(zk_flat) + self.mu_k[None, :]).reshape(
                s_len, len(self.layers), self.n_kv, self.d_head
            )
            xv_rec = (self.pls_read_v(zv_flat) + self.read_mlp_v(zv_flat) + self.mu_v[None, :]).reshape(
                s_len, len(self.layers), self.n_kv, self.d_head
            )
            return {li: (xk_rec[:, i], xv_rec[:, i]) for i, li in enumerate(self.layers)}

    class GroupedBandPLSResidualSpoke(nn.Module):
        """Variable-width grouped-band PLS spoke supporting both Qwen3 (`6x6`) & Llama-3.1 (`5,5,5,5,6,6`)."""

        def __init__(
            self,
            *,
            family: str,
            model_id: str,
            layer_groups: Sequence[Sequence[int]],
            n_kv: int,
            d_head: int,
            c_heads: int = CANONICAL_NUM_HEADS,
            c_dim: int = CANONICAL_HEAD_DIM,
            hidden_dim: int = 160,
            fc2_clamp: float = 0.05,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.family = str(family)
            self.model_id = str(model_id)
            self.layer_groups = tuple(tuple(int(x) for x in g) for g in layer_groups)
            self.layers = tuple(li for g in self.layer_groups for li in g)
            self.n_kv = int(n_kv)
            self.d_head = int(d_head)
            self.num_bands = len(self.layer_groups)
            self.c_heads = int(c_heads)
            self.c_dim = int(c_dim)
            self.band_dim = self.c_heads * self.c_dim
            self.hub_dim = self.num_bands * self.band_dim
            self.hidden_dim = int(hidden_dim)
            self.fc2_clamp = float(fc2_clamp)
            self.out_scale = float(out_scale)
            self.group_dims = tuple(len(g) * self.n_kv * self.d_head for g in self.layer_groups)

            for kv in ("k", "v"):
                wr_list = nn.ModuleList()
                rd_list = nn.ModuleList()
                wmlp_list = nn.ModuleList()
                rmlp_list = nn.ModuleList()
                for b, g_dim in enumerate(self.group_dims):
                    self.register_buffer(f"mu_{kv}_{b}", torch.zeros(g_dim, dtype=torch.float32))
                    self.register_buffer(f"mu_z{kv}_{b}", torch.zeros(self.band_dim, dtype=torch.float32))
                    wr = nn.Linear(g_dim, self.band_dim, bias=False, dtype=torch.float32)
                    rd = nn.Linear(self.band_dim, g_dim, bias=False, dtype=torch.float32)
                    nn.init.zeros_(wr.weight)
                    nn.init.zeros_(rd.weight)
                    wr_list.append(wr)
                    rd_list.append(rd)
                    wmlp_list.append(
                        _ClampedZeroInitResidualMLP(
                            g_dim,
                            self.band_dim,
                            hidden_dim=self.hidden_dim,
                            fc2_clamp=self.fc2_clamp,
                            out_scale=self.out_scale,
                        )
                    )
                    rmlp_list.append(
                        _ClampedZeroInitResidualMLP(
                            self.band_dim,
                            g_dim,
                            hidden_dim=self.hidden_dim,
                            fc2_clamp=self.fc2_clamp,
                            out_scale=self.out_scale,
                        )
                    )
                setattr(self, f"pls_write_{kv}", wr_list)
                setattr(self, f"pls_read_{kv}", rd_list)
                setattr(self, f"write_mlp_{kv}", wmlp_list)
                setattr(self, f"read_mlp_{kv}", rmlp_list)

        @torch.no_grad()
        def init_from_star_ridge_fit(
            self,
            *,
            ridge_k: StarSpokeRidgeResult,
            ridge_v: StarSpokeRidgeResult,
            max_out_scale: float = 1.0,
        ) -> None:
            """Initialize per-band ridge weights, `mu_L`, and bounded scale-normalized `out_scale`."""
            for kv, ridge in (("k", ridge_k), ("v", ridge_v)):
                assert len(ridge.bands) == self.num_bands
                wr_list = getattr(self, f"pls_write_{kv}")
                rd_list = getattr(self, f"pls_read_{kv}")
                wmlp_list = getattr(self, f"write_mlp_{kv}")
                rmlp_list = getattr(self, f"read_mlp_{kv}")
                for b, bh in enumerate(ridge.bands):
                    g_dim = self.group_dims[b]
                    assert bh.W_L_to_hub.shape == (g_dim, self.band_dim), (
                        f"Band {b} W_L_to_hub shape {bh.W_L_to_hub.shape} != {(g_dim, self.band_dim)}"
                    )
                    assert bh.W_hub_to_L.shape == (self.band_dim, g_dim), (
                        f"Band {b} W_hub_to_L shape {bh.W_hub_to_L.shape} != {(self.band_dim, g_dim)}"
                    )
                    getattr(self, f"mu_{kv}_{b}").copy_(torch.from_numpy(bh.mu_L.astype(np.float32)))
                    getattr(self, f"mu_z{kv}_{b}").copy_(torch.from_numpy(bh.mu_Z.astype(np.float32)))
                    wr_list[b].weight.copy_(torch.from_numpy(bh.W_L_to_hub.T.astype(np.float32)))
                    rd_list[b].weight.copy_(torch.from_numpy(bh.W_hub_to_L.T.astype(np.float32)))
                    rmlp_list[b].out_scale.fill_(
                        safe_residual_out_scale(
                            float(bh.sigma_L),
                            g_dim,
                            base_out_scale=self.out_scale,
                            max_out_scale=max_out_scale,
                        )
                    )
                    wmlp_list[b].out_scale.fill_(self.out_scale)
                    nn.init.zeros_(wmlp_list[b].fc2.weight)
                    nn.init.zeros_(wmlp_list[b].fc2.bias)
                    nn.init.zeros_(rmlp_list[b].fc2.weight)
                    nn.init.zeros_(rmlp_list[b].fc2.bias)

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            for kv in ("k", "v"):
                for m in getattr(self, f"write_mlp_{kv}"):
                    m.clamp_fc2_()
                for m in getattr(self, f"read_mlp_{kv}"):
                    m.clamp_fc2_()

        def pls_base_parameters(self) -> list[nn.Parameter]:
            params: list[nn.Parameter] = []
            for kv in ("k", "v"):
                params.extend(getattr(self, f"pls_write_{kv}").parameters())
                params.extend(getattr(self, f"pls_read_{kv}").parameters())
            return params

        def residual_parameters(self) -> list[nn.Parameter]:
            params: list[nn.Parameter] = []
            for kv in ("k", "v"):
                params.extend(getattr(self, f"write_mlp_{kv}").parameters())
                params.extend(getattr(self, f"read_mlp_{kv}").parameters())
            return params

        def config_dict(self) -> dict[str, Any]:
            return {
                "schema": "kvhawk.v243b_pls_spoke/v1",
                "spoke_kind": "grouped_band_pls_residual",
                "family": self.family,
                "model_id": self.model_id,
                "layer_groups": [list(g) for g in self.layer_groups],
                "n_kv": self.n_kv,
                "d_head": self.d_head,
                "c_heads": self.c_heads,
                "c_dim": self.c_dim,
                "hidden_dim": self.hidden_dim,
                "fc2_clamp": self.fc2_clamp,
                "out_scale": self.out_scale,
            }

        def export_checkpoint(
            self,
            *,
            step: int,
            precision: str,
            anchor_sha256: str | None = None,
        ) -> dict[str, Any]:
            self.clamp_fc2_()
            n_params = sum(int(p.numel()) for p in self.parameters())
            sd = {
                k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.state_dict().items()
            }
            out = {
                "schema": "kvhawk.v244_star_spoke_ckpt/v1",
                "step": int(step),
                "precision": str(precision),
                "config": self.config_dict(),
                "param_counts": {
                    "total_params": n_params,
                    "total_fp16_mb": round(n_params * 2 / (1024.0 ** 2), 3),
                },
                "state_dict": sd,
            }
            if anchor_sha256 is not None:
                out["frozen_anchor_e4b_sha256"] = str(anchor_sha256)
            return out

        @classmethod
        def from_checkpoint(cls, ckpt: dict[str, Any]) -> "GroupedBandPLSResidualSpoke":
            cfg = ckpt["config"]
            sp = cls(
                family=cfg["family"],
                model_id=cfg["model_id"],
                layer_groups=cfg["layer_groups"],
                n_kv=cfg["n_kv"],
                d_head=cfg["d_head"],
                c_heads=cfg["c_heads"],
                c_dim=cfg["c_dim"],
                hidden_dim=cfg["hidden_dim"],
                fc2_clamp=cfg["fc2_clamp"],
                out_scale=cfg["out_scale"],
            )
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
            # Legacy v2.4.3b checkpoints omit `mu_zk_*` / `mu_zv_*` (zero hub DC offset by default)
            missing, unexpected = sp.load_state_dict(sd, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected state_dict keys in GroupedBandPLSResidualSpoke: {unexpected}")
            bad_missing = [k for k in missing if not k.startswith(("mu_zk_", "mu_zv_"))]
            if bad_missing:
                raise RuntimeError(f"Missing required state_dict keys in GroupedBandPLSResidualSpoke: {bad_missing}")
            return sp

        def write_to_canonical(
            self,
            kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
            *,
            quantize_3bit_ste: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            zk_bands: list[torch.Tensor] = []
            zv_bands: list[torch.Tensor] = []
            for b, grp in enumerate(self.layer_groups):
                s_len = int(kv_by_layer[grp[0]][0].shape[0])
                xk_b = torch.cat([kv_by_layer[li][0].float().reshape(s_len, -1) for li in grp], dim=-1)
                xv_b = torch.cat([kv_by_layer[li][1].float().reshape(s_len, -1) for li in grp], dim=-1)
                xck = xk_b - getattr(self, f"mu_k_{b}")[None, :]
                xcv = xv_b - getattr(self, f"mu_v_{b}")[None, :]
                zk_b = self.pls_write_k[b](xck) + self.write_mlp_k[b](xck) + getattr(self, f"mu_zk_{b}")[None, :]
                zv_b = self.pls_write_v[b](xcv) + self.write_mlp_v[b](xcv) + getattr(self, f"mu_zv_{b}")[None, :]
                zk_bands.append(zk_b.reshape(s_len, self.c_heads, self.c_dim))
                zv_bands.append(zv_b.reshape(s_len, self.c_heads, self.c_dim))
            zk = torch.stack(zk_bands, dim=0).contiguous()
            zv = torch.stack(zv_bands, dim=0).contiguous()
            if quantize_3bit_ste:
                zk = unit_sphere_3bit_ste(zk)
                zv = unit_sphere_3bit_ste(zv)
            return zk, zv

        def read_from_canonical(
            self,
            canonical_kv: tuple[torch.Tensor, torch.Tensor] | dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            if isinstance(canonical_kv, dict):
                zk = torch.stack([canonical_kv[b][0].float() for b in range(self.num_bands)], dim=0)
                zv = torch.stack([canonical_kv[b][1].float() for b in range(self.num_bands)], dim=0)
            else:
                zk, zv = canonical_kv
                zk, zv = zk.float(), zv.float()

            s_len = int(zk.shape[1])
            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for b, grp in enumerate(self.layer_groups):
                zk_b = zk[b].reshape(s_len, self.band_dim) - getattr(self, f"mu_zk_{b}")[None, :]
                zv_b = zv[b].reshape(s_len, self.band_dim) - getattr(self, f"mu_zv_{b}")[None, :]
                xk_rec = (
                    self.pls_read_k[b](zk_b) + self.read_mlp_k[b](zk_b) + getattr(self, f"mu_k_{b}")[None, :]
                ).reshape(s_len, len(grp), self.n_kv, self.d_head)
                xv_rec = (
                    self.pls_read_v[b](zv_b) + self.read_mlp_v[b](zv_b) + getattr(self, f"mu_v_{b}")[None, :]
                ).reshape(s_len, len(grp), self.n_kv, self.d_head)
                for idx_in_g, li in enumerate(grp):
                    out[li] = (xk_rec[:, idx_in_g], xv_rec[:, idx_in_g])
            return out

    return PLSResidualSpoke, GroupedBandPLSResidualSpoke


def _encode_flat_kv_to_hub_batched(
    spoke: Any,
    x_k_flat: np.ndarray,
    x_v_flat: np.ndarray,
    *,
    device: Any,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked batched `spoke.write_to_canonical` from flat `(N, L*H*D)` -> `(num_bands, N, band_dim)` float32."""
    import torch

    n = int(x_k_flat.shape[0])
    layers = tuple(spoke.layers)
    n_layers = len(layers)
    n_kv = int(spoke.n_kv)
    d_head = int(spoke.d_head)
    num_bands = int(spoke.num_bands)
    band_dim = int(spoke.c_heads) * int(spoke.c_dim)

    zk_chunks: list[np.ndarray] = []
    zv_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            bsz = s1 - s0
            kc = torch.from_numpy(np.ascontiguousarray(x_k_flat[s0:s1])).to(device=device, dtype=torch.float32).reshape(
                bsz, n_layers, n_kv, d_head
            )
            vc = torch.from_numpy(np.ascontiguousarray(x_v_flat[s0:s1])).to(device=device, dtype=torch.float32).reshape(
                bsz, n_layers, n_kv, d_head
            )
            kv_map = {li: (kc[:, i], vc[:, i]) for i, li in enumerate(layers)}
            zk, zv = spoke.write_to_canonical(kv_map, quantize_3bit_ste=False)
            zk_chunks.append(zk.reshape(num_bands, bsz, band_dim).cpu().numpy().astype(np.float32))
            zv_chunks.append(zv.reshape(num_bands, bsz, band_dim).cpu().numpy().astype(np.float32))
    return np.concatenate(zk_chunks, axis=1), np.concatenate(zv_chunks, axis=1)


def _decode_hub_to_flat_kv_batched(
    spoke: Any,
    z_k: np.ndarray,
    z_v: np.ndarray,
    *,
    device: Any,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked batched `spoke.read_from_canonical` from `(num_bands, N, band_dim)` -> `(N, L*H*D)` float32."""
    import torch

    num_bands = int(spoke.num_bands)
    c_heads = int(spoke.c_heads)
    c_dim = int(spoke.c_dim)
    layers = tuple(spoke.layers)
    n = int(z_k.shape[1])

    xk_chunks: list[np.ndarray] = []
    xv_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            bsz = s1 - s0
            zk_t = (
                torch.from_numpy(np.ascontiguousarray(z_k[:, s0:s1, :]))
                .to(device=device, dtype=torch.float32)
                .reshape(num_bands, bsz, c_heads, c_dim)
            )
            zv_t = (
                torch.from_numpy(np.ascontiguousarray(z_v[:, s0:s1, :]))
                .to(device=device, dtype=torch.float32)
                .reshape(num_bands, bsz, c_heads, c_dim)
            )
            rec = spoke.read_from_canonical((zk_t, zv_t))
            xk_b = torch.cat([rec[li][0].reshape(bsz, -1) for li in layers], dim=-1).cpu().numpy().astype(np.float32)
            xv_b = torch.cat([rec[li][1].reshape(bsz, -1) for li in layers], dim=-1).cpu().numpy().astype(np.float32)
            xk_chunks.append(xk_b)
            xv_chunks.append(xv_b)
    return np.concatenate(xk_chunks, axis=0), np.concatenate(xv_chunks, axis=0)


# ---------------------------------------------------------------------------
# 3. Unpooled Coupled W_O Loss, Checkpointed Per-Layer Helpers & Chunked KL
# ---------------------------------------------------------------------------


def unpooled_coupled_attn_output_wo_loss(
    q_hat_suf: Any,
    k_hat_spliced: Any,
    v_hat_spliced: Any,
    q_nat_suf: Any,
    k_nat_full: Any,
    v_nat_full: Any,
    w_o: Any,
    lambda_cos: float = 0.25,
    *,
    sink_logits: Any | None = None,
    token_weights: Any | None = None,
    scale: float | None = None,
) -> tuple[Any, Any]:
    """Unpooled post-projection attention-output residual-write MSE + cosine loss."""
    import torch
    import torch.nn.functional as F

    def _to_4d(t: Any) -> torch.Tensor:
        if t.ndim == 3:
            return t.unsqueeze(0).float()
        if t.ndim == 4:
            return t.float()
        raise ValueError(f"Expected 3D or 4D tensor, got {tuple(t.shape)}")

    qh = _to_4d(q_hat_suf)
    qn = _to_4d(q_nat_suf)
    kh = _to_4d(k_hat_spliced)
    vh = _to_4d(v_hat_spliced)
    kn = _to_4d(k_nat_full)
    vn = _to_4d(v_nat_full)

    b_sz, t_suf, n_q, d_k = qh.shape
    d_v = int(vn.shape[-1])
    n_kv = int(kh.shape[-2])
    if n_q % n_kv != 0:
        raise ValueError(f"n_q={n_q} must be divisible by n_kv={n_kv}")
    g_rep = n_q // n_kv

    kh_q = kh.repeat_interleave(g_rep, dim=-2) if g_rep > 1 else kh
    vh_q = vh.repeat_interleave(g_rep, dim=-2) if g_rep > 1 else vh
    kn_q = kn.repeat_interleave(g_rep, dim=-2) if g_rep > 1 else kn
    vn_q = vn.repeat_interleave(g_rep, dim=-2) if g_rep > 1 else vn

    eff_scale = (1.0 / math.sqrt(float(d_k))) if scale is None else float(scale)
    logits_hat = torch.einsum("btqd,bsqd->bqts", qh, kh_q) * eff_scale
    logits_nat = torch.einsum("btqd,bsqd->bqts", qn, kn_q) * eff_scale

    if sink_logits is not None:
        sk = sink_logits.float().to(device=qh.device)
        if sk.ndim == 2:
            sk = sk.unsqueeze(0)
        sk_4d = sk.permute(0, 2, 1).unsqueeze(-1)
        p_hat = F.softmax(torch.cat([logits_hat, sk_4d], dim=-1), dim=-1)[..., :-1]
        p_nat = F.softmax(torch.cat([logits_nat, sk_4d], dim=-1), dim=-1)[..., :-1]
    else:
        p_hat = F.softmax(logits_hat, dim=-1)
        p_nat = F.softmax(logits_nat, dim=-1)

    attn_hat = torch.einsum("bqts,bsqd->btqd", p_hat, vh_q).reshape(b_sz, t_suf, n_q * d_v)
    attn_nat = torch.einsum("bqts,bsqd->btqd", p_nat, vn_q).reshape(b_sz, t_suf, n_q * d_v)

    w_o_f = w_o.float().to(device=qh.device)
    in_dim = n_q * d_v
    if w_o_f.shape[1] == in_dim:
        out_hat = attn_hat @ w_o_f.t()
        out_nat = attn_nat @ w_o_f.t()
    elif w_o_f.shape[0] == in_dim:
        out_hat = attn_hat @ w_o_f
        out_nat = attn_nat @ w_o_f
    else:
        raise ValueError(f"w_o shape {tuple(w_o_f.shape)} incompatible with n_q * d_v = {in_dim}")

    def _wmean(tok_vals: torch.Tensor) -> torch.Tensor:
        if token_weights is None:
            return tok_vals.mean()
        w = token_weights.float().to(device=tok_vals.device)
        if w.ndim == 1:
            w = w.unsqueeze(0)
        return (tok_vals * w).sum() / w.sum().clamp_min(1.0)

    mse = _wmean((out_hat - out_nat).pow(2).mean(dim=-1))
    if float(lambda_cos) > 0.0:
        cos_loss = _wmean(1.0 - F.cosine_similarity(out_hat, out_nat, dim=-1))
        loss = mse + float(lambda_cos) * cos_loss
    else:
        loss = mse
    return loss, p_nat.detach()


def _layer_wo_and_vconc_checkpointed(
    q_hat_suf: Any,
    kh_p: Any,
    vh_p: Any,
    seam_k: Any,
    seam_v: Any,
    q_nat_suf: Any,
    kn_full: Any,
    vn_full: Any,
    w_o: Any,
    w_t: Any,
    scale: float,
    v_self_hat: Any,
    v_nat_ns: Any,
    ns_start: int,
    ns_len: int,
    hdr_k: Any | None = None,
    hdr_v: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Compute per-layer `(wo_loss, vconc_loss, vconc_ratio_tensor)` under activation checkpointing."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def _inner(
        kh_in: torch.Tensor,
        vh_in: torch.Tensor,
        vsh_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_parts = ([hdr_k] if hdr_k is not None else []) + [kh_in, seam_k]
        v_parts = ([hdr_v] if hdr_v is not None else []) + [vh_in, seam_v]
        wo_l, p_nat = unpooled_coupled_attn_output_wo_loss(
            q_hat_suf,
            torch.cat(k_parts, dim=0),
            torch.cat(v_parts, dim=0),
            q_nat_suf,
            kn_full,
            vn_full,
            w_o,
            lambda_cos=0.25,
            sink_logits=None,
            token_weights=w_t,
            scale=scale,
        )
        vc_l, vc_diag = attention_weighted_v_concentration_loss(
            p_nat[:, :, :, ns_start : ns_start + ns_len],
            vsh_in,
            v_nat_ns,
            w_o,
        )
        return wo_l, vc_l, torch.tensor(vc_diag["v_err_concentration_ratio"], dtype=torch.float32, device=wo_l.device)

    return checkpoint(_inner, kh_p, vh_p, v_self_hat, use_reentrant=False)


def _layer_wo_only_checkpointed(
    q_hat_suf: Any,
    kh_p: Any,
    vh_p: Any,
    seam_k: Any,
    seam_v: Any,
    q_nat_suf: Any,
    kn_full: Any,
    vn_full: Any,
    w_o: Any,
    w_t: Any,
    scale: float,
    hdr_k: Any | None = None,
    hdr_v: Any | None = None,
) -> Any:
    """Compute per-layer coupled W_O loss for frozen-anchor Direction 2 (no wasted frozen self-vconc)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def _inner(kh_in: torch.Tensor, vh_in: torch.Tensor) -> torch.Tensor:
        k_parts = ([hdr_k] if hdr_k is not None else []) + [kh_in, seam_k]
        v_parts = ([hdr_v] if hdr_v is not None else []) + [vh_in, seam_v]
        wo_l, _ = unpooled_coupled_attn_output_wo_loss(
            q_hat_suf,
            torch.cat(k_parts, dim=0),
            torch.cat(v_parts, dim=0),
            q_nat_suf,
            kn_full,
            vn_full,
            w_o,
            lambda_cos=0.25,
            sink_logits=None,
            token_weights=w_t,
            scale=scale,
        )
        return wo_l

    return checkpoint(_inner, kh_p, vh_p, use_reentrant=False)


def _chunked_lm_head_weighted_kl(
    hidden_states: Any,
    lm_head: Any,
    oracle_logits: Any,
    token_weights: Any,
    *,
    softcap: float | None = None,
    chunk_size: int = 32,
) -> Any:
    """Exact weighted KL via 32-tok checkpointed `lm_head`, capping 128K-262K vocab VRAM."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    t_len = int(hidden_states.shape[0])
    w = token_weights.detach().float().to(device=hidden_states.device)
    w_denom = w.sum().clamp_min(1.0)

    def _chunk_kl(h_c: torch.Tensor, ora_c: torch.Tensor, w_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        if softcap is not None:
            logits_c = torch.tanh(logits_c / float(softcap)) * float(softcap)
        log_p_s = F.log_softmax(logits_c, dim=-1)
        log_p_o = F.log_softmax(ora_c.detach().float(), dim=-1)
        kl_tok = (log_p_o.exp() * (log_p_o - log_p_s)).sum(dim=-1)
        return (kl_tok * w_c).sum()

    acc = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
    for s0 in range(0, t_len, chunk_size):
        s1 = min(t_len, s0 + chunk_size)
        if hidden_states.requires_grad:
            acc = acc + checkpoint(
                _chunk_kl,
                hidden_states[s0:s1],
                oracle_logits[s0:s1],
                w[s0:s1],
                use_reentrant=False,
            )
        else:
            acc = acc + _chunk_kl(hidden_states[s0:s1], oracle_logits[s0:s1], w[s0:s1])
    return acc / w_denom


# ---------------------------------------------------------------------------
# 4. Model Loaders & KV Helpers (E4B, Llama-3.1-8B, Qwen3-8B)
# ---------------------------------------------------------------------------


def _offload_e4b_multimodal_to_cpu(e4b_model: Any) -> float:
    """Move unused E4B vision/audio towers to CPU (`~0.89 GiB` VRAM saved)."""
    import torch

    freed_bytes = 0
    root_m = getattr(e4b_model, "model", e4b_model)
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        sub = getattr(root_m, attr, None)
        if sub is not None:
            freed_bytes += sum(p.numel() * p.element_size() for p in sub.parameters())
            sub.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return round(freed_bytes / (1024.0 ** 3), 3)


def _assert_zero_deltanet_layers(model: Any, model_name: str) -> None:
    cfg = getattr(getattr(model, "model", model), "config", getattr(model, "config", None))
    layer_types = getattr(cfg, "layer_types", None) or []
    deltanet_hits = [
        lt for lt in layer_types if any(tok in str(lt).lower() for tok in ("deltanet", "linear_attention", "gated_delta"))
    ]
    if deltanet_hits:
        raise RuntimeError(f"Expected pure-attention model (0 DeltaNet layers) for {model_name}, found {deltanet_hits}")


def _is_gated_or_auth_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "gated" in name or "gated" in msg:
        return True
    if any(tok in msg for tok in ("401", "403", "unauthorized", "forbidden", "access to model", "restricted")):
        return True
    return False


def load_llama3_bf16(
    primary_model_id: str = LLAMA3_PRIMARY_MODEL_ID,
    fallback_model_id: str = LLAMA3_FALLBACK_MODEL_ID,
    device: Any = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load pure BF16 Llama-3.1-8B-Instruct with automatic ungated fallback on 401/403."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    candidates = [primary_model_id]
    if fallback_model_id and fallback_model_id != primary_model_id:
        candidates.append(fallback_model_id)

    last_exc: Exception | None = None
    model = None
    tok = None
    resolved_id = primary_model_id
    t0 = time.perf_counter()

    for idx_c, cand_id in enumerate(candidates):
        _log(f"Loading PURE BF16 {cand_id} onto {device}...")
        try:
            tok = AutoTokenizer.from_pretrained(cand_id)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id or 0
            model = AutoModelForCausalLM.from_pretrained(
                cand_id,
                dtype=torch.bfloat16,
                device_map={"": device},
                attn_implementation="sdpa",
            )
            resolved_id = cand_id
            break
        except Exception as exc:
            last_exc = exc
            if idx_c + 1 < len(candidates) and _is_gated_or_auth_error(exc):
                _log(f"[warn] {cand_id} returned gated/401/403 ({type(exc).__name__}); falling back to {candidates[idx_c + 1]}")
                continue
            raise

    if model is None or tok is None:
        assert last_exc is not None
        raise last_exc

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_zero_deltanet_layers(model, resolved_id)
    tc = getattr(model, "model", model).config
    d_head = int(getattr(tc, "head_dim", int(tc.hidden_size) // int(tc.num_attention_heads)))
    assert int(tc.num_hidden_layers) == LLAMA3_NUM_LAYERS
    assert int(tc.num_attention_heads) == LLAMA3_NUM_Q_HEADS
    assert int(tc.num_key_value_heads) == LLAMA3_NUM_KV_HEADS
    assert d_head == LLAMA3_HEAD_DIM
    vram_gib = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3) if torch.cuda.is_available() else 0.0
    meta = {
        "model_id": resolved_id,
        "requested_model_id": primary_model_id,
        "used_fallback": resolved_id != primary_model_id,
        "num_hidden_layers": int(tc.num_hidden_layers),
        "num_attention_heads": int(tc.num_attention_heads),
        "num_key_value_heads": int(tc.num_key_value_heads),
        "head_dim": d_head,
        "deltanet_layers": 0,
        "nope_layers": 0,
        "looping": False,
        "load_time_s": round(time.perf_counter() - t0, 2),
        "vram_allocated_gib": vram_gib,
    }
    _log(f"Loaded {resolved_id}: {json.dumps(meta)}")
    return model, tok, meta


def load_qwen3_bf16(model_id: str, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    """Load pure BF16 `Qwen/Qwen3-8B` (CALLED STRICTLY IN PHASE 2 ONLY — NEVER DURING TRAINING)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _log(f"Loading PURE BF16 {model_id} onto {device} (Phase 2 Zero-Shot Eval ONLY)...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_zero_deltanet_layers(model, model_id)
    tc = getattr(model, "model", model).config
    assert int(tc.num_hidden_layers) == QWEN3_NUM_LAYERS
    assert int(tc.num_key_value_heads) == QWEN3_NUM_KV_HEADS
    assert int(tc.head_dim) == QWEN3_HEAD_DIM
    vram_gib = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3) if torch.cuda.is_available() else 0.0
    meta = {
        "model_id": model_id,
        "num_hidden_layers": int(tc.num_hidden_layers),
        "num_attention_heads": int(tc.num_attention_heads),
        "num_key_value_heads": int(tc.num_key_value_heads),
        "head_dim": int(tc.head_dim),
        "deltanet_layers": 0,
        "nope_layers": 0,
        "load_time_s": round(time.perf_counter() - t0, 2),
        "vram_allocated_gib": vram_gib,
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tok, meta


def _build_llama3_loss_banks(l3_model: Any) -> tuple[dict[int, Any], dict[int, Any], dict[int, float]]:
    import torch

    tm = getattr(l3_model, "model", l3_model)
    tc = tm.config
    n_q = int(tc.num_attention_heads)
    n_kv = int(tc.num_key_value_heads)
    d_head = int(getattr(tc, "head_dim", int(tc.hidden_size) // n_q))
    g_size = n_q // n_kv

    gram_bank: dict[int, torch.Tensor] = {}
    w_o_bank: dict[int, torch.Tensor] = {}
    attn_scales: dict[int, float] = {}

    for li in LLAMA3_LAYERS:
        attn = tm.layers[li].self_attn
        w_o = attn.o_proj.weight.detach()
        w_f = w_o.float().cpu()
        d_model = int(w_f.shape[0])
        w_4d = w_f.reshape(d_model, n_kv, g_size, d_head)
        gram = torch.einsum("mgqd,mgqk->gdk", w_4d, w_4d)
        traces = torch.einsum("gdd->g", gram).clamp(min=1e-12)
        gram = gram * (float(d_head) / traces[:, None, None])

        gram_bank[li] = gram
        w_o_bank[li] = w_o
        attn_scales[li] = float(getattr(attn, "scaling", float(d_head) ** -0.5))
    return gram_bank, w_o_bank, attn_scales


def _make_e4b_hybrid_mask_for_eval(q_len: int, full_past_len: int, swa_past_len: int, device: Any) -> dict[str, Any]:
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _make_hybrid_attention_mask

    return _make_hybrid_attention_mask(q_len, full_past_len, swa_past_len, device)


def _e4b_logits_from_hidden(e4b_model: Any, hidden_states: Any) -> Any:
    import torch

    logits = e4b_model.lm_head(hidden_states)
    softcap = e4b_model.config.get_text_config().final_logit_softcapping
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return logits.float()


def _move_cache_tensors(cache: Any, target_device: Any, *, clone: bool) -> Any:
    import torch

    out = copy.deepcopy(cache) if clone else cache
    for ly in out.layers:
        for attr in ("keys", "values", "conv_states", "_sliding_window_tensor"):
            val = getattr(ly, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(ly, attr, val.detach().to(target_device))
            elif isinstance(val, list):
                setattr(
                    ly,
                    attr,
                    [v.detach().to(target_device) if isinstance(v, torch.Tensor) else v for v in val],
                )
        if hasattr(ly, "device"):
            ly.device = target_device
    return out


def _pad_batch_right_full(
    seqs: Sequence[Sequence[int]],
    pad_id: int,
    device: Any,
    dtype: Any,
) -> tuple[Any, Any, Any]:
    import torch

    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    pos = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    pad_valid = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    for bi, s in enumerate(seqs):
        n = len(s)
        inp[bi, :n] = torch.tensor(s, dtype=torch.long, device=device)
        pos[bi, :n] = torch.arange(n, dtype=torch.long, device=device)
        pad_valid[bi, :n] = True

    q_idx = torch.arange(max_len, device=device)[:, None]
    k_idx = torch.arange(max_len, device=device)[None, :]
    causal = k_idx <= q_idx
    allowed = causal.unsqueeze(0) & pad_valid.unsqueeze(1)
    min_val = float(torch.finfo(dtype).min)
    mask = torch.zeros((bsz, 1, max_len, max_len), dtype=dtype, device=device)
    mask.masked_fill_(~allowed.unsqueeze(1), min_val)
    return inp, mask, pos


def _capture_e4b_static_header_kv(
    e4b_model: Any,
    e4b_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    import torch
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    sentinel = "__KVHAWK_V244_E4B_HDR__"
    s = e4b_tok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    hdr_str = s[: s.index(sentinel)]
    hdr_ids = e4b_tok.encode(hdr_str, add_special_tokens=False)
    tm = _get_text_model(e4b_model)
    tc = tm.config
    with torch.no_grad():
        inp = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        out = e4b_model.model(input_ids=inp, past_key_values=DynamicCache(config=tc), use_cache=True)
        c_out = out.past_key_values
        hdr_kv = {
            li: (c_out.layers[li].keys.detach().clone(), c_out.layers[li].values.detach().clone())
            for li in E4B_GLOBAL_LAYERS
        }
    return hdr_ids, hdr_kv


def _capture_qwen3_static_header_kv(
    q3_model: Any,
    q3_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    import torch
    from transformers.cache_utils import DynamicCache

    sentinel = "__KVHAWK_V244_Q3_HDR__"
    s = q3_tok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    hdr_str = s[: s.index(sentinel)]
    hdr_ids = q3_tok.encode(hdr_str, add_special_tokens=False)
    tc = getattr(q3_model, "model", q3_model).config
    with torch.no_grad():
        inp = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        out = q3_model.model(input_ids=inp, past_key_values=DynamicCache(config=tc), use_cache=True)
        c_out = out.past_key_values
        hdr_kv = {
            li: (c_out.layers[li].keys.detach().clone(), c_out.layers[li].values.detach().clone())
            for li in QWEN3_LAYERS
        }
    return hdr_ids, hdr_kv


def _capture_llama3_static_header_kv(
    l3_model: Any,
    l3_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    import torch
    from transformers.cache_utils import DynamicCache

    sentinel = "__KVHAWK_V244_L3_HDR__"
    s = l3_tok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=False,
    )
    hdr_str = s[: s.index(sentinel)]
    hdr_ids = l3_tok.encode(hdr_str, add_special_tokens=False)
    tc = getattr(l3_model, "model", l3_model).config
    with torch.no_grad():
        inp = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        out = l3_model.model(input_ids=inp, past_key_values=DynamicCache(config=tc), use_cache=True)
        c_out = out.past_key_values
        hdr_kv = {
            li: (c_out.layers[li].keys.detach().clone(), c_out.layers[li].values.detach().clone())
            for li in LLAMA3_LAYERS
        }
    return hdr_ids, hdr_kv


def _extract_e4b_prerope_kv_no_logits(
    e4b_model: Any,
    e4b_adapter: Any,
    global_layers: tuple[int, ...],
    input_ids: Any,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float]:
    """Memory-lean Pre-RoPE E4B Global KV extraction bypassing full-sequence 262K `lm_head` logits."""
    import torch
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _apply_proportional_rope_np,
        _get_text_model,
    )

    e4b_base = getattr(e4b_model, "model", e4b_model)
    tm = _get_text_model(e4b_model)
    tc = tm.config
    dev = input_ids.device
    s_len = int(input_ids.shape[1])

    cache = DynamicCache(config=tc)
    with torch.inference_mode():
        out = e4b_base(input_ids=input_ids, past_key_values=cache, use_cache=True)
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=next(tm.parameters()).dtype, device=dev)
        pos_ids = torch.arange(0, s_len, dtype=torch.long, device=dev).unsqueeze(0)
        cos, sin = tm.rotary_emb(dummy_h, pos_ids, "full_attention")
        cos_np = cos[0].detach().float().cpu().numpy()
        sin_np = sin[0].detach().float().cpu().numpy()

    rot_mask = np.abs(sin_np[min(1, s_len - 1), : cos_np.shape[-1] // 2]) > 1e-7
    rotary_pairs = int(np.sum(rot_mask))
    rope_parity_err = 0.0

    prerope: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for li in global_layers:
        layer_cache = out.past_key_values.layers[li]
        k_post = layer_cache.keys[0].detach().float().permute(1, 0, 2).cpu().numpy()
        v_val = layer_cache.values[0].detach().float().permute(1, 0, 2).cpu().numpy()
        k_pre = _apply_proportional_rope_np(k_post, cos_np, sin_np, sign=-1.0)
        if li == global_layers[0] and rotary_pairs > 0:
            k_re = _apply_proportional_rope_np(k_pre, cos_np, sin_np, sign=+1.0)
            rope_parity_err = float(np.max(np.abs(k_re - k_post)))
        prerope[li] = (k_pre.astype(np.float16), v_val.astype(np.float16))

    del out, cache
    return prerope, rope_parity_err


def _extract_standard_rope_prerope_kv_single(
    model: Any,
    input_ids: Any,
    layers: tuple[int, ...],
) -> tuple[dict[int, tuple[Any, Any]], float]:
    """Extract exact Pre-RoPE K `(S, H_kv, D)` & V `(S, H_kv, D)` for standard-RoPE GQA (Qwen3 / Llama-3.1)."""
    import torch
    from transformers.cache_utils import DynamicCache

    tm = getattr(model, "model", model)
    tc = tm.config
    dev = input_ids.device
    s_len = int(input_ids.shape[1])

    with torch.no_grad():
        out = tm(input_ids=input_ids, past_key_values=DynamicCache(config=tc), use_cache=True)
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=torch.float32, device=dev)
        pos_ids = torch.arange(0, s_len, dtype=torch.long, device=dev).unsqueeze(0)
        cos, sin = tm.rotary_emb(dummy_h, pos_ids)
        cos_f, sin_f = cos[0].float(), sin[0].float()

        prerope: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        max_inv_err = 0.0
        check_layers = (layers[0], layers[-1])
        for li in layers:
            ly = out.past_key_values.layers[li]
            k_post = ly.keys[0].detach().permute(1, 0, 2).float()
            v_val = ly.values[0].detach().permute(1, 0, 2).float()
            k_pre = apply_rotary_pos_emb_torch(k_post, cos_f, sin_f, sign=-1.0)
            if li in check_layers:
                k_re = apply_rotary_pos_emb_torch(k_pre, cos_f, sin_f, sign=+1.0)
                max_inv_err = max(max_inv_err, float((k_re - k_post).abs().max().item()))
            prerope[li] = (k_pre.cpu(), v_val.cpu())
        del out
    return prerope, max_inv_err


def _extract_qwen3_prerope_kv_single(q3_model: Any, input_ids: Any) -> tuple[dict[int, tuple[Any, Any]], float]:
    return _extract_standard_rope_prerope_kv_single(q3_model, input_ids, QWEN3_LAYERS)


def _extract_llama3_prerope_kv_single(l3_model: Any, input_ids: Any) -> tuple[dict[int, tuple[Any, Any]], float]:
    return _extract_standard_rope_prerope_kv_single(l3_model, input_ids, LLAMA3_LAYERS)


def _mount_standard_rope_spliced_cache(
    *,
    tc: Any,
    layers: tuple[int, ...],
    seam_cache: Any,
    transferred_kv: dict[int, tuple[Any, Any]] | None,
    hdr_kv: dict[int, tuple[Any, Any]] | None,
    cos_body: Any | None,
    sin_body: Any | None,
    model_dtype: Any,
    device: Any,
) -> Any:
    """Build exact `DynamicCache` `[hdr | TargetRoPE(transferred_body) | seam]` for Qwen3 / Llama-3.1."""
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=tc)
    for li in layers:
        sl = seam_cache.layers[li]
        sk = sl.keys.detach().to(device=device, dtype=model_dtype)
        sv = sl.values.detach().to(device=device, dtype=model_dtype)
        if transferred_kv is not None:
            assert cos_body is not None and sin_body is not None
            kh, vh = transferred_kv[li]
            if not isinstance(kh, torch.Tensor):
                kh = torch.from_numpy(np.asarray(kh, dtype=np.float32)).to(device=device)
                vh = torch.from_numpy(np.asarray(vh, dtype=np.float32)).to(device=device)
            kp = apply_rotary_pos_emb_torch(kh, cos_body, sin_body, sign=+1.0)
            kb_4d = kp.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
            vb_4d = vh.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
            if hdr_kv is not None and li in hdr_kv:
                k_h, v_h = hdr_kv[li]
                k_cat = torch.cat([k_h.detach().to(device=device, dtype=model_dtype), kb_4d, sk], dim=2)
                v_cat = torch.cat([v_h.detach().to(device=device, dtype=model_dtype), vb_4d, sv], dim=2)
            else:
                k_cat = torch.cat([kb_4d, sk], dim=2)
                v_cat = torch.cat([vb_4d, sv], dim=2)
        else:
            k_cat, v_cat = sk, sv
        cache.update(k_cat.contiguous(), v_cat.contiguous(), li)
    return cache


def _mount_e4b_spliced_cache(
    *,
    e4b_adapter: Any,
    e4b_tc: Any,
    seam_cache: Any,
    transferred_kv: dict[int, tuple[Any, Any]] | None,
    hdr_kv: dict[int, tuple[Any, Any]] | None,
    cos_body: Any | None,
    sin_body: Any | None,
    model_dtype: Any,
    device: Any,
) -> Any:
    import torch
    from transformers.cache_utils import DynamicCache

    phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    gset = set(E4B_GLOBAL_LAYERS)
    for li in e4b_adapter.plan.physical_layer_indices:
        sl = seam_cache.layers[li]
        sk = sl.keys.detach().to(device=device, dtype=model_dtype)
        sv = sl.values.detach().to(device=device, dtype=model_dtype)
        if li in gset and transferred_kv is not None:
            assert cos_body is not None and sin_body is not None
            kh, vh = transferred_kv[li]
            kp = apply_rotary_pos_emb_torch(kh, cos_body, sin_body, sign=+1.0)
            kb_4d = kp.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
            vb_4d = vh.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
            if hdr_kv is not None and li in hdr_kv:
                k_h, v_h = hdr_kv[li]
                phys_kv[li] = (
                    torch.cat([k_h.detach().to(device=device, dtype=model_dtype), kb_4d, sk], dim=2),
                    torch.cat([v_h.detach().to(device=device, dtype=model_dtype), vb_4d, sv], dim=2),
                )
            else:
                phys_kv[li] = (torch.cat([kb_4d, sk], dim=2), torch.cat([vb_4d, sv], dim=2))
        else:
            phys_kv[li] = (sk, sv)
    cache_out, _ = e4b_adapter.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=e4b_tc)
    return cache_out


# ---------------------------------------------------------------------------
# 5. Pre-Training Verification Gates on `Llama-3.1-8B-Instruct`
# ---------------------------------------------------------------------------


def verify_llama3_prerope_and_native_splice(
    *,
    l3_model: Any,
    l3_tok: Any,
    device: Any,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
) -> dict[str, Any]:
    """Verify Llama-3.1-8B Pre-RoPE inversion `< 1e-3` and `native_splice_48` retention `>= 0.90`."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    l3_tm = getattr(l3_model, "model", l3_model)
    l3_tc = l3_tm.config
    l3_dtype = next(l3_tm.parameters()).dtype

    kproj_cap: dict[int, torch.Tensor] = {}
    h0 = l3_tm.layers[0].self_attn.k_proj.register_forward_hook(
        lambda _m, _i, o: kproj_cap.__setitem__(0, o.detach().float())
    )
    h31 = l3_tm.layers[LLAMA3_NUM_LAYERS - 1].self_attn.k_proj.register_forward_hook(
        lambda _m, _i, o: kproj_cap.__setitem__(LLAMA3_NUM_LAYERS - 1, o.detach().float())
    )
    try:
        sample_ids = l3_tok.encode(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            "Verify Llama-3.1-8B Pre-RoPE extraction parity across all 32 GQA layers.<|eot_id|>\n",
            add_special_tokens=False,
        )
        inp = torch.tensor([sample_ids], dtype=torch.long, device=device)
        prerope, max_inv_err = _extract_llama3_prerope_kv_single(l3_model, inp)
        kproj_err = 0.0
        kproj_min_cos = 1.0
        for li in (0, LLAMA3_NUM_LAYERS - 1):
            kp_ref = kproj_cap[li][0].reshape(-1, LLAMA3_NUM_KV_HEADS, LLAMA3_HEAD_DIM)
            kp_pre = prerope[li][0].to(device)
            kp_err = float((kp_pre - kp_ref).abs().max().item())
            kp_cos = float(
                F.cosine_similarity(kp_pre.reshape(-1, LLAMA3_HEAD_DIM), kp_ref.reshape(-1, LLAMA3_HEAD_DIM), dim=-1)
                .min()
                .item()
            )
            kproj_err = max(kproj_err, kp_err)
            kproj_min_cos = min(kproj_min_cos, kp_cos)
    finally:
        h0.remove()
        h31.remove()

    assert max_inv_err < 1e-3, f"Llama-3.1-8B RoPE inversion error {max_inv_err} >= 1e-3!"
    assert kproj_min_cos > 0.999, f"Llama-3.1-8B k_proj min cosine {kproj_min_cos} <= 0.999!"
    _log(
        f"[Llama3 Precheck 1] Pre-RoPE inversion max_err={max_inv_err:.2e} (< 1e-3) | "
        f"k_proj_diff={kproj_err:.2e} | k_proj_min_cos={kproj_min_cos:.6f}"
    )

    _, l3_hdr_kv = _capture_llama3_static_header_kv(l3_model, l3_tok, device)
    sem_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=20)
    precheck_tasks = [("semantic_cf", t) for t in sem_tasks] + [("code_qa", t) for t in code_tasks]

    sem_hits, code_hits = 0, 0
    ora_sem_hits, ora_code_hits = 0, 0
    for fam, task in precheck_tasks:
        p_txt = task["prefix_text"]
        q_txt = task["query_text"]
        exp = task["expected_answer"]
        tp_ids, t_hdr_len, _, tq_ids = _format_llama3_prefix_query(l3_tok, p_txt, q_txt)
        seam = min(seam_tokens, len(tp_ids) - t_hdr_len)
        n_body = len(tp_ids) - t_hdr_len - seam
        budget = max(48, len(l3_tok.encode(exp, add_special_tokens=False)) + 4)

        ora_pred = _greedy_decode_crossfamily(
            model=l3_model,
            tokenizer=l3_tok,
            is_e4b=False,
            prompt_ids=tp_ids + tq_ids,
            past_key_values=None,
            position_offset=0,
            swa_past_len=None,
            max_new_tokens=budget,
            device=device,
        )
        ora_hit = int(strict_eval.check_normalized_em(ora_pred, exp, query_text=q_txt))

        with torch.inference_mode():
            p_in = torch.tensor([tp_ids], dtype=torch.long, device=device)
            p_pre, _ = _extract_llama3_prerope_kv_single(l3_model, p_in)
            nat_body = {
                li: (
                    p_pre[li][0][t_hdr_len : t_hdr_len + n_body].to(device),
                    p_pre[li][1][t_hdr_len : t_hdr_len + n_body].to(device),
                )
                for li in LLAMA3_LAYERS
            }
            hdr_len_actual = int(l3_hdr_kv[0][0].shape[2])
            seam_pos_start = hdr_len_actual + n_body
            seam_ids_t = torch.tensor([tp_ids[-seam:]], dtype=torch.long, device=device)
            seam_pos_t = torch.arange(seam_pos_start, seam_pos_start + seam, dtype=torch.long, device=device).unsqueeze(0)
            seam_out = l3_model.model(
                input_ids=seam_ids_t,
                position_ids=seam_pos_t,
                past_key_values=DynamicCache(config=l3_tc),
                use_cache=True,
            )
            dummy_h = torch.empty((1, 1, int(l3_tc.hidden_size)), dtype=torch.float32, device=device)
            body_pos = torch.arange(hdr_len_actual, hdr_len_actual + n_body, dtype=torch.long, device=device).unsqueeze(0)
            cos_b, sin_b = l3_tm.rotary_emb(dummy_h, body_pos)
            gen_cache = _mount_standard_rope_spliced_cache(
                tc=l3_tc,
                layers=LLAMA3_LAYERS,
                seam_cache=seam_out.past_key_values,
                transferred_kv=nat_body,
                hdr_kv=l3_hdr_kv,
                cos_body=cos_b[0].float(),
                sin_body=sin_b[0].float(),
                model_dtype=l3_dtype,
                device=device,
            )
            del seam_out, nat_body, p_pre

        pred = _greedy_decode_crossfamily(
            model=l3_model,
            tokenizer=l3_tok,
            is_e4b=False,
            prompt_ids=tq_ids,
            past_key_values=gen_cache,
            position_offset=hdr_len_actual + n_body + seam,
            swa_past_len=None,
            max_new_tokens=budget,
            device=device,
        )
        del gen_cache
        hit = int(strict_eval.check_normalized_em(pred, exp, query_text=q_txt))
        if fam == "semantic_cf":
            sem_hits += hit
            ora_sem_hits += ora_hit
        else:
            code_hits += hit
            ora_code_hits += ora_hit

    sem_acc = sem_hits / max(1, len(sem_tasks))
    code_acc = code_hits / max(1, len(code_tasks))
    tot_acc = (sem_hits + code_hits) / max(1, len(precheck_tasks))
    ora_sem_acc = ora_sem_hits / max(1, len(sem_tasks))
    ora_code_acc = ora_code_hits / max(1, len(code_tasks))
    ora_tot_acc = (ora_sem_hits + ora_code_hits) / max(1, len(precheck_tasks))
    rel_code_ret = code_acc / max(1e-6, ora_code_acc)
    rel_tot_ret = tot_acc / max(1e-6, ora_tot_acc)
    _log(
        f"[Llama3 Precheck 2] oracle SemCF={ora_sem_acc:.3f} CodeQA={ora_code_acc:.3f} | "
        f"native_splice_48 SemCF={sem_acc:.3f} CodeQA={code_acc:.3f} | "
        f"retention CodeQA={rel_code_ret:.3f} Combined={rel_tot_ret:.3f}"
    )
    assert sem_acc >= 0.90, f"Llama-3.1-8B native_splice_48 SemCF NormEM={sem_acc:.3f} < 0.90!"
    assert rel_code_ret >= 0.90, f"Llama-3.1-8B native_splice_48 CodeQA retention={rel_code_ret:.3f} < 0.90!"
    assert rel_tot_ret >= 0.90, f"Llama-3.1-8B native_splice_48 combined retention={rel_tot_ret:.3f} < 0.90!"
    return {
        "max_rope_inv_err": max_inv_err,
        "kproj_diff": kproj_err,
        "kproj_min_cos": kproj_min_cos,
        "native_oracle_semcf_norm_em": round(ora_sem_acc, 4),
        "native_oracle_codeqa_norm_em": round(ora_code_acc, 4),
        "native_oracle_combined_norm_em": round(ora_tot_acc, 4),
        "native_splice_48_semcf_norm_em": round(sem_acc, 4),
        "native_splice_48_codeqa_norm_em": round(code_acc, 4),
        "native_splice_48_combined_norm_em": round(tot_acc, 4),
        "native_splice_48_codeqa_vs_oracle": round(rel_code_ret, 4),
        "native_splice_48_combined_vs_oracle": round(rel_tot_ret, 4),
    }


# ---------------------------------------------------------------------------
# 6. Strict Zero-Shot Cross-Lab Evaluation (`v2.2.8-eval-rev5` + Flush)
# ---------------------------------------------------------------------------


def _greedy_decode_crossfamily(
    *,
    model: Any,
    tokenizer: Any,
    is_e4b: bool,
    prompt_ids: list[int],
    past_key_values: Any | None,
    position_offset: int,
    swa_past_len: int | None,
    max_new_tokens: int,
    device: Any,
    return_state: bool = False,
    return_gen_ids: bool = False,
) -> Any:
    """Memory-lean KV-cached greedy decoder supporting E4B, Qwen3-8B, and Llama-3.1-8B."""
    import torch

    q_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    q_len = len(prompt_ids)
    full_past = int(position_offset)
    swa_past = full_past if swa_past_len is None else int(swa_past_len)
    need_hybrid_mask = bool(is_e4b and swa_past != full_past)

    base_mod = getattr(model, "model", model)
    has_lm_head = hasattr(model, "lm_head") and base_mod is not model

    def _call_model_last_logits(
        inp: Any,
        *,
        mask: Any = None,
        pos: Any = None,
        cpos: Any = None,
        cache_obj: Any = None,
    ) -> tuple[Any, Any]:
        kw: dict[str, Any] = {"input_ids": inp, "use_cache": True}
        if mask is not None:
            kw["attention_mask"] = mask
        if pos is not None:
            kw["position_ids"] = pos
        if cpos is not None:
            kw["cache_position"] = cpos
        if cache_obj is not None:
            kw["past_key_values"] = cache_obj
        if has_lm_head:
            b_out = base_mod(**kw)
            last_h = b_out.last_hidden_state[:, -1:, :]
            lgt = _e4b_logits_from_hidden(model, last_h) if is_e4b else model.lm_head(last_h).float()
            return lgt, getattr(b_out, "past_key_values", None)
        m_out = model(**kw)
        return m_out.logits[:, -1:, :].float(), getattr(m_out, "past_key_values", None)

    with torch.inference_mode():
        if past_key_values is not None:
            pos_ids = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device).unsqueeze(0)
            c_pos = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device)
            attn_mask = _make_e4b_hybrid_mask_for_eval(q_len, full_past, swa_past, device) if need_hybrid_mask else None
            last_logits, cur_cache = _call_model_last_logits(
                q_t, mask=attn_mask, pos=pos_ids, cpos=c_pos, cache_obj=past_key_values
            )
        else:
            last_logits, cur_cache = _call_model_last_logits(q_t)

        eos_ids: set[int] = set()
        for src_obj in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(getattr(model, "config", None), "eos_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        ):
            if src_obj is None:
                continue
            if isinstance(src_obj, (list, tuple, set)):
                eos_ids.update(int(x) for x in src_obj)
            else:
                eos_ids.add(int(src_obj))
        conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        specials = getattr(tokenizer, "all_special_tokens", None)
        if callable(conv_fn):
            for eot_tok in ("<end_of_turn>", "<turn|>", "<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>"):
                if specials is not None and eot_tok not in specials:
                    continue
                try:
                    tid = conv_fn(eot_tok)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eos_ids.add(int(tid))

        cur_pos = full_past + q_len
        cur_full_past = full_past + q_len
        cur_swa_past = swa_past + q_len
        gen_ids: list[int] = []
        next_tok = int(torch.argmax(last_logits[0, -1, :]).item())
        first_greedy_tok = next_tok
        budget = max(1, int(max_new_tokens))

        for step_idx in range(budget):
            if next_tok in eos_ids:
                break
            gen_ids.append(next_tok)
            cur_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n" in cur_text and cur_text.strip():
                break
            if step_idx + 1 >= budget:
                break
            nxt_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            p_id = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            c_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            step_mask = (
                _make_e4b_hybrid_mask_for_eval(1, cur_full_past, cur_swa_past, device)
                if (cur_cache is not None and need_hybrid_mask)
                else None
            )
            step_logits, cur_cache = _call_model_last_logits(
                nxt_in, mask=step_mask, pos=p_id, cpos=c_pos, cache_obj=cur_cache
            )
            next_tok = int(torch.argmax(step_logits[0, -1, :]).item())
            cur_pos += 1
            cur_full_past += 1
            cur_swa_past += 1

    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if "\n" in pred_text:
        pred_text = pred_text.split("\n", 1)[0].strip()
    cont_gen_ids = list(gen_ids) if gen_ids else [first_greedy_tok]
    if return_state and return_gen_ids:
        return pred_text, cont_gen_ids, cur_cache, cur_pos, cur_full_past, cur_swa_past
    if return_state:
        return pred_text, cur_cache, cur_pos, cur_full_past, cur_swa_past
    if return_gen_ids:
        return pred_text, cont_gen_ids
    return pred_text


def flush_jsonl_bucket(output_jsonl: Path, bucket_rows: Sequence[dict[str, Any]]) -> None:
    """Append and fsync a completed `(direction, precision, arm)` bucket to JSONL."""
    if not bucket_rows:
        return
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("a", encoding="utf-8") as f:
        for row in bucket_rows:
            f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


@dataclass
class _ModelEvalEndpoint:
    """Unified eval endpoint descriptor supporting Qwen3-8B, Llama-3.1-8B, and E4B."""

    name: str
    cache_prefix: str
    model_id: str
    tok_family: str
    is_e4b: bool
    layers: tuple[int, ...]
    model: Any
    tok: Any
    spokes: dict[str, Any]
    format_prefix_query: Callable[[Any, str, str], tuple[list[int], int, list[tuple[int, int]], list[int]]]
    build_turn2_ids: Callable[[Any, str], list[int]]
    capture_hdr_kv: Callable[[Any, Any, Any], tuple[list[int], dict[int, tuple[Any, Any]]]]
    adapter: Any = None


def run_strict_pair_eval_rev5(
    *,
    endpoint_a: _ModelEvalEndpoint,
    endpoint_b: _ModelEvalEndpoint,
    experiment_name: str,
    num_bands: int = HUB_NUM_BANDS,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    output_json: Path,
    output_md: Path,
    output_jsonl: Path,
    device: Any,
    on_commit: Any | None = None,
) -> dict[str, Any]:
    """Run full locked `v2.2.8-eval-rev5` (`N=65`, all 7 arms, `bf16` & `3bit`) for `A <-> B`."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    verify_locked_strict_eval_sha()
    gpu_sku = torch.cuda.get_device_name(device) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu"

    endpoint_a.model.eval()
    endpoint_b.model.eval()

    hdr_kvs: dict[str, dict[int, tuple[Any, Any]]] = {}
    for ep in (endpoint_a, endpoint_b):
        _, hkv = ep.capture_hdr_kv(ep.model, ep.tok, device)
        hdr_kvs[ep.name] = hkv

    semantic_cf_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=20)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    all_tasks = (
        [("semantic_cf", t) for t in semantic_cf_tasks]
        + [("code_qa", t) for t in code_tasks]
        + [("multiturn", t) for t in mt_tasks]
    )
    _log(
        f"[{experiment_name}] Loaded locked rev5 tasks: SemCF={len(semantic_cf_tasks)} "
        f"CodeQA={len(code_tasks)} MultiTurn={len(mt_tasks)} Total={len(all_tasks)}"
    )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("", encoding="utf-8")

    def _extract_donor_body(ep: _ModelEvalEndpoint, sp_tok_ids: list[int], s_h_len: int) -> dict[int, tuple[Any, Any]]:
        d_in = torch.tensor([sp_tok_ids], dtype=torch.long, device=device)
        if ep.is_e4b:
            d_pre_full, _ = _extract_e4b_prerope_kv_no_logits(ep.model, ep.adapter, ep.layers, d_in)
            return {
                li: (
                    torch.from_numpy(d_pre_full[li][0][s_h_len:].astype(np.float32)).to(device),
                    torch.from_numpy(d_pre_full[li][1][s_h_len:].astype(np.float32)).to(device),
                )
                for li in ep.layers
            }
        d_pre_full, _ = _extract_standard_rope_prerope_kv_single(ep.model, d_in, ep.layers)
        return {
            li: (d_pre_full[li][0][s_h_len:].to(device), d_pre_full[li][1][s_h_len:].to(device))
            for li in ep.layers
        }

    def _eval_direction(
        donor: _ModelEvalEndpoint,
        target: _ModelEvalEndpoint,
        precision_mode: str,
        oracle_ref: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]],
        static_arm_cache: dict[tuple[str, int], dict[str, Any]],
        donor_wire_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]],
    ) -> dict[str, Any]:
        dir_name = f"{donor.name}->{target.name}"
        quant3 = precision_mode == "3bit"
        donor_spoke = donor.spokes[precision_mode].to(device).eval()
        target_spoke = target.spokes[precision_mode].to(device).eval()
        donor_cache_tag = f"{donor.cache_prefix}:{precision_mode}"

        target_tm = _get_text_model(target.model) if target.is_e4b else getattr(target.model, "model", target.model)
        target_tc = target_tm.config
        target_dtype = next(target_tm.parameters()).dtype
        target_base = getattr(target.model, "model", target.model)
        has_tgt_lm_head = hasattr(target.model, "lm_head") and target_base is not target.model
        target_hdr_kv = hdr_kvs[target.name]

        attn_captured: dict[int, torch.Tensor] = {}
        capture_active = [False]
        hooks = []
        for li in target.layers:
            o_mod = target_tm.layers[li].self_attn.o_proj

            def _make_o_hook(layer_i: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    if capture_active[0]:
                        attn_captured[layer_i] = out.detach()

                return _hk

            hooks.append(o_mod.register_forward_hook(_make_o_hook(li)))

        def _forward_slice_logits_and_attn(
            *,
            inp: Any,
            slice_start: int,
            slice_end: int,
            attention_mask: Any = None,
            position_ids: Any = None,
            cache_position: Any = None,
            past_key_values: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            attn_captured.clear()
            capture_active[0] = True
            with torch.inference_mode():
                kw: dict[str, Any] = {"input_ids": inp, "use_cache": False}
                if attention_mask is not None:
                    kw["attention_mask"] = attention_mask
                if position_ids is not None:
                    kw["position_ids"] = position_ids
                if cache_position is not None:
                    kw["cache_position"] = cache_position
                if past_key_values is not None:
                    kw["past_key_values"] = past_key_values
                if has_tgt_lm_head:
                    b_out = target_base(**kw)
                    capture_active[0] = False
                    h_sl = b_out.last_hidden_state[0, slice_start:slice_end, :]
                    lgt_sl = (
                        _e4b_logits_from_hidden(target.model, h_sl).detach().float()
                        if target.is_e4b
                        else target.model.lm_head(h_sl).detach().float()
                    )
                    del b_out
                else:
                    m_out = target.model(**kw)
                    capture_active[0] = False
                    lgt_sl = m_out.logits[0, slice_start:slice_end, :].detach().float()
                    del m_out
                o_st = torch.stack(
                    [attn_captured[li][0, slice_start:slice_end, :].float() for li in target.layers],
                    dim=0,
                )
                attn_captured.clear()
            return lgt_sl, o_st

        arms_summary: dict[str, Any] = {}
        try:
            for arm_name in strict_eval.EVAL_ARMS:
                bucket_rows: list[dict[str, Any]] = []
                s_strict, s_norm = 0, 0
                c_strict, c_norm = 0, 0
                m_strict, m_norm = 0, 0
                kls, ppls, nlls, acos = [], [], [], []

                for idx, (fam, task) in enumerate(all_tasks):
                    cache_key: tuple[Any, ...] = (
                        (arm_name, idx) if arm_name in ("native_oracle", "no_context", "seam_only") else ()
                    )
                    if cache_key and cache_key in static_arm_cache:
                        cached = static_arm_cache[cache_key]
                        ppls.append(cached["ppl"])
                        kls.append(cached["kl"])
                        nlls.append(cached["nll"])
                        acos.append(cached["acos"])
                        if fam == "semantic_cf":
                            s_strict += cached["s_hit"]
                            s_norm += cached["n_hit"]
                        elif fam == "code_qa":
                            c_strict += cached["s_hit"]
                            c_norm += cached["n_hit"]
                        else:
                            m_strict += cached["s_hit"]
                            m_norm += cached["n_hit"]
                        row_copy = dict(cached["row"])
                        row_copy["arm"] = arm_name
                        row_copy["direction"] = f"{dir_name}:{precision_mode}"
                        bucket_rows.append(row_copy)
                        continue

                    t_ex0 = time.perf_counter()
                    p_txt = task["prefix_text"]
                    is_mt = fam == "multiturn" and len(task.get("turns", ())) >= 2
                    q_txt = task["turns"][0]["query_text"] if is_mt else task["query_text"]
                    t2_txt = task["turns"][1]["query_text"] if is_mt else ""
                    t1_exp = task["turns"][0]["expected_answer"] if is_mt else ""
                    exp = task["turns"][-1]["expected_answer"] if is_mt else task["expected_answer"]

                    is_cf = arm_name == "counterfactual_nonce_swap"
                    if is_cf:
                        if fam == "code_qa":
                            p_txt, q_txt, exp, _ = strict_eval.apply_counterfactual_nonce_swap(
                                p_txt, q_txt, exp, seed=228 + idx
                            )
                        elif fam == "semantic_cf":
                            p_txt, q_txt, exp, _, _ = strict_eval.apply_semantic_counterfactual_swap(
                                task, seed=228 + idx
                            )
                        elif is_mt:
                            p_txt, cf_turns, exp, _, _ = strict_eval.apply_multiturn_counterfactual_swap(
                                task, seed=228 + idx
                            )
                            q_txt = cf_turns[0]["query_text"]
                            t2_txt = cf_turns[1]["query_text"]
                            t1_exp = cf_turns[0]["expected_answer"]

                    dp_ids, d_hdr_len, d_bspans, _ = donor.format_prefix_query(donor.tok, p_txt, q_txt)
                    tp_ids, t_hdr_len, t_bspans, tq_ids = target.format_prefix_query(target.tok, p_txt, q_txt)

                    n_q = len(tq_ids)
                    exp_ids = target.tok.encode(exp, add_special_tokens=False)
                    decode_budget = max(48, len(exp_ids) + 4)
                    if is_mt:
                        t2_ids = target.build_turn2_ids(target.tok, t2_txt)
                        t1_budget = max(48, len(target.tok.encode(t1_exp, add_special_tokens=False)) + 4)
                    else:
                        t2_ids = []
                        t1_budget = decode_budget
                    eval_q_txt = t2_txt if is_mt else q_txt

                    if arm_name == "native_oracle":
                        if is_mt:
                            _, ora_gen_ids, cur_c, cur_pos, _, cur_swa = _greedy_decode_crossfamily(
                                model=target.model,
                                tokenizer=target.tok,
                                is_e4b=target.is_e4b,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=t1_budget,
                                device=device,
                                return_state=True,
                                return_gen_ids=True,
                            )
                            pred = _greedy_decode_crossfamily(
                                model=target.model,
                                tokenizer=target.tok,
                                is_e4b=target.is_e4b,
                                prompt_ids=t2_ids,
                                past_key_values=cur_c,
                                position_offset=cur_pos,
                                swa_past_len=cur_swa if target.is_e4b else None,
                                max_new_tokens=decode_budget,
                                device=device,
                            )
                            del cur_c
                        else:
                            pred, ora_gen_ids = _greedy_decode_crossfamily(
                                model=target.model,
                                tokenizer=target.tok,
                                is_e4b=target.is_e4b,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=decode_budget,
                                device=device,
                                return_gen_ids=True,
                            )

                        oracle_cont_ids = list(ora_gen_ids[:48])
                        eval_ids = tq_ids + oracle_cont_ids
                        n_c = len(oracle_cont_ids)
                        full_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                        o_start = len(tp_ids) + n_q - 1
                        o_end = o_start + n_c
                        logits_c, o_stack = _forward_slice_logits_and_attn(
                            inp=full_t,
                            slice_start=o_start,
                            slice_end=o_end,
                        )
                        oracle_ref[idx] = (logits_c.cpu(), o_stack.cpu(), oracle_cont_ids)
                        arm_logits = logits_c
                        arm_o = o_stack
                        o_l = logits_c
                        o_attn_ref = o_stack
                        del full_t
                    else:
                        if is_cf:
                            _, cf_gen_ids = _greedy_decode_crossfamily(
                                model=target.model,
                                tokenizer=target.tok,
                                is_e4b=target.is_e4b,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=t1_budget if is_mt else decode_budget,
                                device=device,
                                return_gen_ids=True,
                            )
                            oracle_cont_ids = list(cf_gen_ids[:48])
                            eval_ids = tq_ids + oracle_cont_ids
                            n_c = len(oracle_cont_ids)
                            full_cf_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                            o_start = len(tp_ids) + n_q - 1
                            o_end = o_start + n_c
                            o_l, o_attn_ref = _forward_slice_logits_and_attn(
                                inp=full_cf_t,
                                slice_start=o_start,
                                slice_end=o_end,
                            )
                            del full_cf_t
                        else:
                            o_logits_cpu, o_attn_cpu, oracle_cont_ids = oracle_ref[idx]
                            o_l = o_logits_cpu.to(device)
                            o_attn_ref = o_attn_cpu.to(device)
                            eval_ids = tq_ids + oracle_cont_ids
                            n_c = len(oracle_cont_ids)

                        c_start = n_q - 1
                        c_end = c_start + n_c
                        with ExitStack() as guard_stack:
                            guard_stack.enter_context(
                                strict_eval.ZeroPrefixLeakageGuard(
                                    target.model,
                                    seam_tokens=seam_tokens,
                                    query_tokens=max(len(eval_ids), len(t2_ids)),
                                    arm_name=arm_name,
                                )
                            )
                            if target_base is not target.model:
                                guard_stack.enter_context(
                                    strict_eval.ZeroPrefixLeakageGuard(
                                        target_base,
                                        seam_tokens=seam_tokens,
                                        query_tokens=max(len(eval_ids), len(t2_ids)),
                                        arm_name=arm_name,
                                    )
                                )
                            if arm_name == "no_context":
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                arm_logits, arm_o = _forward_slice_logits_and_attn(
                                    inp=c_t,
                                    slice_start=c_start,
                                    slice_end=c_end,
                                )
                                gen_cache = None
                                pos_off = 0
                                swa_len: int | None = None
                                del c_t
                            else:
                                seam = min(seam_tokens, len(tp_ids) - t_hdr_len)
                                seam_start_byte = int(t_bspans[-seam][0])
                                matched_keep = cut_donor_prefix_at_seam_byte(d_bspans, seam_start_byte)
                                n_donor_prefix = len(matched_keep)

                                def _get_full_donor_canonical(
                                    sp_tok_ids: list[int],
                                    s_h_len: int,
                                    src_bspans: list[tuple[int, int]],
                                    w_txt: str,
                                ) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
                                    ck = (donor_cache_tag, w_txt)
                                    if ck in donor_wire_cache:
                                        return donor_wire_cache[ck]
                                    with torch.inference_mode():
                                        d_pre_body = _extract_donor_body(donor, sp_tok_ids, s_h_len)
                                        can_k, can_v = donor_spoke.write_to_canonical(d_pre_body, quantize_3bit_ste=False)
                                    bsp_norm = [(int(bs), int(be)) for bs, be in src_bspans]
                                    donor_wire_cache[ck] = (bsp_norm, can_k.float().cpu().numpy(), can_v.float().cpu().numpy())
                                    return donor_wire_cache[ck]

                                if arm_name == "seam_only":
                                    transferred = None
                                    swa_len = seam
                                else:
                                    if arm_name == "wrong_cartridge":
                                        src_idx = (idx + 1) % len(all_tasks)
                                        src_txt = all_tasks[src_idx][1]["prefix_text"]
                                        sp_ids, s_hdr_len, s_bspans, _ = donor.format_prefix_query(
                                            donor.tok, src_txt, q_txt
                                        )
                                        wire_txt = src_txt
                                    else:
                                        sp_ids, s_hdr_len, s_bspans = dp_ids, d_hdr_len, d_bspans
                                        wire_txt = p_txt

                                    full_bspans, can_k_full, can_v_full = _get_full_donor_canonical(
                                        sp_ids, s_hdr_len, s_bspans, wire_txt
                                    )
                                    if arm_name == "wrong_cartridge":
                                        n_src = len(full_bspans)
                                        src_bytes = max(1, int(full_bspans[-1][1])) if full_bspans else 1
                                        idx_map = np.arange(n_donor_prefix) % max(1, n_src)
                                        can_k_np = can_k_full[:, idx_map].copy()
                                        can_v_np = can_v_full[:, idx_map].copy()
                                        wire_spans_cut = [
                                            (
                                                int(full_bspans[int(j)][0]) + (k // max(1, n_src)) * src_bytes,
                                                int(full_bspans[int(j)][1]) + (k // max(1, n_src)) * src_bytes,
                                            )
                                            for k, j in enumerate(idx_map)
                                        ]
                                    else:
                                        can_k_np = can_k_full[:, matched_keep].copy()
                                        can_v_np = can_v_full[:, matched_keep].copy()
                                        wire_spans_cut = [full_bspans[i] for i in matched_keep]

                                    with torch.inference_mode():
                                        if quant3:
                                            hdr = KVLightHeader(
                                                global_band_indices=tuple(range(can_k_np.shape[0])),
                                                num_slots=int(can_k_np.shape[1]),
                                                local_seam_tokens=seam_tokens,
                                                pooling_mode="last_subword",
                                                donor_model_id=donor.model_id,
                                                donor_tokenizer_id=donor.tok_family,
                                            )
                                            raw_bytes = KVLightPayload.pack_from_float(can_k_np, can_v_np, hdr).to_bytes()
                                            can_k_np, can_v_np = KVLightPayload.from_bytes(raw_bytes).unpack_to_float()

                                        pkt = strict_eval.build_strict_wire_packet(
                                            wire_spans_cut,
                                            can_k_np,
                                            can_v_np,
                                        )
                                        strict_eval.validate_wire_packet(pkt)

                                        can_t = (
                                            torch.from_numpy(pkt["hub_K"]).float().to(device),
                                            torch.from_numpy(pkt["hub_V"]).float().to(device),
                                        )
                                        sp_use = (
                                            strict_eval.build_random_or_shuffled_spoke(target_spoke, seed=228 + idx)
                                            if arm_name == "random_or_shuffled_spoke"
                                            else target_spoke
                                        )
                                        transferred = sp_use.read_from_canonical(can_t)
                                    swa_len = seam

                                first_g = target.layers[0]
                                hdr_len_actual = int(target_hdr_kv[first_g][0].shape[2])
                                total_mount_len = (hdr_len_actual + n_donor_prefix + seam) if transferred is not None else seam
                                seam_ids_t = torch.tensor([tp_ids[-seam:]], dtype=torch.long, device=device)
                                seam_pos_start = (hdr_len_actual + n_donor_prefix) if transferred is not None else 0
                                seam_pos_t = torch.arange(
                                    seam_pos_start, seam_pos_start + seam, dtype=torch.long, device=device
                                ).unsqueeze(0)

                                if target.is_e4b:
                                    with torch.inference_mode():
                                        seam_out = target_base(
                                            input_ids=seam_ids_t,
                                            position_ids=seam_pos_t,
                                            past_key_values=DynamicCache(config=target_tc),
                                            use_cache=True,
                                        )
                                        cos_b = sin_b = None
                                        if transferred is not None:
                                            dummy_h = torch.empty((1, 1, int(target_tc.hidden_size)), dtype=target_dtype, device=device)
                                            body_pos = torch.arange(
                                                hdr_len_actual, hdr_len_actual + n_donor_prefix, dtype=torch.long, device=device
                                            ).unsqueeze(0)
                                            cos_b, sin_b = target_tm.rotary_emb(dummy_h, body_pos, "full_attention")
                                            cos_b, sin_b = cos_b[0].float(), sin_b[0].float()
                                        gen_cache = _mount_e4b_spliced_cache(
                                            e4b_adapter=target.adapter,
                                            e4b_tc=target_tc,
                                            seam_cache=seam_out.past_key_values,
                                            transferred_kv=transferred,
                                            hdr_kv=target_hdr_kv if transferred is not None else None,
                                            cos_body=cos_b,
                                            sin_body=sin_b,
                                            model_dtype=target_dtype,
                                            device=device,
                                        )
                                    pos_off = total_mount_len
                                    swa_len = seam
                                    gset_e4b = set(E4B_GLOBAL_LAYERS)
                                    swa_layers = {
                                        li: (gen_cache.layers[li].keys, gen_cache.layers[li].values)
                                        for li in target.adapter.plan.physical_layer_indices
                                        if li not in gset_e4b
                                    }
                                    strict_eval.assert_ephemeral_local_states_clean(
                                        seam_tokens=seam_tokens,
                                        swa_layer_states=swa_layers,
                                        require_zero_initial=False,
                                    )
                                    del seam_out
                                else:
                                    with torch.inference_mode():
                                        seam_out = target_base(
                                            input_ids=seam_ids_t,
                                            position_ids=seam_pos_t,
                                            past_key_values=DynamicCache(config=target_tc),
                                            use_cache=True,
                                        )
                                        cos_b = sin_b = None
                                        if transferred is not None:
                                            dummy_h = torch.empty((1, 1, int(target_tc.hidden_size)), dtype=torch.float32, device=device)
                                            body_pos = torch.arange(
                                                hdr_len_actual, hdr_len_actual + n_donor_prefix, dtype=torch.long, device=device
                                            ).unsqueeze(0)
                                            cos_b, sin_b = target_tm.rotary_emb(dummy_h, body_pos)
                                            cos_b, sin_b = cos_b[0].float(), sin_b[0].float()
                                        gen_cache = _mount_standard_rope_spliced_cache(
                                            tc=target_tc,
                                            layers=target.layers,
                                            seam_cache=seam_out.past_key_values,
                                            transferred_kv=transferred,
                                            hdr_kv=target_hdr_kv if transferred is not None else None,
                                            cos_body=cos_b,
                                            sin_body=sin_b,
                                            model_dtype=target_dtype,
                                            device=device,
                                        )
                                    pos_off = total_mount_len
                                    swa_len = None
                                    del seam_out

                                eval_cache = copy.deepcopy(gen_cache)
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                pos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device).unsqueeze(0)
                                cpos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device)
                                amask = (
                                    _make_e4b_hybrid_mask_for_eval(len(eval_ids), pos_off, swa_len, device)
                                    if (target.is_e4b and swa_len is not None and swa_len != pos_off)
                                    else None
                                )
                                arm_logits, arm_o = _forward_slice_logits_and_attn(
                                    inp=c_t,
                                    slice_start=c_start,
                                    slice_end=c_end,
                                    attention_mask=amask,
                                    position_ids=pos,
                                    cache_position=cpos,
                                    past_key_values=eval_cache,
                                )
                                del eval_cache, c_t

                            if is_mt:
                                _, cur_c, cur_pos, _, cur_swa = _greedy_decode_crossfamily(
                                    model=target.model,
                                    tokenizer=target.tok,
                                    is_e4b=target.is_e4b,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=t1_budget,
                                    device=device,
                                    return_state=True,
                                )
                                pred = _greedy_decode_crossfamily(
                                    model=target.model,
                                    tokenizer=target.tok,
                                    is_e4b=target.is_e4b,
                                    prompt_ids=t2_ids,
                                    past_key_values=cur_c,
                                    position_offset=cur_pos,
                                    swa_past_len=cur_swa if target.is_e4b else None,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                )
                                del cur_c
                            else:
                                pred = _greedy_decode_crossfamily(
                                    model=target.model,
                                    tokenizer=target.tok,
                                    is_e4b=target.is_e4b,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                )
                            if gen_cache is not None:
                                del gen_cache

                    if arm_name == "native_oracle":
                        kl = 0.0
                    else:
                        kl = float(
                            F.kl_div(F.log_softmax(arm_logits, dim=-1), F.softmax(o_l, dim=-1), reduction="batchmean").item()
                        )
                    tgt_ids_t = torch.tensor(oracle_cont_ids, dtype=torch.long, device=device)
                    nll = float(F.cross_entropy(arm_logits, tgt_ids_t).item())
                    acos_val = float(
                        F.cosine_similarity(
                            arm_o.reshape(-1, arm_o.shape[-1]),
                            o_attn_ref.reshape(-1, o_attn_ref.shape[-1]),
                            dim=-1,
                        )
                        .mean()
                        .item()
                    )
                    ppls.append(math.exp(min(nll, 20.0)))
                    kls.append(kl)
                    nlls.append(nll)
                    acos.append(acos_val)
                    s_hit = int(strict_eval.check_strict_em(pred, exp))
                    n_hit = int(strict_eval.check_normalized_em(pred, exp, query_text=eval_q_txt))
                    if fam == "semantic_cf":
                        s_strict += s_hit
                        s_norm += n_hit
                    elif fam == "code_qa":
                        c_strict += s_hit
                        c_norm += n_hit
                    else:
                        m_strict += s_hit
                        m_norm += n_hit

                    row_obj = {
                        "example_id": f"{fam}:{task['task_id']}",
                        "track": task.get("track", fam),
                        "arm": arm_name,
                        "direction": f"{dir_name}:{precision_mode}",
                        "ctx_len": len(tp_ids),
                        "gpu_sku": gpu_sku,
                        "latency_ms": round((time.perf_counter() - t_ex0) * 1000.0, 3),
                        "query_text": eval_q_txt,
                        "expected_answer": exp,
                        "pred_text": pred,
                        "oracle_cont_len": len(oracle_cont_ids),
                        "metrics": {
                            "strict_em": float(s_hit),
                            "normalized_em": float(n_hit),
                            "attn_out_cos": acos_val,
                            "oracle_cont_kl": kl,
                            "oracle_cont_nll": nll,
                            "neg_full_seq_kl": -kl,
                            "neg_nll": -nll,
                        },
                    }
                    bucket_rows.append(row_obj)
                    if arm_name in ("native_oracle", "no_context", "seam_only"):
                        static_arm_cache[(arm_name, idx)] = {
                            "ppl": ppls[-1],
                            "kl": kl,
                            "nll": nll,
                            "acos": acos_val,
                            "s_hit": s_hit,
                            "n_hit": n_hit,
                            "row": row_obj,
                        }

                flush_jsonl_bucket(output_jsonl, bucket_rows)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                mean_kl = float(np.mean(kls)) if kls else 0.0
                mean_nll = float(np.mean(nlls)) if nlls else 0.0
                mean_ppl = float(np.mean(ppls)) if ppls else 1.0
                arms_summary[arm_name] = {
                    "arm": arm_name,
                    "semantic_cf_strict_em": round(s_strict / max(1, len(semantic_cf_tasks)), 4),
                    "semantic_cf_normalized_em": round(s_norm / max(1, len(semantic_cf_tasks)), 4),
                    "code_qa_strict_em": round(c_strict / max(1, len(code_tasks)), 4),
                    "code_qa_normalized_em": round(c_norm / max(1, len(code_tasks)), 4),
                    "multiturn_strict_em": round(m_strict / max(1, len(mt_tasks)), 4),
                    "multiturn_normalized_em": round(m_norm / max(1, len(mt_tasks)), 4),
                    "oracle_cont_kl": round(mean_kl, 6),
                    "oracle_cont_nll": round(mean_nll, 4),
                    "mean_ppl": round(mean_ppl, 4),
                    "full_seq_kl_vs_oracle": round(mean_kl, 6),
                    "attn_out_cos": round(float(np.mean(acos)) if acos else 0.0, 6),
                    "mean_answer_nll": round(mean_nll, 4),
                }
                _log(
                    f"[{dir_name}:{precision_mode}] {arm_name:24s} | SemCF={arms_summary[arm_name]['semantic_cf_normalized_em']:.3f} "
                    f"Code={arms_summary[arm_name]['code_qa_normalized_em']:.3f} MT={arms_summary[arm_name]['multiturn_normalized_em']:.3f} "
                    f"OracleKL={arms_summary[arm_name]['oracle_cont_kl']:.4f} AttnCos={arms_summary[arm_name]['attn_out_cos']:.4f}"
                )
        finally:
            for h in hooks:
                h.remove()
            attn_captured.clear()
            donor_spoke.cpu()
            target_spoke.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ora_ppl = arms_summary["native_oracle"]["mean_ppl"]
        ora_nll = arms_summary["native_oracle"]["oracle_cont_nll"]
        seam_kl = arms_summary["seam_only"]["oracle_cont_kl"]
        for rec in arms_summary.values():
            rec["delta_oracle_cont_nll"] = round(rec["oracle_cont_nll"] - ora_nll, 4)
            rec["delta_ppl"] = round(rec["mean_ppl"] - ora_ppl, 4)
            for prefix_k, metric_k in (
                ("semantic_cf_floor_norm_ret_strict", "semantic_cf_strict_em"),
                ("semantic_cf_floor_norm_ret_normalized", "semantic_cf_normalized_em"),
                ("code_qa_floor_norm_ret_strict", "code_qa_strict_em"),
                ("code_qa_floor_norm_ret_normalized", "code_qa_normalized_em"),
                ("multiturn_floor_norm_ret_strict", "multiturn_strict_em"),
                ("multiturn_floor_norm_ret_normalized", "multiturn_normalized_em"),
            ):
                rec[prefix_k] = round(
                    strict_eval.compute_floor_normalized_retention(
                        rec[metric_k],
                        arms_summary["seam_only"][metric_k],
                        arms_summary["native_oracle"][metric_k],
                    ),
                    4,
                )
            rec["soft_prompt_overfit_check"] = strict_eval.check_soft_prompt_overfit(
                mean_answer_nll=rec["oracle_cont_nll"],
                native_oracle_nll=ora_nll,
                full_seq_kl_vs_oracle=rec["oracle_cont_kl"],
                baseline_full_seq_kl=seam_kl,
            )
        return {"direction": dir_name, "precision": precision_mode, "arms": arms_summary}

    directions: dict[str, Any] = {}
    any_disq = False
    for donor, target in ((endpoint_a, endpoint_b), (endpoint_b, endpoint_a)):
        dir_name = f"{donor.name}->{target.name}"
        oracle_ref_dir: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
        static_cache_dir: dict[tuple[str, int], dict[str, Any]] = {}
        donor_wire_dir: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}
        bf16_res = _eval_direction(donor, target, "bf16", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        if on_commit is not None:
            on_commit()
            _log(f"[commit] Flushed ({dir_name}, bf16) eval bucket")
        bit3_res = _eval_direction(donor, target, "3bit", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        if on_commit is not None:
            on_commit()
            _log(f"[commit] Flushed ({dir_name}, 3bit) eval bucket")
        for r in (bf16_res, bit3_res):
            for rec in r["arms"].values():
                if rec["soft_prompt_overfit_check"]["disqualified"]:
                    any_disq = True
        directions[dir_name] = {
            "bf16": bf16_res,
            "3bit": bit3_res,
            "bf16_vs_3bit_delta": strict_eval.compute_bf16_vs_3bit_delta(bf16_res, bit3_res),
        }

    # Free eval caches before 32K latency bench so 40GB A100 never OOMs after all 1,820 records finish!
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    lat_spoke = endpoint_b.spokes["3bit"].to(device)
    try:
        latency_table = strict_eval.benchmark_context_scaling_latency(
            num_global_bands=int(num_bands),
            target_layers=len(endpoint_b.layers),
            spoke=lat_spoke,
            device=device,
            seam_tokens=seam_tokens,
        )
    except torch.OutOfMemoryError:
        _log("[v244-star] CUDA OOM in legacy 32K eager latency bench on <=40GB VRAM; falling back to CPU latency bench (real Triton 32K bench is v2.3.5b).")
        lat_spoke.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        latency_table = strict_eval.benchmark_context_scaling_latency(
            num_global_bands=int(num_bands),
            target_layers=len(endpoint_b.layers),
            spoke=lat_spoke,
            device=torch.device("cpu"),
            seam_tokens=seam_tokens,
        )
    finally:
        lat_spoke.cpu()

    report = {
        "schema": strict_eval.EVAL_SCHEMA_VERSION,
        "experiment": experiment_name,
        "mode": "live_gpu_zero_shot_star_topology",
        "gpu_sku": gpu_sku,
        "status": "FAIL" if any_disq else "PASS",
        "disqualification_reason": "Soft-Prompt Overfit" if any_disq else None,
        "task_families": {
            "track_a_semantic_cf_count": len(semantic_cf_tasks),
            "track_b_code_qa_count": len(code_tasks),
            "semantic_cf_count": len(semantic_cf_tasks),
            "unseen_repo_code_qa_count": len(code_tasks),
            "multiturn_carryover_count": len(mt_tasks),
        },
        "track_separation": strict_eval._build_track_separation_summary(directions),
        "directions": directions,
        "context_scaling_latency": latency_table,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    strict_eval.write_markdown_report(report, output_md)

    grade_script = _REPO_ROOT / "scripts" / "grade_v228_phase2.py"
    if grade_script.exists():
        for base_arm in ("wrong_cartridge", "seam_only"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(grade_script),
                    "--jsonl",
                    str(output_jsonl),
                    "--eval-script",
                    str(_REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"),
                    "--baseline-arm",
                    base_arm,
                ],
                cwd=str(_REPO_ROOT),
                check=False,
            )
            _log(f"[grade_v228_phase2 baseline={base_arm}] exit={proc.returncode}")
    return report


# ---------------------------------------------------------------------------
# 7. Deterministic 0.00 CU CPU Dry-Run (`--dry-run-cpu`)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(output_json: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    """Full synthetic 0.00 CU CPU dry-run proving O(N) star transitivity, frozen hub SHA-256,
    6-band `[5,5,5,5,6,6]` Llama-3.1 spoke fit, 2 BF16 + 2 QAT steps, zero-shot `Qwen3 <-> Llama3`
    3-bit `.kvlight` wire roundtrip, and `grade_v228_phase2.py` vs both baselines.
    """
    import tempfile
    import torch
    from benchmarks.v228 import eval_kvlight_strict as strict_eval
    from benchmarks.v229.train_v229_trickshot import compute_prefix_dependence_weights, compute_weighted_logit_kl_loss

    t0 = time.perf_counter()
    _log("=== KVHawk v2.4.4 O(N) Star-Topology Zero-Shot Cross-Lab Teleport: SYNTHETIC CPU DRY-RUN (0.00 CU) ===")
    eval_sha = verify_locked_strict_eval_sha()

    cfg = V244StarTrainConfig(llama3_band_hidden_dim=32)
    corpus = build_taskblind_continuation_corpus(min_tokens=1_500_000, seed=cfg.seed)
    assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_pls_spoke_classes()

    # ------------------------------------------------------------------
    # Part A: Exact Mathematical Proof of Zero-Shot Star Transitivity
    #   1. Fit E4B <-> Qwen3 PLS Hub (Llama3 NEVER SEEN). Freeze E4B & Qwen3!
    #   2. Fit Llama3 ([5,5,5,5,6,6] non-uniform bands) onto FROZEN E4B Hub (Qwen3 NEVER SEEN!).
    #   3. Measure ZERO-SHOT Qwen3 -> Frozen Hub -> Llama3 & Llama3 -> Frozen Hub -> Qwen3!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(cfg.seed)
    n_tr, n_val = 256, 128
    d_s = 8
    d_e_priv = 16
    d_q_priv_band = 10
    d_l_priv_widths = (5, 5, 5, 5, 6, 6)  # proportional to [5,5,5,5,6,6]!
    d_q_tot_priv = HUB_NUM_BANDS * d_q_priv_band
    d_l_tot_priv = sum(d_l_priv_widths)

    def _orth_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        total_d = d_s + d_e_priv + d_q_tot_priv + d_l_tot_priv
        raw = rng.standard_normal((n, total_d))
        raw -= raw.mean(axis=0, keepdims=True)
        q_mat, _ = np.linalg.qr(raw)
        c0 = d_s
        c1 = c0 + d_e_priv
        c2 = c1 + d_q_tot_priv
        return (
            q_mat[:, :c0] * math.sqrt(float(n)),
            q_mat[:, c0:c1] * (3.0 * math.sqrt(float(n))),
            q_mat[:, c1:c2] * (3.0 * math.sqrt(float(n))),
            q_mat[:, c2:] * (3.0 * math.sqrt(float(n))),
        )

    s_tr, pe_tr, pq_tr, pl_tr = _orth_split(n_tr)
    s_val, pe_val, pq_val, pl_val = _orth_split(n_val)
    s_all = np.concatenate([s_tr, s_val], axis=0)
    pe_all = np.concatenate([pe_tr, pe_val], axis=0)
    pq_all = np.concatenate([pq_tr, pq_val], axis=0)
    pl_all = np.concatenate([pl_tr, pl_val], axis=0)

    # E4B: 4 layers x 6d = 24d (first d_s=8 shared + 16 private)
    x_e4b_sm = np.concatenate([s_all, pe_all], axis=1).astype(np.float32)

    # Qwen3: 6 bands x (8 + 10) = 108d
    q_bands_sm = []
    for b in range(HUB_NUM_BANDS):
        rot_q, _ = np.linalg.qr(rng.standard_normal((d_s, d_s)))
        q_shared_b = (s_all @ rot_q) * (1.0 + 0.08 * b)
        q_priv_b = pq_all[:, b * d_q_priv_band : (b + 1) * d_q_priv_band]
        q_bands_sm.append(np.concatenate([q_shared_b, q_priv_b], axis=1))
    x_q3_sm = np.concatenate(q_bands_sm, axis=1).astype(np.float32)

    # Llama3: non-uniform 6 bands of widths (8+5, 8+5, 8+5, 8+5, 8+6, 8+6) = (13, 13, 13, 13, 14, 14) = 80d
    l_bands_sm = []
    l_group_dims_sm: list[int] = []
    l_off = 0
    for b, pw in enumerate(d_l_priv_widths):
        rot_l, _ = np.linalg.qr(rng.standard_normal((d_s, d_s)))
        l_shared_b = (s_all @ rot_l) * (1.2 - 0.05 * b)
        l_priv_b = pl_all[:, l_off : l_off + pw]
        l_off += pw
        l_bands_sm.append(np.concatenate([l_shared_b, l_priv_b], axis=1))
        l_group_dims_sm.append(d_s + pw)
    x_l3_sm = np.concatenate(l_bands_sm, axis=1).astype(np.float32)

    # Step A1: Fit frozen v2.4.3b E4B <-> Qwen3 PLS Hub (Llama3 NEVER touched!)
    q_band_width_sm = d_s + d_q_priv_band
    e2q_band_hubs = [
        fit_cross_covariance_pls_hub(
            x_e4b_sm[:n_tr],
            x_q3_sm[:n_tr, b * q_band_width_sm : (b + 1) * q_band_width_sm],
            rank=d_s,
            ridge_reg=1e-5,
        )
        for b in range(HUB_NUM_BANDS)
    ]
    z_anchor_tr_sm = np.stack([bh.project_A_to_hub(x_e4b_sm[:n_tr]) for bh in e2q_band_hubs], axis=0)
    z_anchor_val_sm = np.stack([bh.project_A_to_hub(x_e4b_sm[n_tr:]) for bh in e2q_band_hubs], axis=0)
    z_q3_val_sm = np.stack(
        [
            bh.project_B_to_hub(x_q3_sm[n_tr:, b * q_band_width_sm : (b + 1) * q_band_width_sm])
            for b, bh in enumerate(e2q_band_hubs)
        ],
        axis=0,
    )

    # Step A2: Fit Llama3 onto FROZEN E4B hub coordinates `z_anchor_tr_sm` (Qwen3 NEVER SEEN!)
    ridge_sm = fit_star_spoke_to_frozen_hub(
        z_anchor_tr_sm,
        x_l3_sm[:n_tr],
        group_dims=l_group_dims_sm,
        ridge_reg_z=1e-5,
        ridge_reg_x=1e-5,
        label="dry-small",
        use_cuda=False,
    )

    # Step A3: Measure E4B -> Frozen Hub -> Llama3 AND ZERO-SHOT Qwen3 <-> Frozen Hub <-> Llama3!
    x_l3_from_e4b = ridge_sm.reconstruct_hub_to_L(z_anchor_val_sm)
    x_l3_from_q3_zs = ridge_sm.reconstruct_hub_to_L(z_q3_val_sm)
    z_l3_val_sm = ridge_sm.project_L_to_hub(x_l3_sm[n_tr:])
    x_q3_from_l3_zs = np.concatenate(
        [
            (z_l3_val_sm[b].astype(np.float64) @ bh.W_hub_to_B.astype(np.float64) + bh.mu_B.astype(np.float64)[None, :]).astype(
                np.float32
            )
            for b, bh in enumerate(e2q_band_hubs)
        ],
        axis=-1,
    )

    # Compare on the shared signal coordinates of each band (private modes are mathematically zeroed)
    def _extract_shared_slices(arr: np.ndarray, widths: Sequence[int]) -> np.ndarray:
        parts = []
        o = 0
        for w in widths:
            parts.append(arr[:, o : o + d_s])
            o += w
        return np.concatenate(parts, axis=-1)

    l_gt_shared = _extract_shared_slices(x_l3_sm[n_tr:], l_group_dims_sm)
    l_e2l_shared = _extract_shared_slices(x_l3_from_e4b, l_group_dims_sm)
    l_q2l_shared = _extract_shared_slices(x_l3_from_q3_zs, l_group_dims_sm)
    q_gt_shared = _extract_shared_slices(x_q3_sm[n_tr:], [q_band_width_sm] * HUB_NUM_BANDS)
    q_l2q_shared = _extract_shared_slices(x_q3_from_l3_zs, [q_band_width_sm] * HUB_NUM_BANDS)

    ang_e2l_sm = evaluate_true_cross_family_angle(l_gt_shared, l_e2l_shared)
    ang_q2l_zs = evaluate_true_cross_family_angle(l_gt_shared, l_q2l_shared)
    ang_l2q_zs = evaluate_true_cross_family_angle(q_gt_shared, q_l2q_shared)
    assert ang_e2l_sm["angle_deg"] < 5.0 and ang_e2l_sm["centered_r2_k"] > 0.95, ang_e2l_sm
    assert ang_q2l_zs["angle_deg"] < 5.0 and ang_q2l_zs["centered_r2_k"] > 0.95, ang_q2l_zs
    assert ang_l2q_zs["angle_deg"] < 5.0 and ang_l2q_zs["centered_r2_k"] > 0.95, ang_l2q_zs
    _log(
        f"[Part A Zero-Shot Star Proof] E4B->L3={ang_e2l_sm['angle_deg']:.3f}deg (R2={ang_e2l_sm['centered_r2_k']:.4f}) | "
        f"ZERO-SHOT Qwen3->L3={ang_q2l_zs['angle_deg']:.3f}deg (R2={ang_q2l_zs['centered_r2_k']:.4f}) | "
        f"ZERO-SHOT L3->Qwen3={ang_l2q_zs['angle_deg']:.3f}deg (R2={ang_l2q_zs['centered_r2_k']:.4f})"
    )

    # ------------------------------------------------------------------
    # Part B: Full-Dimension Production Spoke Pipeline
    #   - Save & reload frozen v2.4.3b E4B & Qwen3 spokes from temp `--anchor-dir`
    #   - Phase 0 full-dim `[5120,5120,5120,5120,6144,6144]` Ridge fit onto frozen E4B hub
    #   - 2 BF16 steps (frozen_e4b_bf16) + 2 3-bit QAT steps (frozen_e4b_qat3bit)
    #   - Verify frozen E4B SHA-256 bit-exact unchanged & l3_spoke weights updated
    #   - Zero-shot `Qwen3 -> 3-bit .kvlight -> Llama3` & `Llama3 -> 3-bit .kvlight -> Qwen3`
    #   - `scripts/grade_v228_phase2.py` vs BOTH `wrong_cartridge` and `seam_only`
    # ------------------------------------------------------------------
    torch.manual_seed(cfg.seed)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        anchor_dir = tmp_path / "anchor_v243b"
        anchor_dir.mkdir(parents=True, exist_ok=True)

        # Build synthetic frozen v2.4.3b anchor checkpoints (full production dimensions!)
        e4b_bf16_init = PLSResidualSpoke(
            family="E4B",
            model_id=E4B_MODEL_ID,
            layers=E4B_GLOBAL_LAYERS,
            n_kv=E4B_NUM_KV_HEADS,
            d_head=E4B_HEAD_DIM,
            num_bands=HUB_NUM_BANDS,
            hidden_dim=64,
            fc2_clamp=cfg.fc2_clamp,
        )
        e4b_qat_init = PLSResidualSpoke(
            family="E4B",
            model_id=E4B_MODEL_ID,
            layers=E4B_GLOBAL_LAYERS,
            n_kv=E4B_NUM_KV_HEADS,
            d_head=E4B_HEAD_DIM,
            num_bands=HUB_NUM_BANDS,
            hidden_dim=64,
            fc2_clamp=cfg.fc2_clamp,
        )
        q3_bf16_init = GroupedBandPLSResidualSpoke(
            family="Qwen3",
            model_id=QWEN3_MODEL_ID,
            layer_groups=QWEN3_LAYER_GROUPS,
            n_kv=QWEN3_NUM_KV_HEADS,
            d_head=QWEN3_HEAD_DIM,
            hidden_dim=32,
            fc2_clamp=cfg.fc2_clamp,
        )
        q3_qat_init = GroupedBandPLSResidualSpoke(
            family="Qwen3",
            model_id=QWEN3_MODEL_ID,
            layer_groups=QWEN3_LAYER_GROUPS,
            n_kv=QWEN3_NUM_KV_HEADS,
            d_head=QWEN3_HEAD_DIM,
            hidden_dim=32,
            fc2_clamp=cfg.fc2_clamp,
        )
        with torch.no_grad():
            for sp in (e4b_bf16_init, e4b_qat_init):
                for kv in ("k", "v"):
                    getattr(sp, f"pls_write_{kv}").weight.normal_(0.0, 1.0 / math.sqrt(4096.0))
                    getattr(sp, f"pls_read_{kv}").weight.normal_(0.0, 1.0 / math.sqrt(float(HUB_DIM)))
            for sp in (q3_bf16_init, q3_qat_init):
                for kv in ("k", "v"):
                    for b in range(HUB_NUM_BANDS):
                        getattr(sp, f"pls_write_{kv}")[b].weight.normal_(0.0, 1.0 / math.sqrt(6144.0))
                        getattr(sp, f"pls_read_{kv}")[b].weight.normal_(0.0, 1.0 / math.sqrt(float(BAND_DIM)))

        torch.save(e4b_bf16_init.export_checkpoint(step=500, precision="bf16"), anchor_dir / ANCHOR_CKPT_FILES["e4b_bf16"])
        torch.save(e4b_qat_init.export_checkpoint(step=800, precision="3bit"), anchor_dir / ANCHOR_CKPT_FILES["e4b_qat3bit"])
        torch.save(q3_bf16_init.export_checkpoint(step=500, precision="bf16"), anchor_dir / ANCHOR_CKPT_FILES["qwen3_bf16"])
        torch.save(q3_qat_init.export_checkpoint(step=800, precision="3bit"), anchor_dir / ANCHOR_CKPT_FILES["qwen3_qat3bit"])
        del e4b_bf16_init, e4b_qat_init, q3_bf16_init, q3_qat_init

        q3_bf16_file_sha_before = sha256_file(anchor_dir / ANCHOR_CKPT_FILES["qwen3_bf16"])
        q3_qat_file_sha_before = sha256_file(anchor_dir / ANCHOR_CKPT_FILES["qwen3_qat3bit"])

        # Load ONLY frozen E4B spokes (Qwen3 NOT loaded during Phase 0 / Phase 1!)
        frozen_e4b_bf16 = PLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / ANCHOR_CKPT_FILES["e4b_bf16"], map_location="cpu", weights_only=False)
        )
        frozen_e4b_qat3bit = PLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / ANCHOR_CKPT_FILES["e4b_qat3bit"], map_location="cpu", weights_only=False)
        )
        e4b_bf16_sha_before = freeze_spoke(frozen_e4b_bf16)
        e4b_qat_sha_before = freeze_spoke(frozen_e4b_qat3bit)

        # Phase 0 full-dim Ridge fit onto frozen E4B hub (`N=48`, Woodbury dual -> instant on CPU!)
        n_full_dry = 48
        x_e4b_k_dry = rng.standard_normal((n_full_dry, 4096)).astype(np.float32) * 0.5
        x_e4b_v_dry = rng.standard_normal((n_full_dry, 4096)).astype(np.float32) * 0.5
        x_l3_k_dry = rng.standard_normal((n_full_dry, sum(LLAMA3_STAR_GROUP_DIMS))).astype(np.float32) * 1.4
        x_l3_v_dry = rng.standard_normal((n_full_dry, sum(LLAMA3_STAR_GROUP_DIMS))).astype(np.float32) * 0.8

        z_anc_k_dry, z_anc_v_dry = _encode_flat_kv_to_hub_batched(
            frozen_e4b_bf16, x_e4b_k_dry, x_e4b_v_dry, device=torch.device("cpu")
        )
        assert z_anc_k_dry.shape == (HUB_NUM_BANDS, n_full_dry, BAND_DIM)

        ridge_k_dry = fit_star_spoke_to_frozen_hub(
            z_anc_k_dry,
            x_l3_k_dry,
            group_dims=LLAMA3_STAR_GROUP_DIMS,
            layer_groups=LLAMA3_STAR_LAYER_GROUPS,
            ridge_reg_z=cfg.ridge_reg_z,
            ridge_reg_x=cfg.ridge_reg_x,
            label="K-dry",
            use_cuda=False,
        )
        ridge_v_dry = fit_star_spoke_to_frozen_hub(
            z_anc_v_dry,
            x_l3_v_dry,
            group_dims=LLAMA3_STAR_GROUP_DIMS,
            layer_groups=LLAMA3_STAR_LAYER_GROUPS,
            ridge_reg_z=cfg.ridge_reg_z,
            ridge_reg_x=cfg.ridge_reg_x,
            label="V-dry",
            use_cuda=False,
        )

        l3_spoke = GroupedBandPLSResidualSpoke(
            family="Llama3",
            model_id=LLAMA3_PRIMARY_MODEL_ID,
            layer_groups=LLAMA3_STAR_LAYER_GROUPS,
            n_kv=LLAMA3_NUM_KV_HEADS,
            d_head=LLAMA3_HEAD_DIM,
            hidden_dim=cfg.llama3_band_hidden_dim,
            fc2_clamp=cfg.fc2_clamp,
            out_scale=cfg.residual_out_scale,
        )
        assert l3_spoke.group_dims == (5120, 5120, 5120, 5120, 6144, 6144)
        l3_spoke.init_from_star_ridge_fit(ridge_k=ridge_k_dry, ridge_v=ridge_v_dry)

        # Verify bounded scale-normalized out_scale formula (v2.4.5 safe_residual_out_scale <= 1.0)
        for b, g_dim in enumerate(LLAMA3_STAR_GROUP_DIMS):
            exp_rk = safe_residual_out_scale(
                ridge_k_dry.bands[b].sigma_L,
                g_dim,
                base_out_scale=cfg.residual_out_scale,
                max_out_scale=cfg.max_residual_out_scale,
            )
            exp_rv = safe_residual_out_scale(
                ridge_v_dry.bands[b].sigma_L,
                g_dim,
                base_out_scale=cfg.residual_out_scale,
                max_out_scale=cfg.max_residual_out_scale,
            )
            assert math.isclose(float(l3_spoke.read_mlp_k[b].out_scale.item()), exp_rk, rel_tol=1e-4)
            assert math.isclose(float(l3_spoke.read_mlp_v[b].out_scale.item()), exp_rv, rel_tol=1e-4)
            assert math.isclose(float(l3_spoke.write_mlp_k[b].out_scale.item()), 1.0, rel_tol=1e-5)
            assert math.isclose(float(l3_spoke.write_mlp_v[b].out_scale.item()), 1.0, rel_tol=1e-5)

        l3_sha_before_train = compute_spoke_state_sha256(l3_spoke)

        # Build RMS-scaled AdamW optimizing ONLY `l3_spoke`!
        res_params = l3_spoke.residual_parameters()
        base_params = l3_spoke.pls_base_parameters()
        param_groups: list[dict[str, Any]] = [
            {"params": res_params, "lr": cfg.stage1_bf16_lr, "weight_decay": cfg.weight_decay, "group_kind": "residual"},
        ]
        for p in base_params:
            w_rms = max(float(p.detach().float().pow(2).mean().sqrt().item()), 1e-4)
            param_groups.append(
                {
                    "params": [p],
                    "lr": cfg.pls_base_rel_lr_bf16 * w_rms,
                    "weight_decay": 0.0,
                    "group_kind": "pls_base",
                    "w_rms": w_rms,
                }
            )
        opt = torch.optim.AdamW(param_groups)
        all_trainable = res_params + base_params

        # Run 2 BF16 steps (against frozen_e4b_bf16) + 2 3-bit QAT steps (against frozen_e4b_qat3bit)
        l_a, l_b, seam_len, t_suf = 9, 11, 4, 5
        e_pre_cut = {li: (torch.randn(l_a, 2, 512), torch.randn(l_a, 2, 512)) for li in E4B_GLOBAL_LAYERS}
        l3_pre_cut = {li: (torch.randn(l_b, 8, 128), torch.randn(l_b, 8, 128)) for li in LLAMA3_LAYERS}
        q_l3_syn = torch.randn(t_suf, 32, 128)
        k_seam_l3 = torch.randn(seam_len, 8, 128)
        v_seam_l3 = torch.randn(seam_len, 8, 128)
        w_o_l3 = torch.randn(32, 32 * 128) / math.sqrt(32 * 128)
        q_e4b_syn = torch.randn(t_suf, 8, 512)
        k_seam_e4b = torch.randn(seam_len, 2, 512)
        v_seam_e4b = torch.randn(seam_len, 2, 512)
        w_o_e4b = torch.randn(32, 8 * 512) / math.sqrt(8 * 512)
        w_t = compute_prefix_dependence_weights(torch.rand(t_suf) * 2.0 + 1.0, torch.rand(t_suf) * 0.5)

        dry_step_losses: list[float] = []
        l3_bf16_path = tmp_path / "v244_llama3_star_bf16.pt"
        l3_qat_path = tmp_path / "v244_llama3_star_qat3bit.pt"
        vc_ratio_val = 1.0

        for step in range(1, 5):
            in_qat = step > 2
            active_e4b = frozen_e4b_qat3bit if in_qat else frozen_e4b_bf16
            l3_spoke.train()
            opt.zero_grad(set_to_none=True)

            # Direction 1: Frozen E4B -> Hub -> Llama3
            with torch.no_grad():
                can_e2l = active_e4b.write_to_canonical(e_pre_cut, quantize_3bit_ste=in_qat)
            l3_hat = l3_spoke.read_from_canonical(can_e2l)
            l3_self_hat = l3_spoke.read_from_canonical(l3_spoke.write_to_canonical(l3_pre_cut, quantize_3bit_ste=in_qat))
            wo_l, vc_l, vc_r = _layer_wo_and_vconc_checkpointed(
                q_l3_syn,
                l3_hat[0][0],
                l3_hat[0][1],
                k_seam_l3,
                v_seam_l3,
                q_l3_syn,
                torch.cat([l3_pre_cut[0][0], k_seam_l3], dim=0),
                torch.cat([l3_pre_cut[0][1], v_seam_l3], dim=0),
                w_o_l3,
                w_t,
                1.0 / math.sqrt(128.0),
                l3_self_hat[0][1],
                l3_pre_cut[0][1],
                0,
                l_b,
            )
            vc_ratio_val = float(vc_r.item())
            l_kl_m = compute_weighted_logit_kl_loss(torch.randn(t_suf, 32), torch.randn(t_suf, 32), w_t)
            loss_e2l = wo_l + vc_l + wrong_cartridge_contrastive_kl_margin_loss(l_kl_m, torch.tensor(3.0), margin=0.5)
            (0.5 * loss_e2l).backward()

            # Direction 2: Llama3 -> Hub -> Frozen E4B (grad flows through frozen E4B into l3_spoke.write!)
            can_l2e = l3_spoke.write_to_canonical(l3_pre_cut, quantize_3bit_ste=in_qat)
            e4b_hat = active_e4b.read_from_canonical(can_l2e)
            wo_e = _layer_wo_only_checkpointed(
                q_e4b_syn,
                e4b_hat[5][0],
                e4b_hat[5][1],
                k_seam_e4b,
                v_seam_e4b,
                q_e4b_syn,
                torch.cat([e_pre_cut[5][0], k_seam_e4b], dim=0),
                torch.cat([e_pre_cut[5][1], v_seam_e4b], dim=0),
                w_o_e4b,
                w_t,
                1.0 / math.sqrt(512.0),
            )
            (0.5 * wo_e).backward()

            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            opt.step()
            l3_spoke.clamp_fc2_()
            dry_step_losses.append(round(0.5 * (float(loss_e2l.item()) + float(wo_e.item())), 4))

            if step == 2:
                torch.save(
                    l3_spoke.export_checkpoint(step=2, precision="bf16", anchor_sha256=e4b_bf16_sha_before),
                    l3_bf16_path,
                )

        torch.save(
            l3_spoke.export_checkpoint(step=4, precision="3bit", anchor_sha256=e4b_qat_sha_before),
            l3_qat_path,
        )

        # CRITICAL INVARIANTS: Frozen E4B bit-exact unchanged, Qwen3 untouched, Llama3 DID train!
        e4b_bf16_sha_after = compute_spoke_state_sha256(frozen_e4b_bf16)
        e4b_qat_sha_after = compute_spoke_state_sha256(frozen_e4b_qat3bit)
        assert e4b_bf16_sha_after == e4b_bf16_sha_before, "FROZEN E4B BF16 weights drifted!"
        assert e4b_qat_sha_after == e4b_qat_sha_before, "FROZEN E4B QAT3BIT weights drifted!"
        assert all(p.grad is None and not p.requires_grad for p in frozen_e4b_bf16.parameters())
        assert all(p.grad is None and not p.requires_grad for p in frozen_e4b_qat3bit.parameters())
        assert sha256_file(anchor_dir / ANCHOR_CKPT_FILES["qwen3_bf16"]) == q3_bf16_file_sha_before
        assert sha256_file(anchor_dir / ANCHOR_CKPT_FILES["qwen3_qat3bit"]) == q3_qat_file_sha_before
        l3_sha_after_train = compute_spoke_state_sha256(l3_spoke)
        assert l3_sha_after_train != l3_sha_before_train, "l3_spoke weights failed to update during training!"
        _log(f"[Part B Frozen Hub Verified] E4B BF16 & QAT3BIT SHA-256 bit-exact unchanged across 2 BF16 + 2 QAT steps!")

        # Reload checkpoints and run ZERO-SHOT `Qwen3 -> 3-bit .kvlight -> Llama3` & reverse wire roundtrip!
        l3_qat_loaded = GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(l3_qat_path, map_location="cpu", weights_only=False)
        ).eval()
        q3_qat_loaded = GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(anchor_dir / ANCHOR_CKPT_FILES["qwen3_qat3bit"], map_location="cpu", weights_only=False)
        ).eval()

        q3_syn_kv = {li: (torch.randn(l_a, 8, 128), torch.randn(l_a, 8, 128)) for li in QWEN3_LAYERS}
        l3_syn_kv = {li: (torch.randn(l_b, 8, 128), torch.randn(l_b, 8, 128)) for li in LLAMA3_LAYERS}
        with torch.no_grad():
            # Direction 1: Qwen3-8B -> 3-bit .kvlight -> Llama-3.1-8B
            zk_q, zv_q = q3_qat_loaded.write_to_canonical(q3_syn_kv, quantize_3bit_ste=False)
            hdr_q = KVLightHeader(
                global_band_indices=tuple(range(HUB_NUM_BANDS)),
                num_slots=l_a,
                local_seam_tokens=cfg.seam_tokens,
                pooling_mode="last_subword",
                donor_model_id=QWEN3_MODEL_ID,
                donor_tokenizer_id="qwen3",
            )
            raw_q2l = KVLightPayload.pack_from_float(zk_q.numpy(), zv_q.numpy(), hdr_q).to_bytes()
            uk_q, uv_q = KVLightPayload.from_bytes(raw_q2l).unpack_to_float()
            pkt_q2l = strict_eval.build_strict_wire_packet([(i * 4, (i + 1) * 4) for i in range(l_a)], uk_q, uv_q)
            strict_eval.validate_wire_packet(pkt_q2l)
            l3_from_q3 = l3_qat_loaded.read_from_canonical(
                (torch.from_numpy(pkt_q2l["hub_K"]).float(), torch.from_numpy(pkt_q2l["hub_V"]).float())
            )
            assert len(l3_from_q3) == LLAMA3_NUM_LAYERS
            assert tuple(l3_from_q3[31][0].shape) == (l_a, LLAMA3_NUM_KV_HEADS, LLAMA3_HEAD_DIM)
            assert torch.isfinite(l3_from_q3[31][0]).all() and torch.isfinite(l3_from_q3[31][1]).all()

            # Direction 2: Llama-3.1-8B -> 3-bit .kvlight -> Qwen3-8B
            zk_l, zv_l = l3_qat_loaded.write_to_canonical(l3_syn_kv, quantize_3bit_ste=False)
            hdr_l = KVLightHeader(
                global_band_indices=tuple(range(HUB_NUM_BANDS)),
                num_slots=l_b,
                local_seam_tokens=cfg.seam_tokens,
                pooling_mode="last_subword",
                donor_model_id=LLAMA3_PRIMARY_MODEL_ID,
                donor_tokenizer_id="llama3",
            )
            raw_l2q = KVLightPayload.pack_from_float(zk_l.numpy(), zv_l.numpy(), hdr_l).to_bytes()
            uk_l, uv_l = KVLightPayload.from_bytes(raw_l2q).unpack_to_float()
            pkt_l2q = strict_eval.build_strict_wire_packet([(i * 4, (i + 1) * 4) for i in range(l_b)], uk_l, uv_l)
            strict_eval.validate_wire_packet(pkt_l2q)
            q3_from_l3 = q3_qat_loaded.read_from_canonical(
                (torch.from_numpy(pkt_l2q["hub_K"]).float(), torch.from_numpy(pkt_l2q["hub_V"]).float())
            )
            assert len(q3_from_l3) == QWEN3_NUM_LAYERS
            assert tuple(q3_from_l3[35][0].shape) == (l_b, QWEN3_NUM_KV_HEADS, QWEN3_HEAD_DIM)
            assert torch.isfinite(q3_from_l3[35][0]).all() and torch.isfinite(q3_from_l3[35][1]).all()

        # Latency benchmark + rev5 task counts + grade_v228_phase2 vs both baselines
        lat_tbl = strict_eval.benchmark_context_scaling_latency(
            lengths=(512,),
            num_global_bands=HUB_NUM_BANDS,
            target_layers=LLAMA3_NUM_LAYERS,
            spoke=l3_qat_loaded,
            device=torch.device("cpu"),
        )
        assert len(lat_tbl["rows"]) == 1

        sem_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
        code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=20)
        mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
        assert len(sem_tasks) == 25 and len(code_tasks) == 20 and len(mt_tasks) == 20

        jsonl_p = tmp_path / "v244_dry_flush.jsonl"
        jsonl_p.write_text("", encoding="utf-8")
        sample_rows = []
        for dname in ("Qwen3-8B->Llama-3.1-8B:3bit", "Llama-3.1-8B->Qwen3-8B:3bit"):
            for arm, m_kl, m_em in (("mounted", 0.35, 1.0), ("wrong_cartridge", 2.2, 0.0), ("seam_only", 1.9, 0.0)):
                for i in range(6):
                    sample_rows.append(
                        {
                            "example_id": f"semantic_cf:t{i}",
                            "track": "track_a_semantic_cf",
                            "arm": arm,
                            "direction": dname,
                            "ctx_len": 512,
                            "gpu_sku": "CPU-DRYRUN",
                            "latency_ms": 1.0,
                            "query_text": "q",
                            "expected_answer": "a",
                            "pred_text": "a" if m_em > 0.5 else "b",
                            "metrics": {
                                "strict_em": m_em,
                                "normalized_em": m_em,
                                "attn_out_cos": 0.91 if arm == "mounted" else 0.42,
                                "oracle_cont_kl": m_kl,
                                "oracle_cont_nll": m_kl + 0.5,
                                "neg_full_seq_kl": -m_kl,
                                "neg_nll": -(m_kl + 0.5),
                            },
                        }
                    )
        flush_jsonl_bucket(jsonl_p, sample_rows)
        grade_script = _REPO_ROOT / "scripts" / "grade_v228_phase2.py"
        grade_exits: dict[str, int] = {}
        if grade_script.exists():
            for base_arm in ("wrong_cartridge", "seam_only"):
                g_proc = subprocess.run(
                    [
                        sys.executable,
                        str(grade_script),
                        "--jsonl",
                        str(jsonl_p),
                        "--eval-script",
                        str(_REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"),
                        "--baseline-arm",
                        base_arm,
                    ],
                    cwd=str(_REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert g_proc.returncode == 0, f"grade_v228_phase2({base_arm}) failed:\n{g_proc.stdout}\n{g_proc.stderr}"
                grade_exits[base_arm] = int(g_proc.returncode)

        l3_ckpt_meta = torch.load(l3_qat_path, map_location="cpu", weights_only=False)["param_counts"]

    report = {
        "schema": "kvhawk.v244_star_topology/dry_run",
        "status": "PASS",
        "compute_units": 0.0,
        "eval_rev5_sha256": eval_sha,
        "corpus_tokens": corpus["total_tokens"],
        "hub_num_bands": HUB_NUM_BANDS,
        "hub_dim": HUB_DIM,
        "llama3_star_layer_groups": [list(g) for g in LLAMA3_STAR_LAYER_GROUPS],
        "llama3_star_group_dims": list(LLAMA3_STAR_GROUP_DIMS),
        "llama3_spoke_fp16_mb": l3_ckpt_meta["total_fp16_mb"],
        "frozen_e4b_bf16_sha256_before": e4b_bf16_sha_before,
        "frozen_e4b_bf16_sha256_after": e4b_bf16_sha_after,
        "frozen_e4b_qat3bit_sha256_before": e4b_qat_sha_before,
        "frozen_e4b_qat3bit_sha256_after": e4b_qat_sha_after,
        "frozen_hub_bit_exact_verified": True,
        "zero_shot_star_math_proof": {
            "e4b_to_llama3": ang_e2l_sm,
            "zero_shot_qwen3_to_llama3": ang_q2l_zs,
            "zero_shot_llama3_to_qwen3": ang_l2q_zs,
        },
        "stage1_dry_losses_2bf16_2qat": dry_step_losses,
        "v_err_concentration_ratio": round(vc_ratio_val, 4),
        "wire_roundtrip_bytes": {"qwen3_to_llama3": len(raw_q2l), "llama3_to_qwen3": len(raw_l2q)},
        "task_counts": {
            "semantic_cf": len(sem_tasks),
            "code_qa": len(code_tasks),
            "multiturn": len(mt_tasks),
            "total": len(sem_tasks) + len(code_tasks) + len(mt_tasks),
        },
        "grade_v228_phase2_exits": grade_exits,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "v244_star_dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(
        f"v2.4.4 Star-Topology CPU Dry-Run PASS in {report['elapsed_s']}s | "
        f"Llama3-6band={report['llama3_spoke_fp16_mb']}MB | "
        f"ZS Q3->L3={ang_q2l_zs['angle_deg']:.2f}deg L3->Q3={ang_l2q_zs['angle_deg']:.2f}deg"
    )
    return report


# ---------------------------------------------------------------------------
# 8. Live GPU O(N) Star-Topology Pipeline (Phase 0 + Phase 1 + Zero-Shot Phase 2)
# ---------------------------------------------------------------------------


def _validate_anchor_dir(anchor_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    missing: list[str] = []
    for key, fname in ANCHOR_CKPT_FILES.items():
        p = anchor_dir / fname
        if not p.exists():
            missing.append(str(p))
        paths[key] = p
    if missing:
        raise FileNotFoundError(
            "Missing required frozen v2.4.3b anchor checkpoints in --anchor-dir:\n  " + "\n  ".join(missing)
        )
    return paths


def run_live_v244_star(
    *,
    anchor_dir: Path,
    output_dir: Path,
    cfg: V244StarTrainConfig,
    llama3_model_id: str = LLAMA3_PRIMARY_MODEL_ID,
    skip_prechecks: bool = False,
    resume_from_step500: bool = False,
    eval_only: bool = False,
    resume_dir: Path | None = None,
    eval_e4b_pair: bool = False,
    on_commit: Any | None = None,
) -> dict[str, Any]:
    """Train Spoke #3 (Llama-3.1-8B) onto FROZEN v2.4.3b E4B Hub (Qwen3 NEVER LOADED),
    then unload E4B and run ZERO-SHOT `Qwen3-8B <-> 3-bit .kvlight <-> Llama-3.1-8B` rev5 eval!
    """
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v228 import eval_kvlight_strict as strict_eval
    from benchmarks.v229.train_v229_trickshot import (
        _build_model_loss_banks,
        compute_prefix_dependence_weights,
        load_gemma4_bf16_cpu_ple,
    )

    t_start = time.perf_counter()
    verify_locked_strict_eval_sha()
    if not torch.cuda.is_available():
        raise RuntimeError("Live v2.4.4 run requires CUDA; use --dry-run-cpu on CPU.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    _log(f"Starting KVHawk v2.4.4 O(N) Star-Topology on {gpu_name} | anchor_dir={anchor_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    anchor_paths = _validate_anchor_dir(anchor_dir)
    # Record disk SHA-256 of FROZEN Qwen3 checkpoints BEFORE touching anything (Qwen3 NOT loaded!)
    q3_bf16_file_sha_before = sha256_file(anchor_paths["qwen3_bf16"])
    q3_qat_file_sha_before = sha256_file(anchor_paths["qwen3_qat3bit"])
    _log(
        f"[Zero-Leakage Anchor Audit] Qwen3 NOT loaded during training | "
        f"q3_bf16_sha={q3_bf16_file_sha_before[:16]}... q3_qat_sha={q3_qat_file_sha_before[:16]}..."
    )

    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_pls_spoke_classes()
    l3_bf16_path = output_dir / "v244_llama3_star_bf16.pt"
    l3_qat_path = output_dir / "v244_llama3_star_qat3bit.pt"
    train_summary_path = output_dir / "v244_star_train_summary.json"

    # Load Llama-3.1-8B (used in Phase 0, Phase 1, and Phase 2!)
    l3_model, l3_tok, l3_meta = load_llama3_bf16(
        primary_model_id=llama3_model_id,
        fallback_model_id=LLAMA3_FALLBACK_MODEL_ID,
        device=device,
    )
    resolved_l3_id = str(l3_meta["model_id"])

    precheck_info: dict[str, Any] = {"skipped": bool(skip_prechecks)}
    if not skip_prechecks and not eval_only:
        precheck_info = verify_llama3_prerope_and_native_splice(
            l3_model=l3_model,
            l3_tok=l3_tok,
            device=device,
            seam_tokens=cfg.seam_tokens,
        )

    e4b_pair_report: dict[str, Any] | None = None

    if eval_only:
        src_dir = resume_dir or output_dir
        for src_p, dst_p in (
            (src_dir / "v244_llama3_star_bf16.pt", l3_bf16_path),
            (src_dir / "v244_llama3_star_qat3bit.pt", l3_qat_path),
        ):
            if not src_p.exists():
                raise FileNotFoundError(f"--eval-only requires checkpoint {src_p}")
            if src_p.resolve() != dst_p.resolve():
                shutil.copy2(src_p, dst_p)
        src_sum = src_dir / "v244_star_train_summary.json"
        if src_sum.exists():
            if src_sum.resolve() != train_summary_path.resolve():
                shutil.copy2(src_sum, train_summary_path)
            train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
        else:
            train_summary = {
                "schema": "kvhawk.v244_star_topology/train_v1",
                "gpu_name": gpu_name,
                "eval_only": True,
                "llama3_meta": l3_meta,
            }
            train_summary_path.write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
        _log(f"[Eval-Only] Loaded saved Llama-3.1 star spokes from {src_dir}; skipping E4B training.")
    else:
        # ------------------------------------------------------------------
        # Load FROZEN E4B Model & FROZEN v2.4.3b E4B Spokes (Qwen3 NEVER LOADED!)
        # ------------------------------------------------------------------
        e4b_model, e4b_tok, e4b_adapter, e4b_meta = load_gemma4_bf16_cpu_ple(E4B_MODEL_ID, device)
        _assert_zero_deltanet_layers(e4b_model, E4B_MODEL_ID)
        freed_mm_gib = _offload_e4b_multimodal_to_cpu(e4b_model)
        _log(f"Offloaded unused E4B vision/audio towers to CPU: freed {freed_mm_gib:.3f} GiB VRAM")

        frozen_e4b_bf16 = PLSResidualSpoke.from_checkpoint(
            torch.load(anchor_paths["e4b_bf16"], map_location="cpu", weights_only=False)
        ).to(device)
        frozen_e4b_qat3bit = PLSResidualSpoke.from_checkpoint(
            torch.load(anchor_paths["e4b_qat3bit"], map_location="cpu", weights_only=False)
        ).to(device)
        assert frozen_e4b_bf16.num_bands == HUB_NUM_BANDS and frozen_e4b_bf16.hub_dim == HUB_DIM
        assert frozen_e4b_qat3bit.num_bands == HUB_NUM_BANDS and frozen_e4b_qat3bit.hub_dim == HUB_DIM
        e4b_bf16_sha_before = freeze_spoke(frozen_e4b_bf16)
        e4b_qat_sha_before = freeze_spoke(frozen_e4b_qat3bit)
        _log(
            f"[FROZEN Anchor Locked] e4b_bf16_sha={e4b_bf16_sha_before[:16]}... | "
            f"e4b_qat3bit_sha={e4b_qat_sha_before[:16]}... (0 trainable params)"
        )

        corpus = build_taskblind_continuation_corpus(
            min_tokens=cfg.min_corpus_tokens,
            tokenizer=e4b_tok,
            seed=cfg.seed,
        )
        assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

        e4b_gram, e4b_wo, e4b_scales, _ = _build_model_loss_banks(e4b_model, E4B_GLOBAL_LAYERS)
        l3_gram, l3_wo, l3_scales = _build_llama3_loss_banks(l3_model)
        e4b_wo_f32 = {li: w.detach().float().to(device) for li, w in e4b_wo.items()}

        e4b_tm = b220._get_text_model(e4b_model)
        e4b_tc = e4b_tm.config
        e4b_dtype = next(e4b_tm.parameters()).dtype
        l3_tm = getattr(l3_model, "model", l3_model)
        l3_tc = l3_tm.config
        l3_dtype = next(l3_tm.parameters()).dtype
        bos_id_4b = getattr(e4b_tok, "bos_token_id", None)
        bos_id_l3 = getattr(l3_tok, "bos_token_id", None)
        l3_pad_id = int(getattr(l3_tok, "pad_token_id", None) or getattr(l3_tok, "eos_token_id", None) or 0)

        rng = np.random.default_rng(cfg.seed)
        chunks = corpus["chunks"]
        perm = rng.permutation(len(chunks))
        val_chunk_set: set[int] = set()
        gauge_bank: dict[str, torch.Tensor] | None = None
        gauge_bank_path = output_dir / "v244_gauge_bank.pt"

        # ------------------------------------------------------------------
        # Phase 0: Closed-Form Ridge Fit onto FROZEN Hub Coordinates `Z_anchor`
        # ------------------------------------------------------------------
        if resume_from_step500:
            src_dir = resume_dir or output_dir
            src_l3 = src_dir / "v244_llama3_star_bf16.pt"
            src_init = src_dir / "v244_star_ridge_init.pt"
            if not src_l3.exists():
                raise FileNotFoundError(f"--resume-from-step500 requires {src_l3}")
            _log(f"[Resume Step 500] Loading {src_l3} (skipping Phase 0 & BF16 steps 1..{cfg.stage1_bf16_steps})...")
            l3_spoke = GroupedBandPLSResidualSpoke.from_checkpoint(
                torch.load(src_l3, map_location="cpu", weights_only=False)
            ).to(device)
            if src_l3.resolve() != l3_bf16_path.resolve():
                shutil.copy2(src_l3, l3_bf16_path)
            phase0_e2l: dict[str, Any] = {"resumed_from_step500": True}
            phase0_l2e: dict[str, Any] = {"resumed_from_step500": True}
            if src_init.exists():
                init_meta = torch.load(src_init, map_location="cpu", weights_only=False)
                phase0_e2l = init_meta.get("phase0_e2l", phase0_e2l)
                phase0_l2e = init_meta.get("phase0_l2e", phase0_l2e)
                del init_meta
            src_gbank = src_dir / "v244_gauge_bank.pt"
            if cfg.hub_lock and src_gbank.exists():
                gauge_bank = torch.load(src_gbank, map_location="cpu", weights_only=False)
                _log(f"[Resume Step 500] Loaded Phase-0 Star gauge bank: N={int(gauge_bank['e4b_k'].shape[0])}")
            val_chunk_set.update(int(x) for x in perm[: cfg.phase0_val_seqs])
            start_step = cfg.stage1_bf16_steps + 1
            gc.collect()
        else:
            lattice = Utf8SpanLattice(max_chunk_bytes=6)
            n_p0 = cfg.phase0_train_seqs + cfg.phase0_val_seqs
            p0_pending: list[dict[str, Any]] = []
            t_p0 = time.perf_counter()

            for idx_c in perm:
                if len(p0_pending) >= n_p0:
                    break
                raw_txt = chunks[int(idx_c)]["text"]
                e_ids_raw, e_bspans = extract_hf_token_byte_spans(e4b_tok, raw_txt, add_special_tokens=False)
                l_ids_raw, l_bspans = extract_hf_token_byte_spans(l3_tok, raw_txt, add_special_tokens=False)
                if len(e_ids_raw) > cfg.phase0_seq_max_tokens - 1 or len(l_ids_raw) > cfg.phase0_seq_max_tokens - 1:
                    frac = min(
                        (cfg.phase0_seq_max_tokens - 2) / max(1, len(e_ids_raw)),
                        (cfg.phase0_seq_max_tokens - 2) / max(1, len(l_ids_raw)),
                    )
                    raw_txt = raw_txt[: max(128, int(len(raw_txt) * frac))]
                    e_ids_raw, e_bspans = extract_hf_token_byte_spans(e4b_tok, raw_txt, add_special_tokens=False)
                    l_ids_raw, l_bspans = extract_hf_token_byte_spans(l3_tok, raw_txt, add_special_tokens=False)
                if len(e_ids_raw) < 64 or len(l_ids_raw) < 64:
                    continue

                e_in_ids = ([int(bos_id_4b)] + e_ids_raw) if bos_id_4b is not None else e_ids_raw
                e_off = 1 if bos_id_4b is not None else 0
                l_in_ids = ([int(bos_id_l3)] + l_ids_raw) if bos_id_l3 is not None else l_ids_raw
                l_off = 1 if bos_id_l3 is not None else 0
                mapping = lattice.align_byte_spans(raw_txt, e_bspans, l_bspans)
                if mapping.num_spans < 32:
                    continue

                with torch.no_grad():
                    e_t = torch.tensor([e_in_ids], dtype=torch.long, device=device)
                    p4, _ = _extract_e4b_prerope_kv_no_logits(e4b_model, e4b_adapter, E4B_GLOBAL_LAYERS, e_t)
                    e_k_sp = np.concatenate(
                        [
                            Utf8SpanLattice.pool_torch(
                                torch.from_numpy(p4[li][0][e_off:].astype(np.float32)),
                                mapping.donor_span_to_tokens,
                                pooling="last_subword",
                            )
                            .reshape(mapping.num_spans, -1)
                            .cpu()
                            .numpy()
                            for li in E4B_GLOBAL_LAYERS
                        ],
                        axis=-1,
                    ).astype(np.float16)
                    e_v_sp = np.concatenate(
                        [
                            Utf8SpanLattice.pool_torch(
                                torch.from_numpy(p4[li][1][e_off:].astype(np.float32)),
                                mapping.donor_span_to_tokens,
                                pooling="last_subword",
                            )
                            .reshape(mapping.num_spans, -1)
                            .cpu()
                            .numpy()
                            for li in E4B_GLOBAL_LAYERS
                        ],
                        axis=-1,
                    ).astype(np.float16)

                p0_pending.append(
                    {
                        "chunk_idx": int(idx_c),
                        "l_in_ids": l_in_ids,
                        "l_off": l_off,
                        "target_span_to_tokens": mapping.target_span_to_tokens,
                        "e4b_k": e_k_sp,
                        "e4b_v": e_v_sp,
                    }
                )

            p0_pairs: list[dict[str, Any]] = []
            harv_bsz = 8
            for b_start in range(0, len(p0_pending), harv_bsz):
                batch_items = p0_pending[b_start : b_start + harv_bsz]
                l_inp_b, l_mask_b, l_pos_b = _pad_batch_right_full(
                    [it["l_in_ids"] for it in batch_items], l3_pad_id, device, l3_dtype
                )
                with torch.no_grad():
                    l_out = l3_tm(
                        input_ids=l_inp_b,
                        attention_mask=l_mask_b,
                        position_ids=l_pos_b,
                        past_key_values=DynamicCache(config=l3_tc),
                        use_cache=True,
                    )
                    l_c = l_out.past_key_values
                    dummy_h = torch.empty((1, 1, int(l3_tc.hidden_size)), dtype=torch.float32, device=device)
                    cos_b, sin_b = l3_tm.rotary_emb(dummy_h, l_pos_b)
                    for bi, it in enumerate(batch_items):
                        l_total = len(it["l_in_ids"])
                        l_off = int(it["l_off"])
                        s2t = it["target_span_to_tokens"]
                        n_sp = it["e4b_k"].shape[0]
                        cos_i = cos_b[bi, l_off:l_total].float()
                        sin_i = sin_b[bi, l_off:l_total].float()
                        l3_k_parts = []
                        l3_v_parts = []
                        for li in LLAMA3_LAYERS:
                            k_post = l_c.layers[li].keys[bi, :, l_off:l_total, :].float().permute(1, 0, 2)
                            v_val = l_c.layers[li].values[bi, :, l_off:l_total, :].float().permute(1, 0, 2)
                            k_pre = apply_rotary_pos_emb_torch(k_post, cos_i, sin_i, sign=-1.0)
                            l3_k_parts.append(
                                Utf8SpanLattice.pool_torch(k_pre, s2t, pooling="last_subword").reshape(n_sp, -1).cpu().numpy()
                            )
                            l3_v_parts.append(
                                Utf8SpanLattice.pool_torch(v_val, s2t, pooling="last_subword").reshape(n_sp, -1).cpu().numpy()
                            )
                        p0_pairs.append(
                            {
                                "chunk_idx": it["chunk_idx"],
                                "e4b_k": it["e4b_k"],
                                "e4b_v": it["e4b_v"],
                                "l3_k": np.concatenate(l3_k_parts, axis=-1).astype(np.float16),
                                "l3_v": np.concatenate(l3_v_parts, axis=-1).astype(np.float16),
                            }
                        )
                    del l_out, l_c
            del p0_pending

            assert len(p0_pairs) >= cfg.phase0_val_seqs + 32
            tr_p0 = p0_pairs[: -cfg.phase0_val_seqs]
            val_p0 = p0_pairs[-cfg.phase0_val_seqs :]
            for p in val_p0:
                val_chunk_set.add(p["chunk_idx"])

            x_e4b_k_tr = np.concatenate([p["e4b_k"] for p in tr_p0], axis=0)
            x_e4b_v_tr = np.concatenate([p["e4b_v"] for p in tr_p0], axis=0)
            x_l3_k_tr = np.concatenate([p["l3_k"] for p in tr_p0], axis=0)
            x_l3_v_tr = np.concatenate([p["l3_v"] for p in tr_p0], axis=0)

            x_e4b_k_val = np.concatenate([p["e4b_k"] for p in val_p0], axis=0).astype(np.float32)
            x_e4b_v_val = np.concatenate([p["e4b_v"] for p in val_p0], axis=0).astype(np.float32)
            x_l3_k_val = np.concatenate([p["l3_k"] for p in val_p0], axis=0).astype(np.float32)
            x_l3_v_val = np.concatenate([p["l3_v"] for p in val_p0], axis=0).astype(np.float32)
            if x_e4b_k_val.shape[0] > 4096:
                idx_v = np.linspace(0, x_e4b_k_val.shape[0] - 1, 4096, dtype=np.int64)
                x_e4b_k_val = x_e4b_k_val[idx_v]
                x_e4b_v_val = x_e4b_v_val[idx_v]
                x_l3_k_val = x_l3_k_val[idx_v]
                x_l3_v_val = x_l3_v_val[idx_v]
            del p0_pairs, tr_p0, val_p0

            # Subsample before encoding Z_anchor so Z_anchor & X_L share exact strided rows
            n_tr_raw = int(x_e4b_k_tr.shape[0])
            if cfg.phase0_max_rows > 0 and n_tr_raw > cfg.phase0_max_rows:
                idx_sub = np.linspace(0, n_tr_raw - 1, cfg.phase0_max_rows, dtype=np.int64)
                x_e4b_k_tr = x_e4b_k_tr[idx_sub]
                x_e4b_v_tr = x_e4b_v_tr[idx_sub]
                x_l3_k_tr = x_l3_k_tr[idx_sub]
                x_l3_v_tr = x_l3_v_tr[idx_sub]
                _log(f"[Phase 0] Subsampled span-aligned calibration rows {n_tr_raw:,} -> {len(idx_sub):,}")

            _log(
                f"[Phase 0] Computing FROZEN anchor hub coordinates Z_anchor via frozen_e4b_bf16 "
                f"on N={x_e4b_k_tr.shape[0]:,} tokens..."
            )
            if cfg.hub_lock and cfg.gauge_bank_rows > 0:
                n_tr_g = int(x_e4b_k_tr.shape[0])
                n_g = min(int(cfg.gauge_bank_rows), n_tr_g)
                idx_g = np.linspace(0, n_tr_g - 1, n_g, dtype=np.int64)
                e4b_k_g = x_e4b_k_tr[idx_g].astype(np.float32)
                dyn_energy = np.linalg.norm(e4b_k_g - e4b_k_g.mean(axis=0, keepdims=True), axis=-1)
                w_tok_g = compute_token_attention_weights(
                    torch.from_numpy(dyn_energy),
                    uniform_mix=0.35,
                    max_clip=6.0,
                ).float()
                gauge_bank = {
                    "e4b_k": torch.from_numpy(x_e4b_k_tr[idx_g].astype(np.float16)),
                    "e4b_v": torch.from_numpy(x_e4b_v_tr[idx_g].astype(np.float16)),
                    "l3_k": torch.from_numpy(x_l3_k_tr[idx_g].astype(np.float16)),
                    "l3_v": torch.from_numpy(x_l3_v_tr[idx_g].astype(np.float16)),
                    "w_tok": w_tok_g,
                }
                del e4b_k_g, dyn_energy
                torch.save(gauge_bank, gauge_bank_path)
                _log(
                    f"[v2.4.5 Hub-Lock] Cached {n_g:,}-row Star Phase-0 span-aligned gauge bank "
                    f"(w_tok min={float(w_tok_g.min()):.2f} max={float(w_tok_g.max()):.2f})"
                )
            z_anchor_k_tr, z_anchor_v_tr = _encode_flat_kv_to_hub_batched(
                frozen_e4b_bf16, x_e4b_k_tr, x_e4b_v_tr, device=device, batch_size=4096
            )
            del x_e4b_k_tr, x_e4b_v_tr

            _log(
                f"[Phase 0] Fitting 6-Band [5,5,5,5,6,6] Star Ridge onto FROZEN Hub "
                f"(group_dims={LLAMA3_STAR_GROUP_DIMS}, reg_z={cfg.ridge_reg_z}, reg_x={cfg.ridge_reg_x})..."
            )
            ridge_k = fit_star_spoke_to_frozen_hub(
                z_anchor_k_tr,
                x_l3_k_tr,
                group_dims=LLAMA3_STAR_GROUP_DIMS,
                layer_groups=LLAMA3_STAR_LAYER_GROUPS,
                ridge_reg_z=cfg.ridge_reg_z,
                ridge_reg_x=cfg.ridge_reg_x,
                max_rows=0,
                label="K",
            )
            del z_anchor_k_tr, x_l3_k_tr

            ridge_v = fit_star_spoke_to_frozen_hub(
                z_anchor_v_tr,
                x_l3_v_tr,
                group_dims=LLAMA3_STAR_GROUP_DIMS,
                layer_groups=LLAMA3_STAR_LAYER_GROUPS,
                ridge_reg_z=cfg.ridge_reg_z,
                ridge_reg_x=cfg.ridge_reg_x,
                max_rows=0,
                label="V",
            )
            del z_anchor_v_tr, x_l3_v_tr

            l3_spoke = GroupedBandPLSResidualSpoke(
                family="Llama3",
                model_id=resolved_l3_id,
                layer_groups=LLAMA3_STAR_LAYER_GROUPS,
                n_kv=LLAMA3_NUM_KV_HEADS,
                d_head=LLAMA3_HEAD_DIM,
                hidden_dim=cfg.llama3_band_hidden_dim,
                fc2_clamp=cfg.fc2_clamp,
                out_scale=cfg.residual_out_scale,
            ).to(device)
            l3_spoke.init_from_star_ridge_fit(
                ridge_k=ridge_k,
                ridge_v=ridge_v,
                max_out_scale=cfg.max_residual_out_scale,
            )
            _log(
                f"[Scale-Normalized Residual out_scale] L3 read_k[0]={l3_spoke.read_mlp_k[0].out_scale.item():.4f} "
                f"read_k[5]={l3_spoke.read_mlp_k[5].out_scale.item():.4f} | "
                f"read_v[0]={l3_spoke.read_mlp_v[0].out_scale.item():.4f} "
                f"read_v[5]={l3_spoke.read_mlp_v[5].out_scale.item():.4f}"
            )

            # Evaluate held-out Phase 0 cross-family alignment THROUGH the actual initialized spokes!
            l3_spoke.eval()
            z_e_val_k, z_e_val_v = _encode_flat_kv_to_hub_batched(
                frozen_e4b_bf16, x_e4b_k_val, x_e4b_v_val, device=device, batch_size=4096
            )
            k_hat_e2l, v_hat_e2l = _decode_hub_to_flat_kv_batched(
                l3_spoke, z_e_val_k, z_e_val_v, device=device, batch_size=4096
            )
            z_l_val_k, z_l_val_v = _encode_flat_kv_to_hub_batched(
                l3_spoke, x_l3_k_val, x_l3_v_val, device=device, batch_size=4096
            )
            k_hat_l2e, v_hat_l2e = _decode_hub_to_flat_kv_batched(
                frozen_e4b_bf16, z_l_val_k, z_l_val_v, device=device, batch_size=4096
            )

            e4b_gram_cat = np.concatenate([e4b_gram[li].cpu().numpy() for li in E4B_GLOBAL_LAYERS], axis=0)
            l3_gram_cat = np.concatenate([l3_gram[li].cpu().numpy() for li in LLAMA3_LAYERS], axis=0)

            phase0_e2l = evaluate_true_cross_family_angle(
                x_l3_k_val.reshape(-1, LLAMA3_NUM_LAYERS * LLAMA3_NUM_KV_HEADS, LLAMA3_HEAD_DIM),
                k_hat_e2l.reshape(-1, LLAMA3_NUM_LAYERS * LLAMA3_NUM_KV_HEADS, LLAMA3_HEAD_DIM),
                V_B_val=x_l3_v_val.reshape(-1, LLAMA3_NUM_LAYERS * LLAMA3_NUM_KV_HEADS, LLAMA3_HEAD_DIM),
                V_hat_A_to_B_val=v_hat_e2l.reshape(-1, LLAMA3_NUM_LAYERS * LLAMA3_NUM_KV_HEADS, LLAMA3_HEAD_DIM),
                gram_B=l3_gram_cat,
            )
            phase0_l2e = evaluate_true_cross_family_angle(
                x_e4b_k_val.reshape(-1, 8, 512),
                k_hat_l2e.reshape(-1, 8, 512),
                V_B_val=x_e4b_v_val.reshape(-1, 8, 512),
                V_hat_A_to_B_val=v_hat_l2e.reshape(-1, 8, 512),
                gram_B=e4b_gram_cat,
            )
            _log(
                f"[Phase 0 Val Cross-Family (FROZEN Hub)] "
                f"E4B->Llama3 uncentered={phase0_e2l['angle_deg']:.2f}deg (DC_only={phase0_e2l['dc_only_angle_deg']:.2f}deg) "
                f"centered={phase0_e2l['centered_angle_deg']:.2f}deg R2={phase0_e2l['centered_r2_k']:.3f} sig_act={phase0_e2l['sigma_active_cross']:.4f} | "
                f"Llama3->E4B uncentered={phase0_l2e['angle_deg']:.2f}deg (DC_only={phase0_l2e['dc_only_angle_deg']:.2f}deg) "
                f"centered={phase0_l2e['centered_angle_deg']:.2f}deg R2={phase0_l2e['centered_r2_k']:.3f} sig_act={phase0_l2e['sigma_active_cross']:.4f} "
                f"({time.perf_counter() - t_p0:.1f}s)"
            )
            del (
                x_e4b_k_val,
                x_e4b_v_val,
                x_l3_k_val,
                x_l3_v_val,
                z_e_val_k,
                z_e_val_v,
                z_l_val_k,
                z_l_val_v,
                k_hat_e2l,
                v_hat_e2l,
                k_hat_l2e,
                v_hat_l2e,
            )

            ridge_init_path = output_dir / "v244_star_ridge_init.pt"
            torch.save(
                {
                    "schema": "kvhawk.v244_star_ridge_init/v1",
                    "hub_dim": cfg.hub_dim,
                    "num_bands": cfg.num_bands,
                    "llama3_model_id": resolved_l3_id,
                    "layer_groups": [list(g) for g in LLAMA3_STAR_LAYER_GROUPS],
                    "group_dims": list(LLAMA3_STAR_GROUP_DIMS),
                    "frozen_e4b_bf16_sha256": e4b_bf16_sha_before,
                    "ridge_k": ridge_k.to_dict(),
                    "ridge_v": ridge_v.to_dict(),
                    "phase0_e2l": phase0_e2l,
                    "phase0_l2e": phase0_l2e,
                },
                ridge_init_path,
            )
            if on_commit is not None:
                on_commit()
                _log(f"[commit] Persisted Phase 0 star ridge init: {ridge_init_path.name}")
            del ridge_k, ridge_v
            start_step = 1
            gc.collect()

        # ------------------------------------------------------------------
        # Phase 1: Train ONLY `l3_spoke` against FROZEN `e4b_spoke` (Qwen3 NEVER LOADED!)
        # ------------------------------------------------------------------
        train_chunk_indices = [i for i in range(len(chunks)) if i not in val_chunk_set]
        rng.shuffle(train_chunk_indices)
        t_bank = time.perf_counter()
        bank_specs: list[dict[str, Any]] = []
        for ch_idx in train_chunk_indices:
            if len(bank_specs) >= cfg.stage1_bank_size:
                break
            raw_txt = chunks[ch_idx]["text"]
            e_all = e4b_tok.encode(raw_txt, add_special_tokens=False)
            if len(e_all) > cfg.max_seq_tokens:
                raw_txt = raw_txt[: int(len(raw_txt) * (cfg.max_seq_tokens / max(1, len(e_all))))]
            pt, ct = _split_text_at_midpoint(raw_txt)
            ep_raw, e_bs = extract_hf_token_byte_spans(e4b_tok, pt, add_special_tokens=False)
            ec_raw = e4b_tok.encode(ct, add_special_tokens=False)
            lp_raw, l_bs = extract_hf_token_byte_spans(l3_tok, pt, add_special_tokens=False)
            lc_raw = l3_tok.encode(ct, add_special_tokens=False)
            if not (
                len(ep_raw) >= 64
                and len(lp_raw) >= 64
                and len(ec_raw) >= 32
                and len(lc_raw) >= 32
                and (len(ep_raw) + len(ec_raw)) <= cfg.max_seq_tokens
                and (len(lp_raw) + len(lc_raw)) <= cfg.max_seq_tokens
            ):
                continue
            l_seam = min(cfg.seam_tokens, len(lp_raw))
            e_seam = min(cfg.seam_tokens, len(ep_raw))
            e2l_keep = cut_donor_prefix_at_seam_byte(e_bs, int(l_bs[-l_seam][0]))
            l2e_keep = cut_donor_prefix_at_seam_byte(l_bs, int(e_bs[-e_seam][0]))
            e_p_ids = ([int(bos_id_4b)] + ep_raw) if bos_id_4b is not None else ep_raw
            l_p_ids = ([int(bos_id_l3)] + lp_raw) if bos_id_l3 is not None else lp_raw
            bank_specs.append(
                {
                    "e_p_ids": e_p_ids,
                    "e_c_ids": ec_raw,
                    "l_p_ids": l_p_ids,
                    "l_c_ids": lc_raw,
                    "e_seam": e_seam,
                    "l_seam": l_seam,
                    "e2l_keep": e2l_keep,
                    "l2e_keep": l2e_keep,
                }
            )
        assert len(bank_specs) >= 32, f"Insufficient Stage-1 bank specs: {len(bank_specs)}"
        _log(f"[Stage-1 Bank] Sampled {len(bank_specs)} unaligned sequences (0% Utf8SpanLattice)...")

        # Pre-harvest E4B
        e_hdr_len = 1 if bos_id_4b is not None else 0
        e_o_cap: dict[int, torch.Tensor] = {}
        e_q_cap: dict[int, torch.Tensor] = {}
        e_oh_h = [
            e4b_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: e_o_cap.__setitem__(l_i, o))
            for li in E4B_GLOBAL_LAYERS
        ]
        e_qh_h = [
            e4b_tm.layers[li].self_attn.q_norm.register_forward_hook(
                lambda _m, _i, o, l_i=li: e_q_cap.__setitem__(l_i, o.detach().float())
            )
            for li in E4B_GLOBAL_LAYERS
        ]
        try:
            with torch.no_grad():
                for spec in bank_specs:
                    e_p_ids = spec["e_p_ids"]
                    e_c_ids = spec["e_c_ids"]
                    e_split = len(e_p_ids)
                    e_t_suf = len(e_c_ids) - 1
                    e_seam = spec["e_seam"]
                    e_mount_len = e_hdr_len + len(spec["l2e_keep"]) + e_seam
                    e_full_t = torch.tensor([e_p_ids + e_c_ids], dtype=torch.long, device=device)
                    e_targets = torch.tensor(e_c_ids[1:], dtype=torch.long, device=device)

                    e_nat_out = e4b_model.model(
                        input_ids=e_full_t,
                        past_key_values=DynamicCache(config=e4b_tc),
                        use_cache=True,
                        return_dict=True,
                    )
                    e_last_h = e_nat_out.last_hidden_state[0, e_split : e_split + e_t_suf, :].detach()
                    e_ora_logits = _e4b_logits_from_hidden(e4b_model, e_last_h)
                    e_nll_ora = F.cross_entropy(e_ora_logits, e_targets, reduction="none")

                    dummy_h = torch.empty((1, 1, int(e4b_tc.hidden_size)), dtype=e4b_dtype, device=device)
                    max_pos = max(e_split + len(e_c_ids), e_mount_len + len(e_c_ids))
                    e_all_pos = torch.arange(0, max_pos, dtype=torch.long, device=device).unsqueeze(0)
                    cos_all, sin_all = e4b_tm.rotary_emb(dummy_h, e_all_pos, "full_attention")
                    e_cos_p = cos_all[0, e_hdr_len:e_split].detach().float()
                    e_sin_p = sin_all[0, e_hdr_len:e_split].detach().float()
                    e_cos_body = cos_all[0, e_hdr_len : e_hdr_len + len(spec["l2e_keep"])].detach().float()
                    e_sin_body = sin_all[0, e_hdr_len : e_hdr_len + len(spec["l2e_keep"])].detach().float()
                    e_cos_suf_nat = cos_all[0, e_split : e_split + e_t_suf].detach().float()
                    e_sin_suf_nat = sin_all[0, e_split : e_split + e_t_suf].detach().float()
                    e_cos_suf_hat = cos_all[0, e_mount_len : e_mount_len + e_t_suf].detach().float()
                    e_sin_suf_hat = sin_all[0, e_mount_len : e_mount_len + e_t_suf].detach().float()

                    e_o_ora = {
                        li: e_o_cap[li][0, e_split : e_split + e_t_suf, :].detach().to(torch.float16).cpu()
                        for li in E4B_GLOBAL_LAYERS
                    }
                    e_q_suf_nat: dict[int, torch.Tensor] = {}
                    e_q_suf_hat: dict[int, torch.Tensor] = {}
                    e_pre_hdr: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    e_pre_body: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    e_nat_post: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

                    for li in E4B_GLOBAL_LAYERS:
                        qt = e_q_cap[li][0]
                        if qt.shape[0] != len(e_p_ids) + len(e_c_ids):
                            qt = qt.permute(1, 0, 2)
                        q_pre_suf = qt[e_split : e_split + e_t_suf]
                        e_q_suf_nat[li] = apply_rotary_pos_emb_torch(q_pre_suf, e_cos_suf_nat, e_sin_suf_nat).to(torch.float16).cpu()
                        e_q_suf_hat[li] = apply_rotary_pos_emb_torch(q_pre_suf, e_cos_suf_hat, e_sin_suf_hat).to(torch.float16).cpu()
                        lc = e_nat_out.past_key_values.layers[li]
                        e_pre_hdr[li] = (lc.keys[:, :, :e_hdr_len, :].detach().cpu(), lc.values[:, :, :e_hdr_len, :].detach().cpu())
                        k_post_b = lc.keys[0, :, e_hdr_len:e_split, :].detach().permute(1, 0, 2).float()
                        v_pre_b = lc.values[0, :, e_hdr_len:e_split, :].detach().permute(1, 0, 2).float()
                        k_pre_b = apply_rotary_pos_emb_torch(k_post_b, e_cos_p, e_sin_p, sign=-1.0)
                        e_pre_body[li] = (k_pre_b.to(torch.float16).cpu(), v_pre_b.to(torch.float16).cpu())
                        e_nat_post[li] = (
                            lc.keys[0, :, :e_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                            lc.values[0, :, :e_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                        )
                    del e_nat_out, e_ora_logits

                    e_clean_ids = ([int(bos_id_4b)] + e_c_ids) if bos_id_4b is not None else e_c_ids
                    e_clean_off = 1 if bos_id_4b is not None else 0
                    e_clean_out = e4b_model.model(
                        input_ids=torch.tensor([e_clean_ids], dtype=torch.long, device=device), use_cache=False
                    )
                    e_clean_logits = _e4b_logits_from_hidden(
                        e4b_model, e_clean_out.last_hidden_state[0, e_clean_off : e_clean_off + e_t_suf, :]
                    )
                    e_nll_clean = F.cross_entropy(e_clean_logits, e_targets, reduction="none")
                    e_w_t = compute_prefix_dependence_weights(
                        e_nll_clean, e_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                    ).cpu()
                    e_pct_gt1 = float(((e_nll_clean - e_nll_ora) > 1.0).float().mean().item() * 100.0)
                    e_seam_pos_start = e_hdr_len + len(spec["l2e_keep"])
                    e_seam_out = e4b_model.model(
                        input_ids=torch.tensor([e_p_ids[-e_seam:]], dtype=torch.long, device=device),
                        position_ids=torch.arange(e_seam_pos_start, e_seam_pos_start + e_seam, dtype=torch.long, device=device).unsqueeze(0),
                        past_key_values=DynamicCache(config=e4b_tc),
                        use_cache=True,
                    )
                    e_seam_cpu = _move_cache_tensors(e_seam_out.past_key_values, torch.device("cpu"), clone=False)
                    del e_clean_out, e_clean_logits, e_seam_out

                    spec.update(
                        {
                            "e_split": e_split,
                            "e_t_suf": e_t_suf,
                            "e_mount_len": e_mount_len,
                            "e_last_hidden": e_last_h.to(e4b_dtype).cpu(),
                            "e_cos_body": e_cos_body.to(torch.float16).cpu(),
                            "e_sin_body": e_sin_body.to(torch.float16).cpu(),
                            "e_o_ora": e_o_ora,
                            "e_q_suf_nat": e_q_suf_nat,
                            "e_q_suf_hat": e_q_suf_hat,
                            "e_pre_hdr": e_pre_hdr,
                            "e_pre_body": e_pre_body,
                            "e_nat_post": e_nat_post,
                            "e_w_t": e_w_t,
                            "e_pct_gt1": e_pct_gt1,
                            "e_seam_cache": e_seam_cpu,
                        }
                    )
        finally:
            for h in e_oh_h + e_qh_h:
                h.remove()

        # Pre-harvest Llama-3.1-8B (B=8 batched, hook self_attn.q_proj — no q_norm!)
        l_hdr_len = 1 if bos_id_l3 is not None else 0
        l_o_cap: dict[int, torch.Tensor] = {}
        l_q_cap: dict[int, torch.Tensor] = {}
        l_oh_pre = [
            l3_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: l_o_cap.__setitem__(l_i, o))
            for li in LLAMA3_LAYERS
        ]
        l_qh_pre = [
            l3_tm.layers[li].self_attn.q_proj.register_forward_hook(
                lambda _m, _i, o, l_i=li: l_q_cap.__setitem__(l_i, o.detach())
            )
            for li in LLAMA3_LAYERS
        ]

        bank_bsz = 8
        try:
            with torch.no_grad():
                for b_start in range(0, len(bank_specs), bank_bsz):
                    batch_specs = bank_specs[b_start : b_start + bank_bsz]
                    l_o_cap.clear()
                    l_q_cap.clear()
                    inp_b, mask_b, pos_b = _pad_batch_right_full(
                        [s["l_p_ids"] + s["l_c_ids"] for s in batch_specs], l3_pad_id, device, l3_dtype
                    )
                    l_nat_b = l3_tm(
                        input_ids=inp_b,
                        attention_mask=mask_b,
                        position_ids=pos_b,
                        past_key_values=DynamicCache(config=l3_tc),
                        use_cache=True,
                    )
                    l_nll_ora_list = []
                    dummy_h = torch.empty((1, 1, int(l3_tc.hidden_size)), dtype=torch.float32, device=device)
                    l_cache_obj = l_nat_b.cache if hasattr(l_nat_b, "cache") else l_nat_b.past_key_values
                    for bi, spec in enumerate(batch_specs):
                        l_split = len(spec["l_p_ids"])
                        l_t_suf = len(spec["l_c_ids"]) - 1
                        l_last_h = l_nat_b.last_hidden_state[bi, l_split : l_split + l_t_suf, :].detach()
                        l_ora_logits = l3_model.lm_head(l_last_h).float()
                        l_targets = torch.tensor(spec["l_c_ids"][1:], dtype=torch.long, device=device)
                        l_nll_ora_list.append(F.cross_entropy(l_ora_logits, l_targets, reduction="none"))

                        l_seam_pos_start = l_hdr_len + len(spec["e2l_keep"])
                        l_mount_len = l_seam_pos_start + int(spec["l_seam"])
                        max_pos_l = max(l_split + len(spec["l_c_ids"]), l_mount_len + len(spec["l_c_ids"]))
                        all_pos_l = torch.arange(0, max_pos_l, dtype=torch.long, device=device).unsqueeze(0)
                        cos_l_all, sin_l_all = l3_tm.rotary_emb(dummy_h, all_pos_l)
                        cos_p = cos_l_all[0, l_hdr_len:l_split].float()
                        sin_p = sin_l_all[0, l_hdr_len:l_split].float()

                        spec["l_split"] = l_split
                        spec["l_t_suf"] = l_t_suf
                        spec["l_seam_pos_start"] = l_seam_pos_start
                        spec["l_mount_len"] = l_mount_len
                        spec["l_last_hidden"] = l_last_h.to(l3_dtype).cpu()
                        spec["l_cos_p"] = cos_p.to(torch.float16).cpu()
                        spec["l_sin_p"] = sin_p.to(torch.float16).cpu()
                        spec["l_cos_body"] = cos_l_all[0, l_hdr_len : l_hdr_len + len(spec["e2l_keep"])].to(torch.float16).cpu()
                        spec["l_sin_body"] = sin_l_all[0, l_hdr_len : l_hdr_len + len(spec["e2l_keep"])].to(torch.float16).cpu()
                        spec["l_cos_suf_nat"] = cos_l_all[0, l_split : l_split + l_t_suf].to(torch.float16).cpu()
                        spec["l_sin_suf_nat"] = sin_l_all[0, l_split : l_split + l_t_suf].to(torch.float16).cpu()
                        spec["l_cos_suf_hat"] = cos_l_all[0, l_mount_len : l_mount_len + l_t_suf].to(torch.float16).cpu()
                        spec["l_sin_suf_hat"] = sin_l_all[0, l_mount_len : l_mount_len + l_t_suf].to(torch.float16).cpu()

                        spec["l_o_ora"] = {
                            li: l_o_cap[li][bi, l_split : l_split + l_t_suf, :].detach().to(torch.float16).cpu()
                            for li in LLAMA3_LAYERS
                        }
                        l_pre_suf_d: dict[int, torch.Tensor] = {}
                        l_pre_hdr_d: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                        l_pre_body_d: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                        for li in LLAMA3_LAYERS:
                            qt = l_q_cap[li][bi].reshape(-1, LLAMA3_NUM_Q_HEADS, LLAMA3_HEAD_DIM)
                            l_pre_suf_d[li] = qt[l_split : l_split + l_t_suf].detach().to(torch.float16).cpu()
                            ly = l_cache_obj.layers[li]
                            if l_hdr_len > 0:
                                l_pre_hdr_d[li] = (
                                    ly.keys[bi : bi + 1, :, :l_hdr_len, :].detach().cpu(),
                                    ly.values[bi : bi + 1, :, :l_hdr_len, :].detach().cpu(),
                                )
                            k_post_p = ly.keys[bi, :, l_hdr_len:l_split, :].detach().permute(1, 0, 2).float()
                            v_p = ly.values[bi, :, l_hdr_len:l_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu()
                            k_pre_p = apply_rotary_pos_emb_torch(k_post_p, cos_p, sin_p, sign=-1.0).to(torch.float16).cpu()
                            l_pre_body_d[li] = (k_pre_p, v_p)
                        spec["l_pre_suf"] = l_pre_suf_d
                        spec["l_pre_hdr"] = l_pre_hdr_d
                        spec["l_pre_body"] = l_pre_body_d
                        del l_ora_logits, l_targets
                    del l_nat_b, l_cache_obj

                    l_clean_seqs = [
                        ([int(bos_id_l3)] + s["l_c_ids"]) if bos_id_l3 is not None else s["l_c_ids"] for s in batch_specs
                    ]
                    c_inp_b, c_mask_b, c_pos_b = _pad_batch_right_full(l_clean_seqs, l3_pad_id, device, l3_dtype)
                    l_clean_b = l3_tm(
                        input_ids=c_inp_b,
                        attention_mask=c_mask_b,
                        position_ids=c_pos_b,
                        use_cache=False,
                    )
                    l_clean_off = 1 if bos_id_l3 is not None else 0
                    for bi, spec in enumerate(batch_specs):
                        l_t_suf = spec["l_t_suf"]
                        c_h = l_clean_b.last_hidden_state[bi, l_clean_off : l_clean_off + l_t_suf, :].detach()
                        l_clean_logits = l3_model.lm_head(c_h).float()
                        l_targets = torch.tensor(spec["l_c_ids"][1:], dtype=torch.long, device=device)
                        l_nll_clean = F.cross_entropy(l_clean_logits, l_targets, reduction="none")
                        l_nll_ora = l_nll_ora_list[bi]
                        spec["l_w_t"] = compute_prefix_dependence_weights(
                            l_nll_clean, l_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                        ).cpu()
                        spec["l_pct_gt1"] = float(((l_nll_clean - l_nll_ora) > 1.0).float().mean().item() * 100.0)
                        del l_clean_logits, l_targets
                    del l_clean_b, l_nll_ora_list

                    for spec in batch_specs:
                        s_len = spec["l_seam"]
                        s_start = spec["l_seam_pos_start"]
                        s_out = l3_tm(
                            input_ids=torch.tensor([spec["l_p_ids"][-s_len:]], dtype=torch.long, device=device),
                            position_ids=torch.arange(s_start, s_start + s_len, dtype=torch.long, device=device).unsqueeze(0),
                            past_key_values=DynamicCache(config=l3_tc),
                            use_cache=True,
                        )
                        spec["l_seam_cache"] = _move_cache_tensors(s_out.past_key_values, torch.device("cpu"), clone=False)
                        del s_out
        finally:
            for h in l_oh_pre + l_qh_pre:
                h.remove()
        gc.collect()
        torch.cuda.empty_cache()
        _log(f"[Stage-1 Bank Ready] {len(bank_specs)} unaligned teacher items in {time.perf_counter() - t_bank:.1f}s")

        # Optimizer over ONLY `l3_spoke` parameters (exact per-matrix RMS-scaled AdamW on `pls_base`)
        res_params = l3_spoke.residual_parameters()
        base_params = l3_spoke.pls_base_parameters()
        param_groups: list[dict[str, Any]] = [
            {"params": res_params, "lr": cfg.stage1_bf16_lr, "weight_decay": cfg.weight_decay, "group_kind": "residual"},
        ]
        base_w_rms_vals: list[float] = []
        for p in base_params:
            w_rms = max(float(p.detach().float().pow(2).mean().sqrt().item()), 1e-4)
            base_w_rms_vals.append(w_rms)
            param_groups.append(
                {
                    "params": [p],
                    "lr": cfg.pls_base_rel_lr_bf16 * w_rms,
                    "weight_decay": 0.0,
                    "group_kind": "pls_base",
                    "w_rms": w_rms,
                }
            )
        opt1 = torch.optim.AdamW(param_groups)
        all_trainable = res_params + base_params
        _log(
            f"[Scale-Normalized PLS AdamW (Llama-3.1 ONLY)] {len(base_params)} PLS matrices | "
            f"w_rms min={min(base_w_rms_vals):.5f} max={max(base_w_rms_vals):.5f} | "
            f"rel_lr_bf16={cfg.pls_base_rel_lr_bf16:.2e} rel_lr_qat={cfg.pls_base_rel_lr_qat:.2e}"
        )

        # Low-VRAM pinned shadow offload for Llama3 layers[16..31] on <=48GB GPUs (disabled on A100-80GB)
        total_vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        use_l3_shadow_offload = total_vram_bytes < 50 * (1024 ** 3)
        l3_shadow_layers = tuple(range(16, LLAMA3_NUM_LAYERS))
        l3_cpu_shadow: dict[int, dict[str, torch.Tensor]] = {}
        if use_l3_shadow_offload:
            for li in l3_shadow_layers:
                l3_cpu_shadow[li] = {
                    n: p.detach().cpu().pin_memory() for n, p in l3_tm.layers[li].named_parameters()
                }
            _log(f"[Low-VRAM Mode] Activated pinned CPU shadow for Llama3 layers[16..31] ({total_vram_bytes / (1024**3):.1f} GiB)")

        l3_tail_on_gpu = True

        def _offload_l3_tail() -> None:
            nonlocal l3_tail_on_gpu
            if not use_l3_shadow_offload or not l3_tail_on_gpu:
                return
            for li in l3_shadow_layers:
                sh = l3_cpu_shadow[li]
                for n, p in l3_tm.layers[li].named_parameters():
                    p.data = sh[n]
            l3_tail_on_gpu = False
            torch.cuda.empty_cache()

        def _reload_l3_tail() -> None:
            nonlocal l3_tail_on_gpu
            if not use_l3_shadow_offload or l3_tail_on_gpu:
                return
            for li in l3_shadow_layers:
                sh = l3_cpu_shadow[li]
                for n, p in l3_tm.layers[li].named_parameters():
                    p.data = sh[n].to(device=device, non_blocking=True)
            torch.cuda.synchronize(device)
            l3_tail_on_gpu = True

        def _tile_slice_kv(
            kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
            layers: tuple[int, ...],
            target_len: int,
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            out_m: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for li in layers:
                k_src, v_src = kv_map[li]
                n_src = int(k_src.shape[0])
                idx_t = torch.arange(target_len, dtype=torch.long) % max(1, n_src)
                out_m[li] = (k_src[idx_t].float().to(device), v_src[idx_t].float().to(device))
            return out_m

        stage1_total = cfg.stage1_total_steps
        s1_hist: list[dict[str, float]] = []
        pct_gt_1_hist: list[float] = []
        bank_perm = rng.permutation(len(bank_specs))
        bank_cursor = 0
        t_s1 = time.perf_counter()
        e_softcap = e4b_model.config.get_text_config().final_logit_softcapping
        hub_lock_cfg = HubLockConfig(
            max_residual_out_scale=cfg.max_residual_out_scale,
            lambda_gauge_mse=cfg.lambda_gauge_mse,
            lambda_gauge_cos=cfg.lambda_gauge_cos,
            lambda_moment_tether=cfg.lambda_moment_tether,
            lambda_o_cos_boost=cfg.lambda_o_cos,
            read_noise_rel_std_bf16=cfg.read_noise_rel_std_bf16,
            read_noise_rel_std_qat=cfg.read_noise_rel_std_qat,
            read_noise_rank_mix=cfg.read_noise_rank_mix,
            gauge_batch_size=cfg.gauge_batch_size,
        )
        if cfg.hub_lock:
            _log(
                f"[v2.4.5 Hub-Lock Active (Spoke #3)] lambda_o_cos={cfg.lambda_o_cos:.2f} "
                f"gauge_mse={cfg.lambda_gauge_mse:.2f} gauge_cos={cfg.lambda_gauge_cos:.2f} "
                f"moment={cfg.lambda_moment_tether:.2f} read_noise=({cfg.read_noise_rel_std_bf16:.2f}->{cfg.read_noise_rel_std_qat:.2f}) "
                f"max_out_scale={cfg.max_residual_out_scale:.2f} bank_rows={int(gauge_bank['e4b_k'].shape[0]) if gauge_bank is not None else 0}"
            )

        def _flat_batch_to_kv_dict(
            xk_flat: torch.Tensor,
            xv_flat: torch.Tensor,
            layers: tuple[int, ...],
            n_kv: int,
            d_head: int,
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            b_sz = int(xk_flat.shape[0])
            xk_r = xk_flat.float().to(device).reshape(b_sz, len(layers), n_kv, d_head)
            xv_r = xv_flat.float().to(device).reshape(b_sz, len(layers), n_kv, d_head)
            return {li: (xk_r[:, idx], xv_r[:, idx]) for idx, li in enumerate(layers)}

        for step in range(start_step, stage1_total + 1):
            in_qat = step > cfg.stage1_bf16_steps
            active_e4b = frozen_e4b_qat3bit if in_qat else frozen_e4b_bf16
            cur_read_noise = (
                hub_read_noise_schedule(step, cfg.stage1_bf16_steps, cfg.stage1_qat_steps, hub_lock_cfg)
                if cfg.hub_lock
                else 0.0
            )
            if step == cfg.stage1_bf16_steps + 1:
                _log("[Stage-1] Switched FROZEN E4B anchor: v243b_e4b_bf16 -> v243b_e4b_qat3bit (quantize_3bit_ste=True)")

            if not in_qat:
                cur_lr = _cosine_anneal(step, cfg.stage1_bf16_steps, cfg.stage1_bf16_lr, cfg.stage1_bf16_min_lr)
                cur_pls_rel = _cosine_anneal(
                    step, cfg.stage1_bf16_steps, cfg.pls_base_rel_lr_bf16, cfg.pls_base_rel_lr_bf16 * 0.2
                )
            else:
                cur_lr = _cosine_anneal(
                    step - cfg.stage1_bf16_steps, cfg.stage1_qat_steps, cfg.stage1_qat_lr, cfg.stage1_qat_min_lr
                )
                cur_pls_rel = _cosine_anneal(
                    step - cfg.stage1_bf16_steps, cfg.stage1_qat_steps, cfg.pls_base_rel_lr_qat, cfg.pls_base_rel_lr_qat * 0.25
                )
            for pg in opt1.param_groups:
                if pg["group_kind"] == "residual":
                    pg["lr"] = cur_lr
                else:
                    pg["lr"] = cur_pls_rel * pg["w_rms"]

            if bank_cursor >= len(bank_perm):
                bank_perm = rng.permutation(len(bank_specs))
                bank_cursor = 0
            item_idx = int(bank_perm[bank_cursor])
            wrong_idx = (item_idx + 1) % len(bank_specs)
            bank_cursor += 1
            item = bank_specs[item_idx]
            wrong_item = bank_specs[wrong_idx]

            l3_spoke.train()
            opt1.zero_grad(set_to_none=True)

            # --- Direction 1: FROZEN E4B -> Frozen Hub -> Llama-3.1-8B ---
            _reload_l3_tail()
            e2l_keep = item["e2l_keep"]
            l_a = len(e2l_keep)
            l_c_ids = item["l_c_ids"]
            l_t_suf = item["l_t_suf"]
            l_split = item["l_split"]
            l_seam = item["l_seam"]
            l_ns_len = max(1, l_split - l_hdr_len - l_seam)
            l_mount_len = item["l_mount_len"]
            l_w_t = item["l_w_t"].to(device)

            e_pre_cut = {
                li: (item["e_pre_body"][li][0][e2l_keep].float().to(device), item["e_pre_body"][li][1][e2l_keep].float().to(device))
                for li in E4B_GLOBAL_LAYERS
            }
            l_pre_hdr = (
                {
                    li: (k.to(device=device, dtype=l3_dtype), v.to(device=device, dtype=l3_dtype))
                    for li, (k, v) in item["l_pre_hdr"].items()
                }
                if l_hdr_len > 0
                else None
            )
            l_cos_p = item["l_cos_p"].float().to(device)
            l_sin_p = item["l_sin_p"].float().to(device)
            l_cos_b = item["l_cos_body"].float().to(device)
            l_sin_b = item["l_sin_body"].float().to(device)
            l_cos_sn = item["l_cos_suf_nat"].float().to(device)
            l_sin_sn = item["l_sin_suf_nat"].float().to(device)
            l_cos_sh = item["l_cos_suf_hat"].float().to(device)
            l_sin_sh = item["l_sin_suf_hat"].float().to(device)

            with torch.no_grad():
                l_ora_logits = l3_model.lm_head(item["l_last_hidden"].to(device)).float()
                can_e2l = active_e4b.write_to_canonical(e_pre_cut, quantize_3bit_ste=in_qat)
                can_e2l_ref = (can_e2l[0].detach(), can_e2l[1].detach())

            can_e2l_read = inject_hub_read_noise(
                can_e2l,
                rel_std=cur_read_noise,
                rank_mix=hub_lock_cfg.read_noise_rank_mix,
                training=cfg.hub_lock,
            )
            l3_hat = l3_spoke.read_from_canonical(can_e2l_read)
            l3_seam_gpu = _move_cache_tensors(item["l_seam_cache"], device, clone=True)
            l3_mount_cache = _mount_standard_rope_spliced_cache(
                tc=l3_tc,
                layers=LLAMA3_LAYERS,
                seam_cache=l3_seam_gpu,
                transferred_kv=l3_hat,
                hdr_kv=l_pre_hdr,
                cos_body=l_cos_b,
                sin_body=l_sin_b,
                model_dtype=l3_dtype,
                device=device,
            )

            l_o_cap.clear()
            l_oh_m = [
                l3_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: l_o_cap.__setitem__(l_i, o))
                for li in LLAMA3_LAYERS
            ]
            try:
                l_c_t = torch.tensor([l_c_ids], dtype=torch.long, device=device)
                l_pos = torch.arange(l_mount_len, l_mount_len + len(l_c_ids), dtype=torch.long, device=device).unsqueeze(0)
                l_cpos = torch.arange(l_mount_len, l_mount_len + len(l_c_ids), dtype=torch.long, device=device)
                l_sp_out = l3_tm(
                    input_ids=l_c_t,
                    attention_mask=None,
                    position_ids=l_pos,
                    cache_position=l_cpos,
                    past_key_values=l3_mount_cache,
                    use_cache=False,
                )
                l_o_mounted = {li: l_o_cap[li][0, :l_t_suf, :].float() for li in LLAMA3_LAYERS}
            finally:
                for h in l_oh_m:
                    h.remove()

            l_kl_mounted = _chunked_lm_head_weighted_kl(
                l_sp_out.last_hidden_state[0, :l_t_suf, :],
                l3_model.lm_head,
                l_ora_logits,
                l_w_t,
                softcap=None,
            )
            del l_sp_out
            with torch.no_grad():
                e_wrong_cut = _tile_slice_kv(wrong_item["e_pre_body"], E4B_GLOBAL_LAYERS, l_a)
                l3_hat_wrong = l3_spoke.read_from_canonical(
                    active_e4b.write_to_canonical(e_wrong_cut, quantize_3bit_ste=in_qat)
                )
                l_wrong_cache = _mount_standard_rope_spliced_cache(
                    tc=l3_tc,
                    layers=LLAMA3_LAYERS,
                    seam_cache=l3_seam_gpu,
                    transferred_kv=l3_hat_wrong,
                    hdr_kv=l_pre_hdr,
                    cos_body=l_cos_b,
                    sin_body=l_sin_b,
                    model_dtype=l3_dtype,
                    device=device,
                )
                l_wrong_out = l3_tm(
                    input_ids=l_c_t,
                    attention_mask=None,
                    position_ids=l_pos,
                    cache_position=l_cpos,
                    past_key_values=l_wrong_cache,
                    use_cache=False,
                )
                l_kl_wrong = _chunked_lm_head_weighted_kl(
                    l_wrong_out.last_hidden_state[0, :l_t_suf, :],
                    l3_model.lm_head,
                    l_ora_logits,
                    l_w_t,
                    softcap=None,
                )
                del l_wrong_out, l_wrong_cache, l3_hat_wrong, e_wrong_cut

            l_lkl_contrast = wrong_cartridge_contrastive_kl_margin_loss(
                l_kl_mounted,
                l_kl_wrong.detach(),
                margin=cfg.contrastive_margin,
                lambda_margin=cfg.lambda_contrastive_margin,
            )

            l_pre_ns = {
                li: (
                    item["l_pre_body"][li][0][:l_ns_len].float().to(device),
                    item["l_pre_body"][li][1][:l_ns_len].float().to(device),
                )
                for li in LLAMA3_LAYERS
            }
            l3_self_hat = l3_spoke.read_from_canonical(l3_spoke.write_to_canonical(l_pre_ns, quantize_3bit_ste=in_qat))
            l_w_norm = l_w_t.sum().clamp_min(1.0)
            l_wo = torch.zeros((), device=device)
            l_ocos = torch.zeros((), device=device)
            l_vconc = torch.zeros((), device=device)
            l_vratio_acc = 0.0

            for li in LLAMA3_LAYERS:
                kh_p, vh_p = l3_hat[li]
                kp_p = apply_rotary_pos_emb_torch(kh_p, l_cos_b, l_sin_b, sign=+1.0)
                sk = l3_seam_gpu.layers[li].keys.detach()[0].permute(1, 0, 2).float()
                sv = l3_seam_gpu.layers[li].values.detach()[0].permute(1, 0, 2).float()

                k_pre_body = item["l_pre_body"][li][0].float().to(device)
                v_nat_body = item["l_pre_body"][li][1].float().to(device)
                k_nat_body = apply_rotary_pos_emb_torch(k_pre_body, l_cos_p, l_sin_p, sign=+1.0)
                if l_pre_hdr is not None:
                    kh_h_post = l_pre_hdr[li][0][0].permute(1, 0, 2).float()
                    vh_h_post = l_pre_hdr[li][1][0].permute(1, 0, 2).float()
                    k_nat_full = torch.cat([kh_h_post, k_nat_body], dim=0)
                    v_nat_full = torch.cat([vh_h_post, v_nat_body], dim=0)
                else:
                    kh_h_post = vh_h_post = None
                    k_nat_full = k_nat_body
                    v_nat_full = v_nat_body

                q_pre_s = item["l_pre_suf"][li].float().to(device)
                q_suf_nat = apply_rotary_pos_emb_torch(q_pre_s, l_cos_sn, l_sin_sn, sign=+1.0)
                q_suf_hat = apply_rotary_pos_emb_torch(q_pre_s, l_cos_sh, l_sin_sh, sign=+1.0)

                wo_l, vc_l, vc_r = _layer_wo_and_vconc_checkpointed(
                    q_suf_hat,
                    kp_p,
                    vh_p,
                    sk,
                    sv,
                    q_suf_nat,
                    k_nat_full,
                    v_nat_full,
                    l3_wo[li],
                    l_w_t,
                    l3_scales[li],
                    l3_self_hat[li][1],
                    l_pre_ns[li][1],
                    l_hdr_len,
                    l_ns_len,
                    hdr_k=kh_h_post,
                    hdr_v=vh_h_post,
                )
                l_wo = l_wo + wo_l
                l_vconc = l_vconc + vc_l
                l_vratio_acc += float(vc_r.item())
                l_o_ref_li = item["l_o_ora"][li].float().to(device)
                l_ocos = l_ocos + (((1.0 - F.cosine_similarity(l_o_mounted[li], l_o_ref_li, dim=-1)) * l_w_t).sum() / l_w_norm)

            n_lv = float(LLAMA3_NUM_LAYERS)
            loss_e2l = (
                cfg.lambda_logit_kl * l_lkl_contrast
                + cfg.lambda_coupled_wo * (l_wo / n_lv)
                + cfg.lambda_v_conc * (l_vconc / n_lv)
                + cfg.lambda_o_cos * (l_ocos / n_lv)
            )
            (0.5 * loss_e2l).backward()
            loss_e2l_val = float(loss_e2l.item())
            l_kl_m_val = float(l_kl_mounted.item())
            l_kl_w_val = float(l_kl_wrong.item())
            del (
                can_e2l,
                can_e2l_read,
                l3_mount_cache,
                l3_seam_gpu,
                l_o_mounted,
                l_ora_logits,
                l3_hat,
                l3_self_hat,
                l_pre_ns,
                loss_e2l,
                l_lkl_contrast,
                l_kl_mounted,
                l_kl_wrong,
                l_wo,
                l_vconc,
                l_ocos,
            )
            torch.cuda.empty_cache()

            # --- Direction 2: Llama-3.1-8B -> Frozen Hub -> FROZEN E4B ---
            _offload_l3_tail()
            l2e_keep = item["l2e_keep"]
            l_b = len(l2e_keep)
            e_c_ids = item["e_c_ids"]
            e_t_suf = item["e_t_suf"]
            e_seam = item["e_seam"]
            e_mount_len = item["e_mount_len"]
            e_w_t = item["e_w_t"].to(device)

            l_pre_cut = {
                li: (item["l_pre_body"][li][0][l2e_keep].float().to(device), item["l_pre_body"][li][1][l2e_keep].float().to(device))
                for li in LLAMA3_LAYERS
            }
            e_pre_hdr = {
                li: (k.to(device=device, dtype=e4b_dtype), v.to(device=device, dtype=e4b_dtype))
                for li, (k, v) in item["e_pre_hdr"].items()
            }
            e_cos_b = item["e_cos_body"].float().to(device)
            e_sin_b = item["e_sin_body"].float().to(device)
            e_q_nat = {li: q.float().to(device) for li, q in item["e_q_suf_nat"].items()}
            e_q_hat = {li: q.float().to(device) for li, q in item["e_q_suf_hat"].items()}
            e_nat_post = {li: (k.float().to(device), v.float().to(device)) for li, (k, v) in item["e_nat_post"].items()}
            e_o_ora = {li: o.float().to(device) for li, o in item["e_o_ora"].items()}

            with torch.no_grad():
                e_ora_logits = _e4b_logits_from_hidden(e4b_model, item["e_last_hidden"].to(device))

            # Gradients flow through FROZEN `active_e4b.read_from_canonical` back into `l3_spoke.write`!
            can_l2e = l3_spoke.write_to_canonical(l_pre_cut, quantize_3bit_ste=in_qat)
            can_l2e_read = inject_hub_read_noise(
                can_l2e,
                rel_std=cur_read_noise,
                rank_mix=hub_lock_cfg.read_noise_rank_mix,
                training=cfg.hub_lock,
            )
            e4b_hat = active_e4b.read_from_canonical(can_l2e_read)
            e_seam_gpu = _move_cache_tensors(item["e_seam_cache"], device, clone=True)
            e_mount_cache = _mount_e4b_spliced_cache(
                e4b_adapter=e4b_adapter,
                e4b_tc=e4b_tc,
                seam_cache=e_seam_gpu,
                transferred_kv=e4b_hat,
                hdr_kv=e_pre_hdr,
                cos_body=e_cos_b,
                sin_body=e_sin_b,
                model_dtype=e4b_dtype,
                device=device,
            )

            e_o_cap.clear()
            e_oh_m = [
                e4b_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: e_o_cap.__setitem__(l_i, o))
                for li in E4B_GLOBAL_LAYERS
            ]
            try:
                e_c_t = torch.tensor([e_c_ids], dtype=torch.long, device=device)
                e_pos = torch.arange(e_mount_len, e_mount_len + len(e_c_ids), dtype=torch.long, device=device).unsqueeze(0)
                e_cpos = torch.arange(e_mount_len, e_mount_len + len(e_c_ids), dtype=torch.long, device=device)
                e_amask = _make_e4b_hybrid_mask_for_eval(len(e_c_ids), e_mount_len, e_seam, device)
                e_sp_out = e4b_model.model(
                    input_ids=e_c_t,
                    attention_mask=e_amask,
                    position_ids=e_pos,
                    cache_position=e_cpos,
                    past_key_values=e_mount_cache,
                    use_cache=False,
                )
                e_o_mounted = {li: e_o_cap[li][0, :e_t_suf, :].float() for li in E4B_GLOBAL_LAYERS}
            finally:
                for h in e_oh_m:
                    h.remove()
            del e_mount_cache

            e_kl_mounted = _chunked_lm_head_weighted_kl(
                e_sp_out.last_hidden_state[0, :e_t_suf, :],
                e4b_model.lm_head,
                e_ora_logits,
                e_w_t,
                softcap=e_softcap,
            )
            del e_sp_out
            with torch.no_grad():
                l_wrong_cut = _tile_slice_kv(wrong_item["l_pre_body"], LLAMA3_LAYERS, l_b)
                e4b_hat_wrong = active_e4b.read_from_canonical(
                    l3_spoke.write_to_canonical(l_wrong_cut, quantize_3bit_ste=in_qat)
                )
                e_wrong_cache = _mount_e4b_spliced_cache(
                    e4b_adapter=e4b_adapter,
                    e4b_tc=e4b_tc,
                    seam_cache=e_seam_gpu,
                    transferred_kv=e4b_hat_wrong,
                    hdr_kv=e_pre_hdr,
                    cos_body=e_cos_b,
                    sin_body=e_sin_b,
                    model_dtype=e4b_dtype,
                    device=device,
                )
                e_wrong_out = e4b_model.model(
                    input_ids=e_c_t,
                    attention_mask=e_amask,
                    position_ids=e_pos,
                    cache_position=e_cpos,
                    past_key_values=e_wrong_cache,
                    use_cache=False,
                )
                e_kl_wrong = _chunked_lm_head_weighted_kl(
                    e_wrong_out.last_hidden_state[0, :e_t_suf, :],
                    e4b_model.lm_head,
                    e_ora_logits,
                    e_w_t,
                    softcap=e_softcap,
                )
                del e_wrong_out, e_wrong_cache, e4b_hat_wrong, l_wrong_cut, e_ora_logits

            e_lkl_contrast = wrong_cartridge_contrastive_kl_margin_loss(
                e_kl_mounted,
                e_kl_wrong.detach(),
                margin=cfg.contrastive_margin,
                lambda_margin=cfg.lambda_contrastive_margin,
            )

            e_w_norm = e_w_t.sum().clamp_min(1.0)
            e_wo = torch.zeros((), device=device)
            e_ocos = torch.zeros((), device=device)
            for li in E4B_GLOBAL_LAYERS:
                kh, vh = e4b_hat[li]
                kp = apply_rotary_pos_emb_torch(kh, e_cos_b, e_sin_b, sign=+1.0)
                kh_h, vh_h = e_pre_hdr[li]
                sk = e_seam_gpu.layers[li].keys.detach()[0].permute(1, 0, 2).float()
                sv = e_seam_gpu.layers[li].values.detach()[0].permute(1, 0, 2).float()
                kn_full, vn_full = e_nat_post[li]
                wo_l = _layer_wo_only_checkpointed(
                    e_q_hat[li],
                    kp,
                    vh,
                    sk,
                    sv,
                    e_q_nat[li],
                    kn_full,
                    vn_full,
                    e4b_wo_f32[li],
                    e_w_t,
                    e4b_scales[li],
                    hdr_k=kh_h[0].permute(1, 0, 2).float(),
                    hdr_v=vh_h[0].permute(1, 0, 2).float(),
                )
                e_wo = e_wo + wo_l
                e_ocos = e_ocos + (((1.0 - F.cosine_similarity(e_o_mounted[li], e_o_ora[li], dim=-1)) * e_w_t).sum() / e_w_norm)

            n_ev = float(len(E4B_GLOBAL_LAYERS))
            loss_l2e = (
                cfg.lambda_logit_kl * e_lkl_contrast
                + cfg.lambda_coupled_wo * (e_wo / n_ev)
                + cfg.lambda_o_cos * (e_ocos / n_ev)
            )
            g_diag: dict[str, float] = {"gauge_loss": 0.0, "gauge_cos_k": 0.0, "gauge_angle_deg_k": 90.0}
            if cfg.hub_lock:
                loss_moment = compute_unaligned_moment_tether(can_l2e, can_e2l_ref)
                loss_l2e = loss_l2e + hub_lock_cfg.lambda_moment_tether * loss_moment
                if gauge_bank is not None and int(gauge_bank["e4b_k"].shape[0]) > 0:
                    n_gb = int(gauge_bank["e4b_k"].shape[0])
                    g_bsz = min(int(hub_lock_cfg.gauge_batch_size), n_gb)
                    g_idx = torch.from_numpy(rng.choice(n_gb, size=g_bsz, replace=False))
                    g_e4b_kv = _flat_batch_to_kv_dict(
                        gauge_bank["e4b_k"][g_idx],
                        gauge_bank["e4b_v"][g_idx],
                        E4B_GLOBAL_LAYERS,
                        E4B_NUM_KV_HEADS,
                        E4B_HEAD_DIM,
                    )
                    g_l3_kv = _flat_batch_to_kv_dict(
                        gauge_bank["l3_k"][g_idx],
                        gauge_bank["l3_v"][g_idx],
                        LLAMA3_LAYERS,
                        LLAMA3_NUM_KV_HEADS,
                        LLAMA3_HEAD_DIM,
                    )
                    g_w_tok = gauge_bank["w_tok"][g_idx].to(device)
                    with torch.no_grad():
                        can_e_anchor = active_e4b.write_to_canonical(g_e4b_kv, quantize_3bit_ste=in_qat)
                    can_l_align = l3_spoke.write_to_canonical(g_l3_kv, quantize_3bit_ste=in_qat)
                    loss_gauge, g_diag = compute_hub_gauge_lock_loss(
                        can_l_align,
                        can_e_anchor,
                        token_weights=g_w_tok,
                        cfg=hub_lock_cfg,
                    )
                    loss_l2e = loss_l2e + loss_gauge
                    del g_e4b_kv, g_l3_kv, g_w_tok, can_e_anchor, can_l_align, loss_gauge
                del loss_moment
            (0.5 * loss_l2e).backward()
            loss_l2e_val = float(loss_l2e.item())
            e_kl_m_val = float(e_kl_mounted.item())
            e_kl_w_val = float(e_kl_wrong.item())
            del (
                can_e2l_ref,
                can_l2e,
                can_l2e_read,
                e_seam_gpu,
                e_o_mounted,
                e4b_hat,
                loss_l2e,
                e_lkl_contrast,
                e_kl_mounted,
                e_kl_wrong,
                e_wo,
                e_ocos,
            )

            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            opt1.step()
            l3_spoke.clamp_fc2_()

            step_l = 0.5 * (loss_e2l_val + loss_l2e_val)
            step_kl_m = 0.5 * (l_kl_m_val + e_kl_m_val)
            step_kl_w = 0.5 * (l_kl_w_val + e_kl_w_val)
            step_vratio = l_vratio_acc / n_lv
            pct_gt_1_hist.append(0.5 * (item["l_pct_gt1"] + item["e_pct_gt1"]))
            s1_hist.append(
                {
                    "loss": step_l,
                    "e2l_kl_mounted": l_kl_m_val,
                    "e2l_kl_wrong": l_kl_w_val,
                    "l2e_kl_mounted": e_kl_m_val,
                    "l2e_kl_wrong": e_kl_w_val,
                    "kl_mounted": step_kl_m,
                    "kl_wrong": step_kl_w,
                    "v_err_concentration_ratio": step_vratio,
                    "gauge_loss": float(g_diag["gauge_loss"]),
                    "gauge_cos_k": float(g_diag["gauge_cos_k"]),
                    "gauge_angle_deg_k": float(g_diag["gauge_angle_deg_k"]),
                    "read_noise_std": float(cur_read_noise),
                }
            )

            if step == start_step or step % 25 == 0 or step == cfg.stage1_bf16_steps or step == stage1_total:
                tag = "3bit-QAT" if in_qat else "BF16"
                _log(
                    f"[Stage-1] step {step:3d}/{stage1_total} ({tag}) lr={cur_lr:.2e} loss={step_l:.4f} "
                    f"| E2L kl={l_kl_m_val:.3f}/{l_kl_w_val:.3f} | L2E kl={e_kl_m_val:.3f}/{e_kl_w_val:.3f} "
                    f"| v_conc={step_vratio:.4f} | g_ang={g_diag['gauge_angle_deg_k']:.1f}deg rn={cur_read_noise:.3f} "
                    f"({time.perf_counter() - t_s1:.1f}s)"
                )

            if step == cfg.stage1_bf16_steps:
                torch.save(
                    l3_spoke.export_checkpoint(step=step, precision="bf16", anchor_sha256=e4b_bf16_sha_before),
                    l3_bf16_path,
                )
                if on_commit is not None:
                    on_commit()
                _log(f"[Pre-QAT Star Checkpoint Saved] {l3_bf16_path.name}")

        torch.save(
            l3_spoke.export_checkpoint(step=stage1_total, precision="3bit", anchor_sha256=e4b_qat_sha_before),
            l3_qat_path,
        )
        if on_commit is not None:
            on_commit()
        _log(f"[Final 3-bit QAT Star Checkpoint Saved] {l3_qat_path.name}")

        # CRITICAL INVARIANT: Verify FROZEN E4B hub stayed 100% bit-exact unchanged!
        e4b_bf16_sha_after = compute_spoke_state_sha256(frozen_e4b_bf16)
        e4b_qat_sha_after = compute_spoke_state_sha256(frozen_e4b_qat3bit)
        assert e4b_bf16_sha_after == e4b_bf16_sha_before, (
            f"FROZEN E4B BF16 SHA mismatch! before={e4b_bf16_sha_before} after={e4b_bf16_sha_after}"
        )
        assert e4b_qat_sha_after == e4b_qat_sha_before, (
            f"FROZEN E4B QAT3BIT SHA mismatch! before={e4b_qat_sha_before} after={e4b_qat_sha_after}"
        )
        assert sha256_file(anchor_paths["qwen3_bf16"]) == q3_bf16_file_sha_before
        assert sha256_file(anchor_paths["qwen3_qat3bit"]) == q3_qat_file_sha_before
        _log(
            f"[FROZEN HUB PROOF PASSED] e4b_bf16 & e4b_qat3bit bit-exact SHA-256 unchanged! "
            f"Qwen3 NEVER loaded during Phase 0 / Phase 1!"
        )

        _reload_l3_tail()
        l3_cpu_shadow.clear()
        del bank_specs, gauge_bank, opt1, l3_spoke, e4b_wo_f32, l3_wo, e4b_gram, l3_gram, corpus
        gc.collect()
        torch.cuda.empty_cache()

        train_summary = {
            "schema": "kvhawk.v244_star_topology/train_v1",
            "gpu_name": gpu_name,
            "topology": "O(N)_star_frozen_e4b_hub",
            "qwen3_loaded_during_training": False,
            "frozen_e4b_bf16_sha256": e4b_bf16_sha_after,
            "frozen_e4b_qat3bit_sha256": e4b_qat_sha_after,
            "frozen_hub_bit_exact_verified": True,
            "hub_lock": bool(cfg.hub_lock),
            "max_residual_out_scale": float(cfg.max_residual_out_scale),
            "lambda_o_cos": float(cfg.lambda_o_cos),
            "stage1_gauge_cos_k_end": round(float(s1_hist[-1].get("gauge_cos_k", 0.0)), 4),
            "stage1_gauge_angle_deg_k_end": round(float(s1_hist[-1].get("gauge_angle_deg_k", 90.0)), 2),
            "hub_dim": cfg.hub_dim,
            "num_bands": cfg.num_bands,
            "llama3_star_layer_groups": [list(g) for g in LLAMA3_STAR_LAYER_GROUPS],
            "llama3_star_group_dims": list(LLAMA3_STAR_GROUP_DIMS),
            "llama3_precheck": precheck_info,
            "e4b_meta": e4b_meta,
            "llama3_meta": l3_meta,
            "phase0_e2l": phase0_e2l,
            "phase0_l2e": phase0_l2e,
            "stage1_loss_start": round(s1_hist[0]["loss"], 4),
            "stage1_loss_end": round(s1_hist[-1]["loss"], 4),
            "stage1_e2l_kl_end": round(s1_hist[-1]["e2l_kl_mounted"], 4),
            "stage1_l2e_kl_end": round(s1_hist[-1]["l2e_kl_mounted"], 4),
            "stage1_v_conc_ratio_start": round(s1_hist[0]["v_err_concentration_ratio"], 4),
            "stage1_v_conc_ratio_end": round(s1_hist[-1]["v_err_concentration_ratio"], 4),
            "stage1_mean_wt_pct_gt_1": round(float(np.mean(pct_gt_1_hist)), 2),
            "train_elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        train_summary_path.write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
        if on_commit is not None:
            on_commit()

        # Optional spot-check of `E4B <-> Llama-3.1-8B` BEFORE unloading E4B from VRAM!
        if eval_e4b_pair:
            l3_spokes_tmp = {
                "bf16": GroupedBandPLSResidualSpoke.from_checkpoint(
                    torch.load(l3_bf16_path, map_location="cpu", weights_only=False)
                ),
                "3bit": GroupedBandPLSResidualSpoke.from_checkpoint(
                    torch.load(l3_qat_path, map_location="cpu", weights_only=False)
                ),
            }
            e4b_spokes_frozen = {"bf16": frozen_e4b_bf16.cpu(), "3bit": frozen_e4b_qat3bit.cpu()}
            ep_e4b = _ModelEvalEndpoint(
                name="E4B",
                cache_prefix="e4b",
                model_id=E4B_MODEL_ID,
                tok_family="gemma4",
                is_e4b=True,
                layers=E4B_GLOBAL_LAYERS,
                model=e4b_model,
                tok=e4b_tok,
                spokes=e4b_spokes_frozen,
                format_prefix_query=_format_e4b_prefix_query,
                build_turn2_ids=strict_eval._build_multiturn_turn2_ids,
                capture_hdr_kv=_capture_e4b_static_header_kv,
                adapter=e4b_adapter,
            )
            ep_l3_tmp = _ModelEvalEndpoint(
                name="Llama-3.1-8B",
                cache_prefix="llama3",
                model_id=resolved_l3_id,
                tok_family="llama3",
                is_e4b=False,
                layers=LLAMA3_LAYERS,
                model=l3_model,
                tok=l3_tok,
                spokes=l3_spokes_tmp,
                format_prefix_query=_format_llama3_prefix_query,
                build_turn2_ids=_build_llama3_turn2_ids,
                capture_hdr_kv=_capture_llama3_static_header_kv,
            )
            e4b_pair_report = run_strict_pair_eval_rev5(
                endpoint_a=ep_e4b,
                endpoint_b=ep_l3_tmp,
                experiment_name="v2.4.4-star-e4b-llama3-spotcheck",
                num_bands=cfg.num_bands,
                seam_tokens=cfg.seam_tokens,
                output_json=output_dir / "v244_star_e4b_pair_strict_report.json",
                output_md=output_dir / "V244_STAR_E4B_PAIR_STRICT_REPORT.md",
                output_jsonl=output_dir / "v244_star_e4b_pair_strict_examples.jsonl",
                device=device,
                on_commit=on_commit,
            )
            del l3_spokes_tmp, e4b_spokes_frozen, ep_e4b, ep_l3_tmp

        # UNLOAD E4B FROM VRAM BEFORE LOADING QWEN3-8B!
        vram_before_unload = torch.cuda.memory_allocated(device) / (1024.0 ** 3)
        del e4b_model, e4b_tok, e4b_adapter, frozen_e4b_bf16, frozen_e4b_qat3bit
        gc.collect()
        torch.cuda.empty_cache()
        vram_after_unload = torch.cuda.memory_allocated(device) / (1024.0 ** 3)
        _log(
            f"[VRAM Swap] Unloaded E4B from VRAM: {vram_before_unload:.2f} GiB -> {vram_after_unload:.2f} GiB "
            f"(freed {max(0.0, vram_before_unload - vram_after_unload):.2f} GiB)"
        )

    # ------------------------------------------------------------------
    # Phase 2: ZERO-SHOT TRANSITIVE CROSS-LAB EVALUATION (`Qwen3-8B <-> Llama-3.1-8B`)
    # ------------------------------------------------------------------
    assert sha256_file(anchor_paths["qwen3_bf16"]) == q3_bf16_file_sha_before
    assert sha256_file(anchor_paths["qwen3_qat3bit"]) == q3_qat_file_sha_before

    q3_model, q3_tok, q3_meta = load_qwen3_bf16(QWEN3_MODEL_ID, device)
    q3_spokes = {
        "bf16": GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(anchor_paths["qwen3_bf16"], map_location="cpu", weights_only=False)
        ),
        "3bit": GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(anchor_paths["qwen3_qat3bit"], map_location="cpu", weights_only=False)
        ),
    }
    l3_spokes = {
        "bf16": GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(l3_bf16_path, map_location="cpu", weights_only=False)
        ),
        "3bit": GroupedBandPLSResidualSpoke.from_checkpoint(
            torch.load(l3_qat_path, map_location="cpu", weights_only=False)
        ),
    }
    for sp in (*q3_spokes.values(), *l3_spokes.values()):
        freeze_spoke(sp)

    ep_q3 = _ModelEvalEndpoint(
        name="Qwen3-8B",
        cache_prefix="qwen3",
        model_id=QWEN3_MODEL_ID,
        tok_family="qwen3",
        is_e4b=False,
        layers=QWEN3_LAYERS,
        model=q3_model,
        tok=q3_tok,
        spokes=q3_spokes,
        format_prefix_query=_format_qwen3_prefix_query,
        build_turn2_ids=_build_qwen3_turn2_ids,
        capture_hdr_kv=_capture_qwen3_static_header_kv,
    )
    ep_l3 = _ModelEvalEndpoint(
        name="Llama-3.1-8B",
        cache_prefix="llama3",
        model_id=resolved_l3_id,
        tok_family="llama3",
        is_e4b=False,
        layers=LLAMA3_LAYERS,
        model=l3_model,
        tok=l3_tok,
        spokes=l3_spokes,
        format_prefix_query=_format_llama3_prefix_query,
        build_turn2_ids=_build_llama3_turn2_ids,
        capture_hdr_kv=_capture_llama3_static_header_kv,
    )

    _log("=== Phase 2: ZERO-SHOT CROSS-LAB TELEPORT (`Qwen3-8B <-> 3-bit .kvlight <-> Llama-3.1-8B`) ===")
    eval_report = run_strict_pair_eval_rev5(
        endpoint_a=ep_q3,
        endpoint_b=ep_l3,
        experiment_name="v2.4.4-star-topology-zero-shot-qwen3-llama3",
        num_bands=cfg.num_bands,
        seam_tokens=cfg.seam_tokens,
        output_json=output_dir / "v244_star_strict_report.json",
        output_md=output_dir / "V244_STAR_STRICT_REPORT.md",
        output_jsonl=output_dir / "v244_star_strict_examples.jsonl",
        device=device,
        on_commit=on_commit,
    )

    # If `--eval-only` AND `--eval-e4b-pair`, unload Qwen3 and spot-check E4B <-> Llama-3.1 now!
    if eval_only and eval_e4b_pair:
        del q3_model, q3_tok, q3_spokes, ep_q3
        gc.collect()
        torch.cuda.empty_cache()
        e4b_model, e4b_tok, e4b_adapter, _ = load_gemma4_bf16_cpu_ple(E4B_MODEL_ID, device)
        _offload_e4b_multimodal_to_cpu(e4b_model)
        e4b_spokes = {
            "bf16": PLSResidualSpoke.from_checkpoint(torch.load(anchor_paths["e4b_bf16"], map_location="cpu", weights_only=False)),
            "3bit": PLSResidualSpoke.from_checkpoint(torch.load(anchor_paths["e4b_qat3bit"], map_location="cpu", weights_only=False)),
        }
        ep_e4b = _ModelEvalEndpoint(
            name="E4B",
            cache_prefix="e4b",
            model_id=E4B_MODEL_ID,
            tok_family="gemma4",
            is_e4b=True,
            layers=E4B_GLOBAL_LAYERS,
            model=e4b_model,
            tok=e4b_tok,
            spokes=e4b_spokes,
            format_prefix_query=_format_e4b_prefix_query,
            build_turn2_ids=strict_eval._build_multiturn_turn2_ids,
            capture_hdr_kv=_capture_e4b_static_header_kv,
            adapter=e4b_adapter,
        )
        e4b_pair_report = run_strict_pair_eval_rev5(
            endpoint_a=ep_e4b,
            endpoint_b=ep_l3,
            experiment_name="v2.4.4-star-e4b-llama3-spotcheck",
            num_bands=cfg.num_bands,
            seam_tokens=cfg.seam_tokens,
            output_json=output_dir / "v244_star_e4b_pair_strict_report.json",
            output_md=output_dir / "V244_STAR_E4B_PAIR_STRICT_REPORT.md",
            output_jsonl=output_dir / "v244_star_e4b_pair_strict_examples.jsonl",
            device=device,
            on_commit=on_commit,
        )

    if on_commit is not None:
        on_commit()
    _log(
        f"Finished KVHawk v2.4.4 O(N) Star-Topology in {time.perf_counter() - t_start:.1f}s | "
        f"eval_status={eval_report['status']} | qwen3_meta={json.dumps(q3_meta)}"
    )
    out: dict[str, Any] = {"train": train_summary, "eval": eval_report}
    if e4b_pair_report is not None:
        out["eval_e4b_pair"] = e4b_pair_report
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description="KVHawk v2.4.4 O(N) Star-Topology Zero-Shot Cross-Lab Teleport (Qwen3-8B <-> 3-bit .kvlight <-> Llama-3.1-8B)"
    )
    p.add_argument("--dry-run-cpu", "--synthetic-dry-run", dest="dry_run_cpu", action="store_true")
    p.add_argument(
        "--anchor-dir",
        type=Path,
        default=None,
        help="Directory containing frozen v2.4.3b checkpoints: v243b_{e4b,qwen3}_{bf16,qat3bit}.pt",
    )
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/v244_star_run"))
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--llama3-model-id", type=str, default=LLAMA3_PRIMARY_MODEL_ID)
    p.add_argument("--stage1-bank-size", type=int, default=256)
    p.add_argument("--stage1-bf16-steps", type=int, default=500)
    p.add_argument("--stage1-qat-steps", type=int, default=300)
    p.add_argument("--skip-prechecks", action="store_true")
    p.add_argument("--resume-from-step500", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume-dir", type=Path, default=None)
    p.add_argument(
        "--eval-e4b-pair",
        action="store_true",
        help="Also spot-check E4B <-> Llama-3.1-8B on the frozen hub (default focuses on zero-shot Qwen3 <-> Llama-3.1).",
    )
    p.add_argument("--hub-lock", dest="hub_lock", action="store_true", default=True)
    p.add_argument("--no-hub-lock", dest="hub_lock", action="store_false")
    p.add_argument("--lambda-o-cos", type=float, default=1.5)
    p.add_argument("--lambda-gauge", type=float, default=0.5)
    args = p.parse_args()

    if args.dry_run_cpu:
        run_synthetic_dry_run(output_json=args.output_json, output_dir=args.output_dir)
        return

    if args.anchor_dir is None:
        p.error("--anchor-dir is required for live GPU execution (contains frozen v243b_{e4b,qwen3}_{bf16,qat3bit}.pt)")

    cfg = V244StarTrainConfig(
        stage1_bank_size=int(args.stage1_bank_size),
        stage1_bf16_steps=int(args.stage1_bf16_steps),
        stage1_qat_steps=int(args.stage1_qat_steps),
        hub_lock=bool(args.hub_lock),
        lambda_o_cos=float(args.lambda_o_cos),
        lambda_gauge_mse=float(args.lambda_gauge),
        lambda_gauge_cos=float(args.lambda_gauge),
    )
    run_live_v244_star(
        anchor_dir=args.anchor_dir,
        output_dir=args.output_dir,
        cfg=cfg,
        llama3_model_id=str(args.llama3_model_id),
        skip_prechecks=bool(args.skip_prechecks),
        resume_from_step500=bool(args.resume_from_step500),
        eval_only=bool(args.eval_only),
        resume_dir=args.resume_dir,
        eval_e4b_pair=bool(args.eval_e4b_pair),
    )


if __name__ == "__main__":
    main()
