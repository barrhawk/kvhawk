#!/usr/bin/env python3
"""KVHawk v2.4.3b — Pure-Attention Standard-RoPE Cross-Covariance PLS Hub (`SVD(X_A^T X_B)`):
`google/gemma-4-E4B-it` (4 Global RoPE layers `[5, 11, 17, 23]`) <-> `Qwen/Qwen3-8B`
(36 standard GQA RoPE layers `0..35`, `num_kv_heads=8, head_dim=128`, `enable_thinking=False`).

Pure-attention standard-RoPE cross-family isolation (0 DeltaNet, 0 NoPE, 0 Looping):
  - `google/gemma-4-E4B-it`: 4 global p-RoPE layers `(5, 11, 17, 23)` (`H_kv=2, D=512`, `4,096d`)
    + 38 ephemeral SWA layers regenerated via 48-tok local seam.
  - `Qwen/Qwen3-8B`: 36 standard GQA full-attention RoPE layers `(0..35)` (`H_kv=8, D=128`,
    `1,024d/layer`, `36,864d` total), grouped into `6` contiguous 6-layer bands
    (`6 x 6,144d`) projecting into the shared `6-band x 512 = 3,072d` Cross-Covariance PLS Hub
    `SVD(X_A^T X_B)` fit on exact shared UTF-8 byte-end boundaries (0 private modes by construction).

Pipeline:
  - Pre-Training Verification:
      1. `Qwen/Qwen3-8B` Pre-RoPE KV extraction inversion parity (`< 1e-3`).
      2. `Qwen/Qwen3-8B` `native_splice_48` (`[hdr | native_prefix | native_seam_48]`) >= 0.90 NormEM.
  - Phase 0: Fit 6-band Span-Aligned Cross-Covariance PLS Hub on shared UTF-8 byte-end boundaries;
      evaluate ONLY true cross-family transfer `angle(K_Q3, K_hat_{E4B->Q3})`,
      `angle(K_E4B, K_hat_{Q3->E4B})`, and `sigma_active_cross` on held-out val.
  - Phase 1 (Length-Agnostic Unaligned Stage-1, 0% `Utf8SpanLattice`):
      Initialize `PLSResidualSpoke` (E4B) & `GroupedBandPLSResidualSpoke` (Qwen3-8B) from PLS
      matrices + zero-init `fc2`-clamped residual MLPs (`fc2 <= 0.05`).
      `500` BF16 steps (`v243b_e4b_bf16.pt`, `v243b_qwen3_bf16.pt`) + `300` gentle 3-bit STE QAT
      steps (`4e-5 -> 1e-5`, `v243b_e4b_qat3bit.pt`, `v243b_qwen3_qat3bit.pt`).
      Losses: `cont_ids` `logit_kl` + `wrong_cartridge_contrastive_kl_margin_loss` + unpooled
      `coupled_attn_output_wo_loss` + `attention_weighted_v_concentration_loss` (squared target attn).
  - Phase 2: Locked `v2.2.8-eval-rev5` (`3d34f0e0...7e33`, Track A `semantic_cf` `N=25`, Track B
      `code_qa` `kvh_XXXX`, `MultiTurn N=20`, `oracle_cont_kl` / `oracle_cont_nll`), flushing JSONL
      after EVERY `(direction, precision, arm)` bucket + `scripts/grade_v228_phase2.py`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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

E4B_GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23)
QWEN3_NUM_LAYERS = 36
QWEN3_LAYERS: tuple[int, ...] = tuple(range(QWEN3_NUM_LAYERS))
QWEN3_NUM_KV_HEADS = 8
QWEN3_NUM_Q_HEADS = 32
QWEN3_HEAD_DIM = 128

HUB_NUM_BANDS = 6
QWEN3_LAYERS_PER_BAND = QWEN3_NUM_LAYERS // HUB_NUM_BANDS  # 6
QWEN3_LAYER_GROUPS: tuple[tuple[int, ...], ...] = tuple(
    tuple(range(b * QWEN3_LAYERS_PER_BAND, (b + 1) * QWEN3_LAYERS_PER_BAND))
    for b in range(HUB_NUM_BANDS)
)
BAND_DIM = CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM  # 512
HUB_DIM = HUB_NUM_BANDS * BAND_DIM  # 3072

EXPECTED_EVAL_REV5_SHA256 = "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"


def _log(msg: str) -> None:
    print(f"[v243b-pls {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class V243bTrainConfig:
    """Configuration for v2.4.3b E4B <-> Qwen3-8B 6-Band Cross-Covariance PLS Hub."""

    num_bands: int = HUB_NUM_BANDS
    pls_ridge_reg: float = 1e-4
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
    pls_base_lr_mult: float = 0.25
    pls_base_rel_lr_bf16: float = 1.5e-3
    pls_base_rel_lr_qat: float = 4.0e-4
    weight_decay: float = 1e-2

    e4b_residual_hidden_dim: int = 384
    qwen3_band_hidden_dim: int = 160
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

    # v2.4.5 Hub-Locked Star-Topology recipe (fixes Q3 out_scale blowup + 2-hop gauge drift)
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

    seed: int = 2026243

    @property
    def hub_dim(self) -> int:
        return int(self.num_bands) * CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM

    @property
    def stage1_total_steps(self) -> int:
        return int(self.stage1_bf16_steps) + int(self.stage1_qat_steps)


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
    h = hashlib.sha256()
    with eval_file.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"Strict eval SHA mismatch: expected {expected_sha}, got {actual_sha}")
    _log(f"Verified locked v2.2.8-eval-rev5 SHA-256: {actual_sha}")
    return actual_sha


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
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    """Split `apply_chat_template(..., enable_thinking=False)` at sentinel into prefix + query."""
    sentinel = f"__KVHAWK_V243B_{tag}_SPLIT__"
    full_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": prefix_text + sentinel + query_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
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
    return _format_chat_prefix_query(e4b_tok, prefix_text, query_text, tag="E4B")


def _format_qwen3_prefix_query(
    q3_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    return _format_chat_prefix_query(q3_tok, prefix_text, query_text, tag="QWEN3")


def _build_qwen3_turn2_ids(q3_tok: Any, turn2_query: str) -> list[int]:
    """Encode Qwen3 MultiTurn Turn 2 user turn with `enable_thinking=False`."""
    sentinel = "__KVHAWK_V243B_T2_A1__"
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


# ---------------------------------------------------------------------------
# 1. Grouped 6-Band Cross-Covariance PLS Hub Fit (Pure NumPy, ZERO_TORCH_OK)
# ---------------------------------------------------------------------------


@dataclass
class GroupedPLSHubResult:
    """6-band Cross-Covariance PLS Hub (`4,096d E4B <-> 6 x 512d Hub <-> 6 x 6,144d Qwen3`)."""

    num_bands: int
    band_dim: int
    d_a: int
    d_b: int
    n_samples: int
    mu_A: np.ndarray  # (D_A,) float32
    W_A_to_hub: np.ndarray  # (D_A, num_bands * band_dim) float32
    W_hub_to_A: np.ndarray  # (num_bands * band_dim, D_A) float32
    band_hubs: tuple[PLSHubResult, ...]  # length num_bands

    @property
    def hub_dim(self) -> int:
        return int(self.num_bands) * int(self.band_dim)

    def project_A_to_hub(self, X_A: np.ndarray) -> np.ndarray:
        x = np.asarray(X_A, dtype=np.float64).reshape(-1, self.d_a)
        return ((x - self.mu_A.astype(np.float64)[None, :]) @ self.W_A_to_hub.astype(np.float64)).astype(np.float32)

    def project_B_to_hub(self, X_B: np.ndarray) -> np.ndarray:
        x = np.asarray(X_B, dtype=np.float64).reshape(-1, self.d_b)
        parts: list[np.ndarray] = []
        off = 0
        for bh in self.band_hubs:
            parts.append(bh.project_B_to_hub(x[:, off : off + bh.d_b]))
            off += bh.d_b
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def reconstruct_A_to_B(self, X_A: np.ndarray) -> np.ndarray:
        z_a = self.project_A_to_hub(X_A).astype(np.float64)
        parts: list[np.ndarray] = []
        for b, bh in enumerate(self.band_hubs):
            zb = z_a[:, b * self.band_dim : (b + 1) * self.band_dim]
            rec_b = zb @ bh.W_hub_to_B.astype(np.float64) + bh.mu_B.astype(np.float64)[None, :]
            parts.append(rec_b)
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def reconstruct_B_to_A(self, X_B: np.ndarray) -> np.ndarray:
        z_b = self.project_B_to_hub(X_B).astype(np.float64)
        out = z_b @ self.W_hub_to_A.astype(np.float64) + self.mu_A.astype(np.float64)[None, :]
        return out.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_bands": int(self.num_bands),
            "band_dim": int(self.band_dim),
            "d_a": int(self.d_a),
            "d_b": int(self.d_b),
            "n_samples": int(self.n_samples),
            "mu_A": self.mu_A,
            "W_A_to_hub": self.W_A_to_hub,
            "W_hub_to_A": self.W_hub_to_A,
            "band_hubs": [bh.to_dict() for bh in self.band_hubs],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GroupedPLSHubResult":
        return cls(
            num_bands=int(d["num_bands"]),
            band_dim=int(d["band_dim"]),
            d_a=int(d["d_a"]),
            d_b=int(d["d_b"]),
            n_samples=int(d["n_samples"]),
            mu_A=np.asarray(d["mu_A"], dtype=np.float32),
            W_A_to_hub=np.asarray(d["W_A_to_hub"], dtype=np.float32),
            W_hub_to_A=np.asarray(d["W_hub_to_A"], dtype=np.float32),
            band_hubs=tuple(PLSHubResult.from_dict(x) for x in d["band_hubs"]),
        )


def fit_grouped_cross_covariance_pls_hub(
    X_A: np.ndarray,
    X_B: np.ndarray,
    *,
    num_bands: int = HUB_NUM_BANDS,
    band_dim: int = BAND_DIM,
    ridge_reg: float = 1e-4,
    max_rows: int = 24_000,
    label: str = "kv",
    use_cuda: bool | None = None,
) -> GroupedPLSHubResult:
    """Fit a `num_bands`-group Cross-Covariance PLS Hub (`SVD(X_A^T X_{B,b})`), 0 private modes.

    Uses CUDA float32 when available (`< 5s` on H100 across all 6 bands) and falls back to
    pure NumPy `fit_cross_covariance_pls_hub` on CPU (`ZERO_TORCH_OK` on module import).
    """
    n_raw = int(X_A.shape[0])
    if max_rows > 0 and n_raw > int(max_rows):
        idx_sub = np.linspace(0, n_raw - 1, int(max_rows), dtype=np.int64)
        xa_in = np.asarray(X_A[idx_sub])
        xb_in = np.asarray(X_B[idx_sub])
        _log(f"[Phase 0 PLS:{label}] Subsampled calibration rows {n_raw:,} -> {len(idx_sub):,} (strided)")
    else:
        xa_in = np.asarray(X_A)
        xb_in = np.asarray(X_B)

    n = int(xa_in.shape[0])
    d_a = int(xa_in.shape[1])
    d_b = int(xb_in.shape[1])
    if d_b % int(num_bands) != 0:
        raise ValueError(f"d_b={d_b} must be divisible by num_bands={num_bands}")
    b_width = d_b // int(num_bands)

    if use_cuda is None:
        use_cuda = False
        try:
            import torch as _t_mod

            if _t_mod.cuda.is_available():
                major, _minor = _t_mod.cuda.get_device_capability(0)
                use_cuda = int(major) >= 7
        except Exception:
            use_cuda = False

    if use_cuda:
        import torch

        def _inv_sqrt_spd_torch(mat: torch.Tensor, reg: float) -> torch.Tensor:
            sym = 0.5 * (mat + mat.T)
            evals, evecs = torch.linalg.eigh(sym)
            inv_sqrt = torch.rsqrt(torch.clamp(evals, min=0.0) + float(reg))
            return (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T

        dev = torch.device("cuda")
        xa_g = torch.from_numpy(np.ascontiguousarray(xa_in)).to(device=dev, dtype=torch.float32)
        mu_a_g = xa_g.mean(dim=0)
        xa_c = xa_g - mu_a_g.unsqueeze(0)
        sigma_a = max(float(torch.linalg.matrix_norm(xa_c, ord="fro").item() / math.sqrt(float(n))), 1e-8)
        xa_norm = xa_c / sigma_a
        mu_a = mu_a_g.cpu().numpy().astype(np.float32)

        band_hubs: list[PLSHubResult] = []
        z_b_list: list[torch.Tensor] = []
        req_rank = int(band_dim)
        reg_n = float(n) * float(ridge_reg)

        for b in range(int(num_bands)):
            tb0 = time.perf_counter()
            xb_g = torch.from_numpy(
                np.ascontiguousarray(xb_in[:, b * b_width : (b + 1) * b_width])
            ).to(device=dev, dtype=torch.float32)
            mu_b_g = xb_g.mean(dim=0)
            xb_c = xb_g - mu_b_g.unsqueeze(0)
            sigma_b = max(float(torch.linalg.matrix_norm(xb_c, ord="fro").item() / math.sqrt(float(n))), 1e-8)
            xb_norm = xb_c / sigma_b

            c_ab = (xa_norm.T @ xb_norm) / float(n)
            u_all, s_all, vh_all = torch.linalg.svd(c_ab, full_matrices=False)
            k_max = min(req_rank, int(s_all.shape[0]))
            s_top = s_all[:k_max]
            if s_top.numel() > 0 and float(s_top[0].item()) > 1e-10:
                sv_thresh = max(1e-8, 1e-4 * float(s_top[0].item()))
                eff_rank = int((s_top > sv_thresh).sum().item())
            else:
                eff_rank = 0

            w_a_to_hub = torch.zeros((d_a, req_rank), dtype=torch.float32, device=dev)
            w_hub_to_b = torch.zeros((req_rank, b_width), dtype=torch.float32, device=dev)
            w_b_to_hub = torch.zeros((b_width, req_rank), dtype=torch.float32, device=dev)
            w_hub_to_a_b = torch.zeros((req_rank, d_a), dtype=torch.float32, device=dev)

            if eff_rank > 0:
                u_act = u_all[:, :eff_rank]
                v_act = vh_all[:eff_rank, :].T
                s_act = s_top[:eff_rank]

                t_a = xa_norm @ u_act
                t_b = xb_norm @ v_act
                inv_sqrt_a = _inv_sqrt_spd_torch((t_a.T @ t_a) / float(n), float(ridge_reg))
                inv_sqrt_b = _inv_sqrt_spd_torch((t_b.T @ t_b) / float(n), float(ridge_reg))

                p_cca, _, vh_cca = torch.linalg.svd(((t_a @ inv_sqrt_a).T @ (t_b @ inv_sqrt_b)) / float(n), full_matrices=False)
                w_a_act = (u_act / sigma_a) @ (inv_sqrt_a @ p_cca)
                w_b_act = (v_act / sigma_b) @ (inv_sqrt_b @ vh_cca.T)

                z_a = xa_c @ w_a_act
                z_b = xb_c @ w_b_act
                eye_r = torch.eye(eff_rank, dtype=torch.float32, device=dev)
                w_h2b_act = torch.linalg.solve(z_a.T @ z_a + reg_n * eye_r, z_a.T @ xb_c)
                w_h2a_act = torch.linalg.solve(z_b.T @ z_b + reg_n * eye_r, z_b.T @ xa_c)

                w_a_to_hub[:, :eff_rank] = w_a_act
                w_b_to_hub[:, :eff_rank] = w_b_act
                w_hub_to_b[:eff_rank, :] = w_h2b_act
                w_hub_to_a_b[:eff_rank, :] = w_h2a_act
            else:
                u_act = torch.zeros((d_a, 0), dtype=torch.float32, device=dev)
                v_act = torch.zeros((b_width, 0), dtype=torch.float32, device=dev)
                s_act = torch.zeros((0,), dtype=torch.float32, device=dev)
                z_b = torch.zeros((n, 0), dtype=torch.float32, device=dev)

            z_b_full = xb_c @ w_b_to_hub
            z_b_list.append(z_b_full)

            band_hubs.append(
                PLSHubResult(
                    rank=req_rank,
                    effective_rank=eff_rank,
                    d_a=d_a,
                    d_b=b_width,
                    n_samples=n,
                    mu_A=mu_a,
                    mu_B=mu_b_g.cpu().numpy().astype(np.float32),
                    sigma_A=float(sigma_a),
                    sigma_B=float(sigma_b),
                    singular_values=s_act.cpu().numpy().astype(np.float32),
                    U_A=u_act.cpu().numpy().astype(np.float32),
                    V_B=v_act.cpu().numpy().astype(np.float32),
                    W_A_to_hub=w_a_to_hub.cpu().numpy().astype(np.float32),
                    W_hub_to_B=w_hub_to_b.cpu().numpy().astype(np.float32),
                    W_B_to_hub=w_b_to_hub.cpu().numpy().astype(np.float32),
                    W_hub_to_A=w_hub_to_a_b.cpu().numpy().astype(np.float32),
                )
            )
            torch.cuda.synchronize(dev)
            _log(f"[Phase 0 PLS:{label}] Band {b + 1}/{num_bands} fitted on CUDA in {time.perf_counter() - tb0:.2f}s (eff_rank={eff_rank})")

        w_a_to_hub_all = np.concatenate([bh.W_A_to_hub for bh in band_hubs], axis=1).astype(np.float32)
        z_b_all = torch.cat(z_b_list, dim=1)
        h_dim = int(num_bands) * int(band_dim)
        eye_h = torch.eye(h_dim, dtype=torch.float32, device=dev)
        w_hub_to_a = torch.linalg.solve(z_b_all.T @ z_b_all + reg_n * eye_h, z_b_all.T @ xa_c).cpu().numpy().astype(np.float32)
        del xa_g, xa_c, xa_norm, z_b_all, z_b_list
        torch.cuda.empty_cache()

        return GroupedPLSHubResult(
            num_bands=int(num_bands),
            band_dim=int(band_dim),
            d_a=d_a,
            d_b=d_b,
            n_samples=n,
            mu_A=mu_a,
            W_A_to_hub=w_a_to_hub_all,
            W_hub_to_A=w_hub_to_a,
            band_hubs=tuple(band_hubs),
        )

    xa = np.asarray(xa_in, dtype=np.float64)
    xb = np.asarray(xb_in, dtype=np.float64)
    band_hubs_cpu: list[PLSHubResult] = []
    z_b_list_cpu: list[np.ndarray] = []
    for b in range(int(num_bands)):
        tb0 = time.perf_counter()
        xb_slice = xb[:, b * b_width : (b + 1) * b_width]
        bh = fit_cross_covariance_pls_hub(xa, xb_slice, rank=int(band_dim), ridge_reg=float(ridge_reg))
        band_hubs_cpu.append(bh)
        z_b_list_cpu.append(bh.project_B_to_hub(xb_slice).astype(np.float64))
        _log(f"[Phase 0 PLS:{label}] Band {b + 1}/{num_bands} fitted on CPU in {time.perf_counter() - tb0:.2f}s (eff_rank={bh.effective_rank})")

    mu_a = band_hubs_cpu[0].mu_A.astype(np.float32)
    w_a_to_hub = np.concatenate([bh.W_A_to_hub for bh in band_hubs_cpu], axis=1).astype(np.float32)

    z_b_all = np.concatenate(z_b_list_cpu, axis=1)
    xa_c = xa - mu_a.astype(np.float64)[None, :]
    h_dim = int(num_bands) * int(band_dim)
    eye_h = np.eye(h_dim, dtype=np.float64)
    reg_n = float(n) * float(ridge_reg)
    w_hub_to_a = np.linalg.solve(z_b_all.T @ z_b_all + reg_n * eye_h, z_b_all.T @ xa_c).astype(np.float32)

    return GroupedPLSHubResult(
        num_bands=int(num_bands),
        band_dim=int(band_dim),
        d_a=d_a,
        d_b=d_b,
        n_samples=n,
        mu_A=mu_a,
        W_A_to_hub=w_a_to_hub,
        W_hub_to_A=w_hub_to_a,
        band_hubs=tuple(band_hubs_cpu),
    )


# ---------------------------------------------------------------------------
# 2. Lazy-Torch Spokes: `PLSResidualSpoke` (E4B) & `GroupedBandPLSResidualSpoke` (Qwen3)
# ---------------------------------------------------------------------------


def _build_pls_spoke_classes():
    """Construct spoke modules lazily so module import stays `ZERO_TORCH_OK`."""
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
        """Full-hub Cross-Covariance PLS projection + clamped zero-init residual MLP (E4B side)."""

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
        def init_from_grouped_pls_hub(
            self,
            *,
            pls_k: GroupedPLSHubResult,
            pls_v: GroupedPLSHubResult,
            max_out_scale: float = 1.0,
        ) -> None:
            for kv, pls in (("k", pls_k), ("v", pls_v)):
                assert pls.W_A_to_hub.shape == (self.flat_dim, self.hub_dim)
                assert pls.W_hub_to_A.shape == (self.hub_dim, self.flat_dim)
                getattr(self, f"mu_{kv}").copy_(torch.from_numpy(pls.mu_A.astype(np.float32)))
                getattr(self, f"pls_write_{kv}").weight.copy_(torch.from_numpy(pls.W_A_to_hub.T.astype(np.float32)))
                getattr(self, f"pls_read_{kv}").weight.copy_(torch.from_numpy(pls.W_hub_to_A.T.astype(np.float32)))
                # Bounded scale-normalized residual out_scale (v2.4.5): shrinks small-sigma
                # k_norm tensors (E4B K = 0.1068) while capping large-sigma outputs <= max_out_scale.
                sig_a = float(pls.band_hubs[0].sigma_A)
                getattr(self, f"read_mlp_{kv}").out_scale.fill_(
                    safe_residual_out_scale(
                        sig_a,
                        self.flat_dim,
                        base_out_scale=self.out_scale,
                        max_out_scale=max_out_scale,
                    )
                )
                getattr(self, f"write_mlp_{kv}").out_scale.fill_(self.out_scale)
                nn.init.zeros_(getattr(self, f"write_mlp_{kv}").fc2.weight)
                nn.init.zeros_(getattr(self, f"write_mlp_{kv}").fc2.bias)
                nn.init.zeros_(getattr(self, f"read_mlp_{kv}").fc2.weight)
                nn.init.zeros_(getattr(self, f"read_mlp_{kv}").fc2.bias)

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            for kv in ("k", "v"):
                getattr(self, f"write_mlp_{kv}").clamp_fc2_()
                getattr(self, f"read_mlp_{kv}").clamp_fc2_()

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
        """Compact 6-group layer-band PLS spoke (`6 x 6,144d <-> 6 x 512d`, Qwen3-8B side)."""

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
        def init_from_grouped_pls_hub(
            self,
            *,
            pls_k: GroupedPLSHubResult,
            pls_v: GroupedPLSHubResult,
            max_out_scale: float = 1.0,
        ) -> None:
            for kv, pls in (("k", pls_k), ("v", pls_v)):
                assert len(pls.band_hubs) == self.num_bands
                wr_list = getattr(self, f"pls_write_{kv}")
                rd_list = getattr(self, f"pls_read_{kv}")
                wmlp_list = getattr(self, f"write_mlp_{kv}")
                rmlp_list = getattr(self, f"read_mlp_{kv}")
                for b, bh in enumerate(pls.band_hubs):
                    g_dim = self.group_dims[b]
                    assert bh.W_B_to_hub.shape == (g_dim, self.band_dim)
                    assert bh.W_hub_to_B.shape == (self.band_dim, g_dim)
                    getattr(self, f"mu_{kv}_{b}").copy_(torch.from_numpy(bh.mu_B.astype(np.float32)))
                    wr_list[b].weight.copy_(torch.from_numpy(bh.W_B_to_hub.T.astype(np.float32)))
                    rd_list[b].weight.copy_(torch.from_numpy(bh.W_hub_to_B.T.astype(np.float32)))
                    rmlp_list[b].out_scale.fill_(
                        safe_residual_out_scale(
                            float(bh.sigma_B),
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
            sp.load_state_dict(sd, strict=True)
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
                zk_b = self.pls_write_k[b](xck) + self.write_mlp_k[b](xck)
                zv_b = self.pls_write_v[b](xcv) + self.write_mlp_v[b](xcv)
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
                zk_b = zk[b].reshape(s_len, self.band_dim)
                zv_b = zv[b].reshape(s_len, self.band_dim)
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


# ---------------------------------------------------------------------------
# 3. Unpooled Coupled W_O Loss & Checkpointed Per-Layer Helper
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


# ---------------------------------------------------------------------------
# 4. Model Loaders & Helpers (`E4B` + `Qwen/Qwen3-8B`, 0 DeltaNet, 0 NoPE)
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


def _chunked_lm_head_weighted_kl(
    hidden_states: Any,
    lm_head: Any,
    oracle_logits: Any,
    token_weights: Any,
    *,
    softcap: float | None = None,
    chunk_size: int = 32,
) -> Any:
    """Compute exact weighted KL via 32-tok checkpointed `lm_head`, saving ~1.5 GiB on 262K vocab."""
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


def _chunked_weighted_logit_kl_loss(
    student_logits: Any,
    oracle_logits: Any,
    token_weights: Any,
    chunk_size: int = 32,
) -> Any:
    """Exact prefix-dependence weighted KL(p_oracle || p_student), chunked along tokens to cap 262K-vocab VRAM."""
    import torch
    import torch.nn.functional as F

    t_len = int(student_logits.shape[0])
    w = token_weights.detach().float().to(device=student_logits.device)
    w_denom = w.sum().clamp_min(1.0)
    if t_len <= chunk_size:
        log_p_s = F.log_softmax(student_logits.float(), dim=-1)
        log_p_o = F.log_softmax(oracle_logits.detach().float(), dim=-1)
        kl_tok = (log_p_o.exp() * (log_p_o - log_p_s)).sum(dim=-1)
        return (kl_tok * w).sum() / w_denom

    acc = torch.zeros((), dtype=torch.float32, device=student_logits.device)
    for s0 in range(0, t_len, chunk_size):
        s1 = min(t_len, s0 + chunk_size)
        log_p_s = F.log_softmax(student_logits[s0:s1].float(), dim=-1)
        log_p_o = F.log_softmax(oracle_logits[s0:s1].detach().float(), dim=-1)
        kl_tok = (log_p_o.exp() * (log_p_o - log_p_s)).sum(dim=-1)
        acc = acc + (kl_tok * w[s0:s1]).sum()
    return acc / w_denom


def _assert_zero_deltanet_layers(model: Any, model_name: str) -> None:
    cfg = getattr(getattr(model, "model", model), "config", getattr(model, "config", None))
    layer_types = getattr(cfg, "layer_types", None) or []
    deltanet_hits = [
        lt for lt in layer_types if any(tok in str(lt).lower() for tok in ("deltanet", "linear_attention", "gated_delta"))
    ]
    if deltanet_hits:
        raise RuntimeError(f"Expected pure-attention pair (0 DeltaNet layers) for {model_name}, found {deltanet_hits}")


def load_qwen3_bf16(model_id: str, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _log(f"Loading PURE BF16 {model_id} onto {device}...")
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
    assert all(str(lt) == "full_attention" for lt in (getattr(tc, "layer_types", None) or ["full_attention"]))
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


def _build_qwen3_loss_banks(q3_model: Any) -> tuple[dict[int, Any], dict[int, Any], dict[int, float]]:
    import torch

    tm = getattr(q3_model, "model", q3_model)
    tc = tm.config
    n_q = int(tc.num_attention_heads)
    n_kv = int(tc.num_key_value_heads)
    d_head = int(tc.head_dim)
    g_size = n_q // n_kv

    gram_bank: dict[int, torch.Tensor] = {}
    w_o_bank: dict[int, torch.Tensor] = {}
    attn_scales: dict[int, float] = {}

    for li in QWEN3_LAYERS:
        attn = tm.layers[li].self_attn
        w_o = attn.o_proj.weight.detach()
        w_f = w_o.float().cpu()
        d_model = int(w_f.shape[0])
        w_4d = w_f.reshape(d_model, n_kv, g_size, d_head)
        gram = torch.einsum("mgqd,mgqk->gdk", w_4d, w_4d)
        traces = torch.einsum("gdd->g", gram).clamp(min=1e-12)
        gram = gram * (float(d_head) / traces[:, None, None])

        gram_bank[li] = gram
        w_o_bank[li] = w_o  # keep reference to existing BF16 GPU weight (saves 2.3 GB VRAM)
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
) -> tuple[Any, dict[str, Any], Any]:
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
    return inp, {"full_attention": mask}, pos


def _capture_e4b_static_header_kv(
    e4b_model: Any,
    e4b_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    import torch
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    sentinel = "__KVHAWK_HDR__"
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
        out = e4b_model(input_ids=inp, past_key_values=DynamicCache(config=tc), use_cache=True)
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

    sentinel = "__KVHAWK_Q3_HDR__"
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


def _extract_qwen3_prerope_kv_single(
    q3_model: Any,
    input_ids: Any,
) -> tuple[dict[int, tuple[Any, Any]], float]:
    """Extract exact Pre-RoPE K `(S, 8, 128)` & V `(S, 8, 128)` across all 36 Qwen3 layers."""
    import torch
    from transformers.cache_utils import DynamicCache

    tm = getattr(q3_model, "model", q3_model)
    tc = tm.config
    dev = input_ids.device
    s_len = int(input_ids.shape[1])
    dtype = next(tm.parameters()).dtype

    with torch.no_grad():
        out = tm(input_ids=input_ids, past_key_values=DynamicCache(config=tc), use_cache=True)
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=torch.float32, device=dev)
        pos_ids = torch.arange(0, s_len, dtype=torch.long, device=dev).unsqueeze(0)
        cos, sin = tm.rotary_emb(dummy_h, pos_ids)
        cos_f, sin_f = cos[0].float(), sin[0].float()

        prerope: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        max_inv_err = 0.0
        for li in QWEN3_LAYERS:
            ly = out.past_key_values.layers[li]
            k_post = ly.keys[0].detach().permute(1, 0, 2).float()  # (S, 8, 128)
            v_val = ly.values[0].detach().permute(1, 0, 2).float()
            k_pre = apply_rotary_pos_emb_torch(k_post, cos_f, sin_f, sign=-1.0)
            if li in (0, QWEN3_NUM_LAYERS - 1):
                k_re = apply_rotary_pos_emb_torch(k_pre, cos_f, sin_f, sign=+1.0)
                max_inv_err = max(max_inv_err, float((k_re - k_post).abs().max().item()))
            prerope[li] = (k_pre.cpu(), v_val.cpu())
        del out
    return prerope, max_inv_err


def _extract_e4b_prerope_kv_no_logits(
    e4b_model: Any,
    e4b_adapter: Any,
    global_layers: tuple[int, ...],
    input_ids: Any,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float]:
    """Memory-lean Pre-RoPE E4B Global KV extraction bypassing full-sequence `lm_head` logits."""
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


def _mount_qwen3_spliced_cache(
    *,
    q3_tc: Any,
    seam_cache: Any,
    transferred_kv: dict[int, tuple[Any, Any]] | None,
    hdr_kv: dict[int, tuple[Any, Any]] | None,
    cos_body: Any | None,
    sin_body: Any | None,
    model_dtype: Any,
    device: Any,
) -> Any:
    """Build exact `DynamicCache` `[hdr | TargetRoPE(transferred_body) | seam]` across all 36 Qwen3 layers."""
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=q3_tc)
    for li in QWEN3_LAYERS:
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
# 5. Pre-Training Verification Gates on `Qwen/Qwen3-8B`
# ---------------------------------------------------------------------------


def verify_qwen3_prerope_and_native_splice(
    *,
    q3_model: Any,
    q3_tok: Any,
    device: Any,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
) -> dict[str, Any]:
    """Verify Qwen3-8B Pre-RoPE inversion `< 1e-3` and `native_splice_48 >= 0.90` NormEM."""
    import torch
    from transformers.cache_utils import DynamicCache
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    q3_tm = getattr(q3_model, "model", q3_model)
    q3_tc = q3_tm.config
    q3_dtype = next(q3_tm.parameters()).dtype

    # 1. Pre-RoPE KV extraction parity (< 1e-3) + k_norm hook cross-check
    knorm_cap: dict[int, torch.Tensor] = {}
    h0 = q3_tm.layers[0].self_attn.k_norm.register_forward_hook(
        lambda _m, _i, o: knorm_cap.__setitem__(0, o.detach().float())
    )
    h35 = q3_tm.layers[QWEN3_NUM_LAYERS - 1].self_attn.k_norm.register_forward_hook(
        lambda _m, _i, o: knorm_cap.__setitem__(QWEN3_NUM_LAYERS - 1, o.detach().float())
    )
    try:
        sample_ids = q3_tok.encode(
            "<|im_start|>user\nVerify Qwen3-8B Pre-RoPE extraction parity across all 36 GQA layers.<|im_end|>\n",
            add_special_tokens=False,
        )
        inp = torch.tensor([sample_ids], dtype=torch.long, device=device)
        prerope, max_inv_err = _extract_qwen3_prerope_kv_single(q3_model, inp)
        knorm_err = 0.0
        for li in (0, QWEN3_NUM_LAYERS - 1):
            kn_ref = knorm_cap[li][0]  # (S, 8, 128)
            kn_err = float((prerope[li][0].to(device) - kn_ref).abs().max().item())
            knorm_err = max(knorm_err, kn_err)
    finally:
        h0.remove()
        h35.remove()

    assert max_inv_err < 1e-3, f"Qwen3-8B RoPE inversion error {max_inv_err} >= 1e-3!"
    _log(f"[Qwen3 Precheck 1] Pre-RoPE inversion max_err={max_inv_err:.2e} (< 1e-3) | k_norm_diff={knorm_err:.2e}")

    # 2. native_splice_48 ([hdr | native_prefix | native_seam_48]) >= 0.90 NormEM
    _, q3_hdr_kv = _capture_qwen3_static_header_kv(q3_model, q3_tok, device)
    sem_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    precheck_tasks = [("semantic_cf", t) for t in sem_tasks] + [("code_qa", t) for t in code_tasks]

    sem_hits, code_hits = 0, 0
    for fam, task in precheck_tasks:
        p_txt = task["prefix_text"]
        q_txt = task["query_text"]
        exp = task["expected_answer"]
        tp_ids, t_hdr_len, _, tq_ids = _format_qwen3_prefix_query(q3_tok, p_txt, q_txt)
        seam = min(seam_tokens, len(tp_ids) - t_hdr_len)
        n_body = len(tp_ids) - t_hdr_len - seam

        with torch.inference_mode():
            p_in = torch.tensor([tp_ids], dtype=torch.long, device=device)
            p_pre, _ = _extract_qwen3_prerope_kv_single(q3_model, p_in)
            nat_body = {
                li: (p_pre[li][0][t_hdr_len : t_hdr_len + n_body].to(device), p_pre[li][1][t_hdr_len : t_hdr_len + n_body].to(device))
                for li in QWEN3_LAYERS
            }
            hdr_len_actual = int(q3_hdr_kv[0][0].shape[2])
            seam_pos_start = hdr_len_actual + n_body
            seam_ids_t = torch.tensor([tp_ids[-seam:]], dtype=torch.long, device=device)
            seam_pos_t = torch.arange(seam_pos_start, seam_pos_start + seam, dtype=torch.long, device=device).unsqueeze(0)
            seam_out = q3_model.model(
                input_ids=seam_ids_t,
                position_ids=seam_pos_t,
                past_key_values=DynamicCache(config=q3_tc),
                use_cache=True,
            )
            dummy_h = torch.empty((1, 1, int(q3_tc.hidden_size)), dtype=torch.float32, device=device)
            body_pos = torch.arange(hdr_len_actual, hdr_len_actual + n_body, dtype=torch.long, device=device).unsqueeze(0)
            cos_b, sin_b = q3_tm.rotary_emb(dummy_h, body_pos)
            gen_cache = _mount_qwen3_spliced_cache(
                q3_tc=q3_tc,
                seam_cache=seam_out.past_key_values,
                transferred_kv=nat_body,
                hdr_kv=q3_hdr_kv,
                cos_body=cos_b[0].float(),
                sin_body=sin_b[0].float(),
                model_dtype=q3_dtype,
                device=device,
            )
            del seam_out, nat_body, p_pre

        budget = max(48, len(q3_tok.encode(exp, add_special_tokens=False)) + 4)
        pred = _greedy_decode_crossfamily(
            model=q3_model,
            tokenizer=q3_tok,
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
        else:
            code_hits += hit

    sem_acc = sem_hits / max(1, len(sem_tasks))
    code_acc = code_hits / max(1, len(code_tasks))
    tot_acc = (sem_hits + code_hits) / max(1, len(precheck_tasks))
    _log(
        f"[Qwen3 Precheck 2] native_splice_48 NormEM: SemCF={sem_acc:.3f} ({sem_hits}/{len(sem_tasks)}) | "
        f"CodeQA={code_acc:.3f} ({code_hits}/{len(code_tasks)}) | Combined={tot_acc:.3f}"
    )
    assert tot_acc >= 0.90, f"Qwen3-8B native_splice_48 NormEM={tot_acc:.3f} < 0.90!"
    return {
        "max_rope_inv_err": max_inv_err,
        "knorm_diff": knorm_err,
        "native_splice_48_semcf_norm_em": round(sem_acc, 4),
        "native_splice_48_codeqa_norm_em": round(code_acc, 4),
        "native_splice_48_combined_norm_em": round(tot_acc, 4),
    }


# ---------------------------------------------------------------------------
# 6. Strict Zero-Shot Cross-Family Evaluation (`v2.2.8-eval-rev5` + Flush)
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
    """KV-cached multi-token greedy decoder matching locked `v2.2.8-eval-rev5`."""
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
        if has_lm_head:
            kw: dict[str, Any] = {"input_ids": inp, "use_cache": True}
            if mask is not None:
                kw["attention_mask"] = mask
            if pos is not None:
                kw["position_ids"] = pos
            if cpos is not None:
                kw["cache_position"] = cpos
            if cache_obj is not None:
                kw["past_key_values"] = cache_obj
            b_out = base_mod(**kw)
            last_h = b_out.last_hidden_state[:, -1:, :]
            lgt = _e4b_logits_from_hidden(model, last_h) if is_e4b else model.lm_head(last_h).float()
            return lgt, getattr(b_out, "past_key_values", None)
        kw = {"input_ids": inp, "use_cache": True}
        if mask is not None:
            kw["attention_mask"] = mask
        if pos is not None:
            kw["position_ids"] = pos
        if cpos is not None:
            kw["cache_position"] = cpos
        if cache_obj is not None:
            kw["past_key_values"] = cache_obj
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
            for eot_tok in ("<end_of_turn>", "<turn|>", "<|im_end|>", "<|endoftext|>"):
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


def run_strict_crossfamily_eval_rev5(
    *,
    e4b_model: Any,
    e4b_tok: Any,
    e4b_adapter: Any,
    e4b_spokes: dict[str, Any],
    q3_model: Any,
    q3_tok: Any,
    q3_spokes: dict[str, Any],
    num_bands: int = HUB_NUM_BANDS,
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    output_json: Path,
    output_md: Path,
    output_jsonl: Path,
    device: Any,
    on_commit: Any | None = None,
) -> dict[str, Any]:
    """Evaluate BOTH `E4B->Qwen3-8B` & `Qwen3-8B->E4B` in `bf16` & `3bit` on locked `v2.2.8-eval-rev5`."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _extract_global_prerope_kv,
        _get_text_model,
    )
    from benchmarks.v228 import eval_kvlight_strict as strict_eval

    verify_locked_strict_eval_sha()
    gpu_sku = torch.cuda.get_device_name(device) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu"

    e4b_model.eval()
    q3_model.eval()
    _, e4b_hdr_kv = _capture_e4b_static_header_kv(e4b_model, e4b_tok, device)
    _, q3_hdr_kv = _capture_qwen3_static_header_kv(q3_model, q3_tok, device)

    e4b_tm = _get_text_model(e4b_model)
    e4b_tc = e4b_tm.config
    e4b_dtype = next(e4b_tm.parameters()).dtype
    q3_tm = getattr(q3_model, "model", q3_model)
    q3_tc = q3_tm.config
    q3_dtype = next(q3_tm.parameters()).dtype

    semantic_cf_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    all_tasks = (
        [("semantic_cf", t) for t in semantic_cf_tasks]
        + [("code_qa", t) for t in code_tasks]
        + [("multiturn", t) for t in mt_tasks]
    )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("", encoding="utf-8")

    def _eval_direction(
        dir_name: str,
        precision_mode: str,
        oracle_ref: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]],
        static_arm_cache: dict[tuple[str, int], dict[str, Any]],
        donor_wire_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]],
    ) -> dict[str, Any]:
        quant3 = precision_mode == "3bit"
        tgt_is_q3 = dir_name == "E4B->Qwen3-8B"
        e4b_sp = e4b_spokes[precision_mode].to(device).eval()
        q3_sp = q3_spokes[precision_mode].to(device).eval()

        donor_model = e4b_model if tgt_is_q3 else q3_model
        donor_tok = e4b_tok if tgt_is_q3 else q3_tok
        donor_spoke = e4b_sp if tgt_is_q3 else q3_sp
        donor_cache_tag = f"{'e4b' if tgt_is_q3 else 'qwen3'}:{precision_mode}"
        donor_id = E4B_MODEL_ID if tgt_is_q3 else QWEN3_MODEL_ID
        donor_tok_family = "gemma4" if tgt_is_q3 else "qwen3"

        target_model = q3_model if tgt_is_q3 else e4b_model
        target_tok = q3_tok if tgt_is_q3 else e4b_tok
        target_spoke = q3_sp if tgt_is_q3 else e4b_sp
        target_globals = QWEN3_LAYERS if tgt_is_q3 else E4B_GLOBAL_LAYERS
        target_tm = q3_tm if tgt_is_q3 else e4b_tm
        target_base = getattr(target_model, "model", target_model)
        has_tgt_lm_head = hasattr(target_model, "lm_head") and target_base is not target_model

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
                if has_tgt_lm_head:
                    kw: dict[str, Any] = {"input_ids": inp, "use_cache": False}
                    if attention_mask is not None:
                        kw["attention_mask"] = attention_mask
                    if position_ids is not None:
                        kw["position_ids"] = position_ids
                    if cache_position is not None:
                        kw["cache_position"] = cache_position
                    if past_key_values is not None:
                        kw["past_key_values"] = past_key_values
                    b_out = target_base(**kw)
                    capture_active[0] = False
                    h_sl = b_out.last_hidden_state[0, slice_start:slice_end, :]
                    lgt_sl = (
                        target_model.lm_head(h_sl).detach().float()
                        if tgt_is_q3
                        else _e4b_logits_from_hidden(target_model, h_sl).detach().float()
                    )
                    del b_out
                else:
                    kw = {"input_ids": inp, "use_cache": False}
                    if attention_mask is not None:
                        kw["attention_mask"] = attention_mask
                    if position_ids is not None:
                        kw["position_ids"] = position_ids
                    if cache_position is not None:
                        kw["cache_position"] = cache_position
                    if past_key_values is not None:
                        kw["past_key_values"] = past_key_values
                    m_out = target_model(**kw)
                    capture_active[0] = False
                    lgt_sl = m_out.logits[0, slice_start:slice_end, :].detach().float()
                    del m_out
                o_st = torch.stack(
                    [attn_captured[li][0, slice_start:slice_end, :].float() for li in target_globals],
                    dim=0,
                )
                attn_captured.clear()
            return lgt_sl, o_st

        attn_captured: dict[int, torch.Tensor] = {}
        capture_active = [False]
        hooks = []
        for li in target_globals:
            o_mod = target_tm.layers[li].self_attn.o_proj

            def _make_o_hook(layer_i: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    if capture_active[0]:
                        attn_captured[layer_i] = out.detach()

                return _hk

            hooks.append(o_mod.register_forward_hook(_make_o_hook(li)))

        arms_summary: dict[str, Any] = {}
        try:
            for arm_name in strict_eval.EVAL_ARMS:
                bucket_rows: list[dict[str, Any]] = []
                s_strict, s_norm = 0, 0
                c_strict, c_norm = 0, 0
                m_strict, m_norm = 0, 0
                kls, ppls, nlls, acos = [], [], [], []

                for idx, (fam, task) in enumerate(all_tasks):
                    if arm_name in ("native_oracle", "no_context", "seam_only"):
                        cache_key: tuple[Any, ...] = (arm_name, idx)
                    else:
                        cache_key = ()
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

                    if tgt_is_q3:
                        dp_ids, d_hdr_len, d_bspans, _ = _format_e4b_prefix_query(donor_tok, p_txt, q_txt)
                        tp_ids, t_hdr_len, t_bspans, tq_ids = _format_qwen3_prefix_query(target_tok, p_txt, q_txt)
                    else:
                        dp_ids, d_hdr_len, d_bspans, _ = _format_qwen3_prefix_query(donor_tok, p_txt, q_txt)
                        tp_ids, t_hdr_len, t_bspans, tq_ids = _format_e4b_prefix_query(target_tok, p_txt, q_txt)

                    n_q = len(tq_ids)
                    exp_ids = target_tok.encode(exp, add_special_tokens=False)
                    decode_budget = max(48, len(exp_ids) + 4)
                    if is_mt:
                        t2_ids = (
                            _build_qwen3_turn2_ids(target_tok, t2_txt)
                            if tgt_is_q3
                            else strict_eval._build_multiturn_turn2_ids(target_tok, t2_txt)
                        )
                        t1_budget = max(48, len(target_tok.encode(t1_exp, add_special_tokens=False)) + 4)
                    else:
                        t2_ids = []
                        t1_budget = decode_budget
                    eval_q_txt = t2_txt if is_mt else q_txt

                    if arm_name == "native_oracle":
                        if is_mt:
                            _, ora_gen_ids, cur_c, cur_pos, _, cur_swa = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_e4b=(not tgt_is_q3),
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
                                model=target_model,
                                tokenizer=target_tok,
                                is_e4b=(not tgt_is_q3),
                                prompt_ids=t2_ids,
                                past_key_values=cur_c,
                                position_offset=cur_pos,
                                swa_past_len=cur_swa,
                                max_new_tokens=decode_budget,
                                device=device,
                            )
                            del cur_c
                        else:
                            pred, ora_gen_ids = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_e4b=(not tgt_is_q3),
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
                                model=target_model,
                                tokenizer=target_tok,
                                is_e4b=(not tgt_is_q3),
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
                                    target_model,
                                    seam_tokens=seam_tokens,
                                    query_tokens=max(len(eval_ids), len(t2_ids)),
                                    arm_name=arm_name,
                                )
                            )
                            if target_base is not target_model:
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
                                    d_in = torch.tensor([sp_tok_ids], dtype=torch.long, device=device)
                                    with torch.inference_mode():
                                        if tgt_is_q3:
                                            d_pre_full, _ = _extract_e4b_prerope_kv_no_logits(
                                                donor_model, e4b_adapter, E4B_GLOBAL_LAYERS, d_in
                                            )
                                            d_pre_body = {
                                                li: (
                                                    torch.from_numpy(d_pre_full[li][0][s_h_len:].astype(np.float32)).to(device),
                                                    torch.from_numpy(d_pre_full[li][1][s_h_len:].astype(np.float32)).to(device),
                                                )
                                                for li in E4B_GLOBAL_LAYERS
                                            }
                                        else:
                                            d_pre_full, _ = _extract_qwen3_prerope_kv_single(donor_model, d_in)
                                            d_pre_body = {
                                                li: (
                                                    d_pre_full[li][0][s_h_len:].to(device),
                                                    d_pre_full[li][1][s_h_len:].to(device),
                                                )
                                                for li in QWEN3_LAYERS
                                            }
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
                                        if tgt_is_q3:
                                            sp_ids, s_hdr_len, s_bspans, _ = _format_e4b_prefix_query(
                                                donor_tok, src_txt, q_txt
                                            )
                                        else:
                                            sp_ids, s_hdr_len, s_bspans, _ = _format_qwen3_prefix_query(
                                                donor_tok, src_txt, q_txt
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
                                                donor_model_id=donor_id,
                                                donor_tokenizer_id=donor_tok_family,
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

                                hdr_kv_map = q3_hdr_kv if tgt_is_q3 else e4b_hdr_kv
                                first_g = 0 if tgt_is_q3 else E4B_GLOBAL_LAYERS[0]
                                hdr_len_actual = int(hdr_kv_map[first_g][0].shape[2])
                                total_mount_len = (hdr_len_actual + n_donor_prefix + seam) if transferred is not None else seam
                                seam_ids_t = torch.tensor([tp_ids[-seam:]], dtype=torch.long, device=device)
                                seam_pos_start = (hdr_len_actual + n_donor_prefix) if transferred is not None else 0
                                seam_pos_t = torch.arange(
                                    seam_pos_start, seam_pos_start + seam, dtype=torch.long, device=device
                                ).unsqueeze(0)

                                if tgt_is_q3:
                                    with torch.inference_mode():
                                        seam_out = target_model.model(
                                            input_ids=seam_ids_t,
                                            position_ids=seam_pos_t,
                                            past_key_values=DynamicCache(config=q3_tc),
                                            use_cache=True,
                                        )
                                        cos_b = sin_b = None
                                        if transferred is not None:
                                            dummy_h = torch.empty((1, 1, int(q3_tc.hidden_size)), dtype=torch.float32, device=device)
                                            body_pos = torch.arange(
                                                hdr_len_actual, hdr_len_actual + n_donor_prefix, dtype=torch.long, device=device
                                            ).unsqueeze(0)
                                            cos_b, sin_b = q3_tm.rotary_emb(dummy_h, body_pos)
                                            cos_b, sin_b = cos_b[0].float(), sin_b[0].float()
                                        gen_cache = _mount_qwen3_spliced_cache(
                                            q3_tc=q3_tc,
                                            seam_cache=seam_out.past_key_values,
                                            transferred_kv=transferred,
                                            hdr_kv=q3_hdr_kv if transferred is not None else None,
                                            cos_body=cos_b,
                                            sin_body=sin_b,
                                            model_dtype=q3_dtype,
                                            device=device,
                                        )
                                    pos_off = total_mount_len
                                    swa_len = None
                                    del seam_out
                                else:
                                    with torch.inference_mode():
                                        seam_out = target_base(
                                            input_ids=seam_ids_t,
                                            position_ids=seam_pos_t,
                                            past_key_values=DynamicCache(config=e4b_tc),
                                            use_cache=True,
                                        )
                                        cos_b = sin_b = None
                                        if transferred is not None:
                                            dummy_h = torch.empty((1, 1, int(e4b_tc.hidden_size)), dtype=e4b_dtype, device=device)
                                            body_pos = torch.arange(
                                                hdr_len_actual, hdr_len_actual + n_donor_prefix, dtype=torch.long, device=device
                                            ).unsqueeze(0)
                                            cos_b, sin_b = e4b_tm.rotary_emb(dummy_h, body_pos, "full_attention")
                                            cos_b, sin_b = cos_b[0].float(), sin_b[0].float()
                                        gen_cache = _mount_e4b_spliced_cache(
                                            e4b_adapter=e4b_adapter,
                                            e4b_tc=e4b_tc,
                                            seam_cache=seam_out.past_key_values,
                                            transferred_kv=transferred,
                                            hdr_kv=e4b_hdr_kv if transferred is not None else None,
                                            cos_body=cos_b,
                                            sin_body=sin_b,
                                            model_dtype=e4b_dtype,
                                            device=device,
                                        )
                                    pos_off = total_mount_len
                                    swa_len = seam
                                    gset_e4b = set(E4B_GLOBAL_LAYERS)
                                    swa_layers = {
                                        li: (gen_cache.layers[li].keys, gen_cache.layers[li].values)
                                        for li in e4b_adapter.plan.physical_layer_indices
                                        if li not in gset_e4b
                                    }
                                    strict_eval.assert_ephemeral_local_states_clean(
                                        seam_tokens=seam_tokens,
                                        swa_layer_states=swa_layers,
                                        require_zero_initial=False,
                                    )
                                    del seam_out

                                eval_cache = copy.deepcopy(gen_cache)
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                pos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device).unsqueeze(0)
                                cpos = torch.arange(pos_off, pos_off + len(eval_ids), dtype=torch.long, device=device)
                                amask = (
                                    _make_e4b_hybrid_mask_for_eval(len(eval_ids), pos_off, swa_len, device)
                                    if (not tgt_is_q3 and swa_len is not None and swa_len != pos_off)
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
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_e4b=(not tgt_is_q3),
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=t1_budget,
                                    device=device,
                                    return_state=True,
                                )
                                pred = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_e4b=(not tgt_is_q3),
                                    prompt_ids=t2_ids,
                                    past_key_values=cur_c,
                                    position_offset=cur_pos,
                                    swa_past_len=None if tgt_is_q3 else cur_swa,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                )
                                del cur_c
                            else:
                                pred = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_e4b=(not tgt_is_q3),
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

                # Incremental per-bucket JSONL flush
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
            e4b_sp.cpu()
            q3_sp.cpu()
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
    for dir_name in ("E4B->Qwen3-8B", "Qwen3-8B->E4B"):
        oracle_ref_dir: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
        static_cache_dir: dict[tuple[str, int], dict[str, Any]] = {}
        donor_wire_dir: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}
        bf16_res = _eval_direction(dir_name, "bf16", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        if on_commit is not None:
            on_commit()
            _log(f"[vol.commit] Flushed ({dir_name}, bf16) eval bucket")
        bit3_res = _eval_direction(dir_name, "3bit", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        if on_commit is not None:
            on_commit()
            _log(f"[vol.commit] Flushed ({dir_name}, 3bit) eval bucket")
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
    lat_spoke = e4b_spokes["3bit"].to(device)
    try:
        latency_table = strict_eval.benchmark_context_scaling_latency(
            num_global_bands=int(num_bands),
            target_layers=len(E4B_GLOBAL_LAYERS),
            spoke=lat_spoke,
            device=device,
            seam_tokens=seam_tokens,
        )
    except torch.OutOfMemoryError:
        _log("[v243b] CUDA OOM in legacy 32K eager latency bench on <=40GB VRAM; falling back to CPU latency bench (real Triton 32K bench is v2.3.5b).")
        lat_spoke.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        latency_table = strict_eval.benchmark_context_scaling_latency(
            num_global_bands=int(num_bands),
            target_layers=len(E4B_GLOBAL_LAYERS),
            spoke=lat_spoke,
            device=torch.device("cpu"),
            seam_tokens=seam_tokens,
        )
    finally:
        lat_spoke.cpu()
    report = {
        "schema": strict_eval.EVAL_SCHEMA_VERSION,
        "experiment": "v2.4.3b-pls-hub-e4b-qwen3-8b",
        "mode": "live_gpu_zero_shot",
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
    """Deterministic 0.00 CU CPU dry-run exercising 6-band PLS Hub, Stage-1, and rev5 Eval."""
    import tempfile
    import torch
    import torch.nn.functional as F
    from benchmarks.v228 import eval_kvlight_strict as strict_eval
    from benchmarks.v229.train_v229_trickshot import compute_prefix_dependence_weights, compute_weighted_logit_kl_loss

    t0 = time.perf_counter()
    _log("=== KVHawk v2.4.3b 6-Band PLS Hub (E4B <-> Qwen3-8B): SYNTHETIC CPU DRY-RUN (0.00 CU) ===")
    eval_sha = verify_locked_strict_eval_sha()

    cfg = V243bTrainConfig(num_bands=6, qwen3_band_hidden_dim=32, e4b_residual_hidden_dim=64)
    corpus = build_taskblind_continuation_corpus(min_tokens=1_500_000, seed=cfg.seed)
    assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

    # Phase 0 synthetic 6-band grouped PLS Hub check (shared S + 5x private P_A, P_B)
    rng = np.random.default_rng(cfg.seed)
    n_tr, n_val = 256, 160
    rank_band = 8
    d_e4b_dry = 32
    d_q3_band_dry = 20
    d_pb_band = d_q3_band_dry - rank_band
    d_pb_tot = cfg.num_bands * d_pb_band

    def _make_orth_split(n: int, d_s: int, d_pa: int, d_pb: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = rng.standard_normal((n, d_s + d_pa + d_pb))
        raw -= raw.mean(axis=0, keepdims=True)
        q_all, _ = np.linalg.qr(raw)
        s_m = q_all[:, :d_s] * math.sqrt(float(n))
        pa_m = q_all[:, d_s : d_s + d_pa] * (5.0 * math.sqrt(float(n)))
        pb_m = q_all[:, d_s + d_pa :] * (5.0 * math.sqrt(float(n)))
        return s_m, pa_m, pb_m

    s_tr, pa_tr, pb_tr = _make_orth_split(n_tr, rank_band, d_e4b_dry - rank_band, d_pb_tot)
    s_val, pa_val, pb_val = _make_orth_split(n_val, rank_band, d_e4b_dry - rank_band, d_pb_tot)
    s_all = np.concatenate([s_tr, s_val], axis=0)
    p_a = np.concatenate([pa_tr, pa_val], axis=0)
    p_b = np.concatenate([pb_tr, pb_val], axis=0)

    x_a = np.concatenate([s_all, p_a], axis=1)
    # Build 6 Qwen3 bands where band b embeds s_all into its first `rank_band` coords + private modes
    xb_bands = []
    for b in range(cfg.num_bands):
        pb_slice = p_b[:, b * d_pb_band : (b + 1) * d_pb_band]
        xb_bands.append(np.concatenate([s_all * (1.0 + 0.1 * b), pb_slice], axis=1))
    x_b = np.concatenate(xb_bands, axis=1)

    gpls = fit_grouped_cross_covariance_pls_hub(
        x_a[:n_tr], x_b[:n_tr], num_bands=cfg.num_bands, band_dim=rank_band, ridge_reg=1e-4, use_cuda=False
    )
    k_hat_e2q = gpls.reconstruct_A_to_B(x_a[n_tr:])
    k_hat_q2e = gpls.reconstruct_B_to_A(x_b[n_tr:])
    ang_e2q = evaluate_true_cross_family_angle(x_b[n_tr:, :rank_band], k_hat_e2q[:, :rank_band])
    ang_q2e = evaluate_true_cross_family_angle(x_a[n_tr:, :rank_band], k_hat_q2e[:, :rank_band])
    assert ang_e2q["angle_deg"] < 5.0 and ang_q2e["angle_deg"] < 5.0, (ang_e2q, ang_q2e)
    _log(f"Phase 0 6-band PLS dry-run angles: E4B->Q3={ang_e2q['angle_deg']:.3f} deg | Q3->E4B={ang_q2e['angle_deg']:.3f} deg")

    # Build full-dimension synthetic grouped PLS hub for E4B (4096) <-> Qwen3-8B (36864)
    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_pls_spoke_classes()
    band_hubs_big = []
    w_a2h_parts = []
    for _b in range(cfg.num_bands):
        w_ab = (rng.standard_normal((4096, BAND_DIM)) / math.sqrt(4096.0)).astype(np.float32)
        w_bh = (rng.standard_normal((6144, BAND_DIM)) / math.sqrt(6144.0)).astype(np.float32)
        w_a2h_parts.append(w_ab)
        band_hubs_big.append(
            PLSHubResult(
                rank=BAND_DIM,
                effective_rank=BAND_DIM,
                d_a=4096,
                d_b=6144,
                n_samples=256,
                mu_A=np.zeros(4096, dtype=np.float32),
                mu_B=np.zeros(6144, dtype=np.float32),
                sigma_A=1.0,
                sigma_B=1.0,
                singular_values=np.ones(BAND_DIM, dtype=np.float32),
                U_A=np.zeros((4096, 0), dtype=np.float32),
                V_B=np.zeros((6144, 0), dtype=np.float32),
                W_A_to_hub=w_ab,
                W_hub_to_B=w_bh.T.copy(),
                W_B_to_hub=w_bh,
                W_hub_to_A=w_ab.T.copy(),
            )
        )
    w_a2h_big = np.concatenate(w_a2h_parts, axis=1)
    gpls_big = GroupedPLSHubResult(
        num_bands=cfg.num_bands,
        band_dim=BAND_DIM,
        d_a=4096,
        d_b=36864,
        n_samples=256,
        mu_A=np.zeros(4096, dtype=np.float32),
        W_A_to_hub=w_a2h_big,
        W_hub_to_A=w_a2h_big.T.copy(),
        band_hubs=tuple(band_hubs_big),
    )

    e4b_spoke = PLSResidualSpoke(
        family="E4B",
        model_id=E4B_MODEL_ID,
        layers=E4B_GLOBAL_LAYERS,
        n_kv=2,
        d_head=512,
        num_bands=cfg.num_bands,
        hidden_dim=cfg.e4b_residual_hidden_dim,
        fc2_clamp=cfg.fc2_clamp,
    )
    q3_spoke = GroupedBandPLSResidualSpoke(
        family="Qwen3",
        model_id=QWEN3_MODEL_ID,
        layer_groups=QWEN3_LAYER_GROUPS,
        n_kv=QWEN3_NUM_KV_HEADS,
        d_head=QWEN3_HEAD_DIM,
        hidden_dim=cfg.qwen3_band_hidden_dim,
        fc2_clamp=cfg.fc2_clamp,
    )
    e4b_spoke.init_from_grouped_pls_hub(pls_k=gpls_big, pls_v=gpls_big)
    q3_spoke.init_from_grouped_pls_hub(pls_k=gpls_big, pls_v=gpls_big)

    torch.manual_seed(cfg.seed)
    l_a, l_b, seam_len, t_suf = 11, 15, 4, 6
    e_pre_cut = {li: (torch.randn(l_a, 2, 512), torch.randn(l_a, 2, 512)) for li in E4B_GLOBAL_LAYERS}
    q3_pre_ns = {li: (torch.randn(l_b, 8, 128), torch.randn(l_b, 8, 128)) for li in QWEN3_LAYERS}

    can_e2q = e4b_spoke.write_to_canonical(e_pre_cut, quantize_3bit_ste=True)
    assert tuple(can_e2q[0].shape) == (cfg.num_bands, l_a, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)
    q3_hat = q3_spoke.read_from_canonical(can_e2q)
    assert len(q3_hat) == QWEN3_NUM_LAYERS and tuple(q3_hat[35][0].shape) == (l_a, 8, 128)

    can_q2e = q3_spoke.write_to_canonical(q3_pre_ns, quantize_3bit_ste=True)
    e4b_hat = e4b_spoke.read_from_canonical(can_q2e)
    assert len(e4b_hat) == len(E4B_GLOBAL_LAYERS) and tuple(e4b_hat[23][0].shape) == (l_b, 2, 512)

    # Verify checkpointed per-layer wo + vconc gradient flow
    q_q3 = torch.randn(t_suf, 32, 128)
    k_seam = torch.randn(seam_len, 8, 128)
    v_seam = torch.randn(seam_len, 8, 128)
    k_nat_full = torch.cat([q3_pre_ns[0][0], k_seam], dim=0)
    v_nat_full = torch.cat([q3_pre_ns[0][1], v_seam], dim=0)
    w_o_q3 = torch.randn(64, 32 * 128) / math.sqrt(32 * 128)
    w_t = compute_prefix_dependence_weights(torch.rand(t_suf) * 2.0 + 1.0, torch.rand(t_suf) * 0.5)
    q3_self_hat = q3_spoke.read_from_canonical(q3_spoke.write_to_canonical(q3_pre_ns, quantize_3bit_ste=True))

    wo_l, vc_l, vc_ratio = _layer_wo_and_vconc_checkpointed(
        q_q3,
        q3_hat[0][0],
        q3_hat[0][1],
        k_seam,
        v_seam,
        q_q3,
        k_nat_full,
        v_nat_full,
        w_o_q3,
        w_t,
        1.0 / math.sqrt(128.0),
        q3_self_hat[0][1],
        q3_pre_ns[0][1],
        0,
        l_b,
    )
    logits_m = torch.randn(t_suf, 64, requires_grad=True)
    kl_m = compute_weighted_logit_kl_loss(logits_m, torch.randn(t_suf, 64), w_t)
    l_contrast = wrong_cartridge_contrastive_kl_margin_loss(kl_m, torch.tensor(3.0), margin=cfg.contrastive_margin)
    total_dry = wo_l + vc_l + l_contrast
    total_dry.backward()
    e4b_spoke.clamp_fc2_()
    q3_spoke.clamp_fc2_()

    # Checkpoint roundtrip for both spokes
    e_ckpt = e4b_spoke.export_checkpoint(step=800, precision="3bit")
    q_ckpt = q3_spoke.export_checkpoint(step=800, precision="3bit")
    assert PLSResidualSpoke.from_checkpoint(e_ckpt).config_dict() == e4b_spoke.config_dict()
    assert GroupedBandPLSResidualSpoke.from_checkpoint(q_ckpt).config_dict() == q3_spoke.config_dict()

    # Wire packet + v2.2.8-eval-rev5 tasks + latency table + grade_v228_phase2
    hdr = KVLightHeader(
        global_band_indices=tuple(range(cfg.num_bands)),
        num_slots=l_a,
        local_seam_tokens=cfg.seam_tokens,
        pooling_mode="last_subword",
        donor_model_id=E4B_MODEL_ID,
        donor_tokenizer_id="gemma4",
    )
    raw_bytes = KVLightPayload.pack_from_float(can_e2q[0].detach().numpy(), can_e2q[1].detach().numpy(), hdr).to_bytes()
    uk, uv = KVLightPayload.from_bytes(raw_bytes).unpack_to_float()
    pkt = strict_eval.build_strict_wire_packet([(i * 4, (i + 1) * 4) for i in range(l_a)], uk, uv)
    strict_eval.validate_wire_packet(pkt)

    lat_tbl = strict_eval.benchmark_context_scaling_latency(
        lengths=(512,),
        num_global_bands=cfg.num_bands,
        target_layers=len(E4B_GLOBAL_LAYERS),
        spoke=e4b_spoke,
        device=torch.device("cpu"),
    )
    assert len(lat_tbl["rows"]) == 1

    sem_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    assert len(sem_tasks) == 25 and len(mt_tasks) == 20 and len(code_tasks) >= 10

    with tempfile.TemporaryDirectory() as tmpd:
        jsonl_p = Path(tmpd) / "dry_flush.jsonl"
        jsonl_p.write_text("", encoding="utf-8")
        sample_rows = []
        for arm, m_kl, m_em in (("mounted", 0.4, 1.0), ("wrong_cartridge", 2.1, 0.0), ("seam_only", 1.8, 0.0)):
            for i in range(6):
                sample_rows.append(
                    {
                        "example_id": f"semantic_cf:t{i}",
                        "track": "track_a_semantic_cf",
                        "arm": arm,
                        "direction": "E4B->Qwen3-8B:3bit",
                        "ctx_len": 512,
                        "gpu_sku": "CPU-DRYRUN",
                        "latency_ms": 1.0,
                        "query_text": "q",
                        "expected_answer": "a",
                        "pred_text": "a" if m_em > 0.5 else "b",
                        "metrics": {
                            "strict_em": m_em,
                            "normalized_em": m_em,
                            "attn_out_cos": 0.9 if arm == "mounted" else 0.4,
                            "oracle_cont_kl": m_kl,
                            "oracle_cont_nll": m_kl + 0.5,
                            "neg_full_seq_kl": -m_kl,
                            "neg_nll": -(m_kl + 0.5),
                        },
                    }
                )
        flush_jsonl_bucket(jsonl_p, sample_rows)
        grade_script = _REPO_ROOT / "scripts" / "grade_v228_phase2.py"
        if grade_script.exists():
            g_proc = subprocess.run(
                [
                    sys.executable,
                    str(grade_script),
                    "--jsonl",
                    str(jsonl_p),
                    "--eval-script",
                    str(_REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"),
                    "--baseline-arm",
                    "wrong_cartridge",
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            assert g_proc.returncode == 0, f"grade_v228_phase2 failed: {g_proc.stdout}\n{g_proc.stderr}"

    report = {
        "schema": "kvhawk.v243b_pls_e4b_qwen3/dry_run",
        "status": "PASS",
        "compute_units": 0.0,
        "eval_rev5_sha256": eval_sha,
        "corpus_tokens": corpus["total_tokens"],
        "e4b_spoke_fp16_mb": e_ckpt["param_counts"]["total_fp16_mb"],
        "qwen3_spoke_fp16_mb": q_ckpt["param_counts"]["total_fp16_mb"],
        "phase0_cross_e2q": ang_e2q,
        "phase0_cross_q2e": ang_q2e,
        "v_err_concentration_ratio": round(float(vc_ratio.item()), 4),
        "stage1_dry_loss": round(float(total_dry.item()), 4),
        "task_counts": {"semantic_cf": len(sem_tasks), "code_qa": len(code_tasks), "multiturn": len(mt_tasks)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "v243b_dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(
        f"v2.4.3b CPU Dry-Run PASS in {report['elapsed_s']}s | "
        f"E4B={report['e4b_spoke_fp16_mb']}MB Qwen3={report['qwen3_spoke_fp16_mb']}MB"
    )
    return report


# ---------------------------------------------------------------------------
# 8. Live GPU Training (Precheck + Phase 0 + Phase 1) & Strict Eval (Phase 2)
# ---------------------------------------------------------------------------


def run_live_v243b(
    *,
    output_dir: Path,
    cfg: V243bTrainConfig,
    skip_prechecks: bool = False,
    resume_from_step500: bool = False,
    eval_only: bool = False,
    resume_dir: Path | None = None,
    on_commit: Any | None = None,
) -> dict[str, Any]:
    """Run Qwen3 prechecks, Phase 0 6-band PLS Hub fit, Phase 1 unaligned Stage-1, and Phase 2 rev5 eval."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v229.train_v229_trickshot import (
        _build_model_loss_banks,
        compute_prefix_dependence_weights,
        compute_weighted_logit_kl_loss,
        load_gemma4_bf16_cpu_ple,
    )

    t_start = time.perf_counter()
    verify_locked_strict_eval_sha()
    if not torch.cuda.is_available():
        raise RuntimeError("Live v2.4.3b run requires CUDA; use --dry-run-cpu on CPU.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    _log(f"Starting KVHawk v2.4.3b 6-Band PLS Hub (E4B <-> Qwen3-8B) on {gpu_name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    e4b_model, e4b_tok, e4b_adapter, e4b_meta = load_gemma4_bf16_cpu_ple(E4B_MODEL_ID, device)
    _assert_zero_deltanet_layers(e4b_model, E4B_MODEL_ID)
    freed_mm_gib = _offload_e4b_multimodal_to_cpu(e4b_model)
    _log(f"Offloaded unused E4B vision/audio towers to CPU: freed {freed_mm_gib:.3f} GiB VRAM")
    q3_model, q3_tok, q3_meta = load_qwen3_bf16(QWEN3_MODEL_ID, device)

    precheck_info: dict[str, Any] = {"skipped": bool(skip_prechecks)}
    if not skip_prechecks:
        precheck_info = verify_qwen3_prerope_and_native_splice(
            q3_model=q3_model,
            q3_tok=q3_tok,
            device=device,
            seam_tokens=cfg.seam_tokens,
        )

    PLSResidualSpoke, GroupedBandPLSResidualSpoke = _build_pls_spoke_classes()
    e4b_bf16_path = output_dir / "v243b_e4b_bf16.pt"
    q3_bf16_path = output_dir / "v243b_qwen3_bf16.pt"
    e4b_qat_path = output_dir / "v243b_e4b_qat3bit.pt"
    q3_qat_path = output_dir / "v243b_qwen3_qat3bit.pt"

    if eval_only:
        import shutil

        src_dir = resume_dir or output_dir
        ckpt_pairs = (
            (src_dir / "v243b_e4b_bf16.pt", e4b_bf16_path),
            (src_dir / "v243b_e4b_qat3bit.pt", e4b_qat_path),
            (src_dir / "v243b_qwen3_bf16.pt", q3_bf16_path),
            (src_dir / "v243b_qwen3_qat3bit.pt", q3_qat_path),
        )
        for src_p, dst_p in ckpt_pairs:
            if not src_p.exists():
                raise FileNotFoundError(f"--eval-only requires checkpoint {src_p}")
            if src_p.resolve() != dst_p.resolve():
                shutil.copy2(src_p, dst_p)

        _log(f"[Eval-Only] Loaded 4 saved spoke checkpoints from {src_dir} (skipping Phase 0 & Stage-1 training)...")
        e4b_spokes = {
            "bf16": PLSResidualSpoke.from_checkpoint(torch.load(e4b_bf16_path, map_location="cpu", weights_only=False)),
            "3bit": PLSResidualSpoke.from_checkpoint(torch.load(e4b_qat_path, map_location="cpu", weights_only=False)),
        }
        q3_spokes = {
            "bf16": GroupedBandPLSResidualSpoke.from_checkpoint(torch.load(q3_bf16_path, map_location="cpu", weights_only=False)),
            "3bit": GroupedBandPLSResidualSpoke.from_checkpoint(torch.load(q3_qat_path, map_location="cpu", weights_only=False)),
        }
        summary_path = output_dir / "v243b_pls_train_summary.json"
        src_summary = src_dir / "v243b_pls_train_summary.json"
        if src_summary.exists():
            if src_summary.resolve() != summary_path.resolve():
                shutil.copy2(src_summary, summary_path)
            train_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            train_summary = {
                "schema": "kvhawk.v243b_pls_e4b_qwen3/train_v1",
                "gpu_name": gpu_name,
                "deltanet_layers": 0,
                "nope_layers": 0,
                "looping": False,
                "hub_dim": cfg.hub_dim,
                "num_bands": cfg.num_bands,
                "qwen3_precheck": precheck_info,
                "e4b_meta": e4b_meta,
                "qwen3_meta": q3_meta,
                "eval_only": True,
            }
            summary_path.write_text(json.dumps(train_summary, indent=2), encoding="utf-8")

        gc.collect()
        torch.cuda.empty_cache()
        eval_report = run_strict_crossfamily_eval_rev5(
            e4b_model=e4b_model,
            e4b_tok=e4b_tok,
            e4b_adapter=e4b_adapter,
            e4b_spokes=e4b_spokes,
            q3_model=q3_model,
            q3_tok=q3_tok,
            q3_spokes=q3_spokes,
            num_bands=cfg.num_bands,
            seam_tokens=cfg.seam_tokens,
            output_json=output_dir / "v243b_pls_strict_report.json",
            output_md=output_dir / "V243B_PLS_STRICT_REPORT.md",
            output_jsonl=output_dir / "v243b_pls_strict_examples.jsonl",
            device=device,
            on_commit=on_commit,
        )
        if on_commit is not None:
            on_commit()
        _log(f"Finished v2.4.3b eval-only in {time.perf_counter() - t_start:.1f}s | eval_status={eval_report['status']}")
        return {"train": train_summary, "eval": eval_report}

    corpus = build_taskblind_continuation_corpus(
        min_tokens=cfg.min_corpus_tokens,
        tokenizer=e4b_tok,
        seed=cfg.seed,
    )
    assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

    e4b_gram, e4b_wo, e4b_scales, _ = _build_model_loss_banks(e4b_model, E4B_GLOBAL_LAYERS)
    q3_gram, q3_wo, q3_scales = _build_qwen3_loss_banks(q3_model)
    e4b_wo_f32 = {li: w.detach().float().to(device) for li, w in e4b_wo.items()}

    e4b_tm = b220._get_text_model(e4b_model)
    e4b_tc = e4b_tm.config
    e4b_dtype = next(e4b_tm.parameters()).dtype
    q3_tm = getattr(q3_model, "model", q3_model)
    q3_tc = q3_tm.config
    q3_dtype = next(q3_tm.parameters()).dtype
    bos_id_4b = getattr(e4b_tok, "bos_token_id", None)
    q3_pad_id = int(getattr(q3_tok, "pad_token_id", None) or getattr(q3_tok, "eos_token_id", None) or 0)

    # ------------------------------------------------------------------
    # Phase 0: 6-Band Span-Aligned Cross-Covariance PLS Hub (or Resume)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(cfg.seed)
    chunks = corpus["chunks"]
    perm = rng.permutation(len(chunks))
    val_chunk_set: set[int] = set()
    gauge_bank: dict[str, torch.Tensor] | None = None
    gauge_bank_path = output_dir / "v243b_gauge_bank.pt"

    if resume_from_step500:
        import shutil

        src_dir = resume_dir or output_dir
        src_e4b = src_dir / "v243b_e4b_bf16.pt"
        src_q3 = src_dir / "v243b_qwen3_bf16.pt"
        src_hub = src_dir / "v243b_pls_hub.pt"
        if not src_e4b.exists() or not src_q3.exists():
            raise FileNotFoundError(
                f"--resume-from-step500 requires {src_e4b} and {src_q3}"
            )
        _log(f"[Resume Step 500] Loading saved BF16 checkpoints from {src_dir} (skipping Phase 0 & BF16 steps 1..{cfg.stage1_bf16_steps})...")
        e4b_ckpt = torch.load(src_e4b, map_location="cpu", weights_only=False)
        q3_ckpt = torch.load(src_q3, map_location="cpu", weights_only=False)
        e4b_spoke = PLSResidualSpoke.from_checkpoint(e4b_ckpt).to(device)
        q3_spoke = GroupedBandPLSResidualSpoke.from_checkpoint(q3_ckpt).to(device)
        del e4b_ckpt, q3_ckpt

        if src_e4b.resolve() != e4b_bf16_path.resolve():
            shutil.copy2(src_e4b, e4b_bf16_path)
        if src_q3.resolve() != q3_bf16_path.resolve():
            shutil.copy2(src_q3, q3_bf16_path)

        phase0_e2q = {"resumed_from_step500": True}
        phase0_q2e = {"resumed_from_step500": True}
        if src_hub.exists():
            hub_meta = torch.load(src_hub, map_location="cpu", weights_only=False)
            phase0_e2q = hub_meta.get("phase0_e2q", phase0_e2q)
            phase0_q2e = hub_meta.get("phase0_q2e", phase0_q2e)
            del hub_meta
        src_gbank = src_dir / "v243b_gauge_bank.pt"
        if cfg.hub_lock and src_gbank.exists():
            gauge_bank = torch.load(src_gbank, map_location="cpu", weights_only=False)
            _log(f"[Resume Step 500] Loaded Phase-0 gauge bank: N={int(gauge_bank['e4b_k'].shape[0])}")
        _log(f"[Resume Step 500] Loaded spokes + Phase 0 metadata: E4B->Q3={phase0_e2q} | Q3->E4B={phase0_q2e}")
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
            q_ids_raw, q_bspans = extract_hf_token_byte_spans(q3_tok, raw_txt, add_special_tokens=False)
            if len(e_ids_raw) > cfg.phase0_seq_max_tokens - 1 or len(q_ids_raw) > cfg.phase0_seq_max_tokens:
                frac = min(
                    (cfg.phase0_seq_max_tokens - 2) / max(1, len(e_ids_raw)),
                    (cfg.phase0_seq_max_tokens - 1) / max(1, len(q_ids_raw)),
                )
                raw_txt = raw_txt[: max(128, int(len(raw_txt) * frac))]
                e_ids_raw, e_bspans = extract_hf_token_byte_spans(e4b_tok, raw_txt, add_special_tokens=False)
                q_ids_raw, q_bspans = extract_hf_token_byte_spans(q3_tok, raw_txt, add_special_tokens=False)
            if len(e_ids_raw) < 64 or len(q_ids_raw) < 64:
                continue

            e_in_ids = ([int(bos_id_4b)] + e_ids_raw) if bos_id_4b is not None else e_ids_raw
            e_off = 1 if bos_id_4b is not None else 0
            mapping = lattice.align_byte_spans(raw_txt, e_bspans, q_bspans)
            if mapping.num_spans < 32:
                continue

            with torch.no_grad():
                e_t = torch.tensor([e_in_ids], dtype=torch.long, device=device)
                p4, _ = b220._extract_global_prerope_kv(e4b_model, e4b_adapter, E4B_GLOBAL_LAYERS, e_t)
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
                    "q_ids_raw": q_ids_raw,
                    "target_span_to_tokens": mapping.target_span_to_tokens,
                    "e4b_k": e_k_sp,
                    "e4b_v": e_v_sp,
                }
            )

        p0_pairs: list[dict[str, Any]] = []
        harv_bsz = 8
        for b_start in range(0, len(p0_pending), harv_bsz):
            batch_items = p0_pending[b_start : b_start + harv_bsz]
            q_inp_b, q_mask_b, q_pos_b = _pad_batch_right_full(
                [it["q_ids_raw"] for it in batch_items], q3_pad_id, device, q3_dtype
            )
            with torch.no_grad():
                q_out = q3_tm(
                    input_ids=q_inp_b,
                    attention_mask=q_mask_b,
                    position_ids=q_pos_b,
                    past_key_values=DynamicCache(config=q3_tc),
                    use_cache=True,
                )
                q_c = q_out.past_key_values
                dummy_h = torch.empty((1, 1, int(q3_tc.hidden_size)), dtype=torch.float32, device=device)
                cos_b, sin_b = q3_tm.rotary_emb(dummy_h, q_pos_b)
                for bi, it in enumerate(batch_items):
                    q_len = len(it["q_ids_raw"])
                    s2t = it["target_span_to_tokens"]
                    n_sp = it["e4b_k"].shape[0]
                    cos_i = cos_b[bi, :q_len].float()
                    sin_i = sin_b[bi, :q_len].float()
                    q3_k_parts = []
                    q3_v_parts = []
                    for li in QWEN3_LAYERS:
                        k_post = q_c.layers[li].keys[bi, :, :q_len, :].float().permute(1, 0, 2)
                        v_val = q_c.layers[li].values[bi, :, :q_len, :].float().permute(1, 0, 2)
                        k_pre = apply_rotary_pos_emb_torch(k_post, cos_i, sin_i, sign=-1.0)
                        q3_k_parts.append(
                            Utf8SpanLattice.pool_torch(k_pre, s2t, pooling="last_subword").reshape(n_sp, -1).cpu().numpy()
                        )
                        q3_v_parts.append(
                            Utf8SpanLattice.pool_torch(v_val, s2t, pooling="last_subword").reshape(n_sp, -1).cpu().numpy()
                        )
                    p0_pairs.append(
                        {
                            "chunk_idx": it["chunk_idx"],
                            "e4b_k": it["e4b_k"],
                            "e4b_v": it["e4b_v"],
                            "q3_k": np.concatenate(q3_k_parts, axis=-1).astype(np.float16),
                            "q3_v": np.concatenate(q3_v_parts, axis=-1).astype(np.float16),
                        }
                    )
                del q_out, q_c
        del p0_pending

        assert len(p0_pairs) >= cfg.phase0_val_seqs + 32
        tr_p0 = p0_pairs[: -cfg.phase0_val_seqs]
        val_p0 = p0_pairs[-cfg.phase0_val_seqs :]
        for p in val_p0:
            val_chunk_set.add(p["chunk_idx"])

        x_e4b_k_tr = np.concatenate([p["e4b_k"] for p in tr_p0], axis=0)
        x_e4b_v_tr = np.concatenate([p["e4b_v"] for p in tr_p0], axis=0)
        x_q3_k_tr = np.concatenate([p["q3_k"] for p in tr_p0], axis=0)
        x_q3_v_tr = np.concatenate([p["q3_v"] for p in tr_p0], axis=0)

        x_e4b_k_val = np.concatenate([p["e4b_k"] for p in val_p0], axis=0).astype(np.float32)
        x_e4b_v_val = np.concatenate([p["e4b_v"] for p in val_p0], axis=0).astype(np.float32)
        x_q3_k_val = np.concatenate([p["q3_k"] for p in val_p0], axis=0).astype(np.float32)
        x_q3_v_val = np.concatenate([p["q3_v"] for p in val_p0], axis=0).astype(np.float32)
        if x_e4b_k_val.shape[0] > 4096:
            idx_v = np.linspace(0, x_e4b_k_val.shape[0] - 1, 4096, dtype=np.int64)
            x_e4b_k_val = x_e4b_k_val[idx_v]
            x_e4b_v_val = x_e4b_v_val[idx_v]
            x_q3_k_val = x_q3_k_val[idx_v]
            x_q3_v_val = x_q3_v_val[idx_v]
        del p0_pairs, tr_p0, val_p0

        if cfg.hub_lock and cfg.gauge_bank_rows > 0:
            n_tr_g = int(x_e4b_k_tr.shape[0])
            n_g = min(int(cfg.gauge_bank_rows), n_tr_g)
            idx_g = np.linspace(0, n_tr_g - 1, n_g, dtype=np.int64)
            e4b_k_g = x_e4b_k_tr[idx_g].astype(np.float32)
            # Dynamic key salience weights (higher weight on non-filler high-variance tokens)
            dyn_energy = np.linalg.norm(e4b_k_g - e4b_k_g.mean(axis=0, keepdims=True), axis=-1)
            w_tok_g = compute_token_attention_weights(
                torch.from_numpy(dyn_energy),
                uniform_mix=0.35,
                max_clip=6.0,
            ).float()
            gauge_bank = {
                "e4b_k": torch.from_numpy(x_e4b_k_tr[idx_g].astype(np.float16)),
                "e4b_v": torch.from_numpy(x_e4b_v_tr[idx_g].astype(np.float16)),
                "q3_k": torch.from_numpy(x_q3_k_tr[idx_g].astype(np.float16)),
                "q3_v": torch.from_numpy(x_q3_v_tr[idx_g].astype(np.float16)),
                "w_tok": w_tok_g,
            }
            del e4b_k_g, dyn_energy
            torch.save(gauge_bank, gauge_bank_path)
            _log(
                f"[v2.4.5 Hub-Lock] Cached {n_g:,}-row Phase-0 span-aligned gauge bank "
                f"(w_tok min={float(w_tok_g.min()):.2f} max={float(w_tok_g.max()):.2f})"
            )

        _log(f"[Phase 0] Fitting 6-Band Cross-Covariance PLS Hub on N={x_e4b_k_tr.shape[0]:,} span-aligned tokens (max_rows={cfg.phase0_max_rows:,}, hub_dim={cfg.hub_dim})...")
        pls_k = fit_grouped_cross_covariance_pls_hub(
            x_e4b_k_tr,
            x_q3_k_tr,
            num_bands=cfg.num_bands,
            band_dim=BAND_DIM,
            ridge_reg=cfg.pls_ridge_reg,
            max_rows=cfg.phase0_max_rows,
            label="K",
        )
        del x_e4b_k_tr, x_q3_k_tr
        pls_v = fit_grouped_cross_covariance_pls_hub(
            x_e4b_v_tr,
            x_q3_v_tr,
            num_bands=cfg.num_bands,
            band_dim=BAND_DIM,
            ridge_reg=cfg.pls_ridge_reg,
            max_rows=cfg.phase0_max_rows,
            label="V",
        )
        del x_e4b_v_tr, x_q3_v_tr

        k_hat_e2q = pls_k.reconstruct_A_to_B(x_e4b_k_val)
        v_hat_e2q = pls_v.reconstruct_A_to_B(x_e4b_v_val)
        k_hat_q2e = pls_k.reconstruct_B_to_A(x_q3_k_val)
        v_hat_q2e = pls_v.reconstruct_B_to_A(x_q3_v_val)

        e4b_gram_cat = np.concatenate([e4b_gram[li].cpu().numpy() for li in E4B_GLOBAL_LAYERS], axis=0)
        q3_gram_cat = np.concatenate([q3_gram[li].cpu().numpy() for li in QWEN3_LAYERS], axis=0)

        phase0_e2q = evaluate_true_cross_family_angle(
            x_q3_k_val.reshape(-1, QWEN3_NUM_LAYERS * QWEN3_NUM_KV_HEADS, QWEN3_HEAD_DIM),
            k_hat_e2q.reshape(-1, QWEN3_NUM_LAYERS * QWEN3_NUM_KV_HEADS, QWEN3_HEAD_DIM),
            V_B_val=x_q3_v_val.reshape(-1, QWEN3_NUM_LAYERS * QWEN3_NUM_KV_HEADS, QWEN3_HEAD_DIM),
            V_hat_A_to_B_val=v_hat_e2q.reshape(-1, QWEN3_NUM_LAYERS * QWEN3_NUM_KV_HEADS, QWEN3_HEAD_DIM),
            gram_B=q3_gram_cat,
        )
        phase0_q2e = evaluate_true_cross_family_angle(
            x_e4b_k_val.reshape(-1, 8, 512),
            k_hat_q2e.reshape(-1, 8, 512),
            V_B_val=x_e4b_v_val.reshape(-1, 8, 512),
            V_hat_A_to_B_val=v_hat_q2e.reshape(-1, 8, 512),
            gram_B=e4b_gram_cat,
        )
        _log(
            f"[Phase 0 Val Cross-Family] "
            f"E4B->Qwen3 uncentered={phase0_e2q['angle_deg']:.2f}deg (DC_only={phase0_e2q['dc_only_angle_deg']:.2f}deg) "
            f"centered={phase0_e2q['centered_angle_deg']:.2f}deg R2={phase0_e2q['centered_r2_k']:.3f} sig_act={phase0_e2q['sigma_active_cross']:.4f} | "
            f"Qwen3->E4B uncentered={phase0_q2e['angle_deg']:.2f}deg (DC_only={phase0_q2e['dc_only_angle_deg']:.2f}deg) "
            f"centered={phase0_q2e['centered_angle_deg']:.2f}deg R2={phase0_q2e['centered_r2_k']:.3f} sig_act={phase0_q2e['sigma_active_cross']:.4f} "
            f"({time.perf_counter() - t_p0:.1f}s)"
        )
        del x_e4b_k_val, x_e4b_v_val, x_q3_k_val, x_q3_v_val

        pls_hub_ckpt_path = output_dir / "v243b_pls_hub.pt"
        torch.save(
            {
                "schema": "kvhawk.v243b_pls_hub/v1",
                "hub_dim": cfg.hub_dim,
                "num_bands": cfg.num_bands,
                "pls_k": pls_k.to_dict(),
                "pls_v": pls_v.to_dict(),
                "phase0_e2q": phase0_e2q,
                "phase0_q2e": phase0_q2e,
            },
            pls_hub_ckpt_path,
        )
        if on_commit is not None:
            on_commit()
            _log(f"[vol.commit] Persisted Phase 0 PLS hub: {pls_hub_ckpt_path.name}")

        e4b_spoke = PLSResidualSpoke(
            family="E4B",
            model_id=E4B_MODEL_ID,
            layers=E4B_GLOBAL_LAYERS,
            n_kv=2,
            d_head=512,
            num_bands=cfg.num_bands,
            hidden_dim=cfg.e4b_residual_hidden_dim,
            fc2_clamp=cfg.fc2_clamp,
            out_scale=cfg.residual_out_scale,
        ).to(device)
        q3_spoke = GroupedBandPLSResidualSpoke(
            family="Qwen3",
            model_id=QWEN3_MODEL_ID,
            layer_groups=QWEN3_LAYER_GROUPS,
            n_kv=QWEN3_NUM_KV_HEADS,
            d_head=QWEN3_HEAD_DIM,
            hidden_dim=cfg.qwen3_band_hidden_dim,
            fc2_clamp=cfg.fc2_clamp,
            out_scale=cfg.residual_out_scale,
        ).to(device)
        e4b_spoke.init_from_grouped_pls_hub(pls_k=pls_k, pls_v=pls_v, max_out_scale=cfg.max_residual_out_scale)
        q3_spoke.init_from_grouped_pls_hub(pls_k=pls_k, pls_v=pls_v, max_out_scale=cfg.max_residual_out_scale)
        _log(
            f"[Scale-Normalized Residual out_scale] E4B read_k={e4b_spoke.read_mlp_k.out_scale.item():.4f} "
            f"read_v={e4b_spoke.read_mlp_v.out_scale.item():.4f} | "
            f"Q3 read_k[0]={q3_spoke.read_mlp_k[0].out_scale.item():.4f} "
            f"read_v[0]={q3_spoke.read_mlp_v[0].out_scale.item():.4f} "
            f"read_v[5]={q3_spoke.read_mlp_v[5].out_scale.item():.4f}"
        )
        del pls_k, pls_v
        start_step = 1
        gc.collect()

    # ------------------------------------------------------------------
    # Phase 1: Length-Agnostic Unaligned Stage-1 (0% Utf8SpanLattice!)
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
        qp_raw, q_bs = extract_hf_token_byte_spans(q3_tok, pt, add_special_tokens=False)
        qc_raw = q3_tok.encode(ct, add_special_tokens=False)
        if not (
            len(ep_raw) >= 64
            and len(qp_raw) >= 64
            and len(ec_raw) >= 32
            and len(qc_raw) >= 32
            and (len(ep_raw) + len(ec_raw)) <= cfg.max_seq_tokens
            and (len(qp_raw) + len(qc_raw)) <= cfg.max_seq_tokens
        ):
            continue
        q_seam = min(cfg.seam_tokens, len(qp_raw))
        e_seam = min(cfg.seam_tokens, len(ep_raw))
        e2q_keep = cut_donor_prefix_at_seam_byte(e_bs, int(q_bs[-q_seam][0]))
        q2e_keep = cut_donor_prefix_at_seam_byte(q_bs, int(e_bs[-e_seam][0]))
        e_p_ids = ([int(bos_id_4b)] + ep_raw) if bos_id_4b is not None else ep_raw
        bank_specs.append(
            {
                "e_p_ids": e_p_ids,
                "e_c_ids": ec_raw,
                "q_p_ids": qp_raw,
                "q_c_ids": qc_raw,
                "e_seam": e_seam,
                "q_seam": q_seam,
                "e2q_keep": e2q_keep,
                "q2e_keep": q2e_keep,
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
                e_mount_len = e_hdr_len + len(spec["q2e_keep"]) + e_seam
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
                e_cos_body = cos_all[0, e_hdr_len : e_hdr_len + len(spec["q2e_keep"])].detach().float()
                e_sin_body = sin_all[0, e_hdr_len : e_hdr_len + len(spec["q2e_keep"])].detach().float()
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
                e_clean_out = e4b_model(input_ids=torch.tensor([e_clean_ids], dtype=torch.long, device=device), use_cache=False)
                e_nll_clean = F.cross_entropy(
                    e_clean_out.logits[0, e_clean_off : e_clean_off + e_t_suf, :].detach().float(),
                    e_targets,
                    reduction="none",
                )
                e_w_t = compute_prefix_dependence_weights(
                    e_nll_clean, e_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                ).cpu()
                e_pct_gt1 = float(((e_nll_clean - e_nll_ora) > 1.0).float().mean().item() * 100.0)
                e_seam_pos_start = e_hdr_len + len(spec["q2e_keep"])
                e_seam_out = e4b_model(
                    input_ids=torch.tensor([e_p_ids[-e_seam:]], dtype=torch.long, device=device),
                    position_ids=torch.arange(e_seam_pos_start, e_seam_pos_start + e_seam, dtype=torch.long, device=device).unsqueeze(0),
                    past_key_values=DynamicCache(config=e4b_tc),
                    use_cache=True,
                )
                e_seam_cpu = _move_cache_tensors(e_seam_out.past_key_values, torch.device("cpu"), clone=False)
                del e_clean_out, e_seam_out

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

    # Pre-harvest Qwen3-8B (B=8 batched, lean CPU storage: store q_pre_suf + pre_body + nat_k_post? No: compute nat_post & q_rot on GPU!)
    q_o_cap: dict[int, torch.Tensor] = {}
    q_q_cap: dict[int, torch.Tensor] = {}
    q_oh_pre = [
        q3_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: q_o_cap.__setitem__(l_i, o))
        for li in QWEN3_LAYERS
    ]
    q_qh_pre = [
        q3_tm.layers[li].self_attn.q_norm.register_forward_hook(
            lambda _m, _i, o, l_i=li: q_q_cap.__setitem__(l_i, o.detach())
        )
        for li in QWEN3_LAYERS
    ]

    bank_bsz = 8
    try:
        with torch.no_grad():
            for b_start in range(0, len(bank_specs), bank_bsz):
                batch_specs = bank_specs[b_start : b_start + bank_bsz]
                q_o_cap.clear()
                q_q_cap.clear()
                inp_b, mask_b, pos_b = _pad_batch_right_full(
                    [s["q_p_ids"] + s["q_c_ids"] for s in batch_specs], q3_pad_id, device, q3_dtype
                )
                q_nat_b = q3_tm(
                    input_ids=inp_b,
                    attention_mask=mask_b,
                    position_ids=pos_b,
                    past_key_values=DynamicCache(config=q3_tc),
                    use_cache=True,
                )
                q_nll_ora_list = []
                dummy_h = torch.empty((1, 1, int(q3_tc.hidden_size)), dtype=torch.float32, device=device)
                for bi, spec in enumerate(batch_specs):
                    q_split = len(spec["q_p_ids"])
                    q_t_suf = len(spec["q_c_ids"]) - 1
                    q_last_h = q_nat_b.last_hidden_state[bi, q_split : q_split + q_t_suf, :].detach()
                    q_ora_logits = q3_model.lm_head(q_last_h).float()
                    q_targets = torch.tensor(spec["q_c_ids"][1:], dtype=torch.long, device=device)
                    q_nll_ora_list.append(F.cross_entropy(q_ora_logits, q_targets, reduction="none"))

                    q_seam_pos_start = len(spec["e2q_keep"])
                    q_mount_len = q_seam_pos_start + int(spec["q_seam"])
                    max_pos_q = max(q_split + len(spec["q_c_ids"]), q_mount_len + len(spec["q_c_ids"]))
                    all_pos_q = torch.arange(0, max_pos_q, dtype=torch.long, device=device).unsqueeze(0)
                    cos_q_all, sin_q_all = q3_tm.rotary_emb(dummy_h, all_pos_q)
                    cos_p = cos_q_all[0, :q_split].float()
                    sin_p = sin_q_all[0, :q_split].float()

                    spec["q_split"] = q_split
                    spec["q_t_suf"] = q_t_suf
                    spec["q_seam_pos_start"] = q_seam_pos_start
                    spec["q_mount_len"] = q_mount_len
                    spec["q_last_hidden"] = q_last_h.to(q3_dtype).cpu()
                    spec["q_cos_p"] = cos_p.to(torch.float16).cpu()
                    spec["q_sin_p"] = sin_p.to(torch.float16).cpu()
                    spec["q_cos_body"] = cos_q_all[0, : len(spec["e2q_keep"])].to(torch.float16).cpu()
                    spec["q_sin_body"] = sin_q_all[0, : len(spec["e2q_keep"])].to(torch.float16).cpu()
                    spec["q_cos_suf_nat"] = cos_q_all[0, q_split : q_split + q_t_suf].to(torch.float16).cpu()
                    spec["q_sin_suf_nat"] = sin_q_all[0, q_split : q_split + q_t_suf].to(torch.float16).cpu()
                    spec["q_cos_suf_hat"] = cos_q_all[0, q_mount_len : q_mount_len + q_t_suf].to(torch.float16).cpu()
                    spec["q_sin_suf_hat"] = sin_q_all[0, q_mount_len : q_mount_len + q_t_suf].to(torch.float16).cpu()

                    spec["q_o_ora"] = {
                        li: q_o_cap[li][bi, q_split : q_split + q_t_suf, :].detach().to(torch.float16).cpu()
                        for li in QWEN3_LAYERS
                    }
                    # q_norm output shape is (B, S, 32, 128); store unrotated q_pre_suf to save 50% CPU RAM
                    q_pre_suf_d: dict[int, torch.Tensor] = {}
                    q_pre_body_d: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    for li in QWEN3_LAYERS:
                        qt = q_q_cap[li][bi]
                        if qt.shape[0] != inp_b.shape[1]:
                            qt = qt.permute(1, 0, 2)
                        q_pre_suf_d[li] = qt[q_split : q_split + q_t_suf].detach().to(torch.float16).cpu()
                        k_post_p = q_nat_b.cache.layers[li].keys[bi, :, :q_split, :].detach().permute(1, 0, 2).float() if hasattr(q_nat_b, "cache") else q_nat_b.past_key_values.layers[li].keys[bi, :, :q_split, :].detach().permute(1, 0, 2).float()
                        v_p = (q_nat_b.cache if hasattr(q_nat_b, "cache") else q_nat_b.past_key_values).layers[li].values[bi, :, :q_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu()
                        k_pre_p = apply_rotary_pos_emb_torch(k_post_p, cos_p, sin_p, sign=-1.0).to(torch.float16).cpu()
                        q_pre_body_d[li] = (k_pre_p, v_p)
                    spec["q_pre_suf"] = q_pre_suf_d
                    spec["q_pre_body"] = q_pre_body_d
                    del q_ora_logits, q_targets
                del q_nat_b

                c_inp_b, c_mask_b, c_pos_b = _pad_batch_right_full(
                    [s["q_c_ids"] for s in batch_specs], q3_pad_id, device, q3_dtype
                )
                q_clean_b = q3_tm(
                    input_ids=c_inp_b,
                    attention_mask=c_mask_b,
                    position_ids=c_pos_b,
                    use_cache=False,
                )
                for bi, spec in enumerate(batch_specs):
                    q_t_suf = spec["q_t_suf"]
                    c_h = q_clean_b.last_hidden_state[bi, :q_t_suf, :].detach()
                    q_clean_logits = q3_model.lm_head(c_h).float()
                    q_targets = torch.tensor(spec["q_c_ids"][1:], dtype=torch.long, device=device)
                    q_nll_clean = F.cross_entropy(q_clean_logits, q_targets, reduction="none")
                    q_nll_ora = q_nll_ora_list[bi]
                    spec["q_w_t"] = compute_prefix_dependence_weights(
                        q_nll_clean, q_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                    ).cpu()
                    spec["q_pct_gt1"] = float(((q_nll_clean - q_nll_ora) > 1.0).float().mean().item() * 100.0)
                    del q_clean_logits, q_targets
                del q_clean_b, q_nll_ora_list

                for spec in batch_specs:
                    s_len = spec["q_seam"]
                    s_start = spec["q_seam_pos_start"]
                    s_out = q3_tm(
                        input_ids=torch.tensor([spec["q_p_ids"][-s_len:]], dtype=torch.long, device=device),
                        position_ids=torch.arange(s_start, s_start + s_len, dtype=torch.long, device=device).unsqueeze(0),
                        past_key_values=DynamicCache(config=q3_tc),
                        use_cache=True,
                    )
                    spec["q_seam_cache"] = _move_cache_tensors(s_out.past_key_values, torch.device("cpu"), clone=False)
                    del s_out
    finally:
        for h in q_oh_pre + q_qh_pre:
            h.remove()
    gc.collect()
    torch.cuda.empty_cache()
    _log(f"[Stage-1 Bank Ready] {len(bank_specs)} unaligned teacher items in {time.perf_counter() - t_bank:.1f}s")

    # ------------------------------------------------------------------
    # Stage-1 Loop: 500 BF16 -> Save Pre-QAT -> 300 Gentle 3-Bit QAT (4e-5 -> 1e-5)
    # Per-matrix RMS-scaled AdamW LR on pls_base so small-scale k_norm matrices
    # (e.g. E4B pls_read_k rms~0.0012) take the exact same relative step size
    # as large-scale matrices (e.g. E4B pls_write_k rms~0.183), eliminating drift.
    # ------------------------------------------------------------------
    res_params = e4b_spoke.residual_parameters() + q3_spoke.residual_parameters()
    base_params = e4b_spoke.pls_base_parameters() + q3_spoke.pls_base_parameters()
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
    _log(
        f"[Scale-Normalized PLS AdamW] {len(base_params)} PLS matrices | "
        f"w_rms min={min(base_w_rms_vals):.5f} max={max(base_w_rms_vals):.5f} | "
        f"rel_lr_bf16={cfg.pls_base_rel_lr_bf16:.2e} rel_lr_qat={cfg.pls_base_rel_lr_qat:.2e}"
    )
    all_trainable = res_params + base_params

    stage1_total = cfg.stage1_total_steps
    s1_hist: list[dict[str, float]] = []
    pct_gt_1_hist: list[float] = []
    bank_perm = rng.permutation(len(bank_specs))
    bank_cursor = 0
    t_s1 = time.perf_counter()

    # On <= 48 GB GPUs (e.g. A100-40GB), keep a frozen pinned CPU shadow for Qwen3 layers[16:]
    # so Direction 2 (E4B backward) runs with ~8 GiB extra VRAM headroom via 0ms offload + pinned reload.
    total_vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    use_q3_shadow_offload = total_vram_bytes < 50 * (1024 ** 3)
    q3_shadow_layers = tuple(range(16, QWEN3_NUM_LAYERS))
    q3_cpu_shadow: dict[int, dict[str, torch.Tensor]] = {}
    if use_q3_shadow_offload:
        t_sh = time.perf_counter()
        for li in q3_shadow_layers:
            assert len(list(q3_tm.layers[li].named_buffers())) == 0
            q3_cpu_shadow[li] = {
                n: p.detach().cpu().pin_memory()
                for n, p in q3_tm.layers[li].named_parameters()
            }
        _log(
            f"[Low-VRAM Mode] Activated pinned CPU shadow for Qwen3 layers[16..35] "
            f"(VRAM={total_vram_bytes / (1024**3):.1f} GiB) in {time.perf_counter() - t_sh:.2f}s"
        )

    q3_tail_on_gpu = True

    def _offload_q3_tail() -> None:
        nonlocal q3_tail_on_gpu
        if not use_q3_shadow_offload or not q3_tail_on_gpu:
            return
        for li in q3_shadow_layers:
            sh = q3_cpu_shadow[li]
            for n, p in q3_tm.layers[li].named_parameters():
                p.data = sh[n]
        q3_tail_on_gpu = False
        torch.cuda.empty_cache()

    def _reload_q3_tail() -> None:
        nonlocal q3_tail_on_gpu
        if not use_q3_shadow_offload or q3_tail_on_gpu:
            return
        for li in q3_shadow_layers:
            sh = q3_cpu_shadow[li]
            for n, p in q3_tm.layers[li].named_parameters():
                p.data = sh[n].to(device=device, non_blocking=True)
        torch.cuda.synchronize(device)
        q3_tail_on_gpu = True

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
            f"[v2.4.5 Hub-Lock Active] lambda_o_cos={cfg.lambda_o_cos:.2f} "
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
        cur_read_noise = (
            hub_read_noise_schedule(step, cfg.stage1_bf16_steps, cfg.stage1_qat_steps, hub_lock_cfg)
            if cfg.hub_lock
            else 0.0
        )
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

        e4b_spoke.train()
        q3_spoke.train()
        opt1.zero_grad(set_to_none=True)

        # --- Direction 1: E4B -> Hub -> Qwen3-8B ---
        _reload_q3_tail()
        e2q_keep = item["e2q_keep"]
        l_a = len(e2q_keep)
        q_c_ids = item["q_c_ids"]
        q_t_suf = item["q_t_suf"]
        q_split = item["q_split"]
        q_seam = item["q_seam"]
        q_ns_len = max(1, q_split - q_seam)
        q_mount_len = item["q_mount_len"]
        q_w_t = item["q_w_t"].to(device)

        e_pre_cut = {
            li: (item["e_pre_body"][li][0][e2q_keep].float().to(device), item["e_pre_body"][li][1][e2q_keep].float().to(device))
            for li in E4B_GLOBAL_LAYERS
        }
        q_cos_p = item["q_cos_p"].float().to(device)
        q_sin_p = item["q_sin_p"].float().to(device)
        q_cos_b = item["q_cos_body"].float().to(device)
        q_sin_b = item["q_sin_body"].float().to(device)
        q_cos_sn = item["q_cos_suf_nat"].float().to(device)
        q_sin_sn = item["q_sin_suf_nat"].float().to(device)
        q_cos_sh = item["q_cos_suf_hat"].float().to(device)
        q_sin_sh = item["q_sin_suf_hat"].float().to(device)

        with torch.no_grad():
            q_ora_logits = q3_model.lm_head(item["q_last_hidden"].to(device)).float()

        can_e2q = e4b_spoke.write_to_canonical(e_pre_cut, quantize_3bit_ste=in_qat)
        can_e2q_ref = (can_e2q[0].detach(), can_e2q[1].detach())
        can_e2q_read = inject_hub_read_noise(
            can_e2q,
            rel_std=cur_read_noise,
            rank_mix=hub_lock_cfg.read_noise_rank_mix,
            training=cfg.hub_lock,
        )
        q3_hat = q3_spoke.read_from_canonical(can_e2q_read)
        q3_seam_gpu = _move_cache_tensors(item["q_seam_cache"], device, clone=True)
        q3_mount_cache = _mount_qwen3_spliced_cache(
            q3_tc=q3_tc,
            seam_cache=q3_seam_gpu,
            transferred_kv=q3_hat,
            hdr_kv=None,
            cos_body=q_cos_b,
            sin_body=q_sin_b,
            model_dtype=q3_dtype,
            device=device,
        )

        q_o_cap.clear()
        q_oh_m = [
            q3_tm.layers[li].self_attn.o_proj.register_forward_hook(lambda _m, _i, o, l_i=li: q_o_cap.__setitem__(l_i, o))
            for li in QWEN3_LAYERS
        ]
        try:
            q_c_t = torch.tensor([q_c_ids], dtype=torch.long, device=device)
            q_pos = torch.arange(q_mount_len, q_mount_len + len(q_c_ids), dtype=torch.long, device=device).unsqueeze(0)
            q_cpos = torch.arange(q_mount_len, q_mount_len + len(q_c_ids), dtype=torch.long, device=device)
            q_sp_out = q3_tm(
                input_ids=q_c_t,
                attention_mask=None,
                position_ids=q_pos,
                cache_position=q_cpos,
                past_key_values=q3_mount_cache,
                use_cache=False,
            )
            q_o_mounted = {li: q_o_cap[li][0, :q_t_suf, :].float() for li in QWEN3_LAYERS}
        finally:
            for h in q_oh_m:
                h.remove()

        q_kl_mounted = _chunked_lm_head_weighted_kl(
            q_sp_out.last_hidden_state[0, :q_t_suf, :],
            q3_model.lm_head,
            q_ora_logits,
            q_w_t,
            softcap=None,
        )
        del q_sp_out
        with torch.no_grad():
            e_wrong_cut = _tile_slice_kv(wrong_item["e_pre_body"], E4B_GLOBAL_LAYERS, l_a)
            q3_hat_wrong = q3_spoke.read_from_canonical(e4b_spoke.write_to_canonical(e_wrong_cut, quantize_3bit_ste=in_qat))
            q_wrong_cache = _mount_qwen3_spliced_cache(
                q3_tc=q3_tc,
                seam_cache=q3_seam_gpu,
                transferred_kv=q3_hat_wrong,
                hdr_kv=None,
                cos_body=q_cos_b,
                sin_body=q_sin_b,
                model_dtype=q3_dtype,
                device=device,
            )
            q_wrong_out = q3_tm(
                input_ids=q_c_t,
                attention_mask=None,
                position_ids=q_pos,
                cache_position=q_cpos,
                past_key_values=q_wrong_cache,
                use_cache=False,
            )
            q_kl_wrong = _chunked_lm_head_weighted_kl(
                q_wrong_out.last_hidden_state[0, :q_t_suf, :],
                q3_model.lm_head,
                q_ora_logits,
                q_w_t,
                softcap=None,
            )
            del q_wrong_out, q_wrong_cache, q3_hat_wrong, e_wrong_cut

        q_lkl_contrast = wrong_cartridge_contrastive_kl_margin_loss(
            q_kl_mounted,
            q_kl_wrong.detach(),
            margin=cfg.contrastive_margin,
            lambda_margin=cfg.lambda_contrastive_margin,
        )

        q_pre_ns = {
            li: (
                item["q_pre_body"][li][0][:q_ns_len].float().to(device),
                item["q_pre_body"][li][1][:q_ns_len].float().to(device),
            )
            for li in QWEN3_LAYERS
        }
        q3_self_hat = q3_spoke.read_from_canonical(q3_spoke.write_to_canonical(q_pre_ns, quantize_3bit_ste=in_qat))
        q_w_norm = q_w_t.sum().clamp_min(1.0)
        q_wo = torch.zeros((), device=device)
        q_ocos = torch.zeros((), device=device)
        q_vconc = torch.zeros((), device=device)
        q_vratio_acc = 0.0

        for li in QWEN3_LAYERS:
            kh_p, vh_p = q3_hat[li]
            kp_p = apply_rotary_pos_emb_torch(kh_p, q_cos_b, q_sin_b, sign=+1.0)
            sk = q3_seam_gpu.layers[li].keys.detach()[0].permute(1, 0, 2).float()
            sv = q3_seam_gpu.layers[li].values.detach()[0].permute(1, 0, 2).float()

            k_pre_full = item["q_pre_body"][li][0].float().to(device)
            v_nat_full = item["q_pre_body"][li][1].float().to(device)
            k_nat_full = apply_rotary_pos_emb_torch(k_pre_full, q_cos_p, q_sin_p, sign=+1.0)

            q_pre_s = item["q_pre_suf"][li].float().to(device)
            q_suf_nat = apply_rotary_pos_emb_torch(q_pre_s, q_cos_sn, q_sin_sn, sign=+1.0)
            q_suf_hat = apply_rotary_pos_emb_torch(q_pre_s, q_cos_sh, q_sin_sh, sign=+1.0)

            wo_l, vc_l, vc_r = _layer_wo_and_vconc_checkpointed(
                q_suf_hat,
                kp_p,
                vh_p,
                sk,
                sv,
                q_suf_nat,
                k_nat_full,
                v_nat_full,
                q3_wo[li],
                q_w_t,
                q3_scales[li],
                q3_self_hat[li][1],
                q_pre_ns[li][1],
                0,
                q_ns_len,
            )
            q_wo = q_wo + wo_l
            q_vconc = q_vconc + vc_l
            q_vratio_acc += float(vc_r.item())
            q_o_ref_li = item["q_o_ora"][li].float().to(device)
            q_ocos = q_ocos + (((1.0 - F.cosine_similarity(q_o_mounted[li], q_o_ref_li, dim=-1)) * q_w_t).sum() / q_w_norm)

        n_qv = float(QWEN3_NUM_LAYERS)
        loss_e2q = (
            cfg.lambda_logit_kl * q_lkl_contrast
            + cfg.lambda_coupled_wo * (q_wo / n_qv)
            + cfg.lambda_v_conc * (q_vconc / n_qv)
            + cfg.lambda_o_cos * (q_ocos / n_qv)
        )
        (0.5 * loss_e2q).backward()
        loss_e2q_val = float(loss_e2q.item())
        q_kl_m_val = float(q_kl_mounted.item())
        q_kl_w_val = float(q_kl_wrong.item())
        del (
            can_e2q,
            can_e2q_read,
            q3_mount_cache,
            q3_seam_gpu,
            q_o_mounted,
            q_ora_logits,
            q3_hat,
            q3_self_hat,
            q_pre_ns,
            loss_e2q,
            q_lkl_contrast,
            q_kl_mounted,
            q_kl_wrong,
            q_wo,
            q_vconc,
            q_ocos,
        )
        torch.cuda.empty_cache()

        # --- Direction 2: Qwen3-8B -> Hub -> E4B ---
        _offload_q3_tail()
        q2e_keep = item["q2e_keep"]
        l_b = len(q2e_keep)
        e_c_ids = item["e_c_ids"]
        e_t_suf = item["e_t_suf"]
        e_split = item["e_split"]
        e_seam = item["e_seam"]
        e_ns_len = max(1, e_split - e_hdr_len - e_seam)
        e_mount_len = item["e_mount_len"]
        e_w_t = item["e_w_t"].to(device)

        q_pre_cut = {
            li: (item["q_pre_body"][li][0][q2e_keep].float().to(device), item["q_pre_body"][li][1][q2e_keep].float().to(device))
            for li in QWEN3_LAYERS
        }
        e_pre_ns = {
            li: (item["e_pre_body"][li][0][:e_ns_len].float().to(device), item["e_pre_body"][li][1][:e_ns_len].float().to(device))
            for li in E4B_GLOBAL_LAYERS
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

        can_q2e = q3_spoke.write_to_canonical(q_pre_cut, quantize_3bit_ste=in_qat)
        can_q2e_read = inject_hub_read_noise(
            can_q2e,
            rel_std=cur_read_noise,
            rank_mix=hub_lock_cfg.read_noise_rank_mix,
            training=cfg.hub_lock,
        )
        e4b_hat = e4b_spoke.read_from_canonical(can_q2e_read)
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

        e_softcap = e4b_model.config.get_text_config().final_logit_softcapping
        e_kl_mounted = _chunked_lm_head_weighted_kl(
            e_sp_out.last_hidden_state[0, :e_t_suf, :],
            e4b_model.lm_head,
            e_ora_logits,
            e_w_t,
            softcap=e_softcap,
        )
        del e_sp_out
        with torch.no_grad():
            q_wrong_cut = _tile_slice_kv(wrong_item["q_pre_body"], QWEN3_LAYERS, l_b)
            e4b_hat_wrong = e4b_spoke.read_from_canonical(q3_spoke.write_to_canonical(q_wrong_cut, quantize_3bit_ste=in_qat))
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
            del e_wrong_out, e_wrong_cache, e4b_hat_wrong, q_wrong_cut, e_ora_logits

        e_lkl_contrast = wrong_cartridge_contrastive_kl_margin_loss(
            e_kl_mounted,
            e_kl_wrong.detach(),
            margin=cfg.contrastive_margin,
            lambda_margin=cfg.lambda_contrastive_margin,
        )

        e4b_self_hat = e4b_spoke.read_from_canonical(e4b_spoke.write_to_canonical(e_pre_ns, quantize_3bit_ste=in_qat))
        e_w_norm = e_w_t.sum().clamp_min(1.0)
        e_wo = torch.zeros((), device=device)
        e_ocos = torch.zeros((), device=device)
        e_vconc = torch.zeros((), device=device)
        e_vratio_acc = 0.0
        for li in E4B_GLOBAL_LAYERS:
            kh, vh = e4b_hat[li]
            kp = apply_rotary_pos_emb_torch(kh, e_cos_b, e_sin_b, sign=+1.0)
            kh_h, vh_h = e_pre_hdr[li]
            sk = e_seam_gpu.layers[li].keys.detach()[0].permute(1, 0, 2).float()
            sv = e_seam_gpu.layers[li].values.detach()[0].permute(1, 0, 2).float()
            kn_full, vn_full = e_nat_post[li]
            wo_l, vc_l, vc_r = _layer_wo_and_vconc_checkpointed(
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
                e4b_self_hat[li][1],
                e_pre_ns[li][1],
                e_hdr_len,
                e_ns_len,
                hdr_k=kh_h[0].permute(1, 0, 2).float(),
                hdr_v=vh_h[0].permute(1, 0, 2).float(),
            )
            e_wo = e_wo + wo_l
            e_vconc = e_vconc + vc_l
            e_vratio_acc += float(vc_r.item())
            e_ocos = e_ocos + (((1.0 - F.cosine_similarity(e_o_mounted[li], e_o_ora[li], dim=-1)) * e_w_t).sum() / e_w_norm)

        n_ev = float(len(E4B_GLOBAL_LAYERS))
        loss_q2e = (
            cfg.lambda_logit_kl * e_lkl_contrast
            + cfg.lambda_coupled_wo * (e_wo / n_ev)
            + cfg.lambda_v_conc * (e_vconc / n_ev)
            + cfg.lambda_o_cos * (e_ocos / n_ev)
        )
        g_diag: dict[str, float] = {"gauge_loss": 0.0, "gauge_cos_k": 0.0, "gauge_angle_deg_k": 90.0}
        if cfg.hub_lock:
            loss_moment = compute_unaligned_moment_tether(can_q2e, can_e2q_ref)
            loss_q2e = loss_q2e + hub_lock_cfg.lambda_moment_tether * loss_moment
            if gauge_bank is not None and int(gauge_bank["e4b_k"].shape[0]) > 0:
                n_gb = int(gauge_bank["e4b_k"].shape[0])
                g_bsz = min(int(hub_lock_cfg.gauge_batch_size), n_gb)
                g_idx = torch.from_numpy(rng.choice(n_gb, size=g_bsz, replace=False))
                g_e4b_kv = _flat_batch_to_kv_dict(
                    gauge_bank["e4b_k"][g_idx], gauge_bank["e4b_v"][g_idx], E4B_GLOBAL_LAYERS, 2, 512
                )
                g_q3_kv = _flat_batch_to_kv_dict(
                    gauge_bank["q3_k"][g_idx],
                    gauge_bank["q3_v"][g_idx],
                    QWEN3_LAYERS,
                    QWEN3_NUM_KV_HEADS,
                    QWEN3_HEAD_DIM,
                )
                g_w_tok = gauge_bank["w_tok"][g_idx].to(device)
                with torch.no_grad():
                    can_e_anchor = e4b_spoke.write_to_canonical(g_e4b_kv, quantize_3bit_ste=in_qat)
                can_q_align = q3_spoke.write_to_canonical(g_q3_kv, quantize_3bit_ste=in_qat)
                loss_gauge, g_diag = compute_hub_gauge_lock_loss(
                    can_q_align,
                    can_e_anchor,
                    token_weights=g_w_tok,
                    cfg=hub_lock_cfg,
                )
                loss_q2e = loss_q2e + loss_gauge
                del g_e4b_kv, g_q3_kv, g_w_tok, can_e_anchor, can_q_align, loss_gauge
            del loss_moment
        (0.5 * loss_q2e).backward()
        loss_q2e_val = float(loss_q2e.item())
        e_kl_m_val = float(e_kl_mounted.item())
        e_kl_w_val = float(e_kl_wrong.item())
        del (
            can_e2q_ref,
            can_q2e,
            can_q2e_read,
            e_seam_gpu,
            e_o_mounted,
            e4b_hat,
            e4b_self_hat,
            loss_q2e,
            e_lkl_contrast,
            e_kl_mounted,
            e_kl_wrong,
            e_wo,
            e_vconc,
            e_ocos,
        )

        torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
        opt1.step()
        e4b_spoke.clamp_fc2_()
        q3_spoke.clamp_fc2_()

        step_l = 0.5 * (loss_e2q_val + loss_q2e_val)
        step_kl_m = 0.5 * (q_kl_m_val + e_kl_m_val)
        step_kl_w = 0.5 * (q_kl_w_val + e_kl_w_val)
        step_vratio = 0.5 * ((q_vratio_acc / n_qv) + (e_vratio_acc / n_ev))
        pct_gt_1_hist.append(0.5 * (item["q_pct_gt1"] + item["e_pct_gt1"]))
        s1_hist.append(
            {
                "loss": step_l,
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
                f"| E2Q kl={q_kl_m_val:.3f}/{q_kl_w_val:.3f} | Q2E kl={e_kl_m_val:.3f}/{e_kl_w_val:.3f} "
                f"| v_conc={step_vratio:.4f} | g_ang={g_diag['gauge_angle_deg_k']:.1f}deg rn={cur_read_noise:.3f} "
                f"({time.perf_counter() - t_s1:.1f}s)"
            )

        if step == cfg.stage1_bf16_steps:
            torch.save(e4b_spoke.export_checkpoint(step=step, precision="bf16"), e4b_bf16_path)
            torch.save(q3_spoke.export_checkpoint(step=step, precision="bf16"), q3_bf16_path)
            if on_commit is not None:
                on_commit()
            _log(f"[Pre-QAT Checkpoints Saved + Committed] {e4b_bf16_path.name}, {q3_bf16_path.name}")

    torch.save(e4b_spoke.export_checkpoint(step=stage1_total, precision="3bit"), e4b_qat_path)
    torch.save(q3_spoke.export_checkpoint(step=stage1_total, precision="3bit"), q3_qat_path)
    if on_commit is not None:
        on_commit()
    _log(f"[Final 3-bit QAT Checkpoints Saved + Committed] {e4b_qat_path.name}, {q3_qat_path.name}")

    _reload_q3_tail()
    q3_cpu_shadow.clear()
    del bank_specs, gauge_bank, opt1, e4b_spoke, q3_spoke, e4b_wo_f32, q3_wo, e4b_gram, q3_gram, corpus
    gc.collect()
    torch.cuda.empty_cache()

    e4b_spokes = {
        "bf16": PLSResidualSpoke.from_checkpoint(torch.load(e4b_bf16_path, map_location="cpu", weights_only=False)),
        "3bit": PLSResidualSpoke.from_checkpoint(torch.load(e4b_qat_path, map_location="cpu", weights_only=False)),
    }
    q3_spokes = {
        "bf16": GroupedBandPLSResidualSpoke.from_checkpoint(torch.load(q3_bf16_path, map_location="cpu", weights_only=False)),
        "3bit": GroupedBandPLSResidualSpoke.from_checkpoint(torch.load(q3_qat_path, map_location="cpu", weights_only=False)),
    }

    train_summary = {
        "schema": "kvhawk.v243b_pls_e4b_qwen3/train_v1",
        "gpu_name": gpu_name,
        "deltanet_layers": 0,
        "nope_layers": 0,
        "looping": False,
        "hub_dim": cfg.hub_dim,
        "num_bands": cfg.num_bands,
        "qwen3_precheck": precheck_info,
        "e4b_meta": e4b_meta,
        "qwen3_meta": q3_meta,
        "phase0_e2q": phase0_e2q,
        "phase0_q2e": phase0_q2e,
        "stage1_loss_start": round(s1_hist[0]["loss"], 4),
        "stage1_loss_end": round(s1_hist[-1]["loss"], 4),
        "stage1_v_conc_ratio_start": round(s1_hist[0]["v_err_concentration_ratio"], 4),
        "stage1_v_conc_ratio_end": round(s1_hist[-1]["v_err_concentration_ratio"], 4),
        "stage1_mean_wt_pct_gt_1": round(float(np.mean(pct_gt_1_hist)), 2),
        "hub_lock": bool(cfg.hub_lock),
        "max_residual_out_scale": float(cfg.max_residual_out_scale),
        "lambda_o_cos": float(cfg.lambda_o_cos),
        "stage1_gauge_cos_k_end": round(float(s1_hist[-1].get("gauge_cos_k", 0.0)), 4),
        "stage1_gauge_angle_deg_k_end": round(float(s1_hist[-1].get("gauge_angle_deg_k", 90.0)), 2),
        "train_elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (output_dir / "v243b_pls_train_summary.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    if on_commit is not None:
        on_commit()

    eval_report = run_strict_crossfamily_eval_rev5(
        e4b_model=e4b_model,
        e4b_tok=e4b_tok,
        e4b_adapter=e4b_adapter,
        e4b_spokes=e4b_spokes,
        q3_model=q3_model,
        q3_tok=q3_tok,
        q3_spokes=q3_spokes,
        num_bands=cfg.num_bands,
        seam_tokens=cfg.seam_tokens,
        output_json=output_dir / "v243b_pls_strict_report.json",
        output_md=output_dir / "V243B_PLS_STRICT_REPORT.md",
        output_jsonl=output_dir / "v243b_pls_strict_examples.jsonl",
        device=device,
        on_commit=on_commit,
    )
    if on_commit is not None:
        on_commit()
    _log(f"Finished v2.4.3b in {time.perf_counter() - t_start:.1f}s | eval_status={eval_report['status']}")
    return {"train": train_summary, "eval": eval_report}


def main() -> None:
    p = argparse.ArgumentParser(description="KVHawk v2.4.3b 6-Band Cross-Covariance PLS Hub (E4B <-> Qwen3-8B)")
    p.add_argument("--dry-run-cpu", "--synthetic-dry-run", dest="dry_run_cpu", action="store_true")
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/v243b_pls_run"))
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--num-bands", type=int, default=HUB_NUM_BANDS)
    p.add_argument("--stage1-bank-size", type=int, default=256)
    p.add_argument("--stage1-bf16-steps", type=int, default=500)
    p.add_argument("--stage1-qat-steps", type=int, default=300)
    p.add_argument("--skip-prechecks", action="store_true")
    p.add_argument("--resume-from-step500", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume-dir", type=Path, default=None)
    p.add_argument("--hub-lock", dest="hub_lock", action="store_true", default=True)
    p.add_argument("--no-hub-lock", dest="hub_lock", action="store_false")
    p.add_argument("--lambda-o-cos", type=float, default=1.5)
    p.add_argument("--lambda-gauge", type=float, default=0.5)
    args = p.parse_args()

    if args.dry_run_cpu:
        run_synthetic_dry_run(output_json=args.output_json, output_dir=args.output_dir)
        return

    cfg = V243bTrainConfig(
        num_bands=int(args.num_bands),
        stage1_bank_size=int(args.stage1_bank_size),
        stage1_bf16_steps=int(args.stage1_bf16_steps),
        stage1_qat_steps=int(args.stage1_qat_steps),
        hub_lock=bool(args.hub_lock),
        lambda_o_cos=float(args.lambda_o_cos),
        lambda_gauge_mse=float(args.lambda_gauge),
        lambda_gauge_cos=float(args.lambda_gauge),
    )
    run_live_v243b(
        output_dir=args.output_dir,
        cfg=cfg,
        skip_prechecks=bool(args.skip_prechecks),
        resume_from_step500=bool(args.resume_from_step500),
        eval_only=bool(args.eval_only),
        resume_dir=args.resume_dir,
    )


if __name__ == "__main__":
    main()
