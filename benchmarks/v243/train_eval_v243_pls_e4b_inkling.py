#!/usr/bin/env python3
"""KVHawk v2.4.3 — Span-Aligned Cross-Covariance PLS Hub (`SVD(X_A^T X_B)`) +
Squared-Attention-Weighted V Concentration + Unaligned Suffix KL w/ `wrong_cartridge`
Contrastive Margin (`google/gemma-4-E4B-it <-> thinkingmachines/Inkling-2-Mini`).

Pure-attention cross-family pair (0 DeltaNet layers):
  - `google/gemma-4-E4B-it`: 4 global p-RoPE layers `(5, 11, 17, 23)` (`H_kv=2, D=512`, `4096d`)
    + 38 ephemeral SWA layers regenerated via 48-tok local seam.
  - `thinkingmachines/Inkling-2-Mini`: 8 global NoPE virtual layers `(5, 11, 17, 23, 29, 35, 41, 47)`
    (`H_kv=8, D=128`, `8192d`) w/ `self_attn.sink_proj` + 40 ephemeral SWA + sconv layers.

Architecture & Training:
  - Phase 0: Fit Span-Aligned Cross-Covariance PLS Hub (`SVD(X_A_norm^T X_B_norm / N)`) on
    shared UTF-8 byte-end boundaries, eliminating private single-model modes by construction.
    Evaluate ONLY true cross-family transfer `angle(K_B, K_hat_{A->B})` & `sigma_active_cross`
    on held-out val (zero self-roundtrip gating).
  - Phase 1 (Length-Agnostic Unaligned Stage-1, 0% `Utf8SpanLattice`):
    Initialize `PLSResidualSpoke` directly from PLS matrices + zero-init residual MLP (`fc2` clamped).
    Train purely on functional cross-model suffix readout:
      * `cont_ids` `logit_kl` + `wrong_cartridge` contrastive KL margin
      * Full-denominator unpooled `coupled_attn_output_wo_loss` (with Inkling `sink_proj`)
      * `attention_weighted_v_concentration_loss` (squared ground-truth target attention weights)
      * `500` BF16 steps (save pre-QAT) + `300` gentle 3-bit STE QAT steps (`4e-5 -> 1e-5`).
  - Phase 2: Wired directly into locked `v2.2.8-eval-rev5` (`3d34f0e0...7e33`, Track A
    `semantic_cf` `N=25`, Track B `code_qa` `kvh_XXXX`, `N=20` long MultiTurn+CF, `oracle_cont_kl`)
    with incremental per-bucket JSONL flush + `grade_v228_phase2.py`.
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
    KVLightHeader,
    KVLightPayload,
    PLSHubResult,
    Utf8SpanLattice,
    attention_weighted_v_concentration_loss,
    evaluate_true_cross_family_angle,
    extract_hf_token_byte_spans,
    fit_cross_covariance_pls_hub,
    wrong_cartridge_contrastive_kl_margin_loss,
)
from kvhawk.light.trickshot import apply_rotary_pos_emb_torch
from kvhawk.looped_kv_adapter import INKLING2_MINI_DEFAULT_CONFIG, LoopedKVGeometry

E4B_MODEL_ID = "google/gemma-4-E4B-it"
INKLING_MODEL_ID = "thinkingmachines/Inkling-2-Mini"

E4B_GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23)
INKLING_GLOBAL_VIRTUAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
INKLING_PHYS_CALL_TO_VIRTUAL: dict[int, tuple[int, ...]] = {
    5: (5,),
    11: (11, 29, 41),
    17: (17, 35, 47),
    23: (23,),
}
INKLING_VIRTUAL_TO_PHYS: dict[int, int] = {
    v: p for p, vs in INKLING_PHYS_CALL_TO_VIRTUAL.items() for v in vs
}

HUB_NUM_BANDS = 4
HUB_DIM = HUB_NUM_BANDS * CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM  # 2048

INKLING_CHAT_HEADER = (
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>"
)
INKLING_CHAT_QUERY_TRAILER = "<|end_message|><|message_model|><|content_text|>"
INKLING_CHAT_TURN2_PREFIX = "<|end_message|><|message_user|><|content_text|>"

EXPECTED_EVAL_REV5_SHA256 = "3d34f0e0df32f54dbf00b0969c3329e3183ce2085169c9556fabcec289767e33"


def _log(msg: str) -> None:
    print(f"[v243-pls {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class PLSHubTrainConfig:
    """Configuration for v2.4.3 Cross-Covariance PLS Hub + Unaligned Stage-1."""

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

    residual_hidden_dim: int = 384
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
    lambda_o_cos: float = 0.5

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


def _format_e4b_prefix_query(
    e4b_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    sentinel = "__KVHAWK_V243_SPLIT__"
    full_str = e4b_tok.apply_chat_template(
        [{"role": "user", "content": prefix_text + sentinel + query_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    sp = full_str.index(sentinel)
    prefix_str = full_str[:sp]
    query_str = full_str[sp + len(sentinel) :]
    assert prefix_str.endswith(prefix_text), "Gemma-4 prefix template must end with prefix_text"
    hdr_str = prefix_str[: len(prefix_str) - len(prefix_text)]
    p_ids, hdr_len, body_bspans = _extract_body_byte_spans(e4b_tok, hdr_str, prefix_text)
    q_ids = e4b_tok.encode(query_str, add_special_tokens=False)
    return p_ids, hdr_len, body_bspans, q_ids


def _format_inkling_prefix_query(
    ink_tok: Any,
    prefix_text: str,
    query_text: str,
) -> tuple[list[int], int, list[tuple[int, int]], list[int]]:
    p_ids, hdr_len, body_bspans = _extract_body_byte_spans(ink_tok, INKLING_CHAT_HEADER, prefix_text)
    q_ids = ink_tok.encode(query_text + INKLING_CHAT_QUERY_TRAILER, add_special_tokens=False)
    return p_ids, hdr_len, body_bspans, q_ids


def _build_inkling_turn2_ids(ink_tok: Any, query_text: str) -> list[int]:
    return ink_tok.encode(INKLING_CHAT_TURN2_PREFIX + query_text + INKLING_CHAT_QUERY_TRAILER, add_special_tokens=False)


# ---------------------------------------------------------------------------
# 1. Lazy-Torch PLSResidualSpoke (PLS Base + Clamped Zero-Init Residual MLP)
# ---------------------------------------------------------------------------


def _build_pls_spoke_class():
    """Construct `PLSResidualSpoke` lazily so module import stays lightweight."""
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
        """Cross-Covariance PLS Hub linear projection + clamped zero-init residual MLP."""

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
        def init_from_pls_hub(
            self,
            *,
            pls_k: PLSHubResult,
            pls_v: PLSHubResult,
            side: str,
        ) -> None:
            """Initialize `pls_write_*`, `pls_read_*`, and `mu_*` from fitted PLS hubs."""
            if side not in ("A", "B"):
                raise ValueError(f"side must be 'A' or 'B', got {side!r}")
            for kv, pls in (("k", pls_k), ("v", pls_v)):
                mu_arr = pls.mu_A if side == "A" else pls.mu_B
                w_wr = pls.W_A_to_hub if side == "A" else pls.W_B_to_hub  # (flat_dim, hub_dim)
                w_rd = pls.W_hub_to_A if side == "A" else pls.W_hub_to_B  # (hub_dim, flat_dim)
                assert w_wr.shape == (self.flat_dim, self.hub_dim), f"{w_wr.shape} != {(self.flat_dim, self.hub_dim)}"
                assert w_rd.shape == (self.hub_dim, self.flat_dim), f"{w_rd.shape} != {(self.hub_dim, self.flat_dim)}"
                getattr(self, f"mu_{kv}").copy_(torch.from_numpy(mu_arr.astype(np.float32)))
                getattr(self, f"pls_write_{kv}").weight.copy_(torch.from_numpy(w_wr.T.astype(np.float32)))
                getattr(self, f"pls_read_{kv}").weight.copy_(torch.from_numpy(w_rd.T.astype(np.float32)))
                # Scale read_mlp output to 2x target per-coord dynamic std so small-scale
                # k_norm tensors (e.g. E4B K) are never swamped; keep write_mlp at 1.0x hub scale.
                sig_side = float(pls.sigma_A if side == "A" else pls.sigma_B)
                coord_rms = max(sig_side / math.sqrt(float(self.flat_dim)), 1e-3)
                getattr(self, f"read_mlp_{kv}").out_scale.fill_(2.0 * coord_rms * self.out_scale)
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
                "schema": "kvhawk.v243_pls_spoke/v1",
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
                "schema": "kvhawk.v243_pls_spoke_ckpt/v1",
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
            """Map `{li: (k_seq, v_seq)}` (`(S, n_kv, d_head)`) -> `(can_k, can_v)` of shape `(num_bands, S, 4, 128)`."""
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
            """Map `(can_k, can_v)` (`(num_bands, S, 4, 128)`) -> `{li: (k_seq, v_seq)}`."""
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

    return PLSResidualSpoke


# ---------------------------------------------------------------------------
# 2. Unpooled Coupled W_O Loss (w/ Inkling `sink_proj`) & Ground-Truth Attention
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
    """Unpooled post-projection attention-output residual-write MSE + cosine loss.

    Also returns ground-truth target attention weights `p_nat` `(B, H_q, T_suf, S_nat)`
    (with `sink_proj` included in the softmax denominator when supplied) so
    `attention_weighted_v_concentration_loss` can re-use exact target attention weights.
    """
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
        if sk.ndim != 3 or tuple(sk.shape) != (b_sz, t_suf, n_q):
            raise ValueError(f"Expected sink_logits shape {(b_sz, t_suf, n_q)}, got {tuple(sk.shape)}")
        sk_4d = sk.permute(0, 2, 1).unsqueeze(-1)
        p_hat = F.softmax(torch.cat([logits_hat, sk_4d], dim=-1), dim=-1)[..., :-1]
        p_nat = F.softmax(torch.cat([logits_nat, sk_4d], dim=-1), dim=-1)[..., :-1]
    else:
        p_hat = F.softmax(logits_hat, dim=-1)
        p_nat = F.softmax(logits_nat, dim=-1)

    attn_hat = torch.einsum("bqts,bsqd->btqd", p_hat, vh_q).reshape(b_sz, t_suf, n_q * d_v)
    attn_nat = torch.einsum("bqts,bsqd->btqd", p_nat, vn_q).reshape(b_sz, t_suf, n_q * d_v)

    w_o_f = w_o.float().to(device=qh.device)
    if w_o_f.ndim != 2:
        raise ValueError(f"Expected 2D w_o tensor, got {tuple(w_o_f.shape)}")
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


# ---------------------------------------------------------------------------
# 3. Model Loaders (Pure-Attention Pair: E4B & Inkling-2-Mini, 0 DeltaNet)
# ---------------------------------------------------------------------------


def _assert_zero_deltanet_layers(model: Any, model_name: str) -> None:
    cfg = getattr(getattr(model, "model", model), "config", getattr(model, "config", None))
    layer_types = getattr(cfg, "layer_types", None) or []
    deltanet_hits = [
        lt for lt in layer_types if any(tok in str(lt).lower() for tok in ("deltanet", "linear_attention", "gated_delta"))
    ]
    if deltanet_hits:
        raise RuntimeError(f"Expected pure-attention pair (0 DeltaNet layers) for {model_name}, found {deltanet_hits}")


def load_inkling_bf16(
    model_id: str,
    device: Any,
    *,
    max_memory: dict[Any, str] | None = None,
) -> tuple[Any, Any, LoopedKVGeometry, dict[str, Any]]:
    import torch
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM

    dmap: Any = "auto" if max_memory is not None else {"": device}
    _log(f"Loading PURE BF16 {model_id} (device_map={dmap}, max_memory={max_memory})...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)

    experts_impl = "eager"
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": dmap,
        "low_cpu_mem_usage": True,
    }
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            model_id,
            experts_implementation="grouped_mm",
            **load_kwargs,
        )
        experts_impl = "grouped_mm"
    except Exception as exc:
        _log(f"Inkling grouped_mm fallback to eager: {exc}")
        model = Inkling2LoopForCausalLM.from_pretrained(
            model_id,
            **load_kwargs,
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_zero_deltanet_layers(model, model_id)

    geo = LoopedKVGeometry.from_hf_config(
        cfg.to_dict() if hasattr(cfg, "to_dict") else INKLING2_MINI_DEFAULT_CONFIG,
        model_id=model_id,
    )
    assert tuple(geo.full_attention_cache_indices()) == INKLING_GLOBAL_VIRTUAL_LAYERS
    vram_gib = (
        round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)
        if torch.cuda.is_available() and str(device) != "cpu"
        else 0.0
    )
    meta = {
        "model_id": model_id,
        "experts_implementation": experts_impl,
        "device_map": str(dmap),
        "vram_allocated_gib": vram_gib,
        "num_physical_layers": geo.num_physical_layers,
        "num_virtual_layers": geo.num_virtual_layers,
        "global_virtual_layers": list(INKLING_GLOBAL_VIRTUAL_LAYERS),
        "deltanet_layers": 0,
        "load_time_s": round(time.perf_counter() - t0, 2),
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tok, geo, meta


def _build_inkling_loss_banks(
    ink_model: Any,
    global_v_layers: tuple[int, ...],
) -> tuple[dict[int, Any], dict[int, Any], dict[int, float]]:
    import torch

    tm = getattr(ink_model, "model", ink_model)
    tc = tm.config
    n_q = int(getattr(tc, "num_attention_heads", 24))
    n_kv = int(getattr(tc, "num_key_value_heads", 8))
    d_head = int(getattr(tc, "head_dim", 128))
    g_size = n_q // n_kv

    gram_bank: dict[int, torch.Tensor] = {}
    w_o_bank: dict[int, torch.Tensor] = {}
    attn_scales: dict[int, float] = {}

    for v_idx in global_v_layers:
        phys_l = INKLING_VIRTUAL_TO_PHYS[v_idx]
        attn = tm.layers[phys_l].self_attn
        o_mod = attn.o_proj
        w_o = getattr(o_mod, "linear", o_mod).weight.detach()
        w_f = w_o.float().cpu()
        d_model = int(w_f.shape[0])
        w_4d = w_f.reshape(d_model, n_kv, g_size, d_head)
        gram = torch.einsum("mgqd,mgqk->gdk", w_4d, w_4d)
        traces = torch.einsum("gdd->g", gram).clamp(min=1e-12)
        gram = gram * (float(d_head) / traces[:, None, None])

        gram_bank[v_idx] = gram
        w_o_bank[v_idx] = w_o
        attn_scales[v_idx] = float(getattr(attn, "scaling", float(d_head) ** -0.5))
    return gram_bank, w_o_bank, attn_scales


def _make_inkling_hybrid_masks(
    q_len: int,
    full_past_len: int,
    swa_past_len: int,
    device: Any,
    dtype: Any,
    sliding_window: int = 1024,
) -> dict[str, Any]:
    """Additive float causal mask dict for Inkling-2-Mini `eager_attention_forward`."""
    import torch

    min_val = float(torch.finfo(dtype).min)

    def _causal_add(past_l: int, window: int | None = None) -> torch.Tensor:
        total_kv = past_l + q_len
        q_pos = torch.arange(past_l, total_kv, device=device).unsqueeze(1)
        k_pos = torch.arange(0, total_kv, device=device).unsqueeze(0)
        allowed = k_pos <= q_pos
        if window is not None:
            allowed = allowed & ((q_pos - k_pos) < int(window))
        mask = torch.zeros((q_len, total_kv), dtype=dtype, device=device)
        mask.masked_fill_(~allowed, min_val)
        return mask.unsqueeze(0).unsqueeze(0)

    # DynamicCache SlidingWindowLayer stores at most (sliding_window - 1) past tokens.
    swa_eff = (int(sliding_window) - 1) if int(swa_past_len) >= int(sliding_window) else int(swa_past_len)
    return {
        "full_attention": _causal_add(full_past_len, window=None),
        "sliding_attention": _causal_add(swa_eff, window=sliding_window),
        "linear_attention": None,
    }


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
    """Move or clone all tensors inside a `DynamicCache` (including `conv_states`) to `target_device`."""
    import torch

    out = copy.deepcopy(cache) if clone else cache
    for ly in out.layers:
        for attr in ("keys", "values", "_sliding_window_tensor", "cumulative_length_linear"):
            val = getattr(ly, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(ly, attr, val.detach().to(target_device))
        cs = getattr(ly, "conv_states", None)
        if isinstance(cs, dict):
            ly.conv_states = {
                k: (v.detach().to(target_device) if isinstance(v, torch.Tensor) else v) for k, v in cs.items()
            }
        elif isinstance(cs, list):
            ly.conv_states = [v.detach().to(target_device) if isinstance(v, torch.Tensor) else v for v in cs]
        if hasattr(ly, "device"):
            ly.device = target_device
    return out


def _pad_batch_right(
    seqs: Sequence[Sequence[int]],
    pad_id: int,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Right-pad variable-length token ID lists into `(input_ids, attention_mask, position_ids)`."""
    import torch

    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for b_idx, seq in enumerate(seqs):
        n = len(seq)
        if n > 0:
            inp[b_idx, :n] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[b_idx, :n] = 1
    pos = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
    return inp, mask, pos


def _slice_batch_cache_item(batch_cache: Any, batch_idx: int, batch_size: int) -> Any:
    """Slice one `batch_idx` out of a batched `DynamicCache` into a CPU `B=1` `DynamicCache`."""
    import torch

    cpu_dev = torch.device("cpu")
    out = copy.copy(batch_cache)
    new_layers = []

    def _slice_t(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 1 and int(t.shape[0]) == batch_size:
            return t[batch_idx : batch_idx + 1].detach().cpu().contiguous()
        return t.detach().cpu().clone()

    for ly in batch_cache.layers:
        ly_new = copy.copy(ly)
        for attr in ("keys", "values", "_sliding_window_tensor", "cumulative_length_linear"):
            val = getattr(ly, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(ly_new, attr, _slice_t(val))
        cs = getattr(ly, "conv_states", None)
        if isinstance(cs, dict):
            ly_new.conv_states = {k: (_slice_t(v) if isinstance(v, torch.Tensor) else copy.copy(v)) for k, v in cs.items()}
        elif isinstance(cs, list):
            ly_new.conv_states = [_slice_t(v) if isinstance(v, torch.Tensor) else copy.copy(v) for v in cs]
        for list_attr in ("is_conv_states_initialized", "has_previous_state", "conv_kernel_size"):
            lval = getattr(ly, list_attr, None)
            if isinstance(lval, list):
                setattr(ly_new, list_attr, list(lval))
        if hasattr(ly_new, "device"):
            ly_new.device = cpu_dev
        new_layers.append(ly_new)
    out.layers = new_layers
    return out


def _capture_inkling_static_header_kv(
    ink_model: Any,
    ink_tok: Any,
    device: Any,
) -> tuple[list[int], dict[int, tuple[Any, Any]]]:
    import torch
    from transformers.cache_utils import DynamicCache

    hdr_ids = ink_tok.encode(INKLING_CHAT_HEADER, add_special_tokens=False)
    tc = getattr(ink_model, "model", ink_model).config
    with torch.no_grad():
        inp = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        out = ink_model.model(input_ids=inp, cache=DynamicCache(config=tc), use_cache=True)
        c_out = out.cache
        hdr_kv = {
            v_idx: (c_out.layers[v_idx].keys.detach().clone(), c_out.layers[v_idx].values.detach().clone())
            for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
        }
    return hdr_ids, hdr_kv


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


def _mount_inkling_spliced_cache(
    *,
    seam_cache: Any,
    transferred_global_kv: dict[int, tuple[Any, Any]] | None,
    hdr_global_kv: dict[int, tuple[Any, Any]] | None,
    total_len: int,
    model_dtype: Any,
    device: Any,
    clone_cache: bool = True,
    splice_seam: bool = False,
) -> tuple[Any, int, int]:
    """Mount transferred Global NoPE KV onto Inkling's 48-layer cache, preserving 40 SWA+sconv layers."""
    import torch

    cache = _move_cache_tensors(seam_cache, device, clone=clone_cache)
    gset = set(INKLING_GLOBAL_VIRTUAL_LAYERS)
    seam_len = 0
    for v_idx, ly in enumerate(cache.layers):
        if v_idx not in gset:
            if getattr(ly, "keys", None) is not None:
                seam_len = max(seam_len, int(ly.keys.shape[2]))
            continue
        if transferred_global_kv is None:
            continue
        k_body, v_body = transferred_global_kv[v_idx]
        if not isinstance(k_body, torch.Tensor):
            k_body = torch.from_numpy(np.asarray(k_body, dtype=np.float32)).to(device=device)
            v_body = torch.from_numpy(np.asarray(v_body, dtype=np.float32)).to(device=device)
        k_body_4d = k_body.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
        v_body_4d = v_body.permute(1, 0, 2).unsqueeze(0).to(device=device, dtype=model_dtype)
        kh_t = vh_t = None
        if hdr_global_kv is not None and v_idx in hdr_global_kv:
            kh_hdr, vh_hdr = hdr_global_kv[v_idx]
            kh_t = kh_hdr.to(device=device, dtype=model_dtype)
            vh_t = vh_hdr.to(device=device, dtype=model_dtype)
        if splice_seam and getattr(ly, "keys", None) is not None and int(ly.keys.shape[2]) > 0:
            seam_k = ly.keys.detach().to(device=device, dtype=model_dtype)
            seam_v = ly.values.detach().to(device=device, dtype=model_dtype)
            parts_k = ([kh_t] if kh_t is not None else []) + [k_body_4d, seam_k]
            parts_v = ([vh_t] if vh_t is not None else []) + [v_body_4d, seam_v]
            ly.keys = torch.cat(parts_k, dim=2)
            ly.values = torch.cat(parts_v, dim=2)
        elif kh_t is not None and vh_t is not None:
            ly.keys = torch.cat([kh_t, k_body_4d], dim=2)
            ly.values = torch.cat([vh_t, v_body_4d], dim=2)
        else:
            ly.keys = k_body_4d
            ly.values = v_body_4d
        ly.dtype = model_dtype
        ly.device = device
        ly.is_initialized = True
        if hasattr(ly, "cumulative_length"):
            ly.cumulative_length = int(total_len)

    full_past = int(total_len) if transferred_global_kv is not None else int(seam_len)
    return cache, full_past, int(seam_len)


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
# 4. Strict Zero-Shot Cross-Family Evaluation (`v2.2.8-eval-rev5` + Flush)
# ---------------------------------------------------------------------------


def _greedy_decode_crossfamily(
    *,
    model: Any,
    tokenizer: Any,
    is_inkling: bool,
    prompt_ids: list[int],
    past_key_values: Any | None,
    position_offset: int,
    swa_past_len: int | None,
    max_new_tokens: int,
    device: Any,
    model_dtype: Any,
    return_state: bool = False,
    return_gen_ids: bool = False,
) -> Any:
    """KV-cached multi-token greedy decoder matching locked `v2.2.8-eval-rev5`."""
    import torch

    q_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    q_len = len(prompt_ids)
    full_past = int(position_offset)
    swa_past = full_past if swa_past_len is None else int(swa_past_len)

    def _build_mask(ql: int, fp: int, sp: int) -> Any:
        if is_inkling:
            return _make_inkling_hybrid_masks(ql, fp, sp, device, model_dtype)
        return _make_e4b_hybrid_mask_for_eval(ql, fp, sp, device)

    def _call_model(inp: Any, *, mask: Any, pos: Any, cpos: Any, cache_obj: Any) -> Any:
        if is_inkling:
            return model(
                input_ids=inp,
                attention_mask=mask,
                position_ids=pos,
                cache=cache_obj,
                use_cache=True,
                logits_to_keep=1,
            )
        return model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pos,
            cache_position=cpos,
            past_key_values=cache_obj,
            use_cache=True,
        )

    with torch.inference_mode():
        if past_key_values is not None:
            pos_ids = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device).unsqueeze(0)
            c_pos = torch.arange(full_past, full_past + q_len, dtype=torch.long, device=device)
            attn_mask = _build_mask(q_len, full_past, swa_past) if (is_inkling or swa_past != full_past) else None
            out = _call_model(q_t, mask=attn_mask, pos=pos_ids, cpos=c_pos, cache_obj=past_key_values)
        else:
            if is_inkling:
                out = model(input_ids=q_t, use_cache=True, logits_to_keep=1)
            else:
                out = model(input_ids=q_t, use_cache=True)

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
            for eot_tok in (
                "<end_of_turn>",
                "<turn|>",
                "<|content_model_end_sampling|>",
                "<|end_message|>",
            ):
                if specials is not None and eot_tok not in specials:
                    continue
                try:
                    tid = conv_fn(eot_tok)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eos_ids.add(int(tid))

        cur_cache = getattr(out, "cache", None)
        if cur_cache is None:
            cur_cache = getattr(out, "past_key_values", None)
        cur_pos = full_past + q_len
        cur_full_past = full_past + q_len
        cur_swa_past = swa_past + q_len
        gen_ids: list[int] = []
        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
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
                _build_mask(1, cur_full_past, cur_swa_past)
                if (cur_cache is not None and (is_inkling or cur_swa_past != cur_full_past))
                else None
            )
            step_out = _call_model(nxt_in, mask=step_mask, pos=p_id, cpos=c_pos, cache_obj=cur_cache)
            next_tok = int(torch.argmax(step_out.logits[0, -1, :]).item())
            next_c = getattr(step_out, "cache", None)
            if next_c is None:
                next_c = getattr(step_out, "past_key_values", cur_cache)
            cur_cache = next_c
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
    ink_model: Any,
    ink_tok: Any,
    ink_spokes: dict[str, Any],
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    output_json: Path,
    output_md: Path,
    output_jsonl: Path,
    device: Any,
    low_vram_mode: bool = False,
    ensure_e4b_resident_fn: Any | None = None,
) -> dict[str, Any]:
    """Evaluate BOTH `Inkling->E4B` & `E4B->Inkling` in `bf16` & `3bit` on locked `v2.2.8-eval-rev5`."""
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
    ink_model.eval()
    if ensure_e4b_resident_fn is not None:
        ensure_e4b_resident_fn(True)
    _, e4b_hdr_kv = _capture_e4b_static_header_kv(e4b_model, e4b_tok, device)
    e4b_hdr_kv_cpu = {li: (k.cpu(), v.cpu()) for li, (k, v) in e4b_hdr_kv.items()}
    if low_vram_mode and ensure_e4b_resident_fn is not None:
        ensure_e4b_resident_fn(False)
    _, ink_hdr_kv = _capture_inkling_static_header_kv(ink_model, ink_tok, device)

    e4b_tm = _get_text_model(e4b_model)
    e4b_tc = e4b_tm.config
    e4b_dtype = next(e4b_tm.parameters()).dtype
    ink_tm = getattr(ink_model, "model", ink_model)
    ink_tc = ink_tm.config
    ink_dtype = next(ink_tm.parameters()).dtype

    semantic_cf_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    all_tasks = (
        [("semantic_cf", t) for t in semantic_cf_tasks]
        + [("code_qa", t) for t in code_tasks]
        + [("multiturn", t) for t in mt_tasks]
    )

    # Pre-extract donor Pre-RoPE/NoPE tensors on CPU when low_vram_mode so donor model
    # does not need to stay on GPU while target model runs eval.
    donor_pre_cache_e4b: dict[str, tuple[list[tuple[int, int]], dict[int, tuple[np.ndarray, np.ndarray]]]] = {}
    donor_pre_cache_ink: dict[str, tuple[list[tuple[int, int]], dict[int, tuple[np.ndarray, np.ndarray]]]] = {}

    def _collect_unique_donor_texts() -> list[tuple[str, str]]:
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for idx, (fam, task) in enumerate(all_tasks):
            p_raw = task["prefix_text"]
            q_raw = task["turns"][0]["query_text"] if fam == "multiturn" else task["query_text"]
            if p_raw not in seen:
                seen.add(p_raw)
                out.append((p_raw, q_raw))
            if fam == "code_qa":
                p_cf, q_cf, _, _ = strict_eval.apply_counterfactual_nonce_swap(p_raw, q_raw, task["expected_answer"], seed=228 + idx)
            elif fam == "semantic_cf":
                p_cf, q_cf, _, _, _ = strict_eval.apply_semantic_counterfactual_swap(task, seed=228 + idx)
            else:
                p_cf, cf_t, _, _, _ = strict_eval.apply_multiturn_counterfactual_swap(task, seed=228 + idx)
                q_cf = cf_t[0]["query_text"]
            if p_cf not in seen:
                seen.add(p_cf)
                out.append((p_cf, q_cf))
        return out

    if low_vram_mode:
        unique_texts = _collect_unique_donor_texts()
        _log(f"[Low-VRAM Eval Prep] Pre-extracting {len(unique_texts)} unique donor prefixes onto CPU...")
        if ensure_e4b_resident_fn is not None:
            ensure_e4b_resident_fn(True)
        with torch.inference_mode():
            for p_u, q_u in unique_texts:
                sp_ids, s_hdr, s_bsp, _ = _format_e4b_prefix_query(e4b_tok, p_u, q_u)
                d_in = torch.tensor([sp_ids], dtype=torch.long, device=device)
                d_pre, _ = _extract_global_prerope_kv(e4b_model, e4b_adapter, E4B_GLOBAL_LAYERS, d_in)
                donor_pre_cache_e4b[p_u] = (
                    [(int(bs), int(be)) for bs, be in s_bsp],
                    {li: (d_pre[li][0][s_hdr:].astype(np.float16), d_pre[li][1][s_hdr:].astype(np.float16)) for li in E4B_GLOBAL_LAYERS},
                )
        if ensure_e4b_resident_fn is not None:
            ensure_e4b_resident_fn(False)

        with torch.inference_mode():
            for p_u, q_u in unique_texts:
                sp_ids, s_hdr, s_bsp, _ = _format_inkling_prefix_query(ink_tok, p_u, q_u)
                d_in = torch.tensor([sp_ids], dtype=torch.long, device=device)
                d_out = ink_model.model(input_ids=d_in, cache=DynamicCache(config=ink_tc), use_cache=True)
                d_c = d_out.cache
                donor_pre_cache_ink[p_u] = (
                    [(int(bs), int(be)) for bs, be in s_bsp],
                    {
                        v_idx: (
                            d_c.layers[v_idx].keys[0, :, s_hdr:, :].permute(1, 0, 2).to(torch.float16).cpu().numpy(),
                            d_c.layers[v_idx].values[0, :, s_hdr:, :].permute(1, 0, 2).to(torch.float16).cpu().numpy(),
                        )
                        for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                    },
                )
                del d_out, d_c
        _log("[Low-VRAM Eval Prep] Donor CPU caches ready.")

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
        tgt_is_inkling = dir_name == "E4B->Inkling"
        e4b_sp = e4b_spokes[precision_mode].to(device).eval()
        ink_sp = ink_spokes[precision_mode].to(device).eval()
        donor_model = e4b_model if tgt_is_inkling else ink_model
        donor_tok = e4b_tok if tgt_is_inkling else ink_tok
        donor_spoke = e4b_sp if tgt_is_inkling else ink_sp
        donor_cache_tag = f"{'e4b' if tgt_is_inkling else 'inkling'}:{precision_mode}"
        donor_id = E4B_MODEL_ID if tgt_is_inkling else INKLING_MODEL_ID
        donor_tok_family = "gemma4" if tgt_is_inkling else "inkling2"

        target_model = ink_model if tgt_is_inkling else e4b_model
        target_tok = ink_tok if tgt_is_inkling else e4b_tok
        target_spoke = ink_sp if tgt_is_inkling else e4b_sp
        target_globals = INKLING_GLOBAL_VIRTUAL_LAYERS if tgt_is_inkling else E4B_GLOBAL_LAYERS
        target_dtype = ink_dtype if tgt_is_inkling else e4b_dtype

        attn_captured: dict[int, torch.Tensor] = {}
        call_counts: dict[int, int] = {}
        capture_active = [False]
        hooks = []

        if tgt_is_inkling:
            for phys_l in (5, 11, 17, 23):
                o_mod = ink_tm.layers[phys_l].self_attn.o_proj

                def _make_ink_hook(pl: int):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                        if not capture_active[0]:
                            return
                        cidx = call_counts.get(pl, 0)
                        call_counts[pl] = cidx + 1
                        v_list = INKLING_PHYS_CALL_TO_VIRTUAL[pl]
                        if cidx < len(v_list):
                            attn_captured[v_list[cidx]] = out.detach().float().to(device)

                    return _hk

                hooks.append(o_mod.register_forward_hook(_make_ink_hook(phys_l)))
        else:
            for li in E4B_GLOBAL_LAYERS:
                o_mod = e4b_tm.layers[li].self_attn.o_proj

                def _make_e4b_hook(layer_i: int):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                        if capture_active[0]:
                            attn_captured[layer_i] = out.detach().float()

                    return _hk

                hooks.append(o_mod.register_forward_hook(_make_e4b_hook(li)))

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

                    if tgt_is_inkling:
                        dp_ids, d_hdr_len, d_bspans, _ = _format_e4b_prefix_query(donor_tok, p_txt, q_txt)
                        tp_ids, t_hdr_len, t_bspans, tq_ids = _format_inkling_prefix_query(target_tok, p_txt, q_txt)
                    else:
                        dp_ids, d_hdr_len, d_bspans, _ = _format_inkling_prefix_query(donor_tok, p_txt, q_txt)
                        tp_ids, t_hdr_len, t_bspans, tq_ids = _format_e4b_prefix_query(target_tok, p_txt, q_txt)

                    n_q = len(tq_ids)
                    exp_ids = target_tok.encode(exp, add_special_tokens=False)
                    decode_budget = max(48, len(exp_ids) + 4)
                    if is_mt:
                        t2_ids = (
                            _build_inkling_turn2_ids(target_tok, t2_txt)
                            if tgt_is_inkling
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
                                is_inkling=tgt_is_inkling,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=t1_budget,
                                device=device,
                                model_dtype=target_dtype,
                                return_state=True,
                                return_gen_ids=True,
                            )
                            pred = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_inkling=tgt_is_inkling,
                                prompt_ids=t2_ids,
                                past_key_values=cur_c,
                                position_offset=cur_pos,
                                swa_past_len=cur_swa,
                                max_new_tokens=decode_budget,
                                device=device,
                                model_dtype=target_dtype,
                            )
                        else:
                            pred, ora_gen_ids = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_inkling=tgt_is_inkling,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=decode_budget,
                                device=device,
                                model_dtype=target_dtype,
                                return_gen_ids=True,
                            )

                        oracle_cont_ids = list(ora_gen_ids[:48])
                        eval_ids = tq_ids + oracle_cont_ids
                        n_c = len(oracle_cont_ids)
                        full_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                        attn_captured.clear()
                        call_counts.clear()
                        capture_active[0] = True
                        with torch.inference_mode():
                            out = target_model(input_ids=full_t, use_cache=False)
                        capture_active[0] = False
                        o_start = len(tp_ids) + n_q - 1
                        o_end = o_start + n_c
                        logits_c = out.logits[0, o_start:o_end, :].detach().float().to(device)
                        o_stack = torch.stack([attn_captured[li][0, o_start:o_end, :] for li in target_globals], dim=0)
                        attn_captured.clear()
                        oracle_ref[idx] = (logits_c.cpu(), o_stack.cpu(), oracle_cont_ids)
                        arm_logits = logits_c
                        arm_o = o_stack
                        o_l = logits_c
                        o_attn_ref = o_stack
                    else:
                        if is_cf:
                            _, cf_gen_ids = _greedy_decode_crossfamily(
                                model=target_model,
                                tokenizer=target_tok,
                                is_inkling=tgt_is_inkling,
                                prompt_ids=tp_ids + tq_ids,
                                past_key_values=None,
                                position_offset=0,
                                swa_past_len=None,
                                max_new_tokens=t1_budget if is_mt else decode_budget,
                                device=device,
                                model_dtype=target_dtype,
                                return_gen_ids=True,
                            )
                            oracle_cont_ids = list(cf_gen_ids[:48])
                            eval_ids = tq_ids + oracle_cont_ids
                            n_c = len(oracle_cont_ids)
                            full_cf_t = torch.tensor([tp_ids + eval_ids], dtype=torch.long, device=device)
                            attn_captured.clear()
                            call_counts.clear()
                            capture_active[0] = True
                            with torch.inference_mode():
                                cf_out = target_model(input_ids=full_cf_t, use_cache=False)
                            capture_active[0] = False
                            o_start = len(tp_ids) + n_q - 1
                            o_end = o_start + n_c
                            o_l = cf_out.logits[0, o_start:o_end, :].detach().float().to(device)
                            o_attn_ref = torch.stack(
                                [attn_captured[li][0, o_start:o_end, :] for li in target_globals], dim=0
                            )
                            attn_captured.clear()
                        else:
                            o_logits_cpu, o_attn_cpu, oracle_cont_ids = oracle_ref[idx]
                            o_l = o_logits_cpu.to(device)
                            o_attn_ref = o_attn_cpu.to(device)
                            eval_ids = tq_ids + oracle_cont_ids
                            n_c = len(oracle_cont_ids)

                        c_start = n_q - 1
                        c_end = c_start + n_c
                        with strict_eval.ZeroPrefixLeakageGuard(
                            target_model,
                            seam_tokens=seam_tokens,
                            query_tokens=max(len(eval_ids), len(t2_ids)),
                            arm_name=arm_name,
                        ):
                            if arm_name == "no_context":
                                c_t = torch.tensor([eval_ids], dtype=torch.long, device=device)
                                attn_captured.clear()
                                call_counts.clear()
                                capture_active[0] = True
                                with torch.inference_mode():
                                    out_eval = target_model(input_ids=c_t, use_cache=False)
                                capture_active[0] = False
                                arm_logits = out_eval.logits[0, c_start:c_end, :].detach().float().to(device)
                                arm_o = torch.stack(
                                    [attn_captured[li][0, c_start:c_end, :] for li in target_globals], dim=0
                                )
                                attn_captured.clear()
                                gen_cache = None
                                pos_off = 0
                                swa_len: int | None = None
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
                                    pre_store = donor_pre_cache_e4b if tgt_is_inkling else donor_pre_cache_ink
                                    if w_txt in pre_store:
                                        bsp_norm, pre_dict = pre_store[w_txt]
                                        layers_d = E4B_GLOBAL_LAYERS if tgt_is_inkling else INKLING_GLOBAL_VIRTUAL_LAYERS
                                        d_pre_body = {
                                            li: (
                                                torch.from_numpy(pre_dict[li][0].astype(np.float32)).to(device),
                                                torch.from_numpy(pre_dict[li][1].astype(np.float32)).to(device),
                                            )
                                            for li in layers_d
                                        }
                                        with torch.inference_mode():
                                            can_k, can_v = donor_spoke.write_to_canonical(d_pre_body, quantize_3bit_ste=False)
                                        donor_wire_cache[ck] = (bsp_norm, can_k.float().cpu().numpy(), can_v.float().cpu().numpy())
                                        return donor_wire_cache[ck]

                                    d_in = torch.tensor([sp_tok_ids], dtype=torch.long, device=device)
                                    with torch.inference_mode():
                                        if tgt_is_inkling:
                                            d_pre_full, _ = _extract_global_prerope_kv(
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
                                            d_out = donor_model.model(
                                                input_ids=d_in, cache=DynamicCache(config=ink_tc), use_cache=True
                                            )
                                            d_c = d_out.cache
                                            d_pre_body = {
                                                v_idx: (
                                                    d_c.layers[v_idx].keys[0, :, s_h_len:, :].float().permute(1, 0, 2).to(device),
                                                    d_c.layers[v_idx].values[0, :, s_h_len:, :].float().permute(1, 0, 2).to(device),
                                                )
                                                for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                                            }
                                            del d_out, d_c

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
                                        if tgt_is_inkling:
                                            sp_ids, s_hdr_len, s_bspans, _ = _format_e4b_prefix_query(
                                                donor_tok, src_txt, q_txt
                                            )
                                        else:
                                            sp_ids, s_hdr_len, s_bspans, _ = _format_inkling_prefix_query(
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

                                hdr_kv_map = ink_hdr_kv if tgt_is_inkling else e4b_hdr_kv
                                first_g = INKLING_GLOBAL_VIRTUAL_LAYERS[0] if tgt_is_inkling else E4B_GLOBAL_LAYERS[0]
                                hdr_len_actual = int(hdr_kv_map[first_g][0].shape[2])
                                total_mount_len = (hdr_len_actual + n_donor_prefix + seam) if transferred is not None else seam
                                seam_ids_t = torch.tensor([tp_ids[-seam:]], dtype=torch.long, device=device)
                                seam_pos_start = (hdr_len_actual + n_donor_prefix) if transferred is not None else (len(tp_ids) - seam)
                                seam_pos_t = torch.arange(
                                    seam_pos_start, seam_pos_start + seam, dtype=torch.long, device=device
                                ).unsqueeze(0)

                                if tgt_is_inkling:
                                    with torch.inference_mode():
                                        seam_out = target_model(
                                            input_ids=seam_ids_t,
                                            position_ids=seam_pos_t,
                                            cache=DynamicCache(config=ink_tc),
                                            use_cache=True,
                                            logits_to_keep=1,
                                        )
                                    gen_cache, pos_off, swa_len = _mount_inkling_spliced_cache(
                                        seam_cache=seam_out.cache,
                                        transferred_global_kv=transferred,
                                        hdr_global_kv=ink_hdr_kv if transferred is not None else None,
                                        total_len=total_mount_len,
                                        model_dtype=ink_dtype,
                                        device=device,
                                        clone_cache=False,
                                        splice_seam=True,
                                    )
                                    swa_layers = {
                                        vi: (gen_cache.layers[vi].keys, gen_cache.layers[vi].values)
                                        for vi in range(len(gen_cache.layers))
                                        if vi not in set(INKLING_GLOBAL_VIRTUAL_LAYERS)
                                    }
                                    strict_eval.assert_ephemeral_local_states_clean(
                                        seam_tokens=seam_tokens,
                                        swa_layer_states=swa_layers,
                                        require_zero_initial=False,
                                    )
                                    del seam_out
                                else:
                                    with torch.inference_mode():
                                        seam_out = target_model(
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
                                if tgt_is_inkling:
                                    amask = _make_inkling_hybrid_masks(len(eval_ids), pos_off, swa_len, device, ink_dtype)
                                else:
                                    amask = (
                                        _make_e4b_hybrid_mask_for_eval(len(eval_ids), pos_off, swa_len, device)
                                        if swa_len != pos_off
                                        else None
                                    )
                                attn_captured.clear()
                                call_counts.clear()
                                capture_active[0] = True
                                with torch.inference_mode():
                                    if tgt_is_inkling:
                                        out_eval = target_model(
                                            input_ids=c_t,
                                            attention_mask=amask,
                                            position_ids=pos,
                                            cache=eval_cache,
                                            use_cache=False,
                                        )
                                    else:
                                        out_eval = target_model(
                                            input_ids=c_t,
                                            attention_mask=amask,
                                            position_ids=pos,
                                            cache_position=cpos,
                                            past_key_values=eval_cache,
                                            use_cache=False,
                                        )
                                capture_active[0] = False
                                arm_logits = out_eval.logits[0, c_start:c_end, :].detach().float().to(device)
                                arm_o = torch.stack(
                                    [attn_captured[li][0, c_start:c_end, :] for li in target_globals], dim=0
                                )
                                attn_captured.clear()
                                del eval_cache

                            if is_mt:
                                _, cur_c, cur_pos, _, cur_swa = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_inkling=tgt_is_inkling,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=t1_budget,
                                    device=device,
                                    model_dtype=target_dtype,
                                    return_state=True,
                                )
                                pred = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_inkling=tgt_is_inkling,
                                    prompt_ids=t2_ids,
                                    past_key_values=cur_c,
                                    position_offset=cur_pos,
                                    swa_past_len=cur_swa,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                    model_dtype=target_dtype,
                                )
                            else:
                                pred = _greedy_decode_crossfamily(
                                    model=target_model,
                                    tokenizer=target_tok,
                                    is_inkling=tgt_is_inkling,
                                    prompt_ids=tq_ids,
                                    past_key_values=gen_cache,
                                    position_offset=pos_off,
                                    swa_past_len=swa_len,
                                    max_new_tokens=decode_budget,
                                    device=device,
                                    model_dtype=target_dtype,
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
    for dir_name in ("E4B->Inkling", "Inkling->E4B"):
        if dir_name == "Inkling->E4B" and low_vram_mode:
            # Free Inkling completely (donor pre-cache is already on CPU) so E4B gets full VRAM
            try:
                del ink_model, ink_tm
            except NameError:
                pass
            gc.collect()
            torch.cuda.empty_cache()
            if ensure_e4b_resident_fn is not None:
                ensure_e4b_resident_fn(True)
            e4b_hdr_kv = {li: (k.to(device), v.to(device)) for li, (k, v) in e4b_hdr_kv_cpu.items()}
        oracle_ref_dir: dict[int, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
        static_cache_dir: dict[tuple[str, int], dict[str, Any]] = {}
        donor_wire_dir: dict[tuple[str, str], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}
        bf16_res = _eval_direction(dir_name, "bf16", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        bit3_res = _eval_direction(dir_name, "3bit", oracle_ref_dir, static_cache_dir, donor_wire_dir)
        for r in (bf16_res, bit3_res):
            for rec in r["arms"].values():
                if rec["soft_prompt_overfit_check"]["disqualified"]:
                    any_disq = True
        directions[dir_name] = {
            "bf16": bf16_res,
            "3bit": bit3_res,
            "bf16_vs_3bit_delta": strict_eval.compute_bf16_vs_3bit_delta(bf16_res, bit3_res),
        }

    latency_table = strict_eval.benchmark_context_scaling_latency(
        num_global_bands=int(e4b_spokes["3bit"].num_bands),
        target_layers=len(E4B_GLOBAL_LAYERS),
        spoke=e4b_spokes["3bit"].to(device),
        device=device,
        seam_tokens=seam_tokens,
    )
    report = {
        "schema": strict_eval.EVAL_SCHEMA_VERSION,
        "experiment": "v2.4.3-pls-hub-e4b-inkling",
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
# 5. Deterministic 0.00 CU CPU Dry-Run (`--dry-run-cpu`)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(output_json: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    """Deterministic 0.00 CU CPU dry-run exercising Phase 0, Phase 1, and Phase 2."""
    import tempfile
    import torch
    import torch.nn.functional as F
    from benchmarks.v228 import eval_kvlight_strict as strict_eval
    from benchmarks.v229.train_v229_trickshot import compute_prefix_dependence_weights, compute_weighted_logit_kl_loss
    from kvhawk.light.mlp_spoke import unit_sphere_3bit_ste

    t0 = time.perf_counter()
    _log("=== KVHawk v2.4.3 PLS Hub (E4B <-> Inkling): SYNTHETIC CPU DRY-RUN (0.00 CU) ===")
    eval_sha = verify_locked_strict_eval_sha()

    cfg = PLSHubTrainConfig(num_bands=2, residual_hidden_dim=64)  # lightweight 1024d hub on CPU dry-run
    hub_dim = cfg.hub_dim

    corpus = build_taskblind_continuation_corpus(min_tokens=1_500_000, seed=cfg.seed)
    assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

    # Phase 0 synthetic span-aligned PLS Hub check (shared signal S + 5x private P_A, P_B)
    rng = np.random.default_rng(cfg.seed)
    n_tr, n_val = 256, 96
    d_e4b, d_ink = 40, 48  # scaled-down dims (< n_val) for orthogonal split dry-run
    rank_dry = 12

    def _make_orth_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d_pa = d_e4b - rank_dry
        d_pb = d_ink - rank_dry
        raw = rng.standard_normal((n, rank_dry + d_pa + d_pb))
        raw -= raw.mean(axis=0, keepdims=True)
        q_all, _ = np.linalg.qr(raw)
        s_m = q_all[:, :rank_dry] * math.sqrt(float(n))
        pa_m = q_all[:, rank_dry : rank_dry + d_pa] * (5.0 * math.sqrt(float(n)))
        pb_m = q_all[:, rank_dry + d_pa :] * (5.0 * math.sqrt(float(n)))
        return s_m, pa_m, pb_m

    s_tr, pa_tr, pb_tr = _make_orth_split(n_tr)
    s_val, pa_val, pb_val = _make_orth_split(n_val)
    s_all = np.concatenate([s_tr, s_val], axis=0)
    p_a = np.concatenate([pa_tr, pa_val], axis=0)
    p_b = np.concatenate([pb_tr, pb_val], axis=0)

    x_a_k = np.concatenate([s_all, p_a], axis=1)
    x_b_k = np.concatenate([s_all, p_b], axis=1)
    x_a_v = np.concatenate([s_all * 0.8, p_a], axis=1)
    x_b_v = np.concatenate([s_all * 0.8, p_b], axis=1)

    pls_k = fit_cross_covariance_pls_hub(x_a_k[:n_tr], x_b_k[:n_tr], rank=rank_dry, ridge_reg=1e-4)
    pls_v = fit_cross_covariance_pls_hub(x_a_v[:n_tr], x_b_v[:n_tr], rank=rank_dry, ridge_reg=1e-4)

    k_hat_a2b = pls_k.reconstruct_A_to_B(x_a_k[n_tr:])
    k_hat_b2a = pls_k.reconstruct_B_to_A(x_b_k[n_tr:])
    cross_a2b = evaluate_true_cross_family_angle(x_b_k[n_tr:, :rank_dry], k_hat_a2b[:, :rank_dry])
    cross_b2a = evaluate_true_cross_family_angle(x_a_k[n_tr:, :rank_dry], k_hat_b2a[:, :rank_dry])
    assert cross_a2b["angle_deg"] < 5.0 and cross_b2a["angle_deg"] < 5.0, (cross_a2b, cross_b2a)
    assert "centered_angle_deg" in cross_a2b and "centered_r2_k" in cross_a2b and "dc_only_angle_deg" in cross_a2b
    assert cross_a2b["centered_angle_deg"] < 5.0 and cross_a2b["centered_r2_k"] > 0.95
    _log(
        f"Phase 0 PLS dry-run cross angles: "
        f"A->B={cross_a2b['angle_deg']:.3f}deg (centered={cross_a2b['centered_angle_deg']:.3f}deg R2={cross_a2b['centered_r2_k']:.3f}) | "
        f"B->A={cross_b2a['angle_deg']:.3f}deg (centered={cross_b2a['centered_angle_deg']:.3f}deg R2={cross_b2a['centered_r2_k']:.3f})"
    )

    # Phase 1 synthetic spoke & unaligned Stage-1 step (0% Utf8SpanLattice)
    PLSResidualSpoke = _build_pls_spoke_class()
    # Construct well-conditioned synthetic PLS hub matrices at full E4B (4096) <-> Inkling (8192) dims
    # without running a slow 4096x8192 dense SVD on CPU (exact SVD is verified above & in unit tests).
    w_a2h = (rng.standard_normal((4096, hub_dim)) / math.sqrt(4096.0)).astype(np.float32)
    w_b2h = (rng.standard_normal((8192, hub_dim)) / math.sqrt(8192.0)).astype(np.float32)
    pls_k_big = PLSHubResult(
        rank=hub_dim,
        effective_rank=hub_dim,
        d_a=4096,
        d_b=8192,
        n_samples=256,
        mu_A=np.zeros(4096, dtype=np.float32),
        mu_B=np.zeros(8192, dtype=np.float32),
        sigma_A=1.0,
        sigma_B=1.0,
        singular_values=np.ones(hub_dim, dtype=np.float32),
        U_A=np.zeros((4096, 0), dtype=np.float32),
        V_B=np.zeros((8192, 0), dtype=np.float32),
        W_A_to_hub=w_a2h,
        W_hub_to_B=w_b2h.T.copy(),
        W_B_to_hub=w_b2h,
        W_hub_to_A=w_a2h.T.copy(),
    )
    pls_v_big = pls_k_big

    e4b_spoke = PLSResidualSpoke(
        family="E4B",
        model_id=E4B_MODEL_ID,
        layers=E4B_GLOBAL_LAYERS,
        n_kv=2,
        d_head=512,
        num_bands=cfg.num_bands,
        hidden_dim=cfg.residual_hidden_dim,
        fc2_clamp=cfg.fc2_clamp,
    )
    ink_spoke = PLSResidualSpoke(
        family="Inkling",
        model_id=INKLING_MODEL_ID,
        layers=INKLING_GLOBAL_VIRTUAL_LAYERS,
        n_kv=8,
        d_head=128,
        num_bands=cfg.num_bands,
        hidden_dim=cfg.residual_hidden_dim,
        fc2_clamp=cfg.fc2_clamp,
    )
    e4b_spoke.init_from_pls_hub(pls_k=pls_k_big, pls_v=pls_v_big, side="A")
    ink_spoke.init_from_pls_hub(pls_k=pls_k_big, pls_v=pls_v_big, side="B")

    # Verify cut_donor_prefix_at_seam_byte (0% Utf8SpanLattice in Stage-1)
    d_bsp = [(0, 4), (4, 9), (9, 13), (13, 18), (18, 25)]
    keep_idx = cut_donor_prefix_at_seam_byte(d_bsp, 14)
    assert keep_idx == [0, 1, 2]

    torch.manual_seed(cfg.seed)
    l_a, l_b, seam_len, t_suf = 11, 15, 4, 6
    e_pre_cut = {li: (torch.randn(l_a, 2, 512), torch.randn(l_a, 2, 512)) for li in E4B_GLOBAL_LAYERS}
    i_pre_ns = {vi: (torch.randn(l_b, 8, 128), torch.randn(l_b, 8, 128)) for vi in INKLING_GLOBAL_VIRTUAL_LAYERS}

    can_e2i = e4b_spoke.write_to_canonical(e_pre_cut, quantize_3bit_ste=True)
    ink_hat = ink_spoke.read_from_canonical(can_e2i)
    assert ink_hat[23][0].shape == (l_a, 8, 128)

    # Spliced [transferred_donor_prefix (L_a) | native_seam (seam_len)] + sink_proj
    q_ink = torch.randn(t_suf, 24, 128)
    sink_ink = torch.randn(t_suf, 24)
    k_seam = torch.randn(seam_len, 8, 128)
    v_seam = torch.randn(seam_len, 8, 128)
    k_sp = torch.cat([ink_hat[23][0], k_seam], dim=0)
    v_sp = torch.cat([ink_hat[23][1], v_seam], dim=0)
    k_nat_full = torch.cat([i_pre_ns[23][0], k_seam], dim=0)
    v_nat_full = torch.cat([i_pre_ns[23][1], v_seam], dim=0)
    w_o_ink = torch.randn(64, 24 * 128) / math.sqrt(24 * 128)
    w_t = compute_prefix_dependence_weights(torch.rand(t_suf) * 2.0 + 1.0, torch.rand(t_suf) * 0.5)

    l_wo, p_nat_ink = unpooled_coupled_attn_output_wo_loss(
        q_ink,
        k_sp,
        v_sp,
        q_ink,
        k_nat_full,
        v_nat_full,
        w_o_ink,
        sink_logits=sink_ink,
        token_weights=w_t,
    )
    # Self-reconstruction V concentration on native prefix using ground-truth target attention weights
    can_ink_self = ink_spoke.write_to_canonical(i_pre_ns, quantize_3bit_ste=True)
    ink_self_hat = ink_spoke.read_from_canonical(can_ink_self)
    l_vconc, vconc_diag = attention_weighted_v_concentration_loss(
        p_nat_ink[:, :, :, :l_b],
        ink_self_hat[23][1],
        i_pre_ns[23][1],
        w_o_ink,
    )
    assert "v_err_concentration_ratio" in vconc_diag

    # Wrong-cartridge contrastive KL margin
    logits_m = torch.randn(t_suf, 64, requires_grad=True)
    logits_w = torch.randn(t_suf, 64)
    logits_ora = torch.randn(t_suf, 64)
    kl_m = compute_weighted_logit_kl_loss(logits_m, logits_ora, w_t)
    kl_w = compute_weighted_logit_kl_loss(logits_w, logits_ora, w_t)
    l_contrast = wrong_cartridge_contrastive_kl_margin_loss(kl_m, kl_w.detach(), margin=cfg.contrastive_margin)

    total_dry = l_wo + l_vconc + l_contrast
    total_dry.backward()
    e4b_spoke.clamp_fc2_()
    ink_spoke.clamp_fc2_()

    # Verify fc2 weights stayed within clamp and checkpoint roundtrip preserves config
    for kv in ("k", "v"):
        assert float(getattr(ink_spoke, f"write_mlp_{kv}").fc2.weight.abs().max().item()) <= cfg.fc2_clamp + 1e-7
    ckpt = ink_spoke.export_checkpoint(step=800, precision="3bit")
    reloaded = PLSResidualSpoke.from_checkpoint(ckpt)
    assert reloaded.config_dict() == ink_spoke.config_dict()

    # Verify Lock 4 wire packet + v2.2.8-eval-rev5 task builders + incremental flush + grade_v228_phase2
    can_k_np = can_e2i[0].detach().numpy()
    can_v_np = can_e2i[1].detach().numpy()
    hdr = KVLightHeader(
        global_band_indices=tuple(range(cfg.num_bands)),
        num_slots=l_a,
        local_seam_tokens=cfg.seam_tokens,
        pooling_mode="last_subword",
        donor_model_id=E4B_MODEL_ID,
        donor_tokenizer_id="gemma4",
    )
    raw_bytes = KVLightPayload.pack_from_float(can_k_np, can_v_np, hdr).to_bytes()
    uk, uv = KVLightPayload.from_bytes(raw_bytes).unpack_to_float()
    pkt = strict_eval.build_strict_wire_packet([(i * 4, (i + 1) * 4) for i in range(l_a)], uk, uv)
    strict_eval.validate_wire_packet(pkt)

    sem_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    code_tasks = strict_eval.build_unseen_repo_code_qa_tasks(max_tasks=30)
    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    assert len(sem_tasks) == 25 and len(mt_tasks) == 20 and len(code_tasks) >= 10

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_p = Path(tmpd)
        jsonl_p = tmp_p / "dry_flush.jsonl"
        jsonl_p.write_text("", encoding="utf-8")
        sample_rows = []
        for arm, m_kl, m_em in (("mounted", 0.4, 1.0), ("wrong_cartridge", 2.1, 0.0), ("seam_only", 1.8, 0.0)):
            for i in range(6):
                sample_rows.append(
                    {
                        "example_id": f"semantic_cf:t{i}",
                        "track": "track_a_semantic_cf",
                        "arm": arm,
                        "direction": "E4B->Inkling:3bit",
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
        "schema": "kvhawk.v243_pls_e4b_inkling/dry_run",
        "status": "PASS",
        "compute_units": 0.0,
        "eval_rev5_sha256": eval_sha,
        "corpus_tokens": corpus["total_tokens"],
        "phase0_cross_a2b": cross_a2b,
        "phase0_cross_b2a": cross_b2a,
        "v_err_concentration_ratio": vconc_diag["v_err_concentration_ratio"],
        "stage1_dry_loss": round(float(total_dry.item()), 4),
        "task_counts": {"semantic_cf": len(sem_tasks), "code_qa": len(code_tasks), "multiturn": len(mt_tasks)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "v243_dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"v2.4.3 CPU Dry-Run PASS in {report['elapsed_s']}s | ratio={vconc_diag['v_err_concentration_ratio']:.4f}")
    return report


# ---------------------------------------------------------------------------
# 6. Live GPU Training (Phase 0 + Phase 1) & Strict Eval (Phase 2)
# ---------------------------------------------------------------------------


def _inv_sqrt_spd_torch(mat: Any, reg: float) -> Any:
    """Symmetric regularized inverse square root `(M + reg * I)^{-1/2}` on CUDA float32."""
    import torch

    sym = 0.5 * (mat + mat.T)
    evals, evecs = torch.linalg.eigh(sym)
    evals_reg = torch.clamp(evals, min=0.0) + float(reg)
    inv_sqrt = torch.rsqrt(evals_reg)
    return (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T


def fit_cross_covariance_pls_hub_cuda(
    X_A: np.ndarray,
    X_B: np.ndarray,
    rank: int,
    ridge_reg: float = 1e-4,
    *,
    sv_rel_tol: float = 1e-4,
    eps: float = 1e-8,
    device: Any = None,
) -> PLSHubResult:
    """CUDA float32 Cross-Covariance PLS Hub fit (`SVD(X_A_norm^T X_B_norm / N)`).

    Matches `fit_cross_covariance_pls_hub` mathematically while executing matmuls,
    SVD, and ridge solves on CUDA float32 for <5s Phase 0 fit.
    """
    import torch

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    arr_a = np.asarray(X_A)
    arr_b = np.asarray(X_B)
    if arr_a.ndim < 2 or arr_b.ndim < 2:
        raise ValueError(f"Expected 2D+ arrays (N, ...), got {arr_a.shape} and {arr_b.shape}")
    if arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError(f"Sample count mismatch: X_A has N={arr_a.shape[0]}, X_B has N={arr_b.shape[0]}")
    n = int(arr_a.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 span-aligned samples, got N={n}")

    req_rank = int(rank)
    if req_rank < 1:
        raise ValueError(f"rank must be >= 1, got {req_rank}")

    with torch.no_grad():
        xa = torch.from_numpy(np.ascontiguousarray(arr_a.reshape(n, -1))).to(device=device, dtype=torch.float32)
        xb = torch.from_numpy(np.ascontiguousarray(arr_b.reshape(n, -1))).to(device=device, dtype=torch.float32)
        d_a = int(xa.shape[1])
        d_b = int(xb.shape[1])

        mu_a = xa.mean(dim=0)
        mu_b = xb.mean(dim=0)
        xa_c = xa - mu_a.unsqueeze(0)
        xb_c = xb - mu_b.unsqueeze(0)
        del xa, xb

        sigma_a = max(float(torch.linalg.matrix_norm(xa_c, ord="fro").item() / math.sqrt(float(n))), eps)
        sigma_b = max(float(torch.linalg.matrix_norm(xb_c, ord="fro").item() / math.sqrt(float(n))), eps)
        xa_norm = xa_c / sigma_a
        xb_norm = xb_c / sigma_b

        c_ab = (xa_norm.T @ xb_norm) / float(n)
        u_all, s_all, vt_all = torch.linalg.svd(c_ab, full_matrices=False)
        del c_ab

        k_max = min(req_rank, int(s_all.shape[0]))
        s_top = s_all[:k_max]
        if s_top.numel() > 0 and float(s_top[0].item()) > 1e-10:
            sv_thresh = max(1e-8, float(sv_rel_tol) * float(s_top[0].item()))
            eff_rank = int((s_top > sv_thresh).sum().item())
        else:
            eff_rank = 0

        w_a_to_hub = torch.zeros((d_a, req_rank), dtype=torch.float32, device=device)
        w_hub_to_b = torch.zeros((req_rank, d_b), dtype=torch.float32, device=device)
        w_b_to_hub = torch.zeros((d_b, req_rank), dtype=torch.float32, device=device)
        w_hub_to_a = torch.zeros((req_rank, d_a), dtype=torch.float32, device=device)

        if eff_rank > 0:
            u_act = u_all[:, :eff_rank]
            v_act = vt_all[:eff_rank, :].T
            s_act = s_top[:eff_rank]

            t_a = xa_norm @ u_act
            t_b = xb_norm @ v_act
            del xa_norm, xb_norm, u_all, s_all, vt_all

            cov_ta = (t_a.T @ t_a) / float(n)
            cov_tb = (t_b.T @ t_b) / float(n)
            inv_sqrt_a = _inv_sqrt_spd_torch(cov_ta, float(ridge_reg))
            inv_sqrt_b = _inv_sqrt_spd_torch(cov_tb, float(ridge_reg))

            t_a_w = t_a @ inv_sqrt_a
            t_b_w = t_b @ inv_sqrt_b
            p_cca, _, qt_cca = torch.linalg.svd((t_a_w.T @ t_b_w) / float(n), full_matrices=False)

            r_a = inv_sqrt_a @ p_cca
            r_b = inv_sqrt_b @ qt_cca.T

            w_a_act = (u_act / sigma_a) @ r_a
            w_b_act = (v_act / sigma_b) @ r_b

            z_a = xa_c @ w_a_act
            z_b = xb_c @ w_b_act

            eye_r = torch.eye(eff_rank, dtype=torch.float32, device=device)
            reg_n = float(n) * float(ridge_reg)
            w_h2b_act = torch.linalg.solve(z_a.T @ z_a + reg_n * eye_r, z_a.T @ xb_c)
            w_h2a_act = torch.linalg.solve(z_b.T @ z_b + reg_n * eye_r, z_b.T @ xa_c)

            w_a_to_hub[:, :eff_rank] = w_a_act
            w_b_to_hub[:, :eff_rank] = w_b_act
            w_hub_to_b[:eff_rank, :] = w_h2b_act
            w_hub_to_a[:eff_rank, :] = w_h2a_act
        else:
            del xa_norm, xb_norm, u_all, s_all, vt_all
            u_act = torch.zeros((d_a, 0), dtype=torch.float32, device=device)
            v_act = torch.zeros((d_b, 0), dtype=torch.float32, device=device)
            s_act = torch.zeros((0,), dtype=torch.float32, device=device)

        res = PLSHubResult(
            rank=req_rank,
            effective_rank=eff_rank,
            d_a=d_a,
            d_b=d_b,
            n_samples=n,
            mu_A=mu_a.detach().cpu().numpy().astype(np.float32),
            mu_B=mu_b.detach().cpu().numpy().astype(np.float32),
            sigma_A=float(sigma_a),
            sigma_B=float(sigma_b),
            singular_values=s_act.detach().cpu().numpy().astype(np.float32),
            U_A=u_act.detach().cpu().numpy().astype(np.float32),
            V_B=v_act.detach().cpu().numpy().astype(np.float32),
            W_A_to_hub=w_a_to_hub.detach().cpu().numpy().astype(np.float32),
            W_hub_to_B=w_hub_to_b.detach().cpu().numpy().astype(np.float32),
            W_B_to_hub=w_b_to_hub.detach().cpu().numpy().astype(np.float32),
            W_hub_to_A=w_hub_to_a.detach().cpu().numpy().astype(np.float32),
        )
        del xa_c, xb_c, mu_a, mu_b, u_act, v_act, s_act, w_a_to_hub, w_hub_to_b, w_b_to_hub, w_hub_to_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_live_v243(
    *,
    output_dir: Path,
    cfg: PLSHubTrainConfig,
) -> dict[str, Any]:
    """Run Phase 0 PLS Hub fit, Phase 1 unaligned Stage-1, and Phase 2 `v2.2.8-eval-rev5`."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v229.train_v229_trickshot import (
        _build_model_loss_banks,
        _move_module_except,
        compute_prefix_dependence_weights,
        compute_weighted_logit_kl_loss,
        load_gemma4_bf16_cpu_ple,
    )
    from kvhawk.light.mlp_spoke import unit_sphere_3bit_ste

    t_start = time.perf_counter()
    verify_locked_strict_eval_sha()
    if not torch.cuda.is_available():
        raise RuntimeError("Live v2.4.3 run requires CUDA; use --dry-run-cpu on CPU.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_gib = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
    low_vram_mode = total_vram_gib < 75.0
    _log(
        f"Starting KVHawk v2.4.3 PLS Hub (E4B <-> Inkling-2-Mini) on {gpu_name} "
        f"(total_vram={total_vram_gib:.2f} GiB, low_vram_offload={low_vram_mode})"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    e4b_model, e4b_tok, e4b_adapter, e4b_meta = load_gemma4_bf16_cpu_ple(E4B_MODEL_ID, device)
    _assert_zero_deltanet_layers(e4b_model, E4B_MODEL_ID)
    e4b_tm = b220._get_text_model(e4b_model)
    e4b_ple = getattr(e4b_tm, "embed_tokens_per_layer", None)
    e4b_on_gpu = True

    def _ensure_e4b_resident(want_on_gpu: bool) -> None:
        nonlocal e4b_on_gpu
        if not low_vram_mode or want_on_gpu == e4b_on_gpu:
            return
        if want_on_gpu:
            _move_module_except(e4b_model, device, e4b_ple)
        else:
            _move_module_except(e4b_model, torch.device("cpu"), e4b_ple)
            gc.collect()
            torch.cuda.empty_cache()
        e4b_on_gpu = want_on_gpu

    e4b_gram, e4b_wo, e4b_scales, _ = _build_model_loss_banks(e4b_model, E4B_GLOBAL_LAYERS)
    e4b_wo_f32 = {li: w.detach().float().to(device) for li, w in e4b_wo.items()}

    # Load Inkling tokenizer eagerly for Phase 0 alignment; defer Inkling weights until E4B Phase 0 harvest completes when low_vram_mode
    if not low_vram_mode:
        ink_model, ink_tok, ink_geo, ink_meta = load_inkling_bf16(INKLING_MODEL_ID, device)
    else:
        from transformers import AutoTokenizer

        ink_tok = AutoTokenizer.from_pretrained(INKLING_MODEL_ID, trust_remote_code=True)
        if ink_tok.pad_token_id is None:
            ink_tok.pad_token_id = ink_tok.eos_token_id or 0
        ink_model = None
        ink_geo = None
        ink_meta = {}

    corpus = build_taskblind_continuation_corpus(
        min_tokens=cfg.min_corpus_tokens,
        tokenizer=e4b_tok,
        seed=cfg.seed,
    )
    assert corpus["total_tokens"] >= 1_500_000 and corpus["disjointness_verified"] is True

    e4b_tc = e4b_tm.config
    e4b_dtype = next(e4b_tm.parameters()).dtype
    bos_id_4b = getattr(e4b_tok, "bos_token_id", None)
    ink_pad_id = int(getattr(ink_tok, "pad_token_id", None) or getattr(ink_tok, "eos_token_id", None) or 0)

    # ------------------------------------------------------------------
    # Phase 0: Span-Aligned Cross-Covariance PLS Hub (SVD(X_A^T X_B))
    # ------------------------------------------------------------------
    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    rng = np.random.default_rng(cfg.seed)
    chunks = corpus["chunks"]
    perm = rng.permutation(len(chunks))

    n_p0 = cfg.phase0_train_seqs + cfg.phase0_val_seqs
    p0_pending: list[dict[str, Any]] = []
    val_chunk_set: set[int] = set()
    t_p0 = time.perf_counter()

    for idx_c in perm:
        if len(p0_pending) >= n_p0:
            break
        raw_txt = chunks[int(idx_c)]["text"]
        e_ids_raw, e_bspans = extract_hf_token_byte_spans(e4b_tok, raw_txt, add_special_tokens=False)
        i_ids_raw, i_bspans = extract_hf_token_byte_spans(ink_tok, raw_txt, add_special_tokens=False)
        if len(e_ids_raw) > cfg.phase0_seq_max_tokens - 1 or len(i_ids_raw) > cfg.phase0_seq_max_tokens:
            frac = min(
                (cfg.phase0_seq_max_tokens - 2) / max(1, len(e_ids_raw)),
                (cfg.phase0_seq_max_tokens - 1) / max(1, len(i_ids_raw)),
            )
            raw_txt = raw_txt[: max(128, int(len(raw_txt) * frac))]
            e_ids_raw, e_bspans = extract_hf_token_byte_spans(e4b_tok, raw_txt, add_special_tokens=False)
            i_ids_raw, i_bspans = extract_hf_token_byte_spans(ink_tok, raw_txt, add_special_tokens=False)
        if len(e_ids_raw) < 64 or len(i_ids_raw) < 64:
            continue

        e_in_ids = ([int(bos_id_4b)] + e_ids_raw) if bos_id_4b is not None else e_ids_raw
        e_off = 1 if bos_id_4b is not None else 0
        mapping = lattice.align_byte_spans(raw_txt, e_bspans, i_bspans)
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
                "i_ids_raw": i_ids_raw,
                "target_span_to_tokens": mapping.target_span_to_tokens,
                "e4b_k": e_k_sp,
                "e4b_v": e_v_sp,
            }
        )

    if ink_model is None:
        _ensure_e4b_resident(False)
        ink_max_gib = max(18, int(total_vram_gib * 0.45))
        ink_model, ink_tok, ink_geo, ink_meta = load_inkling_bf16(
            INKLING_MODEL_ID,
            device,
            max_memory={0: f"{ink_max_gib}GiB", "cpu": "120GiB"},
        )
    ink_gram, ink_wo, ink_scales = _build_inkling_loss_banks(ink_model, INKLING_GLOBAL_VIRTUAL_LAYERS)
    ink_wo_f32 = {vi: w.detach().float().to(device) for vi, w in ink_wo.items()}
    ink_tm = getattr(ink_model, "model", ink_model)
    ink_tc = ink_tm.config
    ink_dtype = next(ink_tm.parameters()).dtype

    p0_pairs: list[dict[str, Any]] = []
    harv_bsz = 8
    for b_start in range(0, len(p0_pending), harv_bsz):
        batch_items = p0_pending[b_start : b_start + harv_bsz]
        i_inp_b, i_mask_b, i_pos_b = _pad_batch_right([it["i_ids_raw"] for it in batch_items], ink_pad_id, device)
        with torch.no_grad():
            i_out = ink_model.model(
                input_ids=i_inp_b,
                attention_mask=i_mask_b,
                position_ids=i_pos_b,
                cache=DynamicCache(config=ink_tc),
                use_cache=True,
            )
            i_c = i_out.cache
            for bi, it in enumerate(batch_items):
                i_len = len(it["i_ids_raw"])
                s2t = it["target_span_to_tokens"]
                n_sp = it["e4b_k"].shape[0]
                ink_k_sp = np.concatenate(
                    [
                        Utf8SpanLattice.pool_torch(
                            i_c.layers[v_idx].keys[bi, :, :i_len, :].float().permute(1, 0, 2),
                            s2t,
                            pooling="last_subword",
                        )
                        .reshape(n_sp, -1)
                        .cpu()
                        .numpy()
                        for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                    ],
                    axis=-1,
                ).astype(np.float16)
                ink_v_sp = np.concatenate(
                    [
                        Utf8SpanLattice.pool_torch(
                            i_c.layers[v_idx].values[bi, :, :i_len, :].float().permute(1, 0, 2),
                            s2t,
                            pooling="last_subword",
                        )
                        .reshape(n_sp, -1)
                        .cpu()
                        .numpy()
                        for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS
                    ],
                    axis=-1,
                ).astype(np.float16)
                p0_pairs.append(
                    {
                        "chunk_idx": it["chunk_idx"],
                        "e4b_k": it["e4b_k"],
                        "e4b_v": it["e4b_v"],
                        "ink_k": ink_k_sp,
                        "ink_v": ink_v_sp,
                    }
                )
            del i_out, i_c
    del p0_pending

    assert len(p0_pairs) >= cfg.phase0_val_seqs + 32
    tr_p0 = p0_pairs[: -cfg.phase0_val_seqs]
    val_p0 = p0_pairs[-cfg.phase0_val_seqs :]
    for p in val_p0:
        val_chunk_set.add(p["chunk_idx"])

    x_e4b_k_tr = np.concatenate([p["e4b_k"] for p in tr_p0], axis=0)
    x_e4b_v_tr = np.concatenate([p["e4b_v"] for p in tr_p0], axis=0)
    x_ink_k_tr = np.concatenate([p["ink_k"] for p in tr_p0], axis=0)
    x_ink_v_tr = np.concatenate([p["ink_v"] for p in tr_p0], axis=0)

    x_e4b_k_val = np.concatenate([p["e4b_k"] for p in val_p0], axis=0).astype(np.float32)
    x_e4b_v_val = np.concatenate([p["e4b_v"] for p in val_p0], axis=0).astype(np.float32)
    x_ink_k_val = np.concatenate([p["ink_k"] for p in val_p0], axis=0).astype(np.float32)
    x_ink_v_val = np.concatenate([p["ink_v"] for p in val_p0], axis=0).astype(np.float32)
    del p0_pairs, tr_p0, val_p0

    n_p0_raw = int(x_e4b_k_tr.shape[0])
    if n_p0_raw > cfg.phase0_max_rows:
        stride_idx = np.linspace(0, n_p0_raw - 1, cfg.phase0_max_rows, dtype=np.int64)
        x_e4b_k_tr = x_e4b_k_tr[stride_idx]
        x_e4b_v_tr = x_e4b_v_tr[stride_idx]
        x_ink_k_tr = x_ink_k_tr[stride_idx]
        x_ink_v_tr = x_ink_v_tr[stride_idx]

    _log(
        f"[Phase 0] Fitting Cross-Covariance PLS Hub on CUDA float32 "
        f"(N={x_e4b_k_tr.shape[0]:,} strided from {n_p0_raw:,} span-aligned tokens, rank={cfg.hub_dim})..."
    )
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t_pls_fit = time.perf_counter()
    pls_k = fit_cross_covariance_pls_hub_cuda(
        x_e4b_k_tr, x_ink_k_tr, rank=cfg.hub_dim, ridge_reg=cfg.pls_ridge_reg, device=device
    )
    pls_v = fit_cross_covariance_pls_hub_cuda(
        x_e4b_v_tr, x_ink_v_tr, rank=cfg.hub_dim, ridge_reg=cfg.pls_ridge_reg, device=device
    )
    torch.cuda.synchronize()
    _log(f"[Phase 0] CUDA float32 PLS Hub fit completed in {time.perf_counter() - t_pls_fit:.2f}s")
    del x_e4b_k_tr, x_e4b_v_tr, x_ink_k_tr, x_ink_v_tr

    # Held-out true cross-family validation (ZERO self-roundtrip gating!)
    k_hat_e2i = pls_k.reconstruct_A_to_B(x_e4b_k_val)
    v_hat_e2i = pls_v.reconstruct_A_to_B(x_e4b_v_val)
    k_hat_i2e = pls_k.reconstruct_B_to_A(x_ink_k_val)
    v_hat_i2e = pls_v.reconstruct_B_to_A(x_ink_v_val)

    e4b_gram_cat = np.concatenate([e4b_gram[li].cpu().numpy() for li in E4B_GLOBAL_LAYERS], axis=0)
    ink_gram_cat = np.concatenate([ink_gram[vi].cpu().numpy() for vi in INKLING_GLOBAL_VIRTUAL_LAYERS], axis=0)

    phase0_e2i = evaluate_true_cross_family_angle(
        x_ink_k_val.reshape(-1, 64, 128),
        k_hat_e2i.reshape(-1, 64, 128),
        V_B_val=x_ink_v_val.reshape(-1, 64, 128),
        V_hat_A_to_B_val=v_hat_e2i.reshape(-1, 64, 128),
        gram_B=ink_gram_cat,
    )
    phase0_i2e = evaluate_true_cross_family_angle(
        x_e4b_k_val.reshape(-1, 8, 512),
        k_hat_i2e.reshape(-1, 8, 512),
        V_B_val=x_e4b_v_val.reshape(-1, 8, 512),
        V_hat_A_to_B_val=v_hat_i2e.reshape(-1, 8, 512),
        gram_B=e4b_gram_cat,
    )
    _log(
        f"[Phase 0 Val Cross-Family] "
        f"E4B->Ink uncentered={phase0_e2i['angle_deg']:.2f}deg (DC_only={phase0_e2i['dc_only_angle_deg']:.2f}deg) "
        f"centered={phase0_e2i['centered_angle_deg']:.2f}deg R2={phase0_e2i['centered_r2_k']:.3f} sig_act={phase0_e2i['sigma_active_cross']:.4f} | "
        f"Ink->E4B uncentered={phase0_i2e['angle_deg']:.2f}deg (DC_only={phase0_i2e['dc_only_angle_deg']:.2f}deg) "
        f"centered={phase0_i2e['centered_angle_deg']:.2f}deg R2={phase0_i2e['centered_r2_k']:.3f} sig_act={phase0_i2e['sigma_active_cross']:.4f} "
        f"({time.perf_counter() - t_p0:.1f}s)"
    )
    del x_e4b_k_val, x_e4b_v_val, x_ink_k_val, x_ink_v_val

    pls_hub_ckpt_path = output_dir / "v243_pls_hub.pt"
    torch.save(
        {
            "schema": "kvhawk.v243_pls_hub/v1",
            "hub_dim": cfg.hub_dim,
            "num_bands": cfg.num_bands,
            "pls_k": pls_k.to_dict(),
            "pls_v": pls_v.to_dict(),
            "phase0_e2i": phase0_e2i,
            "phase0_i2e": phase0_i2e,
        },
        pls_hub_ckpt_path,
    )

    PLSResidualSpoke = _build_pls_spoke_class()
    e4b_spoke = PLSResidualSpoke(
        family="E4B",
        model_id=E4B_MODEL_ID,
        layers=E4B_GLOBAL_LAYERS,
        n_kv=2,
        d_head=512,
        num_bands=cfg.num_bands,
        hidden_dim=cfg.residual_hidden_dim,
        fc2_clamp=cfg.fc2_clamp,
        out_scale=cfg.residual_out_scale,
    ).to(device)
    ink_spoke = PLSResidualSpoke(
        family="Inkling",
        model_id=INKLING_MODEL_ID,
        layers=INKLING_GLOBAL_VIRTUAL_LAYERS,
        n_kv=8,
        d_head=128,
        num_bands=cfg.num_bands,
        hidden_dim=cfg.residual_hidden_dim,
        fc2_clamp=cfg.fc2_clamp,
        out_scale=cfg.residual_out_scale,
    ).to(device)
    e4b_spoke.init_from_pls_hub(pls_k=pls_k, pls_v=pls_v, side="A")
    ink_spoke.init_from_pls_hub(pls_k=pls_k, pls_v=pls_v, side="B")
    _log(
        f"[Scale-Normalized Residual out_scale] "
        f"E4B read_k={e4b_spoke.read_mlp_k.out_scale.item():.4f} read_v={e4b_spoke.read_mlp_v.out_scale.item():.4f} "
        f"write_k={e4b_spoke.write_mlp_k.out_scale.item():.4f} | "
        f"Ink read_k={ink_spoke.read_mlp_k.out_scale.item():.4f} read_v={ink_spoke.read_mlp_v.out_scale.item():.4f} "
        f"write_k={ink_spoke.write_mlp_k.out_scale.item():.4f}"
    )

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
        ip_raw, i_bs = extract_hf_token_byte_spans(ink_tok, pt, add_special_tokens=False)
        ic_raw = ink_tok.encode(ct, add_special_tokens=False)
        if not (
            len(ep_raw) >= 64
            and len(ip_raw) >= 64
            and len(ec_raw) >= 32
            and len(ic_raw) >= 32
            and (len(ep_raw) + len(ec_raw)) <= cfg.max_seq_tokens
            and (len(ip_raw) + len(ic_raw)) <= cfg.max_seq_tokens
        ):
            continue
        i_seam = min(cfg.seam_tokens, len(ip_raw))
        e_seam = min(cfg.seam_tokens, len(ep_raw))
        e2i_keep = cut_donor_prefix_at_seam_byte(e_bs, int(i_bs[-i_seam][0]))
        i2e_keep = cut_donor_prefix_at_seam_byte(i_bs, int(e_bs[-e_seam][0]))
        e_p_ids = ([int(bos_id_4b)] + ep_raw) if bos_id_4b is not None else ep_raw
        bank_specs.append(
            {
                "e_p_ids": e_p_ids,
                "e_c_ids": ec_raw,
                "i_p_ids": ip_raw,
                "i_c_ids": ic_raw,
                "e_seam": e_seam,
                "i_seam": i_seam,
                "e2i_keep": e2i_keep,
                "i2e_keep": i2e_keep,
            }
        )
    assert len(bank_specs) >= 32, f"Insufficient Stage-1 bank specs: {len(bank_specs)}"
    _log(f"[Stage-1 Bank] Sampled {len(bank_specs)} unaligned sequences (0% Utf8SpanLattice)...")

    e_hdr_len = 1 if bos_id_4b is not None else 0
    _ensure_e4b_resident(True)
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
                e_mount_len = e_hdr_len + len(spec["i2e_keep"]) + e_seam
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
                e_cos_body = cos_all[0, e_hdr_len : e_hdr_len + len(spec["i2e_keep"])].detach().float()
                e_sin_body = sin_all[0, e_hdr_len : e_hdr_len + len(spec["i2e_keep"])].detach().float()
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
                e_seam_pos_start = e_hdr_len + len(spec["i2e_keep"])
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

    if low_vram_mode:
        _ensure_e4b_resident(False)

    # Inkling B=8 batched pre-harvest (i_nat + sink_proj, i_clean, i_seam)
    i_o_cap: dict[int, torch.Tensor] = {}
    i_q_cap: dict[int, torch.Tensor] = {}
    i_sink_cap: dict[int, torch.Tensor] = {}
    i_o_cnt: dict[int, int] = {}
    i_q_cnt: dict[int, int] = {}
    i_sink_cnt: dict[int, int] = {}
    i_oh_pre, i_qh_pre, i_sh_pre = [], [], []
    for pl in (5, 11, 17, 23):
        def _mk_op(p_l: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                c = i_o_cnt.get(p_l, 0)
                i_o_cnt[p_l] = c + 1
                vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                if c < len(vs):
                    i_o_cap[vs[c]] = out
            return _hk

        def _mk_qp(p_l: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                c = i_q_cnt.get(p_l, 0)
                i_q_cnt[p_l] = c + 1
                vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                if c < len(vs):
                    i_q_cap[vs[c]] = out.detach()
            return _hk

        def _mk_sp(p_l: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                c = i_sink_cnt.get(p_l, 0)
                i_sink_cnt[p_l] = c + 1
                vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                if c < len(vs):
                    i_sink_cap[vs[c]] = out.detach()
            return _hk

        i_oh_pre.append(ink_tm.layers[pl].self_attn.o_proj.register_forward_hook(_mk_op(pl)))
        i_qh_pre.append(ink_tm.layers[pl].self_attn.q_proj.register_forward_hook(_mk_qp(pl)))
        i_sh_pre.append(ink_tm.layers[pl].self_attn.sink_proj.register_forward_hook(_mk_sp(pl)))

    bank_bsz = 8
    try:
        with torch.no_grad():
            for b_start in range(0, len(bank_specs), bank_bsz):
                batch_specs = bank_specs[b_start : b_start + bank_bsz]
                bsz = len(batch_specs)

                i_o_cap.clear()
                i_q_cap.clear()
                i_sink_cap.clear()
                i_o_cnt.clear()
                i_q_cnt.clear()
                i_sink_cnt.clear()
                inp_b, mask_b, pos_b = _pad_batch_right([s["i_p_ids"] + s["i_c_ids"] for s in batch_specs], ink_pad_id, device)
                i_nat_b = ink_model.model(
                    input_ids=inp_b,
                    attention_mask=mask_b,
                    position_ids=pos_b,
                    cache=DynamicCache(config=ink_tc),
                    use_cache=True,
                )
                i_nll_ora_list = []
                for bi, spec in enumerate(batch_specs):
                    i_split = len(spec["i_p_ids"])
                    i_t_suf = len(spec["i_c_ids"]) - 1
                    i_last_h = i_nat_b.last_hidden_state[bi, i_split : i_split + i_t_suf, :].detach()
                    i_ora_logits = ink_model.logit_softcap(
                        ink_model.lm_head(i_last_h.to(ink_model.lm_head.weight.device)).float()
                    ).to(device)
                    i_targets = torch.tensor(spec["i_c_ids"][1:], dtype=torch.long, device=device)
                    i_nll_ora_list.append(F.cross_entropy(i_ora_logits, i_targets, reduction="none"))

                    i_seam_pos_start = len(spec["e2i_keep"])
                    spec["i_split"] = i_split
                    spec["i_t_suf"] = i_t_suf
                    spec["i_seam_pos_start"] = i_seam_pos_start
                    spec["i_mount_len"] = i_seam_pos_start + int(spec["i_seam"])
                    spec["i_last_hidden"] = i_last_h.to(ink_dtype).cpu()
                    spec["i_o_ora"] = {
                        v: i_o_cap[v][bi, i_split : i_split + i_t_suf, :].detach().to(torch.float16).cpu()
                        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                    }
                    spec["i_q_suf"] = {
                        v: i_q_cap[v][bi, :, i_split : i_split + i_t_suf, :].permute(1, 0, 2).detach().to(torch.float16).cpu()
                        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                    }
                    spec["i_sink_suf"] = {
                        v: i_sink_cap[v][bi, i_split : i_split + i_t_suf, :].detach().to(torch.float16).cpu()
                        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                    }
                    spec["i_pre_body"] = {
                        v: (
                            i_nat_b.cache.layers[v].keys[bi, :, :i_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                            i_nat_b.cache.layers[v].values[bi, :, :i_split, :].detach().permute(1, 0, 2).to(torch.float16).cpu(),
                        )
                        for v in INKLING_GLOBAL_VIRTUAL_LAYERS
                    }
                    del i_ora_logits, i_targets
                del i_nat_b

                c_inp_b, c_mask_b, c_pos_b = _pad_batch_right([s["i_c_ids"] for s in batch_specs], ink_pad_id, device)
                i_clean_b = ink_model.model(
                    input_ids=c_inp_b,
                    attention_mask=c_mask_b,
                    position_ids=c_pos_b,
                    use_cache=False,
                )
                for bi, spec in enumerate(batch_specs):
                    i_t_suf = spec["i_t_suf"]
                    c_h = i_clean_b.last_hidden_state[bi, :i_t_suf, :].detach()
                    i_clean_logits = ink_model.logit_softcap(
                        ink_model.lm_head(c_h.to(ink_model.lm_head.weight.device)).float()
                    ).to(device)
                    i_targets = torch.tensor(spec["i_c_ids"][1:], dtype=torch.long, device=device)
                    i_nll_clean = F.cross_entropy(i_clean_logits, i_targets, reduction="none")
                    i_nll_ora = i_nll_ora_list[bi]
                    spec["i_w_t"] = compute_prefix_dependence_weights(
                        i_nll_clean, i_nll_ora, fluency_floor=cfg.fluency_floor, delta_cap=cfg.delta_nll_cap
                    ).cpu()
                    spec["i_pct_gt1"] = float(((i_nll_clean - i_nll_ora) > 1.0).float().mean().item() * 100.0)
                    del i_clean_logits, i_targets
                del i_clean_b, i_nll_ora_list

                for spec in batch_specs:
                    s_len = spec["i_seam"]
                    s_start = spec["i_seam_pos_start"]
                    s_out = ink_model.model(
                        input_ids=torch.tensor([spec["i_p_ids"][-s_len:]], dtype=torch.long, device=device),
                        position_ids=torch.arange(s_start, s_start + s_len, dtype=torch.long, device=device).unsqueeze(0),
                        cache=DynamicCache(config=ink_tc),
                        use_cache=True,
                    )
                    spec["i_seam_cache"] = _move_cache_tensors(s_out.cache, torch.device("cpu"), clone=False)
                    del s_out
    finally:
        for h in i_oh_pre + i_qh_pre + i_sh_pre:
            h.remove()
    gc.collect()
    torch.cuda.empty_cache()
    _log(f"[Stage-1 Bank Ready] {len(bank_specs)} unaligned teacher items in {time.perf_counter() - t_bank:.1f}s")

    # ------------------------------------------------------------------
    # Stage-1 Loop: 500 BF16 -> Save Pre-QAT -> 300 Gentle 3-Bit QAT (4e-5 -> 1e-5)
    # Per-matrix RMS-scaled AdamW LR on pls_base (weight_decay=0.0) so small-scale
    # E4B k_norm matrices take the exact same relative step size as large-scale matrices.
    # ------------------------------------------------------------------
    res_params = e4b_spoke.residual_parameters() + ink_spoke.residual_parameters()
    base_params = e4b_spoke.pls_base_parameters() + ink_spoke.pls_base_parameters()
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

    e4b_bf16_path = output_dir / "v243_e4b_pls_bf16.pt"
    ink_bf16_path = output_dir / "v243_inkling_pls_bf16.pt"
    e4b_qat_path = output_dir / "v243_e4b_pls_qat3bit.pt"
    ink_qat_path = output_dir / "v243_inkling_pls_qat3bit.pt"

    stage1_total = cfg.stage1_total_steps
    s1_hist: list[dict[str, float]] = []
    pct_gt_1_hist: list[float] = []
    bank_perm = rng.permutation(len(bank_specs))
    bank_cursor = 0
    t_s1 = time.perf_counter()

    def _tile_slice_kv(kv_map: dict[int, tuple[torch.Tensor, torch.Tensor]], layers: tuple[int, ...], target_len: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        out_m: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in layers:
            k_src, v_src = kv_map[li]
            n_src = int(k_src.shape[0])
            idx_t = torch.arange(target_len, dtype=torch.long) % max(1, n_src)
            out_m[li] = (k_src[idx_t].float().to(device), v_src[idx_t].float().to(device))
        return out_m

    for step in range(1, stage1_total + 1):
        in_qat = step > cfg.stage1_bf16_steps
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
        ink_spoke.train()
        opt1.zero_grad(set_to_none=True)

        block_is_e2i = (((step - 1) // 25) % 2) == 0
        run_e2i = (not low_vram_mode) or block_is_e2i
        run_i2e = (not low_vram_mode) or (not block_is_e2i)
        dir_weight = 0.5 if (run_e2i and run_i2e) else 1.0

        loss_parts: list[float] = []
        kl_m_parts: list[float] = []
        kl_w_parts: list[float] = []
        vratio_parts: list[float] = []
        e2i_kl_m_val: float | None = None
        e2i_kl_w_val: float | None = None
        i2e_kl_m_val: float | None = None
        i2e_kl_w_val: float | None = None

        if run_e2i:
            _ensure_e4b_resident(False)
            # --- Direction 1: E4B -> Hub -> Inkling ---
            e2i_keep = item["e2i_keep"]
            l_a = len(e2i_keep)
            i_c_ids = item["i_c_ids"]
            i_t_suf = item["i_t_suf"]
            i_split = item["i_split"]
            i_seam = item["i_seam"]
            i_ns_len = max(1, i_split - i_seam)
            i_mount_len = item["i_mount_len"]
            i_w_t = item["i_w_t"].to(device)

            e_pre_cut = {
                li: (item["e_pre_body"][li][0][e2i_keep].float().to(device), item["e_pre_body"][li][1][e2i_keep].float().to(device))
                for li in E4B_GLOBAL_LAYERS
            }
            i_pre_full = {
                v: (item["i_pre_body"][v][0].float().to(device), item["i_pre_body"][v][1].float().to(device))
                for v in INKLING_GLOBAL_VIRTUAL_LAYERS
            }
            i_pre_ns = {v: (i_pre_full[v][0][:i_ns_len], i_pre_full[v][1][:i_ns_len]) for v in INKLING_GLOBAL_VIRTUAL_LAYERS}
            i_q_suf = {v: q.float().to(device) for v, q in item["i_q_suf"].items()}
            i_sink_suf = {v: sk.float().to(device) for v, sk in item["i_sink_suf"].items()}
            i_o_ora = {v: o.float().to(device) for v, o in item["i_o_ora"].items()}

            with torch.no_grad():
                i_ora_logits = ink_model.logit_softcap(
                    ink_model.lm_head(item["i_last_hidden"].to(ink_model.lm_head.weight.device)).float()
                ).to(device)

            can_e2i = e4b_spoke.write_to_canonical(e_pre_cut, quantize_3bit_ste=in_qat)
            ink_hat = ink_spoke.read_from_canonical(can_e2i)
            i_mount_cache, i_full_past, i_swa_past = _mount_inkling_spliced_cache(
                seam_cache=item["i_seam_cache"],
                transferred_global_kv=ink_hat,
                hdr_global_kv=None,
                total_len=i_mount_len,
                model_dtype=ink_dtype,
                device=device,
                clone_cache=True,
                splice_seam=True,
            )
            i_seam_k_det = {v: i_mount_cache.layers[v].keys[0, :, l_a:, :].detach().permute(1, 0, 2).float() for v in INKLING_GLOBAL_VIRTUAL_LAYERS}
            i_seam_v_det = {v: i_mount_cache.layers[v].values[0, :, l_a:, :].detach().permute(1, 0, 2).float() for v in INKLING_GLOBAL_VIRTUAL_LAYERS}

            i_o_cap.clear()
            i_o_cnt.clear()
            i_oh_m = []
            for pl in (5, 11, 17, 23):
                def _mk_om(p_l: int):
                    def _hk(_m: Any, _i: Any, out: Any) -> None:
                        c = i_o_cnt.get(p_l, 0)
                        i_o_cnt[p_l] = c + 1
                        vs = INKLING_PHYS_CALL_TO_VIRTUAL[p_l]
                        if c < len(vs):
                            i_o_cap[vs[c]] = out.to(device)
                    return _hk
                i_oh_m.append(ink_tm.layers[pl].self_attn.o_proj.register_forward_hook(_mk_om(pl)))
            try:
                i_c_t = torch.tensor([i_c_ids], dtype=torch.long, device=device)
                i_pos = torch.arange(i_full_past, i_full_past + len(i_c_ids), dtype=torch.long, device=device).unsqueeze(0)
                i_masks = _make_inkling_hybrid_masks(len(i_c_ids), i_full_past, i_swa_past, device, ink_dtype)
                i_sp_out = ink_model(
                    input_ids=i_c_t,
                    attention_mask=i_masks,
                    position_ids=i_pos,
                    cache=i_mount_cache,
                    use_cache=True,
                )
                i_o_mounted = {v: i_o_cap[v][0, :i_t_suf, :].float() for v in INKLING_GLOBAL_VIRTUAL_LAYERS}
            finally:
                for h in i_oh_m:
                    h.remove()

            i_kl_mounted = compute_weighted_logit_kl_loss(i_sp_out.logits[0, :i_t_suf, :].to(device), i_ora_logits, i_w_t)
            with torch.no_grad():
                e_wrong_cut = _tile_slice_kv(wrong_item["e_pre_body"], E4B_GLOBAL_LAYERS, l_a)
                ink_hat_wrong = ink_spoke.read_from_canonical(e4b_spoke.write_to_canonical(e_wrong_cut, quantize_3bit_ste=in_qat))
                i_wrong_cache, _, _ = _mount_inkling_spliced_cache(
                    seam_cache=item["i_seam_cache"],
                    transferred_global_kv=ink_hat_wrong,
                    hdr_global_kv=None,
                    total_len=i_mount_len,
                    model_dtype=ink_dtype,
                    device=device,
                    clone_cache=True,
                    splice_seam=True,
                )
                i_wrong_out = ink_model(
                    input_ids=i_c_t,
                    attention_mask=i_masks,
                    position_ids=i_pos,
                    cache=i_wrong_cache,
                    use_cache=False,
                )
                i_kl_wrong = compute_weighted_logit_kl_loss(i_wrong_out.logits[0, :i_t_suf, :].to(device), i_ora_logits, i_w_t)
                del i_wrong_out, i_wrong_cache, ink_hat_wrong, e_wrong_cut

            i_lkl_contrast = wrong_cartridge_contrastive_kl_margin_loss(
                i_kl_mounted,
                i_kl_wrong.detach(),
                margin=cfg.contrastive_margin,
                lambda_margin=cfg.lambda_contrastive_margin,
            )

            ink_self_hat = ink_spoke.read_from_canonical(ink_spoke.write_to_canonical(i_pre_ns, quantize_3bit_ste=in_qat))
            i_w_norm = i_w_t.sum().clamp_min(1.0)
            i_wo = torch.zeros((), device=device)
            i_ocos = torch.zeros((), device=device)
            i_vconc = torch.zeros((), device=device)
            i_vratio_acc = 0.0
            for v_idx in INKLING_GLOBAL_VIRTUAL_LAYERS:
                kh_p, vh_p = ink_hat[v_idx]
                kn_full, vn_full = i_pre_full[v_idx]
                wo_l, p_nat_i = unpooled_coupled_attn_output_wo_loss(
                    i_q_suf[v_idx],
                    torch.cat([kh_p, i_seam_k_det[v_idx]], dim=0),
                    torch.cat([vh_p, i_seam_v_det[v_idx]], dim=0),
                    i_q_suf[v_idx],
                    kn_full,
                    vn_full,
                    ink_wo_f32[v_idx],
                    lambda_cos=0.25,
                    sink_logits=i_sink_suf[v_idx],
                    token_weights=i_w_t,
                    scale=ink_scales[v_idx],
                )
                i_wo = i_wo + wo_l
                vc_l, vc_d = attention_weighted_v_concentration_loss(
                    p_nat_i[:, :, :, :i_ns_len],
                    ink_self_hat[v_idx][1],
                    i_pre_ns[v_idx][1],
                    ink_wo_f32[v_idx],
                )
                i_vconc = i_vconc + vc_l
                i_vratio_acc += vc_d["v_err_concentration_ratio"]
                i_ocos = i_ocos + (((1.0 - F.cosine_similarity(i_o_mounted[v_idx], i_o_ora[v_idx], dim=-1)) * i_w_t).sum() / i_w_norm)

            n_iv = float(len(INKLING_GLOBAL_VIRTUAL_LAYERS))
            loss_e2i = (
                cfg.lambda_logit_kl * i_lkl_contrast
                + cfg.lambda_coupled_wo * (i_wo / n_iv)
                + cfg.lambda_v_conc * (i_vconc / n_iv)
                + cfg.lambda_o_cos * (i_ocos / n_iv)
            )
            (dir_weight * loss_e2i).backward()
            e2i_kl_m_val = float(i_kl_mounted.item())
            e2i_kl_w_val = float(i_kl_wrong.item())
            loss_parts.append(float(loss_e2i.item()))
            kl_m_parts.append(e2i_kl_m_val)
            kl_w_parts.append(e2i_kl_w_val)
            vratio_parts.append(i_vratio_acc / n_iv)
            del i_sp_out, i_mount_cache, i_o_mounted, i_ora_logits, ink_hat, ink_self_hat

        if run_i2e:
            _ensure_e4b_resident(True)
            # --- Direction 2: Inkling -> Hub -> E4B ---
            i2e_keep = item["i2e_keep"]
            l_b = len(i2e_keep)
            e_c_ids = item["e_c_ids"]
            e_t_suf = item["e_t_suf"]
            e_split = item["e_split"]
            e_seam = item["e_seam"]
            e_ns_len = max(1, e_split - e_hdr_len - e_seam)
            e_mount_len = item["e_mount_len"]
            e_w_t = item["e_w_t"].to(device)

            i_pre_cut = {
                v: (item["i_pre_body"][v][0][i2e_keep].float().to(device), item["i_pre_body"][v][1][i2e_keep].float().to(device))
                for v in INKLING_GLOBAL_VIRTUAL_LAYERS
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

            can_i2e = ink_spoke.write_to_canonical(i_pre_cut, quantize_3bit_ste=in_qat)
            e4b_hat = e4b_spoke.read_from_canonical(can_i2e)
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
            e_hat_spliced_3d = {}
            for li in E4B_GLOBAL_LAYERS:
                kh, vh = e4b_hat[li]
                kp = apply_rotary_pos_emb_torch(kh, e_cos_b, e_sin_b, sign=+1.0)
                kh_h, vh_h = e_pre_hdr[li]
                sk = e_seam_gpu.layers[li].keys.detach()[0].permute(1, 0, 2).float()
                sv = e_seam_gpu.layers[li].values.detach()[0].permute(1, 0, 2).float()
                e_hat_spliced_3d[li] = (
                    torch.cat([kh_h[0].permute(1, 0, 2).float(), kp.float(), sk], dim=0),
                    torch.cat([vh_h[0].permute(1, 0, 2).float(), vh.float(), sv], dim=0),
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
                e_sp_out = e4b_model(
                    input_ids=e_c_t,
                    attention_mask=e_amask,
                    position_ids=e_pos,
                    cache_position=e_cpos,
                    past_key_values=e_mount_cache,
                    use_cache=True,
                )
                e_o_mounted = {li: e_o_cap[li][0, :e_t_suf, :].float() for li in E4B_GLOBAL_LAYERS}
            finally:
                for h in e_oh_m:
                    h.remove()

            e_kl_mounted = compute_weighted_logit_kl_loss(e_sp_out.logits[0, :e_t_suf, :], e_ora_logits, e_w_t)
            with torch.no_grad():
                i_wrong_cut = _tile_slice_kv(wrong_item["i_pre_body"], INKLING_GLOBAL_VIRTUAL_LAYERS, l_b)
                e4b_hat_wrong = e4b_spoke.read_from_canonical(ink_spoke.write_to_canonical(i_wrong_cut, quantize_3bit_ste=in_qat))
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
                e_wrong_out = e4b_model(
                    input_ids=e_c_t,
                    attention_mask=e_amask,
                    position_ids=e_pos,
                    cache_position=e_cpos,
                    past_key_values=e_wrong_cache,
                    use_cache=False,
                )
                e_kl_wrong = compute_weighted_logit_kl_loss(e_wrong_out.logits[0, :e_t_suf, :], e_ora_logits, e_w_t)
                del e_wrong_out, e_wrong_cache, e4b_hat_wrong, i_wrong_cut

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
                kh_sp, vh_sp = e_hat_spliced_3d[li]
                kn_full, vn_full = e_nat_post[li]
                wo_l, p_nat_e = unpooled_coupled_attn_output_wo_loss(
                    e_q_hat[li],
                    kh_sp,
                    vh_sp,
                    e_q_nat[li],
                    kn_full,
                    vn_full,
                    e4b_wo_f32[li],
                    lambda_cos=0.25,
                    sink_logits=None,
                    token_weights=e_w_t,
                    scale=e4b_scales[li],
                )
                e_wo = e_wo + wo_l
                vc_l, vc_d = attention_weighted_v_concentration_loss(
                    p_nat_e[:, :, :, e_hdr_len : e_hdr_len + e_ns_len],
                    e4b_self_hat[li][1],
                    e_pre_ns[li][1],
                    e4b_wo_f32[li],
                )
                e_vconc = e_vconc + vc_l
                e_vratio_acc += vc_d["v_err_concentration_ratio"]
                e_ocos = e_ocos + (((1.0 - F.cosine_similarity(e_o_mounted[li], e_o_ora[li], dim=-1)) * e_w_t).sum() / e_w_norm)

            n_ev = float(len(E4B_GLOBAL_LAYERS))
            loss_i2e = (
                cfg.lambda_logit_kl * e_lkl_contrast
                + cfg.lambda_coupled_wo * (e_wo / n_ev)
                + cfg.lambda_v_conc * (e_vconc / n_ev)
                + cfg.lambda_o_cos * (e_ocos / n_ev)
            )
            (dir_weight * loss_i2e).backward()
            i2e_kl_m_val = float(e_kl_mounted.item())
            i2e_kl_w_val = float(e_kl_wrong.item())
            loss_parts.append(float(loss_i2e.item()))
            kl_m_parts.append(i2e_kl_m_val)
            kl_w_parts.append(i2e_kl_w_val)
            vratio_parts.append(e_vratio_acc / n_ev)
            del e_sp_out, e_mount_cache, e_seam_gpu, e_o_mounted, e_hat_spliced_3d, e_ora_logits, e4b_hat, e4b_self_hat

        torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
        opt1.step()
        e4b_spoke.clamp_fc2_()
        ink_spoke.clamp_fc2_()

        step_l = float(np.mean(loss_parts))
        step_kl_m = float(np.mean(kl_m_parts))
        step_kl_w = float(np.mean(kl_w_parts))
        step_vratio = float(np.mean(vratio_parts))
        pct_gt_1_hist.append(0.5 * (item["i_pct_gt1"] + item["e_pct_gt1"]))
        s1_hist.append(
            {
                "loss": step_l,
                "kl_mounted": step_kl_m,
                "kl_wrong": step_kl_w,
                "e2i_kl_mounted": e2i_kl_m_val if e2i_kl_m_val is not None else float("nan"),
                "e2i_kl_wrong": e2i_kl_w_val if e2i_kl_w_val is not None else float("nan"),
                "i2e_kl_mounted": i2e_kl_m_val if i2e_kl_m_val is not None else float("nan"),
                "i2e_kl_wrong": i2e_kl_w_val if i2e_kl_w_val is not None else float("nan"),
                "v_err_concentration_ratio": step_vratio,
            }
        )

        if step == 1 or step % 25 == 0 or step == cfg.stage1_bf16_steps or step == stage1_total:
            tag = "3bit-QAT" if in_qat else "BF16"
            e2i_str = f"{e2i_kl_m_val:.3f}/{e2i_kl_w_val:.3f}" if e2i_kl_m_val is not None else "skip"
            i2e_str = f"{i2e_kl_m_val:.3f}/{i2e_kl_w_val:.3f}" if i2e_kl_m_val is not None else "skip"
            _log(
                f"[Stage-1] step {step:3d}/{stage1_total} ({tag}) lr={cur_lr:.2e} loss={step_l:.4f} "
                f"| E2I kl={e2i_str} | I2E kl={i2e_str} "
                f"| v_conc={step_vratio:.4f} ({time.perf_counter() - t_s1:.1f}s)"
            )

        if step == cfg.stage1_bf16_steps:
            torch.save(e4b_spoke.export_checkpoint(step=step, precision="bf16"), e4b_bf16_path)
            torch.save(ink_spoke.export_checkpoint(step=step, precision="bf16"), ink_bf16_path)
            _log(f"[Pre-QAT Checkpoints Saved] {e4b_bf16_path.name}, {ink_bf16_path.name}")

    torch.save(e4b_spoke.export_checkpoint(step=stage1_total, precision="3bit"), e4b_qat_path)
    torch.save(ink_spoke.export_checkpoint(step=stage1_total, precision="3bit"), ink_qat_path)
    _log(f"[Final 3-bit QAT Checkpoints Saved] {e4b_qat_path.name}, {ink_qat_path.name}")

    del bank_specs, opt1
    gc.collect()
    torch.cuda.empty_cache()

    e4b_spokes = {
        "bf16": PLSResidualSpoke.from_checkpoint(torch.load(e4b_bf16_path, map_location="cpu", weights_only=False)),
        "3bit": PLSResidualSpoke.from_checkpoint(torch.load(e4b_qat_path, map_location="cpu", weights_only=False)),
    }
    ink_spokes = {
        "bf16": PLSResidualSpoke.from_checkpoint(torch.load(ink_bf16_path, map_location="cpu", weights_only=False)),
        "3bit": PLSResidualSpoke.from_checkpoint(torch.load(ink_qat_path, map_location="cpu", weights_only=False)),
    }

    train_summary = {
        "schema": "kvhawk.v243_pls_e4b_inkling/train_v1",
        "gpu_name": gpu_name,
        "deltanet_layers": 0,
        "hub_dim": cfg.hub_dim,
        "num_bands": cfg.num_bands,
        "phase0_e2i": phase0_e2i,
        "phase0_i2e": phase0_i2e,
        "stage1_loss_start": round(s1_hist[0]["loss"], 4),
        "stage1_loss_end": round(s1_hist[-1]["loss"], 4),
        "stage1_v_conc_ratio_start": round(s1_hist[0]["v_err_concentration_ratio"], 4),
        "stage1_v_conc_ratio_end": round(s1_hist[-1]["v_err_concentration_ratio"], 4),
        "stage1_mean_wt_pct_gt_1": round(float(np.mean(pct_gt_1_hist)), 2),
        "train_elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (output_dir / "v243_pls_train_summary.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")

    eval_report = run_strict_crossfamily_eval_rev5(
        e4b_model=e4b_model,
        e4b_tok=e4b_tok,
        e4b_adapter=e4b_adapter,
        e4b_spokes=e4b_spokes,
        ink_model=ink_model,
        ink_tok=ink_tok,
        ink_spokes=ink_spokes,
        seam_tokens=cfg.seam_tokens,
        output_json=output_dir / "v243_pls_strict_report.json",
        output_md=output_dir / "V243_PLS_STRICT_REPORT.md",
        output_jsonl=output_dir / "v243_pls_strict_examples.jsonl",
        device=device,
        low_vram_mode=low_vram_mode,
        ensure_e4b_resident_fn=_ensure_e4b_resident,
    )
    _log(f"Finished v2.4.3 in {time.perf_counter() - t_start:.1f}s | eval_status={eval_report['status']}")
    return {"train": train_summary, "eval": eval_report}


def main() -> None:
    p = argparse.ArgumentParser(description="KVHawk v2.4.3 Cross-Covariance PLS Hub (E4B <-> Inkling)")
    p.add_argument("--dry-run-cpu", "--synthetic-dry-run", dest="dry_run_cpu", action="store_true")
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/v243_pls_run"))
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--num-bands", type=int, default=HUB_NUM_BANDS)
    p.add_argument("--stage1-bf16-steps", type=int, default=500)
    p.add_argument("--stage1-qat-steps", type=int, default=300)
    args = p.parse_args()

    if args.dry_run_cpu:
        run_synthetic_dry_run(output_json=args.output_json, output_dir=args.output_dir)
        return

    cfg = PLSHubTrainConfig(
        num_bands=int(args.num_bands),
        stage1_bf16_steps=int(args.stage1_bf16_steps),
        stage1_qat_steps=int(args.stage1_qat_steps),
    )
    run_live_v243(output_dir=args.output_dir, cfg=cfg)


if __name__ == "__main__":
    main()
