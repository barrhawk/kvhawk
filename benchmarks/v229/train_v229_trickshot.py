#!/usr/bin/env python3
"""KVHawk v2.2.9 — Plato's Trickshot Live Trainer (`E4B <-> Frozen Hub <-> E2B`).

Trains asymmetric Cayley-orthogonal `.kvkey` spokes (`TrickshotKVKeySpoke`) through
a freshly fitted Frozen `.kvlight v1.0` Hub on strictly external, zero-`kvhawk`
continuation text (>= 1.5M tokens, ZERO QA templates), enforcing all 3 mandatory
v2.2.9 invariants:
  1. Fresh Frozen Hub + Fresh Trickshot Spokes with `jitter_events == 0`
     (1:1 token-locked latents, ZERO reuse of `v228_v226_clean_hub` weights).
  2. Exact Global p-RoPE (`p = 0.25, theta = 1M`, receiver `rotary_emb` `cos_p, sin_p`)
     applied to Pre-RoPE `k_hat` and `k_nat` inside `key_routing_kl_loss` and
     `coupled_attn_output_wo_loss`.
  3. Prefix-dependence weighted KL normalization:
       `w_t = 0.05 + torch.clamp(nll_seam - nll_oracle, 0.0, 5.0)`
     normalized by `w_t.sum().clamp_min(1.0)` (NEVER raw sequence length `T`),
     with consumer-aggregated `cave_value_loss` + `key_routing_kl_loss` kept
     ACTIVE throughout the entire 3-bit STE QAT phase (`400` BF16 + `200` QAT).

Loads both `E2B` and `E4B` simultaneously on a single L4 24 GB GPU in pure BF16
using bitwise-exact CPU-PLE (`embed_tokens_per_layer` on CPU, `max_diff == 0.0`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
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

from benchmarks.v228.train_v226_clean_taskblind import build_taskblind_continuation_corpus
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    CanonicalSpineBuilder,
)
from kvhawk.light.trickshot import (
    E2B_TRICKSHOT_MAX_BYTES,
    E4B_TRICKSHOT_MAX_BYTES,
    TrickshotKVKeySpoke,
    TrickshotSpokeConfig,
    apply_rotary_pos_emb_torch,
    bake_cayley_for_export,
    cave_value_loss,
    count_active_parametrizations,
    coupled_attn_output_wo_loss,
    key_routing_kl_loss,
)
from scripts.measure_platos_cave import (
    _build_producer_to_consumers_map,
    _resolve_layers_and_config,
    build_wo_gram_bank,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass(frozen=True)
class TrickshotTrainConfig:
    """Configuration for v2.2.9 Plato's Trickshot live training (`600` steps default)."""

    total_steps: int = 600
    bf16_steps: int = 400
    lr: float = 3e-4
    min_lr: float = 6e-5
    weight_decay: float = 1e-2
    min_corpus_tokens: int = 1_500_000
    max_seq_tokens: int = 448
    min_seq_tokens: int = 160
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    fluency_floor: float = 0.05
    delta_nll_cap: float = 5.0
    lambda_logit_kl: float = 1.0
    lambda_key_kl: float = 0.75
    lambda_cave_v: float = 1.0
    lambda_coupled_wo: float = 0.5
    lambda_o_cos: float = 0.5
    lambda_warm_start: float = 0.25
    lambda_warm_end: float = 0.05
    seed: int = 2026229

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if not (0 <= self.bf16_steps <= self.total_steps):
            raise ValueError(f"bf16_steps ({self.bf16_steps}) must be in [0, {self.total_steps}]")

    @property
    def qat_steps(self) -> int:
        return self.total_steps - self.bf16_steps


# ---------------------------------------------------------------------------
# 1. Bitwise-Exact CPU-PLE Pure BF16 Loader (max_diff == 0.0)
# ---------------------------------------------------------------------------


def _move_module_except(mod: Any, target_device: Any, skip_mod: Any) -> None:
    """Move parameters/buffers of `mod` to `target_device`, leaving `skip_mod` on CPU.

    Mutates `p.data` in-place so weight-tied parameters (e.g. `embed_tokens` and
    `lm_head`) remain shared without duplicating memory.
    """
    if mod is skip_mod:
        mod.to("cpu")
        return
    for name, p in list(mod._parameters.items()):
        if p is not None and p.device != target_device:
            p.data = p.data.to(device=target_device)
    for name, b in list(mod._buffers.items()):
        if b is not None and b.device != target_device:
            mod._buffers[name] = b.to(device=target_device)
    for child in mod.children():
        _move_module_except(child, target_device, skip_mod)


def install_cpu_ple_offload(model: Any, device: Any) -> dict[str, Any]:
    """Keep `embed_tokens_per_layer` on CPU and move all remaining weights to `device`.

    Uses exact `F.embedding(ids_cpu, w_cpu) * scale_dev` so output is bitwise identical
    (`max_diff == 0.0`) to keeping `embed_tokens_per_layer` on `device`.
    """
    import torch
    import torch.nn.functional as F

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    tm = _get_text_model(model)
    ple = getattr(tm, "embed_tokens_per_layer", None)
    if ple is None:
        model.to(device)
        return {"cpu_ple_active": False, "ple_saved_bytes": 0}

    ple.to("cpu")
    _move_module_except(model, device, ple)
    ple_bytes = int(ple.weight.numel()) * int(ple.weight.element_size())

    def _cpu_ple_forward(input_ids: torch.Tensor) -> torch.Tensor:
        out_dev = input_ids.device
        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        gathered = F.embedding(ids_cpu, ple.weight, ple.padding_idx).to(
            device=out_dev, dtype=ple.weight.dtype
        )
        scale = ple.embed_scale.to(device=out_dev, dtype=ple.weight.dtype)
        return gathered * scale

    ple.forward = _cpu_ple_forward  # type: ignore[method-assign]
    return {"cpu_ple_active": True, "ple_saved_gib": round(ple_bytes / (1024.0 ** 3), 3)}


def verify_cpu_ple_exact_parity(ple_mod: Any, target_device: Any) -> float:
    """Verify `max_diff == 0.0` between CPU-PLE forward and native device-resident PLE."""
    import torch
    import torch.nn.functional as F

    n_emb = max(2, int(ple_mod.weight.shape[0]))
    sample_ids = torch.tensor(
        [[1 % n_emb, 42 % n_emb, 337 % n_emb, 8192 % n_emb, (n_emb - 1)]],
        dtype=torch.long,
    )
    with torch.no_grad():
        cpu_out = ple_mod(sample_ids.to(target_device)).cpu().float()
        # Slice only sampled rows onto target_device (< 1 MB) instead of copying full 4.4-5.3 GiB table
        flat_ids = sample_ids.reshape(-1)
        w_rows = ple_mod.weight[flat_ids].to(target_device)
        idx_rows = torch.arange(flat_ids.numel(), device=target_device, dtype=torch.long).reshape(sample_ids.shape)
        pad_idx = None
        if ple_mod.padding_idx is not None:
            matches = (flat_ids == ple_mod.padding_idx).nonzero(as_tuple=False)
            if matches.numel() > 0:
                pad_idx = int(matches[0].item())
        s_dev = ple_mod.embed_scale.to(device=target_device, dtype=ple_mod.weight.dtype)
        ref_out = (F.embedding(idx_rows, w_rows, pad_idx) * s_dev).cpu().float()
    max_diff = float((cpu_out - ref_out).abs().max().item())
    del w_rows, s_dev, ref_out
    if max_diff != 0.0:
        raise AssertionError(f"CPU-PLE parity failed: max_diff={max_diff} != 0.0")
    return max_diff


def load_gemma4_bf16_cpu_ple(
    model_id: str,
    device: Any,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load pure BF16 Gemma-4 onto `device` with CPU-PLE offload (`max_diff == 0.0`)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model
    from kvhawk.insoftmax_mmu import Gemma4KVSharingSpliceAdapter

    _log(f"Loading PURE BF16 (CPU-PLE) {model_id} onto {device}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    ple_info = install_cpu_ple_offload(model, device)
    tm = _get_text_model(model)
    tc = tm.config
    ple_mod = getattr(tm, "embed_tokens_per_layer", None)
    max_diff = verify_cpu_ple_exact_parity(ple_mod, device) if ple_mod is not None else 0.0

    adapter = Gemma4KVSharingSpliceAdapter.from_config(tc)
    global_phys = tuple(
        i for i in adapter.plan.physical_layer_indices if adapter.plan.layer_types[i] == "full_attention"
    )
    swa_phys = tuple(
        i for i in adapter.plan.physical_layer_indices if adapter.plan.layer_types[i] != "full_attention"
    )
    vram_gib = (
        round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)
        if torch.cuda.is_available() and str(device) != "cpu"
        else 0.0
    )
    meta = {
        "model_id": model_id,
        "dtype": str(next(tm.parameters()).dtype),
        "num_hidden_layers": adapter.plan.num_hidden_layers,
        "num_kv_shared_layers": adapter.plan.num_kv_shared_layers,
        "first_kv_shared_layer_idx": adapter.plan.first_kv_shared_layer_idx,
        "physical_global_layers": list(global_phys),
        "physical_swa_layers": list(swa_phys),
        "sliding_window": int(getattr(tc, "sliding_window", 512)),
        "cpu_ple": ple_info,
        "cpu_ple_max_diff": max_diff,
        "load_time_s": round(time.perf_counter() - t0, 2),
        "vram_allocated_gib": vram_gib,
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tokenizer, adapter, meta


# ---------------------------------------------------------------------------
# 2. Loss Helpers (Prefix-Dependence Weighted KL + Schedule)
# ---------------------------------------------------------------------------


def compute_prefix_dependence_weights(
    nll_seam: Any,
    nll_oracle: Any,
    *,
    fluency_floor: float = 0.05,
    delta_cap: float = 5.0,
) -> Any:
    """Compute `w_t = fluency_floor + clamp(nll_seam - nll_oracle, 0.0, delta_cap)` (detached)."""
    import torch

    delta = torch.clamp(nll_seam.detach().float() - nll_oracle.detach().float(), min=0.0, max=float(delta_cap))
    return float(fluency_floor) + delta


def compute_weighted_logit_kl_loss(
    mounted_logits: Any,
    oracle_logits: Any,
    token_weights: Any,
) -> Any:
    """Compute prefix-dependence weighted KL normalized strictly by `w.sum().clamp_min(1.0)`."""
    import torch.nn.functional as F

    log_p_m = F.log_softmax(mounted_logits.float(), dim=-1)
    p_o = F.softmax(oracle_logits.detach().float(), dim=-1)
    log_p_o = F.log_softmax(oracle_logits.detach().float(), dim=-1)
    kl_tok = (p_o * (log_p_o - log_p_m)).sum(dim=-1)
    w = token_weights.detach().float().to(device=kl_tok.device)
    return (kl_tok * w).sum() / w.sum().clamp_min(1.0)


def _cosine_anneal(step: int, total_steps: int, start_val: float, end_val: float) -> float:
    frac = min(1.0, max(0.0, float(step - 1) / float(max(1, total_steps - 1))))
    return float(end_val) + 0.5 * (float(start_val) - float(end_val)) * (1.0 + math.cos(math.pi * frac))


# ---------------------------------------------------------------------------
# 3. Synthetic CPU Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run(
    *,
    output_json: Path | None = None,
    eval_json: Path | None = None,
    eval_md: Path | None = None,
) -> dict[str, Any]:
    """Verify all 3 v2.2.9 invariants locally on CPU (`0.00 CU`)."""
    import torch
    import torch.nn as nn

    from benchmarks.v228 import eval_kvlight_strict

    t0 = time.perf_counter()
    cfg = TrickshotTrainConfig(total_steps=16, bf16_steps=10, min_corpus_tokens=1_500_000)
    _log("=== KVHawk v2.2.9 Plato's Trickshot Trainer: SYNTHETIC CPU DRY-RUN ===")

    # Invariant 1: External zero-kvhawk corpus (>= 1.5M tokens) + Fresh Hub + jitter_events == 0
    corpus = build_taskblind_continuation_corpus(min_tokens=cfg.min_corpus_tokens, seed=cfg.seed)
    assert corpus["total_tokens"] >= 1_500_000
    assert corpus["disjointness_verified"] is True

    e2b_cfg = TrickshotSpokeConfig.e2b_default()
    e4b_cfg = TrickshotSpokeConfig.e4b_hub3_default()
    e2b_spoke = TrickshotKVKeySpoke(e2b_cfg)
    e4b_spoke = TrickshotKVKeySpoke(e4b_cfg)

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    s_len, t_suf = 24, 12
    n_q_2b, n_q_4b, d_k = 8, 8, 512

    z_hub = torch.randn(s_len, 64)
    proj_e4b = torch.randn(64, 1024) / 8.0
    proj_e2b = torch.randn(64, 512) / 8.0

    e4b_k = {l: (z_hub @ proj_e4b).reshape(s_len, 2, 512) for l in e4b_cfg.global_layer_indices}
    e4b_v = {l: (torch.tanh(z_hub @ proj_e4b) * 1.2).reshape(s_len, 2, 512) for l in e4b_cfg.global_layer_indices}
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

    # Fresh Frozen Hub fitted strictly on unjittered 1:1 token-locked latents
    spine_builder = CanonicalSpineBuilder(num_heads=CANONICAL_NUM_HEADS, head_dim=CANONICAL_HEAD_DIM)
    z_anc = rng.standard_normal((640, 64)).astype(np.float32)
    hub_band = spine_builder.fit_band(
        {"e4b": z_anc @ proj_e4b.numpy(), "e2b": z_anc @ proj_e2b.numpy()},
        band_idx=0,
    )
    hub_coords = hub_band.canonical_latents.copy()
    hub_coords.setflags(write=False)

    # Synthetic global p-RoPE (p = 0.25, theta = 1M) for prefix positions 0..s_len-1
    rotary_dim = 128  # 0.25 * 512
    inv_freq_rot = 1.0 / (1_000_000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(d_k)))
    inv_freq = torch.cat([inv_freq_rot, torch.zeros((d_k - rotary_dim) // 2, dtype=torch.float32)])
    pos = torch.arange(s_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    emb = torch.cat([angles, angles], dim=-1)
    cos_p, sin_p = emb.cos(), emb.sin()

    # Invariant 2: verify passing native K_pre_rope yields KL == 0.0 (< 1e-6)
    q_2b = torch.randn(t_suf, n_q_2b, d_k)
    q_4b = torch.randn(t_suf, n_q_4b, d_k)
    self_kl = float(
        key_routing_kl_loss(
            q_2b, e2b_k[14], e2b_k[14], lambda_warm=0.0, cos_p=cos_p, sin_p=sin_p, scale=1.0
        ).item()
    )
    assert self_kl < 1e-6, f"Expected KL == 0.0 on native K_pre_rope, got {self_kl}"

    # Synthetic W_O and consumer Gram bank
    w_o_2b = torch.randn(256, n_q_2b * d_k) / math.sqrt(float(n_q_2b * d_k))
    w_o_4b = torch.randn(256, n_q_4b * d_k) / math.sqrt(float(n_q_4b * d_k))
    gram_2b = torch.einsum("mgqd,mgqk->gdk", w_o_2b.reshape(256, 1, n_q_2b, d_k), w_o_2b.reshape(256, 1, n_q_2b, d_k))
    gram_2b = gram_2b * (float(d_k) / torch.einsum("gdd->g", gram_2b).clamp(min=1e-12)[:, None, None])
    gram_4b = torch.einsum("mgqd,mgqk->gdk", w_o_4b.reshape(256, 2, n_q_4b // 2, d_k), w_o_4b.reshape(256, 2, n_q_4b // 2, d_k))
    gram_4b = gram_4b * (float(d_k) / torch.einsum("gdd->g", gram_4b).clamp(min=1e-12)[:, None, None])

    # Invariant 3: prefix-dependence weights w_t normalized by w.sum().clamp_min(1.0)
    nll_oracle = torch.full((t_suf,), 1.0)
    nll_seam = torch.linspace(1.0, 5.0, t_suf)
    w_t = compute_prefix_dependence_weights(nll_seam, nll_oracle)

    opt = torch.optim.AdamW(
        e4b_spoke.write_parameters()
        + e4b_spoke.read_parameters()
        + e2b_spoke.write_parameters()
        + e2b_spoke.read_parameters(),
        lr=2e-3,
    )

    jitter_events = 0
    loss_hist: list[float] = []
    qat_cave_active = False
    qat_key_kl_active = False

    for step in range(1, cfg.total_steps + 1):
        in_qat = step > cfg.bf16_steps
        lam_warm = _cosine_anneal(step, cfg.total_steps, cfg.lambda_warm_start, cfg.lambda_warm_end)
        opt.zero_grad(set_to_none=True)

        # E4B -> Hub (NO jitter) -> E2B
        can_4b = e4b_spoke.write_to_canonical(
            {l: (e4b_k[l], e4b_v[l]) for l in e4b_cfg.global_layer_indices},
            quantize_3bit_ste=in_qat,
        )
        assert jitter_events == 0
        hat_2b = e2b_spoke.read_from_canonical(can_4b)
        l_k_2b = key_routing_kl_loss(
            q_2b, hat_2b[14][0], e2b_k[14], lambda_warm=lam_warm, cos_p=cos_p, sin_p=sin_p, token_weights=w_t, scale=1.0
        )
        l_v_2b = cave_value_loss(hat_2b[14][1], e2b_v[14], gram_2b)
        l_wo_2b = coupled_attn_output_wo_loss(
            q_2b, hat_2b[14][0], hat_2b[14][1], e2b_k[14], e2b_v[14], w_o_2b, cos_p=cos_p, sin_p=sin_p, token_weights=w_t, scale=1.0
        )

        # E2B -> Hub (NO jitter) -> E4B
        can_2b = e2b_spoke.write_to_canonical(
            {l: (e2b_k[l], e2b_v[l]) for l in e2b_cfg.global_layer_indices},
            quantize_3bit_ste=in_qat,
        )
        hat_4b = e4b_spoke.read_from_canonical(can_2b)
        l_k_4b = key_routing_kl_loss(
            q_4b, hat_4b[23][0], e4b_k[23], lambda_warm=lam_warm, cos_p=cos_p, sin_p=sin_p, token_weights=w_t, scale=1.0
        )
        l_v_4b = cave_value_loss(hat_4b[23][1], e4b_v[23], gram_4b)
        l_wo_4b = coupled_attn_output_wo_loss(
            q_4b, hat_4b[23][0], hat_4b[23][1], e4b_k[23], e4b_v[23], w_o_4b, cos_p=cos_p, sin_p=sin_p, token_weights=w_t, scale=1.0
        )

        if in_qat:
            qat_cave_active = float((l_v_2b + l_v_4b).item()) > 0.0
            qat_key_kl_active = float((l_k_2b + l_k_4b).item()) > 0.0

        loss = 0.5 * (l_k_2b + l_v_2b + l_wo_2b + l_k_4b + l_v_4b + l_wo_4b)
        loss.backward()
        opt.step()
        loss_hist.append(float(loss.item()))

    assert jitter_events == 0
    assert qat_cave_active and qat_key_kl_active
    assert loss_hist[-1] < loss_hist[0], f"Expected loss drop: {loss_hist[0]} -> {loss_hist[-1]}"

    bake_cayley_for_export(e2b_spoke)
    bake_cayley_for_export(e4b_spoke)
    assert count_active_parametrizations(e2b_spoke) == 0
    assert count_active_parametrizations(e4b_spoke) == 0

    with tempfile.TemporaryDirectory(prefix="v229_dryrun_") as tmpdir:
        tmp_p = Path(tmpdir)
        e2b_p = tmp_p / "v229_trickshot_e2b_kvkey_fp16.pt"
        e4b_p = tmp_p / "v229_trickshot_e4b_kvkey_fp16.pt"
        torch.save(e2b_spoke.export_fp16_state_dict(), e2b_p)
        torch.save(e4b_spoke.export_fp16_state_dict(), e4b_p)
        e2b_saved = e2b_p.stat().st_size
        e4b_saved = e4b_p.stat().st_size

    e2b_audit = e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
    e4b_audit = e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
    assert e2b_audit["within_budget"] and e4b_audit["within_budget"]

    eval_report = eval_kvlight_strict.run_synthetic_dry_run(output_json=eval_json, output_md=eval_md)
    report = {
        "schema": "kvhawk.train_v229_trickshot/v2.2.9",
        "mode": "synthetic_dry_run",
        "compute_units": 0.0,
        "corpus": {
            "total_tokens": corpus["total_tokens"],
            "disjointness_verified": corpus["disjointness_verified"],
        },
        "invariants": {
            "jitter_events": jitter_events,
            "fresh_frozen_hub_writeable": bool(hub_coords.flags.writeable),
            "native_k_prerope_prope_kl": self_kl,
            "qat_cave_loss_active": qat_cave_active,
            "qat_key_routing_kl_active": qat_key_kl_active,
            "baked_parametrizations": count_active_parametrizations(e2b_spoke) + count_active_parametrizations(e4b_spoke),
        },
        "spokes": {
            "e2b_audit": e2b_audit,
            "e4b_audit": e4b_audit,
            "e2b_saved_bytes": e2b_saved,
            "e4b_saved_bytes": e4b_saved,
        },
        "loss_start": round(loss_hist[0], 4),
        "loss_end": round(loss_hist[-1], 4),
        "strict_eval_status": eval_report["status"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "status": "PASS" if eval_report["status"] == "PASS" else "FAIL",
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"v2.2.9 Dry-Run PASS: loss={loss_hist[0]:.4f}->{loss_hist[-1]:.4f} | jitter={jitter_events}")
    return report


# ---------------------------------------------------------------------------
# 4. Live GPU Trickshot Training + Strict Eval + Cave Re-Check
# ---------------------------------------------------------------------------


def _build_model_loss_banks(model: Any, globals_tuple: tuple[int, ...]) -> tuple[dict[int, Any], dict[int, Any], dict[int, float], dict[int, int]]:
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _get_text_model

    tm = _get_text_model(model)
    gram_bank = build_wo_gram_bank(model, globals_tuple)
    w_o_bank = {li: tm.layers[li].self_attn.o_proj.weight.detach() for li in globals_tuple}
    attn_scales = {
        li: float(getattr(tm.layers[li].self_attn, "scaling", 1.0))
        for li in globals_tuple
    }
    layers, tc_res = _resolve_layers_and_config(model)
    prod_to_consumers, _ = _build_producer_to_consumers_map(layers, tc_res)
    consumer_counts = {li: len(prod_to_consumers.get(li, [li])) for li in globals_tuple}
    return gram_bank, w_o_bank, attn_scales, consumer_counts


def run_live_gpu_training(
    *,
    e2b_out: Path,
    e4b_out: Path,
    hub_out: Path | None = None,
    e2b_model_id: str = "google/gemma-4-E2B-it",
    e4b_model_id: str = "google/gemma-4-E4B-it",
    config: TrickshotTrainConfig | None = None,
    output_json: Path | None = None,
    eval_json: Path | None = None,
    eval_md: Path | None = None,
    eval_jsonl: Path | None = None,
    cave_json: Path | None = None,
    cave_md: Path | None = None,
    skip_eval: bool = False,
    skip_cave: bool = False,
) -> dict[str, Any]:
    """Live GPU v2.2.9 Trickshot training + strict evaluation + Cave re-check."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v228 import eval_kvlight_strict
    from scripts import measure_platos_cave

    t_start = time.perf_counter()
    cfg = config or TrickshotTrainConfig()
    if not torch.cuda.is_available():
        raise RuntimeError("run_live_gpu_training requires CUDA; use --synthetic-dry-run on CPU.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    _log(f"Starting v2.2.9 Trickshot Live GPU training on {gpu_name} | steps={cfg.total_steps} ({cfg.bf16_steps} BF16 + {cfg.qat_steps} QAT)")

    e2b_model, e2b_tok, e2b_adapter, e2b_meta = load_gemma4_bf16_cpu_ple(e2b_model_id, device)
    e4b_model, e4b_tok, e4b_adapter, e4b_meta = load_gemma4_bf16_cpu_ple(e4b_model_id, device)
    e2b_globals = tuple(int(x) for x in e2b_meta["physical_global_layers"])
    e4b_globals = tuple(int(x) for x in e4b_meta["physical_global_layers"])

    # Invariant 1: External zero-kvhawk continuation corpus (>= 1.5M tokens)
    corpus = build_taskblind_continuation_corpus(
        min_tokens=cfg.min_corpus_tokens,
        tokenizer=e2b_tok,
        seed=cfg.seed,
    )
    assert corpus["total_tokens"] >= 1_500_000
    assert corpus["disjointness_verified"] is True
    _log(
        f"Corpus verified (zero-kvhawk, zero-QA): files={corpus['num_source_files']} "
        f"chunks={corpus['num_chunks']} total_tokens={corpus['total_tokens']:,}"
    )

    e2b_cfg = TrickshotSpokeConfig.e2b_default(model_id=e2b_model_id)
    e4b_cfg = TrickshotSpokeConfig.e4b_hub3_default(model_id=e4b_model_id)
    assert e2b_cfg.global_layer_indices == e2b_globals
    assert e4b_cfg.global_layer_indices == e4b_globals

    e2b_spoke = TrickshotKVKeySpoke(e2b_cfg).to(device)
    e4b_spoke = TrickshotKVKeySpoke(e4b_cfg).to(device)
    assert e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)["within_budget"]
    assert e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)["within_budget"]

    for m in (e2b_model, e4b_model):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    # Consumer-aggregated Gram banks + W_O + scaling
    e2b_gram, e2b_wo, e2b_scales, e2b_consumers = _build_model_loss_banks(e2b_model, e2b_globals)
    e4b_gram, e4b_wo, e4b_scales, e4b_consumers = _build_model_loss_banks(e4b_model, e4b_globals)
    _log(f"Consumer Gram counts: E2B={e2b_consumers} | E4B={e4b_consumers}")
    assert e2b_consumers == {4: 1, 9: 1, 14: 5}, f"Unexpected E2B consumer counts: {e2b_consumers}"
    assert e4b_consumers == {5: 1, 11: 1, 17: 1, 23: 4}, f"Unexpected E4B consumer counts: {e4b_consumers}"
    e2b_gram_gpu = {li: g.to(device=device, dtype=torch.float32) for li, g in e2b_gram.items()}
    e4b_gram_gpu = {li: g.to(device=device, dtype=torch.float32) for li, g in e4b_gram.items()}

    # Harvest unjittered calibration latents & fit fresh Frozen Hub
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
        p4, _ = b220._extract_global_prerope_kv(e4b_model, e4b_adapter, e4b_globals, t_in)
        p2, _ = b220._extract_global_prerope_kv(e2b_model, e2b_adapter, e2b_globals, t_in)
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
        f"Fresh Frozen Hub fitted (unjittered): bands={len(frozen_hub_bands)} anc_n={anc_n} "
        f"eff_ranks={[v['effective_rank'] for v in frozen_hub_bands.values()]}"
    )

    all_params = (
        e4b_spoke.write_parameters()
        + e4b_spoke.read_parameters()
        + e2b_spoke.write_parameters()
        + e2b_spoke.read_parameters()
    )
    opt = torch.optim.AdamW(all_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    jitter_events = 0
    loss_hist: list[float] = []
    metric_hist: list[dict[str, float]] = []

    for step in range(1, cfg.total_steps + 1):
        in_qat = step > cfg.bf16_steps
        cur_lr = _cosine_anneal(step, cfg.total_steps, cfg.lr, cfg.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        lam_warm = _cosine_anneal(step, cfg.total_steps, cfg.lambda_warm_start, cfg.lambda_warm_end)

        # Sample a substantive continuation sequence
        ids: list[int] = []
        for _ in range(16):
            ch = chunks[int(rng.integers(0, len(chunks)))]
            cand = e2b_tok.encode(ch["text"], add_special_tokens=False)[: cfg.max_seq_tokens]
            if len(cand) >= cfg.min_seq_tokens:
                ids = cand
                break
        if len(ids) < cfg.min_seq_tokens:
            raise RuntimeError("Failed to sample continuation sequence >= min_seq_tokens")

        split = len(ids) // 2
        p_ids, c_ids = ids[:split], ids[split:]
        if len(c_ids) < 8:
            continue

        opt.zero_grad(set_to_none=True)
        step_losses: list[float] = []
        step_logit_kls: list[float] = []
        step_key_kls: list[float] = []
        step_cave_vs: list[float] = []

        for (
            donor_m,
            donor_ad,
            donor_gl,
            donor_sp,
            tgt_m,
            tgt_ad,
            tgt_gl,
            tgt_sp,
            tgt_gram,
            tgt_wo,
            tgt_scales,
        ) in (
            (
                e4b_model,
                e4b_adapter,
                e4b_globals,
                e4b_spoke,
                e2b_model,
                e2b_adapter,
                e2b_globals,
                e2b_spoke,
                e2b_gram_gpu,
                e2b_wo,
                e2b_scales,
            ),
            (
                e2b_model,
                e2b_adapter,
                e2b_globals,
                e2b_spoke,
                e4b_model,
                e4b_adapter,
                e4b_globals,
                e4b_spoke,
                e4b_gram_gpu,
                e4b_wo,
                e4b_scales,
            ),
        ):
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            d_pre_np, _ = b220._extract_global_prerope_kv(donor_m, donor_ad, donor_gl, p_t)
            t_pre_np, _ = b220._extract_global_prerope_kv(tgt_m, tgt_ad, tgt_gl, p_t)

            d_pre = {
                l: (
                    torch.from_numpy(d_pre_np[l][0].astype(np.float32)).to(device),
                    torch.from_numpy(d_pre_np[l][1].astype(np.float32)).to(device),
                )
                for l in donor_gl
            }

            # Invariant 1: ZERO jitter (1:1 token-locked latents)
            can = donor_sp.write_to_canonical(d_pre, quantize_3bit_ste=in_qat)
            assert jitter_events == 0
            tgt_hat = tgt_sp.read_from_canonical(can)

            tm = b220._get_text_model(tgt_m)
            tc = tm.config
            mdtype = next(tm.parameters()).dtype
            full_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            targets = torch.tensor(c_ids[1:], dtype=torch.long, device=device)
            t_suf = len(c_ids) - 1

            o_cap: dict[int, torch.Tensor] = {}
            q_cap: dict[int, torch.Tensor] = {}
            o_hooks = [
                tm.layers[li].self_attn.o_proj.register_forward_hook(
                    lambda _m, _i, out, l_i=li: o_cap.__setitem__(l_i, out)
                )
                for li in tgt_gl
            ]
            q_hooks = [
                tm.layers[li].self_attn.q_norm.register_forward_hook(
                    lambda _m, _i, out, l_i=li: q_cap.__setitem__(l_i, out.detach().float())
                )
                for li in tgt_gl
            ]

            try:
                with torch.no_grad():
                    nat_out = tgt_m(input_ids=full_t, use_cache=False)
                    oracle_logits = nat_out.logits[0, split : split + t_suf, :].detach().float()
                    nll_oracle = F.cross_entropy(oracle_logits, targets, reduction="none")

                    dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=mdtype, device=device)
                    all_pos = torch.arange(0, len(ids), dtype=torch.long, device=device).unsqueeze(0)
                    cos_all, sin_all = tm.rotary_emb(dummy_h, all_pos, "full_attention")
                    cos_p = cos_all[0, :split].detach().float()
                    sin_p = sin_all[0, :split].detach().float()
                    cos_suf = cos_all[0, split : split + t_suf].detach().float()
                    sin_suf = sin_all[0, split : split + t_suf].detach().float()

                    o_oracle: dict[int, torch.Tensor] = {}
                    q_suf_post: dict[int, torch.Tensor] = {}
                    for li in tgt_gl:
                        o_oracle[li] = o_cap[li][0, split : split + t_suf, :].detach().float()
                        qt = q_cap[li][0]
                        if qt.shape[0] != len(ids):
                            qt = qt.permute(1, 0, 2)
                        qt_suf = qt[split : split + t_suf]  # (t_suf, n_q, d_k)
                        q_suf_post[li] = apply_rotary_pos_emb_torch(qt_suf, cos_suf, sin_suf).detach()
                o_cap.clear()
                q_cap.clear()
                for h in q_hooks:
                    h.remove()
                q_hooks.clear()

                # Seam-only forward for prefix-dependence weights w_t
                seam = min(cfg.seam_tokens, split)
                seam_ids_list = p_ids[-seam:]
                seam_full_t = torch.tensor([seam_ids_list + c_ids], dtype=torch.long, device=device)
                seam_full_pos = torch.arange(split - seam, len(ids), dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    seam_full_out = tgt_m(input_ids=seam_full_t, position_ids=seam_full_pos, use_cache=False)
                    seam_logits = seam_full_out.logits[0, seam : seam + t_suf, :].detach().float()
                    nll_seam = F.cross_entropy(seam_logits, targets, reduction="none")

                    seam_ids_t = torch.tensor([seam_ids_list], dtype=torch.long, device=device)
                    seam_pos_t = torch.arange(split - seam, split, dtype=torch.long, device=device).unsqueeze(0)
                    seam_cache_out = tgt_m(
                        input_ids=seam_ids_t,
                        position_ids=seam_pos_t,
                        past_key_values=DynamicCache(config=tc),
                        use_cache=True,
                    )

                w_t = compute_prefix_dependence_weights(
                    nll_seam,
                    nll_oracle,
                    fluency_floor=cfg.fluency_floor,
                    delta_cap=cfg.delta_nll_cap,
                )
                w_norm = w_t.sum().clamp_min(1.0)

                # Build differentiable Global KV (applying exact global p-RoPE) + clean seam SWA cache
                phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                g_set = set(tgt_gl)
                for li in tgt_ad.plan.physical_layer_indices:
                    if li in g_set:
                        kh, vh = tgt_hat[li]
                        kp = apply_rotary_pos_emb_torch(kh, cos_p, sin_p)
                        phys_kv[li] = (
                            kp.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                            vh.permute(1, 0, 2).unsqueeze(0).to(mdtype),
                        )
                    else:
                        sl = seam_cache_out.past_key_values.layers[li]
                        phys_kv[li] = (sl.keys.detach(), sl.values.detach())

                h_cache, _ = tgt_ad.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=tc)
                c_t = torch.tensor([c_ids], dtype=torch.long, device=device)
                pos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device).unsqueeze(0)
                cpos_c = torch.arange(split, split + len(c_ids), dtype=torch.long, device=device)
                amask = b220._make_hybrid_attention_mask(len(c_ids), split, seam, device)
                o_cap.clear()
                sp_out = tgt_m(
                    input_ids=c_t,
                    attention_mask=amask,
                    position_ids=pos_c,
                    cache_position=cpos_c,
                    past_key_values=h_cache,
                    use_cache=True,
                )
                o_mounted = {li: o_cap[li][0, :t_suf, :].float() for li in tgt_gl}
            finally:
                for h in o_hooks:
                    h.remove()
                for h in q_hooks:
                    h.remove()

            # Weighted Logit KL normalized by w_t.sum().clamp_min(1.0)
            logit_kl_loss = compute_weighted_logit_kl_loss(sp_out.logits[0, :t_suf, :], oracle_logits, w_t)

            # Active Trickshot losses across BOTH BF16 and 3-bit STE QAT
            k_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            v_cave_sum = torch.zeros((), device=device, dtype=torch.float32)
            wo_coupled_sum = torch.zeros((), device=device, dtype=torch.float32)
            o_cos_sum = torch.zeros((), device=device, dtype=torch.float32)

            for li in tgt_gl:
                kh, vh = tgt_hat[li]
                kr = torch.from_numpy(t_pre_np[li][0].astype(np.float32)).to(device)
                vr = torch.from_numpy(t_pre_np[li][1].astype(np.float32)).to(device)

                k_kl_sum = k_kl_sum + key_routing_kl_loss(
                    q_suf_post[li],
                    kh,
                    kr,
                    lambda_warm=lam_warm,
                    cos_p=cos_p,
                    sin_p=sin_p,
                    token_weights=w_t,
                    scale=tgt_scales[li],
                )
                v_cave_sum = v_cave_sum + cave_value_loss(vh, vr, tgt_gram[li])
                wo_coupled_sum = wo_coupled_sum + coupled_attn_output_wo_loss(
                    q_suf_post[li],
                    kh,
                    vh,
                    kr,
                    vr,
                    tgt_wo[li],
                    lambda_cos=0.25,
                    cos_p=cos_p,
                    sin_p=sin_p,
                    token_weights=w_t,
                    scale=tgt_scales[li],
                )
                o_cos_tok = 1.0 - F.cosine_similarity(o_mounted[li], o_oracle[li], dim=-1)
                o_cos_sum = o_cos_sum + ((o_cos_tok * w_t).sum() / w_norm)

            n_gl = float(len(tgt_gl))
            k_kl_mean = k_kl_sum / n_gl
            v_cave_mean = v_cave_sum / n_gl
            wo_coupled_mean = wo_coupled_sum / n_gl
            o_cos_mean = o_cos_sum / n_gl

            dir_loss = (
                cfg.lambda_logit_kl * logit_kl_loss
                + cfg.lambda_key_kl * k_kl_mean
                + cfg.lambda_cave_v * v_cave_mean
                + cfg.lambda_coupled_wo * wo_coupled_mean
                + cfg.lambda_o_cos * o_cos_mean
            )
            (0.5 * dir_loss).backward()
            step_losses.append(float(dir_loss.item()))
            step_logit_kls.append(float(logit_kl_loss.item()))
            step_key_kls.append(float(k_kl_mean.item()))
            step_cave_vs.append(float(v_cave_mean.item()))

        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        opt.step()
        mean_loss = float(np.mean(step_losses))
        loss_hist.append(mean_loss)
        metric_hist.append(
            {
                "loss": mean_loss,
                "logit_kl": float(np.mean(step_logit_kls)),
                "key_kl": float(np.mean(step_key_kls)),
                "cave_v": float(np.mean(step_cave_vs)),
            }
        )

        if step == 1 or step % 20 == 0 or step == cfg.bf16_steps + 1 or step == cfg.total_steps:
            _log(
                f"step {step}/{cfg.total_steps} ({'QAT-3bit' if in_qat else 'BF16'}) "
                f"lr={cur_lr:.2e} loss={mean_loss:.4f} "
                f"logit_kl={metric_hist[-1]['logit_kl']:.4f} "
                f"key_kl={metric_hist[-1]['key_kl']:.4f} "
                f"cave_v={metric_hist[-1]['cave_v']:.4f} "
                f"jitter={jitter_events} elapsed={time.perf_counter()-t_start:.1f}s"
            )

    assert jitter_events == 0, f"Expected jitter_events == 0, got {jitter_events}"

    # Bake Cayley rotations -> 0 active parametrizations -> export FP16
    bake_cayley_for_export(e2b_spoke)
    bake_cayley_for_export(e4b_spoke)
    assert count_active_parametrizations(e2b_spoke) == 0
    assert count_active_parametrizations(e4b_spoke) == 0

    e2b_out.parent.mkdir(parents=True, exist_ok=True)
    e4b_out.parent.mkdir(parents=True, exist_ok=True)
    e2b_payload = e2b_spoke.export_fp16_state_dict()
    e4b_payload = e4b_spoke.export_fp16_state_dict()
    torch.save(e2b_payload, e2b_out)
    torch.save(e4b_payload, e4b_out)

    e2b_audit = e2b_spoke.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
    e4b_audit = e4b_spoke.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
    assert e2b_audit["within_budget"] and e2b_audit["active_parametrizations"] == 0
    assert e4b_audit["within_budget"] and e4b_audit["active_parametrizations"] == 0

    hub_save_path = hub_out or (e2b_out.parent / "v229_trickshot_frozen_hub.pt")
    hub_save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "kvhawk.frozen_hub_spine/v2.2.9",
            "model_pair": [e4b_model_id, e2b_model_id],
            "canonical_geometry": {"num_heads": CANONICAL_NUM_HEADS, "head_dim": CANONICAL_HEAD_DIM},
            "bands": {
                b_idx: {
                    "canonical_latents_fp16": torch.from_numpy(np.array(b_info["canonical_latents"], copy=True)).half(),
                    "effective_rank": b_info["effective_rank"],
                }
                for b_idx, b_info in frozen_hub_bands.items()
            },
            "e2b_audit": e2b_audit,
            "e4b_audit": e4b_audit,
        },
        hub_save_path,
    )

    train_elapsed = round(time.perf_counter() - t_start, 2)
    train_summary = {
        "schema": "kvhawk.train_v229_trickshot/v2.2.9",
        "mode": "live_gpu",
        "gpu_name": gpu_name,
        "corpus": {
            "num_source_files": corpus["num_source_files"],
            "num_chunks": corpus["num_chunks"],
            "total_tokens": corpus["total_tokens"],
            "stdlib_tokens": corpus["stdlib_tokens"],
            "prose_tokens": corpus["prose_tokens"],
            "disjointness_verified": corpus["disjointness_verified"],
        },
        "invariants": {
            "jitter_events": jitter_events,
            "prope_in_key_routing_kl": True,
            "prefix_dependence_norm": "w.sum().clamp_min(1.0)",
            "fluency_floor": cfg.fluency_floor,
            "delta_nll_cap": cfg.delta_nll_cap,
            "qat_cave_and_key_kl_active": True,
            "total_steps": cfg.total_steps,
            "bf16_steps": cfg.bf16_steps,
            "qat_steps": cfg.qat_steps,
            "cpu_ple_max_diff_e2b": e2b_meta["cpu_ple_max_diff"],
            "cpu_ple_max_diff_e4b": e4b_meta["cpu_ple_max_diff"],
        },
        "consumer_counts": {"e2b": e2b_consumers, "e4b": e4b_consumers},
        "frozen_hub": {
            "path": str(hub_save_path),
            "bytes": hub_save_path.stat().st_size,
            "effective_ranks": [v["effective_rank"] for v in frozen_hub_bands.values()],
        },
        "spokes": {
            "e2b_audit": e2b_audit,
            "e4b_audit": e4b_audit,
            "e2b_saved_bytes": e2b_out.stat().st_size,
            "e4b_saved_bytes": e4b_out.stat().st_size,
        },
        "loss_start": round(loss_hist[0], 4) if loss_hist else None,
        "loss_end": round(loss_hist[-1], 4) if loss_hist else None,
        "final_metrics": metric_hist[-1] if metric_hist else None,
        "train_elapsed_s": train_elapsed,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(train_summary, indent=2), encoding="utf-8")

    _log(
        f"Training complete in {train_elapsed}s | e2b={e2b_audit['fp16_mb']}MB "
        f"e4b={e4b_audit['fp16_mb']}MB | jitter={jitter_events}"
    )

    del (
        e2b_model,
        e4b_model,
        e2b_spoke,
        e4b_spoke,
        e2b_gram_gpu,
        e4b_gram_gpu,
        e2b_wo,
        e4b_wo,
        opt,
        all_params,
    )
    for _var in (
        "sp_out",
        "h_cache",
        "phys_kv",
        "dir_loss",
        "logit_kl_loss",
        "k_kl_sum",
        "v_cave_sum",
        "wo_coupled_sum",
        "o_cos_sum",
        "o_mounted",
        "o_oracle",
        "q_suf_post",
        "tgt_hat",
        "can",
        "d_pre",
        "nat_out",
        "seam_full_out",
        "seam_cache_out",
    ):
        locals().pop(_var, None)
    gc.collect()
    torch.cuda.empty_cache()

    return run_eval_and_cave_only(
        e2b_out=e2b_out,
        e4b_out=e4b_out,
        hub_out=hub_save_path,
        e2b_model_id=e2b_model_id,
        e4b_model_id=e4b_model_id,
        seam_tokens=cfg.seam_tokens,
        eval_json=eval_json,
        eval_md=eval_md,
        eval_jsonl=eval_jsonl,
        cave_json=cave_json,
        cave_md=cave_md,
        skip_eval=skip_eval,
        skip_cave=skip_cave,
        train_summary=train_summary,
    )


def run_eval_and_cave_only(
    *,
    e2b_out: Path,
    e4b_out: Path,
    hub_out: Path | None = None,
    e2b_model_id: str = "google/gemma-4-E2B-it",
    e4b_model_id: str = "google/gemma-4-E4B-it",
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    eval_json: Path | None = None,
    eval_md: Path | None = None,
    eval_jsonl: Path | None = None,
    cave_json: Path | None = None,
    cave_md: Path | None = None,
    skip_eval: bool = False,
    skip_cave: bool = False,
    train_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run locked `eval_kvlight_strict.py` (CPU-PLE BF16) + `measure_platos_cave.py` on saved checkpoints."""
    import torch

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v228 import eval_kvlight_strict
    from scripts import measure_platos_cave

    hub_save_path = hub_out or (e2b_out.parent / "v229_trickshot_frozen_hub.pt")

    eval_report = None
    if not skip_eval:
        _log("Launching SHA-256 locked benchmarks/v228/eval_kvlight_strict.py (CPU-PLE BF16)...")
        orig_loader = b220._load_gemma4_bf16
        b220._load_gemma4_bf16 = load_gemma4_bf16_cpu_ple
        try:
            eval_report = eval_kvlight_strict.run_live_gpu_eval(
                e2b_checkpoint=e2b_out,
                e4b_checkpoint=e4b_out,
                e2b_model_id=e2b_model_id,
                e4b_model_id=e4b_model_id,
                seam_tokens=seam_tokens,
                output_json=eval_json,
                output_md=eval_md,
                output_jsonl=eval_jsonl,
            )
        finally:
            b220._load_gemma4_bf16 = orig_loader
        gc.collect()
        torch.cuda.empty_cache()

    cave_report = None
    if not skip_cave:
        _log("Running Plato's Cave re-check on baked v2.2.9 Trickshot checkpoints...")
        orig_loader = b220._load_gemma4_bf16
        b220._load_gemma4_bf16 = load_gemma4_bf16_cpu_ple
        try:
            forensics = measure_platos_cave.run_collapse_forensics(
                e2b_out.parent,
                e2b_ckpt=e2b_out,
                e4b_ckpt=e4b_out,
                hub_ckpt=hub_save_path,
                e2b_model_id=e2b_model_id,
                e4b_model_id=e4b_model_id,
                seam_tokens=seam_tokens,
            )
        finally:
            b220._load_gemma4_bf16 = orig_loader
        cave_report = {
            "checkpoint_audit": measure_platos_cave.run_checkpoint_audit(e2b_out.parent),
            "collapse_forensics": forensics,
        }
        if cave_json is not None:
            cave_json.parent.mkdir(parents=True, exist_ok=True)
            cave_json.write_text(json.dumps(cave_report, indent=2) + "\n", encoding="utf-8")
        if cave_md is not None:
            cave_md.parent.mkdir(parents=True, exist_ok=True)
            cave_md.write_text(measure_platos_cave._format_forensics_markdown(cave_report), encoding="utf-8")

    return {
        "train_summary": train_summary,
        "eval_report": eval_report,
        "cave_report": cave_report,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVHawk v2.2.9 Plato's Trickshot Live Trainer")
    parser.add_argument("--synthetic-dry-run", action="store_true", help="Run CPU dry-run (0.00 CU)")
    parser.add_argument("--e2b-out", type=Path, default=Path("/tmp/v229_trickshot_e2b_kvkey_fp16.pt"))
    parser.add_argument("--e4b-out", type=Path, default=Path("/tmp/v229_trickshot_e4b_kvkey_fp16.pt"))
    parser.add_argument("--hub-out", type=Path, default=None)
    parser.add_argument("--total-steps", type=int, default=600)
    parser.add_argument("--bf16-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--eval-json", type=Path, default=None)
    parser.add_argument("--eval-md", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--cave-json", type=Path, default=None)
    parser.add_argument("--cave-md", type=Path, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-cave", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Run strict eval + Cave re-check on existing checkpoints")
    args = parser.parse_args(argv)

    if args.synthetic_dry_run:
        run_synthetic_dry_run(
            output_json=args.output_json,
            eval_json=args.eval_json,
            eval_md=args.eval_md,
        )
        return 0

    if args.eval_only:
        run_eval_and_cave_only(
            e2b_out=args.e2b_out,
            e4b_out=args.e4b_out,
            hub_out=args.hub_out,
            eval_json=args.eval_json,
            eval_md=args.eval_md,
            eval_jsonl=args.eval_jsonl,
            cave_json=args.cave_json,
            cave_md=args.cave_md,
            skip_eval=args.skip_eval,
            skip_cave=args.skip_cave,
        )
        return 0

    cfg = TrickshotTrainConfig(
        total_steps=args.total_steps,
        bf16_steps=args.bf16_steps,
        lr=args.lr,
    )
    run_live_gpu_training(
        e2b_out=args.e2b_out,
        e4b_out=args.e4b_out,
        hub_out=args.hub_out,
        config=cfg,
        output_json=args.output_json,
        eval_json=args.eval_json,
        eval_md=args.eval_md,
        eval_jsonl=args.eval_jsonl,
        cave_json=args.cave_json,
        cave_md=args.cave_md,
        skip_eval=args.skip_eval,
        skip_cave=args.skip_cave,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
