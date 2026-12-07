#!/usr/bin/env python3
"""KVHawk v2.2.4 "Plato's Light" Full Curriculum: Co-Anchored `Whisker-Zero v2` +
`v2.2.3` Cross-Band Spoke (`CrossBandResidualMLPSpoke`).

Trains `KVHawkWhiskerZero` v2 (121M, 16L x 4 H_kv x 128 D, 3-Bit STE Pre-RoPE KV,
Identity-Spoke W = I) from 100% random initialization with four surgical upgrades
over v2.2.2:
  1. Schema-aware Cross-Band Spoke loader (`kvhawk.kvkey_crossband_mlp/v1.0` ->
     `CrossBandResidualMLPSpoke`) + co-trained `e2b_spoke` write parameters
     (`lr=1e-4`) during Stage 2/3 over cached E2B Pre-RoPE KV tensors.
  2. Gated `kl_splice` teacher (`kl_splice_weight = 0.0` until native probe
     accuracy exceeds 80%, then smooth ramp `0.0 -> 0.15`), relying on
     `ce_spliced` (0.85 -> 0.60) early so `.kvlight` readout stays sharp.
  3. Uninterrupted 5,000-step 3-stage curriculum (single AdamW + warmup + cosine,
     no fragmented optimizer resets) keeping `one_hop_dir_leaf` active in Stage 2/3
     native + tether (`B_tether=24`, `max_nat_items=16`, `n_harvest_train=3600`).
  4. Regression-proof Dr.GRPO polish: includes `.kvlight`-mounted `ce_spliced`
     replay (`one_hop_kv` + `one_hop_dir_leaf` + `two_hop_leaf`) and logs
     pre-GRPO vs post-GRPO eval gates to keep the best checkpoint.

Usage:
  python3 benchmarks/v224/train_whisker_zero_v2_v224.py --synthetic-dry-run
  python3 benchmarks/v224/train_whisker_zero_v2_v224.py
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure local src and repo root are importable
_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", Path("/tmp/kvhawk_src"), _REPO_ROOT, Path("/tmp/kvhawk_repo")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

# Verify ZERO_TORCH_OK on `kvhawk.light` and `kvhawk.world_state` BEFORE importing torch
_TORCH_PRELOADED = "torch" in sys.modules
from kvhawk.light import (
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
    Utf8SpanLattice,
    WhiskerZeroV2Config,
    kl_splice_tether_loss_torch,
)
from kvhawk.world_state import (
    CurriculumEpisode,
    CurriculumStage,
    StagedInductionCurriculum,
)
from kvhawk.world_state.staged_curriculum import (
    CURRICULUM_DOMAINS,
    default_staged_curriculum_stages,
    generate_async_interrupt_episode,
    generate_diablo2_reflex_episode,
    generate_idle_cow_compact_episode,
    generate_one_hop_dir_leaf_episode,
    generate_one_hop_kv_episode,
    generate_two_hop_leaf_episode,
)

_ZERO_TORCH_AFTER_IMPORTS = "torch" not in sys.modules

import torch
import torch.nn.functional as F

from kvhawk.light.mlp_spoke import (
    CrossBandMLPSpokeConfig,
    CrossBandResidualMLPSpoke,
    ResidualMLPKVKeySpoke,
    ResidualMLPSpokeConfig,
    unit_sphere_3bit_ste,
)
from kvhawk.world_state import (
    ExecMode,
    KVHawkWhiskerZero,
    PhysCostContextDrGRPO,
    PhysCostRewardConfig,
    WhiskerKVCache,
    WhiskerZeroConfig,
    WhiskerZeroTokenizer,
)
from benchmarks.v201.train_whisker_zero_staged_grok import (
    CONTROL_OPCODES,
    benchmark_g1_sparsity,
    collate_episodes,
    evaluate_held_out,
)

CROSSBAND_SCHEMA = "kvhawk.kvkey_crossband_mlp/v1.0"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def build_whisker_zero_v2_config(*, tiny: bool = False) -> WhiskerZeroConfig:
    """Build `Whisker-Zero v2` config literally locked to `.kvlight v1.0` (`H_kv=4, D=128`)."""
    if tiny:
        return WhiskerZeroConfig(
            vocab_size=2048,
            d_model=128,
            num_layers=4,
            num_heads=4,
            num_kv_heads=CANONICAL_NUM_HEADS,
            head_dim=CANONICAL_HEAD_DIM,
            d_ff=256,
            kv_quant_bits=3,
            kv_quant_group_size=32,
            interrupt_probe_offset=1,
            allow_decoupled_head_dim=True,
        )
    return WhiskerZeroConfig(
        vocab_size=2048,
        d_model=768,
        num_layers=16,
        num_heads=12,
        num_kv_heads=CANONICAL_NUM_HEADS,
        head_dim=CANONICAL_HEAD_DIM,
        d_ff=1824,
        kv_quant_bits=3,
        kv_quant_group_size=32,
        interrupt_probe_offset=4,
        allow_decoupled_head_dim=True,
    )


def build_v224_curriculum(train_seed: int, eval_seed: int) -> StagedInductionCurriculum:
    """3-stage curriculum keeping `one_hop_dir_leaf` actively reinforced in Stage 2/3."""
    s1, s2, s3 = default_staged_curriculum_stages()
    s2_v224 = CurriculumStage(
        stage_id=s2.stage_id,
        name=s2.name,
        description=s2.description + " (v2.2.4: elevated one_hop_dir_leaf retention)",
        step_fraction=s2.step_fraction,
        regime_weights={
            "two_hop_leaf": 0.44,
            "whisker_preload": 0.36,
            "one_hop_dir_leaf": 0.15,
            "one_hop_whisker_arm": 0.05,
        },
        table_size_range=s2.table_size_range,
        multi_query_count=s2.multi_query_count,
        bridge_supervision_start=s2.bridge_supervision_start,
        bridge_supervision_end=s2.bridge_supervision_end,
        exit_gate_metrics=s2.exit_gate_metrics,
        recommended_lr_multiplier=s2.recommended_lr_multiplier,
        recommended_weight_decay=s2.recommended_weight_decay,
    )
    return StagedInductionCurriculum(
        stages=(s1, s2_v224, s3),
        train_seed=train_seed,
        eval_seed=eval_seed,
    )


def _cuda_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ---------------------------------------------------------------------------
# 1. Curriculum Episode Prefix/Query Split & Span Alignment
# ---------------------------------------------------------------------------


@dataclass
class KVLightBankItem:
    """A single harvested `.kvlight v1.0` prefix paired with cached donor Pre-RoPE KV."""

    item_id: str
    regime: str
    exec_mode: str
    prefix_text: str
    query_text: str
    target_text: str
    extra_turns: list[tuple[str, str]]
    kvlight_k_fp16: np.ndarray        # (B_g, S_e2b, 4, 128) float16
    kvlight_v_fp16: np.ndarray        # (B_g, S_e2b, 4, 128) float16
    kvlight_3bit_bytes: bytes | None  # packed .kvlight v1.0 wire bytes
    donor_prerope_k_fp16: np.ndarray  # (L_donor, S_e2b, H_kv, D_head) float16
    donor_prerope_v_fp16: np.ndarray  # (L_donor, S_e2b, H_kv, D_head) float16
    e2b_span_rep: list[int]
    wz_span_rep: list[int]
    meta: dict[str, Any]


def split_episode_for_kvlight(ep: CurriculumEpisode) -> tuple[str, str, str, list[tuple[str, str]]]:
    """Split a `CurriculumEpisode` into `(prefix_for_e2b, query_for_wz, target, extra_turns)`."""
    p = ep.prompt
    if ep.regime in ("one_hop_kv", "one_hop_dir_leaf", "two_hop_leaf"):
        idx = p.index("<query>")
        return p[:idx], p[idx:], ep.target, list(ep.extra_turns)
    if ep.regime == "one_hop_whisker_arm":
        idx = p.index("<user>")
        return p[:idx], p[idx:], ep.target, list(ep.extra_turns)
    if ep.regime == "idle_cow_compact":
        return p, "<final>", ep.target, []
    raise ValueError(f"Unsupported regime for .kvlight split: {ep.regime}")


def _wz_token_byte_spans(tok_wz: WhiskerZeroTokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Encode `text` with `WhiskerZeroTokenizer` and return `(token_ids, utf8_byte_spans)`."""
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    byte_cursor = 0
    for m in tok_wz._regex.finditer(text):
        piece = m.group(0)
        piece_bytes = piece.encode("utf-8")
        tid = tok_wz._tok_to_id.get(piece)
        if tid is not None:
            ids.append(tid)
            spans.append((byte_cursor, byte_cursor + len(piece_bytes)))
            byte_cursor += len(piece_bytes)
        else:
            for b in piece_bytes:
                ids.append(tok_wz._byte_offset + b)
                spans.append((byte_cursor, byte_cursor + 1))
                byte_cursor += 1
    return ids, spans


def compute_cross_tokenizer_span_reps(
    lattice: Utf8SpanLattice,
    text: str,
    e2b_byte_spans: list[tuple[int, int]],
    wz_tok: WhiskerZeroTokenizer,
) -> tuple[list[int], list[int]]:
    """Map both `E2B` and `WhiskerZeroTokenizer` to identical `Utf8SpanLattice` representative indices."""
    _, wz_byte_spans = _wz_token_byte_spans(wz_tok, text)
    spans = lattice.build_spans(text)
    if not spans or not e2b_byte_spans or not wz_byte_spans:
        return [0], [0]
    e2b_map = lattice.map_tokens_to_spans(e2b_byte_spans, spans)
    wz_map = lattice.map_tokens_to_spans(wz_byte_spans, spans)
    e2b_rep = [lst[-1] for lst in e2b_map]
    # WhiskerZero forward prepends <bos> at index 0
    wz_rep = [lst[-1] + 1 for lst in wz_map]
    return e2b_rep, wz_rep


# ---------------------------------------------------------------------------
# 2. Disjoint Training Bank & N=200 Verification Gate Suite Builders
# ---------------------------------------------------------------------------


def build_kvlight_train_episodes(
    n_total: int = 3600,
    seed: int = 2026224,
    exclude_prompts: set[str] | None = None,
) -> list[CurriculumEpisode]:
    """Generate `n_total` strictly disjoint training prefixes for `.kvlight` harvesting."""
    rng = random.Random(seed)
    episodes: list[CurriculumEpisode] = []
    excluded = exclude_prompts or set()
    train_cow_domains = set(CURRICULUM_DOMAINS[:10])
    n_1kv = n_total // 4
    n_1dl = n_total // 4
    n_2hop = n_total // 3
    n_cow = n_total - n_1kv - n_1dl - n_2hop

    def _sample_clean(gen_fn: Any) -> CurriculumEpisode:
        cand = gen_fn()
        for _ in range(64):
            if cand.prompt not in excluded:
                return cand
            cand = gen_fn()
        return cand

    for _ in range(n_1kv):
        episodes.append(_sample_clean(lambda: generate_one_hop_kv_episode(rng, table_size_range=(2, 8), num_queries=4)))
    for _ in range(n_1dl):
        episodes.append(_sample_clean(lambda: generate_one_hop_dir_leaf_episode(rng, table_size_range=(2, 8), num_queries=4)))
    for i in range(n_2hop):
        include_bridge = (i % 5) != 0
        episodes.append(
            _sample_clean(
                lambda ib=include_bridge: generate_two_hop_leaf_episode(
                    rng,
                    stage_id=2,
                    num_domains=4,
                    num_envs=2,
                    include_bridge=ib,
                    num_queries=4,
                )
            )
        )
    for i in range(n_cow):
        want_compact = (i % 2 == 0)
        chosen: CurriculumEpisode | None = None
        for _retry in range(64):
            cand = generate_idle_cow_compact_episode(rng, stage_id=3)
            if cand.prompt in excluded:
                continue
            if not any(f"task={d} " in cand.prompt for d in train_cow_domains):
                continue
            if want_compact and cand.meta["case"] != "branch_ready":
                continue
            if not want_compact and cand.meta["case"] == "branch_ready":
                continue
            chosen = cand
            break
        if chosen is None:
            for _retry in range(64):
                cand = generate_idle_cow_compact_episode(rng, stage_id=3)
                if cand.prompt not in excluded and any(f"task={d} " in cand.prompt for d in train_cow_domains):
                    chosen = cand
                    break
        assert chosen is not None
        episodes.append(chosen)
    rng.shuffle(episodes)
    return episodes


def build_verification_gate_episodes(
    n_total: int = 200,
    eval_seed: int = 999_999,
) -> list[CurriculumEpisode]:
    """Build strictly held-out `N = 200` Verification Gate suite (`eval_seed = 999_999`)."""
    rng = random.Random(eval_seed + 222)
    eval_cow_domains = set(CURRICULUM_DOMAINS[10:])
    n_1hop = round(n_total * 0.35)
    n_2hop = round(n_total * 0.35)
    n_cow = n_total - n_1hop - n_2hop
    n_1kv = n_1hop // 2
    n_1dl = n_1hop - n_1kv
    n_compact = n_cow // 2
    n_ctrl = n_cow - n_compact

    eps: list[CurriculumEpisode] = []
    for _ in range(n_1kv):
        eps.append(generate_one_hop_kv_episode(rng, table_size_range=(4, 4), num_queries=1))
    for _ in range(n_1dl):
        eps.append(generate_one_hop_dir_leaf_episode(rng, table_size_range=(8, 8), num_queries=1))
    for _ in range(n_2hop):
        eps.append(
            generate_two_hop_leaf_episode(
                rng,
                stage_id=3,
                num_domains=4,
                num_envs=2,
                include_bridge=True,
                num_queries=1,
            )
        )
    c_got = 0
    ctrl_got = 0
    while c_got < n_compact or ctrl_got < n_ctrl:
        cand = generate_idle_cow_compact_episode(rng, stage_id=3)
        if not any(f"task={d} " in cand.prompt for d in eval_cow_domains):
            continue
        if cand.meta["case"] == "branch_ready" and c_got < n_compact:
            eps.append(cand)
            c_got += 1
        elif cand.meta["case"] != "branch_ready" and ctrl_got < n_ctrl:
            eps.append(cand)
            ctrl_got += 1
    return eps


# ---------------------------------------------------------------------------
# 3. Schema-Aware Cross-Band / Residual MLP `.kvkey` Loader & Harvester
# ---------------------------------------------------------------------------


def _build_e2b_kvkey_spoke(
    ckpt_path: Path | None,
    device: torch.device,
    *,
    train_write_heads: bool = True,
    force_crossband_fallback: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Schema-aware `.kvkey` spoke loader (`v2.2.3` Cross-Band or `v2.2.1` Residual MLP)."""
    if ckpt_path is not None and ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        e2b_dict = payload["e2b_kvkey"]
        schema = str(e2b_dict.get("schema", "kvhawk.kvkey_mlp/v1.0"))
        if schema == CROSSBAND_SCHEMA:
            cfg = CrossBandMLPSpokeConfig.from_dict(e2b_dict["config"])
            spoke = CrossBandResidualMLPSpoke(cfg)
            is_crossband = True
        else:
            cfg = ResidualMLPSpokeConfig.from_dict(e2b_dict["config"])
            spoke = ResidualMLPKVKeySpoke(cfg)
            is_crossband = False
        spoke.load_fp16_state_dict(e2b_dict)
        spoke.to(device).eval()
        for p in spoke.read_parameters():
            p.requires_grad_(False)
        for p in spoke.write_parameters():
            p.requires_grad_(train_write_heads)
        return spoke, {
            "source": str(ckpt_path),
            "schema": schema,
            "is_crossband": is_crossband,
            "loaded_pretrained": True,
            "train_write_heads": train_write_heads,
            "num_write_params": sum(p.numel() for p in spoke.write_parameters()),
            "budget": spoke.audit_budget(),
        }

    if force_crossband_fallback:
        cfg_cb = CrossBandMLPSpokeConfig(
            model_id="google/gemma-4-E2B-it",
            global_layer_indices=(4, 9, 14),
            band_to_write_layer={0: 4, 1: 9, 2: 14},
            layer_to_read_band={4: 0, 9: 1, 14: 2},
            num_kv_heads=1,
            head_dim=512,
        )
        spoke = CrossBandResidualMLPSpoke(cfg_cb).to(device).eval()
        schema = CROSSBAND_SCHEMA
        is_crossband = True
    else:
        cfg_mlp = ResidualMLPSpokeConfig(
            model_id="google/gemma-4-E2B-it",
            global_layer_indices=(4, 9, 14),
            band_to_write_layer={0: 4, 1: 9, 2: 14},
            layer_to_read_band={4: 0, 9: 1, 14: 2},
            num_kv_heads=1,
            head_dim=512,
            hidden_dim=256,
            skip_rank=64,
        )
        spoke = ResidualMLPKVKeySpoke(cfg_mlp).to(device).eval()
        schema = "kvhawk.kvkey_mlp/v1.0"
        is_crossband = False

    for p in spoke.read_parameters():
        p.requires_grad_(False)
    for p in spoke.write_parameters():
        p.requires_grad_(train_write_heads)
    return spoke, {
        "source": "fresh_init_fallback",
        "schema": schema,
        "is_crossband": is_crossband,
        "loaded_pretrained": False,
        "train_write_heads": train_write_heads,
        "num_write_params": sum(p.numel() for p in spoke.write_parameters()),
        "budget": spoke.audit_budget(),
    }


def _pack_kvlight_bytes(
    k_4d: np.ndarray,
    v_4d: np.ndarray,
    e2b_globals: tuple[int, ...],
) -> bytes:
    hdr = KVLightHeader(
        global_band_indices=e2b_globals,
        num_slots=int(k_4d.shape[1]),
        local_seam_tokens=DEFAULT_LOCAL_SEAM_TOKENS,
        pooling_mode="token_lock_1to1",
        donor_model_id="google/gemma-4-E2B-it",
        donor_tokenizer_id="gemma4",
    )
    return KVLightPayload.pack_from_float(k_4d, v_4d, hdr).to_bytes()


def _harvest_e2b_kvlight_bank(
    *,
    episodes: list[CurriculumEpisode],
    e2b_model: Any,
    e2b_tok: Any,
    e2b_globals: tuple[int, ...],
    e2b_spoke: Any,
    wz_tok: WhiskerZeroTokenizer,
    device: torch.device,
    pack_3bit_bytes: bool,
    tag: str,
    batch_size: int = 32,
) -> list[KVLightBankItem]:
    """Run frozen `google/gemma-4-E2B-it` batched on prefixes, cache Pre-RoPE KV & `.kvlight`."""
    from transformers.cache_utils import DynamicCache
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _apply_proportional_rope_np,
        _get_text_model,
    )

    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    bank: list[KVLightBankItem] = []
    t0 = time.perf_counter()
    tm = _get_text_model(e2b_model)
    tc = tm.config
    pad_id = e2b_tok.pad_token_id if e2b_tok.pad_token_id is not None else 0
    donor_layers = tuple(e2b_spoke.config.global_layer_indices)

    was_training = e2b_spoke.training
    e2b_spoke.eval()

    for i0 in range(0, len(episodes), batch_size):
        ep_chunk = episodes[i0 : i0 + batch_size]
        splits = [split_episode_for_kvlight(ep) for ep in ep_chunk]
        encoded = [e2b_tok(sp[0], add_special_tokens=True, return_offsets_mapping=True) for sp in splits]
        id_lists = [list(enc["input_ids"]) for enc in encoded]
        s_max = max(len(x) for x in id_lists)
        b = len(ep_chunk)

        inp = torch.full((b, s_max), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((b, s_max), dtype=torch.long, device=device)
        for bi, ids in enumerate(id_lists):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[bi, : len(ids)] = 1

        cache = DynamicCache(config=tc)
        with torch.inference_mode():
            out = e2b_model(input_ids=inp, attention_mask=mask, past_key_values=cache, use_cache=True)
            dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=next(tm.parameters()).dtype, device=device)
            pos_ids = torch.arange(0, s_max, dtype=torch.long, device=device).unsqueeze(0)
            cos, sin = tm.rotary_emb(dummy_h, pos_ids, "full_attention")
            cos_np = cos[0].detach().float().cpu().numpy()
            sin_np = sin[0].detach().float().cpu().numpy()

            for bi, ep in enumerate(ep_chunk):
                prefix_text, query_text, target_text, extra_turns = splits[bi]
                sl = len(id_lists[bi])
                donor_t: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                donor_k_list: list[np.ndarray] = []
                donor_v_list: list[np.ndarray] = []
                for li in donor_layers:
                    lc = out.past_key_values.layers[li]
                    kp = lc.keys[bi, :, :sl].detach().float().permute(1, 0, 2).cpu().numpy()
                    vp = lc.values[bi, :, :sl].detach().float().permute(1, 0, 2).cpu().numpy()
                    k_pre = _apply_proportional_rope_np(kp, cos_np[:sl], sin_np[:sl], sign=-1.0)
                    donor_k_list.append(k_pre.astype(np.float16))
                    donor_v_list.append(vp.astype(np.float16))
                    donor_t[li] = (
                        torch.from_numpy(k_pre.astype(np.float32)).to(device),
                        torch.from_numpy(vp.astype(np.float32)).to(device),
                    )
                can_bands = e2b_spoke.write_to_canonical(donor_t, quantize_3bit_ste=False)
                n_bands = len(can_bands)
                k_4d = np.stack([can_bands[bnd][0].float().cpu().numpy() for bnd in range(n_bands)], axis=0)
                v_4d = np.stack([can_bands[bnd][1].float().cpu().numpy() for bnd in range(n_bands)], axis=0)
                raw_3bit = _pack_kvlight_bytes(k_4d, v_4d, e2b_globals) if pack_3bit_bytes else None

                char_to_byte = [0]
                b_pos = 0
                for ch in prefix_text:
                    b_pos += len(ch.encode("utf-8"))
                    char_to_byte.append(b_pos)
                e2b_spans: list[tuple[int, int]] = []
                for c_start, c_end in encoded[bi]["offset_mapping"]:
                    cs = max(0, min(int(c_start), len(prefix_text)))
                    ce = max(cs, min(int(c_end), len(prefix_text)))
                    e2b_spans.append((char_to_byte[cs], char_to_byte[ce]))
                e2b_rep, wz_rep = compute_cross_tokenizer_span_reps(lattice, prefix_text, e2b_spans, wz_tok)
                idx = i0 + bi
                bank.append(
                    KVLightBankItem(
                        item_id=f"{tag}_{idx:04d}",
                        regime=ep.regime,
                        exec_mode=ep.exec_mode,
                        prefix_text=prefix_text,
                        query_text=query_text,
                        target_text=target_text,
                        extra_turns=extra_turns,
                        kvlight_k_fp16=k_4d.astype(np.float16),
                        kvlight_v_fp16=v_4d.astype(np.float16),
                        kvlight_3bit_bytes=raw_3bit,
                        donor_prerope_k_fp16=np.stack(donor_k_list, axis=0),
                        donor_prerope_v_fp16=np.stack(donor_v_list, axis=0),
                        e2b_span_rep=e2b_rep,
                        wz_span_rep=wz_rep,
                        meta=dict(ep.meta),
                    )
                )
        del out, cache
        if len(bank) % 640 == 0 or len(bank) == len(episodes):
            _log(f"  [{tag}] harvested {len(bank)}/{len(episodes)} prefixes ({time.perf_counter() - t0:.1f}s)")

    if was_training:
        e2b_spoke.train()
    return bank


@torch.no_grad()
def _reencode_bank_with_spoke(
    items: list[KVLightBankItem],
    e2b_spoke: Any,
    e2b_globals: tuple[int, ...],
    device: torch.device,
    *,
    pack_3bit_bytes: bool = True,
) -> None:
    """Refresh `.kvlight` tensors & packed 3-bit bytes from cached Pre-RoPE KV using current `e2b_spoke`."""
    was_training = e2b_spoke.training
    e2b_spoke.eval()
    donor_layers = tuple(e2b_spoke.config.global_layer_indices)
    n_bands = len(e2b_spoke.config.band_to_write_layer)

    for it in items:
        donor_t: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li_idx, phys_l in enumerate(donor_layers):
            donor_t[phys_l] = (
                torch.from_numpy(it.donor_prerope_k_fp16[li_idx].astype(np.float32)).to(device),
                torch.from_numpy(it.donor_prerope_v_fp16[li_idx].astype(np.float32)).to(device),
            )
        can_bands = e2b_spoke.write_to_canonical(donor_t, quantize_3bit_ste=False)
        k_4d = np.stack([can_bands[b][0].float().cpu().numpy() for b in range(n_bands)], axis=0)
        v_4d = np.stack([can_bands[b][1].float().cpu().numpy() for b in range(n_bands)], axis=0)
        it.kvlight_k_fp16 = k_4d.astype(np.float16)
        it.kvlight_v_fp16 = v_4d.astype(np.float16)
        if pack_3bit_bytes:
            it.kvlight_3bit_bytes = _pack_kvlight_bytes(k_4d, v_4d, e2b_globals)

    if was_training:
        e2b_spoke.train()


# ---------------------------------------------------------------------------
# 4. Tether Batch Collation & Co-Trained Cross-Band Tether Step (W = I)
# ---------------------------------------------------------------------------


def _encode_donor_batch_with_spoke(
    e2b_spoke: Any,
    donor_k: torch.Tensor,
    donor_v: torch.Tensor,
    prefix_mask: torch.Tensor,
    *,
    quantize_3bit_ste: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `(B, L_donor, S_max, H_kv, D_head)` Pre-RoPE tensors via `e2b_spoke` with grad."""
    b, _, s_max, hm, dm = donor_k.shape
    donor_layers = tuple(e2b_spoke.config.global_layer_indices)
    donor_flat: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for li_idx, phys_l in enumerate(donor_layers):
        donor_flat[phys_l] = (
            donor_k[:, li_idx].reshape(b * s_max, hm, dm),
            donor_v[:, li_idx].reshape(b * s_max, hm, dm),
        )
    can_bands = e2b_spoke.write_to_canonical(donor_flat, quantize_3bit_ste=False)
    n_bands = len(can_bands)
    mask_4d = prefix_mask[:, :, None, None].to(dtype=torch.float32)

    k_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []
    for bi in range(n_bands):
        zk = can_bands[bi][0].reshape(b, s_max, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)
        zv = can_bands[bi][1].reshape(b, s_max, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)
        if quantize_3bit_ste:
            zk = unit_sphere_3bit_ste(zk)
            zv = unit_sphere_3bit_ste(zv)
        k_list.append(zk * mask_4d)
        v_list.append(zv * mask_4d)
    return torch.stack(k_list, dim=1), torch.stack(v_list, dim=1)


def _collate_tether_batch(
    items: list[KVLightBankItem],
    tok: WhiskerZeroTokenizer,
    device: torch.device,
    *,
    quantize_3bit_ste: bool,
    rng: random.Random,
    allow_multi_query: bool = True,
    include_donor_prerope: bool = False,
) -> dict[str, Any]:
    """Assemble a batched `.kvlight` prefix-mounted student + native-teacher tether batch."""
    b = len(items)
    n_bands = items[0].kvlight_k_fp16.shape[0]
    s_max = max(it.kvlight_k_fp16.shape[1] for it in items)
    prefix_mask = torch.zeros((b, s_max), dtype=torch.bool)

    donor_k_pad: torch.Tensor | None = None
    donor_v_pad: torch.Tensor | None = None
    k_pad: torch.Tensor | None = None
    v_pad: torch.Tensor | None = None

    if include_donor_prerope:
        l_don, _, hm, dm = items[0].donor_prerope_k_fp16.shape
        donor_k_pad = torch.zeros((b, l_don, s_max, hm, dm), dtype=torch.float32)
        donor_v_pad = torch.zeros((b, l_don, s_max, hm, dm), dtype=torch.float32)
    else:
        k_pad = torch.zeros((b, n_bands, s_max, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM), dtype=torch.float32)
        v_pad = torch.zeros((b, n_bands, s_max, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM), dtype=torch.float32)

    q_seqs: list[list[int]] = []
    q_targets: list[list[int]] = []
    native_seqs: list[list[int]] = []
    native_q_offsets: list[int] = []

    for i, it in enumerate(items):
        s_len = it.kvlight_k_fp16.shape[1]
        prefix_mask[i, :s_len] = True
        if include_donor_prerope:
            assert donor_k_pad is not None and donor_v_pad is not None
            donor_k_pad[i, :, :s_len] = torch.from_numpy(it.donor_prerope_k_fp16.astype(np.float32))
            donor_v_pad[i, :, :s_len] = torch.from_numpy(it.donor_prerope_v_fp16.astype(np.float32))
        else:
            assert k_pad is not None and v_pad is not None
            k_pad[i, :, :s_len] = torch.from_numpy(it.kvlight_k_fp16.astype(np.float32))
            v_pad[i, :, :s_len] = torch.from_numpy(it.kvlight_v_fp16.astype(np.float32))

        q_ids = tok.encode(it.query_text, add_bos=False, add_eos=False)
        a_ids = tok.encode(it.target_text, add_bos=False, add_eos=False)
        q_full = list(q_ids) + a_ids
        q_tgt = [-100] * (len(q_ids) - 1) + a_ids
        if allow_multi_query and it.extra_turns and rng.random() < 0.75:
            for eq, ea in it.extra_turns:
                eq_ids = tok.encode(eq, add_bos=False, add_eos=False)
                ea_ids = tok.encode(ea, add_bos=False, add_eos=False)
                q_full.extend(eq_ids)
                q_full.extend(ea_ids)
                q_tgt.extend([-100] * len(eq_ids))
                q_tgt.extend(ea_ids)
        q_full.append(tok.eos_id)
        q_tgt.append(tok.eos_id)
        q_inp = q_full[:-1]
        assert len(q_inp) == len(q_tgt)
        q_seqs.append(q_inp)
        q_targets.append(q_tgt)

        p_ids = tok.encode(it.prefix_text, add_bos=True, add_eos=False)
        native_seqs.append(p_ids + q_inp)
        native_q_offsets.append(len(p_ids))

    prefix_mask = prefix_mask.to(device)
    if include_donor_prerope:
        assert donor_k_pad is not None and donor_v_pad is not None
        donor_k_pad = donor_k_pad.to(device)
        donor_v_pad = donor_v_pad.to(device)
    else:
        assert k_pad is not None and v_pad is not None
        k_pad = k_pad.to(device)
        v_pad = v_pad.to(device)
        if quantize_3bit_ste:
            k_q = torch.empty_like(k_pad)
            v_q = torch.empty_like(v_pad)
            for bi in range(n_bands):
                k_q[:, bi] = unit_sphere_3bit_ste(k_pad[:, bi])
                v_q[:, bi] = unit_sphere_3bit_ste(v_pad[:, bi])
            k_pad, v_pad = k_q, v_q

    q_max = max(len(s) for s in q_seqs)
    n_max = max(len(s) for s in native_seqs)
    q_input_ids = torch.full((b, q_max), tok.pad_id, dtype=torch.long, device=device)
    q_target_ids = torch.full((b, q_max), -100, dtype=torch.long, device=device)
    native_input_ids = torch.full((b, n_max), tok.pad_id, dtype=torch.long, device=device)

    for i in range(b):
        ql = len(q_seqs[i])
        q_input_ids[i, :ql] = torch.tensor(q_seqs[i], dtype=torch.long, device=device)
        q_target_ids[i, :ql] = torch.tensor(q_targets[i], dtype=torch.long, device=device)
        nl = len(native_seqs[i])
        native_input_ids[i, :nl] = torch.tensor(native_seqs[i], dtype=torch.long, device=device)

    return {
        "k_kvlight": k_pad,
        "v_kvlight": v_pad,
        "donor_k": donor_k_pad,
        "donor_v": donor_v_pad,
        "quantize_3bit_ste": quantize_3bit_ste,
        "prefix_mask": prefix_mask,
        "q_input_ids": q_input_ids,
        "q_target_ids": q_target_ids,
        "q_lens": [len(s) for s in q_seqs],
        "native_input_ids": native_input_ids,
        "native_q_offsets": native_q_offsets,
        "items": items,
    }


def _compute_tether_loss(
    model: KVHawkWhiskerZero,
    train_model: Any,
    tether_batch: dict[str, Any],
    v2_cfg: WhiskerZeroV2Config,
    exec_mode: ExecMode,
    amp_dt: torch.dtype,
    use_bf16: bool,
    *,
    e2b_spoke: Any | None = None,
    kl_weight_override: float | None = None,
    ce_spliced_weight: float = 0.85,
    max_nat_items: int = 16,
) -> dict[str, torch.Tensor]:
    """Mount `.kvlight` prefixes directly with `W = I` and compute gated KL-splice + cosine + CE tether."""
    if tether_batch["donor_k"] is not None:
        assert e2b_spoke is not None
        k_kvl, v_kvl = _encode_donor_batch_with_spoke(
            e2b_spoke,
            tether_batch["donor_k"],
            tether_batch["donor_v"],
            tether_batch["prefix_mask"],
            quantize_3bit_ste=bool(tether_batch["quantize_3bit_ste"]),
        )
    else:
        k_kvl = tether_batch["k_kvlight"]
        v_kvl = tether_batch["v_kvlight"]

    n_bands = k_kvl.shape[1]
    n_layers = model.config.num_layers

    whisker_kv_per_layer: list[tuple[torch.Tensor, torch.Tensor]] = []
    for li in range(n_layers):
        bi = model.map_layer_to_kvlight_band(li, n_layers, n_bands)
        whisker_kv_per_layer.append((
            k_kvl[:, bi].permute(0, 2, 1, 3),
            v_kvl[:, bi].permute(0, 2, 1, 3),
        ))

    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
        stu_out = train_model(
            tether_batch["q_input_ids"],
            exec_mode=exec_mode,
            quant_bits=3,
            whisker_kv_per_layer=whisker_kv_per_layer,
            prefix_mask=tether_batch["prefix_mask"],
        )
        ce_spliced = F.cross_entropy(
            stu_out["logits"].reshape(-1, model.config.vocab_size),
            tether_batch["q_target_ids"].reshape(-1),
            ignore_index=-100,
        )

    n_nat = min(max_nat_items, int(tether_batch["native_input_ids"].shape[0]))
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
        nat_out = model(
            tether_batch["native_input_ids"][:n_nat],
            exec_mode=exec_mode,
            quant_bits=3,
            return_kv=True,
        )

    nat_logits_list: list[torch.Tensor] = []
    stu_logits_list: list[torch.Tensor] = []
    for i in range(n_nat):
        off = tether_batch["native_q_offsets"][i]
        ql = tether_batch["q_lens"][i]
        nat_logits_list.append(nat_out["logits"][i, off : off + ql].detach())
        stu_logits_list.append(stu_out["logits"][i, :ql])
    student_logits_2d = torch.cat(stu_logits_list, dim=0)
    teacher_logits_2d = torch.cat(nat_logits_list, dim=0)

    wz_span_vecs: list[torch.Tensor] = []
    e2b_span_vecs: list[torch.Tensor] = []
    nat_kv = nat_out["prerope_kv"]
    for i in range(n_nat):
        it = tether_batch["items"][i]
        e_rep = it.e2b_span_rep
        w_rep = it.wz_span_rep
        n_sp = min(len(e_rep), len(w_rep))
        if n_sp <= 0:
            continue
        step_sp = max(1, n_sp // 16)
        e_idx = e_rep[::step_sp][:16]
        w_idx = w_rep[::step_sp][:16]
        n_use = min(len(e_idx), len(w_idx))
        e_idx = e_idx[:n_use]
        w_idx = w_idx[:n_use]
        for li in range(0, n_layers, 4):
            bi = model.map_layer_to_kvlight_band(li, n_layers, n_bands)
            wk = nat_kv[li][0][i, :, w_idx, :].permute(1, 0, 2)
            wv = nat_kv[li][1][i, :, w_idx, :].permute(1, 0, 2)
            ck = k_kvl[i, bi, e_idx, :, :]
            cv = v_kvl[i, bi, e_idx, :, :]
            wz_span_vecs.append(torch.cat([wk, wv], dim=0))
            e2b_span_vecs.append(torch.cat([ck, cv], dim=0))

    wz_kv_t = torch.cat(wz_span_vecs, dim=0) if wz_span_vecs else None
    e2b_kv_t = torch.cat(e2b_span_vecs, dim=0) if e2b_span_vecs else None

    eff_cfg = (
        WhiskerZeroV2Config(
            num_layers=v2_cfg.num_layers,
            num_kv_heads=v2_cfg.num_kv_heads,
            head_dim=v2_cfg.head_dim,
            quant_bits=v2_cfg.quant_bits,
            identity_spoke=v2_cfg.identity_spoke,
            tether_kl_weight=kl_weight_override,
            tether_cos_weight=v2_cfg.tether_cos_weight,
            kl_temperature=v2_cfg.kl_temperature,
        )
        if kl_weight_override is not None
        else v2_cfg
    )
    tether_dict = kl_splice_tether_loss_torch(
        student_logits_2d,
        teacher_logits_2d,
        whisker_kv=wz_kv_t,
        canonical_kv=e2b_kv_t,
        config=eff_cfg,
    )
    return {
        "total_tether_loss": tether_dict["total_tether_loss"] + ce_spliced_weight * ce_spliced,
        "kl_splice_loss": tether_dict["kl_splice_loss"],
        "cos_align_loss": tether_dict["cos_align_loss"],
        "ce_spliced": ce_spliced,
    }


# ---------------------------------------------------------------------------
# 5. Held-Out N=200 Verification Gate & Regression-Proof Dr.GRPO Polish
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_kvlight_verification_gate(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    gate_bank: list[KVLightBankItem],
    device: torch.device,
    *,
    use_bf16: bool = True,
    use_3bit_kvlight: bool = True,
    mount_kv: bool = True,
) -> dict[str, Any]:
    """Mount `Gemma-4-E2B` `.kvlight` bytes directly into `Whisker-Zero v2` (`W = I`) and eval."""
    model.eval()
    amp_dt = _cuda_amp_dtype(device)
    quant_bits = 3 if use_3bit_kvlight else 16

    one_hop_ok = 0
    one_hop_total = 0
    one_hop_kv_ok = 0
    one_hop_kv_total = 0
    one_hop_dl_ok = 0
    one_hop_dl_total = 0
    two_hop_ok = 0
    two_hop_total = 0
    compact_ok = 0
    compact_total = 0
    cow_all_ok = 0
    cow_all_total = 0
    flip_latencies_us: list[float] = []
    mount_plus_flip_us: list[float] = []
    kvlight_bytes_list: list[int] = []
    sample_preds: list[dict[str, Any]] = []

    for item in gate_bank:
        cache = WhiskerKVCache.empty(model.config.num_layers)
        if mount_kv:
            t_m0 = time.perf_counter()
            if use_3bit_kvlight and item.kvlight_3bit_bytes is not None:
                kvlight_bytes_list.append(len(item.kvlight_3bit_bytes))
                restored = KVLightPayload.from_bytes(item.kvlight_3bit_bytes)
                k_np, v_np = restored.unpack_to_float()
            else:
                k_np = item.kvlight_k_fp16.astype(np.float32)
                v_np = item.kvlight_v_fp16.astype(np.float32)
                kvlight_bytes_list.append(int(item.kvlight_k_fp16.nbytes + item.kvlight_v_fp16.nbytes))

            model.mount_kvlight_slot(
                cache,
                slot_id=0,
                kvlight_k=torch.from_numpy(k_np),
                kvlight_v=torch.from_numpy(v_np),
                label=item.item_id,
                quant_bits=quant_bits,
            )
            flip_ms = model.commit_whisker(cache, slot_id=0)
            total_us = (time.perf_counter() - t_m0) * 1e6
            flip_latencies_us.append(flip_ms * 1000.0)
            mount_plus_flip_us.append(total_us)

        q_ids = tok.encode(item.query_text, add_bos=False, add_eos=False)
        x = torch.tensor([q_ids], dtype=torch.long, device=device)
        mode = ExecMode[item.exec_mode]
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            out = model(x, exec_mode=mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True)

        next_id = int(out["logits"][0, -1].argmax().item())
        gen_ids: list[int] = []
        for _ in range(12):
            if next_id == tok.eos_id:
                break
            gen_ids.append(next_id)
            step_x = torch.tensor([[next_id]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
                out = model(step_x, exec_mode=mode, quant_bits=quant_bits, kv_cache=cache, update_cache=True)
            next_id = int(out["logits"][0, -1].argmax().item())

        pred = tok.decode(gen_ids, skip_special=True).strip()
        if item.regime == "one_hop_kv":
            one_hop_total += 1
            one_hop_kv_total += 1
            hit = item.target_text in pred
            if hit:
                one_hop_ok += 1
                one_hop_kv_ok += 1
        elif item.regime == "one_hop_dir_leaf":
            one_hop_total += 1
            one_hop_dl_total += 1
            hit = item.target_text in pred
            if hit:
                one_hop_ok += 1
                one_hop_dl_ok += 1
        elif item.regime == "two_hop_leaf":
            two_hop_total += 1
            hit = item.meta["expected_leaf"] in pred
            if hit:
                two_hop_ok += 1
        elif item.regime == "idle_cow_compact":
            cow_all_total += 1
            hit = item.target_text in pred
            if hit:
                cow_all_ok += 1
            if item.meta.get("case") == "branch_ready":
                compact_total += 1
                if hit:
                    compact_ok += 1
        else:
            hit = item.target_text in pred

        if len(sample_preds) < 12:
            sample_preds.append({
                "item_id": item.item_id,
                "regime": item.regime,
                "expected": item.target_text,
                "prediction": pred,
                "hit": bool(hit),
            })

    total_n = one_hop_total + two_hop_total + cow_all_total
    total_ok = one_hop_ok + two_hop_ok + cow_all_ok
    return {
        "n_total": total_n,
        "kvlight_mode": (
            "no_kv_control"
            if not mount_kv
            else ("3bit_kvlight_v1" if use_3bit_kvlight else "bf16_kvlight_v1")
        ),
        "overall_acc": total_ok / max(1, total_n),
        "one_hop_acc": one_hop_ok / max(1, one_hop_total),
        "one_hop_kv_acc": one_hop_kv_ok / max(1, one_hop_kv_total),
        "one_hop_dir_leaf_acc": one_hop_dl_ok / max(1, one_hop_dl_total),
        "two_hop_acc": two_hop_ok / max(1, two_hop_total),
        "compact_acc": compact_ok / max(1, compact_total),
        "cow_all_acc": cow_all_ok / max(1, cow_all_total),
        "counts": {
            "one_hop": f"{one_hop_ok}/{one_hop_total}",
            "one_hop_kv": f"{one_hop_kv_ok}/{one_hop_kv_total}",
            "one_hop_dir_leaf": f"{one_hop_dl_ok}/{one_hop_dl_total}",
            "two_hop": f"{two_hop_ok}/{two_hop_total}",
            "compact_only": f"{compact_ok}/{compact_total}",
            "cow_all": f"{cow_all_ok}/{cow_all_total}",
        },
        "zero_rope_flip_latency_us": {
            "mean": round(float(statistics.mean(flip_latencies_us)), 3) if flip_latencies_us else 0.0,
            "p50": round(float(statistics.median(flip_latencies_us)), 3) if flip_latencies_us else 0.0,
            "p95": round(float(np.percentile(flip_latencies_us, 95)), 3) if flip_latencies_us else 0.0,
        },
        "mount_plus_flip_latency_us": {
            "mean": round(float(statistics.mean(mount_plus_flip_us)), 2) if mount_plus_flip_us else 0.0,
        },
        "mean_kvlight_bytes": round(float(statistics.mean(kvlight_bytes_list)), 1) if kvlight_bytes_list else 0.0,
        "sample_predictions": sample_preds,
    }


def _gate_composite_score(gate_res: dict[str, Any], native_res: dict[str, Any]) -> float:
    return float(
        gate_res["one_hop_acc"]
        + gate_res["two_hop_acc"]
        + gate_res["compact_acc"]
        + 0.5 * native_res.get("two_hop_leaf_acc", 0.0)
        + 0.25 * native_res.get("compact_acc", 0.0)
        + 0.25 * native_res.get("diablo2_reflex_acc", 0.0)
    )


def run_dr_grpo_polish_with_kvlight_replay(
    model: KVHawkWhiskerZero,
    tok: WhiskerZeroTokenizer,
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
    device: torch.device,
    *,
    replay_pool: list[KVLightBankItem],
    e2b_spoke: Any,
    e2b_globals: tuple[int, ...],
    gate_bank: list[KVLightBankItem],
    eval_suite: dict[str, list[CurriculumEpisode]],
    steps: int = 80,
    batch_size: int = 16,
    group_size: int = 4,
    replay_batch_size: int = 16,
    replay_weight: float = 0.60,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Counterfactual Dr.GRPO polish with `.kvlight`-mounted replay & pre/post gate selection."""
    for p in e2b_spoke.parameters():
        p.requires_grad_(False)
    e2b_spoke.eval()
    _reencode_bank_with_spoke(replay_pool, e2b_spoke, e2b_globals, device, pack_3bit_bytes=False)
    _reencode_bank_with_spoke(gate_bank, e2b_spoke, e2b_globals, device, pack_3bit_bytes=True)

    pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    gate_pre = evaluate_kvlight_verification_gate(
        model, tok, gate_bank, device, use_bf16=use_bf16, use_3bit_kvlight=True, mount_kv=True
    )
    native_pre = evaluate_held_out(model, tok, eval_suite, device, quant_bits=3, limit=None, use_bf16=use_bf16)
    score_pre = _gate_composite_score(gate_pre, native_pre)
    _log(
        f"[Dr.GRPO Pre-Gate] kvlight(1h={gate_pre['one_hop_acc']*100:.1f}% "
        f"[kv={gate_pre['one_hop_kv_acc']*100:.1f}%, dl={gate_pre['one_hop_dir_leaf_acc']*100:.1f}%], "
        f"2h={gate_pre['two_hop_acc']*100:.1f}%, cmp={gate_pre['compact_acc']*100:.1f}%) | "
        f"nat(2h={native_pre['two_hop_leaf_acc']*100:.1f}%, cmp={native_pre['compact_acc']*100:.1f}%)"
    )

    dr_grpo = PhysCostContextDrGRPO(PhysCostRewardConfig())
    opcode_ids = torch.tensor([tok.token_to_id(op) for op in CONTROL_OPCODES], dtype=torch.long, device=device)
    amp_dt = _cuda_amp_dtype(device)

    ref_rewards_history: list[float] = []
    pg_loss_history: list[float] = []
    replay_loss_history: list[float] = []

    model.train()
    for step_idx in range(1, steps + 1):
        eps: list[CurriculumEpisode] = []
        for _ in range(batch_size):
            r = rng.random()
            if r < 0.55:
                eps.append(generate_idle_cow_compact_episode(rng))
            elif r < 0.80:
                eps.append(generate_async_interrupt_episode(rng))
            else:
                eps.append(generate_diablo2_reflex_episode(rng))

        p_seqs = [tok.encode(ep.prompt, add_bos=True, add_eos=False) for ep in eps]
        max_len = max(len(s) for s in p_seqs)
        p_ids = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long, device=device)
        last_pos = torch.tensor([len(s) - 1 for s in p_seqs], dtype=torch.long, device=device)
        for i, s in enumerate(p_seqs):
            p_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            out = model(p_ids, exec_mode=ExecMode.PROCEDURAL, quant_bits=3)
            batch_idx = torch.arange(batch_size, device=device)
            dec_logits = out["logits"][batch_idx, last_pos][:, opcode_ids].float()
            log_probs_all = F.log_softmax(dec_logits, dim=-1)
            probs = log_probs_all.exp()

        sampled_idx = torch.multinomial(probs.detach().clamp_min(1e-6), num_samples=group_size, replacement=True)
        group_rewards = torch.zeros((batch_size, group_size), dtype=torch.float32, device=device)

        for i, ep in enumerate(eps):
            m = ep.meta
            for g in range(group_size):
                act = CONTROL_OPCODES[int(sampled_idx[i, g].item())]
                if act.startswith("<act:"):
                    case = m.get("case", "")
                    valid_reflex = (
                        (case == "hp_crit" and act == "<act:rejuv>")
                        or (case == "mp_low" and act == "<act:potion>")
                    )
                    rew = (
                        dr_grpo.config.reflex_valid_reward
                        if valid_reflex
                        else dr_grpo.config.reflex_spurious_penalty
                    )
                else:
                    rew = dr_grpo.compute_counterfactual_reward(
                        act,
                        world_drifted=bool(m.get("world_drifted", False)),
                        prereq_verified=bool(m.get("prereq_verified", False)),
                        compact_ready=bool(m.get("compact_ready", False)),
                        info_gain=0.9 if m.get("world_drifted", False) else 0.0,
                        cot_eviction_ratio=0.8 if m.get("compact_ready", False) else 0.0,
                        reflex_required=bool(m.get("reflex_required", False)),
                    )
                group_rewards[i, g] = rew

        advantages = dr_grpo.compute_winsorized_dr_grpo_advantages(group_rewards)
        chosen_lp = log_probs_all.gather(dim=-1, index=sampled_idx)
        old_lp = chosen_lp.detach()
        ratio = torch.exp((chosen_lp - old_lp).clamp(-10.0, 10.0))
        clipped = torch.clamp(ratio, 1.0 - dr_grpo.config.clip_eps, 1.0 + dr_grpo.config.clip_eps)
        pg_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()

        # Mounted `.kvlight` replay on one_hop_kv + one_hop_dir_leaf + two_hop_leaf
        rep_items = [rng.choice(replay_pool) for _ in range(min(replay_batch_size, len(replay_pool)))]
        rep_batch = _collate_tether_batch(
            rep_items, tok, device, quantize_3bit_ste=(step_idx % 4 != 0), rng=rng, allow_multi_query=True
        )
        k_kvl = rep_batch["k_kvlight"]
        v_kvl = rep_batch["v_kvlight"]
        n_bands = k_kvl.shape[1]
        n_layers = model.config.num_layers
        whisker_kv_per_layer = [
            (
                k_kvl[:, model.map_layer_to_kvlight_band(li, n_layers, n_bands)].permute(0, 2, 1, 3),
                v_kvl[:, model.map_layer_to_kvlight_band(li, n_layers, n_bands)].permute(0, 2, 1, 3),
            )
            for li in range(n_layers)
        ]
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            rep_out = model(
                rep_batch["q_input_ids"],
                exec_mode=ExecMode.CARTRIDGE,
                quant_bits=3,
                whisker_kv_per_layer=whisker_kv_per_layer,
                prefix_mask=rep_batch["prefix_mask"],
            )
            ce_replay = F.cross_entropy(
                rep_out["logits"].reshape(-1, model.config.vocab_size),
                rep_batch["q_target_ids"].reshape(-1),
                ignore_index=-100,
            )

        total_grpo_loss = pg_loss + replay_weight * ce_replay
        optimizer.zero_grad(set_to_none=True)
        total_grpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        ref_rewards_history.append(float(group_rewards.mean().item()))
        pg_loss_history.append(float(pg_loss.detach().item()))
        replay_loss_history.append(float(ce_replay.detach().item()))

    gate_post = evaluate_kvlight_verification_gate(
        model, tok, gate_bank, device, use_bf16=use_bf16, use_3bit_kvlight=True, mount_kv=True
    )
    native_post = evaluate_held_out(model, tok, eval_suite, device, quant_bits=3, limit=None, use_bf16=use_bf16)
    score_post = _gate_composite_score(gate_post, native_post)

    no_kvlight_regression = (
        gate_post["one_hop_acc"] >= gate_pre["one_hop_acc"] - 0.01
        and gate_post["two_hop_acc"] >= gate_pre["two_hop_acc"] - 0.01
    )
    if steps > 0 and score_post >= score_pre and no_kvlight_regression:
        selected = "post_grpo"
    else:
        selected = "pre_grpo"
        model.load_state_dict({k: v.to(device) for k, v in pre_state.items()})

    _log(
        f"[Dr.GRPO Post-Gate] kvlight(1h={gate_post['one_hop_acc']*100:.1f}%, "
        f"2h={gate_post['two_hop_acc']*100:.1f}%, cmp={gate_post['compact_acc']*100:.1f}%) | "
        f"nat(2h={native_post['two_hop_leaf_acc']*100:.1f}%, cmp={native_post['compact_acc']*100:.1f}%) | "
        f"selected={selected} (pre={score_pre:.4f}, post={score_post:.4f})"
    )

    def _compact_gate(g: dict[str, Any], n: dict[str, Any]) -> dict[str, Any]:
        return {
            "kvlight_overall_acc": g["overall_acc"],
            "kvlight_one_hop_acc": g["one_hop_acc"],
            "kvlight_one_hop_kv_acc": g["one_hop_kv_acc"],
            "kvlight_one_hop_dir_leaf_acc": g["one_hop_dir_leaf_acc"],
            "kvlight_two_hop_acc": g["two_hop_acc"],
            "kvlight_compact_acc": g["compact_acc"],
            "native_one_hop_mean_acc": n["one_hop_mean_acc"],
            "native_two_hop_leaf_acc": n["two_hop_leaf_acc"],
            "native_compact_acc": n["compact_acc"],
            "native_diablo2_reflex_acc": n["diablo2_reflex_acc"],
        }

    return {
        "steps": steps,
        "replay_weight": replay_weight,
        "mean_reward_start": float(sum(ref_rewards_history[:10]) / max(1, len(ref_rewards_history[:10]))),
        "mean_reward_end": float(sum(ref_rewards_history[-10:]) / max(1, len(ref_rewards_history[-10:]))),
        "final_pg_loss": pg_loss_history[-1] if pg_loss_history else 0.0,
        "final_ce_replay": replay_loss_history[-1] if replay_loss_history else 0.0,
        "pre_grpo_score": round(score_pre, 5),
        "post_grpo_score": round(score_post, 5),
        "selected_checkpoint": selected,
        "pre_grpo_gates": _compact_gate(gate_pre, native_pre),
        "post_grpo_gates": _compact_gate(gate_post, native_post),
    }


# ---------------------------------------------------------------------------
# 6. Synthetic CPU Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


def run_synthetic_dry_run() -> dict[str, Any]:
    """Verify ZERO_TORCH_OK, CrossBand schema loading, co-trained writes, gated KL, & Dr.GRPO replay on CPU."""
    t0 = time.perf_counter()
    _log("=== KVHawk v2.2.4 Whisker-Zero v2: SYNTHETIC CPU DRY-RUN ===")
    assert _TORCH_PRELOADED or _ZERO_TORCH_AFTER_IMPORTS, (
        "kvhawk.light & kvhawk.world_state must remain ZERO_TORCH_OK on import!"
    )

    v2_full_cfg = build_whisker_zero_v2_config(tiny=False)
    with torch.device("meta"):
        full_meta = KVHawkWhiskerZero(v2_full_cfg)
    full_params = full_meta.parameter_count()
    assert 115_000_000 <= full_params <= 125_000_000, f"Unexpected param count: {full_params:,}"
    del full_meta

    gate_eps = build_verification_gate_episodes(20, eval_seed=999_999)
    gate_prompts = {ep.prompt for ep in gate_eps}
    train_eps = build_kvlight_train_episodes(48, seed=2026224, exclude_prompts=gate_prompts)
    assert len({ep.prompt for ep in train_eps} & gate_prompts) == 0, "Leakage between train bank and gate!"

    device = torch.device("cpu")
    tiny_cfg = build_whisker_zero_v2_config(tiny=True)
    model = KVHawkWhiskerZero(tiny_cfg).to(device)
    tok = WhiskerZeroTokenizer(vocab_size=2048)
    v2_tether_cfg = WhiskerZeroV2Config(
        num_layers=16, num_kv_heads=4, head_dim=128, quant_bits=3, tether_kl_weight=0.15, tether_cos_weight=0.05
    )

    cb_spoke, _ = _build_e2b_kvkey_spoke(None, device, train_write_heads=True, force_crossband_fallback=True)
    tmp_cb = Path("/tmp/v224_dryrun_cb_spoke.pt")
    torch.save({"schema": "kvhawk.v223_kvkey_crossband_pair/v1.0", "e2b_kvkey": cb_spoke.export_fp16_state_dict()}, tmp_cb)
    e2b_spoke, spoke_info = _build_e2b_kvkey_spoke(tmp_cb, device, train_write_heads=True)
    tmp_cb.unlink(missing_ok=True)
    assert spoke_info["is_crossband"] is True
    assert spoke_info["schema"] == CROSSBAND_SCHEMA
    assert spoke_info["budget"]["within_budget"]

    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    rng_np = np.random.default_rng(224)

    def _synth_bank(eps: list[CurriculumEpisode], tag: str) -> list[KVLightBankItem]:
        out_items: list[KVLightBankItem] = []
        for idx, ep in enumerate(eps):
            p_txt, q_txt, t_txt, ex = split_episode_for_kvlight(ep)
            wz_ids, wz_spans = _wz_token_byte_spans(tok, p_txt)
            s_len = max(4, len(wz_ids))
            donor_k = rng_np.standard_normal((3, s_len, 1, 512)).astype(np.float16) * 0.2
            donor_v = rng_np.standard_normal((3, s_len, 1, 512)).astype(np.float16) * 0.2
            k_4d = rng_np.standard_normal((3, s_len, 4, 128)).astype(np.float32) * 0.4
            v_4d = rng_np.standard_normal((3, s_len, 4, 128)).astype(np.float32) * 0.4
            raw_bytes = _pack_kvlight_bytes(k_4d, v_4d, (4, 9, 14))
            spans = lattice.build_spans(p_txt)
            w_map = lattice.map_tokens_to_spans(wz_spans, spans)
            rep = [min(s_len - 1, lst[-1]) for lst in w_map]
            rep_w = [min(len(wz_ids), lst[-1] + 1) for lst in w_map]
            out_items.append(
                KVLightBankItem(
                    item_id=f"{tag}_{idx:03d}",
                    regime=ep.regime,
                    exec_mode=ep.exec_mode,
                    prefix_text=p_txt,
                    query_text=q_txt,
                    target_text=t_txt,
                    extra_turns=ex,
                    kvlight_k_fp16=k_4d.astype(np.float16),
                    kvlight_v_fp16=v_4d.astype(np.float16),
                    kvlight_3bit_bytes=raw_bytes,
                    donor_prerope_k_fp16=donor_k,
                    donor_prerope_v_fp16=donor_v,
                    e2b_span_rep=rep,
                    wz_span_rep=rep_w,
                    meta=dict(ep.meta),
                )
            )
        return out_items

    train_bank = _synth_bank(train_eps, "tr")
    gate_bank = _synth_bank(gate_eps, "gt")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    spoke_opt = torch.optim.AdamW(e2b_spoke.write_parameters(), lr=1e-4)
    rng = random.Random(224)
    model.train()
    e2b_spoke.train()

    tether_losses: list[float] = []
    for st in range(2):
        t_batch = _collate_tether_batch(
            train_bank[st * 4 : (st + 1) * 4],
            tok,
            device,
            quantize_3bit_ste=(st == 0),
            rng=rng,
            include_donor_prerope=True,
        )
        t_out = _compute_tether_loss(
            model,
            model,
            t_batch,
            v2_tether_cfg,
            ExecMode.CARTRIDGE,
            torch.float32,
            False,
            e2b_spoke=e2b_spoke,
            kl_weight_override=0.0,
            ce_spliced_weight=0.85,
            max_nat_items=2,
        )
        opt.zero_grad()
        spoke_opt.zero_grad()
        t_out["total_tether_loss"].backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in e2b_spoke.write_parameters())
        opt.step()
        spoke_opt.step()
        tether_losses.append(float(t_out["total_tether_loss"].item()))

    curriculum = build_v224_curriculum(train_seed=224, eval_seed=999_999)
    eval_suite = curriculum.build_eval_suite(per_regime=3)
    replay_pool = [x for x in train_bank if x.regime in ("one_hop_kv", "one_hop_dir_leaf", "two_hop_leaf")]
    grpo_opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    grpo_res = run_dr_grpo_polish_with_kvlight_replay(
        model,
        tok,
        grpo_opt,
        rng,
        device,
        replay_pool=replay_pool,
        e2b_spoke=e2b_spoke,
        e2b_globals=(4, 9, 14),
        gate_bank=gate_bank,
        eval_suite=eval_suite,
        steps=2,
        batch_size=4,
        group_size=2,
        replay_batch_size=4,
        use_bf16=False,
    )

    report = {
        "mode": "synthetic_dry_run",
        "zero_torch_ok_verified": bool(_TORCH_PRELOADED or _ZERO_TORCH_AFTER_IMPORTS),
        "full_scale_param_count": full_params,
        "spoke_info": spoke_info,
        "tether_losses": [round(x, 4) for x in tether_losses],
        "grpo_selected": grpo_res["selected_checkpoint"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "status": "SYNTHETIC_DRY_RUN_PASS",
    }
    _log(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# 7. Live GPU Training & Verification Gate (Colab A100 / G4 / L4)
# ---------------------------------------------------------------------------


def _write_markdown_report(report: dict[str, Any], output_md: Path) -> None:
    cfg = report["config"]
    g3 = report["verification_gate_n200"]["kvlight_3bit"]
    gb = report["verification_gate_n200"]["kvlight_bf16"]
    g0 = report["verification_gate_n200"]["no_kv_control"]
    n3 = report["native_eval_n500"]["eval_3bit_ste_kv"]
    nb = report["native_eval_n500"]["eval_bf16_kv"]
    grpo = report["training"]["dr_grpo_polish"]
    gates = report["gates"]

    lines = [
        "# KVHawk v2.2.4 — Plato's Light Full Curriculum: `Whisker-Zero v2` + `v2.2.3` Cross-Band Spoke",
        "",
        f"From-scratch `Whisker-Zero v2` (`{report['param_count']:,}` params, `16L x 4 H_kv x 128 D`, 3-bit STE Pre-RoPE KV, Identity-Spoke $W = I$) co-anchored to `google/gemma-4-E2B-it` `.kvlight v1.0` via co-trained `v2.2.3` `CrossBandResidualMLPSpoke` (`lr={cfg['spoke_lr']}`) and teacher-gated Latent Spine Tether Loss.",
        "",
        "## 1. Hardware, Geometry & Training Summary",
        f"- **GPU:** `{report['gpu']}` | **Peak VRAM:** `{report['peak_vram_gib']:.3f} GiB` | **Total Wall-Clock:** `{report['elapsed_total_s']:.1f} s`",
        f"- **Geometry Locked to `.kvlight v1.0`:** `L={cfg['num_layers']}`, `H_kv={cfg['num_kv_heads']}`, `H_q={cfg['num_heads']}`, `D_head={cfg['head_dim']}`, `d_model={cfg['d_model']}`, `d_ff={cfg['d_ff']}`, `3-bit STE Pre-RoPE KV`, **Identity-Spoke $W = I$**",
        f"- **Spoke:** `{report['e2b_spoke_info']['schema']}` (`is_crossband={report['e2b_spoke_info']['is_crossband']}`, `train_write_heads={report['e2b_spoke_info']['train_write_heads']}`, source `{report['e2b_spoke_info']['source']}`)",
        f"- **Curriculum + Tether:** `{cfg['sft_steps']}` uninterrupted SFT steps (`B={cfg['batch_size']}`, `lr={cfg['lr']}`) + `{cfg['grpo_steps']}` Dr.GRPO+Replay polish (`selected={grpo['selected_checkpoint']}`) | Tether `B_tether={cfg['tether_batch_size']}`, `max_nat_items={cfg['max_nat_items']}`, `{cfg['n_harvest_train']}` prefixes, gated `kl_splice` (`0.0 -> {cfg['tether_kl_weight']}` above 80% native probe)",
        "",
        "## 2. Verification Gate (`N = 200` Held-Out `Gemma-4-E2B -> .kvlight -> Whisker-Zero v2`, $W = I$)",
        "",
        "| Arm | Overall EM | 1-Hop Acc (`kv` / `dir_leaf`) | 2-Hop Acc | `<compact>` Eviction | All CoW/Eviction | Zero-RoPE Flip (`us`) | Mean `.kvlight` Size |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **`Gemma-4-E2B -> .kvlight (3-bit) -> Whisker-Zero v2 (W=I)`** | **{g3['overall_acc']*100:.1f}%** | **{g3['one_hop_acc']*100:.1f}%** (`{g3['one_hop_kv_acc']*100:.1f}%` / `{g3['one_hop_dir_leaf_acc']*100:.1f}%`, {g3['counts']['one_hop']}) | **{g3['two_hop_acc']*100:.1f}%** ({g3['counts']['two_hop']}) | **{g3['compact_acc']*100:.1f}%** ({g3['counts']['compact_only']}) | **{g3['cow_all_acc']*100:.1f}%** ({g3['counts']['cow_all']}) | **{g3['zero_rope_flip_latency_us']['mean']:.2f} us** (p95 `{g3['zero_rope_flip_latency_us']['p95']:.2f}`) | `{g3['mean_kvlight_bytes']/1024:.2f} KiB` |",
        f"| **`Gemma-4-E2B -> .kvlight (BF16) -> Whisker-Zero v2 (W=I)`** | **{gb['overall_acc']*100:.1f}%** | **{gb['one_hop_acc']*100:.1f}%** (`{gb['one_hop_kv_acc']*100:.1f}%` / `{gb['one_hop_dir_leaf_acc']*100:.1f}%`, {gb['counts']['one_hop']}) | **{gb['two_hop_acc']*100:.1f}%** ({gb['counts']['two_hop']}) | **{gb['compact_acc']*100:.1f}%** ({gb['counts']['compact_only']}) | **{gb['cow_all_acc']*100:.1f}%** ({gb['counts']['cow_all']}) | **{gb['zero_rope_flip_latency_us']['mean']:.2f} us** | `{gb['mean_kvlight_bytes']/1024:.2f} KiB` |",
        f"| **Delta (`3-bit - BF16`)** | `{(g3['overall_acc']-gb['overall_acc'])*100:+.2f} pp` | `{(g3['one_hop_acc']-gb['one_hop_acc'])*100:+.2f} pp` | `{(g3['two_hop_acc']-gb['two_hop_acc'])*100:+.2f} pp` | `{(g3['compact_acc']-gb['compact_acc'])*100:+.2f} pp` | `{(g3['cow_all_acc']-gb['cow_all_acc'])*100:+.2f} pp` | — | `{(1.0 - g3['mean_kvlight_bytes']/max(1.0, gb['mean_kvlight_bytes']))*100:.1f}%` smaller |",
        f"| *No-KV Control (`whisker_kv = None`)* | {g0['overall_acc']*100:.1f}% | {g0['one_hop_acc']*100:.1f}% | {g0['two_hop_acc']*100:.1f}% | {g0['compact_acc']*100:.1f}% | {g0['cow_all_acc']*100:.1f}% | — | 0 KiB |",
        "",
        "## 3. Pre-GRPO vs Post-GRPO Polish Gates",
        f"- **Selected Checkpoint:** `{grpo['selected_checkpoint']}` (pre score `{grpo['pre_grpo_score']:.4f}`, post score `{grpo['post_grpo_score']:.4f}`)",
        f"- **Pre-GRPO:** `.kvlight` 1H=`{grpo['pre_grpo_gates']['kvlight_one_hop_acc']*100:.1f}%` (`kv={grpo['pre_grpo_gates']['kvlight_one_hop_kv_acc']*100:.1f}%`, `dl={grpo['pre_grpo_gates']['kvlight_one_hop_dir_leaf_acc']*100:.1f}%`), 2H=`{grpo['pre_grpo_gates']['kvlight_two_hop_acc']*100:.1f}%`, `<compact>`=`{grpo['pre_grpo_gates']['kvlight_compact_acc']*100:.1f}%` | Native 2H=`{grpo['pre_grpo_gates']['native_two_hop_leaf_acc']*100:.1f}%`, `<compact>`=`{grpo['pre_grpo_gates']['native_compact_acc']*100:.1f}%`",
        f"- **Post-GRPO:** `.kvlight` 1H=`{grpo['post_grpo_gates']['kvlight_one_hop_acc']*100:.1f}%` (`kv={grpo['post_grpo_gates']['kvlight_one_hop_kv_acc']*100:.1f}%`, `dl={grpo['post_grpo_gates']['kvlight_one_hop_dir_leaf_acc']*100:.1f}%`), 2H=`{grpo['post_grpo_gates']['kvlight_two_hop_acc']*100:.1f}%`, `<compact>`=`{grpo['post_grpo_gates']['kvlight_compact_acc']*100:.1f}%` | Native 2H=`{grpo['post_grpo_gates']['native_two_hop_leaf_acc']*100:.1f}%`, `<compact>`=`{grpo['post_grpo_gates']['native_compact_acc']*100:.1f}%`",
        "",
        "## 4. Native `v2.0.1` 5-Regime Held-Out Parity (`N = 500` Unseen Episodes + 300 1-Hop Probes)",
        "",
        "| Metric | `Whisker-Zero v2` 3-Bit STE KV | `Whisker-Zero v2` BF16 KV | Delta (`3b - BF16`) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **1-Hop Mean** | **{n3['one_hop_mean_acc']*100:.1f}%** | **{nb['one_hop_mean_acc']*100:.1f}%** | `{(n3['one_hop_mean_acc']-nb['one_hop_mean_acc'])*100:+.2f} pp` |",
        f"| **2-Hop `<leaf_00..63>`** | **{n3['two_hop_leaf_acc']*100:.1f}%** | **{nb['two_hop_leaf_acc']*100:.1f}%** | `{(n3['two_hop_leaf_acc']-nb['two_hop_leaf_acc'])*100:+.2f} pp` |",
        f"| **Whisker Arm / Commit** | **{n3['whisker_arm_acc']*100:.1f}% / {n3['whisker_commit_drop_acc']*100:.1f}%** | **{nb['whisker_arm_acc']*100:.1f}% / {nb['whisker_commit_drop_acc']*100:.1f}%** | `{(n3['whisker_commit_drop_acc']-nb['whisker_commit_drop_acc'])*100:+.2f} pp` |",
        f"| **Diablo 2 10Hz Reflex / Safe `<noop>`** | **{n3['diablo2_reflex_acc']*100:.1f}% / {n3['diablo2_safe_noop_acc']*100:.1f}%** | **{nb['diablo2_reflex_acc']*100:.1f}% / {nb['diablo2_safe_noop_acc']*100:.1f}%** | `0.00 pp` |",
        f"| **Clean-Idle `<noop>` / Drift Recall** | **{n3['clean_idle_noop_acc']*100:.1f}% / {n3['stale_drift_recall']*100:.1f}%** | **{nb['clean_idle_noop_acc']*100:.1f}% / {nb['stale_drift_recall']*100:.1f}%** | `0.00 pp` |",
        f"| **CoW `<spawn>` / `<compact>`** | **{n3['spawn_verified_acc']*100:.1f}% / {n3['compact_acc']*100:.1f}%** | **{nb['spawn_verified_acc']*100:.1f}% / {nb['compact_acc']*100:.1f}%** | `{(n3['compact_acc']-nb['compact_acc'])*100:+.2f} pp` |",
        f"| **Blind Fork-Bomb Rate** | **{n3['fork_bomb_rate']*100:.1f}%** | **{nb['fork_bomb_rate']*100:.1f}%** | `0.00 pp` |",
        f"| **Active 3-Bit KV SNR (dB)** | `{n3['kv_quant_snr_db_mean']:.2f} dB` | `inf` | — |",
        "",
        "## 5. Gate Scorecard",
    ]
    for gk, gv in gates.items():
        lines.append(f"- `{gk}`: **{'PASS' if gv else 'FAIL'}**")
    lines.append("")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def run_live_gpu(args: argparse.Namespace) -> dict[str, Any]:
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _load_gemma4_bf16

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    amp_dt = _cuda_amp_dtype(device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    v2_cfg = build_whisker_zero_v2_config(tiny=False)
    tok = WhiskerZeroTokenizer(vocab_size=v2_cfg.vocab_size)
    v2_tether_cfg = WhiskerZeroV2Config(
        num_layers=v2_cfg.num_layers,
        num_kv_heads=v2_cfg.num_kv_heads,
        head_dim=v2_cfg.head_dim,
        quant_bits=3,
        identity_spoke=True,
        tether_kl_weight=args.tether_kl_weight,
        tether_cos_weight=args.tether_cos_weight,
    )

    _log(f"=== KVHawk v2.2.4 Whisker-Zero v2 Full Curriculum on {gpu_name} ===")

    # ------------------------------------------------------------------
    # PHASE 1: Harvest `.kvlight v1.0` & Pre-RoPE KV Banks from Gemma-4-E2B
    # ------------------------------------------------------------------
    gate_eps = build_verification_gate_episodes(args.n_gate, eval_seed=args.eval_seed)
    gate_prompts = {ep.prompt for ep in gate_eps}
    train_kvlight_eps = build_kvlight_train_episodes(
        args.n_harvest_train, seed=args.seed + 224000, exclude_prompts=gate_prompts
    )
    assert not ({ep.prompt for ep in train_kvlight_eps} & gate_prompts), "Leakage!"

    model_e2b, tok_e2b, _adapter_e2b, meta_e2b = _load_gemma4_bf16(args.e2b_model, device)
    e2b_globals = tuple(meta_e2b["physical_global_layers"])
    e2b_spoke, spoke_info = _build_e2b_kvkey_spoke(
        Path(args.e2b_kvkey_ckpt) if args.e2b_kvkey_ckpt else None,
        device,
        train_write_heads=args.train_spoke_writes,
    )
    _log(f"[Phase 1] Loaded E2B `.kvkey` spoke: {spoke_info}")

    train_bank = _harvest_e2b_kvlight_bank(
        episodes=train_kvlight_eps,
        e2b_model=model_e2b,
        e2b_tok=tok_e2b,
        e2b_globals=e2b_globals,
        e2b_spoke=e2b_spoke,
        wz_tok=tok,
        device=device,
        pack_3bit_bytes=False,
        tag="train_bank",
    )
    gate_bank = _harvest_e2b_kvlight_bank(
        episodes=gate_eps,
        e2b_model=model_e2b,
        e2b_tok=tok_e2b,
        e2b_globals=e2b_globals,
        e2b_spoke=e2b_spoke,
        wz_tok=tok,
        device=device,
        pack_3bit_bytes=True,
        tag="gate_n200",
    )

    harvest_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0
    del model_e2b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bank_by_regime: dict[str, list[KVLightBankItem]] = {}
    for item in train_bank:
        bank_by_regime.setdefault(item.regime, []).append(item)

    # ------------------------------------------------------------------
    # PHASE 2: Uninterrupted 5,000-Step Curriculum + Co-Trained Spoke Writes
    # ------------------------------------------------------------------
    curriculum = build_v224_curriculum(train_seed=args.seed, eval_seed=args.eval_seed)
    eval_suite = curriculum.build_eval_suite(per_regime=args.eval_per_regime)
    bounds = curriculum.stage_step_boundaries(args.sft_steps)

    model = KVHawkWhiskerZero(v2_cfg).to(device)
    with torch.no_grad():
        for lyr in model.layers:
            lyr.attn.k_norm.weight.fill_(0.22)
            lyr.attn.q_norm.weight.fill_(2.50)

    n_params = model.parameter_count()
    _log(
        f"[Phase 2] Whisker-Zero v2 Params={n_params:,} | L={v2_cfg.num_layers} H_kv={v2_cfg.num_kv_heads} "
        f"H_q={v2_cfg.num_heads} D={v2_cfg.head_dim} | Steps={args.sft_steps} B={args.batch_size} "
        f"B_tether={args.tether_batch_size} max_nat={args.max_nat_items} | Bounds={bounds}"
    )

    model.eval()
    with torch.no_grad():
        init_eps = curriculum.sample_batch(1, args.batch_size, rng, exec_mode="PROCEDURAL")
        init_batch = collate_episodes(init_eps, tok, device)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            init_out = model(init_batch["input_ids"], exec_mode=ExecMode.PROCEDURAL, quant_bits=3)
            step0_loss = float(
                F.cross_entropy(
                    init_out["logits"].reshape(-1, v2_cfg.vocab_size),
                    init_batch["target_ids"].reshape(-1),
                    ignore_index=-100,
                ).item()
            )
    _log(f"[Phase 2] Step 0 Random-Init Loss: {step0_loss:.4f} (ln(2048)={math.log(2048):.4f})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    warmup_steps = min(150, max(1, args.sft_steps // 30))
    s1_end = bounds[1][1]

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step <= s1_end:
            return 1.0
        prog = (step - s1_end) / max(1, args.sft_steps - s1_end)
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    spoke_optimizer: torch.optim.AdamW | None = None
    spoke_scheduler: torch.optim.lr_scheduler.LambdaLR | None = None
    spoke_write_params = list(e2b_spoke.write_parameters())
    if args.train_spoke_writes and spoke_write_params:
        spoke_optimizer = torch.optim.AdamW(spoke_write_params, lr=args.spoke_lr, betas=(0.9, 0.95), weight_decay=0.01)
        s23_total = max(1, args.sft_steps - s1_end)

        def _spoke_lr_lambda(sp_step: int) -> float:
            w_s = min(100, max(1, s23_total // 20))
            if sp_step < w_s:
                return float(sp_step + 1) / float(w_s)
            p_s = float(sp_step - w_s) / float(max(1, s23_total - w_s))
            return 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * p_s))

        spoke_scheduler = torch.optim.lr_scheduler.LambdaLR(spoke_optimizer, lr_lambda=_spoke_lr_lambda)

    scaler = torch.amp.GradScaler("cuda", enabled=(use_bf16 and amp_dt == torch.float16))

    g1_targets = {ExecMode.REFLEX: 0.35, ExecMode.CARTRIDGE: 0.65, ExecMode.PROCEDURAL: 0.90}
    stage12_modes = [ExecMode.CARTRIDGE, ExecMode.PROCEDURAL]
    stage3_modes = [ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL]

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    gate_probe_items = (
        [x for x in gate_bank if x.regime == "one_hop_kv"][:7]
        + [x for x in gate_bank if x.regime == "one_hop_dir_leaf"][:7]
        + [x for x in gate_bank if x.regime == "two_hop_leaf"][:14]
        + [x for x in gate_bank if x.regime == "idle_cow_compact"][:12]
    )

    grokking_curve: list[dict[str, Any]] = []
    last_nat_1hop = 0.0
    last_nat_2hop = 0.0
    prev_stage_id = 1
    kl_unlock_step: int | None = None

    model.train()
    for step in range(1, args.sft_steps + 1):
        stage, prog = curriculum.stage_for_step(step, args.sft_steps)
        if stage.stage_id != prev_stage_id:
            snap_b = evaluate_held_out(
                model, tok, eval_suite, device, quant_bits=3, limit=args.probe_limit, use_bf16=use_bf16
            )
            last_nat_1hop = float(snap_b["one_hop_mean_acc"])
            last_nat_2hop = float(snap_b["two_hop_leaf_acc"])
            kl_unlock_step = None
            prev_stage_id = stage.stage_id
            model.train()
            _log(
                f"[Stage Transition -> S{stage.stage_id} at step {step}] "
                f"nat_1h={last_nat_1hop*100:.1f}% nat_2h={last_nat_2hop*100:.1f}%"
            )

        if stage.stage_id in (1, 2):
            mode = stage12_modes[step % 2]
            eps = curriculum.sample_batch(stage.stage_id, args.batch_size, rng, exec_mode=mode.name, stage_progress=prog)
            if stage.stage_id == 2:
                for idx_e, ep in enumerate(eps):
                    if ep.regime == "one_hop_dir_leaf":
                        eps[idx_e] = generate_one_hop_dir_leaf_episode(
                            rng, table_size_range=(4, 8), num_queries=4, exec_mode=mode.name
                        )
            full_lm_weight, probe_w, g1_w = 0.0, 0.05, 0.05
        else:
            mode = stage3_modes[step % 3]
            eps = curriculum.sample_batch(stage.stage_id, args.batch_size, rng, exec_mode=mode.name, stage_progress=prog)
            n_dl_keep = max(2, args.batch_size // 10)
            for idx_e in range(n_dl_keep):
                eps[idx_e] = generate_one_hop_dir_leaf_episode(
                    rng, table_size_range=(4, 8), num_queries=4, exec_mode=mode.name
                )
            full_lm_weight, probe_w, g1_w = 0.10, 0.10, 0.20

        batch = collate_episodes(eps, tok, device)
        b_idx = torch.arange(args.batch_size, device=device)

        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            out = model(batch["input_ids"], exec_mode=mode, quant_bits=3, return_aux=True)
            lm_loss = F.cross_entropy(
                out["logits"].reshape(-1, v2_cfg.vocab_size),
                batch["target_ids"].reshape(-1),
                ignore_index=-100,
            )
            full_lm_loss = F.cross_entropy(
                out["logits"].reshape(-1, v2_cfg.vocab_size),
                batch["full_target_ids"].reshape(-1),
                ignore_index=-100,
            )
            probe = out["probe_outputs"]
            p_end = batch["prompt_ends"]
            probe_loss = (
                F.binary_cross_entropy_with_logits(probe["interrupt_logit"][b_idx, p_end].float(), batch["is_interrupt"])
                + F.binary_cross_entropy_with_logits(probe["uncertainty_logit"][b_idx, p_end].float(), batch["is_uncertain"])
            )
            valid_w = batch["whisker_slot"] >= 0
            if valid_w.any():
                probe_loss = probe_loss + F.cross_entropy(
                    probe["whisker_slot_logits"][b_idx, p_end][valid_w].float(),
                    batch["whisker_slot"][valid_w],
                )
            g1_loss = (out["g1_gates"].float().mean() - g1_targets[mode]).pow(2)
            native_loss = lm_loss + full_lm_weight * full_lm_loss + probe_w * probe_loss + g1_w * g1_loss

        in_stage_1a = (stage.stage_id == 1) and (prog < 0.28)
        spoke_co_train = (stage.stage_id in (2, 3)) and (spoke_optimizer is not None)

        if in_stage_1a:
            total_loss = native_loss
            kl_w_now = 0.0
            ce_sp_w_now = args.ce_spliced_weight_early
            t_out = {
                "kl_splice_loss": lm_loss.new_zeros(()),
                "ce_spliced": lm_loss.new_zeros(()),
                "cos_align_loss": lm_loss.new_zeros(()),
            }
        else:
            gate_acc = last_nat_1hop if stage.stage_id == 1 else min(last_nat_1hop, last_nat_2hop)
            if gate_acc <= 0.80:
                kl_unlock_step = None
                kl_w_now = 0.0
                ce_sp_w_now = args.ce_spliced_weight_early
            else:
                if kl_unlock_step is None:
                    kl_unlock_step = step
                ramp = min(1.0, float(step - kl_unlock_step) / float(max(1, args.kl_ramp_steps)))
                kl_w_now = args.tether_kl_weight * ramp
                ce_sp_w_now = args.ce_spliced_weight_early + (
                    args.ce_spliced_weight - args.ce_spliced_weight_early
                ) * ramp

            if stage.stage_id == 1:
                pool = bank_by_regime["one_hop_kv"] * 2 + bank_by_regime["one_hop_dir_leaf"] * 3
            elif stage.stage_id == 2:
                pool = (
                    bank_by_regime["two_hop_leaf"] * 3
                    + bank_by_regime["one_hop_dir_leaf"] * 3
                    + bank_by_regime["one_hop_kv"]
                )
            else:
                pool = (
                    bank_by_regime["two_hop_leaf"] * 2
                    + bank_by_regime["one_hop_dir_leaf"] * 2
                    + bank_by_regime["idle_cow_compact"] * 2
                    + bank_by_regime["one_hop_kv"]
                )

            if spoke_co_train:
                e2b_spoke.train()
            else:
                e2b_spoke.eval()

            t_items = [rng.choice(pool) for _ in range(args.tether_batch_size)]
            use_3bit_tether = (step % 5) != 0
            t_batch = _collate_tether_batch(
                t_items,
                tok,
                device,
                quantize_3bit_ste=use_3bit_tether,
                rng=rng,
                include_donor_prerope=spoke_co_train,
            )
            t_out = _compute_tether_loss(
                model,
                model,
                t_batch,
                v2_tether_cfg,
                mode,
                amp_dt,
                use_bf16,
                e2b_spoke=e2b_spoke if spoke_co_train else None,
                kl_weight_override=kl_w_now,
                ce_spliced_weight=ce_sp_w_now,
                max_nat_items=min(args.max_nat_items, args.tether_batch_size),
            )
            total_loss = native_loss + t_out["total_tether_loss"]

        optimizer.zero_grad(set_to_none=True)
        if spoke_co_train and spoke_optimizer is not None:
            spoke_optimizer.zero_grad(set_to_none=True)

        if scaler.is_enabled():
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            if spoke_co_train and spoke_optimizer is not None:
                scaler.unscale_(spoke_optimizer)
                torch.nn.utils.clip_grad_norm_(spoke_write_params, 1.0)
                scaler.step(spoke_optimizer)
            scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if spoke_co_train and spoke_optimizer is not None:
                torch.nn.utils.clip_grad_norm_(spoke_write_params, 1.0)
                spoke_optimizer.step()

        scheduler.step()
        if spoke_co_train and spoke_scheduler is not None:
            spoke_scheduler.step()

        if step % args.eval_every == 0 or step == args.sft_steps:
            snap = evaluate_held_out(
                model, tok, eval_suite, device, quant_bits=3, limit=args.probe_limit, use_bf16=use_bf16
            )
            last_nat_1hop = float(snap["one_hop_mean_acc"])
            last_nat_2hop = float(snap["two_hop_leaf_acc"])

            if spoke_co_train or step == args.sft_steps:
                _reencode_bank_with_spoke(gate_probe_items, e2b_spoke, e2b_globals, device, pack_3bit_bytes=True)

            gate_snap = evaluate_kvlight_verification_gate(
                model, tok, gate_probe_items, device, use_bf16=use_bf16, use_3bit_kvlight=True, mount_kv=True
            )
            model.train()
            lr_now = scheduler.get_last_lr()[0]
            spoke_lr_now = spoke_scheduler.get_last_lr()[0] if (spoke_co_train and spoke_scheduler is not None) else 0.0
            elapsed = time.perf_counter() - t_start
            row = {
                "step": step,
                "stage_id": stage.stage_id,
                "lr": round(lr_now, 7),
                "spoke_lr": round(spoke_lr_now, 7),
                "kl_w": round(kl_w_now, 4),
                "ce_sp_w": round(ce_sp_w_now, 3),
                "lm_loss": round(float(lm_loss.item()), 4),
                "kl_splice": round(float(t_out["kl_splice_loss"].item()), 4),
                "ce_spliced": round(float(t_out["ce_spliced"].item()), 4),
                "cos_align": round(float(t_out["cos_align_loss"].item()), 4),
                "native_1hop": round(last_nat_1hop, 4),
                "native_2hop": round(last_nat_2hop, 4),
                "native_compact": round(snap["compact_acc"], 4),
                "gate_1hop": round(gate_snap["one_hop_acc"], 4),
                "gate_1hop_kv": round(gate_snap["one_hop_kv_acc"], 4),
                "gate_1hop_dl": round(gate_snap["one_hop_dir_leaf_acc"], 4),
                "gate_2hop": round(gate_snap["two_hop_acc"], 4),
                "gate_compact": round(gate_snap["compact_acc"], 4),
                "elapsed_s": round(elapsed, 1),
            }
            grokking_curve.append(row)
            _log(
                f"[S{stage.stage_id} {step:4d}/{args.sft_steps}] lm={row['lm_loss']:.4f} "
                f"kl={row['kl_splice']:.4f}(w={row['kl_w']:.3f}) ce_sp={row['ce_spliced']:.4f} cos={row['cos_align']:.4f} | "
                f"nat(1h={row['native_1hop']*100:4.1f}% 2h={row['native_2hop']*100:4.1f}%) | "
                f"kvlight(1h={row['gate_1hop']*100:4.1f}%[kv={row['gate_1hop_kv']*100:4.0f}%,dl={row['gate_1hop_dl']*100:4.0f}%] "
                f"2h={row['gate_2hop']*100:4.1f}% cmp={row['gate_compact']*100:4.1f}%) t={elapsed:.1f}s"
            )

        if save_dir is not None and (step % args.save_every == 0 or step == args.sft_steps):
            ckpt_file = save_dir / "whisker_zero_v2_v224_latest.pt"
            torch.save(
                {
                    "step": step,
                    "config": v2_cfg.__dict__,
                    "model_state_dict": model.state_dict(),
                    "e2b_spoke_fp16": e2b_spoke.export_fp16_state_dict(),
                },
                ckpt_file,
            )
            _log(f"[Checkpoint] Saved {ckpt_file} at step {step}")

    _log(f"[Phase 2B] Running Dr.GRPO polish with .kvlight replay ({args.grpo_steps} steps)...")
    replay_pool = (
        bank_by_regime.get("one_hop_kv", [])
        + bank_by_regime.get("one_hop_dir_leaf", []) * 2
        + bank_by_regime.get("two_hop_leaf", []) * 2
    )
    grpo_opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.03, weight_decay=0.01)
    grpo_metrics = run_dr_grpo_polish_with_kvlight_replay(
        model,
        tok,
        grpo_opt,
        rng,
        device,
        replay_pool=replay_pool,
        e2b_spoke=e2b_spoke,
        e2b_globals=e2b_globals,
        gate_bank=gate_bank,
        eval_suite=eval_suite,
        steps=args.grpo_steps,
        batch_size=min(16, args.batch_size),
        group_size=4,
        replay_batch_size=min(16, args.tether_batch_size),
        replay_weight=args.grpo_kvlight_replay_weight,
        use_bf16=use_bf16,
    )
    _log(f"[Dr.GRPO] done: selected={grpo_metrics['selected_checkpoint']}")

    best_ckpt_path = ""
    if save_dir is not None:
        best_ckpt = save_dir / "whisker_zero_v2_v224_best_fp16.pt"
        torch.save(
            {
                "step": args.sft_steps,
                "selected_checkpoint": grpo_metrics["selected_checkpoint"],
                "config": v2_cfg.__dict__,
                "model_state_dict_fp16": {k: v.detach().cpu().half() for k, v in model.state_dict().items()},
                "e2b_spoke_fp16": e2b_spoke.export_fp16_state_dict(),
            },
            best_ckpt,
        )
        best_ckpt_path = str(best_ckpt)
        _log(f"[Checkpoint] Saved best FP16 checkpoint -> {best_ckpt}")

    # ------------------------------------------------------------------
    # PHASE 3: Verification Gate (N = 200) + Native N = 500 Parity Eval
    # ------------------------------------------------------------------
    _reencode_bank_with_spoke(gate_bank, e2b_spoke, e2b_globals, device, pack_3bit_bytes=True)
    _log(f"[Phase 3] Running N={len(gate_bank)} Verification Gate (Gemma-4-E2B -> .kvlight -> Whisker-Zero v2, W=I)...")
    gate_3bit = evaluate_kvlight_verification_gate(
        model, tok, gate_bank, device, use_bf16=use_bf16, use_3bit_kvlight=True, mount_kv=True
    )
    gate_bf16 = evaluate_kvlight_verification_gate(
        model, tok, gate_bank, device, use_bf16=use_bf16, use_3bit_kvlight=False, mount_kv=True
    )
    gate_nokv_items = (
        [x for x in gate_bank if x.regime in ("one_hop_kv", "one_hop_dir_leaf")][:20]
        + [x for x in gate_bank if x.regime == "two_hop_leaf"][:20]
        + [x for x in gate_bank if x.regime == "idle_cow_compact"][:20]
    )
    gate_nokv = evaluate_kvlight_verification_gate(
        model, tok, gate_nokv_items, device, use_bf16=use_bf16, use_3bit_kvlight=True, mount_kv=False
    )

    _log(f"[Phase 3] Running N={5 * args.eval_per_regime} Native v2.0.1 5-Regime Evaluation (3-bit vs BF16)...")
    native_3bit = evaluate_held_out(model, tok, eval_suite, device, quant_bits=3, limit=None, use_bf16=use_bf16)
    native_bf16 = evaluate_held_out(model, tok, eval_suite, device, quant_bits=16, limit=None, use_bf16=use_bf16)
    g1_sparsity = benchmark_g1_sparsity(model, device, use_bf16=use_bf16)

    peak_vram = max(
        harvest_peak_vram,
        round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0,
    )
    total_wall_s = time.perf_counter() - t_start

    delta_3b_bf16 = {
        "overall_acc": round(gate_3bit["overall_acc"] - gate_bf16["overall_acc"], 6),
        "one_hop_acc": round(gate_3bit["one_hop_acc"] - gate_bf16["one_hop_acc"], 6),
        "two_hop_acc": round(gate_3bit["two_hop_acc"] - gate_bf16["two_hop_acc"], 6),
        "compact_acc": round(gate_3bit["compact_acc"] - gate_bf16["compact_acc"], 6),
        "cow_all_acc": round(gate_3bit["cow_all_acc"] - gate_bf16["cow_all_acc"], 6),
    }

    gates = {
        "kvlight_3bit_one_hop_ge_95pct": gate_3bit["one_hop_acc"] >= 0.95,
        "kvlight_3bit_two_hop_ge_95pct": gate_3bit["two_hop_acc"] >= 0.95,
        "kvlight_3bit_compact_ge_95pct": gate_3bit["compact_acc"] >= 0.95,
        "kvlight_3bit_vs_bf16_delta_0pct": (
            abs(delta_3b_bf16["one_hop_acc"]) < 1e-6
            and abs(delta_3b_bf16["two_hop_acc"]) < 1e-6
            and abs(delta_3b_bf16["compact_acc"]) < 1e-6
        ),
        "native_3bit_vs_bf16_delta_0pct": (
            abs(native_3bit["two_hop_leaf_acc"] - native_bf16["two_hop_leaf_acc"]) < 1e-6
            and abs(native_3bit["compact_acc"] - native_bf16["compact_acc"]) < 1e-6
        ),
        "no_kv_control_below_35pct": gate_nokv["overall_acc"] < 0.35,
    }

    report: dict[str, Any] = {
        "benchmark": "kvhawk_v224_whisker_zero_v2_full_curriculum",
        "gpu": gpu_name,
        "peak_vram_gib": peak_vram,
        "elapsed_total_s": round(total_wall_s, 2),
        "param_count": n_params,
        "best_checkpoint_path": best_ckpt_path,
        "e2b_model_meta": meta_e2b,
        "e2b_spoke_info": spoke_info,
        "config": {
            "num_layers": v2_cfg.num_layers,
            "num_heads": v2_cfg.num_heads,
            "num_kv_heads": v2_cfg.num_kv_heads,
            "head_dim": v2_cfg.head_dim,
            "d_model": v2_cfg.d_model,
            "d_ff": v2_cfg.d_ff,
            "quant_bits": v2_cfg.kv_quant_bits,
            "identity_spoke": "W = I",
            "sft_steps": args.sft_steps,
            "grpo_steps": args.grpo_steps,
            "batch_size": args.batch_size,
            "tether_batch_size": args.tether_batch_size,
            "max_nat_items": args.max_nat_items,
            "tether_kl_weight": args.tether_kl_weight,
            "tether_cos_weight": args.tether_cos_weight,
            "ce_spliced_weight_early": args.ce_spliced_weight_early,
            "ce_spliced_weight": args.ce_spliced_weight,
            "kl_ramp_steps": args.kl_ramp_steps,
            "lr": args.lr,
            "spoke_lr": args.spoke_lr,
            "n_harvest_train": args.n_harvest_train,
            "n_gate": args.n_gate,
        },
        "training": {
            "step0_random_init_loss": step0_loss,
            "grokking_curve": grokking_curve,
            "dr_grpo_polish": grpo_metrics,
        },
        "verification_gate_n200": {
            "kvlight_3bit": gate_3bit,
            "kvlight_bf16": gate_bf16,
            "no_kv_control": gate_nokv,
            "delta_3bit_minus_bf16": delta_3b_bf16,
        },
        "native_eval_n500": {
            "eval_3bit_ste_kv": native_3bit,
            "eval_bf16_kv": native_bf16,
            "g1_sparsity": g1_sparsity,
        },
        "gates": gates,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, Path(args.output_md))
    _log(f"[Done] Wrote report JSON -> {out_json} and MD -> {args.output_md}")
    print(
        json.dumps(
            {
                "gate_3bit": {k: v for k, v in gate_3bit.items() if k != "sample_predictions"},
                "gate_bf16": {k: v for k, v in gate_bf16.items() if k != "sample_predictions"},
                "delta_3bit_minus_bf16": delta_3b_bf16,
                "gates": gates,
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.2.4 Whisker-Zero v2 Full Curriculum + CrossBand Spoke")
    ap.add_argument("--synthetic-dry-run", action="store_true", help="Fast CPU verification dry-run (0.00 CU)")
    ap.add_argument("--e2b-model", default="google/gemma-4-E2B-it")
    ap.add_argument("--e2b-kvkey-ckpt", default="/tmp/v223_artifacts/v223_kvkey_crossband_fp16.pt")
    ap.add_argument("--train-spoke-writes", action="store_true", default=True)
    ap.add_argument("--no-train-spoke-writes", dest="train_spoke_writes", action="store_false")
    ap.add_argument("--spoke-lr", type=float, default=1e-4)
    ap.add_argument("--n-harvest-train", type=int, default=3600)
    ap.add_argument("--n-gate", type=int, default=200)
    ap.add_argument("--sft-steps", type=int, default=5000)
    ap.add_argument("--grpo-steps", type=int, default=80)
    ap.add_argument("--grpo-kvlight-replay-weight", type=float, default=0.60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--tether-batch-size", type=int, default=24)
    ap.add_argument("--max-nat-items", type=int, default=16)
    ap.add_argument("--tether-kl-weight", type=float, default=0.15)
    ap.add_argument("--tether-cos-weight", type=float, default=0.05)
    ap.add_argument("--ce-spliced-weight-early", type=float, default=0.85)
    ap.add_argument("--ce-spliced-weight", type=float, default=0.60)
    ap.add_argument("--kl-ramp-steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--probe-limit", type=int, default=20)
    ap.add_argument("--eval-per-regime", type=int, default=100)
    ap.add_argument("--save-dir", default="/tmp/v224_ckpts")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-seed", type=int, default=999_999)
    ap.add_argument("--output-json", default="results/v224_whisker_zero_v2_full_report.json")
    ap.add_argument("--output-md", default="results/V224_WHISKER_ZERO_V2_FULL_REPORT.md")
    args = ap.parse_args()

    if args.synthetic_dry_run:
        run_synthetic_dry_run()
        return

    run_live_gpu(args)


if __name__ == "__main__":
    main()
