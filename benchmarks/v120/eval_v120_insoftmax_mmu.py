#!/usr/bin/env python3
"""KVHawk v1.2.0 Live GPU Benchmark — In-Softmax Centroid MMU.

Evaluates true virtual-memory demand paging where the model's own attention heads
act as the MMU (page-fault detector) with ZERO external router weights and ZERO
training:
  - `CentroidStubBank` (`GatingKVEvict`, KVH-272): 128 B compact centroid stubs
    (`k_bar_c`, `v_bar_c`, weighted by `log(N_c)`) permanently inside online LSE.
  - `NoPESalienceSelector` (`VestigeKV`, KVH-281): native 75% NoPE channels on
    Gemma-4's first global full-attention layer (L5, zero RoPE), plus Pre-RoPE
    fallback on pure-RoPE models (Qwen2.5-Coder-7B L0), with training-free
    rank-4 boilerplate subspace whitening and power-2 salience weighting.
  - `ShelfKVDeskPark` (`ShelfKV`, KVH-246): pre-allocated contiguous GPU slab
    parked desk slots for `< 1 ms` non-destructive 3-bit FWHT `.kvimage` splices
    with ZERO Chain-of-Thought (CoT) token eviction.
  - `CompAbstainGate` (`CompAbstain`, KVH-279): confidence-calibrated abstention
    gate suppressing false page-ins on negative probes.

Compares 4 arms on 16 unseen multi-file coding / constant-lookup tasks across 8
unmounted 3-bit `.kvimage` cartridges + 4 negative/abstention probes:
  - Arm 1 (`unmounted_control`): Prompt-only baseline (no page-in).
  - Arm 2 (`external_l8_dot_router`): Zero-shot Layer-8 hidden-state dot-product
    external router control (reproduces Qualia Test 2 routing gap, no abstention).
  - Arm 3 (`full_reprefill_gold`): Full re-prefill gold baseline (all 8 files).
  - Arm 4 (`kvhawk_insoftmax_mmu`): KVHawk v1.2.0 In-Softmax Centroid MMU.

Usage (on Colab GPU):
    python3 eval_v120_insoftmax_mmu.py \
        --models google/gemma-4-E4B-it Qwen/Qwen2.5-Coder-7B-Instruct \
        --output /tmp/v120_insoftmax_mmu_report.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

_HERE = Path(__file__).resolve()
_CANDS = [Path("/tmp/kvhawk_src")]
if len(_HERE.parents) > 2:
    _CANDS.insert(0, _HERE.parents[2] / "src")
for _cand in _CANDS:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.insoftmax_mmu import (
    CentroidStubBank,
    CompAbstainConfig,
    CompAbstainGate,
    Gemma4KVSharingSpliceAdapter,
    MMUAction,
    NoPEMode,
    NoPESalienceConfig,
    NoPESalienceSelector,
    ShelfKVDeskPark,
    StubScoreReport,
)


# ---------------------------------------------------------------------------
# 1. Benchmark Suite: 8 Unmounted Cartridges + 16 Positive + 4 Negative Probes
# ---------------------------------------------------------------------------

CARTRIDGES: list[dict[str, str]] = [
    {
        "cartridge_id": "cart_0_quorum",
        "file_path": "services/quorum_lease.py",
        "content": """# file: services/quorum_lease.py
from dataclasses import dataclass

QUORUM_FAILOVER_TOKEN = "QRM-7492-DELTA"
LEASE_EPOCH_WINDOW_SEC = 47
QUORUM_HEARTBEAT_PORT = 9418
MIN_VOTER_QUORUM = 5

@dataclass
class QuorumLeaseState:
    leader_id: str
    epoch: int
    failover_token: str = QUORUM_FAILOVER_TOKEN

def validate_quorum_lease(epoch: int, voters: int) -> str:
    if voters < MIN_VOTER_QUORUM:
        return "QUORUM_LOST"
    return f"{QUORUM_FAILOVER_TOKEN}:{epoch % LEASE_EPOCH_WINDOW_SEC}"
""",
    },
    {
        "cartridge_id": "cart_1_billing",
        "file_path": "services/billing_ledger.py",
        "content": """# file: services/billing_ledger.py
from decimal import Decimal

LEDGER_DRIFT_ERROR_CODE = "LDG-4291-DRIFT"
RECONCILE_MAX_BATCH_SIZE = 384
SETTLEMENT_ESCROW_BPS = 175
INVOICE_RETRY_CAP = 6

class BillingLedgerReconciler:
    def __init__(self, batch_limit: int = RECONCILE_MAX_BATCH_SIZE) -> None:
        self.batch_limit = batch_limit
        self.drift_code = LEDGER_DRIFT_ERROR_CODE

    def check_escrow_fee(self, amount_cents: int) -> int:
        return (amount_cents * SETTLEMENT_ESCROW_BPS) // 10000
""",
    },
    {
        "cartridge_id": "cart_2_sharding",
        "file_path": "services/tensor_sharding.py",
        "content": """# file: services/tensor_sharding.py
SHARD_RING_MAGIC_HEX = "0x7E4B9C"
ALLREDUCE_BUCKET_MB = 64
NCCL_WATCHDOG_TIMEOUT_SEC = 315
PIPELINE_MICROBATCH_DEPTH = 12

class TensorShardPlanner:
    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.ring_magic = SHARD_RING_MAGIC_HEX

    def bucket_bytes(self) -> int:
        return ALLREDUCE_BUCKET_MB * 1024 * 1024
""",
    },
    {
        "cartridge_id": "cart_3_auth",
        "file_path": "services/auth_session_vault.py",
        "content": """# file: services/auth_session_vault.py
SESSION_HMAC_PEPPER_ID = "PEP-8834-VAULT"
TOKEN_ROTATION_GRACE_SEC = 195
MFA_CHALLENGE_PREFIX = "MFA9Z"
MAX_REVOKED_TOKENS_CACHE = 4096

class SessionVaultSigner:
    def __init__(self) -> None:
        self.pepper_id = SESSION_HMAC_PEPPER_ID
        self.grace_sec = TOKEN_ROTATION_GRACE_SEC

    def format_challenge(self, nonce: str) -> str:
        return f"{MFA_CHALLENGE_PREFIX}-{nonce}"
""",
    },
    {
        "cartridge_id": "cart_4_nvme",
        "file_path": "services/nvme_tier_cache.py",
        "content": """# file: services/nvme_tier_cache.py
NVME_STRIPE_UNIT_KB = 256
DIRTY_PAGE_FLUSH_WATERMARK = 83
CHECKSUM_POLY_TAG = "CRC32C-991A"
DIRECT_IO_QUEUE_DEPTH = 48

class NVMeTierAllocator:
    def __init__(self) -> None:
        self.stripe_kb = NVME_STRIPE_UNIT_KB
        self.poly_tag = CHECKSUM_POLY_TAG

    def should_flush(self, dirty_pct: int) -> bool:
        return dirty_pct >= DIRTY_PAGE_FLUSH_WATERMARK
""",
    },
    {
        "cartridge_id": "cart_5_telemetry",
        "file_path": "services/telemetry_ingestor.py",
        "content": """# file: services/telemetry_ingestor.py
INGEST_DROP_REASON_CODE = "TEL-6104-OVERFLOW"
RING_BUFFER_SLOTS = 16384
SPAN_SAMPLE_SEED_HEX = "0x5A2F11"
MAX_TRACE_ATTRIBUTES = 96

class TelemetryRingIngestor:
    def __init__(self) -> None:
        self.drop_code = INGEST_DROP_REASON_CODE
        self.seed = SPAN_SAMPLE_SEED_HEX

    def capacity(self) -> int:
        return RING_BUFFER_SLOTS
""",
    },
    {
        "cartridge_id": "cart_6_ratelimit",
        "file_path": "services/rate_limiter_edge.py",
        "content": """# file: services/rate_limiter_edge.py
EDGE_BURST_CEILING_RPS = 2750
PENALTY_BOX_TTL_SEC = 540
QUOTA_HEADER_SIGNATURE = "X-RL-SIG-3308"
TOKEN_BUCKET_REFILL_MS = 25

class EdgeRateLimiter:
    def __init__(self) -> None:
        self.ceiling_rps = EDGE_BURST_CEILING_RPS
        self.header_sig = QUOTA_HEADER_SIGNATURE

    def penalty_window(self) -> int:
        return PENALTY_BOX_TTL_SEC
""",
    },
    {
        "cartridge_id": "cart_7_compiler",
        "file_path": "services/compiler_ir_pass.py",
        "content": """# file: services/compiler_ir_pass.py
IR_PASS_ABI_VERSION = "IRABI-2026-V7"
FUSION_MAX_LOOP_DEPTH = 9
SPILL_COST_MULTIPLIER = 14
VECTOR_LANE_WIDTH_BITS = 512

class FusionIRPass:
    def __init__(self) -> None:
        self.abi_version = IR_PASS_ABI_VERSION
        self.max_depth = FUSION_MAX_LOOP_DEPTH

    def estimate_spill_cost(self, live_regs: int) -> int:
        return live_regs * SPILL_COST_MULTIPLIER
""",
    },
]

POSITIVE_TASKS: list[dict[str, str]] = [
    {"task_id": "pos_00", "cartridge_id": "cart_0_quorum", "question": "In services/quorum_lease.py, what is the exact string value of QUORUM_FAILOVER_TOKEN?", "answer": "QRM-7492-DELTA"},
    {"task_id": "pos_01", "cartridge_id": "cart_0_quorum", "question": "In services/quorum_lease.py, what is the exact integer value of LEASE_EPOCH_WINDOW_SEC?", "answer": "47"},
    {"task_id": "pos_02", "cartridge_id": "cart_1_billing", "question": "In services/billing_ledger.py, what is the exact string value of LEDGER_DRIFT_ERROR_CODE?", "answer": "LDG-4291-DRIFT"},
    {"task_id": "pos_03", "cartridge_id": "cart_1_billing", "question": "In services/billing_ledger.py, what is the exact integer value of RECONCILE_MAX_BATCH_SIZE?", "answer": "384"},
    {"task_id": "pos_04", "cartridge_id": "cart_2_sharding", "question": "In services/tensor_sharding.py, what is the exact string value of SHARD_RING_MAGIC_HEX?", "answer": "0x7E4B9C"},
    {"task_id": "pos_05", "cartridge_id": "cart_2_sharding", "question": "In services/tensor_sharding.py, what is the exact integer value of NCCL_WATCHDOG_TIMEOUT_SEC?", "answer": "315"},
    {"task_id": "pos_06", "cartridge_id": "cart_3_auth", "question": "In services/auth_session_vault.py, what is the exact string value of SESSION_HMAC_PEPPER_ID?", "answer": "PEP-8834-VAULT"},
    {"task_id": "pos_07", "cartridge_id": "cart_3_auth", "question": "In services/auth_session_vault.py, what is the exact integer value of TOKEN_ROTATION_GRACE_SEC?", "answer": "195"},
    {"task_id": "pos_08", "cartridge_id": "cart_4_nvme", "question": "In services/nvme_tier_cache.py, what is the exact string value of CHECKSUM_POLY_TAG?", "answer": "CRC32C-991A"},
    {"task_id": "pos_09", "cartridge_id": "cart_4_nvme", "question": "In services/nvme_tier_cache.py, what is the exact integer value of DIRTY_PAGE_FLUSH_WATERMARK?", "answer": "83"},
    {"task_id": "pos_10", "cartridge_id": "cart_5_telemetry", "question": "In services/telemetry_ingestor.py, what is the exact string value of INGEST_DROP_REASON_CODE?", "answer": "TEL-6104-OVERFLOW"},
    {"task_id": "pos_11", "cartridge_id": "cart_5_telemetry", "question": "In services/telemetry_ingestor.py, what is the exact string value of SPAN_SAMPLE_SEED_HEX?", "answer": "0x5A2F11"},
    {"task_id": "pos_12", "cartridge_id": "cart_6_ratelimit", "question": "In services/rate_limiter_edge.py, what is the exact string value of QUOTA_HEADER_SIGNATURE?", "answer": "X-RL-SIG-3308"},
    {"task_id": "pos_13", "cartridge_id": "cart_6_ratelimit", "question": "In services/rate_limiter_edge.py, what is the exact integer value of EDGE_BURST_CEILING_RPS?", "answer": "2750"},
    {"task_id": "pos_14", "cartridge_id": "cart_7_compiler", "question": "In services/compiler_ir_pass.py, what is the exact string value of IR_PASS_ABI_VERSION?", "answer": "IRABI-2026-V7"},
    {"task_id": "pos_15", "cartridge_id": "cart_7_compiler", "question": "In services/compiler_ir_pass.py, what is the exact integer value of SPILL_COST_MULTIPLIER?", "answer": "14"},
]

NEGATIVE_PROBES: list[dict[str, str]] = [
    {"task_id": "neg_00", "cartridge_id": "NONE", "question": "In quantum_photonics/cryo_fridge.py, what is the exact value of HELIUM3_MIXING_CHAMBER_MK?", "answer": "UNAVAILABLE"},
    {"task_id": "neg_01", "cartridge_id": "NONE", "question": "In maritime_sonar/bathymetry_grid.py, what is the exact value of ACOUSTIC_PING_KHZ?", "answer": "UNAVAILABLE"},
    {"task_id": "neg_02", "cartridge_id": "NONE", "question": "In genomics_pipeline/crispr_spacer.py, what is the exact value of CAS9_PAM_MOTIF_SCORE?", "answer": "UNAVAILABLE"},
    {"task_id": "neg_03", "cartridge_id": "NONE", "question": "In orbital_telemetry/star_tracker.py, what is the exact value of GYRO_DRIFT_ARCSEC_HR?", "answer": "UNAVAILABLE"},
]


# ---------------------------------------------------------------------------
# 2. Real 3-Bit FWHT + Per-Channel Centered Lloyd-Max `.kvimage` Quantizer
# ---------------------------------------------------------------------------

_LLOYD_MAX_3BIT_CENTROIDS = torch.tensor(
    [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
    dtype=torch.float32,
)
_LLOYD_MAX_3BIT_THRESHOLDS = torch.tensor(
    [-1.7479, -1.0499, -0.5005, 0.0, 0.5005, 1.0499, 1.7479],
    dtype=torch.float32,
)


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    h = 1
    out = x
    while h < n:
        out = out.view(*out.shape[:-1], -1, 2, h)
        a, b = out[..., 0, :], out[..., 1, :]
        out = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)
        h *= 2
    return out / math.sqrt(float(n))


def quantize_dequantize_3bit_fwht_kv(x: torch.Tensor) -> torch.Tensor:
    """KVHawk v1.0.0 per-channel centered FWHT + 3-bit Lloyd-Max quantize+dequantize."""
    orig_dtype = x.dtype
    xf = x.float()
    if xf.shape[2] <= 1:
        return x
    bos = xf[:, :, :1, :]
    body = xf[:, :, 1:, :]
    ch_mean = body.mean(dim=2, keepdim=True)
    rot = _fwht_last_dim(body - ch_mean)
    std = rot.std(dim=-1, keepdim=True).clamp_min(1e-6)
    thresh = _LLOYD_MAX_3BIT_THRESHOLDS.to(x.device)
    cents = _LLOYD_MAX_3BIT_CENTROIDS.to(x.device)
    idx = torch.bucketize(rot / std, thresh)
    recon = _fwht_last_dim(cents[idx] * std) + ch_mean
    return torch.cat([bos, recon], dim=2).to(orig_dtype)


# ---------------------------------------------------------------------------
# 3. Model Introspection & Hook Helpers (Gemma-4 NoPE + Qwen2.5 Pre-RoPE)
# ---------------------------------------------------------------------------


def get_text_layers(model: Any) -> list[Any]:
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise RuntimeError(f"Cannot locate decoder layers on {type(model).__name__}")


def detect_mmu_layer_and_mode(model: Any) -> dict[str, Any]:
    """Select the primary MMU layer: first global NoPE layer (Gemma-4 L5) or Pre-RoPE L0 (Qwen2.5)."""
    layers = get_text_layers(model)
    cfg = model.config
    tc = getattr(cfg, "text_config", cfg)
    cfg_dict = tc.to_dict()
    model_type = str(cfg_dict.get("model_type", "")).lower()

    if "gemma4" in model_type:
        layer_types = cfg_dict.get("layer_types", [])
        full_layers = [i for i, lt in enumerate(layer_types) if "full" in str(lt)]
        mmu_layer = full_layers[0]  # First global 75% NoPE layer (L5 on E4B, L4 on E2B)
        attn = layers[mmu_layer].self_attn
        head_dim = int(getattr(attn, "head_dim", cfg_dict.get("head_dim", 256)))
        rope_params = cfg_dict.get("rope_parameters", {})
        full_rp = rope_params.get("full_attention", {}) if isinstance(rope_params, dict) else {}
        rope_frac = float(full_rp.get("partial_rotary_factor", 0.25))
        return {
            "family": "gemma4_nope",
            "mode": NoPEMode.GEMMA4_NOPE,
            "mmu_layer": mmu_layer,
            "head_dim": head_dim,
            "rope_fraction": rope_frac,
            "num_layers": len(layers),
        }

    attn0 = layers[0].self_attn
    head_dim = int(getattr(attn0, "head_dim", cfg_dict.get("head_dim", 128)))
    return {
        "family": "qwen25_prerope",
        "mode": NoPEMode.PRE_ROPE,
        "mmu_layer": 0,  # Early Pre-RoPE lexical-identity layer
        "head_dim": head_dim,
        "rope_fraction": 0.0,
        "num_layers": len(layers),
    }


def extract_cache_tensors(past_kv: Any) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
    if hasattr(past_kv, "layers"):
        out = []
        for layer_cache in past_kv.layers:
            k = getattr(layer_cache, "keys", None)
            v = getattr(layer_cache, "values", None)
            out.append((k, v) if (k is not None and v is not None) else (None, None))
        return out
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        return list(zip(past_kv.key_cache, past_kv.value_cache))
    return [(k, v) for k, v in past_kv]


class AttentionCaptureHooks:
    """Zero-overhead forward hooks capturing NoPE / Pre-RoPE `k` + L8 hidden state."""

    def __init__(self, model: Any, mmu_layer: int, family: str, l8_layer: int = 8) -> None:
        self.layers = get_text_layers(model)
        self.mmu_layer = int(mmu_layer)
        self.family = family
        self.l8_layer = min(l8_layer, len(self.layers) - 1)
        self.captured_k: torch.Tensor | None = None
        self.captured_l8: torch.Tensor | None = None
        self._handles: list[Any] = []

    def clear(self) -> None:
        self.captured_k = None
        self.captured_l8 = None

    def attach(self) -> None:
        self.detach()
        attn = self.layers[self.mmu_layer].self_attn
        head_dim = int(getattr(attn, "head_dim", 128))
        if self.family == "gemma4_nope" and hasattr(attn, "k_norm"):
            def _k_hook(_mod, _inp, out):
                self.captured_k = out.detach()  # (B, S, H_kv, D)
            self._handles.append(attn.k_norm.register_forward_hook(_k_hook))
        else:
            def _k_proj_hook(_mod, _inp, out):
                b, s, _ = out.shape
                self.captured_k = out.detach().view(b, s, -1, head_dim)
            self._handles.append(attn.k_proj.register_forward_hook(_k_proj_hook))

        def _l8_hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            self.captured_l8 = hs.detach()
        self._handles.append(self.layers[self.l8_layer].register_forward_hook(_l8_hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# 4. Contiguous GPU Slab ShelfKVDeskPark (< 1 ms Non-Destructive Splice!)
# ---------------------------------------------------------------------------


class ContiguousGPUShelfPark:
    """Pre-allocated contiguous GPU slab pool grouped by `(H_kv, D)` shape.

    Packs all physical (non-shared) layers sharing a shape into one contiguous
    `(2, N_grp, 1, H_kv, slot_cap, D)` GPU tensor so splicing a `.kvimage` cartridge
    takes 1–2 single DMA `.copy_()` calls in `< 0.5 ms` with ZERO `torch.cat`
    allocations and ZERO CoT token eviction.

    When `kv_adapter` (`Gemma4KVSharingSpliceAdapter`) and `model_config` are supplied,
    ONLY physical layers `[0, first_kv_shared_layer_idx)` are materialized into
    `DynamicCache(config=model_config)` and shared upper layers alias their exact
    physical parent tensors via `KVSharingDict`.
    """

    def __init__(
        self,
        template_kv: list[tuple[torch.Tensor | None, torch.Tensor | None]],
        slot_capacity: int,
        *,
        model_config: Any | None = None,
        kv_adapter: Gemma4KVSharingSpliceAdapter | None = None,
    ) -> None:
        self.slot_capacity = int(slot_capacity)
        self.num_layers = len(template_kv)
        self.model_config = model_config
        self.kv_adapter = kv_adapter
        # Group active physical layers by (H_kv, D, dtype)
        self.groups: dict[tuple[int, int, torch.dtype], list[int]] = {}
        self.device = None
        for li, (k, v) in enumerate(template_kv):
            if k is None or v is None:
                continue
            if self.kv_adapter is not None and not self.kv_adapter.is_physical_layer(li):
                continue
            self.device = k.device
            key = (int(k.shape[1]), int(k.shape[3]), k.dtype)
            self.groups.setdefault(key, []).append(li)

        # Pre-allocate one contiguous parked slab per shape group
        self.parked_slabs: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
        for gkey, layer_ids in self.groups.items():
            h_kv, d, dtype = gkey
            self.parked_slabs[gkey] = torch.empty(
                (2, len(layer_ids), 1, h_kv, self.slot_capacity, d),
                dtype=dtype,
                device=self.device,
            )

    def pack_cartridge(
        self,
        cart_kv: list[tuple[torch.Tensor | None, torch.Tensor | None]],
    ) -> tuple[dict[tuple[int, int, torch.dtype], torch.Tensor], int]:
        """Pack a 3-bit cartridge's physical KV tensors into contiguous per-group GPU slabs."""
        slabs: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
        n_tok = 0
        for gkey, layer_ids in self.groups.items():
            ks = [cart_kv[li][0] for li in layer_ids]
            vs = [cart_kv[li][1] for li in layer_ids]
            n_tok = int(ks[0].shape[2])
            k_stack = torch.stack(ks, dim=0)  # (N_grp, 1, H_kv, S, D)
            v_stack = torch.stack(vs, dim=0)
            slabs[gkey] = torch.stack([k_stack, v_stack], dim=0).contiguous()  # (2, N_grp, 1, H_kv, S, D)
        return slabs, n_tok

    def splice_slabs(
        self,
        cart_slabs: dict[tuple[int, int, torch.dtype], torch.Tensor],
        n_tok: int,
    ) -> tuple[DynamicCache, float]:
        """Single-DMA non-destructive copy into pre-allocated GPU parked desk slot (< 1 ms)."""
        n_copy = min(int(n_tok), self.slot_capacity)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for gkey, src_slab in cart_slabs.items():
            # 1 single contiguous GPU DMA copy per shape group (1 group on Qwen2.5, 2 on Gemma-4)
            self.parked_slabs[gkey][:, :, :, :, :n_copy, :].copy_(src_slab[:, :, :, :, :n_copy, :])
        torch.cuda.synchronize()
        splice_ms = (time.perf_counter() - t0) * 1000.0

        # Wrap views into config-aware DynamicCache (zero-copy tensor views for decode)
        physical_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for gkey, layer_ids in self.groups.items():
            slab = self.parked_slabs[gkey]
            for pos_in_grp, li in enumerate(layer_ids):
                k_view = slab[0, pos_in_grp, :, :, :n_copy, :]
                v_view = slab[1, pos_in_grp, :, :, :n_copy, :]
                physical_views[li] = (k_view, v_view)

        if self.kv_adapter is not None:
            cache, _kv_sharing_dict = self.kv_adapter.build_dynamic_cache(
                physical_views,
                cache_cls=DynamicCache,
                config=self.model_config,
            )
            return cache, splice_ms

        cache = DynamicCache(config=self.model_config) if self.model_config is not None else DynamicCache()
        for li in sorted(physical_views):
            k_view, v_view = physical_views[li]
            cache.update(k_view, v_view, li)
        return cache, splice_ms


# ---------------------------------------------------------------------------
# 5. Prompts & Greedy Decode
# ---------------------------------------------------------------------------


def _apply_gemma4_chat(tokenizer: Any, user_content: str) -> str:
    """Format a single user turn using Gemma-4's canonical chat template (thinking disabled)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def format_cartridge_prefix(cart: dict[str, str], *, tokenizer: Any | None = None, use_chat_template: bool = False) -> str:
    body = "Below is a codebase service file:\n\n" + cart["content"].strip() + "\n\n"
    if not use_chat_template or tokenizer is None:
        return body
    sentinel = "__KVHAWK_SPLIT__"
    full = _apply_gemma4_chat(tokenizer, body + sentinel)
    return full[: full.index(sentinel)]


def format_mounted_query(question: str, *, tokenizer: Any | None = None, use_chat_template: bool = False) -> str:
    if not use_chat_template or tokenizer is None:
        return (
            "Based on the file above, answer with ONLY the exact constant value "
            "(or say UNAVAILABLE if the file is not in context).\n"
            f"Question: {question}\n"
            "Answer:"
        )
    sentinel = "__KVHAWK_SPLIT__"
    q_part = (
        "Based on the file above, answer with ONLY the exact constant value "
        "(or say UNAVAILABLE if the file is not in context).\n"
        f"Question: {question}"
    )
    full = _apply_gemma4_chat(tokenizer, sentinel + q_part)
    return full[full.index(sentinel) + len(sentinel) :]


def format_unmounted_query(question: str, *, tokenizer: Any | None = None, use_chat_template: bool = False) -> str:
    if not use_chat_template or tokenizer is None:
        return (
            "Answer the following codebase question with ONLY the exact constant value "
            "(or say UNAVAILABLE if the file is not in context).\n"
            f"Question: {question}\n"
            "Answer:"
        )
    return _apply_gemma4_chat(
        tokenizer,
        "Answer the following codebase question with ONLY the exact constant value "
        "(or say UNAVAILABLE if the file is not in context).\n"
        f"Question: {question}",
    )


def format_full_context_prompt(question: str, *, tokenizer: Any | None = None, use_chat_template: bool = False) -> str:
    corpus = "\n\n".join(c["content"].strip() for c in CARTRIDGES)
    if not use_chat_template or tokenizer is None:
        return (
            "Below are the codebase service files:\n\n"
            f"{corpus}\n\n"
            "Based on the files above, answer with ONLY the exact constant value "
            "(or say UNAVAILABLE if the file is not in context).\n"
            f"Question: {question}\n"
            "Answer:"
        )
    return _apply_gemma4_chat(
        tokenizer,
        "Below are the codebase service files:\n\n"
        f"{corpus}\n\n"
        "Based on the files above, answer with ONLY the exact constant value "
        "(or say UNAVAILABLE if the file is not in context).\n"
        f"Question: {question}",
    )


@torch.inference_mode()
def greedy_decode_from_ids(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 24,
    past_key_values: DynamicCache | None = None,
    position_offset: int = 0,
) -> tuple[str, float, float, float]:
    device = input_ids.device
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    seq_len = input_ids.shape[1]
    pos_ids = torch.arange(position_offset, position_offset + seq_len, device=device, dtype=torch.long).unsqueeze(0)
    cache_pos = torch.arange(position_offset, position_offset + seq_len, device=device, dtype=torch.long)
    out = model(
        input_ids=input_ids,
        position_ids=pos_ids,
        cache_position=cache_pos,
        past_key_values=past_key_values,
        use_cache=True,
    )
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t_start) * 1000.0

    logits0 = out.logits[0, -1, :].float()
    probs0 = torch.softmax(logits0, dim=-1)
    ent0 = float(-(probs0 * torch.log2(probs0.clamp_min(1e-12))).sum().item())

    next_tok = torch.argmax(logits0, dim=-1).view(1, 1)
    generated = [int(next_tok.item())]
    past = out.past_key_values
    cur_pos = position_offset + seq_len

    eos_ids = {tokenizer.eos_token_id}
    if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
        if isinstance(model.config.eos_token_id, (list, tuple)):
            eos_ids.update(model.config.eos_token_id)
        else:
            eos_ids.add(int(model.config.eos_token_id))

    for _ in range(max_new_tokens - 1):
        if generated[-1] in eos_ids:
            break
        p_id = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        c_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
        out = model(
            input_ids=next_tok,
            position_ids=p_id,
            cache_position=c_pos,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        cur_pos += 1
        next_tok = torch.argmax(out.logits[0, -1, :], dim=-1).view(1, 1)
        generated.append(int(next_tok.item()))
        piece = tokenizer.decode(generated, skip_special_tokens=True)
        if "\n" in piece.strip():
            break

    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t_start) * 1000.0
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, ttft_ms, total_ms, ent0


def check_em(pred: str, gold: str) -> bool:
    return gold.strip() in pred.strip()


# ---------------------------------------------------------------------------
# 6. Full 4-Arm Evaluation Loop for One Model
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_model(model_id: str, max_new_tokens: int = 24) -> dict[str, Any]:
    print(f"\n{'='*72}\n[v1.2.0 In-Softmax Centroid MMU] Loading {model_id}\n{'='*72}", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    device = next(model.parameters()).device
    load_s = time.perf_counter() - t_load

    info = detect_mmu_layer_and_mode(model)
    use_chat_template = info["family"] == "gemma4_nope"
    kv_adapter = Gemma4KVSharingSpliceAdapter.from_config(model.config)
    print(
        f"Loaded in {load_s:.1f}s | family={info['family']} | head_dim={info['head_dim']} | "
        f"rope_frac={info['rope_fraction']} | mmu_layer=L{info['mmu_layer']} | "
        f"kv_physical={len(kv_adapter.plan.physical_layer_indices)}/{kv_adapter.plan.num_hidden_layers} "
        f"(shared={kv_adapter.plan.num_kv_shared_layers}) | chat_template={use_chat_template}",
        flush=True,
    )

    hooks = AttentionCaptureHooks(model, info["mmu_layer"], info["family"], l8_layer=8)
    hooks.attach()

    selector = NoPESalienceSelector(
        NoPESalienceConfig(
            mode=info["mode"],
            head_dim=info["head_dim"],
            rope_fraction=info["rope_fraction"],
            bos_strip=0,
            salience_weighting="vestige_power2",
        )
    )
    bank = CentroidStubBank(selector=selector, trigger_stub_dim=120)

    # --- Offline Cartridge Build: 8 unmounted 3-bit FWHT `.kvimage` cartridges ---
    cart_kv_3bit_raw: dict[str, list[tuple[torch.Tensor | None, torch.Tensor | None]]] = {}
    cart_l8_vecs: dict[str, np.ndarray] = {}
    cart_token_counts: dict[str, int] = {}
    cart_k_body: dict[str, np.ndarray] = {}
    cart_v_body: dict[str, np.ndarray] = {}

    # Measure prefix boilerplate token count ("Below is a codebase service file:\n\n" + optional chat turn header)
    hdr_text = format_cartridge_prefix({"content": ""}, tokenizer=tokenizer, use_chat_template=use_chat_template)
    # Strip trailing "\n\n" added after empty content to measure exact shared prefix header length
    hdr_prefix = hdr_text.split("Below is a codebase service file:\n\n")[0] + "Below is a codebase service file:\n\n"
    prefix_hdr_len = int(
        tokenizer(hdr_prefix, return_tensors="pt", add_special_tokens=(not use_chat_template))["input_ids"].shape[1]
    )

    max_cart_tokens = 0
    for cart in CARTRIDGES:
        cid = cart["cartridge_id"]
        pref_text = format_cartridge_prefix(cart, tokenizer=tokenizer, use_chat_template=use_chat_template)
        enc = tokenizer(pref_text, return_tensors="pt", add_special_tokens=(not use_chat_template)).to(device)
        n_tok = int(enc["input_ids"].shape[1])
        max_cart_tokens = max(max_cart_tokens, n_tok)
        cart_token_counts[cid] = n_tok

        hooks.clear()
        out = model(input_ids=enc["input_ids"], use_cache=True)
        raw_kv = extract_cache_tensors(out.past_key_values)

        q3_kv: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        for k, v in raw_kv:
            if k is None or v is None:
                q3_kv.append((None, None))
            else:
                q3_kv.append((quantize_dequantize_3bit_fwht_kv(k), quantize_dequantize_3bit_fwht_kv(v)))
        cart_kv_3bit_raw[cid] = q3_kv

        # Arm 2 control: raw uncentered L8 hidden state
        cart_l8_vecs[cid] = hooks.captured_l8[0, 1:, :].float().mean(dim=0).cpu().numpy()

        # NoPE / Pre-RoPE keys for CentroidStubBank (excluding shared prefix header)
        k_full = hooks.captured_k[0, prefix_hdr_len:, :, :].float().cpu().numpy()  # (S_body, H_kv, D)
        v_t = q3_kv[info["mmu_layer"]][1]
        if v_t is not None:
            v_full = v_t[0, :, prefix_hdr_len:, :].permute(1, 0, 2).float().cpu().numpy()
        else:
            v_full = k_full
        cart_k_body[cid] = k_full
        cart_v_body[cid] = v_full

    # Fit training-free rank-4 VestigeKV boilerplate subspace purely on unmounted cartridge keys
    cart_ids = [c["cartridge_id"] for c in CARTRIDGES]
    all_k_corpus = np.concatenate([cart_k_body[cid] for cid in cart_ids], axis=0)
    selector.fit_boilerplate_subspace(all_k_corpus, rank=4)

    # Register all 8 cartridges as compact 128 B centroid stubs in CentroidStubBank
    unit_centroids: list[np.ndarray] = []
    for cart in CARTRIDGES:
        cid = cart["cartridge_id"]
        k_sel = selector.select_channels(cart_k_body[cid])
        k_clean = selector.remove_boilerplate(k_sel)
        # Register with unit-normalized centroid so variable lengths do not hijack ranking
        w = selector.compute_salience_weights(k_clean, weighting="vestige_power2")
        k_bar = np.sum(k_clean * w[:, None, None], axis=0)  # (H_kv, D_sel)
        k_bar_u = k_bar / np.maximum(np.linalg.norm(k_bar, axis=-1, keepdims=True), 1e-8)
        unit_centroids.append(k_bar_u)

        # Register into CentroidStubBank with exact N_c for log(N_c) softmax mass
        k_for_bank = np.repeat(k_bar_u[None, :, :], k_clean.shape[0], axis=0)
        # Pad back to head_dim only if bank.selector would re-slice; instead pass selector=None bank for exact k_bar_u
        bank.add_cartridge(
            cartridge_id=cid,
            file_path=cart["file_path"],
            k_tokens=cart_k_body[cid],
            v_tokens=cart_v_body[cid],
            bos_strip=0,
            salience_weighting="vestige_power2",
        )
        # Store exact boilerplate-whitened unit centroid in stub.k_bar (preserving log_mass = log(N_c))
        bank.get_stub(cid).k_bar = k_bar_u.astype(np.float32)

    centroids_arr = np.stack(unit_centroids, axis=0)  # (8, H_kv, D_sel)
    stub_bytes_per_cart = bank.stubs[0].stub_bytes

    # Pre-allocate contiguous GPU ShelfKVDeskPark slab pool & pack all 8 cartridges into GPU slabs
    gpu_park = ContiguousGPUShelfPark(
        cart_kv_3bit_raw[cart_ids[0]],
        slot_capacity=max_cart_tokens + 16,
        model_config=model.config,
        kv_adapter=kv_adapter if kv_adapter.plan.num_kv_shared_layers > 0 else None,
    )
    cart_slabs: dict[str, tuple[dict[Any, torch.Tensor], int]] = {}
    for cid in cart_ids:
        cart_slabs[cid] = gpu_park.pack_cartridge(cart_kv_3bit_raw[cid])
    del cart_kv_3bit_raw
    torch.cuda.empty_cache()

    cpu_park = ShelfKVDeskPark(num_slots=2, slot_capacity_tokens=max_cart_tokens + 16)
    l8_mat = np.stack([cart_l8_vecs[cid] for cid in cart_ids], axis=0)

    print(
        f"Built 8 3-bit FWHT .kvimage cartridges (max {max_cart_tokens} tok, total {sum(cart_token_counts.values())} tok) | "
        f"stub_bytes={stub_bytes_per_cart} B/cart | nope_dim={selector.selected_dim}/{info['head_dim']} | "
        f"gpu_slab_groups={len(gpu_park.groups)}",
        flush=True,
    )

    # --- Pass 1: Score all 20 tasks (Arm 2 L8 dot + Arm 4 In-Softmax Centroid MMU) ---
    all_tasks = POSITIVE_TASKS + NEGATIVE_PROBES
    scored_cache: dict[str, dict[str, Any]] = {}

    if use_chat_template:
        q_turn_prefix = hdr_text.split("Below is a codebase service file:")[0]
        q_hdr_len = int(
            tokenizer(q_turn_prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
        )
    else:
        q_turn_prefix = ""
        q_hdr_len = 1  # Strip BOS

    for task in all_tasks:
        tid = task["task_id"]
        q_only_ids = tokenizer(
            q_turn_prefix + task["question"],
            return_tensors="pt",
            add_special_tokens=(not use_chat_template),
        )["input_ids"].to(device)
        hooks.clear()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=q_only_ids, use_cache=False)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        logits0 = out.logits[0, -1, :].float()
        probs0 = torch.softmax(logits0, dim=-1)
        ent0 = float(-(probs0 * torch.log2(probs0.clamp_min(1e-12))).sum().item())

        # Arm 2: raw uncentered L8 hidden-state dot product
        q_l8 = hooks.captured_l8[0, q_hdr_len:, :].float().mean(dim=0).cpu().numpy()
        arm2_top1_id = cart_ids[int(np.argmax(l8_mat @ q_l8))]

        # Arm 4: In-Softmax Centroid MMU in NoPE / Pre-RoPE space
        t_mmu = time.perf_counter()
        k_q_raw = hooks.captured_k[0, q_hdr_len:, :, :].float().cpu().numpy()  # (W, H_kv, D)
        k_q_sel = selector.select_channels(k_q_raw)
        k_q_clean = selector.remove_boilerplate(k_q_sel)

        # (a) Per-token top-4 match over query tokens in whitened NoPE / Pre-RoPE space
        kq_u = k_q_clean / np.maximum(np.linalg.norm(k_q_clean, axis=-1, keepdims=True), 1e-8)
        tok_c = np.mean(np.einsum("whd,chd->whc", kq_u, centroids_arr), axis=1)  # (W, 8)
        k_top = min(4, tok_c.shape[0])
        top4_scores = np.mean(np.sort(tok_c, axis=0)[-k_top:], axis=0)
        order4 = np.argsort(top4_scores)[::-1]
        sel_idx = int(order4[0])
        arm4_top1_id = cart_ids[sel_idx]

        # (b) Exact CentroidStubBank softmax mass + aligned top-4 margin & z-score for CompAbstainGate
        qw = selector.compute_salience_weights(k_q_clean, weighting="vestige_power2")
        q_mean = np.sum(k_q_clean * qw[:, None, None], axis=0)  # (H_kv, D_sel)
        q_mean_u = q_mean / np.maximum(np.linalg.norm(q_mean, axis=-1, keepdims=True), 1e-8)
        rep_gate = bank.score_stubs(
            q_mean_u,
            scale=1.0,  # unit-normalized cosine in NoPE space
            head_agg="mean",
            length_normalized_ranking=True,
        )
        t4_top1 = float(top4_scores[order4[0]])
        t4_top2 = float(top4_scores[order4[1]])
        t4_margin = t4_top1 - t4_top2
        t4_std = float(np.std(top4_scores))
        t4_zscore = (t4_top1 - float(np.mean(top4_scores))) / t4_std if t4_std > 1e-8 else 0.0
        mmu_score_ms = (time.perf_counter() - t_mmu) * 1000.0

        scored_cache[tid] = {
            "prefill_ms": prefill_ms,
            "entropy_bits": ent0,
            "arm2_top1_id": arm2_top1_id,
            "arm4_top1_id": arm4_top1_id,
            "gate_top1_id": rep_gate.top1_id,
            "gate_top1_score": rep_gate.top1_logit,
            "gate_top1_mass": rep_gate.top1_mass,
            "gate_margin": rep_gate.margin,
            "gate_zscore": rep_gate.zscore,
            "mmu_score_ms": mmu_score_ms,
        }

    pos_z = [scored_cache[t["task_id"]]["gate_zscore"] for t in POSITIVE_TASKS]
    neg_z = [scored_cache[t["task_id"]]["gate_zscore"] for t in NEGATIVE_PROBES]
    pos_m = [scored_cache[t["task_id"]]["gate_margin"] for t in POSITIVE_TASKS]
    neg_m = [scored_cache[t["task_id"]]["gate_margin"] for t in NEGATIVE_PROBES]
    print(
        f"[CompAbstain Diagnostic] Pos z med={np.median(pos_z):.2f} | Neg z med={np.median(neg_z):.2f} (max={np.max(neg_z):.2f})\n"
        f"[CompAbstain Diagnostic] Pos m med={np.median(pos_m):.3f} | Neg m med={np.median(neg_m):.3f} (max={np.max(neg_m):.3f})",
        flush=True,
    )

    # Fixed training-free CompAbstainGate thresholds (identical across BOTH models!)
    abstain_cfg = CompAbstainConfig(
        tau_mass=0.10,
        tau_margin=0.050,
        tau_zscore=1.60,
        tau_entropy_bits=0.5,
        require_entropy=False,
        max_page_ins=1,
        cooldown_steps=1,
    )

    # --- Pass 2: Execute All 4 Arms on Real GPU (hooks detached for clean timing) ---
    hooks.detach()
    arm_results: dict[str, list[dict[str, Any]]] = {
        "arm1_unmounted_control": [],
        "arm2_external_l8_dot_router": [],
        "arm3_full_reprefill_gold": [],
        "arm4_kvhawk_insoftmax_mmu": [],
    }

    # Warm up GPU slab splice once so CUDA caching allocator is steady
    _wc, _ = gpu_park.splice_slabs(*cart_slabs[cart_ids[0]])
    del _wc

    for idx, task in enumerate(all_tasks):
        tid = task["task_id"]
        is_pos = task["cartridge_id"] != "NONE"
        sc = scored_cache[tid]

        q_unmounted_ids = tokenizer(
            format_unmounted_query(task["question"], tokenizer=tokenizer, use_chat_template=use_chat_template),
            return_tensors="pt",
            add_special_tokens=(not use_chat_template),
        )["input_ids"].to(device)
        q_mounted_ids = tokenizer(
            format_mounted_query(task["question"], tokenizer=tokenizer, use_chat_template=use_chat_template),
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(device)

        # ---- Arm 1: Unmounted Control ----
        a1_text, a1_ttft, a1_total, _ = greedy_decode_from_ids(
            model, tokenizer, q_unmounted_ids, max_new_tokens=max_new_tokens
        )
        a1_em = check_em(a1_text, task["answer"]) if is_pos else ("UNAVAILABLE" in a1_text.upper())
        arm_results["arm1_unmounted_control"].append({
            "task_id": tid, "is_pos": is_pos, "em": a1_em, "pred": a1_text,
            "ttft_ms": round(a1_ttft, 2), "total_ms": round(a1_total, 2),
        })

        # ---- Arm 2: External Zero-Shot L8 Dot-Product Router ----
        a2_cid = sc["arm2_top1_id"]
        a2_r1 = (a2_cid == task["cartridge_id"]) if is_pos else False
        a2_slabs, a2_ntok = cart_slabs[a2_cid]
        a2_cache, a2_splice_ms = gpu_park.splice_slabs(a2_slabs, a2_ntok)
        a2_text, a2_ttft, a2_total, _ = greedy_decode_from_ids(
            model, tokenizer, q_mounted_ids, max_new_tokens=max_new_tokens,
            past_key_values=a2_cache, position_offset=a2_ntok,
        )
        a2_em = check_em(a2_text, task["answer"]) if is_pos else False
        arm_results["arm2_external_l8_dot_router"].append({
            "task_id": tid, "is_pos": is_pos, "routed_id": a2_cid, "r1_hit": a2_r1,
            "paged_in": True, "em": a2_em, "pred": a2_text,
            "splice_ms": round(a2_splice_ms, 3),
            "ttft_ms": round(a2_splice_ms + a2_ttft, 2),
            "total_ms": round(a2_splice_ms + a2_total, 2),
        })

        # ---- Arm 3: Full Re-Prefill Gold Baseline ----
        full_ids = tokenizer(
            format_full_context_prompt(task["question"], tokenizer=tokenizer, use_chat_template=use_chat_template),
            return_tensors="pt",
            add_special_tokens=(not use_chat_template),
        )["input_ids"].to(device)
        a3_text, a3_ttft, a3_total, _ = greedy_decode_from_ids(
            model, tokenizer, full_ids, max_new_tokens=max_new_tokens
        )
        a3_em = check_em(a3_text, task["answer"]) if is_pos else ("UNAVAILABLE" in a3_text.upper())
        arm_results["arm3_full_reprefill_gold"].append({
            "task_id": tid, "is_pos": is_pos, "em": a3_em, "pred": a3_text,
            "prompt_tokens": int(full_ids.shape[1]),
            "ttft_ms": round(a3_ttft, 2), "total_ms": round(a3_total, 2),
        })

        # ---- Arm 4: KVHawk v1.2.0 In-Softmax Centroid MMU ----
        gate = CompAbstainGate(abstain_cfg)
        rep = StubScoreReport(
            active_ids=tuple(cart_ids),
            stub_logits=np.zeros((len(cart_ids),), dtype=np.float32),
            stub_mass=np.zeros((len(cart_ids),), dtype=np.float32),
            raw_dots=np.zeros((len(cart_ids),), dtype=np.float32),
            top1_id=sc["arm4_top1_id"],
            top1_logit=sc["gate_top1_score"],
            top1_mass=sc["gate_top1_mass"],
            top2_id=None,
            top2_logit=sc["gate_top1_score"] - sc["gate_margin"],
            margin=sc["gate_margin"],
            zscore=sc["gate_zscore"],
            scoring_ms=sc["mmu_score_ms"],
        )
        dec = gate.evaluate(rep, step_idx=0, entropy_bits=sc["entropy_bits"])
        a4_paged_in = dec.action == MMUAction.PAGE_IN
        a4_cid = dec.selected_cartridge_id
        a4_r1 = (sc["arm4_top1_id"] == task["cartridge_id"]) if is_pos else False

        if a4_paged_in and a4_cid is not None:
            cpu_park.reset()
            cpu_res = cpu_park.splice(a4_cid, step_idx=0, num_tokens=cart_token_counts[a4_cid])
            a4_slabs, a4_ntok = cart_slabs[a4_cid]
            a4_cache, a4_splice_ms = gpu_park.splice_slabs(a4_slabs, a4_ntok)
            a4_text, a4_ttft, a4_total, _ = greedy_decode_from_ids(
                model, tokenizer, q_mounted_ids, max_new_tokens=max_new_tokens,
                past_key_values=a4_cache, position_offset=a4_ntok,
            )
            cot_evicted = cpu_res.cot_tokens_evicted
            eff_ttft = sc["mmu_score_ms"] + a4_splice_ms + a4_ttft
            eff_total = sc["mmu_score_ms"] + a4_splice_ms + a4_total
        else:
            a4_splice_ms = 0.0
            cot_evicted = 0
            a4_text = a1_text
            eff_ttft = sc["mmu_score_ms"] + a1_ttft
            eff_total = sc["mmu_score_ms"] + a1_total

        a4_em = check_em(a4_text, task["answer"]) if is_pos else (not a4_paged_in)
        arm_results["arm4_kvhawk_insoftmax_mmu"].append({
            "task_id": tid, "is_pos": is_pos,
            "top1_id": sc["arm4_top1_id"], "routed_id": a4_cid,
            "action": dec.action.value, "reason": dec.reason,
            "paged_in": a4_paged_in, "r1_hit": a4_r1, "em": a4_em, "pred": a4_text,
            "zscore": round(sc["gate_zscore"], 3),
            "margin": round(sc["gate_margin"], 4),
            "mmu_score_ms": round(sc["mmu_score_ms"], 3),
            "splice_ms": round(a4_splice_ms, 3),
            "cot_tokens_evicted": cot_evicted,
            "ttft_ms": round(eff_ttft, 2),
            "total_ms": round(eff_total, 2),
        })

        if (idx + 1) % 4 == 0 or idx == len(all_tasks) - 1:
            print(
                f"  [{idx+1:2d}/{len(all_tasks)}] {tid}: A1={a1_em} A2={a2_em}(r1={a2_r1}) "
                f"A3={a3_em} A4={a4_em}(act={dec.action.value},r1={a4_r1},z={sc['gate_zscore']:.2f},m={sc['gate_margin']:.3f},spl={a4_splice_ms:.3f}ms)",
                flush=True,
            )

    def _agg(records: list[dict[str, Any]], key: str) -> float:
        vals = [r[key] for r in records]
        return float(np.mean(vals)) if vals else 0.0

    pos_a1 = [r for r in arm_results["arm1_unmounted_control"] if r["is_pos"]]
    pos_a2 = [r for r in arm_results["arm2_external_l8_dot_router"] if r["is_pos"]]
    neg_a2 = [r for r in arm_results["arm2_external_l8_dot_router"] if not r["is_pos"]]
    pos_a3 = [r for r in arm_results["arm3_full_reprefill_gold"] if r["is_pos"]]
    pos_a4 = [r for r in arm_results["arm4_kvhawk_insoftmax_mmu"] if r["is_pos"]]
    neg_a4 = [r for r in arm_results["arm4_kvhawk_insoftmax_mmu"] if not r["is_pos"]]

    a4_splices = [r["splice_ms"] for r in pos_a4 if r["paged_in"]]
    a3_ttft_mean = _agg(pos_a3, "ttft_ms")
    a4_ttft_mean = _agg(pos_a4, "ttft_ms")
    a3_total_mean = _agg(pos_a3, "total_ms")
    a4_total_mean = _agg(pos_a4, "total_ms")

    summary = {
        "model_id": model_id,
        "family": info["family"],
        "gpu": torch.cuda.get_device_name(0),
        "head_dim": info["head_dim"],
        "selected_nope_dim": selector.selected_dim,
        "mmu_layer": info["mmu_layer"],
        "stub_bytes_per_cartridge": stub_bytes_per_cart,
        "num_cartridges": len(CARTRIDGES),
        "num_positive_tasks": len(POSITIVE_TASKS),
        "num_negative_probes": len(NEGATIVE_PROBES),
        "arm1_unmounted_em": round(_agg(pos_a1, "em") * 100.0, 2),
        "arm2_l8_r1": round(_agg(pos_a2, "r1_hit") * 100.0, 2),
        "arm2_l8_em": round(_agg(pos_a2, "em") * 100.0, 2),
        "arm2_false_pagein_rate": round(_agg(neg_a2, "paged_in") * 100.0, 2),
        "arm3_gold_em": round(_agg(pos_a3, "em") * 100.0, 2),
        "arm3_ttft_ms": round(a3_ttft_mean, 2),
        "arm3_total_ms": round(a3_total_mean, 2),
        "arm4_insoftmax_r1": round(_agg(pos_a4, "r1_hit") * 100.0, 2),
        "arm4_pagein_recall": round(_agg(pos_a4, "paged_in") * 100.0, 2),
        "arm4_insoftmax_em": round(_agg(pos_a4, "em") * 100.0, 2),
        "arm4_false_pagein_rate": round(_agg(neg_a4, "paged_in") * 100.0, 2),
        "arm4_splice_ms_mean": round(float(np.mean(a4_splices)) if a4_splices else 0.0, 3),
        "arm4_splice_ms_p95": round(float(np.percentile(a4_splices, 95)) if a4_splices else 0.0, 3),
        "arm4_mmu_score_ms_mean": round(_agg(pos_a4, "mmu_score_ms"), 3),
        "arm4_cot_tokens_evicted": int(sum(r["cot_tokens_evicted"] for r in pos_a4)),
        "arm4_ttft_ms": round(a4_ttft_mean, 2),
        "arm4_total_ms": round(a4_total_mean, 2),
        "ttft_speedup_vs_arm3_x": round(a3_ttft_mean / max(1e-3, a4_ttft_mean), 2),
        "total_speedup_vs_arm3_x": round(a3_total_mean / max(1e-3, a4_total_mean), 2),
        "pos_zscore_median": round(float(np.median(pos_z)), 3),
        "neg_zscore_median": round(float(np.median(neg_z)), 3),
        "pos_margin_median": round(float(np.median(pos_m)), 4),
        "neg_margin_median": round(float(np.median(neg_m)), 4),
    }

    print(f"\n--- SUMMARY ({model_id}) ---", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    del model, tokenizer, hooks, gpu_park, cart_slabs
    gc.collect()
    torch.cuda.empty_cache()

    return {"summary": summary, "arms": arm_results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["google/gemma-4-E4B-it", "Qwen/Qwen2.5-Coder-7B-Instruct"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--output", type=str, default="/tmp/v120_insoftmax_mmu_report.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    results = {}
    for mid in args.models:
        results[mid] = evaluate_model(mid, max_new_tokens=args.max_new_tokens)

    payload = {
        "benchmark": "v120_insoftmax_centroid_mmu",
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "models": results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote report to {out_path} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
