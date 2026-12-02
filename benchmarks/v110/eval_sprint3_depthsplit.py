#!/usr/bin/env python3
"""KVHawk v1.1.0 Sprint 3 — Zero-Training CoMem-DepthSplit [j:L] (KVH-232) Live GPU Proof.

Proves Zero-Training partial-depth live-tail seam refresh (`CoMem-DepthSplit [j:L]`)
and Silent 2-Hop Depth-Split over live mid-sentence decode-time retrieval on
`Qwen/Qwen2.5-Coder-7B-Instruct` (28 layers, BF16 weights, 8K mounted 3-bit `.kvimage`
base + 48 unmounted pre-minted 3-bit `.kvimage` module pages).

Sweep: `j in {0 (Sprint 2 baseline), 7, 14, 18, 21}` out of `L = 28` layers.
Workloads:
  1. Exact 16-probe 1-hop multi-hop code-QA benchmark from Sprint 2 (`8 in_repo` + `8 unseen_external`).
  2. 8 true 2-hop multi-file probes (`4 in_repo` + `4 unseen_external`) where the prompt ONLY names
     `file_A.py` (which delegates/imports from `file_B.py` without containing the constant value):
       - Hop 1: `LOCKS-SVD` pages in `file_A.py` -> Depth-Split `[j:28)` integrates `file_A.py`
       - Silent Hop 2 (ZERO extra output tokens!): post-Hop-1 upper-layer residual delta triggers
         `LOCKS-SVD` for `file_B.py` -> pages in `file_B.py` -> Depth-Split `[j:28)` reuses the
         EXACT SAME cached `h_j` (0 lower-layer compute!) -> emits exact 2-hop answer!
  3. Same-silicon Arm B (Full BF16 Re-Prefill) baseline for both 1-hop and 2-hop.
"""
from __future__ import annotations

import argparse
import inspect
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1] if (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists() else Path.cwd()
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

from kvhawk.decode_time_retrieval import (
    DepthSplitCache,
    KVRescueConfig,
    KVRescueGuard,
    LOCKSSVDIndex,
    MidSentencePageInController,
    sha256_text,
)
from eval_decode_time_retrieval import (
    DEFAULT_MODEL_ID,
    DISTRACTOR_PAGES,
    TARGET_PROBES,
    _build_probe_prompt,
    _check_exact_answer,
    _collect_initial_base_corpus,
    _prefill_base_3bit_cache,
)

# ---------------------------------------------------------------------------
# 8 True 2-Hop Multi-File Probes (4 in_repo + 4 unseen_external)
# Prompt ONLY names file_A + wrapper function; NEVER names file_B or its constant!
# ---------------------------------------------------------------------------

TWO_HOP_PROBES: list[dict[str, Any]] = [
    # --- 4 in_repo 2-hop chains ---
    {
        "probe_id": "2hop_inrepo_00",
        "domain": "in_repo",
        "answer": "0x9D4E21C7",
        "question": "In wal_checksum_facade.py, what is the exact hex value returned by get_active_xor_mask()?",
        "file_a": {
            "page_id": "2hop_inrepo_00_a",
            "file_path": "wal_checksum_facade.py",
            "domain": "in_repo",
            "code": '''# FILE: wal_checksum_facade.py
"""Facade delegating WAL checksum mask lookup to wal_crc_table.py."""
from wal_crc_table import CRCTABLE_FINAL_XOR_HEX

def get_active_xor_mask() -> str:
    """Return the active WAL CRC finalization mask defined in wal_crc_table.py."""
    return CRCTABLE_FINAL_XOR_HEX
''',
        },
        "file_b": {
            "page_id": "2hop_inrepo_00_b",
            "file_path": "wal_crc_table.py",
            "domain": "in_repo",
            "code": '''# FILE: wal_crc_table.py
"""CRC32C lookup table constants for WAL checksum verification."""
CRCTABLE_FINAL_XOR_HEX = "0x9D4E21C7"
CRCTABLE_STRIDE_WORDS = 256
''',
        },
    },
    {
        "probe_id": "2hop_inrepo_01",
        "domain": "in_repo",
        "answer": "4192",
        "question": "In kv_slab_router.py, what is the exact integer value returned by max_slab_bytes()?",
        "file_a": {
            "page_id": "2hop_inrepo_01_a",
            "file_path": "kv_slab_router.py",
            "domain": "in_repo",
            "code": '''# FILE: kv_slab_router.py
"""Slab routing shim forwarding capacity limits from slab_geometry_defs.py."""
from slab_geometry_defs import SLAB_HARD_BYTE_LIMIT

def max_slab_bytes() -> int:
    """Return the hard byte limit imported from slab_geometry_defs.py."""
    return SLAB_HARD_BYTE_LIMIT
''',
        },
        "file_b": {
            "page_id": "2hop_inrepo_01_b",
            "file_path": "slab_geometry_defs.py",
            "domain": "in_repo",
            "code": '''# FILE: slab_geometry_defs.py
"""Low-level 3-bit KV slab geometry constants."""
SLAB_HARD_BYTE_LIMIT = 4192
SLAB_HEADER_ALIGNMENT = 64
''',
        },
    },
    {
        "probe_id": "2hop_inrepo_02",
        "domain": "in_repo",
        "answer": "0.00875",
        "question": "In quant_clip_bridge.py, what is the exact value returned by outlier_clip_floor()?",
        "file_a": {
            "page_id": "2hop_inrepo_02_a",
            "file_path": "quant_clip_bridge.py",
            "domain": "in_repo",
            "code": '''# FILE: quant_clip_bridge.py
"""Bridge exposing outlier clipping thresholds from centroid_floor_cfg.py."""
from centroid_floor_cfg import OUTLIER_CLIP_FLOOR_STR

def outlier_clip_floor() -> str:
    """Return the clipping floor configured in centroid_floor_cfg.py."""
    return OUTLIER_CLIP_FLOOR_STR
''',
        },
        "file_b": {
            "page_id": "2hop_inrepo_02_b",
            "file_path": "centroid_floor_cfg.py",
            "domain": "in_repo",
            "code": '''# FILE: centroid_floor_cfg.py
"""Centroid quantization outlier floor parameters."""
OUTLIER_CLIP_FLOOR_STR = "0.00875"
CENTROID_WARMUP_STEPS = 16
''',
        },
    },
    {
        "probe_id": "2hop_inrepo_03",
        "domain": "in_repo",
        "answer": "9216",
        "question": "In nvme_ring_adapter.py, what is the exact integer value returned by ring_doorbell_stride()?",
        "file_a": {
            "page_id": "2hop_inrepo_03_a",
            "file_path": "nvme_ring_adapter.py",
            "domain": "in_repo",
            "code": '''# FILE: nvme_ring_adapter.py
"""NVMe submission queue adapter referencing io_doorbell_spec.py."""
from io_doorbell_spec import DOORBELL_STRIDE_BYTES

def ring_doorbell_stride() -> int:
    """Return the doorbell stride imported from io_doorbell_spec.py."""
    return DOORBELL_STRIDE_BYTES
''',
        },
        "file_b": {
            "page_id": "2hop_inrepo_03_b",
            "file_path": "io_doorbell_spec.py",
            "domain": "in_repo",
            "code": '''# FILE: io_doorbell_spec.py
"""Hardware NVMe doorbell register stride specifications."""
DOORBELL_STRIDE_BYTES = 9216
QUEUE_DEPTH_CAP = 512
''',
        },
    },
    # --- 4 unseen_external 2-hop chains ---
    {
        "probe_id": "2hop_unseen_00",
        "domain": "unseen_external",
        "answer": "6740",
        "question": "In invoice_ledger_shim.py, what is the exact integer value returned by settlement_hold_sec()?",
        "file_a": {
            "page_id": "2hop_unseen_00_a",
            "file_path": "invoice_ledger_shim.py",
            "domain": "unseen_external",
            "code": '''# FILE: invoice_ledger_shim.py
"""Billing ledger shim delegating hold duration to escrow_policy_table.py."""
from escrow_policy_table import ESCROW_SETTLEMENT_HOLD_SEC

def settlement_hold_sec() -> int:
    """Return the escrow hold duration defined in escrow_policy_table.py."""
    return ESCROW_SETTLEMENT_HOLD_SEC
''',
        },
        "file_b": {
            "page_id": "2hop_unseen_00_b",
            "file_path": "escrow_policy_table.py",
            "domain": "unseen_external",
            "code": '''# FILE: escrow_policy_table.py
"""SaaS escrow settlement hold policy constants."""
ESCROW_SETTLEMENT_HOLD_SEC = 6740
ESCROW_RETRY_CAP = 5
''',
        },
    },
    {
        "probe_id": "2hop_unseen_01",
        "domain": "unseen_external",
        "answer": "742",
        "question": "In thruster_valve_proxy.py, what is the exact integer value returned by purge_pulse_ms()?",
        "file_a": {
            "page_id": "2hop_unseen_01_a",
            "file_path": "thruster_valve_proxy.py",
            "domain": "unseen_external",
            "code": '''# FILE: thruster_valve_proxy.py
"""Orbital RCS thruster valve proxy reading pulse widths from propellant_limits.py."""
from propellant_limits import RCS_PURGE_PULSE_MS

def purge_pulse_ms() -> int:
    """Return the minimum purge pulse width defined in propellant_limits.py."""
    return RCS_PURGE_PULSE_MS
''',
        },
        "file_b": {
            "page_id": "2hop_unseen_01_b",
            "file_path": "propellant_limits.py",
            "domain": "unseen_external",
            "code": '''# FILE: propellant_limits.py
"""Reaction control system propellant valve timing limits."""
RCS_PURGE_PULSE_MS = 742
MANIFOLD_MAX_BAR = 24
''',
        },
    },
    {
        "probe_id": "2hop_unseen_02",
        "domain": "unseen_external",
        "answer": "0x5E8B4419",
        "question": "In fastq_index_bridge.py, what is the exact hex value returned by primer_hash_seed()?",
        "file_a": {
            "page_id": "2hop_unseen_02_a",
            "file_path": "fastq_index_bridge.py",
            "domain": "unseen_external",
            "code": '''# FILE: fastq_index_bridge.py
"""Genomics FASTQ index bridge importing hash seeds from primer_salt_registry.py."""
from primer_salt_registry import PRIMER_HASH_SEED_HEX

def primer_hash_seed() -> str:
    """Return the primer hash seed defined in primer_salt_registry.py."""
    return PRIMER_HASH_SEED_HEX
''',
        },
        "file_b": {
            "page_id": "2hop_unseen_02_b",
            "file_path": "primer_salt_registry.py",
            "domain": "unseen_external",
            "code": '''# FILE: primer_salt_registry.py
"""Registry of deterministic primer hashing salts for genomics pipelines."""
PRIMER_HASH_SEED_HEX = "0x5E8B4419"
PRIMER_MIN_BP = 18
''',
        },
    },
    {
        "probe_id": "2hop_unseen_03",
        "domain": "unseen_external",
        "answer": "1385",
        "question": "In lidar_frame_gate.py, what is the exact integer value returned by scan_skew_budget_us()?",
        "file_a": {
            "page_id": "2hop_unseen_03_a",
            "file_path": "lidar_frame_gate.py",
            "domain": "unseen_external",
            "code": '''# FILE: lidar_frame_gate.py
"""Autonomous perception LiDAR frame gate referencing sensor_skew_bounds.py."""
from sensor_skew_bounds import LIDAR_SCAN_SKEW_US

def scan_skew_budget_us() -> int:
    """Return the max allowed scan skew defined in sensor_skew_bounds.py."""
    return LIDAR_SCAN_SKEW_US
''',
        },
        "file_b": {
            "page_id": "2hop_unseen_03_b",
            "file_path": "sensor_skew_bounds.py",
            "domain": "unseen_external",
            "code": '''# FILE: sensor_skew_bounds.py
"""Multi-sensor LiDAR/IMU timestamp skew boundary constants."""
LIDAR_SCAN_SKEW_US = 1385
IMU_SYNC_HZ = 400
''',
        },
    },
]


def _build_2hop_prompt(tokenizer: Any, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise code inspection assistant. "
                "Always begin your answer with 'From <filename>, the exact value returned by <function_name>() is ' "
                "followed by the exact constant value from the mounted code."
            ),
        },
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# Pre-Minted Dual-Probe-Layer 3-Bit `.kvimage` Page (Hop-1 Layer + Hop-2 Layer)
# ---------------------------------------------------------------------------


@dataclass
class DualProbeKVImagePage:
    page_id: str
    file_path: str
    domain: str
    num_tokens_raw: int
    bos_strip: int
    num_tokens_effective: int
    layers_3bit: dict[int, dict[str, Any]]
    probe_vectors_hop1: np.ndarray  # [L_eff, d_model] at hop1_probe_layer (e.g. 14)
    probe_vectors_hop2: np.ndarray  # [L_eff, d_model] at hop2_probe_layer (e.g. 24)


def _pre_mint_dual_probe_page(
    model: Any,
    tokenizer: Any,
    page: dict[str, str],
    codec: Any,
    k_biases: list[Any],
    v_biases: list[Any],
    *,
    hop1_probe_layer: int = 14,
    hop2_probe_layer: int = 24,
    bos_strip: int = 1,
) -> DualProbeKVImagePage:
    import torch
    from kvhawk.dual_kv_paging import _get_decoder_layers
    from kvhawk.triton_dual_kv_attn import encode_dual_kv_u32_planes_torch

    device = next(model.parameters()).device
    raw_ids = tokenizer.encode(page["code"], add_special_tokens=False)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    token_ids = [int(bos_id)] + list(raw_ids) if bos_strip > 0 else list(raw_ids)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

    layers = _get_decoder_layers(model)
    captured: dict[int, dict[str, Any]] = {}
    h1_holder: list[np.ndarray] = []
    h2_holder: list[np.ndarray] = []
    originals: list[tuple[Any, Any]] = []

    def _make_pre_hook(holder: list[np.ndarray]):
        def _hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = args[0] if args else kwargs["hidden_states"]
            hs_eff = hs[0, bos_strip:, :].float().detach().cpu().numpy()
            holder.append(hs_eff.astype(np.float32, copy=False))
        return _hook

    h1_handle = layers[hop1_probe_layer].register_forward_pre_hook(_make_pre_hook(h1_holder), with_kwargs=True)
    h2_handle = layers[hop2_probe_layer].register_forward_pre_hook(_make_pre_hook(h2_holder), with_kwargs=True)

    for li, layer in enumerate(layers):
        attn = layer.self_attn
        orig_fwd = attn.forward
        originals.append((attn, orig_fwd))

        def _make_capture(mod: Any, layer_idx: int, fallback: Any):
            def _cap_forward(
                hidden_states: Any,
                position_embeddings: Any = None,
                attention_mask: Any = None,
                past_key_values: Any = None,
                **kwargs: Any,
            ):
                input_shape = hidden_states.shape[:-1]
                head_dim = int(mod.head_dim)
                hidden_shape = (*input_shape, -1, head_dim)
                k_pre = mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                v_raw = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                if getattr(mod, "k_norm", None) is not None:
                    k_pre = mod.k_norm(k_pre)

                k_eff = k_pre[:, :, bos_strip:, :].float()
                v_eff = v_raw[:, :, bos_strip:, :].float()
                kb = k_biases[layer_idx]
                vb = v_biases[layer_idx]
                if kb is not None:
                    k_eff = k_eff - kb.view(1, -1, 1, head_dim).float()
                if vb is not None:
                    v_eff = v_eff - vb.view(1, -1, 1, head_dim).float()

                kp_pre, kn_pre = encode_dual_kv_u32_planes_torch(k_eff, codec, layer_idx=layer_idx, kind="k")
                vp, vn = encode_dual_kv_u32_planes_torch(v_eff, codec, layer_idx=layer_idx, kind="v")
                captured[layer_idx] = {
                    "kp_pre": kp_pre.contiguous(),
                    "kn_pre": kn_pre.unsqueeze(-1).contiguous(),
                    "vp": vp.contiguous(),
                    "vn": vn.unsqueeze(-1).contiguous(),
                }
                return fallback(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=None,
                    **kwargs,
                )

            return _cap_forward

        attn.forward = _make_capture(attn, li, orig_fwd)

    try:
        with torch.inference_mode():
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        h1_handle.remove()
        h2_handle.remove()
        for attn, orig_fwd in originals:
            attn.forward = orig_fwd

    n_raw = len(token_ids)
    return DualProbeKVImagePage(
        page_id=page["page_id"],
        file_path=page["file_path"],
        domain=page["domain"],
        num_tokens_raw=n_raw,
        bos_strip=bos_strip,
        num_tokens_effective=n_raw - bos_strip,
        layers_3bit=captured,
        probe_vectors_hop1=h1_holder[0],
        probe_vectors_hop2=h2_holder[0],
    )


def _page_in_depthsplit_virtual_rope(
    page: DualProbeKVImagePage,
    virtual_pos_start: int,
    codec: Any,
    inv_freq: Any,
    attention_scaling: float,
    *,
    start_layer: int = 0,
) -> tuple[dict[int, dict[str, Any]], float]:
    """Mount ONLY upper layers `[start_layer : L)` of a 3-bit `.kvimage` page!

    - Lower layers `[0 : start_layer)` are skipped completely (0 ms compute!).
    - Upper layers `[start_layer : L)`: unpack Pre-RoPE 3-bit K -> apply virtual offset RoPE
      -> repack 3-bit uint32; V is zero-compute pointer mount!
    """
    import torch
    from kvhawk.triton_dual_kv_attn import (
        _apply_rope_neox,
        compute_rope_cos_sin_from_inv_freq,
        decode_dual_kv_u32_planes_torch,
        encode_dual_kv_u32_planes_torch,
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    n_eff = page.num_tokens_effective
    device = page.layers_3bit[0]["kp_pre"].device
    pos_ids = torch.arange(virtual_pos_start, virtual_pos_start + n_eff, device=device, dtype=torch.long)
    cos, sin = compute_rope_cos_sin_from_inv_freq(
        pos_ids, inv_freq, attention_scaling=attention_scaling, dtype=torch.float32
    )

    mounted_layers: dict[int, dict[str, Any]] = {}
    with torch.inference_mode():
        for li, blk in page.layers_3bit.items():
            if li < start_layer:
                continue
            k_pre_f32 = decode_dual_kv_u32_planes_torch(
                blk["kp_pre"], blk["kn_pre"].squeeze(-1), codec, layer_idx=li, kind="k"
            )
            k_roped = _apply_rope_neox(k_pre_f32, cos, sin)
            kp_roped, kn_roped = encode_dual_kv_u32_planes_torch(k_roped, codec, layer_idx=li, kind="k")
            mounted_layers[li] = {
                "ki": kp_roped.contiguous(),
                "kn": kn_roped.unsqueeze(-1).contiguous(),
                "vi": blk["vp"],
                "vn": blk["vn"],
            }

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return mounted_layers, elapsed_ms


# ---------------------------------------------------------------------------
# Depth-Split Dynamic 3-Bit Attention Context (Captures h_j + Hop1 + Hop2 Probes)
# ---------------------------------------------------------------------------


class DepthSplitRetrievalContext:
    """Extends Sprint 2 `DynamicDecodeRetrievalContext` with:
      1. Partial-layer Pool-2 mounting (`pb["layers"].get(layer_idx)` skips layers `< j`).
      2. Zero-overhead capture of `h_j` (on GPU, BF16, zero host copy!) into `DepthSplitCache`.
      3. Capture of `hop1_probe_layer` (14) and `hop2_probe_layer` (24) residual streams for
         Hop 1 and Silent Hop 2 `LOCKS-SVD` retrieval.
    """

    def __init__(
        self,
        model: Any,
        cache: Any,
        *,
        hop1_probe_layer: int = 14,
        hop2_probe_layer: int = 24,
    ) -> None:
        self.model = model
        self.cache = cache
        self.hop1_probe_layer = int(hop1_probe_layer)
        self.hop2_probe_layer = int(hop2_probe_layer)
        self.paged_blocks: list[dict[str, Any]] = []
        self.hop1_history: list[np.ndarray] = []
        self.hop2_last_tensor: np.ndarray | None = None
        self.hop2_pre_history: list[np.ndarray] = []
        self.capture_hop1: bool = True
        self.capture_hop2_pre: bool = True
        self.depth_split_cache: DepthSplitCache | None = None
        self.record_h_j: bool = False
        self._originals: list[tuple[Any, Any]] = []
        self._handles: list[Any] = []
        self._hj_handle: Any = None
        self._pkv_kw: str = "past_key_values"

    def set_split_cache(self, ds_cache: DepthSplitCache | None) -> None:
        from kvhawk.dual_kv_paging import _get_decoder_layers

        if self._hj_handle is not None:
            self._hj_handle.remove()
            self._hj_handle = None
        self.depth_split_cache = ds_cache
        if ds_cache is not None and ds_cache.split_layer > 0:
            layers = _get_decoder_layers(self.model)

            def _hj_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                if self.record_h_j and self.depth_split_cache is not None and self.cache.ingest_mode != "3bit":
                    hs = args[0] if args else kwargs["hidden_states"]
                    self.depth_split_cache.append_hidden(hs.detach().clone(), n_tokens=int(hs.shape[1]))

            self._hj_handle = layers[ds_cache.split_layer].register_forward_pre_hook(
                _hj_pre_hook, with_kwargs=True
            )

    def clear_request_state(self) -> None:
        self.paged_blocks.clear()
        self.hop1_history.clear()
        self.hop2_pre_history.clear()
        self.hop2_last_tensor = None
        if self.depth_split_cache is not None:
            self.depth_split_cache.reset()

    def mount_paged_block(self, mounted_layers: dict[int, dict[str, Any]], pos_offset: int, n_tokens: int) -> None:
        self.paged_blocks.append(
            {
                "layers": mounted_layers,
                "pos_offset": int(pos_offset),
                "n_tokens": int(n_tokens),
            }
        )

    def get_hop1_query_window(self, last_n: int = 36) -> np.ndarray:
        if not self.hop1_history:
            raise RuntimeError("No Hop-1 probe vectors captured")
        stacked = np.vstack(self.hop1_history)
        return stacked[-last_n:].astype(np.float32, copy=False)

    def get_hop2_pre_window(self) -> np.ndarray:
        if not self.hop2_pre_history:
            raise RuntimeError("No Hop-2 pre-hop vectors captured")
        return np.vstack(self.hop2_pre_history).astype(np.float32, copy=False)

    def run_layers_slice(
        self,
        hidden_states: Any,
        start_layer: int,
        end_layer: int,
        position_ids: Any,
    ) -> Any:
        """Directly execute decoder layers `[start_layer : end_layer)` over `hidden_states`."""
        from kvhawk.dual_kv_paging import _get_decoder_layers, _get_rotary_emb

        layers = _get_decoder_layers(self.model)
        rotary_emb = _get_rotary_emb(self.model)
        position_embeddings = rotary_emb(hidden_states, position_ids)
        cache_position = position_ids[0]
        h = hidden_states
        for li in range(start_layer, end_layer):
            kwargs: dict[str, Any] = {
                "attention_mask": None,
                "position_ids": position_ids,
                self._pkv_kw: self.cache,
                "use_cache": True,
                "cache_position": cache_position,
                "position_embeddings": position_embeddings,
            }
            out = layers[li](h, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
        return h

    def __enter__(self) -> DepthSplitRetrievalContext:
        import torch
        from kvhawk.dual_kv_paging import _get_decoder_layers
        from kvhawk.triton_dual_kv_attn import (
            _apply_rope_neox,
            _bf16_live_attention_lse,
            dual_kv_3bit_parallel_broadcast_decode,
            dual_kv_decode_u32_triton,
            dual_kv_prefill_chunked_3bit_lse,
            merge_two_pool_lse,
        )

        stream_zeros_cache: dict[int, Any] = {}

        def _get_zero_stream_ids(n_tok: int, dev: Any) -> Any:
            t = stream_zeros_cache.get(n_tok)
            if t is None:
                t = torch.zeros((n_tok,), dtype=torch.int32, device=dev)
                stream_zeros_cache[n_tok] = t
            return t

        layers = _get_decoder_layers(self.model)
        sig = inspect.signature(layers[0].forward)
        self._pkv_kw = "past_key_values" if "past_key_values" in sig.parameters else "past_key_value"

        cache = self.cache
        ctx = self

        def _combine_lse(lse_a: Any, lse_b: Any) -> Any:
            m = torch.maximum(lse_a, lse_b)
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            return m_safe + torch.log(
                (
                    torch.where(torch.isfinite(lse_a), torch.exp(lse_a - m_safe), torch.zeros_like(m_safe))
                    + torch.where(torch.isfinite(lse_b), torch.exp(lse_b - m_safe), torch.zeros_like(m_safe))
                ).clamp(min=1e-12)
            )

        def _hop1_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if ctx.capture_hop1 and cache.ingest_mode != "3bit":
                hs = args[0] if args else kwargs["hidden_states"]
                ctx.hop1_history.append(hs[0].float().detach().cpu().numpy().astype(np.float32, copy=False))

        def _hop2_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if cache.ingest_mode != "3bit":
                hs = args[0] if args else kwargs["hidden_states"]
                arr = hs[0].float().detach().cpu().numpy().astype(np.float32, copy=False)
                ctx.hop2_last_tensor = arr
                if ctx.capture_hop2_pre:
                    ctx.hop2_pre_history.append(arr)

        self._handles.append(layers[self.hop1_probe_layer].register_forward_pre_hook(_hop1_pre_hook, with_kwargs=True))
        self._handles.append(layers[self.hop2_probe_layer].register_forward_pre_hook(_hop2_pre_hook, with_kwargs=True))

        for li, layer in enumerate(layers):
            attn = layer.self_attn
            orig_fwd = attn.forward
            self._originals.append((attn, orig_fwd))

            def _make_patched(mod: Any, layer_idx: int, fallback: Any):
                def _patched_forward(
                    hidden_states: Any,
                    position_embeddings: Any = None,
                    attention_mask: Any = None,
                    past_key_values: Any = None,
                    past_key_value: Any = None,
                    **kwargs: Any,
                ) -> tuple[Any, Any]:
                    pkv = past_key_values if past_key_values is not None else past_key_value
                    if pkv is not cache:
                        return fallback(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            **kwargs,
                        )

                    input_shape = hidden_states.shape[:-1]
                    _, seq_len = int(input_shape[0]), int(input_shape[1])
                    head_dim = int(mod.head_dim)
                    hidden_shape = (*input_shape, -1, head_dim)

                    q = mod.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    k_pre = mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    v = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    if getattr(mod, "q_norm", None) is not None:
                        q = mod.q_norm(q)
                    if getattr(mod, "k_norm", None) is not None:
                        k_pre = mod.k_norm(k_pre)

                    cos, sin = position_embeddings
                    if cos.ndim == 3:
                        cos = cos.unsqueeze(1)
                        sin = sin.unsqueeze(1)
                    q = _apply_rope_neox(q, cos, sin)
                    k = _apply_rope_neox(k_pre, cos, sin)
                    scale = float(getattr(mod, "scaling", head_dim ** -0.5))

                    # Pool 3: BF16 live tail
                    lk, lv = cache.append_bf16_live(layer_idx, k, v)
                    o_merged, lse_merged = _bf16_live_attention_lse(
                        q, lk, lv, scale=scale, causal_from_end=(seq_len > 1)
                    )

                    # Pool 1: Mounted 8K 3-bit base
                    views3 = cache.get_3bit_views(layer_idx)
                    if views3 is not None:
                        ki, kn, vi, vn = views3
                        if seq_len == 1:
                            o_3b, lse_3b = dual_kv_decode_u32_triton(
                                q, ki, kn, vi, vn,
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=cache.pos_offset,
                                attention_scaling=cache.attention_scaling,
                                num_splits=cache.num_splits,
                                block_n=cache.block_n,
                                use_bf16_dot=cache.use_bf16_dot,
                                return_lse=True,
                            )
                        else:
                            n_base_tok = int(ki.shape[4])
                            q_b = q[0].permute(1, 0, 2).unsqueeze(2).contiguous()
                            o_b, lse_b = dual_kv_3bit_parallel_broadcast_decode(
                                q_b, ki, kn, vi, vn,
                                _get_zero_stream_ids(n_base_tok, q.device),
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=cache.pos_offset,
                                attention_scaling=cache.attention_scaling,
                                block_m=64,
                                block_n=64,
                                num_stages=1,
                                return_lse=True,
                            )
                            o_3b = o_b.squeeze(2).permute(1, 0, 2).unsqueeze(0)
                            lse_3b = lse_b.squeeze(2).permute(1, 0).unsqueeze(0)
                        o_merged = merge_two_pool_lse(o_merged, lse_merged, o_3b, lse_3b, torch.float32)
                        lse_merged = _combine_lse(lse_merged, lse_3b)

                    # Pool 2: Dynamically paged-in 3-bit `.kvimage` block(s) (active on [j : L))
                    for pb in ctx.paged_blocks:
                        bl = pb["layers"].get(layer_idx)
                        if bl is None:
                            continue
                        p_off = pb["pos_offset"]
                        if seq_len == 1:
                            o_pb, lse_pb = dual_kv_decode_u32_triton(
                                q, bl["ki"], bl["kn"], bl["vi"], bl["vn"],
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=p_off,
                                attention_scaling=cache.attention_scaling,
                                num_splits=1,
                                block_n=cache.block_n,
                                use_bf16_dot=cache.use_bf16_dot,
                                return_lse=True,
                            )
                        else:
                            o_pb, lse_pb = dual_kv_prefill_chunked_3bit_lse(
                                q, bl["ki"], bl["kn"], bl["vi"], bl["vn"],
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=p_off,
                                attention_scaling=cache.attention_scaling,
                            )
                        o_merged = merge_two_pool_lse(o_merged, lse_merged, o_pb, lse_pb, torch.float32)
                        lse_merged = _combine_lse(lse_merged, lse_pb)

                    attn_out = o_merged.to(q.dtype).transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_out = mod.o_proj(attn_out)
                    return attn_out, None

                return _patched_forward

            attn.forward = _make_patched(attn, li, orig_fwd)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._hj_handle is not None:
            self._hj_handle.remove()
            self._hj_handle = None
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for attn, orig_fwd in self._originals:
            attn.forward = orig_fwd
        self._originals.clear()


# ---------------------------------------------------------------------------
# Depth-Split Seam Refresh Helper (`j = 0` or `j > 0`, 1-Hop & Silent 2-Hop)
# ---------------------------------------------------------------------------


def _execute_depthsplit_seam_refresh(
    model: Any,
    ctx: DepthSplitRetrievalContext,
    cache: Any,
    base_snap: Any,
    ds_cache: DepthSplitCache,
    tail_ids: list[int],
    p_start: int,
    num_layers: int,
    device: Any,
) -> tuple[np.ndarray, float]:
    """Execute `CoMem-DepthSplit [j : L)` seam refresh on `tail_ids`.

    - `j == 0`: Full `[0 : L)` seam refresh (Sprint 2 baseline).
    - `j > 0`:
        1. If `delta_tokens = len(tail_ids) - ds_cache.cached_tokens > 0` (Hop 1 trigger token):
           run ONLY `[0 : j)` on the 1-token delta (`< 0.5 ms`) to update lower-layer live KV
           and append `h_j` to `ds_cache`.
        2. On Silent Hop 2: `delta_tokens == 0`, so `[0 : j)` executes ZERO times!
        3. Reset ONLY upper layers `[j : L)` live-tail length back to `base_snap`.
        4. Run ONLY upper layers `[j : L)` + `norm` + last-token `lm_head` on cached `h_j`!
    """
    import torch

    j = ds_cache.split_layer
    n_tail = len(tail_ids)
    pos_tail = torch.arange(p_start, p_start + n_tail, device=device, dtype=torch.long).unsqueeze(0)

    # Disable Hop-1/h_j recording during seam refresh (h_j is updated explicitly below if needed)
    prev_h1 = ctx.capture_hop1
    prev_h2_pre = ctx.capture_hop2_pre
    prev_hj = ctx.record_h_j
    ctx.capture_hop1 = False
    ctx.capture_hop2_pre = False
    ctx.record_h_j = False

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if j == 0:
        cache.restore_live_state(base_snap)
        tail_t = torch.tensor([tail_ids], dtype=torch.long, device=device)
        h = model.model.embed_tokens(tail_t)
        h = ctx.run_layers_slice(h, 0, num_layers, pos_tail)
    else:
        delta = n_tail - ds_cache.cached_tokens
        if delta > 0:
            delta_ids = tail_ids[-delta:]
            delta_t = torch.tensor([delta_ids], dtype=torch.long, device=device)
            pos_delta = torch.arange(
                p_start + ds_cache.cached_tokens,
                p_start + n_tail,
                device=device,
                dtype=torch.long,
            ).unsqueeze(0)
            h_delta = model.model.embed_tokens(delta_t)
            h_delta = ctx.run_layers_slice(h_delta, 0, j, pos_delta)
            ds_cache.append_hidden(h_delta, n_tokens=delta)

        # Reset ONLY upper layers [j : L) live-tail length; lower layers [0 : j) stay intact!
        for li in range(j, num_layers):
            cache.bf16_live_len[li] = base_snap.bf16_live_len[li]

        h_j = ds_cache.get_concatenated(cat_fn=lambda xs: torch.cat(xs, dim=1))
        h = ctx.run_layers_slice(h_j, j, num_layers, pos_tail)

    h_norm = model.model.norm(h[:, -1:, :])
    logits = model.lm_head(h_norm)
    torch.cuda.synchronize()
    seam_ms = (time.perf_counter() - t0) * 1000.0

    ctx.capture_hop1 = prev_h1
    ctx.capture_hop2_pre = prev_h2_pre
    ctx.record_h_j = prev_hj

    logits_np = logits[0, -1, :].float().detach().cpu().numpy()
    return logits_np, seam_ms


# ---------------------------------------------------------------------------
# 1-Hop & Silent 2-Hop Evaluation Runners for a Given Split Layer `j`
# ---------------------------------------------------------------------------


def _run_1hop_probe_depthsplit(
    model: Any,
    tokenizer: Any,
    ctx: DepthSplitRetrievalContext,
    cache: Any,
    base_snap: Any,
    probe: dict[str, str],
    locks_index_hop1: LOCKSSVDIndex,
    minted_pages: dict[str, DualProbeKVImagePage],
    in_repo_mean_hop1: np.ndarray,
    codec: Any,
    inv_freq: Any,
    attn_scaling: float,
    *,
    split_layer: int,
    num_layers: int,
    n_base: int,
    virtual_window: int,
    max_new_tokens: int,
    mount_all_layers: bool,
    device: Any,
) -> dict[str, Any]:
    import torch

    eos_id = tokenizer.eos_token_id
    prompt_str = _build_probe_prompt(tokenizer, probe["question"])
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    n_prompt = len(prompt_ids)

    ds_cache = DepthSplitCache(split_layer=split_layer, num_layers=num_layers)
    ctx.set_split_cache(ds_cache)
    cache.restore_live_state(base_snap)
    ctx.clear_request_state()
    ctx.capture_hop1 = True
    ctx.capture_hop2_pre = False
    ctx.record_h_j = True

    guard = KVRescueGuard(
        KVRescueConfig(
            tau_entropy_bits=1.8,
            tau_lz_ratio=0.44,
            max_page_ins=1,
            cooldown_tokens=8,
            min_tokens_before_page_in=2,
            enable_semantic_cues=True,
        )
    )
    ctrl = MidSentencePageInController(locks_index_hop1, guard, top_k_pages=1)

    p_start = n_base + virtual_window
    pos_p = torch.arange(p_start, p_start + n_prompt, device=device, dtype=torch.long).unsqueeze(0)
    out = model(input_ids=prompt_t, position_ids=pos_p, cache_position=pos_p[0], past_key_values=cache, use_cache=True)
    logits_np = out.logits[0, -1, :].float().detach().cpu().numpy()
    next_tok = int(np.argmax(logits_np))

    gen_ids: list[int] = []
    cur_pos = p_start + n_prompt
    scoring_ms = 0.0
    page_in_ms = 0.0
    seam_refresh_ms = 0.0
    triggered = False
    trigger_step = -1
    trigger_reason = "none"
    mounted_files: list[str] = []
    loop_breaks = 0

    for step in range(max_new_tokens):
        tok_text = tokenizer.decode([next_tok], skip_special_tokens=False)
        dec = guard.step(next_tok, tok_text, logits=logits_np)
        if dec.trigger_loop_break:
            loop_breaks += 1
            break

        gen_ids.append(next_tok)
        if next_tok == eos_id:
            break

        # Advance normal 1-token decode FIRST so `next_tok` is already in `h_j` and `[0:j)` live KV!
        # This guarantees `delta_tokens_for_lower == 0` when Depth-Split seam refresh fires!
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        out = model(input_ids=tok_t, position_ids=pos_t, cache_position=pos_t[0], past_key_values=cache, use_cache=True)
        logits_np = out.logits[0, -1, :].float().detach().cpu().numpy()
        next_tok = int(np.argmax(logits_np))
        cur_pos += 1

        if dec.trigger_page_in and not triggered:
            q_vec = ctx.get_hop1_query_window(last_n=36) - in_repo_mean_hop1.reshape(1, -1)
            ev = ctrl.plan_page_in(q_vec, current_virtual_pos=p_start, step_idx=step, trigger_reason=dec.reason)
            if ev is not None:
                scoring_ms = ev.scoring_ms
                total_page_toks = sum(minted_pages[pid].num_tokens_effective for pid in ev.page_ids)
                vpos = max(n_base, p_start - total_page_toks)
                t_pi_total = 0.0
                mount_start_layer = 0 if mount_all_layers else split_layer
                for pid in ev.page_ids:
                    mp = minted_pages[pid]
                    mounted_layers, pi_ms = _page_in_depthsplit_virtual_rope(
                        mp, vpos, codec, inv_freq, attn_scaling, start_layer=mount_start_layer
                    )
                    ctx.mount_paged_block(mounted_layers, pos_offset=vpos, n_tokens=mp.num_tokens_effective)
                    vpos += mp.num_tokens_effective
                    t_pi_total += pi_ms
                page_in_ms = t_pi_total

                tail_ids = prompt_ids + gen_ids
                plan1 = ds_cache.plan_seam_refresh(
                    live_tail_tokens=len(tail_ids),
                    page_ids=ev.page_ids,
                    virtual_pos_start=max(n_base, p_start - total_page_toks),
                    split_page_in=not mount_all_layers,
                )
                assert plan1.delta_tokens_for_lower == 0
                logits_np, seam_refresh_ms = _execute_depthsplit_seam_refresh(
                    model, ctx, cache, base_snap, ds_cache, tail_ids, p_start, num_layers, device
                )
                next_tok = int(np.argmax(logits_np))
                cur_pos = p_start + len(tail_ids)
                ctx.record_h_j = False
                triggered = True
                trigger_step = step
                trigger_reason = dec.reason
                mounted_files = list(ev.file_paths)

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    ok = _check_exact_answer(text, probe["answer"])
    return {
        "page_id": probe["page_id"],
        "file_path": probe["file_path"],
        "domain": probe["domain"],
        "correct": ok,
        "triggered": triggered,
        "trigger_step": trigger_step,
        "trigger_reason": trigger_reason,
        "mounted_files": mounted_files,
        "target_hit": probe["file_path"] in mounted_files,
        "scoring_ms": round(scoring_ms, 4),
        "page_in_ms": round(page_in_ms, 2),
        "seam_refresh_ms": round(seam_refresh_ms, 2),
        "total_stall_ms": round(scoring_ms + page_in_ms + seam_refresh_ms, 2),
        "loop_breaks": loop_breaks,
        "output": text[:160],
    }


def _run_2hop_probe_silent_depthsplit(
    model: Any,
    tokenizer: Any,
    ctx: DepthSplitRetrievalContext,
    cache: Any,
    base_snap: Any,
    probe: dict[str, Any],
    locks_index_hop1: LOCKSSVDIndex,
    locks_index_hop2: LOCKSSVDIndex,
    minted_pages: dict[str, DualProbeKVImagePage],
    in_repo_mean_hop1: np.ndarray,
    in_repo_mean_hop2: np.ndarray,
    codec: Any,
    inv_freq: Any,
    attn_scaling: float,
    *,
    split_layer: int,
    num_layers: int,
    n_base: int,
    virtual_window: int,
    max_new_tokens: int,
    mount_all_layers: bool,
    device: Any,
) -> dict[str, Any]:
    """Run Silent 2-Hop Depth-Split:
      - Hop 1 triggers mid-sentence -> mounts `file_A.py` -> runs `[j:L)` seam refresh.
      - IMMEDIATELY after Hop 1's `[j:L)` pass (ZERO extra output tokens!), extracts the
        pure upper-layer residual delta at `hop2_probe_layer` (`>= j`), scores `locks_index_hop2`
        (excluding `file_A.py`), mounts `file_B.py`, and runs `[j:L)` seam refresh reusing
        the EXACT SAME cached `h_j` (ZERO lower-layer compute!) -> emits 2-hop answer!
    """
    import torch

    eos_id = tokenizer.eos_token_id
    prompt_str = _build_2hop_prompt(tokenizer, probe["question"])
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    n_prompt = len(prompt_ids)

    ds_cache = DepthSplitCache(split_layer=split_layer, num_layers=num_layers)
    ctx.set_split_cache(ds_cache)
    cache.restore_live_state(base_snap)
    ctx.clear_request_state()
    ctx.capture_hop1 = True
    ctx.capture_hop2_pre = True
    ctx.record_h_j = True

    guard = KVRescueGuard(
        KVRescueConfig(
            tau_entropy_bits=1.8,
            tau_lz_ratio=0.44,
            max_page_ins=2,
            cooldown_tokens=8,
            min_tokens_before_page_in=2,
            enable_semantic_cues=True,
        )
    )
    ctrl_h1 = MidSentencePageInController(locks_index_hop1, guard, top_k_pages=1)

    p_start = n_base + virtual_window
    pos_p = torch.arange(p_start, p_start + n_prompt, device=device, dtype=torch.long).unsqueeze(0)
    out = model(input_ids=prompt_t, position_ids=pos_p, cache_position=pos_p[0], past_key_values=cache, use_cache=True)
    logits_np = out.logits[0, -1, :].float().detach().cpu().numpy()
    next_tok = int(np.argmax(logits_np))

    gen_ids: list[int] = []
    cur_pos = p_start + n_prompt
    hop1_scoring_ms = 0.0
    hop1_page_in_ms = 0.0
    hop1_seam_ms = 0.0
    hop2_scoring_ms = 0.0
    hop2_page_in_ms = 0.0
    hop2_seam_ms = 0.0
    triggered = False
    trigger_step = -1
    mounted_hop1: list[str] = []
    mounted_hop2: list[str] = []
    extra_tokens_between_hops = 0
    loop_breaks = 0
    mount_start_layer = 0 if mount_all_layers else split_layer

    for step in range(max_new_tokens):
        tok_text = tokenizer.decode([next_tok], skip_special_tokens=False)
        dec = guard.step(next_tok, tok_text, logits=logits_np)
        if dec.trigger_loop_break:
            loop_breaks += 1
            break

        gen_ids.append(next_tok)
        if next_tok == eos_id:
            break

        # Advance normal 1-token decode FIRST so `next_tok` is already in `h_j` and `[0:j)` live KV!
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        out = model(input_ids=tok_t, position_ids=pos_t, cache_position=pos_t[0], past_key_values=cache, use_cache=True)
        logits_np = out.logits[0, -1, :].float().detach().cpu().numpy()
        next_tok = int(np.argmax(logits_np))
        cur_pos += 1

        if dec.trigger_page_in and not triggered:
            # --- HOP 1: Retrieve & mount file_A.py ---
            q_vec_h1 = ctx.get_hop1_query_window(last_n=36) - in_repo_mean_hop1.reshape(1, -1)
            ev1 = ctrl_h1.plan_page_in(q_vec_h1, current_virtual_pos=p_start, step_idx=step, trigger_reason=dec.reason)
            if ev1 is not None:
                hop1_scoring_ms = ev1.scoring_ms
                n_tok_1 = sum(minted_pages[pid].num_tokens_effective for pid in ev1.page_ids)
                vpos_1 = max(n_base, p_start - n_tok_1)
                t_pi_1 = 0.0
                for pid in ev1.page_ids:
                    mp1 = minted_pages[pid]
                    m_layers_1, pi_ms = _page_in_depthsplit_virtual_rope(
                        mp1, vpos_1, codec, inv_freq, attn_scaling, start_layer=mount_start_layer
                    )
                    ctx.mount_paged_block(m_layers_1, pos_offset=vpos_1, n_tokens=mp1.num_tokens_effective)
                    t_pi_1 += pi_ms
                hop1_page_in_ms = t_pi_1
                mounted_hop1 = list(ev1.file_paths)

                tail_ids = prompt_ids + gen_ids
                pre_hop2_mat = ctx.get_hop2_pre_window()  # shape (len(tail_ids), d)

                plan1 = ds_cache.plan_seam_refresh(
                    live_tail_tokens=len(tail_ids),
                    page_ids=ev1.page_ids,
                    virtual_pos_start=vpos_1,
                    split_page_in=not mount_all_layers,
                )
                assert plan1.delta_tokens_for_lower == 0
                logits_np, hop1_seam_ms = _execute_depthsplit_seam_refresh(
                    model, ctx, cache, base_snap, ds_cache, tail_ids, p_start, num_layers, device
                )

                # --- SILENT HOP 2 (ZERO extra output tokens!): Pure cross-attention delta query ---
                post_hop2_mat = ctx.hop2_last_tensor  # shape (len(tail_ids), d)
                if post_hop2_mat is not None and post_hop2_mat.shape[0] >= 2:
                    n_ov = min(pre_hop2_mat.shape[0], post_hop2_mat.shape[0])
                    delta_mat = post_hop2_mat[:n_ov] - pre_hop2_mat[:n_ov]
                    # Select the top-6 tokens with the largest L2 residual shift induced by file_A.py
                    # (zero pre-Hop-1 prompt contamination!)
                    norms = np.linalg.norm(delta_mat, axis=1)
                    k_top = min(6, n_ov)
                    top_idx = np.argsort(norms)[-k_top:]
                    q_h2 = delta_mat[top_idx]

                    cands_h2, hop2_scoring_ms = locks_index_hop2.query(
                        q_h2,
                        top_k=1,
                        exclude_ids=ctrl_h1.mounted_page_ids,
                        agg="top2_mean",
                    )
                    if cands_h2:
                        pid2 = cands_h2[0].page_id
                        ctrl_h1.mounted_page_ids.add(pid2)
                        mp2 = minted_pages[pid2]
                        vpos_2 = max(n_base, vpos_1 - mp2.num_tokens_effective)
                        m_layers_2, hop2_page_in_ms = _page_in_depthsplit_virtual_rope(
                            mp2, vpos_2, codec, inv_freq, attn_scaling, start_layer=mount_start_layer
                        )
                        ctx.mount_paged_block(m_layers_2, pos_offset=vpos_2, n_tokens=mp2.num_tokens_effective)
                        mounted_hop2 = [mp2.file_path]

                        # Silent Hop-2 Depth-Split: reuses EXACT SAME cached h_j (delta_tokens_for_lower == 0!)
                        plan2 = ds_cache.plan_seam_refresh(
                            live_tail_tokens=len(tail_ids),
                            page_ids=[pid2],
                            virtual_pos_start=vpos_2,
                            split_page_in=not mount_all_layers,
                        )
                        assert plan2.delta_tokens_for_lower == 0
                        logits_np, hop2_seam_ms = _execute_depthsplit_seam_refresh(
                            model, ctx, cache, base_snap, ds_cache, tail_ids, p_start, num_layers, device
                        )
                        extra_tokens_between_hops = 0

                next_tok = int(np.argmax(logits_np))
                cur_pos = p_start + len(tail_ids)
                ctx.record_h_j = False
                triggered = True
                trigger_step = step

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    ok = _check_exact_answer(text, probe["answer"])
    hop1_stall = hop1_scoring_ms + hop1_page_in_ms + hop1_seam_ms
    hop2_stall = hop2_scoring_ms + hop2_page_in_ms + hop2_seam_ms
    return {
        "probe_id": probe["probe_id"],
        "domain": probe["domain"],
        "file_a": probe["file_a"]["file_path"],
        "file_b": probe["file_b"]["file_path"],
        "correct": ok,
        "triggered": triggered,
        "trigger_step": trigger_step,
        "hop1_mounted": mounted_hop1,
        "hop2_mounted": mounted_hop2,
        "hop1_hit": probe["file_a"]["file_path"] in mounted_hop1,
        "hop2_hit": probe["file_b"]["file_path"] in mounted_hop2,
        "extra_tokens_between_hops": extra_tokens_between_hops,
        "hop1_scoring_ms": round(hop1_scoring_ms, 4),
        "hop1_page_in_ms": round(hop1_page_in_ms, 2),
        "hop1_seam_ms": round(hop1_seam_ms, 2),
        "hop1_stall_ms": round(hop1_stall, 2),
        "hop2_scoring_ms": round(hop2_scoring_ms, 4),
        "hop2_page_in_ms": round(hop2_page_in_ms, 2),
        "hop2_seam_ms": round(hop2_seam_ms, 2),
        "hop2_stall_ms": round(hop2_stall, 2),
        "total_2hop_stall_ms": round(hop1_stall + hop2_stall, 2),
        "loop_breaks": loop_breaks,
        "output": text[:160],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.1.0 Sprint 3 — Zero-Training CoMem-DepthSplit [j:L]")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--n-base", type=int, default=8192)
    parser.add_argument("--hop1-probe-layer", type=int, default=14)
    parser.add_argument("--hop2-probe-layer", type=int, default=24)
    parser.add_argument("--split-layers", default="0,7,14,18,21")
    parser.add_argument("--mount-mode", choices=("full_decode", "split_only"), default="full_decode")
    parser.add_argument("--reuse-arm-b-json", default="")
    parser.add_argument("--virtual-window", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--src-dir", default=str(REPO_ROOT / "src" / "kvhawk"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "results" / "v110_sprint3_depthsplit_report.json"))
    args = parser.parse_args()
    mount_all_layers = args.mount_mode == "full_decode"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kvhawk.dual_kv_paging import DualKV3BitCodec, DualKVGeometry, _get_kv_biases, _get_rotary_emb

    t_wall0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required for live Sprint 3 Depth-Split proof"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mib = round(torch.cuda.get_device_properties(0).total_memory / (2**20), 1)
    split_layers = [int(x.strip()) for x in args.split_layers.split(",") if x.strip()]
    print(
        f"[v1.1.0-depthsplit] GPU={gpu_name} ({gpu_total_mib} MiB), model={args.model_id}, "
        f"N_base={args.n_base}, split_layers={split_layers}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()

    geom = DualKVGeometry.from_hf_config(model.config, model_id=args.model_id)
    num_layers = int(geom.num_layers)
    codec = DualKV3BitCodec(geom.head_dim, num_layers=num_layers)
    k_biases, v_biases = _get_kv_biases(model, geom)
    rotary_emb = _get_rotary_emb(model)
    inv_freq = rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
    attn_scaling = float(getattr(rotary_emb, "attention_scaling", 1.0))

    # Collect all 48 unmounted `.kvimage` store pages (16 1-hop + 16 distractors + 16 2-hop file_A/B)
    two_hop_pages: list[dict[str, str]] = []
    for p2 in TWO_HOP_PROBES:
        two_hop_pages.append(p2["file_a"])
        two_hop_pages.append(p2["file_b"])
    all_pages = list(TARGET_PROBES) + list(DISTRACTOR_PAGES) + two_hop_pages

    corpus_text = _collect_initial_base_corpus(Path(args.src_dir), all_pages, target_chars=55_000)
    base_tokens = tokenizer.encode(corpus_text, add_special_tokens=True)
    while len(base_tokens) < args.n_base:
        base_tokens = base_tokens + base_tokens[1:]
    base_tokens = base_tokens[: args.n_base]
    base_ids = torch.tensor([base_tokens], dtype=torch.long, device=device)

    # 1. Prefill initial 8K mounted repo base into 3-bit cache ONCE
    t_pf0 = time.perf_counter()
    cache, _ = _prefill_base_3bit_cache(
        model, base_ids, codec, k_biases, v_biases, inv_freq, attn_scaling,
        chunk_size=512, probe_layer=args.hop1_probe_layer,
    )
    base_prefill_s = round(time.perf_counter() - t_pf0, 2)
    base_snap = cache.snapshot_live_state()
    print(f"[v1.1.0-depthsplit] Initial {args.n_base}-tok 3-bit base prefilled in {base_prefill_s}s ({cache.memory_mib():.1f} MiB)", flush=True)

    # 2. Pre-mint all 48 `.kvimage` pages & build Hop-1 (L14) and Hop-2 (L24) LOCKS-SVD indices
    t_mint0 = time.perf_counter()
    minted_pages: dict[str, DualProbeKVImagePage] = {}
    for p in all_pages:
        mp = _pre_mint_dual_probe_page(
            model, tokenizer, p, codec, k_biases, v_biases,
            hop1_probe_layer=args.hop1_probe_layer,
            hop2_probe_layer=args.hop2_probe_layer,
            bos_strip=1,
        )
        minted_pages[p["page_id"]] = mp

    # Strict in-repo-only centering mean (ZERO unseen-module leakage!)
    in_repo_h1 = np.vstack([minted_pages[p["page_id"]].probe_vectors_hop1 for p in all_pages if p["domain"] == "in_repo"])
    in_repo_h2 = np.vstack([minted_pages[p["page_id"]].probe_vectors_hop2 for p in all_pages if p["domain"] == "in_repo"])
    in_repo_mean_h1 = in_repo_h1.mean(axis=0).astype(np.float32)
    in_repo_mean_h2 = in_repo_h2.mean(axis=0).astype(np.float32)

    locks_index_h1 = LOCKSSVDIndex(rank=4, weighted=False)
    locks_index_h2 = LOCKSSVDIndex(rank=4, weighted=False)
    for p in all_pages:
        mp = minted_pages[p["page_id"]]
        locks_index_h1.add_page(
            page_id=mp.page_id,
            file_path=mp.file_path,
            vectors=mp.probe_vectors_hop1,
            bos_strip=mp.bos_strip,
            domain=mp.domain,
            global_mean=in_repo_mean_h1,
            content_sha256=sha256_text(p["code"]),
        )
        locks_index_h2.add_page(
            page_id=mp.page_id,
            file_path=mp.file_path,
            vectors=mp.probe_vectors_hop2,
            bos_strip=mp.bos_strip,
            domain=mp.domain,
            global_mean=in_repo_mean_h2,
            content_sha256=sha256_text(p["code"]),
        )
    # Warm up both LOCKS-SVD packs
    z_q = np.zeros((int(model.config.hidden_size),), dtype=np.float32)
    _ = locks_index_h1.query(z_q, top_k=1)
    _ = locks_index_h2.query(z_q, top_k=1)
    mint_s = round(time.perf_counter() - t_mint0, 2)
    print(
        f"[v1.1.0-depthsplit] Pre-minted {len(minted_pages)} 3-bit .kvimage pages in {mint_s}s "
        f"(LOCKS-SVD L{args.hop1_probe_layer}={locks_index_h1.total_index_bytes / 1024:.1f} KiB, "
        f"L{args.hop2_probe_layer}={locks_index_h2.total_index_bytes / 1024:.1f} KiB)",
        flush=True,
    )

    # 3. Same-silicon Arm B (Full BF16 Re-Prefill Baseline) for 1-hop (16) and 2-hop (8)
    arm_b_1hop: list[dict[str, Any]] = []
    arm_b_2hop: list[dict[str, Any]] = []
    if args.reuse_arm_b_json and Path(args.reuse_arm_b_json).exists():
        prev = json.loads(Path(args.reuse_arm_b_json).read_text(encoding="utf-8"))
        arm_b_1hop = list(prev["arm_b_baselines"]["one_hop"]["probes"])
        arm_b_2hop = list(prev["arm_b_baselines"]["two_hop"]["probes"])
        print(f"[v1.1.0-depthsplit] Reused same-session Arm B baselines from {args.reuse_arm_b_json}", flush=True)
    else:
        print("[v1.1.0-depthsplit] Running Arm B (Full BF16 Re-Prefill Baseline)...", flush=True)
        eos_id = tokenizer.eos_token_id
        with torch.inference_mode():
            # 1-hop Arm B
            for p_idx, probe in enumerate(TARGET_PROBES):
                prompt_str = _build_probe_prompt(tokenizer, probe["question"])
                file_ids = tokenizer.encode("\n" + probe["code"] + "\n", add_special_tokens=False)
                prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                full_ids = torch.tensor([base_tokens + file_ids + prompt_ids], dtype=torch.long, device=device)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    out_b = model(input_ids=full_ids, use_cache=True, logits_to_keep=1)
                except TypeError:
                    out_b = model(input_ids=full_ids, use_cache=True)
                torch.cuda.synchronize()
                reprefill_ms = (time.perf_counter() - t0) * 1000.0

                past_kv = out_b.past_key_values
                next_tok = int(torch.argmax(out_b.logits[:, -1, :], dim=-1).item())
                gen_b: list[int] = [next_tok]
                for _ in range(args.max_new_tokens - 1):
                    if next_tok == eos_id:
                        break
                    tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                    out_b = model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
                    past_kv = out_b.past_key_values
                    next_tok = int(torch.argmax(out_b.logits[:, -1, :], dim=-1).item())
                    gen_b.append(next_tok)
                del past_kv, out_b
                torch.cuda.empty_cache()

                text_b = tokenizer.decode(gen_b, skip_special_tokens=True).strip()
                ok_b = _check_exact_answer(text_b, probe["answer"])
                arm_b_1hop.append(
                    {
                        "page_id": probe["page_id"],
                        "file_path": probe["file_path"],
                        "correct": ok_b,
                        "reprefill_tokens": int(full_ids.shape[1]),
                        "reprefill_stall_ms": round(reprefill_ms, 2),
                    }
                )
            # 2-hop Arm B (agentic tool-call baseline: re-prefill after file_A + re-prefill after file_B)
            for p_idx, probe in enumerate(TWO_HOP_PROBES):
                prompt_str = _build_2hop_prompt(tokenizer, probe["question"])
                ids_a = tokenizer.encode("\n" + probe["file_a"]["code"] + "\n", add_special_tokens=False)
                ids_b = tokenizer.encode("\n" + probe["file_b"]["code"] + "\n", add_special_tokens=False)
                prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)

                full_hop1 = torch.tensor([base_tokens + ids_a + prompt_ids], dtype=torch.long, device=device)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                try:
                    out_1 = model(input_ids=full_hop1, use_cache=False, logits_to_keep=1)
                except TypeError:
                    out_1 = model(input_ids=full_hop1, use_cache=False)
                torch.cuda.synchronize()
                ms_1 = (time.perf_counter() - t1) * 1000.0
                del out_1

                full_hop2 = torch.tensor([base_tokens + ids_a + ids_b + prompt_ids], dtype=torch.long, device=device)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                try:
                    out_2 = model(input_ids=full_hop2, use_cache=True, logits_to_keep=1)
                except TypeError:
                    out_2 = model(input_ids=full_hop2, use_cache=True)
                torch.cuda.synchronize()
                ms_2 = (time.perf_counter() - t2) * 1000.0

                past_kv = out_2.past_key_values
                next_tok = int(torch.argmax(out_2.logits[:, -1, :], dim=-1).item())
                gen_b2: list[int] = [next_tok]
                for _ in range(args.max_new_tokens - 1):
                    if next_tok == eos_id:
                        break
                    tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                    out_2 = model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
                    past_kv = out_2.past_key_values
                    next_tok = int(torch.argmax(out_2.logits[:, -1, :], dim=-1).item())
                    gen_b2.append(next_tok)
                del past_kv, out_2
                torch.cuda.empty_cache()

                text_b2 = tokenizer.decode(gen_b2, skip_special_tokens=True).strip()
                ok_b2 = _check_exact_answer(text_b2, probe["answer"])
                arm_b_2hop.append(
                    {
                        "probe_id": probe["probe_id"],
                        "correct": ok_b2,
                        "hop1_reprefill_ms": round(ms_1, 2),
                        "hop2_reprefill_ms": round(ms_2, 2),
                        "total_2hop_reprefill_ms": round(ms_1 + ms_2, 2),
                        "output": text_b2[:160],
                    }
                )

    arm_b_1hop_mean_ms = statistics.mean([r["reprefill_stall_ms"] for r in arm_b_1hop])
    arm_b_1hop_med_ms = statistics.median([r["reprefill_stall_ms"] for r in arm_b_1hop])
    arm_b_2hop_mean_ms = statistics.mean([r["total_2hop_reprefill_ms"] for r in arm_b_2hop])
    arm_b_2hop_med_ms = statistics.median([r["total_2hop_reprefill_ms"] for r in arm_b_2hop])
    print(
        f"[v1.1.0-depthsplit] Arm B 1-hop: {sum(r['correct'] for r in arm_b_1hop)}/16 "
        f"(mean={arm_b_1hop_mean_ms:.2f}ms, med={arm_b_1hop_med_ms:.2f}ms) | "
        f"Arm B 2-hop: {sum(r['correct'] for r in arm_b_2hop)}/8 "
        f"(mean={arm_b_2hop_mean_ms:.2f}ms, med={arm_b_2hop_med_ms:.2f}ms)",
        flush=True,
    )

    # 4. Sweep CoMem-DepthSplit [j:28) across j in {0, 7, 14, 18, 21}
    ctx = DepthSplitRetrievalContext(
        model, cache,
        hop1_probe_layer=args.hop1_probe_layer,
        hop2_probe_layer=args.hop2_probe_layer,
    )
    sweep_results: dict[str, Any] = {}
    j0_1hop_med_stall = 0.0
    j0_1hop_mean_stall = 0.0

    with ctx, torch.inference_mode():
        # Warm up Triton broadcast & decode kernels once on probe 0 (not recorded)
        print("[v1.1.0-depthsplit] Warming up Triton kernels...", flush=True)
        _ = _run_1hop_probe_depthsplit(
            model, tokenizer, ctx, cache, base_snap, TARGET_PROBES[0],
            locks_index_h1, minted_pages, in_repo_mean_h1,
            codec, inv_freq, attn_scaling,
            split_layer=0, num_layers=num_layers, n_base=args.n_base,
            virtual_window=args.virtual_window, max_new_tokens=16,
            mount_all_layers=mount_all_layers, device=device,
        )

        for j in split_layers:
            print(f"\n[v1.1.0-depthsplit] === Sweeping split_layer j={j} ([{j}:{num_layers}) = {num_layers - j}/{num_layers} layers, mount_mode={args.mount_mode}) ===", flush=True)
            recs_1hop: list[dict[str, Any]] = []
            for p_idx, probe in enumerate(TARGET_PROBES):
                rec = _run_1hop_probe_depthsplit(
                    model, tokenizer, ctx, cache, base_snap, probe,
                    locks_index_h1, minted_pages, in_repo_mean_h1,
                    codec, inv_freq, attn_scaling,
                    split_layer=j, num_layers=num_layers, n_base=args.n_base,
                    virtual_window=args.virtual_window, max_new_tokens=args.max_new_tokens,
                    mount_all_layers=mount_all_layers, device=device,
                )
                recs_1hop.append(rec)
                print(
                    f"  [j={j:02d} 1hop {p_idx + 1:02d}/16] {probe['file_path']:28s} | "
                    f"{'OK' if rec['correct'] else 'MISS'} | hit={rec['target_hit']} | "
                    f"pi={rec['page_in_ms']:5.1f}ms seam={rec['seam_refresh_ms']:5.1f}ms "
                    f"tot={rec['total_stall_ms']:5.1f}ms",
                    flush=True,
                )

            recs_2hop: list[dict[str, Any]] = []
            for p_idx, probe2 in enumerate(TWO_HOP_PROBES):
                rec2 = _run_2hop_probe_silent_depthsplit(
                    model, tokenizer, ctx, cache, base_snap, probe2,
                    locks_index_h1, locks_index_h2, minted_pages,
                    in_repo_mean_h1, in_repo_mean_h2,
                    codec, inv_freq, attn_scaling,
                    split_layer=j, num_layers=num_layers, n_base=args.n_base,
                    virtual_window=args.virtual_window, max_new_tokens=args.max_new_tokens,
                    mount_all_layers=mount_all_layers, device=device,
                )
                recs_2hop.append(rec2)
                print(
                    f"  [j={j:02d} 2hop {p_idx + 1:02d}/08] {probe2['probe_id']:14s} | "
                    f"{'OK' if rec2['correct'] else 'MISS'} | h1={rec2['hop1_hit']} h2={rec2['hop2_hit']} | "
                    f"xtra_tok={rec2['extra_tokens_between_hops']} | "
                    f"h1={rec2['hop1_stall_ms']:5.1f}ms h2={rec2['hop2_stall_ms']:5.1f}ms "
                    f"tot={rec2['total_2hop_stall_ms']:5.1f}ms",
                    flush=True,
                )

            # Aggregate 1-hop metrics
            ok1 = sum(1 for r in recs_1hop if r["correct"])
            trig1 = [r for r in recs_1hop if r["triggered"]]
            score1_mean = statistics.mean([r["scoring_ms"] for r in trig1]) if trig1 else 0.0
            pi1_mean = statistics.mean([r["page_in_ms"] for r in trig1]) if trig1 else 0.0
            pi1_med = statistics.median([r["page_in_ms"] for r in trig1]) if trig1 else 0.0
            seam1_mean = statistics.mean([r["seam_refresh_ms"] for r in trig1]) if trig1 else 0.0
            seam1_med = statistics.median([r["seam_refresh_ms"] for r in trig1]) if trig1 else 0.0
            tot1_mean = statistics.mean([r["total_stall_ms"] for r in trig1]) if trig1 else 0.0
            tot1_med = statistics.median([r["total_stall_ms"] for r in trig1]) if trig1 else 0.0

            if j == 0:
                j0_1hop_mean_stall = tot1_mean
                j0_1hop_med_stall = tot1_med

            # Aggregate 2-hop metrics
            ok2 = sum(1 for r in recs_2hop if r["correct"])
            h1_hits = sum(1 for r in recs_2hop if r["hop1_hit"])
            h2_hits = sum(1 for r in recs_2hop if r["hop2_hit"])
            trig2 = [r for r in recs_2hop if r["triggered"]]
            tot2_mean = statistics.mean([r["total_2hop_stall_ms"] for r in trig2]) if trig2 else 0.0
            tot2_med = statistics.median([r["total_2hop_stall_ms"] for r in trig2]) if trig2 else 0.0
            max_xtra_toks = max((r["extra_tokens_between_hops"] for r in recs_2hop), default=0)

            sweep_results[f"j{j}"] = {
                "split_layer": j,
                "executed_layers": num_layers - j,
                "skipped_layers": j,
                "layer_compute_fraction": round((num_layers - j) / num_layers, 4),
                "one_hop": {
                    "correct": ok1,
                    "total": len(recs_1hop),
                    "exact_recall": round(ok1 / len(recs_1hop), 4),
                    "target_hits": sum(1 for r in recs_1hop if r["target_hit"]),
                    "scoring_ms_mean": round(score1_mean, 4),
                    "page_in_ms_mean": round(pi1_mean, 2),
                    "page_in_ms_median": round(pi1_med, 2),
                    "seam_refresh_ms_mean": round(seam1_mean, 2),
                    "seam_refresh_ms_median": round(seam1_med, 2),
                    "total_stall_ms_mean": round(tot1_mean, 2),
                    "total_stall_ms_median": round(tot1_med, 2),
                    "speedup_vs_arm_b_mean_x": round(arm_b_1hop_mean_ms / tot1_mean, 2) if tot1_mean > 0 else 0.0,
                    "speedup_vs_arm_b_median_x": round(arm_b_1hop_med_ms / tot1_med, 2) if tot1_med > 0 else 0.0,
                    "speedup_vs_j0_mean_x": round(j0_1hop_mean_stall / tot1_mean, 2) if (tot1_mean > 0 and j0_1hop_mean_stall > 0) else 1.0,
                    "speedup_vs_j0_median_x": round(j0_1hop_med_stall / tot1_med, 2) if (tot1_med > 0 and j0_1hop_med_stall > 0) else 1.0,
                    "live_runaway_loops": sum(r["loop_breaks"] for r in recs_1hop),
                    "probes": recs_1hop,
                },
                "two_hop_silent": {
                    "correct": ok2,
                    "total": len(recs_2hop),
                    "exact_recall": round(ok2 / len(recs_2hop), 4),
                    "hop1_hits": h1_hits,
                    "hop2_hits": h2_hits,
                    "max_extra_tokens_between_hops": max_xtra_toks,
                    "total_2hop_stall_ms_mean": round(tot2_mean, 2),
                    "total_2hop_stall_ms_median": round(tot2_med, 2),
                    "speedup_vs_arm_b_2hop_mean_x": round(arm_b_2hop_mean_ms / tot2_mean, 2) if tot2_mean > 0 else 0.0,
                    "speedup_vs_arm_b_2hop_median_x": round(arm_b_2hop_med_ms / tot2_med, 2) if tot2_med > 0 else 0.0,
                    "live_runaway_loops": sum(r["loop_breaks"] for r in recs_2hop),
                    "probes": recs_2hop,
                },
            }
            print(
                f"  ==> [j={j:02d} SUMMARY] 1-hop={ok1}/16 ({tot1_med:.1f}ms med, "
                f"{sweep_results[f'j{j}']['one_hop']['speedup_vs_arm_b_median_x']:.2f}x vs ArmB, "
                f"{sweep_results[f'j{j}']['one_hop']['speedup_vs_j0_median_x']:.2f}x vs j=0) | "
                f"2-hop={ok2}/8 (h1={h1_hits}/8 h2={h2_hits}/8, {tot2_med:.1f}ms med, "
                f"{sweep_results[f'j{j}']['two_hop_silent']['speedup_vs_arm_b_2hop_median_x']:.2f}x vs ArmB-2hop)",
                flush=True,
            )

    wall_s = round(time.time() - t_wall0, 2)
    report: dict[str, Any] = {
        "benchmark": "kvhawk_v110_sprint3_depthsplit_multihop",
        "model_id": args.model_id,
        "gpu": gpu_name,
        "gpu_total_mib": gpu_total_mib,
        "num_layers": num_layers,
        "n_base_tokens": args.n_base,
        "num_store_pages": len(all_pages),
        "hop1_probe_layer": args.hop1_probe_layer,
        "hop2_probe_layer": args.hop2_probe_layer,
        "mount_mode": args.mount_mode,
        "split_layers_swept": split_layers,
        "base_prefill_s": base_prefill_s,
        "store_mint_s": mint_s,
        "wall_time_s": wall_s,
        "arm_b_baselines": {
            "one_hop": {
                "correct": sum(1 for r in arm_b_1hop if r["correct"]),
                "total": len(arm_b_1hop),
                "stall_ms_mean": round(arm_b_1hop_mean_ms, 2),
                "stall_ms_median": round(arm_b_1hop_med_ms, 2),
                "probes": arm_b_1hop,
            },
            "two_hop": {
                "correct": sum(1 for r in arm_b_2hop if r["correct"]),
                "total": len(arm_b_2hop),
                "stall_ms_mean": round(arm_b_2hop_mean_ms, 2),
                "stall_ms_median": round(arm_b_2hop_med_ms, 2),
                "probes": arm_b_2hop,
            },
        },
        "depth_split_sweep": sweep_results,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[v1.1.0-depthsplit] Wrote JSON receipt -> {out_json} (wall={wall_s}s)", flush=True)


if __name__ == "__main__":
    main()
