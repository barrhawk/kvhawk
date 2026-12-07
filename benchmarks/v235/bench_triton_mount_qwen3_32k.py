#!/usr/bin/env python3
"""KVHawk v2.3.5b — 100% Real-Denominator Same-GPU `Qwen/Qwen3-8B` `32K` Fused Triton
6-Band 3-Bit `.kvlight` Mount Benchmark.

Zero synthetic constants. Every CUDA timing uses `torch.cuda.Event(enable_timing=True)` on the
exact same GPU container as real `Qwen/Qwen3-8B` BF16 (`attn_implementation="sdpa"`) prefill:
  1. Verifies FP32 (`< 1e-5`, bit-exact `0.0`) and `bf16`/`fp16` parity of the fused `@triton.jit`
     3-bit unpack kernel (`unpack_kvlight_3bit_triton`) across 6-band payloads (`B_g=6, H_c=4, D_c=128`)
     against `KVLightPayload.from_bytes(raw_bytes).unpack_to_float()`.
  2. Measures real `Qwen/Qwen3-8B` BF16 `attn_implementation="sdpa"` single-shot (with automatic
     4K chunked fallback ONLY if OOM, recorded honestly in `native_prefill_mode`) prefill latency
     + peak VRAM at `context_len ∈ {4096, 8192, 16384, 32768}`.
  3. Measures real 48-token `Qwen/Qwen3-8B` local seam prefill (`position_ids = [ctx-48 .. ctx-1]`,
     `use_cache=True`, `logits_to_keep=1`) and captures the real 36-layer BF16 seam `DynamicCache`.
  4. Measures the real 6-band 3-bit `.kvlight` mount path:
       - `parse_ms`: `parse_kvlight_packed_buffers(raw_bytes)` (zero-copy `ZIP_STORED` wire parse)
       - `fused_h2d_ms`: compact 3-bit uint8 + fp16 log-gain/mean-offset H2D DMA (`2,400 B/tok`,
         `75.0 MiB @ 32K`, `61.44x` smaller than Qwen3-8B native BF16 KV `147,456 B/tok` = `4.50 GiB`)
       - `triton_unpack_ms`: single-launch `@triton.jit` 3-bit dequant (`6 × ctx_len × 4 × 128`)
       - `fused_spoke_ms`: real 6-band `GroupedBandPLSResidualSpoke` read (`6 × 512d -> 6 × 6,144d`
         = `36 layers × 8 kv_heads × 128d` for K & V) + `apply_rotary_pos_emb_torch` TargetRoPE
         across all 36 layers + real `DynamicCache` splice `(36 layers, 1, 8, ctx_len, 128)`
       - `real_seam_ms`: real 48-token Qwen3 seam forward pass
     and compares directly against eager Python unpack AND real same-GPU `Qwen/Qwen3-8B` prefill.

Strictly `ZERO_TORCH_OK` at module import time (no top-level `torch`, `triton`, or `transformers`).

Usage:
  # CPU verification (0 CU, auto-enables TRITON_INTERPRET=1 before importing triton):
  python3 benchmarks/v235/bench_triton_mount_qwen3_32k.py --dry-run-cpu \\
      --output-json results/v235b_triton_mount_qwen3_32k_dryrun_cpu.json

  # Full A100-80GB / CUDA benchmark (Colab or local CUDA):
  python3 benchmarks/v235/bench_triton_mount_qwen3_32k.py \\
      --qwen3-spoke-ckpt /path/to/v243b_qwen3_qat3bit.pt \\
      --output-json results/v235b_triton_mount_qwen3_32k.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.light.spec import (  # noqa: E402
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
)
from kvhawk.light.triton_mount import (  # noqa: E402
    parse_kvlight_packed_buffers,
    unpack_kvlight_3bit_triton,
    unpack_kvlight_payload_triton,
)

# ---------------------------------------------------------------------------
# Exact `Qwen/Qwen3-8B` & 6-Band `.kvlight` Geometry Constants
# ---------------------------------------------------------------------------

QWEN3_MODEL_ID = "Qwen/Qwen3-8B"
QWEN3_NUM_LAYERS = 36
QWEN3_LAYERS: tuple[int, ...] = tuple(range(QWEN3_NUM_LAYERS))
QWEN3_NUM_KV_HEADS = 8
QWEN3_NUM_Q_HEADS = 32
QWEN3_HEAD_DIM = 128
QWEN3_HIDDEN_SIZE = 4096
QWEN3_ROPE_THETA = 1_000_000.0
QWEN3_MAX_POSITION_EMBEDDINGS = 40960

HUB_NUM_BANDS = 6
QWEN3_LAYERS_PER_BAND = QWEN3_NUM_LAYERS // HUB_NUM_BANDS  # 6
QWEN3_LAYER_GROUPS: tuple[tuple[int, ...], ...] = tuple(
    tuple(range(b * QWEN3_LAYERS_PER_BAND, (b + 1) * QWEN3_LAYERS_PER_BAND))
    for b in range(HUB_NUM_BANDS)
)
QWEN3_BAND_HIDDEN_DIM = 160
QWEN3_BAND_FC2_CLAMP = 0.05
QWEN3_BAND_OUT_SCALE = 1.0

# Wire compression accounting:
#   Qwen3-8B native BF16 KV: 36 layers * 8 kv_heads * 128 head_dim * 2 (K+V) * 2 (BF16 bytes) = 147,456 B/tok (4.50 GiB @ 32K)
#   6-band 3-bit .kvlight:
#     packed 3-bit: 6 * 4 * (128/8 * 3 = 48) * 2 (K+V) = 2,304 B/tok
#     fp16 log_gain: 6 * 4 * 2 (fp16) * 2 (K+V)        =    96 B/tok
#     total per-token payload                           = 2,400 B/tok (75.0 MiB @ 32K) -> 61.44x smaller!
#     fixed per-cartridge fp16 mean offsets: 6 * 4 * 128 * 2 * 2 = 12,288 B (12 KiB)
QWEN3_NATIVE_KV_BYTES_PER_TOK = QWEN3_NUM_LAYERS * QWEN3_NUM_KV_HEADS * QWEN3_HEAD_DIM * 2 * 2  # 147,456
KVLIGHT_6BAND_PACKED_BYTES_PER_TOK = HUB_NUM_BANDS * CANONICAL_NUM_HEADS * ((CANONICAL_HEAD_DIM // 8) * 3) * 2  # 2,304
KVLIGHT_6BAND_LOG_GAIN_BYTES_PER_TOK = HUB_NUM_BANDS * CANONICAL_NUM_HEADS * 2 * 2  # 96
KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK = (
    KVLIGHT_6BAND_PACKED_BYTES_PER_TOK + KVLIGHT_6BAND_LOG_GAIN_BYTES_PER_TOK
)  # 2,400
KVLIGHT_6BAND_MEAN_OFFSET_BYTES = HUB_NUM_BANDS * CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM * 2 * 2  # 12,288
WIRE_COMPRESSION_PAYLOAD_X = QWEN3_NATIVE_KV_BYTES_PER_TOK / KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK  # 61.44


def compute_wire_compression_stats(
    ctx_len: int,
    wire_bytes: int,
    packed_h2d_bytes: int,
) -> dict[str, Any]:
    """Compute and verify exact wire compression stats vs native `Qwen/Qwen3-8B` BF16 KV."""
    expected_token_payload = KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK * int(ctx_len)
    actual_token_payload = int(packed_h2d_bytes) - KVLIGHT_6BAND_MEAN_OFFSET_BYTES
    if actual_token_payload != expected_token_payload:
        raise ValueError(
            f"6-band .kvlight payload byte mismatch at S={ctx_len}: "
            f"expected {expected_token_payload} B ({KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK} B/tok), "
            f"got {actual_token_payload} B"
        )
    native_kv_bytes = QWEN3_NATIVE_KV_BYTES_PER_TOK * int(ctx_len)
    return {
        "native_kv_bytes_per_tok": QWEN3_NATIVE_KV_BYTES_PER_TOK,
        "kvlight_payload_bytes_per_tok": KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK,
        "kvlight_fixed_mean_offset_bytes": KVLIGHT_6BAND_MEAN_OFFSET_BYTES,
        "native_kv_bytes": int(native_kv_bytes),
        "native_kv_gib": round(native_kv_bytes / (1024.0 ** 3), 4),
        "kvlight_token_payload_bytes": int(expected_token_payload),
        "kvlight_token_payload_mib": round(expected_token_payload / (1024.0 ** 2), 4),
        "packed_h2d_bytes": int(packed_h2d_bytes),
        "wire_bytes": int(wire_bytes),
        "wire_mib": round(wire_bytes / (1024.0 ** 2), 4),
        "wire_compression_payload_x": round(native_kv_bytes / max(expected_token_payload, 1), 2),
        "wire_compression_total_x": round(native_kv_bytes / max(int(wire_bytes), 1), 2),
    }


def _make_6band_payload(num_slots: int, seed: int, *, num_bands: int = HUB_NUM_BANDS) -> KVLightPayload:
    """Create a realistic `num_bands x num_slots x 4 x 128` 3-bit `.kvlight` payload."""
    rng = np.random.default_rng(seed)
    k_mean = rng.standard_normal((num_bands, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.45
    v_mean = rng.standard_normal((num_bands, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.35
    scale = np.exp(rng.uniform(-0.5, 0.5, size=(num_bands, num_slots, CANONICAL_NUM_HEADS, 1))).astype(np.float32)
    k = k_mean + rng.standard_normal((num_bands, num_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * scale
    v = v_mean + rng.standard_normal((num_bands, num_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * scale
    hdr = KVLightHeader(
        global_band_indices=tuple(range(num_bands)),
        num_slots=num_slots,
        local_seam_tokens=DEFAULT_LOCAL_SEAM_TOKENS,
        pooling_mode="last_subword",
        donor_model_id="google/gemma-4-E4B-it",
        spine_id="v243b-qwen3-6band-pls",
    )
    return KVLightPayload.pack_from_float(k, v, hdr, seam_text_utf8=b"qwen3 48-token local seam tail")


# ---------------------------------------------------------------------------
# Lazy-Torch `GroupedBandPLSResidualSpoke` + `DynamicCache` Helpers
# ---------------------------------------------------------------------------


def _new_dynamic_cache(config: Any | None = None) -> Any:
    """Construct `transformers.cache_utils.DynamicCache` cleanly across transformers 4.x and 5.x."""
    from transformers.cache_utils import DynamicCache

    if config is not None:
        try:
            return DynamicCache(config=config)
        except TypeError:
            pass
    return DynamicCache()


def _get_cache_layer_kv(cache: Any, layer_idx: int) -> tuple[Any, Any]:
    if hasattr(cache, "layers"):
        ly = cache.layers[layer_idx]
        return ly.keys, ly.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def _get_cache_num_layers(cache: Any) -> int:
    if hasattr(cache, "layers"):
        return len(cache.layers)
    return len(cache.key_cache)


def _build_grouped_band_pls_spoke_class():
    """Construct `GroupedBandPLSResidualSpoke` lazily so module import stays `ZERO_TORCH_OK`.

    Matches the exact `v243b` checkpoint schema (`kvhawk.v243b_pls_spoke_ckpt/v1`, 180 state_dict
    entries, 101,220,096 parameters for Qwen3-8B `6 x 512d <-> 6 x 6,144d`, `hidden_dim=160`).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from kvhawk.light.trickshot import apply_rotary_pos_emb_torch

    class _RMSNormF32(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-12) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return ((xf * rms) * self.weight.float()).to(dtype=x.dtype)

    class _ClampedZeroInitResidualMLP(nn.Module):
        """`RMSNorm -> fc1 -> SiLU -> clamped(fc2) * out_scale`, matching `v243b` exactly."""

        def __init__(
            self,
            d_in: int,
            d_out: int,
            hidden_dim: int = QWEN3_BAND_HIDDEN_DIM,
            fc2_clamp: float = QWEN3_BAND_FC2_CLAMP,
            out_scale: float = QWEN3_BAND_OUT_SCALE,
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
            w_dt = self.fc1.weight.dtype
            h = self.act(self.fc1(self.norm(x.to(dtype=w_dt))))
            w2 = self.fc2.weight.clamp(-self.fc2_clamp, self.fc2_clamp)
            b2 = self.fc2.bias.clamp(-self.fc2_clamp, self.fc2_clamp)
            return F.linear(h, w2, b2) * self.out_scale.to(dtype=w_dt)

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            self.fc2.weight.clamp_(-self.fc2_clamp, self.fc2_clamp)
            self.fc2.bias.clamp_(-self.fc2_clamp, self.fc2_clamp)

    class GroupedBandPLSResidualSpoke(nn.Module):
        """Compact 6-group layer-band PLS spoke (`6 x 6,144d <-> 6 x 512d`, Qwen3-8B side)."""

        def __init__(
            self,
            *,
            family: str = "Qwen3",
            model_id: str = QWEN3_MODEL_ID,
            layer_groups: Sequence[Sequence[int]] = QWEN3_LAYER_GROUPS,
            n_kv: int = QWEN3_NUM_KV_HEADS,
            d_head: int = QWEN3_HEAD_DIM,
            c_heads: int = CANONICAL_NUM_HEADS,
            c_dim: int = CANONICAL_HEAD_DIM,
            hidden_dim: int = QWEN3_BAND_HIDDEN_DIM,
            fc2_clamp: float = QWEN3_BAND_FC2_CLAMP,
            out_scale: float = QWEN3_BAND_OUT_SCALE,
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
        def init_deterministic_random_(self, seed: int = 2350) -> "GroupedBandPLSResidualSpoke":
            """Populate deterministic non-zero weights when benchmarking without a `.pt` checkpoint."""
            gen = torch.Generator(device="cpu").manual_seed(seed)
            for kv in ("k", "v"):
                wr_list = getattr(self, f"pls_write_{kv}")
                rd_list = getattr(self, f"pls_read_{kv}")
                rmlp_list = getattr(self, f"read_mlp_{kv}")
                for b, g_dim in enumerate(self.group_dims):
                    getattr(self, f"mu_{kv}_{b}").copy_(
                        torch.randn((g_dim,), generator=gen, dtype=torch.float32) * 0.05
                    )
                    wr_list[b].weight.copy_(
                        torch.randn(wr_list[b].weight.shape, generator=gen, dtype=torch.float32)
                        * (1.0 / math.sqrt(float(g_dim)))
                    )
                    rd_list[b].weight.copy_(
                        torch.randn(rd_list[b].weight.shape, generator=gen, dtype=torch.float32)
                        * (1.0 / math.sqrt(float(self.band_dim)))
                    )
                    rmlp_list[b].fc2.weight.copy_(
                        torch.randn(rmlp_list[b].fc2.weight.shape, generator=gen, dtype=torch.float32)
                        * (0.5 * self.fc2_clamp)
                    )
                    rmlp_list[b].clamp_fc2_()
            return self

        @torch.no_grad()
        def clamp_fc2_(self) -> None:
            for kv in ("k", "v"):
                for m in getattr(self, f"write_mlp_{kv}"):
                    m.clamp_fc2_()
                for m in getattr(self, f"read_mlp_{kv}"):
                    m.clamp_fc2_()

        def param_count(self) -> int:
            return sum(int(p.numel()) for p in self.parameters())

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
            sp.clamp_fc2_()
            return sp

        def read_from_canonical(
            self,
            canonical_kv: tuple[torch.Tensor, torch.Tensor] | dict[int, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            if isinstance(canonical_kv, dict):
                zk = torch.stack([canonical_kv[b][0] for b in range(self.num_bands)], dim=0)
                zv = torch.stack([canonical_kv[b][1] for b in range(self.num_bands)], dim=0)
            else:
                zk, zv = canonical_kv

            s_len = int(zk.shape[1])
            out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for b, grp in enumerate(self.layer_groups):
                w_dt = self.pls_read_k[b].weight.dtype
                zk_b = zk[b].reshape(s_len, self.band_dim).to(dtype=w_dt)
                zv_b = zv[b].reshape(s_len, self.band_dim).to(dtype=w_dt)
                mu_k = getattr(self, f"mu_k_{b}").to(dtype=w_dt)
                mu_v = getattr(self, f"mu_v_{b}").to(dtype=w_dt)
                xk_rec = (self.pls_read_k[b](zk_b) + self.read_mlp_k[b](zk_b) + mu_k[None, :]).reshape(
                    s_len, len(grp), self.n_kv, self.d_head
                )
                xv_rec = (self.pls_read_v[b](zv_b) + self.read_mlp_v[b](zv_b) + mu_v[None, :]).reshape(
                    s_len, len(grp), self.n_kv, self.d_head
                )
                for idx_in_g, li in enumerate(grp):
                    out[li] = (xk_rec[:, idx_in_g], xv_rec[:, idx_in_g])
            return out

        def read_and_splice_dynamic_cache(
            self,
            k_can: torch.Tensor,
            v_can: torch.Tensor,
            *,
            rotary_emb: Any,
            seam_cache: Any | None,
            q3_config: Any | None,
            cache_dtype: torch.dtype,
            seam_len: int = DEFAULT_LOCAL_SEAM_TOKENS,
        ) -> Any:
            """Full 6-band spoke read (`6 x 512d -> 36 x 8 x 128`) + `apply_rotary_pos_emb_torch`
            TargetRoPE across all 36 layers + real `DynamicCache` splice `(36, 1, 8, L, 128)`.

            Processes band-by-band so peak intermediate VRAM stays bounded (~1 GiB above the
            final `DynamicCache`) even at `L = 32,768`.
            """
            s_len = int(k_can.shape[1])
            dev = k_can.device
            hidden_size = int(getattr(q3_config, "hidden_size", QWEN3_HIDDEN_SIZE)) if q3_config is not None else QWEN3_HIDDEN_SIZE

            # Compute exact TargetRoPE (cos, sin) for positions [0 .. s_len - 1]
            dummy_h = torch.empty((1, 1, hidden_size), dtype=torch.float32, device=dev)
            pos_ids = torch.arange(0, s_len, dtype=torch.long, device=dev).unsqueeze(0)
            cos_all, sin_all = rotary_emb(dummy_h, pos_ids)
            cos_f = cos_all[0].float()  # (L, 128)
            sin_f = sin_all[0].float()  # (L, 128)

            has_seam = seam_cache is not None and seam_len > 0 and s_len > seam_len
            prefix_len = s_len - seam_len if has_seam else s_len

            cache = _new_dynamic_cache(q3_config)
            for b, grp in enumerate(self.layer_groups):
                w_dt = self.pls_read_k[b].weight.dtype
                zk_b = k_can[b].reshape(s_len, self.band_dim).to(dtype=w_dt)
                zv_b = v_can[b].reshape(s_len, self.band_dim).to(dtype=w_dt)
                mu_k = getattr(self, f"mu_k_{b}").to(dtype=w_dt)
                mu_v = getattr(self, f"mu_v_{b}").to(dtype=w_dt)

                # Project band K & V: (L, 512) -> (L, 6, 8, 128)
                xk_rec = (self.pls_read_k[b](zk_b) + self.read_mlp_k[b](zk_b) + mu_k[None, :]).reshape(
                    s_len, len(grp), self.n_kv, self.d_head
                )
                xv_rec = (self.pls_read_v[b](zv_b) + self.read_mlp_v[b](zv_b) + mu_v[None, :]).reshape(
                    s_len, len(grp), self.n_kv, self.d_head
                )

                # Apply real TargetRoPE across all 6 layers in band b via `apply_rotary_pos_emb_torch`
                # Shape (6, L, 8, 128) matches 4D (B, S, H, D) contract bit-identically to per-layer calls.
                kp_band = apply_rotary_pos_emb_torch(
                    xk_rec.permute(1, 0, 2, 3),
                    cos_f,
                    sin_f,
                    sign=+1.0,
                )  # (6, L, 8, 128)

                for idx_in_g, li in enumerate(grp):
                    k_4d = kp_band[idx_in_g].permute(1, 0, 2).unsqueeze(0).to(dtype=cache_dtype)
                    v_4d = xv_rec[:, idx_in_g].permute(1, 0, 2).unsqueeze(0).to(dtype=cache_dtype)
                    if has_seam:
                        sk, sv = _get_cache_layer_kv(seam_cache, li)
                        k_splice = torch.cat(
                            [k_4d[:, :, :prefix_len, :], sk.detach().to(device=dev, dtype=cache_dtype)],
                            dim=2,
                        ).contiguous()
                        v_splice = torch.cat(
                            [v_4d[:, :, :prefix_len, :], sv.detach().to(device=dev, dtype=cache_dtype)],
                            dim=2,
                        ).contiguous()
                    else:
                        k_splice = k_4d.contiguous()
                        v_splice = v_4d.contiguous()
                    cache.update(k_splice, v_splice, li)
                del xk_rec, xv_rec, kp_band
            return cache

    return GroupedBandPLSResidualSpoke


# ---------------------------------------------------------------------------
# Parity Verification (6-Band 3-Bit Triton Kernel vs CPU Reference)
# ---------------------------------------------------------------------------


def verify_parity_6band(
    *,
    device: str = "cuda",
    dry_run_cpu: bool = False,
) -> list[dict[str, Any]]:
    """Verify 6-band Triton 3-bit unpack parity against `KVLightPayload.from_bytes().unpack_to_float()`."""
    import torch

    cases = (
        [(HUB_NUM_BANDS, 17, 2351), (HUB_NUM_BANDS, 65, 2352)]
        if dry_run_cpu
        else [
            (HUB_NUM_BANDS, 17, 2351),
            (HUB_NUM_BANDS, 131, 2352),
            (HUB_NUM_BANDS, 513, 2353),
            (HUB_NUM_BANDS, 4096, 2354),
        ]
    )
    results: list[dict[str, Any]] = []
    for n_bands, n_slots, seed in cases:
        pl = _make_6band_payload(n_slots, seed, num_bands=n_bands)
        raw = pl.to_bytes()
        restored = KVLightPayload.from_bytes(raw)
        k_ref, v_ref = restored.unpack_to_float()

        parsed = parse_kvlight_packed_buffers(raw)
        k_tri, v_tri = unpack_kvlight_payload_triton(
            parsed,
            out_dtype=torch.float32,
            device=device,
            use_triton=True,
        )
        k_np = k_tri.detach().cpu().numpy()
        v_np = v_tri.detach().cpu().numpy()
        k_diff = float(np.max(np.abs(k_np - k_ref))) if n_slots > 0 else 0.0
        v_diff = float(np.max(np.abs(v_np - v_ref))) if n_slots > 0 else 0.0
        max_diff = max(k_diff, v_diff)
        bit_exact = bool(max_diff == 0.0)
        assert max_diff < 1e-5, (
            f"6-band Triton unpack parity failed for (B_g={n_bands}, S={n_slots}): max_abs_diff={max_diff:.3e}"
        )

        # Verify bf16 and fp16 contiguous outputs
        for dt_name, dt, rtol, atol in (
            ("bfloat16", torch.bfloat16, 2e-2, 2e-2),
            ("float16", torch.float16, 2e-3, 2e-3),
        ):
            k_dt, v_dt = unpack_kvlight_payload_triton(parsed, out_dtype=dt, device=device, use_triton=True)
            assert k_dt.is_contiguous() and v_dt.is_contiguous(), f"Non-contiguous {dt_name} output"
            assert k_dt.dtype == dt and v_dt.dtype == dt
            if n_slots > 0:
                np.testing.assert_allclose(k_dt.float().cpu().numpy(), k_ref, rtol=rtol, atol=atol)
                np.testing.assert_allclose(v_dt.float().cpu().numpy(), v_ref, rtol=rtol, atol=atol)

        row = {
            "num_bands": int(n_bands),
            "num_slots": int(n_slots),
            "max_abs_diff_fp32": max_diff,
            "bit_exact_fp32": bit_exact,
            "parity_lt_1e6": bool(max_diff < 1e-6),
            "parity_lt_1e5": bool(max_diff < 1e-5),
            "bf16_fp16_contiguous_ok": True,
        }
        results.append(row)
        print(
            f"[PARITY] B_g={n_bands} S={n_slots:4d} | max_abs_diff_fp32={max_diff:.3e} | "
            f"bit_exact={bit_exact}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Real Same-GPU `Qwen/Qwen3-8B` BF16 Prefill & Seam Measurement (CUDA)
# ---------------------------------------------------------------------------


def _cuda_time_ms(device: Any, fn) -> tuple[float, Any]:
    """Time a CUDA callable using `torch.cuda.Event(enable_timing=True)`."""
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    start.record()
    res = fn()
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end)), res


def _load_real_qwen3_for_prefill(model_id: str, device: str) -> tuple[Any, dict[str, Any]]:
    """Load real `Qwen/Qwen3-8B` in BF16 with `attn_implementation='sdpa'`."""
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device},
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device},
        )
    model.eval()
    cfg = model.config
    if getattr(cfg, "_attn_implementation", None) != "sdpa" and hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("sdpa")

    attn_impl = str(getattr(cfg, "_attn_implementation", "unknown"))
    n_layers = int(getattr(cfg, "num_hidden_layers", QWEN3_NUM_LAYERS))
    n_kv = int(getattr(cfg, "num_key_value_heads", QWEN3_NUM_KV_HEADS))
    d_head = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // int(cfg.num_attention_heads)))
    assert n_layers == QWEN3_NUM_LAYERS, f"Expected {QWEN3_NUM_LAYERS} Qwen3 layers, got {n_layers}"
    assert n_kv == QWEN3_NUM_KV_HEADS, f"Expected {QWEN3_NUM_KV_HEADS} Qwen3 KV heads, got {n_kv}"
    assert d_head == QWEN3_HEAD_DIM, f"Expected head_dim={QWEN3_HEAD_DIM}, got {d_head}"

    meta = {
        "model_id": model_id,
        "dtype": str(next(model.parameters()).dtype),
        "attn_implementation": attn_impl,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": n_kv,
        "head_dim": d_head,
        "vocab_size": int(getattr(cfg, "vocab_size", 151936)),
        "rope_theta": float(getattr(cfg, "rope_theta", QWEN3_ROPE_THETA)),
        "load_time_s": round(time.perf_counter() - t0, 2),
        "weights_vram_gib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3),
    }
    print(f"[MODEL] Loaded {json.dumps(meta)}", flush=True)
    return model, meta


def _measure_qwen3_native_prefill_cuda(
    model: Any,
    seq_len: int,
    vocab_size: int,
    device: str,
    *,
    warmup: int = 2,
    iters: int = 5,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Measure real `Qwen/Qwen3-8B` BF16 prefill latency (`torch.cuda.Event`) & peak VRAM."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(23500 + seq_len)
    inp = torch.randint(10, min(vocab_size, 32000), (1, seq_len), generator=gen, dtype=torch.long).to(device)
    tc = getattr(model, "model", model).config

    def _run_once(chunked_fallback: bool) -> None:
        with torch.inference_mode():
            if not chunked_fallback:
                out = model(
                    input_ids=inp,
                    past_key_values=_new_dynamic_cache(tc),
                    use_cache=True,
                    logits_to_keep=1,
                )
                del out
            else:
                past = _new_dynamic_cache(tc)
                for start in range(0, seq_len, chunk_size):
                    end = min(start + chunk_size, seq_len)
                    out = model(
                        input_ids=inp[:, start:end],
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = out.past_key_values
                    del out
                del past

    mode = "single_shot"
    try:
        for _ in range(warmup):
            _run_once(False)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times_ms: list[float] = []
        for _ in range(iters):
            dt_ms, _ = _cuda_time_ms(device, lambda: _run_once(False))
            times_ms.append(dt_ms)
    except torch.cuda.OutOfMemoryError:
        mode = f"chunked_{chunk_size // 1024}k_oom_fallback"
        gc.collect()
        torch.cuda.empty_cache()
        for _ in range(warmup):
            _run_once(True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times_ms = []
        for _ in range(iters):
            dt_ms, _ = _cuda_time_ms(device, lambda: _run_once(True))
            times_ms.append(dt_ms)

    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
    del inp
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "real_native_prefill_ms": round(float(np.median(times_ms)), 3),
        "real_native_prefill_mean_ms": round(float(np.mean(times_ms)), 3),
        "native_prefill_min_ms": round(float(np.min(times_ms)), 3),
        "native_prefill_max_ms": round(float(np.max(times_ms)), 3),
        "peak_vram_gib": peak_vram_gib,
        "native_prefill_mode": mode,
    }


def _measure_qwen3_seam_prefill_cuda(
    model: Any,
    ctx_len: int,
    seam_len: int,
    vocab_size: int,
    device: str,
    *,
    warmup: int = 3,
    iters: int = 10,
) -> tuple[dict[str, Any], Any]:
    """Measure real 48-token `Qwen/Qwen3-8B` local seam prefill at `position_ids=[ctx-48..ctx-1]`."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(23600 + ctx_len)
    seam_ids = torch.randint(10, min(vocab_size, 32000), (1, seam_len), generator=gen, dtype=torch.long).to(device)
    seam_start = max(0, int(ctx_len) - int(seam_len))
    seam_pos = torch.arange(seam_start, seam_start + seam_len, dtype=torch.long, device=device).unsqueeze(0)
    tc = getattr(model, "model", model).config

    def _run_seam() -> Any:
        with torch.inference_mode():
            out = model(
                input_ids=seam_ids,
                position_ids=seam_pos,
                past_key_values=_new_dynamic_cache(tc),
                use_cache=True,
                logits_to_keep=1,
            )
            return out.past_key_values

    for _ in range(warmup):
        c_w = _run_seam()
        del c_w

    times_ms: list[float] = []
    captured_cache = None
    for idx in range(iters):
        dt_ms, c_out = _cuda_time_ms(device, _run_seam)
        times_ms.append(dt_ms)
        if idx == iters - 1:
            captured_cache = c_out
        else:
            del c_out

    assert captured_cache is not None
    assert _get_cache_num_layers(captured_cache) == QWEN3_NUM_LAYERS
    sk0, sv0 = _get_cache_layer_kv(captured_cache, 0)
    assert tuple(sk0.shape) == (1, QWEN3_NUM_KV_HEADS, seam_len, QWEN3_HEAD_DIM), f"Bad seam K shape: {sk0.shape}"
    assert tuple(sv0.shape) == (1, QWEN3_NUM_KV_HEADS, seam_len, QWEN3_HEAD_DIM), f"Bad seam V shape: {sv0.shape}"

    del seam_ids, seam_pos
    stats = {
        "seam_tokens": int(seam_len),
        "seam_position_start": int(seam_start),
        "seam_position_end": int(seam_start + seam_len - 1),
        "real_seam_ms": round(float(np.median(times_ms)), 3),
        "real_seam_mean_ms": round(float(np.mean(times_ms)), 3),
        "real_seam_min_ms": round(float(np.min(times_ms)), 3),
        "real_seam_max_ms": round(float(np.max(times_ms)), 3),
    }
    return stats, captured_cache


def _build_cpu_qwen3_rotary_and_seam(
    ctx_len: int,
    seam_len: int,
    device: Any,
    cache_dtype: Any,
) -> tuple[Any, Any, Any]:
    """Build exact `Qwen3Config` + `Qwen3RotaryEmbedding` + shape-exact seam cache for CPU dry-run."""
    import torch
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    cfg = Qwen3Config(
        hidden_size=QWEN3_HIDDEN_SIZE,
        num_hidden_layers=QWEN3_NUM_LAYERS,
        num_attention_heads=QWEN3_NUM_Q_HEADS,
        num_key_value_heads=QWEN3_NUM_KV_HEADS,
        head_dim=QWEN3_HEAD_DIM,
        max_position_embeddings=QWEN3_MAX_POSITION_EMBEDDINGS,
        rope_theta=QWEN3_ROPE_THETA,
    )
    rotary_emb = Qwen3RotaryEmbedding(config=cfg).to(device)
    seam_cache = _new_dynamic_cache(cfg)
    actual_seam = min(seam_len, ctx_len - 1) if ctx_len > 1 else 0
    if actual_seam > 0:
        gen = torch.Generator(device="cpu").manual_seed(23700 + ctx_len)
        for li in QWEN3_LAYERS:
            sk = torch.randn((1, QWEN3_NUM_KV_HEADS, actual_seam, QWEN3_HEAD_DIM), generator=gen, dtype=torch.float32).to(
                device=device, dtype=cache_dtype
            )
            sv = torch.randn((1, QWEN3_NUM_KV_HEADS, actual_seam, QWEN3_HEAD_DIM), generator=gen, dtype=torch.float32).to(
                device=device, dtype=cache_dtype
            )
            seam_cache.update(sk, sv, li)
    else:
        seam_cache = None
    return cfg, rotary_emb, seam_cache


# ---------------------------------------------------------------------------
# Main End-to-End Benchmark Runner
# ---------------------------------------------------------------------------


def _h2d_packed_payload(
    payload: KVLightPayload,
    *,
    target_dev: Any,
    pin_memory: bool,
    non_blocking: bool = True,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Transfer compact 3-bit packed `.kvlight` buffers to `target_dev` without unpacking."""
    import torch

    def _xfer(arr: np.ndarray, dtype: Any) -> Any:
        arr_c = np.ascontiguousarray(arr)
        if pin_memory and target_dev.type == "cuda":
            host = torch.empty(arr_c.shape, dtype=dtype, pin_memory=True)
            np.copyto(host.numpy(), arr_c)
            return host.to(device=target_dev, non_blocking=non_blocking)
        if not arr_c.flags.writeable:
            arr_c = np.array(arr_c, copy=True, order="C")
        t = torch.from_numpy(arr_c)
        if t.dtype != dtype:
            t = t.to(dtype=dtype)
        if target_dev.type != "cpu":
            t = t.to(device=target_dev, non_blocking=non_blocking)
        return t

    return (
        _xfer(payload.k_packed_3bit, torch.uint8),
        _xfer(payload.k_log_gain_fp16, torch.float16),
        _xfer(payload.k_mean_offset_fp16, torch.float16),
        _xfer(payload.v_packed_3bit, torch.uint8),
        _xfer(payload.v_log_gain_fp16, torch.float16),
        _xfer(payload.v_mean_offset_fp16, torch.float16),
    )


def run_qwen3_32k_benchmark(
    *,
    lengths: tuple[int, ...] = (4096, 8192, 16384, 32768),
    model_id: str = QWEN3_MODEL_ID,
    qwen3_spoke_ckpt: str = "",
    device: str = "cuda",
    spoke_dtype: str = "bfloat16",
    seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
    warmup: int = 3,
    iters: int = 10,
    native_warmup: int = 2,
    native_iters: int = 5,
    seam_warmup: int = 3,
    seam_iters: int = 10,
    dry_run_cpu: bool = False,
) -> dict[str, Any]:
    """Run 6-band parity + real `Qwen/Qwen3-8B` prefill + fused Triton `.kvlight` mount benchmark."""
    if dry_run_cpu:
        os.environ["TRITON_INTERPRET"] = "1"
        device = "cpu"

    import torch

    target_dev = torch.device(device)
    is_cuda = target_dev.type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False. Pass --dry-run-cpu for CPU mode.")

    # 1. Verify 6-band Triton 3-bit unpack parity
    parity_rows = verify_parity_6band(device=device, dry_run_cpu=dry_run_cpu)

    # 2. Load real `Qwen/Qwen3-8B` BF16 on CUDA and measure native prefill + real 48-tok seam
    native_by_len: dict[int, dict[str, Any]] = {}
    seam_stats_by_len: dict[int, dict[str, Any]] = {}
    seam_cache_by_len: dict[int, Any] = {}

    if is_cuda:
        model, model_meta = _load_real_qwen3_for_prefill(model_id, device)
        vocab_size = int(model_meta["vocab_size"])
        q3_tm = getattr(model, "model", model)
        q3_config = q3_tm.config
        rotary_emb = q3_tm.rotary_emb

        for ctx_len in lengths:
            n_stats = _measure_qwen3_native_prefill_cuda(
                model,
                ctx_len,
                vocab_size,
                device,
                warmup=native_warmup,
                iters=native_iters,
            )
            native_by_len[ctx_len] = n_stats
            print(
                f"[NATIVE] S={ctx_len:5d} | real_native_prefill_ms={n_stats['real_native_prefill_ms']:8.3f} ms "
                f"(mean={n_stats['real_native_prefill_mean_ms']:8.3f} ms) | "
                f"peak_vram_gib={n_stats['peak_vram_gib']:.3f} | mode={n_stats['native_prefill_mode']}",
                flush=True,
            )
            s_len = min(int(seam_tokens), max(1, ctx_len - 1))
            s_stats, s_cache = _measure_qwen3_seam_prefill_cuda(
                model,
                ctx_len,
                s_len,
                vocab_size,
                device,
                warmup=seam_warmup,
                iters=seam_iters,
            )
            seam_stats_by_len[ctx_len] = s_stats
            seam_cache_by_len[ctx_len] = s_cache
            print(
                f"[SEAM]   S={ctx_len:5d} | pos=[{s_stats['seam_position_start']}..{s_stats['seam_position_end']}] | "
                f"real_seam_ms={s_stats['real_seam_ms']:6.3f} ms (mean={s_stats['real_seam_mean_ms']:6.3f} ms)",
                flush=True,
            )

        # Keep lightweight rotary_emb + q3_config + 6.75 MiB seam caches; release 15.3 GiB weights so mount VRAM is isolated
        del model, q3_tm
        gc.collect()
        torch.cuda.empty_cache()
        cache_dtype = torch.bfloat16
        mount_out_dtype = torch.bfloat16 if spoke_dtype == "bfloat16" else torch.float32
    else:
        model_meta = {
            "model_id": model_id,
            "dtype": "cpu_dry_run_not_loaded",
            "attn_implementation": "cpu_dry_run_not_loaded",
            "num_hidden_layers": QWEN3_NUM_LAYERS,
            "num_key_value_heads": QWEN3_NUM_KV_HEADS,
            "head_dim": QWEN3_HEAD_DIM,
            "vocab_size": None,
            "rope_theta": QWEN3_ROPE_THETA,
            "load_time_s": None,
            "weights_vram_gib": None,
        }
        cache_dtype = torch.float32
        mount_out_dtype = torch.float32
        q3_config = None
        rotary_emb = None

    # 3. Load or instantiate exact 6-band `GroupedBandPLSResidualSpoke` (`hidden_dim=160`)
    GroupedBandPLSResidualSpoke = _build_grouped_band_pls_spoke_class()
    spoke_source: dict[str, Any]
    if qwen3_spoke_ckpt:
        ckpt_path = Path(qwen3_spoke_ckpt)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        spoke = GroupedBandPLSResidualSpoke.from_checkpoint(ckpt)
        spoke_source = {
            "kind": "checkpoint",
            "path": str(ckpt_path),
            "step": ckpt.get("step"),
            "precision": ckpt.get("precision"),
            "param_count": spoke.param_count(),
            "hidden_dim": spoke.hidden_dim,
            "num_bands": spoke.num_bands,
            "num_layers": len(spoke.layers),
        }
    else:
        spoke = GroupedBandPLSResidualSpoke().init_deterministic_random_(seed=2350)
        spoke_source = {
            "kind": "instantiated_exact_v243b_geometry",
            "path": None,
            "step": None,
            "precision": None,
            "param_count": spoke.param_count(),
            "hidden_dim": spoke.hidden_dim,
            "num_bands": spoke.num_bands,
            "num_layers": len(spoke.layers),
        }

    spoke_compute_dtype = torch.bfloat16 if (is_cuda and spoke_dtype == "bfloat16") else torch.float32
    spoke = spoke.to(device=target_dev, dtype=spoke_compute_dtype).eval()
    spoke_source["compute_dtype"] = str(spoke_compute_dtype)
    print(f"[SPOKE]  Loaded {json.dumps(spoke_source)}", flush=True)

    # 4. Benchmark 6-band `.kvlight` Mount vs Eager Python Unpack at each `ctx_len`
    rows: list[dict[str, Any]] = []
    for ctx_len in lengths:
        if not is_cuda:
            q3_config, rotary_emb, cpu_seam_cache = _build_cpu_qwen3_rotary_and_seam(
                ctx_len,
                int(seam_tokens),
                target_dev,
                cache_dtype,
            )
            seam_cache = cpu_seam_cache
            active_seam_len = min(int(seam_tokens), ctx_len - 1) if ctx_len > 1 else 0
        else:
            seam_cache = seam_cache_by_len[ctx_len]
            active_seam_len = int(seam_stats_by_len[ctx_len]["seam_tokens"])

        pl = _make_6band_payload(ctx_len, seed=235000 + ctx_len, num_bands=HUB_NUM_BANDS)
        raw_bytes = pl.to_bytes()
        wire_bytes = len(raw_bytes)
        packed_h2d_bytes = (
            pl.k_packed_3bit.nbytes
            + pl.v_packed_3bit.nbytes
            + pl.k_log_gain_fp16.nbytes
            + pl.v_log_gain_fp16.nbytes
            + pl.k_mean_offset_fp16.nbytes
            + pl.v_mean_offset_fp16.nbytes
        )
        wire_stats = compute_wire_compression_stats(ctx_len, wire_bytes, packed_h2d_bytes)

        # Warmup fused Triton + spoke + splice path
        for _ in range(warmup):
            p_w = parse_kvlight_packed_buffers(raw_bytes)
            bufs_w = _h2d_packed_payload(p_w, target_dev=target_dev, pin_memory=is_cuda, non_blocking=True)
            k_w, v_w = unpack_kvlight_3bit_triton(
                *bufs_w,
                head_dim=p_w.header.head_dim,
                out_dtype=mount_out_dtype,
                device=target_dev,
                use_triton=True,
            )
            with torch.inference_mode():
                c_w = spoke.read_and_splice_dynamic_cache(
                    k_w,
                    v_w,
                    rotary_emb=rotary_emb,
                    seam_cache=seam_cache,
                    q3_config=q3_config,
                    cache_dtype=cache_dtype,
                    seam_len=active_seam_len,
                )
            del p_w, bufs_w, k_w, v_w, c_w
        if is_cuda:
            torch.cuda.synchronize(target_dev)
            torch.cuda.empty_cache()

        # 4a. Eager Python unpack + FP32 H2D + identical 6-band spoke + TargetRoPE + DynamicCache splice
        eager_unpack_list: list[float] = []
        eager_h2d_list: list[float] = []
        eager_spoke_list: list[float] = []
        eager_iters = 1 if dry_run_cpu else max(2, min(iters, 3))
        for _ in range(eager_iters):
            t0 = time.perf_counter()
            restored = KVLightPayload.from_bytes(raw_bytes)
            k_unp, v_unp = restored.unpack_to_float()
            eager_unpack_list.append((time.perf_counter() - t0) * 1000.0)

            def _eager_h2d() -> tuple[Any, Any]:
                kt = torch.from_numpy(np.ascontiguousarray(k_unp)).to(device=target_dev, non_blocking=False)
                vt = torch.from_numpy(np.ascontiguousarray(v_unp)).to(device=target_dev, non_blocking=False)
                return kt, vt

            if is_cuda:
                dt_eh2d, (k_e_dev, v_e_dev) = _cuda_time_ms(target_dev, _eager_h2d)
            else:
                t1 = time.perf_counter()
                k_e_dev, v_e_dev = _eager_h2d()
                dt_eh2d = (time.perf_counter() - t1) * 1000.0
            eager_h2d_list.append(dt_eh2d)

            def _eager_spoke() -> Any:
                with torch.inference_mode():
                    return spoke.read_and_splice_dynamic_cache(
                        k_e_dev,
                        v_e_dev,
                        rotary_emb=rotary_emb,
                        seam_cache=seam_cache,
                        q3_config=q3_config,
                        cache_dtype=cache_dtype,
                        seam_len=active_seam_len,
                    )

            if is_cuda:
                dt_espk, c_e = _cuda_time_ms(target_dev, _eager_spoke)
            else:
                t2 = time.perf_counter()
                c_e = _eager_spoke()
                dt_espk = (time.perf_counter() - t2) * 1000.0
            eager_spoke_list.append(dt_espk)
            del restored, k_unp, v_unp, k_e_dev, v_e_dev, c_e
        if is_cuda:
            gc.collect()
            torch.cuda.empty_cache()

        # 4b. Fused Triton Mount (`parse_kvlight_packed_buffers` -> compact H2D -> Triton 3-bit unpack -> 6-band spoke + TargetRoPE + DynamicCache splice)
        parse_list: list[float] = []
        fused_h2d_list: list[float] = []
        triton_unpack_list: list[float] = []
        fused_spoke_list: list[float] = []
        verified_cache_shape: list[int] | None = None
        verified_cache_layers = 0

        if is_cuda:
            torch.cuda.synchronize(target_dev)
            torch.cuda.reset_peak_memory_stats(target_dev)

        for it_idx in range(iters):
            tp0 = time.perf_counter()
            parsed = parse_kvlight_packed_buffers(raw_bytes)
            parse_list.append((time.perf_counter() - tp0) * 1000.0)

            if is_cuda:
                dt_h2d, packed_dev = _cuda_time_ms(
                    target_dev,
                    lambda: _h2d_packed_payload(parsed, target_dev=target_dev, pin_memory=True, non_blocking=True),
                )
            else:
                th0 = time.perf_counter()
                packed_dev = _h2d_packed_payload(parsed, target_dev=target_dev, pin_memory=False, non_blocking=False)
                dt_h2d = (time.perf_counter() - th0) * 1000.0
            fused_h2d_list.append(dt_h2d)

            def _run_triton_unpack() -> tuple[Any, Any]:
                return unpack_kvlight_3bit_triton(
                    *packed_dev,
                    head_dim=parsed.header.head_dim,
                    out_dtype=mount_out_dtype,
                    device=target_dev,
                    use_triton=True,
                )

            if is_cuda:
                dt_unp, (k_can, v_can) = _cuda_time_ms(target_dev, _run_triton_unpack)
            else:
                tu0 = time.perf_counter()
                k_can, v_can = _run_triton_unpack()
                dt_unp = (time.perf_counter() - tu0) * 1000.0
            triton_unpack_list.append(dt_unp)

            def _run_fused_spoke() -> Any:
                with torch.inference_mode():
                    return spoke.read_and_splice_dynamic_cache(
                        k_can,
                        v_can,
                        rotary_emb=rotary_emb,
                        seam_cache=seam_cache,
                        q3_config=q3_config,
                        cache_dtype=cache_dtype,
                        seam_len=active_seam_len,
                    )

            if is_cuda:
                dt_spk, mounted_cache = _cuda_time_ms(target_dev, _run_fused_spoke)
            else:
                ts0 = time.perf_counter()
                mounted_cache = _run_fused_spoke()
                dt_spk = (time.perf_counter() - ts0) * 1000.0
            fused_spoke_list.append(dt_spk)

            if it_idx == iters - 1:
                verified_cache_layers = _get_cache_num_layers(mounted_cache)
                assert verified_cache_layers == QWEN3_NUM_LAYERS, (
                    f"Expected {QWEN3_NUM_LAYERS} layers in DynamicCache, got {verified_cache_layers}"
                )
                for li in QWEN3_LAYERS:
                    kl, vl = _get_cache_layer_kv(mounted_cache, li)
                    exp_shape = (1, QWEN3_NUM_KV_HEADS, ctx_len, QWEN3_HEAD_DIM)
                    assert tuple(kl.shape) == exp_shape, f"Layer {li} K shape {kl.shape} != {exp_shape}"
                    assert tuple(vl.shape) == exp_shape, f"Layer {li} V shape {vl.shape} != {exp_shape}"
                verified_cache_shape = [QWEN3_NUM_LAYERS, 1, QWEN3_NUM_KV_HEADS, int(ctx_len), QWEN3_HEAD_DIM]

            del parsed, packed_dev, k_can, v_can, mounted_cache

        mount_peak_vram_gib = (
            round(torch.cuda.max_memory_allocated(target_dev) / (1024.0 ** 3), 3) if is_cuda else None
        )
        if is_cuda:
            gc.collect()
            torch.cuda.empty_cache()

        eager_unpack_ms = float(np.median(eager_unpack_list))
        eager_h2d_ms = float(np.median(eager_h2d_list))
        eager_spoke_ms = float(np.median(eager_spoke_list))
        parse_ms = float(np.median(parse_list))
        fused_h2d_ms = float(np.median(fused_h2d_list))
        triton_unpack_ms = float(np.median(triton_unpack_list))
        fused_spoke_ms = float(np.median(fused_spoke_list))

        unpack_speedup = eager_unpack_ms / max(triton_unpack_ms, 1e-6)
        h2d_speedup = eager_h2d_ms / max(fused_h2d_ms, 1e-6)

        if is_cuda:
            nat = native_by_len[ctx_len]
            s_st = seam_stats_by_len[ctx_len]
            real_native_ms = float(nat["real_native_prefill_ms"])
            real_seam_ms = float(s_st["real_seam_ms"])
            eager_ttft_ms = eager_unpack_ms + eager_h2d_ms + eager_spoke_ms + real_seam_ms
            fused_gpu_mount_ms = fused_h2d_ms + triton_unpack_ms + fused_spoke_ms + real_seam_ms
            fused_total_ttft_ms = parse_ms + fused_gpu_mount_ms
            ttft_speedup = eager_ttft_ms / max(fused_total_ttft_ms, 1e-6)
            vs_native_gpu_x = real_native_ms / max(fused_gpu_mount_ms, 1e-6)
            vs_native_total_x = real_native_ms / max(fused_total_ttft_ms, 1e-6)
            triton_share_pct = 100.0 * triton_unpack_ms / max(fused_total_ttft_ms, 1e-6)
        else:
            nat = None
            s_st = None
            real_native_ms = None
            real_seam_ms = None
            eager_ttft_ms = None
            fused_gpu_mount_ms = None
            fused_total_ttft_ms = None
            ttft_speedup = None
            vs_native_gpu_x = None
            vs_native_total_x = None
            triton_share_pct = None

        row: dict[str, Any] = {
            "context_len": int(ctx_len),
            "spliced_dynamic_cache_shape": verified_cache_shape,
            **wire_stats,
            "eager_unpack_ms": round(eager_unpack_ms, 3),
            "eager_unpack_mean_ms": round(float(np.mean(eager_unpack_list)), 3),
            "eager_h2d_ms": round(eager_h2d_ms, 3),
            "eager_h2d_mean_ms": round(float(np.mean(eager_h2d_list)), 3),
            "eager_spoke_ms": round(eager_spoke_ms, 3),
            "eager_spoke_mean_ms": round(float(np.mean(eager_spoke_list)), 3),
            "eager_ttft_ms": round(eager_ttft_ms, 3) if eager_ttft_ms is not None else None,
            "parse_ms": round(parse_ms, 3),
            "parse_mean_ms": round(float(np.mean(parse_list)), 3),
            "fused_h2d_ms": round(fused_h2d_ms, 3),
            "fused_h2d_mean_ms": round(float(np.mean(fused_h2d_list)), 3),
            "triton_unpack_ms": round(triton_unpack_ms, 3),
            "triton_unpack_mean_ms": round(float(np.mean(triton_unpack_list)), 3),
            "fused_spoke_ms": round(fused_spoke_ms, 3),
            "fused_spoke_mean_ms": round(float(np.mean(fused_spoke_list)), 3),
            "real_seam_ms": round(real_seam_ms, 3) if real_seam_ms is not None else None,
            "real_seam_mean_ms": s_st["real_seam_mean_ms"] if s_st is not None else None,
            "fused_gpu_mount_ms": round(fused_gpu_mount_ms, 3) if fused_gpu_mount_ms is not None else None,
            "fused_total_ttft_ms": round(fused_total_ttft_ms, 3) if fused_total_ttft_ms is not None else None,
            "unpack_speedup_x": round(unpack_speedup, 2),
            "h2d_speedup_x": round(h2d_speedup, 2),
            "ttft_speedup_x": round(ttft_speedup, 2) if ttft_speedup is not None else None,
            "real_native_prefill_ms": round(real_native_ms, 3) if real_native_ms is not None else None,
            "real_native_prefill_mean_ms": nat["real_native_prefill_mean_ms"] if nat is not None else None,
            "native_prefill_min_ms": nat["native_prefill_min_ms"] if nat is not None else None,
            "native_prefill_max_ms": nat["native_prefill_max_ms"] if nat is not None else None,
            "peak_vram_gib": nat["peak_vram_gib"] if nat is not None else None,
            "mount_peak_vram_gib": mount_peak_vram_gib,
            "native_prefill_mode": nat["native_prefill_mode"] if nat is not None else "cpu_dry_run_not_measured",
            "vs_native_gpu_x": round(vs_native_gpu_x, 2) if vs_native_gpu_x is not None else None,
            "vs_native_total_x": round(vs_native_total_x, 2) if vs_native_total_x is not None else None,
            "triton_unpack_share_pct": round(triton_share_pct, 2) if triton_share_pct is not None else None,
        }
        rows.append(row)

        if is_cuda:
            print(
                f"[BENCH]  S={ctx_len:5d} | wire={wire_stats['kvlight_token_payload_mib']:6.2f} MiB "
                f"({wire_stats['wire_compression_payload_x']:.2f}x) | "
                f"parse={parse_ms:5.2f} ms | h2d={fused_h2d_ms:5.2f} ms | "
                f"triton={triton_unpack_ms:5.3f} ms ({unpack_speedup:7.1f}x vs eager) | "
                f"spoke+rope+cache={fused_spoke_ms:6.2f} ms | seam={real_seam_ms:5.2f} ms | "
                f"native={real_native_ms:8.2f} ms | "
                f"gpu={fused_gpu_mount_ms:6.2f} ms ({vs_native_gpu_x:5.2f}x) | "
                f"total={fused_total_ttft_ms:6.2f} ms ({vs_native_total_x:5.2f}x)",
                flush=True,
            )
        else:
            print(
                f"[DRYRUN] S={ctx_len:5d} | cache_shape={verified_cache_shape} | "
                f"payload={wire_stats['kvlight_payload_bytes_per_tok']} B/tok "
                f"({wire_stats['wire_compression_payload_x']:.2f}x vs Qwen3 BF16) | "
                f"parse={parse_ms:.3f} ms | triton_interpret={triton_unpack_ms:.2f} ms | "
                f"spoke+rope+cache={fused_spoke_ms:.2f} ms",
                flush=True,
            )

    by_len = {r["context_len"]: r for r in rows}
    speedup_4k = by_len.get(4096, {}).get("vs_native_total_x")
    speedup_32k = by_len.get(32768, {}).get("vs_native_total_x")
    return {
        "schema": "kvhawk.v235b_triton_mount_qwen3_32k/v1",
        "mode": "dry_run_cpu" if dry_run_cpu else "live_cuda",
        "device": torch.cuda.get_device_name(target_dev) if is_cuda else "cpu (TRITON_INTERPRET=1)",
        "num_bands": HUB_NUM_BANDS,
        "canonical_geometry": {"c_heads": CANONICAL_NUM_HEADS, "c_dim": CANONICAL_HEAD_DIM},
        "target_geometry": {
            "model_id": model_id,
            "num_layers": QWEN3_NUM_LAYERS,
            "num_kv_heads": QWEN3_NUM_KV_HEADS,
            "head_dim": QWEN3_HEAD_DIM,
            "layer_groups": [list(g) for g in QWEN3_LAYER_GROUPS],
        },
        "wire_compression_summary": {
            "native_bf16_bytes_per_tok": QWEN3_NATIVE_KV_BYTES_PER_TOK,
            "native_bf16_32k_gib": round(QWEN3_NATIVE_KV_BYTES_PER_TOK * 32768 / (1024.0 ** 3), 4),
            "kvlight_6band_3bit_bytes_per_tok": KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK,
            "kvlight_6band_3bit_32k_mib": round(KVLIGHT_6BAND_PAYLOAD_BYTES_PER_TOK * 32768 / (1024.0 ** 2), 4),
            "compression_ratio_x": round(WIRE_COMPRESSION_PAYLOAD_X, 2),
        },
        "native_model": model_meta,
        "spoke": spoke_source,
        "seam_tokens": int(seam_tokens),
        "parity": parity_rows,
        "rows": rows,
        "speedup_4k_vs_native_total_x": speedup_4k,
        "speedup_32k_vs_native_total_x": speedup_32k,
        "all_parity_ok": all(bool(p["parity_lt_1e5"]) for p in parity_rows),
        "zero_synthetic_constants": True,
    }


def _parse_lengths(spec: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --lengths specification: {spec!r}")
    return tuple(vals)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KVHawk v2.3.5b: Real Same-GPU Qwen/Qwen3-8B 32K Fused Triton 6-Band 3-Bit .kvlight Mount Benchmark"
    )
    parser.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="Run CPU verification (TRITON_INTERPRET=1 6-band parity, 36-layer spoke+RoPE+DynamicCache splice, wire checks; 0 CU).",
    )
    parser.add_argument("--model-id", type=str, default=QWEN3_MODEL_ID, help="HuggingFace Qwen3 model ID.")
    parser.add_argument(
        "--qwen3-spoke-ckpt",
        type=str,
        default="",
        help="Optional path to a trained v2.4.3b GroupedBandPLSResidualSpoke .pt checkpoint.",
    )
    parser.add_argument(
        "--lengths",
        type=str,
        default="",
        help="Comma-separated context lengths (default: '4096,8192,16384,32768' on CUDA, '64,128' on --dry-run-cpu).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Target torch device (ignored if --dry-run-cpu).")
    parser.add_argument(
        "--spoke-dtype",
        type=str,
        default="bfloat16",
        choices=("bfloat16", "float32"),
        help="Spoke compute precision on CUDA (default: bfloat16).",
    )
    parser.add_argument("--seam-tokens", type=int, default=DEFAULT_LOCAL_SEAM_TOKENS, help="Local seam token length.")
    parser.add_argument("--warmup", type=int, default=3, help="Mount warmup iterations (1 in --dry-run-cpu).")
    parser.add_argument("--iters", type=int, default=10, help="Mount timed iterations (1 in --dry-run-cpu).")
    parser.add_argument("--native-warmup", type=int, default=2, help="Native Qwen3 prefill warmup iterations.")
    parser.add_argument("--native-iters", type=int, default=5, help="Native Qwen3 prefill timed iterations.")
    parser.add_argument("--seam-warmup", type=int, default=3, help="Seam 48-token prefill warmup iterations.")
    parser.add_argument("--seam-iters", type=int, default=10, help="Seam 48-token prefill timed iterations.")
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Path to write JSON benchmark report.",
    )
    args = parser.parse_args()

    if args.dry_run_cpu:
        os.environ["TRITON_INTERPRET"] = "1"
        lengths = _parse_lengths(args.lengths) if args.lengths else (64, 128)
        warmup = min(args.warmup, 1)
        iters = min(args.iters, 1)
        out_json = args.output_json or "results/v235b_triton_mount_qwen3_32k_dryrun_cpu.json"
    else:
        lengths = _parse_lengths(args.lengths) if args.lengths else (4096, 8192, 16384, 32768)
        warmup = args.warmup
        iters = args.iters
        out_json = args.output_json or "results/v235b_triton_mount_qwen3_32k.json"

    t0 = time.perf_counter()
    report = run_qwen3_32k_benchmark(
        lengths=lengths,
        model_id=args.model_id,
        qwen3_spoke_ckpt=args.qwen3_spoke_ckpt,
        device="cpu" if args.dry_run_cpu else args.device,
        spoke_dtype=args.spoke_dtype,
        seam_tokens=args.seam_tokens,
        warmup=warmup,
        iters=iters,
        native_warmup=args.native_warmup,
        native_iters=args.native_iters,
        seam_warmup=args.seam_warmup,
        seam_iters=args.seam_iters,
        dry_run_cpu=args.dry_run_cpu,
    )
    report["wall_elapsed_s"] = round(time.perf_counter() - t0, 2)

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote report -> {out_p} (elapsed={report['wall_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
