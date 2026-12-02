#!/usr/bin/env python3
"""KVHawk v1.1.0 Play 3 — Live GPU 3-Arm Proof:
Multimodal `.kvimage` Cartridges (`Qwen/Qwen2.5-VL-7B-Instruct`, 2D/M-RoPE Decoupled Vision + Code State).

Workload:
  - 12 crisp, high-contrast synthetic UI/dashboard/terminal screenshots (560x336 -> 1x12x20 = 240
    visual patch tokens + 2 vision delimiters = 242 visual tokens each) paired with mounted
    `kvhawk` repository code context (~2,048 tokens).
  - 6 Visual-QA probes (exact hex codes, latencies, build IDs, VRAM bars, MAC alerts, bus speeds)
    + 6 Mixed Visual+Code QA probes (combining visual tokens from the screenshot with exact symbols
    from mounted `kvhawk` code blocks, including across a mid-session code edit that shifts `t_offset`).

3-Arm Live GPU Comparison:
  - Arm A (Lossless BF16 Full Re-Encode):
      Re-runs the ViT vision encoder (`model.visual`) + full BF16 prefill of `[code + image + question]`
      on every reload / code edit.
  - Arm B (Uncentered 3-Bit / Naive Post-RoPE Control):
      Quantizes post-M-RoPE visual K/V WITHOUT `k_proj.bias` centering at `t_origin = 0` and splices
      it naively after the code prefix at `t_offset` WITHOUT decoupled M-RoPE relocation.
  - Arm C (KVHawk 3-Bit Pre-M-RoPE Multimodal `.kvimage` Cartridges):
      Content-addressed `b"KVMM"` 3-bit cartridges authenticated with `BLAKE2b-256` BlockJack MACs:
        1. Skips the ViT vision encoder completely (`0.00 ms` vision encode on reload!),
        2. Dequantizes bias-centered 3-bit Pre-M-RoPE K, restores `+ k_proj.bias`, applies decoupled
           3D M-RoPE shift `(t_rel + t_offset, h_rel + t_offset, w_rel + t_offset)` preserving
           100% of relative 2D `(h, w)` spatial geometry,
        3. Restores RoPE-free 3-bit V with zero rotary compute,
        4. Leaves mounted code `.kvimage` blocks 100% intact (`0` code-KV invalidation!).
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import statistics
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1] if (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists() else Path.cwd()
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from kvhawk.multimodal_kvimage import (
    KVMM_MAGIC,
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
    QWEN25_VL_7B_HEAD_DIM,
    QWEN25_VL_7B_KV_HEADS,
    QWEN25_VL_7B_LAYERS,
    QWEN25_VL_7B_MROPE_SECTION,
    QWEN25_VL_7B_ROPE_THETA,
    MultimodalBlockJackError,
    MultimodalBlockJackGuard,
    MultimodalKVImageCartridge,
    MultimodalKVImageStore,
    build_visual_mrope_deltas,
    compute_kv_byte_accounting,
    mint_multimodal_cartridge,
    relocate_mrope_positions,
    sha256_bytes,
    unpack_multimodal_cartridge,
    verify_spatial_grid_invariance,
)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
IMG_WIDTH = 560   # 20 * 28 -> W_grid = 20
IMG_HEIGHT = 336  # 12 * 28 -> H_grid = 12


# ---------------------------------------------------------------------------
# 12 Multimodal Probes (6 Visual-QA + 6 Mixed Visual+Code QA)
# ---------------------------------------------------------------------------

MULTIMODAL_PROBES: list[dict[str, Any]] = [
    # --- 6 Visual-QA Probes ---
    {
        "probe_id": "vis_00",
        "kind": "visual_qa",
        "turn_phase": "base_code",
        "title": "TERMINAL CRASH DUMP // nvme_pager.cpp",
        "badge": "FATAL",
        "badge_color": "#EF4444",
        "lines": [
            "HOST: kvhawk-edge-04   PID: 48192",
            "MODULE: nvme_pager.cpp : line 418",
            "ERROR CODE: ERR-0x7F4A",
            "STATUS: DMA_RING_OVERFLOW",
            "ACTION: DRAIN_SLAB_QUEUE",
        ],
        "question": "Looking at the terminal screenshot, what is the exact ERROR CODE shown? Reply with ONLY the code.",
        "expected_tokens": ["ERR-0x7F4A"],
    },
    {
        "probe_id": "vis_01",
        "kind": "visual_qa",
        "turn_phase": "base_code",
        "title": "GRAFANA TELEMETRY // GPU-NODE-09",
        "badge": "LIVE",
        "badge_color": "#22C55E",
        "lines": [
            "CLUSTER: PROD-US-WEST-2",
            "NODE ID: GPU-NODE-09",
            "PEAK P99 LATENCY: 418.6 ms",
            "ACTIVE TENANTS: 14",
            "KV CACHE HIT RATE: 98.4%",
        ],
        "question": "Looking at the Grafana telemetry screenshot, what is the exact PEAK P99 LATENCY value? Reply concisely.",
        "expected_tokens": ["418.6"],
    },
    {
        "probe_id": "vis_02",
        "kind": "visual_qa",
        "turn_phase": "base_code",
        "title": "CI/CD PIPELINE // kvhawk-internal",
        "badge": "FAILED",
        "badge_color": "#F97316",
        "lines": [
            "PIPELINE JOB: BUILD-8842",
            "BRANCH: feat/v110-play3",
            "FAILED STEP: triton_kernel_verify",
            "PRIMARY BUTTON: [ RETRY_SHARD ]",
            "DURATION: 04m 19s",
        ],
        "question": "Looking at the CI/CD pipeline screenshot, what is the exact PIPELINE JOB ID? Reply concisely.",
        "expected_tokens": ["BUILD-8842"],
    },
    {
        "probe_id": "vis_03",
        "kind": "visual_qa",
        "turn_phase": "edited_code",
        "title": "HBM MEMORY PROFILER // A100-40GB",
        "badge": "PROFILE",
        "badge_color": "#38BDF8",
        "lines": [
            "POOL NAME: KV_SLAB_POOL",
            "PEAK VRAM USAGE: 19.4 GB",
            "3-BIT COMPRESSION: 5.12x",
            "FREE HEADROOM: 20.6 GB",
            "FRAGMENTATION: 0.00%",
        ],
        "bar_chart": [("WEIGHTS", 0.42), ("KV_SLAB_POOL", 0.85), ("SCRATCH", 0.18)],
        "question": "Looking at the HBM memory profiler screenshot, what is the exact PEAK VRAM USAGE? Reply concisely.",
        "expected_tokens": ["19.4"],
    },
    {
        "probe_id": "vis_04",
        "kind": "visual_qa",
        "turn_phase": "edited_code",
        "title": "BLOCKJACK SECURITY AUDIT // BLAKE2B-256",
        "badge": "ALERT",
        "badge_color": "#EF4444",
        "lines": [
            "TENANT: ORG-DELTA",
            "ALERT SIGNATURE: MAC-FAULT-319",
            "VECTOR: 1-BIT PAYLOAD FLIP",
            "QUARANTINE: ENFORCED",
            "CODE KV INVALIDATED: 0",
        ],
        "question": "Looking at the BlockJack security audit screenshot, what is the exact ALERT SIGNATURE? Reply concisely.",
        "expected_tokens": ["MAC-FAULT-319"],
    },
    {
        "probe_id": "vis_05",
        "kind": "visual_qa",
        "turn_phase": "edited_code",
        "title": "ARCHITECTURE TOPOLOGY // NVLINK-C2C",
        "badge": "SYNC",
        "badge_color": "#A855F7",
        "lines": [
            "INTERCONNECT: NVLINK-C2C",
            "MEASURED THROUGHPUT: 64.2 GB/s",
            "VISUAL CARTRIDGE FORMAT: KVMM-v1",
            "VIT RE-ENCODE ON RELOAD: 0.00 ms",
            "M-ROPE GRID: 1 x 12 x 20",
        ],
        "question": "Looking at the architecture topology screenshot, what is the exact MEASURED THROUGHPUT? Reply concisely.",
        "expected_tokens": ["64.2"],
    },
    # --- 6 Mixed Visual+Code QA Probes (require BOTH screenshot + mounted code block!) ---
    {
        "probe_id": "mix_06",
        "kind": "mixed_visual_code_qa",
        "turn_phase": "base_code",
        "title": "ALERT PANEL // WAL COMPACTOR",
        "badge": "WARN",
        "badge_color": "#EAB308",
        "lines": [
            "INCIDENT ID: INC-4091",
            "TARGET MODULE: kv_wal_compactor.py",
            "RETRY COUNT: 7",
            "CHECK MOUNTED CODE FOR HANDLER_CODE",
        ],
        "code_module": "kv_wal_compactor.py",
        "code_key": "HANDLER_CODE",
        "code_val": "WAL-904",
        "question": (
            "From the screenshot, state the INCIDENT ID, and from the mounted code block for that "
            "TARGET MODULE, state its exact HANDLER_CODE."
        ),
        "expected_tokens": ["INC-4091", "WAL-904"],
    },
    {
        "probe_id": "mix_07",
        "kind": "mixed_visual_code_qa",
        "turn_phase": "base_code",
        "title": "TERMINAL TRACE // ROPE CALIBRATOR",
        "badge": "TRACE",
        "badge_color": "#38BDF8",
        "lines": [
            "DRIFT EVENT: DRIFT-612",
            "TARGET MODULE: rope_calibrator.py",
            "OFFSET SHIFT: +2048",
            "CHECK MOUNTED CODE FOR CALIBRATION_TAG",
        ],
        "code_module": "rope_calibrator.py",
        "code_key": "CALIBRATION_TAG",
        "code_val": "PHASE-734",
        "question": (
            "From the screenshot, state the DRIFT EVENT, and from the mounted code block for that "
            "TARGET MODULE, state its exact CALIBRATION_TAG."
        ),
        "expected_tokens": ["DRIFT-612", "PHASE-734"],
    },
    {
        "probe_id": "mix_08",
        "kind": "mixed_visual_code_qa",
        "turn_phase": "base_code",
        "title": "CLUSTER TOPOLOGY // SLAB ALLOCATOR",
        "badge": "OK",
        "badge_color": "#22C55E",
        "lines": [
            "ACTIVE SHARD: SHARD-44B",
            "TARGET MODULE: slab_allocator.py",
            "PAGE SIZE: 64 KiB",
            "CHECK MOUNTED CODE FOR SLAB_MAGIC",
        ],
        "code_module": "slab_allocator.py",
        "code_key": "SLAB_MAGIC",
        "code_val": "0x5A1B",
        "question": (
            "From the screenshot, state the ACTIVE SHARD, and from the mounted code block for that "
            "TARGET MODULE, state its exact SLAB_MAGIC."
        ),
        "expected_tokens": ["SHARD-44B", "0x5A1B"],
    },
    {
        "probe_id": "mix_09",
        "kind": "mixed_visual_code_qa",
        "turn_phase": "edited_code",
        "title": "LATENCY HISTOGRAM // PAGE_IN ROUTE",
        "badge": "SPIKE",
        "badge_color": "#F97316",
        "lines": [
            "SPIKE CODE: SPK-771",
            "TARGET MODULE: page_router.py",
            "ENDPOINT: /v1/kv/page_in",
            "CHECK MOUNTED CODE FOR ROUTE_OWNER",
        ],
        "code_module": "page_router.py",
        "code_key": "ROUTE_OWNER",
        "code_val": "DAEMON-V3",
        "question": (
            "From the screenshot, state the SPIKE CODE, and from the mounted code block for that "
            "TARGET MODULE, state its exact ROUTE_OWNER."
        ),
        "expected_tokens": ["SPK-771", "DAEMON-V3"],
    },
    {
        "probe_id": "mix_10",
        "kind": "mixed_visual_code_qa",
        "turn_phase": "edited_code",
        "title": "CANARY ROLLBACK // BLOCKJACK GUARD",
        "badge": "LOCK",
        "badge_color": "#EF4444",
        "lines": [
            "CANARY REV: REV-5509",
            "TARGET MODULE: blockjack_guard.py",
            "POLICY: STRICT_MAC",
            "CHECK MOUNTED CODE FOR GUARD_CIPHER",
        ],
        "code_module": "blockjack_guard.py",
        "code_key": "GUARD_CIPHER",
        "code_val": "BLAKE2B-256",
        "question": (
            "From the screenshot, state the CANARY REV, and from the mounted code block for that "
            "TARGET MODULE, state its exact GUARD_CIPHER."
        ),
        "expected_tokens": ["REV-5509", "BLAKE2B-256"],
    },
    {
        "probe_id": "mix_11",
        "kind": "mixed_visual_code_qa",
        "turn_phase": "edited_code",
        "title": "KERNEL PROFILER // M-ROPE RELOCATOR",
        "badge": "FAST",
        "badge_color": "#22C55E",
        "lines": [
            "KERNEL ID: TRITON-K88",
            "TARGET MODULE: mrope_relocator.py",
            "SPATIAL DRIFT: 0.000",
            "CHECK MOUNTED CODE FOR MROPE_SPEC",
        ],
        "code_module": "mrope_relocator.py",
        "code_key": "MROPE_SPEC",
        "code_val": "SEC-16-24-24",
        "question": (
            "From the screenshot, state the KERNEL ID, and from the mounted code block for that "
            "TARGET MODULE, state its exact MROPE_SPEC."
        ),
        "expected_tokens": ["TRITON-K88", "SEC-16-24-24"],
    },
]


# ---------------------------------------------------------------------------
# Crisp High-Contrast PIL Screenshot Renderer
# ---------------------------------------------------------------------------


def _load_pil_font(size: int) -> Any:
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
    ]
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_probe_screenshot(probe: dict[str, Any]) -> tuple[Any, bytes]:
    """Render a crisp 560x336 high-contrast UI/terminal screenshot and return `(PIL.Image, png_bytes)`."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (IMG_WIDTH, IMG_HEIGHT), "#0B1120")
    draw = ImageDraw.Draw(img)

    font_title = _load_pil_font(18)
    font_badge = _load_pil_font(16)
    font_body = _load_pil_font(20)

    # Outer border & header bar
    draw.rectangle([6, 6, IMG_WIDTH - 7, IMG_HEIGHT - 7], outline="#334155", width=2)
    draw.rectangle([8, 8, IMG_WIDTH - 9, 54], fill="#1E293B")
    draw.text((18, 20), str(probe["title"]), fill="#F8FAFC", font=font_title)

    # Status badge
    badge_text = str(probe.get("badge", "INFO"))
    badge_color = str(probe.get("badge_color", "#38BDF8"))
    draw.rounded_rectangle([IMG_WIDTH - 108, 15, IMG_WIDTH - 16, 47], radius=6, fill=badge_color)
    draw.text((IMG_WIDTH - 96, 22), badge_text, fill="#0B1120", font=font_badge)

    # Body panel
    y = 74
    for idx, line in enumerate(probe["lines"]):
        color = "#FACC15" if idx in (0, 1, 2) else "#E2E8F0"
        draw.text((22, y), str(line), fill=color, font=font_body)
        y += 40

    # Optional bar chart strip at bottom
    if "bar_chart" in probe:
        bx = 22
        by = IMG_HEIGHT - 56
        for label, frac in probe["bar_chart"]:
            bw = int(145 * float(frac))
            draw.rectangle([bx, by, bx + 150, by + 22], fill="#1E293B", outline="#475569")
            draw.rectangle([bx + 2, by + 2, bx + 2 + bw, by + 20], fill="#38BDF8")
            bx += 172

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return img, buf.getvalue()


# ---------------------------------------------------------------------------
# Mounted Repo Code Context Builder (Turn 1 Base + Turn 2 Mutated Code Edit)
# ---------------------------------------------------------------------------


def build_mounted_code_context(src_dir: Path, *, target_chars: int = 5800) -> tuple[str, str]:
    """Return `(base_code_text, edit_delta_text)`:
      - `base_code_text`: real `kvhawk` repo snippets + module registry for Turn 1.
      - `edit_delta_text`: mutated code block appended in Turn 2 (shifting `t_offset`!).
    """
    registry_lines = ["# === MOUNTED KVHAWK MODULE CONFIG REGISTRY (BASE) ==="]
    for p in MULTIMODAL_PROBES:
        if p["kind"] == "mixed_visual_code_qa" and p["turn_phase"] == "base_code":
            registry_lines.append(
                f"# FILE: {p['code_module']}\n{p['code_key']} = \"{p['code_val']}\"\n"
            )
    header = "\n".join(registry_lines) + "\n\n"

    chunks = [header]
    total = len(header)
    for fn in ("multimodal_kvimage.py", "cow_fork_kv.py", "kv_block_guard.py"):
        fp = src_dir / fn
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")[:2200]
            block = f"# === REPO FILE: src/kvhawk/{fn} ===\n{txt}\n\n"
            chunks.append(block)
            total += len(block)
            if total >= target_chars:
                break
    base_code = "".join(chunks)

    edit_lines = [
        "\n# === TURN-2 LIVE CODE EDIT DELTA (NEW/MUTATED MODULES) ===",
        "# Added after Turn-1; visual cartridges reload at shifted t_offset with 0.00 ms ViT re-encode!",
    ]
    for p in MULTIMODAL_PROBES:
        if p["kind"] == "mixed_visual_code_qa" and p["turn_phase"] == "edited_code":
            edit_lines.append(
                f"# FILE: {p['code_module']}\n{p['code_key']} = \"{p['code_val']}\"\n"
            )
    edit_delta = "\n".join(edit_lines) + "\n"
    return base_code, edit_delta


def _answer_matches(prediction: str, expected_tokens: list[str]) -> bool:
    pred_up = str(prediction).upper()
    return all(tok.upper() in pred_up for tok in expected_tokens)


# ---------------------------------------------------------------------------
# GPU Helpers for Qwen2.5-VL-7B-Instruct (Transformers 4.49 - 4.55+ Compatible)
# ---------------------------------------------------------------------------


def _resolve_qwen25vl_components(model: Any) -> tuple[Any, Any, list[Any]]:
    """Return `(visual_encoder, language_model, decoder_layers)` across transformers versions."""
    visual = getattr(model, "visual", None)
    if visual is None and hasattr(model, "model"):
        visual = getattr(model.model, "visual", None)
    lm = getattr(model, "model", model)
    if hasattr(lm, "language_model"):
        lm = lm.language_model
    layers = list(lm.layers)
    if visual is None:
        raise RuntimeError("Could not locate `visual` encoder on Qwen2.5-VL model.")
    return visual, lm, layers


def _compute_mrope_cos_sin_torch(
    position_ids_3d: Any,  # [3, 1, L] long on CUDA
    *,
    head_dim: int = QWEN25_VL_7B_HEAD_DIM,
    rope_theta: float = QWEN25_VL_7B_ROPE_THETA,
    mrope_section: tuple[int, int, int] = QWEN25_VL_7B_MROPE_SECTION,
) -> tuple[Any, Any]:
    """Exact Qwen2.5-VL M-RoPE `(cos, sin)` on CUDA `[1, 1, L, D]` in float32."""
    import torch

    device = position_ids_3d.device
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
    )  # [D/2]
    # [3, 1, L, D/2]
    freqs = position_ids_3d.float().unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)
    emb = torch.cat([freqs, freqs], dim=-1)  # [3, 1, L, D]
    cos_3d = emb.cos()
    sin_3d = emb.sin()

    sections = list(mrope_section) * 2
    cos_parts = [m[i % 3] for i, m in enumerate(cos_3d.split(sections, dim=-1))]
    sin_parts = [m[i % 3] for i, m in enumerate(sin_3d.split(sections, dim=-1))]
    cos = torch.cat(cos_parts, dim=-1).unsqueeze(1)  # [1, 1, L, D]
    sin = torch.cat(sin_parts, dim=-1).unsqueeze(1)  # [1, 1, L, D]
    return cos, sin


def _apply_mrope_torch(k_pre: Any, cos: Any, sin: Any) -> Any:
    import torch

    half = k_pre.shape[-1] // 2
    k_rot = torch.cat([-k_pre[..., half:], k_pre[..., :half]], dim=-1)
    return (k_pre * cos) + (k_rot * sin)


def _quantize_dequantize_3bit_torch_uncentered(x: Any) -> Any:
    """Fast GPU 3-bit Lloyd-Max round-trip WITHOUT bias centering (for Arm B control)."""
    import torch

    xf = x.float()
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + 1e-12)
    scales = torch.clamp(rms, min=1e-6).to(torch.float16).float()
    x_norm = xf / scales
    thresh = torch.tensor(LLOYD_MAX_3BIT_THRESHOLDS, device=x.device, dtype=torch.float32)
    cents = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, device=x.device, dtype=torch.float32)
    idx = torch.bucketize(x_norm, thresh)
    return (cents[idx] * scales).to(x.dtype)


def _dequantize_3bit_cartridge_to_gpu_kv(
    cart: MultimodalKVImageCartridge,
    *,
    t_offset: int,
    k_biases_gpu: list[Any],
    v_biases_gpu: list[Any],
    device: Any,
    dtype: Any,
) -> tuple[list[tuple[Any, Any]], int, float]:
    """Dequantize a `b"KVMM"` 3-bit Pre-M-RoPE cartridge onto CUDA & apply decoupled 3D M-RoPE."""
    import torch
    from kvhawk.multimodal_kvimage import unpack_3bit_indices

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    hdr = cart.header
    relocated = relocate_mrope_positions(cart.delta_pos_3d, t_offset)
    pos_3d = torch.from_numpy(relocated).to(device=device, dtype=torch.long).unsqueeze(1)  # [3, 1, L_vis]
    cos, sin = _compute_mrope_cos_sin_torch(
        pos_3d,
        head_dim=hdr.head_dim,
        rope_theta=hdr.rope_theta,
        mrope_section=hdr.mrope_section,
    )

    # Unpack 3-bit indices -> GPU float32 centroids
    k_idx = torch.from_numpy(unpack_3bit_indices(cart.k_packed, hdr.head_dim)).to(device=device, dtype=torch.long)
    v_idx = torch.from_numpy(unpack_3bit_indices(cart.v_packed, hdr.head_dim)).to(device=device, dtype=torch.long)
    k_sc = torch.from_numpy(cart.k_scales).to(device=device, dtype=torch.float32)
    v_sc = torch.from_numpy(cart.v_scales).to(device=device, dtype=torch.float32)
    cents = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, device=device, dtype=torch.float32)

    kv_layers: list[tuple[Any, Any]] = []
    with torch.inference_mode():
        for li in range(hdr.n_layers):
            k_pre = cents[k_idx[li]] * k_sc[li]  # [H_kv, L_vis, D]
            k_pre = k_pre.unsqueeze(0)           # [1, H_kv, L_vis, D]
            kb = k_biases_gpu[li]
            if kb is not None:
                k_pre = k_pre + kb.float()
            k_roped = _apply_mrope_torch(k_pre, cos, sin).to(dtype)

            v_hat = (cents[v_idx[li]] * v_sc[li]).unsqueeze(0)
            vb = v_biases_gpu[li]
            if vb is not None:
                v_hat = v_hat + vb.float()
            kv_layers.append((k_roped.contiguous(), v_hat.to(dtype).contiguous()))

    torch.cuda.synchronize()
    relocate_ms = (time.perf_counter() - t0) * 1000.0
    next_text_pos = int(t_offset) + int(hdr.mrope_span)
    return kv_layers, next_text_pos, relocate_ms


def _clone_dynamic_cache(cache_pairs: list[tuple[Any, Any]]) -> Any:
    from transformers.cache_utils import DynamicCache

    dc = DynamicCache()
    for li, (k, v) in enumerate(cache_pairs):
        dc.update(k.clone(), v.clone(), li)
    return dc


def _concat_dynamic_cache(
    prefix_pairs: list[tuple[Any, Any]],
    visual_pairs: list[tuple[Any, Any]],
) -> Any:
    import torch
    from transformers.cache_utils import DynamicCache

    dc = DynamicCache()
    for li, ((kp, vp), (kv, vv)) in enumerate(zip(prefix_pairs, visual_pairs)):
        dc.update(torch.cat([kp, kv], dim=2), torch.cat([vp, vv], dim=2), li)
    return dc


def _extract_cache_pairs(past_key_values: Any, n_layers: int) -> list[tuple[Any, Any]]:
    """Extract `[(k, v), ...]` cleanly across transformers `DynamicCache` versions."""
    pairs: list[tuple[Any, Any]] = []
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for li in range(n_layers):
            pairs.append((past_key_values.key_cache[li], past_key_values.value_cache[li]))
        return pairs
    if hasattr(past_key_values, "layers"):
        for li in range(n_layers):
            layer_obj = past_key_values.layers[li]
            pairs.append((layer_obj.keys, layer_obj.values))
        return pairs
    for li in range(n_layers):
        k, v = past_key_values[li]
        pairs.append((k, v))
    return pairs


def _greedy_decode_from_cache(
    model: Any,
    tokenizer: Any,
    *,
    question_ids: Any,       # [1, L_q]
    past_key_values: Any,
    cache_len: int,
    text_pos_start: int,
    max_new_tokens: int = 36,
) -> tuple[str, float]:
    """Run question prefill + greedy decode from an existing `DynamicCache`, returning `(text, ttft_ms)`."""
    import torch

    device = question_ids.device
    lq = int(question_ids.shape[1])
    q_pos_1d = torch.arange(text_pos_start, text_pos_start + lq, device=device, dtype=torch.long)
    q_pos_3d = q_pos_1d.view(1, 1, lq).expand(3, 1, lq).contiguous()
    cache_pos = torch.arange(cache_len, cache_len + lq, device=device, dtype=torch.long)
    attn_mask = torch.ones((1, cache_len + lq), device=device, dtype=torch.long)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(
            input_ids=question_ids,
            attention_mask=attn_mask,
            position_ids=q_pos_3d,
            cache_position=cache_pos,
            past_key_values=past_key_values,
            use_cache=True,
        )
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    generated = [int(next_tok.item())]
    cur_cache_len = cache_len + lq
    cur_text_pos = text_pos_start + lq
    eos_ids = {int(tokenizer.eos_token_id)}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    pkv = out.past_key_values
    with torch.inference_mode():
        for _ in range(max_new_tokens - 1):
            if generated[-1] in eos_ids:
                break
            pos_3d = torch.full((3, 1, 1), cur_text_pos, device=device, dtype=torch.long)
            cpos = torch.tensor([cur_cache_len], device=device, dtype=torch.long)
            amask = torch.ones((1, cur_cache_len + 1), device=device, dtype=torch.long)
            step = model(
                input_ids=next_tok,
                attention_mask=amask,
                position_ids=pos_3d,
                cache_position=cpos,
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = step.past_key_values
            next_tok = torch.argmax(step.logits[:, -1, :], dim=-1, keepdim=True)
            tid = int(next_tok.item())
            if tid in eos_ids:
                break
            generated.append(tid)
            cur_cache_len += 1
            cur_text_pos += 1

    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, ttft_ms


# ---------------------------------------------------------------------------
# Minting Helper: Capture Pre-M-RoPE K + RoPE-free V (Arm C) AND Post-RoPE Uncentered (Arm B)
# ---------------------------------------------------------------------------


def _mint_visual_cartridge_from_model(
    model: Any,
    processor: Any,
    *,
    probe: dict[str, Any],
    pil_image: Any,
    png_bytes: bytes,
    model_weight_sha: str,
    guard: MultimodalBlockJackGuard,
    layers: list[Any],
    k_biases_np: np.ndarray,
    v_biases_np: np.ndarray,
) -> tuple[MultimodalKVImageCartridge, list[tuple[Any, Any]], float]:
    """Run ONE standalone visual prefill to mint:
      1. Arm C: `b"KVMM"` 3-bit Pre-M-RoPE bias-centered cartridge (stored in `MultimodalKVImageStore`).
      2. Arm B: Uncentered 3-bit Post-M-RoPE KV tensors at `t_origin = 0` (control).
    """
    import torch

    device = next(model.parameters()).device
    standalone_prompt = "<|vision_start|><|image_pad|><|vision_end|>"
    inputs = processor(text=[standalone_prompt], images=[pil_image], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    grid_thw = inputs["image_grid_thw"][0].tolist()  # [T, H_patches, W_patches]
    merge_size = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
    t_grid = int(grid_thw[0])
    h_grid = int(grid_thw[1]) // merge_size
    w_grid = int(grid_thw[2]) // merge_size

    n_layers = len(layers)
    captured_k_pre: list[np.ndarray] = [None] * n_layers  # type: ignore[list-item]
    captured_v_raw: list[np.ndarray] = [None] * n_layers  # type: ignore[list-item]
    handles = []

    text_cfg = getattr(model.config, "text_config", model.config)
    h_kv = int(text_cfg.num_key_value_heads)
    hd_default = int(text_cfg.hidden_size // text_cfg.num_attention_heads)

    for li, layer in enumerate(layers):
        attn = layer.self_attn

        def _make_hook(layer_idx: int, mod: Any):
            def _pre_hook(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                hs = args[0] if args else kwargs["hidden_states"]
                bsz, qlen, _ = hs.shape
                hd = int(getattr(mod, "head_dim", hd_default))
                k_pre = mod.k_proj(hs).view(bsz, qlen, h_kv, hd).transpose(1, 2)
                v_raw = mod.v_proj(hs).view(bsz, qlen, h_kv, hd).transpose(1, 2)
                captured_k_pre[layer_idx] = k_pre[0].float().detach().cpu().numpy()
                captured_v_raw[layer_idx] = v_raw[0].float().detach().cpu().numpy()

            return _pre_hook

        handles.append(attn.register_forward_pre_hook(_make_hook(li, attn), with_kwargs=True))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            out = model(**inputs, use_cache=True)
    finally:
        for h in handles:
            h.remove()
    torch.cuda.synchronize()
    mint_ms = (time.perf_counter() - t0) * 1000.0

    # Arm B control: post-M-RoPE KV at t_origin=0, uncentered 3-bit quantized!
    post_pairs = _extract_cache_pairs(out.past_key_values, n_layers)
    arm_b_kv: list[tuple[Any, Any]] = []
    for k_post, v_post in post_pairs:
        arm_b_kv.append(
            (
                _quantize_dequantize_3bit_torch_uncentered(k_post).detach().contiguous(),
                _quantize_dequantize_3bit_torch_uncentered(v_post).detach().contiguous(),
            )
        )

    # Arm C: pack Pre-M-RoPE bias-centered 3-bit KV into `b"KVMM"` cartridge with BLAKE2b-256 MAC!
    k_pre_stack = np.stack(captured_k_pre, axis=0)  # [L, H_kv, L_vis, D]
    v_raw_stack = np.stack(captured_v_raw, axis=0)
    delta_pos_3d, mrope_span = build_visual_mrope_deltas(
        t_grid, h_grid, w_grid, include_vision_delimiters=True
    )
    assert k_pre_stack.shape[2] == delta_pos_3d.shape[1], (
        f"Visual token count mismatch: model={k_pre_stack.shape[2]} vs grid={delta_pos_3d.shape[1]}"
    )

    cart = mint_multimodal_cartridge(
        cartridge_id=probe["probe_id"],
        image_bytes=png_bytes,
        model_weight_sha=model_weight_sha,
        k_pre=k_pre_stack,
        v_raw=v_raw_stack,
        t_grid=t_grid,
        h_grid=h_grid,
        w_grid=w_grid,
        guard=guard,
        delta_pos_3d=delta_pos_3d,
        mrope_span=mrope_span,
        k_biases=k_biases_np,
        v_biases=v_biases_np,
        mrope_section=QWEN25_VL_7B_MROPE_SECTION,
        rope_theta=float(getattr(text_cfg, "rope_theta", QWEN25_VL_7B_ROPE_THETA)),
        include_vision_delimiters=True,
    )
    return cart, arm_b_kv, mint_ms


# ---------------------------------------------------------------------------
# Main Live GPU Benchmark Runner
# ---------------------------------------------------------------------------


def run_benchmark(
    *,
    model_id: str,
    out_json: Path,
    dry_run_cpu: bool = False,
    max_probes: int | None = None,
) -> dict[str, Any]:
    src_dir = REPO_ROOT / "src" / "kvhawk"
    base_code_text, edit_delta_text = build_mounted_code_context(src_dir)
    probes = MULTIMODAL_PROBES[:max_probes] if max_probes is not None else list(MULTIMODAL_PROBES)

    rendered_images: list[tuple[Any, bytes]] = [render_probe_screenshot(p) for p in probes]

    if dry_run_cpu:
        acct = compute_kv_byte_accounting(
            n_layers=QWEN25_VL_7B_LAYERS,
            n_kv_heads=QWEN25_VL_7B_KV_HEADS,
            head_dim=QWEN25_VL_7B_HEAD_DIM,
            n_tokens=242,
        )
        return {
            "dry_run_cpu": True,
            "n_probes": len(probes),
            "img_sizes_bytes": [len(b) for _, b in rendered_images],
            "base_code_chars": len(base_code_text),
            "edit_delta_chars": len(edit_delta_text),
            "byte_accounting": acct,
        }

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    t_boot0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[play3] Loading {model_id} on {gpu_name}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    tokenizer = processor.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    visual_encoder, _lm, layers = _resolve_qwen25vl_components(model)
    text_cfg = getattr(model.config, "text_config", model.config)
    n_layers = len(layers)
    n_kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(text_cfg.hidden_size // text_cfg.num_attention_heads)
    load_sec = time.perf_counter() - t_boot0
    print(f"[play3] Model loaded in {load_sec:.1f}s (L={n_layers}, H_kv={n_kv_heads}, D={head_dim})", flush=True)

    # Extract exact k_proj.bias & v_proj.bias per layer
    k_biases_gpu: list[Any] = []
    v_biases_gpu: list[Any] = []
    k_biases_np_list: list[np.ndarray] = []
    v_biases_np_list: list[np.ndarray] = []
    for layer in layers:
        kb = getattr(layer.self_attn.k_proj, "bias", None)
        vb = getattr(layer.self_attn.v_proj, "bias", None)
        if kb is not None:
            kb_v = kb.detach().view(1, n_kv_heads, 1, head_dim)
            k_biases_gpu.append(kb_v)
            k_biases_np_list.append(kb_v[0].float().cpu().numpy())
        else:
            k_biases_gpu.append(None)
            k_biases_np_list.append(np.zeros((n_kv_heads, 1, head_dim), dtype=np.float32))
        if vb is not None:
            vb_v = vb.detach().view(1, n_kv_heads, 1, head_dim)
            v_biases_gpu.append(vb_v)
            v_biases_np_list.append(vb_v[0].float().cpu().numpy())
        else:
            v_biases_gpu.append(None)
            v_biases_np_list.append(np.zeros((n_kv_heads, 1, head_dim), dtype=np.float32))
    k_biases_np = np.stack(k_biases_np_list, axis=0)  # [L, H_kv, 1, D]
    v_biases_np = np.stack(v_biases_np_list, axis=0)

    # Compute deterministic model_weight_sha from layer-0 k_proj weight/bias fingerprint
    w0 = layers[0].self_attn.k_proj.weight.detach().float().cpu().numpy()[:8, :8].tobytes()
    model_weight_sha = sha256_bytes(f"{model_id}:{n_layers}:{n_kv_heads}:{head_dim}:".encode() + w0)
    guard = MultimodalBlockJackGuard("tenant-kvhawk-play3", tenant_key=b"KVMM_PLAY3_KEY_256_BIT_PROD_0001")
    store = MultimodalKVImageStore(model_weight_sha=model_weight_sha, guard=guard)

    # ------------------------------------------------------------------
    # Phase 1: Prefill Mounted Repo Code Prefix ONCE (Turn 1 Base + Turn 2 Edit Delta)
    # ------------------------------------------------------------------
    device = next(model.parameters()).device
    prefix_v1_text = (
        "<|im_start|>system\n"
        "You are a precise technical assistant analyzing UI screenshots and mounted repository code. "
        "Answer with exact values from the screenshot and mounted code.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{base_code_text}\n"
    )
    prefix_v1_ids = tokenizer(prefix_v1_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    l_code_v1 = int(prefix_v1_ids.shape[1])
    with torch.inference_mode():
        pos_v1 = torch.arange(0, l_code_v1, device=device, dtype=torch.long).view(1, 1, l_code_v1).expand(3, 1, l_code_v1)
        out_v1 = model(input_ids=prefix_v1_ids, position_ids=pos_v1, use_cache=True)
    code_kv_v1 = [(k.detach().clone(), v.detach().clone()) for k, v in _extract_cache_pairs(out_v1.past_key_values, n_layers)]
    store.mount_code_block("repo_base_v1", base_code_text, l_code_v1)

    # Turn 2 code edit: incrementally prefill ONLY `edit_delta_text` on top of `code_kv_v1`!
    edit_ids = tokenizer(edit_delta_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    l_edit = int(edit_ids.shape[1])
    l_code_v2 = l_code_v1 + l_edit
    with torch.inference_mode():
        dc_v1 = _clone_dynamic_cache(code_kv_v1)
        pos_ed = torch.arange(l_code_v1, l_code_v2, device=device, dtype=torch.long).view(1, 1, l_edit).expand(3, 1, l_edit)
        cpos_ed = torch.arange(l_code_v1, l_code_v2, device=device, dtype=torch.long)
        amask_ed = torch.ones((1, l_code_v2), device=device, dtype=torch.long)
        out_v2 = model(
            input_ids=edit_ids,
            attention_mask=amask_ed,
            position_ids=pos_ed,
            cache_position=cpos_ed,
            past_key_values=dc_v1,
            use_cache=True,
        )
    code_kv_v2 = [(k.detach().clone(), v.detach().clone()) for k, v in _extract_cache_pairs(out_v2.past_key_values, n_layers)]
    store.mount_code_block("repo_edit_v2", edit_delta_text, l_edit)
    prefix_v2_text = prefix_v1_text + edit_delta_text
    print(f"[play3] Mounted code prefix: Turn1={l_code_v1} tok, Turn2={l_code_v2} tok (+{l_edit} edit delta)", flush=True)

    # ------------------------------------------------------------------
    # Phase 2: Mint All 12 Visual `.kvimage` Cartridges ONCE & Populate Store
    # ------------------------------------------------------------------
    arm_b_controls: dict[str, list[tuple[Any, Any]]] = {}
    mint_times_ms: list[float] = []
    compression_ratios: list[float] = []
    n_visual_tokens_seen = 0

    for probe, (pil_img, png_bytes) in zip(probes, rendered_images):
        cart, arm_b_kv, mint_ms = _mint_visual_cartridge_from_model(
            model,
            processor,
            probe=probe,
            pil_image=pil_img,
            png_bytes=png_bytes,
            model_weight_sha=model_weight_sha,
            guard=guard,
            layers=layers,
            k_biases_np=k_biases_np,
            v_biases_np=v_biases_np,
        )
        store.put_visual_cartridge(cart)
        arm_b_controls[probe["probe_id"]] = arm_b_kv
        mint_times_ms.append(mint_ms)
        compression_ratios.append(cart.header.compression_ratio)
        n_visual_tokens_seen = cart.header.n_visual_tokens
        print(
            f"[play3] Minted {probe['probe_id']} (KVMM, {cart.header.n_visual_tokens} vis tok, "
            f"grid={cart.header.t_grid}x{cart.header.h_grid}x{cart.header.w_grid}, "
            f"{cart.header.compression_ratio:.2f}x, mint={mint_ms:.1f}ms)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Phase 3: Live 3-Arm Evaluation Across All 12 Probes (Multi-Turn Reloads & Code Edit!)
    # ------------------------------------------------------------------
    # Instrument `visual_encoder.forward` to time exact CUDA vision encode latency
    vis_timer_state = {"ms": 0.0, "calls": 0}
    orig_vis_fwd = visual_encoder.forward

    def _timed_visual_forward(*args: Any, **kwargs: Any) -> Any:
        torch.cuda.synchronize()
        tv0 = time.perf_counter()
        res = orig_vis_fwd(*args, **kwargs)
        torch.cuda.synchronize()
        vis_timer_state["ms"] += (time.perf_counter() - tv0) * 1000.0
        vis_timer_state["calls"] += 1
        return res

    visual_encoder.forward = _timed_visual_forward  # type: ignore[method-assign]

    probe_results: list[dict[str, Any]] = []
    try:
        for probe, (pil_img, png_bytes) in zip(probes, rendered_images):
            pid = probe["probe_id"]
            is_edited = probe["turn_phase"] == "edited_code"
            active_prefix_text = prefix_v2_text if is_edited else prefix_v1_text
            active_code_kv = code_kv_v2 if is_edited else code_kv_v1
            t_offset = l_code_v2 if is_edited else l_code_v1

            q_suffix_text = f"\n{probe['question']}<|im_end|>\n<|im_start|>assistant\n"
            q_ids = tokenizer(q_suffix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

            # ---- ARM A: Lossless BF16 Full Re-Encode (ViT + Full Prefill) ----
            full_prompt_a = f"{active_prefix_text}<|vision_start|><|image_pad|><|vision_end|>{q_suffix_text}"
            inputs_a = processor(text=[full_prompt_a], images=[pil_img], return_tensors="pt")
            inputs_a = {k: v.to(device) for k, v in inputs_a.items()}
            vis_timer_state["ms"] = 0.0
            vis_timer_state["calls"] = 0
            torch.cuda.synchronize()
            ta0 = time.perf_counter()
            with torch.inference_mode():
                out_a = model(**inputs_a, use_cache=True)
                first_tok_a = torch.argmax(out_a.logits[:, -1, :], dim=-1, keepdim=True)
            torch.cuda.synchronize()
            arm_a_ttft_ms = (time.perf_counter() - ta0) * 1000.0
            arm_a_vis_ms = float(vis_timer_state["ms"])
            arm_a_vis_calls = int(vis_timer_state["calls"])

            # Finish Arm A greedy decode
            with torch.inference_mode():
                gen_a = model.generate(**inputs_a, max_new_tokens=80, do_sample=False)
            in_len_a = int(inputs_a["input_ids"].shape[1])
            pred_a = tokenizer.decode(gen_a[0, in_len_a:], skip_special_tokens=True).strip()
            ok_a = _answer_matches(pred_a, probe["expected_tokens"])
            del out_a, gen_a, inputs_a

            # ---- ARM B: Uncentered 3-Bit / Naive Post-RoPE Control (No Bias Debias, No M-RoPE Shift) ----
            vis_timer_state["ms"] = 0.0
            vis_timer_state["calls"] = 0
            tb0 = time.perf_counter()
            arm_b_kv = arm_b_controls[pid]
            dc_b = _concat_dynamic_cache(active_code_kv, arm_b_kv)
            n_vis_b = int(arm_b_kv[0][0].shape[2])
            # Naive post-RoPE text position (no decoupled M-RoPE shift applied to visual K)
            pred_b, q_b_ms = _greedy_decode_from_cache(
                model,
                tokenizer,
                question_ids=q_ids,
                past_key_values=dc_b,
                cache_len=t_offset + n_vis_b,
                text_pos_start=t_offset + n_vis_b,
                max_new_tokens=80,
            )
            arm_b_ttft_ms = (time.perf_counter() - tb0) * 1000.0
            ok_b = _answer_matches(pred_b, probe["expected_tokens"])
            del dc_b

            # ---- ARM C: KVHawk 3-Bit Pre-M-RoPE Multimodal `.kvimage` Cartridge (0.00 ms ViT!) ----
            vis_timer_state["ms"] = 0.0
            vis_timer_state["calls"] = 0
            before_code_snap = store.code_block_snapshot()

            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            key = (sha256_bytes(png_bytes), model_weight_sha)
            blob = store._visual_store[key]
            cart_c = unpack_multimodal_cartridge(
                blob,
                guard=guard,
                expected_model_weight_sha=model_weight_sha,
            )
            visual_kv_c, next_text_pos_c, mrope_reloc_ms = _dequantize_3bit_cartridge_to_gpu_kv(
                cart_c,
                t_offset=t_offset,
                k_biases_gpu=k_biases_gpu,
                v_biases_gpu=v_biases_gpu,
                device=device,
                dtype=torch.bfloat16,
            )
            dc_c = _concat_dynamic_cache(active_code_kv, visual_kv_c)
            torch.cuda.synchronize()
            page_in_total_ms = (time.perf_counter() - tc0) * 1000.0

            pred_c, q_c_ms = _greedy_decode_from_cache(
                model,
                tokenizer,
                question_ids=q_ids,
                past_key_values=dc_c,
                cache_len=t_offset + cart_c.header.n_visual_tokens,
                text_pos_start=next_text_pos_c,
                max_new_tokens=80,
            )
            arm_c_ttft_ms = page_in_total_ms + q_c_ms
            arm_c_vis_ms = float(vis_timer_state["ms"])
            arm_c_vis_calls = int(vis_timer_state["calls"])
            ok_c = _answer_matches(pred_c, probe["expected_tokens"])

            after_code_snap = store.code_block_snapshot()
            store.visual_cache_hits += 1
            store.vision_encoder_skips += 1 if arm_c_vis_calls == 0 else 0
            if before_code_snap != after_code_snap:
                store.code_kv_invalidations_on_visual_swap += 1
            del dc_c, visual_kv_c
            gc.collect()

            probe_results.append(
                {
                    "probe_id": pid,
                    "kind": probe["kind"],
                    "turn_phase": probe["turn_phase"],
                    "t_offset": t_offset,
                    "expected_tokens": probe["expected_tokens"],
                    "arm_a": {
                        "prediction": pred_a,
                        "correct": ok_a,
                        "vision_encode_ms": round(arm_a_vis_ms, 3),
                        "vision_calls": arm_a_vis_calls,
                        "e2e_ttft_ms": round(arm_a_ttft_ms, 3),
                    },
                    "arm_b": {
                        "prediction": pred_b,
                        "correct": ok_b,
                        "e2e_ttft_ms": round(arm_b_ttft_ms, 3),
                    },
                    "arm_c": {
                        "prediction": pred_c,
                        "correct": ok_c,
                        "vision_encode_ms": round(arm_c_vis_ms, 3),
                        "vision_calls": arm_c_vis_calls,
                        "mrope_relocate_ms": round(mrope_reloc_ms, 3),
                        "page_in_total_ms": round(page_in_total_ms, 3),
                        "question_prefill_ms": round(q_c_ms, 3),
                        "e2e_ttft_ms": round(arm_c_ttft_ms, 3),
                        "compression_ratio": round(cart_c.header.compression_ratio, 3),
                    },
                }
            )
            print(
                f"[play3] {pid:6s} ({probe['kind']:20s}, t_off={t_offset}) | "
                f"A:{int(ok_a)} ({arm_a_ttft_ms:6.1f}ms, ViT={arm_a_vis_ms:5.1f}ms) | "
                f"B:{int(ok_b)} | "
                f"C:{int(ok_c)} ({arm_c_ttft_ms:5.1f}ms, ViT={arm_c_vis_ms:4.2f}ms) | "
                f"pred_C={pred_c[:48]!r}",
                flush=True,
            )
    finally:
        visual_encoder.forward = orig_vis_fwd  # type: ignore[method-assign]

    # ------------------------------------------------------------------
    # Phase 4: BlockJack BLAKE2b-256 Live Tamper Proof (12 Attacks -> 100% Catch)
    # ------------------------------------------------------------------
    tamper_trials = 0
    tamper_caught = 0
    sample_png = rendered_images[0][1]
    valid_blob = store._visual_store[(sha256_bytes(sample_png), model_weight_sha)]

    attack_blobs: list[tuple[str, bytes, MultimodalBlockJackGuard, str]] = []
    # 6 distinct payload bit-flips
    for i in range(6):
        b = bytearray(valid_blob)
        b[-(11 + i * 37)] ^= 0x01 << (i % 8)
        attack_blobs.append((f"payload_bitflip_{i}", bytes(b), guard, model_weight_sha))
    # 2 coordinate delta bit-flips
    for i in range(2):
        b = bytearray(valid_blob)
        b[len(valid_blob) // 2 + i * 19] ^= 0x04
        attack_blobs.append((f"mid_payload_bitflip_{i}", bytes(b), guard, model_weight_sha))
    # 2 header grid tampers
    for i, off in enumerate((22, 24)):
        b = bytearray(valid_blob)
        struct.pack_into("<H", b, off, 99)
        attack_blobs.append((f"header_grid_tamper_{i}", bytes(b), guard, model_weight_sha))
    # 1 model_weight_sha mismatch
    attack_blobs.append(("model_weight_sha_mismatch", valid_blob, guard, "0" * 64))
    # 1 cross-tenant key mismatch
    rogue_guard = MultimodalBlockJackGuard("tenant-rogue", tenant_key=b"R" * 32)
    attack_blobs.append(("cross_tenant_key_mismatch", valid_blob, rogue_guard, model_weight_sha))

    for attack_name, bad_blob, g_use, m_sha in attack_blobs:
        tamper_trials += 1
        try:
            unpack_multimodal_cartridge(bad_blob, guard=g_use, expected_model_weight_sha=m_sha)
        except MultimodalBlockJackError:
            tamper_caught += 1

    # ------------------------------------------------------------------
    # Aggregate Metrics
    # ------------------------------------------------------------------
    def _acc(rows: list[dict[str, Any]], arm: str) -> float:
        return (sum(1 for r in rows if r[arm]["correct"]) / len(rows)) if rows else 0.0

    vis_rows = [r for r in probe_results if r["kind"] == "visual_qa"]
    mix_rows = [r for r in probe_results if r["kind"] == "mixed_visual_code_qa"]

    a_vis_ms_list = [r["arm_a"]["vision_encode_ms"] for r in probe_results]
    c_vis_ms_list = [r["arm_c"]["vision_encode_ms"] for r in probe_results]
    a_ttft_list = [r["arm_a"]["e2e_ttft_ms"] for r in probe_results]
    c_ttft_list = [r["arm_c"]["e2e_ttft_ms"] for r in probe_results]

    med_a_ttft = statistics.median(a_ttft_list)
    med_c_ttft = statistics.median(c_ttft_list)
    ttft_speedup = med_a_ttft / med_c_ttft if med_c_ttft > 0 else 0.0

    acct = compute_kv_byte_accounting(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        n_tokens=n_visual_tokens_seen,
    )

    report = {
        "schema": "kvhawk.v110_play3_multimodal_kvimage_report/v1",
        "model_id": model_id,
        "gpu_name": gpu_name,
        "n_probes": len(probe_results),
        "n_visual_qa": len(vis_rows),
        "n_mixed_visual_code_qa": len(mix_rows),
        "code_prefix_tokens": {"turn1_base": l_code_v1, "turn2_edited": l_code_v2, "edit_delta": l_edit},
        "visual_cartridge_geometry": {
            "image_resolution": [IMG_WIDTH, IMG_HEIGHT],
            "n_visual_tokens_per_cartridge": n_visual_tokens_seen,
            "mrope_section": list(QWEN25_VL_7B_MROPE_SECTION),
            "kv_byte_accounting": acct,
            "mean_cartridge_compression_ratio": round(statistics.mean(compression_ratios), 3),
            "median_mint_ms": round(statistics.median(mint_times_ms), 2),
        },
        "accuracy": {
            "arm_a_bf16_full_reencode": {
                "overall": round(_acc(probe_results, "arm_a"), 4),
                "visual_qa": round(_acc(vis_rows, "arm_a"), 4),
                "mixed_visual_code_qa": round(_acc(mix_rows, "arm_a"), 4),
                "correct_count": sum(1 for r in probe_results if r["arm_a"]["correct"]),
            },
            "arm_b_uncentered_3bit_post_rope": {
                "overall": round(_acc(probe_results, "arm_b"), 4),
                "visual_qa": round(_acc(vis_rows, "arm_b"), 4),
                "mixed_visual_code_qa": round(_acc(mix_rows, "arm_b"), 4),
                "correct_count": sum(1 for r in probe_results if r["arm_b"]["correct"]),
            },
            "arm_c_kvhawk_3bit_pre_mrope": {
                "overall": round(_acc(probe_results, "arm_c"), 4),
                "visual_qa": round(_acc(vis_rows, "arm_c"), 4),
                "mixed_visual_code_qa": round(_acc(mix_rows, "arm_c"), 4),
                "correct_count": sum(1 for r in probe_results if r["arm_c"]["correct"]),
            },
        },
        "latency_and_speedup": {
            "arm_a_median_vision_encode_ms": round(statistics.median(a_vis_ms_list), 3),
            "arm_c_median_vision_encode_ms": round(statistics.median(c_vis_ms_list), 3),
            "arm_c_total_vision_calls_on_reload": sum(r["arm_c"]["vision_calls"] for r in probe_results),
            "arm_a_median_e2e_ttft_ms": round(med_a_ttft, 3),
            "arm_c_median_e2e_ttft_ms": round(med_c_ttft, 3),
            "e2e_ttft_speedup_x": round(ttft_speedup, 2),
            "arm_c_median_mrope_relocate_ms": round(
                statistics.median(r["arm_c"]["mrope_relocate_ms"] for r in probe_results), 3
            ),
            "arm_c_median_page_in_total_ms": round(
                statistics.median(r["arm_c"]["page_in_total_ms"] for r in probe_results), 3
            ),
        },
        "security_and_isolation": {
            "blockjack_cipher": "BLAKE2b-256",
            "tamper_trials": tamper_trials,
            "tamper_caught": tamper_caught,
            "tamper_catch_rate": round(tamper_caught / tamper_trials, 4) if tamper_trials else 0.0,
            "code_kv_invalidations_on_visual_swap": store.code_kv_invalidations_on_visual_swap,
            "visual_reencodes_on_code_edit": store.visual_reencodes_on_code_edit,
            "vision_encoder_skips": store.vision_encoder_skips,
        },
        "probes": probe_results,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[play3] Wrote receipt -> {out_json}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.1.0 Play 3 Multimodal .kvimage Live GPU Proof")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "v110_play3_multimodal_kvimage_report.json"),
    )
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--max-probes", type=int, default=None)
    args = parser.parse_args()

    res = run_benchmark(
        model_id=args.model,
        out_json=Path(args.out),
        dry_run_cpu=bool(args.dry_run_cpu),
        max_probes=args.max_probes,
    )
    if args.dry_run_cpu:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
