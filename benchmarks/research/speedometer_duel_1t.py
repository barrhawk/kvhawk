#!/usr/bin/env python3
"""Gate D: Head-to-Head 60-Second Real 1T Speedometer Duel — Colab G4 (Blackwell 96GB) vs TPU v6e-1 (Trillium).

Strictly honest — ZERO synthetic duplication, real FineWeb-Edu Parquet streaming + C++17 native_ingest +
full Mode-A+ vector packing (1-bit binary + 4-bit Q4) + strict cosine parity gates!

Arms:
  - `--arm g4`:
      1. BF16 `torch.compile` `BAAI/bge-small-en-v1.5` (`batch=1024/2048`, length-sorted)
      2. Blackwell native FP8 (`torch._scaled_mm` / `torchao` FP8 linear) — ONLY counted if `min_cos_sim >= 0.995` vs FP16/ONNX!
  - `--arm tpu_v6e1`:
      Clean 12-layer pure-JAX `BAAI/bge-small-en-v1.5` BF16 forward pass (verified `min_cos_sim >= 0.998` vs
      PyTorch FP32 reference weights first!) fed by C++17 chunker + async Parquet prefetch on static-shape `batch=1024/2048`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import numpy as np

_ROOT = Path(os.environ.get("KVHAWK_SCALE_ROOT", "/content/kvhawk_scale"))
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if (_SRC / "kvhawk").is_dir() and str(_SRC / "kvhawk") not in sys.path:
    sys.path.insert(0, str(_SRC / "kvhawk"))

from kvhawk.ann_index import pack_binary_vectors, pack_q4_vectors
from kvhawk.native_ingest import fast_tokenize_and_hash_batch, native_backend_info

T0 = time.time()

PARITY_SAMPLES = [
    "/* === FILE: net/ipv4/tcp_bbr.c === */\nstatic void bbr_update_bw(struct sock *sk, const struct rate_sample *rs) { return; }",
    "/* === FILE: mm/page_alloc.c === */\nstruct page *alloc_pages_noprof(gfp_t gfp, unsigned int order) { return NULL; }",
    "def verify_ed25519_sig(pub_key: bytes, payload: bytes, sig: bytes) -> bool:\n    return len(pub_key) == 32",
    "pub fn raft_append_entries(term: u64, prev_log_index: u64) -> Result<bool, Error> { Ok(true) }",
    "Photosynthesis in C4 plants separates carbon fixation and the Calvin cycle across mesophyll and bundle sheath cells.",
    "The Rayleigh-Taylor instability occurs at the interface between two fluids of different densities under acceleration.",
    "Modern NVMe SSDs expose multiple lock-free submission and completion queues directly over PCIe DMA rings.",
    "In elliptic curve cryptography, scalar multiplication over prime fields provides strong security with compact keys.",
]


def log(*a: Any) -> None:
    print(f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a), flush=True)


def list_fineweb_parquets(max_files: int = 120) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    files = []
    for item in api.list_repo_tree("HuggingFaceFW/fineweb-edu", path_in_repo="sample/100BT", repo_type="dataset"):
        if getattr(item, "path", "").endswith(".parquet"):
            files.append(item.path)
            if len(files) >= max_files:
                break
    return sorted(files)


def start_async_chunk_stream(
    parquets: list[str],
    batch_chunks: int = 2048,
    max_queue: int = 6,
) -> tuple[queue.Queue, threading.Event]:
    """Background producer: downloads FineWeb-Edu Parquets -> slices 2200-char chunks -> C++17 tokenize+hash+dedup."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out_q: queue.Queue = queue.Queue(maxsize=max_queue)
    stop_ev = threading.Event()

    pq_q: queue.Queue[str | None] = queue.Queue(maxsize=2)

    def _dl_worker() -> None:
        for rel in parquets:
            if stop_ev.is_set():
                break
            try:
                lp = hf_hub_download("HuggingFaceFW/fineweb-edu", rel, repo_type="dataset")
                pq_q.put(lp)
            except Exception as exc:
                log(f"  WARN: parquet download failed ({rel}): {exc}")
        pq_q.put(None)

    def _chunk_worker() -> None:
        seen_h64: set[int] = set()
        buf: list[str] = []
        while not stop_ev.is_set():
            lp = pq_q.get()
            if lp is None:
                break
            try:
                pf = pq.ParquetFile(lp)
                for rb in pf.iter_batches(batch_size=2048, columns=["text"]):
                    if stop_ev.is_set():
                        break
                    for doc in rb.to_pydict()["text"]:
                        if not doc or len(doc) < 400:
                            continue
                        for off in range(0, len(doc), 2200):
                            seg = doc[off : off + 2200]
                            if len(seg) < 400:
                                continue
                            buf.append(seg)
                            if len(buf) >= batch_chunks:
                                _t_mat, t_lens, h64s, _ = fast_tokenize_and_hash_batch(buf, vocab_size=262144, max_tokens=511)
                                keep_t = []
                                keep_toks = 0
                                for i in range(len(buf)):
                                    ln = int(t_lens[i])
                                    if ln < 180:
                                        continue
                                    hv = int(h64s[i])
                                    if hv in seen_h64:
                                        continue
                                    seen_h64.add(hv)
                                    keep_t.append(buf[i])
                                    keep_toks += ln
                                buf.clear()
                                if keep_t:
                                    while not stop_ev.is_set():
                                        try:
                                            out_q.put((keep_t, keep_toks), timeout=0.5)
                                            break
                                        except queue.Full:
                                            continue
            finally:
                try:
                    Path(lp).unlink(missing_ok=True)
                except OSError:
                    pass
        out_q.put(None)

    threading.Thread(target=_dl_worker, daemon=True).start()
    threading.Thread(target=_chunk_worker, daemon=True).start()
    return out_q, stop_ev


# ---------------------------------------------------------------------------
# ARM D1: NVIDIA RTX PRO 6000 BLACKWELL (G4 96GB) — BF16 + BLACKWELL FP8
# ---------------------------------------------------------------------------
def _make_fp8_linear_module(linear_mod):
    """Replace nn.Linear with native Blackwell/Hopper FP8 dynamic-quantized `torch._scaled_mm` Linear."""
    import torch
    import torch.nn as nn

    class Fp8DynamicLinear(nn.Module):
        def __init__(self, orig: nn.Linear):
            super().__init__()
            w = orig.weight.detach().float()
            # Per-tensor E4M3FN weight quantization (clean, zero-dependency, native sm_89/sm_90/sm_120 TensorCore!)
            w_amax = torch.clamp(w.abs().max(), min=1e-8)
            w_scale = (w_amax / 448.0).to(torch.float32)
            w_fp8 = torch.clamp(w / w_scale, -448.0, 448.0).to(torch.float8_e4m3fn)
            # _scaled_mm requires column-major B (transposed contiguous)
            self.register_buffer("w_t_fp8", w_fp8.contiguous().t())
            self.register_buffer("w_scale", w_scale.reshape(1))
            if orig.bias is not None:
                self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16))
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x2 = x.reshape(-1, orig_shape[-1])
            # Pad rows to multiple of 16 if needed for _scaled_mm
            m = x2.shape[0]
            pad_m = (16 - (m % 16)) % 16
            if pad_m:
                x2 = torch.nn.functional.pad(x2, (0, 0, 0, pad_m))
            x_amax = torch.clamp(x2.abs().amax(), min=1e-8).to(torch.float32)
            x_scale = (x_amax / 448.0).reshape(1)
            x_fp8 = torch.clamp(x2.float() / x_scale, -448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            out = torch._scaled_mm(
                x_fp8,
                self.w_t_fp8,
                scale_a=x_scale,
                scale_b=self.w_scale,
                out_dtype=torch.bfloat16,
                bias=self.bias,
            )
            if isinstance(out, tuple):
                out = out[0]
            if pad_m:
                out = out[:m]
            return out.reshape(*orig_shape[:-1], out.shape[-1])

    return Fp8DynamicLinear(linear_mod)


def _convert_encoder_linears_to_fp8(model) -> int:
    import torch.nn as nn

    converted = 0
    for layer in model.encoder.layer:
        for parent, attr in (
            (layer.attention.self, "query"),
            (layer.attention.self, "key"),
            (layer.attention.self, "value"),
            (layer.attention.output, "dense"),
            (layer.intermediate, "dense"),
            (layer.output, "dense"),
        ):
            mod = getattr(parent, attr)
            if isinstance(mod, nn.Linear) and (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0):
                setattr(parent, attr, _make_fp8_linear_module(mod))
                converted += 1
    return converted


def run_arm_d1_g4(args) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    log(f"Arm D1 (G4 Speedometer) starting | gpu={gpu_name} cc={cc} | cpp17={native_backend_info()['native_cpp17_active']}")

    model_id = "BAAI/bge-small-en-v1.5"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    # Reference FP16 + ONNX embeddings for strict cosine parity verification
    ref_fp16 = AutoModel.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
    with torch.inference_mode():
        enc_ref = tok(PARITY_SAMPLES, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc_ref = {k: v.to(device) for k, v in enc_ref.items()}
        v_ref_fp16 = F.normalize(ref_fp16(**enc_ref).last_hidden_state[:, 0, :].float(), p=2, dim=-1).cpu().numpy()
    del ref_fp16
    torch.cuda.empty_cache()

    v_ref_onnx = None
    try:
        from kvhawk.onnx_embedder import OnnxInt8Embedder

        onnx_emb = OnnxInt8Embedder(model_id="Xenova/bge-small-en-v1.5", max_tokens=512)
        v_ref_onnx = onnx_emb.encode_texts(PARITY_SAMPLES, is_query=False)
    except Exception as exc:
        log(f"  NOTE: ONNX parity ref skipped ({exc}); using FP16 ref.")

    parquets = list_fineweb_parquets(max_files=80)
    chunk_q, stop_ev = start_async_chunk_stream(parquets, batch_chunks=2048, max_queue=6)
    # Wait for first pre-fetched batch so download cold-start doesn't distort 60s steady-state measurement
    first_item = chunk_q.get()
    assert first_item is not None, "Failed to stream FineWeb-Edu chunks"

    def _bench_variant(label: str, model, batch_size: int, seconds: float) -> dict[str, Any]:
        # Parity check first!
        with torch.inference_mode():
            enc_p = tok(PARITY_SAMPLES, padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc_p = {k: v.to(device) for k, v in enc_p.items()}
            v_test = F.normalize(model(**enc_p).last_hidden_state[:, 0, :].float(), p=2, dim=-1).cpu().numpy()
        cos_fp16 = np.sum(v_test * v_ref_fp16, axis=1)
        min_fp16 = float(cos_fp16.min())
        mean_fp16 = float(cos_fp16.mean())
        min_onnx = float(np.sum(v_test * v_ref_onnx, axis=1).min()) if v_ref_onnx is not None else min_fp16
        mean_onnx = float(np.sum(v_test * v_ref_onnx, axis=1).mean()) if v_ref_onnx is not None else mean_fp16
        parity_ok = bool(min_fp16 >= 0.995 and (v_ref_onnx is None or min_onnx >= 0.990))
        log(f"  [{label}] Parity vs FP16: min={min_fp16:.6f} mean={mean_fp16:.6f} | vs ONNX: min={min_onnx:.6f} | pass={parity_ok}")
        if not parity_ok:
            return {
                "variant": label,
                "parity_passed": False,
                "min_cos_vs_fp16": round(min_fp16, 6),
                "mean_cos_vs_fp16": round(mean_fp16, 6),
                "min_cos_vs_onnx": round(min_onnx, 6),
                "sustained_tok_per_sec": 0.0,
            }

        # Warmup torch.compile on static/bucketed shapes (3 batches, NOT counted in 60s window)
        warm_texts, _ = first_item
        with torch.inference_mode():
            for _ in range(2):
                for s0 in range(0, min(len(warm_texts), batch_size * 2), batch_size):
                    bt = warm_texts[s0 : s0 + batch_size]
                    enc = tok(bt, padding="max_length", truncation=True, max_length=512, return_tensors="pt")
                    enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
                    _ = F.normalize(model(**enc).last_hidden_state[:, 0, :].float(), p=2, dim=-1)
        torch.cuda.synchronize()

        # 60-second sustained measurement (async tokenize + GPU embed + 1-bit + 4-bit Mode-A+ pack!)
        tot_tokens = 0
        tot_blocks = 0
        t_start = time.perf_counter()
        while (time.perf_counter() - t_start) < seconds:
            item = chunk_q.get()
            if item is None:
                break
            b_texts, b_toks = item
            n_b = len(b_texts)
            order = sorted(range(n_b), key=lambda i: len(b_texts[i]))
            with torch.inference_mode():
                for s0 in range(0, n_b, batch_size):
                    idxs = order[s0 : s0 + batch_size]
                    bt = [b_texts[i] for i in idxs]
                    enc = tok(bt, padding=True, truncation=True, max_length=512, return_tensors="pt")
                    enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
                    h = F.normalize(model(**enc).last_hidden_state[:, 0, :].float(), p=2, dim=-1)
                    vecs = h.cpu().numpy()
                    _ = pack_binary_vectors(vecs)
                    _ = pack_q4_vectors(vecs)
            tot_tokens += int(b_toks)
            tot_blocks += int(n_b)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t_start
        tok_s = tot_tokens / max(wall, 1e-6)
        blk_s = tot_blocks / max(wall, 1e-6)
        log(f"  [{label}] 60s RESULT: {tot_tokens:,d} tok ({tot_blocks:,d} blks) in {wall:.2f}s -> {tok_s:,.1f} tok/s ({blk_s:,.1f} blk/s)")
        return {
            "variant": label,
            "batch_size": batch_size,
            "parity_passed": True,
            "min_cos_vs_fp16": round(min_fp16, 6),
            "mean_cos_vs_fp16": round(mean_fp16, 6),
            "min_cos_vs_onnx": round(min_onnx, 6),
            "mean_cos_vs_onnx": round(mean_onnx, 6),
            "wall_s": round(wall, 2),
            "unique_tokens": tot_tokens,
            "unique_blocks": tot_blocks,
            "sustained_tok_per_sec": round(tok_s, 1),
            "sustained_blk_per_sec": round(blk_s, 1),
        }

    # 1) BF16 + torch.compile
    m_bf16 = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    try:
        m_bf16_c = torch.compile(m_bf16, mode="default")
        bf16_compiled = True
    except Exception:
        m_bf16_c = m_bf16
        bf16_compiled = False
    res_bf16 = _bench_variant(f"G4_BF16_compile={bf16_compiled}", m_bf16_c, batch_size=args.batch_size, seconds=args.seconds)
    del m_bf16, m_bf16_c
    torch.cuda.empty_cache()

    # 2) Blackwell Native FP8 (`torch._scaled_mm` on all 72 BERT Encoder Linear layers!)
    res_fp8: dict[str, Any] = {"variant": "G4_FP8_scaled_mm", "parity_passed": False, "sustained_tok_per_sec": 0.0}
    try:
        m_fp8 = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
        n_conv = _convert_encoder_linears_to_fp8(m_fp8)
        log(f"  Converted {n_conv} encoder Linear layers to Blackwell native FP8 (torch._scaled_mm)")
        try:
            m_fp8_c = torch.compile(m_fp8, mode="default")
            fp8_comp = True
        except Exception:
            m_fp8_c = m_fp8
            fp8_comp = False
        res_fp8 = _bench_variant(f"G4_FP8_scaled_mm_compile={fp8_comp}", m_fp8_c, batch_size=args.batch_size, seconds=args.seconds)
        res_fp8["layers_converted_to_fp8"] = n_conv
        del m_fp8, m_fp8_c
        torch.cuda.empty_cache()
    except Exception as exc:
        log(f"  WARN: Blackwell FP8 failed cleanly: {exc}")
        res_fp8["error"] = repr(exc)

    stop_ev.set()
    best_tok_s = max(
        res_bf16["sustained_tok_per_sec"] if res_bf16.get("parity_passed") else 0.0,
        res_fp8["sustained_tok_per_sec"] if res_fp8.get("parity_passed") else 0.0,
    )
    return {
        "arm": "D1_colab_g4_blackwell",
        "gpu": gpu_name,
        "compute_capability": list(cc),
        "native_cpp17_active": native_backend_info()["native_cpp17_active"],
        "bf16": res_bf16,
        "fp8": res_fp8,
        "best_verified_tok_per_sec": round(best_tok_s, 1),
    }


# ---------------------------------------------------------------------------
# ARM D2: TPU v6e-1 TRILLIUM — PURE-JAX 12-LAYER BF16 BGE-SMALL-EN-V1.5
# ---------------------------------------------------------------------------
def run_arm_d2_tpu_v6e1(args) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file as load_safetensors_np
    from transformers import AutoConfig, AutoTokenizer

    devs = jax.devices()
    dev_kind = str(getattr(devs[0], "device_kind", devs[0])) if devs else "unknown_tpu"
    dev_kind_l = dev_kind.lower()
    if "v6" in dev_kind_l:
        tpu_label = "tpu_v6e1"
        cu_per_hr = 4.08
    elif "v5" in dev_kind_l:
        tpu_label = "tpu_v5e1"
        cu_per_hr = 1.97
    else:
        tpu_label = "tpu_unknown"
        cu_per_hr = 4.08
    log(f"Arm D2 ({tpu_label} Pure-JAX BF16) starting | device_kind={dev_kind} | jax_devices={devs} | cpp17={native_backend_info()['native_cpp17_active']}")

    model_id = "BAAI/bge-small-en-v1.5"
    cfg = AutoConfig.from_pretrained(model_id)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    hidden_size = int(cfg.hidden_size)
    head_dim = hidden_size // n_heads
    ln_eps = float(getattr(cfg, "layer_norm_eps", 1e-12))
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    # Load exact weights from model.safetensors (zero PyTorch needed on TPU!)
    sf_path = hf_hub_download(model_id, "model.safetensors")
    w_np = load_safetensors_np(sf_path)

    # Compute exact CPU FP32 reference embeddings using PyTorch (or pure-JAX FP32 if torch unavailable)
    v_ref_fp32 = None
    ref_backend = "pytorch_fp32"
    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel

        m_ref = AutoModel.from_pretrained(model_id, dtype=torch.float32).eval()
        with torch.inference_mode():
            enc_r = tok(PARITY_SAMPLES, padding=True, truncation=True, max_length=512, return_tensors="pt")
            v_ref_fp32 = F.normalize(m_ref(**enc_r).last_hidden_state[:, 0, :].float(), p=2, dim=-1).numpy()
        del m_ref
    except Exception as exc:
        log(f"  NOTE: PyTorch FP32 ref unavailable ({exc}); computing exact JAX FP32 reference.")
        ref_backend = "jax_fp32"

    def _build_params(dtype):
        def _arr(name: str):
            return jax.device_put(jnp.asarray(w_np[name], dtype=dtype))

        layers = []
        for i in range(n_layers):
            p = f"encoder.layer.{i}"
            layers.append({
                "wq": _arr(f"{p}.attention.self.query.weight").T,
                "bq": _arr(f"{p}.attention.self.query.bias"),
                "wk": _arr(f"{p}.attention.self.key.weight").T,
                "bk": _arr(f"{p}.attention.self.key.bias"),
                "wv": _arr(f"{p}.attention.self.value.weight").T,
                "bv": _arr(f"{p}.attention.self.value.bias"),
                "wo": _arr(f"{p}.attention.output.dense.weight").T,
                "bo": _arr(f"{p}.attention.output.dense.bias"),
                "ln1_w": _arr(f"{p}.attention.output.LayerNorm.weight"),
                "ln1_b": _arr(f"{p}.attention.output.LayerNorm.bias"),
                "wi": _arr(f"{p}.intermediate.dense.weight").T,
                "bi": _arr(f"{p}.intermediate.dense.bias"),
                "wf": _arr(f"{p}.output.dense.weight").T,
                "bf": _arr(f"{p}.output.dense.bias"),
                "ln2_w": _arr(f"{p}.output.LayerNorm.weight"),
                "ln2_b": _arr(f"{p}.output.LayerNorm.bias"),
            })
        return {
            "word_emb": _arr("embeddings.word_embeddings.weight"),
            "pos_emb": _arr("embeddings.position_embeddings.weight"),
            "tt_emb": _arr("embeddings.token_type_embeddings.weight")[0],
            "emb_ln_w": _arr("embeddings.LayerNorm.weight"),
            "emb_ln_b": _arr("embeddings.LayerNorm.bias"),
            "layers": layers,
        }

    def _layer_norm(x, w, b):
        xf = x.astype(jnp.float32)
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
        y = (xf - mean) * jax.lax.rsqrt(var + ln_eps)
        return (y * w.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)

    def _bert_forward(params, input_ids, attention_mask):
        B, S = input_ids.shape
        h = params["word_emb"][input_ids] + params["pos_emb"][:S][None, :, :] + params["tt_emb"][None, None, :]
        h = _layer_norm(h, params["emb_ln_w"], params["emb_ln_b"])
        # Additive attention mask: (B, 1, 1, S)
        mask_bias = jnp.where(attention_mask[:, None, None, :] > 0, 0.0, -1e9).astype(jnp.float32)
        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))

        for ly in params["layers"]:
            q = (jnp.dot(h, ly["wq"]) + ly["bq"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
            k = (jnp.dot(h, ly["wk"]) + ly["bk"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
            v = (jnp.dot(h, ly["wv"]) + ly["bv"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
            scores = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * inv_sqrt_d
            probs = jax.nn.softmax(scores + mask_bias, axis=-1).astype(h.dtype)
            ctx = jnp.einsum("bhqk,bhkd->bhqd", probs, v).transpose(0, 2, 1, 3).reshape(B, S, hidden_size)
            h = _layer_norm(h + jnp.dot(ctx, ly["wo"]) + ly["bo"], ly["ln1_w"], ly["ln1_b"])
            ff = jax.nn.gelu(jnp.dot(h, ly["wi"]) + ly["bi"], approximate=False)
            h = _layer_norm(h + jnp.dot(ff, ly["wf"]) + ly["bf"], ly["ln2_w"], ly["ln2_b"])

        cls = h[:, 0, :].astype(jnp.float32)
        return cls / jnp.maximum(jnp.linalg.norm(cls, axis=-1, keepdims=True), 1e-12)

    bert_jit = jax.jit(_bert_forward)

    # Parity Gate: JAX BF16 vs PyTorch FP32 reference (must pass min_cos_sim >= 0.998!)
    enc_p = tok(PARITY_SAMPLES, padding=True, truncation=True, max_length=512, return_tensors="np")
    p_ids = jnp.asarray(enc_p["input_ids"], dtype=jnp.int32)
    p_msk = jnp.asarray(enc_p["attention_mask"], dtype=jnp.int32)

    if v_ref_fp32 is None:
        params_f32 = _build_params(jnp.float32)
        v_ref_fp32 = np.asarray(bert_jit(params_f32, p_ids, p_msk))
        del params_f32

    params_bf16 = _build_params(jnp.bfloat16)
    v_jax_bf16 = np.asarray(bert_jit(params_bf16, p_ids, p_msk))
    cos_sims = np.sum(v_jax_bf16 * v_ref_fp32, axis=1)
    min_cos = float(cos_sims.min())
    mean_cos = float(cos_sims.mean())
    log(f"  [{tpu_label}_JAX_BF16] Parity vs {ref_backend}: min={min_cos:.6f} mean={mean_cos:.6f}")
    assert min_cos >= 0.998, f"TPU JAX BF16 parity failed: min_cos={min_cos} < 0.998"

    # Stream real FineWeb-Edu chunks via C++17 chunker + background tokenizer feeding static (B, 512) int32 arrays!
    parquets = list_fineweb_parquets(max_files=100)
    batch_size = int(args.batch_size)
    seq_len = int(args.seq_len)
    chunk_q, stop_ev = start_async_chunk_stream(parquets, batch_chunks=batch_size, max_queue=16)

    tok_q: queue.Queue = queue.Queue(maxsize=8)

    def _tok_worker() -> None:
        while not stop_ev.is_set():
            item = chunk_q.get()
            if item is None:
                tok_q.put(None)
                break
            b_texts, b_toks = item
            # Pad to exact static shape (batch_size, seq_len) so XLA NEVER recompiles!
            n_real = len(b_texts)
            enc = tok(b_texts, padding="max_length", truncation=True, max_length=seq_len, return_tensors="np")
            ids_np = enc["input_ids"].astype(np.int32)
            msk_np = enc["attention_mask"].astype(np.int32)
            if n_real < batch_size:
                pad_n = batch_size - n_real
                ids_np = np.pad(ids_np, ((0, pad_n), (0, 0)), mode="constant")
                msk_np = np.pad(msk_np, ((0, pad_n), (0, 0)), mode="constant")
            elif n_real > batch_size:
                ids_np = ids_np[:batch_size]
                msk_np = msk_np[:batch_size]
                b_toks = int(b_toks * (batch_size / n_real))
                n_real = batch_size
            while not stop_ev.is_set():
                try:
                    tok_q.put((ids_np, msk_np, n_real, b_toks), timeout=0.5)
                    break
                except queue.Full:
                    continue

    threading.Thread(target=_tok_worker, daemon=True).start()

    # Compile static XLA graph once on (batch_size, seq_len) before 60s timer!
    w_ids, w_msk, _wr, _wt = tok_q.get()
    t_comp0 = time.perf_counter()
    _ = bert_jit(params_bf16, jax.device_put(w_ids), jax.device_put(w_msk)).block_until_ready()
    xla_compile_s = round(time.perf_counter() - t_comp0, 2)
    log(f"  [{tpu_label}_JAX_BF16] XLA static shape ({batch_size}, {seq_len}) compiled in {xla_compile_s}s")

    # Wait briefly for tokenizer prefetch queue to fill so download cold-start doesn't distort 60s window
    t_wait0 = time.perf_counter()
    while tok_q.qsize() < 4 and (time.perf_counter() - t_wait0) < 15.0:
        time.sleep(0.1)

    # Timed 60-second sustained real streaming run (overlapping TPU compute + host pack!)
    tot_tokens = 0
    tot_blocks = 0
    t_start = time.perf_counter()
    pending_fut = None
    pending_meta = None

    while (time.perf_counter() - t_start) < float(args.seconds):
        item = tok_q.get()
        if item is None:
            break
        ids_np, msk_np, n_real, b_toks = item
        fut = bert_jit(params_bf16, jax.device_put(ids_np), jax.device_put(msk_np))
        if pending_fut is not None:
            vecs = np.asarray(pending_fut)[: pending_meta[0]]
            _ = pack_binary_vectors(vecs)
            _ = pack_q4_vectors(vecs)
            tot_blocks += pending_meta[0]
            tot_tokens += pending_meta[1]
        pending_fut = fut
        pending_meta = (n_real, b_toks)

    if pending_fut is not None:
        vecs = np.asarray(pending_fut.block_until_ready())[: pending_meta[0]]
        _ = pack_binary_vectors(vecs)
        _ = pack_q4_vectors(vecs)
        tot_blocks += pending_meta[0]
        tot_tokens += pending_meta[1]

    wall = time.perf_counter() - t_start
    stop_ev.set()
    tok_s = tot_tokens / max(wall, 1e-6)
    blk_s = tot_blocks / max(wall, 1e-6)
    log(f"  [{tpu_label}_JAX_BF16] 60s RESULT: {tot_tokens:,d} tok ({tot_blocks:,d} blks) in {wall:.2f}s -> {tok_s:,.1f} tok/s ({blk_s:,.1f} blk/s)")

    return {
        "arm": f"D2_colab_{tpu_label}",
        "device_kind": dev_kind,
        "devices": [str(d) for d in devs],
        "native_cpp17_active": native_backend_info()["native_cpp17_active"],
        "ref_backend": ref_backend,
        "parity_passed": True,
        "min_cos_vs_fp32": round(min_cos, 6),
        "mean_cos_vs_fp32": round(mean_cos, 6),
        "static_shape": [batch_size, seq_len],
        "xla_compile_s": xla_compile_s,
        "wall_s": round(wall, 2),
        "unique_tokens": tot_tokens,
        "unique_blocks": tot_blocks,
        "sustained_tok_per_sec": round(tok_s, 1),
        "sustained_blk_per_sec": round(blk_s, 1),
        "cu_per_hr": cu_per_hr,
        "projected_1t_wall_hours": round((1e12 / max(tok_s, 1.0)) / 3600.0, 2),
        "projected_1t_colab_cu": round(((1e12 / max(tok_s, 1.0)) / 3600.0) * cu_per_hr, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["g4", "tpu_v6e1"], required=True)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    res = run_arm_d1_g4(args) if args.arm == "g4" else run_arm_d2_tpu_v6e1(args)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    log("SPEEDOMETER_SAVED:", str(out_p))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
