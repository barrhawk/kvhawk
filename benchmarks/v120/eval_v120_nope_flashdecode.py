#!/usr/bin/env python3
"""KVHawk v1.2.0 Live GPU Benchmark:
  - Proof A: Fused Register-Unpack 3-Bit Global NoPE Flash-Decoding vs BF16 SDPA,
             Dequant-to-BF16+SDPA, and Legacy LUT-Gather 3-Bit Triton Kernel
             across Ergo (D=128) & Gemma-4 (D=256/512) geometries at B=1 and B=8.
  - Proof B: Offline Zero-Runtime-ALU `WUSH-KV` (KVH-283) + `VFold` (KVH-276)
             weight folding on real `Qwen/Qwen2.5-Coder-7B-Instruct` weights
             and real coding QA prompts.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Ensure src/ is on sys.path whether run locally or on Colab
_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[2] if len(_PARENTS) > 2 else _PARENTS[-1]
for candidate in (REPO_ROOT / "src", Path("/tmp/kvhawk_src")):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from kvhawk.triton_nope_3bit_flashdecode import (  # noqa: E402
    choose_num_splits,
    dequantize_3bit_cubic_torch,
    fused_nope_3bit_flashdecode,
    kv_bytes_per_token,
    legacy_lut_3bit_flashdecode,
    quantize_3bit_cubic_torch,
)
from kvhawk.vfold_wush_offline import (  # noqa: E402
    VFoldCompressor,
    WUSHKVConditioner,
    compose_vfold_and_wush_wo,
    cosine_and_snr_db,
)


def _cuda_time_us(fn, warmup: int = 12, iters: int = 60) -> float:
    """Measure steady-state GPU execution time in microseconds using CUDA events.

    Records a single pair of CUDA events bracketing `iters` back-to-back launches
    (standard FlashAttention / Triton `do_bench` methodology) so host-side Python
    dispatch jitter between syncs does not inflate short-kernel measurements.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / float(iters))


def _sdpa_bf16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Fair PyTorch BF16 SDPA using native `enable_gqa=True` (zero K/V materialization)."""
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale, enable_gqa=True)
    except TypeError:
        n_rep = q.shape[1] // k.shape[1]
        k_exp = k.repeat_interleave(n_rep, dim=1)
        v_exp = v.repeat_interleave(n_rep, dim=1)
        return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=scale)


def _reference_attention_fp32(
    q: torch.Tensor,
    k_dq: torch.Tensor,
    v_dq: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact FP32 reference decode attention for numerical parity verification."""
    b, h_q, _, d = q.shape
    h_kv = k_dq.shape[1]
    n_rep = h_q // h_kv
    qf = q.float().view(b, h_kv, n_rep, d)
    kf = k_dq.float()  # [B, H_kv, S, D]
    vf = v_dq.float()
    scores = torch.einsum("bhgd,bhsd->bhgs", qf, kf) * scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhgs,bhsd->bhgd", probs, vf)
    return out.reshape(b, h_q, 1, d)


def run_proof_a() -> dict[str, Any]:
    """Proof A: Microbenchmark vs CUTLASS/Flash BF16 SDPA, Dequant+SDPA, and Legacy LUT."""
    print("\n" + "=" * 78)
    print("PROOF A: Fused Register-Unpack 3-Bit Global NoPE Flash-Decoding Microbenchmark")
    print("=" * 78)

    dev = torch.device("cuda")
    torch.manual_seed(42)

    configs = [
        # Ergo 1.1T Global NoPE (H_q=32, H_kv=8, D=128) — B=1 sweep
        {"name": "Ergo_NoPE_B1_D128", "B": 1, "H_q": 32, "H_kv": 8, "D": 128, "S_list": [4096, 16384, 32768, 65536, 131072]},
        # Ergo 1.1T Global NoPE — B=8 sweep
        {"name": "Ergo_NoPE_B8_D128", "B": 8, "H_q": 32, "H_kv": 8, "D": 128, "S_list": [4096, 16384, 32768, 65536]},
        # Ergo 64-Head Global NoPE (H_q=64, H_kv=8, D=128) — B=1
        {"name": "Ergo64_NoPE_B1_D128", "B": 1, "H_q": 64, "H_kv": 8, "D": 128, "S_list": [16384, 65536, 131072]},
        # Gemma-4 Global NoPE (D=256 and D=512) — B=1
        {"name": "Gemma4_NoPE_B1_D256", "B": 1, "H_q": 16, "H_kv": 8, "D": 256, "S_list": [16384, 65536]},
        {"name": "Gemma4_NoPE_B1_D512", "B": 1, "H_q": 16, "H_kv": 4, "D": 512, "S_list": [16384, 65536]},
    ]

    rows: list[dict[str, Any]] = []
    for cfg in configs:
        b, h_q, h_kv, d = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["D"]
        scale = 1.0 / math.sqrt(float(d))
        bytes_bf16_tok = kv_bytes_per_token(d, h_kv, bits=16)
        bytes_3bit_tok = kv_bytes_per_token(d, h_kv, bits=3)

        for s in cfg["S_list"]:
            gc.collect()
            torch.cuda.empty_cache()

            q = torch.randn((b, h_q, 1, d), device=dev, dtype=torch.bfloat16)
            k_bf16 = torch.randn((b, h_kv, s, d), device=dev, dtype=torch.bfloat16)
            v_bf16 = torch.randn((b, h_kv, s, d), device=dev, dtype=torch.bfloat16)

            kp, ks = quantize_3bit_cubic_torch(k_bf16)
            vp, vs = quantize_3bit_cubic_torch(v_bf16)
            torch.cuda.synchronize()

            # Numerical parity vs exact FP32 attention over dequantized 3-bit K/V
            # (check on first batch item to avoid huge FP32 temp memory at S=131072)
            scratch_new: dict[str, Any] = {}
            out_new = fused_nope_3bit_flashdecode(q, kp, ks, vp, vs, scale=scale, scratch=scratch_new)
            k_dq_0 = dequantize_3bit_cubic_torch(kp[:1], ks[:1])
            v_dq_0 = dequantize_3bit_cubic_torch(vp[:1], vs[:1])
            out_ref_0 = _reference_attention_fp32(q[:1], k_dq_0, v_dq_0, scale)
            cos_parity, snr_parity = cosine_and_snr_db(
                out_ref_0.float().cpu().numpy(),
                out_new[:1].float().cpu().numpy(),
            )
            max_abs_err = float((out_ref_0.float() - out_new[:1].float()).abs().max().item())
            del k_dq_0, v_dq_0, out_ref_0
            torch.cuda.empty_cache()

            iters = 40 if s >= 65536 else 60
            # Arm 1: PyTorch BF16 SDPA
            t_bf16_us = _cuda_time_us(lambda: _sdpa_bf16(q, k_bf16, v_bf16, scale), warmup=10, iters=iters)

            # Arm 2: Dequant-to-BF16 + SDPA (Ergo Test 1 baseline)
            def _arm2_dequant_sdpa():
                kd = dequantize_3bit_cubic_torch(kp, ks, out_dtype=torch.bfloat16)
                vd = dequantize_3bit_cubic_torch(vp, vs, out_dtype=torch.bfloat16)
                return _sdpa_bf16(q, kd, vd, scale)

            t_deq_us = _cuda_time_us(_arm2_dequant_sdpa, warmup=5, iters=max(15, iters // 2))

            # Arm 3: Legacy 7-way LUT-gather 3-bit kernel (D=128)
            t_lut_us: float | None = None
            if d == 128:
                scratch_lut: dict[str, Any] = {}
                ns_lut = choose_num_splits(b, h_kv, h_q, s, block_n=64)
                t_lut_us = _cuda_time_us(
                    lambda: legacy_lut_3bit_flashdecode(q, kp, ks, vp, vs, scale=scale, num_splits=ns_lut, scratch=scratch_lut),
                    warmup=10,
                    iters=iters,
                )

            # Arm 4: NEW Fused Register-Unpack 3-Bit Global NoPE Flash-Decoding
            ns_new = choose_num_splits(b, h_kv, h_q, s, block_n=64)
            t_new_us = _cuda_time_us(
                lambda: fused_nope_3bit_flashdecode(q, kp, ks, vp, vs, scale=scale, num_splits=ns_new, scratch=scratch_new),
                warmup=12,
                iters=iters,
            )

            total_bf16_bytes = b * s * bytes_bf16_tok
            total_3bit_bytes = b * s * bytes_3bit_tok
            bw_bf16_gbs = (total_bf16_bytes / 1e9) / (t_bf16_us / 1e6)
            bw_new_gbs = (total_3bit_bytes / 1e9) / (t_new_us / 1e6)
            speedup_vs_bf16 = t_bf16_us / t_new_us
            speedup_vs_deq = t_deq_us / t_new_us
            speedup_vs_lut = (t_lut_us / t_new_us) if t_lut_us is not None else None

            row = {
                "profile": cfg["name"],
                "B": b,
                "H_q": h_q,
                "H_kv": h_kv,
                "D": d,
                "S": s,
                "num_splits": ns_new,
                "bf16_sdpa_us": round(t_bf16_us, 2),
                "dequant_sdpa_us": round(t_deq_us, 2),
                "legacy_lut_us": round(t_lut_us, 2) if t_lut_us is not None else None,
                "fused_nope_3bit_us": round(t_new_us, 2),
                "speedup_vs_bf16": round(speedup_vs_bf16, 3),
                "speedup_vs_dequant": round(speedup_vs_deq, 3),
                "speedup_vs_lut": round(speedup_vs_lut, 3) if speedup_vs_lut is not None else None,
                "bf16_bw_gbs": round(bw_bf16_gbs, 1),
                "fused_3bit_bw_gbs": round(bw_new_gbs, 1),
                "hbm_compression_ratio": round(bytes_bf16_tok / bytes_3bit_tok, 3),
                "parity_cosine": round(cos_parity, 6),
                "parity_snr_db": round(snr_parity, 2),
                "parity_max_abs_err": round(max_abs_err, 6),
            }
            rows.append(row)
            lut_str = f"{t_lut_us:7.1f} us" if t_lut_us is not None else "    N/A   "
            print(
                f"  {cfg['name']:20s} S={s:6d} | BF16={t_bf16_us:7.1f} us ({bw_bf16_gbs:6.1f} GB/s) "
                f"| Deq={t_deq_us:8.1f} us | LUT={lut_str} "
                f"| NEW={t_new_us:7.1f} us ({bw_new_gbs:5.1f} GB/s) "
                f"| vsBF16={speedup_vs_bf16:5.2f}x | cos={cos_parity:.6f}",
                flush=True,
            )

            del q, k_bf16, v_bf16, kp, ks, vp, vs, out_new, scratch_new
            torch.cuda.empty_cache()

    return {"rows": rows}


# ---------------------------------------------------------------------------
# Proof B: Real Weights Offline WUSH-KV + VFold on Qwen2.5-Coder-7B-Instruct
# ---------------------------------------------------------------------------

CALIB_PROMPTS = [
    """# Module: kv_ring_allocator.py
class RingPageAllocator:
    def __init__(self, num_pages: int = 4096, page_tokens: int = 16):
        self.free_list = list(range(num_pages))
        self.page_tokens = page_tokens
        self.ref_counts = [0] * num_pages

    def alloc(self) -> int:
        if not self.free_list:
            raise MemoryError("KV ring exhausted")
        pid = self.free_list.pop()
        self.ref_counts[pid] = 1
        return pid

    def fork_cow(self, pid: int) -> int:
        self.ref_counts[pid] += 1
        return pid
""",
    """# Module: triton_splitk_scheduler.py
def compute_splitk_grid(batch: int, h_kv: int, seq_len: int, sm_count: int = 108) -> tuple[int, int]:
    base_ctas = batch * h_kv
    target = sm_count * 4
    splits = max(1, min(128, target // max(base_ctas, 1)))
    p = 1
    while (p << 1) <= splits and (seq_len // (p << 1)) >= 64:
        p <<= 1
    return base_ctas, p
""",
]

EVAL_CODE_QA_PROMPTS = [
    (
        """Given the Python config below:
```python
CLUSTER_SPEC = {
    "scheduler": "splitk_v2",
    "max_splits": 128,
    "head_dim": 128,
    "kv_quant_bits": 3,
    "checkpoint_token": "HAWK-7741-OMEGA",
}
```
Question: What is the exact value of `CLUSTER_SPEC["checkpoint_token"]`? Answer with only the value.""",
        "HAWK-7741-OMEGA",
    ),
    (
        """Given the C++ header snippet:
```cpp
namespace kvhawk {
constexpr int kDefaultBlockN = 64;
constexpr int kDefaultWarps = 4;
constexpr const char* kBuildMagic = "SILICON-902-DELTA";
}
```
Question: What is the exact string value of `kBuildMagic`? Answer with only the string.""",
        "SILICON-902-DELTA",
    ),
    (
        """Given the Python function:
```python
def compute_hbm_bytes(seq_len: int, h_kv: int, head_dim: int) -> int:
    # 3 uint32 bit-planes per 32 dims + 2 bytes fp16 scale, for both K and V
    bytes_per_vec = 3 * (head_dim // 32) * 4 + 2
    return 2 * seq_len * h_kv * bytes_per_vec
```
Question: For `seq_len=1, h_kv=8, head_dim=128`, what integer does `compute_hbm_bytes` return? Answer with only the integer.""",
        "800",
    ),
    (
        """Given the Rust struct:
```rust
pub struct VFoldPair {
    pub anchor_layer: usize,
    pub target_layer: usize,
    pub tag: &'static str,
}
pub const PRIMARY_PAIR: VFoldPair = VFoldPair {
    anchor_layer: 12,
    target_layer: 13,
    tag: "VFOLD-CCA-409",
};
```
Question: What is the exact value of `PRIMARY_PAIR.tag`? Answer with only the string.""",
        "VFOLD-CCA-409",
    ),
]


def _kl_div_logits(ref_logits: torch.Tensor, approx_logits: torch.Tensor) -> float:
    """KL(P_ref || P_approx) on last-token logits."""
    p = F.softmax(ref_logits.float(), dim=-1)
    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    log_q = F.log_softmax(approx_logits.float(), dim=-1)
    return float((p * (log_p - log_q)).sum(dim=-1).mean().item())


def _get_cache_kv(pkv, li: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compatible KV accessor across Transformers 4.x (`key_cache`/`__getitem__`) and 5.x (`layers`)."""
    if hasattr(pkv, "layers"):
        layer = pkv.layers[li]
        return layer.keys, layer.values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[li], pkv.value_cache[li]
    return pkv[li]


def _set_cache_v(pkv, li: int, v_tensor: torch.Tensor) -> None:
    if hasattr(pkv, "layers"):
        pkv.layers[li].values = v_tensor
    else:
        pkv.value_cache[li] = v_tensor


def _quantize_dequantize_cache_3bit(past_key_values, vfold_pair_map: dict[int, int] | None = None):
    """Simulate 3-bit cubic quantization (+ optional VFold anchor V reuse) on a DynamicCache.

    Returns `(quantized_cache, k_cos_mean, k_snr_mean, v_cos_mean, v_snr_mean)`.
    """
    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    k_cos_list, k_snr_list, v_cos_list, v_snr_list = [], [], [], []
    q_v_store: dict[int, torch.Tensor] = {}

    num_layers = len(past_key_values)
    for li in range(num_layers):
        k_orig, v_orig = _get_cache_kv(past_key_values, li)
        kp, ks = quantize_3bit_cubic_torch(k_orig)
        k_dq = dequantize_3bit_cubic_torch(kp, ks, out_dtype=k_orig.dtype)

        kc, ks_db = cosine_and_snr_db(k_orig.float().cpu().numpy(), k_dq.float().cpu().numpy())
        k_cos_list.append(kc)
        k_snr_list.append(ks_db)

        if vfold_pair_map is not None and li in vfold_pair_map:
            # Target layer reuses anchor layer's already-quantized 3-bit V directly!
            anchor_li = vfold_pair_map[li]
            v_dq = q_v_store[anchor_li]
        else:
            vp, vs = quantize_3bit_cubic_torch(v_orig)
            v_dq = dequantize_3bit_cubic_torch(vp, vs, out_dtype=v_orig.dtype)
            vc, vs_db = cosine_and_snr_db(v_orig.float().cpu().numpy(), v_dq.float().cpu().numpy())
            v_cos_list.append(vc)
            v_snr_list.append(vs_db)
            q_v_store[li] = v_dq

        new_cache.update(k_dq, v_dq, li)

    return (
        new_cache,
        float(np.mean(k_cos_list)),
        float(np.mean(k_snr_list)),
        float(np.mean(v_cos_list)),
        float(np.mean(v_snr_list)),
    )


def _eval_model_on_qa(
    model,
    tokenizer,
    quantize_3bit: bool,
    ref_logits_list: list[torch.Tensor] | None = None,
    vfold_pair_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate next-token KL and greedy short-answer exact match on coding QA prompts."""
    dev = next(model.parameters()).device
    kl_list: list[float] = []
    logits_out: list[torch.Tensor] = []
    exact_hits = 0
    k_cos_all, k_snr_all, v_cos_all, v_snr_all = [], [], [], []
    preds: list[dict[str, Any]] = []

    for idx, (prompt, expected) in enumerate(EVAL_CODE_QA_PROMPTS):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(dev)
        input_ids = inputs["input_ids"]

        with torch.no_grad():
            # Prefill context except last token so decode step exercises the KV cache!
            prefill_out = model(input_ids=input_ids[:, :-1], use_cache=True)
            pkv = prefill_out.past_key_values
            if quantize_3bit:
                pkv, kc, ks_db, vc, vs_db = _quantize_dequantize_cache_3bit(pkv, vfold_pair_map=vfold_pair_map)
                k_cos_all.append(kc)
                k_snr_all.append(ks_db)
                v_cos_all.append(vc)
                v_snr_all.append(vs_db)
            elif vfold_pair_map is not None:
                from transformers.cache_utils import DynamicCache

                rebuilt = DynamicCache()
                for li in range(len(pkv)):
                    k_l, v_l = _get_cache_kv(pkv, li)
                    if li in vfold_pair_map:
                        _, v_l = _get_cache_kv(pkv, vfold_pair_map[li])
                    rebuilt.update(k_l, v_l, li)
                pkv = rebuilt

            dec_out = model(input_ids=input_ids[:, -1:], past_key_values=pkv, use_cache=True)
            first_logits = dec_out.logits[:, -1, :].detach()
            logits_out.append(first_logits.cpu())
            if ref_logits_list is not None:
                kl_list.append(_kl_div_logits(ref_logits_list[idx].to(dev), first_logits))

            # Greedy decode up to 16 tokens using the (quantized/vfolded) cache
            gen_ids = [int(first_logits.argmax(dim=-1).item())]
            cur_pkv = dec_out.past_key_values
            for _ in range(15):
                if gen_ids[-1] == tokenizer.eos_token_id:
                    break
                step_in = torch.tensor([[gen_ids[-1]]], device=dev, dtype=torch.long)
                step_out = model(input_ids=step_in, past_key_values=cur_pkv, use_cache=True)
                cur_pkv = step_out.past_key_values
                if vfold_pair_map is not None:
                    # Keep target layer V bound to anchor layer V during decode
                    for tgt_l, anc_l in vfold_pair_map.items():
                        _, anc_v = _get_cache_kv(cur_pkv, anc_l)
                        _set_cache_v(cur_pkv, tgt_l, anc_v)
                nxt = int(step_out.logits[:, -1, :].argmax(dim=-1).item())
                gen_ids.append(nxt)

        pred_str = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        hit = expected in pred_str
        exact_hits += int(hit)
        preds.append({"expected": expected, "predicted": pred_str, "hit": hit})

    return {
        "exact_hits": exact_hits,
        "total": len(EVAL_CODE_QA_PROMPTS),
        "mean_kl": round(float(np.mean(kl_list)), 6) if kl_list else 0.0,
        "max_kl": round(float(np.max(kl_list)), 6) if kl_list else 0.0,
        "k_cos": round(float(np.mean(k_cos_all)), 6) if k_cos_all else 1.0,
        "k_snr_db": round(float(np.mean(k_snr_all)), 3) if k_snr_all else 100.0,
        "v_cos": round(float(np.mean(v_cos_all)), 6) if v_cos_all else 1.0,
        "v_snr_db": round(float(np.mean(v_snr_all)), 3) if v_snr_all else 100.0,
        "predictions": preds,
        "logits": logits_out,
    }


def run_proof_b(model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct") -> dict[str, Any]:
    """Proof B: Real Weights Offline WUSH-KV + VFold Accuracy & SNR Proof."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n" + "=" * 78)
    print(f"PROOF B: Offline WUSH-KV + VFold on Real Weights ({model_id})")
    print("=" * 78)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print(f"  Loaded {model_id} in {time.time() - t0:.1f}s", flush=True)

    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    h_q = int(cfg.num_attention_heads)
    h_kv = int(cfg.num_key_value_heads)
    d = int(cfg.hidden_size // h_q)

    # 1. Baseline BF16 & Naive 3-bit evaluation (before offline folding)
    res_bf16 = _eval_model_on_qa(model, tokenizer, quantize_3bit=False)
    ref_logits = res_bf16["logits"]
    res_naive_3b = _eval_model_on_qa(model, tokenizer, quantize_3bit=True, ref_logits_list=ref_logits)
    print(
        f"  [Arm 1 BF16]       hits={res_bf16['exact_hits']}/{res_bf16['total']} | KL=0.000000",
        flush=True,
    )
    print(
        f"  [Arm 2 Naive 3b]   hits={res_naive_3b['exact_hits']}/{res_naive_3b['total']} "
        f"| KL={res_naive_3b['mean_kl']:.6f} | K_SNR={res_naive_3b['k_snr_db']:.2f} dB "
        f"| V_SNR={res_naive_3b['v_snr_db']:.2f} dB",
        flush=True,
    )

    # 2. Collect calibration (Q, K, V) across all layers on CALIB_PROMPTS
    q_calib: dict[int, list[np.ndarray]] = {li: [] for li in range(num_layers)}
    k_calib: dict[int, list[np.ndarray]] = {li: [] for li in range(num_layers)}
    v_calib: dict[int, list[np.ndarray]] = {li: [] for li in range(num_layers)}
    hooks = []

    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn

        def _make_hook(store, n_h, layer_i):
            def _fn(_mod, _inp, out):
                arr = out.detach().float().reshape(-1, n_h, d).cpu().numpy()
                store[layer_i].append(arr)
            return _fn

        hooks.append(attn.q_proj.register_forward_hook(_make_hook(q_calib, h_q, li)))
        hooks.append(attn.k_proj.register_forward_hook(_make_hook(k_calib, h_kv, li)))
        hooks.append(attn.v_proj.register_forward_hook(_make_hook(v_calib, h_kv, li)))

    with torch.no_grad():
        for txt in CALIB_PROMPTS:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            model(**inp, use_cache=False)

    for hk in hooks:
        hk.remove()

    q_cat = {li: np.concatenate(q_calib[li], axis=0) for li in range(num_layers)}
    k_cat = {li: np.concatenate(k_calib[li], axis=0) for li in range(num_layers)}
    v_cat = {li: np.concatenate(v_calib[li], axis=0) for li in range(num_layers)}

    # 3. Fit & fold WUSH-KV offline into (W_Q, W_K, W_V, W_O) across ALL layers (0 runtime ALU ops!)
    cond = WUSHKVConditioner(alpha=0.5, use_hadamard=True)
    wush_fits: dict[int, Any] = {}
    k_kurt_before, k_kurt_after = [], []
    v_kurt_before, v_kurt_after = [], []
    k_out_before, k_out_after = [], []
    v_out_before, v_out_after = [], []

    # Save original o_proj weights for clean VFold composition later
    orig_wo_cpu: dict[int, np.ndarray] = {}

    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        fit = cond.fit_layer(q_cat[li], k_cat[li], v_cat[li], rope_mode="rope")
        wush_fits[li] = fit
        k_kurt_before.append(fit.k_kurtosis_before)
        k_kurt_after.append(fit.k_kurtosis_after)
        v_kurt_before.append(fit.v_kurtosis_before)
        v_kurt_after.append(fit.v_kurtosis_after)
        k_out_before.append(fit.k_outlier_ratio_before)
        k_out_after.append(fit.k_outlier_ratio_after)
        v_out_before.append(fit.v_outlier_ratio_before)
        v_out_after.append(fit.v_outlier_ratio_after)

        wq_np = attn.q_proj.weight.detach().float().cpu().numpy()
        wk_np = attn.k_proj.weight.detach().float().cpu().numpy()
        wv_np = attn.v_proj.weight.detach().float().cpu().numpy()
        wo_np = attn.o_proj.weight.detach().float().cpu().numpy()
        orig_wo_cpu[li] = wo_np.copy()

        bq_np = attn.q_proj.bias.detach().float().cpu().numpy() if attn.q_proj.bias is not None else None
        bk_np = attn.k_proj.bias.detach().float().cpu().numpy() if attn.k_proj.bias is not None else None
        bv_np = attn.v_proj.bias.detach().float().cpu().numpy() if attn.v_proj.bias is not None else None

        folded = cond.fold_weights(wq_np, wk_np, wv_np, wo_np, fit, b_q=bq_np, b_k=bk_np, b_v=bv_np, layout="out_in")
        with torch.no_grad():
            attn.q_proj.weight.copy_(torch.from_numpy(folded["w_q"]).to(device="cuda", dtype=attn.q_proj.weight.dtype))
            attn.k_proj.weight.copy_(torch.from_numpy(folded["w_k"]).to(device="cuda", dtype=attn.k_proj.weight.dtype))
            attn.v_proj.weight.copy_(torch.from_numpy(folded["w_v"]).to(device="cuda", dtype=attn.v_proj.weight.dtype))
            attn.o_proj.weight.copy_(torch.from_numpy(folded["w_o"]).to(device="cuda", dtype=attn.o_proj.weight.dtype))
            if attn.q_proj.bias is not None:
                attn.q_proj.bias.copy_(torch.from_numpy(folded["b_q"]).to(device="cuda", dtype=attn.q_proj.bias.dtype))
            if attn.k_proj.bias is not None:
                attn.k_proj.bias.copy_(torch.from_numpy(folded["b_k"]).to(device="cuda", dtype=attn.k_proj.bias.dtype))
            if attn.v_proj.bias is not None:
                attn.v_proj.bias.copy_(torch.from_numpy(folded["b_v"]).to(device="cuda", dtype=attn.v_proj.bias.dtype))

    # Verify exact BF16 logit invariance after offline WUSH-KV weight folding!
    res_wush_bf16 = _eval_model_on_qa(model, tokenizer, quantize_3bit=False, ref_logits_list=ref_logits)
    # Measure 3-bit KV accuracy & SNR after offline WUSH-KV folding (0 runtime ALU ops!)
    res_wush_3b = _eval_model_on_qa(model, tokenizer, quantize_3bit=True, ref_logits_list=ref_logits)

    print(
        f"  [Arm 3a WUSH BF16] hits={res_wush_bf16['exact_hits']}/{res_wush_bf16['total']} "
        f"| Invariance KL={res_wush_bf16['mean_kl']:.6f} (0 runtime ALU ops)",
        flush=True,
    )
    print(
        f"  [Arm 3b WUSH 3b]   hits={res_wush_3b['exact_hits']}/{res_wush_3b['total']} "
        f"| KL={res_wush_3b['mean_kl']:.6f} | K_SNR={res_wush_3b['k_snr_db']:.2f} dB "
        f"| V_SNR={res_wush_3b['v_snr_db']:.2f} dB "
        f"| V_kurt: {np.mean(v_kurt_before):.2f} -> {np.mean(v_kurt_after):.2f}",
        flush=True,
    )

    # 4. Fit & fold VFold (KVH-276) cross-layer CCA value sharing on top of WUSH-KV (0 runtime ALU ops!)
    vf = VFoldCompressor(ridge=1e-3)
    # Select top non-overlapping adjacent pairs (up to 6 pairs = ~21% V-cache / ~11% total KV reduction)
    vfold_pairs = vf.select_adjacent_pairs(v_cat, min_cosine=0.55, max_pairs=6, skip_first_layer=True, skip_last_layer=True)
    vfold_pair_map: dict[int, int] = {}
    for pair in vfold_pairs:
        vfold_pair_map[pair.target_layer] = pair.anchor_layer
        w_o_comp = compose_vfold_and_wush_wo(
            orig_wo_cpu[pair.target_layer],
            pair.maps,
            wush_fits[pair.anchor_layer],
            w_o_layout="out_in",
        )
        tgt_attn = model.model.layers[pair.target_layer].self_attn
        with torch.no_grad():
            tgt_attn.o_proj.weight.copy_(torch.from_numpy(w_o_comp).to(device="cuda", dtype=tgt_attn.o_proj.weight.dtype))

    res_vfold_3b = _eval_model_on_qa(
        model,
        tokenizer,
        quantize_3bit=True,
        ref_logits_list=ref_logits,
        vfold_pair_map=vfold_pair_map,
    )
    v_cache_saved_pct = 100.0 * len(vfold_pairs) / float(num_layers)
    total_kv_saved_pct = 0.5 * v_cache_saved_pct
    print(
        f"  [Arm 4 WUSH+VFold] pairs={len(vfold_pairs)} ({[(p.anchor_layer, p.target_layer) for p in vfold_pairs]}) "
        f"| V_mem_saved={v_cache_saved_pct:.1f}% (total_KV={total_kv_saved_pct:.1f}%) "
        f"| hits={res_vfold_3b['exact_hits']}/{res_vfold_3b['total']} | KL={res_vfold_3b['mean_kl']:.6f}",
        flush=True,
    )

    # Strip raw logit tensors before JSON serialization
    for r in (res_bf16, res_naive_3b, res_wush_bf16, res_wush_3b, res_vfold_3b):
        r.pop("logits", None)

    return {
        "model_id": model_id,
        "num_layers": num_layers,
        "H_q": h_q,
        "H_kv": h_kv,
        "head_dim": d,
        "runtime_alu_ops_added": 0,
        "wush_stats": {
            "k_kurtosis_before": round(float(np.mean(k_kurt_before)), 4),
            "k_kurtosis_after": round(float(np.mean(k_kurt_after)), 4),
            "v_kurtosis_before": round(float(np.mean(v_kurt_before)), 4),
            "v_kurtosis_after": round(float(np.mean(v_kurt_after)), 4),
            "k_outlier_ratio_before": round(float(np.mean(k_out_before)), 4),
            "k_outlier_ratio_after": round(float(np.mean(k_out_after)), 4),
            "v_outlier_ratio_before": round(float(np.mean(v_out_before)), 4),
            "v_outlier_ratio_after": round(float(np.mean(v_out_after)), 4),
        },
        "vfold_pairs": [p.summary_dict() for p in vfold_pairs],
        "v_cache_saved_pct": round(v_cache_saved_pct, 2),
        "total_kv_saved_pct": round(total_kv_saved_pct, 2),
        "arms": {
            "bf16": res_bf16,
            "naive_3bit": res_naive_3b,
            "wush_bf16_invariance": res_wush_bf16,
            "wush_3bit": res_wush_3b,
            "wush_vfold_3bit": res_vfold_3b,
        },
    }


def main() -> None:
    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}", flush=True)

    proof_a = run_proof_a()
    model_id = os.environ.get("KVHAWK_EVAL_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
    proof_b = run_proof_b(model_id=model_id)

    report = {
        "schema": "kvhawk.v120_nope_flashdecode_report/v1",
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "wall_seconds": round(time.time() - t_start, 2),
        "proof_a": proof_a,
        "proof_b": proof_b,
    }
    out_path = os.environ.get("KVHAWK_REPORT_JSON", "/tmp/v120_nope_flashdecode_report.json")
    Path(out_path).write_text(json.dumps(report, indent=2))
    print(f"\nSaved JSON report to {out_path} (wall={report['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
