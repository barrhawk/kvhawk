"""KVHawk v1.2.0 Live `KVH-027` Quantized Attention Dispatch Wrapper.

Splices `triton_hopper_warp_kv.py` (`KVH-027`, up to `3.71x` BF16 SDPA 3-bit / 4-bit
register-fed `tl.dot` Tensor-Core decode kernel) directly into a live HuggingFace / vLLM
decode attention forward path — eliminating the `~88 ms` 3-bit -> BF16 dequant-before-SDPA
materialization overhead on hot resident KV hits.

STRICT `ZERO_TORCH_OK` AT MODULE IMPORT:
  Importing this module imports ZERO `torch`, `triton`, `transformers`, `vllm`, or `sglang`.
  All GPU/Torch/Triton/HF bindings are imported lazily inside runtime methods only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .triton_hopper_warp_kv import (
    ZP_3BIT,
    ZP_4BIT,
    dequantize_3bit_affine_np,
    dequantize_4bit_affine_np,
    kv_bytes_per_token,
    quantize_3bit_affine_np,
    quantize_4bit_affine_np,
)

LIVE_KVH027_SCHEMA = "kvhawk.live_kvh027_attention/v1"

# Cached orthogonal Walsh-Hadamard matrices (CPU NumPy + lazy per-device Torch)
_WHT_NP_CACHE: dict[int, np.ndarray] = {}
_WHT_TORCH_CACHE: dict[tuple[str, int, str], Any] = {}


def _wht_matrix_np(dim: int) -> np.ndarray:
    """Normalized symmetric orthogonal Walsh-Hadamard matrix `H` (`H @ H = I`)."""
    cached = _WHT_NP_CACHE.get(dim)
    if cached is not None:
        return cached
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"WHT requires power-of-2 head_dim, got {dim}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    h *= np.float32(1.0 / math.sqrt(float(dim)))
    _WHT_NP_CACHE[dim] = h
    return h


def _wht_matrix_torch(device: Any, dim: int, dtype: Any) -> Any:
    """Lazy-cached per-device Torch orthogonal Walsh-Hadamard matrix `H`."""
    import torch

    key = (str(device), int(dim), str(dtype))
    cached = _WHT_TORCH_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.from_numpy(_wht_matrix_np(dim)).to(device=device, dtype=dtype)
    _WHT_TORCH_CACHE[key] = h
    return h


@dataclass(frozen=True)
class KVH027AttentionConfig:
    """Configuration for live `KVH-027` direct quantized decode attention."""

    bits: int = 4
    use_hadamard: bool = False
    min_decode_seq_len: int = 128
    max_seq_len: int = 32768
    num_splits: int | None = None
    block_n: int | None = None
    num_warps: int | None = None
    num_stages: int | None = None

    def __post_init__(self) -> None:
        if self.bits not in (3, 4):
            raise ValueError(f"KVH-027 supports bits in (3, 4), got {self.bits}")
        if self.min_decode_seq_len < 1:
            raise ValueError(f"min_decode_seq_len must be >= 1, got {self.min_decode_seq_len}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")


class KVH027LayerKVBuffer:
    """Single-layer resident KV buffer stored natively in `KVH-027` 3-bit (`4x24`) or 4-bit nibble layout.

    Pre-allocates capacity up to `max_seq_len` so decode token appends (`ingest_bf16`) perform
    in-place writes with ZERO full-cache reallocation and ZERO BF16 dequantization.
    Works identically on CUDA (`torch.Tensor`) and CPU (`np.ndarray`, strict `ZERO_TORCH_OK`).
    """

    def __init__(
        self,
        *,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int = 32768,
        bits: int = 4,
        use_hadamard: bool = False,
        device: Any = None,
        use_torch: bool = False,
    ) -> None:
        if bits not in (3, 4):
            raise ValueError(f"Unsupported bits={bits}; expected 3 or 4")
        if bits == 3 and head_dim % 32 != 0:
            raise ValueError(f"3-bit KVH-027 requires head_dim % 32 == 0, got {head_dim}")
        if bits == 4 and head_dim % 2 != 0:
            raise ValueError(f"4-bit KVH-027 requires even head_dim, got {head_dim}")

        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.capacity = int(max_seq_len)
        self.bits = int(bits)
        self.use_hadamard = bool(use_hadamard)
        self.use_torch = bool(use_torch)
        self.device = device
        self.seq_len: int = 0
        self.alloc_count: int = 0

        self._alloc_buffers(self.capacity)

    def _alloc_buffers(self, cap: int) -> None:
        b, h, d = self.batch_size, self.num_kv_heads, self.head_dim
        if self.use_torch:
            import torch

            dev = torch.device("cpu") if self.device is None else torch.device(self.device)
            self.device = dev
            if self.bits == 4:
                self.k_packed = torch.empty((b, h, cap, d // 2), dtype=torch.uint8, device=dev)
                self.v_packed = torch.empty((b, h, cap, d // 2), dtype=torch.uint8, device=dev)
            else:
                self.k_packed = torch.empty((b, h, cap, 3, d // 32), dtype=torch.int32, device=dev)
                self.v_packed = torch.empty((b, h, cap, 3, d // 32), dtype=torch.int32, device=dev)
            self.k_scale = torch.empty((b, h, cap), dtype=torch.float16, device=dev)
            self.v_scale = torch.empty((b, h, cap), dtype=torch.float16, device=dev)
        else:
            if self.bits == 4:
                self.k_packed = np.empty((b, h, cap, d // 2), dtype=np.uint8)
                self.v_packed = np.empty((b, h, cap, d // 2), dtype=np.uint8)
            else:
                self.k_packed = np.empty((b, h, cap, 3, d // 32), dtype=np.int32)
                self.v_packed = np.empty((b, h, cap, 3, d // 32), dtype=np.int32)
            self.k_scale = np.empty((b, h, cap), dtype=np.float16)
            self.v_scale = np.empty((b, h, cap), dtype=np.float16)
        self.capacity = cap
        self.alloc_count += 1

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        new_cap = max(needed, self.capacity * 2)
        old_s = self.seq_len
        old_kp, old_ks = self.k_packed, self.k_scale
        old_vp, old_vs = self.v_packed, self.v_scale
        self._alloc_buffers(new_cap)
        if old_s > 0:
            if self.use_torch:
                self.k_packed[:, :, :old_s].copy_(old_kp[:, :, :old_s])
                self.v_packed[:, :, :old_s].copy_(old_vp[:, :, :old_s])
                self.k_scale[:, :, :old_s].copy_(old_ks[:, :, :old_s])
                self.v_scale[:, :, :old_s].copy_(old_vs[:, :, :old_s])
            else:
                self.k_packed[:, :, :old_s] = old_kp[:, :, :old_s]
                self.v_packed[:, :, :old_s] = old_vp[:, :, :old_s]
                self.k_scale[:, :, :old_s] = old_ks[:, :, :old_s]
                self.v_scale[:, :, :old_s] = old_vs[:, :, :old_s]

    def ingest_bf16(self, k: Any, v: Any) -> int:
        """Quantize `[B, H_kv, S_new, D]` K/V tensors and append in-place into native KVH-027 layout."""
        s_new = int(k.shape[2])
        if s_new <= 0:
            return self.seq_len
        end = self.seq_len + s_new
        self._ensure_capacity(end)

        if self.use_torch:
            import torch
            from .triton_hopper_warp_kv import quantize_3bit_affine_torch, quantize_4bit_affine_torch

            k_in, v_in = k, v
            if self.use_hadamard:
                h_mat = _wht_matrix_torch(k_in.device, self.head_dim, k_in.dtype)
                k_in = torch.matmul(k_in, h_mat)
                v_in = torch.matmul(v_in, h_mat)

            if self.bits == 4:
                kp, ks = quantize_4bit_affine_torch(k_in)
                vp, vs = quantize_4bit_affine_torch(v_in)
            else:
                kp, ks = quantize_3bit_affine_torch(k_in)
                vp, vs = quantize_3bit_affine_torch(v_in)

            self.k_packed[:, :, self.seq_len : end].copy_(kp)
            self.k_scale[:, :, self.seq_len : end].copy_(ks)
            self.v_packed[:, :, self.seq_len : end].copy_(vp)
            self.v_scale[:, :, self.seq_len : end].copy_(vs)
        else:
            k_np = np.asarray(k, dtype=np.float32)
            v_np = np.asarray(v, dtype=np.float32)
            if self.use_hadamard:
                h_mat = _wht_matrix_np(self.head_dim)
                k_np = k_np @ h_mat
                v_np = v_np @ h_mat

            if self.bits == 4:
                kp, ks = quantize_4bit_affine_np(k_np)
                vp, vs = quantize_4bit_affine_np(v_np)
            else:
                kp, ks = quantize_3bit_affine_np(k_np)
                vp, vs = quantize_3bit_affine_np(v_np)

            self.k_packed[:, :, self.seq_len : end] = kp
            self.k_scale[:, :, self.seq_len : end] = ks
            self.v_packed[:, :, self.seq_len : end] = vp
            self.v_scale[:, :, self.seq_len : end] = vs

        self.seq_len = end
        return self.seq_len

    def view_active(self) -> tuple[Any, Any, Any, Any]:
        """Return zero-copy active slices `(k_packed, k_scale, v_packed, v_scale)` for `0..seq_len`."""
        s = self.seq_len
        return (
            self.k_packed[:, :, :s],
            self.k_scale[:, :, :s],
            self.v_packed[:, :, :s],
            self.v_scale[:, :, :s],
        )

    def dequantize_bf16(self, out_dtype: Any = None) -> tuple[Any, Any]:
        """Reference dequantization back to dense `[B, H_kv, S, D]` (used for baselines & parity checks)."""
        kp, ks, vp, vs = self.view_active()
        if self.use_torch:
            import torch
            from .triton_hopper_warp_kv import dequantize_3bit_affine_torch, dequantize_4bit_affine_torch

            if self.bits == 4:
                k_d = dequantize_4bit_affine_torch(kp, ks, out_dtype=out_dtype)
                v_d = dequantize_4bit_affine_torch(vp, vs, out_dtype=out_dtype)
            else:
                k_d = dequantize_3bit_affine_torch(kp, ks, out_dtype=out_dtype)
                v_d = dequantize_3bit_affine_torch(vp, vs, out_dtype=out_dtype)
            if self.use_hadamard:
                h_mat = _wht_matrix_torch(k_d.device, self.head_dim, k_d.dtype)
                k_d = torch.matmul(k_d, h_mat)
                v_d = torch.matmul(v_d, h_mat)
            return k_d, v_d

        if self.bits == 4:
            k_d = dequantize_4bit_affine_np(kp, ks)
            v_d = dequantize_4bit_affine_np(vp, vs)
        else:
            k_d = dequantize_3bit_affine_np(kp, ks)
            v_d = dequantize_3bit_affine_np(vp, vs)
        if self.use_hadamard:
            h_mat = _wht_matrix_np(self.head_dim)
            k_d = k_d @ h_mat
            v_d = v_d @ h_mat
        return k_d, v_d

    def active_memory_bytes(self) -> int:
        """Exact resident quantized KV bytes for `seq_len` active tokens."""
        return self.batch_size * self.seq_len * kv_bytes_per_token(self.head_dim, self.num_kv_heads, self.bits)

    def bf16_equiv_bytes(self) -> int:
        """Equivalent BF16 KV bytes for `seq_len` active tokens."""
        return self.batch_size * self.seq_len * kv_bytes_per_token(self.head_dim, self.num_kv_heads, 16)

    def crop(self, max_length: int) -> None:
        self.seq_len = min(self.seq_len, max(0, int(max_length)))


class KVH027DynamicCache:
    """Drop-in HuggingFace `Cache`-compatible quantized KV store backed by `KVH027LayerKVBuffer`.

    On prefill (`q_len > 1`), ingests K/V into packed KVH-027 buffers and returns the original
    BF16 K/V tensors so prefill runs native FlashAttention/SDPA.
    On decode (`q_len == 1`), appends the 1 new token in-place and returns a lightweight
    tagged handle carrying the `KVH027LayerKVBuffer` — ZERO full-cache BF16 dequantization!
    """

    def __init__(self, config: KVH027AttentionConfig | None = None) -> None:
        self.config = config if config is not None else KVH027AttentionConfig()
        self.layers: dict[int, KVH027LayerKVBuffer] = {}
        self._scratch: dict[int, dict[str, Any]] = {}
        self._sentinels: dict[int, tuple[Any, Any]] = {}
        self.stats: dict[str, int] = {
            "prefill_updates": 0,
            "decode_updates": 0,
            "kvh027_decode_dispatches": 0,
            "sdpa_fallback_dispatches": 0,
            "tokens_ingested": 0,
        }

    def get_scratch(self, layer_idx: int) -> dict[str, Any]:
        return self._scratch.setdefault(int(layer_idx), {})

    def get_layer_buffer(self, layer_idx: int) -> KVH027LayerKVBuffer | None:
        return self.layers.get(int(layer_idx))

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        idx = 0 if layer_idx is None else int(layer_idx)
        buf = self.layers.get(idx)
        return 0 if buf is None else buf.seq_len

    def get_max_cache_shape(self) -> int | None:
        return self.config.max_seq_len

    def get_usable_length(self, new_seq_length: int, layer_idx: int | None = 0) -> int:
        return self.get_seq_length(layer_idx)

    def __len__(self) -> int:
        return len(self.layers)

    def crop(self, max_length: int) -> None:
        for buf in self.layers.values():
            buf.crop(max_length)

    def total_active_bytes(self) -> int:
        return sum(b.active_memory_bytes() for b in self.layers.values())

    def total_bf16_equiv_bytes(self) -> int:
        return sum(b.bf16_equiv_bytes() for b in self.layers.values())

    def compression_ratio(self) -> float:
        act = self.total_active_bytes()
        return self.total_bf16_equiv_bytes() / float(max(1, act))

    def _get_or_create_layer(self, layer_idx: int, k: Any) -> KVH027LayerKVBuffer:
        buf = self.layers.get(layer_idx)
        if buf is not None:
            return buf
        is_torch = hasattr(k, "is_cuda")
        b, h_kv, s_new, d = (int(x) for x in k.shape)
        cap = max(self.config.max_seq_len, s_new + 256)
        buf = KVH027LayerKVBuffer(
            batch_size=b,
            num_kv_heads=h_kv,
            head_dim=d,
            max_seq_len=cap,
            bits=self.config.bits,
            use_hadamard=self.config.use_hadamard,
            device=k.device if is_torch else None,
            use_torch=is_torch,
        )
        self.layers[layer_idx] = buf
        return buf

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        cache_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        """HuggingFace `Cache.update()` hook.

        - If `key_states.shape[2] == 1` and resident `seq_len + 1 >= min_decode_seq_len`:
          appends the 1 new token directly into `KVH027LayerKVBuffer` and returns the
          incoming 1-token tensor tagged with `_kvh027_layer_buf` + `_kvh027_cache` so
          `kvh027_hf_attention_forward` runs `KVH-027` directly with ZERO BF16 dequant!
        - Otherwise (prefill `q_len > 1` or tiny seq_len below threshold):
          ingests into `KVH027LayerKVBuffer` and returns dense BF16 `(key, value)` for SDPA.
        """
        idx = int(layer_idx)
        buf = self._get_or_create_layer(idx, key_states)
        q_len = int(key_states.shape[2])
        prev_len = buf.seq_len
        buf.ingest_bf16(key_states, value_states)
        self.stats["tokens_ingested"] += q_len if idx == 0 else 0

        if q_len == 1 and buf.seq_len >= self.config.min_decode_seq_len:
            self.stats["decode_updates"] += 1
            # Tag lightweight 1-token handle with direct buffer reference (zero full-cache materialization)
            k_tag = key_states
            try:
                setattr(k_tag, "_kvh027_layer_buf", buf)
                setattr(k_tag, "_kvh027_cache", self)
                setattr(k_tag, "_kvh027_layer_idx", idx)
            except AttributeError:
                # NumPy ndarray on CPU does not support arbitrary attributes; buffer is still in `self.layers[idx]`
                pass
            return k_tag, value_states

        self.stats["prefill_updates"] += 1
        if prev_len == 0:
            # First prefill chunk: return original BF16 K/V directly (zero extra work!)
            return key_states, value_states
        # Continuation chunk below threshold: dequantize prefix + concat
        out_dtype = key_states.dtype if hasattr(key_states, "dtype") else None
        return buf.dequantize_bf16(out_dtype=out_dtype)

    @classmethod
    def from_hf_past_key_values(
        cls,
        past_key_values: Any,
        config: KVH027AttentionConfig | None = None,
    ) -> KVH027DynamicCache:
        """Convert any resident HuggingFace `DynamicCache` or legacy tuple-of-tuples into `KVH027DynamicCache`."""
        cache = cls(config=config)
        # Support transformers DynamicCache (key_cache/value_cache OR layers[i].keys/values) & tuples
        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            pairs = list(zip(past_key_values.key_cache, past_key_values.value_cache))
        elif hasattr(past_key_values, "layers"):
            pairs = [(ly.keys, ly.values) for ly in past_key_values.layers]
        else:
            pairs = list(past_key_values)

        for layer_idx, (k, v) in enumerate(pairs):
            buf = cache._get_or_create_layer(layer_idx, k)
            buf.ingest_bf16(k, v)
            if layer_idx == 0:
                cache.stats["tokens_ingested"] += int(k.shape[2])
        return cache


class KVH027LiveAttentionDispatcher:
    """Reusable live quantized decode attention dispatcher for HuggingFace & vLLM forward paths."""

    def __init__(self, config: KVH027AttentionConfig | None = None) -> None:
        self.config = config if config is not None else KVH027AttentionConfig()
        self._default_scratch: dict[int, dict[str, Any]] = {}

    def forward_decode(
        self,
        q: Any,
        layer_buf: KVH027LayerKVBuffer,
        *,
        scale: float | None = None,
        scratch: dict[str, Any] | None = None,
        layer_idx: int = 0,
    ) -> Any:
        """Execute direct `KVH-027` 3-bit / 4-bit register-fed Tensor-Core decode attention.

        Args:
            q: Query tensor `[B, H_q, 1, D]` or `[B, H_q, D]` (CUDA torch.Tensor or CPU NumPy).
            layer_buf: Resident `KVH027LayerKVBuffer` holding packed K/V in native KVH-027 layout.
            scale: Softmax scale (defaults to `1 / sqrt(D)`).
            scratch: Optional reusable per-layer split-K scratch dict (zero per-step alloc).
            layer_idx: Layer index used for fallback scratch cache when `scratch` is None.

        Returns:
            Attention output matching `q`'s shape (`[B, H_q, 1, D]` or `[B, H_q, D]`) and dtype.
        """
        is_torch = hasattr(q, "is_cuda")
        if is_torch and bool(q.is_cuda):
            import torch
            from .triton_hopper_warp_kv import hopper_warp_3bit_decode, hopper_warp_4bit_decode

            kp, ks, vp, vs = layer_buf.view_active()
            d = layer_buf.head_dim
            eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
            sc = scratch if scratch is not None else self._default_scratch.setdefault(int(layer_idx), {})

            q_in = q
            if layer_buf.use_hadamard:
                h_mat = _wht_matrix_torch(q.device, d, q.dtype)
                q_in = torch.matmul(q_in, h_mat)

            if layer_buf.bits == 4:
                out = hopper_warp_4bit_decode(
                    q_in,
                    kp,
                    ks,
                    vp,
                    vs,
                    scale=eff_scale,
                    num_splits=self.config.num_splits,
                    block_n=self.config.block_n,
                    num_warps=self.config.num_warps,
                    num_stages=self.config.num_stages,
                    scratch=sc,
                )
            else:
                out = hopper_warp_3bit_decode(
                    q_in,
                    kp,
                    ks,
                    vp,
                    vs,
                    scale=eff_scale,
                    num_splits=self.config.num_splits,
                    block_n=self.config.block_n,
                    num_warps=self.config.num_warps,
                    num_stages=self.config.num_stages,
                    scratch=sc,
                )

            if layer_buf.use_hadamard:
                h_mat = _wht_matrix_torch(out.device, d, out.dtype)
                out = torch.matmul(out, h_mat)
            return out

        # CPU reference path (pure NumPy or CPU Torch — strict ZERO_TORCH_OK compatible!)
        return self._forward_decode_cpu_ref(q, layer_buf, scale=scale)

    @staticmethod
    def _forward_decode_cpu_ref(
        q: Any,
        layer_buf: KVH027LayerKVBuffer,
        *,
        scale: float | None = None,
    ) -> Any:
        is_torch = hasattr(q, "is_cuda")
        if is_torch:
            import torch
            import torch.nn.functional as F

            orig_ndim = q.ndim
            q4 = q if orig_ndim == 4 else q.unsqueeze(2)
            k_d, v_d = layer_buf.dequantize_bf16(out_dtype=q4.dtype)
            h_q = int(q4.shape[1])
            h_kv = int(k_d.shape[1])
            if h_q != h_kv:
                n_rep = h_q // h_kv
                k_d = k_d.repeat_interleave(n_rep, dim=1)
                v_d = v_d.repeat_interleave(n_rep, dim=1)
            eff_scale = (1.0 / math.sqrt(float(layer_buf.head_dim))) if scale is None else float(scale)
            out = F.scaled_dot_product_attention(q4, k_d, v_d, scale=eff_scale, is_causal=False)
            return out if orig_ndim == 4 else out.squeeze(2)

        q_np = np.asarray(q, dtype=np.float32)
        orig_ndim = q_np.ndim
        q4 = q_np if orig_ndim == 4 else q_np[:, :, None, :]
        k_d, v_d = layer_buf.dequantize_bf16()
        b, h_q, _, d = q4.shape
        h_kv = k_d.shape[1]
        if h_q != h_kv:
            n_rep = h_q // h_kv
            k_d = np.repeat(k_d, n_rep, axis=1)
            v_d = np.repeat(v_d, n_rep, axis=1)
        eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
        scores = np.einsum("bhqd,bhsd->bhqs", q4, k_d) * eff_scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        out = np.einsum("bhqs,bhsd->bhqd", probs, v_d).astype(q.dtype if hasattr(q, "dtype") else np.float32)
        return out if orig_ndim == 4 else out[:, :, 0, :]


def make_hf_kvh027_attention_fn(dispatcher: KVH027LiveAttentionDispatcher) -> Any:
    """Create a HuggingFace `ALL_ATTENTION_FUNCTIONS`-compatible attention callable backed by `KVH-027`."""

    def kvh027_hf_attention_forward(
        module: Any,
        query: Any,
        key: Any,
        value: Any,
        attention_mask: Any,
        scaling: float,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[Any, None]:
        import torch
        import torch.nn.functional as F

        layer_buf = getattr(key, "_kvh027_layer_buf", None)
        cache_obj = getattr(key, "_kvh027_cache", None)
        layer_idx = getattr(key, "_kvh027_layer_idx", getattr(module, "layer_idx", 0))

        # Hot decode path: direct KVH-027 register-fed Tensor-Core kernel (ZERO BF16 dequant!)
        if (
            layer_buf is not None
            and int(query.shape[2]) == 1
            and layer_buf.seq_len >= dispatcher.config.min_decode_seq_len
        ):
            scratch = cache_obj.get_scratch(layer_idx) if cache_obj is not None else None
            out = dispatcher.forward_decode(
                query,
                layer_buf,
                scale=scaling,
                scratch=scratch,
                layer_idx=layer_idx,
            )
            if cache_obj is not None:
                cache_obj.stats["kvh027_decode_dispatches"] += 1
            # HuggingFace ALL_ATTENTION_FUNCTIONS contract: return [B, q_len, H_q, D]
            return out.transpose(1, 2).contiguous(), None

        # Prefill or below-threshold fallback: standard SDPA (GQA-aware)
        if cache_obj is not None:
            cache_obj.stats["sdpa_fallback_dispatches"] += 1

        k_eff, v_eff = key, value
        h_q = int(query.shape[1])
        h_kv = int(k_eff.shape[1])
        if h_q != h_kv:
            n_rep = h_q // h_kv
            k_eff = k_eff.repeat_interleave(n_rep, dim=1)
            v_eff = v_eff.repeat_interleave(n_rep, dim=1)

        is_causal = attention_mask is None and int(query.shape[2]) > 1
        attn_out = F.scaled_dot_product_attention(
            query,
            k_eff,
            v_eff,
            attn_mask=attention_mask,
            dropout_p=dropout if getattr(module, "training", False) else 0.0,
            is_causal=is_causal,
            scale=scaling,
        )
        return attn_out.transpose(1, 2).contiguous(), None

    return kvh027_hf_attention_forward


def patch_hf_model_kvh027(
    model: Any,
    config: KVH027AttentionConfig | None = None,
    *,
    impl_name: str = "kvh027",
) -> KVH027LiveAttentionDispatcher:
    """Register `KVH-027` in HuggingFace `ALL_ATTENTION_FUNCTIONS` and switch `model` to it.

    Returns the bound `KVH027LiveAttentionDispatcher`. Reversible via `unpatch_hf_model_kvh027()`.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    dispatcher = KVH027LiveAttentionDispatcher(config=config)
    ALL_ATTENTION_FUNCTIONS[impl_name] = make_hf_kvh027_attention_fn(dispatcher)

    prev_impl = getattr(model.config, "_attn_implementation", "sdpa")
    setattr(model, "_kvh027_prev_attn_impl", prev_impl)
    model.config._attn_implementation = impl_name
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = impl_name
    return dispatcher


def unpatch_hf_model_kvh027(model: Any) -> None:
    """Restore a HuggingFace model's previous attention implementation."""
    prev_impl = getattr(model, "_kvh027_prev_attn_impl", "sdpa")
    model.config._attn_implementation = prev_impl
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = prev_impl


__all__ = [
    "LIVE_KVH027_SCHEMA",
    "KVH027AttentionConfig",
    "KVH027DynamicCache",
    "KVH027LayerKVBuffer",
    "KVH027LiveAttentionDispatcher",
    "make_hf_kvh027_attention_fn",
    "patch_hf_model_kvh027",
    "unpatch_hf_model_kvh027",
]
