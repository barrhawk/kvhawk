"""KVH-253 KVMark Inner-Tensor Fragile Watermarking & KVH-239 Isonomy Constant-Time Isolation.

Zero-PyTorch CPU default (`ZERO_TORCH_OK`):
    Uses Python standard library + NumPy ONLY at module load. Never imports `torch`,
    `triton`, or `transformers`. Works seamlessly with `DualKV3BitCodec`, `.kvimage`,
    and `.kvskill` 3-bit quantized KV tensors (`packed_3bit` uint8 + `norms` float16)
    as well as unpacked 3-bit indices (`uint8` in `{0..7}`).

Core components:
1. `KVMarkWatermarker` (`KVH-253` — Inner-Tensor Fragile Cryptographic Watermark):
   - Embeds a keyed `BLAKE2b` MAC tag (`tag_bits`, default 64 bits) directly inside
     the quantized 3-bit KV tensor's own LSB subspace (FP16 norm/scale mantissa LSBs
     and/or keyed pseudorandom 3-bit index LSBs) with ZERO external sidecar bytes.
   - Domain-separated binding to `(tenant_id, model_weight_sha, sharing_group_id,
     skill_id, layer_idx, kind, block_idx, seq_offset, tensor_shapes, masked_tensor_bytes)`.
   - Survives benign lossless round-trip with 100% verification (0% FPR).
   - Detects >= 1-bit in-memory tensor tampering, cross-block/cross-layer/K-V swaps,
     and HijackKV poisoning with `1 - 2^{-tag_bits}` TPR (`~100%` at 64-bit tags),
     while keeping dequantized cosine similarity `> 0.9999`.

2. `IsonomyScheduler` (`KVH-239` — Constant-Time `B=16` Timing-Side-Channel Isolation):
   - Enforces `sharing_group_id` tenant isolation and eliminates shared-prefix
     cache-hit vs cache-miss timing side channels via public-length-only quantized
     bucket dispatch, fixed `B=16` dummy-slot batch padding, optional dummy-work
     padding, and sub-millisecond lattice-quantized constant-time release barriers.
   - Includes pure-NumPy statistical side-channel audit utilities: exact Mann-Whitney
     ROC-AUC, two-sample Kolmogorov-Smirnov test (`D`, `p_value`), and binned
     mutual information estimator (`bits`).
"""
from __future__ import annotations

import hashlib
import hmac
import math
import struct
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from .dual_kv_paging import pack_3bit_np, unpack_3bit_np

KVMARK_SCHEMA = "kvhawk.kvmark/v1"
ISONOMY_SCHEMA = "kvhawk.isonomy/v1"

_KVMARK_MASTER_PERSON = b"KVMARK_MKEY_V1\x00\x00"  # 16 bytes
_KVMARK_TAG_PERSON = b"KVMARK_TAG_V1\x00\x00\x00"     # 16 bytes
_KVMARK_POS_PERSON = b"KVMARK_POS_V1\x00\x00\x00"     # 16 bytes

CarrierMode = Literal["hybrid", "scale_lsb", "index_lsb"]
VALID_CARRIER_MODES: tuple[str, ...] = ("hybrid", "scale_lsb", "index_lsb")
VALID_TAG_BITS: tuple[int, ...] = (32, 48, 64, 96, 128)


class KVMarkError(RuntimeError):
    """Base exception for KVH-253 KVMark inner-tensor watermarking."""


class KVMarkTamperError(KVMarkError):
    """Raised when KVH-253 KVMark detects in-memory tampering, swap, or poisoning."""

    def __init__(
        self,
        message: str,
        *,
        context: KVMarkBlockContext | None = None,
        expected_tag_hex: str = "",
        observed_tag_hex: str = "",
        reason: str = "tag_mismatch",
    ) -> None:
        super().__init__(message)
        self.context = context
        self.expected_tag_hex = str(expected_tag_hex)
        self.observed_tag_hex = str(observed_tag_hex)
        self.reason = str(reason)


class IsonomyViolationError(RuntimeError):
    """Raised when KVH-239 Isonomy tenant isolation or batch invariants are violated."""


def _to_bytes_key(key: bytes | str) -> bytes:
    if isinstance(key, bytes):
        if len(key) == 0:
            raise ValueError("Key must be non-empty")
        return key
    if isinstance(key, str):
        b = key.encode("utf-8")
        if len(b) == 0:
            raise ValueError("Key must be non-empty")
        return b
    raise TypeError(f"Expected bytes or str key, got {type(key).__name__}")


def _encode_str_field(s: str) -> bytes:
    raw = str(s).encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


# ---------------------------------------------------------------------------
# 1. KVH-253: KVMark Inner-Tensor Fragile Cryptographic Watermarker
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KVMarkBlockContext:
    """Domain-separation metadata bound cryptographically into a KV block's inner tag."""

    tenant_id: str
    model_weight_sha: str
    layer_idx: int
    kind: str  # "k" or "v"
    block_idx: int
    seq_offset: int = 0
    sharing_group_id: str = ""
    skill_id: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("k", "v"):
            raise ValueError(f"kind must be 'k' or 'v', got {self.kind!r}")
        if self.layer_idx < 0 or self.block_idx < 0 or self.seq_offset < 0:
            raise ValueError(
                f"Negative index in KVMarkBlockContext: layer={self.layer_idx}, "
                f"block={self.block_idx}, seq_offset={self.seq_offset}"
            )

    def canonical_bytes(self) -> bytes:
        return b"".join(
            (
                _encode_str_field(self.tenant_id),
                _encode_str_field(self.model_weight_sha),
                _encode_str_field(self.sharing_group_id),
                _encode_str_field(self.skill_id),
                _encode_str_field(self.kind),
                struct.pack("<qqq", int(self.layer_idx), int(self.block_idx), int(self.seq_offset)),
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVMarkEmbedStats:
    """Telemetry returned when embedding a KVMark inner-tensor watermark."""

    tag_bits: int
    scale_carrier_bits: int
    index_carrier_bits: int
    bits_flipped: int
    tag_hex: str
    embed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVMarkVerifyResult:
    """Verification outcome for a single KVMark-watermarked block."""

    valid: bool
    tag_bits: int
    expected_tag_hex: str
    observed_tag_hex: str
    verify_ms: float
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVMarkLayerSummary:
    """Verification outcome across all layers/blocks of a KV cache or `.kvimage`."""

    valid: bool
    total_blocks: int
    failed_blocks: int
    first_failure: dict[str, Any] | None
    total_verify_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KVMarkWatermarker:
    """Keyed fragile watermark embedded directly inside 3-bit quantized KV tensors.

    Embeds a `tag_bits`-bit keyed BLAKE2b MAC directly into a keyed pseudorandom
    LSB subspace of the block's FP16 norms (`norms_fp16`) and/or packed 3-bit
    quantized indices (`packed_3bit`), requiring zero external sidecar bytes.

    Carrier modes:
      - `"hybrid"` (default): Places `min_index_bits` (default 8) tag bits in keyed
        3-bit index LSBs and the remaining `tag_bits - min_index_bits` in keyed FP16
        norm mantissa LSBs (falling back to more index LSBs if the block has fewer
        vectors than scale bits). Binds both scales and indices while keeping
        cosine similarity > 0.9999.
      - `"scale_lsb"`: Places all `tag_bits` in keyed FP16 norm mantissa LSBs
        (exact 1.000000 cosine similarity; requires `n_vecs >= tag_bits`).
      - `"index_lsb"`: Places all `tag_bits` in keyed 3-bit index LSBs
        (requires `n_vecs * head_dim >= tag_bits`).
    """

    def __init__(
        self,
        master_key: bytes | str,
        *,
        tag_bits: int = 64,
        carrier_mode: CarrierMode = "hybrid",
        min_index_bits: int = 8,
    ) -> None:
        raw_key = _to_bytes_key(master_key)
        if tag_bits not in VALID_TAG_BITS:
            raise ValueError(f"tag_bits must be one of {VALID_TAG_BITS}, got {tag_bits}")
        if carrier_mode not in VALID_CARRIER_MODES:
            raise ValueError(f"carrier_mode must be one of {VALID_CARRIER_MODES}, got {carrier_mode!r}")
        if min_index_bits < 0 or min_index_bits > tag_bits:
            raise ValueError(f"min_index_bits must be in [0, {tag_bits}], got {min_index_bits}")

        self.tag_bits = int(tag_bits)
        self.tag_bytes = self.tag_bits // 8
        self.carrier_mode: CarrierMode = carrier_mode
        self.min_index_bits = int(min_index_bits)

        # Derive independent 32-byte subkeys for tag MAC and carrier-position selection.
        self._tag_key = hashlib.blake2b(
            b"tag" + raw_key, digest_size=32, person=_KVMARK_MASTER_PERSON
        ).digest()
        self._pos_key = hashlib.blake2b(
            b"pos" + raw_key, digest_size=32, person=_KVMARK_MASTER_PERSON
        ).digest()

    # -- Keyed pseudorandom carrier selection -------------------------------
    def _sample_unique_positions(
        self,
        domain_tag: bytes,
        context_bytes: bytes,
        population: int,
        count: int,
    ) -> list[int]:
        if count <= 0:
            return []
        if count > population:
            raise ValueError(f"Cannot select {count} unique carrier positions from population {population}")
        chosen: list[int] = []
        seen: set[int] = set()
        counter = 0
        while len(chosen) < count:
            h = hashlib.blake2b(
                digest_size=64,
                key=self._pos_key,
                person=_KVMARK_POS_PERSON,
            )
            h.update(domain_tag)
            h.update(context_bytes)
            h.update(struct.pack("<I", counter))
            digest = h.digest()
            counter += 1
            for off in range(0, 64, 8):
                val = struct.unpack_from("<Q", digest, off)[0] % population
                if val not in seen:
                    seen.add(val)
                    chosen.append(int(val))
                    if len(chosen) == count:
                        break
        return chosen

    def _resolve_carrier_plan(
        self,
        n_vecs: int,
        head_dim: int,
        context_bytes: bytes,
    ) -> tuple[list[int], list[int]]:
        total_coords = n_vecs * head_dim
        if self.carrier_mode == "scale_lsb":
            if n_vecs < self.tag_bits:
                raise ValueError(
                    f"scale_lsb mode requires n_vecs >= {self.tag_bits}, got {n_vecs}"
                )
            n_scale = self.tag_bits
            n_idx = 0
        elif self.carrier_mode == "index_lsb":
            if total_coords < self.tag_bits:
                raise ValueError(
                    f"index_lsb mode requires n_vecs * head_dim >= {self.tag_bits}, got {total_coords}"
                )
            n_scale = 0
            n_idx = self.tag_bits
        else:
            # hybrid: prefer FP16 norm LSBs + at least min_index_bits in 3-bit index LSBs
            max_scale = min(n_vecs, self.tag_bits - self.min_index_bits)
            n_scale = max(0, max_scale)
            n_idx = self.tag_bits - n_scale
            if n_idx > total_coords:
                raise ValueError(
                    f"Block too small for {self.tag_bits}-bit watermark: "
                    f"n_vecs={n_vecs}, total_coords={total_coords}"
                )

        scale_pos = self._sample_unique_positions(b"S", context_bytes, n_vecs, n_scale)
        idx_pos = self._sample_unique_positions(b"I", context_bytes, total_coords, n_idx)
        return scale_pos, idx_pos

    # -- Packed 3-bit coordinate LSB addressing -----------------------------
    @staticmethod
    def _validate_packed_block(
        packed_3bit: np.ndarray,
        norms_fp16: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int, int, int]:
        p = np.asarray(packed_3bit)
        n = np.asarray(norms_fp16)
        if p.dtype != np.uint8:
            raise TypeError(f"packed_3bit must have dtype uint8, got {p.dtype}")
        if n.dtype != np.float16:
            raise TypeError(f"norms_fp16 must have dtype float16, got {n.dtype}")
        if p.ndim < 2:
            raise ValueError(f"packed_3bit must have >= 2 dims [..., packed_dim], got shape {p.shape}")
        if p.shape[:-1] != n.shape:
            raise ValueError(
                f"Shape mismatch: packed_3bit prefix {p.shape[:-1]} != norms_fp16 {n.shape}"
            )
        packed_dim = int(p.shape[-1])
        if packed_dim == 0 or packed_dim % 3 != 0:
            raise ValueError(f"packed_3bit last dim must be a positive multiple of 3, got {packed_dim}")
        head_dim = (packed_dim // 3) * 8
        n_vecs = int(n.size)
        return p, n, n_vecs, head_dim, packed_dim

    @staticmethod
    def _coord_to_byte_bit(pos: int, head_dim: int, packed_dim: int) -> tuple[int, int]:
        vec_i = pos // head_dim
        coord_i = pos % head_dim
        group_i = coord_i >> 3
        j = coord_i & 7
        bit_off = 3 * j
        byte_idx = vec_i * packed_dim + group_i * 3 + (bit_off >> 3)
        bit_mask = 1 << (bit_off & 7)
        return byte_idx, bit_mask

    def _compute_tag(
        self,
        masked_packed_u8: np.ndarray,
        masked_norms_u16: np.ndarray,
        *,
        shape_packed: tuple[int, ...],
        shape_norms: tuple[int, ...],
        context_bytes: bytes,
    ) -> bytes:
        h = hashlib.blake2b(
            digest_size=self.tag_bytes,
            key=self._tag_key,
            person=_KVMARK_TAG_PERSON,
        )
        h.update(context_bytes)
        h.update(struct.pack("<II", self.tag_bits, len(shape_packed)))
        for dim in shape_packed:
            h.update(struct.pack("<Q", int(dim)))
        h.update(struct.pack("<I", len(shape_norms)))
        for dim in shape_norms:
            h.update(struct.pack("<Q", int(dim)))
        h.update(memoryview(masked_packed_u8))
        h.update(memoryview(masked_norms_u16))
        return h.digest()

    @staticmethod
    def _bytes_to_bits(tag: bytes) -> list[int]:
        bits: list[int] = []
        for byte in tag:
            for shift in range(8):
                bits.append((byte >> shift) & 1)
        return bits

    @staticmethod
    def _bits_to_bytes(bits: Sequence[int]) -> bytes:
        n_bytes = len(bits) // 8
        out = bytearray(n_bytes)
        for bi in range(n_bytes):
            v = 0
            base = bi * 8
            for shift in range(8):
                if bits[base + shift]:
                    v |= 1 << shift
            out[bi] = v
        return bytes(out)

    # -- Public packed 3-bit API --------------------------------------------
    def embed_block(
        self,
        packed_3bit: np.ndarray,
        norms_fp16: np.ndarray,
        *,
        context: KVMarkBlockContext,
        inplace: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, KVMarkEmbedStats]:
        """Embed a keyed fragile KVMark tag directly into `(packed_3bit, norms_fp16)`."""
        t0 = time.perf_counter_ns()
        p_in, n_in, n_vecs, head_dim, packed_dim = self._validate_packed_block(packed_3bit, norms_fp16)

        p_work = np.ascontiguousarray(p_in) if (not inplace or not p_in.flags.c_contiguous) else p_in
        if not inplace and p_work is p_in:
            p_work = p_in.copy()
        n_work = np.ascontiguousarray(n_in) if (not inplace or not n_in.flags.c_contiguous) else n_in
        if not inplace and n_work is n_in:
            n_work = n_in.copy()

        context_bytes = context.canonical_bytes()
        scale_pos, idx_pos = self._resolve_carrier_plan(n_vecs, head_dim, context_bytes)

        p_flat = p_work.ravel()
        n_u16 = n_work.view(np.uint16).ravel()

        # Save pre-embed LSBs to measure exact bit-flip count, then clear carriers.
        orig_bits: list[int] = []
        for sp in scale_pos:
            orig_bits.append(int(n_u16[sp] & 1))
            n_u16[sp] &= 0xFFFE

        idx_addr: list[tuple[int, int]] = []
        for ip in idx_pos:
            b_idx, mask = self._coord_to_byte_bit(ip, head_dim, packed_dim)
            idx_addr.append((b_idx, mask))
            orig_bits.append(1 if (int(p_flat[b_idx]) & mask) else 0)
            p_flat[b_idx] &= (~mask) & 0xFF

        tag = self._compute_tag(
            p_flat,
            n_u16,
            shape_packed=p_work.shape,
            shape_norms=n_work.shape,
            context_bytes=context_bytes,
        )
        tag_bits_list = self._bytes_to_bits(tag)

        # Write tag bits into cleared carrier positions.
        n_scale = len(scale_pos)
        for i, sp in enumerate(scale_pos):
            if tag_bits_list[i]:
                n_u16[sp] |= 1

        for j, (b_idx, mask) in enumerate(idx_addr):
            if tag_bits_list[n_scale + j]:
                p_flat[b_idx] |= mask

        flips = sum(1 for a, b in zip(orig_bits, tag_bits_list) if a != b)
        embed_ms = (time.perf_counter_ns() - t0) / 1e6
        stats = KVMarkEmbedStats(
            tag_bits=self.tag_bits,
            scale_carrier_bits=len(scale_pos),
            index_carrier_bits=len(idx_pos),
            bits_flipped=flips,
            tag_hex=tag.hex(),
            embed_ms=embed_ms,
        )
        return p_work, n_work, stats

    def verify_block(
        self,
        packed_3bit: np.ndarray,
        norms_fp16: np.ndarray,
        *,
        context: KVMarkBlockContext,
    ) -> KVMarkVerifyResult:
        """Verify the inner-tensor KVMark tag without mutating caller buffers."""
        t0 = time.perf_counter_ns()
        p_in, n_in, n_vecs, head_dim, packed_dim = self._validate_packed_block(packed_3bit, norms_fp16)

        p_copy = np.ascontiguousarray(p_in).copy()
        n_copy = np.ascontiguousarray(n_in).copy()

        context_bytes = context.canonical_bytes()
        scale_pos, idx_pos = self._resolve_carrier_plan(n_vecs, head_dim, context_bytes)

        p_flat = p_copy.ravel()
        n_u16 = n_copy.view(np.uint16).ravel()

        obs_bits: list[int] = []
        for sp in scale_pos:
            obs_bits.append(int(n_u16[sp] & 1))
            n_u16[sp] &= 0xFFFE

        for ip in idx_pos:
            b_idx, mask = self._coord_to_byte_bit(ip, head_dim, packed_dim)
            obs_bits.append(1 if (int(p_flat[b_idx]) & mask) else 0)
            p_flat[b_idx] &= (~mask) & 0xFF

        obs_tag = self._bits_to_bytes(obs_bits)
        exp_tag = self._compute_tag(
            p_flat,
            n_u16,
            shape_packed=p_copy.shape,
            shape_norms=n_copy.shape,
            context_bytes=context_bytes,
        )
        ok = hmac.compare_digest(obs_tag, exp_tag)
        verify_ms = (time.perf_counter_ns() - t0) / 1e6
        return KVMarkVerifyResult(
            valid=ok,
            tag_bits=self.tag_bits,
            expected_tag_hex=exp_tag.hex(),
            observed_tag_hex=obs_tag.hex(),
            verify_ms=verify_ms,
            reason="ok" if ok else "tag_mismatch",
        )

    def verify_block_or_raise(
        self,
        packed_3bit: np.ndarray,
        norms_fp16: np.ndarray,
        *,
        context: KVMarkBlockContext,
    ) -> KVMarkVerifyResult:
        res = self.verify_block(packed_3bit, norms_fp16, context=context)
        if not res.valid:
            raise KVMarkTamperError(
                f"KVMark verification failed for layer={context.layer_idx} "
                f"kind={context.kind} block={context.block_idx} tenant={context.tenant_id!r}",
                context=context,
                expected_tag_hex=res.expected_tag_hex,
                observed_tag_hex=res.observed_tag_hex,
                reason=res.reason,
            )
        return res

    # -- Convenience unpacked 3-bit API -------------------------------------
    def embed_unpacked_block(
        self,
        indices_3bit: np.ndarray,
        norms_fp16: np.ndarray,
        *,
        context: KVMarkBlockContext,
    ) -> tuple[np.ndarray, np.ndarray, KVMarkEmbedStats]:
        """Embed KVMark into unpacked 3-bit indices (`uint8` in `{0..7}`) + FP16 norms."""
        idx = np.asarray(indices_3bit, dtype=np.uint8)
        if idx.size > 0 and int(idx.max()) > 7:
            raise ValueError(f"Unpacked 3-bit indices must be in 0..7, got max={int(idx.max())}")
        packed = pack_3bit_np(idx)
        p_wm, n_wm, stats = self.embed_block(packed, norms_fp16, context=context, inplace=True)
        return unpack_3bit_np(p_wm), n_wm, stats

    def verify_unpacked_block(
        self,
        indices_3bit: np.ndarray,
        norms_fp16: np.ndarray,
        *,
        context: KVMarkBlockContext,
    ) -> KVMarkVerifyResult:
        """Verify KVMark on unpacked 3-bit indices (`uint8` in `{0..7}`) + FP16 norms."""
        idx = np.asarray(indices_3bit, dtype=np.uint8)
        if idx.size > 0 and int(idx.max()) > 7:
            return KVMarkVerifyResult(
                valid=False,
                tag_bits=self.tag_bits,
                expected_tag_hex="",
                observed_tag_hex="",
                verify_ms=0.0,
                reason="invalid_3bit_index_range",
            )
        packed = pack_3bit_np(idx)
        return self.verify_block(packed, norms_fp16, context=context)

    # -- Multi-layer `.kvimage` / `.kvskill` container API ------------------
    def embed_kv_layers(
        self,
        layers: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        *,
        tenant_id: str,
        model_weight_sha: str,
        block_tokens: int = 32,
        sharing_group_id: str = "",
        skill_id: str = "",
        inplace: bool = False,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]]:
        """Embed KVMark across all layers `[(k_packed, k_norms, v_packed, v_norms), ...]`.

        Expected tensor shapes per layer:
          - `k_packed`, `v_packed`: `[T, H, packed_dim]` uint8
          - `k_norms`, `v_norms`: `[T, H]` float16
        """
        if block_tokens <= 0:
            raise ValueError(f"block_tokens must be > 0, got {block_tokens}")
        t0 = time.perf_counter_ns()
        out_layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        total_blocks = 0
        total_flips = 0
        total_bits = 0

        for layer_idx, (kp, kn, vp, vn) in enumerate(layers):
            kp_w = kp if inplace else kp.copy()
            kn_w = kn if inplace else kn.copy()
            vp_w = vp if inplace else vp.copy()
            vn_w = vn if inplace else vn.copy()
            n_tokens = int(kp_w.shape[0])
            if int(vp_w.shape[0]) != n_tokens:
                raise ValueError(f"Layer {layer_idx} K/V token mismatch: {n_tokens} vs {vp_w.shape[0]}")

            b_idx = 0
            for start in range(0, n_tokens, block_tokens):
                end = min(start + block_tokens, n_tokens)
                for kind, p_arr, n_arr in (("k", kp_w, kn_w), ("v", vp_w, vn_w)):
                    ctx = KVMarkBlockContext(
                        tenant_id=tenant_id,
                        model_weight_sha=model_weight_sha,
                        layer_idx=layer_idx,
                        kind=kind,
                        block_idx=b_idx,
                        seq_offset=start,
                        sharing_group_id=sharing_group_id,
                        skill_id=skill_id,
                    )
                    p_blk, n_blk, st = self.embed_block(
                        p_arr[start:end], n_arr[start:end], context=ctx, inplace=True
                    )
                    p_arr[start:end] = p_blk
                    n_arr[start:end] = n_blk
                    total_blocks += 1
                    total_flips += st.bits_flipped
                    total_bits += st.tag_bits
                b_idx += 1

            out_layers.append((kp_w, kn_w, vp_w, vn_w))

        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        summary = {
            "num_layers": len(layers),
            "block_tokens": int(block_tokens),
            "total_blocks": total_blocks,
            "total_tag_bits": total_bits,
            "total_bits_flipped": total_flips,
            "total_embed_ms": elapsed_ms,
        }
        return out_layers, summary

    def verify_kv_layers(
        self,
        layers: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        *,
        tenant_id: str,
        model_weight_sha: str,
        block_tokens: int = 32,
        sharing_group_id: str = "",
        skill_id: str = "",
        raise_on_tamper: bool = False,
    ) -> KVMarkLayerSummary:
        """Verify KVMark across all layers `[(k_packed, k_norms, v_packed, v_norms), ...]`."""
        if block_tokens <= 0:
            raise ValueError(f"block_tokens must be > 0, got {block_tokens}")
        t0 = time.perf_counter_ns()
        total_blocks = 0
        failed_blocks = 0
        first_failure: dict[str, Any] | None = None

        for layer_idx, (kp, kn, vp, vn) in enumerate(layers):
            n_tokens = int(kp.shape[0])
            b_idx = 0
            for start in range(0, n_tokens, block_tokens):
                end = min(start + block_tokens, n_tokens)
                for kind, p_arr, n_arr in (("k", kp, kn), ("v", vp, vn)):
                    ctx = KVMarkBlockContext(
                        tenant_id=tenant_id,
                        model_weight_sha=model_weight_sha,
                        layer_idx=layer_idx,
                        kind=kind,
                        block_idx=b_idx,
                        seq_offset=start,
                        sharing_group_id=sharing_group_id,
                        skill_id=skill_id,
                    )
                    res = self.verify_block(p_arr[start:end], n_arr[start:end], context=ctx)
                    total_blocks += 1
                    if not res.valid:
                        failed_blocks += 1
                        if first_failure is None:
                            first_failure = {
                                "context": ctx.to_dict(),
                                "expected_tag_hex": res.expected_tag_hex,
                                "observed_tag_hex": res.observed_tag_hex,
                                "reason": res.reason,
                            }
                        if raise_on_tamper:
                            raise KVMarkTamperError(
                                f"KVMark layer verification failed at layer={layer_idx} "
                                f"kind={kind} block={b_idx}",
                                context=ctx,
                                expected_tag_hex=res.expected_tag_hex,
                                observed_tag_hex=res.observed_tag_hex,
                                reason=res.reason,
                            )
                b_idx += 1

        total_ms = (time.perf_counter_ns() - t0) / 1e6
        return KVMarkLayerSummary(
            valid=(failed_blocks == 0),
            total_blocks=total_blocks,
            failed_blocks=failed_blocks,
            first_failure=first_failure,
            total_verify_ms=total_ms,
        )


# ---------------------------------------------------------------------------
# 2. KVH-239: Isonomy Constant-Time B=16 Multi-Tenant Timing Isolation
# ---------------------------------------------------------------------------
DEFAULT_TOKEN_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192)


@dataclass
class IsonomyBucketConfig:
    """Public constant-time dispatch configuration for KVH-239 `IsonomyScheduler`."""

    max_batch_size: int = 16
    token_bucket_boundaries: tuple[int, ...] = DEFAULT_TOKEN_BUCKETS
    quantum_ms: float = 5.0
    bucket_target_ms: dict[int, float] = field(default_factory=dict)
    default_ms_per_1k_tokens: float = 25.0
    base_overhead_ms: float = 15.0
    enable_dummy_work: bool = True
    spin_tail_ms: float = 1.5
    enforce_sharing_group: bool = True

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be > 0, got {self.max_batch_size}")
        if self.quantum_ms <= 0.0:
            raise ValueError(f"quantum_ms must be > 0, got {self.quantum_ms}")
        if not self.token_bucket_boundaries:
            raise ValueError("token_bucket_boundaries must be non-empty")
        sorted_bounds = tuple(sorted(set(int(b) for b in self.token_bucket_boundaries)))
        if sorted_bounds[0] <= 0:
            raise ValueError("token_bucket_boundaries must be positive integers")
        self.token_bucket_boundaries = sorted_bounds


@dataclass(frozen=True)
class IsonomyRequest:
    """Incoming multi-tenant inference request descriptor."""

    request_id: str
    tenant_id: str
    sharing_group_id: str
    prompt_tokens: int
    max_new_tokens: int = 1
    prefix_hash: str = ""
    is_cache_hit: bool = False  # Internal cache state; NEVER read by bucketization!


@dataclass(frozen=True)
class IsonomyBatchSlot:
    """Single slot inside a fixed-shape `B=16` constant-time dispatch plan."""

    slot_idx: int
    is_dummy: bool
    request_id: str
    tenant_id: str
    sharing_group_id: str
    padded_prompt_tokens: int
    max_new_tokens: int


@dataclass(frozen=True)
class IsonomyBatchPlan:
    """Constant-time `B=16` padded batch schedule derived purely from public request metadata."""

    batch_id: int
    bucket_tokens: int
    target_release_ms: float
    quantum_ms: float
    active_count: int
    dummy_count: int
    padded_batch_size: int
    slots: tuple[IsonomyBatchSlot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "bucket_tokens": self.bucket_tokens,
            "target_release_ms": self.target_release_ms,
            "quantum_ms": self.quantum_ms,
            "active_count": self.active_count,
            "dummy_count": self.dummy_count,
            "padded_batch_size": self.padded_batch_size,
            "slots": [asdict(s) for s in self.slots],
        }


@dataclass(frozen=True)
class IsonomyDispatchMetrics:
    """Measured timing envelope for a single constant-time `IsonomyScheduler` dispatch."""

    raw_compute_ms: float
    dummy_work_ms: float
    release_wait_ms: float
    total_visible_ms: float
    bucket_tokens: int
    target_release_ms: float
    quantum_ms: float
    overran_target: bool
    active_count: int
    dummy_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IsonomyScheduler:
    """KVH-239 Constant-Time Quantized-Bucket Dispatcher for Multi-Tenant `B=16` Batches.

    Guarantees that an external timing observer cannot distinguish cache-hit from
    cache-miss or infer cross-tenant prefix overlap:
      1. Bucket assignment depends ONLY on public `(prompt_tokens, max_new_tokens)`.
      2. Every batch is padded to `padded_batch_size = max_batch_size` (default `B=16`)
         with deterministic dummy slots so batch kernel shape never leaks hit/miss counts.
      3. Responses are released on a strict lattice-quantized deadline
         `target_release_ms + k * quantum_ms` using optional dummy-work padding plus
         a hybrid sleep + high-precision spin-wait barrier.
      4. Prefix sharing is strictly gated by `sharing_group_id`.
    """

    def __init__(self, config: IsonomyBucketConfig | None = None) -> None:
        self.config = config or IsonomyBucketConfig()
        self._batch_counter = 0

    def quantize_ms(self, raw_ms: float) -> float:
        q = float(self.config.quantum_ms)
        return math.ceil(max(raw_ms, q) / q) * q

    def select_token_bucket(self, prompt_tokens: int) -> int:
        if prompt_tokens < 0:
            raise ValueError(f"prompt_tokens must be >= 0, got {prompt_tokens}")
        for bound in self.config.token_bucket_boundaries:
            if prompt_tokens <= bound:
                return bound
        # Power-of-two ceiling above largest configured boundary
        top = self.config.token_bucket_boundaries[-1]
        while top < prompt_tokens:
            top *= 2
        return top

    def target_release_ms_for_bucket(self, bucket_tokens: int) -> float:
        if bucket_tokens in self.config.bucket_target_ms:
            return self.quantize_ms(float(self.config.bucket_target_ms[bucket_tokens]))
        est = (
            float(self.config.base_overhead_ms)
            + (float(bucket_tokens) / 1000.0) * float(self.config.default_ms_per_1k_tokens)
        )
        return self.quantize_ms(est)

    def calibrate_bucket(
        self,
        bucket_tokens: int,
        miss_latencies_ms: Sequence[float],
        *,
        safety_factor: float = 1.12,
        percentile: float = 99.0,
    ) -> float:
        """Calibrate a bucket's public release deadline from offline miss-path latencies."""
        arr = np.asarray(miss_latencies_ms, dtype=np.float64)
        if arr.size == 0:
            raise ValueError("miss_latencies_ms must be non-empty")
        p_val = float(np.percentile(arr, percentile))
        target = self.quantize_ms(p_val * float(safety_factor))
        self.config.bucket_target_ms[int(bucket_tokens)] = target
        return target

    def can_share_prefix(self, req_a: IsonomyRequest, req_b: IsonomyRequest) -> bool:
        """Return True iff two requests are allowed to share cached KV prefix pages."""
        if not self.config.enforce_sharing_group:
            return True
        if not req_a.sharing_group_id or not req_b.sharing_group_id:
            return False
        return hmac.compare_digest(
            req_a.sharing_group_id.encode("utf-8"),
            req_b.sharing_group_id.encode("utf-8"),
        )

    def plan_batch(
        self,
        requests: Sequence[IsonomyRequest],
        *,
        enforce_single_group: bool = False,
    ) -> IsonomyBatchPlan:
        """Build a fixed-shape `B=max_batch_size` dispatch plan using ONLY public fields."""
        if not requests:
            raise ValueError("requests must be non-empty")
        if len(requests) > self.config.max_batch_size:
            raise ValueError(
                f"Batch size {len(requests)} exceeds max_batch_size={self.config.max_batch_size}"
            )

        if enforce_single_group and self.config.enforce_sharing_group:
            g0 = requests[0].sharing_group_id
            for r in requests[1:]:
                if not hmac.compare_digest(g0.encode("utf-8"), r.sharing_group_id.encode("utf-8")):
                    raise IsonomyViolationError(
                        f"Cross-group batching rejected: {r.sharing_group_id!r} != {g0!r}"
                    )

        # Public-only bucket selection (NEVER reads `is_cache_hit` or `prefix_hash`!).
        max_prompt = max(int(r.prompt_tokens) for r in requests)
        max_gen = max(int(r.max_new_tokens) for r in requests)
        bucket_tokens = self.select_token_bucket(max_prompt)
        target_ms = self.target_release_ms_for_bucket(bucket_tokens)

        slots: list[IsonomyBatchSlot] = []
        for idx, r in enumerate(requests):
            slots.append(
                IsonomyBatchSlot(
                    slot_idx=idx,
                    is_dummy=False,
                    request_id=r.request_id,
                    tenant_id=r.tenant_id,
                    sharing_group_id=r.sharing_group_id,
                    padded_prompt_tokens=bucket_tokens,
                    max_new_tokens=max_gen,
                )
            )
        dummy_count = self.config.max_batch_size - len(requests)
        for d in range(dummy_count):
            slots.append(
                IsonomyBatchSlot(
                    slot_idx=len(requests) + d,
                    is_dummy=True,
                    request_id=f"__isonomy_dummy_{self._batch_counter}_{d}__",
                    tenant_id="__isonomy_dummy__",
                    sharing_group_id="__isonomy_dummy__",
                    padded_prompt_tokens=bucket_tokens,
                    max_new_tokens=max_gen,
                )
            )

        batch_id = self._batch_counter
        self._batch_counter += 1
        return IsonomyBatchPlan(
            batch_id=batch_id,
            bucket_tokens=bucket_tokens,
            target_release_ms=target_ms,
            quantum_ms=float(self.config.quantum_ms),
            active_count=len(requests),
            dummy_count=dummy_count,
            padded_batch_size=self.config.max_batch_size,
            slots=tuple(slots),
        )

    def execute_constant_time(
        self,
        plan: IsonomyBatchPlan,
        work_fn: Callable[[IsonomyBatchPlan], Any],
        *,
        dummy_work_fn: Callable[[float], None] | None = None,
        clock_ns: Callable[[], int] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> tuple[Any, IsonomyDispatchMetrics]:
        """Execute `work_fn(plan)` and release output strictly on the quantized bucket deadline."""
        now_ns = clock_ns or time.perf_counter_ns
        do_sleep = sleep_fn or time.sleep

        t0 = now_ns()
        result = work_fn(plan)
        t_after_work = now_ns()

        raw_compute_ns = t_after_work - t0
        target_ns = int(round(plan.target_release_ms * 1e6))
        quantum_ns = max(1, int(round(plan.quantum_ms * 1e6)))

        overran = raw_compute_ns > target_ns
        if overran:
            # Lattice quantization on rare tail spikes: snap up to next quantum multiple.
            extra_steps = math.ceil((raw_compute_ns - target_ns) / float(quantum_ns))
            deadline_ns = t0 + target_ns + extra_steps * quantum_ns
        else:
            deadline_ns = t0 + target_ns

        dummy_work_ns = 0
        spin_tail_ns = int(round(max(0.0, float(self.config.spin_tail_ms)) * 1e6))

        if self.config.enable_dummy_work and dummy_work_fn is not None:
            rem_ns = deadline_ns - now_ns()
            if rem_ns > spin_tail_ns:
                budget_ms = (rem_ns - spin_tail_ns) / 1e6
                td0 = now_ns()
                dummy_work_fn(budget_ms)
                dummy_work_ns = now_ns() - td0

        # Hybrid sleep + busy-spin barrier for sub-millisecond release precision.
        # When a synthetic `clock_ns` is injected, never busy-spin; advance via `do_sleep`.
        t_wait0 = now_ns()
        if clock_ns is not None:
            rem_ns = deadline_ns - now_ns()
            if rem_ns > 0:
                do_sleep(rem_ns / 1e9)
        else:
            while True:
                rem_ns = deadline_ns - now_ns()
                if rem_ns <= 0:
                    break
                if rem_ns > spin_tail_ns + 500_000:
                    do_sleep((rem_ns - spin_tail_ns) / 1e9)
                else:
                    # Busy-spin final tail for precise release alignment
                    while now_ns() < deadline_ns:
                        pass
                    break

        t_end = now_ns()
        metrics = IsonomyDispatchMetrics(
            raw_compute_ms=raw_compute_ns / 1e6,
            dummy_work_ms=dummy_work_ns / 1e6,
            release_wait_ms=(t_end - t_wait0) / 1e6,
            total_visible_ms=(t_end - t0) / 1e6,
            bucket_tokens=plan.bucket_tokens,
            target_release_ms=plan.target_release_ms,
            quantum_ms=plan.quantum_ms,
            overran_target=overran,
            active_count=plan.active_count,
            dummy_count=plan.dummy_count,
        )
        return result, metrics


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Side-Channel Statistical Audit Utilities
# ---------------------------------------------------------------------------
def compute_roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact rank-based Mann-Whitney U ROC-AUC in pure NumPy (tie-aware)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError(f"scores and labels must be 1-D arrays of equal length, got {s.shape} vs {y.shape}")
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive (1) and negative (0) labels are required for ROC-AUC")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-based average rank for ties
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[pos]))
    u_stat = sum_pos_ranks - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / float(n_pos * n_neg))


def ks_2samp_np(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test `(D_stat, p_value)` in pure NumPy."""
    a = np.sort(np.asarray(x, dtype=np.float64))
    b = np.sort(np.asarray(y, dtype=np.float64))
    n1 = int(a.size)
    n2 = int(b.size)
    if n1 == 0 or n2 == 0:
        raise ValueError("Both samples must be non-empty")

    combined = np.concatenate([a, b])
    cdf1 = np.searchsorted(a, combined, side="right") / float(n1)
    cdf2 = np.searchsorted(b, combined, side="right") / float(n2)
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))

    n_eff = (n1 * n2) / float(n1 + n2)
    en = math.sqrt(n_eff)
    lam = (en + 0.12 + 0.11 / en) * d_stat
    if lam <= 1e-12:
        return d_stat, 1.0
    # Asymptotic Kolmogorov survival function
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * (k * k) * (lam * lam))
        if k % 2 == 1:
            total += term
        else:
            total -= term
        if term < 1e-15:
            break
    p_val = min(1.0, max(0.0, 2.0 * total))
    return d_stat, p_val


def estimate_mutual_information_bits(
    timings: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> float:
    """Estimate mutual information `I(Label; Timing)` in bits using quantile binning."""
    t = np.asarray(timings, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if t.shape != y.shape or t.size == 0:
        raise ValueError("timings and labels must be non-empty 1-D arrays of equal length")
    if float(np.max(t) - np.min(t)) <= 1e-12:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    edges = np.unique(np.quantile(t, quantiles))
    if edges.size <= 2:
        return 0.0
    bin_idx = np.clip(np.digitize(t, edges[1:-1], right=False), 0, edges.size - 2)
    n_b = int(edges.size - 1)
    classes = np.unique(y)
    n_total = float(t.size)

    mi = 0.0
    for c in classes:
        p_c = float(np.sum(y == c)) / n_total
        if p_c <= 0.0:
            continue
        for b in range(n_b):
            p_b = float(np.sum(bin_idx == b)) / n_total
            p_cb = float(np.sum((y == c) & (bin_idx == b))) / n_total
            if p_cb > 0.0 and p_b > 0.0:
                mi += p_cb * math.log2(p_cb / (p_c * p_b))
    return max(0.0, float(mi))


def audit_timing_side_channel(
    hit_ms: Sequence[float],
    miss_ms: Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Run full timing side-channel audit comparing hit vs miss latency distributions."""
    h = np.asarray(hit_ms, dtype=np.float64)
    m = np.asarray(miss_ms, dtype=np.float64)
    if h.size == 0 or m.size == 0:
        raise ValueError("Both hit_ms and miss_ms must be non-empty")

    # Attacker predicts HIT when latency is LOWER -> score = -latency, label = 1 for hit, 0 for miss.
    scores = np.concatenate([-h, -m])
    labels = np.concatenate([np.ones(h.size, dtype=np.int64), np.zeros(m.size, dtype=np.int64)])
    raw_auc = compute_roc_auc(scores, labels)
    # Direction-agnostic advantage: max(auc, 1 - auc)
    attacker_auc = max(raw_auc, 1.0 - raw_auc)
    ks_stat, ks_p = ks_2samp_np(h, m)
    mi_bits = estimate_mutual_information_bits(np.concatenate([h, m]), labels, n_bins=n_bins)

    return {
        "n_hit": int(h.size),
        "n_miss": int(m.size),
        "hit_mean_ms": float(np.mean(h)),
        "hit_std_ms": float(np.std(h)),
        "hit_p50_ms": float(np.percentile(h, 50)),
        "hit_p95_ms": float(np.percentile(h, 95)),
        "miss_mean_ms": float(np.mean(m)),
        "miss_std_ms": float(np.std(m)),
        "miss_p50_ms": float(np.percentile(m, 50)),
        "miss_p95_ms": float(np.percentile(m, 95)),
        "raw_roc_auc": float(raw_auc),
        "attacker_roc_auc": float(attacker_auc),
        "ks_stat": float(ks_stat),
        "ks_p_value": float(ks_p),
        "mutual_information_bits": float(mi_bits),
    }


__all__ = [
    "KVMARK_SCHEMA",
    "ISONOMY_SCHEMA",
    "CarrierMode",
    "VALID_CARRIER_MODES",
    "VALID_TAG_BITS",
    "KVMarkError",
    "KVMarkTamperError",
    "IsonomyViolationError",
    "KVMarkBlockContext",
    "KVMarkEmbedStats",
    "KVMarkVerifyResult",
    "KVMarkLayerSummary",
    "KVMarkWatermarker",
    "DEFAULT_TOKEN_BUCKETS",
    "IsonomyBucketConfig",
    "IsonomyRequest",
    "IsonomyBatchSlot",
    "IsonomyBatchPlan",
    "IsonomyDispatchMetrics",
    "IsonomyScheduler",
    "compute_roc_auc",
    "ks_2samp_np",
    "estimate_mutual_information_bits",
    "audit_timing_side_channel",
]
