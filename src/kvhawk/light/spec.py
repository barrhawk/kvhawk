"""KVHawk v2.2.0 "Plato's Light" — `.kvlight v1.0` Canonical Schema & UTF-8 Span Lattice.

Strictly `ZERO_TORCH_OK` (pure Python + NumPy).
"""
from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from .utf8_span_lattice import (
    AlignedTokenizerMapping,
    PoolingMode,
    Utf8Span,
    Utf8SpanLattice,
    extract_hf_token_byte_spans,
)

KVLIGHT_SCHEMA = "kvhawk.kvlight/v1.0"
KVKEY_SCHEMA = "kvhawk.kvkey/v1.0"

# Canonical latent geometry: H_c = 4, D_c = 128 (512 dims/slot per K & V)
CANONICAL_NUM_HEADS = 4
CANONICAL_HEAD_DIM = 128
CANONICAL_LATENT_DIM = CANONICAL_NUM_HEADS * CANONICAL_HEAD_DIM

# Local-Seam warm-up bounds (32..64 tokens) for regenerating ephemeral SWA / DeltaNet states
MIN_LOCAL_SEAM_TOKENS = 32
MAX_LOCAL_SEAM_TOKENS = 64
DEFAULT_LOCAL_SEAM_TOKENS = 48

# Exact 3-bit (8-level) Lloyd-Max centroids for N(0, 1), compatible with KVHawk `pure3b_lloyd_max`
LLOYD_MAX_3BIT_CENTROIDS: np.ndarray = np.array(
    [
        -2.1519457,
        -1.3439093,
        -0.7560052,
        -0.2450942,
        0.2450942,
        0.7560052,
        1.3439093,
        2.1519457,
    ],
    dtype=np.float32,
)
LLOYD_MAX_3BIT_THRESHOLDS: np.ndarray = 0.5 * (
    LLOYD_MAX_3BIT_CENTROIDS[:-1] + LLOYD_MAX_3BIT_CENTROIDS[1:]
)

RopeMode = Literal["full", "partial", "swa", "nope"]


@dataclass(frozen=True)
class ModelBandProfile:
    """Global-Band vs Local-Seam architectural profile for a model family."""

    model_id: str
    num_physical_layers: int
    global_band_indices: tuple[int, ...]
    local_seam_tokens: int
    rope_mode: RopeMode
    rope_base: float
    rope_rotary_dim: int | None
    tokenizer_family: str
    notes: str = ""
    num_virtual_layers: int | None = None
    num_kv_heads: int | None = None
    head_dim: int | None = None

    @property
    def d_nat(self) -> int | None:
        if self.num_kv_heads is None or self.head_dim is None:
            return None
        return int(self.num_kv_heads) * int(self.head_dim)

    def __post_init__(self) -> None:
        if not self.global_band_indices:
            raise ValueError("global_band_indices must be non-empty")
        if not (MIN_LOCAL_SEAM_TOKENS <= self.local_seam_tokens <= MAX_LOCAL_SEAM_TOKENS):
            raise ValueError(
                f"local_seam_tokens must be in [{MIN_LOCAL_SEAM_TOKENS}, {MAX_LOCAL_SEAM_TOKENS}], "
                f"got {self.local_seam_tokens}"
            )


KNOWN_MODEL_BAND_PROFILES: dict[str, ModelBandProfile] = {
    "gemma-4-e2b": ModelBandProfile(
        model_id="gemma-4-e2b",
        num_physical_layers=15,
        num_virtual_layers=15,
        global_band_indices=(4, 9, 14),
        local_seam_tokens=48,
        rope_mode="partial",
        rope_base=1_000_000.0,
        rope_rotary_dim=64,
        tokenizer_family="gemma4",
        notes="3 physical global attention layers; 12 SWA layers regenerated via local seam.",
        num_kv_heads=1,
        head_dim=512,
    ),
    "gemma-4-26b-a4b": ModelBandProfile(
        model_id="gemma-4-26b-a4b",
        num_physical_layers=30,
        global_band_indices=(5, 11, 17, 23, 29),
        local_seam_tokens=48,
        rope_mode="partial",
        rope_base=1_000_000.0,
        rope_rotary_dim=64,
        tokenizer_family="gemma4",
        notes="Global full-attention layers; SWA layers regenerated via local seam.",
    ),
    "medgemma-2-e4b": ModelBandProfile(
        model_id="medgemma-2-e4b",
        num_physical_layers=24,
        global_band_indices=(5, 11, 17, 23),
        local_seam_tokens=48,
        rope_mode="partial",
        rope_base=1_000_000.0,
        rope_rotary_dim=64,
        tokenizer_family="gemma4",
        notes="Same-tokenizer Gemma-4 sibling (1:1 token-lock eligible).",
    ),
    "inkling-2-mini": ModelBandProfile(
        model_id="inkling-2-mini",
        num_physical_layers=24,
        num_virtual_layers=48,
        global_band_indices=(5, 11, 17, 23, 29, 35, 41, 47),
        local_seam_tokens=48,
        rope_mode="nope",
        rope_base=10_000.0,
        rope_rotary_dim=0,
        tokenizer_family="inkling2",
        notes="24 physical layers (48 virtual KV caches via 3x loop core 6..17); 8 global NoPE virtual layers; 40 SWA + conv_states regenerated via local seam.",
        num_kv_heads=8,
        head_dim=128,
    ),
    "qwen4-35b-a3b": ModelBandProfile(
        model_id="qwen4-35b-a3b",
        num_physical_layers=40,
        global_band_indices=(3, 7, 11, 15, 19, 23, 27, 31, 35, 39),
        local_seam_tokens=64,
        rope_mode="full",
        rope_base=1_000_000.0,
        rope_rotary_dim=None,
        tokenizer_family="qwen4",
        notes="10 full attention layers; 30 Gated DeltaNet layers regenerated via seam.",
    ),
}


# ---------------------------------------------------------------------------
# Unit-Sphere 3-Bit Lloyd-Max Packing (`pure3b_lloyd_max` compatible)
# ---------------------------------------------------------------------------


def pack_3bit_indices(indices: np.ndarray) -> np.ndarray:
    """Bit-pack uint8 3-bit indices (values 0..7) along the last axis (must be multiple of 8).

    8 indices × 3 bits = 24 bits -> 3 uint8 bytes.
    """
    idx = np.asarray(indices, dtype=np.uint8)
    d = idx.shape[-1]
    if d % 8 != 0:
        raise ValueError(f"Last dimension must be a multiple of 8 for 3-bit packing, got {d}")
    groups = idx.reshape(*idx.shape[:-1], d // 8, 8)
    g0 = groups[..., 0].astype(np.uint32)
    g1 = groups[..., 1].astype(np.uint32)
    g2 = groups[..., 2].astype(np.uint32)
    g3 = groups[..., 3].astype(np.uint32)
    g4 = groups[..., 4].astype(np.uint32)
    g5 = groups[..., 5].astype(np.uint32)
    g6 = groups[..., 6].astype(np.uint32)
    g7 = groups[..., 7].astype(np.uint32)
    packed24 = (
        g0
        | (g1 << 3)
        | (g2 << 6)
        | (g3 << 9)
        | (g4 << 12)
        | (g5 << 15)
        | (g6 << 18)
        | (g7 << 21)
    )
    b0 = (packed24 & 0xFF).astype(np.uint8)
    b1 = ((packed24 >> 8) & 0xFF).astype(np.uint8)
    b2 = ((packed24 >> 16) & 0xFF).astype(np.uint8)
    return np.stack([b0, b1, b2], axis=-1).reshape(*idx.shape[:-1], (d // 8) * 3)


def unpack_3bit_indices(packed: np.ndarray, dim: int) -> np.ndarray:
    """Unpack 3-bit indices from packed uint8 buffer back to shape `(..., dim)`."""
    if dim % 8 != 0:
        raise ValueError(f"dim must be a multiple of 8, got {dim}")
    expected_bytes = (dim // 8) * 3
    buf = np.asarray(packed, dtype=np.uint8)
    if buf.shape[-1] != expected_bytes:
        raise ValueError(f"Expected last dim {expected_bytes} bytes for dim={dim}, got {buf.shape[-1]}")
    triples = buf.reshape(*buf.shape[:-1], dim // 8, 3)
    packed24 = (
        triples[..., 0].astype(np.uint32)
        | (triples[..., 1].astype(np.uint32) << 8)
        | (triples[..., 2].astype(np.uint32) << 16)
    )
    out = np.empty((*buf.shape[:-1], dim // 8, 8), dtype=np.uint8)
    for k in range(8):
        out[..., k] = ((packed24 >> (3 * k)) & 0x7).astype(np.uint8)
    return out.reshape(*buf.shape[:-1], dim)


def pack_unit_sphere_3bit(
    x: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize canonical tensor `(B_g, S, H_c, D_c)` to unit-sphere 3-bit + FP16 log-gain + mean offset.

    Separates Procrustes angular geometry from per-model activation norm scaling:
      1. Subtract per-(band, head) mean offset `mu` (stored FP16).
      2. Compute per-(band, slot, head) L2 norm `r` and store `log(max(r, eps))` in FP16.
      3. Project onto unit sphere `u = (x - mu) / max(r, eps)`, scale by `sqrt(D_c)`
         so unit-sphere coordinates match `N(0, 1)` marginal variance, and quantize via
         `LLOYD_MAX_3BIT_THRESHOLDS` (`pure3b_lloyd_max`).
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B_g, S, H_c, D_c), got shape {arr.shape}")
    _, _, _, d_c = arr.shape
    mean_offset = np.mean(arr, axis=1, keepdims=True)  # (B_g, 1, H_c, D_c)
    mean_offset_fp16 = mean_offset[:, 0, :, :].astype(np.float16)
    centered = arr - mean_offset_fp16[:, None, :, :].astype(np.float32)

    norms = np.linalg.norm(centered, axis=-1)  # (B_g, S, H_c)
    safe_norms = np.maximum(norms, eps)
    log_gain_fp16 = np.log(safe_norms).astype(np.float16)

    unit = centered / safe_norms[..., None]
    scaled = unit * math.sqrt(float(d_c))
    indices = np.digitize(scaled, LLOYD_MAX_3BIT_THRESHOLDS).astype(np.uint8)
    packed = pack_3bit_indices(indices)
    return packed, log_gain_fp16, mean_offset_fp16


def unpack_unit_sphere_3bit(
    packed: np.ndarray,
    log_gain_fp16: np.ndarray,
    mean_offset_fp16: np.ndarray,
    head_dim: int = CANONICAL_HEAD_DIM,
    eps: float = 1e-8,
) -> np.ndarray:
    """Dequantize unit-sphere 3-bit payload back to float32 `(B_g, S, H_c, D_c)`."""
    indices = unpack_3bit_indices(packed, dim=head_dim)
    q_scaled = LLOYD_MAX_3BIT_CENTROIDS[indices]
    # Re-project reconstructed direction onto the unit sphere before applying exp(log_gain)
    q_norm = np.maximum(np.linalg.norm(q_scaled, axis=-1, keepdims=True), eps)
    unit_hat = q_scaled / q_norm
    gain = np.exp(np.asarray(log_gain_fp16, dtype=np.float32))[..., None]
    mean = np.asarray(mean_offset_fp16, dtype=np.float32)[:, None, :, :]
    return unit_hat * gain + mean


# ---------------------------------------------------------------------------
# `.kvlight v1.0` Header, Payload, and `.kvkey` Adapter Package
# ---------------------------------------------------------------------------


@dataclass
class KVLightHeader:
    """Canonical `.kvlight v1.0` metadata header with Global-Band vs Local-Seam split."""

    global_band_indices: tuple[int, ...]
    num_slots: int
    local_seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    num_heads: int = CANONICAL_NUM_HEADS
    head_dim: int = CANONICAL_HEAD_DIM
    positional_state: Literal["pre_rope"] = "pre_rope"
    quant_mode: str = "pure3b_lloyd_max_unit_sphere"
    pooling_mode: PoolingMode = "last_subword"
    donor_model_id: str = ""
    donor_tokenizer_id: str = ""
    spine_id: str = "platos-light-v1"
    slot_byte_offsets: tuple[tuple[int, int], ...] = ()
    slot_token_indices: tuple[int, ...] = ()
    schema: str = KVLIGHT_SCHEMA

    def __post_init__(self) -> None:
        self.global_band_indices = tuple(int(i) for i in self.global_band_indices)
        if not self.global_band_indices:
            raise ValueError("global_band_indices must be non-empty")
        if self.positional_state != "pre_rope":
            raise ValueError(
                f".kvlight v1.0 strictly requires positional_state='pre_rope', got {self.positional_state!r}"
            )
        if not (MIN_LOCAL_SEAM_TOKENS <= self.local_seam_tokens <= MAX_LOCAL_SEAM_TOKENS):
            raise ValueError(
                f"local_seam_tokens must be in [{MIN_LOCAL_SEAM_TOKENS}, {MAX_LOCAL_SEAM_TOKENS}], "
                f"got {self.local_seam_tokens}"
            )
        if self.num_heads != CANONICAL_NUM_HEADS or self.head_dim != CANONICAL_HEAD_DIM:
            raise ValueError(
                f".kvlight v1.0 canonical geometry is H_c={CANONICAL_NUM_HEADS}, D_c={CANONICAL_HEAD_DIM}; "
                f"got H_c={self.num_heads}, D_c={self.head_dim}"
            )
        if self.num_slots < 0:
            raise ValueError(f"num_slots must be >= 0, got {self.num_slots}")

    @property
    def num_global_bands(self) -> int:
        return len(self.global_band_indices)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["global_band_indices"] = list(self.global_band_indices)
        d["slot_byte_offsets"] = [list(pair) for pair in self.slot_byte_offsets]
        d["slot_token_indices"] = list(self.slot_token_indices)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KVLightHeader":
        return cls(
            global_band_indices=tuple(int(i) for i in data["global_band_indices"]),
            num_slots=int(data["num_slots"]),
            local_seam_tokens=int(data.get("local_seam_tokens", DEFAULT_LOCAL_SEAM_TOKENS)),
            num_heads=int(data.get("num_heads", CANONICAL_NUM_HEADS)),
            head_dim=int(data.get("head_dim", CANONICAL_HEAD_DIM)),
            positional_state=data.get("positional_state", "pre_rope"),
            quant_mode=str(data.get("quant_mode", "pure3b_lloyd_max_unit_sphere")),
            pooling_mode=data.get("pooling_mode", "last_subword"),
            donor_model_id=str(data.get("donor_model_id", "")),
            donor_tokenizer_id=str(data.get("donor_tokenizer_id", "")),
            spine_id=str(data.get("spine_id", "platos-light-v1")),
            slot_byte_offsets=tuple((int(a), int(b)) for a, b in data.get("slot_byte_offsets", ())),
            slot_token_indices=tuple(int(i) for i in data.get("slot_token_indices", ())),
            schema=str(data.get("schema", KVLIGHT_SCHEMA)),
        )


@dataclass
class KVLightPayload:
    """Packed `.kvlight v1.0` Global-Band tensor payload + ephemeral local-seam suffix."""

    header: KVLightHeader
    k_packed_3bit: np.ndarray
    v_packed_3bit: np.ndarray
    k_log_gain_fp16: np.ndarray
    v_log_gain_fp16: np.ndarray
    k_mean_offset_fp16: np.ndarray
    v_mean_offset_fp16: np.ndarray
    seam_text_utf8: bytes = b""

    def __post_init__(self) -> None:
        bg = self.header.num_global_bands
        s = self.header.num_slots
        hc = self.header.num_heads
        dc = self.header.head_dim
        packed_bytes = (dc // 8) * 3
        expected_packed = (bg, s, hc, packed_bytes)
        expected_gain = (bg, s, hc)
        expected_mean = (bg, hc, dc)
        for name, arr, exp in (
            ("k_packed_3bit", self.k_packed_3bit, expected_packed),
            ("v_packed_3bit", self.v_packed_3bit, expected_packed),
            ("k_log_gain_fp16", self.k_log_gain_fp16, expected_gain),
            ("v_log_gain_fp16", self.v_log_gain_fp16, expected_gain),
            ("k_mean_offset_fp16", self.k_mean_offset_fp16, expected_mean),
            ("v_mean_offset_fp16", self.v_mean_offset_fp16, expected_mean),
        ):
            if arr.shape != exp:
                raise ValueError(f"{name} shape mismatch: expected {exp}, got {arr.shape}")

    @classmethod
    def pack_from_float(
        cls,
        k_global: np.ndarray,
        v_global: np.ndarray,
        header: KVLightHeader,
        seam_text_utf8: bytes = b"",
    ) -> "KVLightPayload":
        """Pack float32 Pre-RoPE Global-Band K & V `(B_g, S, 4, 128)` into `.kvlight v1.0`."""
        k_packed, k_lg, k_mu = pack_unit_sphere_3bit(k_global)
        v_packed, v_lg, v_mu = pack_unit_sphere_3bit(v_global)
        return cls(
            header=header,
            k_packed_3bit=k_packed,
            v_packed_3bit=v_packed,
            k_log_gain_fp16=k_lg,
            v_log_gain_fp16=v_lg,
            k_mean_offset_fp16=k_mu,
            v_mean_offset_fp16=v_mu,
            seam_text_utf8=seam_text_utf8,
        )

    def unpack_to_float(self) -> tuple[np.ndarray, np.ndarray]:
        """Dequantize Global-Band K & V back to float32 `(B_g, S, 4, 128)`."""
        k = unpack_unit_sphere_3bit(
            self.k_packed_3bit,
            self.k_log_gain_fp16,
            self.k_mean_offset_fp16,
            head_dim=self.header.head_dim,
        )
        v = unpack_unit_sphere_3bit(
            self.v_packed_3bit,
            self.v_log_gain_fp16,
            self.v_mean_offset_fp16,
            head_dim=self.header.head_dim,
        )
        return k, v

    def nbytes(self) -> int:
        return (
            self.k_packed_3bit.nbytes
            + self.v_packed_3bit.nbytes
            + self.k_log_gain_fp16.nbytes
            + self.v_log_gain_fp16.nbytes
            + self.k_mean_offset_fp16.nbytes
            + self.v_mean_offset_fp16.nbytes
            + len(self.seam_text_utf8)
        )

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        header_json = json.dumps(self.header.to_dict(), separators=(",", ":")).encode("utf-8")
        np.savez(
            buf,
            header_json=np.frombuffer(header_json, dtype=np.uint8),
            seam_text_utf8=np.frombuffer(self.seam_text_utf8, dtype=np.uint8),
            k_packed_3bit=self.k_packed_3bit,
            v_packed_3bit=self.v_packed_3bit,
            k_log_gain_fp16=self.k_log_gain_fp16,
            v_log_gain_fp16=self.v_log_gain_fp16,
            k_mean_offset_fp16=self.k_mean_offset_fp16,
            v_mean_offset_fp16=self.v_mean_offset_fp16,
        )
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> "KVLightPayload":
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            header_dict = json.loads(bytes(z["header_json"].tobytes()).decode("utf-8"))
            header = KVLightHeader.from_dict(header_dict)
            seam = bytes(z["seam_text_utf8"].tobytes())
            return cls(
                header=header,
                k_packed_3bit=z["k_packed_3bit"],
                v_packed_3bit=z["v_packed_3bit"],
                k_log_gain_fp16=z["k_log_gain_fp16"],
                v_log_gain_fp16=z["v_log_gain_fp16"],
                k_mean_offset_fp16=z["k_mean_offset_fp16"],
                v_mean_offset_fp16=z["v_mean_offset_fp16"],
                seam_text_utf8=seam,
            )


@dataclass
class BandSpokeWeights:
    """FP16 Write/Read spoke parameters for one Global Band."""

    band_idx: int
    physical_layer_idx: int
    head_assignment: tuple[int, ...]  # h_c = a(h_t) for each target head h_t
    # Write Head E_m: semi-orthogonal Procrustes R_in (native_flat, canonical_flat)
    write_R_k_fp16: np.ndarray
    write_R_v_fp16: np.ndarray
    # Read Head D_m: Head-Local fan-in W (H_m, D_c, D_m) — NEVER all-head fan-in
    read_W_k_fp16: np.ndarray
    read_W_v_fp16: np.ndarray
    # Target means mu_tgt (H_m, D_m) for Nullspace Mean-Clamping on P_perp
    mu_k_fp16: np.ndarray
    mu_v_fp16: np.ndarray
    # Frobenius normalization scales (scalar per band K/V)
    sigma_k: float
    sigma_v: float
    # Diagnostics
    ess_k: float
    ess_v: float
    active_rank_k: tuple[int, ...] = ()
    active_rank_v: tuple[int, ...] = ()
    # Optional < 0.2 MB cross-tokenizer sub-token micro-offset Delta_{r_i}
    subtoken_offset_k_fp16: np.ndarray | None = None
    subtoken_offset_v_fp16: np.ndarray | None = None

    def nbytes(self) -> int:
        total = (
            self.write_R_k_fp16.nbytes
            + self.write_R_v_fp16.nbytes
            + self.read_W_k_fp16.nbytes
            + self.read_W_v_fp16.nbytes
            + self.mu_k_fp16.nbytes
            + self.mu_v_fp16.nbytes
        )
        if self.subtoken_offset_k_fp16 is not None:
            total += self.subtoken_offset_k_fp16.nbytes
        if self.subtoken_offset_v_fp16 is not None:
            total += self.subtoken_offset_v_fp16.nbytes
        return total


@dataclass
class KVKeyAdapterPackage:
    """Lightweight `< 15 MB` FP16 `.kvkey` spoke adapter package for a single model."""

    model_id: str
    tokenizer_id: str
    rope_mode: RopeMode
    rope_base: float
    rope_rotary_dim: int | None
    global_band_indices: tuple[int, ...]
    native_num_heads: int
    native_head_dim: int
    bands: list[BandSpokeWeights] = field(default_factory=list)
    local_seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS
    canonical_num_heads: int = CANONICAL_NUM_HEADS
    canonical_head_dim: int = CANONICAL_HEAD_DIM
    spine_id: str = "platos-light-v1"
    schema: str = KVKEY_SCHEMA

    def total_bytes(self) -> int:
        return sum(b.nbytes() for b in self.bands)

    def total_megabytes(self) -> float:
        return self.total_bytes() / (1024.0 * 1024.0)
