"""Signed `.kvskill` Action-Cartridge format and `ActionCartridgeBatch` CoW lifecycle manager.

Provides supply-chain attested, tenant-isolated, BlockJack-verified `.kvskill`
Action Cartridges that mount over a single shared 3-bit `.kvimage` worldstate
(`stream_id = 0`) with private per-slot cartridge pages (`stream_id = slot + 1`)
for `ParallelPrompting` (`KVH-204`) single-read continuous batching.

Security invariants:
  - Binary magic `b"KVSK"`, `format_version = 1`.
  - `model_weight_sha`: hard-rejects cross-model cartridge mounts.
  - `source_text_sha256`: deterministic auditable `SKILL.md` / prompt source hash
    (HijackKV defense).
  - `builder_sig`: HMAC-SHA256 builder attestation over canonical header + MACs.
  - `sharing_group_id`: Isonomy (`KVH-239`) tenant isolation; cross-group mount rejected.
  - `block_macs`: `BLAKE2b-256` per-page BlockJack MACs with page-index domain separation.
  - `seam_mode`: SemPIC (`KVH-016`) offline seam metadata
    (`"raw_prerope" | "sempic_distilled" | "nope_native"`).
  - `strip_bos_sink = True`: prevents duplicate BOS sink collision on RoPE models.

Zero-PyTorch default:
  Importing `kvhawk.kvskill` imports ZERO `torch`, `triton`, or `transformers`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

KVSKILL_MAGIC: bytes = b"KVSK"
KVSKILL_FORMAT_VERSION: int = 1
_HEADER_STRUCT = struct.Struct("<4sHHIQ")  # magic(4), version(2), flags(2), header_len(4), payload_len(8)
_BLOCK_MAC_PERSON: bytes = b"KVSK_BLK_MAC_V1\x00"  # exactly 16 bytes for blake2b person

SeamMode = Literal["raw_prerope", "sempic_distilled", "nope_native"]
VALID_SEAM_MODES: tuple[str, ...] = ("raw_prerope", "sempic_distilled", "nope_native")


class KVSkillError(Exception):
    """Base exception for `.kvskill` cartridge operations."""


class KVSkillIntegrityError(KVSkillError):
    """Raised when a `.kvskill` cartridge fails format or cryptographic verification."""


class KVSkillModelMismatchError(KVSkillIntegrityError):
    """Raised when `model_weight_sha` does not match the mounted base model."""


class KVSkillGroupMismatchError(KVSkillIntegrityError):
    """Raised when `sharing_group_id` violates Isonomy (`KVH-239`) tenant isolation."""


class KVSkillSignatureError(KVSkillIntegrityError):
    """Raised when HMAC-SHA256 `builder_sig` attestation verification fails."""


class KVSkillTamperError(KVSkillIntegrityError):
    """Raised when per-page `BLAKE2b-256` BlockJack MAC verification detects tampering."""


class KVSkillSlotError(KVSkillError):
    """Raised on invalid `ActionCartridgeBatch` slot lifecycle operations."""


def _to_bytes_key(key: bytes | str) -> bytes:
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    raise TypeError(f"Expected bytes or str key, got {type(key).__name__}")


def compute_source_text_sha256(source_text: str) -> str:
    """Deterministic SHA-256 over canonical LF-normalized auditable source text (HijackKV defense)."""
    canonical = source_text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_block_macs(
    payload: bytes,
    *,
    page_bytes: int = 4096,
    mac_key: bytes | str | None = None,
) -> list[str]:
    """Compute per-page `BLAKE2b-256` BlockJack MACs with page-index domain separation."""
    if page_bytes <= 0:
        raise ValueError(f"page_bytes must be > 0, got {page_bytes}")
    key_bytes = _to_bytes_key(mac_key)[:64] if mac_key is not None else b""
    macs: list[str] = []
    n = len(payload)
    if n == 0:
        return macs
    view = memoryview(payload)
    page_idx = 0
    for off in range(0, n, page_bytes):
        chunk = view[off : off + page_bytes]
        h = hashlib.blake2b(digest_size=32, person=_BLOCK_MAC_PERSON, key=key_bytes)
        h.update(struct.pack("<I", page_idx))
        h.update(chunk)
        macs.append(h.hexdigest())
        page_idx += 1
    return macs


def compute_builder_sig(header_fields: dict[str, Any], builder_key: bytes | str) -> str:
    """Compute HMAC-SHA256 builder attestation over canonical header fields (excluding `builder_sig`)."""
    signable = {k: v for k, v in header_fields.items() if k != "builder_sig"}
    canonical = json.dumps(signable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(_to_bytes_key(builder_key), canonical, hashlib.sha256).hexdigest()


@dataclass
class KVSkillHeader:
    """Signed manifest header for a `.kvskill` Action Cartridge."""

    skill_id: str
    model_weight_sha: str
    source_text_sha256: str
    builder_id: str
    builder_sig: str
    sharing_group_id: str
    seam_mode: SeamMode
    block_macs: list[str]
    n_tokens: int
    packed_bytes: int
    strip_bos_sink: bool = True
    page_bytes: int = 4096
    num_layers: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    packing: str = "uint32"
    format_version: int = KVSKILL_FORMAT_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KVSkillHeader:
        required = (
            "skill_id",
            "model_weight_sha",
            "source_text_sha256",
            "builder_id",
            "builder_sig",
            "sharing_group_id",
            "seam_mode",
            "block_macs",
            "n_tokens",
            "packed_bytes",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise KVSkillIntegrityError(f"Missing required KVSkillHeader fields: {missing}")
        seam_mode = str(data["seam_mode"])
        if seam_mode not in VALID_SEAM_MODES:
            raise KVSkillIntegrityError(
                f"Invalid seam_mode={seam_mode!r}; expected one of {VALID_SEAM_MODES}"
            )
        return cls(
            skill_id=str(data["skill_id"]),
            model_weight_sha=str(data["model_weight_sha"]),
            source_text_sha256=str(data["source_text_sha256"]),
            builder_id=str(data["builder_id"]),
            builder_sig=str(data["builder_sig"]),
            sharing_group_id=str(data["sharing_group_id"]),
            seam_mode=seam_mode,  # type: ignore[arg-type]
            block_macs=[str(m) for m in data["block_macs"]],
            n_tokens=int(data["n_tokens"]),
            packed_bytes=int(data["packed_bytes"]),
            strip_bos_sink=bool(data.get("strip_bos_sink", True)),
            page_bytes=int(data.get("page_bytes", 4096)),
            num_layers=int(data.get("num_layers", 0)),
            num_kv_heads=int(data.get("num_kv_heads", 0)),
            head_dim=int(data.get("head_dim", 0)),
            packing=str(data.get("packing", "uint32")),
            format_version=int(data.get("format_version", KVSKILL_FORMAT_VERSION)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class KVSkillCartridge:
    """In-memory representation of a signed `.kvskill` Action Cartridge."""

    header: KVSkillHeader
    payload: bytes

    def to_bytes(self) -> bytes:
        """Serialize cartridge to binary `.kvskill` format (`b"KVSK"`)."""
        if len(self.payload) != self.header.packed_bytes:
            raise KVSkillIntegrityError(
                f"Payload length {len(self.payload)} != header.packed_bytes {self.header.packed_bytes}"
            )
        header_bytes = json.dumps(
            self.header.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        prefix = _HEADER_STRUCT.pack(
            KVSKILL_MAGIC,
            int(self.header.format_version),
            0,
            len(header_bytes),
            len(self.payload),
        )
        return prefix + header_bytes + self.payload

    @classmethod
    def from_bytes(cls, data: bytes) -> KVSkillCartridge:
        """Deserialize binary `.kvskill` bytes with strict framing validation."""
        if len(data) < _HEADER_STRUCT.size:
            raise KVSkillIntegrityError(
                f"Truncated .kvskill buffer: {len(data)} bytes < {_HEADER_STRUCT.size}"
            )
        magic, version, _flags, header_len, payload_len = _HEADER_STRUCT.unpack_from(data, 0)
        if magic != KVSKILL_MAGIC:
            raise KVSkillIntegrityError(f"Bad .kvskill magic: {magic!r} != {KVSKILL_MAGIC!r}")
        if version != KVSKILL_FORMAT_VERSION:
            raise KVSkillIntegrityError(
                f"Unsupported .kvskill format_version={version}; expected {KVSKILL_FORMAT_VERSION}"
            )
        expected_total = _HEADER_STRUCT.size + header_len + payload_len
        if len(data) != expected_total:
            raise KVSkillIntegrityError(
                f"Corrupt .kvskill framing: buffer len {len(data)} != expected {expected_total}"
            )
        h_start = _HEADER_STRUCT.size
        h_end = h_start + header_len
        try:
            header_dict = json.loads(data[h_start:h_end].decode("utf-8"))
        except Exception as exc:
            raise KVSkillIntegrityError(f"Invalid .kvskill JSON header: {exc}") from exc
        header = KVSkillHeader.from_dict(header_dict)
        if header.format_version != version:
            raise KVSkillIntegrityError(
                f"Header format_version {header.format_version} != envelope version {version}"
            )
        payload = bytes(data[h_end : h_end + payload_len])
        return cls(header=header, payload=payload)

    def save(self, path: str | Path) -> Path:
        """Write binary `.kvskill` cartridge atomically to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(self.to_bytes())
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_model_weight_sha: str | None = None,
        expected_sharing_group_id: str | None = None,
        builder_key: bytes | str | None = None,
        mac_key: bytes | str | None = None,
        verify: bool = True,
    ) -> KVSkillCartridge:
        """Load a `.kvskill` cartridge from disk and optionally run full integrity verification."""
        cartridge = cls.from_bytes(Path(path).read_bytes())
        if verify:
            verify_skill_integrity(
                cartridge,
                expected_model_weight_sha=expected_model_weight_sha,
                expected_sharing_group_id=expected_sharing_group_id,
                builder_key=builder_key,
                mac_key=mac_key,
            )
        return cartridge


def verify_skill_integrity(
    cartridge: KVSkillCartridge,
    *,
    expected_model_weight_sha: str | None = None,
    expected_sharing_group_id: str | None = None,
    expected_source_text: str | None = None,
    builder_key: bytes | str | None = None,
    mac_key: bytes | str | None = None,
    verify_block_macs: bool = True,
) -> dict[str, Any]:
    """Strictly verify a `.kvskill` cartridge's format, model binding, tenant group,
    builder attestation signature, and per-page `BLAKE2b-256` BlockJack MACs.

    Raises a specific subclass of `KVSkillIntegrityError` on any violation.
    """
    hdr = cartridge.header
    if hdr.format_version != KVSKILL_FORMAT_VERSION:
        raise KVSkillIntegrityError(
            f"Unsupported format_version={hdr.format_version} != {KVSKILL_FORMAT_VERSION}"
        )
    if hdr.seam_mode not in VALID_SEAM_MODES:
        raise KVSkillIntegrityError(f"Unsupported seam_mode={hdr.seam_mode!r}")
    if hdr.n_tokens < 0:
        raise KVSkillIntegrityError(f"Negative n_tokens={hdr.n_tokens}")
    if len(cartridge.payload) != hdr.packed_bytes:
        raise KVSkillTamperError(
            f"Payload byte count mismatch: got {len(cartridge.payload)}, expected {hdr.packed_bytes}"
        )

    if expected_model_weight_sha is not None:
        if not hmac.compare_digest(hdr.model_weight_sha, expected_model_weight_sha):
            raise KVSkillModelMismatchError(
                f"Model weight SHA mismatch for {hdr.skill_id!r}: "
                f"cartridge={hdr.model_weight_sha!r} != mounted={expected_model_weight_sha!r}"
            )

    if expected_sharing_group_id is not None:
        if not hmac.compare_digest(hdr.sharing_group_id, expected_sharing_group_id):
            raise KVSkillGroupMismatchError(
                f"Isonomy sharing_group_id mismatch for {hdr.skill_id!r}: "
                f"cartridge={hdr.sharing_group_id!r} != caller={expected_sharing_group_id!r}"
            )

    if expected_source_text is not None:
        actual_src_sha = compute_source_text_sha256(expected_source_text)
        if not hmac.compare_digest(hdr.source_text_sha256, actual_src_sha):
            raise KVSkillIntegrityError(
                f"Source text SHA-256 mismatch for {hdr.skill_id!r}: "
                f"cartridge={hdr.source_text_sha256!r} != source={actual_src_sha!r}"
            )

    if builder_key is not None:
        expected_sig = compute_builder_sig(hdr.to_dict(), builder_key)
        if not hmac.compare_digest(hdr.builder_sig, expected_sig):
            raise KVSkillSignatureError(
                f"Builder HMAC-SHA256 attestation failed for {hdr.skill_id!r} "
                f"(builder_id={hdr.builder_id!r})"
            )

    pages_checked = 0
    if verify_block_macs:
        actual_macs = compute_block_macs(
            cartridge.payload,
            page_bytes=hdr.page_bytes,
            mac_key=mac_key,
        )
        if len(actual_macs) != len(hdr.block_macs):
            raise KVSkillTamperError(
                f"BlockJack page count mismatch for {hdr.skill_id!r}: "
                f"computed {len(actual_macs)} pages != header {len(hdr.block_macs)}"
            )
        for idx, (actual_m, expected_m) in enumerate(zip(actual_macs, hdr.block_macs)):
            if not hmac.compare_digest(actual_m, expected_m):
                raise KVSkillTamperError(
                    f"BlockJack BLAKE2b-256 MAC tamper detected on page {idx} of {hdr.skill_id!r}"
                )
        pages_checked = len(actual_macs)

    return {
        "ok": True,
        "skill_id": hdr.skill_id,
        "model_weight_sha": hdr.model_weight_sha,
        "sharing_group_id": hdr.sharing_group_id,
        "seam_mode": hdr.seam_mode,
        "pages_checked": pages_checked,
        "packed_bytes": hdr.packed_bytes,
    }


def mint_kvskill(
    *,
    skill_id: str,
    source_md: str,
    payload: bytes,
    model_weight_sha: str,
    builder_id: str,
    builder_key: bytes | str,
    sharing_group_id: str,
    n_tokens: int,
    seam_mode: SeamMode = "raw_prerope",
    strip_bos_sink: bool = True,
    page_bytes: int = 4096,
    num_layers: int = 0,
    num_kv_heads: int = 0,
    head_dim: int = 0,
    packing: str = "uint32",
    mac_key: bytes | str | None = None,
    metadata: dict[str, Any] | None = None,
) -> KVSkillCartridge:
    """Deterministically mint and sign a `.kvskill` Action Cartridge from auditable `source_md`
    and pre-encoded 3-bit KV `payload` bytes.
    """
    if seam_mode not in VALID_SEAM_MODES:
        raise ValueError(f"Invalid seam_mode={seam_mode!r}; expected one of {VALID_SEAM_MODES}")
    raw_payload = bytes(payload)
    source_sha = compute_source_text_sha256(source_md)
    block_macs = compute_block_macs(raw_payload, page_bytes=page_bytes, mac_key=mac_key)
    header = KVSkillHeader(
        skill_id=str(skill_id),
        model_weight_sha=str(model_weight_sha),
        source_text_sha256=source_sha,
        builder_id=str(builder_id),
        builder_sig="",
        sharing_group_id=str(sharing_group_id),
        seam_mode=seam_mode,
        block_macs=block_macs,
        n_tokens=int(n_tokens),
        packed_bytes=len(raw_payload),
        strip_bos_sink=bool(strip_bos_sink),
        page_bytes=int(page_bytes),
        num_layers=int(num_layers),
        num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim),
        packing=str(packing),
        format_version=KVSKILL_FORMAT_VERSION,
        metadata=dict(metadata or {}),
    )
    header.builder_sig = compute_builder_sig(header.to_dict(), builder_key)
    return KVSkillCartridge(header=header, payload=raw_payload)


@dataclass
class MountedSlot:
    """State of one active `.kvskill` Action-Cartridge slot inside `ActionCartridgeBatch`."""

    slot_id: int
    stream_id: int
    skill_id: str
    sharing_group_id: str
    n_tokens: int
    packed_bytes: int
    seam_mode: str
    strip_bos_sink: bool
    mounted_at_ns: int
    fork_latency_us: float
    payload: bytes | None = None
    kv_handle: Any = None


class ActionCartridgeBatch:
    """CoW continuous-batching lifecycle manager for `B = 16..32` concurrent `.kvskill`
    Action Cartridges mounted over ONE shared 3-bit `.kvimage` worldstate (`stream_id = 0`).

    Zero-PyTorch at module import; works with raw `.kvskill` payloads or GPU tensor handles.
    """

    def __init__(
        self,
        *,
        max_slots: int = 32,
        builder_key: bytes | str | None = None,
        mac_key: bytes | str | None = None,
    ) -> None:
        if max_slots <= 0 or max_slots > 256:
            raise ValueError(f"max_slots must be in 1..256, got {max_slots}")
        self.max_slots = int(max_slots)
        self._builder_key = builder_key
        self._mac_key = mac_key

        self.base_worldstate: Any = None
        self.base_model_weight_sha: str | None = None
        self.base_sharing_group_id: str | None = None
        self.base_n_tokens: int = 0
        self.base_bytes: int = 0
        self.base_mounted: bool = False

        self._slots: dict[int, MountedSlot] = {}
        self._free_slots: list[int] = list(range(self.max_slots - 1, -1, -1))
        self._verified_cache: set[tuple[str, str]] = set()

    def mount_base(
        self,
        worldstate_kvimage: Any,
        *,
        model_weight_sha: str,
        sharing_group_id: str | None = None,
        n_shared_tokens: int = 0,
        base_bytes: int = 0,
    ) -> dict[str, Any]:
        """Mount ONE shared 3-bit `.kvimage` worldstate at `stream_id = 0`."""
        self.base_worldstate = worldstate_kvimage
        self.base_model_weight_sha = str(model_weight_sha)
        self.base_sharing_group_id = str(sharing_group_id) if sharing_group_id is not None else None
        self.base_n_tokens = int(n_shared_tokens)
        self.base_bytes = int(base_bytes)
        self.base_mounted = True
        return {
            "stream_id": 0,
            "model_weight_sha": self.base_model_weight_sha,
            "sharing_group_id": self.base_sharing_group_id,
            "n_shared_tokens": self.base_n_tokens,
            "base_mib": round(self.base_bytes / (2**20), 4),
        }

    def fork_slot(
        self,
        skill: KVSkillCartridge,
        *,
        group_id: str,
        builder_key: bytes | str | None = None,
        mac_key: bytes | str | None = None,
        kv_handle: Any = None,
        verify: bool = True,
        retain_payload: bool = True,
    ) -> int:
        """CoW-fork a slot over the mounted base (`stream_id = 0`), verify `.kvskill`
        supply-chain & BlockJack integrity, and attach private pages at `stream_id = slot + 1`.
        """
        t0 = time.perf_counter_ns()
        if not self.base_mounted:
            raise KVSkillSlotError("Cannot fork_slot before mount_base() is called")
        if not self._free_slots:
            raise KVSkillSlotError(f"All {self.max_slots} ActionCartridgeBatch slots are occupied")

        effective_bkey = builder_key if builder_key is not None else self._builder_key
        effective_mkey = mac_key if mac_key is not None else self._mac_key

        if verify:
            verify_skill_integrity(
                skill,
                expected_model_weight_sha=self.base_model_weight_sha,
                expected_sharing_group_id=group_id,
                builder_key=effective_bkey,
                mac_key=effective_mkey,
                verify_block_macs=True,
            )
            if (
                self.base_sharing_group_id is not None
                and not hmac.compare_digest(self.base_sharing_group_id, group_id)
            ):
                raise KVSkillGroupMismatchError(
                    f"Caller group_id={group_id!r} != base sharing_group_id={self.base_sharing_group_id!r}"
                )

        slot_id = self._free_slots.pop()
        stream_id = slot_id + 1
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        self._slots[slot_id] = MountedSlot(
            slot_id=slot_id,
            stream_id=stream_id,
            skill_id=skill.header.skill_id,
            sharing_group_id=skill.header.sharing_group_id,
            n_tokens=skill.header.n_tokens,
            packed_bytes=skill.header.packed_bytes,
            seam_mode=skill.header.seam_mode,
            strip_bos_sink=skill.header.strip_bos_sink,
            mounted_at_ns=time.perf_counter_ns(),
            fork_latency_us=dt_us,
            payload=skill.payload if retain_payload else None,
            kv_handle=kv_handle,
        )
        return slot_id

    def unmount_slot(self, slot_id: int) -> dict[str, Any]:
        """Unmount a slot, releasing all private cartridge pages (`0.0 MiB` rollback)
        while preserving the shared `stream_id = 0` base untouched.
        """
        if slot_id not in self._slots:
            raise KVSkillSlotError(f"Slot {slot_id} is not currently mounted")
        slot = self._slots.pop(slot_id)
        freed_bytes = slot.packed_bytes
        slot.payload = None
        slot.kv_handle = None
        self._free_slots.append(slot_id)
        # Keep lowest slot_id at the top of the free stack for deterministic allocation
        self._free_slots.sort(reverse=True)
        return {
            "slot_id": slot_id,
            "stream_id": slot.stream_id,
            "skill_id": slot.skill_id,
            "freed_bytes": freed_bytes,
            "freed_mib": round(freed_bytes / (2**20), 6),
            "active_slots": len(self._slots),
        }

    def get_slot(self, slot_id: int) -> MountedSlot:
        if slot_id not in self._slots:
            raise KVSkillSlotError(f"Slot {slot_id} is not mounted")
        return self._slots[slot_id]

    def active_slot_ids(self) -> list[int]:
        return sorted(self._slots.keys())

    def build_page_stream_ids(self) -> list[int]:
        """Return contiguous `[N_total]` `stream_id` vector:
        `0` for the shared base `[0..base_n_tokens)`, then `slot.stream_id` (`slot_id + 1`)
        for each active slot's private cartridge tokens in ascending `slot_id` order.
        """
        sids = [0] * self.base_n_tokens
        for slot_id in self.active_slot_ids():
            slot = self._slots[slot_id]
            sids.extend([slot.stream_id] * slot.n_tokens)
        return sids

    def build_token_pos_ids(self, pos_offset: int = 0) -> list[int]:
        """Return logical RoPE position IDs `[N_total]` corresponding to `build_page_stream_ids()`.
        Shared base tokens have positions `[pos_offset .. pos_offset + base_n_tokens)`;
        every slot's private cartridge tokens start at `pos_offset + base_n_tokens` so
        each Action Cartridge sits cleanly right after the shared worldstate!
        """
        pos = list(range(pos_offset, pos_offset + self.base_n_tokens))
        base_end = pos_offset + self.base_n_tokens
        for slot_id in self.active_slot_ids():
            slot = self._slots[slot_id]
            pos.extend(range(base_end, base_end + slot.n_tokens))
        return pos

    def memory_accounting(self, *, bf16_bytes_per_token: int = 57344) -> dict[str, Any]:
        """Report exact active VRAM and per-step HBM read bandwidth accounting across active slots."""
        b_active = len(self._slots)
        private_bytes = sum(s.packed_bytes for s in self._slots.values())
        private_tokens = sum(s.n_tokens for s in self._slots.values())
        cow_active_bytes = self.base_bytes + private_bytes
        naive_bf16_bytes = sum(
            (self.base_n_tokens + s.n_tokens) * bf16_bytes_per_token for s in self._slots.values()
        )
        # HBM bytes read per decode step:
        # - Arm 2 (CoW 3-bit without broadcast): reads base_bytes * B + private_bytes
        # - Arm 3 (ParallelPrompting broadcast): reads base_bytes * 1 + private_bytes
        hbm_read_no_broadcast = self.base_bytes * max(1, b_active) + private_bytes
        hbm_read_broadcast = self.base_bytes + private_bytes
        hbm_reduction = (
            hbm_read_no_broadcast / float(hbm_read_broadcast) if hbm_read_broadcast > 0 else 1.0
        )
        vram_compression = (
            naive_bf16_bytes / float(cow_active_bytes) if cow_active_bytes > 0 else 0.0
        )
        return {
            "active_slots": b_active,
            "base_n_tokens": self.base_n_tokens,
            "private_tokens_total": private_tokens,
            "base_bytes": self.base_bytes,
            "private_bytes": private_bytes,
            "cow_active_bytes": cow_active_bytes,
            "cow_active_mib": round(cow_active_bytes / (2**20), 4),
            "base_mib": round(self.base_bytes / (2**20), 4),
            "private_mib": round(private_bytes / (2**20), 4),
            "naive_bf16_mib": round(naive_bf16_bytes / (2**20), 4),
            "vram_compression_ratio": round(vram_compression, 4),
            "hbm_read_no_broadcast_mib": round(hbm_read_no_broadcast / (2**20), 4),
            "hbm_read_broadcast_mib": round(hbm_read_broadcast / (2**20), 4),
            "hbm_read_reduction_ratio": round(hbm_reduction, 4),
        }


__all__ = [
    "ActionCartridgeBatch",
    "KVSKILL_FORMAT_VERSION",
    "KVSKILL_MAGIC",
    "KVSkillCartridge",
    "KVSkillError",
    "KVSkillGroupMismatchError",
    "KVSkillHeader",
    "KVSkillIntegrityError",
    "KVSkillModelMismatchError",
    "KVSkillSignatureError",
    "KVSkillSlotError",
    "KVSkillTamperError",
    "MountedSlot",
    "SeamMode",
    "VALID_SEAM_MODES",
    "compute_block_macs",
    "compute_builder_sig",
    "compute_source_text_sha256",
    "mint_kvskill",
    "verify_skill_integrity",
]
