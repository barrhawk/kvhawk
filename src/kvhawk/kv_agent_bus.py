"""KVHawk v0.8.1 Agent-to-Agent KV Bus (`kv_agent_bus.py`).

Zero-PyTorch CPU default:
    Uses Python standard library + `firewall.redact_secrets` + `kv_block_guard.BlockJackMACGuard`
    only at top level. Lazily resolves `ChiefOfStaffEngine` for Tier-2 heterogeneous/cloud briefs.

Two-tier A2A handoff protocol:
  - **Tier 1 (`tier1_zero_text_kv`):** Same-weight agents (`agent_model_sha == packet.model_weight_sha`)
    exchange a `< 300 B` cryptographically signed `KVPacket` with `0` English summary decode tokens.
    Receiver verifies HMAC-SHA256 + BlockJackMACGuard in microseconds and mounts the exact `.kvimage`
    / `.kvlayer` / `pinned_blocks` / optional L-8 hop vector directly into KV memory.
  - **Tier 2 (`tier2_pointer_brief`):** Heterogeneous or cloud agents (`agent_model_sha` empty or
    different from `packet.model_weight_sha`) automatically resolve the verified packet's `task`
    through `ChiefOfStaffEngine.brief(...)` to receive disk-verified citations and verbatim snippets.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .firewall import redact_secrets
from .kv_block_guard import BlockJackFaultError, BlockJackMACGuard

KV_AGENT_BUS_SCHEMA = "kvhawk.kv_agent_bus/v1"
_BUS_DOMAIN = b"KVH-A2A-BUS-V1\x00"
_BLOCKJACK_KEY_DOMAIN = b"KVH-A2A-BJ-KEY-V1:"
_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_WIRE_MAGIC = b"KVP1"


class KVBusTamperError(RuntimeError):
    """Raised when a KVPacket fails HMAC-SHA256, BlockJack MAC, or recipient binding verification."""

    def __init__(
        self,
        message: str,
        *,
        packet_id: str = "",
        agent_id: str = "",
        reason: str = "hmac_mismatch",
    ) -> None:
        super().__init__(message)
        self.packet_id = str(packet_id)
        self.agent_id = str(agent_id)
        self.reason = str(reason)


def _validate_agent_id(agent_id: str, field_name: str = "agent_id") -> str:
    aid = str(agent_id or "").strip()
    if not aid or not _AGENT_ID_RE.match(aid) or ".." in aid or "/" in aid or "\\" in aid:
        raise ValueError(
            f"Invalid {field_name} {agent_id!r}: must match {_AGENT_ID_RE.pattern} with no path separators."
        )
    return aid


def _atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    """Atomically write bytes with flush + fsync + os.replace + best-effort dir fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        os.replace(tmp_path, path)
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _normalize_hmac_key(hmac_key: bytes | str) -> bytes:
    raw = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
    if len(raw) < 16:
        return hashlib.sha256(_BUS_DOMAIN + raw).digest()
    return raw


def _derive_block_ptr_u64(
    kvimage_sha: str,
    model_weight_sha: str,
    packet_id: str,
    block_id: int,
) -> int:
    """Deterministic 64-bit binding for BlockJackMACGuard over packet + image + block identity."""
    h = hashlib.blake2s(digest_size=8, person=b"KVHA2ABP")
    for part in (kvimage_sha, model_weight_sha, packet_id):
        b = part.encode("utf-8")
        h.update(struct.pack("<I", len(b)))
        h.update(b)
    h.update(struct.pack("<q", int(block_id)))
    val = int.from_bytes(h.digest(), "little")
    return val if val > 0 else 1


def _pack_hash_or_str(s: str) -> bytes:
    """Pack hex SHA-256 (64 hex chars) as 32 raw bytes, else UTF-8, prefixed with 1-byte flag+len."""
    if len(s) == 64:
        try:
            raw = bytes.fromhex(s)
            return b"\x01" + raw
        except ValueError:
            pass
    b = s.encode("utf-8")
    return b"\x00" + struct.pack("<H", len(b)) + b


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<H", len(b)) + b


@dataclass
class KVPacket:
    """Signed Agent-to-Agent KV handoff packet."""

    packet_id: str
    from_agent: str
    to_agent: str
    task: str
    kvimage_sha: str = ""
    kvlayer_ids: list[str] = field(default_factory=list)
    pinned_blocks: list[int] = field(default_factory=list)
    model_weight_sha: str = ""
    l8_hop_b64: str | None = None
    note: str = ""
    generation_id: int = 1
    created_at: float = field(default_factory=time.time)
    hmac_sha256: str = ""
    blockjack_macs: dict[str, str] = field(default_factory=dict)
    secrets_redacted: int = 0

    def canonical_payload(self) -> dict[str, Any]:
        """Exact canonical payload covered by `hmac_sha256`."""
        return {
            "packet_id": str(self.packet_id),
            "from_agent": str(self.from_agent),
            "to_agent": str(self.to_agent),
            "kvimage_sha": str(self.kvimage_sha),
            "kvlayer_ids": [str(x) for x in self.kvlayer_ids],
            "pinned_blocks": [int(b) for b in self.pinned_blocks],
            "model_weight_sha": str(self.model_weight_sha),
            "task": str(self.task),
            "generation_id": int(self.generation_id),
            "l8_hop_b64": self.l8_hop_b64,
            "note": str(self.note),
        }

    def canonical_bytes(self) -> bytes:
        return _BUS_DOMAIN + json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

    def to_wire_bytes(self) -> bytes:
        """Compact binary wire representation of the signed Tier-1 handoff packet (typically < 300 B)."""
        out = bytearray(_WIRE_MAGIC)
        out.extend(struct.pack("<I", int(self.generation_id)))
        out.extend(_pack_str(self.packet_id))
        out.extend(_pack_str(self.from_agent))
        out.extend(_pack_str(self.to_agent))
        out.extend(_pack_hash_or_str(self.kvimage_sha))
        out.extend(_pack_hash_or_str(self.model_weight_sha))
        out.extend(struct.pack("<H", len(self.kvlayer_ids)))
        for lid in self.kvlayer_ids:
            out.extend(_pack_str(str(lid)))
        out.extend(struct.pack("<H", len(self.pinned_blocks)))
        for bid in self.pinned_blocks:
            out.extend(struct.pack("<I", int(bid) & 0xFFFFFFFF))
        out.extend(_pack_str(self.task))
        if self.l8_hop_b64:
            out.append(1)
            out.extend(_pack_str(self.l8_hop_b64))
        else:
            out.append(0)
        if self.note:
            out.append(1)
            out.extend(_pack_str(self.note))
        else:
            out.append(0)
        out.extend(_pack_hash_or_str(self.hmac_sha256))
        return bytes(out)

    def to_compact_json_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {
            "packet_id": str(self.packet_id),
            "from_agent": str(self.from_agent),
            "to_agent": str(self.to_agent),
            "task": str(self.task),
            "kvimage_sha": str(self.kvimage_sha),
            "kvlayer_ids": [str(x) for x in self.kvlayer_ids],
            "pinned_blocks": [int(b) for b in self.pinned_blocks],
            "model_weight_sha": str(self.model_weight_sha),
            "l8_hop_b64": self.l8_hop_b64,
            "note": str(self.note),
            "generation_id": int(self.generation_id),
            "created_at": float(self.created_at),
            "hmac_sha256": str(self.hmac_sha256),
            "blockjack_macs": {str(k): str(v) for k, v in self.blockjack_macs.items()},
            "secrets_redacted": int(self.secrets_redacted),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "KVPacket":
        if not isinstance(raw, dict):
            raise KVBusTamperError("Packet entry is not a JSON object", reason="malformed_packet")
        try:
            pinned = [int(b) for b in (raw.get("pinned_blocks") or [])]
            layers = [str(x) for x in (raw.get("kvlayer_ids") or [])]
            bj_raw = raw.get("blockjack_macs") or {}
            if not isinstance(bj_raw, dict):
                raise ValueError("blockjack_macs must be a dict")
            return cls(
                packet_id=str(raw["packet_id"]),
                from_agent=str(raw["from_agent"]),
                to_agent=str(raw["to_agent"]),
                task=str(raw.get("task", "")),
                kvimage_sha=str(raw.get("kvimage_sha", "")),
                kvlayer_ids=layers,
                pinned_blocks=pinned,
                model_weight_sha=str(raw.get("model_weight_sha", "")),
                l8_hop_b64=raw.get("l8_hop_b64"),
                note=str(raw.get("note", "")),
                generation_id=int(raw["generation_id"]),
                created_at=float(raw.get("created_at", 0.0)),
                hmac_sha256=str(raw.get("hmac_sha256", "")),
                blockjack_macs={str(k): str(v) for k, v in bj_raw.items()},
                secrets_redacted=int(raw.get("secrets_redacted", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise KVBusTamperError(
                f"Malformed KVPacket fields: {exc}",
                packet_id=str(raw.get("packet_id", "")),
                agent_id=str(raw.get("to_agent", "")),
                reason="malformed_packet",
            ) from exc


class KVAgentBus:
    """Persistent, HMAC+BlockJack-authenticated Agent-to-Agent KV handoff bus."""

    def __init__(
        self,
        store_dir: str | Path,
        workspace: Any | None = None,
        chief: Any | None = None,
        hmac_key: bytes | str | None = None,
    ) -> None:
        self.store_dir = Path(store_dir).expanduser().resolve()
        self.bus_dir = self.store_dir / "agent_bus"
        self.bus_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = workspace
        self._chief = chief
        self._lock = threading.RLock()
        self._hmac_key = self._load_or_init_hmac_key(hmac_key)
        self._blockjack = BlockJackMACGuard()
        self._mvcc_coordinator: Any = None
        self._shadow_minter: Any = None

    def _load_or_init_hmac_key(self, hmac_key: bytes | str | None) -> bytes:
        if hmac_key is not None:
            return _normalize_hmac_key(hmac_key)
        key_path = self.bus_dir / ".bus_hmac.key"
        with self._lock:
            if key_path.exists():
                data = key_path.read_bytes().strip()
                if len(data) >= 16:
                    try:
                        return bytes.fromhex(data.decode("ascii"))
                    except (ValueError, UnicodeDecodeError):
                        return _normalize_hmac_key(data)
            fresh = os.urandom(32)
            _atomic_write_bytes(key_path, fresh.hex().encode("ascii") + b"\n", mode=0o600)
            return fresh

    def _ensure_blockjack_tenant(self, agent_id: str) -> None:
        if not self._blockjack.has_tenant(agent_id):
            derived = hmac.digest(
                self._hmac_key,
                _BLOCKJACK_KEY_DOMAIN + agent_id.encode("utf-8"),
                "sha256",
            )
            self._blockjack.register_tenant(agent_id, derived)

    def _get_chief(self) -> Any:
        if self._chief is not None:
            return self._chief
        if self.workspace is None:
            return None
        from .chief_of_staff import ChiefOfStaffEngine

        self._chief = ChiefOfStaffEngine(
            workspace=self.workspace,
            store_dir=self.store_dir,
        )
        return self._chief

    def inbox_path(self, agent_id: str) -> Path:
        aid = _validate_agent_id(agent_id, "agent_id")
        return self.bus_dir / f"inbox_{aid}.json"

    def _read_inbox_unlocked(self, agent_id: str) -> dict[str, Any]:
        p = self.inbox_path(agent_id)
        if not p.exists():
            return {
                "schema": KV_AGENT_BUS_SCHEMA,
                "agent_id": agent_id,
                "next_generation_id": 1,
                "packets": [],
            }
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise KVBusTamperError(
                f"Corrupted inbox JSON for agent {agent_id!r}: {exc}",
                agent_id=agent_id,
                reason="corrupted_inbox_json",
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("packets", []), list):
            raise KVBusTamperError(
                f"Malformed inbox structure for agent {agent_id!r}",
                agent_id=agent_id,
                reason="malformed_inbox",
            )
        return data

    def _compute_packet_hmac(self, pkt: KVPacket) -> str:
        return hmac.digest(self._hmac_key, pkt.canonical_bytes(), "sha256").hex()

    def _sign_blockjack_pins(self, pkt: KVPacket) -> dict[str, str]:
        if not pkt.pinned_blocks:
            return {}
        self._ensure_blockjack_tenant(pkt.to_agent)
        slab_id = pkt.kvimage_sha or pkt.packet_id
        seq_len = len(pkt.pinned_blocks)
        macs: dict[str, str] = {}
        for bid in pkt.pinned_blocks:
            ptr_u64 = _derive_block_ptr_u64(pkt.kvimage_sha, pkt.model_weight_sha, pkt.packet_id, bid)
            mac = self._blockjack.sign_entry(
                tenant_id=pkt.to_agent,
                slab_id=slab_id,
                data_ptr=ptr_u64,
                seq_len=seq_len,
                generation_id=pkt.generation_id,
                logical_block_id=bid,
            )
            macs[str(bid)] = mac.hex()
        return macs

    def verify_packet(self, pkt: KVPacket, *, expected_to_agent: str) -> float:
        """Verify recipient binding, HMAC-SHA256, and BlockJack MACs. Returns verification time in us."""
        t0 = time.perf_counter()

        if pkt.to_agent != expected_to_agent:
            raise KVBusTamperError(
                f"Cross-agent recipient spoof: packet {pkt.packet_id!r} addressed to "
                f"{pkt.to_agent!r}, found in inbox of {expected_to_agent!r}",
                packet_id=pkt.packet_id,
                agent_id=expected_to_agent,
                reason="to_agent_spoof",
            )

        expected_hmac = self._compute_packet_hmac(pkt)
        if not pkt.hmac_sha256 or not hmac.compare_digest(expected_hmac, pkt.hmac_sha256):
            raise KVBusTamperError(
                f"HMAC-SHA256 verification failed for packet {pkt.packet_id!r} (agent={expected_to_agent!r})",
                packet_id=pkt.packet_id,
                agent_id=expected_to_agent,
                reason="hmac_mismatch",
            )

        # Verify BlockJack per-block MAC bindings for pinned_blocks
        unique_pins = list(dict.fromkeys(int(b) for b in pkt.pinned_blocks))
        if len(pkt.blockjack_macs) != len(unique_pins):
            raise KVBusTamperError(
                f"BlockJack MAC count mismatch for packet {pkt.packet_id!r}: "
                f"expected {len(unique_pins)}, got {len(pkt.blockjack_macs)}",
                packet_id=pkt.packet_id,
                agent_id=expected_to_agent,
                reason="blockjack_count_mismatch",
            )
        if unique_pins:
            self._ensure_blockjack_tenant(expected_to_agent)
            slab_id = pkt.kvimage_sha or pkt.packet_id
            seq_len = len(pkt.pinned_blocks)
            for bid in unique_pins:
                mac_hex = pkt.blockjack_macs.get(str(bid))
                if not mac_hex:
                    raise KVBusTamperError(
                        f"Missing BlockJack MAC for pinned block {bid} in packet {pkt.packet_id!r}",
                        packet_id=pkt.packet_id,
                        agent_id=expected_to_agent,
                        reason="blockjack_missing_mac",
                    )
                try:
                    mac_bytes = bytes.fromhex(mac_hex)
                except ValueError as exc:
                    raise KVBusTamperError(
                        f"Malformed BlockJack MAC hex for block {bid} in packet {pkt.packet_id!r}",
                        packet_id=pkt.packet_id,
                        agent_id=expected_to_agent,
                        reason="blockjack_malformed_mac",
                    ) from exc
                ptr_u64 = _derive_block_ptr_u64(pkt.kvimage_sha, pkt.model_weight_sha, pkt.packet_id, bid)
                try:
                    self._blockjack.verify_entry(
                        tenant_id=expected_to_agent,
                        slab_id=slab_id,
                        data_ptr=ptr_u64,
                        seq_len=seq_len,
                        generation_id=pkt.generation_id,
                        mac=mac_bytes,
                        logical_block_id=bid,
                    )
                except BlockJackFaultError as exc:
                    raise KVBusTamperError(
                        f"BlockJack MAC verification failed for block {bid} in packet {pkt.packet_id!r}: {exc}",
                        packet_id=pkt.packet_id,
                        agent_id=expected_to_agent,
                        reason="blockjack_mismatch",
                    ) from exc

        return (time.perf_counter() - t0) * 1_000_000.0

    def handoff(
        self,
        from_agent: str,
        to_agent: str,
        task: str,
        *,
        kvimage_sha: str = "",
        kvlayer_ids: list[str] | None = None,
        pinned_blocks: list[int] | None = None,
        model_weight_sha: str = "",
        l8_hop_b64: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Scrub secrets, sign HMAC-SHA256 + BlockJack MACs, and persist atomically to recipient inbox."""
        src = _validate_agent_id(from_agent, "from_agent")
        dst = _validate_agent_id(to_agent, "to_agent")

        clean_task, n_task = redact_secrets(str(task or ""))
        clean_note, n_note = redact_secrets(str(note or ""))
        secrets_redacted = int(n_task) + int(n_note)

        norm_layers = [str(x) for x in (kvlayer_ids or [])]
        norm_pins: list[int] = []
        for b in (pinned_blocks or []):
            if isinstance(b, bool) or not isinstance(b, int):
                raise ValueError(f"pinned_blocks must contain integers, got {type(b).__name__}: {b!r}")
            if b < 0:
                raise ValueError(f"pinned_blocks must be non-negative, got {b}")
            norm_pins.append(int(b))

        norm_l8 = str(l8_hop_b64) if l8_hop_b64 is not None else None

        with self._lock:
            inbox = self._read_inbox_unlocked(dst)
            gen_id = int(inbox.get("next_generation_id", 1))
            pkt = KVPacket(
                packet_id=f"kvp_{uuid.uuid4().hex[:12]}",
                from_agent=src,
                to_agent=dst,
                task=clean_task,
                kvimage_sha=str(kvimage_sha or ""),
                kvlayer_ids=norm_layers,
                pinned_blocks=norm_pins,
                model_weight_sha=str(model_weight_sha or ""),
                l8_hop_b64=norm_l8,
                note=clean_note,
                generation_id=gen_id,
                created_at=time.time(),
                secrets_redacted=secrets_redacted,
            )
            pkt.hmac_sha256 = self._compute_packet_hmac(pkt)
            pkt.blockjack_macs = self._sign_blockjack_pins(pkt)

            inbox["schema"] = KV_AGENT_BUS_SCHEMA
            inbox["agent_id"] = dst
            inbox["next_generation_id"] = gen_id + 1
            inbox["packets"] = [*inbox.get("packets", []), pkt.to_dict()]
            inbox_file = self.inbox_path(dst)
            _atomic_write_json(inbox_file, inbox)

        wire_bytes = len(pkt.to_wire_bytes())
        json_bytes = len(pkt.to_compact_json_bytes())
        return {
            "ok": True,
            "schema": KV_AGENT_BUS_SCHEMA,
            "packet_id": pkt.packet_id,
            "from_agent": pkt.from_agent,
            "to_agent": pkt.to_agent,
            "generation_id": pkt.generation_id,
            "hmac_sha256": pkt.hmac_sha256,
            "blockjack_bound_blocks": len(pkt.blockjack_macs),
            "secrets_redacted": secrets_redacted,
            "summary_tokens": 0,
            "packet_wire_bytes": wire_bytes,
            "packet_json_bytes": json_bytes,
            "inbox_path": str(inbox_file),
            "packet": pkt.to_dict(),
        }

    def pickup(
        self,
        agent_id: str,
        *,
        agent_model_sha: str = "",
        consume: bool = True,
        include_snippets: bool = True,
        max_tokens: int = 500,
        raise_on_tamper: bool = True,
    ) -> dict[str, Any]:
        """Verify all inbox packets and resolve Tier-1 zero-text KV mounts or Tier-2 verified briefs."""
        aid = _validate_agent_id(agent_id, "agent_id")
        model_sha = str(agent_model_sha or "").strip()

        with self._lock:
            inbox = self._read_inbox_unlocked(aid)
            raw_packets = list(inbox.get("packets", []))

            resolved: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            total_verify_us = 0.0

            for raw in raw_packets:
                try:
                    pkt = KVPacket.from_dict(raw)
                    verify_us = self.verify_packet(pkt, expected_to_agent=aid)
                    total_verify_us += verify_us
                except KVBusTamperError as exc:
                    if raise_on_tamper:
                        raise
                    rejected.append(
                        {
                            "packet_id": exc.packet_id,
                            "reason": exc.reason,
                            "error": str(exc),
                        }
                    )
                    continue

                is_tier1 = bool(model_sha and pkt.model_weight_sha and model_sha == pkt.model_weight_sha)
                if is_tier1:
                    resolved.append(
                        {
                            "packet_id": pkt.packet_id,
                            "from_agent": pkt.from_agent,
                            "to_agent": pkt.to_agent,
                            "task": pkt.task,
                            "note": pkt.note,
                            "generation_id": pkt.generation_id,
                            "handoff_tier": "tier1_zero_text_kv",
                            "kvimage_sha": pkt.kvimage_sha,
                            "kvlayer_ids": list(pkt.kvlayer_ids),
                            "pinned_blocks": list(pkt.pinned_blocks),
                            "model_weight_sha": pkt.model_weight_sha,
                            "l8_hop_b64": pkt.l8_hop_b64,
                            "summary_tokens": 0,
                            "mount_descriptor": {
                                "kvimage_sha": pkt.kvimage_sha,
                                "kvlayer_ids": list(pkt.kvlayer_ids),
                                "pinned_blocks": list(pkt.pinned_blocks),
                                "model_weight_sha": pkt.model_weight_sha,
                                "l8_hop_b64": pkt.l8_hop_b64,
                                "summary_tokens": 0,
                            },
                            "verified": True,
                            "verify_us": round(verify_us, 2),
                            "secrets_redacted": pkt.secrets_redacted,
                        }
                    )
                else:
                    chief = self._get_chief()
                    if chief is not None:
                        brief = chief.brief(
                            pkt.task,
                            include_snippets=bool(include_snippets),
                            max_tokens=int(max_tokens),
                        )
                        summary_tokens = int(brief.get("est_tokens", 0))
                    else:
                        brief = {
                            "ok": True,
                            "task": pkt.task,
                            "citations": [],
                            "snippets": [],
                            "note": "No workspace attached for Tier-2 brief resolution.",
                        }
                        summary_tokens = 0
                    resolved.append(
                        {
                            "packet_id": pkt.packet_id,
                            "from_agent": pkt.from_agent,
                            "to_agent": pkt.to_agent,
                            "task": pkt.task,
                            "note": pkt.note,
                            "generation_id": pkt.generation_id,
                            "handoff_tier": "tier2_pointer_brief",
                            "kvimage_sha": pkt.kvimage_sha,
                            "kvlayer_ids": list(pkt.kvlayer_ids),
                            "pinned_blocks": list(pkt.pinned_blocks),
                            "model_weight_sha": pkt.model_weight_sha,
                            "l8_hop_b64": pkt.l8_hop_b64,
                            "summary_tokens": summary_tokens,
                            "brief": brief,
                            "verified": True,
                            "verify_us": round(verify_us, 2),
                            "secrets_redacted": pkt.secrets_redacted,
                        }
                    )

            if consume and raw_packets and not rejected:
                inbox["packets"] = []
                _atomic_write_json(self.inbox_path(aid), inbox)

        return {
            "ok": True,
            "schema": KV_AGENT_BUS_SCHEMA,
            "agent_id": aid,
            "count": len(resolved),
            "packets": resolved,
            "rejected_count": len(rejected),
            "rejected": rejected,
            "verify_us": round(total_verify_us, 2),
            "consumed": bool(consume and raw_packets and not rejected),
        }

    # ------------------------------------------------------------------
    # v0.8.4 MVCC Swarm + 354 KiB L-8 Routing + Shadow Minter Bus Hooks
    # ------------------------------------------------------------------
    def get_mvcc_coordinator(self, *, swarm_id: str = "kvhawk-bus-swarm") -> Any:
        """Lazily initialize or return the Zero-PyTorch `MVCCSwarmCoordinator` bound to this bus."""
        if self._mvcc_coordinator is None:
            from .mvcc_swarm import MVCCSwarmCoordinator

            self._mvcc_coordinator = MVCCSwarmCoordinator(
                swarm_id=swarm_id,
                master_key=self._hmac_key,
                stage_dir=self.bus_dir / "mvcc_stages",
            )
        return self._mvcc_coordinator

    def mvcc_commit(
        self,
        cap_token: Any,
        snapshot: Any,
        ops: list[Any],
        *,
        stage_file: str | None = None,
        lease_id: str | None = None,
        coordinator: Any | None = None,
    ) -> dict[str, Any]:
        """Submit an MVCC/RGA AST-block commit through the swarm coordinator."""
        from .mvcc_swarm import MVCCCommitRequest

        coord = coordinator if coordinator is not None else self.get_mvcc_coordinator()
        res = coord.commit(
            MVCCCommitRequest(
                cap_token=cap_token,
                snapshot=snapshot,
                ops=list(ops),
                stage_file=stage_file,
                lease_id=lease_id,
            )
        )
        return res.to_dict()

    def l8_route_packet(
        self,
        l8_payload: bytes | Any,
        centroid_index: Any,
        *,
        top_k: int = 8,
        use_bloom_filter: bool = False,
        top_anchors: int | None = None,
    ) -> dict[str, Any]:
        """Parse a `354.0 KiB` (`362,496 B`) Layer-8 Latent-Hop packet and score MaxSim."""
        from .mvcc_swarm import L8_TOTAL_BYTES, L8HopPayload

        if isinstance(l8_payload, (bytes, bytearray, memoryview)):
            raw = bytes(l8_payload)
            payload = L8HopPayload.from_bytes(raw)
            payload_bytes = len(raw)
        elif isinstance(l8_payload, L8HopPayload):
            payload = l8_payload
            payload_bytes = L8_TOTAL_BYTES
        else:
            raise TypeError(f"Expected bytes or L8HopPayload, got {type(l8_payload).__name__}")

        top_ids, top_scores, latency_ms = centroid_index.score_maxsim(
            payload,
            top_k=top_k,
            use_bloom_filter=use_bloom_filter,
            top_anchors=top_anchors,
        )
        return {
            "ok": True,
            "src_model_id": payload.src_model_id,
            "src_layer_idx": payload.src_layer_idx,
            "payload_bytes": payload_bytes,
            "top_block_ids": [int(x) for x in top_ids.tolist()],
            "top_scores": [round(float(x), 6) for x in top_scores.tolist()],
            "latency_ms": round(float(latency_ms), 4),
        }

    def shadow_mint_diff(
        self,
        cli_response: dict[str, Any],
        *,
        cap_token: Any,
        snapshot: Any,
        coordinator: Any | None = None,
        l8_encoder: Any | None = None,
        inline_kv_delta: bytes = b"",
    ) -> dict[str, Any]:
        """Validate headless `agy` JSON (`S7` guard), compile `.kvlayer` + `354 KiB` L-8 packet, and commit."""
        from .mvcc_swarm import ShadowMinterBridge

        bridge = ShadowMinterBridge(
            output_dir=self.bus_dir / "shadow_layers",
            l8_encoder=l8_encoder,
        )
        coord = coordinator if coordinator is not None else self.get_mvcc_coordinator()
        return bridge.compile_diff_to_packet(
            cli_response,
            cap_token=cap_token,
            snapshot=snapshot,
            coordinator=coord,
            inline_kv_delta=inline_kv_delta,
        )
