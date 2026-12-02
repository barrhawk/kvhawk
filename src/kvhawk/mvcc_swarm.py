"""KVHawk v0.8.4 Multi-Writer MVCC/RGA CRDT Shared KV Memory OS (`mvcc_swarm.py`).

Zero-PyTorch CPU default:
    Uses Python standard library + NumPy + `firewall.redact_secrets` only at top level.
    Optional `pyzmq` and `blake3` are used when installed, with clean framed TCP/IPC sockets
    and OpenSSL-backed HMAC-SHA256 fallbacks otherwise.

Core components:
  1. `ScopedCapToken`:
     Keyed BLAKE3 / HMAC-SHA256 capability token over `(swarm_id, agent_id, key_epoch,
     perm_mask, min_fenced_gen_id, exp_unix_ns, write_glob_bloom[64B])`. Rejects invalid
     MACs, expired leases, insufficient perms, fenced-gen violations, and out-of-scope
     write paths in `< 5 us` on CPU.
  2. `ASTBlockDeltaOp` + `RGABlockSequence` + `MVCCSwarmCoordinator`:
     Snapshot Isolation (`SnapshotView(base_epoch, read_gen_id)`), Generation Fencing,
     and deterministic 3-way RGA AST-block CRDT rebase:
       - `S1:CLEAN_COMMIT`: `current_file_gen[f] <= read_gen_id`, atomic `global_gen_id++`.
       - `S2:STALE_DISJOINT_REBASE`: `current_file_gen[f] > read_gen_id`, disjoint `TouchedAST`,
         reuses existing Pre-RoPE pages with 0 re-mints, flags `requires_boundary_pic` if
         any `sig_hash64` changed.
       - `S3:STALE_OVERLAP_ABORT`: overlapping `TouchedAST`, returns structured
         `MVCC_AST_CONFLICT` with `SnapshotView(g_now)` + colliding block diff.
       - `S4:CAPABILITY_OR_MAC_FAULT`: capability / MAC / scope rejection.
       - `S5:WRITER_CRASH_OR_LEASE_EXP`: orphan `stage_*.kvlayer` GC.
  3. Exact `354.0 KiB` (`362,496 B`) Layer-8 Latent-Hop Routing:
     `L8HopPayload` (`2,048 B` header + `360,448 B` `64 x 2816` fp16/bf16 L2-normalized anchors)
     and `L8BlockCentroidIndex` (2 normalized sub-centroids per block, weighted MaxSim).
  4. Binary 4-Frame Transport (`SwarmTransportServer` / `SwarmTransportClient`):
     Transmits 4-part `KVPacketEnvelopeV2` frames (`[Header+CapToken, MVCC Manifest,
     354 KiB L-8 Hop, Inline 3-bit KV Delta]`) over ZeroMQ (if installed) or framed TCP/IPC.
     `RDMARendezvousDesc` is provided as a parked transport descriptor stub.
  5. Cloud CLI Shadow Minter Bridge (`ShadowMinterBridge`):
     Validates headless `agy` JSON responses (`exit_code == 0` AND `len(denied_actions) == 0`,
     rejecting `S7:CLOUD_CLI_SUBAGENT_FAULT`) and compiles cloud text diffs into signed
     `.kvlayer` files + `354.0 KiB` L-8 hop packets.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import socket
import socketserver
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, IntFlag
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .firewall import redact_secrets

try:
    import blake3 as _blake3_mod  # type: ignore[import-not-found]
except Exception:
    _blake3_mod = None

try:
    import zmq as _zmq_mod  # type: ignore[import-not-found]
except Exception:
    _zmq_mod = None

MVCC_SWARM_SCHEMA = "kvhawk.mvcc_swarm/v1"
KVLAYER_MVCC_SCHEMA = "kvhawk.kvlayer_mvcc/v1"
DEFAULT_MAX_REBASE_DEPTH = 3
DEFAULT_L8_CONTRASTIVE_DIM = 256
DEFAULT_INT8_SHORTLIST_K = 64

# Exact Layer-8 Latent-Hop Payload dimensions (354.0 KiB = 362,496 B)
L8_MAGIC = b"L8HP"
L8_VERSION = 1
L8_SRC_LAYER_IDX = 8
L8_N_ANCHORS = 64
L8_D_CANONICAL = 2816
L8_HEADER_BYTES = 2048
L8_BLOOM_BYTES = 1024
L8_PAYLOAD_BYTES = L8_N_ANCHORS * L8_D_CANONICAL * 2  # 360,448 B
L8_TOTAL_BYTES = L8_HEADER_BYTES + L8_PAYLOAD_BYTES  # 362,496 B == 354.0 KiB
assert L8_TOTAL_BYTES == 362_496

CAP_BLOOM_BYTES = 64
_CAP_MAGIC = b"KVC1"
_CAP_DOMAIN = b"KVH-CAP-V1\x00"
_ENV_MAGIC = b"KVE2"
_TCP_FRAME_MAGIC = b"KV4F"
_MAC_ALGO_HMAC_SHA256 = 0
_MAC_ALGO_BLAKE3 = 1

_CAP_HDR_STRUCT = struct.Struct("<HHIIQQB")
_BLOOM_UNPACK = struct.Struct("<HHHH")
_L8_HEADER_FIXED_STRUCT = struct.Struct("<4sHHHHBBH64s32s")
assert _L8_HEADER_FIXED_STRUCT.size == 112
_L8_WEIGHTS_BYTES = L8_N_ANCHORS * 4  # 256 B
_L8_HEADER_USED = _L8_HEADER_FIXED_STRUCT.size + _L8_WEIGHTS_BYTES + L8_BLOOM_BYTES  # 1392 B
_L8_HEADER_PAD = L8_HEADER_BYTES - _L8_HEADER_USED  # 656 B
assert _L8_HEADER_PAD == 656


class CapPerm(IntFlag):
    """Bitmask permissions encoded inside `ScopedCapToken`."""

    NONE = 0
    READ_BASE = 1 << 0
    READ_LAYER = 1 << 1
    WRITE_NS = 1 << 2
    HANDOFF = 1 << 3
    GC = 1 << 4
    ALL = READ_BASE | READ_LAYER | WRITE_NS | HANDOFF | GC


class MVCCStatus(str, Enum):
    """Canonical v0.8.4 MVCC swarm state machine outcomes."""

    S1_CLEAN_COMMIT = "S1:CLEAN_COMMIT"
    S2_STALE_DISJOINT_REBASE = "S2:STALE_DISJOINT_REBASE"
    S3_STALE_OVERLAP_ABORT = "S3:STALE_OVERLAP_ABORT"
    S4_CAPABILITY_OR_MAC_FAULT = "S4:CAPABILITY_OR_MAC_FAULT"
    S5_WRITER_CRASH_OR_LEASE_EXP = "S5:WRITER_CRASH_OR_LEASE_EXP"
    S7_CLOUD_CLI_SUBAGENT_FAULT = "S7:CLOUD_CLI_SUBAGENT_FAULT"


class CapTokenFaultError(PermissionError):
    """Raised on `S4:CAPABILITY_OR_MAC_FAULT`."""

    def __init__(self, message: str, *, reason: str = "mac_mismatch", agent_id: str = "") -> None:
        super().__init__(message)
        self.status = MVCCStatus.S4_CAPABILITY_OR_MAC_FAULT
        self.reason = str(reason)
        self.agent_id = str(agent_id)


class CloudCLISubagentFaultError(RuntimeError):
    """Raised on `S7:CLOUD_CLI_SUBAGENT_FAULT`."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = -1,
        denied_actions: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = MVCCStatus.S7_CLOUD_CLI_SUBAGENT_FAULT
        self.exit_code = int(exit_code)
        self.denied_actions = list(denied_actions or [])


# ---------------------------------------------------------------------------
# Fast Hashing & Path-Prefix Bloom Filters
# ---------------------------------------------------------------------------
def _normalize_key32(key: bytes | str) -> bytes:
    raw = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if len(raw) == 32:
        return raw
    return hashlib.sha256(_CAP_DOMAIN + raw).digest()


def _keyed_mac(key32: bytes, msg: bytes, *, prefer_blake3: bool = True) -> tuple[int, bytes]:
    if prefer_blake3 and _blake3_mod is not None:
        return _MAC_ALGO_BLAKE3, _blake3_mod.blake3(msg, key=key32).digest()
    return _MAC_ALGO_HMAC_SHA256, hmac.digest(key32, msg, "sha256")


def _verify_keyed_mac(key32: bytes, msg: bytes, mac: bytes, algo: int) -> bool:
    if algo == _MAC_ALGO_BLAKE3:
        if _blake3_mod is None:
            return False
        expected = _blake3_mod.blake3(msg, key=key32).digest()
    elif algo == _MAC_ALGO_HMAC_SHA256:
        expected = hmac.digest(key32, msg, "sha256")
    else:
        return False
    return hmac.compare_digest(expected, mac)


def hash64(data: str | bytes) -> int:
    """Fast deterministic 64-bit unsigned content/signature hash."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return int.from_bytes(hashlib.blake2s(raw, digest_size=8).digest(), "little")


def _normalize_prefix(p: str) -> str:
    s = str(p or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def _path_ancestors(path: str) -> list[str]:
    """Generate candidate directory/file/AST prefixes for Bloom membership checks."""
    norm = _normalize_prefix(path)
    out = ["*"]
    if not norm:
        return out
    # Handle AST suffix `file.py::func_name`
    file_part = norm.split("::", 1)[0]
    parts = file_part.split("/")
    acc = ""
    for i, part in enumerate(parts):
        if not part:
            continue
        acc = f"{acc}/{part}" if acc else part
        if i < len(parts) - 1:
            out.append(acc + "/")
            out.append(acc)
        else:
            out.append(acc)
    if "::" in norm:
        out.append(norm)
    return out


def _bloom_indices(token: str, n_bits: int, k: int = 4) -> tuple[int, ...]:
    digest = hashlib.blake2s(token.encode("utf-8"), digest_size=8).digest()
    a, b, c, d = _BLOOM_UNPACK.unpack(digest)
    mask = n_bits - 1
    if n_bits & mask == 0:
        return (a & mask, b & mask, c & mask, d & mask)[:k]
    return (a % n_bits, b % n_bits, c % n_bits, d % n_bits)[:k]


def build_bloom_filter(prefixes: list[str] | tuple[str, ...], *, n_bytes: int = CAP_BLOOM_BYTES) -> bytes:
    """Build a fixed-size Bloom filter over normalized directory/AST prefixes."""
    buf = bytearray(n_bytes)
    n_bits = n_bytes * 8
    for p in prefixes:
        norm = _normalize_prefix(p)
        if not norm:
            continue
        for bit in _bloom_indices(norm, n_bits):
            buf[bit >> 3] |= 1 << (bit & 7)
    return bytes(buf)


def bloom_contains_token(bloom: bytes, token: str) -> bool:
    n_bits = len(bloom) * 8
    if n_bits == 0:
        return False
    for bit in _bloom_indices(token, n_bits):
        if not (bloom[bit >> 3] & (1 << (bit & 7))):
            return False
    return True


def bloom_allows_path(bloom: bytes, path: str) -> bool:
    """Return True if any directory/file/AST ancestor prefix of `path` is set in `bloom`."""
    if not bloom or not any(bloom):
        return False
    for cand in _path_ancestors(path):
        if bloom_contains_token(bloom, cand):
            return True
    return False


# ---------------------------------------------------------------------------
# 1. ScopedCapToken (< 5 us verification on CPU)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScopedCapToken:
    """Cryptographically bound capability token for multi-writer MVCC swarm operations."""

    swarm_id: str
    agent_id: str
    key_epoch: int
    perm_mask: int
    min_fenced_gen_id: int
    exp_unix_ns: int
    write_glob_bloom: bytes  # Exact 64 bytes
    mac: bytes = b""
    mac_algo: int = _MAC_ALGO_HMAC_SHA256

    def __post_init__(self) -> None:
        if len(self.write_glob_bloom) != CAP_BLOOM_BYTES:
            raise ValueError(
                f"write_glob_bloom must be exactly {CAP_BLOOM_BYTES} bytes, got {len(self.write_glob_bloom)}"
            )

    def canonical_bytes(self) -> bytes:
        s_b = self.swarm_id.encode("utf-8")
        a_b = self.agent_id.encode("utf-8")
        return (
            _CAP_DOMAIN
            + _CAP_HDR_STRUCT.pack(
                len(s_b),
                len(a_b),
                self.key_epoch & 0xFFFFFFFF,
                self.perm_mask & 0xFFFFFFFF,
                self.min_fenced_gen_id & 0xFFFFFFFFFFFFFFFF,
                self.exp_unix_ns & 0xFFFFFFFFFFFFFFFF,
                self.mac_algo & 0xFF,
            )
            + s_b
            + a_b
            + self.write_glob_bloom
        )

    @classmethod
    def issue(
        cls,
        *,
        master_key: bytes | str,
        swarm_id: str,
        agent_id: str,
        key_epoch: int = 1,
        perm_mask: int = int(CapPerm.ALL),
        min_fenced_gen_id: int = 0,
        exp_unix_ns: int | None = None,
        ttl_seconds: float = 60.0,
        write_prefixes: list[str] | tuple[str, ...] = ("*",),
        prefer_blake3: bool = True,
    ) -> "ScopedCapToken":
        key32 = _normalize_key32(master_key)
        exp_ns = int(exp_unix_ns) if exp_unix_ns is not None else int(time.time_ns() + ttl_seconds * 1e9)
        bloom = build_bloom_filter(write_prefixes, n_bytes=CAP_BLOOM_BYTES)
        algo = _MAC_ALGO_BLAKE3 if (prefer_blake3 and _blake3_mod is not None) else _MAC_ALGO_HMAC_SHA256
        unsigned = cls(
            swarm_id=str(swarm_id),
            agent_id=str(agent_id),
            key_epoch=int(key_epoch),
            perm_mask=int(perm_mask),
            min_fenced_gen_id=int(min_fenced_gen_id),
            exp_unix_ns=exp_ns,
            write_glob_bloom=bloom,
            mac=b"",
            mac_algo=algo,
        )
        used_algo, digest = _keyed_mac(key32, unsigned.canonical_bytes(), prefer_blake3=prefer_blake3)
        return cls(
            swarm_id=unsigned.swarm_id,
            agent_id=unsigned.agent_id,
            key_epoch=unsigned.key_epoch,
            perm_mask=unsigned.perm_mask,
            min_fenced_gen_id=unsigned.min_fenced_gen_id,
            exp_unix_ns=unsigned.exp_unix_ns,
            write_glob_bloom=unsigned.write_glob_bloom,
            mac=digest,
            mac_algo=used_algo,
        )

    def verify(
        self,
        master_key: bytes | str,
        *,
        expected_swarm_id: str | None = None,
        expected_key_epoch: int | None = None,
        required_perm: int = 0,
        write_paths: list[str] | tuple[str, ...] | None = None,
        fenced_gen_id: int | None = None,
        now_ns: int | None = None,
    ) -> float:
        """Verify MAC, lease, epoch, permissions, generation fence, and write scope.

        Returns verification time in microseconds; raises `CapTokenFaultError` on any violation.
        """
        t0 = time.perf_counter_ns()
        cur_ns = time.time_ns() if now_ns is None else int(now_ns)

        if cur_ns > self.exp_unix_ns:
            raise CapTokenFaultError(
                f"ScopedCapToken expired for agent {self.agent_id!r}",
                reason="lease_expired",
                agent_id=self.agent_id,
            )
        if expected_swarm_id is not None and self.swarm_id != expected_swarm_id:
            raise CapTokenFaultError(
                f"Swarm ID mismatch: expected {expected_swarm_id!r}, got {self.swarm_id!r}",
                reason="swarm_id_mismatch",
                agent_id=self.agent_id,
            )
        if expected_key_epoch is not None and self.key_epoch != expected_key_epoch:
            raise CapTokenFaultError(
                f"Key epoch mismatch: expected {expected_key_epoch}, got {self.key_epoch}",
                reason="key_epoch_mismatch",
                agent_id=self.agent_id,
            )
        if required_perm and (self.perm_mask & required_perm) != required_perm:
            raise CapTokenFaultError(
                f"Insufficient capability perms: required {required_perm:#x}, got {self.perm_mask:#x}",
                reason="insufficient_perm",
                agent_id=self.agent_id,
            )
        if fenced_gen_id is not None and fenced_gen_id < self.min_fenced_gen_id:
            raise CapTokenFaultError(
                f"Generation fence violation: gen {fenced_gen_id} < min_fenced_gen_id {self.min_fenced_gen_id}",
                reason="fenced_gen_violation",
                agent_id=self.agent_id,
            )

        key32 = master_key if (isinstance(master_key, bytes) and len(master_key) == 32) else _normalize_key32(master_key)
        if len(self.mac) != 32 or not _verify_keyed_mac(key32, self.canonical_bytes(), self.mac, self.mac_algo):
            raise CapTokenFaultError(
                f"ScopedCapToken MAC verification failed for agent {self.agent_id!r}",
                reason="mac_mismatch",
                agent_id=self.agent_id,
            )

        if write_paths:
            for p in write_paths:
                if not bloom_allows_path(self.write_glob_bloom, p):
                    raise CapTokenFaultError(
                        f"Write path {p!r} rejected by ScopedCapToken write_glob_bloom for agent {self.agent_id!r}",
                        reason="path_out_of_scope",
                        agent_id=self.agent_id,
                    )

        return (time.perf_counter_ns() - t0) / 1000.0

    def to_bytes(self) -> bytes:
        s_b = self.swarm_id.encode("utf-8")
        a_b = self.agent_id.encode("utf-8")
        return (
            _CAP_MAGIC
            + struct.pack(
                "<HHIIQQB",
                len(s_b),
                len(a_b),
                int(self.key_epoch) & 0xFFFFFFFF,
                int(self.perm_mask) & 0xFFFFFFFF,
                int(self.min_fenced_gen_id) & 0xFFFFFFFFFFFFFFFF,
                int(self.exp_unix_ns) & 0xFFFFFFFFFFFFFFFF,
                int(self.mac_algo) & 0xFF,
            )
            + s_b
            + a_b
            + self.write_glob_bloom
            + self.mac
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "ScopedCapToken":
        if len(data) < 4 + 29 + CAP_BLOOM_BYTES + 32 or data[:4] != _CAP_MAGIC:
            raise CapTokenFaultError("Malformed ScopedCapToken wire bytes", reason="malformed_token")
        s_len, a_len, key_epoch, perm_mask, min_gen, exp_ns, mac_algo = struct.unpack_from("<HHIIQQB", data, 4)
        off = 4 + 29
        end_s = off + s_len
        end_a = end_s + a_len
        end_bloom = end_a + CAP_BLOOM_BYTES
        end_mac = end_bloom + 32
        if len(data) < end_mac:
            raise CapTokenFaultError("Truncated ScopedCapToken wire bytes", reason="malformed_token")
        return cls(
            swarm_id=data[off:end_s].decode("utf-8"),
            agent_id=data[end_s:end_a].decode("utf-8"),
            key_epoch=int(key_epoch),
            perm_mask=int(perm_mask),
            min_fenced_gen_id=int(min_gen),
            exp_unix_ns=int(exp_ns),
            write_glob_bloom=data[end_a:end_bloom],
            mac=data[end_bloom:end_mac],
            mac_algo=int(mac_algo),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "swarm_id": self.swarm_id,
            "agent_id": self.agent_id,
            "key_epoch": self.key_epoch,
            "perm_mask": self.perm_mask,
            "min_fenced_gen_id": self.min_fenced_gen_id,
            "exp_unix_ns": self.exp_unix_ns,
            "write_glob_bloom_hex": self.write_glob_bloom.hex(),
            "mac_hex": self.mac.hex(),
            "mac_algo": self.mac_algo,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ScopedCapToken":
        return cls(
            swarm_id=str(raw["swarm_id"]),
            agent_id=str(raw["agent_id"]),
            key_epoch=int(raw["key_epoch"]),
            perm_mask=int(raw["perm_mask"]),
            min_fenced_gen_id=int(raw["min_fenced_gen_id"]),
            exp_unix_ns=int(raw["exp_unix_ns"]),
            write_glob_bloom=bytes.fromhex(str(raw["write_glob_bloom_hex"])),
            mac=bytes.fromhex(str(raw["mac_hex"])),
            mac_algo=int(raw.get("mac_algo", _MAC_ALGO_HMAC_SHA256)),
        )


# ---------------------------------------------------------------------------
# 2. AST-Block RGA CRDT + MVCC Swarm Coordinator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SnapshotView:
    """Immutable Snapshot Isolation view at `(base_epoch, read_gen_id)`."""

    base_epoch: int
    read_gen_id: int
    file_gens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_epoch": int(self.base_epoch),
            "read_gen_id": int(self.read_gen_id),
            "file_gens": {str(k): int(v) for k, v in self.file_gens.items()},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SnapshotView":
        return cls(
            base_epoch=int(raw["base_epoch"]),
            read_gen_id=int(raw["read_gen_id"]),
            file_gens={str(k): int(v) for k, v in (raw.get("file_gens") or {}).items()},
        )


@dataclass(frozen=True)
class ASTBlockDeltaOp:
    """Single AST-block mutation op in an MVCC commit."""

    op_type: str  # "REPLACE" | "INSERT_AFTER" | "DELETE"
    file_path: str
    ast_block_id: str
    anchor_block_id: str | None = None
    lamport_ts: int = 0
    agent_id: str = ""
    content_hash64: int = 0
    sig_hash64: int = 0
    pre_rope_page_id: str = ""
    token_count: int = 64
    source_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "file_path": self.file_path,
            "ast_block_id": self.ast_block_id,
            "anchor_block_id": self.anchor_block_id,
            "lamport_ts": int(self.lamport_ts),
            "agent_id": self.agent_id,
            "content_hash64": int(self.content_hash64),
            "sig_hash64": int(self.sig_hash64),
            "pre_rope_page_id": self.pre_rope_page_id,
            "token_count": int(self.token_count),
            "source_text": self.source_text,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ASTBlockDeltaOp":
        return cls(
            op_type=str(raw["op_type"]),
            file_path=str(raw["file_path"]),
            ast_block_id=str(raw["ast_block_id"]),
            anchor_block_id=raw.get("anchor_block_id"),
            lamport_ts=int(raw.get("lamport_ts", 0)),
            agent_id=str(raw.get("agent_id", "")),
            content_hash64=int(raw.get("content_hash64", 0)),
            sig_hash64=int(raw.get("sig_hash64", 0)),
            pre_rope_page_id=str(raw.get("pre_rope_page_id", "")),
            token_count=int(raw.get("token_count", 64)),
            source_text=str(raw.get("source_text", "")),
        )


@dataclass
class RGABlockNode:
    """Node inside a per-file Replicated Growable Array (RGA) AST-block sequence."""

    block_id: str
    lamport_ts: int = 0
    agent_id: str = ""
    content_hash64: int = 0
    sig_hash64: int = 0
    pre_rope_page_id: str = ""
    token_count: int = 64
    tombstone: bool = False
    last_gen_id: int = 0


class RGABlockSequence:
    """Deterministic Replicated Growable Array (RGA) over AST blocks of one source file.

    Guarantees strong eventual consistency: concurrent `INSERT_AFTER` operations at the
    same anchor are totally ordered by descending `(lamport_ts, agent_id, block_id)`.
    Disjoint `REPLACE` / `INSERT_AFTER` / `DELETE` ops preserve unmodified Pre-RoPE KV
    pages with 0 re-mints; only logical RoPE token offsets shift on page-in.
    """

    def __init__(self, file_path: str, nodes: list[RGABlockNode] | None = None) -> None:
        self.file_path = str(file_path)
        self._nodes: list[RGABlockNode] = list(nodes or [])
        self._index: dict[str, int] = {n.block_id: i for i, n in enumerate(self._nodes)}

    def _rebuild_index(self) -> None:
        self._index = {n.block_id: i for i, n in enumerate(self._nodes)}

    def get_node(self, block_id: str) -> RGABlockNode | None:
        idx = self._index.get(block_id)
        return self._nodes[idx] if idx is not None else None

    def active_blocks(self) -> list[RGABlockNode]:
        return [n for n in self._nodes if not n.tombstone]

    def recompute_rope_offsets(self) -> list[tuple[str, int, int]]:
        """Return `(block_id, start_tok, end_tok)` for RoPE-on-page-in without re-minting."""
        offsets: list[tuple[str, int, int]] = []
        cursor = 0
        for n in self._nodes:
            if n.tombstone:
                continue
            end = cursor + int(n.token_count)
            offsets.append((n.block_id, cursor, end))
            cursor = end
        return offsets

    def apply_op(self, op: ASTBlockDeltaOp, gen_id: int) -> bool:
        """Apply an AST-block op in place. Returns `True` if `sig_hash64` changed."""
        op_type = op.op_type.upper()
        if op_type == "REPLACE":
            existing = self.get_node(op.ast_block_id)
            if existing is None:
                node = RGABlockNode(
                    block_id=op.ast_block_id,
                    lamport_ts=op.lamport_ts,
                    agent_id=op.agent_id,
                    content_hash64=op.content_hash64,
                    sig_hash64=op.sig_hash64,
                    pre_rope_page_id=op.pre_rope_page_id,
                    token_count=op.token_count,
                    tombstone=False,
                    last_gen_id=gen_id,
                )
                self._nodes.append(node)
                self._rebuild_index()
                return True
            sig_changed = existing.sig_hash64 != op.sig_hash64
            existing.lamport_ts = max(existing.lamport_ts, op.lamport_ts)
            existing.agent_id = op.agent_id or existing.agent_id
            existing.content_hash64 = op.content_hash64
            existing.sig_hash64 = op.sig_hash64
            if op.pre_rope_page_id:
                existing.pre_rope_page_id = op.pre_rope_page_id
            existing.token_count = op.token_count
            existing.tombstone = False
            existing.last_gen_id = gen_id
            return sig_changed

        if op_type == "DELETE":
            existing = self.get_node(op.ast_block_id)
            if existing is None:
                return False
            existing.tombstone = True
            existing.last_gen_id = gen_id
            return True

        if op_type == "INSERT_AFTER":
            if op.ast_block_id in self._index:
                # Idempotent update if already present
                return self.apply_op(
                    ASTBlockDeltaOp(
                        op_type="REPLACE",
                        file_path=op.file_path,
                        ast_block_id=op.ast_block_id,
                        lamport_ts=op.lamport_ts,
                        agent_id=op.agent_id,
                        content_hash64=op.content_hash64,
                        sig_hash64=op.sig_hash64,
                        pre_rope_page_id=op.pre_rope_page_id,
                        token_count=op.token_count,
                    ),
                    gen_id,
                )
            if op.anchor_block_id is None:
                pos = 0
            elif op.anchor_block_id in self._index:
                pos = self._index[op.anchor_block_id] + 1
            else:
                pos = len(self._nodes)
            # RGA tie-breaking: skip right past sibling nodes with higher (lamport_ts, agent_id, block_id)
            new_key = (op.lamport_ts, op.agent_id, op.ast_block_id)
            while pos < len(self._nodes):
                cur = self._nodes[pos]
                cur_key = (cur.lamport_ts, cur.agent_id, cur.block_id)
                if cur_key > new_key:
                    pos += 1
                else:
                    break
            node = RGABlockNode(
                block_id=op.ast_block_id,
                lamport_ts=op.lamport_ts,
                agent_id=op.agent_id,
                content_hash64=op.content_hash64,
                sig_hash64=op.sig_hash64,
                pre_rope_page_id=op.pre_rope_page_id,
                token_count=op.token_count,
                tombstone=False,
                last_gen_id=gen_id,
            )
            self._nodes.insert(pos, node)
            self._rebuild_index()
            return True

        raise ValueError(f"Unsupported ASTBlockDeltaOp.op_type: {op.op_type!r}")


@dataclass
class MVCCCommitRequest:
    """Commit request submitted by a swarm worker."""

    cap_token: ScopedCapToken
    snapshot: SnapshotView
    ops: list[ASTBlockDeltaOp]
    stage_file: str | None = None
    lease_id: str | None = None
    is_shadow_refresh: bool = False


@dataclass
class MVCCCommitResult:
    """Structured result of an MVCC commit attempt."""

    ok: bool
    status: MVCCStatus
    commit_gen_id: int
    rebased: bool = False
    remint_count: int = 0
    reused_page_count: int = 0
    requires_boundary_pic: bool = False
    rebase_depth: int = 0
    needs_shadow_refresh: bool = False
    commit_latency_us: float = 0.0
    error_code: str = ""
    error_detail: str = ""
    latest_snapshot: SnapshotView | None = None
    colliding_blocks: list[dict[str, Any]] = field(default_factory=list)
    layer_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status.value,
            "commit_gen_id": int(self.commit_gen_id),
            "rebased": self.rebased,
            "remint_count": int(self.remint_count),
            "reused_page_count": int(self.reused_page_count),
            "requires_boundary_pic": self.requires_boundary_pic,
            "rebase_depth": int(self.rebase_depth),
            "needs_shadow_refresh": bool(self.needs_shadow_refresh),
            "commit_latency_us": round(self.commit_latency_us, 2),
            "error_code": self.error_code,
            "error_detail": self.error_detail,
            "latest_snapshot": self.latest_snapshot.to_dict() if self.latest_snapshot else None,
            "colliding_blocks": list(self.colliding_blocks),
            "layer_file": self.layer_file,
        }


class MVCCSwarmCoordinator:
    """Single-writer-serialized MVCC + RGA AST-block CRDT coordinator with lease GC & rebase watermark."""

    def __init__(
        self,
        *,
        swarm_id: str = "kvhawk-swarm-0",
        master_key: bytes | str | None = None,
        base_epoch: int = 1,
        key_epoch: int = 1,
        stage_dir: str | Path | None = None,
        max_rebase_depth: int = DEFAULT_MAX_REBASE_DEPTH,
    ) -> None:
        if int(max_rebase_depth) < 1:
            raise ValueError(f"max_rebase_depth must be >= 1, got {max_rebase_depth}")
        self.swarm_id = str(swarm_id)
        self.master_key = _normalize_key32(master_key if master_key is not None else os.urandom(32))
        self.base_epoch = int(base_epoch)
        self.key_epoch = int(key_epoch)
        self.max_rebase_depth = int(max_rebase_depth)
        self.stage_dir = Path(stage_dir).expanduser().resolve() if stage_dir is not None else None
        if self.stage_dir is not None:
            self.stage_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.global_gen_id: int = 0
        self.current_file_gen: dict[str, int] = {}
        self.file_rebase_depth: dict[str, int] = {}
        self.files: dict[str, RGABlockSequence] = {}
        self._commit_log: list[dict[str, Any]] = []
        self._active_leases: dict[str, dict[str, Any]] = {}

    def get_rebase_depth(self, file_path: str) -> int:
        """Return current chained RGA rebase depth for `file_path`."""
        norm = _normalize_prefix(file_path)
        with self._lock:
            return int(self.file_rebase_depth.get(norm, 0))

    def reset_rebase_depth(self, file_path: str) -> None:
        """Reset chained RGA rebase depth to 0 after a Shadow Minter full-file KV refresh."""
        norm = _normalize_prefix(file_path)
        with self._lock:
            self.file_rebase_depth[norm] = 0

    def issue_cap_token(
        self,
        agent_id: str,
        *,
        perm_mask: int = int(CapPerm.ALL),
        write_prefixes: list[str] | tuple[str, ...] = ("*",),
        ttl_seconds: float = 60.0,
        min_fenced_gen_id: int = 0,
    ) -> ScopedCapToken:
        return ScopedCapToken.issue(
            master_key=self.master_key,
            swarm_id=self.swarm_id,
            agent_id=agent_id,
            key_epoch=self.key_epoch,
            perm_mask=perm_mask,
            min_fenced_gen_id=min_fenced_gen_id,
            ttl_seconds=ttl_seconds,
            write_prefixes=write_prefixes,
        )

    def register_file_blocks(self, file_path: str, blocks: list[RGABlockNode]) -> None:
        norm = _normalize_prefix(file_path)
        with self._lock:
            self.files[norm] = RGABlockSequence(norm, blocks)
            self.current_file_gen.setdefault(norm, self.global_gen_id)

    def begin_snapshot(self) -> SnapshotView:
        with self._lock:
            return SnapshotView(
                base_epoch=self.base_epoch,
                read_gen_id=self.global_gen_id,
                file_gens=dict(self.current_file_gen),
            )

    def begin_stage_lease(
        self,
        agent_id: str,
        *,
        ttl_seconds: float = 5.0,
        payload_bytes: bytes = b"KVSTAGE",
    ) -> tuple[str, Path | None]:
        """Allocate a staged `.kvlayer` lease; if worker crashes (`S5`), `gc_orphaned_stages` reaps it."""
        lease_id = f"lease_{uuid.uuid4().hex[:10]}"
        exp_ns = int(time.time_ns() + ttl_seconds * 1e9)
        stage_path: Path | None = None
        if self.stage_dir is not None:
            safe_agent = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in agent_id)
            stage_path = self.stage_dir / f"stage_{safe_agent}_{lease_id}.kvlayer"
            stage_path.write_bytes(payload_bytes)
        with self._lock:
            self._active_leases[lease_id] = {
                "lease_id": lease_id,
                "agent_id": agent_id,
                "exp_unix_ns": exp_ns,
                "stage_path": str(stage_path) if stage_path else None,
            }
        return lease_id, stage_path

    def _cleanup_stage_file(self, stage_file: str | None) -> None:
        if not stage_file:
            return
        try:
            Path(stage_file).unlink(missing_ok=True)
        except OSError:
            pass

    def gc_orphaned_stages(
        self,
        *,
        now_ns: int | None = None,
        cap_token: ScopedCapToken | None = None,
    ) -> dict[str, Any]:
        """Reap expired writer leases and orphaned `stage_*.kvlayer` files (`S5`)."""
        if cap_token is not None:
            cap_token.verify(
                self.master_key,
                expected_swarm_id=self.swarm_id,
                expected_key_epoch=self.key_epoch,
                required_perm=int(CapPerm.GC),
                now_ns=now_ns,
            )
        cur_ns = time.time_ns() if now_ns is None else int(now_ns)
        reaped_leases: list[str] = []
        reaped_files: list[str] = []

        with self._lock:
            live_stage_paths: set[str] = set()
            for lid, meta in list(self._active_leases.items()):
                if cur_ns > int(meta["exp_unix_ns"]):
                    reaped_leases.append(lid)
                    sp = meta.get("stage_path")
                    if sp and Path(sp).exists():
                        self._cleanup_stage_file(sp)
                        reaped_files.append(Path(sp).name)
                    del self._active_leases[lid]
                else:
                    if meta.get("stage_path"):
                        live_stage_paths.add(str(Path(meta["stage_path"]).resolve()))

            if self.stage_dir is not None and self.stage_dir.exists():
                for p in sorted(self.stage_dir.glob("stage_*.kvlayer")):
                    if str(p.resolve()) not in live_stage_paths:
                        try:
                            p.unlink(missing_ok=True)
                            reaped_files.append(p.name)
                        except OSError:
                            pass

        return {
            "ok": True,
            "status": MVCCStatus.S5_WRITER_CRASH_OR_LEASE_EXP.value,
            "reaped_leases": reaped_leases,
            "reaped_files": reaped_files,
            "reaped_count": len(reaped_files),
        }

    def commit(self, req: MVCCCommitRequest, *, now_ns: int | None = None) -> MVCCCommitResult:
        """Execute MVCC + deterministic 3-way RGA CRDT commit."""
        t0 = time.perf_counter_ns()
        cur_ns = time.time_ns() if now_ns is None else int(now_ns)
        write_paths = [_normalize_prefix(op.file_path) for op in req.ops]

        # 1. Capability & MAC verification (S4)
        try:
            req.cap_token.verify(
                self.master_key,
                expected_swarm_id=self.swarm_id,
                expected_key_epoch=self.key_epoch,
                required_perm=int(CapPerm.WRITE_NS),
                write_paths=write_paths,
                fenced_gen_id=req.snapshot.read_gen_id,
                now_ns=cur_ns,
            )
        except CapTokenFaultError as exc:
            self._cleanup_stage_file(req.stage_file)
            return MVCCCommitResult(
                ok=False,
                status=MVCCStatus.S4_CAPABILITY_OR_MAC_FAULT,
                commit_gen_id=self.global_gen_id,
                commit_latency_us=(time.perf_counter_ns() - t0) / 1000.0,
                error_code=exc.reason,
                error_detail=str(exc),
            )

        with self._lock:
            # 2. Lease check (S5)
            stage_path = req.stage_file
            if req.lease_id is not None:
                lease = self._active_leases.get(req.lease_id)
                if lease is None or cur_ns > int(lease["exp_unix_ns"]):
                    if lease is not None:
                        self._cleanup_stage_file(lease.get("stage_path"))
                        del self._active_leases[req.lease_id]
                    self._cleanup_stage_file(stage_path)
                    return MVCCCommitResult(
                        ok=False,
                        status=MVCCStatus.S5_WRITER_CRASH_OR_LEASE_EXP,
                        commit_gen_id=self.global_gen_id,
                        commit_latency_us=(time.perf_counter_ns() - t0) / 1000.0,
                        error_code="LEASE_EXPIRED_OR_UNKNOWN",
                        error_detail=f"Writer lease {req.lease_id!r} expired or missing",
                    )
                if stage_path is None:
                    stage_path = lease.get("stage_path")

            if req.snapshot.base_epoch != self.base_epoch:
                self._cleanup_stage_file(stage_path)
                return MVCCCommitResult(
                    ok=False,
                    status=MVCCStatus.S3_STALE_OVERLAP_ABORT,
                    commit_gen_id=self.global_gen_id,
                    commit_latency_us=(time.perf_counter_ns() - t0) / 1000.0,
                    error_code="MVCC_EPOCH_MISMATCH",
                    error_detail=f"Snapshot base_epoch {req.snapshot.base_epoch} != {self.base_epoch}",
                    latest_snapshot=self.begin_snapshot(),
                )

            # Group incoming ops by normalized file_path
            touched_by_file: dict[str, set[str]] = {}
            ops_by_file: dict[str, list[ASTBlockDeltaOp]] = {}
            for op in req.ops:
                fp = _normalize_prefix(op.file_path)
                touched_by_file.setdefault(fp, set()).add(op.ast_block_id)
                ops_by_file.setdefault(fp, []).append(op)

            stale_files = [
                fp for fp in touched_by_file if self.current_file_gen.get(fp, 0) > req.snapshot.read_gen_id
            ]

            rebased = False
            requires_boundary_pic = False

            if stale_files:
                # Inspect intervening commits in (read_gen_id, global_gen_id]
                colliding_blocks: list[dict[str, Any]] = []
                intervening_sig_changed = False

                for fp in stale_files:
                    incoming_blocks = touched_by_file[fp]
                    for entry in self._commit_log:
                        if entry["gen_id"] <= req.snapshot.read_gen_id:
                            continue
                        if fp not in entry["touched_by_file"]:
                            continue
                        if entry["sig_changed_files"].get(fp, False):
                            intervening_sig_changed = True
                        overlap = incoming_blocks & entry["touched_by_file"][fp]
                        for bid in sorted(overlap):
                            node = self.files[fp].get_node(bid) if fp in self.files else None
                            inc_op = next((o for o in ops_by_file[fp] if o.ast_block_id == bid), None)
                            colliding_blocks.append(
                                {
                                    "file_path": fp,
                                    "ast_block_id": bid,
                                    "committed_gen_id": entry["gen_id"],
                                    "committed_agent_id": entry["agent_id"],
                                    "committed_content_hash64": node.content_hash64 if node else 0,
                                    "incoming_content_hash64": inc_op.content_hash64 if inc_op else 0,
                                }
                            )

                if colliding_blocks:
                    # S3: STALE_OVERLAP_ABORT
                    if req.lease_id and req.lease_id in self._active_leases:
                        del self._active_leases[req.lease_id]
                    self._cleanup_stage_file(stage_path)
                    return MVCCCommitResult(
                        ok=False,
                        status=MVCCStatus.S3_STALE_OVERLAP_ABORT,
                        commit_gen_id=self.global_gen_id,
                        rebased=False,
                        remint_count=0,
                        reused_page_count=0,
                        commit_latency_us=(time.perf_counter_ns() - t0) / 1000.0,
                        error_code="MVCC_AST_CONFLICT",
                        error_detail=f"Overlapping AST block edit(s) on {len(colliding_blocks)} block(s)",
                        latest_snapshot=self.begin_snapshot(),
                        colliding_blocks=colliding_blocks,
                    )

                # S2: STALE_DISJOINT_REBASE (deterministic 3-way RGA merge, 0 re-mints)
                rebased = True
                if intervening_sig_changed:
                    requires_boundary_pic = True

            # Commit S1 or S2 atomically
            new_gen = self.global_gen_id + 1
            sig_changed_files: dict[str, bool] = {}
            reused_pages = 0

            stale_set = set(stale_files)
            max_depth_this_commit = 0
            for fp, file_ops in ops_by_file.items():
                seq = self.files.get(fp)
                if seq is None:
                    seq = RGABlockSequence(fp)
                    self.files[fp] = seq
                # Existing untouched Pre-RoPE pages in this file are reused with 0 re-mints
                reused_pages += len(seq.active_blocks())
                file_sig_changed = False
                for op in file_ops:
                    if seq.apply_op(op, new_gen):
                        file_sig_changed = True
                sig_changed_files[fp] = file_sig_changed
                if file_sig_changed:
                    requires_boundary_pic = True
                self.current_file_gen[fp] = new_gen
                if req.is_shadow_refresh:
                    self.file_rebase_depth[fp] = 0
                elif fp in stale_set:
                    self.file_rebase_depth[fp] = self.file_rebase_depth.get(fp, 0) + 1
                else:
                    self.file_rebase_depth.setdefault(fp, 0)
                if self.file_rebase_depth[fp] > max_depth_this_commit:
                    max_depth_this_commit = self.file_rebase_depth[fp]

            needs_shadow_refresh = bool(max_depth_this_commit >= self.max_rebase_depth)
            self.global_gen_id = new_gen
            self._commit_log.append(
                {
                    "gen_id": new_gen,
                    "agent_id": req.cap_token.agent_id,
                    "touched_by_file": {fp: set(bs) for fp, bs in touched_by_file.items()},
                    "sig_changed_files": sig_changed_files,
                    "rebase_depth": max_depth_this_commit,
                    "needs_shadow_refresh": needs_shadow_refresh,
                }
            )

            promoted_layer: str | None = None
            if req.lease_id and req.lease_id in self._active_leases:
                del self._active_leases[req.lease_id]
            if stage_path and Path(stage_path).exists() and self.stage_dir is not None:
                dest = self.stage_dir / f"gen_{new_gen:06d}_{req.cap_token.agent_id}.kvlayer"
                os.replace(stage_path, dest)
                promoted_layer = str(dest)

            return MVCCCommitResult(
                ok=True,
                status=MVCCStatus.S2_STALE_DISJOINT_REBASE if rebased else MVCCStatus.S1_CLEAN_COMMIT,
                commit_gen_id=new_gen,
                rebased=rebased,
                remint_count=0,
                reused_page_count=reused_pages,
                requires_boundary_pic=requires_boundary_pic,
                rebase_depth=max_depth_this_commit,
                needs_shadow_refresh=needs_shadow_refresh,
                commit_latency_us=(time.perf_counter_ns() - t0) / 1000.0,
                layer_file=promoted_layer,
            )


# ---------------------------------------------------------------------------
# 3. Exact 354.0 KiB (362,496 B) Layer-8 Latent-Hop Payload & Centroid Index
# ---------------------------------------------------------------------------
@dataclass
class L8HopPayload:
    """Exact 354.0 KiB (362,496 B) Layer-8 Zero-Token Latent-Hop Routing Payload.

    Wire layout:
      - Header (2,048 B):
          * magic = b"L8HP" (4 B)
          * version = 1 (2 B), src_layer_idx = 8 (2 B), n_anchors = 64 (2 B), d_canonical = 2816 (2 B)
          * dtype_code (1 B: 0=fp16, 1=bf16_u16), flags (1 B), reserved (2 B)
          * src_model_id (64 B UTF-8 zero-padded)
          * procrustes_adapter_hash (32 B raw SHA-256)
          * anchor_weights (64 x float32 = 256 B)
          * path_prefix_bloom (1,024 B)
          * reserved padding (656 B)
      - Payload (360,448 B):
          * 64 x 2816 L2-normalized float16 (or bf16 uint16) anchors
      - Total: 2,048 + 360,448 = 362,496 B == 354.0 KiB.
    """

    src_model_id: str
    anchors: np.ndarray  # shape (64, 2816), float16 (or float32 normalized on serialize)
    anchor_weights: np.ndarray  # shape (64,), float32
    path_prefix_bloom: bytes = field(default_factory=lambda: bytes(L8_BLOOM_BYTES))
    procrustes_adapter_hash: bytes = field(default_factory=lambda: bytes(32))
    src_layer_idx: int = L8_SRC_LAYER_IDX
    dtype_code: int = 0  # 0 = float16, 1 = bf16_u16
    flags: int = 0

    def __post_init__(self) -> None:
        arr = np.asarray(self.anchors)
        if arr.shape != (L8_N_ANCHORS, L8_D_CANONICAL):
            raise ValueError(f"anchors must have shape ({L8_N_ANCHORS}, {L8_D_CANONICAL}), got {arr.shape}")
        if self.dtype_code == 0:
            arr_f32 = arr.astype(np.float32, copy=False)
            norms = np.linalg.norm(arr_f32, axis=-1, keepdims=True)
            norms = np.where(norms > 1e-8, norms, 1.0)
            self.anchors = (arr_f32 / norms).astype(np.float16)
        else:
            self.anchors = np.ascontiguousarray(arr, dtype=np.uint16)

        w = np.asarray(self.anchor_weights, dtype=np.float32)
        if w.shape != (L8_N_ANCHORS,):
            raise ValueError(f"anchor_weights must have shape ({L8_N_ANCHORS},), got {w.shape}")
        w_sum = float(np.sum(np.abs(w)))
        self.anchor_weights = (w / w_sum).astype(np.float32) if w_sum > 1e-8 else np.full(
            (L8_N_ANCHORS,), 1.0 / L8_N_ANCHORS, dtype=np.float32
        )

        if len(self.path_prefix_bloom) != L8_BLOOM_BYTES:
            raise ValueError(f"path_prefix_bloom must be {L8_BLOOM_BYTES} B, got {len(self.path_prefix_bloom)}")
        if len(self.procrustes_adapter_hash) != 32:
            raise ValueError(
                f"procrustes_adapter_hash must be 32 B, got {len(self.procrustes_adapter_hash)}"
            )

    def to_bytes(self) -> bytes:
        model_b = self.src_model_id.encode("utf-8")[:64].ljust(64, b"\x00")
        fixed = _L8_HEADER_FIXED_STRUCT.pack(
            L8_MAGIC,
            L8_VERSION,
            int(self.src_layer_idx),
            L8_N_ANCHORS,
            L8_D_CANONICAL,
            int(self.dtype_code),
            int(self.flags),
            0,
            model_b,
            self.procrustes_adapter_hash,
        )
        weights_b = np.ascontiguousarray(self.anchor_weights, dtype="<f4").tobytes()
        header = fixed + weights_b + self.path_prefix_bloom + bytes(_L8_HEADER_PAD)
        assert len(header) == L8_HEADER_BYTES
        if self.dtype_code == 0:
            payload = np.ascontiguousarray(self.anchors, dtype="<f2").tobytes()
        else:
            payload = np.ascontiguousarray(self.anchors, dtype="<u2").tobytes()
        assert len(payload) == L8_PAYLOAD_BYTES
        out = header + payload
        assert len(out) == L8_TOTAL_BYTES
        return out

    @classmethod
    def from_bytes(cls, data: bytes) -> "L8HopPayload":
        if len(data) != L8_TOTAL_BYTES:
            raise ValueError(f"L8HopPayload must be exactly {L8_TOTAL_BYTES} B (354.0 KiB), got {len(data)} B")
        (
            magic,
            version,
            src_layer_idx,
            n_anchors,
            d_canonical,
            dtype_code,
            flags,
            _reserved,
            model_b,
            adapter_hash,
        ) = _L8_HEADER_FIXED_STRUCT.unpack_from(data, 0)
        if magic != L8_MAGIC or version != L8_VERSION:
            raise ValueError(f"Invalid L8HopPayload magic/version: {magic!r} v{version}")
        if n_anchors != L8_N_ANCHORS or d_canonical != L8_D_CANONICAL:
            raise ValueError(f"Unexpected L8HopPayload shape ({n_anchors}, {d_canonical})")
        off = _L8_HEADER_FIXED_STRUCT.size
        weights = np.frombuffer(data, dtype="<f4", count=L8_N_ANCHORS, offset=off).copy()
        off += _L8_WEIGHTS_BYTES
        bloom = data[off : off + L8_BLOOM_BYTES]
        if dtype_code == 0:
            anchors = np.frombuffer(
                data, dtype="<f2", count=L8_N_ANCHORS * L8_D_CANONICAL, offset=L8_HEADER_BYTES
            ).reshape(L8_N_ANCHORS, L8_D_CANONICAL).copy()
        else:
            anchors = np.frombuffer(
                data, dtype="<u2", count=L8_N_ANCHORS * L8_D_CANONICAL, offset=L8_HEADER_BYTES
            ).reshape(L8_N_ANCHORS, L8_D_CANONICAL).copy()
        return cls(
            src_model_id=model_b.rstrip(b"\x00").decode("utf-8", errors="replace"),
            anchors=anchors,
            anchor_weights=weights,
            path_prefix_bloom=bloom,
            procrustes_adapter_hash=adapter_hash,
            src_layer_idx=int(src_layer_idx),
            dtype_code=int(dtype_code),
            flags=int(flags),
        )

    def anchors_f32(self) -> np.ndarray:
        if self.dtype_code == 0:
            return self.anchors.astype(np.float32, copy=False)
        # bf16 raw uint16 -> float32 via left shift 16
        u32 = self.anchors.astype(np.uint32) << 16
        return u32.view(np.float32)


class L8BlockCentroidIndex:
    """2-sub-centroid-per-block Layer-8 routing index with weighted MaxSim scoring."""

    def __init__(
        self,
        centroids: np.ndarray,  # shape (N_blocks, 2, 2816)
        block_ids: list[int] | None = None,
        block_paths: list[str] | None = None,
    ) -> None:
        arr = np.asarray(centroids, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] != 2 or arr.shape[2] != L8_D_CANONICAL:
            raise ValueError(f"centroids must have shape (N, 2, {L8_D_CANONICAL}), got {arr.shape}")
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        self.centroids_f32 = np.ascontiguousarray(arr / norms, dtype=np.float32)
        self.n_blocks = int(self.centroids_f32.shape[0])
        self.n_centroids = self.n_blocks * 2
        self._flat_T = np.ascontiguousarray(self.centroids_f32.reshape(self.n_centroids, L8_D_CANONICAL).T)
        self.block_ids = (
            np.asarray(block_ids, dtype=np.int64)
            if block_ids is not None
            else np.arange(self.n_blocks, dtype=np.int64)
        )
        self.block_paths = list(block_paths) if block_paths is not None else [f"block_{i}" for i in range(self.n_blocks)]
        # Pre-index unique ancestor tokens -> block indices for O(|unique_prefixes|) Bloom filtering
        self._prefix_to_blocks: dict[str, list[int]] = {}
        for i, bp in enumerate(self.block_paths):
            for anc in _path_ancestors(bp):
                if anc == "*":
                    continue
                self._prefix_to_blocks.setdefault(anc, []).append(i)
        self._dir_prefixes: list[str] = [p for p in self._prefix_to_blocks if p.endswith("/")]

    def score_maxsim(
        self,
        payload: L8HopPayload,
        *,
        top_k: int = 8,
        use_bloom_filter: bool = False,
        top_anchors: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute weighted MaxSim over `(N_blocks, 2, 2816)` centroids.

        Returns `(top_block_ids, top_scores, latency_ms)`.
        """
        t0 = time.perf_counter_ns()
        q = payload.anchors_f32()
        w = payload.anchor_weights

        if top_anchors is not None and 0 < top_anchors < L8_N_ANCHORS:
            a_idx = np.argpartition(w, -top_anchors)[-top_anchors:]
            q = np.ascontiguousarray(q[a_idx])
            w = w[a_idx]

        cand_idx: np.ndarray | None = None
        if use_bloom_filter and any(payload.path_prefix_bloom):
            matched: set[int] = set()
            for pref in self._dir_prefixes:
                if bloom_contains_token(payload.path_prefix_bloom, pref):
                    matched.update(self._prefix_to_blocks[pref])
            if not matched:
                for pref, idxs in self._prefix_to_blocks.items():
                    if bloom_contains_token(payload.path_prefix_bloom, pref):
                        matched.update(idxs)
            if matched and len(matched) < self.n_blocks:
                cand_idx = np.fromiter(sorted(matched), dtype=np.int64, count=len(matched))

        if cand_idx is not None:
            sub = self.centroids_f32[cand_idx].reshape(len(cand_idx) * 2, L8_D_CANONICAL)
            sim = q @ sub.T  # (A, 2 * N_cand)
            sim = sim.reshape(q.shape[0], len(cand_idx), 2).max(axis=2)  # (A, N_cand)
            scores = w @ sim  # (N_cand,)
            k = min(int(top_k), len(cand_idx))
            if k <= 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), (time.perf_counter_ns() - t0) / 1e6
            top_local = np.argpartition(scores, -k)[-k:]
            top_local = top_local[np.argsort(scores[top_local])[::-1]]
            out_ids = self.block_ids[cand_idx[top_local]]
            out_scores = scores[top_local].astype(np.float32)
        else:
            sim = q @ self._flat_T  # (A, 2 * N_blocks)
            sim = sim.reshape(q.shape[0], self.n_blocks, 2).max(axis=2)  # (A, N_blocks)
            scores = w @ sim  # (N_blocks,)
            k = min(int(top_k), self.n_blocks)
            if k <= 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), (time.perf_counter_ns() - t0) / 1e6
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            out_ids = self.block_ids[top_idx]
            out_scores = scores[top_idx].astype(np.float32)

        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return out_ids, out_scores, latency_ms


class L8Int8CentroidIndex:
    """Int8-quantized 2-sub-centroid-per-block Layer-8 routing index with sub-millisecond CPU MaxSim.

    Stores L2-normalized block sub-centroids in symmetric per-centroid `int8` (`scale = max(|c|) / 127.0`),
    cutting centroid memory by ~4x vs FP32 (and ~44x vs `d=2816` FP32 when paired with a `d=256`
    contrastive projection). Uses a 2-stage coarse-to-fine CPU path by default (`shortlist_k=64`):
      1. Coarse Stage: single-pass weighted query-mean dot product against all `N_blocks` block-mean
         centroids (`(1, D) @ (D, N_blocks)`) to shortlist the top `shortlist_k` candidate blocks.
      2. Exact Int8 MaxSim Stage: dequantizes only the `2 * shortlist_k` Int8 sub-centroids into L1/L2
         cache and computes exact weighted ColBERT MaxSim across all `A` query anchors.

    Set `shortlist_k=None` to run exact full-index Int8-dequantized MaxSim across all blocks.
    Zero-PyTorch pure NumPy.
    """

    def __init__(
        self,
        centroids: np.ndarray,  # shape (N_blocks, 2, D)
        block_ids: list[int] | np.ndarray | None = None,
        block_paths: list[str] | None = None,
    ) -> None:
        arr = np.asarray(centroids, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] != 2 or arr.shape[2] <= 0:
            raise ValueError(f"centroids must have shape (N, 2, D) with D > 0, got {arr.shape}")
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        unit = arr / norms  # (N, 2, D)

        self.n_blocks = int(unit.shape[0])
        self.dim = int(unit.shape[2])
        self.n_centroids = self.n_blocks * 2

        # Symmetric per-centroid Int8 quantization
        scales = np.max(np.abs(unit), axis=-1, keepdims=True) / 127.0
        scales = np.where(scales > 1e-8, scales, 1.0).astype(np.float32)
        self.centroids_i8 = np.ascontiguousarray(np.clip(np.round(unit / scales), -127, 127), dtype=np.int8)
        self.scales = np.ascontiguousarray(scales, dtype=np.float32)  # (N, 2, 1)

        # L2-normalized coarse per-block mean centroids for O(1)-GEMV Stage-1 shortlisting
        blk_mean = (self.centroids_i8.astype(np.float32) * self.scales).mean(axis=1)  # (N, D)
        blk_norms = np.linalg.norm(blk_mean, axis=-1, keepdims=True)
        blk_norms = np.where(blk_norms > 1e-8, blk_norms, 1.0)
        self._coarse_T = np.ascontiguousarray((blk_mean / blk_norms).T, dtype=np.float32)  # (D, N)

        self.block_ids = (
            np.asarray(block_ids, dtype=np.int64)
            if block_ids is not None
            else np.arange(self.n_blocks, dtype=np.int64)
        )
        self.block_paths = list(block_paths) if block_paths is not None else [f"block_{i}" for i in range(self.n_blocks)]
        self._prefix_to_blocks: dict[str, list[int]] = {}
        for i, bp in enumerate(self.block_paths):
            for anc in _path_ancestors(bp):
                if anc == "*":
                    continue
                self._prefix_to_blocks.setdefault(anc, []).append(i)
        self._dir_prefixes: list[str] = [p for p in self._prefix_to_blocks if p.endswith("/")]

    @property
    def int8_nbytes(self) -> int:
        """Exact byte footprint of the Int8 centroid payload + per-centroid FP32 scales."""
        return int(self.centroids_i8.nbytes + self.scales.nbytes)

    def score_maxsim(
        self,
        query: L8HopPayload | np.ndarray,
        *,
        anchor_weights: np.ndarray | None = None,
        top_k: int = 8,
        shortlist_k: int | None = DEFAULT_INT8_SHORTLIST_K,
        use_bloom_filter: bool = False,
        path_prefix_bloom: bytes | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute Int8-quantized weighted MaxSim returning `(top_block_ids, top_scores, latency_ms)`."""
        return score_l8_maxsim_int8(
            query,
            self,
            anchor_weights=anchor_weights,
            top_k=top_k,
            shortlist_k=shortlist_k,
            use_bloom_filter=use_bloom_filter,
            path_prefix_bloom=path_prefix_bloom,
        )


def score_l8_maxsim_int8(
    query: L8HopPayload | np.ndarray,
    index: L8Int8CentroidIndex,
    *,
    anchor_weights: np.ndarray | None = None,
    top_k: int = 8,
    shortlist_k: int | None = DEFAULT_INT8_SHORTLIST_K,
    use_bloom_filter: bool = False,
    path_prefix_bloom: bytes | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sub-millisecond Int8-quantized CPU MaxSim over `L8Int8CentroidIndex`.

    Accepts either an `L8HopPayload` (when `index.dim == L8_D_CANONICAL`) or a `(A, D)` float32/float16
    anchor array (e.g. `D=256` from the v0.9.0 contrastive L-8 projector).
    Returns `(top_block_ids, top_scores, latency_ms)`.
    """
    t0 = time.perf_counter_ns()
    if isinstance(query, L8HopPayload):
        q = query.anchors_f32()
        w = query.anchor_weights if anchor_weights is None else np.asarray(anchor_weights, dtype=np.float32)
        bloom = query.path_prefix_bloom if path_prefix_bloom is None else path_prefix_bloom
    else:
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != index.dim:
            raise ValueError(f"query must have shape (A, {index.dim}), got {q.shape}")
        if anchor_weights is None:
            w = np.full((q.shape[0],), 1.0 / max(1, q.shape[0]), dtype=np.float32)
        else:
            w = np.asarray(anchor_weights, dtype=np.float32)
            if w.shape != (q.shape[0],):
                raise ValueError(f"anchor_weights must have shape ({q.shape[0]},), got {w.shape}")
        bloom = path_prefix_bloom

    if q.shape[1] != index.dim:
        raise ValueError(f"Query dim {q.shape[1]} != index.dim {index.dim}")

    if index.n_blocks == 0 or top_k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), (time.perf_counter_ns() - t0) / 1e6

    # Optional Bloom pre-filter
    cand_idx: np.ndarray | None = None
    if use_bloom_filter and bloom is not None and any(bloom):
        matched: set[int] = set()
        for pref in index._dir_prefixes:
            if bloom_contains_token(bloom, pref):
                matched.update(index._prefix_to_blocks[pref])
        if not matched:
            for pref, idxs in index._prefix_to_blocks.items():
                if bloom_contains_token(bloom, pref):
                    matched.update(idxs)
        if matched and len(matched) < index.n_blocks:
            cand_idx = np.fromiter(sorted(matched), dtype=np.int64, count=len(matched))

    # Stage 1: Coarse shortlist when index size exceeds shortlist_k
    if shortlist_k is not None and shortlist_k > 0:
        m = max(int(top_k), int(shortlist_k))
        if cand_idx is None:
            if m < index.n_blocks:
                q_mean = w @ q  # (D,)
                coarse = q_mean @ index._coarse_T  # (N_blocks,)
                cand_idx = np.argpartition(coarse, -m)[-m:]
        elif m < len(cand_idx):
            q_mean = w @ q
            coarse = q_mean @ index._coarse_T[:, cand_idx]
            local_top = np.argpartition(coarse, -m)[-m:]
            cand_idx = cand_idx[local_top]

    # Stage 2: Exact Int8-dequantized weighted MaxSim over candidate blocks
    if cand_idx is not None:
        n_c = len(cand_idx)
        sub_f32 = (index.centroids_i8[cand_idx].astype(np.float32) * index.scales[cand_idx]).reshape(n_c * 2, index.dim)
        sim = q @ sub_f32.T  # (A, 2 * n_c)
        sim_max = np.maximum(sim[:, 0::2], sim[:, 1::2])  # (A, n_c)
        scores = w @ sim_max  # (n_c,)
        k = min(int(top_k), n_c)
        top_local = np.argpartition(scores, -k)[-k:]
        top_local = top_local[np.argsort(scores[top_local])[::-1]]
        out_ids = index.block_ids[cand_idx[top_local]]
        out_scores = scores[top_local].astype(np.float32)
    else:
        full_f32 = (index.centroids_i8.astype(np.float32) * index.scales).reshape(index.n_centroids, index.dim)
        sim = q @ full_f32.T  # (A, 2 * N_blocks)
        sim_max = np.maximum(sim[:, 0::2], sim[:, 1::2])  # (A, N_blocks)
        scores = w @ sim_max  # (N_blocks,)
        k = min(int(top_k), index.n_blocks)
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        out_ids = index.block_ids[top_idx]
        out_scores = scores[top_idx].astype(np.float32)

    latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return out_ids, out_scores, latency_ms


# ---------------------------------------------------------------------------
# 4. Binary 4-Frame Transport (`KVPacketEnvelopeV2`, `SwarmTransport`, `RDMARendezvousDesc`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RDMARendezvousDesc:
    """Parked RDMA/UCX/NCCL transport rendezvous descriptor stub (type-only in v0.8.4)."""

    transport: str = "parked_rdma"
    rkey: int = 0
    remote_addr: int = 0
    length_bytes: int = 0
    gid: str = ""
    qp_num: int = 0


@dataclass
class KVPacketEnvelopeV2:
    """4-part binary swarm transport envelope.

    Frames:
      0: Header + serialized `ScopedCapToken`
      1: MVCC Manifest JSON bytes
      2: `354.0 KiB` (`362,496 B`) `L8HopPayload` bytes (or empty `b""`)
      3: Inline 3-bit KV delta bytes (or empty `b""`)
    """

    cap_token: ScopedCapToken
    mvcc_manifest: dict[str, Any]
    l8_hop_bytes: bytes = b""
    inline_kv_delta: bytes = b""
    rdma_desc: RDMARendezvousDesc | None = None

    def to_frames(self) -> tuple[bytes, bytes, bytes, bytes]:
        cap_b = self.cap_token.to_bytes()
        flags = 1 if self.rdma_desc is not None else 0
        f0 = _ENV_MAGIC + struct.pack("<BHI", flags, 0, len(cap_b)) + cap_b
        f1 = json.dumps(self.mvcc_manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        f2 = bytes(self.l8_hop_bytes)
        if f2 and len(f2) != L8_TOTAL_BYTES:
            raise ValueError(f"Frame 2 l8_hop_bytes must be empty or {L8_TOTAL_BYTES} B, got {len(f2)} B")
        f3 = bytes(self.inline_kv_delta)
        return (f0, f1, f2, f3)

    @classmethod
    def from_frames(cls, frames: list[bytes] | tuple[bytes, ...]) -> "KVPacketEnvelopeV2":
        if len(frames) != 4:
            raise ValueError(f"KVPacketEnvelopeV2 requires exactly 4 frames, got {len(frames)}")
        f0, f1, f2, f3 = frames
        if len(f0) < 11 or f0[:4] != _ENV_MAGIC:
            raise ValueError("Invalid KVPacketEnvelopeV2 Frame 0 magic")
        _flags, _res, cap_len = struct.unpack_from("<BHI", f0, 4)
        cap_b = f0[11 : 11 + cap_len]
        cap = ScopedCapToken.from_bytes(cap_b)
        manifest = json.loads(f1.decode("utf-8")) if f1 else {}
        if f2 and len(f2) != L8_TOTAL_BYTES:
            raise ValueError(f"Frame 2 l8_hop_bytes length mismatch: {len(f2)}")
        return cls(cap_token=cap, mvcc_manifest=manifest, l8_hop_bytes=bytes(f2), inline_kv_delta=bytes(f3))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Peer closed connection mid-frame")
        buf.extend(chunk)
    return bytes(buf)


def encode_tcp_frames(frames: tuple[bytes, bytes, bytes, bytes]) -> bytes:
    lens = struct.pack("<4sIIIII", _TCP_FRAME_MAGIC, 4, len(frames[0]), len(frames[1]), len(frames[2]), len(frames[3]))
    return lens + frames[0] + frames[1] + frames[2] + frames[3]


def recv_tcp_frames(sock: socket.socket) -> tuple[bytes, bytes, bytes, bytes]:
    hdr = _recv_exact(sock, 24)
    magic, n_frames, l0, l1, l2, l3 = struct.unpack("<4sIIIII", hdr)
    if magic != _TCP_FRAME_MAGIC or n_frames != 4:
        raise ValueError(f"Invalid TCP 4-frame header: magic={magic!r}, n_frames={n_frames}")
    return (
        _recv_exact(sock, l0),
        _recv_exact(sock, l1),
        _recv_exact(sock, l2),
        _recv_exact(sock, l3),
    )


class _ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class SwarmTransportServer:
    """4-frame binary transport server (ZeroMQ if requested & installed, else framed TCP)."""

    def __init__(
        self,
        handler: Callable[[KVPacketEnvelopeV2], dict[str, Any]],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        backend: str = "auto",
    ) -> None:
        self._handler = handler
        self.host = host
        self._requested_port = int(port)
        self.backend = "zmq" if (backend == "zmq" or (backend == "auto" and _zmq_mod is not None)) else "tcp"
        if self.backend == "zmq" and _zmq_mod is None:
            self.backend = "tcp"
        self._server: _ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self.bound_port: int = 0
        self._zmq_ctx: Any = None
        self._zmq_sock: Any = None

    @property
    def endpoint(self) -> str:
        return f"tcp://{self.host}:{self.bound_port}"

    def start(self) -> str:
        if self.backend == "zmq":
            self._zmq_ctx = _zmq_mod.Context()
            self._zmq_sock = self._zmq_ctx.socket(_zmq_mod.REP)
            if self._requested_port == 0:
                self.bound_port = int(self._zmq_sock.bind_to_random_port(f"tcp://{self.host}"))
            else:
                self._zmq_sock.bind(f"tcp://{self.host}:{self._requested_port}")
                self.bound_port = self._requested_port
            self._thread = threading.Thread(target=self._serve_zmq, daemon=True)
            self._thread.start()
            return self.endpoint

        outer = self

        class _ReqHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    frames = recv_tcp_frames(self.request)
                    env = KVPacketEnvelopeV2.from_frames(frames)
                    resp = outer._handler(env)
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                resp_b = json.dumps(resp, sort_keys=True, separators=(",", ":")).encode("utf-8")
                self.request.sendall(struct.pack("<I", len(resp_b)) + resp_b)

        self._server = _ThreadingTCPServer((self.host, self._requested_port), _ReqHandler)
        self.bound_port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.endpoint

    def _serve_zmq(self) -> None:
        poller = _zmq_mod.Poller()
        poller.register(self._zmq_sock, _zmq_mod.POLLIN)
        while not self._stop_evt.is_set():
            events = dict(poller.poll(timeout=50))
            if self._zmq_sock in events:
                try:
                    frames = self._zmq_sock.recv_multipart()
                    env = KVPacketEnvelopeV2.from_frames(frames)
                    resp = self._handler(env)
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                self._zmq_sock.send_json(resp)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._zmq_sock is not None:
            self._zmq_sock.close(linger=0)
            self._zmq_sock = None
        if self._zmq_ctx is not None:
            self._zmq_ctx.term()
            self._zmq_ctx = None


class SwarmTransportClient:
    """4-frame binary transport client matching `SwarmTransportServer`."""

    def __init__(self, endpoint: str, *, backend: str = "auto", timeout_s: float = 10.0) -> None:
        self.endpoint = str(endpoint)
        self.timeout_s = float(timeout_s)
        self.backend = "zmq" if (backend == "zmq" or (backend == "auto" and _zmq_mod is not None)) else "tcp"
        if self.backend == "zmq" and _zmq_mod is None:
            self.backend = "tcp"

    def send_envelope(self, envelope: KVPacketEnvelopeV2) -> dict[str, Any]:
        frames = envelope.to_frames()
        if self.backend == "zmq":
            ctx = _zmq_mod.Context.instance()
            sock = ctx.socket(_zmq_mod.REQ)
            sock.setsockopt(_zmq_mod.RCVTIMEO, int(self.timeout_s * 1000))
            sock.setsockopt(_zmq_mod.SNDTIMEO, int(self.timeout_s * 1000))
            try:
                sock.connect(self.endpoint)
                sock.send_multipart(list(frames))
                return dict(sock.recv_json())
            finally:
                sock.close(linger=0)

        # Framed TCP
        addr = self.endpoint.removeprefix("tcp://")
        host, port_s = addr.rsplit(":", 1)
        payload = encode_tcp_frames(frames)
        with socket.create_connection((host, int(port_s)), timeout=self.timeout_s) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(payload)
            resp_len = struct.unpack("<I", _recv_exact(sock, 4))[0]
            resp_b = _recv_exact(sock, resp_len)
            return dict(json.loads(resp_b.decode("utf-8")))


# ---------------------------------------------------------------------------
# 5. Cloud CLI Shadow Minter Bridge (`ShadowMinterBridge`)
# ---------------------------------------------------------------------------
def _deterministic_cpu_l8_anchors(text: str) -> np.ndarray:
    """Zero-PyTorch deterministic projection of diff text into `(64, 2816)` unit anchors."""
    seed = hash64(text) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    anchors = rng.standard_normal((L8_N_ANCHORS, L8_D_CANONICAL), dtype=np.float32)
    norms = np.linalg.norm(anchors, axis=-1, keepdims=True)
    return (anchors / np.where(norms > 1e-8, norms, 1.0)).astype(np.float16)


class ShadowMinterBridge:
    """Validates headless `agy` CLI JSON outputs (`S7` guard) and compiles signed `.kvlayer` + `354 KiB` L-8 packets."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        src_model_id: str = "cloud-shadow-minter/v0.8.4",
        l8_encoder: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.src_model_id = str(src_model_id)
        self._l8_encoder = l8_encoder

    @staticmethod
    def validate_cli_response(cli_response: dict[str, Any]) -> None:
        """Enforce `exit_code == 0` AND `len(denied_actions) == 0`; else raise `S7:CLOUD_CLI_SUBAGENT_FAULT`."""
        if not isinstance(cli_response, dict):
            raise CloudCLISubagentFaultError("Cloud CLI response must be a JSON dict", exit_code=-1)
        exit_code = int(cli_response.get("exit_code", -1))
        denied = cli_response.get("denied_actions")
        if not isinstance(denied, list):
            raise CloudCLISubagentFaultError(
                "Cloud CLI response missing list field 'denied_actions'",
                exit_code=exit_code,
            )
        if exit_code != 0 or len(denied) > 0:
            raise CloudCLISubagentFaultError(
                f"Cloud CLI subagent fault (exit_code={exit_code}, denied_actions={denied!r})",
                exit_code=exit_code,
                denied_actions=[str(x) for x in denied],
            )

    def compile_diff_to_packet(
        self,
        cli_response: dict[str, Any],
        *,
        cap_token: ScopedCapToken,
        snapshot: SnapshotView,
        coordinator: MVCCSwarmCoordinator | None = None,
        inline_kv_delta: bytes = b"",
    ) -> dict[str, Any]:
        """Validate cloud CLI response, compile signed `.kvlayer` + `354.0 KiB` L-8 hop + 4-frame envelope."""
        t0 = time.perf_counter_ns()
        self.validate_cli_response(cli_response)

        raw_edits = cli_response.get("edits") or []
        if not isinstance(raw_edits, list) or not raw_edits:
            # Allow a single `diff_text` + `file_path` fallback
            diff_text = str(cli_response.get("diff_text", "")).strip()
            file_path = str(cli_response.get("file_path", "")).strip()
            if diff_text and file_path:
                raw_edits = [
                    {
                        "op_type": "REPLACE",
                        "file_path": file_path,
                        "ast_block_id": str(cli_response.get("ast_block_id", "b_shadow_0")),
                        "source_text": diff_text,
                        "sig_text": str(cli_response.get("sig_text", "")),
                    }
                ]
            else:
                raise CloudCLISubagentFaultError(
                    "Cloud CLI response contains neither 'edits' nor ('file_path', 'diff_text')",
                    exit_code=0,
                )

        ops: list[ASTBlockDeltaOp] = []
        redacted_total = 0
        combined_text_parts: list[str] = []
        touched_paths: list[str] = []

        for idx, ed in enumerate(raw_edits):
            fp = _normalize_prefix(str(ed["file_path"]))
            bid = str(ed["ast_block_id"])
            clean_src, n_red = redact_secrets(str(ed.get("source_text", "")))
            redacted_total += int(n_red)
            sig_src = str(ed.get("sig_text") or (clean_src.splitlines()[0] if clean_src else bid))
            page_id = str(ed.get("pre_rope_page_id") or f"shadow_page_{hash64(fp + ':' + bid + ':' + clean_src):016x}")
            tok_count = int(ed.get("token_count") or max(16, len(clean_src.split()) * 2))
            ops.append(
                ASTBlockDeltaOp(
                    op_type=str(ed.get("op_type", "REPLACE")),
                    file_path=fp,
                    ast_block_id=bid,
                    anchor_block_id=ed.get("anchor_block_id"),
                    lamport_ts=int(ed.get("lamport_ts", snapshot.read_gen_id + 1 + idx)),
                    agent_id=cap_token.agent_id,
                    content_hash64=hash64(clean_src),
                    sig_hash64=hash64(sig_src),
                    pre_rope_page_id=page_id,
                    token_count=tok_count,
                    source_text=clean_src,
                )
            )
            combined_text_parts.append(f"{fp}::{bid}\n{clean_src}")
            touched_paths.append(fp)

        combined_text = "\n\n".join(combined_text_parts)
        anchors = self._l8_encoder(combined_text) if self._l8_encoder is not None else _deterministic_cpu_l8_anchors(combined_text)
        weights = np.full((L8_N_ANCHORS,), 1.0 / L8_N_ANCHORS, dtype=np.float32)
        bloom = build_bloom_filter(touched_paths, n_bytes=L8_BLOOM_BYTES)
        adapter_hash = hashlib.sha256(self.src_model_id.encode("utf-8")).digest()

        l8_payload = L8HopPayload(
            src_model_id=self.src_model_id,
            anchors=anchors,
            anchor_weights=weights,
            path_prefix_bloom=bloom,
            procrustes_adapter_hash=adapter_hash,
        )
        l8_bytes = l8_payload.to_bytes()

        # Persist signed `.kvlayer` artifact
        layer_id = f"shadow_{uuid.uuid4().hex[:12]}"
        layer_path = self.output_dir / f"{layer_id}.kvlayer"
        layer_doc = {
            "schema": KVLAYER_MVCC_SCHEMA,
            "layer_id": layer_id,
            "agent_id": cap_token.agent_id,
            "base_epoch": snapshot.base_epoch,
            "read_gen_id": snapshot.read_gen_id,
            "l8_payload_sha256": hashlib.sha256(l8_bytes).hexdigest(),
            "l8_payload_bytes": len(l8_bytes),
            "secrets_redacted": redacted_total,
            "ops": [op.to_dict() for op in ops],
            "cap_token_mac_hex": cap_token.mac.hex(),
        }
        layer_path.write_text(json.dumps(layer_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        manifest = {
            "schema": MVCC_SWARM_SCHEMA,
            "action": "mvcc_commit",
            "layer_id": layer_id,
            "layer_path": str(layer_path),
            "snapshot": snapshot.to_dict(),
            "ops": [op.to_dict() for op in ops],
        }
        envelope = KVPacketEnvelopeV2(
            cap_token=cap_token,
            mvcc_manifest=manifest,
            l8_hop_bytes=l8_bytes,
            inline_kv_delta=inline_kv_delta,
        )

        commit_result: MVCCCommitResult | None = None
        if coordinator is not None:
            commit_result = coordinator.commit(
                MVCCCommitRequest(
                    cap_token=cap_token,
                    snapshot=snapshot,
                    ops=ops,
                    stage_file=str(layer_path),
                )
            )

        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return {
            "ok": True if (commit_result is None or commit_result.ok) else False,
            "layer_id": layer_id,
            "layer_path": str(layer_path),
            "l8_payload_bytes": len(l8_bytes),
            "ops_count": len(ops),
            "secrets_redacted": redacted_total,
            "compile_and_commit_ms": round(elapsed_ms, 3),
            "envelope": envelope,
            "commit_result": commit_result.to_dict() if commit_result is not None else None,
        }


__all__ = [
    "MVCC_SWARM_SCHEMA",
    "KVLAYER_MVCC_SCHEMA",
    "DEFAULT_MAX_REBASE_DEPTH",
    "DEFAULT_L8_CONTRASTIVE_DIM",
    "DEFAULT_INT8_SHORTLIST_K",
    "L8_MAGIC",
    "L8_VERSION",
    "L8_SRC_LAYER_IDX",
    "L8_N_ANCHORS",
    "L8_D_CANONICAL",
    "L8_HEADER_BYTES",
    "L8_BLOOM_BYTES",
    "L8_PAYLOAD_BYTES",
    "L8_TOTAL_BYTES",
    "CAP_BLOOM_BYTES",
    "CapPerm",
    "MVCCStatus",
    "CapTokenFaultError",
    "CloudCLISubagentFaultError",
    "hash64",
    "build_bloom_filter",
    "bloom_contains_token",
    "bloom_allows_path",
    "ScopedCapToken",
    "SnapshotView",
    "ASTBlockDeltaOp",
    "RGABlockNode",
    "RGABlockSequence",
    "MVCCCommitRequest",
    "MVCCCommitResult",
    "MVCCSwarmCoordinator",
    "L8HopPayload",
    "L8BlockCentroidIndex",
    "L8Int8CentroidIndex",
    "score_l8_maxsim_int8",
    "RDMARendezvousDesc",
    "KVPacketEnvelopeV2",
    "SwarmTransportServer",
    "SwarmTransportClient",
    "ShadowMinterBridge",
]
