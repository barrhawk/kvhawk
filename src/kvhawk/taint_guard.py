"""Cryptographic Sticky-Taint Provenance Guard (AES-GCM AAD-bound taint bit).

Zero-PyTorch CPU default: uses Python stdlib + lazy-imported `cryptography`
(`AESGCM`) so bare installs without `[crypto]` can still import `kvhawk` cleanly.
"""
from __future__ import annotations

import os
import random
import struct
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

TAINT_GUARD_SCHEMA = "kvhawk.taint_guard/v1"
_AAD_MAGIC = b"KVHAWK_TAINT_V1\x00"
_NONCE_LEN = 12


class TaintIntegrityError(ValueError):
    """Raised when AES-GCM tag/AAD verification or taint-bit binding fails."""


def _require_aesgcm() -> tuple[Any, type[Exception]]:
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise RuntimeError(
            "cryptography>=42.0 is required for AES-GCM sticky-taint sealing "
            "(install `kvhawk[crypto]`)."
        ) from exc
    return AESGCM, InvalidTag


def _normalize_taint_bit(taint_bit: int | bool) -> int:
    if isinstance(taint_bit, bool):
        return 1 if taint_bit else 0
    if isinstance(taint_bit, int) and taint_bit in (0, 1):
        return int(taint_bit)
    raise TaintIntegrityError(f"taint_bit must be 0 or 1, got {taint_bit!r}")


def _build_taint_aad(taint_bit: int, context_id: str) -> bytes:
    bit = _normalize_taint_bit(taint_bit)
    ctx_bytes = str(context_id).encode("utf-8")
    return _AAD_MAGIC + bytes([bit]) + struct.pack(">I", len(ctx_bytes)) + ctx_bytes


@dataclass(frozen=True)
class SealedTaintBlock:
    """AES-GCM sealed payload with authenticated `taint_bit` and `context_id` AAD."""

    nonce: bytes
    ciphertext: bytes
    taint_bit: int
    context_id: str = ""
    aad: bytes = b""

    def __post_init__(self) -> None:
        if not self.aad:
            object.__setattr__(self, "aad", _build_taint_aad(self.taint_bit, self.context_id))

    @property
    def tainted(self) -> bool:
        return bool(self.taint_bit)


def seal_tainted_block(
    payload: bytes,
    *,
    taint_bit: int,
    key: bytes,
    context_id: str = "",
    nonce: bytes | None = None,
) -> SealedTaintBlock:
    """Encrypt `payload` with AES-GCM binding `taint_bit` and `context_id` into AAD."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
    if not isinstance(key, (bytes, bytearray, memoryview)):
        raise TypeError(f"key must be bytes-like, got {type(key).__name__}")
    key_bytes = bytes(key)
    if len(key_bytes) not in (16, 24, 32):
        raise ValueError(f"AES-GCM key must be 16, 24, or 32 bytes, got {len(key_bytes)}")

    bit = _normalize_taint_bit(taint_bit)
    if nonce is None:
        nonce_bytes = os.urandom(_NONCE_LEN)
    else:
        nonce_bytes = bytes(nonce)
        if len(nonce_bytes) != _NONCE_LEN:
            raise ValueError(f"AES-GCM nonce must be {_NONCE_LEN} bytes, got {len(nonce_bytes)}")

    aad = _build_taint_aad(bit, context_id)
    AESGCM, _ = _require_aesgcm()
    ct = AESGCM(key_bytes).encrypt(nonce_bytes, bytes(payload), aad)
    return SealedTaintBlock(
        nonce=nonce_bytes,
        ciphertext=ct,
        taint_bit=bit,
        context_id=str(context_id),
        aad=aad,
    )


def open_tainted_block(
    block: SealedTaintBlock,
    *,
    key: bytes,
    expected_taint_bit: int | None = None,
) -> bytes:
    """Verify AES-GCM tag + AAD and decrypt `block`, rejecting any taint-laundering or tamper."""
    if not isinstance(block, SealedTaintBlock):
        raise TypeError(f"block must be SealedTaintBlock, got {type(block).__name__}")
    if not isinstance(key, (bytes, bytearray, memoryview)):
        raise TypeError(f"key must be bytes-like, got {type(key).__name__}")
    key_bytes = bytes(key)
    if len(key_bytes) not in (16, 24, 32):
        raise ValueError(f"AES-GCM key must be 16, 24, or 32 bytes, got {len(key_bytes)}")

    expected_aad = _build_taint_aad(block.taint_bit, block.context_id)
    if bytes(block.aad) != expected_aad:
        raise TaintIntegrityError("AAD header mismatch against block taint_bit/context_id")
    if len(block.nonce) != _NONCE_LEN:
        raise TaintIntegrityError(f"Invalid nonce length: {len(block.nonce)}")

    AESGCM, InvalidTag = _require_aesgcm()
    try:
        plaintext = AESGCM(key_bytes).decrypt(bytes(block.nonce), bytes(block.ciphertext), expected_aad)
    except InvalidTag as exc:
        raise TaintIntegrityError(
            "AES-GCM tag/AAD verification failed (ciphertext, nonce, or taint metadata tampered)"
        ) from exc
    except Exception as exc:
        raise TaintIntegrityError(f"AES-GCM decryption failed: {exc}") from exc

    if expected_taint_bit is not None:
        exp_bit = _normalize_taint_bit(expected_taint_bit)
        if int(block.taint_bit) != exp_bit:
            raise TaintIntegrityError(
                f"Expected taint_bit={exp_bit}, got {block.taint_bit}"
            )
    return plaintext


def _extract_taint_flag(src: Any) -> bool:
    if isinstance(src, bool):
        return src
    if isinstance(src, int):
        return src != 0
    if src is None:
        return False
    if hasattr(src, "tainted"):
        return bool(src.tainted)
    if hasattr(src, "taint_bit"):
        return bool(src.taint_bit)
    if isinstance(src, Mapping):
        if "tainted" in src:
            return bool(src["tainted"])
        if "taint_bit" in src:
            return bool(src["taint_bit"])
    return bool(src)


def merge_taint_bits(sources: Iterable[Any]) -> bool:
    """Enforce sticky provenance invariant `tainted |= any(src.tainted)` across merges."""
    tainted = False
    for src in sources:
        tainted |= _extract_taint_flag(src)
    return tainted


def _flip_bit(buf: bytes, bit_index: int) -> bytes:
    arr = bytearray(buf)
    byte_idx = (bit_index // 8) % len(arr)
    arr[byte_idx] ^= 1 << (bit_index % 8)
    return bytes(arr)


def run_taint_integrity_self_test(flips: int = 256) -> dict[str, Any]:
    """Verify AES-GCM taint-laundering rejection, random bit-flip rejection, and throughput."""
    t0 = time.perf_counter()
    key = os.urandom(32)
    rng = random.Random(278)

    # 1. Roundtrip + taint-laundering rejection (1 -> 0 and 0 -> 1)
    sample = b"kvhawk-sticky-taint-block-payload" * 4
    blk_tainted = seal_tainted_block(sample, taint_bit=1, key=key, context_id="ctx-a")
    blk_clean = seal_tainted_block(sample, taint_bit=0, key=key, context_id="ctx-a")
    assert open_tainted_block(blk_tainted, key=key, expected_taint_bit=1) == sample
    assert open_tainted_block(blk_clean, key=key, expected_taint_bit=0) == sample

    laundering_rejected = 0
    launder_cases = [
        SealedTaintBlock(
            nonce=blk_tainted.nonce,
            ciphertext=blk_tainted.ciphertext,
            taint_bit=0,
            context_id=blk_tainted.context_id,
            aad=blk_tainted.aad,
        ),
        SealedTaintBlock(
            nonce=blk_tainted.nonce,
            ciphertext=blk_tainted.ciphertext,
            taint_bit=0,
            context_id=blk_tainted.context_id,
            aad=_build_taint_aad(0, blk_tainted.context_id),
        ),
        SealedTaintBlock(
            nonce=blk_clean.nonce,
            ciphertext=blk_clean.ciphertext,
            taint_bit=1,
            context_id=blk_clean.context_id,
            aad=_build_taint_aad(1, blk_clean.context_id),
        ),
        SealedTaintBlock(
            nonce=blk_tainted.nonce,
            ciphertext=blk_tainted.ciphertext,
            taint_bit=blk_tainted.taint_bit,
            context_id="ctx-b",
            aad=_build_taint_aad(blk_tainted.taint_bit, "ctx-b"),
        ),
    ]
    for lc in launder_cases:
        try:
            open_tainted_block(lc, key=key)
        except TaintIntegrityError:
            laundering_rejected += 1

    # 2. Random single-bit flips across ciphertext, nonce, and AAD
    flips_n = max(1, int(flips))
    flips_rejected = 0
    total_ct_bits = len(blk_tainted.ciphertext) * 8
    total_nonce_bits = len(blk_tainted.nonce) * 8
    total_aad_bits = len(blk_tainted.aad) * 8
    for i in range(flips_n):
        target = i % 3
        if target == 0:
            bit_pos = rng.randrange(total_ct_bits)
            bad = SealedTaintBlock(
                nonce=blk_tainted.nonce,
                ciphertext=_flip_bit(blk_tainted.ciphertext, bit_pos),
                taint_bit=blk_tainted.taint_bit,
                context_id=blk_tainted.context_id,
                aad=blk_tainted.aad,
            )
        elif target == 1:
            bit_pos = rng.randrange(total_nonce_bits)
            bad = SealedTaintBlock(
                nonce=_flip_bit(blk_tainted.nonce, bit_pos),
                ciphertext=blk_tainted.ciphertext,
                taint_bit=blk_tainted.taint_bit,
                context_id=blk_tainted.context_id,
                aad=blk_tainted.aad,
            )
        else:
            bit_pos = rng.randrange(total_aad_bits)
            bad = SealedTaintBlock(
                nonce=blk_tainted.nonce,
                ciphertext=blk_tainted.ciphertext,
                taint_bit=blk_tainted.taint_bit,
                context_id=blk_tainted.context_id,
                aad=_flip_bit(blk_tainted.aad, bit_pos),
            )
        try:
            open_tainted_block(bad, key=key)
        except TaintIntegrityError:
            flips_rejected += 1

    # 3. Sticky-taint merge invariant
    sticky_merge_ok = (
        merge_taint_bits([0, 0]) is False
        and merge_taint_bits([0, 1]) is True
        and merge_taint_bits([blk_clean, blk_tainted]) is True
        and merge_taint_bits([blk_clean, blk_clean]) is False
    )

    # 4. Throughput benchmark (64 KiB x 64 = 4 MiB seal + open)
    bench_chunk = b"A" * 65536
    rounds = 64
    tp_t0 = time.perf_counter()
    for idx in range(rounds):
        sb = seal_tainted_block(bench_chunk, taint_bit=1, key=key, context_id=f"tp-{idx}")
        _ = open_tainted_block(sb, key=key, expected_taint_bit=1)
    tp_dt = max(1e-9, time.perf_counter() - tp_t0)
    total_mib = (len(bench_chunk) * rounds * 2) / (1024.0 * 1024.0)
    throughput_mb_s = round(total_mib / tp_dt, 2)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = (
        laundering_rejected == len(launder_cases)
        and flips_rejected == flips_n
        and sticky_merge_ok
    )
    return {
        "schema": TAINT_GUARD_SCHEMA,
        "passed": passed,
        "flips_tested": flips_n,
        "flips_rejected": flips_rejected,
        "laundering_cases": len(launder_cases),
        "laundering_rejected": laundering_rejected,
        "sticky_merge_ok": sticky_merge_ok,
        "throughput_mb_s": throughput_mb_s,
        "elapsed_ms": elapsed_ms,
    }


__all__ = [
    "TAINT_GUARD_SCHEMA",
    "TaintIntegrityError",
    "SealedTaintBlock",
    "seal_tainted_block",
    "open_tainted_block",
    "merge_taint_bits",
    "run_taint_integrity_self_test",
]
