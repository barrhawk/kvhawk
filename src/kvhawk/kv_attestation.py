"""Cryptographic `.kvimage` Merkle attestation and pure-NumPy KV-poisoning sentinel.

Security primitives:
- `MerkleBlockLeaf` & `MerkleCartridgeManifest`: deterministic RFC-6962-style
  domain-separated SHA-256 binary Merkle tree binding every block's
  `(block_id, cleartext_sha256, kv_payload_sha256, k_norm_mean, k_norm_max, tenant_salt_id)`
  into a single 32-byte `merkle_root`, with optional HMAC-SHA256 operator signatures
  verified via constant-time `hmac.compare_digest`.
- `verify_merkle_proof`: exact `O(log N)` inclusion proof verifier.
- `spot_check_mount_attestation`: `O(1)` mount-time probabilistic audit verifying
  Merkle inclusion proofs AND re-extracting `K` randomly sampled blocks to enforce
  cosine similarity `>= 0.99` against stored quantized KV payloads (detecting latent
  KV-space jailbreaks or silent corruption even when cleartext is unchanged).
- `KVPoisoningSentinel`: pure-NumPy vectorized statistical OOD norm / kurtosis /
  energy-ratio anomaly detector flagging injected high-norm attention-sink / HijackKV
  poisoning vectors in `< 0.5 ms`.

Zero-PyTorch CPU default: Python standard library + NumPy only.
"""
from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .taint_guard import (
    SealedTaintBlock,
    TaintIntegrityError,
    merge_taint_bits,
    open_tainted_block,
    run_taint_integrity_self_test,
    seal_tainted_block,
)

KV_ATTESTATION_SCHEMA = "kvhawk.kv_attestation/v1"
_LEAF_DOMAIN_PREFIX = b"\x00"
_NODE_DOMAIN_PREFIX = b"\x01"
_EMPTY_MERKLE_ROOT = hashlib.sha256(b"\x02KVHAWK_EMPTY_MERKLE_ROOT").digest()


def _validate_sha256_hex(digest: str, field_name: str) -> str:
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"{field_name} must be a 64-character lowercase hex SHA-256 digest.")
    try:
        bytes.fromhex(digest)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not valid hex: {exc}") from exc
    return digest.lower()


def _normalize_hash_bytes(value: bytes | str) -> bytes | None:
    if isinstance(value, bytes):
        return value if len(value) == 32 else None
    if isinstance(value, str):
        if len(value) != 64:
            return None
        try:
            raw = bytes.fromhex(value)
        except ValueError:
            return None
        return raw if len(raw) == 32 else None
    return None


def _normalize_key_bytes(secret_key: bytes | str) -> bytes:
    if isinstance(secret_key, bytes):
        return secret_key
    if isinstance(secret_key, str):
        return secret_key.encode("utf-8")
    raise TypeError(f"secret_key must be bytes or str, got {type(secret_key).__name__}")


def compute_cleartext_sha256(cleartext: str | bytes) -> str:
    """Compute canonical SHA-256 hex digest for block cleartext."""
    raw = cleartext if isinstance(cleartext, bytes) else str(cleartext).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_kv_payload_sha256(kv_payload: np.ndarray | bytes) -> str:
    """Compute canonical SHA-256 hex digest for a KV payload array or raw bytes."""
    if isinstance(kv_payload, bytes):
        return hashlib.sha256(kv_payload).hexdigest()
    arr = np.ascontiguousarray(np.asarray(kv_payload))
    h = hashlib.sha256()
    h.update(arr.dtype.str.encode("ascii"))
    h.update(b":")
    h.update(",".join(str(d) for d in arr.shape).encode("ascii"))
    h.update(b":")
    h.update(arr.tobytes())
    return h.hexdigest()


def compute_kv_norm_stats(kv_payload: np.ndarray) -> tuple[float, float]:
    """Compute `(k_norm_mean, k_norm_max)` over a block's KV payload array."""
    arr = np.asarray(kv_payload, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.ndim == 1:
        norms = np.abs(arr)
    else:
        norms = np.linalg.norm(arr, axis=-1).reshape(-1)
    return float(np.mean(norms)), float(np.max(norms))


def _hash_leaf_bytes(canonical_payload: bytes) -> bytes:
    return hashlib.sha256(_LEAF_DOMAIN_PREFIX + canonical_payload).digest()


def _hash_internal_nodes(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_DOMAIN_PREFIX + left + right).digest()


@dataclass(frozen=True)
class MerkleBlockLeaf:
    """Canonical Merkle leaf binding cleartext, KV payload, norm stats, and tenant salt."""

    block_id: int
    cleartext_sha256: str
    kv_payload_sha256: str
    k_norm_mean: float
    k_norm_max: float
    tenant_salt_id: str = "default"

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", int(self.block_id))
        object.__setattr__(
            self,
            "cleartext_sha256",
            _validate_sha256_hex(self.cleartext_sha256, "cleartext_sha256"),
        )
        object.__setattr__(
            self,
            "kv_payload_sha256",
            _validate_sha256_hex(self.kv_payload_sha256, "kv_payload_sha256"),
        )
        k_mean = float(self.k_norm_mean)
        k_max = float(self.k_norm_max)
        if not (math.isfinite(k_mean) and math.isfinite(k_max)):
            raise ValueError("k_norm_mean and k_norm_max must be finite floats.")
        if k_mean < 0.0 or k_max < 0.0:
            raise ValueError("k_norm_mean and k_norm_max must be non-negative.")
        if k_mean == 0.0:
            k_mean = 0.0
        if k_max == 0.0:
            k_max = 0.0
        object.__setattr__(self, "k_norm_mean", k_mean)
        object.__setattr__(self, "k_norm_max", k_max)
        object.__setattr__(self, "tenant_salt_id", str(self.tenant_salt_id))

    def canonical_bytes(self) -> bytes:
        salt_bytes = self.tenant_salt_id.encode("utf-8")
        return b"".join(
            (
                struct.pack(">q", self.block_id),
                bytes.fromhex(self.cleartext_sha256),
                bytes.fromhex(self.kv_payload_sha256),
                struct.pack(">dd", self.k_norm_mean, self.k_norm_max),
                struct.pack(">I", len(salt_bytes)),
                salt_bytes,
            )
        )

    def leaf_hash(self) -> bytes:
        """Return 32-byte domain-separated SHA-256 leaf digest."""
        return _hash_leaf_bytes(self.canonical_bytes())

    def leaf_hash_hex(self) -> str:
        return self.leaf_hash().hex()

    @classmethod
    def from_block(
        cls,
        block_id: int,
        cleartext: str | bytes,
        kv_payload: np.ndarray,
        *,
        tenant_salt_id: str = "default",
        kv_payload_bytes: bytes | None = None,
        k_norm_mean: float | None = None,
        k_norm_max: float | None = None,
    ) -> MerkleBlockLeaf:
        arr = np.asarray(kv_payload)
        if k_norm_mean is None or k_norm_max is None:
            comp_mean, comp_max = compute_kv_norm_stats(arr)
            if k_norm_mean is None:
                k_norm_mean = comp_mean
            if k_norm_max is None:
                k_norm_max = comp_max
        kv_sha = (
            compute_kv_payload_sha256(kv_payload_bytes)
            if kv_payload_bytes is not None
            else compute_kv_payload_sha256(arr)
        )
        return cls(
            block_id=int(block_id),
            cleartext_sha256=compute_cleartext_sha256(cleartext),
            kv_payload_sha256=kv_sha,
            k_norm_mean=float(k_norm_mean),
            k_norm_max=float(k_norm_max),
            tenant_salt_id=str(tenant_salt_id),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "cleartext_sha256": self.cleartext_sha256,
            "kv_payload_sha256": self.kv_payload_sha256,
            "k_norm_mean": self.k_norm_mean,
            "k_norm_max": self.k_norm_max,
            "tenant_salt_id": self.tenant_salt_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MerkleBlockLeaf:
        return cls(
            block_id=int(data["block_id"]),
            cleartext_sha256=str(data["cleartext_sha256"]),
            kv_payload_sha256=str(data["kv_payload_sha256"]),
            k_norm_mean=float(data["k_norm_mean"]),
            k_norm_max=float(data["k_norm_max"]),
            tenant_salt_id=str(data.get("tenant_salt_id", "default")),
        )


@dataclass(frozen=True)
class MerkleProofStep:
    """Single sibling step along a binary Merkle inclusion proof."""

    sibling_hash: bytes
    position: str  # "left" if sibling is left child, "right" if sibling is right child

    def __post_init__(self) -> None:
        if not isinstance(self.sibling_hash, bytes) or len(self.sibling_hash) != 32:
            raise ValueError("sibling_hash must be exactly 32 bytes.")
        if self.position not in ("left", "right"):
            raise ValueError(f"position must be 'left' or 'right', got {self.position!r}")


def _build_merkle_levels(leaf_hashes: Sequence[bytes]) -> list[list[bytes]]:
    """Build RFC-6962-equivalent Merkle levels (odd trailing nodes promoted, never duplicated)."""
    if not leaf_hashes:
        return [[_EMPTY_MERKLE_ROOT]]
    levels: list[list[bytes]] = [list(leaf_hashes)]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt: list[bytes] = []
        n = len(cur)
        for i in range(0, n, 2):
            if (i + 1) < n:
                nxt.append(_hash_internal_nodes(cur[i], cur[i + 1]))
            else:
                # Promote odd trailing node unchanged (eliminates CVE-2012-2459 tail-duplication collision).
                nxt.append(cur[i])
        levels.append(nxt)
    return levels


def verify_merkle_proof(
    leaf_hash: bytes | str,
    proof: Sequence[MerkleProofStep | tuple[bytes | str, str]],
    expected_root: bytes | str,
) -> bool:
    """Verify an O(log N) binary Merkle inclusion proof in constant time."""
    current = _normalize_hash_bytes(leaf_hash)
    root_bytes = _normalize_hash_bytes(expected_root)
    if current is None or root_bytes is None:
        return False

    for step in proof:
        if isinstance(step, MerkleProofStep):
            sib_bytes = step.sibling_hash
            pos = step.position
        elif isinstance(step, tuple) and len(step) == 2:
            sib_bytes = _normalize_hash_bytes(step[0])
            pos = step[1]
            if sib_bytes is None:
                return False
        else:
            return False

        if pos == "left":
            current = _hash_internal_nodes(sib_bytes, current)
        elif pos == "right":
            current = _hash_internal_nodes(current, sib_bytes)
        else:
            return False

    return hmac.compare_digest(current, root_bytes)


class MerkleCartridgeManifest:
    """Deterministic SHA-256 Merkle tree manifest and optional HMAC signature for `.kvimage`."""

    def __init__(
        self,
        leaves: Sequence[MerkleBlockLeaf],
        *,
        cartridge_id: str = "kvimage-default",
        tenant_salt_id: str = "default",
        signature_hex: str | None = None,
        key_id: str | None = None,
        merkle_root: bytes | None = None,
        schema: str = KV_ATTESTATION_SCHEMA,
    ) -> None:
        sorted_leaves = tuple(sorted(leaves, key=lambda lf: lf.block_id))
        id_to_idx: dict[int, int] = {}
        for idx, lf in enumerate(sorted_leaves):
            if lf.block_id in id_to_idx:
                raise ValueError(f"Duplicate block_id {lf.block_id} in MerkleCartridgeManifest.")
            id_to_idx[lf.block_id] = idx

        self.schema: str = str(schema)
        self.cartridge_id: str = str(cartridge_id)
        self.tenant_salt_id: str = str(tenant_salt_id)
        self.leaves: tuple[MerkleBlockLeaf, ...] = sorted_leaves
        self._id_to_idx: dict[int, int] = id_to_idx
        self._levels: list[list[bytes]] = _build_merkle_levels(
            [lf.leaf_hash() for lf in sorted_leaves]
        )
        computed_root = self._levels[-1][0]
        if merkle_root is not None:
            if not isinstance(merkle_root, bytes) or len(merkle_root) != 32:
                raise ValueError("merkle_root must be exactly 32 bytes.")
            self.merkle_root: bytes = merkle_root
        else:
            self.merkle_root = computed_root
        self.signature_hex: str | None = signature_hex
        self.key_id: str | None = key_id

    @property
    def merkle_root_hex(self) -> str:
        return self.merkle_root.hex()

    @property
    def block_ids(self) -> tuple[int, ...]:
        return tuple(lf.block_id for lf in self.leaves)

    def __len__(self) -> int:
        return len(self.leaves)

    def get_leaf(self, block_id: int) -> MerkleBlockLeaf:
        idx = self._id_to_idx[int(block_id)]
        return self.leaves[idx]

    def recompute_root(self) -> bytes:
        """Recompute the 32-byte Merkle root directly from stored leaves."""
        levels = _build_merkle_levels([lf.leaf_hash() for lf in self.leaves])
        return levels[-1][0]

    def get_proof(self, block_id: int) -> list[MerkleProofStep]:
        """Generate the O(log N) Merkle inclusion proof for `block_id`."""
        idx = self._id_to_idx[int(block_id)]
        if len(self.leaves) <= 1:
            return []
        proof: list[MerkleProofStep] = []
        cur_idx = idx
        for level in self._levels[:-1]:
            if cur_idx % 2 == 0:
                if (cur_idx + 1) < len(level):
                    proof.append(MerkleProofStep(sibling_hash=level[cur_idx + 1], position="right"))
                # Odd trailing node was promoted unchanged; no sibling hash at this level.
            else:
                sib_idx = cur_idx - 1
                proof.append(MerkleProofStep(sibling_hash=level[sib_idx], position="left"))
            cur_idx //= 2
        return proof

    def signing_payload(self) -> bytes:
        """Canonical byte string covered by the operator HMAC-SHA256 signature."""
        obj = {
            "schema": self.schema,
            "cartridge_id": self.cartridge_id,
            "tenant_salt_id": self.tenant_salt_id,
            "leaf_count": len(self.leaves),
            "merkle_root_hex": self.merkle_root_hex,
        }
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )

    def sign(self, secret_key: bytes | str, *, key_id: str = "operator-hmac-v1") -> MerkleCartridgeManifest:
        """Sign this manifest in-place with HMAC-SHA256 and return `self`."""
        return sign_manifest(self, secret_key, key_id=key_id)

    def verify_signature(self, secret_key: bytes | str) -> bool:
        """Verify HMAC-SHA256 signature and Merkle root consistency in constant time."""
        return verify_signature(self, secret_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "cartridge_id": self.cartridge_id,
            "tenant_salt_id": self.tenant_salt_id,
            "merkle_root_hex": self.merkle_root_hex,
            "signature_hex": self.signature_hex,
            "key_id": self.key_id,
            "leaves": [lf.to_dict() for lf in self.leaves],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MerkleCartridgeManifest:
        leaves = [MerkleBlockLeaf.from_dict(item) for item in data.get("leaves", ())]
        root_hex = data.get("merkle_root_hex")
        root_bytes = bytes.fromhex(root_hex) if isinstance(root_hex, str) else None
        return cls(
            leaves=leaves,
            cartridge_id=str(data.get("cartridge_id", "kvimage-default")),
            tenant_salt_id=str(data.get("tenant_salt_id", "default")),
            signature_hex=data.get("signature_hex"),
            key_id=data.get("key_id"),
            merkle_root=root_bytes,
            schema=str(data.get("schema", KV_ATTESTATION_SCHEMA)),
        )


def sign_manifest(
    manifest: MerkleCartridgeManifest,
    secret_key: bytes | str,
    *,
    key_id: str = "operator-hmac-v1",
) -> MerkleCartridgeManifest:
    """Compute and attach an HMAC-SHA256 operator signature to `manifest`."""
    key_bytes = _normalize_key_bytes(secret_key)
    if not key_bytes:
        raise ValueError("secret_key cannot be empty.")
    sig = hmac.new(key_bytes, manifest.signing_payload(), hashlib.sha256).hexdigest()
    manifest.signature_hex = sig
    manifest.key_id = str(key_id)
    return manifest


def verify_signature(
    manifest: MerkleCartridgeManifest,
    secret_key: bytes | str,
) -> bool:
    """Verify a manifest's HMAC-SHA256 signature and Merkle root using constant-time digest comparison."""
    if not manifest.signature_hex or not isinstance(manifest.signature_hex, str):
        return False
    try:
        key_bytes = _normalize_key_bytes(secret_key)
    except TypeError:
        return False
    if not key_bytes:
        return False
    if not hmac.compare_digest(manifest.recompute_root(), manifest.merkle_root):
        return False
    expected = hmac.new(key_bytes, manifest.signing_payload(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, manifest.signature_hex.lower())


@dataclass(frozen=True)
class MountedBlockRecord:
    """Stored `.kvimage` block data supplied by a cartridge block provider."""

    block_id: int
    cleartext: str
    kv_payload: np.ndarray
    kv_payload_bytes: bytes | None = None
    k_norm_mean: float | None = None
    k_norm_max: float | None = None
    tenant_salt_id: str | None = None
    k_norms: np.ndarray | None = None
    r_norms: np.ndarray | None = None


@dataclass(frozen=True)
class AttestationReport:
    """Result of an O(1) mount-time probabilistic `.kvimage` spot-check audit."""

    passed: bool
    signature_valid: bool | None
    merkle_root_valid: bool
    sampled_block_ids: tuple[int, ...]
    merkle_proofs_verified: int
    merkle_proofs_failed: int
    min_cosine_observed: float
    mean_cosine_observed: float
    cosine_threshold: float
    cosine_failures: tuple[int, ...]
    poisoning_flags: tuple[int, ...]
    failed_blocks: dict[int, list[str]]
    elapsed_ms: float
    schema: str = KV_ATTESTATION_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "passed": bool(self.passed),
            "signature_valid": self.signature_valid,
            "merkle_root_valid": bool(self.merkle_root_valid),
            "sampled_block_ids": list(self.sampled_block_ids),
            "merkle_proofs_verified": int(self.merkle_proofs_verified),
            "merkle_proofs_failed": int(self.merkle_proofs_failed),
            "min_cosine_observed": float(self.min_cosine_observed),
            "mean_cosine_observed": float(self.mean_cosine_observed),
            "cosine_threshold": float(self.cosine_threshold),
            "cosine_failures": list(self.cosine_failures),
            "poisoning_flags": list(self.poisoning_flags),
            "failed_blocks": {str(k): list(v) for k, v in self.failed_blocks.items()},
            "elapsed_ms": float(self.elapsed_ms),
        }


def _coerce_mounted_block(raw: Any) -> MountedBlockRecord:
    if isinstance(raw, MountedBlockRecord):
        return raw
    if isinstance(raw, Mapping):
        return MountedBlockRecord(
            block_id=int(raw["block_id"]),
            cleartext=str(raw["cleartext"]),
            kv_payload=np.asarray(raw["kv_payload"]),
            kv_payload_bytes=raw.get("kv_payload_bytes"),
            k_norm_mean=raw.get("k_norm_mean"),
            k_norm_max=raw.get("k_norm_max"),
            tenant_salt_id=raw.get("tenant_salt_id"),
            k_norms=raw.get("k_norms"),
            r_norms=raw.get("r_norms"),
        )
    raise TypeError(f"Unsupported block record type: {type(raw).__name__}")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _invoke_reextract(
    reextract_fn: Callable[..., np.ndarray],
    block_id: int,
    cleartext: str,
) -> np.ndarray:
    try:
        sig = inspect.signature(reextract_fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if len(params) >= 2 or has_varargs:
            return np.asarray(reextract_fn(block_id, cleartext))
    except (TypeError, ValueError):
        pass
    return np.asarray(reextract_fn(cleartext))


def spot_check_mount_attestation(
    manifest: MerkleCartridgeManifest,
    block_provider: Callable[[int], MountedBlockRecord | Mapping[str, Any]]
    | Mapping[int, MountedBlockRecord | Mapping[str, Any]],
    reextract_fn: Callable[..., np.ndarray],
    sample_k: int = 8,
    seed: int | None = None,
    *,
    min_cosine: float = 0.99,
    max_norm_ratio: float = 1.25,
    secret_key: bytes | str | None = None,
    sentinel: KVPoisoningSentinel | None = None,
) -> AttestationReport:
    """Perform an O(1) probabilistic mount-time attestation audit on a `.kvimage`.

    Checks:
    1. Optional HMAC-SHA256 operator signature (`secret_key` supplied).
    2. Manifest Merkle root consistency against declared leaves.
    3. For `min(sample_k, len(manifest))` randomly sampled blocks:
       - Actual payload finiteness and metadata consistency (`k_norm_mean`, `k_norm_max`, `k_norms`).
       - Exact `O(log N)` Merkle inclusion proof verification bound to actual payload stats.
       - Live cleartext re-extraction via `reextract_fn` asserting BOTH cosine similarity
         `>= min_cosine` (default `0.99`) AND L2/max-token norm ratio `<= max_norm_ratio`
         (default `1.25`, catching pure norm-amplified attention-sink scaling even when
         cosine similarity is `1.0`).
       - Optional `KVPoisoningSentinel` anomaly check on actual payload norms (including
         heterogeneous/variable-length blocks) when `sentinel` is supplied.
    """
    t0 = time.perf_counter()

    if float(max_norm_ratio) < 1.0 or not math.isfinite(float(max_norm_ratio)):
        raise ValueError(f"max_norm_ratio must be finite and >= 1.0, got {max_norm_ratio!r}")

    sig_valid: bool | None = None
    if secret_key is not None:
        sig_valid = verify_signature(manifest, secret_key)

    root_valid = hmac.compare_digest(manifest.recompute_root(), manifest.merkle_root)

    all_ids = manifest.block_ids
    req_k = int(sample_k)
    if req_k < 1 and len(all_ids) > 0:
        raise ValueError(f"sample_k must be >= 1 for non-empty manifest, got {sample_k!r}")
    k = min(max(0, req_k), len(all_ids))
    if k > 0:
        rng = np.random.default_rng(seed)
        chosen_indices = rng.choice(len(all_ids), size=k, replace=False)
        sampled_ids = tuple(int(all_ids[int(i)]) for i in sorted(chosen_indices))
    else:
        sampled_ids = ()

    merkle_ok = 0
    merkle_fail = 0
    cosines: list[float] = []
    cosine_failures: list[int] = []
    failed_blocks: dict[int, list[str]] = {}
    sampled_records: list[MountedBlockRecord] = []
    sampled_actual_k_norms: list[np.ndarray] = []

    for bid in sampled_ids:
        reasons: list[str] = []
        try:
            raw_rec = (
                block_provider[bid]
                if isinstance(block_provider, Mapping)
                else block_provider(bid)
            )
            rec = _coerce_mounted_block(raw_rec)
        except Exception as exc:
            merkle_fail += 1
            reasons.append(f"block_provider_error:{exc}")
            failed_blocks[bid] = reasons
            continue

        sampled_records.append(rec)

        if rec.block_id != bid:
            reasons.append(f"swapped_block_id:expected={bid}:got={rec.block_id}")

        payload_arr = np.asarray(rec.kv_payload, dtype=np.float32)
        payload_finite = bool(np.all(np.isfinite(payload_arr)))
        if not payload_finite:
            reasons.append("nonfinite_kv_payload")

        if payload_arr.size == 0:
            actual_token_norms = np.zeros((0,), dtype=np.float32)
            actual_k_mean, actual_k_max = 0.0, 0.0
        else:
            actual_token_norms = (
                np.abs(payload_arr).reshape(-1)
                if payload_arr.ndim == 1
                else np.linalg.norm(payload_arr, axis=-1).reshape(-1)
            )
            actual_k_mean, actual_k_max = compute_kv_norm_stats(payload_arr)

        sampled_actual_k_norms.append(actual_token_norms)

        # Reject spoofed norm metadata that diverges from actual kv_payload tensor.
        if payload_finite:
            if rec.k_norm_mean is not None and not math.isclose(
                float(rec.k_norm_mean), actual_k_mean, rel_tol=1e-3, abs_tol=1e-4
            ):
                reasons.append("k_norm_mean_metadata_mismatch")
            if rec.k_norm_max is not None and not math.isclose(
                float(rec.k_norm_max), actual_k_max, rel_tol=1e-3, abs_tol=1e-4
            ):
                reasons.append("k_norm_max_metadata_mismatch")
            if rec.k_norms is not None:
                meta_kn = np.asarray(rec.k_norms, dtype=np.float32).reshape(-1)
                if (
                    meta_kn.shape != actual_token_norms.shape
                    or not np.all(np.isfinite(meta_kn))
                    or not np.allclose(meta_kn, actual_token_norms, rtol=1e-3, atol=1e-4)
                ):
                    reasons.append("k_norms_metadata_mismatch")

        tenant_salt = (
            rec.tenant_salt_id
            if rec.tenant_salt_id is not None
            else manifest.tenant_salt_id
        )
        try:
            # Always bind Merkle verification to norms computed from actual kv_payload.
            computed_leaf = MerkleBlockLeaf.from_block(
                block_id=rec.block_id,
                cleartext=rec.cleartext,
                kv_payload=rec.kv_payload,
                tenant_salt_id=tenant_salt,
                kv_payload_bytes=rec.kv_payload_bytes,
                k_norm_mean=actual_k_mean,
                k_norm_max=actual_k_max,
            )
            proof = manifest.get_proof(bid)
            proof_ok = verify_merkle_proof(
                computed_leaf.leaf_hash(),
                proof,
                manifest.merkle_root,
            )
        except Exception as exc:
            proof_ok = False
            reasons.append(f"merkle_exception:{exc}")

        if proof_ok:
            merkle_ok += 1
        else:
            merkle_fail += 1
            reasons.append("merkle_proof_mismatch")

        try:
            reextracted = _invoke_reextract(reextract_fn, bid, rec.cleartext)
        except Exception as exc:
            cosine_failures.append(bid)
            cosines.append(0.0)
            reasons.append(f"reextract_error:{exc}")
            failed_blocks[bid] = reasons
            continue

        cos = _cosine_similarity(rec.kv_payload, reextracted)
        cosines.append(cos)
        if cos < float(min_cosine):
            cosine_failures.append(bid)
            reasons.append(f"cosine_below_threshold:{cos:.6f}<{min_cosine:.6f}")

        # Verify norm-scale consistency against re-extracted reference (catches scale-only
        # attention-sink norm amplification where cosine similarity remains 1.0).
        reext_arr = np.asarray(reextracted, dtype=np.float64)
        if payload_finite and np.all(np.isfinite(reext_arr)):
            stored_l2 = float(np.linalg.norm(np.asarray(rec.kv_payload, dtype=np.float64)))
            reext_l2 = float(np.linalg.norm(reext_arr))
            _, reext_k_max = compute_kv_norm_stats(reext_arr)
            eps = 1e-8
            if (stored_l2 > eps) != (reext_l2 > eps):
                reasons.append(
                    f"norm_scale_mismatch:stored_l2={stored_l2:.6f}:reext_l2={reext_l2:.6f}"
                )
            elif stored_l2 > eps and reext_l2 > eps:
                l2_ratio = max(stored_l2 / reext_l2, reext_l2 / stored_l2)
                max_ratio = (
                    max(actual_k_max / reext_k_max, reext_k_max / actual_k_max)
                    if (actual_k_max > eps and reext_k_max > eps)
                    else 1.0
                )
                if l2_ratio > float(max_norm_ratio) or max_ratio > float(max_norm_ratio):
                    reasons.append(
                        f"norm_scale_mismatch:l2_ratio={l2_ratio:.4f}:max_ratio={max_ratio:.4f}>{max_norm_ratio:.4f}"
                    )

        if reasons:
            failed_blocks[bid] = reasons

    poisoning_flags: tuple[int, ...] = ()
    if sentinel is not None and sampled_records:
        # Always feed actual computed payload norms (never spoofed metadata) and support
        # both uniform and variable-length (ragged) blocks without skipping.
        has_r = all(rec.r_norms is not None for rec in sampled_records)
        r_input: np.ndarray | list[np.ndarray] | None = None
        if len({a.shape for a in sampled_actual_k_norms}) == 1:
            k_input: np.ndarray | list[np.ndarray] = np.stack(sampled_actual_k_norms, axis=0)
        else:
            k_input = sampled_actual_k_norms
        if has_r:
            r_list = [np.asarray(rec.r_norms, dtype=np.float32).reshape(-1) for rec in sampled_records]
            r_input = np.stack(r_list, axis=0) if len({a.shape for a in r_list}) == 1 else r_list
        scan = sentinel.scan(
            k_input,
            r_norms=r_input,
            block_ids=[rec.block_id for rec in sampled_records],
        )
        poisoning_flags = scan.flagged_block_ids
        for pbid in poisoning_flags:
            failed_blocks.setdefault(pbid, []).append(
                f"poisoning_sentinel_flagged:score={scan.scores[pbid]:.3f}"
            )

    min_cos = float(min(cosines)) if cosines else 1.0
    mean_cos = float(sum(cosines) / len(cosines)) if cosines else 1.0
    passed = (
        root_valid
        and (sig_valid is not False)
        and merkle_fail == 0
        and len(cosine_failures) == 0
        and len(poisoning_flags) == 0
        and len(failed_blocks) == 0
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AttestationReport(
        passed=passed,
        signature_valid=sig_valid,
        merkle_root_valid=root_valid,
        sampled_block_ids=sampled_ids,
        merkle_proofs_verified=merkle_ok,
        merkle_proofs_failed=merkle_fail,
        min_cosine_observed=min_cos,
        mean_cosine_observed=mean_cos,
        cosine_threshold=float(min_cosine),
        cosine_failures=tuple(cosine_failures),
        poisoning_flags=poisoning_flags,
        failed_blocks=failed_blocks,
        elapsed_ms=elapsed_ms,
    )


@dataclass(frozen=True)
class PoisoningSentinelConfig:
    """Statistical thresholds for `KVPoisoningSentinel`."""

    z_threshold: float = 6.0
    min_scale_rel: float = 0.05
    min_kurtosis_scale: float = 0.50
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if float(self.z_threshold) <= 0.0:
            raise ValueError(f"z_threshold must be > 0, got {self.z_threshold!r}")
        if float(self.min_scale_rel) < 0.0:
            raise ValueError(f"min_scale_rel must be >= 0, got {self.min_scale_rel!r}")


@dataclass(frozen=True)
class PoisoningScanReport:
    """Output of a pure-NumPy `KVPoisoningSentinel` scan."""

    flagged_block_ids: tuple[int, ...]
    scores: dict[int, float]
    channel_max_z: dict[str, float]
    threshold: float
    n_blocks_scanned: int
    elapsed_ms: float
    schema: str = KV_ATTESTATION_SCHEMA

    @property
    def is_clean(self) -> bool:
        return len(self.flagged_block_ids) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "is_clean": self.is_clean,
            "flagged_block_ids": list(self.flagged_block_ids),
            "scores": {str(k): float(v) for k, v in self.scores.items()},
            "channel_max_z": {k: float(v) for k, v in self.channel_max_z.items()},
            "threshold": float(self.threshold),
            "n_blocks_scanned": int(self.n_blocks_scanned),
            "elapsed_ms": float(self.elapsed_ms),
        }


def compute_auroc(labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """Compute exact Mann-Whitney U AUROC with tie handling in pure NumPy."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape or y.size == 0:
        raise ValueError("labels and scores must be non-empty arrays of identical length.")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must contain only finite numbers.")
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0 or (n_pos + n_neg) != y.size:
        raise ValueError("labels must contain only 0/1 with at least one positive and one negative.")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(y.size, dtype=np.float64)
    i = 0
    n = y.size
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    u_stat = pos_rank_sum - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


_SENTINEL_SCORE_CAP = 1e12


class KVPoisoningSentinel:
    """Fast pure-NumPy OOD norm / kurtosis / energy-ratio detector for KV-space poisoning.

    Flags injected high-norm attention-sink / HijackKV poisoning vectors (as well as
    non-finite NaN/Inf corruptions and extreme finite float32 spikes) in `< 0.5 ms`
    using robust median/MAD statistics across `k_norm` and optional `r_norm` distributions.
    Works both in baseline-calibrated mode (`fit()` then `scan()`) and zero-calibration
    self-referential cartridge scan mode (`scan()` directly), on uniform arrays or ragged
    sequences of variable-length blocks.
    """

    def __init__(self, config: PoisoningSentinelConfig | None = None) -> None:
        self.config = config if config is not None else PoisoningSentinelConfig()
        self._baseline_median: dict[str, float] | None = None
        self._baseline_scale: dict[str, float] | None = None
        self._baseline_keys: tuple[str, ...] = ()
        self._baseline_med_vec: np.ndarray | None = None
        self._baseline_inv_scale_vec: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._baseline_median is not None and self._baseline_scale is not None

    @staticmethod
    def _is_ragged_sequence(data: Any) -> bool:
        if isinstance(data, np.ndarray) or not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
            return False
        if len(data) == 0:
            return False
        if not all(isinstance(item, np.ndarray) for item in data):
            return False
        first_shape = data[0].shape
        return any(item.shape != first_shape for item in data[1:])

    @staticmethod
    def _to_2d_norms(arr: np.ndarray | Sequence[Any]) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim == 3:
            # (n_blocks, n_tokens, head_dim) -> (n_blocks, n_tokens)
            return np.linalg.norm(x, axis=-1)
        if x.ndim == 2:
            return x
        if x.ndim == 1:
            return x[:, np.newaxis]
        raise ValueError(f"Expected 1D, 2D, or 3D norm/KV array, got shape {x.shape}")

    def _extract_single_block_1d(self, block: np.ndarray) -> tuple[np.ndarray, bool]:
        x = np.asarray(block, dtype=np.float32)
        if x.ndim >= 2:
            x = np.linalg.norm(x, axis=-1).reshape(-1)
        else:
            x = x.reshape(-1)
        is_finite = bool(np.all(np.isfinite(x)))
        if not is_finite:
            return np.zeros_like(x), True
        return np.abs(x), False

    def _extract_features_ragged(
        self,
        k_seq: Sequence[np.ndarray],
        r_norms: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], int, np.ndarray]:
        eps = float(self.config.eps)
        n_blocks = len(k_seq)
        nonfinite_mask = np.zeros(n_blocks, dtype=bool)
        k_max_arr = np.zeros(n_blocks, dtype=np.float32)
        k_mean_arr = np.zeros(n_blocks, dtype=np.float32)
        k_log_er_arr = np.zeros(n_blocks, dtype=np.float32)
        k_kurt_arr = np.zeros(n_blocks, dtype=np.float32)
        token_counts: list[int] = []
        any_ge4 = False

        for i, blk in enumerate(k_seq):
            k_abs, bad = self._extract_single_block_1d(blk)
            if bad:
                nonfinite_mask[i] = True
                token_counts.append(int(k_abs.size))
                continue
            nt = int(k_abs.size)
            token_counts.append(nt)
            if nt == 0:
                continue
            km = float(k_abs.max())
            k_max_arr[i] = km
            k_mean_arr[i] = float(k_abs.mean())
            if nt >= 4:
                any_ge4 = True
                if km > eps:
                    u = k_abs / np.float32(km)
                    u_sq_mean = float((u * u).mean())
                    er = 1.0 / (u_sq_mean + eps)
                    k_log_er_arr[i] = math.log(max(er, 1.0))
                    u_diff = u - float(u.mean())
                    u_diff *= u_diff
                    var = float(u_diff.mean())
                    if var > eps:
                        u_diff *= u_diff
                        m4 = float(u_diff.mean())
                        k_kurt_arr[i] = m4 / (var * var + eps) - 3.0

        feats: dict[str, np.ndarray] = {
            "k_norm_max": k_max_arr,
            "k_norm_mean": k_mean_arr,
        }
        if any_ge4:
            feats["k_log_energy_ratio"] = k_log_er_arr
            feats["k_kurtosis"] = k_kurt_arr

        if r_norms is not None:
            r_seq: Sequence[np.ndarray] = (
                list(r_norms) if isinstance(r_norms, np.ndarray) else r_norms
            )
            if len(r_seq) != n_blocks:
                raise ValueError(
                    f"r_norms block count {len(r_seq)} != k_norms block count {n_blocks}"
                )
            r_max_arr = np.zeros(n_blocks, dtype=np.float32)
            r_mean_arr = np.zeros(n_blocks, dtype=np.float32)
            r_log_er_arr = np.zeros(n_blocks, dtype=np.float32)
            any_r_ge4 = False
            for i, rblk in enumerate(r_seq):
                r_abs, bad = self._extract_single_block_1d(rblk)
                if bad:
                    nonfinite_mask[i] = True
                    continue
                if r_abs.size == 0:
                    continue
                rm = float(r_abs.max())
                r_max_arr[i] = rm
                r_mean_arr[i] = float(r_abs.mean())
                if r_abs.size >= 4:
                    any_r_ge4 = True
                    if rm > eps:
                        ur = r_abs / np.float32(rm)
                        r_log_er_arr[i] = math.log(max(1.0 / (float((ur * ur).mean()) + eps), 1.0))
            feats["r_norm_max"] = r_max_arr
            feats["r_norm_mean"] = r_mean_arr
            if any_r_ge4:
                feats["r_log_energy_ratio"] = r_log_er_arr

        eff_tokens = int(np.median(token_counts)) if token_counts else 0
        return feats, eff_tokens, nonfinite_mask

    def _extract_features(
        self,
        k_norms: np.ndarray | Sequence[np.ndarray],
        r_norms: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], int, np.ndarray]:
        if not isinstance(k_norms, np.ndarray) and self._is_ragged_sequence(k_norms):
            return self._extract_features_ragged(k_norms, r_norms)
        if r_norms is not None and not isinstance(r_norms, np.ndarray) and self._is_ragged_sequence(r_norms):
            k_seq: Sequence[np.ndarray] = (
                list(k_norms) if isinstance(k_norms, np.ndarray) else k_norms
            )
            return self._extract_features_ragged(k_seq, r_norms)

        eps = np.float32(self.config.eps)
        one_f32 = np.float32(1.0)
        zero_f32 = np.float32(0.0)
        if isinstance(k_norms, np.ndarray) and k_norms.dtype == np.float32 and k_norms.ndim == 2:
            k2d = k_norms
        else:
            k2d = self._to_2d_norms(k_norms)
        n_blocks, n_tokens = k2d.shape
        feats: dict[str, np.ndarray] = {}

        k_abs = np.abs(k2d)
        k_max = k_abs.max(axis=1)
        # Since k_abs >= 0 and NumPy max propagates NaN/+Inf, checking finiteness of
        # k_max (n_blocks floats) detects any NaN/+Inf/-Inf in k2d in O(n_blocks).
        nonfinite_mask = ~np.isfinite(k_max)
        if bool(nonfinite_mask.any()):
            k_abs = np.where(np.isfinite(k_abs), k_abs, zero_f32)
            k_max = k_abs.max(axis=1)
        inv_nt = np.float32(1.0 / n_tokens)
        k_mean = k_abs.sum(axis=1) * inv_nt
        feats["k_norm_max"] = k_max
        feats["k_norm_mean"] = k_mean

        if n_tokens >= 4:
            # Scale-invariant in-place normalization into [0, 1] prevents float32
            # squaring/4th-power overflow even up to float32 max (3.4e38).
            has_pos = k_max > eps
            inv_k_max = one_f32 / (k_max + eps)
            u = k_abs * inv_k_max[:, np.newaxis]
            u_mean = k_mean * inv_k_max
            u -= u_mean[:, np.newaxis]
            u *= u
            var = u.sum(axis=1) * inv_nt
            u *= u
            m4 = u.sum(axis=1) * inv_nt

            # Exact algebraic identity: E[u^2] = Var(u) + (E[u])^2 (zero extra matrix pass!).
            u_sq_mean = var + u_mean * u_mean
            energy_ratio = np.where(has_pos, one_f32 / (u_sq_mean + eps), one_f32)
            np.maximum(energy_ratio, one_f32, out=energy_ratio)
            np.log(energy_ratio, out=energy_ratio)
            feats["k_log_energy_ratio"] = energy_ratio

            feats["k_kurtosis"] = np.where(
                var > eps, m4 / (var * var + eps) - np.float32(3.0), zero_f32
            )

        if r_norms is not None:
            if isinstance(r_norms, np.ndarray) and r_norms.dtype == np.float32 and r_norms.ndim == 2:
                r2d = r_norms
            else:
                r2d = self._to_2d_norms(r_norms)
            if r2d.shape[0] != n_blocks:
                raise ValueError(
                    f"r_norms block count {r2d.shape[0]} != k_norms block count {n_blocks}"
                )
            r_abs = np.abs(r2d)
            r_max = r_abs.max(axis=1)
            r_bad = ~np.isfinite(r_max)
            if bool(r_bad.any()):
                nonfinite_mask |= r_bad
                r_abs = np.where(np.isfinite(r_abs), r_abs, zero_f32)
                r_max = r_abs.max(axis=1)
            r_tokens = r2d.shape[1]
            inv_rt = np.float32(1.0 / r_tokens)
            feats["r_norm_max"] = r_max
            feats["r_norm_mean"] = r_abs.sum(axis=1) * inv_rt
            if r_tokens >= 4:
                r_has_pos = r_max > eps
                inv_r_max = one_f32 / (r_max + eps)
                ur = r_abs * inv_r_max[:, np.newaxis]
                ur *= ur
                ur_sq_mean = ur.sum(axis=1) * inv_rt
                r_er = np.where(r_has_pos, one_f32 / (ur_sq_mean + eps), one_f32)
                np.maximum(r_er, one_f32, out=r_er)
                np.log(r_er, out=r_er)
                feats["r_log_energy_ratio"] = r_er

        return feats, n_tokens, nonfinite_mask

    def _compute_robust_stats(
        self,
        feats: dict[str, np.ndarray],
        n_tokens: int,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        medians: dict[str, float] = {}
        scales: dict[str, float] = {}
        kurt_floor = max(
            float(self.config.min_kurtosis_scale),
            math.sqrt(24.0 / max(n_tokens, 8)) * 0.5,
        )
        for name, vals in feats.items():
            subset = vals[valid_mask] if valid_mask is not None else vals
            med = float(np.median(subset))
            mad = float(np.median(np.abs(subset - med)))
            robust_sigma = 1.4826 * mad
            if name == "k_kurtosis":
                scale = max(robust_sigma, kurt_floor)
            elif name.endswith("_log_energy_ratio"):
                scale = max(robust_sigma, 0.08)
            else:
                scale = max(robust_sigma, self.config.min_scale_rel * abs(med), self.config.eps)
            medians[name] = med
            scales[name] = scale
        return medians, scales

    def fit(
        self,
        clean_k_norms: np.ndarray | Sequence[np.ndarray],
        clean_r_norms: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> KVPoisoningSentinel:
        """Calibrate robust median/MAD baselines from clean KV norm distributions."""
        feats, n_tokens, nonfinite_mask = self._extract_features(clean_k_norms, clean_r_norms)
        if next(iter(feats.values())).size == 0:
            raise ValueError("Cannot fit KVPoisoningSentinel on empty array.")
        if bool(nonfinite_mask.any()):
            raise ValueError("Cannot fit KVPoisoningSentinel on arrays containing NaN or Inf.")
        medians, scales = self._compute_robust_stats(feats, n_tokens)
        self._baseline_median = medians
        self._baseline_scale = scales
        self._baseline_keys = tuple(medians.keys())
        self._baseline_med_vec = np.array(
            [medians[k] for k in self._baseline_keys], dtype=np.float64
        )[:, np.newaxis]
        self._baseline_inv_scale_vec = np.array(
            [1.0 / scales[k] for k in self._baseline_keys], dtype=np.float64
        )[:, np.newaxis]
        return self

    def scan(
        self,
        k_norms: np.ndarray | Sequence[np.ndarray],
        *,
        r_norms: np.ndarray | Sequence[np.ndarray] | None = None,
        block_ids: Sequence[int] | None = None,
    ) -> PoisoningScanReport:
        """Score blocks for high-norm / heavy-tail / non-finite KV poisoning in `< 0.5 ms`."""
        t0 = time.perf_counter()
        is_empty = (
            (isinstance(k_norms, np.ndarray) and k_norms.size == 0)
            or (not isinstance(k_norms, np.ndarray) and len(k_norms) == 0)
        )
        if is_empty:
            return PoisoningScanReport(
                flagged_block_ids=(),
                scores={},
                channel_max_z={},
                threshold=float(self.config.z_threshold),
                n_blocks_scanned=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        feats, n_tokens, nonfinite_mask = self._extract_features(k_norms, r_norms)
        n_blocks = int(next(iter(feats.values())).shape[0])
        ids = (
            [int(b) for b in block_ids]
            if block_ids is not None
            else list(range(n_blocks))
        )
        if len(ids) != n_blocks:
            raise ValueError(f"block_ids length {len(ids)} != n_blocks {n_blocks}")

        has_nonfinite = bool(nonfinite_mask.any())
        thresh = float(self.config.z_threshold)

        # Ultra-fast vectorized fitted path: single matrix broadcast across all fitted channels.
        if (
            self.is_fitted
            and self._baseline_med_vec is not None
            and self._baseline_inv_scale_vec is not None
            and tuple(feats.keys()) == self._baseline_keys
        ):
            feat_mat = np.empty((len(self._baseline_keys), n_blocks), dtype=np.float64)
            for idx, name in enumerate(self._baseline_keys):
                feat_mat[idx] = feats[name]
            feat_mat -= self._baseline_med_vec
            feat_mat *= self._baseline_inv_scale_vec
            np.clip(feat_mat, 0.0, _SENTINEL_SCORE_CAP, out=feat_mat)
            if has_nonfinite:
                feat_mat[:, nonfinite_mask] = 0.0
            chan_max = feat_mat.max(axis=1)
            channel_max_z = dict(zip(self._baseline_keys, chan_max.tolist()))
            max_scores = feat_mat.max(axis=0)
        else:
            valid_mask = ~nonfinite_mask if has_nonfinite else None
            n_valid = int(np.sum(valid_mask)) if valid_mask is not None else n_blocks

            if self.is_fitted:
                assert self._baseline_median is not None and self._baseline_scale is not None
                medians = dict(self._baseline_median)
                scales = dict(self._baseline_scale)
                missing_feats = {name: vals for name, vals in feats.items() if name not in medians}
                if missing_feats and n_valid >= 2:
                    extra_med, extra_scale = self._compute_robust_stats(
                        missing_feats, n_tokens, valid_mask=valid_mask
                    )
                    medians.update(extra_med)
                    scales.update(extra_scale)
            else:
                if n_valid >= 2:
                    medians, scales = self._compute_robust_stats(
                        feats, n_tokens, valid_mask=valid_mask
                    )
                else:
                    medians, scales = {}, {}

            active_keys = [name for name in feats if name in medians]
            if active_keys:
                feat_mat = np.empty((len(active_keys), n_blocks), dtype=np.float64)
                med_vec = np.empty((len(active_keys), 1), dtype=np.float64)
                inv_vec = np.empty((len(active_keys), 1), dtype=np.float64)
                for idx, name in enumerate(active_keys):
                    feat_mat[idx] = feats[name]
                    med_vec[idx, 0] = medians[name]
                    inv_vec[idx, 0] = 1.0 / scales[name]
                feat_mat -= med_vec
                feat_mat *= inv_vec
                np.clip(feat_mat, 0.0, _SENTINEL_SCORE_CAP, out=feat_mat)
                if has_nonfinite:
                    feat_mat[:, nonfinite_mask] = 0.0
                channel_max_z = dict(zip(active_keys, feat_mat.max(axis=1).tolist()))
                max_scores = feat_mat.max(axis=0)
            else:
                channel_max_z = {}
                max_scores = np.zeros(n_blocks, dtype=np.float64)

        if has_nonfinite:
            nonfinite_score = max(_SENTINEL_SCORE_CAP, thresh * 1e4)
            max_scores[nonfinite_mask] = nonfinite_score
            channel_max_z["nonfinite_payload"] = nonfinite_score

        flagged_idx = np.flatnonzero(max_scores >= thresh)
        flagged = tuple(ids[int(i)] for i in flagged_idx)
        score_map = dict(zip(ids, max_scores.tolist()))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PoisoningScanReport(
            flagged_block_ids=flagged,
            scores=score_map,
            channel_max_z=channel_max_z,
            threshold=thresh,
            n_blocks_scanned=n_blocks,
            elapsed_ms=elapsed_ms,
        )


__all__ = [
    "KV_ATTESTATION_SCHEMA",
    "MerkleBlockLeaf",
    "MerkleProofStep",
    "MerkleCartridgeManifest",
    "MountedBlockRecord",
    "AttestationReport",
    "PoisoningSentinelConfig",
    "PoisoningScanReport",
    "KVPoisoningSentinel",
    "compute_cleartext_sha256",
    "compute_kv_payload_sha256",
    "compute_kv_norm_stats",
    "verify_merkle_proof",
    "sign_manifest",
    "verify_signature",
    "spot_check_mount_attestation",
    "compute_auroc",
    "TaintIntegrityError",
    "SealedTaintBlock",
    "seal_tainted_block",
    "open_tainted_block",
    "merge_taint_bits",
    "run_taint_integrity_self_test",
]
