"""Self-Editing Pre-RoPE `.kvlayer` Context API for KVHawk (v0.4.1, Zero-PyTorch CPU).

Implements inference-engine KV cache editing natively in Pre-RoPE `.kvlayer` space
(cf. NVIDIA arXiv:2611.34147) so mounting, pinning, dropping, paging, or rolling back
`.kvlayer` blocks is O(1) in pointer/epoch space with ``recomputed_tokens == 0``,
preserving both pinned base `.kvimage` prefix blocks and the active mutable tail
token sequence.

Supports optional per-tenant salted block hashing ``SHA256(tenant_salt || block_bytes)``
to prevent cross-tenant KV cache collision/hijacking (cf. HijackKV arXiv:2607.19957)
while remaining 100% backward-compatible when ``tenant_salt is None``.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from .system1_contracts import (
    DEFAULT_MAX_ERRATUM_TOKENS,
    VALID_ERRATUM_MODES,
    ErratumMode,
    ErratumPayload,
)

KV_CONTEXT_SCHEMA = "kvhawk.kv_context/v1"
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_ERRATUM_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_UNSET: Any = object()


class KVInvariantViolationError(RuntimeError):
    """Raised if a KV context operation violates prefix/suffix preservation invariants."""


class TenantIsolationError(PermissionError):
    """Raised when a cross-tenant `.kvimage` or `.kvlayer` access violates `tenant_salt` isolation."""


def compute_block_hash(block_bytes: bytes, tenant_salt: str | None = None) -> str:
    """Compute SHA-256 block digest with optional HijackKV tenant salting.

    When ``tenant_salt`` is ``None``, computes ``SHA256(block_bytes)`` (backward-compatible default).
    When ``tenant_salt`` is set, computes ``SHA256(tenant_salt.encode("utf-8") || block_bytes)``.
    """
    hasher = hashlib.sha256()
    if tenant_salt is not None:
        hasher.update(tenant_salt.encode("utf-8"))
    hasher.update(block_bytes)
    return hasher.hexdigest()


def _tenant_fingerprint(tenant_salt: str | None) -> str | None:
    """Non-reversible tag identifying a tenant salt without storing plaintext secrets."""
    if tenant_salt is None:
        return None
    return hashlib.sha256(b"kvhawk.tenant_tag\x00" + tenant_salt.encode("utf-8")).hexdigest()[:16]


def _tokenize_lexical(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


def _canonical_block_bytes(
    block_id: str,
    text: str,
    payload: bytes | None,
    metadata: Mapping[str, Any] | None,
) -> bytes:
    if payload is not None:
        return bytes(payload)
    canonical = json.dumps(
        {
            "block_id": str(block_id),
            "text": str(text),
            "metadata": dict(metadata or {}),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return canonical.encode("utf-8")


@dataclass(frozen=True)
class TombstoneErratumEntry:
    """Normalized `.kvlayer` tombstone record used to construct a bounded erratum tail."""

    block_id: int | str
    replacement_value: str = "REMOVED"
    commit_seq: int = 0
    layer_id: str = ""
    rel_path: str = ""


def _coerce_erratum_block_id(raw_id: int | str) -> tuple[int, str]:
    """Return `(numeric_block_id, display_label)` for `ErratumPayload`."""
    if isinstance(raw_id, bool):
        raise TypeError("block_id cannot be bool")
    if isinstance(raw_id, int):
        return int(raw_id), str(raw_id)
    label = str(raw_id).strip()
    if not label:
        raise ValueError("tombstone block_id must be non-empty")
    if label.lstrip("-").isdigit():
        return int(label), label
    # Deterministic positive 31-bit surrogate for symbolic block IDs (e.g. "auth_v1")
    surrogate = int(zlib.crc32(label.encode("utf-8")) & 0x7FFFFFFF)
    return surrogate, label


def extract_replacement_summary(text: str | None, *, rel_path: str = "", max_chars: int = 64) -> str:
    """Extract a compact single-line active value summary suitable for a `<= 32`-token erratum."""
    raw = str(text or "").strip()
    if not raw:
        return f"REMOVED ({rel_path})" if rel_path else "REMOVED"
    chosen = ""
    for line in raw.splitlines():
        stripped = " ".join(line.strip().split())
        if not stripped:
            continue
        if stripped.startswith(("#", "//", "/*", "*")) and len(raw.splitlines()) > 1:
            continue
        chosen = stripped
        break
    if not chosen:
        chosen = " ".join(raw.split())
    limit = max(8, int(max_chars))
    if len(chosen) > limit:
        chosen = chosen[:limit].rstrip()
    return chosen or "REMOVED"


def count_erratum_tokens(text: str, tokenizer: Any = None) -> int:
    """Count tokens using an optional tokenizer or a conservative Zero-PyTorch regex tokenizer."""
    if not text:
        return 0
    if tokenizer is not None:
        if hasattr(tokenizer, "encode"):
            try:
                toks = tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                toks = tokenizer.encode(text)
            return int(len(toks))
        if callable(tokenizer):
            out = tokenizer(text)
            return int(out) if isinstance(out, int) else int(len(out))
    return len(_ERRATUM_TOKEN_RE.findall(text))


_ERRATUM_VALUE_KEYS: tuple[str, ...] = (
    "replacement_value",
    "active_value",
    "new_value",
    "value",
    "summary",
    "replacement",
    "text",
)
_ERRATUM_SEQ_KEYS: tuple[str, ...] = (
    "commit_seq",
    "layer_epoch",
    "epoch",
    "commit_order",
    "order",
    "timestamp",
)


def _pick_first_present(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return default


def _clean_erratum_value(value: Any) -> str:
    if value is None:
        return "REMOVED"
    cleaned = " ".join(str(value).split()).strip()
    return cleaned if cleaned else "REMOVED"


def _format_single_erratum(mode: ErratumMode, label: str, value: Any) -> str:
    clean_val = _clean_erratum_value(value)
    if mode == "none":
        return ""
    if mode == "dry":
        return f"Note: block {label} updated to {clean_val}."
    return (
        f"[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK {label}: "
        f"TRUE/ACTIVE VALUE IS {clean_val}. IGNORE SUPERSEDED TEXT.]"
    )


def _truncate_text_hard(text: str, max_tokens: int, tokenizer: Any = None) -> str:
    """Strictly truncate `text` to `<= max_tokens` tokens."""
    if max_tokens <= 0 or not text:
        return ""
    if count_erratum_tokens(text, tokenizer=tokenizer) <= max_tokens:
        return text
    # First try slicing regex tokens preserving spacing
    matches = list(_ERRATUM_TOKEN_RE.finditer(text))
    if matches:
        end_idx = matches[min(len(matches), max_tokens) - 1].end()
        cand = text[:end_idx].rstrip()
        if count_erratum_tokens(cand, tokenizer=tokenizer) <= max_tokens:
            return cand
    # Binary search on character prefix for custom tokenizers
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip()
        if count_erratum_tokens(cand, tokenizer=tokenizer) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _fit_single_entry_to_budget(
    mode: ErratumMode,
    label: str,
    value: str,
    max_tokens: int,
    tokenizer: Any = None,
) -> tuple[str, bool]:
    """Format one erratum entry within `<= max_tokens`, shrinking `<val>` before cutting template."""
    full = _format_single_erratum(mode, label, value)
    if count_erratum_tokens(full, tokenizer=tokenizer) <= max_tokens:
        return full, False
    if max_tokens <= 0:
        return "", True

    clean_val = _clean_erratum_value(value)
    # Try binary search over prefix of value so the salient override wrapper remains intact
    lo, hi = 1, len(clean_val)
    best_wrapped = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        trimmed_val = clean_val[:mid].rstrip()
        if not trimmed_val:
            lo = mid + 1
            continue
        cand = _format_single_erratum(mode, label, trimmed_val)
        if count_erratum_tokens(cand, tokenizer=tokenizer) <= max_tokens:
            best_wrapped = cand
            lo = mid + 1
        else:
            hi = mid - 1
    if best_wrapped:
        return best_wrapped, True

    # Budget is smaller than the template overhead itself — hard-truncate the formatted string
    return _truncate_text_hard(full, max_tokens, tokenizer=tokenizer), True


def _normalize_tombstone_entries(tombstones: Any) -> list[tuple[int, str, str, float, int]]:
    """Normalize heterogeneous tombstone inputs into `(num_id, label, value, commit_seq, idx)`."""
    if not tombstones:
        return []

    raw_items: list[tuple[int | str, str, float | None, int]] = []
    if isinstance(tombstones, Mapping):
        for idx, (bid, val) in enumerate(tombstones.items()):
            if isinstance(val, Mapping):
                v_raw = _pick_first_present(val, _ERRATUM_VALUE_KEYS, default="REMOVED")
                seq_raw = _pick_first_present(val, _ERRATUM_SEQ_KEYS, default=None)
                raw_items.append((bid, _clean_erratum_value(v_raw), float(seq_raw) if seq_raw is not None else None, idx))
            else:
                raw_items.append((bid, _clean_erratum_value(val), None, idx))
    elif isinstance(tombstones, (set, frozenset)):
        # Deterministic ordering for unordered sets: higher numeric block_id treated as more recent
        ordered = sorted(tombstones, key=lambda x: (_coerce_erratum_block_id(x)[0], str(x)))
        for idx, bid in enumerate(ordered):
            raw_items.append((bid, "REMOVED", float(idx), idx))
    else:
        for idx, item in enumerate(tombstones):
            if isinstance(item, TombstoneErratumEntry):
                raw_items.append((item.block_id, _clean_erratum_value(item.replacement_value), float(item.commit_seq), idx))
            elif isinstance(item, Mapping):
                bid = item.get("block_id") if "block_id" in item else item.get("id")
                if bid is None:
                    raise ValueError(f"Tombstone mapping missing 'block_id': {item!r}")
                v_raw = _pick_first_present(item, _ERRATUM_VALUE_KEYS, default="REMOVED")
                seq_raw = _pick_first_present(item, _ERRATUM_SEQ_KEYS, default=None)
                raw_items.append((bid, _clean_erratum_value(v_raw), float(seq_raw) if seq_raw is not None else None, idx))
            elif isinstance(item, (tuple, list)):
                if len(item) == 2:
                    raw_items.append((item[0], _clean_erratum_value(item[1]), None, idx))
                elif len(item) >= 3:
                    raw_items.append((item[0], _clean_erratum_value(item[1]), float(item[2]), idx))
                elif len(item) == 1:
                    raw_items.append((item[0], "REMOVED", None, idx))
                else:
                    raise ValueError("Empty tombstone tuple")
            elif isinstance(item, (int, str)):
                raw_items.append((item, "REMOVED", None, idx))
            else:
                bid = getattr(item, "block_id", None)
                if bid is None:
                    raise TypeError(f"Unsupported tombstone entry type: {type(item).__name__}")
                v_raw = None
                for attr in ("replacement_value", "active_value", "new_value", "value", "summary"):
                    cand = getattr(item, attr, None)
                    if cand is not None:
                        v_raw = cand
                        break
                seq_raw = getattr(item, "commit_seq", None)
                raw_items.append((bid, _clean_erratum_value(v_raw), float(seq_raw) if seq_raw is not None else None, idx))

    normalized: list[tuple[int, str, str, float, int]] = []
    for bid, val, seq_opt, idx in raw_items:
        num_id, label = _coerce_erratum_block_id(bid)
        clean_val = _clean_erratum_value(val)
        eff_seq = float(seq_opt) if seq_opt is not None else float(idx)
        normalized.append((num_id, label, clean_val, eff_seq, idx))

    # Deterministic priority ordering: most recent `.kvlayer` commit first
    normalized.sort(key=lambda rec: (rec[3], rec[4], rec[0], rec[1]), reverse=True)

    # Deduplicate by label/num_id keeping only the most recent override
    deduped: list[tuple[int, str, str, float, int]] = []
    seen_keys: set[str] = set()
    for rec in normalized:
        key = rec[1]
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(rec)
    return deduped


def build_kvlayer_erratum(
    tombstones: Any,
    mode: ErratumMode = "salient",
    max_tokens: int = DEFAULT_MAX_ERRATUM_TOKENS,
    tokenizer: Any = None,
) -> ErratumPayload:
    """Build a bounded zero-CoT `.kvlayer` erratum tail per `arXiv:2606.17107`.

    Modes:
      - ``"none"``: empty erratum text (``token_count == 0``), preserving tombstoned IDs.
      - ``"dry"``: minimal dry note (``"Note: block <id> updated to <val>."``) A/B control.
      - ``"salient"``: explicit emphatic override framing for zero-CoT ``/v1/judge``:
        ``"[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK <id>: TRUE/ACTIVE VALUE IS <val>. IGNORE SUPERSEDED TEXT.]"``

    Strictly enforces ``token_count <= max_tokens`` (default ``32``) with deterministic
    priority ordering (most recent `.kvlayer` commit first), setting ``truncated=True``
    whenever entries or values are capped to stay within the token budget.
    """
    if mode not in VALID_ERRATUM_MODES:
        raise ValueError(f"Invalid erratum mode={mode!r}; expected one of {sorted(VALID_ERRATUM_MODES)}")
    budget = int(max_tokens)
    if budget < 0:
        raise ValueError(f"max_tokens must be >= 0, got {budget}")

    entries = _normalize_tombstone_entries(tombstones)
    tomb_ids = tuple(rec[0] for rec in entries)

    if not entries:
        return ErratumPayload(
            mode=mode,
            tombstoned_block_ids=(),
            text="",
            token_count=0,
            truncated=False,
        )

    if mode == "none":
        return ErratumPayload(
            mode="none",
            tombstoned_block_ids=tomb_ids,
            text="",
            token_count=0,
            truncated=False,
        )

    if budget == 0:
        return ErratumPayload(
            mode=mode,
            tombstoned_block_ids=tomb_ids,
            text="",
            token_count=0,
            truncated=True,
        )

    parts: list[str] = []
    truncated = False
    for idx, (_num_id, label, val, _seq, _orig) in enumerate(entries):
        formatted = _format_single_erratum(mode, label, val)
        candidate = " ".join(parts + [formatted]) if parts else formatted
        cand_tokens = count_erratum_tokens(candidate, tokenizer=tokenizer)
        if cand_tokens <= budget:
            parts.append(formatted)
            continue

        # Did not fit cleanly in remaining budget
        if not parts:
            # First (highest-priority) entry alone exceeds budget: trim value/text to fit
            fitted, _ = _fit_single_entry_to_budget(mode, label, val, budget, tokenizer=tokenizer)
            if fitted:
                parts.append(fitted)
            truncated = True
            if idx < len(entries) - 1:
                break
            break
        else:
            truncated = True
            break

    final_text = " ".join(parts)
    tok_count = count_erratum_tokens(final_text, tokenizer=tokenizer)
    if tok_count > budget:
        final_text = _truncate_text_hard(final_text, budget, tokenizer=tokenizer)
        tok_count = count_erratum_tokens(final_text, tokenizer=tokenizer)
        truncated = True

    return ErratumPayload(
        mode=mode,
        tombstoned_block_ids=tomb_ids,
        text=final_text,
        token_count=tok_count,
        truncated=truncated,
    )


@dataclass(frozen=True)
class KVBlock:
    """Immutable Pre-RoPE KV block descriptor inside a `.kvimage` or `.kvlayer`."""

    block_id: str
    text: str
    token_count: int = 0
    layer_origin: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    tenant_tag: str | None = None
    raw_bytes: bytes | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "text": self.text,
            "token_count": int(self.token_count),
            "layer_origin": self.layer_origin,
            "metadata": dict(self.metadata),
            "content_hash": self.content_hash,
            "tenant_tag": self.tenant_tag,
        }


def make_kv_block(
    block: KVBlock | Mapping[str, Any],
    *,
    layer_origin: str = "",
    tenant_salt: str | None = None,
) -> KVBlock:
    """Normalize a ``KVBlock`` or mapping into a hashed, tenant-aware ``KVBlock``."""
    if isinstance(block, KVBlock):
        bid = str(block.block_id or "").strip()
        if not bid:
            raise ValueError("KVBlock requires a non-empty 'block_id'")
        raw = block.raw_bytes
        if raw is None:
            raw = _canonical_block_bytes(bid, block.text, None, block.metadata)
        digest = compute_block_hash(raw, tenant_salt=tenant_salt)
        tok_count = block.token_count if block.token_count > 0 else max(1, len(_tokenize_lexical(block.text)))
        return KVBlock(
            block_id=bid,
            text=str(block.text),
            token_count=int(tok_count),
            layer_origin=block.layer_origin or layer_origin,
            metadata=dict(block.metadata),
            content_hash=digest,
            tenant_tag=_tenant_fingerprint(tenant_salt),
            raw_bytes=raw,
        )

    if not isinstance(block, Mapping):
        raise TypeError(f"Expected KVBlock or mapping, got {type(block).__name__}")
    block_id = str(block.get("block_id") or "").strip()
    if not block_id:
        raise ValueError("KVBlock requires a non-empty 'block_id'")
    text = str(block.get("text", ""))
    meta = dict(block.get("metadata") or {})
    raw_in = block.get("raw_bytes")
    if isinstance(raw_in, str):
        raw_bytes: bytes | None = raw_in.encode("utf-8")
    elif isinstance(raw_in, (bytes, bytearray)):
        raw_bytes = bytes(raw_in)
    else:
        raw_bytes = None
    canonical = _canonical_block_bytes(block_id, text, raw_bytes, meta)
    digest = compute_block_hash(canonical, tenant_salt=tenant_salt)
    tok_count_raw = block.get("token_count")
    tok_count = int(tok_count_raw) if tok_count_raw is not None and int(tok_count_raw) > 0 else max(
        1, len(_tokenize_lexical(text))
    )
    return KVBlock(
        block_id=block_id,
        text=text,
        token_count=tok_count,
        layer_origin=str(block.get("layer_origin") or layer_origin),
        metadata=meta,
        content_hash=digest,
        tenant_tag=_tenant_fingerprint(tenant_salt),
        raw_bytes=canonical,
    )


@dataclass(frozen=True)
class PinnedBlockRecord:
    """Immutable pinned prefix block entry protected from `.kvlayer` edits/rollbacks."""

    block: KVBlock
    source_kind: str  # "kvimage" or "kvlayer" or "explicit"
    pinned_at_prefix_epoch: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block.block_id,
            "content_hash": self.block.content_hash,
            "source_kind": self.source_kind,
            "pinned_at_prefix_epoch": self.pinned_at_prefix_epoch,
            "reason": self.reason,
            "tenant_tag": self.block.tenant_tag,
        }


@dataclass(frozen=True)
class MountedKVLayer:
    """A mounted Pre-RoPE `.kvlayer` overlay in the session."""

    layer_id: str
    blocks: tuple[KVBlock, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    layer_digest: str = ""
    tenant_tag: str | None = None
    mounted_at_epoch: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "n_blocks": len(self.blocks),
            "block_ids": [b.block_id for b in self.blocks],
            "metadata": dict(self.metadata),
            "layer_digest": self.layer_digest,
            "tenant_tag": self.tenant_tag,
            "mounted_at_epoch": self.mounted_at_epoch,
        }


@dataclass(frozen=True)
class RegisteredKVImage:
    """An immutable base `.kvimage` registered in the session for O(1) block paging."""

    image_id: str
    blocks: tuple[KVBlock, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    tenant_tag: str | None = None
    pinned: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "n_blocks": len(self.blocks),
            "block_ids": [b.block_id for b in self.blocks],
            "metadata": dict(self.metadata),
            "tenant_tag": self.tenant_tag,
            "pinned": self.pinned,
        }


@dataclass(frozen=True)
class KVCheckpoint:
    """O(1) immutable snapshot of the mounted `.kvlayer` overlay table (full or layer-scoped)."""

    checkpoint_id: str
    layer_order: tuple[str, ...]
    layers_snapshot: tuple[MountedKVLayer, ...]
    layer_epoch: int
    prefix_epoch: int
    tail_epoch: int
    scoped_layer_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at_s: float = field(default_factory=time.time)
    tombstones_snapshot: tuple[tuple[str, dict[str, Any]], ...] = ()
    tombstone_history_snapshot: tuple[tuple[str, tuple[dict[str, Any], ...]], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "layer_order": list(self.layer_order),
            "n_layers": len(self.layers_snapshot),
            "scoped_layer_id": self.scoped_layer_id,
            "layer_epoch": self.layer_epoch,
            "prefix_epoch": self.prefix_epoch,
            "tail_epoch": self.tail_epoch,
            "n_tombstones": len(self.tombstones_snapshot),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class InvariantStatus:
    """Explicit audit record proving prefix/suffix preservation and zero token recomputation."""

    ok: bool
    prefix_preserved: bool
    suffix_preserved: bool
    recomputed_tokens: int
    prefix_epoch: int
    layer_epoch: int
    tail_epoch: int
    pinned_block_ids: tuple[str, ...]
    tail_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pinned_block_ids"] = list(self.pinned_block_ids)
        return data


class KVContextSession:
    """Zero-PyTorch Pre-RoPE `.kvlayer` self-editing session manager.

    Maintains three strictly isolated regions:
    1. **Prefix (Pinned `.kvimage` & pinned blocks):** immutable base KV blocks whose
       IDs, digests, and ``prefix_epoch`` are never invalidated by `.kvlayer` edits.
    2. **Overlay Stack (`.kvlayer` layers):** O(1) mount / drop / checkpoint / rollback
       in Pre-RoPE block-pointer space (``recomputed_tokens == 0``).
    3. **Suffix (Active mutable tail token sequence):** current decode/prompt tail whose
       tokens, ``tail_digest``, and ``tail_epoch`` remain 100% valid across all `.kvlayer` edits.
    """

    def __init__(
        self,
        session_id: str = "default",
        *,
        active_tail_tokens: Sequence[str | int] | None = None,
        tenant_salt: str | None = None,
        workspace: Any | None = None,
    ) -> None:
        self.session_id = str(session_id)
        self._default_tenant_salt = tenant_salt
        self._workspace = workspace
        self._lock = threading.RLock()

        # Prefix state (pinned base .kvimage blocks + explicitly pinned blocks)
        self._kvimages: dict[str, RegisteredKVImage] = {}
        self._pinned_blocks: dict[str, PinnedBlockRecord] = {}
        self._prefix_epoch: int = 0

        # Overlay .kvlayer state (insertion-ordered dict for deterministic stacking)
        self._mounted_layers: dict[str, MountedKVLayer] = {}
        self._layer_epoch: int = 0

        # Tombstone & salient zero-CoT erratum state (arXiv:2606.17107)
        # `_tombstone_history[bid]` stores stacked layer overrides so dropping a newer layer
        # surfaces any surviving lower-layer tombstone instead of leaking the stale base block.
        self._tombstoned_blocks: dict[str, dict[str, Any]] = {}
        self._tombstone_history: dict[str, list[dict[str, Any]]] = {}
        self._erratum_seq: int = 0
        self._default_erratum_mode: ErratumMode = "salient"
        self._default_max_erratum_tokens: int = DEFAULT_MAX_ERRATUM_TOKENS
        self._active_erratum: ErratumPayload = ErratumPayload(
            mode="salient",
            tombstoned_block_ids=(),
            text="",
            token_count=0,
            truncated=False,
        )

        # O(1) checkpoints of mounted .kvlayer table
        self._checkpoints: dict[str, KVCheckpoint] = {}
        self._checkpoint_seq: int = 0

        # Active mutable tail token sequence (suffix)
        self._tail_tokens: tuple[str, ...] = tuple(str(t) for t in (active_tail_tokens or ()))
        self._tail_epoch: int = 0
        self._tail_digest: str = self._compute_tail_digest(self._tail_tokens)

        # Invariant accounting
        self._recomputed_tokens: int = 0
        self._edit_ops_count: int = 0

        # Record initial empty-stack checkpoint so callers can always roll back to baseline
        self._record_checkpoint("ckpt_0", metadata={"reason": "session_init"})

    @staticmethod
    def _compute_tail_digest(tokens: tuple[str, ...]) -> str:
        payload = json.dumps(list(tokens), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _effective_salt(self, tenant_salt: Any) -> str | None:
        return self._default_tenant_salt if tenant_salt is _UNSET else tenant_salt

    def _snapshot_prefix_and_suffix(self) -> tuple[dict[str, str], int, tuple[str, ...], str, int, int]:
        pinned_hashes = {bid: rec.block.content_hash for bid, rec in self._pinned_blocks.items()}
        return (
            pinned_hashes,
            self._prefix_epoch,
            self._tail_tokens,
            self._tail_digest,
            self._tail_epoch,
            self._recomputed_tokens,
        )

    def _assert_prefix_suffix_preserved(
        self,
        before: tuple[dict[str, str], int, tuple[str, ...], str, int, int],
        *,
        allow_prefix_growth: bool = False,
    ) -> InvariantStatus:
        pre_pinned, pre_prefix_epoch, pre_tail, pre_tail_digest, pre_tail_epoch, pre_recomp = before
        post_pinned = {bid: rec.block.content_hash for bid, rec in self._pinned_blocks.items()}

        if allow_prefix_growth:
            prefix_ok = all(post_pinned.get(bid) == h for bid, h in pre_pinned.items())
        else:
            prefix_ok = (post_pinned == pre_pinned) and (self._prefix_epoch == pre_prefix_epoch)

        suffix_ok = (
            self._tail_tokens == pre_tail
            and self._tail_digest == pre_tail_digest
            and self._tail_epoch == pre_tail_epoch
        )
        recomp_delta = self._recomputed_tokens - pre_recomp
        recomp_ok = (recomp_delta == 0) and (self._recomputed_tokens == 0)

        status = InvariantStatus(
            ok=prefix_ok and suffix_ok and recomp_ok,
            prefix_preserved=prefix_ok,
            suffix_preserved=suffix_ok,
            recomputed_tokens=self._recomputed_tokens,
            prefix_epoch=self._prefix_epoch,
            layer_epoch=self._layer_epoch,
            tail_epoch=self._tail_epoch,
            pinned_block_ids=tuple(self._pinned_blocks.keys()),
            tail_digest=self._tail_digest,
        )
        if not status.ok:
            raise KVInvariantViolationError(
                f"KV prefix/suffix invariant violated: prefix_ok={prefix_ok}, "
                f"suffix_ok={suffix_ok}, recomputed_tokens={self._recomputed_tokens}"
            )
        return status

    def _push_tombstone(self, bid: str, meta: dict[str, Any]) -> None:
        stack = self._tombstone_history.setdefault(bid, [])
        lid = meta.get("layer_id")
        if lid is not None:
            stack = [m for m in stack if m.get("layer_id") != lid]
        stack.append(dict(meta))
        self._tombstone_history[bid] = stack
        self._tombstoned_blocks[bid] = stack[-1]

    def _prune_tombstones_for_layer(self, lid: str) -> None:
        for bid in list(self._tombstone_history.keys()):
            kept = [m for m in self._tombstone_history[bid] if m.get("layer_id") != lid]
            if kept:
                self._tombstone_history[bid] = kept
                self._tombstoned_blocks[bid] = kept[-1]
            else:
                self._tombstone_history.pop(bid, None)
                self._tombstoned_blocks.pop(bid, None)
        # Also sweep any direct entry lacking history
        for bid in list(self._tombstoned_blocks.keys()):
            if bid not in self._tombstone_history and self._tombstoned_blocks[bid].get("layer_id") == lid:
                self._tombstoned_blocks.pop(bid, None)

    def _assert_tombstone_tenant_allowed(self, bid: str, req_tag: str | None) -> None:
        if bid in self._pinned_blocks and self._pinned_blocks[bid].block.tenant_tag != req_tag:
            raise TenantIsolationError(
                f"Cannot tombstone block {bid!r} owned by tenant_tag="
                f"{self._pinned_blocks[bid].block.tenant_tag!r} under tenant_tag={req_tag!r}"
            )
        for img in self._kvimages.values():
            if img.tenant_tag != req_tag and any(b.block_id == bid for b in img.blocks):
                raise TenantIsolationError(
                    f"Cannot tombstone block {bid!r} in .kvimage {img.image_id!r} under mismatched tenant_salt"
                )
        for mounted in self._mounted_layers.values():
            if mounted.tenant_tag != req_tag and any(b.block_id == bid for b in mounted.blocks):
                raise TenantIsolationError(
                    f"Cannot tombstone block {bid!r} in layer {mounted.layer_id!r} under mismatched tenant_salt"
                )

    def _record_checkpoint(
        self,
        checkpoint_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        scoped_layer_id: str | None = None,
    ) -> KVCheckpoint:
        if checkpoint_id is None:
            self._checkpoint_seq += 1
            ckpt_id = f"ckpt_{self._checkpoint_seq}"
            while ckpt_id in self._checkpoints:
                self._checkpoint_seq += 1
                ckpt_id = f"ckpt_{self._checkpoint_seq}"
        else:
            ckpt_id = str(checkpoint_id).strip()
            if not ckpt_id:
                raise ValueError("checkpoint_id must be a non-empty string")
        scoped_lid = str(scoped_layer_id).strip() if scoped_layer_id is not None else None
        if scoped_lid is not None:
            if not scoped_lid:
                raise ValueError("scoped_layer_id must be a non-empty string when provided")
            if scoped_lid in self._mounted_layers:
                layer_order = (scoped_lid,)
                layers_snap = (self._mounted_layers[scoped_lid],)
            else:
                layer_order = ()
                layers_snap = ()
        else:
            layer_order = tuple(self._mounted_layers.keys())
            layers_snap = tuple(self._mounted_layers.values())
        tomb_snap = tuple(
            (bid, dict(meta))
            for bid, meta in self._tombstoned_blocks.items()
        )
        tomb_hist_snap = tuple(
            (bid, tuple(dict(m) for m in stack))
            for bid, stack in self._tombstone_history.items()
        )
        ckpt = KVCheckpoint(
            checkpoint_id=ckpt_id,
            layer_order=layer_order,
            layers_snapshot=layers_snap,
            layer_epoch=self._layer_epoch,
            prefix_epoch=self._prefix_epoch,
            tail_epoch=self._tail_epoch,
            scoped_layer_id=scoped_lid,
            metadata=dict(metadata or {}),
            tombstones_snapshot=tomb_snap,
            tombstone_history_snapshot=tomb_hist_snap,
        )
        self._checkpoints[ckpt_id] = ckpt
        return ckpt

    # ------------------------------------------------------------------
    # Base .kvimage & Active Tail Management
    # ------------------------------------------------------------------

    def register_kvimage(
        self,
        image_id: str,
        blocks: Sequence[KVBlock | Mapping[str, Any]],
        *,
        metadata: Mapping[str, Any] | None = None,
        tenant_salt: str | None = _UNSET,
        pin_blocks: bool = True,
    ) -> dict[str, Any]:
        """Register an immutable base `.kvimage` and optionally pin all its prefix blocks."""
        with self._lock:
            img_id = str(image_id or "").strip()
            if not img_id:
                raise ValueError("image_id must be non-empty")
            eff_salt = self._effective_salt(tenant_salt)
            req_tag = _tenant_fingerprint(eff_salt)
            existing_img = self._kvimages.get(img_id)
            if existing_img is not None and existing_img.tenant_tag != req_tag:
                raise TenantIsolationError(
                    f"Cannot overwrite .kvimage {img_id!r} owned by tenant_tag={existing_img.tenant_tag!r} "
                    f"with tenant_tag={req_tag!r}"
                )
            norm_blocks = tuple(
                make_kv_block(b, layer_origin=f"kvimage:{img_id}", tenant_salt=eff_salt)
                for b in blocks
            )

            # Atomic pre-validation BEFORE mutating prefix state so failed calls leave zero corruption
            seen_in_image: dict[str, str] = {}
            for blk in norm_blocks:
                prev_h = seen_in_image.get(blk.block_id)
                if prev_h is not None and prev_h != blk.content_hash:
                    raise KVInvariantViolationError(
                        f"Conflicting duplicate block_id {blk.block_id!r} inside .kvimage {img_id!r}"
                    )
                seen_in_image[blk.block_id] = blk.content_hash
                if pin_blocks and blk.block_id in self._pinned_blocks:
                    existing_pin = self._pinned_blocks[blk.block_id]
                    if existing_pin.block.tenant_tag != blk.tenant_tag:
                        raise TenantIsolationError(
                            f"Cannot re-pin block {blk.block_id!r} owned by another tenant"
                        )
                    if existing_pin.block.content_hash != blk.content_hash:
                        raise KVInvariantViolationError(
                            f"Cannot overwrite immutable pinned block {blk.block_id!r} with differing content_hash"
                        )

            before = self._snapshot_prefix_and_suffix()
            img = RegisteredKVImage(
                image_id=img_id,
                blocks=norm_blocks,
                metadata=dict(metadata or {}),
                tenant_tag=req_tag,
                pinned=bool(pin_blocks),
            )
            self._kvimages[img_id] = img
            if pin_blocks:
                added_any = False
                for blk in norm_blocks:
                    if blk.block_id not in self._pinned_blocks:
                        if not added_any:
                            self._prefix_epoch += 1
                            added_any = True
                        self._pinned_blocks[blk.block_id] = PinnedBlockRecord(
                            block=blk,
                            source_kind="kvimage",
                            pinned_at_prefix_epoch=self._prefix_epoch,
                            reason=f"base_kvimage:{img_id}",
                        )
            inv = self._assert_prefix_suffix_preserved(before, allow_prefix_growth=True)
            return {
                "ok": True,
                "image_id": img_id,
                "n_blocks": len(norm_blocks),
                "pinned": bool(pin_blocks),
                "tenant_tag": img.tenant_tag,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_epoch": inv.prefix_epoch,
                "tail_epoch": inv.tail_epoch,
            }

    def set_active_tail(self, tokens: Sequence[str | int]) -> dict[str, Any]:
        """Set the active mutable tail token sequence explicitly (advances `tail_epoch`)."""
        with self._lock:
            self._tail_tokens = tuple(str(t) for t in tokens)
            self._tail_epoch += 1
            self._tail_digest = self._compute_tail_digest(self._tail_tokens)
            return {
                "ok": True,
                "tail_len": len(self._tail_tokens),
                "tail_epoch": self._tail_epoch,
                "tail_digest": self._tail_digest,
            }

    def append_tail_tokens(self, tokens: Sequence[str | int]) -> dict[str, Any]:
        """Append decode tokens to the active mutable tail sequence."""
        with self._lock:
            self._tail_tokens = self._tail_tokens + tuple(str(t) for t in tokens)
            self._tail_epoch += 1
            self._tail_digest = self._compute_tail_digest(self._tail_tokens)
            return {
                "ok": True,
                "tail_len": len(self._tail_tokens),
                "tail_epoch": self._tail_epoch,
                "tail_digest": self._tail_digest,
            }

    def get_active_tail(self) -> tuple[str, ...]:
        """Return the active mutable tail token sequence."""
        with self._lock:
            return self._tail_tokens

    def checkpoint_kvlayer(
        self,
        checkpoint_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        scoped_layer_id: str | None = None,
    ) -> dict[str, Any]:
        """Create an O(1) immutable checkpoint of the current `.kvlayer` overlay stack (or one scoped layer)."""
        with self._lock:
            before = self._snapshot_prefix_and_suffix()
            ckpt = self._record_checkpoint(
                checkpoint_id=checkpoint_id,
                metadata=metadata,
                scoped_layer_id=scoped_layer_id,
            )
            inv = self._assert_prefix_suffix_preserved(before)
            out = ckpt.to_dict()
            out.update(
                {
                    "ok": True,
                    "recomputed_tokens": inv.recomputed_tokens,
                    "prefix_preserved": inv.prefix_preserved,
                    "suffix_preserved": inv.suffix_preserved,
                }
            )
            return out

    def get_checkpoint(self, checkpoint_id: str) -> KVCheckpoint:
        with self._lock:
            if checkpoint_id not in self._checkpoints:
                raise KeyError(f"Unknown checkpoint_id: {checkpoint_id!r}")
            return self._checkpoints[checkpoint_id]

    # ------------------------------------------------------------------
    # Model-Callable Pre-RoPE KV Context Editing Verbs
    # ------------------------------------------------------------------

    def mount_kvlayer(
        self,
        layer_id: str,
        blocks: Sequence[KVBlock | Mapping[str, Any]],
        *,
        metadata: Mapping[str, Any] | None = None,
        tenant_salt: str | None = _UNSET,
        checkpoint_id: str | None = None,
        scoped_checkpoint: bool = False,
        create_checkpoint: bool = True,
    ) -> dict[str, Any]:
        """Mount or replace a `.kvlayer` overlay in O(1) Pre-RoPE pointer space."""
        with self._lock:
            lid = str(layer_id or "").strip()
            if not lid:
                raise ValueError("layer_id must be non-empty")

            eff_salt = self._effective_salt(tenant_salt)
            req_tag = _tenant_fingerprint(eff_salt)
            existing_layer = self._mounted_layers.get(lid)
            if existing_layer is not None and existing_layer.tenant_tag != req_tag:
                raise TenantIsolationError(
                    f"Cannot overwrite mounted .kvlayer {lid!r} owned by tenant_tag={existing_layer.tenant_tag!r} "
                    f"with tenant_tag={req_tag!r}"
                )
            before = self._snapshot_prefix_and_suffix()

            norm_blocks = tuple(
                make_kv_block(b, layer_origin=f"kvlayer:{lid}", tenant_salt=eff_salt)
                for b in blocks
            )
            layer_hasher = hashlib.sha256()
            if eff_salt is not None:
                layer_hasher.update(eff_salt.encode("utf-8"))
            layer_hasher.update(lid.encode("utf-8"))
            for blk in norm_blocks:
                layer_hasher.update(b"\x00")
                layer_hasher.update(blk.content_hash.encode("ascii"))
            layer_digest = layer_hasher.hexdigest()

            self._layer_epoch += 1
            self._edit_ops_count += 1
            layer = MountedKVLayer(
                layer_id=lid,
                blocks=norm_blocks,
                metadata=dict(metadata or {}),
                layer_digest=layer_digest,
                tenant_tag=req_tag,
                mounted_at_epoch=self._layer_epoch,
            )
            self._mounted_layers[lid] = layer
            ckpt_id: str | None = None
            if create_checkpoint:
                ckpt = self._record_checkpoint(
                    checkpoint_id=checkpoint_id,
                    metadata={"op": "mount_kvlayer", "layer_id": lid},
                    scoped_layer_id=lid if scoped_checkpoint else None,
                )
                ckpt_id = ckpt.checkpoint_id
            inv = self._assert_prefix_suffix_preserved(before)
            return {
                "ok": True,
                "op": "mount_kvlayer",
                "layer_id": lid,
                "n_blocks": len(norm_blocks),
                "block_ids": [b.block_id for b in norm_blocks],
                "block_hashes": {b.block_id: b.content_hash for b in norm_blocks},
                "layer_digest": layer_digest,
                "tenant_tag": layer.tenant_tag,
                "checkpoint_id": ckpt_id,
                "scoped_checkpoint": bool(scoped_checkpoint and create_checkpoint),
                "layer_epoch": inv.layer_epoch,
                "prefix_epoch": inv.prefix_epoch,
                "tail_epoch": inv.tail_epoch,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_preserved": inv.prefix_preserved,
                "suffix_preserved": inv.suffix_preserved,
            }

    def pin_block(
        self,
        block_id: str,
        *,
        block: KVBlock | Mapping[str, Any] | None = None,
        reason: str = "pinned",
        metadata: Mapping[str, Any] | None = None,
        tenant_salt: str | None = _UNSET,
    ) -> dict[str, Any]:
        """Pin a block into the immutable prefix set so `.kvlayer` drops/rollbacks never evict it."""
        with self._lock:
            bid = str(block_id or "").strip()
            if not bid:
                raise ValueError("block_id must be non-empty")

            eff_salt = self._effective_salt(tenant_salt)
            req_tag = _tenant_fingerprint(eff_salt)
            before = self._snapshot_prefix_and_suffix()

            already_pinned = bid in self._pinned_blocks
            if already_pinned:
                rec = self._pinned_blocks[bid]
                if rec.block.tenant_tag != req_tag:
                    raise TenantIsolationError(
                        f"Cannot access pinned block {bid!r} owned by tenant_tag={rec.block.tenant_tag!r} "
                        f"under tenant_tag={req_tag!r}"
                    )
                inv = self._assert_prefix_suffix_preserved(before)
                return {
                    "ok": True,
                    "op": "pin_block",
                    "block_id": bid,
                    "already_pinned": True,
                    "content_hash": rec.block.content_hash,
                    "source_kind": rec.source_kind,
                    "tenant_tag": rec.block.tenant_tag,
                    "prefix_epoch": inv.prefix_epoch,
                    "layer_epoch": inv.layer_epoch,
                    "tail_epoch": inv.tail_epoch,
                    "recomputed_tokens": inv.recomputed_tokens,
                    "prefix_preserved": inv.prefix_preserved,
                    "suffix_preserved": inv.suffix_preserved,
                }

            resolved_block: KVBlock | None = None
            source_kind = "explicit"

            # 1. Look up in registered base .kvimages
            for img in self._kvimages.values():
                for blk in img.blocks:
                    if blk.block_id == bid:
                        if img.tenant_tag != req_tag:
                            raise TenantIsolationError(
                                f"Cannot pin block {bid!r} from image {img.image_id!r} under mismatched tenant_salt"
                            )
                        resolved_block = blk
                        source_kind = "kvimage"
                        break
                if resolved_block is not None:
                    break

            # 2. Look up in currently mounted .kvlayers (top-down)
            if resolved_block is None:
                for layer in reversed(list(self._mounted_layers.values())):
                    for blk in layer.blocks:
                        if blk.block_id == bid:
                            if layer.tenant_tag != req_tag:
                                raise TenantIsolationError(
                                    f"Cannot pin block {bid!r} from layer {layer.layer_id!r} under mismatched tenant_salt"
                                )
                            resolved_block = blk
                            source_kind = "kvlayer"
                            break
                    if resolved_block is not None:
                        break

            # 3. Explicit block payload supplied
            if resolved_block is None and block is not None:
                if isinstance(block, Mapping):
                    merged = dict(block)
                    merged.setdefault("block_id", bid)
                    if metadata:
                        merged_meta = dict(merged.get("metadata") or {})
                        merged_meta.update(metadata)
                        merged["metadata"] = merged_meta
                    resolved_block = make_kv_block(merged, layer_origin="pinned", tenant_salt=eff_salt)
                else:
                    resolved_block = make_kv_block(block, layer_origin="pinned", tenant_salt=eff_salt)
                source_kind = "explicit"

            if resolved_block is None:
                raise KeyError(f"Unknown block_id {bid!r}: not found in registered .kvimages or mounted .kvlayers")

            self._prefix_epoch += 1
            self._edit_ops_count += 1
            rec = PinnedBlockRecord(
                block=resolved_block,
                source_kind=source_kind,
                pinned_at_prefix_epoch=self._prefix_epoch,
                reason=str(reason or "pinned"),
            )
            self._pinned_blocks[bid] = rec
            inv = self._assert_prefix_suffix_preserved(before, allow_prefix_growth=True)
            return {
                "ok": True,
                "op": "pin_block",
                "block_id": bid,
                "already_pinned": False,
                "content_hash": rec.block.content_hash,
                "source_kind": source_kind,
                "tenant_tag": rec.block.tenant_tag,
                "prefix_epoch": inv.prefix_epoch,
                "layer_epoch": inv.layer_epoch,
                "tail_epoch": inv.tail_epoch,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_preserved": inv.prefix_preserved,
                "suffix_preserved": inv.suffix_preserved,
            }

    def drop_kvlayer(self, layer_id: str, *, tenant_salt: str | None = _UNSET) -> dict[str, Any]:
        """Drop a mounted `.kvlayer` in O(1) while preserving pinned blocks and active tail."""
        with self._lock:
            lid = str(layer_id or "").strip()
            if lid not in self._mounted_layers:
                raise KeyError(f"Unknown mounted layer_id: {lid!r}")

            eff_salt = self._effective_salt(tenant_salt)
            req_tag = _tenant_fingerprint(eff_salt)
            existing = self._mounted_layers[lid]
            if existing.tenant_tag != req_tag:
                raise TenantIsolationError(
                    f"Cannot drop mounted .kvlayer {lid!r} owned by tenant_tag={existing.tenant_tag!r} "
                    f"under tenant_tag={req_tag!r}"
                )

            before = self._snapshot_prefix_and_suffix()
            removed = self._mounted_layers.pop(lid)
            preserved_pinned = [b.block_id for b in removed.blocks if b.block_id in self._pinned_blocks]
            dropped_unpinned = [b.block_id for b in removed.blocks if b.block_id not in self._pinned_blocks]
            # Prune tombstones owned by the dropped delta layer, resurfacing any surviving lower-layer tombstones
            self._prune_tombstones_for_layer(lid)
            self._active_erratum = self.build_active_erratum(
                mode=self._default_erratum_mode,
                max_tokens=self._default_max_erratum_tokens,
            )

            self._layer_epoch += 1
            self._edit_ops_count += 1
            ckpt = self._record_checkpoint(metadata={"op": "drop_kvlayer", "layer_id": lid})
            inv = self._assert_prefix_suffix_preserved(before)
            return {
                "ok": True,
                "op": "drop_kvlayer",
                "layer_id": lid,
                "dropped_block_ids": dropped_unpinned,
                "preserved_pinned_block_ids": preserved_pinned,
                "remaining_layers": list(self._mounted_layers.keys()),
                "checkpoint_id": ckpt.checkpoint_id,
                "layer_epoch": inv.layer_epoch,
                "prefix_epoch": inv.prefix_epoch,
                "tail_epoch": inv.tail_epoch,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_preserved": inv.prefix_preserved,
                "suffix_preserved": inv.suffix_preserved,
            }

    def rollback_kvlayer(self, checkpoint_id: str) -> dict[str, Any]:
        """O(1) rollback of the `.kvlayer` overlay table (or scoped layer) to a prior checkpoint.

        Pinned base `.kvimage` blocks and the active mutable tail token sequence remain
        100% valid with ``recomputed_tokens == 0``.
        """
        with self._lock:
            ckpt_id = str(checkpoint_id or "").strip()
            if ckpt_id not in self._checkpoints:
                raise KeyError(f"Unknown checkpoint_id: {ckpt_id!r}")

            before = self._snapshot_prefix_and_suffix()
            ckpt = self._checkpoints[ckpt_id]
            prev_layers = list(self._mounted_layers.keys())

            if ckpt.scoped_layer_id is not None:
                # O(1) scoped layer restore — leaves all sibling mounted layers untouched
                if ckpt.layers_snapshot:
                    saved_layer = ckpt.layers_snapshot[0]
                    self._mounted_layers[ckpt.scoped_layer_id] = saved_layer
                else:
                    self._mounted_layers.pop(ckpt.scoped_layer_id, None)
                # Prune tombstones owned by the rolled-back scoped layer, then restore its checkpointed ones
                self._prune_tombstones_for_layer(ckpt.scoped_layer_id)
                if ckpt.tombstone_history_snapshot:
                    for bid, stack_snap in ckpt.tombstone_history_snapshot:
                        for meta in stack_snap:
                            if meta.get("layer_id") == ckpt.scoped_layer_id:
                                self._push_tombstone(bid, dict(meta))
                else:
                    for bid, meta in ckpt.tombstones_snapshot:
                        if meta.get("layer_id") == ckpt.scoped_layer_id:
                            self._push_tombstone(bid, dict(meta))
            else:
                # O(1) pointer swap of mounted overlay dict & tombstone stack from immutable checkpoint
                self._mounted_layers = {layer.layer_id: layer for layer in ckpt.layers_snapshot}
                if ckpt.tombstone_history_snapshot:
                    self._tombstone_history = {
                        bid: [dict(m) for m in stack_snap]
                        for bid, stack_snap in ckpt.tombstone_history_snapshot
                        if stack_snap
                    }
                    self._tombstoned_blocks = {
                        bid: stack[-1]
                        for bid, stack in self._tombstone_history.items()
                        if stack
                    }
                else:
                    self._tombstoned_blocks = {bid: dict(meta) for bid, meta in ckpt.tombstones_snapshot}
                    self._tombstone_history = {
                        bid: [dict(meta)] for bid, meta in self._tombstoned_blocks.items()
                    }
            self._active_erratum = self.build_active_erratum(
                mode=self._default_erratum_mode,
                max_tokens=self._default_max_erratum_tokens,
            )
            self._layer_epoch += 1
            self._edit_ops_count += 1

            inv = self._assert_prefix_suffix_preserved(before)
            return {
                "ok": True,
                "op": "rollback_kvlayer",
                "checkpoint_id": ckpt_id,
                "scoped_layer_id": ckpt.scoped_layer_id,
                "previous_layers": prev_layers,
                "restored_layers": list(self._mounted_layers.keys()),
                "restored_from_layer_epoch": ckpt.layer_epoch,
                "layer_epoch": inv.layer_epoch,
                "prefix_epoch": inv.prefix_epoch,
                "tail_epoch": inv.tail_epoch,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_preserved": inv.prefix_preserved,
                "suffix_preserved": inv.suffix_preserved,
            }

    def page_from_kvimage(
        self,
        image_id: str,
        query: str,
        *,
        top_k: int = 4,
        tenant_salt: str | None = _UNSET,
        mount_as_layer: str | None = None,
    ) -> dict[str, Any]:
        """Page top-K Pre-RoPE blocks from a `.kvimage` into an overlay `.kvlayer` with 0 recomputation."""
        with self._lock:
            img_id = str(image_id or "").strip()
            if not img_id:
                raise ValueError("image_id must be non-empty")
            k = max(1, int(top_k))
            eff_salt = self._effective_salt(tenant_salt)
            req_tenant_tag = _tenant_fingerprint(eff_salt)
            before = self._snapshot_prefix_and_suffix()

            scored_hits: list[tuple[float, KVBlock]] = []
            if img_id in self._kvimages:
                img = self._kvimages[img_id]
                if img.tenant_tag != req_tenant_tag:
                    raise TenantIsolationError(
                        f"Tenant salt mismatch accessing .kvimage {img_id!r} "
                        f"(expected tag={img.tenant_tag!r}, got tag={req_tenant_tag!r})"
                    )
                # Zero stale block leaks: never page tombstoned base blocks from .kvimage
                live_blocks = [blk for blk in img.blocks if blk.block_id not in self._tombstoned_blocks]
                scored_hits = self._score_blocks_lexical(live_blocks, query, top_k=k)
            elif self._workspace is not None and hasattr(self._workspace, "locate"):
                # Fallback to attached KVHawkWorkspace namespace/archive search (Zero-PyTorch CPU)
                ws_res = self._workspace.locate(query, top_k=k, namespace=None if img_id == "default" else img_id)
                hits_raw = ws_res.get("hits") or []
                for h in hits_raw[:k]:
                    bid = f"ws:{h.get('block_id', '0')}"
                    blk = make_kv_block(
                        {
                            "block_id": bid,
                            "text": str(h.get("text", "")),
                            "metadata": {
                                "rel_path": h.get("rel_path", ""),
                                "line_start": h.get("line_start"),
                                "line_end": h.get("line_end"),
                                "source_image": img_id,
                            },
                        },
                        layer_origin=f"kvimage:{img_id}",
                        tenant_salt=eff_salt,
                    )
                    scored_hits.append((float(h.get("score", 1.0)), blk))
            else:
                raise KeyError(f"Unknown .kvimage {img_id!r}")

            paged_blocks = [blk for _, blk in scored_hits]
            target_layer = mount_as_layer or f"paged::{img_id}::{self._layer_epoch + 1}"

            # Mount paged blocks as a Pre-RoPE overlay layer without disturbing prefix or suffix
            mount_res = self.mount_kvlayer(
                target_layer,
                paged_blocks,
                metadata={"source_image": img_id, "query": str(query), "top_k": k},
                tenant_salt=eff_salt,
            )
            inv = self._assert_prefix_suffix_preserved(before)
            return {
                "ok": True,
                "op": "page_from_kvimage",
                "image_id": img_id,
                "query": str(query),
                "top_k": k,
                "mounted_layer_id": target_layer,
                "checkpoint_id": mount_res["checkpoint_id"],
                "tenant_tag": req_tenant_tag,
                "hits": [
                    {
                        "block_id": blk.block_id,
                        "score": round(score, 6),
                        "content_hash": blk.content_hash,
                        "text": blk.text,
                        "metadata": dict(blk.metadata),
                    }
                    for score, blk in scored_hits
                ],
                "n_paged_blocks": len(paged_blocks),
                "layer_epoch": inv.layer_epoch,
                "prefix_epoch": inv.prefix_epoch,
                "tail_epoch": inv.tail_epoch,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_preserved": inv.prefix_preserved,
                "suffix_preserved": inv.suffix_preserved,
            }

    @staticmethod
    def _score_blocks_lexical(
        blocks: Sequence[KVBlock],
        query: str,
        *,
        top_k: int,
    ) -> list[tuple[float, KVBlock]]:
        if not blocks:
            return []
        q_tokens = _tokenize_lexical(query)
        q_set = set(q_tokens)
        q_lower = str(query or "").strip().lower()

        # Document frequency for IDF weighting
        doc_tokens: list[list[str]] = []
        df: dict[str, int] = {}
        for blk in blocks:
            meta_txt = " ".join(str(v) for v in blk.metadata.values())
            toks = _tokenize_lexical(f"{blk.block_id} {blk.text} {meta_txt}")
            doc_tokens.append(toks)
            for t in set(toks):
                df[t] = df.get(t, 0) + 1

        n_docs = max(1, len(blocks))
        avg_dl = sum(len(t) for t in doc_tokens) / n_docs or 1.0
        k1 = 1.2
        b_param = 0.75

        scored: list[tuple[float, int, KVBlock]] = []
        for idx, (blk, toks) in enumerate(zip(blocks, doc_tokens)):
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            dl = len(toks) or 1
            score = 0.0
            for qt in q_set:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                idf = math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                denom = freq + k1 * (1.0 - b_param + b_param * (dl / avg_dl))
                score += idf * (freq * (k1 + 1.0)) / denom
            if q_lower and q_lower in blk.text.lower():
                score += 2.0
            if q_lower and q_lower == blk.block_id.lower():
                score += 4.0
            scored.append((score, -idx, blk))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        # Keep positive matches first; if none matched lexically, fall back to top_k deterministic order
        positive = [(s, blk) for s, _, blk in scored if s > 0.0]
        if positive:
            return positive[:top_k]
        return [(s, blk) for s, _, blk in scored[:top_k]]

    # ------------------------------------------------------------------
    # Salient Zero-CoT `.kvlayer` Tombstones & Erratum Tail (arXiv:2606.17107)
    # ------------------------------------------------------------------

    def is_tombstoned(self, block_id: str | int) -> bool:
        """Return True if `block_id` has been tombstoned in the active `.kvlayer` mask."""
        with self._lock:
            return str(block_id).strip() in self._tombstoned_blocks

    def tombstone_block(
        self,
        block_id: str | int,
        *,
        replacement_value: Any = None,
        replacement_block: KVBlock | Mapping[str, Any] | None = None,
        layer_id: str | None = None,
        erratum_mode: ErratumMode | None = None,
        max_erratum_tokens: int | None = None,
        tenant_salt: str | None = _UNSET,
    ) -> dict[str, Any]:
        """Tombstone a block in O(1) and refresh the bounded `<= 32`-token salient erratum tail.

        Base `.kvimage` prefix hashes and active mutable tail tokens remain untouched
        (`recomputed_tokens == 0`), while all active reads (`active_block_ids`, `active_blocks`,
        `page_from_kvimage`) strictly exclude the tombstoned block (`0` stale block leaks).
        """
        with self._lock:
            bid = str(block_id).strip()
            if not bid:
                raise ValueError("block_id must be non-empty")

            eff_salt = self._effective_salt(tenant_salt)
            req_tag = _tenant_fingerprint(eff_salt)
            self._assert_tombstone_tenant_allowed(bid, req_tag)

            # Pre-build replacement block before mutating any epochs so failures are atomic
            rep_blk: KVBlock | None = None
            val_summary = replacement_value
            target_lid: str | None = str(layer_id).strip() if layer_id is not None else None
            if replacement_block is not None:
                rep_blk = make_kv_block(
                    replacement_block, layer_origin="kvlayer:tombstone_replace", tenant_salt=eff_salt
                )
                if val_summary is None:
                    val_summary = extract_replacement_summary(rep_blk.text)
                if not target_lid:
                    target_lid = f"delta::tombstone::{bid}::{self._erratum_seq + 1}"
                existing_layer = self._mounted_layers.get(target_lid)
                if existing_layer is not None and existing_layer.tenant_tag != req_tag:
                    raise TenantIsolationError(
                        f"Cannot overwrite mounted .kvlayer {target_lid!r} owned by "
                        f"tenant_tag={existing_layer.tenant_tag!r} under tenant_tag={req_tag!r}"
                    )

            before = self._snapshot_prefix_and_suffix()
            replacement_layer_id: str | None = None
            if rep_blk is not None and target_lid is not None:
                self.mount_kvlayer(
                    target_lid,
                    [rep_blk],
                    metadata={"op": "tombstone_replace", "tombstoned_block_id": bid},
                    tenant_salt=eff_salt,
                    create_checkpoint=False,
                )
                if rep_blk.block_id == bid:
                    replacement_layer_id = target_lid
            else:
                self._layer_epoch += 1
                self._edit_ops_count += 1

            self._erratum_seq += 1
            val_str = _clean_erratum_value(val_summary)

            self._push_tombstone(
                bid,
                {
                    "block_id": bid,
                    "replacement_value": val_str,
                    "commit_seq": self._erratum_seq,
                    "tombstoned_at_layer_epoch": self._layer_epoch,
                    "layer_id": target_lid,
                    "replacement_layer_id": replacement_layer_id,
                },
            )
            eff_mode = erratum_mode if erratum_mode is not None else self._default_erratum_mode
            eff_max = int(max_erratum_tokens) if max_erratum_tokens is not None else self._default_max_erratum_tokens
            self._active_erratum = self.build_active_erratum(mode=eff_mode, max_tokens=eff_max)

            ckpt = self._record_checkpoint(metadata={"op": "tombstone_block", "block_id": bid})
            inv = self._assert_prefix_suffix_preserved(before)
            return {
                "ok": True,
                "op": "tombstone_block",
                "block_id": bid,
                "layer_id": target_lid,
                "replacement_value": val_str,
                "tombstoned_count": len(self._tombstoned_blocks),
                "erratum": self._active_erratum.to_dict(),
                "checkpoint_id": ckpt.checkpoint_id,
                "layer_epoch": inv.layer_epoch,
                "prefix_epoch": inv.prefix_epoch,
                "tail_epoch": inv.tail_epoch,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_preserved": inv.prefix_preserved,
                "suffix_preserved": inv.suffix_preserved,
            }

    def apply_delta(
        self,
        layer_id: str,
        *,
        tombstones: Sequence[str | int | Mapping[str, Any]] = (),
        replacement_blocks: Sequence[KVBlock | Mapping[str, Any]] = (),
        blocks: Sequence[KVBlock | Mapping[str, Any]] = (),
        metadata: Mapping[str, Any] | None = None,
        erratum_mode: ErratumMode | None = None,
        max_erratum_tokens: int | None = None,
        tenant_salt: str | None = _UNSET,
        create_checkpoint: bool = True,
    ) -> dict[str, Any]:
        """Atomically apply a `.kvlayer` delta (tombstones + replacement blocks) with `0` stale leaks.

        Automatically updates the bounded `<= 32`-token salient erratum tail (`arXiv:2606.17107`)
        and keeps `recomputed_tokens == 0`.
        """
        with self._lock:
            lid = str(layer_id or "").strip()
            if not lid:
                raise ValueError("layer_id must be non-empty")

            eff_salt = self._effective_salt(tenant_salt)
            req_tag = _tenant_fingerprint(eff_salt)
            existing_layer = self._mounted_layers.get(lid)
            if existing_layer is not None and existing_layer.tenant_tag != req_tag:
                raise TenantIsolationError(
                    f"Cannot overwrite mounted .kvlayer {lid!r} owned by tenant_tag={existing_layer.tenant_tag!r} "
                    f"with tenant_tag={req_tag!r}"
                )

            combined_raw = list(replacement_blocks) + list(blocks)
            norm_blocks = tuple(
                make_kv_block(b, layer_origin=f"kvlayer:{lid}", tenant_salt=eff_salt)
                for b in combined_raw
            )

            # Collect existing known block IDs so in-place block_id overrides auto-tombstone base versions
            existing_ids: set[str] = set(self._pinned_blocks.keys())
            for img in self._kvimages.values():
                for blk in img.blocks:
                    existing_ids.add(blk.block_id)
            for mounted in self._mounted_layers.values():
                for blk in mounted.blocks:
                    existing_ids.add(blk.block_id)

            # Index replacement blocks by explicit metadata `replaces` or matching block_id
            rep_by_target: dict[str, KVBlock] = {}
            new_block_ids: set[str] = set()
            for blk in norm_blocks:
                new_block_ids.add(blk.block_id)
                rep_by_target[blk.block_id] = blk
                replaces_id = blk.metadata.get("replaces") or blk.metadata.get("supersedes")
                if replaces_id is not None:
                    rep_by_target[str(replaces_id).strip()] = blk

            default_rep_summary: str | None = (
                extract_replacement_summary(norm_blocks[0].text) if len(norm_blocks) == 1 else None
            )

            # Normalize explicit tombstones + implicit overrides
            tomb_specs: list[tuple[str, str]] = []
            seen_tomb: set[str] = set()
            for item in tombstones:
                if isinstance(item, Mapping):
                    bid_raw = item.get("block_id") if "block_id" in item else item.get("id")
                    if bid_raw is None:
                        raise ValueError(f"Tombstone entry missing 'block_id': {item!r}")
                    bid = str(bid_raw).strip()
                    val = _pick_first_present(item, _ERRATUM_VALUE_KEYS, default=None)
                    if val is None:
                        rep = rep_by_target.get(bid)
                        val = (
                            extract_replacement_summary(rep.text)
                            if rep is not None
                            else (default_rep_summary or "REMOVED")
                        )
                    tomb_specs.append((bid, _clean_erratum_value(val)))
                    seen_tomb.add(bid)
                else:
                    bid = str(item).strip()
                    rep = rep_by_target.get(bid)
                    val = (
                        extract_replacement_summary(rep.text)
                        if rep is not None
                        else (default_rep_summary or "REMOVED")
                    )
                    tomb_specs.append((bid, _clean_erratum_value(val)))
                    seen_tomb.add(bid)

            for blk in norm_blocks:
                replaces_id = blk.metadata.get("replaces") or blk.metadata.get("supersedes")
                if replaces_id is not None:
                    rid = str(replaces_id).strip()
                    if rid and rid not in seen_tomb:
                        tomb_specs.append((rid, extract_replacement_summary(blk.text)))
                        seen_tomb.add(rid)
                if blk.block_id in existing_ids and blk.block_id not in seen_tomb:
                    tomb_specs.append((blk.block_id, extract_replacement_summary(blk.text)))
                    seen_tomb.add(blk.block_id)

            # Validate tenant isolation across pinned blocks, kvimages, and mounted layers before mutating
            for bid, _ in tomb_specs:
                self._assert_tombstone_tenant_allowed(bid, req_tag)

            before = self._snapshot_prefix_and_suffix()
            mount_res: dict[str, Any] | None = None
            if norm_blocks:
                mount_res = self.mount_kvlayer(
                    lid,
                    norm_blocks,
                    metadata={**dict(metadata or {}), "op": "apply_delta", "tombstoned": [b for b, _ in tomb_specs]},
                    tenant_salt=eff_salt,
                    create_checkpoint=False,
                )
            else:
                self._layer_epoch += 1
                self._edit_ops_count += 1

            for bid, val_summary in tomb_specs:
                self._erratum_seq += 1
                self._push_tombstone(
                    bid,
                    {
                        "block_id": bid,
                        "replacement_value": str(val_summary),
                        "commit_seq": self._erratum_seq,
                        "tombstoned_at_layer_epoch": self._layer_epoch,
                        "layer_id": lid,
                        "replacement_layer_id": lid if bid in new_block_ids else None,
                    },
                )

            eff_mode = erratum_mode if erratum_mode is not None else self._default_erratum_mode
            eff_max = int(max_erratum_tokens) if max_erratum_tokens is not None else self._default_max_erratum_tokens
            self._active_erratum = self.build_active_erratum(mode=eff_mode, max_tokens=eff_max)

            ckpt_id: str | None = None
            if create_checkpoint:
                ckpt = self._record_checkpoint(metadata={"op": "apply_delta", "layer_id": lid})
                ckpt_id = ckpt.checkpoint_id

            inv = self._assert_prefix_suffix_preserved(before)
            return {
                "ok": True,
                "op": "apply_delta",
                "layer_id": lid,
                "tombstoned_block_ids": [b for b, _ in tomb_specs],
                "mounted_block_ids": [b.block_id for b in norm_blocks],
                "layer_digest": mount_res["layer_digest"] if mount_res else "",
                "erratum": self._active_erratum.to_dict(),
                "checkpoint_id": ckpt_id,
                "layer_epoch": inv.layer_epoch,
                "prefix_epoch": inv.prefix_epoch,
                "tail_epoch": inv.tail_epoch,
                "recomputed_tokens": inv.recomputed_tokens,
                "prefix_preserved": inv.prefix_preserved,
                "suffix_preserved": inv.suffix_preserved,
            }

    def build_active_erratum(
        self,
        mode: ErratumMode = "salient",
        max_tokens: int = DEFAULT_MAX_ERRATUM_TOKENS,
        tokenizer: Any = None,
    ) -> ErratumPayload:
        """Build the live bounded `.kvlayer` erratum payload for all active tombstones."""
        with self._lock:
            entries = [
                TombstoneErratumEntry(
                    block_id=meta["block_id"],
                    replacement_value=_clean_erratum_value(meta.get("replacement_value")),
                    commit_seq=int(meta.get("commit_seq", 0)),
                    layer_id=str(meta.get("layer_id") or ""),
                )
                for meta in self._tombstoned_blocks.values()
            ]
            return build_kvlayer_erratum(entries, mode=mode, max_tokens=max_tokens, tokenizer=tokenizer)

    # ------------------------------------------------------------------
    # Inspection & Invariant Verification
    # ------------------------------------------------------------------

    def get_mounted_layer(self, layer_id: str) -> MountedKVLayer:
        with self._lock:
            if layer_id not in self._mounted_layers:
                raise KeyError(f"Unknown mounted layer_id: {layer_id!r}")
            return self._mounted_layers[layer_id]

    def list_mounted_layers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [layer.to_dict() for layer in self._mounted_layers.values()]

    def list_pinned_blocks(self) -> list[dict[str, Any]]:
        with self._lock:
            return [rec.to_dict() for rec in self._pinned_blocks.values()]

    def active_blocks(self) -> list[KVBlock]:
        """Return live non-tombstoned blocks (latest `.kvlayer` override wins; `0` stale leaks)."""
        with self._lock:
            live_by_id: dict[str, KVBlock] = {}
            order: list[str] = []

            for bid, rec in self._pinned_blocks.items():
                if bid in self._tombstoned_blocks:
                    continue
                if bid not in live_by_id:
                    order.append(bid)
                live_by_id[bid] = rec.block

            for layer in self._mounted_layers.values():
                for blk in layer.blocks:
                    tomb = self._tombstoned_blocks.get(blk.block_id)
                    if tomb is not None:
                        rep_lid = tomb.get("replacement_layer_id")
                        tomb_ep = int(tomb.get("tombstoned_at_layer_epoch", 0))
                        if rep_lid != layer.layer_id and layer.mounted_at_epoch <= tomb_ep:
                            continue
                    if blk.block_id not in live_by_id:
                        order.append(blk.block_id)
                    live_by_id[blk.block_id] = blk

            return [live_by_id[bid] for bid in order]

    def active_block_ids(self) -> list[str]:
        return [blk.block_id for blk in self.active_blocks()]

    def verify_invariants(self) -> InvariantStatus:
        """Verify current prefix, suffix, and zero-recomputation invariants."""
        with self._lock:
            tail_digest_now = self._compute_tail_digest(self._tail_tokens)
            suffix_ok = tail_digest_now == self._tail_digest
            hex_chars = frozenset("0123456789abcdef")
            pinned_hashes_ok = all(
                isinstance(rec.block.content_hash, str)
                and len(rec.block.content_hash) == 64
                and all(c in hex_chars for c in rec.block.content_hash)
                for rec in self._pinned_blocks.values()
            )
            base_images_ok = all(
                (blk.block_id in self._pinned_blocks)
                and (self._pinned_blocks[blk.block_id].block.content_hash == blk.content_hash)
                for img in self._kvimages.values()
                if img.pinned
                for blk in img.blocks
            )
            prefix_ok = pinned_hashes_ok and base_images_ok
            recomp_ok = self._recomputed_tokens == 0
            return InvariantStatus(
                ok=prefix_ok and suffix_ok and recomp_ok,
                prefix_preserved=prefix_ok,
                suffix_preserved=suffix_ok,
                recomputed_tokens=self._recomputed_tokens,
                prefix_epoch=self._prefix_epoch,
                layer_epoch=self._layer_epoch,
                tail_epoch=self._tail_epoch,
                pinned_block_ids=tuple(self._pinned_blocks.keys()),
                tail_digest=self._tail_digest,
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            inv = self.verify_invariants()
            return {
                "schema": KV_CONTEXT_SCHEMA,
                "session_id": self.session_id,
                "n_kvimages": len(self._kvimages),
                "n_pinned_blocks": len(self._pinned_blocks),
                "n_mounted_layers": len(self._mounted_layers),
                "mounted_layers": list(self._mounted_layers.keys()),
                "n_tombstoned_blocks": len(self._tombstoned_blocks),
                "active_erratum_tokens": int(self._active_erratum.token_count),
                "n_checkpoints": len(self._checkpoints),
                "tail_len": len(self._tail_tokens),
                "tail_epoch": self._tail_epoch,
                "prefix_epoch": self._prefix_epoch,
                "layer_epoch": self._layer_epoch,
                "recomputed_tokens": self._recomputed_tokens,
                "edit_ops_count": self._edit_ops_count,
                "invariants_ok": inv.ok,
            }


__all__ = [
    "KV_CONTEXT_SCHEMA",
    "KVBlock",
    "KVCheckpoint",
    "KVContextSession",
    "KVInvariantViolationError",
    "InvariantStatus",
    "MountedKVLayer",
    "PinnedBlockRecord",
    "RegisteredKVImage",
    "TenantIsolationError",
    "TombstoneErratumEntry",
    "build_kvlayer_erratum",
    "compute_block_hash",
    "count_erratum_tokens",
    "extract_replacement_summary",
    "make_kv_block",
]
