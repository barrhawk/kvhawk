"""Zero-PyTorch finite-state JSON grammar constraint for bounded 3-bit KV block selection."""
from __future__ import annotations

import json
import re
import threading
import weakref
from typing import Any

_VOCAB_CACHE_LOCK = threading.RLock()
_VOCAB_PIECES_CACHE: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {}
_VOCAB_FINALIZERS: dict[tuple[int, int], weakref.finalize] = {}
_VOCAB_FALLBACK_KEYS: list[tuple[int, int]] = []
_VOCAB_FALLBACK_MAX = 16


def _evict_vocab_key(key: tuple[int, int]) -> None:
    with _VOCAB_CACHE_LOCK:
        _VOCAB_PIECES_CACHE.pop(key, None)
        _VOCAB_FINALIZERS.pop(key, None)
        try:
            _VOCAB_FALLBACK_KEYS.remove(key)
        except ValueError:
            pass


def clear_vocab_cache() -> None:
    """Clear the process-wide JsonSelectorGrammar vocab piece cache."""
    with _VOCAB_CACHE_LOCK:
        for fin in _VOCAB_FINALIZERS.values():
            fin.detach()
        _VOCAB_FINALIZERS.clear()
        _VOCAB_PIECES_CACHE.clear()
        _VOCAB_FALLBACK_KEYS.clear()


def _scan_vocab_pieces(tok: Any, v_sz: int) -> tuple[tuple[int, str], ...]:
    pieces: list[tuple[int, str]] = []
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", None)
    bos_id = getattr(tok, "bos_token_id", None)

    get_vocab_fn = getattr(tok, "get_vocab", None)
    if callable(get_vocab_fn):
        try:
            vocab_map = get_vocab_fn()
            for raw_tok, tid_obj in vocab_map.items():
                tid = int(tid_obj)
                if tid >= v_sz or tid in (pad_id, bos_id):
                    continue
                if eos_id is not None and tid == eos_id:
                    pieces.append((tid, ""))
                    continue
                s = str(raw_tok).replace("\u2581", " ").replace("\u0120", " ")
                if s and all(c.isdigit() or c in (",", "]", "}", "\n", " ") for c in s):
                    pieces.append((tid, s))
            if pieces:
                return tuple(pieces)
        except Exception:
            pieces.clear()

    for tid in range(v_sz):
        if tid in (pad_id, bos_id):
            continue
        if eos_id is not None and tid == eos_id:
            pieces.append((tid, ""))
            continue
        try:
            s = str(tok.decode([tid], skip_special_tokens=False))
        except Exception:
            s = ""
        if not s or "\ufffd" in s:
            continue
        if all(c.isdigit() or c in (",", "]", "}", "\n", " ") for c in s):
            pieces.append((tid, s))
    return tuple(pieces)


def _get_cached_vocab_pieces(tok: Any, v_sz: int) -> tuple[tuple[int, str], ...]:
    key = (id(tok), int(v_sz))
    with _VOCAB_CACHE_LOCK:
        cached = _VOCAB_PIECES_CACHE.get(key)
        if cached is not None:
            if key in _VOCAB_FALLBACK_KEYS:
                _VOCAB_FALLBACK_KEYS.remove(key)
                _VOCAB_FALLBACK_KEYS.append(key)
            return cached

        pieces = _scan_vocab_pieces(tok, int(v_sz))
        _VOCAB_PIECES_CACHE[key] = pieces
        try:
            _VOCAB_FINALIZERS[key] = weakref.finalize(tok, _evict_vocab_key, key)
        except TypeError:
            _VOCAB_FALLBACK_KEYS.append(key)
            while len(_VOCAB_FALLBACK_KEYS) > _VOCAB_FALLBACK_MAX:
                evict_key = _VOCAB_FALLBACK_KEYS.pop(0)
                _VOCAB_PIECES_CACHE.pop(evict_key, None)
        return pieces


class JsonSelectorGrammar:
    """Enforces `{"i":[<valid_id>(,<valid_id>)*]}` (with optional `,"d":[...]`) during decode."""

    def __init__(
        self,
        tok: Any,
        n_candidates: int,
        max_selected: int = 3,
        valid_edges: list[str] | tuple[str, ...] = (),
        vocab_size: int | None = None,
    ):
        self.tok = tok
        self.n_candidates = max(0, int(n_candidates))
        self.max_selected = max(1, int(max_selected))
        self.valid_edges = tuple(str(e) for e in valid_edges if "->" in str(e))
        self._explicit_vocab_size = int(vocab_size) if vocab_size is not None else None
        self._mask_cache: dict[tuple[str, bool, int], list[int]] = {}

    def _decode_piece(self, tid: int) -> str:
        try:
            s = self.tok.decode([tid], skip_special_tokens=False)
            return str(s)
        except Exception:
            return ""

    def _vocab_pieces(self, v_sz: int) -> tuple[tuple[int, str], ...]:
        return _get_cached_vocab_pieces(self.tok, v_sz)

    def _is_valid_prefix(self, text: str) -> tuple[bool, bool]:
        """Return (is_valid_partial_or_complete_prefix, is_complete_json)."""
        # Prefix already begins right after `{"i":[`
        if not text:
            return True, False
        s = text
        # Allow optional whitespace only cleanly? Reject whitespace to keep decoding tight (<=48 tok).
        if "}" in s:
            end_i = s.index("}")
            # Nothing significant allowed after closing '}'
            tail = s[end_i + 1 :].strip()
            if tail:
                return False, False
            body = s[:end_i]
            if not body.endswith("]"):
                return False, False
            inner = body[:-1]
            if not self._valid_id_list(inner, complete=True):
                return False, False
            return True, True

        if "]" in s:
            pos = s.index("]")
            inner = s[:pos]
            after = s[pos + 1 :]
            if not self._valid_id_list(inner, complete=True):
                return False, False
            # Right after `]`, the only allowed char is `}`
            return after == "", False

        return self._valid_id_list(s, complete=False), False

    def _valid_id_list(self, s: str, complete: bool) -> bool:
        if not s:
            return True
        if self.n_candidates <= 0:
            return False
        parts = s.split(",")
        if len(parts) > self.max_selected:
            return False
        for i, p in enumerate(parts):
            if p == "":
                # Trailing comma allowed only while incomplete and before hitting last item
                if complete or i != len(parts) - 1 or len(parts) == 1:
                    return False
                continue
            if not p.isdigit():
                return False
            if len(p) > 1 and p.startswith("0"):
                return False
            val = int(p)
            if val < 0 or val >= self.n_candidates:
                return False
        done_parts = parts if complete else parts[:-1]
        used = set(done_parts)
        if len(done_parts) != len(used):
            return False
        if not complete:
            last = parts[-1]
            if last == "":
                # Trailing comma requires at least one unused candidate ID remaining
                if len(used) >= self.n_candidates:
                    return False
            elif last in used:
                # Only allow a duplicate prefix digit sequence if a longer unused candidate starts with it
                if not any(
                    str(x).startswith(last) and str(x) not in used
                    for x in range(self.n_candidates)
                ):
                    return False
        return True

    def allowed_token_ids(self, generated_ids: list[int], v_sz: int) -> list[int]:
        prefix = ""
        if generated_ids:
            try:
                prefix = str(self.tok.decode(generated_ids, skip_special_tokens=True))
            except Exception:
                prefix = "".join(self._decode_piece(int(t)) for t in generated_ids)
        # Check cache cleanly
        key = (prefix, False, v_sz)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached

        valid_now, is_done = self._is_valid_prefix(prefix)
        allowed: list[int] = []
        eos_id = getattr(self.tok, "eos_token_id", None)
        if is_done:
            if eos_id is not None and 0 <= int(eos_id) < v_sz:
                allowed = [int(eos_id)]
            else:
                for tid, piece in self._vocab_pieces(v_sz):
                    if piece in ("\n", " "):
                        allowed.append(tid)
                if not allowed and 0 < v_sz:
                    allowed = [1]
            self._mask_cache[key] = allowed
            return allowed

        for tid, piece in self._vocab_pieces(v_sz):
            if not piece:
                continue
            # Restrict alphabet fast before validating full candidate string
            if not all(c.isdigit() or c in (",", "]", "}") for c in piece):
                continue
            cand = prefix + piece
            ok, _ = self._is_valid_prefix(cand)
            if ok:
                allowed.append(tid)

        # Fallback: close cleanly if prefix stalled (never emit '}' before ']')
        if not allowed:
            fallbacks = ("}",) if "]" in prefix else ("]}", "]")
            for fallback_s in fallbacks:
                for tid, piece in self._vocab_pieces(v_sz):
                    if piece == fallback_s:
                        allowed.append(tid)
        self._mask_cache[key] = allowed
        return allowed

    def mask_logits(self, generated_ids: list[int], logits: Any) -> Any:
        """Apply -1e9 mask outside finite-state grammar onto PyTorch tensor or NumPy logits."""
        v_sz = self._explicit_vocab_size or int(logits.shape[-1])
        allowed = self.allowed_token_ids(generated_ids, v_sz)
        if not allowed:
            return logits
        if hasattr(logits, "new_full"):
            # PyTorch tensor without importing torch eagerly at module top
            masked = logits.new_full(logits.shape, -1e9)
            import torch

            idx = torch.tensor(allowed, dtype=torch.long, device=logits.device)
            masked[..., idx] = logits[..., idx]
            return masked

        import numpy as np

        arr = np.asarray(logits, dtype=np.float32)
        masked = np.full(arr.shape, -1e9, dtype=arr.dtype)
        idx = np.asarray(allowed, dtype=np.int64)
        masked[..., idx] = arr[..., idx]
        return masked

    @staticmethod
    def validate_and_parse(raw_json: str, n_candidates: int) -> tuple[bool, list[int], list[str]]:
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw_json.strip())
        except json.JSONDecodeError:
            idx_region = raw_json.split('"d"')[0].split("}")[0]
            idxs: list[int] = []
            for m in re.findall(r"\d+", idx_region):
                v = int(m)
                if 0 <= v < n_candidates and v not in idxs:
                    idxs.append(v)
            return False, idxs, []
        if not isinstance(obj, dict):
            return False, [], []
        idxs = []
        for x in obj.get("i", []):
            if isinstance(x, int) and 0 <= x < n_candidates and x not in idxs:
                idxs.append(int(x))
        deps = [str(d) for d in obj.get("d", []) if isinstance(d, str)] if isinstance(obj.get("d"), list) else []
        return True, idxs, deps


def build_pointer_splice_processor(
    tok: Any,
    registry: Any,
    *,
    prompt_len: int = 0,
    vocab_size: int | None = None,
) -> Any:
    """Zero-PyTorch factory hook returning a Stage 1 `PointerSpliceLogitProcessor`."""
    from .pointer_splice import PointerSpliceLogitProcessor

    return PointerSpliceLogitProcessor(
        tok,
        registry,
        prompt_len=prompt_len,
        vocab_size=vocab_size,
    )

