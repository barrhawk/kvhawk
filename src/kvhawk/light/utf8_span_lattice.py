"""KVHawk v2.2.5 — Cross-Tokenizer UTF-8 Span Lattice (`Utf8SpanLattice`).

Maps any two heterogeneous tokenizers (e.g. `thinkingmachines/Inkling-2-Mini` and
`google/gemma-4-E2B-it`) onto identical canonical `.kvlight v1.0` UTF-8 span coordinates
without `token_lock_1to1`.

Strictly `ZERO_TORCH_OK` on import (pure Python + NumPy; PyTorch differentiable pooling
helpers lazily import `torch` only when invoked).
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

PoolingMode = Literal["last_subword", "mean", "attention_weighted", "token_lock_1to1"]


@dataclass(frozen=True)
class Utf8Span:
    """Single deterministic UTF-8 byte-span slot."""

    slot_idx: int
    start_byte: int
    end_byte: int
    text: str


@dataclass(frozen=True)
class AlignedTokenizerMapping:
    """Bidirectional byte-span alignment between a donor and target tokenizer over canonical spans."""

    text: str
    spans: tuple[Utf8Span, ...]
    donor_byte_spans: tuple[tuple[int, int], ...]
    target_byte_spans: tuple[tuple[int, int], ...]
    donor_span_to_tokens: tuple[tuple[int, ...], ...]
    target_span_to_tokens: tuple[tuple[int, ...], ...]
    donor_rep_indices: tuple[int, ...]
    target_rep_indices: tuple[int, ...]
    donor_token_to_spans: tuple[tuple[int, ...], ...]
    target_token_to_spans: tuple[tuple[int, ...], ...]

    @property
    def num_spans(self) -> int:
        return len(self.spans)


def _is_boundary_char(ch: str) -> bool:
    """True for whitespace or Unicode punctuation/symbol separators."""
    if ch.isspace():
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("P") or cat.startswith("S")


def _build_char_to_utf8_byte_table(text: str) -> list[int]:
    """Map Unicode codepoint index `0..len(text)` -> exact UTF-8 byte offset."""
    table = [0] * (len(text) + 1)
    b_pos = 0
    for idx, ch in enumerate(text):
        b_pos += len(ch.encode("utf-8"))
        table[idx + 1] = b_pos
    return table


def extract_hf_token_byte_spans(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool = False,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Encode `text` with an HF (or compatible) tokenizer and return `(token_ids, utf8_byte_spans)`.

    Supports:
      1. Fast tokenizers via `return_offsets_mapping=True` (character offsets -> UTF-8 byte offsets).
      2. Slow / custom tokenizers via incremental `decode` prefix matching fallback.
    Special tokens (e.g. `<bos>`) receive `(0, 0)` byte spans.
    """
    if not text:
        if add_special_tokens:
            ids = list(tokenizer.encode("", add_special_tokens=True))
            return ids, [(0, 0)] * len(ids)
        return [], []

    char_to_byte = _build_char_to_utf8_byte_table(text)
    n_chars = len(text)

    # Primary path: HF fast tokenizer `offset_mapping`
    try:
        enc = tokenizer(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)
        if "offset_mapping" in enc and enc["offset_mapping"] is not None:
            ids = [int(t) for t in enc["input_ids"]]
            offsets = list(enc["offset_mapping"])
            byte_spans: list[tuple[int, int]] = []
            for cs_raw, ce_raw in offsets:
                cs = max(0, min(int(cs_raw), n_chars))
                ce = max(cs, min(int(ce_raw), n_chars))
                byte_spans.append((char_to_byte[cs], char_to_byte[ce]))
            return ids, byte_spans
    except (NotImplementedError, TypeError, KeyError, ValueError):
        pass

    # Fallback path: slow tokenizer incremental decode alignment
    ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=add_special_tokens)]
    special_set = set(getattr(tokenizer, "all_special_ids", []) or [])
    raw_bytes = text.encode("utf-8")
    byte_spans = []
    byte_cursor = 0
    seen_non_special: list[int] = []
    prev_decoded_len = 0

    for tid in ids:
        if tid in special_set:
            byte_spans.append((byte_cursor, byte_cursor))
            continue
        seen_non_special.append(tid)
        decoded = tokenizer.decode(
            seen_non_special,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        # Advance cursor monotonically based on newly materialized UTF-8 bytes
        new_part = decoded[prev_decoded_len:] if len(decoded) >= prev_decoded_len else ""
        prev_decoded_len = len(decoded)
        piece_b = len(new_part.encode("utf-8"))
        end_b = min(len(raw_bytes), byte_cursor + piece_b)
        if end_b == byte_cursor and byte_cursor < len(raw_bytes):
            # Byte-fallback / zero-advance token: clamp to at least 0 width or advance when next char completes
            byte_spans.append((byte_cursor, byte_cursor))
        else:
            byte_spans.append((byte_cursor, end_b))
            byte_cursor = end_b

    # Ensure trailing non-special token reaches end of UTF-8 text if decode dropped trailing space
    if byte_cursor < len(raw_bytes):
        for i in range(len(ids) - 1, -1, -1):
            if ids[i] not in special_set:
                s_b, _ = byte_spans[i]
                byte_spans[i] = (s_b, len(raw_bytes))
                break

    return ids, byte_spans


class Utf8SpanLattice:
    """Deterministic UTF-8 byte-span slotter for tokenizer-agnostic `.kvlight` alignment.

    Splits UTF-8 text at whitespace/punctuation boundaries and further chunks any
    contiguous non-boundary run into micro-chunks of at most `max_chunk_bytes` (default 6)
    UTF-8 bytes, without ever splitting inside a multi-byte UTF-8 character.

    Supports:
      - `pooling="last_subword"`: causal last-subword pooling (preserves exact code/UUID fidelity)
      - `pooling="mean"`: mean pooling across overlapping subwords
      - `pooling="attention_weighted"`: softmax attention-weighted pooling across subwords
      - `same_tokenizer=True` / `pooling="token_lock_1to1"`: exact 1:1 bypass with zero pooling
    """

    def __init__(self, max_chunk_bytes: int = 6) -> None:
        if max_chunk_bytes < 4:
            raise ValueError("max_chunk_bytes must be >= 4 to fit any single UTF-8 codepoint")
        self.max_chunk_bytes = int(max_chunk_bytes)

    def build_spans(self, text: str) -> list[Utf8Span]:
        """Partition `text` into deterministic, contiguous UTF-8 byte spans."""
        spans: list[Utf8Span] = []
        if not text:
            return spans

        byte_pos = 0
        run_start: int | None = None
        run_chars: list[str] = []
        run_bytes = 0

        def _flush_run() -> None:
            nonlocal run_start, run_chars, run_bytes
            if run_start is None or not run_chars:
                return
            spans.append(
                Utf8Span(
                    slot_idx=len(spans),
                    start_byte=run_start,
                    end_byte=run_start + run_bytes,
                    text="".join(run_chars),
                )
            )
            run_start = None
            run_chars = []
            run_bytes = 0

        for ch in text:
            ch_b = len(ch.encode("utf-8"))
            if _is_boundary_char(ch):
                _flush_run()
                spans.append(
                    Utf8Span(
                        slot_idx=len(spans),
                        start_byte=byte_pos,
                        end_byte=byte_pos + ch_b,
                        text=ch,
                    )
                )
            else:
                if run_start is None:
                    run_start = byte_pos
                elif run_bytes + ch_b > self.max_chunk_bytes:
                    _flush_run()
                    run_start = byte_pos
                run_chars.append(ch)
                run_bytes += ch_b
            byte_pos += ch_b

        _flush_run()
        return spans

    @staticmethod
    def map_tokens_to_spans(
        token_byte_spans: Sequence[tuple[int, int]],
        lattice_spans: Sequence[Utf8Span],
    ) -> list[list[int]]:
        """Map each lattice span to the sorted list of token indices covering it.

        Guarantees every lattice span maps to at least one token (falling back to the
        nearest causally preceding token if a tokenizer omits whitespace bytes).
        """
        n_tok = len(token_byte_spans)
        if n_tok == 0:
            raise ValueError("token_byte_spans must be non-empty")

        mapping: list[list[int]] = []
        for sp in lattice_spans:
            covered: list[int] = []
            for t_idx, (t_start, t_end) in enumerate(token_byte_spans):
                if t_start < sp.end_byte and t_end > sp.start_byte:
                    covered.append(t_idx)
            if not covered:
                best_idx = 0
                for t_idx, (t_start, _t_end) in enumerate(token_byte_spans):
                    if t_start < sp.end_byte:
                        best_idx = t_idx
                    else:
                        break
                covered = [best_idx]
            mapping.append(covered)
        return mapping

    @staticmethod
    def map_spans_to_tokens(
        token_byte_spans: Sequence[tuple[int, int]],
        lattice_spans: Sequence[Utf8Span],
    ) -> list[list[int]]:
        """Inverse mapping: map each token index to the sorted list of canonical lattice spans it covers.

        Guarantees every token (including `(0, 0)` special tokens) maps to at least one span index.
        """
        n_spans = len(lattice_spans)
        if n_spans == 0:
            raise ValueError("lattice_spans must be non-empty")

        tok_to_spans: list[list[int]] = []
        for t_start, t_end in token_byte_spans:
            covered: list[int] = []
            if t_end > t_start:
                for s_idx, sp in enumerate(lattice_spans):
                    if sp.start_byte < t_end and sp.end_byte > t_start:
                        covered.append(s_idx)
            if not covered:
                best_s = 0
                for s_idx, sp in enumerate(lattice_spans):
                    if sp.start_byte <= t_start:
                        best_s = s_idx
                    else:
                        break
                covered = [best_s]
            tok_to_spans.append(covered)
        return tok_to_spans

    def align_byte_spans(
        self,
        text: str,
        donor_byte_spans: Sequence[tuple[int, int]],
        target_byte_spans: Sequence[tuple[int, int]],
    ) -> AlignedTokenizerMapping:
        """Align two arbitrary byte-span sequences onto the same canonical UTF-8 lattice."""
        spans = self.build_spans(text)
        d_s2t = self.map_tokens_to_spans(donor_byte_spans, spans)
        t_s2t = self.map_tokens_to_spans(target_byte_spans, spans)
        d_t2s = self.map_spans_to_tokens(donor_byte_spans, spans)
        t_t2s = self.map_spans_to_tokens(target_byte_spans, spans)
        return AlignedTokenizerMapping(
            text=text,
            spans=tuple(spans),
            donor_byte_spans=tuple((int(a), int(b)) for a, b in donor_byte_spans),
            target_byte_spans=tuple((int(a), int(b)) for a, b in target_byte_spans),
            donor_span_to_tokens=tuple(tuple(x) for x in d_s2t),
            target_span_to_tokens=tuple(tuple(x) for x in t_s2t),
            donor_rep_indices=tuple(x[-1] for x in d_s2t),
            target_rep_indices=tuple(x[-1] for x in t_s2t),
            donor_token_to_spans=tuple(tuple(x) for x in d_t2s),
            target_token_to_spans=tuple(tuple(x) for x in t_t2s),
        )

    def align_tokenizers(
        self,
        text: str,
        donor_tokenizer: Any,
        target_tokenizer: Any,
        *,
        add_special_tokens: bool = False,
    ) -> tuple[list[int], list[int], AlignedTokenizerMapping]:
        """Align any two HF tokenizers over `text` -> `(donor_ids, target_ids, AlignedTokenizerMapping)`."""
        d_ids, d_spans = extract_hf_token_byte_spans(
            donor_tokenizer, text, add_special_tokens=add_special_tokens
        )
        t_ids, t_spans = extract_hf_token_byte_spans(
            target_tokenizer, text, add_special_tokens=add_special_tokens
        )
        mapping = self.align_byte_spans(text, d_spans, t_spans)
        return d_ids, t_ids, mapping

    def pool(
        self,
        kv: np.ndarray,
        token_byte_spans: Sequence[tuple[int, int]],
        text: str,
        pooling: PoolingMode = "last_subword",
        same_tokenizer: bool = False,
        seq_axis: int = 0,
        attention_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[Utf8Span], list[int]]:
        """Project token-level tensor `kv` onto the canonical UTF-8 span lattice (NumPy).

        Returns `(pooled_kv, spans, representative_token_indices)`.
        When `same_tokenizer=True` or `pooling="token_lock_1to1"`, performs an exact
        1:1 token-lock bypass with zero pooling.
        """
        arr = np.asarray(kv)
        n_tok = arr.shape[seq_axis]
        if len(token_byte_spans) != n_tok:
            raise ValueError(
                f"len(token_byte_spans)={len(token_byte_spans)} != kv.shape[{seq_axis}]={n_tok}"
            )

        if same_tokenizer or pooling == "token_lock_1to1":
            raw_bytes = text.encode("utf-8")
            spans = [
                Utf8Span(
                    slot_idx=i,
                    start_byte=s,
                    end_byte=e,
                    text=raw_bytes[s:e].decode("utf-8", errors="replace"),
                )
                for i, (s, e) in enumerate(token_byte_spans)
            ]
            return np.array(arr, copy=True), spans, list(range(n_tok))

        if pooling not in ("last_subword", "mean", "attention_weighted"):
            raise ValueError(f"Unsupported pooling mode: {pooling!r}")

        spans = self.build_spans(text)
        span_to_tokens = self.map_tokens_to_spans(token_byte_spans, spans)

        moved = np.moveaxis(arr, seq_axis, 0)  # (T, ...)
        out = np.empty((len(spans), *moved.shape[1:]), dtype=moved.dtype)
        rep_indices: list[int] = []

        scores_np: np.ndarray | None = None
        if pooling == "attention_weighted":
            if attention_weights is not None:
                scores_np = np.asarray(attention_weights, dtype=np.float64).reshape(n_tok)
            else:
                # Salience fallback: L2 norm per token
                flat = moved.astype(np.float64).reshape(n_tok, -1)
                scores_np = np.linalg.norm(flat, axis=-1)

        for s_idx, tok_list in enumerate(span_to_tokens):
            rep_indices.append(tok_list[-1])
            if pooling == "last_subword" or len(tok_list) == 1:
                out[s_idx] = moved[tok_list[-1]]
            elif pooling == "mean":
                out[s_idx] = np.mean(moved[tok_list], axis=0)
            else:
                assert scores_np is not None
                sc = scores_np[tok_list]
                sc = sc - np.max(sc)
                w = np.exp(sc)
                w = w / np.maximum(np.sum(w), 1e-12)
                expand = (len(tok_list),) + (1,) * (moved.ndim - 1)
                out[s_idx] = np.sum(moved[tok_list].astype(np.float64) * w.reshape(expand), axis=0).astype(
                    moved.dtype
                )

        return np.moveaxis(out, 0, seq_axis), spans, rep_indices

    def unpool(
        self,
        span_kv: np.ndarray,
        token_to_spans: Sequence[Sequence[int]],
        pooling: PoolingMode = "last_subword",
        seq_axis: int = 0,
    ) -> np.ndarray:
        """Project canonical span-level tensor `span_kv` back to receiver token slots (NumPy)."""
        arr = np.asarray(span_kv)
        moved = np.moveaxis(arr, seq_axis, 0)  # (S, ...)
        out = np.empty((len(token_to_spans), *moved.shape[1:]), dtype=moved.dtype)
        for t_idx, sp_list in enumerate(token_to_spans):
            if pooling == "mean" and len(sp_list) > 1:
                out[t_idx] = np.mean(moved[list(sp_list)], axis=0)
            else:
                out[t_idx] = moved[sp_list[-1]]
        return np.moveaxis(out, 0, seq_axis)

    @staticmethod
    def pool_torch(
        kv: Any,
        span_to_tokens: Sequence[Sequence[int]],
        *,
        pooling: PoolingMode = "last_subword",
        seq_dim: int = 0,
        attn_scores: Any | None = None,
    ) -> Any:
        """Differentiable PyTorch pooling from token slots `(T, ...)` -> span slots `(S, ...)`.

        Supports `"last_subword"`, `"mean"`, and `"attention_weighted"` (softmax over
        token scores per span, propagating gradients cleanly through both KV and scores).
        """
        import torch

        if pooling not in ("last_subword", "mean", "attention_weighted"):
            raise ValueError(f"Unsupported torch pooling mode: {pooling!r}")

        moved = kv.movedim(seq_dim, 0)  # (T, ...)
        n_tok = moved.shape[0]
        n_spans = len(span_to_tokens)

        if pooling == "last_subword":
            idx = torch.tensor([lst[-1] for lst in span_to_tokens], dtype=torch.long, device=moved.device)
            return moved.index_select(0, idx).movedim(0, seq_dim)

        # Build sparse/dense (S, T) aggregation matrix for single-matmul gradient propagation
        agg = torch.zeros((n_spans, n_tok), dtype=torch.float32, device=moved.device)
        if pooling == "mean":
            for s_idx, tok_list in enumerate(span_to_tokens):
                w = 1.0 / float(len(tok_list))
                for t_idx in tok_list:
                    agg[s_idx, t_idx] = w
        else:
            if attn_scores is None:
                # Norm-salience attention weights
                flat = moved.detach().float().reshape(n_tok, -1)
                scores_t = torch.linalg.norm(flat, dim=-1)
            else:
                scores_t = attn_scores.float().reshape(n_tok)
            for s_idx, tok_list in enumerate(span_to_tokens):
                if len(tok_list) == 1:
                    agg[s_idx, tok_list[0]] = 1.0
                else:
                    idx_t = torch.tensor(tok_list, dtype=torch.long, device=moved.device)
                    w = torch.softmax(scores_t.index_select(0, idx_t), dim=0)
                    agg[s_idx, idx_t] = w

        flat_moved = moved.reshape(n_tok, -1).float()
        pooled = (agg @ flat_moved).reshape((n_spans, *moved.shape[1:])).to(dtype=moved.dtype)
        return pooled.movedim(0, seq_dim)

    @staticmethod
    def unpool_torch(
        span_kv: Any,
        token_to_spans: Sequence[Sequence[int]],
        *,
        pooling: PoolingMode = "last_subword",
        seq_dim: int = 0,
    ) -> Any:
        """Differentiable PyTorch unpooling from span slots `(S, ...)` -> receiver token slots `(T, ...)`."""
        import torch

        moved = span_kv.movedim(seq_dim, 0)  # (S, ...)
        n_spans = moved.shape[0]
        n_tok = len(token_to_spans)

        if pooling == "last_subword":
            idx = torch.tensor([lst[-1] for lst in token_to_spans], dtype=torch.long, device=moved.device)
            return moved.index_select(0, idx).movedim(0, seq_dim)

        agg = torch.zeros((n_tok, n_spans), dtype=torch.float32, device=moved.device)
        for t_idx, sp_list in enumerate(token_to_spans):
            w = 1.0 / float(len(sp_list))
            for s_idx in sp_list:
                agg[t_idx, s_idx] = w
        flat_moved = moved.reshape(n_spans, -1).float()
        unpooled = (agg @ flat_moved).reshape((n_tok, *moved.shape[1:])).to(dtype=moved.dtype)
        return unpooled.movedim(0, seq_dim)


__all__ = [
    "AlignedTokenizerMapping",
    "PoolingMode",
    "Utf8Span",
    "Utf8SpanLattice",
    "extract_hf_token_byte_spans",
]
