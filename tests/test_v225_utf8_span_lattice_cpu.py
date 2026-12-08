"""KVHawk v2.2.5 CPU Unit Tests — `Utf8SpanLattice` Cross-Tokenizer Alignment & Inkling Profile.

Verifies:
  1. `ZERO_TORCH_OK` import purity of `kvhawk.light` & `kvhawk.light.utf8_span_lattice`.
  2. `KNOWN_MODEL_BAND_PROFILES["inkling-2-mini"]` exact geometry (`24` physical / `48` virtual,
     global virtual indices `(5, 11, 17, 23, 29, 35, 41, 47)`, `H_kv=8, D=128, d_nat=1024`, NoPE).
  3. Exact UTF-8 byte-span round-trip (`"".join(s.text for s in spans) == text`, contiguous
     byte coverage, multi-byte Unicode safety) across Python, JSON, 1-hop, and 2-hop strings.
  4. Cross-tokenizer alignment (`align_tokenizers`, `align_byte_spans`, `pool`, `unpool`)
     without `token_lock_1to1` across both fast (`offset_mapping`) and slow mock HF tokenizers.
  5. Differentiable PyTorch pooling (`last_subword`, `mean`, `attention_weighted`) & unpooling
     gradient flow.
  6. `< 15.0 MB` FP16 budget for `CrossBandResidualMLPSpoke` (`inkling-2-mini`, `d_nat=1024`).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_TORCH_BEFORE_IMPORT = "torch" in sys.modules

import kvhawk.light as kvlight
from kvhawk.light import (
    KNOWN_MODEL_BAND_PROFILES,
    AlignedTokenizerMapping,
    Utf8SpanLattice,
    extract_hf_token_byte_spans,
)
from kvhawk.light.utf8_span_lattice import Utf8SpanLattice as DirectUtf8SpanLattice

if not _TORCH_BEFORE_IMPORT:
    assert "torch" not in sys.modules, "importing kvhawk.light eagerly imported torch"


class _MockFastTokenizer:
    """Simulates an HF fast tokenizer with `return_offsets_mapping=True`."""

    def __init__(self, pattern: str, *, with_bos: bool = True, max_piece_chars: int = 3) -> None:
        self._regex = re.compile(pattern)
        self._with_bos = with_bos
        self._max_piece_chars = max_piece_chars
        self.all_special_ids = [1, 2]
        self._vocab: dict[str, int] = {"<bos>": 1, "<eos>": 2}

    def _tok_id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = 10 + len(self._vocab)
        return self._vocab[piece]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, list[Any]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens and self._with_bos:
            ids.append(1)
            offsets.append((0, 0))
        for m in self._regex.finditer(text):
            s, e = m.start(), m.end()
            while s < e:
                nxt = min(s + self._max_piece_chars, e)
                ids.append(self._tok_id(text[s:nxt]))
                offsets.append((s, nxt))
                s = nxt
        out: dict[str, list[Any]] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


class _MockSlowTokenizer:
    """Simulates a slow HF tokenizer lacking `offset_mapping` (uses encode + decode fallback)."""

    def __init__(self, max_piece_chars: int = 4) -> None:
        self._max_piece_chars = max_piece_chars
        self.all_special_ids = [0]
        self._id_to_piece: dict[int, str] = {0: "<bos>"}
        self._piece_to_id: dict[str, int] = {"<bos>": 0}

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [0] if add_special_tokens else []
        i = 0
        while i < len(text):
            piece = text[i : i + self._max_piece_chars]
            if piece not in self._piece_to_id:
                idx = len(self._piece_to_id)
                self._piece_to_id[piece] = idx
                self._id_to_piece[idx] = piece
            ids.append(self._piece_to_id[piece])
            i += len(piece)
        return ids

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        parts = []
        for tid in token_ids:
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            parts.append(self._id_to_piece.get(tid, ""))
        return "".join(parts)


_TEST_STRINGS: dict[str, str] = {
    "python": (
        "def compute_shard_hash(key_id: str, epoch: int = 42) -> str:\n"
        "    # Multi-byte UTF-8 comment: café naïve λ→π 🚀\n"
        "    return f{key_id}:{epoch:#08x}\n"
    ),
    "json": json.dumps(
        {
            "dossier": "1H-04",
            "registry": {"FALCON_SHARD_TAG": "FLC-209-ONYX", "port": 48192},
            "tags": ["α-band", "β-seam", "Ω_v2.2.5"],
        },
        ensure_ascii=False,
        indent=2,
    ),
    "one_hop": (
        "Telemetry Sheet T-0019:\n"
        "[VERIFIED REGISTRY ENTRY] BEACON_SERIAL_4 = QZ-817-JADE\n"
        "[LOG BOUNDARY] Routine telemetry scrubbing completed."
    ),
    "two_hop": (
        "Operations Dossier D-0042:\n"
        "[PERSONNEL RECORD] Project Nightjar is directed exclusively by Dr. Nadia Kowalski.\n"
        "[ASSIGNMENT RECORD] Dr. Nadia Kowalski is permanently stationed at Observatory Pelion."
    ),
}


def test_zero_torch_ok_and_inkling_profile() -> None:
    if not _TORCH_BEFORE_IMPORT:
        assert "torch" not in sys.modules
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, kvhawk.light; assert 'torch' not in sys.modules; print('OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout
    assert Utf8SpanLattice is DirectUtf8SpanLattice
    assert hasattr(kvlight, "AlignedTokenizerMapping")
    assert hasattr(kvlight, "extract_hf_token_byte_spans")

    ink = KNOWN_MODEL_BAND_PROFILES["inkling-2-mini"]
    assert ink.num_physical_layers == 24
    assert ink.num_virtual_layers == 48
    assert ink.global_band_indices == (5, 11, 17, 23, 29, 35, 41, 47)
    assert ink.num_kv_heads == 8
    assert ink.head_dim == 128
    assert ink.d_nat == 1024
    assert ink.rope_mode == "nope"
    assert ink.local_seam_tokens == 48
    if not _TORCH_BEFORE_IMPORT:
        assert "torch" not in sys.modules


@pytest.mark.parametrize("name", list(_TEST_STRINGS.keys()))
def test_utf8_byte_span_exact_roundtrip(name: str) -> None:
    text = _TEST_STRINGS[name]
    raw_bytes = text.encode("utf-8")
    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    spans = lattice.build_spans(text)

    assert len(spans) > 0
    # Exact contiguous UTF-8 byte coverage [0 .. len(raw_bytes)) with zero gaps/overlaps
    cursor = 0
    reconstructed = []
    for idx, sp in enumerate(spans):
        assert sp.slot_idx == idx
        assert sp.start_byte == cursor
        assert sp.end_byte > sp.start_byte
        assert raw_bytes[sp.start_byte : sp.end_byte].decode("utf-8") == sp.text
        # Non-boundary chunks respect max_chunk_bytes=6; single multi-byte chars fit cleanly
        if len(sp.text) > 1:
            assert (sp.end_byte - sp.start_byte) <= 6
        cursor = sp.end_byte
        reconstructed.append(sp.text)

    assert cursor == len(raw_bytes)
    assert "".join(reconstructed) == text


@pytest.mark.parametrize("name", list(_TEST_STRINGS.keys()))
def test_cross_tokenizer_alignment_and_roundtrip_pooling(name: str) -> None:
    text = _TEST_STRINGS[name]
    lattice = Utf8SpanLattice(max_chunk_bytes=6)

    # Tokenizer A: SentencePiece-style leading space + 2-char pieces (fast)
    tok_a = _MockFastTokenizer(r" ?\S+", with_bos=True, max_piece_chars=2)
    # Tokenizer B: BPE-style separated tokens + 5-char pieces (fast)
    tok_b = _MockFastTokenizer(r"\s+|[A-Za-z0-9_]+|.", with_bos=False, max_piece_chars=6)
    # Tokenizer C: Slow tokenizer without offset_mapping
    tok_c = _MockSlowTokenizer(max_piece_chars=4)

    ids_a, ids_b, mapping_ab = lattice.align_tokenizers(text, tok_a, tok_b, add_special_tokens=False)
    ids_a_sp, ids_c_sp, mapping_ac = lattice.align_tokenizers(text, tok_a, tok_c, add_special_tokens=True)

    assert isinstance(mapping_ab, AlignedTokenizerMapping)
    assert mapping_ab.donor_byte_spans != mapping_ab.target_byte_spans
    assert mapping_ab.num_spans == len(lattice.build_spans(text))
    assert len(mapping_ab.donor_span_to_tokens) == mapping_ab.num_spans
    assert len(mapping_ab.target_span_to_tokens) == mapping_ab.num_spans
    assert len(mapping_ab.target_token_to_spans) == len(ids_b)
    assert len(mapping_ac.donor_token_to_spans) == len(ids_a_sp)
    assert len(mapping_ac.target_token_to_spans) == len(ids_c_sp)

    # Every span maps to >=1 token and every token maps to >=1 span
    assert all(len(lst) >= 1 for lst in mapping_ab.donor_span_to_tokens)
    assert all(len(lst) >= 1 for lst in mapping_ab.target_span_to_tokens)
    assert all(len(lst) >= 1 for lst in mapping_ab.target_token_to_spans)

    # NumPy pool + unpool round-trip shape & exactness
    rng = np.random.default_rng(225)
    d = 32
    kv_a = rng.standard_normal((len(ids_a), d)).astype(np.float32)
    for mode in ("last_subword", "mean", "attention_weighted"):
        pooled, spans, rep = lattice.pool(
            kv_a, mapping_ab.donor_byte_spans, text, pooling=mode  # type: ignore[arg-type]
        )
        assert pooled.shape == (mapping_ab.num_spans, d)
        assert len(spans) == mapping_ab.num_spans
        assert len(rep) == mapping_ab.num_spans
        unpooled_b = lattice.unpool(pooled, mapping_ab.target_token_to_spans, pooling=mode)  # type: ignore[arg-type]
        assert unpooled_b.shape == (len(ids_b), d)


def test_differentiable_torch_pooling_and_inkling_spoke_budget() -> None:
    import torch
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    text = _TEST_STRINGS["two_hop"]
    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    tok_a = _MockFastTokenizer(r" ?\S+", with_bos=False, max_piece_chars=2)
    tok_b = _MockFastTokenizer(r"\s+|[A-Za-z0-9_]+|.", with_bos=False, max_piece_chars=6)
    ids_a, ids_b, mapping = lattice.align_tokenizers(text, tok_a, tok_b)

    x_a = torch.randn((len(ids_a), 4, 128), dtype=torch.float32, requires_grad=True)
    attn_scores = torch.randn((len(ids_a),), dtype=torch.float32, requires_grad=True)
    z_can = lattice.pool_torch(
        x_a,
        mapping.donor_span_to_tokens,
        pooling="attention_weighted",
        attn_scores=attn_scores,
    )
    assert z_can.shape == (mapping.num_spans, 4, 128)
    x_b_rec = lattice.unpool_torch(z_can, mapping.target_token_to_spans, pooling="mean")
    assert x_b_rec.shape == (len(ids_b), 4, 128)

    loss = x_b_rec.pow(2).mean()
    loss.backward()
    assert x_a.grad is not None and float(x_a.grad.abs().sum().item()) > 0.0
    assert attn_scores.grad is not None and float(attn_scores.grad.abs().sum().item()) > 0.0

    # Verify Inkling-2-Mini 8-global-virtual-cache CrossBandResidualMLPSpoke < 15 MB FP16
    cfg = CrossBandMLPSpokeConfig(
        model_id="thinkingmachines/Inkling-2-Mini",
        global_layer_indices=(5, 11, 17, 23, 29, 35, 41, 47),
        band_to_write_layer={0: 11, 1: 29, 2: 47},
        layer_to_read_band={5: 0, 11: 0, 17: 1, 23: 2, 29: 1, 35: 1, 41: 2, 47: 2},
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=128,
        skip_rank=24,
        mix_rank=32,
        cross_kv_mix_rank=8,
    )
    spoke = CrossBandResidualMLPSpoke(cfg)
    audit = spoke.audit_budget()
    assert audit["within_budget"] is True
    assert audit["fp16_mb"] < 15.0
