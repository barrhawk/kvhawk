"""CPU unit tests for KVHawk v1.2.1 `specstream_cudagraph.py` (STRICT ZERO_TORCH_OK)."""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import kvhawk.specstream_cudagraph as scg


def test_zero_torch_ok_at_import() -> None:
    """Importing `kvhawk.specstream_cudagraph` must NEVER import torch, triton, or transformers."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert "transformers" not in sys.modules
    assert scg.SPECSTREAM_CUDAGRAPH_SCHEMA == "kvhawk.specstream_cudagraph_kvh027/v1"


def test_cudagraph_draft_config_buffer_sizing_qwen05b() -> None:
    """Verify exact static KV, RoPE, mask, and total VRAM sizing for Qwen2.5-Coder-0.5B."""
    cfg = scg.CUDAGraphDraftConfig(
        num_layers=24,
        num_q_heads=14,
        num_kv_heads=2,
        head_dim=64,
        max_seq_len=16640,
        max_gamma=8,
        dtype_bytes=2,
    )
    assert cfg.gqa_group_size == 7
    # Per layer: 2 (K,V) * 2 heads * 16640 tokens * 64 dim * 2 bytes = 8,519,680 B
    assert cfg.kv_bytes_per_layer == 2 * 2 * 16640 * 64 * 2
    assert cfg.total_static_kv_bytes == 24 * cfg.kv_bytes_per_layer
    # ~195 MiB total static KV for 16K draft cache
    assert 190.0 < cfg.total_static_kv_bytes / (1024 * 1024) < 200.0
    assert cfg.rope_table_bytes == 2 * 16640 * 64 * 2
    assert cfg.mask_buffer_bytes == 16640 * 10
    assert cfg.total_static_buffer_bytes > cfg.total_static_kv_bytes

    with pytest.raises(ValueError):
        scg.CUDAGraphDraftConfig(num_q_heads=15, num_kv_heads=2)
    with pytest.raises(ValueError):
        scg.CUDAGraphDraftConfig(max_seq_len=32)


def test_layer_slab_layout_alignment_and_disjointness() -> None:
    """Verify 16-byte alignment, disjointness, and compression of coalesced KVH-027 slabs."""
    for bits in (4, 3):
        layout = scg.compute_layer_slab_layout(
            num_kv_heads=4,
            seq_len=16384,
            head_dim=128,
            bits=bits,
        )
        keys = ("k_packed", "v_packed", "k_scale", "v_scale")
        prev_end = 0
        for k in keys:
            off, nb = layout[k]
            assert off % 16 == 0, f"{k} offset {off} not 16-byte aligned"
            assert off >= prev_end, f"{k} overlaps previous field"
            assert nb > 0
            prev_end = off + nb
        total_off, total_nb = layout["total"]
        assert total_off == 0
        assert total_nb >= prev_end
        assert total_nb % 16 == 0

        # Compare against BF16 per-layer bytes: 2 * 4 * 16384 * 128 * 2 = 33,554,432 B
        bf16_layer = 2 * 4 * 16384 * 128 * 2
        ratio = bf16_layer / total_nb
        if bits == 4:
            assert 3.85 < ratio < 3.90
        else:
            assert 5.10 < ratio < 5.15


def test_multi_query_online_lse_equivalence_vs_monolithic_causal_attention() -> None:
    """Verify exact equivalence between prefix+causal-tail online-LSE merge and monolithic causal attention."""
    rng = np.random.default_rng(121)
    b, h_q, h_kv, d = 1, 28, 4, 128
    s_pref = 64
    q_len = 6  # gamma=5 -> q_len=6
    scale = 1.0 / math.sqrt(d)

    q = rng.standard_normal((b, h_q, q_len, d)).astype(np.float32) * 0.5
    k_pref = rng.standard_normal((b, h_kv, s_pref, d)).astype(np.float32) * 0.5
    v_pref = rng.standard_normal((b, h_kv, s_pref, d)).astype(np.float32) * 0.5
    k_tail = rng.standard_normal((b, h_kv, q_len, d)).astype(np.float32) * 0.5
    v_tail = rng.standard_normal((b, h_kv, q_len, d)).astype(np.float32) * 0.5

    merged = scg.merge_prefix_and_causal_tail_numpy(q, k_pref, v_pref, k_tail, v_tail, scale=scale)

    # Monolithic ground truth: concat [prefix, tail] with causal mask on tail
    k_full = np.repeat(np.concatenate([k_pref, k_tail], axis=2), h_q // h_kv, axis=1).astype(np.float64)
    v_full = np.repeat(np.concatenate([v_pref, v_tail], axis=2), h_q // h_kv, axis=1).astype(np.float64)
    scores = np.einsum("bhqd,bhsd->bhqs", q.astype(np.float64), k_full) * scale
    mask = np.zeros((q_len, s_pref + q_len), dtype=bool)
    mask[:, s_pref:] = np.triu(np.ones((q_len, q_len), dtype=bool), k=1)
    scores = np.where(mask[None, None, :, :], -np.inf, scores)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ref = np.einsum("bhqs,bhsd->bhqd", probs, v_full).astype(np.float32)

    max_err = float(np.max(np.abs(merged - ref)))
    assert max_err < 1e-5, f"Online-LSE merge error too high: {max_err}"

    # Also test empty prefix edge case (s_pref == 0)
    k_empty = np.zeros((b, h_kv, 0, d), dtype=np.float32)
    v_empty = np.zeros((b, h_kv, 0, d), dtype=np.float32)
    merged_empty = scg.merge_prefix_and_causal_tail_numpy(q, k_empty, v_empty, k_tail, v_tail, scale=scale)
    assert merged_empty.shape == (b, h_q, q_len, d)
    assert np.all(np.isfinite(merged_empty))


def test_speculative_step_state_transition_accept_reject_and_full_accept() -> None:
    """Verify speculative accept/reject token emission and exact KV cache rewind lengths."""
    vocab = 32

    def _logits_for_targets(target_toks: list[int]) -> np.ndarray:
        arr = np.full((len(target_toks), vocab), -10.0, dtype=np.float32)
        for i, tok in enumerate(target_toks):
            arr[i, tok] = 10.0
        return arr

    # Case 1: 0 accepted (first draft token rejected)
    tr0 = scg.speculative_step_state_transition(
        prefix_len=8192,
        draft_ids=[5, 6, 7, 8],
        target_logits=_logits_for_targets([9, 6, 7, 8, 10]),
    )
    assert tr0["n_accepted"] == 0
    assert tr0["emitted"] == [9]
    assert tr0["target_new_len"] == 8193
    assert tr0["draft_truncate_len"] == 8193
    assert tr0["draft_needs_bonus_catchup"] is False
    assert tr0["next_anchor_token"] == 9

    # Case 2: Partial accept (2 of 4 accepted + 1 correction token)
    tr2 = scg.speculative_step_state_transition(
        prefix_len=8192,
        draft_ids=[5, 6, 7, 8],
        target_logits=_logits_for_targets([5, 6, 20, 8, 10]),
    )
    assert tr2["n_accepted"] == 2
    assert tr2["emitted"] == [5, 6, 20]
    assert tr2["target_new_len"] == 8195
    assert tr2["draft_truncate_len"] == 8195
    assert tr2["draft_needs_bonus_catchup"] is False
    assert tr2["next_anchor_token"] == 20

    # Case 3: Full accept (4 of 4 accepted + bonus token -> draft needs 1 bonus catchup step)
    tr4 = scg.speculative_step_state_transition(
        prefix_len=8192,
        draft_ids=[5, 6, 7, 8],
        target_logits=_logits_for_targets([5, 6, 7, 8, 25]),
    )
    assert tr4["n_accepted"] == 4
    assert tr4["emitted"] == [5, 6, 7, 8, 25]
    assert tr4["target_new_len"] == 8197
    assert tr4["draft_truncate_len"] is None
    assert tr4["draft_needs_bonus_catchup"] is True
    assert tr4["next_anchor_token"] == 25

    # Verify target_argmax_ids fast-path matches dense target_logits identically
    for t_toks in ([9, 6, 7, 8, 10], [5, 6, 20, 8, 10], [5, 6, 7, 8, 25]):
        a = scg.speculative_step_state_transition(
            prefix_len=8192,
            draft_ids=[5, 6, 7, 8],
            target_logits=_logits_for_targets(t_toks),
        )
        b = scg.speculative_step_state_transition(
            prefix_len=8192,
            draft_ids=[5, 6, 7, 8],
            target_argmax_ids=t_toks,
        )
        assert a == b


def test_telemetry_math_and_serialization() -> None:
    """Verify exact speedups, alpha, tok/step, H2D hidden %, and PCIe BW calculations."""
    t = scg.SpecStreamCUDAGraphTelemetry(
        seq_len=16384,
        gamma=4,
        bits=4,
        draft_step_ms=4.5,
        draft_round_ms=18.0,
        target_verify_ms=68.0,
        steady_decode_ms=1720.0,
        steady_tokens_generated=64,
        spec_rounds=20,
        draft_tokens_proposed=80,
        draft_tokens_accepted=44,
        pure_dma_ms=20.0,
        pure_compute_ms=68.0,
        overlapped_wall_ms=68.5,
        packed_wire_bytes=242_221_056,
        bf16_wire_bytes=939_524_096,
        resident_kv_bytes=242_221_056,
        draft_static_kv_bytes=204_472_320,
    )
    assert math.isclose(t.steady_tok_s, 64.0 / 1.72, rel_tol=1e-6)
    assert math.isclose(t.acceptance_rate_alpha, 44 / 80, rel_tol=1e-6)
    assert math.isclose(t.mean_tokens_per_step, (44 + 20) / 20, rel_tol=1e-6)
    assert math.isclose(t.draft_speedup_vs_eager, 25.9 / 4.5, rel_tol=1e-6)
    assert math.isclose(t.h2d_hidden_ms, 19.5, rel_tol=1e-6)
    assert math.isclose(t.h2d_hidden_pct, 97.5, rel_tol=1e-6)
    assert math.isclose(t.pcie_bw_gbps, 242_221_056 / 1e9 / 0.02, rel_tol=1e-6)
    assert math.isclose(t.wire_compression_ratio, 939_524_096 / 242_221_056, rel_tol=1e-6)

    d = t.to_dict()
    assert d["schema"] == scg.SPECSTREAM_CUDAGRAPH_SCHEMA
    assert d["h2d_hidden_pct"] == 97.5
    assert "torch" not in sys.modules
