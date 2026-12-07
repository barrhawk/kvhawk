"""CPU unit tests for KVHawk v1.2.0 SpecStream (KVH-249) overlapped PCIe DMA & online-LSE."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import kvhawk.specstream_dma as specstream
from kvhawk.specstream_dma import (
    SPECSTREAM_DMA_SCHEMA,
    OnlineLSEState,
    OverlapTelemetry,
    SpecStreamChunkSchedule,
    SpecStreamConfig,
    dequantize_turboquant_3bit_chunk,
    full_sequence_attention_reference_numpy,
    merge_lse_states,
    online_lse_chunk_update,
    pack_3bit_indices,
    quantize_turboquant_3bit_chunk,
    unpack_3bit_indices,
    verify_greedy_speculative_tokens,
    verify_speculative_chunks_numpy,
    walsh_hadamard_1d_numpy,
)


def test_zero_torch_import_purity() -> None:
    """STRICT ZERO_TORCH_OK: importing kvhawk.specstream_dma must never load torch/triton."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert specstream.SPECSTREAM_DMA_SCHEMA == SPECSTREAM_DMA_SCHEMA


@pytest.mark.parametrize(
    "seq_len,chunk_tokens,num_buffers",
    [
        (8192, 1024, 2),
        (16384, 2048, 2),
        (8500, 1024, 2),  # uneven tail chunk
        (4096, 512, 3),  # triple-buffered ring
        (1024, 1024, 2),  # single chunk edge case
    ],
)
def test_double_buffer_schedule_invariants(
    seq_len: int, chunk_tokens: int, num_buffers: int
) -> None:
    cfg = SpecStreamConfig(
        num_layers=28,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        seq_len=seq_len,
        chunk_tokens=chunk_tokens,
        gamma=6,
        num_buffers=num_buffers,
        bits=3,
        sink_tokens=4,
    )
    sched = SpecStreamChunkSchedule.from_config(cfg)
    audit = sched.verify_invariants(strict=True)
    assert audit["ok"] is True
    assert audit["num_chunks"] == cfg.num_chunks
    assert audit["num_stages"] == cfg.num_chunks + 1
    assert audit["num_overlapped_stages"] == max(0, cfg.num_chunks - 1)
    assert cfg.compression_ratio > 5.0  # ~5.11x for 3-bit + FP16 norm

    # Explicit slot-disjointness check on every overlapped stage
    for st in sched.stages:
        if st.is_overlapped:
            assert st.prefetch_slot != st.compute_slot

    # Layer-chunk schedule length matches num_layers * num_chunks
    flat = sched.layer_chunk_schedule()
    assert len(flat) == cfg.num_layers * cfg.num_chunks

    # Analytical overlap ceiling check
    ceil = sched.estimate_overlap_ceiling(chunk_h2d_ms=1.5, chunk_compute_ms=2.0)
    if cfg.num_chunks > 1:
        assert ceil["hidden_pct"] > 50.0
        assert ceil["overlapped_ms"] < ceil["serialized_ms"]
        assert ceil["speedup"] > 1.0


def test_config_validation_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="num_buffers"):
        SpecStreamConfig(num_buffers=1)
    with pytest.raises(ValueError, match="divisible"):
        SpecStreamConfig(num_q_heads=28, num_kv_heads=5)
    with pytest.raises(ValueError, match="head_dim"):
        SpecStreamConfig(head_dim=100)
    with pytest.raises(ValueError, match="bits"):
        SpecStreamConfig(bits=5)


@pytest.mark.parametrize("gamma", [4, 6, 8])
def test_online_lse_multi_query_exact_equivalence_vs_full_sequence(gamma: int) -> None:
    """Multi-chunk online LSE merge matches monolithic attention to machine precision."""
    rng = np.random.default_rng(249 + gamma)
    h_q, h_kv, head_dim = 28, 4, 64
    q_len = gamma + 1  # gamma draft tokens + 1 anchor token verified simultaneously
    chunk_sizes = [128, 256, 73, 191, 64]  # intentionally irregular chunk boundaries

    # Include large-magnitude entries to stress softmax numerical stability
    q = rng.standard_normal((h_q, q_len, head_dim)) * 2.5
    k_chunks = [rng.standard_normal((h_kv, lc, head_dim)) * 2.0 for lc in chunk_sizes]
    v_chunks = [rng.standard_normal((h_kv, lc, head_dim)) for lc in chunk_sizes]
    k_draft = rng.standard_normal((h_kv, q_len, head_dim)) * 2.0
    v_draft = rng.standard_normal((h_kv, q_len, head_dim))

    k_prefix = np.concatenate(k_chunks, axis=1)
    v_prefix = np.concatenate(v_chunks, axis=1)

    # 1. Prefix-only multi-query verification
    out_stream_prefix, state_prefix = verify_speculative_chunks_numpy(
        q, k_chunks, v_chunks, dtype=np.float64
    )
    out_ref_prefix = full_sequence_attention_reference_numpy(
        q, k_prefix, v_prefix, dtype=np.float64
    )
    assert state_prefix.tokens_merged == sum(chunk_sizes)
    assert np.max(np.abs(out_stream_prefix - out_ref_prefix)) < 1e-12

    # 2. Prefix chunks + causal draft self-attention (exact speculative verification)
    out_stream_full, state_full = verify_speculative_chunks_numpy(
        q, k_chunks, v_chunks, k_draft=k_draft, v_draft=v_draft, dtype=np.float64
    )
    out_ref_full = full_sequence_attention_reference_numpy(
        q, k_prefix, v_prefix, k_draft=k_draft, v_draft=v_draft, dtype=np.float64
    )
    assert state_full.tokens_merged == sum(chunk_sizes) + q_len
    assert np.max(np.abs(out_stream_full - out_ref_full)) < 1e-12

    # 3. Float32 numerical parity
    out_stream_f32, _ = verify_speculative_chunks_numpy(
        q.astype(np.float32),
        [k.astype(np.float32) for k in k_chunks],
        [v.astype(np.float32) for v in v_chunks],
        k_draft=k_draft.astype(np.float32),
        v_draft=v_draft.astype(np.float32),
        dtype=np.float32,
    )
    assert np.max(np.abs(out_stream_f32 - out_ref_full)) < 1e-5


def test_online_lse_associative_arbitrary_order_merge() -> None:
    """Pairwise `merge_lse_states` is associative and order-independent."""
    rng = np.random.default_rng(777)
    h_q, h_kv, q_len, d = 8, 2, 5, 32
    q = rng.standard_normal((h_q, q_len, d))
    ks = [rng.standard_normal((h_kv, 40, d)) for _ in range(4)]
    vs = [rng.standard_normal((h_kv, 40, d)) for _ in range(4)]

    partials = [
        online_lse_chunk_update(OnlineLSEState.empty(h_q, q_len, d), q, k, v)
        for k, v in zip(ks, vs)
    ]

    # Forward sequential merge
    fwd = partials[0]
    for p in partials[1:]:
        fwd = merge_lse_states(fwd, p)

    # Reverse sequential merge
    rev = partials[-1]
    for p in reversed(partials[:-1]):
        rev = merge_lse_states(rev, p)

    # Balanced tree merge: (0+1) + (2+3)
    tree = merge_lse_states(
        merge_lse_states(partials[0], partials[1]),
        merge_lse_states(partials[2], partials[3]),
    )

    assert np.max(np.abs(fwd.finalize() - rev.finalize())) < 1e-12
    assert np.max(np.abs(fwd.finalize() - tree.finalize())) < 1e-12
    assert np.max(np.abs(fwd.logsumexp() - tree.logsumexp())) < 1e-12


def test_turboquant_3bit_pack_unpack_and_chunked_attention() -> None:
    """Bit-exact 3-bit packing, FWHT involution, sink preservation, and attention fidelity."""
    rng = np.random.default_rng(120)
    # 1. Exact bit-packing roundtrip
    idx = rng.integers(0, 8, size=(4, 128, 128), dtype=np.uint8)
    packed = pack_3bit_indices(idx)
    assert packed.shape == (4, 128, 48)
    unpacked = unpack_3bit_indices(packed, head_dim=128)
    assert np.array_equal(idx, unpacked)

    # 2. FWHT orthogonality / involution
    x = rng.standard_normal((4, 32, 128)).astype(np.float32)
    x_rt = walsh_hadamard_1d_numpy(walsh_hadamard_1d_numpy(x))
    assert np.max(np.abs(x - x_rt)) < 1e-5

    # 3. Quantize/dequantize chunk with 4 sink tokens
    h_kv, seq_c, d = 4, 256, 128
    k_orig = rng.standard_normal((h_kv, seq_c, d)).astype(np.float32)
    v_orig = rng.standard_normal((h_kv, seq_c, d)).astype(np.float32)
    # Inject large sink outliers in first 4 tokens
    k_orig[:, :4, :] *= 15.0
    v_orig[:, :4, :] *= 10.0

    k_packed = quantize_turboquant_3bit_chunk(k_orig, sink_tokens=4)
    v_packed = quantize_turboquant_3bit_chunk(v_orig, sink_tokens=4)
    bf16_bytes = h_kv * seq_c * d * 2
    # 4 FP16 sink tokens out of 256 -> ~4.81x on chunk 0 (5.12x on all non-sink chunks)
    assert (bf16_bytes / k_packed.nbytes) > 4.8
    k_packed_nosink = quantize_turboquant_3bit_chunk(k_orig, sink_tokens=0)
    assert (bf16_bytes / k_packed_nosink.nbytes) > 5.1

    k_deq = dequantize_turboquant_3bit_chunk(k_packed)
    v_deq = dequantize_turboquant_3bit_chunk(v_packed)
    # Sink tokens preserved to FP16 precision
    assert np.max(np.abs(k_deq[:, :4, :] - k_orig[:, :4, :].astype(np.float16))) == 0.0
    # Overall attention output cosine similarity > 0.97
    q = rng.standard_normal((16, 7, d)).astype(np.float32)
    out_ref, _ = verify_speculative_chunks_numpy(q, [k_orig], [v_orig], dtype=np.float32)
    out_3bit, _ = verify_speculative_chunks_numpy(q, [k_deq], [v_deq], dtype=np.float32)
    cos = float(
        np.sum(out_ref * out_3bit)
        / (np.linalg.norm(out_ref) * np.linalg.norm(out_3bit) + 1e-12)
    )
    assert cos > 0.97


def test_verify_greedy_speculative_tokens() -> None:
    vocab = 32
    draft = [3, 7, 11, 19]

    # Case 1: all 4 accepted + bonus token 25
    logits_all = np.full((5, vocab), -10.0)
    for i, tok in enumerate(draft + [25]):
        logits_all[i, tok] = 5.0
    emitted, acc = verify_greedy_speculative_tokens(draft, logits_all)
    assert acc == 4
    assert emitted == [3, 7, 11, 19, 25]

    # Case 2: mismatch at index 2 -> accept [3, 7] + correction token 14
    logits_part = logits_all.copy()
    logits_part[2, 11] = -10.0
    logits_part[2, 14] = 8.0
    emitted, acc = verify_greedy_speculative_tokens(draft, logits_part)
    assert acc == 2
    assert emitted == [3, 7, 14]

    # Case 3: mismatch at index 0 -> 0 accepted + 1 target token 2
    logits_zero = logits_all.copy()
    logits_zero[0, 3] = -10.0
    logits_zero[0, 2] = 9.0
    emitted, acc = verify_greedy_speculative_tokens(draft, logits_zero)
    assert acc == 0
    assert emitted == [2]


def test_overlap_telemetry_calculations() -> None:
    tel = OverlapTelemetry(
        total_bytes_3bit=91_750_400,
        total_bytes_bf16=469_762_048,
        h2d_serialized_bf16_ms=32.0,
        h2d_serialized_3bit_ms=6.5,
        h2d_dma_total_ms=6.5,
        compute_total_ms=14.0,
        overlapped_wall_ms=15.0,
        arm1_ttft_ms=54.0,
        arm2_ttft_ms=30.0,
        arm3_ttft_ms=15.0,
        arm1_tok_s=40.0,
        arm2_tok_s=42.0,
        arm3_tok_s=105.0,
        draft_tokens_proposed=120,
        draft_tokens_accepted=96,
        spec_rounds=20,
        gamma=6,
        seq_len=8192,
    )
    # Hidden = (6.5 + 14.0) - 15.0 = 5.5 ms -> 5.5 / 6.5 = 84.615%
    assert abs(tel.h2d_latency_hidden_ms - 5.5) < 1e-9
    assert abs(tel.h2d_latency_hidden_pct - (5.5 / 6.5 * 100.0)) < 1e-6
    assert abs(tel.pcie_bw_3bit_gbps - (91_750_400 / 1e9) / (6.5 / 1e3)) < 1e-6
    assert abs(tel.spec_acceptance_rate - 0.8) < 1e-9
    assert abs(tel.mean_tokens_per_step - ((96 + 20) / 20)) < 1e-9
    assert abs(tel.ttft_speedup_vs_arm1 - 3.6) < 1e-9
    assert abs(tel.ttft_speedup_vs_arm2 - 2.0) < 1e-9
    assert abs(tel.throughput_gain_vs_arm1_pct - 162.5) < 1e-6
    assert abs(tel.throughput_gain_vs_arm2_pct - 150.0) < 1e-6

    d = tel.to_dict()
    assert d["schema"] == SPECSTREAM_DMA_SCHEMA
    assert d["h2d_latency_hidden_pct"] == 84.62
    assert d["compression_ratio"] > 5.1
