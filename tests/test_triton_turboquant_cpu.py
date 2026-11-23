#!/usr/bin/env python3
"""CPU verification unit tests (`TRITON_INTERPRET=1`) for `triton_turboquant_attn.py`.

Verifies all 5 Stage-1 parity & correctness gates:
  1. Split-K Decode (`C=1`, `num_splits=4`, non-divisible `K_len=300`) for `D=64` and `D=512`,
     `v_mse_bits in (2, 3)`: matches `H1B.turboquant_tiled_attention_fast(..., use_bf16_bmm=False)`
     with `max_abs_diff < 1e-4`.
  2. Tiled Prefill (`C=37`, non-multiple `K_len=149`) for `D=64` and `D=512`, both causal and
     non-causal, `v_mse_bits in (2, 3)`: matches PyTorch reference with `max_abs_diff < 1e-4`, zero NaNs.
  3. GQA group parity (`H_q=8, H_kv=1` matching E2B AND `H_q=16, H_kv=2` matching 26B-A4B).
  4. `PreallocTurboQuantKVCache` dynamic growth + `snapshot_state()` / `restore_state()` bit-exactness.
  5. End-to-End Mock `Gemma4ForCausalLM` (`D=64`) parity vs. `H1B.chunked_prefill_and_generate_turboquant_fast`.
"""
from __future__ import annotations

import math

import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import triton_turboquant_attn as TTQ


def _make_packed_kv(codec: TQ.TurboQuantCodec, h_kv: int, k_len: int, slice_from_cap: int = 0):
    k = torch.randn(1, h_kv, k_len, codec.dim)
    v = torch.randn(1, h_kv, k_len, codec.dim)
    # Inject RoPE-like outliers
    k[:, :, :, 0] *= 15.0
    k[:, :, :, 5] *= 8.0
    kp = codec.quantize_keys(k)
    vp = codec.quantize_values(v)
    if slice_from_cap > k_len:
        # Simulate sliced views from PreallocTurboQuantKVCache (stride_h > K_len * cols)
        kp_big = {
            fk: torch.empty((1, h_kv, slice_from_cap, t.shape[-1]), dtype=t.dtype)
            for fk, t in kp.items()
        }
        vp_big = {
            fv: torch.empty((1, h_kv, slice_from_cap, t.shape[-1]), dtype=t.dtype)
            for fv, t in vp.items()
        }
        for fk, t in kp.items():
            kp_big[fk][:, :, :k_len, :].copy_(t)
        for fv, t in vp.items():
            vp_big[fv][:, :, :k_len, :].copy_(t)
        kp = {fk: t[:, :, :k_len, :] for fk, t in kp_big.items()}
        vp = {fv: t[:, :, :k_len, :] for fv, t in vp_big.items()}
    return kp, vp


def test_splitk_decode_parity():
    torch.manual_seed(101)
    for dim in (64, 512):
        for v_bits in (2, 3):
            codec = TQ.TurboQuantCodec(dim=dim, k_mse_bits=2, v_mse_bits=v_bits, seed=11, device=torch.device("cpu"))
            kp, vp = _make_packed_kv(codec, h_kv=1, k_len=300, slice_from_cap=384)
            q = torch.randn(1, 8, 1, dim)
            scale = 1.0 / math.sqrt(dim)

            ref = H1B.turboquant_tiled_attention_fast(
                q, kp, vp, codec, scale=scale, causal_from_end=False,
                q_block=1, kv_block=128, use_bf16_bmm=False,
            )
            tri = TTQ.turboquant_attention_triton(
                q, kp, vp, codec, scale=scale, causal_from_end=False,
                use_bf16_dot=False, num_splits_override=4, block_n=64,
            )
            diff = float((ref - tri).abs().max().item())
            assert torch.isfinite(tri).all()
            assert diff < 1e-4, f"SplitK parity failed dim={dim} v_bits={v_bits}: diff={diff}"
            print(f"[TEST 1 PASS] Split-K Decode D={dim:3d} V={v_bits}b (K=300, splits=4) | max_abs_diff={diff:.3e}")


def test_prefill_parity():
    torch.manual_seed(202)
    for dim in (64, 512):
        for v_bits in (2, 3):
            for causal in (True, False):
                codec = TQ.TurboQuantCodec(dim=dim, k_mse_bits=2, v_mse_bits=v_bits, seed=22, device=torch.device("cpu"))
                kp, vp = _make_packed_kv(codec, h_kv=1, k_len=149, slice_from_cap=256)
                q = torch.randn(1, 8, 37, dim)
                scale = 1.0 / math.sqrt(dim)

                ref = H1B.turboquant_tiled_attention_fast(
                    q, kp, vp, codec, scale=scale, causal_from_end=causal,
                    q_block=32, kv_block=64, use_bf16_bmm=False,
                )
                tri = TTQ.turboquant_attention_triton(
                    q, kp, vp, codec, scale=scale, causal_from_end=causal,
                    use_bf16_dot=False, block_m=32, block_n=64,
                )
                diff = float((ref - tri).abs().max().item())
                assert torch.isfinite(tri).all()
                assert diff < 1e-4, f"Prefill parity failed dim={dim} v={v_bits} causal={causal}: diff={diff}"
                print(f"[TEST 2 PASS] Prefill D={dim:3d} V={v_bits}b causal={str(causal):5s} (C=37, K=149) | max_abs_diff={diff:.3e}")


def test_gqa_parity():
    torch.manual_seed(303)
    for h_q, h_kv in ((8, 1), (16, 2)):
        dim = 128
        codec = TQ.TurboQuantCodec(dim=dim, k_mse_bits=2, v_mse_bits=3, seed=33, device=torch.device("cpu"))
        kp, vp = _make_packed_kv(codec, h_kv=h_kv, k_len=193, slice_from_cap=256)
        scale = 1.0 / math.sqrt(dim)

        q_dec = torch.randn(1, h_q, 1, dim)
        ref_dec = H1B.turboquant_tiled_attention_fast(
            q_dec, kp, vp, codec, scale=scale, causal_from_end=False,
            q_block=1, kv_block=64, use_bf16_bmm=False,
        )
        tri_dec = TTQ.turboquant_attention_triton(
            q_dec, kp, vp, codec, scale=scale, causal_from_end=False,
            use_bf16_dot=False, num_splits_override=3, block_n=64,
        )
        diff_dec = float((ref_dec - tri_dec).abs().max().item())
        assert diff_dec < 1e-4

        q_pre = torch.randn(1, h_q, 35, dim)
        ref_pre = H1B.turboquant_tiled_attention_fast(
            q_pre, kp, vp, codec, scale=scale, causal_from_end=True,
            q_block=32, kv_block=64, use_bf16_bmm=False,
        )
        tri_pre = TTQ.turboquant_attention_triton(
            q_pre, kp, vp, codec, scale=scale, causal_from_end=True,
            use_bf16_dot=False, block_m=32, block_n=64,
        )
        diff_pre = float((ref_pre - tri_pre).abs().max().item())
        assert diff_pre < 1e-4
        print(f"[TEST 3 PASS] GQA H_q={h_q:2d}, H_kv={h_kv} | dec_diff={diff_dec:.3e} | pre_diff={diff_pre:.3e}")


def _build_mock_model() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=10,
        num_kv_shared_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=32,
        sliding_window=16,
        max_position_embeddings=512,
        layer_types=["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"],
        attention_k_eq_v=True,
    )
    return Gemma4ForCausalLM(cfg).eval()


def test_prealloc_snapshot_restore():
    torch.manual_seed(404)
    m = _build_mock_model()
    body = torch.randint(1, 200, (1, 96))
    q_a = torch.randint(1, 200, (1, 16))
    q_b = torch.randint(1, 200, (1, 20))

    # Start with tiny max_seq_len=32 to force dynamic buffer growth (32 -> 4096)
    cache = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=32)
    TTQ.prefill_into_cache_triton(m, body, cache, chunk_size=32, use_bf16_dot=False)
    assert cache.seq_len == 96 and cache.layer_len[4] == 96
    assert cache.memory_mib() < cache.allocated_mib()

    snap = cache.snapshot_state()
    res_a = TTQ.generate_from_cache_triton(m, cache, q_a, max_new_tokens=6, eos_ids={1}, chunk_size=32, use_bf16_dot=False)
    assert cache.seq_len == 96 + 16 + res_a["decode_steps"]

    cache.restore_state(snap)
    assert cache.seq_len == 96 and cache.layer_len[4] == 96
    res_b_snap = TTQ.generate_from_cache_triton(m, cache, q_b, max_new_tokens=6, eos_ids={1}, chunk_size=32, use_bf16_dot=False)

    # Compare against completely fresh cache fed `cat([body, q_b])`
    cache_fresh = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=0)
    TTQ.prefill_into_cache_triton(m, body, cache_fresh, chunk_size=32, use_bf16_dot=False)
    res_b_fresh = TTQ.generate_from_cache_triton(m, cache_fresh, q_b, max_new_tokens=6, eos_ids={1}, chunk_size=32, use_bf16_dot=False)

    assert res_b_snap["generated_ids"] == res_b_fresh["generated_ids"], (
        f"Snapshot mismatch: {res_b_snap['generated_ids']} vs {res_b_fresh['generated_ids']}"
    )
    print(f"[TEST 4 PASS] Prealloc growth + snapshot/restore EXACT: {res_b_snap['generated_ids']}")


def test_e2e_mock_gemma4_parity():
    torch.manual_seed(505)
    m = _build_mock_model()
    ids = torch.randint(1, 200, (1, 73))
    with torch.no_grad():
        ref = H1B.chunked_prefill_and_generate_turboquant_fast(
            m, ids, chunk_size=32, max_new_tokens=8, eos_ids={1},
            k_mse_bits=2, v_mse_bits=3, kv_block=32, q_block=16,
        )
        tri = TTQ.chunked_prefill_and_generate_triton(
            m, ids, chunk_size=32, max_new_tokens=8, eos_ids={1},
            k_mse_bits=2, v_mse_bits=3, use_bf16_dot=False,
        )
    assert ref["generated_ids"] == tri["generated_ids"], f"E2E mismatch: ref={ref['generated_ids']} vs tri={tri['generated_ids']}"
    assert abs(ref["kv_cache_mib"] - tri["kv_cache_mib"]) < 1e-2
    print(f"[TEST 5 PASS] E2E Mock Gemma-4 parity EXACT: tokens={tri['generated_ids']} | kv={tri['kv_cache_mib']} MiB")


def main():
    test_splitk_decode_parity()
    test_prefill_parity()
    test_gqa_parity()
    test_prealloc_snapshot_restore()
    test_e2e_mock_gemma4_parity()
    print("ALL_TRITON_TURBOQUANT_CPU_TESTS_PASSED!")


if __name__ == "__main__":
    main()
