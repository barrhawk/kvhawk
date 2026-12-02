#!/usr/bin/env python3
"""CPU + TRITON_INTERPRET=1 verification tests for KVHawk v0.5.0 Track A Block Speculation.

Verifies:
  1. Zero-PyTorch subprocess import contract (`import kvhawk, kvhawk.block_speculation`
     never loads `torch`, `triton`, `transformers`, `modal`, or `colab`).
  2. `ActiveCartridgeSuffixDrafter` Lock 3 invariants:
     - Strict tier precedence: `.kvlayer > active_tail > .kvimage`
     - Longest-match-first (`n in 6..3`)
     - `.kvlayer` tombstone exclusion (static, dynamic, replacement override, `LayerRecord` sync)
       with guaranteed `stale_tombstone_drafts == 0`
     - Clean `\\n` / `}` boundary snapping
     - Rolling O(1) incremental tail updates
     - Zero-overhead 1-token fallback (`[]`) on miss
     - `< 20 us` p50 CPU lookup latency benchmark
  3. Gate A3 (`TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES=""`) 0-token-drift parity:
     - 3 code/diff synthesis prompts echoing paged cartridge symbols on BOTH mock `E2B`
       (`K!=V`, KV-shared upper layers) and mock `26B-A4B` (`K==V`, 30-layer-style MoE)
     - Explicit O(1) zero-FLOP partial-accept rollback (`n_matched in {0, 1, K//2, K}`)
       asserting `recomputed_lower_tokens == 0` and exact KV cursor + sliding-window
       state parity vs 1-by-1 baseline on `PreallocTurboQuantKVCache` (`E2B` & `26B-A4B`)
       AND `TwoPointerKVCacheHandle` / `TwoPointerModelKVCache` (Pool 1 truncation with
       Pool 0 `data_ptr()` 100% unchanged!)
     - Deterministic near-tie GEMV/GEMM precision guard (`top1 - top2 < 1e-3`) triggering
       exact `C=1` FP32 argmax fallback cleanly
     - 1-token fallback on drafter miss
"""
from __future__ import annotations

import math
import subprocess
import sys

import pytest

from kvhawk.block_speculation import (
    BLOCK_SPEC_SCHEMA,
    ActiveCartridgeSuffixDrafter,
    CartridgeBlockTokens,
    TwoPointerModelKVCache,
    check_near_tie_margin,
    greedy_1by1_generate_triton,
    rollback_prealloc_kv_cache_o1,
    rollback_twoptr_kv_cache_o1,
    speculative_block_generate_triton,
)
from kvhawk.layers import LayerRecord

REQUIRED_TELEMETRY_KEYS = {
    "alpha_bar",
    "acceptance_rate",
    "draft_lookup_us_p50",
    "verify_passes",
    "recomputed_lower_tokens",
    "tok_per_s",
    "speedup_vs_1by1",
    "exact_token_match",
    "near_tie_guards_triggered",
    "stale_tombstone_drafts",
}


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Subprocess Import Contract
# ---------------------------------------------------------------------------
def test_zero_pytorch_import_subprocess():
    code = (
        "import sys, kvhawk, kvhawk.block_speculation; "
        "banned = [m for m in ('torch', 'triton', 'transformers', 'modal', 'colab') if m in sys.modules]; "
        "assert not banned, f'Forbidden modules imported: {banned}'; "
        "assert hasattr(kvhawk, 'ActiveCartridgeSuffixDrafter'); "
        "assert hasattr(kvhawk, 'speculative_block_generate_triton'); "
        "print('ZERO_PYTORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ZERO_PYTORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. ActiveCartridgeSuffixDrafter Lock 3 Unit & Latency Tests (Pure CPU)
# ---------------------------------------------------------------------------
def test_drafter_precedence_kvlayer_over_tail_over_kvimage():
    suffix = [101, 102, 103, 104]
    kvimage_cont = [201, 202, 203, 204, 205]
    tail_cont = [301, 302, 303, 304, 305]
    kvlayer_cont = [401, 402, 403, 404, 405]

    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=16,
        kvimage_blocks=[("img_0", suffix + kvimage_cont)],
        kvlayer_blocks=[("layer_0", suffix + kvlayer_cont)],
        active_tail=[9, 8] + suffix + tail_cont + [77, 78] + suffix,
    )

    # All 3 tiers match -> .kvlayer MUST win
    r1 = drafter.draft_with_meta()
    assert r1.source == "kvlayer"
    assert r1.block_id == "layer_0"
    assert r1.tokens == kvlayer_cont
    assert r1.matched_n == 4
    assert drafter.stale_tombstone_drafts == 0

    # Drop .kvlayer -> active_tail MUST win over .kvimage
    drafter.clear_kvlayer()
    r2 = drafter.draft_with_meta()
    assert r2.source == "active_tail"
    assert r2.tokens[: len(tail_cont)] == tail_cont
    assert r2.matched_n == 4

    # Remove tail match -> .kvimage wins
    drafter.reset_tail([50, 51] + suffix)
    r3 = drafter.draft_with_meta()
    assert r3.source == "kvimage"
    assert r3.block_id == "img_0"
    assert r3.tokens == kvimage_cont
    assert r3.matched_n == 4


def test_drafter_longest_match_first_n6_over_n3():
    # 6-gram in .kvimage vs only 3-gram in .kvlayer: longest match (n=6) beats shorter (n=3)
    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=16,
        kvimage_blocks=[("img_long", [10, 20, 30, 40, 50, 60, 70, 71, 72])],
        kvlayer_blocks=[("lay_short", [40, 50, 60, 99, 98, 97])],
    )
    res = drafter.draft_with_meta([10, 20, 30, 40, 50, 60])
    assert res.matched_n == 6
    assert res.source == "kvimage"
    assert res.tokens == [70, 71, 72]

    # When context only shares the 3-gram [40, 50, 60], .kvlayer beats .kvimage at n=3
    res3 = drafter.draft_with_meta([1, 2, 3, 40, 50, 60])
    assert res3.matched_n == 3
    assert res3.source == "kvlayer"
    assert res3.tokens == [99, 98, 97]


def test_drafter_kvlayer_tombstone_exclusion_and_layer_record_sync():
    # Base .kvimage has blocks 10 (to be tombstoned/deleted), 11 (to be shadowed & replaced), 12 (live)
    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=16,
        kvimage_blocks=[
            (10, [11, 12, 13, 14, 901, 902, 903]),
            (11, [21, 22, 23, 24, 801, 802, 803]),
            (12, [31, 32, 33, 34, 701, 702, 703]),
        ],
        tombstoned_block_ids=[10],
    )

    # Block 10 was tombstoned at init -> NEVER indexed or drafted
    assert drafter.add_kvimage_block(10, [11, 12, 13, 14, 999, 998]) is False
    r_dead = drafter.draft_with_meta([11, 12, 13, 14])
    assert r_dead.source == "miss"
    assert r_dead.tokens == []
    assert drafter.stale_tombstone_drafts == 0

    # Live block 11 works before tombstone
    assert drafter.draft([21, 22, 23, 24]) == [801, 802, 803]

    # Sync from a real KVHawk LayerRecord that shadows block 11 and adds overlay block 100000011
    rec = LayerRecord(
        name="patch_sched_fix",
        parent=None,
        mode="rw",
        base_bid=100_000_000,
        added_bids=[100_000_011],
        shadowed_bids=[11],
    )
    sync_info = drafter.sync_from_layer_records(
        [rec],
        block_tokens_by_id={100_000_011: [21, 22, 23, 24, 555, 556, 557]},
    )
    assert sync_info["kvlayer_blocks"] == 1
    assert 11 in drafter.tombstoned_block_ids

    r_patched = drafter.draft_with_meta([21, 22, 23, 24])
    assert r_patched.source == "kvlayer"
    assert r_patched.block_id == 100_000_011
    assert r_patched.tokens == [555, 556, 557]
    assert drafter.stale_tombstone_drafts == 0

    # Even if .kvlayer is dropped while tombstones stay active, tombstoned block 11 stays dead!
    drafter.clear_kvlayer(clear_tombstones=False)
    r_after_drop = drafter.draft_with_meta([21, 22, 23, 24])
    assert r_after_drop.source == "miss"
    assert r_after_drop.tokens == []
    assert drafter.stale_tombstone_drafts == 0

    # Live non-tombstoned block 12 remains untouched and draftable
    assert drafter.draft([31, 32, 33, 34]) == [701, 702, 703]


def test_drafter_boundary_snap_newline_and_brace():
    NL = 10
    BRACE = 125
    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=16,
        snap_token_ids=(NL, BRACE),
        min_snap_k=2,
        enable_boundary_snap=True,
        kvimage_blocks=[
            ("b_nl", [1, 2, 3, 4, 50, 51, 52, NL, 60, 61, 62]),
            ("b_brace", [5, 6, 7, 8, 70, NL, 71, 72, BRACE, 80, 81]),
            ("b_nobound", [9, 10, 11, 12, 90, 91, 92, 93]),
            ("b_lead_nl", [13, 14, 15, 16, NL, 40, 41, 42]),
        ],
    )
    r_nl = drafter.draft_with_meta([1, 2, 3, 4])
    assert r_nl.snapped is True
    assert r_nl.tokens == [50, 51, 52, NL]

    # Multiple boundaries: snaps to the LAST boundary (BRACE) to preserve high alpha_bar
    r_br = drafter.draft_with_meta([5, 6, 7, 8])
    assert r_br.snapped is True
    assert r_br.tokens == [70, NL, 71, 72, BRACE]

    # No boundary token in candidate -> keep full draft unsnapped
    r_nb = drafter.draft_with_meta([9, 10, 11, 12])
    assert r_nb.snapped is False
    assert r_nb.tokens == [90, 91, 92, 93]

    # Leading boundary only at index 0 (< min_snap_k=2) -> keep full draft rather than collapsing to 1 token
    r_lead = drafter.draft_with_meta([13, 14, 15, 16])
    assert r_lead.snapped is False
    assert r_lead.tokens == [NL, 40, 41, 42]


def test_drafter_rolling_o1_tail_update_and_miss_fallback():
    drafter = ActiveCartridgeSuffixDrafter(min_n=3, max_n=6, max_draft_k=16)

    # Short context (< min_n) -> miss fallback []
    drafter.append_tail_token(10)
    drafter.append_tail_token(20)
    assert drafter.draft() == []

    # Feed unique phrase followed by continuation, then re-enter the phrase token by token
    phrase = [10, 20, 30, 40]
    cont = [51, 52, 53, 54, 55]
    drafter.reset_tail(phrase + cont)

    # Miss on unmatched suffix
    assert drafter.draft() == []

    # Incrementally append the phrase tokens -> at the 4th token, suffix matches earlier occurrence!
    for tok in phrase:
        drafter.append_tail_token(tok)
    res = drafter.draft_with_meta()
    assert res.source == "active_tail"
    assert res.matched_n == 4
    assert res.tokens[: len(cont)] == cont


def test_drafter_cpu_lookup_latency_under_20us_p50():
    # Realistic 50-block cartridge (512 tokens/block = 25,600 tokens) + 5 .kvlayer blocks + 128-token tail
    kvimage = [
        CartridgeBlockTokens(
            block_id=f"blk_{b}",
            token_ids=tuple((b * 31 + i * 7) % 8192 for i in range(512)),
            source="kvimage",
        )
        for b in range(50)
    ]
    kvlayer = [
        CartridgeBlockTokens(
            block_id=f"lay_{b}",
            token_ids=tuple((10000 + b * 19 + i * 5) % 16384 for i in range(256)),
            source="kvlayer",
        )
        for b in range(5)
    ]
    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=32,
        snap_token_ids=(10, 125),
        kvimage_blocks=kvimage,
        kvlayer_blocks=kvlayer,
        tombstoned_block_ids=["blk_0", "blk_1", "blk_2"],
        active_tail=[i % 200 for i in range(128)],
    )

    # Prepare 500 mixed queries (kvlayer hits, kvimage hits, misses)
    queries = []
    for q_idx in range(500):
        r = q_idx % 3
        if r == 0:
            blk = kvlayer[q_idx % len(kvlayer)].token_ids
            queries.append(blk[20:26])
        elif r == 1:
            blk = kvimage[3 + (q_idx % (len(kvimage) - 3))].token_ids
            queries.append(blk[100:106])
        else:
            queries.append((99000 + q_idx, 99001, 99002, 99003, 99004, 99005))

    # Warmup
    for q in queries[:20]:
        drafter.draft(q)
    drafter.lookup_latencies_us.clear()

    for q in queries:
        drafter.draft(q)

    st = drafter.stats()
    assert st["stale_tombstone_drafts"] == 0
    assert st["p50_us"] < 20.0, f"Drafter CPU lookup p50={st['p50_us']} us exceeded 20 us budget!"


# ---------------------------------------------------------------------------
# 3. Mock Gemma-4 Builders (E2B K!=V Shared-KV & 26B-A4B K==V MoE)
# ---------------------------------------------------------------------------
def _build_mock_e2b(seed: int = 101):
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    torch.manual_seed(seed)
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
        attention_k_eq_v=False,
    )
    return Gemma4ForCausalLM(cfg).eval()


def _build_mock_26b_a4b(seed: int = 202):
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=6,
        num_kv_shared_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        sliding_window=16,
        max_position_embeddings=512,
        layer_types=["sliding_attention"] * 2 + ["full_attention"] + ["sliding_attention"] * 2 + ["full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
    )
    m = Gemma4ForCausalLM(cfg).eval()
    # Confirm authentic 26B-A4B K==V + MoE geometry (v_proj is None on global layers)
    assert m.model.layers[2].self_attn.v_proj is None
    assert m.model.layers[5].self_attn.v_proj is None
    assert getattr(m.model.layers[0], "enable_moe_block", False) is True
    return m


# ---------------------------------------------------------------------------
# 4. Gate A3: 3 Code/Diff Prompts on Both E2B & 26B-A4B (0 Token Drift!)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["e2b", "26b_a4b"])
def test_gate_a3_three_code_diff_prompts_zero_drift(arch: str):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import torch
    import triton_turboquant_attn as TTQ

    model = _build_mock_e2b(seed=301) if arch == "e2b" else _build_mock_26b_a4b(seed=402)

    # 3 distinct code/diff synthesis prompts echoing paged cartridge symbols
    prompts = [
        # Prompt 1: Kernel symbol/struct echo (high-acceptance .kvimage hit)
        [12, 45, 78, 91, 22, 34, 56, 89, 104, 112, 13, 45, 78, 91, 22, 34, 56, 89, 104, 112],
        # Prompt 2: Unified git diff hunk synthesis (.kvlayer overlay + tombstoned base block)
        [33, 44, 55, 66, 77, 88, 99, 110, 121, 132, 143, 154, 165, 176, 187, 198, 209, 220],
        # Prompt 3: Mixed partial-accept & mismatch refactor (triggers partial-accept O(1) rollback!)
        [5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175, 185],
    ]

    max_new = 18
    for p_idx, prompt_ids in enumerate(prompts):
        # 1. Exact 1-by-1 baseline decode
        cache_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=128)
        base = greedy_1by1_generate_triton(
            model, cache_base, prompt_ids, max_new_tokens=max_new, eos_ids=set(), use_bf16_dot=False,
        )
        base_ids = base["generated_ids"]
        assert len(base_ids) == max_new

        # 2. Construct realistic cartridge blocks matching each scenario:
        #    - Prompt 0: live .kvimage echoes full baseline continuation (high alpha_bar)
        #    - Prompt 1: tombstoned base .kvimage has stale tokens; .kvlayer overlay has exact patch
        #    - Prompt 2: .kvimage has partial match then deliberate divergence (forces partial-accept rollback!)
        anchor = prompt_ids[-6:]
        if p_idx == 0:
            drafter = ActiveCartridgeSuffixDrafter(
                min_n=3,
                max_n=6,
                max_draft_k=16,
                kvimage_blocks=[("kern_sched_blk", anchor + base_ids)],
            )
        elif p_idx == 1:
            stale_wrong = [(t + 7) % 250 + 2 for t in base_ids]
            drafter = ActiveCartridgeSuffixDrafter(
                min_n=3,
                max_n=6,
                max_draft_k=16,
                kvimage_blocks=[("base_old_blk", anchor + stale_wrong)],
                kvlayer_blocks=[("patch_overlay_blk", anchor + base_ids)],
                tombstoned_block_ids=["base_old_blk"],
            )
        else:
            # First 6 tokens match, token 6 diverges -> forces O(1) partial-accept rollback + re-hit!
            mixed = list(base_ids[:6]) + [((base_ids[6] + 13) % 250) + 2] + list(base_ids[7:12])
            second_anchor = base_ids[6:10]
            second_cont = list(base_ids[10:])
            drafter = ActiveCartridgeSuffixDrafter(
                min_n=3,
                max_n=6,
                max_draft_k=16,
                kvimage_blocks=[
                    ("refactor_part1", anchor + mixed),
                    ("refactor_part2", second_anchor + second_cont),
                ],
            )

        # 3. Speculative block decode
        cache_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=128)
        spec = speculative_block_generate_triton(
            model,
            cache_spec,
            prompt_ids,
            drafter,
            max_new_tokens=max_new,
            max_draft_k=16,
            temperature=0.0,
            near_tie_margin=1e-3,
            eos_ids=set(),
            baseline_ids=base_ids,
            baseline_tok_per_s=base["tok_per_s"],
        )

        # Verify ALL required telemetry keys & Gate A3 locks
        assert REQUIRED_TELEMETRY_KEYS.issubset(spec.keys())
        assert spec["schema"] == BLOCK_SPEC_SCHEMA
        assert spec["generated_ids"] == base_ids, (
            f"Gate A3 drift on {arch} prompt {p_idx}: spec={spec['generated_ids']} vs base={base_ids}"
        )
        assert spec["exact_token_match"] is True
        assert spec["recomputed_lower_tokens"] == 0
        assert spec["stale_tombstone_drafts"] == 0
        assert spec["alpha_bar"] > 1.5, f"Expected multi-token acceptance, got alpha_bar={spec['alpha_bar']}"
        assert spec["acceptance_rate"] > 0.3
        assert spec["draft_lookup_us_p50"] < 20.0
        assert spec["speedup_vs_1by1"] is not None and spec["speedup_vs_1by1"] > 0.0
        assert cache_spec.seq_len == cache_base.seq_len
        if p_idx == 2:
            assert spec["rollback_events"] >= 1, "Prompt 2 must exercise partial-accept O(1) rollback!"


# ---------------------------------------------------------------------------
# 5. Explicit O(1) Partial-Accept Rollback Tests: n_matched in {0, 1, K//2, K}
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["e2b", "26b_a4b"])
def test_o1_rollback_prealloc_exact_kv_state_parity(arch: str):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import torch
    import triton_turboquant_attn as TTQ
    from kvhawk.block_speculation import (
        _compute_exact_fp32_logits,
        _prefill_unified,
        _run_chunk_lower_unified,
        _run_upper_batch_unified,
    )
    from kvhawk import gemma4_1m_yarn_delta_pt as YD

    model = _build_mock_e2b(seed=501) if arch == "e2b" else _build_mock_26b_a4b(seed=602)
    K = 16
    targets = (0, 1, K // 2, K)

    # Prompt length 22 > sliding_window=16 so sliding staging buffer genuinely exceeds sw!
    prompt_ids = [10 + ((i * 11) % 220) for i in range(22)]
    total_gen = K + 4

    # Run ONE ground-truth 1-by-1 baseline pass, snapshotting exact KV cache state at each target cursor!
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = int(YD.get_kv_split_index(model))
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)

    cache_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=128)
    with torch.no_grad():
        _prefill_unified(
            model, tm, tc, kv_split, cache_base,
            torch.tensor([prompt_ids[:-1]], dtype=torch.long),
            use_bf16_dot=False,
        )
        base_ids: list[int] = []
        ref_snaps: dict[int, dict] = {}
        ref_global_k: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
        pending = prompt_ids[-1]
        for step in range(total_gen):
            h_d, skv_d, pli_d, pe_d = _run_chunk_lower_unified(
                tm, tc, kv_split, cache_base, torch.tensor([[pending]], dtype=torch.long),
                start_pos=cache_base.seq_len, need_shared_kv=True, use_bf16_dot=False,
            )
            h_top = _run_upper_batch_unified(
                tm, tc, kv_split, n_layers, h_d, skv_d, pli_d, pe_d, use_bf16_dot=False,
            )
            pred = int(torch.argmax(_compute_exact_fp32_logits(model, h_top, softcap)[0, 0]).item())
            base_ids.append(pred)
            if step in targets:
                ref_snaps[step] = cache_base.snapshot_state()
                ref_global_k[step] = {
                    li: {fk: t[:, :, : cache_base.layer_len[li], :].clone() for fk, t in cache_base.buf_k[li].items()}
                    for li in cache_base.layer_len
                }
            pending = pred

    for target_n_matched in targets:
        expected_mid_seq = len(prompt_ids) + target_n_matched
        draft = list(base_ids[:K])
        if target_n_matched < K:
            wrong_tok = ((base_ids[target_n_matched] + 29) % 240) + 2
            assert wrong_tok != base_ids[target_n_matched]
            draft[target_n_matched] = wrong_tok

        # 1) Single verify pass stopping at target_n_matched + 1 -> verify exact KV state vs 1-by-1 snapshot
        cache_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=128)
        drafter = ActiveCartridgeSuffixDrafter(min_n=3, max_n=6, max_draft_k=K)
        call_idx = [0]

        def _one_forced_draft(gen_so_far: list[int], max_k: int, _d=draft, _c=call_idx) -> list[int]:
            if _c[0] == 0:
                _c[0] += 1
                return _d[:max_k]
            return []

        spec_mid = speculative_block_generate_triton(
            model,
            cache_spec,
            prompt_ids,
            drafter,
            max_new_tokens=target_n_matched + 1,
            max_draft_k=K,
            temperature=0.0,
            eos_ids=set(),
            forced_draft_fn=_one_forced_draft,
            baseline_ids=base_ids[: target_n_matched + 1],
        )
        assert spec_mid["recomputed_lower_tokens"] == 0
        assert spec_mid["exact_token_match"] is True
        assert spec_mid["accepted_draft_tokens"] == target_n_matched
        assert spec_mid["verify_passes"] == 1
        ref_snap = ref_snaps[target_n_matched]
        assert cache_spec.seq_len == expected_mid_seq == ref_snap["seq_len"]

        for li, ref_len in ref_snap["layer_len"].items():
            assert cache_spec.layer_len[li] == ref_len == expected_mid_seq
            for fk in ("idx_p", "qjl_p"):
                eq_ratio = float(
                    (cache_spec.buf_k[li][fk][:, :, :ref_len, :] == ref_global_k[target_n_matched][li][fk])
                    .float()
                    .mean()
                    .item()
                )
                assert eq_ratio >= 0.999, f"Global K {fk} mismatch after O(1) rollback L{li}: {eq_ratio}"

        for li, ref_sk in ref_snap["slide_k"].items():
            ref_sv = ref_snap["slide_v"][li]
            assert cache_spec.slide_k[li].shape == ref_sk.shape
            assert cache_spec.slide_k[li].shape[2] == cache_spec.sliding_window
            k_diff = float((cache_spec.slide_k[li] - ref_sk).abs().max().item())
            v_diff = float((cache_spec.slide_v[li] - ref_sv).abs().max().item())
            assert k_diff < 1e-4, f"Sliding K diff (L{li}, n_matched={target_n_matched}): {k_diff}"
            assert v_diff < 1e-4, f"Sliding V diff (L{li}, n_matched={target_n_matched}): {v_diff}"

        # 2) Continue decoding past the rollback point -> MUST match remaining baseline_ids 100% identically!
        cache_cont = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=128)
        call_idx2 = [0]

        def _forced_then_fallback(gen_so_far: list[int], max_k: int, _d=draft, _c=call_idx2) -> list[int]:
            if _c[0] == 0:
                _c[0] += 1
                return _d[:max_k]
            return []

        spec_full = speculative_block_generate_triton(
            model,
            cache_cont,
            prompt_ids,
            drafter,
            max_new_tokens=total_gen,
            max_draft_k=K,
            temperature=0.0,
            eos_ids=set(),
            forced_draft_fn=_forced_then_fallback,
            baseline_ids=base_ids,
        )
        assert spec_full["generated_ids"] == base_ids
        assert spec_full["exact_token_match"] is True
        assert spec_full["recomputed_lower_tokens"] == 0

    # Direct helper check on rollback_prealloc_kv_cache_o1
    snap_len = cache_spec.begin_verify_staging(4)
    cache_spec.seq_len = snap_len + 5
    for li in cache_spec.layer_len:
        cache_spec.layer_len[li] = snap_len + 5
    for li in list(cache_spec.slide_k.keys()):
        pad = torch.zeros_like(cache_spec.slide_k[li][:, :, :5, :])
        cache_spec.slide_k[li] = torch.cat([cache_spec.slide_k[li], pad], dim=2)
        cache_spec.slide_v[li] = torch.cat([cache_spec.slide_v[li], pad], dim=2)
    rb = rollback_prealloc_kv_cache_o1(cache_spec, snap_len=snap_len, n_keep=2, chunk_len=5)
    assert rb["recomputed_lower_tokens"] == 0
    assert cache_spec.seq_len == snap_len + 2


@pytest.mark.parametrize("pool1_mode,k_eq_v", [("packed", False), ("dense", False), ("packed", True), ("dense", True)])
def test_o1_rollback_twoptr_pool1_truncation_pool0_ptr_unchanged(
    pool1_mode: str,
    k_eq_v: bool,
):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import torch
    import gemma4_turboquant_paging_pt as TQ
    from kvhawk.triton_twoptr_attn import (
        DenseKVTail,
        PackedKVSlab,
        TwoPointerKVCacheHandle,
        twoptr_causal_attention_triton,
        twoptr_decode_attention_triton,
    )

    K = 16
    targets = (0, 1, K // 2, K)

    # Part A: Single-layer TwoPointerKVCacheHandle direct causal verify + O(1) Pool 1 rollback for all n_matched
    head_dim = 64
    h_kv = 1
    h_q = 4
    scale = 1.0 / math.sqrt(head_dim)
    codec = TQ.TurboQuantCodec(
        dim=head_dim, k_mse_bits=2, v_mse_bits=(2 if k_eq_v else 3), seed=777, device=torch.device("cpu")
    )
    g = torch.Generator(device="cpu").manual_seed(888)
    n_pool0 = 32
    k0 = torch.randn((1, h_kv, n_pool0, head_dim), generator=g)
    v0 = None if k_eq_v else torch.randn((1, h_kv, n_pool0, head_dim), generator=g)
    pool0 = PackedKVSlab.from_dense(k0, v0, codec, k_eq_v=k_eq_v, slab_id="paged_kvimage_pool0", read_only=True)

    if pool1_mode == "packed":
        pool1 = PackedKVSlab.allocate(h_kv, codec, capacity=128, k_eq_v=k_eq_v, slab_id="active_tail", read_only=False)
    else:
        pool1 = DenseKVTail.allocate(h_kv, head_dim, capacity=128, dtype=torch.float32, k_eq_v=k_eq_v)

    handle = TwoPointerKVCacheHandle(pool0=pool0, pool1=pool1, codec=codec)
    p0_ptrs_before = handle.pool0_data_ptrs()

    k_prompt = torch.randn((1, h_kv, 6, head_dim), generator=g)
    v_prompt = None if k_eq_v else torch.randn((1, h_kv, 6, head_dim), generator=g)
    handle.append_pool1_dense(k_prompt, v_prompt)
    snap_p1 = handle.pool1.seq_len
    assert snap_p1 == 6

    C = K + 1
    k_ver = torch.randn((1, h_kv, C, head_dim), generator=g)
    v_ver = None if k_eq_v else torch.randn((1, h_kv, C, head_dim), generator=g)
    q_ver = torch.randn((1, h_q, C, head_dim), generator=g)
    handle.append_pool1_dense(k_ver, v_ver)
    assert handle.pool1.seq_len == snap_p1 + C

    # Causal batched verify (C = K + 1) must match 1-by-1 Split-K decode at every target offset!
    out_batch = twoptr_causal_attention_triton(
        q_ver, handle.pool0, handle.pool1, codec, scale=scale, causal_from_end=True, use_bf16_dot=False,
    )
    for target_n_matched in targets:
        saved_len = handle.pool1.seq_len
        handle.pool1.seq_len = snap_p1 + target_n_matched + 1
        out_single = twoptr_decode_attention_triton(
            q_ver[:, :, target_n_matched : target_n_matched + 1, :],
            handle.pool0, handle.pool1, codec, scale=scale, use_bf16_dot=False,
        )
        handle.pool1.seq_len = saved_len
        diff = float((out_batch[:, :, target_n_matched : target_n_matched + 1, :] - out_single).abs().max().item())
        assert diff < 1e-4, f"TwoPointer causal verify vs 1-by-1 diff={diff:.3e} (mode={pool1_mode}, k_eq_v={k_eq_v})"

    # Test O(1) rollback across descending target lengths (K -> K//2 -> 1 -> 0); Pool 0 data_ptr() untouched!
    for target_n_matched in reversed(targets):
        rb = rollback_twoptr_kv_cache_o1(handle, target_pool1_len=snap_p1 + 1 + target_n_matched)
        assert rb["recomputed_lower_tokens"] == 0
        assert rb["pool0_ptrs_unchanged"] is True
        assert handle.pool0_data_ptrs() == p0_ptrs_before
        assert handle.pool0.seq_len == n_pool0
        assert handle.pool1.seq_len == snap_p1 + 1 + target_n_matched

    # Part B: End-to-End TwoPointerModelKVCache speculative decode vs 1-by-1 baseline across all n_matched!
    model = _build_mock_26b_a4b(seed=901) if k_eq_v else _build_mock_e2b(seed=902)
    tm = model.model
    kv_split = int(tm.config.num_hidden_layers) - int(getattr(tm.config, "num_kv_shared_layers", 0) or 0)
    codecs = {}
    pool0_slabs = {}
    for li in range(kv_split):
        if tm.config.layer_types[li] != "full_attention":
            continue
        attn = tm.layers[li].self_attn
        hd = int(attn.head_dim)
        h_kv_l = int(attn.k_proj.out_features) // hd
        c_l = TQ.TurboQuantCodec(hd, k_mse_bits=2, v_mse_bits=(2 if k_eq_v else 3), seed=1000 + li * 97)
        codecs[li] = c_l
        g_l = torch.Generator(device="cpu").manual_seed(1200 + li)
        kp0 = torch.randn((1, h_kv_l, 24, hd), generator=g_l)
        vp0 = None if k_eq_v else torch.randn((1, h_kv_l, 24, hd), generator=g_l)
        pool0_slabs[li] = PackedKVSlab.from_dense(
            kp0, vp0, c_l, k_eq_v=k_eq_v, slab_id=f"omarchy_pool0_L{li}", read_only=True
        )

    prompt_ids = [15 + ((i * 7) % 210) for i in range(18)]
    cache_base = TwoPointerModelKVCache(
        model, pool0_slabs=pool0_slabs, codecs=codecs, pool1_mode=pool1_mode, pool1_capacity=128, k_eq_v=k_eq_v
    )
    p0_base_ptrs = cache_base.pool0_data_ptrs()
    base = greedy_1by1_generate_triton(
        model, cache_base, prompt_ids, max_new_tokens=K + 3, eos_ids=set(), use_bf16_dot=False
    )
    base_ids = base["generated_ids"]

    for target_n_matched in targets:
        draft = list(base_ids[:K])
        if target_n_matched < K:
            draft[target_n_matched] = ((base_ids[target_n_matched] + 17) % 240) + 2

        cache_spec = TwoPointerModelKVCache(
            model, pool0_slabs=pool0_slabs, codecs=codecs, pool1_mode=pool1_mode, pool1_capacity=128, k_eq_v=k_eq_v
        )
        p0_spec_ptrs = cache_spec.pool0_data_ptrs()
        assert p0_spec_ptrs == p0_base_ptrs

        drafter = ActiveCartridgeSuffixDrafter(min_n=3, max_n=6, max_draft_k=K)
        fired = [False]

        def _one_forced(gen_so_far: list[int], max_k: int, _d=draft, _f=fired) -> list[int]:
            if not _f[0]:
                _f[0] = True
                return _d[:max_k]
            return []

        spec = speculative_block_generate_triton(
            model,
            cache_spec,
            prompt_ids,
            drafter,
            max_new_tokens=K + 3,
            max_draft_k=K,
            temperature=0.0,
            eos_ids=set(),
            forced_draft_fn=_one_forced,
            baseline_ids=base_ids,
        )
        assert spec["generated_ids"] == base_ids
        assert spec["exact_token_match"] is True
        assert spec["recomputed_lower_tokens"] == 0
        assert cache_spec.pool0_data_ptrs() == p0_spec_ptrs
        assert cache_spec.seq_len == cache_base.seq_len
        for li, h_s in cache_spec.handles.items():
            assert h_s.pool0.seq_len == 24
            assert h_s.pool1.seq_len == cache_base.handles[li].pool1.seq_len


def test_eos_mid_draft_exact_cache_cursor_parity():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import triton_turboquant_attn as TTQ

    model = _build_mock_e2b(seed=1222)
    prompt_ids = [10 + ((i * 5) % 200) for i in range(18)]

    cache_probe = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    probe = greedy_1by1_generate_triton(model, cache_probe, prompt_ids, max_new_tokens=8, eos_ids=set(), use_bf16_dot=False)
    # Pick token index 3 as the synthetic EOS token so EOS lands strictly mid-draft!
    eos_tok = probe["generated_ids"][3]

    cache_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    base = greedy_1by1_generate_triton(model, cache_base, prompt_ids, max_new_tokens=10, eos_ids={eos_tok}, use_bf16_dot=False)

    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=10,
        kvimage_blocks=[("eos_blk", prompt_ids[-4:] + probe["generated_ids"])],
    )
    cache_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    spec = speculative_block_generate_triton(
        model,
        cache_spec,
        prompt_ids,
        drafter,
        max_new_tokens=10,
        max_draft_k=10,
        temperature=0.0,
        eos_ids={eos_tok},
        baseline_ids=base["generated_ids"],
    )
    assert spec["generated_ids"] == base["generated_ids"]
    assert spec["exact_token_match"] is True
    assert spec["recomputed_lower_tokens"] == 0
    assert cache_spec.seq_len == cache_base.seq_len
    for li, ref_len in cache_base.layer_len.items():
        assert cache_spec.layer_len[li] == ref_len


# ---------------------------------------------------------------------------
# 6. Lock 2: Near-Tie GEMV/GEMM Precision Guard & 1-Token Fallback Tests
# ---------------------------------------------------------------------------
def test_near_tie_gemv_gemm_precision_guard():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import torch
    import triton_turboquant_attn as TTQ

    # Direct unit test of margin check
    row_tie = torch.tensor([1.0, 5.0004, 5.0000, -2.0], dtype=torch.float32)
    is_tie, tok_tie, gap_tie = check_near_tie_margin(row_tie, margin=1e-3)
    assert is_tie is True and tok_tie == 1 and abs(gap_tie - 4e-4) < 1e-6

    row_clear = torch.tensor([1.0, 5.5, 5.0, -2.0], dtype=torch.float32)
    is_clear, tok_clear, gap_clear = check_near_tie_margin(row_clear, margin=1e-3)
    assert is_clear is False and tok_clear == 1 and abs(gap_clear - 0.5) < 1e-6

    # End-to-end test on real mock Gemma-4 with a genuinely near-tied lm_head row pair
    model = _build_mock_e2b(seed=1337)
    prompt_ids = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

    # First see what token 0 would be, then clone lm_head row so a second vocab token sits < 1e-4 away!
    cache_probe = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    probe = greedy_1by1_generate_triton(model, cache_probe, prompt_ids, max_new_tokens=1, use_bf16_dot=False)
    win_tok = probe["generated_ids"][0]
    rival_tok = (win_tok + 1) % model.config.vocab_size
    with torch.no_grad():
        head_w = model.get_output_embeddings().weight
        # Make rival_tok almost identical to win_tok -> guarantees top1 - top2 < 1e-3!
        g = torch.Generator(device="cpu").manual_seed(42)
        head_w[rival_tok].copy_(head_w[win_tok] + 1e-5 * torch.randn_like(head_w[win_tok]))

    cache_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    base = greedy_1by1_generate_triton(model, cache_base, prompt_ids, max_new_tokens=10, eos_ids=set(), use_bf16_dot=False)
    base_ids = base["generated_ids"]

    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=8,
        kvimage_blocks=[("tie_blk", prompt_ids[-4:] + base_ids)],
    )
    cache_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    spec = speculative_block_generate_triton(
        model,
        cache_spec,
        prompt_ids,
        drafter,
        max_new_tokens=10,
        max_draft_k=8,
        temperature=0.0,
        near_tie_margin=1e-3,
        eos_ids=set(),
        baseline_ids=base_ids,
    )
    assert spec["near_tie_guards_triggered"] >= 1, "Expected near-tie guard to trigger on < 1e-3 logit gap!"
    assert spec["generated_ids"] == base_ids
    assert spec["exact_token_match"] is True
    assert spec["recomputed_lower_tokens"] == 0


def test_one_token_fallback_when_drafter_misses():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import triton_turboquant_attn as TTQ

    model = _build_mock_e2b(seed=1444)
    prompt_ids = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]
    # Empty cartridge -> drafter returns [] on every step (unless output repeats a 3-gram)
    drafter = ActiveCartridgeSuffixDrafter(min_n=6, max_n=6, max_draft_k=16)

    cache_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    base = greedy_1by1_generate_triton(model, cache_base, prompt_ids, max_new_tokens=8, eos_ids=set(), use_bf16_dot=False)

    cache_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    spec = speculative_block_generate_triton(
        model,
        cache_spec,
        prompt_ids,
        drafter,
        max_new_tokens=8,
        max_draft_k=16,
        temperature=0.0,
        eos_ids=set(),
        baseline_ids=base["generated_ids"],
    )
    assert spec["generated_ids"] == base["generated_ids"]
    assert spec["exact_token_match"] is True
    assert spec["recomputed_lower_tokens"] == 0
    assert spec["stale_tombstone_drafts"] == 0
    assert spec["fallback_1tok_passes"] >= 1
    assert spec["fallback_1tok_passes"] == spec["verify_passes"]
    assert spec["drafted_tokens"] == 0
    assert spec["alpha_bar"] == 1.0


# ---------------------------------------------------------------------------
# 7. Adversarial Regression Tests (BF16 Parity, Multi-Layer Tombstones, K=64/C=65, Real .kvimage)
# ---------------------------------------------------------------------------
def test_drafter_multilayer_overlay_tombstone_and_overwrite_no_ghosts():
    # 1) Multi-layer LayerRecord stack: L2 shadows an overlay block (101) added by L1
    drafter = ActiveCartridgeSuffixDrafter(min_n=3, max_n=6, max_draft_k=16)
    drafter.set_kvimage_blocks([(1, [10, 11, 12, 13, 99, 98])])
    rec1 = LayerRecord(name="L1", parent=None, mode="rw", base_bid=100, added_bids=[101], shadowed_bids=[1])
    rec2 = LayerRecord(name="L2", parent="L1", mode="rw", base_bid=200, added_bids=[201], shadowed_bids=[101])
    info = drafter.sync_from_layer_records(
        [rec1, rec2],
        block_tokens_by_id={
            101: [10, 11, 12, 13, 55, 56],
            201: [20, 21, 22, 23, 77, 78],
        },
    )
    assert info["kvlayer_blocks"] == 1
    r_shadowed = drafter.draft_with_meta([10, 11, 12, 13])
    assert r_shadowed.source == "miss" and r_shadowed.tokens == []
    assert drafter.draft([20, 21, 22, 23]) == [77, 78]
    assert drafter.stale_tombstone_drafts == 0

    # 2) Overwriting an existing block_id must purge old n-grams (zero ghost drafts)
    d2 = ActiveCartridgeSuffixDrafter(min_n=3, max_n=6, max_draft_k=16)
    d2.add_kvimage_block("b1", [1, 2, 3, 4, 50, 51, 52])
    d2.add_kvimage_block("b1", [9, 8, 7, 6, 80, 81, 82])
    assert d2.draft([1, 2, 3, 4]) == []
    assert d2.draft([9, 8, 7, 6]) == [80, 81, 82]

    d2.add_kvlayer_block("l1", [1, 2, 3, 4, 60, 61, 62])
    d2.add_kvlayer_block("l1", [5, 6, 7, 8, 70, 71, 72])
    assert d2.draft([1, 2, 3, 4]) == []
    assert d2.draft([5, 6, 7, 8]) == [70, 71, 72]


def test_bf16_gate_a3_parity_prealloc_and_twoptr_near_tie_and_pool1_growth():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    import triton_turboquant_attn as TTQ

    torch.manual_seed(777)
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_kv_shared_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=32,
        sliding_window=8,
        max_position_embeddings=256,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2,
        attention_k_eq_v=False,
    )
    model_bf16 = Gemma4ForCausalLM(cfg).to(torch.bfloat16).eval()

    prompt_ids = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    c_probe = TwoPointerModelKVCache(model_bf16, pool1_mode="packed", pool1_capacity=16)
    pr = greedy_1by1_generate_triton(model_bf16, c_probe, prompt_ids, max_new_tokens=1, use_bf16_dot=False)
    wt = pr["generated_ids"][0]
    rt = (wt + 1) % 256
    with torch.no_grad():
        hw = model_bf16.get_output_embeddings().weight
        hw[rt].copy_(hw[wt])

    # Both packed & dense TwoPointerModelKVCache under BF16 + near-tie guard + dynamic Pool 1 growth (16 -> 32)
    for mode in ("packed", "dense"):
        c_base = TwoPointerModelKVCache(model_bf16, pool1_mode=mode, pool1_capacity=16)
        p0_base = c_base.pool0_data_ptrs()
        base = greedy_1by1_generate_triton(model_bf16, c_base, prompt_ids, max_new_tokens=12, use_bf16_dot=False)
        assert c_base.pool0_data_ptrs() == p0_base

        drafter = ActiveCartridgeSuffixDrafter(
            min_n=3,
            max_n=6,
            max_draft_k=12,
            kvimage_blocks=[("bf16_blk", prompt_ids[-4:] + base["generated_ids"])],
        )
        c_spec = TwoPointerModelKVCache(model_bf16, pool1_mode=mode, pool1_capacity=16)
        p0_spec = c_spec.pool0_data_ptrs()
        spec = speculative_block_generate_triton(
            model_bf16,
            c_spec,
            prompt_ids,
            drafter,
            max_new_tokens=12,
            max_draft_k=12,
            temperature=0.0,
            near_tie_margin=1e-3,
            baseline_ids=base["generated_ids"],
        )
        assert spec["exact_token_match"] is True
        assert spec["generated_ids"] == base["generated_ids"]
        assert spec["near_tie_guards_triggered"] >= 1
        assert spec["recomputed_lower_tokens"] == 0
        assert c_spec.pool0_data_ptrs() == p0_spec
        assert c_spec.handles[2].pool1.capacity >= 32

    # PreallocTurboQuantKVCache under BF16 with len(prompt)==1 & C > sliding_window (C=13 > sw=8)
    c_base1 = TTQ.PreallocTurboQuantKVCache(model_bf16, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    b1 = greedy_1by1_generate_triton(model_bf16, c_base1, [42], max_new_tokens=15, use_bf16_dot=False)
    c_spec1 = TTQ.PreallocTurboQuantKVCache(model_bf16, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    dr1 = ActiveCartridgeSuffixDrafter(min_n=3, max_n=6, max_draft_k=12)
    fired = [False]

    def _force_partial(_gen: list[int], mk: int) -> list[int]:
        if not fired[0]:
            fired[0] = True
            d_l = list(b1["generated_ids"][:12])
            d_l[4] = (d_l[4] + 7) % 250 + 2
            return d_l[:mk]
        return []

    s1 = speculative_block_generate_triton(
        model_bf16,
        c_spec1,
        [42],
        dr1,
        max_new_tokens=15,
        max_draft_k=12,
        temperature=0.0,
        forced_draft_fn=_force_partial,
        baseline_ids=b1["generated_ids"],
    )
    assert s1["exact_token_match"] is True
    assert s1["generated_ids"] == b1["generated_ids"]
    assert s1["rollback_events"] >= 1
    assert s1["recomputed_lower_tokens"] == 0


def test_k64_c65_twoptr_causal_attention_multi_qblock_and_real_kvimage_loader(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    import importlib.util
    from pathlib import Path
    import torch
    import gemma4_turboquant_paging_pt as TQ
    from kvhawk.images import KVImageStore
    from kvhawk.triton_twoptr_attn import (
        DenseKVTail,
        PackedKVSlab,
        twoptr_causal_attention_triton,
        twoptr_decode_attention_triton,
    )

    # 1) C = 65 (K = 64) across q_block=64 boundary with H_kv=2, H_q=8, non-contiguous q
    codec = TQ.TurboQuantCodec(64, k_mse_bits=2, v_mse_bits=3, seed=42)
    g = torch.Generator().manual_seed(123)
    k0 = torch.randn((1, 2, 24, 64), generator=g)
    v0 = torch.randn((1, 2, 24, 64), generator=g)
    p0 = PackedKVSlab.from_dense(k0, v0, codec, k_eq_v=False, read_only=True)
    k1 = torch.randn((1, 2, 65, 64), generator=g)
    v1 = torch.randn((1, 2, 65, 64), generator=g)
    p1_packed = PackedKVSlab.from_dense(k1, v1, codec, k_eq_v=False, read_only=False)
    p1_dense = DenseKVTail(k1.clone(), v1.clone(), seq_len=65, k_eq_v=False)
    q_nc = torch.randn((1, 65, 8, 64), generator=g).transpose(1, 2)

    out_p = twoptr_causal_attention_triton(
        q_nc, p0, p1_packed, codec, scale=1.0 / 8.0, causal_from_end=True, use_bf16_dot=False, kv_block=16, q_block=64
    )
    out_d = twoptr_causal_attention_triton(
        q_nc, p0, p1_dense, codec, scale=1.0 / 8.0, causal_from_end=True, use_bf16_dot=False, kv_block=16, q_block=64
    )
    ref_p64 = twoptr_decode_attention_triton(q_nc[:, :, 64:65, :], p0, p1_packed, codec, scale=1.0 / 8.0, use_bf16_dot=False)
    ref_d64 = twoptr_decode_attention_triton(q_nc[:, :, 64:65, :], p0, p1_dense, codec, scale=1.0 / 8.0, use_bf16_dot=False)
    assert float((out_p[:, :, 64:65, :] - ref_p64).abs().max().item()) < 1e-4
    assert float((out_d[:, :, 64:65, :] - ref_d64).abs().max().item()) < 1e-4

    p1_packed.truncate(1)
    p1_dense.truncate(1)
    ref_p0 = twoptr_decode_attention_triton(q_nc[:, :, 0:1, :], p0, p1_packed, codec, scale=1.0 / 8.0, use_bf16_dot=False)
    ref_d0 = twoptr_decode_attention_triton(q_nc[:, :, 0:1, :], p0, p1_dense, codec, scale=1.0 / 8.0, use_bf16_dot=False)
    assert float((out_p[:, :, 0:1, :] - ref_p0).abs().max().item()) < 1e-4
    assert float((out_d[:, :, 0:1, :] - ref_d0).abs().max().item()) < 1e-4

    # 2) Real KVHawk .kvimage mmap directory & exported tar archive loading in eval_block_spec_cuda.py
    eval_path = Path(__file__).resolve().parents[1] / "benchmarks" / "v050" / "eval_block_spec_cuda.py"
    spec_mod = importlib.util.spec_from_file_location("eval_block_spec_cuda", eval_path)
    assert spec_mod is not None and spec_mod.loader is not None
    eval_mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(eval_mod)

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "sched.c").write_text("int check_preempt_wakeup_fair(int x) {\n    return x + 1;\n}\n", encoding="utf-8")
    store = KVImageStore(tmp_path / "store")
    store.build_image(repo_dir, "omarchy-unit:v1")
    img_dir = store.image_dir_for("omarchy-unit:v1")
    tar_path = tmp_path / "omarchy-unit.kvimage"
    store.export_image("omarchy-unit:v1", tar_path)

    dir_blocks = eval_mod._load_kvimage_text_blocks(img_dir)
    tar_blocks = eval_mod._load_kvimage_text_blocks(tar_path)
    assert len(dir_blocks) >= 1 and any("check_preempt_wakeup_fair" in t for _, t in dir_blocks)
    assert len(tar_blocks) >= 1 and any("check_preempt_wakeup_fair" in t for _, t in tar_blocks)


def test_near_tie_guard_commit_kv_updates_staged_slots_and_preserves_pool0():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    import torch
    from kvhawk import gemma4_1m_yarn_delta_pt as YD
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.block_speculation import (
        _eval_exact_c1_fp32_logits_at_step,
        _prefill_unified,
        _run_chunk_lower_unified,
    )

    model = _build_mock_26b_a4b(seed=707)
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = int(YD.get_kv_split_index(model))
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)

    prefix_ids = torch.tensor([[11, 22, 33, 44, 55, 66]], dtype=torch.long)
    chunk_ids = torch.tensor([[77, 88, 99, 101]], dtype=torch.long)
    step_j = 1
    chunk_len = int(chunk_ids.shape[1])

    with torch.no_grad():
        # 1) PreallocTurboQuantKVCache: commit_kv=True replaces drifted staged K/V at step_j
        cache_p = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
        _prefill_unified(model, tm, tc, kv_split, cache_p, prefix_ids, use_bf16_dot=False)
        snap_len = cache_p.begin_verify_staging(max_draft_k=chunk_len - 1)
        _run_chunk_lower_unified(tm, tc, kv_split, cache_p, chunk_ids, start_pos=snap_len, use_bf16_dot=False)

        slide_li = next(li for li in range(kv_split) if tc.layer_types[li] == "sliding_attention")
        glob_li = next(li for li in range(kv_split) if tc.layer_types[li] == "full_attention")
        pos_abs = snap_len + step_j
        slot_slide = int(cache_p.slide_k[slide_li].shape[2]) - chunk_len + step_j

        # Deliberately poison the staged C=K+1 slot at step_j (simulating BF16 MoE GEMM drift)
        orig_slide_k = cache_p.slide_k[slide_li][:, :, slot_slide : slot_slide + 1, :].clone()
        orig_glob_knorm = cache_p.buf_k[glob_li]["k_norm"][:, :, pos_abs : pos_abs + 1, :].clone()
        cache_p.slide_k[slide_li][:, :, slot_slide : slot_slide + 1, :].fill_(999.0)
        cache_p.buf_k[glob_li]["k_norm"][:, :, pos_abs : pos_abs + 1, :].fill_(999.0)

        # commit_kv=False leaves poisoned staged slot intact
        _eval_exact_c1_fp32_logits_at_step(
            model, tm, tc, kv_split, n_layers, cache_p,
            tok_id=int(chunk_ids[0, step_j].item()),
            snap_len=snap_len, step_j=step_j, chunk_len=chunk_len, softcap=softcap,
            commit_kv=False,
        )
        assert float(cache_p.slide_k[slide_li][0, 0, slot_slide, 0].item()) == 999.0
        assert float(cache_p.buf_k[glob_li]["k_norm"][0, 0, pos_abs, 0].item()) == 999.0

        # commit_kv=True overwrites poisoned staged slot with exact C=1 K/V
        _eval_exact_c1_fp32_logits_at_step(
            model, tm, tc, kv_split, n_layers, cache_p,
            tok_id=int(chunk_ids[0, step_j].item()),
            snap_len=snap_len, step_j=step_j, chunk_len=chunk_len, softcap=softcap,
            commit_kv=True,
        )
        assert torch.allclose(cache_p.slide_k[slide_li][:, :, slot_slide : slot_slide + 1, :], orig_slide_k, atol=1e-4)
        assert torch.allclose(
            cache_p.buf_k[glob_li]["k_norm"][:, :, pos_abs : pos_abs + 1, :], orig_glob_knorm, atol=1e-3
        )
        rb_p = cache_p.truncate_after_verify_o1(snap_len=snap_len, n_keep=step_j + 1, chunk_len=chunk_len)
        assert rb_p["recomputed_lower_tokens"] == 0

        # 2) TwoPointerModelKVCache: commit_kv=True updates Pool 1, restores p1.seq_len, keeps Pool 0 ptrs unchanged
        cache_tp = TwoPointerModelKVCache(model, pool1_mode="packed", pool1_capacity=64)
        p0_ptrs_before = cache_tp.pool0_data_ptrs()
        _prefill_unified(model, tm, tc, kv_split, cache_tp, prefix_ids, use_bf16_dot=False)
        snap_tp = cache_tp.begin_verify_staging(max_draft_k=chunk_len - 1)
        _run_chunk_lower_unified(tm, tc, kv_split, cache_tp, chunk_ids, start_pos=snap_tp, use_bf16_dot=False)

        p1 = cache_tp.handles[glob_li].pool1
        p1_len_before = int(p1.seq_len)
        p1_idx = (snap_tp + step_j) - int(cache_tp.handles[glob_li].pool0.seq_len)
        orig_p1_knorm = p1.k_norm[:, :, p1_idx : p1_idx + 1, :].clone()
        p1.k_norm[:, :, p1_idx : p1_idx + 1, :].fill_(999.0)

        _eval_exact_c1_fp32_logits_at_step(
            model, tm, tc, kv_split, n_layers, cache_tp,
            tok_id=int(chunk_ids[0, step_j].item()),
            snap_len=snap_tp, step_j=step_j, chunk_len=chunk_len, softcap=softcap,
            commit_kv=True,
        )
        assert int(p1.seq_len) == p1_len_before
        assert torch.allclose(p1.k_norm[:, :, p1_idx : p1_idx + 1, :], orig_p1_knorm, atol=1e-3)
        rb_tp = cache_tp.truncate_after_verify_o1(snap_len=snap_tp, n_keep=step_j + 1, chunk_len=chunk_len)
        assert rb_tp["recomputed_lower_tokens"] == 0
        assert cache_tp.pool0_data_ptrs() == p0_ptrs_before
