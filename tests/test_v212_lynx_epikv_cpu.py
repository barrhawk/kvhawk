"""KVHawk v2.1.2 — Standalone `ZERO_TORCH_OK` CPU Unit Suite for:
  - KVH-402: `Lynx-SplitBit` (`src/kvhawk/splitbit_bus.py`)
  - KVH-401 + KVH-405: `EpiKVLoopGuard` (`src/kvhawk/epikv_loopguard.py`)

Strictly verifies `"torch" not in sys.modules` before, during, and after all tests.
"""
from __future__ import annotations

import sys
import tracemalloc
import unittest

import numpy as np

# Assert ZERO_TORCH_OK before importing v2.1.2 modules
assert "torch" not in sys.modules, "torch must NOT be imported before ZERO_TORCH_OK suite"

from kvhawk.epikv_loopguard import EpiKVConfig, EpiKVLoopGuard
from kvhawk.splitbit_bus import (
    ProgressiveSpeculativeBus,
    SplitBitPagePacker,
    verify_speculative_greedy,
)
from kvhawk.triton_nope_3bit_flashdecode import (
    dequantize_3bit_cubic_np,
    quantize_3bit_cubic_np,
)


class TestLynxSplitBitCPU(unittest.TestCase):
    def test_zero_torch_ok_on_import(self) -> None:
        self.assertNotIn("torch", sys.modules)

    def test_hi48_lo48_bit_exact_vs_762f799_cubic(self) -> None:
        rng = np.random.default_rng(42)
        for head_dim in (128, 256, 512):
            x = rng.standard_normal((1, 4, 64, head_dim)).astype(np.float32) * 1.35
            ref_planes, ref_scales = quantize_3bit_cubic_np(x)
            ref_deq = dequantize_3bit_cubic_np(ref_planes, ref_scales)

            packer = SplitBitPagePacker(codebook="cubic")
            page_direct = packer.pack_from_float(x)
            full_direct = packer.reconstruct_full(page_direct)
            max_diff_direct = float(np.max(np.abs(full_direct - ref_deq)))
            self.assertEqual(max_diff_direct, 0.0, f"Direct pack/reconstruct diff != 0 at D={head_dim}")

            # Lossless round-trip with 762f799 physical planes
            page_from_762 = packer.from_762f799_planes(ref_planes, ref_scales)
            rt_planes, rt_scales = packer.to_762f799_planes(page_from_762)
            self.assertTrue(np.array_equal(rt_planes, ref_planes))
            self.assertTrue(np.array_equal(rt_scales, ref_scales))
            full_from_762 = packer.reconstruct_full(page_from_762)
            self.assertEqual(float(np.max(np.abs(full_from_762 - ref_deq))), 0.0)

    def test_hi48_lo48_bit_exact_lloyd_max(self) -> None:
        rng = np.random.default_rng(77)
        x = rng.standard_normal((1, 2, 128, 512)).astype(np.float32)
        packer = SplitBitPagePacker(codebook="lloyd_max")
        page = packer.pack_from_float(x)
        codes = packer.unpack_full_codes(page)
        repacked = packer.pack_from_codes(codes, page.scales)
        self.assertEqual(
            float(np.max(np.abs(packer.reconstruct_full(page) - packer.reconstruct_full(repacked)))),
            0.0,
        )

    def test_hi48_compression_ratio_and_anchor_quality(self) -> None:
        rng = np.random.default_rng(101)
        for head_dim in (256, 512):
            x = rng.standard_normal((1, 4, 256, head_dim)).astype(np.float32)
            packer = SplitBitPagePacker(codebook="cubic")
            page = packer.pack_from_float(x)
            stats = packer.compression_stats(page)
            # Anchor hi48 + fp16 scale must be >= 14x smaller than BF16 (~15.06x @ D=256, ~15.52x @ D=512)
            self.assertGreaterEqual(stats["anchor_vs_bf16_ratio"], 14.0)
            self.assertGreaterEqual(stats["anchor_vs_bf16_ratio"], 15.0)
            # Anchor is ~1/3 of full 3-bit payload
            self.assertLess(stats["anchor_fraction_of_3bit"], 0.36)
            self.assertGreater(stats["anchor_fraction_of_3bit"], 0.32)

            # Reconstruct anchor WITHOUT touching lo48_lsb
            anchor = SplitBitPagePacker.reconstruct_anchor_from_parts(page.hi48_msb, page.scales)
            cos = float(
                np.sum(anchor * x)
                / (np.linalg.norm(anchor) * np.linalg.norm(x) + 1e-12)
            )
            # Gaussian 1-bit sign MMSE has theoretical cosine ~sqrt(2/pi) = 0.7979
            self.assertGreater(cos, 0.75)

    def test_progressive_bus_cpu_and_100pct_speculative_verify_parity(self) -> None:
        rng = np.random.default_rng(2026)
        k = rng.standard_normal((1, 4, 128, 256)).astype(np.float32)
        v = rng.standard_normal((1, 4, 128, 256)).astype(np.float32)
        bus = ProgressiveSpeculativeBus(codebook="cubic", backend="cpu")
        k_page = bus.packer.pack_from_float(k)
        v_page = bus.packer.pack_from_float(v)

        # Warm up NumPy dequant kernels once so first-call cache coldness does not skew CPU wallclock ratio
        bus.stage_and_reconstruct_cpu(k_page, v_page, simulated_bw_gbps=2.0)
        k_a, v_a, k_f, v_f, receipt = bus.stage_and_reconstruct_cpu(k_page, v_page, simulated_bw_gbps=2.0)
        self.assertEqual(k_a.shape, k.shape)
        self.assertEqual(v_a.shape, v.shape)
        self.assertEqual(float(np.max(np.abs(k_f - bus.packer.reconstruct_full(k_page)))), 0.0)
        self.assertEqual(float(np.max(np.abs(v_f - bus.packer.reconstruct_full(v_page)))), 0.0)
        self.assertLess(receipt.anchor_bytes, receipt.anchor_bytes + receipt.residual_bytes)
        self.assertGreater(receipt.ttft_speedup_x, 1.0)

        # Target deterministic greedy policy
        def target_policy(prefix: list[int]) -> int:
            return (17 * len(prefix) + sum(prefix) + 5) % 97

        # Case 1: Partially matching anchor draft (first 3 match, 4th diverges)
        t0 = target_policy([])
        t1 = target_policy([t0])
        t2 = target_policy([t0, t1])
        draft_partial = [t0, t1, t2, (t2 + 1) % 97, 99, 100]
        res_partial = verify_speculative_greedy(draft_partial, target_policy)
        self.assertTrue(res_partial.exact_greedy_parity)
        self.assertEqual(res_partial.accepted_count, 3)
        self.assertAlmostEqual(res_partial.acceptance_rate, 0.5, places=6)

        # Case 2: 100% matching anchor draft
        ref = []
        for _ in range(8):
            ref.append(target_policy(ref))
        res_full = verify_speculative_greedy(ref, target_policy)
        self.assertTrue(res_full.exact_greedy_parity)
        self.assertEqual(res_full.accepted_count, 8)
        self.assertEqual(res_full.acceptance_rate, 1.0)


class TestEpiKVLoopGuardCPU(unittest.TestCase):
    def test_100pct_prompt_pinning_invariant(self) -> None:
        rng = np.random.default_rng(11)
        cfg = EpiKVConfig(cot_budget_ratio=0.25, recent_window=16, num_kv_heads=4)
        guard = EpiKVLoopGuard(cfg)
        prompt_len = 128
        cot_len = 256
        for step in range(cot_len):
            h = rng.standard_normal(256).astype(np.float32)
            guard.observe_step(token_id=1000 + step, hidden_state=h)

        for ratio in (0.25, 0.10, 0.02):
            plan = guard.select_retained_indices(prompt_len=prompt_len, cot_budget_ratio=ratio)
            self.assertEqual(plan.prompt_retention_pct, 100.0)
            expected_prompt = np.arange(prompt_len, dtype=np.int64)
            for h_idx, idx in plan.per_head_indices.items():
                self.assertTrue(
                    np.array_equal(idx[:prompt_len], expected_prompt),
                    f"Head {h_idx} dropped prompt token under ratio={ratio}",
                )

    def test_100pct_epiphany_pivot_retention_under_4x_compression(self) -> None:
        rng = np.random.default_rng(202)
        cfg = EpiKVConfig(
            cot_budget_ratio=0.25,
            recent_window=16,
            pivot_fraction=0.45,
            num_kv_heads=4,
        )
        guard = EpiKVLoopGuard(cfg)
        prompt_len = 64
        cot_len = 200
        # Smooth drift with 8 sharp epiphany spikes at known CoT positions (outside recent window)
        pivot_rel_positions = [15, 32, 55, 78, 102, 125, 148, 170]
        h = np.ones(128, dtype=np.float32)
        for step in range(cot_len):
            if step in pivot_rel_positions:
                # Large hidden-state transition (epiphany pivot)
                h = h + rng.standard_normal(128).astype(np.float32) * 8.0
            else:
                h = h + rng.standard_normal(128).astype(np.float32) * 0.15
            guard.observe_step(token_id=2000 + step, hidden_state=h)

        plan = guard.select_retained_indices(prompt_len=prompt_len)
        self.assertGreaterEqual(plan.compression_ratio, 3.8)
        retained_pivots = set(plan.pivot_cot_positions.tolist())
        for rel_p in pivot_rel_positions:
            abs_p = prompt_len + rel_p
            self.assertIn(abs_p, retained_pivots, f"Missed epiphany pivot at rel={rel_p}")
            for h_idx, idx in plan.per_head_indices.items():
                self.assertIn(abs_p, idx.tolist(), f"Head {h_idx} missing pivot abs={abs_p}")

        # Verify per-head staggered cyclic diversity on filler tokens
        head0 = set(plan.per_head_indices[0].tolist())
        head1 = set(plan.per_head_indices[1].tolist())
        self.assertNotEqual(head0, head1, "Per-head staggered cyclic thinning should diversify heads")
        self.assertGreater(plan.extra["union_cot_coverage_pct"], 25.0)

    def test_zero_attention_matrix_allocation_memory_bound(self) -> None:
        """Verify O(N) memory footprint for N=2048 steps (no N x N attention matrix)."""
        rng = np.random.default_rng(303)
        guard = EpiKVLoopGuard(EpiKVConfig(num_kv_heads=4))
        tracemalloc.start()
        h = np.zeros(128, dtype=np.float32)
        for step in range(2048):
            h = h + rng.standard_normal(128).astype(np.float32) * 0.2
            guard.observe_step(token_id=step % 5000, hidden_state=h)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # An N x N float32 attention matrix at N=2048 would be >= 16 MiB alone;
        # EpiKV must stay well under 4 MiB total.
        self.assertLess(peak_bytes, 4 * 1024 * 1024, f"Unexpectedly high peak memory: {peak_bytes} B")

    def test_spiral_loop_detection_lexical_and_stagnation(self) -> None:
        rng = np.random.default_rng(404)
        # 1. Healthy progressing CoT -> no false positive
        guard_ok = EpiKVLoopGuard(EpiKVConfig())
        h = rng.standard_normal(64).astype(np.float32)
        for step in range(60):
            h = rng.standard_normal(64).astype(np.float32) * 2.0
            guard_ok.observe_step(token_id=100 + step, hidden_state=h)
        status_ok = guard_ok.check_spiral_loop()
        self.assertFalse(status_ok.triggered)

        # 2. Lexical cyclic repetition spiral -> triggered
        guard_lex = EpiKVLoopGuard(EpiKVConfig(loop_ngram_size=6, loop_repeat_threshold=3))
        phrase = [42, 43, 44, 45, 46, 47]
        for step in range(24):
            h = rng.standard_normal(64).astype(np.float32)
            guard_lex.observe_step(token_id=phrase[step % len(phrase)], hidden_state=h)
        status_lex = guard_lex.check_spiral_loop()
        self.assertTrue(status_lex.triggered)

        # 3. Hidden-state stagnation spiral (distinct token IDs but frozen hidden state) -> triggered
        guard_stag = EpiKVLoopGuard(
            EpiKVConfig(loop_hidden_stagnation_eps=0.05, loop_stagnation_window=12)
        )
        base_h = np.ones(64, dtype=np.float32) * 5.0
        for step in range(20):
            # Tiny perturbation << 0.05 relative shift
            h = base_h + rng.standard_normal(64).astype(np.float32) * 0.001
            guard_stag.observe_step(token_id=5000 + step, hidden_state=h)
        status_stag = guard_stag.check_spiral_loop()
        self.assertTrue(status_stag.triggered)
        self.assertIn("stagnation", status_stag.reason)

    def test_zero_torch_ok_after_all_tests(self) -> None:
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
