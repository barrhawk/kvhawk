"""KVHawk v2.0 Phase 0 CPU unit tests — PyTorch modules (gated_attention, dr_grpo_physcost, colab_tpu_prep)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from kvhawk.world_state.colab_tpu_prep import (
    GEMMA4_EOS_TOKEN_IDS,
    TILE_BUCKETS_128,
    TileAligned128Collator,
    build_gemma4_26b_a4b_qlora_kwargs,
    patch_colab_tpu_and_blackwell_env,
)
from kvhawk.world_state.dr_grpo_physcost import (
    PhysCostContextDrGRPO,
    chunked_softcapped_log_probs,
    score_whisker_rollouts,
)
from kvhawk.world_state.gated_attention import (
    E2B_GLOBAL_KV_LAYERS,
    GEMMA26B_GLOBAL_KV_LAYERS,
    AttentionKVCache,
    CartridgeHop2Adapter,
    ExecMode,
    KVHawkGatedAttention,
    LMinus8DualInterruptProbe,
)


def test_gated_attention_e2b_dual_head_dim_and_kv_sharing() -> None:
    """E2B dual head_dim (256 sliding / 512 global) and cross-layer KV sharing."""
    torch.manual_seed(0)
    b, t, d = 2, 12, 256

    sliding = KVHawkGatedAttention(
        hidden_size=d,
        num_heads=4,
        num_kv_heads=2,
        layer_idx=0,
        is_global=False,
        sliding_head_dim=256,
        global_head_dim=512,
        first_global_layer=4,
    )
    global_owner = KVHawkGatedAttention(
        hidden_size=d,
        num_heads=4,
        num_kv_heads=1,
        layer_idx=4,
        is_global=True,
        sliding_head_dim=256,
        global_head_dim=512,
        first_global_layer=4,
    )
    shared_layer = KVHawkGatedAttention(
        hidden_size=d,
        num_heads=4,
        num_kv_heads=1,
        layer_idx=19,
        is_global=True,
        sliding_head_dim=256,
        global_head_dim=512,
        first_global_layer=4,
        kv_sharing_source_layer=4,
    )

    x = torch.randn(b, t, d)
    cache = AttentionKVCache.empty()

    out_s, (ks, vs) = sliding(x, exec_mode=ExecMode.REFLEX, kv_cache=cache)
    assert out_s.shape == (b, t, d)
    assert ks.shape == (b, 2, t, 256)
    assert vs.shape == (b, 2, t, 256)

    out_g, (kg, vg) = global_owner(x, exec_mode=ExecMode.REFLEX, kv_cache=cache)
    assert out_g.shape == (b, t, d)
    assert kg.shape == (b, 1, t, 512)
    assert vg.shape == (b, 1, t, 512)

    # Layer 19 reuses KV directly from layer 4
    out_sh, (k_sh, v_sh) = shared_layer(x, exec_mode=ExecMode.REFLEX, shared_kv=(kg, vg))
    assert out_sh.shape == (b, t, d)
    assert torch.equal(k_sh, kg)
    assert torch.equal(v_sh, vg)


def test_gated_attention_26b_unified_k_eq_v_and_frozen_wk_wv_grad() -> None:
    """26B-A4B unified K==V, strictly frozen W_K/W_V (grad is None), unfrozen q_norm & G1 gate."""
    torch.manual_seed(1)
    b, t, d = 2, 8, 128
    attn = KVHawkGatedAttention(
        hidden_size=d,
        num_heads=4,
        num_kv_heads=2,
        layer_idx=5,
        is_global=True,
        sliding_head_dim=64,
        global_head_dim=128,
        first_global_layer=5,
        unified_k_eq_v=True,
        lora_rank=8,
    )
    assert attn.k_proj is attn.v_proj
    assert attn.k_proj.lora_A is None and attn.k_proj.lora_B is None
    assert attn.v_norm.weight is None  # unscaled parameter-free v_norm

    x = torch.randn(b, t, d, requires_grad=True)
    out, (k, v) = attn(x, exec_mode=ExecMode.REFLEX)
    # In REFLEX mode, first 25% of K is p-RoPE rotated; 75% NoPE slice matches V exactly
    rot_dim = int(128 * 0.25)
    assert k.shape == v.shape == (b, 2, t, 128)
    assert torch.allclose(k[..., rot_dim:], v[..., rot_dim:], atol=1e-5)

    # In CARTRIDGE (NoPE) mode, 100% of K matches V identically
    _, (k_nope, v_nope) = attn(x.detach(), exec_mode=ExecMode.CARTRIDGE)
    assert torch.allclose(k_nope, v_nope, atol=1e-5)

    loss = out.pow(2).mean()
    loss.backward()

    # Strictly frozen invariants
    assert attn.k_proj.base.weight.grad is None
    assert attn.v_proj.base.weight.grad is None
    assert attn.k_norm.weight.grad is None

    # Trainable invariants: q_norm, g1_gate, and LoRA Q/O receive nonzero gradients
    assert attn.q_norm.weight.grad is not None and attn.q_norm.weight.grad.abs().sum() > 0
    assert attn.g1_gate.weight.grad is not None and attn.g1_gate.weight.grad.abs().sum() > 0
    assert attn.q_proj.lora_B.grad is not None and attn.q_proj.lora_B.grad.abs().sum() > 0
    assert attn.o_proj.lora_B.grad is not None and attn.o_proj.lora_B.grad.abs().sum() > 0


def test_cartridge_nope_bypass_and_loopcache_isolation() -> None:
    """ExecMode.CARTRIDGE bypasses RoPE; ExecMode.PROCEDURAL isolates {0, 1, first_global_layer}."""
    torch.manual_seed(2)
    b, t, d = 1, 6, 64
    attn_l0 = KVHawkGatedAttention(
        hidden_size=d,
        num_heads=2,
        num_kv_heads=2,
        layer_idx=0,
        is_global=False,
        sliding_head_dim=32,
        global_head_dim=64,
        first_global_layer=4,
    )
    x = torch.randn(b, t, d)
    pos_a = torch.arange(0, t)
    pos_b = torch.arange(100, 100 + t)

    # In CARTRIDGE mode, shifting positions must produce identical K (NoPE bypass)
    out_a, (ka, _va) = attn_l0(x, exec_mode=ExecMode.CARTRIDGE, positions=pos_a)
    out_b, (kb, _vb) = attn_l0(x, exec_mode=ExecMode.CARTRIDGE, positions=pos_b)
    assert torch.allclose(ka, kb, atol=1e-6)
    assert torch.allclose(out_a, out_b, atol=1e-6)

    # In PROCEDURAL mode on layer 0 (in {0, 1, 4}), KV goes to loop_kv, NOT trunk_kv
    cache = AttentionKVCache.empty()
    attn_l0(x, exec_mode=ExecMode.PROCEDURAL, kv_cache=cache)
    assert 0 in cache.loop_kv
    assert 0 not in cache.trunk_kv


def test_cartridge_hop2_adapter_e2b_and_26b_apply_once() -> None:
    """CartridgeHop2Adapter: identity at init, apply-once per page_id, unified K==V on 26B."""
    torch.manual_seed(3)
    k = torch.randn(1, 2, 8, 64)
    v = torch.randn(1, 2, 8, 64)

    # E2B: [4, 9, 14]
    ad_e2b = CartridgeHop2Adapter(
        head_dim=64, rank=8, global_kv_layers=E2B_GLOBAL_KV_LAYERS, unified_k_eq_v=False
    )
    k0, v0 = ad_e2b(4, k, v, page_id=77)
    assert torch.allclose(k0, k, atol=1e-6)
    assert torch.allclose(v0, v, atol=1e-6)

    # Perturb weights so adapter is non-identity, verify apply-once semantics
    with torch.no_grad():
        ad_e2b.t_k_up["4"].weight.fill_(0.1)
    # Same page_id=77 must NOT be re-applied!
    k_repeat, _ = ad_e2b(4, k, v, page_id=77)
    assert torch.equal(k_repeat, k)
    # New page_id=78 IS applied
    k_new, _ = ad_e2b(4, k, v, page_id=78)
    assert not torch.allclose(k_new, k)

    # 26B-A4B: [5, 11, 17, 23, 29] unified K == V
    ad_26b = CartridgeHop2Adapter(
        head_dim=64, rank=8, global_kv_layers=GEMMA26B_GLOBAL_KV_LAYERS, unified_k_eq_v=True
    )
    with torch.no_grad():
        ad_26b.t_k_up["5"].weight.fill_(0.05)
    k26, v26 = ad_26b(5, k, v, page_id=99)
    assert torch.equal(k26, v26)


def test_l_minus_8_dual_interrupt_probe_gate_and_loop_guard() -> None:
    """LMinus8DualInterruptProbe: FP16 forward, Dual Gate truth table, K=3 2-of-3 LoopGuard + cooldown."""
    probe = LMinus8DualInterruptProbe(
        hidden_size=64,
        centroid_dim=32,
        loop_guard_window=3,
        loop_guard_min_votes=2,
        cooldown_steps=3,
        dtype=torch.float16,
    )
    h = torch.randn(2, 64, dtype=torch.float16)
    centroids = torch.randn(16, 32, dtype=torch.float32)
    out = probe(h, centroids)
    assert out["max_dir_cos"].shape == (2,)
    assert out["uncertainty"].shape == (2,)
    assert out["raw_trigger"].dtype == torch.bool

    # Calibrated Dual Gate truth table: ((cos > 0.60) & (uncert > 0.42)) | (uncert > 0.80)
    cos = torch.tensor([0.50, 0.70, 0.70, 0.10])
    unc = torch.tensor([0.50, 0.40, 0.50, 0.85])
    trig = probe.evaluate_dual_gate(cos, unc)
    assert trig.tolist() == [False, False, True, True]

    # LoopGuard K=3 2-of-3 stagnation debounce + cooldown
    probe.reset_loop_guard()
    s1 = probe.step_loop_guard(True)   # 1/3 -> no fire
    assert s1["fire_interrupt"] is False
    s2 = probe.step_loop_guard(False)  # 1/3 -> no fire
    assert s2["fire_interrupt"] is False
    s3 = probe.step_loop_guard(True)   # 2/3 -> FIRE! sets cooldown=3
    assert s3["fire_interrupt"] is True
    assert s3["cooldown_remaining"] == 3

    # Next 3 steps suppressed by cooldown even if raw_trigger=True
    for expected_cd in (2, 1, 0):
        sc = probe.step_loop_guard(True)
        assert sc["fire_interrupt"] is False
        assert sc["suppressed_by_cooldown"] is True
        assert sc["cooldown_remaining"] == expected_cd

    # After cooldown expires, normal 2-of-3 voting resumes
    assert probe.step_loop_guard(True)["fire_interrupt"] is False
    assert probe.step_loop_guard(True)["fire_interrupt"] is True


def test_dr_grpo_physcost_counterfactual_matrix_and_winsorized_advantages() -> None:
    """Verify counterfactual payoff matrix & Winsorized Dr.GRPO advantages (strictly NO std division)."""
    dr = PhysCostContextDrGRPO()

    assert dr.compute_counterfactual_reward("<noop>", world_drifted=False) == pytest.approx(0.25)
    assert dr.compute_counterfactual_reward("<noop>", world_drifted=True) == pytest.approx(-0.65)
    assert dr.compute_counterfactual_reward("<ground>", world_drifted=True, info_gain=1.0) == pytest.approx(0.75)
    assert dr.compute_counterfactual_reward("<spawn>", prereq_verified=True) == pytest.approx(0.72)
    assert dr.compute_counterfactual_reward("<spawn>", prereq_verified=False) == pytest.approx(-0.63)
    assert dr.compute_counterfactual_reward("<compact>", compact_ready=True, cot_eviction_ratio=1.0) == pytest.approx(0.92)
    assert dr.compute_counterfactual_reward("<act:drink_rejuv>", world_drifted=True) == pytest.approx(1.00)

    # Winsorized Dr.GRPO: R - mean(R) WITHOUT std division!
    # Low-variance group: std=0.005 would explode by 200x under standard GRPO, stays tiny here!
    low_var = torch.tensor([[0.25, 0.25, 0.25, 0.26]])
    adv_low = dr.compute_winsorized_dr_grpo_advantages(low_var, winsor_clip=1.5)
    expected_low = low_var - low_var.mean(dim=-1, keepdim=True)
    assert torch.allclose(adv_low, expected_low, atol=1e-6)
    assert adv_low.abs().max().item() < 0.01

    # Outlier group gets Winsorized to [-1.5, +1.5]
    outlier = torch.tensor([[-5.0, 0.0, 0.0, 5.0]])
    adv_out = dr.compute_winsorized_dr_grpo_advantages(outlier, winsor_clip=1.5)
    assert adv_out.max().item() == pytest.approx(1.5)
    assert adv_out.min().item() == pytest.approx(-1.5)


def test_chunked_softcapped_log_probs_exactness_and_262k_vocab() -> None:
    """Chunked softcapped log-prob kernel matches full fp32 log_softmax to < 1e-5, incl. 262,144 vocab."""
    torch.manual_seed(42)
    # 1. Exactness check against full fp32 softmax on (B=2, T=8, V=4096, D=64)
    b, t, v, d = 2, 8, 4096, 64
    h = torch.randn(b, t, d, requires_grad=True)
    w = torch.randn(v, d) * 0.05
    targets = torch.randint(0, v, (b, t))
    targets[0, -1] = -100  # test ignore_index masking

    softcap = 30.0
    chunked_lp = chunked_softcapped_log_probs(
        h, w, targets, vocab_chunk_size=256, logit_softcap=softcap
    )

    full_logits = softcap * torch.tanh(F.linear(h, w).float() / softcap)
    full_lsm = F.log_softmax(full_logits, dim=-1)
    safe_t = targets.clamp_min(0)
    full_lp = full_lsm.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    full_lp = torch.where(targets != -100, full_lp, torch.zeros_like(full_lp))

    max_diff = (chunked_lp - full_lp).abs().max().item()
    assert max_diff < 1e-5, f"Chunked vs full fp32 log-prob mismatch: {max_diff}"

    # Verify gradients match full fp32 backprop
    grad_chunked = torch.autograd.grad(chunked_lp.sum(), h, retain_graph=True)[0]
    grad_full = torch.autograd.grad(full_lp.sum(), h)[0]
    assert (grad_chunked - grad_full).abs().max().item() < 1e-5

    # 2. Full Gemma-4 262,144-vocab smoke check (small N=2, D=16 for instant CPU execution)
    v_gemma4 = 262_144
    h_262k = torch.randn(1, 2, 16)
    w_262k = torch.randn(v_gemma4, 16) * 0.02
    t_262k = torch.tensor([[106, 262_143]])
    lp_262k = chunked_softcapped_log_probs(
        h_262k, w_262k, t_262k, vocab_chunk_size=256, logit_softcap=30.0
    )
    assert lp_262k.shape == (1, 2)
    assert torch.isfinite(lp_262k).all()
    assert (lp_262k < 0).all()


def test_colab_tpu_prep_collator_and_qlora_kwargs() -> None:
    """Verify TileAligned128Collator (512/2048/8192 + batch%4==0) & 26B-A4B QLoRA invariants."""
    report = patch_colab_tpu_and_blackwell_env()
    assert "tpu_detected" in report

    qlora = build_gemma4_26b_a4b_qlora_kwargs()
    assert qlora["quantization_config"]["group_size"] == 64
    assert qlora["model_kwargs"]["attn_implementation"] == "sdpa"
    assert qlora["generation_config"]["eos_token_ids"] == GEMMA4_EOS_TOKEN_IDS == [1, 106, 50]
    targets = set(qlora["lora_config"]["target_modules"])
    excluded = set(qlora["lora_config"]["excluded_modules"])
    assert targets == {"q_proj", "o_proj"}
    assert {"k_proj", "v_proj", "router.proj", "experts"}.issubset(excluded)
    assert targets.isdisjoint(excluded)

    collator = TileAligned128Collator(return_tensors="pt")
    assert collator.buckets == TILE_BUCKETS_128 == (512, 2048, 8192)

    # Batch size 3 -> padded to 4; max_len 300 -> bucket 512
    batch_512 = collator([
        {"input_ids": list(range(1, 101))},
        {"input_ids": list(range(1, 301))},
        {"input_ids": list(range(1, 51))},
    ])
    assert batch_512["input_ids"].shape == (4, 512)
    assert batch_512["attention_mask"].shape == (4, 512)
    assert batch_512["labels"].shape == (4, 512)
    assert batch_512["valid_batch_size"] == 3
    assert batch_512["padded_batch_size"] == 4
    assert batch_512["bucket_len"] == 512
    assert (batch_512["labels"][3] == -100).all()

    # Batch size 5 -> padded to 8; max_len 700 -> bucket 2048
    batch_2048 = collator([{"input_ids": [1] * 700} for _ in range(5)])
    assert batch_2048["input_ids"].shape == (8, 2048)
    assert batch_2048["bucket_len"] == 2048


def test_score_whisker_rollouts_anti_spam_dominance() -> None:
    """score_whisker_rollouts enforces Hit * Latency_Saved - C_whisker with hard K <= 4 anti-spam dominance."""
    rollouts = [
        {"hit": True, "latency_saved": 0.90, "active_whiskers": 1},   # Targeted 1-whisker hit: 0.90 - 0.08 = +0.82
        {"hit": True, "latency_saved": 0.90, "active_whiskers": 2},   # 2-whisker hedge hit: 0.90 - 0.16 = +0.74
        {"hit": True, "latency_saved": 0.90, "active_whiskers": 4},   # Max valid K=4 hit: 0.90 - 0.32 = +0.58
        {"hit": False, "latency_saved": 0.90, "active_whiskers": 1},  # Miss: 0 - 0.08 = -0.08
        {"hit": False, "latency_saved": 0.90, "active_whiskers": 4},  # 4-whisker miss: 0 - 0.32 = -0.32
        {"hit": False, "latency_saved": 0.00, "active_whiskers": 0},  # Idle (0 armed): 0.0
        {"hit": True, "latency_saved": 1.00, "active_whiskers": 5},   # Spam K=5 (>4): -0.85 - 0.40 = -1.25
        {"hit": True, "latency_saved": 1.00, "active_whiskers": 8},   # Spam K=8 (>4): -0.85 - 0.64 = -1.49
    ]
    scores = score_whisker_rollouts(rollouts, c_whisker=0.08, max_active_whiskers=4)
    assert scores.shape == (8,)
    assert scores[0].item() == pytest.approx(0.82, abs=1e-5)
    assert scores[1].item() == pytest.approx(0.74, abs=1e-5)
    assert scores[2].item() == pytest.approx(0.58, abs=1e-5)
    assert scores[3].item() == pytest.approx(-0.08, abs=1e-5)
    assert scores[4].item() == pytest.approx(-0.32, abs=1e-5)
    assert scores[5].item() == pytest.approx(0.00, abs=1e-5)
    assert scores[6].item() == pytest.approx(-1.25, abs=1e-5)
    assert scores[7].item() == pytest.approx(-1.49, abs=1e-5)

    # Strict dominance hierarchy:
    # 1-whisker hit > 2-whisker hit > 4-whisker hit > idle > 1-whisker miss > 4-whisker miss > any K>4 spam
    assert scores[0] > scores[1] > scores[2] > scores[5] > scores[3] > scores[4] > scores[6] > scores[7]

    # Method delegation on PhysCostContextDrGRPO + Winsorized Dr.GRPO advantages
    dr = PhysCostContextDrGRPO()
    scores_via_cls = dr.score_whisker_rollouts(rollouts)
    assert torch.allclose(scores, scores_via_cls, atol=1e-6)
    adv = dr.compute_winsorized_dr_grpo_advantages(scores.unsqueeze(0)).squeeze(0)
    assert adv[0] > 0.0 and adv[6] < 0.0 and adv[7] < 0.0
