#!/usr/bin/env python3
"""CPU + TRITON_INTERPRET=1 verification tests for KVHawk v0.6.0 Wave 1 (W4A16/W8A16, CUDA Graph Pool, LowRAM pure3b).

All `torch` / `triton` / `transformers` imports are strictly guarded inside test bodies with
`pytest.importorskip(...)` so Zero-PyTorch wheel CI stays 100% green.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from kvhawk.block_speculation import (
    DEFAULT_JUDGE_GRAPH_SHAPES,
    DEFAULT_SPEC_GRAPH_SHAPES,
    ActiveCartridgeSuffixDrafter,
    AdaptiveMoEDraftPolicy,
    SharedCudaGraphPoolManager,
)
from kvhawk.system1_contracts import EngineForwardSpec, System1ForwardBackend


# ---------------------------------------------------------------------------
# 1. Pure-CPU Zero-PyTorch Tests (AdaptiveMoEDraftPolicy & SharedCudaGraphPoolManager)
# ---------------------------------------------------------------------------
def test_zero_pytorch_import_with_new_v060_exports() -> None:
    code = (
        "import sys, kvhawk, kvhawk.block_speculation; "
        "banned = [m for m in ('torch', 'triton', 'transformers', 'modal', 'colab') if m in sys.modules]; "
        "assert not banned, f'Forbidden imports: {banned}'; "
        "assert hasattr(kvhawk, 'SharedCudaGraphPoolManager'); "
        "assert hasattr(kvhawk, 'AdaptiveMoEDraftPolicy'); "
        "print('V060_ZERO_TORCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V060_ZERO_TORCH_OK" in proc.stdout


def test_shared_cuda_graph_pool_manager_single_pool_contract_cpu() -> None:
    alloc_calls: list[int] = []

    def _mock_pool_factory():
        alloc_calls.append(len(alloc_calls) + 1)
        return ("mock_single_pool_handle", 1)

    mgr = SharedCudaGraphPoolManager(
        spec_shapes=DEFAULT_SPEC_GRAPH_SHAPES,
        judge_shapes=DEFAULT_JUDGE_GRAPH_SHAPES,
        enable_cuda_graph=True,
        pool_handle_factory=_mock_pool_factory,
    )
    # Capture ALL 5 speculative shapes C in {1, 5, 9, 17, 33} + BOTH /v1/judge shapes 1q (20) & 16q (320)
    for c in DEFAULT_SPEC_GRAPH_SHAPES:
        mgr.capture(c, lambda x=c: x * 2)
    for jname, jtoks in DEFAULT_JUDGE_GRAPH_SHAPES.items():
        mgr.capture(jname, lambda t=jtoks: t + 1)

    assert len(alloc_calls) == 1, f"Pool factory called {len(alloc_calls)} times (must be strictly 1!)"
    assert mgr.pool_allocations == 1
    assert mgr.all_entries_share_single_pool() is True
    assert set(mgr.captured_shapes) == {1, 5, 9, 17, 33, "1q", "16q"}

    # Shape selection & eager fallback replay verification
    assert mgr.select_spec_shape(1) == 1
    assert mgr.select_spec_shape(4) == 5
    assert mgr.select_spec_shape(17) == 17
    assert mgr.select_spec_shape(33) == 33
    assert mgr.select_spec_shape(64) is None
    assert mgr.select_judge_shape(20) == "1q"
    assert mgr.select_judge_shape(21) == "16q"
    assert mgr.select_judge_shape(320) == "16q"
    assert mgr.select_judge_shape(321) is None

    assert mgr.replay(1) == 2
    assert mgr.replay(33) == 66
    assert mgr.replay("1q") == 21
    assert mgr.replay("16q") == 321

    st = mgr.stats()
    assert st["pool_allocations"] == 1
    assert st["all_entries_share_single_pool"] is True
    assert st["replay_counts"]["1"] == 1
    assert st["replay_counts"]["16q"] == 1


def test_adaptive_moe_draft_policy_ramping_and_anti_thrashing() -> None:
    pol = AdaptiveMoEDraftPolicy(allowed_ks=(4, 8, 16, 32), initial_alpha_bar=0.5, ewma_alpha=0.5)

    # Miss returns 0 (zero-overhead 1-token fallback)
    assert pol.select_k(0) == 0

    # Repeated low acceptance collapses to K=4 to prevent 128-expert fan-out thrashing
    pol.observe(drafted=16, accepted=1)
    pol.observe(drafted=16, accepted=0)
    pol.observe(drafted=8, accepted=0)
    assert pol.alpha_bar < 0.25
    assert pol.select_k(matched_n=6, source="kvimage") == 4
    assert pol.select_k(matched_n=3, source="kvimage") == 4

    # High acceptance on strong code/diff matches ramps cleanly up to K=32
    for _ in range(6):
        pol.observe(drafted=16, accepted=15)
    assert pol.alpha_bar > 0.85
    assert pol.select_k(matched_n=6, source="kvlayer") == 32
    assert pol.select_k(matched_n=3, source="kvimage") == 8  # Short 3-gram stays capped
    assert pol.select_k(matched_n=6, source="kvlayer", max_allowed_k=12) == 12

    st = pol.stats()
    assert st["allowed_ks"] == [4, 8, 16, 32]
    assert st["observations"] == 9
    assert "4" in st["selected_k_distribution"] and "32" in st["selected_k_distribution"]


# ---------------------------------------------------------------------------
# 2. W4A16-sym g128 + W8A16 Quantization Error, 4.125 bpp & Exact 26B VRAM Accounting
# ---------------------------------------------------------------------------
def test_w4a16_and_w8a16_quant_accuracy_and_exact_26b_vram_accounting() -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")

    from kvhawk.gemma4_26b_engine import (
        W4A16SymLinear,
        W8A16SymLinear,
        W8A16TiedEmbedding,
        estimate_gemma4_26b_vram_gib,
    )

    torch.manual_seed(42)
    # 1) Exact 4.125 bpp when in_features % 128 == 0 (e.g. hidden_size=2816 -> test 256)
    lin_div = torch.nn.Linear(256, 64, bias=True).to(torch.bfloat16)
    w4_div = W4A16SymLinear.from_linear(lin_div, group_size=128)
    assert abs(w4_div.bits_per_param() - 4.125) < 1e-9, f"Expected exact 4.125 bpp, got {w4_div.bits_per_param()}"

    x = torch.randn(2, 5, 256, dtype=torch.bfloat16)
    y_ref = lin_div(x)
    y_pt = w4_div(x)
    cos_w4 = float(torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_pt.float().flatten(), dim=0).item())
    assert cos_w4 >= 0.990, f"W4A16 linear output cosine degraded: {cos_w4}"

    # Verify Triton W4A16 kernel matches PyTorch dequant matmul on TRITON_INTERPRET=1!
    w4_tri = W4A16SymLinear.from_linear(lin_div, group_size=128, use_triton=True)
    y_tri = w4_tri(x)
    tri_diff = float((y_tri.float() - y_pt.float()).abs().max().item())
    assert tri_diff < 2e-2, f"Triton W4A16 matmul diverged from PyTorch dequant: {tri_diff}"

    # 2) Non-divisible in_features=704 (real Gemma-4 26B-A4B down_proj I_moe=704, 704 % 128 == 64!)
    lin_704 = torch.nn.Linear(704, 64, bias=False).to(torch.bfloat16)
    w4_704 = W4A16SymLinear.from_linear(lin_704, group_size=128, use_triton=True)
    assert tuple(w4_704.qweight.shape) == (64, 352)
    assert tuple(w4_704.scales.shape) == (64, 6)
    x_704 = torch.randn(1, 3, 704, dtype=torch.bfloat16)
    cos_704 = float(
        torch.nn.functional.cosine_similarity(lin_704(x_704).float().flatten(), w4_704(x_704).float().flatten(), dim=0).item()
    )
    assert cos_704 >= 0.990

    # 3) W8A16SymLinear accuracy, exact row slicing (0.0 diff in BF16), and tied embedding sharing data_ptr()
    lin_head = torch.nn.Linear(128, 256, bias=False).to(torch.bfloat16)
    w8 = W8A16SymLinear.from_linear(lin_head)
    xh = torch.randn(1, 4, 128, dtype=torch.bfloat16)
    y_h_ref = lin_head(xh)
    y_h_w8 = w8(xh)
    cos_w8 = float(torch.nn.functional.cosine_similarity(y_h_ref.float().flatten(), y_h_w8.float().flatten(), dim=0).item())
    assert cos_w8 >= 0.9995, f"W8A16 cosine too low: {cos_w8}"

    ans_ids = torch.tensor([3, 17, 42, 199], dtype=torch.long)
    y_h_sliced = w8.forward_sliced(xh, ans_ids)
    assert float((y_h_sliced.float() - y_h_w8[..., ans_ids].float()).abs().max().item()) == 0.0

    tied_emb = W8A16TiedEmbedding(w8, embed_scale=math.sqrt(128.0), out_dtype=torch.bfloat16)
    assert tied_emb.qweight.data_ptr() == w8.qweight.data_ptr()
    assert tied_emb.scales.data_ptr() == w8.scales.data_ptr()
    tok_sample = torch.tensor([[3, 17, 42]], dtype=torch.long)
    emb_out = tied_emb(tok_sample)
    emb_ref = w8.dequantize(torch.float32)[tok_sample] * math.sqrt(128.0)
    assert float((emb_out.float() - emb_ref.to(torch.bfloat16).float()).abs().max().item()) == 0.0

    # 4) Exact Gemma-4 26B-A4B VRAM accounting targets (15.429 / 13.15 / 12.47 / 13.84 GiB)
    est_a = estimate_gemma4_26b_vram_gib(group_size=128, quant_attn_shared=False, lm_head_bits=16, tied_lm_head=False)
    est_b = estimate_gemma4_26b_vram_gib(group_size=128, quant_attn_shared=True, lm_head_bits=16, tied_lm_head=False)
    est_ct = estimate_gemma4_26b_vram_gib(group_size=128, quant_attn_shared=True, lm_head_bits=8, tied_lm_head=True)
    est_cu = estimate_gemma4_26b_vram_gib(group_size=128, quant_attn_shared=True, lm_head_bits=8, tied_lm_head=False)

    assert abs(est_a["experts_gib"] - 10.967) < 0.01
    assert abs(est_a["total_gib"] - 15.429) < 0.01
    assert abs(est_b["total_gib"] - 13.152) < 0.01
    assert abs(est_ct["total_gib"] - 12.465) < 0.01
    assert abs(est_cu["total_gib"] - 13.840) < 0.01
    assert abs(est_cu["lm_head_read_gb"] - 0.738) < 0.01


# ---------------------------------------------------------------------------
# 3. Static-Grid W4A16MoEExpertBank Parity + Explicit ZERO-CPU-Sync Audit
# ---------------------------------------------------------------------------
def test_w4a16_moe_expert_bank_static_grid_parity_and_zero_cpu_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")

    from kvhawk.gemma4_26b_engine import W4A16MoEExpertBank

    torch.manual_seed(314)
    E, H, I_moe, K = 16, 128, 64, 4

    class _MockFusedExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * I_moe, H, dtype=torch.bfloat16) * 0.05)
            self.down_proj = torch.nn.Parameter(torch.randn(E, H, I_moe, dtype=torch.bfloat16) * 0.05)
            self.act_fn = lambda t: torch.nn.functional.gelu(t, approximate="tanh")

        def forward(self, x, idx, w):
            out = torch.zeros_like(x)
            for ti in range(x.shape[0]):
                for ki in range(idx.shape[1]):
                    ei = int(idx[ti, ki].item())
                    g, u = torch.nn.functional.linear(x[ti : ti + 1], self.gate_up_proj[ei]).chunk(2, dim=-1)
                    y = torch.nn.functional.linear(self.act_fn(g) * u, self.down_proj[ei])
                    out[ti : ti + 1] += (y * w[ti, ki]).to(out.dtype)
            return out

    ref_exp = _MockFusedExperts()
    bank_pt = W4A16MoEExpertBank.from_experts(ref_exp, group_size=128, use_triton=False)
    bank_tri = W4A16MoEExpertBank.from_experts(ref_exp, group_size=128, use_triton=True)

    # Also test ModuleList layout conversion produces bit-identical packed buffers
    ml = torch.nn.ModuleList()
    for ei in range(E):
        m_e = torch.nn.Module()
        m_e.gate_proj = torch.nn.Linear(H, I_moe, bias=False).to(torch.bfloat16)
        m_e.up_proj = torch.nn.Linear(H, I_moe, bias=False).to(torch.bfloat16)
        m_e.down_proj = torch.nn.Linear(I_moe, H, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            m_e.gate_proj.weight.copy_(ref_exp.gate_up_proj[ei, :I_moe])
            m_e.up_proj.weight.copy_(ref_exp.gate_up_proj[ei, I_moe:])
            m_e.down_proj.weight.copy_(ref_exp.down_proj[ei])
        ml.append(m_e)
    bank_ml = W4A16MoEExpertBank.from_experts(ml, group_size=128, use_triton=False)
    assert torch.equal(bank_ml.gu_qweight, bank_pt.gu_qweight)
    assert torch.equal(bank_ml.dn_qweight, bank_pt.dn_qweight)

    # Verify parity for C in {1, 5, 17} against BF16 reference and between PyTorch & Triton static-grid paths
    for c_tok in (1, 5, 17):
        x = torch.randn(c_tok, H, dtype=torch.bfloat16)
        probs = torch.softmax(torch.randn(c_tok, E), dim=-1)
        w, idx = torch.topk(probs, k=K, dim=-1)
        w = (w / w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

        with torch.no_grad():
            y_bf16 = ref_exp(x, idx, w)
            y_pt = bank_pt(x, idx, w)
            y_tri = bank_tri(x, idx, w)

        cos_q = float(torch.nn.functional.cosine_similarity(y_bf16.float().flatten(), y_pt.float().flatten(), dim=0).item())
        assert cos_q >= 0.975, f"MoE W4A16 cosine degraded for C={c_tok}: {cos_q}"
        tri_vs_pt = float((y_tri.float() - y_pt.float()).abs().max().item())
        assert tri_vs_pt < 2e-2, f"Static-grid Triton MoE diverged from PyTorch for C={c_tok}: {tri_vs_pt}"

    # Explicit ZERO CPU sync audit: poison .item(), .tolist(), torch.nonzero, torch.where during forward!
    x_sync = torch.randn(9, H, dtype=torch.bfloat16)
    probs_s = torch.softmax(torch.randn(9, E), dim=-1)
    w_s, idx_s = torch.topk(probs_s, k=K, dim=-1)
    w_s = (w_s / w_s.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    def _forbid_sync(*_args, **_kwargs):
        raise AssertionError("CUDA-Graph violation: host CPU sync called inside W4A16MoEExpertBank.forward!")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_sync)
        mp.setattr(torch.Tensor, "tolist", _forbid_sync)
        mp.setattr(torch, "nonzero", _forbid_sync)
        mp.setattr(torch, "where", _forbid_sync)
        with torch.no_grad():
            y_zero_sync = bank_pt(x_sync, idx_s, w_s)
    assert y_zero_sync.shape == (9, H)


# ---------------------------------------------------------------------------
# 4. Streaming Multi-Shard Loader, Gemma4System1Runner & Gate A3 commit_kv=True
# ---------------------------------------------------------------------------
def _build_mock_26b_model(seed: int = 2026):
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=192,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_kv_shared_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=0,
        sliding_window=16,
        max_position_embeddings=512,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
    )
    m = Gemma4ForCausalLM(cfg).to(torch.bfloat16).eval()
    # Match HF `from_pretrained(..., dtype=torch.bfloat16)`: keep non-persistent rotary inv_freq in FP32
    try:
        m.model.rotary_emb = type(m.model.rotary_emb)(config=m.model.config, device=torch.device("cpu"))
    except TypeError:
        m.model.rotary_emb = type(m.model.rotary_emb)(config=m.model.config).to(device=torch.device("cpu"))
    return m, cfg


def test_streaming_loader_and_in_place_quantize_all_configs(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from kvhawk.gemma4_26b_engine import (
        W4A16MoEExpertBank,
        W4A16SymLinear,
        W8A16SymLinear,
        W8A16TiedEmbedding,
        load_gemma4_26b_w4a16_streaming,
        quantize_gemma4_26b_experts_w4a16,
    )

    model_orig, cfg = _build_mock_26b_model(seed=404)
    ckpt_dir = tmp_path / "sharded_26b"
    ckpt_dir.mkdir()
    cfg.save_pretrained(str(ckpt_dir))

    # Write 2 shards + bogus vision_tower key that MUST be skipped cleanly
    sd = {k: v.detach().cpu().contiguous() for k, v in model_orig.state_dict().items() if k != "lm_head.weight"}
    keys = sorted(sd.keys())
    mid = len(keys) // 2
    s1 = {k: sd[k] for k in keys[:mid]}
    s2 = {k: sd[k] for k in keys[mid:]}
    s2["vision_tower.fake_weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(s1, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(s2, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: ("model-00001-of-00002.safetensors" if k in s1 else "model-00002-of-00002.safetensors") for k in list(s1) + list(s2)}
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

    test_ids = torch.tensor([[5, 12, 33, 44, 55]], dtype=torch.long)

    for quant_attn, lm_bits, tied, expected_cfg in (
        (False, 16, False, "cfg_A"),
        (True, 16, False, "cfg_B"),
        (True, 8, False, "cfg_C_untied"),
        (True, 8, True, "cfg_C_tied"),
    ):
        # 1) Streaming load
        m_stream, st_stream = load_gemma4_26b_w4a16_streaming(
            ckpt_dir,
            group_size=128,
            quant_attn_shared=quant_attn,
            lm_head_bits=lm_bits,
            tied_lm_head=tied,
            dtype=torch.bfloat16,
            device="cpu",
            config=cfg,
        )
        assert st_stream["config_name"] == expected_cfg
        assert st_stream["shards_streamed"] == 2
        assert st_stream["quantized_expert_layers"] == 4
        assert isinstance(m_stream.model.layers[0].experts, W4A16MoEExpertBank)
        assert not hasattr(m_stream, "vision_tower")

        # 2) In-place quantize of fresh identical model -> must produce IDENTICAL weights & logits!
        m_clone, _ = _build_mock_26b_model(seed=404)
        st_in = quantize_gemma4_26b_experts_w4a16(
            m_clone,
            group_size=128,
            quant_attn_shared=quant_attn,
            lm_head_bits=lm_bits,
            tied_lm_head=tied,
        )
        assert st_in["config_name"] == expected_cfg
        if quant_attn:
            assert isinstance(m_stream.model.layers[0].self_attn.q_proj, W4A16SymLinear)
        if lm_bits == 8:
            assert isinstance(m_stream.lm_head, W8A16SymLinear)
            if tied:
                assert isinstance(m_stream.model.embed_tokens, W8A16TiedEmbedding)
                assert m_stream.model.embed_tokens.qweight.data_ptr() == m_stream.lm_head.qweight.data_ptr()
            else:
                assert not isinstance(m_stream.model.embed_tokens, W8A16TiedEmbedding)

        # Verify router & k_norm stayed strictly BF16/FP32 and K==V (v_proj is None on global layer 3) preserved
        assert m_stream.model.layers[0].router.proj.weight.dtype == torch.bfloat16
        assert m_stream.model.layers[3].self_attn.k_norm.weight.dtype == torch.bfloat16
        assert getattr(m_stream.model.layers[3].self_attn, "v_proj", None) is None

        with torch.no_grad():
            lg_stream = m_stream(test_ids).logits
            lg_in = m_clone(test_ids).logits
        assert float((lg_stream.float() - lg_in.float()).abs().max().item()) == 0.0


def test_gemma4_system1_runner_sliced_lm_head_block_diag_and_l8_tap() -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")

    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk.block_speculation import TwoPointerModelKVCache
    from kvhawk.gemma4_26b_engine import Gemma4System1Runner, quantize_gemma4_26b_experts_w4a16
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    for lm_bits, lm_mode in ((16, "bf16"), (8, "w8a16_untied"), (8, "w8a16_tied")):
        model, _ = _build_mock_26b_model(seed=505)
        quantize_gemma4_26b_experts_w4a16(
            model,
            group_size=128,
            quant_attn_shared=True,
            lm_head_bits=lm_bits,
            tied_lm_head=(lm_mode == "w8a16_tied"),
        )

        # Populate pinned read-only Pool 0 slab (global layer 3) + sliding Pool 0 prefix
        codec3 = TQ.TurboQuantCodec(64, k_mse_bits=2, v_mse_bits=2, seed=1000 + 3 * 97)
        g_rng = torch.Generator(device="cpu").manual_seed(66)
        k0 = torch.randn((1, 1, 20, 64), generator=g_rng)
        p0 = PackedKVSlab.from_dense(k0, None, codec3, k_eq_v=True, slab_id="pinned_p0", read_only=True)
        cache = TwoPointerModelKVCache(model, pool0_slabs={3: p0}, codecs={3: codec3}, pool1_mode="packed", k_eq_v=True)
        for s_li in (0, 1, 2):
            cache.slide_k[s_li] = torch.randn((1, 2, 10, 32), dtype=torch.bfloat16, generator=g_rng)
            cache.slide_v[s_li] = torch.randn((1, 2, 10, 32), dtype=torch.bfloat16, generator=g_rng)
        p0_ptrs_before = cache.pool0_data_ptrs()

        runner = Gemma4System1Runner(model, cache)
        assert isinstance(runner, System1ForwardBackend)

        q0 = [11, 12, 13, 14]
        q1 = [21, 22, 23, 24, 25]
        q2 = [31, 32, 33]
        q0_mut = [191, 192, 193, 194]
        q2_mut = [201, 202, 203]
        ans_ids = (4, 19, 77, 180)
        ends = [3, 8, 11]

        spec_full = EngineForwardSpec(
            quant_mode="w4a16_all",
            lm_head_mode=lm_mode,  # type: ignore[arg-type]
            answer_token_ids=None,
            block_diag_lengths=(len(q0), len(q1), len(q2)),
            extract_layer_offset=-2,
        )
        spec_sliced = EngineForwardSpec(
            quant_mode="w4a16_all",
            lm_head_mode=lm_mode,  # type: ignore[arg-type]
            answer_token_ids=ans_ids,
            block_diag_lengths=(len(q0), len(q1), len(q2)),
            extract_layer_offset=-2,
        )
        spec_notap = EngineForwardSpec(
            quant_mode="w4a16_all",
            lm_head_mode=lm_mode,  # type: ignore[arg-type]
            answer_token_ids=ans_ids,
            block_diag_lengths=(len(q0), len(q1), len(q2)),
            extract_layer_offset=None,
        )

        r_full = runner.forward_judge_batch(q0 + q1 + q2, ends, spec_full)
        r_sliced = runner.forward_judge_batch(q0 + q1 + q2, ends, spec_sliced)
        r_notap = runner.forward_judge_batch(q0 + q1 + q2, ends, spec_notap)
        r_mut = runner.forward_judge_batch(q0_mut + q1 + q2_mut, ends, spec_sliced)

        # 1) Exact 0.0 sliced lm_head parity vs full vocab indexed at answer_ids
        assert r_full["lm_head_sliced"] is False and r_sliced["lm_head_sliced"] is True
        assert tuple(r_sliced["logits"].shape) == (3, len(ans_ids))
        sliced_diff = float((r_sliced["logits"] - r_full["logits"][:, list(ans_ids)]).abs().max().item())
        assert sliced_diff == 0.0, f"Sliced lm_head diff={sliced_diff} for mode={lm_mode}"

        # 2) Exact 0.0 cross-question bleed inside Pool 1 when sibling questions are completely replaced!
        bleed_q1 = float((r_sliced["logits"][1] - r_mut["logits"][1]).abs().max().item())
        bleed_h1 = float((r_sliced["hidden_l8"][1] - r_mut["hidden_l8"][1]).abs().max().item())
        assert bleed_q1 == 0.0, f"Cross-question logit bleed={bleed_q1} for mode={lm_mode}"
        assert bleed_h1 == 0.0, f"Cross-question hidden_l8 bleed={bleed_h1} for mode={lm_mode}"

        # Also compare batched q1 against running q1 completely ALONE (1q) over the exact same Pool 0!
        spec_1q = EngineForwardSpec(
            quant_mode="w4a16_all",
            lm_head_mode=lm_mode,  # type: ignore[arg-type]
            answer_token_ids=ans_ids,
            block_diag_lengths=(len(q1),),
            extract_layer_offset=-2,
        )
        r_1q = runner.forward_judge_batch(q1, [len(q1) - 1], spec_1q)
        diff_batch_vs_1q = float((r_sliced["logits"][1] - r_1q["logits"][0]).abs().max().item())
        assert diff_batch_vs_1q < 1e-4, f"Batched q1 vs 1q diverged: {diff_batch_vs_1q}"

        # 3) Exact 0.0 L-8 tap drift & Pool 0 pointers untouched!
        assert r_notap["hidden_l8"] is None and tuple(r_sliced["hidden_l8"].shape) == (3, 128)
        assert float((r_sliced["logits"] - r_notap["logits"]).abs().max().item()) == 0.0
        assert cache.pool0_data_ptrs() == p0_ptrs_before
        assert cache.handles[3].pool0.seq_len == 20
        assert cache.handles[3].pool1.seq_len == 0


def test_gate_a3_commit_kv_zero_drift_on_w4a16_26b_with_adaptive_policy() -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")

    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.block_speculation import greedy_1by1_generate_triton, speculative_block_generate_triton
    from kvhawk.gemma4_26b_engine import quantize_gemma4_26b_experts_w4a16

    model, _ = _build_mock_26b_model(seed=909)
    quantize_gemma4_26b_experts_w4a16(model, group_size=128, quant_attn_shared=True, lm_head_bits=16)

    prompt_ids = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    # Inject a near-tie in lm_head so commit_kv=True exact C=1 guard fires on W4A16 26B!
    c_probe = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    pr = greedy_1by1_generate_triton(model, c_probe, prompt_ids, max_new_tokens=1, use_bf16_dot=False)
    wt = pr["generated_ids"][0]
    rt = (wt + 1) % 256
    with torch.no_grad():
        model.lm_head.weight[rt].copy_(model.lm_head.weight[wt])

    c_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    base = greedy_1by1_generate_triton(model, c_base, prompt_ids, max_new_tokens=10, eos_ids=set(), use_bf16_dot=False)

    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=16,
        kvimage_blocks=[("blk_w4", prompt_ids[-4:] + base["generated_ids"])],
    )
    policy = AdaptiveMoEDraftPolicy(allowed_ks=(4, 8, 16, 32))
    c_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    spec = speculative_block_generate_triton(
        model,
        c_spec,
        prompt_ids,
        drafter,
        max_new_tokens=10,
        max_draft_k=16,
        temperature=0.0,
        near_tie_margin=1e-3,
        eos_ids=set(),
        baseline_ids=base["generated_ids"],
        adaptive_policy=policy,
    )
    assert spec["exact_token_match"] is True
    assert spec["generated_ids"] == base["generated_ids"]
    assert spec["near_tie_guards_triggered"] >= 1
    assert spec["recomputed_lower_tokens"] == 0
    assert spec["adaptive_policy"] is not None


# ---------------------------------------------------------------------------
# 5. LowRAM pure3b_lloyd_max TRITON_INTERPRET=1 Parity (Page-In + Split-K + Prefill)
# ---------------------------------------------------------------------------
def test_pure3b_lloyd_max_triton_interpret_parity_and_identical_byte_budget() -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")

    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ

    device = torch.device("cpu")
    torch.manual_seed(2026)

    H_kv, H_q, N, D = 2, 16, 12, 512
    codec = TQ.TurboQuantCodec(dim=D, k_mse_bits=2, v_mse_bits=3, seed=1337, device=device)

    k_pre = torch.randn((1, H_kv, N, D), dtype=torch.float32, device=device)
    v_true = k_pre * torch.pow(k_pre.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5)
    k_norm_w = (torch.ones(D, dtype=torch.float32, device=device) + 0.15 * torch.randn(D)).clamp(min=0.4)

    # Identical 192 B/head packed bit budget: pure3b (192 B idx, 0 B qjl) == 2b_qjl (128 B idx + 64 B qjl)
    kp_2b = codec.quantize_keys(k_pre)
    kp_3b = TTQ.quantize_keys_pure3b_lloyd_max(k_pre, codec)
    vp = codec.quantize_values(v_true)

    assert "qjl_p" not in kp_3b and "r_norm" not in kp_3b
    assert int(kp_3b["idx_p"].shape[-1]) == 192
    assert int(kp_2b["idx_p"].shape[-1]) + int(kp_2b["qjl_p"].shape[-1]) == 192

    # Partial RoPE cos/sin (Gemma-4 25% rotary / 75% NoPE)
    inv_freq = torch.zeros(D // 2, dtype=torch.float32)
    inv_freq[:64] = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / D))
    freqs = torch.outer(torch.arange(200, 200 + N, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().unsqueeze(0)
    sin = emb.sin().unsqueeze(0)

    # 1) Dual-buffer fused_rope_repack_keys_triton(k_codec_mode="pure3b_lloyd_max") parity vs PyTorch ref
    k_deq_3b = TTQ.dequantize_keys_pure3b_lloyd_max(kp_3b, codec)
    k_half = torch.cat([-k_deq_3b[..., D // 2 :], k_deq_3b[..., : D // 2]], dim=-1)
    k_rot_ref = k_deq_3b * cos.unsqueeze(1) + k_half * sin.unsqueeze(1)
    ref_3b = TTQ.quantize_keys_pure3b_lloyd_max(k_rot_ref, codec)

    fused_3b = FRP.fused_rope_repack_keys_triton(
        kp_3b["idx_p"], None, kp_3b["k_norm"], None, cos, sin, codec,
        bucket_pad=False, k_codec_mode="pure3b_lloyd_max",
    )
    idx_match = float((fused_3b["idx_p"] == ref_3b["idx_p"]).float().mean().item())
    kn_diff = float((fused_3b["k_norm"].float() - ref_3b["k_norm"].float()).abs().max().item())
    assert idx_match >= 0.999, f"pure3b RoPE repack idx parity degraded: {idx_match}"
    assert kn_diff < 1e-3, f"pure3b RoPE repack k_norm diff: {kn_diff}"

    # bucket_pad=True exact 0.0 diff!
    fused_3b_pad = FRP.fused_rope_repack_keys_triton(
        kp_3b["idx_p"], None, kp_3b["k_norm"], None, cos, sin, codec,
        bucket_pad=True, buckets=(32, 64), k_codec_mode="pure3b_lloyd_max",
    )
    assert torch.equal(fused_3b_pad["idx_p"], fused_3b["idx_p"])
    assert torch.equal(fused_3b_pad["k_norm"], fused_3b["k_norm"])

    # 2) Single-buffer K==V fused_keqv_v_to_k_rope_triton(k_codec_mode="pure3b_lloyd_max") parity vs PyTorch ref
    v_deq = codec.pi_v.inverse(codec.v_centroids[TQ.unpack_3bit(vp["idx_p"])] * vp["v_norm"].float())
    k_pre_kv = v_deq * k_norm_w.view(1, 1, 1, D)
    k_half_kv = torch.cat([-k_pre_kv[..., D // 2 :], k_pre_kv[..., : D // 2]], dim=-1)
    k_rot_kv = k_pre_kv * cos.unsqueeze(1) + k_half_kv * sin.unsqueeze(1)
    ref_kv_3b = TTQ.quantize_keys_pure3b_lloyd_max(k_rot_kv, codec)

    fused_kv_3b = FRP.fused_keqv_v_to_k_rope_triton(
        vp["idx_p"], vp["v_norm"], k_norm_w, cos, sin, codec,
        bucket_pad=False, k_codec_mode="pure3b_lloyd_max",
    )
    kv_match = float((fused_kv_3b["idx_p"] == ref_kv_3b["idx_p"]).float().mean().item())
    assert kv_match >= 0.999, f"pure3b K==V RoPE repack parity degraded: {kv_match}"

    fused_kv_3b_pad = FRP.fused_keqv_v_to_k_rope_triton(
        vp["idx_p"], vp["v_norm"], k_norm_w, cos, sin, codec,
        bucket_pad=True, buckets=(32, 64), k_codec_mode="pure3b_lloyd_max",
    )
    assert torch.equal(fused_kv_3b_pad["idx_p"], fused_kv_3b["idx_p"])

    # 3) Triton Split-K Decode (C=1) AND Prefill (C=5, causal=True/False) exact parity vs PyTorch reference!
    c3, _ = TTQ._get_3bit_lloyd_max_codebook(codec, device)
    k_rot_3b_mat = (c3[TQ.unpack_3bit(fused_3b["idx_p"][0])] * fused_3b["k_norm"][0].float())  # (H_kv, N, D)
    v_rot_mat = codec.dequantize_values_rotated(vp, 0, N, torch.float32)

    # C=1 Split-K Decode
    q_dec = torch.randn((1, H_q, 1, D), dtype=torch.float32) * (D ** -0.25)
    out_dec_tri = TTQ.turboquant_attention_triton(
        q_dec, fused_3b, vp, codec, scale=1.0, causal_from_end=False,
        use_bf16_dot=False, num_splits_override=3, k_codec_mode="pure3b_lloyd_max",
    )
    qr_dec = codec.pi_k.forward(q_dec)[0].view(H_kv, H_q // H_kv, D)
    sc_dec = torch.bmm(qr_dec, k_rot_3b_mat.transpose(1, 2))
    out_dec_ref = codec.pi_v.inverse(torch.bmm(torch.softmax(sc_dec, dim=-1), v_rot_mat)).view(1, H_q, 1, D)
    assert float((out_dec_tri - out_dec_ref).abs().max().item()) < 1e-4

    # C=5 Causal Prefill
    q_pre = torch.randn((1, H_q, 5, D), dtype=torch.float32) * (D ** -0.25)
    out_pre_tri = TTQ.turboquant_attention_triton(
        q_pre, fused_3b, vp, codec, scale=1.0, causal_from_end=True,
        use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max",
    )
    qr_pre = codec.pi_k.forward(q_pre)[0].view(H_kv, H_q // H_kv, 5, D).transpose(1, 2).reshape(H_kv, 5 * (H_q // H_kv), D)
    sc_pre = torch.bmm(qr_pre, k_rot_3b_mat.transpose(1, 2)).view(H_kv, 5, H_q // H_kv, N)
    q_p = torch.arange(N - 5, N)[:, None]
    k_p = torch.arange(N)[None, :]
    sc_pre = sc_pre.masked_fill((k_p > q_p)[None, :, None, :], float("-inf"))
    p_pre = torch.softmax(sc_pre, dim=-1).reshape(H_kv, 5 * (H_q // H_kv), N)
    out_pre_ref = codec.pi_v.inverse(torch.bmm(p_pre, v_rot_mat).view(H_kv, 5, H_q // H_kv, D).transpose(1, 2)).view(1, H_q, 5, D)
    assert float((out_pre_tri - out_pre_ref).abs().max().item()) < 1e-4

    # 4) PreallocTurboQuantKVCache with k_codec_mode="pure3b_lloyd_max" end-to-end
    model, _ = _build_mock_26b_model(seed=111)
    c_pure3b = TTQ.PreallocTurboQuantKVCache(model, max_seq_len=32, k_codec_mode="pure3b_lloyd_max")
    assert c_pure3b.k_codec_mode == "pure3b_lloyd_max" and c_pure3b.k_mse_bits == 3
    assert "qjl_p" not in c_pure3b.buf_k[3] and "r_norm" not in c_pure3b.buf_k[3]
    out_gen = TTQ.chunked_prefill_and_generate_triton(
        model, torch.randint(1, 200, (1, 16)), chunk_size=8, max_new_tokens=4,
        use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max",
    )
    assert len(out_gen["generated_ids"]) == 4


# ---------------------------------------------------------------------------
# 6. Benchmark Script --dry-run-cpu & Path Hygiene Audit
# ---------------------------------------------------------------------------
def test_eval_w4a16_26b_l4_dry_run_cpu_and_path_hygiene(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("transformers")
    del torch

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "benchmarks" / "v060" / "eval_w4a16_26b_l4.py"
    assert script_path.is_file()

    # Path hygiene audit: zero hardcoded /home/<user>/ paths!
    src_text = script_path.read_text(encoding="utf-8")
    assert not re.search(r"/home/[a-zA-Z0-9_.-]+/", src_text), "Hardcoded /home/<user>/ path leaked into benchmark!"

    out_json = tmp_path / "dry_run_out.json"
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(repo_root / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    proc = subprocess.run(
        [sys.executable, str(script_path), "--dry-run-cpu", "--max-new-tokens", "8", "--out", str(out_json)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"dry-run failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry_run_cpu"
    assert payload["all_dry_checks_passed"] is True
    assert payload["configs"]["cfg_A"]["fits_22_49_gib_l4"] is True
    assert payload["configs"]["cfg_B"]["fits_22_49_gib_l4"] is True
    assert payload["configs"]["cfg_C_untied"]["fits_22_49_gib_l4"] is True
    assert payload["configs"]["cfg_C_tied"]["fits_22_49_gib_l4"] is True


# ---------------------------------------------------------------------------
# 7. Adversarial Regression Suite (Buffer Guards, Streaming Shards, Runner Pools)
# ---------------------------------------------------------------------------
def test_shared_cuda_graph_pool_manager_bounds_and_external_pool_handle() -> None:
    ext_handle = ("external_pool_handle", 99)
    mgr = SharedCudaGraphPoolManager(
        spec_shapes=DEFAULT_SPEC_GRAPH_SHAPES,
        judge_shapes=DEFAULT_JUDGE_GRAPH_SHAPES,
        enable_cuda_graph=True,
        pool_handle=ext_handle,
    )
    assert mgr.select_spec_shape(0) is None
    assert mgr.select_spec_shape(-5) is None
    assert mgr.select_judge_shape(0) is None
    assert mgr.select_judge_shape(-1) is None

    mgr.capture(1, lambda: 1)
    mgr.capture("1q", lambda: 2)
    assert mgr.pool_handle is ext_handle
    assert mgr.pool_allocations == 0
    assert mgr.all_entries_share_single_pool() is True


def test_w4_empty_batch_w8_chunked_and_triton_moe_zero_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")

    from kvhawk.gemma4_26b_engine import W4A16MoEExpertBank, W4A16SymLinear, W8A16SymLinear

    # W4A16 M=0 empty batch must not launch a 0-block Triton grid
    w4 = W4A16SymLinear(128, 32, use_triton=True)
    y0 = w4(torch.empty((0, 128), dtype=torch.bfloat16))
    assert tuple(y0.shape) == (0, 32)

    # W8A16 > 32768 chunked forward must match forward_sliced with exact 0.0 diff
    torch.manual_seed(77)
    w8 = W8A16SymLinear(16, 36000, bias=True)
    with torch.no_grad():
        w8.qweight.copy_(torch.randint(-127, 127, (36000, 16), dtype=torch.int8))
        w8.scales.copy_(torch.rand(36000, 1, dtype=torch.bfloat16) * 0.1 + 0.01)
        w8.bias.copy_(torch.randn(36000, dtype=torch.bfloat16))
    xb = torch.randn((1, 2, 16), dtype=torch.bfloat16)
    ans = torch.tensor([0, 32767, 32768, 35999], dtype=torch.long)
    assert float((w8.forward_sliced(xb, ans).float() - w8(xb)[..., ans].float()).abs().max().item()) == 0.0

    # W4A16MoEExpertBank Triton static-grid path under zero-CPU-sync poisoning (with non-divisible I=704)
    bank_tri = W4A16MoEExpertBank(8, 128, 704, group_size=128, use_triton=True)
    xs = torch.randn((3, 128), dtype=torch.bfloat16)
    ws, idx = torch.topk(torch.softmax(torch.randn((3, 8)), dim=-1), k=2, dim=-1)
    ws = ws.to(torch.bfloat16)

    def _forbid_sync(*_args, **_kwargs):
        raise AssertionError("CUDA-Graph violation: host sync inside Triton W4A16MoEExpertBank.forward!")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_sync)
        mp.setattr(torch.Tensor, "tolist", _forbid_sync)
        mp.setattr(torch, "nonzero", _forbid_sync)
        mp.setattr(torch, "where", _forbid_sync)
        with torch.no_grad():
            yt = bank_tri(xs, idx, ws)
    assert tuple(yt.shape) == (3, 128)


def test_streaming_loader_skips_vision_shards_and_supports_per_expert_keys(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from kvhawk.gemma4_26b_engine import load_gemma4_26b_w4a16_streaming, quantize_gemma4_26b_experts_w4a16

    m_orig, cfg = _build_mock_26b_model(seed=717)

    # 1) model.language_model.* prefix + separate vision-only shard (must be skipped completely!)
    ckpt_vis = tmp_path / "ckpt_vis"
    ckpt_vis.mkdir()
    cfg.save_pretrained(str(ckpt_vis))
    sd_lm = {
        (f"model.language_model.{k[len('model.'):]}" if k.startswith("model.") else k): v.detach().cpu().contiguous()
        for k, v in m_orig.state_dict().items()
        if k != "lm_head.weight"
    }
    save_file(sd_lm, str(ckpt_vis / "text-00001.safetensors"))
    # Write bogus vision-only shard entry (even without creating the file -> proves it is never opened!)
    wmap_vis = {k: "text-00001.safetensors" for k in sd_lm}
    wmap_vis["vision_tower.encoder.weight"] = "vision-only-never-open.safetensors"
    (ckpt_vis / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap_vis}), encoding="utf-8")

    m_s1, st1 = load_gemma4_26b_w4a16_streaming(
        ckpt_vis, quant_attn_shared=True, lm_head_bits=8, tied_lm_head=True, device="cpu", config=cfg
    )
    assert st1["shards_streamed"] == 1
    assert not any(p.is_meta for p in m_s1.parameters())
    assert not any(b.is_meta for b in m_s1.buffers())

    # 2) Per-expert safetensors keys (experts.{ei}.{gate_proj,up_proj,down_proj}.weight) match fused 3D bit-for-bit!
    ckpt_pe = tmp_path / "ckpt_per_expert"
    ckpt_pe.mkdir()
    cfg.save_pretrained(str(ckpt_pe))
    sd_pe = {}
    for k, v in m_orig.state_dict().items():
        if k == "lm_head.weight":
            continue
        if k.endswith(".experts.gate_up_proj"):
            prefix = k[: -len("gate_up_proj")]
            inter = v.shape[1] // 2
            for ei in range(v.shape[0]):
                sd_pe[f"{prefix}{ei}.gate_proj.weight"] = v[ei, :inter].detach().cpu().contiguous()
                sd_pe[f"{prefix}{ei}.up_proj.weight"] = v[ei, inter:].detach().cpu().contiguous()
        elif k.endswith(".experts.down_proj"):
            prefix = k[: -len("down_proj")]
            for ei in range(v.shape[0]):
                sd_pe[f"{prefix}{ei}.down_proj.weight"] = v[ei].detach().cpu().contiguous()
        else:
            sd_pe[k] = v.detach().cpu().contiguous()
    save_file(sd_pe, str(ckpt_pe / "model.safetensors"))

    m_pe, _ = load_gemma4_26b_w4a16_streaming(
        ckpt_pe, quant_attn_shared=True, lm_head_bits=8, tied_lm_head=True, device="cpu", config=cfg
    )
    m_ref, _ = _build_mock_26b_model(seed=717)
    quantize_gemma4_26b_experts_w4a16(m_ref, quant_attn_shared=True, lm_head_bits=8, tied_lm_head=True)

    ids = torch.tensor([[3, 9, 27, 81]], dtype=torch.long)
    with torch.no_grad():
        assert float((m_pe(ids).logits.float() - m_ref(ids).logits.float()).abs().max().item()) == 0.0
        assert float((m_s1(ids).logits.float() - m_ref(ids).logits.float()).abs().max().item()) == 0.0


def test_system1_runner_prealloc_parity_tiling_kv_shared_and_static_padded_replay() -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")

    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.block_speculation import TwoPointerModelKVCache
    from kvhawk.gemma4_26b_engine import Gemma4System1Runner, quantize_gemma4_26b_experts_w4a16
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    # 1) PreallocTurboQuantKVCache vs TwoPointerModelKVCache must produce exact 0.0 diff!
    model, _ = _build_mock_26b_model(seed=808)
    quantize_gemma4_26b_experts_w4a16(model, group_size=128, quant_attn_shared=True, lm_head_bits=8, tied_lm_head=False)
    pc = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    TTQ.prefill_into_cache_triton(model, torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16, 18, 20]]), pc, chunk_size=10, use_bf16_dot=False)

    k_v3, v_v3 = pc.get_global_views(3)
    p0_slab = PackedKVSlab.from_packed_dicts(k_v3, v_v3, pc.codecs[3], k_eq_v=False, slab_id="p0_eq", read_only=True)
    tpc = TwoPointerModelKVCache(model, pool0_slabs={3: p0_slab}, codecs={3: pc.codecs[3]}, pool1_mode="packed", k_eq_v=False)
    tpc.slide_k = {k: v.clone() for k, v in pc.slide_k.items()}
    tpc.slide_v = {k: v.clone() for k, v in pc.slide_v.items()}

    spec = EngineForwardSpec(
        quant_mode="w4a16_all",
        lm_head_mode="w8a16_untied",
        answer_token_ids=(3, 15, 42, 99),
        block_diag_lengths=(3, 4),
        extract_layer_offset=-1,
    )
    r_pc = Gemma4System1Runner(model, pc).forward_judge_batch([21, 22, 23, 31, 32, 33, 34], [2, 6], spec)
    r_tp = Gemma4System1Runner(model, tpc).forward_judge_batch([21, 22, 23, 31, 32, 33, 34], [2, 6], spec)
    assert float((r_pc["logits"] - r_tp["logits"]).abs().max().item()) == 0.0

    # 2) Tiled online-softmax over Pool 0 (tile_size=3 vs untiled 4096) matches to FP32 precision
    r_tiled = Gemma4System1Runner(model, tpc, pool0_tile_size=3).forward_judge_batch([21, 22, 23, 31, 32, 33, 34], [2, 6], spec)
    assert float((r_tiled["logits"] - r_tp["logits"]).abs().max().item()) < 1e-5

    # 3) Static-buffer padded path (simulating 1q CUDA graph) honors spec.graph_pool & NEVER replays stale inputs!
    ext_pool = ("runner_shared_pool", 1)
    spec_gp = EngineForwardSpec(
        quant_mode="w4a16_all",
        lm_head_mode="w8a16_untied",
        use_cuda_graph=True,
        graph_pool=ext_pool,
        answer_token_ids=(3, 15, 42, 99),
        block_diag_lengths=(3, 4),
        extract_layer_offset=-1,
    )
    runner_sp = Gemma4System1Runner(model, tpc)
    r_pad_a = runner_sp.forward_judge_batch([21, 22, 23, 31, 32, 33, 34], [2, 6], spec_gp, _force_static_padded=True)
    r_pad_b = runner_sp.forward_judge_batch([71, 72, 73, 81, 82, 83, 84], [2, 6], spec_gp, _force_static_padded=True)
    r_eag_b = runner_sp.forward_judge_batch([71, 72, 73, 81, 82, 83, 84], [2, 6], spec_gp, _force_static_padded=False)
    assert float((r_pad_a["logits"] - r_tp["logits"]).abs().max().item()) < 1e-5
    assert float((r_pad_b["logits"] - r_eag_b["logits"]).abs().max().item()) < 1e-5
    assert float((r_pad_a["logits"] - r_pad_b["logits"]).abs().max().item()) > 1e-3  # Proves zero stale replay!

    # 4) KV-shared E2B-style model (num_kv_shared_layers=2, K!=V) + pure3b Prealloc Pool 0
    cfg_sh = Gemma4TextConfig(
        vocab_size=256, hidden_size=128, intermediate_size=192,
        num_hidden_layers=4, num_kv_shared_layers=2, num_attention_heads=4,
        num_key_value_heads=2, num_global_key_value_heads=2, head_dim=32, global_head_dim=64,
        hidden_size_per_layer_input=0, sliding_window=16, max_position_embeddings=512,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=False, enable_moe_block=False,
    )
    m_sh = Gemma4ForCausalLM(cfg_sh).to(torch.bfloat16).eval()
    try:
        m_sh.model.rotary_emb = type(m_sh.model.rotary_emb)(config=m_sh.model.config, device=torch.device("cpu"))
    except TypeError:
        m_sh.model.rotary_emb = type(m_sh.model.rotary_emb)(config=m_sh.model.config).to(device=torch.device("cpu"))
    pc3 = TTQ.PreallocTurboQuantKVCache(m_sh, max_seq_len=32, k_codec_mode="pure3b_lloyd_max")
    TTQ.prefill_into_cache_triton(m_sh, torch.tensor([[1, 2, 3, 4, 5, 6]]), pc3, chunk_size=6, use_bf16_dot=False)
    spec_3b = EngineForwardSpec(answer_token_ids=(1, 2, 3), block_diag_lengths=(3,), k_codec_mode="pure3b_lloyd_max")
    r_3b = Gemma4System1Runner(m_sh, pc3).forward_judge_batch([10, 11, 12], [2], spec_3b)
    assert tuple(r_3b["logits"].shape) == (1, 3) and r_3b["pool0_tokens"] == 6


def test_fused_rope_paging_pure3b_buffer_guards_and_gate_a3_parity() -> None:
    os.environ["TRITON_INTERPRET"] = "1"
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")

    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from kvhawk import fused_rope_paging as FRP
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.block_speculation import greedy_1by1_generate_triton, speculative_block_generate_triton

    # 1) Buffer width / cache mode mismatch MUST raise ValueError (prevents Triton OOB memory corruption!)
    cfg512 = Gemma4TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=64,
        num_hidden_layers=2, num_kv_shared_layers=0, num_attention_heads=4,
        num_key_value_heads=2, num_global_key_value_heads=2, head_dim=32, global_head_dim=512,
        hidden_size_per_layer_input=0, sliding_window=16, max_position_embeddings=256,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True, enable_moe_block=False,
    )
    m512 = Gemma4ForCausalLM(cfg512).to(torch.bfloat16).eval()
    c_2b = TTQ.PreallocTurboQuantKVCache(m512, k_mse_bits=2, v_mse_bits=3, max_seq_len=32, k_codec_mode="2b_qjl")
    cd = c_2b.codecs[1]
    hdr_kv = {1: (torch.randn(2, 4, 512, dtype=torch.bfloat16), torch.randn(2, 4, 512, dtype=torch.bfloat16))}
    vp = cd.quantize_values(torch.randn(1, 2, 8, 512))

    with pytest.raises(ValueError, match="k_codec_mode"):
        FRP.page_packed_blocks_into_triton_cache_fused(
            m512, hdr_kv, {1: {"v_idx": vp["idx_p"], "v_norm": vp["v_norm"]}}, 8, [1], {1: cd},
            cache=c_2b, bucket_pad=False, k_eq_v_mode=True, k_codec_mode="pure3b_lloyd_max",
        )

    cos = torch.ones((1, 8, 512), dtype=torch.float32)
    sin = torch.zeros((1, 8, 512), dtype=torch.float32)
    kn_w = torch.ones(512, dtype=torch.float32)
    bad_out_128 = torch.empty((1, 2, 8, 128), dtype=torch.uint8)
    with pytest.raises(ValueError, match="192"):
        FRP.fused_keqv_v_to_k_rope_triton(
            vp["idx_p"], vp["v_norm"], kn_w, cos, sin, cd,
            out_k_idx=bad_out_128, k_codec_mode="pure3b_lloyd_max",
        )

    # Valid pure3b page-in succeeds cleanly
    c_3b = FRP.page_packed_blocks_into_triton_cache_fused(
        m512, hdr_kv, {1: {"v_idx": vp["idx_p"], "v_norm": vp["v_norm"]}}, 8, [1], {1: cd},
        bucket_pad=False, k_eq_v_mode=True, k_codec_mode="pure3b_lloyd_max",
    )
    assert c_3b.k_codec_mode == "pure3b_lloyd_max" and c_3b.seq_len == 12

    # 2) Gate A3 commit_kv=True 0-token drift with pure3b_lloyd_max PreallocTurboQuantKVCache
    m_moe, _ = _build_mock_26b_model(seed=612)
    prompt = [10, 20, 30, 40, 50, 60]
    cb = TTQ.PreallocTurboQuantKVCache(m_moe, max_seq_len=64, k_codec_mode="pure3b_lloyd_max")
    b_res = greedy_1by1_generate_triton(m_moe, cb, prompt, max_new_tokens=6, eos_ids=set(), use_bf16_dot=False)
    drafter = ActiveCartridgeSuffixDrafter(min_n=3, max_n=6, max_draft_k=8, kvimage_blocks=[("b", prompt[-3:] + b_res["generated_ids"])])
    cs = TTQ.PreallocTurboQuantKVCache(m_moe, max_seq_len=64, k_codec_mode="pure3b_lloyd_max")
    s_res = speculative_block_generate_triton(
        m_moe, cs, prompt, drafter, max_new_tokens=6, max_draft_k=8,
        temperature=0.0, near_tie_margin=100.0, eos_ids=set(), baseline_ids=b_res["generated_ids"],
    )
    assert s_res["exact_token_match"] is True
    assert s_res["generated_ids"] == b_res["generated_ids"]
    assert s_res["near_tie_guards_triggered"] >= 1
    assert s_res["recomputed_lower_tokens"] == 0


def test_gemma4_cuda_graph_decode_runner_hf_keqv_parity_and_gate_a3_guard() -> None:
    """Regression: Gemma4CudaGraphDecodeRunner must store separate V=v_norm(k_proj(h)) on k_eq_v global layers,
    match HF native forward past sliding_window, enforce Gate A3 near-tie C=1 guard, and reject OOB inputs."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    from kvhawk.block_speculation import (
        ActiveCartridgeSuffixDrafter,
        AdaptiveMoEDraftPolicy,
        SharedCudaGraphPoolManager,
    )
    from kvhawk.gemma4_26b_engine import Gemma4CudaGraphDecodeRunner, _get_text_model

    model, _ = _build_mock_26b_model(seed=42)
    model = model.float().eval()
    tm = _get_text_model(model)
    # Give global layers strongly non-unit k_norm.weight so any buggy v_all=k_all diverges loudly
    for li, lt in enumerate(tm.config.layer_types):
        if lt == "full_attention":
            with torch.no_grad():
                tm.layers[li].self_attn.k_norm.weight.copy_(
                    torch.linspace(0.2, 5.0, tm.layers[li].self_attn.head_dim)
                )

    prompt = [1, 5, 12, 7, 19, 3, 25, 11, 8, 14]
    with torch.no_grad():
        hf_ids: list[int] = []
        cur = list(prompt)
        for _ in range(10):  # crosses sliding_window=16 (10 -> 20 tokens)
            out_hf = model(input_ids=torch.tensor([cur], dtype=torch.long), use_cache=False)
            nxt = int(out_hf.logits[0, -1].argmax().item())
            hf_ids.append(nxt)
            cur.append(nxt)

    pool_mgr = SharedCudaGraphPoolManager(enable_cuda_graph=False)
    runner = Gemma4CudaGraphDecodeRunner(model, max_seq_len=48, graph_pool_manager=pool_mgr, dtype=torch.float32)

    # 1) Exact 1x1 decode parity against HF native across sliding_window boundary
    dec_out = runner.decode_1x1(prompt, max_new_tokens=10, eos_ids=set())
    assert dec_out["generated_ids"] == hf_ids, f"Runner drifted vs HF: {dec_out['generated_ids']} != {hf_ids}"

    # 2) Speculative decode with Gate A3 near-tie C=1 re-check yields 0-drift vs decode_1x1
    drafter = ActiveCartridgeSuffixDrafter(
        min_n=3,
        max_n=6,
        max_draft_k=8,
        kvimage_blocks=[("blk", prompt[-3:] + hf_ids)],
    )
    policy = AdaptiveMoEDraftPolicy(allowed_ks=(4, 8))
    spec_out = runner.speculative_decode(
        prompt,
        drafter,
        max_new_tokens=10,
        adaptive_policy=policy,
        eos_ids=set(),
        allowed_c_shapes=(1, 5, 9),
        near_tie_margin=100.0,  # force near-tie C=1 guard path
    )
    assert spec_out["generated_ids"] == hf_ids
    assert spec_out["rechecked_near_ties"] >= 1
    assert pool_mgr.all_entries_share_single_pool() is True

    # 3) Empty prompt and capacity overflow bounds checks
    with pytest.raises(ValueError, match="non-empty"):
        runner.decode_1x1([], max_new_tokens=4)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        runner.decode_1x1(list(range(60)), max_new_tokens=4)


def test_triton_w4_grouped_moe_gemv_group_size_and_w8_kernels_interpret() -> None:
    """Directly verify Grouped-Expert W4A16, W4A16 GEMV (incl. group_size=16 & 48), and W8A16 Triton kernels."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    import torch.nn.functional as F
    from kvhawk import gemma4_26b_engine as eng

    torch.manual_seed(77)

    # 1) Grouped-Expert W4A16 Triton kernel: multi-iteration cnt > BLOCK_M=16 + empty experts (cnt == 0)
    E, H, I, C, K = 6, 64, 32, 20, 3
    bank = eng.W4A16MoEExpertBank(E, H, I, group_size=32, use_triton=False)
    bank.load_gate_up_weight(torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.05)
    bank.load_down_weight(torch.randn(E, H, I, dtype=torch.bfloat16) * 0.05)
    x = torch.randn(C, H, dtype=torch.bfloat16)
    # Route all 60 pairs to experts 0 and 1 (so expert 0 has >16 tokens and experts 2..5 have 0 tokens!)
    topk_idx = torch.randint(0, 2, (C, K), dtype=torch.long)
    topk_w = torch.softmax(torch.randn(C, K), dim=-1).to(torch.bfloat16)
    ref_out = bank(x, topk_idx, topk_w)

    flat_idx = topk_idx.reshape(-1)
    order = torch.argsort(flat_idx).to(torch.int32)
    counts = torch.zeros((E,), dtype=torch.int32)
    counts.scatter_add_(0, flat_idx.to(torch.long), torch.ones_like(flat_idx, dtype=torch.int32))
    offsets = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
    gm = (order, counts, offsets)

    proj_g = eng._triton_w4a16_moe_proj(x, topk_idx, bank.gu_qweight, bank.gu_scales, H, 32, grouped_meta=gm)
    g_g, u_g = proj_g.chunk(2, dim=-1)
    dn_g = eng._triton_w4a16_moe_proj(bank.act_fn(g_g) * u_g, topk_idx, bank.dn_qweight, bank.dn_scales, I, 32, grouped_meta=gm)
    grouped_out = (dn_g.float() * topk_w.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)
    assert (grouped_out.float() - ref_out.float()).abs().max().item() < 5e-3

    # 2) Regression: group_size=16 and non-power-of-2 group_size=48 must NEVER corrupt per-group scales!
    w16 = torch.randn(32, 64, dtype=torch.float32)
    w16[:, 16:32] *= 100.0
    lin16 = eng.W4A16SymLinear.from_weight(w16, group_size=16, use_triton=False)
    x1 = torch.randn(1, 64, dtype=torch.float32)
    ref16 = lin16(x1).view(-1)
    bk16 = eng._select_single_scale_block_k(16, max_block_k=128)
    assert bk16 == 16
    out16 = torch.empty(32, dtype=torch.float32)
    eng._w4a16_sym_gemv_kernel[(32 // 8,)](
        x1.view(-1), lin16.qweight, lin16.scales, out16,
        32, 64,
        lin16.qweight.stride(0), lin16.qweight.stride(1),
        lin16.scales.stride(0), lin16.scales.stride(1),
        GROUP_SIZE=16, BLOCK_N=8, BLOCK_K=bk16,
    )
    assert (out16 - ref16).abs().max().item() < 1e-3

    # Non-power-of-2 group_size=48 fallback in _triton_w4a16_moe_proj
    assert eng._select_single_scale_block_k(48, max_block_k=128) == 16
    assert eng._select_single_scale_block_k(24, max_block_k=128) is None
    bank24 = eng.W4A16MoEExpertBank(2, 48, 24, group_size=24, use_triton=False)
    w_gu24 = torch.randn(2, 48, 48, dtype=torch.float32)
    w_gu24[:, :, 24:] *= 50.0
    bank24.load_gate_up_weight(w_gu24)
    x24 = torch.randn(2, 48, dtype=torch.float32)
    idx24 = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    out24 = eng._triton_w4a16_moe_proj(x24, idx24, bank24.gu_qweight, bank24.gu_scales, 48, 24)
    for ti in range(2):
        for ki in range(2):
            eid = int(idx24[ti, ki].item())
            w_deq = eng._dequantize_w4a16_sym(bank24.gu_qweight[eid], bank24.gu_scales[eid], 48, 24, dtype=torch.float32)
            assert (out24[ti, ki] - torch.matmul(w_deq, x24[ti])).abs().max().item() < 1e-3

    # 3) W8A16 GEMV + Matmul Triton parity
    w8 = eng.W8A16SymLinear.from_weight(torch.randn(64, 64, dtype=torch.bfloat16) * 0.1)
    w8_deq = (w8.qweight.float() * w8.scales.float()).to(torch.bfloat16)
    x_w8 = torch.randn(4, 64, dtype=torch.bfloat16)
    out_w8_mm = eng._triton_w8a16_matmul(x_w8, w8.qweight, w8.scales)
    assert (out_w8_mm.float() - F.linear(x_w8, w8_deq).float()).abs().max().item() < 0.03
    out_w8_gv = torch.empty(64, dtype=torch.float32)
    eng._w8a16_sym_gemv_kernel[(64 // 32,)](
        x_w8[0], w8.qweight, w8.scales.view(-1), out_w8_gv,
        64, 64,
        w8.qweight.stride(0), w8.qweight.stride(1),
        w8.scales.view(-1).stride(0),
        BLOCK_N=32, BLOCK_K=64,
    )
    assert (out_w8_gv - F.linear(x_w8[:1], w8_deq).view(-1).float()).abs().max().item() < 0.03


def test_turboquant_attention_return_lse_and_keqv_parity() -> None:
    """Verify `turboquant_attention_triton(..., return_lse=True, k_eq_v=...)` across 2b_qjl & pure3b, C=1 & C>1."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.gemma4_26b_engine import _dequantize_packed_pool0_slice_for_judge

    torch.manual_seed(123)
    H_q, H_kv, P0, D = 8, 2, 32, 64
    n_rep = H_q // H_kv
    scale = D ** -0.5

    for k_eq_v in (False, True):
        for mode in ("2b_qjl", "pure3b_lloyd_max"):
            k_bits = 2 if mode == "2b_qjl" else 3
            v_bits = k_bits if k_eq_v else 3
            codec = TQ.TurboQuantCodec(D, k_mse_bits=k_bits, v_mse_bits=v_bits, seed=77, device=torch.device("cpu"))
            k_raw = torch.randn(1, H_kv, P0, D, dtype=torch.float32)
            v_raw = torch.randn(1, H_kv, P0, D, dtype=torch.float32)
            k_pkg = codec.quantize_keys(k_raw) if mode == "2b_qjl" else TTQ.quantize_keys_pure3b_lloyd_max(k_raw, codec)
            v_pkg = None if k_eq_v else codec.quantize_values(v_raw)

            k_deq, v_deq = _dequantize_packed_pool0_slice_for_judge(
                k_pkg, v_pkg, codec, start=0, end=P0,
                k_mse_bits=k_bits, v_mse_bits=v_bits, k_eq_v=k_eq_v,
                k_codec_mode=mode, device=torch.device("cpu"),
            )
            for C in (1, 4):
                q = torch.randn(1, H_q, C, D, dtype=torch.float32)
                out_tr, lse_tr = TTQ.turboquant_attention_triton(
                    q, k_pkg, v_pkg, codec, scale=scale, causal_from_end=False,
                    use_bf16_dot=False, k_codec_mode=mode, return_lse=True, k_eq_v=k_eq_v,
                )
                k_rep = k_deq.repeat_interleave(n_rep, dim=0).unsqueeze(0)
                v_rep = v_deq.repeat_interleave(n_rep, dim=0).unsqueeze(0)
                scores = torch.matmul(q, k_rep.transpose(-1, -2)) * scale
                lse_ref = torch.logsumexp(scores, dim=-1)
                out_ref = torch.matmul(torch.softmax(scores, dim=-1), v_rep)
                assert (out_tr - out_ref).abs().max().item() < 1e-4
                assert (lse_tr - lse_ref).abs().max().item() < 1e-4


def test_paged_3bit_cudagraph_decode_runner_exact_parity_cpu():
    """Gemma4Paged3BitCudaGraphDecodeRunner must match eager generate_from_cache_triton (0-drift, cos >= 0.9999)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.block_speculation import SharedCudaGraphPoolManager
    from kvhawk.gemma4_26b_engine import Gemma4Paged3BitCudaGraphDecodeRunner

    model, _ = _build_mock_26b_model(seed=101)
    model = model.float().eval()

    cache = TTQ.PreallocTurboQuantKVCache(
        model,
        k_codec_mode="pure3b_lloyd_max",
        max_seq_len=64,
        keep_bf16_live=True,
        bf16_live_cap=64,
    )
    # Pre-populate 3-bit paged pool (Pool 0) with 12 quantized tokens per global layer
    torch.manual_seed(7)
    for li, codec in cache.codecs.items():
        h_kv = cache.h_kv[li]
        hd = int(codec.dim)
        k_raw = torch.randn(1, h_kv, 12, hd, dtype=torch.float32)
        v_raw = torch.randn(1, h_kv, 12, hd, dtype=torch.float32)
        kp = TTQ.quantize_keys_pure3b_lloyd_max(k_raw, codec)
        vp = codec.quantize_values(v_raw)
        for fk, val in kp.items():
            cache.buf_k[li][fk][:, :, :12, :].copy_(val)
        for fv, val in vp.items():
            cache.buf_v[li][fv][:, :, :12, :].copy_(val)
        cache.layer_len[li] = 12
        # Add 3 BF16 header sink tokens in Pool 1
        cache.append_bf16_live(
            li,
            torch.randn(1, h_kv, 3, hd, dtype=torch.float32),
            torch.randn(1, h_kv, 3, hd, dtype=torch.float32),
        )
    cache.seq_len = 15
    snap = cache.snapshot_state()

    pool_mgr = SharedCudaGraphPoolManager(enable_cuda_graph=False)
    runner = Gemma4Paged3BitCudaGraphDecodeRunner(
        model,
        cache,
        max_decode_steps=32,
        num_splits=4,
        use_bf16_dot=False,
        graph_pool_manager=pool_mgr,
        dtype=torch.float32,
    )
    runner.capture()
    cache.restore_state(snap)

    # Re-populate Pool 0 slots since capture() zeroed slot 0
    torch.manual_seed(7)
    for li, codec in cache.codecs.items():
        h_kv = cache.h_kv[li]
        hd = int(codec.dim)
        k_raw = torch.randn(1, h_kv, 12, hd, dtype=torch.float32)
        v_raw = torch.randn(1, h_kv, 12, hd, dtype=torch.float32)
        kp = TTQ.quantize_keys_pure3b_lloyd_max(k_raw, codec)
        vp = codec.quantize_values(v_raw)
        for fk, val in kp.items():
            cache.buf_k[li][fk][:, :, :12, :].copy_(val)
        for fv, val in vp.items():
            cache.buf_v[li][fv][:, :, :12, :].copy_(val)
        cache.layer_len[li] = 12
        cache.bf16_live_len[li] = 0
        cache.append_bf16_live(
            li,
            torch.randn(1, h_kv, 3, hd, dtype=torch.float32),
            torch.randn(1, h_kv, 3, hd, dtype=torch.float32),
        )
    cache.seq_len = 15
    snap_clean = cache.snapshot_state()

    query_ids = torch.tensor([[2, 9, 14, 5, 11, 7, 18, 3]], dtype=torch.long)

    # Run runner
    out_cg = runner.generate_from_cache(query_ids, max_new_tokens=10, eos_ids=set(), chunk_size=16, capture_step1_logits=True)

    # Run eager reference from exact same state
    cache.restore_state(snap_clean)
    cap_e = {}

    def _lp_e(gen, logits):
        if len(gen) == 1 and "step1" not in cap_e:
            cap_e["step1"] = logits.detach().float().cpu()
        return logits

    out_eg = TTQ.generate_from_cache_triton(
        model, cache, query_ids, max_new_tokens=10, eos_ids=set(), chunk_size=16, use_bf16_dot=False, logits_processor=_lp_e
    )

    assert out_cg["generated_ids"] == out_eg["generated_ids"], (
        f"Paged 3-bit runner drifted vs eager: {out_cg['generated_ids']} != {out_eg['generated_ids']}"
    )
    a_v = out_cg["step1_logits"].view(-1)
    b_v = cap_e["step1"].view(-1)
    cos = float(torch.nn.functional.cosine_similarity(a_v, b_v, dim=0))
    assert int(a_v.argmax()) == int(b_v.argmax())
    assert cos >= 0.99999, f"step1 cosine too low: {cos}"
