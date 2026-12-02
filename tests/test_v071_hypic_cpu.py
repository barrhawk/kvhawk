"""Zero-PyTorch-safe + guarded TRITON_INTERPRET=1 CPU verification tests for KVHawk v0.7.1 HYPIC (`KVH-042`)."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BENCH_V071 = REPO_ROOT / "benchmarks" / "v071"
RESULTS_DIR = REPO_ROOT / "results"

for _p in (SRC_DIR, BENCH_V071):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kvhawk import hypic_seam_recompute as HYPIC  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pure-Python / Zero-PyTorch Contract Tests (No torch/triton/transformers!)
# ---------------------------------------------------------------------------
def test_zero_pytorch_import_purity_hypic() -> None:
    """Importing v0.7.1 HYPIC core + runner + report builder MUST NEVER pull torch/triton/transformers."""
    code = (
        "import sys\n"
        "BLOCKED = {'torch', 'triton', 'transformers'}\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'Blocked heavy import: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        f"sys.path.insert(0, {str(BENCH_V071)!r})\n"
        "from kvhawk import hypic_seam_recompute as H\n"
        "import run_hypic_longbench_v2 as R\n"
        "import build_hypic_report as B\n"
        "cfg = H.HYPICSeamConfig()\n"
        "assert cfg.seam_window_tokens == 32 and cfg.tail_sliding_warmup_tokens == 1024\n"
        "assert R.DEFAULT_MAX_NEW_TOKENS == 1024\n"
        "assert callable(B.build_reports)\n"
        "bad = [m for m in BLOCKED if m in sys.modules]\n"
        "assert not bad, f'Unexpected heavy imports: {bad}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Zero-PyTorch blocked import check failed:\n{res.stderr}"


def test_26_frozen_sha256sums_untouched() -> None:
    res = subprocess.run(
        ["sha256sum", "-c", "results/SHA256SUMS.txt", "results/SHA256SUMS_v02.txt"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Frozen SHA256SUMS check failed:\n{res.stdout}\n{res.stderr}"
    ok_lines = [ln for ln in res.stdout.splitlines() if ln.endswith(": OK")]
    assert len(ok_lines) == 26, f"Expected 26/26 frozen SHA256SUMS OK, got {len(ok_lines)}"


def test_hypic_config_validation() -> None:
    cfg = HYPIC.HYPICSeamConfig()
    assert cfg.seam_window_tokens == 32
    assert cfg.tail_sliding_warmup_tokens == 1024
    assert cfg.max_recompute_fraction == 0.25
    assert cfg.live_chunk_boundary_markers is True

    with pytest.raises(ValueError):
        HYPIC.HYPICSeamConfig(seam_window_tokens=-1)
    with pytest.raises(ValueError):
        HYPIC.HYPICSeamConfig(tail_sliding_warmup_tokens=-5)
    with pytest.raises(ValueError):
        HYPIC.HYPICSeamConfig(max_recompute_fraction=1.2)
    with pytest.raises(ValueError):
        HYPIC.HYPICSeamConfig(tail_placement_mode="invalid")


def test_hypic_plan_8k_budget_and_swtail_placement() -> None:
    """16 chunks x 504 tok + 6-tok live markers = 8,160 tok: strictly <= 25% recompute, top-2 in tail."""
    blocks = [
        {
            "ckey": f"c{i}",
            "source": "arm2_contig",
            "doc_pos": i * 1000,
            "priority_score": 0.9 if i in (3, 9) else (0.1 + i * 0.01),
            "toks": list(range(100 + i * 10, 100 + i * 10 + 504)),
        }
        for i in range(16)
    ]

    def marker_fn(ordinal: int) -> list[int]:
        return [50, 51, 52, 53, 54, ordinal]  # 6 tokens

    cfg = HYPIC.HYPICSeamConfig(
        seam_window_tokens=32,
        tail_sliding_warmup_tokens=1024,
        max_recompute_fraction=0.25,
        live_chunk_boundary_markers=True,
        tail_placement_mode="swtail",
    )
    plan = HYPIC.plan_hypic_stitch_layout(blocks, hdr_len=24, config=cfg, marker_toks_fn=marker_fn)

    assert len(plan.tail_blocks) == 2
    assert {b.ckey for b in plan.tail_blocks} == {"c3", "c9"}
    assert len(plan.body_blocks) == 14
    assert plan.body_total_tokens == 14 * (504 + 6)
    assert plan.tail_total_tokens == 2 * (504 + 6)
    assert plan.total_context_tokens == 16 * 510 == 8160
    assert plan.seam_recomputed_tokens == 14 * 32 == 448
    assert plan.tail_recomputed_tokens == 1020
    assert plan.recomputed_context_tokens == 1468
    assert plan.recompute_fraction <= 0.25
    assert abs(plan.recompute_fraction - (1468.0 / 8160.0)) < 1e-9
    # Every reserved separator slot in Pool 0 MUST be inside seam_slot_indices!
    assert len(plan.reserved_sep_slot_indices) == 14 * 6
    assert set(plan.reserved_sep_slot_indices).issubset(set(plan.seam_slot_indices))
    # Body blocks sorted chronologically by doc_pos
    assert [b.doc_pos for b in plan.body_blocks] == sorted(b.doc_pos for b in plan.body_blocks)
    # Virtual positions exact
    for sl, vp in zip(plan.seam_slot_indices, plan.seam_virtual_positions):
        assert vp == 24 + sl


def test_hypic_strict_recompute_fraction_guard_and_autoclamp() -> None:
    """Verify both auto-clamping to <= 0.25 AND hard ValueError when auto_clamp=False exceeds 0.25."""
    blocks = [
        {"ckey": f"c{i}", "doc_pos": i * 500, "priority_score": float(i), "toks": [7] * 504}
        for i in range(16)
    ]
    cfg_over = HYPIC.HYPICSeamConfig(
        seam_window_tokens=128,  # 14 * 128 = 1,792 + 1,008 tail = 2,800 > 25% of 8,064 (2,016)!
        tail_sliding_warmup_tokens=1024,
        max_recompute_fraction=0.25,
        live_chunk_boundary_markers=False,
        strict_recompute_budget=True,
    )
    # With auto_clamp_to_budget=True -> strictly clamped <= 0.25
    plan_clamped = HYPIC.plan_hypic_stitch_layout(blocks, hdr_len=16, config=cfg_over, auto_clamp_to_budget=True)
    assert plan_clamped.recompute_fraction <= 0.25
    assert plan_clamped.recomputed_context_tokens <= int(math.floor(0.25 * plan_clamped.total_context_tokens))

    # With auto_clamp_to_budget=False -> MUST raise ValueError!
    with pytest.raises(ValueError, match="recompute budget exceeded"):
        HYPIC.plan_hypic_stitch_layout(blocks, hdr_len=16, config=cfg_over, auto_clamp_to_budget=False)

    # Empty & single-block edge cases
    empty_plan = HYPIC.plan_hypic_stitch_layout([], hdr_len=10, config=cfg_over)
    assert empty_plan.total_context_tokens == 0 and empty_plan.recompute_fraction == 0.0
    single_plan = HYPIC.plan_hypic_stitch_layout(blocks[:1], hdr_len=10, config=cfg_over)
    assert single_plan.recompute_fraction <= 0.25

    # Variable-length Gemma-4 chunk markers (6 tok for k=1, 8 tok for k=2..9, 9 tok for k>=10):
    # MUST NEVER exceed tail_sliding_warmup_tokens=1024 AND MUST preserve chronological doc_pos in tail!
    var_blocks = [
        {
            "ckey": f"c{i}",
            "doc_pos": i * 502,
            "priority_score": 0.99 if i == 0 else (0.95 if i == 1 else 0.1),
            "toks": [10] * 502,
        }
        for i in range(16)
    ]

    def gemma_marker(k: int) -> list[int]:
        return [1] * (6 if k == 1 else (8 if k < 10 else 9))

    cfg_var = HYPIC.HYPICSeamConfig(
        seam_window_tokens=32,
        tail_sliding_warmup_tokens=1024,
        max_recompute_fraction=0.25,
        live_chunk_boundary_markers=True,
        tail_placement_mode="swtail",
    )
    plan_var = HYPIC.plan_hypic_stitch_layout(
        var_blocks, hdr_len=24, config=cfg_var, marker_toks_fn=gemma_marker, auto_clamp_to_budget=True
    )
    assert plan_var.tail_total_tokens <= 1024, f"Tail exceeded SW=1024: {plan_var.tail_total_tokens}"
    assert [b.ckey for b in plan_var.tail_blocks] == ["c0", "c1"], (
        f"Contiguous tail blocks reversed: {[b.ckey for b in plan_var.tail_blocks]}"
    )
    assert plan_var.recompute_fraction <= 0.25

    # Tight budget with variable markers MUST auto-clamp without throwing ValueError
    tight_blocks = [
        {"ckey": "c0", "doc_pos": 0, "priority_score": 1.0, "toks": [10] * 48},
        {"ckey": "c1", "doc_pos": 50, "priority_score": 0.1, "toks": [10] * 152},
    ]
    cfg_tight = HYPIC.HYPICSeamConfig(
        seam_window_tokens=8,
        tail_sliding_warmup_tokens=60,
        max_recompute_fraction=0.25,
        live_chunk_boundary_markers=True,
        tail_placement_mode="swtail",
    )
    plan_tight = HYPIC.plan_hypic_stitch_layout(
        tight_blocks, hdr_len=10, config=cfg_tight, marker_toks_fn=gemma_marker, auto_clamp_to_budget=True
    )
    assert plan_tight.tail_total_tokens <= cfg_tight.tail_sliding_warmup_tokens
    assert plan_tight.recompute_fraction <= 0.25


# ---------------------------------------------------------------------------
# 2. Guarded Runtime Parity & In-Place Slot Tests on Tiny Mock Gemma-4 MoE
# ---------------------------------------------------------------------------
def _make_tiny_mock_gemma4_moe(
    *,
    vocab_size: int = 128,
    hidden_size: int = 64,
    head_dim_slide: int = 64,
    head_dim_global: int = 64,
    n_q_heads: int = 4,
    n_kv_heads: int = 2,
    sliding_window: int = 16,
    seed: int = 42,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            var = x.float().pow(2).mean(dim=-1, keepdim=True)
            return ((x.float() * torch.rsqrt(var + 1e-6)) * self.weight.float()).to(x.dtype)

    class _RotaryEmb(nn.Module):
        def __init__(self, hd_s: int, hd_g: int):
            super().__init__()
            inv_s = 1.0 / (10000.0 ** (torch.arange(0, hd_s, 2).float() / hd_s))
            inv_g = 1.0 / (100000.0 ** (torch.arange(0, hd_g, 2).float() / hd_g))
            self.register_buffer("inv_s", inv_s)
            self.register_buffer("inv_g", inv_g)

        def forward(self, h: torch.Tensor, pos_ids: torch.Tensor, ltype: str):
            inv = self.inv_s if ltype == "sliding_attention" else self.inv_g
            freqs = pos_ids[..., None].float() * inv
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(h.dtype), emb.sin().to(h.dtype)

    class _SelfAttn(nn.Module):
        def __init__(self, hidden: int, hq: int, hkv: int, hd: int):
            super().__init__()
            self.head_dim = hd
            self.scaling = 1.0 / math.sqrt(hd)
            self.store_full_length_kv = False
            self.q_proj = nn.Linear(hidden, hq * hd, bias=False)
            self.k_proj = nn.Linear(hidden, hkv * hd, bias=False)
            self.v_proj = nn.Linear(hidden, hkv * hd, bias=False)
            self.o_proj = nn.Linear(hq * hd, hidden, bias=False)
            self.q_norm = _RMSNorm(hd)
            self.k_norm = _RMSNorm(hd)
            self.v_norm = _RMSNorm(hd)

    class _Router(nn.Module):
        def __init__(self, hidden: int, n_exp: int = 4, top_k: int = 2):
            super().__init__()
            self.proj = nn.Linear(hidden, n_exp, bias=False)
            self.top_k = top_k

        def forward(self, x: torch.Tensor):
            probs = F.softmax(self.proj(x), dim=-1)
            w, idx = torch.topk(probs, k=self.top_k, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            return probs, w, idx

    class _Experts(nn.Module):
        def __init__(self, hidden: int, inter: int = 32, n_exp: int = 4):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * inter, hidden) * 0.05)
            self.down_proj = nn.Parameter(torch.randn(n_exp, hidden, inter) * 0.05)
            self.act_fn = F.gelu

        def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for t in range(x.shape[0]):
                for k_i in range(top_k_index.shape[1]):
                    e = int(top_k_index[t, k_i].item())
                    proj = F.linear(x[t : t + 1], self.gate_up_proj[e])
                    g, u = proj.chunk(2, dim=-1)
                    y = F.linear(self.act_fn(g) * u, self.down_proj[e])
                    out[t : t + 1] += y * top_k_weights[t, k_i]
            return out

    class _Layer(nn.Module):
        def __init__(self, hidden: int, hq: int, hkv: int, hd: int):
            super().__init__()
            self.self_attn = _SelfAttn(hidden, hq, hkv, hd)
            self.input_layernorm = _RMSNorm(hidden)
            self.post_attention_layernorm = _RMSNorm(hidden)
            self.pre_feedforward_layernorm = _RMSNorm(hidden)
            self.post_feedforward_layernorm = _RMSNorm(hidden)
            self.mlp = nn.Sequential(
                nn.Linear(hidden, hidden, bias=False),
                nn.GELU(),
                nn.Linear(hidden, hidden, bias=False),
            )
            self.enable_moe_block = True
            self.post_feedforward_layernorm_1 = _RMSNorm(hidden)
            self.pre_feedforward_layernorm_2 = _RMSNorm(hidden)
            self.post_feedforward_layernorm_2 = _RMSNorm(hidden)
            self.router = _Router(hidden, n_exp=4, top_k=2)
            self.experts = _Experts(hidden, inter=32, n_exp=4)
            self.layer_scalar = None

    class _TextModel(nn.Module):
        def __init__(self):
            super().__init__()
            layer_types = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]
            self.config = SimpleNamespace(
                num_hidden_layers=len(layer_types),
                num_kv_shared_layers=0,
                layer_types=layer_types,
                sliding_window=sliding_window,
                final_logit_softcapping=None,
            )
            self.unique_layer_types = ["sliding_attention", "full_attention"]
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.rotary_emb = _RotaryEmb(head_dim_slide, head_dim_global)
            self.layers = nn.ModuleList(
                [
                    _Layer(
                        hidden_size,
                        n_q_heads,
                        n_kv_heads,
                        head_dim_slide if lt == "sliding_attention" else head_dim_global,
                    )
                    for lt in layer_types
                ]
            )
            self.norm = _RMSNorm(hidden_size)

    class _InnerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _TextModel()

    class _WrapperModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _InnerModel()
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    model = _WrapperModel().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _exact_full_prefill_reference(model: Any, input_ids: Any) -> dict[str, Any]:
    """Ground-truth exact FP32 full prefill over `input_ids (1, T)` on the tiny mock Gemma-4 MoE."""
    import torch
    from kvhawk import triton_turboquant_attn as TTQ

    tm = model.model.language_model
    tc = tm.config
    T = int(input_ids.shape[1])
    sw = int(tc.sliding_window)
    pos_ids = torch.arange(0, T, dtype=torch.long).unsqueeze(0)
    h = tm.embed_tokens(input_ids)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}

    p_q = torch.arange(T)[:, None]
    p_k = torch.arange(T)[None, :]
    allow_global = p_k <= p_q
    allow_slide = (p_k <= p_q) & ((p_q - p_k) < sw)

    hdr_global_pre_rope: dict[int, tuple[Any, Any]] = {}
    slide_kv: dict[int, tuple[Any, Any]] = {}
    global_kv_rot: dict[int, tuple[Any, Any]] = {}

    with torch.no_grad():
        for li, layer in enumerate(tm.layers):
            attn = layer.self_attn
            ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]
            hd = int(attn.head_dim)
            residual = h
            h_norm = layer.input_layernorm(h)

            q = attn.q_proj(h_norm).view(1, T, -1, hd)
            q = HYPIC._apply_rope(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k_raw = attn.k_proj(h_norm).view(1, T, -1, hd)
            v_raw = attn.v_proj(h_norm).view(1, T, -1, hd)
            k_pre = attn.k_norm(k_raw).transpose(1, 2)
            k_rot = HYPIC._apply_rope(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v_t = attn.v_norm(v_raw).transpose(1, 2)

            if ltype == "sliding_attention":
                slide_kv[li] = (k_rot.clone(), v_t.clone())
                attn_out = HYPIC._masked_attention_exact(q, k_rot, v_t, allow_slide, scale=float(attn.scaling))
            else:
                hdr_global_pre_rope[li] = (k_pre[0].clone(), v_t[0].clone())
                global_kv_rot[li] = (k_rot.clone(), v_t.clone())
                attn_out = HYPIC._masked_attention_exact(q, k_rot, v_t, allow_global, scale=float(attn.scaling))

            attn_out = attn_out.transpose(1, 2).contiguous().view(1, T, -1)
            h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            h = TTQ._run_layer_ffn_and_moe(layer, h)

        logits = model.lm_head(tm.norm(h)[:, -1, :])

    return {
        "hidden": h,
        "logits": logits,
        "global_pre_rope": hdr_global_pre_rope,
        "global_kv_rot": global_kv_rot,
        "slide_kv": slide_kv,
    }


def test_hypic_full_recompute_limit_zero_parity_and_inplace_slots_triton_interpret() -> None:
    """Guarded TRITON_INTERPRET=1 test on tiny mock Gemma-4 MoE:
      1. `W_seam == block_len` (`100%` recompute limit) matches exact full prefill to `< 1e-4` (0.0 parity!)
      2. Standard `<= 25%` HYPIC updates ONLY seam slots in-place, leaves non-seam slots bit-identical,
         warms all sliding layers to exact tail length, and preserves zero position drift!
    """
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Guard: this is a TRITON_INTERPRET test; in the Zero-PyTorch CPU job torch/triton are absent.
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from kvhawk import triton_turboquant_attn as TTQ

    model = _make_tiny_mock_gemma4_moe(head_dim_slide=64, head_dim_global=512, sliding_window=16, seed=123).to(torch.bfloat16)
    tm = model.model.language_model
    global_lis = [i for i, lt in enumerate(tm.config.layer_types) if lt == "full_attention"]
    slide_lis = [i for i, lt in enumerate(tm.config.layer_types) if lt == "sliding_attention"]

    hdr_ids = torch.tensor([[2, 10, 11, 12, 13, 14]], dtype=torch.long)  # h_len = 6
    b0 = [20, 21, 22, 23, 24, 25, 26, 27]
    b1 = [30, 31, 32, 33, 34, 35, 36, 37]
    b2 = [40, 41, 42, 43, 44, 45, 46, 47]
    b3 = [50, 51, 52, 53, 54, 55, 56, 57]
    full_ids = torch.tensor([hdr_ids[0].tolist() + b0 + b1 + b2 + b3], dtype=torch.long)

    # Ground-truth exact prefill over header alone and over full sequence
    ref_hdr = _exact_full_prefill_reference(model, hdr_ids)
    ref_full = _exact_full_prefill_reference(model, full_ids)

    hdr_kv = {li: ref_hdr["global_pre_rope"][li] for li in global_lis}
    hdr_slide_kv = {li: ref_hdr["slide_kv"][li] for li in slide_lis}

    cache = TTQ.PreallocTurboQuantKVCache(
        model,
        k_mse_bits=3,
        v_mse_bits=3,
        max_seq_len=128,
        k_codec_mode="pure3b_lloyd_max",
        keep_bf16_live=True,
        bf16_live_cap=128,
    )

    # Deliberately pack RANDOM GARBAGE 3-bit blocks to prove `W_seam == block_len` completely overwrites them!
    packed_garbage: dict[str, dict[int, dict[str, Any]]] = {}
    for ckey, toks in [("b0", b0), ("b1", b1), ("b2", b2), ("b3", b3)]:
        per_li: dict[int, dict[str, Any]] = {}
        for li in global_lis:
            cd = cache.codecs[li]
            rand_k = torch.randn(1, 2, len(toks), 512) * 5.0
            rand_v = torch.randn(1, 2, len(toks), 512) * 5.0
            kp = TTQ.quantize_keys_pure3b_lloyd_max(rand_k, cd)
            vp = cd.quantize_values(rand_v)
            per_li[li] = {"k_idx": kp["idx_p"], "k_norm": kp["k_norm"], "v_idx": vp["idx_p"], "v_norm": vp["v_norm"]}
        packed_garbage[ckey] = per_li

    # --- Test A: `W_seam == block_len` (100% recompute limit check -> 0.0 parity vs full prefill!) ---
    blocks = [
        {"ckey": "b0", "doc_pos": 0, "priority_score": 0.1, "toks": b0},
        {"ckey": "b1", "doc_pos": 8, "priority_score": 0.2, "toks": b1},
        {"ckey": "b2", "doc_pos": 16, "priority_score": 0.3, "toks": b2},
        {"ckey": "b3", "doc_pos": 24, "priority_score": 0.4, "toks": b3},
    ]
    cfg_full = HYPIC.HYPICSeamConfig(
        seam_window_tokens=8,
        tail_sliding_warmup_tokens=0,
        max_recompute_fraction=1.0,
        live_chunk_boundary_markers=False,
        repair_first_block_seam=True,
        tail_placement_mode="chrono",
    )
    plan_full = HYPIC.plan_hypic_stitch_layout(blocks, hdr_len=6, config=cfg_full, auto_clamp_to_budget=False)
    assert plan_full.is_full_body_contiguous
    assert plan_full.recompute_fraction == 1.0

    body_gpu_full = HYPIC.assemble_body_layer_gpu_with_sep_placeholders(
        plan_full, packed_garbage, global_lis, k_eq_v_mode=False, k_codec_mode="pure3b_lloyd_max"
    )
    res_full = HYPIC.hypic_stitch_and_repair_kv(
        model,
        hdr_kv,
        body_gpu_full,
        plan_full,
        global_lis,
        cache.codecs,
        cache,
        cfg_full,
        bucket_pad=False,
        k_eq_v_mode=False,
        k_codec_mode="pure3b_lloyd_max",
        keep_hdr_bf16=True,
        hdr_slide_kv=hdr_slide_kv,
        return_seam_hidden_for_test=True,
    )
    seam_h = res_full["seam_hidden"]
    ref_body_h = ref_full["hidden"][:, 6:, :]
    max_h_diff = float((seam_h - ref_body_h).abs().max().item())
    assert max_h_diff < 1e-4, f"100% seam recompute hidden parity failed: max_diff={max_h_diff}"

    hypic_logits = model.lm_head(tm.norm(seam_h)[:, -1, :])
    max_logit_diff = float((hypic_logits - ref_full["logits"]).abs().max().item())
    assert max_logit_diff < 1e-4, f"100% seam recompute logit parity failed: max_diff={max_logit_diff}"

    # Verify sliding cache populated to exact sliding_window=16 and matches ref_full!
    for li in slide_lis:
        sk_diff = float((cache.slide_k[li] - ref_full["slide_kv"][li][0][:, :, -16:, :]).abs().max().item())
        sv_diff = float((cache.slide_v[li] - ref_full["slide_kv"][li][1][:, :, -16:, :]).abs().max().item())
        assert sk_diff < 1e-4 and sv_diff < 1e-4, f"Sliding layer {li} mismatch: k={sk_diff}, v={sv_diff}"

    # --- Test B: Realistic `<= 25%` HYPIC with live markers + tail warmup + fused query ---
    blocks_8 = [
        {"ckey": f"blk{i}", "doc_pos": i * 16, "priority_score": 0.99 if i == 2 else 0.1 * i, "toks": [15 + i] * 14}
        for i in range(8)
    ]
    packed_8: dict[str, dict[int, dict[str, Any]]] = {}
    for b in blocks_8:
        per_li = {}
        for li in global_lis:
            cd = cache.codecs[li]
            rk = torch.randn(1, 2, len(b["toks"]), 512) * 0.2
            rv = torch.randn(1, 2, len(b["toks"]), 512) * 0.2
            kp = TTQ.quantize_keys_pure3b_lloyd_max(rk, cd)
            vp = cd.quantize_values(rv)
            per_li[li] = {"k_idx": kp["idx_p"], "k_norm": kp["k_norm"], "v_idx": vp["idx_p"], "v_norm": vp["v_norm"]}
        packed_8[b["ckey"]] = per_li

    cfg_25 = HYPIC.HYPICSeamConfig(
        seam_window_tokens=3,  # 2-tok sep + 1-tok content = 3 tok per body block
        tail_sliding_warmup_tokens=16,  # 1 top block (14 + 2 = 16 tok) in tail -> (7*3 + 16)/(8*16) = 37/128 = 28.9% -> auto-clamped <= 25% (32/128)!
        max_recompute_fraction=0.25,
        live_chunk_boundary_markers=True,
        tail_placement_mode="swtail",
        keep_repaired_seams_bf16=False,
    )
    plan_25 = HYPIC.plan_hypic_stitch_layout(
        blocks_8, hdr_len=6, config=cfg_25, marker_toks_fn=lambda k: [90, 90 + k], auto_clamp_to_budget=True
    )
    assert plan_25.recompute_fraction <= 0.25
    assert len(plan_25.tail_blocks) == 1 and plan_25.tail_blocks[0].ckey == "blk2"

    # Snapshot pre-seam buf_k/buf_v to verify non-seam slots remain bit-for-bit untouched
    body_gpu_25 = HYPIC.assemble_body_layer_gpu_with_sep_placeholders(
        plan_25, packed_8, global_lis, k_eq_v_mode=False, k_codec_mode="pure3b_lloyd_max"
    )
    from kvhawk import fused_rope_paging as FRP

    FRP.page_packed_blocks_into_triton_cache_fused(
        model, hdr_kv, body_gpu_25, plan_25.body_total_tokens, global_lis, cache.codecs,
        cache=cache, bucket_pad=False, k_eq_v_mode=False, k_codec_mode="pure3b_lloyd_max", keep_hdr_bf16=True,
    )
    pre_v_idx = {li: cache.buf_v[li]["idx_p"][:, :, : plan_25.body_total_tokens, :].clone() for li in global_lis}
    pre_k_idx = {li: cache.buf_k[li]["idx_p"][:, :, : plan_25.body_total_tokens, :].clone() for li in global_lis}

    q_tail = torch.tensor([[60, 61, 62, 63]], dtype=torch.long)
    res_25 = HYPIC.hypic_stitch_and_repair_kv(
        model,
        hdr_kv,
        body_gpu_25,
        plan_25,
        global_lis,
        cache.codecs,
        cache,
        cfg_25,
        bucket_pad=False,
        k_eq_v_mode=False,
        k_codec_mode="pure3b_lloyd_max",
        keep_hdr_bf16=True,
        q_tail_ids=q_tail,
    )
    assert res_25["fused_tail_and_query"] is True
    assert res_25["seams_in_bf16"] is False
    assert res_25["q_state"] is not None and res_25["q_state"]["h_last"] is not None
    assert cache.seq_len == 6 + plan_25.body_total_tokens + plan_25.tail_total_tokens + 4

    seam_set = set(plan_25.seam_slot_indices)
    non_seam_slots = [s for s in range(plan_25.body_total_tokens) if s not in seam_set]
    assert len(non_seam_slots) > 0
    for li in global_lis:
        assert cache.layer_len[li] == plan_25.body_total_tokens
        assert cache.bf16_live_len[li] == 6 + plan_25.tail_total_tokens + 4
        # Non-seam slots MUST be 100% bit-for-bit untouched!
        assert torch.equal(
            cache.buf_v[li]["idx_p"][:, :, non_seam_slots, :],
            pre_v_idx[li][:, :, non_seam_slots, :],
        )
        assert torch.equal(
            cache.buf_k[li]["idx_p"][:, :, non_seam_slots, :],
            pre_k_idx[li][:, :, non_seam_slots, :],
        )
        # Reserved sep slots (which started as zero) MUST now be overwritten & finite!
        sep_sl = list(plan_25.reserved_sep_slot_indices)
        assert torch.isfinite(cache.buf_k[li]["k_norm"][:, :, sep_sl, :].float()).all()
        assert float(cache.buf_k[li]["k_norm"][:, :, sep_sl, :].float().abs().sum().item()) > 0.0

    # All sliding layers MUST be warmed to exact sliding_window=16!
    for li in slide_lis:
        assert int(cache.slide_k[li].shape[2]) == 16
        assert torch.isfinite(cache.slide_k[li]).all()
        assert torch.isfinite(cache.slide_v[li]).all()

    # --- Test C: `keep_repaired_seams_bf16=True` + `extract_header_slide_kv_for_hypic` (<bos> sliding sink) ---
    ext_hdr_slide, ext_bos_pre = HYPIC.extract_header_slide_kv_for_hypic(model, hdr_ids)
    assert set(ext_hdr_slide.keys()) == set(slide_lis)
    assert set(ext_bos_pre.keys()) == set(slide_lis)
    cfg_25_bf16 = HYPIC.HYPICSeamConfig(
        seam_window_tokens=3,
        tail_sliding_warmup_tokens=16,
        max_recompute_fraction=0.25,
        live_chunk_boundary_markers=True,
        tail_placement_mode="swtail",
        keep_repaired_seams_bf16=True,
    )
    pre_ptrs = {li: (cache.buf_k[li]["idx_p"].data_ptr(), cache.buf_v[li]["idx_p"].data_ptr()) for li in global_lis}
    res_25_bf16 = HYPIC.hypic_stitch_and_repair_kv(
        model,
        hdr_kv,
        body_gpu_25,
        plan_25,
        global_lis,
        cache.codecs,
        cache,
        cfg_25_bf16,
        bucket_pad=False,
        k_eq_v_mode=False,
        k_codec_mode="pure3b_lloyd_max",
        keep_hdr_bf16=True,
        q_tail_ids=q_tail,
        hdr_slide_kv=ext_hdr_slide,
        hdr_slide_bos_pre_kv=ext_bos_pre,
    )
    assert res_25_bf16["seams_in_bf16"] is True
    assert cache.seq_len == 6 + plan_25.body_total_tokens + plan_25.tail_total_tokens + 4
    n_non_seam = len(non_seam_slots)
    for li in global_lis:
        # Compacted in-place with ZERO buffer pointer reallocation (CUDAGraph safe!)
        assert (cache.buf_k[li]["idx_p"].data_ptr(), cache.buf_v[li]["idx_p"].data_ptr()) == pre_ptrs[li]
        assert cache.layer_len[li] == n_non_seam
        assert cache.bf16_live_len[li] == 6 + plan_25.seam_recomputed_tokens + plan_25.tail_total_tokens + 4
        assert torch.equal(
            cache.buf_v[li]["idx_p"][:, :, :n_non_seam, :],
            pre_v_idx[li][:, :, non_seam_slots, :],
        )
        assert torch.equal(
            cache.buf_k[li]["idx_p"][:, :, :n_non_seam, :],
            pre_k_idx[li][:, :, non_seam_slots, :],
        )
        assert torch.isfinite(cache.bf16_live_k[li][:, :, : cache.bf16_live_len[li], :]).all()

    # --- Test D: `keep_hdr_bf16=False` + `keep_bf16_live=False` + `k_codec_mode="2b_qjl"` ---
    cache_qjl = TTQ.PreallocTurboQuantKVCache(
        model,
        k_mse_bits=2,
        v_mse_bits=3,
        max_seq_len=256,
        k_codec_mode="2b_qjl",
        keep_bf16_live=False,
    )
    packed_qjl: dict[str, dict[int, dict[str, Any]]] = {}
    for b in blocks_8[:4]:
        per_li = {}
        for li in global_lis:
            cd = cache_qjl.codecs[li]
            rk = torch.randn(1, 2, len(b["toks"]), 512) * 0.2
            rv = torch.randn(1, 2, len(b["toks"]), 512) * 0.2
            kp = cd.quantize_keys(rk)
            vp = cd.quantize_values(rv)
            per_li[li] = {
                "k_idx": kp["idx_p"],
                "k_qjl": kp["qjl_p"],
                "k_norm": kp["k_norm"],
                "r_norm": kp["r_norm"],
                "v_idx": vp["idx_p"],
                "v_norm": vp["v_norm"],
            }
        packed_qjl[b["ckey"]] = per_li
    cfg_qjl = HYPIC.HYPICSeamConfig(
        seam_window_tokens=2,
        tail_sliding_warmup_tokens=16,
        max_recompute_fraction=0.40,
        live_chunk_boundary_markers=False,
    )
    plan_qjl = HYPIC.plan_hypic_stitch_layout(blocks_8[:4], hdr_len=6, config=cfg_qjl)
    body_qjl = HYPIC.assemble_body_layer_gpu_with_sep_placeholders(
        plan_qjl, packed_qjl, global_lis, k_eq_v_mode=False, k_codec_mode="2b_qjl"
    )
    res_qjl = HYPIC.hypic_stitch_and_repair_kv(
        model,
        hdr_kv,
        body_qjl,
        plan_qjl,
        global_lis,
        cache_qjl.codecs,
        cache_qjl,
        cfg_qjl,
        bucket_pad=False,
        k_eq_v_mode=False,
        k_codec_mode="2b_qjl",
        keep_hdr_bf16=False,
        q_tail_ids=q_tail,
    )
    assert res_qjl["seams_in_bf16"] is False
    expected_total_qjl = 6 + plan_qjl.body_total_tokens + plan_qjl.tail_total_tokens + 4
    assert cache_qjl.seq_len == expected_total_qjl
    for li in global_lis:
        assert cache_qjl.layer_len[li] == expected_total_qjl


# ---------------------------------------------------------------------------
# 3. Runner Priority Helper, Report JSON <-> Markdown Parity & Hygiene Leaks
# ---------------------------------------------------------------------------
def test_hypic_hop2_tail_priority_helper() -> None:
    import run_hypic_longbench_v2 as V071

    specs = [
        {"ckey": "c0", "source": "arm2_contig", "rrf_score": 0.025, "doc_pos": 0, "toks": [1] * 10},
        {"ckey": "c1", "source": "arm2_contig", "rrf_score": 0.032, "doc_pos": 10, "toks": [2] * 10},
        {"ckey": "s9", "source": "kvhawk_hop2", "rrf_score": 0.0, "doc_pos": 20, "toks": [3] * 10},
        {"ckey": "s10", "source": "kvhawk_hop2", "rrf_score": 0.0, "doc_pos": 30, "toks": [4] * 10},
    ]
    out = V071.assign_hypic_priority_scores(specs, hop2_tail_priority=True)
    ranked = [s["ckey"] for s in sorted(out, key=lambda s: -float(s["priority_score"]))]
    # #1 Hop-1 + #1 Hop-2 lead; secondary Hop-2 (#2+) MUST stay below primary Hop-1 chunks!
    assert ranked == ["c1", "s9", "c0", "s10"]


def test_v071_hypic_report_json_and_markdown_parity() -> None:
    json_path = RESULTS_DIR / "hypic_longbench_v2_report.json"
    md_path = RESULTS_DIR / "HYPIC_LONGBENCH_V2_REPORT.md"
    assert json_path.is_file(), f"Missing {json_path}"
    assert md_path.is_file(), f"Missing {md_path}"

    rep = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")

    assert rep["schema"] == "kvhawk_v071_hypic_longbench_v2_report_v1"
    assert rep["version"] == "0.7.1"
    assert rep["feature_id"] == "KVH-042"
    assert rep["dataset"]["manifest_items"] == 100
    assert rep["dataset"]["manifest_sha256"] == "10930b0463ceb212bfbe8b0c1ff3d7ec7d89bbe97a6ffdb2970e7a1d4de44e12"

    # Integrity & zero-cheating recompute guard
    mi = rep["model_and_integrity"]
    assert mi["weight_sha_before"] == mi["weight_sha_after"]
    assert mi["weight_updates"] == 0
    assert mi["attention_30_of_30_verified"] is True
    assert mi["single_step_logit_parity"]["passed"] is True
    rb = mi["recompute_budget_invariant"]
    assert rb["max_allowed_fraction"] == 0.25
    assert rb["items_checked"] == 100
    assert rb["items_violating_cap"] == 0
    assert rb["recompute_fraction"]["max"] <= 0.25

    # Compute ledger: strictly Colab-only, <= 22.00 CU, ZERO Modal, 0 active sessions
    cu = rep["compute_ledger"]
    assert cu["within_budget_cap"] is True
    assert cu["account_delta_cu"] <= 22.0
    assert cu["modal_spend_usd"] == 0.0
    assert cu["active_sessions_after_stop"] == 0
    assert cu["usage_rate_after_stop_cu_hr"] == 0.0

    # All 6 arms complete 100/100 and match upstream result.py verbatim
    for arm_k in ("arm0", "arm1", "arm2", "arm3_v051", "arm3_v052", "arm3_v071_hypic"):
        sm = rep["arms_100"][arm_k]
        assert sm["count"] == 100
        assert sm["accuracy_pct"] == rep["upstream_result_py_crosscheck"][arm_k]["overall_acc"]
        assert f"{sm['accuracy_pct']:.1f}% ({sm['correct']}/100)" in md

    # Key headline numbers + live CUDA parity values present identically in Markdown
    v71 = rep["arms_100"]["arm3_v071_hypic"]
    lat = rep["same_gpu_blackwell_g4_latency"]
    lp = mi["single_step_logit_parity"]
    assert f"`{v71['accuracy_pct']:.1f}%`" in md
    assert f"`{v71['code_repo_acc_pct']:.1f}%`" in md
    assert f"`{lat['arm3_v071_hypic_n100']['ttft_ms']['p50']:.2f} ms`" in md
    assert f"`{lat['ttft_speedup_vs_arm2_all100']:.2f}x`" in md
    assert f"`{lat['ttft_speedup_vs_arm1_128k']:.2f}x`" in md
    assert f"`{cu['account_delta_cu']:.2f} CU`" in md
    assert f"`cudagraph_vs_ref_step1_cosine = {lp['cudagraph_vs_ref_step1_cosine']}`" in md
    assert f"`step0_max_abs_diff = {lp['step0_max_abs_diff']}`" in md
    assert f"`step1_exact_slide_max_abs_diff = {lp['step1_exact_slide_max_abs_diff']}`" in md
    assert len(rep["phase_a_discordant_23_ablations"]) == 6
    for ab in rep["phase_a_discordant_23_ablations"]:
        assert ab["recompute_fraction_p50"] <= ab["recompute_fraction_max"] + 1e-9
        assert ab["recompute_fraction_max"] <= 0.25 + 1e-9
        assert f"`{ab['config_id']}`" in md


def test_v071_zero_path_or_ip_leaks() -> None:
    """Verify zero local home-dir paths, private IPs, or secrets leaked into committed v0.7.1 artifacts."""
    targets = [
        REPO_ROOT / "src" / "kvhawk" / "hypic_seam_recompute.py",
        REPO_ROOT / "benchmarks" / "v071" / "run_hypic_longbench_v2.py",
        REPO_ROOT / "benchmarks" / "v071" / "build_hypic_report.py",
        RESULTS_DIR / "hypic_longbench_v2_report.json",
        RESULTS_DIR / "HYPIC_LONGBENCH_V2_REPORT.md",
        REPO_ROOT / "tests" / "test_v071_hypic_cpu.py",
    ]
    home_pat = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")
    ip_pat = re.compile(r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")
    for p in targets:
        assert p.is_file(), f"Missing target file {p}"
        txt = p.read_text(encoding="utf-8")
        m_home = home_pat.search(txt)
        assert m_home is None, f"Local home path leak in {p.name}: {m_home.group(0)!r}"
        m_ip = ip_pat.search(txt)
        assert m_ip is None, f"Private IP leak in {p.name}: {m_ip.group(0)!r}"

