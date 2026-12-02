#!/usr/bin/env python3
"""KVHawk v0.6.0 Wave 2 Colab L4 #1 Benchmark: W4A16/W8A16 Gemma-4 26B-A4B + CUDA Graph + LowRAM pure3b A/B.

Modes:
  - `--dry-run-cpu`: 0.00 CU local CPU validation (`TRITON_INTERPRET=1`) exercising streaming
    multi-shard safetensors loading (`cfg_A` / `cfg_B` / `cfg_C_untied` / `cfg_C_tied`),
    exact 26B-A4B VRAM accounting @ 32K & 128K KV, `Gemma4System1Runner` (sliced `lm_head`,
    block-diagonal Pool 1 mask, `L-8` tap), `commit_kv=True` Gate A3 0-drift with
    `AdaptiveMoEDraftPolicy` + `SharedCudaGraphPoolManager`, and `pure3b_lloyd_max` vs `2b_qjl` A/B.
  - `--live-cuda`: Wave 2 Colab L4 (`22.49 GiB`) live evaluation on `google/gemma-4-26B-A4B-it`
    and `google/gemma-4-E2B-it`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from kvhawk.block_speculation import (
    DEFAULT_JUDGE_GRAPH_SHAPES,
    DEFAULT_SPEC_GRAPH_SHAPES,
    ActiveCartridgeSuffixDrafter,
    AdaptiveMoEDraftPolicy,
    SharedCudaGraphPoolManager,
    TwoPointerModelKVCache,
    greedy_1by1_generate_triton,
    speculative_block_generate_triton,
)
from kvhawk.system1_contracts import EngineForwardSpec

EVAL_SCHEMA = "kvhawk.v060.eval_w4a16_26b_l4/v1"

CONFIG_PRESETS: dict[str, dict[str, Any]] = {
    "cfg_A": {"quant_attn_shared": False, "lm_head_bits": 16, "tied_lm_head": False},
    "cfg_B": {"quant_attn_shared": True, "lm_head_bits": 16, "tied_lm_head": False},
    "cfg_C_untied": {"quant_attn_shared": True, "lm_head_bits": 8, "tied_lm_head": False},
    "cfg_C_tied": {"quant_attn_shared": True, "lm_head_bits": 8, "tied_lm_head": True},
}


def _default_output_path() -> Path:
    data_root = os.environ.get("KVHAWK_DATA_ROOT")
    if data_root:
        return Path(data_root) / "v060_w4a16_26b_l4_eval.json"
    return Path.cwd() / "v060_w4a16_26b_l4_eval.json"


def _project_kv_vram_gib(seq_len: int, *, k_eq_v_mode: bool = True) -> float:
    """Projected Gemma-4 26B-A4B KV cache footprint in GiB (25 sliding @ 1024 + 5 global 3-bit)."""
    # Sliding: 25 layers * 8 kv_heads * 256 head_dim * 2 (K+V) * 2 B (BF16) * min(seq_len, 1024)
    slide_toks = min(int(seq_len), 1024)
    slide_bytes = 25 * 8 * 256 * 2 * 2 * slide_toks
    # Global: 5 layers * 2 kv_heads * (194 B single-buffer K==V or 390 B dual K+V)
    glob_b_per_tok = 1940 if k_eq_v_mode else 3900
    glob_bytes = int(seq_len) * glob_b_per_tok
    return round((slide_bytes + glob_bytes) / float(1024 ** 3), 4)


def _write_mock_sharded_26b_checkpoint(ckpt_dir: Path, seed: int = 2026) -> tuple[Any, Any]:
    """Create a realistic 2-shard safetensors mock Gemma-4 26B-A4B MoE checkpoint on CPU."""
    import torch
    from safetensors.torch import save_file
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
    model = Gemma4ForCausalLM(cfg).to(torch.bfloat16).eval()
    cfg.save_pretrained(str(ckpt_dir))

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    keys = sorted(sd.keys())
    mid = len(keys) // 2
    shard1 = {k: sd[k] for k in keys[:mid]}
    shard2 = {k: sd[k] for k in keys[mid:]}
    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_file(shard1, str(ckpt_dir / s1_name))
    save_file(shard2, str(ckpt_dir / s2_name))
    weight_map = {k: (s1_name if k in shard1 else s2_name) for k in keys}
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in sd.values())}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return model, cfg


def run_dry_run_cpu(configs: list[str], kv_lengths: list[int], max_new_tokens: int) -> dict[str, Any]:
    """0.00 CU CPU + TRITON_INTERPRET=1 end-to-end validation of all Wave 1/2 deliverables."""
    os.environ["TRITON_INTERPRET"] = "1"
    import torch
    import torch.nn.functional as F
    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.gemma4_26b_engine import (
        Gemma4System1Runner,
        estimate_gemma4_26b_vram_gib,
        load_gemma4_26b_w4a16_streaming,
    )
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    t0 = time.perf_counter()
    cfg_results: dict[str, Any] = {}
    runner_audit: dict[str, Any] = {}
    gate_a3_audit: dict[str, Any] = {}
    lowram_ab: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="kvhawk_v060_dry_") as td:
        ckpt_dir = Path(td) / "mock_26b"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        _, cfg = _write_mock_sharded_26b_checkpoint(ckpt_dir)

        model_for_audit = None
        for cname in configs:
            preset = CONFIG_PRESETS[cname]
            m_q, stats = load_gemma4_26b_w4a16_streaming(
                ckpt_dir,
                group_size=128,
                quant_attn_shared=preset["quant_attn_shared"],
                lm_head_bits=preset["lm_head_bits"],
                tied_lm_head=preset["tied_lm_head"],
                dtype=torch.bfloat16,
                device="cpu",
                config=cfg,
            )
            est = estimate_gemma4_26b_vram_gib(
                group_size=128,
                quant_attn_shared=preset["quant_attn_shared"],
                lm_head_bits=preset["lm_head_bits"],
                tied_lm_head=preset["tied_lm_head"],
            )
            kv_proj = {
                str(kl): round(est["total_gib"] + _project_kv_vram_gib(kl, k_eq_v_mode=True), 3)
                for kl in kv_lengths
            }
            cfg_results[cname] = {
                "shards_streamed": stats["shards_streamed"],
                "mock_total_bytes": stats["total_model_bytes"],
                "theoretical_26b_gib": est["total_gib"],
                "theoretical_experts_gib": est["experts_gib"],
                "projected_total_vram_gib_by_kv_len": kv_proj,
                "fits_22_49_gib_l4": all(v < 18.5 for v in kv_proj.values()),
                "router_dtypes": stats["router_dtypes"],
                "norm_dtypes": stats["norm_dtypes"],
            }
            if cname == "cfg_C_untied" or model_for_audit is None:
                model_for_audit = m_q

        assert model_for_audit is not None

        # 2. SharedCudaGraphPoolManager single-pool contract (C in {1,5,9,17,33} + 1q + 16q)
        pool_mgr = SharedCudaGraphPoolManager(
            spec_shapes=DEFAULT_SPEC_GRAPH_SHAPES,
            judge_shapes=DEFAULT_JUDGE_GRAPH_SHAPES,
            enable_cuda_graph=True,
        )
        for c_shape in DEFAULT_SPEC_GRAPH_SHAPES:
            pool_mgr.capture(c_shape, lambda _c=c_shape: _c)
        for j_shape, j_toks in DEFAULT_JUDGE_GRAPH_SHAPES.items():
            pool_mgr.capture(j_shape, lambda _t=j_toks: _t)

        # 3. Gemma4System1Runner audit: sliced lm_head, block-diag Pool 1 mask, L-8 tap
        tm = model_for_audit.model
        g_li = 3
        codec_g = TQ.TurboQuantCodec(64, k_mse_bits=2, v_mse_bits=2, seed=1000 + g_li * 97)
        gen_rng = torch.Generator(device="cpu").manual_seed(77)
        k_p0 = torch.randn((1, 1, 16, 64), generator=gen_rng)
        p0_slab = PackedKVSlab.from_dense(k_p0, None, codec_g, k_eq_v=True, slab_id="p0_dry", read_only=True)
        tp_cache = TwoPointerModelKVCache(
            model_for_audit, pool0_slabs={g_li: p0_slab}, codecs={g_li: codec_g}, pool1_mode="packed", k_eq_v=True
        )
        runner = Gemma4System1Runner(model_for_audit, tp_cache, graph_pool_manager=pool_mgr)

        q0_toks = [11, 12, 13, 14]
        q1_toks = [21, 22, 23, 24, 25]
        q0_alt = [91, 92, 93, 94]
        ans_ids = (5, 17, 42, 100)

        spec_full = EngineForwardSpec(
            quant_mode="w4a16_all",
            lm_head_mode="w8a16_untied",
            answer_token_ids=None,
            block_diag_lengths=(len(q0_toks), len(q1_toks)),
            extract_layer_offset=-1,
        )
        spec_sliced = EngineForwardSpec(
            quant_mode="w4a16_all",
            lm_head_mode="w8a16_untied",
            answer_token_ids=ans_ids,
            block_diag_lengths=(len(q0_toks), len(q1_toks)),
            extract_layer_offset=-1,
        )
        spec_notap = EngineForwardSpec(
            quant_mode="w4a16_all",
            lm_head_mode="w8a16_untied",
            answer_token_ids=ans_ids,
            block_diag_lengths=(len(q0_toks), len(q1_toks)),
            extract_layer_offset=None,
        )
        out_full = runner.forward_judge_batch(q0_toks + q1_toks, [3, 8], spec_full)
        out_sliced = runner.forward_judge_batch(q0_toks + q1_toks, [3, 8], spec_sliced)
        out_notap = runner.forward_judge_batch(q0_toks + q1_toks, [3, 8], spec_notap)
        out_alt = runner.forward_judge_batch(q0_alt + q1_toks, [3, 8], spec_sliced)

        sliced_diff = float((out_sliced["logits"] - out_full["logits"][:, list(ans_ids)]).abs().max().item())
        bleed_diff = float((out_sliced["logits"][1] - out_alt["logits"][1]).abs().max().item())
        tap_drift = float((out_sliced["logits"] - out_notap["logits"]).abs().max().item())
        runner_audit = {
            "sliced_lm_head_max_diff": sliced_diff,
            "block_diag_cross_bleed_diff": bleed_diff,
            "l8_tap_logit_drift": tap_drift,
            "pool0_tokens": out_sliced["pool0_tokens"],
            "pool1_tokens": out_sliced["pool1_tokens"],
            "graph_pool_stats": pool_mgr.stats(),
        }

        # 4. Gate A3 commit_kv=True 0-drift + AdaptiveMoEDraftPolicy on W4A16 26B mock
        prompt_ids = [10, 20, 30, 40, 50, 60, 70, 80]
        c_base = TTQ.PreallocTurboQuantKVCache(model_for_audit, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
        base_res = greedy_1by1_generate_triton(
            model_for_audit, c_base, prompt_ids, max_new_tokens=min(10, max_new_tokens), eos_ids=set(), use_bf16_dot=False
        )
        drafter = ActiveCartridgeSuffixDrafter(
            min_n=3,
            max_n=6,
            max_draft_k=16,
            kvimage_blocks=[("blk_code", prompt_ids[-4:] + base_res["generated_ids"])],
        )
        policy = AdaptiveMoEDraftPolicy(allowed_ks=(4, 8, 16, 32))
        c_spec = TTQ.PreallocTurboQuantKVCache(model_for_audit, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
        spec_res = speculative_block_generate_triton(
            model_for_audit,
            c_spec,
            prompt_ids,
            drafter,
            max_new_tokens=min(10, max_new_tokens),
            max_draft_k=16,
            temperature=0.0,
            eos_ids=set(),
            baseline_ids=base_res["generated_ids"],
            baseline_tok_per_s=base_res["tok_per_s"],
            adaptive_policy=policy,
        )
        gate_a3_audit = {
            "exact_token_match": bool(spec_res["exact_token_match"]),
            "token_drift": int(sum(a != b for a, b in zip(spec_res["generated_ids"], base_res["generated_ids"]))),
            "recomputed_lower_tokens": int(spec_res["recomputed_lower_tokens"]),
            "alpha_bar": spec_res["alpha_bar"],
            "adaptive_policy": spec_res["adaptive_policy"],
        }

        # 5. LowRAM pure3b_lloyd_max vs 2b_qjl A/B on D=512 (E2B K!=V & 26B K==V)
        torch.manual_seed(99)
        N_ab, D_ab = 8, 512
        cd_ab = TQ.TurboQuantCodec(D_ab, k_mse_bits=2, v_mse_bits=3, seed=555)
        k_raw = torch.randn((1, 2, N_ab, D_ab), dtype=torch.float32)
        v_raw = k_raw * torch.pow(k_raw.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5)
        kn_w = (torch.ones(D_ab) + 0.12 * torch.randn(D_ab)).clamp(min=0.5)
        cos_f = torch.ones((1, N_ab, D_ab), dtype=torch.float32)
        sin_f = torch.zeros((1, N_ab, D_ab), dtype=torch.float32)
        q_ab = torch.randn((1, 16, 1, D_ab), dtype=torch.float32) * (D_ab ** -0.25)

        kp_2b = cd_ab.quantize_keys(k_raw)
        kp_3b = TTQ.quantize_keys_pure3b_lloyd_max(k_raw, cd_ab)
        vp_3b = cd_ab.quantize_values(v_raw)

        rep_2b = FRP.fused_rope_repack_keys_triton(
            kp_2b["idx_p"], kp_2b["qjl_p"], kp_2b["k_norm"], kp_2b["r_norm"], cos_f, sin_f, cd_ab, k_codec_mode="2b_qjl"
        )
        rep_3b = FRP.fused_rope_repack_keys_triton(
            kp_3b["idx_p"], None, kp_3b["k_norm"], None, cos_f, sin_f, cd_ab, k_codec_mode="pure3b_lloyd_max"
        )
        keqv_3b = FRP.fused_keqv_v_to_k_rope_triton(
            vp_3b["idx_p"], vp_3b["v_norm"], kn_w, cos_f, sin_f, cd_ab, k_codec_mode="pure3b_lloyd_max"
        )
        out_2b = TTQ.turboquant_attention_triton(q_ab, rep_2b, vp_3b, cd_ab, scale=1.0, causal_from_end=False, use_bf16_dot=False, k_codec_mode="2b_qjl")
        out_3b = TTQ.turboquant_attention_triton(q_ab, rep_3b, vp_3b, cd_ab, scale=1.0, causal_from_end=False, use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max")
        out_keqv_3b = TTQ.turboquant_attention_triton(q_ab, keqv_3b, vp_3b, cd_ab, scale=1.0, causal_from_end=False, use_bf16_dot=False, k_codec_mode="pure3b_lloyd_max")

        # Reconstruction cosine comparison: pure3b_lloyd_max vs 2b_qjl
        k_deq_3b = TTQ.dequantize_keys_pure3b_lloyd_max(kp_3b, cd_ab)
        cos_3b = float(F.cosine_similarity(k_deq_3b, k_raw, dim=-1).mean().item())
        idx_2b = TQ.unpack_2bit(kp_2b["idx_p"])
        z_2b = TQ.unpack_1bit_signs(kp_2b["qjl_p"], dtype=torch.float32)
        k_deq_2b = cd_ab.pi_k.inverse(
            (cd_ab.k_centroids[idx_2b] + cd_ab.s_qjl.inverse(z_2b) * (cd_ab.qjl_const * kp_2b["r_norm"].float()))
            * kp_2b["k_norm"].float()
        )
        cos_2b = float(F.cosine_similarity(k_deq_2b, k_raw, dim=-1).mean().item())

        lowram_ab = {
            "2b_qjl_packed_bytes_per_head": int(kp_2b["idx_p"].shape[-1] + kp_2b["qjl_p"].shape[-1]),
            "pure3b_packed_bytes_per_head": int(kp_3b["idx_p"].shape[-1]),
            "2b_qjl_key_recon_cos": round(cos_2b, 5),
            "pure3b_key_recon_cos": round(cos_3b, 5),
            "attn_2b_vs_3b_cos": round(float(F.cosine_similarity(out_2b.flatten(), out_3b.flatten(), dim=0).item()), 5),
            "keqv_pure3b_finite": bool(torch.isfinite(out_keqv_3b).all().item()),
        }

    return {
        "schema": EVAL_SCHEMA,
        "mode": "dry_run_cpu",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "configs": cfg_results,
        "system1_runner_audit": runner_audit,
        "gate_a3_audit": gate_a3_audit,
        "lowram_pure3b_vs_2b_qjl_ab": lowram_ab,
        "all_dry_checks_passed": bool(
            runner_audit["sliced_lm_head_max_diff"] == 0.0
            and runner_audit["block_diag_cross_bleed_diff"] == 0.0
            and runner_audit["l8_tap_logit_drift"] == 0.0
            and runner_audit["graph_pool_stats"]["all_entries_share_single_pool"]
            and gate_a3_audit["exact_token_match"]
            and gate_a3_audit["token_drift"] == 0
            and gate_a3_audit["recomputed_lower_tokens"] == 0
            and lowram_ab["2b_qjl_packed_bytes_per_head"] == lowram_ab["pure3b_packed_bytes_per_head"] == 192
            and lowram_ab["keqv_pure3b_finite"]
        ),
    }


_CANONICAL_E2B_HUNT3_8_NEEDLES: tuple[tuple[str, str, str], ...] = (
    ("MAX_BODY_SIZE_SCOPE_KEY", "starlette.max_body_size", 'MAX_BODY_SIZE_SCOPE_KEY = "starlette.max_body_size"'),
    ("HTTP_100_CONTINUE", "100", "HTTP_100_CONTINUE = 100"),
    ("HTTP_207_MULTI_STATUS", "207", "HTTP_207_MULTI_STATUS = 207"),
    ("HTTP_417_EXPECTATION_FAILED", "417", "HTTP_417_EXPECTATION_FAILED = 417"),
    ("ALT_V_ARGS", "v__args", 'ALT_V_ARGS = "v__args"'),
    ("VALIDATOR_CONFIG_KEY", "__validator_config__", 'VALIDATOR_CONFIG_KEY = "__validator_config__"'),
    ("SHAPE_GENERIC", "10", "SHAPE_GENERIC = 10"),
    ("CONFIGFILE_KEY", "pydantic-mypy", 'CONFIGFILE_KEY = "pydantic-mypy"'),
)

_CODE_DIFF_CARTRIDGE_BLOCK: str = (
    "/* kernel/sched/fair.c - CFS wakeup preemption & lag check */\n"
    "static void check_preempt_wakeup_fair(struct rq *rq, struct task_struct *p, int wake_flags)\n"
    "{\n"
    "    struct task_struct *curr = rq->curr;\n"
    "    struct sched_entity *se = &curr->se, *pse = &p->se;\n"
    "    struct cfs_rq *cfs_rq = task_cfs_rq(curr);\n"
    "    if (unlikely(se == pse))\n"
    "        return;\n"
    "    if (test_tsk_need_resched(curr))\n"
    "        return;\n"
    "    if (unlikely(wake_flags & WF_SYNC) && entity_eligible(cfs_rq, pse)) {\n"
    "        resched_curr(rq);\n"
    "        return;\n"
    "    }\n"
    "    update_curr(cfs_rq);\n"
    "    if (pick_eevdf(cfs_rq) == pse)\n"
    "        resched_curr(rq);\n"
    "}\n"
)


def _normalize_mh32_literal(raw: str) -> str:
    txt = str(raw or "").strip()
    if txt.startswith("```"):
        lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
        txt = "\n".join(lines).strip()
    first = txt.splitlines()[0].strip() if txt else ""
    first = first.strip("`\"' ;,.")
    return first


def _build_mh32_evidence_context(item: dict[str, Any]) -> str:
    """Build deterministic self-contained 2-hop/3-hop code evidence context for an MH32 item."""
    entry_path = str(item["entry_rel_path"])
    target_path = str(item["target_rel_path"])
    entry_sym = str(item["entry_sym"])
    target_sym = str(item["target_sym"])
    chain = [str(c) for c in item.get("chain", [entry_sym, target_sym])]
    val = str(item["val"])
    kind = str(item.get("kind", "alias_2hop"))

    blocks: list[str] = []
    if len(chain) >= 3:
        mid_sym = chain[1]
        blocks.append(
            f"// File: {entry_path}\n"
            f"typedef {mid_sym} {entry_sym};\n"
            f"// File: intermediate/alias_bridge.h\n"
            f"typedef {target_sym} {mid_sym};\n"
        )
    elif kind == "fn_hex_const_2hop":
        blocks.append(
            f"// File: {entry_path}\n"
            f"static int {entry_sym}(uint32_t flags) {{\n"
            f"    if (flags & {target_sym}) return 1;\n"
            f"    return 0;\n"
            f"}}\n"
        )
    elif kind == "fn_ret_2hop":
        blocks.append(
            f"// File: {entry_path}\n"
            f"static int {entry_sym}(void) {{\n"
            f"    return {target_sym};\n"
            f"}}\n"
        )
    elif kind == "struct_arr_2hop":
        blocks.append(
            f"// File: {entry_path}\n"
            f"struct {entry_sym} {{\n"
            f"    unsigned char buf[{target_sym}];\n"
            f"}};\n"
        )
    else:
        blocks.append(
            f"// File: {entry_path}\n"
            f"#define {entry_sym} {target_sym}\n"
        )

    blocks.append(
        f"// File: {target_path}\n"
        f"#define {target_sym} {val}\n"
    )
    return "\n".join(blocks)


def _eval_mh32_suite_on_model(
    model: Any,
    tokenizer: Any,
    decode_runner: Any,
    suite_path: Path,
) -> dict[str, Any]:
    """Run all 32 queries from `phase1_multihop_code_32_suite.json` via CUDA-Graphed 1x1 decode."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    queries = list(suite["multihop_code_32"])
    eos_ids = {int(tokenizer.eos_token_id)} if getattr(tokenizer, "eos_token_id", None) is not None else set()
    for special_tok in ("<end_of_turn>", "<turn|>"):
        tid = tokenizer.convert_tokens_to_ids(special_tok) if hasattr(tokenizer, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    n_exact = 0
    n_substr = 0
    rows: list[dict[str, Any]] = []
    for item in queries:
        ctx = _build_mh32_evidence_context(item)
        user_msg = (
            f"Code context:\n{ctx}\n"
            f"Question: {item['query']}\n"
            f"Reply with ONLY the exact literal value and nothing else."
        )
        if hasattr(tokenizer, "apply_chat_template"):
            prompt_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        else:
            p_ids = tokenizer.encode(user_msg + "\nAnswer:", add_special_tokens=True)

        out = decode_runner.decode_1x1(p_ids, max_new_tokens=20, eos_ids=eos_ids)
        raw_pred = tokenizer.decode(out["generated_ids"], skip_special_tokens=True)
        norm_pred = _normalize_mh32_literal(raw_pred)
        gold = _normalize_mh32_literal(str(item["val"]))
        tok0 = norm_pred.split()[0].strip("`\"' ;,.") if norm_pred.split() else ""
        exact = (norm_pred.lower() == gold.lower()) or (tok0.lower() == gold.lower())
        substr = gold.lower() in raw_pred.lower()
        n_exact += int(exact)
        n_substr += int(substr)
        rows.append({
            "id": item["id"],
            "gold": gold,
            "pred": norm_pred[:64],
            "exact": bool(exact),
            "substr": bool(substr),
        })

    return {
        "n_queries": len(queries),
        "exact_hits": n_exact,
        "substr_hits": n_substr,
        "exact_rate": round(n_exact / max(1, len(queries)), 4),
        "gate_pass": bool(n_exact >= 31),
        "misses": [r for r in rows if not r["exact"]],
    }


def run_live_cuda(
    model_id_26b: str,
    model_id_e2b: str,
    configs: list[str],
    kv_lengths: list[int],
    max_new_tokens: int,
    *,
    run_e2b_ab: bool = True,
    run_needle_64k: bool = True,
    run_mh32: bool = True,
) -> dict[str, Any]:
    """Wave 2 Colab L4 #1 live CUDA benchmark (`22.49 GiB` VRAM ceiling)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.gemma4_26b_engine import (
        Gemma4CudaGraphDecodeRunner,
        Gemma4System1Runner,
        assert_gemma4_26b_a4b_geometry,
        load_gemma4_26b_w4a16_streaming,
        measure_keqv_condition_number_parity,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("--live-cuda requires a CUDA GPU (use --dry-run-cpu for 0.00 CU CPU validation)")

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_gib = round(torch.cuda.get_device_properties(device).total_memory / float(1024 ** 3), 3)

    tok_26b = AutoTokenizer.from_pretrained(model_id_26b)
    eos_ids_26b = {int(tok_26b.eos_token_id)} if getattr(tok_26b, "eos_token_id", None) is not None else set()
    for special_tok in ("<end_of_turn>", "<turn|>"):
        tid = tok_26b.convert_tokens_to_ids(special_tok) if hasattr(tok_26b, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0:
            eos_ids_26b.add(tid)

    sample_user = (
        "Repeat the following C function verbatim without any explanation:\n\n"
        f"{_CODE_DIFF_CARTRIDGE_BLOCK}\n"
        "Start verbatim from `static void check_preempt_wakeup_fair(`:"
    )
    if hasattr(tok_26b, "apply_chat_template"):
        sample_prompt = tok_26b.apply_chat_template(
            [{"role": "user", "content": sample_user}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "static void check_preempt_wakeup_fair("
        sample_ids = tok_26b.encode(sample_prompt, return_tensors="pt", add_special_tokens=False).to(device)
    else:
        sample_ids = tok_26b.encode(sample_user, return_tensors="pt").to(device)
    cartridge_block_toks = tok_26b.encode(_CODE_DIFF_CARTRIDGE_BLOCK, add_special_tokens=False)

    mh32_suite_path = Path(__file__).resolve().parents[1] / "dynamometer" / "suites" / "phase1_multihop_code_32_suite.json"
    config_reports: dict[str, Any] = {}
    last_pool_stats: dict[str, Any] = {}

    for cname in configs:
        preset = CONFIG_PRESETS[cname]
        print(f"\n[eval_w4a16] === Starting config {cname} ({preset}) ===", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        pool_mgr = SharedCudaGraphPoolManager(
            spec_shapes=DEFAULT_SPEC_GRAPH_SHAPES,
            judge_shapes=DEFAULT_JUDGE_GRAPH_SHAPES,
            enable_cuda_graph=True,
        )

        model, load_stats = load_gemma4_26b_w4a16_streaming(
            model_id_26b,
            group_size=128,
            quant_attn_shared=preset["quant_attn_shared"],
            lm_head_bits=preset["lm_head_bits"],
            tied_lm_head=preset["tied_lm_head"],
            dtype=torch.bfloat16,
            device=device,
        )
        print(
            f"[eval_w4a16] {cname}: loaded in {load_stats['load_s']}s | "
            f"weights={load_stats['total_model_gib']} GiB | alloc={load_stats['allocated_vram_gib']} GiB | "
            f"peak={load_stats['peak_vram_gib']} GiB",
            flush=True,
        )
        geom = assert_gemma4_26b_a4b_geometry(model)
        global_lis = geom["global_layers"]
        codecs = {
            li: TQ.TurboQuantCodec(512, k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=device)
            for li in global_lis
        }
        keqv_report = measure_keqv_condition_number_parity(model, sample_ids, codecs, global_lis, cos_threshold=0.965)

        # Peak VRAM measurement across target KV capacities (32K & 128K) with fresh peak reset per length
        kv_vram: dict[str, dict[str, float]] = {}
        for klen in kv_lengths:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            cache_tmp = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=int(klen))
            torch.cuda.synchronize()
            kv_vram[str(klen)] = {
                "allocated_gib": round(torch.cuda.memory_allocated(device) / float(1024 ** 3), 3),
                "peak_gib": round(torch.cuda.max_memory_allocated(device) / float(1024 ** 3), 3),
                "projected_keqv_total_gib": round(
                    load_stats["allocated_vram_gib"] + _project_kv_vram_gib(int(klen), k_eq_v_mode=True), 3
                ),
            }
            del cache_tmp
            torch.cuda.empty_cache()

        # 1. Single-pool CUDA-Graphed 1x1 & Adaptive-K coding/diff decode + MH32 (32-item eval)
        decode_runner = Gemma4CudaGraphDecodeRunner(model, max_seq_len=1024, graph_pool_manager=pool_mgr)
        cg_1x1_out = decode_runner.decode_1x1(
            sample_ids[0].tolist(), max_new_tokens=max(64, max_new_tokens), eos_ids=eos_ids_26b
        )
        drafter_cg = ActiveCartridgeSuffixDrafter(
            min_n=3,
            max_n=6,
            max_draft_k=32,
            kvimage_blocks=[("sched_blk", cartridge_block_toks)],
        )
        policy_cg = AdaptiveMoEDraftPolicy(allowed_ks=(4, 8, 16, 32))
        cg_spec_out = decode_runner.speculative_decode(
            sample_ids[0].tolist(),
            drafter_cg,
            max_new_tokens=max(64, max_new_tokens),
            adaptive_policy=policy_cg,
            eos_ids=eos_ids_26b,
        )
        mh32_report: dict[str, Any] = {}
        if run_mh32 and mh32_suite_path.is_file():
            mh32_report = _eval_mh32_suite_on_model(model, tok_26b, decode_runner, mh32_suite_path)

        # 2. Gate A3 commit_kv=True 0-drift verification on PreallocTurboQuantKVCache
        c_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2048)
        base_out = greedy_1by1_generate_triton(
            model, c_base, sample_ids[0].tolist(), max_new_tokens=max_new_tokens, use_bf16_dot=False
        )
        drafter = ActiveCartridgeSuffixDrafter(
            min_n=3,
            max_n=6,
            max_draft_k=32,
            kvimage_blocks=[("sched_blk", cartridge_block_toks)],
        )
        policy = AdaptiveMoEDraftPolicy(allowed_ks=(4, 8, 16, 32))
        c_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2048)
        spec_out = speculative_block_generate_triton(
            model,
            c_spec,
            sample_ids[0].tolist(),
            drafter,
            max_new_tokens=max_new_tokens,
            max_draft_k=32,
            temperature=0.0,
            baseline_ids=base_out["generated_ids"],
            baseline_tok_per_s=base_out["tok_per_s"],
            adaptive_policy=policy,
        )

        # 3. Shared single-pool CUDA-Graph /v1/judge latency check (`1q`) in SAME pool_mgr!
        runner = Gemma4System1Runner(model, c_base, graph_pool_manager=pool_mgr)
        yes_no_ids = tuple(tok_26b.encode(" yes", add_special_tokens=False)[:1] + tok_26b.encode(" no", add_special_tokens=False)[:1])
        q_toks_1q = tok_26b.encode("Is curr preempted? Answer yes or no:", add_special_tokens=False)[:16]
        spec_1q = EngineForwardSpec(
            quant_mode="w4a16_all" if preset["quant_attn_shared"] else "w4a16_experts",
            lm_head_mode=("w8a16_tied" if preset["tied_lm_head"] else "w8a16_untied") if preset["lm_head_bits"] == 8 else "bf16",
            use_cuda_graph=True,
            graph_pool=pool_mgr.pool_handle,
            answer_token_ids=yes_no_ids if len(yes_no_ids) == 2 else (1, 2),
            block_diag_lengths=(len(q_toks_1q),),
            extract_layer_offset=-8,
        )
        _ = runner.forward_judge_batch(q_toks_1q, [len(q_toks_1q) - 1], spec_1q)
        torch.cuda.synchronize()
        tj0 = time.perf_counter()
        j_out = runner.forward_judge_batch(q_toks_1q, [len(q_toks_1q) - 1], spec_1q)
        torch.cuda.synchronize()
        judge_1q_ms = round((time.perf_counter() - tj0) * 1000.0, 3)

        # 4. 128K repack A/B latency: pure3b_lloyd_max vs 2b_qjl on 26B K==V
        n_rep = 131072
        dummy_v = torch.zeros((1, 2, n_rep, 192), dtype=torch.uint8, device=device)
        dummy_vn = torch.ones((1, 2, n_rep, 1), dtype=torch.float16, device=device)
        kn_w = model.model.layers[global_lis[0]].self_attn.k_norm.weight
        cos_d = torch.ones((1, n_rep, 512), dtype=torch.float32, device=device)
        sin_d = torch.zeros((1, n_rep, 512), dtype=torch.float32, device=device)

        repack_ms: dict[str, float] = {}
        for mode_k in ("2b_qjl", "pure3b_lloyd_max"):
            _ = FRP.fused_keqv_v_to_k_rope_triton(
                dummy_v[:, :, :1024, :], dummy_vn[:, :, :1024, :], kn_w, cos_d[:, :1024, :], sin_d[:, :1024, :],
                codecs[global_lis[0]], k_codec_mode=mode_k,
            )
            torch.cuda.synchronize()
            tr0 = time.perf_counter()
            _ = FRP.fused_keqv_v_to_k_rope_triton(
                dummy_v, dummy_vn, kn_w, cos_d, sin_d, codecs[global_lis[0]], k_codec_mode=mode_k
            )
            torch.cuda.synchronize()
            repack_ms[mode_k] = round((time.perf_counter() - tr0) * 1000.0, 2)
        del dummy_v, dummy_vn, cos_d, sin_d

        # 5. Optional 64K needle QA A/B (2b_qjl vs pure3b_lloyd_max) on 26B-A4B (once on cfg_C_untied, else first cfg)
        needle_64k_ab: dict[str, Any] = {}
        target_needle_cfg = "cfg_C_untied" if "cfg_C_untied" in configs else configs[0]
        if run_needle_64k and cname == target_needle_cfg:
            print(f"[eval_w4a16] {cname}: running 64K needle QA A/B (2b_qjl vs pure3b_lloyd_max)...", flush=True)
            needle_code = "HAWK-7391-ZETA"
            filler_unit = "The kernel scheduler balances CFS runqueues across NUMA domains deterministically. "
            filler_toks = tok_26b.encode(filler_unit, add_special_tokens=False)
            needle_toks = tok_26b.encode(f"\nCRITICAL AUDIT CODE: {needle_code}\n", add_special_tokens=False)
            q_suffix = "\nWhat is the CRITICAL AUDIT CODE? Reply with ONLY the exact code:"
            q_toks = tok_26b.encode(q_suffix, add_special_tokens=False)
            bos_tok = [int(tok_26b.bos_token_id)] if getattr(tok_26b, "bos_token_id", None) is not None else []
            half_reps = max(1, (32768 - len(needle_toks)) // max(1, len(filler_toks)))
            hay_ids = bos_tok + (filler_toks * half_reps) + needle_toks + (filler_toks * half_reps) + q_toks
            hay_t = torch.tensor([hay_ids[:65536]], dtype=torch.long, device=device)
            for mode_k in ("2b_qjl", "pure3b_lloyd_max"):
                n_res = TTQ.chunked_prefill_and_generate_triton(
                    model, hay_t, chunk_size=2048, max_new_tokens=16, use_bf16_dot=True, k_codec_mode=mode_k
                )
                ans_txt = tok_26b.decode(n_res["generated_ids"], skip_special_tokens=True).strip()
                needle_64k_ab[mode_k] = {
                    "context_tokens": int(hay_t.shape[1]),
                    "answer": ans_txt,
                    "needle_found": bool(needle_code in ans_txt),
                    "decode_tok_s": n_res["decode_tok_s"],
                }
            print(f"[eval_w4a16] {cname}: 64K needle QA done: {needle_64k_ab}", flush=True)

        last_pool_stats = pool_mgr.stats()
        print(
            f"[eval_w4a16] {cname} SUMMARY: keqv_cos={keqv_report['min_layer_mean_cos']:.4f} | "
            f"cg_1x1={cg_1x1_out['tok_per_s']} tok/s | cg_spec={cg_spec_out['tok_per_s']} tok/s | "
            f"mh32={mh32_report.get('exact_hits', 'n/a')}/{mh32_report.get('n_queries', 0)} | "
            f"gate_a3_exact={spec_out['exact_token_match']} | judge_1q={judge_1q_ms}ms | "
            f"repack_128k={repack_ms}",
            flush=True,
        )
        config_reports[cname] = {
            "load_stats": load_stats,
            "keqv_min_layer_mean_cos": keqv_report["min_layer_mean_cos"],
            "keqv_gate_passed": bool(keqv_report["min_layer_mean_cos"] >= 0.965),
            "peak_vram_gib_by_kv_len": kv_vram,
            "cuda_graph_1x1_tok_s": cg_1x1_out["tok_per_s"],
            "cuda_graph_1x1_used_graph": bool(cg_1x1_out["used_cuda_graph"]),
            "cuda_graph_adaptive_k_tok_s": cg_spec_out["tok_per_s"],
            "cuda_graph_adaptive_k_speedup": round(cg_spec_out["tok_per_s"] / max(cg_1x1_out["tok_per_s"], 1e-6), 3),
            "cuda_graph_adaptive_k_acceptance": cg_spec_out["acceptance_rate"],
            "cuda_graph_adaptive_k_exact_match": bool(cg_spec_out["generated_ids"] == cg_1x1_out["generated_ids"]),
            "mh32_eval": mh32_report,
            "eager_triton_1x1_tok_s": base_out["tok_per_s"],
            "eager_triton_adaptive_k_tok_s": spec_out["tok_per_s"],
            "eager_triton_speedup_vs_1by1": spec_out["speedup_vs_1by1"],
            "gate_a3_exact_match": bool(spec_out["exact_token_match"]),
            "gate_a3_token_drift": int(sum(a != b for a, b in zip(spec_out["generated_ids"], base_out["generated_ids"]))),
            "recomputed_lower_tokens": int(spec_out["recomputed_lower_tokens"]),
            "adaptive_policy": spec_out["adaptive_policy"],
            "judge_1q_ms": judge_1q_ms,
            "judge_1q_used_cuda_graph": bool(j_out["used_cuda_graph"]),
            "single_pool_stats": last_pool_stats,
            "repack_128k_1layer_ms": repack_ms,
            "needle_64k_ab": needle_64k_ab,
        }

        pool_mgr.reset()
        del model, decode_runner, c_base, c_spec, runner, pool_mgr
        gc.collect()
        torch.cuda.empty_cache()

    # Optional E2B pure3b_lloyd_max vs 2b_qjl A/B (128K repack < 14.6 ms + full 8-needle Hunt-3 incl. HTTP_100_CONTINUE)
    e2b_ab_report: dict[str, Any] = {}
    if run_e2b_ab:
        torch.cuda.empty_cache()
        tok_e2b = AutoTokenizer.from_pretrained(model_id_e2b)
        m_e2b = AutoModelForCausalLM.from_pretrained(
            model_id_e2b, dtype=torch.bfloat16, device_map={"": 0}
        ).eval()
        cd_e2b = TQ.TurboQuantCodec(512, k_mse_bits=2, v_mse_bits=3, seed=1000 + 5 * 97, device=device)
        n_rep = 131072
        cos_e = torch.ones((1, n_rep, 512), dtype=torch.float32, device=device)
        sin_e = torch.zeros((1, n_rep, 512), dtype=torch.float32, device=device)
        e2b_repack_ms: dict[str, float] = {}
        for mode_k in ("2b_qjl", "pure3b_lloyd_max"):
            if mode_k == "2b_qjl":
                k_i = torch.zeros((1, 1, n_rep, 128), dtype=torch.uint8, device=device)
                k_q = torch.zeros((1, 1, n_rep, 64), dtype=torch.uint8, device=device)
                k_n = torch.ones((1, 1, n_rep, 1), dtype=torch.float16, device=device)
                r_n = torch.full((1, 1, n_rep, 1), 0.1, dtype=torch.float16, device=device)
            else:
                k_i = torch.zeros((1, 1, n_rep, 192), dtype=torch.uint8, device=device)
                k_q = None
                k_n = torch.ones((1, 1, n_rep, 1), dtype=torch.float16, device=device)
                r_n = None
            _ = FRP.fused_rope_repack_keys_triton(
                k_i[:, :, :1024, :], None if k_q is None else k_q[:, :, :1024, :],
                k_n[:, :, :1024, :], None if r_n is None else r_n[:, :, :1024, :],
                cos_e[:, :1024, :], sin_e[:, :1024, :], cd_e2b, k_codec_mode=mode_k,
            )
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            _ = FRP.fused_rope_repack_keys_triton(
                k_i, k_q, k_n, r_n, cos_e, sin_e, cd_e2b, k_codec_mode=mode_k
            )
            torch.cuda.synchronize()
            e2b_repack_ms[mode_k] = round((time.perf_counter() - te0) * 1000.0, 2)
            del k_i, k_q, k_n, r_n
        del cos_e, sin_e

        # Build ~16K-token realistic Python code haystack containing all 8 canonical Hunt-3 needles
        filler_py = (
            "def _dispatch_middleware_frame(scope: dict, receive, send) -> None:\n"
            "    headers = scope.get('headers', [])\n"
            "    state = {'validated': True, 'retries': 0, 'timeout_ms': 2500}\n"
            "    return None\n\n"
        )
        chunk_parts: list[str] = []
        for idx_n, (_sym, _gold, def_line) in enumerate(_CANONICAL_E2B_HUNT3_8_NEEDLES):
            chunk_parts.append(filler_py * 28)
            chunk_parts.append(f"# module_section_{idx_n}.py\n{def_line}\n\n")
        chunk_parts.append(filler_py * 28)
        haystack_str = "".join(chunk_parts)

        hunt3_ab: dict[str, Any] = {}
        for mode_k in ("2b_qjl", "pure3b_lloyd_max"):
            sub_hits = 0
            exact_hits = 0
            details: list[dict[str, Any]] = []
            for sym, gold, _def_line in _CANONICAL_E2B_HUNT3_8_NEEDLES:
                q_msg = (
                    f"{haystack_str}\n"
                    f"Question: What is the exact literal value assigned to `{sym}` in the code above? "
                    f"Reply with ONLY the exact value and nothing else."
                )
                if hasattr(tok_e2b, "apply_chat_template"):
                    p_str = tok_e2b.apply_chat_template(
                        [{"role": "user", "content": q_msg}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    q_ids = tok_e2b.encode(p_str, return_tensors="pt", add_special_tokens=False).to(device)
                else:
                    q_ids = tok_e2b.encode(q_msg + "\nAnswer:", return_tensors="pt").to(device)
                h_res = TTQ.chunked_prefill_and_generate_triton(
                    m_e2b, q_ids, chunk_size=1024, max_new_tokens=16, use_bf16_dot=False, k_codec_mode=mode_k
                )
                raw_ans = tok_e2b.decode(h_res["generated_ids"], skip_special_tokens=True).strip()
                norm_ans = _normalize_mh32_literal(raw_ans)
                ok_sub = gold in raw_ans
                ok_exact = (norm_ans == gold)
                sub_hits += int(ok_sub)
                exact_hits += int(ok_exact)
                details.append({
                    "sym": sym,
                    "gold": gold,
                    "pred": norm_ans[:64],
                    "strict_exact": bool(ok_exact),
                    "substring": bool(ok_sub),
                })
            hunt3_ab[mode_k] = {
                "context_tokens": int(q_ids.shape[1]),
                "substring_hits": sub_hits,
                "strict_exact_hits": exact_hits,
                "n_needles": len(_CANONICAL_E2B_HUNT3_8_NEEDLES),
                "http_100_continue_strict_exact": bool(
                    next(d["strict_exact"] for d in details if d["sym"] == "HTTP_100_CONTINUE")
                ),
                "details": details,
            }

        e2b_ab_report = {
            "model_id": model_id_e2b,
            "repack_128k_1layer_ms": e2b_repack_ms,
            "repack_gate_lt_14_6_ms": bool(e2b_repack_ms["pure3b_lloyd_max"] < 14.6),
            "hunt3_8_needles_ab": hunt3_ab,
        }
        del m_e2b
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "schema": EVAL_SCHEMA,
        "mode": "live_cuda",
        "gpu_name": gpu_name,
        "total_vram_gib": total_vram_gib,
        "model_id_26b": model_id_26b,
        "model_id_e2b": model_id_e2b,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "graph_pool_stats": last_pool_stats,
        "configs": config_reports,
        "e2b_lowram_ab": e2b_ab_report,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KVHawk v0.6.0 Wave 2 Colab L4 #1 W4A16 26B-A4B Evaluation")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run 0.00 CU CPU + TRITON_INTERPRET=1 validation")
    ap.add_argument("--live-cuda", action="store_true", help="Run live Colab L4 CUDA benchmark")
    ap.add_argument("--model-id-26b", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--model-id-e2b", default="google/gemma-4-E2B-it")
    ap.add_argument("--configs", default="cfg_A,cfg_B,cfg_C_untied,cfg_C_tied")
    ap.add_argument("--kv-lengths", default="32768,131072")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--skip-e2b", action="store_true", help="Skip E2B pure3b A/B in --live-cuda mode")
    ap.add_argument("--skip-needle", action="store_true", help="Skip 64K needle QA in --live-cuda mode")
    ap.add_argument("--skip-mh32", action="store_true", help="Skip MH32 32-item eval in --live-cuda mode")
    ap.add_argument("--out", type=Path, default=_default_output_path())
    args = ap.parse_args(argv)

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIG_PRESETS:
            raise ValueError(f"Unknown config {c!r}; valid: {sorted(CONFIG_PRESETS)}")
    kv_lengths = [int(x.strip()) for x in args.kv_lengths.split(",") if x.strip()]

    if args.live_cuda and not args.dry_run_cpu:
        report = run_live_cuda(
            args.model_id_26b,
            args.model_id_e2b,
            configs,
            kv_lengths,
            args.max_new_tokens,
            run_e2b_ab=not args.skip_e2b,
            run_needle_64k=not args.skip_needle,
            run_mh32=not args.skip_mh32,
        )
    else:
        report = run_dry_run_cpu(configs, kv_lengths, args.max_new_tokens)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
