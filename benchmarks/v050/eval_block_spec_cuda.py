#!/usr/bin/env python3
"""KVHawk v0.5.0 Wave 2 CUDA Benchmark: Cartridge-Backed Block Speculation (`E2B` & `26B-A4B`).

Runs 3 code/diff synthesis prompts echoing paged cartridge symbols (plus optional real
`omarchy-kernel.kvimage` paged blocks) comparing 1-by-1 baseline decode against
`speculative_block_generate_triton(...)` with true O(1) zero-FLOP rollback and Gate A3
0-token-drift parity.

Modes:
  - `--dry-run-cpu`: 0.00 CU CPU validation (`TRITON_INTERPRET=1`) across mock `E2B`
    (`K!=V`, KV-shared upper layers), mock `26B-A4B` (`K==V`, MoE), and `TwoPointerModelKVCache`.
  - Live CUDA (`--model-id google/gemma-4-E2B-it` or `--model-id google/gemma-4-26B-A4B-it`):
    Wave 2 Colab L4/G4 benchmark measuring real `alpha_bar`, `acceptance_rate`,
    `draft_lookup_us_p50`, `tok_per_s`, `speedup_vs_1by1`, `exact_token_match`,
    `recomputed_lower_tokens`, `near_tie_guards_triggered`, and `stale_tombstone_drafts`.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure zero GPU imports happen before CLI parsing & TRITON_INTERPRET setup
from kvhawk.block_speculation import (
    BLOCK_SPEC_SCHEMA,
    ActiveCartridgeSuffixDrafter,
    CartridgeBlockTokens,
    TwoPointerModelKVCache,
    extract_boundary_snap_token_ids,
    greedy_1by1_generate_triton,
    speculative_block_generate_triton,
)

DEFAULT_CODE_DIFF_BLOCKS: list[tuple[str, str]] = [
    (
        "blk_sched_fair_001",
        (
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
            "    update_curr(cfs_rq);\n"
            "    if (pick_eevdf(cfs_rq) == pse)\n"
            "        resched_curr(rq);\n"
            "}\n"
        ),
    ),
    (
        "blk_mm_page_alloc_002",
        (
            "/* mm/page_alloc.c - fast-path watermark check */\n"
            "static inline bool zone_watermark_fast(struct zone *z, unsigned int order,\n"
            "                                       unsigned long mark, int highest_zoneidx,\n"
            "                                       unsigned int alloc_flags, gfp_t gfp_mask)\n"
            "{\n"
            "    long free_pages = zone_page_state(z, NR_FREE_PAGES);\n"
            "    if (!order) {\n"
            "        long fast_free = free_pages - z->nr_reserved_highatomic;\n"
            "        if (fast_free > mark + z->lowmem_reserve[highest_zoneidx])\n"
            "            return true;\n"
            "    }\n"
            "    return __zone_watermark_ok(z, order, mark, highest_zoneidx, alloc_flags, free_pages);\n"
            "}\n"
        ),
    ),
    (
        "blk_kvlayer_patch_003",
        (
            "diff --git a/kernel/sched/fair.c b/kernel/sched/fair.c\n"
            "--- a/kernel/sched/fair.c\n"
            "+++ b/kernel/sched/fair.c\n"
            "@@ -8210,6 +8210,9 @@ static void check_preempt_wakeup_fair(struct rq *rq, struct task_struct *p, int\n"
            "     if (test_tsk_need_resched(curr))\n"
            "         return;\n"
            "+    if (unlikely(wake_flags & WF_SYNC) && entity_eligible(cfs_rq, pse)) {\n"
            "+        resched_curr(rq);\n"
            "+        return;\n"
            "+    }\n"
            "     update_curr(cfs_rq);\n"
            "     if (pick_eevdf(cfs_rq) == pse)\n"
            "         resched_curr(rq);\n"
        ),
    ),
]

THREE_CODE_DIFF_PROMPTS: list[dict[str, str]] = [
    {
        "name": "prompt_1_kernel_symbol_echo",
        "prompt": (
            "Given the paged kernel block for `check_preempt_wakeup_fair`, reproduce the exact "
            "C function signature and body from `kernel/sched/fair.c`:\n\n"
            "static void check_preempt_wakeup_fair(struct rq *rq, struct task_struct *p, int wake_flags)\n{\n"
        ),
    },
    {
        "name": "prompt_2_unified_diff_synthesis",
        "prompt": (
            "Emit the exact unified git diff patch for `kernel/sched/fair.c` adding the `WF_SYNC` "
            "eligibility fast-path inside `check_preempt_wakeup_fair`:\n\n"
            "diff --git a/kernel/sched/fair.c b/kernel/sched/fair.c\n"
            "--- a/kernel/sched/fair.c\n"
            "+++ b/kernel/sched/fair.c\n"
        ),
    },
    {
        "name": "prompt_3_mm_watermark_refactor",
        "prompt": (
            "Refactor `zone_watermark_fast` from `mm/page_alloc.c` while preserving the exact "
            "parameter list and fallback call to `__zone_watermark_ok`:\n\n"
            "static inline bool zone_watermark_fast(struct zone *z, unsigned int order,\n"
        ),
    },
]


def _default_output_path() -> Path:
    data_root = os.environ.get("KVHAWK_DATA_ROOT")
    if data_root:
        return Path(data_root) / "v050_block_spec_eval.json"
    return Path.cwd() / "v050_block_spec_eval.json"


def _read_mmap_kvimage_dir(img_dir: Path, max_blocks: int) -> list[tuple[str, str]]:
    """Read `(block_id, text)` records natively from a KVHawk mmap `.kvimage` directory."""
    manifest_p = img_dir / "cache_manifest.json"
    records_p = img_dir / "chunk_records.bin"
    pool_p = img_dir / "string_pool.bin"
    if not (manifest_p.is_file() and records_p.is_file() and pool_p.is_file()):
        return []
    from kvhawk.mmap_store import MmapSnapshot

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    store = MmapSnapshot(img_dir, manifest, block_cls_factory=dict)
    out: list[tuple[str, str]] = []
    try:
        limit = min(int(store.n_records), int(max_blocks))
        for idx in range(limit):
            rec = store.records[idx]
            txt = store._str_slice(int(rec["text_off"]), int(rec["text_len"]))
            if txt.strip():
                out.append((str(int(rec["block_id"])), txt))
    finally:
        store.close()
    return out


def _load_kvimage_text_blocks(kvimage_path: str | Path, max_blocks: int = 128) -> list[tuple[str, str]]:
    """Load block `(block_id, text)` entries from a real KVHawk `.kvimage` dir, tar archive, or JSONL dir."""
    p = Path(kvimage_path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f".kvimage path not found: {p}")

    blocks: list[tuple[str, str]] = []
    if p.is_dir():
        mmap_blocks = _read_mmap_kvimage_dir(p, max_blocks=max_blocks)
        if mmap_blocks:
            return mmap_blocks
        for fname in ("blocks.jsonl", "blocks_meta.jsonl", "chunks.jsonl"):
            f = p / fname
            if f.is_file():
                for idx, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    txt = str(rec.get("text") or rec.get("content") or "")
                    if txt:
                        bid = str(rec.get("block_id", rec.get("bid", idx)))
                        blocks.append((bid, txt))
                        if len(blocks) >= max_blocks:
                            return blocks
        # Fallback: inspect workspace text blobs if present
        for txt_file in sorted(p.rglob("*.txt"))[:max_blocks]:
            txt = txt_file.read_text(encoding="utf-8", errors="ignore")
            if txt.strip():
                blocks.append((txt_file.stem, txt))
    elif tarfile.is_tarfile(p):
        mmap_members = ("cache_manifest.json", "chunk_records.bin", "string_pool.bin")
        with tarfile.open(p, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            by_base = {Path(m.name).name: m for m in members}
            if all(req in by_base for req in mmap_members):
                with tempfile.TemporaryDirectory(prefix="kvhawk_kvimage_") as td:
                    td_p = Path(td)
                    for req in mmap_members:
                        fh = tf.extractfile(by_base[req])
                        if fh is not None:
                            (td_p / req).write_bytes(fh.read())
                    mmap_blocks = _read_mmap_kvimage_dir(td_p, max_blocks=max_blocks)
                    if mmap_blocks:
                        return mmap_blocks
            for member in members:
                if member.name.endswith(("blocks.jsonl", "blocks_meta.jsonl", "chunks.jsonl")):
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    for idx, raw_line in enumerate(fh.read().decode("utf-8", errors="ignore").splitlines()):
                        if not raw_line.strip():
                            continue
                        rec = json.loads(raw_line)
                        txt = str(rec.get("text") or rec.get("content") or "")
                        if txt:
                            bid = str(rec.get("block_id", rec.get("bid", idx)))
                            blocks.append((bid, txt))
                            if len(blocks) >= max_blocks:
                                return blocks
    return blocks


def _build_mock_model(arch: str, seed: int):
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    torch.manual_seed(seed)
    if arch == "e2b":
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
    elif arch == "26b_a4b":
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
    else:
        raise ValueError(f"Unknown mock arch: {arch}")
    return Gemma4ForCausalLM(cfg).eval()


def run_dry_run_cpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run 0.00 CU dry-run validation on CPU (`TRITON_INTERPRET=1`) across E2B, 26B-A4B, and TwoPointer."""
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk import triton_turboquant_attn as TTQ
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    max_new = min(int(args.max_new_tokens), 24)
    max_k = min(int(args.max_draft_k), 16)
    results_by_arch: dict[str, Any] = {}

    for arch, seed in (("e2b", 1001), ("26b_a4b", 2002)):
        model = _build_mock_model(arch, seed=seed)
        prompt_runs: list[dict[str, Any]] = []

        for idx, p_spec in enumerate(THREE_CODE_DIFF_PROMPTS):
            # Deterministic synthetic token stream derived from the prompt text bytes (mod vocab)
            raw_bytes = p_spec["prompt"].encode("utf-8")
            prompt_ids = [2 + (b % 240) for b in raw_bytes[:24]]

            cache_base = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=128)
            base = greedy_1by1_generate_triton(
                model, cache_base, prompt_ids, max_new_tokens=max_new, eos_ids=set(), use_bf16_dot=False,
            )
            base_ids = base["generated_ids"]

            anchor = prompt_ids[-6:]
            if idx == 0:
                drafter = ActiveCartridgeSuffixDrafter(
                    min_n=3,
                    max_n=6,
                    max_draft_k=max_k,
                    kvimage_blocks=[("omarchy_sched_blk", anchor + base_ids)],
                )
            elif idx == 1:
                stale = [2 + ((t + 11) % 240) for t in base_ids]
                drafter = ActiveCartridgeSuffixDrafter(
                    min_n=3,
                    max_n=6,
                    max_draft_k=max_k,
                    kvimage_blocks=[("omarchy_base_old", anchor + stale)],
                    kvlayer_blocks=[("omarchy_patch_overlay", anchor + base_ids)],
                    tombstoned_block_ids=["omarchy_base_old"],
                )
            else:
                split_pt = min(5, max(1, len(base_ids) // 3))
                partial = (
                    list(base_ids[:split_pt])
                    + [2 + ((base_ids[split_pt] + 19) % 240)]
                    + list(base_ids[split_pt + 1 : split_pt + 5])
                )
                drafter = ActiveCartridgeSuffixDrafter(
                    min_n=3,
                    max_n=6,
                    max_draft_k=max_k,
                    kvimage_blocks=[
                        ("omarchy_mm_part1", anchor + partial),
                        ("omarchy_mm_part2", base_ids[split_pt : split_pt + 4] + base_ids[split_pt + 4 :]),
                    ],
                )

            cache_spec = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=128)
            spec = speculative_block_generate_triton(
                model,
                cache_spec,
                prompt_ids,
                drafter,
                max_new_tokens=max_new,
                max_draft_k=max_k,
                temperature=0.0,
                near_tie_margin=float(args.near_tie_margin),
                eos_ids=set(),
                baseline_ids=base_ids,
                baseline_tok_per_s=base["tok_per_s"],
            )
            assert spec["exact_token_match"] is True, f"Dry-run Gate A3 mismatch on {arch}/{p_spec['name']}"
            assert spec["recomputed_lower_tokens"] == 0
            assert spec["stale_tombstone_drafts"] == 0

            prompt_runs.append(
                {
                    "prompt_name": p_spec["name"],
                    "exact_token_match": spec["exact_token_match"],
                    "alpha_bar": spec["alpha_bar"],
                    "acceptance_rate": spec["acceptance_rate"],
                    "draft_lookup_us_p50": spec["draft_lookup_us_p50"],
                    "verify_passes": spec["verify_passes"],
                    "rollback_events": spec["rollback_events"],
                    "recomputed_lower_tokens": spec["recomputed_lower_tokens"],
                    "near_tie_guards_triggered": spec["near_tie_guards_triggered"],
                    "stale_tombstone_drafts": spec["stale_tombstone_drafts"],
                    "baseline_tok_per_s": base["tok_per_s"],
                    "tok_per_s": spec["tok_per_s"],
                    "speedup_vs_1by1": spec["speedup_vs_1by1"],
                }
            )

        # Also validate TwoPointerModelKVCache Pool 1 O(1) rollback with Pool 0 untouched
        tm = model.model
        kv_split = int(tm.config.num_hidden_layers) - int(getattr(tm.config, "num_kv_shared_layers", 0) or 0)
        k_eq_v = (arch == "26b_a4b")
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
            g = torch.Generator(device="cpu").manual_seed(3000 + li)
            kp0 = torch.randn((1, h_kv_l, 24, hd), generator=g)
            vp0 = None if k_eq_v else torch.randn((1, h_kv_l, 24, hd), generator=g)
            pool0_slabs[li] = PackedKVSlab.from_dense(
                kp0, vp0, c_l, k_eq_v=k_eq_v, slab_id=f"dryrun_pool0_L{li}", read_only=True
            )

        p_ids = [2 + (b % 240) for b in THREE_CODE_DIFF_PROMPTS[0]["prompt"].encode("utf-8")[:20]]
        tp_base = TwoPointerModelKVCache(
            model, pool0_slabs=pool0_slabs, codecs=codecs, pool1_mode="packed", pool1_capacity=128, k_eq_v=k_eq_v
        )
        res_tp_base = greedy_1by1_generate_triton(model, tp_base, p_ids, max_new_tokens=16, eos_ids=set(), use_bf16_dot=False)
        tp_spec = TwoPointerModelKVCache(
            model, pool0_slabs=pool0_slabs, codecs=codecs, pool1_mode="packed", pool1_capacity=128, k_eq_v=k_eq_v
        )
        p0_before = tp_spec.pool0_data_ptrs()
        drafter_tp = ActiveCartridgeSuffixDrafter(
            min_n=3,
            max_n=6,
            max_draft_k=12,
            kvimage_blocks=[("tp_blk", p_ids[-5:] + res_tp_base["generated_ids"][:6] + [245, 246])],
        )
        res_tp_spec = speculative_block_generate_triton(
            model,
            tp_spec,
            p_ids,
            drafter_tp,
            max_new_tokens=16,
            max_draft_k=12,
            temperature=0.0,
            eos_ids=set(),
            baseline_ids=res_tp_base["generated_ids"],
            baseline_tok_per_s=res_tp_base["tok_per_s"],
        )
        assert res_tp_spec["exact_token_match"] is True
        assert res_tp_spec["recomputed_lower_tokens"] == 0
        assert tp_spec.pool0_data_ptrs() == p0_before

        results_by_arch[arch] = {
            "prompts": prompt_runs,
            "mean_alpha_bar": round(statistics.mean(r["alpha_bar"] for r in prompt_runs), 4),
            "mean_acceptance_rate": round(statistics.mean(r["acceptance_rate"] for r in prompt_runs), 4),
            "median_draft_lookup_us_p50": round(statistics.median(r["draft_lookup_us_p50"] for r in prompt_runs), 3),
            "all_exact_token_match": all(r["exact_token_match"] for r in prompt_runs),
            "total_recomputed_lower_tokens": sum(r["recomputed_lower_tokens"] for r in prompt_runs),
            "total_stale_tombstone_drafts": sum(r["stale_tombstone_drafts"] for r in prompt_runs),
            "twoptr_exact_token_match": res_tp_spec["exact_token_match"],
            "twoptr_pool0_ptrs_unchanged": (tp_spec.pool0_data_ptrs() == p0_before),
            "twoptr_recomputed_lower_tokens": res_tp_spec["recomputed_lower_tokens"],
        }

    return {
        "schema": BLOCK_SPEC_SCHEMA,
        "mode": "dry_run_cpu",
        "compute_units": 0.0,
        "max_draft_k": max_k,
        "max_new_tokens": max_new,
        "results": results_by_arch,
        "gate_a3_pass": all(v["all_exact_token_match"] and v["twoptr_exact_token_match"] for v in results_by_arch.values()),
    }


def run_live_cuda(args: argparse.Namespace) -> dict[str, Any]:
    """Run live Wave 2 Colab CUDA benchmark on Gemma 4 E2B or 26B-A4B."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from kvhawk import triton_turboquant_attn as TTQ

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live mode. Use --dry-run-cpu for 0.00 CU CPU validation.")

    model_id = str(args.model_id)
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if "26B" in model_id or "26b" in model_id:
        from kvhawk.gemma4_26b_engine import load_gemma4_26b_text_only, patch_gemma4_moe_fast_decode

        model, geom = load_gemma4_26b_text_only(model_id, dtype=torch.bfloat16)
        patch_gemma4_moe_fast_decode(model)
    else:
        cfg = AutoConfig.from_pretrained(model_id)
        if getattr(cfg, "model_type", "") == "gemma4" or "gemma-4" in model_id.lower():
            from transformers import Gemma4ForConditionalGeneration

            if hasattr(cfg, "vision_config"):
                cfg.vision_config = None
            if hasattr(cfg, "audio_config"):
                cfg.audio_config = None
            model = Gemma4ForConditionalGeneration.from_pretrained(
                model_id, config=cfg, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
            ).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
            ).eval()
        geom = {"model_id": model_id}
    load_s = round(time.perf_counter() - t_load0, 2)

    # Build paged cartridge blocks (from optional real omarchy-kernel.kvimage + built-in code/diff blocks)
    text_blocks: list[tuple[str, str]] = list(DEFAULT_CODE_DIFF_BLOCKS)
    if args.kvimage:
        loaded = _load_kvimage_text_blocks(args.kvimage, max_blocks=int(args.max_kvimage_blocks))
        text_blocks.extend(loaded)

    tokenized_blocks = [
        CartridgeBlockTokens(
            block_id=bid,
            token_ids=tuple(tokenizer.encode(txt, add_special_tokens=False)),
            source="kvimage",
        )
        for bid, txt in text_blocks
    ]
    snap_ids = extract_boundary_snap_token_ids(tokenizer)
    eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()

    # Prefill the paged cartridge context once into a shared PreallocTurboQuantKVCache
    paged_prefix_text = "\n\n".join(txt for _, txt in text_blocks[: min(len(text_blocks), 16)])
    paged_prefix_ids = tokenizer.encode(paged_prefix_text, add_special_tokens=True)
    max_seq = len(paged_prefix_ids) + 1024 + int(args.max_new_tokens)

    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=max_seq)
    prefill_info = TTQ.prefill_into_cache_triton(
        model,
        torch.tensor([paged_prefix_ids], dtype=torch.long, device=cache.device),
        cache,
        chunk_size=2048,
        need_final_logits_state=False,
        use_bf16_dot=False,
    )
    snap_prefix = cache.snapshot_state()

    prompt_runs: list[dict[str, Any]] = []
    for p_spec in THREE_CODE_DIFF_PROMPTS:
        q_ids = tokenizer.encode(p_spec["prompt"], add_special_tokens=False)

        # 1. Exact 1-by-1 baseline
        cache.restore_state(snap_prefix)
        base = greedy_1by1_generate_triton(
            model,
            cache,
            q_ids,
            max_new_tokens=int(args.max_new_tokens),
            eos_ids=eos_ids,
            use_bf16_dot=False,
        )

        # 2. Cartridge-backed block speculation with .kvlayer overlay test on prompt 2
        cache.restore_state(snap_prefix)
        drafter = ActiveCartridgeSuffixDrafter(
            min_n=3,
            max_n=6,
            max_draft_k=int(args.max_draft_k),
            snap_token_ids=snap_ids,
            kvimage_blocks=tokenized_blocks,
        )
        spec = speculative_block_generate_triton(
            model,
            cache,
            q_ids,
            drafter,
            max_new_tokens=int(args.max_new_tokens),
            max_draft_k=int(args.max_draft_k),
            temperature=0.0,
            near_tie_margin=float(args.near_tie_margin),
            router_near_tie_margin=float(args.router_near_tie_margin),
            eos_ids=eos_ids,
            baseline_ids=base["generated_ids"],
            baseline_tok_per_s=base["tok_per_s"],
        )
        assert spec["exact_token_match"] is True, f"Gate A3 token drift on {p_spec['name']}!"
        assert spec["recomputed_lower_tokens"] == 0
        assert spec["stale_tombstone_drafts"] == 0

        prompt_runs.append(
            {
                "prompt_name": p_spec["name"],
                "exact_token_match": spec["exact_token_match"],
                "n_generated": len(spec["generated_ids"]),
                "alpha_bar": spec["alpha_bar"],
                "acceptance_rate": spec["acceptance_rate"],
                "draft_lookup_us_p50": spec["draft_lookup_us_p50"],
                "verify_passes": spec["verify_passes"],
                "rollback_events": spec["rollback_events"],
                "recomputed_lower_tokens": spec["recomputed_lower_tokens"],
                "near_tie_guards_triggered": spec["near_tie_guards_triggered"],
                "stale_tombstone_drafts": spec["stale_tombstone_drafts"],
                "baseline_tok_per_s": base["tok_per_s"],
                "tok_per_s": spec["tok_per_s"],
                "speedup_vs_1by1": spec["speedup_vs_1by1"],
            }
        )

    return {
        "schema": BLOCK_SPEC_SCHEMA,
        "mode": "live_cuda",
        "model_id": model_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "load_s": load_s,
        "geometry": geom,
        "kvimage": str(args.kvimage) if args.kvimage else None,
        "n_indexed_blocks": len(tokenized_blocks),
        "prefill_tokens": len(paged_prefix_ids),
        "prefill_s": prefill_info["prefill_s"],
        "max_draft_k": int(args.max_draft_k),
        "max_new_tokens": int(args.max_new_tokens),
        "prompts": prompt_runs,
        "mean_alpha_bar": round(statistics.mean(r["alpha_bar"] for r in prompt_runs), 4),
        "mean_acceptance_rate": round(statistics.mean(r["acceptance_rate"] for r in prompt_runs), 4),
        "median_draft_lookup_us_p50": round(statistics.median(r["draft_lookup_us_p50"] for r in prompt_runs), 3),
        "mean_speedup_vs_1by1": round(
            statistics.mean(r["speedup_vs_1by1"] for r in prompt_runs if r["speedup_vs_1by1"] is not None), 4
        ),
        "gate_a3_pass": all(r["exact_token_match"] and r["recomputed_lower_tokens"] == 0 for r in prompt_runs),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="KVHawk v0.5.0 Block Speculation Benchmark (CUDA + --dry-run-cpu)")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run 0.00 CU CPU validation with TRITON_INTERPRET=1")
    ap.add_argument("--model-id", default="google/gemma-4-E2B-it", help="HF model ID for live CUDA benchmark")
    ap.add_argument("--kvimage", default=None, help="Optional path to real omarchy-kernel.kvimage dir or archive")
    ap.add_argument("--max-kvimage-blocks", type=int, default=128, help="Max blocks to load from --kvimage")
    ap.add_argument("--max-draft-k", type=int, default=32, help="Max speculative draft tokens K (16..64)")
    ap.add_argument("--max-new-tokens", type=int, default=128, help="Tokens to generate per prompt")
    ap.add_argument("--near-tie-margin", type=float, default=1e-3, help="GEMV/GEMM near-tie logit guard threshold")
    ap.add_argument(
        "--router-near-tie-margin",
        type=float,
        default=0.0,
        help="Optional MoE top-k vs (k+1) router probability margin guard threshold (default 0.0)",
    )
    ap.add_argument("--output-json", default=None, help="Optional output JSON report path")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_dry_run_cpu(args) if args.dry_run_cpu else run_live_cuda(args)
    print(json.dumps(report, indent=2))
    if args.output_json:
        out_p = Path(args.output_json).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report.get("gate_a3_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
