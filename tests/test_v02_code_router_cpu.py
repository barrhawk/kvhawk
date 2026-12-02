#!/usr/bin/env python3
"""CPU verification tests (`TRITON_INTERPRET=1`) for KVHawk v0.2 code-contrastive Router v4 & NVMe crossover."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import stage25_flat_nvme_kv as S25
import triton_turboquant_attn as TTQ
import worker_v02_code_router_and_nvme_crossover as WV2
from test_stage25_linux_kernel_cpu import _ByteMockTokenizer


class _V02MockTokenizer(_ByteMockTokenizer):
    def __call__(
        self,
        texts: list[str],
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        padding: bool = False,
    ) -> dict:
        out = []
        for t in texts:
            ids = [b + 16 for b in t.encode("utf-8", errors="replace")]
            if truncation and max_length is not None:
                ids = ids[:max_length]
            out.append(ids)
        return {"input_ids": out}


def _build_mock_model() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(
        vocab_size=512,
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
        sliding_window=256,
        max_position_embeddings=1024,
        layer_types=["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"],
        attention_k_eq_v=True,
    )
    return Gemma4ForCausalLM(cfg).eval()


def _make_mini_linux_tree(root: Path):
    shutil.rmtree(root, ignore_errors=True)
    # Train subsystems: drivers, arch, sound (with multiple blocks per file for sibling hard negatives)
    for idx, sub in enumerate(["drivers", "arch", "sound"] * 2):
        fdir = root / sub
        fdir.mkdir(parents=True, exist_ok=True)
        sym = f"TRAIN_DRV_CONST_{idx:02d}_MASK"
        val = f"0x{2000 + idx:04x}"
        fn = f"zx_{sub}_{idx}_routine"
        desc = f"Allocates descriptor ring slot number {idx} with strict hardware fences"
        filler = "\n".join(f"    acc += (unsigned long)({k} + addr);" for k in range(32))
        txt = (
            f"#define {sym} {val}\n\n"
            f"/**\n * {fn}() - {desc}\n */\n"
            f"static inline unsigned long {fn}(unsigned long addr)\n{{\n"
            f"    unsigned long acc = {val};\n"
            f"    /* Handles coherent DMA ring synchronization cleanly across pages. */\n"
            f"{filler}\n    return acc;\n}}\n"
        )
        (fdir / f"mod_{idx:02d}.c").write_text(txt)

    # Disjoint eval subsystems: mm, kernel, security, crypto, block, lib, fs, net
    for idx, sub in enumerate(WV2.EVAL_SUBSYSTEMS):
        fdir = root / sub
        fdir.mkdir(parents=True, exist_ok=True)
        sym_m = f"EVAL_SYS_MACRO_{idx:02d}_FLAG"
        val_m = f"0x{4000 + idx * 19:04x}"
        sym_b = f"EVAL_SYS_BLIND_{idx:02d}_REG"
        val_b = f"0x{6000 + idx * 23:04x}"
        fn = f"qv_{sub}_{idx}_walker"
        desc = f"Rebalances red black interval entries number {idx} during reclaim sweeps"
        txt = (
            f"#define {sym_m} {val_m}\n"
            f"#define {sym_b} {val_b}\n\n"
            f"/**\n * {fn}() - {desc}\n */\n"
            f"static inline int {fn}(unsigned long pfn)\n{{\n"
            f"    return (int)((pfn ^ {val_m}) + ({val_b} & 0xff));\n}}\n"
        )
        (fdir / f"sub_{idx:02d}.c").write_text(txt)


def test_v02_subsystem_disjoint_prep_and_zero_leakage():
    src_root = Path("/tmp/test_v02_mini_linux")
    _make_mini_linux_tree(src_root)
    tok = _ByteMockTokenizer()
    try:
        prep = WV2.prepare_subsystem_disjoint_linux(
            tok,
            max_train_blocks=200,
            max_eval_blocks=200,
            block_size=280,
            max_macro_eval=8,
            max_kdoc_eval=8,
            max_blind_eval=4,
            seed=20261201,
            src_dir_override=src_root,
        )
        assert prep["leakage_checks"]["subsystems_disjoint"]
        assert prep["leakage_checks"]["file_paths_disjoint"]
        assert prep["leakage_checks"]["symbols_disjoint"]
        assert set(prep["eval_subsystems_per_blk"]).isdisjoint(WV2.TRAIN_SUBSYSTEMS)
        assert len(prep["code_pools"]["train_kdoc"]) >= 1
        assert len(prep["code_pools"]["train_macro"]) >= 1
        assert len(prep["unseen_kdoc"]) >= 4 and len(prep["unseen_macro"]) >= 4
        assert any(len(v) >= 2 for v in prep["file_to_blocks"].values()), "Expected multi-block files for sibling hard negatives"

        toks = prep["eval_token_arr"]
        lens = prep["eval_blk_lens"]
        for it in prep["unseen_kdoc"] + prep["unseen_macro"] + prep["unseen_blind"]:
            bid = int(it["gt_block_id"])
            dec = tok.decode(toks[bid, : int(lens[bid])].tolist(), skip_special_tokens=True)
            assert it["answer"] in dec
    finally:
        shutil.rmtree(src_root, ignore_errors=True)


def test_v02_warmstart_train_and_nvme_crossover_cpu():
    src_root = Path("/tmp/test_v02_mini_linux_train")
    work_dir = Path("/tmp/test_v02_cpu_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    _make_mini_linux_tree(src_root)
    tok = _V02MockTokenizer()
    model = _build_mock_model()
    dev = torch.device("cpu")
    nope_mask = H1B.get_global_nope_mask(model)
    tm = model.model

    try:
        prep = WV2.prepare_subsystem_disjoint_linux(
            tok,
            max_train_blocks=100,
            max_eval_blocks=64,
            block_size=280,
            max_macro_eval=6,
            max_kdoc_eval=6,
            max_blind_eval=2,
            seed=20261201,
            src_dir_override=src_root,
        )
        # Save a mock v3 checkpoint matching real schema
        r_init = S2.NativeL14MultiVectorRouter(
            hidden_dim=int(tm.config.hidden_size),
            nope_dim=int(nope_mask.sum().item()),
            mlp_dim=64,
            pool_dim=32,
            embed_dim=16,
            n_doc_slots=4,
            n_query_slots=2,
        )
        q_st, i8_mib = r_init.export_int8_state()
        v3_p = work_dir / "mock_v3.pt"
        torch.save({
            "state_dict_fp32": r_init.state_dict(),
            "state_dict_int8": q_st,
            "int8_mib": i8_mib,
            "config": {
                "hidden_dim": r_init.hidden_dim,
                "nope_dim": r_init.nope_dim,
                "mlp_dim": 64,
                "pool_dim": r_init.pool_dim,
                "embed_dim": r_init.embed_dim,
                "n_doc_slots": r_init.n_doc_slots,
                "n_query_slots": r_init.n_query_slots,
            },
        }, v3_p)

        prose_train = {
            "train_ms": [("what caches pages", "Linux page cache stores file pages", "unrelated network socket buffer")] * 8,
            "train_nq": [("who invented c", "Dennis Ritchie created C at Bell Labs")] * 8,
            "train_squad": [("when was linux released", "Linus Torvalds released Linux in 1991")] * 8,
            "train_sciq": [("what is a page", "A fixed length contiguous block of virtual memory")] * 8,
        }
        router_v4, hist = WV2.train_stage2_v4_code_router(
            model, tok, bos_id=1, nope_mask=nope_mask,
            v3_ckpt_path=v3_p,
            code_pools=prep["code_pools"],
            file_to_blocks=prep["file_to_blocks"],
            prose_train=prose_train,
            device=dev,
            steps=3,
            batch_size=8,
            micro_batch_size=4,
            max_code_len=32,
            max_q_len=24,
            queue_size=16,
        )
        assert len(hist) == 2 and hist[-1]["queue_len"] == 16

        # Archive eval blocks into FlatNVMeKVShardStore & test local crossover helper
        eval_toks = prep["eval_token_arr"]
        eval_lens = prep["eval_blk_lens"]
        N_eval = eval_toks.shape[0]
        # Build 32-token blocks matching mock sliding_window=32
        short_lens = np.minimum(eval_lens, 31)
        ingest_cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
        store = S25.FlatNVMeKVShardStore(work_dir / "shards", ingest_cache.codecs, k_archive_bits=3)
        for bi in range(N_eval):
            cl = int(short_lens[bi])
            ids = torch.tensor([[1] + eval_toks[bi, :cl].tolist()], dtype=torch.long)
            f = S2.extract_batched_l14_features(model, ids, torch.ones_like(ids), nope_mask, return_kv=True)
            store.archive_single(bi, f["kv_global_pre"], 0, cl + 1, start_idx=1)

        hdr_ids, _, c_post = WV2._make_linux_shell(tok, bos_id=1, device=dev, model=model, nope_mask=nope_mask, store=store)
        xo = WV2.run_local_nvme_ttft_crossover(
            model, tok, store, eval_toks[:, :31], short_lens, hdr_ids, c_post, {1}, dev,
            block_counts=(1, 2), n_trials=2,
        )
        store.close()
        assert len(xo["points"]) == 2
        assert all(p["kvhawk_cold_ttft_ms"] > 0 and p["native_bf16_ttft_ms"] > 0 for p in xo["points"])
    finally:
        shutil.rmtree(src_root, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)
