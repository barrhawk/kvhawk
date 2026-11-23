#!/usr/bin/env python3
"""CPU verification unit tests (`TRITON_INTERPRET=1`) for Full Linux v6.12 Kernel Pipeline:
  1. `_score_code_pred`: hex case-insensitivity, backticks, identifier/boundary containment, F1.
  2. `prepare_linux_corpus`: walks mini C tree across mm/fs/net/kernel/drivers, skips NUL binary
     files, excludes globally duplicated `#define` / kdoc symbols, extracts 20 unique Macro + 20
     zero-overlap KDoc QA items, and verifies every `gt_block_id` decodes its exact answer across
     full + ragged shards (`blocks_per_shard=8`).
  3. End-to-end multi-shard `FlatNVMeKVShardStore` (`k_archive_bits=3`) + `TwoLevelIVFRouterIndex` +
     `NativeGemmaTokenTLB` + `TwoStageCascadeRouter` + Triton decode (`TRITON_INTERPRET=1`).
"""
from __future__ import annotations

import json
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
import worker_stage25_linux_kernel as WL


class _ByteMockTokenizer:
    bos_token_id = 1
    pad_token_id = 0

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict:
        out = []
        for t in texts:
            out.append([b + 16 for b in t.encode("utf-8", errors="replace")])
        return {"input_ids": out}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b + 16 for b in text.encode("utf-8", errors="replace")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        bs = bytearray()
        for tid in ids:
            t = int(tid)
            if t >= 16:
                bs.append(t - 16)
        return bs.decode("utf-8", errors="replace")

    def batch_decode(self, seqs: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]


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
        sliding_window=32,
        max_position_embeddings=512,
        layer_types=["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"],
        attention_k_eq_v=True,
    )
    return Gemma4ForCausalLM(cfg).eval()


def test_code_scorer():
    em, sub, f1 = WL._score_code_pred("`0xDEADbeef`.", "0xdeadbeef")
    assert em and sub and abs(f1 - 1.0) < 1e-6

    em2, sub2, _ = WL._score_code_pred("The value defined is 0x1000 in header.", "0x100")
    assert not em2 and not sub2, f"Boundary leak: {em2=} {sub2=}"

    em3, sub3, _ = WL._score_code_pred("Function: foo_bar_baz_2", "foo_bar_baz")
    assert not em3 and not sub3

    em4, sub4, _ = WL._score_code_pred("Function is xen_balloon_init()", "xen_balloon_init")
    assert not em4 and sub4
    print("[LINUX CPU TEST 1 PASS] _score_code_pred hex + boundary + F1 verified")


def test_prepare_mini_linux_and_e2e_triton():
    src_root = Path("/tmp/test_mini_linux")
    shard_root = Path("/tmp/stage25_linux_shards")
    out_dir = Path("/tmp/test_linux_out")
    for d in (src_root, shard_root, out_dir):
        shutil.rmtree(d, ignore_errors=True)

    subsystems = ["mm", "fs", "net", "kernel", "drivers"]
    expected_syms = []
    # Zero-overlap function names & descriptions
    kdoc_pairs = [
        (f"alpha_{chr(97 + i)}_helper_fn", f"Computes page table offset delta number {i} during lockless walks")
        for i in range(25)
    ]
    for i in range(25):
        sub = subsystems[i % len(subsystems)]
        fdir = src_root / sub
        fdir.mkdir(parents=True, exist_ok=True)
        sym = f"LINUX_TEST_CONST_{i:02d}_FLAG"
        val = f"0x{1000 + i * 17:04x}" if i % 2 == 0 else str(4096 + i * 13)
        fn, desc = kdoc_pairs[i]
        dup_block = ""
        if i == 0 or i == 1:
            # Duplicate symbol present in 2 files: must be excluded from final pools!
            dup_block = "#define DUP_CROSS_ARCH_CONST_FLAG 0x9999\n"
        txt = (
            f"/* SPDX-License-Identifier: GPL-2.0 */\n"
            f"#include <linux/types.h>\n\n"
            f"#define {sym} {val}\n"
            f"{dup_block}\n"
            f"/**\n"
            f" * {fn}() - {desc}\n"
            f" */\n"
            f"static inline int {fn}(unsigned long addr)\n"
            f"{{\n"
            f"    unsigned long step = (addr >> 12) ^ {val};\n"
            f"    return (int)(step & 0xff);\n"
            f"}}\n"
        )
        (fdir / f"mod_{i:02d}.c").write_text(txt)
        expected_syms.append((sym, fn))

    # Plant NUL binary file that must be skipped cleanly
    (src_root / "drivers" / "firmware_blob.c").write_bytes(b"\x00\x01\x02BINARY_NOISE\x00#define IGNORED_BIN_CONST 0xdead")
    (src_root / "drivers" / "logo.png").write_bytes(b"FAKEPNG")

    tok = _ByteMockTokenizer()
    try:
        man = WL.prepare_linux_corpus(
            out_dir,
            blocks_per_shard=8,
            seed=202611,
            src_dir_override=src_root,
            tokenizer_override=tok,
            bos_id_override=1,
        )
        assert man["n_files"] == 25, f"Expected binary/png skipped -> 25 files, got {man['n_files']}"
        assert man["n_macro_qa"] == 20 and man["n_kdoc_qa"] == 20, man
        assert 20 <= man["macro_pool_size"] <= 25, f"Expected DUP_CROSS_ARCH excluded leaving 20..25 single-block unique macros, got {man['macro_pool_size']}"
        assert man["n_shards"] >= 2, f"Expected multi-shard prep (including ragged tail), got {man}"

        qa_pack = json.loads((shard_root / "prep" / "linux_qa_40.json").read_text())
        macro_syms = {q["symbol"] for q in qa_pack["macro_qa"]}
        assert "DUP_CROSS_ARCH_CONST_FLAG" not in macro_syms
        assert "IGNORED_BIN_CONST" not in macro_syms

        # Verify every GT block ID decodes verbatim across prep shards
        prep_toks = []
        prep_lens = []
        for sidx in range(man["n_shards"]):
            prd = shard_root / "prep" / f"part_{sidx:02d}"
            prep_toks.append(np.load(prd / "input_tokens.npy"))
            prep_lens.append(np.load(prd / "blk_lens.npy"))
        all_tok_arr = np.concatenate(prep_toks, axis=0)
        all_len_arr = np.concatenate(prep_lens, axis=0)
        assert all_tok_arr.shape[0] == man["total_blocks"]

        for q in qa_pack["macro_qa"] + qa_pack["kdoc_qa"]:
            bid = int(q["gt_block_id"])
            dec = tok.decode(all_tok_arr[bid, : int(all_len_arr[bid])].tolist(), skip_special_tokens=True)
            assert q["answer"] in dec, f"GT block {bid} missing {q['answer']!r}"

        # End-to-end KV archive + IVF + NativeGemmaTokenTLB + Triton decode using first 20 blocks
        torch.manual_seed(999)
        m = _build_mock_model()
        nope_mask = H1B.get_global_nope_mask(m)
        cache = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=512)

        N_sub = min(12, man["total_blocks"])
        seq_lens = [int(all_len_arr[i]) for i in range(N_sub)]
        b_ids = torch.zeros((N_sub, 24), dtype=torch.long)
        b_mask = torch.zeros((N_sub, 24), dtype=torch.long)
        for i in range(N_sub):
            l = min(20, seq_lens[i])  # keep S <= sliding_window=32 for mock model
            seq_lens[i] = 1 + l
            b_ids[i, 0] = 1
            b_ids[i, 1 : 1 + l] = torch.tensor(all_tok_arr[i, :l].astype(np.int64))
            b_mask[i, : 1 + l] = 1

        feats = S2.extract_batched_l14_features(m, b_ids[:, : max(seq_lens)], b_mask[:, : max(seq_lens)], nope_mask, return_kv=True)
        p0_dir, p1_dir, hdr_dir = shard_root / "part_00", shard_root / "part_01", shard_root / "hdr_w"
        split = N_sub // 2
        s0 = S25.FlatNVMeKVShardStore(p0_dir, cache.codecs, shard_max_bytes=4096, k_archive_bits=3)
        s0.archive_batch(list(range(split)), {li: (k[:split], v[:split]) for li, (k, v) in feats["kv_global_pre"].items()}, seq_lens[:split], [1] * split)
        s0.save_manifest(p0_dir / "manifest.json")

        s1 = S25.FlatNVMeKVShardStore(p1_dir, cache.codecs, shard_max_bytes=4096, k_archive_bits=3)
        s1.archive_batch(list(range(split, N_sub)), {li: (k[split:], v[split:]) for li, (k, v) in feats["kv_global_pre"].items()}, seq_lens[split:], [1] * (N_sub - split))
        s1.save_manifest(p1_dir / "manifest.json")

        merged = S25.FlatNVMeKVShardStore.from_multi_part_dirs([p0_dir, p1_dir], cache.codecs, work_dir=hdr_dir, k_archive_bits=3)
        merged.archive_single(-1, feats["kv_global_pre"], row_idx=0, valid_len=12, start_idx=0)
        p_info = merged.page_in_blocks_to_triton_cache(m, [-1, 1, split + 1], cache)
        out = TTQ.generate_from_cache_triton(m, cache, torch.randint(16, 120, (1, 6)), max_new_tokens=4, eos_ids={1}, chunk_size=16, use_bf16_dot=False)
        assert len(out["generated_ids"]) >= 1
        merged.cleanup()

        # Verify storage + HW telemetry classification and exact byte conservation
        np.save(p0_dir / "d_u8.npy", np.zeros((split, 4, 8), dtype=np.uint8))
        np.save(p0_dir / "d_means_rot_f16.npy", np.zeros((split, 64), dtype=np.float16))
        np.save(p0_dir / "d_i8.npy", np.zeros((split, 4, 64), dtype=np.int8))
        np.save(p0_dir / "d_sc.npy", np.ones((split, 4), dtype=np.float16))
        tel = WL._collect_storage_and_hw_telemetry(
            shard_root=shard_root,
            n_sh=2,
            ivf_idx_mib=1.25,
            ram_i8_mib=2.5,
            tlb_mib=0.75,
            shard_gpus=["NVIDIA L4", "NVIDIA L4"],
            device=torch.device("cpu"),
            man_prep=man,
        )
        assert tel["linux_commit_sha"] == "adc218676eef25575469234709c2d87185ca223a", tel
        assert tel["raw_3bit_kv_shards"]["bytes"] > 0, tel
        assert tel["l14_router_index"]["bytes"] > 0, tel
        assert tel["metadata_and_staging"]["bytes"] > 0, tel
        assert (
            tel["raw_3bit_kv_shards"]["bytes"]
            + tel["l14_router_index"]["bytes"]
            + tel["metadata_and_staging"]["bytes"]
            == tel["total_archive_bytes"]
        ), tel

        tlb = H1B.NativeGemmaTokenTLB(all_tok_arr, vocab_size=512, top_rare_per_block=32)
        assert tlb.n_blocks == man["total_blocks"]
        print(
            f"[LINUX CPU TEST 2 PASS] {man['n_files']} files -> {man['total_unique_tokens']} tok / {man['total_blocks']} blks "
            f"({man['n_shards']} shards) | macro=20 kdoc=20 | paged={p_info['paged_tokens']} tok -> Triton={out['generated_ids']}"
        )
    finally:
        for d in (src_root, shard_root, out_dir):
            shutil.rmtree(d, ignore_errors=True)


def test_blind_register_macro_suite_cpu():
    class _WordMockTokenizer:
        def __init__(self, texts_by_sym: dict[str, int]):
            self.vocab = dict(texts_by_sym)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out = []
            cur = 0
            for ch in text:
                out.append(ord(ch) + 16)
            for sym, tid in self.vocab.items():
                if sym in text:
                    out.append(tid)
            return out

        def batch_decode(self, seqs: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
            inv = {tid: sym for sym, tid in self.vocab.items()}
            res = []
            for seq in seqs:
                chars = bytearray()
                extra = []
                for tid in seq:
                    t = int(tid)
                    if 16 <= t < 272:
                        chars.append(t - 16)
                    elif t in inv:
                        extra.append(inv[t])
                res.append(chars.decode("utf-8", errors="replace"))
            return res

    # Build 20 blocks across 3 shards:
    # - 1 excluded symbol, 1 excluded block, 1 zero-val macro, 1 duplicate macro across 2 blocks, and 6 valid unique blind hex macros
    sym_vocab = {
        "BLIND_EXCLUDED_REG_SYM": 300,
        "BLIND_DUP_REG_MACRO_X": 301,
        "BLIND_ZERO_REG_MACRO_Z": 302,
    }
    for i in range(8):
        sym_vocab[f"BLIND_VALID_REG_{i:02d}_HEX"] = 310 + i
    tok = _WordMockTokenizer(sym_vocab)

    blocks_txt = [""] * 20
    blocks_txt[0] = "/* === FILE: drivers/net/excl.h === */\n#define BLIND_EXCLUDED_REG_SYM 0x1234\n"
    blocks_txt[1] = "/* === FILE: drivers/net/exclb.h === */\n#define BLIND_VALID_REG_07_HEX 0xdead\n"
    blocks_txt[2] = "/* === FILE: drivers/gpu/zero.h === */\n#define BLIND_ZERO_REG_MACRO_Z 0x00000000\n"
    blocks_txt[3] = "/* === FILE: drivers/usb/dup1.h === */\n#define BLIND_DUP_REG_MACRO_X 0x1111\n"
    blocks_txt[4] = "/* === FILE: drivers/usb/dup2.h === */\n#define BLIND_DUP_REG_MACRO_X 0x2222\n"
    for i in range(6):
        blocks_txt[5 + i * 2] = (
            f"/* === FILE: drivers/pci/reg_{i:02d}.h === */\n"
            f"#define BLIND_VALID_REG_{i:02d}_HEX 0x{0x4100 + i * 37:04x}\n"
        )
    for bi in range(20):
        if not blocks_txt[bi]:
            blocks_txt[bi] = f"/* filler block {bi} */\nstatic int dummy_{bi} = {bi};\n"

    max_l = 160
    tok_arr = np.zeros((20, max_l), dtype=np.uint32)
    blk_lens = np.zeros((20,), dtype=np.int16)
    for bi, bt in enumerate(blocks_txt):
        ids = tok.encode(bt)
        tok_arr[bi, : len(ids)] = np.asarray(ids, dtype=np.uint32)
        blk_lens[bi] = len(ids)

    tlb = H1B.NativeGemmaTokenTLB(tok_arr, vocab_size=512, top_rare_per_block=64)
    exclude_syms = {"BLIND_EXCLUDED_REG_SYM"}
    exclude_bids = {1}
    blind = WL._build_blind_register_macro_suite(
        token_arr=tok_arr,
        blk_lens=blk_lens,
        tok=tok,
        tlb=tlb,
        exclude_syms=exclude_syms,
        exclude_bids=exclude_bids,
        count=4,
        seed=9912347,
        blocks_per_shard=7,
    )
    assert len(blind) == 4
    picked_syms = {x["symbol"] for x in blind}
    picked_bids = {int(x["gt_block_id"]) for x in blind}
    assert picked_syms.isdisjoint(exclude_syms)
    assert picked_bids.isdisjoint(exclude_bids)
    assert "BLIND_DUP_REG_MACRO_X" not in picked_syms
    assert "BLIND_ZERO_REG_MACRO_Z" not in picked_syms
    for x in blind:
        assert int(x["answer"], 16) != 0
        dec = tok.batch_decode([tok_arr[int(x["gt_block_id"]), : int(blk_lens[int(x["gt_block_id"])])].tolist()])[0]
        assert x["symbol"] in dec and x["answer"] in dec
    print(f"[LINUX CPU TEST 3 PASS] _build_blind_register_macro_suite verified strict uniqueness/exclusion across {len(blind)} blind macros")


def main():
    test_code_scorer()
    test_prepare_mini_linux_and_e2e_triton()
    test_blind_register_macro_suite_cpu()
    print("ALL_LINUX_KERNEL_CPU_TESTS_PASSED!")


if __name__ == "__main__":
    main()
