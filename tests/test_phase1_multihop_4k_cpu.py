"""Zero-PyTorch CPU unit tests for Phase 1 Active Multi-Hop 4K KV Paging Loop."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kvhawk.multihop_4k import (  # noqa: E402
    ACTIVE_KV_BUCKET_TOKENS,
    DEFAULT_MAX_BLOCK_TOKENS,
    ActiveMultiHop4KController,
    DecodeStepResult,
    extract_query_anchors,
    extract_referenced_symbol_from_blocks,
    is_code_identifier,
    is_exact_literal,
    is_literal_grounded_in_blocks,
    is_symbol_grounded_as_ref,
    mcnemar_exact_two_sided_p,
    normalize_literal_answer,
    score_definition_block,
    select_fixed_bucket_4k,
    window_block_around_symbol,
)


class _MockRetriever:
    """Deterministic in-memory retriever + AST graph for Zero-PyTorch unit tests."""

    def __init__(self, blocks: list[dict[str, Any]], edges: dict[int, list[int]] | None = None) -> None:
        self.blocks = blocks
        self.by_bid = {int(b["bid"]): b for b in blocks}
        self.edges = edges or {}
        self.locate_calls: list[str] = []
        self.find_symbol_calls: list[str] = []

    def locate(self, query: str, *, top_k: int = 16, expand_graph: bool = True, rerank: bool = False) -> list[dict[str, Any]]:
        self.locate_calls.append(query)
        q_toks = [t for t in query.replace("`", " ").split() if len(t) >= 3]
        scored = []
        for b in self.blocks:
            hay = f"{b['rel_path']} {b['text']}"
            sc = sum(1.0 for t in q_toks if t in hay)
            if sc > 0:
                scored.append((sc, b))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [dict(b, score=sc) for sc, b in scored[:top_k]]

    def find_symbol(self, symbol: str, *, top_k: int = 6) -> list[dict[str, Any]]:
        self.find_symbol_calls.append(symbol)
        hits = [dict(b, score=10.0) for b in self.blocks if symbol in b["text"]]
        hits.sort(key=lambda b: score_definition_block(b["text"], symbol, prefer_literal=True), reverse=True)
        return hits[:top_k]

    def graph_neighbors(self, bids: list[int], *, max_neighbors: int = 3) -> list[dict[str, Any]]:
        out = []
        for bid in bids:
            for nb in self.edges.get(int(bid), []):
                if nb in self.by_bid and len(out) < max_neighbors:
                    out.append(dict(self.by_bid[nb], score=1.0))
        return out


class _Mock4KDecoder:
    """Deterministic mock 4K KV decoder checking hard <= 4096 budget on every hop."""

    def __init__(self, scripted_outputs: list[str]) -> None:
        self.scripted = list(scripted_outputs)
        self.calls: list[dict[str, Any]] = []

    def count_tokens(self, text: str) -> int:
        # Realistic whitespace/subword estimate (~1 token per 3.5 chars)
        return max(1, len(text) // 3)

    def page_and_decode(
        self,
        blocks: list[dict[str, Any]],
        question_prompt: str,
        *,
        active_kv_budget: int = ACTIVE_KV_BUCKET_TOKENS,
        tail_sliding_window: bool = True,
        max_new_tokens: int = 24,
    ) -> DecodeStepResult:
        tok_lens = [min(DEFAULT_MAX_BLOCK_TOKENS, self.count_tokens(b["text"])) for b in blocks]
        tail_toks = tok_lens[0] if (tail_sliding_window and len(tok_lens) > 1) else 0
        paged_toks = sum(tok_lens[1:]) if (tail_sliding_window and len(tok_lens) > 1) else sum(tok_lens)
        prompt_toks = self.count_tokens(question_prompt)
        total_toks = 32 + paged_toks + tail_toks + prompt_toks
        assert total_toks <= active_kv_budget, f"Over 4K budget: {total_toks} > {active_kv_budget}"
        out_text = self.scripted.pop(0) if self.scripted else ""
        self.calls.append({
            "blocks": blocks,
            "prompt": question_prompt,
            "total_toks": total_toks,
            "out_text": out_text,
        })
        return DecodeStepResult(
            text=out_text,
            paged_3bit_tokens=paged_toks,
            tail_sliding_tokens=tail_toks,
            total_context_tokens=total_toks,
            triton_bucket=select_fixed_bucket_4k(total_toks, active_kv_budget),
            io_ms=1.2,
            page_in_ms=4.5,
            decode_ms=80.0,
            peak_vram_gib=6.1,
        )


def test_multihop_module_strict_zero_torch_import() -> None:
    """Importing and running kvhawk.multihop_4k must NEVER import torch or triton."""
    code = (
        f"import sys; sys.path.insert(0, {str(_SRC)!r}); "
        "import kvhawk.multihop_4k as m; "
        "assert m.ACTIVE_KV_BUCKET_TOKENS == 4096; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'triton' not in sys.modules, 'triton leaked!'; "
        "print('ZERO_TORCH_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "ZERO_TORCH_OK"


def test_budget_and_hop_guardrails() -> None:
    ret = _MockRetriever([])
    dec = _Mock4KDecoder([])
    with pytest.raises(ValueError, match="max_hops"):
        ActiveMultiHop4KController(ret, dec, max_hops=4)
    with pytest.raises(ValueError, match="max_hops"):
        ActiveMultiHop4KController(ret, dec, max_hops=0)
    for bad_budget in (-100, 0, 100, 8192):
        with pytest.raises(ValueError, match="active_kv_budget"):
            ActiveMultiHop4KController(ret, dec, active_kv_budget=bad_budget)


def test_two_hop_alias_and_ast_swap_under_4k() -> None:
    blocks = [
        {"bid": 1, "rel_path": "src/bulk_write.c", "text": "#define MAX_PENDING_WRITES XLR_MAX_BLOCK_ID\n"},
        {"bid": 2, "rel_path": "include/xlogrecord.h", "text": "#define XLR_MAX_BLOCK_ID 32\n"},
        {"bid": 3, "rel_path": "src/xlog_caller.c", "text": "void caller() { int x = XLR_MAX_BLOCK_ID; }\n"},
    ]
    ret = _MockRetriever(blocks, edges={2: [3]})
    dec = _Mock4KDecoder(["XLR_MAX_BLOCK_ID", "32"])
    ctrl = ActiveMultiHop4KController(ret, dec, max_hops=3, active_kv_budget=4096)

    res = ctrl.run(
        "In `src/bulk_write.c`, macro `MAX_PENDING_WRITES` aliases another constant. What exact literal value does `MAX_PENDING_WRITES` resolve to?"
    )
    assert res.pred == "32"
    assert res.hops_used == 2
    assert res.triton_bucket == 4096
    assert res.max_active_kv_tokens <= 4096
    assert res.hops[0].action == "refine_symbol"
    assert res.hops[0].emitted_next_symbol == "XLR_MAX_BLOCK_ID"
    # Hop 2 must include verbatim definition block + AST caller + Hop-1 anchor
    hop2_paths = res.hops[1].selected_rel_paths
    assert hop2_paths[0] == "include/xlogrecord.h"
    assert "src/bulk_write.c" in hop2_paths
    assert "src/xlog_caller.c" in hop2_paths


def test_three_hop_transitive_chain() -> None:
    blocks = [
        {"bid": 10, "rel_path": "a.h", "text": "#define SCRAM_MAX_KEY_LEN SCRAM_SHA_256_KEY_LEN\n"},
        {"bid": 11, "rel_path": "b.h", "text": "#define SCRAM_SHA_256_KEY_LEN PG_SHA256_DIGEST_LENGTH\n"},
        {"bid": 12, "rel_path": "c.h", "text": "#define PG_SHA256_DIGEST_LENGTH 32\n"},
    ]
    ret = _MockRetriever(blocks)
    dec = _Mock4KDecoder(["SCRAM_SHA_256_KEY_LEN", "PG_SHA256_DIGEST_LENGTH", "32"])
    ctrl = ActiveMultiHop4KController(ret, dec, max_hops=3, active_kv_budget=4096)

    res = ctrl.run(
        "In `a.h`, macro `SCRAM_MAX_KEY_LEN` aliases a chain of constants. What exact literal value does `SCRAM_MAX_KEY_LEN` ultimately resolve to?"
    )
    assert res.pred == "32"
    assert res.hops_used == 3
    assert [h.query_symbol for h in res.hops] == [
        "SCRAM_MAX_KEY_LEN",
        "SCRAM_SHA_256_KEY_LEN",
        "PG_SHA256_DIGEST_LENGTH",
    ]
    assert res.triton_bucket == 4096


def test_cycle_prevention_and_echo_recovery() -> None:
    # Cycle: SYM_A -> SYM_B -> SYM_A must terminate cleanly at Hop 2 (never waste Hop 3 revisiting SYM_A!)
    cyc_blocks = [
        {"bid": 1, "rel_path": "a.h", "text": "#define SYM_A SYM_B\n"},
        {"bid": 2, "rel_path": "b.h", "text": "#define SYM_B SYM_A\n"},
    ]
    ret = _MockRetriever(cyc_blocks)
    dec = _Mock4KDecoder(["SYM_B", "SYM_A", "SYM_B"])
    ctrl = ActiveMultiHop4KController(ret, dec, max_hops=3)
    res = ctrl.run("In `a.h`, what exact literal value does `SYM_A` resolve to?")
    assert res.hops_used == 2
    assert [h.query_symbol for h in res.hops] == ["SYM_A", "SYM_B"]

    # Echo recovery (Gate B style): Hop 1 echoes symbol name -> Hop 2 focuses verbatim #define -> decodes 1200
    gb_blocks = [
        {"bid": 1, "rel_path": "common.cuh", "text": "#define GGML_CUDA_CC_BLACKWELL 1200\n"},
        {"bid": 2, "rel_path": "caller.cu", "text": "if (cc >= GGML_CUDA_CC_BLACKWELL) {}\n"},
    ]
    ret2 = _MockRetriever(gb_blocks, edges={1: [2]})
    dec2 = _Mock4KDecoder(["GGML_CUDA_CC_BLACKWELL", "1200"])
    ctrl2 = ActiveMultiHop4KController(ret2, dec2, max_hops=3, always_verify_hop2=False)
    res2 = ctrl2.run("In `common.cuh`, what exact literal value is defined for `GGML_CUDA_CC_BLACKWELL`?")
    assert res2.hops_used == 2
    assert res2.hops[0].action == "focus_definition"
    assert res2.pred == "1200"


def test_4k_packing_caps_huge_candidate_pool_and_handles_empty() -> None:
    huge_blocks = [
        {"bid": i, "rel_path": f"file_{i}.c", "text": f"#define HUGE_SYM_{i} {100 + i}\n" + ("x" * 1600)}
        for i in range(25)
    ]
    ret = _MockRetriever(huge_blocks)
    dec = _Mock4KDecoder(["100", "100"])
    ctrl = ActiveMultiHop4KController(ret, dec, max_hops=2, active_kv_budget=4096, max_blocks_per_hop=7)
    res = ctrl.run("In `file_0.c`, what exact literal value is defined for `HUGE_SYM_0`?")
    assert res.max_active_kv_tokens <= 4096
    assert res.triton_bucket == 4096
    assert all(h.n_blocks <= 7 for h in res.hops)

    # Empty retrieval edge case
    ret_empty = _MockRetriever([])
    dec_empty = _Mock4KDecoder(["unknown", "unknown"])
    ctrl_empty = ActiveMultiHop4KController(ret_empty, dec_empty, max_hops=2, always_verify_hop2=False)
    res_empty = ctrl_empty.run("What exact literal value is defined for `NONEXISTENT_SYM`?")
    assert res_empty.hops_used >= 1
    assert res_empty.max_active_kv_tokens <= 4096


def test_deterministic_verifiers_and_mcnemar_exact() -> None:
    assert normalize_literal_answer("ANSWER: `0x00800`.") == "0x00800"
    assert is_exact_literal("0x10de") and is_exact_literal("1200")
    assert not is_exact_literal("VK_VENDOR_ID_NVIDIA")
    assert is_code_identifier("VK_VENDOR_ID_NVIDIA")
    assert not is_code_identifier("0x10de") and not is_code_identifier("NULL")

    anchors = extract_query_anchors(
        "In `fs/bcachefs/alloc_foreground.h`, struct `dev_alloc_list` declares fixed-size array field `devs` using a constant."
    )
    assert anchors == {
        "rel_path": "fs/bcachefs/alloc_foreground.h",
        "entry_sym": "dev_alloc_list",
        "field_name": "devs",
    }

    blks = [{"rel_path": "x.h", "text": "struct dev_alloc_list { u8 devs[BCH_SB_MEMBERS_MAX]; };\n"}]
    assert extract_referenced_symbol_from_blocks(blks, "dev_alloc_list", field_name="devs") == "BCH_SB_MEMBERS_MAX"
    assert not is_literal_grounded_in_blocks("64", blks, focus_symbol="dev_alloc_list")

    def_blks = [{"rel_path": "y.h", "text": "#define BCH_SB_MEMBERS_MAX 64\n"}]
    assert is_literal_grounded_in_blocks("64", def_blks, focus_symbol="BCH_SB_MEMBERS_MAX")

    # Symbol grounding verifier rejects truncated prefixes (`HEX`) and pure function calls (`pg_mblen_cstr(`)
    fn_blks = [{"rel_path": "d.c", "text": "size_t dma_queue_alignof(void) { pg_mblen_cstr(p); return HEX_L2_LINE_SIZE; }\n"}]
    assert not is_symbol_grounded_as_ref("HEX", fn_blks)
    assert not is_symbol_grounded_as_ref("pg_mblen_cstr", fn_blks)
    assert is_symbol_grounded_as_ref("HEX_L2_LINE_SIZE", fn_blks)
    assert extract_referenced_symbol_from_blocks(fn_blks, "dma_queue_alignof") == "HEX_L2_LINE_SIZE"

    # Nested-brace C function body must still locate macro constants after inner if/while blocks
    nested_fn_blks = [{
        "rel_path": "dict_synonym.c",
        "text": "static char *findwrd(char *in, uint16 *flags) { while (*in) { in++; } if (flags) { *flags = TSL_PREFIX; } return in; }\n",
    }]
    assert extract_referenced_symbol_from_blocks(nested_fn_blks, "findwrd") == "TSL_PREFIX"

    # Header with unrelated #defines must NOT falsely extract an unrelated macro when anchor_symbol is not a function
    hdr_blks = [{"rel_path": "common.cuh", "text": "#define GGML_CUDA_CC_BLACKWELL 1200\n#define GGML_CUDA_CC_OFFSET_MTHREADS 0x0100000\n"}]
    assert extract_referenced_symbol_from_blocks(hdr_blks, "GGML_CUDA_CC_BLACKWELL") is None

    assert mcnemar_exact_two_sided_p(0, 0) == 1.0
    assert abs(mcnemar_exact_two_sided_p(10, 0) - (2.0 / 1024.0)) < 1e-7
    assert mcnemar_exact_two_sided_p(12, 1) == mcnemar_exact_two_sided_p(1, 12)
    assert mcnemar_exact_two_sided_p(12, 1) < 0.005
    p_29_0 = mcnemar_exact_two_sided_p(29, 0)
    assert p_29_0 > 0.0 and abs(p_29_0 - (2.0 / (2.0 ** 29))) < 1e-15


def test_sibling_macro_hallucination_does_not_hijack_hops() -> None:
    # Hop 1: verbatim literal def already exists -> sibling macro decode MUST trigger focus_definition, NOT refine_symbol!
    sib_blocks = [
        {"bid": 1, "rel_path": "common.cuh", "text": "#define GGML_CUDA_CC_BLACKWELL 1200\n#define GGML_CUDA_CC_HOPPER 900\n"},
    ]
    res1 = ActiveMultiHop4KController(
        _MockRetriever(sib_blocks), _Mock4KDecoder(["GGML_CUDA_CC_HOPPER", "1200"]), max_hops=3, always_verify_hop2=False
    ).run("In `common.cuh`, what exact literal value is defined for `GGML_CUDA_CC_BLACKWELL`?")
    assert res1.hops_used == 2
    assert res1.hops[0].action == "focus_definition"
    assert res1.hops[0].emitted_next_symbol == "GGML_CUDA_CC_BLACKWELL"
    assert res1.final_focus_symbol == "GGML_CUDA_CC_BLACKWELL"
    assert res1.pred == "1200"

    # Hop 2: TARGET_SYM already has verbatim literal def -> sibling hallucination MUST NOT hijack Hop 3!
    h2_blocks = [
        {"bid": 1, "rel_path": "a.h", "text": "#define ENTRY_SYM TARGET_SYM\n"},
        {"bid": 2, "rel_path": "b.h", "text": "#define TARGET_SYM 42\n#define SIBLING_SYM 99\n"},
    ]
    res2 = ActiveMultiHop4KController(
        _MockRetriever(h2_blocks), _Mock4KDecoder(["TARGET_SYM", "SIBLING_SYM", "99"]), max_hops=3
    ).run("In `a.h`, what exact literal value does `ENTRY_SYM` resolve to?")
    assert res2.hops_used == 2
    assert res2.final_focus_symbol == "TARGET_SYM"


def test_literal_grounding_rejects_prefix_siblings_and_comments() -> None:
    blks = [
        {"rel_path": "hdr.h", "text": "#define MAKE_FUNCTION_DEFAULTS 0x01\n#define MAKE_FUNCTION_DEFAULTS_EXT 0x04\n"},
    ]
    assert not is_literal_grounded_in_blocks("0x04", blks, focus_symbol="MAKE_FUNCTION_DEFAULTS")
    assert is_literal_grounded_in_blocks("0x01", blks, focus_symbol="MAKE_FUNCTION_DEFAULTS")

    cmt_blks = [
        {"rel_path": "hdr.h", "text": "// MAKE_FUNCTION_DEFAULTS was 0x04\n#define MAKE_FUNCTION_DEFAULTS 0x01 // old 0x04\n"},
    ]
    assert not is_literal_grounded_in_blocks("0x04", cmt_blks, focus_symbol="MAKE_FUNCTION_DEFAULTS")
    assert is_literal_grounded_in_blocks("0x01", cmt_blks, focus_symbol="MAKE_FUNCTION_DEFAULTS")


def test_brace_scoped_function_and_struct_extraction() -> None:
    # Must NOT bleed past closing `}` of `target_fn` into `unrelated_fn`
    fn_bleed = [{
        "rel_path": "ops.c",
        "text": "int target_fn(void) { return 42; }\nint unrelated_fn(void) { return WRONG_EXTERNAL_MACRO; }\n",
    }]
    assert extract_referenced_symbol_from_blocks(fn_bleed, "target_fn") is None

    # Must scope struct field extraction to `dev_alloc_list` rather than an earlier struct with the same field name
    struct_bleed = [{
        "rel_path": "types.h",
        "text": "struct other_struct { int devs[WRONG_MAX]; };\nstruct dev_alloc_list { u8 devs[BCH_SB_MEMBERS_MAX]; };\n",
    }]
    assert extract_referenced_symbol_from_blocks(struct_bleed, "dev_alloc_list", field_name="devs") == "BCH_SB_MEMBERS_MAX"

    # Also supports `typedef struct { ... } AliasName;`
    td_bleed = [{
        "rel_path": "types.h",
        "text": "typedef struct { char path[WRONG_PATH]; } OtherType;\ntypedef struct { char path[MAXPGPATH]; } RewriteMappingFile;\n",
    }]
    assert extract_referenced_symbol_from_blocks(td_bleed, "RewriteMappingFile", field_name="path") == "MAXPGPATH"


def test_unbackticked_natural_language_and_short_field_anchors() -> None:
    a_fn = extract_query_anchors(
        "In llama.cpp/ggml/src/ggml-hexagon/htp/dma-queue.c, function dma_queue_alignof returns a constant macro."
    )
    assert a_fn == {
        "rel_path": "llama.cpp/ggml/src/ggml-hexagon/htp/dma-queue.c",
        "entry_sym": "dma_queue_alignof",
        "field_name": None,
    }

    a_st = extract_query_anchors(
        "In fs/bcachefs/alloc_foreground.h, struct dev_alloc_list declares fixed-size array field devs using a constant."
    )
    assert a_st == {
        "rel_path": "fs/bcachefs/alloc_foreground.h",
        "entry_sym": "dev_alloc_list",
        "field_name": "devs",
    }

    a_short = extract_query_anchors("In `x.h`, struct `my_hdr` declares fixed-size array field `id` using a constant.")
    assert a_short == {"rel_path": "x.h", "entry_sym": "my_hdr", "field_name": "id"}


def test_oversized_block_windowing_and_long_question_hop2_budget() -> None:
    # Simulate an 800-token macro header where the target `#define` sits near the tail (past token 511!)
    lines = ["/* === FILE: htp-tensor.h:1-60 | HTP_HEADER === */\n"]
    lines.extend(f"#define HTP_FILLER_MACRO_{i:03d} {100 + i}\n" for i in range(60))
    lines.append("#define HTP_TENSOR_TILE_SIZE_Q2_0 576\n")
    big_blk = {"bid": 99, "rel_path": "htp-tensor.h", "text": "".join(lines)}

    dec = _Mock4KDecoder(["HTP_TENSOR_TILE_SIZE_Q2_0", "576"])
    assert dec.count_tokens(big_blk["text"]) > 511
    wblk = window_block_around_symbol(big_blk, "HTP_TENSOR_TILE_SIZE_Q2_0", dec.count_tokens, max_tokens=448)
    assert dec.count_tokens(wblk["text"]) <= 448
    assert is_literal_grounded_in_blocks("576", [wblk], focus_symbol="HTP_TENSOR_TILE_SIZE_Q2_0")

    # Long question triggering Hop 2 focus_definition must NEVER overflow `active_kv_budget`
    pad_blocks = [
        {"bid": i, "rel_path": f"f{i}.h", "text": f"#define SYM_{i} {i}\n" + ("a" * 1600)}
        for i in range(8)
    ]
    long_q = "In `f0.h`, what exact literal value is defined for `SYM_0`? " + ("context " * 220)
    res = ActiveMultiHop4KController(
        _MockRetriever(pad_blocks), _Mock4KDecoder(["SYM_0", "0"]), max_hops=2, active_kv_budget=2048, max_blocks_per_hop=7
    ).run(long_q)
    assert res.max_active_kv_tokens <= 2048
    assert res.pred == "0"


def test_phase1_frozen_32_query_manifest_and_zero_leakage() -> None:
    suites_dir = _ROOT / "benchmarks" / "dynamometer" / "suites"
    man_p = suites_dir / "MANIFEST_PHASE1.sha256"
    assert man_p.is_file()
    lines = [ln.strip() for ln in man_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    exp_sha, fname = lines[0].split(None, 1)
    suite_p = suites_dir / fname.strip()
    assert hashlib.sha256(suite_p.read_bytes()).hexdigest() == exp_sha

    suite = json.loads(suite_p.read_text(encoding="utf-8"))
    items = suite["multihop_code_32"]
    assert len(items) == 32

    # Collect Gate A / B / D rel_paths & syms for strict zero-leakage check
    other_paths: set[str] = set()
    other_syms: set[str] = set()
    for sf in ("gate_a_code_1b_suite.json", "gate_b_qa_1b_suite.json", "gate_d_kvlayer_override_suite.json"):
        data = json.loads((suites_dir / sf).read_text(encoding="utf-8"))
        def _walk(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("target_rel_path", "hop_rel_path") and isinstance(v, str):
                        other_paths.add(v)
                    if k in ("sym", "override_sym") and isinstance(v, str):
                        other_syms.add(v)
                    _walk(v)
            elif isinstance(obj, list):
                for el in obj:
                    _walk(el)
        _walk(data)

    seen_ids = set()
    for it in items:
        assert it["id"] not in seen_ids
        seen_ids.add(it["id"])
        assert it["entry_rel_path"] != it["target_rel_path"]
        assert it["entry_rel_path"] not in other_paths
        assert it["target_rel_path"] not in other_paths
        assert it["entry_sym"] not in other_syms
        assert it["target_sym"] not in other_syms
        assert it["target_sym"] not in it["query"]
        assert it["val"] not in it["query"]


def test_phase1_report_integrity_and_pass_gates() -> None:
    """Verify persisted Phase 1 machine-readable report matches frozen manifests, CU cap, and 4K invariants."""
    rep_p = _ROOT / "results" / "phase1_multihop_4k_results.json"
    assert rep_p.is_file()
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["schema"] == "kvhawk.kill_suite_v2.phase1_multihop_4k.v1"
    assert rep["cu_ledger"]["within_cap"] is True
    assert rep["cu_ledger"]["phase1_spent_cu"] <= 15.0
    assert rep["cu_ledger"]["cumulative_phase0_plus_phase1_cu"] <= 30.0
    assert rep["cu_ledger"]["active_colab_sessions"] == 0
    assert rep["hardware_same_gpu"]["gpu_bucket_pad_exact_diff"] == 0.0
    assert rep["gate_b_8q"]["multihop_4k_active"]["strict_em_count"] == 8
    assert rep["gate_b_8q"]["multihop_4k_active"]["all_hops_within_4096_bucket"] is True
    assert rep["multihop_code_32q"]["multihop_4k_active"]["all_hops_within_4096_bucket"] is True
    assert rep["multihop_code_32q"]["paired_significance"]["statistically_significant_p_lt_0_05"] is True
    assert rep["pass_gate_verdict"]["all_phase1_gates_passed"] is True

