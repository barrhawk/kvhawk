"""KVHawk v0.8.4 — Spec 2 Pointer-Splice Code Edits CPU & ZERO_TORCH_OK Test Suite."""
from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Strict ZERO_TORCH_OK sys.meta_path blocker (fresh subprocess)
# ---------------------------------------------------------------------------


def test_zero_torch_ok_strict_meta_path_blocker() -> None:
    """Verify importing kvhawk + pointer_splice modules + eval script NEVER imports torch/triton/transformers."""
    script = """
import sys
from importlib.abc import MetaPathFinder

BLOCKED = ("torch", "triton", "transformers")

class Blocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ImportError(f"ZERO_TORCH_OK violation: blocked import of {fullname}")
        return None

sys.meta_path.insert(0, Blocker())

import kvhawk
import kvhawk.json_grammar
import kvhawk.pointer_splice
import kvhawk.pointer_splice_lora
import kvhawk.pointer_splice_kv
import importlib.util
spec = importlib.util.spec_from_file_location(
    "eval_pointer_splice_l4",
    sys.argv[1],
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for bad in BLOCKED:
    assert bad not in sys.modules, f"Unexpectedly imported {bad}"
print("ZERO_TORCH_OK_VERIFIED")
"""
    eval_path = str(REPO_ROOT / "benchmarks" / "v084" / "eval_pointer_splice_l4.py")
    import os as _os

    env = dict(_os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script, eval_path],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "ZERO_TORCH_OK_VERIFIED" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Stage 1: MountedASTRegistry, PointerSpliceFSM, LogitProcessor, Applier
# ---------------------------------------------------------------------------


def test_mounted_ast_registry_header_parsing_and_intervals() -> None:
    from kvhawk.pointer_splice import MountedASTRegistry

    mounted = (
        "# @[blk=b_04 lines=1..4 sym=compute_sum]\n"
        "def compute_sum(a: int, b: int) -> int:\n"
        "    total = a + b\n"
        "    return total\n"
        "\n"
        "// @[blk=ts_01 lines=10..12 sym=greet]\n"
        "export function greet(name: string): string {\n"
        "  return `hi ${name}`;\n"
        "}\n"
    )
    reg = MountedASTRegistry()
    blocks = reg.register_from_mounted_text(mounted, file_path="demo.py", kvimage_sha256="abc123")
    assert len(blocks) == 2
    b04 = reg.get_block("b_04")
    assert b04.symbol == "compute_sum"
    assert b04.start_line == 1 and b04.end_line == 4
    assert b04.end_byte > b04.start_byte
    assert b04.end_token > b04.start_token
    assert b04.header_tag() == "# @[blk=b_04 lines=1..4 sym=compute_sum]"
    assert reg.get_block("ts_01").symbol == "greet"


def test_fsm_dynamic_range_bounding_rejects_invalid_block_oob_and_inverted() -> None:
    from kvhawk.pointer_splice import MountedASTRegistry, PointerSpliceFSM, PointerSpliceSyntaxError

    src = "\n".join(f"x_{i} = {i}" for i in range(1, 13)) + "\n"  # 12 lines
    reg = MountedASTRegistry()
    reg.register_from_source("a.py", src, block_prefix="b_", single_block=True)
    fsm = PointerSpliceFSM(reg)

    # Valid REPLACE
    ok, comp = fsm.validate_prefix("<REPLACE blk=b_00 L3-L12>\nx_3 = 99\n</REPLACE>")
    assert ok and comp

    # Invalid block ID rejected at first mismatching char
    ok_bad_blk, _ = fsm.validate_prefix("<REPLACE blk=b_9")
    assert not ok_bad_blk

    # OOB start line: L0 rejected, L13 rejected on 12-line block
    assert not fsm.validate_prefix("<REPLACE blk=b_00 L0")[0]
    assert not fsm.validate_prefix("<REPLACE blk=b_00 L13")[0]
    assert fsm.validate_prefix("<REPLACE blk=b_00 L12")[0]

    # Inverted range: start=8, end cannot be 7 or 1 (since 10..12 is valid prefix '1', '13' invalid, '7' invalid!)
    assert not fsm.validate_prefix("<REPLACE blk=b_00 L8-L7")[0]
    assert not fsm.validate_prefix("<REPLACE blk=b_00 L8-L0")[0]
    assert fsm.validate_prefix("<REPLACE blk=b_00 L8-L1")[0]  # prefix of 10, 11, 12
    assert not fsm.validate_prefix("<REPLACE blk=b_00 L8-L1>")[0]  # 1 < 8!
    assert fsm.validate_prefix("<REPLACE blk=b_00 L8-L12>")[0]
    assert not fsm.validate_prefix("<REPLACE blk=b_00 L8-L13")[0]

    # DELETE inverted / OOB rejected
    assert not fsm.validate_prefix("<DELETE blk=b_00 L9-L4/>")[0]
    assert fsm.validate_prefix("<DELETE blk=b_00 L9-L12/>") == (True, True)

    # INSERT invalid pos or OOB line rejected
    assert not fsm.validate_prefix("<INSERT blk=b_00 pos=middle:L1>")[0]
    assert not fsm.validate_prefix("<INSERT blk=b_00 pos=after:L13>")[0]
    assert fsm.validate_prefix("<INSERT blk=b_00 pos=before:L1>\n# hdr\n</INSERT>") == (True, True)

    # SPLICE invalid src_blk or inverted src range rejected
    assert not fsm.validate_prefix("<SPLICE dst_blk=b_00 pos=after:L2 src_blk=b_99 L1-L2/>")[0]
    assert not fsm.validate_prefix("<SPLICE dst_blk=b_00 pos=after:L2 src_blk=b_00 L5-L3/>")[0]
    assert fsm.validate_prefix("<SPLICE dst_blk=b_00 pos=after:L2 src_blk=b_00 L5-L8/>") == (True, True)

    with pytest.raises(PointerSpliceSyntaxError):
        fsm.parse_ops("<DELETE blk=b_00 L10-L2/>")


def test_pointer_splice_logit_processor_and_json_grammar_hook() -> None:
    from kvhawk.json_grammar import build_pointer_splice_processor
    from kvhawk.pointer_splice import MountedASTRegistry

    class CharTok:
        eos_token_id = 0
        pad_token_id = None
        bos_token_id = None

        def __init__(self) -> None:
            chars = list("<>/-=: \n0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_.")
            self._id2s = {0: "<eos>"}
            self._s2id = {"<eos>": 0}
            for i, c in enumerate(chars, start=1):
                self._id2s[i] = c
                self._s2id[c] = i

        def get_vocab(self) -> dict[str, int]:
            return dict(self._s2id)

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join("" if (skip_special_tokens and i == 0) else self._id2s[i] for i in ids)

        def encode(self, s: str) -> list[int]:
            return [self._s2id[c] for c in s]

    tok = CharTok()
    reg = MountedASTRegistry()
    reg.register_from_source("f.py", "a = 1\nb = 2\nc = 3\n", single_block=True)
    proc = build_pointer_splice_processor(tok, reg, vocab_size=len(tok._id2s))

    # After "<DELETE blk=b_00 L2-L", only digits '2' and '3' are valid (not '0', '1', '4'..'9')
    gen = tok.encode("<DELETE blk=b_00 L2-L")
    logits = np.zeros((1, len(tok._id2s)), dtype=np.float32)
    masked = proc.mask_logits(gen, logits)
    allowed_chars = {
        tok._id2s[i] for i in range(len(tok._id2s)) if masked[0, i] > -1e8
    }
    assert allowed_chars == {"2", "3"}

    # Inside <REPLACE ...> body, mask_logits returns unmasked logits (free-form code)
    gen_body = tok.encode("<REPLACE blk=b_00 L1-L1>\n")
    assert proc.allowed_token_ids(gen_body, len(tok._id2s)) is None


def test_apply_pointer_edits_python_and_ts_with_splice_roundtrip() -> None:
    from kvhawk.pointer_splice import MountedASTRegistry, apply_pointer_edits

    py_src = (
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def sub(a: int, b: int) -> int:\n"
        "    return a - b\n"
    )
    reg = MountedASTRegistry()
    reg.register_from_source("calc.py", py_src, single_block=True)

    # Multi-op: REPLACE line 2 + INSERT comment before line 4 + SPLICE lines 1..2 after line 5
    ops_txt = (
        "<REPLACE blk=b_00 L2-L2>\n"
        "    return int(a) + int(b)\n"
        "</REPLACE>\n"
        "<INSERT blk=b_00 pos=before:L4>\n"
        "# subtraction helper\n"
        "</INSERT>\n"
        "<SPLICE dst_blk=b_00 pos=after:L5 src_blk=b_00 L1-L2/>\n"
    )
    updated = apply_pointer_edits(reg, ops_txt)
    out = updated["calc.py"]
    ast.parse(out)  # Must be syntactically valid Python
    assert "return int(a) + int(b)" in out
    assert "# subtraction helper\ndef sub" in out
    # Spliced verbatim copy from pre-edit snapshot (still has original `return a + b`!)
    assert out.rstrip().endswith("return a + b")

    # TypeScript DELETE + INSERT test
    ts_src = "const a = 1;\nconst dead = 2;\nexport const b = a + 1;\n"
    reg_ts = MountedASTRegistry()
    reg_ts.register_from_source("mod.ts", ts_src, single_block=True)
    ts_out = apply_pointer_edits(reg_ts, "<DELETE blk=b_00 L2-L2/>")["mod.ts"]
    assert "dead" not in ts_out
    assert "export const b = a + 1;" in ts_out


# ---------------------------------------------------------------------------
# 3. Stage 2: Git Copy-Span Miner, SAM Grounder, LoRA Config Invariants
# ---------------------------------------------------------------------------


def test_git_copy_span_miner_lossless_and_sam_causal() -> None:
    from kvhawk.pointer_splice_lora import (
        PointerSpliceLoRAConfig,
        SuffixAutomatonGrounder,
        align_copy_spans,
        mine_git_copy_spans,
        reconstruct_target_from_events,
    )

    # Synthetic lossless check
    src = list("def alpha(x, y): return x * y + 42\ndef beta(z): return z - 1")
    tgt = list("def alpha(x, y): return x * y + 99\ndef beta(z): return z - 1")
    events, lossless = align_copy_spans(src, tgt, min_span_len=6)
    assert lossless
    assert reconstruct_target_from_events(src, events) == tgt
    assert any(e.z_t == 1 and e.length >= 6 for e in events)

    # Causal SAM grounder check: changing future tgt[t:] must NOT alter phi[:t+1]
    sam = SuffixAutomatonGrounder(src)
    f1 = sam.compute_sequence_features(tgt)
    tgt_mut = list(tgt)
    tgt_mut[20:] = ["?"] * (len(tgt_mut) - 20)
    f2 = sam.compute_sequence_features(tgt_mut)
    assert np.allclose(f1[:21], f2[:21])

    # Real git mining on repo
    examples, stats = mine_git_copy_spans(REPO_ROOT, max_commits=15, min_span_len=6, target_spans=300)
    assert stats["lossless_reconstruction_pct"] == 100.0
    assert stats["total_verbatim_spans"] >= 50
    assert all(ex.lossless_verified for ex in examples)

    # LoRA config invariant: k_proj / v_proj MUST be forbidden
    with pytest.raises(ValueError):
        PointerSpliceLoRAConfig(target_modules=("q_proj", "k_proj"))
    cfg = PointerSpliceLoRAConfig.for_gemma4_e2b()
    est = cfg.estimate_trainable_params(hidden_size=1536, q_out_dim=4096, k_dim=512)
    assert est["kv_proj_trainable_params"] == 0
    assert est["total_trainable_params"] > 1_000_000


# ---------------------------------------------------------------------------
# 4. Stage 3: JSD-100 Math, Plan Probe Budget, Splice Commit vs Fallback
# ---------------------------------------------------------------------------


def test_scaled_jsd_100_math_and_stage3_splice_gate() -> None:
    from kvhawk.pointer_splice_kv import (
        build_copied_kv_splice_plan,
        compute_probe_count,
        compute_scaled_jsd_100,
        splice_copied_kv_with_reasoning_pic,
    )

    # Identical -> 0.0
    p = np.array([0.1, 0.2, 0.7], dtype=np.float64)
    assert compute_scaled_jsd_100(p, p) == pytest.approx(0.0, abs=1e-9)

    # Disjoint -> 100.0
    a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    assert compute_scaled_jsd_100(a, b) == pytest.approx(100.0, abs=1e-6)
    assert compute_scaled_jsd_100(a, b) == pytest.approx(compute_scaled_jsd_100(b, a), abs=1e-9)

    # Probe count formula: L=512 -> k_p=32 (16.0x FLOP cut)
    assert compute_probe_count(512) == 32
    plan512 = build_copied_kv_splice_plan(10, 521, dst_offset=100)
    assert plan512.span_len == 512
    assert plan512.probe_count == 32
    assert plan512.prefill_flop_cut_x == pytest.approx(16.0)

    # Splice commit (FCD <= 4.5) vs fallback (FCD > 4.5)
    rng = np.random.default_rng(7)
    k_src = rng.standard_normal((2, 2, 128, 32)).astype(np.float32)
    v_src = rng.standard_normal((2, 2, 128, 32)).astype(np.float32)
    plan = build_copied_kv_splice_plan(8, 71, dst_offset=32)

    def _probe(pl):
        idx = np.asarray(pl.probe_indices) + pl.src_start
        return k_src[:, :, idx, :] + 0.1, v_src[:, :, idx, :] + 0.2

    res_ok = splice_copied_kv_with_reasoning_pic(
        k_src,
        v_src,
        plan,
        probe_fn=_probe,
        verify_fn=lambda k, v, pl: (np.array([4.0, 1.0, 0.0]), np.array([3.95, 1.05, 0.0])),
        verify_from_logits=True,
    )
    assert res_ok.committed and not res_ok.fallback_triggered
    assert res_ok.fcd_score <= 4.5
    assert res_ok.first_token_match is True

    fallback_called = {"flag": False}

    def _fb(pl):
        fallback_called["flag"] = True
        return np.zeros((2, 2, pl.span_len, 32), dtype=np.float32), np.zeros(
            (2, 2, pl.span_len, 32), dtype=np.float32
        )

    res_fb = splice_copied_kv_with_reasoning_pic(
        k_src,
        v_src,
        plan,
        probe_fn=_probe,
        verify_fn=lambda k, v, pl: (np.array([10.0, -10.0]), np.array([-10.0, 10.0])),
        fallback_prefill_fn=_fb,
        verify_from_logits=True,
    )
    assert not res_fb.committed and res_fb.fallback_triggered
    assert res_fb.fcd_score > 4.5
    assert fallback_called["flag"]


# ---------------------------------------------------------------------------
# 5. Dry-Run CPU Mode + JSON-vs-MD Report Parity
# ---------------------------------------------------------------------------


def test_dry_run_cpu_and_json_md_parity(tmp_path: Path) -> None:
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    eval_script = REPO_ROOT / "benchmarks" / "v084" / "eval_pointer_splice_l4.py"
    import os as _os

    env = dict(_os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    subprocess.run(
        [
            sys.executable,
            str(eval_script),
            "--dry-run-cpu",
            "--repo-path",
            str(REPO_ROOT),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        check=True,
        env=env,
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    md = out_md.read_text(encoding="utf-8")
    assert data["phase0_git_data"]["lossless_reconstruction_pct"] == 100.0
    assert data["phase1_stage1_fsm"]["fsm_oob_violations"] == 0
    assert data["phase2_stage2_lora"]["kv_proj_trainable_params"] == 0
    assert data["phase2_stage2_lora"]["kvimage_sha256_unchanged"] is True

    # JSON-vs-MD parity checks
    assert str(data["phase0_git_data"]["total_verbatim_spans"]) in md
    assert str(data["phase1_stage1_fsm"]["output_token_cut_pct"]) in md
    assert str(data["phase2_stage2_lora"]["total_trainable_params"]) in md
    for l_key in ("64", "128", "256", "512"):
        assert str(data["phase3_stage3_kv_splice"][l_key]["prefill_flop_cut_x"]) in md


def test_committed_live_report_json_md_parity() -> None:
    rep_json = REPO_ROOT / "results" / "v084_pointer_splice_report.json"
    rep_md = REPO_ROOT / "results" / "V084_POINTER_SPLICE_REPORT.md"
    assert rep_json.is_file() and rep_md.is_file()
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    md = rep_md.read_text(encoding="utf-8")
    assert data["mode"] == "live_gpu"
    assert data["phase0_git_data"]["total_verbatim_spans"] >= 2000
    assert data["phase0_git_data"]["lossless_reconstruction_pct"] == 100.0
    assert data["phase2_stage2_lora"]["kv_proj_trainable_params"] == 0
    assert data["phase2_stage2_lora"]["kvimage_sha256_unchanged"] is True
    assert str(data["phase0_git_data"]["total_verbatim_spans"]) in md
    assert str(data["phase1_stage1_fsm"]["output_token_cut_pct"]) in md
    assert str(data["phase2_stage2_lora"]["total_trainable_params"]) in md
    assert str(data["phase3_stage3_kv_splice"]["512"]["reasoning_pic_fcd_mean"]) in md

