#!/usr/bin/env python3
"""Zero-PyTorch CPU tests for `kvhawk demo` (Tier A end-to-end + Tier B `--gpu --dry-run` wiring).

Every end-to-end run happens in a subprocess with `torch` / `triton` / `transformers` actively
blocked via `sys.meta_path`, so a regression that drags a GPU library into the CPU demo fails here.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"

_BLOCKER = r"""
import sys
BLOCKED = {"torch", "triton", "transformers"}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"Blocked forbidden GPU module: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
"""


def _seed_fixture(root: Path) -> Path:
    pkg = root / "shapes"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text('"""Tiny fixture package for the KVHawk demo tests."""\n', encoding="utf-8")
    (pkg / "geometry.py").write_text(
        textwrap.dedent(
            '''\
            """Geometry primitives."""


            class ShapeRegistry:
                """Holds named shapes."""

                def __init__(self):
                    self.items = {}

                def add(self, name, w, h):
                    self.items[name] = compute_area(w, h)
                    return self.items[name]


            def compute_area(width, height):
                """Return the rectangle area in square units."""
                return width * height


            def perimeter(width, height):
                return 2 * (width + height)
            '''
        ),
        encoding="utf-8",
    )
    (pkg / "report.py").write_text(
        textwrap.dedent(
            '''\
            """Reporting helpers."""
            from .geometry import ShapeRegistry, compute_area


            def render_report(rows):
                total = 0
                for w, h in rows:
                    total += compute_area(w, h)
                return f"total area = {total}"


            def build_registry():
                reg = ShapeRegistry()
                reg.add("door", 1, 2)
                return reg
            '''
        ),
        encoding="utf-8",
    )
    (pkg / "cli.py").write_text(
        textwrap.dedent(
            '''\
            """Command line entry."""
            from .report import render_report


            def main():
                print(render_report([(1, 2), (3, 4)]))
            '''
        ),
        encoding="utf-8",
    )
    return root


def _run_blocked(code: str, timeout: int = 300) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.pop("KVHAWK_HOME", None)
    return subprocess.run(
        [sys.executable, "-c", _BLOCKER + "\n" + code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.fixture()
def fixture_repo(tmp_path: Path) -> Path:
    return _seed_fixture(tmp_path / "fixture_repo")


def test_demo_tier_a_end_to_end_zero_pytorch(fixture_repo: Path, tmp_path: Path):
    out_json = tmp_path / "tier_a.json"
    code = textwrap.dedent(
        f"""
        import json
        from kvhawk.demo import run_tier_a, _Out
        res = run_tier_a(
            {str(fixture_repo)!r},
            symbols=["ShapeRegistry", "compute_area", "render_report"],
            callers_of="compute_area",
            free_text="rectangle area in square units",
            rename=("compute_area", "compute_surface"),
            repeats=3,
            out=_Out(color=False),
        )
        leaked = [m for m in ("torch", "triton", "transformers") if m in sys.modules]
        assert not leaked, leaked
        open({str(out_json)!r}, "w").write(json.dumps(res.to_dict(), default=str))
        print("TIER_A_DONE")
        """
    )
    proc = _run_blocked(code)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TIER_A_DONE" in proc.stdout
    res = json.loads(out_json.read_text(encoding="utf-8"))

    # 1. Mount succeeds
    assert res["n_files"] == 4
    assert res["n_blocks"] > 0 and res["n_tokens"] > 0 and res["image_bytes"] > 0
    assert res["mint_ms"] > 0 and res["mount_ms"] > 0

    # 2. Repeated queries return the correct, source-verified hits
    defs = {q["question"].split(" ")[2]: q for q in res["queries"] if q["kind"] == "def"}
    assert defs["ShapeRegistry"]["correct"] and defs["ShapeRegistry"]["answer"].startswith("shapes/geometry.py:")
    assert defs["compute_area"]["correct"] and defs["compute_area"]["answer"].startswith("shapes/geometry.py:")
    assert defs["render_report"]["correct"] and defs["render_report"]["answer"].startswith("shapes/report.py:")
    callers = next(q for q in res["queries"] if q["kind"] == "callers")
    assert callers["correct"]
    assert any("render_report" in c for c in callers["answer"])
    assert res["all_queries_correct"] is True
    assert res["repeat_p50_ms"] > 0

    # 3. Errata patch changes the answer with 0 stale hits; base blocks really got shadowed
    er = res["errata"]
    assert er["applied"] is True
    assert sorted(er["files_patched"]) == ["shapes/geometry.py", "shapes/report.py"]
    assert er["tombstoned_blocks"] > 0
    assert er["new_answer_ok"] is True and er["new_answer"].startswith("shapes/geometry.py:")
    assert er["stale_hits"] == 0, er["stale_detail"]

    # 4. Rollback restores the original answer
    assert er["rollback_ok"] is True

    # 5. Tampering is detected (on-disk image, saved layer, in-memory BlockJack entry)
    tp = res["tamper"]
    assert tp["image"]["rejected_verify"] and tp["image"]["rejected_mount"] and tp["image"]["restored_ok"]
    assert tp["layer"]["reload_ok"] and tp["layer"]["rejected"]
    assert tp["blockjack"]["rejected"] and tp["blockjack"]["fault_class"] == "block_table_bitflip_or_tamper"
    assert tp["blockjack"]["n_entries"] == res["n_blocks"]

    assert res["ok"] is True


def test_demo_cli_gpu_dry_run_wiring_zero_pytorch(fixture_repo: Path, tmp_path: Path):
    out_json = tmp_path / "demo.json"
    code = textwrap.dedent(
        f"""
        from kvhawk.cli import main
        try:
            main(["demo", {str(fixture_repo)!r}, "--symbol", "ShapeRegistry", "--symbol", "compute_area",
                  "--callers-of", "compute_area", "--rename", "compute_area:compute_surface", "--repeats", "2",
                  "--no-color", "--gpu", "--backend", "hf", "--dry-run", "--model", "google/gemma-4-E2B-it",
                  "--max-new-tokens", "7", "--gpu-device", "cuda:1", "--json", {str(out_json)!r}])
        except SystemExit as e:
            assert e.code == 0, e.code
        leaked = [m for m in ("torch", "triton", "transformers") if m in sys.modules]
        assert not leaked, leaked
        print("DRY_RUN_DONE")
        """
    )
    proc = _run_blocked(code)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DRY_RUN_DONE" in proc.stdout
    assert "DRY RUN (no torch imported)" in proc.stdout
    assert "[6] Tier B (GPU)" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    tb = data["tier_b"]
    assert tb["dry_run"] is True
    assert tb["model_id"] == "google/gemma-4-E2B-it"
    assert tb["device"] == "cuda:1"
    assert tb["max_new_tokens"] == 7
    assert tb["context_block_ids"], "plan must carry retrieved context blocks"
    assert "shapes/geometry.py" in tb["context_files"]
    assert any("ShapeRegistry" in q for q in tb["questions"])
    assert any("compute_area" in q for q in tb["questions"])
    assert data["tier_a"]["ok"] is True


def test_build_gpu_plan_budget_and_dedupe():
    from kvhawk.demo import build_gpu_plan

    hits = [
        {"block_id": 1, "rel_path": "a.py", "line_start": 1, "text": "x" * 100},
        {"block_id": 1, "rel_path": "a.py", "line_start": 1, "text": "x" * 100},
        {"block_id": 2, "rel_path": "b.py", "line_start": 5, "text": "y" * 100},
        {"block_id": 3, "rel_path": "c.py", "line_start": 9, "text": "z" * 5000},
    ]
    plan = build_gpu_plan(hits, ["q1?", "q2?"], model_id="m", max_context_chars=1000, max_new_tokens=3, device="cuda:0")
    assert plan["context_block_ids"] == [1, 2]
    assert plan["context_files"] == ["a.py", "b.py"]
    assert plan["questions"] == ["q1?", "q2?"]
    assert plan["shared_prefix"].count("REPOSITORY EXCERPTS") == 1
    assert (plan["model_id"], plan["device"], plan["max_new_tokens"]) == ("m", "cuda:0", 3)


def test_demo_argparse_wiring():
    import argparse

    from kvhawk.demo import DEFAULT_GPU_MODEL, add_demo_arguments

    ap = argparse.ArgumentParser()
    add_demo_arguments(ap)
    a = ap.parse_args([])
    assert a.repo is None and a.gpu is False and a.dry_run is False and a.mode == "lexical"
    assert a.model is None and a.backend == "3bit" and DEFAULT_GPU_MODEL == "google/gemma-4-E2B-it"
    assert a.segment_tokens == 4096 and a.left_ctx == 256 and a.hypic_seam_window == 0
    b = ap.parse_args(["some/repo", "--gpu", "--dry-run", "--model", "x/y", "--rename", "a:b", "--symbol", "S"])
    assert (b.repo, b.gpu, b.dry_run, b.model, b.rename, b.symbol) == ("some/repo", True, True, "x/y", "a:b", ["S"])


def test_demo_default_target_runs_zero_pytorch():
    """`kvhawk demo` with no args mounts the installed kvhawk package source and passes every check."""
    code = textwrap.dedent(
        """
        from kvhawk.cli import main
        try:
            main(["demo", "--no-color", "--repeats", "2"])
        except SystemExit as e:
            assert e.code == 0, e.code
        leaked = [m for m in ("torch", "triton", "transformers") if m in sys.modules]
        assert not leaked, leaked
        """
    )
    proc = _run_blocked(code, timeout=600)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL CHECKS PASSED" in proc.stdout
    assert "stale hits = 0" in proc.stdout
    assert "Caveat:" in proc.stdout


def test_demo_cli_gpu_3bit_dry_run_zero_pytorch(fixture_repo: Path, tmp_path: Path):
    """`--gpu --dry-run` defaults to the 3-bit .kvimage backend on 26B-A4B and builds a graded plan with zero torch."""
    out_json = tmp_path / "demo3.json"
    code = textwrap.dedent(
        f"""
        import kvhawk, kvhawk.demo_tierb_3bit
        from kvhawk.cli import main
        try:
            main(["demo", {str(fixture_repo)!r}, "--symbol", "ShapeRegistry", "--symbol", "compute_area",
                  "--symbol", "render_report", "--callers-of", "compute_area", "--rename", "compute_area:compute_surface",
                  "--repeats", "2", "--no-color", "--gpu", "--dry-run", "--tail-tokens", "64", "--json", {str(out_json)!r}])
        except SystemExit as e:
            assert e.code == 0, e.code
        leaked = [m for m in ("torch", "triton", "transformers") if m in sys.modules]
        assert not leaked, leaked
        print("DRY3_DONE")
        """
    )
    proc = _run_blocked(code)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DRY3_DONE" in proc.stdout
    assert "DRY RUN (no torch imported): backend=3bit model=google/gemma-4-26B-A4B-it" in proc.stdout
    assert "3-bit pre-RoPE paged .kvimage" in proc.stdout
    tb = json.loads(out_json.read_text(encoding="utf-8"))["tier_b"]
    assert tb["dry_run"] is True and tb["backend"] == "3bit" and tb["k_codec_mode"] == "pure3b_lloyd_max"
    assert tb["model_id"] == "google/gemma-4-26B-A4B-it"
    kinds = [q["kind"] for q in tb["questions"]]
    assert kinds == ["def", "def", "def", "callers"]
    assert tb["questions"][0]["truth_files"] == ["shapes/geometry.py"]
    assert tb["questions"][2]["truth_files"] == ["shapes/report.py"]
    assert "render_report" in tb["questions"][3]["truth_funcs"]
    assert any("<answer q" in b for b in tb["block_index"])
    # answer-bearing blocks are never placed in the live tail
    assert not any("[tail]" in b and "<answer" in b for b in tb["block_index"])


def test_3bit_grading_and_chunking():
    from kvhawk.demo_tierb_3bit import chunk_file, find_callers, grade_answer

    q_def = {"kind": "def", "truth_files": ["kvhawk/images.py"]}
    assert grade_answer(q_def, "`KVImageStore` is defined in images.py.")
    assert not grade_answer(q_def, "It is defined in workspace.py.")
    q_call = {"kind": "callers", "truth_funcs": ["export_image", "_cmd_verify"]}
    assert grade_answer(q_call, "export_image in images.py calls it.")
    assert not grade_answer(q_call, "verify_image is defined in images.py")
    src = "import os\n\n" + "".join(f"def f{i}(x):\n    return verify_image(x) + {i}\n\n" for i in range(80))
    blocks = chunk_file("pkg/m.py", src, max_chars=400)
    assert len(blocks) > 3 and all(b["text"].startswith("# FILE: pkg/m.py (lines ") for b in blocks)
    assert blocks[0]["line_start"] == 1 and blocks[-1]["line_end"] == len(src.splitlines())
    sites = find_callers([("pkg/m.py", src + "def verify_image(x):\n    return x\n")], "verify_image")
    assert len(sites) == 80 and sites[0]["func"] == "f0"


def test_3bit_4k_segment_hypic_w32_recompute_budget():
    """4K segments (~8 units at 30K tokens) with HYPIC W_seam=32 repair only ~8 segment seams (< 1% recompute)."""
    from kvhawk.demo_tierb_3bit import group_mint_units
    from kvhawk.hypic_seam_recompute import HYPICSeamConfig, plan_hypic_stitch_layout

    block_toks = [list(range(100 + i * 425, 100 + (i + 1) * 425)) for i in range(71)]
    units_511 = group_mint_units(block_toks, 511)
    units_4k = group_mint_units(block_toks, 4096)
    assert len(units_511) == 71
    assert 7 <= len(units_4k) <= 9
    assert sum(len(u) for u in units_4k) == sum(len(b) for b in block_toks)
    units_4k_body = group_mint_units(block_toks[:69], 4096)
    assert len(units_4k_body) in (7, 8)

    body_spec = [{"ckey": f"u{i}", "toks": u, "doc_pos": i} for i, u in enumerate(units_4k_body)]
    cfg = HYPICSeamConfig(
        seam_window_tokens=32,
        tail_sliding_warmup_tokens=0,
        max_recompute_fraction=0.20,
        live_chunk_boundary_markers=False,
        repair_first_block_seam=True,
        tail_placement_mode="chrono",
        strict_recompute_budget=True,
        keep_repaired_seams_bf16=True,
    )
    hp = plan_hypic_stitch_layout(body_spec, hdr_len=45, config=cfg, auto_clamp_to_budget=True)
    assert hp.seam_recomputed_tokens == len(units_4k_body) * 32
    assert hp.seam_recomputed_tokens <= 256
    assert hp.seam_recomputed_tokens / sum(len(b) for b in block_toks) < 0.01
