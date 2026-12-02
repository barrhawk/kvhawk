"""Zero-PyTorch CPU blocker tests for v0.7.6 Live L4 CUDA Concurrency Soak."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_REPORT = REPO_ROOT / "results" / "v076_live_gpu_soak_report.json"
MD_REPORT = REPO_ROOT / "results" / "V076_LIVE_GPU_SOAK_REPORT.md"


def test_zero_pytorch_default_on_import() -> None:
    """Importing gpu_live_backend and the v0.7.6 soak harness must not import torch/triton/transformers."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    before = {m for m in ("torch", "triton", "transformers") if m in sys.modules}
    importlib.import_module("kvhawk.gpu_live_backend")
    importlib.import_module("benchmarks.v076.eval_live_gpu_soak_l4")
    after = {m for m in ("torch", "triton", "transformers") if m in sys.modules}
    assert after == before, f"Unexpected ML imports triggered on CPU default: {after - before}"


def test_v076_soak_dry_run_cpu(tmp_path: Path) -> None:
    """Full 3-wave concurrent HTTP soak + live disk edits + LSM compaction passes in CPU dry-run mode."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmarks.v076.eval_live_gpu_soak_l4 import SOAK_SCHEMA, run_soak

    out_json = tmp_path / "soak_dry.json"
    out_md = tmp_path / "soak_dry.md"
    rep = run_soak(
        repo_root=REPO_ROOT,
        dry_run=True,
        out_json=out_json,
        out_md=out_md,
    )
    assert rep["schema"] == SOAK_SCHEMA
    assert rep["dry_run"] is True
    assert rep["concurrency"]["total_requests"] == 16
    assert rep["concurrency"]["http_200"] == 16
    assert rep["concurrency"]["http_500"] == 0
    assert rep["concurrency"]["cuda_errors"] == 0
    assert rep["cold_mint"]["n_files"] == 10
    assert rep["live_remint"]["edit1_generation"] == 2
    assert rep["live_remint"]["edit2_generation"] == 3
    assert rep["live_remint"]["edit2_compacted"] is True
    assert rep["live_remint"]["compactions_triggered"] == 1
    # Verify absolute-path normalization did not create duplicate file keys
    assert rep["gpu_backend_stats"]["n_files"] == 10
    assert rep["live_remint"]["edit1_reminted_files"] == ["src/kvhawk/watcher.py"]
    assert rep["live_remint"]["edit2_reminted_files"] == ["src/kvhawk/layers.py"]
    assert out_json.is_file() and out_md.is_file()


def test_live_3bit_repo_server_thread_safety_dry_run(tmp_path: Path) -> None:
    """Concurrent chat, absolute-path incremental re-mint, and stats calls are thread-safe."""
    from kvhawk.gpu_live_backend import Live3BitRepoConfig, Live3BitRepoServer

    f1 = tmp_path / "alpha.py"
    f2 = tmp_path / "beta.py"
    f1.write_text("ALPHA = 1\ndef foo():\n    return ALPHA\n", encoding="utf-8")
    f2.write_text("BETA = 2\ndef bar():\n    return BETA\n", encoding="utf-8")

    srv = Live3BitRepoServer(
        tmp_path,
        config=Live3BitRepoConfig(dry_run=True, compaction_interval=2, use_cuda_graph=False),
    )
    mint = srv.mint_initial()
    assert mint["n_files"] == 2
    assert mint["generation"] == 1

    errors: list[BaseException] = []

    def _chat_worker(idx: int) -> dict:
        return srv.handle_chat_completions(
            {"messages": [{"role": "user", "content": f"What is ALPHA? turn {idx}"}]}
        )

    def _edit_worker(val: int) -> dict:
        f1.write_text(f"ALPHA = {val}\ndef foo():\n    return ALPHA\n", encoding="utf-8")
        return srv.incremental_remint_files([f1])

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = []
        for i in range(12):
            futs.append(pool.submit(_chat_worker, i))
            if i in (2, 5, 8, 10):
                futs.append(pool.submit(_edit_worker, 100 + i))
        for fut in futs:
            try:
                res = fut.result()
                assert isinstance(res, dict)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

    st = srv.stats()
    srv.close()
    assert not errors, f"Thread-safety errors: {errors}"
    assert st["n_files"] == 2, "Absolute path remint must update existing key, not duplicate"
    assert st["chat_requests"] == 12
    assert st["incremental_remints"] == 4
    assert st["compactions_triggered"] == 2
    assert st["pool0_generation"] == 5


def test_v076_live_l4_report_json_md_parity() -> None:
    """Committed live L4 soak JSON and Markdown reports exist, meet soak gates, and match verbatim."""
    assert JSON_REPORT.is_file(), f"Missing {JSON_REPORT}"
    assert MD_REPORT.is_file(), f"Missing {MD_REPORT}"

    rep = json.loads(JSON_REPORT.read_text(encoding="utf-8"))
    md = MD_REPORT.read_text(encoding="utf-8")

    assert rep["schema"] == "kvhawk.v076.live_gpu_soak/v1"
    assert rep["dry_run"] is False
    assert "L4" in rep["hardware"]["gpu_name"]

    mint = rep["cold_mint"]
    conc = rep["concurrency"]
    rem = rep["live_remint"]
    vram = rep["vram_gib"]
    fresh = rep["post_edit_freshness"]

    # Hard soak gates
    assert mint["n_files"] == 10
    assert 24_000 <= mint["n_paged_tokens"] <= 30_000
    assert mint["kv_bytes_per_token"] == pytest.approx(1940.0, abs=0.5)
    assert mint["cuda_graph_mode"] == "cuda_graph"
    assert mint["cuda_graph_capture_ms"] > 0.0
    assert conc["total_requests"] >= 12
    assert conc["http_200"] == conc["total_requests"]
    assert conc["http_500"] == 0
    assert conc["cuda_errors"] == 0
    assert conc["cuda_graph_turns"] == conc["total_requests"]
    assert conc["decode_tok_s_p50"] > 0.0
    assert rem["edit2_compacted"] is True
    assert rem["compactions_triggered"] >= 1
    assert vram["within_limit"] is True
    assert vram["overall_peak_allocated_gib"] <= 18.0
    assert fresh["stale_leaks"] == 0
    assert fresh["passed"] >= 1

    # JSON <-> Markdown verbatim parity checks
    expected_snippets = [
        f"{mint['pure_mint_ms']:.2f} ms",
        f"{mint['kv_bytes_per_token']:.1f} B/tok",
        f"{mint['cuda_graph_capture_ms']:.2f} ms",
        f"{conc['http_200']}/{conc['total_requests']}",
        f"{conc['ttft_p50_ms']:.2f} ms",
        f"{conc['ttft_p95_ms']:.2f} ms",
        f"{conc['decode_tok_s_p50']:.2f} tok/s",
        f"{rem['edit1_remint_ms']:.2f} ms",
        f"{rem['edit2_remint_ms']:.2f} ms",
        f"{vram['overall_peak_allocated_gib']:.3f} GiB",
        f"{fresh['passed']}/{fresh['total']}",
    ]
    for snippet in expected_snippets:
        assert snippet in md, f"Markdown report missing JSON metric snippet: {snippet!r}"
