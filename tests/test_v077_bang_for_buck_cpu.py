"""v0.7.7 Bang-for-Buck Speed Sprint — Strict Zero-PyTorch CPU Unit & Parity Tests.

Verifies under a strict `sys.meta_path` blocker forbidding `torch`, `triton`, and `transformers`:
  1. Zero-PyTorch default across `kvhawk`, `kvhawk.demo_tierb_3bit`, `kvhawk.gpu_live_backend`,
     `kvhawk.dual_kv_paging`, `kvhawk.w4a16_cache_manifest`, and `eval_v077_bang_for_buck_l4`.
  2. Upgrade #1 cached-tail mount plan/config (`plan_cached_tail_mount` + `Live3BitRepoServer` dry-run).
  3. Upgrade #5 W4A16 packed checkpoint manifest & SHA-256 roundtrip + tamper/preset rejection.
  4. Upgrade #3a `DualKV3BitImage.open(..., verify_once=True)` + `BlockJackMACGuard` + invalidation on swap.
  5. `eval_v077_bang_for_buck_l4.py --dry-run-cpu` end-to-end.
  6. Live L4 report JSON-vs-MD exact parity (`results/v077_bang_for_buck_report.json` vs `results/V077_BANG_FOR_BUCK_REPORT.md`).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = REPO_ROOT / "benchmarks" / "v077" / "eval_v077_bang_for_buck_l4.py"
REPORT_JSON_PATH = REPO_ROOT / "results" / "v077_bang_for_buck_report.json"
REPORT_MD_PATH = REPO_ROOT / "results" / "V077_BANG_FOR_BUCK_REPORT.md"


class _BlockHeavyMLImports:
    """Strict `sys.meta_path` finder that raises ImportError on torch/triton/transformers."""

    BLOCKED = ("torch", "triton", "transformers")

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        top = fullname.split(".", 1)[0]
        if top in self.BLOCKED:
            raise ImportError(f"Zero-PyTorch gate blocked import of {fullname!r}")
        return None


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("eval_v077_bang_for_buck_l4", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zero_pytorch_default_strict_subprocess() -> None:
    """Verify importing all v0.7.7 modules never touches torch/triton/transformers."""
    code = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('torch', 'triton', 'transformers'):\n"
        "            raise ImportError(f'blocked {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import kvhawk\n"
        "import kvhawk.demo_tierb_3bit\n"
        "import kvhawk.gpu_live_backend\n"
        "import kvhawk.dual_kv_paging\n"
        "import kvhawk.w4a16_cache_manifest\n"
        "for bad in ('torch', 'triton', 'transformers'):\n"
        "    assert bad not in sys.modules, f'unexpected {bad} in sys.modules'\n"
        "print('ZERO_PYTORCH_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_PYTORCH_OK" in proc.stdout


def test_upgrade1_cached_tail_plan_and_live_server_config(tmp_path: Path) -> None:
    """Verify cached-tail mount plan accounting and `Live3BitRepoServer` dry-run wiring."""
    blocker = _BlockHeavyMLImports()
    sys.meta_path.insert(0, blocker)
    try:
        from kvhawk.demo_tierb_3bit import build_3bit_plan, plan_cached_tail_mount
        from kvhawk.gpu_live_backend import Live3BitRepoConfig, Live3BitRepoServer

        plan = build_3bit_plan(
            REPO_ROOT,
            ["KVImageStore", "BlockJackMACGuard", "SymbolGraphIndex"],
            "verify_image",
        )
        cached = plan_cached_tail_mount(plan, cache_tail_on_mount=True)
        uncached = plan_cached_tail_mount(plan, cache_tail_on_mount=False)

        assert cached["cache_tail_on_mount"] is True
        assert cached["n_tail_tokens"] > 0
        assert cached["per_query_recomputed_tail_tokens"] == 0
        assert cached["snapshot_sliding_layers"] == 25
        assert cached["snapshot_global_layers"] == 5
        assert cached["snapshot_est_mib"] > 0.0

        assert uncached["cache_tail_on_mount"] is False
        assert uncached["per_query_recomputed_tail_tokens"] == cached["n_tail_tokens"]
        assert uncached["snapshot_est_mib"] == 0.0

        # Live3BitRepoServer dry-run config & telemetry
        (tmp_path / "app.py").write_text("def hello():\n    return 42\n", encoding="utf-8")
        cache_dir = tmp_path / "w4_cache"
        cfg = Live3BitRepoConfig(
            cache_tail_on_mount=True,
            w4a16_cache_dir=str(cache_dir),
            dry_run=True,
        )
        srv = Live3BitRepoServer(tmp_path, config=cfg)
        mint_info = srv.mint_initial()
        assert mint_info["ok"] is True
        assert mint_info["cache_tail_on_mount"] is True
        assert mint_info["w4a16_cache_dir"] == str(cache_dir)
        st = srv.stats()
        assert st["cache_tail_on_mount"] is True
        assert st["w4a16_cache_dir"] == str(cache_dir)
        srv.close()
    finally:
        sys.meta_path.remove(blocker)


def test_upgrade5_w4a16_manifest_sha_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    """Verify W4A16 packed checkpoint manifest/SHA roundtrip + preset/size/SHA tamper rejection."""
    blocker = _BlockHeavyMLImports()
    sys.meta_path.insert(0, blocker)
    try:
        from kvhawk.w4a16_cache_manifest import (
            W4A16_CHECKPOINT_SCHEMA,
            build_w4a16_cache_manifest,
            read_and_validate_w4a16_cache_manifest,
            sha256_file,
            write_w4a16_cache_manifest,
        )

        cdir = tmp_path / "w4a16_ckpt"
        cdir.mkdir()
        s0 = cdir / "w4a16_shard_0000.safetensors"
        s1 = cdir / "w4a16_shard_0001.safetensors"
        s0.write_bytes(b"SHARD0_PACKED_INT4_PAYLOAD" * 64)
        s1.write_bytes(b"SHARD1_PACKED_INT4_PAYLOAD" * 64)

        meta = {
            "model_id": "google/gemma-4-26B-A4B-it",
            "group_size": 128,
            "quant_attn_shared": True,
            "lm_head_bits": 8,
            "tied_lm_head": False,
            "dtype": "torch.bfloat16",
        }
        shards = [
            {"filename": s0.name, "sha256": sha256_file(s0), "nbytes": s0.stat().st_size, "n_tensors": 12},
            {"filename": s1.name, "sha256": sha256_file(s1), "nbytes": s1.stat().st_size, "n_tensors": 10},
        ]
        man = build_w4a16_cache_manifest(
            meta=meta,
            shards=shards,
            w4a16_linears=[{"path": "model.layers.0.self_attn.q_proj", "in_features": 2816, "out_features": 2048, "group_size": 128, "bias": False}],
            w8a16_lm_head={"in_features": 2816, "out_features": 262144, "bias": False},
            tied_lm_head=False,
            tensor_count=22,
            total_bytes=s0.stat().st_size + s1.stat().st_size,
        )
        assert man["schema"] == W4A16_CHECKPOINT_SCHEMA
        write_w4a16_cache_manifest(cdir, man)

        # 1. Clean validation passes (with SHA-256)
        loaded = read_and_validate_w4a16_cache_manifest(cdir, expected_meta=meta, verify_sha256=True)
        assert loaded["content_sha256"] == man["content_sha256"]
        assert loaded["tensor_count"] == 22

        # 2. Preset mismatch rejected
        bad_meta = dict(meta, tied_lm_head=True)
        with pytest.raises(ValueError, match="preset mismatch"):
            read_and_validate_w4a16_cache_manifest(cdir, expected_meta=bad_meta, verify_sha256=False)

        # 3. 1-byte tamper rejected under verify_sha256=True
        raw = bytearray(s1.read_bytes())
        raw[0] ^= 0x01
        s1.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            read_and_validate_w4a16_cache_manifest(cdir, expected_meta=meta, verify_sha256=True)

        # 4. Size truncation rejected even under fast verify_sha256=False
        s1.write_bytes(bytes(raw[:-4]))
        with pytest.raises(ValueError, match="size mismatch"):
            read_and_validate_w4a16_cache_manifest(cdir, expected_meta=meta, verify_sha256=False)
    finally:
        sys.meta_path.remove(blocker)


def test_upgrade3a_dual_kv_verify_once_and_blockjack_cpu(tmp_path: Path) -> None:
    """Verify `DualKV3BitImage.open(..., verify_once=True)`, `BlockJackMACGuard`, and swap invalidation."""
    blocker = _BlockHeavyMLImports()
    sys.meta_path.insert(0, blocker)
    try:
        from kvhawk.dual_kv_paging import DualKV3BitCodec, DualKV3BitImage, DualKVGeometry
        from kvhawk.kv_block_guard import BlockJackFaultError, BlockJackMACGuard

        geom = DualKVGeometry(model_id="qwen-test", num_layers=2, num_kv_heads=2, head_dim=16, rotary_dim=16)
        codec = DualKV3BitCodec(geom.head_dim, num_layers=geom.num_layers, base_seed=42)
        rng = np.random.default_rng(123)

        def _make_seg(n_tok: int):
            ki = np.zeros((geom.num_layers, geom.num_kv_heads, n_tok, geom.packed_dim_bytes), dtype=np.uint8)
            kn = np.ones((geom.num_layers, geom.num_kv_heads, n_tok), dtype=np.float16)
            vi = np.zeros_like(ki)
            vn = np.ones_like(kn)
            for li in range(geom.num_layers):
                kx = rng.standard_normal((geom.num_kv_heads, n_tok, geom.head_dim)).astype(np.float32)
                vx = rng.standard_normal((geom.num_kv_heads, n_tok, geom.head_dim)).astype(np.float32)
                ki[li], kn[li] = codec.encode_np(kx, layer_idx=li, kind="k")
                vi[li], vn[li] = codec.encode_np(vx, layer_idx=li, kind="v")
            return ki, kn, vi, vn

        img_dir = tmp_path / "dual_img"
        img = DualKV3BitImage(img_dir, geometry=geom, codec_fingerprint=codec.fingerprint(), base_seed=42)
        ki0, kn0, vi0, vn0 = _make_seg(8)
        img.write_segment(seg_id="s0", rel_path="a.py", k_idx=ki0, k_norm=kn0, v_idx=vi0, v_norm=vn0)
        img.save_manifest()

        # open(verify=False) is NOT sha256 verified
        img_unv = DualKV3BitImage.open(img_dir, verify=False)
        assert img_unv.is_sha256_verified is False

        # open(verify_once=True) verifies once and sets is_sha256_verified
        img_vo = DualKV3BitImage.open(img_dir, verify_once=True)
        assert img_vo.is_sha256_verified is True
        assert img_vo.verify_once_ms >= 0.0

        # BlockJack binding + verification + tamper detection
        guard = BlockJackMACGuard()
        guard.register_tenant("t1", b"v077-dual-kv-test-key-32-bytes!!")
        img_vo.bind_blockjack_guard(guard, "t1")
        assert img_vo.verify_blockjack_guard(guard, "t1") == 1

        # 1-bit pointer flip caught
        entry0 = guard._block_table[("t1", 0)]
        with pytest.raises(BlockJackFaultError):
            guard.verify_entry(
                tenant_id="t1",
                slab_id=entry0.slab_id,
                data_ptr=entry0.data_ptr ^ 1,
                seq_len=entry0.seq_len,
                generation_id=entry0.generation_id,
                mac=entry0.mac,
                logical_block_id=0,
            )

        # swap_segment invalidates is_sha256_verified until re-verified
        ki2, kn2, vi2, vn2 = _make_seg(8)
        img_vo.swap_segment(0, k_idx=ki2, k_norm=kn2, v_idx=vi2, v_norm=vn2, blockjack_guard=guard, tenant_id="t1")
        assert img_vo.is_sha256_verified is False
        img_vo.verify_all_sha256()
        assert img_vo.is_sha256_verified is True
        assert img_vo.verify_blockjack_guard(guard, "t1") == 1
    finally:
        sys.meta_path.remove(blocker)


def test_benchmark_dry_run_cpu() -> None:
    """Verify `eval_v077_bang_for_buck_l4.py --dry-run-cpu` succeeds with zero PyTorch."""
    blocker = _BlockHeavyMLImports()
    sys.meta_path.insert(0, blocker)
    try:
        mod = _load_bench_module()
        res = mod.run_dry_run_cpu(REPO_ROOT)
        assert res["dry_run"] is True
        assert res["upgrade5_w4a16_cache_manifest_ok"] is True
        assert res["upgrade3a_dual_kv_verify_once_ok"] is True
        assert res["upgrade1_cached_tail_plan"]["cached"]["per_query_recomputed_tail_tokens"] == 0
        assert res["upgrade1_cached_tail_plan"]["n_questions"] == 4
    finally:
        sys.meta_path.remove(blocker)


def test_live_l4_report_json_vs_md_parity() -> None:
    """Verify `results/v077_bang_for_buck_report.json` and `V077_BANG_FOR_BUCK_REPORT.md` match exactly."""
    if not REPORT_JSON_PATH.is_file() or not REPORT_MD_PATH.is_file():
        pytest.skip("Live L4 v0.7.7 report not yet generated")

    blocker = _BlockHeavyMLImports()
    sys.meta_path.insert(0, blocker)
    try:
        mod = _load_bench_module()
        data = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
        md_actual = REPORT_MD_PATH.read_text(encoding="utf-8")
        md_rendered = mod.render_markdown_report(data)
        assert md_actual == md_rendered, "Markdown report drifted from JSON report!"

        assert data["dry_run"] is False
        u5 = data["upgrade5_w4a16_cold_boot"]
        u1 = data["upgrade1_cached_tail_3bit"]
        u3 = data["upgrade3a_dual_kv_pinned"]

        # Exactness gates
        assert u5["max_abs_logit_diff"] == 0.0
        assert u5["argmax_match"] is True
        assert u5["cold_boot_speedup"] > 1.0

        assert u1["parity"]["first_token_match"] == u1["n_questions"]
        assert u1["parity"]["min_logit_cosine"] >= 0.995
        assert u1["cached"]["pass"] == u1["uncached"]["pass"]
        assert u1["ttft_speedup_vs_uncached"] > 1.0

        assert u3["pinned"]["first_token_match_vs_bf16"] == u3["n_questions"]
        assert u3["max_abs_logit_diff_vs_legacy"] == 0.0
        assert u3["page_in_speedup"] > 1.0
    finally:
        sys.meta_path.remove(blocker)
