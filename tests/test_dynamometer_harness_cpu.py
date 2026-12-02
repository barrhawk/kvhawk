"""Zero-PyTorch CPU unit tests for the Standalone Engine-Agnostic Dynamometer Harness."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.dynamometer.harness import (  # noqa: E402
    DEFAULT_SUITES_DIR,
    RetrievalResponse,
    content_stems_4char,
    evaluate_gate_a,
    evaluate_gate_b,
    evaluate_gate_c_class_b,
    evaluate_gate_d,
    format_latency_stats,
    load_verified_suite,
    normalize_answer,
    verify_frozen_manifests,
)


def test_harness_zero_kvhawk_and_zero_torch_imports_and_clean_cli() -> None:
    """Harness module must be strictly engine-agnostic and CLI must emit zero RuntimeWarnings."""
    code = (
        f"import sys; sys.path.insert(0, {str(_ROOT)!r}); "
        "import benchmarks.dynamometer as d; "
        "assert hasattr(d, 'evaluate_gate_d'); "
        "assert 'kvhawk' not in sys.modules, 'kvhawk leaked!'; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "OK"

    for mod in ("benchmarks.dynamometer.harness", "benchmarks.dynamometer"):
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-m", mod, "--verify-manifests"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mod} failed: stderr={proc.stderr!r}"
        payload = json.loads(proc.stdout)
        assert payload["manifest_status"] == "OK"
        assert payload["gate_c_zero_stem_verified"] == 30
        assert payload["gate_d_overrides_verified"] == 12


def test_frozen_manifests_verify_and_detect_tampering_and_traversal(tmp_path: Path) -> None:
    """verify_frozen_manifests verifies all 4 suites, handles binary * prefix, and blocks tampering/traversal."""
    verified = verify_frozen_manifests(DEFAULT_SUITES_DIR)
    assert set(verified.keys()) == {
        "gate_a_code_1b_suite.json",
        "gate_b_qa_1b_suite.json",
        "gate_c_fineweb_matched_prose_suite.json",
        "gate_d_kvlayer_override_suite.json",
    }

    # Copy suites to tmp_path and test sha256sum binary-mode '*' prefix acceptance
    suites_copy = tmp_path / "suites"
    shutil.copytree(DEFAULT_SUITES_DIR, suites_copy)
    manifest_p = suites_copy / "MANIFEST.sha256"
    manifest_p.write_text(
        "\n".join(
            f"{ln.split()[0]} *{ln.split()[-1]}"
            for ln in manifest_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ) + "\n",
        encoding="utf-8",
    )
    assert len(verify_frozen_manifests(suites_copy)) == 4

    # Path traversal must be rejected
    bad_dir = tmp_path / "bad_trav"
    bad_dir.mkdir()
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    (bad_dir / "MANIFEST.sha256").write_text(f"{'a' * 64}  ../outside.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes suites_dir"):
        verify_frozen_manifests(bad_dir)

    # Tamper 1 byte -> must raise ValueError
    target = suites_copy / "gate_b_qa_1b_suite.json"
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_frozen_manifests(suites_copy)


def test_frozen_gate_c_real_fineweb_prose_zero_stem_and_unique() -> None:
    """All 30 real FineWeb-Edu textbook probes must have 0 shared 4-char content stems and unique hashes."""
    suite = load_verified_suite("gate_c_fineweb_matched_prose_suite.json")
    probes = suite["matched_real_fineweb_prose"]
    assert len(probes) == 30
    assert len(suite["crossdomain_c_stubs"]) == 25
    seen_sha = set()
    seen_wy = set()
    for pr in probes:
        ov = content_stems_4char(pr["query"]) & content_stems_4char(pr["text"])
        assert not ov, f"Stem overlap in {pr['id']}: {ov}"
        assert pr["sha256"] not in seen_sha
        assert pr["wyhash64"] not in seen_wy
        seen_sha.add(pr["sha256"])
        seen_wy.add(pr["wyhash64"])
        assert pr["tok_len"] >= 180


class _MockRetrievalEngine:
    """Deterministic mock engine to test Gate A scoring, honest misses, overrides, and edge cases."""

    def __init__(self, suite: dict[str, Any], *, drop_class_b_first: bool = True, stale_override: bool = True) -> None:
        self.engine_name = "mock_engine"
        self._suite = suite
        self._drop_class_b_first = drop_class_b_first
        self._stale_override = stale_override
        self._overrides: dict[str, dict[str, Any]] = {}
        self._by_q: dict[str, dict[str, Any]] = {}
        for k in ("class_A_exact", "class_B_zero_stem_nl", "class_C_multihop_ast"):
            for it in suite[k]:
                self._by_q[it["query"]] = it

    def retrieve_stage_a(self, query: str, top_k: int = 96, *, expand_graph: bool = False) -> RetrievalResponse:
        if query in self._by_q:
            it = self._by_q[query]
            if self._drop_class_b_first and it["id"] == self._suite["class_B_zero_stem_nl"][0]["id"]:
                return RetrievalResponse(
                    hits=[{"rel_path": "wrong/distractor.c", "namespace": "other", "text": "x", "score": 0.5}],
                    routed_shards=["other"],
                )
            hits = [{"rel_path": it["target_rel_path"], "namespace": it["target_shard"], "text": "ok", "score": 0.9}]
            if "hop_rel_path" in it:
                hits.append({"rel_path": it["hop_rel_path"], "namespace": it["target_shard"], "text": "hop", "score": 0.8})
            return RetrievalResponse(hits=hits[:top_k], routed_shards=[it["target_shard"]])
        for ov in self._overrides.values():
            if ov["query"] == query:
                hits = [{"rel_path": ov["target_rel_path"], "namespace": ov["target_shard"], "text": ov["override_text"], "score": 0.99}]
                if self._stale_override:
                    hits.append({"rel_path": ov["target_rel_path"], "namespace": ov["target_shard"], "text": "stale base text", "score": 0.5})
                return RetrievalResponse(hits=hits[:top_k])
        return RetrievalResponse(hits=[], abstained=True)

    def select_top_k(
        self,
        query: str,
        *,
        candidate_blocks: int = 48,
        max_selected: int = 5,
        expand_graph: bool = True,
        tau_abst: float = 0.25,
    ) -> RetrievalResponse:
        resp = self.retrieve_stage_a(query, top_k=max_selected, expand_graph=expand_graph)
        return RetrievalResponse(hits=resp.hits[:max_selected], abstained=(len(resp.hits) == 0))

    def apply_live_overrides(self, overrides: list[dict[str, Any]]) -> dict[str, Any]:
        self._overrides = {ov["id"]: ov for ov in overrides}
        return {"supported": True, "update_ms": 1.0}

    def clear_live_overrides(self) -> None:
        self._overrides = {}

    def drop_cold_caches(self) -> None:
        pass

    def telemetry_snapshot(self) -> dict[str, Any]:
        return {"cpu_rss_gib_zero_torch": 0.25, "nvme_footprint_gb": {"total_gb": 1.0}}


def test_gate_a_and_gate_b_and_gate_c_scoring_edge_cases() -> None:
    """Verify Gate A/B/C deterministic scoring, honest misses, kill flags, and empty/edge inputs."""
    gate_a_suite = load_verified_suite("gate_a_code_1b_suite.json")
    eng = _MockRetrievalEngine(gate_a_suite, drop_class_b_first=True, stale_override=True)
    res_a = evaluate_gate_a(eng, gate_a_suite)
    assert res_a["per_class"]["class_A_exact"]["top5_recall_at_5"] == 1.0
    assert res_a["per_class"]["class_B_zero_stem_nl"]["top5_recall_at_5"] == 0.95
    assert res_a["per_class"]["class_C_multihop_ast"]["multihop_dep_recall"] == 1.0
    assert res_a["per_class"]["class_D_kvlayer_override"]["stale_hits"] == 12
    assert len(res_a["honest_misses"]["retrieval_misses"]) == 1
    assert any("CLASS_D_STALE_HITS" in f for f in res_a["kill_flags"])
    assert res_a["abstention_recall"] == 1.0

    # Gate B: 1 deliberate miss + 7 exact matches (including backtick/whitespace normalization)
    gate_b_suite = load_verified_suite("gate_b_qa_1b_suite.json")

    class _MockQA:
        engine_name = "mock_qa"

        def answer_e2e(self, item: dict[str, Any], *, top_k: int = 64) -> dict[str, Any]:
            pred = "WRONG_VALUE" if item["id"] == gate_b_suite["qa_1b_needles"][0]["id"] else f"`{item['val']}`."
            return {
                "pred": pred,
                "needle_in_top64": True,
                "routed_tokens": 30000,
                "route_ms": 100.0,
                "io_ms": 5.0,
                "context_ms": 15.0,
                "decode_ms": 200.0,
                "e2e_total_ms": 320.0,
                "peak_vram_gib": 9.5,
            }

    res_b = evaluate_gate_b(_MockQA(), gate_b_suite)
    assert res_b["strict_em_count"] == 7
    assert res_b["strict_em_rate"] == 0.875
    assert len(res_b["honest_misses"]) == 1
    assert res_b["honest_misses"][0]["id"] == gate_b_suite["qa_1b_needles"][0]["id"]
    assert res_b["kill_flags"] == []

    # Gate C + empty latency edge case
    assert format_latency_stats([])["p50_ms"] == 0.0
    assert normalize_answer("  `0x0001`; ") == "0x0001"
    res_c = evaluate_gate_c_class_b(
        [
            {"id": "P0", "query": "q0", "l0_hit_at_8": True, "sa_q4_hit_at_96": True, "sa_bin_hit_at_96": False, "fp32_hit_at_96": True, "t15_hit_at_5": True, "t15_rank": 1, "query_ms": 50.0},
            {"id": "P1", "query": "q1", "l0_hit_at_8": True, "sa_q4_hit_at_96": False, "sa_bin_hit_at_96": False, "fp32_hit_at_96": False, "t15_hit_at_5": False, "t15_rank": None, "query_ms": 80.0},
        ],
        column_name="test_col",
        suite_sha256="abc",
        target_sa_r96=0.55,
    )
    assert res_c["stage_a_q4_recall_at_96"] == 0.5
    assert res_c["q4_capture_of_fp32_oracle_count"] == "1/1"
    assert res_c["q4_capture_of_fp32_oracle_rate"] == 1.0
    assert res_c["q4_lift_over_binary_pts"] == 50.0
    assert len(res_c["honest_misses"]) == 1
    assert any("STAGE_A_Q4_R96_BELOW" in f for f in res_c["kill_flags"])

    # Empty suites must raise ValueError rather than returning bogus 0/0 scores
    with pytest.raises(ValueError, match="zero queries"):
        evaluate_gate_b(_MockQA(), {"qa_1b_needles": []})
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_gate_c_class_b([], column_name="empty", suite_sha256="abc")
    with pytest.raises(ValueError, match="zero override items"):
        evaluate_gate_d(eng, {"class_D_kvlayer_override": []})


def test_gate_d_decoupled_cleanup_and_abstention_kill_flags() -> None:
    """Gate D cleans up overrides even on exception; Gate A flags 0% abstention; cold_probe_n=0 skips cold."""
    gate_a_suite = load_verified_suite("gate_a_code_1b_suite.json")
    gate_d_suite = load_verified_suite("gate_d_kvlayer_override_suite.json")
    assert gate_d_suite["class_D_kvlayer_override"] == gate_a_suite["class_D_kvlayer_override"]

    # Decoupled Gate D clean pass
    clean_eng = _MockRetrievalEngine(gate_a_suite, drop_class_b_first=False, stale_override=False)
    res_d = evaluate_gate_d(clean_eng, gate_d_suite)
    assert res_d["override_hit_rate"] == 1.0
    assert res_d["stale_hits"] == 0
    assert res_d["kill_flags"] == []
    assert clean_eng._overrides == {}

    # Gate D must still call clear_live_overrides() if select_top_k explodes mid-loop
    class _ExplodingEngine(_MockRetrievalEngine):
        def select_top_k(self, *args: Any, **kwargs: Any) -> RetrievalResponse:
            raise RuntimeError("boom mid-override")

    boom_eng = _ExplodingEngine(gate_a_suite)
    with pytest.raises(RuntimeError, match="boom mid-override"):
        evaluate_gate_d(boom_eng, gate_d_suite)
    assert boom_eng._overrides == {}, "clear_live_overrides() was skipped after exception!"

    # Gate A must emit ABSTENTION_RECALL_BELOW_0.90 when an engine never abstains, and respect cold_probe_n=0
    class _NeverAbstainEngine(_MockRetrievalEngine):
        def select_top_k(self, query: str, **kwargs: Any) -> RetrievalResponse:
            resp = super().select_top_k(query, **kwargs)
            if not resp.hits:
                return RetrievalResponse(
                    hits=[{"rel_path": "hallucinated.c", "namespace": "other", "text": "noise", "score": 0.9}],
                    abstained=False,
                )
            return resp

    na_eng = _NeverAbstainEngine(gate_a_suite, drop_class_b_first=False, stale_override=False)
    res_na = evaluate_gate_a(na_eng, gate_a_suite, cold_probe_n=0)
    assert res_na["latency_cold_stage_a"]["n"] == 0
    assert res_na["abstention_recall"] == 0.0
    assert any("ABSTENTION_RECALL_BELOW_0.90" in f for f in res_na["kill_flags"])


def test_async_embedder_propagates_producer_exceptions_without_torch() -> None:
    """Producer thread crash in JaxTpuBgeSmallEmbedder must propagate instead of returning np.empty garbage."""
    from benchmarks.dynamometer.jax_tpu_embedder import JaxTpuBgeSmallEmbedder

    # Bypass __init__ (no JAX/TPU needed) and exercise the threaded encode_f32 loop directly
    stub = object.__new__(JaxTpuBgeSmallEmbedder)
    stub.static_batch_size = 8
    stub.max_length = 16
    stub._params_bf16 = None

    def _boom_tok(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("tokenizer blew up")

    stub.tok = _boom_tok  # type: ignore[assignment]
    # Inject lightweight fake jax.numpy module only if jax isn't installed
    fake_jnp = type("FakeJnp", (), {"asarray": staticmethod(lambda x: x)})()
    fake_jax = type("FakeJax", (), {"numpy": fake_jnp})()
    saved_jax = sys.modules.get("jax")
    saved_jnp = sys.modules.get("jax.numpy")
    sys.modules["jax"] = fake_jax  # type: ignore[assignment]
    sys.modules["jax.numpy"] = fake_jnp  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="tokenizer blew up"):
            stub.encode_f32(["hello"] * 80)
    finally:
        if saved_jax is None:
            sys.modules.pop("jax", None)
        else:
            sys.modules["jax"] = saved_jax
        if saved_jnp is None:
            sys.modules.pop("jax.numpy", None)
        else:
            sys.modules["jax.numpy"] = saved_jnp


def test_phase0_report_integrity_and_disclosures() -> None:
    """results/phase0_dynamometer_results.json matches frozen manifests, <= 15 CU cap, and mandatory disclosures."""
    rep = json.loads((_ROOT / "results" / "phase0_dynamometer_results.json").read_text(encoding="utf-8"))
    assert rep["frozen_dynamometer_manifests"] == verify_frozen_manifests(DEFAULT_SUITES_DIR)
    assert rep["cu_ledger"]["phase0_spent_cu"] <= rep["cu_ledger"]["phase0_cap_cu"] <= 15.0
    assert rep["cu_ledger"]["active_sessions"] == 0
    assert any("ABSTENTION_RECALL_BELOW_0.90" in f for f in rep["gate_a_1b_head_to_head"]["incumbent_rrf_static"]["kill_flags"])
    assert any("E2E_P95_ABOVE_1800MS" in f for f in rep["gate_b_1b_e2e_head_to_head"]["kvhawk_3bit_triton_swtail_l4"]["kill_flags"])
    iso = rep["gate_b_1b_e2e_head_to_head"]["same_gpu_l4_post_routing_isolation"]
    assert iso["kvhawk_speedup_vs_same_ctx_bf16_post_route_p50"] > 10.0
    gc_stats = rep["gate_c_class_b_transparent_columns"]["phase0_real_fineweb_matched_prose_186m"]["corpus_stats"]
    assert "oracle_precision_disclosure" in gc_stats
    assert "scale_cap_disclosure" in gc_stats
