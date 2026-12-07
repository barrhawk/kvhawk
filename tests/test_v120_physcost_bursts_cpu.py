"""CPU unit tests for KVHawk v1.2.0 Play 1:
`PhysCostContext` (KVH-254) + `KV-Repurpose` (KVH-257) + `BurstsOutlast` (KVH-260)
+ `kvhawk up` Hybrid Gateway Economics.

Enforces strict `ZERO_TORCH_OK` (zero `torch` or `triton` imports at module load).
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

import kvhawk.hybrid_gateway_economics as hge
from kvhawk.hybrid_gateway_economics import (
    DEFAULT_BF16_BYTES_PER_TOKEN,
    DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN,
    BurstAdmissionController,
    BurstTrafficConfig,
    GatewayConfig,
    HybridGatewayConfig,
    HybridGatewayLauncher,
    PhysCostLedger,
    PricingProfile,
    TaskAccountingRecord,
    build_hybrid_gateway_routes,
    detect_gateway_hardware,
    percentile_linear,
    simulate_bursts_outlast,
)


def test_zero_torch_ok_on_import() -> None:
    """STRICT ZERO_TORCH_OK: importing `hybrid_gateway_economics` must never load torch/triton."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    # Also verify in a completely fresh subprocess to rule out prior test side-effects
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, kvhawk.hybrid_gateway_economics as m; "
                "assert 'torch' not in sys.modules, 'torch leaked!'; "
                "assert 'triton' not in sys.modules, 'triton leaked!'; "
                "assert 'transformers' not in sys.modules, 'transformers leaked!'; "
                "print('ZERO_TORCH_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_percentile_linear_exact() -> None:
    assert percentile_linear([], 50.0) == 0.0
    assert percentile_linear([42.0], 95.0) == 42.0
    assert math.isclose(percentile_linear([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)
    assert math.isclose(percentile_linear([10.0, 20.0, 30.0, 40.0], 95.0), 38.5)
    with pytest.raises(ValueError):
        percentile_linear([1.0, 2.0], 101.0)


def test_bursts_outlast_bf16_thrashes_while_kvhawk_3bit_absorbs() -> None:
    """Under bounded VRAM (768 MiB), Stock BF16 (57,344 B/tok) evicts & degrades post-burst;
    KVHawk 3-bit (11,200 B/tok, 5.12x) absorbs the exact same burst with 0 evictions."""
    cfg = BurstTrafficConfig(
        vram_budget_bytes=768 * 1024 * 1024,  # 768 MiB: holds ~2.6 BF16 5K-tok repos, ~13.7 3-bit repos
        bf16_bytes_per_token=DEFAULT_BF16_BYTES_PER_TOKEN,
        kvimage_3bit_bytes_per_token=DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN,
        tokens_per_repo=5_000,
        primary_repos=2,
        burst_repos=4,
        pre_burst_turns=6,
        burst_turns=6,
        post_burst_turns=8,
        mutated_post_burst_turns=4,
    )
    assert math.isclose(cfg.compression_ratio, 5.12, rel_tol=1e-6)

    res = simulate_bursts_outlast(cfg)
    stock = res["stock_bf16_prefix"]
    kvhawk = res["kvhawk_3bit_kvimage"]
    comp = res["comparison"]

    # Stock BF16 must suffer evictions and persistent post-burst tail degradation
    assert stock["eviction_count"] >= 4
    assert stock["eviction_thrash_rate"] > 0.0
    assert stock["post_burst"]["ttft_p95_ms"] > stock["pre_burst"]["ttft_p95_ms"] * 5.0
    assert stock["persistent_tail_degradation_ratio"] > 5.0
    assert stock["recovery_turns"] >= 2

    # KVHawk 3-bit absorbs the exact same burst with 0 capacity evictions and fast post-burst p95
    assert kvhawk["eviction_count"] == 0
    assert kvhawk["eviction_thrash_rate"] == 0.0
    assert kvhawk["kvlayer_delta_count"] == 4
    assert kvhawk["full_reprefill_count"] == 0
    assert kvhawk["peak_vram_gib"] < stock["peak_vram_gib"]
    assert comp["evictions_eliminated"] == stock["eviction_count"]
    assert comp["post_burst_p95_speedup"] > 2.0


def test_burst_admission_controller_measured_gpu_injection() -> None:
    """Controller accepts real measured GPU TTFTs cleanly without overriding them."""
    ctrl = BurstAdmissionController(
        policy="kvhawk_3bit_kvimage",
        vram_budget_bytes=512 * 1024 * 1024,
    )
    t1 = ctrl.admit_or_access(workspace_id="ws0", num_tokens=4000, phase="pre_burst", measured_ttft_ms=88.5)
    t2 = ctrl.admit_or_access(workspace_id="ws1", num_tokens=4000, phase="burst", measured_ttft_ms=91.0)
    t3 = ctrl.admit_or_access(
        workspace_id="ws0", num_tokens=4000, phase="post_burst", mutation_applied=True, measured_ttft_ms=102.0
    )
    assert t1.ttft_ms == 88.5
    assert t2.ttft_ms == 91.0
    assert t3.ttft_ms == 102.0
    assert t3.kvlayer_delta_applied is True
    rep = ctrl.summarize()
    assert rep.eviction_count == 0
    assert rep.pre_burst.ttft_p50_ms == 88.5
    assert rep.post_burst.ttft_p50_ms == 102.0
    assert rep.to_dict(include_traces=True)["traces"][2]["kvlayer_delta_applied"] is True


def test_physcost_ledger_quality_constrained_accounting() -> None:
    """PhysCostContext (KVH-254) + KV-Repurpose (KVH-257) exact economics & stale-error accounting."""
    pricing = PricingProfile(
        cloud_price_per_1m_in_usd=3.00,
        cloud_price_per_1m_out_usd=15.00,
        local_gpu_usd_per_hour=0.80,
        electricity_usd_per_kwh=0.15,
        gpu_tdp_watts=72.0,
    )
    ledger = PhysCostLedger(pricing=pricing)

    # Arm 1: Full-context cloud baseline (2 tasks, 5000 input tokens each routed to cloud)
    for i in range(2):
        ledger.record(
            TaskAccountingRecord(
                task_id=f"t{i}",
                arm="arm1_full_context",
                phase="pre_burst",
                workspace_id="ws0",
                task_kind="qa",
                total_context_tokens=5000,
                cloud_input_tokens_routed=5000,
                cloud_output_tokens=64,
                local_kvimage_tokens_offloaded=0,
                repurposed_prefix=False,
                cache_hit=False,
                mutation_applied=(i == 1),
                stale_code_error=False,
                task_correct=True,
                ttft_ms=650.0,
                total_latency_ms=1200.0,
                vram_gib=15.2,
                gpu_power_watts=68.0,
            )
        )

    # Arm 3: KVHawk 3-bit hybrid gateway (offloads 5000 tokens to local .kvimage, 0 cloud tokens, 0 stale)
    for i in range(2):
        ledger.record(
            TaskAccountingRecord(
                task_id=f"t{i}",
                arm="arm3_kvhawk_3bit",
                phase="pre_burst",
                workspace_id="ws0",
                task_kind="qa",
                total_context_tokens=5000,
                cloud_input_tokens_routed=0,
                cloud_output_tokens=0,
                local_kvimage_tokens_offloaded=5000,
                repurposed_prefix=True,
                cache_hit=True,
                mutation_applied=(i == 1),
                stale_code_error=False,
                task_correct=True,
                ttft_ms=110.0,
                total_latency_ms=520.0,
                vram_gib=14.6,
                gpu_power_watts=62.0,
                amortized_mint_ms=45.0,
            )
        )

    s1 = ledger.summarize_arm("arm1_full_context")
    s3 = ledger.summarize_arm("arm3_kvhawk_3bit")
    cmp = ledger.compare_arms("arm1_full_context", "arm3_kvhawk_3bit")

    assert s1["accuracy_pct"] == 100.0
    assert s3["accuracy_pct"] == 100.0
    assert s3["stale_code_errors"] == 0
    assert s3["cloud_token_cut_pct"] == 100.0
    assert s3["repurpose_hit_rate_pct"] == 100.0
    assert s3["repurpose_amortization_factor"] == 2.0
    assert s3["cost_per_task_usd"] < s1["cost_per_task_usd"]
    assert s3["mean_energy_joules_per_task"] < s1["mean_energy_joules_per_task"]
    assert cmp["valid"] is True
    assert cmp["cost_per_task_savings_pct"] > 90.0
    assert cmp["ttft_p50_speedup"] > 5.0


def test_kvhawk_up_hybrid_gateway_config_and_live_loopback(tmp_path: Path) -> None:
    """Verify `HybridGatewayConfig`, `GatewayConfig` bridge, hardware probe, routes, and live loopback."""
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "app.py").write_text("def compute_delta(x: int) -> int:\n    return x * 2\n", encoding="utf-8")

    hw = detect_gateway_hardware()
    assert "recommended_profile" in hw
    assert "cpu_count" in hw and hw["cpu_count"] >= 1

    cfg = HybridGatewayConfig(
        repo_path=str(repo),
        host="127.0.0.1",
        port=0,  # ephemeral port
        gateway_mode="managed_hybrid",
        watch=False,
    )
    gw_cfg = cfg.to_gateway_config()
    assert isinstance(gw_cfg, GatewayConfig)
    assert gw_cfg.mode == "managed_hybrid"

    routes = build_hybrid_gateway_routes(cfg, bound_port=8742)
    assert routes["openai_compat"]["base_url"] == "http://127.0.0.1:8742/v1"
    assert routes["mcp"]["command"] == "kvhawk-mcp"

    launcher = HybridGatewayLauncher(cfg)
    try:
        info = launcher.start()
        assert info["ok"] is True
        check = launcher.self_check()
        assert check["ok"] is True
        assert check["health_status"] == 200
        snap = launcher.economics_snapshot()
        assert "ledger" in snap and "burst_controller" in snap
    finally:
        launcher.stop()

    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
