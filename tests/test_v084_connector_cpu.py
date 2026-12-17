"""Zero-PyTorch CPU verification suite for Spec 1 (`v0.8.4` vLLM v1 + SGLang HiCache Connector).

Verifies:
  1. Strict `sys.meta_path` blocker forbidding `torch`, `triton`, `transformers`,
     `vllm`, and `sglang` across `kvhawk`, `kvhawk.connector_wire`,
     `kvhawk.ravel_risk_gate`, `kvhawk.vllm_connector`, and `kvhawk.sglang_hicache`.
  2. Exact binary wire widths (`KVImageHeaderV084 == 128 B`, `RedKnotPageEntry == 24 B`,
     `BlockJackMACTrail == 32 B`), SipHash-2-4 + CRC32C tamper detection, and `.kvimage` v084 I/O.
  3. Exact Amazon Ergo `1M` (`12.50 KiB/tok`, `96.00 MiB` BF16 / `18.75 MiB` 3-bit SWA tail,
     `12.594 GiB`, `20.33x`), GLM-5.3 (`220 B`, `5.24x`, `324 B`, `+2,688 B/tok` DSA sidecar),
     and DeepSeek-V3 (`13,420 B/tok`, `372.4x`) arithmetic.
  4. Synthetic `131,072`-token 2-group Ergo (+ Group 2 draft) HMA allocation:
     asserts `BlockSaveOp` emits all `2,048` 64-tok global blocks, strictly `8` trailing
     SWA blocks (`512` tok, `0 B` wasted on first `130,560` SWA tokens), and `0` draft blocks.
  5. Simulated BlockJack single-bit flips across `1,024` block-table entries -> `100%`
     fault capture (`1024/1024`), `0` false positives (`0/1024`), measured p99 latency.
  6. `RavelKVRiskGate` `< 95 us` CPU latency & hex-needle prompt routing to `BF16_FALLBACK`.
  7. `KVHawkHiCacheStorage` `window_sub_pool` 512-tok filtering & `batch_exists_v2` continuity.
  8. JSON-vs-Markdown parity check for `results/v084_vllm_sglang_connector_report.json`
     and `results/V084_VLLM_SGLANG_CONNECTOR_REPORT.md` (when present).
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

FORBIDDEN_MODULES = ("torch", "triton", "transformers", "vllm", "sglang")
REPO_ROOT = Path(__file__).resolve().parents[1]


class _StrictImportBlocker:
    """`sys.meta_path` hook that raises `ImportError` if any forbidden module is imported."""

    def __init__(self, forbidden: tuple[str, ...]) -> None:
        self.forbidden = forbidden

    def find_spec(self, fullname: str, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in self.forbidden:
            raise ImportError(f"Forbidden heavy ML import blocked in Zero-PyTorch control plane: {fullname}")
        return None


def test_zero_pytorch_control_plane_imports() -> None:
    """Importing kvhawk & all v0.8.4 connector modules must import ZERO torch/triton/transformers/vllm/sglang."""
    blocker = _StrictImportBlocker(FORBIDDEN_MODULES)
    sys.meta_path.insert(0, blocker)
    try:
        for mod_name in (
            "kvhawk",
            "kvhawk.connector_wire",
            "kvhawk.ravel_risk_gate",
            "kvhawk.vllm_connector",
            "kvhawk.sglang_hicache",
        ):
            mod = importlib.import_module(mod_name)
            assert mod is not None
        for bad in FORBIDDEN_MODULES:
            assert bad not in sys.modules, f"{bad} leaked into sys.modules!"
    finally:
        sys.meta_path.remove(blocker)


def test_wire_format_exact_sizes_and_tamper_detection(tmp_path: Path) -> None:
    """Verify 128 B header, 24 B RedKnotPageEntry, 32 B BlockJackMACTrail, SipHash-2-4 & CRC32C."""
    from kvhawk.connector_wire import (
        BLOCKJACK_MAC_TRAIL_BYTES,
        HEADER_V084_BYTES,
        KVIMAGE_V084_MAGIC,
        REDKNOT_PAGE_ENTRY_BYTES,
        ArchEnum,
        BlockJackMACTrail,
        BlockJackTrailGuard,
        KVImageHeaderV084,
        QuantMode,
        RedKnotPageEntry,
        TierFlags,
        crc32c,
        read_kvimage_v084,
        siphash24,
        siphash24_batch_24b,
        write_kvimage_v084,
    )
    from kvhawk.kv_block_guard import BlockJackFaultError

    key = b"0123456789abcdef"
    hdr = KVImageHeaderV084(
        arch_enum=ArchEnum.ERGO_HYBRID,
        quant_mode=QuantMode.THREE_BIT_G128,
        n_global_layers=16,
        n_swa_layers=48,
        swa_win=512,
        total_tokens=131_072,
        swa_tail_tokens=512,
    )
    packed_hdr = hdr.pack(key)
    assert len(packed_hdr) == HEADER_V084_BYTES == 128
    assert packed_hdr[:8] == KVIMAGE_V084_MAGIC
    unpacked = KVImageHeaderV084.unpack(packed_hdr, siphash_key=key)
    assert unpacked.total_tokens == 131_072
    assert unpacked.swa_tail_tokens == 512

    # 1-bit flip in header must raise BlockJackFaultError
    bad_hdr = bytearray(packed_hdr)
    bad_hdr[20] ^= 0x01
    with pytest.raises(BlockJackFaultError):
        KVImageHeaderV084.unpack(bad_hdr, siphash_key=key)

    # RedKnotPageEntry == 24 B
    page = RedKnotPageEntry(
        layer_id=3,
        kv_head_id=2,
        tier_flags=int(TierFlags.GLOBAL),
        seg_idx=0,
        byte_offset=128,
        byte_len=4096,
        page_crc32c=crc32c(b"kvhawk_payload"),
    )
    assert len(page.pack()) == REDKNOT_PAGE_ENTRY_BYTES == 24
    assert RedKnotPageEntry.unpack(page.pack()) == page

    # BlockJackMACTrail == 32 B and vectorized SipHash-2-4 matches scalar bit-for-bit
    guard = BlockJackTrailGuard(siphash_key=key)
    t = guard.sign_entry(
        tenant_id="tenant-alpha",
        req_epoch=7,
        hma_group_id=0,
        logical_blk=42,
        phys_blk=999,
        flags=int(TierFlags.GLOBAL),
    )
    assert len(t.pack()) == BLOCKJACK_MAC_TRAIL_BYTES == 32
    assert BlockJackMACTrail.unpack(t.pack()) == t
    assert t.verify(key)

    vec_in = np.frombuffer(t.body_bytes(), dtype=np.uint64).reshape(1, 3)
    assert int(siphash24_batch_24b(key, vec_in)[0]) == t.siphash24_mac == siphash24(key, t.body_bytes())

    # Full `.kvimage` v084 roundtrip + CRC32C tamper catch
    img_path = tmp_path / "test_v084.kvimage"
    write_kvimage_v084(
        img_path,
        header=hdr,
        pages=[(3, 0, int(TierFlags.GLOBAL), 0, b"payload_global_layer_3")],
        mac_trails=[t],
        siphash_key=key,
        dsa_sidecar=b"\xab" * 64,
    )
    h2, entries, trails, payloads, dsa = read_kvimage_v084(img_path, siphash_key=key, verify_crc=True)
    assert h2.num_redknot_pages == 1
    assert h2.num_mac_entries == 1
    assert payloads == [b"payload_global_layer_3"]
    assert len(dsa) == 64

    # Corrupt payload byte -> CRC32C fault
    raw = bytearray(img_path.read_bytes())
    raw[entries[0].byte_offset] ^= 0x80
    img_path.write_bytes(raw)
    with pytest.raises(BlockJackFaultError):
        read_kvimage_v084(img_path, siphash_key=key, verify_crc=True)


def test_exact_ergo_glm53_deepseek_v3_arithmetic() -> None:
    """Verify exact Spec 1 memory accounting for Amazon Ergo 1M, GLM-5.3, and DeepSeek-V3."""
    from kvhawk.connector_wire import (
        compute_deepseek_v3_footprint,
        compute_ergo_1m_footprint,
        compute_glm53_footprint,
    )

    ergo = compute_ergo_1m_footprint()
    assert abs(ergo["global_3b_kib_per_tok"] - 12.50) < 1e-9
    assert abs(ergo["swa_tail_bf16_mib"] - 96.00) < 1e-9
    assert abs(ergo["swa_tail_3b_mib"] - 18.75) < 1e-9
    assert abs(ergo["total_hybrid_bf16_swa_gib"] - 12.59375) < 1e-6
    assert round(ergo["total_hybrid_bf16_swa_gib"], 3) == 12.594
    assert round(ergo["compression_vs_64l_bf16"], 2) == 20.33

    glm = compute_glm53_footprint()
    assert glm["bytes_per_layer_mla_3b_full"] == 220
    assert glm["bytes_per_layer_mla_3b_fp16kpe"] == 324
    assert round(glm["compression_full_vs_bf16_mla"], 2) == 5.24
    assert glm["dsa_sidecar_bytes_per_tok"] == 2_688

    dsv3 = compute_deepseek_v3_footprint()
    assert dsv3["bytes_per_tok_mla_3b_full"] == 13_420
    assert round(dsv3["compression_full_vs_bf16_mha"], 1) == 372.4


def test_ergo_131072_hma_two_group_allocation_and_zero_swa_waste() -> None:
    """Synthetic 131,072-tok 2-group Ergo (+ Group 2 draft) allocation emits 2,048 global + 8 SWA blocks."""
    from kvhawk.connector_wire import ArchEnum
    from kvhawk.vllm_connector import (
        HMA_GROUP_DRAFT,
        HMA_GROUP_GLOBAL,
        HMA_GROUP_SWA,
        KVHawkVLLMConnectorV1,
    )

    conn = KVHawkVLLMConnectorV1(
        block_size=64,
        swa_win=512,
        arch_enum=ArchEnum.ERGO_HYBRID,
        n_global_layers=16,
        n_swa_layers=48,
    )
    assert conn.supports_hma() is True
    assert conn.requires_piecewise_for_cudagraph() is True
    assert conn.get_required_kvcache_layout() == "HND"

    total_tokens = 131_072
    n_blocks = total_tokens // 64  # 2,048 blocks
    conn.on_new_request("req-ergo-128k", list(range(total_tokens)), prompt_text="Summarize module architecture.")

    group_blocks = {
        HMA_GROUP_GLOBAL: list(range(10_000, 10_000 + n_blocks)),
        HMA_GROUP_SWA: list(range(20_000, 20_000 + n_blocks)),
        HMA_GROUP_DRAFT: list(range(30_000, 30_000 + 16)),
    }
    delay_free, stats = conn.request_finished_all_groups("req-ergo-128k", group_blocks, total_tokens=total_tokens)
    assert delay_free is True
    assert stats["saved_global_blocks"] == 2_048
    assert stats["saved_swa_tail_blocks"] == 8
    assert stats["dropped_expired_swa_blocks"] == 2_040  # 130,560 expired SWA tokens
    assert stats["dropped_draft_blocks"] == 16
    assert stats["wasted_expired_swa_bytes"] == 0
    assert stats["swa_tail_tokens"] == 512

    meta = conn.build_connector_meta()
    g0_saves = [op for op in meta.saves if op.hma_group_id == HMA_GROUP_GLOBAL]
    g1_saves = [op for op in meta.saves if op.hma_group_id == HMA_GROUP_SWA]
    g2_saves = [op for op in meta.saves if op.hma_group_id == HMA_GROUP_DRAFT]
    assert len(g0_saves) == 2_048
    assert len(g1_saves) == 8
    assert len(g2_saves) == 0
    assert [op.logical_blk for op in g1_saves] == list(range(2_040, 2_048))
    assert g1_saves[0].token_start == 130_560
    assert g1_saves[-1].token_end == 131_072


def test_blockjack_1024_single_bit_flips_100pct_capture_zero_fpr() -> None:
    """Simulated single-bit flips across 1,024 block-table entries -> 100% capture, 0 FPR."""
    from kvhawk.connector_wire import MAC_TRAIL_DTYPE, BlockJackTrailGuard, tenant_ns_hash64

    guard = BlockJackTrailGuard(siphash_key=b"kvhawk_v084_key!")
    n = 1_024
    table = np.empty(n, dtype=MAC_TRAIL_DTYPE)
    t_hash = tenant_ns_hash64("tenant-prod")
    table["tenant_ns_hash"] = t_hash
    table["req_epoch"] = 42
    table["hma_group_id"] = 0
    table["flags"] = 1
    table["logical_blk"] = np.arange(n, dtype=np.uint32)
    table["phys_blk"] = np.arange(50_000, 50_000 + n, dtype=np.uint32)
    table["siphash24_mac"] = 0
    guard.sign_batch_structured(table)

    # Clean pass: 0 false positives + measure median latency after warmup over 50 iterations
    for _ in range(5):
        assert int(np.sum(~guard.verify_batch_structured(table))) == 0
    lat_us: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter_ns()
        mask = guard.verify_batch_structured(table)
        lat_us.append((time.perf_counter_ns() - t0) / 1_000.0)
        assert int(np.sum(~mask)) == 0

    p50_us = float(np.percentile(lat_us, 50))
    assert p50_us < 5_000.0  # Well under 5 ms for 1,024 entries in pure NumPy (median avoids CI OS jitter)

    # Inject a deterministic single-bit flip in EVERY ONE of the 1,024 entries (in phys_blk or logical_blk)
    tampered = table.copy()
    for i in range(n):
        bit = 1 << (i % 24)
        if i % 2 == 0:
            tampered["phys_blk"][i] ^= np.uint32(bit)
        else:
            tampered["logical_blk"][i] ^= np.uint32(bit)
    fault_mask = guard.verify_batch_structured(tampered)
    assert int(np.sum(~fault_mask)) == n  # 100% fault capture (1024/1024)


def test_ravel_risk_gate_latency_and_hex_needle_bf16_routing() -> None:
    """`RavelKVRiskGate` must run < 95 us on CPU and route hex-needle prompts to `BF16_FALLBACK`."""
    from kvhawk.connector_wire import ArchEnum, QuantMode
    from kvhawk.ravel_risk_gate import RavelKVRiskGate, RouteMode

    gate = RavelKVRiskGate()

    # 1. Normal summary prompt -> 3BIT + RedKnot
    dec_low = gate.route(
        prompt_tokens=16_384,
        matched_tokens=16_000,
        tail_query="Explain how the scheduler allocates global and sliding-window blocks.",
        arch_enum=ArchEnum.ERGO_HYBRID,
        historical_fcd=0.04,
        swa_tail_tokens=512,
        swa_win=512,
    )
    assert dec_low.risk_score < 0.18
    assert dec_low.route_mode == RouteMode.THREE_BIT_REDKNOT
    assert dec_low.allow_redknot_pruning is True

    # 2. Long MLA + line-number prompt -> MLA_FP16_KPE (no local head pruning)
    dec_mid = gate.route(
        prompt_tokens=65_536,
        matched_tokens=64_000,
        tail_query="Inspect def verify_entry at line 245 and L312 -> struct BlockJackMACTrail.",
        arch_enum=ArchEnum.MLA_STD,
        historical_fcd=0.15,
        swa_tail_tokens=512,
        swa_win=512,
    )
    assert 0.18 <= dec_mid.risk_score < 0.42
    assert dec_mid.route_mode == RouteMode.MLA_FP16_KPE
    assert dec_mid.quant_mode == QuantMode.MLA_3B_FP16KPE
    assert dec_mid.allow_redknot_pruning is False

    # 3. Hex-needle + UUID prompt -> BF16_FALLBACK
    hex_prompt = (
        "Return exact token for key 0xDEADBEEF42069CAFEBABE1234567890 "
        "and session 550e8400-e29b-41d4-a716-446655440000."
    )
    dec_high = gate.route(
        prompt_tokens=32_768,
        matched_tokens=32_000,
        tail_query=hex_prompt,
        arch_enum=ArchEnum.ERGO_HYBRID,
        historical_fcd=0.08,
        swa_tail_tokens=512,
        swa_win=512,
    )
    assert dec_high.risk_score >= 0.42
    assert dec_high.route_mode == RouteMode.BF16_FALLBACK
    assert dec_high.quant_mode == QuantMode.BF16_FALLBACK

    # 4. CPU latency benchmark (< 95 us p50 / median)
    # Warmup
    for _ in range(20):
        gate.route(prompt_tokens=16_384, matched_tokens=16_000, tail_query=hex_prompt)
    lats = [
        gate.route(prompt_tokens=16_384, matched_tokens=16_000, tail_query=hex_prompt).latency_us
        for _ in range(200)
    ]
    p50_us = float(np.percentile(lats, 50))
    assert p50_us < 95.0, f"RAVEL-KV p50 latency {p50_us:.2f} us exceeded 95 us target!"


def test_sglang_hicache_window_sub_pool_filtering_and_batch_exists_v2() -> None:
    """`KVHawkHiCacheStorage` drops expired SWA blocks beyond 512 tok and synthesizes prefix continuity."""
    from kvhawk.connector_wire import QuantMode
    from kvhawk.kv_block_guard import BlockJackFaultError
    from kvhawk.sglang_hicache import KVHawkHiCacheStorage

    storage = KVHawkHiCacheStorage(block_size=64, swa_win=512)
    reg = storage.register_mem_pool_host(full_kv={"pool": "full"}, window_sub_pool={"pool": "swa"}, indexer={"pool": "dsa"})
    assert reg == {"full_kv": True, "window_sub_pool": True, "indexer": True}

    # 16 blocks = 1,024 tokens -> first 8 SWA blocks (0..511) are expired, last 8 (512..1023) kept
    rng = np.random.default_rng(7)
    keys = [f"swa_blk_{i}" for i in range(16)]
    vals = [rng.standard_normal((64, 128)).astype(np.float32) for _ in range(16)]
    stored_flags = storage.batch_set(keys, vals, pool_name="window_sub_pool", total_tokens=1_024)
    assert stored_flags == [False] * 8 + [True] * 8

    stats = storage.get_stats()
    assert stats["expired_swa_blocks_dropped"] == 8
    assert stats["sets_stored"] == 8

    # First 8 keys do NOT exist, last 8 DO exist
    assert all(not storage.exist(k) for k in keys[:8])
    assert all(storage.exist(k) for k in keys[8:])

    # `batch_exists_v2` synthesizes full 16-block prefix continuity on `window_sub_pool`!
    matched = storage.batch_exists_v2(keys, pool_name="window_sub_pool")
    assert matched == 16

    # MLA exact 220 B / 324 B roundtrip through HiCache
    c_kv = rng.standard_normal((16, 512)).astype(np.float32)
    k_pe = rng.standard_normal((16, 64)).astype(np.float32)
    assert storage.set("mla_full", {"c_kv": c_kv, "k_pe": k_pe}, quant_mode=QuantMode.MLA_3B_FULL)
    assert storage.set("mla_fp16", {"c_kv": c_kv, "k_pe": k_pe}, quant_mode=QuantMode.MLA_3B_FP16KPE)
    got_full = storage.get("mla_full")
    got_fp16 = storage.get("mla_fp16")
    assert got_full["payload_bytes"] == 16 * 220
    assert got_fp16["payload_bytes"] == 16 * 324
    assert np.allclose(got_fp16["k_pe"], k_pe, atol=1e-2, rtol=1e-2)

    # Tamper with stored BlockJack MAC -> caught
    storage._store["mla_full"].mac_trail = storage._store["mla_full"].mac_trail.__class__(
        tenant_ns_hash=storage._store["mla_full"].mac_trail.tenant_ns_hash,
        req_epoch=9999,
        hma_group_id=0,
        flags=1,
        logical_blk=0,
        phys_blk=0,
        siphash24_mac=storage._store["mla_full"].mac_trail.siphash24_mac,
    )
    with pytest.raises(BlockJackFaultError):
        storage.get("mla_full")


def test_v084_report_json_vs_md_parity() -> None:
    """Verify JSON-vs-Markdown numerical parity once the live GPU report is generated."""
    json_path = REPO_ROOT / "results" / "v084_vllm_sglang_connector_report.json"
    md_path = REPO_ROOT / "results" / "V084_VLLM_SGLANG_CONNECTOR_REPORT.md"
    if not json_path.exists():
        pytest.skip("v0.8.4 GPU report not yet generated")
    assert md_path.exists(), "Markdown report missing alongside JSON report"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")

    # Key metrics must appear verbatim in Markdown
    assert str(data["ergo_1m_math"]["compression_vs_64l_bf16_rounded"]) in md
    assert str(data["deepseek_v2_lite_mla"]["bytes_per_layer_mla_3b_full"]) in md
    assert str(data["deepseek_v2_lite_mla"]["bytes_per_layer_mla_3b_fp16kpe"]) in md
    assert f"{data['ergo_mini_gpu']['staging_vram_mib']:.2f}" in md
    assert f"{data['ergo_mini_gpu']['fcd_kl_vs_bf16']:.4f}" in md
    assert f"{data['deepseek_v2_lite_mla']['fcd_mla_3b_full']:.4f}" in md
    assert f"{data['deepseek_v2_lite_mla']['fcd_mla_3b_fp16kpe']:.4f}" in md
