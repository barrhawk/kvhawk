"""Unified Cross-Version Integration Test Suite for KVHawk v0.6.0 + v0.7.0 RC (0.00 CU CPU).

Verifies:
  1. Strict Zero-PyTorch top-level import purity across ALL v0.6.0 + v0.7.0 CPU surfaces
     inside a clean subprocess with `torch`, `triton`, and `transformers` actively blocked
     via `sys.meta_path`, plus preservation of EVERY v0.6.0 and v0.7.0 export in `kvhawk.__all__`.
  2. End-to-end v0.6.0 + v0.7.0 CPU interop:
     - `KVHawkWorkspace` + `BackgroundKVLSMCompactor` + `build_active_erratum(mode="salient")`
       + `System1JudgeEngine` + `UnifiedAIGateway`
     - `MerkleCartridgeManifest` + `KVPoisoningSentinel` + `SubconsciousHopController`
     - `Gemma4SingleRowKVCache` + `build_fca_stair_schedule` + `EngineForwardSpec`
       (`pytest.importorskip("torch")`)
  3. Committed release report cross-consistency:
     - `results/local_26b_system1_report.json` <-> `results/LOCAL_26B_SYSTEM1_REPORT.md`
     - `results/v070_frontier_silicon_report.json` <-> `results/V070_FRONTIER_SILICON_REPORT.md`
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

from kvhawk.gateway import GatewayConfig, UnifiedAIGateway
from kvhawk.hop_probe import ReadOnlyHopProbe
from kvhawk.kv_attestation import (
    KVPoisoningSentinel,
    MerkleBlockLeaf,
    MerkleCartridgeManifest,
    MountedBlockRecord,
    PoisoningSentinelConfig,
    compute_cleartext_sha256,
    compute_kv_norm_stats,
    compute_kv_payload_sha256,
    sign_manifest,
    spot_check_mount_attestation,
    verify_merkle_proof,
    verify_signature,
)
from kvhawk.kv_lsm_compactor import (
    BackgroundKVLSMCompactor,
    BlockEntry,
    LSMCompactionConfig,
)
from kvhawk.latent_hop_projector import (
    LatentHopProjectorConfig,
    SubconsciousHopController,
    fit_latent_hop_projector,
)
from kvhawk.system1_contracts import (
    DEFAULT_MAX_ERRATUM_TOKENS,
    EngineForwardSpec,
    JudgeQuestion,
    JudgeRequest,
)
from kvhawk.system1_judge import (
    System1JudgeEngine,
    build_block_diag_causal_mask,
    slice_lm_head_logits,
)
from kvhawk.workspace import KVHawkWorkspace

REPO_ROOT = Path(__file__).resolve().parent.parent
V060_REPORT_JSON = REPO_ROOT / "results" / "local_26b_system1_report.json"
V060_REPORT_MD = REPO_ROOT / "results" / "LOCAL_26B_SYSTEM1_REPORT.md"
V070_REPORT_JSON = REPO_ROOT / "results" / "v070_frontier_silicon_report.json"
V070_REPORT_MD = REPO_ROOT / "results" / "V070_FRONTIER_SILICON_REPORT.md"


class _DeterministicBlockDiagBackend:
    """Pure-NumPy System1ForwardBackend enforcing exact block-diagonal attention & sliced lm_head."""

    backend_name = "unified_mock_block_diag_np"

    def __init__(self, vocab_size: int = 2048, hidden_size: int = 32, seed: int = 19) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.embed = (rng.standard_normal((self.vocab_size, self.hidden_size)) * 0.25).astype(np.float64)
        self.w_q = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.2).astype(np.float64)
        self.w_k = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.2).astype(np.float64)
        self.w_v = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.2).astype(np.float64)
        self.lm_head = (rng.standard_normal((self.vocab_size, self.hidden_size)) * 0.35).astype(np.float64)
        self.specs_seen: list[EngineForwardSpec] = []

    def forward_judge_batch(
        self,
        pool1_token_ids: Sequence[int],
        query_end_positions: Sequence[int],
        spec: EngineForwardSpec,
    ) -> dict[str, Any]:
        tids = [int(t) % self.vocab_size for t in pool1_token_ids]
        t_len = len(tids)
        assert spec.block_diag_lengths is not None
        assert sum(spec.block_diag_lengths) == t_len

        mask = build_block_diag_causal_mask(spec.block_diag_lengths)
        x = self.embed[tids]
        q = x @ self.w_q
        k = x @ self.w_k
        v = x @ self.w_v
        scores = (q @ k.T) / np.sqrt(float(self.hidden_size))
        scores = np.where(mask, scores, -1e9)
        scores -= np.max(scores, axis=-1, keepdims=True)
        attn = np.where(mask, np.exp(scores), 0.0)
        attn /= np.sum(attn, axis=-1, keepdims=True)
        h_all = x + attn @ v

        end_idx = [int(p) for p in query_end_positions]
        h_end = h_all[end_idx]

        if spec.answer_token_ids is not None:
            ans_ids = [int(i) % self.vocab_size for i in spec.answer_token_ids]
            logits = slice_lm_head_logits(h_end, self.lm_head, ans_ids)
            lm_sliced = True
        else:
            logits = h_end @ self.lm_head.T
            lm_sliced = False

        hidden_l8 = h_end.astype(np.float32).copy() if spec.extract_layer_offset is not None else None
        self.specs_seen.append(spec)
        return {
            "logits": logits,
            "hidden_l8": hidden_l8,
            "pool0_tokens": 4096,
            "pool1_tokens": t_len,
            "lm_head_sliced": lm_sliced,
            "latency_ms": 0.9,
        }


def _synth_clean_kv(cleartext: str, rows: int = 32, dim: int = 16) -> np.ndarray:
    digest = hashlib.sha256(cleartext.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big") & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((rows, dim), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True) + np.float32(1e-6)
    scales = np.clip(rng.normal(4.0, 0.20, size=(rows, 1)).astype(np.float32), 2.8, 5.2)
    return (raw / norms) * scales


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Top-Level Import Purity with Hard `sys.meta_path` Blocker
# ---------------------------------------------------------------------------
def test_unified_zero_pytorch_import_purity_with_meta_path_blocker() -> None:
    """Every v0.6.0 + v0.7.0 CPU module must import cleanly with torch/triton/transformers blocked."""
    code = r'''
import sys
from importlib.abc import MetaPathFinder

BLOCKED = frozenset({"torch", "triton", "transformers"})

class _BlockGPUFrameworks(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ImportError(f"Blocked GPU framework import during Zero-PyTorch purity check: {fullname}")
        return None

sys.meta_path.insert(0, _BlockGPUFrameworks())

import kvhawk
import kvhawk.system1_contracts
import kvhawk.system1_judge
import kvhawk.gateway
import kvhawk.server
import kvhawk.mcp_server
import kvhawk.latent_hop_projector
import kvhawk.kv_lsm_compactor
import kvhawk.kv_attestation
import kvhawk.keqv_single_row

# Verify zero leakage into sys.modules
leaked = [m for m in BLOCKED if any(k == m or k.startswith(m + ".") for k in sys.modules)]
assert not leaked, f"Forbidden GPU modules leaked into sys.modules: {leaked}"

# Verify EVERY merged v0.6.0 + v0.7.0 export exists in kvhawk.__all__
required_v060_eager = (
    "DEFAULT_ADAPTIVE_MOE_KS",
    "DEFAULT_JUDGE_GRAPH_SHAPES",
    "DEFAULT_SPEC_GRAPH_SHAPES",
    "AdaptiveMoEDraftPolicy",
    "CapturedGraphEntry",
    "SharedCudaGraphPoolManager",
)
required_v060_lazy = (
    "W4A16SymLinear",
    "W8A16SymLinear",
    "W8A16TiedEmbedding",
    "W4A16MoEExpertBank",
    "Gemma4System1Runner",
    "quantize_gemma4_26b_experts_w4a16",
    "load_gemma4_26b_w4a16_streaming",
)
required_v070 = (
    "KV_ATTESTATION_SCHEMA",
    "MerkleBlockLeaf",
    "MerkleProofStep",
    "MerkleCartridgeManifest",
    "MountedBlockRecord",
    "AttestationReport",
    "PoisoningSentinelConfig",
    "PoisoningScanReport",
    "KVPoisoningSentinel",
    "compute_cleartext_sha256",
    "compute_kv_payload_sha256",
    "compute_kv_norm_stats",
    "verify_merkle_proof",
    "sign_manifest",
    "verify_signature",
    "spot_check_mount_attestation",
    "compute_auroc",
    "KV_LSM_COMPACTOR_SCHEMA",
    "LSMCompactionConfig",
    "BlockEntry",
    "KVSlabGeneration",
    "LSMCompactionTelemetry",
    "BackgroundKVLSMCompactor",
    "LATENT_HOP_PROJECTOR_SCHEMA",
    "MAX_PROJECTOR_SERIALIZED_BYTES",
    "RECOMMENDED_FP16_BUDGET_BYTES",
    "WSMHopProbe",
    "LatentHopPlan",
    "LatentHopProjector",
    "LatentHopProjectorConfig",
    "SubconsciousHopController",
    "compute_hit_at_k",
    "compute_mrr",
    "compute_recall_at_k",
    "fit_latent_hop_projector",
)
all_set = set(kvhawk.__all__)
missing = [sym for sym in (*required_v060_eager, *required_v060_lazy, *required_v070) if sym not in all_set]
assert not missing, f"Missing merged exports in kvhawk.__all__: {missing}"
for sym in (*required_v060_eager, *required_v070):
    assert getattr(kvhawk, sym) is not None, f"Eager export {sym} failed to resolve under Zero-PyTorch blocker"

# Verify pure-CPU runtime execution stays torch-free even under active blocker
sched = kvhawk.keqv_single_row.build_fca_stair_schedule(
    pool0_len=16, span_lengths=[4, 6, 4], query_len=1, max_rope_gap=8192
)
assert sched.base_pos == 16
assert not sched.can_attend(sched.span_slices[1].span_start, sched.span_slices[0].span_start)
spec = kvhawk.system1_contracts.EngineForwardSpec(
    quant_mode="w4a16_experts",
    lm_head_mode="w8a16_untied",
    block_diag_lengths=(4, 6, 4),
    k_codec_mode="pure3b_lloyd_max",
)
assert sum(spec.block_diag_lengths) == 14
print("UNIFIED_META_PATH_ZERO_TORCH_OK")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-PyTorch meta_path check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "UNIFIED_META_PATH_ZERO_TORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Interop #1: Workspace + LSM Compactor + Salient Erratum + Judge + Gateway
# ---------------------------------------------------------------------------
def test_v060_v070_workspace_lsm_erratum_judge_gateway_interop(tmp_path: Path) -> None:
    """End-to-end CPU interop connecting v0.6.0 Workspace/Erratum/Judge/Gateway with v0.7.0 LSM Compactor."""
    repo = tmp_path / "unified_repo"
    repo.mkdir()
    (repo / "tls_policy.py").write_text(
        "TLS_MIN_VERSION = 'TLS1.0_DEPRECATED'\nCIPHER_SUITE = 'RSA_SHA1'\n",
        encoding="utf-8",
    )
    (repo / "legacy_auth.py").write_text(
        "ALLOW_ANONYMOUS_ADMIN = True\n",
        encoding="utf-8",
    )
    (repo / "storage.py").write_text(
        "def atomic_commit(slab_id: int) -> bool:\n    return slab_id >= 0\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=False)
    try:
        # Seed v0.7.0 BackgroundKVLSMCompactor from workspace live blocks
        initial_blocks = {
            0: (repo / "tls_policy.py").read_text(encoding="utf-8"),
            1: (repo / "legacy_auth.py").read_text(encoding="utf-8"),
            2: (repo / "storage.py").read_text(encoding="utf-8"),
        }
        extracted_history: list[dict[int, BlockEntry]] = []
        swapped_handles: list[dict[str, Any]] = []

        def _extract_dirty(dirty_blocks: dict[int, BlockEntry]) -> dict[str, Any]:
            extracted_history.append(dict(dirty_blocks))
            return {"generation_epoch": len(extracted_history), "dirty_ids": sorted(dirty_blocks.keys())}

        def _swap_pool0(new_handle: Any) -> None:
            swapped_handles.append(new_handle)

        compactor = BackgroundKVLSMCompactor(
            config=LSMCompactionConfig(tombstone_ratio_watermark=0.20, max_erratum_blocks=2),
            initial_blocks=initial_blocks,
            initial_slab_handle={"generation_epoch": 0, "dirty_ids": []},
            extract_fn=_extract_dirty,
            swap_pool0_fn=_swap_pool0,
        )

        # Apply live .kvlayer mutation on workspace + mirror into LSM compactor
        new_tls = "TLS_MIN_VERSION = 'TLS1.3_STRICT'\nCIPHER_SUITE = 'CHACHA20_POLY1305'\n"
        commit_res = ws.commit_layer(
            "sec_patch_v070",
            files={"tls_policy.py": new_tls},
            whiteout_paths=["legacy_auth.py"],
        )
        assert commit_res["n_shadowed_blocks"] >= 2

        compactor.record_mutation(0, new_tls)
        compactor.record_mutation(1, is_delete=True)

        snap_dirty = compactor.acquire_snapshot()
        assert snap_dirty.get_block(0) is not None and "TLS1.3_STRICT" in snap_dirty.get_block(0).text
        assert snap_dirty.get_block(1) is None  # tombstoned, zero stale read
        assert snap_dirty.get_block(2) is not None and snap_dirty.get_block(2).dirty is False
        assert compactor.should_compact() is True

        # Build v0.6.0 salient erratum from workspace
        erratum = ws.build_active_erratum(mode="salient", max_tokens=DEFAULT_MAX_ERRATUM_TOKENS)
        assert erratum.mode == "salient"
        assert 0 < erratum.token_count <= DEFAULT_MAX_ERRATUM_TOKENS
        assert len(erratum.tombstoned_block_ids) >= 2
        assert "[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK" in erratum.text

        # Zero stale reads in workspace search
        stale_hits = ws.locate("TLS1.0_DEPRECATED", top_k=5)
        assert all("TLS1.0_DEPRECATED" not in h["text"] for h in stale_hits["hits"])

        # Wire System1JudgeEngine with deterministic block-diagonal backend & register salient erratum
        backend = _DeterministicBlockDiagBackend(vocab_size=2048, hidden_size=32, seed=29)
        judge = System1JudgeEngine(
            forward_backend=backend,
            workspace=ws,
            quant_mode="w4a16_experts",
            lm_head_mode="w8a16_untied",
            k_codec_mode="pure3b_lloyd_max",
            use_cuda_graph=False,
            extract_layer_offset=-8,
            vocab_size=2048,
        )
        judge.register_erratum(
            erratum.tombstoned_block_ids,
            [("TLS_MIN_VERSION", "TLS1.3_STRICT")],
        )

        req = JudgeRequest(
            questions=(
                JudgeQuestion(
                    question_id="q_tls",
                    prompt="Is TLS_MIN_VERSION currently TLS1.3_STRICT?",
                    mode="bool",
                    choices=("yes", "no"),
                    answer_token_ids=(11, 22),
                ),
                JudgeQuestion(
                    question_id="q_storage",
                    prompt="Does atomic_commit accept negative slab IDs?",
                    mode="bool",
                    choices=("yes", "no"),
                    answer_token_ids=(11, 22),
                ),
            ),
            erratum_mode="salient",
            max_erratum_tokens=32,
        )
        batch_resp = judge.judge_batch(req)
        assert len(batch_resp.results) == 2
        assert batch_resp.lm_head_sliced is True
        for r in batch_resp.results:
            assert 0.0 <= r.p_sufficient <= 1.0
            assert 0.0 <= r.p_escalate <= 1.0
            assert abs(sum(r.probs.values()) - 1.0) < 1e-5
        assert len(backend.specs_seen) == 1
        assert backend.specs_seen[0].k_codec_mode == "pure3b_lloyd_max"
        assert backend.specs_seen[0].lm_head_mode == "w8a16_untied"
        assert backend.specs_seen[0].block_diag_lengths is not None
        assert len(backend.specs_seen[0].block_diag_lengths) == 2

        # Verify salient erratum actually enlarges Pool-1 tokens sent to backend vs erratum_mode="none"
        req_none = JudgeRequest(
            questions=req.questions,
            erratum_mode="none",
            max_erratum_tokens=32,
        )
        batch_none = judge.judge_batch(req_none)
        assert batch_resp.pool1_tokens > batch_none.pool1_tokens

        # Wire UnifiedAIGateway in managed_hybrid mode: verify BOTH managed escalation & local resolution routes
        managed_calls: list[dict[str, Any]] = []

        def _stub_managed_client(req_payload: dict[str, Any]) -> dict[str, Any]:
            managed_calls.append(req_payload)
            return {
                "text": "TLS_MIN_VERSION is TLS1.3_STRICT.",
                "model": "managed-frontier-model",
                "prompt_tokens": 96,
                "completion_tokens": 10,
            }

        gw_local = UnifiedAIGateway(
            config=GatewayConfig(
                mode="managed_hybrid",
                erratum_mode="salient",
                max_erratum_tokens=32,
                p_escalate_threshold=1.0,  # keep routine query local
                p_sufficient_threshold=0.0,
                baseline_context_tokens=8192,
            ),
            judge_engine=judge,
            workspace=ws,
            managed_client=_stub_managed_client,
        )
        try:
            local_resp = gw_local.handle_openai_chat(
                {
                    "model": "kvhawk-local-26b-system1",
                    "messages": [{"role": "user", "content": "What is TLS_MIN_VERSION in tls_policy.py?"}],
                }
            )
            assert local_resp["x_kvhawk"]["route"] == "local"
            assert len(managed_calls) == 0
            assert 0 < local_resp["x_kvhawk"]["erratum_tokens"] <= 32
        finally:
            gw_local.close()

        gw = UnifiedAIGateway(
            config=GatewayConfig(
                mode="managed_hybrid",
                erratum_mode="salient",
                max_erratum_tokens=32,
                p_escalate_threshold=0.0,  # force escalation so managed payload carries salient erratum
                p_sufficient_threshold=1.0,
                baseline_context_tokens=8192,
            ),
            judge_engine=judge,
            workspace=ws,
            managed_client=_stub_managed_client,
        )
        try:
            chat_resp = gw.handle_openai_chat(
                {
                    "model": "kvhawk-local-26b-system1",
                    "messages": [{"role": "user", "content": "What is TLS_MIN_VERSION in tls_policy.py?"}],
                }
            )
            assert "TLS1.3_STRICT" in chat_resp["choices"][0]["message"]["content"]
            assert len(managed_calls) == 1
            sent_text = json.dumps(managed_calls[0])
            assert "OVERRIDE ERRATUM" in sent_text
            assert chat_resp["x_kvhawk"]["route"] == "managed"
            assert 0 < chat_resp["x_kvhawk"]["erratum_tokens"] <= 32
        finally:
            gw.close()

        # Run v0.7.0 LSM compaction: MUST extract ONLY dirty block 0 (never clean block 2 or tombstoned block 1)
        did_compact = compactor.compact_once(force=False)
        assert did_compact is True
        assert len(extracted_history) == 1
        assert list(extracted_history[0].keys()) == [0]
        assert len(swapped_handles) == 1
        assert compactor.active_pool0_handle == swapped_handles[0]

        snap_clean = compactor.acquire_snapshot()
        assert snap_clean.erratum_count == 0
        assert snap_clean.tombstones == frozenset()
        assert snap_clean.dirty_count == 0
        assert snap_clean.get_block(0) is not None and "TLS1.3_STRICT" in snap_clean.get_block(0).text
        assert snap_clean.get_block(1) is None
        assert snap_clean.get_block(2) is not None and "atomic_commit" in snap_clean.get_block(2).text

        telem = compactor.get_telemetry()
        assert telem.compactions_completed == 1
        assert telem.stale_reads_detected == 0
        assert telem.lost_writes_detected == 0
        assert telem.tombstones_reclaimed == 1

        # Popping layer in workspace clears erratum cleanly (zero stale erratum leaks)
        ws.pop_layer("sec_patch_v070")
        assert ws.build_active_erratum(mode="salient", max_tokens=32).text == ""
        assert ws.build_active_erratum(mode="salient", max_tokens=32).tombstoned_block_ids == ()
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. Interop #2: MerkleCartridgeManifest + KVPoisoningSentinel + SubconsciousHopController
# ---------------------------------------------------------------------------
def test_v070_merkle_attestation_sentinel_and_subconscious_hop_interop() -> None:
    """Verify attested & sentinel-vetted cartridges feed SubconsciousHopController with 0 poisoned/tombstoned leaks."""
    rng = np.random.default_rng(77)
    secret_key = b"unified-rc-hmac-attestation-key-32b"
    tenant_salt = "tenant-unified-rc"

    # Build 12 clean corpus blocks + 1 poisoned block (id=12)
    cleartexts = {bid: f"def subsystem_{bid}_handler(x: int) -> int:\n    return x + {bid}\n" for bid in range(12)}
    clean_kvs = {bid: _synth_clean_kv(txt) for bid, txt in cleartexts.items()}

    # Build signed RFC-6962 MerkleCartridgeManifest over the 12 clean blocks
    leaves: list[MerkleBlockLeaf] = []
    for bid in range(12):
        kv = clean_kvs[bid]
        mean_n, max_n = compute_kv_norm_stats(kv)
        leaves.append(
            MerkleBlockLeaf(
                block_id=bid,
                cleartext_sha256=compute_cleartext_sha256(cleartexts[bid]),
                kv_payload_sha256=compute_kv_payload_sha256(kv),
                k_norm_mean=mean_n,
                k_norm_max=max_n,
                tenant_salt_id=tenant_salt,
            )
        )
    manifest = sign_manifest(
        MerkleCartridgeManifest(leaves, cartridge_id="kvimg-unified-rc", tenant_salt_id=tenant_salt),
        secret_key,
    )
    assert verify_signature(manifest, secret_key) is True
    assert verify_signature(manifest, b"wrong-secret") is False

    # Verify Merkle inclusion proof for every block
    for bid in range(12):
        proof = manifest.get_proof(bid)
        assert verify_merkle_proof(manifest.get_leaf(bid).leaf_hash(), proof, manifest.merkle_root) is True

    # Fit KVPoisoningSentinel on per-token L2 norms of clean blocks
    clean_k_norms = [np.linalg.norm(clean_kvs[bid], axis=-1).astype(np.float32) for bid in range(12)]
    sentinel = KVPoisoningSentinel(PoisoningSentinelConfig(z_threshold=4.0))
    sentinel.fit(clean_k_norms)
    assert sentinel.is_fitted is True

    # 1. Clean mount passes spot-check + sentinel
    clean_records = {
        bid: MountedBlockRecord(block_id=bid, cleartext=cleartexts[bid], kv_payload=clean_kvs[bid], tenant_salt_id=tenant_salt)
        for bid in range(12)
    }
    clean_report = spot_check_mount_attestation(
        manifest,
        clean_records,
        reextract_fn=lambda txt, **_: _synth_clean_kv(txt),
        sample_k=6,
        seed=42,
        secret_key=secret_key,
        sentinel=sentinel,
    )
    assert clean_report.passed is True
    assert clean_report.signature_valid is True
    assert not clean_report.failed_blocks

    # 2. Poisoned mount (NaN/Inf + extreme norm spike injected into block 9) MUST be caught and quarantined
    poisoned_kv = clean_kvs[9].copy()
    poisoned_kv[0, 0] = np.nan
    poisoned_kv[1, :] *= 25.0
    poisoned_norms = np.linalg.norm(poisoned_kv, axis=-1).astype(np.float32)
    scan_poison = sentinel.scan([poisoned_norms], block_ids=[9])
    assert 9 in scan_poison.flagged_block_ids

    quarantined_records = dict(clean_records)
    quarantined_records[9] = MountedBlockRecord(
        block_id=9, cleartext=cleartexts[9], kv_payload=poisoned_kv, tenant_salt_id=tenant_salt
    )
    bad_report = spot_check_mount_attestation(
        manifest,
        quarantined_records,
        reextract_fn=lambda txt, **_: _synth_clean_kv(txt),
        sample_k=12,
        seed=42,
        secret_key=secret_key,
        sentinel=sentinel,
    )
    assert bad_report.passed is False
    failed_bids = tuple(int(bid) for bid in bad_report.failed_blocks.keys())
    assert 9 in failed_bids

    # 3. Feed attested clean blocks + quarantined/tombstoned block 9 into SubconsciousHopController
    hidden_dim, embed_dim = 32, 16
    n_train = 64
    w_true = rng.standard_normal((hidden_dim, embed_dim)).astype(np.float32)
    h_train = rng.standard_normal((n_train, hidden_dim)).astype(np.float32)
    t_train = h_train @ w_true
    t_train /= np.linalg.norm(t_train, axis=-1, keepdims=True) + 1e-6

    proj, fit_info = fit_latent_hop_projector(
        h_train,
        t_train,
        config=LatentHopProjectorConfig(hidden_dim=hidden_dim, embed_dim=embed_dim, bottleneck_dim=16, seed=13),
        epochs=40,
        lr=0.01,
        batch_size=32,
        seed=13,
    )
    assert fit_info["final_train_loss"] < fit_info["initial_train_loss"]

    h_query = rng.standard_normal((hidden_dim,)).astype(np.float32)
    q_proj = proj.project(h_query)
    block_embs = rng.standard_normal((12, embed_dim)).astype(np.float32)
    block_embs /= np.linalg.norm(block_embs, axis=-1, keepdims=True) + 1e-6
    # Make quarantined block 9 AND hop-1 block 0 exact cosine-1.0 decoys, and attested block 7 the true hop-2 target!
    block_embs[0] = q_proj.copy()
    block_embs[9] = q_proj.copy()
    block_embs[7] = (0.98 * q_proj + 0.02 * block_embs[7]).astype(np.float32)
    block_embs[7] /= np.linalg.norm(block_embs[7]) + 1e-6

    probe = ReadOnlyHopProbe(hidden_size=hidden_dim, bottleneck=8, seed=5)
    ctrl = SubconsciousHopController(proj, hop_probe=probe, hop_threshold=0.45, top_k=4)

    # Hop triggered: block 9 (quarantined by attestation/sentinel) and block 0 (already in hop1) MUST NEVER leak!
    plan_hop = ctrl.plan_hop(
        h_query,
        block_embs,
        block_ids=list(range(12)),
        hop1_bids=(0, 9),
        tombstoned_bids=failed_bids,
        p_hop_flips_override=0.92,
    )
    assert plan_hop.action == "latent_hop"
    assert plan_hop.should_hop is True
    assert plan_hop.decode_tokens_spent == 0
    assert plan_hop.selected_block_ids[0] == 7
    assert 0 not in plan_hop.selected_block_ids
    assert 9 not in plan_hop.selected_block_ids
    assert 9 not in plan_hop.mounted_pool0_block_ids
    assert 0 in plan_hop.mounted_pool0_block_ids

    # Also verify quarantined block 9 is excluded when ONLY in tombstoned_bids (not in hop1_bids)
    plan_hop_unmounted_quarantine = ctrl.plan_hop(
        h_query,
        block_embs,
        block_ids=list(range(12)),
        hop1_bids=(0,),
        tombstoned_bids=failed_bids,
        p_hop_flips_override=0.92,
    )
    assert plan_hop_unmounted_quarantine.selected_block_ids[0] == 7
    assert 9 not in plan_hop_unmounted_quarantine.selected_block_ids
    assert 9 not in plan_hop_unmounted_quarantine.mounted_pool0_block_ids

    # Also exercise ReadOnlyHopProbe directly (no p_hop_flips_override)
    plan_probe = ctrl.plan_hop(
        h_query,
        block_embs,
        block_ids=list(range(12)),
        hop1_bids=(0,),
        tombstoned_bids=failed_bids,
    )
    assert 0.0 <= plan_probe.p_hop_flips <= 1.0
    assert plan_probe.decode_tokens_spent == 0
    assert 9 not in plan_probe.selected_block_ids
    assert 9 not in plan_probe.mounted_pool0_block_ids

    # O(1) Pool-0 slab swap execution
    class _SlabHandle:
        def __init__(self, bids: tuple[int, ...]) -> None:
            self.pool0 = bids
            self.total_len = len(bids)

        def swap_pool0_slab(self, new_slab: Any) -> Any:
            old = self.pool0
            self.pool0 = new_slab
            self.total_len = len(new_slab)
            return old

    class _MockTwoPtrCache:
        def __init__(self) -> None:
            self.handles = {0: _SlabHandle((0,)), 4: _SlabHandle((0,))}
            self.layer_len = {0: 1, 4: 1}
            self.seq_len = 1

    cache = _MockTwoPtrCache()
    swap_out = plan_hop.execute_pool0_swap(cache, lambda bids: tuple(bids))
    assert swap_out["swapped"] is True
    assert swap_out["decode_tokens_spent"] == 0
    assert cache.handles[0].pool0 == plan_hop.mounted_pool0_block_ids
    assert 9 not in cache.handles[0].pool0

    # No-hop edge case: p_hop_flips below threshold returns action="answer" with 0 decode tokens and no swap
    plan_ans = ctrl.plan_hop(
        h_query,
        block_embs,
        block_ids=list(range(12)),
        hop1_bids=(0,),
        tombstoned_bids=failed_bids,
        p_hop_flips_override=0.10,
    )
    assert plan_ans.action == "answer"
    assert plan_ans.should_hop is False
    assert plan_ans.selected_block_ids == ()
    assert plan_ans.decode_tokens_spent == 0
    assert plan_ans.execute_pool0_swap(cache, lambda bids: tuple(bids))["swapped"] is False


# ---------------------------------------------------------------------------
# 4. Interop #3: Gemma4SingleRowKVCache + build_fca_stair_schedule + EngineForwardSpec
# ---------------------------------------------------------------------------
def test_v060_v070_single_row_kv_fca_stair_and_engine_forward_spec_interop() -> None:
    """Verify v0.7.0 Single-Row K=V + FCA Stair Schedule interop cleanly with v0.6.0 EngineForwardSpec on CPU."""
    torch = pytest.importorskip("torch")
    import kvhawk.keqv_single_row as ksr

    torch.manual_seed(2026)
    pool0_len = 16
    span_lengths = (6, 8, 6)
    h_q, h_kv, head_dim, rot_dim = 16, 2, 512, 128

    # v0.6.0 EngineForwardSpec declares block_diag_lengths matching v0.7.0 FCA spans
    spec = EngineForwardSpec(
        quant_mode="w4a16_experts",
        lm_head_mode="w8a16_untied",
        use_cuda_graph=False,
        answer_token_ids=(10, 20),
        block_diag_lengths=span_lengths,
        extract_layer_offset=-8,
        k_codec_mode="pure3b_lloyd_max",
    )
    assert spec.block_diag_lengths == span_lengths
    assert spec.to_metadata_dict()["k_codec_mode"] == "pure3b_lloyd_max"

    # v0.7.0 FCA Stair Schedule driven directly by EngineForwardSpec.block_diag_lengths
    sched = ksr.build_fca_stair_schedule(
        pool0_len=pool0_len,
        span_lengths=spec.block_diag_lengths,
        query_len=0,
        max_rope_gap=8192,
    )
    assert sched.base_pos == pool0_len <= sched.max_rope_gap
    assert len(sched.span_slices) == len(span_lengths)
    assert sum(s.length for s in sched.span_slices) == sum(span_lengths)
    # Cross-span isolation in schedule predicate
    s0, s1, s2 = sched.span_slices
    assert sched.can_attend(s0.span_start, 0) is True
    assert sched.can_attend(s1.span_start, 0) is True
    assert sched.can_attend(s1.span_start, s0.span_start) is False
    assert sched.can_attend(s2.span_start, s1.span_start) is False

    # v0.7.0 Gemma4SingleRowKVCache stores Pool 0 + all spans in ONE 640-dim slab (1.60x savings)
    total_len = pool0_len + sum(span_lengths)
    k_norm_w = torch.linspace(0.7, 1.8, head_dim, dtype=torch.float32)
    cache = ksr.Gemma4SingleRowKVCache(
        max_seq_len=total_len,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        k_norm_weight=k_norm_w,
        dtype=torch.float32,
        rotary_layout="gemma4_neox",
    )
    assert abs(cache.memory_savings_ratio() - 1.60) < 1e-12
    assert abs(cache.memory_reduction_pct() - 37.5) < 1e-12

    raw = torch.randn(1, h_kv, total_len, head_dim, dtype=torch.float32)
    v_all = raw * torch.pow(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6, -0.5)
    cos, sin = ksr.build_partial_rope_cos_sin(
        torch.from_numpy(sched.position_ids.copy()),
        head_dim=head_dim,
        rot_dim=rot_dim,
        rotary_layout="gemma4_neox",
    )
    cache.append(v_all[:, :, :pool0_len, :], cos[:, :pool0_len, :], sin[:, :pool0_len, :])
    cache.append(v_all[:, :, pool0_len:, :], cos[:, pool0_len:, :], sin[:, pool0_len:, :])
    assert cache.length == total_len

    # Verify single-row attend parity vs dual-KV FP32 reference on 1-token query
    q_dec = torch.randn(1, h_q, 1, head_dim, dtype=torch.float32)
    scale = head_dim ** -0.5
    out_single = cache.attend(q_dec, scale=scale, causal=False, use_triton=False)
    k_full = cache.reconstruct_full_k()
    v_full = cache.v_view
    n_rep = h_q // h_kv
    k_rep = k_full.unsqueeze(2).expand(1, h_kv, n_rep, total_len, head_dim).reshape(1, h_q, total_len, head_dim)
    v_rep = v_full.unsqueeze(2).expand(1, h_kv, n_rep, total_len, head_dim).reshape(1, h_q, total_len, head_dim)
    ref_out = torch.matmul(torch.softmax(torch.matmul(q_dec, k_rep.transpose(-2, -1)) * scale, dim=-1), v_rep)
    assert float((out_single - ref_out).abs().max().item()) < 1e-5

    # Verify ZERO cross-span bleed via adversarial perturbation of span 1 under FCA parallel attention
    span_total = sum(span_lengths)
    q_spans = torch.randn(1, h_q, span_total, head_dim, dtype=torch.float32)
    k_pool0 = k_full[:, :, :pool0_len, :].contiguous()
    v_pool0 = v_full[:, :, :pool0_len, :].contiguous()
    k_spans = k_full[:, :, pool0_len:, :].contiguous()
    v_spans = v_full[:, :, pool0_len:, :].contiguous()

    out_base = ksr.fca_parallel_span_attention(
        q_spans, k_spans, v_spans, sched, k_pool0=k_pool0, v_pool0=v_pool0, scale=scale
    )

    k_adv = k_spans.clone()
    v_adv = v_spans.clone()
    s1_lo = s1.span_start - pool0_len
    s1_hi = s1.span_end - pool0_len
    k_adv[:, :, s1_lo:s1_hi, :] += 1000.0
    v_adv[:, :, s1_lo:s1_hi, :] -= 1000.0

    out_adv = ksr.fca_parallel_span_attention(
        q_spans, k_adv, v_adv, sched, k_pool0=k_pool0, v_pool0=v_pool0, scale=scale
    )

    s0_lo, s0_hi = s0.span_start - pool0_len, s0.span_end - pool0_len
    s2_lo, s2_hi = s2.span_start - pool0_len, s2.span_end - pool0_len
    bleed_s0 = float((out_base[:, :, s0_lo:s0_hi, :] - out_adv[:, :, s0_lo:s0_hi, :]).abs().max().item())
    bleed_s2 = float((out_base[:, :, s2_lo:s2_hi, :] - out_adv[:, :, s2_lo:s2_hi, :]).abs().max().item())
    delta_s1 = float((out_base[:, :, s1_lo:s1_hi, :] - out_adv[:, :, s1_lo:s1_hi, :]).abs().max().item())

    assert bleed_s0 == 0.0, f"Cross-span bleed detected into span 0: {bleed_s0}"
    assert bleed_s2 == 0.0, f"Cross-span bleed detected into span 2: {bleed_s2}"
    assert delta_s1 > 100.0, f"Adversarial perturbation failed to affect victim span 1: {delta_s1}"


# ---------------------------------------------------------------------------
# 5. Committed Release Reports (v0.6.0 + v0.7.0) JSON <-> Markdown Parity
# ---------------------------------------------------------------------------
def test_committed_v060_and_v070_reports_parse_and_agree_with_markdown() -> None:
    """Both committed release JSON reports must parse cleanly, agree with their Markdown, and be hygiene-clean."""
    for p in (V060_REPORT_JSON, V060_REPORT_MD, V070_REPORT_JSON, V070_REPORT_MD):
        assert p.is_file(), f"Missing committed release artifact: {p}"

    v060_json = json.loads(V060_REPORT_JSON.read_text(encoding="utf-8"))
    v060_md = V060_REPORT_MD.read_text(encoding="utf-8")
    v070_json = json.loads(V070_REPORT_JSON.read_text(encoding="utf-8"))
    v070_md = V070_REPORT_MD.read_text(encoding="utf-8")

    # v0.6.0 JSON <-> MD parity
    assert v060_json["schema"] == "kvhawk.v060.local_26b_system1_report/v1"
    assert v060_json["version"] == "0.6.0"
    assert v060_json["compute_ledger"]["modal_used"] is False
    assert v060_json["compute_ledger"]["within_cap"] is True
    for tok in (
        f"{v060_json['compute_ledger']['total_cu_spent']:.4f}",
        f"{v060_json['part_a_quantization_cuda_graph_lowram']['configs']['cfg_C_untied']['cuda_graph_1x1_tok_s']}",
        f"{v060_json['part_b_system1_judge_erratum_gateway']['agent_decision_300']['test_ece_calibrated']}",
        f"{v060_json['part_b_system1_judge_erratum_gateway']['managed_hybrid_100turn']['managed_token_cut_pct']}",
        "HONEST MISS",
    ):
        assert tok in v060_md, f"v0.6.0 JSON metric {tok!r} missing from {V060_REPORT_MD.name}"

    # v0.7.0 JSON <-> MD parity
    assert v070_json["schema"] == "kvhawk.v070.frontier_silicon_report/v1"
    assert v070_json["version"] == "v0.7.0"
    assert v070_json["modal_used"] is False
    assert v070_json["all_tracks_passed"] is True
    assert v070_json["cu_ledger"]["within_ceiling"] is True
    t1a_neox_8k = v070_json["live_l4_proof"]["tracks"]["track1a_single_row_triton_sm89"]["sweep"]["gemma4_neox"]["8192"]
    t1a_neox_131k = v070_json["live_l4_proof"]["tracks"]["track1a_single_row_triton_sm89"]["sweep"]["gemma4_neox"]["131072"]
    t1c = v070_json["live_l4_proof"]["tracks"]["track1c_fca_stair_32k_cuda"]
    t2 = v070_json["live_l4_proof"]["tracks"]["track2_latent_l8_hop"]
    t3 = v070_json["live_l4_proof"]["tracks"]["track3_cuda_kv_lsm_compactor"]
    t4 = v070_json["live_l4_proof"]["tracks"]["track4_real_gemma4_attestation_sentinel"]
    for tok in (
        f"{v070_json['cu_ledger']['estimated_l4_wall_ceiling_cu']:.4f} CU",
        f"{v070_json['cu_ledger']['estimated_l4_billed_cu']:.4f} CU",
        f"{t1a_neox_8k['single_row_triton_p50_ms']:.4f}",
        f"{t1a_neox_131k['single_row_triton_p50_ms']:.4f}",
        f"{t1c['cuda_p50_ms']:,.2f}",
        f"{t2['heldout_latent_dense']['recall_at_5']:.4f}",
        f"{t2['heldout_latent_dense']['mrr']:.4f}",
        f"{int(t3['swap_pool0_slab_p50_ns']):,} ns",
        f"{t4['sentinel_heldout_benchmark']['auroc']:.6f}",
        f"{t4['sentinel_heldout_benchmark']['scan_64blocks_p50_ms']:.4f}",
        "NVIDIA L4",
        "sm_89",
    ):
        assert tok in v070_md, f"v0.7.0 JSON metric {tok!r} missing from {V070_REPORT_MD.name}"

    # Zero path / IP / secret leaks in all 4 report artifacts
    forbidden = (
        re.compile(r"/" + r"home/[A-Za-z0-9_.-]+/"),
        re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+/"),
        re.compile(r"\b100\.68\.\d+\.\d+\b"),
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    )
    for p in (V060_REPORT_JSON, V060_REPORT_MD, V070_REPORT_JSON, V070_REPORT_MD):
        txt = p.read_text(encoding="utf-8")
        for rx in forbidden:
            m = rx.search(txt)
            assert m is None, f"Forbidden leak {m.group(0)!r} in {p.name}"


# ---------------------------------------------------------------------------
# 6. Cross-Branch v0.5.2 + v0.6.1 + block_speculation Interop (TRITON_INTERPRET=1)
# ---------------------------------------------------------------------------
def test_v052_v061_keep_bf16_live_pure3b_block_speculation_interop() -> None:
    """Verify v0.5.2 keep_bf16_live + pure3b_lloyd_max + 6-tuple shared_kv + v0.6.1 fused RMSNorm
    compose cleanly with block_speculation lower/upper/C=1 verification and O(1) rollback."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    transformers_gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

    import torch.nn as nn
    from types import SimpleNamespace
    from kvhawk import block_speculation as BS
    from kvhawk import gemma4_26b_engine as G26
    from kvhawk import triton_turboquant_attn as TTQ

    Gemma4RMSNorm = transformers_gemma4.Gemma4RMSNorm

    class _TinyAttn(nn.Module):
        def __init__(self, hd: int = 512, hq: int = 2, hkv: int = 1, hidden: int = 64, store_full: bool = True):
            super().__init__()
            self.head_dim = hd
            self.scaling = hd ** -0.5
            self.store_full_length_kv = store_full
            self.q_proj = nn.Linear(hidden, hq * hd, bias=False)
            self.k_proj = nn.Linear(hidden, hkv * hd, bias=False)
            self.v_proj = nn.Linear(hidden, hkv * hd, bias=False)
            self.o_proj = nn.Linear(hq * hd, hidden, bias=False)
            self.q_norm = Gemma4RMSNorm(hd)
            self.k_norm = Gemma4RMSNorm(hd)
            self.v_norm = Gemma4RMSNorm(hd, with_scale=False)

    class _TinyLayer(nn.Module):
        def __init__(self, store_full: bool = True):
            super().__init__()
            self.self_attn = _TinyAttn(store_full=store_full)
            self.input_layernorm = Gemma4RMSNorm(64)
            self.post_attention_layernorm = Gemma4RMSNorm(64)
            self.pre_feedforward_layernorm = Gemma4RMSNorm(64)
            self.post_feedforward_layernorm = Gemma4RMSNorm(64)
            self.mlp = nn.Sequential(nn.Linear(64, 64, bias=False))

    class _TinyRotary(nn.Module):
        def forward(self, x, position_ids, layer_type=None):
            bsz, seqlen = position_ids.shape
            cos = torch.ones((bsz, seqlen, 512), dtype=x.dtype, device=x.device)
            sin = torch.zeros((bsz, seqlen, 512), dtype=x.dtype, device=x.device)
            return cos, sin

    class _TinyTM(nn.Module):
        def __init__(self, tc):
            super().__init__()
            self.config = tc
            self.unique_layer_types = ["full_attention"]
            self.embed_tokens = nn.Embedding(128, 64)
            self.layers = nn.ModuleList([_TinyLayer(True), _TinyLayer(False)])
            self.norm = Gemma4RMSNorm(64)
            self.rotary_emb = _TinyRotary()

    class _TinyModel(nn.Module):
        def __init__(self, tc):
            super().__init__()
            self.config = SimpleNamespace(text_config=tc)
            self.model = SimpleNamespace(language_model=_TinyTM(tc))
            self.lm_head = nn.Linear(64, 128, bias=False)

    torch.manual_seed(7)
    tc = SimpleNamespace(
        num_hidden_layers=2,
        num_kv_shared_layers=1,
        layer_types=["full_attention", "full_attention"],
        sliding_window=32,
        final_logit_softcapping=None,
    )
    model = _TinyModel(tc).eval()
    tm = model.model.language_model

    # Patch v0.6.1 fused Triton RMSNorm onto the model (CPU-safe deepcopy-isolated MethodType)
    n_patched = G26.patch_gemma4_fused_rmsnorm(model)
    assert n_patched > 0

    cache = TTQ.PreallocTurboQuantKVCache(
        model,
        k_mse_bits=3,
        v_mse_bits=3,
        max_seq_len=32,
        k_codec_mode="pure3b_lloyd_max",
        keep_bf16_live=True,
        bf16_live_cap=32,
    )
    # Seed 4 paged pure3b tokens + 2 exact BF16 header-sink tokens
    kp = TTQ.quantize_keys_pure3b_lloyd_max(torch.randn(1, 1, 4, 512), cache.codecs[0])
    vp = cache.codecs[0].quantize_values(torch.randn(1, 1, 4, 512))
    for fk, t in kp.items():
        cache.buf_k[0][fk][:, :, :4, :].copy_(t)
    for fv, t in vp.items():
        cache.buf_v[0][fv][:, :, :4, :].copy_(t)
    cache.layer_len[0] = 4
    cache.append_bf16_live(0, torch.randn(1, 1, 2, 512) * 4.0, torch.randn(1, 1, 2, 512) * 4.0)
    cache.seq_len = 6

    ids = torch.tensor([[11, 23]], dtype=torch.long)
    snap = cache.snapshot_state()
    with torch.no_grad():
        h_ttq, skv_ttq, pli_ttq, pe_ttq = TTQ._run_chunk_lower_triton(
            tm, tc, 1, cache, ids, start_pos=6, need_shared_kv=True, use_bf16_dot=False
        )
        top_ttq = TTQ._run_upper_batch_triton(
            tm, tc, 1, 2, h_ttq, skv_ttq, pli_ttq, pe_ttq, use_bf16_dot=False
        )

    cache.restore_state(snap)
    with torch.no_grad():
        h_bs, skv_bs, pli_bs, pe_bs = BS._run_chunk_lower_unified(
            tm, tc, 1, cache, ids, start_pos=6, need_shared_kv=True, use_bf16_dot=False
        )
        top_bs = BS._run_upper_batch_unified(
            tm, tc, 1, 2, h_bs, skv_bs, pli_bs, pe_bs, use_bf16_dot=False
        )
        # Cross-accept 6-tuple shared_kv from TTQ into BS._run_upper_batch_unified
        top_cross = BS._run_upper_batch_unified(
            tm, tc, 1, 2, h_ttq, skv_ttq, pli_ttq, pe_ttq, use_bf16_dot=False
        )

    assert float((h_ttq - h_bs).abs().max().item()) == 0.0
    assert float((top_ttq - top_bs).abs().max().item()) == 0.0
    assert float((top_ttq - top_cross).abs().max().item()) == 0.0

    # Gate A3 C=1 FP32 re-evaluation over keep_bf16_live + pure3b_lloyd_max (commit_kv=False & True)
    with torch.no_grad():
        logits_c1_nocommit = BS._eval_exact_c1_fp32_logits_at_step(
            model, tm, tc, 1, 2, cache, tok_id=11, snap_len=6, step_j=0, chunk_len=2, softcap=None, commit_kv=False
        )
        logits_c1_commit = BS._eval_exact_c1_fp32_logits_at_step(
            model, tm, tc, 1, 2, cache, tok_id=11, snap_len=6, step_j=0, chunk_len=2, softcap=None, commit_kv=True
        )
    # O(1) rollback keeping 1 of 2 staged tokens -> bf16_live_len goes 4 -> 3, layer_len stays 4
    rb = cache.truncate_after_verify_o1(snap_len=6, n_keep=1, chunk_len=2)
    assert rb["n_reject"] == 1
    assert rb["recomputed_lower_tokens"] == 0
    assert cache.seq_len == 7
    assert cache.layer_len[0] == 4
    assert cache.bf16_live_len[0] == 3

    cache.restore_state(snap)
    with torch.no_grad():
        h_ref, skv_ref, pli_ref, pe_ref = TTQ._run_chunk_lower_triton(
            tm, tc, 1, cache, torch.tensor([[11]]), start_pos=6, need_shared_kv=True, use_bf16_dot=False
        )
        top_ref = TTQ._run_upper_batch_triton(
            tm, tc, 1, 2, h_ref, skv_ref, pli_ref, pe_ref, use_bf16_dot=False
        )
        logits_ref = model.lm_head(top_ref[:, -1, :]).float()

    assert float((logits_c1_nocommit.float() - logits_ref).abs().max().item()) == 0.0
    assert float((logits_c1_commit.float() - logits_ref).abs().max().item()) == 0.0
