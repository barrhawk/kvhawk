#!/usr/bin/env python3
"""Zero-PyTorch-safe + TRITON_INTERPRET=1 regression suite for KVHawk v0.7.1.

Covers:
  1. Strict Zero-PyTorch top-level import purity for `ridge_kv_bridge`, `kv_block_guard`,
     `refine_kv`, and `benchmarks/v071/eval_v071_ridge_fcd_l4.py` with `torch`/`triton`/
     `transformers`/`modal` actively blocked via `sys.meta_path`.
  2. `KVH-039` `RidgeKVBridge` (same-dim, cross-dim, cross-head, streaming Gram accumulator,
     lambda CV, `.npz`/`.json` SHA-256 tamper rejection, lazy PyTorch solve & RoPE roundtrip).
  3. `KVH-045` `evaluate_functional_cache_divergence` (FCD trap detection, `SAFE_TRANSFER` vs
     `BLOCKED_FCD_ROT`, NaN/Inf rejection, depth buckets, min-probe enforcement).
  4. `KVH-031` `BlockJackMACGuard` & `KVH-044` `KVGuardShadowVerifier` (RFC-2104 exact HMAC-SHA256
     parity, all 5 adversarial fault classes, direct shadow-table 1-bit flip, atomic swap abort,
     `<= 0.11%` shadow memory overhead).
  5. `KVH-034` `RefineKV` (32-token clustering, non-multiple tail handling, exact `expand_ratio=1.0`
     & constant-cluster `expand_ratio=0.0` math, needle cluster expansion, and guarded PyTorch +
     `TRITON_INTERPRET=1` kernel parity across `D in {64, 256, 512}`).
  6. `--dry-run-cpu` runner execution, live L4 report MD-vs-JSON parity, and zero path/IP/token leaks.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_KVHAWK = REPO_ROOT / "src" / "kvhawk"
if str(SRC_KVHAWK) not in sys.path:
    sys.path.insert(0, str(SRC_KVHAWK))

import kv_block_guard as KBG
import refine_kv as RKV
import ridge_kv_bridge as RKB


# ---------------------------------------------------------------------------
# 1. Strict Zero-PyTorch Top-Level Import Purity (Actively Blocking GPU Libs)
# ---------------------------------------------------------------------------
def test_v071_zero_pytorch_import_purity_blocked_meta_path():
    code = r"""
import sys
BLOCKED = {"torch", "triton", "transformers", "modal"}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"Blocked forbidden GPU module at top-level import: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
import ridge_kv_bridge as RKB
import kv_block_guard as KBG
import refine_kv as RKV
import benchmarks.v071.eval_v071_ridge_fcd_l4 as EV

assert RKB.RIDGE_KV_BRIDGE_SCHEMA == "kvhawk.ridge_kv_bridge/v1"
assert KBG.KV_BLOCK_GUARD_SCHEMA == "kvhawk.kv_block_guard/v1"
assert RKV.REFINE_KV_SCHEMA == "kvhawk.refine_kv/v1"
assert EV.SCHEMA_VERSION == "kvhawk.v071.ridge_fcd_security_proof/v1"
leaked = [m for m in BLOCKED if m in sys.modules]
assert not leaked, f"Leaked forbidden modules: {leaked}"
print("ZERO_PYTORCH_BLOCKED_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(SRC_KVHAWK), str(REPO_ROOT)])
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_PYTORCH_BLOCKED_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. KVH-039 RidgeKVBridge + KVH-045 Functional Cache Divergence Tests
# ---------------------------------------------------------------------------
def test_ridge_kv_bridge_same_dim_cross_dim_cross_head_and_streaming():
    rng = np.random.default_rng(1234)
    n_tok = 320
    d_src, d_dst = 16, 16
    x = rng.standard_normal((n_tok, 1, d_src)).astype(np.float32)
    q_orth, _ = np.linalg.qr(rng.standard_normal((d_src, d_dst)))
    bias_true = rng.uniform(-0.5, 0.5, size=(1, 1, d_dst)).astype(np.float32)
    y = (x @ q_orth.astype(np.float32)) + bias_true + 0.01 * rng.standard_normal((n_tok, 1, d_dst)).astype(np.float32)

    bridge = RKB.RidgeKVBridge.fit(
        {4: (x, x * 0.5)},
        {4: (y, y * 0.5)},
        config=RKB.RidgeBridgeConfig(src_model_id="m_a", dst_model_id="m_b", storage_dtype="float32"),
    )
    summary = bridge.summary()
    assert summary["k_val_cosine_mean"] > 0.999
    assert summary["v_val_cosine_mean"] > 0.999
    assert summary["k_val_r2_mean"] > 0.998

    # Streaming normal-equation accumulator matches direct solve_ridge_with_cv_numpy (both raw and normalize_by_n)
    n_tr = 256
    acc = RKB.RidgeNormalEquationAccumulator(d_src, d_dst)
    acc.update(x[:100, 0], y[:100, 0])
    acc.update(x[100:n_tr, 0], y[100:n_tr, 0])
    gram, cross, xm, ym = acc.finalize_centered(fit_intercept=True)
    r_stream = RKB.solve_ridge_from_gram_numpy(gram, cross, xm, ym, x[n_tr:, 0], y[n_tr:, 0], n_train_tokens=n_tr)
    r_direct = RKB.solve_ridge_with_cv_numpy(x[:n_tr, 0], y[:n_tr, 0], x[n_tr:, 0], y[n_tr:, 0])
    assert r_stream.best_lambda == r_direct.best_lambda
    assert np.allclose(r_stream.weight, r_direct.weight, atol=1e-5)
    assert np.allclose(r_stream.bias, r_direct.bias, atol=1e-5)

    gram_n, cross_n, xm_n, ym_n = acc.finalize_centered(fit_intercept=True, normalize_by_n=True)
    r_stream_n = RKB.solve_ridge_from_gram_numpy(gram_n, cross_n, xm_n, ym_n, x[n_tr:, 0], y[n_tr:, 0], n_train_tokens=n_tr)
    r_direct_n = RKB.solve_ridge_with_cv_numpy(x[:n_tr, 0], y[:n_tr, 0], x[n_tr:, 0], y[n_tr:, 0], normalize_by_n=True)
    assert r_stream_n.best_lambda == r_direct_n.best_lambda
    assert np.allclose(r_stream_n.weight, r_direct_n.weight, atol=1e-5)

    # Cross-dim (D=16 -> D=32) + Cross-head (H_src=1 -> H_dst=2)
    w_up = rng.standard_normal((16, 32)).astype(np.float32)
    y_up = np.stack([x[:, 0, :] @ w_up + 0.1, x[:, 0, :] @ (w_up * -0.7) - 0.2], axis=1)
    b_cross = RKB.RidgeKVBridge.fit({0: (x, x)}, {0: (y_up, y_up)})
    assert b_cross.dst_heads_for(0, "k") == [0, 1]
    # 2D input with H_dst > 1 must raise instead of silently dropping heads!
    with pytest.raises(ValueError, match="ambiguous"):
        b_cross.transform_stream_numpy(0, "k", x[:10, 0])
    x_4d = np.transpose(x[:10], (1, 0, 2))[None, ...]  # (1, 1, 10, 16)
    k_mapped, v_mapped = b_cross.transform_layer_numpy(0, x_4d, x_4d)
    assert k_mapped.shape == (1, 2, 10, 32)
    assert v_mapped.shape == (1, 2, 10, 32)
    assert RKB.compute_mean_cosine_numpy(k_mapped[0, 0], y_up[:10, 0]) > 0.999
    assert RKB.compute_mean_cosine_numpy(k_mapped[0, 1], y_up[:10, 1]) > 0.999


def test_ridge_kv_bridge_serialization_sha256_and_edge_cases(tmp_path: Path):
    rng = np.random.default_rng(7)
    # Underdetermined (N_tr=12 < D=24): ridge lambda regularizes cleanly
    x = rng.standard_normal((16, 1, 24)).astype(np.float32)
    y = rng.standard_normal((16, 1, 24)).astype(np.float32)
    bridge = RKB.RidgeKVBridge.fit({0: (x, x)}, {0: (y, y)})
    base = tmp_path / "test_bridge"
    info = bridge.save(base)
    assert info["npz_bytes"] > 0 and len(info["npz_sha256"]) == 64

    reloaded = RKB.RidgeKVBridge.load(base, verify_sha256=True)
    assert np.allclose(
        bridge.transform_stream_numpy(0, "k", x[:4, 0]),
        reloaded.transform_stream_numpy(0, "k", x[:4, 0]),
        atol=1e-5,
    )

    # Corrupt 1 byte of .npz -> SHA-256 verification MUST fail
    npz_path = Path(info["npz_path"])
    raw = bytearray(npz_path.read_bytes())
    raw[-1] ^= 0xFF
    npz_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        RKB.RidgeKVBridge.load(base, verify_sha256=True)

    # Edge cases: NaN/Inf, empty, invalid lambda
    x_nan = x.copy()
    x_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        RKB.RidgeKVBridge.fit({0: (x_nan, x)}, {0: (y, y)})
    with pytest.raises(ValueError):
        RKB.RidgeBridgeConfig(lambda_grid=(0.0, 1.0))
    with pytest.raises(ValueError):
        RKB.RidgeKVBridge.fit({}, {})


def test_kvh045_fcd_gate_catches_trap_and_approves_safe_transfer():
    rng = np.random.default_rng(99)
    vocab = 64
    n = 20
    nat_needle_logits = []
    safe_needle_logits = []
    rot_needle_logits = []
    nat_cont_logits = []
    good_cont_logits = []
    depths = [(i + 0.5) / n for i in range(n)]
    exp = [f"TOK_{i}" for i in range(n)]

    for i in range(n):
        nl = rng.standard_normal(vocab)
        nl[i] += 8.0
        nat_needle_logits.append(nl)
        safe_needle_logits.append(nl + 0.05 * rng.standard_normal(vocab))
        rl = rng.standard_normal(vocab)
        rl[(i + 1) % vocab] += 6.0  # Wrong needle peak!
        rot_needle_logits.append(rl)

        cl = rng.standard_normal(vocab)
        cl[0] += 6.0
        nat_cont_logits.append(cl)
        good_cont_logits.append(cl + 0.1 * rng.standard_normal(vocab))

    # 1. Safe transfer -> SAFE_TRANSFER, no trap
    rep_safe, _ = RKB.evaluate_fcd_from_logits(
        probe_ids=[f"p{i}" for i in range(n)],
        depths=depths,
        expected_needles=exp,
        native_predictions=exp,
        candidate_predictions=exp,
        native_needle_logits=nat_needle_logits,
        candidate_needle_logits=safe_needle_logits,
        native_continuation_logits=nat_cont_logits,
        candidate_continuation_logits=good_cont_logits,
    )
    assert rep_safe.gate_verdict == RKB.GATE_SAFE_TRANSFER
    assert rep_safe.fcd_trap_detected is False
    assert rep_safe.needle_acc_retention == 1.0

    # 2. FCD trap: continuation looks great, needle recall rotted -> BLOCKED_FCD_ROT + fcd_trap_detected=True
    rep_trap, _ = RKB.evaluate_fcd_from_logits(
        probe_ids=[f"p{i}" for i in range(n)],
        depths=depths,
        expected_needles=exp,
        native_predictions=exp,
        candidate_predictions=["WRONG"] * 16 + exp[16:],
        native_needle_logits=nat_needle_logits,
        candidate_needle_logits=rot_needle_logits,
        native_continuation_logits=nat_cont_logits,
        candidate_continuation_logits=good_cont_logits,
    )
    assert rep_trap.gate_verdict == RKB.GATE_BLOCKED_FCD_ROT
    assert rep_trap.fcd_trap_detected is True
    assert rep_trap.continuation_top1_agreement >= 0.9
    assert rep_trap.candidate_needle_exact_acc == pytest.approx(0.20)

    # 3. NaN logit -> KL == +inf -> BLOCKED_FCD_ROT
    bad_logits = [x.copy() for x in safe_needle_logits]
    bad_logits[0][0] = np.nan
    assert RKB.compute_logit_kl_numpy(nat_needle_logits[0], bad_logits[0]) == float("inf")
    rep_nan, _ = RKB.evaluate_fcd_from_logits(
        probe_ids=[f"p{i}" for i in range(n)],
        depths=depths,
        expected_needles=exp,
        native_predictions=exp,
        candidate_predictions=exp,
        native_needle_logits=nat_needle_logits,
        candidate_needle_logits=bad_logits,
        native_continuation_logits=nat_cont_logits,
        candidate_continuation_logits=good_cont_logits,
    )
    assert rep_nan.gate_verdict == RKB.GATE_BLOCKED_FCD_ROT

    # 4. Empty samples, insufficient probes (< 16), negative KL, and NaN depth -> BLOCKED_FCD_ROT
    assert RKB.evaluate_functional_cache_divergence([]).gate_verdict == RKB.GATE_BLOCKED_FCD_ROT
    short_sample = RKB.FCDProbeSample("p0", 0.5, "A", "A", "A", True, True, 0.01, True, 0.01)
    assert RKB.evaluate_functional_cache_divergence([short_sample], enforce_min_probes=True).gate_verdict == RKB.GATE_BLOCKED_FCD_ROT
    neg_kl_samples = [
        RKB.FCDProbeSample(f"p{i}", 0.5, "A", "A", "A", True, True, -1.0, True, 0.01) for i in range(16)
    ]
    assert RKB.evaluate_functional_cache_divergence(neg_kl_samples).gate_verdict == RKB.GATE_BLOCKED_FCD_ROT
    nan_depth_samples = [
        RKB.FCDProbeSample(f"p{i}", float("nan") if i == 0 else 0.5, "A", "A", "A", True, True, 0.01, True, 0.01)
        for i in range(16)
    ]
    rep_nd = RKB.evaluate_functional_cache_divergence(nan_depth_samples)
    assert rep_nd.gate_verdict == RKB.GATE_BLOCKED_FCD_ROT
    assert any("invalid_depth_fraction" in r for r in rep_nd.blocking_reasons)


# ---------------------------------------------------------------------------
# 3. KVH-031 BlockJack MAC + KVH-044 KVGuard 5-Invariant Tests
# ---------------------------------------------------------------------------
class _DummySlab:
    def __init__(self, slab_id: str, ptr: int, seq_len: int, capacity: int, nbytes: int):
        self.slab_id = slab_id
        self._ptr = ptr
        self.seq_len = seq_len
        self.capacity = capacity
        self.nbytes = nbytes

    def data_ptrs(self) -> dict[str, int]:
        return {"k_idx": self._ptr}


class _DummyHandle:
    def __init__(self, pool0: _DummySlab):
        self.pool0 = pool0
        self.total_len = pool0.seq_len

    def swap_pool0_slab(self, new_pool0: _DummySlab) -> _DummySlab:
        old = self.pool0
        self.pool0 = new_pool0
        self.total_len = new_pool0.seq_len
        return old


def test_blockjack_rfc2104_parity_and_all_5_fault_classes():
    bj = KBG.BlockJackMACGuard()
    key32 = b"0123456789abcdef0123456789abcdef"
    key99 = b"Z" * 99
    bj.register_tenant("tenant_alpha", key32)
    bj.register_tenant("tenant_beta", key99)

    # Bitwise RFC-2104 parity check (32B and >64B keys)
    mac_a = bj.compute_mac("tenant_alpha", "slab0", 0x7F0000100000, 1024, 1, logical_block_id=4)
    msg_a = b"KVH-BJ1\x00" + struct.pack(">QQQQQQ", 12, 5, 0x7F0000100000, 1024, 1, 4) + b"tenant_alphaslab0"
    assert mac_a == hmac.digest(key32, msg_a, "sha256")

    mac_b = bj.compute_mac("tenant_beta", "s1", 0x7F0000200000, 512, 2, logical_block_id=9)
    msg_b = b"KVH-BJ1\x00" + struct.pack(">QQQQQQ", 11, 2, 0x7F0000200000, 512, 2, 9) + b"tenant_betas1"
    assert mac_b == hmac.digest(key99, msg_b, "sha256")

    kvg = KBG.KVGuardShadowVerifier(initial_capacity=16)
    s_a1 = _DummySlab("alpha_g1", 0x10000000, 1024, 2048, 2 * 1024 * 1024)
    s_b1 = _DummySlab("beta_g1", 0x20000000, 1024, 2048, 2 * 1024 * 1024)
    h_alpha = _DummyHandle(s_a1)

    m_a1 = bj.sign_entry("tenant_alpha", s_a1.slab_id, s_a1, s_a1.seq_len, 1, logical_block_id=0)
    bj.verify_and_swap_pool0_slab(h_alpha, s_a1, tenant_id="tenant_alpha", generation_id=1, expected_mac=m_a1, layer_idx=0, kv_guard=kvg)

    bj.bind_block_table_entry("tenant_alpha", 10, "blk_a10", 0x30000000, 1024, 1, capacity=2048, stride_bytes=64, kv_guard=kvg, allocated_bytes=2048 * 64)
    bj.bind_block_table_entry("tenant_beta", 10, "blk_b10", 0x40000000, 1024, 1, capacity=2048, stride_bytes=64, kv_guard=kvg, allocated_bytes=2048 * 64)

    # Clean lookup passes & shadow overhead <= 0.11%
    assert bj.lookup_block_table_entry("tenant_alpha", 10, kv_guard=kvg).data_ptr == 0x30000000
    ov = kvg.memory_overhead_report(active_kv_bytes=4 * 1024 * 1024)
    assert ov["bytes_per_entry"] == 64
    assert ov["within_0_11_pct_budget"] is True

    # Fault 1: Cross-tenant redirect (MAC mismatch + Inv-2 physical overlap) + atomic abort
    s_overlap = _DummySlab("overlap_b", 0x40000100, 1024, 2048, 2048 * 64)  # inside tenant_beta's [0x40000000, +128KB)
    m_ov = bj.sign_entry("tenant_alpha", s_overlap.slab_id, s_overlap, s_overlap.seq_len, 2, logical_block_id=0)
    with pytest.raises(KBG.KVGuardInvariantError) as exc1:
        bj.verify_and_swap_pool0_slab(h_alpha, s_overlap, tenant_id="tenant_alpha", generation_id=2, expected_mac=m_ov, layer_idx=0, kv_guard=kvg)
    assert exc1.value.invariant_id == 2
    assert h_alpha.pool0 is s_a1  # atomic abort preserved!

    # Fault 2: 1-bit Rowhammer flip in block table AND directly in shadow table
    e = bj.get_raw_block_table_entry("tenant_alpha", 10)
    e.data_ptr ^= 1
    with pytest.raises(KBG.BlockJackFaultError):
        bj.lookup_block_table_entry("tenant_alpha", 10, kv_guard=None)
    with pytest.raises(KBG.KVGuardInvariantError) as exc2:
        kvg.verify_block_lookup(
            tenant_id="tenant_alpha", logical_block_id=10, physical_ptr=e.data_ptr,
            seq_len=e.seq_len, capacity=e.capacity, stride_bytes=e.stride_bytes, generation_id=e.generation_id,
        )
    assert exc2.value.invariant_id == 5
    e.data_ptr ^= 1  # restore

    # Direct 1-bit flip inside raw shadow array parity word
    slot = kvg._slot_index[("tenant_alpha", 10)]
    kvg._shadow[slot]["parity64"] ^= np.uint64(1)
    with pytest.raises(KBG.KVGuardInvariantError) as exc2b:
        bj.lookup_block_table_entry("tenant_alpha", 10, kv_guard=kvg)
    assert exc2b.value.invariant_id == 5
    kvg._shadow[slot]["parity64"] ^= np.uint64(1)  # restore

    # Fault 3: Stale generation replay
    s_a2 = _DummySlab("alpha_g2", 0x50000000, 1024, 2048, 2 * 1024 * 1024)
    m_stale = bj.sign_entry("tenant_alpha", s_a2.slab_id, s_a2, s_a2.seq_len, 1, logical_block_id=0)
    with pytest.raises(KBG.KVGuardInvariantError) as exc3:
        bj.verify_and_swap_pool0_slab(h_alpha, s_a2, tenant_id="tenant_alpha", generation_id=1, expected_mac=m_stale, layer_idx=0, kv_guard=kvg)
    assert exc3.value.invariant_id == 3

    # Fault 4: Zombie tombstone read & non-monotonic tombstone
    kvg.tombstone_block("tenant_alpha", 10, generation_id=5)
    with pytest.raises(KBG.KVGuardInvariantError) as exc4:
        bj.lookup_block_table_entry("tenant_alpha", 10, kv_guard=kvg)
    assert exc4.value.invariant_id == 1
    with pytest.raises(KBG.KVGuardInvariantError) as exc4b:
        kvg.tombstone_block("tenant_alpha", 10, generation_id=4)
    assert exc4b.value.invariant_id == 1

    # Fault 5: OOB seq_len & invalid stride
    with pytest.raises(KBG.KVGuardInvariantError) as exc5:
        kvg.verify_block_lookup(
            tenant_id="tenant_beta", logical_block_id=10, physical_ptr=0x40000000,
            seq_len=2049, capacity=2048, stride_bytes=64, generation_id=1,
        )
    assert exc5.value.invariant_id == 4


def test_kvguard_atomicity_partial_buffer_aliasing_point_overlap_pool0_parity_and_reclaim():
    kvg = KBG.KVGuardShadowVerifier(initial_capacity=8)

    # 1. Atomicity: Inv-4 failure or negative gen/block_id MUST NOT leak state into _physical_owners or _used_slots
    with pytest.raises(KBG.KVGuardInvariantError) as e_oob:
        kvg.register_block(
            tenant_id="bad", logical_block_id=0, physical_ptr=0x50000,
            seq_len=100, capacity=10, stride_bytes=64, generation_id=1, allocated_bytes=1024,
        )
    assert e_oob.value.invariant_id == 4
    assert 0x50000 not in kvg._physical_owners
    assert kvg._used_slots == 0

    with pytest.raises(ValueError):
        kvg.register_block(
            tenant_id="bad", logical_block_id=0, physical_ptr=0x60000,
            seq_len=1, capacity=10, stride_bytes=64, generation_id=-1, allocated_bytes=1024,
        )
    assert 0x60000 not in kvg._physical_owners
    assert kvg._used_slots == 0

    # 2. Partial-buffer cross-tenant aliasing on multi-buffer slabs caught by Inv-2
    class _MultiSlab:
        def __init__(self, k_ptr: int, v_ptr: int):
            self._ptrs = {"k_idx": k_ptr, "v_idx": v_ptr}
        def data_ptrs(self) -> dict[str, int]:
            return self._ptrs

    kvg.register_block(
        tenant_id="tenant_a", logical_block_id=1, physical_ptr=_MultiSlab(0x100000, 0x200000),
        seq_len=16, capacity=64, stride_bytes=64, generation_id=1, allocated_bytes=4096,
    )
    with pytest.raises(KBG.KVGuardInvariantError) as e_alias:
        kvg.register_block(
            tenant_id="tenant_b", logical_block_id=1, physical_ptr=_MultiSlab(0x100000, 0x900000),
            seq_len=16, capacity=64, stride_bytes=64, generation_id=1, allocated_bytes=4096,
        )
    assert e_alias.value.invariant_id == 2

    # 3. Point-in-range overlap (allocated_bytes=0 inside foreign [base, base+len)) caught by Inv-2
    kvg.register_block(
        tenant_id="tenant_a", logical_block_id=2, physical_ptr=0x300000,
        seq_len=16, capacity=64, stride_bytes=64, generation_id=1, allocated_bytes=4096,
    )
    with pytest.raises(KBG.KVGuardInvariantError) as e_pt:
        kvg.register_block(
            tenant_id="tenant_b", logical_block_id=2, physical_ptr=0x300800,
            seq_len=16, capacity=64, stride_bytes=64, generation_id=1, allocated_bytes=0,
        )
    assert e_pt.value.invariant_id == 2

    # 4. Existing Pool-0 shadow slot Rowhammer flip caught by Inv-5 on next Pool-0 swap
    kvg.verify_and_record_pool0_swap(
        tenant_id="tenant_a", layer_idx=4, slab_id="p0_g1", physical_ptr=0x400000,
        seq_len=16, capacity=64, stride_bytes=64, generation_id=1, allocated_bytes=4096,
    )
    p0_sid = (1 << 62) | 4
    p0_slot = kvg._slot_index[("tenant_a", p0_sid)]
    kvg._shadow[p0_slot]["parity64"] ^= np.uint64(1)
    with pytest.raises(KBG.KVGuardInvariantError) as e_p0p:
        kvg.verify_and_record_pool0_swap(
            tenant_id="tenant_a", layer_idx=4, slab_id="p0_g2", physical_ptr=0x500000,
            seq_len=16, capacity=64, stride_bytes=64, generation_id=2, allocated_bytes=4096,
        )
    assert e_p0p.value.invariant_id == 5
    kvg._shadow[p0_slot]["parity64"] ^= np.uint64(1)  # restore

    # 5. Safe pointer recycling across tenants after tombstone + release (refuses live release; keeps Inv-1 zero-zombie)
    with pytest.raises(KBG.KVGuardInvariantError) as e_live:
        kvg.release_tombstoned_block("tenant_a", 2)  # still live -> MUST reject!
    assert e_live.value.invariant_id == 1

    kvg.tombstone_block("tenant_a", 2, generation_id=5, release_physical_slot=True)
    # Recycled address 0x300000 can now be cleanly claimed by tenant_b!
    kvg.register_block(
        tenant_id="tenant_b", logical_block_id=2, physical_ptr=0x300000,
        seq_len=16, capacity=64, stride_bytes=64, generation_id=1, allocated_bytes=4096,
    )
    # Tenant A's tombstoned logical block MUST STILL fail Inv-1 zombie read!
    with pytest.raises(KBG.KVGuardInvariantError) as e_zomb:
        kvg.verify_block_lookup(
            tenant_id="tenant_a", logical_block_id=2, physical_ptr=0x300000,
            seq_len=16, capacity=64, stride_bytes=64, generation_id=1,
        )
    assert e_zomb.value.invariant_id == 1


# ---------------------------------------------------------------------------
# 4. KVH-034 RefineKV NumPy + Guarded PyTorch/Triton Parity Tests
# ---------------------------------------------------------------------------
def test_refine_kv_numpy_exact_bounds_and_needle_preservation():
    rng = np.random.default_rng(2026)
    # Non-multiple length N=270 (9 clusters, last cluster count=14)
    q = rng.standard_normal((1, 4, 1, 32)).astype(np.float32)
    k = rng.standard_normal((1, 1, 270, 32)).astype(np.float32)
    v = rng.standard_normal((1, 1, 270, 32)).astype(np.float32)
    idx = RKV.RefineKVIndexNumpy.build(k, v, cluster_size=32)
    assert idx.num_clusters == 9
    assert int(idx.counts[-1]) == 14

    o_full = RKV.full_attention_numpy(q, k, v)
    o_100 = RKV.refine_kv_attention_numpy(q, k, v, idx, expand_ratio=1.0)
    assert np.max(np.abs(o_full - o_100)) < 1e-5

    # Constant-within-cluster KV -> expand_ratio=0.0 (pure coarse) MUST be mathematically exact!
    k_const = np.repeat(rng.standard_normal((1, 1, 8, 32)).astype(np.float32), 32, axis=2)
    v_const = np.repeat(rng.standard_normal((1, 1, 8, 32)).astype(np.float32), 32, axis=2)
    idx_c = RKV.RefineKVIndexNumpy.build(k_const, v_const, cluster_size=32)
    assert float(np.max(idx_c.delta_c)) < 1e-5
    o_c_full = RKV.full_attention_numpy(q, k_const, v_const)
    o_c_0 = RKV.refine_kv_attention_numpy(q, k_const, v_const, idx_c, expand_ratio=0.0)
    assert np.max(np.abs(o_c_full - o_c_0)) < 1e-5

    # Planted needle in correlated clusters -> selected for expansion & cosine >= 0.999
    base_k = np.repeat(rng.standard_normal((1, 1, 16, 32)).astype(np.float32) * 0.5, 32, axis=2)
    base_k += 0.08 * rng.standard_normal(base_k.shape).astype(np.float32)
    base_v = np.repeat(rng.standard_normal((1, 1, 16, 32)).astype(np.float32), 32, axis=2)
    needle_pos = 7 * 32 + 13
    needle_k = rng.standard_normal((32,)).astype(np.float32)
    needle_k = needle_k / np.linalg.norm(needle_k) * 8.0
    base_k[0, 0, needle_pos] = needle_k
    base_v[0, 0, needle_pos] = np.ones((32,), dtype=np.float32) * 5.0
    q_n = np.broadcast_to((needle_k / np.linalg.norm(needle_k) * 4.0)[None, None, None, :], (1, 4, 1, 32)).copy()
    idx_n = RKV.RefineKVIndexNumpy.build(base_k, base_v, cluster_size=32)
    o_ref_n = RKV.full_attention_numpy(q_n, base_k, base_v)
    o_rk_n, meta = RKV.refine_kv_attention_numpy(q_n, base_k, base_v, idx_n, expand_ratio=0.25, return_metadata=True)
    assert 7 in set(meta["selected_clusters"][0, 0].tolist())
    assert RKB.compute_mean_cosine_numpy(o_rk_n.reshape(-1, 32), o_ref_n.reshape(-1, 32)) >= 0.999

    # Edge cases: N=1 < cluster_size, empty N=0, invalid expand_ratio, stale/mismatched index
    o_one = RKV.refine_kv_attention_numpy(q, k[:, :, :1, :], v[:, :, :1, :], expand_ratio=0.25)
    assert np.allclose(o_one, RKV.full_attention_numpy(q, k[:, :, :1, :], v[:, :, :1, :]), atol=1e-5)
    with pytest.raises(ValueError):
        RKV.RefineKVIndexNumpy.build(k[:, :, :0, :], v[:, :, :0, :])
    with pytest.raises(ValueError):
        RKV.refine_kv_attention_numpy(q, k, v, idx, expand_ratio=1.5)
    with pytest.raises(ValueError, match="RefineKVIndex shape mismatch"):
        RKV.refine_kv_attention_numpy(q, k[:, :, :128, :], v[:, :, :128, :], idx, expand_ratio=0.25)


def test_torch_ridge_rope_and_triton_refine_kv_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(42)
    # 1. Torch Ridge parity with NumPy Ridge (both standard cross-dim AND same-dim anchor_to_identity + normalize_by_n!)
    x_tr = torch.randn(120, 16)
    y_tr = x_tr @ torch.randn(16, 24) + 0.3
    x_va = torch.randn(30, 16)
    y_va = x_va @ torch.randn(16, 24) + 0.3
    r_np = RKB.solve_ridge_with_cv_numpy(x_tr.numpy(), y_tr.numpy(), x_va.numpy(), y_va.numpy())
    r_pt = RKB.solve_ridge_with_cv_torch(x_tr, y_tr, x_va, y_va, use_fp64=True, device="cpu")
    assert r_np.best_lambda == r_pt.best_lambda
    assert np.allclose(r_np.weight, r_pt.weight, atol=1e-5)
    assert np.allclose(r_np.bias, r_pt.bias, atol=1e-5)

    y_id_tr = x_tr + 0.05 * torch.randn(120, 16) + 0.1
    y_id_va = x_va + 0.05 * torch.randn(30, 16) + 0.1
    r_np_id = RKB.solve_ridge_with_cv_numpy(
        x_tr.numpy(), y_id_tr.numpy(), x_va.numpy(), y_id_va.numpy(),
        anchor_to_identity=True, normalize_by_n=True,
    )
    r_pt_id = RKB.solve_ridge_with_cv_torch(
        x_tr, y_id_tr, x_va, y_id_va,
        anchor_to_identity=True, normalize_by_n=True, use_fp64=True, device="cpu",
    )
    assert r_np_id.best_lambda == r_pt_id.best_lambda
    assert np.allclose(r_np_id.weight, r_pt_id.weight, atol=1e-5)
    assert np.allclose(r_np_id.bias, r_pt_id.bias, atol=1e-5)
    for k_lam in r_np_id.lambda_cv_table:
        assert r_np_id.lambda_cv_table[k_lam]["val_cosine"] == pytest.approx(
            r_pt_id.lambda_cv_table[k_lam]["val_cosine"], abs=1e-6
        )
        assert r_np_id.lambda_cv_table[k_lam]["val_r2"] == pytest.approx(
            r_pt_id.lambda_cv_table[k_lam]["val_r2"], abs=1e-6
        )

    # 2. Exact Gemma-4 NeoX proportional-RoPE + YaRN mscale apply/unapply roundtrip
    k_pre = torch.randn(1, 2, 19, 64)
    theta_half = torch.randn(1, 19, 32)
    theta_half[..., 16:] = 0.0  # proportional-RoPE NoPE dims (inv_freq == 0)
    theta = torch.cat([theta_half, theta_half], dim=-1)  # NeoX paired halves
    mscale = 1.21
    cos = torch.cos(theta) * mscale
    sin = torch.sin(theta) * mscale
    k_post = RKB.apply_rope_torch(k_pre, cos, sin, unsqueeze_dim=1)
    k_rec = RKB.unapply_rope_torch(k_post, cos, sin, unsqueeze_dim=1)
    assert float((k_pre - k_rec).abs().max().item()) < 1e-5

    # 3. RefineKV NumPy <-> PyTorch <-> Triton parity, non-contiguous Q, stale index rejection, & FP32 non-aliasing
    can_triton = torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET", "0") == "1"
    for d in (64, 256, 512):
        q = torch.randn(2, 8, 1, d)
        k = torch.randn(2, 2, 137, d)
        v = torch.randn(2, 2, 137, d)
        idx = RKV.RefineKVIndex.build(k, v, cluster_size=32)
        o_pt_full = RKV.refine_kv_attention_pytorch(q, k, v, idx, expand_ratio=1.0)
        o_sdpa = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        assert float((o_pt_full - o_sdpa).abs().max().item()) < 1e-4

        o_pt_25, m_pt = RKV.refine_kv_attention_pytorch(q, k, v, idx, expand_ratio=0.25, return_metadata=True)
        if d == 64:
            # Verify exact NumPy <-> PyTorch parity for both pin_boundary_clusters=True and False
            for pin in (True, False):
                o_np_p, m_np_p = RKV.refine_kv_attention_numpy(
                    q.numpy(), k.numpy(), v.numpy(), expand_ratio=0.25, pin_boundary_clusters=pin, return_metadata=True
                )
                o_pt_p, m_pt_p = RKV.refine_kv_attention_pytorch(
                    q, k, v, idx, expand_ratio=0.25, pin_boundary_clusters=pin, return_metadata=True
                )
                assert float(np.max(np.abs(o_np_p - o_pt_p.numpy()))) < 1e-4
                assert set(m_np_p["selected_clusters"][0, 0].tolist()) == set(m_pt_p["selected_clusters"][0, 0].tolist())

            # Verify non-contiguous transposed Q (standard transformer attention layout) works cleanly
            q_trans = torch.randn(2, 3, 8, d).transpose(1, 2)
            assert not q_trans.is_contiguous()
            o_nc = RKV.refine_kv_attention_pytorch(q_trans, k, v, idx, expand_ratio=1.0)
            o_nc_ref = F.scaled_dot_product_attention(q_trans, k, v, enable_gqa=True)
            assert float((o_nc - o_nc_ref).abs().max().item()) < 1e-4

            # Verify stale/mismatched index raises ValueError
            with pytest.raises(ValueError, match="RefineKVIndex shape mismatch"):
                RKV.refine_kv_attention_pytorch(q, k[:, :, :64, :], v[:, :, :64, :], idx, expand_ratio=0.25)

        if can_triton:
            pytest.importorskip("triton")
            o_tr_25 = RKV.refine_kv_attention_triton(q, k, v, idx, expand_ratio=0.25)
            o_tr_full = RKV.refine_kv_attention_triton(q, k, v, idx, expand_ratio=1.0)
            assert float((o_pt_25 - o_tr_25).abs().max().item()) < 1e-4
            assert float((o_tr_full - o_sdpa).abs().max().item()) < 1e-4

            if d == 64:
                # Verify consecutive FP32 Triton calls NEVER alias/corrupt previous output tensor!
                q_other = torch.randn(2, 8, 1, d) * 4.0
                o_tr_snap = o_tr_25.clone()
                o_tr_other = RKV.refine_kv_attention_triton(q_other, k, v, idx, expand_ratio=0.25)
                assert o_tr_25 is not o_tr_other
                assert float((o_tr_25 - o_tr_snap).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Eval Runner --dry-run-cpu + Hygiene Leak Guard
# ---------------------------------------------------------------------------
def test_eval_runner_dry_run_cpu(tmp_path: Path):
    out_json = tmp_path / "dry_out.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(SRC_KVHAWK), str(REPO_ROOT)])
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "v071" / "eval_v071_ridge_fcd_l4.py"),
            "--dry-run-cpu",
            "--output",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert data["exp1_dry"]["fcd_naive_verdict"] == "BLOCKED_FCD_ROT"
    assert data["exp1_dry"]["fcd_ridge_verdict"] == "SAFE_TRANSFER"


def test_v071_live_report_json_md_parity_and_cu_ledger():
    rep_json = REPO_ROOT / "results" / "v071_ridge_fcd_security_report.json"
    rep_md = REPO_ROOT / "results" / "V071_RIDGE_FCD_SECURITY_REPORT.md"
    assert rep_json.is_file(), f"Missing {rep_json}"
    assert rep_md.is_file(), f"Missing {rep_md}"

    data = json.loads(rep_json.read_text(encoding="utf-8"))
    md = rep_md.read_text(encoding="utf-8")

    # Provenance & CU ledger arithmetic
    assert data["schema"] == "kvhawk.v071.ridge_fcd_security_report/v1"
    assert data["version"] == "v0.7.1"
    assert data["branch"] == "feat/v071-ridge-fcd-security"
    assert data["strict_colab_only_zero_modal"] is True
    assert data["modal_used"] is False
    assert data["all_experiments_passed"] is True
    assert data["hardware"]["gpu_name"] == "NVIDIA L4"
    assert data["hardware"]["compute_capability"] == "sm_89"

    cu = data["cu_ledger"]
    assert cu["hard_ceiling_cu"] == 4.50
    assert cu["within_ceiling"] is True
    assert cu["active_v071_ridge_sessions_post_run"] == 0
    wall_s_sum = sum(s["elapsed_seconds"] for s in cu["sessions"])
    wall_cu_sum = round(sum(s["est_l4_wall_cu"] for s in cu["sessions"]), 4)
    assert wall_s_sum == cu["total_l4_wall_seconds"]
    assert abs(wall_cu_sum - cu["estimated_l4_wall_cu"]) < 1e-4
    assert cu["estimated_l4_wall_cu"] <= cu["hard_ceiling_cu"]
    assert abs((cu["pre_launch_account_cu"] - cu["post_stop_account_cu"]) - cu["gross_account_delta_cu"]) < 1e-4

    # Exp 1 arithmetic
    e1 = data["live_l4_proof"]["exp1_ridge_kv_same_arch_e2b"]
    assert e1["passed"] is True
    assert e1["identity_roundtrip_sanity"]["top1_match"] is True
    assert e1["identity_roundtrip_sanity"]["kl_nats"] < 0.001
    assert e1["bridge_artifact"]["sha256_roundtrip_verified"] is True
    assert e1["fcd_ridge_kv_bridge"]["candidate_needle_exact_acc"] > e1["fcd_naive_zero_bridge"]["candidate_needle_exact_acc"]
    assert e1["fcd_ridge_kv_bridge"]["needle_logit_kl_mean"] < e1["fcd_naive_zero_bridge"]["needle_logit_kl_mean"]
    assert e1["rank_bottleneck_d256_to_d512_stress"]["fcd_report"]["gate_verdict"] == "BLOCKED_FCD_ROT"
    assert e1["rank_bottleneck_d256_to_d512_stress"]["fcd_report"]["fcd_trap_detected"] is True

    # Exp 2 arithmetic (live 26B-A4B W4A16 honest FCD trap block)
    e2 = data["live_l4_proof"]["exp2_cross_size_e2b_to_26b_w4a16"]
    assert e2["passed"] is True
    assert e2["skipped"] is False
    assert e2["fcd_cross_size_report"]["gate_verdict"] == "BLOCKED_FCD_ROT"
    assert e2["fcd_cross_size_report"]["fcd_trap_detected"] is True

    # Exp 3 arithmetic (5/5 faults, 0% FPR, <= 0.11% overhead, < 5us / < 10us)
    e3 = data["live_l4_proof"]["exp3_blockjack_kvguard_cuda"]
    assert e3["passed"] is True
    assert e3["fault_classes_detected"] == 5 and e3["detection_rate"] == 1.0
    assert e3["clean_false_positives"] == 0 and e3["clean_fpr"] == 0.0
    assert e3["shadow_memory_overhead"]["within_0_11_pct_budget"] is True
    assert e3["shadow_memory_overhead"]["live_overhead_pct"] <= 0.11
    assert e3["latency_us"]["blockjack_mac_p50_us"] < 5.0
    assert e3["latency_us"]["combined_blockjack_kvguard_p50_us"] < 10.0
    assert e3["pool1_data_ptrs_untouched"] is True

    # Exp 4 arithmetic (32K real E2B KV, 32x coarse index, >=0.99 cos, 16/16 needles, >2x vs SDPA)
    e4 = data["live_l4_proof"]["exp4_refine_kv_32k_l4"]
    assert e4["passed"] is True
    assert e4["coarse_compression_ratio_x"] == 32.0
    assert e4["expand_ratio_sweep"]["0.25"]["output_cosine_vs_exact_fp32"] >= 0.99
    assert e4["expand_ratio_sweep"]["0.20"]["speedup_vs_full_sdpa_x"] >= 2.5
    for ratio in ("0.10", "0.20", "0.25"):
        assert e4["needle_preservation_16"][ratio]["needle_clusters_expanded"] == 16
        assert e4["needle_preservation_16"][ratio]["needles_preserved_cos_ge_0_99"] == 16

    # Headline MD-vs-JSON numeric parity tokens (including exact bridge artifact size)
    art = e1["bridge_artifact"]
    for tok in (
        f"{art['total_bytes']:,} B",
        f"{art['total_mib']:.4f} MiB",
        "0.7722 CU",
        "4.50 CU",
        "2299.84 CU",
        "2293.73 CU",
        "0.913227",
        "0.836376",
        "87.5%",
        "0.6617",
        "15,856.8 MiB",
        "93.75%",
        "8.1410",
        "BLOCKED_FCD_ROT",
        "0.016108%",
        "3.020 us",
        "5.027 us",
        "0.9574 ms",
        "2.943x",
        "0.992487",
        "16/16",
    ):
        assert tok in md, f"Missing headline token {tok!r} in V071_RIDGE_FCD_SECURITY_REPORT.md"


def test_v071_zero_path_ip_token_leaks():
    forbidden = [
        re.compile(r"/home/[A-Za-z0-9_.-]+/"),
        re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
        re.compile(r"\b100\.68\.\d+\.\d+\b"),
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    ]
    paths = [
        REPO_ROOT / "src" / "kvhawk" / "ridge_kv_bridge.py",
        REPO_ROOT / "src" / "kvhawk" / "kv_block_guard.py",
        REPO_ROOT / "src" / "kvhawk" / "refine_kv.py",
        REPO_ROOT / "benchmarks" / "v071" / "eval_v071_ridge_fcd_l4.py",
        Path(__file__).resolve(),
    ]
    for opt in (
        REPO_ROOT / "results" / "v071_ridge_fcd_security_report.json",
        REPO_ROOT / "results" / "V071_RIDGE_FCD_SECURITY_REPORT.md",
    ):
        if opt.is_file():
            paths.append(opt)
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        for rx in forbidden:
            m = rx.search(txt)
            assert m is None, f"Forbidden leak {m.group(0)!r} found in {p.name}"
