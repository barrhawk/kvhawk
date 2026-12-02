"""KVHawk v1.1.0 Sprint 2 — CPU unit tests for Live Mid-Sentence Decode-Time Retrieval.

Covers:
  - Strict ZERO_TORCH_OK import hygiene (`torch` never imported)
  - LOCKS-SVD (KVH-231) rank-4 Int8 quantization accuracy, byte footprint, `< 0.5 ms` CPU scoring
  - In-repo vs Unseen-Module ablation: LOCKS-SVD eliminates FixedProjectionIndex blind directions
  - KV-Rescue (KVH-209) Shannon entropy, LZ-compressibility ratio, mid-sentence trigger,
    cooldown/max-page-in guards, and 100% (10/10) synthetic loop-trap catch rate
  - MidSentencePageInController virtual RoPE offset & BOS-strip planning
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from kvhawk.decode_time_retrieval import (
    FixedProjectionIndex,
    KVRescueConfig,
    KVRescueGuard,
    LOCKSSVDIndex,
    MidSentencePageInController,
    build_locks_svd_entry,
    evaluate_recall_at_k,
    lz_compressibility_ratio,
    quantize_basis_int8,
    shannon_entropy_bits,
)


def test_zero_torch_ok() -> None:
    """`kvhawk.decode_time_retrieval` must never import torch or triton."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules


def test_locks_svd_int8_quantization_and_footprint() -> None:
    rng = np.random.default_rng(42)
    dim, rank, n_tok = 512, 4, 192
    # Construct a page with clear rank-4 structure + small noise
    true_basis, _ = np.linalg.qr(rng.standard_normal((dim, rank)).astype(np.float32))
    coeffs = rng.standard_normal((n_tok, rank)).astype(np.float32) * np.array([4.0, 2.5, 1.5, 1.0], dtype=np.float32)
    vectors = coeffs @ true_basis.T + 0.05 * rng.standard_normal((n_tok, dim)).astype(np.float32)

    entry = build_locks_svd_entry(
        page_id="page_0",
        file_path="src/kvhawk/router.py",
        vectors=vectors,
        rank=rank,
        bos_strip=1,
    )
    assert entry.u_int8.dtype == np.int8
    assert entry.u_int8.shape == (dim, rank)
    assert entry.u_scales.shape == (rank,)
    assert entry.singular_values.shape == (rank,)
    # 512 * 4 * 1 B + 4*4 B + 4*4 B = 2080 bytes (~2.03 KiB)
    assert entry.index_bytes == dim * rank + 2 * rank * 4

    # Quantization fidelity check
    u_deq = entry.dequantize_basis()
    # Subspace overlap ||true_basis^T u_deq||_F^2 / rank should be ~1.0
    subspace_overlap = float(np.sum((true_basis.T @ u_deq) ** 2)) / rank
    assert subspace_overlap > 0.99, f"Expected >0.99 subspace overlap, got {subspace_overlap}"

    # Direct quantize_basis_int8 check
    q, sc = quantize_basis_int8(true_basis)
    recon = q.astype(np.float32) * sc.reshape(1, -1)
    cos = float(np.mean(np.sum(true_basis * recon, axis=0) / np.linalg.norm(recon, axis=0)))
    assert cos > 0.999


def test_locks_svd_beats_fixed_projection_on_unseen_modules_and_is_sub_half_ms() -> None:
    """Prove LOCKS-SVD solves fixed-projection blind directions on unseen external modules."""
    rng = np.random.default_rng(1337)
    dim = 256
    rank = 4
    n_in_repo = 16
    n_unseen = 16
    n_tok = 96

    # Orthogonal split: in-repo pages live in dims [0:64], unseen external pages live in dims [64:256]
    locks_idx = LOCKSSVDIndex(rank=rank)
    fixed_idx = FixedProjectionIndex(proj_dim=rank)

    in_repo_train_vecs: list[np.ndarray] = []
    page_vectors: list[tuple[str, str, np.ndarray, str, np.ndarray]] = []

    for i in range(n_in_repo):
        # Each in-repo page occupies a distinct 4D subspace inside dims [0:64]
        sub_idx = rng.choice(64, size=12, replace=False)
        raw_b = np.zeros((dim, rank), dtype=np.float32)
        raw_b[sub_idx, :] = rng.standard_normal((12, rank)).astype(np.float32)
        basis, _ = np.linalg.qr(raw_b)
        vecs = rng.standard_normal((n_tok, rank)).astype(np.float32) @ basis.T + 0.02 * rng.standard_normal((n_tok, dim)).astype(np.float32)
        q = basis @ rng.standard_normal((rank,)).astype(np.float32)
        in_repo_train_vecs.append(vecs)
        page_vectors.append((f"inrepo_{i}", f"src/kvhawk/mod_{i}.py", vecs, "in_repo", q))

    for i in range(n_unseen):
        # Each unseen external module occupies a distinct 4D subspace in the orthogonal complement [64:256]
        sub_idx = 64 + rng.choice(dim - 64, size=12, replace=False)
        raw_b = np.zeros((dim, rank), dtype=np.float32)
        raw_b[sub_idx, :] = rng.standard_normal((12, rank)).astype(np.float32)
        basis, _ = np.linalg.qr(raw_b)
        vecs = rng.standard_normal((n_tok, rank)).astype(np.float32) @ basis.T + 0.02 * rng.standard_normal((n_tok, dim)).astype(np.float32)
        q = basis @ rng.standard_normal((rank,)).astype(np.float32)
        page_vectors.append((f"unseen_{i}", f"ext/unseen_{i}.py", vecs, "unseen_external", q))

    # Fit fixed projection strictly on in-repo training pages
    fixed_idx.fit(np.vstack(in_repo_train_vecs))

    queries: list[tuple[np.ndarray, str, str]] = []
    for pid, fpath, vecs, domain, q in page_vectors:
        locks_idx.add_page(pid, fpath, vecs, domain=domain)
        fixed_idx.add_page(pid, fpath, vecs, domain=domain)
        queries.append((q, pid, domain))

    # Warm up pack cache
    _ = locks_idx.query(queries[0][0], top_k=4)

    locks_metrics = evaluate_recall_at_k(locks_idx, queries, ks=(1, 4, 8))
    fixed_metrics = evaluate_recall_at_k(fixed_idx, queries, ks=(1, 4, 8))

    # LOCKS-SVD must achieve 100% Recall@1/4/8 on BOTH in-repo and unseen external modules!
    assert locks_metrics["in_repo"]["recall@4"] == 1.0
    assert locks_metrics["unseen_external"]["recall@4"] == 1.0
    assert locks_metrics["unseen_external"]["recall@8"] == 1.0
    # Fixed linear projection must suffer severe blind-direction degradation on unseen modules
    assert fixed_metrics["unseen_external"]["recall@4"] < 0.5
    assert locks_metrics["unseen_external"]["recall@4"] > fixed_metrics["unseen_external"]["recall@4"] + 0.5
    # Sub-0.5 ms CPU scoring latency
    assert locks_metrics["latency_ms_mean"] < 0.5, f"Expected < 0.5 ms, got {locks_metrics['latency_ms_mean']} ms"


def test_kv_rescue_entropy_and_lz_compressibility() -> None:
    # Uniform over 8 tokens -> exact entropy = log2(8) = 3.0 bits
    uniform_logits = np.zeros((8,), dtype=np.float32)
    assert math.isclose(shannon_entropy_bits(uniform_logits), 3.0, rel_tol=1e-5)

    # Peaked logits -> near-zero entropy
    peaked = np.array([100.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert shannon_entropy_bits(peaked) < 1e-6

    # Shift invariance
    shifted = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert math.isclose(
        shannon_entropy_bits(shifted),
        shannon_entropy_bits(shifted + 500.0),
        rel_tol=1e-6,
    )

    # LZ-compressibility separation: normal prose vs degenerate repetition loop
    normal = (
        "The thermal throttling controller samples die sensors at 250 Hz, computes an "
        "exponential moving average, and reduces boost clock ratios when junction exceeds 88.5 C."
    )
    loop = "Wait... let me check again. " * 10
    r_normal = lz_compressibility_ratio(normal)
    r_loop = lz_compressibility_ratio(loop)
    assert r_normal > 0.60, f"Normal text LZ ratio unexpectedly low: {r_normal}"
    assert r_loop < 0.25, f"Loop text LZ ratio unexpectedly high: {r_loop}"


def test_kv_rescue_synthetic_loop_traps_100_percent_caught() -> None:
    """10/10 diverse synthetic repetition traps must be caught by KVRescueGuard."""
    traps: list[list[tuple[int, str]]] = [
        # 1. Classic "Wait..." hesitation loop
        [(100 + (i % 2), "Wait... " if i % 2 == 0 else "let me check. ") for i in range(40)],
        # 2. Exact single-token stutter
        [(777, " retry") for _ in range(30)],
        # 3. 3-token cyclic loop
        [(10 + (i % 3), [" the", " value", " is"][i % 3]) for i in range(36)],
        # 4. 5-token reasoning stall loop
        [(20 + (i % 5), [" Let", " me", " verify", " that", "."][i % 5]) for i in range(40)],
        # 5. Long sentence repetition
        [
            (300 + (i % 8), [" According", " to", " the", " file", ",", " we", " need", " more."][i % 8])
            for i in range(48)
        ],
        # 6. Punctuation / ellipsis collapse
        [(500, "....") for _ in range(28)],
        # 7. Code comment repetition
        [(600 + (i % 4), [" #", " TODO", ":", " check\n"][i % 4]) for i in range(36)],
        # 8. Alternating yes/no oscillation
        [(700 + (i % 2), " yes," if i % 2 == 0 else " no,") for i in range(32)],
        # 9. JSON key repetition
        [(800 + (i % 4), [' "status"', ":", ' "pending"', ","][i % 4]) for i in range(36)],
        # 10. Slight-variation 6-token phrase loop
        [(900 + (i % 6), [" Wait,", " actually", " let", " me", " re-read", " it."][i % 6]) for i in range(42)],
    ]

    caught = 0
    for idx, seq in enumerate(traps):
        guard = KVRescueGuard(KVRescueConfig(max_page_ins=0))
        triggered = False
        for tid, txt in seq:
            dec = guard.step(tid, txt, entropy_bits=0.5)
            if dec.trigger_loop_break:
                triggered = True
                break
        assert triggered, f"Synthetic loop trap #{idx + 1} was NOT caught!"
        caught += 1
    assert caught == len(traps) == 10


def test_mid_sentence_page_in_controller_workflow() -> None:
    rng = np.random.default_rng(7)
    dim = 128
    idx = LOCKSSVDIndex(rank=4)
    target_vec = rng.standard_normal((dim,)).astype(np.float32)
    target_vec /= np.linalg.norm(target_vec)

    # Add 1 target page aligned with target_vec and 7 distractors
    target_mat = np.outer(rng.standard_normal(64), target_vec) + 0.05 * rng.standard_normal((64, dim))
    idx.add_page("p_target", "billing_prorator.py", target_mat, bos_strip=1, domain="unseen_external")
    for j in range(7):
        idx.add_page(f"p_dist_{j}", f"dist_{j}.py", rng.standard_normal((64, dim)), bos_strip=1)

    guard = KVRescueGuard(
        KVRescueConfig(
            tau_entropy_bits=2.0,
            max_page_ins=2,
            cooldown_tokens=4,
            min_tokens_before_page_in=2,
        )
    )
    ctrl = MidSentencePageInController(idx, guard, top_k_pages=1)

    # Step 0: low entropy, normal token -> no trigger
    d0 = guard.step(1, "To", entropy_bits=0.4)
    assert not d0.trigger_page_in and not d0.trigger_loop_break

    # Step 1: high entropy spike -> triggers page-in
    d1 = guard.step(2, " find", entropy_bits=3.1)
    assert d1.trigger_page_in
    assert d1.reason == "entropy_spike"

    ev = ctrl.plan_page_in(
        target_vec,
        current_virtual_pos=8200,
        step_idx=d1.step_idx,
        trigger_reason=d1.reason,
    )
    assert ev is not None
    assert ev.page_ids == ["p_target"]
    assert ev.file_paths == ["billing_prorator.py"]
    assert ev.virtual_pos_start == 8200
    assert ev.tokens_added == 63  # 64 - 1 BOS stripped
    assert ev.bos_tokens_stripped == 1
    assert "p_target" in ctrl.mounted_page_ids

    # Subsequent steps within cooldown must NOT re-trigger
    d2 = guard.step(3, " billing_prorator.py", entropy_bits=3.5)
    assert not d2.trigger_page_in
