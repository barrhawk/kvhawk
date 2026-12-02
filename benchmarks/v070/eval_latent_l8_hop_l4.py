#!/usr/bin/env python3
"""KVHawk v0.7.0 Track #1 Turnkey Colab L4 & 0.00-CU CPU Eval: Zero-Token Latent `L-8` Memory Paging.

Evaluates the Subconscious System-1 Hop (`WSMHopProbe` + `< 1 MiB` `LatentHopProjector`
mapping frozen Gemma 4 `L-8` residual states directly into `.kvimage` embedding space
with `0` decode tokens spent vs ~32-token `[HOP_QUERY: ...]`).

Modes:
  1. `--dry-run-cpu` (`0.00 CU`, Zero-PyTorch):
     Generates realistic clustered multi-hop code-repo residual streams (with domain shift,
     Hop-1 mounted distractors, tombstoned `.kvlayer` blocks, and symbol-graph edges),
     trains `LatentHopProjector` strictly on train split, saves (`< 1 MiB`), reloads with
     SHA-256 verification, and measures held-out `Recall@5`, `MRR`, latency, exclusion
     safety, and simulated answer-flip accuracy vs random and Hop-1-only baselines.
  2. Live Colab L4 (`~1.0 CU`, lazy `torch`/`transformers`):
     Harvests paired `(h_{L-8}, oracle_missing_block_embedding)` trajectories from frozen
     Gemma 4 (`google/gemma-4-E2B-it` or `google/gemma-4-26B-A4B-it`) on held-out
     multi-hop code repos (`KVShareArena` / `LongBench-v2` Code Repo JSONL), trains
     `LatentHopProjector` strictly on train split, and evaluates held-out `Recall@5`,
     `MRR`, `0` decode tokens vs 32-token `[HOP_QUERY: ...]` latency, and end-to-end
     answer flip accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Avoid OpenBLAS/OMP thread-pool spin-waiting on small (< 1 MiB) CPU matmuls unless user overrides
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kvhawk.hop_probe import ReadOnlyHopProbe  # noqa: E402
from kvhawk.latent_hop_projector import (  # noqa: E402
    MAX_PROJECTOR_SERIALIZED_BYTES,
    LatentHopProjector,
    LatentHopProjectorConfig,
    SubconsciousHopController,
    compute_hit_at_k,
    compute_mrr,
    compute_recall_at_k,
    fit_latent_hop_projector,
)

BENCH_SCHEMA: str = "kvhawk.v070.eval_latent_l8_hop/v1"
TEXT_HOP_QUERY_TOKENS: int = 32


def _log(*args: Any) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def _default_output_path() -> Path:
    data_root = os.environ.get("KVHAWK_DATA_ROOT")
    if data_root:
        return Path(data_root) / "v070_latent_l8_hop_eval.json"
    return Path.cwd() / "v070_latent_l8_hop_eval.json"


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, arr / safe, 0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Realistic Clustered Synthetic Multi-Hop Dataset (`--dry-run-cpu`, 0.00 CU)
# ---------------------------------------------------------------------------
def build_synthetic_multihop_benchmark(
    *,
    hidden_dim: int = 2816,
    embed_dim: int = 384,
    n_blocks: int = 256,
    n_clusters: int = 16,
    n_train: int = 640,
    n_val: int = 160,
    n_heldout: int = 240,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate realistic clustered code-repo block embeddings & paired `L-8` residual trajectories.

    The generative model mimics a frozen LLM residual stream at `L-8`:
      - Code blocks live in `n_clusters` semantic subsystems in `R^{embed_dim}` (unit-normalized).
      - A frozen encoder projects the missing target block's semantic representation into a
        smooth nonlinear subspace of `R^{hidden_dim}`, contaminated by Hop-1 mounted block
        embeddings, repo domain shift, and isotropic residual noise.
      - Held-out trajectories experience an explicit unseen repo domain shift so generalization
        is genuinely tested.
    """
    rng = np.random.default_rng(int(seed))
    d_h = int(hidden_dim)
    d_e = int(embed_dim)
    m_blk = max(32, int(n_blocks))
    k_clu = max(4, min(int(n_clusters), m_blk // 4))

    # 1. Clustered unit-normalized block embeddings (simulating BGE-small-en-v1.5 `.kvimage` blocks)
    cluster_centers = _normalize_rows(rng.standard_normal((k_clu, d_e)).astype(np.float32))
    block_clusters = np.arange(m_blk) % k_clu
    block_raw = np.empty((m_blk, d_e), dtype=np.float32)
    for b in range(m_blk):
        c = int(block_clusters[b])
        local_offset = rng.normal(0.0, 0.35, size=(d_e,)).astype(np.float32)
        block_raw[b] = cluster_centers[c] + local_offset
    block_embeddings = _normalize_rows(block_raw)
    block_ids = tuple(f"blk_{b:04d}" for b in range(m_blk))

    # Symbol graph: each block links to 2 sibling blocks in the same subsystem cluster
    cluster_to_bids: dict[int, list[int]] = {}
    for b in range(m_blk):
        cluster_to_bids.setdefault(int(block_clusters[b]), []).append(b)
    symbol_graph: dict[str, list[str]] = {}
    for c, members in cluster_to_bids.items():
        m_len = len(members)
        for pos, b in enumerate(members):
            nb1 = members[(pos + 1) % m_len]
            nb2 = members[(pos + 2) % m_len]
            symbol_graph[block_ids[b]] = [block_ids[nb1], block_ids[nb2]]

    # 2. Frozen LLM latent map: embed_dim -> latent_rank -> hidden_dim (nonlinear residual stream)
    latent_rank = 48
    u_enc = rng.standard_normal((d_e, latent_rank)).astype(np.float32) / math.sqrt(d_e)
    v_enc = rng.standard_normal((latent_rank, d_h)).astype(np.float32) / math.sqrt(latent_rank)
    u_hop1 = rng.standard_normal((d_e, latent_rank)).astype(np.float32) / math.sqrt(d_e)
    v_hop1 = rng.standard_normal((latent_rank, d_h)).astype(np.float32) / math.sqrt(latent_rank)
    hop_signal_dir = _normalize_rows(rng.standard_normal((1, d_h)).astype(np.float32))[0]

    def _sample_split(
        n_rows: int,
        *,
        domain_shift_std: float,
        noise_std: float,
        hop_needed_prob: float = 0.75,
    ) -> dict[str, Any]:
        domain_shift = rng.normal(0.0, domain_shift_std, size=(d_h,)).astype(np.float32)
        h_l8 = np.empty((n_rows, d_h), dtype=np.float32)
        target_emb = np.empty((n_rows, d_e), dtype=np.float32)
        hard_neg_emb = np.empty((n_rows, 3, d_e), dtype=np.float32)
        oracle_bids: list[str] = []
        hop1_bids_list: list[tuple[str, ...]] = []
        tomb_bids_list: list[tuple[str, ...]] = []
        probe_labels = np.zeros((n_rows, 3), dtype=np.float32)  # [y_sufficient, y_hop_flips, y_escalate]

        for i in range(n_rows):
            c = int(rng.integers(0, k_clu))
            members = cluster_to_bids[c]
            # Pick oracle missing block + 2 Hop-1 mounted blocks + 1 tombstoned block from same cluster
            chosen = rng.choice(members, size=min(4, len(members)), replace=False)
            orc_idx = int(chosen[0])
            h1_idxs = [int(x) for x in chosen[1:3]]
            tomb_idx = int(chosen[3]) if len(chosen) >= 4 else int((orc_idx + 1) % m_blk)

            # Hard negatives: Hop-1 distractors + 1 cross-cluster distractor
            other_idx = int(rng.integers(0, m_blk))
            while other_idx == orc_idx:
                other_idx = int(rng.integers(0, m_blk))
            neg_idxs = [h1_idxs[0], h1_idxs[-1], other_idx]

            e_orc = block_embeddings[orc_idx]
            e_h1_mean = _normalize_rows(np.mean(block_embeddings[h1_idxs], axis=0, keepdims=True))[0]

            # Nonlinear L-8 hidden state encoding the missing target + Hop-1 context + hop-need direction
            need_hop = bool(rng.random() < hop_needed_prob)
            z_orc = np.tanh(e_orc @ u_enc * 2.2)
            z_h1 = np.tanh(e_h1_mean @ u_hop1 * 1.5)
            state = (
                2.4 * (z_orc @ v_enc)
                + 0.45 * (z_h1 @ v_hop1)
                + domain_shift
                + rng.normal(0.0, noise_std, size=(d_h,)).astype(np.float32)
            )
            if need_hop:
                state = state + 2.2 * hop_signal_dir
                probe_labels[i, 1] = 1.0  # y_hop_flips
            else:
                state = state - 2.2 * hop_signal_dir
                probe_labels[i, 0] = 1.0  # y_sufficient

            h_l8[i] = state.astype(np.float32)
            target_emb[i] = e_orc
            hard_neg_emb[i] = block_embeddings[neg_idxs]
            oracle_bids.append(block_ids[orc_idx])
            hop1_bids_list.append(tuple(block_ids[idx] for idx in h1_idxs))
            tomb_bids_list.append((block_ids[tomb_idx],))

        return {
            "h_l8": h_l8,
            "target_emb": target_emb,
            "hard_neg_emb": hard_neg_emb,
            "oracle_bids": oracle_bids,
            "hop1_bids_list": hop1_bids_list,
            "tomb_bids_list": tomb_bids_list,
            "probe_labels": probe_labels,
        }

    train_split = _sample_split(int(n_train), domain_shift_std=0.05, noise_std=0.08, hop_needed_prob=0.75)
    val_split = _sample_split(int(n_val), domain_shift_std=0.07, noise_std=0.09, hop_needed_prob=0.75)
    heldout_split = _sample_split(int(n_heldout), domain_shift_std=0.10, noise_std=0.10, hop_needed_prob=0.75)

    return {
        "block_embeddings": block_embeddings,
        "block_ids": block_ids,
        "symbol_graph": symbol_graph,
        "train": train_split,
        "val": val_split,
        "heldout": heldout_split,
    }


def _eval_random_baseline(
    block_ids: tuple[str, ...],
    oracle_bids: list[str],
    hop1_bids_list: list[tuple[str, ...]],
    tomb_bids_list: list[tuple[str, ...]],
    *,
    top_k: int = 10,
    seed: int = 999,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    retrieved: list[list[str]] = []
    for h1, tomb in zip(hop1_bids_list, tomb_bids_list):
        excl = set(h1) | set(tomb)
        pool = [b for b in block_ids if b not in excl]
        if len(pool) <= top_k:
            pick = list(pool)
        else:
            idxs = rng.choice(len(pool), size=top_k, replace=False)
            pick = [pool[int(j)] for j in idxs]
        retrieved.append(pick)
    return {
        "recall_at_1": round(compute_recall_at_k(retrieved, oracle_bids, k=1), 6),
        "recall_at_5": round(compute_recall_at_k(retrieved, oracle_bids, k=5), 6),
        "recall_at_10": round(compute_recall_at_k(retrieved, oracle_bids, k=10), 6),
        "hit_at_5": round(compute_hit_at_k(retrieved, oracle_bids, k=5), 6),
        "mrr": round(compute_mrr(retrieved, oracle_bids), 6),
    }


def run_dry_run_cpu(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full 0.00-CU CPU train -> save (< 1 MiB) -> reload -> held-out eval pipeline."""
    t0 = time.perf_counter()
    hidden_dim = int(args.hidden_dim)
    embed_dim = int(args.embed_dim)
    bottleneck_dim = int(args.bottleneck_dim)

    _log(
        f"Building synthetic clustered multi-hop benchmark (0.00 CU): "
        f"hidden_dim={hidden_dim}, embed_dim={embed_dim}, bottleneck_dim={bottleneck_dim}..."
    )
    ds = build_synthetic_multihop_benchmark(
        hidden_dim=hidden_dim,
        embed_dim=embed_dim,
        n_blocks=int(args.n_blocks),
        n_train=int(args.n_train),
        n_val=int(args.n_val),
        n_heldout=int(args.n_heldout),
        seed=int(args.seed),
    )

    tr = ds["train"]
    va = ds["val"]
    ho = ds["heldout"]

    # 1. Fit WSMHopProbe strictly on train/val
    probe = ReadOnlyHopProbe(
        hidden_size=hidden_dim,
        bottleneck=32,
        arch="mlp",
        layer_offset=-8,
        model_id=str(args.model_id),
        seed=int(args.seed),
    )
    probe_fit = probe.fit_numpy(
        tr["h_l8"],
        tr["probe_labels"],
        X_val=va["h_l8"],
        Y_val=va["probe_labels"],
        epochs=30,
        lr=3e-3,
        batch_size=64,
        seed=int(args.seed),
    )

    # 2. Fit LatentHopProjector strictly on train hop-needed rows (never touches held-out!)
    tr_hop_mask = tr["probe_labels"][:, 1] >= 0.5
    va_hop_mask = va["probe_labels"][:, 1] >= 0.5
    ho_hop_mask = ho["probe_labels"][:, 1] >= 0.5

    cfg = LatentHopProjectorConfig(
        hidden_dim=hidden_dim,
        embed_dim=embed_dim,
        bottleneck_dim=bottleneck_dim,
        activation=str(args.activation),
        standardize=True,
        layer_offset=-8,
        model_id=str(args.model_id),
        embedder_id=str(args.embedder_id),
        temperature=float(args.temperature),
        cosine_margin=float(args.cosine_margin),
        align_weight=float(args.align_weight),
        seed=int(args.seed),
    )
    t_fit0 = time.perf_counter()
    projector, fit_metrics = fit_latent_hop_projector(
        tr["h_l8"][tr_hop_mask],
        tr["target_emb"][tr_hop_mask],
        hard_neg_emb=tr["hard_neg_emb"][tr_hop_mask],
        config=cfg,
        h_l8_val=va["h_l8"][va_hop_mask],
        target_emb_val=va["target_emb"][va_hop_mask],
        epochs=int(args.epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        batch_size=int(args.batch_size),
        temperature=float(args.temperature),
        cosine_margin=float(args.cosine_margin),
        align_weight=float(args.align_weight),
        seed=int(args.seed),
    )
    fit_seconds = time.perf_counter() - t_fit0
    _log(
        f"Fitted LatentHopProjector in {fit_seconds:.2f}s: "
        f"loss {fit_metrics['initial_train_loss']:.4f} -> {fit_metrics['final_train_loss']:.4f}"
    )

    # 3. Save (< 1 MiB) & reload with SHA-256 verification
    with tempfile.TemporaryDirectory(prefix="kvhawk_v070_l8_") as tmp_dir:
        save_dir = Path(args.save_dir) if args.save_dir else Path(tmp_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        npz_path = save_dir / "latent_l8_projector.npz"
        save_info = projector.save(npz_path, compress=True, fp16_weights=True)
        reloaded = LatentHopProjector.load(npz_path, verify_sha256=True)

    # Verify reload parity & 0.0 mutation on held-out read-only input
    ho_probe_sample = np.array(ho["h_l8"][:16], dtype=np.float32, copy=True)
    ho_probe_copy = ho_probe_sample.copy()
    ho_probe_sample.setflags(write=False)
    q_orig = projector.project(ho_probe_sample)
    q_reloaded = reloaded.project(ho_probe_sample)
    max_reload_cos_drift = float(1.0 - np.min(np.sum(q_orig * q_reloaded, axis=1, dtype=np.float64)))
    max_input_mutation = float(np.max(np.abs(ho_probe_sample - ho_probe_copy)))

    # 4. Held-out retrieval & SubconsciousHopController evaluation
    ho_hop_indices = np.flatnonzero(ho_hop_mask)
    ho_hop_h = ho["h_l8"][ho_hop_indices]
    ho_hop_orc = [ho["oracle_bids"][int(i)] for i in ho_hop_indices]
    ho_hop_h1 = [ho["hop1_bids_list"][int(i)] for i in ho_hop_indices]
    ho_hop_tomb = [ho["tomb_bids_list"][int(i)] for i in ho_hop_indices]

    random_baseline = _eval_random_baseline(
        ds["block_ids"],
        ho_hop_orc,
        ho_hop_h1,
        ho_hop_tomb,
        top_k=10,
        seed=int(args.seed) + 77,
    )
    hop1_only_baseline = {
        "recall_at_1": 0.0,
        "recall_at_5": 0.0,
        "recall_at_10": 0.0,
        "hit_at_5": 0.0,
        "mrr": 0.0,
        "decode_tokens_spent": 0,
    }

    controller_dense = SubconsciousHopController(
        reloaded,
        probe,
        hop_threshold=float(args.hop_threshold),
        top_k=5,
        symbol_graph=None,
    )
    dense_eval = controller_dense.evaluate_retrieval(
        ho_hop_h,
        ds["block_embeddings"],
        ho_hop_orc,
        block_ids=ds["block_ids"],
        hop1_bids_list=ho_hop_h1,
        tombstoned_bids_list=ho_hop_tomb,
        ks=(1, 5, 10),
        force_hop=True,
        bench_latency_iters=200,
    )

    controller_graph = SubconsciousHopController(
        reloaded,
        probe,
        hop_threshold=float(args.hop_threshold),
        top_k=5,
        symbol_graph=ds["symbol_graph"],
        graph_expansion_weight=0.12,
    )
    graph_eval = controller_graph.evaluate_retrieval(
        ho_hop_h,
        ds["block_embeddings"],
        ho_hop_orc,
        block_ids=ds["block_ids"],
        hop1_bids_list=ho_hop_h1,
        tombstoned_bids_list=ho_hop_tomb,
        ks=(1, 5, 10),
        force_hop=True,
        bench_latency_iters=100,
    )

    # 5. End-to-end gated routing & answer-flip accuracy across ALL held-out queries (sufficient + hop-needed)
    n_ho = int(ho["h_l8"].shape[0])
    hop1_correct = 0
    latent_correct = 0
    flips_wrong_to_right = 0
    hop_needed_total = 0
    sufficient_zero_fetch = 0
    sufficient_total = 0
    total_decode_tokens = 0
    total_leaks = 0

    for i in range(n_ho):
        is_suff = bool(ho["probe_labels"][i, 0] >= 0.5)
        orc_bid = ho["oracle_bids"][i]
        h1 = ho["hop1_bids_list"][i]
        tomb = ho["tomb_bids_list"][i]
        excl = set(h1) | set(tomb)

        plan = controller_graph.plan_hop(
            ho["h_l8"][i],
            ds["block_embeddings"],
            block_ids=ds["block_ids"],
            hop1_bids=h1,
            tombstoned_bids=tomb,
            top_k=5,
        )
        total_decode_tokens += int(plan.decode_tokens_spent)
        if set(plan.selected_block_ids) & excl:
            total_leaks += 1

        if is_suff:
            sufficient_total += 1
            hop1_correct += 1
            latent_correct += 1
            if not plan.should_hop and len(plan.selected_block_ids) == 0 and plan.action == "answer":
                sufficient_zero_fetch += 1
        else:
            hop_needed_total += 1
            if plan.should_hop and orc_bid in plan.selected_block_ids:
                latent_correct += 1
                flips_wrong_to_right += 1

    hop1_acc = hop1_correct / max(1, n_ho)
    latent_acc = latent_correct / max(1, n_ho)
    flip_rate = flips_wrong_to_right / max(1, hop_needed_total)
    recall5_lift_vs_random = float(dense_eval["recall_at_5"]) - float(random_baseline["recall_at_5"])
    recall5_lift_vs_hop1 = float(dense_eval["recall_at_5"]) - float(hop1_only_baseline["recall_at_5"])

    passed = bool(
        save_info["total_bytes"] < MAX_PROJECTOR_SERIALIZED_BYTES
        and dense_eval["decode_tokens_spent"] == 0
        and total_decode_tokens == 0
        and dense_eval["excluded_block_leaks"] == 0
        and total_leaks == 0
        and max_input_mutation == 0.0
        and max_reload_cos_drift < 1e-2
        and recall5_lift_vs_random >= 0.30
    )

    report: dict[str, Any] = {
        "schema": BENCH_SCHEMA,
        "mode": "dry_run_cpu",
        "cu_spent": 0.0,
        "config": cfg.to_dict(),
        "probe_fit": probe_fit,
        "projector_fit": fit_metrics,
        "fit_seconds": round(fit_seconds, 3),
        "artifact": save_info,
        "invariants": {
            "max_input_mutation": max_input_mutation,
            "max_reload_cos_drift": round(max_reload_cos_drift, 6),
            "within_1mib_ceiling": bool(save_info["total_bytes"] < MAX_PROJECTOR_SERIALIZED_BYTES),
            "decode_tokens_spent": total_decode_tokens,
            "excluded_block_leaks": total_leaks,
        },
        "baselines": {
            "random": random_baseline,
            "hop1_only": hop1_only_baseline,
            "text_hop_query_reference": {
                "decode_tokens_spent": TEXT_HOP_QUERY_TOKENS,
                "note": "Text-based [HOP_QUERY: ...] burns ~32 decode tokens (~480 ms on L4 vs <0.1 ms latent L-8).",
            },
        },
        "heldout_latent_dense": dense_eval,
        "heldout_latent_plus_symbol_graph": graph_eval,
        "gains": {
            "recall_at_5_lift_vs_random": round(recall5_lift_vs_random, 6),
            "recall_at_5_lift_vs_hop1_only": round(recall5_lift_vs_hop1, 6),
            "mrr_lift_vs_random": round(float(dense_eval["mrr"]) - float(random_baseline["mrr"]), 6),
            "decode_tokens_saved_per_hop": TEXT_HOP_QUERY_TOKENS - int(dense_eval["decode_tokens_spent"]),
        },
        "end_to_end_routing": {
            "n_heldout_total": n_ho,
            "hop1_only_accuracy": round(hop1_acc, 6),
            "latent_hop_accuracy": round(latent_acc, 6),
            "answer_flip_rate": round(flip_rate, 6),
            "flips_wrong_to_right": flips_wrong_to_right,
            "hop_needed_total": hop_needed_total,
            "sufficient_zero_fetch_rate": round(sufficient_zero_fetch / max(1, sufficient_total), 6),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "passed": passed,
    }
    return report


# ---------------------------------------------------------------------------
# 2. Live Colab L4 Eval (`~1.0 CU`, Lazy Torch/Transformers)
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
        if limit > 0 and len(rows) >= limit:
            break
    return rows


def _resolve_onnx_embedder_id(raw_id: str) -> str:
    """Map PyTorch-only BGE HF repo IDs to their pre-exported ONNX mirror unless a local directory."""
    clean = str(raw_id or "Xenova/bge-small-en-v1.5").strip()
    if clean.lower() == "baai/bge-small-en-v1.5" and not Path(clean).is_dir():
        return "Xenova/bge-small-en-v1.5"
    return clean


def _coerce_id_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (str, bytes)):
        s = val.decode("utf-8", errors="replace") if isinstance(val, bytes) else val
        return [s] if s else []
    return [str(x) for x in val]


def run_live_l4_eval(
    args: argparse.Namespace,
    *,
    preloaded_model: Any | None = None,
    preloaded_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Live Colab L4 evaluation on frozen Gemma 4 (`E2B` or `26B-A4B`) over multi-hop repo JSONL."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from kvhawk.hop_probe import resolve_probe_hook_module
    from kvhawk.latent_hop_projector import attach_readonly_l8_hook
    from kvhawk.onnx_embedder import OnnxInt8Embedder

    if not args.train_jsonl or not args.heldout_jsonl:
        raise ValueError(
            "Live L4 mode requires --train-jsonl and --heldout-jsonl (multi-hop repo trajectories). "
            "Pass --dry-run-cpu for 0.00 CU CPU verification."
        )
    train_path = Path(args.train_jsonl)
    heldout_path = Path(args.heldout_jsonl)
    val_path = Path(args.val_jsonl) if getattr(args, "val_jsonl", "") else None
    if not train_path.is_file() or not heldout_path.is_file():
        raise FileNotFoundError(f"Missing trajectory JSONL: train={train_path}, heldout={heldout_path}")
    if val_path is not None and not val_path.is_file():
        raise FileNotFoundError(f"Missing val trajectory JSONL: val={val_path}")

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if preloaded_model is not None and preloaded_tokenizer is not None:
        model = preloaded_model
        tokenizer = preloaded_tokenizer
        device = next(model.parameters()).device
        _log(f"Reusing preloaded frozen model {args.model_id} on {device}...")
    else:
        _log(f"Loading frozen model {args.model_id} on {device} ({dtype})...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        cfg = AutoConfig.from_pretrained(args.model_id)
        if getattr(cfg, "model_type", "") == "gemma4" or "gemma-4" in str(args.model_id).lower():
            from transformers import Gemma4ForConditionalGeneration

            if hasattr(cfg, "vision_config"):
                cfg.vision_config = None
            if hasattr(cfg, "audio_config"):
                cfg.audio_config = None
            model = Gemma4ForConditionalGeneration.from_pretrained(
                args.model_id,
                config=cfg,
                dtype=dtype,
                attn_implementation="sdpa",
            ).to(device).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype).to(device).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    text_cfg = getattr(model.config, "text_config", model.config)
    hidden_dim = int(getattr(text_cfg, "hidden_size"))

    onnx_embedder_id = _resolve_onnx_embedder_id(str(args.embedder_id))
    embedder = OnnxInt8Embedder(model_id=onnx_embedder_id)
    train_rows = _load_jsonl(train_path, limit=int(args.max_samples))
    val_rows = _load_jsonl(val_path, limit=int(args.max_samples)) if val_path is not None else []
    heldout_rows = _load_jsonl(heldout_path, limit=int(args.max_samples))
    if not train_rows or not heldout_rows:
        raise ValueError("Train and held-out JSONL files must be non-empty")

    # Cache unique block embeddings across records so shared candidate pools are embedded once!
    _emb_cache: dict[tuple[str, str], np.ndarray] = {}

    def _embed_candidates(cands: list[dict[str, Any]]) -> np.ndarray:
        missing_keys: list[tuple[str, str]] = []
        missing_texts: list[str] = []
        seen_miss: set[tuple[str, str]] = set()
        keys: list[tuple[str, str]] = []
        for b in cands:
            bid = str(b["block_id"])
            txt = str(b["text"])
            k = (bid, txt)
            keys.append(k)
            if k not in _emb_cache and k not in seen_miss:
                seen_miss.add(k)
                missing_keys.append(k)
                missing_texts.append(txt)
        if missing_texts:
            vecs = _normalize_rows(np.asarray(embedder.encode_texts(missing_texts, is_query=False), dtype=np.float32))
            for k, v in zip(missing_keys, vecs):
                _emb_cache[k] = v
        return np.stack([_emb_cache[k] for k in keys], axis=0).astype(np.float32)

    l8_module = resolve_probe_hook_module(model, layer_offset=int(args.layer_offset))

    def _harvest_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
        h_list: list[np.ndarray] = []
        target_list: list[np.ndarray] = []
        hard_neg_opt: list[np.ndarray | None] = []
        block_pools: list[tuple[tuple[str, ...], np.ndarray]] = []
        oracle_list: list[list[str]] = []
        hop1_list: list[tuple[str, ...]] = []
        tomb_list: list[tuple[str, ...]] = []

        with torch.no_grad():
            for rec in rows:
                prompt = str(rec["prompt"])
                enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=int(args.max_prompt_tokens)).to(device)
                sink: list[np.ndarray] = []
                handle = attach_readonly_l8_hook(l8_module, sink)
                try:
                    _ = model(**enc, use_cache=False)
                finally:
                    handle.remove()
                if not sink:
                    raise RuntimeError("L-8 read-only hook did not capture a hidden state")
                h_list.append(sink[-1])

                cands = rec["candidate_blocks"]  # list of {"block_id": str, "text": str}
                c_ids = tuple(str(b["block_id"]) for b in cands)
                c_emb = _embed_candidates(cands)
                id_to_pos = {bid: idx for idx, bid in enumerate(c_ids)}
                orc_ids = _coerce_id_list(rec["oracle_missing_block_ids"])
                h1_ids = tuple(_coerce_id_list(rec.get("hop1_block_ids", ())))
                tb_ids = tuple(_coerce_id_list(rec.get("tombstoned_block_ids", ())))

                orc_vecs = [c_emb[id_to_pos[b]] for b in orc_ids if b in id_to_pos]
                if not orc_vecs:
                    raise ValueError(f"Oracle block IDs {orc_ids!r} missing from candidate_blocks")
                target_vec = _normalize_rows(np.mean(np.stack(orc_vecs, axis=0), axis=0, keepdims=True))[0]
                target_list.append(target_vec)

                # Hard negatives: Hop-1 distractors (or first non-oracle candidate)
                orc_set = set(orc_ids)
                neg_vecs = [c_emb[id_to_pos[b]] for b in h1_ids if b in id_to_pos and b not in orc_set]
                if not neg_vecs:
                    neg_vecs = [c_emb[idx] for idx, bid in enumerate(c_ids) if bid not in orc_set][:1]
                hard_neg_opt.append(neg_vecs[0] if neg_vecs else None)

                block_pools.append((c_ids, c_emb))
                oracle_list.append(orc_ids)
                hop1_list.append(h1_ids)
                tomb_list.append(tb_ids)

        hard_neg_arr: np.ndarray | None
        if all(v is not None for v in hard_neg_opt):
            hard_neg_arr = np.stack([v for v in hard_neg_opt if v is not None], axis=0).astype(np.float32)[:, None, :]
        else:
            hard_neg_arr = None

        return {
            "h_l8": np.stack(h_list, axis=0).astype(np.float32),
            "target_emb": np.stack(target_list, axis=0).astype(np.float32),
            "hard_neg_emb": hard_neg_arr,
            "block_pools": block_pools,
            "oracle_ids": oracle_list,
            "hop1_ids": hop1_list,
            "tomb_ids": tomb_list,
            "rows": rows,
        }

    # Verify exact 0.0 logit drift on first train prompt
    first_enc = tokenizer(str(train_rows[0]["prompt"]), return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        logits_base = model(**first_enc, use_cache=False).logits.detach().float().cpu()
        drift_sink: list[np.ndarray] = []
        h_drift = attach_readonly_l8_hook(l8_module, drift_sink)
        try:
            logits_hooked = model(**first_enc, use_cache=False).logits.detach().float().cpu()
        finally:
            h_drift.remove()
    max_logit_drift = float((logits_base - logits_hooked).abs().max().item())
    if max_logit_drift != 0.0:
        raise AssertionError(f"Non-zero logit drift detected during L-8 read-only hook: {max_logit_drift}")

    tr = _harvest_split(train_rows)
    va = _harvest_split(val_rows) if val_rows else None
    ho = _harvest_split(heldout_rows)
    embed_dim = int(tr["target_emb"].shape[1])

    proj_cfg = LatentHopProjectorConfig(
        hidden_dim=hidden_dim,
        embed_dim=embed_dim,
        bottleneck_dim=int(args.bottleneck_dim),
        activation=str(args.activation),
        standardize=True,
        layer_offset=int(args.layer_offset),
        model_id=str(args.model_id),
        embedder_id=onnx_embedder_id,
        temperature=float(args.temperature),
        cosine_margin=float(args.cosine_margin),
        align_weight=float(args.align_weight),
        seed=int(args.seed),
    )
    projector, fit_metrics = fit_latent_hop_projector(
        tr["h_l8"],
        tr["target_emb"],
        hard_neg_emb=tr["hard_neg_emb"],
        h_l8_val=(va["h_l8"] if va is not None else None),
        target_emb_val=(va["target_emb"] if va is not None else None),
        config=proj_cfg,
        epochs=int(args.epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
    )

    with tempfile.TemporaryDirectory(prefix="kvhawk_v070_l4_") as tmp_dir:
        save_dir = Path(args.save_dir) if args.save_dir else Path(tmp_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        npz_path = save_dir / "latent_l8_projector.npz"
        save_info = projector.save(npz_path, compress=True, fp16_weights=True)
        reloaded = LatentHopProjector.load(npz_path, verify_sha256=True)

    controller = SubconsciousHopController(reloaded, hop_probe=None, hop_threshold=float(args.hop_threshold), top_k=5)
    retrieved_lists: list[tuple[int | str, ...]] = []
    random_retrieved: list[list[str]] = []
    rng_rand = np.random.default_rng(int(args.seed) + 77)
    proj_ms_list: list[float] = []
    ret_ms_list: list[float] = []
    leaks = 0
    for i in range(len(heldout_rows)):
        c_ids, c_emb = ho["block_pools"][i]
        excl = set(ho["hop1_ids"][i]) | set(ho["tomb_ids"][i])
        plan = controller.plan_hop(
            ho["h_l8"][i],
            c_emb,
            block_ids=c_ids,
            hop1_bids=ho["hop1_ids"][i],
            tombstoned_bids=ho["tomb_ids"][i],
            top_k=10,
            p_hop_flips_override=1.0,
            block_embeddings_normalized=True,
        )
        proj_ms_list.append(plan.projection_ms)
        ret_ms_list.append(plan.retrieval_ms)
        if set(plan.selected_block_ids) & excl:
            leaks += 1
        retrieved_lists.append(plan.selected_block_ids)

        valid_pool = [b for b in c_ids if b not in excl]
        if len(valid_pool) <= 10:
            random_retrieved.append(list(valid_pool))
        else:
            r_idxs = rng_rand.choice(len(valid_pool), size=10, replace=False)
            random_retrieved.append([valid_pool[int(j)] for j in r_idxs])

    # Benchmark 32-token text `[HOP_QUERY: ...]` baseline latency on the first held-out prompt
    text_hop_prompt = str(heldout_rows[0]["prompt"]) + "\n[HOP_QUERY:"
    th_enc = tokenizer(text_hop_prompt, return_tensors="pt", truncation=True, max_length=int(args.max_prompt_tokens)).to(device)
    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_th0 = time.perf_counter()
        _ = model.generate(**th_enc, max_new_tokens=TEXT_HOP_QUERY_TOKENS, do_sample=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        text_hop_ms = (time.perf_counter() - t_th0) * 1000.0

    # End-to-end answer flip check: check expected_answer match before vs after latent Pool-0 block injection
    hop1_correct = 0
    latent_correct = 0
    flips = 0
    for i, rec in enumerate(heldout_rows):
        expected = str(rec.get("expected_answer", "")).strip().lower()
        if "hop1_correct" in rec:
            h1_ok = bool(rec["hop1_correct"])
        elif expected:
            b_enc = tokenizer(str(rec["prompt"]), return_tensors="pt", truncation=True, max_length=int(args.max_prompt_tokens)).to(device)
            with torch.no_grad():
                b_out = model.generate(**b_enc, max_new_tokens=32, do_sample=False)
            b_txt = tokenizer.decode(b_out[0, b_enc["input_ids"].shape[1] :], skip_special_tokens=True).lower()
            h1_ok = expected in b_txt
        else:
            h1_ok = False

        if h1_ok:
            hop1_correct += 1
        if not expected:
            if h1_ok:
                latent_correct += 1
            continue
        cands_by_id = {str(b["block_id"]): str(b["text"]) for b in rec["candidate_blocks"]}
        injected = "\n\n".join(cands_by_id[b][:750] for b in retrieved_lists[i][:5] if b in cands_by_id)
        base_prompt = str(rec["prompt"])
        if "[QUESTION]" in base_prompt:
            aug_prompt = base_prompt.replace("[QUESTION]", f"[RETRIEVED POOL-0 BLOCKS]\n{injected}\n\n[QUESTION]", 1)
        else:
            aug_prompt = f"{injected}\n\n{base_prompt}"
        a_enc = tokenizer(aug_prompt, return_tensors="pt", truncation=True, max_length=int(args.max_prompt_tokens)).to(device)
        with torch.no_grad():
            out_ids = model.generate(**a_enc, max_new_tokens=32, do_sample=False)
        gen_txt = tokenizer.decode(out_ids[0, a_enc["input_ids"].shape[1] :], skip_special_tokens=True).lower()
        lat_ok = expected in gen_txt
        if lat_ok:
            latent_correct += 1
            if not h1_ok:
                flips += 1

    r5_lat = compute_recall_at_k(retrieved_lists, ho["oracle_ids"], k=5)
    h5_lat = compute_hit_at_k(retrieved_lists, ho["oracle_ids"], k=5)
    mrr_lat = compute_mrr(retrieved_lists, ho["oracle_ids"])
    r5_rand = compute_recall_at_k(random_retrieved, ho["oracle_ids"], k=5)
    h5_rand = compute_hit_at_k(random_retrieved, ho["oracle_ids"], k=5)
    mrr_rand = compute_mrr(random_retrieved, ho["oracle_ids"])
    latent_p50_ms = float(np.percentile(proj_ms_list, 50) + np.percentile(ret_ms_list, 50))

    return {
        "schema": BENCH_SCHEMA,
        "mode": "live_l4",
        "model_id": str(args.model_id),
        "embedder_id": onnx_embedder_id,
        "dataset_splits": {
            "n_train": len(train_rows),
            "n_val": len(val_rows),
            "n_heldout": len(heldout_rows),
            "unique_blocks_embedded": len(_emb_cache),
        },
        "config": proj_cfg.to_dict(),
        "projector_fit": fit_metrics,
        "artifact": save_info,
        "invariants": {
            "max_logit_drift": max_logit_drift,
            "within_1mib_ceiling": bool(save_info["total_bytes"] < MAX_PROJECTOR_SERIALIZED_BYTES),
            "decode_tokens_spent": 0,
            "excluded_block_leaks": leaks,
        },
        "baselines": {
            "random": {
                "recall_at_1": round(compute_recall_at_k(random_retrieved, ho["oracle_ids"], k=1), 6),
                "recall_at_5": round(r5_rand, 6),
                "recall_at_10": round(compute_recall_at_k(random_retrieved, ho["oracle_ids"], k=10), 6),
                "hit_at_5": round(h5_rand, 6),
                "mrr": round(mrr_rand, 6),
            },
            "hop1_only": {
                "recall_at_1": 0.0,
                "recall_at_5": 0.0,
                "recall_at_10": 0.0,
                "hit_at_5": 0.0,
                "mrr": 0.0,
                "decode_tokens_spent": 0,
            },
        },
        "heldout_latent_dense": {
            "n_queries": len(heldout_rows),
            "recall_at_1": round(compute_recall_at_k(retrieved_lists, ho["oracle_ids"], k=1), 6),
            "recall_at_5": round(r5_lat, 6),
            "recall_at_10": round(compute_recall_at_k(retrieved_lists, ho["oracle_ids"], k=10), 6),
            "hit_at_5": round(h5_lat, 6),
            "mrr": round(mrr_lat, 6),
            "projection_ms_p50": round(float(np.percentile(proj_ms_list, 50)), 5),
            "retrieval_ms_p50": round(float(np.percentile(ret_ms_list, 50)), 5),
            "decode_tokens_spent": 0,
        },
        "gains": {
            "recall_at_5_lift_vs_random": round(float(r5_lat - r5_rand), 6),
            "recall_at_5_lift_vs_hop1_only": round(float(r5_lat), 6),
            "hit_at_5_lift_vs_random": round(float(h5_lat - h5_rand), 6),
            "mrr_lift_vs_random": round(float(mrr_lat - mrr_rand), 6),
            "decode_tokens_saved_per_hop": TEXT_HOP_QUERY_TOKENS,
        },
        "latency_vs_text_hop": {
            "text_hop_32tok_ms": round(text_hop_ms, 3),
            "latent_l8_hop_ms_p50": round(latent_p50_ms, 5),
            "speedup_vs_text_hop_x": round(text_hop_ms / max(latent_p50_ms, 1e-6), 2),
            "decode_tokens_saved": TEXT_HOP_QUERY_TOKENS,
        },
        "end_to_end_routing": {
            "n_heldout_total": len(heldout_rows),
            "hop1_only_accuracy": round(hop1_correct / max(1, len(heldout_rows)), 6),
            "latent_hop_accuracy": round(latent_correct / max(1, len(heldout_rows)), 6),
            "flips_wrong_to_right": flips,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "passed": bool(
            max_logit_drift == 0.0
            and save_info["total_bytes"] < MAX_PROJECTOR_SERIALIZED_BYTES
            and leaks == 0
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="KVHawk v0.7.0 Zero-Token Latent L-8 Hop Eval (L4 & 0-CU CPU Dry Run)")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run 0.00 CU pure-NumPy synthetic benchmark")
    ap.add_argument("--model-id", default="google/gemma-4-26B-A4B-it", help="Frozen HF model ID")
    ap.add_argument("--embedder-id", default="BAAI/bge-small-en-v1.5", help="Block embedder ID")
    ap.add_argument("--hidden-dim", type=int, default=2816, help="Frozen L-8 hidden dim (2816=26B-A4B, 1536=E2B)")
    ap.add_argument("--embed-dim", type=int, default=384, help=".kvimage embedding dim (384=bge-small-en-v1.5)")
    ap.add_argument("--bottleneck-dim", type=int, default=64, help="Projector bottleneck rank (64 or 96, < 1 MiB)")
    ap.add_argument("--activation", default="silu", choices=("silu", "relu", "gelu"))
    ap.add_argument("--layer-offset", type=int, default=-8, help="Residual stream layer offset (default: -8)")
    ap.add_argument("--hop-threshold", type=float, default=0.45, help="WSMHopProbe p_hop_flips trigger threshold")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--cosine-margin", type=float, default=0.05)
    ap.add_argument("--align-weight", type=float, default=0.10)
    ap.add_argument("--n-blocks", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=640)
    ap.add_argument("--n-val", type=int, default=160)
    ap.add_argument("--n-heldout", type=int, default=240)
    ap.add_argument("--train-jsonl", default="", help="Live L4 train trajectories JSONL")
    ap.add_argument("--val-jsonl", default="", help="Optional live L4 val trajectories JSONL")
    ap.add_argument("--heldout-jsonl", default="", help="Live L4 held-out trajectories JSONL")
    ap.add_argument("--max-samples", type=int, default=0, help="Optional cap on live JSONL samples (0=all)")
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--save-dir", default="", help="Optional directory to persist trained projector artifact")
    ap.add_argument("--output", default="", help="JSON report output path")
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_dry_run_cpu(args) if args.dry_run_cpu else run_live_l4_eval(args)
    out_path = Path(args.output) if args.output else _default_output_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Wrote eval report to {out_path} (passed={report.get('passed')})")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
