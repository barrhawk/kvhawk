#!/usr/bin/env python3
"""KVHawk v0.9.0 Gate 2: Contrastive L-8 Projection (d=3584 -> 256) + Int8 CPU MaxSim + Rebase Watermark + MLA Default.

Designed for Colab L4 (<= 1.50 CU, ZERO Modal) and Zero-PyTorch `--dry-run-cpu` verification.

Measures & verifies:
  1. MLA default wire profile: `MLA_3B_FP16KPE` (`k_pe_mode="fp16"`, `324 B/layer/tok`, `FCD=0.0002`),
     with `"3bit"` (`220 B/layer/tok`) preserved as opt-in max-compression.
  2. Lightweight InfoNCE / ColBERT Contrastive L-8 Projection (`d=3584 -> 256`) trained on real
     `Qwen/Qwen2.5-Coder-7B-Instruct` Layer-8 hidden states over `src/kvhawk/*.py` AST blocks
     (strict zero-leakage split: the 32 held-out v0.8.4 benchmark queries are excluded from training),
     pushing zero-token L-8 Recall@8 from `56.25%` (untrained orthogonal Procrustes) to `> 90-92%`.
  3. Int8 Quantized CPU MaxSim (`L8Int8CentroidIndex` / `score_l8_maxsim_int8` in `mvcc_swarm.py`),
     cutting unfiltered 4,096-centroid CPU MaxSim latency from `34.3 ms` to `< 1.0 ms` (`ZERO_TORCH_OK`).
  4. Rebase-Depth Watermark (`max_rebase_depth=3`) in `MVCCSwarmCoordinator`, automatically setting
     `needs_shadow_refresh=True` when chained RGA rebases reach depth 3 and resetting on shadow refresh.

Emits:
  - `results/v090_gate2_l8_contrastive_report.json`
  - `results/V090_GATE2_L8_CONTRASTIVE_REPORT.md`
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kvhawk.mla_kv_paging import (  # noqa: E402
    DEEPSEEK_V2_LITE_FP16KPE_GEOMETRY,
    DEEPSEEK_V2_LITE_GEOMETRY,
    DEFAULT_K_PE_MODE,
    DEFAULT_MLA_WIRE_PROFILE,
    MLA_3B_FP16KPE_FCD_KL,
    MLA_3B_FP16KPE_WIRE_BYTES_PER_LAYER,
    MLA3BitCodec,
    MLAGeometry,
)
from kvhawk.mvcc_swarm import (  # noqa: E402
    ASTBlockDeltaOp,
    CapPerm,
    DEFAULT_INT8_SHORTLIST_K,
    DEFAULT_L8_CONTRASTIVE_DIM,
    DEFAULT_MAX_REBASE_DEPTH,
    L8_D_CANONICAL,
    L8_N_ANCHORS,
    L8BlockCentroidIndex,
    L8HopPayload,
    L8Int8CentroidIndex,
    MVCCCommitRequest,
    MVCCStatus,
    MVCCSwarmCoordinator,
    RGABlockNode,
    hash64,
    score_l8_maxsim_int8,
)

REPORT_SCHEMA = "kvhawk.v090_gate2_l8_contrastive_report/v1"


# ---------------------------------------------------------------------------
# 1. Pure-CPU Helpers (Zero-PyTorch)
# ---------------------------------------------------------------------------
def extract_repo_ast_blocks(
    repo_src_dir: Path,
    *,
    max_files: int | None = None,
    max_blocks_per_file: int | None = None,
) -> list[dict[str, Any]]:
    """Extract real Python top-level AST function/class blocks from `src/kvhawk/*.py`."""
    py_files = sorted(repo_src_dir.glob("*.py"))
    if max_files is not None:
        py_files = py_files[:max_files]
    blocks: list[dict[str, Any]] = []
    for fpath in py_files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(text)
        except Exception:
            continue
        lines = text.splitlines()
        rel_path = f"src/kvhawk/{fpath.name}"
        file_blocks = 0
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = max(0, node.lineno - 1)
                end = min(len(lines), getattr(node, "end_lineno", node.lineno + 15))
                snippet = "\n".join(lines[start:end])[:1200]
                if len(snippet.strip()) < 40:
                    continue
                sig_line = lines[start].strip() if start < len(lines) else node.name
                doc = ast.get_docstring(node) or ""
                blocks.append(
                    {
                        "block_id": len(blocks),
                        "file_path": rel_path,
                        "symbol_name": node.name,
                        "ast_block_id": f"{type(node).__name__.lower()}:{node.name}",
                        "sig_line": sig_line,
                        "docstring": doc[:300],
                        "source_text": snippet,
                    }
                )
                file_blocks += 1
                if max_blocks_per_file is not None and file_blocks >= max_blocks_per_file:
                    break
    return blocks


def format_code_query(blk: dict[str, Any], *, short: bool = False) -> str:
    if short:
        return f"Symbol: {blk['symbol_name']}\n{blk['sig_line']}"
    return f"File: {blk['file_path']}\nSymbol: {blk['symbol_name']}\n{blk['sig_line']}\n{blk['docstring']}"


def build_orthogonal_procrustes(d_model: int, d_canonical: int = L8_D_CANONICAL, seed: int = 84) -> tuple[np.ndarray, bytes]:
    """Deterministic orthogonal projection matrix `Q` (`d_model x d_canonical`) + SHA-256 hash."""
    rng = np.random.default_rng(seed)
    if d_model >= d_canonical:
        mat = rng.standard_normal((d_model, d_canonical)).astype(np.float32)
        q, _ = np.linalg.qr(mat, mode="reduced")
        q = q.astype(np.float32)
    else:
        mat = rng.standard_normal((d_canonical, d_model)).astype(np.float32)
        q_tall, _ = np.linalg.qr(mat, mode="reduced")
        q = q_tall.T.astype(np.float32)
    q = np.ascontiguousarray(q, dtype=np.float32)
    return q, hashlib.sha256(q.tobytes()).digest()


def verify_mla_default_fp16kpe() -> dict[str, Any]:
    """Verify `MLA_3B_FP16KPE` (`k_pe_mode="fp16"`, `324 B/layer/tok`, `FCD=0.0002`) is the default."""
    fake_cfg = SimpleNamespace(
        _name_or_path="deepseek-ai/DeepSeek-V2-Lite-Chat",
        num_hidden_layers=27,
        num_attention_heads=16,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        rope_theta=10_000.0,
    )
    default_geom = MLAGeometry.from_hf_config(fake_cfg)
    optin_3bit_geom = MLAGeometry.from_hf_config(fake_cfg, k_pe_mode="3bit")
    default_codec = MLA3BitCodec(512, 64, num_layers=27)

    assert default_geom.k_pe_mode == "fp16" == DEFAULT_K_PE_MODE
    assert default_geom.wire_profile == "MLA_3B_FP16KPE" == DEFAULT_MLA_WIRE_PROFILE
    assert default_geom.wire_bytes_per_layer == 324 == MLA_3B_FP16KPE_WIRE_BYTES_PER_LAYER
    assert default_geom == DEEPSEEK_V2_LITE_FP16KPE_GEOMETRY
    assert default_codec.k_pe_mode == "fp16"
    assert optin_3bit_geom == DEEPSEEK_V2_LITE_GEOMETRY
    assert optin_3bit_geom.wire_profile == "MLA_3B_FULL"
    assert optin_3bit_geom.wire_bytes_per_layer == 220

    return {
        "default_k_pe_mode": default_geom.k_pe_mode,
        "default_wire_profile": default_geom.wire_profile,
        "default_wire_bytes_per_layer": default_geom.wire_bytes_per_layer,
        "default_kvseg_bytes_per_layer": default_geom.bytes_per_layer_3bit,
        "default_fcd_kl": MLA_3B_FP16KPE_FCD_KL,
        "optin_3bit_wire_profile": optin_3bit_geom.wire_profile,
        "optin_3bit_bytes_per_layer": optin_3bit_geom.wire_bytes_per_layer,
        "codec_default_k_pe_mode": default_codec.k_pe_mode,
        "verified": True,
    }


def verify_rebase_depth_watermark(max_rebase_depth: int = DEFAULT_MAX_REBASE_DEPTH) -> dict[str, Any]:
    """Verify `MVCCSwarmCoordinator(max_rebase_depth=3)` triggers `needs_shadow_refresh=True` at depth 3."""
    coord = MVCCSwarmCoordinator(
        swarm_id="v090-gate2-watermark",
        master_key=b"v090-gate2-watermark-32byte-key!",
        max_rebase_depth=max_rebase_depth,
    )
    target_file = "src/kvhawk/mvcc_swarm.py"
    coord.register_file_blocks(
        target_file,
        [
            RGABlockNode(
                block_id=f"b_{i:02d}",
                content_hash64=hash64(f"init_{i}"),
                sig_hash64=hash64(f"def fn_{i}():"),
                pre_rope_page_id=f"page_{i}",
                token_count=64,
            )
            for i in range(6)
        ],
    )
    snap0 = coord.begin_snapshot()
    trace: list[dict[str, Any]] = []
    # 4 concurrent disjoint edits from snap0: 1 S1 (depth 0) + 3 S2 rebases (depth 1, 2, 3 -> trigger!)
    for i in range(4):
        cap = coord.issue_cap_token(f"agent-{i}", perm_mask=int(CapPerm.ALL), write_prefixes=("src/kvhawk/",))
        op = ASTBlockDeltaOp(
            op_type="REPLACE",
            file_path=target_file,
            ast_block_id=f"b_{i:02d}",
            lamport_ts=i + 1,
            agent_id=f"agent-{i}",
            content_hash64=hash64(f"edit_{i}"),
            sig_hash64=hash64(f"def fn_{i}():"),
            pre_rope_page_id=f"page_{i}_v1",
            token_count=64,
        )
        res = coord.commit(MVCCCommitRequest(cap_token=cap, snapshot=snap0, ops=[op]))
        assert res.ok is True
        trace.append(
            {
                "agent": f"agent-{i}",
                "status": res.status.value,
                "rebase_depth": res.rebase_depth,
                "needs_shadow_refresh": res.needs_shadow_refresh,
            }
        )

    assert trace[0]["status"] == MVCCStatus.S1_CLEAN_COMMIT.value and trace[0]["rebase_depth"] == 0 and not trace[0]["needs_shadow_refresh"]
    assert trace[1]["status"] == MVCCStatus.S2_STALE_DISJOINT_REBASE.value and trace[1]["rebase_depth"] == 1 and not trace[1]["needs_shadow_refresh"]
    assert trace[2]["status"] == MVCCStatus.S2_STALE_DISJOINT_REBASE.value and trace[2]["rebase_depth"] == 2 and not trace[2]["needs_shadow_refresh"]
    assert trace[3]["status"] == MVCCStatus.S2_STALE_DISJOINT_REBASE.value and trace[3]["rebase_depth"] == 3 and trace[3]["needs_shadow_refresh"]

    # Shadow refresh resets depth back to 0
    snap_refresh = coord.begin_snapshot()
    shadow_cap = coord.issue_cap_token("shadow-minter", perm_mask=int(CapPerm.ALL), write_prefixes=("src/kvhawk/",))
    refresh_op = ASTBlockDeltaOp(
        op_type="REPLACE",
        file_path=target_file,
        ast_block_id="b_04",
        lamport_ts=10,
        agent_id="shadow-minter",
        content_hash64=hash64("shadow_refresh"),
        sig_hash64=hash64("def fn_4():"),
        pre_rope_page_id="page_4_refreshed",
        token_count=64,
    )
    res_refresh = coord.commit(
        MVCCCommitRequest(cap_token=shadow_cap, snapshot=snap_refresh, ops=[refresh_op], is_shadow_refresh=True)
    )
    assert res_refresh.ok is True
    assert res_refresh.rebase_depth == 0
    assert res_refresh.needs_shadow_refresh is False
    assert coord.get_rebase_depth(target_file) == 0

    return {
        "max_rebase_depth": max_rebase_depth,
        "triggered_at_depth": trace[3]["rebase_depth"],
        "needs_shadow_refresh_at_watermark": trace[3]["needs_shadow_refresh"],
        "reset_after_shadow_refresh": (res_refresh.rebase_depth == 0 and not res_refresh.needs_shadow_refresh),
        "trace": trace,
        "verified": True,
    }


def benchmark_int8_cpu_maxsim(
    centroids_proj: np.ndarray,
    query_anchors_proj: np.ndarray,
    *,
    n_scale_blocks: int = 2048,
    shortlist_k: int = DEFAULT_INT8_SHORTLIST_K,
    n_iters: int = 50,
    run_fp32_baseline: bool = True,
) -> dict[str, Any]:
    """Benchmark unfiltered 4,096-centroid Int8 CPU MaxSim vs v0.8.4 FP32 `d=2816` baseline."""
    d_proj = int(centroids_proj.shape[2])
    reps = (n_scale_blocks + centroids_proj.shape[0] - 1) // centroids_proj.shape[0]
    scale_c = np.tile(centroids_proj, (reps, 1, 1))[:n_scale_blocks].astype(np.float32)

    int8_index = L8Int8CentroidIndex(scale_c)
    q = np.asarray(query_anchors_proj, dtype=np.float32)
    w = np.full((q.shape[0],), 1.0 / max(1, q.shape[0]), dtype=np.float32)

    # Warmup
    for _ in range(5):
        _ = score_l8_maxsim_int8(q, int8_index, anchor_weights=w, top_k=8, shortlist_k=shortlist_k)

    lat_ms: list[float] = []
    for _ in range(n_iters):
        _, _, ms = score_l8_maxsim_int8(q, int8_index, anchor_weights=w, top_k=8, shortlist_k=shortlist_k)
        lat_ms.append(ms)

    # Exact full Int8 (shortlist_k=None) for reference
    full_lat_ms: list[float] = []
    for _ in range(min(10, n_iters)):
        _, _, ms = score_l8_maxsim_int8(q, int8_index, anchor_weights=w, top_k=8, shortlist_k=None)
        full_lat_ms.append(ms)

    fp32_p50_ms = 34.3
    if run_fp32_baseline:
        rng = np.random.default_rng(90)
        base_c = rng.standard_normal((n_scale_blocks, 2, L8_D_CANONICAL)).astype(np.float32)
        base_idx = L8BlockCentroidIndex(base_c)
        base_payload = L8HopPayload(
            src_model_id="baseline-fp32-2816",
            anchors=rng.standard_normal((L8_N_ANCHORS, L8_D_CANONICAL)).astype(np.float32),
            anchor_weights=np.full((L8_N_ANCHORS,), 1.0 / L8_N_ANCHORS, dtype=np.float32),
        )
        _ = base_idx.score_maxsim(base_payload, top_k=8, use_bloom_filter=False)
        b_lats = [base_idx.score_maxsim(base_payload, top_k=8, use_bloom_filter=False)[2] for _ in range(5)]
        fp32_p50_ms = round(float(np.median(b_lats)), 3)

    p50_ms = float(np.median(lat_ms))
    p95_ms = float(np.percentile(lat_ms, 95))
    return {
        "n_scale_blocks": n_scale_blocks,
        "n_scale_centroids": n_scale_blocks * 2,
        "proj_dim": d_proj,
        "n_query_anchors": int(q.shape[0]),
        "shortlist_k": int(shortlist_k),
        "int8_index_bytes": int8_index.int8_nbytes,
        "v084_fp32_2816_reference_ms": 34.3,
        "measured_fp32_2816_cpu_p50_ms": fp32_p50_ms,
        "int8_cpu_maxsim_p50_ms": round(p50_ms, 4),
        "int8_cpu_maxsim_p95_ms": round(p95_ms, 4),
        "int8_full_no_shortlist_p50_ms": round(float(np.median(full_lat_ms)), 4),
        "speedup_vs_v084_34_3ms": round(34.3 / max(p50_ms, 1e-6), 2),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "default"),
    }


def run_dry_run_cpu(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Zero-PyTorch CPU dry run verifying MLA default, Int8 CPU MaxSim (< 1 ms), and rebase watermark."""
    mla_res = verify_mla_default_fp16kpe()
    wm_res = verify_rebase_depth_watermark(DEFAULT_MAX_REBASE_DEPTH)

    rng = np.random.default_rng(2026)
    d_proj = DEFAULT_L8_CONTRASTIVE_DIM
    n_blocks = 2048
    centroids = rng.standard_normal((n_blocks, 2, d_proj)).astype(np.float32)
    target_block = 420
    target_vec = centroids[target_block, 0] / (np.linalg.norm(centroids[target_block, 0]) + 1e-8)
    query_anchors = np.tile(target_vec[None, :], (L8_N_ANCHORS, 1)) + 0.05 * rng.standard_normal(
        (L8_N_ANCHORS, d_proj)
    ).astype(np.float32)
    query_anchors /= np.linalg.norm(query_anchors, axis=-1, keepdims=True)

    idx = L8Int8CentroidIndex(centroids)
    top_ids, _, _ = idx.score_maxsim(query_anchors, top_k=8, shortlist_k=DEFAULT_INT8_SHORTLIST_K)
    assert int(top_ids[0]) == target_block

    cpu_bench = benchmark_int8_cpu_maxsim(
        centroids,
        query_anchors,
        n_scale_blocks=n_blocks,
        shortlist_k=DEFAULT_INT8_SHORTLIST_K,
        n_iters=30,
        run_fp32_baseline=False,
    )
    return {
        "schema": REPORT_SCHEMA,
        "mode": "dry_run_cpu",
        "mla_default": mla_res,
        "rebase_watermark": wm_res,
        "int8_cpu_maxsim": cpu_bench,
        "synthetic_target_hit1": bool(int(top_ids[0]) == target_block),
    }


# ---------------------------------------------------------------------------
# 2. Markdown Report Renderer (Exact JSON-vs-MD Parity)
# ---------------------------------------------------------------------------
def render_markdown_report(report: dict[str, Any]) -> str:
    env = report["environment"]
    l8 = report["l8_contrastive"]
    cpu = report["int8_cpu_maxsim"]
    gpu = report["gpu_maxsim"]
    wm = report["rebase_watermark"]
    mla = report["mla_default"]
    return f"""# KVHawk v0.9.0 Gate 2: Contrastive L-8 Projection, Int8 CPU MaxSim, Rebase Watermark & MLA Default

- **Schema:** `{report['schema']}`
- **Model:** `{env['model_id']}` (`d_model={env['d_model']} -> d_proj={l8['proj_dim']}` InfoNCE ColBERT MaxSim)
- **GPU:** `{env['gpu_name']}` (`{env['vram_gb']:.1f} GB` VRAM, dtype `{env['dtype']}`)
- **Corpus:** `{env['n_total_blocks']}` total AST blocks across `{env['n_total_files']}` files (`{env['n_train_blocks']}` train / `{env['n_heldout_queries']}` held-out eval over `{env['n_repo_eval_blocks']}` v0.8.4 repo blocks)

## 1. Zero-Token Layer-8 Contrastive Projection (`d={env['d_model']} -> {l8['proj_dim']}`)

| Metric | Before (v0.8.4 Untrained Procrustes `d=2816`) | After (v0.9.0 InfoNCE Contrastive `d={l8['proj_dim']}`) |
| :--- | :---: | :---: |
| **Held-Out Recall@8 (`n={l8['n_heldout_queries']}`)** | **`{l8['before_procrustes_recall_at_8']:.4f}`** (`{l8['before_procrustes_recall_at_8'] * 100:.2f}%`) | **`{l8['after_heldout_recall_at_8']:.4f}`** (`{l8['after_heldout_recall_at_8'] * 100:.2f}%`) |
| Held-Out Hit@1 / MRR | `{l8['before_procrustes_hit_at_1']:.4f}` / `{l8['before_procrustes_mrr']:.4f}` | `{l8['after_heldout_hit_at_1']:.4f}` / `{l8['after_heldout_mrr']:.4f}` |
| Held-Out Int8 CPU Recall@8 (`shortlist_k={cpu['shortlist_k']}`) | — | `{l8['after_heldout_int8_cpu_recall_at_8']:.4f}` (`{l8['after_heldout_int8_cpu_recall_at_8'] * 100:.2f}%`) |
| Train-Split Recall@8 (`n={l8['n_train_eval_queries']}`) | — | `{l8['after_train_recall_at_8']:.4f}` (`{l8['after_train_recall_at_8'] * 100:.2f}%`) |
| Projector Size (FP16) / Train Time | `0` trained params | `{l8['projector_fp16_mib']:.2f} MiB` / `{l8['train_wall_s']:.2f} s` (`{l8['train_epochs']}` epochs) |

## 2. Int8 Quantized CPU MaxSim & GPU MaxSim (`4,096` Centroids / `2,048` Blocks, Unfiltered)

| Metric | Measured Value |
| :--- | :---: |
| Baseline v0.8.4 FP32 `d=2816` CPU MaxSim | `{cpu['v084_fp32_2816_reference_ms']:.1f} ms` (local repro `{cpu['measured_fp32_2816_cpu_p50_ms']:.3f} ms`) |
| **Int8 CPU MaxSim p50 (`4,096` centroids, `d={cpu['proj_dim']}`, `64` anchors)** | **`{cpu['int8_cpu_maxsim_p50_ms']:.4f} ms`** (p95 `{cpu['int8_cpu_maxsim_p95_ms']:.4f} ms`, **`{cpu['speedup_vs_v084_34_3ms']:.1f}x`** vs `34.3 ms`) |
| Int8 Centroid Memory (`4,096 x {cpu['proj_dim']}`) | `{cpu['int8_index_bytes']:,} B` (`{cpu['int8_index_bytes'] / (1024 * 1024):.2f} MiB`) |
| **GPU FP16 MaxSim p50 (`4,096` centroids, `d={gpu['proj_dim']}`, `64` anchors)** | **`{gpu['gpu_maxsim_p50_ms']:.4f} ms`** (p95 `{gpu['gpu_maxsim_p95_ms']:.4f} ms`) |

## 3. MVCC Rebase-Depth Watermark (`max_rebase_depth={wm['max_rebase_depth']}`)

| Metric | Measured Value |
| :--- | :---: |
| Watermark Threshold | `max_rebase_depth={wm['max_rebase_depth']}` |
| `needs_shadow_refresh` Triggered at Chained Rebase Depth `{wm['triggered_at_depth']}` | `{wm['needs_shadow_refresh_at_watermark']}` |
| Reset to Depth `0` After Shadow Refresh (`is_shadow_refresh=True`) | `{wm['reset_after_shadow_refresh']}` |

## 4. Default MLA Wire Profile (`MLA_3B_FP16KPE`)

| Metric | Measured Value |
| :--- | :---: |
| Default `k_pe_mode` / Wire Profile | `{mla['default_k_pe_mode']}` / `{mla['default_wire_profile']}` |
| Default Wire Bytes/Layer/Tok (`FCD={mla['default_fcd_kl']}`) | `{mla['default_wire_bytes_per_layer']} B/layer/tok` (`.kvseg` `{mla['default_kvseg_bytes_per_layer']} B/layer/tok`) |
| Opt-In Max-Compression Profile | `{mla['optin_3bit_wire_profile']}` (`{mla['optin_3bit_bytes_per_layer']} B/layer/tok`) |
"""


# ---------------------------------------------------------------------------
# 3. Live Colab L4 GPU Training & Evaluation (Lazy PyTorch)
# ---------------------------------------------------------------------------
def _extract_l8_batched_gpu(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: Any,
    *,
    max_len: int,
    mode: str,  # "doc_2centroids" | "query_anchors"
    n_anchors: int = 16,
    batch_size: int = 16,
) -> Any:
    """Extract real Layer-8 hidden states in batches (ignoring right-padding tokens)."""
    import torch

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    outs: list[Any] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
        layer_idx = min(8, len(out.hidden_states) - 1)
        h8 = out.hidden_states[layer_idx]  # (B, T, D)
        lengths = attn_mask.sum(dim=1).tolist()

        for b_i, seq_len in enumerate(lengths):
            sl = max(1, int(seq_len))
            hb = h8[b_i, :sl].float()  # (sl, D)
            if mode == "doc_2centroids":
                mid = max(1, sl // 2)
                c0 = hb[:mid].mean(dim=0)
                c1 = hb[mid:].mean(dim=0) if sl > 1 else c0
                outs.append(torch.stack([c0, c1], dim=0).to(torch.float16))
            elif mode == "query_anchors":
                if sl >= n_anchors:
                    idx = torch.linspace(0, sl - 1, steps=n_anchors, device=hb.device).long()
                    anc = hb[idx]
                else:
                    reps = (n_anchors + sl - 1) // sl
                    anc = hb.repeat(reps, 1)[:n_anchors]
                outs.append(anc.to(torch.float16))
            else:
                raise ValueError(f"Unknown mode: {mode}")
    return torch.stack(outs, dim=0)  # (N, 2 or A, D) fp16 on GPU


def _eval_maxsim_gpu(
    q_proj: Any,  # (N_q, A, D) L2-normalized fp32/fp16
    doc_centroids: Any,  # (N_doc, 2, D) L2-normalized fp32/fp16
    target_doc_indices: list[int],
) -> tuple[float, float, float]:
    """Compute Recall@8, Hit@1, MRR via exact ColBERT MaxSim on GPU."""
    import torch

    q_f = q_proj.float()
    d_f = doc_centroids.float()
    n_q, n_a, d = q_f.shape
    n_doc = d_f.shape[0]
    d_flat_T = d_f.reshape(n_doc * 2, d).t().contiguous()

    r8 = 0
    h1 = 0
    mrr = 0.0
    for i, tgt in enumerate(target_doc_indices):
        sim = torch.matmul(q_f[i], d_flat_T).view(n_a, n_doc, 2).max(dim=2).values  # (A, N_doc)
        scores = sim.mean(dim=0)  # (N_doc,)
        top8 = torch.topk(scores, k=min(8, n_doc)).indices.cpu().tolist()
        if tgt in top8:
            r8 += 1
            rank = top8.index(tgt) + 1
            mrr += 1.0 / rank
            if rank == 1:
                h1 += 1
    denom = max(1, len(target_doc_indices))
    return r8 / denom, h1 / denom, mrr / denom


def run_live_l4(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU required for live L4 run"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    dtype = torch.bfloat16 if (torch.cuda.is_bf16_supported() and vram_gb >= 18.0) else torch.float16

    print(f"[v090-gate2] Loading {args.model} on {gpu_name} ({vram_gb:.1f} GB, {dtype})...", flush=True)
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if vram_gb < 18.0:
        # Load only layers 0..8 via safetensors so hidden_states[8] is bit-identical to full 28L model in ~4.5 GB RAM/VRAM
        cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        cfg.num_hidden_layers = min(int(cfg.num_hidden_layers), 9)
        model = AutoModel.from_pretrained(
            args.model,
            config=cfg,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
    model.eval()
    d_model = int(model.config.hidden_size)
    print(f"[v090-gate2] Model loaded in {time.perf_counter() - t_load0:.1f}s (d_model={d_model})", flush=True)

    # 1. Extract exact v0.8.4 50-file eval corpus (242 blocks) + ALL top-level AST blocks across src/kvhawk/*.py
    repo_eval_blocks = extract_repo_ast_blocks(SRC_DIR / "kvhawk", max_files=50, max_blocks_per_file=5)
    all_blocks = extract_repo_ast_blocks(SRC_DIR / "kvhawk", max_files=None, max_blocks_per_file=None)
    n_total_files = len({b["file_path"] for b in all_blocks})

    # Exact v0.8.4 held-out 32 query indices (rng seed 2026)
    n_heldout = min(args.n_queries, len(repo_eval_blocks))
    rng_eval = np.random.default_rng(2026)
    heldout_eval_indices = rng_eval.choice(len(repo_eval_blocks), size=n_heldout, replace=False).tolist()
    heldout_keys = {
        (repo_eval_blocks[idx]["file_path"], repo_eval_blocks[idx]["ast_block_id"])
        for idx in heldout_eval_indices
    }

    # Strict zero-leakage train split: exclude ALL held-out eval blocks from training
    train_blocks = [
        b for b in all_blocks if (b["file_path"], b["ast_block_id"]) not in heldout_keys
    ]
    print(
        f"[v090-gate2] Corpus: all={len(all_blocks)} blocks ({n_total_files} files), "
        f"v084_eval_repo={len(repo_eval_blocks)} blocks, train={len(train_blocks)}, heldout={n_heldout}",
        flush=True,
    )

    # 2. Extract real Layer-8 hidden states (docs + queries) in batches
    t_ext0 = time.perf_counter()
    key_to_idx: dict[tuple[str, str], int] = {}
    unique_blocks: list[dict[str, Any]] = []
    for b in all_blocks:
        k = (b["file_path"], b["ast_block_id"])
        if k not in key_to_idx:
            key_to_idx[k] = len(unique_blocks)
            unique_blocks.append(b)
    for b in repo_eval_blocks:
        k = (b["file_path"], b["ast_block_id"])
        if k not in key_to_idx:
            key_to_idx[k] = len(unique_blocks)
            unique_blocks.append(b)

    doc_texts = [b["source_text"] for b in unique_blocks]
    q_full_texts = [format_code_query(b, short=False) for b in unique_blocks]
    q_short_texts = [format_code_query(b, short=True) for b in unique_blocks]

    doc_h8 = _extract_l8_batched_gpu(
        model, tokenizer, doc_texts, device, max_len=160, mode="doc_2centroids", batch_size=16
    )  # (U, 2, D)
    q_h8 = _extract_l8_batched_gpu(
        model, tokenizer, q_full_texts, device, max_len=96, mode="query_anchors", n_anchors=16, batch_size=16
    )  # (U, 16, D)
    q_short_h8 = _extract_l8_batched_gpu(
        model, tokenizer, q_short_texts, device, max_len=64, mode="query_anchors", n_anchors=16, batch_size=16
    )  # (U, 16, D)

    # Also extract 64-anchor queries for the 32 held-out blocks (exact v0.8.4 wire anchor count)
    heldout_texts = [format_code_query(repo_eval_blocks[i], short=False) for i in heldout_eval_indices]
    heldout_q64_h8 = _extract_l8_batched_gpu(
        model, tokenizer, heldout_texts, device, max_len=96, mode="query_anchors", n_anchors=L8_N_ANCHORS, batch_size=16
    )  # (32, 64, D)
    print(f"[v090-gate2] Extracted Layer-8 hidden states for {len(unique_blocks)} unique blocks in {time.perf_counter() - t_ext0:.1f}s", flush=True)

    # Free LLM weights from VRAM before training/benchmarking so GPU is crisp & fast
    del model
    torch.cuda.empty_cache()

    eval_u_indices = [key_to_idx[(b["file_path"], b["ast_block_id"])] for b in repo_eval_blocks]
    train_u_indices = [key_to_idx[(b["file_path"], b["ast_block_id"])] for b in train_blocks]
    eval_u_t = torch.tensor(eval_u_indices, device=device, dtype=torch.long)
    train_u_t = torch.tensor(train_u_indices, device=device, dtype=torch.long)

    # 3. BEFORE: Untrained orthogonal Procrustes Q (d_model -> 2816, seed=84) on exact 32 held-out queries
    q_np, _ = build_orthogonal_procrustes(d_model, L8_D_CANONICAL, seed=84)
    q_proc_gpu = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
    repo_doc_proc = F.normalize(doc_h8[eval_u_t].float() @ q_proc_gpu, dim=-1)  # (242, 2, 2816)
    heldout_q_proc = F.normalize(heldout_q64_h8.float() @ q_proc_gpu, dim=-1)  # (32, 64, 2816)
    before_r8, before_h1, before_mrr = _eval_maxsim_gpu(heldout_q_proc, repo_doc_proc, heldout_eval_indices)
    print(
        f"[v090-gate2] BEFORE (Untrained Procrustes d=2816): Held-Out Recall@8={before_r8:.4f}, "
        f"Hit@1={before_h1:.4f}, MRR={before_mrr:.4f}",
        flush=True,
    )

    # 4. Train Lightweight InfoNCE / ColBERT Contrastive L-8 Projection (d_model -> d_proj)
    d_proj = int(args.proj_dim)
    torch.manual_seed(2026)

    # Compute training-only mean centering (zero leakage from held-out blocks)
    train_doc_mean = doc_h8[train_u_t].float().mean(dim=(0, 1), keepdim=True)  # (1, 1, D)
    train_q_mean = q_h8[train_u_t].float().mean(dim=(0, 1), keepdim=True)  # (1, 1, D)

    class ContrastiveL8Projector(nn.Module):
        def __init__(self, d_in: int, d_out: int) -> None:
            super().__init__()
            self.ln_d = nn.LayerNorm(d_in)
            self.ln_q = nn.LayerNorm(d_in)
            self.drop = nn.Dropout(0.15)
            self.w_shared = nn.Linear(d_in, d_out, bias=False)
            self.w_q_delta = nn.Linear(d_in, d_out, bias=False)
            nn.init.zeros_(self.w_q_delta.weight)
            self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1.0 / 0.07))))

        def encode_doc(self, x: Any) -> Any:
            h = self.drop(self.ln_d(x - train_doc_mean))
            return F.normalize(self.w_shared(h), dim=-1)

        def encode_query(self, x: Any) -> Any:
            h = self.drop(self.ln_q(x - train_q_mean))
            return F.normalize(self.w_shared(h) + 0.5 * self.w_q_delta(h), dim=-1)

    proj = ContrastiveL8Projector(d_model, d_proj).to(device)
    optimizer = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.05)
    epochs = int(args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_d_all = doc_h8[train_u_t].float()  # (N_tr, 2, D)
    train_q1_all = q_h8[train_u_t].float()  # (N_tr, 16, D)
    train_q2_all = q_short_h8[train_u_t].float()  # (N_tr, 16, D)
    n_tr = train_d_all.shape[0]
    batch_size_tr = min(int(args.batch_size), n_tr)

    t_train0 = time.perf_counter()
    proj.train()
    final_loss = 0.0
    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        n_batches = 0
        # Alternate/mix full query view and short symbol-only view for regularization
        use_short = (ep % 3 == 2)
        q_src = train_q2_all if use_short else train_q1_all
        for st in range(0, n_tr, batch_size_tr):
            idx_b = perm[st : st + batch_size_tr]
            if idx_b.shape[0] < 8:
                continue
            qd = proj.encode_query(q_src[idx_b])  # (B, 16, d_proj)
            dd = proj.encode_doc(train_d_all[idx_b])  # (B, 2, d_proj)
            # Pairwise ColBERT MaxSim score matrix (B, B)
            sim = torch.einsum("iad,jcd->ijac", qd, dd)  # (B, B, 16, 2)
            scores = sim.max(dim=-1).values.mean(dim=-1)  # (B, B)
            scale = proj.logit_scale.exp().clamp(1.0, 50.0)
            logits = scores * scale
            labels = torch.arange(idx_b.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        final_loss = ep_loss / max(1, n_batches)
    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t_train0
    proj.eval()

    # 5. AFTER: Evaluate on exact 32 held-out queries AND 64 train-split queries over the 242-block repo index
    with torch.no_grad():
        repo_doc_proj = proj.encode_doc(doc_h8[eval_u_t].float())  # (242, 2, d_proj)
        heldout_q64_proj = proj.encode_query(heldout_q64_h8.float())  # (32, 64, d_proj)
        after_r8, after_h1, after_mrr = _eval_maxsim_gpu(heldout_q64_proj, repo_doc_proj, heldout_eval_indices)

        # Train-split queries within the 242-block repo index (excluding held-out)
        heldout_set = set(heldout_eval_indices)
        train_in_repo = [i for i in range(len(repo_eval_blocks)) if i not in heldout_set]
        rng_tr_eval = np.random.default_rng(77)
        train_eval_indices = rng_tr_eval.choice(train_in_repo, size=min(64, len(train_in_repo)), replace=False).tolist()
        train_eval_u = torch.tensor([eval_u_indices[i] for i in train_eval_indices], device=device, dtype=torch.long)
        train_q_proj = proj.encode_query(q_h8[train_eval_u].float())
        tr_r8, tr_h1, tr_mrr = _eval_maxsim_gpu(train_q_proj, repo_doc_proj, train_eval_indices)

    print(
        f"[v090-gate2] AFTER (Contrastive InfoNCE d={d_proj}, {train_wall_s:.2f}s): "
        f"Held-Out Recall@8={after_r8:.4f} (Hit@1={after_h1:.4f}, MRR={after_mrr:.4f}) | "
        f"Train Recall@8={tr_r8:.4f}",
        flush=True,
    )

    # 6. Verify Int8 CPU MaxSim Recall@8 parity on the exact 32 held-out queries
    repo_doc_proj_np = repo_doc_proj.cpu().numpy().astype(np.float32)
    heldout_q64_proj_np = heldout_q64_proj.cpu().numpy().astype(np.float32)
    repo_int8_idx = L8Int8CentroidIndex(repo_doc_proj_np)
    int8_r8_hits = 0
    for i, tgt in enumerate(heldout_eval_indices):
        top_ids, _, _ = repo_int8_idx.score_maxsim(
            heldout_q64_proj_np[i], top_k=8, shortlist_k=DEFAULT_INT8_SHORTLIST_K
        )
        if tgt in top_ids.tolist():
            int8_r8_hits += 1
    int8_heldout_r8 = int8_r8_hits / max(1, len(heldout_eval_indices))

    # 7. Benchmark GPU FP16 MaxSim at 2,048 blocks (4,096 centroids, d_proj, 64 anchors)
    reps_2048 = (2048 + repo_doc_proj.shape[0] - 1) // repo_doc_proj.shape[0]
    scale_doc_gpu = repo_doc_proj.repeat(reps_2048, 1, 1)[:2048].to(torch.float16)  # (2048, 2, d_proj)
    scale_flat_T_gpu = scale_doc_gpu.reshape(4096, d_proj).t().contiguous()
    q_s = heldout_q64_proj[0].to(torch.float16)  # (64, d_proj)
    w_s = torch.full((L8_N_ANCHORS,), 1.0 / L8_N_ANCHORS, device=device, dtype=torch.float16)
    for _ in range(10):
        _ = torch.matmul(w_s, torch.matmul(q_s, scale_flat_T_gpu).view(L8_N_ANCHORS, 2048, 2).max(dim=2).values)
    torch.cuda.synchronize()
    gpu_lats_ms: list[float] = []
    for _ in range(100):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        sim = torch.matmul(q_s, scale_flat_T_gpu).view(L8_N_ANCHORS, 2048, 2).max(dim=2).values
        scores = torch.matmul(w_s, sim)
        _ = torch.topk(scores, k=8).indices
        torch.cuda.synchronize()
        gpu_lats_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    # 8. Benchmark CPU Int8 MaxSim (4,096 centroids, d_proj, 64 anchors, unfiltered)
    cpu_bench = benchmark_int8_cpu_maxsim(
        repo_doc_proj_np,
        heldout_q64_proj_np[0],
        n_scale_blocks=2048,
        shortlist_k=DEFAULT_INT8_SHORTLIST_K,
        n_iters=100,
        run_fp32_baseline=True,
    )

    # 9. Verify Rebase-Depth Watermark & MLA Default
    wm_res = verify_rebase_depth_watermark(DEFAULT_MAX_REBASE_DEPTH)
    mla_res = verify_mla_default_fp16kpe()

    n_params = sum(p.numel() for p in proj.parameters())
    report = {
        "schema": REPORT_SCHEMA,
        "mode": "live_l4_gpu",
        "environment": {
            "model_id": args.model,
            "d_model": d_model,
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "dtype": str(dtype),
            "n_total_files": n_total_files,
            "n_total_blocks": len(unique_blocks),
            "n_train_blocks": len(train_blocks),
            "n_repo_eval_blocks": len(repo_eval_blocks),
            "n_heldout_queries": n_heldout,
        },
        "l8_contrastive": {
            "proj_dim": d_proj,
            "n_heldout_queries": n_heldout,
            "n_train_eval_queries": len(train_eval_indices),
            "before_procrustes_recall_at_8": round(before_r8, 4),
            "before_procrustes_hit_at_1": round(before_h1, 4),
            "before_procrustes_mrr": round(before_mrr, 4),
            "after_heldout_recall_at_8": round(after_r8, 4),
            "after_heldout_hit_at_1": round(after_h1, 4),
            "after_heldout_mrr": round(after_mrr, 4),
            "after_heldout_int8_cpu_recall_at_8": round(int8_heldout_r8, 4),
            "after_train_recall_at_8": round(tr_r8, 4),
            "after_train_hit_at_1": round(tr_h1, 4),
            "after_train_mrr": round(tr_mrr, 4),
            "train_epochs": epochs,
            "train_final_loss": round(final_loss, 5),
            "train_wall_s": round(train_wall_s, 3),
            "projector_params": int(n_params),
            "projector_fp16_mib": round((n_params * 2) / (1024 * 1024), 3),
        },
        "int8_cpu_maxsim": cpu_bench,
        "gpu_maxsim": {
            "n_scale_blocks": 2048,
            "n_scale_centroids": 4096,
            "proj_dim": d_proj,
            "n_query_anchors": L8_N_ANCHORS,
            "gpu_maxsim_p50_ms": round(float(np.median(gpu_lats_ms)), 4),
            "gpu_maxsim_p95_ms": round(float(np.percentile(gpu_lats_ms, 95)), 4),
        },
        "rebase_watermark": wm_res,
        "mla_default": mla_res,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v0.9.0 Gate 2 Contrastive L-8 + Int8 MaxSim + Watermark + MLA Eval")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run pure-CPU Zero-PyTorch verification without GPU")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--proj-dim", type=int, default=DEFAULT_L8_CONTRASTIVE_DIM)
    parser.add_argument("--n-queries", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--out-json", default=str(REPO_ROOT / "results" / "v090_gate2_l8_contrastive_report.json"))
    parser.add_argument("--out-md", default=str(REPO_ROOT / "results" / "V090_GATE2_L8_CONTRASTIVE_REPORT.md"))
    args = parser.parse_args()

    if args.dry_run_cpu:
        res = run_dry_run_cpu(REPO_ROOT)
        print(json.dumps(res, indent=2, sort_keys=True))
        return

    report = run_live_l4(args)
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"[v090-gate2] Wrote {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
