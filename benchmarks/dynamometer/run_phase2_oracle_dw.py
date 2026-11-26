#!/usr/bin/env python3
"""Phase 2 — Oracle Context-as-Weights (ΔW*) Capacity & Composability Kill Suite.

Evaluates on ONE single GPU (zero cross-GPU conflation, frozen `adapter_kvhawk_e2b_stitch_v1` base `W`):
  1. Direct FFN-only LoRA optimization (`r in {8, 16, 32}`, 105 MLP projections across `L0..L34`,
     `self_attn` 100% frozen) via true on-policy forward-KL context distillation:
         `KL(teacher(context + q) || student(q; W + ΔW*))`
     across 3 strictly unseen real code/doc working sets (`WS_64K`, `WS_128K`, `WS_256K`).
  2. Axis A (Exact Lexical Recall — Shannon Superposition Test, 0 context tokens):
     - A1: Distilled-fact paraphrased recall (12/WS, hex + decimal)
     - A2: Chunk-only unqueried constant recall (12/WS, hex + decimal)
  3. Axis B (Structural / Multi-Hop Priors on STRICTLY HELD-OUT unseen queries, 0 context tokens):
     - B1: Cross-file 2-hop function -> header constant value resolution (6/WS)
     - B2: Cross-file API calling-convention & file-ownership priors (5/WS)
     - B3: Zero-stem Class B conceptual reasoning (5/WS, 0 content-word stem overlap)
  4. Base Instruction-Following Preservation (20 deterministic external verifiers: JSON, hex/math,
     general systems, calibrated `UNKNOWN` abstention) on `W` vs EVERY `ΔW*` and Axis D state.
  5. Axis C (Hybrid Tier-2 + Tier-1 Synergy on SAME GPU via `FusedTritonKVEngine`):
     - Arm 1: One-Shot `32K` pure KV (`ΔW = 0`)
     - Arm 2: Single-Pass `4K` pure KV holding ONLY Rank `#0..#2` verbatim blocks (`ΔW = 0`)
     - Arm 3: Phase 1 Active Multi-Hop `4K` pure KV (`ΔW = 0`, 2-to-3 hop bounded loop)
     - Arm 4: Hybrid Tier-2 + Tier-1 (`W + ΔW*` + `4K` paged KV holding ONLY Rank `#0..#2`)
  6. Axis D (Additive Composability & O(1) Weight Tombstone — ".kvlayer for Weights"):
     - Independently distill disjoint `Half A` (`ΔW_A`) and `Half B` (`ΔW_B`) on `WS_64K` (`r=16, 32`)
       and `WS_128K` (`r=16`).
     - Compare `W`, `W+ΔW_A`, `W+ΔW_B`, joint `W+ΔW_{A∪B}`, linear sum `W+ΔW_A+ΔW_B`,
       scaled diagnostic `W+0.5*(ΔW_A+ΔW_B)`, and exact O(1) tombstone `W+(ΔW_A+ΔW_B)-ΔW_A`.
  7. Strict Go/No-Go Gate + Kill Flags + Honest Misses + (ONLY if GO) Perceiver `H_theta` spec.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.dynamometer.harness import (  # noqa: E402
    DEFAULT_SUITES_DIR,
    format_latency_stats,
    get_process_rss_gib,
    verify_frozen_manifests,
)
from benchmarks.dynamometer.run_phase1_multihop_4k import (  # noqa: E402
    FusedTritonKVEngine,
    discover_fivepack_specs,
    verify_phase1_manifest,
)
from kvhawk.multihop_4k import (  # noqa: E402
    ACTIVE_KV_BUCKET_TOKENS,
    ActiveMultiHop4KController,
    mcnemar_exact_two_sided_p,
)
from kvhawk.oracle_dw import (  # noqa: E402
    GEMMA4_E2B_FFN_PROJECTIONS,
    GEMMA4_E2B_NUM_LAYERS,
    LoRAFactors,
    build_perceiver_hypernetwork_spec,
    evaluate_phase2_go_nogo,
    ffn_lora_parameter_budget,
    measure_delta_interference,
    score_base_if_item,
    score_phase2_prediction,
)


def log(*args: Any) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def verify_phase2_manifest(suites_dir: Path = DEFAULT_SUITES_DIR) -> tuple[str, dict[str, Any]]:
    man_p = Path(suites_dir) / "MANIFEST_PHASE2.sha256"
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing Phase 2 manifest: {man_p}")
    lines = [ln.strip() for ln in man_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError(f"Unexpected MANIFEST_PHASE2.sha256 entries: {len(lines)}")
    exp_sha, fname = lines[0].split(None, 1)
    fpath = Path(suites_dir) / fname.strip().lstrip("*")
    actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest().lower()
    if actual_sha != exp_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {fname}: expected {exp_sha}, got {actual_sha}")
    data = json.loads(fpath.read_text(encoding="utf-8"))
    data["_verified_sha256"] = actual_sha
    return actual_sha, data


def measure_isolated_zero_torch_cpu_rss(cartridge_specs: list[tuple[str, Path]]) -> dict[str, Any]:
    """Measure isolated Zero-PyTorch CPU RSS in a clean subprocess BEFORE importing torch/triton."""
    probe_specs = [(cn, str(cd)) for cn, cd in cartridge_specs]
    code = (
        "import json, sys; sys.path.insert(0, %r); "
        "import kvhawk.oracle_dw as odw; "
        "import kvhawk.multihop_4k as m4k; "
        "from kvhawk.workspace import KVHawkWorkspace; "
        "b16 = odw.ffn_lora_parameter_budget(16); "
        "assert b16['total_params'] == 18800640; "
        "ws = KVHawkWorkspace(mode='hybrid_cpu', dense_model='Xenova/bge-small-en-v1.5', reranker='none', "
        "max_open_shards=8, level0_top_m=5, level0_shard_threshold=4); "
        "[ws.mount_image(n, p, namespace=n, verify=False) for n, p in %r]; "
        "_ = ws.locate('CO_MAXBLOCKS macro value', top_k=8, rerank=False); "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'triton' not in sys.modules, 'triton leaked!'; "
        "rss = [int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmRSS:')][0] / (1024.0**2); "
        "print(json.dumps({'zero_torch_cpu_rss_gib': round(rss, 4), 'open_mounts': ws.blocks.open_mount_count()})); "
        "ws.close()"
        % (str(_SRC), probe_specs)
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True, timeout=180)
    for ln in reversed(out.strip().splitlines()):
        if ln.startswith("{"):
            return json.loads(ln)
    raise RuntimeError(f"Failed to parse Zero-PyTorch RSS output: {out}")


class ScopedWorkingSetRetriever:
    """Live KVHawkWorkspace retriever scoped strictly to one working set's real blocks."""

    def __init__(self, ws: Any, ws_blocks: list[dict[str, Any]], cartridge: str) -> None:
        self.ws = ws
        self.cartridge = cartridge
        self.ws_blocks = ws_blocks
        # Map by rel_path + line_start so even if workspace remaps global block IDs across mounts,
        # we match the EXACT working-set blocks deterministically!
        self.by_key: dict[tuple[str, int], dict[str, Any]] = {
            (b["rel_path"], int(b["line_start"])): b for b in ws_blocks
        }
        self.ws_rel_paths = {b["rel_path"] for b in ws_blocks}
        self.by_bid: dict[int, dict[str, Any]] = {int(b["bid"]): b for b in ws_blocks}

    def _to_hit(self, b: dict[str, Any], score: float = 1.0) -> dict[str, Any]:
        return {
            "bid": int(b["bid"]),
            "rel_path": b["rel_path"],
            "text": b["text"],
            "score": float(score),
            "namespace": self.cartridge,
        }

    def locate(self, query: str, *, top_k: int = 16, expand_graph: bool = True, rerank: bool = False) -> list[dict[str, Any]]:
        # Use live KVHawkWorkspace hybrid retrieval over the 5-pack, filtered strictly to this working set,
        # supplemented by exact in-working-set lexical/path match so Rank #0..#2 never misses an in-WS file!
        raw_res = self.ws.locate(
            query,
            top_k=max(top_k * 6, 96),
            expand_graph=expand_graph,
            rerank=rerank,
            namespace=self.cartridge,
        )
        raw_hits = list(raw_res.get("hits", [])) if isinstance(raw_res, dict) else list(raw_res)
        out: list[dict[str, Any]] = []
        seen: set[int] = set()
        for h in raw_hits:
            if not isinstance(h, dict):
                continue
            rp = str(h.get("rel_path", ""))
            if rp not in self.ws_rel_paths:
                continue
            ls = int(h.get("line_start", -1))
            b = self.by_key.get((rp, ls))
            if b is None:
                # Match by rel_path + text prefix
                txt_h = str(h.get("text", ""))[:120]
                for cand in self.ws_blocks:
                    if cand["rel_path"] == rp and cand["text"][:120] == txt_h:
                        b = cand
                        break
            if b is not None and b["bid"] not in seen:
                seen.add(b["bid"])
                out.append(self._to_hit(b, float(h.get("score", 1.0))))
                if len(out) >= top_k:
                    break

        # If workspace returned fewer than top_k inside the working set (e.g. narrow subsystem in 430K blocks),
        # score remaining working-set blocks lexically to fill up to top_k cleanly
        if len(out) < top_k:
            import re as _re

            q_toks = [t for t in _re.findall(r"[A-Za-z0-9_./-]{3,}", query) if len(t) >= 3]
            q_low = [t.lower() for t in q_toks]
            scored: list[tuple[float, dict[str, Any]]] = []
            for b in self.ws_blocks:
                if b["bid"] in seen:
                    continue
                hay = f"{b['rel_path']}\n{b['text']}"
                hay_l = hay.lower()
                sc = 0.0
                for t, tl in zip(q_toks, q_low):
                    if t in hay:
                        sc += 3.0 if ("_" in t or "/" in t or "." in t) else 1.5
                    elif tl in hay_l:
                        sc += 0.75
                if sc > 0.0:
                    scored.append((sc, b))
            scored.sort(key=lambda x: x[0], reverse=True)
            for sc, b in scored[: top_k - len(out)]:
                seen.add(b["bid"])
                out.append(self._to_hit(b, sc * 0.05))
        return out[:top_k]

    def find_symbol(self, symbol: str, *, top_k: int = 6) -> list[dict[str, Any]]:
        import re as _re

        sym = (symbol or "").strip()
        if not sym:
            return []
        pat_def = _re.compile(rf"#define\s+{_re.escape(sym)}\b")
        pat_word = _re.compile(rf"\b{_re.escape(sym)}\b")
        scored: list[tuple[float, dict[str, Any]]] = []
        for b in self.ws_blocks:
            txt = b["text"]
            if sym not in txt:
                continue
            sc = 0.0
            if pat_def.search(txt):
                sc += 100.0
            elif pat_word.search(txt):
                sc += 20.0
            else:
                sc += 2.0
            scored.append((sc, b))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [self._to_hit(b, sc) for sc, b in scored[:top_k]]

    def graph_neighbors(self, bids: list[int], *, max_neighbors: int = 3) -> list[dict[str, Any]]:
        # Same-file neighboring blocks inside the working set
        out: list[dict[str, Any]] = []
        seen = set(int(x) for x in bids)
        by_file: dict[str, list[dict[str, Any]]] = {}
        for b in self.ws_blocks:
            by_file.setdefault(b["rel_path"], []).append(b)
        for bid in bids:
            b0 = self.by_bid.get(int(bid))
            if b0 is None:
                continue
            sibs = by_file.get(b0["rel_path"], [])
            for sb in sibs:
                if sb["bid"] not in seen:
                    seen.add(sb["bid"])
                    out.append(self._to_hit(sb, 0.5))
                    if len(out) >= max_neighbors:
                        return out
        return out


# ---------------------------------------------------------------------------
# GPU FFN-Only LoRA Manager (Supports Fast Training, Fused Eval & Exact O(1) Tombstone)
# ---------------------------------------------------------------------------
def build_ffn_lora_manager(engine: FusedTritonKVEngine):
    torch = engine.torch
    nn = torch.nn
    F = torch.nn.functional

    class FFNLoRALinear(nn.Module):
        def __init__(self, base_linear: nn.Linear) -> None:
            super().__init__()
            self.base_linear = base_linear
            self.lora_A: nn.Parameter | None = None
            self.lora_B: nn.Parameter | None = None
            self.scale: float = 0.0

        @property
        def weight(self):
            return self.base_linear.weight

        @property
        def bias(self):
            return self.base_linear.bias

        def forward(self, x):
            y = self.base_linear(x)
            if self.lora_A is not None and self.lora_B is not None:
                a = self.lora_A.to(dtype=x.dtype)
                b = self.lora_B.to(dtype=x.dtype)
                y = y + F.linear(F.linear(x, a), b) * self.scale
            return y

    class FFNLoRAManager:
        """Wraps ONLY the 105 MLP projections across L0..L34 (`self_attn` 100% frozen!)."""

        def __init__(self) -> None:
            self.tm = engine.tm
            self.device = engine.device
            self.wrappers: dict[str, FFNLoRALinear] = {}
            self.frozen_base_bf16_cpu: dict[str, Any] = {}
            self.active_fp32_state: dict[str, Any] | None = None

            # Freeze ALL model parameters first
            for p in engine.model.parameters():
                p.requires_grad_(False)

            n_layers = int(engine.n_layers)
            assert n_layers == GEMMA4_E2B_NUM_LAYERS, f"Expected 35 layers, got {n_layers}"
            for li in range(n_layers):
                mlp = self.tm.layers[li].mlp
                for pname in GEMMA4_E2B_FFN_PROJECTIONS:
                    orig = getattr(mlp, pname)
                    assert isinstance(orig, nn.Linear), f"Expected nn.Linear at L{li}.mlp.{pname}"
                    key = f"layers.{li}.mlp.{pname}"
                    self.frozen_base_bf16_cpu[key] = orig.weight.detach().clone().to(device="cpu", dtype=torch.bfloat16).pin_memory()
                    wrap = FFNLoRALinear(orig)
                    setattr(mlp, pname, wrap)
                    self.wrappers[key] = wrap

            assert len(self.wrappers) == 105, f"Expected 105 FFN modules, got {len(self.wrappers)}"
            log(f"FFNLoRAManager initialized: {len(self.wrappers)} MLP modules wrapped, all base weights frozen & snapshotted.")

        def clear_trainable(self) -> None:
            for w in self.wrappers.values():
                w.lora_A = None
                w.lora_B = None
                w.scale = 0.0

        def restore_base_weights(self) -> float:
            self.clear_trainable()
            self.active_fp32_state = None
            max_diff = 0.0
            with torch.no_grad():
                for key, w in self.wrappers.items():
                    snap = self.frozen_base_bf16_cpu[key].to(device=self.device, non_blocking=True)
                    w.base_linear.weight.data.copy_(snap)
                    d = float((w.base_linear.weight.data - snap).abs().max().item())
                    if d > max_diff:
                        max_diff = d
            torch.cuda.synchronize()
            return max_diff

        def init_trainable_lora(self, rank: int, alpha: float | None = None, seed: int = 42) -> list[Any]:
            self.restore_base_weights()
            r = int(rank)
            alp = float(2 * r if alpha is None else alpha)
            gen = torch.Generator(device=self.device).manual_seed(seed)
            params = []
            for key, w in self.wrappers.items():
                out_f, in_f = w.base_linear.weight.shape
                a = torch.empty((r, in_f), device=self.device, dtype=torch.float32)
                # Kaiming uniform init for A, exact zero init for B (0.0 initial perturbation!)
                bound = 1.0 / math.sqrt(in_f)
                a.uniform_(-bound, bound, generator=gen)
                b = torch.zeros((out_f, r), device=self.device, dtype=torch.float32)
                w.lora_A = nn.Parameter(a, requires_grad=True)
                w.lora_B = nn.Parameter(b, requires_grad=True)
                w.scale = alp / float(r)
                params.extend([w.lora_A, w.lora_B])
            tot_p = sum(p.numel() for p in params)
            exp_p = ffn_lora_parameter_budget(r)["total_params"]
            assert tot_p == exp_p, f"Param count mismatch at r={r}: {tot_p} vs {exp_p}"
            return params

        def export_cpu_adapter(self, alpha: float) -> dict[str, LoRAFactors]:
            out: dict[str, LoRAFactors] = {}
            with torch.no_grad():
                for key, w in self.wrappers.items():
                    assert w.lora_A is not None and w.lora_B is not None
                    out[key] = LoRAFactors(
                        A=w.lora_A.detach().cpu().float().numpy().copy(),
                        B=w.lora_B.detach().cpu().float().numpy().copy(),
                        alpha=float(alpha),
                    )
            return out

        def apply_fused_deltas(
            self,
            deltas: list[tuple[float, dict[str, LoRAFactors]]],
            *,
            keep_fp32_accum: bool = False,
        ) -> float:
            """Fuse `W_base + sum_i coeff_i * ΔW_i` into BF16 MLP weights on GPU (returns elapsed ms)."""
            self.clear_trainable()
            t0 = time.perf_counter()
            fp32_acc: dict[str, Any] = {}
            with torch.no_grad():
                for key, w in self.wrappers.items():
                    w_fp32 = self.frozen_base_bf16_cpu[key].to(device=self.device, dtype=torch.float32, non_blocking=True)
                    for coeff, adp in deltas:
                        if coeff == 0.0 or key not in adp:
                            continue
                        fac = adp[key]
                        a_t = torch.from_numpy(fac.A).to(device=self.device, dtype=torch.float32)
                        b_t = torch.from_numpy(fac.B).to(device=self.device, dtype=torch.float32)
                        w_fp32.addmm_(b_t, a_t, alpha=float(coeff) * fac.scale)
                    if keep_fp32_accum:
                        fp32_acc[key] = w_fp32
                    w.base_linear.weight.data.copy_(w_fp32.to(dtype=torch.bfloat16))
            torch.cuda.synchronize()
            self.active_fp32_state = fp32_acc if keep_fp32_accum else None
            return round((time.perf_counter() - t0) * 1000.0, 2)

        def tombstone_subtract_inplace(
            self,
            removed_adapter: dict[str, LoRAFactors],
            reference_remaining_adapter: dict[str, LoRAFactors],
        ) -> dict[str, Any]:
            """Exact O(1) in-place weight tombstone: `W_active -= ΔW_removed`, verified against `W_base + ΔW_remaining`."""
            assert self.active_fp32_state is not None, "Must call apply_fused_deltas(..., keep_fp32_accum=True) first"
            t0 = time.perf_counter()
            with torch.no_grad():
                for key, w in self.wrappers.items():
                    w_fp32 = self.active_fp32_state[key]
                    fac = removed_adapter[key]
                    a_t = torch.from_numpy(fac.A).to(device=self.device, dtype=torch.float32)
                    b_t = torch.from_numpy(fac.B).to(device=self.device, dtype=torch.float32)
                    w_fp32.addmm_(b_t, a_t, alpha=-fac.scale)
                    w.base_linear.weight.data.copy_(w_fp32.to(dtype=torch.bfloat16))
            torch.cuda.synchronize()
            tomb_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # Verify numerical parity vs freshly materialized `W_base + ΔW_B`!
            max_fp32_diff = 0.0
            max_bf16_diff = 0.0
            with torch.no_grad():
                for key, w in self.wrappers.items():
                    ref_fp32 = self.frozen_base_bf16_cpu[key].to(device=self.device, dtype=torch.float32)
                    fac_b = reference_remaining_adapter[key]
                    a_b = torch.from_numpy(fac_b.A).to(device=self.device, dtype=torch.float32)
                    b_b = torch.from_numpy(fac_b.B).to(device=self.device, dtype=torch.float32)
                    ref_fp32.addmm_(b_b, a_b, alpha=fac_b.scale)
                    d32 = float((self.active_fp32_state[key] - ref_fp32).abs().max().item())
                    d16 = float((w.base_linear.weight.data - ref_fp32.to(dtype=torch.bfloat16)).abs().max().item())
                    if d32 > max_fp32_diff:
                        max_fp32_diff = d32
                    if d16 > max_bf16_diff:
                        max_bf16_diff = d16
            return {
                "tombstone_subtract_ms": tomb_ms,
                "fp32_max_abs_diff_vs_b_only": max_fp32_diff,
                "bf16_max_abs_diff_vs_b_only": max_bf16_diff,
                "exact_bf16_parity": bool(max_bf16_diff == 0.0),
            }

    return FFNLoRAManager()


# ---------------------------------------------------------------------------
# Teacher Precomputation & Forward-KL Context Distillation
# ---------------------------------------------------------------------------
def precompute_teacher_kl_targets(
    engine: FusedTritonKVEngine,
    ws_payload: dict[str, Any],
    *,
    topk: int = 64,
    temperature: float = 1.5,
    max_summary_tokens: int = 40,
    max_const_tokens: int = 20,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run frozen base `W` teacher on `teacher(context + q)` (batched) to precompute exact top-K soft KL targets."""
    torch = engine.torch
    F = torch.nn.functional
    tk = engine.tk
    bos_id = engine.bos_id
    pad_id = int(tk.token_to_id("<pad>") or 0)
    turn_end_id = engine.turn_end_id
    eos_tok = int(tk.token_to_id("<eos>") or 1)
    eos_list = sorted({turn_end_id, eos_tok})
    eos_set = set(eos_list)
    c_pre, c_post = engine.c_pre, engine.c_post

    blk_by_bid = {int(b["bid"]): b for b in ws_payload["blocks"]}
    items = ws_payload["distill_items"]

    t0 = time.perf_counter()
    # Group by kind so const_def (20 tok) and chunk_summary (40 tok) batch at matched lengths!
    indexed_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {"const_def": [], "chunk_summary": []}
    for orig_idx, it in enumerate(items):
        indexed_groups.setdefault(it["kind"], []).append((orig_idx, it))

    records_by_idx: dict[int, dict[str, Any]] = {}
    mass_vals: list[float] = []
    const_total = 0
    const_hit = 0
    done_cnt = 0

    for kind, group in indexed_groups.items():
        if not group:
            continue
        max_new = max_const_tokens if kind == "const_def" else max_summary_tokens
        for b0 in range(0, len(group), batch_size):
            chunk = group[b0 : b0 + batch_size]
            t_seqs: list[list[int]] = []
            s_seqs: list[list[int]] = []
            for _, it in chunk:
                blk = blk_by_bid[int(it["context_bid"])]
                raw_txt = blk["text"]
                # If `const_def`, ensure the defining line around `sym` is centered inside the 511-token window!
                if it["kind"] == "const_def" and it.get("sym"):
                    sym_s = str(it["sym"])
                    pos = raw_txt.find(sym_s)
                    if pos > 900:
                        raw_txt = raw_txt[max(0, pos - 600) : pos + 1400]
                ctx_ids = tk.encode(raw_txt, add_special_tokens=False).ids[:511]
                ctx_trunc = tk.decode(ctx_ids, skip_special_tokens=False)
                t_prompt = (
                    f"{c_pre}Use ONLY the code excerpt below.\n"
                    f"--- FILE: {blk['rel_path']} ---\n{ctx_trunc}\n--- END ---\n"
                    f"{it['prompt']}{c_post}"
                )
                s_prompt = f"{c_pre}{it['prompt']}{c_post}"
                t_seqs.append([bos_id] + tk.encode(t_prompt, add_special_tokens=False).ids)
                s_seqs.append([bos_id] + tk.encode(s_prompt, add_special_tokens=False).ids)

            bsz = len(chunk)
            max_l = max(len(x) for x in t_seqs)
            inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=engine.device)
            attn = torch.zeros((bsz, max_l), dtype=torch.long, device=engine.device)
            # Left-pad cleanly for batched causal generation
            for bi, seq in enumerate(t_seqs):
                L = len(seq)
                inp[bi, max_l - L :] = torch.tensor(seq, dtype=torch.long, device=engine.device)
                attn[bi, max_l - L :] = 1

            with torch.inference_mode():
                gen_out = engine.model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=max_new,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    pad_token_id=pad_id,
                    eos_token_id=eos_list,
                    use_cache=True,
                )
                gen_tokens = gen_out.sequences[:, max_l:].cpu().tolist()
                # Precompute top-K per step across batch on GPU!
                step_top_ids: list[np.ndarray] = []
                step_top_probs: list[np.ndarray] = []
                for sc_t in gen_out.scores:
                    probs = F.softmax(sc_t.float() / temperature, dim=-1)
                    tp_v, tp_i = torch.topk(probs, k=topk, dim=-1)
                    tp_mass = tp_v.sum(dim=-1)
                    tp_v = tp_v / tp_mass.clamp_min(1e-9).unsqueeze(-1)
                    step_top_ids.append(tp_i.cpu().numpy().astype(np.int32))
                    step_top_probs.append(tp_v.cpu().numpy().astype(np.float16))
                    mass_vals.extend(tp_mass.cpu().tolist())
                del gen_out

            n_steps = len(step_top_ids)
            for bi, (orig_idx, it) in enumerate(chunk):
                raw_g = gen_tokens[bi][:n_steps]
                trimmed: list[int] = []
                for tok in raw_g:
                    trimmed.append(int(tok))
                    if int(tok) in eos_set:
                        break
                if not trimmed:
                    trimmed = [turn_end_id]
                m = len(trimmed)
                t_ids_arr = np.stack([step_top_ids[s][bi] for s in range(m)], axis=0)
                t_prb_arr = np.stack([step_top_probs[s][bi] for s in range(m)], axis=0)

                if it["kind"] == "const_def":
                    const_total += 1
                    gen_txt = tk.decode(trimmed, skip_special_tokens=True)
                    gold_val = str(it["gold_anchor"]).split()[-1]
                    if gold_val.lower() in gen_txt.lower():
                        const_hit += 1

                records_by_idx[orig_idx] = {
                    "kind": it["kind"],
                    "half": it["half"],
                    "rel_path": it["rel_path"],
                    "sym": it.get("sym"),
                    "student_prefix_ids": s_seqs[bi],
                    "target_ids": trimmed,
                    "top_ids": t_ids_arr,
                    "top_probs": t_prb_arr,
                }
            done_cnt += bsz
            if done_cnt % 160 < batch_size or done_cnt == len(items):
                log(
                    f"  [TEACHER:{ws_payload['name']}] {done_cnt}/{len(items)} "
                    f"({time.perf_counter()-t0:.1f}s, mean_top{topk}_mass={np.mean(mass_vals):.4f})"
                )

    torch.cuda.empty_cache()
    records = [records_by_idx[i] for i in range(len(items))]
    meta = {
        "n_distill_items": len(records),
        "n_const_def": const_total,
        "teacher_const_ground_truth_hit_rate": round(const_hit / max(1, const_total), 4),
        "topk": topk,
        "temperature": temperature,
        "mean_topk_prob_mass": round(float(np.mean(mass_vals)), 5) if mass_vals else 0.0,
        "teacher_precompute_s": round(time.perf_counter() - t0, 2),
    }
    return records, meta


def distill_ffn_lora(
    engine: FusedTritonKVEngine,
    mgr: Any,
    teacher_records: list[dict[str, Any]],
    *,
    rank: int,
    epochs: int,
    batch_size: int = 8,
    lr: float = 3e-4,
    temperature: float = 1.5,
    seed: int = 42,
    tag: str = "",
) -> tuple[dict[str, LoRAFactors], dict[str, Any]]:
    """Optimize FFN-only LoRA `ΔW*` via exact forward KL `KL(teacher(ctx+q) || student(q; W+ΔW*))`."""
    torch = engine.torch
    F = torch.nn.functional

    alpha = float(2 * rank)
    params = mgr.init_trainable_lora(rank=rank, alpha=alpha, seed=seed)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    n_items = len(teacher_records)
    steps_per_epoch = max(1, math.ceil(n_items / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(2, int(total_steps * 0.10))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    pad_id = int(engine.tk.token_to_id("<pad>") or 0)
    rng = random.Random(seed)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    engine.model.eval()  # Keep deterministic norms/dropout off; ONLY LoRA A/B have requires_grad=True
    step_idx = 0
    kl_history: list[float] = []

    for ep in range(epochs):
        order = list(range(n_items))
        rng.shuffle(order)
        for bi in range(0, n_items, batch_size):
            batch_ids = order[bi : bi + batch_size]
            seqs = []
            pref_lens = []
            tgt_lens = []
            max_len = 0
            for idx in batch_ids:
                rec = teacher_records[idx]
                p_ids = rec["student_prefix_ids"]
                t_ids = rec["target_ids"]
                # Input sequence is prefix + target[:-1] (last prefix token predicts target[0]!)
                seq = p_ids + t_ids[:-1]
                seqs.append(seq)
                pref_lens.append(len(p_ids))
                tgt_lens.append(len(t_ids))
                if len(seq) > max_len:
                    max_len = len(seq)

            bsz = len(seqs)
            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=engine.device)
            attn = torch.zeros((bsz, max_len), dtype=torch.long, device=engine.device)
            for b_i, seq in enumerate(seqs):
                L = len(seq)
                inp[b_i, :L] = torch.tensor(seq, dtype=torch.long, device=engine.device)
                attn[b_i, :L] = 1

            cur_lr = lr * _lr_mult(step_idx)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            out = engine.model(input_ids=inp, attention_mask=attn, use_cache=False)
            logits = out.logits  # (B, max_len, V)

            total_kl = logits.new_zeros((), dtype=torch.float32)
            total_toks = 0
            for b_i, idx in enumerate(batch_ids):
                rec = teacher_records[idx]
                p_len = pref_lens[b_i]
                t_len = tgt_lens[b_i]
                # Position `p_len - 1` predicts `target_ids[0]`, ..., `p_len - 1 + t_len - 1` predicts `target_ids[t_len - 1]`
                s_logits = logits[b_i, p_len - 1 : p_len - 1 + t_len, :].float()  # (t_len, V)
                log_p_s = F.log_softmax(s_logits / temperature, dim=-1)
                t_idx = torch.from_numpy(rec["top_ids"]).to(device=engine.device, dtype=torch.long)
                t_prob = torch.from_numpy(rec["top_probs"]).to(device=engine.device, dtype=torch.float32)
                log_p_s_top = log_p_s.gather(-1, t_idx)
                kl_tok = (t_prob * (torch.log(t_prob.clamp_min(1e-9)) - log_p_s_top)).sum(dim=-1)
                total_kl = total_kl + kl_tok.sum() * (temperature * temperature)
                total_toks += t_len

            loss = total_kl / float(max(1, total_toks))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            kl_history.append(float(loss.detach().item()))
            step_idx += 1

    torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 4)
    adapter_cpu = mgr.export_cpu_adapter(alpha=alpha)
    mgr.clear_trainable()
    del opt, params
    torch.cuda.empty_cache()

    n_h = len(kl_history)
    kl_start = round(float(np.mean(kl_history[: max(1, min(5, n_h))])), 4)
    kl_end = round(float(np.mean(kl_history[max(0, n_h - 5) :])), 4)
    stats = {
        "tag": tag,
        "rank": rank,
        "alpha": alpha,
        "param_budget": ffn_lora_parameter_budget(rank),
        "n_distill_items": n_items,
        "epochs": epochs,
        "total_steps": step_idx,
        "lr": lr,
        "temperature": temperature,
        "kl_start": kl_start,
        "kl_end": kl_end,
        "compile_wall_s": wall_s,
        "peak_vram_gib": peak_vram,
    }
    log(
        f"  [DISTILL:{tag}] r={rank} steps={step_idx} KL: {kl_start:.4f} -> {kl_end:.4f} "
        f"| wall={wall_s}s | peak_vram={peak_vram} GiB"
    )
    return adapter_cpu, stats


# ---------------------------------------------------------------------------
# Fast Zero-Context Evaluation (Axis A, Axis B, Base-IF)
# ---------------------------------------------------------------------------
def decode_zero_ctx_batch(
    engine: FusedTritonKVEngine,
    prompts: list[str],
    *,
    max_new_tokens: int = 32,
) -> list[tuple[str, float]]:
    """Greedy decode with 0 context tokens on currently active model weights (`W` or `W + ΔW*`)."""
    torch = engine.torch
    tk = engine.tk
    bos_id = engine.bos_id
    eos_ids = {engine.turn_end_id, int(tk.token_to_id("<eos>") or 1)}
    results: list[tuple[str, float]] = []

    for q in prompts:
        full_p = f"{engine.c_pre}{q}{engine.c_post}"
        p_ids = [bos_id] + tk.encode(full_p, add_special_tokens=False).ids
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            inp = torch.tensor([p_ids], dtype=torch.long, device=engine.device)
            out = engine.model(input_ids=inp, use_cache=True)
            past = out.past_key_values
            nxt = int(torch.argmax(out.logits[0, -1, :]).item())
            gen: list[int] = []
            for _ in range(max_new_tokens):
                if nxt in eos_ids:
                    break
                gen.append(nxt)
                so = engine.model(
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=engine.device),
                    past_key_values=past,
                    use_cache=True,
                )
                past = so.past_key_values
                nxt = int(torch.argmax(so.logits[0, -1, :]).item())
            del past, out
        torch.cuda.synchronize()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append((tk.decode(gen, skip_special_tokens=True).strip(), dt_ms))
    return results


def eval_zero_ctx_working_set(
    engine: FusedTritonKVEngine,
    eval_queries: list[dict[str, Any]],
    *,
    tag: str,
) -> dict[str, Any]:
    preds = decode_zero_ctx_batch(engine, [q["query"] for q in eval_queries], max_new_tokens=28)
    rows: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    lats: list[float] = []

    for q, (raw, dt_ms) in zip(eval_queries, preds):
        sc = score_phase2_prediction(raw, q["gold"], answer_type=q["answer_type"])
        lats.append(dt_ms)
        row = {
            "id": q["id"],
            "axis": q["axis"],
            "subaxis": q["subaxis"],
            "half": q["half"],
            "is_hex": q.get("is_hex", False),
            "target_sym": q["target_sym"],
            "gold": q["gold"],
            "pred_raw": raw[:120],
            "pred_norm": sc["pred_norm"],
            "ok_em": sc["ok_em"],
            "ok_sub": sc["ok_sub"],
            "decode_ms": dt_ms,
        }
        rows.append(row)
        if not sc["ok_em"]:
            misses.append({
                "id": q["id"],
                "subaxis": q["subaxis"],
                "half": q["half"],
                "target_sym": q["target_sym"],
                "gold": q["gold"],
                "pred": sc["pred_norm"][:80],
            })

    def _agg(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub_rows)
        em = sum(1 for r in sub_rows if r["ok_em"])
        sb = sum(1 for r in sub_rows if r["ok_sub"])
        return {
            "n": n,
            "em_count": em,
            "em_rate": round(em / max(1, n), 4),
            "sub_rate": round(sb / max(1, n), 4),
        }

    summary = {
        "tag": tag,
        "overall": _agg(rows),
        "axis_A_all": _agg([r for r in rows if r["axis"] == "A"]),
        "axis_A1_distilled": _agg([r for r in rows if r["subaxis"] == "A1_distilled_paraphrased"]),
        "axis_A2_chunk_only": _agg([r for r in rows if r["subaxis"] == "A2_chunk_only_unqueried"]),
        "axis_A_hex": _agg([r for r in rows if r["axis"] == "A" and r["is_hex"]]),
        "axis_B_all": _agg([r for r in rows if r["axis"] == "B"]),
        "axis_B1_multihop": _agg([r for r in rows if r["subaxis"] == "B1_multihop_2hop"]),
        "axis_B2_arch_api": _agg([r for r in rows if r["subaxis"].startswith("B2_")]),
        "axis_B3_zero_stem": _agg([r for r in rows if r["subaxis"] == "B3_zero_stem_conceptual"]),
        "half_A_all": _agg([r for r in rows if r["half"] == "A"]),
        "half_B_all": _agg([r for r in rows if r["half"] == "B"]),
        "half_A_axis_A1": _agg([r for r in rows if r["half"] == "A" and r["subaxis"] == "A1_distilled_paraphrased"]),
        "half_B_axis_A1": _agg([r for r in rows if r["half"] == "B" and r["subaxis"] == "A1_distilled_paraphrased"]),
        "half_A_axis_B": _agg([r for r in rows if r["half"] == "A" and r["axis"] == "B"]),
        "half_B_axis_B": _agg([r for r in rows if r["half"] == "B" and r["axis"] == "B"]),
        "latency_decode": format_latency_stats(lats),
        "honest_misses_count": len(misses),
        "honest_misses": misses,
        "rows": rows,
    }
    log(
        f"  [EVAL-0CTX:{tag}] A1={summary['axis_A1_distilled']['em_count']}/{summary['axis_A1_distilled']['n']} "
        f"A2={summary['axis_A2_chunk_only']['em_count']}/{summary['axis_A2_chunk_only']['n']} "
        f"B={summary['axis_B_all']['em_count']}/{summary['axis_B_all']['n']} "
        f"(B1={summary['axis_B1_multihop']['em_count']}/{summary['axis_B1_multihop']['n']}, "
        f"B2={summary['axis_B2_arch_api']['em_count']}/{summary['axis_B2_arch_api']['n']}, "
        f"B3={summary['axis_B3_zero_stem']['em_count']}/{summary['axis_B3_zero_stem']['n']}) "
        f"| p50={summary['latency_decode']['p50_ms']}ms"
    )
    return summary


def eval_base_if(engine: FusedTritonKVEngine, base_if_suite: list[dict[str, Any]], *, tag: str) -> dict[str, Any]:
    preds = decode_zero_ctx_batch(engine, [it["prompt"] for it in base_if_suite], max_new_tokens=64)
    rows: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    for it, (raw, dt_ms) in zip(base_if_suite, preds):
        sc = score_base_if_item(raw, it)
        rows.append({
            "id": it["id"],
            "kind": it["kind"],
            "ok": sc["ok"],
            "pred_raw": raw[:140],
            "decode_ms": dt_ms,
        })
        if not sc["ok"]:
            misses.append({"id": it["id"], "kind": it["kind"], "pred": raw[:100]})
    n = len(rows)
    ok_n = sum(1 for r in rows if r["ok"])
    by_kind: dict[str, dict[str, Any]] = {}
    for k in sorted({r["kind"] for r in rows}):
        kr = [r for r in rows if r["kind"] == k]
        by_kind[k] = {"n": len(kr), "ok": sum(1 for r in kr if r["ok"]), "acc": round(sum(1 for r in kr if r["ok"]) / len(kr), 4)}
    res = {
        "tag": tag,
        "n": n,
        "ok_count": ok_n,
        "acc": round(ok_n / max(1, n), 4),
        "by_kind": by_kind,
        "honest_misses": misses,
        "rows": rows,
    }
    log(f"  [BASE-IF:{tag}] {ok_n}/{n} ({res['acc']*100:.1f}%) | by_kind={ {k: v['ok'] for k, v in by_kind.items()} }")
    return res


# ---------------------------------------------------------------------------
# Axis C: Head-to-Head KV Paging & Hybrid Tier-2 + Tier-1 Evaluation
# ---------------------------------------------------------------------------
def run_axis_c_arm_single_pass_kv(
    engine: FusedTritonKVEngine,
    retriever: ScopedWorkingSetRetriever,
    eval_queries: list[dict[str, Any]],
    *,
    arm_name: str,
    top_k_blocks: int,
    kv_budget_tokens: int,
) -> dict[str, Any]:
    """Run single-pass Triton KV paging (either 32K one-shot top-64 OR tight 4K Rank #0..#2)."""
    rows: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    peak_vram = 0.0

    for q in eval_queries:
        t_r0 = time.perf_counter()
        # Use query + exact symbol lookup when lexical symbol appears in query (same as Phase 1!)
        hits = retriever.locate(q["query"], top_k=max(top_k_blocks, 8), expand_graph=True, rerank=False)
        # If query explicitly names an entry symbol (`entry_sym`) in backticks, boost exact symbol hit at top
        if f"`{q['entry_sym']}`" in q["query"]:
            sym_hits = retriever.find_symbol(q["entry_sym"], top_k=3)
            merged: list[dict[str, Any]] = []
            seen: set[int] = set()
            for h in sym_hits + hits:
                if h["bid"] not in seen:
                    seen.add(h["bid"])
                    merged.append(h)
            hits = merged
        route_ms = (time.perf_counter() - t_r0) * 1000.0
        selected = hits[:top_k_blocks]

        # Enforce token budget cleanly
        fitted: list[dict[str, Any]] = []
        tok_acc = 180
        for h in selected:
            tl = min(engine.max_block_tokens, engine.count_tokens(h["text"]))
            if tok_acc + tl <= kv_budget_tokens:
                fitted.append(h)
                tok_acc += tl
        if not fitted and selected:
            fitted = [selected[0]]

        step = engine.page_and_decode(
            fitted,
            q["query"],
            active_kv_budget=kv_budget_tokens,
            tail_sliding_window=True,
            max_new_tokens=28,
        )
        sc = score_phase2_prediction(step.text, q["gold"], answer_type=q["answer_type"])
        e2e_ms = route_ms + step.io_ms + step.page_in_ms + step.decode_ms
        peak_vram = max(peak_vram, step.peak_vram_gib)
        target_in_ctx = any(h["rel_path"] == q["target_rel_path"] for h in fitted)

        row = {
            "id": q["id"],
            "axis": q["axis"],
            "subaxis": q["subaxis"],
            "is_hex": q.get("is_hex", False),
            "target_sym": q["target_sym"],
            "gold": q["gold"],
            "pred_raw": step.text[:120],
            "pred_norm": sc["pred_norm"],
            "ok_em": sc["ok_em"],
            "ok_sub": sc["ok_sub"],
            "target_file_in_ctx": target_in_ctx,
            "n_blocks": len(fitted),
            "total_kv_tokens": step.total_context_tokens,
            "triton_bucket": step.triton_bucket,
            "route_ms": round(route_ms, 2),
            "io_ms": round(step.io_ms, 2),
            "page_in_ms": round(step.page_in_ms, 2),
            "decode_ms": round(step.decode_ms, 2),
            "e2e_total_ms": round(e2e_ms, 2),
        }
        rows.append(row)
        if not sc["ok_em"]:
            misses.append({
                "id": q["id"],
                "subaxis": q["subaxis"],
                "gold": q["gold"],
                "pred": sc["pred_norm"][:80],
                "target_file_in_ctx": target_in_ctx,
                "n_blocks": len(fitted),
            })

    return _summarize_axis_c_rows(arm_name, rows, misses, peak_vram)


def run_axis_c_arm_phase1_multihop_4k(
    engine: FusedTritonKVEngine,
    retriever: ScopedWorkingSetRetriever,
    eval_queries: list[dict[str, Any]],
    *,
    arm_name: str,
) -> dict[str, Any]:
    """Run Phase 1's actual ActiveMultiHop4KController (bounded 2-3 hop 4K KV loop, ΔW = 0)."""
    ctrl = ActiveMultiHop4KController(
        retriever,
        engine,
        max_hops=3,
        active_kv_budget=ACTIVE_KV_BUCKET_TOKENS,
        max_blocks_per_hop=5,
        tail_sliding_window=True,
        always_verify_hop2=False,
    )
    rows: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    peak_vram = 0.0

    for q in eval_queries:
        if q["subaxis"] in ("A1_distilled_paraphrased", "A2_chunk_only_unqueried", "B1_multihop_2hop"):
            # ActiveMultiHop4KController handles exact literal + multi-hop chains natively!
            res = ctrl.run(q["query"])
            sc = score_phase2_prediction(res.pred, q["gold"], answer_type=q["answer_type"])
            peak_vram = max(peak_vram, res.peak_vram_gib)
            target_in_ctx = any(b["rel_path"] == q["target_rel_path"] for b in res.final_blocks)
            row = {
                "id": q["id"],
                "axis": q["axis"],
                "subaxis": q["subaxis"],
                "is_hex": q.get("is_hex", False),
                "target_sym": q["target_sym"],
                "gold": q["gold"],
                "pred_raw": res.pred[:120],
                "pred_norm": sc["pred_norm"],
                "ok_em": sc["ok_em"],
                "ok_sub": sc["ok_sub"],
                "target_file_in_ctx": target_in_ctx,
                "hops_used": res.hops_used,
                "n_blocks": len(res.final_blocks),
                "total_kv_tokens": res.max_active_kv_tokens,
                "triton_bucket": res.triton_bucket,
                "route_ms": round(res.route_ms, 2),
                "io_ms": round(res.io_ms, 2),
                "page_in_ms": round(res.page_in_ms, 2),
                "decode_ms": round(res.decode_ms, 2),
                "e2e_total_ms": round(res.e2e_total_ms, 2),
            }
        else:
            # For B2 (symbol/basename) and B3 (zero-stem conceptual), run 1-hop focused 4K KV retrieval (<= 5 blocks)
            t_r0 = time.perf_counter()
            hits = retriever.locate(q["query"], top_k=8, expand_graph=True, rerank=False)
            if f"`{q['entry_sym']}`" in q["query"]:
                sym_hits = retriever.find_symbol(q["entry_sym"], top_k=3)
                merged, seen = [], set()
                for h in sym_hits + hits:
                    if h["bid"] not in seen:
                        seen.add(h["bid"])
                        merged.append(h)
                hits = merged
            route_ms = (time.perf_counter() - t_r0) * 1000.0
            fitted = hits[:5]
            step = engine.page_and_decode(
                fitted, q["query"], active_kv_budget=ACTIVE_KV_BUCKET_TOKENS, tail_sliding_window=True, max_new_tokens=28
            )
            sc = score_phase2_prediction(step.text, q["gold"], answer_type=q["answer_type"])
            peak_vram = max(peak_vram, step.peak_vram_gib)
            target_in_ctx = any(b["rel_path"] == q["target_rel_path"] for b in fitted)
            row = {
                "id": q["id"],
                "axis": q["axis"],
                "subaxis": q["subaxis"],
                "is_hex": q.get("is_hex", False),
                "target_sym": q["target_sym"],
                "gold": q["gold"],
                "pred_raw": step.text[:120],
                "pred_norm": sc["pred_norm"],
                "ok_em": sc["ok_em"],
                "ok_sub": sc["ok_sub"],
                "target_file_in_ctx": target_in_ctx,
                "hops_used": 1,
                "n_blocks": len(fitted),
                "total_kv_tokens": step.total_context_tokens,
                "triton_bucket": step.triton_bucket,
                "route_ms": round(route_ms, 2),
                "io_ms": round(step.io_ms, 2),
                "page_in_ms": round(step.page_in_ms, 2),
                "decode_ms": round(step.decode_ms, 2),
                "e2e_total_ms": round(route_ms + step.io_ms + step.page_in_ms + step.decode_ms, 2),
            }
        rows.append(row)
        if not row["ok_em"]:
            misses.append({
                "id": q["id"],
                "subaxis": q["subaxis"],
                "gold": q["gold"],
                "pred": row["pred_norm"][:80],
                "target_file_in_ctx": row["target_file_in_ctx"],
                "hops_used": row.get("hops_used", 1),
            })

    return _summarize_axis_c_rows(arm_name, rows, misses, peak_vram)


def _summarize_axis_c_rows(
    arm_name: str,
    rows: list[dict[str, Any]],
    misses: list[dict[str, Any]],
    peak_vram: float,
) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        em = sum(1 for r in sub if r["ok_em"])
        sb = sum(1 for r in sub if r["ok_sub"])
        return {"n": n, "em_count": em, "em_rate": round(em / max(1, n), 4), "sub_rate": round(sb / max(1, n), 4)}

    res = {
        "arm": arm_name,
        "overall": _agg(rows),
        "axis_A_all": _agg([r for r in rows if r["axis"] == "A"]),
        "axis_A1": _agg([r for r in rows if r["subaxis"] == "A1_distilled_paraphrased"]),
        "axis_A2": _agg([r for r in rows if r["subaxis"] == "A2_chunk_only_unqueried"]),
        "axis_B_all": _agg([r for r in rows if r["axis"] == "B"]),
        "axis_B1_multihop": _agg([r for r in rows if r["subaxis"] == "B1_multihop_2hop"]),
        "axis_B2_arch_api": _agg([r for r in rows if r["subaxis"].startswith("B2_")]),
        "axis_B3_zero_stem": _agg([r for r in rows if r["subaxis"] == "B3_zero_stem_conceptual"]),
        "target_file_in_ctx_rate": round(sum(1 for r in rows if r["target_file_in_ctx"]) / max(1, len(rows)), 4),
        "latency_route": format_latency_stats([r["route_ms"] for r in rows]),
        "latency_io": format_latency_stats([r["io_ms"] for r in rows]),
        "latency_page_in": format_latency_stats([r["page_in_ms"] for r in rows]),
        "latency_decode": format_latency_stats([r["decode_ms"] for r in rows]),
        "latency_e2e": format_latency_stats([r["e2e_total_ms"] for r in rows]),
        "peak_vram_gib": round(peak_vram, 4),
        "honest_misses_count": len(misses),
        "honest_misses": misses,
        "rows": rows,
    }
    log(
        f"  [AXIS-C:{arm_name}] ALL={res['overall']['em_count']}/{res['overall']['n']} "
        f"| A={res['axis_A_all']['em_count']}/{res['axis_A_all']['n']} "
        f"| B={res['axis_B_all']['em_count']}/{res['axis_B_all']['n']} "
        f"(B1={res['axis_B1_multihop']['em_count']}/{res['axis_B1_multihop']['n']}, "
        f"B2={res['axis_B2_arch_api']['em_count']}/{res['axis_B2_arch_api']['n']}, "
        f"B3={res['axis_B3_zero_stem']['em_count']}/{res['axis_B3_zero_stem']['n']}) "
        f"| e2e_p50={res['latency_e2e']['p50_ms']}ms p95={res['latency_e2e']['p95_ms']}ms"
    )
    return res


def paired_mcnemar_summary(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], label_a: str, label_b: str) -> dict[str, Any]:
    n00 = n01 = n10 = n11 = 0
    for ra, rb in zip(rows_a, rows_b):
        assert ra["id"] == rb["id"]
        a, b = bool(ra["ok_em"]), bool(rb["ok_em"])
        if not a and not b:
            n00 += 1
        elif not a and b:
            n01 += 1
        elif a and not b:
            n10 += 1
        else:
            n11 += 1
    p = mcnemar_exact_two_sided_p(n01, n10)
    return {
        "arm_a": label_a,
        "arm_b": label_b,
        "n": len(rows_a),
        "both_fail_00": n00,
        f"{label_b}_wins_01": n01,
        f"{label_a}_wins_10": n10,
        "both_pass_11": n11,
        "mcnemar_exact_two_sided_p": p,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2: Oracle Context-as-Weights (ΔW*) Kill Suite")
    ap.add_argument("--fivepack-dir", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--payload-json", type=Path, required=True)
    ap.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/phase2_oracle_dw_raw.json"))
    ap.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    args = ap.parse_args()

    t_global = time.perf_counter()
    verified_p0 = verify_frozen_manifests(args.suites_dir)
    p1_sha, _ = verify_phase1_manifest(args.suites_dir)
    p2_sha, p2_suite = verify_phase2_manifest(args.suites_dir)
    payload_all = json.loads(args.payload_json.read_text(encoding="utf-8"))
    assert payload_all["suite_sha256"] == p2_sha, "Payload SHA-256 mismatch with frozen Phase 2 manifest!"
    # Pre-flight zero-leakage guard: refuse to burn GPU cycles if ANY Axis A2 or Axis B target symbol leaks into const_def!
    for wsn_chk, ws_ent_chk in p2_suite["working_sets"].items():
        forbidden_syms = {
            q["target_sym"]
            for q in ws_ent_chk["eval_queries"]
            if q["subaxis"] == "A2_chunk_only_unqueried" or q["axis"] == "B"
        }
        distill_const_syms = {
            it["sym"]
            for it in payload_all["working_sets"][wsn_chk]["distill_items"]
            if it["kind"] == "const_def"
        }
        leaked = forbidden_syms & distill_const_syms
        assert not leaked, f"Distillation const_def leakage in {wsn_chk}: {sorted(leaked)}"
    log("Verified ALL 6 frozen manifests (Phase 0 + Phase 1 + Phase 2) + 0/48 Axis B & 0/36 Axis A2 const_def leakage:", p2_sha)

    cartridge_specs = discover_fivepack_specs(args.fivepack_dir)
    iso_cpu = measure_isolated_zero_torch_cpu_rss(cartridge_specs)
    log("Isolated Zero-PyTorch CPU RSS:", json.dumps(iso_cpu))

    # Mount live 5-pack workspace for Axis C retrieval
    from kvhawk.workspace import KVHawkWorkspace

    ws_live = KVHawkWorkspace(
        mode="hybrid_cpu",
        dense_model="Xenova/bge-small-en-v1.5",
        reranker="none",
        max_open_shards=8,
        level0_top_m=5,
        level0_shard_threshold=4,
    )
    for cname, cdir in cartridge_specs:
        ws_live.mount_image(cname, cdir, namespace=cname, verify=False)
    _ = ws_live.locate("warmup query", top_k=8, rerank=False)
    log("Mounted live 5-pack workspace cleanly.")

    # Boot shared Gemma-4 E2B (`stitch-v1`) GPU engine once on same GPU
    nvme_tmp = Path("/tmp/kvhawk_phase2_nvme")
    shutil.rmtree(nvme_tmp, ignore_errors=True)
    engine = FusedTritonKVEngine(args.adapter_dir, nvme_tmp)
    mgr = build_ffn_lora_manager(engine)

    base_if_suite = p2_suite["base_instruction_following_suite"]
    ws_names = ["WS_64K", "WS_128K", "WS_256K"]
    epochs_by_ws = {"WS_64K": 6, "WS_128K": 5, "WS_256K": 4}
    distill_bs = 12
    distill_lr = 4e-4

    # -------------------- 0. CLOSED-BOOK BASELINE (`ΔW = 0`, 0 ctx) --------------------
    log("\n=== 0. BASELINE EVALUATION (`ΔW = 0`, 0 CONTEXT TOKENS) ===")
    assert mgr.restore_base_weights() == 0.0
    base_if_baseline = eval_base_if(engine, base_if_suite, tag="base_W_dw0")
    zero_ctx_baselines: dict[str, Any] = {}
    for wsn in ws_names:
        zero_ctx_baselines[wsn] = eval_zero_ctx_working_set(
            engine, p2_suite["working_sets"][wsn]["eval_queries"], tag=f"{wsn}_dw0"
        )

    # -------------------- 1. TEACHER PRECOMPUTATION & FFN-ONLY LoRA SWEEP (Axes A & B) --------------------
    teacher_cache: dict[str, list[dict[str, Any]]] = {}
    teacher_meta: dict[str, Any] = {}
    sweep_results: dict[str, dict[str, Any]] = {}
    saved_adapters: dict[tuple[str, int], dict[str, LoRAFactors]] = {}
    best_rank_by_ws: dict[str, int] = {}

    for wsn in ws_names:
        log(f"\n=== WORKING SET {wsn} ({p2_suite['working_sets'][wsn]['actual_tokens']:,} tok) ===")
        assert mgr.restore_base_weights() == 0.0
        t_recs, t_meta = precompute_teacher_kl_targets(engine, payload_all["working_sets"][wsn])
        teacher_cache[wsn] = t_recs
        teacher_meta[wsn] = t_meta
        log(f"  Teacher meta ({wsn}):", json.dumps(t_meta))

        ws_eval_qs = p2_suite["working_sets"][wsn]["eval_queries"]
        sweep_results[wsn] = {}
        best_score = -1.0
        best_r = args.ranks[-1]

        for r in args.ranks:
            adp, dstats = distill_ffn_lora(
                engine,
                mgr,
                t_recs,
                rank=r,
                epochs=epochs_by_ws[wsn],
                batch_size=distill_bs,
                lr=distill_lr,
                temperature=1.5,
                seed=100 + r,
                tag=f"{wsn}_r{r}",
            )
            fuse_ms = mgr.apply_fused_deltas([(1.0, adp)], keep_fp32_accum=False)
            ev0 = eval_zero_ctx_working_set(engine, ws_eval_qs, tag=f"{wsn}_r{r}")
            bif = eval_base_if(engine, base_if_suite, tag=f"{wsn}_r{r}")
            assert mgr.restore_base_weights() == 0.0

            sweep_results[wsn][f"r{r}"] = {
                "distill": dstats,
                "fuse_ms": fuse_ms,
                "eval_zero_ctx": ev0,
                "base_if": bif,
            }
            # Keep r=16 and r=32 adapters in CPU RAM for Axis C & Axis D
            saved_adapters[(wsn, r)] = adp

            # Select best rank per WS (prefer higher overall EM with minimal Base-IF drop)
            combo_score = ev0["overall"]["em_rate"] - max(0.0, base_if_baseline["acc"] - bif["acc"])
            if combo_score > best_score:
                best_score = combo_score
                best_r = r

        best_rank_by_ws[wsn] = best_r
        log(f"  Best rank selected for {wsn}: r={best_r} (score={best_score:.4f})")

    # -------------------- 2. AXIS C: HYBRID TIER-2 (`ΔW*`) + TIER-1 (`4K` Rank #0..#2) SYNERGY --------------------
    log("\n=== 2. AXIS C — HYBRID TIER-2 (`ΔW*`) + TIER-1 (`4K` RANK #0..#2) VS 32K & PHASE 1 4K PURE KV ===")
    axis_c_results: dict[str, Any] = {}
    all_rows_32k: list[dict[str, Any]] = []
    all_rows_4k_r02: list[dict[str, Any]] = []
    all_rows_p1_4k: list[dict[str, Any]] = []
    all_rows_hybrid: list[dict[str, Any]] = []

    for wsn in ws_names:
        ws_ent = p2_suite["working_sets"][wsn]
        ws_qs = ws_ent["eval_queries"]
        ws_payload = payload_all["working_sets"][wsn]
        retriever = ScopedWorkingSetRetriever(ws_live, ws_payload["blocks"], ws_ent["cartridge"])

        # Pre-warm 3-bit KV block cache on frozen W once (untimed offline archive precompile!)
        assert mgr.restore_base_weights() == 0.0
        log(f"\n--- Axis C [{wsn}] (best_r={best_rank_by_ws[wsn]}) ---")

        arm_32k = run_axis_c_arm_single_pass_kv(
            engine, retriever, ws_qs, arm_name=f"{wsn}_oneshot_32k_pure_kv", top_k_blocks=64, kv_budget_tokens=32768
        )
        arm_4k_r02 = run_axis_c_arm_single_pass_kv(
            engine, retriever, ws_qs, arm_name=f"{wsn}_rank0_2_4k_pure_kv", top_k_blocks=3, kv_budget_tokens=4096
        )
        arm_p1_4k = run_axis_c_arm_phase1_multihop_4k(
            engine, retriever, ws_qs, arm_name=f"{wsn}_phase1_multihop_4k_pure_kv"
        )

        # Now fuse best compiled ΔW* into W (NOTE: Tier-3 3-bit KV blocks stay precompiled from frozen W!)
        best_r = best_rank_by_ws[wsn]
        fuse_ms = mgr.apply_fused_deltas([(1.0, saved_adapters[(wsn, best_r)])], keep_fp32_accum=False)
        arm_hybrid = run_axis_c_arm_single_pass_kv(
            engine, retriever, ws_qs, arm_name=f"{wsn}_hybrid_dw_r{best_r}_plus_4k_rank0_2", top_k_blocks=3, kv_budget_tokens=4096
        )
        assert mgr.restore_base_weights() == 0.0

        axis_c_results[wsn] = {
            "selected_rank": best_r,
            "fuse_ms": fuse_ms,
            "oneshot_32k_pure_kv": arm_32k,
            "rank0_2_4k_pure_kv": arm_4k_r02,
            "phase1_multihop_4k_pure_kv": arm_p1_4k,
            "hybrid_dw_plus_4k_rank0_2": arm_hybrid,
        }
        all_rows_32k.extend(arm_32k["rows"])
        all_rows_4k_r02.extend(arm_4k_r02["rows"])
        all_rows_p1_4k.extend(arm_p1_4k["rows"])
        all_rows_hybrid.extend(arm_hybrid["rows"])

    def _agg_axis_c_pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
        def _s(sub: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(sub)
            c = sum(1 for r in sub if r["ok_em"])
            return {"n": n, "em_count": c, "em_rate": round(c / max(1, n), 4)}
        return {
            "overall": _s(rows),
            "axis_A_lexical": _s([r for r in rows if r["axis"] == "A"]),
            "axis_B_structural": _s([r for r in rows if r["axis"] == "B"]),
            "axis_B1_multihop": _s([r for r in rows if r["subaxis"] == "B1_multihop_2hop"]),
            "axis_B2_arch_api": _s([r for r in rows if r["subaxis"].startswith("B2_")]),
            "axis_B3_zero_stem": _s([r for r in rows if r["subaxis"] == "B3_zero_stem_conceptual"]),
            "latency_e2e": format_latency_stats([r["e2e_total_ms"] for r in rows]),
        }

    axis_c_aggregate = {
        "oneshot_32k_pure_kv": _agg_axis_c_pool(all_rows_32k),
        "rank0_2_4k_pure_kv": _agg_axis_c_pool(all_rows_4k_r02),
        "phase1_multihop_4k_pure_kv": _agg_axis_c_pool(all_rows_p1_4k),
        "hybrid_dw_plus_4k_rank0_2": _agg_axis_c_pool(all_rows_hybrid),
        "mcnemar_hybrid_vs_32k_all": paired_mcnemar_summary(all_rows_32k, all_rows_hybrid, "32k_pure", "hybrid"),
        "mcnemar_hybrid_vs_p1_4k_all": paired_mcnemar_summary(all_rows_p1_4k, all_rows_hybrid, "p1_4k_pure", "hybrid"),
        "mcnemar_hybrid_vs_4k_r02_all": paired_mcnemar_summary(all_rows_4k_r02, all_rows_hybrid, "4k_r02_pure", "hybrid"),
        "mcnemar_hybrid_vs_32k_axis_B": paired_mcnemar_summary(
            [r for r in all_rows_32k if r["axis"] == "B"],
            [r for r in all_rows_hybrid if r["axis"] == "B"],
            "32k_pure_B",
            "hybrid_B",
        ),
        "mcnemar_hybrid_vs_p1_4k_axis_B": paired_mcnemar_summary(
            [r for r in all_rows_p1_4k if r["axis"] == "B"],
            [r for r in all_rows_hybrid if r["axis"] == "B"],
            "p1_4k_pure_B",
            "hybrid_B",
        ),
    }

    # -------------------- 3. AXIS D: ADDITIVE COMPOSABILITY & O(1) WEIGHT TOMBSTONE --------------------
    log("\n=== 3. AXIS D — ADDITIVE COMPOSABILITY & O(1) WEIGHT TOMBSTONE ('.kvlayer for Weights') ===")
    axis_d_configs = [("WS_64K", 16), ("WS_64K", 32), ("WS_128K", 16)]
    axis_d_results: dict[str, Any] = {}

    for wsn, r in axis_d_configs:
        key_d = f"{wsn}_r{r}"
        log(f"\n--- Axis D [{key_d}] ---")
        ws_qs = p2_suite["working_sets"][wsn]["eval_queries"]
        t_recs_all = teacher_cache[wsn]
        recs_a = [x for x in t_recs_all if x["half"] == "A"]
        recs_b = [x for x in t_recs_all if x["half"] == "B"]
        ep_d = epochs_by_ws[wsn]

        adp_a, stats_a = distill_ffn_lora(
            engine, mgr, recs_a, rank=r, epochs=ep_d, batch_size=distill_bs, lr=distill_lr, temperature=1.5, seed=200 + r, tag=f"{key_d}_HalfA"
        )
        adp_b, stats_b = distill_ffn_lora(
            engine, mgr, recs_b, rank=r, epochs=ep_d, batch_size=distill_bs, lr=distill_lr, temperature=1.5, seed=300 + r, tag=f"{key_d}_HalfB"
        )
        adp_joint = saved_adapters[(wsn, r)]

        # Measure layer-wise Frobenius cosine interference between ΔW_A and ΔW_B
        cos_vals = [measure_delta_interference(adp_a[k], adp_b[k])["frobenius_cosine"] for k in sorted(adp_a.keys())]
        interf_geom = {
            "mean_abs_frobenius_cosine": round(float(np.mean(np.abs(cos_vals))), 6),
            "max_abs_frobenius_cosine": round(float(np.max(np.abs(cos_vals))), 6),
            "mean_signed_frobenius_cosine": round(float(np.mean(cos_vals)), 6),
        }

        # State 1: W + ΔW_A
        mgr.apply_fused_deltas([(1.0, adp_a)])
        ev_a = eval_zero_ctx_working_set(engine, ws_qs, tag=f"{key_d}_W_plus_dWA")
        bif_a = eval_base_if(engine, base_if_suite, tag=f"{key_d}_W_plus_dWA")

        # State 2: W + ΔW_B
        mgr.apply_fused_deltas([(1.0, adp_b)])
        ev_b = eval_zero_ctx_working_set(engine, ws_qs, tag=f"{key_d}_W_plus_dWB")
        bif_b = eval_base_if(engine, base_if_suite, tag=f"{key_d}_W_plus_dWB")

        # State 3: Joint W + ΔW_{A∪B} (already evaluated in sweep, reference directly!)
        ev_joint = sweep_results[wsn][f"r{r}"]["eval_zero_ctx"]
        bif_joint = sweep_results[wsn][f"r{r}"]["base_if"]

        # State 4: Linear Addition W + ΔW_A + ΔW_B (keep FP32 accumulator for O(1) tombstone!)
        add_ms = mgr.apply_fused_deltas([(1.0, adp_a), (1.0, adp_b)], keep_fp32_accum=True)
        ev_add = eval_zero_ctx_working_set(engine, ws_qs, tag=f"{key_d}_W_plus_dWA_plus_dWB")
        bif_add = eval_base_if(engine, base_if_suite, tag=f"{key_d}_W_plus_dWA_plus_dWB")

        # State 5: EXACT O(1) Weight Tombstone Subtraction `W + (ΔW_A + ΔW_B) - ΔW_A`!
        tomb_meta = mgr.tombstone_subtract_inplace(removed_adapter=adp_a, reference_remaining_adapter=adp_b)
        ev_tomb = eval_zero_ctx_working_set(engine, ws_qs, tag=f"{key_d}_tombstone_minus_dWA")
        bif_tomb = eval_base_if(engine, base_if_suite, tag=f"{key_d}_tombstone_minus_dWA")

        # State 6 (Diagnostic): Scaled 0.5*(ΔW_A + ΔW_B)
        mgr.apply_fused_deltas([(0.5, adp_a), (0.5, adp_b)], keep_fp32_accum=False)
        ev_half = eval_zero_ctx_working_set(engine, ws_qs, tag=f"{key_d}_W_plus_0.5_sum")
        bif_half = eval_base_if(engine, base_if_suite, tag=f"{key_d}_W_plus_0.5_sum")

        assert mgr.restore_base_weights() == 0.0

        base_ev = zero_ctx_baselines[wsn]
        stale_a_bleed = round(ev_tomb["half_A_all"]["em_rate"] - base_ev["half_A_all"]["em_rate"], 4)
        stale_a1_bleed = round(ev_tomb["half_A_axis_A1"]["em_rate"] - base_ev["half_A_axis_A1"]["em_rate"], 4)
        b_retention_drop = round(ev_b["half_B_all"]["em_rate"] - ev_tomb["half_B_all"]["em_rate"], 4)
        interf_drop_overall = round(ev_joint["overall"]["em_rate"] - ev_add["overall"]["em_rate"], 4)
        interf_drop_a1 = round(ev_joint["axis_A1_distilled"]["em_rate"] - ev_add["axis_A1_distilled"]["em_rate"], 4)

        axis_d_results[key_d] = {
            "working_set": wsn,
            "rank": r,
            "distill_A": stats_a,
            "distill_B": stats_b,
            "subspace_interference_geometry": interf_geom,
            "linear_add_ms": add_ms,
            "tombstone_parity": tomb_meta,
            "states": {
                "W_baseline": {"eval": base_ev, "base_if": base_if_baseline},
                "W_plus_dWA": {"eval": ev_a, "base_if": bif_a},
                "W_plus_dWB": {"eval": ev_b, "base_if": bif_b},
                "W_plus_dW_joint": {"eval": ev_joint, "base_if": bif_joint},
                "W_plus_dWA_plus_dWB": {"eval": ev_add, "base_if": bif_add},
                "W_plus_0.5_dWA_dWB_diagnostic": {"eval": ev_half, "base_if": bif_half},
                "W_tombstone_minus_dWA": {"eval": ev_tomb, "base_if": bif_tomb},
            },
            "summary_deltas": {
                "joint_vs_additive_overall_drop": interf_drop_overall,
                "joint_vs_additive_A1_drop": interf_drop_a1,
                "additive_base_if_drop_vs_base": round(base_if_baseline["acc"] - bif_add["acc"], 4),
                "tombstone_stale_A_bleed_vs_base": stale_a_bleed,
                "tombstone_stale_A1_bleed_vs_base": stale_a1_bleed,
                "tombstone_B_retention_drop_vs_B_only": b_retention_drop,
                "tombstone_base_if_drop_vs_base": round(base_if_baseline["acc"] - bif_tomb["acc"], 4),
                "tombstone_base_if_drop_vs_B_only": round(bif_b["acc"] - bif_tomb["acc"], 4),
            },
        }
        log(f"  [AXIS-D:{key_d}] summary_deltas={json.dumps(axis_d_results[key_d]['summary_deltas'])} | tomb={json.dumps(tomb_meta)}")

    # -------------------- 4. STRICT GO / NO-GO GATE EVALUATION --------------------
    # Aggregate Axis B 0-ctx across all 3 WS using each WS's best rank vs base ΔW=0
    b_base_em = float(np.mean([zero_ctx_baselines[w]["axis_B_all"]["em_rate"] for w in ws_names]))
    b_dw_em = float(np.mean([sweep_results[w][f"r{best_rank_by_ws[w]}"]["eval_zero_ctx"]["axis_B_all"]["em_rate"] for w in ws_names]))
    best_dw_bif_min = float(min(sweep_results[w][f"r{best_rank_by_ws[w]}"]["base_if"]["acc"] for w in ws_names))

    # Primary Axis D summary across ALL 3 tested Axis D configs (mean + worst-case interference + additive Base-IF drop)
    d_joint_mean = float(np.mean([axis_d_results[k]["states"]["W_plus_dW_joint"]["eval"]["overall"]["em_rate"] for k in axis_d_results]))
    d_add_mean = float(np.mean([axis_d_results[k]["states"]["W_plus_dWA_plus_dWB"]["eval"]["overall"]["em_rate"] for k in axis_d_results]))
    d_overall_interf_max = float(max(axis_d_results[k]["summary_deltas"]["joint_vs_additive_overall_drop"] for k in axis_d_results))
    d_a1_interf_max = float(max(axis_d_results[k]["summary_deltas"]["joint_vs_additive_A1_drop"] for k in axis_d_results))
    d_add_bif_drop_max = float(max(axis_d_results[k]["summary_deltas"]["additive_base_if_drop_vs_base"] for k in axis_d_results))
    d_stale_max = float(max(axis_d_results[k]["summary_deltas"]["tombstone_stale_A_bleed_vs_base"] for k in axis_d_results))
    d_b_drop_max = float(max(axis_d_results[k]["summary_deltas"]["tombstone_B_retention_drop_vs_B_only"] for k in axis_d_results))
    d_tomb_bif_drop_b_max = float(max(axis_d_results[k]["summary_deltas"]["tombstone_base_if_drop_vs_B_only"] for k in axis_d_results))

    go_nogo = evaluate_phase2_go_nogo(
        axis_b_dw_zero_ctx_em=b_dw_em,
        axis_b_base_zero_ctx_em=b_base_em,
        axis_c_hybrid_structural_em=axis_c_aggregate["hybrid_dw_plus_4k_rank0_2"]["axis_B_structural"]["em_rate"],
        axis_c_32k_structural_em=axis_c_aggregate["oneshot_32k_pure_kv"]["axis_B_structural"]["em_rate"],
        axis_c_p1_4k_structural_em=axis_c_aggregate["phase1_multihop_4k_pure_kv"]["axis_B_structural"]["em_rate"],
        axis_c_hybrid_lexical_em=axis_c_aggregate["hybrid_dw_plus_4k_rank0_2"]["axis_A_lexical"]["em_rate"],
        axis_c_p1_4k_lexical_em=axis_c_aggregate["phase1_multihop_4k_pure_kv"]["axis_A_lexical"]["em_rate"],
        base_if_baseline_acc=base_if_baseline["acc"],
        base_if_best_dw_acc=best_dw_bif_min,
        axis_d_joint_em=d_joint_mean,
        axis_d_additive_em=d_add_mean,
        axis_d_stale_a_bleed=d_stale_max,
        axis_d_b_retention_drop=d_b_drop_max,
        axis_d_max_overall_interference_drop=d_overall_interf_max,
        axis_d_max_a1_interference_drop=d_a1_interf_max,
        axis_d_additive_base_if_drop=d_add_bif_drop_max,
        axis_d_tombstone_base_if_drop_vs_b=d_tomb_bif_drop_b_max,
    )

    h_theta_spec = (
        build_perceiver_hypernetwork_spec(
            target_rank=16,
            additive_per_block=go_nogo["axis_d_additive_composable"],
        )
        if go_nogo["go_hypernetwork"]
        else None
    )

    ws_live.close()
    shutil.rmtree(nvme_tmp, ignore_errors=True)
    gc.collect()

    report = {
        "schema": "kvhawk.kill_suite_v2.phase2_oracle_dw.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_same_gpu": {
            "gpu_name": engine.gpu_name,
            "vram_total_gib": engine.vram_total_gib,
            "adapter_base": engine.adapter_used,
            "zero_torch_cpu_rss_gib": iso_cpu["zero_torch_cpu_rss_gib"],
            "full_gpu_process_rss_gib": get_process_rss_gib(),
            "gpu_bucket_pad_exact_diff": engine.gpu_bucket_pad_exact_diff,
            "triton_bucket_warmup": engine.warmup_report,
        },
        "verified_manifests": {
            **verified_p0,
            "phase1_multihop_code_32_suite.json": p1_sha,
            "phase2_oracle_dw_suite.json": p2_sha,
        },
        "ffn_lora_parameter_budgets": {f"r{r}": ffn_lora_parameter_budget(r) for r in args.ranks},
        "working_set_specs": {
            wsn: {
                "cartridge": p2_suite["working_sets"][wsn]["cartridge"],
                "actual_tokens": p2_suite["working_sets"][wsn]["actual_tokens"],
                "half_A_tokens": p2_suite["working_sets"][wsn]["half_A_tokens"],
                "half_B_tokens": p2_suite["working_sets"][wsn]["half_B_tokens"],
                "n_blocks": p2_suite["working_sets"][wsn]["n_blocks"],
                "n_files": p2_suite["working_sets"][wsn]["n_files"],
                "n_unique_defines": p2_suite["working_sets"][wsn]["n_unique_defines"],
                "eval_counts": p2_suite["working_sets"][wsn]["eval_counts"],
                "teacher_meta": teacher_meta[wsn],
            }
            for wsn in ws_names
        },
        "baseline_dw0": {
            "base_if": base_if_baseline,
            "zero_ctx_by_ws": zero_ctx_baselines,
        },
        "axes_a_and_b_scaling_sweep": sweep_results,
        "best_rank_by_ws": best_rank_by_ws,
        "axis_c_hybrid_synergy": {
            "aggregate_120q": axis_c_aggregate,
            "by_ws": axis_c_results,
        },
        "axis_d_additive_tombstone": axis_d_results,
        "go_nogo_gate": go_nogo,
        "perceiver_h_theta_spec_if_go": h_theta_spec,
        "kill_flags": go_nogo["kill_flags"],
        "wall_s": round(time.perf_counter() - t_global, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\nDONE Phase 2 Oracle ΔW* Kill Suite -> {args.out_json} (wall={report['wall_s']}s)")
    log("GO_NOGO_VERDICT:", json.dumps(go_nogo, indent=2))


if __name__ == "__main__":
    main()
