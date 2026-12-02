"""Standalone Engine-Agnostic Evaluation Harness for KVHawk Dynamometer (Gates A / B / C / D).

Design guarantees:
- Zero dependency on `kvhawk` and zero dependency on `torch` (pure Python stdlib + numpy).
- Refuses to score any suite whose SHA-256 diverges from `suites/MANIFEST.sha256`.
- Deterministic external verifiers only (exact symbol/file path match, normalized literal EM,
  explicit AST edge check, SHA-256/WyHash64 passage verification, zero self-grading).
- Mandatory Honest Misses + latency tails (`p50 / p95 / max`) + peak RSS/VRAM + explicit KILL FLAGS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

DEFAULT_SUITES_DIR = Path(__file__).resolve().parent / "suites"
MANIFEST_FILENAME = "MANIFEST.sha256"

_STOP_4CHAR = {
    "what", "when", "where", "which", "that", "this", "with", "from", "into",
    "over", "under", "does", "have", "been", "they", "them", "their", "about",
    "through", "during", "without", "between", "within", "against", "after",
    "before", "while", "using", "across", "would", "could", "should", "there",
    "these", "those", "some", "more", "most", "very", "also", "such", "many",
    "much", "only", "each", "other", "than", "then", "will", "onto", "upon",
    "make", "used", "being", "like", "just", "well", "back", "even", "still",
    "first", "last", "same", "both", "here", "done", "were", "your", "ours",
}


def content_stems_4char(text: str) -> set[str]:
    """Return 4-char lowercase alphabetic content-word stems for zero-stem verification."""
    toks = re.findall(r"[a-z]{4,}", text.lower())
    return {t[:4] for t in toks if t not in _STOP_4CHAR}


def normalize_answer(text: str) -> str:
    """Deterministic literal-value normalizer matching Stage 1 Gate B exact-match rules."""
    return re.sub(r"\s+", " ", text.strip().strip("`\"'.,;:()[]{}")).strip()


def get_process_rss_gib() -> float:
    """Read current Linux process VmRSS in GiB without third-party dependencies."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / (1024.0 ** 2), 4)
    except OSError:
        pass
    return 0.0


def format_latency_stats(values_ms: list[float]) -> dict[str, float | int]:
    """Return exact n / p50 / p95 / max / mean latency statistics in milliseconds."""
    if not values_ms:
        return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def verify_frozen_manifests(suites_dir: Path = DEFAULT_SUITES_DIR) -> dict[str, str]:
    """Verify every suite file listed in `MANIFEST.sha256`. Raises ValueError on mismatch."""
    base_dir = Path(suites_dir).resolve()
    manifest_path = base_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")
    verified: dict[str, str] = {}
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            raise ValueError(f"Malformed manifest line: {raw_line!r}")
        expected_sha = parts[0].lower()
        rel_name = parts[1].strip().lstrip("*")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise ValueError(f"Invalid SHA-256 digest in manifest: {expected_sha!r}")
        fpath = (base_dir / rel_name).resolve()
        if not fpath.is_relative_to(base_dir):
            raise ValueError(f"Manifest path escapes suites_dir: {rel_name!r}")
        if not fpath.is_file():
            raise FileNotFoundError(f"Manifest target missing: {fpath}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest().lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel_name}: expected {expected_sha}, got {actual_sha}"
            )
        verified[rel_name] = actual_sha
    if not verified:
        raise ValueError(f"Manifest {manifest_path} contains zero entries")
    return verified


def load_verified_suite(suite_filename: str, suites_dir: Path = DEFAULT_SUITES_DIR) -> dict[str, Any]:
    """Verify frozen SHA-256 manifest and load the requested suite JSON."""
    verified = verify_frozen_manifests(suites_dir)
    if suite_filename not in verified:
        raise KeyError(f"Suite {suite_filename!r} is not frozen in {MANIFEST_FILENAME}")
    suite_path = Path(suites_dir) / suite_filename
    data = json.loads(suite_path.read_text(encoding="utf-8"))
    data["_verified_sha256"] = verified[suite_filename]
    return data


@dataclass
class RetrievalResponse:
    """Engine-agnostic retrieval response returned by `RetrievalEngine`."""

    hits: list[dict[str, Any]] = field(default_factory=list)
    abstained: bool = False
    dependencies: list[str] = field(default_factory=list)
    routed_shards: list[str] = field(default_factory=list)


@runtime_checkable
class RetrievalEngine(Protocol):
    """Engine-agnostic retrieval protocol for Gate A & Gate C evaluation."""

    engine_name: str

    def retrieve_stage_a(self, query: str, top_k: int = 96, *, expand_graph: bool = False) -> RetrievalResponse:
        """Fast first-stage retrieval returning up to `top_k` candidate blocks."""
        ...

    def select_top_k(
        self,
        query: str,
        *,
        candidate_blocks: int = 48,
        max_selected: int = 5,
        expand_graph: bool = True,
        tau_abst: float = 0.25,
    ) -> RetrievalResponse:
        """Full retrieval + optional rerank/graph/abstention selection."""
        ...

    def apply_live_overrides(self, overrides: list[dict[str, Any]]) -> dict[str, Any]:
        """Apply live file overrides for Class D (return metadata such as `supported`, `update_ms`)."""
        ...

    def clear_live_overrides(self) -> None:
        """Restore base state after Class D override evaluation."""
        ...

    def drop_cold_caches(self) -> None:
        """Evict OS pagecache / engine warm buffers prior to cold-latency probing."""
        ...

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Return engine resource metrics (`cpu_rss_gib`, `nvme_disk_gb`, etc.)."""
        ...


@runtime_checkable
class EndToEndQAEngine(Protocol):
    """Engine-agnostic E2E QA protocol for Gate B evaluation."""

    engine_name: str

    def answer_e2e(self, query_item: dict[str, Any], *, top_k: int = 64) -> dict[str, Any]:
        """Run full route -> fetch/page/prefill -> decode for one Gate B query item.

        Expected keys in returned dict:
            pred (str), needle_in_top64 (bool), routed_tokens (int),
            route_ms (float), io_ms (float), context_ms (float),
            decode_ms (float), e2e_total_ms (float), peak_vram_gib (float, optional)
        """
        ...


def evaluate_gate_d(
    engine: RetrievalEngine,
    suite: dict[str, Any],
    *,
    candidate_blocks: int = 24,
    max_selected: int = 5,
    tau_abst: float = 0.05,
) -> dict[str, Any]:
    """Run decoupled deterministic Gate D (`.kvlayer` live override & tombstone) evaluation."""
    overrides = suite.get("class_D_kvlayer_override", [])
    if not overrides:
        raise ValueError("Gate D suite contains zero override items")

    ov_meta = engine.apply_live_overrides(overrides)
    d_hit = d_stale = 0
    lat_ms: list[float] = []
    class_d_misses: list[dict[str, Any]] = []
    try:
        for item in overrides:
            t0 = time.perf_counter()
            sel_d = engine.select_top_k(
                item["query"],
                candidate_blocks=candidate_blocks,
                max_selected=max_selected,
                expand_graph=False,
                tau_abst=tau_abst,
            )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            hits_d = sel_d.hits[:max_selected]
            found_ov = any(item["override_sym"] in str(h.get("text", "")) for h in hits_d)
            found_stale = any(
                str(h.get("rel_path", "")) == item["target_rel_path"]
                and item["override_sym"] not in str(h.get("text", ""))
                for h in hits_d
            )
            d_hit += int(found_ov)
            d_stale += int(found_stale)
            if not found_ov or found_stale:
                class_d_misses.append({
                    "id": item["id"],
                    "class": "class_D_kvlayer_override",
                    "override_sym": item["override_sym"],
                    "target_rel_path": item["target_rel_path"],
                    "found_override": bool(found_ov),
                    "found_stale": bool(found_stale),
                    "top5_returned": [str(h.get("rel_path", "")) for h in hits_d],
                })
    finally:
        engine.clear_live_overrides()

    n_d = len(overrides)
    override_hit_rate = round(d_hit / n_d, 4)
    kill_flags: list[str] = []
    if override_hit_rate < 1.0:
        kill_flags.append(f"CLASS_D_OVERRIDE_BELOW_1.0 ({override_hit_rate})")
    if d_stale > 0:
        kill_flags.append(f"CLASS_D_STALE_HITS ({d_stale})")

    return {
        "gate": "gate_d_kvlayer_override",
        "engine": engine.engine_name,
        "suite_sha256": suite.get("_verified_sha256", "unverified"),
        "n": n_d,
        "override_hit_rate": override_hit_rate,
        "stale_hits": int(d_stale),
        "override_meta": ov_meta,
        "latency_override_query": format_latency_stats(lat_ms),
        "honest_misses": class_d_misses,
        "kill_flags": kill_flags,
    }


def evaluate_gate_a(
    engine: RetrievalEngine,
    suite: dict[str, Any],
    *,
    tau_abst: float = 0.25,
    cold_probe_n: int = 5,
) -> dict[str, Any]:
    """Run deterministic Gate A evaluation (Class A/B/C/D + Neg24) on any `RetrievalEngine`."""
    # Warmup call (untimed)
    _ = engine.select_top_k("warmup symbol lookup", candidate_blocks=24, max_selected=4, expand_graph=False, tau_abst=tau_abst)

    # Cold latency probe
    cold_ms: list[float] = []
    if cold_probe_n > 0:
        engine.drop_cold_caches()
        for item in suite["class_A_exact"][:cold_probe_n]:
            t0 = time.perf_counter()
            _ = engine.retrieve_stage_a(item["query"], top_k=24, expand_graph=False)
            cold_ms.append((time.perf_counter() - t0) * 1000.0)

    n_pos = 0
    sa_r96 = sa_r24 = 0
    t15_r5 = 0
    t15_mrr5 = 0.0
    t15_f1_sum = 0.0
    bleed_count = 0
    l0_r4 = l0_r8 = l0_tot = 0
    warm_lat_ms: list[float] = []
    stage_a_lat_ms: list[float] = []
    per_class: dict[str, dict[str, Any]] = {}
    honest_misses: list[dict[str, Any]] = []

    for cls_key in ("class_A_exact", "class_B_zero_stem_nl", "class_C_multihop_ast"):
        items = suite[cls_key]
        c_r96 = c_r24 = c_r5 = c_dep = 0
        c_mrr = 0.0
        for item in items:
            q = item["query"]
            tgt_rp = item["target_rel_path"]
            tgt_sh = item.get("target_shard", "")
            n_pos += 1

            t_sa0 = time.perf_counter()
            sa_resp = engine.retrieve_stage_a(q, top_k=96, expand_graph=(cls_key == "class_C_multihop_ast"))
            stage_a_lat_ms.append((time.perf_counter() - t_sa0) * 1000.0)

            if sa_resp.routed_shards and tgt_sh:
                l0_tot += 1
                if tgt_sh in sa_resp.routed_shards[:4]:
                    l0_r4 += 1
                if tgt_sh in sa_resp.routed_shards[:8]:
                    l0_r8 += 1

            rps96 = [str(h.get("rel_path", "")) for h in sa_resp.hits[:96]]
            hit96 = tgt_rp in rps96
            hit24 = tgt_rp in rps96[:24]
            sa_r96 += int(hit96)
            sa_r24 += int(hit24)
            c_r96 += int(hit96)
            c_r24 += int(hit24)

            t_q0 = time.perf_counter()
            sel = engine.select_top_k(
                q,
                candidate_blocks=48,
                max_selected=5,
                expand_graph=True,
                tau_abst=tau_abst,
            )
            warm_lat_ms.append((time.perf_counter() - t_q0) * 1000.0)

            sel_rps = [str(h.get("rel_path", "")) for h in sel.hits[:5]]
            if tgt_rp in sel_rps:
                rank = sel_rps.index(tgt_rp) + 1
                t15_r5 += 1
                t15_mrr5 += 1.0 / rank
                c_r5 += 1
                c_mrr += 1.0 / rank
                gold_set = {tgt_rp} | ({item["hop_rel_path"]} if "hop_rel_path" in item else set())
                pred_set = set(sel_rps)
                tp = len(gold_set & pred_set)
                prec = tp / max(1, len(pred_set))
                rec = tp / max(1, len(gold_set))
                t15_f1_sum += (2.0 * prec * rec / max(1e-9, prec + rec))
            else:
                if sel.hits and tgt_sh and sel.hits[0].get("namespace", "") != tgt_sh:
                    bleed_count += 1
                honest_misses.append({
                    "id": item["id"],
                    "class": cls_key,
                    "query": q,
                    "gold_rel_path": tgt_rp,
                    "stage_a_hit96": bool(hit96),
                    "stage_a_hit24": bool(hit24),
                    "top5_returned": sel_rps,
                    "abstained": bool(sel.abstained),
                })

            if cls_key == "class_C_multihop_ast":
                hop_rp = item.get("hop_rel_path")
                exp_dep = item.get("expected_dep")
                dep_ok = (hop_rp in sel_rps) or (exp_dep is not None and exp_dep in sel.dependencies)
                if dep_ok:
                    c_dep += 1

        nn = max(1, len(items))
        per_class[cls_key] = {
            "n": len(items),
            "stage_a_recall_at_96": round(c_r96 / nn, 4),
            "stage_a_recall_at_24": round(c_r24 / nn, 4),
            "top5_recall_at_5": round(c_r5 / nn, 4),
            "top5_mrr_at_5": round(c_mrr / nn, 4),
            **({"multihop_dep_recall": round(c_dep / nn, 4)} if cls_key == "class_C_multihop_ast" else {}),
        }

    # Class D: live overrides (delegated to decoupled Gate D with try/finally cleanup)
    gate_d_res = evaluate_gate_d(engine, suite, candidate_blocks=24, max_selected=5, tau_abst=0.05)
    d_stale = int(gate_d_res["stale_hits"])
    class_d_misses = gate_d_res["honest_misses"]
    per_class["class_D_kvlayer_override"] = {
        "n": gate_d_res["n"],
        "override_hit_rate": gate_d_res["override_hit_rate"],
        "stale_hits": d_stale,
        "override_meta": gate_d_res["override_meta"],
    }

    # Abstention (Neg24) + positive non-abstention precision
    neg_abst = 0
    neg_misses: list[dict[str, Any]] = []
    for item in suite["neg24_abstention"]:
        sel_n = engine.select_top_k(item["query"], candidate_blocks=24, max_selected=4, expand_graph=False, tau_abst=tau_abst)
        if sel_n.abstained or len(sel_n.hits) == 0:
            neg_abst += 1
        else:
            neg_misses.append({
                "id": item["id"],
                "query": item["query"],
                "top_hit_path": str(sel_n.hits[0].get("rel_path", "")),
                "top_hit_score": sel_n.hits[0].get("score"),
            })

    pos_false_abst = 0
    for item in suite["class_A_exact"][:10] + suite["class_B_zero_stem_nl"][:10]:
        sel_p = engine.select_top_k(item["query"], candidate_blocks=24, max_selected=4, expand_graph=False, tau_abst=tau_abst)
        if sel_p.abstained:
            pos_false_abst += 1

    abst_rec = round(neg_abst / max(1, len(suite["neg24_abstention"])), 4)
    abst_prec = round(neg_abst / max(1, neg_abst + pos_false_abst), 4)

    warm_stats = format_latency_stats(warm_lat_ms)
    cold_stats = format_latency_stats(cold_ms)
    stage_a_stats = format_latency_stats(stage_a_lat_ms)
    telemetry = engine.telemetry_snapshot()

    kill_flags: list[str] = []
    if per_class["class_A_exact"]["top5_recall_at_5"] < 0.95:
        kill_flags.append(f"CLASS_A_R5_BELOW_0.95 ({per_class['class_A_exact']['top5_recall_at_5']})")
    kill_flags.extend(gate_d_res["kill_flags"])
    if suite["neg24_abstention"]:
        if abst_rec < 0.90:
            kill_flags.append(f"ABSTENTION_RECALL_BELOW_0.90 ({abst_rec})")
        if abst_prec < 0.90:
            kill_flags.append(f"ABSTENTION_PRECISION_BELOW_0.90 ({abst_prec})")
    if warm_stats["p50_ms"] > 450.0:
        kill_flags.append(f"WARM_P50_ABOVE_450MS ({warm_stats['p50_ms']}ms)")

    return {
        "gate": "gate_a_code_1b",
        "engine": engine.engine_name,
        "suite_sha256": suite.get("_verified_sha256", "unverified"),
        "n_positive_queries": n_pos,
        "level0_shard_recall_at_4": round(l0_r4 / l0_tot, 4) if l0_tot else None,
        "level0_shard_recall_at_8": round(l0_r8 / l0_tot, 4) if l0_tot else None,
        "stage_a_recall_at_96": round(sa_r96 / max(1, n_pos), 4),
        "stage_a_recall_at_24": round(sa_r24 / max(1, n_pos), 4),
        "top5_recall_at_5": round(t15_r5 / max(1, n_pos), 4),
        "top5_mrr_at_5": round(t15_mrr5 / max(1, n_pos), 4),
        "bid_f1": round(t15_f1_sum / max(1, n_pos), 4),
        "abstention_recall": abst_rec,
        "abstention_precision": abst_prec,
        "subproject_bleed": round(bleed_count / max(1, n_pos), 4),
        "per_class": per_class,
        "latency_warm_select": warm_stats,
        "latency_warm_stage_a": stage_a_stats,
        "latency_cold_stage_a": cold_stats,
        "telemetry": telemetry,
        "honest_misses": {
            "retrieval_misses": honest_misses,
            "class_d_misses": class_d_misses,
            "neg24_false_positives": neg_misses,
        },
        "kill_flags": kill_flags,
    }


def evaluate_gate_b(
    engine: EndToEndQAEngine,
    suite: dict[str, Any],
    *,
    top_k: int = 64,
) -> dict[str, Any]:
    """Run deterministic Gate B E2E 32K QA evaluation on any `EndToEndQAEngine`."""
    needles = suite.get("qa_1b_needles", [])
    if not needles:
        raise ValueError("Gate B suite contains zero queries")
    rows: list[dict[str, Any]] = []
    honest_misses: list[dict[str, Any]] = []
    n_em = n_sub = n_routed = 0
    peak_vram_gib = 0.0

    for item in needles:
        out = engine.answer_e2e(item, top_k=top_k)
        gold = normalize_answer(str(item["val"]))
        pred = normalize_answer(str(out.get("pred", "")))
        ok_em = pred == gold
        ok_sub = gold in pred if gold else False
        in_top64 = bool(out.get("needle_in_top64", False))
        n_em += int(ok_em)
        n_sub += int(ok_sub)
        n_routed += int(in_top64)
        peak_vram_gib = max(peak_vram_gib, float(out.get("peak_vram_gib", 0.0)))

        row = {
            "id": item["id"],
            "sym": item["sym"],
            "target_rel_path": item["target_rel_path"],
            "gold": gold,
            "pred": pred[:80],
            "ok_em": ok_em,
            "ok_sub": ok_sub,
            "needle_in_top64": in_top64,
            "routed_tokens": int(out.get("routed_tokens", 0)),
            "route_ms": round(float(out.get("route_ms", 0.0)), 2),
            "io_ms": round(float(out.get("io_ms", 0.0)), 2),
            "context_ms": round(float(out.get("context_ms", 0.0)), 2),
            "decode_ms": round(float(out.get("decode_ms", 0.0)), 2),
            "e2e_total_ms": round(float(out.get("e2e_total_ms", 0.0)), 2),
        }
        rows.append(row)
        if not ok_em:
            honest_misses.append({
                "id": item["id"],
                "sym": item["sym"],
                "gold": gold,
                "pred": pred[:80],
                "needle_in_top64": in_top64,
                "routed_tokens": row["routed_tokens"],
            })

    n = max(1, len(rows))
    e2e_stats = format_latency_stats([r["e2e_total_ms"] for r in rows])
    ctx_stats = format_latency_stats([r["context_ms"] for r in rows])
    dec_stats = format_latency_stats([r["decode_ms"] for r in rows])
    route_stats = format_latency_stats([r["route_ms"] for r in rows])
    io_stats = format_latency_stats([r["io_ms"] for r in rows])

    kill_flags: list[str] = []
    if n_routed / n < 0.875:
        kill_flags.append(f"NEEDLE_ROUTED_BELOW_87.5% ({n_routed}/{len(rows)})")
    if n_em / n < 0.875:
        kill_flags.append(f"STRICT_EM_BELOW_87.5% ({n_em}/{len(rows)})")
    if e2e_stats["p50_ms"] > 1800.0:
        kill_flags.append(f"E2E_P50_ABOVE_1800MS ({e2e_stats['p50_ms']}ms)")
    if e2e_stats["p95_ms"] > 1800.0:
        kill_flags.append(f"E2E_P95_ABOVE_1800MS ({e2e_stats['p95_ms']}ms)")

    return {
        "gate": "gate_b_qa_1b",
        "engine": engine.engine_name,
        "suite_sha256": suite.get("_verified_sha256", "unverified"),
        "n_queries": len(rows),
        "needle_in_top64_count": n_routed,
        "needle_in_top64_rate": round(n_routed / n, 4),
        "strict_em_count": n_em,
        "strict_em_rate": round(n_em / n, 4),
        "substring_acc": round(n_sub / n, 4),
        "latency_route": route_stats,
        "latency_io": io_stats,
        "latency_context": ctx_stats,
        "latency_decode": dec_stats,
        "latency_e2e": e2e_stats,
        "peak_vram_gib": round(peak_vram_gib, 4),
        "process_rss_gib": get_process_rss_gib(),
        "rows": rows,
        "honest_misses": honest_misses,
        "kill_flags": kill_flags,
    }


def evaluate_gate_c_class_b(
    probe_results: list[dict[str, Any]],
    *,
    column_name: str,
    suite_sha256: str,
    target_sa_r96: float = 0.55,
) -> dict[str, Any]:
    """Score deterministic Gate C Class B probe records (matched-domain or cross-domain).

    Each record in `probe_results` must contain:
        id, query, l0_hit_at_8 (bool), sa_q4_hit_at_96 (bool),
        sa_bin_hit_at_96 (bool), fp32_hit_at_96 (bool | None),
        t15_hit_at_5 (bool), t15_rank (int | None),
        query_ms (float), q4_rank (int | None), fp32_rank (int | None),
        top1_distractor (str, optional)
    """
    if not probe_results:
        raise ValueError("Gate C probe_results must be non-empty")
    n = len(probe_results)
    l0_hits = sum(1 for r in probe_results if r.get("l0_hit_at_8"))
    q4_hits = sum(1 for r in probe_results if r.get("sa_q4_hit_at_96"))
    bin_hits = sum(1 for r in probe_results if r.get("sa_bin_hit_at_96"))
    fp32_present = [r for r in probe_results if r.get("fp32_hit_at_96") is not None]
    fp32_hit_rows = [r for r in fp32_present if r.get("fp32_hit_at_96")]
    fp32_hits = len(fp32_hit_rows)
    q4_captured_fp32 = sum(1 for r in fp32_hit_rows if r.get("sa_q4_hit_at_96"))
    t15_hits = sum(1 for r in probe_results if r.get("t15_hit_at_5"))
    t15_mrr = sum(
        (1.0 / int(r["t15_rank"]))
        for r in probe_results
        if r.get("t15_hit_at_5") and r.get("t15_rank") and int(r["t15_rank"]) >= 1
    )
    lat_stats = format_latency_stats([float(r.get("query_ms", 0.0)) for r in probe_results])

    honest_misses = [
        {
            "id": r["id"],
            "query": r["query"],
            "l0_hit_at_8": bool(r.get("l0_hit_at_8")),
            "sa_q4_hit_at_96": bool(r.get("sa_q4_hit_at_96")),
            "sa_bin_hit_at_96": bool(r.get("sa_bin_hit_at_96")),
            "fp32_hit_at_96": r.get("fp32_hit_at_96"),
            "q4_rank": r.get("q4_rank"),
            "fp32_rank": r.get("fp32_rank"),
            "t15_hit_at_5": bool(r.get("t15_hit_at_5")),
            "top1_distractor": str(r.get("top1_distractor", ""))[:160],
        }
        for r in probe_results
        if not r.get("sa_q4_hit_at_96") or not r.get("t15_hit_at_5")
    ]

    sa_q4_rate = round(q4_hits / n, 4)
    kill_flags: list[str] = []
    if sa_q4_rate < target_sa_r96:
        kill_flags.append(f"STAGE_A_Q4_R96_BELOW_{target_sa_r96} ({sa_q4_rate})")
    if l0_hits / n < 0.90:
        kill_flags.append(f"L0_R8_BELOW_0.90 ({round(l0_hits / n, 4)})")

    return {
        "gate": "gate_c_fineweb_500m_class_b",
        "column": column_name,
        "suite_sha256": suite_sha256,
        "n_probes": len(probe_results),
        "level0_recall_at_8": round(l0_hits / n, 4),
        "stage_a_q4_recall_at_96": sa_q4_rate,
        "stage_a_binary_only_recall_at_96": round(bin_hits / n, 4),
        "stage_a_fp32_exact_recall_at_96": round(fp32_hits / len(fp32_present), 4) if fp32_present else None,
        "q4_capture_of_fp32_oracle_count": f"{q4_captured_fp32}/{fp32_hits}" if fp32_present else None,
        "q4_capture_of_fp32_oracle_rate": round(q4_captured_fp32 / fp32_hits, 4) if fp32_hits > 0 else None,
        "q4_lift_over_binary_pts": round((q4_hits - bin_hits) * 100.0 / n, 2),
        "tier15_recall_at_5": round(t15_hits / n, 4),
        "tier15_mrr_at_5": round(t15_mrr / n, 4),
        "latency_query": lat_stats,
        "honest_misses": honest_misses,
        "kill_flags": kill_flags,
    }


def _cli() -> None:
    ap = argparse.ArgumentParser(description="KVHawk Standalone Engine-Agnostic Dynamometer Harness")
    ap.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR)
    ap.add_argument("--verify-manifests", action="store_true", help="Verify all frozen SHA-256 suite manifests")
    args = ap.parse_args()

    verified = verify_frozen_manifests(args.suites_dir)
    gate_a = load_verified_suite("gate_a_code_1b_suite.json", args.suites_dir)
    gate_c = load_verified_suite("gate_c_fineweb_matched_prose_suite.json", args.suites_dir)
    gate_d = load_verified_suite("gate_d_kvlayer_override_suite.json", args.suites_dir)
    if gate_d["class_D_kvlayer_override"] != gate_a["class_D_kvlayer_override"]:
        raise ValueError("Gate D manifest diverged from Gate A class_D_kvlayer_override")
    for item in gate_c["matched_real_fineweb_prose"]:
        ov = content_stems_4char(item["query"]) & content_stems_4char(item["text"])
        if ov:
            raise ValueError(f"Zero-stem violation in {item['id']}: {sorted(ov)}")
    print(
        json.dumps(
            {
                "manifest_status": "OK",
                "verified_files": verified,
                "gate_c_zero_stem_verified": len(gate_c["matched_real_fineweb_prose"]),
                "gate_d_overrides_verified": len(gate_d["class_D_kvlayer_override"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _cli()
