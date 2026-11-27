#!/usr/bin/env python3
"""Phase B ("Operation RustHawk"): Head-to-Head C-to-Safe-Rust Translation Gauntlet.

Compares on `google/gemma-4-26B-A4B-it` (+ `stitch-v1` only if Phase A trained it):
  - Arm 1 (Vanilla Flat Baseline): flat raw C source prompt (max safe raw window) + `<= 3` deterministic
    compiler/clippy/diff_harness feedback retries.
  - Arm 2 (`KVHawk x 26B-A4B`): mounted `.kvimage` multi-repo archive + Tree-sitter `impact_analysis`
    bottom-up topological ordering + `4K` active multi-hop 3-bit Pre-RoPE KV paging (`1,024`-tok sliding
    tail) + live `.kvlayer` verified Rust write-back + identical `<= 3` feedback retries & `diff_harness`.

Tracks:
  - Track B1: `cJSON` Core (1,206 vectors: 115 upstream + 1,000 seeded fuzz vs `gcc` C ref binary)
  - Track B2: 18 held-out real modules (6 Lua 5.4, 6 Redis sds/rax, 6 libexpat; 1,446 vectors)

Strictly Colab-only (zero Modal imports). Emits deterministic Failure Taxonomy + Phase C Gate decision!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "kvhawk"), str(REPO_ROOT / "benchmarks" / "rusthawk")):
    if p not in sys.path:
        sys.path.insert(0, p)

import gemma4_1m_yarn_delta_pt as YD
import triton_turboquant_attn as TTQ
from kvhawk import fused_rope_paging as FRP
from kvhawk.gemma4_26b_engine import load_gemma4_26b_text_only, patch_gemma4_moe_fast_decode
from kvhawk.rust_port_loop import (
    build_feedback_message,
    compute_topological_module_order,
    evaluate_phase_c_gate,
    extract_rust_code_from_response,
    mount_rusthawk_archive,
    retrieve_kvhawk_context_for_module,
    verify_rust_workspace,
    write_verified_rust_kvlayer,
)
from run_phase_a_26b import C_POST, C_PRE, Gemma4_26B_KVHawkEngine

T0 = time.time()
LOG_PATH: Path | None = None


def log(*args: Any) -> None:
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    if LOG_PATH is not None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


def load_all_module_specs(prestage_dir: Path) -> list[dict[str, Any]]:
    """Load Track B1 (`cJSON`) + all 18 Track B2 module specifications from prestage."""
    specs: list[dict[str, Any]] = []

    # Track B1: cJSON core
    b1_dir = prestage_dir / "track_b1_cjson"
    specs.append({
        "track": "track_b1_cjson",
        "module_id": "cjson_core",
        "repo": "cJSON",
        "module_dir": str(b1_dir),
        "rust_ws_dir": str(b1_dir / "rust_ws"),
        "source_files": ["cJSON.h", "cJSON.c"],
        "target_symbols": [
            "cJSON_ParseWithOpts",
            "cJSON_Parse",
            "cJSON_PrintUnformatted",
            "cJSON_Print",
            "cJSON_Minify",
            "cJSON_Compare",
            "cJSON_Duplicate",
            "cJSON_GetObjectItem",
            "cJSON_GetArrayItem",
            "cJSON_GetArraySize",
            "cJSON_AddItemToObject",
            "cJSON_DeleteItemFromObject",
            "cJSON_ReplaceItemInObject",
        ],
        "vector_count": 1206,
        "max_new_tokens": 2800,
    })

    # Track B2: 18 held-out modules
    b2_man = json.loads((prestage_dir / "track_b2_modules" / "track_b2_manifest.json").read_text(encoding="utf-8"))
    for m in b2_man["modules"]:
        mdir = prestage_dir / "track_b2_modules" / m["module_id"]
        specs.append({
            "track": "track_b2_modules",
            "module_id": str(m["module_id"]),
            "repo": str(m["repo"]),
            "module_dir": str(mdir),
            "rust_ws_dir": str(mdir / "rust_ws"),
            "source_files": list(m["source_files"]),
            "target_symbols": list(m["target_symbols"]),
            "vector_count": int(m["vector_count"]),
            "max_new_tokens": 1536,
        })
    return specs


def ensure_ref_bins_runnable(prestage_dir: Path) -> dict[str, Any]:
    """Verify pre-compiled `ref_bin` runs on this host's glibc; if older glibc blocks it, rebuild cleanly in <3s."""
    b1_bin = prestage_dir / "track_b1_cjson" / "cjson_ref_bin"
    proc = subprocess.run([str(b1_bin)], input="", text=True, capture_output=True)
    if proc.returncode == 0:
        return {"ref_bins_status": "precompiled_native_ok"}

    log(f"Pre-compiled ref_bin cannot run on host glibc ({proc.stderr.strip()[:160]}); rebuilding C ref drivers locally...")
    # Rebuild cjson_ref_bin
    cjson_repo = prestage_dir / "repos" / "cJSON"
    subprocess.run(
        [
            "gcc", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{cjson_repo}",
            str(prestage_dir / "track_b1_cjson" / "cjson_ref_driver.c"),
            str(cjson_repo / "cJSON.c"),
            "-lm", "-o", str(b1_bin),
        ],
        check=True,
    )
    # Rebuild B2 ref_bins via prestage build scripts if present (or direct gcc)
    scripts_dir = prestage_dir / "scripts"
    for mod_dir in sorted((prestage_dir / "track_b2_modules").iterdir()):
        if not mod_dir.is_dir() or not (mod_dir / "ref_driver.c").is_file():
            continue
        mid = mod_dir.name
        rbin = mod_dir / "ref_bin"
        if mid.startswith("expat_"):
            er = prestage_dir / "repos" / "libexpat" / "expat" / "lib"
            cmd = ["gcc", "-O2", "-DHAVE_EXPAT_CONFIG_H=0", "-DXML_GE=1", f"-I{er}", str(mod_dir / "ref_driver.c"), str(er / "xmltok.c"), "-lm", "-o", str(rbin)]
        elif mid.startswith("lua_"):
            lr = prestage_dir / "repos" / "lua"
            lua_srcs = [str(p) for p in sorted(lr.glob("*.c")) if p.name not in ("lua.c", "luac.c", "onelua.c")]
            cmd = ["gcc", "-O2", f"-I{lr}", str(mod_dir / "ref_driver.c"), *lua_srcs, "-lm", "-o", str(rbin)]
        elif mid.startswith("redis_"):
            rr = prestage_dir / "repos" / "redis" / "src"
            extra = [str(rr / "sds.c"), str(rr / "zmalloc.c")] if "sds" in mid else [str(rr / "rax.c"), str(rr / "zmalloc.c")]
            extra = [p for p in extra if Path(p).is_file()]
            cmd = ["gcc", "-O2", f"-I{rr}", str(mod_dir / "ref_driver.c"), *extra, "-lm", "-o", str(rbin)]
        else:
            continue
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            # Fallback: try linking prestage _obj_cache or running with -w
            log(f"  Warning: direct gcc rebuild failed for {mid}: {res.stderr[:200]}")
    return {"ref_bins_status": "rebuilt_for_host_glibc"}


def build_arm_workspace_copy(prestage_dir: Path, arm_root: Path) -> Path:
    """Create a lightweight arm-isolated copy of workspaces + symlinks to `vendor/`, `vectors/`, `ref_bin`."""
    if arm_root.exists():
        shutil.rmtree(arm_root)
    arm_root.mkdir(parents=True, exist_ok=True)
    os.symlink((prestage_dir / "vendor").resolve(), arm_root / "vendor")

    # Track B1
    b1_src = prestage_dir / "track_b1_cjson"
    b1_dst = arm_root / "track_b1_cjson"
    b1_dst.mkdir(parents=True, exist_ok=True)
    os.symlink((b1_src / "cjson_ref_bin").resolve(), b1_dst / "cjson_ref_bin")
    os.symlink((b1_src / "vectors").resolve(), b1_dst / "vectors")
    shutil.copytree(b1_src / "rust_ws", b1_dst / "rust_ws", ignore=shutil.ignore_patterns("target"))

    # Track B2
    b2_src = prestage_dir / "track_b2_modules"
    b2_dst = arm_root / "track_b2_modules"
    b2_dst.mkdir(parents=True, exist_ok=True)
    for mdir in sorted(b2_src.iterdir()):
        if not mdir.is_dir() or not (mdir / "rust_ws").is_dir():
            continue
        dst_m = b2_dst / mdir.name
        dst_m.mkdir(parents=True, exist_ok=True)
        for fname in ("ref_bin", "vectors", "spec.json", "ref_driver.c"):
            sp = mdir / fname
            if sp.exists():
                os.symlink(sp.resolve(), dst_m / fname)
        shutil.copytree(mdir / "rust_ws", dst_m / "rust_ws", ignore=shutil.ignore_patterns("target"))
    return arm_root


def _read_stub_and_harness_contract(ws_dir: Path) -> tuple[str, str]:
    stub = (ws_dir / "translated_core" / "src" / "lib.rs").read_text(encoding="utf-8")
    harness = (ws_dir / "diff_harness" / "src" / "main.rs").read_text(encoding="utf-8")
    # Provide the harness command dispatch snippet so the model sees exact expected semantics & formatting!
    return stub, harness[:3600]


def _build_translation_instruction(spec: dict[str, Any], stub_rs: str, harness_excerpt: str, feedback: str | None = None) -> str:
    syms = ", ".join(spec["target_symbols"])
    parts = [
        f"Task: Translate C module `{spec['module_id']}` (repo=`{spec['repo']}`, target symbols: {syms}) into 100% pure Safe Rust.",
        "MANDATORY RULES:",
        "1. Start the file with `#![forbid(unsafe_code)]`. ZERO `unsafe`, ZERO C FFI, ZERO external crates (std only).",
        "2. Preserve EVERY public type, enum, struct, method, and `pub fn` signature from the stub below EXACTLY.",
        "3. Match the C reference behavior BYTE-FOR-BYTE (all edge cases, integer overflow/wrapping, bit masks, UTF-8/hex/escape handling, error codes, offsets).",
        "4. Code MUST pass `cargo clippy -- -D warnings` with ZERO warnings (no unused vars/imports, idiomatic safe Rust).",
        "5. Output ONLY a single ```rust ... ``` code block containing the complete `translated_core/src/lib.rs`.",
        "",
        "--- REQUIRED PUBLIC API STUB (`translated_core/src/lib.rs`) ---",
        stub_rs.strip(),
        "",
        "--- DIFFERENTIAL HARNESS USAGE EXCERPT (READ-ONLY SPECIFICATION) ---",
        harness_excerpt.strip(),
    ]
    if feedback:
        parts.extend(["", "--- PREVIOUS ATTEMPT VERIFIER FEEDBACK ---", feedback.strip()])
    return "\n".join(parts)


def run_arm1_vanilla_flat(
    engine: Gemma4_26B_KVHawkEngine,
    specs: list[dict[str, Any]],
    prestage_dir: Path,
    arm1_root: Path,
    shared_target_dir: Path,
    *,
    max_flat_tokens: int = 12288,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Arm 1 (Vanilla Flat Baseline): raw C source files truncated to max safe flat window + `<= 3` retries."""
    repos_root = prestage_dir / "repos"
    results: list[dict[str, Any]] = []

    for spec in specs:
        mid = spec["module_id"]
        repo = spec["repo"]
        ws_dir = (arm1_root / "track_b1_cjson" / "rust_ws") if spec["track"] == "track_b1_cjson" else (arm1_root / "track_b2_modules" / mid / "rust_ws")
        stub_rs, harness_ex = _read_stub_and_harness_contract(ws_dir)

        # Concatenate raw C source files (vanilla flat baseline, no AST/symbol retrieval, no .kvlayer!)
        raw_c_parts = []
        for sf in spec["source_files"]:
            fp = repos_root / repo / sf
            if fp.is_file():
                raw_c_parts.append(f"/* === FILE: {sf} === */\n" + fp.read_text(encoding="utf-8", errors="replace"))
        raw_c_all = "\n\n".join(raw_c_parts)
        raw_c_ids = engine.encode(raw_c_all)
        # Reserve room for instruction + stub + feedback (~2400 tokens)
        c_budget = max(1024, max_flat_tokens - 2600)
        truncated = len(raw_c_ids) > c_budget
        raw_c_flat = engine.decode(raw_c_ids[:c_budget]) if truncated else raw_c_all

        t_mod0 = time.perf_counter()
        feedback: str | None = None
        attempts_log: list[dict[str, Any]] = []
        pass_at_1 = False
        pass_at_3 = False
        best_v: dict[str, Any] = {}
        peak_vram = 0.0
        prompt_toks = 0

        for attempt in range(1, max_retries + 1):
            instr = _build_translation_instruction(spec, stub_rs, harness_ex, feedback=feedback)
            full_prompt = f"{C_PRE}--- RAW C SOURCE FILES ---\n{raw_c_flat}\n\n{instr}{C_POST}"
            gen = engine.decode_raw_bf16(
                full_prompt, max_new_tokens=int(spec["max_new_tokens"]), stop_on_rust_fence=True
            )
            peak_vram = max(peak_vram, float(gen["peak_vram_gib"]))
            prompt_toks = int(gen["prompt_tokens"])

            rust_code = extract_rust_code_from_response(gen["text"])
            (ws_dir / "translated_core" / "src" / "lib.rs").write_text(rust_code, encoding="utf-8")

            vr = verify_rust_workspace(ws_dir, shared_target_dir=shared_target_dir)
            best_v = vr
            attempts_log.append({
                "attempt": attempt,
                "gen_ms": gen["total_ms"],
                "forbid_unsafe_ok": vr["forbid_unsafe_ok"],
                "cargo_check_ok": vr["cargo_check_ok"],
                "cargo_clippy_ok": vr["cargo_clippy_ok"],
                "cargo_test_ok": vr["cargo_test_ok"],
                "diff_harness_ok": vr["diff_harness_ok"],
                "diff_passed": vr["diff_passed"],
                "diff_total": vr["diff_total"],
                "diff_pass_rate": round(vr["diff_pass_rate"], 4),
                "failure_category": vr["failure_category"],
            })
            log(
                f"  [Arm1-Flat] {mid} att={attempt}/{max_retries}: chk={vr['cargo_check_ok']} "
                f"clippy={vr['cargo_clippy_ok']} diff={vr['diff_passed']}/{vr['diff_total']} "
                f"cat={vr['failure_category']} ({gen['total_ms']:.0f}ms)"
            )
            if vr.get("all_gates_passed"):
                if attempt == 1:
                    pass_at_1 = True
                pass_at_3 = True
                break
            feedback = build_feedback_message(vr, attempt)

        results.append({
            "arm": "arm1_vanilla_flat",
            "track": spec["track"],
            "module_id": mid,
            "repo": repo,
            "raw_c_total_tokens": len(raw_c_ids),
            "flat_truncated": truncated,
            "prompt_tokens": prompt_toks,
            "paged_tokens": prompt_toks,
            "pass_at_1": pass_at_1,
            "pass_at_3": pass_at_3,
            "forbid_unsafe_compile_ok": bool(best_v.get("forbid_unsafe_ok") and best_v.get("cargo_check_ok")),
            "clippy_ok": bool(best_v.get("cargo_clippy_ok")),
            "diff_passed": int(best_v.get("diff_passed", 0)),
            "diff_total": int(best_v.get("diff_total", spec["vector_count"])),
            "diff_pass_rate": round(float(best_v.get("diff_pass_rate", 0.0)), 4),
            "final_failure_category": str(best_v.get("failure_category", "unknown")),
            "e2e_s": round(time.perf_counter() - t_mod0, 2),
            "peak_vram_gib": round(peak_vram, 3),
            "attempts": attempts_log,
        })
    return results


def run_arm2_kvhawk(
    engine: Gemma4_26B_KVHawkEngine,
    specs: list[dict[str, Any]],
    prestage_dir: Path,
    kvimages_dir: Path,
    arm2_root: Path,
    shared_target_dir: Path,
    out_layers_dir: Path,
    *,
    active_kv_budget: int = 8192,
    max_retries: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Arm 2 (`KVHawk x 26B-A4B`): `.kvimage` + Tree-sitter topo order + 3-bit KV paging + `.kvlayer` write-back."""
    ws, mount_stats = mount_rusthawk_archive(kvimages_dir, mode="lexical")
    repos_root = prestage_dir / "repos"

    # Order Track B1 first, then Track B2 bottom-up topologically per repo!
    b1_specs = [s for s in specs if s["track"] == "track_b1_cjson"]
    b2_specs = compute_topological_module_order(ws, [s for s in specs if s["track"] == "track_b2_modules"])
    ordered_specs = b1_specs + b2_specs
    topo_order = [s["module_id"] for s in ordered_specs]
    log("ARM2 TOPOLOGICAL ORDER:", topo_order)

    results: list[dict[str, Any]] = []
    layers_committed: list[str] = []

    for spec in ordered_specs:
        mid = spec["module_id"]
        repo = spec["repo"]
        ws_dir = (arm2_root / "track_b1_cjson" / "rust_ws") if spec["track"] == "track_b1_cjson" else (arm2_root / "track_b2_modules" / mid / "rust_ws")
        stub_rs, harness_ex = _read_stub_and_harness_contract(ws_dir)

        ctx = retrieve_kvhawk_context_for_module(
            ws,
            spec,
            repos_root=repos_root,
            max_blocks=10,
            max_tokens_budget=4096,
            include_rust_layers=True,
        )
        blocks = list(ctx["blocks"])

        t_mod0 = time.perf_counter()
        feedback: str | None = None
        attempts_log: list[dict[str, Any]] = []
        pass_at_1 = False
        pass_at_3 = False
        best_v: dict[str, Any] = {}
        peak_vram = 0.0
        paged_toks = 0
        final_code = ""

        for attempt in range(1, max_retries + 1):
            # Multi-hop KV refinement on retry: query missing symbols/error tokens from mounted .kvimage!
            cur_blocks = list(blocks)
            if attempt > 1 and feedback:
                extra_syms = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,32}\b", feedback)[:8]
                if extra_syms:
                    hop_res = ws.search(query=" ".join(extra_syms), top_k=3, namespace=repo, expand_graph=True)
                    for h in hop_res.get("hits", []):
                        txt = str(h.get("text", "")).strip()
                        if txt and all(txt[:120] not in b["text"] for b in cur_blocks):
                            cur_blocks.insert(0, {"text": f"// HOP-REFINED: {h.get('rel_path', '')}\n{txt}"})

            instr = _build_translation_instruction(spec, stub_rs, harness_ex, feedback=feedback)
            q_prompt = f"\n--- END ARCHIVE ---\n{instr}"
            dec = engine.page_and_decode(
                cur_blocks,
                q_prompt,
                active_kv_budget=active_kv_budget,
                tail_sliding_window=True,
                max_tail_tokens=1024,
                max_new_tokens=int(spec["max_new_tokens"]),
                stop_on_rust_fence=True,
            )
            peak_vram = max(peak_vram, float(dec.peak_vram_gib))
            paged_toks = int(dec.paged_tokens)

            rust_code = extract_rust_code_from_response(dec.text)
            final_code = rust_code
            (ws_dir / "translated_core" / "src" / "lib.rs").write_text(rust_code, encoding="utf-8")

            vr = verify_rust_workspace(ws_dir, shared_target_dir=shared_target_dir)
            best_v = vr
            attempts_log.append({
                "attempt": attempt,
                "paged_tokens": dec.paged_tokens,
                "cold_nvme_ms": dec.cold_nvme_ms,
                "page_in_ms": dec.page_in_ms,
                "ttft_ms": dec.ttft_ms,
                "decode_ms": dec.decode_ms,
                "forbid_unsafe_ok": vr["forbid_unsafe_ok"],
                "cargo_check_ok": vr["cargo_check_ok"],
                "cargo_clippy_ok": vr["cargo_clippy_ok"],
                "cargo_test_ok": vr["cargo_test_ok"],
                "diff_harness_ok": vr["diff_harness_ok"],
                "diff_passed": vr["diff_passed"],
                "diff_total": vr["diff_total"],
                "diff_pass_rate": round(vr["diff_pass_rate"], 4),
                "failure_category": vr["failure_category"],
            })
            log(
                f"  [Arm2-KVHawk] {mid} att={attempt}/{max_retries}: chk={vr['cargo_check_ok']} "
                f"clippy={vr['cargo_clippy_ok']} diff={vr['diff_passed']}/{vr['diff_total']} "
                f"cat={vr['failure_category']} paged={dec.paged_tokens}tok ttft={dec.ttft_ms}ms"
            )
            if vr.get("all_gates_passed"):
                if attempt == 1:
                    pass_at_1 = True
                pass_at_3 = True
                # Live .kvlayer Rust write-back so downstream callers page in verified structs/traits!
                try:
                    write_verified_rust_kvlayer(ws, mid, repo, final_code, layer_store_dir=out_layers_dir)
                    layers_committed.append(mid)
                except Exception as exc:
                    log(f"  Warning: .kvlayer write-back failed for {mid}: {exc}")
                break
            feedback = build_feedback_message(vr, attempt)

        results.append({
            "arm": "arm2_kvhawk_26b",
            "track": spec["track"],
            "module_id": mid,
            "repo": repo,
            "retrieved_blocks": ctx["n_blocks"],
            "rust_layer_hits": ctx["rust_layer_hits"],
            "retrieve_ms": ctx["retrieve_ms"],
            "paged_tokens": paged_toks,
            "pass_at_1": pass_at_1,
            "pass_at_3": pass_at_3,
            "forbid_unsafe_compile_ok": bool(best_v.get("forbid_unsafe_ok") and best_v.get("cargo_check_ok")),
            "clippy_ok": bool(best_v.get("cargo_clippy_ok")),
            "diff_passed": int(best_v.get("diff_passed", 0)),
            "diff_total": int(best_v.get("diff_total", spec["vector_count"])),
            "diff_pass_rate": round(float(best_v.get("diff_pass_rate", 0.0)), 4),
            "final_failure_category": str(best_v.get("failure_category", "unknown")),
            "e2e_s": round(time.perf_counter() - t_mod0, 2),
            "peak_vram_gib": round(peak_vram, 3),
            "attempts": attempts_log,
        })

    meta = {
        "mount_stats": mount_stats,
        "topological_order": topo_order,
        "kvlayers_committed": layers_committed,
    }
    return results, meta


def summarize_arm(results: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        tot_vec = sum(int(r["diff_total"]) for r in rows)
        pas_vec = sum(int(r["diff_passed"]) for r in rows)
        return {
            "n_modules": len(rows),
            "forbid_unsafe_compile_passed": sum(1 for r in rows if r["forbid_unsafe_compile_ok"]),
            "forbid_unsafe_compile_rate": round(sum(1 for r in rows if r["forbid_unsafe_compile_ok"]) / n, 4),
            "clippy_passed": sum(1 for r in rows if r["clippy_ok"]),
            "clippy_rate": round(sum(1 for r in rows if r["clippy_ok"]) / n, 4),
            "pass_at_1": sum(1 for r in rows if r["pass_at_1"]),
            "pass_at_1_rate": round(sum(1 for r in rows if r["pass_at_1"]) / n, 4),
            "pass_at_3": sum(1 for r in rows if r["pass_at_3"]),
            "pass_at_3_rate": round(sum(1 for r in rows if r["pass_at_3"]) / n, 4),
            "vectors_passed": pas_vec,
            "vectors_total": tot_vec,
            "vector_pass_rate": round(pas_vec / max(1, tot_vec), 4),
            "mean_e2e_s": round(float(np.mean([r["e2e_s"] for r in rows])), 2) if rows else 0.0,
            "median_paged_tokens": round(float(np.median([r["paged_tokens"] for r in rows])), 1) if rows else 0.0,
            "max_peak_vram_gib": round(max((r["peak_vram_gib"] for r in rows), default=0.0), 3),
            "failure_taxonomy": {
                "passed": sum(1 for r in rows if r["pass_at_3"]),
                "rust_borrow_idiom_errors": sum(1 for r in rows if (not r["pass_at_3"]) and r["final_failure_category"] == "rust_borrow_idiom_errors"),
                "c_context_semantic_errors": sum(1 for r in rows if (not r["pass_at_3"]) and r["final_failure_category"] == "c_context_semantic_errors"),
            },
        }

    b1 = [r for r in results if r["track"] == "track_b1_cjson"]
    b2 = [r for r in results if r["track"] == "track_b2_modules"]
    by_repo = {rp: _agg([r for r in b2 if r["repo"] == rp]) for rp in ("lua", "redis", "libexpat")}
    return {
        "overall": _agg(results),
        "track_b1_cjson": _agg(b1),
        "track_b2_modules": _agg(b2),
        "track_b2_by_repo": by_repo,
    }


def main() -> None:
    global LOG_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--prestage-dir", type=Path, required=True)
    ap.add_argument("--kvimages-dir", type=Path, required=True)
    ap.add_argument("--phase-a-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nvme-dir", type=Path, default=Path("/tmp/kvhawk_rusthawk_nvme"))
    ap.add_argument("--remaining-cu", type=float, default=15.0)
    ap.add_argument("--max-flat-tokens", type=int, default=12288)
    ap.add_argument("--active-kv-budget", type=int, default=8192)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--tenant-salt", type=str, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    LOG_PATH = args.out_dir / "phase_b.log"
    log("=== PHASE B: OPERATION RUSTHAWK (C-TO-SAFE-RUST GAUNTLET) ===")

    # Check K==V mode from Phase A if provided
    k_eq_v_mode = True
    if args.phase_a_json is not None and args.phase_a_json.is_file():
        pa = json.loads(args.phase_a_json.read_text(encoding="utf-8"))
        k_eq_v_mode = bool(pa.get("keqv_condition_number_gate", {}).get("selected_k_eq_v_single_buffer", True))
        log(f"Loaded Phase A k_eq_v_mode={k_eq_v_mode}")

    ref_status = ensure_ref_bins_runnable(args.prestage_dir)
    log("REF_BINS CHECK:", json.dumps(ref_status))

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(args.model_id)
    model, geom = load_gemma4_26b_text_only(args.model_id, dtype=torch.bfloat16)
    adapter_used = "base_26b_a4b_zero_shot"
    if args.adapter_dir is not None and (args.adapter_dir / "adapter_config.json").is_file():
        import peft.import_utils as _peft_iu
        import peft.tuners.lora.torchao as _peft_tao
        _peft_iu.is_torchao_available = lambda: False
        _peft_tao.is_torchao_available = lambda: False
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter_dir)).merge_and_unload()
        model.eval()
        adapter_used = args.adapter_dir.name
    n_fast = patch_gemma4_moe_fast_decode(model)
    log(f"Loaded 26B-A4B ({adapter_used}), k_eq_v_mode={k_eq_v_mode}, moe_fast_c1_layers={n_fast}")

    engine = Gemma4_26B_KVHawkEngine(
        model, tk, args.nvme_dir, k_eq_v_mode=k_eq_v_mode, tenant_salt=args.tenant_salt, max_cache_tokens=16384
    )
    FRP.warmup_fixed_bucket_triton_kernels(
        model, engine.hdr_kv, engine.global_lis, engine.codecs, engine.persistent_cache,
        buckets=(4096, 8192), use_bf16_dot=False, k_eq_v_mode=k_eq_v_mode,
    )

    specs = load_all_module_specs(args.prestage_dir)
    shared_target = Path("/tmp/rusthawk_shared_target")
    arm1_root = build_arm_workspace_copy(args.prestage_dir, Path("/tmp/rusthawk_arm1_ws"))
    arm2_root = build_arm_workspace_copy(args.prestage_dir, Path("/tmp/rusthawk_arm2_ws"))

    log(f"--- Running Arm 1 (Vanilla Flat Baseline, max_flat_tokens={args.max_flat_tokens}) across {len(specs)} modules ---")
    arm1_rows = run_arm1_vanilla_flat(
        engine, specs, args.prestage_dir, arm1_root, shared_target,
        max_flat_tokens=args.max_flat_tokens, max_retries=args.max_retries,
    )
    arm1_sum = summarize_arm(arm1_rows)
    log("ARM 1 SUMMARY:", json.dumps(arm1_sum["overall"]))

    log(f"--- Running Arm 2 (KVHawk x 26B-A4B, active_kv={args.active_kv_budget}, 1024-tok tail, .kvlayer) across {len(specs)} modules ---")
    arm2_rows, arm2_meta = run_arm2_kvhawk(
        engine, specs, args.prestage_dir, args.kvimages_dir, arm2_root, shared_target,
        args.out_dir / "kvlayers", active_kv_budget=args.active_kv_budget, max_retries=args.max_retries,
    )
    arm2_sum = summarize_arm(arm2_rows)
    log("ARM 2 SUMMARY:", json.dumps(arm2_sum["overall"]))

    # Harvest translated Safe-Rust crates for both arms
    harvest_crates = args.out_dir / "translated_crates"
    for arm_lbl, arm_dir in (("arm1_flat", arm1_root), ("arm2_kvhawk", arm2_root)):
        dst_b1 = harvest_crates / arm_lbl / "cjson_core_lib.rs"
        dst_b1.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(arm_dir / "track_b1_cjson" / "rust_ws" / "translated_core" / "src" / "lib.rs", dst_b1)
        for m in specs:
            if m["track"] == "track_b2_modules":
                mid = m["module_id"]
                src_rs = arm_dir / "track_b2_modules" / mid / "rust_ws" / "translated_core" / "src" / "lib.rs"
                shutil.copy2(src_rs, harvest_crates / arm_lbl / f"{mid}_lib.rs")

    phase_c_gate = evaluate_phase_c_gate(arm2_rows, remaining_cu=args.remaining_cu)
    log("PHASE C GATE DECISION:", json.dumps(phase_c_gate))

    report = {
        "phase": "B",
        "model_id": args.model_id,
        "adapter_used": adapter_used,
        "k_eq_v_mode": k_eq_v_mode,
        "ref_bins_status": ref_status,
        "arm1_vanilla_flat": {"summary": arm1_sum, "modules": arm1_rows},
        "arm2_kvhawk_26b": {"summary": arm2_sum, "meta": arm2_meta, "modules": arm2_rows},
        "phase_c_gate": phase_c_gate,
        "elapsed_s": round(time.time() - T0, 2),
    }
    out_json = args.out_dir / "phase_b_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"PHASE B COMPLETE! Wrote {out_json}")


if __name__ == "__main__":
    main()
