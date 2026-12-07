#!/usr/bin/env python3
"""KVHawk v2.2.6 "Plato's Light" (.kvlight v1.0) Real-World Semantic & Code QA Benchmark + Spoke Refinement.

Moves Plato's Light beyond synthetic `<dir>` tables to real-world Python/repo code & technical-doc
comprehension across 1K-4K token prefixes:
  - Evaluates `N=100` deterministic, AST-verified real-world code QA tasks drawn from `src/kvhawk/`
    and Python stdlib modules across 3 categories:
      1. `symbol_lookup` (34 tasks): class-method ownership, inheritance, unique param defaults, dataclass attrs
      2. `cross_function_trace` (33 tasks): real AST 2-hop call chains `A -> B -> C` and helper->exception traces
      3. `bug_config_diagnosis` (33 tasks): config constants, guard exceptions, and deterministic bug localization
  - Step A (Zero-Shot Transfer Check): Evaluates `v2.2.3` `CrossBandResidualMLPSpoke` (`E4B -> .kvlight -> E2B`
    + 48-token Local-Seam) zero-shot on `N=100` real-world code QA vs `Oracle` (native E2B full prefill),
    `No-Context` (E2B without source file), `BF16 .kvlight`, and `3-bit .kvlight` (`pure3b_lloyd_max`).
  - Step B (Code/Semantic KL-Splice Refinement): Runs a targeted `L_KL-splice` + QA refinement pass on
    strictly disjoint real Python/doc prefixes + `v2.2.3` multihop replay + open-vocab code manifold anchor,
    while preserving >=95% on the `v2.2.3` `N=50` 1-hop/2-hop regression gate.

Usage:
  # Local CPU unit test & dataset verification (0.00 CU):
  python3 benchmarks/v226/bench_kvlight_semantic_code_qa.py --cpu-test

  # Live Colab GPU BF16 run:
  python3 benchmarks/v226/bench_kvlight_semantic_code_qa.py \
      --v223-checkpoint /tmp/v223_kvkey_crossband_fp16.pt \
      --output-json results/v226_kvlight_semantic_code_qa_report.json \
      --output-md results/V226_KVLIGHT_SEMANTIC_CODE_QA_REPORT.md \
      --checkpoint-path /tmp/v226_kvkey_crossband_refined_fp16.pt
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path(".")
for _cand in (_REPO_ROOT / "src", Path("/tmp/kvhawk_src"), _REPO_ROOT, Path("/tmp/kvhawk_repo")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.insoftmax_mmu import Gemma4KVSharingSpliceAdapter
from kvhawk.light import (
    DEFAULT_LOCAL_SEAM_TOKENS,
    compute_logit_kl,
)
from kvhawk.light.mlp_spoke import (
    CrossBandMLPSpokeConfig,
    CrossBandResidualMLPSpoke,
)
from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
    _build_hybrid_global_seam_cache,
    _cosine_fidelity,
    _extract_global_prerope_kv,
    _format_gemma4_prefix_and_query,
    _get_text_model,
    _load_gemma4_bf16,
    _make_hybrid_attention_mask,
    build_heldout_eval_suite as build_v223_regression_suite,
)
from benchmarks.v221.train_eval_kvlight_mlp_spoke import (
    _apply_proportional_rope_torch,
    _format_retrieval_cal_ids,
    _harvest_seam_swa_states,
    _transfer_prerope_mlp_eval,
)
from benchmarks.v223.train_eval_kvlight_1m_crossband import (
    build_mixed_multihop_corpus,
    harvest_blocks_to_memmap,
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Objective Symbol / Value Verifier (Strict Boundary + Case-Exact)
# ---------------------------------------------------------------------------


def check_code_qa_match(prediction: str, expected: str) -> bool:
    """Strict verifiable match for Python identifiers, class names, exceptions, and literals."""
    exp = expected.strip()
    if not exp or not prediction:
        return False
    first_line = prediction.strip().splitlines()[0].strip()
    cleaned = first_line.strip("`\"' \t")
    cleaned_no_call = re.sub(r"\(\)\s*$", "", cleaned).strip("`\"'.,:; \t")
    if cleaned == exp or cleaned_no_call == exp:
        return True
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(exp)}(?![A-Za-z0-9_])"
    return re.search(pattern, first_line) is not None


def _approx_tokens(text: str) -> int:
    """Fast CPU token count estimate (~Gemma-4 code tokenization ratio) before live tokenizer check."""
    return max(1, int(round(len(text) / 3.15)))


def _count_tokens(text: str, tokenizer: Any | None) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return _approx_tokens(text)


# ---------------------------------------------------------------------------
# 2. Deterministic Real-World Python/Doc Pool & Disjoint Split
# ---------------------------------------------------------------------------


def _collect_source_pools(repo_root: Path) -> tuple[list[Path], list[Path]]:
    """Collect real `src/kvhawk/` and Python stdlib `.py` files and split strictly disjointly."""
    all_candidates: list[tuple[str, Path]] = []

    src_dir = repo_root / "src" / "kvhawk"
    if src_dir.exists():
        for p in sorted(src_dir.rglob("*.py")):
            if p.name == "__init__.py" or p.stat().st_size < 2500:
                continue
            rel = str(p.relative_to(repo_root))
            all_candidates.append((f"repo:{rel}", p))

    stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
    skip_dirs = {
        "test",
        "idlelib",
        "tkinter",
        "ensurepip",
        "turtledemo",
        "__pycache__",
        "site-packages",
        "dist-packages",
    }
    if stdlib_dir.exists():
        for p in sorted(stdlib_dir.glob("*.py")):
            if p.name.startswith("_") or p.stat().st_size < 4500:
                continue
            all_candidates.append((f"stdlib:{p.name}", p))
        for sub in sorted(stdlib_dir.iterdir()):
            if not sub.is_dir() or sub.name in skip_dirs or sub.name.startswith("_"):
                continue
            for p in sorted(sub.glob("*.py")):
                if p.name.startswith("_") or p.stat().st_size < 4500:
                    continue
                all_candidates.append((f"stdlib:{sub.name}/{p.name}", p))

    eval_files: list[Path] = []
    train_files: list[Path] = []
    for key, p in all_candidates:
        h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
        if (h % 12) < 7:
            eval_files.append(p)
        else:
            train_files.append(p)

    eval_set = {p.resolve() for p in eval_files}
    train_set = {p.resolve() for p in train_files}
    assert len(eval_set & train_set) == 0, "Eval and train file pools overlap!"
    return eval_files, train_files


def _safe_read_parse(path: Path) -> tuple[str, ast.Module] | None:
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
        if len(src) < 1500:
            return None
        tree = ast.parse(src)
        return src, tree
    except Exception:
        return None


def _extract_target_and_trailing_slice(
    path: Path,
    src: str,
    tree: ast.Module,
    target_node: ast.AST,
    extra_pool: list[Path],
    *,
    min_tokens: int,
    max_tokens: int,
    min_tail_tokens: int = 180,
    forbidden_answer: str,
    required_snippets: tuple[str, ...] = (),
    tokenizer: Any | None = None,
    rng: np.random.Generator,
) -> str | None:
    """Build a real source slice of `[min_tokens, max_tokens]` tokens with `target_node` strictly
    in the Global-Band region (preceding at least `min_tail_tokens` of real continuation code)."""
    lines = src.splitlines()
    t_start = getattr(target_node, "lineno", 1) - 1
    t_end = getattr(target_node, "end_lineno", t_start + 1)

    blocks: list[tuple[int, int, str]] = []
    for node in tree.body:
        s = getattr(node, "lineno", 1) - 1
        e = getattr(node, "end_lineno", s + 1)
        blocks.append((s, e, "\n".join(lines[s:e])))

    target_bi = None
    for bi, (s, e, _) in enumerate(blocks):
        if s <= t_start and t_end <= e:
            target_bi = bi
            break
    if target_bi is None:
        return None

    # Include any required neighbor blocks (e.g. both A and B for 2-hop trace)
    needed_indices = {target_bi}
    for req in required_snippets:
        for bi, (_, _, btxt) in enumerate(blocks):
            if req in btxt:
                needed_indices.add(bi)
                break
    lo_bi = min(needed_indices)
    hi_bi = max(needed_indices)

    header = f"# Module: {path.name}\n"
    selected_pre: list[str] = [blocks[bi][2] for bi in range(lo_bi, hi_bi + 1)]
    pre_budget_tok = int(max_tokens * 0.62)
    if _count_tokens(header + "\n\n".join(selected_pre), tokenizer) > pre_budget_tok:
        # Try keeping just the needed blocks if range between them was large
        selected_pre = [blocks[bi][2] for bi in sorted(needed_indices)]
        if _count_tokens(header + "\n\n".join(selected_pre), tokenizer) > pre_budget_tok:
            return None

    for bi in range(lo_bi - 1, -1, -1):
        cand = blocks[bi][2]
        if _count_tokens(header + "\n\n".join([cand] + selected_pre), tokenizer) <= pre_budget_tok:
            selected_pre.insert(0, cand)
        else:
            break

    tail_blocks: list[str] = []
    for bi in range(hi_bi + 1, len(blocks)):
        if bi in needed_indices:
            continue
        cand = blocks[bi][2]
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(forbidden_answer)}(?![A-Za-z0-9_])", cand):
            continue
        cur_txt = header + "\n\n".join(selected_pre + tail_blocks + [cand])
        if _count_tokens(cur_txt, tokenizer) <= max_tokens - 64:
            tail_blocks.append(cand)
        else:
            break

    tail_text = "\n\n".join(tail_blocks)
    combined = header + "\n\n".join(selected_pre) + ("\n\n" + tail_text if tail_text else "")
    extra_idx = int(rng.integers(0, max(1, len(extra_pool))))
    tries = 0
    while (
        _count_tokens(combined, tokenizer) < min_tokens
        or _count_tokens(tail_text, tokenizer) < min_tail_tokens
    ) and tries < min(16, len(extra_pool)):
        ep = extra_pool[(extra_idx + tries) % len(extra_pool)]
        tries += 1
        if ep.resolve() == path.resolve():
            continue
        parsed = _safe_read_parse(ep)
        if parsed is None:
            continue
        e_src, e_tree = parsed
        e_lines = e_src.splitlines()
        e_hdr = f"\n\n# Reference Module: {ep.name}\n"
        added_any = False
        for enode in e_tree.body:
            if isinstance(enode, (ast.Import, ast.ImportFrom)):
                continue
            es = getattr(enode, "lineno", 1) - 1
            ee = getattr(enode, "end_lineno", es + 1)
            seg = "\n".join(e_lines[es:ee])
            if len(seg) < 80:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(forbidden_answer)}(?![A-Za-z0-9_])", seg):
                continue
            cand_tail = tail_text + (e_hdr if not added_any else "\n\n") + seg
            cand_full = header + "\n\n".join(selected_pre) + "\n\n" + cand_tail
            if _count_tokens(cand_full, tokenizer) <= max_tokens - 64:
                tail_text = cand_tail
                combined = cand_full
                added_any = True
                if (
                    _count_tokens(combined, tokenizer) >= min_tokens + 180
                    and _count_tokens(tail_text, tokenizer) >= min_tail_tokens
                ):
                    break

    footer = (
        f"\n\n# End of source excerpt ({path.name}). "
        "All definitions and constants are declared in the module body above."
    )
    final_txt = combined + footer
    tok_cnt = _count_tokens(final_txt, tokenizer)
    if tok_cnt < min_tokens or tok_cnt > max_tokens:
        return None
    if _count_tokens(tail_text + footer, tokenizer) < min_tail_tokens:
        return None
    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(forbidden_answer)}(?![A-Za-z0-9_])", final_txt[-600:]):
        return None
    return final_txt


def _extract_symbol_lookup_candidates(
    path: Path, src: str, tree: ast.Module
) -> list[dict[str, str]]:
    """Extract unambiguous `symbol_lookup` tasks from a parsed module."""
    cands: list[dict[str, str]] = []
    all_ids = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", src)
    id_freq: dict[str, int] = {}
    for ident in all_ids:
        id_freq[ident] = id_freq.get(ident, 0) + 1

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and len(node.name) >= 5:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    mname = item.name
                    if mname.startswith("__") or len(mname) < 6:
                        continue
                    if id_freq.get(mname, 0) == 1:
                        cands.append({
                            "category": "symbol_lookup",
                            "subtype": "class_for_method",
                            "target_lineno": str(node.lineno),
                            "answer": node.name,
                            "query": (
                                f"\n\nQuestion: In module `{path.name}`, which exact class defines "
                                f"the method `{mname}`? Output ONLY the class name.\nAnswer:"
                            ),
                        })
                        break
            if len(node.bases) == 1 and isinstance(node.bases[0], ast.Name):
                base_name = node.bases[0].id
                if base_name not in ("object", "Exception") and id_freq.get(base_name, 0) <= 2:
                    cands.append({
                        "category": "symbol_lookup",
                        "subtype": "base_class_lookup",
                        "target_lineno": str(node.lineno),
                        "answer": node.name,
                        "query": (
                            f"\n\nQuestion: In module `{path.name}`, which exact class inherits "
                            f"from `{base_name}`? Output ONLY the class name.\nAnswer:"
                        ),
                    })
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("__") and len(node.name) >= 5:
            if id_freq.get(node.name, 0) <= 2:
                defaults = node.args.defaults
                args = node.args.args
                if defaults:
                    for arg_node, def_node in zip(args[-len(defaults):], defaults):
                        if (
                            isinstance(def_node, ast.Constant)
                            and isinstance(def_node.value, int)
                            and not isinstance(def_node.value, bool)
                            and abs(def_node.value) >= 2
                            and len(arg_node.arg) >= 4
                        ):
                            val_str = str(def_node.value)
                            cands.append({
                                "category": "symbol_lookup",
                                "subtype": "param_default_int",
                                "target_lineno": str(node.lineno),
                                "answer": val_str,
                                "query": (
                                    f"\n\nQuestion: In module `{path.name}`, what exact default integer "
                                    f"value is assigned to parameter `{arg_node.arg}` in function "
                                    f"`{node.name}`? Output ONLY the integer.\nAnswer:"
                                ),
                            })
                            break
    return cands


def _extract_cross_function_trace_candidates(
    path: Path, src: str, tree: ast.Module
) -> list[dict[str, str]]:
    """Extract verifiable 2-hop AST call-chain & helper->exception traces."""
    cands: list[dict[str, str]] = []
    funcs: dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("__")
    }
    if len(funcs) < 3:
        return cands

    calls: dict[str, set[str]] = {}
    raises: dict[str, set[str]] = {}
    for fn_name, fn_node in funcs.items():
        cset: set[str] = set()
        rset: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                cset.add(sub.func.id)
            elif isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Call) and isinstance(sub.exc.func, ast.Name):
                rset.add(sub.exc.func.id)
            elif isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Name):
                rset.add(sub.exc.id)
        calls[fn_name] = cset
        raises[fn_name] = rset

    for a_name, ca in calls.items():
        local_helpers = [b for b in ca if b in funcs and b != a_name]
        for b_name in local_helpers:
            for c_name in calls[b_name]:
                if c_name in (a_name, b_name) or len(c_name) < 5 or c_name in ca:
                    continue
                witnesses = [hb for hb in local_helpers if c_name in calls[hb]]
                if len(witnesses) == 1:
                    cands.append({
                        "category": "cross_function_trace",
                        "subtype": "two_hop_intermediate_helper",
                        "target_lineno": str(funcs[b_name].lineno),
                        "answer": b_name,
                        "req_funcs": f"{a_name},{b_name}",
                        "query": (
                            f"\n\nQuestion: Trace the call chain in `{path.name}`: function `{a_name}` "
                            f"calls a helper function defined in this module, and that helper function "
                            f"calls `{c_name}`. What is the exact name of that intermediate helper function? "
                            f"Output ONLY the function name.\nAnswer:"
                        ),
                    })
                    break
            if len(local_helpers) == 1 and len(raises[b_name]) == 1:
                exc_name = next(iter(raises[b_name]))
                if exc_name not in raises[a_name]:
                    cands.append({
                        "category": "cross_function_trace",
                        "subtype": "two_hop_helper_exception",
                        "target_lineno": str(funcs[b_name].lineno),
                        "answer": exc_name,
                        "req_funcs": f"{a_name},{b_name}",
                        "query": (
                            f"\n\nQuestion: Trace the execution path in `{path.name}`: `{a_name}` "
                            f"delegates to helper `{b_name}`. Which exact exception class does `{b_name}` "
                            f"raise on error? Output ONLY the exception class name.\nAnswer:"
                        ),
                    })
                    break
    return cands


def _extract_bug_config_candidates(
    path: Path, src: str, tree: ast.Module
) -> list[dict[str, str]]:
    """Extract config constant, guard exception, and deterministic bug localization candidates."""
    cands: list[dict[str, str]] = []
    all_ids = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", src)
    id_freq: dict[str, int] = {}
    for ident in all_ids:
        id_freq[ident] = id_freq.get(ident, 0) + 1

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            cname = node.targets[0].id
            if (
                cname.isupper()
                and len(cname) >= 6
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, int)
                and not isinstance(node.value.value, bool)
                and abs(node.value.value) >= 2
                and id_freq.get(cname, 0) <= 3
            ):
                cands.append({
                    "category": "bug_config_diagnosis",
                    "subtype": "config_constant_int",
                    "target_lineno": str(node.lineno),
                    "answer": str(node.value.value),
                    "query": (
                        f"\n\nQuestion: In module `{path.name}`, what exact integer value is assigned "
                        f"to the configuration constant `{cname}`? Output ONLY the integer.\nAnswer:"
                    ),
                })

        if isinstance(node, ast.FunctionDef) and not node.name.startswith("__") and len(node.name) >= 5:
            excs: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Raise) and isinstance(sub.exc, ast.Call) and isinstance(sub.exc.func, ast.Name):
                    excs.add(sub.exc.func.id)
            if len(excs) == 1 and id_freq.get(node.name, 0) <= 2:
                exc_name = next(iter(excs))
                cands.append({
                    "category": "bug_config_diagnosis",
                    "subtype": "guard_exception_type",
                    "target_lineno": str(node.lineno),
                    "answer": exc_name,
                    "query": (
                        f"\n\nQuestion: In module `{path.name}`, what exact exception class is raised "
                        f"by `{node.name}` when its validation guard fails? Output ONLY the exception class name.\nAnswer:"
                    ),
                })

        if (
            isinstance(node, ast.FunctionDef)
            and not node.name.startswith("__")
            and len(node.name) >= 6
            and len(node.body) >= 2
            and id_freq.get(node.name, 0) == 1
        ):
            cands.append({
                "category": "bug_config_diagnosis",
                "subtype": "injected_bug_localization",
                "target_lineno": str(node.lineno),
                "answer": node.name,
                "query": (
                    f"\n\nQuestion: Bug diagnosis in `{path.name}`: one function in the source code "
                    f"above unconditionally sets a local divisor to `0` and divides by it, causing a "
                    f"`ZeroDivisionError`. Which exact function name contains this bug? "
                    f"Output ONLY the function name.\nAnswer:"
                ),
            })
    return cands


def _inject_bug_into_source(src: str, func_name: str, variant: int) -> str | None:
    """Deterministically inject a realistic single-site runtime bug right inside `func_name`."""
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except Exception:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name and node.body:
            first_stmt = node.body[0]
            if (
                isinstance(first_stmt, ast.Expr)
                and isinstance(first_stmt.value, ast.Constant)
                and isinstance(first_stmt.value.value, str)
                and len(node.body) > 1
            ):
                insert_line_idx = node.body[1].lineno - 1
            elif (
                isinstance(first_stmt, ast.Expr)
                and isinstance(first_stmt.value, ast.Constant)
                and isinstance(first_stmt.value.value, str)
            ):
                insert_line_idx = getattr(first_stmt, "end_lineno", first_stmt.lineno)
            else:
                insert_line_idx = first_stmt.lineno - 1
            if insert_line_idx >= len(lines):
                return None
            ref_line = lines[min(insert_line_idx, len(lines) - 1)]
            indent = re.match(r"^(\s*)", ref_line).group(1) or "    "
            if variant % 2 == 0:
                bug_lines = [
                    f"{indent}_denom_scale = 0",
                    f"{indent}_norm_ratio = 1.0 / _denom_scale",
                ]
            else:
                bug_lines = [
                    f"{indent}_empty_slots = []",
                    f"{indent}_head_slot = _empty_slots[0]",
                ]
            new_lines = lines[:insert_line_idx] + bug_lines + lines[insert_line_idx:]
            return "\n".join(new_lines)
    return None


def _build_tasks_from_pool(
    pool_files: list[Path],
    extra_pool: list[Path],
    *,
    target_counts: dict[str, int],
    min_tokens: int,
    max_tokens: int,
    min_tail_tokens: int,
    seed: int,
    tokenizer: Any | None = None,
    include_docstring_qa: bool = False,
) -> list[dict[str, Any]]:
    """Build deterministic, verified real-world code QA tasks from a file pool."""
    rng = np.random.default_rng(seed)
    shuffled = list(pool_files)
    rng.shuffle(shuffled)

    tasks: list[dict[str, Any]] = []
    counts = {k: 0 for k in target_counts}
    used_files: set[Path] = set()
    used_answers: set[str] = set()

    categories_order = ["cross_function_trace", "bug_config_diagnosis", "symbol_lookup"]

    for pass_round in range(3):
        for p in shuffled:
            if all(counts[k] >= target_counts[k] for k in target_counts):
                break
            if pass_round == 0 and p.resolve() in used_files:
                continue
            parsed = _safe_read_parse(p)
            if parsed is None:
                continue
            src, tree = parsed

            needed = [c for c in categories_order if counts[c] < target_counts.get(c, 0)]
            if not needed:
                break

            placed = False
            for cat in needed:
                if cat == "cross_function_trace":
                    cands = _extract_cross_function_trace_candidates(p, src, tree)
                elif cat == "bug_config_diagnosis":
                    cands = _extract_bug_config_candidates(p, src, tree)
                    cands.sort(
                        key=lambda x: (
                            (0 if x["subtype"] != "injected_bug_localization" else 1)
                            if counts[cat] % 2 == 0
                            else (0 if x["subtype"] == "injected_bug_localization" else 1)
                        )
                    )
                else:
                    cands = _extract_symbol_lookup_candidates(p, src, tree)

                for cand in cands:
                    ans = cand["answer"]
                    if pass_round == 0 and ans in used_answers:
                        continue

                    mod_src = src
                    mod_tree = tree
                    query_text = cand["query"]

                    if cand["subtype"] == "injected_bug_localization":
                        variant = counts[cat]
                        injected = _inject_bug_into_source(src, ans, variant)
                        if injected is None:
                            continue
                        mod_src = injected
                        try:
                            mod_tree = ast.parse(mod_src)
                        except Exception:
                            continue
                        if variant % 2 == 1:
                            query_text = (
                                f"\n\nQuestion: Bug diagnosis in `{p.name}`: one function in the source code "
                                f"above unconditionally initializes an empty list `[]` and indexes `[0]` on it, "
                                f"causing an `IndexError`. Which exact function name contains this bug? "
                                f"Output ONLY the function name.\nAnswer:"
                            )

                    t_lineno = int(cand["target_lineno"])
                    target_node = None
                    for n in mod_tree.body:
                        s = getattr(n, "lineno", 1)
                        e = getattr(n, "end_lineno", s)
                        if s <= t_lineno <= e:
                            target_node = n
                            break
                    if target_node is None:
                        continue

                    req_snips: tuple[str, ...] = ()
                    if "req_funcs" in cand:
                        fn_a, fn_b = cand["req_funcs"].split(",")
                        req_snips = (f"def {fn_a}(", f"def {fn_b}(")

                    prefix_text = _extract_target_and_trailing_slice(
                        p,
                        mod_src,
                        mod_tree,
                        target_node,
                        extra_pool,
                        min_tokens=min_tokens,
                        max_tokens=max_tokens,
                        min_tail_tokens=min_tail_tokens,
                        forbidden_answer=ans,
                        required_snippets=req_snips,
                        tokenizer=tokenizer,
                        rng=rng,
                    )
                    if prefix_text is None:
                        continue

                    if "req_funcs" in cand:
                        fn_a, fn_b = cand["req_funcs"].split(",")
                        if f"def {fn_a}(" not in prefix_text or f"def {fn_b}(" not in prefix_text:
                            continue

                    if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(ans)}(?![A-Za-z0-9_])", prefix_text):
                        continue

                    counts[cat] += 1
                    used_files.add(p.resolve())
                    used_answers.add(ans)
                    tasks.append({
                        "prompt_id": f"v226_{cat}_{counts[cat]:03d}",
                        "category": cat,
                        "subtype": cand["subtype"],
                        "source_file": str(p),
                        "prefix_text": prefix_text,
                        "query_text": query_text,
                        "expected_answer": ans,
                        "approx_tokens": _count_tokens(prefix_text, tokenizer),
                    })
                    placed = True
                    break
                if placed:
                    break

    if include_docstring_qa:
        doc_extra: list[dict[str, Any]] = []
        for p in shuffled:
            parsed = _safe_read_parse(p)
            if parsed is None:
                continue
            src, tree = parsed
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    doc = ast.get_docstring(node)
                    if doc and len(doc) >= 120 and not node.name.startswith("__"):
                        first_sent = doc.strip().splitlines()[0].strip()
                        if 25 <= len(first_sent) <= 110 and "`" not in first_sent and first_sent.count('"') == 0:
                            prefix_text = _extract_target_and_trailing_slice(
                                p,
                                src,
                                tree,
                                node,
                                extra_pool,
                                min_tokens=min_tokens,
                                max_tokens=max_tokens,
                                min_tail_tokens=min_tail_tokens,
                                forbidden_answer=node.name,
                                tokenizer=tokenizer,
                                rng=rng,
                            )
                            if prefix_text is not None and first_sent in prefix_text:
                                doc_extra.append({
                                    "prompt_id": f"v226_doc_{len(doc_extra) + 1:03d}",
                                    "category": "doc_comprehension",
                                    "subtype": "docstring_owner",
                                    "source_file": str(p),
                                    "prefix_text": prefix_text,
                                    "query_text": (
                                        f"\n\nQuestion: In module `{p.name}`, which exact class or function "
                                        f'has the docstring summary "{first_sent}"? '
                                        f"Output ONLY the identifier name.\nAnswer:"
                                    ),
                                    "expected_answer": node.name,
                                    "approx_tokens": _count_tokens(prefix_text, tokenizer),
                                })
                                break
            if len(doc_extra) >= 32:
                break
        tasks.extend(doc_extra)

    return tasks


def build_v226_eval_and_train_datasets(
    repo_root: Path,
    *,
    tokenizer: Any | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    """Build strictly disjoint `N=100` eval suite (`1K-4K` tokens) + `N_train` code/doc training suite."""
    eval_files, train_files = _collect_source_pools(repo_root)

    eval_target = {
        "symbol_lookup": 34,
        "cross_function_trace": 33,
        "bug_config_diagnosis": 33,
    }
    eval_tasks = _build_tasks_from_pool(
        eval_files,
        eval_files,
        target_counts=eval_target,
        min_tokens=1100,
        max_tokens=3850,
        min_tail_tokens=200,
        seed=2026226,
        tokenizer=tokenizer,
        include_docstring_qa=False,
    )

    train_target = {
        "symbol_lookup": 56,
        "cross_function_trace": 48,
        "bug_config_diagnosis": 56,
    }
    train_tasks = _build_tasks_from_pool(
        train_files,
        train_files,
        target_counts=train_target,
        min_tokens=480,
        max_tokens=1150,
        min_tail_tokens=120,
        seed=2026999,
        tokenizer=tokenizer,
        include_docstring_qa=True,
    )

    eval_src_set = {Path(t["source_file"]).resolve() for t in eval_tasks}
    train_src_set = {Path(t["source_file"]).resolve() for t in train_tasks}
    assert len(eval_src_set & train_src_set) == 0, "Eval and train source files must be disjoint!"

    return eval_tasks, train_tasks, train_files


def collect_disjoint_code_open_vocab_blocks(
    train_files: list[Path],
    tokenizer: Any,
    *,
    target_tokens: int = 262_144,
    block_len: int = 512,
) -> list[list[int]]:
    """Tokenize strictly disjoint `train_files` into 512-token open-vocab code/doc blocks."""
    blocks: list[list[int]] = []
    buf: list[int] = []
    for p in train_files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) < 500:
            continue
        ids = tokenizer.encode(f"# File: {p.name}\n{txt}\n\n", add_special_tokens=False)
        buf.extend(ids)
        while len(buf) >= block_len:
            blocks.append(buf[:block_len])
            buf = buf[block_len:]
            if len(blocks) * block_len >= target_tokens:
                return blocks
    if blocks and len(blocks) * block_len < target_tokens:
        base = list(blocks)
        idx = 0
        while len(blocks) * block_len < target_tokens:
            blocks.append(base[idx % len(base)])
            idx += 1
    return blocks


# ---------------------------------------------------------------------------
# 3. Code-QA Evaluation & Step B Refinement Helpers
# ---------------------------------------------------------------------------


def _eval_code_qa_prompt(
    model: Any,
    tokenizer: Any,
    cache: Any | None,
    query_ids: list[int],
    expected_answer: str,
    position_offset: int,
    *,
    device: Any,
    swa_past_len: int | None = None,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Evaluate a code QA query with optional mounted KV cache and CUDA-timed first-token latency."""
    import torch
    import torch.nn.functional as F

    q_tensor = torch.tensor([query_ids], dtype=torch.long, device=device)
    q_len = len(query_ids)
    pos_ids = torch.arange(position_offset, position_offset + q_len, dtype=torch.long, device=device).unsqueeze(0)
    cache_pos = torch.arange(position_offset, position_offset + q_len, dtype=torch.long, device=device)

    full_past = position_offset
    swa_past = position_offset if swa_past_len is None else int(swa_past_len)
    attn_mask = (
        _make_hybrid_attention_mask(q_len, full_past, swa_past, device)
        if cache is not None and swa_past != full_past
        else None
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_q0 = time.perf_counter()

    with torch.inference_mode():
        out = model(
            input_ids=q_tensor,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=cache,
            use_cache=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        query_first_tok_ms = (time.perf_counter() - t_q0) * 1000.0

        first_logits = out.logits[0, -1, :].detach().float().cpu().numpy()

        ans_ids = tokenizer.encode(expected_answer, add_special_tokens=False)
        if not ans_ids:
            ans_ids = tokenizer.encode(" " + expected_answer, add_special_tokens=False)
        first_log_probs = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        ans_nll = float(-first_log_probs[ans_ids[0]].item()) if ans_ids else 0.0

        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        gen_ids = [next_tok]
        cur_cache = out.past_key_values
        cur_pos = position_offset + q_len
        cur_full_past = full_past + q_len
        cur_swa_past = swa_past + q_len
        eos_ids = {tokenizer.eos_token_id}
        if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
            if isinstance(model.config.eos_token_id, (list, tuple)):
                eos_ids.update(model.config.eos_token_id)
            else:
                eos_ids.add(int(model.config.eos_token_id))

        for _ in range(max_new_tokens - 1):
            if next_tok in eos_ids:
                break
            nxt_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            p_id = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            c_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            step_mask = (
                _make_hybrid_attention_mask(1, cur_full_past, cur_swa_past, device)
                if cache is not None and swa_past != full_past
                else None
            )
            step = model(
                input_ids=nxt_in,
                attention_mask=step_mask,
                position_ids=p_id,
                cache_position=c_pos,
                past_key_values=cur_cache,
                use_cache=True,
            )
            next_tok = int(torch.argmax(step.logits[0, -1, :]).item())
            gen_ids.append(next_tok)
            cur_cache = step.past_key_values
            cur_pos += 1
            cur_full_past += 1
            cur_swa_past += 1

    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    matched = check_code_qa_match(pred_text, expected_answer)
    return {
        "prediction": pred_text,
        "expected": expected_answer,
        "exact_match": matched,
        "answer_first_tok_nll": ans_nll,
        "first_logits": first_logits,
        "query_first_tok_ms": query_first_tok_ms,
    }


def _summarize_code_qa_arm(
    records: list[dict[str, Any]],
    oracle_logits: list[np.ndarray],
    oracle_acc: float,
    *,
    cosines_k: list[float] | None = None,
    cosines_v: list[float] | None = None,
    mount_ms_list: list[float] | None = None,
    seam_ms_list: list[float] | None = None,
    ttft_ms_list: list[float] | None = None,
    payload_bytes_list: list[int] | None = None,
    native_kv_bytes_list: list[int] | None = None,
) -> dict[str, Any]:
    n = max(len(records), 1)
    hits = sum(1 for r in records if r["exact_match"])
    acc = hits / n
    pct_native = (acc / oracle_acc * 100.0) if oracle_acc > 0 else 0.0

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("symbol_lookup", "cross_function_trace", "bug_config_diagnosis"):
        sub = [r for r in records if r["category"] == cat]
        sub_hits = sum(1 for r in sub if r["exact_match"])
        by_cat[cat] = {
            "hits": sub_hits,
            "total": len(sub),
            "accuracy_pct": round(100.0 * sub_hits / max(len(sub), 1), 2),
        }

    kls = [compute_logit_kl(oracle_logits[i], records[i]["first_logits"]) for i in range(len(records))]
    nlls = [float(r["answer_first_tok_nll"]) for r in records]

    out: dict[str, Any] = {
        "n_prompts": len(records),
        "exact_hits": hits,
        "accuracy_pct": round(acc * 100.0, 2),
        "pct_of_oracle": round(pct_native, 2),
        "by_category": by_cat,
        "mean_answer_nll": round(float(np.mean(nlls)), 4),
        "mean_kl_vs_oracle": round(float(np.mean(kls)), 4),
    }
    if cosines_k:
        out["mean_prerope_k_cosine"] = round(float(np.mean(cosines_k)), 4)
    if cosines_v:
        out["mean_prerope_v_cosine"] = round(float(np.mean(cosines_v)), 4)
    if mount_ms_list:
        out["mean_mount_ms"] = round(float(np.mean(mount_ms_list)), 3)
    if seam_ms_list:
        out["mean_seam_warmup_ms"] = round(float(np.mean(seam_ms_list)), 3)
    if ttft_ms_list:
        out["mean_ttft_ms"] = round(float(np.mean(ttft_ms_list)), 3)
        out["median_ttft_ms"] = round(float(np.median(ttft_ms_list)), 3)
        buckets: dict[str, list[float]] = {"1K_2K": [], "2K_3K": [], "3K_4K": []}
        for r, ms in zip(records, ttft_ms_list):
            pt = int(r.get("prefix_tokens", 0))
            if pt < 2048:
                buckets["1K_2K"].append(ms)
            elif pt < 3072:
                buckets["2K_3K"].append(ms)
            else:
                buckets["3K_4K"].append(ms)
        out["ttft_by_length_ms"] = {
            k: round(float(np.mean(v)), 3) if v else None for k, v in buckets.items()
        }
    if payload_bytes_list:
        out["mean_kvlight_kib"] = round(float(np.mean(payload_bytes_list)) / 1024.0, 2)
    if native_kv_bytes_list and payload_bytes_list:
        ratios = [n_b / max(p_b, 1) for n_b, p_b in zip(native_kv_bytes_list, payload_bytes_list)]
        out["mean_vs_native_e2b_kv_ratio"] = round(float(np.mean(ratios)), 2)
    return out


def _eval_kvlight_code_qa(
    *,
    tag: str,
    target_model: Any,
    target_tok: Any,
    target_adapter: Gemma4KVSharingSpliceAdapter,
    target_global_layers: tuple[int, ...],
    donor_spoke: Any,
    target_spoke: Any,
    eval_tasks: list[dict[str, Any]],
    eval_prefix_ids: list[list[int]],
    eval_query_ids: list[list[int]],
    donor_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    oracle_logits: list[np.ndarray],
    oracle_acc: float,
    seam_tokens: int,
    quantize_3bit: bool,
    device: Any,
) -> dict[str, Any]:
    import torch

    records: list[dict[str, Any]] = []
    cos_k_list: list[float] = []
    cos_v_list: list[float] = []
    mount_ms_list: list[float] = []
    seam_ms_list: list[float] = []
    ttft_ms_list: list[float] = []
    bytes_list: list[int] = []
    native_kv_bytes_list: list[int] = []

    tm = _get_text_model(target_model)
    tc = tm.config
    # transformers heterogeneity configs raise on per-layer attrs; use the spoke config (global-layer native dims)
    e2b_h_kv = int(target_spoke.config.num_kv_heads)
    e2b_d_head = int(target_spoke.config.head_dim)

    if eval_tasks:
        _wt, _, _ = _transfer_prerope_mlp_eval(
            donor_eval_prerope[0], donor_spoke, target_spoke, quantize_3bit=quantize_3bit, device=device
        )
        _wc, _ = _build_hybrid_global_seam_cache(
            target_model,
            target_adapter,
            target_global_layers,
            eval_prefix_ids[0],
            _wt,
            seam_tokens=seam_tokens,
            device=device,
        )
        del _wt, _wc

    for pi, task in enumerate(eval_tasks):
        p_ids = eval_prefix_ids[pi]
        q_ids = eval_query_ids[pi]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_mount0 = time.perf_counter()
        transferred, _, p_bytes = _transfer_prerope_mlp_eval(
            donor_eval_prerope[pi],
            donor_spoke,
            target_spoke,
            quantize_3bit=quantize_3bit,
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_seam0 = time.perf_counter()
        mount_ms = (t_seam0 - t_mount0) * 1000.0

        cache, pos_off = _build_hybrid_global_seam_cache(
            target_model,
            target_adapter,
            target_global_layers,
            p_ids,
            transferred,
            seam_tokens=seam_tokens,
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seam_ms = (time.perf_counter() - t_seam0) * 1000.0

        for li in target_global_layers:
            cos_k_list.append(_cosine_fidelity(transferred[li][0], target_eval_prerope[pi][li][0]))
            cos_v_list.append(_cosine_fidelity(transferred[li][1], target_eval_prerope[pi][li][1]))

        rec = _eval_code_qa_prompt(
            target_model,
            target_tok,
            cache,
            q_ids,
            task["expected_answer"],
            pos_off,
            device=device,
            swa_past_len=min(seam_tokens, len(p_ids)),
        )
        rec["prompt_id"] = task["prompt_id"]
        rec["category"] = task["category"]
        rec["subtype"] = task["subtype"]
        rec["prefix_tokens"] = len(p_ids)
        records.append(rec)

        mount_ms_list.append(mount_ms)
        seam_ms_list.append(seam_ms)
        ttft_ms_list.append(mount_ms + seam_ms + rec["query_first_tok_ms"])
        bytes_list.append(p_bytes)
        native_kv_bytes_list.append(len(target_global_layers) * len(p_ids) * e2b_h_kv * e2b_d_head * 2 * 2)

        del cache
        if (pi + 1) % 25 == 0:
            hits_so_far = sum(1 for r in records if r["exact_match"])
            _log(f"  [{tag}] {pi + 1}/{len(eval_tasks)} -> {hits_so_far}/{pi + 1} EM")

    summary = _summarize_code_qa_arm(
        records,
        oracle_logits,
        oracle_acc,
        cosines_k=cos_k_list,
        cosines_v=cos_v_list,
        mount_ms_list=mount_ms_list,
        seam_ms_list=seam_ms_list,
        ttft_ms_list=ttft_ms_list,
        payload_bytes_list=bytes_list,
        native_kv_bytes_list=native_kv_bytes_list,
    )
    summary["sample_predictions"] = [
        {
            "prompt_id": r["prompt_id"],
            "category": r["category"],
            "subtype": r["subtype"],
            "prefix_tokens": r["prefix_tokens"],
            "expected": r["expected"],
            "prediction": r["prediction"],
            "exact_match": r["exact_match"],
        }
        for r in records[:3] + records[34:37] + records[67:70]
    ]
    return summary


def _eval_v223_regression_gate(
    *,
    tag: str,
    target_model: Any,
    target_tok: Any,
    target_adapter: Gemma4KVSharingSpliceAdapter,
    target_global_layers: tuple[int, ...],
    donor_spoke: Any,
    target_spoke: Any,
    reg_prompts: list[dict[str, Any]],
    reg_prefix_ids: list[list[int]],
    reg_query_ids: list[list[int]],
    donor_reg_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    seam_tokens: int,
    quantize_3bit: bool,
    device: Any,
) -> dict[str, Any]:
    """Evaluate `v2.2.3` N=50 1-hop/2-hop regression gate using `v220`'s exact prompt scorer."""
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import _eval_prompt_with_cache as _v220_eval

    records: list[dict[str, Any]] = []
    for pi, pr in enumerate(reg_prompts):
        transferred, _, _ = _transfer_prerope_mlp_eval(
            donor_reg_prerope[pi], donor_spoke, target_spoke, quantize_3bit=quantize_3bit, device=device
        )
        cache, pos_off = _build_hybrid_global_seam_cache(
            target_model,
            target_adapter,
            target_global_layers,
            reg_prefix_ids[pi],
            transferred,
            seam_tokens=seam_tokens,
            device=device,
        )
        rec = _v220_eval(
            target_model,
            target_tok,
            cache,
            reg_query_ids[pi],
            pr["expected_answer"],
            pos_off,
            device=device,
            swa_past_len=min(seam_tokens, len(reg_prefix_ids[pi])),
        )
        rec["hop_type"] = pr["hop_type"]
        records.append(rec)
        del cache

    n_total = len(records)
    hits_total = sum(1 for r in records if r["exact_match"])
    r1 = [r for r in records if r["hop_type"] == "1hop"]
    r2 = [r for r in records if r["hop_type"] == "2hop"]
    h1 = sum(1 for r in r1 if r["exact_match"])
    h2 = sum(1 for r in r2 if r["exact_match"])
    acc_pct = round(100.0 * hits_total / max(n_total, 1), 2)
    _log(
        f"  [Regression {tag}] {hits_total}/{n_total} ({acc_pct:.1f}%) | "
        f"1hop {h1}/{len(r1)} ({100.0 * h1 / max(len(r1), 1):.1f}%), "
        f"2hop {h2}/{len(r2)} ({100.0 * h2 / max(len(r2), 1):.1f}%)"
    )
    return {
        "n_prompts": n_total,
        "exact_hits": hits_total,
        "accuracy_pct": acc_pct,
        "1hop_pct": round(100.0 * h1 / max(len(r1), 1), 2),
        "2hop_pct": round(100.0 * h2 / max(len(r2), 1), 2),
        "passed_ge_95pct": acc_pct >= 95.0,
    }


def refine_spokes_code_semantic_kl_splice(
    *,
    target_model: Any,
    target_adapter: Gemma4KVSharingSpliceAdapter,
    donor_globals: tuple[int, ...],
    target_globals: tuple[int, ...],
    donor_spoke: Any,
    target_spoke: Any,
    cal_prefix_ids: list[list[int]],
    cal_query_ids: list[list[int]],
    cal_answer_ids: list[list[int]],
    donor_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]],
    target_seam_swa: list[tuple[int, dict[int, tuple[np.ndarray, np.ndarray]]]],
    donor_ov_k_mm: np.memmap,
    donor_ov_v_mm: np.memmap,
    target_ov_k_mm: np.memmap,
    target_ov_v_mm: np.memmap,
    total_steps: int,
    bf16_steps: int,
    grad_accum: int,
    lr: float,
    answer_kl_weight: float,
    lambda_cos_k: float,
    lambda_cos_v: float,
    device: Any,
    seed: int = 2026226,
) -> dict[str, Any]:
    """Step B: Targeted `L_KL-splice` + QA refinement starting directly from `v2.2.3` checkpoint."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    t0 = time.perf_counter()
    tm = _get_text_model(target_model)
    tc = tm.config
    model_dtype = next(tm.parameters()).dtype
    global_set = set(target_globals)

    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    donor_spoke.to(device).train()
    target_spoke.to(device).train()
    trainable_params = donor_spoke.write_parameters() + target_spoke.read_parameters()
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)

    max_p_len = max(len(p) for p in cal_prefix_ids)
    with torch.no_grad():
        dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=model_dtype, device=device)
        full_pos_all = torch.arange(0, max_p_len, dtype=torch.long, device=device).unsqueeze(0)
        cos_all, sin_all = tm.rotary_emb(dummy_h, full_pos_all, "full_attention")
        cos_all = cos_all[0].detach().float()
        sin_all = sin_all[0].detach().float()

    rng = np.random.default_rng(seed)
    n_seqs = len(cal_prefix_ids)
    order: list[int] = []

    def _next_idx() -> int:
        nonlocal order
        if not order:
            order = rng.permutation(n_seqs).tolist()
        return order.pop()

    n_ov_tok = int(donor_ov_k_mm.shape[0])
    history: list[dict[str, float]] = []
    nan_count = 0

    for step in range(1, total_steps + 1):
        if step <= 12:
            cur_lr = lr * (step / 12.0)
        else:
            prog = (step - 12) / max(total_steps - 12, 1)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        in_qat_phase = step > bf16_steps
        optimizer.zero_grad(set_to_none=True)
        step_ans_kl = 0.0
        step_all_kl = 0.0
        step_cos_k = 0.0
        step_cos_v = 0.0

        for mb in range(grad_accum):
            si = _next_idx()
            p_ids = cal_prefix_ids[si]
            q_ids = cal_query_ids[si]
            a_ids = cal_answer_ids[si]
            c_ids = q_ids + a_ids[:-1] if len(a_ids) > 1 else list(q_ids)
            l_p = len(p_ids)
            l_q = len(q_ids)
            l_c = len(c_ids)
            seam, swa_map = target_seam_swa[si]

            full_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                nat_out = target_model(input_ids=full_t, use_cache=False)
                teacher_probs = F.softmax(nat_out.logits[0, l_p : l_p + l_c, :].float(), dim=-1)
                del nat_out

            use_3bit = in_qat_phase and (mb != 0)
            donor_t = {
                li: (
                    torch.from_numpy(donor_cal_prerope[si][li][0].astype(np.float32)).to(device),
                    torch.from_numpy(donor_cal_prerope[si][li][1].astype(np.float32)).to(device),
                )
                for li in donor_globals
            }
            can_bands = donor_spoke.write_to_canonical(donor_t, quantize_3bit_ste=use_3bit)
            tgt_hat = target_spoke.read_from_canonical(can_bands)

            cos_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
            ck_mb = 0.0
            cv_mb = 0.0
            for li in target_globals:
                k_hat, v_hat = tgt_hat[li]
                k_ref = torch.from_numpy(target_cal_prerope[si][li][0].astype(np.float32)).to(device)
                v_ref = torch.from_numpy(target_cal_prerope[si][li][1].astype(np.float32)).to(device)
                cos_k = F.cosine_similarity(k_hat.reshape(l_p, -1), k_ref.reshape(l_p, -1), dim=-1).mean()
                cos_v = F.cosine_similarity(v_hat.reshape(l_p, -1), v_ref.reshape(l_p, -1), dim=-1).mean()
                cos_loss_acc = cos_loss_acc + lambda_cos_k * (1.0 - cos_k) + lambda_cos_v * (1.0 - cos_v)
                ck_mb += float(cos_k.item())
                cv_mb += float(cos_v.item())
            cos_loss = cos_loss_acc / float(len(target_globals))

            phys_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            cos_p = cos_all[:l_p]
            sin_p = sin_all[:l_p]
            for li in target_adapter.plan.physical_layer_indices:
                if li in global_set:
                    k_hat, v_hat = tgt_hat[li]
                    k_post = _apply_proportional_rope_torch(k_hat, cos_p, sin_p, sign=+1.0)
                    phys_kv[li] = (
                        k_post.permute(1, 0, 2).unsqueeze(0).to(model_dtype),
                        v_hat.permute(1, 0, 2).unsqueeze(0).to(model_dtype),
                    )
                else:
                    phys_kv[li] = (
                        torch.from_numpy(swa_map[li][0]).to(device=device, dtype=model_dtype),
                        torch.from_numpy(swa_map[li][1]).to(device=device, dtype=model_dtype),
                    )
            hybrid_cache, _ = target_adapter.build_dynamic_cache(phys_kv, cache_cls=DynamicCache, config=tc)

            c_t = torch.tensor([c_ids], dtype=torch.long, device=device)
            pos_ids = torch.arange(l_p, l_p + l_c, dtype=torch.long, device=device).unsqueeze(0)
            c_pos = torch.arange(l_p, l_p + l_c, dtype=torch.long, device=device)
            attn_mask = _make_hybrid_attention_mask(l_c, l_p, seam, device)
            spliced_out = target_model(
                input_ids=c_t,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache_position=c_pos,
                past_key_values=hybrid_cache,
                use_cache=True,
            )
            spliced_log_probs = F.log_softmax(spliced_out.logits[0].float(), dim=-1)
            tok_kl = F.kl_div(spliced_log_probs, teacher_probs, reduction="none").sum(dim=-1)
            ans_start = max(0, l_q - 1)
            weights = torch.ones(l_c, device=device, dtype=torch.float32)
            weights[ans_start:] = float(answer_kl_weight)
            kl_loss = (tok_kl * weights).sum() / weights.sum()

            ans_target_t = torch.tensor(a_ids, dtype=torch.long, device=device)
            ans_ce = F.nll_loss(spliced_log_probs[ans_start : ans_start + len(a_ids)], ans_target_t)

            ans_kl_val = float(tok_kl[ans_start:].mean().item())
            all_kl_val = float(tok_kl.mean().item())
            if not math.isfinite(ans_kl_val) or not math.isfinite(all_kl_val):
                nan_count += 1
                raise FloatingPointError(f"Non-finite KL detected at step {step}")

            loss = (kl_loss + 0.15 * ans_ce + cos_loss) / float(grad_accum)
            loss.backward()

            step_ans_kl += ans_kl_val / float(grad_accum)
            step_all_kl += all_kl_val / float(grad_accum)
            step_cos_k += (ck_mb / float(len(target_globals))) / float(grad_accum)
            step_cos_v += (cv_mb / float(len(target_globals))) / float(grad_accum)

            del spliced_out, hybrid_cache, phys_kv, teacher_probs, spliced_log_probs, tok_kl

        if n_ov_tok >= 512:
            ov_bs = 1024
            st1 = int(rng.integers(0, max(1, n_ov_tok - 512 + 1)))
            st2 = int(rng.integers(0, max(1, n_ov_tok - 512 + 1)))
            d_k_sl = np.concatenate([np.asarray(donor_ov_k_mm[st1 : st1 + 512]), np.asarray(donor_ov_k_mm[st2 : st2 + 512])], axis=0)
            d_v_sl = np.concatenate([np.asarray(donor_ov_v_mm[st1 : st1 + 512]), np.asarray(donor_ov_v_mm[st2 : st2 + 512])], axis=0)
            t_k_sl = np.concatenate([np.asarray(target_ov_k_mm[st1 : st1 + 512]), np.asarray(target_ov_k_mm[st2 : st2 + 512])], axis=0)
            t_v_sl = np.concatenate([np.asarray(target_ov_v_mm[st1 : st1 + 512]), np.asarray(target_ov_v_mm[st2 : st2 + 512])], axis=0)

            ov_d = {
                li: (
                    torch.from_numpy(d_k_sl[:, idx]).float().to(device),
                    torch.from_numpy(d_v_sl[:, idx]).float().to(device),
                )
                for idx, li in enumerate(donor_globals)
            }
            ov_can = donor_spoke.write_to_canonical(ov_d, quantize_3bit_ste=in_qat_phase)
            ov_hat = target_spoke.read_from_canonical(ov_can)
            ov_loss = torch.zeros((), device=device, dtype=torch.float32)
            for idx, li in enumerate(target_globals):
                kh, vh = ov_hat[li]
                kr = torch.from_numpy(t_k_sl[:, idx]).float().to(device)
                vr = torch.from_numpy(t_v_sl[:, idx]).float().to(device)
                ck_o = 1.0 - F.cosine_similarity(kh.reshape(ov_bs, -1), kr.reshape(ov_bs, -1), dim=-1).mean()
                cv_o = 1.0 - F.cosine_similarity(vh.reshape(ov_bs, -1), vr.reshape(ov_bs, -1), dim=-1).mean()
                mv_o = F.mse_loss(vh, vr) / (vr.var() + 1e-5)
                ov_loss = ov_loss + 0.5 * (lambda_cos_k * ck_o + lambda_cos_v * cv_o) + 0.5 * mv_o
            (ov_loss / float(len(target_globals))).backward()

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step == 1 or step % 30 == 0 or step == bf16_steps or step == total_steps:
            phase_tag = "3bit-STE" if in_qat_phase else "BF16"
            _log(
                f"  [Step B Refine] step {step:3d}/{total_steps} ({phase_tag}) | "
                f"ans_KL={step_ans_kl:.4f} | all_KL={step_all_kl:.4f} | "
                f"cosK={step_cos_k:.4f} cosV={step_cos_v:.4f} | lr={cur_lr:.2e} | elapsed={time.perf_counter() - t0:.1f}s"
            )
            history.append({
                "step": float(step),
                "ans_kl": round(step_ans_kl, 4),
                "all_kl": round(step_all_kl, 4),
                "cos_k": round(step_cos_k, 4),
                "cos_v": round(step_cos_v, 4),
                "lr": round(cur_lr, 6),
            })

    donor_spoke.eval()
    target_spoke.eval()
    return {
        "total_steps": total_steps,
        "bf16_steps": bf16_steps,
        "qat_steps": max(0, total_steps - bf16_steps),
        "grad_accum": grad_accum,
        "lr": lr,
        "answer_kl_weight": answer_kl_weight,
        "lambda_cos_k": lambda_cos_k,
        "lambda_cos_v": lambda_cos_v,
        "nan_count": nan_count,
        "final_ans_kl": round(history[-1]["ans_kl"], 4) if history else 0.0,
        "final_all_kl": round(history[-1]["all_kl"], 4) if history else 0.0,
        "final_train_cos_k": round(history[-1]["cos_k"], 4) if history else 0.0,
        "final_train_cos_v": round(history[-1]["cos_v"], 4) if history else 0.0,
        "train_time_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }


# ---------------------------------------------------------------------------
# 4. CPU Unit Test Mode (0.00 CU)
# ---------------------------------------------------------------------------


def run_cpu_unit_test(v223_checkpoint: Path | None) -> dict[str, Any]:
    """Verify N=100 real-world code QA dataset, zero leakage, verifier, and `.kvlight` roundtrip on CPU."""
    import torch

    t0 = time.perf_counter()
    _log("=== KVHawk v2.2.6 CPU Unit Test & Dataset Verification ===")

    assert check_code_qa_match("my_helper_fn", "my_helper_fn")
    assert check_code_qa_match("`my_helper_fn()`", "my_helper_fn")
    assert check_code_qa_match("The function is `ValueError`.", "ValueError")
    assert not check_code_qa_match("my_helper_fn_v2", "my_helper_fn")
    assert not check_code_qa_match("10240", "1024")
    assert check_code_qa_match("4096", "4096")

    eval_tasks, train_tasks, _ = build_v226_eval_and_train_datasets(_REPO_ROOT)
    assert len(eval_tasks) == 100, f"Expected 100 eval tasks, got {len(eval_tasks)}"
    cat_counts = {
        cat: sum(1 for t in eval_tasks if t["category"] == cat)
        for cat in ("symbol_lookup", "cross_function_trace", "bug_config_diagnosis")
    }
    tok_lens = [t["approx_tokens"] for t in eval_tasks]
    _log(f"Eval N={len(eval_tasks)} category counts: {cat_counts}")
    _log(f"Eval approx token range: min={min(tok_lens)}, median={int(np.median(tok_lens))}, max={max(tok_lens)}")
    assert min(tok_lens) >= 1000 and max(tok_lens) <= 4096, f"Token range violation: {min(tok_lens)}..{max(tok_lens)}"

    eval_srcs = {Path(t["source_file"]).resolve() for t in eval_tasks}
    train_srcs = {Path(t["source_file"]).resolve() for t in train_tasks}
    assert len(eval_srcs & train_srcs) == 0, "Leakage between eval and train files!"
    for t in eval_tasks:
        ans = t["expected_answer"]
        tail = t["prefix_text"][-600:]
        assert not re.search(rf"(?<![A-Za-z0-9_]){re.escape(ans)}(?![A-Za-z0-9_])", tail), (
            f"Answer {ans!r} leaked into seam tail of {t['prompt_id']}"
        )

    _log(f"Disjoint train suite: {len(train_tasks)} tasks across {len(train_srcs)} files (eval files={len(eval_srcs)}, overlap=0)")

    ckpt_audit: dict[str, Any] = {}
    if v223_checkpoint is not None and v223_checkpoint.exists():
        ckpt = torch.load(v223_checkpoint, map_location="cpu", weights_only=False)
        e2b_cfg = CrossBandMLPSpokeConfig.from_dict(ckpt["e2b_kvkey"]["config"])
        e4b_cfg = CrossBandMLPSpokeConfig.from_dict(ckpt["e4b_kvkey"]["config"])
        e2b_spoke = CrossBandResidualMLPSpoke(e2b_cfg)
        e4b_spoke = CrossBandResidualMLPSpoke(e4b_cfg)
        e2b_spoke.load_fp16_state_dict(ckpt["e2b_kvkey"])
        e4b_spoke.load_fp16_state_dict(ckpt["e4b_kvkey"])

        s_probe = 1024
        rng = np.random.default_rng(7)
        dummy_e4b = {
            li: (
                rng.normal(0.0, 0.5, size=(s_probe, e4b_cfg.num_kv_heads, e4b_cfg.head_dim)).astype(np.float32),
                rng.normal(0.0, 0.5, size=(s_probe, e4b_cfg.num_kv_heads, e4b_cfg.head_dim)).astype(np.float32),
            )
            for li in e4b_cfg.global_layer_indices
        }
        _, ms_bf16, bytes_bf16 = _transfer_prerope_mlp_eval(
            dummy_e4b, e4b_spoke, e2b_spoke, quantize_3bit=False, device=torch.device("cpu")
        )
        _, ms_3bit, bytes_3bit = _transfer_prerope_mlp_eval(
            dummy_e4b, e4b_spoke, e2b_spoke, quantize_3bit=True, device=torch.device("cpu")
        )
        ratio = bytes_bf16 / max(bytes_3bit, 1)
        ckpt_audit = {
            "e2b_fp16_mb": e2b_spoke.audit_budget()["fp16_mb"],
            "e4b_fp16_mb": e4b_spoke.audit_budget()["fp16_mb"],
            "probe_s1024_bf16_kib": round(bytes_bf16 / 1024.0, 2),
            "probe_s1024_3bit_kib": round(bytes_3bit / 1024.0, 2),
            "compression_ratio": round(ratio, 2),
            "cpu_bf16_ms": round(ms_bf16, 2),
            "cpu_3bit_ms": round(ms_3bit, 2),
        }
        _log(f"Loaded v2.2.3 checkpoint & verified .kvlight roundtrip: {ckpt_audit}")

    summary = {
        "status": "CPU_UNIT_TEST_PASS",
        "eval_count": len(eval_tasks),
        "eval_categories": cat_counts,
        "eval_approx_tokens": {"min": min(tok_lens), "median": int(np.median(tok_lens)), "max": max(tok_lens)},
        "train_count": len(train_tasks),
        "disjoint_file_overlap": 0,
        "checkpoint_audit": ckpt_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _log(f"CPU_UNIT_TEST_PASS in {summary['elapsed_s']}s")
    return summary


# ---------------------------------------------------------------------------
# 5. Live GPU Runner (Colab L4 / A100)
# ---------------------------------------------------------------------------


def run_live_gpu(
    *,
    e2b_model_id: str,
    e4b_model_id: str,
    v223_checkpoint: Path,
    seam_tokens: int,
    refine_steps: int,
    bf16_steps: int,
    grad_accum: int,
    lr: float,
    answer_kl_weight: float,
    lambda_cos_k: float,
    lambda_cos_v: float,
    open_vocab_tokens: int,
    harvest_batch_size: int,
    mmap_dir: Path,
    output_json: Path,
    output_md: Path,
    checkpoint_path: Path | None,
) -> dict[str, Any]:
    import torch
    from transformers.cache_utils import DynamicCache

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    _log(f"=== KVHawk v2.2.6 Real-World Semantic & Code QA Live GPU Run on {gpu_name} ===")

    ckpt = torch.load(v223_checkpoint, map_location="cpu", weights_only=False)
    e2b_cfg = CrossBandMLPSpokeConfig.from_dict(ckpt["e2b_kvkey"]["config"])
    e4b_cfg = CrossBandMLPSpokeConfig.from_dict(ckpt["e4b_kvkey"]["config"])
    e2b_spoke = CrossBandResidualMLPSpoke(e2b_cfg)
    e4b_spoke = CrossBandResidualMLPSpoke(e4b_cfg)
    e2b_spoke.load_fp16_state_dict(ckpt["e2b_kvkey"])
    e4b_spoke.load_fp16_state_dict(ckpt["e4b_kvkey"])
    e2b_spoke.to(device).eval()
    e4b_spoke.to(device).eval()
    _log(
        f"Loaded v2.2.3 spokes from {v223_checkpoint}: "
        f"E2B={e2b_spoke.audit_budget()['fp16_mb']} MB, E4B={e4b_spoke.audit_budget()['fp16_mb']} MB"
    )

    model_e4b, tok_e4b, adapter_e4b, meta_e4b = _load_gemma4_bf16(e4b_model_id, device)
    e4b_globals = tuple(int(x) for x in meta_e4b["physical_global_layers"])
    assert e4b_globals == e4b_cfg.global_layer_indices, f"Global layer mismatch: {e4b_globals} vs {e4b_cfg.global_layer_indices}"
    torch.cuda.reset_peak_memory_stats(device)

    eval_tasks, train_code_tasks, train_files = build_v226_eval_and_train_datasets(_REPO_ROOT, tokenizer=tok_e4b)
    assert len(eval_tasks) == 100, f"Expected N=100 eval tasks, got {len(eval_tasks)}"

    eval_prefix_ids: list[list[int]] = []
    eval_query_ids: list[list[int]] = []
    for task in eval_tasks:
        p_ids, q_ids = _format_gemma4_prefix_and_query(tok_e4b, task["prefix_text"], task["query_text"])
        assert 1024 <= len(p_ids) <= 4096, f"{task['prompt_id']} prefix len {len(p_ids)} out of [1024, 4096]"
        task["exact_prefix_tokens"] = len(p_ids)
        eval_prefix_ids.append(p_ids)
        eval_query_ids.append(q_ids)
    _log(
        f"[Phase 1] Tokenized N=100 Code QA eval prefixes: "
        f"min={min(len(x) for x in eval_prefix_ids)}, "
        f"median={int(np.median([len(x) for x in eval_prefix_ids]))}, "
        f"max={max(len(x) for x in eval_prefix_ids)} tokens"
    )

    replay_items = build_mixed_multihop_corpus(64)
    cal_prefix_ids: list[list[int]] = []
    cal_query_ids: list[list[int]] = []
    cal_answer_ids: list[list[int]] = []
    for t in train_code_tasks:
        p_ids, q_ids = _format_gemma4_prefix_and_query(tok_e4b, t["prefix_text"], t["query_text"])
        a_ids = tok_e4b.encode(t["expected_answer"], add_special_tokens=False) or tok_e4b.encode(" " + t["expected_answer"], add_special_tokens=False)
        cal_prefix_ids.append(p_ids)
        cal_query_ids.append(q_ids)
        cal_answer_ids.append(a_ids)
    for item in replay_items:
        p_ids, q_ids, a_ids = _format_retrieval_cal_ids(tok_e4b, item)
        cal_prefix_ids.append(p_ids)
        cal_query_ids.append(q_ids)
        cal_answer_ids.append(a_ids)
    _log(f"[Phase 1] Step B train corpus: {len(train_code_tasks)} real Python/doc QA + {len(replay_items)} v2.2.3 multihop replay = {len(cal_prefix_ids)} seqs")

    reg_prompts = build_v223_regression_suite(50)
    reg_prefix_ids: list[list[int]] = []
    reg_query_ids: list[list[int]] = []
    for pr in reg_prompts:
        p_ids, q_ids = _format_gemma4_prefix_and_query(tok_e4b, pr["prefix_text"], pr["query_text"])
        reg_prefix_ids.append(p_ids)
        reg_query_ids.append(q_ids)

    _log("[Phase 1] Harvesting E4B Pre-RoPE KV for N=100 Code QA eval...")
    e4b_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for pi, p_ids in enumerate(eval_prefix_ids):
        pr, _ = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, torch.tensor([p_ids], dtype=torch.long, device=device))
        e4b_eval_prerope.append(pr)
        if (pi + 1) % 25 == 0:
            _log(f"  [E4B eval harvest] {pi + 1}/{len(eval_prefix_ids)}")

    _log(f"[Phase 1] Harvesting E4B Pre-RoPE KV for {len(cal_prefix_ids)} Step B train seqs...")
    e4b_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for si, p_ids in enumerate(cal_prefix_ids):
        pr, _ = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, torch.tensor([p_ids], dtype=torch.long, device=device))
        e4b_cal_prerope.append(pr)
        if (si + 1) % 64 == 0 or si + 1 == len(cal_prefix_ids):
            _log(f"  [E4B train harvest] {si + 1}/{len(cal_prefix_ids)}")

    _log("[Phase 1] Harvesting E4B Pre-RoPE KV for N=50 v2.2.3 regression suite...")
    e4b_reg_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for p_ids in reg_prefix_ids:
        pr, _ = _extract_global_prerope_kv(model_e4b, adapter_e4b, e4b_globals, torch.tensor([p_ids], dtype=torch.long, device=device))
        e4b_reg_prerope.append(pr)

    _log(f"[Phase 1] Harvesting >= {open_vocab_tokens:,} disjoint open-vocab code tokens on E4B...")
    ov_blocks = collect_disjoint_code_open_vocab_blocks(train_files, tok_e4b, target_tokens=open_vocab_tokens, block_len=512)
    e4b_ov_k_mm, e4b_ov_v_mm, total_ov_tokens, _, _ = harvest_blocks_to_memmap(
        model=model_e4b,
        global_layers=e4b_globals,
        blocks=ov_blocks,
        mmap_dir=mmap_dir,
        prefix="e4b",
        batch_size=harvest_batch_size,
        device=device,
    )
    e4b_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    del model_e4b
    gc.collect()
    torch.cuda.empty_cache()

    model_e2b, tok_e2b, adapter_e2b, meta_e2b = _load_gemma4_bf16(e2b_model_id, device)
    e2b_globals = tuple(int(x) for x in meta_e2b["physical_global_layers"])
    assert e2b_globals == e2b_cfg.global_layer_indices, f"Global layer mismatch: {e2b_globals} vs {e2b_cfg.global_layer_indices}"
    torch.cuda.reset_peak_memory_stats(device)

    _log("[Phase 2] Harvesting E2B Pre-RoPE KV for N=100 Code QA eval (for exact cosK/cosV)...")
    e2b_eval_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for p_ids in eval_prefix_ids:
        pr, _ = _extract_global_prerope_kv(model_e2b, adapter_e2b, e2b_globals, torch.tensor([p_ids], dtype=torch.long, device=device))
        e2b_eval_prerope.append(pr)

    _log(f"[Phase 2] Harvesting E2B Pre-RoPE KV for {len(cal_prefix_ids)} Step B train seqs + SWA local seams...")
    e2b_cal_prerope: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for p_ids in cal_prefix_ids:
        pr, _ = _extract_global_prerope_kv(model_e2b, adapter_e2b, e2b_globals, torch.tensor([p_ids], dtype=torch.long, device=device))
        e2b_cal_prerope.append(pr)
    e2b_seam_swa = _harvest_seam_swa_states(model_e2b, adapter_e2b, e2b_globals, cal_prefix_ids, seam_tokens, device)

    _log(f"[Phase 2] Harvesting >= {open_vocab_tokens:,} disjoint open-vocab code tokens on E2B...")
    e2b_ov_k_mm, e2b_ov_v_mm, _, _, _ = harvest_blocks_to_memmap(
        model=model_e2b,
        global_layers=e2b_globals,
        blocks=ov_blocks,
        mmap_dir=mmap_dir,
        prefix="e2b",
        batch_size=harvest_batch_size,
        device=device,
    )

    _log("[Step A] Evaluating Oracle (E2B full native prefill) on N=100 Code QA...")
    _wp = torch.tensor([eval_prefix_ids[0]], dtype=torch.long, device=device)
    _wc = DynamicCache(config=_get_text_model(model_e2b).config)
    with torch.inference_mode():
        _ = model_e2b(input_ids=_wp, past_key_values=_wc, use_cache=True)
    del _wp, _wc

    oracle_records: list[dict[str, Any]] = []
    oracle_logits: list[np.ndarray] = []
    oracle_ttft_ms: list[float] = []
    for pi, task in enumerate(eval_tasks):
        p_ids = eval_prefix_ids[pi]
        q_ids = eval_query_ids[pi]
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        nat_cache = DynamicCache(config=_get_text_model(model_e2b).config)
        torch.cuda.synchronize(device)
        t_pref0 = time.perf_counter()
        with torch.inference_mode():
            out_p = model_e2b(input_ids=p_tensor, past_key_values=nat_cache, use_cache=True)
        torch.cuda.synchronize(device)
        prefill_ms = (time.perf_counter() - t_pref0) * 1000.0

        rec = _eval_code_qa_prompt(
            model_e2b, tok_e2b, out_p.past_key_values, q_ids, task["expected_answer"], len(p_ids), device=device
        )
        rec["prompt_id"] = task["prompt_id"]
        rec["category"] = task["category"]
        rec["subtype"] = task["subtype"]
        rec["prefix_tokens"] = len(p_ids)
        oracle_records.append(rec)
        oracle_logits.append(rec["first_logits"])
        oracle_ttft_ms.append(prefill_ms + rec["query_first_tok_ms"])
        del out_p, nat_cache
        if (pi + 1) % 25 == 0:
            _log(f"  [Oracle E2B] {pi + 1}/100 -> {sum(1 for r in oracle_records if r['exact_match'])}/{pi + 1} EM")

    oracle_acc = sum(1 for r in oracle_records if r["exact_match"]) / len(oracle_records)
    oracle_summary = _summarize_code_qa_arm(
        oracle_records, oracle_logits, oracle_acc, ttft_ms_list=oracle_ttft_ms
    )
    _log(f"[Step A] Oracle E2B: {oracle_summary['accuracy_pct']:.2f}% | by_cat={oracle_summary['by_category']} | mean TTFT={oracle_summary['mean_ttft_ms']:.1f} ms")

    _log("[Step A] Evaluating No-Context (E2B without source file) on N=100 Code QA...")
    nocontext_records: list[dict[str, Any]] = []
    for pi, task in enumerate(eval_tasks):
        _, q_noctx = _format_gemma4_prefix_and_query(tok_e2b, "", task["query_text"].lstrip())
        rec = _eval_code_qa_prompt(
            model_e2b, tok_e2b, None, q_noctx, task["expected_answer"], 0, device=device
        )
        rec["prompt_id"] = task["prompt_id"]
        rec["category"] = task["category"]
        rec["subtype"] = task["subtype"]
        rec["prefix_tokens"] = len(eval_prefix_ids[pi])
        nocontext_records.append(rec)
    nocontext_summary = _summarize_code_qa_arm(nocontext_records, oracle_logits, oracle_acc)
    _log(f"[Step A] No-Context E2B: {nocontext_summary['accuracy_pct']:.2f}% | by_cat={nocontext_summary['by_category']}")

    _log("[Step A] Evaluating Zero-Shot v2.2.3 BF16 .kvlight on N=100 Code QA...")
    zs_bf16_summary = _eval_kvlight_code_qa(
        tag="ZeroShot BF16",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        eval_tasks=eval_tasks,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        oracle_logits=oracle_logits,
        oracle_acc=oracle_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=False,
        device=device,
    )
    _log("[Step A] Evaluating Zero-Shot v2.2.3 3-bit .kvlight on N=100 Code QA...")
    zs_3bit_summary = _eval_kvlight_code_qa(
        tag="ZeroShot 3bit",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        eval_tasks=eval_tasks,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        oracle_logits=oracle_logits,
        oracle_acc=oracle_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=True,
        device=device,
    )
    _log("[Step A] Baseline check on v2.2.3 N=50 1-hop/2-hop suite (Zero-Shot 3-bit)...")
    zs_reg_3bit = _eval_v223_regression_gate(
        tag="ZeroShot 3bit",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        reg_prompts=reg_prompts,
        reg_prefix_ids=reg_prefix_ids,
        reg_query_ids=reg_query_ids,
        donor_reg_prerope=e4b_reg_prerope,
        seam_tokens=seam_tokens,
        quantize_3bit=True,
        device=device,
    )

    _log("[Step B] Running Code/Semantic L_KL-splice + QA refinement pass...")
    refine_stats = refine_spokes_code_semantic_kl_splice(
        target_model=model_e2b,
        target_adapter=adapter_e2b,
        donor_globals=e4b_globals,
        target_globals=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        cal_prefix_ids=cal_prefix_ids,
        cal_query_ids=cal_query_ids,
        cal_answer_ids=cal_answer_ids,
        donor_cal_prerope=e4b_cal_prerope,
        target_cal_prerope=e2b_cal_prerope,
        target_seam_swa=e2b_seam_swa,
        donor_ov_k_mm=e4b_ov_k_mm,
        donor_ov_v_mm=e4b_ov_v_mm,
        target_ov_k_mm=e2b_ov_k_mm,
        target_ov_v_mm=e2b_ov_v_mm,
        total_steps=refine_steps,
        bf16_steps=bf16_steps,
        grad_accum=grad_accum,
        lr=lr,
        answer_kl_weight=answer_kl_weight,
        lambda_cos_k=lambda_cos_k,
        lambda_cos_v=lambda_cos_v,
        device=device,
    )
    del e2b_seam_swa

    _log("[Post-Refine] Evaluating Refined BF16 .kvlight on N=100 Code QA...")
    ref_bf16_summary = _eval_kvlight_code_qa(
        tag="Refined BF16",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        eval_tasks=eval_tasks,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        oracle_logits=oracle_logits,
        oracle_acc=oracle_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=False,
        device=device,
    )
    _log("[Post-Refine] Evaluating Refined 3-bit .kvlight on N=100 Code QA...")
    ref_3bit_summary = _eval_kvlight_code_qa(
        tag="Refined 3bit",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        eval_tasks=eval_tasks,
        eval_prefix_ids=eval_prefix_ids,
        eval_query_ids=eval_query_ids,
        donor_eval_prerope=e4b_eval_prerope,
        target_eval_prerope=e2b_eval_prerope,
        oracle_logits=oracle_logits,
        oracle_acc=oracle_acc,
        seam_tokens=seam_tokens,
        quantize_3bit=True,
        device=device,
    )

    _log("[Post-Refine] Evaluating v2.2.3 N=50 1-hop/2-hop Regression Gate (BF16 & 3-bit)...")
    ref_reg_bf16 = _eval_v223_regression_gate(
        tag="Refined BF16",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        reg_prompts=reg_prompts,
        reg_prefix_ids=reg_prefix_ids,
        reg_query_ids=reg_query_ids,
        donor_reg_prerope=e4b_reg_prerope,
        seam_tokens=seam_tokens,
        quantize_3bit=False,
        device=device,
    )
    ref_reg_3bit = _eval_v223_regression_gate(
        tag="Refined 3bit",
        target_model=model_e2b,
        target_tok=tok_e2b,
        target_adapter=adapter_e2b,
        target_global_layers=e2b_globals,
        donor_spoke=e4b_spoke,
        target_spoke=e2b_spoke,
        reg_prompts=reg_prompts,
        reg_prefix_ids=reg_prefix_ids,
        reg_query_ids=reg_query_ids,
        donor_reg_prerope=e4b_reg_prerope,
        seam_tokens=seam_tokens,
        quantize_3bit=True,
        device=device,
    )
    e2b_peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": "kvhawk.v226_kvkey_crossband_refined/v1.0",
                "base_checkpoint": str(v223_checkpoint),
                "e2b_kvkey": e2b_spoke.export_fp16_state_dict(),
                "e4b_kvkey": e4b_spoke.export_fp16_state_dict(),
            },
            checkpoint_path,
        )
        _log(f"Saved refined FP16 checkpoint -> {checkpoint_path} ({checkpoint_path.stat().st_size / (1024**2):.2f} MB)")

    del e4b_ov_k_mm, e4b_ov_v_mm, e2b_ov_k_mm, e2b_ov_v_mm
    shutil.rmtree(mmap_dir, ignore_errors=True)

    bf16_kib = ref_bf16_summary["mean_kvlight_kib"]
    bit3_kib = ref_3bit_summary["mean_kvlight_kib"]
    kvlight_ratio = round(bf16_kib / max(bit3_kib, 1e-6), 2)
    ttft_speedup_bf16 = round(oracle_summary["mean_ttft_ms"] / max(ref_bf16_summary["mean_ttft_ms"], 1e-6), 2)
    ttft_speedup_3bit = round(oracle_summary["mean_ttft_ms"] / max(ref_3bit_summary["mean_ttft_ms"], 1e-6), 2)
    bf16_vs_3bit_delta = round(ref_3bit_summary["accuracy_pct"] - ref_bf16_summary["accuracy_pct"], 2)

    report: dict[str, Any] = {
        "benchmark": "kvhawk_v226_kvlight_semantic_code_qa",
        "gpu": gpu_name,
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "e4b_writer_model": e4b_model_id,
            "e2b_reader_model": e2b_model_id,
            "v223_base_checkpoint": str(v223_checkpoint),
            "n_eval": len(eval_tasks),
            "eval_prefix_tokens": {
                "min": min(len(x) for x in eval_prefix_ids),
                "median": int(np.median([len(x) for x in eval_prefix_ids])),
                "max": max(len(x) for x in eval_prefix_ids),
            },
            "eval_categories": {
                cat: sum(1 for t in eval_tasks if t["category"] == cat)
                for cat in ("symbol_lookup", "cross_function_trace", "bug_config_diagnosis")
            },
            "local_seam_tokens": seam_tokens,
            "refine_train_seqs": len(cal_prefix_ids),
            "refine_open_vocab_tokens": total_ov_tokens,
            "refine_steps": refine_steps,
            "bf16_steps": bf16_steps,
            "qat_3bit_steps": max(0, refine_steps - bf16_steps),
            "lr": lr,
        },
        "models": {
            "e4b": meta_e4b,
            "e2b": meta_e2b,
            "peak_vram_gib": {
                "e4b_harvest": e4b_peak_vram,
                "e2b_eval_refine": e2b_peak_vram,
                "overall_max": max(e4b_peak_vram, e2b_peak_vram),
            },
        },
        "kvkey_budget": {
            "e2b": e2b_spoke.audit_budget(),
            "e4b": e4b_spoke.audit_budget(),
        },
        "step_b_refinement": refine_stats,
        "arms": {
            "oracle_e2b_native": oracle_summary,
            "no_context_e2b": nocontext_summary,
            "zeroshot_bf16_kvlight": zs_bf16_summary,
            "zeroshot_3bit_kvlight": zs_3bit_summary,
            "refined_bf16_kvlight": ref_bf16_summary,
            "refined_3bit_kvlight": ref_3bit_summary,
        },
        "compression_and_speedup": {
            "mean_bf16_kvlight_kib": bf16_kib,
            "mean_3bit_kvlight_kib": bit3_kib,
            "kvlight_3bit_compression_ratio": kvlight_ratio,
            "bf16_vs_3bit_accuracy_delta_pp": bf16_vs_3bit_delta,
            "oracle_mean_ttft_ms": oracle_summary["mean_ttft_ms"],
            "refined_bf16_mean_ttft_ms": ref_bf16_summary["mean_ttft_ms"],
            "refined_3bit_mean_ttft_ms": ref_3bit_summary["mean_ttft_ms"],
            "ttft_speedup_bf16": ttft_speedup_bf16,
            "ttft_speedup_3bit": ttft_speedup_3bit,
        },
        "v223_regression_gate_n50": {
            "zeroshot_3bit": zs_reg_3bit,
            "refined_bf16": ref_reg_bf16,
            "refined_3bit": ref_reg_3bit,
        },
        "gates": {
            "zero_nans": refine_stats["nan_count"] == 0,
            "e2b_kvkey_lt_15mb": e2b_spoke.audit_budget()["within_budget"],
            "e4b_kvkey_lt_15mb": e4b_spoke.audit_budget()["within_budget"],
            "refined_3bit_beats_nocontext": ref_3bit_summary["accuracy_pct"] > nocontext_summary["accuracy_pct"],
            "refined_3bit_lifts_vs_zeroshot": ref_3bit_summary["accuracy_pct"] >= zs_3bit_summary["accuracy_pct"],
            "v223_reg_bf16_ge_95pct": ref_reg_bf16["passed_ge_95pct"],
            "v223_reg_3bit_ge_95pct": ref_reg_3bit["passed_ge_95pct"],
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, output_md)
    _log(f"Wrote report JSON -> {output_json} and MD -> {output_md}")
    return report


def _write_markdown_report(report: dict[str, Any], output_md: Path) -> None:
    arms = report["arms"]
    cs = report["compression_and_speedup"]
    reg = report["v223_regression_gate_n50"]
    cfg = report["config"]
    lines = [
        "# KVHawk v2.2.6 \"Plato's Light\" (`.kvlight v1.0`) Real-World Semantic & Code QA Report",
        "",
        f"Evaluated `N={cfg['n_eval']}` unseen real-world Python/repo (`src/kvhawk/` + Python stdlib) comprehension tasks (`{cfg['eval_prefix_tokens']['min']}–{cfg['eval_prefix_tokens']['max']}` tokens, median `{cfg['eval_prefix_tokens']['median']}`) on `{report['gpu']}`.",
        "",
        "## Hardware, Compression & TTFT Speedup",
        f"- **GPU:** `{report['gpu']}` | **Peak VRAM:** `{report['models']['peak_vram_gib']['overall_max']} GiB` | **Wall-Clock:** `{report['elapsed_total_s']} s`",
        f"- **`.kvkey` FP16 Size:** E2B = `{report['kvkey_budget']['e2b']['fp16_mb']} MB`, E4B = `{report['kvkey_budget']['e4b']['fp16_mb']} MB`",
        f"- **`.kvlight v1.0` Mean Payload:** BF16 = `{cs['mean_bf16_kvlight_kib']} KiB` -> 3-bit (`pure3b_lloyd_max`) = `{cs['mean_3bit_kvlight_kib']} KiB` (**`{cs['kvlight_3bit_compression_ratio']}x`** compression)",
        f"- **Reader TTFT (`E2B`):** Oracle Native = `{cs['oracle_mean_ttft_ms']} ms` vs Refined 3-bit `.kvlight` = `{cs['refined_3bit_mean_ttft_ms']} ms` (**`{cs['ttft_speedup_3bit']}x`** TTFT speedup; BF16 = `{cs['ttft_speedup_bf16']}x`)",
        f"- **BF16 vs 3-bit Accuracy Delta (Refined):** `{cs['bf16_vs_3bit_accuracy_delta_pp']:+.2f} pp`",
        "",
        "## Real-World Semantic & Code QA Results (`N = 100`: `E4B -> .kvlight -> E2B` + 48-tok Local-Seam)",
        "",
        "| Arm | Overall EM | % of Oracle | Symbol Lookup (34) | Cross-Fn Trace (33) | Bug/Config Diag (33) | Cos K / V | Mean TTFT | `.kvlight` Size |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    arm_labels = [
        ("oracle_e2b_native", "Oracle (`E2B` Full Native Prefill)"),
        ("no_context_e2b", "No-Context (`E2B` Zero Source File)"),
        ("zeroshot_bf16_kvlight", "Zero-Shot `v2.2.3` (`BF16 .kvlight`)"),
        ("zeroshot_3bit_kvlight", "Zero-Shot `v2.2.3` (`3-bit .kvlight`)"),
        ("refined_bf16_kvlight", "**Refined `v2.2.6` (`BF16 .kvlight`)**"),
        ("refined_3bit_kvlight", "**Refined `v2.2.6` (`3-bit .kvlight`)**"),
    ]
    for key, label in arm_labels:
        a = arms[key]
        bc = a["by_category"]
        ck = a.get("mean_prerope_k_cosine")
        cv = a.get("mean_prerope_v_cosine")
        cos_s = f"{ck:.4f} / {cv:.4f}" if ck is not None and cv is not None else "— / —"
        ttft_s = f"{a['mean_ttft_ms']:.1f} ms" if "mean_ttft_ms" in a else "—"
        sz_s = f"{a['mean_kvlight_kib']:.1f} KiB" if "mean_kvlight_kib" in a else "—"
        lines.append(
            f"| {label} | **{a['accuracy_pct']:.1f}%** ({a['exact_hits']}/{a['n_prompts']}) | "
            f"{a['pct_of_oracle']:.1f}% | "
            f"{bc['symbol_lookup']['accuracy_pct']:.1f}% | "
            f"{bc['cross_function_trace']['accuracy_pct']:.1f}% | "
            f"{bc['bug_config_diagnosis']['accuracy_pct']:.1f}% | "
            f"{cos_s} | {ttft_s} | {sz_s} |"
        )

    lines.extend([
        "",
        "## `v2.2.3` 1-Hop / 2-Hop Regression Gate (`N = 50`)",
        f"- **Zero-Shot 3-bit:** `{reg['zeroshot_3bit']['accuracy_pct']}%` (1-hop `{reg['zeroshot_3bit']['1hop_pct']}%`, 2-hop `{reg['zeroshot_3bit']['2hop_pct']}%`)",
        f"- **Refined BF16:** `{reg['refined_bf16']['accuracy_pct']}%` (1-hop `{reg['refined_bf16']['1hop_pct']}%`, 2-hop `{reg['refined_bf16']['2hop_pct']}%`) -> **{'PASS' if reg['refined_bf16']['passed_ge_95pct'] else 'FAIL'}**",
        f"- **Refined 3-bit:** `{reg['refined_3bit']['accuracy_pct']}%` (1-hop `{reg['refined_3bit']['1hop_pct']}%`, 2-hop `{reg['refined_3bit']['2hop_pct']}%`) -> **{'PASS' if reg['refined_3bit']['passed_ge_95pct'] else 'FAIL'}**",
        "",
        "## Gate Scorecard",
    ])
    for gk, gv in report["gates"].items():
        lines.append(f"- `{gk}`: **{'PASS' if gv else 'FAIL'}**")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v2.2.6 Real-World Semantic & Code QA Benchmark")
    parser.add_argument("--cpu-test", action="store_true", help="Run CPU unit test & dataset verification (0.00 CU)")
    parser.add_argument("--e2b-model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--e4b-model-id", default="google/gemma-4-E4B-it")
    parser.add_argument("--v223-checkpoint", type=Path, default=Path("/tmp/v223_artifacts/v223_kvkey_crossband_fp16.pt"))
    parser.add_argument("--seam-tokens", type=int, default=DEFAULT_LOCAL_SEAM_TOKENS)
    parser.add_argument("--refine-steps", type=int, default=180)
    parser.add_argument("--bf16-steps", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--answer-kl-weight", type=float, default=16.0)
    parser.add_argument("--lambda-cos-k", type=float, default=1.5)
    parser.add_argument("--lambda-cos-v", type=float, default=3.5)
    parser.add_argument("--open-vocab-tokens", type=int, default=262_144)
    parser.add_argument("--harvest-batch-size", type=int, default=8)
    parser.add_argument("--mmap-dir", type=Path, default=Path("/tmp/v226_mmap"))
    parser.add_argument("--output-json", type=Path, default=Path("results/v226_kvlight_semantic_code_qa_report.json"))
    parser.add_argument("--output-md", type=Path, default=Path("results/V226_KVLIGHT_SEMANTIC_CODE_QA_REPORT.md"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("/tmp/v226_kvkey_crossband_refined_fp16.pt"))
    args = parser.parse_args()

    if args.cpu_test:
        res = run_cpu_unit_test(args.v223_checkpoint)
        print(json.dumps(res, indent=2))
        return

    run_live_gpu(
        e2b_model_id=args.e2b_model_id,
        e4b_model_id=args.e4b_model_id,
        v223_checkpoint=args.v223_checkpoint,
        seam_tokens=args.seam_tokens,
        refine_steps=args.refine_steps,
        bf16_steps=args.bf16_steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        answer_kl_weight=args.answer_kl_weight,
        lambda_cos_k=args.lambda_cos_k,
        lambda_cos_v=args.lambda_cos_v,
        open_vocab_tokens=args.open_vocab_tokens,
        harvest_batch_size=args.harvest_batch_size,
        mmap_dir=args.mmap_dir,
        output_json=args.output_json,
        output_md=args.output_md,
        checkpoint_path=args.checkpoint_path,
    )


if __name__ == "__main__":
    main()
