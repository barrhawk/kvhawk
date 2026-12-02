#!/usr/bin/env python3
"""Build & Freeze Phase 2 Strictly-Unseen 64K / 128K / 256K Working Sets & Eval Suite.

Zero-leakage guarantee:
  - Excludes EVERY `rel_path` and `symbol` present in:
      * Gate A (`gate_a_code_1b_suite.json`)
      * Gate B (`gate_b_qa_1b_suite.json`)
      * Gate C (`gate_c_fineweb_matched_prose_suite.json`)
      * Gate D (`gate_d_kvlayer_override_suite.json`)
      * Phase 1 (`phase1_multihop_code_32_suite.json`)
      * `stitch-v1` training banks (`blocks_bank.json`, `mined_blocks.json`)
  - Draws 3 completely disjoint real code+doc working sets from 3 separate cartridges:
      * `WS_64K`  (~64,000 tokens): `polyglot-stdlib` (CPython C runtime & internal headers)
      * `WS_128K` (~128,000 tokens): `databases-core` (PostgreSQL include/common/backend C code)
      * `WS_256K` (~256,000 tokens): `linux-core` (Linux 6.12 kernel C subsystems & headers)
  - Partitions EACH working set cleanly into two strictly disjoint file halves (`half_A`, `half_B`)
    with ZERO shared files and ZERO cross-half multi-hop edges for Axis D (`ΔW_A`, `ΔW_B`).
  - Produces:
      1. Frozen eval manifest: `benchmarks/dynamometer/suites/phase2_oracle_dw_suite.json`
      2. Frozen SHA-256 lock:  `benchmarks/dynamometer/suites/MANIFEST_PHASE2.sha256`
      3. Full working-set block payload (outside git):
         `$KVHAWK_ARTIFACTS_DIR/kill_suite_v2/phase2/phase2_working_sets_payload.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.dynamometer.harness import DEFAULT_SUITES_DIR, content_stems_4char  # noqa: E402
from kvhawk.mmap_store import MmapSnapshot  # noqa: E402
from kvhawk.oracle_dw import build_base_if_suite  # noqa: E402

# Regexes for clean, unambiguous C/C++ verbatim constants & functions
_DEF_RE = re.compile(
    r"^[ \t]*#define[ \t]+([A-Z][A-Z0-9_]{5,44})[ \t]+(0x[0-9a-fA-F]{1,10}|[1-9][0-9]{1,8})[ \t]*(?:/\*([^\n]*?)\*/|//([^\n]*))?$",
    re.M,
)
_FN_DEF_RE = re.compile(
    r"^(?:static\s+|inline\s+|extern\s+)?(?:const\s+)?[A-Za-z_][A-Za-z0-9_\s\*]{1,28}\b([a-z][a-z0-9_]{5,42})\s*\([^;\)]{0,140}\)\s*\{",
    re.M,
)
_TRIVIAL_VALS = frozenset({"0", "1", "2", "3", "4", "8", "10", "16", "32", "64", "100", "256", "0x0", "0x1", "0x00", "0x01"})
_STD_POSIX_PREFIXES = (
    "EPERM", "ENOENT", "ESRCH", "EINTR", "EIO", "ENXIO", "E2BIG", "ENOEXEC", "EBADF", "ECHILD",
    "EAGAIN", "ENOMEM", "EACCES", "EFAULT", "EBUSY", "EEXIST", "EXDEV", "ENODEV", "ENOTDIR",
    "EISDIR", "EINVAL", "ENFILE", "EMFILE", "ENOTTY", "EFBIG", "ENOSPC", "ESPIPE", "EROFS",
    "EMLINK", "EPIPE", "EDOM", "ERANGE", "EDEADLK", "ENAMETOOLONG", "ENOSYS", "ENOTEMPTY",
    "O_RDONLY", "O_WRONLY", "O_RDWR", "O_CREAT", "O_EXCL", "O_TRUNC", "O_APPEND", "O_NONBLOCK",
    "O_DIRECT", "O_SYNC", "O_CLOEXEC", "SIG", "AF_", "SOCK_", "SOL_", "SO_", "SEEK_", "PATH_MAX",
    "INT_MAX", "INT_MIN", "UINT_MAX", "LONG_MAX", "SIZE_MAX", "STDIN_", "STDOUT_", "STDERR_",
)


def _is_standard_posix_macro(sym: str) -> bool:
    return any(sym == p or (p.endswith("_") and sym.startswith(p)) for p in _STD_POSIX_PREFIXES)
_COMMENT_STOP = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "used", "value",
    "size", "number", "maximum", "minimum", "default", "flags", "flag", "mask",
    "bit", "bits", "bytes", "byte", "define", "defined", "constant", "macro",
    "code", "file", "note", "todo", "see", "must", "only", "when", "used",
})


def collect_exclusions(suites_dir: Path, training_banks: list[Path]) -> tuple[set[str], set[str]]:
    excl_paths: set[str] = set()
    excl_syms: set[str] = set()

    for sf in sorted(suites_dir.glob("*.json")):
        if sf.name == "phase2_oracle_dw_suite.json":
            continue
        data = json.loads(sf.read_text(encoding="utf-8"))

        def _walk(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, str):
                        if "path" in k:
                            excl_paths.add(v)
                        elif "sym" in k:
                            excl_syms.add(v)
                    else:
                        _walk(v)
            elif isinstance(obj, list):
                for it in obj:
                    _walk(it)

        _walk(data)

    for bf in training_banks:
        if not bf.is_file():
            continue
        d = json.loads(bf.read_text(encoding="utf-8"))
        items = d if isinstance(d, list) else sum((v for v in d.values() if isinstance(v, list)), [])
        for it in items:
            if isinstance(it, dict) and isinstance(it.get("rel_path"), str):
                excl_paths.add(it["rel_path"])

    return excl_paths, excl_syms


def _extract_brace_body(text: str, open_idx: int, max_chars: int = 1200) -> str:
    n = min(len(text), open_idx + max_chars)
    depth = 0
    for i in range(open_idx, n):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    return text[open_idx + 1 : n]


def _symbol_stems(sym: str) -> set[str]:
    parts = [p.lower() for p in re.split(r"[_0-9]+", sym) if len(p) >= 4]
    return {p[:4] for p in parts}


def _clean_comment_phrase(comment: str, sym: str, val: str = "") -> str | None:
    """Convert a real inline code comment into a zero-stem conceptual phrase (0 stem overlap with `sym`)."""
    raw = re.sub(r"\s+", " ", (comment or "").strip().strip("*").strip()).strip()
    if len(raw) < 16 or len(raw) > 160:
        return None
    # Strip any direct mention of the symbol or the gold literal itself
    if sym.lower() in raw.lower():
        return None
    if val and re.search(rf"\b{re.escape(val)}\b", raw, re.I):
        return None
    if re.search(r"\b0x[0-9a-fA-F]+\b", raw):
        return None
    # Must be mostly plain ASCII English words (not commented-out code)
    if sum(1 for c in raw if c in ";{}()[]<>") > 3:
        return None
    sym_stems = _symbol_stems(sym)
    q_stems = content_stems_4char(raw)
    if len(q_stems) < 3:
        return None
    if sym_stems & q_stems:
        return None
    return raw


def _load_cartridge_files(
    fivepack_dir: Path,
    cartridge: str,
    prefixes: tuple[str, ...],
    excl_paths: set[str],
) -> dict[str, list[dict[str, Any]]]:
    root = fivepack_dir / "images" if (fivepack_dir / "images").is_dir() else fivepack_dir
    sub = sorted((root / cartridge).iterdir())[-1]
    man = json.loads((sub / "cache_manifest.json").read_text(encoding="utf-8"))
    snap = MmapSnapshot(sub, man, dict)
    recs = snap.records
    sp = snap._str_pool

    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i in range(snap.n_records):
        r = recs[i]
        rp = bytes(sp[int(r["rel_path_off"]) : int(r["rel_path_off"]) + int(r["rel_path_len"])]).decode("utf-8", "ignore")
        if rp in excl_paths or not any(rp.startswith(pf) for pf in prefixes):
            continue
        if not rp.endswith((".h", ".c", ".hpp", ".cpp", ".cu", ".cuh")):
            continue
        txt = bytes(sp[int(r["text_off"]) : int(r["text_off"]) + int(r["text_len"])]).decode("utf-8", "ignore")
        if not txt.strip():
            continue
        tlen = min(511, int(r["tok_len"]))
        if tlen < 40:
            continue
        by_file[rp].append({
            "bid": int(r["block_id"]),
            "shard": cartridge,
            "rel_path": rp,
            "line_start": int(r["line_start"]),
            "line_end": int(r["line_end"]),
            "tok_len": tlen,
            "text": txt,
        })
    snap.close()
    for rp in by_file:
        by_file[rp].sort(key=lambda b: b["line_start"])
    return dict(by_file)


def _extract_file_defs_and_fns(
    by_file: dict[str, list[dict[str, Any]]],
    excl_syms: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Extract all `#define` constants (with optional comments) and function definitions across candidate files."""
    sym_occurrences: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fn_occurrences: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rp, blks in by_file.items():
        for b in blks:
            txt = b["text"]
            lines = txt.splitlines()
            for m in _DEF_RE.finditer(txt):
                sym, val = m.group(1), m.group(2)
                if sym in excl_syms or _is_standard_posix_macro(sym):
                    continue
                inline_c = (m.group(3) or m.group(4) or "").strip()
                is_inline_c = bool(inline_c)
                sym_occurrences[sym].append({
                    "sym": sym,
                    "val": val,
                    "is_hex": val.lower().startswith("0x"),
                    "rel_path": rp,
                    "basename": rp.split("/")[-1],
                    "bid": b["bid"],
                    "comment": inline_c,
                    "is_inline_comment": is_inline_c,
                })
            for m in _FN_DEF_RE.finditer(txt):
                fn = m.group(1)
                if fn in excl_syms or len(fn) < 6:
                    continue
                body = _extract_brace_body(txt, m.end() - 1)
                fn_occurrences[fn].append({
                    "fn": fn,
                    "rel_path": rp,
                    "basename": rp.split("/")[-1],
                    "bid": b["bid"],
                    "body": body,
                })
    return sym_occurrences, fn_occurrences


def build_one_working_set(
    *,
    ws_name: str,
    cartridge: str,
    prefixes: tuple[str, ...],
    target_tokens: int,
    n_distill_consts: int,
    fivepack_dir: Path,
    excl_paths: set[str],
    excl_syms: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct one cohesive, strictly-unseen working set with clean Half A / Half B split."""
    by_file = _load_cartridge_files(fivepack_dir, cartridge, prefixes, excl_paths)
    sym_occ, fn_occ = _extract_file_defs_and_fns(by_file, excl_syms)

    # Keep ONLY globally unique `#define`s (exactly 1 value across candidate pool) to prevent `#ifdef` ambiguity
    unique_defs: dict[str, dict[str, Any]] = {}
    for sym, occs in sym_occ.items():
        vals = {o["val"] for o in occs}
        paths = {o["rel_path"] for o in occs}
        if len(vals) == 1 and len(paths) == 1:
            unique_defs[sym] = occs[0]

    # Unique functions (defined in 1 file)
    unique_fns: dict[str, dict[str, Any]] = {}
    for fn, occs in fn_occ.items():
        if len(occs) == 1:
            unique_fns[fn] = occs[0]

    # Find cross-file 2-hop chains: unique `fn` in `caller_rp` whose body references
    # EXACTLY ONE unique working-set macro `sym` defined in a DIFFERENT `def_rp`!
    xfile_chains: list[dict[str, Any]] = []
    # Pre-index regex tokens per function body for fast exact-word matching
    for fn, finfo in sorted(unique_fns.items()):
        body_words = set(re.findall(r"\b[A-Z][A-Z0-9_]{5,44}\b", finfo["body"]))
        matched_syms = [
            s for s in body_words
            if s in unique_defs and unique_defs[s]["rel_path"] != finfo["rel_path"]
        ]
        if len(matched_syms) == 1:
            sym = matched_syms[0]
            dinfo = unique_defs[sym]
            # Avoid trivial values like 0/1/2 so closed-book guessing can't luck out
            if dinfo["val"].lower() in _TRIVIAL_VALS:
                continue
            # Also ensure `sym` is NOT trivially defined in caller_rp
            caller_all_text = "\n".join(b["text"] for b in by_file[finfo["rel_path"]])
            if re.search(rf"#define\s+{re.escape(sym)}\b", caller_all_text):
                continue
            xfile_chains.append({
                "fn": fn,
                "caller_rel_path": finfo["rel_path"],
                "caller_basename": finfo["basename"],
                "caller_bid": finfo["bid"],
                "sym": sym,
                "val": dinfo["val"],
                "is_hex": dinfo["is_hex"],
                "def_rel_path": dinfo["rel_path"],
                "def_basename": dinfo["basename"],
                "def_bid": dinfo["bid"],
            })

    # Find zero-stem conceptual candidates (defs with clean real inline/preceding comment & 0 stem overlap)
    zero_stem_cands: list[dict[str, Any]] = []
    for sym, dinfo in sorted(unique_defs.items()):
        if dinfo["val"].lower() in _TRIVIAL_VALS:
            continue
        phrase = _clean_comment_phrase(dinfo["comment"], sym, dinfo["val"])
        if phrase is not None:
            zero_stem_cands.append({**dinfo, "concept_phrase": phrase})

    # Score files to assemble a cohesive working set hitting `target_tokens` while partitioning
    # cleanly into Half A (~50% tokens) and Half B (~50% tokens) with ZERO cross-half edges!
    # Step A: build file-connected components for selected multi-hop chains so a chain's caller + def
    # ALWAYS land in the SAME half!
    file_tokens = {rp: sum(b["tok_len"] for b in blks) for rp, blks in by_file.items()}
    file_defs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dinfo in unique_defs.values():
        file_defs[dinfo["rel_path"]].append(dinfo)
    file_zs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for z in zero_stem_cands:
        file_zs[z["rel_path"]].append(z)

    # Filter out giant single files (> 16% of working set) so halves stay well-balanced & multi-file
    max_file_tok = max(11000, int(target_tokens * 0.16))
    elig_files = {rp for rp, tl in file_tokens.items() if 100 <= tl <= max_file_tok}

    # Pick disjoint multi-hop pairs (preferring distinct caller/def pairs and distinct symbols)
    xfile_chains = [
        c for c in xfile_chains
        if c["caller_rel_path"] in elig_files and c["def_rel_path"] in elig_files
    ]

    # Assign files greedily to Half A and Half B using connected components of chains first!
    half_files: dict[str, set[str]] = {"A": set(), "B": set()}
    half_toks: dict[str, int] = {"A": 0, "B": 0}
    half_target = target_tokens // 2
    used_files: set[str] = set()

    # 1. Seed both halves with multi-hop chain file pairs (at least 6 chains per half so we have ample B1+B2)
    chosen_chains: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    used_chain_syms: set[str] = set()
    used_chain_fns: set[str] = set()
    for ch in xfile_chains:
        if len(chosen_chains["A"]) >= 8 and len(chosen_chains["B"]) >= 8:
            break
        if ch["sym"] in used_chain_syms or ch["fn"] in used_chain_fns:
            continue
        c_rp, d_rp = ch["caller_rel_path"], ch["def_rel_path"]
        # Pick the half that either already contains one of them (without the other in opposite half)
        # or has fewer chains/tokens
        in_a = (c_rp in half_files["A"]) or (d_rp in half_files["A"])
        in_b = (c_rp in half_files["B"]) or (d_rp in half_files["B"])
        if in_a and in_b:
            continue
        target_h = "A" if in_a else ("B" if in_b else ("A" if len(chosen_chains["A"]) <= len(chosen_chains["B"]) else "B"))
        add_tok = (0 if c_rp in half_files[target_h] else file_tokens[c_rp]) + (
            0 if d_rp in half_files[target_h] else file_tokens[d_rp]
        )
        if half_toks[target_h] + add_tok > int(half_target * 0.90):
            continue
        half_files[target_h].add(c_rp)
        half_files[target_h].add(d_rp)
        used_files.add(c_rp)
        used_files.add(d_rp)
        half_toks[target_h] += add_tok
        chosen_chains[target_h].append(ch)
        used_chain_syms.add(ch["sym"])
        used_chain_fns.add(ch["fn"])

    # 2. Seed both halves with zero-stem comment-rich header files
    zs_files = sorted(
        (rp for rp in elig_files if rp not in used_files and file_zs[rp]),
        key=lambda rp: (len(file_zs[rp]), len(file_defs[rp]), -file_tokens[rp]),
        reverse=True,
    )
    for rp in zs_files:
        zs_a = sum(len(file_zs[f]) for f in half_files["A"])
        zs_b = sum(len(file_zs[f]) for f in half_files["B"])
        if zs_a >= 8 and zs_b >= 8:
            break
        h = "A" if zs_a <= zs_b else "B"
        if half_toks[h] + file_tokens[rp] <= int(half_target * 0.95):
            half_files[h].add(rp)
            used_files.add(rp)
            half_toks[h] += file_tokens[rp]

    # 3. Fill both halves with constant-rich files first, then remaining subsystem code/header files
    #    until each half hits `half_target` (±1.5K tokens)!
    rem_files = sorted(
        (rp for rp in elig_files if rp not in used_files),
        key=lambda rp: (
            sum(1 for d in file_defs[rp] if d["val"].lower() not in _TRIVIAL_VALS),
            len(file_defs[rp]),
            -abs(file_tokens[rp] - 1800),
            rp,
        ),
        reverse=True,
    )
    for rp in rem_files:
        if half_toks["A"] >= half_target and half_toks["B"] >= half_target:
            break
        h = "A" if half_toks["A"] <= half_toks["B"] else "B"
        if half_toks[h] >= half_target:
            h = "B" if h == "A" else "A"
        if half_toks[h] >= half_target:
            break
        if half_toks[h] + file_tokens[rp] <= half_target + 1500:
            half_files[h].add(rp)
            used_files.add(rp)
            half_toks[h] += file_tokens[rp]

    assert not (half_files["A"] & half_files["B"]), "Half A and Half B share files!"

    # Assemble ordered working-set blocks
    ws_blocks: list[dict[str, Any]] = []
    file_to_half: dict[str, str] = {}
    for h in ("A", "B"):
        for rp in sorted(half_files[h]):
            file_to_half[rp] = h
            for b in by_file[rp]:
                ws_blocks.append({**b, "half": h})

    # Re-verify ALL unique constants strictly inside the selected working set
    ws_defs: dict[str, dict[str, Any]] = {}
    ws_def_counts: dict[str, int] = defaultdict(int)
    for b in ws_blocks:
        for m in _DEF_RE.finditer(b["text"]):
            ws_def_counts[m.group(1)] += 1
    for rp in sorted(used_files):
        for d in file_defs[rp]:
            if d["sym"] in unique_defs and ws_def_counts[d["sym"]] == 1:
                ws_defs[d["sym"]] = {**d, "half": file_to_half[rp]}

    # Split non-trivial constants cleanly into:
    #   - Axis B3 (zero-stem conceptual, 5 total: 3A/2B or 2A/3B)
    #   - Axis B1 (multi-hop target constants, 6 total: 3A/3B)
    #   - Axis B2 (arch/API queries, 5 total: 2A/3B or 3A/2B)
    #   - Axis A1 (12 distilled-fact paraphrased constants: 6A/6B)
    #   - Axis A2 (12 chunk-only unqueried constants: 6A/6B)
    #   - Background distilled constants (to reach `n_distill_consts` total distilled facts!)
    reserved_syms: set[str] = set()

    # --- AXIS B1: Cross-File Multi-Hop Chains (6 total: 3 Half A, 3 Half B) ---
    axis_b1: list[dict[str, Any]] = []
    for h in ("A", "B"):
        for ch in chosen_chains[h]:
            if len([x for x in axis_b1 if x["half"] == h]) >= 3:
                break
            if ch["sym"] in reserved_syms or ch["sym"] not in ws_defs:
                continue
            reserved_syms.add(ch["sym"])
            idx = len(axis_b1) + 1
            axis_b1.append({
                "id": f"{ws_name}_B1_MH_{idx:02d}",
                "axis": "B",
                "subaxis": "B1_multihop_2hop",
                "half": h,
                "answer_type": "literal",
                "is_hex": ch["is_hex"],
                "entry_sym": ch["fn"],
                "entry_rel_path": ch["caller_rel_path"],
                "target_sym": ch["sym"],
                "target_rel_path": ch["def_rel_path"],
                "gold": ch["val"],
                "query": (
                    f"In `{ch['caller_rel_path']}`, function `{ch['fn']}` uses a macro constant defined in "
                    f"another header file. What exact literal value is assigned to that constant? "
                    f"Reply with ONLY the exact literal value."
                ),
            })

    # --- AXIS B2: Cross-File Architecture / File-Ownership & API Usage (5 total: 3A/2B or 2A/3B) ---
    axis_b2: list[dict[str, Any]] = []
    # First use remaining multi-hop chains for API-usage symbol queries (caller fn -> which symbol from header?)
    b2_targets = {"A": 3, "B": 2}
    for h in ("A", "B"):
        for ch in chosen_chains[h]:
            if len([x for x in axis_b2 if x["half"] == h]) >= b2_targets[h]:
                break
            if ch["sym"] in reserved_syms or ch["sym"] not in ws_defs:
                continue
            reserved_syms.add(ch["sym"])
            idx = len(axis_b2) + 1
            axis_b2.append({
                "id": f"{ws_name}_B2_API_{idx:02d}",
                "axis": "B",
                "subaxis": "B2_api_calling_convention",
                "half": h,
                "answer_type": "symbol",
                "is_hex": False,
                "entry_sym": ch["fn"],
                "entry_rel_path": ch["caller_rel_path"],
                "target_sym": ch["sym"],
                "target_rel_path": ch["def_rel_path"],
                "gold": ch["sym"],
                "query": (
                    f"In `{ch['caller_rel_path']}`, which exact `#define` constant from `{ch['def_basename']}` "
                    f"is referenced inside function `{ch['fn']}`? Reply with ONLY the exact macro name."
                ),
            })
    # Fill any remaining B2 slots with non-trivial header file-ownership queries (basename not in symbol!)
    for h in ("A", "B"):
        for sym, dinfo in sorted(ws_defs.items()):
            if len([x for x in axis_b2 if x["half"] == h]) >= b2_targets[h]:
                break
            if dinfo["half"] != h or sym in reserved_syms or dinfo["val"].lower() in _TRIVIAL_VALS:
                continue
            stem_bn = Path(dinfo["basename"]).stem.lower().replace("_", "").replace("-", "")
            if len(stem_bn) < 4 or stem_bn in sym.lower().replace("_", ""):
                continue
            reserved_syms.add(sym)
            idx = len(axis_b2) + 1
            axis_b2.append({
                "id": f"{ws_name}_B2_OWN_{idx:02d}",
                "axis": "B",
                "subaxis": "B2_file_ownership",
                "half": h,
                "answer_type": "basename",
                "is_hex": False,
                "entry_sym": sym,
                "entry_rel_path": dinfo["rel_path"],
                "target_sym": sym,
                "target_rel_path": dinfo["rel_path"],
                "gold": dinfo["basename"],
                "query": (
                    f"Which exact source or header filename (basename only, e.g. `foo.h` or `bar.c`) in this codebase defines "
                    f"the constant `{sym}`? Reply with ONLY the filename."
                ),
            })

    # --- AXIS B3: Zero-Stem Class B Conceptual Reasoning (5 total: balanced across A & B) ---
    axis_b3: list[dict[str, Any]] = []
    b3_targets = {"A": 2, "B": 3}
    for h in ("A", "B"):
        cands_h = [
            z for z in zero_stem_cands
            if z["sym"] in ws_defs and ws_defs[z["sym"]]["half"] == h and z["sym"] not in reserved_syms
        ]
        cands_h.sort(
            key=lambda z: (int(z.get("is_inline_comment", False)), len(content_stems_4char(z["concept_phrase"])), z["is_hex"], z["sym"]),
            reverse=True,
        )
        for z in cands_h:
            if len([x for x in axis_b3 if x["half"] == h]) >= b3_targets[h]:
                break
            q_text = (
                f"In `{z['basename']}`, a preprocessor constant is documented as: "
                f"\"{z['concept_phrase']}\". What exact literal value does that constant have? "
                f"Reply with ONLY the exact literal value."
            )
            if _symbol_stems(z["sym"]) & content_stems_4char(z["concept_phrase"]):
                continue
            reserved_syms.add(z["sym"])
            idx = len(axis_b3) + 1
            axis_b3.append({
                "id": f"{ws_name}_B3_ZSTEM_{idx:02d}",
                "axis": "B",
                "subaxis": "B3_zero_stem_conceptual",
                "half": h,
                "answer_type": "literal",
                "is_hex": z["is_hex"],
                "entry_sym": z["sym"],
                "entry_rel_path": z["rel_path"],
                "target_sym": z["sym"],
                "target_rel_path": z["rel_path"],
                "concept_phrase": z["concept_phrase"],
                "zero_stem_verified": True,
                "gold": z["val"],
                "query": q_text,
            })
    # If total B3 < 5, top up from whichever half has extra verified zero-stem candidates
    if len(axis_b3) < 5:
        extra_zs = [
            z for z in zero_stem_cands
            if z["sym"] in ws_defs and z["sym"] not in reserved_syms
        ]
        extra_zs.sort(
            key=lambda z: (int(z.get("is_inline_comment", False)), len(content_stems_4char(z["concept_phrase"])), z["is_hex"], z["sym"]),
            reverse=True,
        )
        for z in extra_zs:
            if len(axis_b3) >= 5:
                break
            if _symbol_stems(z["sym"]) & content_stems_4char(z["concept_phrase"]):
                continue
            h = ws_defs[z["sym"]]["half"]
            reserved_syms.add(z["sym"])
            idx = len(axis_b3) + 1
            axis_b3.append({
                "id": f"{ws_name}_B3_ZSTEM_{idx:02d}",
                "axis": "B",
                "subaxis": "B3_zero_stem_conceptual",
                "half": h,
                "answer_type": "literal",
                "is_hex": z["is_hex"],
                "entry_sym": z["sym"],
                "entry_rel_path": z["rel_path"],
                "target_sym": z["sym"],
                "target_rel_path": z["rel_path"],
                "concept_phrase": z["concept_phrase"],
                "zero_stem_verified": True,
                "gold": z["val"],
                "query": (
                    f"In `{z['basename']}`, a preprocessor constant is documented as: "
                    f"\"{z['concept_phrase']}\". What exact literal value does that constant have? "
                    f"Reply with ONLY the exact literal value."
                ),
            })

    # --- AXIS A1 (12 distilled-fact paraphrased: 6A/6B) & AXIS A2 (12 chunk-only unqueried: 6A/6B) ---
    axis_a1: list[dict[str, Any]] = []
    axis_a2: list[dict[str, Any]] = []
    for h in ("A", "B"):
        pool_h = [
            d for sym, d in sorted(ws_defs.items())
            if d["half"] == h and sym not in reserved_syms and d["val"].lower() not in _TRIVIAL_VALS
        ]
        # Sort to interleave hex & decimal nicely and spread across different files
        hex_h = [d for d in pool_h if d["is_hex"]]
        dec_h = [d for d in pool_h if not d["is_hex"]]
        interleaved: list[dict[str, Any]] = []
        while hex_h or dec_h:
            if hex_h:
                interleaved.append(hex_h.pop(0))
            if dec_h:
                interleaved.append(dec_h.pop(0))
        # Deduplicate files first when picking 12 probes per half for maximum spatial coverage
        picked_h: list[dict[str, Any]] = []
        seen_f: set[str] = set()
        for d in interleaved:
            if d["rel_path"] not in seen_f and len(picked_h) < 12:
                picked_h.append(d)
                seen_f.add(d["rel_path"])
        for d in interleaved:
            if len(picked_h) >= 12:
                break
            if d not in picked_h:
                picked_h.append(d)

        for i_p, d in enumerate(picked_h[:12]):
            reserved_syms.add(d["sym"])
            if i_p % 2 == 0 and len([x for x in axis_a1 if x["half"] == h]) < 6:
                idx = len(axis_a1) + 1
                axis_a1.append({
                    "id": f"{ws_name}_A1_DIST_{idx:02d}",
                    "axis": "A",
                    "subaxis": "A1_distilled_paraphrased",
                    "half": h,
                    "answer_type": "literal",
                    "is_hex": d["is_hex"],
                    "entry_sym": d["sym"],
                    "entry_rel_path": d["rel_path"],
                    "target_sym": d["sym"],
                    "target_rel_path": d["rel_path"],
                    "target_bid": d["bid"],
                    "gold": d["val"],
                    "query": (
                        f"What exact literal value is assigned to macro `{d['sym']}` in this codebase? "
                        f"Reply with ONLY the exact literal value."
                    ),
                })
            else:
                idx = len(axis_a2) + 1
                axis_a2.append({
                    "id": f"{ws_name}_A2_CHUNK_{idx:02d}",
                    "axis": "A",
                    "subaxis": "A2_chunk_only_unqueried",
                    "half": h,
                    "answer_type": "literal",
                    "is_hex": d["is_hex"],
                    "entry_sym": d["sym"],
                    "entry_rel_path": d["rel_path"],
                    "target_sym": d["sym"],
                    "target_rel_path": d["rel_path"],
                    "target_bid": d["bid"],
                    "gold": d["val"],
                    "query": (
                        f"What exact literal value is assigned to macro `{d['sym']}` in this codebase? "
                        f"Reply with ONLY the exact literal value."
                    ),
                })

    # --- DISTILLATION POOL (strictly zero-leakage: includes A1 + background constants, EXCLUDES A2 constant Q&As & ALL Axis B eval prompts!) ---
    a2_syms = {x["target_sym"] for x in axis_a2}
    a1_syms = {x["target_sym"] for x in axis_a1}
    b_eval_syms = {x["target_sym"] for x in axis_b1 + axis_b2 + axis_b3}

    # Block lookup
    blk_by_bid = {b["bid"]: b for b in ws_blocks}

    distill_items: list[dict[str, Any]] = []
    # 1. Constant definition distillation items: A1 + background constants up to `n_distill_consts`
    #    (strictly EXCLUDING both A2 constants AND ALL Axis B target symbols so A2 & Axis B stay 100% unleaked!)
    distill_const_syms: list[dict[str, Any]] = []
    for sym in sorted(a1_syms):
        distill_const_syms.append(ws_defs[sym])
    bg_cands = [
        d for sym, d in sorted(ws_defs.items())
        if sym not in a1_syms and sym not in a2_syms and sym not in b_eval_syms
    ]
    # Balance background constants across Half A and Half B
    bg_a = [d for d in bg_cands if d["half"] == "A"]
    bg_b = [d for d in bg_cands if d["half"] == "B"]
    while len(distill_const_syms) < n_distill_consts and (bg_a or bg_b):
        if bg_a and len(distill_const_syms) < n_distill_consts:
            distill_const_syms.append(bg_a.pop(0))
        if bg_b and len(distill_const_syms) < n_distill_consts:
            distill_const_syms.append(bg_b.pop(0))

    for d in distill_const_syms:
        distill_items.append({
            "kind": "const_def",
            "half": d["half"],
            "sym": d["sym"],
            "rel_path": d["rel_path"],
            "context_bid": d["bid"],
            "prompt": f"In `{d['rel_path']}`, state the exact `#define` constant definition for `{d['sym']}`.",
            "gold_anchor": f"#define {d['sym']} {d['val']}",
        })

    # 2. Chunk-level reading/summary distillation items covering ALL blocks of the working set
    #    (including ALL Axis A2 blocks and ALL Axis B caller/header/doc blocks, via generic chunk summaries!)
    for b in ws_blocks:
        distill_items.append({
            "kind": "chunk_summary",
            "half": b["half"],
            "rel_path": b["rel_path"],
            "context_bid": b["bid"],
            "prompt": (
                f"Summarize the code definitions, constants, structs, functions, and references in "
                f"`{b['rel_path']}` lines {b['line_start']}-{b['line_end']}."
            ),
            "gold_anchor": None,
        })

    # Verify strict zero leakage: NO Axis A2 symbol AND NO Axis B target symbol has a `const_def` item,
    # and NO eval query string appears in distill_items!
    assert all(it.get("sym") not in (a2_syms | b_eval_syms) for it in distill_items if it["kind"] == "const_def")
    eval_queries = axis_a1 + axis_a2 + axis_b1 + axis_b2 + axis_b3
    distill_prompts = {it["prompt"] for it in distill_items}
    assert all(q["query"] not in distill_prompts for q in eval_queries)

    tok_a = sum(b["tok_len"] for b in ws_blocks if b["half"] == "A")
    tok_b = sum(b["tok_len"] for b in ws_blocks if b["half"] == "B")

    manifest_entry = {
        "name": ws_name,
        "cartridge": cartridge,
        "prefixes": list(prefixes),
        "target_tokens": target_tokens,
        "actual_tokens": tok_a + tok_b,
        "half_A_tokens": tok_a,
        "half_B_tokens": tok_b,
        "n_blocks": len(ws_blocks),
        "n_files": len(used_files),
        "n_files_half_A": len(half_files["A"]),
        "n_files_half_B": len(half_files["B"]),
        "n_unique_defines": len(ws_defs),
        "n_distill_const_items": sum(1 for x in distill_items if x["kind"] == "const_def"),
        "n_distill_chunk_items": sum(1 for x in distill_items if x["kind"] == "chunk_summary"),
        "block_ids": [b["bid"] for b in ws_blocks],
        "files_half_A": sorted(half_files["A"]),
        "files_half_B": sorted(half_files["B"]),
        "eval_counts": {
            "axis_a1": len(axis_a1),
            "axis_a2": len(axis_a2),
            "axis_b1_multihop": len(axis_b1),
            "axis_b2_arch_api": len(axis_b2),
            "axis_b3_zero_stem": len(axis_b3),
            "total": len(eval_queries),
        },
        "eval_queries": eval_queries,
    }
    payload_entry = {
        "name": ws_name,
        "cartridge": cartridge,
        "blocks": ws_blocks,
        "distill_items": distill_items,
    }
    return manifest_entry, payload_entry


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and freeze Phase 2 64K/128K/256K working sets & eval suite")
    ap.add_argument("--fivepack-dir", type=Path, default=Path("/tmp/phase1_fivepack"))
    ap.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR)
    artifacts_root = Path(os.environ.get("KVHAWK_ARTIFACTS_DIR", "/tmp/kvhawk_artifacts"))
    ap.add_argument(
        "--payload-out",
        type=Path,
        default=artifacts_root / "kill_suite_v2/phase2/phase2_working_sets_payload.json",
    )
    args = ap.parse_args()

    training_banks = [
        artifacts_root / "dataset/blocks_bank.json",
        artifacts_root / "dataset_s2/mined_blocks.json",
    ]
    excl_paths, excl_syms = collect_exclusions(args.suites_dir, training_banks)
    print(f"Loaded exclusions: {len(excl_paths)} paths, {len(excl_syms)} symbols")

    ws_configs = [
        {
            "ws_name": "WS_64K",
            "cartridge": "polyglot-stdlib",
            "prefixes": ("cpython/Include/", "cpython/Python/", "cpython/Objects/", "cpython/Modules/"),
            "target_tokens": 64_000,
            "n_distill_consts": 64,
        },
        {
            "ws_name": "WS_128K",
            "cartridge": "databases-core",
            "prefixes": ("postgres/src/include/", "postgres/src/common/", "postgres/src/backend/"),
            "target_tokens": 128_000,
            "n_distill_consts": 128,
        },
        {
            "ws_name": "WS_256K",
            "cartridge": "linux-core",
            "prefixes": ("fs/", "crypto/", "block/", "drivers/", "net/", "kernel/", "mm/", "include/"),
            "target_tokens": 256_000,
            "n_distill_consts": 256,
        },
    ]

    manifest_ws: dict[str, Any] = {}
    payload_ws: dict[str, Any] = {}
    all_ws_paths: set[str] = set()
    all_ws_syms: set[str] = set()

    for cfg in ws_configs:
        m_ent, p_ent = build_one_working_set(
            ws_name=cfg["ws_name"],
            cartridge=cfg["cartridge"],
            prefixes=cfg["prefixes"],
            target_tokens=cfg["target_tokens"],
            n_distill_consts=cfg["n_distill_consts"],
            fivepack_dir=args.fivepack_dir,
            excl_paths=excl_paths | all_ws_paths,
            excl_syms=excl_syms | all_ws_syms,
        )
        ws_paths = set(m_ent["files_half_A"]) | set(m_ent["files_half_B"])
        ws_syms = {q["target_sym"] for q in m_ent["eval_queries"]}
        assert not (ws_paths & excl_paths), f"Path leak in {cfg['ws_name']}"
        assert not (ws_paths & all_ws_paths), f"Cross-WS path overlap in {cfg['ws_name']}"
        all_ws_paths |= ws_paths
        all_ws_syms |= ws_syms
        manifest_ws[cfg["ws_name"]] = m_ent
        payload_ws[cfg["ws_name"]] = p_ent
        print(
            f"Built {cfg['ws_name']} ({cfg['cartridge']}): "
            f"{m_ent['actual_tokens']:,} tok (A={m_ent['half_A_tokens']:,}, B={m_ent['half_B_tokens']:,}), "
            f"{m_ent['n_blocks']} blks, {m_ent['n_files']} files, "
            f"defs={m_ent['n_unique_defines']}, distill=({m_ent['n_distill_const_items']} const + {m_ent['n_distill_chunk_items']} chunk), "
            f"eval={m_ent['eval_counts']}"
        )

    suite_obj = {
        "schema": "kvhawk.dynamometer.phase2_oracle_dw.v1",
        "description": (
            "Strictly unseen 64K / 128K / 256K real code+doc working sets from 3 disjoint cartridges "
            "(CPython, PostgreSQL, Linux 6.12) with zero leakage vs Gate A/B/C/D, Phase 1 MH32, "
            "stitch-v1 training banks, and zero Axis A2 / Axis B target-symbol leakage into const_def distillation."
        ),
        "zero_leakage_verified_against": [
            "gate_a_code_1b_suite.json",
            "gate_b_qa_1b_suite.json",
            "gate_c_fineweb_matched_prose_suite.json",
            "gate_d_kvlayer_override_suite.json",
            "phase1_multihop_code_32_suite.json",
            "dataset/blocks_bank.json",
            "dataset_s2/mined_blocks.json",
        ],
        "working_sets": manifest_ws,
        "base_instruction_following_suite": build_base_if_suite(),
    }

    suite_path = args.suites_dir / "phase2_oracle_dw_suite.json"
    suite_bytes = (json.dumps(suite_obj, indent=2) + "\n").encode("utf-8")
    suite_path.write_bytes(suite_bytes)
    suite_sha = hashlib.sha256(suite_bytes).hexdigest()

    man_path = args.suites_dir / "MANIFEST_PHASE2.sha256"
    man_path.write_text(f"{suite_sha}  phase2_oracle_dw_suite.json\n", encoding="utf-8")

    args.payload_out.parent.mkdir(parents=True, exist_ok=True)
    payload_obj = {
        "schema": "kvhawk.phase2_working_sets_payload.v1",
        "suite_sha256": suite_sha,
        "working_sets": payload_ws,
    }
    args.payload_out.write_text(json.dumps(payload_obj), encoding="utf-8")
    print(f"\nFrozen suite:    {suite_path} ({len(suite_bytes):,} B, sha256={suite_sha})")
    print(f"Frozen manifest: {man_path}")
    print(f"Full payload:    {args.payload_out} ({args.payload_out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
