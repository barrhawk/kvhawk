#!/usr/bin/env python3
"""Operation RustHawk: Deterministic C-to-Safe-Rust Translation Engine & Verification Harness.

Zero-PyTorch CPU-safe module providing:
  1. `.kvimage` + Tree-sitter C AST call-graph builder over pinned C repositories
     (`cJSON`, `lua`, `redis`, `libexpat`), with optional tenant-scoped SHA-256 block
     deduplication (`SHA256(tenant_salt || block_bytes)`, citing HijackKV arXiv:2607.19957).
  2. Bottom-up topological ordering via `KVHawkWorkspace.impact_analysis(...)` and live
     `.kvlayer` Rust write-back so verified translated Rust structs/traits page back in
     automatically for downstream callers.
  3. External deterministic Rust verifier (`#![forbid(unsafe_code)]`, `cargo check --offline`,
     `cargo clippy --offline -- -D warnings`, `cargo test --offline`, and immutable
     `diff_harness` byte-for-byte differential parity against compiled `gcc` C reference).
  4. Deterministic failure taxonomy (`rust_borrow_idiom_errors` vs `c_context_semantic_errors`)
     and hard Phase-C (`E_129`) trigger gate.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from .images import KVImageStore
from .mmap_store import sha256_bytes
from .workspace import KVHawkWorkspace

# Rust compiler error codes strictly attributable to Rust borrow-checker / ownership / lifetime / idiom rules
_RUST_BORROW_IDIOM_CODES = {
    "E0106", "E0107", "E0277", "E0282", "E0308", "E0369", "E0381", "E0382",
    "E0384", "E0499", "E0502", "E0503", "E0505", "E0506", "E0507", "E0515",
    "E0521", "E0594", "E0596", "E0597", "E0599", "E0600", "E0605", "E0606",
    "E0608", "E0609", "E0614", "E0621", "E0623", "E0716", "E0759",
}

_UNSAFE_FORBID_RE = re.compile(r"^\s*#!\[forbid\(unsafe_code\)\]", re.MULTILINE)
_RUST_RAW_STR_RE = re.compile(r'b?r(#*)"[\s\S]*?"\1')
_RUST_STR_RE = re.compile(r'b?"(?:\\.|[^"\\])*"')
_UNSAFE_USE_RE = re.compile(
    r"\bunsafe\s*(\{|fn\b|impl\b|trait\b)|\bextern\s+\"\"|#!?\[allow\(unsafe_code\)\]|#!?\[unsafe\s*\("
)
_NOISE_FILENAMES = {"makefile", "gnumakefile", "cmakelists.txt", "readme", "readme.md", "changes", "license"}
_NOISE_SUFFIXES = {".md", ".txt", ".rst", ".yml", ".yaml", ".json", ".xml", ".html", ".mk", ".am", ".in", ".ac"}
_C_MACRO_REF_RE = re.compile(r"\b(?:[A-Z][A-Z0-9_]{3,}|l_[A-Za-z0-9_]{2,}|cast_[A-Za-z0-9_]+)\b")
_CODE_FENCE_RE = re.compile(r"```(?:rust|rs)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RUSTC_ERR_CODE_RE = re.compile(r"error\[(E\d{4})\]")


def compute_cartridge_block_key(block_bytes: bytes, tenant_salt: str | None = None) -> str:
    """Compute SHA-256 block deduplication key with optional tenant salt (`SHA256(tenant_salt || block_bytes)`)."""
    return sha256_bytes(block_bytes, tenant_salt=tenant_salt)


def build_rusthawk_kvimages(
    prestage_dir: str | Path,
    out_dir: str | Path,
    *,
    tenant_salt: str | None = None,
    mode: str = "lexical",
) -> dict[str, Any]:
    """Build portable `.kvimage` cartridges + Tree-sitter AST call-graph indices locally on CPU (`0.00 CU`)."""
    t0 = time.perf_counter()
    prestage_p = Path(prestage_dir).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    repos_root = prestage_p / "repos"
    if not repos_root.is_dir():
        raise FileNotFoundError(f"Prestage repos directory missing: {repos_root}")

    store = KVImageStore(store_dir=out_p / "images")
    repo_names = ["cJSON", "lua", "redis", "libexpat"]
    built: dict[str, Any] = {}
    total_blocks = 0
    total_dedup_keys = 0

    for repo_name in repo_names:
        repo_path = repos_root / repo_name
        if not repo_path.is_dir():
            raise FileNotFoundError(f"Pinned repo missing in prestage: {repo_path}")
        ref = f"rusthawk-{repo_name.lower()}:pinned"
        img_meta = store.build_image(
            repo_path=repo_path,
            ref=ref,
            mode=mode,
            ast_chunking=True,
            secret_firewall=True,
            secret_policy="redact",
            max_blocks=50000,
        )
        img_dir = store.resolve_image_dir(ref)

        # Compute tenant-scoped SHA-256 block dedup manifest over the repo's C/H sources
        dedup_map: dict[str, str] = {}
        for fp in sorted(repo_path.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".c", ".h", ".rs"):
                continue
            rel = fp.relative_to(repo_path).as_posix()
            raw_b = fp.read_bytes()
            dedup_map[rel] = compute_cartridge_block_key(raw_b, tenant_salt=tenant_salt)

        n_blks = int(img_meta.get("n_blocks", img_meta.get("blocks", 0)))
        n_fls = int(img_meta.get("n_files", img_meta.get("files", 0)))
        n_syms = int(img_meta.get("n_symbols", 0))
        n_edges = int(img_meta.get("n_graph_edges", 0))
        total_blocks += n_blks
        total_dedup_keys += len(dedup_map)
        built[repo_name] = {
            "ref": ref,
            "image_dir": str(img_dir),
            "blocks": n_blks,
            "files": n_fls,
            "symbols": n_syms,
            "graph_edges": n_edges,
            "digest": str(img_meta.get("content_sha256", img_meta.get("digest", ""))),
            "tenant_scoped": tenant_salt is not None,
            "dedup_file_count": len(dedup_map),
            "sample_dedup_keys": dict(list(dedup_map.items())[:3]),
        }

    manifest = {
        "schema": "kvhawk.rusthawk.kvimages.v1",
        "prestage_dir": str(prestage_p),
        "images_store_dir": str(out_p / "images"),
        "mode": mode,
        "tenant_scoped": tenant_salt is not None,
        "total_blocks": total_blocks,
        "total_dedup_keys": total_dedup_keys,
        "build_s": round(time.perf_counter() - t0, 3),
        "repos": built,
    }
    (out_p / "kvimages_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def mount_rusthawk_archive(kvimages_dir: str | Path, *, mode: str = "lexical") -> tuple[KVHawkWorkspace, dict[str, Any]]:
    """Mount all 4 pinned `.kvimage` cartridges (`cJSON`, `lua`, `redis`, `libexpat`) into one workspace."""
    kv_p = Path(kvimages_dir).resolve()
    man_path = kv_p / "kvimages_manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    store_root = kv_p / "images"

    ws = KVHawkWorkspace(repo_path=None, mode=mode, persist=False)
    mount_stats: dict[str, Any] = {}
    for repo_name, info in manifest["repos"].items():
        # Resolve relative to kvimages_dir so archive is portable across local CPU and Colab G4!
        ref = str(info["ref"])
        store = KVImageStore(store_dir=store_root)
        img_dir = store.resolve_image_dir(ref)
        res = ws.mount_image(name=repo_name, image_path_or_ref=img_dir, namespace=repo_name, store_dir=store_root)
        mount_stats[repo_name] = {
            "ref": ref,
            "blocks": int(res.get("n_blocks", res.get("blocks", info.get("blocks", 0)))),
            "namespace": repo_name,
        }
    return ws, mount_stats


def compute_topological_module_order(
    ws: KVHawkWorkspace,
    modules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Order modules bottom-up topologically per repo using KVHawk Tree-sitter `impact_analysis` + header deps.

    Leaf modules (fewest dependencies on sibling modules) come FIRST so their verified Safe-Rust
    translations can be committed into `.kvlayer` and paged into downstream callers!
    """
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in modules:
        by_repo[str(m.get("repo", "unknown"))].append(m)

    ordered: list[dict[str, Any]] = []
    for repo in sorted(by_repo.keys()):
        mods = by_repo[repo]
        id_to_mod = {str(m["module_id"]): m for m in mods}
        # Map each file and target symbol to its defining module(s)
        sym_to_mods: dict[str, list[str]] = defaultdict(list)
        file_to_mods: dict[str, list[str]] = defaultdict(list)
        for m in mods:
            mid = str(m["module_id"])
            for s in m.get("target_symbols", []):
                sym_to_mods[str(s)].append(mid)
            for sf in m.get("source_files", []):
                file_to_mods[str(sf)].append(mid)

        # Build dependency graph: dep -> caller (translate dep BEFORE caller)
        adj: dict[str, set[str]] = {str(m["module_id"]): set() for m in mods}
        indeg: dict[str, int] = {str(m["module_id"]): 0 for m in mods}

        for m in mods:
            mid = str(m["module_id"])
            src_files = [str(f) for f in m.get("source_files", [])]
            try:
                imp = ws.impact_analysis(changed_files=src_files, depth=2, max_nodes=32, namespace=repo)
                affected = imp.get("affected_files", []) or []
                for af in affected:
                    af_path = af.get("path", "") if isinstance(af, dict) else str(af)
                    for caller_mid in file_to_mods.get(af_path, []):
                        if caller_mid != mid and caller_mid not in adj[mid]:
                            # Avoid breaking natural numeric progression if mutual file overlap exists
                            if mid < caller_mid:
                                adj[mid].add(caller_mid)
                                indeg[caller_mid] += 1
            except Exception:
                pass

        # Kahn's algorithm with deterministic lexicographic tie-breaking (preserves 01..06 natural leaf->caller order)
        ready = sorted([mid for mid, d in indeg.items() if d == 0])
        q = deque(ready)
        seen: set[str] = set()
        while q:
            u = q.popleft()
            if u in seen:
                continue
            seen.add(u)
            ordered.append(id_to_mod[u])
            for v in sorted(adj[u]):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        # Any remaining cycle members appended deterministically
        for mid in sorted(id_to_mod.keys()):
            if mid not in seen:
                ordered.append(id_to_mod[mid])
    return ordered


def _is_noise_rel_path(rel_path: str, src_file_set: set[str]) -> bool:
    if not rel_path or rel_path in src_file_set:
        return False
    p = Path(rel_path)
    if p.name.lower() in _NOISE_FILENAMES:
        return True
    if p.suffix.lower() in _NOISE_SUFFIXES:
        return True
    return False


def _extract_macro_defs_for_refs(src_texts: dict[str, str], ref_names: set[str], max_chars: int = 2400) -> str:
    """Extract `#define` (including multi-line continuations) for referenced C macros from pinned source/header files."""
    if not ref_names:
        return ""
    found_lines: list[str] = []
    seen_defs: set[str] = set()
    total_chars = 0
    for rel, txt in src_texts.items():
        lines = txt.splitlines()
        i = 0
        while i < len(lines):
            ln = lines[i]
            m = re.match(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b", ln)
            if m and m.group(1) in ref_names and m.group(1) not in seen_defs:
                seen_defs.add(m.group(1))
                block = [f"// {rel}:{i + 1}", ln]
                while ln.rstrip().endswith("\\") and (i + 1) < len(lines):
                    i += 1
                    ln = lines[i]
                    block.append(ln)
                chunk = "\n".join(block)
                if total_chars + len(chunk) + 1 > max_chars:
                    break
                found_lines.append(chunk)
                total_chars += len(chunk) + 1
            i += 1
    return "\n".join(found_lines)


def retrieve_kvhawk_context_for_module(
    ws: KVHawkWorkspace,
    module_spec: dict[str, Any],
    *,
    repos_root: str | Path | None = None,
    max_blocks: int = 12,
    max_tokens_budget: int = 3400,
    include_rust_layers: bool = True,
    tenant_salt: str | None = None,
) -> dict[str, Any]:
    """Retrieve compact, dependency-aware blocks from mounted `.kvimage` + live `.kvlayer` via KVHawk.

    Combines:
      1. Tree-sitter `impact_analysis` on `source_files` (pulls headers/macros/callees in same namespace).
      2. Hybrid KVHawk `search` targeting `target_symbols` + C file names (filtering non-C build/doc noise).
      3. Live `.kvlayer` search for already-verified Safe-Rust modules in the same repo.
      4. Pinned target-symbol function windows + referenced `#define` macro extraction from `source_files`.
    """
    t0 = time.perf_counter()
    repo = str(module_spec["repo"])
    mod_id = str(module_spec["module_id"])
    src_files = [str(f) for f in module_spec.get("source_files", [])]
    src_file_set = set(src_files)
    target_syms = [str(s) for s in module_spec.get("target_symbols", [])]

    seen_keys: set[str] = set()
    ranked_blocks: list[dict[str, Any]] = []

    def _add_hit(hit: dict[str, Any], source_tag: str) -> None:
        txt = str(hit.get("text", "")).strip()
        rel = str(hit.get("rel_path", ""))
        if not txt:
            return
        if source_tag not in ("kvlayer_rust", "pinned_focus", "macro_defs") and _is_noise_rel_path(rel, src_file_set):
            return
        key = f"{rel}:{hit.get('start_line', 0)}:{sha256_bytes(txt.encode('utf-8', 'ignore'), tenant_salt=tenant_salt)[:12]}"
        if key in seen_keys:
            return
        seen_keys.add(key)
        ranked_blocks.append({
            "rel_path": rel,
            "symbol": str(hit.get("symbol", "")),
            "start_line": int(hit.get("start_line", 0)),
            "end_line": int(hit.get("end_line", 0)),
            "score": float(hit.get("score", 0.0)),
            "source_tag": source_tag,
            "text": txt,
        })

    # 1) Query per target symbol (highest precision for exact C function/macro/table definitions!)
    for sym in target_syms:
        res = ws.search(
            query=f"{sym} {' '.join(Path(f).name for f in src_files[:3])}",
            top_k=max(4, max_blocks // max(1, len(target_syms))),
            namespace=repo,
            expand_graph=True,
        )
        for h in res.get("hits", []):
            _add_hit(h, f"symbol:{sym}")

    # 2) Broad module query combining all target symbols + source paths
    broad_q = f"{mod_id} {' '.join(target_syms)} {' '.join(src_files)}"
    res_broad = ws.search(query=broad_q, top_k=max_blocks, namespace=repo, expand_graph=True)
    for h in res_broad.get("hits", []):
        _add_hit(h, "broad_search")

    # 3) Tree-sitter impact analysis for transitive header/callee blocks
    impact_files: list[str] = []
    try:
        imp = ws.impact_analysis(changed_files=src_files, depth=2, max_nodes=16, namespace=repo, include_text=True)
        for node in imp.get("nodes", []) or []:
            if isinstance(node, dict) and node.get("text"):
                _add_hit(node, "impact_graph")
            if isinstance(node, dict) and node.get("rel_path"):
                impact_files.append(str(node["rel_path"]))
    except Exception:
        pass

    # 4) Pull any already-verified translated Safe-Rust `.kvlayer` blocks for this repo!
    rust_layer_hits = 0
    if include_rust_layers and ws.list_layers():
        try:
            res_rs = ws.search(
                query=f"translated_rust {repo} {' '.join(target_syms)}",
                top_k=4,
                path_glob=f"translated_rust/{repo}/*",
                expand_graph=False,
            )
            for h in res_rs.get("hits", []):
                _add_hit(h, "kvlayer_rust")
                rust_layer_hits += 1
        except Exception:
            pass

    # 5) ALWAYS ensure exact target C definitions + referenced `#define` macros from pinned source files are included!
    if repos_root is not None:
        r_base = Path(repos_root) / repo
        src_texts: dict[str, str] = {}
        for sf in src_files:
            fp = r_base / sf
            if fp.is_file():
                src_texts[sf] = fp.read_text(encoding="utf-8", errors="replace")

        focused_snippets: list[str] = []
        for sym in target_syms:
            best_loc: tuple[int, str, int] | None = None
            def_rx = re.compile(rf"\b{re.escape(sym)}\s*\(")
            for sf, txt in src_texts.items():
                is_c = sf.endswith(".c")
                for m in def_rx.finditer(txt):
                    # Prefer `.c` implementation with `{` shortly after `(` over `.h` prototype
                    after = txt[m.end() : m.end() + 260]
                    has_body = "{" in after and (";" not in after.split("{", 1)[0])
                    score_loc = (4 if is_c else 1) + (4 if has_body else 0)
                    if best_loc is None or score_loc > best_loc[0]:
                        best_loc = (score_loc, sf, m.start())
                if best_loc is None:
                    pos = txt.find(sym)
                    if pos >= 0:
                        best_loc = (0, sf, pos)
            if best_loc is not None:
                _, sf, pos = best_loc
                txt = src_texts[sf]
                lo = max(0, pos - 400)
                hi = min(len(txt), pos + 2400)
                snippet = f"// File: {sf} (pinned definition window for {sym})\n" + txt[lo:hi]
                focused_snippets.append(snippet)
                _add_hit(
                    {"rel_path": sf, "symbol": sym, "start_line": 0, "end_line": 0, "score": 2.0, "text": snippet},
                    "pinned_focus",
                )

        # Pull referenced `#define` macros from pinned source/header files (fixes LUAI_HASHLIMIT, l_castS2U, etc.!)
        ref_macros: set[str] = set()
        for sn in focused_snippets:
            ref_macros.update(_C_MACRO_REF_RE.findall(sn))
        for b in ranked_blocks:
            if b["rel_path"] in src_file_set:
                ref_macros.update(_C_MACRO_REF_RE.findall(b["text"]))
        macro_txt = _extract_macro_defs_for_refs(src_texts, ref_macros)
        if macro_txt:
            _add_hit(
                {
                    "rel_path": src_files[0] if src_files else "",
                    "symbol": "macro_defs",
                    "start_line": 0,
                    "end_line": 0,
                    "score": 2.5,
                    "text": f"// Pinned C macro definitions referenced by {mod_id}\n{macro_txt}",
                },
                "macro_defs",
            )

    # Sort so live .kvlayer Rust + pinned macros/definitions + exact source_files rank highest; depenalize vendored deps/
    def _rank_key(b: dict[str, Any]) -> tuple[int, float]:
        rel = b["rel_path"]
        tag = b["source_tag"]
        if tag == "kvlayer_rust":
            pri = 4
        elif tag in ("macro_defs", "pinned_focus"):
            pri = 3
        elif rel in src_file_set:
            pri = 2
        elif rel.startswith(("deps/", "third_party/", "tests/", "examples/")):
            pri = 0
        else:
            pri = 1
        return (pri, float(b.get("score", 0.0)))
    ranked_blocks.sort(key=_rank_key, reverse=True)

    # Trim to max_blocks while enforcing approximate token budget (~3.5 chars/tok conservative)
    selected: list[dict[str, Any]] = []
    est_toks = 0
    for blk in ranked_blocks:
        if len(selected) >= max_blocks:
            break
        b_toks = max(1, len(blk["text"]) // 3)
        if selected and (est_toks + b_toks) > max_tokens_budget:
            # Truncate final block cleanly to fit budget if room remains
            rem_chars = max(0, (max_tokens_budget - est_toks) * 3)
            if rem_chars >= 400:
                blk = {**blk, "text": blk["text"][:rem_chars] + "\n// [truncated to active KV budget]"}
                selected.append(blk)
                est_toks += rem_chars // 3
            break
        selected.append(blk)
        est_toks += b_toks

    return {
        "module_id": mod_id,
        "repo": repo,
        "blocks": selected,
        "n_blocks": len(selected),
        "est_tokens": est_toks,
        "rust_layer_hits": rust_layer_hits,
        "impact_files": sorted(set(impact_files))[:16],
        "retrieve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def write_verified_rust_kvlayer(
    ws: KVHawkWorkspace,
    module_id: str,
    repo: str,
    rust_source: str,
    *,
    layer_store_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Commit a verified Safe-Rust translation into a live `.kvlayer` overlay so downstream callers can page it in."""
    rel_path = f"translated_rust/{repo}/{module_id}.rs"
    layer_name = f"rusthawk_{module_id}"
    layer_dir = (Path(layer_store_dir) / layer_name) if layer_store_dir is not None else None
    header = f"// KVHawk Verified Safe-Rust Module: {module_id} (repo={repo})\n"
    return ws.commit_layer(
        name=layer_name,
        files={rel_path: header + rust_source},
        layer_dir=layer_dir,
    )


def extract_rust_code_from_response(raw_text: str) -> str:
    """Extract the Rust `lib.rs` source from an LLM response deterministically."""
    if not raw_text:
        return ""
    fences = _CODE_FENCE_RE.findall(raw_text)
    if fences:
        # Pick the longest fenced block that looks like Rust (or contains #![forbid(unsafe_code)] / pub fn)
        scored = []
        for blk in fences:
            b = blk.strip()
            score = (10000 if "#![forbid(unsafe_code)]" in b else 0) + (1000 if "pub fn " in b else 0) + len(b)
            scored.append((score, b))
        scored.sort(key=lambda x: x[0], reverse=True)
        code = scored[0][1]
    else:
        idx = raw_text.find("#![forbid(unsafe_code)]")
        code = raw_text[idx:].strip() if idx >= 0 else raw_text.strip()

    # Strip any trailing markdown fence artifacts
    if code.endswith("```"):
        code = code[:-3].rstrip()
    return code + "\n"


def check_forbid_unsafe_static(rust_source: str) -> tuple[bool, list[str]]:
    """Deterministically enforce `#![forbid(unsafe_code)]` and zero unsafe/FFI constructs in `translated_core`."""
    reasons: list[str] = []
    if not _UNSAFE_FORBID_RE.search(rust_source):
        reasons.append("missing_forbid_unsafe_code_attribute")
    # Strip comments and replace string literal contents with `""` so `"unsafe fn"` in strings
    # never false-positives while `extern "C"` / `extern "system"` becomes `extern ""` and is caught.
    stripped = re.sub(r"//.*", "", rust_source)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL)
    stripped = _RUST_RAW_STR_RE.sub('""', stripped)
    stripped = _RUST_STR_RE.sub('""', stripped)
    if _UNSAFE_USE_RE.search(stripped):
        reasons.append("forbidden_unsafe_or_ffi_construct_detected")
    return (len(reasons) == 0), reasons


def _cargo_env(shared_target_dir: str | Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    if cargo_bin not in env.get("PATH", ""):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if shared_target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(Path(shared_target_dir).resolve())
    return env


def _run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "returncode": int(proc.returncode),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": 124,
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": f"TIMEOUT after {timeout_s}s",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "timed_out": True,
        }


def verify_rust_workspace(
    ws_dir: str | Path,
    *,
    shared_target_dir: str | Path | None = None,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run all 4 external deterministic verifiers on a RustHawk two-crate workspace.

    1. Static `#![forbid(unsafe_code)]` check on `translated_core/src/lib.rs`
    2. `cargo check --offline`
    3. `cargo clippy --offline -- -D warnings`
    4. `cargo test --offline`
    5. `cargo run --offline --bin diff_harness` (exact byte-for-byte parity vs `gcc` C reference binary)
    """
    ws_p = Path(ws_dir).resolve()
    lib_rs = ws_p / "translated_core" / "src" / "lib.rs"
    src_text = lib_rs.read_text(encoding="utf-8", errors="replace") if lib_rs.is_file() else ""
    env = _cargo_env(shared_target_dir)

    forbid_ok, forbid_reasons = check_forbid_unsafe_static(src_text)
    result: dict[str, Any] = {
        "workspace": str(ws_p),
        "forbid_unsafe_ok": forbid_ok,
        "forbid_unsafe_reasons": forbid_reasons,
        "cargo_check_ok": False,
        "cargo_clippy_ok": False,
        "cargo_test_ok": False,
        "diff_harness_ok": False,
        "diff_total": 0,
        "diff_passed": 0,
        "diff_failed": 0,
        "diff_pass_rate": 0.0,
        "sample_mismatches": [],
        "compiler_stderr": "",
        "clippy_stderr": "",
        "test_stderr": "",
        "diff_stderr": "",
    }
    if not forbid_ok:
        result["compiler_stderr"] = "STATIC_GUARD_FAILED: " + ", ".join(forbid_reasons)
        result["failure_category"] = classify_rusthawk_failure(result)
        return result

    chk = _run_cmd(["cargo", "check", "--offline", "-p", "translated_core"], ws_p, env, timeout_s)
    result["cargo_check_ok"] = chk["returncode"] == 0
    result["compiler_stderr"] = chk["stderr"][-4000:]
    if not result["cargo_check_ok"]:
        result["failure_category"] = classify_rusthawk_failure(result)
        return result

    # Also check full workspace (ensures public signatures match immutable diff_harness!)
    chk_all = _run_cmd(["cargo", "check", "--offline", "--workspace"], ws_p, env, timeout_s)
    if chk_all["returncode"] != 0:
        result["cargo_check_ok"] = False
        result["compiler_stderr"] = chk_all["stderr"][-4000:]
        result["failure_category"] = classify_rusthawk_failure(result)
        return result

    clp = _run_cmd(
        ["cargo", "clippy", "--offline", "-p", "translated_core", "--", "-D", "warnings"],
        ws_p,
        env,
        timeout_s,
    )
    result["cargo_clippy_ok"] = clp["returncode"] == 0
    result["clippy_stderr"] = clp["stderr"][-4000:]

    tst = _run_cmd(["cargo", "test", "--offline", "--workspace"], ws_p, env, timeout_s)
    result["cargo_test_ok"] = tst["returncode"] == 0
    result["test_stderr"] = (tst["stderr"] + "\n" + tst["stdout"])[-4000:]

    dif = _run_cmd(["cargo", "run", "--offline", "--quiet", "--bin", "diff_harness"], ws_p, env, timeout_s)
    result["diff_stderr"] = dif["stderr"][-2000:]
    stdout_lines = [ln.strip() for ln in dif["stdout"].splitlines() if ln.strip()]
    if stdout_lines:
        try:
            summary = json.loads(stdout_lines[-1])
            result["diff_total"] = int(summary.get("total", 0))
            result["diff_passed"] = int(summary.get("passed", 0))
            result["diff_failed"] = int(summary.get("failed", 0))
            result["diff_pass_rate"] = float(summary.get("pass_rate", 0.0))
            result["sample_mismatches"] = list(summary.get("sample_mismatches", []))[:5]
        except json.JSONDecodeError:
            result["diff_stderr"] += f"\nNON_JSON_STDOUT: {stdout_lines[-1][:500]}"

    result["diff_harness_ok"] = (
        dif["returncode"] == 0
        and result["diff_total"] > 0
        and result["diff_failed"] == 0
    )
    result["all_gates_passed"] = bool(
        result["forbid_unsafe_ok"]
        and result["cargo_check_ok"]
        and result["cargo_clippy_ok"]
        and result["cargo_test_ok"]
        and result["diff_harness_ok"]
    )
    result["failure_category"] = classify_rusthawk_failure(result)
    return result


def classify_rusthawk_failure(verify_result: dict[str, Any]) -> str:
    """Deterministic Phase-B failure taxonomy classifier used to hard-gate Phase C (`E_129`).

    Categories:
      - `passed`: all 4 gates (`forbid_unsafe`, `check`, `clippy -D warnings`, `test`, 100% `diff_harness`) passed.
      - `rust_borrow_idiom_errors`: failed static unsafe guard, `rustc` borrow/lifetime/ownership/type/syntax errors,
        or `clippy -D warnings` lint violations.
      - `c_context_semantic_errors`: compiled cleanly in safe Rust (`cargo check` OK) but failed byte-for-byte
        differential parity against `gcc` C reference binary (`diff_harness`), or failed due to wrong C constant/API semantics.
    """
    if verify_result.get("all_gates_passed"):
        return "passed"

    if not verify_result.get("forbid_unsafe_ok", False):
        return "rust_borrow_idiom_errors"

    if not verify_result.get("cargo_check_ok", False):
        stderr = str(verify_result.get("compiler_stderr", ""))
        codes = set(_RUSTC_ERR_CODE_RE.findall(stderr))
        # Missing identifier / mismatched API signature from diff_harness could still be C-context or Rust idiom;
        # borrow/ownership/lifetime/type/trait codes are strictly rust_borrow_idiom_errors.
        if codes & _RUST_BORROW_IDIOM_CODES:
            return "rust_borrow_idiom_errors"
        if any(k in stderr.lower() for k in ("borrow", "lifetime", "moved value", "cannot assign", "cannot borrow", "expected ", "mismatched types")):
            return "rust_borrow_idiom_errors"
        # Missing constant/function/type not found in scope (E0425/E0412/E0422/E0433) from missing C header context
        if codes and codes.issubset({"E0412", "E0422", "E0425", "E0432", "E0433"}):
            return "c_context_semantic_errors"
        return "rust_borrow_idiom_errors"

    if not verify_result.get("diff_harness_ok", False):
        # Compiled cleanly in Safe Rust, diverged semantically from C reference!
        return "c_context_semantic_errors"

    if not verify_result.get("cargo_clippy_ok", False):
        return "rust_borrow_idiom_errors"

    if not verify_result.get("cargo_test_ok", False):
        return "c_context_semantic_errors"

    return "c_context_semantic_errors"


def build_feedback_message(verify_result: dict[str, Any], attempt: int) -> str:
    """Build deterministic compiler/clippy/diff_harness feedback for retry attempt `attempt+1`."""
    diff_ok = bool(verify_result.get("diff_harness_ok"))
    clippy_ok = bool(verify_result.get("cargo_clippy_ok"))
    chk_ok = bool(verify_result.get("cargo_check_ok"))
    passed = int(verify_result.get("diff_passed", 0))
    total = int(verify_result.get("diff_total", 0))

    if chk_ok and diff_ok and not clippy_ok:
        parts = [
            f"Attempt {attempt} ALREADY PASSED 100% of differential tests ({passed}/{total} vectors byte-exact!) "
            f"and ONLY failed `cargo clippy -- -D warnings`. "
            f"Keep the EXACT working algorithm from your previous `lib.rs` and apply ONLY the minimal surgical edits "
            f"needed to silence these clippy warnings (do NOT rewrite logic from scratch):",
            "- CLIPPY (`-D warnings`) ERRORS:\n" + str(verify_result.get("clippy_stderr", ""))[-2000:],
        ]
        return "\n".join(parts)

    parts = [f"Attempt {attempt} verification FAILED (category={verify_result.get('failure_category')}). Fix ALL issues in your previous `lib.rs` and output the complete `#![forbid(unsafe_code)]` `lib.rs`:"]
    if not verify_result.get("forbid_unsafe_ok"):
        parts.append(f"- STATIC GUARD ERROR: {verify_result.get('forbid_unsafe_reasons')}. Must start with `#![forbid(unsafe_code)]` and use ZERO `unsafe` or `extern` FFI.")
    if not chk_ok:
        parts.append("- RUSTC COMPILE ERRORS:\n" + str(verify_result.get("compiler_stderr", ""))[-2200:])
    else:
        if not clippy_ok:
            parts.append("- CLIPPY (`-D warnings`) ERRORS:\n" + str(verify_result.get("clippy_stderr", ""))[-1600:])
        if not diff_ok:
            if total == 0:
                parts.append(
                    "- RUNTIME PANIC / CRASH IN `diff_harness` (exited before emitting vector summary; "
                    "check integer overflow e.g. `i64::MIN / -1`, shift >= 64, or slice bounds!). STDERR:\n"
                    + str(verify_result.get("diff_stderr", ""))[-1600:]
                )
            else:
                mismatches = json.dumps(verify_result.get("sample_mismatches", [])[:5], indent=2)
                parts.append(
                    f"- DIFFERENTIAL PARITY FAILED vs `gcc` C reference ({passed}/{total} vectors passed). "
                    f"First mismatches (expected = C reference output, actual = your Rust output):\n{mismatches}"
                )
                if verify_result.get("diff_stderr"):
                    parts.append("- DIFF HARNESS STDERR:\n" + str(verify_result.get("diff_stderr", ""))[-600:])
    return "\n".join(parts)


def attempt_rank_key(vr: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    """Deterministic attempt quality ranking so retries never clobber a superior earlier attempt."""
    return (
        int(bool(vr.get("all_gates_passed"))),
        int(bool(vr.get("diff_harness_ok"))),
        int(bool(vr.get("forbid_unsafe_ok") and vr.get("cargo_check_ok"))),
        int(vr.get("diff_passed", 0)),
        int(bool(vr.get("cargo_clippy_ok"))),
        int(bool(vr.get("forbid_unsafe_ok"))),
    )


def is_better_attempt(cand: dict[str, Any], best: dict[str, Any] | None) -> bool:
    if not best:
        return True
    return attempt_rank_key(cand) > attempt_rank_key(best)


def summarize_rusthawk_arm(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Phase B metrics across tracks without dropping failed/crashing modules from vector denominators."""
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        tot_vec = sum(int(r.get("diff_total") or r.get("vector_count") or 0) for r in rows)
        pas_vec = sum(int(r.get("diff_passed", 0)) for r in rows)
        any_compile = sum(
            1 for r in rows
            if any(a.get("forbid_unsafe_ok") and a.get("cargo_check_ok") for a in r.get("attempts", []))
            or r.get("forbid_unsafe_compile_ok")
        )
        any_clippy = sum(
            1 for r in rows
            if any(a.get("cargo_clippy_ok") for a in r.get("attempts", [])) or r.get("clippy_ok")
        )
        any_100diff = sum(
            1 for r in rows
            if any(a.get("diff_harness_ok") for a in r.get("attempts", []))
            or (int(r.get("diff_total", 0)) > 0 and int(r.get("diff_passed", 0)) == int(r.get("diff_total", 0)))
        )
        return {
            "n_modules": len(rows),
            "forbid_unsafe_compile_passed": sum(1 for r in rows if r["forbid_unsafe_compile_ok"]),
            "forbid_unsafe_compile_rate": round(sum(1 for r in rows if r["forbid_unsafe_compile_ok"]) / n, 4),
            "any_attempt_compile_passed": any_compile,
            "any_attempt_compile_rate": round(any_compile / n, 4),
            "clippy_passed": sum(1 for r in rows if r["clippy_ok"]),
            "clippy_rate": round(sum(1 for r in rows if r["clippy_ok"]) / n, 4),
            "any_attempt_clippy_passed": any_clippy,
            "any_attempt_clippy_rate": round(any_clippy / n, 4),
            "any_attempt_100pct_diff": any_100diff,
            "pass_at_1": sum(1 for r in rows if r["pass_at_1"]),
            "pass_at_1_rate": round(sum(1 for r in rows if r["pass_at_1"]) / n, 4),
            "pass_at_3": sum(1 for r in rows if r["pass_at_3"]),
            "pass_at_3_rate": round(sum(1 for r in rows if r["pass_at_3"]) / n, 4),
            "vectors_passed": pas_vec,
            "vectors_total": tot_vec,
            "vector_pass_rate": round(pas_vec / max(1, tot_vec), 4),
            "mean_e2e_s": round(float(statistics.fmean([r["e2e_s"] for r in rows])), 2) if rows else 0.0,
            "median_paged_tokens": round(float(statistics.median([r.get("paged_tokens", r.get("prompt_tokens", 0)) for r in rows])), 1) if rows else 0.0,
            "max_peak_vram_gib": round(max((r["peak_vram_gib"] for r in rows), default=0.0), 3),
            "failure_taxonomy": {
                "passed": sum(1 for r in rows if r["pass_at_3"]),
                "rust_borrow_idiom_errors": sum(1 for r in rows if (not r["pass_at_3"]) and r["final_failure_category"] == "rust_borrow_idiom_errors"),
                "c_context_semantic_errors": sum(1 for r in rows if (not r["pass_at_3"]) and r["final_failure_category"] == "c_context_semantic_errors"),
            },
        }

    b1 = [r for r in results if r.get("track") == "track_b1_cjson"]
    b2 = [r for r in results if r.get("track") == "track_b2_modules"]
    by_repo = {rp: _agg([r for r in b2 if r.get("repo") == rp]) for rp in ("lua", "redis", "libexpat")}
    return {
        "overall": _agg(results),
        "track_b1_cjson": _agg(b1),
        "track_b2_modules": _agg(b2),
        "track_b2_by_repo": by_repo,
    }


def evaluate_phase_c_gate(
    arm2_module_results: list[dict[str, Any]],
    remaining_cu: float,
    *,
    min_remaining_cu: float = 8.0,
) -> dict[str, Any]:
    """Hard-gate Phase C (`E_129` Plug-In Expert, `<= 10 CU`) on remaining CU AND Phase B failure taxonomy.

    Rules (authoritative from mission spec):
      1. Auto-skip if `remaining_cu < 8.0`.
      2. Count final Arm-2 failures by category: `rust_borrow_idiom_errors` vs `c_context_semantic_errors`.
      3. If `cJSON` passed AND Track B2 already has strong differential parity (`>= 15/18` = 83.3%),
         skip Phase C cleanly and save the 10 CU!
      4. Otherwise, trigger Phase C ONLY IF `rust_borrow_idiom_errors > c_context_semantic_errors`
         (failures are dominated by Rust borrow-checker/idiom errors rather than C-context/semantic errors).
    """
    b1_res = [r for r in arm2_module_results if r.get("track") == "track_b1_cjson"]
    b2_res = [r for r in arm2_module_results if r.get("track") == "track_b2_modules"]

    b1_pass = sum(1 for r in b1_res if r.get("pass_at_3"))
    b2_pass = sum(1 for r in b2_res if r.get("pass_at_3"))
    n_rust_err = sum(1 for r in arm2_module_results if (not r.get("pass_at_3")) and r.get("final_failure_category") == "rust_borrow_idiom_errors")
    n_c_err = sum(1 for r in arm2_module_results if (not r.get("pass_at_3")) and r.get("final_failure_category") == "c_context_semantic_errors")
    n_failed = sum(1 for r in arm2_module_results if not r.get("pass_at_3"))

    strong_parity = (len(b1_res) > 0 and b1_pass == len(b1_res)) and (len(b2_res) > 0 and b2_pass >= max(1, int(round(0.833 * len(b2_res)))))

    if remaining_cu < min_remaining_cu:
        trigger = False
        reason = f"SKIP_LOW_CU: remaining_cu={remaining_cu:.2f} < {min_remaining_cu:.2f}"
    elif n_failed == 0 or strong_parity:
        trigger = False
        reason = f"SKIP_STRONG_PARITY: cJSON={b1_pass}/{len(b1_res)}, B2={b2_pass}/{len(b2_res)} already cleared target without E_129"
    elif n_rust_err > n_c_err:
        trigger = True
        reason = (
            f"TRIGGER_E129: remaining_cu={remaining_cu:.2f} >= {min_remaining_cu:.2f} AND "
            f"failures dominated by rust_borrow_idiom_errors ({n_rust_err} vs c_context_semantic_errors={n_c_err})"
        )
    else:
        trigger = False
        reason = (
            f"SKIP_NOT_RUST_IDIOM_DOMINATED: failures NOT dominated by rust_borrow_idiom_errors "
            f"(rust_borrow_idiom_errors={n_rust_err} <= c_context_semantic_errors={n_c_err})"
        )

    return {
        "trigger_phase_c": trigger,
        "reason": reason,
        "remaining_cu": round(float(remaining_cu), 3),
        "min_remaining_cu": float(min_remaining_cu),
        "b1_pass": b1_pass,
        "b1_total": len(b1_res),
        "b2_pass": b2_pass,
        "b2_total": len(b2_res),
        "n_failed": n_failed,
        "rust_borrow_idiom_errors": n_rust_err,
        "c_context_semantic_errors": n_c_err,
    }
