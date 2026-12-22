"""Surgical AST-validated symbol editing and cross-file reference lookup (zero PyTorch)."""
from __future__ import annotations

import ast
import difflib
import hashlib
import io
import os
import re
import tempfile
import textwrap
import tokenize
from pathlib import Path
from typing import Any

from .firewall import IgnoreFirewall
from .symbol_graph import SymbolDef, extract_file_symbol_defs

_VALID_EDIT_MODES = frozenset({"replace", "insert_after", "insert_before", "delete"})
_MAX_SCAN_BYTES = 2 * 1024 * 1024


def _qual_name(sd: SymbolDef) -> str:
    if sd.scope:
        return f"{sd.scope.replace('::', '.')}.{sd.name}"
    return sd.name


def _resolve_target_symbol(
    symbols: list[SymbolDef],
    symbol_name: str,
) -> tuple[SymbolDef | None, str | None, list[str]]:
    """Resolve `symbol_name` (`func`, `ClassName`, or `ClassName.method`) against parsed symbols."""
    query = str(symbol_name or "").strip().replace("::", ".")
    if not query:
        return None, "empty_symbol_name", [_qual_name(s) for s in symbols]

    if "." in query:
        exact = [s for s in symbols if _qual_name(s) == query]
        if not exact:
            exact = [s for s in symbols if _qual_name(s).endswith("." + query)]
        if len(exact) == 1:
            return exact[0], None, []
        if len(exact) > 1:
            cands = [f"{_qual_name(s)}@L{s.start_line}" for s in exact]
            return None, "ambiguous_symbol", cands
        return None, "symbol_not_found", [_qual_name(s) for s in symbols]

    top_matches = [s for s in symbols if not s.scope and s.name == query]
    if len(top_matches) == 1:
        return top_matches[0], None, []
    if len(top_matches) > 1:
        return None, "ambiguous_symbol", [f"{_qual_name(s)}@L{s.start_line}" for s in top_matches]

    any_matches = [s for s in symbols if s.name == query]
    if len(any_matches) == 1:
        return any_matches[0], None, []
    if len(any_matches) > 1:
        return None, "ambiguous_symbol", [_qual_name(s) for s in any_matches]

    return None, "symbol_not_found", [_qual_name(s) for s in symbols]


def _format_indented_block(raw_source: str, indent: str, eol: str) -> list[str]:
    normalized = str(raw_source or "").replace("\r\n", "\n").replace("\r", "\n")
    dedented = textwrap.dedent(normalized).strip("\n")
    if not dedented:
        return []
    out: list[str] = []
    for ln in dedented.split("\n"):
        if ln.strip():
            out.append(f"{indent}{ln}{eol}")
        else:
            out.append(eol)
    return out


def _atomic_write_utf8(target: Path, text: str) -> None:
    data = text.encode("utf-8")
    mode = None
    try:
        mode = target.stat().st_mode & 0o777
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def edit_symbol_in_file(
    root: str | Path,
    rel_path: str,
    symbol_name: str,
    new_source: str = "",
    *,
    mode: str = "replace",
    dry_run: bool = False,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Surgically replace, insert before/after, or delete a named symbol with syntax validation and atomic write."""
    eff_mode = str(mode or "replace").strip().lower()
    if eff_mode not in _VALID_EDIT_MODES:
        return {
            "ok": False,
            "error": f"Invalid mode {mode!r}; expected one of {sorted(_VALID_EDIT_MODES)}",
            "path": str(rel_path),
            "symbol": str(symbol_name),
            "mode": eff_mode,
            "dry_run": bool(dry_run),
        }

    root_p = Path(root).expanduser().resolve()
    try:
        target = (root_p / str(rel_path)).resolve()
        norm_rel = target.relative_to(root_p).as_posix()
    except (OSError, ValueError):
        return {
            "ok": False,
            "error": f"Path escapes workspace root: {rel_path}",
            "path": str(rel_path),
            "symbol": str(symbol_name),
            "mode": eff_mode,
            "dry_run": bool(dry_run),
        }

    if not target.is_file():
        return {
            "ok": False,
            "error": f"File not found: {norm_rel}",
            "path": norm_rel,
            "symbol": str(symbol_name),
            "mode": eff_mode,
            "dry_run": bool(dry_run),
        }

    raw_bytes = target.read_bytes()
    sha256_before = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None:
        exp = str(expected_sha256).strip().lower()
        mismatch = (sha256_before != exp) if len(exp) == 64 else (not sha256_before.startswith(exp))
        if mismatch:
            return {
                "ok": False,
                "error": f"sha256_mismatch: expected {exp}, got {sha256_before}",
                "path": norm_rel,
                "symbol": str(symbol_name),
                "mode": eff_mode,
                "sha256_before": sha256_before,
                "dry_run": bool(dry_run),
            }

    source = raw_bytes.decode("utf-8", errors="replace")
    info = extract_file_symbol_defs(norm_rel, source)
    symbols: list[SymbolDef] = list(info.get("symbols") or [])

    sd, err_code, candidates = _resolve_target_symbol(symbols, symbol_name)
    if sd is None:
        return {
            "ok": False,
            "error": err_code or "symbol_not_found",
            "candidates": candidates,
            "path": norm_rel,
            "symbol": str(symbol_name),
            "mode": eff_mode,
            "sha256_before": sha256_before,
            "dry_run": bool(dry_run),
        }

    eol = "\r\n" if "\r\n" in source else "\n"
    orig_lines = source.splitlines(keepends=True)
    sl_idx = max(0, sd.start_line - 1)
    el_idx = min(len(orig_lines), sd.end_line)

    base_indent = ""
    for ln in orig_lines[sl_idx:el_idx]:
        if ln.strip():
            m = re.match(r"^([ \t]*)", ln)
            base_indent = m.group(1) if m else ""
            break

    resolved_label = _qual_name(sd)

    if eff_mode == "delete":
        before = list(orig_lines[:sl_idx])
        after = list(orig_lines[el_idx:])
        # Collapse one redundant blank separator left behind by deletion.
        if before and after and not before[-1].strip() and not after[0].strip():
            after = after[1:]
        elif not before and after and not after[0].strip():
            after = after[1:]
        updated_lines = before + after
        new_start = sd.start_line
        new_end = max(0, sd.start_line - 1)
    else:
        new_block = _format_indented_block(new_source, base_indent, eol)
        if not new_block:
            return {
                "ok": False,
                "error": f"new_source cannot be empty for mode={eff_mode!r}",
                "path": norm_rel,
                "symbol": resolved_label,
                "mode": eff_mode,
                "sha256_before": sha256_before,
                "dry_run": bool(dry_run),
            }

        if eff_mode == "replace":
            if el_idx == len(orig_lines) and orig_lines and not orig_lines[-1].endswith(("\n", "\r")):
                new_block[-1] = new_block[-1].rstrip("\r\n")
            updated_lines = orig_lines[:sl_idx] + new_block + orig_lines[el_idx:]
            new_start = sd.start_line
            new_end = new_start + len(new_block) - 1
        elif eff_mode == "insert_after":
            prefix = list(orig_lines[:el_idx])
            if prefix and not prefix[-1].endswith(("\n", "\r")):
                prefix[-1] = prefix[-1] + eol
            sep = [eol] if (prefix and prefix[-1].strip()) else []
            suffix = list(orig_lines[el_idx:])
            if suffix and suffix[0].strip():
                tail_sep = [eol]
            else:
                tail_sep = []
            updated_lines = prefix + sep + new_block + tail_sep + suffix
            new_start = len(prefix) + len(sep) + 1
            new_end = new_start + len(new_block) - 1
        else:  # insert_before
            prefix = list(orig_lines[:sl_idx])
            sep = [eol] if (prefix and prefix[-1].strip()) else []
            updated_lines = prefix + sep + new_block + [eol] + orig_lines[sl_idx:]
            new_start = len(prefix) + len(sep) + 1
            new_end = new_start + len(new_block) - 1

    updated_text = "".join(updated_lines)
    if norm_rel.endswith((".py", ".pyi")):
        try:
            ast.parse(updated_text)
        except SyntaxError as exc:
            return {
                "ok": False,
                "error": f"SyntaxError: {exc.msg} (line {exc.lineno})",
                "path": norm_rel,
                "symbol": resolved_label,
                "mode": eff_mode,
                "old_lines": [sd.start_line, sd.end_line],
                "sha256_before": sha256_before,
                "dry_run": bool(dry_run),
            }

    sha256_after = hashlib.sha256(updated_text.encode("utf-8")).hexdigest()
    diff = "".join(
        difflib.unified_diff(
            orig_lines,
            updated_lines,
            fromfile=f"a/{norm_rel}",
            tofile=f"b/{norm_rel}",
        )
    )

    if not dry_run and updated_text != source:
        _atomic_write_utf8(target, updated_text)

    return {
        "ok": True,
        "path": norm_rel,
        "symbol": resolved_label,
        "mode": eff_mode,
        "old_lines": [sd.start_line, sd.end_line],
        "new_lines": [new_start, new_end],
        "diff": diff,
        "sha256_before": sha256_before,
        "sha256_after": sha256_after,
        "dry_run": bool(dry_run),
    }


def _collect_repo_sources(root_p: Path) -> dict[str, str]:
    fw = IgnoreFirewall(root_p, block_secrets=True)
    out: dict[str, str] = {}
    for cur_dir, dirnames, filenames in os.walk(root_p):
        cur_p = Path(cur_dir)
        rel_dir = cur_p.relative_to(root_p).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            rel_sub = f"{rel_dir}/{d}" if rel_dir else d
            skip, _ = fw.should_skip(rel_sub, is_dir=True)
            if not skip:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            rel_file = f"{rel_dir}/{fname}" if rel_dir else fname
            skip, _ = fw.should_skip(rel_file, is_dir=False)
            if skip:
                continue
            fpath = cur_p / fname
            try:
                if fpath.stat().st_size > _MAX_SCAN_BYTES:
                    continue
                raw = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            out[rel_file] = raw.decode("utf-8", errors="replace")
    return out


def _enclosing_symbol(symbols: list[SymbolDef], line_no: int) -> str | None:
    best: SymbolDef | None = None
    for sd in symbols:
        if sd.start_line <= line_no <= sd.end_line:
            if best is None or (sd.end_line - sd.start_line) < (best.end_line - best.start_line):
                best = sd
    return _qual_name(best) if best is not None else None


def _def_header_lines(lines: list[str], sd: SymbolDef, target_ident: str) -> set[int]:
    """Return 1-based line number(s) of the definition header (excluding decorators) for `sd`."""
    pat = re.compile(rf"\b{re.escape(target_ident)}\b")
    for ln in range(sd.start_line, min(len(lines), sd.end_line) + 1):
        txt = lines[ln - 1].lstrip()
        if txt.startswith("@"):
            continue
        if pat.search(lines[ln - 1]):
            return {ln}
    return {sd.start_line}


def _scan_python_ident_occurrences(source: str, ident: str) -> list[tuple[int, int]]:
    hits: list[tuple[int, int]] = []
    try:
        toks = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok_type, tok_str, start, _end, _line in toks:
            if tok_type == tokenize.NAME and tok_str == ident:
                hits.append((int(start[0]), int(start[1]) + 1))
        return hits
    except (tokenize.TokenError, IndentationError):
        return _scan_regex_ident_occurrences(source, ident, comment_prefix="#")


def _scan_regex_ident_occurrences(
    source: str,
    ident: str,
    *,
    comment_prefix: str | None = None,
) -> list[tuple[int, int]]:
    is_lean = comment_prefix == "--"
    if is_lean or "'" in ident:
        pat = re.compile(rf"(?<![A-Za-z0-9_']){re.escape(ident)}(?![A-Za-z0-9_'])")
    else:
        pat = re.compile(rf"\b{re.escape(ident)}\b")
    hits: list[tuple[int, int]] = []
    if is_lean:
        from .lean_parser import _mask_lean_comments_and_strings

        scan_lines = _mask_lean_comments_and_strings(source.splitlines())
        for idx, scan_ln in enumerate(scan_lines, start=1):
            for m in pat.finditer(scan_ln):
                hits.append((idx, m.start() + 1))
        return hits

    for idx, raw_ln in enumerate(source.splitlines(), start=1):
        stripped = raw_ln.lstrip()
        if stripped.startswith(("#", "//", "/*", "*")):
            continue
        scan_ln = raw_ln
        if comment_prefix and comment_prefix in raw_ln:
            # Strip trailing comment if outside quotes (best-effort)
            c_idx = raw_ln.find(comment_prefix)
            if c_idx >= 0 and raw_ln[:c_idx].count('"') % 2 == 0 and raw_ln[:c_idx].count("'") % 2 == 0:
                scan_ln = raw_ln[:c_idx]
        for m in pat.finditer(scan_ln):
            hits.append((idx, m.start() + 1))
    return hits


def find_symbol_references(
    root: str | Path,
    symbol_name: str,
    *,
    max_results: int = 50,
    files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Find exact definitions and cross-file word-boundary references for a symbol."""
    raw_query = str(symbol_name or "").strip().replace("::", ".")
    if not raw_query:
        return {
            "ok": False,
            "error": "empty_symbol_name",
            "symbol": raw_query,
            "total_matches": 0,
            "truncated": False,
            "references": [],
        }

    if "." in raw_query:
        target_scope, target_ident = raw_query.rsplit(".", 1)
    else:
        target_scope, target_ident = "", raw_query

    if files is not None:
        sources = {str(k).replace("\\", "/").lstrip("./"): str(v) for k, v in files.items()}
    else:
        root_p = Path(root).expanduser().resolve()
        if not root_p.is_dir():
            return {
                "ok": False,
                "error": f"Workspace root not found: {root}",
                "symbol": raw_query,
                "total_matches": 0,
                "truncated": False,
                "references": [],
            }
        sources = _collect_repo_sources(root_p)

    defs_out: list[dict[str, Any]] = []
    refs_out: list[dict[str, Any]] = []

    for rel_path in sorted(sources):
        src = sources[rel_path]
        if target_ident not in src:
            continue
        lines = src.splitlines()
        info = extract_file_symbol_defs(rel_path, src)
        symbols: list[SymbolDef] = list(info.get("symbols") or [])

        def_lines: set[int] = set()
        for sd in symbols:
            if sd.name != target_ident:
                continue
            if target_scope:
                scope_norm = sd.scope.replace("::", ".")
                if scope_norm != target_scope and not scope_norm.endswith("." + target_scope):
                    continue
            def_lines.update(_def_header_lines(lines, sd, target_ident))

        is_lean_file = rel_path.lower().endswith(".lean")
        lean_opened_target = False
        if is_lean_file and target_scope:
            from .lean_parser import parse_lean_source

            opened_ns = parse_lean_source(src).open_namespaces
            lean_opened_target = any(
                ns == target_scope or ns.endswith("." + target_scope) for ns in opened_ns
            )

        if rel_path.endswith((".py", ".pyi")):
            occs = _scan_python_ident_occurrences(src, target_ident)
        else:
            if is_lean_file:
                cpref = "--"
            elif rel_path.endswith((".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".c", ".cpp", ".h")):
                cpref = "//"
            else:
                cpref = "#"
            occs = _scan_regex_ident_occurrences(src, target_ident, comment_prefix=cpref)

        for line_no, col_no in occs:
            if not (1 <= line_no <= len(lines)):
                continue
            ln_txt = lines[line_no - 1]
            is_def = line_no in def_lines
            enclosing = _enclosing_symbol(symbols, line_no)

            if target_scope and not is_def:
                before = ln_txt[: max(0, col_no - 1)]
                in_scope = enclosing is not None and (
                    enclosing == target_scope
                    or enclosing.startswith(target_scope + ".")
                    or ("." + target_scope + ".") in enclosing
                )
                has_attr = before.rstrip().endswith(".")
                if not (in_scope or has_attr or lean_opened_target):
                    continue

            item = {
                "path": rel_path,
                "line": line_no,
                "col": col_no,
                "snippet": ln_txt.strip()[:240],
                "is_definition": is_def,
                "enclosing_symbol": enclosing,
            }
            if is_def:
                defs_out.append(item)
            else:
                refs_out.append(item)

    all_matches = defs_out + refs_out
    cap = max(1, int(max_results))
    return {
        "ok": True,
        "symbol": raw_query,
        "total_matches": len(all_matches),
        "truncated": len(all_matches) > cap,
        "references": all_matches[:cap],
    }
