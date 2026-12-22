"""Token-budgeted 3-tier AST skeletonization packer (zero PyTorch, cross-platform)."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Sequence

from .ast_chunker import HAS_TREE_SITTER, _get_parser, detect_language

_VALID_DETAILS = frozenset({"full", "focused", "skeleton"})

_SKIP_HEADER_KW = frozenset({
    "if", "elif", "else", "for", "while", "switch", "case", "catch", "try",
    "return", "yield", "throw", "raise", "match", "with", "import", "from",
})


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimate (~4 chars/token, zero external dependencies)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class SkeletonSymbol:
    """Parsed top-level or member symbol span for 3-tier skeleton packing."""

    name: str
    kind: str
    start_line: int
    end_line: int
    sig_end_line: int
    docstring_end_line: int | None = None
    scope: str = ""


def _docstring_end_line_py(node: ast.AST) -> int | None:
    body = getattr(node, "body", None)
    if not body:
        return None
    first = body[0]
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
        if isinstance(first.value.value, str):
            return int(getattr(first, "end_lineno", first.lineno) or first.lineno)
    return None


def _python_ast_signature_end(lines: list[str], start_line: int, end_line: int, doc_end: int | None) -> int:
    """Find the 1-based line where a Python def/class signature header finishes (`:`)."""
    limit = min(end_line, (doc_end - 1) if doc_end else end_line, start_line + 12)
    paren_depth = 0
    for lno in range(start_line, limit + 1):
        line = lines[lno - 1]
        in_sq = False
        in_dq = False
        esc = False
        for ch in line:
            if esc:
                esc = False
                continue
            if ch == "\\" and (in_sq or in_dq):
                esc = True
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif not in_sq and not in_dq:
                if ch == "#":
                    break
                if ch in "([{":
                    paren_depth += 1
                elif ch in ")]}":
                    paren_depth = max(0, paren_depth - 1)
                elif ch == ":" and paren_depth == 0:
                    return lno
    return start_line


def _parse_python_skeleton_symbols(source: str) -> list[SkeletonSymbol]:
    lines = source.splitlines()
    if not lines:
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    out: list[SkeletonSymbol] = []

    def _visit(node: ast.AST, scope: str = "") -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            decs = getattr(node, "decorator_list", None) or []
            start_l = min([int(node.lineno)] + [int(d.lineno) for d in decs if hasattr(d, "lineno")])
            end_l = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
            doc_end = _docstring_end_line_py(node)
            sig_end = _python_ast_signature_end(lines, int(node.lineno), end_l, doc_end)
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            if scope and kind == "function":
                kind = "method"
            out.append(
                SkeletonSymbol(
                    name=str(node.name),
                    kind=kind,
                    start_line=start_l,
                    end_line=end_l,
                    sig_end_line=sig_end,
                    docstring_end_line=doc_end,
                    scope=scope,
                )
            )
            if isinstance(node, ast.ClassDef):
                next_scope = f"{scope}::{node.name}" if scope else str(node.name)
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        _visit(child, next_scope)
            return

        for child in ast.iter_child_nodes(node):
            _visit(child, scope)

    for top in getattr(tree, "body", ()):
        _visit(top, "")
    out.sort(key=lambda s: (s.start_line, -s.end_line))
    return out


def _parse_treesitter_skeleton_symbols(source: str, lang: str) -> list[SkeletonSymbol]:
    parser = _get_parser(lang)
    if parser is None:
        return []
    raw_bytes = source.encode("utf-8", errors="replace")
    try:
        tree = parser.parse(raw_bytes)
    except Exception:
        return []

    lines = source.splitlines()
    n_lines = len(lines)
    if n_lines == 0:
        return []

    from .ast_chunker import _CONTAINER_TYPES, _DECL_TYPES, _SINGLE_WRAPPERS, _TRANSPARENT_WRAPPERS, _extract_symbol_and_kind

    out: list[SkeletonSymbol] = []

    def _sig_end_brace(start_l: int, end_l: int) -> int:
        limit = min(end_l, start_l + 8)
        for lno in range(start_l, limit + 1):
            ln = lines[lno - 1]
            if "{" in ln or ";" in ln:
                return lno
        return start_l

    def _walk(node: Any, scope: str = "") -> None:
        ntype = node.type
        if ntype in _TRANSPARENT_WRAPPERS:
            for ch in node.children:
                _walk(ch, scope)
            return
        actual = node
        if ntype in _SINGLE_WRAPPERS:
            for ch in node.children:
                if ch.type not in ("decorator", "comment", "@", "export", "default"):
                    actual = ch
                    break
        atype = actual.type
        if atype in _CONTAINER_TYPES or atype in _DECL_TYPES:
            sym_name, sym_kind = _extract_symbol_and_kind(raw_bytes, actual)
            if sym_name:
                start_l = max(1, int(node.start_point[0]) + 1)
                end_l = min(n_lines, int(node.end_point[0]) + 1)
                sig_end = _sig_end_brace(start_l, end_l)
                out.append(
                    SkeletonSymbol(
                        name=sym_name,
                        kind=sym_kind or atype,
                        start_line=start_l,
                        end_line=end_l,
                        sig_end_line=sig_end,
                        docstring_end_line=None,
                        scope=scope,
                    )
                )
                if atype in _CONTAINER_TYPES:
                    nxt = f"{scope}::{sym_name}" if scope else sym_name
                    for ch in actual.children:
                        _walk(ch, nxt)
                return
        for ch in node.children:
            _walk(ch, scope)

    _walk(tree.root_node, "")
    out.sort(key=lambda s: (s.start_line, -s.end_line))
    return out


def _parse_regex_skeleton_symbols(source: str, lang: str | None) -> list[SkeletonSymbol]:
    lines = source.splitlines()
    n_lines = len(lines)
    if n_lines == 0:
        return []

    def _brace_end(start_idx: int) -> int:
        depth = 0
        opened = False
        for i in range(start_idx, n_lines):
            s = lines[i]
            for ch in s:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
                    if opened and depth <= 0:
                        return i + 1
            if not opened and i > start_idx and s.rstrip().endswith(";"):
                return i + 1
        return min(n_lines, start_idx + 1)

    def _indent_end(start_idx: int) -> int:
        base_ind = len(lines[start_idx]) - len(lines[start_idx].lstrip(" \t"))
        end_l = start_idx + 1
        for i in range(start_idx + 1, n_lines):
            st = lines[i].strip()
            if not st or st.startswith("#"):
                continue
            ind = len(lines[i]) - len(lines[i].lstrip(" \t"))
            if ind <= base_ind:
                break
            end_l = i + 1
        return end_l

    out: list[SkeletonSymbol] = []
    for idx, raw_ln in enumerate(lines):
        lno = idx + 1
        st = raw_ln.strip()
        if not st or st.startswith(("#", "//", "/*", "*")):
            continue

        if lang == "python" or lang is None:
            m = re.match(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", raw_ln)
            if m:
                sym = m.group(1)
                kind = "class" if st.startswith("class ") else "function"
                end_l = _indent_end(idx)
                sig_end = _python_ast_signature_end(lines, lno, end_l, None)
                doc_end: int | None = None
                if sig_end < end_l:
                    nxt = lines[sig_end].strip()
                    if nxt.startswith(('"""', "'''")):
                        q3 = nxt[:3]
                        if nxt.count(q3) >= 2 and len(nxt) > 3:
                            doc_end = sig_end + 1
                        else:
                            for j in range(sig_end + 1, end_l):
                                if q3 in lines[j]:
                                    doc_end = j + 1
                                    break
                out.append(
                    SkeletonSymbol(
                        name=sym,
                        kind=kind,
                        start_line=lno,
                        end_line=end_l,
                        sig_end_line=sig_end,
                        docstring_end_line=doc_end,
                    )
                )
                continue

        if lang in ("typescript", "tsx", "javascript", "java", "c", "cpp", "rust", "go"):
            m = re.match(
                r"^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:public\s+|private\s+|protected\s+|static\s+|async\s+|unsafe\s+)*"
                r"(?:(class|struct|enum|trait|interface|impl|fn|func|function)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*(?:\([^)]*\)|\{|:)",
                raw_ln,
            )
            if m:
                kw = m.group(1) or ""
                sym = m.group(2)
                if sym in _SKIP_HEADER_KW:
                    continue
                if kw or "{" in raw_ln:
                    end_l = _brace_end(idx)
                    sig_end = lno
                    for j in range(idx, min(end_l, idx + 6)):
                        if "{" in lines[j] or ";" in lines[j]:
                            sig_end = j + 1
                            break
                    out.append(
                        SkeletonSymbol(
                            name=sym,
                            kind=kw or "function",
                            start_line=lno,
                            end_line=end_l,
                            sig_end_line=sig_end,
                        )
                    )
    return out


def _parse_markdown_skeleton_symbols(source: str) -> list[SkeletonSymbol]:
    """Parse ATX headings (`#`, `##`, `###`, ...) into non-overlapping Markdown sections."""
    lines = source.splitlines()
    n_lines = len(lines)
    if n_lines <= 4:
        return []

    heading_re = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
    headings: list[tuple[int, int, str]] = []  # (lno, level, title)
    in_fence = False
    for idx, raw_ln in enumerate(lines, start=1):
        st = raw_ln.strip()
        if st.startswith("```") or st.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = heading_re.match(raw_ln.rstrip("\r\n"))
        if m:
            headings.append((idx, len(m.group(1)), m.group(2).strip()))

    if not headings:
        return []

    out: list[SkeletonSymbol] = []
    stack: list[tuple[int, str]] = []
    for i, (h_line, level, title) in enumerate(headings):
        next_line = headings[i + 1][0] if (i + 1) < len(headings) else (n_lines + 1)
        end_l = next_line - 1
        while end_l > h_line and not lines[end_l - 1].strip():
            end_l -= 1
        while stack and stack[-1][0] >= level:
            stack.pop()
        scope = "::".join(t for _, t in stack)
        stack.append((level, title))
        out.append(
            SkeletonSymbol(
                name=title,
                kind=f"h{level}",
                start_line=h_line,
                end_line=max(h_line, end_l),
                sig_end_line=h_line,
                docstring_end_line=None,
                scope=scope,
            )
        )
    return out


def _parse_toml_skeleton_symbols(source: str) -> list[SkeletonSymbol]:
    """Parse TOML `[table]` and `[[array_table]]` sections cleanly."""
    lines = source.splitlines()
    n_lines = len(lines)
    if n_lines == 0:
        return []

    table_re = re.compile(r"^\s*(\[{1,2})\s*([^\]]+?)\s*(\]{1,2})\s*(?:#.*)?$")
    tables: list[tuple[int, str, str]] = []  # (lno, kind, name)
    in_ml: str | None = None
    for idx, raw_ln in enumerate(lines, start=1):
        st = raw_ln.strip()
        if in_ml is not None:
            if in_ml in raw_ln:
                in_ml = None
            continue
        if not st or st.startswith("#"):
            continue
        m = table_re.match(raw_ln)
        if m and len(m.group(1)) == len(m.group(3)):
            kind = "array_table" if len(m.group(1)) == 2 else "table"
            tables.append((idx, kind, m.group(2).strip()))
            continue
        for q3 in ('"""', "'''"):
            if q3 in raw_ln and raw_ln.count(q3) % 2 == 1:
                in_ml = q3
                break

    if not tables:
        return []

    out: list[SkeletonSymbol] = []
    for i, (t_line, kind, name) in enumerate(tables):
        next_line = tables[i + 1][0] if (i + 1) < len(tables) else (n_lines + 1)
        end_l = next_line - 1
        while end_l > t_line and not lines[end_l - 1].strip():
            end_l -= 1
        out.append(
            SkeletonSymbol(
                name=name,
                kind=kind,
                start_line=t_line,
                end_line=max(t_line, end_l),
                sig_end_line=t_line,
                docstring_end_line=None,
                scope="",
            )
        )
    return out


def _parse_yaml_skeleton_symbols(source: str) -> list[SkeletonSymbol]:
    """Parse YAML top-level keys and 1-level nested mapping keys cleanly."""
    lines = source.splitlines()
    n_lines = len(lines)
    if n_lines == 0:
        return []

    top_key_re = re.compile(r"""^([A-Za-z0-9_.-]+|"[^"\n]+"|'[^'\n]+')\s*:(?:\s+(.*))?$""")
    sub_key_re = re.compile(r"""^( {2,4}|\t)([A-Za-z0-9_.-]+|"[^"\n]+"|'[^'\n]+')\s*:(?:\s+(.*))?$""")
    top_keys: list[tuple[int, str, str]] = []  # (lno, name, inline_val)
    for idx, raw_ln in enumerate(lines, start=1):
        st = raw_ln.strip()
        if not st or st.startswith("#") or st in ("---", "..."):
            continue
        if raw_ln[0] in (" ", "\t", "-"):
            continue
        m = top_key_re.match(raw_ln.rstrip("\r\n"))
        if m:
            kname = m.group(1).strip().strip("'\"")
            val = (m.group(2) or "").strip()
            top_keys.append((idx, kname, val))

    if not top_keys:
        return []

    out: list[SkeletonSymbol] = []
    for i, (k_line, kname, val) in enumerate(top_keys):
        next_line = top_keys[i + 1][0] if (i + 1) < len(top_keys) else (n_lines + 1)
        end_l = next_line - 1
        while end_l > k_line and not lines[end_l - 1].strip():
            end_l -= 1
        end_l = max(k_line, end_l)
        is_block = (end_l > k_line) and (not val or val.startswith(("#", "|", ">")))
        kind = "section" if is_block else "key"
        out.append(
            SkeletonSymbol(
                name=kname,
                kind=kind,
                start_line=k_line,
                end_line=end_l,
                sig_end_line=k_line,
                docstring_end_line=None,
                scope="",
            )
        )
        if is_block:
            sub_keys: list[tuple[int, str]] = []
            child_indent: str | None = None
            for j in range(k_line + 1, end_l + 1):
                sub_ln = lines[j - 1]
                sst = sub_ln.strip()
                if not sst or sst.startswith("#"):
                    continue
                ms = sub_key_re.match(sub_ln.rstrip("\r\n"))
                if ms:
                    ind_str = ms.group(1)
                    if child_indent is None:
                        child_indent = ind_str
                    if ind_str == child_indent:
                        sub_keys.append((j, ms.group(2).strip().strip("'\"")))
            if len(sub_keys) >= 2:
                for si, (slno, sname) in enumerate(sub_keys):
                    snext = sub_keys[si + 1][0] if (si + 1) < len(sub_keys) else (end_l + 1)
                    send_l = snext - 1
                    while send_l > slno and not lines[send_l - 1].strip():
                        send_l -= 1
                    out.append(
                        SkeletonSymbol(
                            name=sname,
                            kind="key",
                            start_line=slno,
                            end_line=max(slno, send_l),
                            sig_end_line=slno,
                            docstring_end_line=None,
                            scope=kname,
                        )
                    )
    out.sort(key=lambda s: (s.start_line, -s.end_line))
    return out


def _parse_lean_skeleton_symbols(source: str) -> list[SkeletonSymbol]:
    """Parse Lean 4 declarations with namespace scopes and `:= by` / `:=` / `where` signature bounds."""
    from .lean_parser import parse_lean_source

    parsed = parse_lean_source(source)
    return [
        SkeletonSymbol(
            name=d.name,
            kind=d.kind,
            start_line=d.start_line,
            end_line=d.end_line,
            sig_end_line=d.sig_end_line,
            docstring_end_line=None,
            scope=d.scope,
        )
        for d in parsed.decls
    ]


def parse_skeleton_symbols(rel_path: str, source: str) -> list[SkeletonSymbol]:
    """Parse symbol spans for skeletonization using Python `ast`, Lean 4 parser, `tree-sitter`, Markdown/YAML/TOML, or regex fallback."""
    low = str(rel_path or "").strip().lower()
    if low.endswith((".md", ".mdx", ".markdown")):
        return _parse_markdown_skeleton_symbols(source)
    if low.endswith(".toml"):
        return _parse_toml_skeleton_symbols(source)
    if low.endswith((".yaml", ".yml")):
        return _parse_yaml_skeleton_symbols(source)

    lang = detect_language(rel_path)
    if lang == "lean":
        return _parse_lean_skeleton_symbols(source)
    if lang == "python":
        syms = _parse_python_skeleton_symbols(source)
        if syms:
            return syms
    elif lang and HAS_TREE_SITTER:
        syms = _parse_treesitter_skeleton_symbols(source, lang)
        if syms:
            return syms
    return _parse_regex_skeleton_symbols(source, lang)


def _normalize_match_ranges(
    match_lines: tuple[int, int] | Sequence[tuple[int, int]] | None,
) -> list[tuple[int, int]]:
    if match_lines is None:
        return []
    if (
        isinstance(match_lines, tuple)
        and len(match_lines) == 2
        and isinstance(match_lines[0], int)
        and isinstance(match_lines[1], int)
    ):
        a, b = int(match_lines[0]), int(match_lines[1])
        return [(min(a, b), max(a, b))]
    out: list[tuple[int, int]] = []
    for item in match_lines:  # type: ignore[union-attr]
        if isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = int(item[0]), int(item[1])
            out.append((min(a, b), max(a, b)))
    return out


def _spans_overlap(a0: int, a1: int, ranges: list[tuple[int, int]]) -> bool:
    for b0, b1 in ranges:
        if a0 <= b1 and b0 <= a1:
            return True
    return False


def format_tier2_outline(rel_path: str, source: str, symbols: Sequence[SkeletonSymbol] | None = None) -> str:
    """Format Tier 2 1-line symbol outline (`path: sym1, sym2, ...`)."""
    syms = list(symbols) if symbols is not None else parse_skeleton_symbols(rel_path, source)
    names: list[str] = []
    seen: set[str] = set()
    for s in syms:
        label = f"{s.scope}::{s.name}" if s.scope else s.name
        if label not in seen:
            seen.add(label)
            names.append(label)
        if len(names) >= 24:
            break
    if not names:
        n_lines = len(source.splitlines())
        return f"{rel_path}: ({n_lines} lines)"
    return f"{rel_path}: {', '.join(names)}"


def _fmt_numbered_line(lno: int, raw_line: str, use_line_nums: bool) -> str:
    if not use_line_nums:
        return raw_line
    eol = "\r\n" if raw_line.endswith("\r\n") else ("\n" if raw_line.endswith("\n") else "")
    body = raw_line[: len(raw_line) - len(eol)] if eol else raw_line
    return f"L{lno}: {body}{eol}" if body else f"L{lno}:{eol}"


def _format_skeleton_symbol_name(s: SkeletonSymbol) -> str:
    if s.scope and not s.kind.startswith("h"):
        return f"{s.scope.replace('::', '.')}.{s.name}"
    return s.name


def skeletonize_source(
    rel_path: str,
    source: str,
    *,
    detail: str = "focused",
    match_lines: tuple[int, int] | Sequence[tuple[int, int]] | None = None,
    match_symbols: Sequence[str] | None = None,
    line_offset: int = 1,
    line_numbers: bool | None = None,
) -> dict[str, Any]:
    """Pack a single file or span into Tier 0 (full) / Tier 1 (signatures+docstrings) / Tier 2 (outline).

    Returns `{text, tier, collapsed_lines, tokens_raw, tokens_packed, tokens_saved, symbols, collapsed_symbols}`.
    """
    eff_detail = (detail or "focused").lower().strip()
    if eff_detail not in _VALID_DETAILS:
        raise ValueError(f"Unsupported detail={detail!r}; expected one of {sorted(_VALID_DETAILS)}")

    use_line_nums = (eff_detail in ("focused", "skeleton")) if line_numbers is None else bool(line_numbers)
    shift = max(0, int(line_offset) - 1)
    tokens_raw = estimate_tokens(source)
    if not source:
        return {
            "rel_path": rel_path,
            "text": "",
            "tier": 0,
            "collapsed_lines": 0,
            "tokens_raw": 0,
            "tokens_packed": 0,
            "tokens_saved": 0,
            "symbols": [],
            "collapsed_symbols": [],
        }

    if eff_detail == "full":
        out_text = source
        if use_line_nums:
            lines_f = source.splitlines(keepends=True)
            out_text = "".join(_fmt_numbered_line(shift + i, ln, True) for i, ln in enumerate(lines_f, start=1))
        t_packed = estimate_tokens(out_text) if use_line_nums else tokens_raw
        return {
            "rel_path": rel_path,
            "text": out_text,
            "tier": 0,
            "collapsed_lines": 0,
            "tokens_raw": tokens_raw,
            "tokens_packed": t_packed,
            "tokens_saved": max(0, tokens_raw - t_packed),
            "symbols": [],
            "collapsed_symbols": [],
        }

    lines = source.splitlines(keepends=True)
    n_lines = len(lines)
    syms = parse_skeleton_symbols(rel_path, source)
    sym_names = [f"{s.scope}::{s.name}" if s.scope else s.name for s in syms]

    cpref = "--" if str(rel_path or "").strip().lower().endswith(".lean") else "#"
    if not syms:
        if eff_detail == "skeleton" and n_lines > 8:
            head = "".join(_fmt_numbered_line(shift + i, lines[i - 1], use_line_nums) for i in range(1, 4))
            collapsed = n_lines - 3
            packed = f"{head}{cpref} ... ({collapsed} lines collapsed)\n"
            t_packed = estimate_tokens(packed)
            return {
                "rel_path": rel_path,
                "text": packed,
                "tier": 1,
                "collapsed_lines": collapsed,
                "tokens_raw": tokens_raw,
                "tokens_packed": t_packed,
                "tokens_saved": max(0, tokens_raw - t_packed),
                "symbols": sym_names,
                "collapsed_symbols": [],
            }
        out_txt = (
            "".join(_fmt_numbered_line(shift + i, ln, True) for i, ln in enumerate(lines, start=1))
            if use_line_nums
            else source
        )
        t_packed = estimate_tokens(out_txt) if use_line_nums else tokens_raw
        return {
            "rel_path": rel_path,
            "text": out_txt,
            "tier": 0,
            "collapsed_lines": 0,
            "tokens_raw": tokens_raw,
            "tokens_packed": t_packed,
            "tokens_saved": max(0, tokens_raw - t_packed),
            "symbols": sym_names,
            "collapsed_symbols": [],
        }

    # Convert 1-based file-relative match_lines to local 1..n_lines indices
    raw_ranges = _normalize_match_ranges(match_lines)
    local_ranges: list[tuple[int, int]] = []
    for r0, r1 in raw_ranges:
        lr0 = max(1, r0 - shift)
        lr1 = min(n_lines, r1 - shift)
        if lr0 <= lr1:
            local_ranges.append((lr0, lr1))

    match_sym_set = {str(s).strip() for s in (match_symbols or ()) if str(s).strip()}
    match_sym_low = {s.lower() for s in match_sym_set}

    def _is_matched_sym(s: SkeletonSymbol) -> bool:
        if eff_detail == "skeleton":
            return False
        if match_sym_set:
            full_n = f"{s.scope}::{s.name}" if s.scope else s.name
            dot_n = _format_skeleton_symbol_name(s)
            if s.name in match_sym_set or full_n in match_sym_set or dot_n in match_sym_set:
                return True
            if s.name.lower() in match_sym_low or full_n.lower() in match_sym_low or dot_n.lower() in match_sym_low:
                return True
        if local_ranges:
            return _spans_overlap(s.start_line, s.end_line, local_ranges)
        return False

    # Select top-level / non-nested symbols to avoid double-emitting nested methods
    top_syms: list[SkeletonSymbol] = []
    for s in syms:
        if any(p.start_line <= s.start_line and s.end_line <= p.end_line for p in top_syms):
            # If parent class is NOT matched, collapse whole class unless a child method matched
            continue
        top_syms.append(s)

    # If detail="focused" and a child method inside a class/section matched (or match_lines hit inside),
    # expand nested symbols inside that container cleanly.
    effective_syms: list[SkeletonSymbol] = []
    for s in top_syms:
        if s.kind in ("class", "section") and eff_detail == "focused":
            children = [c for c in syms if c is not s and s.start_line <= c.start_line and c.end_line <= s.end_line]
            if children and any(_is_matched_sym(c) for c in children):
                # Emit class/section header, then let children be handled individually
                hdr_end = max(s.sig_end_line, s.docstring_end_line or s.sig_end_line)
                effective_syms.append(
                    SkeletonSymbol(
                        name=s.name,
                        kind="container_header",
                        start_line=s.start_line,
                        end_line=hdr_end,
                        sig_end_line=hdr_end,
                        docstring_end_line=s.docstring_end_line,
                        scope=s.scope,
                    )
                )
                for c in children:
                    if not any(
                        p is not c and c.start_line >= p.start_line and c.end_line <= p.end_line
                        for p in children
                    ):
                        effective_syms.append(c)
                continue
        effective_syms.append(s)

    effective_syms.sort(key=lambda x: (x.start_line, x.end_line))

    out_chunks: list[str] = []
    collapsed_total = 0
    collapsed_syms: list[dict[str, Any]] = []
    matched_any = False
    cursor = 1

    for s in effective_syms:
        if s.start_line > cursor:
            for lno_i in range(cursor, s.start_line):
                out_chunks.append(_fmt_numbered_line(shift + lno_i, lines[lno_i - 1], use_line_nums))
        is_hit = (s.kind == "container_header") or _is_matched_sym(s)
        if is_hit:
            if s.kind != "container_header":
                matched_any = True
            for lno_i in range(s.start_line, s.end_line + 1):
                out_chunks.append(_fmt_numbered_line(shift + lno_i, lines[lno_i - 1], use_line_nums))
        else:
            keep_end = max(s.sig_end_line, s.docstring_end_line or s.sig_end_line)
            keep_end = min(keep_end, s.end_line)
            for lno_i in range(s.start_line, keep_end + 1):
                out_chunks.append(_fmt_numbered_line(shift + lno_i, lines[lno_i - 1], use_line_nums))
            n_col = s.end_line - keep_end
            if n_col > 0:
                collapsed_total += n_col
                collapsed_syms.append(
                    {
                        "name": _format_skeleton_symbol_name(s),
                        "kind": s.kind,
                        "line_start": shift + s.start_line,
                        "line_end": shift + s.end_line,
                    }
                )
                if s.kind in ("class", "section"):
                    for c in syms:
                        if (
                            c is not s
                            and s.start_line <= c.start_line
                            and c.end_line <= s.end_line
                            and len(collapsed_syms) < 48
                        ):
                            collapsed_syms.append(
                                {
                                    "name": _format_skeleton_symbol_name(c),
                                    "kind": c.kind,
                                    "line_start": shift + c.start_line,
                                    "line_end": shift + c.end_line,
                                }
                            )
                indent = ""
                if keep_end < s.end_line:
                    sample = lines[keep_end] if keep_end < n_lines else lines[s.start_line - 1]
                    m_ind = re.match(r"^([ \t]*)", sample)
                    if m_ind:
                        indent = m_ind.group(1)
                if not indent:
                    m_ind = re.match(r"^([ \t]*)", lines[s.start_line - 1])
                    if m_ind:
                        indent = m_ind.group(1) + "    "
                if out_chunks and not out_chunks[-1].endswith("\n"):
                    out_chunks[-1] += "\n"
                out_chunks.append(f"{indent}{cpref} ... ({n_col} lines collapsed)\n")
        cursor = max(cursor, s.end_line + 1)

    if cursor <= n_lines:
        for lno_i in range(cursor, n_lines + 1):
            out_chunks.append(_fmt_numbered_line(shift + lno_i, lines[lno_i - 1], use_line_nums))

    packed_text = "".join(out_chunks)
    t_packed = estimate_tokens(packed_text)
    tier = 0 if (matched_any and collapsed_total == 0) else 1
    return {
        "rel_path": rel_path,
        "text": packed_text,
        "tier": tier,
        "collapsed_lines": collapsed_total,
        "tokens_raw": tokens_raw,
        "tokens_packed": t_packed,
        "tokens_saved": max(0, tokens_raw - t_packed),
        "symbols": sym_names,
        "collapsed_symbols": collapsed_syms[:48],
    }


def pack_spans_skeleton(
    items: Sequence[dict[str, Any]],
    *,
    detail: str = "full",
    max_tokens: int | None = None,
    line_numbers: bool | None = None,
) -> dict[str, Any]:
    """Pack a list of span dicts (`{rel_path, text, line_start?, line_end?, match_lines?, match_symbols?}`)
    under optional `max_tokens` using the 3-tier AST skeleton packer.

    Returns `{spans, detail, max_tokens, tokens_raw, tokens_packed, tokens_saved}`.
    """
    eff_detail = (detail or "full").lower().strip()
    if eff_detail not in _VALID_DETAILS:
        raise ValueError(f"Unsupported detail={detail!r}; expected one of {sorted(_VALID_DETAILS)}")

    budget = max(1, int(max_tokens)) if max_tokens is not None else None
    raw_texts = [str(it.get("text") or "") for it in items]
    tokens_raw = sum(estimate_tokens(t) for t in raw_texts)

    packed_items: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        rp = str(it.get("rel_path") or "")
        raw_t = raw_texts[idx]
        ls = int(it.get("line_start") or 1)
        m_lines = it.get("match_lines")
        m_syms = it.get("match_symbols")

        if eff_detail == "full":
            sk = skeletonize_source(rp, raw_t, detail="full", line_offset=ls, line_numbers=line_numbers)
        elif eff_detail == "focused":
            # Default: first span gets Tier 0 if no explicit match_lines/match_symbols provided,
            # or uses match_lines / match_symbols to keep matched symbols Tier 0 and rest Tier 1.
            eff_ml = m_lines
            if eff_ml is None and not m_syms and idx == 0:
                eff_ml = (ls, ls + max(0, len(raw_t.splitlines()) - 1))
            sk = skeletonize_source(
                rp,
                raw_t,
                detail="focused",
                match_lines=eff_ml,
                match_symbols=m_syms,
                line_offset=ls,
                line_numbers=line_numbers,
            )
        else:
            sk = skeletonize_source(rp, raw_t, detail="skeleton", line_offset=ls, line_numbers=line_numbers)

        item_out = dict(it)
        item_out["text"] = sk["text"]
        item_out["tier"] = sk["tier"]
        item_out["collapsed_lines"] = sk["collapsed_lines"]
        item_out["tokens_raw"] = sk["tokens_raw"]
        item_out["tokens_packed"] = sk["tokens_packed"]
        item_out["tokens_saved"] = sk["tokens_saved"]
        if sk.get("collapsed_symbols"):
            item_out["collapsed_symbols"] = sk["collapsed_symbols"]
        packed_items.append(item_out)

    def _total_packed() -> int:
        return sum(int(x.get("tokens_packed") or 0) for x in packed_items)

    # Enforce hard `max_tokens` budget by progressively degrading from tail -> head:
    # Step 1: Tier 0 -> Tier 1 (skeleton)
    # Step 2: Tier 1 -> Tier 2 (1-line outline)
    # Step 3: Trim tail Tier 2 text if budget is ultra-tiny
    if budget is not None and _total_packed() > budget:
        for i in range(len(packed_items) - 1, -1, -1):
            if _total_packed() <= budget:
                break
            if int(packed_items[i].get("tier") or 0) == 0:
                rp = str(packed_items[i].get("rel_path") or "")
                raw_t = raw_texts[i]
                ls = int(packed_items[i].get("line_start") or 1)
                sk1 = skeletonize_source(rp, raw_t, detail="skeleton", line_offset=ls, line_numbers=line_numbers)
                if sk1["tokens_packed"] < packed_items[i]["tokens_packed"]:
                    packed_items[i]["text"] = sk1["text"]
                    packed_items[i]["tier"] = 1
                    packed_items[i]["collapsed_lines"] = sk1["collapsed_lines"]
                    packed_items[i]["tokens_packed"] = sk1["tokens_packed"]
                    packed_items[i]["tokens_saved"] = max(0, packed_items[i]["tokens_raw"] - sk1["tokens_packed"])
                    if sk1.get("collapsed_symbols"):
                        packed_items[i]["collapsed_symbols"] = sk1["collapsed_symbols"]

    if budget is not None and _total_packed() > budget:
        for i in range(len(packed_items) - 1, -1, -1):
            if _total_packed() <= budget:
                break
            rp = str(packed_items[i].get("rel_path") or "")
            raw_t = raw_texts[i]
            ls = int(packed_items[i].get("line_start") or 1)
            shift_i = max(0, ls - 1)
            syms_i = parse_skeleton_symbols(rp, raw_t)
            outline = format_tier2_outline(rp, raw_t, symbols=syms_i)
            t_out = estimate_tokens(outline)
            if t_out <= packed_items[i]["tokens_packed"]:
                packed_items[i]["text"] = outline
                packed_items[i]["tier"] = 2
                packed_items[i]["collapsed_lines"] = max(0, len(raw_t.splitlines()) - 1)
                packed_items[i]["tokens_packed"] = t_out
                packed_items[i]["tokens_saved"] = max(0, packed_items[i]["tokens_raw"] - t_out)
                if syms_i:
                    packed_items[i]["collapsed_symbols"] = [
                        {
                            "name": _format_skeleton_symbol_name(s),
                            "kind": s.kind,
                            "line_start": shift_i + s.start_line,
                            "line_end": shift_i + s.end_line,
                        }
                        for s in syms_i[:48]
                    ]

    if budget is not None and _total_packed() > budget:
        for i in range(len(packed_items) - 1, -1, -1):
            excess = _total_packed() - budget
            if excess <= 0:
                break
            cur_t = int(packed_items[i]["tokens_packed"])
            keep_t = max(1, cur_t - excess)
            max_chars = keep_t * 4
            txt = str(packed_items[i]["text"] or "")
            if len(txt) > max_chars:
                trimmed = txt[: max(1, max_chars - 3)].rstrip() + "..."
                nt = estimate_tokens(trimmed)
                packed_items[i]["text"] = trimmed
                packed_items[i]["tier"] = 2
                packed_items[i]["tokens_packed"] = nt
                packed_items[i]["tokens_saved"] = max(0, packed_items[i]["tokens_raw"] - nt)

    tokens_packed = _total_packed()
    tokens_saved = max(0, tokens_raw - tokens_packed)
    return {
        "spans": packed_items,
        "detail": eff_detail,
        "max_tokens": budget,
        "tokens_raw": tokens_raw,
        "tokens_packed": tokens_packed,
        "tokens_saved": tokens_saved,
    }
