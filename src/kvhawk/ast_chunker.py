"""Tree-sitter multi-language AST chunking and symbol/reference extraction (zero PyTorch)."""
from __future__ import annotations

import bisect
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable

try:
    import tree_sitter_language_pack as _tslp

    HAS_TREE_SITTER = True
except Exception:
    _tslp = None
    HAS_TREE_SITTER = False

EXT_TO_LANG: dict[str, str] = {
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
}

_TRANSPARENT_WRAPPERS = frozenset({
    "translation_unit",
    "module",
    "program",
    "source_file",
    "preproc_ifdef",
    "preproc_if",
    "preproc_elif",
    "preproc_else",
    "linkage_specification",
    "declaration_list",
    "field_declaration_list",
    "class_body",
    "interface_body",
    "namespace_definition",
})

_SINGLE_WRAPPERS = frozenset({
    "decorated_definition",
    "export_statement",
    "template_declaration",
})

_CONTAINER_TYPES = frozenset({
    "class_definition",
    "class_declaration",
    "struct_specifier",
    "union_specifier",
    "enum_specifier",
    "class_specifier",
    "namespace_definition",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "mod_item",
    "interface_declaration",
})

_DECL_TYPES = frozenset({
    "function_definition",
    "function_declaration",
    "method_definition",
    "method_declaration",
    "function_item",
    "function_signature_item",
    "preproc_function_def",
    "preproc_def",
    "type_definition",
    "type_declaration",
    "type_alias_declaration",
    "lexical_declaration",
    "variable_declaration",
    "macro_definition",
    "declaration",
})

_IMPORT_NODE_TYPES = frozenset({
    "preproc_include",
    "import_statement",
    "import_from_statement",
    "future_import_statement",
    "import_declaration",
    "use_declaration",
    "mod_item",
})

_REF_IDENT_TYPES = frozenset({
    "identifier",
    "type_identifier",
    "field_identifier",
    "property_identifier",
    "scoped_identifier",
})

_SKIP_IDENTS = frozenset({
    "self", "cls", "this", "super", "true", "false", "null", "none", "void",
    "int", "char", "long", "short", "unsigned", "signed", "float", "double",
    "bool", "size_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "str", "dict", "list", "set",
    "tuple", "any", "object", "return", "const", "static", "inline", "struct",
    "enum", "union", "typedef", "extern", "pub", "crate", "let", "mut", "var",
    "async", "await", "def", "class", "import", "from", "export", "default",
    "string", "number", "boolean", "error", "err", "len", "cap", "print",
    "get", "put", "pop", "add", "append", "extend", "keys", "values", "items",
    "update", "clear", "copy", "close", "open", "read", "write", "strip",
    "split", "join", "replace", "format", "encode", "decode", "start", "stop",
    "run", "main", "init", "path", "optional", "union", "callable", "iterable",
})

_COMMENT_PREFIX_RE = re.compile(r"^\s*(?://|#|/\*|\*|$)")
_TLS = threading.local()


@dataclass
class AstChunk:
    line_start: int
    line_end: int
    text: str
    text_body: str
    token_ids: list[int]
    symbol_name: str = ""
    enclosing_scope: str = ""
    ast_kind: str = ""
    defined_symbols: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    inherits: tuple[str, ...] = ()


def detect_language(rel_path: str) -> str | None:
    norm = str(rel_path).replace("\\", "/")
    base = norm.rsplit("/", 1)[-1]
    dot = base.rfind(".")
    if dot < 0:
        return None
    return EXT_TO_LANG.get(base[dot:].lower())


def _get_parser(lang: str) -> Any | None:
    if not HAS_TREE_SITTER or _tslp is None:
        return None
    cache = getattr(_TLS, "parsers", None)
    if cache is None:
        cache = {}
        _TLS.parsers = cache
    if lang in cache:
        return cache[lang]
    try:
        parser = _tslp.get_parser(lang)
    except Exception:
        parser = None
    cache[lang] = parser
    return parser


def format_chunk_header(
    rel_path: str,
    line_start: int,
    line_end: int,
    symbol_name: str = "",
    enclosing_scope: str = "",
    ast_kind: str = "",
) -> str:
    sym = symbol_name.strip()
    scope = enclosing_scope.strip()
    kind = ast_kind.strip()
    if sym:
        qual = f"{scope}::{sym}" if scope else sym
        tag = f"{qual} ({kind})" if kind else qual
        return f"/* === FILE: {rel_path}:{line_start}-{line_end} | {tag} === */\n"
    return f"/* === FILE: {rel_path}:{line_start}-{line_end} === */\n"


def _node_text(raw_bytes: bytes, node: Any) -> str:
    return raw_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_name_from_declarator(raw_bytes: bytes, node: Any, depth: int = 0) -> str:
    if node is None or depth > 8:
        return ""
    if node.type in ("identifier", "type_identifier", "field_identifier", "property_identifier", "namespace_identifier"):
        return _node_text(raw_bytes, node).strip()
    for field in ("declarator", "name", "type"):
        ch = node.child_by_field_name(field)
        if ch is not None:
            found = _extract_name_from_declarator(raw_bytes, ch, depth + 1)
            if found:
                return found
    for ch in getattr(node, "named_children", ()):
        if ch.type in ("identifier", "type_identifier", "field_identifier", "qualified_identifier", "scoped_identifier"):
            return _node_text(raw_bytes, ch).strip().split("::")[-1].split(".")[-1]
    return ""


def _unwrap_node(node: Any) -> Any:
    cur = node
    for _ in range(4):
        if cur.type not in _SINGLE_WRAPPERS:
            break
        inner = cur.child_by_field_name("definition") or cur.child_by_field_name("declaration")
        if inner is not None:
            cur = inner
            continue
        found = None
        for ch in cur.named_children:
            if ch.type in _CONTAINER_TYPES or ch.type in _DECL_TYPES:
                found = ch
                break
        if found is None:
            break
        cur = found
    return cur


def _extract_symbol_and_kind(raw_bytes: bytes, node: Any) -> tuple[str, str]:
    core = _unwrap_node(node)
    ntype = core.type
    if ntype in _IMPORT_NODE_TYPES or ntype == "package_clause":
        return "", ntype
    if ntype == "type_declaration":
        for ch in core.named_children:
            if ch.type == "type_spec":
                nm = ch.child_by_field_name("name")
                t_node = ch.child_by_field_name("type")
                kind = t_node.type if t_node is not None else "type_declaration"
                return (_node_text(raw_bytes, nm).strip() if nm is not None else ""), kind
    if ntype == "lexical_declaration" or ntype == "variable_declaration":
        for ch in core.named_children:
            if ch.type == "variable_declarator":
                nm = ch.child_by_field_name("name")
                if nm is not None:
                    return _node_text(raw_bytes, nm).strip(), ntype
    if ntype == "declaration":
        decl = core.child_by_field_name("declarator")
        if decl is not None:
            return _extract_name_from_declarator(raw_bytes, decl), ntype
    for field in ("name", "declarator", "type"):
        ch = core.child_by_field_name(field)
        if ch is not None:
            nm = _extract_name_from_declarator(raw_bytes, ch)
            if nm:
                return nm, ntype
    return "", ntype


def _is_container_node(node: Any) -> bool:
    core = _unwrap_node(node)
    if core.type in _CONTAINER_TYPES:
        return True
    if core.type == "type_declaration":
        for ch in core.named_children:
            if ch.type == "type_spec":
                tn = ch.child_by_field_name("type")
                if tn is not None and tn.type in ("struct_type", "interface_type"):
                    return True
    return False


def _container_body_children(node: Any) -> list[Any]:
    core = _unwrap_node(node)
    for field in ("body", "declaration_list"):
        b = core.child_by_field_name(field)
        if b is not None:
            return list(b.children)
    for ch in core.named_children:
        if ch.type in ("block", "declaration_list", "field_declaration_list", "class_body", "interface_body"):
            return list(ch.children)
    if core.type == "type_declaration":
        for ch in core.named_children:
            if ch.type == "type_spec":
                tn = ch.child_by_field_name("type")
                if tn is not None:
                    return list(tn.named_children)
    return list(core.children)


def _extract_file_imports(raw_bytes: bytes, root_node: Any) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()

    def _add(imp: str):
        c = imp.strip().strip('"').strip("'").strip("<>").strip()
        if not c or len(c) > 160 or c in seen_set:
            return
        seen_set.add(c)
        seen.append(c)

    stack = [root_node]
    while stack:
        nd = stack.pop()
        if nd.type in _IMPORT_NODE_TYPES:
            txt = _node_text(raw_bytes, nd)
            if nd.type == "preproc_include":
                m = re.search(r'[<"]([^>"]+)[>"]', txt)
                if m:
                    _add(m.group(1))
            elif nd.type == "import_from_statement":
                mod = nd.child_by_field_name("module_name")
                if mod is not None:
                    ms = _node_text(raw_bytes, mod).lstrip(".")
                    if ms:
                        _add(ms)
                        _add(ms.replace(".", "/"))
            elif nd.type == "import_statement":
                src = nd.child_by_field_name("source")
                if src is not None:
                    _add(_node_text(raw_bytes, src))
                else:
                    for m in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", txt):
                        if m not in ("import", "as", "from"):
                            _add(m.replace(".", "/"))
            elif nd.type in ("import_declaration", "use_declaration"):
                for q in re.findall(r'"([^"]+)"', txt):
                    _add(q)
                if "::" in txt:
                    raw_u = txt.split("use", 1)[-1].split("{")[0].rstrip(";").strip()
                    raw_u = raw_u.removeprefix("crate::").removeprefix("super::").removeprefix("self::")
                    if raw_u:
                        _add(raw_u.replace("::", "/"))
            elif nd.type == "mod_item":
                nm = nd.child_by_field_name("name")
                if nm is not None and nd.child_by_field_name("body") is None:
                    _add(_node_text(raw_bytes, nm))
            continue
        # Only walk wrappers & container headers to collect imports cleanly without scanning whole expression trees
        if nd.type in _TRANSPARENT_WRAPPERS or nd.type == "program" or nd.type == "module" or nd.type == "source_file":
            stack.extend(reversed(nd.children))
    return tuple(seen)


_INHERIT_CLAUSE_TYPES = frozenset({
    "argument_list",       # Python: class Child(Base1, Base2):
    "superclass",          # Java/JS
    "super_interfaces",    # Java implements
    "class_heritage",      # JS/TS extends/implements
    "extends_clause",      # TS/Java
    "implements_clause",   # TS/Java
    "base_class_clause",   # C++: class Child : public Base
})


def _extract_inherits_for_span(
    raw_bytes: bytes,
    root_node: Any,
    start_byte: int,
    end_byte: int,
    defined_syms: set[str],
    cap: int = 12,
) -> tuple[str, ...]:
    bases: list[str] = []
    seen: set[str] = set()

    def _collect_idents(clause_node: Any):
        st = [clause_node]
        while st:
            n = st.pop()
            if n.type in ("identifier", "type_identifier", "scoped_identifier") and n.child_count == 0:
                ident = _node_text(raw_bytes, n).strip()
                if (
                    len(ident) >= 2
                    and ident.lower() not in _SKIP_IDENTS
                    and ident not in defined_syms
                    and ident not in seen
                    and (ident[0].isalpha() or ident[0] == "_")
                ):
                    seen.add(ident)
                    bases.append(ident)
                    if len(bases) >= cap:
                        return
                continue
            if n.child_count > 0:
                st.extend(reversed(n.children))

    stack = [root_node]
    while stack and len(bases) < cap:
        nd = stack.pop()
        if nd.end_byte <= start_byte or nd.start_byte >= end_byte:
            continue
        if nd.type in _CONTAINER_TYPES and nd.start_byte >= start_byte:
            if nd.type == "impl_item":
                tr = nd.child_by_field_name("trait")
                if tr is not None:
                    _collect_idents(tr)
            else:
                for ch in nd.named_children:
                    if ch.type in _INHERIT_CLAUSE_TYPES:
                        _collect_idents(ch)
                    elif ch.type == "superclasses":
                        _collect_idents(ch)
        if nd.child_count > 0:
            stack.extend(reversed(nd.children))
    return tuple(bases)


def _extract_references_for_span(
    raw_bytes: bytes,
    root_node: Any,
    start_byte: int,
    end_byte: int,
    defined_syms: set[str],
    cap: int = 32,
) -> tuple[str, ...]:
    refs: list[str] = []
    seen: set[str] = set()
    stack = [root_node]
    while stack:
        nd = stack.pop()
        if nd.end_byte <= start_byte or nd.start_byte >= end_byte:
            continue
        if nd.type in _REF_IDENT_TYPES and nd.child_count == 0:
            ident = _node_text(raw_bytes, nd).strip()
            if (
                len(ident) >= 3
                and ident.lower() not in _SKIP_IDENTS
                and ident not in defined_syms
                and ident not in seen
                and (ident[0].isalpha() or ident[0] == "_")
            ):
                seen.add(ident)
                refs.append(ident)
                if len(refs) >= cap:
                    break
            continue
        if nd.child_count > 0:
            stack.extend(reversed(nd.children))
    return tuple(refs)


def _chunk_markdown_sections(
    rel_path: str,
    content: str,
    tok,
    block_size: int,
) -> list[AstChunk]:
    """Chunk Markdown/Obsidian notes along ATX headings while linking [md](...) & [[WikiLinks]]."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return []
    n_lines = len(lines)
    md_link_re = re.compile(r"\[[^\]]+\]\(([^)#?\s]+)")
    wiki_re = re.compile(r"\[\[([^\]|#]+)")
    heading_re = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")

    # Identify top-level heading sections while skipping fenced code blocks (``` / ~~~).
    sections: list[tuple[int, int, str, str]] = []  # (ls, le, heading, enclosing_scope)
    stack: list[tuple[int, str]] = []
    in_fence = False
    cur_start = 1
    cur_heading = Path(rel_path).stem if False else rel_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    cur_scope = ""
    saw_heading = False

    for idx, ln in enumerate(lines, start=1):
        stripped = ln.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = heading_re.match(ln.rstrip("\r\n"))
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            if idx > cur_start:
                sections.append((cur_start, idx - 1, cur_heading, cur_scope))
            elif saw_heading and idx == cur_start:
                pass
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent_scope = "::".join(t for _, t in stack)
            stack.append((level, title))
            cur_start = idx
            cur_heading = title
            cur_scope = parent_scope
            saw_heading = True
    if cur_start <= n_lines:
        sections.append((cur_start, n_lines, cur_heading, cur_scope))

    all_imps: list[str] = []
    seen_imp: set[str] = set()
    for ln in lines:
        for m in md_link_re.finditer(ln):
            tgt = m.group(1).strip()
            if tgt and "://" not in tgt and tgt not in seen_imp:
                seen_imp.add(tgt)
                all_imps.append(tgt)
        for m in wiki_re.finditer(ln):
            tgt = m.group(1).strip()
            if tgt and tgt not in seen_imp:
                seen_imp.add(tgt)
                all_imps.append(tgt)
    file_imports = tuple(all_imps)

    hdr_reserve = max(12, block_size // 4)
    pay_budget = max(16, block_size - hdr_reserve)
    line_toks = [tok.encode(ln, add_special_tokens=False) or tok.encode(ln.strip() or " ", add_special_tokens=False) for ln in lines]

    chunks_out: list[AstChunk] = []

    def _emit_md(l_start: int, l_end: int, heading: str, scope: str, body_toks: list[int]):
        raw_body = "".join(lines[l_start - 1 : l_end])
        hdr = format_chunk_header(rel_path, l_start, l_end, symbol_name=heading, enclosing_scope=scope, ast_kind="markdown_section")
        hdr_t = tok.encode(hdr, add_special_tokens=False)[: max(4, block_size // 3)]
        cap = max(8, block_size - len(hdr_t))
        seq = (hdr_t + body_toks[:cap])[:block_size]
        refs: list[str] = []
        for m in wiki_re.finditer(raw_body):
            w = m.group(1).strip().rsplit("/", 1)[-1]
            if w and w not in refs:
                refs.append(w)
        chunks_out.append(AstChunk(
            line_start=l_start,
            line_end=l_end,
            text=f"{hdr}{raw_body}",
            text_body=raw_body,
            token_ids=seq,
            symbol_name=heading,
            enclosing_scope=scope,
            ast_kind="markdown_section",
            defined_symbols=(heading,) if heading else (),
            imports=file_imports,
            references=tuple(refs[:32]),
        ))

    for ls, le, heading, scope in sections:
        cur_ls = ls
        cur_t: list[int] = []
        for ln_i in range(ls, le + 1):
            lt = line_toks[ln_i - 1]
            if len(lt) > pay_budget:
                if cur_t:
                    _emit_md(cur_ls, ln_i - 1, heading, scope, cur_t)
                    cur_t = []
                step = max(8, pay_budget - 8)
                for s0 in range(0, len(lt), step):
                    _emit_md(ln_i, ln_i, heading, scope, lt[s0 : s0 + step])
                cur_ls = ln_i + 1
                continue
            if cur_t and len(cur_t) + len(lt) > pay_budget:
                _emit_md(cur_ls, ln_i - 1, heading, scope, cur_t)
                cur_t = list(lt)
                cur_ls = ln_i
            else:
                cur_t.extend(lt)
        if cur_t and cur_ls <= le:
            _emit_md(cur_ls, le, heading, scope, cur_t)
    return chunks_out


def chunk_file_ast(
    rel_path: str,
    content: str,
    tok,
    block_size: int,
    fallback_line_chunker: Callable[..., list[tuple[int, int, str, str, list[int]]]] | None = None,
) -> tuple[list[AstChunk], bool]:
    """Chunk code cleanly along Tree-sitter AST boundaries with symbol/scope/import/ref metadata."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return [], False

    norm_low = str(rel_path).replace("\\", "/").lower()
    if norm_low.endswith((".md", ".mdx", ".markdown")):
        return _chunk_markdown_sections(rel_path, content, tok, block_size), True

    # Guard against minified single-line bundles (e.g. webpack / swagger-ui-bundle.js):
    # when thousands of AST leaves share one 1.5 MB line, per-node line slicing multiplies memory
    # into tens of GiB. Skip huge minified JS/CSS bundles cleanly and fall back on giant generated files.
    max_line_len = max((len(ln) for ln in lines), default=0)
    is_minified = (max_line_len > 8192) or (len(content) > 100_000 and (len(content) / max(1, len(lines))) > 1024.0)
    if is_minified and norm_low.endswith((".js", ".mjs", ".cjs", ".jsx", ".css", ".map")):
        return [], False
    if is_minified or len(content) > 1_500_000:
        if fallback_line_chunker is None:
            return [], False
        raw_fb = fallback_line_chunker(rel_path, content, tok, block_size)
        return [AstChunk(ls, le, btxt, bbody, toks) for ls, le, btxt, bbody, toks in raw_fb], False

    lang = detect_language(rel_path)
    parser = _get_parser(lang) if lang is not None else None
    if parser is None:
        if fallback_line_chunker is None:
            return [], False
        raw_fb = fallback_line_chunker(rel_path, content, tok, block_size)
        return [AstChunk(ls, le, btxt, bbody, toks) for ls, le, btxt, bbody, toks in raw_fb], False

    raw_bytes = content.encode("utf-8", errors="replace")
    try:
        tree = parser.parse(raw_bytes)
        root = tree.root_node
    except Exception:
        root = None

    if root is None or root.child_count == 0:
        if fallback_line_chunker is None:
            return [], False
        raw_fb = fallback_line_chunker(rel_path, content, tok, block_size)
        return [AstChunk(ls, le, btxt, bbody, toks) for ls, le, btxt, bbody, toks in raw_fb], False

    n_lines = len(lines)
    # Build fast byte->1-based-line lookup and token prefix sums for O(1) span sizing.
    line_byte_starts: list[int] = [0]
    line_toks: list[list[int]] = []
    pref_toks: list[int] = [0]
    cur_b = 0
    for ln in lines:
        cur_b += len(ln.encode("utf-8", errors="replace"))
        line_byte_starts.append(cur_b)
        lt = tok.encode(ln, add_special_tokens=False)
        if not lt:
            lt = tok.encode(ln.strip() or " ", add_special_tokens=False)
        line_toks.append(lt)
        pref_toks.append(pref_toks[-1] + len(lt))

    def _span_tok_len(l_start: int, l_end: int) -> int:
        return pref_toks[l_end] - pref_toks[l_start - 1]

    def _node_line_range(nd: Any) -> tuple[int, int]:
        ls = max(1, min(n_lines, int(nd.start_point[0]) + 1))
        end_row, end_col = int(nd.end_point[0]), int(nd.end_point[1])
        le = end_row + 1 if end_col > 0 or end_row == nd.start_point[0] else end_row
        le = max(ls, min(n_lines, le))
        return ls, le

    hdr_reserve = max(12, block_size // 4)
    pay_budget = max(16, block_size - hdr_reserve)
    file_imports = _extract_file_imports(raw_bytes, root)

    # Collect ordered AST leaf/declaration units cleanly without losing lines inside gaps.
    units: list[tuple[int, int, str, str, str]] = []  # (ls, le, symbol, scope, kind)

    def _collect(nodes: list[Any], scope: str):
        for ch in nodes:
            if not ch.is_named and ch.type in (";", "{", "}", "\n"):
                continue
            ls, le = _node_line_range(ch)
            span_toks = _span_tok_len(ls, le)
            if ch.type in _TRANSPARENT_WRAPPERS:
                if ch.type == "namespace_definition":
                    nm = ch.child_by_field_name("name")
                    ns_name = _node_text(raw_bytes, nm).strip() if nm is not None else ""
                    next_scope = f"{scope}::{ns_name}" if (scope and ns_name) else (ns_name or scope)
                    if span_toks <= pay_budget and ns_name:
                        units.append((ls, le, ns_name, scope, ch.type))
                    else:
                        body_c = _container_body_children(ch)
                        _collect(body_c, next_scope)
                else:
                    # Include-guard #ifndef / #if / extern "C" wrapper -> unwrap body cleanly
                    _collect(list(ch.children), scope)
                continue

            if _is_container_node(ch):
                sym, kind = _extract_symbol_and_kind(raw_bytes, ch)
                if span_toks <= pay_budget:
                    units.append((ls, le, sym, scope, kind))
                else:
                    next_scope = f"{scope}::{sym}" if (scope and sym) else (sym or scope)
                    body_c = _container_body_children(ch)
                    if body_c:
                        non_preamble_idx = 0
                        while non_preamble_idx < len(body_c):
                            bc_t = body_c[non_preamble_idx].type
                            if bc_t in (
                                "{",
                                "comment",
                                "line_comment",
                                "block_comment",
                                "expression_statement",
                                "string",
                                "pass_statement",
                            ):
                                non_preamble_idx += 1
                            else:
                                break
                        if non_preamble_idx < len(body_c):
                            header_end = _node_line_range(body_c[non_preamble_idx])[0] - 1
                            if sym and ls <= header_end:
                                units.append((ls, header_end, sym, scope, kind))
                            _collect(body_c[non_preamble_idx:], next_scope)
                        else:
                            units.append((ls, le, sym, scope, kind))
                    else:
                        units.append((ls, le, sym, scope, kind))
                continue

            sym, kind = _extract_symbol_and_kind(raw_bytes, ch)
            units.append((ls, le, sym, scope, kind))

    _collect(list(root.children), "")
    if not units:
        if fallback_line_chunker is None:
            return [], False
        raw_fb = fallback_line_chunker(rel_path, content, tok, block_size)
        return [AstChunk(ls, le, btxt, bbody, toks) for ls, le, btxt, bbody, toks in raw_fb], False

    # Merge tiny trailing semicolons / comment lines / gaps smoothly and enforce 100% line coverage.
    spans: list[tuple[int, int, str, str, str, tuple[str, ...]]] = []
    cur_line = 1

    def _extend_with_item(it_ls: int, it_le: int, sym: str, sc: str, kd: str):
        nonlocal cur_line
        # Attach immediately preceding comment/whitespace lines to this AST item if gap <= 12 lines
        if it_ls > cur_line:
            gap_lines = it_ls - cur_line
            if gap_lines <= 12 and all(_COMMENT_PREFIX_RE.match(lines[i - 1]) for i in range(cur_line, it_ls)):
                it_ls = cur_line
            else:
                spans.append((cur_line, it_ls - 1, "", sc, "gap_block", ()))
        spans.append((it_ls, it_le, sym, sc, kd, (sym,) if sym else ()))
        cur_line = max(cur_line, it_le + 1)

    # Deduplicate overlapping line intervals caused by wrapper boundaries
    units.sort(key=lambda u: (u[0], -(u[1] - u[0])))
    for ls, le, sym, sc, kd in units:
        if ls < cur_line and le < cur_line:
            continue
        if ls < cur_line:
            ls = cur_line
        if ls <= le:
            _extend_with_item(ls, le, sym, sc, kd)

    if cur_line <= n_lines:
        # Fold short trailing #endif / closing comments onto last span if small
        if spans and (n_lines - cur_line + 1) <= 4:
            p_ls, p_le, p_sym, p_sc, p_kd, p_syms = spans[-1]
            if _span_tok_len(p_ls, n_lines) <= pay_budget:
                spans[-1] = (p_ls, n_lines, p_sym, p_sc, p_kd, p_syms)
            else:
                spans.append((cur_line, n_lines, "", "", "trailing_block", ()))
        else:
            spans.append((cur_line, n_lines, "", "", "trailing_block", ()))

    def _sym_priority(sym: str, kd: str) -> int:
        if not sym:
            return 0
        if kd in ("function_definition", "function_declaration", "method_definition", "method_declaration", "function_item"):
            return 50
        if kd in ("class_definition", "class_declaration", "struct_specifier", "struct_item", "trait_item", "impl_item", "interface_declaration", "struct_type"):
            return 40
        if kd in ("type_definition", "type_declaration", "enum_specifier", "enum_item", "union_specifier"):
            return 30
        if kd in ("preproc_function_def",):
            return 20
        if sym.endswith(("_H", "_H_", "_HPP", "_HPP_")) and sym.isupper():
            return 5
        return 15 if kd == "preproc_def" else 25

    # Greedily coalesce adjacent small sibling items in the same enclosing_scope within pay_budget.
    merged: list[tuple[int, int, str, str, str, list[str]]] = []
    for ls, le, sym, sc, kd, syms in spans:
        if merged:
            m_ls, m_le, m_sym, m_sc, m_kd, m_syms = merged[-1]
            block_container_merge = (kd in _CONTAINER_TYPES and bool(sym) and bool(m_sym))
            if (
                not block_container_merge
                and (le == m_le + 1 or ls == m_le + 1)
                and m_sc == sc
                and (_span_tok_len(m_ls, le) <= pay_budget)
            ):
                if _sym_priority(sym, kd) > _sym_priority(m_sym, m_kd):
                    best_sym, best_kd = sym, kd
                else:
                    best_sym, best_kd = m_sym, m_kd
                all_syms = list(m_syms)
                for s_item in syms:
                    if s_item and s_item not in all_syms:
                        all_syms.append(s_item)
                merged[-1] = (m_ls, le, best_sym, m_sc, best_kd, all_syms)
                continue
        merged.append((ls, le, sym, sc, kd, list(syms)))

    # Split any oversized individual node cleanly at line boundaries while keeping AST metadata intact.
    chunks_out: list[AstChunk] = []

    def _emit_chunk(l_start: int, l_end: int, body_toks: list[int], sym: str, sc: str, kd: str, def_syms: tuple[str, ...]):
        raw_body = "".join(lines[l_start - 1 : l_end])
        hdr = format_chunk_header(rel_path, l_start, l_end, symbol_name=sym, enclosing_scope=sc, ast_kind=kd)
        hdr_t = tok.encode(hdr, add_special_tokens=False)[: max(4, block_size // 3)]
        cap = max(8, block_size - len(hdr_t))
        seq = (hdr_t + body_toks[:cap])[:block_size]
        b_start = line_byte_starts[l_start - 1]
        b_end = line_byte_starts[l_end]
        def_set = set(def_syms)
        refs = _extract_references_for_span(raw_bytes, root, b_start, b_end, def_set)
        inherits = _extract_inherits_for_span(raw_bytes, root, b_start, b_end, def_set)
        chunks_out.append(
            AstChunk(
                line_start=int(l_start),
                line_end=int(l_end),
                text=f"{hdr}{raw_body}",
                text_body=raw_body,
                token_ids=seq,
                symbol_name=sym,
                enclosing_scope=sc,
                ast_kind=kd,
                defined_symbols=def_syms,
                imports=file_imports,
                references=refs,
                inherits=inherits,
            )
        )

    for ls, le, sym, sc, kd, syms_list in merged:
        def_syms = tuple(dict.fromkeys(s for s in syms_list if s))
        if _span_tok_len(ls, le) <= pay_budget:
            flat_t: list[int] = []
            for ln_i in range(ls - 1, le):
                flat_t.extend(line_toks[ln_i])
            _emit_chunk(ls, le, flat_t, sym, sc, kd, def_syms)
            continue

        # Distinguish definition-header chunk 0 from split continuation body chunks 1+:
        # only chunk 0 gets primary symbol definition priority; continuations retain
        # `enclosing_scope` without hijacking exact-symbol lookup.
        split_idx = 0
        cont_sc = f"{sc}::{sym}" if (sc and sym and not sc.endswith(sym)) else (sym or sc)

        def _emit_split(l_s: int, l_e: int, b_t: list[int]):
            nonlocal split_idx
            if split_idx == 0:
                _emit_chunk(l_s, l_e, b_t, sym, sc, kd, def_syms)
            else:
                _emit_chunk(l_s, l_e, b_t, "", cont_sc, kd, ())
            split_idx += 1

        cur_l_start = ls
        cur_t: list[int] = []
        for ln_i in range(ls, le + 1):
            lt = line_toks[ln_i - 1]
            if len(lt) > pay_budget:
                if cur_t:
                    _emit_split(cur_l_start, ln_i - 1, cur_t)
                    cur_t = []
                step = max(8, pay_budget - 8)
                for s0 in range(0, len(lt), step):
                    _emit_split(ln_i, ln_i, lt[s0 : s0 + step])
                cur_l_start = ln_i + 1
                continue
            if cur_t and len(cur_t) + len(lt) > pay_budget:
                _emit_split(cur_l_start, ln_i - 1, cur_t)
                cur_t = list(lt)
                cur_l_start = ln_i
            else:
                cur_t.extend(lt)
        if cur_t and cur_l_start <= le:
            _emit_split(cur_l_start, le, cur_t)

    return chunks_out, True
