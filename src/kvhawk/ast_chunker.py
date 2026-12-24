"""Tree-sitter multi-language AST chunking and symbol/reference extraction (zero PyTorch)."""
from __future__ import annotations

import bisect
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable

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
    ".lean": "lean",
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
    "abstract_class_declaration",
    "struct_specifier",
    "union_specifier",
    "enum_specifier",
    "enum_declaration",
    "class_specifier",
    "namespace_definition",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "mod_item",
    "interface_declaration",
    "struct_type",
    "interface_type",
})

_DECL_TYPES = frozenset({
    "function_definition",
    "function_declaration",
    "method_definition",
    "method_declaration",
    "method_signature",
    "abstract_method_signature",
    "function_item",
    "function_signature_item",
    "preproc_function_def",
    "preproc_def",
    "type_definition",
    "type_declaration",
    "type_alias_declaration",
    "type_item",
    "enum_declaration",
    "lexical_declaration",
    "variable_declaration",
    "macro_definition",
    "declaration",
})

_CALL_NODE_TYPES = frozenset({
    "call_expression",
    "call",
    "method_invocation",
    "new_expression",
    "macro_invocation",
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
    parser = None
    try:
        get_parser_fn = getattr(_tslp, "get_parser", None)
        if callable(get_parser_fn):
            parser = get_parser_fn(lang)
        else:
            get_lang_fn = getattr(_tslp, "get_language", None)
            if callable(get_lang_fn):
                import tree_sitter as _ts

                language = get_lang_fn(lang)
                if language is not None:
                    parser = _ts.Parser(language)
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


def _dedupe_nonempty(items: Iterable[str] | str | None, limit: int) -> list[str]:
    if items is None or limit <= 0:
        return []
    seq = (items,) if isinstance(items, str) else items
    out: list[str] = []
    seen: set[str] = set()
    for raw in seq:
        val = str(raw or "").strip()
        if not val or val in seen:
            continue
        seen.add(val)
        out.append(val)
        if len(out) >= limit:
            break
    return out


def format_ast_breadcrumb(
    file_path: str = "",
    symbol_name: str = "",
    parent_class: str = "",
    calls: Iterable[str] | str | None = None,
    called_by: Iterable[str] | str | None = None,
    *,
    max_calls: int = 4,
    max_called_by: int = 3,
) -> str:
    """Format a concise 1-line `[FILE: ... | SYM: ... | CALLS: ...]` AST context breadcrumb."""
    fp = str(file_path or "").strip()
    sym = str(symbol_name or "").strip()
    parent = str(parent_class or "").strip()
    if parent and sym:
        sym_label = sym if (parent == sym or f"{parent}." in sym or f"{parent}::" in sym) else f"{parent}.{sym}"
    else:
        sym_label = sym or parent

    call_list = _dedupe_nonempty(calls, max_calls)
    caller_list = _dedupe_nonempty(called_by, max_called_by)

    parts: list[str] = []
    if fp:
        parts.append(f"FILE: {fp}")
    if sym_label:
        parts.append(f"SYM: {sym_label}")
    if call_list:
        parts.append(f"CALLS: {', '.join(call_list)}")
    if caller_list:
        parts.append(f"CALLED_BY: {', '.join(caller_list)}")
    if not parts:
        return ""
    return f"[{' | '.join(parts)}]"


def prepend_ast_breadcrumb(
    text: str,
    file_path: str = "",
    symbol_name: str = "",
    parent_class: str = "",
    calls: Iterable[str] | str | None = None,
    called_by: Iterable[str] | str | None = None,
    *,
    enabled: bool = True,
) -> str:
    """Prepend an AST breadcrumb line to chunk text for embedding/reranking without mutating source offsets."""
    if not enabled:
        return text
    bc = format_ast_breadcrumb(
        file_path=file_path,
        symbol_name=symbol_name,
        parent_class=parent_class,
        calls=calls,
        called_by=called_by,
    )
    if not bc:
        return text
    return f"{bc}\n{text}" if text else bc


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


def _extract_go_receiver_scope(raw_bytes: bytes, node: Any) -> str:
    """Extract Go method receiver type name, e.g. `func (r *ShardRouter) Dispatch(...)` -> `ShardRouter`."""
    core = _unwrap_node(node)
    if core.type != "method_declaration":
        return ""
    recv = core.child_by_field_name("receiver")
    if recv is None:
        return ""
    stack = [recv]
    while stack:
        nd = stack.pop()
        if nd.type == "type_identifier":
            return _node_text(raw_bytes, nd).strip()
        if nd.child_count > 0:
            stack.extend(reversed(nd.named_children))
    return ""


def _extract_cpp_qualified_scope(raw_bytes: bytes, node: Any) -> str:
    """Extract C++ out-of-line method qualifier, e.g. `int Foo::bar(...)` -> `Foo`."""
    core = _unwrap_node(node)
    if core.type != "function_definition":
        return ""
    decl = core.child_by_field_name("declarator")
    if decl is None:
        return ""
    stack = [decl]
    while stack:
        nd = stack.pop()
        if nd.type == "qualified_identifier":
            txt = _node_text(raw_bytes, nd).strip()
            if "::" in txt:
                return txt.rsplit("::", 1)[0].lstrip(":").strip()
            return ""
        if nd.child_count > 0:
            stack.extend(reversed(nd.named_children))
    return ""


_MEMBER_DECL_TYPES = frozenset({
    "function_definition",
    "function_declaration",
    "method_definition",
    "method_declaration",
    "method_signature",
    "abstract_method_signature",
    "function_item",
    "function_signature_item",
    "class_definition",
    "class_declaration",
    "struct_specifier",
    "class_specifier",
    "enum_specifier",
    "enum_declaration",
})


def _extract_nested_member_symbols(raw_bytes: bytes, container_node: Any, cap: int = 24) -> tuple[str, ...]:
    """Collect callable/type member names defined directly inside a container node that was not split."""
    out: list[str] = []
    seen: set[str] = set()
    for ch in _container_body_children(container_node):
        core = _unwrap_node(ch)
        if core.type in _MEMBER_DECL_TYPES:
            nm, _ = _extract_symbol_and_kind(raw_bytes, core)
            if nm and nm not in ("constructor", "__init__") and nm not in seen:
                seen.add(nm)
                out.append(nm)
                if len(out) >= cap:
                    break
        elif core.type == "field_declaration":
            # C++ inline method declarations inside class/struct bodies
            decl = core.child_by_field_name("declarator")
            if decl is not None and "function" in decl.type:
                nm = _extract_name_from_declarator(raw_bytes, decl)
                if nm and nm not in seen:
                    seen.add(nm)
                    out.append(nm)
                    if len(out) >= cap:
                        break
    return tuple(out)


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
                    raw_u = txt.split("use", 1)[-1].split("{")[0].split(" as ")[0].rstrip(";").strip()
                    raw_u = raw_u.removeprefix("crate::").removeprefix("super::").removeprefix("self::")
                    raw_u = raw_u.strip(":").strip()
                    if raw_u:
                        path_u = raw_u.replace("::", "/")
                        _add(path_u)
                        # Rust `use crate::mod_name::Symbol;` -> also register parent module `mod_name`
                        if "/" in path_u:
                            parent_u = path_u.rsplit("/", 1)[0]
                            if parent_u:
                                _add(parent_u)
            elif nd.type == "mod_item":
                nm = nd.child_by_field_name("name")
                if nm is not None and nd.child_by_field_name("body") is None:
                    _add(_node_text(raw_bytes, nm))
            continue
        # CommonJS `const x = require("./mod")` at top-level
        if nd.type in ("lexical_declaration", "variable_declaration", "expression_statement"):
            txt = _node_text(raw_bytes, nd)
            if "require(" in txt:
                for q in re.findall(r"""require\s*\(\s*['"]([^'"]+)['"]\s*\)""", txt):
                    _add(q)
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

_OOP_INHERITANCE_LANGS = frozenset({
    "python",
    "cpp",
    "java",
    "typescript",
    "tsx",
    "javascript",
    "jsx",
    "csharp",
    "kotlin",
    "swift",
    "ruby",
    "php",
    "scala",
    "dart",
})


class _AstFileSpanIndex:
    """Single-pass per-file AST token/call/inheritance index queried by byte span via bisect."""

    __slots__ = (
        "raw_bytes",
        "is_ascii",
        "call_starts",
        "call_ends",
        "call_names",
        "call_prefix_max_end",
        "ident_starts",
        "ident_ends",
        "ident_names",
        "inh_starts",
        "inh_bases",
    )

    def __init__(
        self,
        raw_bytes: bytes,
        call_starts: list[int],
        call_ends: list[int],
        call_names: list[str],
        call_prefix_max_end: list[int],
        ident_starts: list[int],
        ident_ends: list[int],
        ident_names: list[str],
        inh_starts: list[int],
        inh_bases: list[tuple[str, ...]],
    ) -> None:
        self.raw_bytes = raw_bytes
        self.is_ascii = raw_bytes.isascii()
        self.call_starts = call_starts
        self.call_ends = call_ends
        self.call_names = call_names
        self.call_prefix_max_end = call_prefix_max_end
        self.ident_starts = ident_starts
        self.ident_ends = ident_ends
        self.ident_names = ident_names
        self.inh_starts = inh_starts
        self.inh_bases = inh_bases

    def refs_for_span(
        self,
        start_byte: int,
        end_byte: int,
        defined_syms: set[str],
        cap: int = 48,
    ) -> tuple[str, ...]:
        if cap <= 0 or end_byte <= start_byte:
            return ()
        call_refs: list[str] = []
        seen_calls: set[str] = set()

        c_starts = self.call_starts
        if c_starts:
            c_ends = self.call_ends
            c_names = self.call_names
            c_pmax = self.call_prefix_max_end
            c_mid = bisect.bisect_left(c_starts, start_byte)
            c_hi = bisect.bisect_left(c_starts, end_byte)
            spanning: list[int] = []
            for j in range(c_mid - 1, -1, -1):
                if c_pmax[j] <= start_byte:
                    break
                if c_ends[j] > start_byte:
                    spanning.append(j)
            for j in reversed(spanning):
                callee = c_names[j]
                if callee not in defined_syms and callee not in seen_calls:
                    seen_calls.add(callee)
                    call_refs.append(callee)
                    if len(call_refs) >= cap:
                        return tuple(call_refs)
            for j in range(c_mid, c_hi):
                callee = c_names[j]
                if callee not in defined_syms and callee not in seen_calls:
                    seen_calls.add(callee)
                    call_refs.append(callee)
                    if len(call_refs) >= cap:
                        return tuple(call_refs)

        i_starts = self.ident_starts
        if i_starts and len(call_refs) < cap:
            i_ends = self.ident_ends
            i_lo = bisect.bisect_right(i_ends, start_byte)
            i_hi = bisect.bisect_left(i_starts, end_byte)
            i_names = self.ident_names
            if i_names:
                for i in range(i_lo, i_hi):
                    ident = i_names[i]
                    if ident not in defined_syms and ident not in seen_calls:
                        seen_calls.add(ident)
                        call_refs.append(ident)
                        if len(call_refs) >= cap:
                            break
            else:
                raw_b = self.raw_bytes
                skip_idents = _SKIP_IDENTS
                is_ascii = self.is_ascii
                for i in range(i_lo, i_hi):
                    sb = i_starts[i]
                    eb = i_ends[i]
                    if eb - sb < 3:
                        continue
                    ident = raw_b[sb:eb].decode("ascii") if is_ascii else raw_b[sb:eb].decode("utf-8", errors="replace").strip()
                    if (
                        len(ident) >= 3
                        and (ident[0].isalpha() or ident[0] == "_")
                        and ident.lower() not in skip_idents
                        and ident not in defined_syms
                        and ident not in seen_calls
                    ):
                        seen_calls.add(ident)
                        call_refs.append(ident)
                        if len(call_refs) >= cap:
                            break
        return tuple(call_refs)

    def inherits_for_span(
        self,
        start_byte: int,
        end_byte: int,
        defined_syms: set[str],
        cap: int = 12,
    ) -> tuple[str, ...]:
        i_starts = self.inh_starts
        if not i_starts or cap <= 0 or end_byte <= start_byte:
            return ()
        lo = bisect.bisect_left(i_starts, start_byte)
        hi = bisect.bisect_left(i_starts, end_byte)
        if lo >= hi:
            return ()
        bases: list[str] = []
        seen: set[str] = set()
        i_bases = self.inh_bases
        for idx in range(lo, hi):
            for ident in i_bases[idx]:
                if ident not in defined_syms and ident not in seen:
                    seen.add(ident)
                    bases.append(ident)
                    if len(bases) >= cap:
                        return tuple(bases)
        return tuple(bases)


def _get_span_query(lang: str, ts_language: Any, collect_inherits: bool) -> Any | None:
    """Build and thread-locally cache a C-level Tree-sitter Query for call/ref/inherit nodes."""
    if ts_language is None:
        return None
    cache = getattr(_TLS, "span_queries", None)
    if cache is None:
        cache = {}
        _TLS.span_queries = cache
    key = (lang, bool(collect_inherits))
    if key in cache:
        return cache[key]
    query_obj = None
    try:
        import tree_sitter as _ts

        id_fn = getattr(ts_language, "id_for_node_kind", None)
        query_cls = getattr(_ts, "Query", None)
        cursor_cls = getattr(_ts, "QueryCursor", None)
        if callable(id_fn) and query_cls is not None and cursor_cls is not None:
            parts: list[str] = []
            for nt in _CALL_NODE_TYPES:
                if id_fn(nt, True) is not None:
                    parts.append(f"({nt}) @call")
            for nt in _REF_IDENT_TYPES:
                if nt != "scoped_identifier" and id_fn(nt, True) is not None:
                    parts.append(f"({nt}) @ref")
            if collect_inherits:
                for nt in _CONTAINER_TYPES:
                    if id_fn(nt, True) is not None:
                        parts.append(f"({nt}) @inh")
            if parts:
                query_obj = (query_cls(ts_language, " ".join(parts)), cursor_cls)
    except Exception:
        query_obj = None
    cache[key] = query_obj
    return query_obj


def _build_ast_span_index(
    raw_bytes: bytes,
    root_node: Any,
    *,
    lang: str | None = None,
    ts_language: Any = None,
    collect_inherits: bool = True,
) -> _AstFileSpanIndex:
    """Extract call, reference identifier, and (optional) inheritance events in a single pass."""
    call_starts: list[int] = []
    call_ends: list[int] = []
    call_names: list[str] = []
    call_prefix_max_end: list[int] = []
    max_call_end = 0

    ident_starts: list[int] = []
    ident_ends: list[int] = []
    ident_names: list[str] = []

    inh_starts: list[int] = []
    inh_bases: list[tuple[str, ...]] = []

    inherit_clauses = _INHERIT_CLAUSE_TYPES
    skip_idents = _SKIP_IDENTS
    inh_ident_types = ("identifier", "type_identifier", "scoped_identifier")

    def _extract_container_bases(nd: Any) -> list[str]:
        bases_c: list[str] = []
        seen_c: set[str] = set()
        clauses: list[Any] = []
        if nd.type == "impl_item":
            tr = nd.child_by_field_name("trait")
            if tr is not None:
                clauses.append(tr)
        else:
            for ch in nd.named_children:
                if ch.type in inherit_clauses or ch.type == "superclasses":
                    clauses.append(ch)
        if clauses:
            st = list(reversed(clauses))
            while st and len(bases_c) < 24:
                cn = st.pop()
                if cn.child_count == 0:
                    if cn.type in inh_ident_types:
                        b_id = raw_bytes[cn.start_byte : cn.end_byte].decode("utf-8", errors="replace").strip()
                        if (
                            len(b_id) >= 2
                            and (b_id[0].isalpha() or b_id[0] == "_")
                            and b_id.lower() not in skip_idents
                            and b_id not in seen_c
                        ):
                            seen_c.add(b_id)
                            bases_c.append(b_id)
                else:
                    st.extend(reversed(cn.children))
        return bases_c

    span_q = _get_span_query(lang or "", ts_language, collect_inherits) if lang else None
    if span_q is not None:
        query_obj, cursor_cls = span_q
        caps = cursor_cls(query_obj).captures(root_node)
        for nd in caps.get("call", ()):
            callee = _extract_callee_ident(raw_bytes, nd)
            if (
                len(callee) >= 3
                and (callee[0].isalpha() or callee[0] == "_")
                and callee.lower() not in skip_idents
            ):
                sb = nd.start_byte
                eb = nd.end_byte
                call_starts.append(sb)
                call_ends.append(eb)
                call_names.append(callee)
                if eb > max_call_end:
                    max_call_end = eb
                call_prefix_max_end.append(max_call_end)
        ref_nodes = caps.get("ref", ())
        ident_starts = [nd.start_byte for nd in ref_nodes]
        ident_ends = [nd.end_byte for nd in ref_nodes]
        if collect_inherits:
            for nd in caps.get("inh", ()):
                bases_c = _extract_container_bases(nd)
                if bases_c:
                    inh_starts.append(nd.start_byte)
                    inh_bases.append(tuple(bases_c))
        return _AstFileSpanIndex(
            raw_bytes=raw_bytes,
            call_starts=call_starts,
            call_ends=call_ends,
            call_names=call_names,
            call_prefix_max_end=call_prefix_max_end,
            ident_starts=ident_starts,
            ident_ends=ident_ends,
            ident_names=ident_names,
            inh_starts=inh_starts,
            inh_bases=inh_bases,
        )

    call_types = _CALL_NODE_TYPES
    ref_types = _REF_IDENT_TYPES
    container_types = _CONTAINER_TYPES

    cursor = root_node.walk()
    while True:
        nd = cursor.node
        ntype = nd.type
        n_children = nd.child_count

        if ntype in ref_types and n_children == 0:
            sb = nd.start_byte
            eb = nd.end_byte
            if eb - sb >= 3:
                ident = raw_bytes[sb:eb].decode("utf-8", errors="replace").strip()
                if (
                    len(ident) >= 3
                    and (ident[0].isalpha() or ident[0] == "_")
                    and ident.lower() not in skip_idents
                ):
                    ident_starts.append(sb)
                    ident_ends.append(eb)
                    ident_names.append(ident)
        else:
            if ntype in call_types:
                callee = _extract_callee_ident(raw_bytes, nd)
                if (
                    len(callee) >= 3
                    and (callee[0].isalpha() or callee[0] == "_")
                    and callee.lower() not in skip_idents
                ):
                    sb = nd.start_byte
                    eb = nd.end_byte
                    call_starts.append(sb)
                    call_ends.append(eb)
                    call_names.append(callee)
                    if eb > max_call_end:
                        max_call_end = eb
                    call_prefix_max_end.append(max_call_end)
            elif collect_inherits and ntype in container_types:
                bases_c = _extract_container_bases(nd)
                if bases_c:
                    inh_starts.append(nd.start_byte)
                    inh_bases.append(tuple(bases_c))

            if n_children > 0 and cursor.goto_first_child():
                continue

        if cursor.goto_next_sibling():
            continue
        went_next = False
        while cursor.goto_parent():
            if cursor.goto_next_sibling():
                went_next = True
                break
        if not went_next:
            break

    return _AstFileSpanIndex(
        raw_bytes=raw_bytes,
        call_starts=call_starts,
        call_ends=call_ends,
        call_names=call_names,
        call_prefix_max_end=call_prefix_max_end,
        ident_starts=ident_starts,
        ident_ends=ident_ends,
        ident_names=ident_names,
        inh_starts=inh_starts,
        inh_bases=inh_bases,
    )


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


def _extract_callee_ident(raw_bytes: bytes, call_node: Any) -> str:
    """Extract the callee symbol name from a call/new/macro AST node across languages."""
    fn_nd = (
        call_node.child_by_field_name("function")
        or call_node.child_by_field_name("constructor")
        or call_node.child_by_field_name("macro")
        or call_node.child_by_field_name("name")
    )
    if fn_nd is None:
        return ""
    cur = fn_nd
    for _ in range(5):
        if cur.type in ("identifier", "type_identifier", "field_identifier", "property_identifier"):
            return _node_text(raw_bytes, cur).strip()
        # Member / scoped / selector / field expression -> take rightmost attribute/method/name
        sub = (
            cur.child_by_field_name("field")
            or cur.child_by_field_name("property")
            or cur.child_by_field_name("attribute")
            or cur.child_by_field_name("name")
        )
        if sub is not None:
            cur = sub
            continue
        if cur.type in ("scoped_identifier", "qualified_identifier"):
            txt = _node_text(raw_bytes, cur).strip()
            return txt.rsplit("::", 1)[-1].strip()
        break
    return ""


def _extract_references_for_span(
    raw_bytes: bytes,
    root_node: Any,
    start_byte: int,
    end_byte: int,
    defined_syms: set[str],
    cap: int = 48,
) -> tuple[str, ...]:
    call_refs: list[str] = []
    other_refs: list[str] = []
    seen_calls: set[str] = set()
    seen_other: set[str] = set()

    def _valid(ident: str) -> bool:
        return (
            len(ident) >= 3
            and ident.lower() not in _SKIP_IDENTS
            and ident not in defined_syms
            and (ident[0].isalpha() or ident[0] == "_")
        )

    stack = [root_node]
    while stack:
        nd = stack.pop()
        if nd.end_byte <= start_byte or nd.start_byte >= end_byte:
            continue
        if nd.type in _CALL_NODE_TYPES and len(call_refs) < cap:
            callee = _extract_callee_ident(raw_bytes, nd)
            if callee and _valid(callee) and callee not in seen_calls:
                seen_calls.add(callee)
                call_refs.append(callee)
        if nd.type in _REF_IDENT_TYPES and nd.child_count == 0:
            if len(other_refs) < cap:
                ident = _node_text(raw_bytes, nd).strip()
                if _valid(ident) and ident not in seen_calls and ident not in seen_other:
                    seen_other.add(ident)
                    other_refs.append(ident)
            continue
        if nd.child_count > 0:
            stack.extend(reversed(nd.children))

    # Call targets strictly first so local variables never evict real caller->callee edges
    merged: list[str] = list(call_refs)
    for r in other_refs:
        if len(merged) >= cap:
            break
        if r not in seen_calls:
            merged.append(r)
    return tuple(merged[:cap])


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


_FALLBACK_SUPPORTED_LANGS = frozenset({
    "python",
    "typescript",
    "tsx",
    "javascript",
    "rust",
    "go",
    "c",
    "cpp",
    "lean",
})

_FALLBACK_CTRL_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "case", "return", "catch", "sizeof",
    "typeof", "delete", "new", "throw", "try", "match", "loop", "defer", "go",
    "select", "range", "do", "until", "with", "assert", "elif", "except",
})


def _regex_extract_imports(content: str, lang: str) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()

    def _add(imp: str):
        c = imp.strip().strip('"').strip("'").strip("<>").strip()
        if not c or len(c) > 160 or c in seen_set:
            return
        seen_set.add(c)
        seen.append(c)

    if lang in ("c", "cpp"):
        for m in re.finditer(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', content, re.M):
            _add(m.group(1))
    elif lang in ("typescript", "tsx", "javascript"):
        for m in re.finditer(r"""(?:import\s+[\s\S]*?\s+from|import|export\s+[\s\S]*?\s+from)\s+['"]([^'"]+)['"]""", content):
            _add(m.group(1))
        for m in re.finditer(r"""require\s*\(\s*['"]([^'"]+)['"]\s*\)""", content):
            _add(m.group(1))
    elif lang == "rust":
        for m in re.finditer(r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+([^;]+);", content, re.M):
            raw_u = m.group(1).split("{")[0].split(" as ")[0].strip()
            raw_u = raw_u.removeprefix("crate::").removeprefix("super::").removeprefix("self::").strip(":").strip()
            if raw_u:
                path_u = raw_u.replace("::", "/")
                _add(path_u)
                if "/" in path_u:
                    parent_u = path_u.rsplit("/", 1)[0]
                    if parent_u:
                        _add(parent_u)
        for m in re.finditer(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", content, re.M):
            _add(m.group(1))
    elif lang == "go":
        for m in re.finditer(r'^\s*import\s+(?:[A-Za-z_][A-Za-z0-9_]*\s+)?"([^"]+)"', content, re.M):
            _add(m.group(1))
        for blk in re.finditer(r"^\s*import\s*\(([\s\S]*?)\)", content, re.M):
            for q in re.findall(r'"([^"]+)"', blk.group(1)):
                _add(q)
    elif lang == "python":
        for m in re.finditer(r"^\s*from\s+(\.*[A-Za-z_][A-Za-z0-9_.]*)\s+import\b", content, re.M):
            ms = m.group(1).lstrip(".")
            if ms:
                _add(ms)
                _add(ms.replace(".", "/"))
        for m in re.finditer(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.]*)", content, re.M):
            ms = m.group(1)
            _add(ms)
            _add(ms.replace(".", "/"))
    elif lang == "lean":
        from .lean_parser import parse_lean_source

        for imp in parse_lean_source(content).imports:
            _add(imp)
    return tuple(seen)


def _regex_extract_refs(raw_body: str, defined_syms: set[str], cap: int = 48) -> tuple[str, ...]:
    call_refs: list[str] = []
    other_refs: list[str] = []
    seen_calls: set[str] = set()
    seen_other: set[str] = set()

    def _valid(ident: str) -> bool:
        return (
            len(ident) >= 3
            and ident.lower() not in _SKIP_IDENTS
            and ident.lower() not in _FALLBACK_CTRL_KEYWORDS
            and ident not in defined_syms
            and (ident[0].isalpha() or ident[0] == "_")
        )

    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(", raw_body):
        ident = m.group(1)
        if _valid(ident) and ident not in seen_calls:
            seen_calls.add(ident)
            call_refs.append(ident)
            if len(call_refs) >= cap:
                break
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b", raw_body):
        ident = m.group(1)
        if _valid(ident) and ident not in seen_calls and ident not in seen_other:
            seen_other.add(ident)
            other_refs.append(ident)
            if len(other_refs) >= cap:
                break
    merged = list(call_refs)
    for r in other_refs:
        if len(merged) >= cap:
            break
        merged.append(r)
    return tuple(merged[:cap])


def _regex_extract_inherits(raw_body: str, lang: str, defined_syms: set[str]) -> tuple[str, ...]:
    bases: list[str] = []
    seen: set[str] = set()

    def _add(nm: str):
        c = nm.strip().split("::")[-1].split(".")[-1]
        if len(c) >= 2 and c.lower() not in _SKIP_IDENTS and c not in defined_syms and c not in seen:
            seen.add(c)
            bases.append(c)

    if lang in ("typescript", "tsx", "javascript"):
        for m in re.finditer(r"\b(?:extends|implements)\s+([A-Za-z_][A-Za-z0-9_,\s<>]*?)(?:\{|implements|$)", raw_body):
            for tok_s in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]+\b", m.group(1)):
                _add(tok_s)
    elif lang == "rust":
        for m in re.finditer(r"\bimpl(?:<[^>]*>)?\s+([A-Za-z_][A-Za-z0-9_:]*)\s+for\s+", raw_body):
            _add(m.group(1))
    elif lang in ("c", "cpp"):
        for m in re.finditer(r"\b(?:class|struct)\s+[A-Za-z_][A-Za-z0-9_]*\s*:\s*(?:public|protected|private)?\s*([A-Za-z_][A-Za-z0-9_:]*)", raw_body):
            _add(m.group(1))
    elif lang == "python":
        for m in re.finditer(r"^\s*class\s+[A-Za-z_][A-Za-z0-9_]*\s*\(([^)]+)\)\s*:", raw_body, re.M):
            for tok_s in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]+\b", m.group(1)):
                _add(tok_s)
    return tuple(bases[:12])


def _chunk_file_regex_fallback(
    rel_path: str,
    content: str,
    lang: str,
    tok,
    block_size: int,
) -> list[AstChunk]:
    """Zero-dependency regex/lexer fallback for symbol, import, and call-graph extraction when tree-sitter is absent."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return []
    n_lines = len(lines)
    line_toks: list[list[int]] = []
    pref_toks: list[int] = [0]
    for ln in lines:
        lt = tok.encode(ln, add_special_tokens=False) or tok.encode(ln.strip() or " ", add_special_tokens=False)
        line_toks.append(lt)
        pref_toks.append(pref_toks[-1] + len(lt))

    def _span_tok_len(l_s: int, l_e: int) -> int:
        return pref_toks[l_e] - pref_toks[l_s - 1]

    hdr_reserve = max(12, block_size // 4)
    pay_budget = max(16, block_size - hdr_reserve)
    file_imports = _regex_extract_imports(content, lang)

    def _find_brace_end(start_idx: int) -> int:
        depth = 0
        opened = False
        for i in range(start_idx, n_lines):
            stripped = re.sub(r"//.*$", "", lines[i])
            stripped = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "", stripped)
            for ch in stripped:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
                    if opened and depth <= 0:
                        return i + 1
            if not opened and ";" in stripped and i > start_idx:
                return i + 1
            if not opened and stripped.rstrip().endswith(";"):
                return i + 1
        return min(n_lines, start_idx + 1)

    def _find_indent_end(start_idx: int) -> int:
        base_ind = len(lines[start_idx]) - len(lines[start_idx].lstrip(" \t"))
        end_line = start_idx + 1
        for i in range(start_idx + 1, n_lines):
            s = lines[i].strip()
            if not s or s.startswith("#"):
                continue
            ind = len(lines[i]) - len(lines[i].lstrip(" \t"))
            if ind <= base_ind:
                break
            end_line = i + 1
        return end_line

    # (ls, le, sym, scope, kind, extra_syms)
    units: list[tuple[int, int, str, str, str, tuple[str, ...]]] = []
    lean_inherits_by_decl: dict[tuple[str, str], tuple[str, ...]] = {}
    cur_scope_stack: list[tuple[int, str]] = []  # (end_line, scope_name)

    if lang == "lean":
        from .lean_parser import extract_lean_references, parse_lean_source

        parsed_lean = parse_lean_source(content)
        file_imports = parsed_lean.imports
        for d in parsed_lean.decls:
            dot_sc = d.scope.replace("::", ".")
            extra_defs = (d.name, f"{dot_sc}.{d.name}") if dot_sc else (d.name,)
            units.append((d.start_line, d.end_line, d.name, d.scope, d.kind, extra_defs))
            if d.inherits:
                lean_inherits_by_decl[(d.name, d.scope)] = d.inherits
    else:
        for idx, ln in enumerate(lines):
            lno = idx + 1
            while cur_scope_stack and lno > cur_scope_stack[-1][0]:
                cur_scope_stack.pop()
            scope = "::".join(s for _, s in cur_scope_stack if s)
            s = ln.rstrip("\r\n")
            st = s.strip()
            if not st or st.startswith(("//", "#", "/*", "*", "import ", "use ", "package ")):
                continue

            sym = ""
            kind = ""
            is_container = False
            new_scope = ""

            if lang in ("typescript", "tsx", "javascript"):
                m = re.match(r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(class|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)", s)
                if m:
                    kw, sym = m.group(1), m.group(2)
                    kind = f"{kw}_declaration"
                    is_container = True
                    new_scope = sym
                else:
                    m = re.match(r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?function\s*\*?\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]", s)
                    if m:
                        sym, kind = m.group(1), "function_declaration"
                    else:
                        m = re.match(r"^\s*(?:export\s+)?(?:declare\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*=", s)
                        if m:
                            sym, kind = m.group(1), "type_alias_declaration"
                        else:
                            m = re.match(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)\s*(?::[^=>{]+)?|[A-Za-z_][A-Za-z0-9_]*)\s*=>", s)
                            if m:
                                sym, kind = m.group(1), "lexical_declaration"
                            elif scope:
                                m = re.match(r"^\s+(?:(?:public|private|protected|static|readonly|async|override|get|set)\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::[^{;]+)?\{", s)
                                if m and m.group(1) not in _FALLBACK_CTRL_KEYWORDS and m.group(1) != "constructor":
                                    sym, kind = m.group(1), "method_definition"
            elif lang == "rust":
                m = re.match(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]", s)
                if m:
                    sym, kind = m.group(1), "function_item"
                else:
                    m = re.match(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)", s)
                    if m:
                        sym, kind = m.group(2), f"{m.group(1)}_item"
                        is_container = True
                        new_scope = sym
                    else:
                        m = re.match(r"^\s*impl(?:<[^>]*>)?\s+(?:[A-Za-z_][A-Za-z0-9_:<>]*\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)", s)
                        if m:
                            le = _find_brace_end(idx)
                            cur_scope_stack.append((le, m.group(1)))
                            continue
                        m = re.match(r"^\s*(?:pub(?:\([^)]*\))?\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)", s)
                        if m:
                            sym, kind = m.group(1), "type_item"
            elif lang == "go":
                m = re.match(r"^\s*func\s+\(\s*[A-Za-z_][A-Za-z0-9_]*\s+\*?([A-Za-z_][A-Za-z0-9_]*)\s*\)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", s)
                if m:
                    scope = m.group(1)
                    sym, kind = m.group(2), "method_declaration"
                else:
                    m = re.match(r"^\s*func\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\[(]", s)
                    if m:
                        sym, kind = m.group(1), "function_declaration"
                    else:
                        m = re.match(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(struct|interface)\b", s)
                        if m:
                            sym, kind = m.group(1), f"{m.group(2)}_type"
                            is_container = True
                        else:
                            m = re.match(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\b", s)
                            if m:
                                sym, kind = m.group(1), "type_declaration"
            elif lang in ("c", "cpp"):
                m = re.match(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", s)
                if m:
                    le = _find_brace_end(idx)
                    cur_scope_stack.append((le, m.group(1)))
                    continue
                m = re.match(r"^\s*(?:class|struct|enum(?:\s+class)?|union)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{)", s)
                if m:
                    sym = m.group(1)
                    if "class" in st.split()[0]:
                        kind = "class_specifier"
                    elif "struct" in st.split()[0]:
                        kind = "struct_specifier"
                    elif "enum" in st.split()[0]:
                        kind = "enum_specifier"
                    else:
                        kind = "union_specifier"
                    is_container = True
                    new_scope = sym
                else:
                    m = re.match(
                        r"^\s*(?:(?:static|inline|virtual|extern|constexpr|explicit|const|unsigned|signed|struct|typename)\s+)*"
                        r"[A-Za-z_][A-Za-z0-9_:<>]*[\s*&]+(?:([A-Za-z_][A-Za-z0-9_]*)::)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{",
                        s,
                    )
                    if m and m.group(2) not in _FALLBACK_CTRL_KEYWORDS:
                        if m.group(1):
                            scope = f"{scope}::{m.group(1)}" if scope else m.group(1)
                        sym, kind = m.group(2), "function_definition"
            elif lang == "python":
                m = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", s)
                if m:
                    sym, kind = m.group(1), "function_definition"
                else:
                    m = re.match(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:(]", s)
                    if m:
                        sym, kind = m.group(1), "class_definition"
                        is_container = True
                        new_scope = sym

            if not sym:
                continue
            le = _find_indent_end(idx) if lang == "python" else _find_brace_end(idx)
            if is_container and new_scope and le > lno:
                if _span_tok_len(lno, le) > pay_budget:
                    cur_scope_stack.append((le, new_scope))
                    units.append((lno, lno, sym, scope, kind, (sym,)))
                else:
                    # Collect nested member names inside small containers (require method header ending in `{`, `:`, or `;` without `return `)
                    body_txt = "".join(lines[idx + 1 : le])
                    nested: list[str] = [sym]
                    for b_ln in body_txt.splitlines():
                        bst = b_ln.strip()
                        if not bst or bst.startswith(("return ", "throw ", "if ", "for ", "while ", "switch ", "//", "/*", "*")):
                            continue
                        mm = re.match(
                            r"^\s+(?:(?:pub(?:\([^)]*\))?|public|private|protected|static|inline|virtual|async|override|readonly|export)\s+)*"
                            r"(?:fn\s+|def\s+|function\s+)?(?:[A-Za-z_][A-Za-z0-9_:<>]*[\s*&]+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?:->[^{;]+|:[^{;]+)?(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?(?:\{|;|:)",
                            b_ln,
                        )
                        if mm:
                            cand = mm.group(1)
                            if cand not in _FALLBACK_CTRL_KEYWORDS and cand not in ("constructor", "__init__") and cand not in nested:
                                nested.append(cand)
                    units.append((lno, le, sym, scope, kind, tuple(nested)))
            else:
                units.append((lno, le, sym, scope, kind, (sym,)))

    if not units:
        units.append((1, n_lines, "", "", "module", ()))

    # Normalize into contiguous non-overlapping spans covering 1..n_lines
    spans: list[tuple[int, int, str, str, str, tuple[str, ...]]] = []
    cur_line = 1
    units.sort(key=lambda u: (u[0], -(u[1] - u[0])))
    for ls, le, sym, sc, kd, syms in units:
        if ls < cur_line and le < cur_line:
            continue
        if ls < cur_line:
            ls = cur_line
        if ls > cur_line:
            if ls - cur_line <= 12 and all(
                _COMMENT_PREFIX_RE.match(lines[i - 1])
                or lines[i - 1].lstrip().startswith(("impl ", "--", "/-", "-/"))
                for i in range(cur_line, ls)
            ):
                ls = cur_line
            else:
                spans.append((cur_line, ls - 1, "", sc, "gap_block", ()))
        spans.append((ls, le, sym, sc, kd, syms))
        cur_line = max(cur_line, le + 1)
    if cur_line <= n_lines:
        if spans and (n_lines - cur_line + 1) <= 4 and _span_tok_len(spans[-1][0], n_lines) <= pay_budget:
            p = spans[-1]
            spans[-1] = (p[0], n_lines, p[2], p[3], p[4], p[5])
        else:
            spans.append((cur_line, n_lines, "", "", "trailing_block", ()))

    # Coalesce tiny leading gap_blocks into the following declaration within pay_budget (matches tree-sitter behavior)
    coalesced: list[tuple[int, int, str, str, str, tuple[str, ...]]] = []
    for sp in spans:
        ls_s, le_s, sym_s, sc_s, kd_s, syms_s = sp
        if (
            coalesced
            and not coalesced[-1][2]
            and coalesced[-1][4] == "gap_block"
            and coalesced[-1][3] == sc_s
            and sym_s
            and _span_tok_len(coalesced[-1][0], le_s) <= pay_budget
        ):
            m_ls = coalesced[-1][0]
            coalesced[-1] = (m_ls, le_s, sym_s, sc_s, kd_s, syms_s)
        else:
            coalesced.append(sp)
    spans = coalesced

    chunks_out: list[AstChunk] = []

    def _emit_fb(l_s: int, l_e: int, body_toks: list[int], sym: str, sc: str, kd: str, def_syms: tuple[str, ...]):
        raw_body = "".join(lines[l_s - 1 : l_e])
        hdr = format_chunk_header(rel_path, l_s, l_e, symbol_name=sym, enclosing_scope=sc, ast_kind=kd)
        hdr_t = tok.encode(hdr, add_special_tokens=False)[: max(4, block_size // 3)]
        cap = max(8, block_size - len(hdr_t))
        seq = (hdr_t + body_toks[:cap])[:block_size]
        def_set = set(def_syms)
        if lang == "lean":
            refs = extract_lean_references(raw_body, def_set)
            inh = lean_inherits_by_decl.get((sym, sc), ())
        else:
            refs = _regex_extract_refs(raw_body, def_set)
            inh = _regex_extract_inherits(raw_body, lang, def_set)
        chunks_out.append(
            AstChunk(
                line_start=int(l_s),
                line_end=int(l_e),
                text=f"{hdr}{raw_body}",
                text_body=raw_body,
                token_ids=seq,
                symbol_name=sym,
                enclosing_scope=sc,
                ast_kind=kd,
                defined_symbols=def_syms,
                imports=file_imports,
                references=refs,
                inherits=inh,
            )
        )

    for ls, le, sym, sc, kd, def_syms in spans:
        if _span_tok_len(ls, le) <= pay_budget:
            flat_t: list[int] = []
            for ln_i in range(ls - 1, le):
                flat_t.extend(line_toks[ln_i])
            _emit_fb(ls, le, flat_t, sym, sc, kd, def_syms)
            continue
        split_idx = 0
        cont_sc = f"{sc}::{sym}" if (sc and sym and not sc.endswith(sym)) else (sym or sc)
        cur_ls = ls
        cur_t: list[int] = []
        for ln_i in range(ls, le + 1):
            lt = line_toks[ln_i - 1]
            if cur_t and len(cur_t) + len(lt) > pay_budget:
                _emit_fb(cur_ls, ln_i - 1, cur_t, sym if split_idx == 0 else "", sc if split_idx == 0 else cont_sc, kd, def_syms if split_idx == 0 else ())
                split_idx += 1
                cur_t = list(lt)
                cur_ls = ln_i
            else:
                cur_t.extend(lt)
        if cur_t and cur_ls <= le:
            _emit_fb(cur_ls, le, cur_t, sym if split_idx == 0 else "", sc if split_idx == 0 else cont_sc, kd, def_syms if split_idx == 0 else ())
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
    if lang == "lean":
        return _chunk_file_regex_fallback(rel_path, content, lang, tok, block_size), True
    parser = _get_parser(lang) if lang is not None else None
    if parser is None:
        if lang in _FALLBACK_SUPPORTED_LANGS:
            return _chunk_file_regex_fallback(rel_path, content, lang, tok, block_size), True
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
        if lang in _FALLBACK_SUPPORTED_LANGS:
            return _chunk_file_regex_fallback(rel_path, content, lang, tok, block_size), True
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
    encode_fn = tok.encode
    space_toks = encode_fn(" ", add_special_tokens=False)
    line_tok_cache: dict[str, list[int]] = {}
    for ln in lines:
        cur_b += len(ln) if ln.isascii() else len(ln.encode("utf-8", errors="replace"))
        line_byte_starts.append(cur_b)
        if ln.isspace():
            lt = space_toks
        elif len(ln) <= 64:
            lt = line_tok_cache.get(ln)  # type: ignore[assignment]
            if lt is None:
                lt = encode_fn(ln, add_special_tokens=False)
                if not lt:
                    stripped = ln.strip()
                    lt = encode_fn(stripped, add_special_tokens=False) if stripped else space_toks
                line_tok_cache[ln] = lt
        else:
            lt = encode_fn(ln, add_special_tokens=False)
            if not lt:
                stripped = ln.strip()
                lt = encode_fn(stripped, add_special_tokens=False) if stripped else space_toks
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
    units: list[tuple[int, int, str, str, str, tuple[str, ...]]] = []  # (ls, le, symbol, scope, kind, extra_defs)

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
                        nested = _extract_nested_member_symbols(raw_bytes, ch)
                        all_d = tuple(dict.fromkeys([ns_name, *nested]))
                        units.append((ls, le, ns_name, scope, ch.type, all_d))
                    else:
                        body_c = _container_body_children(ch)
                        _collect(body_c, next_scope)
                else:
                    # Include-guard #ifndef / #if / extern "C" wrapper -> unwrap body cleanly
                    _collect(list(ch.children), scope)
                continue

            if _is_container_node(ch):
                core_c = _unwrap_node(ch)
                sym, kind = _extract_symbol_and_kind(raw_bytes, ch)
                # Rust `impl Type { fn ... }` / `impl Trait for Type { fn ... }`: unwrap methods under `Type` scope
                # so each method has an exact line range & symbol_name without shadowing `struct Type`.
                if core_c.type == "impl_item":
                    body_c = _container_body_children(ch)
                    has_methods = any(
                        _unwrap_node(bc).type in ("function_item", "function_signature_item")
                        for bc in body_c
                    )
                    if has_methods:
                        next_scope = f"{scope}::{sym}" if (scope and sym) else (sym or scope)
                        _collect(body_c, next_scope)
                        continue
                if span_toks <= pay_budget:
                    nested = _extract_nested_member_symbols(raw_bytes, ch)
                    all_d = tuple(dict.fromkeys(([sym] if sym else []) + list(nested)))
                    units.append((ls, le, sym, scope, kind, all_d))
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
                                units.append((ls, header_end, sym, scope, kind, (sym,)))
                            _collect(body_c[non_preamble_idx:], next_scope)
                        else:
                            units.append((ls, le, sym, scope, kind, (sym,) if sym else ()))
                    else:
                        units.append((ls, le, sym, scope, kind, (sym,) if sym else ()))
                continue

            sym, kind = _extract_symbol_and_kind(raw_bytes, ch)
            eff_scope = scope
            if not eff_scope and kind == "method_declaration":
                eff_scope = _extract_go_receiver_scope(raw_bytes, ch)
            elif kind == "function_definition" and not norm_low.endswith(".c"):
                q_sc = _extract_cpp_qualified_scope(raw_bytes, ch)
                if q_sc:
                    eff_scope = f"{scope}::{q_sc}" if scope else q_sc
            units.append((ls, le, sym, eff_scope, kind, (sym,) if sym else ()))

    _collect(list(root.children), "")
    if not units:
        if fallback_line_chunker is None:
            return [], False
        raw_fb = fallback_line_chunker(rel_path, content, tok, block_size)
        return [AstChunk(ls, le, btxt, bbody, toks) for ls, le, btxt, bbody, toks in raw_fb], False

    # Merge tiny trailing semicolons / comment lines / gaps smoothly and enforce 100% line coverage.
    spans: list[tuple[int, int, str, str, str, tuple[str, ...]]] = []
    cur_line = 1

    def _extend_with_item(it_ls: int, it_le: int, sym: str, sc: str, kd: str, extra_defs: tuple[str, ...]):
        nonlocal cur_line
        # Attach immediately preceding comment/whitespace/impl-header lines to this AST item if gap <= 12 lines
        if it_ls > cur_line:
            gap_lines = it_ls - cur_line
            if gap_lines <= 12 and all(
                _COMMENT_PREFIX_RE.match(lines[i - 1])
                or lines[i - 1].lstrip().startswith(("impl ", "impl<"))
                for i in range(cur_line, it_ls)
            ):
                it_ls = cur_line
            else:
                spans.append((cur_line, it_ls - 1, "", sc, "gap_block", ()))
        defs_t = extra_defs if extra_defs else ((sym,) if sym else ())
        spans.append((it_ls, it_le, sym, sc, kd, defs_t))
        cur_line = max(cur_line, it_le + 1)

    # Deduplicate overlapping line intervals caused by wrapper boundaries
    units.sort(key=lambda u: (u[0], -(u[1] - u[0])))
    for ls, le, sym, sc, kd, extra_defs in units:
        if ls < cur_line and le < cur_line:
            continue
        if ls < cur_line:
            ls = cur_line
        if ls <= le:
            _extend_with_item(ls, le, sym, sc, kd, extra_defs)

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

    _separate_decl_kinds = _CONTAINER_TYPES | frozenset({
        "function_definition",
        "function_declaration",
        "method_definition",
        "method_declaration",
        "function_item",
    })

    # Greedily coalesce adjacent small sibling items in the same enclosing_scope within pay_budget,
    # while keeping distinct named functions/methods/containers separate for exact per-symbol call-graph edges.
    merged: list[tuple[int, int, str, str, str, list[str]]] = []
    for ls, le, sym, sc, kd, syms in spans:
        if merged:
            m_ls, m_le, m_sym, m_sc, m_kd, m_syms = merged[-1]
            block_separate_merge = (
                bool(sym)
                and bool(m_sym)
                and (kd in _separate_decl_kinds or m_kd in _separate_decl_kinds)
            )
            if (
                not block_separate_merge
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
    collect_inherits = lang in _OOP_INHERITANCE_LANGS
    span_index = _build_ast_span_index(
        raw_bytes,
        root,
        lang=lang,
        ts_language=getattr(parser, "language", None),
        collect_inherits=collect_inherits,
    )

    def _emit_chunk(l_start: int, l_end: int, body_toks: list[int], sym: str, sc: str, kd: str, def_syms: tuple[str, ...]):
        raw_body = "".join(lines[l_start - 1 : l_end])
        hdr = format_chunk_header(rel_path, l_start, l_end, symbol_name=sym, enclosing_scope=sc, ast_kind=kd)
        hdr_t = tok.encode(hdr, add_special_tokens=False)[: max(4, block_size // 3)]
        cap = max(8, block_size - len(hdr_t))
        seq = (hdr_t + body_toks[:cap])[:block_size]
        b_start = line_byte_starts[l_start - 1]
        b_end = line_byte_starts[l_end]
        def_set = set(def_syms)
        refs = span_index.refs_for_span(b_start, b_end, def_set)
        inherits = span_index.inherits_for_span(b_start, b_end, def_set) if collect_inherits else ()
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
