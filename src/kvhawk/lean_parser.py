"""Zero-dependency Lean 4 / Mathlib4 structural parser for AST chunking, skeletonization, and symbol graphs."""
from __future__ import annotations

import re
from dataclasses import dataclass

_LEAN_DECL_MODS = r"(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
_LEAN_DECL_KW = r"(theorem|lemma|def|abbrev|structure|class|instance|inductive|coinductive|axiom|opaque)"
_LEAN_DECL_RE = re.compile(rf"^{_LEAN_DECL_MODS}{_LEAN_DECL_KW}\b(.*)$")

_LEAN_IMPORT_RE = re.compile(
    r"^(?:(?:public|private|meta)\s+)*import\s+([A-Za-z_][A-Za-z0-9_.']*)"
)
_LEAN_NAMESPACE_RE = re.compile(r"^namespace\s+([A-Za-z_][A-Za-z0-9_.']*)")
_LEAN_SECTION_RE = re.compile(r"^section(?:\s+([A-Za-z_][A-Za-z0-9_.']*))?(?:\s|$)")
_LEAN_END_RE = re.compile(r"^end(?:\s+([A-Za-z_][A-Za-z0-9_.']*))?(?:\s|$)")
_LEAN_OPEN_RE = re.compile(r"^(?:scoped\s+)?open\s+(.+)$")
_LEAN_IDENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)")

_LEAN_CMD_STARTERS = (
    "import ",
    "public import ",
    "private import ",
    "meta import ",
    "namespace ",
    "section",
    "end",
    "open ",
    "scoped open ",
    "variable ",
    "variables ",
    "universe ",
    "universes ",
    "set_option ",
    "attribute ",
    "mutual",
    "example",
    "#",
    "@[",
)

_LEAN_KEYWORDS = frozenset({
    "theorem", "lemma", "def", "abbrev", "structure", "class", "instance",
    "inductive", "coinductive", "axiom", "opaque", "constant", "example",
    "private", "protected", "noncomputable", "partial", "unsafe", "scoped", "local",
    "namespace", "section", "end", "mutual", "import", "open", "variable", "universe",
    "set_option", "attribute", "where", "extends", "deriving", "with", "match",
    "have", "show", "suffices", "let", "fun", "forall", "exists", "if", "then",
    "else", "do", "return", "for", "in", "by", "calc", "from", "sorry", "admit",
    "exact", "apply", "rw", "rewrite", "simp", "dsimp", "ring", "omega", "linarith",
    "nlinarith", "norm_num", "aesop", "tauto", "decide", "rfl", "intro", "intros",
    "cases", "rcases", "obtain", "induction", "constructor", "use", "ext", "funext",
    "congr", "assumption", "contradiction", "trivial", "refine", "change", "specialize",
    "type", "prop", "sort", "nat", "int", "bool", "string", "true", "false", "and",
    "or", "not", "iff", "hiding", "renaming", "only", "public", "meta",
})


@dataclass(frozen=True)
class LeanDecl:
    """Parsed Lean 4 declaration span with namespace scope and signature boundary."""

    name: str
    kind: str
    scope: str
    start_line: int
    hdr_line: int
    sig_end_line: int
    end_line: int
    inherits: tuple[str, ...] = ()


@dataclass(frozen=True)
class LeanParsedFile:
    """Structured parse output for a Lean 4 source file."""

    imports: tuple[str, ...]
    decls: tuple[LeanDecl, ...]
    open_namespaces: tuple[str, ...]


def _mask_lean_comments_and_strings(lines: list[str]) -> list[str]:
    """Mask Lean `--` line comments, nested `/- ... -/` block comments, and string literals with spaces."""
    masked: list[str] = []
    block_depth = 0
    for line in lines:
        n = len(line)
        out: list[str] = []
        in_str = False
        i = 0
        while i < n:
            ch = line[i]
            if block_depth > 0:
                if ch == "/" and i + 1 < n and line[i + 1] == "-":
                    block_depth += 1
                    out.append("  ")
                    i += 2
                    continue
                if ch == "-" and i + 1 < n and line[i + 1] == "/":
                    block_depth -= 1
                    out.append("  ")
                    i += 2
                    continue
                out.append(" ")
                i += 1
                continue
            if in_str:
                if ch == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                out.append(" ")
                i += 1
                continue
            if ch == "-" and i + 1 < n and line[i + 1] == "-":
                out.append(" " * (n - i))
                break
            if ch == "/" and i + 1 < n and line[i + 1] == "-":
                block_depth += 1
                out.append("  ")
                i += 2
                continue
            if ch == '"':
                in_str = True
                out.append(" ")
                i += 1
                continue
            if ch == "'":
                prev_is_id = i > 0 and (line[i - 1].isalnum() or line[i - 1] in ("_", "'"))
                if not prev_is_id:
                    if i + 2 < n and line[i + 1] != "\\" and line[i + 2] == "'":
                        out.append("   ")
                        i += 3
                        continue
                    if i + 3 < n and line[i + 1] == "\\" and line[i + 3] == "'":
                        out.append("    ")
                        i += 4
                        continue
            out.append(ch)
            i += 1
        masked.append("".join(out))
    return masked


def _strip_leading_lean_attrs(st: str) -> tuple[str, int]:
    """Strip inline `@[...]` attribute blocks from a stripped line, returning `(rest, open_bracket_delta)`."""
    s = st.lstrip()
    while s.startswith("@["):
        depth = 0
        end_pos = -1
        for i in range(1, len(s)):
            if s[i] == "[":
                depth += 1
            elif s[i] == "]":
                depth -= 1
                if depth == 0:
                    end_pos = i
                    break
        if end_pos < 0:
            return "", 1
        s = s[end_pos + 1 :].lstrip()
    return s, 0


def _is_lean_command_or_decl(st: str) -> bool:
    if not st:
        return False
    if st.startswith("@["):
        return True
    s_no_attr, unclosed = _strip_leading_lean_attrs(st)
    if unclosed:
        return True
    if not s_no_attr:
        return False
    if _LEAN_DECL_RE.match(s_no_attr):
        return True
    for pref in _LEAN_CMD_STARTERS:
        if s_no_attr == pref.strip() or s_no_attr.startswith(pref):
            return True
    return False


def _find_sig_end_line(code_lines: list[str], hdr_idx: int, end_idx: int, kind: str) -> int:
    """Locate the 1-based line where a Lean 4 declaration signature ends (`:=`, `:= by`, or `where`)."""
    depth = 0
    for j in range(hdr_idx, end_idx + 1):
        ln = code_lines[j]
        if j > hdr_idx and kind in ("inductive", "coinductive") and depth == 0 and ln.lstrip().startswith("|"):
            return j
        n = len(ln)
        k = 0
        while k < n:
            ch = ln[k]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0:
                if ch == ":" and k + 1 < n and ln[k + 1] == "=":
                    return j + 1
                if ln[k:].startswith("where") and (k == 0 or not ln[k - 1].isalnum()) and (
                    k + 5 >= n or not (ln[k + 5].isalnum() or ln[k + 5] == "_")
                ):
                    return j + 1
            k += 1
    return end_idx + 1


def _extract_lean_inherits(code_lines: list[str], hdr_idx: int, sig_end_idx: int, kind: str) -> tuple[str, ...]:
    if kind not in ("structure", "class", "instance"):
        return ()
    sig_txt = " ".join(ln.strip() for ln in code_lines[hdr_idx : sig_end_idx + 1])
    bases: list[str] = []
    seen: set[str] = set()

    def _add(nm: str) -> None:
        leaf = nm.strip().split(".")[-1]
        if len(leaf) >= 2 and leaf.lower() not in _LEAN_KEYWORDS and leaf not in seen:
            seen.add(leaf)
            bases.append(leaf)

    if kind in ("structure", "class"):
        m = re.search(r"\bextends\s+(.+?)(?:\bwhere\b|:=|$)", sig_txt)
        if m:
            for part in m.group(1).split(","):
                tok_m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_.']*)", part)
                if tok_m:
                    _add(tok_m.group(1))
    else:
        # `instance [inst] : TypeClass Arg ... where`
        # Strip bracketed/parenthesized binders at depth > 0 then inspect after `:`
        depth = 0
        after_colon = ""
        for idx_c, ch in enumerate(sig_txt):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0 and sig_txt[idx_c : idx_c + 2] != ":=":
                after_colon = sig_txt[idx_c + 1 :]
                break
        if after_colon:
            tok_m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_.']*)", after_colon)
            if tok_m:
                _add(tok_m.group(1))
    return tuple(bases[:12])


def parse_lean_source(source: str) -> LeanParsedFile:
    """Parse Lean 4 imports, active `namespace`/`section` scopes, and top/nested declarations."""
    raw_lines = source.splitlines()
    if not raw_lines:
        return LeanParsedFile(imports=(), decls=(), open_namespaces=())

    code_lines = _mask_lean_comments_and_strings(raw_lines)
    n_lines = len(raw_lines)

    imports: list[str] = []
    seen_imps: set[str] = set()
    open_ns: list[str] = []
    seen_open: set[str] = set()
    decls: list[LeanDecl] = []

    scope_stack: list[tuple[str, str]] = []  # ("namespace" | "section" | "mutual", name)
    pending_attr_start: int | None = None
    in_multiline_attr = False
    attr_bracket_depth = 0

    def _add_imp(val: str) -> None:
        v = val.strip()
        if v and v not in seen_imps:
            seen_imps.add(v)
            imports.append(v)

    def _active_ns() -> str:
        parts = [nm for kind, nm in scope_stack if kind == "namespace" and nm]
        return "::".join(parts)

    idx = 0
    while idx < n_lines:
        lno = idx + 1
        st = code_lines[idx].strip()
        raw_st = raw_lines[idx].lstrip()

        if in_multiline_attr:
            for ch in st:
                if ch == "[":
                    attr_bracket_depth += 1
                elif ch == "]":
                    attr_bracket_depth = max(0, attr_bracket_depth - 1)
            if attr_bracket_depth == 0:
                in_multiline_attr = False
            idx += 1
            continue

        if not st:
            if not raw_st or raw_st.startswith("/--"):
                # Blank lines or doc comments remain valid right before `@[attr]`?
                # If a blank line follows `@[attr]` without a decl, keep pending_attr_start only across comments.
                if not raw_st:
                    pending_attr_start = None
            idx += 1
            continue

        if st.startswith("@["):
            if pending_attr_start is None:
                pending_attr_start = lno
            rest_after_attr, unclosed = _strip_leading_lean_attrs(st)
            if unclosed:
                in_multiline_attr = True
                attr_bracket_depth = st.count("[") - st.count("]")
                if attr_bracket_depth <= 0:
                    in_multiline_attr = False
                idx += 1
                continue
            if not rest_after_attr:
                idx += 1
                continue
            st_decl = rest_after_attr
        else:
            st_decl = st

        m_imp = _LEAN_IMPORT_RE.match(st_decl)
        if m_imp:
            pending_attr_start = None
            mod = m_imp.group(1)
            _add_imp(mod)
            if "." in mod:
                _add_imp(mod.replace(".", "/"))
            idx += 1
            continue

        m_open = _LEAN_OPEN_RE.match(st_decl)
        if m_open:
            pending_attr_start = None
            head_part = re.split(r"\b(?:in|hiding|renaming|only)\b", m_open.group(1), maxsplit=1)[0]
            head_part = head_part.split("(", 1)[0]
            for ns_tok in re.findall(r"[A-Za-z_][A-Za-z0-9_.']*", head_part):
                if ns_tok not in seen_open:
                    seen_open.add(ns_tok)
                    open_ns.append(ns_tok)
            idx += 1
            continue

        m_ns = _LEAN_NAMESPACE_RE.match(st_decl)
        if m_ns:
            pending_attr_start = None
            for part in m_ns.group(1).split("."):
                if part:
                    scope_stack.append(("namespace", part))
            idx += 1
            continue

        m_sec = _LEAN_SECTION_RE.match(st_decl)
        if m_sec and (st_decl == "section" or st_decl.startswith("section ")):
            pending_attr_start = None
            scope_stack.append(("section", m_sec.group(1) or ""))
            idx += 1
            continue

        if st_decl == "mutual" or st_decl.startswith("mutual "):
            pending_attr_start = None
            scope_stack.append(("mutual", ""))
            idx += 1
            continue

        m_end = _LEAN_END_RE.match(st_decl)
        if m_end and (st_decl == "end" or st_decl.startswith("end ")):
            pending_attr_start = None
            end_target = m_end.group(1)
            if end_target:
                for part in reversed(end_target.split(".")):
                    for pos in range(len(scope_stack) - 1, -1, -1):
                        if scope_stack[pos][1] == part:
                            del scope_stack[pos:]
                            break
            elif scope_stack:
                scope_stack.pop()
            idx += 1
            continue

        m_decl = _LEAN_DECL_RE.match(st_decl)
        if m_decl:
            kind = m_decl.group(1)
            rest = m_decl.group(2).strip()
            raw_name = ""
            if kind == "instance":
                if not rest or rest[0] in (":", "(", "{", "[", "|") or rest.startswith(("where", ":=")):
                    raw_name = f"instance_L{lno}"
                else:
                    id_m = _LEAN_IDENT_RE.match(rest)
                    raw_name = id_m.group(1) if id_m else f"instance_L{lno}"
            else:
                id_m = _LEAN_IDENT_RE.match(rest)
                if id_m:
                    raw_name = id_m.group(1)

            if raw_name:
                start_line = pending_attr_start if pending_attr_start is not None else lno
                pending_attr_start = None
                base_ind = len(raw_lines[idx]) - len(raw_lines[idx].lstrip(" \t"))
                active_ns = _active_ns()
                if "." in raw_name:
                    extra_ns, leaf_name = raw_name.rsplit(".", 1)
                    extra_scope = extra_ns.replace(".", "::")
                    decl_scope = f"{active_ns}::{extra_scope}" if active_ns else extra_scope
                else:
                    leaf_name = raw_name
                    decl_scope = active_ns

                last_content_idx = idx
                j = idx + 1
                while j < n_lines:
                    raw_j = raw_lines[j]
                    raw_j_l = raw_j.lstrip()
                    code_j = code_lines[j]
                    st_j = code_j.strip()
                    ind_j = len(raw_j) - len(raw_j_l)
                    if not raw_j_l:
                        j += 1
                        continue
                    if not st_j:
                        # Pure comment line: break on doc/attr before next top-level decl, keep indented proof comments
                        if ind_j <= base_ind and raw_j_l.startswith(("/--", "@[")):
                            break
                        if ind_j > base_ind:
                            last_content_idx = j
                        j += 1
                        continue
                    if ind_j < base_ind:
                        break
                    if ind_j == base_ind:
                        if st_j.startswith(("|", "where", "deriving", ":=")) or st_j == "by" or st_j.startswith("by "):
                            last_content_idx = j
                            j += 1
                            continue
                        if _is_lean_command_or_decl(st_j):
                            break
                    last_content_idx = j
                    j += 1

                sig_end_line = _find_sig_end_line(code_lines, idx, last_content_idx, kind)
                inh = _extract_lean_inherits(code_lines, idx, sig_end_line - 1, kind)
                decls.append(
                    LeanDecl(
                        name=leaf_name,
                        kind=kind,
                        scope=decl_scope,
                        start_line=start_line,
                        hdr_line=lno,
                        sig_end_line=max(lno, min(last_content_idx + 1, sig_end_line)),
                        end_line=last_content_idx + 1,
                        inherits=inh,
                    )
                )
                idx = last_content_idx + 1
                continue

        pending_attr_start = None
        idx += 1

    return LeanParsedFile(
        imports=tuple(imports),
        decls=tuple(decls),
        open_namespaces=tuple(open_ns),
    )


def extract_lean_references(raw_body: str, defined_syms: set[str], cap: int = 48) -> tuple[str, ...]:
    """Extract referenced Lean 4 theorem/lemma/definition identifiers from a code span."""
    lines = raw_body.splitlines()
    masked = "\n".join(_mask_lean_comments_and_strings(lines))
    refs: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)", masked):
        full_tok = m.group(1)
        candidates = [full_tok.rsplit(".", 1)[-1]] if "." in full_tok else [full_tok]
        for ident in candidates:
            if (
                len(ident) >= 3
                and ident.lower() not in _LEAN_KEYWORDS
                and ident not in defined_syms
                and ident not in seen
            ):
                seen.add(ident)
                refs.append(ident)
                if len(refs) >= cap:
                    return tuple(refs)
    return tuple(refs)
