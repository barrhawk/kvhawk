"""Phase 1: Bounded 2-to-3 Hop Active 4K KV Paging Loop Controller (Zero-PyTorch CPU Default).

Implements Tier-1 hot exact grounding over the verified `4096` fixed Triton KV bucket:
  - Hop 1: Coarse route + inspect top symbols inside a tight `<= 4096`-token active KV window ->
    emit refined symbol query (from the frozen 2B model's decode, gated by deterministic code grounding).
  - Hop 2 (and Hop 3 for transitive alias chains, strictly bounded at `max_hops <= 3`):
    Swap the active `4096`-token KV cache to the verbatim `#define`/definition block + immediate
    AST callers/dependents + chain anchor block -> decode the exact grounded literal.

Design guarantees:
  - Zero `torch` / `triton` imports (preserves KVHawk's Zero-PyTorch CPU default).
  - Hard token budget enforcement: every hop stays strictly `<= 4096` tokens (`4096` fixed bucket).
  - Zero self-grading: deterministic verifiers ONLY validate grounding and refine queries; the
    final literal answer is ALWAYS decoded by the neural model attending over the active 4K KV cache.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

ACTIVE_KV_BUCKET_TOKENS: int = 4096
DEFAULT_MAX_HOPS: int = 3
DEFAULT_MAX_BLOCKS_PER_HOP: int = 7
DEFAULT_MAX_BLOCK_TOKENS: int = 511
DEFAULT_SLIDING_WINDOW_FOCUS_TOKENS: int = 448
DEFAULT_HEADER_RESERVE_TOKENS: int = 48
DEFAULT_PROMPT_RESERVE_TOKENS: int = 160

_LITERAL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|-?[0-9]+)$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,63}$")
_FIELD_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_UPPER_MACRO_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,63})\b")
_SNAKE_IDENT_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
_CODE_PATH_RE = re.compile(r"\b([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9_]+)\b")
_C_STD_MACROS = frozenset({
    "NULL", "TRUE", "FALSE", "EOF", "MIN", "MAX", "LOG", "ERROR", "WARNING", "NOTICE",
    "EINVAL", "ENOMEM", "EAGAIN", "EIO", "ENOENT", "ERANGE", "EPERM", "EBUSY",
    "UINT8_MAX", "UINT16_MAX", "UINT32_MAX", "UINT64_MAX", "INT_MAX", "INT_MIN",
    "SIZE_MAX", "PRIu64", "PRId64", "PRIx64", "FILE", "LINE", "ASSERT", "DEBUG",
    "HEX", "END", "ARCHIVE", "TODO", "NOTE", "API", "CPU", "GPU", "RAM", "ROM",
})
_NON_SYMBOL_WORDS = frozenset({
    "the", "and", "for", "not", "none", "null", "true", "false", "unknown",
    "answer", "value", "literal", "macro", "constant", "symbol", "defined",
    "file", "struct", "function", "return", "header", "field", "array", "size",
    "another", "other", "separate", "exact", "using", "declares", "fixed",
    "what", "does", "which", "that", "this", "from", "into", "with", "name",
})


def normalize_literal_answer(text: str) -> str:
    """Deterministic literal normalizer matching Stage 1 / Dynamometer Gate B EM rules."""
    s = str(text or "").strip()
    # Strip optional structured prefixes if a model emits `ANSWER: ...` or `LOOKUP: ...`
    m = re.match(r"^(?:ANSWER|LOOKUP|SYMBOL|VALUE)\s*:\s*(.+)$", s, re.I)
    if m:
        s = m.group(1).strip()
    # Take first non-empty line
    for ln in s.splitlines():
        ln_s = ln.strip()
        if ln_s:
            s = ln_s
            break
    return re.sub(r"\s+", " ", s.strip().strip("`\"'.,;:()[]{}")).strip()


def is_exact_literal(token: str) -> bool:
    """Return True if `token` is a clean hex (`0x...`) or decimal integer literal."""
    return bool(_LITERAL_RE.fullmatch(normalize_literal_answer(token)))


def is_code_identifier(token: str) -> bool:
    """Return True if `token` is a plausible code macro/constant identifier (and not a literal)."""
    norm = normalize_literal_answer(token)
    if not norm or is_exact_literal(norm):
        return False
    if not _IDENT_RE.fullmatch(norm):
        return False
    if norm.lower() in _NON_SYMBOL_WORDS or norm in _C_STD_MACROS:
        return False
    return True


def select_fixed_bucket_4k(seq_len: int, max_bucket: int = ACTIVE_KV_BUCKET_TOKENS) -> int:
    """Return the fixed Triton bucket for `seq_len` (strictly `4096` when within Phase 1 budget)."""
    n = max(1, int(seq_len))
    if n <= max_bucket:
        return max_bucket
    step = ACTIVE_KV_BUCKET_TOKENS
    return ((n + step - 1) // step) * step


def _strip_line_comments(line: str) -> str:
    """Remove trailing C/C++/Python line comments (`// ...`, `/* ... */`, `# ...` after col 0)."""
    s = re.sub(r"/\*.*?\*/", "", line)
    idx_cpp = s.find("//")
    if idx_cpp >= 0:
        s = s[:idx_cpp]
    # Preserve leading C preprocessor `#define`, strip trailing Python `# comment`
    if not s.lstrip().startswith("#"):
        idx_py = s.find("#")
        if idx_py >= 0:
            s = s[:idx_py]
    return s


def _extract_brace_block(text: str, open_brace_idx: int, *, max_chars: int = 2400) -> str:
    """Extract balanced `{ ... }` body starting at `open_brace_idx` without bleeding into following decls."""
    n = len(text)
    if open_brace_idx < 0 or open_brace_idx >= n or text[open_brace_idx] != "{":
        return ""
    limit = min(n, open_brace_idx + max_chars)
    depth = 0
    i = open_brace_idx
    in_str: str | None = None
    while i < limit:
        ch = text[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < limit:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "/" and i + 1 < limit:
            nxt = text[i + 1]
            if nxt == "/":
                nl = text.find("\n", i + 2, limit)
                i = (nl + 1) if nl >= 0 else limit
                continue
            if nxt == "*":
                end_c = text.find("*/", i + 2, limit)
                i = (end_c + 2) if end_c >= 0 else limit
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i]
        i += 1
    return text[open_brace_idx + 1 : limit]


def _extract_struct_body(text: str, struct_name: str) -> str | None:
    """Return brace-balanced body of `struct <name> { ... }` or `typedef struct ... { ... } <name>;`."""
    esc = re.escape(struct_name)
    m_st = re.search(rf"\b(?:struct|union)\s+{esc}\b[^{{;]*\{{", text)
    if m_st:
        return _extract_brace_block(text, m_st.end() - 1)
    # Match `typedef struct [tag] { ... } struct_name;` by finding the balanced `{ ... }` ending right before `struct_name;`
    m_td = re.search(rf"\}}\s*{esc}\s*;", text)
    if m_td:
        close_idx = m_td.start()
        depth = 0
        for j in range(close_idx, -1, -1):
            if text[j] == "}":
                depth += 1
            elif text[j] == "{":
                depth -= 1
                if depth == 0:
                    return text[j + 1 : close_idx]
    return None


def extract_query_anchors(question: str) -> dict[str, str | None]:
    """Extract file path, primary entry symbol, and optional struct field from a code query (with or without backticks)."""
    q = question or ""
    ticks = [t.strip() for t in _BACKTICK_RE.findall(q) if t.strip()]
    rel_path: str | None = None
    symbols: list[str] = []
    short_ticks: list[str] = []
    for t in ticks:
        if ("/" in t or "." in t) and rel_path is None and not t.startswith("0x"):
            rel_path = t
        elif _IDENT_RE.fullmatch(t):
            symbols.append(t)
        elif _FIELD_IDENT_RE.fullmatch(t):
            short_ticks.append(t)

    # Explicit `field `<name>`` or `field <name>` (supports 1-2 char field names like `id` or `fd`)
    field_name: str | None = None
    m_fld = re.search(r"\bfield\s+`([A-Za-z_][A-Za-z0-9_]*)`", q)
    if not m_fld:
        m_fld = re.search(r"\bfield\s+([A-Za-z_][A-Za-z0-9_]*)\b", q)
    if m_fld:
        cand_f = m_fld.group(1)
        if cand_f.lower() not in _NON_SYMBOL_WORDS:
            field_name = cand_f

    entry_sym: str | None = None
    if symbols:
        if field_name and symbols[0] == field_name and len(symbols) >= 2:
            entry_sym = symbols[1]
        else:
            entry_sym = symbols[0]
        if field_name is None and len(symbols) >= 2 and re.search(r"\bstruct\s+`", q):
            field_name = symbols[1]

    # Natural-language / unbackticked file path fallback
    if rel_path is None:
        m_path = _CODE_PATH_RE.search(q)
        if m_path:
            rel_path = m_path.group(1)

    # Natural-language / unbackticked entry symbol fallback
    if entry_sym is None:
        m_role = re.search(
            r"\b(?:macro|constant|symbol|function|struct|union|enum)\s+`?([A-Za-z_][A-Za-z0-9_]{2,63})`?\b",
            q,
            re.I,
        )
        if m_role:
            cand = m_role.group(1)
            if cand.lower() not in _NON_SYMBOL_WORDS and cand not in _C_STD_MACROS and cand != field_name:
                entry_sym = cand

    if entry_sym is None:
        # Remove matched file path before scanning for bare uppercase / snake_case identifiers
        q_clean = q.replace(rel_path, " ") if rel_path else q
        uppers = [
            m.group(1)
            for m in _UPPER_MACRO_RE.finditer(q_clean)
            if m.group(1) not in _C_STD_MACROS and m.group(1) != field_name
        ]
        if uppers:
            entry_sym = uppers[0]
        else:
            snakes = [
                m.group(1)
                for m in _SNAKE_IDENT_RE.finditer(q_clean)
                if m.group(1).lower() not in _NON_SYMBOL_WORDS and m.group(1) != field_name
            ]
            if snakes:
                entry_sym = snakes[0]

    return {
        "rel_path": rel_path,
        "entry_sym": entry_sym,
        "field_name": field_name,
    }


def score_definition_block(text: str, symbol: str, *, prefer_literal: bool = True) -> int:
    """Deterministically score how strongly `text` contains a verbatim definition of `symbol`."""
    if not text or not symbol:
        return 0
    esc = re.escape(symbol)
    lit = r"(?:0[xX][0-9a-fA-F]+|[0-9]+)"
    # Exact `#define SYM <literal>` or `const ... SYM = <literal>` or `SYM = <literal>`
    if re.search(rf"^[ \t]*#[ \t]*define[ \t]+{esc}[ \t]+\(?{lit}[uUlL]*\)?(?![A-Za-z0-9_])", text, re.M):
        return 100 if prefer_literal else 90
    if re.search(
        rf"^[ \t]*(?:static[ \t]+)?(?:const|constexpr)[ \t]+[^\n;]*\b{esc}[ \t]*=[ \t]*\(?{lit}[uUlL]*\)?(?![A-Za-z0-9_])",
        text,
        re.M,
    ):
        return 98 if prefer_literal else 88
    if re.search(
        rf"^[ \t]*{esc}[ \t]*=[ \t]*\(?{lit}[uUlL]*\)?[ \t]*[,;]?(?:[ \t]*(?://|/\*|#).*)?$",
        text,
        re.M,
    ):
        return 95 if prefer_literal else 85
    # Alias `#define SYM OTHER_SYM` or `SYM = OTHER_SYM`
    if re.search(rf"^[ \t]*#[ \t]*define[ \t]+{esc}[ \t]+\(?[A-Z][A-Z0-9_]{{2,63}}\)?(?![A-Za-z0-9_])", text, re.M):
        return 80
    if re.search(rf"^[ \t]*{esc}[ \t]*=[ \t]*[A-Z][A-Z0-9_]{{2,63}}(?![A-Za-z0-9_])", text, re.M):
        return 75
    # Function or struct definition header
    if re.search(rf"\b(?:struct|typedef\s+struct)\s+{esc}\b|\}}\s*{esc}\s*;", text):
        return 70
    if re.search(rf"\b{esc}\s*\([^;{{}}]{{0,200}}\)\s*\{{", text):
        return 68
    if re.search(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])", text):
        return 25
    return 0


def has_verbatim_literal_definition(blocks: list[dict[str, Any]], symbol: str) -> bool:
    """Return True if any active block defines `symbol` directly as a numeric/hex literal."""
    if not symbol:
        return False
    return any(score_definition_block(str(b.get("text", "")), symbol, prefer_literal=True) >= 95 for b in blocks)


def is_literal_grounded_in_blocks(literal: str, blocks: list[dict[str, Any]], *, focus_symbol: str | None = None) -> bool:
    """Deterministic verifier: confirms decoded literal is verbatim-defined for `focus_symbol` in active 4K blocks."""
    norm = normalize_literal_answer(literal)
    if not is_exact_literal(norm):
        return False
    tok_pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(norm)}(?:[uUlL]*)(?![A-Za-z0-9_])")
    esc_sym = re.escape(focus_symbol) if focus_symbol else ""
    sym_pat = re.compile(rf"(?<![A-Za-z0-9_]){esc_sym}(?![A-Za-z0-9_])") if focus_symbol else None
    for b in blocks:
        txt = str(b.get("text", ""))
        if not tok_pat.search(txt):
            continue
        if focus_symbol and sym_pat is not None:
            # Verify `norm` appears on an actual definition line of exact word-bounded `focus_symbol`
            # (rejects prefix-colliding siblings like `FOO_EXT 0x04` and comment lines `// FOO was 0x04`!).
            for ln in txt.splitlines():
                code_ln = _strip_line_comments(ln)
                if score_definition_block(code_ln, focus_symbol, prefer_literal=True) < 95:
                    continue
                m_s = sym_pat.search(code_ln)
                if m_s and tok_pat.search(code_ln[m_s.end() :]):
                    return True
        else:
            return True
    return False


def is_symbol_grounded_as_ref(symbol: str, blocks: list[dict[str, Any]]) -> bool:
    """Deterministic verifier: confirms a model-emitted next-hop symbol appears verbatim as a non-call ref in active blocks."""
    norm = normalize_literal_answer(symbol)
    if not is_code_identifier(norm):
        return False
    esc = re.escape(norm)
    pat_any = re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])")
    pat_noncall = re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])(?!\s*\()")
    found_any = False
    found_noncall = False
    for b in blocks:
        txt = str(b.get("text", ""))
        if pat_any.search(txt):
            found_any = True
            if pat_noncall.search(txt):
                found_noncall = True
                break
    return found_any and found_noncall


def window_block_around_symbol(
    block: dict[str, Any],
    symbol: str | None,
    count_tokens: Any,
    *,
    max_tokens: int = DEFAULT_SLIDING_WINDOW_FOCUS_TOKENS,
) -> dict[str, Any]:
    """Center a line-aligned `<= max_tokens` window around `symbol` when an AST block exceeds `max_tokens`.

    Prevents silent `[:511]` tail amputation on dense macro headers (e.g. 561-801 token AST chunks) and keeps
    the matched `#define` / declaration inside Gemma-4's 512-token causal sliding window without extracting values.
    """
    txt = str(block.get("text", ""))
    if not txt or not symbol or max_tokens <= 0:
        return block
    cur_toks = int(count_tokens(txt))
    if cur_toks <= max_tokens:
        return block

    lines = txt.splitlines(keepends=True)
    if len(lines) <= 2:
        return block

    esc = re.escape(symbol)
    sym_pat = re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])")
    # Prefer the highest-scoring verbatim definition line of `symbol`; fallback to first word-bounded mention.
    best_idx = -1
    best_sc = -1
    for i, ln in enumerate(lines):
        if not sym_pat.search(ln):
            continue
        sc = score_definition_block(ln, symbol, prefer_literal=True)
        if sc > best_sc:
            best_sc = sc
            best_idx = i
    if best_idx < 0:
        return block

    # Preserve chunk file header line (`/* === FILE: ... === */`) if present
    has_hdr = lines[0].lstrip().startswith("/* === FILE:")
    hdr_line = lines[0] if has_hdr else ""
    hdr_toks = int(count_tokens(hdr_line)) if has_hdr else 0
    budget = max(64, max_tokens - hdr_toks)
    start_floor = 1 if has_hdr else 0

    lo = max(start_floor, best_idx)
    hi = min(len(lines), best_idx + 1)
    used = int(count_tokens("".join(lines[lo:hi])))

    # Expand symmetrically line-by-line around the anchor line until `budget` is reached
    while lo > start_floor or hi < len(lines):
        grew = False
        if lo > start_floor:
            cand_lo = lo - 1
            cand_t = int(count_tokens("".join(lines[cand_lo:hi])))
            if cand_t <= budget:
                lo = cand_lo
                used = cand_t
                grew = True
        if hi < len(lines):
            cand_hi = hi + 1
            cand_t = int(count_tokens("".join(lines[lo:cand_hi])))
            if cand_t <= budget:
                hi = cand_hi
                used = cand_t
                grew = True
        if not grew:
            break

    win_txt = (hdr_line if (has_hdr and lo > 0) else "") + "".join(lines[lo:hi])
    out = dict(block)
    out["text"] = win_txt
    out["_windowed_for_symbol"] = symbol
    out["_orig_tokens"] = cur_toks
    out["_window_tokens"] = hdr_toks + used
    return out


def extract_referenced_symbol_from_blocks(
    blocks: list[dict[str, Any]],
    anchor_symbol: str | None,
    *,
    field_name: str | None = None,
    visited: set[str] | None = None,
) -> str | None:
    """Deterministic Hop-1/Hop-2 code inspector: find the next external constant symbol referenced by `anchor_symbol`.

    NEVER returns a literal value; ONLY returns a candidate code symbol name for the next hop's KV swap.
    Uses brace-balanced function/struct scoping so unrelated neighboring declarations never bleed across boundaries.
    """
    seen = set(visited or ())
    if anchor_symbol:
        seen.add(anchor_symbol)

    ordered = sorted(
        blocks,
        key=lambda b: score_definition_block(str(b.get("text", "")), anchor_symbol or "", prefer_literal=False),
        reverse=True,
    )

    for b in ordered:
        txt = str(b.get("text", ""))
        if anchor_symbol and anchor_symbol not in txt:
            continue

        # 1) Direct macro/const alias: `#define ANCHOR TARGET` or `ANCHOR = TARGET`
        if anchor_symbol:
            esc = re.escape(anchor_symbol)
            m_al = re.search(
                rf"^[ \t]*#[ \t]*define[ \t]+{esc}[ \t]+\(?([A-Z][A-Z0-9_]{{2,63}})\)?[ \t]*(?://.*|/\*.*\*/)?$",
                txt,
                re.M,
            )
            if m_al and m_al.group(1) not in seen and m_al.group(1) not in _C_STD_MACROS:
                return m_al.group(1)

            m_eq = re.search(
                rf"^[ \t]*(?:(?:static[ \t]+)?(?:const|constexpr)[ \t]+[^\n;]*\b)?{esc}[ \t]*=[ \t]*\(?([A-Z][A-Z0-9_]{{2,63}})\)?[ \t]*[,;]?(?:[ \t]*(?://|/\*|#).*)?$",
                txt,
                re.M,
            )
            if m_eq and m_eq.group(1) not in seen and m_eq.group(1) not in _C_STD_MACROS:
                return m_eq.group(1)

        # 2) Struct array field: `<type> <field_name>[TARGET_CONST];` scoped to `anchor_symbol`'s brace-balanced struct body!
        if field_name:
            esc_f = re.escape(field_name)
            struct_scope = _extract_struct_body(txt, anchor_symbol) if anchor_symbol else None
            search_text = struct_scope if struct_scope is not None else txt
            m_arr = re.search(rf"\b{esc_f}\s*\[\s*([A-Z][A-Z0-9_]{{2,63}})\s*\]", search_text)
            if m_arr and m_arr.group(1) not in seen and m_arr.group(1) not in _C_STD_MACROS:
                return m_arr.group(1)

        # 3) Brace-balanced function definition body ONLY (never bleeds past closing `}` into subsequent functions!)
        if anchor_symbol:
            esc = re.escape(anchor_symbol)
            m_fn = re.search(rf"\b{esc}\s*\([^){{}}]{{0,200}}\)\s*\{{", txt, re.S)
            if m_fn:
                body = _extract_brace_block(txt, m_fn.end() - 1)
                m_ret = re.search(r"\breturn\s+\(?([A-Z][A-Z0-9_]{2,63})\)?\s*;", body)
                if m_ret and m_ret.group(1) not in seen and m_ret.group(1) not in _C_STD_MACROS:
                    return m_ret.group(1)

                # 4) Uppercase macro constant referenced inside function body (prefer macros not defined in same block)
                cands = []
                for m_u in _UPPER_MACRO_RE.finditer(body):
                    sym = m_u.group(1)
                    if sym in seen or sym in _C_STD_MACROS:
                        continue
                    if score_definition_block(txt, sym, prefer_literal=True) >= 95:
                        continue
                    if sym not in cands:
                        cands.append(sym)
                if len(cands) == 1:
                    return cands[0]
                if cands:
                    cands.sort(key=lambda s: ("_" in s, len(s)), reverse=True)
                    return cands[0]

    return None


def mcnemar_exact_two_sided_p(n01: int, n10: int) -> float:
    """Exact two-sided McNemar test p-value using stdlib `math.comb` (zero SciPy/PyTorch)."""
    b = max(0, int(n01))
    c = max(0, int(n10))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


@dataclass
class DecodeStepResult:
    """Output returned by any 4K KV window decoder backend (Triton 3-bit or Raw BF16 control)."""

    text: str
    paged_3bit_tokens: int
    tail_sliding_tokens: int
    total_context_tokens: int
    triton_bucket: int
    io_ms: float = 0.0
    page_in_ms: float = 0.0
    decode_ms: float = 0.0
    peak_vram_gib: float = 0.0


@dataclass
class HopTrace:
    """Per-hop execution trace for deterministic auditing and latency accounting."""

    hop_idx: int
    action: str
    query_symbol: str | None
    selected_rel_paths: list[str]
    selected_bids: list[int]
    n_blocks: int
    active_kv_tokens: int
    paged_3bit_tokens: int
    tail_sliding_tokens: int
    triton_bucket: int
    raw_decode: str
    normalized_decode: str
    emitted_next_symbol: str | None
    route_ms: float
    io_ms: float
    page_in_ms: float
    decode_ms: float
    hop_total_ms: float


@dataclass
class MultiHopResult:
    """Full end-to-end result for one bounded 2-to-3 hop 4K active KV paging query."""

    pred: str
    hops_used: int
    max_active_kv_tokens: int
    triton_bucket: int
    final_focus_symbol: str | None
    final_blocks: list[dict[str, Any]]
    final_prompt: str
    route_ms: float
    io_ms: float
    page_in_ms: float
    decode_ms: float
    e2e_total_ms: float
    peak_vram_gib: float
    hops: list[HopTrace] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "pred": self.pred,
            "hops_used": self.hops_used,
            "max_active_kv_tokens": self.max_active_kv_tokens,
            "triton_bucket": self.triton_bucket,
            "final_focus_symbol": self.final_focus_symbol,
            "route_ms": round(self.route_ms, 2),
            "io_ms": round(self.io_ms, 2),
            "page_in_ms": round(self.page_in_ms, 2),
            "decode_ms": round(self.decode_ms, 2),
            "e2e_total_ms": round(self.e2e_total_ms, 2),
            "peak_vram_gib": round(self.peak_vram_gib, 4),
            "hops": [asdict(h) for h in self.hops],
        }


@runtime_checkable
class RetrieverBackend(Protocol):
    """Engine-agnostic retrieval & AST symbol-graph backend (Zero-PyTorch CPU)."""

    def locate(
        self,
        query: str,
        *,
        top_k: int = 16,
        expand_graph: bool = True,
        rerank: bool = False,
    ) -> list[dict[str, Any]]:
        ...

    def find_symbol(self, symbol: str, *, top_k: int = 6) -> list[dict[str, Any]]:
        ...

    def graph_neighbors(self, bids: list[int], *, max_neighbors: int = 3) -> list[dict[str, Any]]:
        ...


@runtime_checkable
class KVWindowDecoderBackend(Protocol):
    """4K active KV paging & decode backend (Fused Triton 4096-bucket OR Raw BF16 control)."""

    def count_tokens(self, text: str) -> int:
        ...

    def page_and_decode(
        self,
        blocks: list[dict[str, Any]],
        question_prompt: str,
        *,
        active_kv_budget: int = ACTIVE_KV_BUCKET_TOKENS,
        tail_sliding_window: bool = True,
        max_new_tokens: int = 24,
    ) -> DecodeStepResult:
        ...


class WorkspaceRetrieverAdapter:
    """Zero-PyTorch adapter wrapping a live `KVHawkWorkspace` for active multi-hop routing."""

    def __init__(self, workspace: Any) -> None:
        self.ws = workspace

    def locate(
        self,
        query: str,
        *,
        top_k: int = 16,
        expand_graph: bool = True,
        rerank: bool = False,
    ) -> list[dict[str, Any]]:
        res = self.ws.locate(query, top_k=top_k, expand_graph=expand_graph, rerank=rerank)
        return list(res.get("hits", []))

    def find_symbol(self, symbol: str, *, top_k: int = 6) -> list[dict[str, Any]]:
        res = self.ws.find_symbol(symbol, top_k=top_k)
        return list(res.get("hits", []))

    def graph_neighbors(self, bids: list[int], *, max_neighbors: int = 3) -> list[dict[str, Any]]:
        if not bids or max_neighbors <= 0:
            return []
        out: list[dict[str, Any]] = []
        seen: set[int] = set(int(b) for b in bids)
        for bid in bids[:2]:
            try:
                res = self.ws.graph_neighbors(int(bid), max_hops=1, top_k=max_neighbors)
            except TypeError:
                try:
                    res = self.ws.graph_neighbors(int(bid), top_k=max_neighbors)
                except Exception:
                    continue
            except Exception:
                continue
            hits = res.get("neighbors", res.get("hits", [])) if isinstance(res, dict) else []
            for h in hits:
                hbid = int(h.get("bid", -1))
                if hbid >= 0 and hbid not in seen and h.get("text"):
                    seen.add(hbid)
                    out.append(h)
                    if len(out) >= max_neighbors:
                        return out
        return out


class ActiveMultiHop4KController:
    """Bounded 2-to-3 hop active KV paging controller strictly capped at a 4096-token KV window per hop."""

    def __init__(
        self,
        retriever: RetrieverBackend,
        decoder: KVWindowDecoderBackend,
        *,
        max_hops: int = DEFAULT_MAX_HOPS,
        active_kv_budget: int = ACTIVE_KV_BUCKET_TOKENS,
        max_blocks_per_hop: int = DEFAULT_MAX_BLOCKS_PER_HOP,
        max_block_tokens: int = DEFAULT_MAX_BLOCK_TOKENS,
        header_reserve_tokens: int = DEFAULT_HEADER_RESERVE_TOKENS,
        prompt_reserve_tokens: int = DEFAULT_PROMPT_RESERVE_TOKENS,
        tail_sliding_window: bool = True,
        always_verify_hop2: bool = True,
        use_rerank_hop1: bool = False,
    ) -> None:
        if not (1 <= int(max_hops) <= 3):
            raise ValueError(f"max_hops must be in [1, 3], got {max_hops}")
        min_budget = int(header_reserve_tokens) + int(prompt_reserve_tokens) + 64
        if int(active_kv_budget) < min_budget or int(active_kv_budget) > ACTIVE_KV_BUCKET_TOKENS:
            raise ValueError(
                f"Phase 1 active_kv_budget must be in [{min_budget}, {ACTIVE_KV_BUCKET_TOKENS}], got {active_kv_budget}"
            )
        self.retriever = retriever
        self.decoder = decoder
        self.max_hops = int(max_hops)
        self.active_kv_budget = int(active_kv_budget)
        self.max_blocks_per_hop = max(1, int(max_blocks_per_hop))
        max_allowed_blk = max(64, self.active_kv_budget - int(header_reserve_tokens) - int(prompt_reserve_tokens))
        self.max_block_tokens = min(max_allowed_blk, max(64, int(max_block_tokens)))
        self.focus_window_tokens = min(DEFAULT_SLIDING_WINDOW_FOCUS_TOKENS, self.max_block_tokens)
        self.header_reserve_tokens = int(header_reserve_tokens)
        self.prompt_reserve_tokens = int(prompt_reserve_tokens)
        self.tail_sliding_window = bool(tail_sliding_window)
        self.always_verify_hop2 = bool(always_verify_hop2)
        self.use_rerank_hop1 = bool(use_rerank_hop1)

    def _pack_blocks_under_4k(
        self,
        candidates: list[dict[str, Any]],
        *,
        prompt_tokens: int,
        focus_symbol: str | None = None,
    ) -> list[dict[str, Any]]:
        """Deduplicate and pack ranked blocks (best-first) strictly within `<= active_kv_budget` active KV tokens."""
        budget = max(
            0,
            self.active_kv_budget - self.header_reserve_tokens - max(int(prompt_tokens), self.prompt_reserve_tokens),
        )
        if budget <= 0:
            return []
        selected: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int, str]] = set()
        used_tokens = 0

        for blk in candidates:
            txt = str(blk.get("text", ""))
            if not txt.strip():
                continue
            rp = str(blk.get("rel_path", ""))
            bid = int(blk.get("bid", -1))
            key = (rp, bid, txt[:96])
            if key in seen_keys:
                continue
            seen_keys.add(key)

            cand_blk = blk
            # Keep Rank #0 focused block centered around `focus_symbol` within Gemma-4's 512-token sliding window
            # so dense AST chunks (>511 tokens) never suffer silent tail amputation!
            if not selected and focus_symbol:
                win_cap = min(self.focus_window_tokens, budget)
                if win_cap >= 64:
                    cand_blk = window_block_around_symbol(
                        cand_blk, focus_symbol, self.decoder.count_tokens, max_tokens=win_cap
                    )
            cand_txt = str(cand_blk.get("text", ""))
            tok_n = min(self.max_block_tokens, max(1, int(self.decoder.count_tokens(cand_txt))))
            if used_tokens + tok_n > budget:
                if selected:
                    break
                # Single block still exceeds remaining budget: skip rather than violating the hard 4K cap
                continue
            b_copy = dict(cand_blk)
            b_copy["_packed_tokens"] = tok_n
            selected.append(b_copy)
            used_tokens += tok_n
            if len(selected) >= self.max_blocks_per_hop:
                break

        return selected

    def _dedup_merge(self, *groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        seen: set[tuple[str, int, str]] = set()
        for grp in groups:
            for b in grp:
                txt = str(b.get("text", ""))
                if not txt.strip():
                    continue
                k = (str(b.get("rel_path", "")), int(b.get("bid", -1)), txt[:96])
                if k not in seen:
                    seen.add(k)
                    merged.append(b)
        return merged

    def _route_hop1_coarse(
        self,
        question: str,
        entry_sym: str | None,
        entry_rel_path: str | None,
    ) -> list[dict[str, Any]]:
        """Hop 1 coarse route: fast Stage-A locate first, with exact symbol-graph fallback if needed."""
        def _path_match(h: dict[str, Any]) -> bool:
            rp = str(h.get("rel_path", ""))
            return bool(entry_rel_path and (rp == entry_rel_path or rp.endswith(entry_rel_path)))

        coarse_q = entry_sym if entry_sym else question
        loc_hits = self.retriever.locate(
            coarse_q,
            top_k=16,
            expand_graph=False,
            rerank=self.use_rerank_hop1,
        )
        has_entry_hit = any(
            (_path_match(h) or not entry_rel_path) and (not entry_sym or entry_sym in str(h.get("text", "")))
            for h in loc_hits
        )

        sym_hits: list[dict[str, Any]] = []
        if entry_sym and not has_entry_hit:
            sym_hits = self.retriever.find_symbol(entry_sym, top_k=6)

        merged = self._dedup_merge(sym_hits, loc_hits)

        def _hop1_rank(h: dict[str, Any]) -> tuple[int, int, float]:
            txt = str(h.get("text", ""))
            pm = 1 if _path_match(h) else 0
            sm = score_definition_block(txt, entry_sym or "", prefer_literal=True) if entry_sym else 0
            sc = float(h.get("score", 0.0) or 0.0)
            return (pm, sm, sc)

        merged.sort(key=_hop1_rank, reverse=True)
        return merged

    def _route_focused_definition(
        self,
        target_symbol: str,
        *,
        chain_anchor_blocks: list[dict[str, Any]],
        preferred_rel_path: str | None = None,
        reuse_candidates: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Hop 2/3 focused swap: verbatim `#define`/definition block + immediate AST callers/dependents + chain anchor."""
        reused = list(reuse_candidates or [])
        has_reused_def = any(
            score_definition_block(str(h.get("text", "")), target_symbol, prefer_literal=True) >= 75
            for h in reused
        )
        loc_hits: list[dict[str, Any]] = []
        sym_hits: list[dict[str, Any]] = []
        if not has_reused_def:
            loc_hits = self.retriever.locate(
                target_symbol,
                top_k=16,
                expand_graph=False,
                rerank=False,
            )
            has_def = any(
                score_definition_block(str(h.get("text", "")), target_symbol, prefer_literal=True) >= 75
                for h in loc_hits
            )
            if not has_def:
                sym_hits = self.retriever.find_symbol(target_symbol, top_k=8)

        merged = self._dedup_merge(reused, sym_hits, loc_hits)

        def _def_rank(h: dict[str, Any]) -> tuple[int, int, float]:
            txt = str(h.get("text", ""))
            rp = str(h.get("rel_path", ""))
            d_sc = score_definition_block(txt, target_symbol, prefer_literal=True)
            pm = 1 if (preferred_rel_path and (rp == preferred_rel_path or rp.endswith(preferred_rel_path))) else 0
            # Slightly prefer header files when scores tie
            hdr = 1 if rp.endswith((".h", ".hpp", ".cuh")) else 0
            return (d_sc, pm + hdr, float(h.get("score", 0.0) or 0.0))

        merged.sort(key=_def_rank, reverse=True)

        # Pull immediate AST callers/dependents of the top definition block(s)
        top_bids = [int(h["bid"]) for h in merged[:2] if int(h.get("bid", -1)) >= 0]
        ast_nbrs = self.retriever.graph_neighbors(top_bids, max_neighbors=2) if top_bids else []

        # Order best-first (remember decoder reverses to relevance-nearest so rank #0 lands in trailing sliding window!):
        #   Rank #0: verbatim `#define`/definition block
        #   Rank #1: Hop-1 chain anchor block (keeps full A -> B provenance visible!)
        #   Rank #2..#3: immediate AST callers/dependents + next focused match
        return self._dedup_merge(merged[:1], chain_anchor_blocks[:1], ast_nbrs, merged[1:3])

    def _build_hop1_prompt(self, question: str) -> str:
        return (
            f"\n--- END ARCHIVE ---\n"
            f"Question: {question} "
            f"If the exact numeric or hex literal value is directly defined in the archive above, "
            f"reply with ONLY that exact literal value. "
            f"Otherwise, if it references another macro or constant name whose literal definition is not shown, "
            f"reply with ONLY that referenced macro or constant name."
        )

    def _build_focused_prompt(
        self,
        original_question: str,
        focus_symbol: str,
        *,
        is_alias_hop: bool,
        is_final_hop: bool,
    ) -> str:
        if is_alias_hop:
            if is_final_hop:
                return (
                    f"\n--- END ARCHIVE ---\n"
                    f"Question: What exact literal value is defined for `{focus_symbol}`? "
                    f"Reply with ONLY the exact value."
                )
            return (
                f"\n--- END ARCHIVE ---\n"
                f"Question: What exact literal value is defined for `{focus_symbol}`? "
                f"If `{focus_symbol}` is defined as an alias to another macro name whose numeric value is not shown, "
                f"reply with ONLY that macro name; otherwise reply with ONLY the exact literal value."
            )
        return (
            f"\n--- END ARCHIVE ---\n"
            f"Question: {original_question} Reply with ONLY the exact value."
        )

    def run(
        self,
        question: str,
        *,
        hint_rel_path: str | None = None,
        hint_symbol: str | None = None,
    ) -> MultiHopResult:
        """Execute bounded 2-to-3 hop active 4K KV paging loop for `question`."""
        anchors = extract_query_anchors(question)
        entry_rel_path = hint_rel_path or anchors["rel_path"]
        entry_sym = hint_symbol or anchors["entry_sym"]
        field_name = anchors["field_name"]

        visited_symbols: set[str] = set()
        hops: list[HopTrace] = []
        tot_route_ms = 0.0
        tot_io_ms = 0.0
        tot_page_ms = 0.0
        tot_dec_ms = 0.0
        peak_vram = 0.0
        max_active_toks = 0

        # -------------------- HOP 1: COARSE ROUTE + INSPECT --------------------
        t_r1 = time.perf_counter()
        hop1_cands = self._route_hop1_coarse(question, entry_sym, entry_rel_path)
        hop1_route_ms = (time.perf_counter() - t_r1) * 1000.0

        hop1_prompt = self._build_hop1_prompt(question)
        hop1_prompt_toks = int(self.decoder.count_tokens(hop1_prompt))
        hop1_blocks = self._pack_blocks_under_4k(
            hop1_cands, prompt_tokens=hop1_prompt_toks, focus_symbol=entry_sym
        )
        chain_anchors = hop1_blocks[:1]

        dec1 = self.decoder.page_and_decode(
            hop1_blocks,
            hop1_prompt,
            active_kv_budget=self.active_kv_budget,
            tail_sliding_window=self.tail_sliding_window,
            max_new_tokens=24,
        )
        assert dec1.total_context_tokens <= self.active_kv_budget, (
            f"Hop 1 active KV exceeded 4K budget: {dec1.total_context_tokens} > {self.active_kv_budget}"
        )

        pred1 = normalize_literal_answer(dec1.text)
        tot_route_ms += hop1_route_ms
        tot_io_ms += dec1.io_ms
        tot_page_ms += dec1.page_in_ms
        tot_dec_ms += dec1.decode_ms
        peak_vram = max(peak_vram, dec1.peak_vram_gib)
        max_active_toks = max(max_active_toks, dec1.total_context_tokens)

        # Decide Hop 1 -> Hop 2 transition deterministically (zero self-grading!)
        next_sym: str | None = None
        is_alias_hop = False
        action1 = "final_answer"

        if self.max_hops >= 2:
            has_entry_lit_def = has_verbatim_literal_definition(hop1_blocks, entry_sym or "")
            if (
                (not has_entry_lit_def)
                and is_code_identifier(pred1)
                and pred1 != entry_sym
                and pred1 not in visited_symbols
                and is_symbol_grounded_as_ref(pred1, hop1_blocks)
            ):
                # Model directly emitted a verbatim-grounded next-hop symbol for a non-literal alias/fn/struct!
                next_sym = pred1
                is_alias_hop = True
                action1 = "refine_symbol"
            else:
                # Deterministic grounding check: is the queried symbol actually an alias/reference
                # whose literal definition is NOT in the Hop-1 active 4K window, OR did Hop 1 echo/hallucinate?
                literal_grounded = is_literal_grounded_in_blocks(
                    pred1, hop1_blocks, focus_symbol=(entry_sym if has_entry_lit_def else None)
                )
                ref_sym = extract_referenced_symbol_from_blocks(
                    hop1_blocks,
                    entry_sym,
                    field_name=field_name,
                    visited=visited_symbols,
                )

                if ref_sym and (not has_entry_lit_def):
                    # Entry block defines an alias / fn-return / struct-array referencing an external symbol!
                    next_sym = ref_sym
                    is_alias_hop = True
                    action1 = "refine_symbol"
                elif (not literal_grounded) and entry_sym:
                    # Hop 1 echoed or missed -> swap active 4K KV to focused verbatim definition + AST neighbors
                    next_sym = entry_sym
                    is_alias_hop = False
                    action1 = "focus_definition"
                elif self.always_verify_hop2 and entry_sym:
                    # Strict 2-hop focus-swap verification: swap active 4K KV to verbatim `#define` + AST callers/dependents
                    next_sym = entry_sym
                    is_alias_hop = False
                    action1 = "focus_definition"

            # Record `entry_sym` as visited whenever Hop 1 follows an alias edge so Hop 2 cannot cycle back to it!
            if is_alias_hop and entry_sym:
                visited_symbols.add(entry_sym)

        hops.append(
            HopTrace(
                hop_idx=1,
                action=action1,
                query_symbol=entry_sym,
                selected_rel_paths=[str(b.get("rel_path", "")) for b in hop1_blocks],
                selected_bids=[int(b.get("bid", -1)) for b in hop1_blocks],
                n_blocks=len(hop1_blocks),
                active_kv_tokens=dec1.total_context_tokens,
                paged_3bit_tokens=dec1.paged_3bit_tokens,
                tail_sliding_tokens=dec1.tail_sliding_tokens,
                triton_bucket=dec1.triton_bucket,
                raw_decode=dec1.text,
                normalized_decode=pred1,
                emitted_next_symbol=next_sym,
                route_ms=round(hop1_route_ms, 2),
                io_ms=round(dec1.io_ms, 2),
                page_in_ms=round(dec1.page_in_ms, 2),
                decode_ms=round(dec1.decode_ms, 2),
                hop_total_ms=round(hop1_route_ms + dec1.io_ms + dec1.page_in_ms + dec1.decode_ms, 2),
            )
        )

        final_pred = pred1
        final_focus = entry_sym
        final_blocks = hop1_blocks
        final_prompt = hop1_prompt

        # -------------------- HOPS 2..3: ACTIVE 4K KV SWAP LOOP --------------------
        hop_idx = 2
        while next_sym is not None and hop_idx <= self.max_hops:
            if next_sym in visited_symbols:
                break
            visited_symbols.add(next_sym)
            cur_sym = next_sym
            next_sym = None

            t_rn = time.perf_counter()
            focused_cands = self._route_focused_definition(
                cur_sym,
                chain_anchor_blocks=chain_anchors,
                preferred_rel_path=(entry_rel_path if not is_alias_hop else None),
                reuse_candidates=(hop1_cands if (not is_alias_hop and cur_sym == entry_sym) else None),
            )
            hop_route_ms = (time.perf_counter() - t_rn) * 1000.0

            is_last_allowed = hop_idx >= self.max_hops
            # Compute worst-case prompt tokens BEFORE packing so long questions never overflow `active_kv_budget`!
            prompt_final_cand = self._build_focused_prompt(
                question, cur_sym, is_alias_hop=is_alias_hop, is_final_hop=True
            )
            prompt_mid_cand = self._build_focused_prompt(
                question, cur_sym, is_alias_hop=is_alias_hop, is_final_hop=False
            )
            hop_prompt_budget_toks = max(
                int(self.decoder.count_tokens(prompt_final_cand)),
                int(self.decoder.count_tokens(prompt_mid_cand)),
            )
            hop_blocks = self._pack_blocks_under_4k(
                focused_cands, prompt_tokens=hop_prompt_budget_toks, focus_symbol=cur_sym
            )
            has_cur_lit_def = has_verbatim_literal_definition(hop_blocks, cur_sym)
            hop_prompt = prompt_final_cand if (is_last_allowed or has_cur_lit_def) else prompt_mid_cand

            dec_n = self.decoder.page_and_decode(
                hop_blocks,
                hop_prompt,
                active_kv_budget=self.active_kv_budget,
                tail_sliding_window=self.tail_sliding_window,
                max_new_tokens=16,
            )
            assert dec_n.total_context_tokens <= self.active_kv_budget, (
                f"Hop {hop_idx} active KV exceeded 4K budget: {dec_n.total_context_tokens} > {self.active_kv_budget}"
            )

            pred_n = normalize_literal_answer(dec_n.text)
            tot_route_ms += hop_route_ms
            tot_io_ms += dec_n.io_ms
            tot_page_ms += dec_n.page_in_ms
            tot_dec_ms += dec_n.decode_ms
            peak_vram = max(peak_vram, dec_n.peak_vram_gib)
            max_active_toks = max(max_active_toks, dec_n.total_context_tokens)

            action_n = "final_answer"
            if (not is_last_allowed) and (not has_cur_lit_def):
                if (
                    is_code_identifier(pred_n)
                    and pred_n not in visited_symbols
                    and is_symbol_grounded_as_ref(pred_n, hop_blocks)
                ):
                    # Transitive 3-hop chain (e.g. SCRAM_MAX_KEY_LEN -> SCRAM_SHA_256_KEY_LEN -> PG_SHA256_DIGEST_LENGTH)
                    next_sym = pred_n
                    is_alias_hop = True
                    action_n = "refine_symbol"
                else:
                    ref_next = extract_referenced_symbol_from_blocks(
                        hop_blocks,
                        cur_sym,
                        visited=visited_symbols,
                    )
                    if ref_next and ref_next not in visited_symbols:
                        next_sym = ref_next
                        is_alias_hop = True
                        action_n = "refine_symbol"

            hops.append(
                HopTrace(
                    hop_idx=hop_idx,
                    action=action_n,
                    query_symbol=cur_sym,
                    selected_rel_paths=[str(b.get("rel_path", "")) for b in hop_blocks],
                    selected_bids=[int(b.get("bid", -1)) for b in hop_blocks],
                    n_blocks=len(hop_blocks),
                    active_kv_tokens=dec_n.total_context_tokens,
                    paged_3bit_tokens=dec_n.paged_3bit_tokens,
                    tail_sliding_tokens=dec_n.tail_sliding_tokens,
                    triton_bucket=dec_n.triton_bucket,
                    raw_decode=dec_n.text,
                    normalized_decode=pred_n,
                    emitted_next_symbol=next_sym,
                    route_ms=round(hop_route_ms, 2),
                    io_ms=round(dec_n.io_ms, 2),
                    page_in_ms=round(dec_n.page_in_ms, 2),
                    decode_ms=round(dec_n.decode_ms, 2),
                    hop_total_ms=round(hop_route_ms + dec_n.io_ms + dec_n.page_in_ms + dec_n.decode_ms, 2),
                )
            )

            final_pred = pred_n
            final_focus = cur_sym
            final_blocks = hop_blocks
            final_prompt = hop_prompt
            if hop_blocks:
                chain_anchors = hop_blocks[:1]
            hop_idx += 1

        return MultiHopResult(
            pred=final_pred,
            hops_used=len(hops),
            max_active_kv_tokens=max_active_toks,
            triton_bucket=select_fixed_bucket_4k(max_active_toks, self.active_kv_budget),
            final_focus_symbol=final_focus,
            final_blocks=final_blocks,
            final_prompt=final_prompt,
            route_ms=tot_route_ms,
            io_ms=tot_io_ms,
            page_in_ms=tot_page_ms,
            decode_ms=tot_dec_ms,
            e2e_total_ms=tot_route_ms + tot_io_ms + tot_page_ms + tot_dec_ms,
            peak_vram_gib=peak_vram,
            hops=hops,
        )
