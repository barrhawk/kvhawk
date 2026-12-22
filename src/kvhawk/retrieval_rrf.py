"""Domain-aware Reciprocal Rank Fusion (RRF) helper for code + docs federated retrieval (zero PyTorch)."""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Mapping, Sequence

_DOCS_EXTS: tuple[str, ...] = (
    ".md", ".mdx", ".markdown", ".rst", ".txt", ".adoc", ".org", ".tex", ".man",
    ".csv", ".tsv", ".log",
)
_CODE_EXTS: tuple[str, ...] = (
    ".py", ".pyi", ".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hpp", ".hh", ".hxx",
    ".go", ".rs", ".ts", ".tsx", ".js", ".jsx", ".java", ".rb", ".php", ".cs",
    ".swift", ".kt", ".kts", ".scala", ".sh", ".bash", ".zsh", ".lua", ".pl",
    ".r", ".m", ".mm", ".zig", ".nim", ".ex", ".exs", ".erl", ".clj", ".hs",
    ".ml", ".sql", ".vue", ".svelte", ".lean",
)
_DOC_DIRS: frozenset[str] = frozenset({
    "docs", "doc", "documentation", "tutorials", "tutorial", "examples", "example", "man", "abi",
})
_DOC_BASENAMES: frozenset[str] = frozenset({
    "readme", "changes", "changelog", "license", "licence", "copying", "notice",
    "authors", "maintainers", "credits", "news", "todo", "history", "contributing",
    "code_of_conduct", "security",
})
_DOC_QUERY_KEYWORDS: frozenset[str] = frozenset({
    "readme", "doc", "docs", "documentation", "changelog", "install", "installation",
    "license", "guide", "tutorial", "markdown", "overview", "faq", "quickstart",
    "usage", "howto", "manual", "adr", "runbook", "incident", "postmortem",
    "onboarding", "checklist",
})
_CODE_QUERY_KEYWORDS: frozenset[str] = frozenset({
    "def", "class", "function", "method", "struct", "enum", "impl", "interface",
    "symbol", "caller", "callee", "ast", "signature", "module", "import",
    "theorem", "lemma", "inductive", "abbrev", "namespace",
})
_LEAN_UNICODE_CHARS: frozenset[str] = frozenset("∀∃⊢∑∏∈∉≤≥ℕℝℤℚ≃∘⟨⟩↔✝⦃⦄")
_LEAN_TACTIC_HINT_RE = re.compile(r"(?:⊢|✝|→\+\*|≃\+\*|\bmathlib\b|\.lean\b)", re.IGNORECASE)
_LEAN_DECL_QUERY_RE = re.compile(
    r"\b(?:theorem|lemma|inductive|abbrev|namespace|instance|structure|axiom|opaque)\b",
    re.IGNORECASE,
)
_NON_LEAN_EXT_RE = re.compile(
    r"\b[A-Za-z0-9_-]+\.(?:py|pyi|c|cc|cpp|cxx|cu|h|hpp|hh|hxx|go|rs|ts|tsx|js|jsx|java|rb|php|cs|swift|kt|scala|sh|md|mdx|rst|txt)\b",
    re.IGNORECASE,
)
_CODE_IDENT_HINT_RE = re.compile(
    r"(?:_|::|->|\(\)|[a-z][A-Z]|[A-Z]{2,}[a-z]|"
    r"[A-Za-z0-9_-]+\.(?:py|pyi|c|cc|cpp|h|hpp|rs|go|ts|tsx|js|jsx|java|sh|lean)$)"
)
_CODE_BODY_HINT_RE = re.compile(
    r"(?:^\s*(?:def|async\s+def|class|func|fn|struct|impl|import|from|#include|theorem|lemma|inductive|namespace)\b|->|::|:=)",
    re.MULTILINE,
)

# Lane-1 fast-path regexes: stacktraces (`file.py:123`, `File "path", line 42`), error codes, CamelCase / snake_case
_STACKTRACE_COLON_RE = re.compile(
    r"([A-Za-z0-9_./\\-]+\.(?:py|pyi|c|cc|cpp|cxx|cu|h|hpp|hh|hxx|go|rs|ts|tsx|js|jsx|java|rb|sh|md)):(\d{1,7})(?::(\d{1,5}))?"
)
_STACKTRACE_PY_FILE_RE = re.compile(
    r'File\s+"([^"]+)"\s*,\s*line\s+(\d{1,7})',
    re.IGNORECASE,
)
_ERROR_CODE_RE = re.compile(
    r"\b(?:E\d{3,5}|ERR_[A-Z0-9_]{2,}|[A-Z][A-Z0-9_]{2,}_(?:ERR|ERROR|FAILED|TIMEOUT)|"
    r"(?:Value|Type|Key|Index|Attribute|Runtime|Import|FileNotFound|Permission|Timeout|Connection|OS|HTTP|Syntax)Error|"
    r"HTTP\s*[45]\d\d|0x[0-9a-fA-F]{4,16})\b"
)
_CAMEL_IDENT_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+){2,}[A-Za-z0-9]*\b")
_SNAKE_IDENT_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_QUALIFIED_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+\b")


def parse_query_fastpath_signals(query: str) -> dict[str, Any]:
    """Extract Lane-1 fast-path signals (<1ms): stacktrace file:line, exact identifiers, and error codes."""
    q = str(query or "").strip()
    if not q:
        return {
            "stacktrace_refs": [],
            "exact_identifiers": [],
            "error_codes": [],
            "has_exact_signal": False,
        }

    stack_refs: list[dict[str, Any]] = []
    seen_refs: set[tuple[str, int]] = set()
    for m in _STACKTRACE_PY_FILE_RE.finditer(q):
        p = m.group(1).replace("\\", "/").lstrip("./")
        lno = int(m.group(2))
        if (p, lno) not in seen_refs:
            seen_refs.add((p, lno))
            stack_refs.append({"path": p, "line": lno})
    for m in _STACKTRACE_COLON_RE.finditer(q):
        p = m.group(1).replace("\\", "/").lstrip("./")
        lno = int(m.group(2))
        if (p, lno) not in seen_refs:
            seen_refs.add((p, lno))
            stack_refs.append({"path": p, "line": lno})

    error_codes: list[str] = []
    seen_err: set[str] = set()
    for m in _ERROR_CODE_RE.finditer(q):
        code = m.group(0).strip()
        if code and code not in seen_err:
            seen_err.add(code)
            error_codes.append(code)

    exact_idents: list[str] = []
    seen_id: set[str] = set()
    for pat in (_QUALIFIED_IDENT_RE, _CAMEL_IDENT_RE, _SNAKE_IDENT_RE):
        for m in pat.finditer(q):
            tok = m.group(0).strip()
            if tok and tok not in seen_id and tok not in seen_err:
                seen_id.add(tok)
                exact_idents.append(tok)

    has_exact = bool(stack_refs or exact_idents or error_codes)
    return {
        "stacktrace_refs": stack_refs,
        "exact_identifiers": exact_idents,
        "error_codes": error_codes,
        "has_exact_signal": has_exact,
    }


def classify_retrieval_domain(
    query: str = "",
    *,
    rel_path: str | None = None,
    text: str | None = None,
    ast_symbol: str | None = None,
) -> str:
    """Classify a query or chunk as `'code'` or `'docs'` for MoE-Lite retrieval routing."""
    if rel_path is not None:
        norm = str(rel_path or "").replace("\\", "/").lstrip("./").strip().lower()
        if norm:
            if norm.endswith(_DOCS_EXTS):
                return "docs"
            parts = [seg for seg in norm.split("/") if seg]
            if parts:
                base = parts[-1]
                stem = base.split(".", 1)[0]
                if base in _DOC_BASENAMES or stem in _DOC_BASENAMES:
                    return "docs"
                if any(seg in _DOC_DIRS for seg in parts[:-1]):
                    return "docs"
            if norm.endswith(_CODE_EXTS):
                return "code"
    if ast_symbol and str(ast_symbol).strip():
        return "code"
    if rel_path is None and not str(query or "").strip() and text is not None:
        return "code" if _CODE_BODY_HINT_RE.search(text) else "docs"

    q = str(query or "").strip()
    if q:
        words = re.findall(r"[A-Za-z0-9_.:/-]+", q)
        low_words = {w.lower() for w in words}
        has_doc_kw = bool(low_words & _DOC_QUERY_KEYWORDS) or any(
            w.lower().endswith((".md", ".rst", ".txt")) for w in words
        )
        has_code_ident = any(_CODE_IDENT_HINT_RE.search(w) for w in words)
        has_code_kw = bool(low_words & _CODE_QUERY_KEYWORDS)
        if has_doc_kw and not has_code_ident and not has_code_kw:
            return "docs"
        if has_code_ident or has_code_kw:
            return "code"

    if text is not None:
        return "code" if _CODE_BODY_HINT_RE.search(text) else "docs"
    return "code"


def is_lean4_tactic_state(query: str) -> bool:
    """Return True when `query` looks like a Lean 4 goal / tactic state rather than a single symbol name."""
    q = str(query or "")
    if "⊢" in q or "✝" in q:
        return True
    if "\n" in q and any(ch in _LEAN_UNICODE_CHARS for ch in q) and re.search(r":\s", q):
        return True
    return False


def has_lean4_signals(query: str) -> bool:
    """Return True when `query` contains Lean 4 Unicode math, `.lean` path, or declaration signals."""
    q = str(query or "")
    if not q.strip():
        return False
    if any(ch in _LEAN_UNICODE_CHARS for ch in q):
        return True
    if _LEAN_TACTIC_HINT_RE.search(q):
        return True
    if _LEAN_DECL_QUERY_RE.search(q):
        return True
    return False


def route_retrieval_experts(
    query: str,
    *,
    has_dense: bool = True,
    has_ast: bool = True,
    dense_domain: str | None = None,
    wants_docs: bool | None = None,
    has_lean_corpus: bool = False,
) -> dict[str, Any]:
    """Compute 3-lane MoE-Lite expert weights for exact/stacktrace, code/Lean4 semantic/AST, and docs retrieval.

    Lane 1 (`exact`): Stacktrace `file:line`, CamelCase/snake_case exact identifiers, error codes.
    Lane 2 (`code_semantic` / `lean4`): Lexical + Dense + AST retrieval.
    Lane 3 (`docs`): Documentation / natural-language intent routing.

    Gracefully falls back to lexical + AST routing when ONNX dense models are unavailable.
    """
    fastpath = parse_query_fastpath_signals(query)
    exact_active = bool(fastpath["has_exact_signal"])
    domain = "docs" if wants_docs is True else classify_retrieval_domain(query)
    lean_sig = has_lean4_signals(query)
    tactic_state = is_lean4_tactic_state(query)
    explicit_other_ext = bool(_NON_LEAN_EXT_RE.search(query))
    is_lean4_route = (
        not explicit_other_ext
        and not (wants_docs is True and not lean_sig)
        and (
            dense_domain == "lean4"
            or lean_sig
            or (has_lean_corpus and domain != "docs" and not fastpath["stacktrace_refs"])
        )
    )
    rrf_k = 60.0

    if domain == "docs" and not lean_sig and not fastpath["stacktrace_refs"] and not fastpath["error_codes"]:
        w_exact = 0.45 if exact_active else 0.0
        w_lex = 1.25
        w_den = 0.85 if has_dense else 0.0
        w_ast = 0.35 if has_ast else 0.0
        domain_multipliers = {"code": 0.70, "docs": 1.35}
        dense_expert = "prose" if has_dense else "none"
        primary_lane = "lane3_docs"
    elif is_lean4_route:
        domain = "lean4"
        q_words = re.findall(r"[A-Za-z0-9_.:/-]+", str(query or ""))
        is_exact_lean_lookup = bool(
            fastpath["stacktrace_refs"]
            or fastpath["error_codes"]
            or (fastpath["exact_identifiers"] and not tactic_state and len(q_words) <= 3)
        )
        if is_exact_lean_lookup:
            w_exact = 1.65 if fastpath["stacktrace_refs"] else 1.40
            primary_lane = "lane1_exact"
        else:
            w_exact = 0.0
            primary_lane = "lane2_lean4"
        w_lex = 1.40 if has_dense else 1.25
        w_den = (1.00 if dense_domain == "lean4" else 0.90) if has_dense else 0.0
        w_ast = 1.25 if has_ast else 0.0
        rrf_k = 10.0
        domain_multipliers = {"lean4": 1.20, "code": 1.15, "docs": 0.75}
        dense_expert = "lean4" if (has_dense and dense_domain == "lean4") else ("hybrid_dense" if has_dense else "none")
    else:
        if fastpath["stacktrace_refs"] or fastpath["error_codes"] or fastpath["exact_identifiers"]:
            w_exact = 1.65 if fastpath["stacktrace_refs"] else 1.40
            primary_lane = "lane1_exact"
        else:
            w_exact = 0.0
            primary_lane = "lane2_code"
        w_lex = 0.65 if has_dense else 1.0
        w_den = (1.45 if dense_domain == "code" else 1.35) if has_dense else 0.0
        w_ast = 1.25 if has_ast else 0.0
        domain_multipliers = {"code": 1.15, "docs": 0.75}
        dense_expert = "code" if (has_dense and dense_domain == "code") else ("hybrid_dense" if has_dense else "none")
        if fastpath["stacktrace_refs"]:
            domain = "code"

    fallback_mode = "hybrid_moe_rrf" if has_dense else ("lexical+ast" if has_ast else "lexical")
    return {
        "domain": domain,
        "primary_lane": primary_lane,
        "exact_lane_active": exact_active,
        "is_lean4_tactic_state": tactic_state,
        "fastpath_signals": fastpath,
        "lanes": {
            "lane1_exact": w_exact,
            "lane2_code": round(w_lex + w_den + w_ast, 4),
            "lane3_docs": float(domain_multipliers["docs"]) if domain == "docs" else 0.0,
        },
        "weights": {"exact": w_exact, "lexical": w_lex, "dense": w_den, "ast": w_ast},
        "rrf_k": rrf_k,
        "domain_multipliers": domain_multipliers,
        "ast_boost": w_ast,
        "dense_expert": dense_expert,
        "fallback_mode": fallback_mode,
    }


def _extract_entry(item: Any) -> tuple[float, Any]:
    if isinstance(item, dict):
        item_id = item.get("block_id", item.get("id", item.get("doc_id")))
        try:
            raw_score = float(item.get("score", 0.0) or 0.0)
        except (TypeError, ValueError):
            raw_score = 0.0
        return raw_score, item_id
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], (int, float)) and not isinstance(item[0], bool):
        return float(item[0]), item[1]
    return 0.0, item


def rrf_fuse_ranked_lists(
    ranked_lists: Sequence[Sequence[Any]] | Mapping[str, Sequence[Any]],
    *,
    weights: Mapping[str, float] | Sequence[float] | None = None,
    k: float = 60.0,
    domain_by_id: Mapping[Any, str] | Callable[[Any], str] | None = None,
    domain_multipliers: Mapping[str, float] | None = None,
    tombstones: set[Any] | frozenset[Any] | None = None,
    score_tiebreak_weight: float = 0.0,
    top_k: int | None = None,
) -> list[tuple[float, Any]]:
    """Fuse multiple ranked candidate lists via domain-aware Reciprocal Rank Fusion (RRF).

    Each ranked list may contain `(score, item_id)` tuples, `{"id"/"block_id", "score"}` dicts,
    or bare item IDs. When `domain_by_id` and `domain_multipliers` are provided (e.g. `"code"` vs
    `"docs"`), fused scores are scaled by the item's domain multiplier before final sorting.
    """
    rrf_k = max(1e-6, float(k))
    tb_w = float(score_tiebreak_weight)

    if isinstance(ranked_lists, Mapping):
        named_lists = [(str(name), seq) for name, seq in ranked_lists.items()]
    else:
        named_lists = [(str(idx), seq) for idx, seq in enumerate(ranked_lists)]

    fused: dict[Any, float] = {}
    for idx, (list_name, entries) in enumerate(named_lists):
        if isinstance(weights, Mapping):
            w = float(weights.get(list_name, 1.0))
        elif isinstance(weights, Sequence) and not isinstance(weights, (str, bytes)):
            w = float(weights[idx]) if idx < len(weights) else 1.0
        else:
            w = 1.0
        if w <= 0.0:
            continue

        seen_in_list: set[Any] = set()
        rank = 0
        for entry in entries:
            raw_score, item_id = _extract_entry(entry)
            if item_id is None or (tombstones and item_id in tombstones) or item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            contrib = w / (rrf_k + float(rank))
            if tb_w != 0.0 and math.isfinite(raw_score):
                contrib += tb_w * raw_score
            fused[item_id] = fused.get(item_id, 0.0) + contrib
            rank += 1

    if domain_by_id is not None and domain_multipliers:
        for item_id in list(fused.keys()):
            dom = domain_by_id(item_id) if callable(domain_by_id) else domain_by_id.get(item_id)
            if dom and dom in domain_multipliers:
                fused[item_id] *= float(domain_multipliers[dom])

    if not fused:
        return []

    def _sort_key(pair: tuple[float, Any]) -> tuple[float, Any]:
        return (-pair[0], pair[1])

    try:
        out = sorted(((sc, item_id) for item_id, sc in fused.items()), key=_sort_key)
    except TypeError:
        out = sorted(((sc, item_id) for item_id, sc in fused.items()), key=lambda p: (-p[0], str(p[1])))

    if top_k is not None:
        return out[: max(0, int(top_k))]
    return out
