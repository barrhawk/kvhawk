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
    ".ml", ".sql", ".vue", ".svelte",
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
})
_CODE_IDENT_HINT_RE = re.compile(
    r"(?:_|::|->|\(\)|[a-z][A-Z]|[A-Z]{2,}[a-z]|"
    r"[A-Za-z0-9_-]+\.(?:py|pyi|c|cc|cpp|h|hpp|rs|go|ts|tsx|js|jsx|java|sh)$)"
)
_CODE_BODY_HINT_RE = re.compile(
    r"(?:^\s*(?:def|async\s+def|class|func|fn|struct|impl|import|from|#include)\b|->|::)",
    re.MULTILINE,
)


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


def route_retrieval_experts(
    query: str,
    *,
    has_dense: bool = True,
    has_ast: bool = True,
    dense_domain: str | None = None,
    wants_docs: bool | None = None,
) -> dict[str, Any]:
    """Compute MoE-Lite expert weights and domain multipliers for code vs docs retrieval.

    Gracefully falls back to lexical + AST routing when ONNX dense models are unavailable.
    """
    domain = "docs" if wants_docs is True else classify_retrieval_domain(query)
    if domain == "docs":
        w_lex = 1.25
        w_den = 0.85 if has_dense else 0.0
        w_ast = 0.35 if has_ast else 0.0
        domain_multipliers = {"code": 0.70, "docs": 1.35}
        dense_expert = "prose" if has_dense else "none"
    else:
        w_lex = 0.65 if has_dense else 1.0
        w_den = (1.45 if dense_domain == "code" else 1.35) if has_dense else 0.0
        w_ast = 1.25 if has_ast else 0.0
        domain_multipliers = {"code": 1.15, "docs": 0.75}
        dense_expert = "code" if (has_dense and dense_domain == "code") else ("hybrid_dense" if has_dense else "none")

    fallback_mode = "hybrid_moe_rrf" if has_dense else ("lexical+ast" if has_ast else "lexical")
    return {
        "domain": domain,
        "weights": {"lexical": w_lex, "dense": w_den, "ast": w_ast},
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
