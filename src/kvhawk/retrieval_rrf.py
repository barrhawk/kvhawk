"""Domain-aware Reciprocal Rank Fusion (RRF) helper for code + docs federated retrieval (zero PyTorch)."""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence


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
