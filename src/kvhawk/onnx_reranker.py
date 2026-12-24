"""Zero-PyTorch ONNX Cross-Encoder Reranker runtime and candidate formatting helpers."""
from __future__ import annotations

import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from .ast_chunker import format_ast_breadcrumb
from .colbert_reranker import (
    DEFAULT_COLBERT_MODEL_ID,
    ColBertCodeReranker,
    is_colbert_model_path,
)
from .lean_colbert_reranker import (
    DEFAULT_LEAN_COLBERT_MODEL_ID,
    ColBertLeanReranker,
    is_lean_colbert_model_path,
)
from .onnx_embedder import (
    _load_hf_tokenizer,
    _recommended_cpu_threads,
    _safe_cache_dir,
    _select_onnx_candidates,
    detect_intel_hardware,
)
from .symbol_graph import extract_signature_stub

DEFAULT_ONNX_RERANKER_PRESET = "minilm"
DEFAULT_ONNX_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_ONNX_RERANKER_MAX_TOKENS = 256

_COLBERT_LITE_V4_META: dict[str, object] = {
    "repo_id": DEFAULT_COLBERT_MODEL_ID,
    "onnx_mirror": DEFAULT_COLBERT_MODEL_ID,
    "onnx_file": "onnx/model_fp16.onnx",
    "kind": "colbert_4view",
    "max_tokens": 128,
    "max_query_tokens": 32,
    "max_chunk_tokens": 128,
    "num_views": 4,
    "subvec_dim": 128,
    "matryoshka_dims": (64, 128),
    "params": "23M",
    "quant_dtype": "fp16",
    "domain": "code",
    "description": "4-view late-interaction ColBERT-Lite code reranker (1 KB/chunk pre-encoded)",
}

_COLBERT_LEAN_V2_META: dict[str, object] = {
    "repo_id": DEFAULT_LEAN_COLBERT_MODEL_ID,
    "onnx_mirror": DEFAULT_LEAN_COLBERT_MODEL_ID,
    "onnx_file": "onnx/model_colbert_v2_fp16.onnx",
    "kind": "colbert_lean_tok",
    "max_tokens": 512,
    "token_dim": 128,
    "scoring": "normalized_weighted_maxsim",
    "weight_activation": "sigmoid",
    "params": "32M",
    "quant_dtype": "fp16",
    "index_quant": "sq8",
    "domain": "lean4",
    "input_format": "goal_first",
    "description": "512-token normalized weighted MaxSim ColBERT v2 reranker for Lean 4 / Mathlib4",
}

ONNX_RERANKER_PRESETS: dict[str, tuple[str, int]] = {
    "minilm": ("cross-encoder/ms-marco-MiniLM-L-6-v2", 256),
    "bge-base": ("BAAI/bge-reranker-base", 512),
    "hawk-code": (DEFAULT_COLBERT_MODEL_ID, 128),
    "hawk-colbert-code": (DEFAULT_COLBERT_MODEL_ID, 128),
    "colbert-lite": (DEFAULT_COLBERT_MODEL_ID, 128),
    "hawk-colbert-lean": (DEFAULT_LEAN_COLBERT_MODEL_ID, 512),
    "lean-colbert": (DEFAULT_LEAN_COLBERT_MODEL_ID, 512),
    "lean-colbert-v2": (DEFAULT_LEAN_COLBERT_MODEL_ID, 512),
    "hawk-lean-colbert": (DEFAULT_LEAN_COLBERT_MODEL_ID, 512),
}

ONNX_RERANKER_METADATA: dict[str, dict[str, object]] = {
    "minilm": {
        "repo_id": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "onnx_mirror": "Xenova/ms-marco-MiniLM-L-6-v2",
        "kind": "cross_encoder",
        "max_tokens": 256,
        "params": "22M",
        "quant_dtype": "int8",
        "domain": "general",
        "description": "22M fast CPU cross-encoder baseline",
    },
    "bge-base": {
        "repo_id": "BAAI/bge-reranker-base",
        "onnx_mirror": "Xenova/bge-reranker-base",
        "kind": "cross_encoder",
        "max_tokens": 512,
        "params": "278M",
        "quant_dtype": "int8",
        "domain": "general",
        "description": "Higher-accuracy cross-encoder baseline",
    },
    "hawk-code": dict(_COLBERT_LITE_V4_META),
    "hawk-colbert-code": dict(_COLBERT_LITE_V4_META),
    "colbert-lite": dict(_COLBERT_LITE_V4_META),
    "hawk-colbert-lean": dict(_COLBERT_LEAN_V2_META),
    "lean-colbert": dict(_COLBERT_LEAN_V2_META),
    "lean-colbert-v2": dict(_COLBERT_LEAN_V2_META),
    "hawk-lean-colbert": dict(_COLBERT_LEAN_V2_META),
}

_PRESET_ALIASES: dict[str, str] = {
    "ms-marco-minilm": "minilm",
    "ms-marco-minilm-l-6-v2": "minilm",
    "cross-encoder/ms-marco-minilm-l-6-v2": "minilm",
    "xenova/ms-marco-minilm-l-6-v2": "minilm",
    "bge-reranker-base": "bge-base",
    "baai/bge-reranker-base": "bge-base",
    "xenova/bge-reranker-base": "bge-base",
    "hawk-colbert-code-lite-v4": "hawk-colbert-code",
    "hawktalktech/hawk-colbert-code-lite-v4": "hawk-colbert-code",
    "hawk-colbert": "hawk-colbert-code",
    "colbert-code": "hawk-colbert-code",
    "hawk-rerank-code-v1": "hawk-code",
    "hawk-colbert-lean4-32m-v2": "hawk-colbert-lean",
    "hawktalktech/hawk-colbert-lean4-32m-v2": "hawk-colbert-lean",
    "hawk-colbert-lean4": "hawk-colbert-lean",
    "lean4-colbert": "hawk-colbert-lean",
    "lean4-colbert-v2": "hawk-colbert-lean",
}

_COLBERT_PRESETS = frozenset({"hawk-code", "hawk-colbert-code", "colbert-lite"})
_LEAN_COLBERT_PRESETS = frozenset({"hawk-colbert-lean", "lean-colbert", "lean-colbert-v2", "hawk-lean-colbert"})

_MIRROR_BY_REPO: dict[str, str] = {
    str(meta["repo_id"]).lower(): str(meta["onnx_mirror"])
    for meta in ONNX_RERANKER_METADATA.values()
    if meta.get("repo_id") and meta.get("onnx_mirror") and meta["repo_id"] != meta["onnx_mirror"]
}


@runtime_checkable
class RerankerProtocol(Protocol):
    """Lightweight protocol for custom or mock cross-encoder rerankers."""

    def _read_platt_metadata(self, sess: Any) -> None:
        """Read optional Platt scaling (platt_T, platt_b) from ONNX custom_metadata_map."""
        self.platt_T = 1.0
        self.platt_b = 0.0
        try:
            meta = sess.get_modelmeta() if hasattr(sess, "get_modelmeta") else None
            cmap = getattr(meta, "custom_metadata_map", None) or {}
            if "platt_T" in cmap:
                t_val = float(cmap["platt_T"])
                if math.isfinite(t_val) and t_val > 1e-6:
                    self.platt_T = t_val
            if "platt_b" in cmap:
                b_val = float(cmap["platt_b"])
                if math.isfinite(b_val):
                    self.platt_b = b_val
        except Exception:
            self.platt_T = 1.0
            self.platt_b = 0.0

    def score_pairs(self, query: str, texts: list[str]) -> Sequence[float] | np.ndarray | None:
        ...


def env_reranker_spec() -> str | None:
    """Read optional reranker preset/path from KVHAWK_RERANKER_MODEL or KVHAWK_RERANKER."""
    for env_key in ("KVHAWK_RERANKER_MODEL", "KVHAWK_RERANKER"):
        val = os.environ.get(env_key)
        if val is not None:
            stripped = val.strip()
            if stripped:
                return stripped
    return None


def resolve_onnx_reranker_spec(
    model_id: str | bool | None,
    max_tokens: int | None = None,
) -> tuple[str, int] | None:
    """Resolve a reranker preset, HF repo ID, or local .onnx/directory path."""
    if model_id is None or model_id is False:
        return None
    if model_id is True:
        repo_id, def_max = ONNX_RERANKER_PRESETS[DEFAULT_ONNX_RERANKER_PRESET]
        return repo_id, int(max_tokens) if max_tokens is not None else def_max

    raw = str(model_id).strip()
    key = raw.lower()
    if not key or key in ("off", "none", "false", "0", "disabled"):
        return None
    if key in ("on", "true", "1", "auto", "default"):
        repo_id, def_max = ONNX_RERANKER_PRESETS[DEFAULT_ONNX_RERANKER_PRESET]
        return repo_id, int(max_tokens) if max_tokens is not None else def_max

    # Local path takes precedence over alias rewriting if it exists on disk or ends with .onnx
    p = Path(raw).expanduser()
    if raw.endswith(".onnx") or p.exists():
        if is_lean_colbert_model_path(p):
            return raw, int(max_tokens) if max_tokens is not None else 512
        if is_colbert_model_path(p):
            return raw, int(max_tokens) if max_tokens is not None else 128
        def_max = 512 if ("bge" in key or "hawk" in key or "code" in key or "lean" in key) else DEFAULT_ONNX_RERANKER_MAX_TOKENS
        return raw, int(max_tokens) if max_tokens is not None else def_max

    preset_key = _PRESET_ALIASES.get(key, key)
    if preset_key in ONNX_RERANKER_PRESETS:
        repo_id, def_max = ONNX_RERANKER_PRESETS[preset_key]
        return repo_id, int(max_tokens) if max_tokens is not None else def_max

    def_max = 512 if ("bge" in key or "hawk" in key or "code" in key) else DEFAULT_ONNX_RERANKER_MAX_TOKENS
    return raw, int(max_tokens) if max_tokens is not None else def_max


def is_lean_colbert_reranker_spec(model_id: str | Path | bool | None) -> bool:
    """Return True if `model_id` resolves to the Lean 4 ColBERT v2 reranker preset or local dir."""
    if model_id is None or isinstance(model_id, bool):
        return False
    raw = str(model_id).strip()
    if not raw:
        return False
    key = raw.lower()
    if key in ("off", "none", "false", "0", "disabled"):
        return False
    if is_lean_colbert_model_path(raw):
        return True
    preset_key = _PRESET_ALIASES.get(key, key)
    if preset_key in _LEAN_COLBERT_PRESETS:
        return True
    return key == DEFAULT_LEAN_COLBERT_MODEL_ID.lower()


def is_colbert_reranker_spec(model_id: str | Path | bool | None) -> bool:
    """Return True if `model_id` resolves to a 4-view ColBERT-Lite reranker preset or local dir."""
    if model_id is None or isinstance(model_id, bool):
        return False
    raw = str(model_id).strip()
    if not raw:
        return False
    key = raw.lower()
    if key in ("off", "none", "false", "0", "disabled"):
        return False
    if is_lean_colbert_reranker_spec(raw):
        return False
    if is_colbert_model_path(raw):
        return True
    preset_key = _PRESET_ALIASES.get(key, key)
    if preset_key in _COLBERT_PRESETS:
        return True
    return key == DEFAULT_COLBERT_MODEL_ID.lower()


def create_onnx_reranker(
    model_id: str | Path | bool | None = None,
    *,
    max_tokens: int | None = None,
    tokenizer_path: str | Path | None = None,
    num_threads: int | None = None,
    cache_path: str | Path | None = None,
    dim: int = 128,
    fusion_mode: str | None = None,
    quant: str = "sq8",
) -> Any:
    """Instantiate `ColBertLeanReranker`, `ColBertCodeReranker`, or `OnnxCrossEncoderReranker`."""
    if is_lean_colbert_reranker_spec(model_id):
        raw = str(model_id).strip()
        key = raw.lower()
        preset_key = _PRESET_ALIASES.get(key, key)
        preset_name = preset_key if preset_key in _LEAN_COLBERT_PRESETS else None
        p = Path(raw).expanduser()
        target = raw if (p.exists() or raw.endswith(".onnx")) else ONNX_RERANKER_PRESETS.get(preset_key, (raw, 512))[0]
        return ColBertLeanReranker(
            target,
            quant=quant,
            fusion_mode=fusion_mode or "z50",
            cache_path=cache_path,
            max_tokens=max_tokens,
            num_threads=num_threads,
            preset=preset_name,
        )
    if is_colbert_reranker_spec(model_id):
        raw = str(model_id).strip()
        key = raw.lower()
        preset_key = _PRESET_ALIASES.get(key, key)
        preset_name = preset_key if preset_key in _COLBERT_PRESETS else None
        p = Path(raw).expanduser()
        target = raw if (p.exists() or raw.endswith(".onnx")) else ONNX_RERANKER_PRESETS.get(preset_key, (raw, 128))[0]
        return ColBertCodeReranker(
            target,
            dim=dim,
            fusion_mode=fusion_mode or "adaptive",
            cache_path=cache_path,
            max_chunk_tokens=max_tokens,
            num_threads=num_threads,
            preset=preset_name,
        )
    return OnnxCrossEncoderReranker(
        model_id if not isinstance(model_id, Path) else str(model_id),
        max_tokens=max_tokens,
        tokenizer_path=tokenizer_path,
        num_threads=num_threads,
    )


def is_reranker_available(reranker: Any) -> bool:
    """Return True if reranker is active/usable (ONNX instance, Protocol, or callable)."""
    if reranker is None:
        return False
    if hasattr(reranker, "is_available"):
        return bool(reranker.is_available)
    return hasattr(reranker, "score_pairs") or callable(reranker)


def reranker_model_label(reranker: Any) -> str | None:
    """Extract a concise model label for telemetry and locate() metadata."""
    if reranker is None:
        return None
    for attr in ("preset", "model_id", "model_name", "__name__"):
        val = getattr(reranker, attr, None)
        if isinstance(val, str) and val.strip():
            if attr == "preset":
                mid = getattr(reranker, "model_id", "")
                return f"{val} ({mid})" if mid else val
            return val.strip()
    return type(reranker).__name__


def score_reranker_pairs(
    reranker: Any,
    query: str,
    texts: list[str],
) -> list[float] | None:
    """Invoke either .score_pairs(query, texts) or a callable(query, texts) safely."""
    if reranker is None or not texts:
        return [] if not texts else None
    try:
        if hasattr(reranker, "score_pairs"):
            raw = reranker.score_pairs(query, texts)
        elif callable(reranker):
            raw = reranker(query, texts)
        else:
            return None
    except Exception:
        return None
    if raw is None:
        return None
    vals = [float(x) for x in raw]
    if len(vals) != len(texts):
        return None
    return vals


def format_rerank_candidate(hit: Any, max_chars: int = 960) -> str:
    """Format a hit compactly as `AST breadcrumb + signature + focused snippet`."""
    cap = max(64, int(max_chars))
    if isinstance(hit, str):
        return hit[:cap]

    if isinstance(hit, dict):
        rel_path = str(hit.get("rel_path") or hit.get("file") or "").strip()
        symbol_name = str(hit.get("symbol_name") or hit.get("symbol") or "").strip()
        enclosing_scope = str(hit.get("enclosing_scope") or hit.get("scope") or "").strip()
        ast_kind = str(hit.get("ast_kind") or "").strip()
        raw_text = str(hit.get("text") or hit.get("snippet") or "")
    else:
        rel_path = str(getattr(hit, "rel_path", "") or "").strip()
        symbol_name = str(getattr(hit, "symbol_name", "") or "").strip()
        enclosing_scope = str(getattr(hit, "enclosing_scope", "") or "").strip()
        ast_kind = str(getattr(hit, "ast_kind", "") or "").strip()
        raw_text = str(getattr(hit, "text", "") or "")

    body = raw_text.strip("\r\n")
    if body.startswith("/* === FILE:"):
        nl = body.find("\n")
        body = body[nl + 1 :] if nl >= 0 else ""
    lines = body.splitlines()
    while lines and lines[0].strip().startswith(("// [AST:", "# [AST:", "[FILE:")):
        lines.pop(0)
    clean_body = "\n".join(lines).strip()

    breadcrumb = format_ast_breadcrumb(
        file_path=rel_path,
        symbol_name=symbol_name,
        parent_class=enclosing_scope,
    )
    sig = ""
    if clean_body:
        sig = extract_signature_stub(
            clean_body,
            symbol_name=symbol_name,
            ast_kind=ast_kind,
            rel_path=rel_path,
        ).strip()
        # Avoid trivial fallback noise if it merely repeats symbol_name without code syntax
        if sig and symbol_name and sig == f"{ast_kind or 'symbol'} {symbol_name}".strip():
            sig = ""

    parts: list[str] = []
    if breadcrumb:
        parts.append(breadcrumb)
    if sig:
        parts.append(sig)
    if clean_body:
        # If the body already starts with the exact extracted signature line, avoid repeating it verbatim.
        first_sig_line = sig.splitlines()[0].strip() if sig else ""
        body_lines = clean_body.splitlines()
        if first_sig_line and body_lines and body_lines[0].strip() == first_sig_line:
            rest = "\n".join(body_lines[len(sig.splitlines()) :]).strip()
            if rest:
                parts.append(rest)
        else:
            parts.append(clean_body)

    out = "\n".join(p for p in parts if p)
    if len(out) <= cap:
        return out
    return out[:cap]


def _sigmoid(x: float) -> float:
    clipped = max(-12.0, min(12.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clipped))


def _minmax(vals: list[float]) -> list[float]:
    if not vals:
        return []
    lo = min(vals)
    hi = max(vals)
    span = hi - lo
    if span <= 1e-9:
        return [1.0 if hi > 0.0 else 0.0 for _ in vals]
    return [(v - lo) / span for v in vals]


def blend_rerank_scores(
    hits: Sequence[dict[str, Any]],
    rerank_logits: Sequence[float] | None,
    alpha: float = 0.75,
    blend_mode: str = "score",
    platt_T: float = 1.0,
    platt_b: float = 0.0,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Blend Stage-1 scores and cross-encoder logits via score min-max or Reciprocal Rank Fusion."""
    if not hits:
        return []
    out = [dict(h) for h in hits]
    if rerank_logits is None or len(rerank_logits) != len(out):
        return out

    mode_key = str(blend_mode or "score").strip().lower()
    if mode_key not in ("score", "rank_rrf"):
        raise ValueError(f"Unsupported blend_mode={blend_mode!r}; expected 'score' or 'rank_rrf'.")

    a = max(0.0, min(1.0, float(alpha)))
    safe_T = float(platt_T)
    if not math.isfinite(safe_T) or safe_T <= 1e-6:
        safe_T = 1.0
    safe_b = float(platt_b)
    if not math.isfinite(safe_b):
        safe_b = 0.0

    base_scores = [float(h.get("score", 0.0)) for h in out]
    cal_logits = [(float(x) - safe_b) / safe_T for x in rerank_logits]
    sig_scores = [_sigmoid(x) for x in cal_logits]

    if mode_key == "rank_rrf":
        n = len(out)
        k_val = max(1, int(rrf_k))
        s1_order = sorted(range(n), key=lambda i: (-base_scores[i], i))
        s1_ranks = [0] * n
        for r_idx, orig_i in enumerate(s1_order, start=1):
            s1_ranks[orig_i] = r_idx

        rr_order = sorted(range(n), key=lambda i: (-cal_logits[i], s1_ranks[i], i))
        rr_ranks = [0] * n
        for r_idx, orig_i in enumerate(rr_order, start=1):
            rr_ranks[orig_i] = r_idx

        norm_scale = float(k_val + 1)
        blended_vals = [
            (a / (k_val + rr_ranks[i]) + (1.0 - a) / (k_val + s1_ranks[i])) * norm_scale
            for i in range(n)
        ]
    else:
        base_norm = _minmax(base_scores)
        if len(sig_scores) > 1 and (max(sig_scores) - min(sig_scores)) > 1e-9:
            rr_norm = _minmax(sig_scores)
        else:
            rr_norm = sig_scores
        blended_vals = [a * rr_norm[i] + (1.0 - a) * base_norm[i] for i in range(len(out))]

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, item in enumerate(out):
        blended = blended_vals[idx]
        item["stage1_score"] = round(base_scores[idx], 4)
        item["rerank_logit"] = round(cal_logits[idx], 4)
        item["rerank_score"] = round(sig_scores[idx], 4)
        item["score"] = round(blended, 4)
        scored.append((blended, idx, item))

    scored.sort(key=lambda x: (-x[0], x[1]))
    ranked: list[dict[str, Any]] = []
    for rank_idx, (_sc, _orig_idx, item) in enumerate(scored, start=1):
        item["rank"] = rank_idx
        ranked.append(item)
    return ranked


def _is_explicit_local_path(raw: str) -> bool:
    s = raw.strip()
    if s.endswith(".onnx"):
        return True
    if s.startswith(("./", "../", "/", "~", ".\\", "..\\")):
        return True
    if len(s) >= 2 and s[1] == ":":
        return True
    if "\\" in s:
        return True
    return s.count("/") > 1


def _is_offline_env() -> bool:
    for var in ("KVHAWK_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(var, "").strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


class OnnxCrossEncoderReranker:
    """Zero-PyTorch ONNX Runtime cross-encoder reranker with graceful offline fallback."""

    def __init__(
        self,
        model_id: str | bool | None = None,
        *,
        max_tokens: int | None = None,
        tokenizer_path: str | Path | None = None,
        num_threads: int | None = None,
    ):
        raw_input: str | bool | None = model_id
        if raw_input is None:
            raw_input = env_reranker_spec() or DEFAULT_ONNX_RERANKER_PRESET

        self.preset: str | None = None
        if isinstance(raw_input, str):
            k = raw_input.strip().lower()
            if k in ONNX_RERANKER_PRESETS:
                self.preset = k
            elif k in _PRESET_ALIASES:
                self.preset = _PRESET_ALIASES[k]

        spec = resolve_onnx_reranker_spec(raw_input, max_tokens=max_tokens)
        if spec is None:
            self.model_id = ""
            self.max_tokens = DEFAULT_ONNX_RERANKER_MAX_TOKENS
            self.disabled_reason: str | None = "disabled"
        else:
            self.model_id, resolved_max = spec
            self.max_tokens = max(32, int(resolved_max))
            self.disabled_reason = None

        self.tokenizer_path = Path(tokenizer_path).expanduser() if tokenizer_path is not None else None
        self._hw = detect_intel_hardware()
        if num_threads is not None:
            self.num_threads = max(1, int(num_threads))
        elif self._hw.get("is_intel_hybrid") and int(self._hw.get("p_cores_physical", 0)) > 0:
            self.num_threads = int(self._hw["p_cores_physical"])
        else:
            self.num_threads = min(6, _recommended_cpu_threads(self._hw))

        self.onnx_variant = "unloaded"
        self.last_status = "disabled" if self.disabled_reason else "unloaded"
        self.platt_T: float = 1.0
        self.platt_b: float = 0.0
        self._lock = threading.Lock()
        self._tok = None
        self._sess = None
        self._input_names: set[str] = set()

    @property
    def is_available(self) -> bool:
        return self.disabled_reason is None and bool(self.model_id)

    @property
    def status(self) -> str:
        if self.disabled_reason == "disabled":
            return "disabled"
        if self.disabled_reason is not None:
            return "unavailable"
        if self._sess is not None:
            return "ready"
        return self.last_status

    def _find_tokenizer_for_onnx(self, onnx_path: Path) -> Path | None:
        candidates: list[Path] = []
        if self.tokenizer_path is not None:
            candidates.append(self.tokenizer_path)
        candidates.extend(
            [
                onnx_path.parent / "tokenizer.json",
                onnx_path.parent.parent / "tokenizer.json",
                onnx_path.with_suffix(".tokenizer.json"),
            ]
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def _resolve_files(self) -> tuple[Path, Path, str]:
        p = Path(self.model_id).expanduser()
        cands = _select_onnx_candidates(prefer_fp16_gpu=False)

        # 1. Direct single .onnx file path
        if self.model_id.endswith(".onnx") or p.is_file():
            if not p.is_file():
                raise FileNotFoundError(f"ONNX reranker file not found: {p}")
            tok_path = self._find_tokenizer_for_onnx(p)
            if tok_path is None:
                raise FileNotFoundError(f"Could not locate tokenizer.json next to {p}")
            return tok_path, p, p.name

        # 2. Local directory containing ONNX weights + tokenizer.json
        if p.is_dir():
            onnx_path: Path | None = None
            selected = "local"
            for cand in cands:
                if (p / cand).is_file():
                    onnx_path = p / cand
                    selected = cand
                    break
            if onnx_path is None:
                for extra in ("model_int8.onnx", "model_quantized.onnx", "model.onnx"):
                    if (p / extra).is_file():
                        onnx_path = p / extra
                        selected = extra
                        break
            if onnx_path is None:
                found = sorted(p.glob("*.onnx"))
                if found:
                    onnx_path = found[0]
                    selected = found[0].name
            if onnx_path is None:
                raise FileNotFoundError(f"Could not locate ONNX weights in directory {p}")
            tok_path = self._find_tokenizer_for_onnx(onnx_path)
            if tok_path is None and (p / "tokenizer.json").is_file():
                tok_path = p / "tokenizer.json"
            if tok_path is None:
                raise FileNotFoundError(f"Could not locate tokenizer.json in directory {p}")
            return tok_path, onnx_path, selected

        # 3. Missing explicit local path must fail offline without hitting HuggingFace Hub
        if _is_explicit_local_path(self.model_id):
            raise FileNotFoundError(f"Local ONNX reranker path does not exist: {self.model_id}")

        # 4. HuggingFace Hub resolution (strictly ONNX + tokenizers, zero torch)
        from huggingface_hub import hf_hub_download

        local_only = _is_offline_env()
        repos_to_try = [self.model_id]
        mirror = _MIRROR_BY_REPO.get(self.model_id.lower())
        if mirror and mirror not in repos_to_try:
            repos_to_try.append(mirror)

        last_err: Exception | None = None
        for repo in repos_to_try:
            try:
                tok_dl = Path(hf_hub_download(repo, "tokenizer.json", local_files_only=local_only))
                for cand in cands:
                    try:
                        onnx_dl = Path(hf_hub_download(repo, cand, local_files_only=local_only))
                        return tok_dl, onnx_dl, cand
                    except Exception as exc:
                        last_err = exc
                        continue
            except Exception as exc:
                last_err = exc
                continue
        raise FileNotFoundError(f"Could not resolve ONNX reranker {self.model_id!r}: {last_err}")

    def ensure_loaded(self) -> bool:
        """Lazy-load tokenizer + ONNX Runtime InferenceSession (zero PyTorch)."""
        if not self.is_available:
            return False
        if self._sess is not None and self._tok is not None:
            return True
        with self._lock:
            if not self.is_available:
                return False
            if self._sess is not None and self._tok is not None:
                return True
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer as _Tokenizer_chk  # noqa: F401

                tok_path, onnx_path, selected = self._resolve_files()
                if selected.endswith("model.onnx") and not Path(self.model_id).is_file():
                    cache_qdir = _safe_cache_dir("KVHAWK_ONNX_CACHE", "kvhawk_onnx_int8")
                    cache_qdir.mkdir(parents=True, exist_ok=True)
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", self.model_id)
                    q_out = cache_qdir / f"{safe_name}_rerank_quint8.onnx"
                    if not q_out.is_file():
                        try:
                            from onnxruntime.quantization import QuantType, quantize_dynamic

                            quantize_dynamic(str(onnx_path), str(q_out), weight_type=QuantType.QUInt8)
                        except Exception:
                            q_out = onnx_path
                    if q_out.is_file() and q_out != onnx_path:
                        onnx_path = q_out
                        selected = f"{selected}->dynamic_quint8"

                tok = _load_hf_tokenizer(tok_path, self.max_tokens)

                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.intra_op_num_threads = max(1, self.num_threads)
                so.inter_op_num_threads = 1
                try:
                    so.add_session_config_entry("session.intra_op.allow_spinning", "1")
                except Exception:
                    pass

                avail_eps = set(ort.get_available_providers())
                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if "CUDAExecutionProvider" in avail_eps
                    else ["CPUExecutionProvider"]
                )
                sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
                self._tok = tok
                self._sess = sess
                self._input_names = {inp.name for inp in sess.get_inputs()}
                self._read_platt_metadata(sess)
                active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                self.onnx_variant = f"{selected}@{active_ep}" if active_ep != "CPUExecutionProvider" else selected
                self.last_status = "ready"
                return True
            except Exception as exc:
                self.disabled_reason = f"unavailable: {exc}"
                self.last_status = "unavailable"
                return False

    def _read_platt_metadata(self, sess: Any) -> None:
        """Read optional Platt scaling (platt_T, platt_b) from ONNX custom_metadata_map."""
        self.platt_T = 1.0
        self.platt_b = 0.0
        try:
            meta = sess.get_modelmeta() if hasattr(sess, "get_modelmeta") else None
            cmap = getattr(meta, "custom_metadata_map", None) or {}
            if "platt_T" in cmap:
                t_val = float(cmap["platt_T"])
                if math.isfinite(t_val) and t_val > 1e-6:
                    self.platt_T = t_val
            if "platt_b" in cmap:
                b_val = float(cmap["platt_b"])
                if math.isfinite(b_val):
                    self.platt_b = b_val
        except Exception:
            self.platt_T = 1.0
            self.platt_b = 0.0

    def score_pairs(
        self,
        query: str,
        texts: list[str],
        batch_size: int = 16,
    ) -> list[float] | None:
        """Score `(query, text)` pairs returning raw cross-encoder logits, or None if unavailable."""
        if not texts:
            return []
        if not self.ensure_loaded():
            return None
        assert self._tok is not None and self._sess is not None

        bs = max(1, int(batch_size))
        n = len(texts)
        out = np.empty((n,), dtype=np.float32)
        pad_id = self._tok.token_to_id("[PAD]")
        pad_val = int(pad_id) if pad_id is not None else 0
        char_cap = max(512, self.max_tokens * 5)
        pairs = [(query, str(t)[:char_cap]) for t in texts]

        for s0 in range(0, n, bs):
            b_pairs = pairs[s0 : s0 + bs]
            encs = self._tok.encode_batch(b_pairs)
            max_l = max(1, max(len(e.ids) for e in encs))
            cur_bs = len(encs)
            ids = np.full((cur_bs, max_l), pad_val, dtype=np.int64)
            mask = np.zeros((cur_bs, max_l), dtype=np.int64)
            tids = np.zeros((cur_bs, max_l), dtype=np.int64) if "token_type_ids" in self._input_names else None
            for ri, enc in enumerate(encs):
                ln = len(enc.ids)
                if ln:
                    ids[ri, :ln] = enc.ids
                    mask[ri, :ln] = enc.attention_mask
                    if tids is not None and getattr(enc, "type_ids", None):
                        tids[ri, :ln] = enc.type_ids
            feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
            if tids is not None:
                feed["token_type_ids"] = tids
            logits = np.asarray(self._sess.run(None, feed)[0], dtype=np.float32)
            if logits.ndim == 2 and logits.shape[1] == 1:
                sc = logits[:, 0]
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                sc = logits[:, 1] - logits[:, 0]
            else:
                sc = logits.reshape(-1)
            if self.platt_T != 1.0 or self.platt_b != 0.0:
                sc = (sc - np.float32(self.platt_b)) / np.float32(self.platt_T)
            out[s0 : s0 + cur_bs] = sc
        return [float(x) for x in out.tolist()]

    def rerank(
        self,
        query: str,
        hits: Sequence[dict[str, Any]],
        top_k: int = 16,
        alpha: float = 0.75,
        max_chars: int = 960,
        blend_mode: str = "score",
    ) -> list[dict[str, Any]]:
        """Rerank the top-K candidates in `hits` and blend with Stage-1 scores.

        Degrades gracefully (returns `hits` unchanged with `status == "unavailable"`)
        if `onnxruntime`/`tokenizers` or model weights are unavailable.
        """
        hit_list = list(hits)
        if not hit_list:
            self.last_status = "empty"
            return []

        k = max(1, min(len(hit_list), int(top_k)))
        head = hit_list[:k]
        tail = [dict(h) for h in hit_list[k:]]
        passages = [format_rerank_candidate(h, max_chars=max_chars) for h in head]
        logits = self.score_pairs(query, passages, batch_size=k)
        if logits is None or len(logits) != len(head):
            self.last_status = "unavailable"
            return hit_list

        blended_head = blend_rerank_scores(head, logits, alpha=alpha, blend_mode=blend_mode)
        min_head = float(blended_head[-1]["score"]) if blended_head else 0.0
        for idx, item in enumerate(tail):
            item["stage1_score"] = round(float(item.get("score", 0.0)), 4)
            item["score"] = round(min(float(item.get("score", 0.0)), min_head - 1e-4 - idx * 1e-5), 4)
            item["rank"] = len(blended_head) + idx + 1
        self.last_status = "applied"
        return blended_head + tail


__all__ = [
    "ColBertCodeReranker",
    "ColBertLeanReranker",
    "DEFAULT_ONNX_RERANKER_MAX_TOKENS",
    "DEFAULT_ONNX_RERANKER_MODEL",
    "DEFAULT_ONNX_RERANKER_PRESET",
    "ONNX_RERANKER_METADATA",
    "ONNX_RERANKER_PRESETS",
    "OnnxCrossEncoderReranker",
    "RerankerProtocol",
    "blend_rerank_scores",
    "create_onnx_reranker",
    "env_reranker_spec",
    "format_rerank_candidate",
    "is_colbert_reranker_spec",
    "is_lean_colbert_reranker_spec",
    "is_reranker_available",
    "reranker_model_label",
    "resolve_onnx_reranker_spec",
    "score_reranker_pairs",
]
