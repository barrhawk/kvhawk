"""Zero-PyTorch Lean 4 / Mathlib4 ColBERT v2 late-interaction reranker with SQ8 disk cache."""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .mmap_store import safe_replace
from .onnx_embedder import (
    _is_explicit_local_path,
    _is_offline_env,
    _load_hf_tokenizer,
    _recommended_cpu_threads,
    _safe_cache_dir,
    _unwrap_kvhawk_chunk_text,
    detect_intel_hardware,
    format_goal_first_premise,
    format_goal_first_query,
    sanitize_embed_text,
)

DEFAULT_LEAN_COLBERT_MODEL_ID = "hawktalktech/hawk-colbert-lean4-32m-v2"
LEAN_COLBERT_LOCAL_DIRNAME = "hawk-colbert-lean4-32m-v2"
LEAN_COLBERT_SCHEMA = "hawktalk.hawk_colbert_lean4_v2/v1"

TOKEN_DIM: int = 128
DEFAULT_MAX_TOKENS: int = 512
DEFAULT_PAD_ID: int = 50283
DEFAULT_SCORING: str = "normalized_weighted_maxsim"
DEFAULT_WEIGHT_ACTIVATION: str = "sigmoid"
DEFAULT_ZERO_WEIGHT_IDS: tuple[int, ...] = (187, 535, 50281, 50282, 50283)

QUANT_MODES: tuple[str, ...] = ("sq8", "fp16")
LEAN_FUSION_MODES: tuple[str, ...] = ("z50", "z25", "z75", "standalone", "rrf")

DEFAULT_RRF_K: float = 60.0
DEFAULT_RRF_W_STAGE1: float = 0.35
DEFAULT_RRF_W_COLBERT: float = 0.65

LEAN_CACHE_SCHEMA = "kvhawk.colbert_lean_v2_cache/v1"
DEFAULT_LEAN_CACHE_FILENAME = "colbert_lean_v2_cache.npz"
DEFAULT_LEAN_FP16_CACHE_FILENAME = "colbert_lean_v2_fp16_cache.npz"
DEFAULT_MAX_CACHE_ENTRIES: int = 8192

_LEAN_COLBERT_ONNX_CANDIDATES: tuple[str, ...] = (
    "onnx/model_colbert_v2_fp16.onnx",
    "model_colbert_v2_fp16.onnx",
    "onnx/model_colbert_v2_fp32.onnx",
    "model_colbert_v2_fp32.onnx",
    "onnx/model_fp16.onnx",
    "model_fp16.onnx",
    "onnx/model.onnx",
    "model.onnx",
)


def quantize_doc_sq8(d_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a doc token matrix `d_mat [Ld, D]` into per-token symmetric INT8 SQ8.

    Returns `(q_int8 [Ld, D], scale [Ld] float16)` (~1.97x smaller than FP16).
    """
    arr = np.asarray(d_mat, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (Ld, D), got {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((0, arr.shape[1]), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    max_abs = np.maximum(np.max(np.abs(arr), axis=1), 1e-6)
    scale = (max_abs / 127.0).astype(np.float16)
    scale_f32 = np.maximum(scale.astype(np.float32), 1e-8)[:, None]
    q_i8 = np.clip(np.round(arr / scale_f32), -127, 127).astype(np.int8)
    return q_i8, scale


def dequantize_doc_sq8(q_i8: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Reconstruct `(Ld, D)` float32 doc token matrix from SQ8 `(q_i8, scale)`."""
    return q_i8.astype(np.float32) * scale.astype(np.float32)[:, None]


def unnormalized_weighted_maxsim(
    q_embs: np.ndarray,
    q_weights: np.ndarray,
    doc_embs_list: Sequence[np.ndarray],
) -> np.ndarray:
    """Exact Unnormalized Weighted MaxSim over variable-length doc matrices."""
    n_docs = len(doc_embs_list)
    if n_docs == 0:
        return np.zeros(0, dtype=np.float32)
    q_f = np.ascontiguousarray(q_embs, dtype=np.float32)
    w_f = np.ascontiguousarray(q_weights, dtype=np.float32)
    if q_f.shape[0] == 0:
        return np.zeros(n_docs, dtype=np.float32)

    non_empty_idxs: list[int] = []
    non_empty_mats: list[np.ndarray] = []
    starts: list[int] = []
    cur = 0
    for idx, d_mat in enumerate(doc_embs_list):
        if d_mat.ndim == 2 and d_mat.shape[0] > 0:
            non_empty_idxs.append(idx)
            non_empty_mats.append(d_mat)
            starts.append(cur)
            cur += int(d_mat.shape[0])

    scores = np.zeros(n_docs, dtype=np.float32)
    if not non_empty_mats:
        return scores

    d_dim = int(non_empty_mats[0].shape[1])
    d_cat = np.empty((cur, d_dim), dtype=np.float32)
    for start, d_mat in zip(starts, non_empty_mats):
        d_cat[start : start + d_mat.shape[0]] = d_mat
    sim = q_f @ d_cat.T
    max_per_doc = np.maximum.reduceat(sim, starts, axis=1)
    ne_scores = w_f @ max_per_doc
    if len(non_empty_idxs) == n_docs:
        return np.asarray(ne_scores, dtype=np.float32)
    scores[non_empty_idxs] = ne_scores
    return scores


def unnormalized_weighted_maxsim_sq8(
    q_embs: np.ndarray,
    q_weights: np.ndarray,
    sq8_docs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Exact Unnormalized Weighted MaxSim over SQ8 `(int8 [Ld, D], float16 [Ld])` docs."""
    n_docs = len(sq8_docs)
    if n_docs == 0:
        return np.zeros(0, dtype=np.float32)
    q_f = np.ascontiguousarray(q_embs, dtype=np.float32)
    w_f = np.ascontiguousarray(q_weights, dtype=np.float32)
    if q_f.shape[0] == 0:
        return np.zeros(n_docs, dtype=np.float32)

    non_empty_idxs: list[int] = []
    non_empty_mats: list[np.ndarray] = []
    non_empty_scales: list[np.ndarray] = []
    starts: list[int] = []
    cur = 0
    for idx, (q_i8, scale) in enumerate(sq8_docs):
        if q_i8.ndim == 2 and q_i8.shape[0] > 0:
            non_empty_idxs.append(idx)
            non_empty_mats.append(q_i8)
            non_empty_scales.append(scale)
            starts.append(cur)
            cur += int(q_i8.shape[0])

    scores = np.zeros(n_docs, dtype=np.float32)
    if not non_empty_mats:
        return scores

    d_dim = int(non_empty_mats[0].shape[1])
    d_cat = np.empty((cur, d_dim), dtype=np.float32)
    s_cat = np.empty((cur,), dtype=np.float32)
    for start, q_i8, scale in zip(starts, non_empty_mats, non_empty_scales):
        end = start + q_i8.shape[0]
        d_cat[start:end] = q_i8
        s_cat[start:end] = scale
    sim = q_f @ d_cat.T
    sim *= s_cat[None, :]
    max_per_doc = np.maximum.reduceat(sim, starts, axis=1)
    ne_scores = w_f @ max_per_doc
    if len(non_empty_idxs) == n_docs:
        return np.asarray(ne_scores, dtype=np.float32)
    scores[non_empty_idxs] = ne_scores
    return scores


def normalized_weighted_maxsim(
    q_embs: np.ndarray,
    q_weights: np.ndarray,
    doc_embs_list: Sequence[np.ndarray],
) -> np.ndarray:
    """Normalized Weighted MaxSim: `sum(w_i * max_j(q_i . d_j)) / max(sum(w_i), 1e-8)`."""
    raw = unnormalized_weighted_maxsim(q_embs, q_weights, doc_embs_list)
    if raw.size == 0:
        return raw
    w_sum = max(float(np.sum(np.asarray(q_weights, dtype=np.float32))), 1e-8)
    return (raw / w_sum).astype(np.float32, copy=False)


def normalized_weighted_maxsim_sq8(
    q_embs: np.ndarray,
    q_weights: np.ndarray,
    sq8_docs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Normalized Weighted MaxSim over SQ8 `(int8 [Ld, D], float16 [Ld])` docs."""
    raw = unnormalized_weighted_maxsim_sq8(q_embs, q_weights, sq8_docs)
    if raw.size == 0:
        return raw
    w_sum = max(float(np.sum(np.asarray(q_weights, dtype=np.float32))), 1e-8)
    return (raw / w_sum).astype(np.float32, copy=False)


def _sanitize_float(val: Any) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def _sanitize_score_arr(vals: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return arr
    if not bool(np.all(np.isfinite(arr))):
        arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr


def _zscore_arr(x: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = _sanitize_score_arr(x)
    if arr.size <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if not math.isfinite(std) or std <= 1e-8:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mean) / std


def rrf_fuse_lean(
    stage1_scores: Sequence[float] | np.ndarray,
    colbert_scores: Sequence[float] | np.ndarray,
    *,
    k: float = DEFAULT_RRF_K,
    w_stage1: float = DEFAULT_RRF_W_STAGE1,
    w_colbert: float = DEFAULT_RRF_W_COLBERT,
) -> np.ndarray:
    """Two-stage Reciprocal Rank Fusion over Stage-1 and Lean ColBERT scores (`k=60` default)."""
    s1 = _sanitize_score_arr(stage1_scores)
    cb = _sanitize_score_arr(colbert_scores)
    if s1.shape != cb.shape:
        raise ValueError(f"Score shape mismatch: stage1={s1.shape} vs colbert={cb.shape}")
    n = s1.size
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    s1_order = np.argsort(-s1, kind="mergesort")
    s1_ranks = np.empty(n, dtype=np.float64)
    s1_ranks[s1_order] = np.arange(1, n + 1, dtype=np.float64)

    cb_order = sorted(range(n), key=lambda i: (-float(cb[i]), float(s1_ranks[i]), i))
    cb_ranks = np.empty(n, dtype=np.float64)
    for rank_i, orig_i in enumerate(cb_order, start=1):
        cb_ranks[orig_i] = float(rank_i)

    k_val = max(1.0, float(k))
    return (float(w_stage1) / (k_val + s1_ranks) + float(w_colbert) / (k_val + cb_ranks)).astype(np.float64)


def format_lean_colbert_candidate(
    hit: Any,
    *,
    full_name: str = "",
    file_path: str = "",
    max_sig_chars: int = 1200,
) -> str:
    """Format a KVHawk hit dict, LeanDojo premise dict, or raw string as canonical Goal-First."""
    if isinstance(hit, str):
        return format_goal_first_premise(
            hit,
            full_name=full_name,
            file_path=file_path,
            max_sig_chars=max_sig_chars,
        )

    if isinstance(hit, dict):
        if (
            "formatted_text" in hit
            or "full_name" in hit
            or "code" in hit
            or "signature" in hit
            or "conclusion_head" in hit
        ):
            return format_goal_first_premise(
                hit,
                full_name=full_name,
                file_path=file_path,
                max_sig_chars=max_sig_chars,
            )
        rel_path = str(hit.get("rel_path") or hit.get("file") or file_path or "").strip()
        sym = str(hit.get("symbol_name") or hit.get("symbol") or "").strip()
        scope = str(hit.get("enclosing_scope") or hit.get("scope") or "").strip()
        raw_text = str(hit.get("text") or hit.get("snippet") or "")
    else:
        rel_path = str(getattr(hit, "rel_path", "") or file_path or "").strip()
        sym = str(getattr(hit, "symbol_name", "") or "").strip()
        scope = str(getattr(hit, "enclosing_scope", "") or "").strip()
        raw_text = str(getattr(hit, "text", "") or "")

    clean_raw = sanitize_embed_text(raw_text).strip()
    if clean_raw.startswith("[CONCLUSION]") and "\n[NAMESPACE]" in clean_raw:
        return clean_raw

    _body, hdr_sym, _hdr_ns, hdr_path = _unwrap_kvhawk_chunk_text(clean_raw)
    fn = hdr_sym or (f"{scope}.{sym}" if (scope and sym and not sym.startswith(scope + ".")) else (sym or scope or full_name))
    fp = hdr_path or rel_path
    return format_goal_first_premise(
        clean_raw,
        full_name=fn,
        file_path=fp,
        max_sig_chars=max_sig_chars,
    )


def lean_chunk_cache_key(model_id: str, quant: str, max_tokens: int, text: str) -> str:
    """Content-addressed SHA-256 key over `model_id + quant + max_tokens + formatted_text`."""
    payload = f"{model_id}|{quant}|{int(max_tokens)}|{sanitize_embed_text(text)}".encode(
        "utf-8", errors="replace"
    )
    return hashlib.sha256(payload).hexdigest()


def default_lean_colbert_cache_path(workspace_dir: str | Path, quant: str = "sq8") -> Path:
    """Return `<workspace>/.kvhawk/colbert_lean_v2_cache.npz` (or `_fp16` variant)."""
    ws = Path(workspace_dir)
    q = str(quant or "sq8").strip().lower()
    name = DEFAULT_LEAN_CACHE_FILENAME if q == "sq8" else DEFAULT_LEAN_FP16_CACHE_FILENAME
    return ws / ".kvhawk" / name


def _is_lean_colbert_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    for rel in ("onnx/model_colbert_v2_fp16.onnx", "model_colbert_v2_fp16.onnx"):
        if (path / rel).is_file():
            return True
    for cfg_p in (path / "colbert_config.json", path / "config.json", path / "onnx" / "config.json"):
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if (
                    cfg.get("schema") == LEAN_COLBERT_SCHEMA
                    or cfg.get("architecture") == "HawkColBERTLean4V2"
                ):
                    return True
            except Exception:
                pass
    return False


def is_lean_colbert_model_path(raw: str | Path | None) -> bool:
    """Return True if `raw` points to a local Lean 4 ColBERT v2 directory or ONNX file."""
    if raw is None:
        return False
    s = str(raw).strip()
    if not s:
        return False
    p = Path(s).expanduser()
    if p.is_dir():
        return _is_lean_colbert_dir(p)
    if p.is_file() and p.suffix.lower() == ".onnx":
        if _is_lean_colbert_dir(p.parent) or _is_lean_colbert_dir(p.parent.parent):
            return True
        low = p.name.lower()
        return "colbert_v2" in low or ("colbert" in low and "lean" in low)
    return False


class ColBertLeanReranker:
    """Zero-PyTorch Lean 4 / Mathlib4 ColBERT v2 reranker with SQ8 disk cache and z-score fusion."""

    kind: str = "colbert_lean_tok"
    is_strong_code_reranker: bool = True

    def __init__(
        self,
        model_id: str | Path | None = None,
        *,
        quant: str = "sq8",
        fusion_mode: str = "z50",
        cache_path: str | Path | None = None,
        auto_save_cache: bool = True,
        max_tokens: int | None = None,
        num_threads: int | None = None,
        preset: str | None = None,
        rrf_k: float | None = None,
        w_stage1: float | None = None,
        w_colbert: float | None = None,
        max_cache_entries: int | None = None,
    ) -> None:
        q_norm = str(quant or "sq8").strip().lower()
        if q_norm not in QUANT_MODES:
            raise ValueError(f"Unsupported quant={quant!r}; expected one of {QUANT_MODES}")
        fm = str(fusion_mode or "z50").strip().lower()
        if fm not in LEAN_FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected one of {LEAN_FUSION_MODES}")

        raw_id = str(model_id).strip() if model_id is not None else DEFAULT_LEAN_COLBERT_MODEL_ID
        if not raw_id:
            raw_id = DEFAULT_LEAN_COLBERT_MODEL_ID
        self.model_id = raw_id
        self.preset = preset
        self.quant = q_norm
        self.fusion_mode = fm
        self.auto_save_cache = bool(auto_save_cache)
        self.cache_path = Path(cache_path).expanduser() if cache_path is not None else None

        self._req_max_tokens = int(max_tokens) if max_tokens is not None else None
        self.max_tokens = max(16, int(max_tokens or DEFAULT_MAX_TOKENS))
        self.token_dim: int = TOKEN_DIM
        self.scoring: str = DEFAULT_SCORING
        self.weight_activation: str = DEFAULT_WEIGHT_ACTIVATION
        self.zero_special_weights: bool = True
        self.zero_weight_ids: tuple[int, ...] = DEFAULT_ZERO_WEIGHT_IDS
        self.pad_id: int = DEFAULT_PAD_ID

        self._hw = detect_intel_hardware()
        env_t = os.environ.get("KVHAWK_NUM_THREADS")
        if num_threads is not None:
            self.num_threads = max(1, int(num_threads))
        elif env_t and env_t.strip().isdigit() and int(env_t.strip()) > 0:
            self.num_threads = int(env_t.strip())
        elif self._hw.get("is_intel_hybrid") and int(self._hw.get("p_cores_physical", 0)) > 0:
            self.num_threads = int(self._hw["p_cores_physical"])
        else:
            self.num_threads = min(6, _recommended_cpu_threads(self._hw))

        self.rrf_k: float = float(rrf_k if rrf_k is not None else DEFAULT_RRF_K)
        self.w_stage1: float = float(w_stage1 if w_stage1 is not None else DEFAULT_RRF_W_STAGE1)
        self.w_colbert: float = float(w_colbert if w_colbert is not None else DEFAULT_RRF_W_COLBERT)
        self.config: dict[str, Any] = {}

        self.disabled_reason: str | None = None
        self.onnx_variant: str = "unloaded"
        self.last_status: str = "unloaded"

        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._sess: Any = None
        self._tok: Any = None
        self._input_names: set[str] = set()

        if max_cache_entries is not None:
            self.max_cache_entries = max(1, int(max_cache_entries))
        else:
            env_max = os.environ.get("KVHAWK_COLBERT_CACHE_MAX", "").strip()
            if env_max:
                try:
                    self.max_cache_entries = max(1, int(env_max))
                except ValueError:
                    self.max_cache_entries = DEFAULT_MAX_CACHE_ENTRIES
            else:
                self.max_cache_entries = DEFAULT_MAX_CACHE_ENTRIES

        # _mem_cache stores (int8[Ld, D], float16[Ld]) for sq8 or float16[Ld, D] for fp16
        self._mem_cache: OrderedDict[str, Any] = OrderedDict()
        self._disk_loaded: bool = False
        self._cache_dirty: bool = False
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.cache_corrupt_resets: int = 0
        self.cache_save_errors: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._sess is not None and self._tok is not None

    @property
    def is_available(self) -> bool:
        if self.disabled_reason is not None or not self.model_id:
            return False
        if self.is_loaded:
            return True
        if _is_offline_env():
            try:
                self._resolve_files()
                return True
            except Exception:
                return False
        return True

    @property
    def status(self) -> str:
        if self.disabled_reason is not None:
            return "unavailable"
        if self._sess is not None:
            return "ready"
        return self.last_status

    def _local_model_cache_dir(self) -> Path | None:
        roots = [
            _safe_cache_dir("KVHAWK_MODEL_CACHE", "kvhawk") / "models" / LEAN_COLBERT_LOCAL_DIRNAME,
            _safe_cache_dir("KVHAWK_CACHE", "kvhawk") / "models" / LEAN_COLBERT_LOCAL_DIRNAME,
        ]
        try:
            roots.append(Path.home() / ".cache" / "kvhawk" / "models" / LEAN_COLBERT_LOCAL_DIRNAME)
        except RuntimeError:
            pass
        for cand in roots:
            has_onnx = any((cand / rel).is_file() for rel in _LEAN_COLBERT_ONNX_CANDIDATES)
            has_tok = (cand / "tokenizer.json").is_file() or (cand / "onnx" / "tokenizer.json").is_file()
            if has_onnx and has_tok:
                return cand
        return None

    def _load_merged_config(self, search_dirs: Sequence[Path]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for d in reversed(search_dirs):
            for fname in ("config.json", "colbert_config.json"):
                cfg_p = d / fname
                if cfg_p.is_file():
                    try:
                        loaded = json.loads(cfg_p.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            merged.update(loaded)
                    except Exception:
                        pass
        return merged

    def _resolve_local_dir(self, base: Path) -> tuple[Path, Path, dict[str, Any], str]:
        search_dirs = [base / "onnx", base]
        cfg = self._load_merged_config(search_dirs)

        onnx_path: Path | None = None
        selected = ""
        for key in ("colbert_onnx_fp16", "onnx_fp16", "onnx_model"):
            rel = cfg.get(key)
            if isinstance(rel, str) and rel.strip():
                rel_s = rel.strip()
                for cand in (base / rel_s, base / "onnx" / rel_s):
                    if cand.is_file() and cand.suffix.lower() == ".onnx":
                        onnx_path = cand
                        selected = rel_s
                        break
                if onnx_path is not None:
                    break

        if onnx_path is None:
            for rel_name in _LEAN_COLBERT_ONNX_CANDIDATES:
                cand = base / rel_name
                if cand.is_file():
                    onnx_path = cand
                    selected = rel_name
                    break

        if onnx_path is None:
            for d in search_dirs:
                if d.is_dir():
                    hits = sorted(d.glob("*.onnx"))
                    if hits:
                        onnx_path = hits[0]
                        selected = hits[0].name
                        break

        if onnx_path is None:
            raise FileNotFoundError(
                f"Lean ColBERT v2 ONNX model not found under {base} (expected onnx/model_colbert_v2_fp16.onnx)"
            )

        tok_path = next((d / "tokenizer.json" for d in search_dirs if (d / "tokenizer.json").is_file()), None)
        if tok_path is None:
            raise FileNotFoundError(f"tokenizer.json not found under {base}")

        return tok_path, onnx_path, cfg, selected

    def _resolve_files(self) -> tuple[Path, Path, dict[str, Any], str]:
        p = Path(self.model_id).expanduser()
        if self.model_id.endswith(".onnx") or p.is_file():
            if not p.is_file():
                raise FileNotFoundError(f"Lean ColBERT ONNX file not found: {p}")
            search_dirs = [p.parent, p.parent.parent]
            tok_path = next((d / "tokenizer.json" for d in search_dirs if (d / "tokenizer.json").is_file()), None)
            if tok_path is None:
                raise FileNotFoundError(f"tokenizer.json not found next to {p}")
            cfg = self._load_merged_config(search_dirs)
            return tok_path, p, cfg, p.name

        if p.is_dir():
            return self._resolve_local_dir(p)

        if _is_explicit_local_path(self.model_id):
            raise FileNotFoundError(f"Local Lean ColBERT model path does not exist: {self.model_id}")

        if self.model_id.lower() in (DEFAULT_LEAN_COLBERT_MODEL_ID, LEAN_COLBERT_LOCAL_DIRNAME):
            local_cached = self._local_model_cache_dir()
            if local_cached is not None:
                return self._resolve_local_dir(local_cached)

        from huggingface_hub import hf_hub_download

        local_only = _is_offline_env()
        tok_dl: Path | None = None
        for tok_cand in ("onnx/tokenizer.json", "tokenizer.json"):
            try:
                tok_dl = Path(hf_hub_download(self.model_id, tok_cand, local_files_only=local_only))
                break
            except Exception:
                continue
        if tok_dl is None:
            raise FileNotFoundError(f"Could not resolve tokenizer.json for {self.model_id!r}")

        onnx_dl: Path | None = None
        selected = ""
        for cand in _LEAN_COLBERT_ONNX_CANDIDATES:
            try:
                onnx_dl = Path(hf_hub_download(self.model_id, cand, local_files_only=local_only))
                selected = cand
                break
            except Exception:
                continue
        if onnx_dl is None:
            raise FileNotFoundError(f"Could not resolve ONNX weights for {self.model_id!r}")

        cfg: dict[str, Any] = {}
        for cfg_name in ("config.json", "colbert_config.json"):
            try:
                cfg_dl = Path(hf_hub_download(self.model_id, cfg_name, local_files_only=local_only))
                loaded = json.loads(cfg_dl.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg.update(loaded)
            except Exception:
                continue

        return tok_dl, onnx_dl, cfg, selected

    def ensure_loaded(self) -> bool:
        """Lazy-load tokenizer + ONNX Runtime InferenceSession (zero PyTorch)."""
        if self.disabled_reason is not None or not self.model_id:
            return False
        if self.is_loaded:
            return True
        with self._lock:
            if self.disabled_reason is not None or not self.model_id:
                return False
            if self.is_loaded:
                return True
            try:
                import onnxruntime as ort

                tok_path, onnx_path, cfg, selected = self._resolve_files()
                self.config = cfg
                self.token_dim = int(cfg.get("token_dim", TOKEN_DIM))
                self.scoring = str(cfg.get("scoring", DEFAULT_SCORING))
                self.weight_activation = str(cfg.get("weight_activation", DEFAULT_WEIGHT_ACTIVATION))
                self.zero_special_weights = bool(cfg.get("zero_special_weights", True))
                self.zero_weight_ids = tuple(
                    int(x) for x in cfg.get("zero_weight_ids", DEFAULT_ZERO_WEIGHT_IDS)
                )
                self.max_tokens = max(
                    16, int(self._req_max_tokens or cfg.get("max_seq_length", DEFAULT_MAX_TOKENS))
                )

                tok = _load_hf_tokenizer(tok_path, self.max_tokens)
                pad_id = tok.token_to_id("[PAD]")
                if pad_id is None:
                    pad_id = tok.token_to_id("<pad>")
                self.pad_id = int(pad_id if pad_id is not None else DEFAULT_PAD_ID)

                so = ort.SessionOptions()
                so.intra_op_num_threads = max(1, self.num_threads)
                so.inter_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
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
                self._input_names = {inp.name for inp in sess.get_inputs()}
                self._tok = tok
                self._sess = sess
                active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                self.onnx_variant = f"{selected}@{active_ep}" if active_ep != "CPUExecutionProvider" else selected
                self.last_status = "ready"
                return True
            except Exception as exc:
                self.disabled_reason = f"unavailable: {exc}"
                self.last_status = "unavailable"
                return False

    def _encode_tokens_raw(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Encode texts in length-sorted batches, masking out padding tokens."""
        n = len(texts)
        if n == 0:
            return [], []
        if not self.ensure_loaded():
            raise RuntimeError(f"Lean ColBERT ONNX session unavailable: {self.disabled_reason}")
        assert self._tok is not None and self._sess is not None

        safe = [sanitize_embed_text(t).strip() or "empty" for t in texts]
        order = sorted(range(n), key=lambda i: len(safe[i]))
        out_embs: list[np.ndarray] = [np.empty((0, self.token_dim), dtype=np.float32)] * n
        out_weights: list[np.ndarray] = [np.empty((0,), dtype=np.float32)] * n

        bs = max(1, int(batch_size))
        for s0 in range(0, n, bs):
            b_idx = order[s0 : s0 + bs]
            b_texts = [safe[i] for i in b_idx]
            encs = self._tok.encode_batch(b_texts)
            max_l = max(1, max(len(e.ids) for e in encs))
            cur_bs = len(encs)

            ids = np.full((cur_bs, max_l), self.pad_id, dtype=np.int64)
            mask = np.zeros((cur_bs, max_l), dtype=np.int64)
            for ri, enc in enumerate(encs):
                ln = len(enc.ids)
                if ln:
                    ids[ri, :ln] = enc.ids
                    mask[ri, :ln] = enc.attention_mask
                else:
                    mask[ri, 0] = 1

            feed: dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)

            te, tw = self._sess.run(["token_embs", "token_weights"], feed)
            te_f = np.asarray(te, dtype=np.float32)
            tw_f = np.maximum(np.asarray(tw, dtype=np.float32), 0.0)
            mask_b = mask.astype(bool)

            for ri, orig_i in enumerate(b_idx):
                m = mask_b[ri]
                tok_e = te_f[ri][m]
                norms = np.maximum(np.linalg.norm(tok_e, axis=-1, keepdims=True), 1e-12)
                tok_e = (tok_e / norms).astype(np.float32, copy=False)
                tok_w = tw_f[ri][m].astype(np.float32, copy=False)
                out_embs[orig_i] = tok_e
                out_weights[orig_i] = tok_w

        return out_embs, out_weights

    def encode_query(
        self,
        query: str | None,
        *,
        theorem_full_name: str = "",
        file_path: str = "",
        format_input: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode one Lean 4 tactic query into masked `(q_embs [Lq, 128], q_weights [Lq])`."""
        q_txt = (
            format_goal_first_query(
                sanitize_embed_text(query),
                theorem_full_name=theorem_full_name,
                file_path=file_path,
            )
            if format_input
            else (sanitize_embed_text(query).strip() or "empty")
        )
        embs_list, weights_list = self._encode_tokens_raw([q_txt], batch_size=1)
        return embs_list[0], weights_list[0]

    def encode_queries(
        self,
        queries: Sequence[str | None],
        *,
        theorem_names: Sequence[str] | None = None,
        file_paths: Sequence[str] | None = None,
        batch_size: int = 32,
        format_input: bool = True,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Encode a batch of Lean 4 queries into `[(q_embs [Lq, 128], q_weights [Lq]), ...]`."""
        n = len(queries)
        if theorem_names is not None and len(theorem_names) != n:
            raise ValueError(
                f"theorem_names length ({len(theorem_names)}) must match queries length ({n})"
            )
        if file_paths is not None and len(file_paths) != n:
            raise ValueError(
                f"file_paths length ({len(file_paths)}) must match queries length ({n})"
            )
        if not queries:
            return []
        thms = theorem_names if theorem_names is not None else [""] * len(queries)
        fps = file_paths if file_paths is not None else [""] * len(queries)
        texts = [
            format_goal_first_query(sanitize_embed_text(q), theorem_full_name=th, file_path=fp)
            if format_input
            else (sanitize_embed_text(q).strip() or "empty")
            for q, th, fp in zip(queries, thms, fps)
        ]
        embs_list, weights_list = self._encode_tokens_raw(texts, batch_size=batch_size)
        return list(zip(embs_list, weights_list))

    def encode_docs(
        self,
        docs: Sequence[Any],
        *,
        batch_size: int = 32,
        index_dtype: str | None = None,
        format_input: bool = True,
    ) -> list[Any]:
        """Encode Lean 4 premises into variable-length masked token matrices (`sq8` or `fp16`)."""
        dtype_norm = str(index_dtype or self.quant).strip().lower()
        if dtype_norm not in QUANT_MODES:
            raise ValueError(f"Unsupported index_dtype={index_dtype!r}; expected 'sq8' or 'fp16'")
        if not docs:
            return []

        texts = [
            format_lean_colbert_candidate(d)
            if format_input
            else (sanitize_embed_text(d if isinstance(d, str) else str(d)).strip() or "empty")
            for d in docs
        ]
        embs_list, _ = self._encode_tokens_raw(texts, batch_size=batch_size)
        if dtype_norm == "sq8":
            return [quantize_doc_sq8(e) for e in embs_list]
        return [e.astype(np.float16) for e in embs_list]

    @staticmethod
    def _infer_index_dtype(doc_index: Sequence[Any], index_dtype: str) -> str:
        mode = str(index_dtype).strip().lower()
        if mode in QUANT_MODES:
            return mode
        if mode != "auto":
            raise ValueError(f"Unsupported index_dtype={index_dtype!r}; expected 'auto', 'fp16', or 'sq8'")
        if len(doc_index) == 0:
            return "fp16"
        first = doc_index[0]
        if isinstance(first, tuple) and len(first) == 2 and getattr(first[0], "dtype", None) == np.int8:
            return "sq8"
        return "fp16"

    def score_candidates(
        self,
        q_embs: np.ndarray,
        q_weights: np.ndarray,
        doc_index: Sequence[Any],
        *,
        index_dtype: str = "auto",
    ) -> np.ndarray:
        """Score pre-encoded FP16 or SQ8 candidate doc matrices using configured weighted MaxSim."""
        if len(doc_index) == 0:
            return np.zeros((0,), dtype=np.float32)
        mode = self._infer_index_dtype(doc_index, index_dtype)
        use_norm = self.scoring == "normalized_weighted_maxsim"
        if mode == "sq8":
            return (
                normalized_weighted_maxsim_sq8(q_embs, q_weights, doc_index)
                if use_norm
                else unnormalized_weighted_maxsim_sq8(q_embs, q_weights, doc_index)
            )
        return (
            normalized_weighted_maxsim(q_embs, q_weights, doc_index)
            if use_norm
            else unnormalized_weighted_maxsim(q_embs, q_weights, doc_index)
        )

    def _is_valid_cache_entry(self, entry: Any) -> bool:
        if self.quant == "sq8":
            return (
                isinstance(entry, tuple)
                and len(entry) == 2
                and isinstance(entry[0], np.ndarray)
                and isinstance(entry[1], np.ndarray)
                and entry[0].dtype == np.int8
                and entry[0].ndim == 2
                and entry[0].shape[1] == self.token_dim
                and entry[1].ndim == 1
                and entry[1].shape[0] == entry[0].shape[0]
            )
        return (
            isinstance(entry, np.ndarray)
            and entry.ndim == 2
            and entry.shape[1] == self.token_dim
        )

    def _put_cache_locked(self, key: str, entry: Any) -> None:
        if key in self._mem_cache:
            self._mem_cache[key] = entry
            self._mem_cache.move_to_end(key)
        else:
            self._mem_cache[key] = entry
        while len(self._mem_cache) > self.max_cache_entries:
            self._mem_cache.popitem(last=False)

    def _read_disk_cache_entries(self, path: Path) -> OrderedDict[str, Any]:
        loaded: OrderedDict[str, Any] = OrderedDict()
        with np.load(path, allow_pickle=False) as data:
            schema_arr = data["schema"] if "schema" in data else None
            schema = str(schema_arr.item()) if schema_arr is not None else ""
            if schema != LEAN_CACHE_SCHEMA:
                raise ValueError(f"Unsupported Lean cache schema: {schema!r}")
            quant_arr = data["quant"] if "quant" in data else None
            file_quant = str(quant_arr.item()) if quant_arr is not None else ""
            if file_quant != self.quant:
                raise ValueError(f"Cache quant mismatch: {file_quant!r} != {self.quant!r}")
            dim_arr = data["token_dim"] if "token_dim" in data else None
            file_dim = int(dim_arr.item()) if dim_arr is not None else -1
            if file_dim != self.token_dim:
                raise ValueError(f"Cache dim mismatch: {file_dim} != {self.token_dim}")

            keys = data["keys"]
            offsets = data["offsets"]
            if keys.ndim != 1 or offsets.ndim != 1 or offsets.shape[0] != keys.shape[0] + 1:
                raise ValueError("Invalid cache key/offset shape")
            if int(offsets[0]) != 0 or (offsets.size > 1 and bool(np.any(offsets[1:] < offsets[:-1]))):
                raise ValueError("Invalid cache offsets")
            total_tokens = int(offsets[-1])

            if self.quant == "sq8":
                vecs_i8 = data["vecs_i8"]
                scales_fp16 = data["scales_fp16"]
                if (
                    vecs_i8.ndim != 2
                    or vecs_i8.dtype != np.int8
                    or vecs_i8.shape != (total_tokens, self.token_dim)
                    or scales_fp16.ndim != 1
                    or scales_fp16.shape != (total_tokens,)
                ):
                    raise ValueError("Invalid SQ8 cache array shape")
                if scales_fp16.size and (
                    not bool(np.all(np.isfinite(scales_fp16))) or bool(np.any(scales_fp16 < 0))
                ):
                    raise ValueError("Invalid SQ8 scales")
                for idx in range(keys.shape[0]):
                    s_i = int(offsets[idx])
                    e_i = int(offsets[idx + 1])
                    loaded[str(keys[idx])] = (
                        np.array(vecs_i8[s_i:e_i], dtype=np.int8, copy=True),
                        np.array(scales_fp16[s_i:e_i], dtype=np.float16, copy=True),
                    )
            else:
                vecs_fp16 = data["vecs_fp16"]
                if vecs_fp16.ndim != 2 or vecs_fp16.shape != (total_tokens, self.token_dim):
                    raise ValueError("Invalid FP16 cache array shape")
                if vecs_fp16.size and not bool(np.all(np.isfinite(vecs_fp16))):
                    raise ValueError("Non-finite FP16 vectors in cache")
                for idx in range(keys.shape[0]):
                    s_i = int(offsets[idx])
                    e_i = int(offsets[idx + 1])
                    loaded[str(keys[idx])] = np.array(
                        vecs_fp16[s_i:e_i], dtype=np.float16, copy=True
                    )
        return loaded

    def rebind_cache(self, cache_path: str | Path | None) -> None:
        """Rebind disk cache path and reset in-memory state when switching repositories."""
        new_p = Path(cache_path).expanduser() if cache_path is not None else None
        with self._cache_lock:
            if self.cache_path == new_p:
                return
            self.cache_path = new_p
            self._mem_cache.clear()
            self._disk_loaded = False
            self._cache_dirty = False

    def _ensure_cache_loaded(self) -> None:
        if self._disk_loaded:
            return
        with self._cache_lock:
            if self._disk_loaded:
                return
            self._disk_loaded = True
            if self.cache_path is None or not self.cache_path.is_file():
                return
            try:
                loaded = self._read_disk_cache_entries(self.cache_path)
                for k_str, entry in loaded.items():
                    self._put_cache_locked(k_str, entry)
            except Exception:
                self._mem_cache.clear()
                self.cache_corrupt_resets += 1

    def save_cache(self) -> Path | None:
        """Atomically persist variable-length SQ8 (or FP16) token cache (`tmp` + `safe_replace`), merging disk-only keys."""
        if self.cache_path is None:
            return None
        with self._cache_lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged: OrderedDict[str, Any] = OrderedDict()
            if self.cache_path.is_file():
                try:
                    disk_entries = self._read_disk_cache_entries(self.cache_path)
                    for dk, dv in disk_entries.items():
                        if dk not in self._mem_cache:
                            merged[dk] = dv
                except Exception:
                    pass
            for mk, mv in self._mem_cache.items():
                merged[mk] = mv
            while len(merged) > self.max_cache_entries:
                merged.popitem(last=False)

            n = len(merged)
            items = list(merged.items())
            keys_arr = np.asarray([k for k, _ in items], dtype="<U64") if n else np.zeros((0,), dtype="<U64")
            offsets = np.zeros((n + 1,), dtype=np.int64)

            if self.quant == "sq8":
                for i, (_k, (q_i8, _sc)) in enumerate(items):
                    offsets[i + 1] = offsets[i] + int(q_i8.shape[0])
                total_tok = int(offsets[-1])
                if total_tok > 0:
                    vecs_i8 = np.concatenate([v[0] for _, v in items], axis=0).astype(np.int8, copy=False)
                    scales_fp16 = np.concatenate([v[1] for _, v in items], axis=0).astype(np.float16, copy=False)
                else:
                    vecs_i8 = np.zeros((0, self.token_dim), dtype=np.int8)
                    scales_fp16 = np.zeros((0,), dtype=np.float16)
                payload: dict[str, np.ndarray] = {
                    "schema": np.asarray(LEAN_CACHE_SCHEMA),
                    "model_id": np.asarray(self.model_id),
                    "quant": np.asarray(self.quant),
                    "token_dim": np.asarray(self.token_dim, dtype=np.int32),
                    "keys": keys_arr,
                    "offsets": offsets,
                    "vecs_i8": vecs_i8,
                    "scales_fp16": scales_fp16,
                }
            else:
                for i, (_k, mat) in enumerate(items):
                    offsets[i + 1] = offsets[i] + int(mat.shape[0])
                total_tok = int(offsets[-1])
                if total_tok > 0:
                    vecs_fp16 = np.concatenate([v for _, v in items], axis=0).astype(np.float16, copy=False)
                else:
                    vecs_fp16 = np.zeros((0, self.token_dim), dtype=np.float16)
                payload = {
                    "schema": np.asarray(LEAN_CACHE_SCHEMA),
                    "model_id": np.asarray(self.model_id),
                    "quant": np.asarray(self.quant),
                    "token_dim": np.asarray(self.token_dim, dtype=np.int32),
                    "keys": keys_arr,
                    "offsets": offsets,
                    "vecs_fp16": vecs_fp16,
                }

            tmp_path = self.cache_path.with_name(
                f".{self.cache_path.name}.{os.getpid()}.{time.time_ns()}.tmp"
            )
            try:
                with open(tmp_path, "wb") as fh:
                    np.savez(fh, **payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                safe_replace(tmp_path, self.cache_path)
                self._mem_cache = merged
                self._cache_dirty = False
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            return self.cache_path

    def cache_stats(self) -> dict[str, Any]:
        """Return cache hit/miss counts, cached token count, and disk usage."""
        self._ensure_cache_loaded()
        disk_bytes = 0
        if self.cache_path is not None and self.cache_path.is_file():
            try:
                disk_bytes = int(self.cache_path.stat().st_size)
            except OSError:
                disk_bytes = 0
        with self._cache_lock:
            n_chunks = len(self._mem_cache)
            if self.quant == "sq8":
                n_tokens = sum(int(v[0].shape[0]) for v in self._mem_cache.values())
            else:
                n_tokens = sum(int(v.shape[0]) for v in self._mem_cache.values())
        return {
            "quant": self.quant,
            "token_dim": self.token_dim,
            "bytes_per_token": 130 if self.quant == "sq8" else int(self.token_dim * 2),
            "cached_chunks": n_chunks,
            "max_cache_entries": int(self.max_cache_entries),
            "cached_tokens": n_tokens,
            "hits": int(self.cache_hits),
            "misses": int(self.cache_misses),
            "corrupt_resets": int(self.cache_corrupt_resets),
            "cache_save_errors": int(self.cache_save_errors),
            "disk_bytes": disk_bytes,
            "cache_path": str(self.cache_path) if self.cache_path is not None else None,
        }

    def _get_or_encode_doc_entries(
        self,
        formatted_texts: Sequence[str],
        *,
        batch_size: int = 32,
        save: bool | None = None,
    ) -> tuple[list[Any], int, int]:
        """Fetch variable-length SQ8/FP16 doc entries from cache, encoding only misses."""
        n = len(formatted_texts)
        if n == 0:
            return [], 0, 0
        self._ensure_cache_loaded()

        keys = [lean_chunk_cache_key(self.model_id, self.quant, self.max_tokens, t) for t in formatted_texts]
        out: list[Any] = [None] * n
        miss_indices: list[int] = []
        miss_texts: list[str] = []
        miss_keys: list[str] = []

        with self._cache_lock:
            for i, key in enumerate(keys):
                cached = self._mem_cache.get(key)
                if cached is not None and self._is_valid_cache_entry(cached):
                    self._mem_cache.move_to_end(key)
                    out[i] = cached
                else:
                    miss_indices.append(i)
                    miss_texts.append(formatted_texts[i])
                    miss_keys.append(key)

        hits = n - len(miss_indices)
        misses = len(miss_indices)
        if misses > 0:
            encoded = self.encode_docs(
                miss_texts,
                batch_size=batch_size,
                index_dtype=self.quant,
                format_input=False,
            )
            with self._cache_lock:
                for pos, orig_idx in enumerate(miss_indices):
                    entry = encoded[pos]
                    out[orig_idx] = entry
                    self._put_cache_locked(miss_keys[pos], entry)
                self._cache_dirty = True
            should_save = self.auto_save_cache if save is None else bool(save)
            if should_save and self.cache_path is not None:
                try:
                    self.save_cache()
                except OSError:
                    self.auto_save_cache = False
                    self.cache_save_errors += 1

        self.cache_hits += hits
        self.cache_misses += misses
        return out, hits, misses

    def count_uncached_candidates(
        self,
        candidates: Sequence[Any],
        *,
        format_input: bool = True,
    ) -> int:
        """Return how many candidates in `candidates` would miss the in-memory/disk Lean ColBERT cache."""
        cand_list = list(candidates)
        if not cand_list:
            return 0
        self._ensure_cache_loaded()
        formatted = [
            format_lean_colbert_candidate(c)
            if format_input
            else (sanitize_embed_text(c if isinstance(c, str) else str(c)).strip() or "empty")
            for c in cand_list
        ]
        keys = [lean_chunk_cache_key(self.model_id, self.quant, self.max_tokens, t) for t in formatted]
        misses = 0
        with self._cache_lock:
            for key in keys:
                cached = self._mem_cache.get(key)
                if cached is None or not self._is_valid_cache_entry(cached):
                    misses += 1
        return misses

    def warm_chunks(
        self,
        candidates: Sequence[Any],
        *,
        batch_size: int = 32,
        save: bool = True,
        format_input: bool = True,
    ) -> dict[str, Any]:
        """Pre-encode and cache Lean 4 doc token matrices for a batch of hits or premises."""
        if not candidates:
            st = self.cache_stats()
            return {
                "total": 0,
                "hits": 0,
                "misses": 0,
                "cached_total": st["cached_chunks"],
                "cached_tokens": st["cached_tokens"],
            }
        if not self.ensure_loaded():
            raise RuntimeError(f"Lean ColBERT ONNX session unavailable: {self.disabled_reason}")
        formatted = [
            format_lean_colbert_candidate(c)
            if format_input
            else (sanitize_embed_text(c if isinstance(c, str) else str(c)).strip() or "empty")
            for c in candidates
        ]
        _, hits, misses = self._get_or_encode_doc_entries(formatted, batch_size=batch_size, save=save)
        st = self.cache_stats()
        return {
            "total": len(formatted),
            "hits": hits,
            "misses": misses,
            "cached_total": st["cached_chunks"],
            "cached_tokens": st["cached_tokens"],
        }

    def score_maxsim(
        self,
        query: str,
        docs: Sequence[Any],
        *,
        theorem_full_name: str = "",
        file_path: str = "",
        batch_size: int = 32,
        format_input: bool = True,
    ) -> np.ndarray | None:
        """Compute normalized weighted MaxSim scores using lazy SQ8/FP16 cache when available."""
        if not docs:
            return np.zeros((0,), dtype=np.float32)
        if not self.ensure_loaded():
            return None
        try:
            formatted = [
                format_lean_colbert_candidate(d)
                if format_input
                else (sanitize_embed_text(d if isinstance(d, str) else str(d)).strip() or "empty")
                for d in docs
            ]
            doc_entries, _, _ = self._get_or_encode_doc_entries(formatted, batch_size=batch_size)
            q_embs, q_weights = self.encode_query(
                query,
                theorem_full_name=theorem_full_name,
                file_path=file_path,
                format_input=format_input,
            )
            return self.score_candidates(q_embs, q_weights, doc_entries, index_dtype=self.quant)
        except Exception as exc:
            self.disabled_reason = f"unavailable: {exc}"
            self.last_status = "unavailable"
            return None

    def score_pairs(
        self,
        query: str,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[float] | None:
        """Score `(query, text)` pairs returning normalized weighted MaxSim scores."""
        raw = self.score_maxsim(query, texts, batch_size=batch_size)
        if raw is None:
            return None
        return [float(x) for x in raw.tolist()]

    def fuse_scores(
        self,
        stage1_scores: Sequence[float] | np.ndarray,
        raw_maxsim: Sequence[float] | np.ndarray,
        *,
        fusion_mode: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fuse Stage-1 scores and Lean ColBERT weighted MaxSim scores.

        Supported `fusion_mode` values: `"z50"`, `"z25"`, `"z75"`, `"standalone"`, `"rrf"`.
        Returns `(fused_scores, colbert_zscores, colbert_raw_scores)`.
        """
        s1 = _sanitize_score_arr(stage1_scores)
        cb_raw = _sanitize_score_arr(raw_maxsim)
        if s1.shape != cb_raw.shape:
            raise ValueError(f"Score shape mismatch: stage1={s1.shape} vs colbert={cb_raw.shape}")
        n = s1.size
        if n == 0:
            empty = np.zeros((0,), dtype=np.float64)
            return empty, empty, empty

        z_cb = _zscore_arr(cb_raw)
        mode = str(fusion_mode or self.fusion_mode).strip().lower()
        if mode not in LEAN_FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode={mode!r}; expected one of {LEAN_FUSION_MODES}")

        if mode == "standalone":
            return cb_raw.copy(), z_cb, cb_raw.copy()

        if mode == "rrf":
            k_val = max(1.0, float(self.rrf_k))
            fused = rrf_fuse_lean(
                s1,
                cb_raw,
                k=k_val,
                w_stage1=self.w_stage1,
                w_colbert=self.w_colbert,
            ) * (k_val + 1.0)
            return fused, z_cb, cb_raw.copy()

        z_s1 = _zscore_arr(s1)
        if mode == "z25":
            w_s1, w_cb = 0.75, 0.25
        elif mode == "z75":
            w_s1, w_cb = 0.25, 0.75
        else:
            w_s1, w_cb = 0.50, 0.50
        fused = w_s1 * z_s1 + w_cb * z_cb
        return fused, z_cb, cb_raw.copy()

    def rerank(
        self,
        query: str,
        hits: Sequence[dict[str, Any] | str],
        top_k: int = 20,
        alpha: float = 0.75,
        max_chars: int | None = None,
        blend_mode: str | None = None,
        fusion_mode: str | None = None,
        theorem_full_name: str = "",
        file_path: str = "",
    ) -> list[dict[str, Any]]:
        """Rerank the top-K candidates in `hits` with lazy SQ8 caching and z-score fusion."""
        del alpha, max_chars, blend_mode  # accepted for Step1/ColBertCodeReranker call-site compatibility
        hit_list = [dict(h) if isinstance(h, dict) else {"text": str(h), "score": 0.0} for h in hits]
        if not hit_list:
            self.last_status = "empty"
            return []

        k = max(1, min(len(hit_list), int(top_k)))
        head = hit_list[:k]
        tail = hit_list[k:]

        raw_scores = self.score_maxsim(
            query,
            head,
            theorem_full_name=theorem_full_name,
            file_path=file_path,
            batch_size=min(32, k),
        )
        if raw_scores is None or len(raw_scores) != len(head):
            self.last_status = "unavailable"
            return hit_list

        eff_mode = str(fusion_mode or self.fusion_mode).strip().lower()
        s1_scores = [_sanitize_float(h.get("score", 0.0)) for h in head]
        fused, z_cb, raw_cb = self.fuse_scores(s1_scores, raw_scores, fusion_mode=eff_mode)

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, item in enumerate(head):
            val = _sanitize_float(fused[idx])
            item["stage1_score"] = round(s1_scores[idx], 4)
            item["colbert_maxsim"] = round(_sanitize_float(raw_cb[idx]), 4)
            item["rerank_logit"] = round(_sanitize_float(z_cb[idx]), 4)
            item["rerank_score"] = round(_sanitize_float(raw_cb[idx]), 4)
            item["fusion_mode"] = eff_mode
            item["score"] = round(val, 4)
            scored.append((val, idx, item))

        scored.sort(key=lambda x: (-x[0], x[1]))
        ranked_head: list[dict[str, Any]] = []
        for rank_idx, (_sc, _orig_i, item) in enumerate(scored, start=1):
            item["rank"] = rank_idx
            ranked_head.append(item)

        min_head = _sanitize_float(ranked_head[-1]["score"]) if ranked_head else 0.0
        for idx, item in enumerate(tail):
            t_s1 = _sanitize_float(item.get("score", 0.0))
            item["stage1_score"] = round(t_s1, 4)
            item["score"] = round(min(t_s1, min_head - 1e-4 - idx * 1e-5), 4)
            item["rank"] = len(ranked_head) + idx + 1

        self.last_status = "applied"
        return ranked_head + tail


__all__ = [
    "ColBertLeanReranker",
    "DEFAULT_LEAN_CACHE_FILENAME",
    "DEFAULT_LEAN_COLBERT_MODEL_ID",
    "DEFAULT_LEAN_FP16_CACHE_FILENAME",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_PAD_ID",
    "DEFAULT_SCORING",
    "DEFAULT_WEIGHT_ACTIVATION",
    "DEFAULT_ZERO_WEIGHT_IDS",
    "LEAN_CACHE_SCHEMA",
    "LEAN_COLBERT_LOCAL_DIRNAME",
    "LEAN_COLBERT_SCHEMA",
    "LEAN_FUSION_MODES",
    "QUANT_MODES",
    "TOKEN_DIM",
    "default_lean_colbert_cache_path",
    "dequantize_doc_sq8",
    "format_lean_colbert_candidate",
    "is_lean_colbert_model_path",
    "lean_chunk_cache_key",
    "normalized_weighted_maxsim",
    "normalized_weighted_maxsim_sq8",
    "quantize_doc_sq8",
    "rrf_fuse_lean",
    "unnormalized_weighted_maxsim",
    "unnormalized_weighted_maxsim_sq8",
]
