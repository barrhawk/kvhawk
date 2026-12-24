"""Zero-PyTorch 4-view ColBERT-Lite late-interaction code reranker with content-hashed lazy disk cache."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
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
    detect_intel_hardware,
)

DEFAULT_COLBERT_MODEL_ID = "hawktalktech/hawk-colbert-code-lite-v4"
COLBERT_LOCAL_DIRNAME = "hawk-colbert-code-lite-v4"
COLBERT_SCHEMA = "hawktalk.hawk_colbert_code_lite_v4/v1"

VIEW_NAMES: tuple[str, ...] = ("signature", "docstring", "imports_types", "body_errors")
NUM_VIEWS: int = 4
SUBVEC_DIM: int = 128
MATRYOSHKA_DIMS: tuple[int, ...] = (64, 128)
FUSION_MODES: tuple[str, ...] = ("adaptive", "rrf", "standalone")

DEFAULT_PLATT_A: float = 16.047937
DEFAULT_PLATT_B: float = -10.639415
DEFAULT_PLATT_T: float = 0.062313
DEFAULT_RRF_K: float = 12.0
DEFAULT_RRF_W_STAGE1: float = 0.35
DEFAULT_RRF_W_COLBERT: float = 0.65

CACHE_SCHEMA = "kvhawk.colbert_code_v4_cache/v2"
DEFAULT_CACHE_FILENAME = "colbert_code_v4_cache.npz"
DEFAULT_MAX_CACHE_ENTRIES: int = 16384

_HEADER_SIG_RE = re.compile(r"\bsig:\s*([^|\n]+)")
_HEADER_IMP_RE = re.compile(r"\bimports/calls:\s*([^|\n]+)")
_HEADER_SYM_RE = re.compile(r"\bsym:\s*([^|\n]+)")
_HEADER_FILE_RE = re.compile(r"#\s*file:\s*([^|\n]+)")
_POLY_SIG_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:async\s+)?(?:def|class|fn|func|function|interface|struct|enum|impl|export\s+(?:async\s+)?function)\s+[^\n{]+",
    re.MULTILINE,
)
_POLY_DOC_RE = re.compile(
    r'(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|/\*\*[\s\S]*?\*/|(?m:^\s*(?:///|//|#)\s*[^\n]+(?:\n\s*(?:///|//|#)\s*[^\n]+)*))'
)
_POLY_IMP_RE = re.compile(
    r"^\s*(?:from\s+\S+\s+import\s+[^\n]+|import\s+[^\n]+|use\s+[^\n]+|#include\s+[^\n]+|type\s+\w+\s*=[^\n]+)",
    re.MULTILINE,
)
_ERR_LINE_RE = re.compile(
    r"\b(?:raise|throw|except|catch|assert|Error|Exception|Result|Option|Err|panic|return|yield|if\s+not)\b"
)
_MAX_REGEX_SCAN_CHARS = 65536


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


def _sanitize_text(text: str | None) -> str:
    """Coerce input to valid UTF-8 (replacing lone surrogates) for ast.parse and Rust tokenizers."""
    if text is None:
        return ""
    s = text if isinstance(text, str) else str(text)
    return s.encode("utf-8", errors="replace").decode("utf-8")


def split_code_4views(code_text: str | None) -> dict[str, str]:
    """Split a code chunk into the exact 4 training views:
    `signature`, `docstring`, `imports_types`, `body_errors`.

    Matches `hawk_colbert_infer.py` for exact ONNX parity.
    """
    clean = _sanitize_text(code_text).replace("\x00", "")
    text = clean.strip()
    lines = text.splitlines()
    header_line = ""
    body_text = text
    if lines and ("# file:" in lines[0] or "| sym:" in lines[0]):
        header_line = lines[0]
        body_text = "\n".join(lines[1:]).strip()
    elif lines and lines[0].startswith("/* === FILE:"):
        header_line = lines[0]
        body_text = "\n".join(lines[1:]).strip()

    sig_parts: list[str] = []
    doc_parts: list[str] = []
    imp_parts: list[str] = []
    err_parts: list[str] = []

    if header_line:
        m_file = _HEADER_FILE_RE.search(header_line)
        m_sym = _HEADER_SYM_RE.search(header_line)
        m_sig = _HEADER_SIG_RE.search(header_line)
        m_imp = _HEADER_IMP_RE.search(header_line)
        if m_file:
            sig_parts.append(f"file:{m_file.group(1).strip()}")
        if m_sym:
            sig_parts.append(f"sym:{m_sym.group(1).strip()}")
        if m_sig:
            sig_parts.append(m_sig.group(1).strip())
        if m_imp:
            imp_parts.append(m_imp.group(1).strip())

    ast_ok = False
    if body_text and len(body_text) <= _MAX_REGEX_SCAN_CHARS:
        try:
            tree = ast.parse(body_text)
            ast_ok = True
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    ds = ast.get_docstring(node)
                    if ds:
                        doc_parts.append(ds.strip()[:240])
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        args = [a.arg for a in node.args.args]
                        ret = ""
                        if node.returns is not None:
                            try:
                                ret = f" -> {ast.unparse(node.returns)}"
                            except Exception:
                                ret = ""
                        sig_parts.append(f"def {node.name}({', '.join(args)}){ret}")
                        for a in node.args.args:
                            if a.annotation is not None:
                                try:
                                    imp_parts.append(f"{a.arg}:{ast.unparse(a.annotation)}")
                                except Exception:
                                    pass
                    else:
                        sig_parts.append(f"class {node.name}")
                elif isinstance(node, ast.Import):
                    imp_parts.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    names = ",".join(alias.name for alias in node.names[:6])
                    imp_parts.append(f"{mod}:{names}")
                elif isinstance(node, (ast.Raise, ast.ExceptHandler, ast.Assert)):
                    try:
                        err_parts.append(ast.unparse(node)[:120])
                    except Exception:
                        pass
        except (SyntaxError, ValueError, UnicodeError, TypeError, RecursionError):
            ast_ok = False

    scan_body = body_text[:_MAX_REGEX_SCAN_CHARS]
    if not ast_ok and scan_body:
        for m in _POLY_SIG_RE.finditer(scan_body):
            sig_parts.append(m.group(0).strip()[:160])
            if len(sig_parts) >= 3:
                break
        for m in _POLY_DOC_RE.finditer(scan_body):
            doc_parts.append(m.group(0).strip()[:240])
            if len(doc_parts) >= 2:
                break
        for m in _POLY_IMP_RE.finditer(scan_body):
            imp_parts.append(m.group(0).strip()[:160])
            if len(imp_parts) >= 4:
                break

    body_lines = [ln.strip() for ln in scan_body.splitlines() if ln.strip()]
    for ln in body_lines:
        if _ERR_LINE_RE.search(ln):
            err_parts.append(ln[:140])
        if len(err_parts) >= 6:
            break
    if not err_parts:
        err_parts = [ln[:140] for ln in body_lines[:6]]
    else:
        for ln in body_lines[:3]:
            if ln[:140] not in err_parts:
                err_parts.append(ln[:140])

    sig_str = " | ".join(dict.fromkeys(p for p in sig_parts if p))[:240]
    doc_str = " ".join(dict.fromkeys(p for p in doc_parts if p))[:240]
    imp_str = " | ".join(dict.fromkeys(p for p in imp_parts if p))[:240]
    body_str = " ; ".join(dict.fromkeys(p for p in err_parts if p))[:320]

    fallback = (body_text or text)[:200] or "empty"
    return {
        "signature": f"[SIG] {sig_str or fallback}",
        "docstring": f"[DOC] {doc_str or sig_str or fallback}",
        "imports_types": f"[IMP] {imp_str or sig_str or fallback}",
        "body_errors": f"[BODY] {body_str or fallback}",
    }


def format_colbert_candidate(hit: Any, max_chars: int = 2400) -> str:
    """Format a hit dict / block cleanly with `# file: ... | sym: ...` header for 4-view parsing."""
    cap = max(64, int(max_chars))
    if isinstance(hit, str):
        return hit[:cap]

    if isinstance(hit, dict):
        rel_path = str(hit.get("rel_path") or hit.get("file") or "").strip()
        symbol_name = str(hit.get("symbol_name") or hit.get("symbol") or "").strip()
        enclosing_scope = str(hit.get("enclosing_scope") or hit.get("scope") or "").strip()
        raw_text = str(hit.get("text") or hit.get("snippet") or "")
    else:
        rel_path = str(getattr(hit, "rel_path", "") or "").strip()
        symbol_name = str(getattr(hit, "symbol_name", "") or "").strip()
        enclosing_scope = str(getattr(hit, "enclosing_scope", "") or "").strip()
        raw_text = str(getattr(hit, "text", "") or "")

    body = raw_text.strip("\r\n")
    if body.startswith("/* === FILE:"):
        nl = body.find("\n")
        body = body[nl + 1 :] if nl >= 0 else ""
    lines = body.splitlines()
    while lines and lines[0].strip().startswith(("// [AST:", "# [AST:", "[FILE:")):
        lines.pop(0)
    clean_body = "\n".join(lines).strip()

    sym_label = f"{enclosing_scope}.{symbol_name}" if enclosing_scope and symbol_name else (symbol_name or enclosing_scope)
    hdr_parts: list[str] = []
    if rel_path:
        hdr_parts.append(f"# file: {rel_path}")
    if sym_label:
        hdr_parts.append(f"sym: {sym_label}")
    header = " | ".join(hdr_parts) if hdr_parts else ""
    if header and clean_body and not (clean_body.startswith("# file:") or clean_body.splitlines()[0].find("| sym:") >= 0):
        out = f"{header}\n{clean_body}"
    else:
        out = clean_body or header
    return out[:cap]


def _truncate_and_normalize(vecs: np.ndarray, dim: int) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if dim < arr.shape[-1]:
        arr = arr[..., :dim]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, 1e-9)).astype(np.float32, copy=False)


def maxsim(q_vecs: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Vectorized NumPy ColBERT-Lite MaxSim late-interaction scoring."""
    q = np.asarray(q_vecs, dtype=np.float32)
    c = np.asarray(doc_vecs, dtype=np.float32)
    if c.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if q.ndim != 2 or c.ndim != 3 or q.shape[-1] != c.shape[-1]:
        raise ValueError(f"Expected q_vecs=(V_q, D) and doc_vecs=(N, V_c, D); got {q.shape} and {c.shape}")
    sim = np.einsum("qd,nvd->nqv", q, c, optimize=True)
    return np.mean(np.max(sim, axis=-1), axis=-1).astype(np.float32)


def rrf_fuse(
    stage1_ranks: Sequence[int | float] | np.ndarray,
    colbert_ranks: Sequence[int | float] | np.ndarray,
    k: float = DEFAULT_RRF_K,
    w_stage1: float = DEFAULT_RRF_W_STAGE1,
    w_colbert: float = DEFAULT_RRF_W_COLBERT,
) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion over 1-indexed candidate ranks."""
    r1 = np.asarray(stage1_ranks, dtype=np.float64)
    r2 = np.asarray(colbert_ranks, dtype=np.float64)
    if r1.shape != r2.shape:
        raise ValueError(f"Rank shape mismatch: stage1={r1.shape} vs colbert={r2.shape}")
    return (float(w_stage1) / (float(k) + r1) + float(w_colbert) / (float(k) + r2)).astype(np.float64)


def rrf_fuse_scores(
    stage1_scores: Sequence[float] | np.ndarray,
    colbert_scores: Sequence[float] | np.ndarray,
    k: float = DEFAULT_RRF_K,
    w_stage1: float = DEFAULT_RRF_W_STAGE1,
    w_colbert: float = DEFAULT_RRF_W_COLBERT,
) -> np.ndarray:
    """Convert raw Stage-1 and ColBERT-Lite scores to 1-indexed ranks and fuse via `rrf_fuse`."""
    s1 = _sanitize_score_arr(stage1_scores)
    cb = _sanitize_score_arr(colbert_scores)
    if s1.shape != cb.shape:
        raise ValueError(f"Score shape mismatch: stage1={s1.shape} vs colbert={cb.shape}")
    n = s1.size
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    s1_order = np.argsort(-s1, kind="mergesort")
    cb_order = np.argsort(-cb, kind="mergesort")
    s1_ranks = np.empty(n, dtype=np.float64)
    cb_ranks = np.empty(n, dtype=np.float64)
    s1_ranks[s1_order] = np.arange(1, n + 1, dtype=np.float64)
    cb_ranks[cb_order] = np.arange(1, n + 1, dtype=np.float64)
    return rrf_fuse(s1_ranks, cb_ranks, k=k, w_stage1=w_stage1, w_colbert=w_colbert)


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(x, dtype=np.float64), -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def chunk_cache_key(model_id: str, dim: int, text: str, max_chunk_tokens: int = 128) -> str:
    """Content-addressed SHA-256 key over `model_id + dim + max_chunk_tokens + formatted_candidate_text`."""
    payload = f"{model_id}|{int(dim)}|{int(max_chunk_tokens)}|{_sanitize_text(text)}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


def default_colbert_cache_path(workspace_dir: str | Path, dim: int = SUBVEC_DIM) -> Path:
    """Return default `<workspace>/.kvhawk/colbert_code_v4_cache.npz` (or `_d64` for 64d)."""
    ws = Path(workspace_dir)
    name = DEFAULT_CACHE_FILENAME if int(dim) == SUBVEC_DIM else f"colbert_code_v4_d{int(dim)}_cache.npz"
    return ws / ".kvhawk" / name


def _is_colbert_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    for cfg_p in (path / "config.json", path / "onnx" / "config.json"):
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if cfg.get("schema") == COLBERT_SCHEMA or cfg.get("architecture") == "HawkEmbedColBERTLite":
                    return True
            except Exception:
                pass
    return False


def is_colbert_model_path(raw: str | Path | None) -> bool:
    """Return True if `raw` points to a local ColBERT-Lite v4 directory or ONNX model."""
    if raw is None:
        return False
    s = str(raw).strip()
    if not s:
        return False
    p = Path(s).expanduser()
    if p.is_dir():
        return _is_colbert_dir(p)
    if p.is_file() and p.suffix.lower() == ".onnx":
        if _is_colbert_dir(p.parent) or _is_colbert_dir(p.parent.parent):
            return True
        low = p.name.lower()
        if "lean" in low or "colbert_v2" in low:
            return False
        return "colbert" in low
    return False


class ColBertCodeReranker:
    """Zero-PyTorch 4-view ColBERT-Lite code reranker with lazy FP16 disk cache & Platt-adaptive fusion."""

    kind: str = "colbert_4view"
    is_strong_code_reranker: bool = True

    def __init__(
        self,
        model_id: str | Path | None = None,
        *,
        dim: int = SUBVEC_DIM,
        fusion_mode: str = "adaptive",
        cache_path: str | Path | None = None,
        auto_save_cache: bool = True,
        max_query_tokens: int | None = None,
        max_chunk_tokens: int | None = None,
        num_threads: int | None = None,
        max_chars: int = 2400,
        preset: str | None = None,
        rrf_k: float | None = None,
        w_stage1: float | None = None,
        w_colbert: float | None = None,
        max_cache_entries: int | None = None,
    ) -> None:
        dim_val = int(dim)
        if dim_val not in MATRYOSHKA_DIMS:
            raise ValueError(f"Unsupported Matryoshka dim={dim!r}; expected one of {MATRYOSHKA_DIMS}")
        fm = str(fusion_mode or "adaptive").strip().lower()
        if fm not in FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected one of {FUSION_MODES}")

        raw_id = str(model_id).strip() if model_id is not None else DEFAULT_COLBERT_MODEL_ID
        if not raw_id:
            raw_id = DEFAULT_COLBERT_MODEL_ID
        self.model_id = raw_id
        self.preset = preset
        self.dim = dim_val
        self.fusion_mode = fm
        self.max_chars = max(128, int(max_chars))
        self.auto_save_cache = bool(auto_save_cache)
        self.cache_path = Path(cache_path).expanduser() if cache_path is not None else None

        self._req_max_query_tokens = int(max_query_tokens) if max_query_tokens is not None else None
        self._req_max_chunk_tokens = int(max_chunk_tokens) if max_chunk_tokens is not None else None
        self.max_query_tokens = max(8, int(max_query_tokens or 32))
        self.max_chunk_tokens = max(16, int(max_chunk_tokens or 128))
        self.num_views = NUM_VIEWS
        self.subvec_dim = SUBVEC_DIM

        self._hw = detect_intel_hardware()
        if num_threads is not None:
            self.num_threads = max(1, int(num_threads))
        elif self._hw.get("is_intel_hybrid") and int(self._hw.get("p_cores_physical", 0)) > 0:
            self.num_threads = int(self._hw["p_cores_physical"])
        else:
            self.num_threads = min(6, _recommended_cpu_threads(self._hw))

        self.platt_a: float = DEFAULT_PLATT_A
        self.platt_b: float = DEFAULT_PLATT_B
        self.platt_T: float = DEFAULT_PLATT_T
        self._use_slope_intercept: bool = True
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
        self._query_tok: Any = None
        self._chunk_tok: Any = None
        self._pad_id: int = 0
        self._output_name: str = "subvectors"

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

        self._mem_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._disk_loaded: bool = False
        self._cache_dirty: bool = False
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.cache_corrupt_resets: int = 0
        self.cache_save_errors: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._sess is not None and self._query_tok is not None and self._chunk_tok is not None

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
            _safe_cache_dir("KVHAWK_MODEL_CACHE", "kvhawk") / "models" / COLBERT_LOCAL_DIRNAME,
            _safe_cache_dir("KVHAWK_CACHE", "kvhawk") / "models" / COLBERT_LOCAL_DIRNAME,
        ]
        try:
            roots.append(Path.home() / ".cache" / "kvhawk" / "models" / COLBERT_LOCAL_DIRNAME)
        except RuntimeError:
            pass
        for cand in roots:
            if (cand / "onnx" / "model_fp16.onnx").is_file() and (
                (cand / "tokenizer.json").is_file() or (cand / "onnx" / "tokenizer.json").is_file()
            ):
                return cand
        return None

    def _resolve_local_dir(self, base: Path) -> tuple[Path, Path, dict[str, Any], dict[str, Any], str]:
        onnx_candidates = (
            ("onnx/model_fp16.onnx", base / "onnx" / "model_fp16.onnx"),
            ("model_fp16.onnx", base / "model_fp16.onnx"),
            ("onnx/model.onnx", base / "onnx" / "model.onnx"),
            ("model.onnx", base / "model.onnx"),
        )
        onnx_path: Path | None = None
        selected = ""
        for rel_name, cand in onnx_candidates:
            if cand.is_file():
                onnx_path = cand
                selected = rel_name
                break
        if onnx_path is None:
            raise FileNotFoundError(f"ONNX model not found under {base} (expected onnx/model_fp16.onnx)")

        search_dirs = [base / "onnx", base]
        tok_path = next((d / "tokenizer.json" for d in search_dirs if (d / "tokenizer.json").is_file()), None)
        if tok_path is None:
            raise FileNotFoundError(f"tokenizer.json not found under {base}")

        cfg: dict[str, Any] = {}
        cfg_path = next((d / "config.json" for d in search_dirs if (d / "config.json").is_file()), None)
        if cfg_path is not None:
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}

        platt: dict[str, Any] = {}
        platt_path = next((d / "platt_calibration.json" for d in search_dirs if (d / "platt_calibration.json").is_file()), None)
        if platt_path is not None:
            try:
                platt = json.loads(platt_path.read_text(encoding="utf-8"))
            except Exception:
                platt = {}

        return tok_path, onnx_path, cfg, platt, selected

    def _resolve_files(self) -> tuple[Path, Path, dict[str, Any], dict[str, Any], str]:
        p = Path(self.model_id).expanduser()
        if self.model_id.endswith(".onnx") or p.is_file():
            if not p.is_file():
                raise FileNotFoundError(f"ColBERT ONNX file not found: {p}")
            search_dirs = [p.parent, p.parent.parent]
            tok_path = next((d / "tokenizer.json" for d in search_dirs if (d / "tokenizer.json").is_file()), None)
            if tok_path is None:
                raise FileNotFoundError(f"tokenizer.json not found next to {p}")
            cfg: dict[str, Any] = {}
            cfg_path = next((d / "config.json" for d in search_dirs if (d / "config.json").is_file()), None)
            if cfg_path is not None:
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    cfg = {}
            platt: dict[str, Any] = {}
            platt_path = next((d / "platt_calibration.json" for d in search_dirs if (d / "platt_calibration.json").is_file()), None)
            if platt_path is not None:
                try:
                    platt = json.loads(platt_path.read_text(encoding="utf-8"))
                except Exception:
                    platt = {}
            return tok_path, p, cfg, platt, p.name

        if p.is_dir():
            return self._resolve_local_dir(p)

        if _is_explicit_local_path(self.model_id):
            raise FileNotFoundError(f"Local ColBERT model path does not exist: {self.model_id}")

        if self.model_id.lower() in (DEFAULT_COLBERT_MODEL_ID, COLBERT_LOCAL_DIRNAME):
            local_cached = self._local_model_cache_dir()
            if local_cached is not None:
                return self._resolve_local_dir(local_cached)

        from huggingface_hub import hf_hub_download

        local_only = _is_offline_env()
        tok_dl: Path | None = None
        for tok_cand in ("tokenizer.json", "onnx/tokenizer.json"):
            try:
                tok_dl = Path(hf_hub_download(self.model_id, tok_cand, local_files_only=local_only))
                break
            except Exception:
                continue
        if tok_dl is None:
            raise FileNotFoundError(f"Could not resolve tokenizer.json for {self.model_id!r}")
        onnx_dl: Path | None = None
        selected = ""
        for cand in ("onnx/model_fp16.onnx", "model_fp16.onnx", "onnx/model.onnx", "model.onnx"):
            try:
                onnx_dl = Path(hf_hub_download(self.model_id, cand, local_files_only=local_only))
                selected = cand
                break
            except Exception:
                continue
        if onnx_dl is None:
            raise FileNotFoundError(f"Could not resolve ONNX weights for {self.model_id!r}")

        cfg = {}
        for cfg_cand in ("config.json", "onnx/config.json"):
            try:
                cfg_dl = Path(hf_hub_download(self.model_id, cfg_cand, local_files_only=local_only))
                cfg = json.loads(cfg_dl.read_text(encoding="utf-8"))
                break
            except Exception:
                cfg = {}

        platt = {}
        try:
            platt_dl = Path(hf_hub_download(self.model_id, "platt_calibration.json", local_files_only=local_only))
            platt = json.loads(platt_dl.read_text(encoding="utf-8"))
        except Exception:
            platt = {}

        return tok_dl, onnx_dl, cfg, platt, selected

    def _apply_calibration_metadata(self, platt_json: dict[str, Any], sess: Any) -> None:
        loaded_from_json = False
        if platt_json:
            try:
                if "platt_a" in platt_json and "platt_b" in platt_json:
                    a_val = float(platt_json["platt_a"])
                    b_val = float(platt_json["platt_b"])
                    if math.isfinite(a_val) and math.isfinite(b_val) and a_val > 1e-6:
                        self.platt_a = a_val
                        self.platt_b = b_val
                        self.platt_T = float(platt_json.get("platt_T", 1.0 / a_val))
                        self._use_slope_intercept = True
                        loaded_from_json = True
                rrf = platt_json.get("default_rrf_fusion")
                if isinstance(rrf, dict):
                    if "rrf_k" in rrf and self.rrf_k == DEFAULT_RRF_K:
                        self.rrf_k = float(rrf["rrf_k"])
                    if "w_stage1" in rrf and self.w_stage1 == DEFAULT_RRF_W_STAGE1:
                        self.w_stage1 = float(rrf["w_stage1"])
                    if "w_colbert" in rrf and self.w_colbert == DEFAULT_RRF_W_COLBERT:
                        self.w_colbert = float(rrf["w_colbert"])
            except Exception:
                loaded_from_json = False

        if loaded_from_json:
            return

        try:
            meta = sess.get_modelmeta() if hasattr(sess, "get_modelmeta") else None
            cmap = getattr(meta, "custom_metadata_map", None) or {}
            if "platt_a" in cmap and "platt_b" in cmap:
                a_val = float(cmap["platt_a"])
                b_val = float(cmap["platt_b"])
                if math.isfinite(a_val) and math.isfinite(b_val) and a_val > 1e-6:
                    self.platt_a = a_val
                    self.platt_b = b_val
                    self.platt_T = float(cmap.get("platt_T", 1.0 / a_val))
                    self._use_slope_intercept = True
            elif "platt_T" in cmap:
                t_val = float(cmap["platt_T"])
                b_val = float(cmap.get("platt_b", 0.0))
                if math.isfinite(t_val) and t_val > 1e-6 and math.isfinite(b_val):
                    self.platt_T = t_val
                    self.platt_b = b_val
                    self._use_slope_intercept = False
        except Exception:
            pass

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

                tok_path, onnx_path, cfg, platt_json, selected = self._resolve_files()
                self.config = cfg
                self.num_views = int(cfg.get("num_views", NUM_VIEWS))
                self.subvec_dim = int(cfg.get("subvec_dim", SUBVEC_DIM))
                self.max_query_tokens = max(
                    8, int(self._req_max_query_tokens or cfg.get("max_query_tokens", 32))
                )
                self.max_chunk_tokens = max(
                    16, int(self._req_max_chunk_tokens or cfg.get("max_chunk_tokens", 128))
                )

                query_tok = _load_hf_tokenizer(tok_path, self.max_query_tokens)
                chunk_tok = _load_hf_tokenizer(tok_path, self.max_chunk_tokens)
                pad_id = query_tok.token_to_id("[PAD]")
                self._pad_id = int(pad_id) if pad_id is not None else 0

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
                out_names = [o.name for o in sess.get_outputs()]
                self._output_name = "subvectors" if "subvectors" in out_names else out_names[0]
                self._apply_calibration_metadata(platt_json, sess)
                self._query_tok = query_tok
                self._chunk_tok = chunk_tok
                self._sess = sess
                active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                self.onnx_variant = f"{selected}@{active_ep}" if active_ep != "CPUExecutionProvider" else selected
                self.last_status = "ready"
                return True
            except Exception as exc:
                self.disabled_reason = f"unavailable: {exc}"
                self.last_status = "unavailable"
                return False

    def _encode_raw(self, texts: Sequence[str], *, use_query_tok: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.num_views, self.subvec_dim), dtype=np.float32)
        if not self.ensure_loaded():
            raise RuntimeError(f"ColBERT ONNX session unavailable: {self.disabled_reason}")
        tok = self._query_tok if use_query_tok else self._chunk_tok
        assert tok is not None and self._sess is not None

        safe_texts = [_sanitize_text(t) for t in texts]
        encs = tok.encode_batch(safe_texts)
        max_l = max(1, max(len(e.ids) for e in encs))
        bs = len(encs)
        ids = np.full((bs, max_l), self._pad_id, dtype=np.int64)
        mask = np.zeros((bs, max_l), dtype=np.int64)
        for i, enc in enumerate(encs):
            ln = len(enc.ids)
            if ln:
                ids[i, :ln] = enc.ids
                mask[i, :ln] = enc.attention_mask

        out = self._sess.run([self._output_name], {"input_ids": ids, "attention_mask": mask})[0]
        return _truncate_and_normalize(out, self.subvec_dim)

    def encode_query(self, query: str, *, dim: int | None = None) -> np.ndarray:
        """Encode a search query into `(4, dim)` unit-normalized sub-vectors."""
        target_dim = int(dim if dim is not None else self.dim)
        vec = self._encode_raw([_sanitize_text(query)], use_query_tok=True)[0]
        return _truncate_and_normalize(vec, target_dim)

    def encode_chunks(
        self,
        codes: Sequence[str],
        *,
        batch_size: int = 16,
        dim: int | None = None,
    ) -> np.ndarray:
        """Split each code chunk into 4 structural views and encode into `(N, 4, dim)` sub-vectors."""
        target_dim = int(dim if dim is not None else self.dim)
        n = len(codes)
        if n == 0:
            return np.zeros((0, self.num_views, target_dim), dtype=np.float32)

        views_list = [split_code_4views(_sanitize_text(c)) for c in codes]
        out = np.empty((n, self.num_views, self.subvec_dim), dtype=np.float32)
        bs = max(1, int(batch_size))
        for v_idx, v_name in enumerate(VIEW_NAMES):
            v_texts = [v[v_name] for v in views_list]
            for s0 in range(0, n, bs):
                e0 = min(n, s0 + bs)
                batch_vecs = self._encode_raw(v_texts[s0:e0], use_query_tok=False)
                out[s0:e0, v_idx, :] = batch_vecs[:, v_idx, :]
        return _truncate_and_normalize(out, target_dim)

    def encode_chunk(self, code: str, *, dim: int | None = None) -> np.ndarray:
        """Encode a single code chunk into `(4, dim)` unit-normalized sub-vectors."""
        return self.encode_chunks([code], batch_size=1, dim=dim)[0]

    def _put_cache_locked(self, key: str, vec: np.ndarray) -> None:
        if key in self._mem_cache:
            self._mem_cache[key] = vec
            self._mem_cache.move_to_end(key)
        else:
            self._mem_cache[key] = vec
        while len(self._mem_cache) > self.max_cache_entries:
            self._mem_cache.popitem(last=False)

    def _read_disk_cache_entries(self, path: Path) -> OrderedDict[str, np.ndarray]:
        loaded: OrderedDict[str, np.ndarray] = OrderedDict()
        with np.load(path, allow_pickle=False) as data:
            schema_arr = data["schema"] if "schema" in data else None
            schema = str(schema_arr.item()) if schema_arr is not None else ""
            if schema != CACHE_SCHEMA:
                raise ValueError(f"Unsupported cache schema: {schema!r}")
            dim_arr = data["dim"] if "dim" in data else None
            file_dim = int(dim_arr.item()) if dim_arr is not None else -1
            if file_dim != self.dim:
                raise ValueError(f"Cache dim mismatch: {file_dim} != {self.dim}")
            keys = data["keys"]
            vecs = data["vecs"]
            if keys.ndim != 1 or vecs.ndim != 3:
                raise ValueError("Invalid cache array rank")
            if vecs.shape[0] != keys.shape[0] or vecs.shape[1] != self.num_views or vecs.shape[2] != self.dim:
                raise ValueError("Invalid cache array shape")
            if vecs.size and not np.all(np.isfinite(vecs)):
                raise ValueError("Non-finite vectors in cache")
            for idx in range(keys.shape[0]):
                k_str = str(keys[idx])
                loaded[k_str] = _truncate_and_normalize(vecs[idx], self.dim)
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
                for k_str, v_fp32 in loaded.items():
                    self._put_cache_locked(k_str, v_fp32)
            except Exception:
                self._mem_cache.clear()
                self.cache_corrupt_resets += 1

    def save_cache(self) -> Path | None:
        """Atomically persist the in-memory chunk cache to disk (`tmp` + `os.replace`) as FP16, merging disk-only keys."""
        if self.cache_path is None:
            return None
        with self._cache_lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged: OrderedDict[str, np.ndarray] = OrderedDict()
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
            if n == 0:
                keys_arr = np.zeros((0,), dtype="<U64")
                vecs_arr = np.zeros((0, self.num_views, self.dim), dtype=np.float16)
            else:
                items = list(merged.items())
                keys_arr = np.asarray([k for k, _ in items], dtype="<U64")
                vecs_fp32 = np.stack([v for _, v in items], axis=0)
                vecs_arr = vecs_fp32.astype(np.float16)

            tmp_path = self.cache_path.with_name(
                f".{self.cache_path.name}.{os.getpid()}.{time.time_ns()}.tmp"
            )
            try:
                with open(tmp_path, "wb") as fh:
                    np.savez(
                        fh,
                        schema=np.asarray(CACHE_SCHEMA),
                        model_id=np.asarray(self.model_id),
                        dim=np.asarray(self.dim, dtype=np.int32),
                        keys=keys_arr,
                        vecs=vecs_arr,
                    )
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
        """Return cache hit/miss counts, entry count, and disk usage."""
        self._ensure_cache_loaded()
        disk_bytes = 0
        if self.cache_path is not None and self.cache_path.is_file():
            try:
                disk_bytes = int(self.cache_path.stat().st_size)
            except OSError:
                disk_bytes = 0
        return {
            "dim": self.dim,
            "bytes_per_chunk_fp16": int(self.num_views * self.dim * 2),
            "cached_chunks": len(self._mem_cache),
            "max_cache_entries": int(self.max_cache_entries),
            "hits": int(self.cache_hits),
            "misses": int(self.cache_misses),
            "corrupt_resets": int(self.cache_corrupt_resets),
            "cache_save_errors": int(self.cache_save_errors),
            "disk_bytes": disk_bytes,
            "cache_path": str(self.cache_path) if self.cache_path is not None else None,
        }

    def _get_or_encode_chunk_vecs(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        save: bool | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Fetch `(N, 4, dim)` vectors from memory/disk cache, encoding only cache misses."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.num_views, self.dim), dtype=np.float32), 0, 0
        self._ensure_cache_loaded()

        keys = [chunk_cache_key(self.model_id, self.dim, t, max_chunk_tokens=self.max_chunk_tokens) for t in texts]
        out = np.empty((n, self.num_views, self.dim), dtype=np.float32)
        miss_indices: list[int] = []
        miss_texts: list[str] = []
        miss_keys: list[str] = []

        with self._cache_lock:
            for i, key in enumerate(keys):
                cached = self._mem_cache.get(key)
                if cached is not None and cached.shape == (self.num_views, self.dim):
                    self._mem_cache.move_to_end(key)
                    out[i] = cached
                else:
                    miss_indices.append(i)
                    miss_texts.append(texts[i])
                    miss_keys.append(key)

        hits = n - len(miss_indices)
        misses = len(miss_indices)
        if misses > 0:
            encoded = self.encode_chunks(miss_texts, batch_size=batch_size, dim=self.dim)
            with self._cache_lock:
                for pos, orig_idx in enumerate(miss_indices):
                    vec = encoded[pos]
                    out[orig_idx] = vec
                    self._put_cache_locked(miss_keys[pos], vec)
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
        max_chars: int | None = None,
    ) -> int:
        """Return how many candidates in `candidates` would miss the in-memory/disk ColBERT cache."""
        cand_list = list(candidates)
        if not cand_list:
            return 0
        self._ensure_cache_loaded()
        cap = int(max_chars) if max_chars is not None else self.max_chars
        formatted = [
            c if isinstance(c, str) else format_colbert_candidate(c, max_chars=cap)
            for c in cand_list
        ]
        keys = [
            chunk_cache_key(self.model_id, self.dim, t, max_chunk_tokens=self.max_chunk_tokens)
            for t in formatted
        ]
        misses = 0
        with self._cache_lock:
            for key in keys:
                cached = self._mem_cache.get(key)
                if cached is None or cached.shape != (self.num_views, self.dim):
                    misses += 1
        return misses

    def warm_chunks(
        self,
        candidates: Sequence[Any],
        *,
        batch_size: int = 16,
        save: bool = True,
    ) -> dict[str, Any]:
        """Pre-encode and cache chunk sub-vectors for a batch of hits or formatted texts."""
        if not candidates:
            return {"total": 0, "hits": 0, "misses": 0, "cached_total": len(self._mem_cache)}
        if not self.ensure_loaded():
            raise RuntimeError(f"ColBERT ONNX session unavailable: {self.disabled_reason}")
        formatted = [
            c if isinstance(c, str) else format_colbert_candidate(c, max_chars=self.max_chars)
            for c in candidates
        ]
        _, hits, misses = self._get_or_encode_chunk_vecs(formatted, batch_size=batch_size, save=save)
        return {
            "total": len(formatted),
            "hits": hits,
            "misses": misses,
            "cached_total": len(self._mem_cache),
        }

    def calibrate_logits(self, raw_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Apply Platt calibration to raw MaxSim scores, returning log-odds logits."""
        arr = np.asarray(raw_scores, dtype=np.float64)
        if self._use_slope_intercept:
            return (float(self.platt_a) * arr + float(self.platt_b)).astype(np.float64)
        return ((arr - float(self.platt_b)) / max(1e-6, float(self.platt_T))).astype(np.float64)

    def calibrate_probs(self, raw_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Apply Platt calibration + sigmoid to produce probabilities in `(0, 1)`."""
        return _sigmoid_arr(self.calibrate_logits(raw_scores))

    def score_maxsim(
        self,
        query: str,
        texts: Sequence[str],
        batch_size: int = 16,
    ) -> np.ndarray | None:
        """Compute raw MaxSim scores in `[-1.0, 1.0]` using cached chunks when available."""
        if not texts:
            return np.zeros((0,), dtype=np.float32)
        if not self.ensure_loaded():
            return None
        try:
            doc_vecs, _, _ = self._get_or_encode_chunk_vecs(texts, batch_size=batch_size)
            q_vecs = self.encode_query(query, dim=self.dim)
            return maxsim(q_vecs, doc_vecs)
        except Exception as exc:
            self.disabled_reason = f"unavailable: {exc}"
            self.last_status = "unavailable"
            return None

    def score_pairs(
        self,
        query: str,
        texts: list[str],
        batch_size: int = 16,
    ) -> list[float] | None:
        """Score `(query, text)` pairs returning Platt-calibrated logits, or None if unavailable."""
        raw = self.score_maxsim(query, texts, batch_size=batch_size)
        if raw is None:
            return None
        logits = self.calibrate_logits(raw)
        return [float(x) for x in logits.tolist()]

    def fuse_scores(
        self,
        stage1_scores: Sequence[float] | np.ndarray,
        raw_maxsim: Sequence[float] | np.ndarray,
        *,
        fusion_mode: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fuse Stage-1 scores and raw ColBERT MaxSim scores according to `fusion_mode`.

        Returns `(fused_scores, platt_logits, platt_probs)`.
        """
        s1 = _sanitize_score_arr(stage1_scores)
        cb_raw = _sanitize_score_arr(raw_maxsim)
        if s1.shape != cb_raw.shape:
            raise ValueError(f"Score shape mismatch: stage1={s1.shape} vs colbert={cb_raw.shape}")
        n = s1.size
        if n == 0:
            empty = np.zeros((0,), dtype=np.float64)
            return empty, empty, empty

        platt_logits = self.calibrate_logits(cb_raw)
        platt_probs = _sigmoid_arr(platt_logits)

        mode = str(fusion_mode or self.fusion_mode).strip().lower()
        if mode not in FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode={mode!r}; expected one of {FUSION_MODES}")

        if mode == "standalone":
            return platt_probs, platt_logits, platt_probs

        # Deterministic 1-indexed ranks for Stage-1 and ColBERT
        s1_order = np.argsort(-s1, kind="mergesort")
        s1_ranks = np.empty(n, dtype=np.float64)
        s1_ranks[s1_order] = np.arange(1, n + 1, dtype=np.float64)

        # Tie-break ColBERT equal scores by better Stage-1 rank
        cb_order = sorted(range(n), key=lambda i: (-float(cb_raw[i]), float(s1_ranks[i]), i))
        cb_ranks = np.empty(n, dtype=np.float64)
        for rank_i, orig_i in enumerate(cb_order, start=1):
            cb_ranks[orig_i] = float(rank_i)

        k_val = max(1.0, float(self.rrf_k))
        if mode == "rrf":
            fused = rrf_fuse(s1_ranks, cb_ranks, k=k_val, w_stage1=self.w_stage1, w_colbert=self.w_colbert)
            return fused * (k_val + 1.0), platt_logits, platt_probs

        # "adaptive": Platt-calibrated + margin-aware fusion
        cb_sorted = np.sort(platt_probs)[::-1]
        cb_top1 = float(cb_sorted[0])
        cb_margin = float(cb_sorted[0] - cb_sorted[1]) if n >= 2 else cb_top1

        s1_sorted = np.sort(s1)[::-1]
        s1_rel_margin = (
            float(s1_sorted[0] - s1_sorted[1]) / max(abs(float(s1_sorted[0])), 1e-6)
            if (n >= 2 and s1_sorted[0] > 0.0)
            else 0.0
        )
        s1_top1_idx = int(s1_order[0])
        p_s1_top1 = float(platt_probs[s1_top1_idx])

        cb_decisiveness = min(1.0, max(0.0, 0.35 * cb_top1 + 2.0 * cb_margin))
        s1_confidence = min(1.0, max(0.0, s1_rel_margin / 0.25)) * (0.4 + 0.6 * p_s1_top1)
        w1 = min(0.55, max(0.08, 0.12 + 0.42 * s1_confidence - 0.25 * cb_decisiveness))
        w2 = 1.0 - w1

        rrf_norm = rrf_fuse(s1_ranks, cb_ranks, k=k_val, w_stage1=w1, w_colbert=w2) * (k_val + 1.0)
        platt_blend = 0.45 * cb_decisiveness
        fused = (1.0 - platt_blend) * rrf_norm + platt_blend * platt_probs
        return fused, platt_logits, platt_probs

    def rerank(
        self,
        query: str,
        hits: Sequence[dict[str, Any]],
        top_k: int = 16,
        alpha: float = 0.75,
        max_chars: int | None = None,
        blend_mode: str | None = None,
        fusion_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank the top-K candidates in `hits` with lazy caching and Platt-adaptive fusion."""
        del alpha, blend_mode  # accepted for Step1OnnxReranker call-site compatibility
        hit_list = list(hits)
        if not hit_list:
            self.last_status = "empty"
            return []

        k = max(1, min(len(hit_list), int(top_k)))
        head = [dict(h) for h in hit_list[:k]]
        tail = [dict(h) for h in hit_list[k:]]
        cap = int(max_chars) if max_chars is not None else self.max_chars
        formatted = [format_colbert_candidate(h, max_chars=cap) for h in head]

        raw_scores = self.score_maxsim(query, formatted, batch_size=min(16, k))
        if raw_scores is None or len(raw_scores) != len(head):
            self.last_status = "unavailable"
            return hit_list

        eff_mode = str(fusion_mode or self.fusion_mode).strip().lower()
        s1_scores = [_sanitize_float(h.get("score", 0.0)) for h in head]
        fused, logits, probs = self.fuse_scores(s1_scores, raw_scores, fusion_mode=eff_mode)

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, item in enumerate(head):
            val = _sanitize_float(fused[idx])
            item["stage1_score"] = round(s1_scores[idx], 4)
            item["colbert_maxsim"] = round(_sanitize_float(raw_scores[idx]), 4)
            item["rerank_logit"] = round(_sanitize_float(logits[idx]), 4)
            item["rerank_score"] = round(_sanitize_float(probs[idx]), 4)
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
    "CACHE_SCHEMA",
    "COLBERT_LOCAL_DIRNAME",
    "COLBERT_SCHEMA",
    "ColBertCodeReranker",
    "DEFAULT_CACHE_FILENAME",
    "DEFAULT_COLBERT_MODEL_ID",
    "FUSION_MODES",
    "MATRYOSHKA_DIMS",
    "NUM_VIEWS",
    "SUBVEC_DIM",
    "VIEW_NAMES",
    "chunk_cache_key",
    "default_colbert_cache_path",
    "format_colbert_candidate",
    "is_colbert_model_path",
    "maxsim",
    "rrf_fuse",
    "rrf_fuse_scores",
    "split_code_4views",
]
